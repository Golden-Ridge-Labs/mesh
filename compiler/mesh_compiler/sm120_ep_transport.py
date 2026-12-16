# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""2-node 4x RTX 5090 (SM 120) EP=4 INT8-wire transport & direct-fd dual-rail weight server.

Implements:
- ``Ep4Topology``: deterministic 4-rank expert partitioning (96 routed experts per RTX 5090:
  rank 0 [0..95] & rank 1 [96..191] on ws-2, rank 2 [192..287] & rank 3 [288..383] on ws-1).
- ``enable_sm120_peer_access``: explicit intra-node CUDA P2P enablement via ``libcudart``.
- ``SM120Ep4NodeTransport`` + ``Ep4RemoteDispatchRequest`` + ``Ep4TransportStats``:
  persistent ``TCP_NODELAY`` + ``TCP_QUICKACK`` inter-node transport over ``10.77.12.0/30``
  (with optional dual-rail striping onto ``10.77.20.0/30`` for large payloads), pre-allocated
  page-locked pinned host buffers (``pin_memory=True``), dedicated CUDA D2H/H2D copy streams,
  and fully overlapped async EP dispatch/combine on the compact ``INT8`` activation wire
  (``(M, dim) int8 + (M,) float32`` ~= 5 KB/token).
- ``RemoteSafetensorsWeightServer`` (on ws-2) & ``RemoteSafetensorsMoECache`` (on ws-1):
  direct-fd NVMe safetensors weight streaming over 1 or 2 rails (``10.77.12.2`` + optional
  ``10.77.20.2``) straight into ws-1's RTX 5090 VRAM + pinned DDR5 3-tier cache supporting
  both ``mxfp4_native`` and ``sm120_sub4`` (with on-the-fly GPU quantization + optional AOT
  cache). Once warm, ws-1 executes with 0 network weight reads and 0 SSD reads.

Targets CUDA SM 120 exclusively; never inserts silent fallbacks and never modifies host
network interfaces.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
import ctypes
from dataclasses import dataclass
import errno
import hashlib
import inspect
import json
import os
from pathlib import Path
import queue
import socket
import struct
import subprocess
import sys
import threading
import time
from typing import Any, Literal

import torch

from .abi_schema import STREAM_I8_LEVELS, ScaleFmt
from .basis_gauge_types import BENT_SIGN_MASK64
from .codec_algebra import (
    ATOM_INT8,
    RAD_FWHT64_BASIS,
    CodecExpr,
    MixedRadixPack,
    OrthoWrap,
    SparseOutlierSplit,
    StreamLutCode,
)
from .codec_types import ExecCodomain
from .eager_guard import allow_compiler_frontend
from .sm120_moe_offload import (
    AotFlatExpertArchive,
    DEFAULT_SALIENCE_CLAMP,
    DEFAULT_SALIENCE_POWER,
    DEFAULT_SALIENCE_W2_MODE,
    DEFAULT_SALIENCE_W2_PRIOR_TOKENS,
    ExpertMxfp4Views,
    ExpertSub4Views,
    Fwht64BasisKind,
    GpuMoERoutingResult,
    GpuMoESlabInfo,
    MoEIoBackendKind,
    MoESalienceTable,
    MoEWeightMode,
    Mxfp4WeightDtypeKind,
    SalienceW2ModeKind,
    _ALIGN_BYTES,
    _AOT_SUB4_HEADER_STRUCT,
    _AOT_SUB4_MAGIC,
    _AOT_SUB4_VERSION,
    _E8M0_DTYPE,
    _EXPERT_1214_PROJS,
    _FP4_E2M1_LUT_VALS,
    _MASK64,
    _MoEIoUringBackend,
    _MoEPreadBackend,
    _Mxfp4SlotLayout,
    _Safetensors1214ExpertIndex,
    _Sub4SlotLayout,
    _TierSlotState,
    _align_up,
    _alloc_pinned_u8,
    _get_fwht64_matrix,
    _mxfp4_layout_digest,
    _pread_exact_fd,
    _probe_sub4_slot_layout,
    _resolve_mxfp4_weight_torch_dtype,
    decode_mxfp4_tensor,
    extract_codec_fwht64_mask,
    load_moe_salience_table,
    normalize_fwht64_basis,
    normalize_salience_w2_mode,
    normalize_sub4_codec_name,
    pack_phase3_sub4_tensor,
    parse_salience_clamp,
    require_sm120_cuda,
    resolve_phase3_sub4_codec_expr,
)
from .sm120_nvrtc_runtime import CUDA_SUCCESS, CudaDriverBinding, check_cuda_rc, get_libcudart

DEFAULT_WS2_PRIMARY_IP: str = "10.77.12.2"
DEFAULT_WS1_PRIMARY_IP: str = "10.77.12.1"
DEFAULT_WS2_SECONDARY_IP: str = "10.77.20.2"
DEFAULT_WS1_SECONDARY_IP: str = "10.77.20.1"
DEFAULT_EP_PORT: int = 29700
DEFAULT_EP_RAIL2_PORT: int = 29701
DEFAULT_WEIGHT_PORT: int = 29710
DEFAULT_WEIGHT_RAIL2_PORT: int = 29711

_EP_MAGIC: bytes = b"EP4I"
_EP_VERSION: int = 1
_EP_MSG_HELLO: int = 1
_EP_MSG_DISPATCH: int = 2
_EP_MSG_COMBINE: int = 3
_EP_MSG_PING: int = 4
_EP_MSG_PONG: int = 5
_EP_MSG_GET_STATS: int = 6
_EP_MSG_STATS_RESP: int = 7
_EP_MSG_RESET_STATS: int = 8
_EP_MSG_ACK: int = 9
_EP_MSG_SHUTDOWN: int = 10
_EP_MSG_RAIL2_CHUNK: int = 11

_EP_FLAG_HAS_PAYLOAD: int = 1 << 0
_EP_FLAG_DUAL_RAIL: int = 1 << 1

# Generic EP envelope header (32 bytes):
# magic(4s), version(B), msg_type(B), flags(H), seq_id(I), layer(i),
# m_tokens(I), dim(I), topk(H), aux_u16(H), aux_f32(f)
_EP_HDR_STRUCT = struct.Struct("<4sBBHIiIIHHf")
assert _EP_HDR_STRUCT.size == 32

# Hello payload (24 bytes): hidden_dim, topk, n_routed_experts, remote_lo, remote_hi, max_tokens
_EP_HELLO_STRUCT = struct.Struct("<6I")

# Rail-2 activation stripe header (20 bytes): magic(4s), seq_id(I), offset(I), nbytes(I), flags(I)
_EP_RAIL2_HDR_STRUCT = struct.Struct("<4sIIII")

# Weight server protocol (magic "W124")
_W_MAGIC: bytes = b"W124"
_W_VERSION: int = 1
_W_MSG_GET_META: int = 1
_W_MSG_META_RESP: int = 2
_W_MSG_FETCH_SLICE: int = 3
_W_MSG_SLICE_RESP: int = 4
_W_MSG_GET_STATS: int = 5
_W_MSG_STATS_RESP: int = 6
_W_MSG_ERROR: int = 255

_W_FLAG_AOT: int = 1 << 0

# Weight header (24 bytes): magic(4s), version(B), msg_type(B), flags(H), req_id(I), payload_len(Q), count(I)
_W_HDR_STRUCT = struct.Struct("<4sBBHIQI")
assert _W_HDR_STRUCT.size == 24

# Per-expert slice request entry (16 bytes): layer(i), expert_id(i), byte_offset(I), byte_len(I)
_W_SLICE_REQ_STRUCT = struct.Struct("<iiII")
assert _W_SLICE_REQ_STRUCT.size == 16

_CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED: int = 704
_SO_BUSY_POLL: int = int(getattr(socket, "SO_BUSY_POLL", 46))

_EP4_C_SRC_PATH: Path = Path(__file__).resolve().parent / "csrc" / "sm120_ep4_transport.c"
_EP4_C_LIB_LOCK = threading.Lock()
_EP4_C_LIB_CACHE: dict[Path, tuple[ctypes.CDLL, Path]] = {}

_EP4_C_ROLE_COORDINATOR: int = 0
_EP4_C_ROLE_WORKER: int = 1

_EP4_C_OK: int = 0
_EP4_C_ERR_EOF: int = 1
_EP4_C_ERR_SYS: int = 2
_EP4_C_ERR_PROTO: int = 3
_EP4_C_ERR_NEED_GROW: int = 4
_EP4_C_ERR_CUDA: int = 5
_EP4_C_ERR_CLOSED: int = 6
_EP4_C_ERR_MISMATCH: int = 7

DEFAULT_EP4_C_BUSY_SPIN_US: int = 5000


class _Ep4DispatchAsyncReq(ctypes.Structure):
    _fields_ = [
        ("seq_id", ctypes.c_uint32),
        ("layer", ctypes.c_int32),
        ("m_tokens", ctypes.c_uint32),
        ("dim", ctypes.c_uint32),
        ("topk", ctypes.c_uint16),
        ("force_roundtrip", ctypes.c_uint16),
        ("rem_lo", ctypes.c_int32),
        ("rem_hi", ctypes.c_int32),
        ("target_dev_idx", ctypes.c_int32),
        ("_pad0", ctypes.c_int32),
        ("d2h_done_ev", ctypes.c_uint64),
        ("x_i8_ptr", ctypes.c_uint64),
        ("x_sc_ptr", ctypes.c_uint64),
        ("idx_ptr", ctypes.c_uint64),
        ("w_ptr", ctypes.c_uint64),
        ("y_i8_ptr", ctypes.c_uint64),
        ("y_sc_ptr", ctypes.c_uint64),
        ("dst_gpu_y_i8_ptr", ctypes.c_uint64),
        ("dst_gpu_y_sc_ptr", ctypes.c_uint64),
        ("h2d_stream", ctypes.c_uint64),
        ("h2d_done_ev", ctypes.c_uint64),
    ]


class _Ep4CombineResult(ctypes.Structure):
    _fields_ = [
        ("status", ctypes.c_int32),
        ("err_code", ctypes.c_int32),
        ("seq_id", ctypes.c_uint32),
        ("layer", ctypes.c_int32),
        ("m_tokens", ctypes.c_uint32),
        ("has_output", ctypes.c_uint32),
        ("skipped_empty", ctypes.c_uint32),
        ("_pad0", ctypes.c_uint32),
        ("worker_compute_ms", ctypes.c_float),
        ("_pad1", ctypes.c_float),
        ("tx_bytes", ctypes.c_uint64),
        ("rx_bytes", ctypes.c_uint64),
        ("rail0_bytes", ctypes.c_uint64),
        ("rail1_bytes", ctypes.c_uint64),
        ("io_done_ns", ctypes.c_uint64),
    ]


class _Ep4WorkerRecvResult(ctypes.Structure):
    _fields_ = [
        ("status", ctypes.c_int32),
        ("err_code", ctypes.c_int32),
        ("msg_type", ctypes.c_uint8),
        ("_pad0", ctypes.c_uint8),
        ("flags", ctypes.c_uint16),
        ("seq_id", ctypes.c_uint32),
        ("layer", ctypes.c_int32),
        ("m_tokens", ctypes.c_uint32),
        ("dim", ctypes.c_uint32),
        ("topk", ctypes.c_uint16),
        ("_pad1", ctypes.c_uint16),
        ("rank2_count", ctypes.c_uint32),
        ("rank3_count", ctypes.c_uint32),
        ("rx_bytes", ctypes.c_uint64),
        ("rail0_bytes", ctypes.c_uint64),
        ("rail1_bytes", ctypes.c_uint64),
    ]


class _Ep4SendStats(ctypes.Structure):
    _fields_ = [
        ("status", ctypes.c_int32),
        ("err_code", ctypes.c_int32),
        ("tx_bytes", ctypes.c_uint64),
        ("rail0_bytes", ctypes.c_uint64),
        ("rail1_bytes", ctypes.c_uint64),
    ]


def _bind_ep4_c_lib(lib: ctypes.CDLL) -> None:
    vp = ctypes.c_void_p
    ci = ctypes.c_int
    c32 = ctypes.c_int32
    u8 = ctypes.c_uint8
    u16 = ctypes.c_uint16
    u32 = ctypes.c_uint32
    u64 = ctypes.c_uint64
    cf = ctypes.c_float

    lib.ep4_c_configure_socket.argtypes = [ci, ci, ci, ci]
    lib.ep4_c_configure_socket.restype = ci

    lib.ep4_c_now_ns.argtypes = []
    lib.ep4_c_now_ns.restype = u64

    lib.ep4_c_create.argtypes = [ci, ci, ci, u32, u32, u64, u64, u64, u64, u64]
    lib.ep4_c_create.restype = vp

    lib.ep4_c_destroy.argtypes = [vp]
    lib.ep4_c_destroy.restype = None

    lib.ep4_c_wait_tx_free.argtypes = [vp]
    lib.ep4_c_wait_tx_free.restype = None

    lib.ep4_c_submit_dispatch_async.argtypes = [vp, ctypes.POINTER(_Ep4DispatchAsyncReq)]
    lib.ep4_c_submit_dispatch_async.restype = ci

    lib.ep4_c_wait_combine_async.argtypes = [vp, ctypes.POINTER(_Ep4CombineResult)]
    lib.ep4_c_wait_combine_async.restype = ci

    lib.ep4_c_send_dispatch.argtypes = [
        vp, u32, c32, u32, u32, u16, u64, u64, u64, u64, ctypes.POINTER(_Ep4SendStats),
    ]
    lib.ep4_c_send_dispatch.restype = ci

    lib.ep4_c_wait_combine.argtypes = [
        vp, u32, c32, u32, u32, u64, u64, ctypes.POINTER(_Ep4CombineResult),
    ]
    lib.ep4_c_wait_combine.restype = ci

    lib.ep4_c_recv_dispatch.argtypes = [
        vp, u32, u32, u16, u64, u64, u64, u64,
        c32, c32, c32, c32,
        ctypes.POINTER(c32), ctypes.POINTER(c32), u32,
        ctypes.POINTER(_Ep4WorkerRecvResult),
    ]
    lib.ep4_c_recv_dispatch.restype = ci

    lib.ep4_c_recv_dispatch_body.argtypes = [
        vp, u8, u16, u32, u32, u32, u16, u64, u64, u64, u64,
        c32, c32, c32, c32,
        ctypes.POINTER(c32), ctypes.POINTER(c32), u32,
        ctypes.POINTER(_Ep4WorkerRecvResult),
    ]
    lib.ep4_c_recv_dispatch_body.restype = ci

    lib.ep4_c_send_combine.argtypes = [
        vp, u32, c32, u32, u32, u16, u32, cf, u64, u64, u64, ctypes.POINTER(_Ep4SendStats),
    ]
    lib.ep4_c_send_combine.restype = ci

    lib.ep4_c_ping_roundtrip.argtypes = [
        vp, u32, u32, u32, u16, u64, u64, u64, u64, ctypes.POINTER(ci),
    ]
    lib.ep4_c_ping_roundtrip.restype = ci

    lib.ep4_c_send_pong.argtypes = [
        vp, u32, u32, u32, u16, u64, u64, ctypes.POINTER(ci),
    ]
    lib.ep4_c_send_pong.restype = ci


def get_sm120_ep4_c_lib() -> tuple[ctypes.CDLL, Path]:
    """Auto-compile ``csrc/sm120_ep4_transport.c`` via ``gcc`` and load its shared library.

    Fails loudly if ``gcc`` or Linux is unavailable — zero silent fallback to Python sockets.
    """
    if not sys.platform.startswith("linux"):
        raise NotImplementedError(
            f"TODO: SM 120 EP4 C busy-poll transport requires Linux; got platform {sys.platform!r}."
        )
    if not _EP4_C_SRC_PATH.is_file():
        raise FileNotFoundError(f"Missing EP4 C transport source: {_EP4_C_SRC_PATH}")

    src_bytes = _EP4_C_SRC_PATH.read_bytes()
    digest = hashlib.sha256(src_bytes).hexdigest()[:16]
    so_path = Path(f"/tmp/mesh_ep4_c_{digest}.so")

    with _EP4_C_LIB_LOCK:
        cached = _EP4_C_LIB_CACHE.get(so_path)
        if cached is not None and so_path.is_file():
            return cached

        if not so_path.is_file():
            tmp_so = Path(f"/tmp/.mesh_ep4_c_{digest}.{os.getpid()}.{threading.get_ident()}.so.tmp")
            cmd = [
                "gcc",
                "-O3",
                "-march=native",
                "-shared",
                "-fPIC",
                str(_EP4_C_SRC_PATH),
                "-o",
                str(tmp_so),
                "-lpthread",
            ]
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            except FileNotFoundError as exc:
                raise RuntimeError(
                    "gcc is required to compile sm120_ep4_transport.c; refusing silent fallback to Python sockets."
                ) from exc
            if proc.returncode != 0:
                tmp_so.unlink(missing_ok=True)
                raise RuntimeError(
                    f"Failed to compile {_EP4_C_SRC_PATH} (rc={proc.returncode}):\n"
                    f"cmd={' '.join(cmd)}\nstderr={proc.stderr.strip()}"
                )
            os.replace(tmp_so, so_path)

        lib = ctypes.CDLL(str(so_path))
        _bind_ep4_c_lib(lib)
        _EP4_C_LIB_CACHE[so_path] = (lib, so_path)
        return lib, so_path


def _resolve_libcudart_fn_ptrs() -> tuple[int, int, int, int, int]:
    lib = get_libcudart()
    names = (
        "cudaSetDevice",
        "cudaEventQuery",
        "cudaEventSynchronize",
        "cudaEventRecord",
        "cudaMemcpyAsync",
    )
    ptrs: list[int] = []
    for nm in names:
        fn = getattr(lib, nm, None)
        if fn is None:
            raise RuntimeError(f"libcudart missing required symbol {nm!r} for C EP4 transport")
        addr = ctypes.cast(fn, ctypes.c_void_p).value
        if not addr:
            raise RuntimeError(f"libcudart symbol {nm!r} resolved to NULL")
        ptrs.append(int(addr))
    return (ptrs[0], ptrs[1], ptrs[2], ptrs[3], ptrs[4])


def _raise_ep4_c_error(op_name: str, rc: int, err_code: int) -> None:
    if rc == _EP4_C_ERR_EOF:
        raise ConnectionError(f"{op_name}: peer closed EP4 socket (EOF)")
    if rc == _EP4_C_ERR_CLOSED:
        raise ConnectionError(f"{op_name}: EP4 transport closed")
    if rc == _EP4_C_ERR_SYS:
        msg = os.strerror(err_code) if err_code > 0 else f"errno={err_code}"
        raise ConnectionError(f"{op_name}: socket I/O error: {msg} (errno={err_code})")
    if rc == _EP4_C_ERR_CUDA:
        check_cuda_rc(err_code, f"{op_name} (C transport CUDA)", lib=get_libcudart())
        raise RuntimeError(f"{op_name}: CUDA error in C transport (rc={err_code})")
    if rc == _EP4_C_ERR_MISMATCH:
        raise RuntimeError(f"{op_name}: EP4 packet header mismatch (err={err_code})")
    raise RuntimeError(f"{op_name}: EP4 C transport error rc={rc}, err_code={err_code}")


def _tensor_u8_memoryview(tensor: torch.Tensor) -> memoryview:
    """Zero-copy 1D byte memoryview over a contiguous CPU tensor (caller keeps tensor alive)."""
    if tensor.device.type != "cpu" or not tensor.is_contiguous():
        raise ValueError(f"Expected contiguous CPU tensor, got device={tensor.device}, contiguous={tensor.is_contiguous()}")
    nbytes = int(tensor.numel()) * int(tensor.element_size())
    if nbytes == 0:
        return memoryview(bytearray())
    arr = (ctypes.c_ubyte * nbytes).from_address(int(tensor.data_ptr()))
    return memoryview(arr).cast("B")


def _ptr_memoryview(addr: int, nbytes: int) -> memoryview:
    """Zero-copy byte memoryview over a raw host pointer ``[addr, addr + nbytes)``."""
    n = int(nbytes)
    if n <= 0:
        return memoryview(bytearray())
    arr = (ctypes.c_ubyte * n).from_address(int(addr))
    return memoryview(arr).cast("B")


def _set_tcp_quickack(sock: socket.socket) -> None:
    quickack = getattr(socket, "TCP_QUICKACK", None)
    if quickack is not None:
        try:
            sock.setsockopt(socket.IPPROTO_TCP, quickack, 1)
        except OSError:
            pass


def _configure_low_latency_socket(
    sock: socket.socket,
    *,
    sndbuf_bytes: int = 4 * 1024 * 1024,
    rcvbuf_bytes: int = 4 * 1024 * 1024,
    busy_poll_us: int = 50,
) -> None:
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    _set_tcp_quickack(sock)
    if busy_poll_us > 0:
        try:
            sock.setsockopt(socket.SOL_SOCKET, _SO_BUSY_POLL, int(busy_poll_us))
        except OSError:
            pass
    for opt, val in ((socket.SO_SNDBUF, sndbuf_bytes), (socket.SO_RCVBUF, rcvbuf_bytes)):
        try:
            sock.setsockopt(socket.SOL_SOCKET, opt, int(val))
        except OSError:
            pass


def _send_all_mv(sock: socket.socket, data: bytes | bytearray | memoryview) -> None:
    mv = memoryview(data).cast("B")
    total = len(mv)
    sent = 0
    while sent < total:
        try:
            n = sock.send(mv[sent:])
        except InterruptedError:
            continue
        if n <= 0:
            raise ConnectionError(f"Socket closed while sending ({sent}/{total} bytes sent)")
        sent += n


def _recv_exact_into(sock: socket.socket, dst: bytearray | memoryview) -> None:
    mv = memoryview(dst).cast("B")
    total = len(mv)
    got = 0
    while got < total:
        try:
            n = sock.recv_into(mv[got:])
        except InterruptedError:
            continue
        if n <= 0:
            raise ConnectionError(f"Unexpected EOF on socket ({got}/{total} bytes received)")
        got += n
    _set_tcp_quickack(sock)


def _recv_exact_bytes(sock: socket.socket, nbytes: int) -> bytes:
    if nbytes <= 0:
        return b""
    buf = bytearray(nbytes)
    _recv_exact_into(sock, buf)
    return bytes(buf)


def enable_sm120_peer_access(
    dev_a: torch.device | int | str,
    dev_b: torch.device | int | str,
) -> bool:
    """Enable bidirectional intra-node CUDA P2P between two SM 120 GPUs via ``libcudart``.

    Returns ``True`` if direct P2P peer access is active in both directions, ``False`` if the
    hardware PCIe topology reports ``canAccessPeer == 0`` (in which case PyTorch still performs
    staged cross-GPU copies cleanly). Always fails closed on non-SM120 devices.
    """
    da = require_sm120_cuda(dev_a)
    db = require_sm120_cuda(dev_b)
    ia = 0 if da.index is None else int(da.index)
    ib = 0 if db.index is None else int(db.index)
    if ia == ib:
        return True

    lib = get_libcudart()
    can_ab = ctypes.c_int(0)
    can_ba = ctypes.c_int(0)
    check_cuda_rc(lib.cudaDeviceCanAccessPeer(ctypes.byref(can_ab), ia, ib), "cudaDeviceCanAccessPeer", lib=lib)
    check_cuda_rc(lib.cudaDeviceCanAccessPeer(ctypes.byref(can_ba), ib, ia), "cudaDeviceCanAccessPeer", lib=lib)
    if not (can_ab.value and can_ba.value):
        return False

    for src_idx, peer_idx in ((ia, ib), (ib, ia)):
        with torch.cuda.device(src_idx):
            rc = int(lib.cudaDeviceEnablePeerAccess(peer_idx, 0))
            if rc == _CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED:
                lib.cudaGetLastError()
            else:
                check_cuda_rc(rc, f"cudaDeviceEnablePeerAccess({src_idx}->{peer_idx})", lib=lib)
    return True


@dataclass(frozen=True)
class Ep4Topology:
    """Deterministic 2-node 4x RTX 5090 EP=4 expert partitioning topology."""

    world_size: int = 4
    n_routed_experts: int = 384
    rank_ranges: tuple[tuple[int, int], ...] = (
        (0, 96),
        (96, 192),
        (192, 288),
        (288, 384),
    )
    local_ranks: tuple[int, ...] = (0, 1)
    remote_ranks: tuple[int, ...] = (2, 3)

    def __post_init__(self) -> None:
        if self.world_size != len(self.rank_ranges):
            raise ValueError(f"world_size={self.world_size} != len(rank_ranges)={len(self.rank_ranges)}")
        cursor = 0
        for r, (lo, hi) in enumerate(self.rank_ranges):
            if lo != cursor or hi <= lo:
                raise ValueError(f"Non-contiguous or empty expert range for rank {r}: {(lo, hi)} (expected start {cursor})")
            cursor = hi
        if cursor != self.n_routed_experts:
            raise ValueError(f"rank_ranges cover {cursor} experts, expected n_routed_experts={self.n_routed_experts}")

    @classmethod
    def default_1214(cls, n_routed_experts: int = 384, world_size: int = 4) -> Ep4Topology:
        if world_size != 4:
            raise ValueError(f"Ep4Topology requires world_size=4, got {world_size}")
        if n_routed_experts <= 0 or (n_routed_experts % world_size) != 0:
            raise ValueError(f"n_routed_experts={n_routed_experts} must be a positive multiple of {world_size}")
        per = n_routed_experts // world_size
        ranges = tuple((r * per, (r + 1) * per) for r in range(world_size))
        return cls(
            world_size=world_size,
            n_routed_experts=n_routed_experts,
            rank_ranges=ranges,
            local_ranks=(0, 1),
            remote_ranks=(2, 3),
        )

    def range_for_rank(self, rank: int) -> tuple[int, int]:
        r = int(rank)
        if not (0 <= r < self.world_size):
            raise IndexError(f"EP rank {r} out of range [0, {self.world_size})")
        return self.rank_ranges[r]

    def rank_for_expert(self, expert_id: int) -> int:
        ei = int(expert_id)
        for r, (lo, hi) in enumerate(self.rank_ranges):
            if lo <= ei < hi:
                return r
        raise KeyError(f"expert_id={ei} out of range [0, {self.n_routed_experts})")

    def local_expert_range(self) -> tuple[int, int]:
        lo = min(self.rank_ranges[r][0] for r in self.local_ranks)
        hi = max(self.rank_ranges[r][1] for r in self.local_ranks)
        return (lo, hi)

    def remote_expert_range(self) -> tuple[int, int]:
        lo = min(self.rank_ranges[r][0] for r in self.remote_ranks)
        hi = max(self.rank_ranges[r][1] for r in self.remote_ranks)
        return (lo, hi)

    def is_remote_expert(self, expert_id: int) -> bool:
        lo, hi = self.remote_expert_range()
        ei = int(expert_id)
        return lo <= ei < hi

    def partition_expert_ids(self, expert_ids: Sequence[int]) -> dict[int, list[int]]:
        out: dict[int, list[int]] = {r: [] for r in range(self.world_size)}
        for eid in expert_ids:
            ei = int(eid)
            out[self.rank_for_expert(ei)].append(ei)
        return out


@dataclass(frozen=True)
class Ep4TransportStats:
    """Telemetry snapshot for ``SM120Ep4NodeTransport``."""

    role: str
    ep_dispatches: int
    ep_empty_skips: int
    ep_tx_bytes: int
    ep_rx_bytes: int
    ep_rail0_bytes: int
    ep_rail1_bytes: int
    ep_net_wait_ms: float
    ep_roundtrip_ms: float
    ep_overlap_saved_ms: float
    ep_worker_compute_ms: float
    ep_rtt_min_ms: float
    ep_rtt_avg_ms: float
    dual_rail_enabled: bool
    c_transport_enabled: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "ep_dispatches": self.ep_dispatches,
            "ep_empty_skips": self.ep_empty_skips,
            "ep_tx_bytes": self.ep_tx_bytes,
            "ep_rx_bytes": self.ep_rx_bytes,
            "ep_rail0_bytes": self.ep_rail0_bytes,
            "ep_rail1_bytes": self.ep_rail1_bytes,
            "ep_net_wait_ms": round(self.ep_net_wait_ms, 3),
            "ep_roundtrip_ms": round(self.ep_roundtrip_ms, 3),
            "ep_overlap_saved_ms": round(self.ep_overlap_saved_ms, 3),
            "ep_worker_compute_ms": round(self.ep_worker_compute_ms, 3),
            "ep_rtt_min_ms": round(self.ep_rtt_min_ms, 4),
            "ep_rtt_avg_ms": round(self.ep_rtt_avg_ms, 4),
            "dual_rail_enabled": self.dual_rail_enabled,
            "c_transport_enabled": self.c_transport_enabled,
        }


class Ep4RemoteDispatchRequest:
    """Async handle returned by ``SM120Ep4NodeTransport.dispatch_remote_async`` (backed by C pthread engine)."""

    def __init__(
        self,
        *,
        transport: SM120Ep4NodeTransport,
        seq_id: int,
        layer: int,
        m_tokens: int,
        dim: int,
        dispatch_t0_ns: int,
        out_i8: torch.Tensor,
        out_sc: torch.Tensor,
        h2d_event: torch.cuda.Event,
        skipped_empty: bool = False,
    ) -> None:
        self._transport = transport
        self.seq_id = int(seq_id)
        self.layer = int(layer)
        self.m_tokens = int(m_tokens)
        self.dim = int(dim)
        self._dispatch_t0_ns = int(dispatch_t0_ns)
        self._skipped_empty = bool(skipped_empty)
        self._error: BaseException | None = None
        self._has_output: bool = False
        self._h2d_event: torch.cuda.Event | None = h2d_event
        self._out_i8: torch.Tensor | None = out_i8
        self._out_sc: torch.Tensor | None = out_sc
        self._worker_compute_ms: float = 0.0
        self._waited: bool = bool(skipped_empty)

    def _ensure_waited(self) -> None:
        if self._waited:
            if self._error is not None:
                raise self._error
            return
        self._transport._complete_c_dispatch_request(self)
        if self._error is not None:
            raise self._error

    @property
    def has_output(self) -> bool:
        self._ensure_waited()
        return self._has_output

    def wait(
        self,
        *,
        target_device: torch.device | int | str | None = None,
        compute_stream: torch.cuda.Stream | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Wait for C busy-poll remote EP combine and synchronize H2D onto ``compute_stream``.

        Returns ``(y_remote_i8: [M, dim] int8, y_remote_sc: [M] float32)`` on ``target_device``
        (defaults to the transport's primary CUDA device). If no remote experts were active
        (``self.has_output == False``), returns zero-scale tensors so downstream ``4xi8`` SWAR
        residual add is a no-op (or caller may inspect ``req.has_output`` to skip the add).
        """
        self._ensure_waited()
        dev = self._transport.device if target_device is None else require_sm120_cuda(target_device)
        with allow_compiler_frontend("sm120_ep_transport.req_wait"), torch.cuda.device(dev):
            target_stream = compute_stream if compute_stream is not None else torch.cuda.current_stream(dev)
            if self._has_output and self._out_i8 is not None and self._out_sc is not None:
                if self._h2d_event is not None:
                    target_stream.wait_event(self._h2d_event)
                if self._out_i8.device != dev:
                    with torch.cuda.stream(target_stream):
                        return (
                            self._out_i8.to(device=dev, non_blocking=True),
                            self._out_sc.to(device=dev, non_blocking=True),
                        )
                return self._out_i8, self._out_sc
            return self._transport._zero_output_views(self.m_tokens, device=dev)


@dataclass
class Ep4WorkerDispatchPacket:
    """Received remote EP dispatch packet on the worker node (``ws-1``)."""

    seq_id: int
    layer: int
    m_tokens: int
    dim: int
    topk: int
    x_i8_pin: torch.Tensor
    x_sc_pin: torch.Tensor
    topk_indices_pin: torch.Tensor
    topk_weights_pin: torch.Tensor
    rank2_eids: tuple[int, ...] | None = None
    rank3_eids: tuple[int, ...] | None = None


class SM120Ep4NodeTransport:
    """Quantized ``INT8``-wire persistent C busy-poll TCP transport for 2-node 4x RTX 5090 EP=4.

    Auto-compiles ``csrc/sm120_ep4_transport.c`` and executes the framed ``INT8``-wire
    dispatch/combine hot path in pure C pthreads directly over ``cudaHostAlloc`` pinned
    host pointers with ZERO Python GIL acquisition, ``TCP_NODELAY``, per-recv ``TCP_QUICKACK``,
    best-effort ``SO_BUSY_POLL``, and adaptive ``MSG_DONTWAIT`` spin-polling before ``poll()``.
    """

    def __init__(
        self,
        *,
        role: Literal["coordinator", "worker"],
        primary_sock: socket.socket,
        secondary_sock: socket.socket | None,
        device: torch.device | int | str,
        topology: Ep4Topology,
        hidden_dim: int = 5120,
        topk: int = 6,
        max_tokens: int = 512,
        dual_rail_threshold_bytes: int = 65536,
        busy_spin_us: int = DEFAULT_EP4_C_BUSY_SPIN_US,
    ) -> None:
        if role not in ("coordinator", "worker"):
            raise ValueError(f"role must be 'coordinator' or 'worker', got {role!r}")
        self.role: Literal["coordinator", "worker"] = role
        self.device: torch.device = require_sm120_cuda(device)
        self.topology: Ep4Topology = topology
        self.hidden_dim: int = int(hidden_dim)
        self.topk: int = int(topk)
        self.dual_rail_threshold_bytes: int = int(dual_rail_threshold_bytes)
        self.busy_spin_us: int = max(0, int(busy_spin_us))

        self._c_lib, self.c_transport_so_path = get_sm120_ep4_c_lib()
        self._c_ctx: ctypes.c_void_p | None = None

        self._sock0: socket.socket = primary_sock
        self._sock1: socket.socket | None = secondary_sock
        _configure_low_latency_socket(self._sock0)
        if self._sock1 is not None:
            _configure_low_latency_socket(self._sock1)

        self._closed: bool = False
        self._seq_counter: int = 0
        self._io_lock = threading.Lock()
        self._stats_lock = threading.Lock()
        self._inflight_req: Ep4RemoteDispatchRequest | None = None

        # Telemetry
        self._ep_dispatches: int = 0
        self._ep_empty_skips: int = 0
        self._ep_tx_bytes: int = 0
        self._ep_rx_bytes: int = 0
        self._ep_rail0_bytes: int = 0
        self._ep_rail1_bytes: int = 0
        self._ep_net_wait_ms: float = 0.0
        self._ep_roundtrip_ms: float = 0.0
        self._ep_overlap_saved_ms: float = 0.0
        self._ep_worker_compute_ms: float = 0.0
        self._ep_rtt_min_ms: float = 0.0

        # Dedicated CUDA copy streams + pre-allocated pinned host & GPU staging buffers.
        self._max_tokens: int = 0
        self._extra_d2h_ctx: dict[torch.device, tuple[torch.cuda.Stream, torch.cuda.Event, torch.cuda.Event]] = {}
        self._extra_h2d_ctx: dict[
            torch.device,
            tuple[torch.cuda.Stream, torch.cuda.Event, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        ] = {}

        with torch.cuda.device(self.device):
            self.d2h_stream: torch.cuda.Stream = torch.cuda.Stream(device=self.device)
            self.h2d_stream: torch.cuda.Stream = torch.cuda.Stream(device=self.device)
            self._d2h_ready_ev: torch.cuda.Event = torch.cuda.Event(enable_timing=False)
            self._d2h_done_ev: torch.cuda.Event = torch.cuda.Event(enable_timing=False)
            self._h2d_done_ev: torch.cuda.Event = torch.cuda.Event(enable_timing=False)
            # Materialize underlying cudaEvent_t handle immediately (PyTorch creates events lazily).
            self._h2d_done_ev.record(self.h2d_stream)
            self._d2h_done_ev.record(self.d2h_stream)
        self._alloc_staging(max(1, int(max_tokens)))

        # Reusable ctypes structs (zero per-layer ctypes allocation on hot decode path).
        self._c_async_req = _Ep4DispatchAsyncReq()
        self._c_comb_res = _Ep4CombineResult()
        self._c_recv_res = _Ep4WorkerRecvResult()
        self._c_send_stats = _Ep4SendStats()
        self._c_max_rank_ids = 128
        self._c_r2_ids = (ctypes.c_int32 * self._c_max_rank_ids)()
        self._c_r3_ids = (ctypes.c_int32 * self._c_max_rank_ids)()

        fn_set_dev, fn_ev_query, fn_ev_sync, fn_ev_rec, fn_memcpy_async = _resolve_libcudart_fn_ptrs()
        c_role = _EP4_C_ROLE_COORDINATOR if self.role == "coordinator" else _EP4_C_ROLE_WORKER
        fd0 = int(self._sock0.fileno())
        fd1 = int(self._sock1.fileno()) if self._sock1 is not None else -1
        ctx = self._c_lib.ep4_c_create(
            c_role,
            fd0,
            fd1,
            int(self.dual_rail_threshold_bytes),
            int(self.busy_spin_us),
            fn_set_dev,
            fn_ev_query,
            fn_ev_sync,
            fn_ev_rec,
            fn_memcpy_async,
        )
        if not ctx:
            raise RuntimeError(
                f"ep4_c_create failed for role={self.role!r} (fd0={fd0}, fd1={fd1}); "
                "refusing silent fallback to Python sockets."
            )
        self._c_ctx = ctypes.c_void_p(ctx)

    @classmethod
    def listen_coordinator(
        cls,
        *,
        bind_primary: tuple[str, int] = (DEFAULT_WS2_PRIMARY_IP, DEFAULT_EP_PORT),
        bind_secondary: tuple[str, int] | None = None,
        device: torch.device | int | str = 0,
        topology: Ep4Topology | None = None,
        hidden_dim: int = 5120,
        topk: int = 6,
        max_tokens: int = 512,
        accept_timeout_s: float = 120.0,
        dual_rail_threshold_bytes: int = 65536,
    ) -> SM120Ep4NodeTransport:
        """Bind on ``ws-2`` and accept the persistent EP=4 connection from ``ws-1``."""
        dev = require_sm120_cuda(device)
        topo = topology if topology is not None else Ep4Topology.default_1214()

        srv0 = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv0.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv0.settimeout(float(accept_timeout_s))
        srv1: socket.socket | None = None
        conn0: socket.socket | None = None
        conn1: socket.socket | None = None
        try:
            srv0.bind(bind_primary)
            srv0.listen(2)
            if bind_secondary is not None:
                srv1 = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                srv1.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                srv1.settimeout(float(accept_timeout_s))
                srv1.bind(bind_secondary)
                srv1.listen(2)

            conn0, _ = srv0.accept()
            conn0.settimeout(None)
            _configure_low_latency_socket(conn0)

            if srv1 is not None:
                conn1, _ = srv1.accept()
                conn1.settimeout(None)
                _configure_low_latency_socket(conn1)

            # Exchange HELLO handshake verifying matching geometry & remote expert range.
            rem_lo, rem_hi = topo.remote_expert_range()
            hello_body = _EP_HELLO_STRUCT.pack(
                int(hidden_dim), int(topk), int(topo.n_routed_experts), int(rem_lo), int(rem_hi), int(max_tokens)
            )
            flags = _EP_FLAG_DUAL_RAIL if conn1 is not None else 0
            hdr = _EP_HDR_STRUCT.pack(_EP_MAGIC, _EP_VERSION, _EP_MSG_HELLO, flags, 0, 0, 0, int(hidden_dim), int(topk), 0, 0.0)
            _send_all_mv(conn0, hdr)
            _send_all_mv(conn0, hello_body)

            ack_raw = _recv_exact_bytes(conn0, _EP_HDR_STRUCT.size)
            magic, ver, mtype, _rf, _seq, _l, _m, r_dim, r_topk, _aux, _ms = _EP_HDR_STRUCT.unpack(ack_raw)
            if magic != _EP_MAGIC or ver != _EP_VERSION or mtype != _EP_MSG_ACK:
                raise RuntimeError(f"Invalid EP4 handshake response from worker: magic={magic!r}, ver={ver}, type={mtype}")
            if r_dim != int(hidden_dim) or r_topk != int(topk):
                raise ValueError(
                    f"EP4 handshake geometry mismatch: worker reported dim={r_dim}, topk={r_topk}, "
                    f"expected dim={hidden_dim}, topk={topk}"
                )

            transport = cls(
                role="coordinator",
                primary_sock=conn0,
                secondary_sock=conn1,
                device=dev,
                topology=topo,
                hidden_dim=hidden_dim,
                topk=topk,
                max_tokens=max_tokens,
                dual_rail_threshold_bytes=dual_rail_threshold_bytes,
            )
            conn0 = None
            conn1 = None
            return transport
        finally:
            for s in (conn0, conn1, srv0, srv1):
                if s is not None:
                    try:
                        s.close()
                    except OSError:
                        pass

    @classmethod
    def connect_worker(
        cls,
        *,
        connect_primary: tuple[str, int] = (DEFAULT_WS2_PRIMARY_IP, DEFAULT_EP_PORT),
        connect_secondary: tuple[str, int] | None = None,
        device: torch.device | int | str = 0,
        topology: Ep4Topology | None = None,
        connect_timeout_s: float = 120.0,
        dual_rail_threshold_bytes: int = 65536,
    ) -> SM120Ep4NodeTransport:
        """Connect from ``ws-1`` EP worker to ``ws-2`` coordinator with bounded retry."""
        dev = require_sm120_cuda(device)
        deadline = time.monotonic() + float(connect_timeout_s)

        def _connect_retry(addr: tuple[str, int]) -> socket.socket:
            last_err: OSError | None = None
            while True:
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                try:
                    rem = max(0.5, deadline - time.monotonic())
                    sock.settimeout(min(5.0, rem))
                    sock.connect(addr)
                    sock.settimeout(None)
                    _configure_low_latency_socket(sock)
                    return sock
                except OSError as exc:
                    last_err = exc
                    try:
                        sock.close()
                    except OSError:
                        pass
                    if time.monotonic() >= deadline:
                        raise ConnectionError(f"Failed to connect to EP4 coordinator at {addr}: {last_err}") from last_err
                    time.sleep(0.1)

        conn0: socket.socket | None = None
        conn1: socket.socket | None = None
        try:
            conn0 = _connect_retry(connect_primary)
            if connect_secondary is not None:
                conn1 = _connect_retry(connect_secondary)

            hdr_raw = _recv_exact_bytes(conn0, _EP_HDR_STRUCT.size)
            magic, ver, mtype, _rf, _seq, _l, _m, _dim, _topk, _aux, _ms = _EP_HDR_STRUCT.unpack(hdr_raw)
            if magic != _EP_MAGIC or ver != _EP_VERSION or mtype != _EP_MSG_HELLO:
                raise RuntimeError(f"Invalid EP4 HELLO from coordinator: magic={magic!r}, ver={ver}, type={mtype}")
            body_raw = _recv_exact_bytes(conn0, _EP_HELLO_STRUCT.size)
            h_dim, h_topk, h_nexp, h_rem_lo, h_rem_hi, h_max_tok = _EP_HELLO_STRUCT.unpack(body_raw)

            topo = topology if topology is not None else Ep4Topology.default_1214(n_routed_experts=int(h_nexp))
            if topo.remote_expert_range() != (int(h_rem_lo), int(h_rem_hi)):
                raise ValueError(
                    f"EP4 remote expert range mismatch: coordinator={h_rem_lo}..{h_rem_hi}, "
                    f"worker topology={topo.remote_expert_range()}"
                )

            ack_hdr = _EP_HDR_STRUCT.pack(
                _EP_MAGIC, _EP_VERSION, _EP_MSG_ACK, 0, 0, 0, 0, int(h_dim), int(h_topk), 0, 0.0
            )
            _send_all_mv(conn0, ack_hdr)

            transport = cls(
                role="worker",
                primary_sock=conn0,
                secondary_sock=conn1,
                device=dev,
                topology=topo,
                hidden_dim=int(h_dim),
                topk=int(h_topk),
                max_tokens=int(h_max_tok),
                dual_rail_threshold_bytes=dual_rail_threshold_bytes,
            )
            conn0 = None
            conn1 = None
            return transport
        finally:
            for s in (conn0, conn1):
                if s is not None:
                    try:
                        s.close()
                    except OSError:
                        pass

    def _alloc_staging(self, max_tokens: int) -> None:
        m = max(1, int(max_tokens))
        if m <= self._max_tokens:
            return
        d = self.hidden_dim
        k = self.topk
        with allow_compiler_frontend("sm120_ep_transport.alloc_staging"):
            self._tx_x_i8_pin = _alloc_pinned_u8(m * d).view(torch.int8).view(m, d)
            self._tx_x_sc_pin = _alloc_pinned_u8(m * 4).view(torch.float32).view(m)
            self._tx_idx_pin = _alloc_pinned_u8(m * k * 4).view(torch.int32).view(m, k)
            self._tx_w_pin = _alloc_pinned_u8(m * k * 4).view(torch.float32).view(m, k)

            self._rx_y_i8_pin = _alloc_pinned_u8(m * d).view(torch.int8).view(m, d)
            self._rx_y_sc_pin = _alloc_pinned_u8(m * 4).view(torch.float32).view(m)

            with torch.cuda.device(self.device):
                self._rx_y_i8_gpu = torch.empty((m, d), dtype=torch.int8, device=self.device)
                self._rx_y_sc_gpu = torch.empty((m,), dtype=torch.float32, device=self.device)
                self._zero_y_i8_gpu = torch.zeros((m, d), dtype=torch.int8, device=self.device)
                self._zero_y_sc_gpu = torch.zeros((m,), dtype=torch.float32, device=self.device)
        self._max_tokens = m

    def _get_h2d_ctx(
        self, dev: torch.device
    ) -> tuple[torch.cuda.Stream, torch.cuda.Event, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if dev == self.device:
            return (
                self.h2d_stream,
                self._h2d_done_ev,
                self._rx_y_i8_gpu,
                self._rx_y_sc_gpu,
                self._zero_y_i8_gpu,
                self._zero_y_sc_gpu,
            )
        ctx = self._extra_h2d_ctx.get(dev)
        if ctx is None or int(ctx[2].size(0)) < self._max_tokens:
            m = self._max_tokens
            d = self.hidden_dim
            with allow_compiler_frontend("sm120_ep_transport.extra_h2d"), torch.cuda.device(dev):
                st = ctx[0] if ctx is not None else torch.cuda.Stream(device=dev)
                ev = ctx[1] if ctx is not None else torch.cuda.Event(enable_timing=False)
                if ctx is None:
                    ev.record(st)
                rx_i8 = torch.empty((m, d), dtype=torch.int8, device=dev)
                rx_sc = torch.empty((m,), dtype=torch.float32, device=dev)
                z_i8 = torch.zeros((m, d), dtype=torch.int8, device=dev)
                z_sc = torch.zeros((m,), dtype=torch.float32, device=dev)
                ctx = (st, ev, rx_i8, rx_sc, z_i8, z_sc)
                self._extra_h2d_ctx[dev] = ctx
        return ctx

    def _get_d2h_ctx(self, dev: torch.device) -> tuple[torch.cuda.Stream, torch.cuda.Event, torch.cuda.Event]:
        if dev == self.device:
            return self.d2h_stream, self._d2h_ready_ev, self._d2h_done_ev
        ctx = self._extra_d2h_ctx.get(dev)
        if ctx is None:
            with torch.cuda.device(dev):
                ctx = (
                    torch.cuda.Stream(device=dev),
                    torch.cuda.Event(enable_timing=False),
                    torch.cuda.Event(enable_timing=False),
                )
            self._extra_d2h_ctx[dev] = ctx
        return ctx

    def _zero_output_views(
        self, m_tokens: int, *, device: torch.device | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if m_tokens > self._max_tokens:
            self._alloc_staging(m_tokens)
        dev = self.device if device is None else device
        _st, _ev, _rx_i8, _rx_sc, z_i8, z_sc = self._get_h2d_ctx(dev)
        return z_i8[:m_tokens], z_sc[:m_tokens]

    def _record_wait_timing(
        self,
        *,
        wait_ms: float,
        roundtrip_ms: float,
        overlap_saved_ms: float,
        worker_compute_ms: float,
    ) -> None:
        with self._stats_lock:
            self._ep_net_wait_ms += float(wait_ms)
            self._ep_roundtrip_ms += float(roundtrip_ms)
            self._ep_overlap_saved_ms += float(overlap_saved_ms)
            self._ep_worker_compute_ms += float(worker_compute_ms)
            if self._ep_rtt_min_ms == 0.0 or roundtrip_ms < self._ep_rtt_min_ms:
                self._ep_rtt_min_ms = float(roundtrip_ms)

    def _drain_inflight_req(self) -> None:
        req = self._inflight_req
        if req is not None and not req._waited:
            self._complete_c_dispatch_request(req)

    def _complete_c_dispatch_request(self, req: Ep4RemoteDispatchRequest) -> None:
        if req._waited:
            return
        if self._c_ctx is None:
            req._error = RuntimeError("SM120Ep4NodeTransport C context is closed")
            req._waited = True
            return
        res = self._c_comb_res
        wait_t0_ns = int(self._c_lib.ep4_c_now_ns())
        rc = int(self._c_lib.ep4_c_wait_combine_async(self._c_ctx, ctypes.byref(res)))
        wait_end_ns = int(self._c_lib.ep4_c_now_ns())
        wait_ms = max(0.0, (wait_end_ns - wait_t0_ns) * 1e-6)
        req._waited = True
        if self._inflight_req is req:
            self._inflight_req = None

        if rc != _EP4_C_OK:
            try:
                _raise_ep4_c_error("ep4_c_wait_combine_async", rc, int(res.err_code))
            except BaseException as exc:
                req._error = exc
                return

        if res.skipped_empty:
            req._skipped_empty = True
            req._has_output = False
            req._out_i8 = None
            req._out_sc = None
            req._h2d_event = None
            with self._stats_lock:
                self._ep_empty_skips += 1
            return

        req._has_output = bool(res.has_output)
        req._worker_compute_ms = float(res.worker_compute_ms)
        if not req._has_output:
            req._out_i8 = None
            req._out_sc = None
            req._h2d_event = None

        rt_ms = max(0.0, (int(res.io_done_ns) - req._dispatch_t0_ns) * 1e-6)
        overlap_ms = max(0.0, rt_ms - wait_ms)
        with self._stats_lock:
            self._ep_dispatches += 1
            self._ep_tx_bytes += int(res.tx_bytes)
            self._ep_rx_bytes += int(res.rx_bytes)
            self._ep_rail0_bytes += int(res.rail0_bytes)
            self._ep_rail1_bytes += int(res.rail1_bytes)
            self._ep_net_wait_ms += wait_ms
            self._ep_roundtrip_ms += rt_ms
            self._ep_overlap_saved_ms += overlap_ms
            self._ep_worker_compute_ms += req._worker_compute_ms
            if self._ep_rtt_min_ms == 0.0 or rt_ms < self._ep_rtt_min_ms:
                self._ep_rtt_min_ms = rt_ms

    def dispatch_remote_async(
        self,
        layer: int,
        x_i8: torch.Tensor,
        x_sc: torch.Tensor,
        topk_indices: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        compute_stream: torch.cuda.Stream | None = None,
        force_roundtrip: bool = False,
        target_device: torch.device | int | str | None = None,
        out_i8: torch.Tensor | None = None,
        out_sc: torch.Tensor | None = None,
    ) -> Ep4RemoteDispatchRequest:
        """Asynchronously send compact ``INT8`` activations + routing metadata to ``ws-1`` via C pthread.

        Enqueues async D2H on ``d2h_stream`` and hands the pinned pointers + CUDA event directly
        to the GIL-free C busy-poll I/O thread, returning in <2 us so ``ws-2`` executes local
        experts ``0..191`` + ``shared_expert`` in parallel with zero GIL contention.
        """
        if self._closed or self._c_ctx is None:
            raise RuntimeError("SM120Ep4NodeTransport is closed")
        if self.role != "coordinator":
            raise RuntimeError("dispatch_remote_async may only be called on the coordinator transport")
        if x_i8.dtype != torch.int8 or x_i8.ndim != 2 or int(x_i8.size(1)) != self.hidden_dim:
            raise ValueError(f"Expected x_i8 [M, {self.hidden_dim}] int8, got {tuple(x_i8.shape)} {x_i8.dtype}")
        m_tokens = int(x_i8.size(0))
        if x_sc.dtype != torch.float32 or tuple(x_sc.shape) != (m_tokens,):
            raise ValueError(f"Expected x_sc [{m_tokens}] float32, got {tuple(x_sc.shape)} {x_sc.dtype}")
        if tuple(topk_indices.shape) != (m_tokens, self.topk):
            raise ValueError(f"Expected topk_indices [{m_tokens}, {self.topk}], got {tuple(topk_indices.shape)}")
        if tuple(topk_weights.shape) != (m_tokens, self.topk):
            raise ValueError(f"Expected topk_weights [{m_tokens}, {self.topk}], got {tuple(topk_weights.shape)}")

        self._drain_inflight_req()
        self._c_lib.ep4_c_wait_tx_free(self._c_ctx)
        if m_tokens > self._max_tokens:
            self._alloc_staging(m_tokens)

        self._seq_counter += 1
        seq_id = self._seq_counter
        t0_ns = int(self._c_lib.ep4_c_now_ns())

        src_dev = x_i8.device if x_i8.device.type == "cuda" else self.device
        tgt_dev = src_dev if target_device is None else require_sm120_cuda(target_device)
        h2d_st, h2d_ev, rx_i8_g, rx_sc_g, _z0, _z1 = self._get_h2d_ctx(tgt_dev)
        if (
            out_i8 is not None
            and out_sc is not None
            and out_i8.device == tgt_dev
            and out_sc.device == tgt_dev
            and out_i8.is_contiguous()
            and out_sc.is_contiguous()
            and tuple(out_i8.shape) == (m_tokens, self.hidden_dim)
            and tuple(out_sc.shape) == (m_tokens,)
        ):
            dst_i8 = out_i8
            dst_sc = out_sc
        else:
            dst_i8 = rx_i8_g[:m_tokens]
            dst_sc = rx_sc_g[:m_tokens]

        with allow_compiler_frontend("sm120_ep_transport.dispatch_async"), torch.cuda.device(src_dev):
            src_stream = compute_stream if compute_stream is not None else torch.cuda.current_stream(src_dev)
            copy_stream, ready_ev, done_ev = self._get_d2h_ctx(src_dev)
            ready_ev.record(src_stream)
            copy_stream.wait_event(ready_ev)

            x_i8_c = x_i8 if x_i8.is_contiguous() else x_i8.contiguous()
            x_sc_c = x_sc if x_sc.is_contiguous() else x_sc.contiguous()
            idx_c = (
                topk_indices
                if (topk_indices.dtype == torch.int32 and topk_indices.is_contiguous())
                else topk_indices.to(dtype=torch.int32).contiguous()
            )
            w_c = (
                topk_weights
                if (topk_weights.dtype == torch.float32 and topk_weights.is_contiguous())
                else topk_weights.to(dtype=torch.float32).contiguous()
            )

            with torch.cuda.stream(copy_stream):
                self._tx_x_i8_pin[:m_tokens].copy_(x_i8_c, non_blocking=True)
                self._tx_x_sc_pin[:m_tokens].copy_(x_sc_c, non_blocking=True)
                self._tx_idx_pin[:m_tokens].copy_(idx_c, non_blocking=True)
                self._tx_w_pin[:m_tokens].copy_(w_c, non_blocking=True)
                done_ev.record(copy_stream)

        rem_lo, rem_hi = self.topology.remote_expert_range()
        c_req = self._c_async_req
        c_req.seq_id = seq_id
        c_req.layer = int(layer)
        c_req.m_tokens = m_tokens
        c_req.dim = self.hidden_dim
        c_req.topk = self.topk
        c_req.force_roundtrip = 1 if force_roundtrip else 0
        c_req.rem_lo = int(rem_lo)
        c_req.rem_hi = int(rem_hi)
        c_req.target_dev_idx = 0 if tgt_dev.index is None else int(tgt_dev.index)
        c_req.d2h_done_ev = int(done_ev.cuda_event)
        c_req.x_i8_ptr = int(self._tx_x_i8_pin.data_ptr())
        c_req.x_sc_ptr = int(self._tx_x_sc_pin.data_ptr())
        c_req.idx_ptr = int(self._tx_idx_pin.data_ptr())
        c_req.w_ptr = int(self._tx_w_pin.data_ptr())
        c_req.y_i8_ptr = int(self._rx_y_i8_pin.data_ptr())
        c_req.y_sc_ptr = int(self._rx_y_sc_pin.data_ptr())
        c_req.dst_gpu_y_i8_ptr = int(dst_i8.data_ptr())
        c_req.dst_gpu_y_sc_ptr = int(dst_sc.data_ptr())
        c_req.h2d_stream = int(h2d_st.cuda_stream)
        c_req.h2d_done_ev = int(h2d_ev.cuda_event)

        rc = int(self._c_lib.ep4_c_submit_dispatch_async(self._c_ctx, ctypes.byref(c_req)))
        if rc != _EP4_C_OK:
            _raise_ep4_c_error("ep4_c_submit_dispatch_async", rc, 0)

        req = Ep4RemoteDispatchRequest(
            transport=self,
            seq_id=seq_id,
            layer=int(layer),
            m_tokens=m_tokens,
            dim=self.hidden_dim,
            dispatch_t0_ns=t0_ns,
            out_i8=dst_i8,
            out_sc=dst_sc,
            h2d_event=h2d_ev,
        )
        self._inflight_req = req
        return req

    def ping_int8_wire(
        self,
        x_i8: torch.Tensor,
        x_sc: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, float]:
        """Standalone GPU-to-GPU bit-exact ``INT8``-wire C busy-poll round-trip & RTT test."""
        if self._closed or self._c_ctx is None or self.role != "coordinator":
            raise RuntimeError("ping_int8_wire requires an open coordinator transport")
        if x_i8.dtype != torch.int8 or x_i8.ndim != 2 or int(x_i8.size(1)) != self.hidden_dim:
            raise ValueError(f"Expected x_i8 [M, {self.hidden_dim}] int8, got {tuple(x_i8.shape)} {x_i8.dtype}")
        m_tokens = int(x_i8.size(0))
        if x_sc.dtype != torch.float32 or tuple(x_sc.shape) != (m_tokens,):
            raise ValueError(f"Expected x_sc [{m_tokens}] float32, got {tuple(x_sc.shape)} {x_sc.dtype}")
        if m_tokens > self._max_tokens:
            self._alloc_staging(m_tokens)

        with self._io_lock, allow_compiler_frontend("sm120_ep_transport.ping"), torch.cuda.device(self.device):
            self._drain_inflight_req()
            self._seq_counter += 1
            seq_id = self._seq_counter
            x_i8_c = x_i8.contiguous()
            x_sc_c = x_sc.contiguous()
            t0 = time.perf_counter()

            with torch.cuda.stream(self.d2h_stream):
                self._tx_x_i8_pin[:m_tokens].copy_(x_i8_c, non_blocking=True)
                self._tx_x_sc_pin[:m_tokens].copy_(x_sc_c, non_blocking=True)
            self.d2h_stream.synchronize()

            c_err = ctypes.c_int(0)
            rc = int(
                self._c_lib.ep4_c_ping_roundtrip(
                    self._c_ctx,
                    seq_id,
                    m_tokens,
                    self.hidden_dim,
                    self.topk,
                    int(self._tx_x_i8_pin.data_ptr()),
                    int(self._tx_x_sc_pin.data_ptr()),
                    int(self._rx_y_i8_pin.data_ptr()),
                    int(self._rx_y_sc_pin.data_ptr()),
                    ctypes.byref(c_err),
                )
            )
            if rc != _EP4_C_OK:
                _raise_ep4_c_error("ep4_c_ping_roundtrip", rc, int(c_err.value))

            with torch.cuda.stream(self.h2d_stream):
                self._rx_y_i8_gpu[:m_tokens].copy_(self._rx_y_i8_pin[:m_tokens], non_blocking=True)
                self._rx_y_sc_gpu[:m_tokens].copy_(self._rx_y_sc_pin[:m_tokens], non_blocking=True)
            self.h2d_stream.synchronize()
            rtt_ms = (time.perf_counter() - t0) * 1000.0
            return self._rx_y_i8_gpu[:m_tokens].clone(), self._rx_y_sc_gpu[:m_tokens].clone(), rtt_ms

    def query_worker_stats(self) -> dict[str, Any]:
        """Request JSON telemetry snapshot from the remote worker over the EP control channel."""
        if self._closed or self.role != "coordinator":
            raise RuntimeError("query_worker_stats requires an open coordinator transport")
        with self._io_lock:
            self._drain_inflight_req()
            self._seq_counter += 1
            seq_id = self._seq_counter
            hdr = _EP_HDR_STRUCT.pack(
                _EP_MAGIC, _EP_VERSION, _EP_MSG_GET_STATS, 0, seq_id, 0, 0, 0, 0, 0, 0.0
            )
            _send_all_mv(self._sock0, hdr)
            resp_raw = _recv_exact_bytes(self._sock0, _EP_HDR_STRUCT.size)
            magic, ver, mtype, _rf, rseq, _l, payload_len, _dim, _tk, _aux, _ms = _EP_HDR_STRUCT.unpack(resp_raw)
            if magic != _EP_MAGIC or ver != _EP_VERSION or mtype != _EP_MSG_STATS_RESP or rseq != seq_id:
                raise RuntimeError(f"Invalid STATS_RESP header: {(magic, ver, mtype, rseq)}")
            body = _recv_exact_bytes(self._sock0, int(payload_len))
            return json.loads(body.decode("utf-8"))

    def reset_worker_stats(self) -> None:
        """Reset remote worker cache and transport telemetry counters."""
        if self._closed or self.role != "coordinator":
            raise RuntimeError("reset_worker_stats requires an open coordinator transport")
        with self._io_lock:
            self._drain_inflight_req()
            self._seq_counter += 1
            seq_id = self._seq_counter
            hdr = _EP_HDR_STRUCT.pack(
                _EP_MAGIC, _EP_VERSION, _EP_MSG_RESET_STATS, 0, seq_id, 0, 0, 0, 0, 0, 0.0
            )
            _send_all_mv(self._sock0, hdr)
            resp_raw = _recv_exact_bytes(self._sock0, _EP_HDR_STRUCT.size)
            magic, ver, mtype, _rf, rseq, *_ = _EP_HDR_STRUCT.unpack(resp_raw)
            if magic != _EP_MAGIC or ver != _EP_VERSION or mtype != _EP_MSG_ACK or rseq != seq_id:
                raise RuntimeError(f"Invalid ACK for RESET_STATS: {(magic, ver, mtype, rseq)}")

    def send_shutdown(self) -> None:
        """Cleanly signal the remote worker loop to exit."""
        if self._closed or self.role != "coordinator":
            return
        with self._io_lock:
            self._drain_inflight_req()
            self._seq_counter += 1
            hdr = _EP_HDR_STRUCT.pack(
                _EP_MAGIC, _EP_VERSION, _EP_MSG_SHUTDOWN, 0, self._seq_counter, 0, 0, 0, 0, 0, 0.0
            )
            try:
                _send_all_mv(self._sock0, hdr)
            except OSError:
                pass

    def serve_worker_loop(
        self,
        dispatch_handler: Callable[[Ep4WorkerDispatchPacket], tuple[Any, ...]],
        *,
        stats_provider: Callable[[], dict[str, Any]] | None = None,
        reset_stats_cb: Callable[[], None] | None = None,
    ) -> None:
        """Blocking C busy-poll worker event loop on ``ws-1`` handling dispatches, pings, stats, and shutdown.

        Uses ``ep4_c_recv_dispatch`` / ``ep4_c_send_combine`` in pure C (ZERO Python GIL during
        socket polling and CUDA event sync) directly over ``cudaHostAlloc`` pinned staging memory.
        """
        if self._closed or self._c_ctx is None or self.role != "worker":
            raise RuntimeError("serve_worker_loop requires an open worker transport")

        r2_lo, r2_hi = self.topology.range_for_rank(2)
        r3_lo, r3_hi = self.topology.range_for_rank(3)
        recv_res = self._c_recv_res
        send_stats = self._c_send_stats
        c_err = ctypes.c_int(0)

        while not self._closed:
            rc = int(
                self._c_lib.ep4_c_recv_dispatch(
                    self._c_ctx,
                    int(self._max_tokens),
                    int(self.hidden_dim),
                    int(self.topk),
                    int(self._tx_x_i8_pin.data_ptr()),
                    int(self._tx_x_sc_pin.data_ptr()),
                    int(self._tx_idx_pin.data_ptr()),
                    int(self._tx_w_pin.data_ptr()),
                    int(r2_lo),
                    int(r2_hi),
                    int(r3_lo),
                    int(r3_hi),
                    self._c_r2_ids,
                    self._c_r3_ids,
                    int(self._c_max_rank_ids),
                    ctypes.byref(recv_res),
                )
            )
            if rc == _EP4_C_ERR_EOF or rc == _EP4_C_ERR_CLOSED:
                return
            if rc == _EP4_C_ERR_NEED_GROW:
                m_need = int(recv_res.m_tokens)
                self._alloc_staging(m_need)
                rc = int(
                    self._c_lib.ep4_c_recv_dispatch_body(
                        self._c_ctx,
                        int(recv_res.msg_type),
                        int(recv_res.flags),
                        int(recv_res.seq_id),
                        m_need,
                        int(recv_res.dim),
                        int(recv_res.topk),
                        int(self._tx_x_i8_pin.data_ptr()),
                        int(self._tx_x_sc_pin.data_ptr()),
                        int(self._tx_idx_pin.data_ptr()),
                        int(self._tx_w_pin.data_ptr()),
                        int(r2_lo),
                        int(r2_hi),
                        int(r3_lo),
                        int(r3_hi),
                        self._c_r2_ids,
                        self._c_r3_ids,
                        int(self._c_max_rank_ids),
                        ctypes.byref(recv_res),
                    )
                )
            if rc != _EP4_C_OK:
                if rc == _EP4_C_ERR_EOF or rc == _EP4_C_ERR_CLOSED:
                    return
                _raise_ep4_c_error("ep4_c_recv_dispatch", rc, int(recv_res.err_code))

            mtype = int(recv_res.msg_type)
            seq_id = int(recv_res.seq_id)
            layer = int(recv_res.layer)
            m_tokens = int(recv_res.m_tokens)
            dim = int(recv_res.dim)
            topk = int(recv_res.topk)

            if mtype == _EP_MSG_SHUTDOWN:
                return

            if mtype == _EP_MSG_PING:
                x_i8_pin = self._tx_x_i8_pin[:m_tokens]
                x_sc_pin = self._tx_x_sc_pin[:m_tokens]
                # Round-trip through ws-1 GPU H2D -> D2H to prove real GPU-to-GPU bit-exact INT8 wire.
                with allow_compiler_frontend("sm120_ep_transport.worker_pong"), torch.cuda.device(self.device):
                    g_i8 = self._rx_y_i8_gpu[:m_tokens]
                    g_sc = self._rx_y_sc_gpu[:m_tokens]
                    with torch.cuda.stream(self.h2d_stream):
                        g_i8.copy_(x_i8_pin, non_blocking=True)
                        g_sc.copy_(x_sc_pin, non_blocking=True)
                        self._rx_y_i8_pin[:m_tokens].copy_(g_i8, non_blocking=True)
                        self._rx_y_sc_pin[:m_tokens].copy_(g_sc, non_blocking=True)
                    self.h2d_stream.synchronize()
                rc_p = int(
                    self._c_lib.ep4_c_send_pong(
                        self._c_ctx,
                        seq_id,
                        m_tokens,
                        dim,
                        topk,
                        int(self._rx_y_i8_pin.data_ptr()),
                        int(self._rx_y_sc_pin.data_ptr()),
                        ctypes.byref(c_err),
                    )
                )
                if rc_p != _EP4_C_OK:
                    _raise_ep4_c_error("ep4_c_send_pong", rc_p, int(c_err.value))
                continue

            if mtype == _EP_MSG_GET_STATS:
                payload_obj = stats_provider() if stats_provider is not None else {}
                payload_obj = {**payload_obj, "ep_transport": self.stats().to_dict()}
                body = json.dumps(payload_obj).encode("utf-8")
                shdr = _EP_HDR_STRUCT.pack(
                    _EP_MAGIC, _EP_VERSION, _EP_MSG_STATS_RESP, _EP_FLAG_HAS_PAYLOAD, seq_id, 0, len(body), 0, 0, 0, 0.0
                )
                _send_all_mv(self._sock0, shdr)
                _send_all_mv(self._sock0, body)
                continue

            if mtype == _EP_MSG_RESET_STATS:
                self.reset_stats()
                if reset_stats_cb is not None:
                    reset_stats_cb()
                ahdr = _EP_HDR_STRUCT.pack(
                    _EP_MAGIC, _EP_VERSION, _EP_MSG_ACK, 0, seq_id, 0, 0, self.hidden_dim, self.topk, 0, 0.0
                )
                _send_all_mv(self._sock0, ahdr)
                continue

            if mtype != _EP_MSG_DISPATCH:
                raise RuntimeError(f"Unsupported EP4 message type {mtype} on worker")

            c2 = int(recv_res.rank2_count)
            c3 = int(recv_res.rank3_count)
            r2_eids: tuple[int, ...] | None = (
                tuple(int(self._c_r2_ids[i]) for i in range(c2)) if c2 <= self._c_max_rank_ids else None
            )
            r3_eids: tuple[int, ...] | None = (
                tuple(int(self._c_r3_ids[i]) for i in range(c3)) if c3 <= self._c_max_rank_ids else None
            )

            pkt = Ep4WorkerDispatchPacket(
                seq_id=seq_id,
                layer=layer,
                m_tokens=m_tokens,
                dim=dim,
                topk=topk,
                x_i8_pin=self._tx_x_i8_pin[:m_tokens],
                x_sc_pin=self._tx_x_sc_pin[:m_tokens],
                topk_indices_pin=self._tx_idx_pin[:m_tokens],
                topk_weights_pin=self._tx_w_pin[:m_tokens],
                rank2_eids=r2_eids,
                rank3_eids=r3_eids,
            )
            res = dispatch_handler(pkt)
            if len(res) == 5:
                y_i8_gpu, y_sc_gpu, compute_ms, compute_done_ev, compute_stream = res
            elif len(res) == 4:
                y_i8_gpu, y_sc_gpu, compute_ms, compute_done_ev = res
                compute_stream = None
            else:
                y_i8_gpu, y_sc_gpu, compute_ms = res
                compute_done_ev = None
                compute_stream = None

            if y_i8_gpu is not None and y_sc_gpu is not None:
                y_dev = y_i8_gpu.device
                with allow_compiler_frontend("sm120_ep_transport.worker_d2h"), torch.cuda.device(y_dev):
                    y_i8_pin = self._rx_y_i8_pin[:m_tokens]
                    y_sc_pin = self._rx_y_sc_pin[:m_tokens]
                    d2h_st, ready_ev, done_ev = self._get_d2h_ctx(y_dev)
                    y_i8_c = y_i8_gpu if y_i8_gpu.is_contiguous() else y_i8_gpu.contiguous()
                    y_sc_c = y_sc_gpu if y_sc_gpu.is_contiguous() else y_sc_gpu.contiguous()
                    if compute_stream is not None:
                        # Single-stream D2H directly behind compute (eliminates cross-stream event handoff!).
                        with torch.cuda.stream(compute_stream):
                            y_i8_pin.copy_(y_i8_c, non_blocking=True)
                            y_sc_pin.copy_(y_sc_c, non_blocking=True)
                            done_ev.record(compute_stream)
                    else:
                        if compute_done_ev is not None:
                            d2h_st.wait_event(compute_done_ev)
                        else:
                            ready_ev.record(torch.cuda.current_stream(y_dev))
                            d2h_st.wait_event(ready_ev)
                        with torch.cuda.stream(d2h_st):
                            y_i8_pin.copy_(y_i8_c, non_blocking=True)
                            y_sc_pin.copy_(y_sc_c, non_blocking=True)
                            done_ev.record(d2h_st)
                d2h_ev_handle = int(done_ev.cuda_event)
                has_out = 1
            else:
                d2h_ev_handle = 0
                has_out = 0

            rc_s = int(
                self._c_lib.ep4_c_send_combine(
                    self._c_ctx,
                    seq_id,
                    layer,
                    m_tokens,
                    dim,
                    topk,
                    has_out,
                    float(compute_ms),
                    d2h_ev_handle,
                    int(self._rx_y_i8_pin.data_ptr()),
                    int(self._rx_y_sc_pin.data_ptr()),
                    ctypes.byref(send_stats),
                )
            )
            if rc_s != _EP4_C_OK:
                _raise_ep4_c_error("ep4_c_send_combine", rc_s, int(send_stats.err_code))

            with self._stats_lock:
                self._ep_dispatches += 1
                self._ep_rx_bytes += int(recv_res.rx_bytes)
                self._ep_tx_bytes += int(send_stats.tx_bytes)
                self._ep_rail0_bytes += int(recv_res.rail0_bytes) + int(send_stats.rail0_bytes)
                self._ep_rail1_bytes += int(recv_res.rail1_bytes) + int(send_stats.rail1_bytes)
                self._ep_worker_compute_ms += float(compute_ms)

    def stats(self) -> Ep4TransportStats:
        with self._stats_lock:
            disp = self._ep_dispatches
            avg_rtt = (self._ep_roundtrip_ms / disp) if disp > 0 else 0.0
            return Ep4TransportStats(
                role=self.role,
                ep_dispatches=disp,
                ep_empty_skips=self._ep_empty_skips,
                ep_tx_bytes=self._ep_tx_bytes,
                ep_rx_bytes=self._ep_rx_bytes,
                ep_rail0_bytes=self._ep_rail0_bytes,
                ep_rail1_bytes=self._ep_rail1_bytes,
                ep_net_wait_ms=self._ep_net_wait_ms,
                ep_roundtrip_ms=self._ep_roundtrip_ms,
                ep_overlap_saved_ms=self._ep_overlap_saved_ms,
                ep_worker_compute_ms=self._ep_worker_compute_ms,
                ep_rtt_min_ms=self._ep_rtt_min_ms,
                ep_rtt_avg_ms=avg_rtt,
                dual_rail_enabled=(self._sock1 is not None),
                c_transport_enabled=(self._c_ctx is not None),
            )

    def reset_stats(self) -> None:
        with self._stats_lock:
            self._ep_dispatches = 0
            self._ep_empty_skips = 0
            self._ep_tx_bytes = 0
            self._ep_rx_bytes = 0
            self._ep_rail0_bytes = 0
            self._ep_rail1_bytes = 0
            self._ep_net_wait_ms = 0.0
            self._ep_roundtrip_ms = 0.0
            self._ep_overlap_saved_ms = 0.0
            self._ep_worker_compute_ms = 0.0
            self._ep_rtt_min_ms = 0.0

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        # Shutdown sockets BEFORE destroying C threads so any blocked recv/poll returns immediately
        # while the file descriptors remain valid until after pthread_join.
        for s in (self._sock0, self._sock1):
            if s is not None:
                try:
                    s.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
        if self._c_ctx is not None:
            self._c_lib.ep4_c_destroy(self._c_ctx)
            self._c_ctx = None
        for s in (self._sock0, self._sock1):
            if s is not None:
                try:
                    s.close()
                except OSError:
                    pass

    def __enter__(self) -> SM120Ep4NodeTransport:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Direct-fd Dual-Rail Weight Server (ws-2) & Remote 3-Tier MoE Cache (ws-1)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RemoteWeightServerStats:
    """Telemetry snapshot for ``RemoteSafetensorsWeightServer`` on ``ws-2``."""

    experts_served: int
    slices_served: int
    bytes_sent: int
    rail0_bytes: int
    rail1_bytes: int
    ssd_read_ms: float
    net_send_ms: float
    dual_rail_enabled: bool
    aot_experts_served: int = 0
    aot_bytes_sent: int = 0
    has_flat_aot: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "experts_served": self.experts_served,
            "slices_served": self.slices_served,
            "bytes_sent": self.bytes_sent,
            "rail0_bytes": self.rail0_bytes,
            "rail1_bytes": self.rail1_bytes,
            "ssd_read_ms": round(self.ssd_read_ms, 2),
            "net_send_ms": round(self.net_send_ms, 2),
            "dual_rail_enabled": self.dual_rail_enabled,
            "aot_experts_served": self.aot_experts_served,
            "aot_bytes_sent": self.aot_bytes_sent,
            "has_flat_aot": self.has_flat_aot,
        }


class RemoteSafetensorsWeightServer:
    """Direct-fd dual-rail NVMe weight server on ``ws-2`` streaming routed experts to ``ws-1``.

    Reads directly from ``/mnt/data/DeepSeek-V4.1-Flash-1214`` safetensors shards (or pre-packed
    ``AotFlatExpertArchive`` sub-4/MXFP4 flat files when ``aot_cache_dir`` has a valid
    ``manifest.json``) via ``io_uring`` or ``pread`` (zero mmap, zero manual 307 GB copy onto
    ``ws-1``) and streams expert slots over ``10.77.12.2`` (and optional ``10.77.20.2`` dual-rail).
    """

    def __init__(
        self,
        checkpoint_dir: str | Path,
        *,
        bind_primary: tuple[str, int] = (DEFAULT_WS2_PRIMARY_IP, DEFAULT_WEIGHT_PORT),
        bind_secondary: tuple[str, int] | None = None,
        layers: Sequence[int] | None = None,
        io_backend: MoEIoBackendKind = "io_uring",
        io_queue_depth: int = 256,
        io_threads: int = 4,
        aot_cache_dir: str | Path | None = None,
    ) -> None:
        if io_backend not in ("io_uring", "pread"):
            raise ValueError(f"io_backend must be 'io_uring' or 'pread', got {io_backend!r}")
        self.checkpoint_dir = Path(checkpoint_dir)
        self.bind_primary = (str(bind_primary[0]), int(bind_primary[1]))
        self.bind_secondary = (str(bind_secondary[0]), int(bind_secondary[1])) if bind_secondary is not None else None
        self.io_backend: MoEIoBackendKind = io_backend

        self._index = _Safetensors1214ExpertIndex.open(self.checkpoint_dir, layers=layers)
        self._flat_aot: AotFlatExpertArchive | None = None
        if aot_cache_dir is not None:
            aot_root = Path(aot_cache_dir).expanduser().resolve()
            if (aot_root / "manifest.json").is_file():
                self._flat_aot = AotFlatExpertArchive.open(aot_root, layers=layers)

        self._io: _MoEIoUringBackend | _MoEPreadBackend = (
            _MoEIoUringBackend(queue_depth=int(io_queue_depth))
            if io_backend == "io_uring"
            else _MoEPreadBackend(num_threads=int(io_threads))
        )
        self._meta_bytes: bytes = self._build_meta_json()

        self._stop_ev = threading.Event()
        self._stats_lock = threading.Lock()
        self._clients_lock = threading.Lock()
        self._client_socks: set[socket.socket] = set()
        self._listeners: list[tuple[int, socket.socket]] = []
        self._threads: list[threading.Thread] = []
        self._closed: bool = False

        self._experts_served: int = 0
        self._aot_experts_served: int = 0
        self._aot_bytes_sent: int = 0
        self._slices_served: int = 0
        self._bytes_sent: int = 0
        self._rail0_bytes: int = 0
        self._rail1_bytes: int = 0
        self._ssd_read_ms: float = 0.0
        self._net_send_ms: float = 0.0

        try:
            self._start_listener(0, self.bind_primary)
            if self.bind_secondary is not None:
                self._start_listener(1, self.bind_secondary)
        except Exception:
            self.close()
            raise

    @property
    def has_flat_aot(self) -> bool:
        return self._flat_aot is not None

    @property
    def flat_aot_archive(self) -> AotFlatExpertArchive | None:
        return self._flat_aot

    def _build_meta_json(self) -> bytes:
        lay = self._index.mxfp4_layout
        obj: dict[str, Any] = {
            "layers": list(self._index.layers),
            "num_experts": int(self._index.num_experts),
            "mxfp4_layout": {
                "tensor_offsets": list(lay.tensor_offsets),
                "tensor_nbytes": list(lay.tensor_nbytes),
                "tensor_shapes": [list(s) for s in lay.tensor_shapes],
                "w1_shape": list(lay.w1_shape),
                "w3_shape": list(lay.w3_shape),
                "w2_shape": list(lay.w2_shape),
                "payload_bytes": int(lay.payload_bytes),
                "slot_bytes": int(lay.slot_bytes),
            },
        }
        if self._flat_aot is not None:
            obj["flat_aot"] = self._flat_aot.export_meta_dict()
        return json.dumps(obj).encode("utf-8")

    def _start_listener(self, rail_id: int, addr: tuple[str, int]) -> None:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.settimeout(0.5)
        srv.bind(addr)
        srv.listen(16)
        self._listeners.append((rail_id, srv))
        t = threading.Thread(
            target=self._accept_loop,
            args=(rail_id, srv),
            name=f"sm120-wt-srv-r{rail_id}",
            daemon=True,
        )
        self._threads.append(t)
        t.start()

    def _accept_loop(self, rail_id: int, srv: socket.socket) -> None:
        while not self._stop_ev.is_set():
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            conn.settimeout(None)
            _configure_low_latency_socket(conn, sndbuf_bytes=16 * 1024 * 1024, rcvbuf_bytes=4 * 1024 * 1024)
            with self._clients_lock:
                self._client_socks.add(conn)
            ct = threading.Thread(
                target=self._handle_client,
                args=(rail_id, conn),
                name=f"sm120-wt-cli-r{rail_id}",
                daemon=True,
            )
            ct.start()

    def _read_expert_into_buf(self, layer: int, expert_id: int, buf: torch.Tensor) -> None:
        lay = self._index.mxfp4_layout
        recs = self._index.entries[(layer, expert_id)]
        io_reqs = [
            (recs[idx_t][1], recs[idx_t][2], recs[idx_t][3], lay.tensor_offsets[idx_t])
            for idx_t in range(6)
        ]
        self._io.read_batch(io_reqs, int(buf.data_ptr()))

    def _handle_client(self, rail_id: int, conn: socket.socket) -> None:
        lay = self._index.mxfp4_layout
        max_slot_bytes = lay.slot_bytes
        if self._flat_aot is not None:
            for lid in self._flat_aot.layers:
                max_slot_bytes = max(max_slot_bytes, int(self._flat_aot.layer_info(lid).slot_bytes))
        with allow_compiler_frontend("sm120_ep_transport.wt_srv_buf"):
            slot_buf = torch.zeros((max_slot_bytes,), dtype=torch.uint8, device="cpu")
        slot_mv = _tensor_u8_memoryview(slot_buf)
        slot_ptr = int(slot_buf.data_ptr())
        try:
            while not self._stop_ev.is_set():
                try:
                    hdr_raw = _recv_exact_bytes(conn, _W_HDR_STRUCT.size)
                except ConnectionError:
                    return
                magic, ver, mtype, req_flags, req_id, payload_len, count = _W_HDR_STRUCT.unpack(hdr_raw)
                if magic != _W_MAGIC or ver != _W_VERSION:
                    raise RuntimeError(f"Invalid weight request header: magic={magic!r}, ver={ver}")

                if mtype == _W_MSG_GET_META:
                    rhdr = _W_HDR_STRUCT.pack(_W_MAGIC, _W_VERSION, _W_MSG_META_RESP, 0, req_id, len(self._meta_bytes), 0)
                    _send_all_mv(conn, rhdr)
                    _send_all_mv(conn, self._meta_bytes)
                    continue

                if mtype == _W_MSG_GET_STATS:
                    body = json.dumps(self.stats().to_dict()).encode("utf-8")
                    rhdr = _W_HDR_STRUCT.pack(_W_MAGIC, _W_VERSION, _W_MSG_STATS_RESP, 0, req_id, len(body), 0)
                    _send_all_mv(conn, rhdr)
                    _send_all_mv(conn, body)
                    continue

                if mtype != _W_MSG_FETCH_SLICE:
                    raise RuntimeError(f"Unsupported weight server msg_type={mtype}")

                is_aot_req = bool(req_flags & _W_FLAG_AOT)
                expected_plen = int(count) * _W_SLICE_REQ_STRUCT.size
                if int(payload_len) != expected_plen:
                    raise ValueError(f"FETCH_SLICE payload_len={payload_len} != {expected_plen}")
                req_body = _recv_exact_bytes(conn, expected_plen)
                slices: list[tuple[int, int, int, int]] = []
                total_out = 0
                for i in range(int(count)):
                    li, ei, off, nb = _W_SLICE_REQ_STRUCT.unpack_from(req_body, i * _W_SLICE_REQ_STRUCT.size)
                    if is_aot_req:
                        if self._flat_aot is None or not self._flat_aot.has_expert(li, ei):
                            raise KeyError(f"Requested flat AOT expert (layer={li}, expert_id={ei}) not available")
                        lf = self._flat_aot.layer_info(li)
                        if off + nb > lf.slot_bytes:
                            raise ValueError(f"AOT slice [{off}, {off + nb}) exceeds slot_bytes={lf.slot_bytes}")
                    else:
                        if (li, ei) not in self._index.entries:
                            raise KeyError(f"Requested expert (layer={li}, expert_id={ei}) not in checkpoint index")
                        if off + nb > lay.slot_bytes:
                            raise ValueError(f"Slice [{off}, {off + nb}) exceeds slot_bytes={lay.slot_bytes}")
                    slices.append((li, ei, off, nb))
                    total_out += nb

                resp_flags = _W_FLAG_AOT if is_aot_req else 0
                rhdr = _W_HDR_STRUCT.pack(_W_MAGIC, _W_VERSION, _W_MSG_SLICE_RESP, resp_flags, req_id, total_out, int(count))
                _send_all_mv(conn, rhdr)

                ssd_ms = 0.0
                net_ms = 0.0
                full_experts = 0
                aot_full_experts = 0
                for li, ei, off, nb in slices:
                    ts0 = time.perf_counter()
                    if is_aot_req:
                        assert self._flat_aot is not None
                        fd, base_off, _slot_sz = self._flat_aot.expert_file_span(li, ei)
                        if nb > 0:
                            self._io.read_batch([(fd, base_off + off, nb, 0)], slot_ptr)
                        ssd_ms += (time.perf_counter() - ts0) * 1000.0
                        tn0 = time.perf_counter()
                        _send_all_mv(conn, slot_mv[:nb])
                        net_ms += (time.perf_counter() - tn0) * 1000.0
                        if off == 0:
                            full_experts += 1
                            aot_full_experts += 1
                    else:
                        recs = self._index.entries[(li, ei)]
                        end = off + nb
                        io_reqs: list[tuple[int, int, int, int]] = []
                        for idx_t in range(6):
                            t_off = lay.tensor_offsets[idx_t]
                            t_nb = lay.tensor_nbytes[idx_t]
                            t_end = t_off + t_nb
                            if t_end <= off or t_off >= end:
                                continue
                            sub_lo = max(t_off, off)
                            sub_hi = min(t_end, end)
                            sub_len = sub_hi - sub_lo
                            delta = sub_lo - t_off
                            io_reqs.append((recs[idx_t][1], recs[idx_t][2] + delta, sub_len, sub_lo))
                        if io_reqs:
                            self._io.read_batch(io_reqs, slot_ptr)
                        ssd_ms += (time.perf_counter() - ts0) * 1000.0
                        tn0 = time.perf_counter()
                        _send_all_mv(conn, slot_mv[off:end])
                        net_ms += (time.perf_counter() - tn0) * 1000.0
                        if off == 0:
                            full_experts += 1

                with self._stats_lock:
                    self._slices_served += len(slices)
                    self._experts_served += full_experts
                    self._aot_experts_served += aot_full_experts
                    self._bytes_sent += total_out
                    if is_aot_req:
                        self._aot_bytes_sent += total_out
                    if rail_id == 0:
                        self._rail0_bytes += total_out
                    else:
                        self._rail1_bytes += total_out
                    self._ssd_read_ms += ssd_ms
                    self._net_send_ms += net_ms
        except OSError:
            pass
        finally:
            with self._clients_lock:
                self._client_socks.discard(conn)
            try:
                conn.close()
            except OSError:
                pass

    def stats(self) -> RemoteWeightServerStats:
        with self._stats_lock:
            return RemoteWeightServerStats(
                experts_served=self._experts_served,
                slices_served=self._slices_served,
                bytes_sent=self._bytes_sent,
                rail0_bytes=self._rail0_bytes,
                rail1_bytes=self._rail1_bytes,
                ssd_read_ms=self._ssd_read_ms,
                net_send_ms=self._net_send_ms,
                dual_rail_enabled=(self.bind_secondary is not None),
                aot_experts_served=self._aot_experts_served,
                aot_bytes_sent=self._aot_bytes_sent,
                has_flat_aot=(self._flat_aot is not None),
            )

    def reset_stats(self) -> None:
        with self._stats_lock:
            self._experts_served = 0
            self._aot_experts_served = 0
            self._aot_bytes_sent = 0
            self._slices_served = 0
            self._bytes_sent = 0
            self._rail0_bytes = 0
            self._rail1_bytes = 0
            self._ssd_read_ms = 0.0
            self._net_send_ms = 0.0

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._stop_ev.set()
        for _rid, srv in self._listeners:
            try:
                srv.close()
            except OSError:
                pass
        with self._clients_lock:
            for cs in list(self._client_socks):
                try:
                    cs.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                try:
                    cs.close()
                except OSError:
                    pass
            self._client_socks.clear()
        for t in self._threads:
            if t.is_alive():
                t.join(timeout=2.0)
        if self._flat_aot is not None:
            self._flat_aot.close()
            self._flat_aot = None
        self._io.close()
        self._index.close()

    def __enter__(self) -> RemoteSafetensorsWeightServer:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


@dataclass(frozen=True)
class RemoteMoECacheStats:
    """Telemetry snapshot for ``RemoteSafetensorsMoECache`` on ``ws-1``."""

    vram_hits: int
    ram_hits: int
    net_misses: int
    evictions: int
    net_read_bytes: int
    rail0_bytes: int
    rail1_bytes: int
    pcie_h2d_bytes: int
    net_read_ms: float
    h2d_ms: float
    vram_bytes: int
    ram_bytes: int
    vram_budget_bytes: int = 0
    ram_budget_bytes: int = 0
    slot_bytes: int = 0
    num_vram_slots: int = 0
    num_ram_slots: int = 0
    vram_resident_experts: int = 0
    ram_resident_experts: int = 0
    ram_evictions: int = 0
    vram_to_ram_demotions: int = 0
    pcie_d2h_bytes: int = 0
    aot_cache_hits: int = 0
    aot_cache_writes: int = 0
    sub4_quant_ms: float = 0.0
    prefetch_vram_hits: int = 0
    prefetch_ram_hits: int = 0
    prefetch_net_misses: int = 0
    weight_mode: str = "mxfp4_native"
    dual_rail_enabled: bool = False
    has_flat_aot: bool = False

    @property
    def sub4_quant_s(self) -> float:
        return float(self.sub4_quant_ms) / 1000.0

    @property
    def total_requests(self) -> int:
        return int(self.vram_hits + self.ram_hits + self.net_misses)

    @property
    def vram_hit_rate(self) -> float:
        tot = self.total_requests
        return (float(self.vram_hits) / float(tot)) if tot > 0 else 0.0

    @property
    def ram_hit_rate(self) -> float:
        tot = self.total_requests
        return (float(self.ram_hits) / float(tot)) if tot > 0 else 0.0

    @property
    def net_miss_rate(self) -> float:
        tot = self.total_requests
        return (float(self.net_misses) / float(tot)) if tot > 0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "vram_hits": self.vram_hits,
            "ram_hits": self.ram_hits,
            "net_misses": self.net_misses,
            "ssd_misses": 0,
            "evictions": self.evictions,
            "net_read_bytes": self.net_read_bytes,
            "rail0_bytes": self.rail0_bytes,
            "rail1_bytes": self.rail1_bytes,
            "pcie_h2d_bytes": self.pcie_h2d_bytes,
            "net_read_ms": round(self.net_read_ms, 2),
            "h2d_ms": round(self.h2d_ms, 2),
            "vram_bytes": self.vram_bytes,
            "ram_bytes": self.ram_bytes,
            "vram_budget_bytes": self.vram_budget_bytes,
            "ram_budget_bytes": self.ram_budget_bytes,
            "slot_bytes": self.slot_bytes,
            "num_vram_slots": self.num_vram_slots,
            "num_ram_slots": self.num_ram_slots,
            "vram_resident_experts": self.vram_resident_experts,
            "ram_resident_experts": self.ram_resident_experts,
            "ram_evictions": self.ram_evictions,
            "vram_to_ram_demotions": self.vram_to_ram_demotions,
            "pcie_d2h_bytes": self.pcie_d2h_bytes,
            "aot_cache_hits": self.aot_cache_hits,
            "aot_cache_writes": self.aot_cache_writes,
            "sub4_quant_ms": round(self.sub4_quant_ms, 2),
            "sub4_quant_s": round(self.sub4_quant_s, 6),
            "prefetch_vram_hits": self.prefetch_vram_hits,
            "prefetch_ram_hits": self.prefetch_ram_hits,
            "prefetch_net_misses": self.prefetch_net_misses,
            "vram_hit_rate": round(self.vram_hit_rate, 4),
            "ram_hit_rate": round(self.ram_hit_rate, 4),
            "net_miss_rate": round(self.net_miss_rate, 4),
            "weight_mode": self.weight_mode,
            "dual_rail_enabled": self.dual_rail_enabled,
            "has_flat_aot": self.has_flat_aot,
        }


class _DualRailWeightClient:
    """Persistent 1- or 2-rail TCP client streaming raw MXFP4 or flat AOT expert slots from ``ws-2``."""

    def __init__(
        self,
        primary_addr: tuple[str, int],
        *,
        secondary_addr: tuple[str, int] | None = None,
        connect_timeout_s: float = 60.0,
    ) -> None:
        self._req_id = 0
        self._lock = threading.Lock()
        self._closed = False
        self._sock0 = self._connect_retry(primary_addr, connect_timeout_s)
        self._sock1 = (
            self._connect_retry(secondary_addr, connect_timeout_s) if secondary_addr is not None else None
        )
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="sm120-wt-rail") if self._sock1 else None

    @staticmethod
    def _connect_retry(addr: tuple[str, int], timeout_s: float) -> socket.socket:
        deadline = time.monotonic() + float(timeout_s)
        last_err: OSError | None = None
        while True:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                rem = max(0.5, deadline - time.monotonic())
                s.settimeout(min(5.0, rem))
                s.connect(addr)
                s.settimeout(None)
                _configure_low_latency_socket(s, sndbuf_bytes=4 * 1024 * 1024, rcvbuf_bytes=16 * 1024 * 1024)
                return s
            except OSError as exc:
                last_err = exc
                try:
                    s.close()
                except OSError:
                    pass
                if time.monotonic() >= deadline:
                    raise ConnectionError(f"Failed to connect to RemoteSafetensorsWeightServer at {addr}: {last_err}") from last_err
                time.sleep(0.1)

    @property
    def dual_rail_enabled(self) -> bool:
        return self._sock1 is not None

    def fetch_metadata(self) -> dict[str, Any]:
        with self._lock:
            self._req_id += 1
            rid = self._req_id
            hdr = _W_HDR_STRUCT.pack(_W_MAGIC, _W_VERSION, _W_MSG_GET_META, 0, rid, 0, 0)
            _send_all_mv(self._sock0, hdr)
            rhdr_raw = _recv_exact_bytes(self._sock0, _W_HDR_STRUCT.size)
            magic, ver, mtype, _fl, r_rid, plen, _cnt = _W_HDR_STRUCT.unpack(rhdr_raw)
            if magic != _W_MAGIC or ver != _W_VERSION or mtype != _W_MSG_META_RESP or r_rid != rid:
                raise RuntimeError(f"Invalid weight metadata response: {(magic, ver, mtype, r_rid)}")
            body = _recv_exact_bytes(self._sock0, int(plen))
            return json.loads(body.decode("utf-8"))

    @staticmethod
    def _fetch_slices_on_sock(
        sock: socket.socket,
        req_id: int,
        slices: Sequence[tuple[int, int, int, int, int]],  # (layer, eid, off, nbytes, dst_ptr)
        *,
        flags: int = 0,
    ) -> int:
        if not slices:
            return 0
        body = bytearray(len(slices) * _W_SLICE_REQ_STRUCT.size)
        expected_bytes = 0
        for i, (li, ei, off, nb, _dst) in enumerate(slices):
            _W_SLICE_REQ_STRUCT.pack_into(body, i * _W_SLICE_REQ_STRUCT.size, int(li), int(ei), int(off), int(nb))
            expected_bytes += int(nb)
        hdr = _W_HDR_STRUCT.pack(_W_MAGIC, _W_VERSION, _W_MSG_FETCH_SLICE, int(flags), req_id, len(body), len(slices))
        _send_all_mv(sock, hdr)
        _send_all_mv(sock, body)

        rhdr_raw = _recv_exact_bytes(sock, _W_HDR_STRUCT.size)
        magic, ver, mtype, _fl, r_rid, plen, r_cnt = _W_HDR_STRUCT.unpack(rhdr_raw)
        if magic != _W_MAGIC or ver != _W_VERSION or mtype != _W_MSG_SLICE_RESP or r_rid != req_id:
            raise RuntimeError(f"Invalid weight slice response: {(magic, ver, mtype, r_rid)}")
        if int(plen) != expected_bytes or int(r_cnt) != len(slices):
            raise RuntimeError(f"Weight slice response size mismatch: got ({plen}, {r_cnt}), expected ({expected_bytes}, {len(slices)})")
        for _li, _ei, _off, nb, dst_ptr in slices:
            _recv_exact_into(sock, _ptr_memoryview(dst_ptr, nb))
        return expected_bytes

    def fetch_experts_into(
        self,
        requests: Sequence[tuple[int, int, int]],  # (layer, expert_id, dst_slot_ptr)
        slot_bytes: int,
        *,
        use_aot: bool = False,
    ) -> tuple[int, int]:
        """Stream full expert slots (raw MXFP4 or pre-packed AOT sub-4) into host pointers across 1 or 2 rails."""
        if not requests:
            return 0, 0
        req_flags = _W_FLAG_AOT if use_aot else 0
        with self._lock:
            self._req_id += 1
            rid = self._req_id
            if self._sock1 is None or self._pool is None:
                slices0 = [(li, ei, 0, slot_bytes, ptr) for li, ei, ptr in requests]
                b0 = self._fetch_slices_on_sock(self._sock0, rid, slices0, flags=req_flags)
                return b0, 0

            # Stripe every expert ~64% on 10GbE primary rail0 and ~36% on Thunderbolt rail1.
            split = _align_up((slot_bytes * 64) // 100, 256)
            rem = slot_bytes - split
            slices0 = [(li, ei, 0, split, ptr) for li, ei, ptr in requests]
            slices1 = [(li, ei, split, rem, ptr + split) for li, ei, ptr in requests]
            f0 = self._pool.submit(self._fetch_slices_on_sock, self._sock0, rid, slices0, flags=req_flags)
            f1 = self._pool.submit(self._fetch_slices_on_sock, self._sock1, rid, slices1, flags=req_flags)
            return f0.result(), f1.result()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._pool is not None:
            self._pool.shutdown(wait=True)
        for s in (self._sock0, self._sock1):
            if s is not None:
                try:
                    s.close()
                except OSError:
                    pass


Sub4CodecKind = Literal[
    "lut3b",
    "lut2b",
    "trit5_mr2x2",
    "swar_tans_mr2x2",
    "trit5_sparse_outlier",
    "lut2b_sparse_outlier",
    "bitplane_ternary_sparse_outlier",
    "bitplane_ternary",
    "tq1_0_sparse_outlier",
    "tq1_0",
]
Layer0ModeKind = Literal["mxfp4_native", "lut3b", "same"]


def _resolve_remote_sub4_codec(
    sub4_codec: Sub4CodecKind | None,
    *,
    sub4_bits: int = 3,
    use_fwht64: bool = False,
    fwht64_basis: Fwht64BasisKind = "rad",
    sparse_k: int = 2,
    sub4_codec_expr: CodecExpr | None = None,
) -> tuple[str, CodecExpr]:
    if sub4_codec_expr is not None:
        return (sub4_codec or "custom"), sub4_codec_expr
    name = normalize_sub4_codec_name(sub4_codec, sub4_bits=sub4_bits)
    resolved = resolve_phase3_sub4_codec_expr(
        name,
        sub4_bits=sub4_bits,
        use_fwht64=bool(use_fwht64),
        fwht64_basis=normalize_fwht64_basis(fwht64_basis),
        sparse_k=int(sparse_k),
    )
    return name, resolved


_PACK_SUB4_HAS_COPACKED: bool = "copacked" in inspect.signature(pack_phase3_sub4_tensor).parameters
_PROBE_SUB4_HAS_COPACKED: bool = "copacked" in inspect.signature(_probe_sub4_slot_layout).parameters


def _pack_remote_sub4_tensor(
    w_f32: torch.Tensor,
    codec_expr: CodecExpr,
    *,
    align_bytes: int = _ALIGN_BYTES,
    fwht64_mat: torch.Tensor | None = None,
    copacked: bool | None = None,
    salience_d: torch.Tensor | None = None,
    salience_power: float = DEFAULT_SALIENCE_POWER,
    salience_clamp: tuple[float, float] = DEFAULT_SALIENCE_CLAMP,
) -> tuple[torch.Tensor, tuple[tuple[str, int, int], ...]]:
    kw: dict[str, Any] = {
        "align_bytes": align_bytes,
        "fwht64_mat": fwht64_mat,
        "salience_d": salience_d,
        "salience_power": salience_power,
        "salience_clamp": salience_clamp,
    }
    if copacked is not None and _PACK_SUB4_HAS_COPACKED:
        kw["copacked"] = bool(copacked)
    return pack_phase3_sub4_tensor(w_f32, codec_expr, **kw)


class RemoteSafetensorsMoECache:
    """3-tier Remote-Net (ws-2) -> Pinned-DDR5 (ws-1) -> RTX 5090 VRAM MoE Expert Cache.

    Drop-in equivalent of ``Safetensors1214MoECache`` for ``ws-1`` (ranks 2 & 3), supporting
    both explicit-view and zero-sync GPU-routed grouped indirect MoE (``expert_to_slot_gpu``,
    ``get_gpu_slab_info``, ``ensure_experts_for_gpu_routing``, ``preload_experts``,
    ``prefetch_layer_async``), plus zero-quantization remote AOT sub-4 streaming over dual-rail
    TCP when ``ws-2`` serves a matching ``AotFlatExpertArchive`` (including ``copacked_64x64_v1``).
    """

    def __init__(
        self,
        primary_host: str,
        primary_port: int = DEFAULT_WEIGHT_PORT,
        *,
        secondary_host: str | None = None,
        secondary_port: int = DEFAULT_WEIGHT_RAIL2_PORT,
        layers: Sequence[int] | None = None,
        expert_range: tuple[int, int] | None = None,
        device: torch.device | int | str | None = None,
        vram_budget_bytes: int,
        ram_budget_bytes: int,
        weight_mode: MoEWeightMode = "mxfp4_native",
        sub4_bits: int = 3,
        sub4_codec: Sub4CodecKind | None = None,
        use_fwht64: bool = False,
        fwht64_basis: Fwht64BasisKind = "rad",
        layer0_mode: Layer0ModeKind = "same",
        protected_layers: Sequence[int] = (0,),
        sub4_sparse_k: int = 2,
        sub4_codec_expr: CodecExpr | None = None,
        copacked: bool | None = None,
        salience_path: str | Path | None = None,
        salience_power: float = DEFAULT_SALIENCE_POWER,
        salience_clamp: tuple[float, float] = DEFAULT_SALIENCE_CLAMP,
        salience_w2_mode: SalienceW2ModeKind = DEFAULT_SALIENCE_W2_MODE,
        salience_w2_prior_tokens: float = DEFAULT_SALIENCE_W2_PRIOR_TOKENS,
        aot_cache_dir: str | Path | None = None,
        min_vram_slots: int = 1,
        mxfp4_weight_dtype: Mxfp4WeightDtypeKind = "uint8",
        connect_timeout_s: float = 60.0,
        _is_protected_subpool: bool = False,
    ) -> None:
        self.device: torch.device = require_sm120_cuda(device)
        if weight_mode not in ("mxfp4_native", "sm120_sub4"):
            raise ValueError(f"weight_mode must be 'mxfp4_native' or 'sm120_sub4', got {weight_mode!r}")
        if int(min_vram_slots) < 1:
            raise ValueError(f"min_vram_slots must be >= 1, got {min_vram_slots}")
        if layer0_mode not in ("mxfp4_native", "lut3b", "same"):
            raise ValueError(f"layer0_mode must be 'mxfp4_native', 'lut3b', or 'same', got {layer0_mode!r}")

        self._mxfp4_weight_torch_dtype = _resolve_mxfp4_weight_torch_dtype(mxfp4_weight_dtype)
        self._mxfp4_scale_torch_dtype = _E8M0_DTYPE if _E8M0_DTYPE is not None else torch.uint8
        self.weight_mode: MoEWeightMode = weight_mode
        self.vram_budget_bytes: int = int(vram_budget_bytes)
        self.ram_budget_bytes: int = int(ram_budget_bytes)
        self._closed: bool = False
        self._is_protected_subpool: bool = bool(_is_protected_subpool)
        self._sub4_codec_name: str | None = None
        self._uses_fwht64: bool = bool(use_fwht64) if weight_mode == "sm120_sub4" else False
        self._fwht64_basis: Fwht64BasisKind = normalize_fwht64_basis(fwht64_basis)
        self._fwht64_rad_mask: int = 0
        self._copacked_req: bool | None = copacked
        self._sub4_copacked: bool = False
        self._sub4_layout_id: str | None = None
        self._layer0_mode: Layer0ModeKind = layer0_mode
        self._protected_layers: tuple[int, ...] = ()
        self._protected_layer_set: frozenset[int] = frozenset()
        self._protected_cache: RemoteSafetensorsMoECache | None = None
        self._fwht64_mat_gpu: torch.Tensor | None = None
        self._local_flat_aot: AotFlatExpertArchive | None = None
        self._remote_aot_layers: set[int] = set()
        self._salience: MoESalienceTable | None = None
        self._salience_power: float = float(salience_power)
        self._salience_clamp: tuple[float, float] = parse_salience_clamp(salience_clamp)
        self._salience_w2_mode: SalienceW2ModeKind = normalize_salience_w2_mode(salience_w2_mode)
        self._salience_w2_prior_tokens: float = float(salience_w2_prior_tokens)

        sec_addr = (str(secondary_host), int(secondary_port)) if secondary_host else None
        self._client = _DualRailWeightClient(
            (str(primary_host), int(primary_port)),
            secondary_addr=sec_addr,
            connect_timeout_s=connect_timeout_s,
        )
        try:
            meta = self._client.fetch_metadata()
            avail_layers = tuple(int(l) for l in meta["layers"])
            self._layers: tuple[int, ...] = avail_layers if layers is None else tuple(int(l) for l in layers)
            missing_l = [l for l in self._layers if l not in avail_layers]
            if missing_l:
                raise KeyError(f"Requested layers {missing_l} not served by weight server (available={avail_layers})")
            self._num_experts: int = int(meta["num_experts"])
            if expert_range is not None:
                lo, hi = int(expert_range[0]), int(expert_range[1])
                if not (0 <= lo < hi <= self._num_experts):
                    raise ValueError(f"Invalid expert_range={(lo, hi)} for num_experts={self._num_experts}")
                self._expert_range: tuple[int, int] = (lo, hi)
            else:
                self._expert_range = (0, self._num_experts)

            ml = meta["mxfp4_layout"]
            self._mxfp4_layout = _Mxfp4SlotLayout(
                tensor_offsets=tuple(int(x) for x in ml["tensor_offsets"]),
                tensor_nbytes=tuple(int(x) for x in ml["tensor_nbytes"]),
                tensor_shapes=tuple((int(s[0]), int(s[1])) for s in ml["tensor_shapes"]),
                w1_shape=(int(ml["w1_shape"][0]), int(ml["w1_shape"][1])),
                w3_shape=(int(ml["w3_shape"][0]), int(ml["w3_shape"][1])),
                w2_shape=(int(ml["w2_shape"][0]), int(ml["w2_shape"][1])),
                payload_bytes=int(ml["payload_bytes"]),
                slot_bytes=int(ml["slot_bytes"]),
            )
            self._mxfp4_digest, self._mxfp4_digest_hex = _mxfp4_layout_digest(self._mxfp4_layout)
            self._sub4_layout: _Sub4SlotLayout | None = None
            self._fp4_lut_gpu: torch.Tensor | None = None
            self._mxfp4_host_stage: torch.Tensor | None = None

            if self.weight_mode == "sm120_sub4":
                cname, expr = _resolve_remote_sub4_codec(
                    sub4_codec,
                    sub4_bits=sub4_bits,
                    use_fwht64=use_fwht64,
                    fwht64_basis=self._fwht64_basis,
                    sparse_k=sub4_sparse_k,
                    sub4_codec_expr=sub4_codec_expr,
                )
                self._sub4_codec_name = cname
                self._uses_fwht64 = isinstance(expr, OrthoWrap) or bool(use_fwht64)
                eff_rad_mask = extract_codec_fwht64_mask(expr) if self._uses_fwht64 else 0
                if self._uses_fwht64 and eff_rad_mask == 0 and not isinstance(expr, OrthoWrap):
                    eff_rad_mask = int(RAD_FWHT64_BASIS.rad_sign_mask) & _MASK64
                if self._uses_fwht64 and eff_rad_mask == (int(BENT_SIGN_MASK64) & _MASK64):
                    self._fwht64_basis = "bent"
                self._fwht64_rad_mask = eff_rad_mask
                if self._uses_fwht64:
                    self._fwht64_mat_gpu = _get_fwht64_matrix(
                        self.device, eff_rad_mask, inverse=False
                    )
                if salience_path is not None:
                    self._salience = load_moe_salience_table(
                        salience_path,
                        expected_fwht64=self._uses_fwht64,
                        expected_rad_mask=eff_rad_mask,
                        expected_hidden_dim=self._mxfp4_layout.w1_shape[1],
                        expected_inter_dim=self._mxfp4_layout.w2_shape[1],
                        expected_num_experts=self._num_experts,
                        expected_layers=self._layers,
                        w2_mode=self._salience_w2_mode,
                        w2_prior_tokens=self._salience_w2_prior_tokens,
                    )
                probe_kw: dict[str, Any] = {
                    "codec_name": cname,
                    "uses_fwht64": self._uses_fwht64,
                    "device": self.device,
                    "fwht64_mat": self._fwht64_mat_gpu,
                }
                if copacked is not None and _PROBE_SUB4_HAS_COPACKED:
                    probe_kw["copacked"] = bool(copacked)
                self._sub4_layout = _probe_sub4_slot_layout(self._mxfp4_layout, expr, **probe_kw)
                w1_snames = {sn for sn, _so, _sl in self._sub4_layout.proj_stream_offsets["w1"]}
                self._sub4_copacked = "copack" in w1_snames
                self._sub4_layout_id = str(
                    getattr(
                        self._sub4_layout,
                        "layout_id",
                        "copacked_64x64_v1" if self._sub4_copacked else "separate_streams_v1",
                    )
                )
                self._slot_bytes: int = self._sub4_layout.slot_bytes
                with torch.cuda.device(self.device), allow_compiler_frontend("sm120_ep_transport.fp4_lut"):
                    self._fp4_lut_gpu = torch.tensor(_FP4_E2M1_LUT_VALS, dtype=torch.float32, device=self.device)
            else:
                self._slot_bytes = self._mxfp4_layout.slot_bytes

            # Carve a dedicated protected-layer sub-pool (e.g., Layer-0 sensitivity floor) within budgets.
            eff_vram_budget = self.vram_budget_bytes
            eff_ram_budget = self.ram_budget_bytes
            prot_l = tuple(sorted({int(l) for l in protected_layers if int(l) in self._layers}))
            if (
                not self._is_protected_subpool
                and self.weight_mode == "sm120_sub4"
                and self._layer0_mode in ("mxfp4_native", "lut3b")
                and prot_l
            ):
                prot_mode: MoEWeightMode = "mxfp4_native" if self._layer0_mode == "mxfp4_native" else "sm120_sub4"
                prot_slot_est = self._mxfp4_layout.slot_bytes
                n_prot_exp = len(prot_l) * (self._expert_range[1] - self._expert_range[0])
                max_prot_v = min(n_prot_exp * prot_slot_est, max(int(min_vram_slots) * prot_slot_est, eff_vram_budget // 8))
                max_prot_r = min(n_prot_exp * prot_slot_est, max(prot_slot_est, eff_ram_budget // 8))
                if eff_vram_budget - max_prot_v >= int(min_vram_slots) * self._slot_bytes and eff_ram_budget - max_prot_r >= self._slot_bytes:
                    self._protected_cache = RemoteSafetensorsMoECache(
                        primary_host,
                        primary_port,
                        secondary_host=secondary_host,
                        secondary_port=secondary_port,
                        layers=prot_l,
                        expert_range=self._expert_range,
                        device=self.device,
                        vram_budget_bytes=max_prot_v,
                        ram_budget_bytes=max_prot_r,
                        weight_mode=prot_mode,
                        sub4_bits=3,
                        sub4_codec="lut3b" if prot_mode == "sm120_sub4" else None,
                        use_fwht64=self._uses_fwht64 if prot_mode == "sm120_sub4" else False,
                        fwht64_basis=self._fwht64_basis,
                        layer0_mode="same",
                        protected_layers=(),
                        copacked=copacked if prot_mode == "sm120_sub4" else None,
                        salience_path=(salience_path if prot_mode == "sm120_sub4" else None),
                        salience_power=self._salience_power,
                        salience_clamp=self._salience_clamp,
                        salience_w2_mode=self._salience_w2_mode,
                        salience_w2_prior_tokens=self._salience_w2_prior_tokens,
                        aot_cache_dir=aot_cache_dir,
                        min_vram_slots=min_vram_slots,
                        mxfp4_weight_dtype=mxfp4_weight_dtype,
                        connect_timeout_s=connect_timeout_s,
                        _is_protected_subpool=True,
                    )
                    self._protected_layers = prot_l
                    self._protected_layer_set = frozenset(prot_l)
                    eff_vram_budget -= max_prot_v
                    eff_ram_budget -= max_prot_r

            self._active_bulk_layers: tuple[int, ...] = tuple(
                l for l in self._layers if l not in self._protected_layer_set
            )

            # Validate remote flat AOT manifest from ws-2 weight server (zero-quantization streaming!).
            exp_digest = (
                self._sub4_layout.codec_digest if self.weight_mode == "sm120_sub4" else self._mxfp4_digest
            )
            assert exp_digest is not None
            remote_aot_meta = meta.get("flat_aot")
            if isinstance(remote_aot_meta, dict) and isinstance(remote_aot_meta.get("layers"), dict):
                rlayers = remote_aot_meta["layers"]
                for li in self._active_bulk_layers:
                    lmeta = rlayers.get(str(li))
                    if not isinstance(lmeta, dict):
                        continue
                    r_wm = str(lmeta.get("weight_mode", ""))
                    r_slot = int(lmeta.get("slot_bytes", 0))
                    r_nexp = int(lmeta.get("num_experts", 0))
                    r_dig = str(lmeta.get("codec_digest_hex", ""))[:32]
                    r_layout = lmeta.get("layout")
                    if r_wm == self.weight_mode:
                        layout_mismatch = (
                            self.weight_mode == "sm120_sub4"
                            and isinstance(r_layout, str)
                            and self._sub4_layout_id is not None
                            and r_layout != self._sub4_layout_id
                        )
                        if (
                            r_nexp != self._num_experts
                            or r_slot != self._slot_bytes
                            or r_dig != exp_digest.hex()
                            or layout_mismatch
                        ):
                            raise ValueError(
                                f"Remote weight server flat AOT mismatch at layer {li}: "
                                f"server=(weight_mode={r_wm!r}, codec={lmeta.get('codec')!r}, "
                                f"layout={r_layout!r}, fwht64={lmeta.get('fwht64')}, slot_bytes={r_slot}, digest={r_dig}), "
                                f"client=(weight_mode={self.weight_mode!r}, codec={self._sub4_codec_name!r}, "
                                f"layout={self._sub4_layout_id!r}, fwht64={self._uses_fwht64}, "
                                f"slot_bytes={self._slot_bytes}, digest={exp_digest.hex()})"
                            )
                        self._remote_aot_layers.add(li)

            min_slots_i = int(min_vram_slots)
            owned_experts_total = len(self._active_bulk_layers) * (self._expert_range[1] - self._expert_range[0])
            if self._active_bulk_layers:
                if eff_vram_budget < min(min_slots_i, owned_experts_total) * self._slot_bytes:
                    raise ValueError(
                        f"vram_budget_bytes={self.vram_budget_bytes} cannot hold min_vram_slots={min_slots_i} "
                        f"experts (slot_bytes={self._slot_bytes})."
                    )
                if eff_ram_budget < self._slot_bytes:
                    raise ValueError(
                        f"ram_budget_bytes={self.ram_budget_bytes} cannot hold even 1 expert slot (slot_bytes={self._slot_bytes})."
                    )
                max_vram_slots = eff_vram_budget // self._slot_bytes
                max_ram_slots = eff_ram_budget // self._slot_bytes
                self._num_vram_slots = max(min(max_vram_slots, owned_experts_total), min(min_slots_i, owned_experts_total))
                self._num_ram_slots = max(1, min(max_ram_slots, owned_experts_total))
            else:
                self._num_vram_slots = 0
                self._num_ram_slots = 0

            self._aot_dir: Path | None = None
            if aot_cache_dir is not None and self._active_bulk_layers:
                aot_root = Path(aot_cache_dir).expanduser().resolve()
                if (aot_root / "manifest.json").is_file():
                    arch = AotFlatExpertArchive.open(aot_root, layers=self._active_bulk_layers)
                    try:
                        for lid in arch.layers:
                            lf = arch.layer_info(lid)
                            if (
                                lf.weight_mode != self.weight_mode
                                or lf.num_experts != self._num_experts
                                or lf.slot_bytes != self._slot_bytes
                                or lf.codec_digest != exp_digest
                            ):
                                raise ValueError(f"Local flat AOT mismatch at {aot_root} layer {lid}")
                    except Exception:
                        arch.close()
                        raise
                    self._local_flat_aot = arch
                elif self.weight_mode == "sm120_sub4":
                    assert self._sub4_layout is not None
                    self._aot_dir = aot_root / f"sub4_{self._sub4_layout.codec_digest_hex[:16]}"
                    self._aot_dir.mkdir(parents=True, exist_ok=True)

            self._slot_table_n_layers: int = (max(self._layers) + 1) if self._layers else 0
            self._expert_to_slot_gpu: torch.Tensor | None = None
            self._expert_to_slot_gpu_ptr: int = 0
            self._expert_to_slot_row_elems: int = int(self._num_experts)
            self._slab_info_cache: dict[int, GpuMoESlabInfo] = {}
            self._routing_idx_pin: torch.Tensor | None = None
            self._vram_mxfp4_slices: list[tuple[torch.Tensor, ...]] = []
            self._vram_sub4_slices: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor]]] = []

            if self._num_vram_slots > 0:
                with torch.cuda.device(self.device), allow_compiler_frontend("sm120_ep_transport.alloc_arenas"):
                    self._vram_arena = torch.empty((self._num_vram_slots, self._slot_bytes), dtype=torch.uint8, device=self.device)
                    self._expert_to_slot_gpu = torch.full(
                        (self._slot_table_n_layers, self._num_experts),
                        -1,
                        dtype=torch.int32,
                        device=self.device,
                    )
                    self._expert_to_slot_gpu_ptr = int(self._expert_to_slot_gpu.data_ptr())
                self._ram_arena_flat = _alloc_pinned_u8(self._num_ram_slots * self._slot_bytes)
                with allow_compiler_frontend("sm120_ep_transport.ram_view"):
                    self._ram_arena = self._ram_arena_flat.view(self._num_ram_slots, self._slot_bytes)

                self._vram_base_ptr = int(self._vram_arena.data_ptr())
                self._ram_base_ptr = int(self._ram_arena_flat.data_ptr())

                with torch.cuda.device(self.device), allow_compiler_frontend("sm120_ep_transport.preslice"):
                    if self.weight_mode == "mxfp4_native":
                        lay = self._mxfp4_layout
                        for s in range(self._num_vram_slots):
                            row = self._vram_arena[s]
                            ts: list[torch.Tensor] = []
                            for idx_t in range(6):
                                off = lay.tensor_offsets[idx_t]
                                nb = lay.tensor_nbytes[idx_t]
                                sh = lay.tensor_shapes[idx_t]
                                dt = self._mxfp4_scale_torch_dtype if (idx_t % 2 == 1) else self._mxfp4_weight_torch_dtype
                                ts.append(row[off : off + nb].view(dt).view(sh))
                            self._vram_mxfp4_slices.append(tuple(ts))
                        for li in self._active_bulk_layers:
                            self._slab_info_cache[li] = GpuMoESlabInfo(
                                layer=li,
                                weight_mode="mxfp4_native",
                                num_vram_slots=self._num_vram_slots,
                                slot_stride_bytes=self._slot_bytes,
                                vram_arena=self._vram_arena,
                                vram_base_ptr=self._vram_base_ptr,
                                expert_to_slot=self._expert_to_slot_gpu[li],
                                w1_shape=lay.w1_shape,
                                w3_shape=lay.w3_shape,
                                w2_shape=lay.w2_shape,
                                w1_base_ptr=self._vram_base_ptr + lay.tensor_offsets[0],
                                w3_base_ptr=self._vram_base_ptr + lay.tensor_offsets[2],
                                w2_base_ptr=self._vram_base_ptr + lay.tensor_offsets[4],
                                w1_scale_base_ptr=self._vram_base_ptr + lay.tensor_offsets[1],
                                w3_scale_base_ptr=self._vram_base_ptr + lay.tensor_offsets[3],
                                w2_scale_base_ptr=self._vram_base_ptr + lay.tensor_offsets[5],
                                w1_weight_offset=lay.tensor_offsets[0],
                                w1_scale_offset=lay.tensor_offsets[1],
                                w3_weight_offset=lay.tensor_offsets[2],
                                w3_scale_offset=lay.tensor_offsets[3],
                                w2_weight_offset=lay.tensor_offsets[4],
                                w2_scale_offset=lay.tensor_offsets[5],
                                is_protected=bool(self._is_protected_subpool),
                            )
                    else:
                        assert self._sub4_layout is not None
                        slay = self._sub4_layout
                        for s in range(self._num_vram_slots):
                            row = self._vram_arena[s]
                            blobs: dict[str, torch.Tensor] = {}
                            smaps: dict[str, dict[str, torch.Tensor]] = {}
                            for p in _EXPERT_1214_PROJS:
                                poff = slay.proj_offsets[p]
                                pnb = slay.proj_nbytes[p]
                                blob = row[poff : poff + pnb]
                                blobs[p] = blob
                                smaps[p] = {sn: blob[so : so + sl] for sn, so, sl in slay.proj_stream_offsets[p]}
                            self._vram_sub4_slices.append(
                                (blobs["w1"], blobs["w3"], blobs["w2"], smaps["w1"], smaps["w3"], smaps["w2"])
                            )
                        w1_sp = {
                            sn: self._vram_base_ptr + slay.proj_offsets["w1"] + so
                            for sn, so, _sl in slay.proj_stream_offsets["w1"]
                        }
                        w3_sp = {
                            sn: self._vram_base_ptr + slay.proj_offsets["w3"] + so
                            for sn, so, _sl in slay.proj_stream_offsets["w3"]
                        }
                        w2_sp = {
                            sn: self._vram_base_ptr + slay.proj_offsets["w2"] + so
                            for sn, so, _sl in slay.proj_stream_offsets["w2"]
                        }
                        slab_extra: dict[str, Any] = {}
                        if "layout_id" in GpuMoESlabInfo.__dataclass_fields__:
                            slab_extra["layout_id"] = self._sub4_layout_id or (
                                "copacked_64x64_v1" if "copack" in w1_sp else "separate_streams_v1"
                            )
                        for li in self._active_bulk_layers:
                            self._slab_info_cache[li] = GpuMoESlabInfo(
                                layer=li,
                                weight_mode="sm120_sub4",
                                num_vram_slots=self._num_vram_slots,
                                slot_stride_bytes=self._slot_bytes,
                                vram_arena=self._vram_arena,
                                vram_base_ptr=self._vram_base_ptr,
                                expert_to_slot=self._expert_to_slot_gpu[li],
                                w1_shape=slay.w1_shape,
                                w3_shape=slay.w3_shape,
                                w2_shape=slay.w2_shape,
                                w1_base_ptr=self._vram_base_ptr + slay.proj_offsets["w1"],
                                w3_base_ptr=self._vram_base_ptr + slay.proj_offsets["w3"],
                                w2_base_ptr=self._vram_base_ptr + slay.proj_offsets["w2"],
                                w1_scale_base_ptr=w1_sp.get("bulk_scale", w1_sp.get("scale", 0)),
                                w3_scale_base_ptr=w3_sp.get("bulk_scale", w3_sp.get("scale", 0)),
                                w2_scale_base_ptr=w2_sp.get("bulk_scale", w2_sp.get("scale", 0)),
                                w1_blob_offset=slay.proj_offsets["w1"],
                                w3_blob_offset=slay.proj_offsets["w3"],
                                w2_blob_offset=slay.proj_offsets["w2"],
                                w1_stream_offsets=slay.proj_stream_offsets["w1"],
                                w3_stream_offsets=slay.proj_stream_offsets["w3"],
                                w2_stream_offsets=slay.proj_stream_offsets["w2"],
                                w1_stream_ptrs=w1_sp,
                                w3_stream_ptrs=w3_sp,
                                w2_stream_ptrs=w2_sp,
                                codec_expr=slay.codec_expr,
                                sub4_codec_name=slay.sub4_codec_name,
                                uses_fwht64=slay.uses_fwht64,
                                is_protected=bool(self._is_protected_subpool),
                                **slab_extra,
                            )
            else:
                self._vram_base_ptr = 0
                self._ram_base_ptr = 0

            with torch.cuda.device(self.device):
                self.h2d_stream = torch.cuda.Stream(device=self.device)
                self._vram_h2d_events = [torch.cuda.Event(enable_timing=False) for _ in range(self._num_vram_slots)]
                self._vram_h2d_ready = [False] * self._num_vram_slots
                self._vram_compute_events = [torch.cuda.Event(enable_timing=False) for _ in range(self._num_vram_slots)]
                self._vram_compute_pending = [False] * self._num_vram_slots
                self._ram_h2d_events = [torch.cuda.Event(enable_timing=False) for _ in range(self._num_ram_slots)]
                self._ram_h2d_pending = [False] * self._num_ram_slots
                self._ram_d2h_events = [torch.cuda.Event(enable_timing=False) for _ in range(self._num_ram_slots)]
                self._ram_d2h_pending = [False] * self._num_ram_slots
                self._layer_h2d_events: dict[int, torch.cuda.Event] = {
                    li: torch.cuda.Event(enable_timing=False) for li in self._active_bulk_layers
                }
                self._layer_h2d_pending: dict[int, bool] = {li: False for li in self._active_bulk_layers}
                self._pending_h2d_timings: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
                self._free_timing_events: list[torch.cuda.Event] = []

                drv = CudaDriverBinding()
                drv.ensure_context(device=0 if self.device.index is None else int(self.device.index))
                h2d_fn = drv.lib.cuMemcpyHtoDAsync_v2
                h2d_fn.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
                h2d_fn.restype = ctypes.c_int
                self._cu_memcpy_htod_async = h2d_fn

                d2h_fn = drv.lib.cuMemcpyDtoHAsync_v2
                d2h_fn.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t, ctypes.c_void_p]
                d2h_fn.restype = ctypes.c_int
                self._cu_memcpy_dtoh_async = d2h_fn

                mset32_fn = drv.lib.cuMemsetD32Async
                mset32_fn.argtypes = [ctypes.c_uint64, ctypes.c_uint32, ctypes.c_size_t, ctypes.c_void_p]
                mset32_fn.restype = ctypes.c_int
                self._cu_memset_d32_async = mset32_fn

            self._vram_slots = [_TierSlotState(s) for s in range(self._num_vram_slots)]
            self._vram_key_to_slot: dict[tuple[int, int], int] = {}
            self._vram_resident_by_layer: dict[int, set[int]] = {li: set() for li in self._active_bulk_layers}
            self._range_all_resident_cache: dict[tuple[int, int, int], bool] = {}
            self._ram_slots = [_TierSlotState(s) for s in range(self._num_ram_slots)]
            self._ram_key_to_slot: dict[tuple[int, int], int] = {}
            self._tick: int = 0
            self._active_vram_slots: tuple[int, ...] = ()
            self._last_compute_stream: torch.cuda.Stream | None = None
            self._active_compute_marked: bool = True

            self._vram_hits = 0
            self._ram_hits = 0
            self._net_misses = 0
            self._evictions = 0
            self._ram_evictions = 0
            self._vram_to_ram_demotions = 0
            self._net_read_bytes = 0
            self._rail0_bytes = 0
            self._rail1_bytes = 0
            self._pcie_h2d_bytes = 0
            self._pcie_d2h_bytes = 0
            self._net_read_ms = 0.0
            self._h2d_ms = 0.0
            self._sub4_quant_ms = 0.0
            self._aot_cache_hits = 0
            self._aot_cache_writes = 0
            self._prefetch_vram_hits = 0
            self._prefetch_ram_hits = 0
            self._prefetch_net_misses = 0
        except Exception:
            if self._local_flat_aot is not None:
                self._local_flat_aot.close()
                self._local_flat_aot = None
            if self._protected_cache is not None:
                self._protected_cache.close()
            self._client.close()
            raise

    @property
    def layers(self) -> tuple[int, ...]:
        return self._layers

    @property
    def num_experts(self) -> int:
        return self._num_experts

    @property
    def w1_shape(self) -> tuple[int, int]:
        return self._mxfp4_layout.w1_shape

    @property
    def w3_shape(self) -> tuple[int, int]:
        return self._mxfp4_layout.w3_shape

    @property
    def w2_shape(self) -> tuple[int, int]:
        return self._mxfp4_layout.w2_shape

    @property
    def has_flat_aot(self) -> bool:
        if self._remote_aot_layers or self._local_flat_aot is not None:
            return True
        if self._protected_cache is not None:
            return self._protected_cache.has_flat_aot
        return False

    @property
    def expert_range(self) -> tuple[int, int]:
        return self._expert_range

    @property
    def slot_bytes(self) -> int:
        return self._slot_bytes

    @property
    def num_vram_slots(self) -> int:
        prot_n = self._protected_cache.num_vram_slots if self._protected_cache is not None else 0
        return self._num_vram_slots + prot_n

    @property
    def num_ram_slots(self) -> int:
        prot_n = self._protected_cache.num_ram_slots if self._protected_cache is not None else 0
        return self._num_ram_slots + prot_n

    @property
    def vram_bytes(self) -> int:
        if self._closed:
            return 0
        prot_b = self._protected_cache.vram_bytes if self._protected_cache is not None else 0
        return (self._num_vram_slots * self._slot_bytes) + prot_b

    @property
    def ram_bytes(self) -> int:
        if self._closed:
            return 0
        prot_b = self._protected_cache.ram_bytes if self._protected_cache is not None else 0
        return (self._num_ram_slots * self._slot_bytes) + prot_b

    @property
    def sub4_codec_expr(self) -> CodecExpr | None:
        return self._sub4_layout.codec_expr if self._sub4_layout is not None else None

    @property
    def sub4_codec_name(self) -> str | None:
        return self._sub4_codec_name

    @property
    def uses_fwht64(self) -> bool:
        return self._uses_fwht64

    @property
    def fwht64_basis(self) -> Fwht64BasisKind:
        return self._fwht64_basis

    @property
    def fwht64_rad_mask(self) -> int:
        return self._fwht64_rad_mask

    def _salience_for_proj(self, layer: int, expert_id: int, proj_nm: str) -> torch.Tensor | None:
        if self._salience is None:
            return None
        if proj_nm in ("w1", "w3"):
            return self._salience.get_layer_w13_d(layer, self.device)
        if proj_nm == "w2":
            return self._salience.get_expert_w2_d(layer, expert_id, self.device)
        raise ValueError(f"Unknown projection {proj_nm!r} for salience lookup")

    @property
    def is_copacked(self) -> bool:
        return self._sub4_copacked

    @property
    def sub4_layout_id(self) -> str | None:
        return self._sub4_layout_id

    @property
    def layer0_mode(self) -> Layer0ModeKind:
        return self._layer0_mode

    @property
    def protected_layers(self) -> tuple[int, ...]:
        return self._protected_layers

    @property
    def protected_codec_expr(self) -> CodecExpr | None:
        if self._protected_cache is not None and self._protected_cache.weight_mode == "sm120_sub4":
            return self._protected_cache.sub4_codec_expr
        return None

    def is_layer_protected(self, layer: int) -> bool:
        return int(layer) in self._protected_layer_set

    @property
    def sub4_proj_stream_offsets(self) -> dict[str, tuple[tuple[str, int, int], ...]] | None:
        return dict(self._sub4_layout.proj_stream_offsets) if self._sub4_layout is not None else None

    @property
    def expert_to_slot_gpu(self) -> torch.Tensor:
        if self._closed:
            raise RuntimeError("RemoteSafetensorsMoECache is closed")
        if self._expert_to_slot_gpu is not None:
            return self._expert_to_slot_gpu
        if self._protected_cache is not None:
            return self._protected_cache.expert_to_slot_gpu
        raise RuntimeError("RemoteSafetensorsMoECache has no allocated VRAM slot table")

    def get_gpu_slot_table(self, layer: int) -> torch.Tensor:
        if self._closed:
            raise RuntimeError("RemoteSafetensorsMoECache is closed")
        li = int(layer)
        if li not in self._layers:
            raise KeyError(f"Layer {li} not covered by RemoteSafetensorsMoECache")
        if self._protected_cache is not None and li in self._protected_layer_set:
            return self._protected_cache.get_gpu_slot_table(li)
        return self._slab_info_cache[li].expert_to_slot

    def get_gpu_slab_info(self, layer: int) -> GpuMoESlabInfo:
        if self._closed:
            raise RuntimeError("RemoteSafetensorsMoECache is closed")
        li = int(layer)
        if li not in self._layers:
            raise KeyError(f"Layer {li} not covered by RemoteSafetensorsMoECache")
        if self._protected_cache is not None and li in self._protected_layer_set:
            return self._protected_cache.get_gpu_slab_info(li)
        return self._slab_info_cache[li]

    def is_expert_in_vram(self, layer: int, expert_id: int) -> bool:
        """O(1) host-side check whether ``(layer, expert_id)`` is currently resident in VRAM."""
        li = int(layer)
        if self._protected_cache is not None and li in self._protected_layers:
            return self._protected_cache.is_expert_in_vram(li, expert_id)
        return (li, int(expert_id)) in self._vram_key_to_slot

    def is_layer_all_vram_resident(
        self,
        layer: int,
        *,
        rank_expert_start: int = 0,
        rank_expert_end: int | None = None,
    ) -> bool:
        if self._closed:
            raise RuntimeError("RemoteSafetensorsMoECache is closed")
        li = int(layer)
        if li not in self._layers:
            raise KeyError(f"Layer {li} not covered by RemoteSafetensorsMoECache")
        if self._protected_cache is not None and li in self._protected_layer_set:
            return self._protected_cache.is_layer_all_vram_resident(
                li,
                rank_expert_start=rank_expert_start,
                rank_expert_end=rank_expert_end,
            )
        lo = int(rank_expert_start)
        hi = self._expert_range[1] if rank_expert_end is None else int(rank_expert_end)
        if lo < 0 or hi < lo or hi > self._num_experts:
            raise ValueError(f"Invalid expert range [{lo}, {hi}) for num_experts={self._num_experts}")
        if lo == hi:
            return True
        ckey = (li, lo, hi)
        cached = self._range_all_resident_cache.get(ckey)
        if cached is not None:
            return cached
        res_set = self._vram_resident_by_layer.get(li)
        if res_set is None or len(res_set) < (hi - lo):
            ok = False
        else:
            ok = all(e in res_set for e in range(lo, hi))
        self._range_all_resident_cache[ckey] = ok
        return ok

    def _invalidate_layer_residency_cache(self, layer: int) -> None:
        if not self._range_all_resident_cache:
            return
        for k in [k for k in self._range_all_resident_cache if k[0] == layer]:
            del self._range_all_resident_cache[k]

    def _gpu_slot_table_set_async(self, layer: int, expert_id: int, slot_id: int) -> None:
        li, ei, si = int(layer), int(expert_id), int(slot_id)
        res_set = self._vram_resident_by_layer.get(li)
        if res_set is not None:
            if si >= 0:
                res_set.add(ei)
            else:
                res_set.discard(ei)
            self._invalidate_layer_residency_cache(li)
        if self._expert_to_slot_gpu_ptr == 0:
            return
        dst_ptr = self._expert_to_slot_gpu_ptr + (li * self._expert_to_slot_row_elems + ei) * 4
        rc = self._cu_memset_d32_async(
            int(dst_ptr),
            int(si) & 0xFFFFFFFF,
            1,
            ctypes.c_void_p(int(self.h2d_stream.cuda_stream)),
        )
        if rc != CUDA_SUCCESS:
            raise RuntimeError(f"cuMemsetD32Async failed updating expert_to_slot[{li}, {ei}]={si} (CUresult={rc})")
        ev = self._layer_h2d_events.get(li)
        if ev is not None:
            ev.record(self.h2d_stream)
            self._layer_h2d_pending[li] = True

    def _vram_slot_ptr(self, v_slot: int) -> int:
        return self._vram_base_ptr + int(v_slot) * self._slot_bytes

    def _ram_slot_ptr(self, r_slot: int) -> int:
        return self._ram_base_ptr + int(r_slot) * self._slot_bytes

    def _acquire_timing_event(self) -> torch.cuda.Event:
        if self._free_timing_events:
            return self._free_timing_events.pop()
        return torch.cuda.Event(enable_timing=True)

    def _drain_h2d_timings(self, *, force_sync: bool) -> None:
        if not self._pending_h2d_timings:
            return
        with torch.cuda.device(self.device):
            if force_sync:
                for ev_s, ev_e in self._pending_h2d_timings:
                    ev_e.synchronize()
                    self._h2d_ms += float(ev_s.elapsed_time(ev_e))
                    self._free_timing_events.append(ev_s)
                    self._free_timing_events.append(ev_e)
                self._pending_h2d_timings.clear()
                return
            keep_from = 0
            for idx, (ev_s, ev_e) in enumerate(self._pending_h2d_timings):
                if ev_e.query():
                    self._h2d_ms += float(ev_s.elapsed_time(ev_e))
                    self._free_timing_events.append(ev_s)
                    self._free_timing_events.append(ev_e)
                    keep_from = idx + 1
                else:
                    break
            if keep_from > 0:
                del self._pending_h2d_timings[:keep_from]

    def _memcpy_htod_async(self, dst_dev_ptr: int, src_host_ptr: int, nbytes: int, *, record_timing: bool = True) -> None:
        if nbytes <= 0:
            return
        ev_s: torch.cuda.Event | None = None
        ev_e: torch.cuda.Event | None = None
        if record_timing:
            self._drain_h2d_timings(force_sync=False)
            ev_s = self._acquire_timing_event()
            ev_e = self._acquire_timing_event()
            ev_s.record(self.h2d_stream)
        rc = self._cu_memcpy_htod_async(
            int(dst_dev_ptr),
            ctypes.c_void_p(int(src_host_ptr)),
            int(nbytes),
            ctypes.c_void_p(int(self.h2d_stream.cuda_stream)),
        )
        if rc != CUDA_SUCCESS:
            raise RuntimeError(f"cuMemcpyHtoDAsync_v2 failed (CUresult={rc}, nbytes={nbytes}, device={self.device})")
        if ev_s is not None and ev_e is not None:
            ev_e.record(self.h2d_stream)
            self._pending_h2d_timings.append((ev_s, ev_e))

    def _memcpy_dtoh_async(self, dst_host_ptr: int, src_dev_ptr: int, nbytes: int) -> None:
        if nbytes <= 0:
            return
        rc = self._cu_memcpy_dtoh_async(
            ctypes.c_void_p(int(dst_host_ptr)),
            int(src_dev_ptr),
            int(nbytes),
            ctypes.c_void_p(int(self.h2d_stream.cuda_stream)),
        )
        if rc != CUDA_SUCCESS:
            raise RuntimeError(f"cuMemcpyDtoHAsync_v2 failed (CUresult={rc}, nbytes={nbytes}, device={self.device})")

    @staticmethod
    def _select_tier_victim(
        slots: list[_TierSlotState],
        *,
        exclude_slots: set[int] | frozenset[int] = frozenset(),
    ) -> int | None:
        for st in slots:
            if st.slot_id in exclude_slots or st.pinned:
                continue
            if st.key is None:
                return st.slot_id
        best_sid = -1
        best_rank: tuple[int, int, int, int] | None = None
        for st in slots:
            if st.slot_id in exclude_slots or st.pinned:
                continue
            rank = (1 if st.is_protected else 0, st.access_count, st.last_tick, st.slot_id)
            if best_rank is None or rank < best_rank:
                best_rank = rank
                best_sid = st.slot_id
        return None if best_sid < 0 else best_sid

    def _select_ram_victim(
        self,
        *,
        exclude_slots: set[int] | frozenset[int] = frozenset(),
    ) -> int | None:
        """Select a RAM victim: empty first, then VRAM-duplicate slots, then coldest RAM-only slot."""
        for st in self._ram_slots:
            if st.slot_id in exclude_slots or st.pinned:
                continue
            if st.key is None:
                return st.slot_id
        best_sid = -1
        best_rank: tuple[int, int, int, int, int] | None = None
        for st in self._ram_slots:
            if st.slot_id in exclude_slots or st.pinned:
                continue
            not_in_vram = 0 if (st.key is not None and st.key in self._vram_key_to_slot) else 1
            rank = (not_in_vram, 1 if st.is_protected else 0, st.access_count, st.last_tick, st.slot_id)
            if best_rank is None or rank < best_rank:
                best_rank = rank
                best_sid = st.slot_id
        return None if best_sid < 0 else best_sid

    def _wait_ram_slot_cpu_writable(self, r_slot: int) -> None:
        if self._ram_h2d_pending[r_slot]:
            self._ram_h2d_events[r_slot].synchronize()
            self._ram_h2d_pending[r_slot] = False
        if self._ram_d2h_pending[r_slot]:
            self._ram_d2h_events[r_slot].synchronize()
            self._ram_d2h_pending[r_slot] = False

    def _evict_vram_slot(self, v_slot: int, *, pinned_ram_slots: set[int] | frozenset[int] = frozenset()) -> None:
        st = self._vram_slots[v_slot]
        old_key = st.key
        if old_key is None:
            return
        self._evictions += 1
        del self._vram_key_to_slot[old_key]
        st.key = None
        if self._vram_compute_pending[v_slot]:
            self.h2d_stream.wait_event(self._vram_compute_events[v_slot])
            self._vram_compute_pending[v_slot] = False
        self._gpu_slot_table_set_async(old_key[0], old_key[1], -1)
        if old_key in self._ram_key_to_slot:
            return
        demote_r = self._select_ram_victim(exclude_slots=pinned_ram_slots)
        if demote_r is None:
            return
        rst = self._ram_slots[demote_r]
        if rst.key is not None:
            del self._ram_key_to_slot[rst.key]
            self._ram_evictions += 1
        self._memcpy_dtoh_async(self._ram_slot_ptr(demote_r), self._vram_slot_ptr(v_slot), self._slot_bytes)
        self._ram_d2h_events[demote_r].record(self.h2d_stream)
        self._ram_d2h_pending[demote_r] = True
        rst.key = old_key
        rst.access_count = 1
        rst.is_protected = False
        rst.last_tick = self._tick
        self._ram_key_to_slot[old_key] = demote_r
        self._vram_to_ram_demotions += 1
        self._pcie_d2h_bytes += self._slot_bytes

    def _issue_ram_to_vram_h2d(self, v_slot: int, r_slot: int, key: tuple[int, int], *, pin_vram: bool) -> None:
        if self._vram_compute_pending[v_slot]:
            self.h2d_stream.wait_event(self._vram_compute_events[v_slot])
            self._vram_compute_pending[v_slot] = False
        self._memcpy_htod_async(self._vram_slot_ptr(v_slot), self._ram_slot_ptr(r_slot), self._slot_bytes)
        self._gpu_slot_table_set_async(key[0], key[1], v_slot)
        self._vram_h2d_events[v_slot].record(self.h2d_stream)
        self._vram_h2d_ready[v_slot] = True
        self._ram_h2d_events[r_slot].record(self.h2d_stream)
        self._ram_h2d_pending[r_slot] = True

        vst = self._vram_slots[v_slot]
        vst.key = key
        vst.pinned = pin_vram
        vst.access_count = 1
        vst.is_protected = False
        vst.last_tick = self._tick
        self._vram_key_to_slot[key] = v_slot
        self._pcie_h2d_bytes += self._slot_bytes

    def _aot_file_path(self, layer: int, expert_id: int) -> Path | None:
        if self._aot_dir is None:
            return None
        return self._aot_dir / f"l{layer:02d}_e{expert_id:04d}.bin"

    def _try_read_valid_aot_into(self, layer: int, expert_id: int, dst_ptr: int) -> bool:
        if self._local_flat_aot is not None and self._local_flat_aot.has_expert(layer, expert_id):
            self._local_flat_aot.read_aot_expert_into(layer, expert_id, dst_ptr)
            return True
        path = self._aot_file_path(layer, expert_id)
        if path is None or not path.is_file():
            return False
        assert self._sub4_layout is not None
        expected_size = _AOT_SUB4_HEADER_STRUCT.size + self._slot_bytes
        if int(path.stat().st_size) != expected_size:
            raise ValueError(f"Corrupted AOT sub4 cache file {path}")
        fd = os.open(str(path), os.O_RDONLY)
        try:
            hdr_raw = _pread_exact_fd(fd, _AOT_SUB4_HEADER_STRUCT.size, 0, path)
            magic, ver, h_layer, h_eid, h_slot_b, h_dig, h_w1nb, h_w2nb = _AOT_SUB4_HEADER_STRUCT.unpack(hdr_raw)
            if (
                magic != _AOT_SUB4_MAGIC
                or ver != _AOT_SUB4_VERSION
                or h_layer != layer
                or h_eid != expert_id
                or h_slot_b != self._slot_bytes
                or h_dig != self._sub4_layout.codec_digest
                or h_w1nb != self._sub4_layout.proj_nbytes["w1"]
                or h_w2nb != self._sub4_layout.proj_nbytes["w2"]
            ):
                raise ValueError(f"Mismatched AOT sub4 cache header in {path}")
            payload = _pread_exact_fd(fd, self._slot_bytes, _AOT_SUB4_HEADER_STRUCT.size, path)
            _ptr_memoryview(dst_ptr, self._slot_bytes)[:] = payload
            return True
        finally:
            os.close(fd)

    def _write_aot_file(self, layer: int, expert_id: int, r_slot: int) -> None:
        path = self._aot_file_path(layer, expert_id)
        if path is None:
            return
        assert self._sub4_layout is not None
        self._wait_ram_slot_cpu_writable(r_slot)
        hdr = _AOT_SUB4_HEADER_STRUCT.pack(
            _AOT_SUB4_MAGIC,
            _AOT_SUB4_VERSION,
            int(layer),
            int(expert_id),
            int(self._slot_bytes),
            self._sub4_layout.codec_digest,
            int(self._sub4_layout.proj_nbytes["w1"]),
            int(self._sub4_layout.proj_nbytes["w2"]),
        )
        tmp_path = path.parent / f".{path.name}.{os.getpid()}.tmp"
        mv = _ptr_memoryview(self._ram_slot_ptr(r_slot), self._slot_bytes)
        try:
            with tmp_path.open("wb") as fh:
                fh.write(hdr)
                fh.write(mv)
                fh.flush()
            os.replace(tmp_path, path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
        self._aot_cache_writes += 1

    def _load_direct_net_cold_misses(
        self, layer: int, misses: list[tuple[int, int]], *, pin_vram: bool, use_aot: bool
    ) -> None:
        """Stream pre-packed flat AOT (sub-4 or MXFP4) or raw MXFP4 slots directly into DDR5 -> VRAM."""
        chunk_cap = max(1, self._num_ram_slots)
        for base in range(0, len(misses), chunk_cap):
            chunk = misses[base : base + chunk_cap]
            assigned_ram: list[tuple[int, int, int]] = []
            pinned_r: set[int] = set()
            try:
                for ei, v_slot in chunk:
                    r_slot = self._select_ram_victim(exclude_slots=pinned_r)
                    assert r_slot is not None
                    rst = self._ram_slots[r_slot]
                    if rst.key is not None:
                        del self._ram_key_to_slot[rst.key]
                        rst.key = None
                        self._ram_evictions += 1
                    rst.pinned = True
                    pinned_r.add(r_slot)
                    self._wait_ram_slot_cpu_writable(r_slot)
                    assigned_ram.append((ei, v_slot, r_slot))

                net_reqs = [(layer, ei, self._ram_slot_ptr(r_slot)) for ei, _vs, r_slot in assigned_ram]
                t0 = time.perf_counter()
                b0, b1 = self._client.fetch_experts_into(net_reqs, self._slot_bytes, use_aot=use_aot)
                self._net_read_ms += (time.perf_counter() - t0) * 1000.0
                self._net_read_bytes += b0 + b1
                self._rail0_bytes += b0
                self._rail1_bytes += b1
                if use_aot:
                    self._aot_cache_hits += len(assigned_ram)

                for ei, v_slot, r_slot in assigned_ram:
                    key = (layer, ei)
                    rst = self._ram_slots[r_slot]
                    rst.key = key
                    rst.access_count = 1
                    rst.is_protected = False
                    rst.last_tick = self._tick
                    self._ram_key_to_slot[key] = r_slot
                    self._evict_vram_slot(v_slot, pinned_ram_slots=pinned_r)
                    self._issue_ram_to_vram_h2d(v_slot, r_slot, key, pin_vram=pin_vram)
            finally:
                for r_slot in pinned_r:
                    self._ram_slots[r_slot].pinned = False

    def _load_mxfp4_cold_misses(self, layer: int, misses: list[tuple[int, int]], *, pin_vram: bool) -> None:
        self._load_direct_net_cold_misses(layer, misses, pin_vram=pin_vram, use_aot=(layer in self._remote_aot_layers))

    def _load_sub4_cold_misses(self, layer: int, misses: list[tuple[int, int]], *, pin_vram: bool) -> None:
        assert self._sub4_layout is not None
        slay = self._sub4_layout
        mlay = self._mxfp4_layout

        # Fast path: ws-2 serves pre-packed flat AOT sub-4 blobs directly over dual-rail TCP (sub4_quant_s == 0!).
        if layer in self._remote_aot_layers and self._local_flat_aot is None:
            self._load_direct_net_cold_misses(layer, misses, pin_vram=pin_vram, use_aot=True)
            return

        if self._mxfp4_host_stage is None:
            with allow_compiler_frontend("sm120_ep_transport.sub4_stage"):
                self._mxfp4_host_stage = _alloc_pinned_u8(mlay.slot_bytes)
        stage_ptr = int(self._mxfp4_host_stage.data_ptr())
        proj_pairs: tuple[tuple[str, int, int], ...] = (("w1", 0, 1), ("w3", 2, 3), ("w2", 4, 5))

        rem_remote_aot: list[tuple[int, int]] = []
        for ei, v_slot in misses:
            key = (layer, ei)
            r_slot = self._select_ram_victim()
            assert r_slot is not None
            rst = self._ram_slots[r_slot]
            if rst.key is not None:
                del self._ram_key_to_slot[rst.key]
                rst.key = None
                self._ram_evictions += 1
            rst.pinned = True
            try:
                self._wait_ram_slot_cpu_writable(r_slot)
                if self._try_read_valid_aot_into(layer, ei, self._ram_slot_ptr(r_slot)):
                    self._aot_cache_hits += 1
                    rst.key = key
                    rst.access_count = 1
                    rst.is_protected = False
                    rst.last_tick = self._tick
                    self._ram_key_to_slot[key] = r_slot
                    self._evict_vram_slot(v_slot, pinned_ram_slots={r_slot})
                    self._issue_ram_to_vram_h2d(v_slot, r_slot, key, pin_vram=pin_vram)
                    continue
                if layer in self._remote_aot_layers:
                    rst.pinned = False
                    rem_remote_aot.append((ei, v_slot))
                    continue

                t0 = time.perf_counter()
                b0, b1 = self._client.fetch_experts_into([(layer, ei, stage_ptr)], mlay.slot_bytes, use_aot=False)
                self._net_read_ms += (time.perf_counter() - t0) * 1000.0
                self._net_read_bytes += b0 + b1
                self._rail0_bytes += b0
                self._rail1_bytes += b1

                self._evict_vram_slot(v_slot, pinned_ram_slots={r_slot})
                if self._vram_compute_pending[v_slot]:
                    self.h2d_stream.wait_event(self._vram_compute_events[v_slot])
                    self._vram_compute_pending[v_slot] = False

                tq0 = time.perf_counter()
                with torch.cuda.stream(self.h2d_stream), allow_compiler_frontend("sm120_ep_transport.quant_sub4"):
                    dst_row = self._vram_arena[v_slot]
                    for proj_nm, w_idx, s_idx in proj_pairs:
                        w_off, w_nb, w_sh = mlay.tensor_offsets[w_idx], mlay.tensor_nbytes[w_idx], mlay.tensor_shapes[w_idx]
                        s_off, s_nb, s_sh = mlay.tensor_offsets[s_idx], mlay.tensor_nbytes[s_idx], mlay.tensor_shapes[s_idx]
                        w_gpu = self._mxfp4_host_stage[w_off : w_off + w_nb].view(w_sh).to(device=self.device, non_blocking=False)
                        s_gpu = self._mxfp4_host_stage[s_off : s_off + s_nb].view(s_sh).to(device=self.device, non_blocking=False)
                        w_f32 = decode_mxfp4_tensor(w_gpu, s_gpu, out_dtype=torch.float32, lut_f32=self._fp4_lut_gpu)
                        del w_gpu, s_gpu
                        sal_d = self._salience_for_proj(layer, ei, proj_nm)
                        blob, s_offs = _pack_remote_sub4_tensor(
                            w_f32,
                            slay.codec_expr,
                            align_bytes=_ALIGN_BYTES,
                            fwht64_mat=self._fwht64_mat_gpu,
                            copacked=self._copacked_req,
                            salience_d=sal_d,
                            salience_power=self._salience_power,
                            salience_clamp=self._salience_clamp,
                        )
                        del w_f32
                        exp_nb = slay.proj_nbytes[proj_nm]
                        if int(blob.numel()) != exp_nb or tuple(s_offs) != slay.proj_stream_offsets[proj_nm]:
                            raise RuntimeError(f"Packed sub4 layout mismatch for (layer={layer}, expert={ei}, proj={proj_nm})")
                        poff = slay.proj_offsets[proj_nm]
                        dst_row[poff : poff + exp_nb].copy_(blob, non_blocking=True)
                        del blob
                self._sub4_quant_ms += (time.perf_counter() - tq0) * 1000.0
                self._pcie_h2d_bytes += mlay.payload_bytes

                self._gpu_slot_table_set_async(layer, ei, v_slot)
                self._vram_h2d_events[v_slot].record(self.h2d_stream)
                self._vram_h2d_ready[v_slot] = True

                self._memcpy_dtoh_async(self._ram_slot_ptr(r_slot), self._vram_slot_ptr(v_slot), self._slot_bytes)
                self._ram_d2h_events[r_slot].record(self.h2d_stream)
                self._ram_d2h_pending[r_slot] = True
                self._pcie_d2h_bytes += self._slot_bytes

                vst = self._vram_slots[v_slot]
                vst.key = key
                vst.pinned = pin_vram
                vst.access_count = 1
                vst.is_protected = False
                vst.last_tick = self._tick
                self._vram_key_to_slot[key] = v_slot

                rst.key = key
                rst.access_count = 1
                rst.is_protected = False
                rst.last_tick = self._tick
                self._ram_key_to_slot[key] = r_slot

                if self._aot_dir is not None:
                    self._write_aot_file(layer, ei, r_slot)
            finally:
                rst.pinned = False

        if rem_remote_aot:
            self._load_direct_net_cold_misses(layer, rem_remote_aot, pin_vram=pin_vram, use_aot=True)

    def _preload_is_direct_net_readable(self, layer: int, eid: int) -> bool:
        if self.weight_mode == "mxfp4_native":
            return True
        if layer in self._remote_aot_layers:
            return True
        if self._local_flat_aot is not None and self._local_flat_aot.has_expert(layer, eid):
            return True
        p = self._aot_file_path(layer, eid)
        return p is not None and p.is_file()

    def _preload_quant_sub4_remote(self, layer: int, eid: int, dst_gpu_row: torch.Tensor) -> tuple[int, float]:
        assert self._sub4_layout is not None
        slay = self._sub4_layout
        mlay = self._mxfp4_layout
        if self._mxfp4_host_stage is None:
            with allow_compiler_frontend("sm120_ep_transport.sub4_stage"):
                self._mxfp4_host_stage = _alloc_pinned_u8(mlay.slot_bytes)
        stage_ptr = int(self._mxfp4_host_stage.data_ptr())
        t0 = time.perf_counter()
        b0, b1 = self._client.fetch_experts_into([(layer, eid, stage_ptr)], mlay.slot_bytes, use_aot=False)
        self._net_read_ms += (time.perf_counter() - t0) * 1000.0
        self._net_read_bytes += b0 + b1
        self._rail0_bytes += b0
        self._rail1_bytes += b1
        proj_pairs: tuple[tuple[str, int, int], ...] = (("w1", 0, 1), ("w3", 2, 3), ("w2", 4, 5))
        tq0 = time.perf_counter()
        with torch.cuda.stream(self.h2d_stream), allow_compiler_frontend("sm120_ep_transport.preload_quant"):
            for proj_nm, w_idx, s_idx in proj_pairs:
                w_off, w_nb, w_sh = mlay.tensor_offsets[w_idx], mlay.tensor_nbytes[w_idx], mlay.tensor_shapes[w_idx]
                s_off, s_nb, s_sh = mlay.tensor_offsets[s_idx], mlay.tensor_nbytes[s_idx], mlay.tensor_shapes[s_idx]
                w_gpu = self._mxfp4_host_stage[w_off : w_off + w_nb].view(w_sh).to(device=self.device, non_blocking=False)
                s_gpu = self._mxfp4_host_stage[s_off : s_off + s_nb].view(s_sh).to(device=self.device, non_blocking=False)
                w_f32 = decode_mxfp4_tensor(w_gpu, s_gpu, out_dtype=torch.float32, lut_f32=self._fp4_lut_gpu)
                del w_gpu, s_gpu
                sal_d = self._salience_for_proj(layer, eid, proj_nm)
                blob, s_offs = _pack_remote_sub4_tensor(
                    w_f32,
                    slay.codec_expr,
                    align_bytes=_ALIGN_BYTES,
                    fwht64_mat=self._fwht64_mat_gpu,
                    copacked=self._copacked_req,
                    salience_d=sal_d,
                    salience_power=self._salience_power,
                    salience_clamp=self._salience_clamp,
                )
                del w_f32
                exp_nb = slay.proj_nbytes[proj_nm]
                if int(blob.numel()) != exp_nb or tuple(s_offs) != slay.proj_stream_offsets[proj_nm]:
                    raise RuntimeError(f"Packed sub4 layout mismatch for (layer={layer}, expert={eid}, proj={proj_nm})")
                poff = slay.proj_offsets[proj_nm]
                dst_gpu_row[poff : poff + exp_nb].copy_(blob, non_blocking=True)
                del blob
        q_ms = (time.perf_counter() - tq0) * 1000.0
        self._sub4_quant_ms += q_ms
        self._pcie_h2d_bytes += mlay.payload_bytes
        return b0 + b1, q_ms

    def preload_experts(
        self,
        expert_ids_by_layer: Mapping[int, Sequence[int]] | None = None,
        *,
        fill_vram: bool = True,
        fill_ram: bool = True,
        interleave_layers: bool = True,
        sync: bool = True,
    ) -> dict[str, Any]:
        """Bulk-populate VRAM slots first, then exclusive Pinned DDR5 slots over dual-rail TCP."""
        if self._closed:
            raise RuntimeError("RemoteSafetensorsMoECache is closed")
        t_start = time.perf_counter()
        lo, hi = self._expert_range
        if expert_ids_by_layer is None:
            raw_map: dict[int, list[int]] = {li: list(range(lo, hi)) for li in self._layers}
        else:
            raw_map = {}
            for raw_l, raw_eids in expert_ids_by_layer.items():
                li = int(raw_l)
                if li not in self._layers:
                    raise KeyError(f"Layer {li} not covered by RemoteSafetensorsMoECache")
                uniq = list(dict.fromkeys(int(e) for e in raw_eids if lo <= int(e) < hi))
                if uniq:
                    raw_map[li] = uniq

        prot_req: dict[int, list[int]] = {}
        bulk_req: dict[int, list[int]] = {}
        for li, eids in sorted(raw_map.items()):
            if self._protected_cache is not None and li in self._protected_layer_set:
                prot_req[li] = eids
            else:
                bulk_req[li] = eids

        prot_summary: dict[str, Any] | None = None
        if prot_req and self._protected_cache is not None:
            prot_summary = self._protected_cache.preload_experts(
                prot_req,
                fill_vram=fill_vram,
                fill_ram=fill_ram,
                interleave_layers=interleave_layers,
                sync=sync,
            )

        ordered_keys: list[tuple[int, int]] = []
        if bulk_req:
            layer_order = sorted(bulk_req.keys())
            if interleave_layers:
                max_len = max(len(bulk_req[li]) for li in layer_order)
                for idx in range(max_len):
                    for li in layer_order:
                        if idx < len(bulk_req[li]):
                            ordered_keys.append((li, bulk_req[li][idx]))
            else:
                for li in layer_order:
                    for ei in bulk_req[li]:
                        ordered_keys.append((li, ei))

        vram_loaded = 0
        ram_loaded = 0
        vram_already = 0
        ram_already = 0
        skipped_cap = 0
        aot_hits_total = 0
        net_bytes_total = 0
        h2d_bytes_total = 0
        sub4_quant_ms_total = 0.0

        def _fetch_direct_batch(keys: Sequence[tuple[int, int]], dst_slots: Sequence[int], dst_base_ptr: int) -> tuple[int, int]:
            aot_reqs: list[tuple[int, int, int]] = []
            raw_reqs: list[tuple[int, int, int]] = []
            local_hits = 0
            for (li, ei), slot_idx in zip(keys, dst_slots):
                ptr = int(dst_base_ptr) + int(slot_idx) * self._slot_bytes
                if self._try_read_valid_aot_into(li, ei, ptr):
                    local_hits += 1
                    self._aot_cache_hits += 1
                elif li in self._remote_aot_layers:
                    aot_reqs.append((li, ei, ptr))
                else:
                    raw_reqs.append((li, ei, ptr))
            b_tot = 0
            a_hits = local_hits
            if aot_reqs:
                t0 = time.perf_counter()
                b0, b1 = self._client.fetch_experts_into(aot_reqs, self._slot_bytes, use_aot=True)
                self._net_read_ms += (time.perf_counter() - t0) * 1000.0
                self._net_read_bytes += b0 + b1
                self._rail0_bytes += b0
                self._rail1_bytes += b1
                self._aot_cache_hits += len(aot_reqs)
                b_tot += b0 + b1
                a_hits += len(aot_reqs)
            if raw_reqs:
                t0 = time.perf_counter()
                b0, b1 = self._client.fetch_experts_into(raw_reqs, self._slot_bytes, use_aot=False)
                self._net_read_ms += (time.perf_counter() - t0) * 1000.0
                self._net_read_bytes += b0 + b1
                self._rail0_bytes += b0
                self._rail1_bytes += b1
                b_tot += b0 + b1
            return b_tot, a_hits

        if ordered_keys and self._num_vram_slots > 0:
            with torch.cuda.device(self.device):
                need_vram_or_ram: list[tuple[int, int]] = []
                for key in ordered_keys:
                    if key in self._vram_key_to_slot:
                        vram_already += 1
                    else:
                        need_vram_or_ram.append(key)

                vram_targets: list[tuple[int, int, int]] = []
                remaining_for_ram: list[tuple[int, int]] = []
                if fill_vram:
                    free_vslots = [st.slot_id for st in self._vram_slots if st.key is None and not st.pinned]
                    fv_idx = 0
                    for key in need_vram_or_ram:
                        if fv_idx < len(free_vslots):
                            vram_targets.append((key[0], key[1], free_vslots[fv_idx]))
                            fv_idx += 1
                        else:
                            remaining_for_ram.append(key)
                else:
                    remaining_for_ram = need_vram_or_ram

                vram_from_ram: list[tuple[int, int, int]] = []
                vram_direct: list[tuple[int, int, int]] = []
                vram_quant: list[tuple[int, int, int]] = []
                for li, ei, v_slot in vram_targets:
                    key = (li, ei)
                    if key in self._ram_key_to_slot:
                        vram_from_ram.append((li, ei, v_slot))
                    elif self._preload_is_direct_net_readable(li, ei):
                        vram_direct.append((li, ei, v_slot))
                    else:
                        vram_quant.append((li, ei, v_slot))

                for li, ei, v_slot in vram_from_ram:
                    key = (li, ei)
                    r_slot = self._ram_key_to_slot[key]
                    self._issue_ram_to_vram_h2d(v_slot, r_slot, key, pin_vram=False)
                    vram_loaded += 1
                    h2d_bytes_total += self._slot_bytes

                if vram_direct:
                    free_rslots = [st.slot_id for st in self._ram_slots if st.key is None and not st.pinned]
                    tmp_stage_buf: torch.Tensor | None = None
                    try:
                        if free_rslots:
                            stage_slots = free_rslots[: min(16, len(free_rslots))]
                            stage_base_ptr = self._ram_base_ptr
                            use_ram_slots = True
                        else:
                            tmp_stage_buf = _alloc_pinned_u8(self._slot_bytes)
                            stage_slots = [0]
                            stage_base_ptr = int(tmp_stage_buf.data_ptr())
                            use_ram_slots = False
                        chunk_sz = len(stage_slots)
                        for b0 in range(0, len(vram_direct), chunk_sz):
                            chunk = vram_direct[b0 : b0 + chunk_sz]
                            use_s = stage_slots[: len(chunk)]
                            if use_ram_slots:
                                for rs in use_s:
                                    self._wait_ram_slot_cpu_writable(rs)
                            else:
                                self.h2d_stream.synchronize()
                            b_bytes, a_hits = _fetch_direct_batch(
                                [(li, ei) for li, ei, _vs in chunk], use_s, stage_base_ptr
                            )
                            net_bytes_total += b_bytes
                            aot_hits_total += a_hits
                            for (li, ei, v_slot), rs in zip(chunk, use_s):
                                src_ptr = stage_base_ptr + rs * self._slot_bytes
                                self._memcpy_htod_async(
                                    self._vram_slot_ptr(v_slot), src_ptr, self._slot_bytes, record_timing=False
                                )
                                self._gpu_slot_table_set_async(li, ei, v_slot)
                                self._vram_h2d_events[v_slot].record(self.h2d_stream)
                                self._vram_h2d_ready[v_slot] = True
                                if use_ram_slots:
                                    self._ram_h2d_events[rs].record(self.h2d_stream)
                                    self._ram_h2d_pending[rs] = True
                                key = (li, ei)
                                vst = self._vram_slots[v_slot]
                                vst.key = key
                                vst.pinned = False
                                vst.access_count = 1
                                vst.is_protected = False
                                vst.last_tick = self._tick
                                self._vram_key_to_slot[key] = v_slot
                                self._pcie_h2d_bytes += self._slot_bytes
                                h2d_bytes_total += self._slot_bytes
                                vram_loaded += 1
                        if tmp_stage_buf is not None:
                            self.h2d_stream.synchronize()
                    finally:
                        del tmp_stage_buf

                for li, ei, v_slot in vram_quant:
                    b_bytes, q_ms = self._preload_quant_sub4_remote(li, ei, self._vram_arena[v_slot])
                    net_bytes_total += b_bytes
                    h2d_bytes_total += b_bytes
                    sub4_quant_ms_total += q_ms
                    self._gpu_slot_table_set_async(li, ei, v_slot)
                    self._vram_h2d_events[v_slot].record(self.h2d_stream)
                    self._vram_h2d_ready[v_slot] = True
                    key = (li, ei)
                    vst = self._vram_slots[v_slot]
                    vst.key = key
                    vst.pinned = False
                    vst.access_count = 1
                    vst.is_protected = False
                    vst.last_tick = self._tick
                    self._vram_key_to_slot[key] = v_slot
                    vram_loaded += 1

                if fill_ram and remaining_for_ram:
                    free_rslots = [st.slot_id for st in self._ram_slots if st.key is None and not st.pinned]
                    fr_idx = 0
                    ram_direct: list[tuple[int, int, int]] = []
                    ram_quant: list[tuple[int, int, int]] = []
                    for key in remaining_for_ram:
                        if key in self._ram_key_to_slot:
                            ram_already += 1
                            continue
                        if fr_idx >= len(free_rslots):
                            skipped_cap += 1
                            continue
                        r_slot = free_rslots[fr_idx]
                        fr_idx += 1
                        if self._preload_is_direct_net_readable(key[0], key[1]):
                            ram_direct.append((key[0], key[1], r_slot))
                        else:
                            ram_quant.append((key[0], key[1], r_slot))

                    if ram_direct:
                        batch_sz = 16
                        for b0 in range(0, len(ram_direct), batch_sz):
                            chunk = ram_direct[b0 : b0 + batch_sz]
                            for _li, _ei, rs in chunk:
                                self._wait_ram_slot_cpu_writable(rs)
                            b_bytes, a_hits = _fetch_direct_batch(
                                [(li, ei) for li, ei, _rs in chunk],
                                [rs for _li, _ei, rs in chunk],
                                self._ram_base_ptr,
                            )
                            net_bytes_total += b_bytes
                            aot_hits_total += a_hits
                            for li, ei, rs in chunk:
                                key = (li, ei)
                                rst = self._ram_slots[rs]
                                rst.key = key
                                rst.pinned = False
                                rst.access_count = 1
                                rst.is_protected = False
                                rst.last_tick = self._tick
                                self._ram_key_to_slot[key] = rs
                                ram_loaded += 1

                    if ram_quant:
                        with allow_compiler_frontend("sm120_ep_transport.preload_ram_quant_tmp"):
                            tmp_gpu_slot = torch.empty((self._slot_bytes,), dtype=torch.uint8, device=self.device)
                        try:
                            tmp_gpu_ptr = int(tmp_gpu_slot.data_ptr())
                            for li, ei, rs in ram_quant:
                                self._wait_ram_slot_cpu_writable(rs)
                                b_bytes, q_ms = self._preload_quant_sub4_remote(li, ei, tmp_gpu_slot)
                                net_bytes_total += b_bytes
                                h2d_bytes_total += b_bytes
                                sub4_quant_ms_total += q_ms
                                self._memcpy_dtoh_async(self._ram_slot_ptr(rs), tmp_gpu_ptr, self._slot_bytes)
                                self._ram_d2h_events[rs].record(self.h2d_stream)
                                self._ram_d2h_pending[rs] = True
                                self._pcie_d2h_bytes += self._slot_bytes
                                key = (li, ei)
                                rst = self._ram_slots[rs]
                                rst.key = key
                                rst.pinned = False
                                rst.access_count = 1
                                rst.is_protected = False
                                rst.last_tick = self._tick
                                self._ram_key_to_slot[key] = rs
                                if self._aot_dir is not None:
                                    self._write_aot_file(li, ei, rs)
                                ram_loaded += 1
                            self.h2d_stream.synchronize()
                        finally:
                            del tmp_gpu_slot
                elif remaining_for_ram:
                    for key in remaining_for_ram:
                        if key in self._ram_key_to_slot:
                            ram_already += 1
                        else:
                            skipped_cap += 1

                if sync:
                    self.h2d_stream.synchronize()
                    for vs in range(self._num_vram_slots):
                        self._vram_h2d_ready[vs] = False
                    for li in self._layer_h2d_pending:
                        self._layer_h2d_pending[li] = False
                    for rs in range(self._num_ram_slots):
                        self._ram_h2d_pending[rs] = False
                        self._ram_d2h_pending[rs] = False
                    self._drain_h2d_timings(force_sync=True)

        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        ps = prot_summary or {}
        return {
            "requested_experts": len(ordered_keys) + int(ps.get("requested_experts", 0)),
            "vram_loaded": vram_loaded + int(ps.get("vram_loaded", 0)),
            "ram_loaded": ram_loaded + int(ps.get("ram_loaded", 0)),
            "vram_already_resident": vram_already + int(ps.get("vram_already_resident", 0)),
            "ram_already_resident": ram_already + int(ps.get("ram_already_resident", 0)),
            "skipped_capacity": skipped_cap + int(ps.get("skipped_capacity", 0)),
            "aot_hits": aot_hits_total + int(ps.get("aot_hits", 0)),
            "net_read_bytes": net_bytes_total + int(ps.get("net_read_bytes", 0)),
            "pcie_h2d_bytes": h2d_bytes_total + int(ps.get("pcie_h2d_bytes", 0)),
            "sub4_quant_ms": sub4_quant_ms_total + float(ps.get("sub4_quant_ms", 0.0)),
            "sub4_quant_s": (sub4_quant_ms_total + float(ps.get("sub4_quant_ms", 0.0))) / 1000.0,
            "elapsed_ms": elapsed_ms,
        }

    def prefetch_layer_async(
        self,
        next_layer: int,
        likely_eids: Sequence[int],
        *,
        allow_ssd: bool = False,
        allow_net: bool = False,
    ) -> tuple[int, ...]:
        """Non-blocking next-layer PCIe H2D promotion on ``self.h2d_stream`` updating GPU ``expert_to_slot``."""
        if self._closed:
            raise RuntimeError("RemoteSafetensorsMoECache is closed")
        li = int(next_layer)
        if li not in self._layers:
            raise KeyError(f"Layer {li} not covered by RemoteSafetensorsMoECache")
        lo, hi = self._expert_range
        req_ids = [int(e) for e in likely_eids if lo <= int(e) < hi]
        if not req_ids:
            return ()
        if self._protected_cache is not None and li in self._protected_layer_set:
            return self._protected_cache.prefetch_layer_async(li, req_ids, allow_ssd=allow_ssd, allow_net=allow_net)
        if self._num_vram_slots <= 0:
            return tuple(-1 for _ in req_ids)

        unique_ids = list(dict.fromkeys(req_ids))
        do_net = bool(allow_net or allow_ssd)
        with torch.cuda.device(self.device):
            protected_v: set[int] = {st.slot_id for st in self._vram_slots if st.pinned}
            for ei in unique_ids:
                if (vs := self._vram_key_to_slot.get((li, ei))) is not None:
                    protected_v.add(vs)

            ram_to_stage: list[tuple[int, int]] = []
            net_to_stage: list[tuple[int, int]] = []
            for ei in unique_ids:
                key = (li, ei)
                if key in self._vram_key_to_slot:
                    self._prefetch_vram_hits += 1
                    continue
                if key in self._ram_key_to_slot:
                    v_slot = self._select_tier_victim(self._vram_slots, exclude_slots=protected_v)
                    if v_slot is None:
                        break
                    protected_v.add(v_slot)
                    self._prefetch_ram_hits += 1
                    ram_to_stage.append((ei, v_slot))
                elif do_net:
                    v_slot = self._select_tier_victim(self._vram_slots, exclude_slots=protected_v)
                    if v_slot is None:
                        break
                    protected_v.add(v_slot)
                    self._prefetch_net_misses += 1
                    net_to_stage.append((ei, v_slot))

            if ram_to_stage:
                pinned_ram: set[int] = set()
                try:
                    for ei, _vs in ram_to_stage:
                        r_slot = self._ram_key_to_slot[(li, ei)]
                        self._ram_slots[r_slot].pinned = True
                        pinned_ram.add(r_slot)
                    for ei, v_slot in ram_to_stage:
                        key = (li, ei)
                        r_slot = self._ram_key_to_slot[key]
                        self._evict_vram_slot(v_slot, pinned_ram_slots=pinned_ram)
                        self._issue_ram_to_vram_h2d(v_slot, r_slot, key, pin_vram=False)
                finally:
                    for r_slot in pinned_ram:
                        self._ram_slots[r_slot].pinned = False

            if net_to_stage:
                if self.weight_mode == "mxfp4_native":
                    self._load_mxfp4_cold_misses(li, net_to_stage, pin_vram=False)
                else:
                    self._load_sub4_cold_misses(li, net_to_stage, pin_vram=False)

            return tuple(self._vram_key_to_slot.get((li, ei), -1) for ei in req_ids)

    def ensure_experts_for_gpu_routing(
        self,
        layer: int,
        topk_indices: torch.Tensor | None = None,
        *,
        rank_expert_start: int | None = None,
        rank_expert_end: int | None = None,
        active_expert_ids_cpu: Sequence[int] | None = None,
        compute_stream: torch.cuda.Stream | None = None,
        allow_sync: bool = True,
    ) -> GpuMoERoutingResult:
        """Ensure active experts for GPU-side grouped indirect MoE are VRAM-resident (zero-sync fast path)."""
        if self._closed:
            raise RuntimeError("RemoteSafetensorsMoECache is closed")
        li = int(layer)
        if li not in self._layers:
            raise KeyError(f"Layer {li} not covered by RemoteSafetensorsMoECache")
        lo = self._expert_range[0] if rank_expert_start is None else int(rank_expert_start)
        hi = self._expert_range[1] if rank_expert_end is None else int(rank_expert_end)
        if self._protected_cache is not None and li in self._protected_layer_set:
            return self._protected_cache.ensure_experts_for_gpu_routing(
                li,
                topk_indices,
                rank_expert_start=lo,
                rank_expert_end=hi,
                active_expert_ids_cpu=active_expert_ids_cpu,
                compute_stream=compute_stream,
                allow_sync=allow_sync,
            )
        if lo < 0 or hi < lo or hi > self._num_experts:
            raise ValueError(f"Invalid expert range [{lo}, {hi}) for num_experts={self._num_experts}")

        with torch.cuda.device(self.device):
            target_stream = compute_stream if compute_stream is not None else torch.cuda.current_stream(self.device)
            slab = self._slab_info_cache[li]

            if self.is_layer_all_vram_resident(li, rank_expert_start=lo, rank_expert_end=hi):
                if self._layer_h2d_pending.get(li, False):
                    ev = self._layer_h2d_events[li]
                    target_stream.wait_event(ev)
                    if not torch.cuda.is_current_stream_capturing() and ev.query():
                        self._layer_h2d_pending[li] = False
                return GpuMoERoutingResult(
                    slab=slab,
                    all_hit_vram=True,
                    had_cpu_sync=False,
                    staged_expert_ids=(),
                    all_range_resident=True,
                )

            had_sync = False
            if active_expert_ids_cpu is not None:
                in_range = list(dict.fromkeys(int(e) for e in active_expert_ids_cpu if lo <= int(e) < hi))
            else:
                if topk_indices is None:
                    raise ValueError(
                        f"Layer {li} experts [{lo}, {hi}) are not fully VRAM-resident; "
                        "pass topk_indices or active_expert_ids_cpu."
                    )
                is_capturing = torch.cuda.is_current_stream_capturing()
                if not allow_sync or is_capturing:
                    raise RuntimeError(
                        f"Layer {li} experts [{lo}, {hi}) are not all resident in VRAM "
                        f"({len(self._vram_resident_by_layer.get(li, ()))} resident); cannot perform CPU-GPU sync "
                        f"(allow_sync={allow_sync}, cuda_graph_capturing={is_capturing})."
                    )
                with allow_compiler_frontend("sm120_ep_transport.gpu_route_check"):
                    flat = topk_indices.detach().reshape(-1)
                    n_el = int(flat.numel())
                    if n_el == 0:
                        in_range = []
                    elif flat.device.type == "cpu":
                        in_range = list(dict.fromkeys(int(e) for e in flat.tolist() if lo <= int(e) < hi))
                    else:
                        if self._routing_idx_pin is None or int(self._routing_idx_pin.numel()) < n_el:
                            cap = max(512, n_el)
                            self._routing_idx_pin = _alloc_pinned_u8(cap * 4).view(torch.int32)
                        flat_i32 = flat if flat.dtype == torch.int32 else flat.to(dtype=torch.int32)
                        pin_view = self._routing_idx_pin[:n_el]
                        pin_view.copy_(flat_i32, non_blocking=False)
                        had_sync = True
                        in_range = list(dict.fromkeys(int(e) for e in pin_view.tolist() if lo <= int(e) < hi))

            if not in_range:
                return GpuMoERoutingResult(
                    slab=slab,
                    all_hit_vram=True,
                    had_cpu_sync=had_sync,
                    staged_expert_ids=(),
                    all_range_resident=False,
                )

            missing = [ei for ei in in_range if (li, ei) not in self._vram_key_to_slot]
            if not missing:
                if self._active_vram_slots and not self._active_compute_marked:
                    prev_stream = self._last_compute_stream if self._last_compute_stream is not None else target_stream
                    for prev_vs in self._active_vram_slots:
                        self._vram_compute_events[prev_vs].record(prev_stream)
                        self._vram_compute_pending[prev_vs] = True
                    self._active_compute_marked = True
                for st in self._vram_slots:
                    st.pinned = False
                self._tick += 1
                active_vslots: list[int] = []
                for ei in in_range:
                    v_slot = self._vram_key_to_slot[(li, ei)]
                    vst = self._vram_slots[v_slot]
                    vst.pinned = True
                    vst.access_count += 1
                    if vst.access_count >= 2:
                        vst.is_protected = True
                    vst.last_tick = self._tick
                    self._vram_hits += 1
                    active_vslots.append(v_slot)
                    if self._vram_h2d_ready[v_slot]:
                        target_stream.wait_event(self._vram_h2d_events[v_slot])
                self._active_vram_slots = tuple(active_vslots)
                self._last_compute_stream = target_stream
                self._active_compute_marked = False
                return GpuMoERoutingResult(
                    slab=slab,
                    all_hit_vram=True,
                    had_cpu_sync=had_sync,
                    staged_expert_ids=(),
                    all_range_resident=False,
                )

            self.get_experts(li, in_range, compute_stream=target_stream)
            return GpuMoERoutingResult(
                slab=slab,
                all_hit_vram=False,
                had_cpu_sync=had_sync,
                staged_expert_ids=tuple(missing),
                all_range_resident=self.is_layer_all_vram_resident(li, rank_expert_start=lo, rank_expert_end=hi),
            )

    def _make_expert_view(self, layer: int, expert_id: int, v_slot: int) -> ExpertMxfp4Views | ExpertSub4Views:
        if self.weight_mode == "mxfp4_native":
            w1_w, w1_s, w3_w, w3_s, w2_w, w2_s = self._vram_mxfp4_slices[v_slot]
            return ExpertMxfp4Views(
                layer=layer,
                expert_id=expert_id,
                slot_id=v_slot,
                w1_weight=w1_w,
                w1_scale=w1_s,
                w3_weight=w3_w,
                w3_scale=w3_s,
                w2_weight=w2_w,
                w2_scale=w2_s,
                w1_shape=self._mxfp4_layout.w1_shape,
                w3_shape=self._mxfp4_layout.w3_shape,
                w2_shape=self._mxfp4_layout.w2_shape,
            )
        assert self._sub4_layout is not None
        slay = self._sub4_layout
        b1, b3, b2, s1, s3, s2 = self._vram_sub4_slices[v_slot]
        extra: dict[str, Any] = {}
        fnames = ExpertSub4Views.__dataclass_fields__
        if "sub4_codec_name" in fnames:
            extra["sub4_codec_name"] = self._sub4_codec_name or ""
        if "uses_fwht64" in fnames:
            extra["uses_fwht64"] = self._uses_fwht64
        if "is_protected" in fnames:
            extra["is_protected"] = self._is_protected_subpool
        if "layout_id" in fnames:
            extra["layout_id"] = self._sub4_layout_id or ("copacked_64x64_v1" if "copack" in s1 else "separate_streams_v1")
        return ExpertSub4Views(
            layer=layer,
            expert_id=expert_id,
            slot_id=v_slot,
            w1_blob=b1,
            w3_blob=b3,
            w2_blob=b2,
            w1_stream_offsets=slay.proj_stream_offsets["w1"],
            w3_stream_offsets=slay.proj_stream_offsets["w3"],
            w2_stream_offsets=slay.proj_stream_offsets["w2"],
            w1_streams=s1,
            w3_streams=s3,
            w2_streams=s2,
            w1_shape=slay.w1_shape,
            w3_shape=slay.w3_shape,
            w2_shape=slay.w2_shape,
            codec_expr=slay.codec_expr,
            **extra,
        )

    def mark_compute_submitted(self, compute_stream: torch.cuda.Stream | None = None) -> None:
        if self._protected_cache is not None:
            self._protected_cache.mark_compute_submitted(compute_stream)
        if self._closed or not self._active_vram_slots:
            self._active_compute_marked = True
            return
        with torch.cuda.device(self.device):
            st = compute_stream if compute_stream is not None else (
                self._last_compute_stream if self._last_compute_stream is not None else torch.cuda.current_stream(self.device)
            )
            for v_slot in self._active_vram_slots:
                self._vram_compute_events[v_slot].record(st)
                self._vram_compute_pending[v_slot] = True
        self._active_compute_marked = True

    def get_experts(
        self,
        layer: int,
        expert_ids: Sequence[int],
        *,
        compute_stream: torch.cuda.Stream | None = None,
    ) -> list[ExpertMxfp4Views] | list[ExpertSub4Views]:
        if self._closed:
            raise RuntimeError("RemoteSafetensorsMoECache is closed")
        li = int(layer)
        if self._protected_cache is not None and li in self._protected_layer_set:
            return self._protected_cache.get_experts(li, expert_ids, compute_stream=compute_stream)
        if li not in self._layers:
            raise KeyError(f"Layer {li} not covered by RemoteSafetensorsMoECache")
        req_ids = [int(e) for e in expert_ids]
        lo, hi = self._expert_range
        for ei in req_ids:
            if not (lo <= ei < hi):
                raise KeyError(f"Expert (layer={li}, expert_id={ei}) outside owned range [{lo}, {hi})")
        unique_ids = list(dict.fromkeys(req_ids))
        if len(unique_ids) > self._num_vram_slots:
            raise RuntimeError(
                f"Layer {li} requested {len(unique_ids)} unique active experts > VRAM capacity {self._num_vram_slots}"
            )

        with torch.cuda.device(self.device):
            target_stream = compute_stream if compute_stream is not None else torch.cuda.current_stream(self.device)
            if not req_ids:
                return []

            if self._active_vram_slots and not self._active_compute_marked:
                prev_stream = self._last_compute_stream if self._last_compute_stream is not None else target_stream
                for prev_vs in self._active_vram_slots:
                    self._vram_compute_events[prev_vs].record(prev_stream)
                    self._vram_compute_pending[prev_vs] = True
                self._active_compute_marked = True

            for st in self._vram_slots:
                st.pinned = False
            self._tick += 1

            ram_hits: list[int] = []
            net_misses: list[int] = []

            for ei in unique_ids:
                key = (li, ei)
                v_slot = self._vram_key_to_slot.get(key)
                if v_slot is not None:
                    vst = self._vram_slots[v_slot]
                    vst.pinned = True
                    vst.access_count += 1
                    if vst.access_count >= 2:
                        vst.is_protected = True
                    vst.last_tick = self._tick
                    self._vram_hits += 1
                elif key in self._ram_key_to_slot:
                    ram_hits.append(ei)
                    self._ram_hits += 1
                else:
                    net_misses.append(ei)
                    self._net_misses += 1

            if ram_hits:
                pinned_ram: set[int] = set()
                try:
                    for ei in ram_hits:
                        r_slot = self._ram_key_to_slot[(li, ei)]
                        self._ram_slots[r_slot].pinned = True
                        pinned_ram.add(r_slot)
                    for ei in ram_hits:
                        key = (li, ei)
                        r_slot = self._ram_key_to_slot[key]
                        rst = self._ram_slots[r_slot]
                        rst.access_count += 1
                        if rst.access_count >= 2:
                            rst.is_protected = True
                        rst.last_tick = self._tick
                        v_slot = self._select_tier_victim(self._vram_slots)
                        if v_slot is None:
                            raise RuntimeError(f"All {self._num_vram_slots} VRAM slots pinned; cannot stage RAM hit {key}")
                        self._evict_vram_slot(v_slot, pinned_ram_slots=pinned_ram)
                        self._issue_ram_to_vram_h2d(v_slot, r_slot, key, pin_vram=True)
                finally:
                    for r_slot in pinned_ram:
                        self._ram_slots[r_slot].pinned = False

            if net_misses:
                reserved_misses: list[tuple[int, int]] = []
                reserved_v: set[int] = set()
                for ei in net_misses:
                    v_slot = self._select_tier_victim(self._vram_slots, exclude_slots=reserved_v)
                    if v_slot is None:
                        raise RuntimeError(
                            f"All {self._num_vram_slots} VRAM slots pinned; cannot stage remote miss (layer={li}, expert={ei})"
                        )
                    reserved_v.add(v_slot)
                    reserved_misses.append((ei, v_slot))

                if self.weight_mode == "mxfp4_native":
                    self._load_mxfp4_cold_misses(li, reserved_misses, pin_vram=True)
                else:
                    self._load_sub4_cold_misses(li, reserved_misses, pin_vram=True)

            active_vslots = tuple(self._vram_key_to_slot[(li, ei)] for ei in unique_ids)
            for v_slot in active_vslots:
                if self._vram_h2d_ready[v_slot]:
                    target_stream.wait_event(self._vram_h2d_events[v_slot])

            self._active_vram_slots = active_vslots
            self._last_compute_stream = target_stream
            self._active_compute_marked = False
            return [self._make_expert_view(li, ei, self._vram_key_to_slot[(li, ei)]) for ei in req_ids]

    def stats(self) -> RemoteMoECacheStats:
        if not self._closed:
            self._drain_h2d_timings(force_sync=True)
        ps = self._protected_cache.stats() if self._protected_cache is not None else None
        return RemoteMoECacheStats(
            vram_hits=self._vram_hits + (ps.vram_hits if ps else 0),
            ram_hits=self._ram_hits + (ps.ram_hits if ps else 0),
            net_misses=self._net_misses + (ps.net_misses if ps else 0),
            evictions=self._evictions + (ps.evictions if ps else 0),
            net_read_bytes=self._net_read_bytes + (ps.net_read_bytes if ps else 0),
            rail0_bytes=self._rail0_bytes + (ps.rail0_bytes if ps else 0),
            rail1_bytes=self._rail1_bytes + (ps.rail1_bytes if ps else 0),
            pcie_h2d_bytes=self._pcie_h2d_bytes + (ps.pcie_h2d_bytes if ps else 0),
            net_read_ms=self._net_read_ms + (ps.net_read_ms if ps else 0.0),
            h2d_ms=self._h2d_ms + (ps.h2d_ms if ps else 0.0),
            vram_bytes=self.vram_bytes,
            ram_bytes=self.ram_bytes,
            vram_budget_bytes=self.vram_budget_bytes,
            ram_budget_bytes=self.ram_budget_bytes,
            slot_bytes=self._slot_bytes,
            num_vram_slots=self.num_vram_slots,
            num_ram_slots=self.num_ram_slots,
            vram_resident_experts=len(self._vram_key_to_slot) + (ps.vram_resident_experts if ps else 0),
            ram_resident_experts=len(self._ram_key_to_slot) + (ps.ram_resident_experts if ps else 0),
            ram_evictions=self._ram_evictions + (ps.ram_evictions if ps else 0),
            vram_to_ram_demotions=self._vram_to_ram_demotions + (ps.vram_to_ram_demotions if ps else 0),
            pcie_d2h_bytes=self._pcie_d2h_bytes + (ps.pcie_d2h_bytes if ps else 0),
            aot_cache_hits=self._aot_cache_hits + (ps.aot_cache_hits if ps else 0),
            aot_cache_writes=self._aot_cache_writes + (ps.aot_cache_writes if ps else 0),
            sub4_quant_ms=self._sub4_quant_ms + (ps.sub4_quant_ms if ps else 0.0),
            prefetch_vram_hits=self._prefetch_vram_hits + (ps.prefetch_vram_hits if ps else 0),
            prefetch_ram_hits=self._prefetch_ram_hits + (ps.prefetch_ram_hits if ps else 0),
            prefetch_net_misses=self._prefetch_net_misses + (ps.prefetch_net_misses if ps else 0),
            weight_mode=self.weight_mode,
            dual_rail_enabled=self._client.dual_rail_enabled,
            has_flat_aot=self.has_flat_aot,
        )

    def reset_stats(self) -> None:
        if self._protected_cache is not None:
            self._protected_cache.reset_stats()
        if not self._closed:
            self._drain_h2d_timings(force_sync=True)
        self._vram_hits = 0
        self._ram_hits = 0
        self._net_misses = 0
        self._evictions = 0
        self._ram_evictions = 0
        self._vram_to_ram_demotions = 0
        self._net_read_bytes = 0
        self._rail0_bytes = 0
        self._rail1_bytes = 0
        self._pcie_h2d_bytes = 0
        self._pcie_d2h_bytes = 0
        self._net_read_ms = 0.0
        self._h2d_ms = 0.0
        self._sub4_quant_ms = 0.0
        self._aot_cache_hits = 0
        self._aot_cache_writes = 0
        self._prefetch_vram_hits = 0
        self._prefetch_ram_hits = 0
        self._prefetch_net_misses = 0

    def close(self) -> None:
        if self._closed:
            return
        try:
            if self._local_flat_aot is not None:
                self._local_flat_aot.close()
                self._local_flat_aot = None
            if self._protected_cache is not None:
                self._protected_cache.close()
                self._protected_cache = None
            self._drain_h2d_timings(force_sync=True)
            with torch.cuda.device(self.device):
                self.h2d_stream.synchronize()
        finally:
            self._closed = True
            self._client.close()
            self._vram_mxfp4_slices.clear()
            self._vram_sub4_slices.clear()
            self._slab_info_cache.clear()
            self._vram_slots.clear()
            self._vram_key_to_slot.clear()
            self._vram_resident_by_layer.clear()
            self._range_all_resident_cache.clear()
            self._ram_slots.clear()
            self._ram_key_to_slot.clear()
            self._layer_h2d_events.clear()
            self._layer_h2d_pending.clear()
            self._active_vram_slots = ()
            self._mxfp4_host_stage = None
            self._fp4_lut_gpu = None
            self._fwht64_mat_gpu = None
            if self._salience is not None:
                self._salience.clear_device_cache()
                self._salience = None
            self._expert_to_slot_gpu = None
            self._expert_to_slot_gpu_ptr = 0
            self._routing_idx_pin = None
            for attr in ("_vram_arena", "_ram_arena", "_ram_arena_flat"):
                if hasattr(self, attr):
                    delattr(self, attr)

    def __enter__(self) -> RemoteSafetensorsMoECache:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


__all__ = [
    "DEFAULT_EP_PORT",
    "DEFAULT_EP_RAIL2_PORT",
    "DEFAULT_WEIGHT_PORT",
    "DEFAULT_WEIGHT_RAIL2_PORT",
    "DEFAULT_WS1_PRIMARY_IP",
    "DEFAULT_WS1_SECONDARY_IP",
    "DEFAULT_WS2_PRIMARY_IP",
    "DEFAULT_WS2_SECONDARY_IP",
    "Ep4RemoteDispatchRequest",
    "Ep4Topology",
    "Ep4TransportStats",
    "Ep4WorkerDispatchPacket",
    "RemoteMoECacheStats",
    "RemoteSafetensorsMoECache",
    "RemoteSafetensorsWeightServer",
    "RemoteWeightServerStats",
    "SM120Ep4NodeTransport",
    "enable_sm120_peer_access",
]
