# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NVMe SSD offloading for DeepSeek-V4.1-Flash's 196B Engram conditional memory table (CUDA SM 120).

Provides:
- Deterministic page-aligned on-disk shard format (``EngramShardSpec``, ``EngramSsdTableWriter``,
  ``EngramSsdStore``, ``build_synthetic_engram_ssd_store``).
- Deterministic multi-head N-gram hash indexer (``compute_engram_ngram_slots``).
- Three explicit NVMe I/O backends (``io_uring``, ``pread``, ``mmap``) with fail-closed error
  semantics and zero silent downgrades.
- Strictly bounded DRAM LRU cache (``EngramDramLruCache``).
- Pre-allocated page-locked pinned host staging and asynchronous CUDA SM 120 H2D prefetcher
  (``EngramSsdPrefetcher``, ``EngramPrefetchHandle``, ``EngramOffloadStats``) with zero-float
  INT8 head reduction and zero-host-sync CUDA stream event handoff.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
import ctypes
from dataclasses import dataclass
import hashlib
import json
import mmap
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Literal

import torch

from .eager_guard import allow_compiler_frontend

EngramStorageDtype = Literal["int8", "bf16", "fp16"]
EngramIoBackendKind = Literal["io_uring", "pread", "mmap"]

ENGRAM_SHARD_MAGIC: bytes = b"ENGRSSD1"
ENGRAM_FORMAT_VERSION: int = 1
ENGRAM_MANIFEST_FILENAME: str = "engram_manifest.json"

_STORAGE_DTYPE_TO_CODE: dict[str, int] = {"int8": 1, "bf16": 2, "fp16": 3}
_CODE_TO_STORAGE_DTYPE: dict[int, EngramStorageDtype] = {1: "int8", 2: "bf16", 3: "fp16"}

# Header layout (60 bytes, zero-padded to page_size):
# magic(8s), version(I), layer_idx(i), num_heads(I), vocab_slots_per_head(Q),
# engram_dim(I), dtype_code(I), row_payload_bytes(I), row_stride_bytes(I),
# head_stride_bytes(Q), header_bytes(I), flags(I)
_SHARD_HEADER_STRUCT = struct.Struct("<8sIiIQIIIIQII")

_CSRC_DIR = Path(__file__).resolve().parent / "csrc"
_IO_URING_C_PATH = _CSRC_DIR / "engram_io_uring.c"
_DEFAULT_CACHE_DIR = Path.home() / ".cache" / "mesh" / "engram"
_LIB_LOCK = threading.Lock()
_IO_URING_LIB_CACHE: dict[Path, ctypes.CDLL] = {}

_U64_MASK = (1 << 64) - 1
_I64_SIGN_BIT = 1 << 63


def _to_s64(val: int) -> int:
    v = val & _U64_MASK
    return v - (1 << 64) if v >= _I64_SIGN_BIT else v


def _splitmix64_py(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & _U64_MASK
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _U64_MASK
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _U64_MASK
    return (x ^ (x >> 31)) & _U64_MASK


_SM64_MUL1 = _to_s64(0xBF58476D1CE4E5B9)
_SM64_MUL2 = _to_s64(0x94D049BB133111EB)
_SM64_MASK_R30 = (1 << 34) - 1
_SM64_MASK_R27 = (1 << 37) - 1
_SM64_MASK_R31 = (1 << 33) - 1
_SM64_MASK_POS = (1 << 63) - 1

_POS_MULTS: tuple[int, ...] = (
    _to_s64(0x9E3779B97F4A7C15),
    _to_s64(0xBF58476D1CE4E5B9),
    _to_s64(0x94D049BB133111EB),
    _to_s64(0xD6E8FEB86659FD93),
    _to_s64(0xA0761D6478BD642F),
    _to_s64(0xE7037ED1A0B428DB),
    _to_s64(0x8EBC6AF09C88C6E3),
    _to_s64(0x589965CC75374CC3),
)


def _align_up(value: int, alignment: int) -> int:
    rem = value % alignment
    return value if rem == 0 else value + (alignment - rem)


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _u8_tensor_memoryview(tensor: torch.Tensor) -> memoryview:
    """Zero-copy memoryview over a contiguous CPU uint8 tensor (caller must keep tensor alive)."""
    if tensor.device.type != "cpu" or tensor.dtype != torch.uint8 or not tensor.is_contiguous():
        raise ValueError("Expected contiguous CPU torch.uint8 tensor")
    n = int(tensor.numel())
    if n == 0:
        return memoryview(bytearray())
    arr = (ctypes.c_ubyte * n).from_address(int(tensor.data_ptr()))
    return memoryview(arr).cast("B")


def require_sm120_cuda_device(device: str | torch.device | None = None) -> torch.device:
    """Strictly validate and return a live CUDA SM 120 device; fail closed on non-CUDA / < SM 120."""
    if device is not None:
        dev = torch.device(device)
        if dev.type != "cuda":
            raise NotImplementedError(
                f"TODO: EngramSsdPrefetcher targets CUDA SM 120 only; unsupported device {dev!r}."
            )
    else:
        dev = None

    if not torch.cuda.is_available():
        raise NotImplementedError(
            "TODO: EngramSsdPrefetcher targets CUDA SM 120 only; CUDA is unavailable on this host."
        )

    dev_idx = dev.index if (dev is not None and dev.index is not None) else torch.cuda.current_device()
    major, minor = torch.cuda.get_device_capability(dev_idx)
    if major < 12:
        raise NotImplementedError(
            f"TODO: EngramSsdPrefetcher targets CUDA SM 120 (cc >= 12.0) only; "
            f"found compute capability {major}.{minor} on cuda:{dev_idx}."
        )
    return torch.device("cuda", dev_idx)


def _mix64_tensor(x: torch.Tensor) -> torch.Tensor:
    x = x ^ ((x >> 30) & _SM64_MASK_R30)
    x = x * _SM64_MUL1
    x = x ^ ((x >> 27) & _SM64_MASK_R27)
    x = x * _SM64_MUL2
    x = x ^ ((x >> 31) & _SM64_MASK_R31)
    return x


def compute_engram_ngram_slots(
    token_ids: torch.Tensor,
    layer: int,
    num_heads: int,
    vocab_slots_per_head: int,
    ngram_orders: Sequence[int] = (2, 3),
) -> torch.Tensor:
    """Deterministically hash token N-grams to per-head Engram table slot indices.

    Args:
        token_ids: 1D ``(m_tokens,)`` or 2D ``(batch, seq_len)`` integer tensor.
        layer: Engram layer index.
        num_heads: Number of Engram lookup heads.
        vocab_slots_per_head: Number of table slots per head.
        ngram_orders: N-gram lengths assigned cyclically across heads (default ``(2, 3)``).

    Returns:
        Contiguous CPU ``torch.int64`` tensor of shape ``(m_tokens, num_heads)`` with values in
        ``[0, vocab_slots_per_head)``.
    """
    if not isinstance(token_ids, torch.Tensor):
        raise TypeError(f"token_ids must be a torch.Tensor, got {type(token_ids).__name__}")
    if token_ids.is_floating_point() or token_ids.is_complex() or token_ids.dtype == torch.bool:
        raise TypeError(f"token_ids must have an integer dtype, got {token_ids.dtype}")
    if token_ids.ndim not in (1, 2):
        raise ValueError(f"token_ids must be 1D or 2D, got shape {tuple(token_ids.shape)}")
    if num_heads < 1:
        raise ValueError(f"num_heads must be >= 1, got {num_heads}")
    if vocab_slots_per_head < 1:
        raise ValueError(f"vocab_slots_per_head must be >= 1, got {vocab_slots_per_head}")
    orders = tuple(int(o) for o in ngram_orders)
    if not orders or any(o < 1 for o in orders):
        raise ValueError(f"ngram_orders must be non-empty positive integers, got {ngram_orders!r}")

    with allow_compiler_frontend("engram_ssd_offload"):
        toks_cpu = token_ids.detach().to(device="cpu", dtype=torch.int64).contiguous()
    if toks_cpu.ndim == 1:
        toks_2d = toks_cpu.unsqueeze(0)
    else:
        toks_2d = toks_cpu
    batch, seq_len = int(toks_2d.shape[0]), int(toks_2d.shape[1])
    m_tokens = batch * seq_len
    out = torch.empty((m_tokens, num_heads), dtype=torch.int64, device="cpu")
    if m_tokens == 0:
        return out

    layer_i = int(layer)
    max_order = max(orders)
    shifted: list[torch.Tensor] = [toks_2d]
    for k in range(1, max_order):
        buf = torch.full((batch, seq_len), -(k + 1), dtype=torch.int64, device="cpu")
        if seq_len > k:
            buf[:, k:] = toks_2d[:, : seq_len - k]
        shifted.append(buf)

    for h in range(num_heads):
        order = orders[h % len(orders)]
        raw_seed = _splitmix64_py(
            ((layer_i * 0x9E3779B97F4A7C15) & _U64_MASK)
            ^ ((h * 0xBF58476D1CE4E5B9) & _U64_MASK)
            ^ ((order * 0x94D049BB133111EB) & _U64_MASK)
            ^ 0x243F6A8885A308D3
        )
        state = torch.full((batch, seq_len), _to_s64(raw_seed), dtype=torch.int64, device="cpu")
        for k in range(order):
            mult = _POS_MULTS[k % len(_POS_MULTS)]
            add_c = _to_s64(_splitmix64_py((k + 1) * 0x517CC1B727220A95 ^ raw_seed))
            mixed_tok = shifted[k] * mult + add_c
            state = _mix64_tensor(state ^ mixed_tok)
        out[:, h] = ((state & _SM64_MASK_POS) % vocab_slots_per_head).reshape(-1)
    return out


def reduce_engram_heads_int8(
    rows_i8: torch.Tensor,
    *,
    shift: int | None = None,
) -> torch.Tensor:
    """Pure-integer INT8 multi-head reduction: int32 sum + arithmetic shift/div, zero float ops."""
    if rows_i8.dtype != torch.int8:
        raise TypeError(f"reduce_engram_heads_int8 requires torch.int8 input, got {rows_i8.dtype}")
    if rows_i8.ndim != 3:
        raise ValueError(f"Expected 3D tensor (m_tokens, num_heads, engram_dim), got {tuple(rows_i8.shape)}")
    num_heads = int(rows_i8.shape[1])
    if num_heads < 1:
        raise ValueError("num_heads must be >= 1")

    acc = rows_i8.to(torch.int32).sum(dim=1)
    if shift is not None:
        if shift < 0:
            raise ValueError(f"shift must be >= 0, got {shift}")
        scaled = torch.bitwise_right_shift(acc, int(shift)) if shift > 0 else acc
    elif _is_power_of_two(num_heads):
        auto_shift = num_heads.bit_length() - 1
        scaled = torch.bitwise_right_shift(acc, auto_shift) if auto_shift > 0 else acc
    else:
        scaled = torch.div(acc, num_heads, rounding_mode="trunc")
    return scaled.clamp(-128, 127).to(torch.int8)


@dataclass(frozen=True)
class EngramShardSpec:
    """On-disk layout specification for DeepSeek-V4.1-Flash Engram NVMe shards."""

    engram_layers: tuple[int, ...]
    num_heads: int
    vocab_slots_per_head: int
    engram_dim: int
    storage_dtype: EngramStorageDtype = "int8"
    ngram_orders: tuple[int, ...] = (2, 3)
    page_size: int = 4096
    row_align_bytes: int = 64
    format_version: int = ENGRAM_FORMAT_VERSION

    def __post_init__(self) -> None:
        if not self.engram_layers:
            raise ValueError("engram_layers must be non-empty")
        if len(set(self.engram_layers)) != len(self.engram_layers):
            raise ValueError(f"engram_layers must not contain duplicates: {self.engram_layers!r}")
        if any(int(l) < 0 for l in self.engram_layers):
            raise ValueError(f"engram_layers must be non-negative: {self.engram_layers!r}")
        if self.num_heads < 1:
            raise ValueError(f"num_heads must be >= 1, got {self.num_heads}")
        if self.vocab_slots_per_head < 1:
            raise ValueError(f"vocab_slots_per_head must be >= 1, got {self.vocab_slots_per_head}")
        if self.engram_dim < 1:
            raise ValueError(f"engram_dim must be >= 1, got {self.engram_dim}")
        if self.storage_dtype not in _STORAGE_DTYPE_TO_CODE:
            raise ValueError(
                f"Unsupported storage_dtype={self.storage_dtype!r}; expected one of {tuple(_STORAGE_DTYPE_TO_CODE)}"
            )
        if not self.ngram_orders or any(int(o) < 1 for o in self.ngram_orders):
            raise ValueError(f"ngram_orders must be positive integers, got {self.ngram_orders!r}")
        if not _is_power_of_two(self.page_size) or self.page_size < 512:
            raise ValueError(f"page_size must be a power of 2 >= 512, got {self.page_size}")
        if not _is_power_of_two(self.row_align_bytes) or self.row_align_bytes < 4 or self.row_align_bytes > self.page_size:
            raise ValueError(
                f"row_align_bytes must be a power of 2 in [4, page_size], got {self.row_align_bytes}"
            )
        if self.format_version != ENGRAM_FORMAT_VERSION:
            raise ValueError(
                f"Unsupported Engram format_version={self.format_version}; expected {ENGRAM_FORMAT_VERSION}"
            )

    @property
    def header_bytes(self) -> int:
        return self.page_size

    @property
    def row_payload_bytes(self) -> int:
        if self.storage_dtype == "int8":
            return self.engram_dim + 4
        return self.engram_dim * 2

    @property
    def row_stride_bytes(self) -> int:
        return _align_up(self.row_payload_bytes, self.row_align_bytes)

    @property
    def head_stride_bytes(self) -> int:
        return _align_up(self.vocab_slots_per_head * self.row_stride_bytes, self.page_size)

    @property
    def shard_bytes_per_layer(self) -> int:
        return self.header_bytes + self.num_heads * self.head_stride_bytes

    @property
    def total_ssd_bytes(self) -> int:
        return len(self.engram_layers) * self.shard_bytes_per_layer

    def shard_filename(self, layer: int) -> str:
        if layer not in self.engram_layers:
            raise KeyError(f"Layer {layer} is not in engram_layers={self.engram_layers}")
        return f"engram_l{layer}.bin"

    def slot_byte_offset(self, head: int, slot: int) -> int:
        if not (0 <= head < self.num_heads):
            raise IndexError(f"head {head} out of range [0, {self.num_heads})")
        if not (0 <= slot < self.vocab_slots_per_head):
            raise IndexError(f"slot {slot} out of range [0, {self.vocab_slots_per_head})")
        return self.header_bytes + head * self.head_stride_bytes + slot * self.row_stride_bytes

    @classmethod
    def from_deepseek_config(
        cls,
        config: Any,
        *,
        storage_dtype: EngramStorageDtype = "int8",
        ngram_orders: Sequence[int] = (2, 3),
        page_size: int = 4096,
        row_align_bytes: int = 64,
        engram_layers: Sequence[int] | None = None,
        num_heads: int | None = None,
        vocab_slots_per_head: int | None = None,
        engram_dim: int | None = None,
    ) -> EngramShardSpec:
        return cls(
            engram_layers=tuple(int(l) for l in (engram_layers if engram_layers is not None else config.engram_layers)),
            num_heads=int(num_heads if num_heads is not None else config.engram_num_heads),
            vocab_slots_per_head=int(
                vocab_slots_per_head if vocab_slots_per_head is not None else config.engram_vocab_slots_per_head
            ),
            engram_dim=int(engram_dim if engram_dim is not None else config.engram_dim),
            storage_dtype=storage_dtype,
            ngram_orders=tuple(int(o) for o in ngram_orders),
            page_size=int(page_size),
            row_align_bytes=int(row_align_bytes),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "format_version": self.format_version,
            "engram_layers": list(self.engram_layers),
            "num_heads": self.num_heads,
            "vocab_slots_per_head": self.vocab_slots_per_head,
            "engram_dim": self.engram_dim,
            "storage_dtype": self.storage_dtype,
            "ngram_orders": list(self.ngram_orders),
            "page_size": self.page_size,
            "row_align_bytes": self.row_align_bytes,
            "header_bytes": self.header_bytes,
            "row_payload_bytes": self.row_payload_bytes,
            "row_stride_bytes": self.row_stride_bytes,
            "head_stride_bytes": self.head_stride_bytes,
            "shard_bytes_per_layer": self.shard_bytes_per_layer,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EngramShardSpec:
        required = (
            "engram_layers",
            "num_heads",
            "vocab_slots_per_head",
            "engram_dim",
            "storage_dtype",
            "ngram_orders",
            "page_size",
            "row_align_bytes",
        )
        missing = [k for k in required if k not in data]
        if missing:
            raise ValueError(f"EngramShardSpec manifest missing required fields: {missing}")
        spec = cls(
            engram_layers=tuple(int(l) for l in data["engram_layers"]),
            num_heads=int(data["num_heads"]),
            vocab_slots_per_head=int(data["vocab_slots_per_head"]),
            engram_dim=int(data["engram_dim"]),
            storage_dtype=data["storage_dtype"],
            ngram_orders=tuple(int(o) for o in data["ngram_orders"]),
            page_size=int(data["page_size"]),
            row_align_bytes=int(data["row_align_bytes"]),
            format_version=int(data.get("format_version", ENGRAM_FORMAT_VERSION)),
        )
        for derived in ("header_bytes", "row_payload_bytes", "row_stride_bytes", "head_stride_bytes", "shard_bytes_per_layer"):
            if derived in data and int(data[derived]) != getattr(spec, derived):
                raise ValueError(
                    f"Manifest {derived}={data[derived]} disagrees with computed {getattr(spec, derived)}"
                )
        return spec


def _pack_shard_header(spec: EngramShardSpec, layer: int) -> bytes:
    raw = _SHARD_HEADER_STRUCT.pack(
        ENGRAM_SHARD_MAGIC,
        spec.format_version,
        int(layer),
        spec.num_heads,
        spec.vocab_slots_per_head,
        spec.engram_dim,
        _STORAGE_DTYPE_TO_CODE[spec.storage_dtype],
        spec.row_payload_bytes,
        spec.row_stride_bytes,
        spec.head_stride_bytes,
        spec.header_bytes,
        0,
    )
    return raw + b"\x00" * (spec.header_bytes - len(raw))


def _validate_shard_header(header_raw: bytes, spec: EngramShardSpec, layer: int, path: Path) -> None:
    if len(header_raw) < _SHARD_HEADER_STRUCT.size:
        raise ValueError(f"Truncated Engram shard header in {path}: got {len(header_raw)} bytes")
    (
        magic,
        version,
        hdr_layer,
        num_heads,
        vocab_slots,
        engram_dim,
        dtype_code,
        row_payload,
        row_stride,
        head_stride,
        header_bytes,
        _flags,
    ) = _SHARD_HEADER_STRUCT.unpack_from(header_raw, 0)
    if magic != ENGRAM_SHARD_MAGIC:
        raise ValueError(f"Invalid Engram shard magic in {path}: got {magic!r}, expected {ENGRAM_SHARD_MAGIC!r}")
    if version != spec.format_version:
        raise ValueError(f"Unsupported Engram shard version in {path}: got {version}, expected {spec.format_version}")
    expected_code = _STORAGE_DTYPE_TO_CODE[spec.storage_dtype]
    checks = (
        ("layer_idx", hdr_layer, layer),
        ("num_heads", num_heads, spec.num_heads),
        ("vocab_slots_per_head", vocab_slots, spec.vocab_slots_per_head),
        ("engram_dim", engram_dim, spec.engram_dim),
        ("storage_dtype_code", dtype_code, expected_code),
        ("row_payload_bytes", row_payload, spec.row_payload_bytes),
        ("row_stride_bytes", row_stride, spec.row_stride_bytes),
        ("head_stride_bytes", head_stride, spec.head_stride_bytes),
        ("header_bytes", header_bytes, spec.header_bytes),
    )
    for field_name, actual, expected in checks:
        if actual != expected:
            raise ValueError(
                f"Engram shard header mismatch in {path} for {field_name}: got {actual}, expected {expected}"
            )


def _encode_head_rows(
    spec: EngramShardSpec,
    head_data: torch.Tensor,
    head_scales: torch.Tensor | None,
) -> torch.Tensor:
    """Pack one head tensor (vocab_slots_per_head, engram_dim) into stride-aligned uint8 bytes."""
    expected_shape = (spec.vocab_slots_per_head, spec.engram_dim)
    if tuple(head_data.shape) != expected_shape:
        raise ValueError(f"Expected head tensor shape {expected_shape}, got {tuple(head_data.shape)}")
    with allow_compiler_frontend("engram_ssd_offload"):
        head_cpu = head_data.detach().to(device="cpu").contiguous()
        head_scales_cpu = (
            head_scales.detach().to(device="cpu", dtype=torch.float32).contiguous()
            if head_scales is not None
            else None
        )
    packed = torch.zeros((spec.vocab_slots_per_head, spec.row_stride_bytes), dtype=torch.uint8, device="cpu")

    if spec.storage_dtype == "int8":
        if head_cpu.dtype == torch.int8:
            if head_scales_cpu is None:
                raise ValueError(
                    "Explicit per-row scales tensor is required when writing raw torch.int8 Engram rows"
                )
            q_i8 = head_cpu
            sc = head_scales_cpu
        elif head_cpu.dtype in (torch.float32, torch.bfloat16, torch.float16):
            if head_scales_cpu is not None:
                sc = head_scales_cpu
            else:
                f32 = head_cpu.to(torch.float32)
                max_abs = f32.abs().amax(dim=-1).clamp_min(1e-8)
                sc = max_abs / 127.0
            q_i8 = torch.round(head_cpu.to(torch.float32) / sc.unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
        else:
            raise TypeError(f"Unsupported head_data dtype {head_cpu.dtype} for storage_dtype='int8'")

        if tuple(sc.shape) != (spec.vocab_slots_per_head,):
            raise ValueError(f"Expected head_scales shape {(spec.vocab_slots_per_head,)}, got {tuple(sc.shape)}")
        if not bool(torch.isfinite(sc).all()):
            raise ValueError("head_scales contains non-finite values")
        packed[:, : spec.engram_dim].copy_(q_i8.view(torch.uint8))
        packed[:, spec.engram_dim : spec.engram_dim + 4].copy_(sc.view(torch.uint8).view(spec.vocab_slots_per_head, 4))
    elif spec.storage_dtype == "bf16":
        if head_cpu.dtype != torch.bfloat16:
            raise TypeError(f"storage_dtype='bf16' requires torch.bfloat16 tensor, got {head_cpu.dtype}")
        packed[:, : spec.engram_dim * 2].copy_(head_cpu.view(torch.uint8).view(spec.vocab_slots_per_head, spec.engram_dim * 2))
    elif spec.storage_dtype == "fp16":
        if head_cpu.dtype != torch.float16:
            raise TypeError(f"storage_dtype='fp16' requires torch.float16 tensor, got {head_cpu.dtype}")
        packed[:, : spec.engram_dim * 2].copy_(head_cpu.view(torch.uint8).view(spec.vocab_slots_per_head, spec.engram_dim * 2))
    else:
        raise ValueError(f"Unsupported storage_dtype={spec.storage_dtype!r}")

    return packed


class EngramSsdTableWriter:
    """Writer for page-aligned Engram SSD shards (``engram_l{l}.bin`` + ``engram_manifest.json``)."""

    def __init__(
        self,
        root_dir: str | Path,
        spec: EngramShardSpec,
        *,
        overwrite: bool = False,
    ) -> None:
        self.root_dir = Path(root_dir).resolve()
        self.spec = spec
        self.overwrite = bool(overwrite)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self._written_heads: dict[int, set[int]] = {l: set() for l in spec.engram_layers}
        self._initialized_layers: set[int] = set()

    def _shard_path(self, layer: int) -> Path:
        return self.root_dir / self.spec.shard_filename(layer)

    def _ensure_layer_file_initialized(self, layer: int) -> Path:
        path = self._shard_path(layer)
        if layer in self._initialized_layers:
            return path
        if path.exists() and not self.overwrite:
            raise FileExistsError(f"Engram shard already exists (overwrite=False): {path}")
        header = _pack_shard_header(self.spec, layer)
        with path.open("wb") as fh:
            fh.write(header)
            fh.truncate(self.spec.shard_bytes_per_layer)
        self._initialized_layers.add(layer)
        return path

    def write_head(
        self,
        layer: int,
        head: int,
        data: torch.Tensor,
        *,
        scales: torch.Tensor | None = None,
    ) -> None:
        """Write one head slice ``(vocab_slots_per_head, engram_dim)`` at its page-aligned offset."""
        if layer not in self._written_heads:
            raise KeyError(f"Layer {layer} is not in spec.engram_layers={self.spec.engram_layers}")
        if not (0 <= head < self.spec.num_heads):
            raise IndexError(f"head {head} out of range [0, {self.spec.num_heads})")
        path = self._ensure_layer_file_initialized(layer)
        packed = _encode_head_rows(self.spec, data, scales)
        head_offset = self.spec.header_bytes + head * self.spec.head_stride_bytes
        pad_bytes = self.spec.head_stride_bytes - int(packed.numel())
        mv = _u8_tensor_memoryview(packed)
        with path.open("r+b") as fh:
            fh.seek(head_offset)
            fh.write(mv)
            if pad_bytes > 0:
                fh.write(b"\x00" * pad_bytes)
        self._written_heads[layer].add(head)

    def write_layer(
        self,
        layer: int,
        data: torch.Tensor,
        *,
        scales: torch.Tensor | None = None,
    ) -> None:
        """Write a complete layer table ``(num_heads, vocab_slots_per_head, engram_dim)``."""
        if layer not in self._written_heads:
            raise KeyError(f"Layer {layer} is not in spec.engram_layers={self.spec.engram_layers}")
        expected_shape = (self.spec.num_heads, self.spec.vocab_slots_per_head, self.spec.engram_dim)
        if tuple(data.shape) != expected_shape:
            raise ValueError(f"Expected layer tensor shape {expected_shape}, got {tuple(data.shape)}")
        if scales is not None and tuple(scales.shape) != (self.spec.num_heads, self.spec.vocab_slots_per_head):
            raise ValueError(
                f"Expected scales shape {(self.spec.num_heads, self.spec.vocab_slots_per_head)}, "
                f"got {tuple(scales.shape)}"
            )
        path = self._shard_path(layer)
        if path.exists() and not self.overwrite:
            raise FileExistsError(f"Engram shard already exists (overwrite=False): {path}")

        fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".part", dir=str(self.root_dir))
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(_pack_shard_header(self.spec, layer))
                for h in range(self.spec.num_heads):
                    h_scales = scales[h] if scales is not None else None
                    packed = _encode_head_rows(self.spec, data[h], h_scales)
                    mv = _u8_tensor_memoryview(packed)
                    fh.write(mv)
                    pad_bytes = self.spec.head_stride_bytes - int(packed.numel())
                    if pad_bytes > 0:
                        fh.write(b"\x00" * pad_bytes)
                fh.flush()
            os.replace(tmp_path, path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

        self._initialized_layers.add(layer)
        self._written_heads[layer] = set(range(self.spec.num_heads))

    def finalize(self) -> Path:
        """Verify all layer shards are complete and atomically write ``engram_manifest.json``."""
        shards_meta: dict[str, dict[str, Any]] = {}
        for layer in self.spec.engram_layers:
            missing_heads = [h for h in range(self.spec.num_heads) if h not in self._written_heads[layer]]
            if missing_heads:
                raise ValueError(f"Layer {layer} is incomplete; unwritten heads: {missing_heads}")
            path = self._shard_path(layer)
            if not path.is_file():
                raise FileNotFoundError(f"Missing finalized Engram shard: {path}")
            actual_size = path.stat().st_size
            if actual_size != self.spec.shard_bytes_per_layer:
                raise ValueError(
                    f"Shard {path} size {actual_size} != expected {self.spec.shard_bytes_per_layer}"
                )
            shards_meta[str(layer)] = {
                "filename": path.name,
                "bytes": actual_size,
            }

        manifest = {
            "format_version": ENGRAM_FORMAT_VERSION,
            "spec": self.spec.to_dict(),
            "shards": shards_meta,
        }
        manifest_path = self.root_dir / ENGRAM_MANIFEST_FILENAME
        fd, tmp_name = tempfile.mkstemp(prefix=".engram_manifest.", suffix=".tmp", dir=str(self.root_dir))
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(manifest, fh, indent=2, sort_keys=True)
                fh.write("\n")
                fh.flush()
            os.replace(tmp_path, manifest_path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
        return manifest_path


class EngramSsdStore:
    """Strict read-only handle to validated on-disk Engram NVMe shards.

    Never synthesizes missing or truncated shard files; all validation failures raise
    ``FileNotFoundError`` or ``ValueError`` immediately.
    """

    def __init__(
        self,
        root_dir: Path,
        spec: EngramShardSpec,
        shard_paths: dict[int, Path],
        fds: dict[int, int],
    ) -> None:
        self.root_dir = root_dir
        self.spec = spec
        self.shard_paths = shard_paths
        self._fds = fds
        self._closed = False

    @classmethod
    def open(cls, root_dir: str | Path) -> EngramSsdStore:
        root = Path(root_dir).resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"Engram SSD store directory does not exist: {root}")
        manifest_path = root / ENGRAM_MANIFEST_FILENAME
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Missing Engram manifest: {manifest_path}")
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Failed to parse Engram manifest {manifest_path}: {exc}") from exc

        if not isinstance(manifest, dict):
            raise ValueError(f"Engram manifest must be a JSON object: {manifest_path}")
        fmt_ver = manifest.get("format_version")
        if fmt_ver != ENGRAM_FORMAT_VERSION:
            raise ValueError(
                f"Unsupported Engram manifest format_version={fmt_ver!r}; expected {ENGRAM_FORMAT_VERSION}"
            )
        spec_raw = manifest.get("spec")
        if not isinstance(spec_raw, dict):
            raise ValueError(f"Engram manifest missing 'spec' object: {manifest_path}")
        spec = EngramShardSpec.from_dict(spec_raw)

        shards_raw = manifest.get("shards")
        if not isinstance(shards_raw, dict):
            raise ValueError(f"Engram manifest missing 'shards' mapping: {manifest_path}")

        shard_paths: dict[int, Path] = {}
        fds: dict[int, int] = {}
        try:
            for layer in spec.engram_layers:
                shard_entry = shards_raw.get(str(layer))
                filename = (
                    str(shard_entry["filename"])
                    if isinstance(shard_entry, dict) and "filename" in shard_entry
                    else spec.shard_filename(layer)
                )
                shard_path = root / filename
                if not shard_path.is_file():
                    raise FileNotFoundError(f"Missing Engram shard file for layer {layer}: {shard_path}")
                st = shard_path.stat()
                if st.st_size != spec.shard_bytes_per_layer:
                    raise ValueError(
                        f"Truncated or size-mismatched Engram shard {shard_path}: "
                        f"actual {st.st_size} bytes != expected {spec.shard_bytes_per_layer} bytes"
                    )
                fd = os.open(str(shard_path), os.O_RDONLY)
                fds[layer] = fd
                shard_paths[layer] = shard_path
                hdr = os.pread(fd, _SHARD_HEADER_STRUCT.size, 0)
                _validate_shard_header(hdr, spec, layer, shard_path)
        except Exception:
            for open_fd in fds.values():
                try:
                    os.close(open_fd)
                except OSError:
                    pass
            raise

        return cls(root_dir=root, spec=spec, shard_paths=shard_paths, fds=fds)

    @property
    def total_ssd_bytes(self) -> int:
        return self.spec.total_ssd_bytes

    @property
    def is_closed(self) -> bool:
        return self._closed

    def fd_for_layer(self, layer: int) -> int:
        if self._closed:
            raise RuntimeError("EngramSsdStore is closed")
        if layer not in self._fds:
            raise KeyError(f"Layer {layer} not present in EngramSsdStore (layers={self.spec.engram_layers})")
        return self._fds[layer]

    def slot_offset(self, layer: int, head: int, slot: int) -> int:
        if layer not in self._fds:
            raise KeyError(f"Layer {layer} not present in EngramSsdStore (layers={self.spec.engram_layers})")
        return self.spec.slot_byte_offset(head, slot)

    def read_row_bytes(self, layer: int, head: int, slot: int) -> bytes:
        fd = self.fd_for_layer(layer)
        off = self.spec.slot_byte_offset(head, slot)
        nbytes = self.spec.row_payload_bytes
        raw = os.pread(fd, nbytes, off)
        if len(raw) != nbytes:
            raise ValueError(
                f"Short read from {self.shard_paths[layer]} at offset {off}: got {len(raw)} of {nbytes} bytes"
            )
        return raw

    def reference_lookup(
        self,
        token_ids: torch.Tensor,
        *,
        output_dtype: torch.dtype,
        int8_reduce_shift: int | None = None,
    ) -> dict[str, torch.Tensor]:
        """Direct uncached ``os.pread`` reference lookup on CPU for exact parity checks."""
        _validate_output_dtype(self.spec.storage_dtype, output_dtype)
        spec = self.spec
        out: dict[str, torch.Tensor] = {}
        for layer in spec.engram_layers:
            slots = compute_engram_ngram_slots(
                token_ids,
                layer,
                spec.num_heads,
                spec.vocab_slots_per_head,
                spec.ngram_orders,
            )
            m_tokens = int(slots.shape[0])
            rows_u8 = torch.empty((m_tokens * spec.num_heads, spec.row_payload_bytes), dtype=torch.uint8)
            mv = _u8_tensor_memoryview(rows_u8)
            slot_lists = slots.tolist()
            row_n = spec.row_payload_bytes
            pos = 0
            for t_slots in slot_lists:
                for h, slot in enumerate(t_slots):
                    raw = self.read_row_bytes(layer, h, slot)
                    start = pos * row_n
                    mv[start : start + row_n] = raw
                    pos += 1
            out[f"engram_l{layer}_lookup"] = _reduce_rows_u8(
                rows_u8,
                spec=spec,
                m_tokens=m_tokens,
                output_dtype=output_dtype,
                int8_reduce_shift=int8_reduce_shift,
            )
        return out

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for fd in self._fds.values():
            try:
                os.close(fd)
            except OSError:
                pass
        self._fds.clear()

    def __enter__(self) -> EngramSsdStore:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def build_synthetic_engram_ssd_store(
    root_dir: str | Path,
    config: Any,
    *,
    storage_dtype: EngramStorageDtype = "int8",
    ngram_orders: Sequence[int] = (2, 3),
    page_size: int = 4096,
    row_align_bytes: int = 64,
    seed: int = 42,
    vocab_slots_per_head: int | None = None,
    engram_dim: int | None = None,
    num_heads: int | None = None,
    engram_layers: Sequence[int] | None = None,
    overwrite: bool = True,
) -> EngramSsdStore:
    """Explicitly materialize a deterministic synthetic Engram SSD store for benchmarking/verification."""
    spec = EngramShardSpec.from_deepseek_config(
        config,
        storage_dtype=storage_dtype,
        ngram_orders=ngram_orders,
        page_size=page_size,
        row_align_bytes=row_align_bytes,
        engram_layers=engram_layers,
        num_heads=num_heads,
        vocab_slots_per_head=vocab_slots_per_head,
        engram_dim=engram_dim,
    )
    writer = EngramSsdTableWriter(root_dir, spec, overwrite=overwrite)
    for layer in spec.engram_layers:
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + int(layer) * 1009)
        if spec.storage_dtype == "int8":
            data = torch.randint(
                -127,
                128,
                (spec.num_heads, spec.vocab_slots_per_head, spec.engram_dim),
                generator=gen,
                dtype=torch.int8,
            )
            scales = (
                torch.rand((spec.num_heads, spec.vocab_slots_per_head), generator=gen, dtype=torch.float32) * 0.24
                + 0.01
            )
            writer.write_layer(layer, data, scales=scales)
        elif spec.storage_dtype == "bf16":
            data = (
                torch.randn(
                    (spec.num_heads, spec.vocab_slots_per_head, spec.engram_dim),
                    generator=gen,
                    dtype=torch.float32,
                )
                * 0.25
            ).to(torch.bfloat16)
            writer.write_layer(layer, data)
        elif spec.storage_dtype == "fp16":
            data = (
                torch.randn(
                    (spec.num_heads, spec.vocab_slots_per_head, spec.engram_dim),
                    generator=gen,
                    dtype=torch.float32,
                )
                * 0.25
            ).to(torch.float16)
            writer.write_layer(layer, data)
        else:
            raise ValueError(f"Unsupported storage_dtype={spec.storage_dtype!r}")
    writer.finalize()
    return EngramSsdStore.open(root_dir)


# ---------------------------------------------------------------------------
# Explicit NVMe I/O Backends ("io_uring", "pread", "mmap") — zero silent fallback
# ---------------------------------------------------------------------------


class _EngramIoReadReq(ctypes.Structure):
    _fields_ = [
        ("fd", ctypes.c_int32),
        ("nbytes", ctypes.c_uint32),
        ("offset", ctypes.c_uint64),
        ("dst_ptr", ctypes.c_uint64),
    ]


assert ctypes.sizeof(_EngramIoReadReq) == 24, f"_EngramIoReadReq ABI mismatch: {ctypes.sizeof(_EngramIoReadReq)}"


def _resolve_c_compiler(compiler_bin: str | None = None) -> str:
    if compiler_bin is not None:
        found = shutil.which(compiler_bin) if not Path(compiler_bin).is_file() else compiler_bin
        if not found:
            raise RuntimeError(
                f"Requested C compiler {compiler_bin!r} not found; cannot compile {_IO_URING_C_PATH.name} "
                f"(refusing to silently fall back from io_uring)."
            )
        return found
    env_cc = os.environ.get("ENGRAM_CC")
    if env_cc:
        found = shutil.which(env_cc) if not Path(env_cc).is_file() else env_cc
        if not found:
            raise RuntimeError(
                f"ENGRAM_CC={env_cc!r} not found; cannot compile {_IO_URING_C_PATH.name} "
                f"(refusing to silently fall back from io_uring)."
            )
        return found
    for cand in ("cc", "gcc", "clang"):
        found = shutil.which(cand)
        if found:
            return found
    raise RuntimeError(
        f"No C compiler (cc/gcc/clang) found in PATH; cannot compile {_IO_URING_C_PATH.name} "
        f"(refusing to silently fall back from io_uring)."
    )


def load_engram_io_uring_lib(
    *,
    compiler_bin: str | None = None,
    cache_dir: str | Path | None = None,
    force_rebuild: bool = False,
) -> ctypes.CDLL:
    """Compile on demand and load ``engram_io_uring.c`` via ``cc -O3 -shared -fPIC``."""
    if not sys.platform.startswith("linux"):
        raise RuntimeError(
            f"io_uring backend requires Linux (found platform {sys.platform!r}); "
            f"refusing to silently fall back."
        )
    if not _IO_URING_C_PATH.is_file():
        raise FileNotFoundError(f"Missing io_uring C source: {_IO_URING_C_PATH}")

    src_bytes = _IO_URING_C_PATH.read_bytes()
    cc_bin = _resolve_c_compiler(compiler_bin)
    digest = hashlib.sha256(src_bytes + b"\x00" + cc_bin.encode("utf-8")).hexdigest()[:16]
    out_dir = Path(cache_dir).resolve() if cache_dir is not None else _DEFAULT_CACHE_DIR
    so_path = out_dir / f"libengram_io_uring_{digest}.so"

    with _LIB_LOCK:
        if not force_rebuild and so_path in _IO_URING_LIB_CACHE:
            return _IO_URING_LIB_CACHE[so_path]
        if force_rebuild or not so_path.is_file():
            out_dir.mkdir(parents=True, exist_ok=True)
            tmp_so = out_dir / f".libengram_io_uring_{digest}.{os.getpid()}.tmp.so"
            cmd = [cc_bin, "-O3", "-shared", "-fPIC", str(_IO_URING_C_PATH), "-o", str(tmp_so)]
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if res.returncode != 0:
                tmp_so.unlink(missing_ok=True)
                raise RuntimeError(
                    f"Failed to compile {_IO_URING_C_PATH.name} with {cc_bin} (rc={res.returncode}):\n"
                    f"{res.stdout}\n{res.stderr}"
                )
            os.replace(tmp_so, so_path)

        lib = ctypes.CDLL(str(so_path))
        lib.engram_io_uring_create.argtypes = [
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.engram_io_uring_create.restype = ctypes.c_int

        lib.engram_io_uring_destroy.argtypes = [ctypes.c_void_p]
        lib.engram_io_uring_destroy.restype = None

        lib.engram_io_uring_probe_info.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.engram_io_uring_probe_info.restype = ctypes.c_int

        lib.engram_io_uring_read_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_EngramIoReadReq),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_int32),
        ]
        lib.engram_io_uring_read_batch.restype = ctypes.c_int

        _IO_URING_LIB_CACHE[so_path] = lib
        return lib


class _IoUringBackend:
    """Raw Linux io_uring batch reader (zero liburing dependency, fail-closed)."""

    def __init__(
        self,
        *,
        queue_depth: int = 256,
        compiler_bin: str | None = None,
        cache_dir: str | Path | None = None,
    ) -> None:
        if queue_depth < 1 or queue_depth > 32768:
            raise ValueError(f"io_uring queue_depth must be in [1, 32768], got {queue_depth}")
        self._lib = load_engram_io_uring_lib(compiler_bin=compiler_bin, cache_dir=cache_dir)
        self._handle = ctypes.c_void_p()
        err = ctypes.c_int(0)
        rc = self._lib.engram_io_uring_create(
            ctypes.c_uint32(queue_depth),
            ctypes.byref(self._handle),
            ctypes.byref(err),
        )
        if rc != 0 or not self._handle.value:
            eno = int(err.value) if err.value else abs(int(rc))
            raise RuntimeError(
                f"io_uring_setup failed (rc={rc}, errno={eno}: {os.strerror(eno)}); "
                f"refusing to silently fall back to pread/mmap."
            )
        sq = ctypes.c_uint32(0)
        cq = ctypes.c_uint32(0)
        self._lib.engram_io_uring_probe_info(self._handle, ctypes.byref(sq), ctypes.byref(cq))
        self.sq_entries = int(sq.value)
        self.cq_entries = int(cq.value)
        self._lock = threading.Lock()
        self._req_buf_cap = 0
        self._req_buf: Any = None
        self._closed = False

    def read_batch(
        self,
        requests: Sequence[tuple[int, int, int, int, int]],
        dst_u8: torch.Tensor,
    ) -> None:
        """Execute batch reads ``(layer, fd, file_offset, nbytes, dst_byte_offset)`` via io_uring."""
        n = len(requests)
        if n == 0:
            return
        if self._closed or not self._handle.value:
            raise RuntimeError("io_uring backend is closed")

        dst_base = int(dst_u8.data_ptr())
        with self._lock:
            if n > self._req_buf_cap:
                new_cap = max(n, self._req_buf_cap * 2, 64)
                self._req_buf = (_EngramIoReadReq * new_cap)()
                self._req_buf_cap = new_cap
            req_arr = self._req_buf
            for i, (_layer, fd, off, nbytes, dst_off) in enumerate(requests):
                r = req_arr[i]
                r.fd = fd
                r.nbytes = nbytes
                r.offset = off
                r.dst_ptr = dst_base + dst_off

            err = ctypes.c_int(0)
            failed_idx = ctypes.c_uint32(0)
            cqe_res = ctypes.c_int32(0)
            rc = self._lib.engram_io_uring_read_batch(
                self._handle,
                req_arr,
                ctypes.c_uint32(n),
                ctypes.byref(err),
                ctypes.byref(failed_idx),
                ctypes.byref(cqe_res),
            )
            if rc != 0:
                eno = int(err.value) if err.value else abs(int(rc))
                raise RuntimeError(
                    f"io_uring read_batch failed at request {failed_idx.value}/{n} "
                    f"(rc={rc}, errno={eno}: {os.strerror(eno)}, cqe_res={cqe_res.value})"
                )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._handle.value:
            self._lib.engram_io_uring_destroy(self._handle)
            self._handle = ctypes.c_void_p()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class _PreadBackend:
    """Multi-threaded ``os.pread`` batch reader backed by a persistent ThreadPoolExecutor."""

    def __init__(self, *, num_threads: int = 4) -> None:
        if num_threads < 1:
            raise ValueError(f"io_threads must be >= 1, got {num_threads}")
        self._num_threads = int(num_threads)
        self._pool = ThreadPoolExecutor(max_workers=self._num_threads, thread_name_prefix="engram-pread")
        self._closed = False

    def read_batch(
        self,
        requests: Sequence[tuple[int, int, int, int, int]],
        dst_u8: torch.Tensor,
    ) -> None:
        n = len(requests)
        if n == 0:
            return
        if self._closed:
            raise RuntimeError("pread backend is closed")

        mv = _u8_tensor_memoryview(dst_u8)

        def _worker(lo: int, hi: int) -> None:
            for idx in range(lo, hi):
                _layer, fd, off, nbytes, dst_off = requests[idx]
                raw = os.pread(fd, nbytes, off)
                if len(raw) != nbytes:
                    raise OSError(
                        f"Short pread on fd={fd} at offset={off}: got {len(raw)} of {nbytes} bytes"
                    )
                mv[dst_off : dst_off + nbytes] = raw

        workers = min(self._num_threads, n)
        if workers == 1:
            _worker(0, n)
            return

        chunk = (n + workers - 1) // workers
        futs = []
        for start in range(0, n, chunk):
            end = min(n, start + chunk)
            futs.append(self._pool.submit(_worker, start, end))
        for fut in futs:
            fut.result()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._pool.shutdown(wait=True)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class _MmapBackend:
    """Read-only ``mmap`` batch reader with ``MADV_RANDOM`` and ``MADV_WILLNEED`` batch prefetch."""

    def __init__(self, store: EngramSsdStore) -> None:
        self._page_size = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096
        self._mmaps: dict[int, mmap.mmap] = {}
        self._closed = False
        try:
            for layer in store.spec.engram_layers:
                fd = store.fd_for_layer(layer)
                mm = mmap.mmap(fd, store.spec.shard_bytes_per_layer, prot=mmap.PROT_READ, flags=mmap.MAP_SHARED)
                if hasattr(mm, "madvise") and hasattr(mmap, "MADV_RANDOM"):
                    mm.madvise(mmap.MADV_RANDOM)
                self._mmaps[layer] = mm
        except Exception:
            self.close()
            raise

    def read_batch(
        self,
        requests: Sequence[tuple[int, int, int, int, int]],
        dst_u8: torch.Tensor,
    ) -> None:
        n = len(requests)
        if n == 0:
            return
        if self._closed:
            raise RuntimeError("mmap backend is closed")

        mv = _u8_tensor_memoryview(dst_u8)
        ps = self._page_size
        has_willneed = hasattr(mmap, "MADV_WILLNEED")

        # Pass 1: issue batch MADV_WILLNEED prefetch hints across all requests.
        if has_willneed:
            for layer, _fd, off, nbytes, _dst_off in requests:
                mm = self._mmaps[layer]
                if off + nbytes > len(mm):
                    raise ValueError(
                        f"mmap read out of bounds for layer {layer}: offset={off}, nbytes={nbytes}, size={len(mm)}"
                    )
                aligned_off = (off // ps) * ps
                aligned_len = (off + nbytes) - aligned_off
                mm.madvise(mmap.MADV_WILLNEED, aligned_off, aligned_len)

        # Pass 2: materialize rows into destination buffer.
        for layer, _fd, off, nbytes, dst_off in requests:
            mm = self._mmaps[layer]
            if off + nbytes > len(mm):
                raise ValueError(
                    f"mmap read out of bounds for layer {layer}: offset={off}, nbytes={nbytes}, size={len(mm)}"
                )
            mv[dst_off : dst_off + nbytes] = mm[off : off + nbytes]

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for mm in self._mmaps.values():
            try:
                mm.close()
            except Exception:
                pass
        self._mmaps.clear()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Bounded DRAM LRU Cache
# ---------------------------------------------------------------------------


class EngramDramLruCache:
    """Strictly bounded DRAM LRU cache for ``(layer, head, slot)`` Engram rows.

    ``dram_cache_bytes == 0`` selects explicit uncached SSD reads (zero resident DRAM bytes).
    ``dram_cache_bytes > 0`` pre-allocates a contiguous CPU uint8 slab whose byte size never
    exceeds ``dram_cache_bytes``.
    """

    def __init__(self, dram_cache_bytes: int, entry_bytes: int) -> None:
        if dram_cache_bytes < 0:
            raise ValueError(f"dram_cache_bytes must be >= 0, got {dram_cache_bytes}")
        if entry_bytes < 1:
            raise ValueError(f"entry_bytes must be >= 1, got {entry_bytes}")
        self.dram_cache_bytes = int(dram_cache_bytes)
        self.entry_bytes = int(entry_bytes)
        self.max_entries = self.dram_cache_bytes // self.entry_bytes
        self._slab: torch.Tensor | None = (
            torch.empty((self.max_entries, self.entry_bytes), dtype=torch.uint8, device="cpu")
            if self.max_entries > 0
            else None
        )
        self._index: OrderedDict[tuple[int, int, int], int] = OrderedDict()
        self._free_slots: list[int] = list(range(self.max_entries - 1, -1, -1))

        self.hits: int = 0
        self.misses: int = 0
        self.evictions: int = 0
        self.ssd_read_bytes: int = 0

    @property
    def resident_bytes(self) -> int:
        return len(self._index) * self.entry_bytes

    @property
    def num_resident(self) -> int:
        return len(self._index)

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return (self.hits / total) if total > 0 else 0.0

    def __len__(self) -> int:
        return len(self._index)

    def __contains__(self, key: tuple[int, int, int]) -> bool:
        return key in self._index

    def lookup_slot(self, key: tuple[int, int, int]) -> int | None:
        """Return slab slot index on hit (updating LRU recency), or ``None`` on miss."""
        idx = self._index.get(key)
        if idx is not None:
            self._index.move_to_end(key)
            return idx
        return None

    def get(self, key: tuple[int, int, int]) -> torch.Tensor | None:
        """Public single-entry lookup updating ``hits`` / ``misses`` counters."""
        if self._slab is None:
            self.misses += 1
            return None
        idx = self.lookup_slot(key)
        if idx is None:
            self.misses += 1
            return None
        self.hits += 1
        return self._slab[idx]

    def put(self, key: tuple[int, int, int], row_u8: torch.Tensor) -> int | None:
        """Insert or update an entry, evicting the LRU entry if full."""
        if self._slab is None:
            return None
        if row_u8.dtype != torch.uint8 or int(row_u8.numel()) != self.entry_bytes:
            raise ValueError(
                f"Expected uint8 row of {self.entry_bytes} bytes, got {row_u8.dtype} with {row_u8.numel()} elements"
            )
        existing = self._index.get(key)
        if existing is not None:
            self._slab[existing].copy_(row_u8.reshape(self.entry_bytes))
            self._index.move_to_end(key)
            return existing

        if self._free_slots:
            slot_idx = self._free_slots.pop()
        else:
            _evicted_key, slot_idx = self._index.popitem(last=False)
            self.evictions += 1

        self._slab[slot_idx].copy_(row_u8.reshape(self.entry_bytes))
        self._index[key] = slot_idx
        return slot_idx

    def put_batch(self, keys: Sequence[tuple[int, int, int]], rows_u8: torch.Tensor) -> None:
        """Insert a contiguous batch of missed rows into the LRU cache."""
        if self._slab is None or not keys:
            return
        slab = self._slab
        index = self._index
        free_slots = self._free_slots
        for i, key in enumerate(keys):
            existing = index.get(key)
            if existing is not None:
                slab[existing].copy_(rows_u8[i])
                index.move_to_end(key)
                continue
            if free_slots:
                slot_idx = free_slots.pop()
            else:
                _evicted_key, slot_idx = index.popitem(last=False)
                self.evictions += 1
            slab[slot_idx].copy_(rows_u8[i])
            index[key] = slot_idx

    def clear(self) -> None:
        self._index.clear()
        self._free_slots = list(range(self.max_entries - 1, -1, -1))

    def reset_stats(self) -> None:
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.ssd_read_bytes = 0


# ---------------------------------------------------------------------------
# Reduction Helpers & Telemetry
# ---------------------------------------------------------------------------


def _default_output_dtype_for_storage(storage_dtype: EngramStorageDtype) -> torch.dtype:
    if storage_dtype == "int8":
        return torch.int8
    if storage_dtype == "bf16":
        return torch.bfloat16
    if storage_dtype == "fp16":
        return torch.float16
    raise ValueError(f"Unsupported storage_dtype={storage_dtype!r}")


def _validate_output_dtype(storage_dtype: EngramStorageDtype, output_dtype: torch.dtype) -> None:
    if storage_dtype == "int8":
        if output_dtype not in (torch.int8, torch.bfloat16, torch.float16, torch.float32):
            raise ValueError(
                f"Unsupported output_dtype={output_dtype} for storage_dtype='int8'; "
                f"expected torch.int8, torch.bfloat16, torch.float16, or torch.float32"
            )
    elif storage_dtype in ("bf16", "fp16"):
        if output_dtype == torch.int8:
            raise ValueError(
                f"output_dtype=torch.int8 requires storage_dtype='int8' for zero-float integer accumulation "
                f"(store has storage_dtype={storage_dtype!r})"
            )
        if output_dtype not in (torch.bfloat16, torch.float16, torch.float32):
            raise ValueError(
                f"Unsupported output_dtype={output_dtype} for storage_dtype={storage_dtype!r}; "
                f"expected torch.bfloat16, torch.float16, or torch.float32"
            )
    else:
        raise ValueError(f"Unsupported storage_dtype={storage_dtype!r}")


def _reduce_rows_u8(
    rows_u8: torch.Tensor,
    *,
    spec: EngramShardSpec,
    m_tokens: int,
    output_dtype: torch.dtype,
    int8_reduce_shift: int | None = None,
) -> torch.Tensor:
    """Reduce gathered raw row bytes ``(m_tokens * H, row_payload_bytes)`` -> ``(m_tokens, engram_dim)``."""
    h = spec.num_heads
    d = spec.engram_dim
    if spec.storage_dtype == "int8":
        rows_i8 = rows_u8[:, :d].contiguous().view(torch.int8).view(m_tokens, h, d)
        if output_dtype == torch.int8:
            # Pure integer int32 sum + shift/div — zero floating-point ops.
            return reduce_engram_heads_int8(rows_i8, shift=int8_reduce_shift)
        scales_f32 = rows_u8[:, d : d + 4].contiguous().view(torch.float32).view(m_tokens, h, 1)
        reduced_f32 = (rows_i8.to(torch.float32) * scales_f32).sum(dim=1) * (1.0 / float(h))
        return reduced_f32.to(output_dtype)

    raw_dtype = torch.bfloat16 if spec.storage_dtype == "bf16" else torch.float16
    rows_fp = rows_u8[:, : d * 2].contiguous().view(raw_dtype).view(m_tokens, h, d)
    reduced_f32 = rows_fp.to(torch.float32).sum(dim=1) * (1.0 / float(h))
    return reduced_f32.to(output_dtype)


@dataclass(frozen=True)
class EngramOffloadStats:
    """Telemetry snapshot for ``EngramSsdPrefetcher``."""

    dram_hit_rate: float
    ssd_read_bytes: int
    pcie_h2d_bytes: int
    ssd_read_ms: float
    h2d_ms: float
    vram_bytes: int
    dram_bytes: int
    ssd_bytes: int
    dram_hits: int = 0
    dram_misses: int = 0
    dram_evictions: int = 0
    dram_budget_bytes: int = 0
    io_backend: str = ""
    steps: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "dram_hit_rate": self.dram_hit_rate,
            "ssd_read_bytes": self.ssd_read_bytes,
            "pcie_h2d_bytes": self.pcie_h2d_bytes,
            "ssd_read_ms": self.ssd_read_ms,
            "h2d_ms": self.h2d_ms,
            "vram_bytes": self.vram_bytes,
            "dram_bytes": self.dram_bytes,
            "ssd_bytes": self.ssd_bytes,
            "dram_hits": self.dram_hits,
            "dram_misses": self.dram_misses,
            "dram_evictions": self.dram_evictions,
            "dram_budget_bytes": self.dram_budget_bytes,
            "io_backend": self.io_backend,
            "steps": self.steps,
        }


# ---------------------------------------------------------------------------
# Pinned Host Staging + Async SM 120 CUDA H2D Feeder
# ---------------------------------------------------------------------------


@dataclass
class _StagingSlotBuffers:
    host_pinned: dict[int, torch.Tensor]
    device_bufs: dict[int, torch.Tensor]
    layer_events: dict[int, torch.cuda.Event]
    h2d_start_event: torch.cuda.Event
    h2d_end_event: torch.cuda.Event
    in_flight: bool = False


class EngramPrefetchHandle:
    """Asynchronous handle for one step's prefetched SM 120 Engram lookup tensors."""

    def __init__(
        self,
        *,
        layer_tensors: dict[int, torch.Tensor],
        layer_events: dict[int, torch.cuda.Event],
        device: torch.device,
        m_tokens: int,
        output_dtype: torch.dtype,
        step_ssd_read_bytes: int,
        step_pcie_h2d_bytes: int,
        step_hits: int,
        step_misses: int,
        step_ssd_read_ms: float,
    ) -> None:
        self.layer_tensors = layer_tensors
        self.layer_events = layer_events
        self.device = device
        self.m_tokens = m_tokens
        self.output_dtype = output_dtype
        self.step_ssd_read_bytes = step_ssd_read_bytes
        self.step_pcie_h2d_bytes = step_pcie_h2d_bytes
        self.step_hits = step_hits
        self.step_misses = step_misses
        self.step_ssd_read_ms = step_ssd_read_ms

    def materialize_inputs(
        self,
        compute_stream: torch.cuda.Stream | None = None,
    ) -> dict[str, torch.Tensor]:
        """Insert stream event waits (zero host sync) and return ``engram_l{l}_lookup`` inputs."""
        stream = compute_stream if compute_stream is not None else torch.cuda.current_stream(self.device)
        out: dict[str, torch.Tensor] = {}
        for layer, tensor in self.layer_tensors.items():
            stream.wait_event(self.layer_events[layer])
            out[f"engram_l{layer}_lookup"] = tensor
        return out

    def materialize_layer(
        self,
        layer: int,
        compute_stream: torch.cuda.Stream | None = None,
    ) -> torch.Tensor:
        """Insert stream event wait (zero host sync) for a single Engram layer."""
        if layer not in self.layer_tensors:
            raise KeyError(f"Layer {layer} not in EngramPrefetchHandle (layers={tuple(self.layer_tensors)})")
        stream = compute_stream if compute_stream is not None else torch.cuda.current_stream(self.device)
        stream.wait_event(self.layer_events[layer])
        return self.layer_tensors[layer]


class EngramSsdPrefetcher:
    """NVMe SSD -> Bounded DRAM LRU -> Pinned Host Staging -> Async SM 120 CUDA H2D Feeder."""

    def __init__(
        self,
        store: EngramSsdStore,
        *,
        io_backend: EngramIoBackendKind = "io_uring",
        dram_cache_bytes: int = 0,
        max_tokens: int = 256,
        default_output_dtype: torch.dtype | None = None,
        device: str | torch.device | None = None,
        io_queue_depth: int = 256,
        io_threads: int = 4,
        num_staging_slots: int = 2,
        int8_reduce_shift: int | None = None,
        io_uring_compiler: str | None = None,
        io_uring_cache_dir: str | Path | None = None,
        owns_store: bool = False,
    ) -> None:
        self._device = require_sm120_cuda_device(device)
        if store.is_closed:
            raise RuntimeError("Cannot construct EngramSsdPrefetcher on a closed EngramSsdStore")
        if io_backend not in ("io_uring", "pread", "mmap"):
            raise ValueError(
                f"Unsupported io_backend={io_backend!r}; expected one of ('io_uring', 'pread', 'mmap')"
            )
        if max_tokens < 1:
            raise ValueError(f"max_tokens must be >= 1, got {max_tokens}")
        if num_staging_slots < 1:
            raise ValueError(f"num_staging_slots must be >= 1, got {num_staging_slots}")
        if int8_reduce_shift is not None and int8_reduce_shift < 0:
            raise ValueError(f"int8_reduce_shift must be >= 0, got {int8_reduce_shift}")

        self._store = store
        self._spec = store.spec
        self._owns_store = bool(owns_store)
        self._io_backend_kind: EngramIoBackendKind = io_backend
        self._max_tokens = int(max_tokens)
        self._num_staging_slots = int(num_staging_slots)
        self._int8_reduce_shift = int8_reduce_shift

        resolved_default = (
            default_output_dtype
            if default_output_dtype is not None
            else _default_output_dtype_for_storage(self._spec.storage_dtype)
        )
        _validate_output_dtype(self._spec.storage_dtype, resolved_default)
        self._default_output_dtype = resolved_default

        # Explicit I/O backend instantiation — zero silent fallbacks.
        self._io_backend: _IoUringBackend | _PreadBackend | _MmapBackend
        if io_backend == "io_uring":
            self._io_backend = _IoUringBackend(
                queue_depth=io_queue_depth,
                compiler_bin=io_uring_compiler,
                cache_dir=io_uring_cache_dir,
            )
        elif io_backend == "pread":
            self._io_backend = _PreadBackend(num_threads=io_threads)
        else:
            self._io_backend = _MmapBackend(store)

        self._cache = EngramDramLruCache(dram_cache_bytes, self._spec.row_payload_bytes)
        self._h2d_stream = torch.cuda.Stream(device=self._device)

        self._staging_rings: dict[torch.dtype, list[_StagingSlotBuffers]] = {}
        self._vram_bytes: int = 0
        self._allocate_ring_for_dtype(self._default_output_dtype)

        self._step_counter: int = 0
        self._pcie_h2d_bytes: int = 0
        self._ssd_read_ms_total: float = 0.0
        self._h2d_ms_total: float = 0.0
        self._closed: bool = False

    def _allocate_ring_for_dtype(self, dtype: torch.dtype) -> list[_StagingSlotBuffers]:
        ring = self._staging_rings.get(dtype)
        if ring is not None:
            return ring
        ring = []
        shape = (self._max_tokens, self._spec.engram_dim)
        with allow_compiler_frontend("engram_ssd_offload"):
            for _ in range(self._num_staging_slots):
                host_pinned: dict[int, torch.Tensor] = {}
                device_bufs: dict[int, torch.Tensor] = {}
                layer_events: dict[int, torch.cuda.Event] = {}
                for layer in self._spec.engram_layers:
                    host_pinned[layer] = torch.empty(shape, dtype=dtype, device="cpu", pin_memory=True)
                    dev_buf = torch.empty(shape, dtype=dtype, device=self._device)
                    device_bufs[layer] = dev_buf
                    self._vram_bytes += int(dev_buf.numel() * dev_buf.element_size())
                    layer_events[layer] = torch.cuda.Event(enable_timing=False)
                ring.append(
                    _StagingSlotBuffers(
                        host_pinned=host_pinned,
                        device_bufs=device_bufs,
                        layer_events=layer_events,
                        h2d_start_event=torch.cuda.Event(enable_timing=True),
                        h2d_end_event=torch.cuda.Event(enable_timing=True),
                        in_flight=False,
                    )
                )
        self._staging_rings[dtype] = ring
        return ring

    def _drain_slot_timing(self, slot_buf: _StagingSlotBuffers, *, force_sync: bool) -> None:
        if not slot_buf.in_flight:
            return
        if force_sync:
            slot_buf.h2d_end_event.synchronize()
            self._h2d_ms_total += float(slot_buf.h2d_start_event.elapsed_time(slot_buf.h2d_end_event))
            slot_buf.in_flight = False
        elif slot_buf.h2d_end_event.query():
            self._h2d_ms_total += float(slot_buf.h2d_start_event.elapsed_time(slot_buf.h2d_end_event))
            slot_buf.in_flight = False

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def h2d_stream(self) -> torch.cuda.Stream:
        return self._h2d_stream

    @property
    def cache(self) -> EngramDramLruCache:
        return self._cache

    @property
    def store(self) -> EngramSsdStore:
        return self._store

    @property
    def io_backend(self) -> EngramIoBackendKind:
        return self._io_backend_kind

    def prefetch_step(
        self,
        token_ids: torch.Tensor,
        *,
        output_dtype: torch.dtype | None = None,
    ) -> EngramPrefetchHandle:
        """Compute N-gram slots, fetch SSD misses, update DRAM LRU, reduce, and launch async H2D."""
        if self._closed:
            raise RuntimeError("EngramSsdPrefetcher is closed")
        if self._store.is_closed:
            raise RuntimeError("Underlying EngramSsdStore is closed")

        out_dtype = output_dtype if output_dtype is not None else self._default_output_dtype
        _validate_output_dtype(self._spec.storage_dtype, out_dtype)

        if not isinstance(token_ids, torch.Tensor):
            raise TypeError(f"token_ids must be a torch.Tensor, got {type(token_ids).__name__}")
        if token_ids.ndim not in (1, 2):
            raise ValueError(f"token_ids must be 1D or 2D, got shape {tuple(token_ids.shape)}")
        m_tokens = int(token_ids.numel())
        if m_tokens < 1:
            raise ValueError("token_ids must contain at least 1 token")
        if m_tokens > self._max_tokens:
            raise ValueError(
                f"m_tokens={m_tokens} exceeds pre-allocated max_tokens={self._max_tokens}; "
                f"construct EngramSsdPrefetcher with larger max_tokens"
            )

        spec = self._spec
        row_n = spec.row_payload_bytes
        num_heads = spec.num_heads
        cache = self._cache
        cache_enabled = cache.max_entries > 0

        # 1. Compute N-gram slots and collect DRAM hits + SSD miss requests across all Engram layers.
        per_layer_plan: list[
            tuple[
                int,
                list[int],  # hit_positions
                list[int],  # hit_slab_indices
                list[int],  # miss_positions
                list[int],  # miss_buf_indices
                list[tuple[int, int, int]],  # unique_miss_keys
                list[int],  # unique_miss_buf_indices
            ]
        ] = []
        io_requests: list[tuple[int, int, int, int, int]] = []
        step_hits = 0
        step_misses = 0

        for layer in spec.engram_layers:
            slots = compute_engram_ngram_slots(
                token_ids,
                layer,
                num_heads,
                spec.vocab_slots_per_head,
                spec.ngram_orders,
            )
            fd = self._store.fd_for_layer(layer)
            hit_pos: list[int] = []
            hit_slab: list[int] = []
            miss_pos: list[int] = []
            miss_bidx: list[int] = []
            uniq_keys: list[tuple[int, int, int]] = []
            uniq_bidx: list[int] = []
            seen_miss_in_step: dict[tuple[int, int, int], int] = {}

            pos = 0
            for t_slots in slots.tolist():
                for h, slot in enumerate(t_slots):
                    key = (layer, h, slot)
                    if cache_enabled:
                        slab_idx = cache.lookup_slot(key)
                        if slab_idx is not None:
                            hit_pos.append(pos)
                            hit_slab.append(slab_idx)
                            step_hits += 1
                            pos += 1
                            continue
                        prev_bidx = seen_miss_in_step.get(key)
                        if prev_bidx is not None:
                            miss_pos.append(pos)
                            miss_bidx.append(prev_bidx)
                            step_hits += 1
                            pos += 1
                            continue
                        bidx = len(io_requests)
                        seen_miss_in_step[key] = bidx
                        off = spec.slot_byte_offset(h, slot)
                        io_requests.append((layer, fd, off, row_n, bidx * row_n))
                        miss_pos.append(pos)
                        miss_bidx.append(bidx)
                        uniq_keys.append(key)
                        uniq_bidx.append(bidx)
                        step_misses += 1
                    else:
                        bidx = len(io_requests)
                        off = spec.slot_byte_offset(h, slot)
                        io_requests.append((layer, fd, off, row_n, bidx * row_n))
                        miss_pos.append(pos)
                        miss_bidx.append(bidx)
                        step_misses += 1
                    pos += 1

            per_layer_plan.append((layer, hit_pos, hit_slab, miss_pos, miss_bidx, uniq_keys, uniq_bidx))

        # 2. Issue a single batched NVMe read across all misses of all layers.
        total_io_reads = len(io_requests)
        step_ssd_read_bytes = total_io_reads * row_n
        miss_buf: torch.Tensor | None = None
        step_ssd_read_ms = 0.0
        if total_io_reads > 0:
            miss_buf = torch.empty((total_io_reads, row_n), dtype=torch.uint8, device="cpu")
            t0 = time.perf_counter()
            self._io_backend.read_batch(io_requests, miss_buf)
            step_ssd_read_ms = (time.perf_counter() - t0) * 1000.0
            self._ssd_read_ms_total += step_ssd_read_ms

        cache.hits += step_hits
        cache.misses += step_misses
        cache.ssd_read_bytes += step_ssd_read_bytes

        # 3. Select double-buffered staging slot; only sync if recycling an older in-flight slot.
        ring = self._allocate_ring_for_dtype(out_dtype)
        slot_idx = self._step_counter % self._num_staging_slots
        self._step_counter += 1
        slot_buf = ring[slot_idx]
        if slot_buf.in_flight:
            self._drain_slot_timing(slot_buf, force_sync=True)

        # 4. Assemble rows from DRAM slab + SSD miss_buf BEFORE updating LRU, then reduce & async H2D.
        layer_tensors: dict[int, torch.Tensor] = {}
        layer_events: dict[int, torch.cuda.Event] = {}
        step_pcie_h2d_bytes = 0
        total_rows_per_layer = m_tokens * num_heads

        # First assemble all hit rows across all layers before any LRU eviction can overwrite _slab.
        assembled_by_layer: dict[int, torch.Tensor] = {}
        for layer, hit_pos, hit_slab, miss_pos, miss_bidx, _uniq_keys, _uniq_bidx in per_layer_plan:
            rows_u8 = torch.empty((total_rows_per_layer, row_n), dtype=torch.uint8, device="cpu")
            if hit_pos:
                assert cache._slab is not None
                hp_t = torch.tensor(hit_pos, dtype=torch.long)
                hs_t = torch.tensor(hit_slab, dtype=torch.long)
                rows_u8[hp_t] = cache._slab[hs_t]
            if miss_pos:
                assert miss_buf is not None
                mp_t = torch.tensor(miss_pos, dtype=torch.long)
                mb_t = torch.tensor(miss_bidx, dtype=torch.long)
                rows_u8[mp_t] = miss_buf[mb_t]
            assembled_by_layer[layer] = rows_u8

        # Now safely update DRAM LRU with missed rows.
        if cache_enabled and miss_buf is not None:
            for _layer, _hp, _hs, _mp, _mb, uniq_keys, uniq_bidx in per_layer_plan:
                if uniq_keys:
                    ub_t = torch.tensor(uniq_bidx, dtype=torch.long)
                    cache.put_batch(uniq_keys, miss_buf[ub_t])

        # Reduce across heads into pinned staging first so H2D timing measures pure PCIe DMA.
        with allow_compiler_frontend("engram_ssd_offload"):
            for layer in spec.engram_layers:
                reduced = _reduce_rows_u8(
                    assembled_by_layer[layer],
                    spec=spec,
                    m_tokens=m_tokens,
                    output_dtype=out_dtype,
                    int8_reduce_shift=self._int8_reduce_shift,
                )
                slot_buf.host_pinned[layer][:m_tokens].copy_(reduced)

            # Launch async H2D copies on the dedicated non-blocking CUDA copy stream.
            with torch.cuda.stream(self._h2d_stream):
                slot_buf.h2d_start_event.record(self._h2d_stream)
                for layer in spec.engram_layers:
                    host_view = slot_buf.host_pinned[layer][:m_tokens]
                    dev_view = slot_buf.device_bufs[layer][:m_tokens]
                    dev_view.copy_(host_view, non_blocking=True)
                    ev = slot_buf.layer_events[layer]
                    ev.record(self._h2d_stream)

                    layer_tensors[layer] = dev_view
                    layer_events[layer] = ev
                    step_pcie_h2d_bytes += int(dev_view.numel() * dev_view.element_size())
                slot_buf.h2d_end_event.record(self._h2d_stream)

        slot_buf.in_flight = True
        self._pcie_h2d_bytes += step_pcie_h2d_bytes

        return EngramPrefetchHandle(
            layer_tensors=layer_tensors,
            layer_events=layer_events,
            device=self._device,
            m_tokens=m_tokens,
            output_dtype=out_dtype,
            step_ssd_read_bytes=step_ssd_read_bytes,
            step_pcie_h2d_bytes=step_pcie_h2d_bytes,
            step_hits=step_hits,
            step_misses=step_misses,
            step_ssd_read_ms=step_ssd_read_ms,
        )

    def stats(self, *, sync_h2d: bool = False) -> EngramOffloadStats:
        """Return telemetry snapshot (drains completed H2D events; never blocks unless ``sync_h2d=True``)."""
        for ring in self._staging_rings.values():
            for slot_buf in ring:
                self._drain_slot_timing(slot_buf, force_sync=sync_h2d)
        return EngramOffloadStats(
            dram_hit_rate=self._cache.hit_rate,
            ssd_read_bytes=self._cache.ssd_read_bytes,
            pcie_h2d_bytes=self._pcie_h2d_bytes,
            ssd_read_ms=self._ssd_read_ms_total,
            h2d_ms=self._h2d_ms_total,
            vram_bytes=self._vram_bytes,
            dram_bytes=self._cache.resident_bytes,
            ssd_bytes=self._store.total_ssd_bytes,
            dram_hits=self._cache.hits,
            dram_misses=self._cache.misses,
            dram_evictions=self._cache.evictions,
            dram_budget_bytes=self._cache.dram_cache_bytes,
            io_backend=self._io_backend_kind,
            steps=self._step_counter,
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._h2d_stream.synchronize()
        except Exception:
            pass
        for ring in self._staging_rings.values():
            for slot_buf in ring:
                try:
                    self._drain_slot_timing(slot_buf, force_sync=False)
                except Exception:
                    pass
        self._staging_rings.clear()
        self._io_backend.close()
        self._cache.clear()
        if self._owns_store:
            self._store.close()

    def __enter__(self) -> EngramSsdPrefetcher:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


__all__ = [
    "ENGRAM_FORMAT_VERSION",
    "ENGRAM_MANIFEST_FILENAME",
    "ENGRAM_SHARD_MAGIC",
    "EngramDramLruCache",
    "EngramIoBackendKind",
    "EngramOffloadStats",
    "EngramPrefetchHandle",
    "EngramShardSpec",
    "EngramSsdPrefetcher",
    "EngramSsdStore",
    "EngramSsdTableWriter",
    "EngramStorageDtype",
    "build_synthetic_engram_ssd_store",
    "compute_engram_ngram_slots",
    "load_engram_io_uring_lib",
    "reduce_engram_heads_int8",
    "require_sm120_cuda_device",
]
