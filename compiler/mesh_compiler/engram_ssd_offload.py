# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NVMe SSD offloading for DeepSeek-V4.1-Flash's Engram conditional memory tables (CUDA SM 120).

Provides:
- Deterministic page-aligned on-disk shard format (``EngramShardSpec``, ``EngramSsdTableWriter``,
  ``EngramSsdStore``, ``build_synthetic_engram_ssd_store``).
- Direct in-place DeepSeek-V4.1-Flash-1214 safetensors MXFP8 reader & exact N-gram hasher
  (``Engram1214Layout``, ``build_compressed_token_map_1214``, ``compute_hash_multipliers_1214``,
  ``NgramHash1214State``, ``EngramSafetensors1214Store``, ``EngramSafetensors1214Prefetcher``,
  ``EngramSafetensors1214PrefetchHandle``) with bit-exact parity to ``inference/engram.py`` and
  ``ParallelEngramEmbedding``.
- Deterministic multi-head N-gram hash indexer (``compute_engram_ngram_slots``).
- Three explicit NVMe I/O backends (``io_uring``, ``pread``, ``mmap``) with fail-closed error
  semantics and zero silent downgrades.
- Strictly bounded DRAM LRU cache (``EngramDramLruCache``).
- Pre-allocated page-locked pinned host staging and asynchronous CUDA SM 120 H2D prefetcher
  (``EngramSsdPrefetcher``, ``EngramPrefetchHandle``, ``EngramOffloadStats``) with zero-float
  INT8 head reduction / raw MXFP8 byte forwarding and zero-host-sync CUDA stream event handoff.
"""

from __future__ import annotations

from array import array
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
Engram1214OutputMode = Literal["bf16", "mxfp8_raw"]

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


# ---------------------------------------------------------------------------
# DeepSeek-V4.1-Flash-1214 Exact N-gram Hasher & Direct Safetensors MXFP8 Offload
# ---------------------------------------------------------------------------

_ENGRAM_1214_SMALL_PRIMES: tuple[int, ...] = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
_ENGRAM_1214_MR_LIMIT: int = 3317044064679887385961981  # Proven deterministic upper bound for first 12 primes (> 2^81)
_ENGRAM_1214_CMAP_MAGIC: bytes = b"ENGCMAP1"
_ENGRAM_1214_CMAP_HEADER = struct.Struct("<8s32sQQ")
_SAFETENSORS_MAX_HEADER_BYTES: int = 256 * 1024 * 1024


def is_prime_deterministic(n: int) -> bool:
    """Pure-Python deterministic Miller-Rabin primality test matching ``sympy.isprime``."""
    if not isinstance(n, int) or isinstance(n, bool):
        raise TypeError(f"n must be an int, got {type(n).__name__}")
    if n < 2:
        return False
    if n >= _ENGRAM_1214_MR_LIMIT:
        raise ValueError(
            f"n={n} exceeds deterministic Miller-Rabin proven bound {_ENGRAM_1214_MR_LIMIT}"
        )
    for p in _ENGRAM_1214_SMALL_PRIMES:
        if n == p:
            return True
        if n % p == 0:
            return False

    d = n - 1
    s = 0
    while (d & 1) == 0:
        d >>= 1
        s += 1

    for a in _ENGRAM_1214_SMALL_PRIMES:
        if a >= n:
            break
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        composite = True
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                composite = False
                break
        if composite:
            return False
    return True


def find_next_prime_1214(start: int, seen_primes: set[int]) -> int:
    """Smallest prime strictly greater than ``start`` not present in ``seen_primes``."""
    if not isinstance(start, int) or isinstance(start, bool):
        raise TypeError(f"start must be an int, got {type(start).__name__}")
    candidate = start + 1
    while not is_prime_deterministic(candidate) or candidate in seen_primes:
        candidate += 1
    return candidate


def build_compressed_token_map_1214(
    tokenizer_json_path: str | Path,
    *,
    expected_compressed_vocab_size: int | None = None,
    cache_dir: str | Path | None = _DEFAULT_CACHE_DIR,
    use_cache: bool = True,
) -> tuple[list[int], int]:
    """Build exact DeepSeek-V4.1-Flash-1214 compressed token map from ``tokenizer.json``.

    Matches ``inference/engram.py:build_compressed_token_map`` verbatim using
    ``tokenizers.Tokenizer.from_file`` (no ``transformers`` dependency required).
    Optionally caches the compact ``int32`` table under ``cache_dir`` keyed by the
    SHA-256 of ``tokenizer.json`` for <5 ms startup on repeat invocations.
    """
    tok_path = Path(tokenizer_json_path).resolve()
    if not tok_path.is_file():
        raise FileNotFoundError(f"Missing tokenizer.json: {tok_path}")

    tok_sha256 = hashlib.sha256(tok_path.read_bytes()).digest()
    tok_hex = tok_sha256.hex()

    cache_path: Path | None = None
    if use_cache and cache_dir is not None:
        out_dir = Path(cache_dir).resolve()
        cache_path = out_dir / f"engram_1214_token_map_v1_{tok_hex[:24]}.bin"
        if cache_path.is_file():
            blob = cache_path.read_bytes()
            if len(blob) < _ENGRAM_1214_CMAP_HEADER.size:
                raise ValueError(
                    f"Corrupted compressed token map cache {cache_path}: truncated header ({len(blob)} bytes)"
                )
            magic, cached_sha, raw_vocab_size, compressed_vocab_size = _ENGRAM_1214_CMAP_HEADER.unpack_from(blob, 0)
            expected_len = _ENGRAM_1214_CMAP_HEADER.size + raw_vocab_size * 4
            if magic != _ENGRAM_1214_CMAP_MAGIC or cached_sha != tok_sha256 or len(blob) != expected_len:
                raise ValueError(
                    f"Corrupted or mismatched compressed token map cache {cache_path}: "
                    f"magic={magic!r}, len={len(blob)}, expected_len={expected_len}"
                )
            if (
                expected_compressed_vocab_size is not None
                and compressed_vocab_size != int(expected_compressed_vocab_size)
            ):
                raise ValueError(
                    f"Compressed vocab size mismatch in {tok_path}: "
                    f"got {compressed_vocab_size}, expected {int(expected_compressed_vocab_size)}"
                )
            arr = array("i")
            arr.frombytes(memoryview(blob)[_ENGRAM_1214_CMAP_HEADER.size : expected_len])
            if sys.byteorder != "little":
                arr.byteswap()
            return arr.tolist(), int(compressed_vocab_size)

    from tokenizers import Regex, Tokenizer, normalizers

    backend = Tokenizer.from_file(str(tok_path))
    raw_vocab_size = int(backend.get_vocab_size(with_added_tokens=True))
    if raw_vocab_size < 1:
        raise ValueError(f"Invalid tokenizer vocab size {raw_vocab_size} in {tok_path}")

    sentinel = "\ue000"
    normalizer = normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex(r"^ $"), sentinel),
            normalizers.Strip(),
            normalizers.Replace(sentinel, " "),
        ]
    )

    key_to_new: dict[str, int] = {}
    lookup = [0] * raw_vocab_size
    for token_id in range(raw_vocab_size):
        text = backend.decode([token_id], skip_special_tokens=False)
        if "\ufffd" in text:
            key = backend.id_to_token(token_id)
            if key is None:
                raise ValueError(f"Tokenizer {tok_path} returned None for id_to_token({token_id})")
        else:
            normalized = normalizer.normalize_str(text)
            key = normalized if normalized else text

        new_id = key_to_new.get(key)
        if new_id is None:
            new_id = len(key_to_new)
            key_to_new[key] = new_id
        lookup[token_id] = new_id

    compressed_vocab_size = len(key_to_new)
    if (
        expected_compressed_vocab_size is not None
        and compressed_vocab_size != int(expected_compressed_vocab_size)
    ):
        raise ValueError(
            f"Compressed vocab size mismatch in {tok_path}: "
            f"got {compressed_vocab_size}, expected {int(expected_compressed_vocab_size)}"
        )

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        header = _ENGRAM_1214_CMAP_HEADER.pack(
            _ENGRAM_1214_CMAP_MAGIC,
            tok_sha256,
            raw_vocab_size,
            compressed_vocab_size,
        )
        arr_out = array("i", lookup)
        if sys.byteorder != "little":
            arr_out.byteswap()
        payload = arr_out.tobytes()
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{cache_path.name}.",
            suffix=".tmp",
            dir=str(cache_path.parent),
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(header)
                fh.write(payload)
                fh.flush()
            os.replace(tmp_path, cache_path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

    return lookup, compressed_vocab_size


_U32_MASK = 0xFFFFFFFF
_U128_MASK = (1 << 128) - 1
_PCG64_MULT_128 = (2549297995355413924 << 64) | 4865540595714422341


def _seed_seq_generate_u32(entropy_int: int, n_words: int) -> list[int]:
    """Pure-Python Melissa O'Neill SeedSequence matching ``numpy.random.SeedSequence`` bit-for-bit."""
    words: list[int] = []
    x = int(entropy_int)
    if x < 0:
        raise ValueError(f"SeedSequence entropy must be non-negative, got {x}")
    while x > 0:
        words.append(x & _U32_MASK)
        x >>= 32
    if not words:
        words = [0]

    pool_size = 4
    pool = [0] * pool_size
    hash_const = 0x43B0D7E5

    def _hashmix(val: int) -> int:
        nonlocal hash_const
        val = (val ^ hash_const) & _U32_MASK
        hash_const = (hash_const * 0x931E8875) & _U32_MASK
        val = (val * hash_const) & _U32_MASK
        return (val ^ (val >> 16)) & _U32_MASK

    def _mix(a: int, b: int) -> int:
        res = ((0xCA01F9DD * a) - (0x4973F715 * b)) & _U32_MASK
        return (res ^ (res >> 16)) & _U32_MASK

    for i in range(pool_size):
        pool[i] = _hashmix(words[i] if i < len(words) else 0)
    for i_src in range(pool_size):
        for i_dst in range(pool_size):
            if i_src != i_dst:
                pool[i_dst] = _mix(pool[i_dst], _hashmix(pool[i_src]))
    for i_src in range(pool_size, len(words)):
        for i_dst in range(pool_size):
            pool[i_dst] = _mix(pool[i_dst], _hashmix(words[i_src]))

    hash_const_g = 0x8B51F9DD
    out: list[int] = []
    for i in range(n_words):
        data_val = pool[i % pool_size]
        data_val = (data_val ^ hash_const_g) & _U32_MASK
        hash_const_g = (hash_const_g * 0x58F38DED) & _U32_MASK
        data_val = (data_val * hash_const_g) & _U32_MASK
        out.append((data_val ^ (data_val >> 16)) & _U32_MASK)
    return out


def _pcg64_bounded_i64_sequence(seed: int, high: int, count: int) -> list[int]:
    """Exact pure-Python equivalent of ``np.random.default_rng(seed).integers(0, high, size=(count,), dtype=int64)``."""
    w32 = _seed_seq_generate_u32(seed, 8)
    u64s = [(w32[2 * i] | (w32[2 * i + 1] << 32)) for i in range(4)]
    init_state = (u64s[0] << 64) | u64s[1]
    init_inc = (u64s[2] << 64) | u64s[3]
    inc = ((init_inc << 1) | 1) & _U128_MASK

    state = 0
    state = (state * _PCG64_MULT_128 + inc) & _U128_MASK
    state = (state + init_state) & _U128_MASK
    state = (state * _PCG64_MULT_128 + inc) & _U128_MASK

    def _next_u64() -> int:
        nonlocal state
        state = (state * _PCG64_MULT_128 + inc) & _U128_MASK
        x = ((state >> 64) ^ state) & _U64_MASK
        rot = (state >> 122) & 63
        return ((x >> rot) | ((x << ((-rot) & 63)) & _U64_MASK)) & _U64_MASK

    rng = int(high) - 1
    out: list[int] = []
    if rng <= 0:
        return [0] * count
    bound = rng + 1
    for _ in range(count):
        m = _next_u64() * bound
        low_bits = m & _U64_MASK
        if low_bits < bound:
            t = (-bound) & _U64_MASK
            if t >= bound:
                t -= bound
                if t >= bound:
                    t %= bound
            while low_bits < t:
                m = _next_u64() * bound
                low_bits = m & _U64_MASK
        out.append(int(m >> 64))
    return out


def compute_hash_multipliers_1214(
    layer_ids: Sequence[int],
    max_ngram_size: int,
    compressed_vocab_size: int,
) -> torch.Tensor:
    """Compute exact per-(layer, lookback) odd int64 multipliers matching ``inference/engram.py`` (zero numpy)."""
    lids = tuple(int(l) for l in layer_ids)
    if not lids:
        raise ValueError("layer_ids must be non-empty")
    if int(max_ngram_size) < 2:
        raise ValueError(f"max_ngram_size must be >= 2, got {max_ngram_size}")
    if int(compressed_vocab_size) < 1:
        raise ValueError(f"compressed_vocab_size must be >= 1, got {compressed_vocab_size}")

    max_long = (1 << 63) - 1
    multiplier_bound = max(1, (max_long // int(compressed_vocab_size)) // 2)
    with allow_compiler_frontend("engram_ssd_offload"):
        rows: list[torch.Tensor] = []
        for layer_id in lids:
            values = _pcg64_bounded_i64_sequence(10007 * layer_id, multiplier_bound, int(max_ngram_size))
            rows.append(torch.tensor([v * 2 + 1 for v in values], dtype=torch.int64))
        return torch.stack(rows)


@dataclass(frozen=True)
class Engram1214Layout:
    """Exact DeepSeek-V4.1-Flash-1214 Engram hash table & MXFP8 row layout."""

    layer_ids: tuple[int, ...]
    num_embeddings: tuple[int, ...]
    max_ngram_size: int
    vocab_size: int
    n_heads: int
    head_dim: int
    pad_token_id: int
    compressed_vocab_size: int
    primes: tuple[tuple[tuple[int, ...], ...], ...]
    block_size: int = 32

    def __post_init__(self) -> None:
        if not self.layer_ids:
            raise ValueError("engram_layer_ids must be non-empty")
        if len(set(self.layer_ids)) != len(self.layer_ids):
            raise ValueError(f"engram_layer_ids must not contain duplicates: {self.layer_ids!r}")
        if any(int(l) < 0 for l in self.layer_ids):
            raise ValueError(f"engram_layer_ids must be non-negative: {self.layer_ids!r}")
        if len(self.num_embeddings) != len(self.layer_ids):
            raise ValueError(
                f"len(engram_num_embeddings)={len(self.num_embeddings)} != len(engram_layer_ids)={len(self.layer_ids)}"
            )
        if self.max_ngram_size < 2:
            raise ValueError(f"engram_max_ngram_size must be >= 2, got {self.max_ngram_size}")
        if self.vocab_size < 2:
            raise ValueError(f"engram_vocab_size must be >= 2, got {self.vocab_size}")
        if self.n_heads < 1:
            raise ValueError(f"engram_n_heads must be >= 1, got {self.n_heads}")
        if self.block_size < 1:
            raise ValueError(f"block_size must be >= 1, got {self.block_size}")
        if self.head_dim < self.block_size or (self.head_dim % self.block_size) != 0:
            raise ValueError(
                f"engram_head_dim ({self.head_dim}) must be a positive multiple of block_size ({self.block_size})"
            )
        if self.pad_token_id < 0:
            raise ValueError(f"engram_pad_token_id must be >= 0, got {self.pad_token_id}")
        if self.compressed_vocab_size < 1:
            raise ValueError(f"engram_compressed_vocab_size must be >= 1, got {self.compressed_vocab_size}")
        if len(self.primes) != len(self.layer_ids):
            raise ValueError(f"len(primes)={len(self.primes)} != len(layer_ids)={len(self.layer_ids)}")
        for li, lid in enumerate(self.layer_ids):
            layer_primes = self.primes[li]
            if len(layer_primes) != self.max_ngram_size - 1:
                raise ValueError(
                    f"Layer {lid} primes ngram count {len(layer_primes)} != {self.max_ngram_size - 1}"
                )
            total_rows = 0
            for ng_primes in layer_primes:
                if len(ng_primes) != self.n_heads:
                    raise ValueError(f"Layer {lid} head prime count {len(ng_primes)} != {self.n_heads}")
                total_rows += sum(ng_primes)
            if total_rows > self.num_embeddings[li]:
                raise ValueError(
                    f"Layer {lid} sum(primes)={total_rows} exceeds engram_num_embeddings={self.num_embeddings[li]}"
                )

    @property
    def n_hash_cols(self) -> int:
        return (self.max_ngram_size - 1) * self.n_heads

    @property
    def lookup_dim(self) -> int:
        return self.n_hash_cols * self.head_dim

    @property
    def scales_per_row(self) -> int:
        return self.head_dim // self.block_size

    @property
    def scale_cols(self) -> int:
        return self.n_hash_cols * self.scales_per_row

    @property
    def packed_row_bytes(self) -> int:
        return self.head_dim + self.scales_per_row

    def layer_hash_index(self, layer_id: int) -> int:
        if layer_id not in self.layer_ids:
            raise KeyError(f"Layer {layer_id} not in Engram1214Layout.layer_ids={self.layer_ids}")
        return self.layer_ids.index(layer_id)

    def num_embeddings_for_layer(self, layer_id: int) -> int:
        return self.num_embeddings[self.layer_hash_index(layer_id)]

    @classmethod
    def from_config_dict(cls, config: dict[str, Any]) -> Engram1214Layout:
        if not isinstance(config, dict):
            raise TypeError(f"config must be a dict, got {type(config).__name__}")
        text_cfg = config["text_config"] if isinstance(config.get("text_config"), dict) else config
        q_cfg = config.get("quantization_config")

        block_size = 32
        if isinstance(q_cfg, dict):
            scale_fmt = q_cfg.get("scale_fmt")
            if scale_fmt is not None and scale_fmt != "ue8m0":
                raise ValueError(
                    f"Unsupported quantization_config.scale_fmt={scale_fmt!r}; expected 'ue8m0' for 1214 MXFP8"
                )
            wbs = q_cfg.get("weight_block_size")
            if wbs is not None:
                if not isinstance(wbs, Sequence) or len(wbs) < 1:
                    raise ValueError(f"Invalid quantization_config.weight_block_size={wbs!r}")
                block_size = int(wbs[-1])

        required = (
            "engram_layer_ids",
            "engram_num_embeddings",
            "engram_max_ngram_size",
            "engram_vocab_size",
            "engram_n_heads",
            "engram_head_dim",
            "engram_compressed_vocab_size",
        )
        missing = [k for k in required if k not in text_cfg]
        if missing:
            raise ValueError(f"DeepSeek-V4.1-Flash-1214 config missing required Engram keys: {missing}")

        if "engram_pad_token_id" in text_cfg:
            pad_token_id = int(text_cfg["engram_pad_token_id"])
        elif "engram_pad_id" in text_cfg:
            pad_token_id = int(text_cfg["engram_pad_id"])
        else:
            raise ValueError(
                "DeepSeek-V4.1-Flash-1214 config missing 'engram_pad_token_id' (or 'engram_pad_id')"
            )

        layer_ids = tuple(int(l) for l in text_cfg["engram_layer_ids"])
        num_embeddings = tuple(int(n) for n in text_cfg["engram_num_embeddings"])
        max_ngram_size = int(text_cfg["engram_max_ngram_size"])
        vocab_size = int(text_cfg["engram_vocab_size"])
        n_heads = int(text_cfg["engram_n_heads"])
        head_dim = int(text_cfg["engram_head_dim"])
        compressed_vocab_size = int(text_cfg["engram_compressed_vocab_size"])

        primes_per_layer: list[tuple[tuple[int, ...], ...]] = []
        seen: set[int] = set()
        for _ in layer_ids:
            per_ngram: list[tuple[int, ...]] = []
            for _ in range(max_ngram_size - 1):
                sizes: list[int] = []
                current = vocab_size - 1
                for _ in range(n_heads):
                    current = find_next_prime_1214(current, seen)
                    seen.add(current)
                    sizes.append(current)
                per_ngram.append(tuple(sizes))
            primes_per_layer.append(tuple(per_ngram))

        return cls(
            layer_ids=layer_ids,
            num_embeddings=num_embeddings,
            max_ngram_size=max_ngram_size,
            vocab_size=vocab_size,
            n_heads=n_heads,
            head_dim=head_dim,
            pad_token_id=pad_token_id,
            compressed_vocab_size=compressed_vocab_size,
            primes=tuple(primes_per_layer),
            block_size=block_size,
        )

    @classmethod
    def from_config_json(cls, config_path: str | Path) -> Engram1214Layout:
        path = Path(config_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Missing DeepSeek-V4.1-Flash-1214 config.json: {path}")
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Failed to parse config.json at {path}: {exc}") from exc
        return cls.from_config_dict(data)


class NgramHash1214State:
    """Stateful rolling XOR N-gram hasher bit-exact with ``inference/engram.py:NgramHashState``."""

    DEAD: int = -1

    def __init__(
        self,
        layout: Engram1214Layout,
        tokenizer_json_path: str | Path,
        *,
        max_batch_size: int = 16,
        max_seq_len: int = 8192,
        cache_dir: str | Path | None = _DEFAULT_CACHE_DIR,
        use_cache: bool = True,
    ) -> None:
        if max_batch_size < 1:
            raise ValueError(f"max_batch_size must be >= 1, got {max_batch_size}")
        if max_seq_len < 1:
            raise ValueError(f"max_seq_len must be >= 1, got {max_seq_len}")
        self.layout = layout
        self.max_batch_size = int(max_batch_size)
        self.max_seq_len = int(max_seq_len)

        token_map, compressed_vocab_size = build_compressed_token_map_1214(
            tokenizer_json_path,
            expected_compressed_vocab_size=layout.compressed_vocab_size,
            cache_dir=cache_dir,
            use_cache=use_cache,
        )
        if layout.pad_token_id >= len(token_map):
            raise ValueError(
                f"engram_pad_token_id={layout.pad_token_id} out of range for tokenizer vocab size {len(token_map)}"
            )
        self.raw_vocab_size = len(token_map)
        self.compressed_vocab_size = compressed_vocab_size
        self.pad_id = int(token_map[layout.pad_token_id])

        flat = [[p for per_ngram in layer for p in per_ngram] for layer in layout.primes]
        offsets_rows: list[list[int]] = []
        for sizes in flat:
            acc = 0
            row_offs: list[int] = [0]
            for sz in sizes[:-1]:
                acc += int(sz)
                row_offs.append(acc)
            offsets_rows.append(row_offs)
        multipliers = compute_hash_multipliers_1214(
            layout.layer_ids,
            layout.max_ngram_size,
            compressed_vocab_size,
        )

        with allow_compiler_frontend("engram_ssd_offload"):
            self.primes = torch.tensor(layout.primes, dtype=torch.int64, device="cpu")
            self.offsets = torch.tensor(offsets_rows, dtype=torch.int64, device="cpu")
            self.multipliers = multipliers.to(device="cpu", dtype=torch.int64)
            self.token_map = torch.tensor(token_map, dtype=torch.int64, device="cpu")
            self.cache = torch.empty((self.max_batch_size, self.max_seq_len), dtype=torch.int64, device="cpu")
            self.cache.fill_(self.DEAD)

    def reset_cache(self) -> None:
        with allow_compiler_frontend("engram_ssd_offload"):
            self.cache.fill_(self.DEAD)

    def forward(
        self,
        input_ids: torch.Tensor,
        start_pos: int = 0,
        token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute exact N-gram hash row IDs ``[B, L, n_engram_layers, n_hash_cols]`` on CPU."""
        if not isinstance(input_ids, torch.Tensor):
            raise TypeError(f"input_ids must be a torch.Tensor, got {type(input_ids).__name__}")
        if input_ids.is_floating_point() or input_ids.is_complex() or input_ids.dtype == torch.bool:
            raise TypeError(f"input_ids must have an integer dtype, got {input_ids.dtype}")
        if input_ids.ndim != 2:
            raise ValueError(f"input_ids must be 2D [B, L], got shape {tuple(input_ids.shape)}")
        batch, seqlen = int(input_ids.shape[0]), int(input_ids.shape[1])
        start_pos_i = int(start_pos)
        if start_pos_i < 0:
            raise ValueError(f"start_pos must be >= 0, got {start_pos_i}")
        if batch > self.max_batch_size:
            raise ValueError(f"batch={batch} exceeds max_batch_size={self.max_batch_size}")
        if start_pos_i + seqlen > self.max_seq_len:
            raise ValueError(
                f"start_pos + seqlen ({start_pos_i + seqlen}) exceeds max_seq_len={self.max_seq_len}"
            )
        if token_mask is not None:
            if not isinstance(token_mask, torch.Tensor) or token_mask.dtype != torch.bool:
                raise TypeError("token_mask must be a torch.bool tensor when provided")
            if tuple(token_mask.shape) != (batch, seqlen):
                raise ValueError(
                    f"token_mask shape {tuple(token_mask.shape)} != input_ids shape {(batch, seqlen)}"
                )

        with allow_compiler_frontend("engram_ssd_offload"):
            ids_cpu = input_ids.detach().to(device="cpu", dtype=torch.int64).contiguous()
            if seqlen > 0:
                min_tok = int(ids_cpu.min().item())
                max_tok = int(ids_cpu.max().item())
                if min_tok < 0 or max_tok >= self.raw_vocab_size:
                    raise IndexError(
                        f"input_ids contains token id out of range [0, {self.raw_vocab_size}): "
                        f"min={min_tok}, max={max_tok}"
                    )

            compressed = self.token_map[ids_cpu]
            if token_mask is not None:
                mask_cpu = token_mask.detach().to(device="cpu", dtype=torch.bool).contiguous()
                compressed = torch.where(mask_cpu, compressed, self.DEAD)
            self.cache[:batch, start_pos_i : start_pos_i + seqlen] = compressed

            positions = torch.arange(
                start_pos_i,
                start_pos_i + seqlen,
                dtype=torch.int64,
                device="cpu",
            ).expand(batch, seqlen)
            tokens: list[torch.Tensor] = []
            blocked = torch.zeros_like(positions, dtype=torch.bool)
            for shift in range(self.layout.max_ngram_size):
                source = self.cache[:batch].gather(1, (positions - shift).clamp_min(0))
                blocked = blocked | (positions < shift) | (source == self.DEAD)
                tokens.append(torch.where(blocked, self.pad_id, source))
            tokens_t = torch.stack(tokens, dim=-1)  # [B, L, max_ngram_size]

            products = tokens_t.unsqueeze(2) * self.multipliers  # [B, L, n_engram_layers, max_ngram_size]
            rolling = products[..., 0]
            hashes: list[torch.Tensor] = []
            for i in range(1, self.layout.max_ngram_size):
                rolling = torch.bitwise_xor(rolling, products[..., i])
                hashes.append(rolling.unsqueeze(-1) % self.primes[:, i - 1])
            return torch.cat(hashes, dim=-1) + self.offsets

    def __call__(
        self,
        input_ids: torch.Tensor,
        start_pos: int = 0,
        token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.forward(input_ids, start_pos=start_pos, token_mask=token_mask)


def decode_engram_1214_mxfp8_to_bf16(
    packed_rows_u8: torch.Tensor,
    *,
    head_dim: int = 256,
    block_size: int = 32,
) -> torch.Tensor:
    """Bit-exact MXFP8 (``F8_E4M3`` + ``F8_E8M0``, ``block_size=32``) -> ``bfloat16`` decode.

    Matches ``ParallelEngramEmbedding.forward`` in DeepSeek-V4.1-Flash-1214 verbatim.
    """
    if not isinstance(packed_rows_u8, torch.Tensor):
        raise TypeError(f"packed_rows_u8 must be a torch.Tensor, got {type(packed_rows_u8).__name__}")
    if packed_rows_u8.dtype != torch.uint8:
        raise TypeError(f"packed_rows_u8 must have dtype torch.uint8, got {packed_rows_u8.dtype}")
    if head_dim < 1 or block_size < 1 or (head_dim % block_size) != 0:
        raise ValueError(f"head_dim ({head_dim}) must be a positive multiple of block_size ({block_size})")
    scales_per_row = head_dim // block_size
    expected_last = head_dim + scales_per_row
    if packed_rows_u8.ndim < 1 or int(packed_rows_u8.shape[-1]) != expected_last:
        raise ValueError(
            f"Expected last dimension {expected_last} ({head_dim}B F8_E4M3 + {scales_per_row}B F8_E8M0), "
            f"got shape {tuple(packed_rows_u8.shape)}"
        )
    if not hasattr(torch, "float8_e4m3fn") or not hasattr(torch, "float8_e8m0fnu"):
        raise NotImplementedError(
            "TODO: PyTorch build lacks torch.float8_e4m3fn / torch.float8_e8m0fnu required for 1214 MXFP8 decode."
        )
    with allow_compiler_frontend("engram_ssd_offload"):
        w_f8 = packed_rows_u8[..., :head_dim].contiguous().view(torch.float8_e4m3fn)
        s_f8 = packed_rows_u8[..., head_dim:].contiguous().view(torch.float8_e8m0fnu)
        values = w_f8.float().unflatten(-1, (-1, block_size)) * s_f8.float().unsqueeze(-1)
        return values.flatten(-2).to(torch.bfloat16)


def _read_safetensors_header(path: Path) -> tuple[int, dict[str, Any], int]:
    """Strictly parse a safetensors 8-byte header length + JSON metadata without reading tensor bytes."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing safetensors shard: {path}")
    file_size = int(path.stat().st_size)
    if file_size < 8:
        raise ValueError(f"Truncated safetensors file {path}: size={file_size} < 8 bytes")
    with path.open("rb") as fh:
        len_raw = fh.read(8)
        if len(len_raw) != 8:
            raise ValueError(f"Truncated safetensors header length in {path}")
        (header_len,) = struct.unpack("<Q", len_raw)
        if header_len == 0 or header_len > _SAFETENSORS_MAX_HEADER_BYTES:
            raise ValueError(
                f"Invalid safetensors header_len={header_len} in {path}"
            )
        data_start = 8 + int(header_len)
        if data_start > file_size:
            raise ValueError(
                f"Truncated safetensors header in {path}: data_start={data_start} > file_size={file_size}"
            )
        hdr_bytes = fh.read(int(header_len))
        if len(hdr_bytes) != int(header_len):
            raise ValueError(
                f"Short read parsing safetensors header in {path}: got {len(hdr_bytes)} of {header_len} bytes"
            )
    try:
        header = json.loads(hdr_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid JSON safetensors header in {path}: {exc}") from exc
    if not isinstance(header, dict):
        raise ValueError(f"Safetensors header must be a JSON object in {path}")
    return data_start, header, file_size


@dataclass(frozen=True)
class EngramSafetensorsLayerInfo:
    """Validated in-place byte-offset metadata for one Engram layer's MXFP8 safetensors table."""

    layer_id: int
    num_embeddings: int
    weight_key: str
    scale_key: str
    weight_path: Path
    scale_path: Path
    weight_file_key: int
    scale_file_key: int
    weight_fd: int
    scale_fd: int
    weight_data_offset: int
    scale_data_offset: int
    weight_file_size: int
    scale_file_size: int
    weight_row_bytes: int
    scale_row_bytes: int


class EngramSafetensors1214Store:
    """Direct in-place read-only SSD store over DeepSeek-V4.1-Flash-1214 safetensors shards 47-48.

    Reads ``config.json``, ``model.safetensors.index.json``, and safetensors JSON headers with
    ZERO copying of the 203 GB Engram shards. Fails closed on missing files, missing keys,
    dtype/shape mismatch, or truncated shards.
    """

    def __init__(
        self,
        checkpoint_dir: Path,
        layout: Engram1214Layout,
        active_layers: tuple[int, ...],
        tokenizer_json_path: Path,
        layer_infos: dict[int, EngramSafetensorsLayerInfo],
        file_fds: dict[int, tuple[Path, int, int]],
    ) -> None:
        self.checkpoint_dir = checkpoint_dir
        self.layout = layout
        self.active_layers = active_layers
        self.tokenizer_json_path = tokenizer_json_path
        self.layer_infos = layer_infos
        self._file_fds = file_fds  # file_key -> (path, fd, file_size)
        self._closed = False

    @classmethod
    def open(
        cls,
        checkpoint_dir: str | Path,
        *,
        layers: Sequence[int] | None = None,
    ) -> EngramSafetensors1214Store:
        root = Path(checkpoint_dir).resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"DeepSeek-V4.1-Flash-1214 checkpoint directory does not exist: {root}")

        layout = Engram1214Layout.from_config_json(root / "config.json")
        tokenizer_json_path = root / "tokenizer.json"
        if not tokenizer_json_path.is_file():
            raise FileNotFoundError(f"Missing tokenizer.json in checkpoint directory: {tokenizer_json_path}")

        index_path = root / "model.safetensors.index.json"
        if not index_path.is_file():
            raise FileNotFoundError(f"Missing model.safetensors.index.json: {index_path}")
        try:
            index_obj = json.loads(index_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Failed to parse {index_path}: {exc}") from exc
        if not isinstance(index_obj, dict) or not isinstance(index_obj.get("weight_map"), dict):
            raise ValueError(f"Invalid model.safetensors.index.json (missing 'weight_map'): {index_path}")
        weight_map: dict[str, Any] = index_obj["weight_map"]

        if layers is None:
            active_layers = layout.layer_ids
        else:
            active_layers = tuple(int(l) for l in layers)
            if not active_layers:
                raise ValueError("layers must be non-empty when specified")
            if len(set(active_layers)) != len(active_layers):
                raise ValueError(f"Duplicate layers requested: {active_layers!r}")
            unknown = [l for l in active_layers if l not in layout.layer_ids]
            if unknown:
                raise KeyError(
                    f"Requested Engram layers {unknown} not in checkpoint engram_layer_ids={layout.layer_ids}"
                )

        path_to_file_entry: dict[Path, tuple[int, int, int, dict[str, Any], int]] = {}
        file_fds: dict[int, tuple[Path, int, int]] = {}
        layer_infos: dict[int, EngramSafetensorsLayerInfo] = {}

        def _open_shard(shard_rel: Any, tensor_key: str) -> tuple[int, Path, int, int, dict[str, Any], int]:
            if not isinstance(shard_rel, str) or not shard_rel:
                raise ValueError(f"Invalid shard filename {shard_rel!r} for tensor {tensor_key!r}")
            shard_path = (root / shard_rel).resolve()
            cached = path_to_file_entry.get(shard_path)
            if cached is not None:
                fkey, fd, data_start, hdr, fsize = cached
                return fkey, shard_path, fd, data_start, hdr, fsize
            data_start, hdr, fsize = _read_safetensors_header(shard_path)
            fd = os.open(str(shard_path), os.O_RDONLY)
            fkey = len(file_fds)
            file_fds[fkey] = (shard_path, fd, fsize)
            path_to_file_entry[shard_path] = (fkey, fd, data_start, hdr, fsize)
            return fkey, shard_path, fd, data_start, hdr, fsize

        def _validate_tensor_meta(
            hdr: dict[str, Any],
            key: str,
            expected_dtype: str,
            expected_shape: list[int],
            data_start: int,
            file_size: int,
            shard_path: Path,
        ) -> int:
            meta = hdr.get(key)
            if not isinstance(meta, dict):
                raise KeyError(f"Missing tensor {key!r} in safetensors header of {shard_path}")
            actual_dtype = meta.get("dtype")
            if actual_dtype != expected_dtype:
                raise ValueError(
                    f"Tensor {key!r} in {shard_path} has dtype={actual_dtype!r}, expected {expected_dtype!r}"
                )
            actual_shape = meta.get("shape")
            if actual_shape != expected_shape:
                raise ValueError(
                    f"Tensor {key!r} in {shard_path} has shape={actual_shape!r}, expected {expected_shape!r}"
                )
            offsets = meta.get("data_offsets")
            if (
                not isinstance(offsets, list)
                or len(offsets) != 2
                or not isinstance(offsets[0], int)
                or not isinstance(offsets[1], int)
                or offsets[0] < 0
                or offsets[1] < offsets[0]
            ):
                raise ValueError(f"Invalid data_offsets={offsets!r} for {key!r} in {shard_path}")
            expected_nbytes = int(expected_shape[0]) * int(expected_shape[1])
            actual_nbytes = int(offsets[1]) - int(offsets[0])
            if actual_nbytes != expected_nbytes:
                raise ValueError(
                    f"Tensor {key!r} in {shard_path} byte length {actual_nbytes} != expected {expected_nbytes}"
                )
            abs_start = data_start + int(offsets[0])
            abs_end = data_start + int(offsets[1])
            if abs_end > file_size:
                raise ValueError(
                    f"Truncated safetensors shard {shard_path} for {key!r}: "
                    f"end offset {abs_end} > file_size {file_size}"
                )
            return abs_start

        try:
            for layer in active_layers:
                num_emb = layout.num_embeddings_for_layer(layer)
                w_key = f"layers.{layer}.engram.embed.weight"
                s_key = f"layers.{layer}.engram.embed.scale"
                if w_key not in weight_map:
                    raise KeyError(f"Missing {w_key!r} in {index_path}")
                if s_key not in weight_map:
                    raise KeyError(f"Missing {s_key!r} in {index_path}")

                w_fkey, w_path, w_fd, w_dstart, w_hdr, w_fsize = _open_shard(weight_map[w_key], w_key)
                s_fkey, s_path, s_fd, s_dstart, s_hdr, s_fsize = _open_shard(weight_map[s_key], s_key)

                w_abs = _validate_tensor_meta(
                    w_hdr,
                    w_key,
                    "F8_E4M3",
                    [num_emb, layout.head_dim],
                    w_dstart,
                    w_fsize,
                    w_path,
                )
                s_abs = _validate_tensor_meta(
                    s_hdr,
                    s_key,
                    "F8_E8M0",
                    [num_emb, layout.scales_per_row],
                    s_dstart,
                    s_fsize,
                    s_path,
                )

                layer_infos[layer] = EngramSafetensorsLayerInfo(
                    layer_id=layer,
                    num_embeddings=num_emb,
                    weight_key=w_key,
                    scale_key=s_key,
                    weight_path=w_path,
                    scale_path=s_path,
                    weight_file_key=w_fkey,
                    scale_file_key=s_fkey,
                    weight_fd=w_fd,
                    scale_fd=s_fd,
                    weight_data_offset=w_abs,
                    scale_data_offset=s_abs,
                    weight_file_size=w_fsize,
                    scale_file_size=s_fsize,
                    weight_row_bytes=layout.head_dim,
                    scale_row_bytes=layout.scales_per_row,
                )
        except Exception:
            for _p, open_fd, _sz in file_fds.values():
                try:
                    os.close(open_fd)
                except OSError:
                    pass
            raise

        return cls(
            checkpoint_dir=root,
            layout=layout,
            active_layers=active_layers,
            tokenizer_json_path=tokenizer_json_path,
            layer_infos=layer_infos,
            file_fds=file_fds,
        )

    @property
    def is_closed(self) -> bool:
        return self._closed

    @property
    def total_ssd_bytes(self) -> int:
        return sum(
            info.num_embeddings * (info.weight_row_bytes + info.scale_row_bytes)
            for info in self.layer_infos.values()
        )

    def _require_layer(self, layer: int) -> EngramSafetensorsLayerInfo:
        if self._closed:
            raise RuntimeError("EngramSafetensors1214Store is closed")
        info = self.layer_infos.get(layer)
        if info is None:
            raise KeyError(
                f"Layer {layer} not present in EngramSafetensors1214Store (active_layers={self.active_layers})"
            )
        return info

    def mmap_file_map(self) -> dict[int, tuple[int, int]]:
        if self._closed:
            raise RuntimeError("EngramSafetensors1214Store is closed")
        return {fkey: (fd, fsize) for fkey, (_path, fd, fsize) in self._file_fds.items()}

    def weight_fd_for_layer(self, layer: int) -> int:
        return self._require_layer(layer).weight_fd

    def scale_fd_for_layer(self, layer: int) -> int:
        return self._require_layer(layer).scale_fd

    def weight_row_offset(self, layer: int, row_id: int) -> int:
        info = self._require_layer(layer)
        if not (0 <= row_id < info.num_embeddings):
            raise IndexError(f"row_id {row_id} out of range [0, {info.num_embeddings}) for layer {layer}")
        return info.weight_data_offset + row_id * info.weight_row_bytes

    def scale_row_offset(self, layer: int, row_id: int) -> int:
        info = self._require_layer(layer)
        if not (0 <= row_id < info.num_embeddings):
            raise IndexError(f"row_id {row_id} out of range [0, {info.num_embeddings}) for layer {layer}")
        return info.scale_data_offset + row_id * info.scale_row_bytes

    def read_packed_row_bytes(self, layer: int, row_id: int) -> bytes:
        """Read one packed 264B row (``256B F8_E4M3 || 8B F8_E8M0``) directly from disk via ``os.pread``."""
        info = self._require_layer(layer)
        w_off = self.weight_row_offset(layer, row_id)
        s_off = self.scale_row_offset(layer, row_id)
        w_raw = os.pread(info.weight_fd, info.weight_row_bytes, w_off)
        if len(w_raw) != info.weight_row_bytes:
            raise ValueError(
                f"Short weight read from {info.weight_path} at offset {w_off}: "
                f"got {len(w_raw)} of {info.weight_row_bytes} bytes"
            )
        s_raw = os.pread(info.scale_fd, info.scale_row_bytes, s_off)
        if len(s_raw) != info.scale_row_bytes:
            raise ValueError(
                f"Short scale read from {info.scale_path} at offset {s_off}: "
                f"got {len(s_raw)} of {info.scale_row_bytes} bytes"
            )
        return w_raw + s_raw

    def reference_decode_rows(self, layer: int, row_ids: torch.Tensor) -> torch.Tensor:
        """Direct uncached ``os.pread`` lookup + exact MXFP8->BF16 decode matching ``ParallelEngramEmbedding``."""
        info = self._require_layer(layer)
        if not isinstance(row_ids, torch.Tensor):
            raise TypeError(f"row_ids must be a torch.Tensor, got {type(row_ids).__name__}")
        if row_ids.is_floating_point() or row_ids.is_complex() or row_ids.dtype == torch.bool:
            raise TypeError(f"row_ids must have an integer dtype, got {row_ids.dtype}")
        orig_shape = tuple(int(d) for d in row_ids.shape)
        with allow_compiler_frontend("engram_ssd_offload"):
            flat_ids = row_ids.detach().to(device="cpu", dtype=torch.int64).reshape(-1).tolist()
            n_rows = len(flat_ids)
            row_n = self.layout.packed_row_bytes
            packed = torch.empty((n_rows, row_n), dtype=torch.uint8, device="cpu")
            mv = _u8_tensor_memoryview(packed)
            for i, rid in enumerate(flat_ids):
                raw = self.read_packed_row_bytes(layer, int(rid))
                start = i * row_n
                mv[start : start + row_n] = raw
            decoded = decode_engram_1214_mxfp8_to_bf16(
                packed,
                head_dim=info.weight_row_bytes,
                block_size=self.layout.block_size,
            )
            return decoded.reshape(*orig_shape, info.weight_row_bytes)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for _path, fd, _fsize in self._file_fds.values():
            try:
                os.close(fd)
            except OSError:
                pass
        self._file_fds.clear()

    def __enter__(self) -> EngramSafetensors1214Store:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class _MmapFileBackend:
    """Read-only ``mmap`` batch reader over arbitrary ``file_key -> (fd, file_size)`` shard files."""

    def __init__(self, file_map: dict[int, tuple[int, int]]) -> None:
        if not file_map:
            raise ValueError("file_map must be non-empty")
        self._page_size = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096
        self._mmaps: dict[int, mmap.mmap] = {}
        self._closed = False
        try:
            for file_key, (fd, file_size) in file_map.items():
                if file_size < 1:
                    raise ValueError(f"Invalid mmap file_size={file_size} for file_key={file_key}")
                mm = mmap.mmap(fd, file_size, prot=mmap.PROT_READ, flags=mmap.MAP_SHARED)
                if hasattr(mm, "madvise") and hasattr(mmap, "MADV_RANDOM"):
                    mm.madvise(mmap.MADV_RANDOM)
                self._mmaps[file_key] = mm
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

        if has_willneed:
            for file_key, _fd, off, nbytes, _dst_off in requests:
                mm = self._mmaps[file_key]
                if off < 0 or off + nbytes > len(mm):
                    raise ValueError(
                        f"mmap read out of bounds for file_key={file_key}: "
                        f"offset={off}, nbytes={nbytes}, size={len(mm)}"
                    )
                aligned_off = (off // ps) * ps
                aligned_len = (off + nbytes) - aligned_off
                mm.madvise(mmap.MADV_WILLNEED, aligned_off, aligned_len)

        for file_key, _fd, off, nbytes, dst_off in requests:
            mm = self._mmaps[file_key]
            if off < 0 or off + nbytes > len(mm):
                raise ValueError(
                    f"mmap read out of bounds for file_key={file_key}: "
                    f"offset={off}, nbytes={nbytes}, size={len(mm)}"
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


@dataclass
class _RawStagingSlotBuffers:
    host_pinned_weight: dict[int, torch.Tensor]
    host_pinned_scale: dict[int, torch.Tensor]
    device_weight: dict[int, torch.Tensor]
    device_scale: dict[int, torch.Tensor]
    layer_events: dict[int, torch.cuda.Event]
    h2d_start_event: torch.cuda.Event
    h2d_end_event: torch.cuda.Event
    in_flight: bool = False


class EngramSafetensors1214PrefetchHandle:
    """Asynchronous handle for one step's prefetched DeepSeek-V4.1-Flash-1214 Engram lookups."""

    def __init__(
        self,
        *,
        output_mode: Engram1214OutputMode,
        layer_tensors: dict[int, torch.Tensor | tuple[torch.Tensor, torch.Tensor]],
        layer_events: dict[int, torch.cuda.Event],
        device: torch.device,
        m_tokens: int,
        step_ssd_read_bytes: int,
        step_pcie_h2d_bytes: int,
        step_hits: int,
        step_misses: int,
        step_ssd_read_ms: float,
    ) -> None:
        self.output_mode = output_mode
        self.layer_tensors = layer_tensors
        self.layer_events = layer_events
        self.device = device
        self.m_tokens = m_tokens
        self.step_ssd_read_bytes = step_ssd_read_bytes
        self.step_pcie_h2d_bytes = step_pcie_h2d_bytes
        self.step_hits = step_hits
        self.step_misses = step_misses
        self.step_ssd_read_ms = step_ssd_read_ms

    def materialize_inputs(
        self,
        compute_stream: torch.cuda.Stream | None = None,
    ) -> dict[str, Any]:
        """Insert CUDA stream event waits (zero host sync) and return ``engram_l{l}_lookup`` inputs.

        - ``output_mode="bf16"``: ``{f"engram_l{l}_lookup": (m_tokens, 6144) torch.bfloat16}``
        - ``output_mode="mxfp8_raw"``: ``{f"engram_l{l}_lookup": (weight_u8, scale_u8)}`` where
          ``weight_u8`` is ``(m_tokens, 6144) uint8`` and ``scale_u8`` is ``(m_tokens, 192) uint8``.
        """
        stream = compute_stream if compute_stream is not None else torch.cuda.current_stream(self.device)
        out: dict[str, Any] = {}
        for layer, val in self.layer_tensors.items():
            stream.wait_event(self.layer_events[layer])
            out[f"engram_l{layer}_lookup"] = val
        return out

    def materialize_layer(
        self,
        layer: int,
        compute_stream: torch.cuda.Stream | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Insert CUDA stream event wait (zero host sync) for a single Engram layer."""
        if layer not in self.layer_tensors:
            raise KeyError(
                f"Layer {layer} not in EngramSafetensors1214PrefetchHandle (layers={tuple(self.layer_tensors)})"
            )
        stream = compute_stream if compute_stream is not None else torch.cuda.current_stream(self.device)
        stream.wait_event(self.layer_events[layer])
        return self.layer_tensors[layer]


class EngramSafetensors1214Prefetcher:
    """Direct Safetensors NVMe SSD -> 264B Packed DRAM LRU -> Pinned Host -> Async SM 120 H2D Feeder.

    Reads DeepSeek-V4.1-Flash-1214 Engram shards 47-48 in place with exact N-gram hashing
    (``NgramHash1214State``) and supports two explicit output modes:
    - ``"bf16"``: bit-exact MXFP8 decode to ``(m_tokens, 6144)`` ``torch.bfloat16``.
    - ``"mxfp8_raw"``: zero-float CPU path copying packed ``(weight_u8: (m_tokens, 6144),
      scale_u8: (m_tokens, 192))`` straight from SSD/LRU to GPU SM 120.
    """

    def __init__(
        self,
        store: EngramSafetensors1214Store,
        *,
        io_backend: EngramIoBackendKind = "io_uring",
        output_mode: Engram1214OutputMode = "bf16",
        dram_cache_bytes: int = 0,
        max_tokens: int = 256,
        max_batch_size: int = 16,
        max_seq_len: int = 8192,
        device: str | torch.device | None = None,
        io_queue_depth: int = 512,
        io_threads: int = 4,
        num_staging_slots: int = 2,
        io_uring_compiler: str | None = None,
        io_uring_cache_dir: str | Path | None = None,
        token_map_cache_dir: str | Path | None = _DEFAULT_CACHE_DIR,
        use_token_map_cache: bool = True,
        owns_store: bool = False,
    ) -> None:
        self._device = require_sm120_cuda_device(device)
        if store.is_closed:
            raise RuntimeError("Cannot construct EngramSafetensors1214Prefetcher on a closed store")
        if io_backend not in ("io_uring", "pread", "mmap"):
            raise ValueError(
                f"Unsupported io_backend={io_backend!r}; expected one of ('io_uring', 'pread', 'mmap')"
            )
        if output_mode not in ("bf16", "mxfp8_raw"):
            raise ValueError(
                f"Unsupported output_mode={output_mode!r}; expected one of ('bf16', 'mxfp8_raw')"
            )
        if max_tokens < 1:
            raise ValueError(f"max_tokens must be >= 1, got {max_tokens}")
        if num_staging_slots < 1:
            raise ValueError(f"num_staging_slots must be >= 1, got {num_staging_slots}")

        self._store = store
        self._layout = store.layout
        self._active_layers = store.active_layers
        self._owns_store = bool(owns_store)
        self._io_backend_kind: EngramIoBackendKind = io_backend
        self._default_output_mode: Engram1214OutputMode = output_mode
        self._max_tokens = int(max_tokens)
        self._num_staging_slots = int(num_staging_slots)

        self._hasher = NgramHash1214State(
            self._layout,
            store.tokenizer_json_path,
            max_batch_size=max_batch_size,
            max_seq_len=max_seq_len,
            cache_dir=token_map_cache_dir,
            use_cache=use_token_map_cache,
        )

        # Explicit I/O backend instantiation — zero silent fallbacks.
        self._io_backend: _IoUringBackend | _PreadBackend | _MmapFileBackend
        if io_backend == "io_uring":
            self._io_backend = _IoUringBackend(
                queue_depth=io_queue_depth,
                compiler_bin=io_uring_compiler,
                cache_dir=io_uring_cache_dir,
            )
        elif io_backend == "pread":
            self._io_backend = _PreadBackend(num_threads=io_threads)
        else:
            self._io_backend = _MmapFileBackend(store.mmap_file_map())

        # Packed 264 B/row DRAM LRU (~4.07M rows per GB).
        self._cache = EngramDramLruCache(dram_cache_bytes, self._layout.packed_row_bytes)
        self._h2d_stream = torch.cuda.Stream(device=self._device)

        self._bf16_ring: list[_StagingSlotBuffers] | None = None
        self._raw_ring: list[_RawStagingSlotBuffers] | None = None
        self._bf16_slot_cursor: int = 0
        self._raw_slot_cursor: int = 0
        self._vram_bytes: int = 0

        if self._default_output_mode == "bf16":
            self._ensure_bf16_ring()
        else:
            self._ensure_raw_ring()

        self._step_counter: int = 0
        self._pcie_h2d_bytes: int = 0
        self._ssd_read_ms_total: float = 0.0
        self._h2d_ms_total: float = 0.0
        self._closed: bool = False

    def _ensure_bf16_ring(self) -> list[_StagingSlotBuffers]:
        if self._bf16_ring is not None:
            return self._bf16_ring
        ring: list[_StagingSlotBuffers] = []
        shape = (self._max_tokens, self._layout.lookup_dim)
        with allow_compiler_frontend("engram_ssd_offload"):
            for _ in range(self._num_staging_slots):
                host_pinned: dict[int, torch.Tensor] = {}
                device_bufs: dict[int, torch.Tensor] = {}
                layer_events: dict[int, torch.cuda.Event] = {}
                for layer in self._active_layers:
                    host_pinned[layer] = torch.empty(shape, dtype=torch.bfloat16, device="cpu", pin_memory=True)
                    dev_buf = torch.empty(shape, dtype=torch.bfloat16, device=self._device)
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
        self._bf16_ring = ring
        return ring

    def _ensure_raw_ring(self) -> list[_RawStagingSlotBuffers]:
        if self._raw_ring is not None:
            return self._raw_ring
        ring: list[_RawStagingSlotBuffers] = []
        w_shape = (self._max_tokens, self._layout.lookup_dim)
        s_shape = (self._max_tokens, self._layout.scale_cols)
        with allow_compiler_frontend("engram_ssd_offload"):
            for _ in range(self._num_staging_slots):
                host_w: dict[int, torch.Tensor] = {}
                host_s: dict[int, torch.Tensor] = {}
                dev_w: dict[int, torch.Tensor] = {}
                dev_s: dict[int, torch.Tensor] = {}
                layer_events: dict[int, torch.cuda.Event] = {}
                for layer in self._active_layers:
                    host_w[layer] = torch.empty(w_shape, dtype=torch.uint8, device="cpu", pin_memory=True)
                    host_s[layer] = torch.empty(s_shape, dtype=torch.uint8, device="cpu", pin_memory=True)
                    dw = torch.empty(w_shape, dtype=torch.uint8, device=self._device)
                    ds = torch.empty(s_shape, dtype=torch.uint8, device=self._device)
                    dev_w[layer] = dw
                    dev_s[layer] = ds
                    self._vram_bytes += int(dw.numel() + ds.numel())
                    layer_events[layer] = torch.cuda.Event(enable_timing=False)
                ring.append(
                    _RawStagingSlotBuffers(
                        host_pinned_weight=host_w,
                        host_pinned_scale=host_s,
                        device_weight=dev_w,
                        device_scale=dev_s,
                        layer_events=layer_events,
                        h2d_start_event=torch.cuda.Event(enable_timing=True),
                        h2d_end_event=torch.cuda.Event(enable_timing=True),
                        in_flight=False,
                    )
                )
        self._raw_ring = ring
        return ring

    def _drain_slot_timing(
        self,
        slot_buf: _StagingSlotBuffers | _RawStagingSlotBuffers,
        *,
        force_sync: bool,
    ) -> None:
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
    def store(self) -> EngramSafetensors1214Store:
        return self._store

    @property
    def hasher(self) -> NgramHash1214State:
        return self._hasher

    @property
    def layout(self) -> Engram1214Layout:
        return self._layout

    @property
    def io_backend(self) -> EngramIoBackendKind:
        return self._io_backend_kind

    @property
    def output_mode(self) -> Engram1214OutputMode:
        return self._default_output_mode

    def reset_hash_cache(self) -> None:
        self._hasher.reset_cache()

    def prefetch_step(
        self,
        input_ids: torch.Tensor,
        *,
        start_pos: int = 0,
        token_mask: torch.Tensor | None = None,
        output_mode: Engram1214OutputMode | None = None,
    ) -> EngramSafetensors1214PrefetchHandle:
        """Hash ``input_ids`` via ``NgramHash1214State``, fetch SSD misses, update LRU, and launch async H2D."""
        if self._closed:
            raise RuntimeError("EngramSafetensors1214Prefetcher is closed")
        if self._store.is_closed:
            raise RuntimeError("Underlying EngramSafetensors1214Store is closed")
        if not isinstance(input_ids, torch.Tensor):
            raise TypeError(f"input_ids must be a torch.Tensor, got {type(input_ids).__name__}")
        if input_ids.ndim not in (1, 2):
            raise ValueError(f"input_ids must be 1D or 2D, got shape {tuple(input_ids.shape)}")
        if input_ids.numel() < 1:
            raise ValueError("input_ids must contain at least 1 token")

        with allow_compiler_frontend("engram_ssd_offload"):
            if input_ids.ndim == 1:
                ids_2d = input_ids.unsqueeze(0)
                if token_mask is not None:
                    if token_mask.ndim == 1:
                        mask_2d: torch.Tensor | None = token_mask.unsqueeze(0)
                    else:
                        mask_2d = token_mask
                else:
                    mask_2d = None
            else:
                ids_2d = input_ids
                mask_2d = token_mask

        hash_ids = self._hasher.forward(ids_2d, start_pos=start_pos, token_mask=mask_2d)
        # hash_ids shape: [B, L, n_engram_layers, n_hash_cols]
        m_tokens = int(hash_ids.shape[0]) * int(hash_ids.shape[1])
        n_cols = self._layout.n_hash_cols
        hash_ids_by_layer: dict[int, torch.Tensor] = {}
        with allow_compiler_frontend("engram_ssd_offload"):
            for layer in self._active_layers:
                li = self._layout.layer_hash_index(layer)
                hash_ids_by_layer[layer] = hash_ids[:, :, li, :].reshape(m_tokens, n_cols)
        return self.prefetch_hash_ids(hash_ids_by_layer, output_mode=output_mode)

    def prefetch_hash_ids(
        self,
        hash_ids_by_layer: dict[int, torch.Tensor],
        *,
        output_mode: Engram1214OutputMode | None = None,
    ) -> EngramSafetensors1214PrefetchHandle:
        """Fetch explicit per-layer ``(m_tokens, n_hash_cols)`` row IDs from SSD/LRU and launch async H2D."""
        if self._closed:
            raise RuntimeError("EngramSafetensors1214Prefetcher is closed")
        if self._store.is_closed:
            raise RuntimeError("Underlying EngramSafetensors1214Store is closed")

        mode: Engram1214OutputMode = output_mode if output_mode is not None else self._default_output_mode
        if mode not in ("bf16", "mxfp8_raw"):
            raise ValueError(f"Unsupported output_mode={mode!r}; expected one of ('bf16', 'mxfp8_raw')")

        layout = self._layout
        n_cols = layout.n_hash_cols
        row_n = layout.packed_row_bytes
        head_dim = layout.head_dim
        scales_per_row = layout.scales_per_row

        missing_layers = [l for l in self._active_layers if l not in hash_ids_by_layer]
        if missing_layers:
            raise KeyError(
                f"hash_ids_by_layer missing active Engram layers {missing_layers} "
                f"(active_layers={self._active_layers})"
            )

        m_tokens: int | None = None
        flat_ids_by_layer: dict[int, list[int]] = {}
        with allow_compiler_frontend("engram_ssd_offload"):
            for layer in self._active_layers:
                t = hash_ids_by_layer[layer]
                if not isinstance(t, torch.Tensor):
                    raise TypeError(f"hash_ids_by_layer[{layer}] must be a torch.Tensor")
                if t.is_floating_point() or t.is_complex() or t.dtype == torch.bool:
                    raise TypeError(f"hash_ids_by_layer[{layer}] must have an integer dtype, got {t.dtype}")
                if t.ndim not in (2, 3) or int(t.shape[-1]) != n_cols:
                    raise ValueError(
                        f"hash_ids_by_layer[{layer}] must have shape (m_tokens, {n_cols}) or "
                        f"(B, L, {n_cols}), got {tuple(t.shape)}"
                    )
                cur_m = int(t.numel()) // n_cols
                if cur_m < 1:
                    raise ValueError(f"hash_ids_by_layer[{layer}] must contain at least 1 token")
                if cur_m > self._max_tokens:
                    raise ValueError(
                        f"m_tokens={cur_m} exceeds pre-allocated max_tokens={self._max_tokens}; "
                        f"construct EngramSafetensors1214Prefetcher with larger max_tokens"
                    )
                if m_tokens is None:
                    m_tokens = cur_m
                elif cur_m != m_tokens:
                    raise ValueError(
                        f"Mismatched m_tokens across layers: layer {layer} has {cur_m}, expected {m_tokens}"
                    )
                flat_ids_by_layer[layer] = t.detach().to(device="cpu", dtype=torch.int64).reshape(-1).tolist()

        assert m_tokens is not None
        cache = self._cache
        cache_enabled = cache.max_entries > 0

        # 1. Plan DRAM hits + deduplicated SSD misses across all active layers.
        per_layer_plan: list[
            tuple[
                int,
                list[int],  # hit_pos
                list[int],  # hit_slab
                list[int],  # miss_pos
                list[int],  # miss_bidx
                list[tuple[int, int, int]],  # unique_miss_keys
                list[int],  # unique_miss_bidx
            ]
        ] = []
        io_requests: list[tuple[int, int, int, int, int]] = []
        total_miss_rows = 0
        step_hits = 0
        step_misses = 0

        for layer in self._active_layers:
            info = self._store.layer_infos[layer]
            num_emb = info.num_embeddings
            w_base = info.weight_data_offset
            s_base = info.scale_data_offset
            w_fkey = info.weight_file_key
            s_fkey = info.scale_file_key
            w_fd = info.weight_fd
            s_fd = info.scale_fd

            hit_pos: list[int] = []
            hit_slab: list[int] = []
            miss_pos: list[int] = []
            miss_bidx: list[int] = []
            uniq_keys: list[tuple[int, int, int]] = []
            uniq_bidx: list[int] = []
            seen_miss_in_step: dict[tuple[int, int, int], int] = {}

            for pos, row_id in enumerate(flat_ids_by_layer[layer]):
                if not (0 <= row_id < num_emb):
                    raise IndexError(
                        f"Engram row_id {row_id} out of range [0, {num_emb}) for layer {layer}"
                    )
                key = (layer, 0, row_id)
                if cache_enabled:
                    slab_idx = cache.lookup_slot(key)
                    if slab_idx is not None:
                        hit_pos.append(pos)
                        hit_slab.append(slab_idx)
                        step_hits += 1
                        continue
                    prev_bidx = seen_miss_in_step.get(key)
                    if prev_bidx is not None:
                        miss_pos.append(pos)
                        miss_bidx.append(prev_bidx)
                        step_hits += 1
                        continue
                    bidx = total_miss_rows
                    total_miss_rows += 1
                    seen_miss_in_step[key] = bidx
                    dst_row_off = bidx * row_n
                    io_requests.append((w_fkey, w_fd, w_base + row_id * head_dim, head_dim, dst_row_off))
                    io_requests.append(
                        (s_fkey, s_fd, s_base + row_id * scales_per_row, scales_per_row, dst_row_off + head_dim)
                    )
                    miss_pos.append(pos)
                    miss_bidx.append(bidx)
                    uniq_keys.append(key)
                    uniq_bidx.append(bidx)
                    step_misses += 1
                else:
                    bidx = total_miss_rows
                    total_miss_rows += 1
                    dst_row_off = bidx * row_n
                    io_requests.append((w_fkey, w_fd, w_base + row_id * head_dim, head_dim, dst_row_off))
                    io_requests.append(
                        (s_fkey, s_fd, s_base + row_id * scales_per_row, scales_per_row, dst_row_off + head_dim)
                    )
                    miss_pos.append(pos)
                    miss_bidx.append(bidx)
                    step_misses += 1

            per_layer_plan.append((layer, hit_pos, hit_slab, miss_pos, miss_bidx, uniq_keys, uniq_bidx))

        # 2. Issue a single batched SSD read across all weight + scale misses of all active layers.
        step_ssd_read_bytes = total_miss_rows * row_n
        miss_buf: torch.Tensor | None = None
        step_ssd_read_ms = 0.0
        if total_miss_rows > 0:
            with allow_compiler_frontend("engram_ssd_offload"):
                miss_buf = torch.empty((total_miss_rows, row_n), dtype=torch.uint8, device="cpu")
            t0 = time.perf_counter()
            self._io_backend.read_batch(io_requests, miss_buf)
            step_ssd_read_ms = (time.perf_counter() - t0) * 1000.0
            self._ssd_read_ms_total += step_ssd_read_ms

        cache.hits += step_hits
        cache.misses += step_misses
        cache.ssd_read_bytes += step_ssd_read_bytes

        # 3. Assemble packed 264B rows from DRAM slab + SSD miss_buf BEFORE LRU eviction can overwrite slab.
        total_rows_per_layer = m_tokens * n_cols
        assembled_by_layer: dict[int, torch.Tensor] = {}
        with allow_compiler_frontend("engram_ssd_offload"):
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

            # Update DRAM LRU with unique missed packed 264B rows.
            if cache_enabled and miss_buf is not None:
                for _layer, _hp, _hs, _mp, _mb, uniq_keys, uniq_bidx in per_layer_plan:
                    if uniq_keys:
                        ub_t = torch.tensor(uniq_bidx, dtype=torch.long)
                        cache.put_batch(uniq_keys, miss_buf[ub_t])

        # 4. Stage into pinned host memory and launch async H2D on dedicated CUDA copy stream.
        layer_tensors: dict[int, torch.Tensor | tuple[torch.Tensor, torch.Tensor]] = {}
        layer_events: dict[int, torch.cuda.Event] = {}
        step_pcie_h2d_bytes = 0
        self._step_counter += 1

        if mode == "bf16":
            ring = self._ensure_bf16_ring()
            slot_buf = ring[self._bf16_slot_cursor % self._num_staging_slots]
            self._bf16_slot_cursor += 1
            if slot_buf.in_flight:
                self._drain_slot_timing(slot_buf, force_sync=True)

            with allow_compiler_frontend("engram_ssd_offload"):
                for layer in self._active_layers:
                    decoded_bf16 = decode_engram_1214_mxfp8_to_bf16(
                        assembled_by_layer[layer],
                        head_dim=head_dim,
                        block_size=layout.block_size,
                    ).reshape(m_tokens, layout.lookup_dim)
                    slot_buf.host_pinned[layer][:m_tokens].copy_(decoded_bf16)

                with torch.cuda.stream(self._h2d_stream):
                    slot_buf.h2d_start_event.record(self._h2d_stream)
                    for layer in self._active_layers:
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
        else:
            # Zero-float CPU path: raw uint8 slice + copy to pinned host -> async H2D.
            raw_ring = self._ensure_raw_ring()
            raw_slot = raw_ring[self._raw_slot_cursor % self._num_staging_slots]
            self._raw_slot_cursor += 1
            if raw_slot.in_flight:
                self._drain_slot_timing(raw_slot, force_sync=True)

            with allow_compiler_frontend("engram_ssd_offload"):
                for layer in self._active_layers:
                    rows_u8 = assembled_by_layer[layer]
                    w_u8 = rows_u8[:, :head_dim].reshape(m_tokens, layout.lookup_dim)
                    s_u8 = rows_u8[:, head_dim:].reshape(m_tokens, layout.scale_cols)
                    raw_slot.host_pinned_weight[layer][:m_tokens].copy_(w_u8)
                    raw_slot.host_pinned_scale[layer][:m_tokens].copy_(s_u8)

                with torch.cuda.stream(self._h2d_stream):
                    raw_slot.h2d_start_event.record(self._h2d_stream)
                    for layer in self._active_layers:
                        hw_view = raw_slot.host_pinned_weight[layer][:m_tokens]
                        hs_view = raw_slot.host_pinned_scale[layer][:m_tokens]
                        dw_view = raw_slot.device_weight[layer][:m_tokens]
                        ds_view = raw_slot.device_scale[layer][:m_tokens]
                        dw_view.copy_(hw_view, non_blocking=True)
                        ds_view.copy_(hs_view, non_blocking=True)
                        ev = raw_slot.layer_events[layer]
                        ev.record(self._h2d_stream)
                        layer_tensors[layer] = (dw_view, ds_view)
                        layer_events[layer] = ev
                        step_pcie_h2d_bytes += int(dw_view.numel() + ds_view.numel())
                    raw_slot.h2d_end_event.record(self._h2d_stream)

            raw_slot.in_flight = True

        self._pcie_h2d_bytes += step_pcie_h2d_bytes

        return EngramSafetensors1214PrefetchHandle(
            output_mode=mode,
            layer_tensors=layer_tensors,
            layer_events=layer_events,
            device=self._device,
            m_tokens=m_tokens,
            step_ssd_read_bytes=step_ssd_read_bytes,
            step_pcie_h2d_bytes=step_pcie_h2d_bytes,
            step_hits=step_hits,
            step_misses=step_misses,
            step_ssd_read_ms=step_ssd_read_ms,
        )

    def stats(self, *, sync_h2d: bool = False) -> EngramOffloadStats:
        """Return telemetry snapshot (drains completed H2D events; never blocks unless ``sync_h2d=True``)."""
        if self._bf16_ring is not None:
            for slot_buf in self._bf16_ring:
                self._drain_slot_timing(slot_buf, force_sync=sync_h2d)
        if self._raw_ring is not None:
            for raw_slot in self._raw_ring:
                self._drain_slot_timing(raw_slot, force_sync=sync_h2d)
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
        if self._bf16_ring is not None:
            for slot_buf in self._bf16_ring:
                try:
                    self._drain_slot_timing(slot_buf, force_sync=False)
                except Exception:
                    pass
            self._bf16_ring = None
        if self._raw_ring is not None:
            for raw_slot in self._raw_ring:
                try:
                    self._drain_slot_timing(raw_slot, force_sync=False)
                except Exception:
                    pass
            self._raw_ring = None
        self._io_backend.close()
        self._cache.clear()
        if self._owns_store:
            self._store.close()

    def __enter__(self) -> EngramSafetensors1214Prefetcher:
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
    "Engram1214Layout",
    "Engram1214OutputMode",
    "EngramDramLruCache",
    "EngramIoBackendKind",
    "EngramOffloadStats",
    "EngramPrefetchHandle",
    "EngramSafetensors1214PrefetchHandle",
    "EngramSafetensors1214Prefetcher",
    "EngramSafetensors1214Store",
    "EngramSafetensorsLayerInfo",
    "EngramShardSpec",
    "EngramSsdPrefetcher",
    "EngramSsdStore",
    "EngramSsdTableWriter",
    "EngramStorageDtype",
    "NgramHash1214State",
    "build_compressed_token_map_1214",
    "build_synthetic_engram_ssd_store",
    "compute_engram_ngram_slots",
    "compute_hash_multipliers_1214",
    "decode_engram_1214_mxfp8_to_bf16",
    "find_next_prime_1214",
    "is_prime_deterministic",
    "load_engram_io_uring_lib",
    "reduce_engram_heads_int8",
    "require_sm120_cuda_device",
]
