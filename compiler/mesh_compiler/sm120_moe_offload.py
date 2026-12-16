# SPDX-License-Identifier: Apache-2.0
"""Pinned-DDR5 MoE expert offloading and bounded VRAM slot caching for CUDA SM 120.

Stores already-packed sub-4-bit MoE expert blobs (trit5, swar_tans, StreamLutCode,
NVFP4, FP8, BF16, etc.) in page-locked host RAM (pin_memory=True) with zero CPU
dequantization, stages cold misses asynchronously over PCIe via a dedicated CUDA
H2D stream + cuMemcpyHtoDAsync_v2 + per-slot CUDA events, and integrates cleanly
with ``CompiledSM120MeshGraph`` for both ``explicit_active`` and ``grouped_indirect``
MoE layouts.

Targets CUDA SM 120 exclusively; never inserts silent fallbacks.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import ctypes
import errno
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import torch

from .abi_schema import STREAM_I8_LEVELS, ScaleFmt
from .basis_gauge_types import BENT_FWHT64_BASIS, BENT_SIGN_MASK64, IDENTITY_BASIS, OrthoBasis, OrthoKind, RAD_FWHT64_BASIS
from .codec_algebra import (
    ATOM_INT2,
    ATOM_INT8,
    CodecAtom,
    CodecExpr,
    MixedRadixPack,
    OrthoWrap,
    SparseOutlierSplit,
    StreamLutCode,
)
from .codec_types import Direction, ExecCodomain, StreamRole
from .eager_guard import allow_compiler_frontend
from .sm120_nvrtc_runtime import CUDA_SUCCESS, CudaDriverBinding

MoEMode = Literal["explicit_active", "grouped_indirect"]
MoEWeightMode = Literal["mxfp4_native", "sm120_sub4"]
MoEIoBackendKind = Literal["io_uring", "pread"]
Mxfp4WeightDtypeKind = Literal["uint8", "int8", "float4_e2m1fn_x2"]
Sub4CodecKind = Literal[
    "lut3b",
    "lut2b",
    "trit5_mr2x2",
    "swar_tans_mr2x2",
    "trit5_sparse_outlier",
    "lut2b_sparse_outlier",
    "bitplane_ternary",
    "bitplane_ternary_sparse_outlier",
    "tq1_0",
    "tq1_0_sparse_outlier",
]
Layer0ProtectMode = Literal["mxfp4_native", "lut3b", "same"]
Sub4LayoutId = Literal["copacked_64x64_v1", "separate_streams_v1"]
Fwht64BasisKind = Literal["rad", "bent"]
SalienceW2ModeKind = Literal["expert_shrunk", "layer_mean"]

COPACKED_64X64_LAYOUT_ID: str = "copacked_64x64_v1"
SEPARATE_STREAMS_LAYOUT_ID: str = "separate_streams_v1"
_VALID_SUB4_LAYOUT_IDS: tuple[str, ...] = (COPACKED_64X64_LAYOUT_ID, SEPARATE_STREAMS_LAYOUT_ID)
_VALID_FWHT64_BASES: tuple[str, ...] = ("rad", "bent")
_VALID_SALIENCE_W2_MODES: tuple[str, ...] = ("expert_shrunk", "layer_mean")
DEFAULT_SALIENCE_POWER: float = 0.5
DEFAULT_SALIENCE_CLAMP: tuple[float, float] = (0.5, 2.0)
DEFAULT_SALIENCE_W2_MODE: SalienceW2ModeKind = "expert_shrunk"
DEFAULT_SALIENCE_W2_PRIOR_TOKENS: float = 256.0

_VALID_SUB4_CODECS: tuple[str, ...] = (
    "lut3b",
    "lut2b",
    "trit5_mr2x2",
    "swar_tans_mr2x2",
    "trit5_sparse_outlier",
    "lut2b_sparse_outlier",
    "bitplane_ternary",
    "bitplane_ternary_sparse_outlier",
    "tq1_0",
    "tq1_0_sparse_outlier",
)
_VALID_LAYER0_MODES: tuple[str, ...] = ("mxfp4_native", "lut3b", "same")
_TRIT5_SPARSE_SCALE_MUL: int = 16
_LUT2B_SPARSE_LEVELS: tuple[int, ...] = (-24, -8, 8, 24)
_SWAR_TANS_FREQS: tuple[int, int, int] = (8, 16, 8)
_SWAR_TANS_STATE_BITS: int = 5

_ALIGN_BYTES = 256
_EXPLICIT_PROJS: tuple[str, ...] = ("gate_proj", "up_proj", "down_proj")
_EXPLICIT_PROJ_ALIASES: dict[str, str] = {
    "gate_proj": "gate_proj",
    "gate": "gate_proj",
    "up_proj": "up_proj",
    "up": "up_proj",
    "down_proj": "down_proj",
    "down": "down_proj",
}
_GROUPED_PROJS: tuple[str, ...] = ("gate_up", "down")
_GROUPED_PROJ_ALIASES: dict[str, str] = {
    "gate_up": "gate_up",
    "gate_up_proj": "gate_up",
    "down": "down",
    "down_proj": "down",
}

_SHARED_STREAM_ROLES: frozenset[StreamRole] = frozenset({
    StreamRole.GLOBAL_SCALE,
    StreamRole.LUT,
    StreamRole.CODEBOOK,
    StreamRole.RANS_LUT,
    StreamRole.DIAG,
})
_SHARED_STREAM_SUFFIXES: tuple[str, ...] = (
    "gscale",
    "global_scale",
    "lut",
    "codebook",
    "rans_lut",
    "diag",
    "perm_indices",
    "mmse_gain",
    "res_scale",
)

_RE_EXPLICIT_DOT = re.compile(
    r"^(?:model\.)?layers\.(\d+)\.moe\.experts\.(\d+)\.(gate_proj|up_proj|down_proj|gate|up|down)\.weight$"
)
_RE_EXPLICIT_US = re.compile(
    r"^(?:model_)?layers_(\d+)_moe_experts_(\d+)_(gate_proj|up_proj|down_proj|gate|up|down)_weight$"
)
_RE_GROUPED_DOT = re.compile(
    r"^(?:model\.)?layers\.(\d+)\.moe\.experts\.(gate_up|down)\.weight$"
)
_RE_GROUPED_US = re.compile(
    r"^(?:model_)?layers_(\d+)_moe_experts_(gate_up|down)_weight$"
)


def _align_up(nbytes: int, align: int = _ALIGN_BYTES) -> int:
    n = int(nbytes)
    if n <= 0:
        return 0
    return ((n + align - 1) // align) * align


def require_sm120_cuda(device: torch.device | int | str | None = None) -> torch.device:
    """Strictly require a live CUDA SM 120 device; never fall back to CPU or older GPUs."""
    if not torch.cuda.is_available():
        raise NotImplementedError(
            "TODO: SM120 MoE RAM offloading targets CUDA SM 120 only; CUDA is unavailable on this host."
        )
    if device is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    elif isinstance(device, int):
        dev = torch.device("cuda", int(device))
    else:
        dev = torch.device(device)
    if dev.type != "cuda":
        raise NotImplementedError(
            f"TODO: SM120 MoE RAM offloading targets CUDA SM 120 only; got device {dev!r}."
        )
    dev_idx = 0 if dev.index is None else int(dev.index)
    if dev_idx < 0 or dev_idx >= torch.cuda.device_count():
        raise ValueError(f"Invalid CUDA device index {dev_idx} (device_count={torch.cuda.device_count()})")
    major, minor = torch.cuda.get_device_capability(dev_idx)
    if major < 12:
        raise NotImplementedError(
            f"TODO: SM120 MoE RAM offloading targets CUDA SM 120 (cc >= 12.0); "
            f"got compute capability {major}.{minor} on cuda:{dev_idx}."
        )
    return torch.device("cuda", dev_idx)


def parse_moe_param_name(name: str) -> tuple[MoEMode, int, int, str] | None:
    """Parse a MoE expert parameter name into ``(mode, layer, slot_or_neg1, proj)`` or ``None``."""
    for rx in (_RE_EXPLICIT_DOT, _RE_EXPLICIT_US):
        m = rx.match(name)
        if m is not None:
            return ("explicit_active", int(m.group(1)), int(m.group(2)), _EXPLICIT_PROJ_ALIASES[m.group(3)])
    for rx in (_RE_GROUPED_DOT, _RE_GROUPED_US):
        m = rx.match(name)
        if m is not None:
            return ("grouped_indirect", int(m.group(1)), -1, _GROUPED_PROJ_ALIASES[m.group(2)])
    return None


def _normalize_explicit_proj(proj: str) -> str:
    if proj not in _EXPLICIT_PROJ_ALIASES:
        raise ValueError(f"Invalid explicit_active MoE projection {proj!r}; expected one of {_EXPLICIT_PROJS}")
    return _EXPLICIT_PROJ_ALIASES[proj]


def _normalize_grouped_proj(proj: str) -> str:
    if proj not in _GROUPED_PROJ_ALIASES:
        raise ValueError(f"Invalid grouped_indirect MoE projection {proj!r}; expected one of {_GROUPED_PROJS}")
    return _GROUPED_PROJ_ALIASES[proj]


def _as_raw_u8_cpu(tensor: torch.Tensor, *, label: str) -> torch.Tensor:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{label} must be a torch.Tensor, got {type(tensor).__name__}")
    with allow_compiler_frontend("sm120_moe_offload.raw_u8"):
        t = tensor.detach()
        if t.device.type != "cpu":
            t = t.cpu()
        return t.contiguous().view(torch.uint8).reshape(-1)


def _alloc_pinned_u8(nbytes: int) -> torch.Tensor:
    n = int(nbytes)
    if n < 0:
        raise ValueError(f"Pinned host allocation size must be >= 0, got {n}")
    with allow_compiler_frontend("sm120_moe_offload.pin_alloc"):
        if n == 0:
            return torch.empty((0,), dtype=torch.uint8)
        buf = torch.empty((n,), dtype=torch.uint8, pin_memory=True)
    if not buf.is_pinned():
        raise RuntimeError(
            f"Failed to allocate {n} bytes of page-locked pinned host memory (pin_memory=True); "
            "refusing silent fallback to pageable memory."
        )
    return buf


def _is_shared_stream_name(name: str, role_by_name: Mapping[str, StreamRole]) -> bool:
    if name in role_by_name:
        return role_by_name[name] in _SHARED_STREAM_ROLES
    low = name.lower()
    return any(low == sfx or low.endswith(f"_{sfx}") for sfx in _SHARED_STREAM_SUFFIXES)


def _stream_roles_from_codec(codec: Any) -> dict[str, StreamRole]:
    if codec is None:
        return {}
    from .codec_micro_ir import lower_codec_expr
    micro = lower_codec_expr(codec, direction=Direction.DECODE, skip_fwht=False)
    return {str(sp.name): sp.role for sp in micro.inputs if not sp.is_scalar}


@dataclass(frozen=True)
class ExpertByteSpan:
    """Explicit byte span ``(offset_bytes, nbytes)`` for one logical expert slice in pinned DDR5."""

    offset_bytes: int
    nbytes: int


@dataclass(frozen=True)
class GroupedProjStreamSpec:
    """Per-stream byte layout for a ``grouped_indirect`` MoE projection (``gate_up`` or ``down``)."""

    name: str
    host_offset_bytes: int
    host_nbytes: int
    per_expert_bytes: int
    is_shared: bool
    vram_offset_bytes: int = 0
    vram_nbytes: int = 0


@dataclass(frozen=True)
class MoEOffloadStats:
    """Telemetry snapshot for ``SM120MoEOffloader``."""

    vram_budget_bytes: int
    vram_arena_bytes: int
    vram_resident_bytes: int
    host_pinned_bytes: int
    cache_hits: int
    cache_misses: int
    evictions: int
    pcie_h2d_bytes: int
    hit_rate: float
    num_vram_slots: int = 0
    num_resident_experts: int = 0
    prefetch_hits: int = 0
    prefetch_h2d_bytes: int = 0


@dataclass(frozen=True)
class _ExplicitLayerLayout:
    proj_offsets: dict[str, int]
    proj_nbytes: dict[str, int]
    slab_bytes: int
    payload_bytes: int
    stream_offsets: dict[str, tuple[tuple[str, int, int], ...]]


@dataclass(frozen=True)
class _GroupedProjRecord:
    host_blob: torch.Tensor
    num_experts: int
    stream_specs: tuple[GroupedProjStreamSpec, ...]
    expert_spans: tuple[ExpertByteSpan, ...]
    per_expert_payload_bytes: int
    shared_bytes: int
    has_stream_offsets: bool = False


def remap_tile_tasks(
    tile_tasks: torch.Tensor,
    layer: int,
    active_expert_ids: Sequence[int] | Mapping[int, int],
    *,
    slot_by_expert: Mapping[int, int] | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Deterministically map logical ``expert_id`` -> resident VRAM ``slot_id`` in ``moe_l{l}_tile_tasks``.

    Supports both 1D ``(num_tasks * 4,)`` and 2D ``(num_tasks, 4)`` ``int32`` tensors on CPU or CUDA.
    Fails closed with ``KeyError`` if any active task references an expert absent from the mapping.
    """
    if not isinstance(tile_tasks, torch.Tensor):
        raise TypeError(f"tile_tasks must be a torch.Tensor, got {type(tile_tasks).__name__}")
    if tile_tasks.dtype != torch.int32:
        raise ValueError(f"tile_tasks for layer {layer} must have dtype torch.int32, got {tile_tasks.dtype}")
    orig_shape = tuple(int(d) for d in tile_tasks.shape)
    if tile_tasks.ndim == 1:
        if (tile_tasks.numel() % 4) != 0:
            raise ValueError(f"1D tile_tasks for layer {layer} must have length divisible by 4, got {tile_tasks.numel()}")
        num_tasks = int(tile_tasks.numel()) // 4
    elif tile_tasks.ndim == 2 and int(tile_tasks.shape[1]) == 4:
        num_tasks = int(tile_tasks.shape[0])
    else:
        raise ValueError(f"tile_tasks for layer {layer} must have shape (N*4,) or (N, 4), got {orig_shape}")

    if slot_by_expert is not None:
        mapping: dict[int, int] = {int(e): int(s) for e, s in slot_by_expert.items()}
        if isinstance(active_expert_ids, Mapping):
            for e in active_expert_ids:
                if int(e) not in mapping:
                    raise KeyError(f"Layer {layer} active expert {int(e)} is not resident in VRAM cache")
        else:
            for e in active_expert_ids:
                if int(e) not in mapping:
                    raise KeyError(f"Layer {layer} active expert {int(e)} is not resident in VRAM cache")
    elif isinstance(active_expert_ids, Mapping):
        mapping = {int(e): int(s) for e, s in active_expert_ids.items()}
    else:
        mapping = {}
        next_slot = 0
        for e in active_expert_ids:
            ei = int(e)
            if ei not in mapping:
                mapping[ei] = next_slot
                next_slot += 1

    with allow_compiler_frontend("sm120_moe_offload.remap_tile_tasks"):
        tasks_cpu = tile_tasks.detach().cpu().contiguous().reshape(num_tasks, 4).clone()
        rows = tasks_cpu.tolist()
        for idx, row in enumerate(rows):
            e_id, _m_start, m_len, _col = row
            if e_id < 0 or m_len <= 0:
                continue
            if e_id not in mapping:
                raise KeyError(
                    f"moe_l{layer}_tile_tasks task {idx} references logical expert {e_id} "
                    f"which is missing from resident active experts {sorted(mapping.keys())}"
                )
            rows[idx][0] = mapping[e_id]
        remapped_cpu = torch.tensor(rows, dtype=torch.int32).reshape(orig_shape)
        if out is not None:
            if tuple(out.shape) != orig_shape or out.dtype != torch.int32:
                raise ValueError(
                    f"out buffer mismatch for layer {layer}: expected shape={orig_shape} int32, "
                    f"got shape={tuple(out.shape)} {out.dtype}"
                )
            out.copy_(remapped_cpu.to(device=out.device), non_blocking=False)
            return out
        return remapped_cpu.to(device=tile_tasks.device).contiguous()


class HostPinnedExpertStore:
    """Page-locked DDR5 store of already-packed compressed MoE expert weight blobs.

    Supports both ``explicit_active`` and ``grouped_indirect`` MoE modes with zero
    CPU dequantization and strict ``pin_memory=True`` verification.
    """

    def __init__(
        self,
        *,
        mode: MoEMode,
        device: torch.device | int | str | None = None,
    ) -> None:
        if mode not in ("explicit_active", "grouped_indirect"):
            raise ValueError(f"mode must be 'explicit_active' or 'grouped_indirect', got {mode!r}")
        self.device: torch.device = require_sm120_cuda(device)
        self.mode: MoEMode = mode
        self._closed: bool = False
        self._host_pinned_bytes: int = 0
        self._explicit_layouts: dict[int, _ExplicitLayerLayout] = {}
        self._explicit_slabs: dict[tuple[int, int], torch.Tensor] = {}
        self._explicit_experts_by_layer: dict[int, list[int]] = {}
        self._grouped_layers: dict[int, dict[str, _GroupedProjRecord]] = {}

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("HostPinnedExpertStore has been closed")

    def _require_mode(self, expected: MoEMode) -> None:
        if self.mode != expected:
            raise RuntimeError(f"Operation requires mode={expected!r}, but store has mode={self.mode!r}")

    @property
    def host_pinned_bytes(self) -> int:
        return int(self._host_pinned_bytes)

    @property
    def layers(self) -> tuple[int, ...]:
        if self.mode == "explicit_active":
            return tuple(sorted(self._explicit_layouts.keys()))
        return tuple(sorted(self._grouped_layers.keys()))

    def num_experts(self, layer: int) -> int:
        li = int(layer)
        if self.mode == "explicit_active":
            if li not in self._explicit_experts_by_layer:
                raise KeyError(f"Layer {li} not registered in HostPinnedExpertStore")
            return len(self._explicit_experts_by_layer[li])
        if li not in self._grouped_layers:
            raise KeyError(f"Layer {li} not registered in HostPinnedExpertStore")
        return self._grouped_layers[li]["gate_up"].num_experts

    def expert_ids(self, layer: int) -> tuple[int, ...]:
        li = int(layer)
        if self.mode == "explicit_active":
            if li not in self._explicit_experts_by_layer:
                raise KeyError(f"Layer {li} not registered in HostPinnedExpertStore")
            return tuple(self._explicit_experts_by_layer[li])
        return tuple(range(self.num_experts(li)))

    @property
    def total_logical_experts(self) -> int:
        if self.mode == "explicit_active":
            return len(self._explicit_slabs)
        return sum(self.num_experts(l) for l in self.layers)

    def has_expert(self, layer: int, expert_id: int) -> bool:
        li, ei = int(layer), int(expert_id)
        if self.mode == "explicit_active":
            return (li, ei) in self._explicit_slabs
        rec = self._grouped_layers.get(li)
        return rec is not None and (0 <= ei < rec["gate_up"].num_experts)

    def register_explicit_expert(
        self,
        layer: int,
        expert_id: int,
        *,
        gate_proj: torch.Tensor,
        up_proj: torch.Tensor,
        down_proj: torch.Tensor,
        stream_offsets: Mapping[str, Sequence[tuple[str, int, int]]] | None = None,
    ) -> None:
        """Store one already-packed logical expert in page-locked DDR5 for ``explicit_active``."""
        self._check_open()
        self._require_mode("explicit_active")
        li, ei = int(layer), int(expert_id)
        if li < 0 or ei < 0:
            raise ValueError(f"layer and expert_id must be >= 0, got layer={li}, expert_id={ei}")
        if (li, ei) in self._explicit_slabs:
            raise ValueError(f"Duplicate registration for explicit_active expert (layer={li}, expert_id={ei})")

        raw = {
            "gate_proj": _as_raw_u8_cpu(gate_proj, label=f"layer {li} expert {ei} gate_proj"),
            "up_proj": _as_raw_u8_cpu(up_proj, label=f"layer {li} expert {ei} up_proj"),
            "down_proj": _as_raw_u8_cpu(down_proj, label=f"layer {li} expert {ei} down_proj"),
        }
        p_nbytes = {p: int(raw[p].numel()) for p in _EXPLICIT_PROJS}
        for p, nb in p_nbytes.items():
            if nb <= 0:
                raise ValueError(f"Empty packed tensor for (layer={li}, expert_id={ei}, proj={p!r})")

        norm_so: dict[str, tuple[tuple[str, int, int], ...]] = {p: () for p in _EXPLICIT_PROJS}
        if stream_offsets is not None:
            for k_p, offs in stream_offsets.items():
                np_k = _normalize_explicit_proj(str(k_p))
                norm_so[np_k] = tuple((str(sn), int(so), int(sl)) for sn, so, sl in offs)

        off_gate = 0
        off_up = _align_up(p_nbytes["gate_proj"])
        off_down = off_up + _align_up(p_nbytes["up_proj"])
        slab_bytes = off_down + _align_up(p_nbytes["down_proj"])
        payload_bytes = sum(p_nbytes.values())

        layout = self._explicit_layouts.get(li)
        if layout is None:
            layout = _ExplicitLayerLayout(
                proj_offsets={"gate_proj": off_gate, "up_proj": off_up, "down_proj": off_down},
                proj_nbytes=p_nbytes,
                slab_bytes=slab_bytes,
                payload_bytes=payload_bytes,
                stream_offsets=norm_so,
            )
            self._explicit_layouts[li] = layout
            self._explicit_experts_by_layer[li] = []
        else:
            if layout.proj_nbytes != p_nbytes:
                raise ValueError(
                    f"Expert (layer={li}, expert_id={ei}) packed byte sizes {p_nbytes} "
                    f"do not match layer {li} layout {layout.proj_nbytes}"
                )
            if stream_offsets is not None and layout.stream_offsets != norm_so:
                raise ValueError(
                    f"Expert (layer={li}, expert_id={ei}) stream_offsets {norm_so} "
                    f"do not match layer {li} layout {layout.stream_offsets}"
                )

        slab = _alloc_pinned_u8(slab_bytes)
        with allow_compiler_frontend("sm120_moe_offload.copy_pinned"):
            slab.zero_()
            for p in _EXPLICIT_PROJS:
                o = layout.proj_offsets[p]
                nb = layout.proj_nbytes[p]
                slab[o : o + nb].copy_(raw[p])

        self._explicit_slabs[(li, ei)] = slab
        self._explicit_experts_by_layer[li].append(ei)
        self._explicit_experts_by_layer[li].sort()
        self._host_pinned_bytes += slab_bytes

    def get_expert_slab(self, layer: int, expert_id: int) -> torch.Tensor:
        self._check_open()
        self._require_mode("explicit_active")
        key = (int(layer), int(expert_id))
        if key not in self._explicit_slabs:
            raise KeyError(f"Expert (layer={key[0]}, expert_id={key[1]}) missing from HostPinnedExpertStore")
        return self._explicit_slabs[key]

    def get_expert_proj(self, layer: int, expert_id: int, proj: str) -> torch.Tensor:
        self._check_open()
        self._require_mode("explicit_active")
        li, ei = int(layer), int(expert_id)
        np_k = _normalize_explicit_proj(proj)
        slab = self.get_expert_slab(li, ei)
        layout = self._explicit_layouts[li]
        off, nb = layout.proj_offsets[np_k], layout.proj_nbytes[np_k]
        with allow_compiler_frontend("sm120_moe_offload.get_expert_proj"):
            return slab[off : off + nb]

    def explicit_proj_layout(self, layer: int) -> dict[str, tuple[int, int]]:
        self._require_mode("explicit_active")
        li = int(layer)
        if li not in self._explicit_layouts:
            raise KeyError(f"Layer {li} not registered in HostPinnedExpertStore")
        lay = self._explicit_layouts[li]
        return {p: (lay.proj_offsets[p], lay.proj_nbytes[p]) for p in _EXPLICIT_PROJS}

    def explicit_stream_offsets(self, layer: int, proj: str) -> tuple[tuple[str, int, int], ...]:
        self._require_mode("explicit_active")
        li = int(layer)
        if li not in self._explicit_layouts:
            raise KeyError(f"Layer {li} not registered in HostPinnedExpertStore")
        return self._explicit_layouts[li].stream_offsets[_normalize_explicit_proj(proj)]

    def expert_slab_bytes(self, layer: int) -> int:
        self._require_mode("explicit_active")
        li = int(layer)
        if li not in self._explicit_layouts:
            raise KeyError(f"Layer {li} not registered in HostPinnedExpertStore")
        return self._explicit_layouts[li].slab_bytes

    def expert_payload_bytes(self, layer: int) -> int:
        li = int(layer)
        if self.mode == "explicit_active":
            if li not in self._explicit_layouts:
                raise KeyError(f"Layer {li} not registered in HostPinnedExpertStore")
            return self._explicit_layouts[li].payload_bytes
        if li not in self._grouped_layers:
            raise KeyError(f"Layer {li} not registered in HostPinnedExpertStore")
        rec = self._grouped_layers[li]
        return rec["gate_up"].per_expert_payload_bytes + rec["down"].per_expert_payload_bytes

    def _build_grouped_proj_record(
        self,
        *,
        layer: int,
        proj: str,
        num_experts: int,
        tensor: torch.Tensor,
        stream_offsets: Sequence[tuple[str, int, int]],
        codec: Any,
        explicit_spans: Sequence[ExpertByteSpan | tuple[int, int]] | None,
    ) -> _GroupedProjRecord:
        raw = _as_raw_u8_cpu(tensor, label=f"layer {layer} grouped {proj}")
        total_nb = int(raw.numel())
        if total_nb <= 0:
            raise ValueError(f"Empty packed tensor for grouped layer {layer} {proj!r}")
        pinned = _alloc_pinned_u8(total_nb)
        with allow_compiler_frontend("sm120_moe_offload.copy_pinned_grouped"):
            pinned.copy_(raw)

        role_by_name = _stream_roles_from_codec(codec)
        specs: list[GroupedProjStreamSpec] = []
        if stream_offsets:
            if explicit_spans is not None:
                raise ValueError(
                    f"Layer {layer} {proj!r}: cannot pass explicit_spans together with multi-stream stream_offsets"
                )
            for sname, soff, slen in stream_offsets:
                sn, off_i, len_i = str(sname), int(soff), int(slen)
                if off_i < 0 or len_i < 0 or off_i + len_i > total_nb:
                    raise ValueError(
                        f"Layer {layer} {proj!r} stream {sn!r} [{off_i}, {off_i + len_i}) exceeds blob size {total_nb}"
                    )
                is_sh = _is_shared_stream_name(sn, role_by_name)
                if is_sh:
                    specs.append(GroupedProjStreamSpec(sn, off_i, len_i, 0, True))
                else:
                    if (len_i % num_experts) != 0:
                        raise ValueError(
                            f"Layer {layer} {proj!r} per-expert stream {sn!r} length {len_i} is not divisible "
                            f"by num_experts={num_experts}; refusing misaligned per-expert slice"
                        )
                    specs.append(GroupedProjStreamSpec(sn, off_i, len_i, len_i // num_experts, False))
            primary = next((sp for sp in specs if not sp.is_shared), None)
            if primary is None:
                raise ValueError(f"Layer {layer} {proj!r} has no per-expert streams in {stream_offsets!r}")
            spans = tuple(
                ExpertByteSpan(primary.host_offset_bytes + e * primary.per_expert_bytes, primary.per_expert_bytes)
                for e in range(num_experts)
            )
        elif explicit_spans is not None:
            if len(explicit_spans) != num_experts:
                raise ValueError(
                    f"Layer {layer} {proj!r}: expected {num_experts} spans, got {len(explicit_spans)}"
                )
            parsed_spans: list[ExpertByteSpan] = []
            for e, sp_in in enumerate(explicit_spans):
                sp_obj = sp_in if isinstance(sp_in, ExpertByteSpan) else ExpertByteSpan(int(sp_in[0]), int(sp_in[1]))
                if sp_obj.offset_bytes < 0 or sp_obj.nbytes <= 0 or sp_obj.offset_bytes + sp_obj.nbytes > total_nb:
                    raise ValueError(
                        f"Layer {layer} {proj!r} expert {e} span {sp_obj} out of bounds for blob size {total_nb}"
                    )
                parsed_spans.append(sp_obj)
            exp_nb = parsed_spans[0].nbytes
            if any(s.nbytes != exp_nb for s in parsed_spans):
                raise ValueError(
                    f"Layer {layer} {proj!r} grouped_indirect requires uniform per-expert byte size, "
                    f"got {[s.nbytes for s in parsed_spans[:8]]}"
                )
            spans = tuple(parsed_spans)
            specs.append(GroupedProjStreamSpec("data", 0, total_nb, exp_nb, False))
        else:
            if (total_nb % num_experts) != 0:
                raise ValueError(
                    f"Layer {layer} {proj!r} packed blob size {total_nb} is not divisible by num_experts={num_experts}"
                )
            exp_nb = total_nb // num_experts
            spans = tuple(ExpertByteSpan(e * exp_nb, exp_nb) for e in range(num_experts))
            specs.append(GroupedProjStreamSpec("data", 0, total_nb, exp_nb, False))

        per_exp_bytes = sum(sp.per_expert_bytes for sp in specs if not sp.is_shared)
        shared_bytes = sum(sp.host_nbytes for sp in specs if sp.is_shared)
        self._host_pinned_bytes += total_nb
        return _GroupedProjRecord(
            host_blob=pinned,
            num_experts=num_experts,
            stream_specs=tuple(specs),
            expert_spans=spans,
            per_expert_payload_bytes=per_exp_bytes,
            shared_bytes=shared_bytes,
            has_stream_offsets=bool(stream_offsets),
        )

    def register_grouped_layer(
        self,
        layer: int,
        *,
        num_experts: int,
        gate_up: torch.Tensor,
        down: torch.Tensor,
        gate_up_stream_offsets: Sequence[tuple[str, int, int]] = (),
        down_stream_offsets: Sequence[tuple[str, int, int]] = (),
        gate_up_codec: Any = None,
        down_codec: Any = None,
        gate_up_spans: Sequence[ExpertByteSpan | tuple[int, int]] | None = None,
        down_spans: Sequence[ExpertByteSpan | tuple[int, int]] | None = None,
    ) -> None:
        """Store packed ``gate_up`` and ``down`` expert pools in pinned DDR5 for ``grouped_indirect``."""
        self._check_open()
        self._require_mode("grouped_indirect")
        li, ne = int(layer), int(num_experts)
        if li < 0 or ne <= 0:
            raise ValueError(f"layer must be >= 0 and num_experts > 0, got layer={li}, num_experts={ne}")
        if li in self._grouped_layers:
            raise ValueError(f"Duplicate registration for grouped_indirect layer {li}")
        rec_gu = self._build_grouped_proj_record(
            layer=li, proj="gate_up", num_experts=ne, tensor=gate_up,
            stream_offsets=gate_up_stream_offsets, codec=gate_up_codec, explicit_spans=gate_up_spans,
        )
        rec_dn = self._build_grouped_proj_record(
            layer=li, proj="down", num_experts=ne, tensor=down,
            stream_offsets=down_stream_offsets, codec=down_codec, explicit_spans=down_spans,
        )
        self._grouped_layers[li] = {"gate_up": rec_gu, "down": rec_dn}

    def register_grouped_experts_from_per_expert(
        self,
        layer: int,
        *,
        gate_up_by_expert: Mapping[int, torch.Tensor],
        down_by_expert: Mapping[int, torch.Tensor],
        gate_up_stream_offsets: Sequence[tuple[str, int, int]] = (),
        down_stream_offsets: Sequence[tuple[str, int, int]] = (),
        gate_up_codec: Any = None,
        down_codec: Any = None,
    ) -> None:
        """Assemble a contiguous per-stream pinned DDR5 pool from individually packed expert slices."""
        self._check_open()
        self._require_mode("grouped_indirect")
        li = int(layer)
        gu_ids = sorted(int(k) for k in gate_up_by_expert.keys())
        dn_ids = sorted(int(k) for k in down_by_expert.keys())
        if not gu_ids or gu_ids != dn_ids or gu_ids != list(range(len(gu_ids))):
            raise ValueError(
                f"Layer {li} per-expert grouped registration requires contiguous expert IDs 0..E-1 "
                f"matching across gate_up and down; got gate_up={gu_ids[:8]}, down={dn_ids[:8]}"
            )
        ne = len(gu_ids)

        def _assemble(
            by_exp: Mapping[int, torch.Tensor],
            per_exp_so: Sequence[tuple[str, int, int]],
            codec: Any,
            proj: str,
        ) -> tuple[torch.Tensor, tuple[tuple[str, int, int], ...]]:
            raw_list = [_as_raw_u8_cpu(by_exp[e], label=f"layer {li} expert {e} {proj}") for e in range(ne)]
            nb0 = int(raw_list[0].numel())
            if any(int(r.numel()) != nb0 for r in raw_list):
                raise ValueError(f"Layer {li} {proj}: all experts must have identical packed byte length")
            if not per_exp_so:
                with allow_compiler_frontend("sm120_moe_offload.cat_grouped"):
                    return torch.cat(raw_list, dim=0), ()
            role_by_name = _stream_roles_from_codec(codec)
            cursor = 0
            out_so: list[tuple[str, int, int]] = []
            chunks: list[tuple[int, torch.Tensor]] = []
            with allow_compiler_frontend("sm120_moe_offload.cat_grouped_streams"):
                for sn, soff, slen in per_exp_so:
                    is_sh = _is_shared_stream_name(str(sn), role_by_name)
                    if is_sh:
                        piece = raw_list[0][int(soff) : int(soff) + int(slen)]
                    else:
                        piece = torch.cat([r[int(soff) : int(soff) + int(slen)] for r in raw_list], dim=0)
                    off_out = _align_up(cursor)
                    sz_out = int(piece.numel())
                    out_so.append((str(sn), off_out, sz_out))
                    chunks.append((off_out, piece))
                    cursor = off_out + max(_ALIGN_BYTES, _align_up(sz_out))
                assembled = torch.zeros((cursor,), dtype=torch.uint8)
                for off_out, piece in chunks:
                    if piece.numel() > 0:
                        assembled[off_out : off_out + int(piece.numel())].copy_(piece)
            return assembled, tuple(out_so)

        gu_blob, gu_so = _assemble(gate_up_by_expert, gate_up_stream_offsets, gate_up_codec, "gate_up")
        dn_blob, dn_so = _assemble(down_by_expert, down_stream_offsets, down_codec, "down")
        self.register_grouped_layer(
            li,
            num_experts=ne,
            gate_up=gu_blob,
            down=dn_blob,
            gate_up_stream_offsets=gu_so,
            down_stream_offsets=dn_so,
            gate_up_codec=gate_up_codec,
            down_codec=down_codec,
        )

    def grouped_host_blob(self, layer: int, proj: str) -> torch.Tensor:
        self._check_open()
        self._require_mode("grouped_indirect")
        li = int(layer)
        if li not in self._grouped_layers:
            raise KeyError(f"Layer {li} not registered in HostPinnedExpertStore")
        return self._grouped_layers[li][_normalize_grouped_proj(proj)].host_blob

    def grouped_stream_specs(self, layer: int, proj: str) -> tuple[GroupedProjStreamSpec, ...]:
        self._require_mode("grouped_indirect")
        li = int(layer)
        if li not in self._grouped_layers:
            raise KeyError(f"Layer {li} not registered in HostPinnedExpertStore")
        return self._grouped_layers[li][_normalize_grouped_proj(proj)].stream_specs

    def grouped_expert_spans(self, layer: int, proj: str) -> tuple[ExpertByteSpan, ...]:
        self._require_mode("grouped_indirect")
        li = int(layer)
        if li not in self._grouped_layers:
            raise KeyError(f"Layer {li} not registered in HostPinnedExpertStore")
        return self._grouped_layers[li][_normalize_grouped_proj(proj)].expert_spans

    def grouped_expert_stream_spans(
        self, layer: int, expert_id: int, proj: str,
    ) -> tuple[tuple[str, ExpertByteSpan], ...]:
        self._require_mode("grouped_indirect")
        li, ei = int(layer), int(expert_id)
        if li not in self._grouped_layers:
            raise KeyError(f"Layer {li} not registered in HostPinnedExpertStore")
        rec = self._grouped_layers[li][_normalize_grouped_proj(proj)]
        if not (0 <= ei < rec.num_experts):
            raise KeyError(f"Expert (layer={li}, expert_id={ei}) missing from HostPinnedExpertStore (num_experts={rec.num_experts})")
        if len(rec.stream_specs) == 1 and not rec.stream_specs[0].is_shared:
            return ((rec.stream_specs[0].name, rec.expert_spans[ei]),)
        return tuple(
            (sp.name, ExpertByteSpan(sp.host_offset_bytes + ei * sp.per_expert_bytes, sp.per_expert_bytes))
            for sp in rec.stream_specs
            if not sp.is_shared
        )

    def remap_tile_tasks(
        self,
        tile_tasks: torch.Tensor,
        layer: int,
        active_expert_ids: Sequence[int] | Mapping[int, int],
        *,
        slot_by_expert: Mapping[int, int] | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Validate logical expert IDs against the store and remap ``moe_l{l}_tile_tasks``."""
        self._require_mode("grouped_indirect")
        li = int(layer)
        if li not in self._grouped_layers:
            raise KeyError(f"Layer {li} not registered in HostPinnedExpertStore")
        ne = self._grouped_layers[li]["gate_up"].num_experts
        ids_to_check = active_expert_ids.keys() if isinstance(active_expert_ids, Mapping) else active_expert_ids
        for e in ids_to_check:
            ei = int(e)
            if not (0 <= ei < ne):
                raise KeyError(f"Expert (layer={li}, expert_id={ei}) missing from HostPinnedExpertStore (num_experts={ne})")
        return remap_tile_tasks(tile_tasks, li, active_expert_ids, slot_by_expert=slot_by_expert, out=out)

    @classmethod
    def from_explicit_packed_pool(
        cls,
        experts: Mapping[tuple[int, int, str], torch.Tensor] | Mapping[str, torch.Tensor],
        *,
        packed_weights: Any = None,
        device: torch.device | int | str | None = None,
    ) -> HostPinnedExpertStore:
        """Build an ``explicit_active`` pinned host store from packed expert tensors."""
        store = cls(mode="explicit_active", device=device)
        grouped: dict[tuple[int, int], dict[str, torch.Tensor]] = {}
        so_by_layer: dict[int, dict[str, tuple[tuple[str, int, int], ...]]] = {}

        if packed_weights is not None and isinstance(entries := getattr(packed_weights, "entries", None), Mapping):
            for ename, ent in entries.items():
                parsed = parse_moe_param_name(str(ename))
                if parsed is None and getattr(ent, "state_dict_key", None):
                    parsed = parse_moe_param_name(str(ent.state_dict_key))
                if parsed is not None and parsed[0] == "explicit_active":
                    _, li, _es, pj = parsed
                    so = tuple((str(n), int(o), int(s)) for n, o, s in (getattr(ent, "stream_offsets", ()) or ()))
                    if so:
                        so_by_layer.setdefault(li, {})[pj] = so

        for k, tensor in experts.items():
            if isinstance(k, tuple) and len(k) == 3:
                li, ei, pj = int(k[0]), int(k[1]), _normalize_explicit_proj(str(k[2]))
            elif isinstance(k, str):
                parsed = parse_moe_param_name(k)
                if parsed is None or parsed[0] != "explicit_active":
                    continue
                _, li, ei, pj = parsed
            else:
                raise TypeError(f"Unsupported expert key {k!r}; expected (layer, expert_id, proj) or MoE param name")
            grouped.setdefault((li, ei), {})[pj] = tensor

        if not grouped:
            raise ValueError("No explicit_active MoE experts found in provided pool")
        for (li, ei), projs in sorted(grouped.items()):
            missing = [p for p in _EXPLICIT_PROJS if p not in projs]
            if missing:
                raise KeyError(f"Explicit expert (layer={li}, expert_id={ei}) missing projections {missing}")
            store.register_explicit_expert(
                li,
                ei,
                gate_proj=projs["gate_proj"],
                up_proj=projs["up_proj"],
                down_proj=projs["down_proj"],
                stream_offsets=so_by_layer.get(li),
            )
        return store

    @classmethod
    def from_grouped_packed_bundle(
        cls,
        bundle: Any,
        *,
        num_experts_by_layer: int | Mapping[int, int],
        layers: Sequence[int] | None = None,
        weight_key_map: Mapping[str, str] | None = None,
        device: torch.device | int | str | None = None,
    ) -> HostPinnedExpertStore:
        """Build a ``grouped_indirect`` pinned host store directly from a ``PackedWeightBundle``."""
        store = cls(mode="grouped_indirect", device=device)
        pt_map: Mapping[str, torch.Tensor] = getattr(bundle, "packed_tensors", None) or {}
        ent_map: Mapping[str, Any] = getattr(bundle, "entries", None) or {}
        wkm = dict(weight_key_map or {})
        allowed_layers = {int(l) for l in layers} if layers is not None else None

        by_layer: dict[int, dict[str, tuple[torch.Tensor, tuple[tuple[str, int, int], ...], Any]]] = {}
        for ename, tensor in pt_map.items():
            parsed = parse_moe_param_name(str(ename))
            if parsed is None and ename in wkm:
                parsed = parse_moe_param_name(str(wkm[ename]))
            if parsed is None and ename in ent_map and getattr(ent_map[ename], "state_dict_key", None):
                parsed = parse_moe_param_name(str(ent_map[ename].state_dict_key))
            if parsed is None or parsed[0] != "grouped_indirect":
                continue
            _, li, _, pj = parsed
            if allowed_layers is not None and li not in allowed_layers:
                continue
            ent = ent_map.get(ename)
            so = tuple((str(n), int(o), int(s)) for n, o, s in (getattr(ent, "stream_offsets", ()) or ())) if ent is not None else ()
            ce = getattr(ent, "codec_expr", None) if ent is not None else None
            by_layer.setdefault(li, {})[pj] = (tensor, so, ce)

        if not by_layer:
            raise ValueError("No grouped_indirect MoE expert weights found in PackedWeightBundle")
        for li, projs in sorted(by_layer.items()):
            missing = [p for p in _GROUPED_PROJS if p not in projs]
            if missing:
                raise KeyError(f"Grouped MoE layer {li} missing projections {missing} in PackedWeightBundle")
            ne = int(num_experts_by_layer[li]) if isinstance(num_experts_by_layer, Mapping) else int(num_experts_by_layer)
            gu_t, gu_so, gu_ce = projs["gate_up"]
            dn_t, dn_so, dn_ce = projs["down"]
            store.register_grouped_layer(
                li,
                num_experts=ne,
                gate_up=gu_t,
                down=dn_t,
                gate_up_stream_offsets=gu_so,
                down_stream_offsets=dn_so,
                gate_up_codec=gu_ce,
                down_codec=dn_ce,
            )
        return store

    def close(self) -> None:
        self._explicit_slabs.clear()
        self._explicit_layouts.clear()
        self._explicit_experts_by_layer.clear()
        self._grouped_layers.clear()
        self._host_pinned_bytes = 0
        self._closed = True


@dataclass
class _CacheSlotState:
    slot_id: int
    scope_layer: int | None  # None for unified explicit_active pool, layer index for grouped_indirect
    local_slot: int          # == slot_id for explicit_active, 0..S_l-1 for grouped_indirect
    resident_key: tuple[int, int] | None = None
    access_count: int = 0
    last_step: int = 0
    pinned: bool = False
    is_protected: bool = False


@dataclass(frozen=True)
class _GroupedVramProjLayout:
    vram_buf: torch.Tensor
    stream_specs: tuple[GroupedProjStreamSpec, ...]
    stream_map: dict[str, tuple[int, int]]
    num_slots: int
    total_bytes: int
    shared_bytes: int


class VramExpertCache:
    """Fixed-arena bounded VRAM expert slot cache with SLRU/LFU-LRU eviction and active-step pinning.

    Pre-allocates a single contiguous CUDA ``uint8`` arena strictly within ``vram_budget_bytes``
    (zero runtime ``cudaMalloc`` churn) and fails closed if the budget cannot hold the minimum
    active working set or if a step requests more unique experts than available slots.
    """

    def __init__(
        self,
        store: HostPinnedExpertStore,
        *,
        vram_budget_bytes: int,
        top_k: int | Mapping[int, int],
        device: torch.device | int | str | None = None,
    ) -> None:
        self.device: torch.device = require_sm120_cuda(device if device is not None else store.device)
        if self.device != store.device:
            raise ValueError(f"VramExpertCache device {self.device} != store.device {store.device}")
        budget = int(vram_budget_bytes)
        if budget <= 0:
            raise ValueError(f"vram_budget_bytes must be > 0, got {budget}")
        layers = store.layers
        if not layers:
            raise ValueError("HostPinnedExpertStore has no registered MoE layers")

        self.store: HostPinnedExpertStore = store
        self.mode: MoEMode = store.mode
        self.vram_budget_bytes: int = budget
        self._top_k_by_layer: dict[int, int] = {}
        for l in layers:
            tk = int(top_k[l]) if isinstance(top_k, Mapping) else int(top_k)
            if tk <= 0:
                raise ValueError(f"top_k for layer {l} must be > 0, got {tk}")
            ne = store.num_experts(l)
            if tk > ne:
                raise ValueError(f"top_k={tk} exceeds num_experts={ne} for layer {l}")
            self._top_k_by_layer[l] = tk

        self._closed: bool = False
        self._tick: int = 0
        self._slots: list[_CacheSlotState] = []
        self._key_to_slot: dict[tuple[int, int], int] = {}
        self._explicit_slot_stride: int = 0
        self._explicit_slot_views: list[torch.Tensor] = []
        self._grouped_layer_slots: dict[int, tuple[int, ...]] = {}
        self._grouped_vram: dict[int, dict[str, _GroupedVramProjLayout]] = {}
        self._shared_vram_bytes: int = 0

        if self.mode == "explicit_active":
            self._init_explicit_arena(layers)
        else:
            self._init_grouped_arena(layers)

        if self.vram_arena_bytes > self.vram_budget_bytes:
            raise RuntimeError(
                f"Internal VRAM budget invariant violated: arena={self.vram_arena_bytes}B > budget={self.vram_budget_bytes}B"
            )

    def _init_explicit_arena(self, layers: tuple[int, ...]) -> None:
        max_slab = max(self.store.expert_slab_bytes(l) for l in layers)
        stride = _align_up(max_slab)
        min_active_slots = sum(self._top_k_by_layer[l] for l in layers)
        min_required = min_active_slots * stride
        if self.vram_budget_bytes < min_required:
            raise ValueError(
                f"vram_budget_bytes={self.vram_budget_bytes} cannot hold explicit_active minimum working set: "
                f"requires at least {min_required} bytes ({min_active_slots} active slots x {stride} B/slot)."
            )
        max_fit = self.vram_budget_bytes // stride
        num_slots = max(min_active_slots, min(max_fit, self.store.total_logical_experts))
        if num_slots * stride > self.vram_budget_bytes:
            raise ValueError(
                f"vram_budget_bytes={self.vram_budget_bytes} insufficient for {num_slots} slots x {stride} B/slot"
            )
        self._explicit_slot_stride = stride
        with allow_compiler_frontend("sm120_moe_offload.vram_arena_explicit"):
            self._arena: torch.Tensor = torch.empty((num_slots * stride,), dtype=torch.uint8, device=self.device)
            self._explicit_slot_views = [
                self._arena[s * stride : (s + 1) * stride] for s in range(num_slots)
            ]
        self._slots = [_CacheSlotState(slot_id=s, scope_layer=None, local_slot=s) for s in range(num_slots)]

    def _grouped_proj_bytes_for_slots(self, layer: int, proj: str, num_slots: int) -> int:
        specs = self.store.grouped_stream_specs(layer, proj)
        if len(specs) == 1 and not specs[0].is_shared:
            return _align_up(num_slots * specs[0].per_expert_bytes)
        cursor = 0
        for sp in specs:
            off = _align_up(cursor)
            sz = sp.host_nbytes if sp.is_shared else (num_slots * sp.per_expert_bytes)
            cursor = off + max(_ALIGN_BYTES, _align_up(sz))
        return cursor

    def _grouped_layer_bytes_for_slots(self, layer: int, num_slots: int) -> int:
        return (
            self._grouped_proj_bytes_for_slots(layer, "gate_up", num_slots)
            + self._grouped_proj_bytes_for_slots(layer, "down", num_slots)
        )

    def _init_grouped_arena(self, layers: tuple[int, ...]) -> None:
        slots_per_layer: dict[int, int] = {l: self._top_k_by_layer[l] for l in layers}
        min_required = sum(self._grouped_layer_bytes_for_slots(l, slots_per_layer[l]) for l in layers)
        if self.vram_budget_bytes < min_required:
            raise ValueError(
                f"vram_budget_bytes={self.vram_budget_bytes} cannot hold grouped_indirect minimum working set: "
                f"requires at least {min_required} bytes for active top_k={self._top_k_by_layer}."
            )
        cur_total = min_required
        while True:
            progressed = False
            for l in layers:
                if slots_per_layer[l] >= self.store.num_experts(l):
                    continue
                cur_lb = self._grouped_layer_bytes_for_slots(l, slots_per_layer[l])
                nxt_lb = self._grouped_layer_bytes_for_slots(l, slots_per_layer[l] + 1)
                delta = nxt_lb - cur_lb
                if cur_total + delta <= self.vram_budget_bytes:
                    slots_per_layer[l] += 1
                    cur_total += delta
                    progressed = True
            if not progressed:
                break

        with allow_compiler_frontend("sm120_moe_offload.vram_arena_grouped"):
            self._arena = torch.empty((cur_total,), dtype=torch.uint8, device=self.device)
            cursor = 0
            global_sid = 0
            for l in layers:
                n_s = slots_per_layer[l]
                layer_sids: list[int] = []
                for ls in range(n_s):
                    self._slots.append(_CacheSlotState(slot_id=global_sid, scope_layer=l, local_slot=ls))
                    layer_sids.append(global_sid)
                    global_sid += 1
                self._grouped_layer_slots[l] = tuple(layer_sids)
                self._grouped_vram[l] = {}
                for proj in _GROUPED_PROJS:
                    host_specs = self.store.grouped_stream_specs(l, proj)
                    host_blob = self.store.grouped_host_blob(l, proj)
                    proj_bytes = self._grouped_proj_bytes_for_slots(l, proj, n_s)
                    vbuf = self._arena[cursor : cursor + proj_bytes]
                    cursor += proj_bytes

                    vram_specs: list[GroupedProjStreamSpec] = []
                    smap: dict[str, tuple[int, int]] = {}
                    shared_b = 0
                    if len(host_specs) == 1 and not host_specs[0].is_shared:
                        sp0 = host_specs[0]
                        vnb = n_s * sp0.per_expert_bytes
                        vram_specs.append(
                            GroupedProjStreamSpec(
                                name=sp0.name,
                                host_offset_bytes=sp0.host_offset_bytes,
                                host_nbytes=sp0.host_nbytes,
                                per_expert_bytes=sp0.per_expert_bytes,
                                is_shared=False,
                                vram_offset_bytes=0,
                                vram_nbytes=vnb,
                            )
                        )
                        if self.store._grouped_layers[l][proj].has_stream_offsets:
                            smap[sp0.name] = (0, vnb)
                    else:
                        scur = 0
                        for sp in host_specs:
                            voff = _align_up(scur)
                            vnb = sp.host_nbytes if sp.is_shared else (n_s * sp.per_expert_bytes)
                            vram_specs.append(
                                GroupedProjStreamSpec(
                                    name=sp.name,
                                    host_offset_bytes=sp.host_offset_bytes,
                                    host_nbytes=sp.host_nbytes,
                                    per_expert_bytes=sp.per_expert_bytes,
                                    is_shared=sp.is_shared,
                                    vram_offset_bytes=voff,
                                    vram_nbytes=vnb,
                                )
                            )
                            smap[sp.name] = (voff, vnb)
                            if sp.is_shared and vnb > 0:
                                vbuf[voff : voff + vnb].copy_(
                                    host_blob[sp.host_offset_bytes : sp.host_offset_bytes + vnb],
                                    non_blocking=False,
                                )
                                shared_b += vnb
                            scur = voff + max(_ALIGN_BYTES, _align_up(vnb))
                    self._shared_vram_bytes += shared_b
                    self._grouped_vram[l][proj] = _GroupedVramProjLayout(
                        vram_buf=vbuf,
                        stream_specs=tuple(vram_specs),
                        stream_map=smap,
                        num_slots=n_s,
                        total_bytes=proj_bytes,
                        shared_bytes=shared_b,
                    )

    @property
    def num_vram_slots(self) -> int:
        return len(self._slots)

    @property
    def num_resident_experts(self) -> int:
        return len(self._key_to_slot)

    @property
    def vram_arena_bytes(self) -> int:
        return 0 if self._closed else int(self._arena.numel())

    @property
    def vram_resident_bytes(self) -> int:
        if self._closed:
            return 0
        total = self._shared_vram_bytes
        for (layer, _eid) in self._key_to_slot:
            total += self.store.expert_payload_bytes(layer)
        return min(total, self.vram_arena_bytes)

    def slots_for_layer(self, layer: int) -> int:
        if self.mode == "explicit_active":
            return len(self._slots)
        li = int(layer)
        if li not in self._grouped_layer_slots:
            raise KeyError(f"Layer {li} not present in VramExpertCache")
        return len(self._grouped_layer_slots[li])

    def top_k_for_layer(self, layer: int) -> int:
        li = int(layer)
        if li not in self._top_k_by_layer:
            raise KeyError(f"Layer {li} not present in VramExpertCache")
        return self._top_k_by_layer[li]

    def lookup_slot(self, layer: int, expert_id: int) -> int | None:
        sid = self._key_to_slot.get((int(layer), int(expert_id)))
        if sid is None:
            return None
        return self._slots[sid].local_slot

    def lookup_global_slot(self, layer: int, expert_id: int) -> int | None:
        return self._key_to_slot.get((int(layer), int(expert_id)))

    def require_slot(self, layer: int, expert_id: int) -> int:
        slot = self.lookup_slot(layer, expert_id)
        if slot is None:
            raise KeyError(f"Expert (layer={int(layer)}, expert_id={int(expert_id)}) is not resident in VRAM cache")
        return slot

    def resident_slot_map(self, layer: int) -> dict[int, int]:
        li = int(layer)
        out: dict[int, int] = {}
        for (l_k, e_k), g_sid in self._key_to_slot.items():
            if l_k == li:
                out[e_k] = self._slots[g_sid].local_slot
        return out

    def explicit_slot_view(self, global_slot: int) -> torch.Tensor:
        if self.mode != "explicit_active":
            raise RuntimeError("explicit_slot_view is only valid in explicit_active mode")
        return self._explicit_slot_views[int(global_slot)]

    def explicit_proj_ptr(self, global_slot: int, layer: int, proj: str) -> int:
        view = self.explicit_slot_view(global_slot)
        off, _nb = self.store.explicit_proj_layout(layer)[_normalize_explicit_proj(proj)]
        return int(view.data_ptr()) + int(off)

    def explicit_proj_view(self, global_slot: int, layer: int, proj: str) -> torch.Tensor:
        view = self.explicit_slot_view(global_slot)
        off, nb = self.store.explicit_proj_layout(layer)[_normalize_explicit_proj(proj)]
        with allow_compiler_frontend("sm120_moe_offload.explicit_proj_view"):
            return view[off : off + nb]

    def grouped_proj_layout(self, layer: int, proj: str) -> _GroupedVramProjLayout:
        if self.mode != "grouped_indirect":
            raise RuntimeError("grouped_proj_layout is only valid in grouped_indirect mode")
        li = int(layer)
        if li not in self._grouped_vram:
            raise KeyError(f"Layer {li} not present in VramExpertCache")
        return self._grouped_vram[li][_normalize_grouped_proj(proj)]

    def _scope_slot_ids(self, layer: int) -> Sequence[int]:
        if self.mode == "explicit_active":
            return range(len(self._slots))
        return self._grouped_layer_slots[int(layer)]

    def _select_victim_slot(
        self,
        layer: int,
        *,
        exclude_slots: set[int] | frozenset[int] = frozenset(),
    ) -> int:
        scope = self._scope_slot_ids(layer)
        for sid in scope:
            if sid in exclude_slots:
                continue
            st = self._slots[sid]
            if st.resident_key is None and not st.pinned:
                return sid
        best_sid = -1
        best_rank: tuple[int, int, int, int] | None = None
        for sid in scope:
            if sid in exclude_slots:
                continue
            st = self._slots[sid]
            if st.pinned:
                continue
            rank = (1 if st.is_protected else 0, st.access_count, st.last_step, sid)
            if best_rank is None or rank < best_rank:
                best_rank = rank
                best_sid = sid
        if best_sid < 0:
            raise RuntimeError(
                f"All VRAM expert cache slots for layer {layer} are pinned by the active step; "
                "cannot evict an active expert."
            )
        return best_sid

    def _try_select_victim_slot(
        self,
        layer: int,
        *,
        exclude_slots: set[int] | frozenset[int] = frozenset(),
    ) -> int | None:
        try:
            return self._select_victim_slot(layer, exclude_slots=exclude_slots)
        except RuntimeError:
            return None

    def stage_active_experts(
        self,
        active_experts_by_layer: Mapping[int, Sequence[int]],
    ) -> tuple[dict[int, tuple[int, ...]], list[tuple[int, int, int, bool, bool]]]:
        """Pin active experts, evict coldest unpinned slots on misses, and return transfer plan.

        Returns ``(local_slots_by_layer, ops)`` where each item in ``ops`` is
        ``(global_slot_id, layer, expert_id, is_miss, did_evict)``.
        """
        if self._closed:
            raise RuntimeError("VramExpertCache has been closed")
        if not active_experts_by_layer:
            raise ValueError("active_experts_by_layer must be non-empty")

        # 1. Atomic fail-closed validation BEFORE mutating any cache state.
        ordered_req: dict[int, tuple[int, ...]] = {}
        unique_keys: list[tuple[int, int]] = []
        seen_keys: set[tuple[int, int]] = set()
        for raw_l, raw_eids in sorted(active_experts_by_layer.items()):
            li = int(raw_l)
            if li not in self._top_k_by_layer:
                raise KeyError(f"Layer {li} is missing from VramExpertCache (known layers: {sorted(self._top_k_by_layer)})")
            eids = tuple(int(e) for e in raw_eids)
            if self.mode == "explicit_active" and len(eids) != self._top_k_by_layer[li]:
                raise ValueError(
                    f"Layer {li} in explicit_active mode requires exactly top_k={self._top_k_by_layer[li]} "
                    f"active experts, got {len(eids)} ({eids})"
                )
            layer_unique: set[int] = set()
            for ei in eids:
                if not self.store.has_expert(li, ei):
                    raise KeyError(
                        f"Expert (layer={li}, expert_id={ei}) is missing from both VRAM cache and pinned host store"
                    )
                layer_unique.add(ei)
                key = (li, ei)
                if key not in seen_keys:
                    seen_keys.add(key)
                    unique_keys.append(key)
            if self.mode == "grouped_indirect" and len(layer_unique) > len(self._grouped_layer_slots[li]):
                raise RuntimeError(
                    f"Layer {li} requested {len(layer_unique)} unique active experts, "
                    f"exceeding VRAM cache capacity of {len(self._grouped_layer_slots[li])} slots"
                )
            ordered_req[li] = eids

        if self.mode == "explicit_active" and len(unique_keys) > len(self._slots):
            raise RuntimeError(
                f"Active step requested {len(unique_keys)} unique experts across layers, "
                f"exceeding total VRAM cache capacity of {len(self._slots)} slots"
            )

        # 2. Unpin previous step, then immediately pin all ALREADY-RESIDENT active experts first.
        self._tick += 1
        for st in self._slots:
            st.pinned = False

        ops: list[tuple[int, int, int, bool, bool]] = []
        cold_keys: list[tuple[int, int]] = []
        for key in unique_keys:
            if (g_sid := self._key_to_slot.get(key)) is not None:
                st = self._slots[g_sid]
                st.pinned = True
                st.access_count += 1
                if st.access_count >= 2:
                    st.is_protected = True
                st.last_step = self._tick
                ops.append((g_sid, key[0], key[1], False, False))
            else:
                cold_keys.append(key)

        # 3. Allocate/evict coldest unpinned slots for cold misses.
        for li, ei in cold_keys:
            g_sid = self._select_victim_slot(li)
            st = self._slots[g_sid]
            did_evict = st.resident_key is not None
            if did_evict:
                del self._key_to_slot[st.resident_key]  # type: ignore[arg-type]
            st.resident_key = (li, ei)
            st.pinned = True
            st.access_count = 1
            st.is_protected = False
            st.last_step = self._tick
            self._key_to_slot[(li, ei)] = g_sid
            ops.append((g_sid, li, ei, True, did_evict))

        slots_by_layer: dict[int, tuple[int, ...]] = {
            li: tuple(self._slots[self._key_to_slot[(li, ei)]].local_slot for ei in eids)
            for li, eids in ordered_req.items()
        }
        return slots_by_layer, ops

    def stage_prefetch_experts(
        self,
        layer: int,
        expert_ids: Sequence[int],
        *,
        exclude_slots: set[int] | None = None,
    ) -> list[tuple[int, int, int, bool, bool]]:
        """Opportunistically stage unpinned lookahead experts without ever evicting pinned or batch-prefetched slots."""
        if self._closed:
            raise RuntimeError("VramExpertCache has been closed")
        li = int(layer)
        if li not in self._top_k_by_layer:
            raise KeyError(f"Layer {li} is missing from VramExpertCache")
        unique_eids: list[int] = []
        seen: set[int] = set()
        for raw_e in expert_ids:
            ei = int(raw_e)
            if not self.store.has_expert(li, ei):
                raise KeyError(f"Prefetch expert (layer={li}, expert_id={ei}) missing from pinned host store")
            if ei not in seen:
                seen.add(ei)
                unique_eids.append(ei)

        protected = exclude_slots if exclude_slots is not None else set()
        for ei in unique_eids:
            if (g_sid := self._key_to_slot.get((li, ei))) is not None:
                protected.add(g_sid)

        ops: list[tuple[int, int, int, bool, bool]] = []
        for ei in unique_eids:
            key = (li, ei)
            if (g_sid := self._key_to_slot.get(key)) is not None:
                ops.append((g_sid, li, ei, False, False))
                continue
            g_sid = self._try_select_victim_slot(li, exclude_slots=protected)
            if g_sid is None:
                break
            st = self._slots[g_sid]
            did_evict = st.resident_key is not None
            if did_evict:
                del self._key_to_slot[st.resident_key]  # type: ignore[arg-type]
            st.resident_key = key
            st.pinned = False
            st.access_count = 1
            st.is_protected = False
            st.last_step = self._tick
            self._key_to_slot[key] = g_sid
            protected.add(g_sid)
            ops.append((g_sid, li, ei, True, did_evict))
        return ops

    def close(self) -> None:
        if self._closed:
            return
        self._slots.clear()
        self._key_to_slot.clear()
        self._explicit_slot_views.clear()
        self._grouped_layer_slots.clear()
        self._grouped_vram.clear()
        self._shared_vram_bytes = 0
        if hasattr(self, "_arena"):
            del self._arena
        self._closed = True


class SM120MoEOffloader:
    """Async PCIe H2D expert pager and ``CompiledSM120MeshGraph`` binding controller for CUDA SM 120."""

    def __init__(
        self,
        store: HostPinnedExpertStore,
        *,
        vram_budget_bytes: int,
        top_k: int | Mapping[int, int],
        device: torch.device | int | str | None = None,
        param_name_map: Mapping[str, tuple[int, int, str]] | None = None,
    ) -> None:
        self.device: torch.device = require_sm120_cuda(device if device is not None else store.device)
        self.store: HostPinnedExpertStore = store
        self.mode: MoEMode = store.mode
        self.cache: VramExpertCache = VramExpertCache(
            store,
            vram_budget_bytes=vram_budget_bytes,
            top_k=top_k,
            device=self.device,
        )
        self._closed: bool = False
        self._has_staged_step: bool = False
        self._custom_param_map: dict[str, tuple[MoEMode, int, int, str]] = {}
        if param_name_map is not None:
            for nm, (li, slot_i, pj) in param_name_map.items():
                norm_p = _normalize_explicit_proj(pj) if self.mode == "explicit_active" else _normalize_grouped_proj(pj)
                self._custom_param_map[str(nm)] = (self.mode, int(li), int(slot_i), norm_p)

        with torch.cuda.device(self.device):
            self.h2d_stream: torch.cuda.Stream = torch.cuda.Stream(device=self.device)
            self._slot_h2d_events: list[torch.cuda.Event] = [
                torch.cuda.Event(enable_timing=False) for _ in range(self.cache.num_vram_slots)
            ]
            self._slot_h2d_ready: list[bool] = [False] * self.cache.num_vram_slots
            self._slot_compute_events: list[torch.cuda.Event] = [
                torch.cuda.Event(enable_timing=False) for _ in range(self.cache.num_vram_slots)
            ]
            self._slot_compute_pending: list[bool] = [False] * self.cache.num_vram_slots

        drv = CudaDriverBinding()
        drv.ensure_context(device=0 if self.device.index is None else int(self.device.index))
        fn = drv.lib.cuMemcpyHtoDAsync_v2
        fn.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        fn.restype = ctypes.c_int
        self._cu_memcpy_htod_async = fn

        self._active_global_slots: tuple[int, ...] = ()
        self._explicit_slot_binding: dict[tuple[int, int], int] = {}
        self._explicit_default_binding: dict[tuple[int, int], int] = {}
        if self.mode == "explicit_active":
            cur_s = 0
            for l in self.store.layers:
                for e_slot in range(self.cache.top_k_for_layer(l)):
                    self._explicit_default_binding[(l, e_slot)] = cur_s
                    cur_s += 1

        self._cache_hits: int = 0
        self._cache_misses: int = 0
        self._evictions: int = 0
        self._pcie_h2d_bytes: int = 0
        self._prefetch_hits: int = 0
        self._prefetch_h2d_bytes: int = 0

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("SM120MoEOffloader has been closed")

    def _memcpy_htod_async(self, dst_dev_ptr: int, src_host_ptr: int, nbytes: int) -> None:
        if nbytes <= 0:
            return
        rc = self._cu_memcpy_htod_async(
            int(dst_dev_ptr),
            ctypes.c_void_p(int(src_host_ptr)),
            int(nbytes),
            ctypes.c_void_p(int(self.h2d_stream.cuda_stream)),
        )
        if rc != CUDA_SUCCESS:
            raise RuntimeError(f"cuMemcpyHtoDAsync_v2 failed (CUresult={rc}, nbytes={nbytes})")

    def _transfer_expert_h2d_async(self, global_slot: int, layer: int, expert_id: int) -> int:
        """Issue async PCIe H2D DMA for one compressed expert into ``global_slot`` on ``self.h2d_stream``."""
        if self._slot_compute_pending[global_slot]:
            self.h2d_stream.wait_event(self._slot_compute_events[global_slot])
            self._slot_compute_pending[global_slot] = False

        transferred = 0
        if self.mode == "explicit_active":
            src_slab = self.store.get_expert_slab(layer, expert_id)
            dst_view = self.cache.explicit_slot_view(global_slot)
            nb = int(src_slab.numel())
            self._memcpy_htod_async(int(dst_view.data_ptr()), int(src_slab.data_ptr()), nb)
            transferred = nb
        else:
            local_slot = self.cache._slots[global_slot].local_slot
            for proj in _GROUPED_PROJS:
                host_blob = self.store.grouped_host_blob(layer, proj)
                host_base = int(host_blob.data_ptr())
                vlay = self.cache.grouped_proj_layout(layer, proj)
                vram_base = int(vlay.vram_buf.data_ptr())
                if len(vlay.stream_specs) == 1 and not vlay.stream_specs[0].is_shared:
                    span = self.store.grouped_expert_spans(layer, proj)[expert_id]
                    dst_off = local_slot * span.nbytes
                    self._memcpy_htod_async(vram_base + dst_off, host_base + span.offset_bytes, span.nbytes)
                    transferred += span.nbytes
                else:
                    for sp in vlay.stream_specs:
                        if sp.is_shared or sp.per_expert_bytes <= 0:
                            continue
                        src_off = sp.host_offset_bytes + expert_id * sp.per_expert_bytes
                        dst_off = sp.vram_offset_bytes + local_slot * sp.per_expert_bytes
                        self._memcpy_htod_async(vram_base + dst_off, host_base + src_off, sp.per_expert_bytes)
                        transferred += sp.per_expert_bytes

        self._slot_h2d_events[global_slot].record(self.h2d_stream)
        self._slot_h2d_ready[global_slot] = True
        return transferred

    def stage_step(
        self,
        active_experts_by_layer: Mapping[int, Sequence[int]],
        *,
        prefetch_experts_by_layer: Mapping[int, Sequence[int]] | None = None,
        compute_stream: torch.cuda.Stream | None = None,
    ) -> dict[int, tuple[int, ...]]:
        """Stage all active experts for the current step onto VRAM, overlapping cold misses via PCIe H2D."""
        self._check_open()
        slots_by_layer, ops = self.cache.stage_active_experts(active_experts_by_layer)

        active_gslots: list[int] = []
        with torch.cuda.device(self.device):
            for g_sid, li, ei, is_miss, did_evict in ops:
                active_gslots.append(g_sid)
                if is_miss:
                    self._cache_misses += 1
                    if did_evict:
                        self._evictions += 1
                    self._pcie_h2d_bytes += self._transfer_expert_h2d_async(g_sid, li, ei)
                else:
                    self._cache_hits += 1

        self._active_global_slots = tuple(active_gslots)
        if self.mode == "explicit_active":
            self._explicit_slot_binding.clear()
            for li, slot_ids in slots_by_layer.items():
                for e_slot, g_sid in enumerate(slot_ids):
                    self._explicit_slot_binding[(li, e_slot)] = g_sid
        self._has_staged_step = True

        target_stream = compute_stream if compute_stream is not None else torch.cuda.current_stream(self.device)
        self.wait_on_stream(target_stream)

        if prefetch_experts_by_layer is not None:
            prefetch_protected: set[int] = set()
            for li, eids in sorted(prefetch_experts_by_layer.items()):
                self.prefetch_experts(int(li), eids, _exclude_slots=prefetch_protected)

        return slots_by_layer

    def prefetch_experts(
        self,
        layer: int,
        expert_ids: Sequence[int],
        *,
        _exclude_slots: set[int] | None = None,
    ) -> tuple[int, ...]:
        """Issue non-blocking lookahead PCIe H2D copies onto ``self.h2d_stream`` for upcoming experts."""
        self._check_open()
        ops = self.cache.stage_prefetch_experts(layer, expert_ids, exclude_slots=_exclude_slots)
        landed: list[int] = []
        with torch.cuda.device(self.device):
            for g_sid, li, ei, is_miss, did_evict in ops:
                landed.append(self.cache._slots[g_sid].local_slot)
                if is_miss:
                    if did_evict:
                        self._evictions += 1
                    nb = self._transfer_expert_h2d_async(g_sid, li, ei)
                    self._pcie_h2d_bytes += nb
                    self._prefetch_h2d_bytes += nb
                else:
                    self._prefetch_hits += 1
        return tuple(landed)

    def wait_on_stream(self, compute_stream: torch.cuda.Stream | None = None) -> None:
        """Insert GPU-side ``wait_event`` on ``compute_stream`` for all active H2D transfers (zero host stall)."""
        self._check_open()
        if not self._has_staged_step:
            raise RuntimeError(
                "SM120MoEOffloader.stage_step() must be called before executing CompiledSM120MeshGraph."
            )
        st = compute_stream if compute_stream is not None else torch.cuda.current_stream(self.device)
        with torch.cuda.device(self.device):
            for g_sid in self._active_global_slots:
                if self._slot_h2d_ready[g_sid]:
                    st.wait_event(self._slot_h2d_events[g_sid])

    def mark_compute_submitted(self, compute_stream: torch.cuda.Stream | None = None) -> None:
        """Record GPU-side completion events on ``compute_stream`` to prevent WAR clobbering on future evictions."""
        self._check_open()
        st = compute_stream if compute_stream is not None else torch.cuda.current_stream(self.device)
        with torch.cuda.device(self.device):
            for g_sid in self._active_global_slots:
                self._slot_compute_events[g_sid].record(st)
                self._slot_compute_pending[g_sid] = True

    def remap_tile_tasks(
        self,
        tile_tasks: torch.Tensor,
        layer: int,
        active_expert_ids: Sequence[int] | None = None,
        *,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Remap logical expert IDs in ``moe_l{l}_tile_tasks`` to resident VRAM slot IDs."""
        self._check_open()
        if self.mode != "grouped_indirect":
            raise RuntimeError("remap_tile_tasks is only valid in grouped_indirect mode")
        li = int(layer)
        res_map = self.cache.resident_slot_map(li)
        eff_active = tuple(int(e) for e in active_expert_ids) if active_expert_ids is not None else tuple(res_map.keys())
        return self.store.remap_tile_tasks(
            tile_tasks,
            li,
            eff_active,
            slot_by_expert=res_map,
            out=out,
        )

    def _resolve_param(self, param_name: str) -> tuple[MoEMode, int, int, str] | None:
        if param_name in self._custom_param_map:
            return self._custom_param_map[param_name]
        parsed = parse_moe_param_name(param_name)
        if parsed is None or parsed[0] != self.mode:
            return None
        mode, li, slot_i, pj = parsed
        if li not in self.store.layers:
            return None
        if mode == "explicit_active" and not (0 <= slot_i < self.cache.top_k_for_layer(li)):
            return None
        return (mode, li, slot_i, pj)

    def owns_param(self, param_name: str) -> bool:
        """Return ``True`` iff ``param_name`` is a MoE expert weight managed by this offloader."""
        return self._resolve_param(param_name) is not None

    def param_device_ptr(self, param_name: str, *, allow_initial: bool = False) -> int:
        """Return the current CUDA device pointer for an offloader-owned graph parameter."""
        self._check_open()
        resolved = self._resolve_param(param_name)
        if resolved is None:
            raise KeyError(f"Parameter {param_name!r} is not owned by SM120MoEOffloader")
        mode, li, slot_i, pj = resolved
        if mode == "grouped_indirect":
            return int(self.cache.grouped_proj_layout(li, pj).vram_buf.data_ptr())
        key = (li, slot_i)
        if key in self._explicit_slot_binding:
            g_sid = self._explicit_slot_binding[key]
        elif allow_initial and key in self._explicit_default_binding:
            g_sid = self._explicit_default_binding[key]
        else:
            raise RuntimeError(
                f"Explicit MoE parameter {param_name!r} (layer={li}, slot={slot_i}) was not staged; "
                "call stage_step() with all active graph MoE layers before execution."
            )
        return self.cache.explicit_proj_ptr(g_sid, li, pj)

    def param_vram_nbytes(self, param_name: str) -> int:
        resolved = self._resolve_param(param_name)
        if resolved is None:
            raise KeyError(f"Parameter {param_name!r} is not owned by SM120MoEOffloader")
        mode, li, _slot_i, pj = resolved
        if mode == "grouped_indirect":
            return self.cache.grouped_proj_layout(li, pj).total_bytes
        return self.store.explicit_proj_layout(li)[pj][1]

    def param_slot_view(self, param_name: str) -> torch.Tensor:
        """Return a zero-copy ``uint8`` view inside the bounded VRAM arena for ``param_name``."""
        self._check_open()
        resolved = self._resolve_param(param_name)
        if resolved is None:
            raise KeyError(f"Parameter {param_name!r} is not owned by SM120MoEOffloader")
        mode, li, slot_i, pj = resolved
        if mode == "grouped_indirect":
            return self.cache.grouped_proj_layout(li, pj).vram_buf
        g_sid = self._explicit_slot_binding.get((li, slot_i), self._explicit_default_binding[(li, slot_i)])
        return self.cache.explicit_proj_view(g_sid, li, pj)

    def param_stream_map(self, param_name: str) -> dict[str, tuple[int, int]]:
        """Return ``{stream_name: (vram_offset_bytes, vram_nbytes)}`` inside the VRAM buffer."""
        resolved = self._resolve_param(param_name)
        if resolved is None:
            raise KeyError(f"Parameter {param_name!r} is not owned by SM120MoEOffloader")
        mode, li, _slot_i, pj = resolved
        if mode == "grouped_indirect":
            return dict(self.cache.grouped_proj_layout(li, pj).stream_map)
        offs = self.store.explicit_stream_offsets(li, pj)
        return {sn: (so, sl) for sn, so, sl in offs}

    def param_vram_num_experts(self, param_name: str) -> int | None:
        resolved = self._resolve_param(param_name)
        if resolved is None:
            raise KeyError(f"Parameter {param_name!r} is not owned by SM120MoEOffloader")
        mode, li, _slot_i, pj = resolved
        if mode == "grouped_indirect":
            return self.cache.grouped_proj_layout(li, pj).num_slots
        return None

    def stats(self) -> MoEOffloadStats:
        total_req = self._cache_hits + self._cache_misses
        hit_rate = (float(self._cache_hits) / float(total_req)) if total_req > 0 else 0.0
        return MoEOffloadStats(
            vram_budget_bytes=self.cache.vram_budget_bytes,
            vram_arena_bytes=self.cache.vram_arena_bytes,
            vram_resident_bytes=self.cache.vram_resident_bytes,
            host_pinned_bytes=self.store.host_pinned_bytes,
            cache_hits=self._cache_hits,
            cache_misses=self._cache_misses,
            evictions=self._evictions,
            pcie_h2d_bytes=self._pcie_h2d_bytes,
            hit_rate=hit_rate,
            num_vram_slots=self.cache.num_vram_slots,
            num_resident_experts=self.cache.num_resident_experts,
            prefetch_hits=self._prefetch_hits,
            prefetch_h2d_bytes=self._prefetch_h2d_bytes,
        )

    def reset_stats(self) -> None:
        self._cache_hits = 0
        self._cache_misses = 0
        self._evictions = 0
        self._pcie_h2d_bytes = 0
        self._prefetch_hits = 0
        self._prefetch_h2d_bytes = 0

    def close(self) -> None:
        if self._closed:
            return
        with torch.cuda.device(self.device):
            self.h2d_stream.synchronize()
        self._slot_h2d_events.clear()
        self._slot_h2d_ready.clear()
        self._slot_compute_events.clear()
        self._slot_compute_pending.clear()
        self._active_global_slots = ()
        self._explicit_slot_binding.clear()
        self._explicit_default_binding.clear()
        self.cache.close()
        self._closed = True


_E8M0_DTYPE: torch.dtype | None = getattr(torch, "float8_e8m0fnu", None)
_FP4_X2_DTYPE: torch.dtype | None = getattr(torch, "float4_e2m1fn_x2", None)
_FP4_E2M1_LUT_VALS: tuple[float, ...] = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)
_RE_1214_EXPERT_TENSOR = re.compile(
    r"^layers\.(\d+)\.ffn\.experts\.(\d+)\.(w1|w3|w2)\.(weight|scale)$"
)
_RE_1214_MTP_EXPERT_TENSOR = re.compile(
    r"^mtp\.(\d+)\.ffn\.experts\.(\d+)\.(w1|w3|w2)\.(weight|scale)$"
)
_EXPERT_1214_TENSOR_FIELDS: tuple[str, ...] = (
    "w1.weight",
    "w1.scale",
    "w3.weight",
    "w3.scale",
    "w2.weight",
    "w2.scale",
)
_EXPERT_1214_PROJS: tuple[str, ...] = ("w1", "w3", "w2")
_AOT_SUB4_MAGIC: bytes = b"M1214S4\x00"
_AOT_SUB4_VERSION: int = 1
# 64-byte header: magic(8s), version(I), layer(I), expert_id(Q), slot_bytes(Q),
# codec_digest(16s), w1_nbytes(I), w2_nbytes(I), pad(8x)
_AOT_SUB4_HEADER_STRUCT = struct.Struct("<8sIIQQ16sII8x")
assert _AOT_SUB4_HEADER_STRUCT.size == 64

DEFAULT_AOT_CACHE_DIR: Path = Path("/mnt/data/deepseek_v41_aot_sub4")
_AOT_PAGE_ALIGN: int = 4096
_AOT_FLAT_MAGIC: bytes = b"M1214FB\x00"
_AOT_FLAT_VERSION: int = 2
_AOT_FLAT_FORMAT: str = "sm120_aot_flat_v2"
_AOT_FLAT_KIND_MAIN: int = 0
_AOT_FLAT_KIND_MTP: int = 1
_AOT_FLAT_WM_MXFP4: int = 0
_AOT_FLAT_WM_SUB4: int = 1
# 68-byte prefix inside a 4096-byte page-aligned file header:
# magic(8s), version(I), kind(I), layer_id(I), num_experts(I), weight_mode_code(I),
# slot_bytes(Q), record_stride_bytes(Q), data_offset_bytes(Q), codec_digest(16s)
_AOT_FLAT_HDR_STRUCT = struct.Struct("<8sIIIIIQQQ16s")
assert _AOT_FLAT_HDR_STRUCT.size == 68


def _pread_exact_fd(fd: int, nbytes: int, offset: int, path: Path) -> bytes:
    out = bytearray()
    rem = int(nbytes)
    cur = int(offset)
    while rem > 0:
        chunk = os.pread(fd, rem, cur)
        if not chunk:
            raise ValueError(
                f"Truncated read from {path} at offset {cur}: expected {nbytes} bytes, got {len(out)}"
            )
        out.extend(chunk)
        cur += len(chunk)
        rem -= len(chunk)
    return bytes(out)


def decode_mxfp4_tensor(
    weight: torch.Tensor,
    scale_e8m0: torch.Tensor,
    *,
    block_size: int = 32,
    out_dtype: torch.dtype = torch.float32,
    lut_f32: torch.Tensor | None = None,
) -> torch.Tensor:
    """Bit-exact MXFP4 (E2M1 two-nibbles-per-byte + UE8M0 block-32 scale) decoder matching 1214."""
    if weight.ndim != 2:
        raise ValueError(f"decode_mxfp4_tensor expects 2D weight [N, K//2], got {tuple(weight.shape)}")
    valid_dtypes: tuple[torch.dtype, ...] = (torch.uint8, torch.int8) + (
        (_FP4_X2_DTYPE,) if _FP4_X2_DTYPE is not None else ()
    )
    if weight.dtype not in valid_dtypes:
        raise TypeError(f"decode_mxfp4_tensor expects uint8/int8/float4_e2m1fn_x2, got {weight.dtype}")
    if block_size <= 0 or (block_size % 2) != 0:
        raise ValueError(f"block_size must be a positive even integer, got {block_size}")
    n_rows, packed_k = int(weight.shape[0]), int(weight.shape[1])
    k_cols = packed_k * 2
    if (k_cols % block_size) != 0:
        raise ValueError(f"Unpacked K={k_cols} must be divisible by block_size={block_size}")
    exp_scale_shape = (n_rows, k_cols // block_size)
    if tuple(int(d) for d in scale_e8m0.shape) != exp_scale_shape:
        raise ValueError(
            f"MXFP4 scale shape mismatch: expected {exp_scale_shape} for weight {tuple(weight.shape)}, "
            f"got {tuple(scale_e8m0.shape)}"
        )

    with allow_compiler_frontend("sm120_moe_offload.decode_mxfp4"):
        u8 = weight.contiguous().view(torch.uint8)
        low = (u8 & 0x0F).to(torch.long)
        high = ((u8 >> 4) & 0x0F).to(torch.long)
        lut = (
            lut_f32
            if (lut_f32 is not None and lut_f32.device == u8.device and lut_f32.dtype == torch.float32)
            else torch.tensor(_FP4_E2M1_LUT_VALS, dtype=torch.float32, device=u8.device)
        )
        unpacked = torch.stack((lut[low], lut[high]), dim=-1).reshape(n_rows, k_cols // block_size, block_size)
        if _E8M0_DTYPE is not None and scale_e8m0.dtype == _E8M0_DTYPE:
            scale_f32 = scale_e8m0.to(device=u8.device, dtype=torch.float32)
        elif scale_e8m0.dtype in (torch.uint8, torch.int8):
            su8 = scale_e8m0.to(device=u8.device).contiguous().view(torch.uint8)
            if _E8M0_DTYPE is not None:
                scale_f32 = su8.view(_E8M0_DTYPE).to(torch.float32)
            else:
                exp = su8.to(torch.int32)
                scale_f32 = (exp << 23).view(torch.float32)
                scale_f32 = torch.where(exp == 0, torch.full_like(scale_f32, float(2.0**-127)), scale_f32)
                scale_f32 = torch.where(exp == 255, torch.full_like(scale_f32, float("nan")), scale_f32)
        else:
            raise TypeError(f"Unsupported E8M0 scale dtype: {scale_e8m0.dtype}")
        decoded = (unpacked * scale_f32.unsqueeze(-1)).reshape(n_rows, k_cols)
        return decoded.to(dtype=out_dtype).contiguous()


_MASK64 = (1 << 64) - 1
_FWHT64_MAT_CACHE: dict[tuple[int, int, bool], torch.Tensor] = {}
_SWAR_TANS_TABLE_CACHE: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_POW3_5_CACHE: dict[int, torch.Tensor] = {}
_POW3_5_DESC_CACHE: dict[int, torch.Tensor] = {}
_BIT8_WEIGHTS_CACHE: dict[int, torch.Tensor] = {}
_LUT2B_SPARSE_CACHE: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_STREAM_LUT_CACHE: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, float]] = {}
_LLOYD_MAX_LUT_I8: dict[int, tuple[int, ...]] = {
    2: (-3, -1, 1, 3),
    3: (-12, -8, -4, -1, 1, 4, 8, 12),
}
_LLOYD_MAX_OUTER_SIGMA: dict[int, float] = {2: 1.5104, 3: 2.1520}


def _dev_cache_key(device: torch.device) -> int:
    return int(0 if device.index is None else device.index) if device.type == "cuda" else -1


def _get_fwht64_matrix(device: torch.device, rad_sign_mask: int, *, inverse: bool = False) -> torch.Tensor:
    m64 = int(rad_sign_mask) & _MASK64
    key = (_dev_cache_key(device), m64, bool(inverse))
    cached = _FWHT64_MAT_CACHE.get(key)
    if cached is not None and cached.device == device:
        return cached
    with allow_compiler_frontend("sm120_moe_offload.fwht64_mat"):
        idx = torch.arange(64, dtype=torch.int64)
        bits = idx.unsqueeze(1) & idx.unsqueeze(0)
        pop = torch.zeros_like(bits)
        for b in range(6):
            pop = pop + ((bits >> b) & 1)
        h64 = torch.where((pop & 1) == 0, 0.125, -0.125).to(torch.float32)
        if m64:
            signs = torch.tensor(
                [-1.0 if ((m64 >> j) & 1) else 1.0 for j in range(64)],
                dtype=torch.float32,
            )
            mat = (h64 * signs.unsqueeze(0)) if inverse else (signs.unsqueeze(1) * h64)
        else:
            mat = h64
        mat_dev = mat.to(device=device, dtype=torch.float32).contiguous()
    _FWHT64_MAT_CACHE[key] = mat_dev
    return mat_dev


def fwht64_rademacher_gpu(
    x: torch.Tensor,
    *,
    rad_sign_mask: int = int(RAD_FWHT64_BASIS.rad_sign_mask),
    inverse: bool = False,
    mat: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fast vectorized GPU orthonormal 64-element Rademacher Walsh-Hadamard transform along dim -1."""
    if x.ndim < 1:
        raise ValueError(f"fwht64_rademacher_gpu requires ndim >= 1, got shape {tuple(x.shape)}")
    k = int(x.shape[-1])
    if k <= 0 or (k % 64) != 0:
        raise ValueError(f"fwht64_rademacher_gpu requires last dim divisible by 64, got {k}")
    with allow_compiler_frontend("sm120_moe_offload.fwht64"):
        m = (
            mat
            if (mat is not None and mat.device == x.device and mat.dtype == torch.float32 and tuple(mat.shape) == (64, 64))
            else _get_fwht64_matrix(x.device, rad_sign_mask, inverse=inverse)
        )
        y = torch.matmul(x.to(torch.float32).reshape(-1, 64), m)
        return y.reshape(x.shape).contiguous()


def _get_pow3_5_gpu(device: torch.device) -> torch.Tensor:
    key = _dev_cache_key(device)
    cached = _POW3_5_CACHE.get(key)
    if cached is not None and cached.device == device:
        return cached
    with allow_compiler_frontend("sm120_moe_offload.pow3"):
        t = torch.tensor([1, 3, 9, 27, 81], dtype=torch.int32, device=device)
    _POW3_5_CACHE[key] = t
    return t


def _get_pow3_5_desc_gpu(device: torch.device) -> torch.Tensor:
    key = _dev_cache_key(device)
    cached = _POW3_5_DESC_CACHE.get(key)
    if cached is not None and cached.device == device:
        return cached
    with allow_compiler_frontend("sm120_moe_offload.pow3_desc"):
        t = torch.tensor([81, 27, 9, 3, 1], dtype=torch.int32, device=device)
    _POW3_5_DESC_CACHE[key] = t
    return t


def _get_bit8_weights_gpu(device: torch.device) -> torch.Tensor:
    key = _dev_cache_key(device)
    cached = _BIT8_WEIGHTS_CACHE.get(key)
    if cached is not None and cached.device == device:
        return cached
    with allow_compiler_frontend("sm120_moe_offload.bit8_weights"):
        t = torch.tensor([1, 2, 4, 8, 16, 32, 64, 128], dtype=torch.int32, device=device)
    _BIT8_WEIGHTS_CACHE[key] = t
    return t


def _get_swar_tans_gpu_tables(
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    key = _dev_cache_key(device)
    cached = _SWAR_TANS_TABLE_CACHE.get(key)
    if cached is not None and cached[0].device == device:
        return cached
    from .codec_micro_ir import build_swar_tans_table

    lut_vals, slots_by_sym = build_swar_tans_table(_SWAR_TANS_FREQS, _SWAR_TANS_STATE_BITS)
    L = 1 << _SWAR_TANS_STATE_BITS
    nb_list: list[int] = []
    mask_list: list[int] = []
    next_x_rows: list[list[int]] = []
    for s, f_s in enumerate(_SWAR_TANS_FREQS):
        nb_s = 0
        while (L >> nb_s) >= 2 * f_s:
            nb_s += 1
        nb_list.append(nb_s)
        mask_list.append((1 << nb_s) - 1)
        row: list[int] = []
        for x_off in range(L):
            x_val = L + x_off
            z = x_val >> nb_s
            if not (f_s <= z < 2 * f_s):
                raise AssertionError(f"SWAR-tANS table build invariant failed: s={s}, x={x_val}, z={z}, f={f_s}")
            row.append(L + int(slots_by_sym[s][z - f_s]))
        next_x_rows.append(row)
    with allow_compiler_frontend("sm120_moe_offload.swar_tans_tbl"):
        nb_t = torch.tensor(nb_list, dtype=torch.int64, device=device)
        mask_t = torch.tensor(mask_list, dtype=torch.int64, device=device)
        next_x_t = torch.tensor(next_x_rows, dtype=torch.int64, device=device)
        lut_i32 = torch.tensor(lut_vals, dtype=torch.int64, device=device).to(torch.int32).contiguous()
    res = (nb_t, mask_t, next_x_t, lut_i32)
    _SWAR_TANS_TABLE_CACHE[key] = res
    return res


def _get_lut2b_sparse_gpu(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = _dev_cache_key(device)
    cached = _LUT2B_SPARSE_CACHE.get(key)
    if cached is not None and cached[0].device == device:
        return cached
    with allow_compiler_frontend("sm120_moe_offload.lut2b_sp"):
        lut_i8 = torch.tensor(_LUT2B_SPARSE_LEVELS, dtype=torch.int8, device=device)
        lut_f32 = lut_i8.to(torch.float32)
        mids_f32 = (0.5 * (lut_f32[1:] + lut_f32[:-1])).contiguous()
    res = (lut_i8, lut_f32, mids_f32)
    _LUT2B_SPARSE_CACHE[key] = res
    return res


def _get_stream_lut_gpu(
    device: torch.device,
    bits: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, float]:
    b = int(bits)
    if b not in _LLOYD_MAX_LUT_I8:
        raise ValueError(f"Unsupported StreamLut bits={bits}; expected one of {sorted(_LLOYD_MAX_LUT_I8)}")
    key = (_dev_cache_key(device), b)
    cached = _STREAM_LUT_CACHE.get(key)
    if cached is not None and cached[0].device == device:
        return cached
    levels = _LLOYD_MAX_LUT_I8[b]
    max_lvl = float(max(abs(x) for x in levels))
    outer_sigma = float(_LLOYD_MAX_OUTER_SIGMA[b])
    with allow_compiler_frontend("sm120_moe_offload.stream_lut"):
        lut_i8 = torch.tensor(levels, dtype=torch.int8, device=device)
        lut_f32 = lut_i8.to(torch.float32)
        mids_f32 = (0.5 * (lut_f32[1:] + lut_f32[:-1])).contiguous()
    res = (lut_i8, lut_f32, mids_f32, max_lvl, outer_sigma)
    _STREAM_LUT_CACHE[key] = res
    return res


def normalize_fwht64_basis(fwht64_basis: str | None) -> Fwht64BasisKind:
    key = "rad" if fwht64_basis is None else str(fwht64_basis).strip().lower()
    if key not in _VALID_FWHT64_BASES:
        raise ValueError(f"Unsupported fwht64_basis={fwht64_basis!r}; expected one of {_VALID_FWHT64_BASES}")
    return key  # type: ignore[return-value]


def resolve_fwht64_basis(fwht64_basis: str | None = "rad") -> OrthoBasis:
    return BENT_FWHT64_BASIS if normalize_fwht64_basis(fwht64_basis) == "bent" else RAD_FWHT64_BASIS


def extract_codec_fwht64_mask(expr: CodecExpr) -> int:
    _, ortho_steps = _unwrap_ortho_chain(expr)
    return (int(ortho_steps[0][0]) & _MASK64) if ortho_steps else 0


def normalize_salience_w2_mode(w2_mode: str | None) -> SalienceW2ModeKind:
    key = DEFAULT_SALIENCE_W2_MODE if w2_mode is None else str(w2_mode).strip().lower()
    if key not in _VALID_SALIENCE_W2_MODES:
        raise ValueError(f"Unsupported salience w2_mode={w2_mode!r}; expected one of {_VALID_SALIENCE_W2_MODES}")
    return key  # type: ignore[return-value]


def parse_salience_clamp(
    raw: str | Sequence[float] | None,
) -> tuple[float, float]:
    if raw is None:
        return DEFAULT_SALIENCE_CLAMP
    if isinstance(raw, str):
        parts = [p.strip() for p in raw.split(",") if p.strip()]
        if len(parts) != 2:
            raise ValueError(f"salience_clamp string must be 'min,max', got {raw!r}")
        v_min, v_max = float(parts[0]), float(parts[1])
    else:
        vals = list(raw)
        if len(vals) != 2:
            raise ValueError(f"salience_clamp must have 2 elements (min, max), got {raw!r}")
        v_min, v_max = float(vals[0]), float(vals[1])
    if not (math.isfinite(v_min) and math.isfinite(v_max) and 0.0 < v_min <= v_max):
        raise ValueError(f"salience_clamp requires 0 < min <= max finite, got {(v_min, v_max)!r}")
    return (v_min, v_max)


def _prepare_salience_blk64(
    salience_d: torch.Tensor | None,
    n: int,
    nb: int,
    device: torch.device,
    *,
    salience_power: float = DEFAULT_SALIENCE_POWER,
    salience_clamp: tuple[float, float] = DEFAULT_SALIENCE_CLAMP,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Validate and reshape post-transform RMS activation salience ``d_j`` to ``(1|N, nb, 64)``.

    Returns ``(d_blk, v_blk)`` where ``d_blk >= 1e-6``, ``v_raw = d_blk^(2 * salience_power)``,
    normalized per 64-element block, clamped to ``salience_clamp``, and re-normalized so
    ``mean(v_blk) == 1.0``, or ``(None, None)`` when ``salience_d is None``.
    """
    if salience_d is None:
        return None, None
    if not isinstance(salience_d, torch.Tensor):
        raise TypeError(f"salience_d must be a torch.Tensor or None, got {type(salience_d).__name__}")
    sp = float(salience_power)
    if not (math.isfinite(sp) and sp >= 0.0):
        raise ValueError(f"salience_power must be finite and >= 0, got {salience_power!r}")
    v_min, v_max = parse_salience_clamp(salience_clamp)
    k = nb * 64
    sh = tuple(int(s) for s in salience_d.shape)
    if sh == (k,):
        d_raw = salience_d.reshape(1, nb, 64)
    elif sh == (nb, 64):
        d_raw = salience_d.reshape(1, nb, 64)
    elif sh == (n, k):
        d_raw = salience_d.reshape(n, nb, 64)
    elif sh == (n, nb, 64):
        d_raw = salience_d
    else:
        raise ValueError(
            f"salience_d shape mismatch for weight shape {(n, k)}: got {sh}, "
            f"expected {(k,)}, {(nb, 64)}, {(n, k)}, or {(n, nb, 64)}"
        )
    d_blk = d_raw.detach().to(device=device, dtype=torch.float32).clamp_min(1e-6)
    exp_v = 2.0 * sp
    if exp_v == 0.0:
        v_raw = torch.ones_like(d_blk)
    elif exp_v == 1.0:
        v_raw = d_blk
    elif exp_v == 2.0:
        v_raw = (d_blk * d_blk).clamp_min(1e-12)
    else:
        v_raw = d_blk.pow(exp_v).clamp_min(1e-12)
    v_norm = v_raw / v_raw.mean(dim=-1, keepdim=True).clamp_min(1e-12)
    v_clamped = v_norm.clamp(v_min, v_max)
    v_blk = v_clamped / v_clamped.mean(dim=-1, keepdim=True).clamp_min(1e-12)
    return d_blk, v_blk


def normalize_sub4_codec_name(
    sub4_codec: str | None,
    *,
    sub4_bits: int = 2,
) -> Sub4CodecKind:
    """Resolve optional ``sub4_codec`` string (falling back to ``sub4_bits`` 2/3 for backwards compatibility)."""
    if sub4_codec is None:
        b_i = int(sub4_bits)
        if b_i == 3:
            return "lut3b"
        if b_i == 2:
            return "lut2b"
        raise ValueError(f"sub4_bits must be 2 or 3 when sub4_codec is None, got {sub4_bits!r}")
    key = str(sub4_codec).strip().lower()
    if key not in _VALID_SUB4_CODECS:
        raise ValueError(f"Unsupported sub4_codec={sub4_codec!r}; expected one of {_VALID_SUB4_CODECS}")
    return key  # type: ignore[return-value]


def _resolve_layer0_mode(
    layer0_mode: Layer0ProtectMode | None,
    layer0_protect_bits: int | None,
) -> Layer0ProtectMode:
    if layer0_mode is not None:
        m = str(layer0_mode).strip().lower()
        if m not in _VALID_LAYER0_MODES:
            raise ValueError(f"Unsupported layer0_mode={layer0_mode!r}; expected one of {_VALID_LAYER0_MODES}")
        return m  # type: ignore[return-value]
    if layer0_protect_bits is not None:
        bi = int(layer0_protect_bits)
        if bi == 4:
            return "mxfp4_native"
        if bi == 3:
            return "lut3b"
        if bi == 2:
            return "same"
        raise ValueError(f"Unsupported layer0_protect_bits={layer0_protect_bits!r}; expected 4, 3, or 2")
    return "mxfp4_native"


def resolve_phase3_sub4_codec_expr(
    sub4_codec: Sub4CodecKind | None = None,
    *,
    sub4_bits: int = 2,
    use_fwht64: bool = True,
    fwht64_basis: Fwht64BasisKind = "rad",
    sparse_k: int = 2,
) -> CodecExpr:
    """Build the canonical SM 120 Phase-3 ``CodecExpr`` matching ``emit_sm120_sub4_i8_gemm_cuda``."""
    name = normalize_sub4_codec_name(sub4_codec, sub4_bits=sub4_bits)
    basis_kind = normalize_fwht64_basis(fwht64_basis)
    k_sp = int(sparse_k)
    if name in ("trit5_sparse_outlier", "lut2b_sparse_outlier", "bitplane_ternary_sparse_outlier", "tq1_0_sparse_outlier") and not (1 <= k_sp <= 8):
        raise ValueError(f"sparse_k must be in [1, 8] for {name!r}, got {sparse_k}")

    if name == "lut3b":
        core: CodecExpr = StreamLutCode(
            bits_per_index=3,
            group_dim=1,
            stages=1,
            codebook_codomain=ExecCodomain.I8,
            scale_fmt=ScaleFmt.BLK64_FP16,
        )
    elif name == "lut2b":
        core = StreamLutCode(
            bits_per_index=2,
            group_dim=1,
            stages=1,
            codebook_codomain=ExecCodomain.I8,
            scale_fmt=ScaleFmt.BLK64_FP16,
        )
    elif name == "trit5_mr2x2":
        core = MixedRadixPack(
            ATOM_INT2,
            row_pack=1,
            col_pack=2,
            base_a=1,
            base_w=16,
            k_window=64,
            q_a_max=1,
            q_w_max=1,
            carry_free_mma=True,
            scale_fmt=ScaleFmt.BLK64_FP16,
            storage_packing="trit5",
        )
    elif name == "swar_tans_mr2x2":
        core = MixedRadixPack(
            ATOM_INT2,
            row_pack=1,
            col_pack=2,
            base_a=1,
            base_w=16,
            k_window=64,
            q_a_max=1,
            q_w_max=1,
            carry_free_mma=True,
            scale_fmt=ScaleFmt.BLK64_FP16,
            storage_packing="swar_tans",
        )
    elif name == "trit5_sparse_outlier":
        bulk_t5 = MixedRadixPack(
            ATOM_INT2,
            row_pack=1,
            col_pack=2,
            base_a=1,
            base_w=16,
            k_window=64,
            q_a_max=1,
            q_w_max=1,
            carry_free_mma=True,
            scale_fmt=ScaleFmt.BLK64_FP16,
            storage_packing="trit5",
        )
        core = SparseOutlierSplit(k_outliers=k_sp, block_size=64, outlier=ATOM_INT8, bulk=bulk_t5)
    elif name == "lut2b_sparse_outlier":
        bulk_l2 = StreamLutCode(
            bits_per_index=2,
            group_dim=1,
            stages=1,
            codebook_codomain=ExecCodomain.I8,
            scale_fmt=ScaleFmt.BLK64_FP16,
        )
        core = SparseOutlierSplit(k_outliers=k_sp, block_size=64, outlier=ATOM_INT8, bulk=bulk_l2)
    elif name == "bitplane_ternary":
        core = MixedRadixPack(
            ATOM_INT2,
            row_pack=1,
            col_pack=2,
            base_a=1,
            base_w=16,
            k_window=64,
            q_a_max=1,
            q_w_max=1,
            carry_free_mma=True,
            scale_fmt=ScaleFmt.BLK64_FP16,
            storage_packing="bitplane2",
        )
    elif name == "bitplane_ternary_sparse_outlier":
        bulk_bp2 = MixedRadixPack(
            ATOM_INT2,
            row_pack=1,
            col_pack=2,
            base_a=1,
            base_w=16,
            k_window=64,
            q_a_max=1,
            q_w_max=1,
            carry_free_mma=True,
            scale_fmt=ScaleFmt.BLK64_FP16,
            storage_packing="bitplane2",
        )
        core = SparseOutlierSplit(k_outliers=k_sp, block_size=64, outlier=ATOM_INT8, bulk=bulk_bp2)
    elif name == "tq1_0":
        core = MixedRadixPack(
            ATOM_INT2,
            row_pack=1,
            col_pack=2,
            base_a=1,
            base_w=16,
            k_window=64,
            q_a_max=1,
            q_w_max=1,
            carry_free_mma=True,
            scale_fmt=ScaleFmt.BLK64_FP16,
            storage_packing="tq1_0",
        )
    elif name == "tq1_0_sparse_outlier":
        bulk_tq1 = MixedRadixPack(
            ATOM_INT2,
            row_pack=1,
            col_pack=2,
            base_a=1,
            base_w=16,
            k_window=64,
            q_a_max=1,
            q_w_max=1,
            carry_free_mma=True,
            scale_fmt=ScaleFmt.BLK64_FP16,
            storage_packing="tq1_0",
        )
        core = SparseOutlierSplit(k_outliers=k_sp, block_size=64, outlier=ATOM_INT8, bulk=bulk_tq1)
    else:
        raise ValueError(f"Unsupported sub4_codec={name!r}")

    if use_fwht64:
        return OrthoWrap(resolve_fwht64_basis(basis_kind), core)
    return core


def _unwrap_ortho_chain(expr: CodecExpr) -> tuple[CodecExpr, tuple[tuple[int, bool], ...]]:
    steps: list[tuple[int, bool]] = []
    cur: CodecExpr = expr
    while isinstance(cur, OrthoWrap):
        b = cur.basis
        if b != IDENTITY_BASIS and b.kind != OrthoKind.NONE:
            if b.kind == OrthoKind.RADEMACHER_FWHT:
                steps.append((int(b.rad_sign_mask) & _MASK64, bool(cur.is_transposed)))
            elif b.kind == OrthoKind.PLAIN_FWHT:
                steps.append((0, bool(cur.is_transposed)))
            else:
                raise NotImplementedError(f"TODO: Phase-3 GPU packer unsupported OrthoKind={b.kind!r}")
        cur = cur.inner
    return cur, tuple(steps)


def _infer_sub4_codec_name(expr: CodecExpr) -> str:
    core, _ = _unwrap_ortho_chain(expr)
    if isinstance(core, StreamLutCode):
        if int(core.bits_per_index) == 3:
            return "lut3b"
        if int(core.bits_per_index) == 2:
            return "lut2b"
        return f"lut{int(core.bits_per_index)}b"
    if isinstance(core, MixedRadixPack):
        if core.storage_packing == "trit5":
            return "trit5_mr2x2"
        if core.storage_packing == "tq1_0":
            return "tq1_0"
        if core.storage_packing == "swar_tans":
            return "swar_tans_mr2x2"
        if core.storage_packing == "bitplane2":
            return "bitplane_ternary"
        return core.label()
    if isinstance(core, SparseOutlierSplit):
        if isinstance(core.bulk, MixedRadixPack) and core.bulk.storage_packing == "trit5":
            return "trit5_sparse_outlier"
        if isinstance(core.bulk, MixedRadixPack) and core.bulk.storage_packing == "tq1_0":
            return "tq1_0_sparse_outlier"
        if isinstance(core.bulk, MixedRadixPack) and core.bulk.storage_packing == "bitplane2":
            return "bitplane_ternary_sparse_outlier"
        if isinstance(core.bulk, StreamLutCode) and int(core.bulk.bits_per_index) == 2:
            return "lut2b_sparse_outlier"
        return core.label()
    return core.label()


def _fit_ternary_blk64(
    wb: torch.Tensor,
    *,
    valid_mask: torch.Tensor | None = None,
    min_scale: torch.Tensor | None = None,
    salience_v: torch.Tensor | None = None,
    n_iters: int = 3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Globally optimal closed-form weighted per-64-block ternary ``{-1, 0, +1}`` solver.

    Minimizes ``sum_{j=0}^{63} v_j (r_j - alpha * q_j)^2`` over ``q_j in {-1, 0, +1}, alpha > 0``
    in closed form by sorting ``|r_j|`` descending per 64-block and maximizing ``S1(m)^2 / S0(m)``.
    """
    _ = n_iters
    absw = wb.abs()
    r_abs = torch.where(valid_mask, absw, torch.zeros_like(absw)) if valid_mask is not None else absw
    r_s, idx_s = torch.sort(r_abs, dim=-1, descending=True)
    pos_mask = r_s > 0.0
    if salience_v is not None:
        v_s = salience_v.expand_as(r_abs).gather(-1, idx_s)
    else:
        v_s = torch.ones_like(r_s)
    v_s_pos = torch.where(pos_mask, v_s, torch.zeros_like(v_s))
    s1 = torch.cumsum(v_s_pos * r_s, dim=-1)
    s0 = torch.cumsum(v_s_pos, dim=-1)
    obj = torch.where(pos_mask & (s0 > 0.0), (s1 * s1) / s0.clamp_min(1e-12), torch.full_like(s1, -1.0))
    m_star = obj.argmax(dim=-1, keepdim=True)
    s1_star = s1.gather(-1, m_star).squeeze(-1)
    s0_star = s0.gather(-1, m_star).squeeze(-1)
    has_pos = pos_mask[..., 0]
    sc = torch.where(has_pos & (s0_star > 0.0), s1_star / s0_star.clamp_min(1e-12), torch.zeros_like(s1_star))
    if min_scale is not None:
        sc = torch.maximum(sc, min_scale)
    nonzero = has_pos
    if min_scale is not None:
        nonzero = nonzero | (min_scale > 0.0)
    sc = torch.where(nonzero, sc.clamp_min(1e-7), torch.zeros_like(sc))
    return wb, sc


def _pack_trit5_gpu(trits: torch.Tensor) -> torch.Tensor:
    """Vectorized GPU 5-trits-per-byte packer (``[N, nb, 64]`` in ``{-1,0,+1}`` -> ``[N, nb, 13]`` uint8)."""
    n, nb, k_b = int(trits.shape[0]), int(trits.shape[1]), int(trits.shape[2])
    if k_b != 64:
        raise ValueError(f"_pack_trit5_gpu expects block size 64, got {k_b}")
    u = (trits.to(torch.int32) + 1).clamp(0, 2)
    u_pad = torch.nn.functional.pad(u, (0, 1), value=1)
    p3 = _get_pow3_5_gpu(trits.device)
    packed = (u_pad.reshape(n, nb, 13, 5) * p3).sum(dim=-1)
    return packed.to(torch.uint8).contiguous()


def _unpack_trit5_gpu(data_u8: torch.Tensor, n: int, nb: int) -> torch.Tensor:
    """Bit-exact inverse of ``_pack_trit5_gpu`` returning ``[N, nb, 64]`` int8 in ``{-1, 0, +1}``."""
    v = data_u8.reshape(n, nb, 13).to(torch.int32)
    t0 = (v % 3) - 1; v = torch.div(v, 3, rounding_mode="floor")
    t1 = (v % 3) - 1; v = torch.div(v, 3, rounding_mode="floor")
    t2 = (v % 3) - 1; v = torch.div(v, 3, rounding_mode="floor")
    t3 = (v % 3) - 1; v = torch.div(v, 3, rounding_mode="floor")
    t4 = (v % 3) - 1
    return torch.stack((t0, t1, t2, t3, t4), dim=-1).reshape(n, nb, 65)[..., :64].to(torch.int8).contiguous()


def _pack_tq1_0_gpu(trits: torch.Tensor) -> torch.Tensor:
    """Vectorized GPU ``TQ1_0`` 5-trit/byte packer (``[N, nb, 64]`` in ``{-1,0,+1}`` -> ``[N, nb, 13]`` uint8).

    Encodes ``q = t0*81 + t1*27 + t2*9 + t3*3 + t4 in [0, 242]`` via ``b = (q * 256 + 242) // 243``.
    """
    n, nb, k_b = int(trits.shape[0]), int(trits.shape[1]), int(trits.shape[2])
    if k_b != 64:
        raise ValueError(f"_pack_tq1_0_gpu expects block size 64, got {k_b}")
    u = (trits.to(torch.int32) + 1).clamp(0, 2)
    u_pad = torch.nn.functional.pad(u, (0, 1), value=1)
    p3_desc = _get_pow3_5_desc_gpu(trits.device)
    q = (u_pad.reshape(n, nb, 13, 5) * p3_desc).sum(dim=-1)
    packed = torch.div(q * 256 + 242, 243, rounding_mode="floor")
    return packed.to(torch.uint8).contiguous()


def _unpack_tq1_0_gpu(data_u8: torch.Tensor, n: int, nb: int) -> torch.Tensor:
    """Bit-exact inverse of ``_pack_tq1_0_gpu`` via ``(x * 3) >> 8`` returning ``[N, nb, 64]`` int8 in ``{-1, 0, +1}``."""
    x = data_u8.reshape(n, nb, 13).to(torch.int32)
    x = x * 3; t0 = (x >> 8) - 1; x = x & 0xFF
    x = x * 3; t1 = (x >> 8) - 1; x = x & 0xFF
    x = x * 3; t2 = (x >> 8) - 1; x = x & 0xFF
    x = x * 3; t3 = (x >> 8) - 1; x = x & 0xFF
    x = x * 3; t4 = (x >> 8) - 1
    return torch.stack((t0, t1, t2, t3, t4), dim=-1).reshape(n, nb, 65)[..., :64].to(torch.int8).contiguous()


def _pack_bitplane2_gpu(trits: torch.Tensor) -> torch.Tensor:
    """Vectorized GPU bitplane2 packer (``[N, nb, 64]`` in ``{-1,0,+1}`` -> ``[N, nb, 16]`` uint8 ``[pos_u64, neg_u64]``)."""
    n, nb, k_b = int(trits.shape[0]), int(trits.shape[1]), int(trits.shape[2])
    if k_b != 64:
        raise ValueError(f"_pack_bitplane2_gpu expects block size 64, got {k_b}")
    w8 = _get_bit8_weights_gpu(trits.device)
    t_grp = trits.reshape(n, nb, 8, 8)
    pos_bytes = ((t_grp > 0).to(torch.int32) * w8).sum(dim=-1).to(torch.uint8)
    neg_bytes = ((t_grp < 0).to(torch.int32) * w8).sum(dim=-1).to(torch.uint8)
    return torch.cat((pos_bytes, neg_bytes), dim=-1).contiguous()


def _unpack_bitplane2_gpu(data_u8: torch.Tensor, n: int, nb: int) -> torch.Tensor:
    """Bit-exact inverse of ``_pack_bitplane2_gpu`` returning ``[N, nb, 64]`` int8 in ``{-1, 0, +1}``."""
    raw = data_u8.reshape(n, nb, 16)
    pos_raw = raw[..., :8]
    neg_raw = raw[..., 8:16]
    if bool((pos_raw & neg_raw).any().item()):
        raise ValueError("Invalid bitplane2 payload: pos_mask & neg_mask != 0")
    shifts = torch.arange(8, dtype=torch.int32, device=data_u8.device)
    pos_bits = (pos_raw.unsqueeze(-1).to(torch.int32) >> shifts) & 1
    neg_bits = (neg_raw.unsqueeze(-1).to(torch.int32) >> shifts) & 1
    return (pos_bits - neg_bits).reshape(n, nb, 64).to(torch.int8).contiguous()


def _pack_swar_tans_gpu(trits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized GPU 4-way SWAR-tANS encoder matching ``codec_micro_ir.pack_swar_tans_block`` bit-for-bit."""
    n, nb, k_b = int(trits.shape[0]), int(trits.shape[1]), int(trits.shape[2])
    if k_b != 64:
        raise ValueError(f"_pack_swar_tans_gpu expects block size 64, got {k_b}")
    dev = trits.device
    nb_tbl, mask_tbl, next_x_tbl, lut_i32 = _get_swar_tans_gpu_tables(dev)
    L = 1 << _SWAR_TANS_STATE_BITS
    syms = (trits.to(torch.int64) + 1).clamp(0, 2).reshape(n, nb, 16, 4)
    x = torch.full((n, nb, 4), L, dtype=torch.int64, device=dev)
    emitted_bits = torch.empty((n, nb, 16, 4), dtype=torch.int64, device=dev)
    emitted_nb = torch.empty((n, nb, 16, 4), dtype=torch.int64, device=dev)
    for step in range(15, -1, -1):
        s = syms[:, :, step, :]
        emitted_bits[:, :, step, :] = x & mask_tbl[s]
        emitted_nb[:, :, step, :] = nb_tbl[s]
        x = next_x_tbl[s, x - L]
    state4_i64 = x[..., 0] | (x[..., 1] << 8) | (x[..., 2] << 16) | (x[..., 3] << 24)
    states_i32 = (state4_i64 & 0xFFFFFFFF).to(torch.int32).contiguous()
    bitpos = torch.cumsum(emitted_nb, dim=2) - emitted_nb
    words_i64 = (emitted_bits << bitpos).sum(dim=2)
    words_i32 = (words_i64 & 0xFFFFFFFF).to(torch.int32).contiguous()
    return words_i32, states_i32, lut_i32


def _unpack_swar_tans_gpu(
    data_u32: torch.Tensor,
    states_u32: torch.Tensor,
    tans_lut: torch.Tensor,
    n: int,
    nb: int,
) -> torch.Tensor:
    """Bit-exact inverse of ``_pack_swar_tans_gpu`` returning ``[N, nb, 64]`` int8 in ``{-1, 0, +1}``."""
    dev = data_u32.device
    words = data_u32.contiguous().view(torch.uint8).view(torch.int32).reshape(n, nb, 4).to(torch.int64) & 0xFFFFFFFF
    st_raw = states_u32.contiguous().view(torch.uint8).view(torch.int32).reshape(n, nb).to(torch.int64) & 0xFFFFFFFF
    lut64 = tans_lut.contiguous().view(torch.uint8).view(torch.int32).reshape(32).to(torch.int64) & 0xFFFFFFFF
    mask = (1 << _SWAR_TANS_STATE_BITS) - 1
    sts = torch.stack([(st_raw >> (8 * j)) & 0xFF for j in range(4)], dim=-1)
    bpos = torch.zeros_like(sts)
    out = torch.empty((n, nb, 16, 4), dtype=torch.int8, device=dev)
    for step in range(16):
        e = lut64[sts & mask]
        sym = e & 0xFF
        nb_b = (e >> 8) & 0xFF
        base = (e >> 16) & 0xFF
        refill = (words >> bpos) & ((1 << nb_b) - 1)
        sts = base + refill
        bpos = bpos + nb_b
        out[:, :, step, :] = (sym - 1).to(torch.int8)
    return out.reshape(n, nb, 64).contiguous()


def _pack_2b_indices_gpu(idxs: torch.Tensor) -> torch.Tensor:
    c = (idxs.to(torch.uint8) & 0x3)
    return (c[..., 0::4] | (c[..., 1::4] << 2) | (c[..., 2::4] << 4) | (c[..., 3::4] << 6)).contiguous()


def _unpack_2b_indices_gpu(data_u8: torch.Tensor, n: int, nb: int) -> torch.Tensor:
    b = data_u8.reshape(n, nb, 16).to(torch.int64)
    return torch.stack((b & 3, (b >> 2) & 3, (b >> 4) & 3, (b >> 6) & 3), dim=-1).reshape(n, nb, 64)


def _pack_3b_indices_gpu(idxs: torch.Tensor) -> torch.Tensor:
    n, nb = int(idxs.shape[0]), int(idxs.shape[1])
    c = (idxs.to(torch.int32) & 0x7).reshape(n, nb, 8, 8)
    w24 = (
        c[..., 0]
        | (c[..., 1] << 3)
        | (c[..., 2] << 6)
        | (c[..., 3] << 9)
        | (c[..., 4] << 12)
        | (c[..., 5] << 15)
        | (c[..., 6] << 18)
        | (c[..., 7] << 21)
    )
    b0 = (w24 & 0xFF).to(torch.uint8)
    b1 = ((w24 >> 8) & 0xFF).to(torch.uint8)
    b2 = ((w24 >> 16) & 0xFF).to(torch.uint8)
    return torch.stack((b0, b1, b2), dim=-1).reshape(n, nb, 24).contiguous()


def _unpack_3b_indices_gpu(data_u8: torch.Tensor, n: int, nb: int) -> torch.Tensor:
    b = data_u8.reshape(n, nb, 8, 3).to(torch.int64)
    w24 = b[..., 0] | (b[..., 1] << 8) | (b[..., 2] << 16)
    return torch.stack([(w24 >> (3 * j)) & 7 for j in range(8)], dim=-1).reshape(n, nb, 64)


@dataclass(frozen=True)
class Copacked64x64TileLayout:
    """Pinned K-tile-major ``copacked_64x64_v1`` byte layout for a ``(N, K)`` Sub-4 weight matrix.

    Tile index ``t = n_tile * num_k_blks + k_blk`` (contiguous across K-blocks for sequential GDDR7
    prefetch, zero intra-tile padding, every section 64B-aligned and exact multiple of 16B):
      1. ``bulk``: ``64 * bulk_bytes_per_row`` bytes (``trit5``=832B, ``bitplane2``=1024B, ``lut2b``=1024B, ``lut3b``=1536B), row-major.
      2. ``sp_idx`` (if ``sparse_k > 0``): ``64 * sparse_k`` bytes (``uint8[64][sparse_k]``).
      3. ``sp_val`` (if ``sparse_k > 0``): ``64 * sparse_k`` bytes (``int8[64][sparse_k]``).
      4. ``blk_scale``: ``64 * scale_bytes_per_row`` bytes (``uint16[64]`` FP16=128B, ``uint8[64]`` UE8M0=64B, or FP32=256B).
    """

    layout_id: str
    n_dim: int
    k_dim: int
    num_n_tiles: int
    num_k_blks: int
    num_tiles: int
    bulk_kind: str
    bulk_bytes_per_row: int
    bulk_off: int
    bulk_nbytes: int
    sparse_k: int
    sp_idx_off: int
    sp_idx_nbytes: int
    sp_val_off: int
    sp_val_nbytes: int
    scale_fmt: ScaleFmt
    scale_bytes_per_row: int
    scale_off: int
    scale_nbytes: int
    tile_bytes: int
    total_bytes: int
    lut_stream_name: str | None = None

    def to_manifest_dict(self) -> dict[str, Any]:
        return {
            "layout": self.layout_id,
            "n_dim": int(self.n_dim),
            "k_dim": int(self.k_dim),
            "num_n_tiles": int(self.num_n_tiles),
            "num_k_blks": int(self.num_k_blks),
            "num_tiles": int(self.num_tiles),
            "bulk_kind": self.bulk_kind,
            "bulk_bytes_per_row": int(self.bulk_bytes_per_row),
            "bulk_off": int(self.bulk_off),
            "bulk_nbytes": int(self.bulk_nbytes),
            "sparse_k": int(self.sparse_k),
            "sp_idx_off": int(self.sp_idx_off),
            "sp_idx_nbytes": int(self.sp_idx_nbytes),
            "sp_val_off": int(self.sp_val_off),
            "sp_val_nbytes": int(self.sp_val_nbytes),
            "scale_fmt": str(self.scale_fmt.name if hasattr(self.scale_fmt, "name") else self.scale_fmt),
            "scale_bytes_per_row": int(self.scale_bytes_per_row),
            "scale_off": int(self.scale_off),
            "scale_nbytes": int(self.scale_nbytes),
            "tile_bytes": int(self.tile_bytes),
            "total_bytes": int(self.total_bytes),
            "lut_stream_name": self.lut_stream_name,
        }


def _copack_scale_bytes_per_row(scale_fmt: ScaleFmt) -> int:
    if scale_fmt == ScaleFmt.BLK64_FP16:
        return 2
    if scale_fmt == ScaleFmt.BLK64_FP32:
        return 4
    ue8m0_fmts = tuple(
        v
        for v in (
            getattr(ScaleFmt, "BLK64_UE8M0", None),
            getattr(ScaleFmt, "BLK64_E8M0", None),
        )
        if v is not None
    )
    if scale_fmt in ue8m0_fmts:
        return 1
    raise NotImplementedError(
        f"TODO: {COPACKED_64X64_LAYOUT_ID} supports BLK64_FP16 / BLK64_UE8M0 / BLK64_FP32 scales, got {scale_fmt!r}"
    )


def describe_copacked_64x64_layout(
    codec_expr: CodecExpr,
    n_dim: int,
    k_dim: int,
) -> Copacked64x64TileLayout:
    """Compute exact byte offsets and sizes for ``copacked_64x64_v1`` (fail-closed on invalid shape/codec)."""
    n, k = int(n_dim), int(k_dim)
    if n <= 0 or k <= 0 or (n % 64) != 0 or (k % 64) != 0:
        raise ValueError(
            f"{COPACKED_64X64_LAYOUT_ID} requires N and K positive multiples of 64, got {(n, k)}"
        )
    core, _ = _unwrap_ortho_chain(codec_expr)
    if isinstance(core, MixedRadixPack) and core.storage_packing == "trit5":
        bulk_kind = "trit5"
        bulk_bpr = 13
        sparse_k = 0
        scale_fmt = core.scale_fmt
        lut_stream_name: str | None = None
    elif isinstance(core, MixedRadixPack) and core.storage_packing == "tq1_0":
        bulk_kind = "tq1_0"
        bulk_bpr = 13
        sparse_k = 0
        scale_fmt = core.scale_fmt
        lut_stream_name = None
    elif isinstance(core, MixedRadixPack) and core.storage_packing == "bitplane2":
        bulk_kind = "bitplane2"
        bulk_bpr = 16
        sparse_k = 0
        scale_fmt = core.scale_fmt
        lut_stream_name = None
    elif (
        isinstance(core, StreamLutCode)
        and int(core.stages) == 1
        and int(core.group_dim) == 1
        and int(core.bits_per_index) in (2, 3)
    ):
        b = int(core.bits_per_index)
        bulk_kind = f"lut{b}b"
        bulk_bpr = 16 if b == 2 else 24
        sparse_k = 0
        scale_fmt = core.scale_fmt
        lut_stream_name = "lut"
    elif (
        isinstance(core, SparseOutlierSplit)
        and int(core.k_outliers) > 0
        and int(core.block_size) == 64
        and isinstance(core.outlier, CodecAtom)
        and core.outlier.kind == ATOM_INT8.kind
    ):
        sparse_k = int(core.k_outliers)
        if isinstance(core.bulk, MixedRadixPack) and core.bulk.storage_packing == "trit5":
            bulk_kind = "trit5"
            bulk_bpr = 13
            scale_fmt = core.bulk.scale_fmt
            lut_stream_name = None
        elif isinstance(core.bulk, MixedRadixPack) and core.bulk.storage_packing == "tq1_0":
            bulk_kind = "tq1_0"
            bulk_bpr = 13
            scale_fmt = core.bulk.scale_fmt
            lut_stream_name = None
        elif isinstance(core.bulk, MixedRadixPack) and core.bulk.storage_packing == "bitplane2":
            bulk_kind = "bitplane2"
            bulk_bpr = 16
            scale_fmt = core.bulk.scale_fmt
            lut_stream_name = None
        elif (
            isinstance(core.bulk, StreamLutCode)
            and int(core.bulk.stages) == 1
            and int(core.bulk.group_dim) == 1
            and int(core.bulk.bits_per_index) in (2, 3)
        ):
            b = int(core.bulk.bits_per_index)
            bulk_kind = f"lut{b}b"
            bulk_bpr = 16 if b == 2 else 24
            scale_fmt = core.bulk.scale_fmt
            lut_stream_name = "bulk_lut"
        else:
            raise NotImplementedError(
                f"TODO: {COPACKED_64X64_LAYOUT_ID} unsupported sparse bulk codec {core.bulk!r}"
            )
    else:
        raise NotImplementedError(
            f"TODO: {COPACKED_64X64_LAYOUT_ID} unsupported codec {codec_expr!r}"
        )

    sc_bpr = _copack_scale_bytes_per_row(scale_fmt)
    bulk_off = 0
    bulk_nbytes = 64 * bulk_bpr
    sp_idx_off = bulk_nbytes
    sp_idx_nbytes = 64 * sparse_k
    sp_val_off = sp_idx_off + sp_idx_nbytes
    sp_val_nbytes = 64 * sparse_k
    scale_off = sp_val_off + sp_val_nbytes
    scale_nbytes = 64 * sc_bpr
    tile_bytes = scale_off + scale_nbytes
    if (tile_bytes % 16) != 0:
        raise RuntimeError(f"Internal error: {COPACKED_64X64_LAYOUT_ID} tile_bytes={tile_bytes} is not 16B-aligned")
    num_n_tiles = n // 64
    num_k_blks = k // 64
    num_tiles = num_n_tiles * num_k_blks
    return Copacked64x64TileLayout(
        layout_id=COPACKED_64X64_LAYOUT_ID,
        n_dim=n,
        k_dim=k,
        num_n_tiles=num_n_tiles,
        num_k_blks=num_k_blks,
        num_tiles=num_tiles,
        bulk_kind=bulk_kind,
        bulk_bytes_per_row=bulk_bpr,
        bulk_off=bulk_off,
        bulk_nbytes=bulk_nbytes,
        sparse_k=sparse_k,
        sp_idx_off=sp_idx_off,
        sp_idx_nbytes=sp_idx_nbytes,
        sp_val_off=sp_val_off,
        sp_val_nbytes=sp_val_nbytes,
        scale_fmt=scale_fmt,
        scale_bytes_per_row=sc_bpr,
        scale_off=scale_off,
        scale_nbytes=scale_nbytes,
        tile_bytes=tile_bytes,
        total_bytes=num_tiles * tile_bytes,
        lut_stream_name=lut_stream_name,
    )


def can_copack_phase3_codec(
    codec_expr: CodecExpr,
    shapes: tuple[int, int] | Sequence[tuple[int, int]],
) -> bool:
    """Return ``True`` iff ``codec_expr`` and all ``(N, K)`` shapes satisfy ``copacked_64x64_v1``."""
    if (
        isinstance(shapes, tuple)
        and len(shapes) == 2
        and isinstance(shapes[0], int)
        and isinstance(shapes[1], int)
    ):
        shape_list: Sequence[tuple[int, int]] = (shapes,)
    else:
        shape_list = shapes  # type: ignore[assignment]
    if not shape_list:
        return False
    try:
        for n_d, k_d in shape_list:
            describe_copacked_64x64_layout(codec_expr, n_d, k_d)
        return True
    except (ValueError, NotImplementedError):
        return False


def copack_phase3_streams_64x64(
    streams: Mapping[str, torch.Tensor],
    codec_expr: CodecExpr,
    shape: tuple[int, int],
) -> tuple[dict[str, torch.Tensor], tuple[str, ...]]:
    """Fast GPU co-packer converting separate Phase-3 streams into pinned ``copacked_64x64_v1`` layout."""
    spec = describe_copacked_64x64_layout(codec_expr, shape[0], shape[1])
    bulk_key = "bulk_data" if spec.sparse_k > 0 else "data"
    scale_key = "bulk_scale" if spec.sparse_k > 0 else "scale"
    n_tiles, nb = spec.num_n_tiles, spec.num_k_blks
    bulk_src = streams[bulk_key]
    dev = bulk_src.device

    with allow_compiler_frontend("sm120_moe_offload.copack_64x64"):
        tiles = torch.empty((n_tiles, nb, spec.tile_bytes), dtype=torch.uint8, device=dev)
        tiles[:, :, spec.bulk_off : spec.bulk_off + spec.bulk_nbytes].unflatten(
            -1, (64, spec.bulk_bytes_per_row)
        ).copy_(
            bulk_src.contiguous()
            .view(torch.uint8)
            .reshape(n_tiles, 64, nb, spec.bulk_bytes_per_row)
            .permute(0, 2, 1, 3)
        )
        if spec.sparse_k > 0:
            tiles[:, :, spec.sp_idx_off : spec.sp_idx_off + spec.sp_idx_nbytes].unflatten(
                -1, (64, spec.sparse_k)
            ).copy_(
                streams["sp_idx"]
                .contiguous()
                .view(torch.uint8)
                .reshape(n_tiles, 64, nb, spec.sparse_k)
                .permute(0, 2, 1, 3)
            )
            tiles[:, :, spec.sp_val_off : spec.sp_val_off + spec.sp_val_nbytes].unflatten(
                -1, (64, spec.sparse_k)
            ).copy_(
                streams["sp_val"]
                .contiguous()
                .view(torch.uint8)
                .reshape(n_tiles, 64, nb, spec.sparse_k)
                .permute(0, 2, 1, 3)
            )
        tiles[:, :, spec.scale_off : spec.scale_off + spec.scale_nbytes].unflatten(
            -1, (64, spec.scale_bytes_per_row)
        ).copy_(
            streams[scale_key]
            .contiguous()
            .view(torch.uint8)
            .reshape(n_tiles, 64, nb, spec.scale_bytes_per_row)
            .permute(0, 2, 1, 3)
        )
        copack_u8 = tiles.reshape(-1)
        out: dict[str, torch.Tensor] = {"copack": copack_u8}
        ordered: list[str] = ["copack"]
        if spec.lut_stream_name is not None:
            if spec.lut_stream_name not in streams:
                raise KeyError(
                    f"Missing LUT stream {spec.lut_stream_name!r} required for {COPACKED_64X64_LAYOUT_ID}"
                )
            out[spec.lut_stream_name] = streams[spec.lut_stream_name].contiguous()
            ordered.append(spec.lut_stream_name)
        return out, tuple(ordered)


def uncopack_phase3_streams_64x64(
    streams: Mapping[str, torch.Tensor],
    codec_expr: CodecExpr,
    shape: tuple[int, int],
) -> dict[str, torch.Tensor]:
    """Bit-exact inverse of ``copack_phase3_streams_64x64`` restoring separate Phase-3 streams."""
    if "copack" not in streams:
        raise KeyError(f"Expected 'copack' stream for {COPACKED_64X64_LAYOUT_ID}, got {sorted(streams.keys())}")
    spec = describe_copacked_64x64_layout(codec_expr, shape[0], shape[1])
    bulk_key = "bulk_data" if spec.sparse_k > 0 else "data"
    scale_key = "bulk_scale" if spec.sparse_k > 0 else "scale"
    n_tiles, nb = spec.num_n_tiles, spec.num_k_blks

    with allow_compiler_frontend("sm120_moe_offload.uncopack_64x64"):
        copack_u8 = streams["copack"].contiguous().view(torch.uint8).reshape(-1)
        if int(copack_u8.numel()) != spec.total_bytes:
            raise ValueError(
                f"{COPACKED_64X64_LAYOUT_ID} byte size mismatch for shape {shape}: "
                f"got {int(copack_u8.numel())} B, expected {spec.total_bytes} B"
            )
        tiles = copack_u8.reshape(n_tiles, nb, spec.tile_bytes)
        bulk_u8 = (
            tiles[:, :, spec.bulk_off : spec.bulk_off + spec.bulk_nbytes]
            .unflatten(-1, (64, spec.bulk_bytes_per_row))
            .permute(0, 2, 1, 3)
            .contiguous()
            .reshape(spec.n_dim, nb, spec.bulk_bytes_per_row)
        )
        scale_u8 = (
            tiles[:, :, spec.scale_off : spec.scale_off + spec.scale_nbytes]
            .unflatten(-1, (64, spec.scale_bytes_per_row))
            .permute(0, 2, 1, 3)
            .contiguous()
            .reshape(spec.n_dim, nb, spec.scale_bytes_per_row)
        )
        if spec.scale_fmt == ScaleFmt.BLK64_FP16:
            scale_t = scale_u8.view(torch.float16).reshape(spec.n_dim, nb)
        elif spec.scale_fmt == ScaleFmt.BLK64_FP32:
            scale_t = scale_u8.view(torch.float32).reshape(spec.n_dim, nb)
        else:
            scale_t = scale_u8.reshape(spec.n_dim, nb)
        out: dict[str, torch.Tensor] = {
            bulk_key: bulk_u8,
            scale_key: scale_t,
        }
        if spec.sparse_k > 0:
            out["sp_idx"] = (
                tiles[:, :, spec.sp_idx_off : spec.sp_idx_off + spec.sp_idx_nbytes]
                .unflatten(-1, (64, spec.sparse_k))
                .permute(0, 2, 1, 3)
                .contiguous()
                .reshape(spec.n_dim, nb, spec.sparse_k)
            )
            out["sp_val"] = (
                tiles[:, :, spec.sp_val_off : spec.sp_val_off + spec.sp_val_nbytes]
                .unflatten(-1, (64, spec.sparse_k))
                .permute(0, 2, 1, 3)
                .contiguous()
                .view(torch.int8)
                .reshape(spec.n_dim, nb, spec.sparse_k)
            )
        if spec.lut_stream_name is not None:
            if spec.lut_stream_name not in streams:
                raise KeyError(
                    f"Missing LUT stream {spec.lut_stream_name!r} required for {COPACKED_64X64_LAYOUT_ID}"
                )
            out[spec.lut_stream_name] = streams[spec.lut_stream_name].contiguous()
        return out


def _assemble_aligned_streams_u8(
    streams: Mapping[str, torch.Tensor],
    ordered_names: Sequence[str],
    *,
    align_bytes: int,
    device: torch.device,
) -> tuple[torch.Tensor, tuple[tuple[str, int, int], ...]]:
    if len(ordered_names) == 1:
        nm = ordered_names[0]
        raw_u8 = streams[nm].contiguous().view(torch.uint8).reshape(-1)
        sz = int(raw_u8.numel())
        if sz > 0 and (sz % align_bytes) == 0 and raw_u8.device == device:
            return raw_u8, ((nm, 0, sz),)
    cursor = 0
    offsets: list[tuple[str, int, int]] = []
    chunks: list[tuple[int, torch.Tensor]] = []
    for nm in ordered_names:
        raw_u8 = streams[nm].contiguous().view(torch.uint8).reshape(-1)
        off = _align_up(cursor, align_bytes)
        sz = int(raw_u8.numel())
        offsets.append((nm, off, sz))
        chunks.append((off, raw_u8))
        cursor = off + max(align_bytes, _align_up(sz, align_bytes))
    buf = torch.zeros((cursor,), dtype=torch.uint8, device=device)
    for off, raw_u8 in chunks:
        if raw_u8.numel() > 0:
            buf[off : off + int(raw_u8.numel())].copy_(raw_u8)
    return buf, tuple(offsets)


def _select_sparse_outliers_ternary_blk64(
    wb: torch.Tensor,
    k_out: int,
    v_blk: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Iterative greedy weighted residual-reduction sparse outlier selector for ternary bulk."""
    n, nb, _ = wb.shape
    v_w = v_blk.expand_as(wb)
    is_bulk = torch.ones((n, nb, 64), dtype=torch.bool, device=wb.device)
    picked: list[torch.Tensor] = []
    for _ in range(k_out):
        bulk_w_cur = torch.where(is_bulk, wb, torch.zeros_like(wb))
        _, sc_cur = _fit_ternary_blk64(bulk_w_cur, valid_mask=is_bulk, salience_v=v_blk)
        sc_u = sc_cur.unsqueeze(-1)
        q_cur = torch.where(
            sc_u > 0.0,
            torch.where(wb >= 0.5 * sc_u, sc_u, torch.where(wb <= -0.5 * sc_u, -sc_u, torch.zeros_like(wb))),
            torch.zeros_like(wb),
        )
        err = v_w * (wb - q_cur).pow(2)
        err = torch.where(is_bulk, err, torch.full_like(err, -1.0))
        idx_1 = err.argmax(dim=-1, keepdim=True)
        picked.append(idx_1)
        is_bulk.scatter_(dim=-1, index=idx_1, value=False)
    top_idx = torch.cat(picked, dim=-1)
    top_val = torch.gather(wb, dim=-1, index=top_idx)
    return top_idx, top_val, is_bulk


def _fit_lut2b_sparse_scale_blk64(
    wb: torch.Tensor,
    is_bulk: torch.Tensor,
    v_w: torch.Tensor,
    lut_f32: torch.Tensor,
    mids_f32: torch.Tensor,
    max_lvl: float,
    *,
    n_iters: int = 3,
) -> torch.Tensor:
    v_bulk = torch.where(is_bulk, v_w, torch.zeros_like(v_w))
    v_bulk_sum = v_bulk.sum(dim=-1).clamp_min(1e-12)
    bulk_rms = ((v_bulk * wb.pow(2)).sum(dim=-1) / v_bulk_sum).sqrt()
    sc_unit = (bulk_rms * (1.5104 / max_lvl)).clamp_min(1e-7)
    for _ in range(n_iters):
        q_all = lut_f32[torch.bucketize(wb / sc_unit.unsqueeze(-1), mids_f32)]
        den = (v_bulk * q_all.pow(2)).sum(dim=-1)
        num = (v_bulk * wb * q_all).sum(dim=-1)
        sc_unit = torch.where((den > 0.0) & (num > 0.0), num / den.clamp_min(1e-18), sc_unit).clamp_min(1e-7)
    return sc_unit


def _select_sparse_outliers_lut2b_blk64(
    wb: torch.Tensor,
    k_out: int,
    v_blk: torch.Tensor,
    lut_f32: torch.Tensor,
    mids_f32: torch.Tensor,
    max_lvl: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Iterative greedy weighted residual-reduction sparse outlier selector for lut2b bulk."""
    n, nb, _ = wb.shape
    v_w = v_blk.expand_as(wb)
    is_bulk = torch.ones((n, nb, 64), dtype=torch.bool, device=wb.device)
    picked: list[torch.Tensor] = []
    for _ in range(k_out):
        sc_unit = _fit_lut2b_sparse_scale_blk64(wb, is_bulk, v_w, lut_f32, mids_f32, max_lvl, n_iters=3)
        sc_u = sc_unit.unsqueeze(-1)
        q_cur = lut_f32[torch.bucketize(wb / sc_u, mids_f32)] * sc_u
        err = v_w * (wb - q_cur).pow(2)
        err = torch.where(is_bulk, err, torch.full_like(err, -1.0))
        idx_1 = err.argmax(dim=-1, keepdim=True)
        picked.append(idx_1)
        is_bulk.scatter_(dim=-1, index=idx_1, value=False)
    top_idx = torch.cat(picked, dim=-1)
    top_val = torch.gather(wb, dim=-1, index=top_idx)
    return top_idx, top_val, is_bulk


def pack_phase3_sub4_streams(
    w_f32: torch.Tensor,
    codec_expr: CodecExpr,
    *,
    fwht64_mat: torch.Tensor | None = None,
    copacked: bool = False,
    salience_d: torch.Tensor | None = None,
    salience_power: float = DEFAULT_SALIENCE_POWER,
    salience_clamp: tuple[float, float] = DEFAULT_SALIENCE_CLAMP,
) -> tuple[dict[str, torch.Tensor], tuple[str, ...]]:
    """Fast GPU packer for all SM 120 Phase-3 sub-4-bit codecs returning ``(stream_dict, ordered_names)``.

    Optional ``salience_d`` supplies positive post-transform RMS activation magnitudes
    ``d_j = sqrt(E[x_tilde_j^2])`` (shape ``[K]``, ``[nb, 64]``, ``[N, K]``, or ``[N, nb, 64]``)
    in the post-transform basis (post-``FWHT64`` when ``codec_expr`` carries ``OrthoWrap``):
      - Per-block weights ``v_j`` are formed via ``d_j^(2 * salience_power)``, normalized, clamped
        to ``salience_clamp``, and re-normalized to unit mean.
      - Sparse outlier selection uses iterative greedy weighted residual reduction
        ``err_j = v_j * (w_j - q_bulk_j)^2`` (preserving exact ``|w_j|`` top-k when ``salience_d=None``).
      - Ternary codecs (``trit5*``, ``bitplane_ternary*``, ``tq1_0*``, ``swar_tans_mr2x2``) solve
        the globally optimal closed-form weighted objective ``min sum_j v_j (r_j - alpha q_j)^2``.
      - Fixed-codebook LUT codecs (``lut2b_sparse_outlier``, ``lut2b``, ``lut3b``) solve weighted
        least-squares scales ``alpha* = sum(v r q) / sum(v q^2)`` over 3 Lloyd-Max iterations.

    When ``copacked=False``, emits separate streams matching legacy ``emit_sm120_sub4_i8_gemm_cuda``:
      - ``lut3b`` / ``lut2b``: ``data [N, nb, 24|16] u8``, ``lut [8|4] i8``, ``scale [N, nb] f16``.
      - ``trit5_mr2x2``: ``data [N, nb, 13] u8``, ``scale [N, nb] f16``.
      - ``swar_tans_mr2x2``: ``data [N, nb, 4] u32``, ``tans_states [N, nb] u32``, ``tans_lut [32] u32``, ``scale [N, nb] f16``.
      - ``trit5_sparse_outlier``: ``bulk_data [N, nb, 13] u8`` (``{-16,0,+16}`` i8), ``bulk_scale [N, nb] f16``,
        ``sp_idx [N, nb, k] u8``, ``sp_val [N, nb, k] i8`` (overwrite).
      - ``bitplane_ternary``: ``data [N, nb, 16] u8`` (interleaved ``[pos_u64, neg_u64]``), ``scale [N, nb] f16``.
      - ``bitplane_ternary_sparse_outlier``: ``bulk_data [N, nb, 16] u8`` (``{-16,0,+16}`` i8), ``bulk_scale [N, nb] f16``,
        ``sp_idx [N, nb, k] u8``, ``sp_val [N, nb, k] i8`` (overwrite).
      - ``lut2b_sparse_outlier``: ``bulk_data [N, nb, 16] u8``, ``bulk_lut [4] i8`` (``[-24,-8,8,24]``),
        ``bulk_scale [N, nb] f16``, ``sp_idx [N, nb, k] u8``, ``sp_val [N, nb, k] i8`` (overwrite).

    When ``copacked=True``, emits pinned K-tile-major ``copacked_64x64_v1`` (``("copack",)`` for
    ``trit5*`` / ``bitplane_ternary*`` / ``tq1_0*``, ``("copack", "bulk_lut")`` for ``lut2b_sparse_outlier``,
    ``("copack", "lut")`` for ``lut3b``/``lut2b``) with zero intra-tile padding and exact
    ``2.375 bpw`` for ``trit5_sparse_outlier(k=2)`` / ``2.75 bpw`` for ``bitplane_ternary_sparse_outlier(k=2)``.
    """
    if w_f32.ndim != 2:
        raise ValueError(f"pack_phase3_sub4_streams expects 2D weight [N, K], got {tuple(w_f32.shape)}")
    n, k = int(w_f32.shape[0]), int(w_f32.shape[1])
    if k <= 0 or (k % 64) != 0:
        raise ValueError(f"Phase-3 sub4 packing requires K divisible by 64, got {(n, k)}")
    if copacked:
        describe_copacked_64x64_layout(codec_expr, n, k)
    nb = k // 64
    core, ortho_steps = _unwrap_ortho_chain(codec_expr)

    with allow_compiler_frontend("sm120_moe_offload.pack_phase3_sub4"):
        w_work = w_f32.detach().to(torch.float32).contiguous()
        for idx_o, (rad_mask, tr_inv) in enumerate(ortho_steps):
            cached_m = _FWHT64_MAT_CACHE.get((_dev_cache_key(w_work.device), rad_mask & _MASK64, bool(tr_inv)))
            use_mat = fwht64_mat if (idx_o == 0 and fwht64_mat is not None and fwht64_mat is cached_m) else None
            w_work = fwht64_rademacher_gpu(w_work, rad_sign_mask=rad_mask, inverse=tr_inv, mat=use_mat)

        f16_max = float(torch.finfo(torch.float16).max)
        wb = w_work.reshape(n, nb, 64)
        _, v_blk = _prepare_salience_blk64(
            salience_d,
            n,
            nb,
            wb.device,
            salience_power=salience_power,
            salience_clamp=salience_clamp,
        )
        out_streams: dict[str, torch.Tensor] | None = None
        out_ordered: tuple[str, ...] = ()

        if isinstance(core, MixedRadixPack) and core.storage_packing in ("trit5", "tq1_0", "swar_tans", "bitplane2"):
            if core.scale_fmt != ScaleFmt.BLK64_FP16:
                raise NotImplementedError(
                    f"TODO: Phase-3 GPU packer requires ScaleFmt.BLK64_FP16 for {core.storage_packing!r}, got {core.scale_fmt!r}"
                )
            _, sc_f32 = _fit_ternary_blk64(wb, salience_v=v_blk)
            nonzero = wb.abs().amax(dim=-1) > 0.0
            scale_f16 = torch.where(nonzero, sc_f32.clamp(1e-7, f16_max), torch.zeros_like(sc_f32)).to(torch.float16).contiguous()
            sc_eff = scale_f16.to(torch.float32).unsqueeze(-1)
            trits = torch.where(
                sc_eff > 0.0,
                torch.where(wb >= 0.5 * sc_eff, 1, torch.where(wb <= -0.5 * sc_eff, -1, 0)),
                torch.zeros_like(wb, dtype=torch.int32),
            )
            if core.storage_packing == "trit5":
                out_streams = {"data": _pack_trit5_gpu(trits), "scale": scale_f16}
                out_ordered = ("data", "scale")
            elif core.storage_packing == "tq1_0":
                out_streams = {"data": _pack_tq1_0_gpu(trits), "scale": scale_f16}
                out_ordered = ("data", "scale")
            elif core.storage_packing == "bitplane2":
                out_streams = {"data": _pack_bitplane2_gpu(trits), "scale": scale_f16}
                out_ordered = ("data", "scale")
            else:
                words_u32, states_u32, lut_u32 = _pack_swar_tans_gpu(trits)
                out_streams = {"data": words_u32, "tans_states": states_u32, "tans_lut": lut_u32, "scale": scale_f16}
                out_ordered = ("data", "tans_states", "tans_lut", "scale")

        elif (
            isinstance(core, SparseOutlierSplit)
            and int(core.k_outliers) > 0
            and int(core.block_size) == 64
            and isinstance(core.outlier, CodecAtom)
            and core.outlier.kind == ATOM_INT8.kind
        ):
            k_out = int(core.k_outliers)
            block_nonzero = wb.abs().amax(dim=-1) > 0.0

            if isinstance(core.bulk, MixedRadixPack) and core.bulk.storage_packing in ("trit5", "tq1_0", "bitplane2"):
                if core.bulk.scale_fmt != ScaleFmt.BLK64_FP16:
                    raise NotImplementedError(
                        f"TODO: Phase-3 {core.bulk.storage_packing}_sparse_outlier requires ScaleFmt.BLK64_FP16, got {core.bulk.scale_fmt!r}"
                    )
                if v_blk is not None:
                    top_idx, top_val, is_bulk = _select_sparse_outliers_ternary_blk64(wb, k_out, v_blk)
                else:
                    top_idx = torch.topk(wb.abs(), k=k_out, dim=-1, largest=True, sorted=True).indices
                    top_val = torch.gather(wb, dim=-1, index=top_idx)
                    is_bulk = torch.ones((n, nb, 64), dtype=torch.bool, device=wb.device)
                    is_bulk.scatter_(dim=-1, index=top_idx, value=False)
                top_amax = top_val.abs().amax(dim=-1)
                bulk_w = wb.clone().scatter_(dim=-1, index=top_idx, value=0.0)
                _, sc_bulk_f32 = _fit_ternary_blk64(bulk_w, valid_mask=is_bulk, salience_v=v_blk)
                unit_sc = torch.maximum(sc_bulk_f32 / float(_TRIT5_SPARSE_SCALE_MUL), top_amax / 127.0)
                bulk_scale_f16 = torch.where(
                    block_nonzero, unit_sc.clamp(1e-7, f16_max), torch.zeros_like(unit_sc)
                ).to(torch.float16).contiguous()
                bs_eff = bulk_scale_f16.to(torch.float32).unsqueeze(-1)
                sc_tern = bs_eff * float(_TRIT5_SPARSE_SCALE_MUL)
                trits = torch.where(
                    (sc_tern > 0.0) & is_bulk,
                    torch.where(bulk_w >= 0.5 * sc_tern, 1, torch.where(bulk_w <= -0.5 * sc_tern, -1, 0)),
                    torch.zeros_like(wb, dtype=torch.int32),
                )
                sp_idx = top_idx.to(torch.uint8).contiguous()
                sp_val = torch.where(
                    bs_eff > 0.0,
                    torch.round(top_val / torch.where(bs_eff > 0.0, bs_eff, torch.ones_like(bs_eff))).clamp(-127.0, 127.0),
                    torch.zeros_like(top_val),
                ).to(torch.int8).contiguous()
                if core.bulk.storage_packing == "trit5":
                    bulk_packed = _pack_trit5_gpu(trits)
                elif core.bulk.storage_packing == "tq1_0":
                    bulk_packed = _pack_tq1_0_gpu(trits)
                else:
                    bulk_packed = _pack_bitplane2_gpu(trits)
                out_streams = {
                    "bulk_data": bulk_packed,
                    "bulk_scale": bulk_scale_f16,
                    "sp_idx": sp_idx,
                    "sp_val": sp_val,
                }
                out_ordered = ("bulk_data", "bulk_scale", "sp_idx", "sp_val")

            elif isinstance(core.bulk, StreamLutCode) and int(core.bulk.bits_per_index) == 2 and core.bulk.scale_fmt == ScaleFmt.BLK64_FP16:
                lut_i8, lut_f32, mids_f32 = _get_lut2b_sparse_gpu(wb.device)
                max_lvl = float(max(abs(x) for x in _LUT2B_SPARSE_LEVELS))
                v_w = v_blk.expand_as(wb) if v_blk is not None else torch.ones_like(wb)
                if v_blk is not None:
                    top_idx, top_val, is_bulk = _select_sparse_outliers_lut2b_blk64(
                        wb, k_out, v_blk, lut_f32, mids_f32, max_lvl
                    )
                else:
                    top_idx = torch.topk(wb.abs(), k=k_out, dim=-1, largest=True, sorted=True).indices
                    top_val = torch.gather(wb, dim=-1, index=top_idx)
                    is_bulk = torch.ones((n, nb, 64), dtype=torch.bool, device=wb.device)
                    is_bulk.scatter_(dim=-1, index=top_idx, value=False)
                top_amax = top_val.abs().amax(dim=-1)
                sc_unit = _fit_lut2b_sparse_scale_blk64(wb, is_bulk, v_w, lut_f32, mids_f32, max_lvl, n_iters=3)
                sc_unit = torch.maximum(sc_unit, top_amax / 127.0)
                bulk_scale_f16 = torch.where(
                    block_nonzero, sc_unit.clamp(1e-7, f16_max), torch.zeros_like(sc_unit)
                ).to(torch.float16).contiguous()
                bs_eff = bulk_scale_f16.to(torch.float32).unsqueeze(-1)
                safe_bs = torch.where(bs_eff > 0.0, bs_eff, torch.ones_like(bs_eff))
                idxs = torch.bucketize(wb / safe_bs, mids_f32)
                sp_idx = top_idx.to(torch.uint8).contiguous()
                sp_val = torch.where(
                    bs_eff > 0.0,
                    torch.round(top_val / safe_bs).clamp(-127.0, 127.0),
                    torch.zeros_like(top_val),
                ).to(torch.int8).contiguous()
                out_streams = {
                    "bulk_data": _pack_2b_indices_gpu(idxs),
                    "bulk_lut": lut_i8.contiguous(),
                    "bulk_scale": bulk_scale_f16,
                    "sp_idx": sp_idx,
                    "sp_val": sp_val,
                }
                out_ordered = ("bulk_data", "bulk_lut", "bulk_scale", "sp_idx", "sp_val")

        elif (
            isinstance(core, StreamLutCode)
            and int(core.stages) == 1
            and int(core.group_dim) == 1
            and int(core.bits_per_index) in (2, 3)
            and core.codebook_codomain == ExecCodomain.I8
            and core.scale_fmt == ScaleFmt.BLK64_FP16
            and not core.entropy_wrap
            and not core.lattice_coset
        ):
            bits = int(core.bits_per_index)
            lut_i8, lut_f32, mids_f32, max_lvl, outer_sigma = _get_stream_lut_gpu(wb.device, bits)
            amax = wb.abs().amax(dim=-1)
            nonzero = amax > 0.0
            v_w = v_blk.expand_as(wb) if v_blk is not None else torch.ones_like(wb)
            v_sum = v_w.sum(dim=-1).clamp_min(1e-12)
            rms = ((v_w * wb.pow(2)).sum(dim=-1) / v_sum).sqrt()
            sc_ls = (rms * (outer_sigma / max_lvl)).clamp_min(1e-7)
            for _ in range(3):
                q_all = lut_f32[torch.bucketize(wb / sc_ls.unsqueeze(-1), mids_f32)]
                den = (v_w * q_all.pow(2)).sum(dim=-1)
                num = (v_w * wb * q_all).sum(dim=-1)
                sc_ls = torch.where((den > 0.0) & (num > 0.0), num / den.clamp_min(1e-18), sc_ls).clamp_min(1e-7)
            sc_abs = (amax / max_lvl).clamp_min(1e-7)
            sc_ls_q = torch.where(nonzero, sc_ls.clamp(1e-7, f16_max), torch.zeros_like(sc_ls)).to(torch.float16)
            sc_abs_q = torch.where(nonzero, sc_abs.clamp(1e-7, f16_max), torch.zeros_like(sc_abs)).to(torch.float16)
            sf_ls = sc_ls_q.to(torch.float32).unsqueeze(-1)
            sf_abs = sc_abs_q.to(torch.float32).unsqueeze(-1)
            q_ls = lut_f32[torch.bucketize(wb / torch.where(sf_ls > 0.0, sf_ls, torch.ones_like(sf_ls)), mids_f32)] * sf_ls
            q_abs = lut_f32[torch.bucketize(wb / torch.where(sf_abs > 0.0, sf_abs, torch.ones_like(sf_abs)), mids_f32)] * sf_abs
            err_ls = (v_w * (wb - q_ls).pow(2)).sum(dim=-1)
            err_abs = (v_w * (wb - q_abs).pow(2)).sum(dim=-1)
            scale_f16 = torch.where(err_abs < err_ls, sc_abs_q, sc_ls_q).contiguous()
            sf_eff = scale_f16.to(torch.float32).unsqueeze(-1)
            safe_sf = torch.where(sf_eff > 0.0, sf_eff, torch.ones_like(sf_eff))
            idxs = torch.bucketize(wb / safe_sf, mids_f32)
            packed_data = _pack_2b_indices_gpu(idxs) if bits == 2 else _pack_3b_indices_gpu(idxs)
            out_streams = {
                "data": packed_data,
                "lut": lut_i8.contiguous(),
                "scale": scale_f16,
            }
            out_ordered = ("data", "lut", "scale")

        if out_streams is None:
            if salience_d is not None:
                raise NotImplementedError(
                    f"TODO: salience-weighted Phase-3 sub4 packing is not implemented for codec {codec_expr!r}"
                )
            from .codec_optimizer import _pack_streams_recursive

            streams: dict[str, torch.Tensor] = {}
            _pack_streams_recursive(w_work, core, "", streams, absorb_fwht64=False)
            from .codec_micro_ir import lower_codec_expr

            ordered = [
                sp.name
                for sp in lower_codec_expr(core, direction=Direction.DECODE, skip_fwht=True).inputs
                if not sp.is_scalar and sp.name in streams
            ]
            ordered.extend(k_nm for k_nm in streams if k_nm not in ordered)
            out_streams = streams
            out_ordered = tuple(ordered)

        if copacked:
            return copack_phase3_streams_64x64(out_streams, codec_expr, (n, k))
        return out_streams, out_ordered


def pack_phase3_sub4_tensor(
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
    """Pack a 2D weight matrix into a 256B-aligned SM 120 Phase-3 sub-4-bit blob + stream offsets.

    When ``copacked=None`` (default), automatically uses ``copacked_64x64_v1`` whenever the codec
    and ``(N, K)`` shape satisfy ``N % 64 == 0 and K % 64 == 0``.
    """
    with allow_compiler_frontend("sm120_moe_offload.pack_phase3_tensor"):
        eff_copacked = (
            can_copack_phase3_codec(codec_expr, (int(w_f32.shape[0]), int(w_f32.shape[1])))
            if copacked is None
            else bool(copacked)
        )
        streams, ordered = pack_phase3_sub4_streams(
            w_f32,
            codec_expr,
            fwht64_mat=fwht64_mat,
            copacked=eff_copacked,
            salience_d=salience_d,
            salience_power=salience_power,
            salience_clamp=salience_clamp,
        )
        return _assemble_aligned_streams_u8(streams, ordered, align_bytes=align_bytes, device=w_f32.device)


def dequant_phase3_sub4_streams(
    streams: Mapping[str, torch.Tensor],
    codec_expr: CodecExpr,
    shape: tuple[int, int],
    *,
    fwht64_mat: torch.Tensor | None = None,
) -> torch.Tensor:
    """Bit-exact GPU dequantizer matching ``pack_phase3_sub4_streams`` (both separate & ``copacked_64x64_v1``)."""
    n, k = int(shape[0]), int(shape[1])
    if k <= 0 or (k % 64) != 0:
        raise ValueError(f"dequant_phase3_sub4_streams requires K divisible by 64, got {shape}")
    if "copack" in streams:
        streams = uncopack_phase3_streams_64x64(streams, codec_expr, (n, k))
    nb = k // 64
    core, ortho_steps = _unwrap_ortho_chain(codec_expr)

    with allow_compiler_frontend("sm120_moe_offload.dequant_phase3"):
        if isinstance(core, MixedRadixPack) and core.storage_packing in ("trit5", "tq1_0", "swar_tans", "bitplane2"):
            sc = streams["scale"].contiguous().view(torch.uint8).view(torch.float16).reshape(n, nb).to(torch.float32)
            if core.storage_packing == "trit5":
                q_i8 = _unpack_trit5_gpu(streams["data"].contiguous().view(torch.uint8), n, nb)
            elif core.storage_packing == "tq1_0":
                q_i8 = _unpack_tq1_0_gpu(streams["data"].contiguous().view(torch.uint8), n, nb)
            elif core.storage_packing == "bitplane2":
                q_i8 = _unpack_bitplane2_gpu(streams["data"].contiguous().view(torch.uint8), n, nb)
            else:
                q_i8 = _unpack_swar_tans_gpu(streams["data"], streams["tans_states"], streams["tans_lut"], n, nb)
            w_rot = (q_i8.to(torch.float32) * sc.unsqueeze(-1)).reshape(n, k)
        elif (
            isinstance(core, SparseOutlierSplit)
            and int(core.k_outliers) > 0
            and int(core.block_size) == 64
            and isinstance(core.outlier, CodecAtom)
            and core.outlier.kind == ATOM_INT8.kind
        ):
            k_out = int(core.k_outliers)
            sc = streams["bulk_scale"].contiguous().view(torch.uint8).view(torch.float16).reshape(n, nb).to(torch.float32)
            sp_idx = streams["sp_idx"].contiguous().view(torch.uint8).reshape(n, nb, k_out).to(torch.long)
            sp_val = streams["sp_val"].contiguous().view(torch.uint8).view(torch.int8).reshape(n, nb, k_out)
            if isinstance(core.bulk, MixedRadixPack) and core.bulk.storage_packing in ("trit5", "tq1_0", "bitplane2"):
                bulk_u8 = streams["bulk_data"].contiguous().view(torch.uint8)
                if core.bulk.storage_packing == "trit5":
                    trits = _unpack_trit5_gpu(bulk_u8, n, nb)
                elif core.bulk.storage_packing == "tq1_0":
                    trits = _unpack_tq1_0_gpu(bulk_u8, n, nb)
                else:
                    trits = _unpack_bitplane2_gpu(bulk_u8, n, nb)
                q_i8 = (trits.to(torch.int32) * _TRIT5_SPARSE_SCALE_MUL).to(torch.int8)
            elif isinstance(core.bulk, StreamLutCode) and int(core.bulk.bits_per_index) == 2:
                idxs = _unpack_2b_indices_gpu(streams["bulk_data"].contiguous().view(torch.uint8), n, nb)
                lut_i8 = streams["bulk_lut"].contiguous().view(torch.uint8).view(torch.int8).reshape(-1)
                q_i8 = lut_i8[idxs].to(torch.int8)
            else:
                raise NotImplementedError(f"TODO: dequant_phase3_sub4_streams unsupported sparse bulk {core.bulk!r}")
            q_i8 = q_i8.clone().scatter_(dim=-1, index=sp_idx, src=sp_val)
            w_rot = (q_i8.to(torch.float32) * sc.unsqueeze(-1)).reshape(n, k)
        elif isinstance(core, StreamLutCode) and int(core.bits_per_index) in (2, 3) and core.scale_fmt == ScaleFmt.BLK64_FP16:
            data_u8 = streams["data"].contiguous().view(torch.uint8)
            idxs = _unpack_2b_indices_gpu(data_u8, n, nb) if int(core.bits_per_index) == 2 else _unpack_3b_indices_gpu(data_u8, n, nb)
            lut_i8 = streams["lut"].contiguous().view(torch.uint8).view(torch.int8).reshape(-1)
            sc = streams["scale"].contiguous().view(torch.uint8).view(torch.float16).reshape(n, nb).to(torch.float32)
            w_rot = (lut_i8[idxs].to(torch.float32) * sc.unsqueeze(-1)).reshape(n, k)
        else:
            raise NotImplementedError(f"TODO: dequant_phase3_sub4_streams unsupported codec {codec_expr!r}")

        w_hat = w_rot
        for rad_mask, tr_inv in reversed(ortho_steps):
            inv_flag = not tr_inv
            cached_m = _FWHT64_MAT_CACHE.get((_dev_cache_key(w_hat.device), rad_mask & _MASK64, bool(inv_flag)))
            use_mat = fwht64_mat if (fwht64_mat is not None and fwht64_mat is cached_m) else None
            w_hat = fwht64_rademacher_gpu(w_hat, rad_sign_mask=rad_mask, inverse=inv_flag, mat=use_mat)
        return w_hat.contiguous()


def measure_phase3_sub4_snr(
    w_f32: torch.Tensor,
    codec_expr: CodecExpr,
    *,
    align_bytes: int = _ALIGN_BYTES,
    copacked: bool | None = None,
    salience_d: torch.Tensor | None = None,
    salience_power: float = DEFAULT_SALIENCE_POWER,
    salience_clamp: tuple[float, float] = DEFAULT_SALIENCE_CLAMP,
) -> dict[str, float]:
    """Pack and bit-exact-dequantize ``w_f32`` with ``codec_expr``, returning realized_bpe, snr_db, rel_rmse, and pack_ms."""
    with allow_compiler_frontend("sm120_moe_offload.measure_phase3_snr"):
        wf = w_f32.detach().to(torch.float32).contiguous()
        n, k = int(wf.shape[0]), int(wf.shape[1])
        if wf.device.type == "cuda":
            torch.cuda.synchronize(wf.device)
        t0 = time.perf_counter()
        blob, s_offs = pack_phase3_sub4_tensor(
            wf,
            codec_expr,
            align_bytes=align_bytes,
            copacked=copacked,
            salience_d=salience_d,
            salience_power=salience_power,
            salience_clamp=salience_clamp,
        )
        if wf.device.type == "cuda":
            torch.cuda.synchronize(wf.device)
        pack_ms = (time.perf_counter() - t0) * 1000.0
        smap = {sn: blob[so : so + sl] for sn, so, sl in s_offs}
        w_hat = dequant_phase3_sub4_streams(smap, codec_expr, (n, k))
        err2 = float((wf - w_hat).pow(2).sum().item())
        sig2 = float(wf.pow(2).sum().item())
        rel_rmse = math.sqrt(err2 / max(sig2, 1e-18)) if sig2 > 0.0 else 0.0
        snr_db = 99.0 if err2 <= 1e-18 else 10.0 * math.log10(max(sig2, 1e-18) / err2)
        payload_bytes = sum(int(sl) for _, _, sl in s_offs)
        realized_bpe = (8.0 * float(payload_bytes)) / float(max(1, n * k))
        return {
            "realized_bpe": realized_bpe,
            "snr_db": snr_db,
            "rel_rmse": rel_rmse,
            "payload_bytes": float(payload_bytes),
            "aligned_blob_bytes": float(int(blob.numel())),
            "pack_ms": pack_ms,
        }


def _parse_metadata_bool(meta: Mapping[str, str], key: str, path: Path) -> bool:
    if key not in meta:
        raise ValueError(f"Salience file {path} missing required metadata key {key!r}")
    raw = str(meta[key]).strip().lower()
    if raw in ("true", "1", "yes"):
        return True
    if raw in ("false", "0", "no"):
        return False
    raise ValueError(f"Salience file {path} has invalid boolean metadata {key}={meta[key]!r}")


class MoESalienceTable:
    """Validated post-transform activation RMS salience table for MoE sub-4 quantization."""

    def __init__(
        self,
        *,
        path: Path,
        sha256: str,
        fwht64: bool,
        rad_mask: int,
        w13_d: torch.Tensor,
        w2_d: torch.Tensor,
        metadata: Mapping[str, str],
        w2_count: torch.Tensor | None = None,
        w2_layer_mean_d: torch.Tensor | None = None,
        w2_mode: SalienceW2ModeKind = DEFAULT_SALIENCE_W2_MODE,
        w2_prior_tokens: float = DEFAULT_SALIENCE_W2_PRIOR_TOKENS,
    ) -> None:
        self.path: Path = path
        self.sha256: str = sha256
        self.fwht64: bool = bool(fwht64)
        self.rad_mask: int = int(rad_mask) & _MASK64
        self.w13_d: torch.Tensor = w13_d
        self.w2_d: torch.Tensor = w2_d
        self.w2_count: torch.Tensor | None = w2_count
        self.w2_layer_mean_d: torch.Tensor | None = w2_layer_mean_d
        self.metadata: dict[str, str] = dict(metadata)
        self.num_layers: int = int(w13_d.shape[0])
        self.hidden_dim: int = int(w13_d.shape[1])
        self.num_experts: int = int(w2_d.shape[1])
        self.inter_dim: int = int(w2_d.shape[2])
        self.w2_mode: SalienceW2ModeKind = normalize_salience_w2_mode(w2_mode)
        prior_req = float(w2_prior_tokens)
        if not (math.isfinite(prior_req) and prior_req >= 0.0):
            raise ValueError(f"w2_prior_tokens must be finite and >= 0, got {w2_prior_tokens!r}")
        raw_stored_prior = self.metadata.get("prior_tokens")
        if raw_stored_prior is not None and str(raw_stored_prior).strip():
            stored_prior = float(str(raw_stored_prior).strip())
        else:
            stored_prior = 0.0
        self.stored_prior_tokens: float = max(0.0, stored_prior)
        self.w2_prior_tokens: float = prior_req
        if self.w2_mode == "layer_mean" and self.w2_layer_mean_d is None:
            raise ValueError(
                f"Salience file {self.path} has no 'w2_layer_mean_d' tensor required for w2_mode='layer_mean'"
            )
        self._w13_dev_cache: dict[tuple[int, int], torch.Tensor] = {}
        self._w2_layer_mean_dev_cache: dict[tuple[int, int], torch.Tensor] = {}
        self._lock = threading.Lock()

    def validate_layers(self, layers: Sequence[int]) -> None:
        bad = [int(li) for li in layers if not (0 <= int(li) < self.num_layers)]
        if bad:
            raise ValueError(
                f"Salience table {self.path} covers layers 0..{self.num_layers - 1}, "
                f"missing requested layers {bad[:8]}"
            )

    def get_layer_w13_d(self, layer: int, device: torch.device) -> torch.Tensor:
        li = int(layer)
        if not (0 <= li < self.num_layers):
            raise IndexError(f"Salience layer {li} out of range [0, {self.num_layers})")
        key = (li, _dev_cache_key(device))
        with self._lock:
            cached = self._w13_dev_cache.get(key)
            if cached is not None and cached.device == device:
                return cached
        with allow_compiler_frontend("sm120_moe_offload.salience_w13"):
            t = self.w13_d[li].to(device=device, dtype=torch.float32).contiguous()
        with self._lock:
            self._w13_dev_cache[key] = t
        return t

    def _get_layer_w2_mean_d(self, li: int, device: torch.device) -> torch.Tensor:
        assert self.w2_layer_mean_d is not None
        key = (li, _dev_cache_key(device))
        with self._lock:
            cached = self._w2_layer_mean_dev_cache.get(key)
            if cached is not None and cached.device == device:
                return cached
        with allow_compiler_frontend("sm120_moe_offload.salience_w2_mean"):
            t = self.w2_layer_mean_d[li].to(device=device, dtype=torch.float32).contiguous()
        with self._lock:
            self._w2_layer_mean_dev_cache[key] = t
        return t

    def get_layer_w2_d(self, layer: int, device: torch.device) -> torch.Tensor:
        li = int(layer)
        if not (0 <= li < self.num_layers):
            raise IndexError(f"Salience layer {li} out of range [0, {self.num_layers})")
        if self.w2_mode == "layer_mean":
            mu = self._get_layer_w2_mean_d(li, device)
            return mu.unsqueeze(0).expand(self.num_experts, self.inter_dim)
        with allow_compiler_frontend("sm120_moe_offload.salience_w2_layer"):
            d0 = self.w2_d[li].to(device=device, dtype=torch.float32)
            if (
                self.w2_prior_tokens > self.stored_prior_tokens
                and self.w2_count is not None
                and self.w2_layer_mean_d is not None
            ):
                mu = self._get_layer_w2_mean_d(li, device).unsqueeze(0)
                c = self.w2_count[li].to(device=device, dtype=torch.float32).clamp_min(0.0).unsqueeze(-1)
                p0 = self.stored_prior_tokens
                p1 = self.w2_prior_tokens
                v_new = ((c + p0) * (d0 * d0) + (p1 - p0) * (mu * mu)) / (c + p1).clamp_min(1.0)
                return torch.sqrt(v_new.clamp_min(1e-12)).contiguous()
            return d0.contiguous()

    def get_expert_w2_d(self, layer: int, expert_id: int, device: torch.device) -> torch.Tensor:
        li, ei = int(layer), int(expert_id)
        if not (0 <= li < self.num_layers):
            raise IndexError(f"Salience layer {li} out of range [0, {self.num_layers})")
        if not (0 <= ei < self.num_experts):
            raise IndexError(f"Salience expert {ei} out of range [0, {self.num_experts})")
        if self.w2_mode == "layer_mean":
            return self._get_layer_w2_mean_d(li, device)
        with allow_compiler_frontend("sm120_moe_offload.salience_w2_expert"):
            d0 = self.w2_d[li, ei].to(device=device, dtype=torch.float32)
            if (
                self.w2_prior_tokens > self.stored_prior_tokens
                and self.w2_count is not None
                and self.w2_layer_mean_d is not None
            ):
                mu = self._get_layer_w2_mean_d(li, device)
                c = max(0.0, float(self.w2_count[li, ei].item()))
                p0 = self.stored_prior_tokens
                p1 = self.w2_prior_tokens
                v_new = ((c + p0) * (d0 * d0) + (p1 - p0) * (mu * mu)) / max(1.0, c + p1)
                return torch.sqrt(v_new.clamp_min(1e-12)).contiguous()
            return d0.contiguous()

    def clear_device_cache(self) -> None:
        with self._lock:
            self._w13_dev_cache.clear()
            self._w2_layer_mean_dev_cache.clear()


def load_moe_salience_table(
    path: str | Path,
    *,
    expected_fwht64: bool,
    expected_rad_mask: int | None = None,
    expected_hidden_dim: int | None = None,
    expected_inter_dim: int | None = None,
    expected_num_experts: int | None = None,
    expected_layers: Sequence[int] | None = None,
    w2_mode: SalienceW2ModeKind = DEFAULT_SALIENCE_W2_MODE,
    w2_prior_tokens: float = DEFAULT_SALIENCE_W2_PRIOR_TOKENS,
) -> MoESalienceTable:
    """Load and strictly validate an offline MoE salience safetensors file (zero silent fallbacks)."""
    from safetensors import safe_open

    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Salience safetensors file not found: {p}")

    h = hashlib.sha256()
    with p.open("rb") as fh:
        while True:
            chunk = fh.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    sha256_hex = h.hexdigest()

    with safe_open(str(p), framework="pt", device="cpu") as sf:
        meta = dict(sf.metadata() or {})
        file_fwht64 = _parse_metadata_bool(meta, "fwht64", p)
        if file_fwht64 != bool(expected_fwht64):
            raise ValueError(
                f"Salience metadata fwht64 mismatch in {p}: file has fwht64={file_fwht64}, "
                f"but packing requested fwht64={bool(expected_fwht64)}"
            )
        raw_mask = meta.get("rad_mask")
        if file_fwht64:
            if raw_mask is None or not str(raw_mask).strip():
                raise ValueError(f"Salience file {p} has fwht64=true but is missing 'rad_mask' metadata")
            try:
                file_rad_mask = int(str(raw_mask).strip(), 0) & _MASK64
            except ValueError as exc:
                raise ValueError(f"Salience file {p} has unparseable rad_mask={raw_mask!r}") from exc
            exp_mask = (
                (int(RAD_FWHT64_BASIS.rad_sign_mask) & _MASK64)
                if expected_rad_mask is None
                else (int(expected_rad_mask) & _MASK64)
            )
            if file_rad_mask != exp_mask:
                raise ValueError(
                    f"Salience metadata rad_mask mismatch in {p}: file has 0x{file_rad_mask:016x}, "
                    f"expected 0x{exp_mask:016x}"
                )
        else:
            file_rad_mask = 0 if not raw_mask else (int(str(raw_mask).strip(), 0) & _MASK64)

        keys = set(sf.keys())
        for req_k in ("w13_d", "w2_d"):
            if req_k not in keys:
                raise KeyError(f"Salience file {p} missing required tensor {req_k!r} (found {sorted(keys)})")
        with allow_compiler_frontend("sm120_moe_offload.load_salience"):
            w13_raw = sf.get_tensor("w13_d")
            w2_raw = sf.get_tensor("w2_d")
            w2_count_raw = sf.get_tensor("w2_count") if "w2_count" in keys else None
            w2_mean_raw = sf.get_tensor("w2_layer_mean_d") if "w2_layer_mean_d" in keys else None

    if w13_raw.ndim != 2:
        raise ValueError(f"Salience tensor 'w13_d' in {p} must be 2D [L, H], got {tuple(w13_raw.shape)}")
    if w2_raw.ndim != 3:
        raise ValueError(f"Salience tensor 'w2_d' in {p} must be 3D [L, E, I], got {tuple(w2_raw.shape)}")
    n_layers, h_dim = int(w13_raw.shape[0]), int(w13_raw.shape[1])
    n_layers_2, n_exp, i_dim = int(w2_raw.shape[0]), int(w2_raw.shape[1]), int(w2_raw.shape[2])
    if n_layers <= 0 or n_layers != n_layers_2:
        raise ValueError(
            f"Salience layer count mismatch in {p}: w13_d has {n_layers}, w2_d has {n_layers_2}"
        )
    if h_dim <= 0 or (h_dim % 64) != 0 or i_dim <= 0 or (i_dim % 64) != 0:
        raise ValueError(
            f"Salience dimensions in {p} must be positive multiples of 64, got hidden={h_dim}, inter={i_dim}"
        )
    if expected_hidden_dim is not None and h_dim != int(expected_hidden_dim):
        raise ValueError(
            f"Salience hidden_dim mismatch in {p}: file has {h_dim}, expected {int(expected_hidden_dim)}"
        )
    if expected_inter_dim is not None and i_dim != int(expected_inter_dim):
        raise ValueError(
            f"Salience inter_dim mismatch in {p}: file has {i_dim}, expected {int(expected_inter_dim)}"
        )
    if expected_num_experts is not None and n_exp != int(expected_num_experts):
        raise ValueError(
            f"Salience num_experts mismatch in {p}: file has {n_exp}, expected {int(expected_num_experts)}"
        )

    w2_count_keep: torch.Tensor | None = None
    w2_mean_keep: torch.Tensor | None = None
    with allow_compiler_frontend("sm120_moe_offload.validate_salience"):
        w13_f32 = w13_raw.to(dtype=torch.float32).contiguous()
        if not bool(torch.isfinite(w13_f32).all().item()):
            raise ValueError(f"Salience tensor 'w13_d' in {p} contains non-finite values")
        if bool((w13_f32 < 0.0).any().item()):
            raise ValueError(f"Salience tensor 'w13_d' in {p} contains negative values")
        if not bool((w13_f32.amax(dim=-1) > 0.0).all().item()):
            raise ValueError(f"Salience tensor 'w13_d' in {p} contains an all-zero layer")

        w2_keep = (
            w2_raw.contiguous()
            if w2_raw.dtype in (torch.float16, torch.float32)
            else w2_raw.to(dtype=torch.float32).contiguous()
        )
        if not bool(torch.isfinite(w2_keep).all().item()):
            raise ValueError(f"Salience tensor 'w2_d' in {p} contains non-finite values")
        if bool((w2_keep < 0.0).any().item()):
            raise ValueError(f"Salience tensor 'w2_d' in {p} contains negative values")
        if not bool((w2_keep.amax(dim=-1) > 0.0).all().item()):
            raise ValueError(f"Salience tensor 'w2_d' in {p} contains an all-zero expert")

        if w2_count_raw is not None:
            if tuple(int(s) for s in w2_count_raw.shape) != (n_layers, n_exp):
                raise ValueError(
                    f"Salience tensor 'w2_count' in {p} must have shape {(n_layers, n_exp)}, "
                    f"got {tuple(w2_count_raw.shape)}"
                )
            w2_count_keep = w2_count_raw.to(dtype=torch.int64).contiguous()
            if bool((w2_count_keep < 0).any().item()):
                raise ValueError(f"Salience tensor 'w2_count' in {p} contains negative counts")

        if w2_mean_raw is not None:
            if tuple(int(s) for s in w2_mean_raw.shape) != (n_layers, i_dim):
                raise ValueError(
                    f"Salience tensor 'w2_layer_mean_d' in {p} must have shape {(n_layers, i_dim)}, "
                    f"got {tuple(w2_mean_raw.shape)}"
                )
            w2_mean_keep = w2_mean_raw.to(dtype=torch.float32).contiguous()
            if not bool(torch.isfinite(w2_mean_keep).all().item()):
                raise ValueError(f"Salience tensor 'w2_layer_mean_d' in {p} contains non-finite values")
            if bool((w2_mean_keep < 0.0).any().item()):
                raise ValueError(f"Salience tensor 'w2_layer_mean_d' in {p} contains negative values")
            if not bool((w2_mean_keep.amax(dim=-1) > 0.0).all().item()):
                raise ValueError(f"Salience tensor 'w2_layer_mean_d' in {p} contains an all-zero layer")

    tbl = MoESalienceTable(
        path=p,
        sha256=sha256_hex,
        fwht64=file_fwht64,
        rad_mask=file_rad_mask,
        w13_d=w13_f32,
        w2_d=w2_keep,
        metadata=meta,
        w2_count=w2_count_keep,
        w2_layer_mean_d=w2_mean_keep,
        w2_mode=w2_mode,
        w2_prior_tokens=w2_prior_tokens,
    )
    if expected_layers is not None:
        tbl.validate_layers(expected_layers)
    return tbl


class _MoEIoUringBackend:
    """Explicit raw Linux io_uring batch reader reusing ``engram_io_uring.c`` (zero silent downgrade)."""

    def __init__(
        self,
        *,
        queue_depth: int = 256,
        compiler_bin: str | None = None,
        cache_dir: str | Path | None = None,
    ) -> None:
        from .engram_ssd_offload import _EngramIoReadReq, load_engram_io_uring_lib

        if queue_depth < 1 or queue_depth > 32768:
            raise ValueError(f"io_uring queue_depth must be in [1, 32768], got {queue_depth}")
        self._req_cls = _EngramIoReadReq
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
                "refusing silent fallback to pread."
            )
        self._lock = threading.Lock()
        self._req_buf_cap = 0
        self._req_buf: Any = None
        self._closed = False

    def read_batch(
        self,
        requests: Sequence[tuple[int, int, int, int]],
        dst_base_ptr: int,
    ) -> None:
        """Execute batch reads ``(fd, file_offset, nbytes, dst_byte_offset)`` straight into ``dst_base_ptr``."""
        n = len(requests)
        if n == 0:
            return
        if self._closed or not self._handle.value:
            raise RuntimeError("MoE io_uring backend is closed")
        with self._lock:
            if n > self._req_buf_cap:
                new_cap = max(n, self._req_buf_cap * 2, 64)
                self._req_buf = (self._req_cls * new_cap)()
                self._req_buf_cap = new_cap
            req_arr = self._req_buf
            for i, (fd, off, nbytes, dst_off) in enumerate(requests):
                r = req_arr[i]
                r.fd = int(fd)
                r.nbytes = int(nbytes)
                r.offset = int(off)
                r.dst_ptr = int(dst_base_ptr) + int(dst_off)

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
                    f"MoE io_uring read_batch failed at request {failed_idx.value}/{n} "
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


class _MoEPreadBackend:
    """Zero-copy multi-threaded ``libc.pread`` batch reader directly into pinned DDR5."""

    def __init__(self, *, num_threads: int = 4) -> None:
        if num_threads < 1:
            raise ValueError(f"io_threads must be >= 1, got {num_threads}")
        libc = ctypes.CDLL(None, use_errno=True)
        pread_fn = libc.pread
        pread_fn.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int64]
        pread_fn.restype = ctypes.c_ssize_t
        self._pread = pread_fn
        self._num_threads = int(num_threads)
        self._pool = ThreadPoolExecutor(max_workers=self._num_threads, thread_name_prefix="moe-pread")
        self._closed = False

    def _pread_into(self, fd: int, off: int, nbytes: int, dst_ptr: int) -> None:
        done = 0
        while done < nbytes:
            ctypes.set_errno(0)
            got = int(self._pread(int(fd), ctypes.c_void_p(dst_ptr + done), int(nbytes - done), int(off + done)))
            if got < 0:
                eno = ctypes.get_errno()
                if eno == errno.EINTR:
                    continue
                raise OSError(eno, os.strerror(eno), f"pread(fd={fd}, offset={off + done}, len={nbytes - done})")
            if got == 0:
                raise OSError(
                    errno.EIO,
                    f"Short pread EOF on fd={fd} at offset={off + done}: got {done} of {nbytes} bytes",
                )
            done += got

    def read_batch(
        self,
        requests: Sequence[tuple[int, int, int, int]],
        dst_base_ptr: int,
    ) -> None:
        n = len(requests)
        if n == 0:
            return
        if self._closed:
            raise RuntimeError("MoE pread backend is closed")

        base_p = int(dst_base_ptr)

        def _worker(lo: int, hi: int) -> None:
            for idx in range(lo, hi):
                fd, off, nbytes, dst_off = requests[idx]
                self._pread_into(fd, off, nbytes, base_p + int(dst_off))

        workers = min(self._num_threads, n)
        if workers == 1:
            _worker(0, n)
            return
        chunk = (n + workers - 1) // workers
        futs = [self._pool.submit(_worker, start, min(n, start + chunk)) for start in range(0, n, chunk)]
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


@dataclass(frozen=True)
class _Mxfp4SlotLayout:
    tensor_offsets: tuple[int, ...]   # 6 aligned byte offsets inside slot
    tensor_nbytes: tuple[int, ...]    # 6 exact payload byte lengths
    tensor_shapes: tuple[tuple[int, int], ...]  # 6 (rows, cols) raw safetensors shapes
    w1_shape: tuple[int, int]         # unpacked logical (N, K)
    w3_shape: tuple[int, int]
    w2_shape: tuple[int, int]
    payload_bytes: int
    slot_bytes: int


@dataclass(frozen=True)
class _Sub4SlotLayout:
    codec_expr: CodecExpr
    sub4_codec_name: str
    uses_fwht64: bool
    proj_offsets: dict[str, int]
    proj_nbytes: dict[str, int]
    proj_stream_offsets: dict[str, tuple[tuple[str, int, int], ...]]
    w1_shape: tuple[int, int]
    w3_shape: tuple[int, int]
    w2_shape: tuple[int, int]
    payload_bytes_unaligned: int
    realized_bpe: float
    slot_bytes: int
    codec_digest: bytes
    codec_digest_hex: str
    layout_id: str = SEPARATE_STREAMS_LAYOUT_ID
    copacked: bool = False
    proj_copack_specs: dict[str, Copacked64x64TileLayout] | None = None


def _mxfp4_layout_digest(lay: _Mxfp4SlotLayout) -> tuple[bytes, str]:
    payload = json.dumps(
        {
            "fmt": "mxfp4_v2",
            "tensor_offsets": list(lay.tensor_offsets),
            "tensor_nbytes": list(lay.tensor_nbytes),
            "tensor_shapes": [list(s) for s in lay.tensor_shapes],
            "w1_shape": list(lay.w1_shape),
            "w3_shape": list(lay.w3_shape),
            "w2_shape": list(lay.w2_shape),
            "payload_bytes": int(lay.payload_bytes),
            "slot_bytes": int(lay.slot_bytes),
        },
        sort_keys=True,
    ).encode("utf-8")
    dig = hashlib.sha256(payload).digest()
    return dig[:16], dig.hex()


def _probe_sub4_slot_layout(
    mxfp4_layout: _Mxfp4SlotLayout,
    expr: CodecExpr,
    *,
    codec_name: str,
    uses_fwht64: bool,
    device: torch.device,
    fwht64_mat: torch.Tensor | None = None,
    copacked: bool | None = None,
) -> _Sub4SlotLayout:
    w1_sh = mxfp4_layout.w1_shape
    w3_sh = mxfp4_layout.w3_shape
    w2_sh = mxfp4_layout.w2_shape
    dev = require_sm120_cuda(device)
    eff_copacked = (
        can_copack_phase3_codec(expr, (w1_sh, w3_sh, w2_sh))
        if copacked is None
        else bool(copacked)
    )
    proj_copack_specs: dict[str, Copacked64x64TileLayout] | None = None
    if eff_copacked:
        proj_copack_specs = {
            "w1": describe_copacked_64x64_layout(expr, w1_sh[0], w1_sh[1]),
            "w3": describe_copacked_64x64_layout(expr, w3_sh[0], w3_sh[1]),
            "w2": describe_copacked_64x64_layout(expr, w2_sh[0], w2_sh[1]),
        }
    layout_id = COPACKED_64X64_LAYOUT_ID if eff_copacked else SEPARATE_STREAMS_LAYOUT_ID

    rad_mask = extract_codec_fwht64_mask(expr)
    eff_mat = (
        fwht64_mat
        if fwht64_mat is not None
        else (
            _get_fwht64_matrix(dev, rad_mask, inverse=False)
            if uses_fwht64
            else None
        )
    )
    with torch.cuda.device(dev), allow_compiler_frontend("sm120_moe_offload.probe_sub4"):
        d1 = torch.full(w1_sh, 0.01, dtype=torch.float32, device=dev)
        b1, so1 = pack_phase3_sub4_tensor(
            d1, expr, align_bytes=_ALIGN_BYTES, fwht64_mat=eff_mat, copacked=eff_copacked
        )
        nb1 = int(b1.numel())
        del d1, b1

        if w3_sh == w1_sh:
            nb3, so3 = nb1, so1
        else:
            d3 = torch.full(w3_sh, 0.01, dtype=torch.float32, device=dev)
            b3, so3 = pack_phase3_sub4_tensor(
                d3, expr, align_bytes=_ALIGN_BYTES, fwht64_mat=eff_mat, copacked=eff_copacked
            )
            nb3 = int(b3.numel())
            del d3, b3

        d2 = torch.full(w2_sh, 0.01, dtype=torch.float32, device=dev)
        b2, so2 = pack_phase3_sub4_tensor(
            d2, expr, align_bytes=_ALIGN_BYTES, fwht64_mat=eff_mat, copacked=eff_copacked
        )
        nb2 = int(b2.numel())
        del d2, b2

    off_w1 = 0
    off_w3 = _align_up(off_w1 + nb1)
    off_w2 = _align_up(off_w3 + nb3)
    slot_bytes = _align_up(off_w2 + nb2)
    payload_unaligned = (
        sum(int(sl) for _, _, sl in so1)
        + sum(int(sl) for _, _, sl in so3)
        + sum(int(sl) for _, _, sl in so2)
    )
    total_elems = (w1_sh[0] * w1_sh[1]) + (w3_sh[0] * w3_sh[1]) + (w2_sh[0] * w2_sh[1])
    realized_bpe = (8.0 * float(payload_unaligned)) / float(max(1, total_elems))

    _, ortho_steps = _unwrap_ortho_chain(expr)
    fp_obj: dict[str, Any] = {
        "fmt": "sub4_v2",
        "sub4_codec_name": codec_name,
        "uses_fwht64": bool(uses_fwht64),
        "ortho_steps": [[int(m), bool(inv)] for m, inv in ortho_steps],
        "codec": repr(expr),
        "trit5_sparse_scale_mul": _TRIT5_SPARSE_SCALE_MUL,
        "lut2b_sparse_levels": list(_LUT2B_SPARSE_LEVELS),
        "swar_tans_freqs": list(_SWAR_TANS_FREQS),
        "stream_i8_levels": {str(k): list(v) for k, v in sorted(STREAM_I8_LEVELS.items())},
        "shapes": [list(w1_sh), list(w3_sh), list(w2_sh)],
        "offsets": {
            "w1": [list(t) for t in so1],
            "w3": [list(t) for t in so3],
            "w2": [list(t) for t in so2],
        },
        "slot_bytes": slot_bytes,
    }
    if eff_copacked and proj_copack_specs is not None:
        fp_obj["layout"] = layout_id
        fp_obj["tile_specs"] = {p: sp.to_manifest_dict() for p, sp in proj_copack_specs.items()}
    fp_payload = json.dumps(fp_obj, sort_keys=True).encode("utf-8")
    digest_full = hashlib.sha256(fp_payload).digest()
    return _Sub4SlotLayout(
        codec_expr=expr,
        sub4_codec_name=codec_name,
        uses_fwht64=bool(uses_fwht64),
        proj_offsets={"w1": off_w1, "w3": off_w3, "w2": off_w2},
        proj_nbytes={"w1": nb1, "w3": nb3, "w2": nb2},
        proj_stream_offsets={"w1": tuple(so1), "w3": tuple(so3), "w2": tuple(so2)},
        w1_shape=w1_sh,
        w3_shape=w3_sh,
        w2_shape=w2_sh,
        payload_bytes_unaligned=payload_unaligned,
        realized_bpe=realized_bpe,
        slot_bytes=slot_bytes,
        codec_digest=digest_full[:16],
        codec_digest_hex=digest_full.hex(),
        layout_id=layout_id,
        copacked=eff_copacked,
        proj_copack_specs=proj_copack_specs,
    )


def pack_aot_flat_layer_header(
    *,
    kind: int,
    layer_id: int,
    num_experts: int,
    weight_mode: MoEWeightMode,
    slot_bytes: int,
    record_stride_bytes: int,
    data_offset_bytes: int,
    codec_digest: bytes,
) -> bytes:
    """Build a 4096-byte page-aligned binary header for a flat AOT layer file."""
    if len(codec_digest) != 16:
        raise ValueError(f"codec_digest must be 16 bytes, got {len(codec_digest)}")
    if data_offset_bytes < _AOT_PAGE_ALIGN or (data_offset_bytes % _AOT_PAGE_ALIGN) != 0:
        raise ValueError(f"data_offset_bytes must be a positive multiple of {_AOT_PAGE_ALIGN}, got {data_offset_bytes}")
    if record_stride_bytes < slot_bytes or (record_stride_bytes % _AOT_PAGE_ALIGN) != 0:
        raise ValueError(
            f"record_stride_bytes={record_stride_bytes} must be >= slot_bytes={slot_bytes} "
            f"and divisible by {_AOT_PAGE_ALIGN}"
        )
    wm_code = _AOT_FLAT_WM_MXFP4 if weight_mode == "mxfp4_native" else _AOT_FLAT_WM_SUB4
    prefix = _AOT_FLAT_HDR_STRUCT.pack(
        _AOT_FLAT_MAGIC,
        _AOT_FLAT_VERSION,
        int(kind),
        int(layer_id),
        int(num_experts),
        int(wm_code),
        int(slot_bytes),
        int(record_stride_bytes),
        int(data_offset_bytes),
        bytes(codec_digest),
    )
    return prefix + bytes(data_offset_bytes - len(prefix))


def _validate_aot_flat_header_fd(
    fd: int,
    path: Path,
    *,
    expected_kind: int,
    expected_layer: int,
    expected_num_experts: int,
    expected_weight_mode: MoEWeightMode,
    expected_slot_bytes: int,
    expected_record_stride: int,
    expected_data_offset: int,
    expected_codec_digest: bytes,
) -> int:
    fsize = int(os.fstat(fd).st_size)
    min_size = int(expected_data_offset) + int(expected_num_experts) * int(expected_record_stride)
    if fsize < min_size:
        raise ValueError(
            f"Truncated flat AOT file {path}: file_size={fsize} < expected {min_size}"
        )
    hdr_raw = _pread_exact_fd(fd, _AOT_FLAT_HDR_STRUCT.size, 0, path)
    magic, ver, kind, lid, nexp, wm_code, sb, rstride, doff, dig = _AOT_FLAT_HDR_STRUCT.unpack(hdr_raw)
    exp_wm_code = _AOT_FLAT_WM_MXFP4 if expected_weight_mode == "mxfp4_native" else _AOT_FLAT_WM_SUB4
    if (
        magic != _AOT_FLAT_MAGIC
        or ver != _AOT_FLAT_VERSION
        or kind != expected_kind
        or lid != expected_layer
        or nexp != expected_num_experts
        or wm_code != exp_wm_code
        or sb != expected_slot_bytes
        or rstride != expected_record_stride
        or doff != expected_data_offset
        or dig != expected_codec_digest
    ):
        raise ValueError(
            f"Corrupted or mismatched flat AOT header in {path}: "
            f"got (magic={magic!r}, ver={ver}, kind={kind}, layer={lid}, nexp={nexp}, wm={wm_code}, "
            f"slot={sb}, stride={rstride}, doff={doff}, digest={dig.hex()}), "
            f"expected (magic={_AOT_FLAT_MAGIC!r}, ver={_AOT_FLAT_VERSION}, kind={expected_kind}, "
            f"layer={expected_layer}, nexp={expected_num_experts}, wm={exp_wm_code}, "
            f"slot={expected_slot_bytes}, stride={expected_record_stride}, doff={expected_data_offset}, "
            f"digest={expected_codec_digest.hex()})"
        )
    return fsize


class _Safetensors1214ExpertIndex:
    """Zero-copy safetensors routed-expert indexer reading ONLY shard 8B+JSON headers once."""

    def __init__(
        self,
        *,
        checkpoint_dir: Path,
        layers: tuple[int, ...],
        num_experts: int,
        shard_paths: tuple[Path, ...],
        shard_fds: list[int],
        entries: dict[tuple[int, int], tuple[tuple[int, int, int, int], ...]],
        mxfp4_layout: _Mxfp4SlotLayout,
        key_prefix: Literal["layers", "mtp"] = "layers",
    ) -> None:
        self.checkpoint_dir = checkpoint_dir
        self.layers = layers
        self.num_experts = num_experts
        self.shard_paths = shard_paths
        self._shard_fds = shard_fds
        # (layer, expert_id) -> 6 tuples of (shard_idx, fd, abs_data_offset, nbytes)
        self.entries = entries
        self.mxfp4_layout = mxfp4_layout
        self.key_prefix: Literal["layers", "mtp"] = key_prefix
        self._closed = False

    @classmethod
    def open(
        cls,
        checkpoint_dir: str | Path,
        *,
        layers: Sequence[int] | None = None,
        key_prefix: Literal["layers", "mtp"] = "layers",
    ) -> _Safetensors1214ExpertIndex:
        if key_prefix not in ("layers", "mtp"):
            raise ValueError(f"key_prefix must be 'layers' or 'mtp', got {key_prefix!r}")
        rx_tensor = _RE_1214_EXPERT_TENSOR if key_prefix == "layers" else _RE_1214_MTP_EXPERT_TENSOR
        root = Path(checkpoint_dir).expanduser().resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"DeepSeek-V4.1-Flash-1214 checkpoint directory not found: {root}")
        index_path = root / "model.safetensors.index.json"
        if not index_path.is_file():
            raise FileNotFoundError(f"Missing model.safetensors.index.json in {root}")
        try:
            index_obj = json.loads(index_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Failed to parse {index_path}: {exc}") from exc
        if not isinstance(index_obj, dict) or not isinstance(index_obj.get("weight_map"), dict):
            raise ValueError(f"Invalid model.safetensors.index.json (missing 'weight_map'): {index_path}")
        weight_map: Mapping[str, Any] = index_obj["weight_map"]
        if not weight_map:
            raise ValueError(f"Empty weight_map in {index_path}")

        expected_n_experts: int | None = None
        cfg_path = root / "config.json"
        if cfg_path.is_file():
            try:
                cfg_obj = json.loads(cfg_path.read_text(encoding="utf-8"))
                tc = cfg_obj.get("text_config", cfg_obj) if isinstance(cfg_obj, dict) else {}
                cfg_exp_key = "n_routed_experts" if key_prefix == "layers" else "dspark_n_routed_experts"
                if isinstance(tc, dict) and cfg_exp_key in tc:
                    expected_n_experts = int(tc[cfg_exp_key])
            except (OSError, json.JSONDecodeError, ValueError, TypeError) as exc:
                raise ValueError(f"Failed to parse {cfg_path}: {exc}") from exc

        discovered: dict[int, dict[int, dict[str, str]]] = {}
        for tkey, shard_rel in weight_map.items():
            m = rx_tensor.match(str(tkey))
            if m is None:
                continue
            li, ei = int(m.group(1)), int(m.group(2))
            field_nm = f"{m.group(3)}.{m.group(4)}"
            if not isinstance(shard_rel, str) or not shard_rel:
                raise ValueError(f"Invalid shard filename {shard_rel!r} for tensor {tkey!r}")
            discovered.setdefault(li, {}).setdefault(ei, {})[field_nm] = shard_rel

        if not discovered:
            raise ValueError(f"No routed MoE expert tensors (prefix={key_prefix!r}) found in {index_path}")

        if layers is None:
            active_layers = tuple(sorted(discovered.keys()))
        else:
            active_layers = tuple(int(l) for l in layers)
            if not active_layers:
                raise ValueError("layers must be non-empty when explicitly specified")
            if len(set(active_layers)) != len(active_layers):
                raise ValueError(f"Duplicate layers specified: {active_layers!r}")
            missing_layers = [l for l in active_layers if l not in discovered]
            if missing_layers:
                raise KeyError(
                    f"Requested MoE layers {missing_layers} not found in {index_path} "
                    f"(available: {sorted(discovered.keys())})"
                )

        # Validate expert IDs and shard coverage across all active layers.
        first_eids = sorted(discovered[active_layers[0]].keys())
        num_experts = expected_n_experts if expected_n_experts is not None else len(first_eids)
        if num_experts <= 0:
            raise ValueError(f"Invalid num_experts={num_experts} discovered in {index_path}")
        expected_eids = list(range(num_experts))
        referenced_shards: list[str] = []
        seen_shards: set[str] = set()
        for li in active_layers:
            layer_exps = discovered[li]
            actual_eids = sorted(layer_exps.keys())
            if actual_eids != expected_eids:
                missing_e = sorted(set(expected_eids) - set(actual_eids))
                extra_e = sorted(set(actual_eids) - set(expected_eids))
                raise KeyError(
                    f"Layer {li} routed experts mismatch in {index_path}: expected 0..{num_experts - 1}, "
                    f"missing={missing_e[:8]}, extra={extra_e[:8]}"
                )
            for ei in expected_eids:
                fmap = layer_exps[ei]
                missing_f = [f for f in _EXPERT_1214_TENSOR_FIELDS if f not in fmap]
                if missing_f:
                    raise KeyError(
                        f"Expert (layer={li}, expert_id={ei}) missing tensors {missing_f} in {index_path}"
                    )
                for f in _EXPERT_1214_TENSOR_FIELDS:
                    srel = fmap[f]
                    if srel not in seen_shards:
                        seen_shards.add(srel)
                        referenced_shards.append(srel)

        shard_idx_by_rel: dict[str, int] = {}
        shard_paths: list[Path] = []
        shard_fds: list[int] = []
        shard_headers: list[tuple[int, int, dict[str, Any]]] = []  # (data_base, file_size, header)

        try:
            for srel in referenced_shards:
                spath = (root / srel).resolve()
                if not spath.is_file():
                    raise FileNotFoundError(f"Missing DeepSeek-V4.1-Flash-1214 safetensors shard: {spath}")
                fsize = int(spath.stat().st_size)
                if fsize < 8:
                    raise ValueError(f"Truncated safetensors shard {spath}: size={fsize} < 8")
                fd = os.open(str(spath), os.O_RDONLY)
                shard_idx = len(shard_fds)
                shard_fds.append(fd)
                shard_paths.append(spath)
                shard_idx_by_rel[srel] = shard_idx

                hdr_len_raw = _pread_exact_fd(fd, 8, 0, spath)
                (hdr_len,) = struct.unpack("<Q", hdr_len_raw)
                if hdr_len == 0 or 8 + hdr_len > fsize:
                    raise ValueError(
                        f"Corrupt or truncated safetensors header in {spath}: hdr_len={hdr_len}, file_size={fsize}"
                    )
                hdr_bytes = _pread_exact_fd(fd, int(hdr_len), 8, spath)
                try:
                    hdr = json.loads(hdr_bytes.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise ValueError(f"Invalid safetensors JSON header in {spath}: {exc}") from exc
                if not isinstance(hdr, dict):
                    raise ValueError(f"Safetensors header in {spath} is not a JSON object")
                shard_headers.append((8 + int(hdr_len), fsize, hdr))

            entries: dict[tuple[int, int], tuple[tuple[int, int, int, int], ...]] = {}
            canonical_shapes: tuple[tuple[int, int], ...] | None = None
            canonical_nbytes: tuple[int, ...] | None = None

            for li in active_layers:
                layer_exps = discovered[li]
                for ei in expected_eids:
                    fmap = layer_exps[ei]
                    rec_list: list[tuple[int, int, int, int]] = []
                    shapes_list: list[tuple[int, int]] = []
                    nbytes_list: list[int] = []
                    for f_idx, field_nm in enumerate(_EXPERT_1214_TENSOR_FIELDS):
                        tkey = f"{key_prefix}.{li}.ffn.experts.{ei}.{field_nm}"
                        srel = fmap[field_nm]
                        s_idx = shard_idx_by_rel[srel]
                        fd = shard_fds[s_idx]
                        spath = shard_paths[s_idx]
                        data_base, fsize, hdr = shard_headers[s_idx]
                        meta = hdr.get(tkey)
                        if not isinstance(meta, dict):
                            raise KeyError(f"Tensor {tkey!r} missing from safetensors header of {spath}")
                        dt_tag = str(meta.get("dtype", ""))
                        is_scale = field_nm.endswith(".scale")
                        allowed_dts = ("F8_E8M0", "U8") if is_scale else ("I8", "U8")
                        if dt_tag not in allowed_dts:
                            raise ValueError(
                                f"Tensor {tkey!r} in {spath} has dtype={dt_tag!r}, expected one of {allowed_dts}"
                            )
                        raw_shape = meta.get("shape")
                        if (
                            not isinstance(raw_shape, list)
                            or len(raw_shape) != 2
                            or int(raw_shape[0]) <= 0
                            or int(raw_shape[1]) <= 0
                        ):
                            raise ValueError(f"Tensor {tkey!r} in {spath} has invalid 2D shape {raw_shape!r}")
                        sh = (int(raw_shape[0]), int(raw_shape[1]))
                        offsets = meta.get("data_offsets")
                        if (
                            not isinstance(offsets, list)
                            or len(offsets) != 2
                            or not isinstance(offsets[0], int)
                            or not isinstance(offsets[1], int)
                            or offsets[0] < 0
                            or offsets[1] < offsets[0]
                        ):
                            raise ValueError(f"Invalid data_offsets={offsets!r} for {tkey!r} in {spath}")
                        nb = int(offsets[1]) - int(offsets[0])
                        exp_nb = sh[0] * sh[1]
                        if nb != exp_nb:
                            raise ValueError(
                                f"Tensor {tkey!r} in {spath} byte length {nb} != expected {exp_nb} for shape {sh}"
                            )
                        abs_off = data_base + int(offsets[0])
                        if abs_off + nb > fsize:
                            raise ValueError(
                                f"Truncated safetensors shard {spath} for {tkey!r}: "
                                f"end={abs_off + nb} > file_size={fsize}"
                            )
                        rec_list.append((s_idx, fd, abs_off, nb))
                        shapes_list.append(sh)
                        nbytes_list.append(nb)

                    sh_t = tuple(shapes_list)
                    nb_t = tuple(nbytes_list)
                    if canonical_shapes is None:
                        w1w_sh, w1s_sh, w3w_sh, w3s_sh, w2w_sh, w2s_sh = sh_t
                        inter, hidden_half = w1w_sh
                        hidden = hidden_half * 2
                        if (hidden % 32) != 0 or w1s_sh != (inter, hidden // 32):
                            raise ValueError(
                                f"Invalid MXFP4 w1 geometry: weight={w1w_sh}, scale={w1s_sh} (expected scale {(inter, hidden // 32)})"
                            )
                        if w3w_sh != w1w_sh or w3s_sh != w1s_sh:
                            raise ValueError(
                                f"Invalid MXFP4 w3 geometry: weight={w3w_sh}, scale={w3s_sh} != w1 ({w1w_sh}, {w1s_sh})"
                            )
                        if (inter % 32) != 0 or w2w_sh != (hidden, inter // 2) or w2s_sh != (hidden, inter // 32):
                            raise ValueError(
                                f"Invalid MXFP4 w2 geometry: weight={w2w_sh}, scale={w2s_sh}, "
                                f"expected ({(hidden, inter // 2)}, {(hidden, inter // 32)})"
                            )
                        canonical_shapes = sh_t
                        canonical_nbytes = nb_t
                    elif sh_t != canonical_shapes:
                        raise ValueError(
                            f"Expert (layer={li}, expert_id={ei}) tensor shapes {sh_t} != canonical {canonical_shapes}"
                        )
                    entries[(li, ei)] = tuple(rec_list)
        except Exception:
            for fd in shard_fds:
                try:
                    os.close(fd)
                except OSError:
                    pass
            raise

        assert canonical_shapes is not None and canonical_nbytes is not None
        t_offs: list[int] = []
        cursor = 0
        for nb in canonical_nbytes:
            off = _align_up(cursor)
            t_offs.append(off)
            cursor = off + _align_up(nb)
        inter_dim = canonical_shapes[0][0]
        hidden_dim = canonical_shapes[0][1] * 2
        mxfp4_layout = _Mxfp4SlotLayout(
            tensor_offsets=tuple(t_offs),
            tensor_nbytes=canonical_nbytes,
            tensor_shapes=canonical_shapes,
            w1_shape=(inter_dim, hidden_dim),
            w3_shape=(inter_dim, hidden_dim),
            w2_shape=(hidden_dim, inter_dim),
            payload_bytes=sum(canonical_nbytes),
            slot_bytes=cursor,
        )
        return cls(
            checkpoint_dir=root,
            layers=active_layers,
            num_experts=num_experts,
            shard_paths=tuple(shard_paths),
            shard_fds=shard_fds,
            entries=entries,
            mxfp4_layout=mxfp4_layout,
            key_prefix=key_prefix,
        )

    @property
    def total_experts(self) -> int:
        return len(self.entries)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for fd in self._shard_fds:
            try:
                os.close(fd)
            except OSError:
                pass
        self._shard_fds.clear()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


@dataclass(frozen=True)
class _AotLayerFile:
    layer_id: int
    kind: int
    path: Path
    fd: int
    weight_mode: MoEWeightMode
    codec_name: str
    uses_fwht64: bool
    sparse_k: int
    num_experts: int
    slot_bytes: int
    record_stride_bytes: int
    data_offset_bytes: int
    file_size_bytes: int
    codec_digest: bytes
    codec_digest_hex: str
    realized_bpe: float
    expert_spans: tuple[tuple[int, int], ...]  # eid -> (file_offset, size)
    layout_id: str = ""


def load_aot_manifest(aot_cache_dir: str | Path) -> dict[str, Any]:
    """Load and structurally validate ``manifest.json`` from a flat AOT sub-4 directory."""
    root = Path(aot_cache_dir).expanduser().resolve()
    mpath = root / "manifest.json"
    if not mpath.is_file():
        raise FileNotFoundError(f"Missing AOT manifest.json in {root}")
    try:
        obj = json.loads(mpath.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Failed to parse AOT manifest {mpath}: {exc}") from exc
    if not isinstance(obj, dict):
        raise ValueError(f"AOT manifest {mpath} must be a JSON object")
    if obj.get("format") != _AOT_FLAT_FORMAT or int(obj.get("version", -1)) != _AOT_FLAT_VERSION:
        raise ValueError(
            f"Unsupported AOT manifest format/version in {mpath}: "
            f"format={obj.get('format')!r}, version={obj.get('version')!r} "
            f"(expected format={_AOT_FLAT_FORMAT!r}, version={_AOT_FLAT_VERSION})"
        )
    if not isinstance(obj.get("layers"), dict):
        raise ValueError(f"AOT manifest {mpath} missing 'layers' object")
    return obj


class AotFlatExpertArchive:
    """CPU-side reader for page-aligned per-layer flat binary AOT sub-4 / MXFP4 expert archives.

    Used directly by both ``Safetensors1214MoECache`` (zero-quantization ``io_uring``/``pread``
    direct into pinned DDR5) and Wave 2 ``RemoteSafetensorsWeightServer`` (streaming pre-packed
    sub-4 expert blobs over dual-rail TCP to ``ws-1`` without re-packing).
    """

    def __init__(
        self,
        *,
        root_dir: Path,
        manifest_path: Path,
        manifest: dict[str, Any],
        layer_files: dict[int, _AotLayerFile],
        mtp_files: dict[int, _AotLayerFile],
    ) -> None:
        self.root_dir = root_dir
        self.manifest_path = manifest_path
        self._manifest = manifest
        self._layers = layer_files
        self._mtp_layers = mtp_files
        self._closed = False

    @classmethod
    def open(
        cls,
        aot_cache_dir: str | Path,
        *,
        layers: Sequence[int] | None = None,
        include_mtp: bool = False,
    ) -> AotFlatExpertArchive:
        root = Path(aot_cache_dir).expanduser().resolve()
        mpath = root / "manifest.json"
        manifest = load_aot_manifest(root)

        allowed_layers = {int(l) for l in layers} if layers is not None else None
        opened_fds: list[int] = []
        layer_files: dict[int, _AotLayerFile] = {}
        mtp_files: dict[int, _AotLayerFile] = {}

        def _open_section(
            raw_map: Mapping[str, Any],
            *,
            kind: int,
            filter_ids: set[int] | None,
            dst: dict[int, _AotLayerFile],
        ) -> None:
            for k_str, entry in raw_map.items():
                lid = int(k_str)
                if filter_ids is not None and lid not in filter_ids:
                    continue
                if not isinstance(entry, dict):
                    raise ValueError(f"Invalid manifest entry for layer {lid} in {mpath}")
                rel_file = str(entry.get("file", ""))
                if not rel_file:
                    raise ValueError(f"Missing 'file' for layer {lid} in {mpath}")
                fpath = (root / rel_file).resolve()
                if not fpath.is_file():
                    raise FileNotFoundError(f"Missing flat AOT binary file {fpath} referenced by {mpath}")
                wm = str(entry.get("weight_mode", ""))
                if wm not in ("mxfp4_native", "sm120_sub4"):
                    raise ValueError(f"Invalid weight_mode={wm!r} for layer {lid} in {mpath}")
                nexp = int(entry["num_experts"])
                slot_b = int(entry["slot_bytes"])
                rstride = int(entry["record_stride_bytes"])
                doff = int(entry["data_offset_bytes"])
                dig_hex = str(entry["codec_digest_hex"])
                dig_bytes = bytes.fromhex(dig_hex)[:16]
                if len(dig_bytes) != 16:
                    raise ValueError(f"Invalid codec_digest_hex={dig_hex!r} for layer {lid} in {mpath}")

                fd = os.open(str(fpath), os.O_RDONLY)
                opened_fds.append(fd)
                fsize = _validate_aot_flat_header_fd(
                    fd,
                    fpath,
                    expected_kind=kind,
                    expected_layer=lid,
                    expected_num_experts=nexp,
                    expected_weight_mode=wm,  # type: ignore[arg-type]
                    expected_slot_bytes=slot_b,
                    expected_record_stride=rstride,
                    expected_data_offset=doff,
                    expected_codec_digest=dig_bytes,
                )

                raw_exps = entry.get("experts")
                if isinstance(raw_exps, list) and len(raw_exps) == nexp:
                    spans_list: list[tuple[int, int]] = [(0, 0)] * nexp
                    seen = [False] * nexp
                    for rec in raw_exps:
                        eid = int(rec["expert_id"])
                        eoff = int(rec["offset"])
                        esz = int(rec["size"])
                        if not (0 <= eid < nexp) or seen[eid]:
                            raise ValueError(f"Invalid or duplicate expert_id={eid} in {mpath} layer {lid}")
                        if eoff < doff or esz != slot_b or eoff + esz > fsize:
                            raise ValueError(
                                f"Out-of-bounds expert span (eid={eid}, off={eoff}, size={esz}) in {fpath}"
                            )
                        spans_list[eid] = (eoff, esz)
                        seen[eid] = True
                    spans = tuple(spans_list)
                else:
                    spans = tuple((doff + e * rstride, slot_b) for e in range(nexp))

                raw_layout = entry.get("layout")
                if not raw_layout:
                    if wm == "mxfp4_native":
                        raw_layout = "mxfp4_native"
                    else:
                        top_lay = manifest.get("layout")
                        if not top_lay and isinstance(manifest.get("sub4_layout"), dict):
                            top_lay = manifest["sub4_layout"].get("layout")
                        raw_layout = str(top_lay) if top_lay else SEPARATE_STREAMS_LAYOUT_ID

                dst[lid] = _AotLayerFile(
                    layer_id=lid,
                    kind=kind,
                    path=fpath,
                    fd=fd,
                    weight_mode=wm,  # type: ignore[arg-type]
                    codec_name=str(entry.get("codec", wm)),
                    uses_fwht64=bool(entry.get("fwht64", False)),
                    sparse_k=int(entry.get("sparse_k", 0)),
                    num_experts=nexp,
                    slot_bytes=slot_b,
                    record_stride_bytes=rstride,
                    data_offset_bytes=doff,
                    file_size_bytes=fsize,
                    codec_digest=dig_bytes,
                    codec_digest_hex=dig_hex,
                    realized_bpe=float(entry.get("realized_bpe", 0.0)),
                    expert_spans=spans,
                    layout_id=str(raw_layout),
                )

        try:
            _open_section(manifest["layers"], kind=_AOT_FLAT_KIND_MAIN, filter_ids=allowed_layers, dst=layer_files)
            if include_mtp and isinstance(manifest.get("mtp_layers"), dict):
                _open_section(manifest["mtp_layers"], kind=_AOT_FLAT_KIND_MTP, filter_ids=None, dst=mtp_files)
        except Exception:
            for fd in opened_fds:
                try:
                    os.close(fd)
                except OSError:
                    pass
            raise

        return cls(
            root_dir=root,
            manifest_path=mpath,
            manifest=manifest,
            layer_files=layer_files,
            mtp_files=mtp_files,
        )

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("AotFlatExpertArchive has been closed")

    @property
    def manifest(self) -> dict[str, Any]:
        return self._manifest

    @property
    def codec(self) -> str:
        return str(self._manifest.get("codec", self._manifest.get("sub4_codec", "")))

    @property
    def layout(self) -> str:
        top = self._manifest.get("layout")
        if top:
            return str(top)
        sub4_l = self._manifest.get("sub4_layout")
        if isinstance(sub4_l, dict) and sub4_l.get("layout"):
            return str(sub4_l["layout"])
        return SEPARATE_STREAMS_LAYOUT_ID

    @property
    def sub4_sparse_k(self) -> int:
        return int(self._manifest.get("sub4_sparse_k", 0))

    @property
    def fwht64(self) -> bool:
        return bool(self._manifest.get("fwht64", False))

    @property
    def layer0_mode(self) -> str:
        return str(self._manifest.get("layer0_mode", "same"))

    @property
    def protected_layers(self) -> tuple[int, ...]:
        raw = self._manifest.get("protected_layers") or ()
        return tuple(int(l) for l in raw)

    @property
    def layers(self) -> tuple[int, ...]:
        return tuple(sorted(self._layers.keys()))

    @property
    def mtp_layers(self) -> tuple[int, ...]:
        return tuple(sorted(self._mtp_layers.keys()))

    def has_layer(self, layer: int) -> bool:
        return int(layer) in self._layers

    def has_expert(self, layer: int, eid: int) -> bool:
        lf = self._layers.get(int(layer))
        return lf is not None and (0 <= int(eid) < lf.num_experts)

    def has_mtp_layer(self, stage: int) -> bool:
        return int(stage) in self._mtp_layers

    def has_mtp_expert(self, stage: int, eid: int) -> bool:
        lf = self._mtp_layers.get(int(stage))
        return lf is not None and (0 <= int(eid) < lf.num_experts)

    def layer_info(self, layer: int) -> _AotLayerFile:
        self._check_open()
        li = int(layer)
        lf = self._layers.get(li)
        if lf is None:
            raise KeyError(f"Layer {li} not present in AOT archive {self.root_dir} (available: {self.layers})")
        return lf

    def layer_meta(self, layer: int) -> dict[str, Any]:
        lf = self.layer_info(layer)
        return {
            "layer": lf.layer_id,
            "file": lf.path.name,
            "weight_mode": lf.weight_mode,
            "layout": lf.layout_id,
            "codec": lf.codec_name,
            "fwht64": lf.uses_fwht64,
            "sparse_k": lf.sparse_k,
            "num_experts": lf.num_experts,
            "slot_bytes": lf.slot_bytes,
            "record_stride_bytes": lf.record_stride_bytes,
            "data_offset_bytes": lf.data_offset_bytes,
            "codec_digest_hex": lf.codec_digest_hex,
            "realized_bpe": lf.realized_bpe,
        }

    def expert_file_span(self, layer: int, eid: int) -> tuple[int, int, int]:
        """Return ``(fd, file_offset, slot_bytes)`` for zero-copy ``io_uring``/``pread``."""
        lf = self.layer_info(layer)
        ei = int(eid)
        if not (0 <= ei < lf.num_experts):
            raise KeyError(f"Expert (layer={lf.layer_id}, eid={ei}) out of range [0, {lf.num_experts})")
        off, sz = lf.expert_spans[ei]
        return (lf.fd, off, sz)

    def mtp_expert_file_span(self, stage: int, eid: int) -> tuple[int, int, int]:
        self._check_open()
        si = int(stage)
        lf = self._mtp_layers.get(si)
        if lf is None:
            raise KeyError(f"MTP stage {si} not present in AOT archive {self.root_dir} (available: {self.mtp_layers})")
        ei = int(eid)
        if not (0 <= ei < lf.num_experts):
            raise KeyError(f"MTP expert (stage={si}, eid={ei}) out of range [0, {lf.num_experts})")
        off, sz = lf.expert_spans[ei]
        return (lf.fd, off, sz)

    def _read_from_lf(self, lf: _AotLayerFile, eid: int, *, offset: int = 0, nbytes: int | None = None) -> bytes:
        ei = int(eid)
        if not (0 <= ei < lf.num_experts):
            raise KeyError(f"Expert (layer={lf.layer_id}, eid={ei}) out of range [0, {lf.num_experts})")
        base_off, slot_sz = lf.expert_spans[ei]
        rel_off = int(offset)
        read_len = (slot_sz - rel_off) if nbytes is None else int(nbytes)
        if rel_off < 0 or read_len < 0 or rel_off + read_len > slot_sz:
            raise ValueError(
                f"Invalid byte slice [{rel_off}, {rel_off + read_len}) for expert "
                f"(layer={lf.layer_id}, eid={ei}, slot_bytes={slot_sz})"
            )
        if read_len == 0:
            return b""
        return _pread_exact_fd(lf.fd, read_len, base_off + rel_off, lf.path)

    def read_aot_expert_bytes(
        self,
        layer: int,
        eid: int,
        *,
        offset: int = 0,
        nbytes: int | None = None,
    ) -> bytes:
        """Read pre-packed flat AOT expert bytes (full slot or slice) for Wave 2 weight streaming."""
        lf = self.layer_info(layer)
        return self._read_from_lf(lf, eid, offset=offset, nbytes=nbytes)

    def read_aot_mtp_expert_bytes(
        self,
        stage: int,
        eid: int,
        *,
        offset: int = 0,
        nbytes: int | None = None,
    ) -> bytes:
        """Read pre-packed flat AOT MTP expert bytes (full slot or slice)."""
        self._check_open()
        si = int(stage)
        lf = self._mtp_layers.get(si)
        if lf is None:
            raise KeyError(f"MTP stage {si} not present in AOT archive {self.root_dir}")
        return self._read_from_lf(lf, eid, offset=offset, nbytes=nbytes)

    def read_aot_expert_into(
        self,
        layer: int,
        eid: int,
        dst_ptr: int,
        *,
        offset: int = 0,
        nbytes: int | None = None,
        io_backend: _MoEIoUringBackend | _MoEPreadBackend | None = None,
    ) -> int:
        """Read pre-packed AOT expert bytes directly into host memory at ``dst_ptr`` (zero copy)."""
        lf = self.layer_info(layer)
        ei = int(eid)
        if not (0 <= ei < lf.num_experts):
            raise KeyError(f"Expert (layer={lf.layer_id}, eid={ei}) out of range [0, {lf.num_experts})")
        base_off, slot_sz = lf.expert_spans[ei]
        rel_off = int(offset)
        read_len = (slot_sz - rel_off) if nbytes is None else int(nbytes)
        if rel_off < 0 or read_len < 0 or rel_off + read_len > slot_sz:
            raise ValueError(
                f"Invalid byte slice [{rel_off}, {rel_off + read_len}) for expert "
                f"(layer={lf.layer_id}, eid={ei}, slot_bytes={slot_sz})"
            )
        if read_len == 0:
            return 0
        if io_backend is not None:
            io_backend.read_batch([(lf.fd, base_off + rel_off, read_len, 0)], int(dst_ptr))
        else:
            raw = _pread_exact_fd(lf.fd, read_len, base_off + rel_off, lf.path)
            ctypes.memmove(int(dst_ptr), raw, read_len)
        return read_len

    def export_meta_dict(self) -> dict[str, Any]:
        """Return compact JSON-serializable manifest metadata for ``RemoteSafetensorsWeightServer``."""
        self._check_open()
        return {
            "format": _AOT_FLAT_FORMAT,
            "version": _AOT_FLAT_VERSION,
            "layout": self.layout,
            "codec": self.codec,
            "sub4_sparse_k": self.sub4_sparse_k,
            "fwht64": self.fwht64,
            "layer0_mode": self.layer0_mode,
            "protected_layers": list(self.protected_layers),
            "mxfp4_layout": self._manifest.get("mxfp4_layout"),
            "sub4_layout": self._manifest.get("sub4_layout"),
            "protected_sub4_layout": self._manifest.get("protected_sub4_layout"),
            "layers": {str(l): self.layer_meta(l) for l in self.layers},
            "mtp_layers": {
                str(s): {
                    "stage": lf.layer_id,
                    "file": lf.path.name,
                    "weight_mode": lf.weight_mode,
                    "layout": lf.layout_id,
                    "codec": lf.codec_name,
                    "fwht64": lf.uses_fwht64,
                    "sparse_k": lf.sparse_k,
                    "num_experts": lf.num_experts,
                    "slot_bytes": lf.slot_bytes,
                    "record_stride_bytes": lf.record_stride_bytes,
                    "data_offset_bytes": lf.data_offset_bytes,
                    "codec_digest_hex": lf.codec_digest_hex,
                    "realized_bpe": lf.realized_bpe,
                }
                for s, lf in sorted(self._mtp_layers.items())
            },
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for d in (self._layers, self._mtp_layers):
            for lf in d.values():
                try:
                    os.close(lf.fd)
                except OSError:
                    pass
            d.clear()

    def __enter__(self) -> AotFlatExpertArchive:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def read_aot_expert_bytes(
    source: str | Path | AotFlatExpertArchive | Safetensors1214MoECache,
    layer: int,
    eid: int,
    *,
    offset: int = 0,
    nbytes: int | None = None,
) -> bytes:
    """Read pre-packed AOT expert bytes from a path, ``AotFlatExpertArchive``, or ``Safetensors1214MoECache``."""
    if isinstance(source, AotFlatExpertArchive):
        return source.read_aot_expert_bytes(layer, eid, offset=offset, nbytes=nbytes)
    if isinstance(source, Safetensors1214MoECache):
        return source.read_aot_expert_bytes(layer, eid, offset=offset, nbytes=nbytes)
    with AotFlatExpertArchive.open(source, layers=(int(layer),)) as arch:
        return arch.read_aot_expert_bytes(layer, eid, offset=offset, nbytes=nbytes)


@dataclass(frozen=True)
class GpuMoESlabInfo:
    """Zero-copy GPU VRAM slab pointers, byte strides, and ``expert_to_slot`` table for grouped indirect MoE."""

    layer: int
    weight_mode: MoEWeightMode
    num_vram_slots: int
    slot_stride_bytes: int
    vram_arena: torch.Tensor
    vram_base_ptr: int
    expert_to_slot: torch.Tensor  # [n_routed_experts] int32 on GPU (-1 = absent, 0..num_vram_slots-1 = slot)
    w1_shape: tuple[int, int]
    w3_shape: tuple[int, int]
    w2_shape: tuple[int, int]
    w1_base_ptr: int
    w3_base_ptr: int
    w2_base_ptr: int
    w1_scale_base_ptr: int
    w3_scale_base_ptr: int
    w2_scale_base_ptr: int
    # MXFP4 exact byte offsets inside a slot (0 for sm120_sub4)
    w1_weight_offset: int = 0
    w1_scale_offset: int = 0
    w3_weight_offset: int = 0
    w3_scale_offset: int = 0
    w2_weight_offset: int = 0
    w2_scale_offset: int = 0
    # Sub-4 exact projection offsets, stream offsets, and per-stream base pointers
    w1_blob_offset: int = 0
    w3_blob_offset: int = 0
    w2_blob_offset: int = 0
    w1_stream_offsets: tuple[tuple[str, int, int], ...] = ()
    w3_stream_offsets: tuple[tuple[str, int, int], ...] = ()
    w2_stream_offsets: tuple[tuple[str, int, int], ...] = ()
    w1_stream_ptrs: Mapping[str, int] | None = None
    w3_stream_ptrs: Mapping[str, int] | None = None
    w2_stream_ptrs: Mapping[str, int] | None = None
    codec_expr: CodecExpr | None = None
    sub4_codec_name: str | None = None
    uses_fwht64: bool = False
    is_protected: bool = False
    layout_id: str = ""

    @property
    def is_copacked(self) -> bool:
        return (
            self.layout_id == COPACKED_64X64_LAYOUT_ID
            or (self.w1_stream_ptrs is not None and "copack" in self.w1_stream_ptrs)
        )


@dataclass(frozen=True)
class GpuMoERoutingResult:
    """Result of ``Safetensors1214MoECache.ensure_experts_for_gpu_routing(...)``."""

    slab: GpuMoESlabInfo
    all_hit_vram: bool
    had_cpu_sync: bool
    staged_expert_ids: tuple[int, ...] = ()
    all_range_resident: bool = False

    @property
    def expert_to_slot(self) -> torch.Tensor:
        return self.slab.expert_to_slot

    @property
    def vram_arena(self) -> torch.Tensor:
        return self.slab.vram_arena

    @property
    def vram_base_ptr(self) -> int:
        return self.slab.vram_base_ptr

    @property
    def slot_stride_bytes(self) -> int:
        return self.slab.slot_stride_bytes

    @property
    def weight_mode(self) -> MoEWeightMode:
        return self.slab.weight_mode

    @property
    def w1_base_ptr(self) -> int:
        return self.slab.w1_base_ptr

    @property
    def w3_base_ptr(self) -> int:
        return self.slab.w3_base_ptr

    @property
    def w2_base_ptr(self) -> int:
        return self.slab.w2_base_ptr

    @property
    def w1_scale_base_ptr(self) -> int:
        return self.slab.w1_scale_base_ptr

    @property
    def w3_scale_base_ptr(self) -> int:
        return self.slab.w3_scale_base_ptr

    @property
    def w2_scale_base_ptr(self) -> int:
        return self.slab.w2_scale_base_ptr


@dataclass(frozen=True)
class ExpertMxfp4Views:
    """Zero-copy GPU tensor views for one resident MXFP4 routed expert in VRAM."""

    layer: int
    expert_id: int
    slot_id: int
    w1_weight: torch.Tensor
    w1_scale: torch.Tensor
    w3_weight: torch.Tensor
    w3_scale: torch.Tensor
    w2_weight: torch.Tensor
    w2_scale: torch.Tensor
    w1_shape: tuple[int, int]
    w3_shape: tuple[int, int]
    w2_shape: tuple[int, int]

    @property
    def w1_weight_u8(self) -> torch.Tensor:
        with allow_compiler_frontend("sm120_moe_offload.mxfp4_view"):
            return self.w1_weight.view(torch.uint8)

    @property
    def w3_weight_u8(self) -> torch.Tensor:
        with allow_compiler_frontend("sm120_moe_offload.mxfp4_view"):
            return self.w3_weight.view(torch.uint8)

    @property
    def w2_weight_u8(self) -> torch.Tensor:
        with allow_compiler_frontend("sm120_moe_offload.mxfp4_view"):
            return self.w2_weight.view(torch.uint8)

    @property
    def w1_weight_i8(self) -> torch.Tensor:
        with allow_compiler_frontend("sm120_moe_offload.mxfp4_view"):
            return self.w1_weight.view(torch.int8)

    @property
    def w3_weight_i8(self) -> torch.Tensor:
        with allow_compiler_frontend("sm120_moe_offload.mxfp4_view"):
            return self.w3_weight.view(torch.int8)

    @property
    def w2_weight_i8(self) -> torch.Tensor:
        with allow_compiler_frontend("sm120_moe_offload.mxfp4_view"):
            return self.w2_weight.view(torch.int8)

    @property
    def w1_weight_fp4(self) -> torch.Tensor:
        if _FP4_X2_DTYPE is None:
            raise NotImplementedError("TODO: torch.float4_e2m1fn_x2 is unavailable in this PyTorch build.")
        with allow_compiler_frontend("sm120_moe_offload.mxfp4_view"):
            return self.w1_weight.view(_FP4_X2_DTYPE)

    @property
    def w3_weight_fp4(self) -> torch.Tensor:
        if _FP4_X2_DTYPE is None:
            raise NotImplementedError("TODO: torch.float4_e2m1fn_x2 is unavailable in this PyTorch build.")
        with allow_compiler_frontend("sm120_moe_offload.mxfp4_view"):
            return self.w3_weight.view(_FP4_X2_DTYPE)

    @property
    def w2_weight_fp4(self) -> torch.Tensor:
        if _FP4_X2_DTYPE is None:
            raise NotImplementedError("TODO: torch.float4_e2m1fn_x2 is unavailable in this PyTorch build.")
        with allow_compiler_frontend("sm120_moe_offload.mxfp4_view"):
            return self.w2_weight.view(_FP4_X2_DTYPE)

    @property
    def w1_scale_u8(self) -> torch.Tensor:
        with allow_compiler_frontend("sm120_moe_offload.mxfp4_view"):
            return self.w1_scale.view(torch.uint8)

    @property
    def w3_scale_u8(self) -> torch.Tensor:
        with allow_compiler_frontend("sm120_moe_offload.mxfp4_view"):
            return self.w3_scale.view(torch.uint8)

    @property
    def w2_scale_u8(self) -> torch.Tensor:
        with allow_compiler_frontend("sm120_moe_offload.mxfp4_view"):
            return self.w2_scale.view(torch.uint8)


@dataclass(frozen=True)
class ExpertSub4Views:
    """Zero-copy GPU packed ``<4-bit`` views for one resident SM 120 routed expert in VRAM."""

    layer: int
    expert_id: int
    slot_id: int
    w1_blob: torch.Tensor
    w3_blob: torch.Tensor
    w2_blob: torch.Tensor
    w1_stream_offsets: tuple[tuple[str, int, int], ...]
    w3_stream_offsets: tuple[tuple[str, int, int], ...]
    w2_stream_offsets: tuple[tuple[str, int, int], ...]
    w1_streams: dict[str, torch.Tensor]
    w3_streams: dict[str, torch.Tensor]
    w2_streams: dict[str, torch.Tensor]
    w1_shape: tuple[int, int]
    w3_shape: tuple[int, int]
    w2_shape: tuple[int, int]
    codec_expr: CodecExpr
    sub4_codec_name: str = ""
    uses_fwht64: bool = False
    is_protected: bool = False
    layout_id: str = SEPARATE_STREAMS_LAYOUT_ID

    def proj_blob(self, proj: str) -> torch.Tensor:
        if proj == "w1":
            return self.w1_blob
        if proj == "w3":
            return self.w3_blob
        if proj == "w2":
            return self.w2_blob
        raise ValueError(f"Unknown expert projection {proj!r}; expected 'w1', 'w3', or 'w2'")

    def proj_streams(self, proj: str) -> dict[str, torch.Tensor]:
        if proj == "w1":
            return self.w1_streams
        if proj == "w3":
            return self.w3_streams
        if proj == "w2":
            return self.w2_streams
        raise ValueError(f"Unknown expert projection {proj!r}; expected 'w1', 'w3', or 'w2'")

    def proj_stream_map(self, proj: str) -> dict[str, tuple[int, int]]:
        if proj == "w1":
            offs = self.w1_stream_offsets
        elif proj == "w3":
            offs = self.w3_stream_offsets
        elif proj == "w2":
            offs = self.w2_stream_offsets
        else:
            raise ValueError(f"Unknown expert projection {proj!r}; expected 'w1', 'w3', or 'w2'")
        return {sn: (so, sl) for sn, so, sl in offs}

    def proj_ptr(self, proj: str) -> int:
        return int(self.proj_blob(proj).data_ptr())


@dataclass(frozen=True)
class Safetensors1214MoECacheStats:
    """Exact telemetry snapshot for ``Safetensors1214MoECache``."""

    vram_hits: int
    ram_hits: int
    ssd_misses: int
    evictions: int
    ssd_read_bytes: int
    pcie_h2d_bytes: int
    ssd_read_ms: float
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
    prefetch_ssd_misses: int = 0
    weight_mode: str = "mxfp4_native"
    io_backend: str = "io_uring"
    sub4_codec_name: str | None = None
    uses_fwht64: bool = False
    layer0_mode: str = "same"
    protected_layers: tuple[int, ...] = ()
    realized_bpe: float = 0.0
    sub4_layout: str | None = None

    @property
    def total_requests(self) -> int:
        return int(self.vram_hits + self.ram_hits + self.ssd_misses)

    @property
    def vram_hit_rate(self) -> float:
        tot = self.total_requests
        return (float(self.vram_hits) / float(tot)) if tot > 0 else 0.0

    @property
    def ram_hit_rate(self) -> float:
        tot = self.total_requests
        return (float(self.ram_hits) / float(tot)) if tot > 0 else 0.0

    @property
    def ssd_miss_rate(self) -> float:
        tot = self.total_requests
        return (float(self.ssd_misses) / float(tot)) if tot > 0 else 0.0

    @property
    def sub4_quant_s(self) -> float:
        return float(self.sub4_quant_ms) / 1000.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "vram_hits": self.vram_hits,
            "ram_hits": self.ram_hits,
            "ssd_misses": self.ssd_misses,
            "evictions": self.evictions,
            "ssd_read_bytes": self.ssd_read_bytes,
            "pcie_h2d_bytes": self.pcie_h2d_bytes,
            "ssd_read_ms": self.ssd_read_ms,
            "h2d_ms": self.h2d_ms,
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
            "sub4_quant_ms": self.sub4_quant_ms,
            "sub4_quant_s": self.sub4_quant_s,
            "prefetch_vram_hits": self.prefetch_vram_hits,
            "prefetch_ram_hits": self.prefetch_ram_hits,
            "prefetch_ssd_misses": self.prefetch_ssd_misses,
            "vram_hit_rate": self.vram_hit_rate,
            "ram_hit_rate": self.ram_hit_rate,
            "ssd_miss_rate": self.ssd_miss_rate,
            "weight_mode": self.weight_mode,
            "io_backend": self.io_backend,
            "sub4_codec_name": self.sub4_codec_name,
            "uses_fwht64": self.uses_fwht64,
            "layer0_mode": self.layer0_mode,
            "protected_layers": list(self.protected_layers),
            "realized_bpe": self.realized_bpe,
            "sub4_layout": self.sub4_layout,
        }


@dataclass
class _TierSlotState:
    slot_id: int
    key: tuple[int, int] | None = None
    pinned: bool = False
    access_count: int = 0
    is_protected: bool = False
    last_tick: int = 0


def _resolve_mxfp4_weight_torch_dtype(kind: Mxfp4WeightDtypeKind) -> torch.dtype:
    if kind == "uint8":
        return torch.uint8
    if kind == "int8":
        return torch.int8
    if kind == "float4_e2m1fn_x2":
        if _FP4_X2_DTYPE is None:
            raise NotImplementedError("TODO: torch.float4_e2m1fn_x2 is unavailable in this PyTorch build.")
        return _FP4_X2_DTYPE
    raise ValueError(
        f"Unsupported mxfp4_weight_dtype={kind!r}; expected one of ('uint8', 'int8', 'float4_e2m1fn_x2')"
    )


class Safetensors1214MoECache:
    """3-tier Safetensors-backed Cold-SSD -> Pinned-DDR5 -> RTX 5090 VRAM MoE Expert Cache.

    Targets CUDA SM 120 exclusively with zero runtime ``cudaMalloc`` churn, verified page-locked
    DDR5 warm storage (``pin_memory=True``), explicit ``io_uring``/``pread`` SSD reads (zero silent
    downgrade), async PCIe H2D/D2H on a dedicated CUDA stream with event ordering, and two explicit
    storage/execution modes: ``"mxfp4_native"`` and ``"sm120_sub4"``.
    """

    def __init__(
        self,
        checkpoint_dir: str | Path,
        *,
        layers: Sequence[int] | None = None,
        device: torch.device | int | str | None = None,
        vram_budget_bytes: int,
        ram_budget_bytes: int,
        weight_mode: MoEWeightMode = "mxfp4_native",
        sub4_bits: int = 2,
        sub4_codec: Sub4CodecKind | None = None,
        sub4_codec_expr: CodecExpr | None = None,
        use_fwht64: bool = True,
        fwht64_basis: Fwht64BasisKind = "rad",
        layer0_mode: Layer0ProtectMode | None = None,
        layer0_protect_bits: int | None = None,
        protected_layers: Sequence[int] = (0,),
        sub4_sparse_k: int = 2,
        copacked: bool | None = None,
        salience_path: str | Path | None = None,
        salience_power: float = DEFAULT_SALIENCE_POWER,
        salience_clamp: tuple[float, float] = DEFAULT_SALIENCE_CLAMP,
        salience_w2_mode: SalienceW2ModeKind = DEFAULT_SALIENCE_W2_MODE,
        salience_w2_prior_tokens: float = DEFAULT_SALIENCE_W2_PRIOR_TOKENS,
        io_backend: MoEIoBackendKind = "io_uring",
        aot_cache_dir: str | Path | None = None,
        min_vram_slots: int = 1,
        io_queue_depth: int = 256,
        io_threads: int = 4,
        io_uring_compiler: str | None = None,
        io_uring_cache_dir: str | Path | None = None,
        mxfp4_weight_dtype: Mxfp4WeightDtypeKind = "uint8",
        _is_protected_child: bool = False,
    ) -> None:
        self.device: torch.device = require_sm120_cuda(device)
        if weight_mode not in ("mxfp4_native", "sm120_sub4"):
            raise ValueError(f"weight_mode must be 'mxfp4_native' or 'sm120_sub4', got {weight_mode!r}")
        if io_backend not in ("io_uring", "pread"):
            raise ValueError(f"io_backend must be 'io_uring' or 'pread', got {io_backend!r}")
        if int(min_vram_slots) < 1:
            raise ValueError(f"min_vram_slots must be >= 1, got {min_vram_slots}")

        eff_layer0_mode: Layer0ProtectMode = (
            "same" if (_is_protected_child or weight_mode != "sm120_sub4")
            else _resolve_layer0_mode(layer0_mode, layer0_protect_bits)
        )
        self._is_protected_child: bool = bool(_is_protected_child)
        self._layer0_mode: Layer0ProtectMode = eff_layer0_mode
        self._mxfp4_weight_torch_dtype = _resolve_mxfp4_weight_torch_dtype(mxfp4_weight_dtype)
        self._mxfp4_scale_torch_dtype = _E8M0_DTYPE if _E8M0_DTYPE is not None else torch.uint8
        self.weight_mode: MoEWeightMode = weight_mode
        self.io_backend: MoEIoBackendKind = io_backend
        self.vram_budget_bytes: int = int(vram_budget_bytes)
        self.ram_budget_bytes: int = int(ram_budget_bytes)
        self._closed: bool = False

        self._index: _Safetensors1214ExpertIndex = _Safetensors1214ExpertIndex.open(
            checkpoint_dir,
            layers=layers,
        )
        self._io: _MoEIoUringBackend | _MoEPreadBackend | None = None
        self._protected_cache: Safetensors1214MoECache | None = None
        try:
            self._mxfp4_layout: _Mxfp4SlotLayout = self._index.mxfp4_layout
            self._sub4_layout: _Sub4SlotLayout | None = None
            self._sub4_codec_name: str | None = None
            self._uses_fwht64: bool = False
            self._fwht64_basis: Fwht64BasisKind = normalize_fwht64_basis(fwht64_basis)
            self._fwht64_rad_mask: int = 0
            self._copacked_req: bool | None = copacked
            self._sub4_copacked: bool = False
            self._sub4_layout_id: str | None = None
            self._fp4_lut_gpu: torch.Tensor | None = None
            self._fwht64_mat_gpu: torch.Tensor | None = None
            self._mxfp4_host_stage: torch.Tensor | None = None
            self._mxfp4_gpu_stage: torch.Tensor | None = None
            self._stage_h2d_event: torch.cuda.Event | None = None
            self._stage_h2d_pending: bool = False
            self._protected_layers: tuple[int, ...] = ()
            self._protected_layer_set: frozenset[int] = frozenset()
            self._protected_codec_expr: CodecExpr | None = None
            self._salience: MoESalienceTable | None = None
            self._salience_power: float = float(salience_power)
            self._salience_clamp: tuple[float, float] = parse_salience_clamp(salience_clamp)
            self._salience_w2_mode: SalienceW2ModeKind = normalize_salience_w2_mode(salience_w2_mode)
            self._salience_w2_prior_tokens: float = float(salience_w2_prior_tokens)

            if self.weight_mode == "sm120_sub4":
                if sub4_codec_expr is not None:
                    expr = sub4_codec_expr
                    codec_name = (
                        normalize_sub4_codec_name(sub4_codec, sub4_bits=sub4_bits)
                        if sub4_codec is not None
                        else _infer_sub4_codec_name(expr)
                    )
                    eff_fwht64 = bool(expr.has_hadamard_basis)
                    eff_rad_mask = extract_codec_fwht64_mask(expr) if eff_fwht64 else 0
                    if eff_fwht64 and eff_rad_mask == (int(BENT_SIGN_MASK64) & _MASK64):
                        self._fwht64_basis = "bent"
                else:
                    codec_name = normalize_sub4_codec_name(sub4_codec, sub4_bits=sub4_bits)
                    expr = resolve_phase3_sub4_codec_expr(
                        codec_name,
                        sub4_bits=sub4_bits,
                        use_fwht64=bool(use_fwht64),
                        fwht64_basis=self._fwht64_basis,
                        sparse_k=int(sub4_sparse_k),
                    )
                    eff_fwht64 = bool(use_fwht64)
                    eff_rad_mask = extract_codec_fwht64_mask(expr) if eff_fwht64 else 0
                self._sub4_codec_name = codec_name
                self._uses_fwht64 = eff_fwht64
                self._fwht64_rad_mask = eff_rad_mask
                if eff_fwht64:
                    self._fwht64_mat_gpu = _get_fwht64_matrix(
                        self.device, eff_rad_mask, inverse=False
                    )
                if salience_path is not None:
                    self._salience = load_moe_salience_table(
                        salience_path,
                        expected_fwht64=eff_fwht64,
                        expected_rad_mask=eff_rad_mask,
                        expected_hidden_dim=self._mxfp4_layout.w1_shape[1],
                        expected_inter_dim=self._mxfp4_layout.w2_shape[1],
                        expected_num_experts=self._index.num_experts,
                        expected_layers=self._index.layers,
                        w2_mode=self._salience_w2_mode,
                        w2_prior_tokens=self._salience_w2_prior_tokens,
                    )
                self._sub4_layout = self._probe_sub4_layout(
                    expr, codec_name=codec_name, uses_fwht64=eff_fwht64, copacked=copacked
                )
                self._sub4_copacked = self._sub4_layout.copacked
                self._sub4_layout_id = self._sub4_layout.layout_id
                self._slot_bytes: int = self._sub4_layout.slot_bytes
                with torch.cuda.device(self.device), allow_compiler_frontend("sm120_moe_offload.fp4_lut"):
                    self._fp4_lut_gpu = torch.tensor(_FP4_E2M1_LUT_VALS, dtype=torch.float32, device=self.device)

                if eff_layer0_mode != "same":
                    req_prot = {int(l) for l in protected_layers}
                    active_prot = tuple(l for l in self._index.layers if l in req_prot)
                    self._protected_layers = active_prot
                    self._protected_layer_set = frozenset(active_prot)
                    if eff_layer0_mode == "lut3b":
                        self._protected_codec_expr = resolve_phase3_sub4_codec_expr(
                            "lut3b",
                            sub4_bits=3,
                            use_fwht64=eff_fwht64,
                            fwht64_basis=self._fwht64_basis,
                            sparse_k=int(sub4_sparse_k),
                        )
            else:
                self._slot_bytes = self._mxfp4_layout.slot_bytes

            min_slots_i = int(min_vram_slots)
            need_prot_child = bool(self._protected_layers) and (
                self._layer0_mode == "mxfp4_native"
                or (self._layer0_mode == "lut3b" and self._sub4_codec_name != "lut3b")
            )
            active_bulk_layers = tuple(
                l for l in self._index.layers if (not need_prot_child or l not in self._protected_layer_set)
            )

            bulk_vram_budget = self.vram_budget_bytes
            bulk_ram_budget = self.ram_budget_bytes
            if need_prot_child:
                if self._layer0_mode == "mxfp4_native":
                    prot_slot_bytes = self._mxfp4_layout.slot_bytes
                    child_wm: MoEWeightMode = "mxfp4_native"
                    child_sub4_codec: Sub4CodecKind | None = None
                    child_sub4_expr: CodecExpr | None = None
                else:
                    assert self._protected_codec_expr is not None
                    prot_lay = self._probe_sub4_layout(
                        self._protected_codec_expr,
                        codec_name="lut3b",
                        uses_fwht64=self._uses_fwht64,
                        copacked=copacked,
                    )
                    prot_slot_bytes = prot_lay.slot_bytes
                    child_wm = "sm120_sub4"
                    child_sub4_codec = "lut3b"
                    child_sub4_expr = self._protected_codec_expr

                prot_exps = len(self._protected_layers) * self._index.num_experts
                bulk_exps = len(active_bulk_layers) * self._index.num_experts
                if not active_bulk_layers:
                    prot_vram_budget = self.vram_budget_bytes
                    prot_ram_budget = self.ram_budget_bytes
                    bulk_vram_budget = 0
                    bulk_ram_budget = 0
                else:
                    min_p_v = min(min_slots_i, prot_exps)
                    min_b_v = min(min_slots_i, bulk_exps)
                    min_v_need = min_p_v * prot_slot_bytes + min_b_v * self._slot_bytes
                    if self.vram_budget_bytes < min_v_need:
                        raise ValueError(
                            f"vram_budget_bytes={self.vram_budget_bytes} cannot hold protected layers "
                            f"{self._protected_layers} ({min_p_v}x{prot_slot_bytes}B) + bulk layers "
                            f"({min_b_v}x{self._slot_bytes}B); requires >= {min_v_need} bytes."
                        )
                    min_r_need = prot_slot_bytes + self._slot_bytes
                    if self.ram_budget_bytes < min_r_need:
                        raise ValueError(
                            f"ram_budget_bytes={self.ram_budget_bytes} cannot hold 1 protected slot "
                            f"({prot_slot_bytes}B) + 1 bulk slot ({self._slot_bytes}B); requires >= {min_r_need} bytes."
                        )
                    prot_w = float(prot_exps * prot_slot_bytes)
                    bulk_w = float(bulk_exps * self._slot_bytes)
                    prot_frac = prot_w / max(1.0, prot_w + bulk_w)
                    max_p_v = (self.vram_budget_bytes - min_b_v * self._slot_bytes) // prot_slot_bytes
                    target_p_v = int((float(self.vram_budget_bytes) * prot_frac) // float(prot_slot_bytes))
                    p_v_slots = min(prot_exps, max_p_v, max(min_p_v, target_p_v))
                    prot_vram_budget = p_v_slots * prot_slot_bytes
                    bulk_vram_budget = self.vram_budget_bytes - prot_vram_budget

                    max_p_r = (self.ram_budget_bytes - self._slot_bytes) // prot_slot_bytes
                    target_p_r = int((float(self.ram_budget_bytes) * prot_frac) // float(prot_slot_bytes))
                    p_r_slots = min(prot_exps, max_p_r, max(1, target_p_r))
                    prot_ram_budget = p_r_slots * prot_slot_bytes
                    bulk_ram_budget = self.ram_budget_bytes - prot_ram_budget

                self._protected_cache = Safetensors1214MoECache(
                    checkpoint_dir,
                    layers=self._protected_layers,
                    device=self.device,
                    vram_budget_bytes=prot_vram_budget,
                    ram_budget_bytes=prot_ram_budget,
                    weight_mode=child_wm,
                    sub4_bits=3,
                    sub4_codec=child_sub4_codec,
                    sub4_codec_expr=child_sub4_expr,
                    use_fwht64=self._uses_fwht64,
                    fwht64_basis=self._fwht64_basis,
                    layer0_mode="same",
                    protected_layers=(),
                    sub4_sparse_k=int(sub4_sparse_k),
                    copacked=copacked,
                    salience_path=(salience_path if child_wm == "sm120_sub4" else None),
                    salience_power=self._salience_power,
                    salience_clamp=self._salience_clamp,
                    salience_w2_mode=self._salience_w2_mode,
                    salience_w2_prior_tokens=self._salience_w2_prior_tokens,
                    io_backend=io_backend,
                    aot_cache_dir=aot_cache_dir,
                    min_vram_slots=min(min_slots_i, prot_exps),
                    io_queue_depth=io_queue_depth,
                    io_threads=io_threads,
                    io_uring_compiler=io_uring_compiler,
                    io_uring_cache_dir=io_uring_cache_dir,
                    mxfp4_weight_dtype=mxfp4_weight_dtype,
                    _is_protected_child=True,
                )

            if active_bulk_layers:
                if io_backend == "io_uring":
                    self._io = _MoEIoUringBackend(
                        queue_depth=int(io_queue_depth),
                        compiler_bin=io_uring_compiler,
                        cache_dir=io_uring_cache_dir,
                    )
                else:
                    self._io = _MoEPreadBackend(num_threads=int(io_threads))

                total_exp = len(active_bulk_layers) * self._index.num_experts
                if bulk_vram_budget < min(min_slots_i, total_exp) * self._slot_bytes:
                    raise ValueError(
                        f"vram_budget_bytes={bulk_vram_budget} cannot hold min_vram_slots={min_slots_i} "
                        f"experts in {self.weight_mode!r} mode (slot_bytes={self._slot_bytes}, "
                        f"requires >= {min(min_slots_i, total_exp) * self._slot_bytes} bytes)."
                    )
                if bulk_ram_budget < self._slot_bytes:
                    raise ValueError(
                        f"ram_budget_bytes={bulk_ram_budget} cannot hold even 1 expert slot "
                        f"in {self.weight_mode!r} mode (slot_bytes={self._slot_bytes})."
                    )

                max_vram_slots = bulk_vram_budget // self._slot_bytes
                max_ram_slots = bulk_ram_budget // self._slot_bytes
                self._num_vram_slots: int = max(min(max_vram_slots, total_exp), min(min_slots_i, total_exp))
                if self._num_vram_slots * self._slot_bytes > bulk_vram_budget:
                    raise ValueError(
                        f"vram_budget_bytes={bulk_vram_budget} insufficient for {self._num_vram_slots} slots "
                        f"x {self._slot_bytes} B/slot"
                    )
                self._num_ram_slots: int = max(1, min(max_ram_slots, total_exp))
                if self._num_ram_slots * self._slot_bytes > bulk_ram_budget:
                    raise ValueError(
                        f"ram_budget_bytes={bulk_ram_budget} insufficient for {self._num_ram_slots} slots "
                        f"x {self._slot_bytes} B/slot"
                    )
            else:
                self._num_vram_slots = 0
                self._num_ram_slots = 0

            self._aot_dir: Path | None = None
            self._flat_aot: AotFlatExpertArchive | None = None
            self._mxfp4_digest, self._mxfp4_digest_hex = _mxfp4_layout_digest(self._mxfp4_layout)
            if aot_cache_dir is not None and active_bulk_layers:
                aot_root = Path(aot_cache_dir).expanduser().resolve()
                manifest_path = aot_root / "manifest.json"
                if manifest_path.is_file():
                    flat_arch = AotFlatExpertArchive.open(aot_root, layers=active_bulk_layers)
                    try:
                        exp_digest = (
                            self._sub4_layout.codec_digest
                            if self.weight_mode == "sm120_sub4"
                            else self._mxfp4_digest
                        )
                        assert exp_digest is not None
                        for lid in flat_arch.layers:
                            lf = flat_arch.layer_info(lid)
                            if lf.weight_mode != self.weight_mode:
                                raise ValueError(
                                    f"Flat AOT manifest mismatch at {aot_root} layer {lid}: "
                                    f"manifest has weight_mode={lf.weight_mode!r}, requested {self.weight_mode!r}"
                                )
                            if lf.num_experts != self._index.num_experts:
                                raise ValueError(
                                    f"Flat AOT manifest mismatch at {aot_root} layer {lid}: "
                                    f"num_experts={lf.num_experts}, expected {self._index.num_experts}"
                                )
                            if self.weight_mode == "sm120_sub4":
                                assert self._sub4_layout is not None
                                actual_lay = lf.layout_id or SEPARATE_STREAMS_LAYOUT_ID
                                if actual_lay != self._sub4_layout.layout_id:
                                    raise ValueError(
                                        f"Flat AOT layout mismatch at {aot_root} layer {lid}: "
                                        f"manifest has layout={actual_lay!r}, requested {self._sub4_layout.layout_id!r}"
                                    )
                            if lf.slot_bytes != self._slot_bytes or lf.codec_digest != exp_digest:
                                raise ValueError(
                                    f"Flat AOT manifest codec/layout mismatch at {aot_root} layer {lid}: "
                                    f"manifest=(layout={lf.layout_id!r}, codec={lf.codec_name!r}, fwht64={lf.uses_fwht64}, "
                                    f"sparse_k={lf.sparse_k}, slot_bytes={lf.slot_bytes}, "
                                    f"digest={lf.codec_digest.hex()}), requested=(weight_mode={self.weight_mode!r}, "
                                    f"layout={self._sub4_layout_id!r}, codec={self._sub4_codec_name!r}, fwht64={self._uses_fwht64}, "
                                    f"slot_bytes={self._slot_bytes}, digest={exp_digest.hex()})"
                                )
                        if not flat_arch.layers and self.weight_mode == "sm120_sub4":
                            assert self._sub4_layout is not None
                            m_sub4 = flat_arch.manifest.get("sub4_layout")
                            m_lay = flat_arch.layout
                            if m_lay != self._sub4_layout.layout_id:
                                raise ValueError(
                                    f"Flat AOT manifest layout mismatch at {aot_root}: "
                                    f"manifest has layout={m_lay!r}, requested {self._sub4_layout.layout_id!r}"
                                )
                            if isinstance(m_sub4, dict):
                                m_dig = str(m_sub4.get("codec_digest_hex", ""))[:32]
                                if m_dig and m_dig != self._sub4_layout.codec_digest.hex():
                                    raise ValueError(
                                        f"Flat AOT manifest codec mismatch at {aot_root}: "
                                        f"manifest codec={flat_arch.codec!r} fwht64={flat_arch.fwht64} "
                                        f"sparse_k={flat_arch.sub4_sparse_k} does not match requested "
                                        f"codec={self._sub4_codec_name!r} fwht64={self._uses_fwht64}"
                                    )
                        if self.weight_mode == "sm120_sub4" and self._salience is not None:
                            m_sal_sha = str(flat_arch.manifest.get("salience_sha256") or "")
                            if m_sal_sha != self._salience.sha256:
                                raise ValueError(
                                    f"Flat AOT manifest salience_sha256 mismatch at {aot_root}: "
                                    f"manifest has {m_sal_sha!r}, requested salience {self._salience.path} "
                                    f"({self._salience.sha256})"
                                )
                    except Exception:
                        flat_arch.close()
                        raise
                    self._flat_aot = flat_arch
                elif self.weight_mode == "sm120_sub4":
                    assert self._sub4_layout is not None
                    codec_tag = re.sub(r"[^a-zA-Z0-9_.-]+", "_", self._sub4_layout.sub4_codec_name or "custom")
                    fwht_tag = (
                        f"fwht64_{self._fwht64_basis}"
                        if (self._sub4_layout.uses_fwht64 and self._fwht64_basis != "rad")
                        else ("fwht64" if self._sub4_layout.uses_fwht64 else "nofwht")
                    )
                    lay_tag = "copack64" if self._sub4_layout.copacked else "sep"
                    if self._salience is not None:
                        sal_cfg = (
                            f"p{self._salience_power:g}_c{self._salience_clamp[0]:g}-{self._salience_clamp[1]:g}"
                            f"_{self._salience_w2_mode}_pr{self._salience_w2_prior_tokens:g}"
                        )
                        sal_tag = f"_sal_{self._salience.sha256[:12]}_{sal_cfg}"
                    else:
                        sal_tag = ""
                    self._aot_dir = (
                        aot_root / f"sub4_{codec_tag}_{fwht_tag}_{lay_tag}_{self._sub4_layout.codec_digest_hex[:16]}{sal_tag}"
                    )
                    self._aot_dir.mkdir(parents=True, exist_ok=True)

            # Pre-allocate single contiguous VRAM arena and single page-locked pinned DDR5 slab.
            self._vram_mxfp4_slices: list[tuple[torch.Tensor, ...]] = []
            self._vram_sub4_slices: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor]]] = []
            self._active_bulk_layers: tuple[int, ...] = tuple(active_bulk_layers)
            self._slot_table_n_layers: int = (max(self._index.layers) + 1) if self._index.layers else 0
            self._expert_to_slot_gpu: torch.Tensor | None = None
            self._expert_to_slot_gpu_ptr: int = 0
            self._expert_to_slot_row_elems: int = int(self._index.num_experts)
            self._slab_info_cache: dict[int, GpuMoESlabInfo] = {}
            self._routing_idx_pin: torch.Tensor | None = None
            if self._num_vram_slots > 0:
                with torch.cuda.device(self.device), allow_compiler_frontend("sm120_moe_offload.alloc_arenas"):
                    self._vram_arena: torch.Tensor = torch.empty(
                        (self._num_vram_slots, self._slot_bytes),
                        dtype=torch.uint8,
                        device=self.device,
                    )
                    self._expert_to_slot_gpu = torch.full(
                        (self._slot_table_n_layers, self._index.num_experts),
                        -1,
                        dtype=torch.int32,
                        device=self.device,
                    )
                    self._expert_to_slot_gpu_ptr = int(self._expert_to_slot_gpu.data_ptr())
                self._ram_arena_flat: torch.Tensor = _alloc_pinned_u8(self._num_ram_slots * self._slot_bytes)
                with allow_compiler_frontend("sm120_moe_offload.ram_view"):
                    self._ram_arena: torch.Tensor = self._ram_arena_flat.view(self._num_ram_slots, self._slot_bytes)

                self._vram_base_ptr: int = int(self._vram_arena.data_ptr())
                self._ram_base_ptr: int = int(self._ram_arena_flat.data_ptr())

                # Pre-slice per-slot zero-copy GPU tensor views (zero allocation on VRAM hits).
                with torch.cuda.device(self.device), allow_compiler_frontend("sm120_moe_offload.preslice_views"):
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
                                is_protected=bool(self._is_protected_child),
                                layout_id="mxfp4_native",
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
                                smaps[p] = {
                                    sn: blob[so : so + sl]
                                    for sn, so, sl in slay.proj_stream_offsets[p]
                                }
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
                                is_protected=bool(self._is_protected_child),
                                layout_id=slay.layout_id,
                            )
            else:
                self._vram_base_ptr = 0
                self._ram_base_ptr = 0

            with torch.cuda.device(self.device):
                self.h2d_stream: torch.cuda.Stream = torch.cuda.Stream(device=self.device)
                self._vram_h2d_events: list[torch.cuda.Event] = [
                    torch.cuda.Event(enable_timing=False) for _ in range(self._num_vram_slots)
                ]
                self._vram_h2d_ready: list[bool] = [False] * self._num_vram_slots
                self._vram_compute_events: list[torch.cuda.Event] = [
                    torch.cuda.Event(enable_timing=False) for _ in range(self._num_vram_slots)
                ]
                self._vram_compute_pending: list[bool] = [False] * self._num_vram_slots
                self._ram_h2d_events: list[torch.cuda.Event] = [
                    torch.cuda.Event(enable_timing=False) for _ in range(self._num_ram_slots)
                ]
                self._ram_h2d_pending: list[bool] = [False] * self._num_ram_slots
                self._ram_d2h_events: list[torch.cuda.Event] = [
                    torch.cuda.Event(enable_timing=False) for _ in range(self._num_ram_slots)
                ]
                self._ram_d2h_pending: list[bool] = [False] * self._num_ram_slots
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

            self._vram_slots: list[_TierSlotState] = [_TierSlotState(s) for s in range(self._num_vram_slots)]
            self._vram_key_to_slot: dict[tuple[int, int], int] = {}
            self._vram_resident_by_layer: dict[int, set[int]] = {li: set() for li in self._active_bulk_layers}
            self._range_all_resident_cache: dict[tuple[int, int, int], bool] = {}
            self._ram_slots: list[_TierSlotState] = [_TierSlotState(s) for s in range(self._num_ram_slots)]
            self._ram_key_to_slot: dict[tuple[int, int], int] = {}
            self._tick: int = 0
            self._active_vram_slots: tuple[int, ...] = ()
            self._last_compute_stream: torch.cuda.Stream | None = None
            self._active_compute_marked: bool = True

            self._vram_hits: int = 0
            self._ram_hits: int = 0
            self._ssd_misses: int = 0
            self._evictions: int = 0
            self._ram_evictions: int = 0
            self._vram_to_ram_demotions: int = 0
            self._ssd_read_bytes: int = 0
            self._pcie_h2d_bytes: int = 0
            self._pcie_d2h_bytes: int = 0
            self._ssd_read_ms: float = 0.0
            self._h2d_ms: float = 0.0
            self._sub4_quant_ms: float = 0.0
            self._aot_cache_hits: int = 0
            self._aot_cache_writes: int = 0
            self._prefetch_vram_hits: int = 0
            self._prefetch_ram_hits: int = 0
            self._prefetch_ssd_misses: int = 0
        except Exception:
            if getattr(self, "_flat_aot", None) is not None:
                self._flat_aot.close()  # type: ignore[union-attr]
                self._flat_aot = None
            if self._protected_cache is not None:
                self._protected_cache.close()
                self._protected_cache = None
            if self._io is not None:
                self._io.close()
            self._index.close()
            raise

    @classmethod
    def open(
        cls,
        checkpoint_dir: str | Path,
        *,
        layers: Sequence[int] | None = None,
        device: torch.device | int | str | None = None,
        vram_budget_bytes: int,
        ram_budget_bytes: int,
        weight_mode: MoEWeightMode = "mxfp4_native",
        sub4_bits: int = 2,
        sub4_codec: Sub4CodecKind | None = None,
        sub4_codec_expr: CodecExpr | None = None,
        use_fwht64: bool = True,
        fwht64_basis: Fwht64BasisKind = "rad",
        layer0_mode: Layer0ProtectMode | None = None,
        layer0_protect_bits: int | None = None,
        protected_layers: Sequence[int] = (0,),
        sub4_sparse_k: int = 2,
        copacked: bool | None = None,
        salience_path: str | Path | None = None,
        salience_power: float = DEFAULT_SALIENCE_POWER,
        salience_clamp: tuple[float, float] = DEFAULT_SALIENCE_CLAMP,
        salience_w2_mode: SalienceW2ModeKind = DEFAULT_SALIENCE_W2_MODE,
        salience_w2_prior_tokens: float = DEFAULT_SALIENCE_W2_PRIOR_TOKENS,
        io_backend: MoEIoBackendKind = "io_uring",
        aot_cache_dir: str | Path | None = None,
        min_vram_slots: int = 1,
        io_queue_depth: int = 256,
        io_threads: int = 4,
        io_uring_compiler: str | None = None,
        io_uring_cache_dir: str | Path | None = None,
        mxfp4_weight_dtype: Mxfp4WeightDtypeKind = "uint8",
    ) -> Safetensors1214MoECache:
        return cls(
            checkpoint_dir,
            layers=layers,
            device=device,
            vram_budget_bytes=vram_budget_bytes,
            ram_budget_bytes=ram_budget_bytes,
            weight_mode=weight_mode,
            sub4_bits=sub4_bits,
            sub4_codec=sub4_codec,
            sub4_codec_expr=sub4_codec_expr,
            use_fwht64=use_fwht64,
            fwht64_basis=fwht64_basis,
            layer0_mode=layer0_mode,
            layer0_protect_bits=layer0_protect_bits,
            protected_layers=protected_layers,
            sub4_sparse_k=sub4_sparse_k,
            copacked=copacked,
            salience_path=salience_path,
            salience_power=salience_power,
            salience_clamp=salience_clamp,
            salience_w2_mode=salience_w2_mode,
            salience_w2_prior_tokens=salience_w2_prior_tokens,
            io_backend=io_backend,
            aot_cache_dir=aot_cache_dir,
            min_vram_slots=min_vram_slots,
            io_queue_depth=io_queue_depth,
            io_threads=io_threads,
            io_uring_compiler=io_uring_compiler,
            io_uring_cache_dir=io_uring_cache_dir,
            mxfp4_weight_dtype=mxfp4_weight_dtype,
        )

    def _probe_sub4_layout(
        self,
        expr: CodecExpr,
        *,
        codec_name: str,
        uses_fwht64: bool,
        copacked: bool | None = None,
    ) -> _Sub4SlotLayout:
        return _probe_sub4_slot_layout(
            self._mxfp4_layout,
            expr,
            codec_name=codec_name,
            uses_fwht64=uses_fwht64,
            device=self.device,
            fwht64_mat=self._fwht64_mat_gpu,
            copacked=copacked,
        )

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("Safetensors1214MoECache has been closed")

    @property
    def layers(self) -> tuple[int, ...]:
        return self._index.layers

    @property
    def num_experts(self) -> int:
        return self._index.num_experts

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
    def w1_shape(self) -> tuple[int, int]:
        return self._mxfp4_layout.w1_shape

    @property
    def w3_shape(self) -> tuple[int, int]:
        return self._mxfp4_layout.w3_shape

    @property
    def w2_shape(self) -> tuple[int, int]:
        return self._mxfp4_layout.w2_shape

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

    @property
    def sub4_copacked(self) -> bool:
        return self._sub4_copacked

    @property
    def sub4_layout_id(self) -> str | None:
        return self._sub4_layout_id

    @property
    def salience_path(self) -> Path | None:
        return self._salience.path if self._salience is not None else None

    @property
    def salience_sha256(self) -> str | None:
        return self._salience.sha256 if self._salience is not None else None

    def _salience_for_proj(self, layer: int, expert_id: int, proj_nm: str) -> torch.Tensor | None:
        if self._salience is None:
            return None
        if proj_nm in ("w1", "w3"):
            return self._salience.get_layer_w13_d(layer, self.device)
        if proj_nm == "w2":
            return self._salience.get_expert_w2_d(layer, expert_id, self.device)
        raise ValueError(f"Unknown projection {proj_nm!r} for salience lookup")

    @property
    def layer0_mode(self) -> Layer0ProtectMode:
        return self._layer0_mode

    @property
    def protected_layers(self) -> tuple[int, ...]:
        return self._protected_layers

    def is_layer_protected(self, layer: int) -> bool:
        return int(layer) in self._protected_layer_set

    @property
    def sub4_codec_expr(self) -> CodecExpr | None:
        return self._sub4_layout.codec_expr if self._sub4_layout is not None else None

    @property
    def protected_codec_expr(self) -> CodecExpr | None:
        return self._protected_codec_expr

    @property
    def realized_bpe(self) -> float:
        if self._sub4_layout is not None:
            return self._sub4_layout.realized_bpe
        mlay = self._mxfp4_layout
        tot_el = (mlay.w1_shape[0] * mlay.w1_shape[1]) + (mlay.w3_shape[0] * mlay.w3_shape[1]) + (mlay.w2_shape[0] * mlay.w2_shape[1])
        return (8.0 * float(mlay.payload_bytes)) / float(max(1, tot_el))

    @property
    def sub4_proj_stream_offsets(self) -> dict[str, tuple[tuple[str, int, int], ...]] | None:
        if self._sub4_layout is None:
            return None
        return dict(self._sub4_layout.proj_stream_offsets)

    @property
    def flat_aot_archive(self) -> AotFlatExpertArchive | None:
        if self._flat_aot is not None:
            return self._flat_aot
        if self._protected_cache is not None:
            return self._protected_cache.flat_aot_archive
        return None

    @property
    def has_flat_aot(self) -> bool:
        return self.flat_aot_archive is not None

    @property
    def aot_manifest(self) -> dict[str, Any] | None:
        arch = self.flat_aot_archive
        return arch.manifest if arch is not None else None

    def read_aot_expert_bytes(
        self,
        layer: int,
        eid: int,
        *,
        offset: int = 0,
        nbytes: int | None = None,
    ) -> bytes:
        """Read pre-packed flat AOT expert bytes for ``(layer, eid)`` (or slice for Wave 2 weight streaming)."""
        self._check_open()
        li, ei = int(layer), int(eid)
        if self._protected_cache is not None and li in self._protected_layer_set:
            return self._protected_cache.read_aot_expert_bytes(li, ei, offset=offset, nbytes=nbytes)
        if self._flat_aot is None:
            raise FileNotFoundError(
                f"No flat AOT archive attached to Safetensors1214MoECache for layer {li}"
            )
        return self._flat_aot.read_aot_expert_bytes(li, ei, offset=offset, nbytes=nbytes)

    @property
    def expert_to_slot_gpu(self) -> torch.Tensor:
        """Persistent GPU-resident ``[n_layers, n_routed_experts] int32`` VRAM slot table (``-1`` = absent)."""
        self._check_open()
        if self._expert_to_slot_gpu is not None:
            return self._expert_to_slot_gpu
        if self._protected_cache is not None:
            return self._protected_cache.expert_to_slot_gpu
        raise RuntimeError("Safetensors1214MoECache has no allocated VRAM slot table")

    def get_gpu_slot_table(self, layer: int) -> torch.Tensor:
        """Return persistent GPU ``[n_routed_experts] int32`` slot lookup table for ``layer`` (zero sync)."""
        self._check_open()
        li = int(layer)
        if li not in self._index.layers:
            raise KeyError(f"Layer {li} is not indexed by Safetensors1214MoECache (layers={self._index.layers})")
        if self._protected_cache is not None and li in self._protected_layer_set:
            return self._protected_cache.get_gpu_slot_table(li)
        return self._slab_info_cache[li].expert_to_slot

    def get_gpu_slab_info(self, layer: int) -> GpuMoESlabInfo:
        """Return contiguous GPU VRAM slab base pointers, byte stride, and ``expert_to_slot`` for ``layer``."""
        self._check_open()
        li = int(layer)
        if li not in self._index.layers:
            raise KeyError(f"Layer {li} is not indexed by Safetensors1214MoECache (layers={self._index.layers})")
        if self._protected_cache is not None and li in self._protected_layer_set:
            return self._protected_cache.get_gpu_slab_info(li)
        return self._slab_info_cache[li]

    def is_layer_all_vram_resident(
        self,
        layer: int,
        *,
        rank_expert_start: int = 0,
        rank_expert_end: int | None = None,
    ) -> bool:
        """O(1) CPU check whether all experts in ``[rank_expert_start, rank_expert_end)`` are VRAM-resident."""
        self._check_open()
        li = int(layer)
        if li not in self._index.layers:
            raise KeyError(f"Layer {li} is not indexed by Safetensors1214MoECache (layers={self._index.layers})")
        if self._protected_cache is not None and li in self._protected_layer_set:
            return self._protected_cache.is_layer_all_vram_resident(
                li,
                rank_expert_start=rank_expert_start,
                rank_expert_end=rank_expert_end,
            )
        lo = int(rank_expert_start)
        hi = self._index.num_experts if rank_expert_end is None else int(rank_expert_end)
        if lo < 0 or hi < lo or hi > self._index.num_experts:
            raise ValueError(
                f"Invalid expert range [{lo}, {hi}) for num_experts={self._index.num_experts}"
            )
        if lo == hi:
            return True
        ckey = (li, lo, hi)
        cached = self._range_all_resident_cache.get(ckey)
        if cached is not None:
            return cached
        res_set = self._vram_resident_by_layer.get(li)
        if res_set is None or len(res_set) < (hi - lo):
            ok = False
        elif lo == 0 and hi == self._index.num_experts:
            ok = len(res_set) == self._index.num_experts
        else:
            ok = all(e in res_set for e in range(lo, hi))
        self._range_all_resident_cache[ckey] = ok
        return ok

    def _invalidate_layer_residency_cache(self, layer: int) -> None:
        if not self._range_all_resident_cache:
            return
        to_del = [k for k in self._range_all_resident_cache if k[0] == layer]
        for k in to_del:
            del self._range_all_resident_cache[k]

    def _gpu_slot_table_set_async(self, layer: int, expert_id: int, slot_id: int) -> None:
        """Update GPU ``expert_to_slot[layer, expert_id]`` asynchronously on ``self.h2d_stream`` (zero sync)."""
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
            raise RuntimeError(
                f"cuMemsetD32Async failed updating expert_to_slot[{li}, {ei}]={si} (CUresult={rc})"
            )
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

    def _select_tier_victim(
        self,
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
        """Select a RAM victim slot: empty first, then VRAM-duplicate slots, then coldest RAM-only slot."""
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
            # Prefer evicting RAM copies that are already resident in VRAM (0 net expert loss).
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
        # Demote evicted VRAM slot to RAM ONLY if not already resident in RAM.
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

    def _try_open_valid_aot(self, layer: int, expert_id: int) -> int | None:
        path = self._aot_file_path(layer, expert_id)
        if path is None or not path.is_file():
            return None
        assert self._sub4_layout is not None
        expected_size = _AOT_SUB4_HEADER_STRUCT.size + self._slot_bytes
        fsize = int(path.stat().st_size)
        if fsize != expected_size:
            raise ValueError(
                f"Corrupted AOT sub4 cache file {path}: size={fsize} != expected {expected_size}"
            )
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
                raise ValueError(f"Corrupted or mismatched AOT sub4 cache header in {path}")
            return fd
        except Exception:
            os.close(fd)
            raise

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
        arr = (ctypes.c_ubyte * self._slot_bytes).from_address(self._ram_slot_ptr(r_slot))
        mv = memoryview(arr).cast("B")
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

    def _load_mxfp4_cold_misses(
        self,
        layer: int,
        misses: list[tuple[int, int]],  # [(expert_id, v_slot)]
        *,
        pin_vram: bool,
    ) -> None:
        assert self._io is not None
        lay = self._mxfp4_layout
        chunk_cap = max(1, self._num_ram_slots)
        for base in range(0, len(misses), chunk_cap):
            chunk = misses[base : base + chunk_cap]
            assigned_ram: list[tuple[int, int, int]] = []  # (ei, v_slot, r_slot)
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

                io_reqs: list[tuple[int, int, int, int]] = []
                batch_bytes = 0
                aot_hits_batch = 0
                for ei, _v_slot, r_slot in assigned_ram:
                    r_base_off = r_slot * self._slot_bytes
                    if self._flat_aot is not None and self._flat_aot.has_expert(layer, ei):
                        fd, f_off, sz = self._flat_aot.expert_file_span(layer, ei)
                        io_reqs.append((fd, f_off, sz, r_base_off))
                        batch_bytes += sz
                        aot_hits_batch += 1
                    else:
                        recs = self._index.entries[(layer, ei)]
                        for idx_t in range(6):
                            _s_idx, fd, abs_off, nb = recs[idx_t]
                            io_reqs.append((fd, abs_off, nb, r_base_off + lay.tensor_offsets[idx_t]))
                            batch_bytes += nb

                t0 = time.perf_counter()
                self._io.read_batch(io_reqs, self._ram_base_ptr)
                self._ssd_read_ms += (time.perf_counter() - t0) * 1000.0
                self._ssd_read_bytes += batch_bytes
                self._aot_cache_hits += aot_hits_batch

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

    def _load_sub4_cold_misses(
        self,
        layer: int,
        misses: list[tuple[int, int]],  # [(expert_id, v_slot)]
        *,
        pin_vram: bool,
    ) -> None:
        assert self._io is not None and self._sub4_layout is not None
        slay = self._sub4_layout
        mlay = self._mxfp4_layout

        # (ei, v_slot, fd, file_offset, read_len, close_fd_after)
        aot_hits: list[tuple[int, int, int, int, int, bool]] = []
        aot_misses: list[tuple[int, int]] = []
        try:
            for ei, v_slot in misses:
                if self._flat_aot is not None and self._flat_aot.has_expert(layer, ei):
                    fd, f_off, sz = self._flat_aot.expert_file_span(layer, ei)
                    aot_hits.append((ei, v_slot, fd, f_off, sz, False))
                    continue
                fd = self._try_open_valid_aot(layer, ei)
                if fd is not None:
                    aot_hits.append((ei, v_slot, fd, _AOT_SUB4_HEADER_STRUCT.size, self._slot_bytes, True))
                else:
                    aot_misses.append((ei, v_slot))

            # 1. Direct zero-requantization batch load for AOT-cached packed <4-bit experts.
            if aot_hits:
                chunk_cap = max(1, self._num_ram_slots)
                for base in range(0, len(aot_hits), chunk_cap):
                    chunk = aot_hits[base : base + chunk_cap]
                    assigned_ram: list[tuple[int, int, int, int, int, int]] = []  # (ei, v_slot, r_slot, fd, off, sz)
                    pinned_r: set[int] = set()
                    try:
                        for ei, v_slot, fd, f_off, sz, _close_fd in chunk:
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
                            assigned_ram.append((ei, v_slot, r_slot, fd, f_off, sz))

                        io_reqs = [
                            (fd, f_off, sz, r_slot * self._slot_bytes)
                            for _ei, _vs, r_slot, fd, f_off, sz in assigned_ram
                        ]
                        t0 = time.perf_counter()
                        self._io.read_batch(io_reqs, self._ram_base_ptr)
                        self._ssd_read_ms += (time.perf_counter() - t0) * 1000.0
                        self._ssd_read_bytes += sum(sz for _ei, _vs, _rs, _fd, _off, sz in assigned_ram)
                        self._aot_cache_hits += len(assigned_ram)

                        for ei, v_slot, r_slot, _fd, _off, _sz in assigned_ram:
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
        finally:
            for _ei, _vs, fd, _off, _sz, close_fd in aot_hits:
                if close_fd:
                    try:
                        os.close(fd)
                    except OSError:
                        pass

        # 2. On-the-fly SSD MXFP4 -> GPU SM 120 <4-bit quantize & pack -> VRAM + DDR5 + optional AOT SSD.
        if not aot_misses:
            return
        if self._mxfp4_host_stage is None:
            self._mxfp4_host_stage = _alloc_pinned_u8(mlay.slot_bytes)
            with torch.cuda.device(self.device), allow_compiler_frontend("sm120_moe_offload.sub4_stage"):
                self._mxfp4_gpu_stage = torch.empty((mlay.slot_bytes,), dtype=torch.uint8, device=self.device)
                self._stage_h2d_event = torch.cuda.Event(enable_timing=False)
                self._stage_h2d_pending = False
        assert self._mxfp4_gpu_stage is not None and self._stage_h2d_event is not None
        stage_ptr = int(self._mxfp4_host_stage.data_ptr())
        gpu_stage_ptr = int(self._mxfp4_gpu_stage.data_ptr())
        proj_pairs: tuple[tuple[str, int, int], ...] = (("w1", 0, 1), ("w3", 2, 3), ("w2", 4, 5))

        for ei, v_slot in aot_misses:
            if self._stage_h2d_pending:
                self._stage_h2d_event.synchronize()
                self._stage_h2d_pending = False
            key = (layer, ei)
            recs = self._index.entries[key]
            io_reqs = [
                (recs[idx_t][1], recs[idx_t][2], recs[idx_t][3], mlay.tensor_offsets[idx_t])
                for idx_t in range(6)
            ]
            t0 = time.perf_counter()
            self._io.read_batch(io_reqs, stage_ptr)
            self._ssd_read_ms += (time.perf_counter() - t0) * 1000.0
            self._ssd_read_bytes += mlay.payload_bytes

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
                self._evict_vram_slot(v_slot, pinned_ram_slots={r_slot})
                if self._vram_compute_pending[v_slot]:
                    self.h2d_stream.wait_event(self._vram_compute_events[v_slot])
                    self._vram_compute_pending[v_slot] = False

                tq0 = time.perf_counter()
                self._memcpy_htod_async(gpu_stage_ptr, stage_ptr, mlay.slot_bytes, record_timing=False)
                self._stage_h2d_event.record(self.h2d_stream)
                self._stage_h2d_pending = True
                with torch.cuda.stream(self.h2d_stream), allow_compiler_frontend("sm120_moe_offload.quant_sub4"):
                    dst_row = self._vram_arena[v_slot]
                    for proj_nm, w_idx, s_idx in proj_pairs:
                        w_off, w_nb, w_sh = mlay.tensor_offsets[w_idx], mlay.tensor_nbytes[w_idx], mlay.tensor_shapes[w_idx]
                        s_off, s_nb, s_sh = mlay.tensor_offsets[s_idx], mlay.tensor_nbytes[s_idx], mlay.tensor_shapes[s_idx]
                        w_gpu = self._mxfp4_gpu_stage[w_off : w_off + w_nb].view(w_sh)
                        s_gpu = self._mxfp4_gpu_stage[s_off : s_off + s_nb].view(s_sh)
                        w_f32 = decode_mxfp4_tensor(w_gpu, s_gpu, out_dtype=torch.float32, lut_f32=self._fp4_lut_gpu)
                        sal_d = self._salience_for_proj(layer, ei, proj_nm)
                        blob, s_offs = pack_phase3_sub4_tensor(
                            w_f32,
                            slay.codec_expr,
                            align_bytes=_ALIGN_BYTES,
                            fwht64_mat=self._fwht64_mat_gpu,
                            copacked=slay.copacked,
                            salience_d=sal_d,
                            salience_power=self._salience_power,
                            salience_clamp=self._salience_clamp,
                        )
                        del w_f32
                        exp_nb = slay.proj_nbytes[proj_nm]
                        if int(blob.numel()) != exp_nb or tuple(s_offs) != slay.proj_stream_offsets[proj_nm]:
                            raise RuntimeError(
                                f"Packed sub4 layout mismatch for (layer={layer}, expert={ei}, proj={proj_nm}): "
                                f"got nbytes={int(blob.numel())} offsets={s_offs}, expected nbytes={exp_nb} "
                                f"offsets={slay.proj_stream_offsets[proj_nm]}"
                            )
                        poff = slay.proj_offsets[proj_nm]
                        dst_row[poff : poff + exp_nb].copy_(blob, non_blocking=True)
                        del blob
                self._sub4_quant_ms += (time.perf_counter() - tq0) * 1000.0
                self._pcie_h2d_bytes += mlay.payload_bytes

                self._gpu_slot_table_set_async(layer, ei, v_slot)
                self._vram_h2d_events[v_slot].record(self.h2d_stream)
                self._vram_h2d_ready[v_slot] = True

                # Populate pinned DDR5 warm slab from GPU VRAM so future reloads avoid re-quantizing.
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
            sub4_codec_name=slay.sub4_codec_name,
            uses_fwht64=slay.uses_fwht64,
            is_protected=bool(self._is_protected_child or (layer in self._protected_layer_set)),
            layout_id=slay.layout_id,
        )

    def _validate_request(self, layer: int, expert_ids: Sequence[int]) -> tuple[int, list[int], list[int]]:
        self._check_open()
        li = int(layer)
        if li not in self._index.layers:
            raise KeyError(f"Layer {li} is not indexed by Safetensors1214MoECache (layers={self._index.layers})")
        req_ids = [int(e) for e in expert_ids]
        ne = self._index.num_experts
        for ei in req_ids:
            if not (0 <= ei < ne):
                raise KeyError(f"Expert (layer={li}, expert_id={ei}) out of range [0, {ne})")
        unique_ids = list(dict.fromkeys(req_ids))
        return li, req_ids, unique_ids

    def mark_compute_submitted(self, compute_stream: torch.cuda.Stream | None = None) -> None:
        """Record GPU-side completion events on ``compute_stream`` to prevent WAR clobbering on future evictions."""
        self._check_open()
        if self._protected_cache is not None:
            self._protected_cache.mark_compute_submitted(compute_stream)
        if not self._active_vram_slots:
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
        """Return zero-copy GPU views for all ``expert_ids`` in ``layer``, staging misses via DDR5/SSD."""
        li, req_ids, unique_ids = self._validate_request(layer, expert_ids)
        if self._protected_cache is not None and li in self._protected_layer_set:
            return self._protected_cache.get_experts(li, req_ids, compute_stream=compute_stream)
        if len(unique_ids) > self._num_vram_slots:
            raise RuntimeError(
                f"Layer {li} requested {len(unique_ids)} unique active experts, exceeding VRAM cache "
                f"capacity of {self._num_vram_slots} slots."
            )

        with torch.cuda.device(self.device):
            target_stream = compute_stream if compute_stream is not None else torch.cuda.current_stream(self.device)
            if not req_ids:
                return []

            # Record WAR compute events for the previous active step before unpinning its VRAM slots.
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
            ssd_misses: list[int] = []

            # Pass 1: immediately pin all VRAM hits so they can never be evicted by misses in this call.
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
                    ssd_misses.append(ei)
                    self._ssd_misses += 1

            # Pass 2: serve RAM hits via async H2D on h2d_stream (pinning their RAM slots during demotions).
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
                            raise RuntimeError(
                                f"All {self._num_vram_slots} VRAM slots are pinned; cannot stage RAM hit {key}."
                            )
                        self._evict_vram_slot(v_slot, pinned_ram_slots=pinned_ram)
                        self._issue_ram_to_vram_h2d(v_slot, r_slot, key, pin_vram=True)
                finally:
                    for r_slot in pinned_ram:
                        self._ram_slots[r_slot].pinned = False

            # Pass 3: serve SSD cold misses (reserve distinct VRAM slots upfront so none evict each other).
            if ssd_misses:
                reserved_misses: list[tuple[int, int]] = []
                reserved_v: set[int] = set()
                for ei in ssd_misses:
                    v_slot = self._select_tier_victim(self._vram_slots, exclude_slots=reserved_v)
                    if v_slot is None:
                        raise RuntimeError(
                            f"All {self._num_vram_slots} VRAM slots are pinned; cannot stage SSD miss (layer={li}, expert={ei})."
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

    def prefetch_experts(self, layer: int, expert_ids: Sequence[int]) -> None:
        """Non-blocking lookahead prefetch from RAM/SSD into VRAM on ``self.h2d_stream``."""
        li, _req_ids, unique_ids = self._validate_request(layer, expert_ids)
        if not unique_ids:
            return
        if self._protected_cache is not None and li in self._protected_layer_set:
            self._protected_cache.prefetch_experts(li, unique_ids)
            return
        with torch.cuda.device(self.device):
            protected_v: set[int] = {st.slot_id for st in self._vram_slots if st.pinned}
            for ei in unique_ids:
                if (vs := self._vram_key_to_slot.get((li, ei))) is not None:
                    protected_v.add(vs)

            ram_to_stage: list[tuple[int, int]] = []
            ssd_to_stage: list[tuple[int, int]] = []

            for ei in unique_ids:
                key = (li, ei)
                if key in self._vram_key_to_slot:
                    self._prefetch_vram_hits += 1
                    continue
                v_slot = self._select_tier_victim(self._vram_slots, exclude_slots=protected_v)
                if v_slot is None:
                    break
                protected_v.add(v_slot)
                if key in self._ram_key_to_slot:
                    self._prefetch_ram_hits += 1
                    ram_to_stage.append((ei, v_slot))
                else:
                    self._prefetch_ssd_misses += 1
                    ssd_to_stage.append((ei, v_slot))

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

            if ssd_to_stage:
                if self.weight_mode == "mxfp4_native":
                    self._load_mxfp4_cold_misses(li, ssd_to_stage, pin_vram=False)
                else:
                    self._load_sub4_cold_misses(li, ssd_to_stage, pin_vram=False)

    def prefetch_layer_async(
        self,
        next_layer: int,
        likely_eids: Sequence[int],
        *,
        allow_ssd: bool = False,
    ) -> tuple[int, ...]:
        """Non-blocking next-layer PCIe H2D promotion on ``self.h2d_stream`` behind current compute.

        When ``allow_ssd=False`` (default), promotes only Pinned-DDR5-resident experts so the
        calling thread NEVER stalls on USB NVMe reads. Updates GPU ``expert_to_slot`` strictly
        in-order on ``self.h2d_stream``.
        """
        li, req_ids, unique_ids = self._validate_request(next_layer, likely_eids)
        if not req_ids:
            return ()
        if self._protected_cache is not None and li in self._protected_layer_set:
            return self._protected_cache.prefetch_layer_async(li, req_ids, allow_ssd=allow_ssd)
        if self._num_vram_slots <= 0:
            return tuple(-1 for _ in req_ids)

        with torch.cuda.device(self.device):
            protected_v: set[int] = {st.slot_id for st in self._vram_slots if st.pinned}
            for ei in unique_ids:
                if (vs := self._vram_key_to_slot.get((li, ei))) is not None:
                    protected_v.add(vs)

            ram_to_stage: list[tuple[int, int]] = []
            ssd_to_stage: list[tuple[int, int]] = []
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
                elif allow_ssd:
                    v_slot = self._select_tier_victim(self._vram_slots, exclude_slots=protected_v)
                    if v_slot is None:
                        break
                    protected_v.add(v_slot)
                    self._prefetch_ssd_misses += 1
                    ssd_to_stage.append((ei, v_slot))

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

            if ssd_to_stage:
                if self.weight_mode == "mxfp4_native":
                    self._load_mxfp4_cold_misses(li, ssd_to_stage, pin_vram=False)
                else:
                    self._load_sub4_cold_misses(li, ssd_to_stage, pin_vram=False)

            return tuple(self._vram_key_to_slot.get((li, ei), -1) for ei in req_ids)

    def _preload_read_direct_batch(
        self,
        keys: Sequence[tuple[int, int]],
        dst_slots: Sequence[int],
        dst_base_ptr: int,
    ) -> tuple[int, int]:
        """Batch-read pre-packed flat AOT / MXFP4 experts directly into pinned slots at ``dst_base_ptr``."""
        assert self._io is not None
        io_reqs: list[tuple[int, int, int, int]] = []
        opened_legacy_fds: list[int] = []
        batch_bytes = 0
        aot_hits = 0
        mlay = self._mxfp4_layout
        try:
            for (li, ei), slot_idx in zip(keys, dst_slots):
                slot_off = int(slot_idx) * self._slot_bytes
                if self._flat_aot is not None and self._flat_aot.has_expert(li, ei):
                    fd, f_off, sz = self._flat_aot.expert_file_span(li, ei)
                    io_reqs.append((fd, f_off, sz, slot_off))
                    batch_bytes += sz
                    aot_hits += 1
                elif self.weight_mode == "mxfp4_native":
                    recs = self._index.entries[(li, ei)]
                    for idx_t in range(6):
                        _s_idx, fd, abs_off, nb = recs[idx_t]
                        io_reqs.append((fd, abs_off, nb, slot_off + mlay.tensor_offsets[idx_t]))
                        batch_bytes += nb
                else:
                    fd = self._try_open_valid_aot(li, ei)
                    if fd is None:
                        raise RuntimeError(
                            f"Internal error: _preload_read_direct_batch called on non-AOT sub4 expert {(li, ei)}"
                        )
                    opened_legacy_fds.append(fd)
                    io_reqs.append((fd, _AOT_SUB4_HEADER_STRUCT.size, self._slot_bytes, slot_off))
                    batch_bytes += self._slot_bytes
                    aot_hits += 1

            t0 = time.perf_counter()
            self._io.read_batch(io_reqs, int(dst_base_ptr))
            self._ssd_read_ms += (time.perf_counter() - t0) * 1000.0
            self._ssd_read_bytes += batch_bytes
            self._aot_cache_hits += aot_hits
            return batch_bytes, aot_hits
        finally:
            for fd in opened_legacy_fds:
                try:
                    os.close(fd)
                except OSError:
                    pass

    def _preload_is_direct_readable(self, layer: int, eid: int) -> bool:
        if self.weight_mode == "mxfp4_native":
            return True
        if self._flat_aot is not None and self._flat_aot.has_expert(layer, eid):
            return True
        p = self._aot_file_path(layer, eid)
        return p is not None and p.is_file()

    def _preload_quant_sub4_expert(self, layer: int, eid: int, dst_gpu_row: torch.Tensor) -> tuple[int, float]:
        """Read MXFP4 safetensors expert and GPU-pack Phase-3 sub-4 directly into ``dst_gpu_row``."""
        assert self._io is not None and self._sub4_layout is not None
        mlay = self._mxfp4_layout
        slay = self._sub4_layout
        if self._mxfp4_host_stage is None:
            self._mxfp4_host_stage = _alloc_pinned_u8(mlay.slot_bytes)
            with torch.cuda.device(self.device), allow_compiler_frontend("sm120_moe_offload.sub4_stage"):
                self._mxfp4_gpu_stage = torch.empty((mlay.slot_bytes,), dtype=torch.uint8, device=self.device)
                self._stage_h2d_event = torch.cuda.Event(enable_timing=False)
                self._stage_h2d_pending = False
        assert self._mxfp4_gpu_stage is not None and self._stage_h2d_event is not None
        if self._stage_h2d_pending:
            self._stage_h2d_event.synchronize()
            self._stage_h2d_pending = False

        stage_ptr = int(self._mxfp4_host_stage.data_ptr())
        gpu_stage_ptr = int(self._mxfp4_gpu_stage.data_ptr())
        recs = self._index.entries[(layer, eid)]
        io_reqs = [
            (recs[idx_t][1], recs[idx_t][2], recs[idx_t][3], mlay.tensor_offsets[idx_t])
            for idx_t in range(6)
        ]
        t0 = time.perf_counter()
        self._io.read_batch(io_reqs, stage_ptr)
        self._ssd_read_ms += (time.perf_counter() - t0) * 1000.0
        self._ssd_read_bytes += mlay.payload_bytes

        proj_pairs: tuple[tuple[str, int, int], ...] = (("w1", 0, 1), ("w3", 2, 3), ("w2", 4, 5))
        tq0 = time.perf_counter()
        self._memcpy_htod_async(gpu_stage_ptr, stage_ptr, mlay.slot_bytes, record_timing=False)
        self._stage_h2d_event.record(self.h2d_stream)
        self._stage_h2d_pending = True
        with torch.cuda.stream(self.h2d_stream), allow_compiler_frontend("sm120_moe_offload.preload_quant"):
            for proj_nm, w_idx, s_idx in proj_pairs:
                w_off, w_nb, w_sh = mlay.tensor_offsets[w_idx], mlay.tensor_nbytes[w_idx], mlay.tensor_shapes[w_idx]
                s_off, s_nb, s_sh = mlay.tensor_offsets[s_idx], mlay.tensor_nbytes[s_idx], mlay.tensor_shapes[s_idx]
                w_gpu = self._mxfp4_gpu_stage[w_off : w_off + w_nb].view(w_sh)
                s_gpu = self._mxfp4_gpu_stage[s_off : s_off + s_nb].view(s_sh)
                w_f32 = decode_mxfp4_tensor(w_gpu, s_gpu, out_dtype=torch.float32, lut_f32=self._fp4_lut_gpu)
                sal_d = self._salience_for_proj(layer, eid, proj_nm)
                blob, s_offs = pack_phase3_sub4_tensor(
                    w_f32,
                    slay.codec_expr,
                    align_bytes=_ALIGN_BYTES,
                    fwht64_mat=self._fwht64_mat_gpu,
                    copacked=slay.copacked,
                    salience_d=sal_d,
                    salience_power=self._salience_power,
                    salience_clamp=self._salience_clamp,
                )
                del w_f32
                exp_nb = slay.proj_nbytes[proj_nm]
                if int(blob.numel()) != exp_nb or tuple(s_offs) != slay.proj_stream_offsets[proj_nm]:
                    raise RuntimeError(
                        f"Packed sub4 layout mismatch for (layer={layer}, expert={eid}, proj={proj_nm})"
                    )
                poff = slay.proj_offsets[proj_nm]
                dst_gpu_row[poff : poff + exp_nb].copy_(blob, non_blocking=True)
                del blob
        q_ms = (time.perf_counter() - tq0) * 1000.0
        self._sub4_quant_ms += q_ms
        self._pcie_h2d_bytes += mlay.payload_bytes
        return mlay.payload_bytes, q_ms

    def preload_experts(
        self,
        expert_ids_by_layer: Mapping[int, Sequence[int]] | None = None,
        *,
        fill_vram: bool = True,
        fill_ram: bool = True,
        interleave_layers: bool = True,
        sync: bool = True,
    ) -> dict[str, Any]:
        """Bulk-populate VRAM slots first, then exclusive Pinned DDR5 slots (zero USB SSD decode misses).

        Uses direct zero-quantization batched ``io_uring``/``pread`` when flat AOT files match,
        populates GPU ``expert_to_slot`` immediately, and keeps VRAM & Pinned DDR5 exclusive so
        combined VRAM + DDR5 holds the maximum number of distinct experts.
        """
        self._check_open()
        t_start = time.perf_counter()

        if expert_ids_by_layer is None:
            raw_map: dict[int, list[int]] = {li: list(range(self._index.num_experts)) for li in self._index.layers}
        else:
            raw_map = {}
            for raw_l, raw_eids in expert_ids_by_layer.items():
                li, _req, uniq = self._validate_request(int(raw_l), raw_eids)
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
        ssd_bytes_total = 0
        h2d_bytes_total = 0
        sub4_quant_ms_total = 0.0

        if ordered_keys and self._num_vram_slots > 0:
            with torch.cuda.device(self.device):
                # Partition requested keys into already-resident vs candidates.
                need_vram_or_ram: list[tuple[int, int]] = []
                for key in ordered_keys:
                    if key in self._vram_key_to_slot:
                        vram_already += 1
                    else:
                        need_vram_or_ram.append(key)

                # Phase 1: Fill free VRAM slots first (zero eviction of already-resident VRAM experts).
                vram_targets: list[tuple[int, int, int]] = []  # (layer, eid, v_slot)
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

                # Split VRAM targets into RAM-already-resident, direct-readable (AOT/MXFP4), and live-quant sub4.
                vram_from_ram: list[tuple[int, int, int]] = []
                vram_direct: list[tuple[int, int, int]] = []
                vram_quant: list[tuple[int, int, int]] = []
                for li, ei, v_slot in vram_targets:
                    key = (li, ei)
                    if key in self._ram_key_to_slot:
                        vram_from_ram.append((li, ei, v_slot))
                    elif self._preload_is_direct_readable(li, ei):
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
                    # Use free RAM slots temporarily as zero-allocation pinned DMA staging buffers;
                    # fall back to a temporary 1-slot pinned buffer only if every RAM slot is occupied.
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
                            b_bytes, a_hits = self._preload_read_direct_batch(
                                [(li, ei) for li, ei, _vs in chunk],
                                use_s,
                                stage_base_ptr,
                            )
                            ssd_bytes_total += b_bytes
                            aot_hits_total += a_hits
                            for (li, ei, v_slot), rs in zip(chunk, use_s):
                                src_ptr = stage_base_ptr + rs * self._slot_bytes
                                self._memcpy_htod_async(
                                    self._vram_slot_ptr(v_slot),
                                    src_ptr,
                                    self._slot_bytes,
                                    record_timing=False,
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
                    b_bytes, q_ms = self._preload_quant_sub4_expert(li, ei, self._vram_arena[v_slot])
                    ssd_bytes_total += b_bytes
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

                # Phase 2: Fill free Pinned DDR5 RAM slots with remaining distinct experts.
                if fill_ram and remaining_for_ram:
                    free_rslots = [st.slot_id for st in self._ram_slots if st.key is None and not st.pinned]
                    fr_idx = 0
                    ram_direct: list[tuple[int, int, int]] = []  # (layer, eid, r_slot)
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
                        if self._preload_is_direct_readable(key[0], key[1]):
                            ram_direct.append((key[0], key[1], r_slot))
                        else:
                            ram_quant.append((key[0], key[1], r_slot))

                    if ram_direct:
                        batch_sz = 32
                        for b0 in range(0, len(ram_direct), batch_sz):
                            chunk = ram_direct[b0 : b0 + batch_sz]
                            for _li, _ei, rs in chunk:
                                self._wait_ram_slot_cpu_writable(rs)
                            b_bytes, a_hits = self._preload_read_direct_batch(
                                [(li, ei) for li, ei, _rs in chunk],
                                [rs for _li, _ei, rs in chunk],
                                self._ram_base_ptr,
                            )
                            ssd_bytes_total += b_bytes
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
                        with allow_compiler_frontend("sm120_moe_offload.preload_ram_quant_tmp"):
                            tmp_gpu_slot = torch.empty((self._slot_bytes,), dtype=torch.uint8, device=self.device)
                        try:
                            tmp_gpu_ptr = int(tmp_gpu_slot.data_ptr())
                            for li, ei, rs in ram_quant:
                                self._wait_ram_slot_cpu_writable(rs)
                                b_bytes, q_ms = self._preload_quant_sub4_expert(li, ei, tmp_gpu_slot)
                                ssd_bytes_total += b_bytes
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
            "ssd_read_bytes": ssd_bytes_total + int(ps.get("ssd_read_bytes", 0)),
            "pcie_h2d_bytes": h2d_bytes_total + int(ps.get("pcie_h2d_bytes", 0)),
            "sub4_quant_ms": sub4_quant_ms_total + float(ps.get("sub4_quant_ms", 0.0)),
            "sub4_quant_s": (sub4_quant_ms_total + float(ps.get("sub4_quant_ms", 0.0))) / 1000.0,
            "elapsed_ms": elapsed_ms,
        }

    def ensure_experts_for_gpu_routing(
        self,
        layer: int,
        topk_indices: torch.Tensor | None = None,
        *,
        rank_expert_start: int = 0,
        rank_expert_end: int | None = None,
        active_expert_ids_cpu: Sequence[int] | None = None,
        compute_stream: torch.cuda.Stream | None = None,
        allow_sync: bool = True,
    ) -> GpuMoERoutingResult:
        """Ensure active experts for GPU-side grouped indirect MoE are VRAM-resident with zero-sync fast path.

        - **Full-range VRAM residency fast path (``all_range_resident=True``):** ZERO ``.tolist()``,
          ZERO ``torch.where()``, ZERO CPU-GPU sync, ZERO allocations — 100% CUDA-Graph capturable!
        - **CPU-known IDs path (``active_expert_ids_cpu``):** ZERO GPU sync; stages only misses.
        - **Partial VRAM residency path (GPU ``topk_indices``):** fails closed if ``allow_sync=False``
          or currently capturing a CUDA Graph; otherwise copies the tiny ``[M, K_top]`` routing table
          to a pre-allocated pinned buffer (zero ``torch.where()``) and stages any DDR5/SSD misses.
        """
        self._check_open()
        li = int(layer)
        if li not in self._index.layers:
            raise KeyError(f"Layer {li} is not indexed by Safetensors1214MoECache (layers={self._index.layers})")
        if self._protected_cache is not None and li in self._protected_layer_set:
            return self._protected_cache.ensure_experts_for_gpu_routing(
                li,
                topk_indices,
                rank_expert_start=rank_expert_start,
                rank_expert_end=rank_expert_end,
                active_expert_ids_cpu=active_expert_ids_cpu,
                compute_stream=compute_stream,
                allow_sync=allow_sync,
            )

        lo = int(rank_expert_start)
        hi = self._index.num_experts if rank_expert_end is None else int(rank_expert_end)
        if lo < 0 or hi < lo or hi > self._index.num_experts:
            raise ValueError(f"Invalid expert range [{lo}, {hi}) for num_experts={self._index.num_experts}")

        with torch.cuda.device(self.device):
            target_stream = compute_stream if compute_stream is not None else torch.cuda.current_stream(self.device)
            slab = self._slab_info_cache[li]

            # Path 1: All experts in [lo, hi) for this layer are VRAM-resident -> 0 CPU-GPU sync, CUDA-Graph safe!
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

            # Path 2: Caller supplied CPU routing IDs (e.g. ws-1 EP worker packet) -> 0 GPU sync!
            had_sync = False
            if active_expert_ids_cpu is not None:
                in_range = list(dict.fromkeys(int(e) for e in active_expert_ids_cpu if lo <= int(e) < hi))
            else:
                # Path 3: Partial residency with GPU topk_indices -> fail closed during CUDA Graph / allow_sync=False.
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
                        f"on topk_indices (allow_sync={allow_sync}, cuda_graph_capturing={is_capturing}). "
                        "Call preload_experts(...) for the full rank expert range before CUDA Graph capture."
                    )
                with allow_compiler_frontend("sm120_moe_offload.gpu_route_check"):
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
                # All active experts for this step hit VRAM: pin & touch them with zero H2D!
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

            # Stage missing experts (while keeping already-hit experts in in_range pinned!).
            self.get_experts(li, in_range, compute_stream=target_stream)
            return GpuMoERoutingResult(
                slab=slab,
                all_hit_vram=False,
                had_cpu_sync=had_sync,
                staged_expert_ids=tuple(missing),
                all_range_resident=self.is_layer_all_vram_resident(li, rank_expert_start=lo, rank_expert_end=hi),
            )

    def stats(self) -> Safetensors1214MoECacheStats:
        if not self._closed:
            self._drain_h2d_timings(force_sync=True)
        ps = self._protected_cache.stats() if self._protected_cache is not None else None
        return Safetensors1214MoECacheStats(
            vram_hits=self._vram_hits + (ps.vram_hits if ps is not None else 0),
            ram_hits=self._ram_hits + (ps.ram_hits if ps is not None else 0),
            ssd_misses=self._ssd_misses + (ps.ssd_misses if ps is not None else 0),
            evictions=self._evictions + (ps.evictions if ps is not None else 0),
            ssd_read_bytes=self._ssd_read_bytes + (ps.ssd_read_bytes if ps is not None else 0),
            pcie_h2d_bytes=self._pcie_h2d_bytes + (ps.pcie_h2d_bytes if ps is not None else 0),
            ssd_read_ms=self._ssd_read_ms + (ps.ssd_read_ms if ps is not None else 0.0),
            h2d_ms=self._h2d_ms + (ps.h2d_ms if ps is not None else 0.0),
            vram_bytes=self.vram_bytes,
            ram_bytes=self.ram_bytes,
            vram_budget_bytes=self.vram_budget_bytes,
            ram_budget_bytes=self.ram_budget_bytes,
            slot_bytes=self._slot_bytes,
            num_vram_slots=self.num_vram_slots,
            num_ram_slots=self.num_ram_slots,
            vram_resident_experts=len(self._vram_key_to_slot) + (ps.vram_resident_experts if ps is not None else 0),
            ram_resident_experts=len(self._ram_key_to_slot) + (ps.ram_resident_experts if ps is not None else 0),
            ram_evictions=self._ram_evictions + (ps.ram_evictions if ps is not None else 0),
            vram_to_ram_demotions=self._vram_to_ram_demotions + (ps.vram_to_ram_demotions if ps is not None else 0),
            pcie_d2h_bytes=self._pcie_d2h_bytes + (ps.pcie_d2h_bytes if ps is not None else 0),
            aot_cache_hits=self._aot_cache_hits + (ps.aot_cache_hits if ps is not None else 0),
            aot_cache_writes=self._aot_cache_writes + (ps.aot_cache_writes if ps is not None else 0),
            sub4_quant_ms=self._sub4_quant_ms + (ps.sub4_quant_ms if ps is not None else 0.0),
            prefetch_vram_hits=self._prefetch_vram_hits + (ps.prefetch_vram_hits if ps is not None else 0),
            prefetch_ram_hits=self._prefetch_ram_hits + (ps.prefetch_ram_hits if ps is not None else 0),
            prefetch_ssd_misses=self._prefetch_ssd_misses + (ps.prefetch_ssd_misses if ps is not None else 0),
            weight_mode=self.weight_mode,
            io_backend=self.io_backend,
            sub4_codec_name=self._sub4_codec_name,
            uses_fwht64=self._uses_fwht64,
            layer0_mode=self._layer0_mode,
            protected_layers=self._protected_layers,
            realized_bpe=self.realized_bpe,
            sub4_layout=self._sub4_layout_id,
        )

    def reset_stats(self) -> None:
        if not self._closed:
            self._drain_h2d_timings(force_sync=True)
        if self._protected_cache is not None:
            self._protected_cache.reset_stats()
        self._vram_hits = 0
        self._ram_hits = 0
        self._ssd_misses = 0
        self._evictions = 0
        self._ram_evictions = 0
        self._vram_to_ram_demotions = 0
        self._ssd_read_bytes = 0
        self._pcie_h2d_bytes = 0
        self._pcie_d2h_bytes = 0
        self._ssd_read_ms = 0.0
        self._h2d_ms = 0.0
        self._sub4_quant_ms = 0.0
        self._aot_cache_hits = 0
        self._aot_cache_writes = 0
        self._prefetch_vram_hits = 0
        self._prefetch_ram_hits = 0
        self._prefetch_ssd_misses = 0

    def close(self) -> None:
        if self._closed:
            return
        try:
            self._drain_h2d_timings(force_sync=True)
            with torch.cuda.device(self.device):
                self.h2d_stream.synchronize()
        finally:
            self._closed = True
            if self._flat_aot is not None:
                self._flat_aot.close()
                self._flat_aot = None
            if self._protected_cache is not None:
                self._protected_cache.close()
                self._protected_cache = None
            if self._io is not None:
                self._io.close()
                self._io = None
            self._index.close()
            self._vram_h2d_events.clear()
            self._vram_h2d_ready.clear()
            self._vram_compute_events.clear()
            self._vram_compute_pending.clear()
            self._ram_h2d_events.clear()
            self._ram_h2d_pending.clear()
            self._ram_d2h_events.clear()
            self._ram_d2h_pending.clear()
            self._layer_h2d_events.clear()
            self._layer_h2d_pending.clear()
            self._pending_h2d_timings.clear()
            self._free_timing_events.clear()
            self._vram_mxfp4_slices.clear()
            self._vram_sub4_slices.clear()
            self._slab_info_cache.clear()
            self._vram_slots.clear()
            self._vram_key_to_slot.clear()
            self._vram_resident_by_layer.clear()
            self._range_all_resident_cache.clear()
            self._ram_slots.clear()
            self._ram_key_to_slot.clear()
            self._active_vram_slots = ()
            self._mxfp4_host_stage = None
            self._mxfp4_gpu_stage = None
            self._stage_h2d_event = None
            self._stage_h2d_pending = False
            self._fp4_lut_gpu = None
            self._fwht64_mat_gpu = None
            if self._salience is not None:
                self._salience.clear_device_cache()
                self._salience = None
            self._expert_to_slot_gpu = None
            self._expert_to_slot_gpu_ptr = 0
            self._routing_idx_pin = None
            if hasattr(self, "_vram_arena"):
                del self._vram_arena
            if hasattr(self, "_ram_arena"):
                del self._ram_arena
            if hasattr(self, "_ram_arena_flat"):
                del self._ram_arena_flat

    def __enter__(self) -> Safetensors1214MoECache:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


__all__ = [
    "AotFlatExpertArchive",
    "COPACKED_64X64_LAYOUT_ID",
    "Copacked64x64TileLayout",
    "DEFAULT_AOT_CACHE_DIR",
    "DEFAULT_SALIENCE_CLAMP",
    "DEFAULT_SALIENCE_POWER",
    "DEFAULT_SALIENCE_W2_MODE",
    "DEFAULT_SALIENCE_W2_PRIOR_TOKENS",
    "ExpertByteSpan",
    "ExpertMxfp4Views",
    "ExpertSub4Views",
    "Fwht64BasisKind",
    "GpuMoERoutingResult",
    "GpuMoESlabInfo",
    "GroupedProjStreamSpec",
    "HostPinnedExpertStore",
    "Layer0ProtectMode",
    "MoEIoBackendKind",
    "MoEMode",
    "MoEOffloadStats",
    "MoESalienceTable",
    "MoEWeightMode",
    "Mxfp4WeightDtypeKind",
    "SEPARATE_STREAMS_LAYOUT_ID",
    "SM120MoEOffloader",
    "Safetensors1214MoECache",
    "Safetensors1214MoECacheStats",
    "SalienceW2ModeKind",
    "Sub4CodecKind",
    "Sub4LayoutId",
    "VramExpertCache",
    "can_copack_phase3_codec",
    "copack_phase3_streams_64x64",
    "decode_mxfp4_tensor",
    "dequant_phase3_sub4_streams",
    "describe_copacked_64x64_layout",
    "extract_codec_fwht64_mask",
    "fwht64_rademacher_gpu",
    "load_aot_manifest",
    "load_moe_salience_table",
    "measure_phase3_sub4_snr",
    "normalize_fwht64_basis",
    "normalize_salience_w2_mode",
    "normalize_sub4_codec_name",
    "pack_aot_flat_layer_header",
    "pack_phase3_sub4_streams",
    "pack_phase3_sub4_tensor",
    "parse_moe_param_name",
    "parse_salience_clamp",
    "read_aot_expert_bytes",
    "remap_tile_tasks",
    "require_sm120_cuda",
    "resolve_fwht64_basis",
    "resolve_phase3_sub4_codec_expr",
    "uncopack_phase3_streams_64x64",
]
