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
from .codec_algebra import CodecExpr, StreamLutCode
from .codec_types import Direction, ExecCodomain, StreamRole
from .eager_guard import allow_compiler_frontend
from .sm120_nvrtc_runtime import CUDA_SUCCESS, CudaDriverBinding

MoEMode = Literal["explicit_active", "grouped_indirect"]
MoEWeightMode = Literal["mxfp4_native", "sm120_sub4"]
MoEIoBackendKind = Literal["io_uring", "pread"]
Mxfp4WeightDtypeKind = Literal["uint8", "int8", "float4_e2m1fn_x2"]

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
    proj_offsets: dict[str, int]
    proj_nbytes: dict[str, int]
    proj_stream_offsets: dict[str, tuple[tuple[str, int, int], ...]]
    w1_shape: tuple[int, int]
    w3_shape: tuple[int, int]
    w2_shape: tuple[int, int]
    slot_bytes: int
    codec_digest: bytes
    codec_digest_hex: str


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
    ) -> None:
        self.checkpoint_dir = checkpoint_dir
        self.layers = layers
        self.num_experts = num_experts
        self.shard_paths = shard_paths
        self._shard_fds = shard_fds
        # (layer, expert_id) -> 6 tuples of (shard_idx, fd, abs_data_offset, nbytes)
        self.entries = entries
        self.mxfp4_layout = mxfp4_layout
        self._closed = False

    @classmethod
    def open(
        cls,
        checkpoint_dir: str | Path,
        *,
        layers: Sequence[int] | None = None,
    ) -> _Safetensors1214ExpertIndex:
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
                if isinstance(tc, dict) and "n_routed_experts" in tc:
                    expected_n_experts = int(tc["n_routed_experts"])
            except (OSError, json.JSONDecodeError, ValueError, TypeError) as exc:
                raise ValueError(f"Failed to parse {cfg_path}: {exc}") from exc

        discovered: dict[int, dict[int, dict[str, str]]] = {}
        for tkey, shard_rel in weight_map.items():
            m = _RE_1214_EXPERT_TENSOR.match(str(tkey))
            if m is None:
                continue
            li, ei = int(m.group(1)), int(m.group(2))
            field_nm = f"{m.group(3)}.{m.group(4)}"
            if not isinstance(shard_rel, str) or not shard_rel:
                raise ValueError(f"Invalid shard filename {shard_rel!r} for tensor {tkey!r}")
            discovered.setdefault(li, {}).setdefault(ei, {})[field_nm] = shard_rel

        if not discovered:
            raise ValueError(f"No routed MoE expert tensors found in {index_path}")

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
                        tkey = f"layers.{li}.ffn.experts.{ei}.{field_nm}"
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
            "prefetch_vram_hits": self.prefetch_vram_hits,
            "prefetch_ram_hits": self.prefetch_ram_hits,
            "prefetch_ssd_misses": self.prefetch_ssd_misses,
            "vram_hit_rate": self.vram_hit_rate,
            "ram_hit_rate": self.ram_hit_rate,
            "ssd_miss_rate": self.ssd_miss_rate,
            "weight_mode": self.weight_mode,
            "io_backend": self.io_backend,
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
        sub4_codec_expr: CodecExpr | None = None,
        io_backend: MoEIoBackendKind = "io_uring",
        aot_cache_dir: str | Path | None = None,
        min_vram_slots: int = 1,
        io_queue_depth: int = 256,
        io_threads: int = 4,
        io_uring_compiler: str | None = None,
        io_uring_cache_dir: str | Path | None = None,
        mxfp4_weight_dtype: Mxfp4WeightDtypeKind = "uint8",
    ) -> None:
        self.device: torch.device = require_sm120_cuda(device)
        if weight_mode not in ("mxfp4_native", "sm120_sub4"):
            raise ValueError(f"weight_mode must be 'mxfp4_native' or 'sm120_sub4', got {weight_mode!r}")
        if io_backend not in ("io_uring", "pread"):
            raise ValueError(f"io_backend must be 'io_uring' or 'pread', got {io_backend!r}")
        if int(min_vram_slots) < 1:
            raise ValueError(f"min_vram_slots must be >= 1, got {min_vram_slots}")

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
        try:
            if io_backend == "io_uring":
                self._io = _MoEIoUringBackend(
                    queue_depth=int(io_queue_depth),
                    compiler_bin=io_uring_compiler,
                    cache_dir=io_uring_cache_dir,
                )
            else:
                self._io = _MoEPreadBackend(num_threads=int(io_threads))

            self._mxfp4_layout: _Mxfp4SlotLayout = self._index.mxfp4_layout
            self._sub4_layout: _Sub4SlotLayout | None = None
            self._fp4_lut_gpu: torch.Tensor | None = None
            self._mxfp4_host_stage: torch.Tensor | None = None

            if self.weight_mode == "sm120_sub4":
                if sub4_codec_expr is not None:
                    expr = sub4_codec_expr
                else:
                    b_i = int(sub4_bits)
                    if b_i not in (2, 3):
                        raise ValueError(f"sub4_bits must be 2 or 3 when sub4_codec_expr is None, got {sub4_bits!r}")
                    expr = StreamLutCode(
                        bits_per_index=b_i,
                        group_dim=1,
                        stages=1,
                        codebook_codomain=ExecCodomain.I8,
                        scale_fmt=ScaleFmt.BLK64_FP16,
                    )
                self._sub4_layout = self._probe_sub4_layout(expr)
                self._slot_bytes: int = self._sub4_layout.slot_bytes
                with torch.cuda.device(self.device), allow_compiler_frontend("sm120_moe_offload.fp4_lut"):
                    self._fp4_lut_gpu = torch.tensor(_FP4_E2M1_LUT_VALS, dtype=torch.float32, device=self.device)
            else:
                self._slot_bytes = self._mxfp4_layout.slot_bytes

            min_slots_i = int(min_vram_slots)
            if self.vram_budget_bytes < min_slots_i * self._slot_bytes:
                raise ValueError(
                    f"vram_budget_bytes={self.vram_budget_bytes} cannot hold min_vram_slots={min_slots_i} "
                    f"experts in {self.weight_mode!r} mode (slot_bytes={self._slot_bytes}, "
                    f"requires >= {min_slots_i * self._slot_bytes} bytes)."
                )
            if self.ram_budget_bytes < self._slot_bytes:
                raise ValueError(
                    f"ram_budget_bytes={self.ram_budget_bytes} cannot hold even 1 expert slot "
                    f"in {self.weight_mode!r} mode (slot_bytes={self._slot_bytes})."
                )

            max_vram_slots = self.vram_budget_bytes // self._slot_bytes
            max_ram_slots = self.ram_budget_bytes // self._slot_bytes
            total_exp = self._index.total_experts
            self._num_vram_slots: int = max(min(max_vram_slots, total_exp), min(min_slots_i, total_exp))
            if self._num_vram_slots * self._slot_bytes > self.vram_budget_bytes:
                raise ValueError(
                    f"vram_budget_bytes={self.vram_budget_bytes} insufficient for {self._num_vram_slots} slots "
                    f"x {self._slot_bytes} B/slot"
                )
            self._num_ram_slots: int = max(1, min(max_ram_slots, total_exp))
            if self._num_ram_slots * self._slot_bytes > self.ram_budget_bytes:
                raise ValueError(
                    f"ram_budget_bytes={self.ram_budget_bytes} insufficient for {self._num_ram_slots} slots "
                    f"x {self._slot_bytes} B/slot"
                )

            self._aot_dir: Path | None = None
            if aot_cache_dir is not None and self.weight_mode == "sm120_sub4":
                assert self._sub4_layout is not None
                self._aot_dir = Path(aot_cache_dir).expanduser().resolve() / f"sub4_{self._sub4_layout.codec_digest_hex[:16]}"
                self._aot_dir.mkdir(parents=True, exist_ok=True)

            # Pre-allocate single contiguous VRAM arena and single page-locked pinned DDR5 slab.
            with torch.cuda.device(self.device), allow_compiler_frontend("sm120_moe_offload.alloc_arenas"):
                self._vram_arena: torch.Tensor = torch.empty(
                    (self._num_vram_slots, self._slot_bytes),
                    dtype=torch.uint8,
                    device=self.device,
                )
            self._ram_arena_flat: torch.Tensor = _alloc_pinned_u8(self._num_ram_slots * self._slot_bytes)
            with allow_compiler_frontend("sm120_moe_offload.ram_view"):
                self._ram_arena: torch.Tensor = self._ram_arena_flat.view(self._num_ram_slots, self._slot_bytes)

            self._vram_base_ptr: int = int(self._vram_arena.data_ptr())
            self._ram_base_ptr: int = int(self._ram_arena_flat.data_ptr())

            # Pre-slice per-slot zero-copy GPU tensor views (zero allocation on VRAM hits).
            self._vram_mxfp4_slices: list[tuple[torch.Tensor, ...]] = []
            self._vram_sub4_slices: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor]]] = []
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

            self._vram_slots: list[_TierSlotState] = [_TierSlotState(s) for s in range(self._num_vram_slots)]
            self._vram_key_to_slot: dict[tuple[int, int], int] = {}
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
        sub4_codec_expr: CodecExpr | None = None,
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
            sub4_codec_expr=sub4_codec_expr,
            io_backend=io_backend,
            aot_cache_dir=aot_cache_dir,
            min_vram_slots=min_vram_slots,
            io_queue_depth=io_queue_depth,
            io_threads=io_threads,
            io_uring_compiler=io_uring_compiler,
            io_uring_cache_dir=io_uring_cache_dir,
            mxfp4_weight_dtype=mxfp4_weight_dtype,
        )

    def _probe_sub4_layout(self, expr: CodecExpr) -> _Sub4SlotLayout:
        from .codec_optimizer import pack_codec_streams_for_micro_ir

        w1_sh = self._mxfp4_layout.w1_shape
        w3_sh = self._mxfp4_layout.w3_shape
        w2_sh = self._mxfp4_layout.w2_shape
        with torch.cuda.device(self.device), allow_compiler_frontend("sm120_moe_offload.probe_sub4"):
            d1 = torch.full(w1_sh, 0.01, dtype=torch.float32, device=self.device)
            b1, so1 = pack_codec_streams_for_micro_ir(d1, expr, align_bytes=_ALIGN_BYTES)
            nb1 = int(b1.numel())
            del d1, b1

            if w3_sh == w1_sh:
                nb3, so3 = nb1, so1
            else:
                d3 = torch.full(w3_sh, 0.01, dtype=torch.float32, device=self.device)
                b3, so3 = pack_codec_streams_for_micro_ir(d3, expr, align_bytes=_ALIGN_BYTES)
                nb3 = int(b3.numel())
                del d3, b3

            d2 = torch.full(w2_sh, 0.01, dtype=torch.float32, device=self.device)
            b2, so2 = pack_codec_streams_for_micro_ir(d2, expr, align_bytes=_ALIGN_BYTES)
            nb2 = int(b2.numel())
            del d2, b2

        off_w1 = 0
        off_w3 = _align_up(off_w1 + nb1)
        off_w2 = _align_up(off_w3 + nb3)
        slot_bytes = _align_up(off_w2 + nb2)

        fp_payload = json.dumps(
            {
                "fmt": "sub4_v1",
                "codec": repr(expr),
                "stream_i8_levels": {str(k): list(v) for k, v in sorted(STREAM_I8_LEVELS.items())},
                "shapes": [list(w1_sh), list(w3_sh), list(w2_sh)],
                "offsets": {
                    "w1": [list(t) for t in so1],
                    "w3": [list(t) for t in so3],
                    "w2": [list(t) for t in so2],
                },
                "slot_bytes": slot_bytes,
            },
            sort_keys=True,
        ).encode("utf-8")
        digest_full = hashlib.sha256(fp_payload).digest()
        return _Sub4SlotLayout(
            codec_expr=expr,
            proj_offsets={"w1": off_w1, "w3": off_w3, "w2": off_w2},
            proj_nbytes={"w1": nb1, "w3": nb3, "w2": nb2},
            proj_stream_offsets={"w1": tuple(so1), "w3": tuple(so3), "w2": tuple(so2)},
            w1_shape=w1_sh,
            w3_shape=w3_sh,
            w2_shape=w2_sh,
            slot_bytes=slot_bytes,
            codec_digest=digest_full[:16],
            codec_digest_hex=digest_full.hex(),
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
        return self._num_vram_slots

    @property
    def num_ram_slots(self) -> int:
        return self._num_ram_slots

    @property
    def vram_bytes(self) -> int:
        return 0 if self._closed else (self._num_vram_slots * self._slot_bytes)

    @property
    def ram_bytes(self) -> int:
        return 0 if self._closed else (self._num_ram_slots * self._slot_bytes)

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
    def sub4_codec_expr(self) -> CodecExpr | None:
        return self._sub4_layout.codec_expr if self._sub4_layout is not None else None

    @property
    def sub4_proj_stream_offsets(self) -> dict[str, tuple[tuple[str, int, int], ...]] | None:
        if self._sub4_layout is None:
            return None
        return dict(self._sub4_layout.proj_stream_offsets)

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
        # Demote evicted VRAM slot to RAM ONLY if not already resident in RAM.
        if old_key in self._ram_key_to_slot:
            return
        demote_r = self._select_tier_victim(self._ram_slots, exclude_slots=pinned_ram_slots)
        if demote_r is None:
            return
        rst = self._ram_slots[demote_r]
        if rst.key is not None:
            del self._ram_key_to_slot[rst.key]
            self._ram_evictions += 1
        if self._vram_compute_pending[v_slot]:
            self.h2d_stream.wait_event(self._vram_compute_events[v_slot])
            self._vram_compute_pending[v_slot] = False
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
                    r_slot = self._select_tier_victim(self._ram_slots, exclude_slots=pinned_r)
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
                for ei, _v_slot, r_slot in assigned_ram:
                    recs = self._index.entries[(layer, ei)]
                    r_base_off = r_slot * self._slot_bytes
                    for idx_t in range(6):
                        _s_idx, fd, abs_off, nb = recs[idx_t]
                        io_reqs.append((fd, abs_off, nb, r_base_off + lay.tensor_offsets[idx_t]))
                        batch_bytes += nb

                t0 = time.perf_counter()
                self._io.read_batch(io_reqs, self._ram_base_ptr)
                self._ssd_read_ms += (time.perf_counter() - t0) * 1000.0
                self._ssd_read_bytes += batch_bytes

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
        from .codec_optimizer import pack_codec_streams_for_micro_ir

        assert self._io is not None and self._sub4_layout is not None
        slay = self._sub4_layout
        mlay = self._mxfp4_layout

        aot_hits: list[tuple[int, int, int]] = []  # (ei, v_slot, fd)
        aot_misses: list[tuple[int, int]] = []     # (ei, v_slot)
        try:
            for ei, v_slot in misses:
                fd = self._try_open_valid_aot(layer, ei)
                if fd is not None:
                    aot_hits.append((ei, v_slot, fd))
                else:
                    aot_misses.append((ei, v_slot))

            # 1. Direct zero-requantization batch load for AOT-cached packed <4-bit experts.
            if aot_hits:
                chunk_cap = max(1, self._num_ram_slots)
                for base in range(0, len(aot_hits), chunk_cap):
                    chunk = aot_hits[base : base + chunk_cap]
                    assigned_ram: list[tuple[int, int, int, int]] = []  # (ei, v_slot, r_slot, fd)
                    pinned_r: set[int] = set()
                    try:
                        for ei, v_slot, fd in chunk:
                            r_slot = self._select_tier_victim(self._ram_slots, exclude_slots=pinned_r)
                            assert r_slot is not None
                            rst = self._ram_slots[r_slot]
                            if rst.key is not None:
                                del self._ram_key_to_slot[rst.key]
                                rst.key = None
                                self._ram_evictions += 1
                            rst.pinned = True
                            pinned_r.add(r_slot)
                            self._wait_ram_slot_cpu_writable(r_slot)
                            assigned_ram.append((ei, v_slot, r_slot, fd))

                        io_reqs = [
                            (fd, _AOT_SUB4_HEADER_STRUCT.size, self._slot_bytes, r_slot * self._slot_bytes)
                            for _ei, _vs, r_slot, fd in assigned_ram
                        ]
                        t0 = time.perf_counter()
                        self._io.read_batch(io_reqs, self._ram_base_ptr)
                        self._ssd_read_ms += (time.perf_counter() - t0) * 1000.0
                        self._ssd_read_bytes += len(assigned_ram) * self._slot_bytes
                        self._aot_cache_hits += len(assigned_ram)

                        for ei, v_slot, r_slot, _fd in assigned_ram:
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
            for _ei, _vs, fd in aot_hits:
                try:
                    os.close(fd)
                except OSError:
                    pass

        # 2. On-the-fly SSD MXFP4 -> GPU SM 120 <4-bit quantize & pack -> VRAM + DDR5 + optional AOT SSD.
        if not aot_misses:
            return
        if self._mxfp4_host_stage is None:
            with allow_compiler_frontend("sm120_moe_offload.sub4_stage"):
                self._mxfp4_host_stage = torch.empty((mlay.slot_bytes,), dtype=torch.uint8, device="cpu")
        stage_ptr = int(self._mxfp4_host_stage.data_ptr())
        proj_pairs: tuple[tuple[str, int, int], ...] = (("w1", 0, 1), ("w3", 2, 3), ("w2", 4, 5))

        for ei, v_slot in aot_misses:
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

            r_slot = self._select_tier_victim(self._ram_slots)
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
                with torch.cuda.stream(self.h2d_stream), allow_compiler_frontend("sm120_moe_offload.quant_sub4"):
                    dst_row = self._vram_arena[v_slot]
                    for proj_nm, w_idx, s_idx in proj_pairs:
                        w_off, w_nb, w_sh = mlay.tensor_offsets[w_idx], mlay.tensor_nbytes[w_idx], mlay.tensor_shapes[w_idx]
                        s_off, s_nb, s_sh = mlay.tensor_offsets[s_idx], mlay.tensor_nbytes[s_idx], mlay.tensor_shapes[s_idx]
                        w_gpu = self._mxfp4_host_stage[w_off : w_off + w_nb].view(w_sh).to(device=self.device, non_blocking=False)
                        s_gpu = self._mxfp4_host_stage[s_off : s_off + s_nb].view(s_sh).to(device=self.device, non_blocking=False)
                        w_f32 = decode_mxfp4_tensor(w_gpu, s_gpu, out_dtype=torch.float32, lut_f32=self._fp4_lut_gpu)
                        del w_gpu, s_gpu
                        blob, s_offs = pack_codec_streams_for_micro_ir(w_f32, slay.codec_expr, align_bytes=_ALIGN_BYTES)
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

    def stats(self) -> Safetensors1214MoECacheStats:
        if not self._closed:
            self._drain_h2d_timings(force_sync=True)
        return Safetensors1214MoECacheStats(
            vram_hits=self._vram_hits,
            ram_hits=self._ram_hits,
            ssd_misses=self._ssd_misses,
            evictions=self._evictions,
            ssd_read_bytes=self._ssd_read_bytes,
            pcie_h2d_bytes=self._pcie_h2d_bytes,
            ssd_read_ms=self._ssd_read_ms,
            h2d_ms=self._h2d_ms,
            vram_bytes=self.vram_bytes,
            ram_bytes=self.ram_bytes,
            vram_budget_bytes=self.vram_budget_bytes,
            ram_budget_bytes=self.ram_budget_bytes,
            slot_bytes=self._slot_bytes,
            num_vram_slots=self._num_vram_slots,
            num_ram_slots=self._num_ram_slots,
            vram_resident_experts=len(self._vram_key_to_slot),
            ram_resident_experts=len(self._ram_key_to_slot),
            ram_evictions=self._ram_evictions,
            vram_to_ram_demotions=self._vram_to_ram_demotions,
            pcie_d2h_bytes=self._pcie_d2h_bytes,
            aot_cache_hits=self._aot_cache_hits,
            aot_cache_writes=self._aot_cache_writes,
            sub4_quant_ms=self._sub4_quant_ms,
            prefetch_vram_hits=self._prefetch_vram_hits,
            prefetch_ram_hits=self._prefetch_ram_hits,
            prefetch_ssd_misses=self._prefetch_ssd_misses,
            weight_mode=self.weight_mode,
            io_backend=self.io_backend,
        )

    def reset_stats(self) -> None:
        if not self._closed:
            self._drain_h2d_timings(force_sync=True)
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
            self._pending_h2d_timings.clear()
            self._free_timing_events.clear()
            self._vram_mxfp4_slices.clear()
            self._vram_sub4_slices.clear()
            self._vram_slots.clear()
            self._vram_key_to_slot.clear()
            self._ram_slots.clear()
            self._ram_key_to_slot.clear()
            self._active_vram_slots = ()
            self._mxfp4_host_stage = None
            self._fp4_lut_gpu = None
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
    "ExpertByteSpan",
    "ExpertMxfp4Views",
    "ExpertSub4Views",
    "GroupedProjStreamSpec",
    "HostPinnedExpertStore",
    "MoEIoBackendKind",
    "MoEMode",
    "MoEOffloadStats",
    "MoEWeightMode",
    "Mxfp4WeightDtypeKind",
    "SM120MoEOffloader",
    "Safetensors1214MoECache",
    "Safetensors1214MoECacheStats",
    "VramExpertCache",
    "decode_mxfp4_tensor",
    "parse_moe_param_name",
    "remap_tile_tasks",
    "require_sm120_cuda",
]
