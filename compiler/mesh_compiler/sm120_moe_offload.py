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

import ctypes
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import torch

from .codec_types import Direction, StreamRole
from .eager_guard import allow_compiler_frontend
from .sm120_nvrtc_runtime import CUDA_SUCCESS, CudaDriverBinding

MoEMode = Literal["explicit_active", "grouped_indirect"]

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


__all__ = [
    "ExpertByteSpan",
    "GroupedProjStreamSpec",
    "HostPinnedExpertStore",
    "MoEMode",
    "MoEOffloadStats",
    "SM120MoEOffloader",
    "VramExpertCache",
    "parse_moe_param_name",
    "remap_tile_tasks",
    "require_sm120_cuda",
]
