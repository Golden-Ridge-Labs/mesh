# SPDX-License-Identifier: Apache-2.0
"""Declarative Compute, AIR Capability & Interconnect Model (CU -> Die -> Node -> ClusterGraph)
and closed-form roofline, tiling, and transport solvers.
"""

from __future__ import annotations

from .physical_types import MappingKind, MemoryModel, DomainBindingRecipe, EngineKind

import glob, hashlib, json, math, os, subprocess, sys
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, replace
from enum import Enum
from functools import lru_cache, wraps
from pathlib import Path
from typing import Any

from .operation_types import CollectiveAlgebra, TransportKind
from .topology import DirectedLink, TopologyGraph

def _to_json_val(v: Any) -> Any:
    if isinstance(v, Enum): return v.value
    if hasattr(v, "to_dict"): return v.to_dict()
    if isinstance(v, DirectedLink): return {"src": v.src, "dst": v.dst, "cables": v.cables, "rate_gbs": v.rate_gbs, "latency_us": v.latency_us}
    return [_to_json_val(x) for x in v] if isinstance(v, (tuple, list)) else v

def _dc_to_dict(obj: Any) -> dict[str, Any]:
    return {f.name: _to_json_val(getattr(obj, f.name)) for f in fields(obj)}

def _dc_from_dict(cls: type, data: Mapping[str, Any], extra: Mapping[str, Any] | None = None) -> Any:
    casts: dict[str, Any] = {
        "memory_model": MemoryModel, "mapping_kind": MappingKind, "domain_binding_recipe": DomainBindingRecipe,
        "engine_id": EngineKind, "src_engine": EngineKind, "dst_engine": EngineKind,
        "operand": HwOperand, "accum_operand": HwOperand, "cu": ComputeUnitArch.from_dict,
        "mma_units": lambda v: tuple(MmaUnitSpec.from_dict(m) for m in v), "dies": lambda v: tuple(DieArch.from_dict(d) for d in v),
        "inter_die_links": lambda v: tuple(DirectedLink(lk["src"], lk["dst"], int(lk["cables"]), float(lk["rate_gbs"]), float(lk["latency_us"])) for lk in v),
        "max_grid_dims": lambda v: (int(v[0]), int(v[1]), int(v[2])), "engines": lambda v: tuple(EngineSpec.from_dict(e) for e in v),
        "handoff_matrix": lambda v: tuple(EngineHandoffSpec.from_dict(h) for h in v), "direct_doorbell_targets": lambda v: tuple(EngineKind(x) for x in v),
        "direct_doorbell_edges": lambda v: tuple((EngineKind(a), EngineKind(b)) for a, b in v),
        "die_fabric": DieFabricCaps.from_dict, "die_dma_affinity": lambda v: tuple(int(x) for x in v),
        "tg_placement": TGPlacementLaw.from_dict, "cycle": lambda v: tuple(int(x) for x in v),
        "execution_contract": ExecutionContract.from_dict,
        "domain_cluster_group_ids": lambda v: tuple(int(x) for x in v),
        "access_paths": lambda v: tuple(AccessPathSpec.from_dict(a) for a in v),
        "sync_primitives": lambda v: tuple(SyncPrimitiveSpec.from_dict(s) for s in v),
        "supported_isas": lambda v: tuple(str(x).strip().lower() for x in v),
    }
    return cls(**{f.name: (extra[f.name] if extra and f.name in extra else (casts[f.name](data[f.name]) if f.name in casts else data[f.name])) for f in fields(cls) if (extra and f.name in extra) or f.name in data})

class HwOperand(str, Enum):
    F32, F16, BF16, I8, FP8, FP4 = "f32", "f16", "bf16", "i8", "fp8", "fp4"

@dataclass(frozen=True)
class MmaUnitSpec:
    operand: HwOperand; tile_m: int; tile_n: int; tile_k: int; ops_per_cycle: float
    accum_operand: HwOperand = HwOperand.F32; acc_bits: int = 32; supports_tg_operand: bool = True
    supports_online_input_quant: bool = False; online_input_quant_ops: float = 0.0; concurrent_with_alu: bool = True
    to_dict = _dc_to_dict
    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MmaUnitSpec: return _dc_from_dict(cls, data)

@dataclass(frozen=True)
class ComputeUnitArch:
    reg_file_bytes: int; max_regs_per_thread: int; reg_alloc_granularity: int
    sram_bytes: int; reserved_sram_bytes: int; sram_banks: int; sram_bank_width_bytes: int; sram_bw_bytes_per_cycle: float
    l1_bytes: int; cacheline_bytes: int; sector_bytes: int
    warp_size: int; warp_schedulers: int; max_warps_per_cu: int; max_threads_per_tg: int; max_resident_tgs_per_cu: int
    alu_f32_ops_per_cycle: float; alu_int_ops_per_cycle: float; sfu_ops_per_cycle: float
    mma_units: tuple[MmaUnitSpec, ...]
    reg_word_bytes: int = 4; uniform_reg_count: int = 64; clock_ghz: float = 1.60
    sram_latency_cycles: int = 4; l1_latency_ns: float = 12.0; mma_latency_cycles: int = 16; barrier_latency_cycles: int = 32
    supports_hw_oob_zero: bool = False; explicit_smem_staging: bool = False
    to_dict = _dc_to_dict
    usable_sram_bytes = property(lambda self: max(0, self.sram_bytes - self.reserved_sram_bytes))
    reg_file_words = property(lambda self: self.reg_file_bytes // max(1, self.reg_word_bytes))
    def mma_for(self, operand: HwOperand) -> MmaUnitSpec | None: return next((s for s in self.mma_units if s.operand == operand), None)
    def sram_per_cta(self, ctas_per_cu: int = 1) -> int: return max(0, (self.sram_bytes // max(1, int(ctas_per_cu))) - self.reserved_sram_bytes)
    def max_regs_per_thread_for(self, warps_per_cta: int, ctas_per_cu: int = 1) -> int:
        threads, gran = max(1, int(warps_per_cta) * self.warp_size * max(1, int(ctas_per_cu))), max(1, self.reg_alloc_granularity)
        return (min(self.max_regs_per_thread, self.reg_file_words // threads) // gran) * gran
    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ComputeUnitArch: return _dc_from_dict(cls, data)

@dataclass(frozen=True)
class DieArch:
    cu: ComputeUnitArch; cus_per_die: int; subdivisions: int; l2_partitions: int; l2_bytes: int; l2_bw_gbs: float
    coherence_line_bytes: int; dram_bytes: int; dram_bw_gbs: float; clock_ghz: float
    memory_model: MemoryModel = MemoryModel.UNIFIED_ZERO_COPY; host_dma_bw_gbs: float = 0.0; l2_latency_ns: float = 28.0; l2_compute_overlap: bool = True
    slc_bytes: int = 0; slc_bw_gbs: float = 0.0; slc_latency_ns: float = 42.0; dram_latency_ns: float = 95.0
    p_cores: int = 0; e_cores: int = 0; cpu_clock_ghz: float = 4.0
    cpu_l1d_bytes: int = 131072; cpu_l1d_latency_ns: float = 1.0; cpu_l2_bytes: int = 16777216; cpu_l2_latency_ns: float = 5.0
    sme_units: int = 0; sme_svl_bytes: int = 64; sme_za_bytes: int = 4096
    sme_mopa_bf16_ops_per_cycle: float = 0.0; sme_mopa_i8_ops_per_cycle: float = 0.0
    ane_cores: int = 0; ane_clock_ghz: float = 1.5; ane_sram_bytes: int = 0; ane_macs_per_core_per_cycle: float = 0.0
    to_dict = _dc_to_dict
    alu_f32_tflops = property(lambda self: self.cus_per_die * self.cu.alu_f32_ops_per_cycle * self.clock_ghz * 1e-3)
    alu_int_tops = property(lambda self: self.cus_per_die * self.cu.alu_int_ops_per_cycle * self.clock_ghz * 1e-3)
    sme_bf16_tflops = property(lambda self: self.sme_units * self.sme_mopa_bf16_ops_per_cycle * self.cpu_clock_ghz * 1e-3)
    sme_i8_tops = property(lambda self: self.sme_units * self.sme_mopa_i8_ops_per_cycle * self.cpu_clock_ghz * 1e-3)
    ane_fp16_tflops = property(lambda self: self.ane_cores * self.ane_macs_per_core_per_cycle * self.ane_clock_ghz * 1e-3)
    ane_i8_tops = property(lambda self: 2.0 * self.ane_fp16_tflops)
    def mma_tflops(self, operand: HwOperand) -> float: return 0.0 if (s := self.cu.mma_for(operand)) is None else self.cus_per_die * s.ops_per_cycle * self.clock_ghz * 1e-3
    def supports_operand(self, operand: HwOperand) -> bool: return self.cu.mma_for(operand) is not None
    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DieArch: return _dc_from_dict(cls, data)

@dataclass(frozen=True)
class EngineSpec:
    engine_id: EngineKind; peak_fp16_tflops: float; peak_i8_tops: float; dram_bw_eff: float; launch_alpha_us: float; direct_doorbell_targets: tuple[EngineKind, ...] = ()
    to_dict = _dc_to_dict
    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EngineSpec: return _dc_from_dict(cls, data)

@dataclass(frozen=True)
class EngineHandoffSpec:
    src_engine: EngineKind; dst_engine: EngineKind; alpha_us: float; bw_gbs: float = math.inf; sync_domain: str = "compute_barrier"
    to_dict = _dc_to_dict
    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EngineHandoffSpec: return _dc_from_dict(cls, data)

def isa_engine_id(isa: Any) -> EngineKind:
    from .tile_monoid_ir import LoweringISA
    return {
        LoweringISA.APPLE_ANE: EngineKind.ANE,
        LoweringISA.APPLE_SME2: EngineKind.SME2,
        LoweringISA.PYTHON_REF: EngineKind.PYTHON,
    }.get(isa, EngineKind.GPU)

@dataclass(frozen=True)
class TGPlacementLaw:
    mapping_kind: MappingKind = MappingKind.UNIFORM
    block_tgs: int = 1
    cycle: tuple[int, ...] = (0,)
    phase_blocks: int = 0
    controllable_via_api: bool = False
    evidence: str = "declared"
    to_dict = _dc_to_dict

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TGPlacementLaw: return _dc_from_dict(cls, data)

    def domain_of_tg(self, tg_id: int, grid_tgs: int, coherence_domains: int) -> int:
        doms = max(1, int(coherence_domains))
        if doms <= 1 or self.mapping_kind == MappingKind.UNIFORM:
            return 0
        t = max(0, int(tg_id))
        if self.mapping_kind == MappingKind.BLOCK_CYCLE:
            b = max(1, int(self.block_tgs))
            cyc = self.cycle if self.cycle else tuple(range(doms))
            return int(cyc[((t // b) + int(self.phase_blocks)) % len(cyc)]) % doms
        if self.mapping_kind == MappingKind.HARDWARE_PROBE:
            b = max(1, int(self.block_tgs))
            if int(grid_tgs) <= b:
                cyc = self.cycle if self.cycle else tuple(range(doms))
                return int(cyc[int(self.phase_blocks) % len(cyc)]) % doms
            return -1
        if self.mapping_kind == MappingKind.CONTIGUOUS:
            chunk = max(1, (max(1, int(grid_tgs)) + doms - 1) // doms)
            return min(doms - 1, t // chunk)
        if self.mapping_kind == MappingKind.EXPLICIT_AFFINITY:
            cyc = self.cycle if self.cycle else tuple(range(doms))
            return int(cyc[t % len(cyc)]) % doms
        return -1

    def domain_tg_counts(self, grid_tgs: int, coherence_domains: int) -> tuple[int, ...]:
        doms = max(1, int(coherence_domains))
        g = max(0, int(grid_tgs))
        if doms <= 1 or self.mapping_kind == MappingKind.UNIFORM:
            return (g,) + (0,) * (doms - 1)
        counts = [0] * doms
        if g <= 0:
            return tuple(counts)
        if self.mapping_kind == MappingKind.BLOCK_CYCLE:
            b = max(1, int(self.block_tgs))
            cyc = self.cycle if self.cycle else tuple(range(doms))
            clen = len(cyc)
            ph = int(self.phase_blocks) % clen
            full_blocks, rem = divmod(g, b)
            full_cycles, rem_blocks = divmod(full_blocks, clen)
            if full_cycles > 0:
                for d_id in cyc:
                    counts[int(d_id) % doms] += full_cycles * b
            for j in range(rem_blocks):
                counts[int(cyc[(ph + j) % clen]) % doms] += b
            if rem > 0:
                counts[int(cyc[(ph + rem_blocks) % clen]) % doms] += rem
            return tuple(counts)
        if self.mapping_kind == MappingKind.CONTIGUOUS:
            chunk = max(1, (g + doms - 1) // doms)
            left = g
            for d_id in range(doms):
                take = min(chunk, left)
                counts[d_id] = take
                left -= take
            return tuple(counts)
        if self.mapping_kind == MappingKind.EXPLICIT_AFFINITY:
            cyc = self.cycle if self.cycle else tuple(range(doms))
            clen = len(cyc)
            q, r = divmod(g, clen)
            if q > 0:
                for d_id in cyc:
                    counts[int(d_id) % doms] += q
            for j in range(r):
                counts[int(cyc[j]) % doms] += 1
            return tuple(counts)
        if self.mapping_kind == MappingKind.HARDWARE_PROBE:
            b = max(1, int(self.block_tgs))
            cyc = self.cycle if self.cycle else tuple(range(doms))
            clen = len(cyc)
            ph = int(self.phase_blocks) % clen
            full_blocks, rem = divmod(g, b)
            cycles, rem_blocks = divmod(full_blocks, clen)
            if cycles > 0:
                for d_id in cyc:
                    counts[int(d_id) % doms] += cycles * b
            for j in range(rem_blocks):
                counts[int(cyc[(ph + j) % clen]) % doms] += b
            if rem > 0:
                counts[int(cyc[(ph + rem_blocks) % clen]) % doms] += rem
            return tuple(counts)
        for d_id in range(doms):
            counts[d_id] = (g + doms - 1 - d_id) // doms
        return tuple(counts)

    def max_single_domain_tgs(self, coherence_domains: int) -> int:
        doms = max(1, int(coherence_domains))
        if doms <= 1 or self.mapping_kind in (MappingKind.UNIFORM, MappingKind.EXPLICIT_AFFINITY):
            return 0
        if self.mapping_kind == MappingKind.HARDWARE_PROBE:
            return max(1, int(self.block_tgs))
        if self.mapping_kind == MappingKind.BLOCK_CYCLE:
            b = max(1, int(self.block_tgs))
            cyc = self.cycle if self.cycle else tuple(range(doms))
            clen = len(cyc)
            ph = int(self.phase_blocks) % clen
            first_d = int(cyc[ph]) % doms
            run = 0
            for j in range(clen):
                if (int(cyc[(ph + j) % clen]) % doms) == first_d:
                    run += 1
                else:
                    break
            return 0 if run >= clen else (run * b)
        if self.mapping_kind == MappingKind.CONTIGUOUS:
            return 0 if self.controllable_via_api else 1
        return 1

@dataclass(frozen=True)
class ExecutionContract:
    bindable_domains: str = "all_device"
    single_dispatch_spans_domains: bool = True
    concurrent_overlap_permitted: bool = True
    cross_dispatch_coresidency_guaranteed: bool = False
    domain_binding_recipe: DomainBindingRecipe = DomainBindingRecipe.NONE
    domain_cluster_group_ids: tuple[int, ...] = ()
    cluster_groups_per_domain: int = 1
    to_dict = _dc_to_dict

    @property
    def supports_domain_binding(self) -> bool:
        return self.bindable_domains == "single_domain" and self.domain_binding_recipe != DomainBindingRecipe.NONE and bool(self.domain_cluster_group_ids)

    @property
    def supports_independent_domain_megakernels(self) -> bool:
        return self.supports_domain_binding and bool(self.cross_dispatch_coresidency_guaranteed)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ExecutionContract: return _dc_from_dict(cls, data)

@dataclass(frozen=True)
class AccessPathSpec:
    id: str
    bypasses_domain_l2: bool
    cross_domain_coherent: bool
    read_bw_gbs: float
    write_bw_gbs: float
    latency_ns: float
    backend_recipe: str = ""
    coherent_access_volatile: bool = True
    to_dict = _dc_to_dict
    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AccessPathSpec: return _dc_from_dict(cls, data)

@dataclass(frozen=True)
class SyncPrimitiveSpec:
    id: str
    scope: str
    invalidates_remote_clean_l2: bool
    restores_ordinary_l2_caching: bool
    latency_us: float
    host_alpha_us: float = 0.0
    backend_recipe: str = ""
    to_dict = _dc_to_dict
    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SyncPrimitiveSpec: return _dc_from_dict(cls, data)

@dataclass(frozen=True)
class DieFabricCaps:
    coherence_domains: int = 1
    coherence_line_bytes: int = 128
    pub_atomic_order: int = 0
    pub_atomic_scope: int = 2
    pub_fence_all_warps: bool = False
    cross_die_fence_us: float = 0.0
    die_dma_affinity: tuple[int, ...] = (0,)
    supports_tile_die_swizzle: bool = False
    max_dbo_microbatches: int = 1
    tg_placement: TGPlacementLaw = TGPlacementLaw()
    execution_contract: ExecutionContract = ExecutionContract()
    access_paths: tuple[AccessPathSpec, ...] = ()
    sync_primitives: tuple[SyncPrimitiveSpec, ...] = ()
    to_dict = _dc_to_dict

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DieFabricCaps: return _dc_from_dict(cls, data)

    def domain_tg_counts(self, grid_tgs: int) -> tuple[int, ...]:
        return self.tg_placement.domain_tg_counts(grid_tgs, self.coherence_domains)

    def active_domain_count(self, grid_tgs: int) -> int:
        if int(self.coherence_domains) <= 1:
            return 1 if int(grid_tgs) > 0 else 0
        return sum(1 for c in self.domain_tg_counts(grid_tgs) if c > 0)

    def max_single_domain_tgs(self) -> int:
        return self.tg_placement.max_single_domain_tgs(self.coherence_domains)

    def max_pinned_single_domain_tgs(self, cus_per_domain: int, max_occ_per_cu: int) -> int:
        if self.execution_contract.supports_domain_binding:
            return max(1, int(cus_per_domain) * max(1, int(max_occ_per_cu)))
        return self.max_single_domain_tgs()

    def domain_binding_ids_for(self, active_domains: int) -> tuple[int, ...]:
        n = int(active_domains)
        if n <= 0 or n > max(1, int(self.coherence_domains)) or not self.execution_contract.supports_domain_binding:
            return ()
        explicit = self.execution_contract.domain_cluster_group_ids
        return tuple(int(x) for x in explicit[:n]) if len(explicit) >= n else ()

    def coherent_access_path(self) -> AccessPathSpec | None:
        return next((a for a in self.access_paths if a.cross_domain_coherent), None)

    def system_coherent_access_path(self) -> AccessPathSpec | None:
        return next((a for a in self.access_paths if a.cross_domain_coherent and a.bypasses_domain_l2), self.coherent_access_path())

    def coherent_access_volatile(self) -> bool:
        ap = self.system_coherent_access_path()
        return bool(ap.coherent_access_volatile) if ap is not None else True

    def ordinary_access_path(self) -> AccessPathSpec | None:
        return next((a for a in self.access_paths if not a.bypasses_domain_l2), None)

    def sync_primitive(self, scope: str) -> SyncPrimitiveSpec | None:
        return next((s for s in self.sync_primitives if s.scope == scope), None)

    def invalidating_sync_primitive(self) -> SyncPrimitiveSpec | None:
        cands = [s for s in self.sync_primitives if s.invalidates_remote_clean_l2 and s.scope in ("device_encoder", "command_buffer")]
        return min(cands, key=lambda s: float(s.latency_us) + float(s.host_alpha_us)) if cands else None

    def intra_dispatch_invalidates_remote_l2(self) -> bool:
        if int(self.coherence_domains) <= 1:
            return True
        dev_sync = self.sync_primitive("device")
        return bool(dev_sync is not None and dev_sync.invalidates_remote_clean_l2)

@dataclass(frozen=True)
class InterDieSyncContract:
    pub_atomic_order: int = 0
    pub_atomic_scope: int = 2
    pub_fence_all_warps: bool = False
    dbo_microbatches: int = 1
    die_strip_partition: int = 1
    t_inter_die_us: float = 0.0

@dataclass(frozen=True)
class NodeArch:
    sku_id: str; backend: str; dies: tuple[DieArch, ...]
    inter_die_links: tuple[DirectedLink, ...] = (); inter_die_coherence_penalty_us: float = 0.0; inter_die_bw_efficiency: float = 0.85
    launch_alpha_us: float = 2.0; mem_bw_efficiency: float = 0.86
    max_grid_dims: tuple[int, int, int] = (0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF); fwht_quantum: int = 64
    direct_doorbell_edges: tuple[tuple[EngineKind, EngineKind], ...] = ((EngineKind.GPU, EngineKind.GPU), (EngineKind.GPU, EngineKind.DMA_NHI), (EngineKind.DMA_NHI, EngineKind.GPU))
    os_dispatch_trap_us: float = 140.0; engines: tuple[EngineSpec, ...] = (); handoff_matrix: tuple[EngineHandoffSpec, ...] = ()
    die_fabric: DieFabricCaps = DieFabricCaps()
    supported_isas: tuple[str, ...] = ("python_ref",)
    to_dict = _dc_to_dict
    def __post_init__(self) -> None:
        if not self.dies: raise ValueError(f"NodeArch {self.sku_id!r} must contain at least one die")
        if "python_ref" not in self.supported_isas:
            object.__setattr__(self, "supported_isas", (*self.supported_isas, "python_ref"))
    def supports_isa(self, isa: Any) -> bool:
        return str(getattr(isa, "value", isa) or "").strip().lower() in self.supported_isas
    num_dies = property(lambda self: len(self.dies))
    primary_die = property(lambda self: self.dies[0])
    primary_cu = property(lambda self: self.dies[0].cu)
    total_cus = property(lambda self: sum(d.cus_per_die for d in self.dies))
    total_dram_bytes = property(lambda self: sum(d.dram_bytes for d in self.dies))
    total_dram_bw_gbs = property(lambda self: sum(d.dram_bw_gbs for d in self.dies))
    total_l2_bytes = property(lambda self: sum(d.l2_bytes for d in self.dies))
    alu_f32_tflops = property(lambda self: sum(d.alu_f32_tflops for d in self.dies))
    alu_int_tops = property(lambda self: sum(d.alu_int_tops for d in self.dies))
    inter_die_bw_gbs = property(lambda self: math.inf if not self.inter_die_links else min(lk.rate_gbs for lk in self.inter_die_links) * self.inter_die_bw_efficiency)
    memory_model = property(lambda self: self.primary_die.memory_model)
    supported_mma_operands = property(lambda self: tuple(m.operand for m in self.primary_cu.mma_units))
    def mma_tflops(self, operand: HwOperand) -> float: return sum(d.mma_tflops(operand) for d in self.dies)
    def peak_engine_mma_tflops(self, engine_id: str) -> tuple[float, HwOperand, str]:
        eid = EngineKind(engine_id)
        peaks = [(self.mma_tflops(op), op) for op in HwOperand] if eid == EngineKind.GPU else []
        if (engine := self.engine_spec(eid)) is not None and (eid != EngineKind.GPU or engine in self.engines):
            peaks.extend(((engine.peak_i8_tops, HwOperand.I8), (engine.peak_fp16_tflops, HwOperand.F16)))
        peak, operand = max(peaks, key=lambda pair: pair[0])
        return peak, operand, eid.value

    def peak_native_mma_tflops(self) -> tuple[float, HwOperand, str]:
        engines = (eid for eid in EngineKind if self.engine_spec(eid) is not None)
        return max(map(self.peak_engine_mma_tflops, engines), key=lambda peak: peak[0])

    def supports_mma(self, operand: HwOperand) -> bool: return self.mma_tflops(operand) > 0.0
    def best_mma_operand(self, candidates: Sequence[HwOperand]) -> HwOperand | None:
        return max(sup, key=self.mma_tflops) if (sup := [op for op in candidates if self.supports_mma(op)]) else None
    def engine_spec(self, engine_id: EngineKind) -> EngineSpec | None:
        eid = engine_id
        if (explicit := next((e for e in self.engines if e.engine_id == eid), None)) is not None: return explicit
        if eid == EngineKind.GPU:
            f16 = self.mma_tflops(HwOperand.BF16) or self.mma_tflops(HwOperand.F16) or self.alu_f32_tflops
            return EngineSpec(EngineKind.GPU, f16, self.mma_tflops(HwOperand.I8) or f16, self.mem_bw_efficiency, self.launch_alpha_us, tuple(d for s, d in self.direct_doorbell_edges if s == EngineKind.GPU))
        if eid == EngineKind.ANE and (f16 := sum(d.ane_fp16_tflops for d in self.dies)) > 0.0:
            return EngineSpec(EngineKind.ANE, f16, sum(d.ane_i8_tops for d in self.dies), 0.55, self.os_dispatch_trap_us * 0.75, (EngineKind.ANE,))
        if eid == EngineKind.SME2 and (f16 := sum(d.sme_bf16_tflops for d in self.dies)) > 0.0:
            return EngineSpec(EngineKind.SME2, f16, sum(d.sme_i8_tops for d in self.dies), 0.45, self.primary_die.cpu_l2_latency_ns * 1e-3 + 4.0, (EngineKind.SME2,))
        return None
    def engine_supports_doorbell(self, src_engine: EngineKind, dst_engine: EngineKind) -> bool:
        s, d = src_engine, dst_engine
        return (s == d) or ((s, d) in self.direct_doorbell_edges)
    def engine_handoff_us(self, src_engine: EngineKind, dst_engine: EngineKind, nbytes: int = 0) -> float:
        s, d = src_engine, dst_engine
        if s == d: return float(self.primary_cu.barrier_latency_cycles) / (max(0.5, float(self.primary_die.clock_ghz)) * 1e3)
        if (s, d) in self.direct_doorbell_edges: return float(self.primary_die.dram_latency_ns) * 1e-3
        return float(self.os_dispatch_trap_us) + float(self.primary_die.dram_latency_ns) * 2e-3 + ((float(nbytes) / (max(1.0, self.total_dram_bw_gbs) * 1e3)) if nbytes > 0 else 0.0)
    def to_json(self) -> str: return json.dumps(self.to_dict(), indent=2, sort_keys=True)
    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> NodeArch: return _dc_from_dict(cls, data)
    @classmethod
    def from_json(cls, text: str) -> NodeArch: return cls.from_dict(json.loads(text))

DEFAULT_NODE_CAPABILITIES_PATH = Path(__file__).resolve().parents[2] / "etc" / "node-capabilities.json"

@dataclass(frozen=True)
class TransportProfile:
    name: str; kind: TransportKind; rate_gbs: float; latency_us: float; doorbell_alpha_us: float = 0.015; lane_wr_depth: int = 254; max_qp: int = 9; max_wr_bytes: int = 33554432
    zero_copy: bool = True; gpu_ring: bool = True; cpu_dram_amplification: float = 1.0; bandwidth_bps: int = 0; hop_alpha_us: float = 0.0; db_gather_alpha_us: float = 8.0; fdx_rate_gbs: float = 0.0
    def __post_init__(self) -> None:
        object.__setattr__(self, "kind", TransportKind(self.kind))

    eff_hop_alpha_us = property(lambda self: float(self.hop_alpha_us) if self.hop_alpha_us > 0.0 else float(self.latency_us))
    effective_bw_gbs = property(lambda self: float(self.rate_gbs))
    post_alpha_us = property(lambda self: float(self.doorbell_alpha_us))
    @classmethod
    def from_dict(cls, name: str, data: Mapping[str, Any]) -> TransportProfile: return _dc_from_dict(cls, data, extra={"name": str(name)})

NODE_REGISTRY: dict[str, NodeArch] = {}
_MODEL_TO_NODE_ARCH: dict[str, NodeArch] = {}
FLEET_TRANSPORT_PROFILES: dict[str, TransportProfile] = {}
_DIRECT_PROFILE_ALIASES: dict[str, str] = {}

def load_node_capabilities(path: Path | None = None) -> dict[str, NodeArch]:
    with open(path or DEFAULT_NODE_CAPABILITIES_PATH, "r", encoding="utf-8") as f:
        raw = json.load(f)
    loaded: dict[str, NodeArch] = {}
    for item in raw.get("nodes", ()):
        arch = NodeArch.from_dict(item); register_node_arch(arch); loaded[arch.sku_id] = arch
    for alias, target in raw.get("sku_aliases", {}).items():
        NODE_REGISTRY[str(alias).strip().lower().replace("-", "_")] = NODE_REGISTRY[str(target).strip().lower().replace("-", "_")]
    for model_key, target in raw.get("model_aliases", {}).items():
        _MODEL_TO_NODE_ARCH[str(model_key).strip().lower()] = NODE_REGISTRY[str(target).strip().lower().replace("-", "_")]
    for name, prof in raw.get("transport_profiles", {}).items():
        FLEET_TRANSPORT_PROFILES[str(name)] = TransportProfile.from_dict(str(name), prof)
    for alias, target in raw.get("transport_aliases", {}).items():
        _DIRECT_PROFILE_ALIASES[str(alias).strip().lower().replace("-", "_")] = str(target)
    return loaded

def get_node_arch(sku_id: str | NodeArch) -> NodeArch:
    if isinstance(sku_id, NodeArch): return sku_id
    if (key := sku_id.strip().lower().replace("-", "_")) not in NODE_REGISTRY:
        raise KeyError(f"Unknown hardware SKU {sku_id!r}; registered={sorted(NODE_REGISTRY)}")
    return NODE_REGISTRY[key]

def register_node_arch(arch: NodeArch) -> None:
    NODE_REGISTRY[arch.sku_id.strip().lower().replace("-", "_")] = arch

def resolve_node_arch_from_model(model: str) -> NodeArch:
    key = model.strip().lower() if isinstance(model, str) else ""
    norm = key.replace("-", "_")
    for cand in (key, norm):
        if cand in _MODEL_TO_NODE_ARCH: return _MODEL_TO_NODE_ARCH[cand]
    for pat, arch in _MODEL_TO_NODE_ARCH.items():
        if len(pat) >= 4 and (pat in key or pat in norm): return arch
    raise KeyError(f"Unknown hardware model {model!r}; known={sorted(_MODEL_TO_NODE_ARCH)}")

def load_node_registry_json(payload: str) -> dict[str, NodeArch]:
    raw = json.loads(payload)
    loaded: dict[str, NodeArch] = {}
    for item in (raw if isinstance(raw, list) else raw.get("nodes", [raw])):
        arch = NodeArch.from_dict(item); register_node_arch(arch); loaded[arch.sku_id] = arch
    return loaded

load_node_capabilities()
M4_PRO_NODE, M5_MAX_NODE, M5_ULTRA_NODE = NODE_REGISTRY["m4_pro"], NODE_REGISTRY["m5_max"], NODE_REGISTRY["m5_ultra"]
M6_NODE, RTX_5090_NODE, B300_NODE = NODE_REGISTRY["apple_m6"], NODE_REGISTRY["sm120_rtx5090"], NODE_REGISTRY["sm103_b300"]

# Apple Silicon AIR64 Target Capability & Toolchain (folded from air_target)
DEFAULT_CAPABILITIES_PATH = Path(__file__).resolve().parents[2] / "etc" / "air-capabilities.json"

@dataclass(frozen=True)
class AirToolchain:
    developer_dir: str; tool_dir: str; air_as: str; air_opt: str; metallib: str; air_validate: str | None
    @property
    def toolchain_hash(self) -> str:
        h = hashlib.sha256()
        for p in (self.air_as, self.air_opt, self.metallib, self.air_validate or ""):
            h.update(p.encode("utf-8"))
            try: st = os.stat(p); h.update(f":{st.st_size}:{st.st_mtime_ns}".encode("ascii"))
            except OSError: pass
            h.update(b"\x00")
        return h.hexdigest()[:16]

@dataclass(frozen=True)
class AirCapability:
    key: str; os_product_version: str; os_build_version: str; apple_silicon_capability: str
    gpu_arch: str; gpu_cores: int; abi_version: int
    air_version: tuple[int, int, int]; metal_language_version: tuple[int, int, int]; sdk_version: tuple[int, int]
    target_triple: str; datalayout: str; dtype_codes: dict[str, int]; tensor_dtype_codes: dict[str, int]
    features: dict[str, bool]; sme_units: int = 2; ane_cores: int = 16
    nax_matrix_extents: tuple[int, ...] = (); nax_simdgroups: tuple[int, ...] = ()
    def has_feature(self, name: str) -> bool: return bool(self.features.get(name, False))

def _cmd_out(cmd: list[str], *, timeout: float = 2.0, env: dict[str, str] | None = None) -> str:
    try: return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, timeout=timeout, env=env).strip()
    except (OSError, subprocess.SubprocessError): return ""

def query_host_wired_headroom_bytes(resident_weight_bytes: int, *, mesh0_arena_bytes: int = 2 * 1024**3, safety_margin_bytes: int = 0) -> int | None:
    if sys.platform != "darwin": return None
    for key, extra in (("iogpu.wired_lwm_mb", int(safety_margin_bytes)), ("iogpu.wired_limit_mb", int(safety_margin_bytes) + 2 * 1024**3)):
        if (raw := _cmd_out(["sysctl", "-n", key], timeout=1.0)).isdigit() and int(raw) > 0:
            return max(0, int(raw) * 1024 * 1024 - int(resident_weight_bytes) - int(mesh0_arena_bytes) - extra)
    return None

def load_capabilities_db(path: Path | None = None) -> dict[str, Any]:
    with open(path or DEFAULT_CAPABILITIES_PATH, "r", encoding="utf-8") as f: return json.load(f)

@lru_cache(maxsize=32)
def _air_semantics(raw: bytes, sku: str, cores: int) -> bytes:
    db = json.loads(raw)
    # The resolver uses the first matching record within a silicon family.
    records = tuple(db.get("capabilities", {}))
    semantic = json.dumps((sku, cores, records, db), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(semantic.encode()).digest()


def air_capability_fingerprint(node: NodeArch | None) -> bytes:
    if not str(getattr(node, "backend", "")).lower().startswith(("as", "metal", "apple")):
        return b""
    return _air_semantics(Path(DEFAULT_CAPABILITIES_PATH).read_bytes(), node.sku_id, node.total_cus)


def air_cache(maxsize, node_index):
    """Key node-dependent caches by DB semantics as well as immutable call arguments."""
    def decorate(fn):
        @lru_cache(maxsize=maxsize)
        def cached(fingerprint, *args, **kwargs):
            return fn(*args, **kwargs)

        @wraps(fn)
        def call(*args, **kwargs):
            node = args[node_index] if len(args) > node_index else kwargs.get("node")
            return cached(air_capability_fingerprint(node), *args, **kwargs)
        call.cache_clear = cached.cache_clear
        call.cache_info = cached.cache_info
        return call
    return decorate


def _build_air_capability(key: str, rec: dict[str, Any], *, gpu_cores: int | None = None, sme_units: int | None = None, ane_cores: int | None = None, nax_geometry: Mapping[str, Sequence[int]] | None = None) -> AirCapability:
    geometry = nax_geometry or {}
    abi, av, mv, sv = rec["tensorops_abi"], rec["air_version"], rec["metal_language_version"], rec["sdk_version"]
    return AirCapability(
        key, str(rec["os_product_version"]), str(rec["os_build_version"]), str(rec["apple_silicon_capability"]), str(rec["gpu_arch"]),
        int(gpu_cores) if gpu_cores is not None else int(rec.get("gpu_cores", 80)), int(abi.get("version", 2)),
        (int(av[0]), int(av[1]), int(av[2])), (int(mv[0]), int(mv[1]), int(mv[2])), (int(sv[0]), int(sv[1])),
        str(rec["target_triple"]), str(rec["datalayout"]), {str(k): int(v) for k, v in abi["dtype_codes"].items()},
        {str(k): int(v) for k, v in abi["tensor_dtype_codes"].items()}, {str(k): bool(v) for k, v in abi["features"].items()},
        int(sme_units) if sme_units is not None else int(rec.get("sme_units", 2)), int(ane_cores) if ane_cores is not None else int(rec.get("ane_cores", 16)),
        tuple(geometry.get("matrix_extents", ())), tuple(geometry.get("simdgroups", ())),
    )

def air_capability_for_node(node: NodeArch, *, config_path: Path | None = None) -> AirCapability:
    if not str(node.backend).strip().lower().startswith(("as", "metal", "apple")):
        raise ValueError(f"air_capability_for_node requires an Apple Silicon NodeArch, got backend={node.backend!r} sku_id={node.sku_id!r}")
    db = load_capabilities_db(config_path)
    aliases, caps = db.get("silicon_aliases", {}), db.get("capabilities", {})
    norm_sku = str(aliases.get(node.sku_id, str(node.sku_id).strip().lower().replace("-", "_"))).strip().lower().replace("-", "_")
    cands, sil_gen = (norm_sku, f"apple_{norm_sku}", norm_sku.removeprefix("apple_")), norm_sku.removeprefix("apple_").split("_")[0]
    match = next(((ck, r) for ck, r in caps.items() if (cs := str(r.get("apple_silicon_capability", "")).strip().lower()) in cands or cs.removeprefix("apple_") in cands), None) or next(((ck, r) for ck, r in caps.items() if sil_gen and str(r.get("apple_silicon_capability", "")).strip().lower().removeprefix("apple_").split("_")[0] == sil_gen), None)
    if match is None: raise ValueError(f"No AirCapability entry for Apple Silicon NodeArch sku_id={node.sku_id!r}")
    mk, mr, nc = match[0], match[1], max(1, int(node.total_cus))
    return _build_air_capability(mk if nc == int(mr.get("gpu_cores", 0)) else f"{mk}@{norm_sku}:{nc}cu", mr, gpu_cores=nc, nax_geometry=db["nax_geometry"])

@lru_cache(maxsize=4)
def find_air_toolchain(developer_dir: str | None = None) -> AirToolchain | None:
    env_dd = os.environ.get("MESH_AIR_DEVELOPER_DIR") or os.environ.get("DEVELOPER_DIR")
    for dd in dict.fromkeys(d for d in (developer_dir, env_dd, *sorted(glob.glob("/Applications/Xcode*.app/Contents/Developer"), reverse=True), "") if d is not None):
        env = os.environ.copy()
        if dd: env["DEVELOPER_DIR"] = dd
        else: env.pop("DEVELOPER_DIR", None)
        if not (mp := _cmd_out(["xcrun", "--find", "metal"], timeout=5.0, env=env)): continue
        tdir = os.path.dirname(mp)
        tools = tuple(os.path.join(tdir, t) for t in ("air-as", "air-opt", "metallib", "air-validate"))
        if all(os.path.isfile(t) for t in tools[:3]):
            return AirToolchain(dd, tdir, tools[0], tools[1], tools[2], tools[3] if os.path.isfile(tools[3]) else None)
    return None

def air_toolchain_hash(tc: AirToolchain | None = None) -> str:
    return resolved.toolchain_hash if (resolved := tc or find_air_toolchain()) is not None else "no-air-toolchain"

# Hardware-Independent CodecStructure & Heterogeneous ClusterGraph
@dataclass(frozen=True)
class CodecStructure:
    bpe_payload: float; block_elems: int = 64; k_align: int = 64; basis_ops_per_elem: float = 0.0
    unpack_ops_by_operand: tuple[tuple[HwOperand, float], ...] = ((HwOperand.BF16, 0.0),)
    pack_ops_per_elem: float = 0.0; header_bytes_fixed: float = 0.0; sram_lut_bytes: int = 0
    requires_aot: bool = False; supports_had_passthrough: bool = False; in_switch_op: int | None = None
    load_efficiency: float = 1.0; store_efficiency: float = 1.0
    macs_per_hw_op: float = 1.0; acc_guard_k: int = 0; active_fraction: float = 1.0
    def unpack_ops(self, operand: HwOperand) -> float | None: return next((c for o, c in self.unpack_ops_by_operand if o == operand), None)
    def supported_operands(self) -> tuple[HwOperand, ...]: return tuple(o for o, _ in self.unpack_ops_by_operand)
    def min_unpack_ops(self) -> float: return min((c for _, c in self.unpack_ops_by_operand), default=0.0)

@dataclass(frozen=True)
class ClusterGraph:
    nodes: tuple[tuple[Any, NodeArch], ...]; topology: TopologyGraph
    def __post_init__(self) -> None:
        ids = tuple(nid for nid, _ in self.nodes)
        if len(ids) != len(set(ids)): raise ValueError("Duplicate node IDs in ClusterGraph")
        if (missing := [nid for nid in ids if nid not in self.topology.nodes]): raise ValueError(f"Nodes {missing} absent from TopologyGraph")
    node_ids = property(lambda self: tuple(nid for nid, _ in self.nodes))
    node_map = property(lambda self: dict(self.nodes))
    world_size = property(lambda self: len(self.nodes))
    is_homogeneous = property(lambda self: len({arch.sku_id for _, arch in self.nodes}) <= 1)
    def node_arch(self, node_id: Any) -> NodeArch: return self.node_map[node_id]
    def with_updated_links(self, links: Sequence[DirectedLink]) -> ClusterGraph: return ClusterGraph(self.nodes, TopologyGraph(self.node_ids, list(links)))
    def is_connected(self, subgroup: Sequence[Any] | None = None) -> bool:
        ids = tuple(self.node_ids if subgroup is None else subgroup)
        dist = self.topology.hop_distances() if len(ids) > 1 else {}
        return len(ids) <= 1 or all((u, v) in dist for u in ids for v in ids if u != v)
    def induced_subgraph(self, subgroup: Sequence[Any]) -> ClusterGraph:
        sub, sset, nmap = tuple(subgroup), set(subgroup), self.node_map
        return ClusterGraph(tuple((nid, nmap[nid]) for nid in sub), TopologyGraph(sub, [lk for lk in self.topology.links if lk.src in sset and lk.dst in sset]))
    def cut_capacity_gbs(self, left: Sequence[Any], right: Sequence[Any]) -> float: return self.topology.max_flow(left, right)
    def subgroup_diameter_us(self, subgroup: Sequence[Any] | None = None) -> float:
        ids = tuple(self.node_ids if subgroup is None else subgroup)
        if len(ids) <= 1: return 0.0
        delay: dict[tuple[Any, Any], float] = {(u, u): 0.0 for u in self.topology.nodes}
        for lk in self.topology.links: delay[(lk.src, lk.dst)] = min(delay.get((lk.src, lk.dst), math.inf), lk.latency_us)
        for k in self.topology.nodes:
            for u in self.topology.nodes:
                if math.isfinite(d_uk := delay.get((u, k), math.inf)):
                    for v in self.topology.nodes: delay[(u, v)] = min(delay.get((u, v), math.inf), d_uk + delay.get((k, v), math.inf))
        return max(delay.get((u, v), math.inf) for u in ids for v in ids if u != v)
    def discover_tight_subgroups(self, *, min_ratio_over_cut: float = 1.5) -> tuple[tuple[Any, ...], ...]:
        ids = self.node_ids
        if len(ids) <= 2: return (ids,)
        direct = {(u, v): min(self.topology.adj[u][v].rate_gbs, self.topology.adj[v][u].rate_gbs) for u in ids for v in ids if u != v and v in self.topology.adj.get(u, {}) and u in self.topology.adj.get(v, {})}
        if not direct: return tuple((u,) for u in ids)
        vals = sorted(set(direct.values()))
        if not (gaps := [(hi / max(lo, 1e-9), 0.5 * (lo + hi)) for lo, hi in zip(vals, vals[1:]) if hi / max(lo, 1e-9) >= min_ratio_over_cut]): return (ids,)
        thresh, seen, groups = max(gaps)[1], set(), []
        for u in ids:
            if u not in seen:
                comp, stack = [], [u]; seen.add(u)
                while stack:
                    cur = stack.pop(); comp.append(cur)
                    for nxt in ids:
                        if nxt not in seen and direct.get((cur, nxt), 0.0) >= thresh: seen.add(nxt); stack.append(nxt)
                groups.append(tuple(sorted(comp, key=ids.index)))
        return tuple(groups)
    @classmethod
    def from_runtime_links(cls, node_skus: Mapping[Any, str | NodeArch], links: Sequence[DirectedLink]) -> ClusterGraph:
        nodes = tuple((nid, get_node_arch(sku)) for nid, sku in node_skus.items())
        return cls(nodes, TopologyGraph(tuple(nid for nid, _ in nodes), list(links)))

# Closed-Form Roofline, Occupancy, Cut-Comm & Share Estimators
@dataclass(frozen=True)
class LocalKernelCost:
    time_us: float; eff_tflops: float; eff_bw_gbs: float; phys_bw_gbs: float
    chosen_operand: HwOperand | None; use_mma: bool; bottleneck: str; active_dies: int
    t_mem_us: float; t_unpack_us: float; t_mma_us: float; t_basis_us: float; t_inter_die_us: float

@dataclass(frozen=True)
class TilingFeasibility:
    sram_per_cta_bytes: int; max_regs_per_thread: int; max_k_in_sram: int; max_unroll: int
    resident_ctas_per_cu: int; recommended_warps_per_cta: int; recommended_sg_per_tg: int; target_grid_tgs_min: int

@dataclass(frozen=True)
class CutCommCost:
    time_us: float; wire_us: float; enc_us: float; dec_us: float; latency_us: float
    bottleneck_gbs: float; wire_bytes: float; enc_gbs_min: float; dec_gbs_min: float

def derive_codec_bw(node: NodeArch, codec: CodecStructure, *, basis_hoisted: bool = False) -> tuple[float, float]:
    if codec.bpe_payload >= 16.0 and codec.basis_ops_per_elem == 0.0 and codec.pack_ops_per_elem == 0.0: return (0.0, 0.0)
    bw, ratio, alu_gops, basis = node.total_dram_bw_gbs * node.mem_bw_efficiency, codec.bpe_payload / 16.0, node.alu_f32_tflops * 1e3, (0.0 if basis_hoisted else codec.basis_ops_per_elem)
    enc = min((bw / (1.0 + ratio)) * codec.store_efficiency, (alu_gops * 2.0) / max(1e-6, codec.pack_ops_per_elem + basis))
    dec = min((bw / max(ratio, 0.125)) * codec.load_efficiency, (alu_gops * 2.0) / max(1e-6, codec.min_unpack_ops() + basis))
    return (round(enc, 2), round(dec, 2))

def solve_inter_die_overlap(
    node: NodeArch,
    *,
    t_comp_us: float,
    cross_die_bytes: float,
    grid_tgs: int,
    sram_bytes: int = 0,
    reg_pressure: float = 0.0,
    spans_domains: bool = True,
) -> InterDieSyncContract:
    df = node.die_fabric
    doms = max(1, int(df.coherence_domains))
    if doms <= 1 or not spans_domains or grid_tgs <= 0:
        return InterDieSyncContract(0, 2, False, 1, 1, 0.0)
    bw = float(node.inter_die_bw_gbs)
    t_xfer = ((float(cross_die_bytes) / (bw * 1e9)) * 1e6) if (cross_die_bytes > 0.0 and math.isfinite(bw) and bw > 0.0) else 0.0
    fence_us = max(float(df.cross_die_fence_us), float(node.inter_die_coherence_penalty_us))
    die_part = min(doms, max(1, int(grid_tgs)))
    if df.supports_tile_die_swizzle and die_part >= doms and (grid_tgs % doms) == 0 and cross_die_bytes <= 0.0:
        return InterDieSyncContract(0, 2, False, 1, die_part, 0.0)
    max_p = max(1, int(df.max_dbo_microbatches))
    sram_lim = max(1, int(node.primary_cu.usable_sram_bytes))
    wave_sw = float(node.primary_cu.barrier_latency_cycles) / (max(0.5, float(node.primary_die.clock_ghz)) * 1e3)
    best_p, best_extra = 1, t_xfer + fence_us
    tc = max(0.0, float(t_comp_us))
    for p in range(2, max_p + 1):
        if grid_tgs < p * doms or (sram_bytes * p) > sram_lim or reg_pressure > 0.80:
            continue
        pipe_us = max(tc + float(p - 1) * wave_sw, (tc / float(p)) + (t_xfer / float(p)) + fence_us)
        extra = max(0.0, pipe_us - tc)
        if extra < best_extra - 1e-6:
            best_p, best_extra = p, extra
    return InterDieSyncContract(
        pub_atomic_order=int(df.pub_atomic_order),
        pub_atomic_scope=int(df.pub_atomic_scope),
        pub_fence_all_warps=bool(df.pub_fence_all_warps),
        dbo_microbatches=best_p,
        die_strip_partition=die_part,
        t_inter_die_us=round(best_extra, 4),
    )

def derive_active_die_bw(node: NodeArch, grid_tgs: int | None, *, shared_cross_die_bytes: float = 0.0) -> tuple[float, float, int]:
    n_dies, agg_bw = node.num_dies, node.total_dram_bw_gbs * node.mem_bw_efficiency
    if n_dies <= 1 or grid_tgs is None: return (agg_bw, 0.0, n_dies)
    counts = node.die_fabric.domain_tg_counts(int(grid_tgs))
    active = max(1, min(n_dies, sum(1 for c in counts if c > 0)))
    eff_bw = 0.0
    for d_idx in range(min(n_dies, len(counts))):
        if counts[d_idx] > 0:
            die_i = node.dies[d_idx]
            sat = min(1.0, float(counts[d_idx]) / float(max(1, die_i.cus_per_die)))
            eff_bw += float(die_i.dram_bw_gbs) * float(node.mem_bw_efficiency) * sat
    eff_bw = min(agg_bw, max(1e-3, eff_bw))
    inter = (node.inter_die_coherence_penalty_us + (shared_cross_die_bytes / (node.inter_die_bw_gbs * 1e9)) * 1e6) if (active > 1 and shared_cross_die_bytes > 0.0 and math.isfinite(node.inter_die_bw_gbs)) else 0.0
    return (eff_bw, inter, active)

def derive_local_linear_cost(
    node: NodeArch, codec: CodecStructure, m: int, n: int, k: int, *, act_bpe: float = 16.0,
    operand: HwOperand | None = None, force_simd_gemv: bool = False, basis_hoisted: bool = True, grid_tgs: int | None = None,
    write_output: bool = True,
) -> LocalKernelCost:
    if m <= 0 or n <= 0 or k <= 0:
        return LocalKernelCost(0.0, 0.0, 0.0, 0.0, operand, False, "mem", node.num_dies, 0.0, 0.0, 0.0, 0.0, 0.0)
    cands: list[tuple[HwOperand | None, bool, float, int]] = []
    if not force_simd_gemv:
        for op, uops in codec.unpack_ops_by_operand:
            if (operand is None or op == operand) and (spec := node.primary_cu.mma_for(op)) is not None:
                cands.append((op, True, uops, spec.tile_m))
    simd_u = codec.unpack_ops(HwOperand.BF16)
    if force_simd_gemv or operand is None or not cands:
        cands.append((None, False, codec.min_unpack_ops() if simd_u is None else simd_u, 1))
    w_b, a_b, o_b = float(n) * float(k) * (codec.bpe_payload / 8.0), float(m) * float(k) * (act_bpe / 8.0), (float(m) * float(n) * 2.0 if write_output else 0.0)
    phys_b, bf16_b, flops = w_b + a_b + o_b, float(n) * float(k) * 2.0 + float(m) * float(k) * 2.0 + o_b, 2.0 * float(m) * float(n) * float(k)
    est_tgs = grid_tgs if grid_tgs is not None else max(1, (n + 63) // 64) * max(1, (m + 15) // 16)
    eff_bw_raw, _t_inter_raw, active_dies = derive_active_die_bw(node, est_tgs, shared_cross_die_bytes=a_b if node.die_fabric.coherence_domains > 1 else 0.0)
    eff_bw_mem = eff_bw_raw * codec.load_efficiency
    t_basis = max((float(m) * float(k) * codec.basis_ops_per_elem / (node.alu_f32_tflops * 1e12)) * 1e6, (2.0 * a_b / (eff_bw_raw * 1e9)) * 1e6) if (not basis_hoisted and codec.basis_ops_per_elem > 0.0) else 0.0
    gemv_cap = max(1, min(8, node.primary_cu.max_regs_per_thread_for(4, 2) // 16))
    compute_scale = max(1e-6, float(codec.macs_per_hw_op)) / max(1e-6, float(codec.active_fraction))
    best: LocalKernelCost | None = None
    for cand_op, use_mma, uops, tile_m in cands:
        m_dec_tiles = float(max(1, (m + max(tile_m, 64) - 1) // max(tile_m, 64))) if use_mma else 1.0
        if use_mma and cand_op is not None:
            cta_m, cta_n = max(tile_m, 64), 64
            target_res = max(2.0, float(node.primary_cu.warp_schedulers))
            occ = min(1.0, float(max(1, (n + cta_n - 1) // cta_n) * max(1, (m + cta_m - 1) // cta_m)) / max(1.0, float(node.total_cus) * target_res))
            eff_occ = max(0.35, occ)
            t_unpack = (m_dec_tiles * float(n) * float(k) * (2.0 * uops) / (node.alu_f32_tflops * eff_occ * 1e12)) * 1e6 if uops > 0.0 else 0.0
            t_mma = (2.0 * float(((m + tile_m - 1) // tile_m) * tile_m) * float(n) * float(k) / (node.mma_tflops(cand_op) * compute_scale * eff_occ * 1e12)) * 1e6
            t_mem = (phys_b / (eff_bw_mem * eff_occ * 1e9)) * 1e6
        else:
            occ = min(1.0, float(max(1, (n + 3) // 4)) / max(1.0, float(node.total_cus) * 2.0))
            eff_occ = max(0.35, occ)
            t_unpack = (m_dec_tiles * float(n) * float(k) * (2.0 * uops) / (node.alu_f32_tflops * eff_occ * 1e12)) * 1e6 if uops > 0.0 else 0.0
            t_mem = ((w_b * float((m + gemv_cap - 1) // gemv_cap) + a_b + o_b) / (eff_bw_mem * eff_occ * 1e9)) * 1e6
            t_mma = (flops / (node.alu_f32_tflops * compute_scale * eff_occ * 1e12)) * 1e6
        body = max(t_mem, t_mma + t_unpack) if (use_mma and uops > 1.0) else max(t_mem, t_unpack, t_mma)
        t_inter = solve_inter_die_overlap(node, t_comp_us=body, cross_die_bytes=a_b if active_dies > 1 else 0.0, grid_tgs=est_tgs, spans_domains=active_dies > 1).t_inter_die_us
        total = node.launch_alpha_us + body + t_basis + t_inter
        bneck = "inter_die" if t_inter > body else ("mem" if t_mem >= t_unpack and t_mem >= t_mma else ("unpack" if t_unpack >= t_mma else "mma"))
        cost = LocalKernelCost(total, flops / (total * 1e6) if total > 0 else 0.0, bf16_b / (total * 1e3) if total > 0 else 0.0, phys_b / (total * 1e3) if total > 0 else 0.0, cand_op, use_mma, bneck, active_dies, t_mem, t_unpack, t_mma, t_basis, t_inter)
        if best is None or cost.time_us < best.time_us: best = cost
    assert best is not None
    return best

def derive_gemv_mma_crossover_m(node: NodeArch, codec: CodecStructure, n: int, k: int, *, max_m: int = 32, basis_hoisted: bool = True) -> int:
    for m in range(1, max_m + 1):
        c_mma = derive_local_linear_cost(node, codec, m, n, k, force_simd_gemv=False, basis_hoisted=basis_hoisted)
        if c_mma.use_mma and c_mma.time_us < derive_local_linear_cost(node, codec, m, n, k, force_simd_gemv=True, basis_hoisted=basis_hoisted).time_us: return m
    return max_m + 1

def derive_tiling_and_occupancy(
    node: NodeArch, *, elem_bytes: int = 2, regs_per_thread_base: int = 40, regs_per_unroll: int = 12,
    warps_per_cta: int = 8, min_ctas_per_cu: int = 1, max_unroll: int = 8, alignment: int = 64, n_output: int | None = None,
) -> TilingFeasibility:
    cu = node.primary_cu
    eff_w = min(warps_per_cta, cu.max_threads_per_tg // cu.warp_size)
    sram_cta, max_regs = cu.sram_per_cta(min_ctas_per_cu), cu.max_regs_per_thread_for(eff_w, min_ctas_per_cu)
    eff_u = max(1, min(max_unroll, max(1, (max_regs - regs_per_thread_base) // regs_per_unroll) if regs_per_unroll > 0 else max_unroll))
    max_k, target_tgs = ((sram_cta // max(1, eff_u * elem_bytes)) // alignment) * alignment, 2 * node.total_cus
    rec_sg = next((sg for sg in (4, 2, 1) if n_output is None or n_output <= 0 or (n_output + sg * 2 - 1) // (sg * 2) >= target_tgs or sg == 1), 4)
    regs_used = min(cu.max_regs_per_thread, regs_per_thread_base + eff_u * regs_per_unroll)
    res = max(1, min(cu.max_resident_tgs_per_cu, cu.reg_file_words // max(1, regs_used * eff_w * cu.warp_size), cu.max_warps_per_cu // max(1, eff_w)))
    return TilingFeasibility(sram_cta, max_regs, max_k, eff_u, res, eff_w, rec_sg, target_tgs)

def derive_split_k(node: NodeArch, *, base_ctas: int, seq_len: int, tile_k: int = 16, max_splits: int = 64, target_waves: int = 3, min_seq_for_split: int = 512) -> int:
    if base_ctas <= 0 or seq_len <= min_seq_for_split or max_splits <= 1 or base_ctas >= target_waves * node.total_cus: return 1
    desired = 1 << ((target_waves * node.total_cus + base_ctas - 1) // base_ctas - 1).bit_length()
    return max(1, min(desired, 1 << (max(1, (seq_len + tile_k - 1) // tile_k).bit_length() - 1), 1 << (max_splits.bit_length() - 1)))

def derive_cut_comm_cost(
    cluster: ClusterGraph, subgroup: Sequence[Any], n_elems: int, wire_codec: CodecStructure, *,
    op_kind: CollectiveAlgebra = CollectiveAlgebra.ALLREDUCE, slack_us: float = 0.0, pipelined: bool = False,
    shares: Mapping[Any, float] | None = None, basis_hoisted: bool = False, dma_caps: DmaDriverCaps | None = None,
) -> CutCommCost:
    sub, p = tuple(subgroup), len(subgroup)
    if p <= 1 or n_elems <= 0: return CutCommCost(0.0, 0.0, 0.0, 0.0, 0.0, math.inf, 0.0, math.inf, math.inf)
    sg = cluster.induced_subgraph(sub)
    if not sg.is_connected(sub): return CutCommCost(math.inf, math.inf, 0.0, 0.0, math.inf, 0.0, 0.0, 0.0, 0.0)
    kind = CollectiveAlgebra(op_kind).canonical
    volume = (p - 1) / float(p)
    vf = 2.0 * volume if kind is CollectiveAlgebra.ALLREDUCE else (
        volume if kind in (CollectiveAlgebra.ALLGATHER, CollectiveAlgebra.REDUCESCATTER, CollectiveAlgebra.ALL_TO_ALL) else 1.0
    )
    if shares is not None and sum(ss := [float(shares[u]) for u in sub if u in shares]) > 0.0: vf *= max(1.0, (max(ss) / sum(ss)) * float(p))
    bf16_b = float(n_elems) * 2.0
    wire_b = (wire_codec.header_bytes_fixed + bf16_b * (wire_codec.bpe_payload / 16.0)) * vf
    caps = dma_caps if dma_caps is not None else DmaDriverCaps()
    bn_gbs = sg.topology.bottleneck_rate_gbs(sub)
    n_pages, stride = max(1, int(math.ceil(wire_b / float(max(1, int(caps.page_bytes)))))), max(1, int(caps.bulk_stride_pages))
    lat_us = max(cluster.node_arch(u).launch_alpha_us for u in sub) + max(sg.subgroup_diameter_us(sub), float(caps.hop_alpha_us)) + float(1 + max(1, (n_pages + stride - 1) // stride)) * float(caps.doorbell_alpha_us)
    wire_us = (wire_b / (max(bn_gbs, 1e-6) * 1e9)) * 1e6
    bws = [derive_codec_bw(cluster.node_arch(u), wire_codec, basis_hoisted=basis_hoisted) for u in sub]
    e_min, d_min = min((eb for eb, _ in bws if eb > 0.0), default=0.0), min((db for _, db in bws if db > 0.0), default=0.0)
    enc_us, dec_us = ((bf16_b / (e_min * 1e9)) * 1e6 if e_min > 0.0 else 0.0), ((bf16_b / (d_min * 1e9)) * 1e6 if d_min > 0.0 else 0.0)
    return CutCommCost(lat_us + max(0.0, enc_us - slack_us) + (max(wire_us, dec_us) if pipelined else (wire_us + dec_us)), wire_us, enc_us, dec_us, lat_us, bn_gbs, wire_b, e_min, d_min)

def derive_heterogeneous_shares(
    cluster: ClusterGraph, subgroup: Sequence[Any], codec_per_node: Mapping[Any, CodecStructure] | CodecStructure, *,
    m: int, n_total: int, k: int, total_resident_bytes: float = 0.0, vram_headroom_frac: float = 0.85,
) -> dict[Any, float]:
    sub = tuple(subgroup)
    if len(sub) <= 1: return {sub[0]: 1.0} if sub else {}
    probe_n = max(64, n_total // len(sub))
    speeds = {u: 1.0 / max(derive_local_linear_cost(cluster.node_arch(u), codec_per_node[u] if isinstance(codec_per_node, Mapping) else codec_per_node, m, probe_n, k).time_us, 1e-6) for u in sub}
    caps = {u: (min(1.0, max(0.0, (cluster.node_arch(u).total_dram_bytes * vram_headroom_frac) / total_resident_bytes)) if total_resident_bytes > 0.0 else 1.0) for u in sub}
    fixed: dict[Any, float] = {}
    free, rem = list(sub), 1.0
    while free:
        if (tot_s := sum(speeds[u] for u in free)) <= 0.0: fixed.update({u: rem / len(free) for u in free}); break
        if not (over := [u for u in free if rem * (speeds[u] / tot_s) > caps[u] + 1e-12]): fixed.update({u: rem * (speeds[u] / tot_s) for u in free}); break
        for u in over: fixed[u] = caps[u]; rem = max(0.0, rem - caps[u]); free.remove(u)
    tot = sum(fixed.values())
    return {u: fixed[u] / tot for u in sub} if tot > 0.0 else {u: 1.0 / len(sub) for u in sub}

def calibrate_node_arch_from_points(arch: NodeArch, points: Any, *, bytes_per_unit: float, min_eff: float = 0.25, max_eff: float = 1.0) -> NodeArch:
    raw_it = ((u, mv[0]) for u, mv in points.at.items()) if (hasattr(points, "at") and isinstance(points.at, dict)) else (points or ())
    pairs = sorted((float(u), float(t)) for u, t in raw_it if float(u) > 0.0 and float(t) > 0.0)
    if not pairs or bytes_per_unit <= 0.0: return arch
    obs = (((pairs[-1][0] - pairs[0][0]) * float(bytes_per_unit)) / ((pairs[-1][1] - pairs[0][1]) * 1e9)) if (len(pairs) >= 2 and pairs[-1][0] > pairs[0][0] and pairs[-1][1] > pairs[0][1]) else ((pairs[-1][0] * float(bytes_per_unit)) / (pairs[-1][1] * 1e9))
    return replace(arch, mem_bw_efficiency=round(max(float(min_eff), min(float(max_eff), obs / max(arch.total_dram_bw_gbs, 1e-6))), 4))

def node_supports_codec_expr(node: NodeArch, codec: Any, k_dim: int = 0) -> bool:
    if codec is None:
        return True
    from .codec_micro_ir import lower_codec_to_transducer
    tspec = lower_codec_to_transducer(codec, int(k_dim), node)
    cmap = {"bf16": HwOperand.BF16, "f16": HwOperand.F16, "f32": HwOperand.F32, "i8": HwOperand.I8, "fp8": HwOperand.FP8, "fp4": HwOperand.FP4}
    return any(cd in cmap and node.supports_mma(cmap[cd]) for cd in tspec.legal_codomains)


def allocate_heterogeneous_blocks_minmax(speeds: Sequence[float], caps: Sequence[int], total_blocks: int) -> list[int]:
    n = len(speeds)
    if n == 0 or total_blocks <= 0: return [0] * n
    eff_s = [max(0.0, float(s)) for s in speeds]
    eff_c = [max(0, int(c)) if eff_s[i] > 0.0 else 0 for i, c in enumerate(caps)]
    tot_s = sum(eff_s[i] for i in range(n) if eff_c[i] > 0)
    if tot_s <= 0.0: return [0] * n
    rem = min(int(total_blocks), sum(eff_c))
    alloc = [min(eff_c[i], max(0, int(math.floor(rem * (eff_s[i] / tot_s))) - 1)) if eff_c[i] > 0 else 0 for i in range(n)]
    for _ in range(rem - sum(alloc)):
        avail = [i for i in range(n) if alloc[i] < eff_c[i] and eff_s[i] > 0.0]
        if not avail: break
        best_i = min(avail, key=lambda i: (round(float(alloc[i] + 1) / eff_s[i], 11), -eff_s[i]))
        alloc[best_i] += 1
    return alloc


def rebalance_cluster_from_observations(
    cluster: ClusterGraph, measured_points: Mapping[Any, Any], codec_per_node: Mapping[Any, CodecStructure] | CodecStructure, *,
    bytes_per_unit: float, m: int, n_total: int, k: int, subgroup: Sequence[Any] | None = None,
    grain: int = 64, total_resident_bytes: float = 0.0, vram_headroom_frac: float = 0.85,
) -> tuple[ClusterGraph, dict[Any, float], list[int]]:
    sub = tuple(cluster.node_ids if subgroup is None else subgroup)
    cal = ClusterGraph(tuple((nid, calibrate_node_arch_from_points(arch, measured_points[nid], bytes_per_unit=bytes_per_unit) if nid in measured_points else arch) for nid, arch in cluster.nodes), cluster.topology)
    shares = derive_heterogeneous_shares(cal, sub, codec_per_node, m=m, n_total=n_total, k=k, total_resident_bytes=total_resident_bytes, vram_headroom_frac=vram_headroom_frac)
    g, tot_g = max(1, int(grain)), int(n_total) // max(1, int(grain))
    caps_g = [max(0, int(math.floor(min(1.0, (cal.node_arch(u).total_dram_bytes * vram_headroom_frac) / total_resident_bytes) * tot_g))) if total_resident_bytes > 0.0 else tot_g for u in sub]
    speeds = [max(1e-9, float(shares[u])) for u in sub]
    alloc_g = allocate_heterogeneous_blocks_minmax(speeds, caps_g, tot_g)
    return cal, shares, [c * g for c in alloc_g]

TRANSPORT_DIRECT_RING = 2

def _match_fleet_profile(kinds: tuple[TransportKind, ...], bw: float) -> TransportProfile | None:
    """Select closest declarative TransportProfile from loaded capabilities by (kind, bandwidth_bps)."""
    cands = [p for p in FLEET_TRANSPORT_PROFILES.values() if p.kind in kinds and p.bandwidth_bps > 0]
    if not cands:
        return None
    if bw <= 0.0:
        return max(cands, key=lambda p: p.bandwidth_bps)
    best = min(cands, key=lambda p: abs(math.log(max(1.0, bw) / float(p.bandwidth_bps))))
    return best if (0.5 * float(best.bandwidth_bps) <= bw <= 1.5 * float(best.bandwidth_bps)) else None


_TRANSPORT_ALIASES = {
    "roce": TransportKind.ROCE_RDMA,
    "rocev2": TransportKind.ROCE_RDMA,
    "roce_v2": TransportKind.ROCE_RDMA,
    "roce_staged": TransportKind.ROCE_RDMA_STAGED,
    "rocev2_staged": TransportKind.ROCE_RDMA_STAGED,
    "ib_staged": TransportKind.INFINIBAND_RDMA_STAGED,
    "infiniband_staged": TransportKind.INFINIBAND_RDMA_STAGED,
    "connectx_staged": TransportKind.INFINIBAND_RDMA_STAGED,
    "ib": TransportKind.INFINIBAND_RDMA,
    "infiniband": TransportKind.INFINIBAND_RDMA,
    "connectx": TransportKind.INFINIBAND_RDMA,
    "cx": TransportKind.INFINIBAND_RDMA,
    "mlx": TransportKind.INFINIBAND_RDMA,
    "mlx5": TransportKind.INFINIBAND_RDMA,
    "direct_nhi": TransportKind.NHI_ALIAS,
    "nhi": TransportKind.NHI_ALIAS,
    "el0_nhi": TransportKind.NHI_ALIAS,
    "tb_ip": TransportKind.IP,
    "tb4_ip": TransportKind.IP,
    "tb5_ip": TransportKind.IP,
    "tb4_ip_mtu9000": TransportKind.IP,
    "eth": TransportKind.TCP,
    "ethernet": TransportKind.TCP,
    "switch": TransportKind.TCP,
}

def resolve_transport_profile(bandwidth_bps: int | float, transport: str = "ibv", *, name: str | None = None) -> TransportProfile:
    for cand in (name, transport):
        if cand:
            raw, key = str(cand).strip(), str(cand).strip().lower().replace("-", "_")
            if raw in FLEET_TRANSPORT_PROFILES: return FLEET_TRANSPORT_PROFILES[raw]
            if key in FLEET_TRANSPORT_PROFILES: return FLEET_TRANSPORT_PROFILES[key]
    tr_key = str(transport or "ibv").strip().lower().replace("-", "_")
    if tr_key in _DIRECT_PROFILE_ALIASES: return FLEET_TRANSPORT_PROFILES[_DIRECT_PROFILE_ALIASES[tr_key]]
    kind = _TRANSPORT_ALIASES.get(tr_key) or TransportKind(tr_key)
    bw, bw_i = float(bandwidth_bps), max(0, int(round(float(bandwidth_bps))))
    nom_gbs, g_lbl = max(0.05, (bw / 8e9) * 0.948), max(1, int(round(bw / 1e9)))
    if kind == TransportKind.ROCE_RDMA:
        if (m := _match_fleet_profile((TransportKind.ROCE_RDMA,), bw)) is not None: return m
        return TransportProfile(f"roce_{g_lbl}g", TransportKind.ROCE_RDMA, nom_gbs, 4.0, 0.090, 512, 128, 134217728, True, True, 1.0, bw_i, 4.0, 6.0)
    if kind == TransportKind.ROCE_RDMA_STAGED:
        if (m := _match_fleet_profile((TransportKind.ROCE_RDMA_STAGED,), bw)) is not None: return m
        return TransportProfile(f"roce_{g_lbl}g_staged", TransportKind.ROCE_RDMA_STAGED, nom_gbs * 0.9, 5.2, 0.10, 512, 256, 134217728, False, False, 2.0, bw_i, 5.2, 9.5)
    if kind == TransportKind.INFINIBAND_RDMA_STAGED:
        if (m := _match_fleet_profile((TransportKind.INFINIBAND_RDMA_STAGED,), bw)) is not None: return m
        return TransportProfile(f"cx_ib_{g_lbl}g_staged", TransportKind.INFINIBAND_RDMA_STAGED, nom_gbs * 0.9, 4.2, 0.08, 512, 256, 134217728, False, False, 2.0, bw_i, 4.2, 8.5)
    if kind in (TransportKind.INFINIBAND_RDMA, TransportKind.RDMA):
        kinds = (TransportKind.INFINIBAND_RDMA, TransportKind.POINT_TO_POINT_RDMA) if kind == TransportKind.RDMA else (TransportKind.INFINIBAND_RDMA,)
        if (m := _match_fleet_profile(kinds, bw)) is not None: return m
        return TransportProfile(f"cx_ib_{g_lbl}g", TransportKind.INFINIBAND_RDMA, nom_gbs, 1.80, 0.060, 512, 256, 134217728, True, True, 1.0, bw_i, 1.80, 3.0)
    if kind == TransportKind.NHI_ALIAS:
        if (m := _match_fleet_profile((TransportKind.POINT_TO_POINT_EL0_NHI,), bw)) is not None: return m
        return TransportProfile(f"direct_nhi_{g_lbl}g", TransportKind.POINT_TO_POINT_EL0_NHI, nom_gbs, 3.0, 0.015, 254, 9, 33554432, True, True, 1.0, bw_i, 3.0, 2.5)
    if kind == TransportKind.IP:
        if bw <= 0.0 or (m := _match_fleet_profile((TransportKind.POINT_TO_POINT_IP,), bw)) is not None:
            return FLEET_TRANSPORT_PROFILES["tb_ip_mtu9000"] if bw <= 0.0 else m  # type: ignore[return-value]
        return TransportProfile(f"tb_ip_{g_lbl}g", TransportKind.POINT_TO_POINT_IP, nom_gbs, 44.3, 12.0, 256, 0, 1048576, False, False, 2.0, bw_i, 44.3, 48.0)
    if kind == TransportKind.TCP:
        if (m := _match_fleet_profile((TransportKind.PORT_CAPACITATED_SWITCH,), bw)) is not None: return m
        lat, db_a, dbg_a = (25.0, 12.0, 48.0) if bw >= 10e9 else (294.0, 40.0, 120.0)
        return TransportProfile(f"eth_{g_lbl}g", TransportKind.PORT_CAPACITATED_SWITCH, nom_gbs, lat, db_a, 128, 0, 1048576, False, False, 2.0, bw_i, lat, dbg_a)
    if (m := _match_fleet_profile((TransportKind.INFINIBAND_RDMA, TransportKind.POINT_TO_POINT_RDMA), bw)) is not None: return m
    return TransportProfile(f"{tr_key or 'eth'}_{g_lbl}g", TransportKind.POINT_TO_POINT_IP, nom_gbs, 12.0, 0.250, 256, 0, 1048576, False, False, 2.0, bw_i, 12.0, 12.0)

@dataclass(frozen=True)
class DmaDriverCaps:
    page_bytes: int = 4096; bulk_stride_pages: int = 8; direct_ring_slots: int = 1024; gpu_ring_slots: int = 1024
    gen_slots: int = 4; desc_flush_entries: int = 240; max_wrs_per_desc: int = 24; lane_wr_depth: int = 254
    max_row_strips: int = 16; hop_alpha_us: float = 2.90; doorbell_alpha_us: float = 0.015; db_gather_alpha_us: float = 2.0
    to_dict = _dc_to_dict
    @classmethod
    def from_transport_profiles(cls, profiles: Sequence[TransportProfile], *, structural: DmaDriverCaps | None = None) -> DmaDriverCaps:
        base, profs = structural if structural is not None else cls(), tuple(profiles)
        if not profs: return replace(base)
        return replace(base, lane_wr_depth=min(max(1, int(p.lane_wr_depth)) for p in profs), hop_alpha_us=max(max(0.05, float(p.eff_hop_alpha_us)) for p in profs), doorbell_alpha_us=max(max(0.001, float(p.doorbell_alpha_us)) for p in profs), db_gather_alpha_us=max(max(0.5, float(p.db_gather_alpha_us)) for p in profs))
    @classmethod
    def from_mesh_stat(cls, stat: Mapping[str, Any]) -> DmaDriverCaps:
        dc = stat.get("dma_caps")
        structural = cls.from_dict(dc) if (isinstance(dc, Mapping) and dc) else cls()
        raw_links = stat.get("map", {}).get("links") if isinstance(stat.get("map"), Mapping) else None
        if isinstance(raw_links, Sequence) and any(isinstance(e, Sequence) and not isinstance(e, (str, bytes)) and len(e) >= 4 and e[3] is not None for e in raw_links):
            if (profs := [resolve_transport_profile(float(e[2]) if (e[2] is not None and float(e[2]) > 0.0) else 40e9, str(e[3]) if (len(e) >= 4 and e[3] is not None) else "ibv") for e in raw_links if isinstance(e, Sequence) and not isinstance(e, (str, bytes)) and len(e) >= 3]):
                return cls.from_transport_profiles(profs, structural=structural)
        if isinstance(peers := stat.get("peers"), Sequence):
            pdicts = [p for p in peers if isinstance(p, Mapping)]
            active = [p for p in pdicts if p.get("phase") in (None, "PAIRED")] or pdicts
            if (pprofs := [resolve_transport_profile(float(p["bandwidth"]) if (p.get("bandwidth") is not None and float(p["bandwidth"]) > 0.0) else 40e9, str(p.get("transport") or "ibv")) for p in active if p.get("transport") is not None or p.get("bandwidth") is not None]):
                return cls.from_transport_profiles(pprofs, structural=structural)
        return structural
    @classmethod
    def from_transport_profile(cls, prof: TransportProfile) -> DmaDriverCaps: return cls.from_transport_profiles((prof,))
    @classmethod
    def resolve(
        cls, dma_caps: DmaDriverCaps | None = None, *,
        transport_profile: TransportProfile | None = None, fabric: Any = None,
    ) -> DmaDriverCaps:
        if isinstance(dma_caps, cls): return dma_caps
        if transport_profile is not None: return cls.from_transport_profile(transport_profile)
        if fabric is not None and isinstance(fc := getattr(fabric, "dma_caps", None), cls): return fc
        if fabric is not None and (flinks := getattr(fabric, "links", None)):
            profs = [
                resolve_transport_profile(
                    int(round(max(0.05, float(lk.effective_bw_gbs()) if callable(getattr(lk, "effective_bw_gbs", None)) else float(getattr(lk, "rate_gbs", 1.0) or 1.0)) * 8e9)),
                    getattr(lk, "transport", "rdma"),
                )
                for lk in flinks
            ]
            if profs: return cls.from_transport_profiles(profs)
        return cls()
    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DmaDriverCaps: return _dc_from_dict(cls, data)


@dataclass(frozen=True)
class FabricLinkEnvelope:
    """Canonical bottleneck link envelope ``(bw_gbs, latency_us, world_size)``."""

    bw_gbs: float
    latency_us: float
    world_size: int


def extract_fabric_link_envelope(
    *,
    cluster: ClusterGraph | None = None,
    fabric: Any = None,
    transport_profile: TransportProfile | None = None,
    dma_caps: DmaDriverCaps | None = None,
    node: NodeArch | None = None,
    link_bw_hint_gbs: float | None = None,
    default_world_size: int = 2,
    fallback_bw_gbs: float | None = None,
    fallback_alpha_us: float | None = None,
    context: str = "fabric",
) -> FabricLinkEnvelope:
    """Single canonical bottleneck BW/latency extractor across ClusterGraph, InterconnectFabric, and TransportProfile.

    Aggregates parallel links per directed endpoint pair (summing effective BW, taking min pair latency),
    then returns the worst-case bottleneck ``min(pair_bw)`` and worst-case shortest-hop ``max(pair_lat)``.
    """
    caps = DmaDriverCaps.resolve(dma_caps, transport_profile=transport_profile, fabric=fabric)
    hop_floor = float(caps.hop_alpha_us) if dma_caps is not None or transport_profile is not None or getattr(fabric, "dma_caps", None) is not None else 0.0
    if cluster is not None and cluster.world_size > 1 and cluster.topology.links:
        bw = max(0.05, float(cluster.topology.bottleneck_rate_gbs(cluster.node_ids)))
        lat = max(max(0.0, float(cluster.subgroup_diameter_us(cluster.node_ids))), hop_floor)
        return FabricLinkEnvelope(bw, lat, max(1, int(cluster.world_size)))
    if isinstance(fabric, ClusterGraph) and fabric.world_size > 1 and fabric.topology.links:
        bw = max(0.05, float(fabric.topology.bottleneck_rate_gbs(fabric.node_ids)))
        lat = max(max(0.0, float(fabric.subgroup_diameter_us(fabric.node_ids))), hop_floor)
        return FabricLinkEnvelope(bw, lat, max(1, int(fabric.world_size)))
    if fabric is not None and (links := getattr(fabric, "links", ()) or ()):
        inter = [lk for lk in links if not getattr(lk, "is_intra_node", False)]
        active = inter or list(links)
        pair_bw: dict[tuple[Any, ...], float] = {}
        pair_lat: dict[tuple[Any, ...], float] = {}
        nodes: set[Any] = set()
        for lk in active:
            sn, dn = getattr(lk, "src_node", getattr(lk, "src", 0)), getattr(lk, "dst_node", getattr(lk, "dst", 0))
            nodes.update((sn, dn))
            key: tuple[Any, ...] = (sn, dn) if inter else (sn, int(getattr(lk, "src_device", 0)), dn, int(getattr(lk, "dst_device", 0)))
            raw_bw = float(lk.effective_bw_gbs()) if callable(getattr(lk, "effective_bw_gbs", None)) else float(getattr(lk, "bandwidth_gbs", getattr(lk, "rate_gbs", 0.0)) or 0.0)
            if raw_bw > 0.0:
                eff_bw = max(0.05, raw_bw * (1.0 if getattr(lk, "full_duplex", True) else 0.5))
                pair_bw[key] = pair_bw.get(key, 0.0) + eff_bw
                if (rl := getattr(lk, "latency_us", None)) is not None:
                    pair_lat[key] = min(pair_lat.get(key, math.inf), max(0.0, float(rl)))
        world = max(2, len(getattr(fabric, "node_shares", ()) or getattr(fabric, "nodes", ()) or nodes))
        if pair_bw:
            lat_v = max(pair_lat.values()) if pair_lat else (float(fallback_alpha_us) if fallback_alpha_us is not None else float(caps.hop_alpha_us))
            return FabricLinkEnvelope(max(0.05, min(pair_bw.values())), max(lat_v, hop_floor), world)
        raise ValueError(f"Fabric has no positive-bandwidth links for {context}")
    tp = transport_profile or (fabric if isinstance(fabric, TransportProfile) else None)
    if tp is not None and float(tp.rate_gbs) > 0.0:
        return FabricLinkEnvelope(max(0.05, float(tp.rate_gbs)), max(float(tp.eff_hop_alpha_us), hop_floor), max(1, int(default_world_size)))
    if link_bw_hint_gbs is not None and float(link_bw_hint_gbs) > 0.0:
        return FabricLinkEnvelope(max(0.05, float(link_bw_hint_gbs)), float(caps.hop_alpha_us), max(1, int(default_world_size)))
    if fallback_bw_gbs is not None and float(fallback_bw_gbs) > 0.0 and fallback_alpha_us is not None:
        return FabricLinkEnvelope(max(0.05, float(fallback_bw_gbs)), max(0.0, float(fallback_alpha_us)), max(1, int(default_world_size)))
    if node is not None and node.inter_die_links:
        return FabricLinkEnvelope(max(0.05, float(node.inter_die_bw_gbs)), max(float(lk.latency_us) for lk in node.inter_die_links), max(1, int(default_world_size)))
    if node is not None and float(node.primary_die.host_dma_bw_gbs) > 0.0:
        return FabricLinkEnvelope(max(0.05, float(node.primary_die.host_dma_bw_gbs)), float(caps.hop_alpha_us), max(1, int(default_world_size)))
    raise ValueError(f"{context} requires explicit cluster/fabric/transport_profile/link_bw_hint_gbs or positive node host_dma_bw_gbs")


def estimate_wire_transfer_us(
    wire_bytes: float,
    n_pages: int,
    *,
    bw_gbs: float,
    latency_us: float,
    caps: DmaDriverCaps,
    codec_us: float = 0.0,
    launch_alpha_us: float = 0.0,
) -> float:
    """Canonical alpha-beta wire transfer latency (us) with doorbell batching & codec overlap."""
    bp = max(1, int(caps.bulk_stride_pages))
    db_count = 1 + max(1, (max(1, int(n_pages)) + bp - 1) // bp)
    t = float(latency_us) + float(db_count) * float(caps.doorbell_alpha_us) + float(wire_bytes) / (max(0.05, float(bw_gbs)) * 1e3) + float(codec_us)
    return round(max(float(launch_alpha_us), t), 4)

@dataclass(frozen=True)
class CrossingLinkSummary:
    src_rank: Any; peer_ranks: tuple[Any, ...]; n_peers: int; min_hop: int; max_hop: int
    n_relayed_peers: int; n_direct_ports: int; min_hop_bw_gbs: float; mp_bw_gbs: float; extra_mp_hops: int; db_gather_bw_gbs: float

def _resolve_cluster_node(cluster: ClusterGraph, rank_or_node: Any) -> Any:
    if rank_or_node in cluster.topology.nodes: return rank_or_node
    if isinstance(rank_or_node, int) and 0 <= rank_or_node < len(cluster.node_ids): return cluster.node_ids[rank_or_node]
    raise KeyError(f"Node/rank {rank_or_node!r} not found in ClusterGraph {cluster.node_ids}")

def _shortest_path_bottleneck_bw(topo: TopologyGraph, src: Any, dst: Any, target_hop: int) -> float:
    if src == dst or target_hop <= 0: return math.inf
    if target_hop == 1: return float(lk.rate_gbs) if (lk := topo.adj.get(src, {}).get(dst)) is not None else 0.0
    dist, best_bw, layer = topo.hop_distances(), {src: math.inf}, {src}
    for d in range(target_hop):
        nxt: set[Any] = set()
        for u in layer:
            for v, lk in topo.adj.get(u, {}).items():
                if dist.get((src, v)) == d + 1: best_bw[v] = max(best_bw.get(v, 0.0), min(best_bw[u], float(lk.rate_gbs))); nxt.add(v)
        layer = nxt
    return best_bw.get(dst, 0.0)

def _min_alt_hop_without_direct(topo: TopologyGraph, src: Any, dst: Any) -> int | None:
    seen, q = {src: 0}, deque([src])
    while q:
        u = q.popleft()
        for v in topo.adj.get(u, {}):
            if u == src and v == dst: continue
            if v == dst: return seen[u] + 1
            if v not in seen: seen[v] = seen[u] + 1; q.append(v)
    return None

def extract_link_summary_from_cluster(cluster: ClusterGraph, src_rank: int | Any, peer_ranks: Sequence[int | Any]) -> CrossingLinkSummary:
    topo, src = cluster.topology, _resolve_cluster_node(cluster, src_rank)
    peers = tuple(dict.fromkeys(_resolve_cluster_node(cluster, p) for p in peer_ranks if _resolve_cluster_node(cluster, p) != src))
    if not peers: return CrossingLinkSummary(src, (), 0, 0, 0, 0, 1, math.inf, math.inf, 0, math.inf)
    dist, hops, mh_bws, mp_bws, ex_hops, dcables, relayed = topo.hop_distances(), [], [], [], [], [], 0
    for p in peers:
        if (h := dist.get((src, p))) is None: raise ValueError(f"Peer {p!r} unreachable from {src!r}")
        hops.append(h)
        lk, mf = topo.adj.get(src, {}).get(p), float(topo.max_flow([src], [p]))
        if lk is not None and h == 1:
            cables = max(1, int(lk.cables)); dcables.append(cables)
            mh_bws.append(float(lk.rate_gbs) / float(cables) if cables >= 2 else float(lk.rate_gbs))
            if mf > float(lk.rate_gbs) + 1e-6:
                alt = _min_alt_hop_without_direct(topo, src, p); mp_bws.append(mf); ex_hops.append(max(1, alt - 1) if alt is not None else 1)
            else:
                mp_bws.append(float(lk.rate_gbs)); ex_hops.append(0)
        else:
            relayed += 1; sp_bw = _shortest_path_bottleneck_bw(topo, src, p, h)
            mh_bws.append(max(sp_bw, 1e-6)); mp_bws.append(max(mf, sp_bw, 1e-6)); ex_hops.append(0 if mf <= sp_bw + 1e-6 else 1)
    egress = max(1e-6, float(topo.egress_capacity(src)))
    n_ports = sum(dcables) if (dcables and relayed == 0) else max(1, sum(int(lk.cables) for lk in topo.adj.get(src, {}).values()))
    return CrossingLinkSummary(src, peers, len(peers), min(hops), max(hops), relayed, max(1, n_ports), round(min(min(mh_bws), egress), 4), round(min(min(mp_bws), egress), 4), max(ex_hops, default=0), round(max(1e-6, min(egress, float(topo.bottleneck_rate_gbs((src, *peers))))), 4))

def solve_multipath_flow(caps: DmaDriverCaps, strip_pages: int, min_hop: int, min_hop_bw_gbs: float, mp_bw_gbs: float, extra_mp_hops: int) -> tuple[int, float]:
    b_s, h_min, dh = float(max(1, int(strip_pages))) * float(caps.page_bytes), max(0, int(min_hop)), max(0, int(extra_mp_hops))
    bw_mh, bw_mp = max(1e-6, float(min_hop_bw_gbs)), max(1e-6, float(mp_bw_gbs))
    t_mh, t_mp = float(h_min) * float(caps.hop_alpha_us) + b_s / (bw_mh * 1e3), float(h_min + dh) * float(caps.hop_alpha_us) + b_s / (bw_mp * 1e3)
    return (1, round(t_mp, 4)) if (bw_mp > bw_mh + 1e-9 and t_mp < t_mh - 1e-9) else (0, round(t_mh, 4))

__all__ = [
    "AccessPathSpec", "AirCapability", "AirToolchain", "B300_NODE", "ClusterGraph", "CodecStructure", "ComputeUnitArch", "CrossingLinkSummary",
    "CutCommCost", "DEFAULT_CAPABILITIES_PATH", "DEFAULT_NODE_CAPABILITIES_PATH", "DieArch", "DieFabricCaps", "DmaDriverCaps",
    "EngineHandoffSpec", "EngineSpec", "ExecutionContract", "FLEET_TRANSPORT_PROFILES", "FabricLinkEnvelope", "HwOperand", "InterDieSyncContract",
    "LocalKernelCost", "M4_PRO_NODE", "M5_MAX_NODE", "M5_ULTRA_NODE", "M6_NODE", "MmaUnitSpec", "NODE_REGISTRY",
    "NodeArch", "RTX_5090_NODE", "SyncPrimitiveSpec", "TGPlacementLaw", "TRANSPORT_DIRECT_RING", "TilingFeasibility", "TransportProfile",
    "air_capability_fingerprint", "air_capability_for_node", "air_toolchain_hash", "allocate_heterogeneous_blocks_minmax", "calibrate_node_arch_from_points",
    "derive_active_die_bw", "derive_codec_bw", "derive_cut_comm_cost", "derive_gemv_mma_crossover_m", "derive_heterogeneous_shares",
    "derive_local_linear_cost", "derive_split_k", "derive_tiling_and_occupancy", "estimate_wire_transfer_us",
    "extract_fabric_link_envelope", "extract_link_summary_from_cluster",
    "find_air_toolchain", "get_node_arch", "isa_engine_id", "load_capabilities_db", "load_node_capabilities",
    "load_node_registry_json", "query_host_wired_headroom_bytes", "rebalance_cluster_from_observations", "register_node_arch",
    "resolve_node_arch_from_model", "resolve_transport_profile", "solve_inter_die_overlap", "solve_multipath_flow",
]
