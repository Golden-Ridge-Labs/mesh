# SPDX-License-Identifier: Apache-2.0
"""Inductive Algebraic Representation of Composable Multi-Dtype Tensor Codecs.

Every tensor representation across weights, activations, KV-cache, and wire
transfers is a recursive ``CodecExpr`` lowering to a factorized 32-bit
``CodecDescriptor`` (``abi_schema``) or ``CodecMicroProgram`` (``codec_micro_ir``).
"""

from __future__ import annotations

from .codec_types import Direction, ExecCodomain, StratumKind

import math
from functools import cache, cached_property, lru_cache
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from itertools import chain, groupby
from typing import Any, TypeVar

_T = TypeVar("_T")

from .abi_schema import (
    ATOM_SPECS, ATOM_SPEC_BY_NAME, CODEC_DESC_MAGIC, DYADIC_LUT2_I8, STREAM_I8_LEVELS, SPARSE_DTYPE_SPECS,
    AtomId, BasisKind, CodecDescriptor, LutKind, ScaleFmt, SparseDtype,
    align_up_bytes, recover_walsh_row64, walsh_row_mask64,
)
from .operation_types import CollectiveAlgebra, MonoidKind, PureMonoid
from .algebra import (
    MonoidCombineIR,
    ALG_C0_COMM, ContractOp, PointwiseOp, RowFoldOp, Stream2COp, TileOp, TransferOp,
    classify_monoid_algebra,
)
from .basis_gauge_types import IDENTITY_BASIS, RAD_FWHT64_BASIS, OrthoBasis, OrthoKind
from .hardware_model import air_cache, air_capability_fingerprint, CodecStructure, HwOperand, M5_ULTRA_NODE, NodeArch, derive_codec_bw, derive_local_linear_cost, get_node_arch, wire_serialization_us
from .ozaki_cyclotomic import (
    LatticeImage, OzakiModulusPlan,
    build_ozaki_modulus_plans,
    crt_garner_constants,
    ozaki_effective_block_size,
    ozaki_safe_mantissa_qmax,
    ozaki_scale_stride,
    primitive_phase_root,
    select_ozaki_moduli,
)
from .topology import DirectedLink

# 1. Canonical Domain, Memory, Sharding, and Contract Types
class NoFeasiblePlanError(RuntimeError):
    """Raised fail-closed when no codec, kernel, or plan meets constraints."""

class DataDomain(str, Enum):
    WEIGHT, LM_HEAD_PROJ, EMBED_LOOKUP, RESIDUAL_ACT = "weight", "lm_head_proj", "embed_lookup", "residual_act"
    KV_HOT, KV_COLD, ROUTER_ACT, WIRE_COMM = "kv_hot", "kv_cold", "router_act", "wire_comm"

class KernelScope(str, Enum):
    LINEAR_GEMM, MOE_GEMM, ATTN_GLOBAL, ATTN_SLIDING, ACT_COMM, GRAD_COMM = "linear_gemm", "moe_gemm", "attn_global", "attn_sliding", "act_comm", "grad_comm"

class KVViewMode(str, Enum):
    IDENTICAL, SHARED_PAYLOAD_DUAL_VIEW = "identical", "shared_payload_dual_view"

@dataclass(frozen=True)
class KVViewSpec:
    mode: KVViewMode = KVViewMode.IDENTICAL; k_norm_eps: float = 1e-6; rope_theta: float = 1_000_000.0; has_k_norm: bool = False; has_k_rope: bool = False
    def validate(self) -> None:
        if self.mode == KVViewMode.SHARED_PAYLOAD_DUAL_VIEW and not (self.has_k_norm or self.has_k_rope):
            raise NoFeasiblePlanError("SHARED_PAYLOAD_DUAL_VIEW requires has_k_norm or has_k_rope")

class MemScope(str, Enum):
    LOCAL_HBM, TRANSIENT_ARENA, KV_POOL, P2P_VISIBLE, DEVICE_EPOCH_STATE = "local_hbm", "transient_arena", "kv_pool", "p2p_visible", "device_epoch_state"

@dataclass(frozen=True)
class ShardSpec:
    tp_size: int = 1; tp_rank: int = 0; ep_size: int = 1; ep_rank: int = 0; axis: int = -1; local_start: int = 0; local_count: int = 0

@dataclass(frozen=True)
class NumericalProvenance:
    source_dtype: str = "bf16"; has_bf16_downcast: bool = True; artifact_digest: str = ""; evidence_id: str = ""
    @property
    def is_fp32_true(self) -> bool: return self.source_dtype == "fp32" and not self.has_bf16_downcast

class NumericsContract(str, Enum):
    BIT_EXACT, BOUNDED_ROUNDING, TRUTH_RELATIVE_REFINEMENT, APPROX_VARIANT = "bit_exact", "bounded_rounding", "truth_relative_refinement", "approx_variant"

@dataclass(frozen=True)
class WorkloadContract:
    numerics: NumericsContract = NumericsContract.APPROX_VARIANT; mandatory_features: tuple[str, ...] = ()

@dataclass(frozen=True)
class CollectiveEffect:
    def __post_init__(self) -> None:
        object.__setattr__(self, "kind", CollectiveAlgebra(self.kind).canonical)

    kind: CollectiveAlgebra; alg_class: int = ALG_C0_COMM; red_op: int | str = 0; group_ranks: tuple[int, ...] = ()
    group_name: str = ""; payload_count: int = 1; sync_mode: str = "event"

@dataclass(frozen=True)
class EffectSpec:
    reads: tuple[str, ...] = (); writes: tuple[str, ...] = (); mutates: tuple[str, ...] = ()
    fence_scope: str = "NONE"; collective: CollectiveEffect | None = None; engine: str = "default"

def collectives_share_communicator(c1: CollectiveEffect, c2: CollectiveEffect) -> bool:
    """Canonical communicator overlap predicate (rank intersection, not exact set equality)."""
    if c1.group_name and c2.group_name:
        return c1.group_name == c2.group_name
    if c1.group_ranks and c2.group_ranks:
        return bool(set(c1.group_ranks) & set(c2.group_ranks))
    return (not c1.group_name and not c1.group_ranks) or (not c2.group_name and not c2.group_ranks)


def effects_conflict(a: EffectSpec, b: EffectSpec) -> bool:
    if {*a.writes, *a.mutates}.intersection(b.writes + b.mutates): return True
    if a.engine not in ("", "default") and a.engine == b.engine: return True
    x, y = a.collective, b.collective
    if x is None or y is None: return False
    return collectives_share_communicator(x, y)

@dataclass(frozen=True)
class EquivalenceWitness:
    kind: str; rule: str; achieved_snr_db: float = 52.0; eps_kl: float = 0.0; cast_points: tuple[str, ...] = ()
    avg_bpe: float | None = None; max_row_l2_err: float | None = None; max_abs_err_per_softcap: float | None = None

@dataclass(frozen=True)
class LoweringCertificate:
    node_idx: int; witnesses: tuple[EquivalenceWitness, ...] = (); uniform_barrier_ok: bool = True
    p2p_sync_cert: dict[str, Any] | None = None; alignment_ok: bool = True; workspace_scope_id: str | None = None


# 2. Antithetic Walsh-Hadamard Basis Algebra
_MASK64 = (1 << 64) - 1

def verify_antithetic_pair_correlation(basis: OrthoBasis, partner_bases: Sequence[OrthoBasis] | None = None, *, base_rho: float = 0.12) -> float:
    if basis.kind != OrthoKind.RADEMACHER_FWHT or not partner_bases: return float(base_rho)
    masks = [int(basis.rad_sign_mask) & _MASK64] + [int(pb.rad_sign_mask) & _MASK64 for pb in partner_bases if pb.kind == OrthoKind.RADEMACHER_FWHT and pb.block_size == basis.block_size and pb.axis == basis.axis]
    if len(masks) < 2: return float(base_rho)
    n_l = float(len(masks))
    res = sum(((sum(1.0 if ((m >> j) & 1) else -1.0 for m in masks) / n_l) ** 2) for j in range(64)) / 64.0
    return 0.0 if res <= 1e-12 else float(base_rho) * res

def antithetic_fwht64_basis(depth_idx: int, *, axis: int = -1) -> OrthoBasis:
    return OrthoBasis(kind=OrthoKind.RADEMACHER_FWHT, axis=int(axis), block_size=64, block_origin=0, rad_sign_mask=RAD_FWHT64_BASIS.rad_sign_mask ^ walsh_row_mask64(int(depth_idx) & 63), norm_factor=RAD_FWHT64_BASIS.norm_factor)


# 3. Inductive CodecExpr ADT (Sole Representation Across All Domains)
class RoundingMode(str, Enum):
    RTN, LDLQ_HESSIAN = "rtn", "ldlq_hessian"

class AtomKind(str, Enum):
    FP16, INT2 = "fp16", "int2"
    INT4, INT4_ASYM, INT6, INT8, FP4_E2M1, FP8_E4M3 = "int4", "int4_asym", "int6", "int8", "fp4_e2m1", "fp8_e4m3"
    LUT4_16, RVQ_27B, BF16, FP32, ZERO, STREAM_LUT_I8 = "lut4_16", "rvq_27b", "bf16", "fp32", "zero", "stream_lut_i8"

class _MicroIRMixin:
    def children(self) -> tuple[CodecExpr, ...]: return ()
    def walk(self) -> Iterator[CodecExpr]:
        yield self  # type: ignore[misc]
        for ch in self.children():
            yield from ch.walk()
    @property
    def is_adjoint_tree(self) -> bool:
        return any(bool(getattr(nd, "is_adjoint", False)) or (isinstance(nd, OrthoWrap) and bool(nd.is_transposed)) for nd in self.walk())
    @property
    def has_hadamard_basis(self) -> bool:
        return any(b.is_hadamard for b in self.unwrap_transforms().ortho_bases)
    def to_micro_ir(self, *, direction: Direction = Direction.DECODE, skip_fwht: bool = False) -> Any:
        return lower_to_micro_ir(self, direction=direction, skip_fwht=skip_fwht)  # type: ignore[arg-type]
    def unwrap_transforms(self) -> UnwrappedCodecExpr:
        return self._unwrapped
    @cached_property
    def _unwrapped(self) -> UnwrappedCodecExpr:
        return unwrap_codec_transforms(self)  # type: ignore[arg-type]

_ATOM_STRUCTURES: dict[AtomKind, CodecStructure] = {
    AtomKind.FP16: CodecStructure(16.0, 1, 10, unpack_ops_by_operand=((HwOperand.F16, 0.0),)),
    AtomKind.INT2: CodecStructure(2.25, 64, 64, unpack_ops_by_operand=((HwOperand.I8, 2.0),)),
    AtomKind.BF16: CodecStructure(16.0, 1, 8, unpack_ops_by_operand=((HwOperand.BF16, 0.0), (HwOperand.F16, 0.0))),
    AtomKind.FP32: CodecStructure(32.0, 1, 1, unpack_ops_by_operand=((HwOperand.F32, 0.0), (HwOperand.BF16, 1.0))),
    AtomKind.INT4: CodecStructure(4.25, 64, 64, unpack_ops_by_operand=((HwOperand.I8, 2.0), (HwOperand.BF16, 4.0)), pack_ops_per_elem=4.0, supports_had_passthrough=True),
    AtomKind.INT4_ASYM: CodecStructure(4.50, 64, 64, unpack_ops_by_operand=((HwOperand.F16, 2.5), (HwOperand.BF16, 3.5)), pack_ops_per_elem=4.5, supports_had_passthrough=True),
    AtomKind.INT6: CodecStructure(6.25, 64, 64, unpack_ops_by_operand=((HwOperand.I8, 17.0), (HwOperand.BF16, 17.0)), pack_ops_per_elem=6.0, supports_had_passthrough=True),
    AtomKind.INT8: CodecStructure(8.25, 64, 64, unpack_ops_by_operand=((HwOperand.I8, 0.5), (HwOperand.BF16, 2.0)), pack_ops_per_elem=2.5, supports_had_passthrough=True),
    AtomKind.FP4_E2M1: CodecStructure(4.50, 16, 64, unpack_ops_by_operand=((HwOperand.FP4, 0.5), (HwOperand.I8, 2.5), (HwOperand.BF16, 3.0)), pack_ops_per_elem=4.0),
    AtomKind.FP8_E4M3: CodecStructure(8.25, 32, 64, unpack_ops_by_operand=((HwOperand.FP8, 0.5), (HwOperand.BF16, 16.0)), pack_ops_per_elem=2.0),
    AtomKind.LUT4_16: CodecStructure(4.25, 64, 64, unpack_ops_by_operand=((HwOperand.I8, 2.0), (HwOperand.BF16, 3.5), (HwOperand.F16, 3.5)), pack_ops_per_elem=6.0, sram_lut_bytes=64, requires_aot=False, supports_had_passthrough=True),
    AtomKind.RVQ_27B: CodecStructure(3.75, 64, 64, unpack_ops_by_operand=((HwOperand.I8, 2.5), (HwOperand.BF16, 3.0)), pack_ops_per_elem=15000.0, sram_lut_bytes=4096, requires_aot=True),
    AtomKind.STREAM_LUT_I8: CodecStructure(2.0, 64, 64, unpack_ops_by_operand=((HwOperand.I8, 1.55), (HwOperand.BF16, 3.55), (HwOperand.F16, 3.55)), pack_ops_per_elem=14000.0, sram_lut_bytes=4, requires_aot=True, supports_had_passthrough=True),
    AtomKind.ZERO: CodecStructure(0.0, 1, 1, unpack_ops_by_operand=((HwOperand.I8, 0.0), (HwOperand.BF16, 0.0))),
}

INT8_SCALE_LAYOUTS = {
    ScaleFmt.PER_ROW_FP32: (0, ExecCodomain.F32, 4),
    ScaleFmt.BLK64_FP16: (64, ExecCodomain.F16, 2),
    ScaleFmt.BLK128_FP16: (128, ExecCodomain.F16, 2),
    ScaleFmt.BLK64_FP32: (64, ExecCodomain.F32, 4),
    ScaleFmt.BLK128_FP32: (128, ExecCodomain.F32, 4),
    ScaleFmt.BLK512_FP16: (512, ExecCodomain.F16, 2),
    ScaleFmt.BLK512_FP32: (512, ExecCodomain.F32, 4),
}


@dataclass(frozen=True)
class CodecAtom(_MicroIRMixin):
    kind: AtomKind; bpe: float
    is_orthogonal_friendly: bool = True; rounding: RoundingMode = RoundingMode.RTN; is_adjoint: bool = False
    scale_fmt: ScaleFmt | None = None
    def __post_init__(self) -> None:
        if self.scale_fmt is not None and (self.kind not in (AtomKind.INT8, AtomKind.FP16, AtomKind.INT4, AtomKind.INT2) or self.scale_fmt not in INT8_SCALE_LAYOUTS):
            raise ValueError("Explicit scale formats on CodecAtom require a supported block layout")
    def label(self) -> str:
        scale = self.scale_fmt
        suffix = ""
        if scale is not None:
            block, dtype, _ = INT8_SCALE_LAYOUTS[scale]
            suffix = (f"_bk{block}" + ("_f32" if dtype == ExecCodomain.F32 else "")) if block else "_row"
        return f"{self.kind.value}{suffix}{'/ldlq' if self.rounding == RoundingMode.LDLQ_HESSIAN else ''}{'^T' if self.is_adjoint else ''}"
    def with_rounding(self, mode: RoundingMode) -> CodecAtom: return replace(self, rounding=mode)
    def codec_structure(self) -> CodecStructure:
        structure = _ATOM_STRUCTURES.get(self.kind, CodecStructure(self.bpe, 64, 64, unpack_ops_by_operand=((HwOperand.BF16, 1.0),)))
        if self.scale_fmt is None:
            return structure
        block, _, _ = INT8_SCALE_LAYOUTS[self.scale_fmt]
        return replace(structure, bpe_payload=effective_bpe(self), block_elems=block or structure.block_elems)
    def supported_hw_operands(self) -> tuple[HwOperand, ...]: return self.codec_structure().supported_operands()
    def best_hw_operand(self, node: NodeArch) -> HwOperand:
        return best if (best := node.best_mma_operand(self.supported_hw_operands())) is not None else (HwOperand.BF16 if node.supports_mma(HwOperand.BF16) else HwOperand.F32)

def _atom_from_spec(kind: AtomKind) -> CodecAtom:
    sp = ATOM_SPEC_BY_NAME[kind.value]
    return CodecAtom(kind, sp.nominal_bpe, sp.is_orthogonal_friendly)

ATOM_FP16 = _atom_from_spec(AtomKind.FP16)
ATOM_INT2 = _atom_from_spec(AtomKind.INT2)
ATOM_WIRE_BF16 = _atom_from_spec(AtomKind.BF16)
ATOM_FP32 = _atom_from_spec(AtomKind.FP32)
ATOM_INT8 = _atom_from_spec(AtomKind.INT8)
ATOM_INT6 = _atom_from_spec(AtomKind.INT6)
ATOM_INT4 = _atom_from_spec(AtomKind.INT4)
ATOM_INT4_ASYM = _atom_from_spec(AtomKind.INT4_ASYM)
ATOM_LUT4_16 = _atom_from_spec(AtomKind.LUT4_16)
ATOM_RVQ_27B = _atom_from_spec(AtomKind.RVQ_27B)
ATOM_FP8_E4M3 = _atom_from_spec(AtomKind.FP8_E4M3)
ATOM_FP4_E2M1 = _atom_from_spec(AtomKind.FP4_E2M1)
ATOM_ZERO = _atom_from_spec(AtomKind.ZERO)

@dataclass(frozen=True)
class StreamLutCode(_MicroIRMixin):
    bits_per_index: int = 2; group_dim: int = 1; stages: int = 1; codebook_codomain: ExecCodomain = ExecCodomain.I8
    dyadic_default: bool = True; lattice_coset: str | None = None; entropy_wrap: str | None = None
    block_size: int = 64; scale_fmt: ScaleFmt = ScaleFmt.PER_ROW_FP32; is_adjoint: bool = False
    def __post_init__(self) -> None:
        if self.bits_per_index not in (1, 2, 3, 4, 6) or self.group_dim not in (1, 2, 4, 8, 16, 32, 64) or not (1 <= self.stages <= 4):
            raise ValueError(f"Invalid StreamLutCode geometry: {self}")
        if self.codebook_codomain not in (ExecCodomain.I8, ExecCodomain.F32) or self.lattice_coset not in (None, "e8", "d8", "d4") or self.entropy_wrap not in (None, "mealy_rans", "rans"):
            raise ValueError(f"Invalid StreamLutCode options: {self}")
    @property
    def native_i8_lookup(self) -> bool:
        return (self.group_dim == 1 and self.bits_per_index in (2, 4) and self.codebook_codomain == ExecCodomain.I8
                and not self.lattice_coset and not self.entropy_wrap and self.scale_fmt == ScaleFmt.BLK64_FP16
                and self.block_size == INT8_SCALE_LAYOUTS[self.scale_fmt][0])

    @property
    def lut_entries(self) -> int: return 1 << int(self.bits_per_index)
    @property
    def effective_rate_bpe(self) -> float:
        raw = (float(self.bits_per_index * self.stages) / float(self.group_dim)) * (0.85 if self.entropy_wrap == "mealy_rans" else (0.90 if self.entropy_wrap == "rans" else 1.0))
        scale_bpe = 0.0 if self.scale_fmt in (ScaleFmt.NONE, ScaleFmt.PER_ROW_FP32) else ((16.0 * float(self.stages)) / max(1, self.block_size))
        coset_bpe = (1.0 / float(max(8, self.group_dim))) if self.lattice_coset in ("e8", "d8") else ((1.0 / float(max(4, self.group_dim))) if self.lattice_coset == "d4" else 0.0)
        return raw + scale_bpe + coset_bpe
    def supported_hw_operands(self) -> tuple[HwOperand, ...]: return (HwOperand.I8, HwOperand.BF16, HwOperand.F16) if self.codebook_codomain == ExecCodomain.I8 else (HwOperand.BF16, HwOperand.F16)
    def best_hw_operand(self, node: NodeArch) -> HwOperand:
        if self.codebook_codomain == ExecCodomain.I8 and node.supports_mma(HwOperand.I8): return HwOperand.I8
        return best if (best := node.best_mma_operand(self.supported_hw_operands())) is not None else (HwOperand.BF16 if node.supports_mma(HwOperand.BF16) else HwOperand.F32)
    def codec_structure(self) -> CodecStructure:
        ui8 = 1.2 + 0.35 * float(self.stages) + (0.8 if self.entropy_wrap else 0.0)
        lut_b = self.lut_entries * self.group_dim * self.stages * (1 if self.codebook_codomain == ExecCodomain.I8 else 4)
        is_online_dyadic = bool(self.dyadic_default) and int(self.group_dim) == 1 and self.lattice_coset is None and self.entropy_wrap is None
        pk_ops = (1.5 * float(self.bits_per_index) + 2.0) * float(self.stages) if is_online_dyadic else 14000.0
        return CodecStructure(self.effective_rate_bpe, self.block_size, self.block_size, 0.0, ((HwOperand.I8, ui8), (HwOperand.BF16, ui8 + 2.0), (HwOperand.F16, ui8 + 2.0)), pk_ops, 0.0, max(4, lut_b), not is_online_dyadic, True)
    def label(self) -> str:
        return f"stream_lut{self.bits_per_index}b{f'x{self.stages}' if self.stages > 1 else ''}{f'v{self.group_dim}' if self.group_dim > 1 else ''}_{self.codebook_codomain}{f'+{self.lattice_coset}' if self.lattice_coset else ''}{f'+{self.entropy_wrap}' if self.entropy_wrap else ''}{'^T' if self.is_adjoint else ''}"

@dataclass(frozen=True)
class LogRangeCode(_MicroIRMixin):
    """Minimum-bitrate relative-MSE log2-domain scalar quantizer for multiplicative 1D operands (norms, gauges, scales)."""
    bits: int = 8; block_size: int = 64; signed: bool = False; meta_bits_per_block: float = 32.0; is_adjoint: bool = False
    def __post_init__(self) -> None:
        if int(self.bits) < 3 or int(self.bits) > 12:
            raise ValueError(f"LogRangeCode bits must be in [3, 12], got {self.bits}")
        if int(self.block_size) < 0:
            raise ValueError(f"LogRangeCode block_size must be >= 0, got {self.block_size}")
    @property
    def mag_bits(self) -> int: return int(self.bits) - (1 if self.signed else 0)
    @property
    def effective_rate_bpe(self) -> float:
        meta = (float(self.meta_bits_per_block) / float(self.block_size)) if int(self.block_size) > 0 else 0.0
        return float(self.bits) + meta
    def analytical_rel_mse(self, log2_span: float) -> float:
        levels = max(1.0, float((1 << max(1, self.mag_bits)) - 2))
        step = max(0.0, float(log2_span)) / levels
        return (math.log(2.0) ** 2 / 12.0) * (step * step)
    def codec_structure(self) -> CodecStructure:
        return CodecStructure(self.effective_rate_bpe, max(1, int(self.block_size) or 1), 1, unpack_ops_by_operand=((HwOperand.F32, 3.0), (HwOperand.F16, 3.0), (HwOperand.BF16, 3.0)), pack_ops_per_elem=4.0, requires_aot=False)
    def label(self) -> str: return self.wire_tag()

    def wire_tag(self) -> str:
        blk = f"_g{self.block_size}" if int(self.block_size) > 0 else ""
        sgn = "s" if self.signed else "u"
        return f"{sgn}log{self.bits}{blk}{'^T' if self.is_adjoint else ''}"

@dataclass(frozen=True)
class DiagonalGauge(_MicroIRMixin):
    inner: CodecExpr; alpha: float = 0.5; folded_into_norm: bool = True
    norm_codec: CodecExpr | None = None; fused_inline: bool = True
    def children(self) -> tuple[CodecExpr, ...]: return (self.inner,)
    def label(self) -> str:
        if self.folded_into_norm: return f"DiagFold({self.inner.label()})"
        nc = f"+{self.norm_codec.label()}" if self.norm_codec is not None else ""
        return f"DiagScale({self.inner.label()}{nc})"

@dataclass(frozen=True)
class OrthoWrap(_MicroIRMixin):
    basis: OrthoBasis; inner: CodecExpr; is_transposed: bool = False
    def children(self) -> tuple[CodecExpr, ...]: return (self.inner,)
    def label(self) -> str: return self.inner.label() if self.basis == IDENTITY_BASIS else f"FWHT64{'^T' if self.is_transposed else ''}({self.inner.label()})"

@dataclass(frozen=True)
class SparseOutlierSplit(_MicroIRMixin):
    k_outliers: int; block_size: int; outlier: CodecExpr; bulk: CodecExpr; meta_bits_per_block: float | None = None
    def children(self) -> tuple[CodecExpr, ...]: return (self.outlier, self.bulk)
    @property
    def native_i8_bulk(self) -> bool:
        return (self.k_outliers > 0 and self.outlier == ATOM_FP32 and isinstance(self.bulk, CodecAtom)
                and self.bulk.kind in (AtomKind.INT2, AtomKind.INT4, AtomKind.INT8)
                and self.bulk.scale_fmt == ScaleFmt.BLK64_FP16 and self.block_size == INT8_SCALE_LAYOUTS[self.bulk.scale_fmt][0])

    @property
    def effective_meta_bits_per_block(self) -> float:
        if self.meta_bits_per_block is not None: return float(self.meta_bits_per_block)
        vb = 32.0 if (isinstance(self.outlier, CodecAtom) and self.outlier.kind == AtomKind.FP32) else (8.0 if (isinstance(self.outlier, CodecAtom) and self.outlier.kind in (AtomKind.INT8, AtomKind.FP8_E4M3)) else 16.0)
        return float(max(0, self.k_outliers)) * (8.0 + vb)
    def label(self) -> str: return f"SparseTop{self.k_outliers}[{self.outlier.label()}+{self.bulk.label()}]"

@dataclass(frozen=True)
class BlockStratum:
    name: str; width: int; codec: CodecExpr

@lru_cache(maxsize=128)
def _checked_k_permutation(perm: tuple[int, ...], width: int) -> tuple[int, ...]:
    if perm and (len(perm) != width or set(perm) != set(range(width))):
        raise ValueError(f"BlockSplitSum requires a permutation of all {width} K coordinates")
    return perm


@dataclass(frozen=True)
class BlockSplitSum(_MicroIRMixin):
    strata: tuple[BlockStratum, ...]; perm_indices: tuple[int, ...] = (); k_total: int = 0; is_adjoint: bool = False
    tail_to_k: bool = False
    def k_permutation(self, width: int) -> tuple[int, ...]:
        return _checked_k_permutation(self.perm_indices, width)
    def children(self) -> tuple[CodecExpr, ...]: return tuple(s.codec for s in self.strata)
    def label(self) -> str: return f"BlockSplit{'^T' if self.is_adjoint else ''}(" + " + ".join(f"{s.name}:{s.width}@{s.codec.label()}" for s in self.strata if s.width > 0) + ")"

@dataclass(frozen=True)
class SubspaceSplitSum(_MicroIRMixin):
    rank_r: int; k_total: int; subspace: CodecExpr; complement: CodecExpr; is_adjoint: bool = False; n_total: int = 0
    def children(self) -> tuple[CodecExpr, ...]: return (self.subspace, self.complement)
    def label(self) -> str: return f"Subspace{'^T' if self.is_adjoint else ''}(r={self.rank_r}@{self.subspace.label()} + {self.complement.label()})"

@dataclass(frozen=True)
class ResidualCode(_MicroIRMixin):
    base: CodecExpr; residual: CodecExpr; rank_r: int = 0; n_total: int = 0; k_total: int = 0; mmse_gauge: bool = True; is_adjoint: bool = False
    def __post_init__(self) -> None:
        if self.is_bilinear_i8_mr:
            mr = self.residual
            max_code = ATOM_SPEC_BY_NAME[AtomKind.INT8.value].quant_max_level
            for count, base, qmax in ((mr.row_pack, mr.base_a, mr.q_a_max), (mr.col_pack, mr.base_w, mr.q_w_max)):
                if qmax < 1 or (count > 1 and base < 2 * qmax + 1) or qmax * sum(base**lane for lane in range(count)) > max_code:
                    raise ValueError(f"Residual mixed-radix digits do not fit INT8: count={count}, base={base}, qmax={qmax}")
            if self.base.scale_fmt is None:
                object.__setattr__(self, "base", replace(self.base, scale_fmt=ScaleFmt.BLK64_FP16))
    def children(self) -> tuple[CodecExpr, ...]: return (self.base, self.residual)
    @property
    def is_bilinear_i8_mr(self) -> bool:
        return (
            self.rank_r == 0 and isinstance(self.base, CodecAtom) and self.base.kind is AtomKind.INT8
            and isinstance(self.residual, MixedRadixPack) and self.residual.carry_free_mma
        )
    @property
    def is_bilinear_i8(self) -> bool:
        if self.is_bilinear_i8_mr:
            return True
        return self.rank_r == 0 and isinstance(self.base, CodecAtom) and self.base.kind is AtomKind.INT8 and all(
            isinstance(part, CodecAtom) and part.kind in (AtomKind.INT8, AtomKind.INT4, AtomKind.INT2) and part.scale_fmt is not None
            for part in (self.base, self.residual)
        ) and INT8_SCALE_LAYOUTS[self.base.scale_fmt][0] == INT8_SCALE_LAYOUTS[self.residual.scale_fmt][0]
    @property
    def packed_residual_bits(self) -> int:
        if self.is_bilinear_i8 and isinstance(self.residual, CodecAtom):
            return ATOM_SPEC_BY_NAME[self.residual.kind.value].bitwidth
        return 8
    @property
    def bilinear_residual_codec(self) -> CodecExpr:
        if not self.is_bilinear_i8 or self.is_bilinear_i8_mr or self.residual.kind != AtomKind.INT8:
            return self.residual
        block = INT8_SCALE_LAYOUTS[self.residual.scale_fmt][0]
        scale = next(fmt for fmt, (bk, dtype, _) in INT8_SCALE_LAYOUTS.items() if bk == block and dtype == ExecCodomain.F32)
        return replace(self.residual, scale_fmt=scale)
    def label(self) -> str:
        rhs = f"LR[r={self.rank_r}@{self.residual.label()}]" if self.rank_r > 0 else self.residual.label()
        return f"{'MMSE.' if self.mmse_gauge else ''}Residual{'^T' if self.is_adjoint else ''}({self.base.label()} + {rhs})"

@dataclass(frozen=True)
class RecurrentCarryCodec(_MicroIRMixin):
    base: CodecExpr; carry: CodecExpr; decay_aware: bool = True; block_size: int = 64; is_adjoint: bool = False
    def children(self) -> tuple[CodecExpr, ...]: return (self.base, self.carry)
    def label(self) -> str: return f"{'DecaySD' if self.decay_aware else 'SD'}{'^T' if self.is_adjoint else ''}({self.base.label()} x carry:{self.carry.label()})"

@dataclass(frozen=True)
class KVCacheCodec(_MicroIRMixin):
    hot: CodecExpr; cold: CodecExpr; hot_window: int = 128; max_seq_len: int = 4096; key_value_tied: bool = False
    preserve_sink: int = 4; kv_mode: str = "standard"; kv_storage_factor: float | None = None
    window_len: int = 0; basis_hoisted_qk: bool = True; is_adjoint: bool = False
    def children(self) -> tuple[CodecExpr, ...]: return (self.hot, self.cold)
    @property
    def effective_seq_len(self) -> int: return min(max(1, int(self.max_seq_len)), int(self.window_len)) if self.window_len > 0 else max(1, int(self.max_seq_len))
    @property
    def effective_storage_factor(self) -> float: return max(0.0, float(self.kv_storage_factor)) if self.kv_storage_factor is not None else (0.5 if (self.key_value_tied or self.kv_mode == "tied_kv") else 1.0)
    @property
    def hot_fraction(self) -> float: return min(1.0, float(self.hot_window + self.preserve_sink) / float(self.effective_seq_len))
    def label(self) -> str:
        tag = f"MLA[{self.effective_storage_factor:.3f}x]" if self.kv_mode == "mla_latent" else ("K=V" if self.key_value_tied or self.kv_mode == "tied_kv" else "KV")
        return f"{tag}{'^T' if self.is_adjoint else ''}(hot[{self.hot_window}]:{self.hot.label()}|cold:{self.cold.label()})"

class HomomorphismClass(str, Enum):
    EXACT = "exact"
    FRAME_EQUIVARIANT = "frame_equivariant"
    DECODE_ONLY = "decode_only"


@dataclass(frozen=True)
class RadixSpec:
    """Carry-free Kronecker polynomial / mixed-radix packing law (signed or Grassmann unsigned intra-block)."""
    row_pack: int = 1; col_pack: int = 1; base_a: int = 1; base_w: int = 2
    q_a_max: int = 1; q_w_max: int = 1; k_window: int = 64
    hw_a_bits: int = 8; hw_w_bits: int = 8; acc_bits: int = 32; active_fraction: float = 1.0
    unsigned_intra_block: bool = False; phase_bits: int = 1

    @property
    def packing(self) -> tuple[int, int]: return self.row_pack, self.col_pack
    @property
    def pack_mode(self) -> str: return f"{int(self.row_pack)}x{int(self.col_pack)}"
    @property
    def horner_extract_ops(self) -> int: return max(0, int(self.row_pack) * int(self.col_pack) - 1) * 2

    def transpose(self) -> RadixSpec:
        return replace(self, row_pack=self.col_pack, col_pack=self.row_pack, base_a=self.base_w, base_w=self.base_a,
                       q_a_max=self.q_w_max, q_w_max=self.q_a_max, hw_a_bits=self.hw_w_bits, hw_w_bits=self.hw_a_bits)

    def sorted_product_weights(self) -> tuple[int, ...]:
        return tuple(sorted(int(self.base_a) ** u * int(self.base_w) ** v for u in range(int(self.row_pack)) for v in range(int(self.col_pack))))

    def max_proven_k_window(self, *, centered: bool = False) -> int:
        """Bound both packed accumulation and recovery of each lower polynomial sum."""
        weights = self.sorted_product_weights()
        product = self.q_a_max * self.q_w_max
        factor = 1 if self.unsigned_intra_block and not centered else 2
        if (min(self.q_a_max, self.q_w_max) < 1 or not weights or weights[0] != 1
                or len(set(weights)) != len(weights)):
            return 0
        for bits, pack, base, limit in (
            (self.hw_a_bits, self.row_pack, self.base_a, self.q_a_max),
            (self.hw_w_bits, self.col_pack, self.base_w, self.q_w_max),
        ):
            if (pack < 1 or base < 1 or (pack > 1 and base <= factor * limit)
                    or limit * sum(base**i for i in range(pack)) > (1 << (bits - 1)) - 1):
                return 0
        window = ((1 << (self.acc_bits - 1)) - 1) // (product * sum(weights))
        lower = weights[0]
        for place in weights[1:]:
            window = min(window, (place - 1) // (factor * product * lower))
            lower += place
        return window

    def proven_k_window(self, *, centered: bool = True) -> int:
        window = self.max_proven_k_window(centered=centered)
        if window < 1:
            raise ValueError(f"Packed product has no carry-free reduction window: {self}")
        return min(window, self.k_window) if self.k_window else window


def _radix_operands(bits: int, q_max: int | None, pack: int | None, factor: int):
    capacity = (1 << (bits - 1)) - 1
    for digit in (range(1, capacity + 1) if q_max is None else (q_max,)):
        if not 1 <= digit <= capacity:
            continue
        if pack in (None, 1):
            yield 1, 1, digit
        minimum = factor * digit + 1
        count = 2
        while digit * sum(minimum**lane for lane in range(count)) <= capacity:
            if pack is None or count == pack:
                for base in range(minimum, capacity // digit):
                    if digit * sum(base**lane for lane in range(count)) > capacity:
                        break
                    yield count, base, digit
            count += 1


def synthesize_radix_configs(
    *, q_a_max: int | None = None, q_w_max: int | None = None, hw_a_bits: int = 8, hw_w_bits: int = 8,
    acc_bits: int = 32, k_windows: Sequence[int] = (16, 32, 64), active_fraction: float = 1.0,
    unsigned_intra_block: bool = False, phase_bits: int = 1, pack: tuple[int, int] | None = None,
) -> tuple[RadixSpec, ...]:
    return _synthesize_radix_configs(q_a_max, q_w_max, hw_a_bits, hw_w_bits, acc_bits,
                                     tuple(k_windows), active_fraction, unsigned_intra_block, phase_bits, pack)


@cache
def _synthesize_radix_configs(q_a_max, q_w_max, hw_a_bits, hw_w_bits, acc_bits, k_windows,
                              active_fraction, unsigned_intra_block, phase_bits, pack):
    factor = 1 if unsigned_intra_block else 2
    ra_req, rw_req = pack or (None, None)
    ws = tuple(_radix_operands(hw_w_bits, q_w_max, rw_req, factor))
    out: list[RadixSpec] = []
    for ra, ba, qa in _radix_operands(hw_a_bits, q_a_max, ra_req, factor):
        for rw, bw, qw in ws:
            if ra * rw == 1 or min((ba if ra > 1 else bw), (bw if rw > 1 else ba)) <= factor * qa * qw:
                continue
            spec = RadixSpec(ra, rw, ba, bw, qa, qw, 0, hw_a_bits, hw_w_bits, acc_bits,
                             active_fraction, unsigned_intra_block, phase_bits)
            limit = spec.max_proven_k_window()
            if limit:
                out.extend(replace(spec, k_window=window) for window in
                           sorted({min(kw, limit) for kw in k_windows if kw > 0}))
    if not out:
        raise ValueError(f"No carry-free radix configuration for packing {pack}, digits {(q_a_max, q_w_max)} "
                         f"and hardware widths {(hw_a_bits, hw_w_bits, acc_bits)}")
    return tuple(out)


def _radix_codec(inner: CodecExpr, spec: RadixSpec) -> MixedRadixPack:
    return MixedRadixPack(
        inner, spec.row_pack, spec.col_pack, spec.base_a, spec.base_w, spec.k_window,
        spec.active_fraction, q_a_max=spec.q_a_max, q_w_max=spec.q_w_max, hw_a_bits=spec.hw_a_bits,
        hw_w_bits=spec.hw_w_bits, acc_bits=spec.acc_bits, unsigned_intra_block=spec.unsigned_intra_block,
        phase_bits=spec.phase_bits,
    )


def synthesize_dense_radix_configs(
    *, container_bits: Sequence[int] = (8, 16, 32), max_lanes: int = 8,
    min_efficiency: float | None = None, include_heterogeneous: bool = True,
) -> tuple[MixedRadixPack, ...]:
    """Synthesize dense non-power-of-2 integer-base and heterogeneous mixed-radix storage packings ``prod(B_i) <= 2^C``."""
    out: list[MixedRadixPack] = []
    seen_b: set[tuple[int, int, tuple[int, ...]]] = set()
    # 1. Homogeneous maximal non-power-of-2 integer bases B = floor(2^(C/P))
    digit_limit = (1 << (ATOM_SPEC_BY_NAME[AtomKind.INT8.value].bitwidth - 1)) - 1
    for c_bits in container_bits:
        cb = int(c_bits)
        cap = 1 << cb
        for p in range(2, int(max_lanes) + 1):
            b_max = int(cap ** (1.0 / float(p)))
            while (b_max + 1) ** p <= cap:
                b_max += 1
            while b_max ** p > cap:
                b_max -= 1
            if b_max < 3:
                continue
            b_max = min(b_max, 2 * digit_limit + 1)
            for b_cand in sorted({b_max, b_max - (1 if (b_max % 2 == 0 and b_max > 3) else 0)}):
                if b_cand < 3 or (b_cand & (b_cand - 1)) == 0:
                    continue
                bpe_p = float(cb) / float(p)
                eff = math.log2(float(b_cand)) / bpe_p
                if min_efficiency is not None and eff < min_efficiency:
                    continue
                key = (cb, p, (b_cand,) * p)
                if key in seen_b:
                    continue
                seen_b.add(key)
                qw = max(1, (b_cand - 1) // 2)
                mr = MixedRadixPack(
                    ATOM_INT8, row_pack=1, col_pack=p, base_a=1, base_w=b_cand, k_window=0,
                    active_fraction=1.0, q_a_max=127, q_w_max=qw, hw_a_bits=8, hw_w_bits=cb,
                    carry_free_mma=False, lane_radices=(), scale_fmt=ScaleFmt.BLK64_FP16,
                )
                out.append(mr)
    # 2. Heterogeneous mixed-radix lane tuples (B_0, ..., B_{P-1}) with prod(B_i) <= 2^C for skewed-variance lanes
    if include_heterogeneous:
        for cb, radices in (
            (8, (3, 3, 7)),
            (8, (4, 4, 8)),
            (8, (3, 5, 17)),
            (8, (5, 7, 7)),
            (8, (3, 3, 5, 5)),
            (16, (5, 7, 9, 13, 15)),
            (16, (9, 13, 19, 29)),
            (16, (15, 25, 173)),
        ):
            prod_r = 1
            for r_v in radices:
                prod_r *= int(r_v)
            if (cb in container_bits and len(radices) <= max_lanes and prod_r <= (1 << cb)
                    and (min_efficiency is None or math.log2(prod_r) / cb >= min_efficiency)):
                p = len(radices)
                qw_max = max(1, (max(radices) - 1) // 2)
                out.append(MixedRadixPack(
                    ATOM_INT8, row_pack=1, col_pack=p, base_a=1, base_w=max(radices), k_window=0,
                    active_fraction=1.0, q_a_max=127, q_w_max=qw_max, hw_a_bits=8, hw_w_bits=cb,
                    carry_free_mma=False, lane_radices=radices, scale_fmt=ScaleFmt.BLK64_FP16,
                ))
    return tuple(out)


@dataclass(frozen=True)
class MixedRadixPack(_MicroIRMixin):
    inner: CodecExpr; row_pack: int = 1; col_pack: int = 2; base_a: int = 1; base_w: int = 64
    k_window: int = 64; active_fraction: float = 1.0; is_adjoint: bool = False
    q_a_max: int = 1; q_w_max: int = 1; hw_a_bits: int = 8; hw_w_bits: int = 8; acc_bits: int = 32
    carry_free_mma: bool = True; lane_radices: tuple[int, ...] = (); scale_fmt: ScaleFmt = ScaleFmt.PER_ROW_FP32
    unsigned_intra_block: bool = False; phase_bits: int = 1; storage_packing: str = "direct"
    def children(self) -> tuple[CodecExpr, ...]: return (self.inner,)
    def __post_init__(self) -> None:
        if int(self.row_pack) < 1 or int(self.col_pack) < 1 or int(self.base_a) < 1 or int(self.base_w) < (2 if self.col_pack > 1 else 1):
            raise ValueError(f"Invalid MixedRadixPack geometry: {self}")
        if int(self.k_window) < 0 or not (0.0 < float(self.active_fraction) <= 1.0):
            raise ValueError(f"Invalid MixedRadixPack parameters: {self}")
        if self.lane_radices and len(self.lane_radices) != int(self.col_pack):
            raise ValueError(f"lane_radices length {len(self.lane_radices)} != col_pack {self.col_pack}")
        if int(self.phase_bits) not in (1, 2, 3, 4):
            raise ValueError(f"MixedRadixPack phase_bits must be in {{1,2,3,4}}, got {self.phase_bits}")
        if self.storage_packing not in ("direct", "trit5", "tq1_0", "swar_tans", "bitplane2"):
            raise ValueError(f"MixedRadixPack storage_packing must be 'direct', 'trit5', 'tq1_0', 'swar_tans', or 'bitplane2', got {self.storage_packing!r}")
        if self.storage_packing in ("trit5", "tq1_0", "swar_tans", "bitplane2"):
            if not self.carry_free_mma or int(self.col_pack) != 2 or int(self.q_w_max) != 1:
                raise ValueError(f"SWAR storage_packing={self.storage_packing!r} requires carry_free_mma=True, col_pack=2, q_w_max=1; got {self}")
            if int(self.base_w) < 3 or int(self.base_w) > 64:
                raise ValueError(f"SWAR storage_packing={self.storage_packing!r} requires 3 <= base_w <= 64, got base_w={self.base_w}")
    @property
    def effective_radices(self) -> tuple[int, ...]:
        if self.lane_radices:
            return tuple(int(r) for r in self.lane_radices)
        if not self.carry_free_mma:
            b_eff = int(self.base_w)
        else:
            b_eff = max(2, int(self.q_w_max) + 1) if self.unsigned_intra_block else max(3, 2 * int(self.q_w_max) + 1)
        return (b_eff,) * int(self.col_pack)
    @property
    def radix_spec(self) -> RadixSpec:
        return RadixSpec(self.row_pack, self.col_pack, self.base_a, self.base_w, self.q_a_max, self.q_w_max, self.k_window, self.hw_a_bits, self.hw_w_bits, self.acc_bits, self.active_fraction, self.unsigned_intra_block, self.phase_bits)
    @property
    def digit_bits(self) -> float:
        rads = self.effective_radices
        return sum(math.log2(float(max(2, r))) for r in rads) / float(len(rads))
    @property
    def macs_per_hw_op(self) -> float: return float(int(self.row_pack) * int(self.col_pack)) if self.carry_free_mma else 1.0
    @property
    def packing(self) -> tuple[int, int]: return self.row_pack, self.col_pack
    @property
    def pack_mode(self) -> str: return f"{int(self.row_pack)}x{int(self.col_pack)}"
    @property
    def acc_guard_k(self) -> int: return self.radix_spec.proven_k_window() if self.carry_free_mma else 0
    def label(self) -> str:
        if not self.carry_free_mma:
            rtag = "x".join(str(r) for r in self.lane_radices) if self.lane_radices else f"B{self.base_w}^{self.col_pack}"
            return f"RadixPack[{rtag}/u{self.hw_w_bits}]{'^T' if self.is_adjoint else ''}({self.inner.label()})"
        af_s = f",af={self.active_fraction:.2f}" if self.active_fraction < 0.999 else ""
        ph_s = f",p{self.phase_bits}" if int(self.phase_bits) > 1 else ""
        pfx = "UMixedRadix" if self.unsigned_intra_block else "MixedRadix"
        scale = f",bk={INT8_SCALE_LAYOUTS[self.scale_fmt][0]}" if self.scale_fmt == ScaleFmt.BLK64_FP32 else ""
        sp_s = f",{self.storage_packing}" if self.storage_packing != "direct" else ""
        return f"{pfx}[{self.row_pack}x{self.col_pack},b=({self.base_a},{self.base_w}),q=({self.q_a_max},{self.q_w_max}),kw={self.k_window}{af_s}{ph_s}{scale}{sp_s}]{'^T' if self.is_adjoint else ''}({self.inner.label()})"


@dataclass(frozen=True)
class OzakiLayout:
    moduli: tuple[int, ...]
    phase_bits: int
    channels: int
    width: int
    block: int
    peak: int
    affine: bool

    @property
    def lattice_rel_mse_bound(self):
        # Centering is an orthogonal projection. At least one lane hits the
        # peak exactly and all other rounding errors are <= peak_value/(2Q).
        return min(1.0, (self.channels*self.block-1) / (4*self.peak**2)) if self.peak else math.inf

    def lattice_image(self, lanes) -> LatticeImage:
        return LatticeImage.quantize(lanes, self)

    @property
    def payload_bytes(self):
        return len(self.moduli) * self.channels * self.width

    @property
    def scale_elements(self):
        return ozaki_scale_stride(self.affine) * (self.width // self.block)

    @property
    def row_bits(self) -> int:
        return 8*self.payload_bytes + 32*self.scale_elements

    @cached_property
    def modulus_plans(self):
        return build_ozaki_modulus_plans(self.moduli, phase_bits=self.phase_bits,
                                         active_channels=self.channels, k_dim=self.block)


@cache
def _ozaki_default_moduli(phase_bits: int, count: int) -> tuple[int, ...]:
    return select_ozaki_moduli(mantissa_bits=0, phase_bits=phase_bits, num_moduli=count)


@dataclass(frozen=True)
class OzakiCrtCode(_MicroIRMixin):
    """Grassmann phase-block-scaled Ozaki-III / Ozaki-IIIC CRT codec over R_p = Z[X]/(X^{2^{p-1}} + 1)."""
    moduli: tuple[int, ...] = (251, 243, 241, 239)
    phase_bits: int = 1
    mantissa_bits: int = 12
    unsigned_intra_block: bool = True
    block_size: int = 256
    elem_bits: int = 8
    scale_fmt: ScaleFmt = ScaleFmt.BLK64_FP16
    is_adjoint: bool = False
    is_complex: bool = False

    def __post_init__(self) -> None:
        if not self.moduli or any(int(m) < 3 or int(m) > 256 for m in self.moduli):
            raise ValueError(f"OzakiCrtCode moduli must be non-empty in [3, 256], got {self.moduli}")
        if int(self.phase_bits) not in (1, 2, 3, 4):
            raise ValueError(f"OzakiCrtCode phase_bits must be in {{1,2,3,4}}, got {self.phase_bits}")
        for i in range(len(self.moduli)):
            for j in range(i + 1, len(self.moduli)):
                if math.gcd(int(self.moduli[i]), int(self.moduli[j])) != 1:
                    raise ValueError(f"OzakiCrtCode moduli must be pairwise coprime: {self.moduli}")
        if int(self.phase_bits) >= 2:
            for m in self.moduli:
                primitive_phase_root(int(m), int(self.phase_bits))

    @property
    def num_moduli(self) -> int: return len(self.moduli)
    @property
    def phase_channels(self) -> int: return 1 << max(0, int(self.phase_bits) - 1)
    @property
    def active_phase_channels(self) -> int: return self.phase_channels if self.is_complex else 1
    @property
    def total_slices(self) -> int: return self.num_moduli * self.active_phase_channels
    @property
    def crt_product_bits(self) -> float: return sum(math.log2(float(m)) for m in self.moduli)
    def layout(self, scalar_width: int) -> OzakiLayout:
        channels = self.active_phase_channels
        width = (scalar_width + channels - 1) // channels
        block = ozaki_effective_block_size(width, self.block_size)
        peak = ozaki_safe_mantissa_qmax(math.prod(self.moduli), block, self.mantissa_bits, channels)
        return OzakiLayout(self.moduli, self.phase_bits, channels, width, block, peak,
                           self.unsigned_intra_block and channels == 1)

    @property
    def effective_mantissa_bits(self) -> float:
        return math.log2(self.layout((self.block_size or 4096) * self.active_phase_channels).peak + 1)

    @property
    def effective_rate_bpe(self) -> float:
        if self.block_size <= 0:
            return float(self.elem_bits * self.num_moduli)
        width = self.block_size * self.active_phase_channels
        return self.layout(width).row_bits / width

    @property
    def phase_roots(self) -> tuple[int, ...]:
        return tuple(primitive_phase_root(int(m), int(self.phase_bits)) for m in self.moduli)

    def codec_structure(self) -> CodecStructure:
        sl = float(max(1, self.total_slices))
        return CodecStructure(
            self.effective_rate_bpe, max(1, int(self.block_size)), max(1, int(self.block_size)),
            unpack_ops_by_operand=((HwOperand.I8, 0.0), (HwOperand.BF16, 1.5)),
            pack_ops_per_elem=1.5 * sl, supports_had_passthrough=False, requires_aot=False,
            macs_per_hw_op=1.0 / sl,
        )

    def label(self) -> str: return self.wire_tag()

    def wire_tag(self) -> str:
        c_tag = "c" if int(self.phase_bits) >= 2 else ""
        u_tag = "u" if self.unsigned_intra_block else "s"
        geometry = f"_bk{self.block_size}" if self.block_size else "_row"
        support = "_complex" if self.is_complex else ""
        residues = "" if self.moduli == _ozaki_default_moduli(self.phase_bits, len(self.moduli)) else "_mods" + "x".join(map(str, self.moduli))
        return f"ozaki3{c_tag}_{u_tag}p{self.phase_bits}_m{len(self.moduli)}_b{self.mantissa_bits}{geometry}{support}{residues}{'^T' if self.is_adjoint else ''}"


CodecExpr = (
    CodecAtom | StreamLutCode | LogRangeCode | MixedRadixPack | OzakiCrtCode | DiagonalGauge | OrthoWrap | SparseOutlierSplit
    | BlockSplitSum | SubspaceSplitSum | ResidualCode | RecurrentCarryCodec | KVCacheCodec
)

def _iter_codec_children(core: CodecExpr) -> tuple[CodecExpr, ...]:
    """Return all structural child ``CodecExpr`` nodes of a composite codec."""
    if isinstance(core, (OrthoWrap, DiagonalGauge)):
        return (core.inner,)
    if isinstance(core, SparseOutlierSplit):
        return (core.bulk, core.outlier)
    if isinstance(core, BlockSplitSum):
        active = tuple(s.codec for s in core.strata if int(s.width) > 0)
        return active if active else tuple(s.codec for s in core.strata)
    if isinstance(core, SubspaceSplitSum):
        return (core.complement, core.subspace)
    if isinstance(core, ResidualCode):
        return (core.base, core.residual)
    if isinstance(core, RecurrentCarryCodec):
        return (core.base, core.carry)
    if isinstance(core, KVCacheCodec):
        return (core.hot, core.cold)
    return ()


def _iter_codec_leaves(expr: CodecExpr) -> tuple[CodecExpr, ...]:
    """Recursively collect every leaf ``CodecExpr`` across arbitrary composite nesting (cycle-safe)."""
    out: list[CodecExpr] = []
    stack: list[tuple[CodecExpr, frozenset[int]]] = [(expr, frozenset())]
    while stack:
        cur, ancestors = stack.pop()
        cid = id(cur)
        if cid in ancestors:
            continue
        next_anc = ancestors | {cid}
        children = _iter_codec_children(cur)
        if not children:
            out.append(cur)
        else:
            for ch in reversed(children):
                stack.append((ch, next_anc))
    return tuple(out)


def _sub_codec(core: CodecExpr, *, widest_stratum: bool = True) -> CodecExpr | None:
    if isinstance(core, (OrthoWrap, DiagonalGauge)): return core.inner
    if isinstance(core, SparseOutlierSplit): return core.bulk
    if isinstance(core, BlockSplitSum) and core.strata:
        if widest_stratum:
            active = [s for s in core.strata if int(s.width) > 0]
            return (max(active, key=lambda s: int(s.width)) if active else core.strata[0]).codec
        return core.strata[0].codec
    if isinstance(core, SubspaceSplitSum): return core.complement
    if isinstance(core, (ResidualCode, RecurrentCarryCodec)): return core.base
    return core.hot if isinstance(core, KVCacheCodec) else None


def _is_zero_leaf(lf: CodecExpr) -> bool:
    return lf == ATOM_ZERO or (isinstance(lf, CodecAtom) and lf.kind == AtomKind.ZERO)


def primary_codec_leaf(expr: CodecExpr) -> CodecExpr:
    """Recursively descend through arbitrary composite nesting to the primary live leaf codec."""
    seen_ids: set[int] = {id(expr)}
    cur = expr.unwrap_transforms().core
    seen_ids.add(id(cur))
    while (sub := _sub_codec(cur, widest_stratum=True)) is not None:
        if id(sub) in seen_ids:
            break
        seen_ids.add(id(sub))
        nxt = sub.unwrap_transforms().core
        if nxt is not sub and id(nxt) in seen_ids:
            break
        seen_ids.add(id(nxt))
        cur = nxt
    if _is_zero_leaf(cur) or _iter_codec_children(cur):
        live = next((lf for lf in _iter_codec_leaves(expr) if not _is_zero_leaf(lf)), None)
        if live is not None:
            return live
    return cur

@dataclass(frozen=True)
class UnwrappedCodecExpr:
    core: CodecExpr; gauges: tuple[DiagonalGauge, ...]; ortho_bases: tuple[OrthoBasis, ...]
    ortho_wraps: tuple[OrthoWrap, ...]; outer_to_inner: tuple[DiagonalGauge | OrthoWrap, ...]

def unwrap_codec_transforms(expr: CodecExpr) -> UnwrappedCodecExpr:
    gauges: list[DiagonalGauge] = []; bases: list[OrthoBasis] = []; wraps: list[OrthoWrap] = []; seq: list[DiagonalGauge | OrthoWrap] = []
    cur: CodecExpr = expr
    seen: set[int] = set()
    while isinstance(cur, (DiagonalGauge, OrthoWrap)):
        cid = id(cur)
        if cid in seen:
            break
        seen.add(cid)
        seq.append(cur)
        if isinstance(cur, DiagonalGauge): gauges.append(cur)
        else: wraps.append(cur); bases.append(cur.basis)
        cur = cur.inner
    return UnwrappedCodecExpr(cur, tuple(gauges), tuple(bases), tuple(wraps), tuple(seq))

def resolve_k_axis_block_split_strata(expr: CodecExpr, k_dim: int) -> tuple[tuple[int, int, CodecExpr], ...] | None:
    """Resolve a K-axis direct sum, or a legacy repeated 64-lane block template."""
    k_i = int(k_dim)
    unw = unwrap_codec_transforms(expr)
    if any(not g.folded_into_norm for g in unw.gauges) or not isinstance(unw.core, BlockSplitSum) or any((not b.is_hadamard) or int(b.block_size) != 64 for b in unw.ortho_bases):
        return None
    split = unw.core
    active, nb = [s for s in split.strata if int(s.width) > 0], k_i // 64
    tot_w = sum(int(s.width) for s in active)
    if split.tail_to_k:
        head = [int(s.width) for s in active[:-1]]
        tail = k_i - sum(head)
        if tail <= 0:
            raise ValueError(f"BlockSplitSum prefix of {sum(head)} lanes leaves no tail at K={k_i}")
        widths = head + [tail]
    elif split.perm_indices:
        perm = split.k_permutation(k_i)
        if tot_w != k_i:
            raise ValueError(f"Permuted BlockSplitSum covers {tot_w} lanes at K={k_i}")
        if len(active) == 1 and perm == tuple(range(k_i)):
            return None
        widths = [int(s.width) for s in active]
    elif tot_w == k_i and k_i > 64 and len(active) > 1:
        widths = [int(s.width) for s in active]
    else:
        if k_i < 128 or (k_i % 64) != 0 or len(active) < 2 or nb < len(active): return None
        blks = [max(1, int(round(nb * float(s.width) / float(tot_w)))) for s in active]
        if (diff := nb - sum(blks)) != 0:
            idx_adj = max(range(len(blks)), key=lambda i: blks[i])
            if blks[idx_adj] + diff >= 1: blks[idx_adj] += diff
            else:
                for i in range(len(blks) - 1, -1, -1):
                    take = min(blks[i] - 1, -diff) if diff < 0 else diff
                    blks[i] += take if diff > 0 else -take; diff += -take if diff > 0 else take
                    if diff == 0: break
        if sum(blks) != nb or any(b < 1 for b in blks): return None
        # Refuse K-axis block rounding when coarse K would distort stratum fractions beyond 3%
        # OR distort effective rate beyond 0.25 bpe (e.g. high-rate Ozaki + low-rate INT4 strata).
        if any(abs((float(b) / float(nb)) - (float(s.width) / float(tot_w))) > 0.03125 for b, s in zip(blks, active)):
            return None
        model_bpe = sum((float(s.width) / float(tot_w)) * float(effective_bpe(s.codec)) for s in active)
        realized_bpe = sum((float(b) / float(nb)) * float(effective_bpe(s.codec)) for b, s in zip(blks, active))
        if abs(realized_bpe - model_bpe) > 0.25:
            return None
        widths = [b * 64 for b in blks]
    res: list[tuple[int, int, CodecExpr]] = []; pos = 0
    for s, w_s in zip(active, widths):
        c = s.codec
        for ow in reversed(unw.ortho_wraps): c = OrthoWrap(ow.basis, c)
        res.append((pos, w_s, c)); pos += w_s
    return tuple(res)


# 4. Compositional Catamorphisms (BPE, Bulk BPE, Operator Moments, Latency)
@dataclass(frozen=True)
class OperatorMoments:
    bpe: float; bias_rms: float; variance_eps: float; cross_layer_rho: float; lyapunov_shift: float; snr_db: float
    def rel_mse(self, *, depth_L: int = 1) -> float:
        return float(max(0.0, self.bias_rms * self.bias_rms * max(1.0, self.cross_layer_rho * float(max(1, int(depth_L)))) + self.variance_eps))
    def lyapunov_stable(self, max_shift: float = 0.015) -> bool: return self.lyapunov_shift <= float(max_shift)

@cache
def _contraction_block_alignment(codec: CodecExpr, k: int, block: int) -> int:
    from .codec_micro_ir import lower_codec_to_transducer

    return math.lcm(block, *(s.scale_block_k for s in lower_codec_to_transducer(codec, k).strata
                             if s.scale_block_k))


@dataclass(frozen=True)
class RadixMeasurement:
    base: int
    block_scaled: bool


@dataclass(frozen=True)
class RadixResidualMeasurement:
    base: RadixMeasurement
    residual: RadixMeasurement


MeasurementSubject = CodecExpr | RadixMeasurement | RadixResidualMeasurement


@dataclass(frozen=True)
class MeasurementKey:
    codec: MeasurementSubject
    rotated: bool = False
    folded: bool | None = None


@dataclass(frozen=True)
class OutputRowSupport:
    n: int
    active_n_rows: tuple[int, ...]

    @property
    def n_active(self) -> int:
        return len(self.active_n_rows)


@dataclass(frozen=True)
class TensorMoments:
    raw_bulk_peak_to_rms2: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    raw_topk_energy_frac: tuple[float, float, float, float] = (0.0, 1.0 / 64.0, 2.0 / 64.0, 3.0 / 64.0)
    rot_bulk_peak_to_rms2: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    rot_topk_energy_frac: tuple[float, float, float, float] = (0.0, 1.0 / 64.0, 2.0 / 64.0, 3.0 / 64.0)
    is_measured: bool = False
    fold_distortion_ratio_raw: float = 1.0
    fold_distortion_ratio_rot: float = 1.0
    rot_vs_raw_mse_ratio_unfolded: float = 1.0
    rot_vs_raw_mse_ratio_folded: float = 1.0
    norm_dynamic_range: float = 1.0
    norm_log2_span_global: float = 0.0
    norm_log2_span_blk64: float = 0.0
    norm_has_neg: bool = False
    measured_codec_mse: tuple[tuple[MeasurementKey, float], ...] = ()
    subspace_energy_fracs: tuple[tuple[int, float], ...] = ()
    residual_subspace_energy_fracs: tuple[tuple[int, float], ...] = ()
    act_active_fraction: float = 1.0
    block_size: int = 64
    block_energy_fracs: tuple[float, ...] = ()
    measured_block_codec_mse: tuple[tuple[MeasurementKey, tuple[float, ...]], ...] = ()
    channel_product_energy: tuple[float, ...] = ()
    contraction_permutation: tuple[int, ...] = ()
    signal_energy: float = 0.0
    measured_contraction_mse: tuple[tuple[CodecExpr, float], ...] = ()
    measured_contraction_block_mse: tuple[tuple[CodecExpr, tuple[float, ...]], ...] = ()
    unrepresentable_scale_codecs: frozenset[CodecExpr] = frozenset()
    measure_contraction_split: Callable[[tuple[tuple[int, int, CodecExpr], ...]], float] | None = field(
        default=None, repr=False, compare=False,
    )

    cancelling_zero_subsets: Callable[[float], tuple[tuple[int, ...], ...]] | None = field(default=None, repr=False, compare=False)
    contraction_certificate_floor: Callable | None = field(default=None, repr=False, compare=False)
    plan_contraction_splits: Callable[[Iterable[tuple[BlockStratum, ...]]], None] | None = field(
        default=None, repr=False, compare=False,
    )
    deferred_contraction_mse: tuple[tuple[CodecExpr, Callable[[], float]], ...] = field(
        default=(), repr=False, compare=False,
    )

    row_omission_bounds: tuple[float, ...] = field(default=(), repr=False, compare=False)

    def output_row_support_frontier(self, mse: float, limit: float) -> Iterable[tuple[OutputRowSupport | None, float]]:
        """Keep the dense interface and the least-error support at each smaller size."""
        yield None, mse
        n = len(self.row_omission_bounds)
        ordered = sorted(range(n), key=self.row_omission_bounds.__getitem__)
        omitted = set()
        for rank, row in enumerate(ordered, 1):
            cost = self.row_omission_bounds[row]
            mse = math.nextafter(mse + cost, math.inf) if cost else mse
            if mse > limit or rank == n:
                break
            omitted.add(row)
            if self.row_omission_bounds[ordered[rank]]:
                yield OutputRowSupport(n, tuple(i for i in range(n) if i not in omitted)), mse

    contraction_source_bytes: int = 2
    contraction_strata: tuple[CodecExpr, ...] = ()
    coprocessor_mse: Callable | None = field(default=None, repr=False, compare=False)
    unresolved_signal: bool = False
    contraction_uniform_interval: Callable | None = field(default=None, repr=False, compare=False)
    contraction_norm_interval: Callable | None = field(default=None, repr=False, compare=False)
    contraction_blocks: Callable[[CodecExpr], tuple[float, ...]] | None = field(default=None, repr=False, compare=False)

    @staticmethod
    def output_codec_mse(codec: CodecExpr) -> float:
        atom = unwrap_codec_transforms(codec).core
        if not isinstance(atom, CodecAtom) or not (bits := ATOM_SPEC_BY_NAME[atom.kind.value].mantissa_bits):
            raise ValueError(f"No floating-point rounding law for {codec.label()}")
        # (2^(-2m) / 12) * integral(1/x^3, 1, 2) / log(2).
        return math.ldexp(1 / (32 * math.log(2)), -2 * bits)

    @cached_property
    def _contraction_frontiers(self) -> dict:
        return {}

    def covers_contraction(self, codec: CodecExpr) -> bool:
        core = unwrap_codec_transforms(codec).core
        if isinstance(core, BlockSplitSum):
            width = len(self.channel_product_energy)
            measured = self.contraction_strata or dict(self.measured_contraction_block_mse)
            intervals = resolve_k_axis_block_split_strata(codec, width)
            return codec == core and core.k_permutation(width) == self.contraction_permutation and bool(intervals) and all(
                sub in measured and start % (alignment := _contraction_block_alignment(sub, width, self.block_size)) == 0
                and (length % alignment == 0 or start + length == width)
                for start, length, sub in intervals
            )
        return codec in dict(self.measured_contraction_mse) or codec in dict(self.deferred_contraction_mse)

    @property
    def has_block_mse(self) -> bool:
        return bool(self.measured_block_codec_mse and self.block_energy_fracs)
    def lookup_block_mse(self, key: MeasurementKey) -> tuple[float, ...] | None:
        for k, v in self.measured_block_codec_mse:
            if k == key: return v
        return None
    def slice_for_blocks(self, block_indices: Sequence[int]) -> TensorMoments:
        if not self.has_block_mse or not block_indices:
            return self
        nb = len(self.block_energy_fracs)
        valid = [int(b) for b in block_indices if 0 <= int(b) < nb]
        if not valid:
            return self
        weights = [max(0.0, float(self.block_energy_fracs[b])) for b in valid]
        w_tot = sum(weights)
        norm_w = [1.0 / float(len(valid))] * len(valid) if w_tot <= 1e-24 else [w / w_tot for w in weights]
        blk_map: dict[MeasurementKey, float] = {}
        for k, arr in self.measured_block_codec_mse:
            if len(arr) >= nb:
                blk_map[k] = sum(norm_w[i] * float(arr[b]) for i, b in enumerate(valid))
        merged = tuple((k, blk_map.get(k, v)) for k, v in self.measured_codec_mse)
        seen = {k for k, _ in self.measured_codec_mse}
        extra = tuple((k, v) for k, v in blk_map.items() if k not in seen)
        return replace(self, measured_codec_mse=merged + extra, block_energy_fracs=(), measured_block_codec_mse=())
    def lookup(self, *, rotated: bool, k_outliers: int) -> tuple[float, float]:
        peaks = self.rot_bulk_peak_to_rms2 if rotated else self.raw_bulk_peak_to_rms2
        efracs = self.rot_topk_energy_frac if rotated else self.raw_topk_energy_frac
        k = max(0, int(k_outliers))
        return (peaks[k], efracs[k]) if k <= 2 else ((0.5 * (peaks[2] + peaks[3]), 0.5 * (efracs[2] + efracs[3])) if k == 3 else (peaks[3], efracs[3]))
    def lookup_measured_mse(self, key: MeasurementKey) -> float | None:
        for k, v in self.measured_codec_mse:
            if k == key: return float(v)
        c = key.codec
        if isinstance(c, ResidualCode) and not c.rank_r and isinstance(c.base, MixedRadixPack) and isinstance(c.residual, MixedRadixPack):
            if all(x.carry_free_mma and not x.unsigned_intra_block and x.scale_fmt == ScaleFmt.PER_ROW_FP32
                   for x in (c.base, c.residual)):
                pair = RadixResidualMeasurement(RadixMeasurement(2*c.base.q_w_max + 1, False),
                                               RadixMeasurement(2*c.residual.q_w_max + 1, False))
                return self.lookup_measured_mse(replace(key, codec=pair))
        return None
    def lookup_radix_mse(self, base_b: int, *, rotated: bool, block_scaled: bool) -> float | None:
        exact = self.lookup_measured_mse(MeasurementKey(RadixMeasurement(base_b, block_scaled), rotated))
        if exact is not None:
            return exact
        pts: list[tuple[int, float]] = []
        for k, v in self.measured_codec_mse:
            if (isinstance(k.codec, RadixMeasurement) and k.codec.block_scaled == block_scaled
                    and k.rotated == rotated and k.folded is None):
                pts.append((k.codec.base, max(1e-18, float(v))))
        if not pts:
            return None
        pts.sort()
        b = int(base_b)
        if b <= pts[0][0]:
            b0, m0 = pts[0]
            return min(1.0, m0 * (float(b0) / float(max(2, b))) ** 2)
        if b >= pts[-1][0]:
            b1, m1 = pts[-1]
            return max(1e-12, m1 * (float(b1) / float(b)) ** 2)
        lb = math.log2(float(b))
        for i in range(len(pts) - 1):
            b0, m0 = pts[i]
            b1, m1 = pts[i + 1]
            if b0 <= b <= b1:
                t = (lb - math.log2(float(b0))) / max(1e-9, math.log2(float(b1)) - math.log2(float(b0)))
                return math.exp(math.log(m0) * (1.0 - t) + math.log(m1) * t)
        return None
    def subspace_energy(self, rank_r: int, *, residual: bool = False) -> float | None:
        tbl = self.residual_subspace_energy_fracs if residual else self.subspace_energy_fracs
        if not tbl or int(rank_r) <= 0:
            return None
        r = int(rank_r)
        pts = sorted((int(k), max(0.0, min(1.0, float(v)))) for k, v in tbl if int(k) > 0)
        if not pts:
            return None
        for rk, ev in pts:
            if rk == r:
                return ev
        prev_r, prev_e = 0, 0.0
        for rk, ev in pts:
            if r < rk:
                t = float(r - prev_r) / float(max(1, rk - prev_r))
                return max(0.0, min(1.0, prev_e + t * (ev - prev_e)))
            prev_r, prev_e = rk, ev
        return pts[-1][1]

def _stratum_compact_block_bits(expr: CodecExpr, w_s: int) -> float:
    """Exact packed payload + per-stratum metadata bits for one ``w_s``-lane intra-block ``BlockSplitSum`` stratum."""
    core = unwrap_codec_transforms(expr).core
    if isinstance(core, CodecAtom):
        ak = core.kind
        if ak is AtomKind.ZERO: return 0.0
        if ak is AtomKind.FP32: return float(w_s * 32)
        if ak in (AtomKind.FP16, AtomKind.INT2) or core.scale_fmt is not None: return w_s * _bpe_of(core, False, w_s)
        if ak is AtomKind.BF16: return float(w_s * 16)
        if ak is AtomKind.INT8:
            return float(w_s) * _bpe_of(core, False, w_s) if core.scale_fmt is not None else float(w_s * 8 + 16)
        if ak is AtomKind.INT6: return float(((w_s * 6 + 7) // 8) * 8 + 16)
        if ak is AtomKind.INT4: return float(((w_s * 4 + 7) // 8) * 8 + 16)
        if ak is AtomKind.INT4_ASYM: return float(((w_s * 4 + 7) // 8) * 8 + 32)
        if ak is AtomKind.FP4_E2M1: return float(((w_s * 4 + 7) // 8) * 8 + ((w_s + 15) // 16) * 8)
        if ak is AtomKind.FP8_E4M3: return float(w_s * 8 + ((w_s + 31) // 32) * 8)
        return float(w_s) * core.bpe
    if isinstance(core, StreamLutCode):
        pay = ((w_s * int(core.bits_per_index) + 7) // 8) * 8 * int(core.stages)
        meta = 16 * core.stages if core.scale_fmt == ScaleFmt.BLK64_FP16 else 0
        return float(pay + meta)
    if isinstance(core, OzakiCrtCode):
        return float(core.layout(w_s).row_bits)
    return float(w_s) * _bpe_of(expr, False)


def _bpe_of(expr: CodecExpr, bulk: bool, width: int | None = None, rows: int | None = None) -> float:
    if isinstance(expr, CodecAtom):
        if expr.scale_fmt is None:
            return expr.bpe
        block, _, nbytes = INT8_SCALE_LAYOUTS[expr.scale_fmt]
        scale_bpe = (8 * nbytes * math.ceil(width / (block or width)) / width) if width else (8 * nbytes / block if block else 0.0)
        bits = ATOM_SPEC_BY_NAME[expr.kind.value].bitwidth
        if width and rows and not bulk:
            data = align_up_bytes(rows * math.ceil(width * bits / 8))
            scales = align_up_bytes(rows * math.ceil(width / (block or width)) * nbytes)
            return 8 * (data + scales) / (rows * width)
        return (8 * math.ceil(width * bits / 8) / width if width else bits) + scale_bpe
    if isinstance(expr, OzakiCrtCode):
        return _stratum_compact_block_bits(expr, width) / width if width else expr.effective_rate_bpe
    if isinstance(expr, StreamLutCode) and expr.native_i8_lookup and rows and width and not bulk:
        data = align_up_bytes(rows * math.ceil(width * expr.bits_per_index / 8))
        scales = align_up_bytes(rows * math.ceil(width / expr.block_size) * INT8_SCALE_LAYOUTS[expr.scale_fmt][2])
        return 8 * expr.stages * (data + scales + align_up_bytes(expr.lut_entries)) / (rows * width)
    if isinstance(expr, (StreamLutCode, LogRangeCode)): return expr.effective_rate_bpe
    if isinstance(expr, MixedRadixPack):
        if expr.storage_packing != "direct":
            if expr.storage_packing in ("trit5", "tq1_0"):
                data_bpe = (13.0 * 8.0 / 64.0) if (not width or (width % 64) == 0) else (8.0 * math.ceil(width / 5) / width)
            elif expr.storage_packing == "swar_tans":
                data_bpe = 1.75
            elif expr.storage_packing == "bitplane2":
                data_bpe = 2.0
            else:
                raise NotImplementedError(f"TODO: MixedRadixPack storage_packing={expr.storage_packing!r} bpe accounting")
            if width and expr.carry_free_mma:
                block = INT8_SCALE_LAYOUTS[expr.scale_fmt][0] if expr.scale_fmt == ScaleFmt.BLK64_FP32 else width
                scale_bits = 32.0 * (1 + int(expr.unsigned_intra_block)) * math.ceil(width / block)
                return data_bpe + (0.0 if bulk else scale_bits / width)
            scale_bpe = 0.0 if (bulk or expr.scale_fmt in (ScaleFmt.NONE, ScaleFmt.PER_ROW_FP32)) else (16.0 / 64.0)
            return data_bpe + scale_bpe
        if width and expr.carry_free_mma:
            if rows:
                data_bpe = 8.0 * math.ceil(rows / expr.col_pack) / rows
            else:
                data_bpe = 8.0 / expr.col_pack
            block = INT8_SCALE_LAYOUTS[expr.scale_fmt][0] if expr.scale_fmt == ScaleFmt.BLK64_FP32 else width
            scale_bits = 32.0 * (1 + int(expr.unsigned_intra_block)) * math.ceil(width / block)
            return data_bpe + (0.0 if bulk else scale_bits / width)
        scale_bpe = 0.0 if (bulk or expr.scale_fmt in (ScaleFmt.NONE, ScaleFmt.PER_ROW_FP32)) else (16.0 / 64.0)
        return ((float(expr.hw_w_bits) / float(expr.col_pack)) + scale_bpe) if expr.col_pack > 1 else (_bpe_of(expr.inner, bulk) + scale_bpe)
    if isinstance(expr, (DiagonalGauge, OrthoWrap)): return _bpe_of(expr.inner, bulk, width, rows)
    if isinstance(expr, SparseOutlierSplit):
        base = _bpe_of(expr.bulk, bulk, width, rows)
        if bulk:
            return base
        if rows and width and expr.native_i8_bulk:
            count = rows * math.ceil(width / expr.block_size) * expr.k_outliers
            return base + 8 * (align_up_bytes(count) + align_up_bytes(count * 4)) / (rows * width)
        return base + expr.effective_meta_bits_per_block / max(1, expr.block_size)
    if isinstance(expr, BlockSplitSum):
        active = [s for s in expr.strata if s.width > 0]
        if not active: return 0.0
        if bulk:
            return _bpe_of(max(active, key=lambda s: s.width).codec, True)
        tot_w = sum(int(s.width) for s in active)
        resolved_width = width or expr.k_total or tot_w
        intervals = resolve_k_axis_block_split_strata(expr, resolved_width)
        if intervals is not None:
            perm = expr.k_permutation(resolved_width)
            perm_bpe = 32.0 / rows if rows and perm and perm != tuple(range(resolved_width)) else 0.0
            return sum(kl * _bpe_of(sc, False, kl, rows) for _, kl, sc in intervals) / resolved_width + perm_bpe
        if len(active) > 1 and tot_w <= 64:
            return sum(_stratum_compact_block_bits(s.codec, int(s.width)) for s in active) / float(tot_w)
        return sum(s.width * _bpe_of(s.codec, False) for s in active) / float(tot_w)
    if isinstance(expr, SubspaceSplitSum):
        if bulk: return _bpe_of(expr.complement, True)
        if expr.k_total <= 0: return 0.0
        b_sub, b_comp = _bpe_of(expr.subspace, False), _bpe_of(expr.complement, False)
        f_lr = (float(expr.rank_r * (expr.n_total + expr.k_total)) / float(expr.n_total * expr.k_total)) if expr.n_total > 0 else min(1.0, 2.0 * float(expr.rank_r) / float(expr.k_total))
        return b_comp + f_lr * b_sub
    if isinstance(expr, ResidualCode):
        if expr.is_bilinear_i8_mr:
            k = width or expr.k_total or None
            bits = _bpe_of(expr.base, bulk, k, rows)
            if bulk:
                return bits
            block = INT8_SCALE_LAYOUTS[expr.base.scale_fmt][0]
            scale = (32.0 * math.ceil(k / (block or k)) / k) if k else (32.0 / block if block else 0.0)
            rp, cp = expr.residual.row_pack, expr.residual.col_pack
            data = sum(8.0 * (math.ceil(rows / p) / rows if rows else 1.0 / p) for p in (rp, cp))
            gain = 32.0 / (rows * k) if expr.mmse_gauge and rows and k else 0.0
            return bits + data + 2 * scale + gain
        k = width or expr.k_total or None
        b0 = _bpe_of(expr.base, bulk, k, rows)
        if bulk: return b0
        br = _bpe_of(expr.bilinear_residual_codec, False, k, rows)
        return b0 + (float(expr.rank_r * (expr.n_total + expr.k_total)) / float(expr.n_total * expr.k_total)) * br if (expr.rank_r > 0 and expr.n_total > 0 and expr.k_total > 0) else b0 + br
    if isinstance(expr, RecurrentCarryCodec): return _bpe_of(expr.base, bulk) + (0.0 if bulk else _bpe_of(expr.carry, False))
    if isinstance(expr, KVCacheCodec):
        if bulk: return _bpe_of(expr.cold, True)
        hf = expr.hot_fraction
        return (hf * _bpe_of(expr.hot, False) + (1.0 - hf) * _bpe_of(expr.cold, False)) * expr.effective_storage_factor
    raise TypeError(f"Unsupported CodecExpr: {type(expr)}")

def effective_bpe(expr: CodecExpr, *, k_dim: int | None = None, rows: int | None = None) -> float:
    return _bpe_of(expr, False, k_dim, rows)
def bulk_bpe_of(expr: CodecExpr) -> float: return _bpe_of(expr, True)

def digit_mse(radices, *, span, block_scaled, rotated, moments, scale_bits):
    # ||x||∞² ≤ ||x||₂². Half-step error ≤ peak (1+u)/(radix-1).
    # An even alphabet has no zero digit. A shared lane bound uses max, not mean.
    def lane(radix):
        if moments is not None and moments.is_measured:
            key = MeasurementKey(RadixMeasurement(radix, block_scaled), rotated)
            if (value := moments.lookup_measured_mse(key)) is not None:
                return value
        u = 2.0 ** -scale_bits
        error = max(u, (1 + u) / (radix - 1))
        bound = span * error**2
        return min(1.0, bound) if radix % 2 else bound
    return max(map(lane, set(radices)))


def _scaled_integer_mse_bound(
    atom: CodecAtom, k_dim: int | None, tensor_moments: TensorMoments | None, *, rotated: bool,
    k_outliers: int, residual_qmax: int | None = None, coarse_qmax: int | None = None,
) -> float:
    block, dtype, _ = INT8_SCALE_LAYOUTS[atom.scale_fmt]
    span = min(block, k_dim) if block and k_dim else (block or k_dim)
    peak_ratio = float(span) if span else 1.0
    if tensor_moments is not None and tensor_moments.is_measured and block == tensor_moments.block_size:
        peak_ratio = tensor_moments.lookup(rotated=rotated, k_outliers=k_outliers)[0]
    scale_error = 2.0 ** (-11 if dtype == ExecCodomain.F16 else -24)
    qmax = ATOM_SPEC_BY_NAME[atom.kind.value].quant_max_level
    peak_error = (1 + scale_error) / (2 * (coarse_qmax or qmax))
    if residual_qmax is None and coarse_qmax is None:
        peak_error += scale_error
    elif residual_qmax is not None:
        peak_error /= 2 * residual_qmax + 1
    return peak_ratio * peak_error**2


def _leaf_moments(expr: CodecExpr, *, tensor_moments: TensorMoments | None = None, inside_basis: bool = False, inside_sparse_k: int = 0, partner_bases: Sequence[OrthoBasis] | None = None, k_dim: int | None = None) -> tuple[float, float, float, float]:
    def _tm(rot: bool, sk: int) -> float:
        if tensor_moments is None: return 1.0
        pr2, et = tensor_moments.lookup(rotated=rot, k_outliers=sk)
        pr2_ref = max(1.0, tensor_moments.lookup(rotated=rot, k_outliers=0)[0])
        return max(0.15, (pr2 / pr2_ref) * (1.0 - et))
    if isinstance(expr, CodecAtom):
        if expr.kind is AtomKind.ZERO:
            return (0.0, 0.0, 0.0, 0.0)
        if tensor_moments is not None and tensor_moments.is_measured:
            mk = MeasurementKey(expr, inside_basis)
            if (mm := tensor_moments.lookup_measured_mse(mk)) is not None:
                return (0.0, mm, 0.0, 0.0)
        sp = ATOM_SPEC_BY_NAME[expr.kind.value]
        if sp.mantissa_bits > 0:
            u = 2.0 ** (-(int(sp.mantissa_bits) + 1))
            return (0.0, (u * u) / 3.0, 0.0, 0.0)
        if expr.scale_fmt is not None:
            eps = _scaled_integer_mse_bound(expr, k_dim, tensor_moments, rotated=inside_basis, k_outliers=inside_sparse_k)
            return (0.0, eps, 0.0, 0.0)
        q_lvl = max(1.0, float(sp.quant_max_level))
        eps = min(1.0, _tm(inside_basis, inside_sparse_k) / (4.0 * q_lvl * q_lvl))
        return (0.0, eps, 0.0, 0.0)
    if isinstance(expr, StreamLutCode):
        if tensor_moments is not None and tensor_moments.is_measured:
            mk = MeasurementKey(expr, inside_basis)
            if (mm := tensor_moments.lookup_measured_mse(mk)) is not None:
                return (0.0, mm, 0.0, 0.0)
        if expr.scale_fmt == ScaleFmt.NONE:
            return (0.0, 1.0, 0.0, 0.0)
        if expr.native_i8_lookup and not inside_basis:
            levels = STREAM_I8_LEVELS[expr.bits_per_index]
            gap = max(b - a for a, b in zip(levels, levels[1:]))
            radius = (1 + 2**-11) * gap / (levels[-1] - levels[0])
            return (0.0, expr.block_size * radius ** (2 * expr.stages), 0.0, 0.0)
        scale_mult = 1.0 if expr.scale_fmt == ScaleFmt.BLK64_FP16 else (1.25 if inside_basis else 2.5)
        if expr.group_dim == 1 and expr.bits_per_index in (1, 2, 3, 4, 6):
            base_mse = {1: 0.3634, 2: 0.1175, 3: 0.0345, 4: 0.0095, 6: 0.0007}[expr.bits_per_index]
            eps = min(1.0, (base_mse ** expr.stages) * scale_mult * _tm(inside_basis, inside_sparse_k))
            return (0.0, eps, 0.0, 0.0)
        rate = max(0.5, float(expr.bits_per_index * expr.stages) / float(max(1, int(expr.group_dim))))
        q_lvl = max(0.5, 0.5 * ((2.0 ** rate) - 1.0))
        eps = min(1.0, scale_mult * _tm(inside_basis, inside_sparse_k) / (4.0 * q_lvl * q_lvl))
        return (0.0, eps, 0.0, 0.0)
    if isinstance(expr, LogRangeCode):
        if tensor_moments is not None and tensor_moments.is_measured:
            if (mm := tensor_moments.lookup_measured_mse(MeasurementKey(expr))) is not None:
                return (0.0, mm, 0.0, 0.0)
            span = tensor_moments.norm_log2_span_blk64 if (int(expr.block_size) > 0 and tensor_moments.norm_log2_span_blk64 > 0.0) else tensor_moments.norm_log2_span_global
            if span <= 0.0: span = math.log2(max(1.0, float(tensor_moments.norm_dynamic_range)))
            eff_code = replace(expr, signed=bool(expr.signed or tensor_moments.norm_has_neg))
            return (0.0, eff_code.analytical_rel_mse(span), 0.0, 0.0)
        return (0.0, expr.analytical_rel_mse(8.0), 0.0, 0.0)
    if isinstance(expr, OzakiCrtCode):
        width = k_dim or expr.block_size * expr.active_phase_channels
        eps = expr.layout(width).lattice_rel_mse_bound if width > 0 else 1.0
        return (0.0, eps, 0.0, 0.0)
    if isinstance(expr, MixedRadixPack):
        if tensor_moments is not None and tensor_moments.is_measured:
            if (mm := tensor_moments.lookup_measured_mse(MeasurementKey(expr, inside_basis))) is not None:
                return (0.0, mm, 0.0, 0.0)
        block = not expr.carry_free_mma or expr.scale_fmt == ScaleFmt.BLK64_FP32
        radices = expr.effective_radices if not expr.carry_free_mma else (2 * expr.q_w_max + 1,)
        if not expr.carry_free_mma and inside_basis and (tensor_moments is None or not tensor_moments.is_measured):
            if expr.scale_fmt == ScaleFmt.NONE:
                return (0.0, 1.0, 0.0, 0.0)
            scale_mult = 1.0 if expr.scale_fmt == ScaleFmt.BLK64_FP16 else 1.25
            lane_mse = sum(min(1.0, 0.1902 if r == 3 else (2.0 / float(max(2, r) ** 2))) for r in radices) / float(len(radices))
            return (0.0, min(1.0, lane_mse * scale_mult * _tm(inside_basis, inside_sparse_k)), 0.0, 0.0)
        span = 64 if block else k_dim
        eps = digit_mse(radices, span=span or math.inf, block_scaled=block, rotated=inside_basis,
                        moments=tensor_moments, scale_bits=24 if expr.carry_free_mma else 11)
        return (0.0, eps, 0.0, 0.0)
    if isinstance(expr, DiagonalGauge):
        unw_in = unwrap_codec_transforms(expr.inner)
        in_rot = inside_basis or any(b != IDENTITY_BASIS for b in unw_in.ortho_bases)
        if tensor_moments is not None and tensor_moments.is_measured:
            mm = tensor_moments.lookup_measured_mse(MeasurementKey(unw_in.core, in_rot, expr.folded_into_norm))
            if mm is not None:
                if not expr.folded_into_norm and expr.norm_codec is not None:
                    bn, en, rn, ln = _leaf_moments(expr.norm_codec, tensor_moments=tensor_moments)
                    return (bn, mm + en, rn, ln)
                return (0.0, mm, 0.0, 0.0)
        b, e, r, l = _leaf_moments(expr.inner, tensor_moments=tensor_moments, inside_basis=inside_basis, inside_sparse_k=inside_sparse_k, partner_bases=partner_bases, k_dim=k_dim)
        if expr.folded_into_norm:
            if tensor_moments is not None and tensor_moments.is_measured:
                fr = max(0.25, float(tensor_moments.fold_distortion_ratio_rot if in_rot else tensor_moments.fold_distortion_ratio_raw))
                sf = math.sqrt(fr)
                return (b * sf, e * fr, r, l * sf)
            return (b, e, r, l)
        if expr.norm_codec is not None:
            bn, en, rn, ln = _leaf_moments(expr.norm_codec, tensor_moments=tensor_moments)
            return (math.hypot(b, bn), e + en, max(r, rn), l + ln)
        return (b, e, r, l)
    if isinstance(expr, OrthoWrap):
        rot = expr.basis != IDENTITY_BASIS
        b, e, r, l = _leaf_moments(expr.inner, tensor_moments=tensor_moments, inside_basis=rot, inside_sparse_k=inside_sparse_k, partner_bases=partner_bases, k_dim=k_dim)
        if tensor_moments is not None and tensor_moments.is_measured:
            if rot:
                in_c = expr.inner
                already_rot_meas = tensor_moments.lookup_measured_mse(MeasurementKey(in_c, True)) is not None
                if isinstance(in_c, MixedRadixPack):
                    block = not in_c.carry_free_mma and in_c.scale_fmt == ScaleFmt.BLK64_FP16
                    already_rot_meas |= all(tensor_moments.lookup_radix_mse(radix, rotated=True, block_scaled=block)
                                            is not None for radix in in_c.effective_radices)
                ratio = 1.0 if already_rot_meas else max(0.10, float(tensor_moments.rot_vs_raw_mse_ratio_unfolded))
                eff_r = verify_antithetic_pair_correlation(expr.basis, partner_bases, base_rho=r) if (expr.basis.kind == OrthoKind.RADEMACHER_FWHT and partner_bases) else r
                return (b * math.sqrt(ratio), e * ratio, eff_r, l * math.sqrt(ratio))
            return (b, e, r, l)
        eff_r = verify_antithetic_pair_correlation(expr.basis, partner_bases, base_rho=r) if (rot and expr.basis.kind == OrthoKind.RADEMACHER_FWHT and partner_bases) else r
        return (b, e, eff_r, l)
    if isinstance(expr, SparseOutlierSplit):
        k_o = max(0, int(expr.k_outliers))
        if tensor_moments is not None and tensor_moments.is_measured and k_o > 0:
            if (mm := tensor_moments.lookup_measured_mse(MeasurementKey(expr, inside_basis))) is not None:
                return (math.sqrt(mm) * 0.10, mm, 0.06, 0.03 * math.sqrt(mm))
        bo, eo, ro, lo = _leaf_moments(expr.outlier)
        bb, eb, rb, lb = _leaf_moments(expr.bulk, tensor_moments=tensor_moments, inside_basis=inside_basis, inside_sparse_k=expr.k_outliers, partner_bases=partner_bases)
        if tensor_moments is not None:
            _, et = tensor_moments.lookup(rotated=inside_basis, k_outliers=k_o)
            cut = max(0.10, 1.0 - et)
            return (bb * cut + et * bo, eb * (1.0 - et) + et * eo, min(rb, 0.06) + et * ro, lb * cut + et * lo)
        et = min(1.0, float(k_o) / float(max(1, int(expr.block_size))))
        cut = max(0.12, 1.0 - et)
        return (bb * cut + et * bo, (1.0 - et) * eb + et * eo, min(rb, 0.08) + et * ro, lb * cut + et * lo)
    if isinstance(expr, BlockSplitSum):
        tot, acc = max(1, sum(s.width for s in expr.strata)), [0.0, 0.0, 0.0, 0.0]
        for s in expr.strata:
            if s.width > 0:
                w = float(s.width) / float(tot)
                for i, v in enumerate(_leaf_moments(s.codec, tensor_moments=tensor_moments, partner_bases=partner_bases)): acc[i] += w * v
        return (acc[0], acc[1], acc[2], acc[3])
    if isinstance(expr, SubspaceSplitSum):
        meas_f = tensor_moments.subspace_energy(expr.rank_r, residual=False) if tensor_moments is not None else None
        f = meas_f if meas_f is not None else min(1.0, float(expr.rank_r) / max(1.0, float(expr.k_total)))
        bs, es, _, ls = _leaf_moments(expr.subspace, partner_bases=partner_bases)
        bc, ec, rc, lc = _leaf_moments(expr.complement, tensor_moments=tensor_moments, partner_bases=partner_bases)
        return (f * bs + (1.0 - f) * bc * 0.25, f * es + (1.0 - f) * ec, rc * 0.25, f * ls + (1.0 - f) * lc * 0.20)
    if isinstance(expr, ResidualCode):
        if expr.is_bilinear_i8:
            key = MeasurementKey(expr, inside_basis)
            empirical = tensor_moments.lookup_measured_mse(key) if tensor_moments is not None and tensor_moments.is_measured else None
            qmax = ATOM_SPEC_BY_NAME[AtomKind.INT8.value].quant_max_level
            radix = expr.residual.radix_spec if expr.is_bilinear_i8_mr else None
            residual_qmax = radix.q_w_max if radix else ATOM_SPEC_BY_NAME[expr.residual.kind.value].quant_max_level
            base_mse = _scaled_integer_mse_bound(
                expr.base, k_dim, tensor_moments, rotated=inside_basis, k_outliers=inside_sparse_k,
            )
            eps = empirical if empirical is not None else _scaled_integer_mse_bound(
                expr.base, k_dim, tensor_moments, rotated=inside_basis, k_outliers=inside_sparse_k,
                residual_qmax=residual_qmax,
            )
            coarse_mse = _scaled_integer_mse_bound(
                expr.base, k_dim, tensor_moments, rotated=inside_basis, k_outliers=inside_sparse_k,
                coarse_qmax=radix.q_a_max,
            ) if radix else 0.0
            base_rmse = math.sqrt(base_mse)
            residual_rmse = math.sqrt(eps)
            # Frobenius product bound normalized by operand norms. Marginal
            # telemetry cannot determine cancellation in the exact contraction.
            rmse = ((1 + base_rmse) * residual_rmse
                    + math.sqrt(coarse_mse) * (base_rmse + residual_rmse)
                    + base_mse / 2)
            return (0.0, rmse**2, 0.0, 0.0)
        if expr.rank_r == 0 and tensor_moments is not None and tensor_moments.is_measured:
            if (mm := tensor_moments.lookup_measured_mse(MeasurementKey(expr, inside_basis))) is not None:
                be_m = math.sqrt(mm) * (0.08 if expr.mmse_gauge else 0.12)
                return (be_m, mm, 0.05, be_m * (0.35 if expr.mmse_gauge else 0.50))
        bb, eb, rb, lb = _leaf_moments(expr.base, tensor_moments=tensor_moments, inside_basis=inside_basis, inside_sparse_k=inside_sparse_k, partner_bases=partner_bases, k_dim=k_dim)
        br, er, rr, lr = _leaf_moments(expr.residual, partner_bases=partner_bases, k_dim=k_dim)
        if expr.rank_r > 0:
            vc_meas = tensor_moments.subspace_energy(expr.rank_r, residual=True) if tensor_moments is not None else None
            if vc_meas is None and tensor_moments is not None:
                p_meas = tensor_moments.subspace_energy(expr.rank_r, residual=False)
                if p_meas is not None:
                    vc_meas = min(0.85, 0.70 * p_meas)
            dm = float(min(expr.n_total, expr.k_total)) if (expr.n_total > 0 and expr.k_total > 0) else 2048.0
            vc = vc_meas if vc_meas is not None else min(0.35, 3.0 * float(expr.rank_r) / max(1.0, dm))
            bc_ = min(0.85, max(vc, 0.15 + 0.015 * expr.rank_r))
            be, ee, le = bb * (1.0 - bc_) + br * bc_, eb * (1.0 - vc) + eb * er * vc, lb * (1.0 - bc_) + lr * bc_
        else:
            sr, sb = math.sqrt(max(er, 1e-12)), math.sqrt(max(eb, 1e-12))
            be, ee, le = bb * sr + br * sb, eb * er, lb * sr
        return (be * (0.60 if expr.mmse_gauge else 1.0), ee, min(rb, rr) * 0.35, le * (0.50 if expr.mmse_gauge else 1.0))
    if isinstance(expr, RecurrentCarryCodec):
        _, eb, _, _ = _leaf_moments(expr.base, tensor_moments=tensor_moments, partner_bases=partner_bases)
        bc, ec, _, lc = _leaf_moments(expr.carry)
        sb = math.sqrt(max(eb, 1e-12))
        return (bc * sb, eb * ec, 0.0, lc * sb)
    if isinstance(expr, KVCacheCodec):
        hf, sc = expr.hot_fraction, (0.65 if expr.preserve_sink >= 4 else 1.0)
        bh, eh, rh, lh = _leaf_moments(expr.hot, tensor_moments=tensor_moments)
        bc, ec, rc, lc = _leaf_moments(expr.cold, tensor_moments=tensor_moments)
        return (hf * bh + (1.0 - hf) * bc * sc, hf * eh + (1.0 - hf) * ec, min(0.05, hf * rh + (1.0 - hf) * rc * 0.5), hf * lh + (1.0 - hf) * lc * sc)
    raise TypeError(f"Unsupported CodecExpr: {type(expr)}")

def _complete_blocks(cols: Sequence[int], size: int) -> tuple[int, ...]:
    """Only reuse calibration on intact, ordered blocks of the source operand."""
    if size <= 0 or len(cols) % size:
        return ()
    starts = cols[::size]
    if any(c % size or tuple(cols[i:i + size]) != tuple(range(c, c + size))
           for i, c in zip(range(0, len(cols), size), starts)):
        return ()
    return tuple(c // size for c in starts)


def evaluate_operator_moments(expr: CodecExpr, *, channel_energies: Sequence[float] | None = None, tensor_moments: TensorMoments | None = None, partner_bases: Sequence[OrthoBasis] | None = None, k_dim: int | None = None, output_codec: CodecExpr | None = None) -> OperatorMoments:
    core = unwrap_codec_transforms(expr).core
    tm = tensor_moments
    if tm is not None and (tm.measured_contraction_mse or tm.deferred_contraction_mse):
        if not tm.covers_contraction(expr):
            raise ValueError(f"Missing compatible contraction calibration for {expr.label()}")
        if isinstance(core, BlockSplitSum):
            width = len(tm.channel_product_energy)
            intervals = resolve_k_axis_block_split_strata(expr, width)
            if tm.measure_contraction_split is not None:
                mse = tm.measure_contraction_split(tuple(intervals))
            else:
                measured = dict(tm.measured_contraction_block_mse)
                mse = math.fsum(
                    math.sqrt(err)
                    for start, length, codec in intervals
                    for err in measured[codec][start // tm.block_size : math.ceil((start + length) / tm.block_size)]
                ) ** 2
        elif tm.contraction_uniform_interval is not None:
            _, upper = tm.contraction_uniform_interval(expr)
            mse = math.nextafter(upper * upper, math.inf) if upper else 0.0
        else:
            measured = dict(tm.measured_contraction_mse)
            mse = measured[expr] if expr in measured else dict(tm.deferred_contraction_mse)[expr]()
        if not math.isfinite(mse):
            mse = math.inf
        elif output_codec is not None and tm.signal_energy > 0:
            scale = math.nextafter(1 + math.nextafter(math.sqrt(mse), math.inf), math.inf)
            rounding = tm.output_codec_mse(output_codec) * math.nextafter(scale * scale, math.inf)
            mse = math.nextafter(mse + math.nextafter(rounding, math.inf), math.inf)
        return OperatorMoments(effective_bpe(expr, k_dim=k_dim), 0.0, mse, 0.0, 0.0,
                               -10.0 * math.log10(max(mse, 1e-30)))

    if isinstance(core, BlockSplitSum):
        width = k_dim or core.k_total or sum(s.width for s in core.strata if s.width > 0)
        intervals = resolve_k_axis_block_split_strata(expr, width)
        if intervals is not None:
            perm = core.k_permutation(width)
            energies = tuple(channel_energies) if channel_energies is not None else ()
            if energies and len(energies) != width:
                raise ValueError(f"Expected {width} channel energies, got {len(energies)}")
            energy_total = sum(energies)
            tm = tensor_moments
            bs = tm.block_size if tm is not None else 0
            block_energy = tm.block_energy_fracs if tm is not None and bs > 0 and width == bs * len(tm.block_energy_fracs) else ()
            b2 = eps = rho = lyap = 0.0
            for start, length, codec in intervals:
                cols = perm[start : start + length] if perm else tuple(range(start, start + length))
                block_ids = _complete_blocks(cols, bs) if block_energy else ()
                local_energies = tuple(energies[i] for i in cols) if energies else ()
                if energies:
                    frac = sum(local_energies) / energy_total if energy_total else 0.0
                elif block_energy:
                    if not block_ids:
                        raise ValueError("Channel energies are required when the intervals split calibrated blocks")
                    frac = sum(block_energy[i] for i in block_ids)
                else:
                    frac = length / width
                local_tm = tm.slice_for_blocks(block_ids) if tm is not None and block_energy and block_ids else (None if block_energy else tm)
                if isinstance(unwrap_codec_transforms(codec).core, BlockSplitSum):
                    sub = evaluate_operator_moments(codec, channel_energies=local_energies, tensor_moments=local_tm, partner_bases=partner_bases, k_dim=length)
                    sb, se, sr, sl = sub.bias_rms, sub.variance_eps, sub.cross_layer_rho, sub.lyapunov_shift
                else:
                    sb, se, sr, sl = _leaf_moments(codec, tensor_moments=local_tm, partner_bases=partner_bases, k_dim=length)
                b2, eps, rho, lyap = b2 + frac * sb**2, eps + frac * se, rho + frac * sr, lyap + frac * sl
            bpe = effective_bpe(expr, k_dim=width)
            return OperatorMoments(round(bpe, 3), math.sqrt(b2), eps, rho, lyap, round(10.0 * math.log10(1.0 / max(eps + b2, 1e-30)), 2))
    bpe = effective_bpe(expr, k_dim=k_dim)
    b_rms, eps, rho, lyap = _leaf_moments(expr, tensor_moments=tensor_moments, partner_bases=partner_bases, k_dim=k_dim)
    return OperatorMoments(round(bpe, 3), b_rms, eps, rho, lyap, round(10.0 * math.log10(1.0 / max(eps + b_rms * b_rms, 1e-30)), 2))

def _combine_weighted_roofline(parts: Sequence[tuple[float, tuple[float, float, int]]]) -> tuple[float, float, int]:
    tot_w = sum(w for w, _ in parts if w > 0.0)
    if tot_w <= 0.0: return (1.0, 1.0, 0)
    inv_rate, af_sum, min_gk = 0.0, 0.0, 0
    for w, (m, af, gk) in parts:
        if w <= 0.0 or af == 0.0: continue
        wf, rate = w / tot_w, max(1e-6, float(m)) / max(1e-6, float(af))
        inv_rate += wf / rate
        af_sum += wf * max(1e-6, float(af))
        if gk > 0: min_gk = gk if min_gk == 0 else min(min_gk, gk)
    if not af_sum: return (1.0, 0.0, 0)
    eff_af = max(1e-6, min(1.0, af_sum))
    return ((1.0 / max(1e-9, inv_rate)) * eff_af, eff_af, min_gk)

def codec_roofline_factors(expr: CodecExpr) -> tuple[float, float, int]:
    """Structural roofline throughput factors ``(macs_per_hw_op, active_fraction, acc_guard_k)``."""
    if expr == ATOM_ZERO: return (1.0, 0.0, 0)
    if isinstance(expr, (CodecAtom, StreamLutCode, LogRangeCode)): return (1.0, 1.0, 0)
    if isinstance(expr, OzakiCrtCode): return (1.0 / float(max(1, expr.total_slices)), 1.0, 0)
    if isinstance(expr, MixedRadixPack):
        im, iaf, igk = codec_roofline_factors(expr.inner)
        gk = int(expr.k_window) if igk <= 0 else (igk if int(expr.k_window) <= 0 else min(int(expr.k_window), igk))
        return (float(expr.macs_per_hw_op) * im, max(1e-6, min(1.0, float(expr.active_fraction) * iaf)), gk)
    if isinstance(expr, (DiagonalGauge, OrthoWrap)): return codec_roofline_factors(expr.inner)
    if isinstance(expr, SparseOutlierSplit): return codec_roofline_factors(expr.bulk)
    if isinstance(expr, BlockSplitSum):
        return _combine_weighted_roofline([(float(s.width), codec_roofline_factors(s.codec)) for s in expr.strata if s.width > 0])
    if isinstance(expr, SubspaceSplitSum):
        f = min(1.0, float(expr.rank_r) / max(1.0, float(expr.k_total))) if expr.k_total > 0 else 0.0
        return _combine_weighted_roofline([(f, codec_roofline_factors(expr.subspace)), (1.0 - f, codec_roofline_factors(expr.complement))])
    if isinstance(expr, (ResidualCode, RecurrentCarryCodec)): return codec_roofline_factors(expr.base)
    if isinstance(expr, KVCacheCodec):
        hf = expr.hot_fraction
        return _combine_weighted_roofline([(hf, codec_roofline_factors(expr.hot)), (1.0 - hf, codec_roofline_factors(expr.cold))])
    raise TypeError(f"Unsupported CodecExpr: {type(expr)}")

def codec_expr_structure(expr: CodecExpr) -> CodecStructure:
    if isinstance(expr, DiagonalGauge): return codec_expr_structure(expr.inner)
    if isinstance(expr, (CodecAtom, StreamLutCode, LogRangeCode, OzakiCrtCode)): return expr.codec_structure()
    if isinstance(expr, MixedRadixPack):
        b = codec_expr_structure(expr.inner)
        m, af, gk = codec_roofline_factors(expr)
        if expr.storage_packing == "trit5":
            unp = ((HwOperand.I8, 1.5), (HwOperand.BF16, 3.0))
            return replace(b, bpe_payload=effective_bpe(expr), unpack_ops_by_operand=unp, sram_lut_bytes=1024, supports_had_passthrough=True, macs_per_hw_op=m, acc_guard_k=gk, active_fraction=af)
        if expr.storage_packing == "tq1_0":
            unp = ((HwOperand.I8, 0.9), (HwOperand.BF16, 2.4))
            return replace(b, bpe_payload=effective_bpe(expr), unpack_ops_by_operand=unp, sram_lut_bytes=0, supports_had_passthrough=True, macs_per_hw_op=m, acc_guard_k=gk, active_fraction=af)
        if expr.storage_packing == "swar_tans":
            unp = ((HwOperand.I8, 2.2), (HwOperand.BF16, 3.8))
            return replace(b, bpe_payload=effective_bpe(expr), unpack_ops_by_operand=unp, sram_lut_bytes=128, supports_had_passthrough=True, macs_per_hw_op=m, acc_guard_k=gk, active_fraction=af)
        if expr.storage_packing == "bitplane2":
            unp = ((HwOperand.I8, 0.5), (HwOperand.BF16, 2.0))
            return replace(b, bpe_payload=effective_bpe(expr), unpack_ops_by_operand=unp, sram_lut_bytes=0, supports_had_passthrough=True, macs_per_hw_op=m, acc_guard_k=gk, active_fraction=af)
        unp = ((HwOperand.I8, 0.0), (HwOperand.BF16, 2.0)) if expr.carry_free_mma else ((HwOperand.I8, 2.2), (HwOperand.BF16, 3.0), (HwOperand.F16, 3.0))
        return replace(b, bpe_payload=effective_bpe(expr), unpack_ops_by_operand=unp, supports_had_passthrough=True, macs_per_hw_op=m, acc_guard_k=gk, active_fraction=af)
    if isinstance(expr, OrthoWrap):
        b = codec_expr_structure(expr.inner)
        return replace(b, basis_ops_per_elem=18.0 if expr.basis.is_hadamard else b.basis_ops_per_elem, supports_had_passthrough=expr.basis.is_hadamard or b.supports_had_passthrough)
    if isinstance(expr, SparseOutlierSplit):
        b, ex_dec, ex_pk = codec_expr_structure(expr.bulk), 2.5 * float(expr.k_outliers), 12.0 * float(expr.k_outliers)
        return replace(b, bpe_payload=effective_bpe(expr), block_elems=expr.block_size, k_align=expr.block_size, unpack_ops_by_operand=tuple((op, ops + ex_dec) for op, ops in b.unpack_ops_by_operand), pack_ops_per_elem=b.pack_ops_per_elem + ex_pk)
    if isinstance(expr, BlockSplitSum):
        if (active := [s for s in expr.strata if s.width > 0]):
            tot_w = float(sum(s.width for s in active))
            sts = [(float(s.width) / tot_w, codec_expr_structure(s.codec)) for s in active]
            b = max(sts, key=lambda pair: pair[0])[1]
            m, af, gk = codec_roofline_factors(expr)
            pk_w = sum(wf * st.pack_ops_per_elem for wf, st in sts)
            bas_w = sum(wf * st.basis_ops_per_elem for wf, st in sts)
            unp_map: dict[HwOperand, float] = {}
            for wf, st in sts:
                for op_hw, ops in st.unpack_ops_by_operand:
                    unp_map[op_hw] = unp_map.get(op_hw, 0.0) + wf * ops
            return replace(
                b, bpe_payload=effective_bpe(expr), pack_ops_per_elem=pk_w, basis_ops_per_elem=bas_w,
                unpack_ops_by_operand=tuple(unp_map.items()) or b.unpack_ops_by_operand,
                sram_lut_bytes=max(st.sram_lut_bytes for _, st in sts),
                requires_aot=any(st.requires_aot for _, st in sts),
                macs_per_hw_op=m, acc_guard_k=gk, active_fraction=af,
            )
    if isinstance(expr, ResidualCode):
        b, r = codec_expr_structure(expr.base), codec_expr_structure(expr.residual)
        r_unp = dict(r.unpack_ops_by_operand)
        b_core, r_core = unwrap_codec_transforms(expr.base).core, unwrap_codec_transforms(expr.residual).core
        two_pass_hw = (isinstance(b_core, MixedRadixPack) and isinstance(r_core, MixedRadixPack)) or (
            isinstance(b_core, CodecAtom) and b_core.kind is AtomKind.FP4_E2M1 and isinstance(r_core, CodecAtom) and r_core.kind is AtomKind.FP4_E2M1
        )
        shared = tuple(
            (
                op_hw,
                (ops + r_unp[op_hw] + 0.5) if two_pass_hw else (max(4.0, ops) + max(4.0, r_unp[op_hw]) + (20.0 if op_hw is HwOperand.I8 else 12.0)),
            )
            for op_hw, ops in b.unpack_ops_by_operand
            if op_hw in r_unp
        )
        res_unp = shared if shared else ((HwOperand.BF16, max(4.0, b.min_unpack_ops()) + max(4.0, r.min_unpack_ops()) + 12.0),)
        return replace(
            b, bpe_payload=effective_bpe(expr), unpack_ops_by_operand=res_unp,
            pack_ops_per_elem=b.pack_ops_per_elem + r.pack_ops_per_elem + 2.5,
            sram_lut_bytes=max(b.sram_lut_bytes, r.sram_lut_bytes),
            requires_aot=b.requires_aot or r.requires_aot,
        )
    if isinstance(expr, SubspaceSplitSum):
        m, af, gk = codec_roofline_factors(expr)
        return replace(codec_expr_structure(expr.complement), bpe_payload=effective_bpe(expr), macs_per_hw_op=m, acc_guard_k=gk, active_fraction=af)
    if isinstance(expr, RecurrentCarryCodec): return replace(codec_expr_structure(expr.base), bpe_payload=effective_bpe(expr))
    if isinstance(expr, KVCacheCodec): return replace(codec_expr_structure(expr.cold), bpe_payload=effective_bpe(expr))
    return CodecStructure(bpe_payload=effective_bpe(expr))

_codec_expr_structure = codec_expr_structure

def _structure_for_node(expr: CodecExpr, node: NodeArch) -> CodecStructure:
    st = codec_expr_structure(expr)
    unw = unwrap_codec_transforms(expr)
    if isinstance(unw.core, (MixedRadixPack, OzakiCrtCode)):
        return st
    if isinstance(unw.core, CodecAtom) and unw.core.kind is AtomKind.INT4 and "metal" in str(getattr(node, "backend", "")).lower():
        from .hardware_model import air_capability_for_node
        try:
            cap = air_capability_for_node(node)
            if cap.abi_version >= 2 and bool(cap.features.get("nax_i8_i4_hw_fullk", False)):
                return replace(st, unpack_ops_by_operand=tuple((op, 0.0 if op is HwOperand.I8 else ops) for op, ops in st.unpack_ops_by_operand))
        except ValueError:
            pass
    if hasattr(node, "supports_isa") and not node.supports_isa("apple_nax"):
        filt = tuple((op, ops) for op, ops in st.unpack_ops_by_operand if op is not HwOperand.I8)
        if filt:
            return replace(st, unpack_ops_by_operand=filt)
    return st

def best_hw_operand_for_codec(expr: CodecExpr, node: str | NodeArch) -> HwOperand:
    arch = resolve_target_node(node)
    st = _structure_for_node(expr, arch)
    return best if (best := arch.best_mma_operand(st.supported_operands())) is not None else (HwOperand.BF16 if arch.supports_mma(HwOperand.BF16) else HwOperand.F32)

def calibrate_kl_from_mse(
    rel_mse: float,
    *,
    temperature: float = 0.7,
    hessian_trace: float = 1.0,
    depth_L: int = 1,
) -> float:
    """Calibrated temperature/Hessian logit KL bound: ``0.5 * (H / T^2) * rel_mse * (1 + 0.02 * (L - 1))``."""
    m = max(0.0, float(rel_mse))
    if m == 0.0:
        return 0.0
    t = max(1e-3, float(temperature))
    h = max(1e-6, float(hessian_trace))
    depth_scale = 1.0 + 0.02 * float(max(0, int(depth_L) - 1))
    return 0.5 * (h / (t * t)) * m * depth_scale


def wire_codec_times_us(expr: CodecExpr, node: NodeArch, elements: int, *, basis_hoisted: bool) -> tuple[float, float]:
    if isinstance(expr, CodecAtom) and expr.kind in (AtomKind.BF16, AtomKind.FP32):
        return 0.0, 0.0
    enc, dec = derive_codec_bw(node, codec_expr_structure(expr), basis_hoisted=basis_hoisted)
    def phase_us(rate: float) -> float:
        return node.launch_alpha_us + 2.0 * elements / (rate * 1e3) if rate > 0 else 0.0
    return phase_us(enc), phase_us(dec)


def evaluate_codec_expr(
    expr: CodecExpr, *, channel_energies: Sequence[float] | None = None, tensor_moments: TensorMoments | None = None,
    partner_bases: Sequence[OrthoBasis] | None = None, m: int = 8, n: int = 4096, k: int = 4096,
    bw_gbs: float | None = None, node_arch: str | NodeArch = M5_ULTRA_NODE, basis_hoisted: bool = True, depth_L: int = 3, temperature: float = 0.7,
    link: DirectedLink | None = None, pipelined: bool = True, write_output: bool = True,
    moments: OperatorMoments | None = None,
) -> tuple[float, float, float, float]:
    node = resolve_target_node(node_arch)
    mom = moments if moments is not None else evaluate_operator_moments(expr, channel_energies=channel_energies, tensor_moments=tensor_moments, partner_bases=partner_bases)
    kl_val = calibrate_kl_from_mse(mom.rel_mse(depth_L=depth_L), temperature=temperature, depth_L=depth_L)
    eff_bw = max((bw_gbs if bw_gbs is not None else node.total_dram_bw_gbs), 1.0)
    if link is not None:
        tx_b = codec_expr_structure(expr).header_bytes_fixed + m * n * (mom.bpe / 8.0)
        t_enc, t_dec = wire_codec_times_us(expr, node, m * n, basis_hoisted=basis_hoisted)
        t_link = wire_serialization_us(tx_b, link.rate_gbs)
        t_us = float(link.latency_us) + t_enc + (max(t_link, t_dec) if pipelined else (t_link + t_dec))
        return (round(mom.bpe, 3), round(mom.snr_db, 2), kl_val, round(t_us, 3))
    def _sub_t(sub: CodecExpr, *, ce: Sequence[float] | None = None, k_val: int = k, bh: bool = basis_hoisted, wo: bool = write_output) -> float:
        return evaluate_codec_expr(sub, channel_energies=ce, tensor_moments=tensor_moments, m=m, n=n, k=k_val, bw_gbs=bw_gbs, node_arch=node, basis_hoisted=bh, depth_L=depth_L, temperature=temperature, write_output=wo)[3]
    if isinstance(expr, DiagonalGauge):
        t_in = _sub_t(expr.inner, ce=channel_energies)
        if expr.folded_into_norm:
            t_us = t_in
        elif expr.fused_inline:
            nc_bpe = effective_bpe(expr.norm_codec) if expr.norm_codec is not None else 8.5
            t_us = t_in + (float(k) * (nc_bpe / 8.0) / (eff_bw * 1e9)) * 1e6
        else:
            t_us = t_in + node.launch_alpha_us + (float(m) * float(k) * 4.0 / (eff_bw * 1e9)) * 1e6
    elif isinstance(expr, OrthoWrap) and isinstance(expr.inner, (DiagonalGauge, OrthoWrap, BlockSplitSum, SubspaceSplitSum, ResidualCode, RecurrentCarryCodec, KVCacheCodec)):
        t_in = _sub_t(expr.inner, ce=channel_energies, bh=basis_hoisted)
        t_bas = (float(m) * float(k) * 18.0 / (max(node.alu_f32_tflops, 0.1) * 1e6)) if (not basis_hoisted and expr.basis.is_hadamard) else 0.0
        t_us = t_in + t_bas
    elif isinstance(expr, LogRangeCode):
        t_us = (float(k) * (mom.bpe / 8.0) / (eff_bw * 1e9)) * 1e6
    elif isinstance(expr, BlockSplitSum):
        active = [s for s in expr.strata if s.width > 0]
        if not active:
            t_us = 0.0
        else:
            body_sum = sum(max(0.0, _sub_t(s.codec, k_val=s.width, bh=basis_hoisted, wo=False) - node.launch_alpha_us) for s in active)
            t_epilogue = ((float(m) * float(n) * 2.0) / (eff_bw * 1e9)) * 1e6 if write_output else 0.0
            t_us = node.launch_alpha_us + max(body_sum, t_epilogue)
    elif isinstance(expr, SubspaceSplitSum):
        st = codec_expr_structure(expr.subspace)
        t_us = _sub_t(expr.complement) + derive_local_linear_cost(node, st, m, expr.rank_r, k, basis_hoisted=True).time_us + derive_local_linear_cost(node, st, m, n, expr.rank_r, basis_hoisted=True).time_us
    elif isinstance(expr, ResidualCode):
        if expr.rank_r > 0:
            t_b = _sub_t(expr.base)
            st = codec_expr_structure(expr.residual)
            t_us = t_b + derive_local_linear_cost(node, st, m, expr.rank_r, k, basis_hoisted=True).time_us + derive_local_linear_cost(node, st, m, n, expr.rank_r, basis_hoisted=True).time_us
        else:
            b_core, r_core = unwrap_codec_transforms(expr.base).core, unwrap_codec_transforms(expr.residual).core
            two_pass_hw = (isinstance(b_core, MixedRadixPack) and isinstance(r_core, MixedRadixPack)) or (
                isinstance(b_core, CodecAtom) and b_core.kind is AtomKind.FP4_E2M1 and isinstance(r_core, CodecAtom) and r_core.kind is AtomKind.FP4_E2M1
            )
            if two_pass_hw:
                t_us = _sub_t(expr.base) + max(0.0, _sub_t(expr.residual) - node.launch_alpha_us)
            else:
                t_us = derive_local_linear_cost(node, _structure_for_node(expr, node), m, n, k, basis_hoisted=basis_hoisted, write_output=write_output).time_us
    elif isinstance(expr, RecurrentCarryCodec):
        t_us = _sub_t(expr.base) + max(0.0, _sub_t(expr.carry) - node.launch_alpha_us)
    elif isinstance(expr, KVCacheCodec):
        hf, tot_e = expr.hot_fraction, float(m) * float(expr.effective_seq_len) * float(n) * float(k) * 2.0 * expr.effective_storage_factor
        _, hbw = derive_codec_bw(node, codec_expr_structure(expr.hot), basis_hoisted=expr.basis_hoisted_qk)
        _, cbw = derive_codec_bw(node, codec_expr_structure(expr.cold), basis_hoisted=expr.basis_hoisted_qk)
        t_us = node.launch_alpha_us + (hf * tot_e * 2.0 / ((hbw or eff_bw) * 1e9) + (1.0 - hf) * tot_e * 2.0 / ((cbw or eff_bw) * 1e9)) * 1e6
    else:
        t_us = derive_local_linear_cost(node, _structure_for_node(expr, node), m, n, k, basis_hoisted=basis_hoisted, write_output=write_output).time_us
    return (round(mom.bpe, 3), round(mom.snr_db, 2), kl_val, round(t_us, 3))


# 5. CodecExpr <-> CodecDescriptor Factorized Lowering & Wire Projection (derived from abi_schema.ATOM_SPECS)
_ATOM_KIND_TO_ID: dict[AtomKind, AtomId] = {ak: ATOM_SPEC_BY_NAME[ak.value].atom_id for ak in AtomKind}
_ATOM_ID_TO_ATOM: dict[AtomId, CodecAtom] = {
    AtomId.BF16: ATOM_WIRE_BF16, AtomId.FP16: ATOM_FP16, AtomId.INT2_SYM: ATOM_INT2, AtomId.FP32: ATOM_FP32,
    AtomId.INT4_SYM: ATOM_INT4, AtomId.INT4_ASYM_ZP: ATOM_INT4_ASYM, AtomId.INT6_SYM: ATOM_INT6,
    AtomId.INT8_SYM: ATOM_INT8, AtomId.LUT4_16: ATOM_LUT4_16, AtomId.FP4_E2M1: ATOM_FP4_E2M1,
    AtomId.FP8_E4M3: ATOM_FP8_E4M3, AtomId.RVQ_27B: ATOM_RVQ_27B, AtomId.ZERO: ATOM_ZERO,
}
_ATOM_DEFAULT_SCALE: dict[AtomId, ScaleFmt] = {aid: sp.default_scale_fmt for aid, sp in ATOM_SPECS.items()}
_ATOM_DEFAULT_LUT: dict[AtomId, LutKind] = {aid: sp.default_lut_kind for aid, sp in ATOM_SPECS.items() if sp.default_lut_kind != LutKind.NONE}
_WIRE_NAME_TABLE: dict[AtomKind, tuple[str, str]] = {
    ak: (ATOM_SPEC_BY_NAME[ak.value].wire_name_raw, ATOM_SPEC_BY_NAME[ak.value].wire_name_had)
    for ak in AtomKind if ak != AtomKind.STREAM_LUT_I8 and ak != AtomKind.RVQ_27B
}

def descriptor_to_codec_expr(desc: CodecDescriptor) -> CodecExpr:
    if desc.atom == AtomId.STREAM_LUT_I8:
        core: CodecExpr = StreamLutCode(2, 1, 1, ExecCodomain.I8 if desc.lut_kind == LutKind.LUT_I8_SRAM else ExecCodomain.F32, True, block_size=64, scale_fmt=desc.scale_fmt)
    elif desc.atom == AtomId.QJL_1B:
        core = StreamLutCode(1, 1, 1, ExecCodomain.I8, True, block_size=64, scale_fmt=desc.scale_fmt)
    else:
        core = _ATOM_ID_TO_ATOM[desc.atom]
    expr: CodecExpr = core
    if desc.sparse_k > 0:
        out_atom = ATOM_INT8 if desc.sparse_dt == SparseDtype.INT8 else (ATOM_FP32 if desc.sparse_dt == SparseDtype.FP32 else ATOM_WIRE_BF16)
        expr = SparseOutlierSplit(desc.sparse_k, 64, out_atom, expr, float(desc.sparse_k * (8 + desc.sparse_val_bytes * 8)))
    if desc.basis == BasisKind.FWHT64:
        return OrthoWrap(antithetic_fwht64_basis(desc.walsh_row) if desc.walsh_row else RAD_FWHT64_BASIS, expr)
    return OrthoWrap(OrthoBasis(OrthoKind.ROTATION, axis=-1, block_size=64), expr) if desc.basis == BasisKind.RHT64 else expr

def lower_expr_to_descriptor(expr: CodecExpr) -> CodecDescriptor | None:
    basis, walsh_row, sparse_k, sparse_dt, cur = BasisKind.IDENTITY, 0, 0, SparseDtype.BF16, expr
    while True:
        if isinstance(cur, DiagonalGauge): cur = cur.inner
        elif isinstance(cur, KVCacheCodec): cur = cur.cold
        elif isinstance(cur, OrthoWrap):
            if cur.basis.kind == OrthoKind.RADEMACHER_FWHT:
                basis = BasisKind.FWHT64
                if (d_rec := recover_walsh_row64(int(cur.basis.rad_sign_mask) ^ int(RAD_FWHT64_BASIS.rad_sign_mask))) is not None: walsh_row = d_rec
            elif cur.basis.kind == OrthoKind.PLAIN_FWHT: basis = BasisKind.FWHT64
            elif cur.basis.kind == OrthoKind.ROTATION: basis = BasisKind.RHT64
            cur = cur.inner
        elif isinstance(cur, SparseOutlierSplit):
            if cur.block_size != 64 or not (0 <= cur.k_outliers <= 7): return None
            sparse_k = int(cur.k_outliers)
            sparse_dt = SparseDtype.INT8 if (isinstance(cur.outlier, CodecAtom) and cur.outlier.kind == AtomKind.INT8) else (SparseDtype.FP32 if (isinstance(cur.outlier, CodecAtom) and cur.outlier.kind == AtomKind.FP32 and cur.meta_bits_per_block and cur.meta_bits_per_block >= sparse_k * 40.0) else SparseDtype.BF16)
            cur = cur.bulk
        else: break
    if isinstance(cur, StreamLutCode):
        return CodecDescriptor(AtomId.STREAM_LUT_I8, cur.scale_fmt, basis, walsh_row, sparse_k, sparse_dt, LutKind.LUT_I8_SRAM if cur.codebook_codomain == ExecCodomain.I8 else LutKind.LUT16_F32)
    if not isinstance(cur, CodecAtom) or cur.kind not in _ATOM_KIND_TO_ID: return None
    aid = _ATOM_KIND_TO_ID[cur.kind]
    if cur.scale_fmt is not None and cur.scale_fmt not in (ScaleFmt.BLK64_FP16, ScaleFmt.PER_ROW_FP32):
        return None
    return CodecDescriptor(aid, cur.scale_fmt or _ATOM_DEFAULT_SCALE[aid], basis, walsh_row, sparse_k, sparse_dt, _ATOM_DEFAULT_LUT.get(aid, LutKind.NONE))

def codec_expr_tag(expr: CodecExpr) -> str:
    unw = unwrap_codec_transforms(expr)
    has_had, core, sparse_k, sparse_tag = any(b.is_hadamard for b in unw.ortho_bases), unw.core, 0, ""
    if isinstance(core, SparseOutlierSplit):
        sparse_k, out_ex, bu = int(core.k_outliers), core.outlier, unwrap_codec_transforms(core.bulk)
        has_had, core = has_had or any(b.is_hadamard for b in bu.ortho_bases), bu.core
        oa = out_ex.kind if isinstance(out_ex, CodecAtom) else AtomKind.BF16
        sparse_tag = "fp8" if oa == AtomKind.FP8_E4M3 else ("i8" if oa == AtomKind.INT8 else ("f32" if oa == AtomKind.FP32 else ""))
    elif isinstance(core, BlockSplitSum) and (active := [s for s in core.strata if s.width > 0]):
        return codec_expr_tag(max(active, key=lambda s: s.width).codec)
    elif isinstance(core, ResidualCode):
        b_ex = OrthoWrap(unw.ortho_bases[0], core.base) if (has_had and not any(b.is_hadamard for b in unwrap_codec_transforms(core.base).ortho_bases)) else core.base
        r_ex = OrthoWrap(unw.ortho_bases[0], core.residual) if (has_had and not any(b.is_hadamard for b in unwrap_codec_transforms(core.residual).ortho_bases)) else core.residual
        return f"res_{codec_expr_tag(b_ex)}__{codec_expr_tag(r_ex)}"
    elif isinstance(core, RecurrentCarryCodec): return codec_expr_tag(core.base)
    elif isinstance(core, KVCacheCodec): return codec_expr_tag(core.cold)
    if isinstance(core, CodecAtom):
        pair = _WIRE_NAME_TABLE.get(core.kind)
        base = (pair[1] if has_had else pair[0]) if pair is not None else core.kind.value
    elif isinstance(core, StreamLutCode):
        st_s = f"x{core.stages}" if int(core.stages) > 1 else ""
        base = f"{'had_' if has_had else ''}slut{core.bits_per_index}b{st_s}"
    elif isinstance(core, LogRangeCode): base = core.wire_tag()
    elif isinstance(core, OzakiCrtCode): base = core.wire_tag()
    elif isinstance(core, MixedRadixPack):
        sp_s = f"_{core.storage_packing}" if core.storage_packing != "direct" else ""
        base = f"{'had_' if has_had else ''}{'umr' if core.unsigned_intra_block else 'mr'}{core.row_pack}x{core.col_pack}{sp_s}_{codec_expr_tag(core.inner)}"
    elif isinstance(core, SubspaceSplitSum): base = f"subspace{core.rank_r}_{codec_expr_tag(core.subspace)}__{codec_expr_tag(core.complement)}"
    elif isinstance(core, BlockSplitSum): base = "empty_split"
    else: raise TypeError(type(core))
    return f"sp{sparse_k}{sparse_tag}_{base}" if sparse_k > 0 else base

def project_codec_expr(expr: CodecExpr) -> tuple[str, str, float, int]:
    unw = unwrap_codec_transforms(expr)
    basis = next(("fwht64" if b.is_hadamard else "rht64" for b in unw.ortho_bases if b.is_hadamard or b.kind == OrthoKind.ROTATION), "id")
    core, name, bpe = unw.core, codec_expr_tag(expr), float(effective_bpe(expr))
    if isinstance(core, SparseOutlierSplit):
        if basis == "id" and any(b.is_hadamard for b in unwrap_codec_transforms(core.bulk).ortho_bases): basis = "fwht64"
        return name, basis, bpe, max(1, int(core.block_size))
    if isinstance(core, CodecAtom):
        blk = {AtomKind.BF16: 1, AtomKind.FP32: 1, AtomKind.ZERO: 1, AtomKind.FP4_E2M1: 16, AtomKind.FP8_E4M3: 32}.get(core.kind, 64)
    else:
        blk = max(1, int(core.block_size)) if isinstance(core, (StreamLutCode, OzakiCrtCode)) else (64 if basis != "id" else 1)
    return name, basis, bpe, blk

_DIRECT_I8_NAMES = {
    "i8_row": ScaleFmt.PER_ROW_FP32,
    "i8_bk64": ScaleFmt.BLK64_FP16,
    "i8_bk512": ScaleFmt.BLK512_FP16,
    "i8_bk512_f32": ScaleFmt.BLK512_FP32,
    "i8_bk128": ScaleFmt.BLK128_FP16,
    "i8_bk64_f32": ScaleFmt.BLK64_FP32,
    "i8_bk128_f32": ScaleFmt.BLK128_FP32,
}
_DIRECT_I8_NAMES.update({f"int8{key[2:]}": fmt for key, fmt in tuple(_DIRECT_I8_NAMES.items())})


def parse_codec_expr(name: str, bits_per_elem: float = -1.0, basis: str = "") -> CodecExpr:
    key, bkey = name.strip().lower(), basis.strip().lower()
    if key in ("zero", "null", "atom_zero") or bits_per_elem == 0.0: return ATOM_ZERO
    if "__" in key:
        parts = iter(key.split("__"))

        def parse_part(part: str) -> CodecExpr:
            head, _, leaf = part.partition("_")
            if head in ("carry", "res") or (head.startswith("bs") and head[2:].isdigit()):
                left = parse_part(leaf)
                if (rhs := next(parts, None)) is None:
                    raise ValueError(f"Missing right operand in codec {name!r}")
                right = parse_part(rhs)
                if head.startswith("bs"):
                    k_hi = int(head[2:])
                    k_total = max(k_hi + 64, 4096)
                    return BlockSplitSum((BlockStratum("hi", k_hi, left), BlockStratum("lo", k_total - k_hi, right)), k_total=k_total, tail_to_k=True)
                same_basis = isinstance(left, OrthoWrap) and isinstance(right, OrthoWrap) and left.basis == right.basis
                if same_basis:
                    lhs, rhs_codec = left.inner, right.inner
                else:
                    lhs, rhs_codec = left, right
                combined = RecurrentCarryCodec(lhs, rhs_codec, True, 64) if head == "carry" else ResidualCode(lhs, rhs_codec, mmse_gauge=False)
                return OrthoWrap(left.basis, combined) if same_basis else combined
            return parse_codec_expr(part, -1.0, bkey)

        parsed = parse_part(next(parts))
        if next(parts, None) is not None:
            raise ValueError(f"Unexpected extra operand in codec {name!r}")
        return parsed
    sparse_k, sparse_out = 0, ATOM_WIRE_BF16
    if key.startswith("sp") and "_" in key:
        head, tail = key.split("_", 1)
        n_dig = 0
        while 2 + n_dig < len(head) and head[2 + n_dig].isdigit():
            n_dig += 1
        digits, sfx = head[2:2 + n_dig], head[2 + n_dig:]
        if digits and sfx in ("", "bf", "fp8", "i8", "f32"):
            sparse_k, key = int(digits), tail
            sparse_out = {"fp8": ATOM_FP8_E4M3, "i8": ATOM_INT8, "f32": ATOM_FP32}.get(sfx, ATOM_WIRE_BF16)
    elif key.startswith(("sel_top", "sel")):
        sparse_k = next((kc for kc in (4, 2, 1) if f"top{kc}" in key or f"sel{kc}" in key), 0)
    use_had = bkey in ("fwht64", "had64", "fwht") or ("had" in key) or ("slut" in key) or ("stream_lut" in key)
    use_rot = bkey in ("rht64", "rot", "rotation")
    if key in _DIRECT_I8_NAMES: core: CodecExpr = replace(ATOM_INT8, scale_fmt=_DIRECT_I8_NAMES[key])
    elif key == "fp16": core = ATOM_FP16
    elif key.startswith(("fp16_row", "fp16_bk", "int4_row", "i4_row", "i4_bk", "i2_bk", "int4_bk", "int2_bk")):
        atom, suffix = key.split("_", 1)
        core = replace({"fp16": ATOM_FP16, "i4": ATOM_INT4, "i2": ATOM_INT2,
                        "int4": ATOM_INT4, "int2": ATOM_INT2}[atom], scale_fmt=_DIRECT_I8_NAMES["i8_"+suffix])
    elif key.startswith("ozaki3"):
        adjoint = key.endswith("^t")
        key = key.removesuffix("^t")
        explicit_moduli: tuple[int, ...] = ()
        is_c = key.startswith("ozaki3c")
        p_bits = 2 if is_c else 1
        m_cnt = 0
        b_man = 14
        bk_sz = 256
        for tok in key.split("_")[1:]:
            if tok.startswith(("p", "up", "sp")) and tok[-1].isdigit():
                p_bits = int(tok[-1])
            elif tok.startswith("mods"):
                explicit_moduli = tuple(map(int, tok[4:].split("x")))
            elif tok.startswith("m") and tok[1:].isdigit():
                m_cnt = int(tok[1:])
            elif tok.startswith("bk") and tok[2:].isdigit():
                bk_sz = int(tok[2:])
            elif tok == "row":
                bk_sz = 0
            elif tok.startswith("b") and tok[1:].isdigit():
                b_man = int(tok[1:])
            elif tok == "fp64":
                b_man = 53
            elif tok == "fp32":
                b_man = 24
            elif tok == "bf16":
                b_man = 8
        if m_cnt <= 0 and b_man <= 14:
            m_cnt = 4
        mods = explicit_moduli
        if not mods:
            mods = _ozaki_default_moduli(p_bits, m_cnt) if m_cnt else select_ozaki_moduli(
                mantissa_bits=b_man, k_dim=bk_sz or 4096, phase_bits=p_bits)
        core = OzakiCrtCode(
            moduli=mods, phase_bits=p_bits, mantissa_bits=b_man, unsigned_intra_block=("sp" not in key),
            block_size=bk_sz, is_complex=("complex" in key), is_adjoint=adjoint)
        use_had = False
    elif "bf16" in key or "bfloat16" in key: core = ATOM_WIRE_BF16; use_had = False
    elif "fp32" in key or "f32" in key or "float32" in key: core = ATOM_FP32; use_had = False
    elif "nvfp4" in key or "fp4" in key: core = ATOM_FP4_E2M1
    elif "fp8" in key or "mxfp8" in key: core = ATOM_FP8_E4M3
    elif key in ("lut2", "lut2_g64", "lut4_16", "rvq2_2b", "rvq2_4b"):
        core = StreamLutCode(4 if key in ("lut4_16", "rvq2_4b") else 2,
                             stages=2 if key.startswith("rvq2") else 1, scale_fmt=ScaleFmt.BLK64_FP16)
    elif "slut" in key or "stream_lut" in key:
        bits = 4 if "4b" in key else (3 if "3b" in key else 2)
        st_n = 2 if "x2" in key else (3 if "x3" in key else 1)
        core = StreamLutCode(bits_per_index=bits, stages=st_n, codebook_codomain=ExecCodomain.I8, dyadic_default=True, scale_fmt=ScaleFmt.BLK64_FP16)
    elif "lut4" in key: core = ATOM_LUT4_16
    elif "rvq" in key: core = ATOM_RVQ_27B
    elif (
        (mr_key := (key.split("_", 1)[1] if key.startswith(("had64_", "fwht64_", "had_")) else key)).startswith(("mr", "umr"))
        and "_" in mr_key and "x" in mr_key.split("_", 1)[0]
    ):
        is_umr = mr_key.startswith("umr")
        mr_head, mr_tail = mr_key.split("_", 1)
        rp_s, cp_s = mr_head[(3 if is_umr else 2):].split("x", 1)
        if not (rp_s.isdigit() and cp_s.isdigit()):
            raise ValueError(f"Invalid mixed-radix codec specification: {name!r}")
        ra_i, rw_i = int(rp_s), int(cp_s)
        kw_override: int | None = None
        if mr_tail.startswith("kw") and "_" in mr_tail:
            kw_tok, mr_tail_rest = mr_tail.split("_", 1)
            if kw_tok[2:].isdigit() and int(kw_tok[2:]) > 0:
                kw_override = int(kw_tok[2:])
                mr_tail = mr_tail_rest
        # The signed binary aliases preserve their declared digit alphabet.
        qa, qw = {(1, 2): (5, 1), (2, 1): (1, 5)}.get((ra_i, rw_i), (None, None)) if not is_umr else (None, None)
        configs = synthesize_radix_configs(
            q_a_max=qa, q_w_max=qw, pack=(ra_i, rw_i), unsigned_intra_block=is_umr,
            k_windows=(kw_override or INT8_SCALE_LAYOUTS[ScaleFmt.BLK64_FP16][0],),
        )
        centered = (replace(rad, k_window=rad.proven_k_window()) for rad in configs
                    if rad.max_proven_k_window(centered=True))
        best = max(centered, key=lambda r: (r.k_window, r.q_a_max * r.q_w_max, r.base_w, r.base_a),
                   default=None)
        if best is None:
            raise ValueError(f"No proven centered radix configuration for {name!r}")
        core = _radix_codec(parse_codec_expr(mr_tail, -1.0, "id"), best)
    elif "int4" in key or "had4" in key or key == "i4": core = ATOM_INT4
    elif "int6" in key or "had6" in key or key == "i6": core = ATOM_INT6
    elif "int8" in key or "had8" in key or "raw_u8" in key or key == "i8": core = ATOM_INT8
    elif bits_per_elem > 0.0: core = ATOM_INT4 if bits_per_elem <= 4.5 else (ATOM_INT6 if bits_per_elem <= 6.5 else (ATOM_INT8 if bits_per_elem <= 8.5 else (ATOM_WIRE_BF16 if bits_per_elem <= 16.0 else ATOM_FP32)))
    else: raise ValueError(f"Unrecognized codec specification: {name!r}")
    if sparse_k > 0: core = SparseOutlierSplit(sparse_k, 64, sparse_out, core)
    if use_had: return OrthoWrap(RAD_FWHT64_BASIS, core)
    return OrthoWrap(OrthoBasis(OrthoKind.ROTATION, axis=-1, block_size=64), core) if use_rot else core


# 6. Pareto Image Synthesis, Wire Codec Selection, and Compositional Helpers
@dataclass(frozen=True)
class IntervalSupport:
    full_plane: bool = False


@dataclass(frozen=True)
class LowRankSupport:
    rank: int


@dataclass(frozen=True)
class TopKSupport:
    count: int
    block_size: int


SupportRegion = IntervalSupport | LowRankSupport | TopKSupport


@dataclass(frozen=True)
class BilinearTerm:
    name: str; support: SupportRegion; width: int; total_width: int; codec: CodecExpr
    ortho_bases: tuple[OrthoBasis, ...] = (); gauge_alpha: float = 0.0; gauge_folded: bool = True
    radix_spec: RadixSpec | None = None; stage_idx: int = 0; k_outliers: int = 0; rank_r: int = 0; energy_frac: float = 1.0
    k_start: int = 0
    source_indices: tuple[int, ...] = ()
    @property
    def width_frac(self) -> float: return float(self.width) / float(max(1, self.total_width))
    @property
    def is_hadamard(self) -> bool: return any(b.is_hadamard for b in self.ortho_bases)

@dataclass(frozen=True)
class BilinearTermExpr:
    source: CodecExpr; terms: tuple[BilinearTerm, ...]; total_width: int = 4096
    first_order_residuals: tuple[tuple[int, int], ...] = ()
    @property
    def is_multi_stratum(self) -> bool: return sum(1 for t in self.terms if isinstance(t.support, IntervalSupport) and not t.support.full_plane) > 1

@dataclass(frozen=True)
class BilinearProduct:
    a_idx: int
    w_idx: int
    a_coarse: bool
    w_coarse: bool
    k_support: tuple[int, ...]
    radix_spec: RadixSpec | None


def enumerate_bilinear_products(
    a_terms: Sequence[BilinearTerm], w_terms: Sequence[BilinearTerm], *,
    a_residuals: Sequence[tuple[int, int]] = (), w_residuals: Sequence[tuple[int, int]] = (),
    matched_stages: bool = False,
) -> tuple[BilinearProduct, ...]:
    return _bilinear_products(tuple(a_terms), tuple(w_terms), tuple(a_residuals), tuple(w_residuals), matched_stages)


@lru_cache(maxsize=2048)
def _bilinear_products(a_terms, w_terms, a_residuals, w_residuals, matched_stages):
    def support(term):
        return term.source_indices or range(term.k_start, term.k_start + term.width)
    a_res = {res for _, res in a_residuals}
    w_res = {res for _, res in w_residuals}
    products = []
    for i, a in enumerate(a_terms):
        for j, w in enumerate(w_terms):
            residual_a, residual_w = i in a_res, j in w_res
            if residual_a and residual_w:
                continue
            if matched_stages and not (residual_a or residual_w) and a.stage_idx != w.stage_idx:
                continue
            if not a.source_indices and not w.source_indices:
                overlap = range(max(a.k_start, w.k_start), min(a.k_start+a.width, w.k_start+w.width))
            else:
                overlap = sorted(set(support(a)).intersection(support(w)))
            if not overlap:
                continue
            a_coarse = residual_w and w.radix_spec is not None
            w_coarse = residual_a and a.radix_spec is not None
            radix = a.radix_spec.transpose() if w_coarse else w.radix_spec
            products.append(BilinearProduct(i, j, a_coarse, w_coarse, tuple(overlap), radix))
    return tuple(products)


@dataclass(frozen=True)
class BilinearPairSpec:
    a_expr: CodecExpr; w_expr: CodecExpr; active_pairs: tuple[tuple[int, int], ...]
    coupled_mse: float; coupled_snr_db: float; coupled_kl: float; total_us: float
    total_bpe: float; mma_operand: HwOperand; basis_cancelled: bool
    measured_contraction: bool = False
    hessian_trace: float = 1.0

@dataclass(frozen=True)
class ChainHomomorphicCost:
    stay_encoded_us: float; premature_decode_us: float; premature_decode_penalty_us: float
    stratum_decode_steps: tuple[tuple[str, tuple[int, ...]], ...]
    stratum_homomorphic_ratios: tuple[tuple[str, float], ...]

@dataclass(frozen=True)
class OperandTupleChoice:
    act_codec: CodecExpr; weight_codec: CodecExpr; total_bpe: float; coupled_snr_db: float
    coupled_kl: float; total_us: float; mma_operand: HwOperand; basis_cancelled: bool


def to_bilinear_terms(expr: CodecExpr, *, total_width: int | None = None, channel_energies: Sequence[float] | None = None) -> BilinearTermExpr:
    root = unwrap_codec_transforms(expr).core
    split_width = (root.k_total or len(root.perm_indices)) if isinstance(root, BlockSplitSum) else 0
    tw = total_width or split_width or 4096
    ordered_e = tuple(float(x) for x in channel_energies) if channel_energies is not None else ()
    if ordered_e and len(ordered_e) != tw:
        raise ValueError(f"Expected {tw} channel energies, got {len(ordered_e)}")
    tot_e, out = sum(ordered_e), []
    first_order_residuals: list[tuple[int, int]] = []
    _tag = lambda nm, sfx: f"{nm}:{sfx}" if nm else sfx

    def _emit(sub: CodecExpr, name: str, sup: SupportRegion, w: int, e_off: int, e_frac: float, bases: tuple[OrthoBasis, ...], ga: float, gf: bool, stage: int, cols: tuple[int, ...] = ()) -> None:
        unw = unwrap_codec_transforms(sub)
        nb, nga, ngf, core = bases + unw.ortho_bases, (unw.gauges[-1].alpha if unw.gauges else ga), (all(g.folded_into_norm for g in unw.gauges) if unw.gauges else gf), unw.core
        def emit_term(term: BilinearTerm) -> None:
            out.append(replace(term, k_start=e_off, source_indices=cols))

        if isinstance(core, BlockSplitSum):
            if not (active := [s for s in core.strata if int(s.width) > 0]): return
            sw_sum = max(1, sum(int(s.width) for s in active))
            perm = core.k_permutation(w)
            if perm and not cols and not e_off:
                src = perm
            else:
                src = cols or range(e_off, e_off + w)
                if perm:
                    src = tuple(src[i] for i in perm)
            intervals = resolve_k_axis_block_split_strata(core, w)
            cur = 0
            for i, s in enumerate(active):
                sw = intervals[i][1] if intervals is not None else (int(s.width) if sw_sum == w else max(1, int(round(w * float(s.width) / float(sw_sum)))))
                lane_ids = src[cur : cur + sw]
                ef = (sum(ordered_e[j] for j in lane_ids) / tot_e if tot_e else 0.0) if ordered_e else e_frac * sw / w
                _emit(s.codec, _tag(name, s.name), IntervalSupport(), sw, e_off + cur, ef, nb, nga, ngf, stage, lane_ids if cols or perm else ())
                cur += sw
        elif isinstance(core, SparseOutlierSplit):
            k_o = max(0, int(core.k_outliers))
            et = min(1.0, float(k_o) / float(max(1, int(core.block_size))))
            emit_term(BilinearTerm(_tag(name, f"sp{k_o}"), TopKSupport(k_o, core.block_size), w, tw, core.outlier, nb, nga, ngf, None, stage, k_o, 0, e_frac * et))
            _emit(core.bulk, _tag(name, "bulk"), sup, w, e_off, e_frac * (1.0 - et), nb, nga, ngf, stage, cols)
        elif isinstance(core, ResidualCode):
            base_idx = len(out)
            _emit(core.base, _tag(name, f"s{stage}"), sup, w, e_off, e_frac, nb, nga, ngf, stage, cols)
            bb_m, eb_m, _, _ = _leaf_moments(core.base, inside_basis=any(b.is_hadamard for b in nb), k_dim=w if core.is_bilinear_i8 else None)
            if core.is_bilinear_i8:
                res_idx = len(out)
                _emit(core.bilinear_residual_codec, _tag(name, f"res{stage+1}"), IntervalSupport(full_plane=True), w, e_off, e_frac * (eb_m + bb_m**2), nb, nga, ngf, stage + 1, cols)
                first_order_residuals.append((base_idx, res_idx))
            else:
                res_ef = e_frac * min(0.25, max(1e-7, eb_m + bb_m * bb_m))
                if int(core.rank_r) > 0:
                    emit_term(BilinearTerm(_tag(name, f"res{stage+1}"), LowRankSupport(core.rank_r), w, tw, core.residual, nb, nga, ngf, None, stage + 1, 0, int(core.rank_r), res_ef))
                else:
                    _emit(core.residual, _tag(name, f"res{stage+1}"), IntervalSupport(full_plane=True), w, e_off, res_ef, nb, nga, ngf, stage + 1, cols)
        elif isinstance(core, SubspaceSplitSum):
            f = min(1.0, float(core.rank_r) / max(1.0, float(core.k_total or w)))
            emit_term(BilinearTerm(_tag(name, "sub"), LowRankSupport(core.rank_r), w, tw, core.subspace, nb, nga, ngf, None, stage, 0, int(core.rank_r), e_frac * f))
            _emit(core.complement, _tag(name, "comp"), sup, w, e_off, e_frac * (1.0 - f), nb, nga, ngf, stage, cols)
        elif isinstance(core, StreamLutCode) and int(core.stages) > 1:
            st_leaf = replace(core, stages=1)
            for i in range(int(core.stages)):
                emit_term(BilinearTerm(_tag(name, f"rvq{i}"), IntervalSupport(full_plane=True), w, tw, st_leaf, nb, nga, ngf, None, stage + i, 0, 0, e_frac * (0.05 ** i)))
        elif isinstance(core, MixedRadixPack):
            emit_term(BilinearTerm(name or "mr", sup, w, tw, core, nb, nga, ngf, core.radix_spec, stage, 0, 0, e_frac))
        elif isinstance(core, OzakiCrtCode):
            emit_term(BilinearTerm(name or "ozaki3", sup, w, tw, core, nb, nga, ngf, None, stage, 0, 0, e_frac))
        elif isinstance(core, RecurrentCarryCodec):
            _emit(core.base, _tag(name, "base"), sup, w, e_off, e_frac, nb, nga, ngf, stage, cols)
            _emit(core.carry, _tag(name, "carry"), IntervalSupport(full_plane=True), w, e_off, e_frac * 0.01, nb, nga, ngf, stage + 1, cols)
        elif isinstance(core, KVCacheCodec):
            hf = core.hot_fraction; hw = max(1, int(round(w * hf)))
            _emit(core.hot, _tag(name, "hot"), "seq_window", hw, e_off, e_frac * hf, nb, nga, ngf, stage, cols)
            _emit(core.cold, _tag(name, "cold"), "seq_window", max(1, w - hw), e_off, e_frac * (1.0 - hf), nb, nga, ngf, stage, cols)
        else:
            emit_term(BilinearTerm(name or "main", sup, w, tw, core, nb, nga, ngf, None, stage, 0, 0, e_frac))

    _emit(expr, "", IntervalSupport(), tw, 0, 1.0, (), 0.0, True, 0)
    return BilinearTermExpr(expr, tuple(out), tw, tuple(first_order_residuals))


def term_homomorphic_classes(expr: CodecExpr, monoid_kind: MonoidKind | MonoidCombineIR | PureMonoid, *, block_scalar_gain: bool = True, total_width: int = 4096) -> tuple[tuple[BilinearTerm, HomomorphismClass], ...]:
    mp = classify_monoid_algebra(monoid_kind)
    res: list[tuple[BilinearTerm, HomomorphismClass]] = []
    for t in to_bilinear_terms(expr, total_width=total_width).terms:
        has_rot = any(b.is_hadamard or b.kind == OrthoKind.ROTATION for b in t.ortho_bases)
        if not mp.is_known or mp.is_matrix_scan: cls = HomomorphismClass.DECODE_ONLY
        elif mp.is_overwrite: cls = HomomorphismClass.EXACT
        elif mp.is_nonlinear_coord:
            bad = has_rot or t.radix_spec is not None or isinstance(t.support, (TopKSupport, LowRankSupport)) or (isinstance(t.codec, CodecAtom) and t.codec.kind == AtomKind.RVQ_27B) or (isinstance(t.codec, StreamLutCode) and (t.codec.group_dim > 1 or t.codec.lattice_coset or t.codec.entropy_wrap))
            cls = HomomorphismClass.DECODE_ONLY if bad else HomomorphismClass.EXACT
        elif (mp.is_affine_scan and (has_rot or t.rank_r > 0) and not block_scalar_gain) or (mp.is_welford and t.gauge_alpha != 0.0 and not t.gauge_folded):
            cls = HomomorphismClass.DECODE_ONLY
        else: cls = HomomorphismClass.FRAME_EQUIVARIANT if has_rot else HomomorphismClass.EXACT
        res.append((t, cls))
    return tuple(res)


def price_chain_homomorphic_flow(
    expr: CodecExpr, op_chain: Sequence[tuple[TileOp, str]], *, node_arch: str | NodeArch = M5_ULTRA_NODE,
    num_elems: int = 256 * 4096, link_gbs: float = 0.0, channel_energies: Sequence[float] | None = None, total_width: int = 4096,
) -> ChainHomomorphicCost:
    node, n_el = resolve_target_node(node_arch), max(1, int(num_elems))
    dram_b_us = max(1e-6, float(node.total_dram_bw_gbs) * 1e3)
    link_b_us = max(1e-6, float(link_gbs) * 1e3) if link_gbs > 0.0 else 0.0
    stay_us, prem_us, dec_steps_out, hom_ratios_out = 0.0, 0.0, [], []
    for t in to_bilinear_terms(expr, total_width=total_width, channel_energies=channel_energies).terms:
        el_t, st = float(n_el) * t.width_frac, codec_expr_structure(t.codec)
        if t.is_hadamard: st = replace(st, basis_ops_per_elem=18.0)
        enc_g, dec_g = derive_codec_bw(node, st, basis_hoisted=False)
        bpe_t, raw_b = effective_bpe(t.codec), el_t * 2.0
        coded_b = el_t * (bpe_t / 8.0)
        t_dec_one = 0.0 if (bpe_t >= 16.0 and not t.is_hadamard) else (raw_b / max(1e-6, dec_g * 1e3))
        t_enc_one = 0.0 if (bpe_t >= 16.0 and not t.is_hadamard) else (raw_b / max(1e-6, enc_g * 1e3))
        encoded, dec_steps, hom_ok = True, [], 0
        for step_i, (top, mk) in enumerate(op_chain):
            mk_l = mk.strip().lower()
            mp = classify_monoid_algebra(mk_l)
            is_comm = isinstance(top, TransferOp)
            bw_use = link_b_us if (is_comm and link_b_us > 0.0) else dram_b_us
            if (isinstance(top, PointwiseOp) and not top.is_linear_in_basis) or mp.is_nonlinear_coord:
                cls = HomomorphismClass.DECODE_ONLY if (t.is_hadamard or bpe_t < 16.0 or t.radix_spec is not None) else HomomorphismClass.EXACT
            elif isinstance(top, (ContractOp, Stream2COp)) or (isinstance(top, RowFoldOp) and top.is_euclidean_norm):
                cls = HomomorphismClass.FRAME_EQUIVARIANT if t.is_hadamard else HomomorphismClass.EXACT
            else:
                cls = term_homomorphic_classes(OrthoWrap(t.ortho_bases[0], t.codec) if t.is_hadamard else t.codec, mk_l or "c0_sum")[0][1]
            if cls != HomomorphismClass.DECODE_ONLY:
                hom_ok += 1
                if not encoded and is_comm and link_b_us > 0.0 and (t_enc_one + coded_b / link_b_us) < (raw_b / link_b_us):
                    stay_us += t_enc_one; encoded = True
                stay_us += (coded_b if encoded else raw_b) / bw_use
            else:
                if encoded: stay_us += t_dec_one; dec_steps.append(step_i); encoded = False
                stay_us += raw_b / bw_use
            prem_us += raw_b / bw_use
        prem_us += t_dec_one
        dec_steps_out.append((t.name, tuple(dec_steps)))
        hom_ratios_out.append((t.name, round(float(hom_ok) / float(max(1, len(op_chain))), 3)))
    return ChainHomomorphicCost(round(stay_us, 4), round(prem_us, 4), round(max(0.0, prem_us - stay_us), 4), tuple(dec_steps_out), tuple(hom_ratios_out))


def evaluate_bilinear_pair(
    a_expr: CodecExpr, w_expr: CodecExpr, *, node_arch: str | NodeArch = M5_ULTRA_NODE,
    m: int = 8, n: int = 4096, k: int = 4096, trunc_stage: int | None = None,
    channel_energies: Sequence[float] | None = None, tensor_moments_a: TensorMoments | None = None,
    tensor_moments_w: TensorMoments | None = None, depth_L: int = 3, temperature: float = 0.7,
) -> BilinearPairSpec:
    node = resolve_target_node(node_arch)
    score = _bilinear_scorer(node, m, n, k, trunc_stage, channel_energies, tensor_moments_a, tensor_moments_w, depth_L, temperature)
    return score(a_expr, w_expr)


def _bilinear_scorer(node, m, n, k, trunc_stage, channel_energies, tensor_moments_a, tensor_moments_w, depth_L, temperature):
    energies = tuple(channel_energies) if channel_energies is not None else ()
    total_energy = math.fsum(energies)
    prepared = {}
    geometries = {}
    layouts = []

    def prepare(expr):
        key = id(expr)
        if key not in prepared:
            terms = to_bilinear_terms(expr, total_width=k, channel_energies=channel_energies)
            geometry = (tuple((t.source_indices, t.k_start, t.width, t.stage_idx) for t in terms.terms),
                        terms.first_order_residuals)
            index = geometries.setdefault(geometry, len(layouts))
            if index == len(layouts):
                layouts.append(terms)
            prepared[key] = terms, index, effective_bpe(expr)
        return prepared[key]

    def calibrated_blocks(moments, overlap):
        if moments is None or not moments.has_block_mse or moments.block_size * len(moments.block_energy_fracs) != k:
            return None
        return _complete_blocks(overlap, moments.block_size)

    @cache
    def local_moments(weight, blocks):
        moments = tensor_moments_w if weight else tensor_moments_a
        if blocks is None:
            return moments
        return moments.slice_for_blocks(blocks) if blocks else None

    @cache
    def intersections(a, w, matched):
        ta, tw = layouts[a], layouts[w]
        products = enumerate_bilinear_products(ta.terms, tw.terms, a_residuals=ta.first_order_residuals,
                                               w_residuals=tw.first_order_residuals, matched_stages=matched)
        rows = []
        for product in products:
            overlap = product.k_support
            if total_energy:
                norm = math.sqrt(math.fsum(energies[c] for c in overlap) / total_energy)
            else:
                norm = math.sqrt(len(overlap) / k) if not energies else 0.0
            rows.append((product.a_idx, product.w_idx, len(overlap), norm,
                         calibrated_blocks(tensor_moments_a, overlap), calibrated_blocks(tensor_moments_w, overlap)))
        return tuple(rows)

    @cache
    def epsilon(expr, width, weight, blocks, bases=None):
        moments = local_moments(weight, blocks)
        return math.sqrt(evaluate_operator_moments(expr, tensor_moments=moments, partner_bases=bases, k_dim=width).rel_mse())

    @cache
    def price(expr, width, cancel):
        cost = derive_local_linear_cost(node, codec_expr_structure(expr), m, n, width, basis_hoisted=cancel)
        return best_hw_operand_for_codec(expr, node), cost.time_us

    def score(a_expr, w_expr):
        ta, ia, ba = prepare(a_expr)
        tw, iw, bw = prepare(w_expr)
        products = intersections(ia, iw, a_expr == w_expr)
        active_pairs, error_norms, tot_us, basis_all_cancel, best_op = [], [], 0.0, True, HwOperand.BF16
        for i, j, width, support_norm, a_blocks, w_blocks in products:
            at, wt = ta.terms[i], tw.terms[j]
            if trunc_stage is not None and at.stage_idx + wt.stage_idx > int(trunc_stage):
                error_norms.append(support_norm)
                continue
            active_pairs.append((i, j))
            a_ex = OrthoWrap(at.ortho_bases[0], at.codec) if at.is_hadamard else at.codec
            w_ex = OrthoWrap(wt.ortho_bases[0], wt.codec) if wt.is_hadamard else wt.codec
            eps_a = epsilon(a_ex, at.width, False, a_blocks)
            eps_w = epsilon(w_ex, wt.width, True, w_blocks, at.ortho_bases or None)
            error_norms.append(support_norm * (eps_a + eps_w + eps_a * eps_w))
            b_cancel = (at.ortho_bases == wt.ortho_bases) or (not at.is_hadamard and not wt.is_hadamard)
            basis_all_cancel = basis_all_cancel and b_cancel
            c_op, time_us = price(w_ex, width, b_cancel)
            if c_op in (HwOperand.FP4, HwOperand.I8, HwOperand.FP8):
                best_op = c_op
            tot_us += time_us
        coupled_mse = math.fsum(error_norms) ** 2
        kl = calibrate_kl_from_mse(coupled_mse, temperature=temperature, depth_L=depth_L)
        return BilinearPairSpec(a_expr, w_expr, tuple(active_pairs), coupled_mse,
                                round(-10 * math.log10(max(coupled_mse, 1e-30)), 2), kl,
                                round(tot_us, 3), round(ba + bw, 3), best_op, basis_all_cancel)

    return score


@dataclass(frozen=True)
class CodecFrontierPoint:
    expr: CodecExpr; bpe: float; snr_db: float; kl: float; time_us: float; lyapunov_shift: float; bulk_bpe: float
    relative_mse: float | None = None


def _default_codec_cost_vector(pt: CodecFrontierPoint) -> tuple[float, ...]:
    return (pt.time_us, pt.bpe, pt.kl)


def pareto_nondominated(
    items: Sequence[_T], cost_fn: Callable[[_T], Sequence[float]], *, eps: float = 1e-12,
) -> list[_T]:
    """Return the exact N-dimensional Pareto-nondominated subset under an arbitrary cost-vector functor."""
    if not len(items):
        return []
    from .native_frontier import survivor_indices
    return [items[i] for i in survivor_indices((cost_fn(it) for it in items), eps)]


def select_by_cost_vector(
    pts: Sequence[_T],
    cost_fn: Callable[[_T], Sequence[float]],
    *,
    constraint_fn: Callable[[_T], bool] | None = None,
) -> _T:
    """Select the lexicographically optimal nondominated point for any caller-supplied cost-vector functor."""
    if not pts:
        raise NoFeasiblePlanError("Empty candidate frontier")
    pool = [p for p in pts if constraint_fn(p)] if constraint_fn is not None else list(pts)
    if not pool:
        raise NoFeasiblePlanError("No candidate satisfies caller constraint_fn")
    nd = pareto_nondominated(pool, cost_fn)
    return min(nd, key=lambda p: tuple(float(v) for v in cost_fn(p)))


@dataclass(frozen=True)
class WaterfillingBreakpoint:
    """One piecewise-constant interval ``[lam_lo, lam_hi)`` on the exact Lagrangian lower hull."""
    lam_lo: float; lam_hi: float; codec_idx: int; codec: CodecExpr
    resource_cost: float; unit_distortion: float


@dataclass(frozen=True)
class WaterfillingBreakpointTable:
    """Exact algebraically derived closed-loop online codec dispatch table.

    Maps any live block's effective Lagrangian slope ``eff_lam = lam * e_b * d_scale``
    to its exact Pareto-optimal ``CodecExpr`` in ``O(log K)``, and supports exact
    closed-loop ``dispatch_blocks_online`` bisecting ``lam`` to guarantee
    ``sum_b e_b * d_scale_b * d(codec_b) <= max_kl`` under arbitrary runtime outlier shifts.
    """
    node_sku: str
    block_size: int
    resource_name: str
    breakpoints: tuple[WaterfillingBreakpoint, ...]
    candidate_codecs: tuple[CodecExpr, ...]
    critical_lambdas: tuple[float, ...]
    target_kl: float = 1e-4
    depth_L: int = 3
    temperature: float = 0.7

    def select_for_effective_lambda(self, eff_lam: float) -> CodecExpr:
        """Return the exact hull-optimal ``CodecExpr`` for effective slope ``eff_lam`` in O(log K)."""
        if not self.breakpoints:
            raise NoFeasiblePlanError("Empty WaterfillingBreakpointTable")
        return self._select_bp(eff_lam).codec

    def _select_bp(self, eff_lam: float) -> WaterfillingBreakpoint:
        x = max(0.0, float(eff_lam))
        lo, hi = 0, len(self.breakpoints) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if x >= self.breakpoints[mid].lam_hi:
                lo = mid + 1
            else:
                hi = mid
        return self.breakpoints[lo]

    def dispatch_blocks_online(
        self,
        block_energies: Sequence[float],
        *,
        max_kl: float | None = None,
        block_distortion_scales: Sequence[float] | None = None,
    ) -> BlockSplitSum:
        """Closed-loop online block-to-codec assignment guaranteeing total KL <= ``max_kl``."""
        nb = len(block_energies)
        if nb <= 0 or not self.breakpoints:
            raise NoFeasiblePlanError("dispatch_blocks_online requires non-empty block_energies and breakpoints")
        if block_distortion_scales is not None and len(block_distortion_scales) != nb:
            raise ValueError(f"block_distortion_scales length {len(block_distortion_scales)} != {nb}")
        tot_e = max(sum(max(0.0, float(e)) for e in block_energies), 1e-24)
        ef = [max(0.0, float(e)) / tot_e for e in block_energies]
        ds = [max(1e-6, float(s)) for s in block_distortion_scales] if block_distortion_scales is not None else [1.0] * nb
        weights = [ef[b] * ds[b] for b in range(nb)]
        kl_cap = float(self.target_kl if max_kl is None else max_kl)

        def _eval_lam(lam: float) -> tuple[float, list[WaterfillingBreakpoint]]:
            bps = [self._select_bp(lam * weights[b]) for b in range(nb)]
            kl_tot = sum(weights[b] * bps[b].unit_distortion for b in range(nb))
            return kl_tot, bps

        cand_lams: list[float] = [0.0]
        for b in range(nb):
            wb = weights[b]
            if wb <= 1e-18:
                continue
            for crit in self.critical_lambdas:
                cand_lams.append((crit / wb) * (1.0 + 1e-9))
        cand_lams = sorted(set(cand_lams))
        lo, hi = 0, len(cand_lams) - 1
        chosen_bps = _eval_lam(cand_lams[-1])[1]
        if _eval_lam(cand_lams[0])[0] <= kl_cap + 1e-12:
            chosen_bps = _eval_lam(cand_lams[0])[1]
        elif _eval_lam(cand_lams[-1])[0] <= kl_cap + 1e-12:
            while lo < hi:
                mid = (lo + hi) // 2
                if _eval_lam(cand_lams[mid])[0] <= kl_cap + 1e-12:
                    hi = mid
                else:
                    lo = mid + 1
            chosen_bps = _eval_lam(cand_lams[lo])[1]

        by_idx: dict[int, list[int]] = {}
        for b, bp in enumerate(chosen_bps):
            by_idx.setdefault(bp.codec_idx, []).append(b)
        bp_by_ci = {bp.codec_idx: bp for bp in self.breakpoints}
        ordered = sorted(by_idx.items(), key=lambda kv: (bp_by_ci[kv[0]].unit_distortion, -bp_by_ci[kv[0]].resource_cost))
        ak = max(1, int(self.block_size))
        norm_g = [(ci, tuple(sorted(blks, key=lambda bb: -weights[bb]))) for ci, blks in ordered]
        return _build_blocksplit_from_groups(norm_g, {ci: bp.codec for ci, bp in bp_by_ci.items()}, ak, nb * ak)


def _stratum_names(n_strata: int) -> tuple[str, ...]:
    return ("hi", "mid", "bulk") if n_strata == 3 else (("hi", "bulk") if n_strata == 2 else tuple(f"s{i}" for i in range(n_strata)))


def _build_blocksplit_from_groups(
    norm_groups: Sequence[tuple[int, tuple[int, ...]]],
    codecs_by_idx: Sequence[CodecExpr] | dict[int, CodecExpr],
    align_k: int,
    k_total: int,
) -> BlockSplitSum:
    perm_cols = tuple(b * align_k + j for _, blks in norm_groups for b in blks for j in range(align_k))
    names = _stratum_names(len(norm_groups))
    strata = tuple(BlockStratum(names[ri], len(blks) * align_k, codecs_by_idx[ci]) for ri, (ci, blks) in enumerate(norm_groups))
    return BlockSplitSum(strata, perm_cols, k_total)


def _hull_critical_slopes(hull: Sequence[tuple[int, float, float]], *, eps: float = 1e-15) -> list[float]:
    return [
        (hull[i + 1][1] - hull[i][1]) / (hull[i][2] - hull[i + 1][2])
        for i in range(len(hull) - 1)
        if hull[i][2] > hull[i + 1][2] + eps and hull[i + 1][1] > hull[i][1]
    ]


def _lower_envelope_hull_indexed(
    items: Sequence[tuple[int, float, float]], *, eps: float = 1e-15,
) -> list[tuple[int, float, float]]:
    """Exact lower convex hull of ``(idx, resource_r, distortion_d)`` points ordered by ascending ``r``."""
    ordered = sorted(items, key=lambda p: (p[1], p[2]))
    hull: list[tuple[int, float, float]] = []
    for idx, r, d in ordered:
        if hull and d >= hull[-1][2] - eps:
            continue
        while len(hull) >= 2:
            _, r0, d0 = hull[-2]
            _, r1, d1 = hull[-1]
            if (d1 - d0) * (r - r1) >= (d - d1) * (r1 - r0):
                hull.pop()
            else:
                break
        hull.append((idx, r, d))
    return hull


def _is_k_local_stratum_codec(expr: CodecExpr) -> bool:
    """True iff ``expr`` is local to a K-axis block stratum (excludes global K-axis decompositions)."""
    core = unwrap_codec_transforms(expr).core
    if isinstance(core, (BlockSplitSum, SubspaceSplitSum)):
        return False
    if isinstance(core, ResidualCode) and int(core.rank_r) > 0:
        return False
    return True


def synthesize_waterfilling_breakpoint_table(
    codec_pool: Sequence[CodecExpr] | None = None,
    *,
    node_arch: str | NodeArch = M5_ULTRA_NODE,
    m: int = 8, n: int = 4096, align_k: int = 64,
    depth_L: int = 3, temperature: float = 0.7,
    tensor_moments: TensorMoments | None = None,
    cost_fn: Callable[[CodecFrontierPoint], Sequence[float]] | None = None,
    resource_fn: Callable[[CodecFrontierPoint], float] | None = None,
    resource_name: str = "time_us",
    target_kl: float = 1e-4,
) -> WaterfillingBreakpointTable:
    """Synthesize the exact piecewise-constant closed-loop ``WaterfillingBreakpointTable`` for runtime consumption.

    When ``codec_pool`` is omitted, derives the candidate strata directly from the single
    compositional polycodec solver ``solve_compositional_codec_dp`` for ``node_arch``
    (zero hardcoded or cherry-picked codec lists).
    """
    args = (None if codec_pool is None else tuple(codec_pool), resolve_target_node(node_arch),
            m, n, align_k, depth_L, temperature, resource_name, target_kl)
    if tensor_moments is None and cost_fn is None and resource_fn is None:
        return _static_breakpoints(*args)
    return _build_breakpoints(*args, tensor_moments, cost_fn, resource_fn)


@air_cache(128, 1)
def _static_breakpoints(*args):
    return _build_breakpoints(*args, None, None, None)


def _build_breakpoints(codec_pool, node_arch, m, n, align_k, depth_L, temperature, resource_name,
                       target_kl, tensor_moments, cost_fn, resource_fn):
    node, ak = resolve_target_node(node_arch), max(1, int(align_k))
    eff_cost_fn = cost_fn or _default_codec_cost_vector
    if codec_pool is None:
        dp_pts = solve_compositional_codec_dp(
            node, tensor_moments=tensor_moments, depth_L=depth_L, temperature=temperature,
            m=m, n=n, k=ak, cost_fn=cost_fn,
        )
        eff_pool: Sequence[CodecExpr] = tuple(p.expr for p in dp_pts if _is_k_local_stratum_codec(p.expr))
    else:
        eff_pool = codec_pool
    if not eff_pool:
        raise NoFeasiblePlanError("synthesize_waterfilling_breakpoint_table requires non-empty codec_pool")
    pts: list[CodecFrontierPoint] = []
    for c in eff_pool:
        bpe, snr, kl_c, tus = evaluate_codec_expr(
            c, tensor_moments=tensor_moments, m=m, n=n, k=ak, node_arch=node,
            basis_hoisted=True, depth_L=depth_L, temperature=temperature, write_output=False,
        )
        pts.append(CodecFrontierPoint(c, bpe, snr, kl_c, max(1e-6, tus - node.launch_alpha_us), 0.0, round(bulk_bpe_of(c), 3)))
    nd = pareto_nondominated(pts, eff_cost_fn)
    eff_r_fn = resource_fn or (lambda p: float(eff_cost_fn(p)[0]))
    hull = _lower_envelope_hull_indexed([(i, float(eff_r_fn(p)), float(eff_cost_fn(p)[-1])) for i, p in enumerate(nd)])
    if not hull:
        raise NoFeasiblePlanError("Empty lower envelope hull for WaterfillingBreakpointTable")
    crits = _hull_critical_slopes(hull)
    bps: list[WaterfillingBreakpoint] = []
    for i, (ci, r_v, d_v) in enumerate(hull):
        l_lo = 0.0 if i == 0 else crits[i - 1]
        l_hi = math.inf if i + 1 == len(hull) else crits[i]
        bps.append(WaterfillingBreakpoint(l_lo, l_hi, ci, nd[ci].expr, r_v, d_v))
    return WaterfillingBreakpointTable(
        node_sku=node.sku_id, block_size=ak, resource_name=resource_name,
        breakpoints=tuple(bps), candidate_codecs=tuple(p.expr for p in nd),
        critical_lambdas=tuple(crits), target_kl=float(target_kl),
        depth_L=int(depth_L), temperature=float(temperature),
    )


def _waterfilling_assignments(
    resources: Sequence[float], distortion: Iterable[Sequence[float]],
) -> Iterator[tuple[int, ...]]:
    # design/SPEC-13-annotated-program-and-joint-allocation.md
    choices: list[int] = []
    events: list[tuple[float, int, int]] = []
    for block, row in enumerate(distortion):
        hull = _lower_envelope_hull_indexed(
            [(i, r, d) for i, (r, d) in enumerate(zip(resources, row, strict=True))], eps=0.0)
        choices.append(hull[0][0])
        for (_, r0, d0), (index, r1, d1) in zip(hull, hull[1:]):
            events.append(((r1 - r0) / (d0 - d1), block, index))
    yield tuple(choices)
    for _, block, index in sorted(events, key=lambda event: event[0]):
        choices[block] = index
        yield tuple(choices)


def _has_calibrated_partition(tm: TensorMoments | None, width: int, block: int) -> bool:
    return bool(tm is not None and tm.has_block_mse and tm.block_size == block
                and len(tm.block_energy_fracs) * block == width)


def solve_blocksplit_waterfilling(
    channel_energies: Sequence[float], codec_pool: Sequence[CodecExpr], *, k_total: int, target_kl: float = 0.01,
    node_arch: str | NodeArch = M5_ULTRA_NODE, m: int = 8, n: int = 4096, align_k: int = 64,
    depth_L: int = 3, temperature: float = 0.7,
    tensor_moments: TensorMoments | None = None,
    cost_fn: Callable[[CodecFrontierPoint], Sequence[float]] | None = None,
    resource_fns: Sequence[Callable[[CodecFrontierPoint], float]] | None = None,
) -> tuple[BlockSplitSum, ...]:
    """Functional K-axis BlockSplit waterfilling parameterized by an arbitrary cost-vector functor.

    When ``tensor_moments`` carries per-block literal online-weighted MSEs (``has_block_mse``),
    every 64-column block is assigned independently using its literal per-block distortion curve
    ``e_b * d_b(c)`` rather than a uniform whole-matrix scalar guess.
    """
    kt, ak = int(k_total), max(1, int(align_k))
    if kt < 2 * ak or (kt % ak) != 0 or len(channel_energies) != kt or not codec_pool: return ()
    node = resolve_target_node(node_arch)
    nb = kt // ak
    eff_cost_fn = cost_fn or _default_codec_cost_vector
    pts: list[CodecFrontierPoint] = []
    for c in codec_pool:
        bpe, snr, kl_c, tus = evaluate_codec_expr(c, tensor_moments=tensor_moments, m=m, n=n, k=ak, node_arch=node, basis_hoisted=True, depth_L=depth_L, temperature=temperature, write_output=False)
        pts.append(CodecFrontierPoint(c, bpe, snr, kl_c, max(1e-6, tus - node.launch_alpha_us), 0.0, round(bulk_bpe_of(c), 3)))
    # A codec dominated on average can win on any calibrated block.
    # The lower envelope in _waterfilling_assignments prunes per block.
    use_blk_literal = _has_calibrated_partition(tensor_moments, kt, ak)
    pareto_pool = pts if use_blk_literal else pareto_nondominated(pts, eff_cost_fn)
    if len(pareto_pool) < 2: return ()
    if resource_fns is not None:
        r_fns: tuple[Callable[[CodecFrontierPoint], float], ...] = tuple(resource_fns)
    else:
        dim = len(eff_cost_fn(pareto_pool[0]))
        r_fns = tuple((lambda idx: (lambda p: float(eff_cost_fn(p)[idx])))(j) for j in range(max(1, dim - 1)))
    out_splits: list[BlockSplitSum] = []
    if use_blk_literal:
        assert tensor_moments is not None
        blk_ef = [float(e) for e in tensor_moments.block_energy_fracs]
        # Precompute exact literal per-block distortion for every block and Pareto candidate
        d_blk: list[list[float]] = []
        for b in range(nb):
            tm_b = tensor_moments.slice_for_blocks((b,))
            d_blk.append([
                evaluate_operator_moments(p.expr, tensor_moments=tm_b).rel_mse(depth_L=depth_L)
                for p in pareto_pool
            ])
        seen_blk_sig: set[tuple[tuple[tuple[int, ...], CodecExpr], ...]] = set()
        for r_fn in r_fns:
            r_vals = [float(r_fn(p)) for p in pareto_pool]
            for assignment in _waterfilling_assignments(r_vals, ([ef * d for d in row] for ef, row in zip(blk_ef, d_blk, strict=True))):
                by_ci: dict[int, list[int]] = {}
                for b, ci in enumerate(assignment):
                    by_ci.setdefault(ci, []).append(b)
                if len(by_ci) < 2:
                    continue
                # Canonical stratum order: descending (bpe, -kl) so hi -> mid -> bulk
                ordered_groups = sorted(by_ci.items(), key=lambda kv: (-pareto_pool[kv[0]].bpe, pareto_pool[kv[0]].kl))
                # Within each stratum, sort blocks by descending energy share
                norm_groups = [(ci_g, tuple(sorted(blks, key=lambda bb: -blk_ef[bb]))) for ci_g, blks in ordered_groups]
                bsig = tuple((blks, pareto_pool[ci_g].expr) for ci_g, blks in norm_groups)
                if bsig in seen_blk_sig:
                    continue
                seen_blk_sig.add(bsig)
                out_splits.append(_build_blocksplit_from_groups(norm_groups, [p.expr for p in pareto_pool], ak, kt))
        return tuple(out_splits)
    ranked_desc = sorted(range(kt), key=lambda i: float(channel_energies[i]), reverse=True)
    blk_e = [sum(float(channel_energies[ranked_desc[b * ak + j]]) for j in range(ak)) for b in range(nb)]
    tot_e = max(sum(blk_e), 1e-18); blk_ef = [e / tot_e for e in blk_e]
    seen_sig: set[tuple[tuple[int, CodecExpr], ...]] = set(); perm_hi = tuple(ranked_desc)
    for r_fn in r_fns:
        r_vals = [float(r_fn(p)) for p in pareto_pool]
        d_vals = [float(eff_cost_fn(p)[-1]) for p in pareto_pool]
        for assignment in _waterfilling_assignments(r_vals, ([ef * d for d in d_vals] for ef in blk_ef)):
            runs: list[tuple[int, int]] = []
            for ci in assignment:
                if runs and runs[-1][0] == ci: runs[-1] = (ci, runs[-1][1] + ak)
                else: runs.append((ci, ak))
            if len(runs) < 2 or (sig := tuple((w_r, pareto_pool[ci_r].expr) for ci_r, w_r in runs)) in seen_sig: continue
            seen_sig.add(sig)
            names = _stratum_names(len(runs))
            out_splits.append(BlockSplitSum(tuple(BlockStratum(names[ri], w_r, pareto_pool[ci_r].expr) for ri, (ci_r, w_r) in enumerate(runs)), perm_hi, kt))
        hull = _lower_envelope_hull_indexed([(i, r_vals[i], d_vals[i]) for i in range(len(pareto_pool))])
        for h_i in range(len(hull) - 1):
            lo_ci, hi_ci = hull[h_i][0], hull[h_i + 1][0]
            if lo_ci == hi_ci:
                continue
            hi_ex, lo_ex = pareto_pool[hi_ci].expr, pareto_pool[lo_ci].expr
            for n_hi_b in range(1, nb):
                w_hi, w_lo = n_hi_b * ak, (nb - n_hi_b) * ak
                sig = ((w_hi, hi_ex), (w_lo, lo_ex))
                if sig in seen_sig:
                    continue
                seen_sig.add(sig)
                out_splits.append(BlockSplitSum((BlockStratum("hi", w_hi, hi_ex), BlockStratum("bulk", w_lo, lo_ex)), perm_hi, kt))
    return tuple(out_splits)


FP16_EQUIV_KL: float = 1e-4


def is_forbidden_dense_int8_codec(expr: CodecExpr) -> bool:
    """True iff ``expr`` is an uncomposed uniform dense INT8 materialization (native FP8/FP4/INT4/BF16 are legal)."""
    core = unwrap_codec_transforms(expr).core
    if isinstance(core, CodecAtom):
        return core.kind is AtomKind.INT8 and core.scale_fmt is None
    if isinstance(core, BlockSplitSum):
        active = [s for s in core.strata if int(s.width) > 0]
        if not active:
            return False
        if len(active) == 1 or len({s.codec for s in active}) == 1:
            return is_forbidden_dense_int8_codec(active[0].codec)
        return False
    if isinstance(core, SparseOutlierSplit):
        return int(core.k_outliers) <= 0 and is_forbidden_dense_int8_codec(core.bulk)
    if isinstance(core, KVCacheCodec):
        return is_forbidden_dense_int8_codec(core.cold)
    return False


def select_roofline_pareto_optimal(
    pts: Sequence[CodecFrontierPoint], *, max_kl: float = FP16_EQUIV_KL,
    min_snr_db: float | None = None, max_bpe: float | None = None,
    latency_slack_frac: float = 0.02,
) -> CodecFrontierPoint:
    """Select the end-to-end latency roofline winner that Pareto-dominates in KL reduction for free."""
    if not pts:
        raise NoFeasiblePlanError("Empty codec frontier")
    feas = [
        p for p in pts
        if p.kl <= max_kl + 1e-12
        and (min_snr_db is None or p.snr_db >= min_snr_db)
        and (max_bpe is None or p.bpe <= max_bpe + 1e-9)
    ]
    if feas:
        t_min = min(p.time_us for p in feas)
        t_cap = t_min * (1.0 + max(0.0, float(latency_slack_frac))) + 1e-9
        return min((p for p in feas if p.time_us <= t_cap), key=lambda p: (p.kl, p.time_us, p.bpe))
    if max_bpe is not None and (fit := [p for p in pts if p.bpe <= max_bpe + 1e-9]):
        mk = min(p.kl for p in fit)
        near = [p for p in fit if p.kl <= max(mk * 1.25, mk + 5e-4)]
        t_min = min(p.time_us for p in near)
        t_cap = t_min * (1.0 + max(0.0, float(latency_slack_frac))) + 1e-9
        return min((p for p in near if p.time_us <= t_cap), key=lambda p: (p.kl, p.time_us, p.bpe))
    return min(pts, key=lambda p: (p.kl, p.time_us, p.bpe))


def _integer_crt_candidates(
    arch: NodeArch, k: int, *, phase_bits: int, complex_support: bool,
) -> Iterator[OzakiCrtCode]:
    # design/SPEC-13-annotated-program-and-joint-allocation.md
    mma = arch.primary_cu.mma_for(HwOperand.I8)
    if mma is None:
        return
    lane = ATOM_SPEC_BY_NAME[AtomKind.INT8.value].bitwidth
    sizes = {OzakiCrtCode.block_size}
    if arch.supports_isa("apple_nax"):
        from .hardware_model import air_capability_for_node
        sizes.add(max(air_capability_for_node(arch).nax_matrix_extents))
    blocks = sorted({ozaki_effective_block_size(k, size) for size in sizes})
    channels = 1 << (phase_bits - 1) if complex_support else 1
    residues = select_ozaki_moduli(mantissa_bits=lane, k_dim=k, phase_bits=phase_bits, hw_max_mod=(1 << lane) - 1,
                                    num_moduli=mma.acc_bits // lane)
    for count in range(1, len(residues) + 1):
        moduli = residues[:count]
        for block in blocks:
            limit = ozaki_safe_mantissa_qmax(math.prod(moduli), block, active_channels=channels)
            for bits in sorted({(limit + 1).bit_length() - 1, limit.bit_length()} - {0}):
                yield OzakiCrtCode(moduli=moduli, mantissa_bits=bits, block_size=block, phase_bits=phase_bits,
                                   unsigned_intra_block=phase_bits == 1, is_complex=complex_support)


def _enumerate_single_stratum_polycodecs(
    arch: NodeArch, *, is_link: bool, basis: OrthoBasis, rm: RoundingMode,
    nt: int, kt: int, tensor_moments: TensorMoments | None,
) -> tuple[list[CodecExpr], list[CodecExpr]]:
    """Single orthogonal compositional polycodec grammar returning ``(composed_cands, stratum_boundary_atoms)``.

    Applies each algebraic combinator (Basis/Gauge, SparseOutlierSplit, full-rank ResidualCode,
    low-rank SVD ResidualCode, SubspaceSplitSum) uniformly over the leaf alphabet with zero
    duplicated or cherry-picked per-family loops.
    """
    has_norm_gauge = bool(tensor_moments is not None and tensor_moments.is_measured and tensor_moments.norm_dynamic_range > 1.001)
    norm_has_neg = bool(tensor_moments.norm_has_neg) if tensor_moments is not None else False
    log_cands: tuple[CodecExpr, ...] = (
        LogRangeCode(4, 64, norm_has_neg, 32.0), LogRangeCode(6, 64, norm_has_neg, 32.0),
        LogRangeCode(8, 0, norm_has_neg, 0.0), LogRangeCode(8, 64, norm_has_neg, 32.0),
        LogRangeCode(10, 0, norm_has_neg, 0.0), LogRangeCode(10, 64, norm_has_neg, 32.0),
        LogRangeCode(12, 0, norm_has_neg, 0.0),
    )
    norm_cands: tuple[CodecExpr, ...] = (LogRangeCode(8, 64, norm_has_neg, 32.0), LogRangeCode(8, 0, norm_has_neg, 0.0), LogRangeCode(6, 64, norm_has_neg, 32.0))
    _g_fold = (lambda ex: DiagonalGauge(ex, 1.0, True)) if not is_link else (lambda ex: ex)
    _g_unfold = (lambda ex, nc: DiagonalGauge(ex, 0.0, False, norm_codec=nc, fused_inline=True)) if not is_link else (lambda ex, nc: ex)
    fold_bad = bool(tensor_moments is not None and tensor_moments.is_measured and max(tensor_moments.fold_distortion_ratio_raw, tensor_moments.fold_distortion_ratio_rot) > 2.0)
    _g = (lambda ex: _g_unfold(ex, norm_cands[0])) if (has_norm_gauge and fold_bad) else _g_fold
    sfmt = ScaleFmt.BLK64_FP16 if is_link else ScaleFmt.PER_ROW_FP32
    lut4_i8, lut2_i8 = StreamLutCode(4, 1, 1, ExecCodomain.I8, True, scale_fmt=sfmt), StreamLutCode(2, 1, 1, ExecCodomain.I8, True, scale_fmt=sfmt)
    lut2_g64 = StreamLutCode(2, 1, 1, ExecCodomain.I8, True, scale_fmt=ScaleFmt.BLK64_FP16)
    lut3_g64 = StreamLutCode(3, 1, 1, ExecCodomain.I8, True, scale_fmt=ScaleFmt.BLK64_FP16)
    rvq2_4b = StreamLutCode(4, 1, 2, ExecCodomain.I8, True, scale_fmt=ScaleFmt.BLK64_FP16)
    rvq2_2b = StreamLutCode(2, 1, 2, ExecCodomain.I8, True, scale_fmt=ScaleFmt.BLK64_FP16)
    rvq3_2b = StreamLutCode(2, 1, 3, ExecCodomain.I8, True, scale_fmt=ScaleFmt.BLK64_FP16)

    l0_atoms: list[CodecExpr] = [a.with_rounding(rm) if isinstance(a, CodecAtom) else a for a in (ATOM_INT4, ATOM_INT4_ASYM, ATOM_FP4_E2M1, lut4_i8, lut3_g64, lut2_g64, lut2_i8, ATOM_LUT4_16, rvq2_2b, rvq3_2b, rvq2_4b, ATOM_INT6, ATOM_INT8, ATOM_FP8_E4M3, ATOM_WIRE_BF16)]
    if not is_link and nt >= 256 and kt >= 64:
        l0_atoms.append(StreamLutCode(4, 64, 1, ExecCodomain.I8, False, scale_fmt=ScaleFmt.PER_ROW_FP32))
    if not is_link:
        l0_atoms.extend(_integer_crt_candidates(arch, kt, phase_bits=1, complex_support=False))
    if not is_link and (nt == 1 or kt == 1) and tensor_moments is not None and tensor_moments.is_measured and (tensor_moments.norm_log2_span_global > 0.0 or tensor_moments.norm_log2_span_blk64 > 0.0):
        l0_atoms.extend(log_cands)
    if not is_link and nt > 1 and kt >= 64:
        l0_atoms.extend(synthesize_dense_radix_configs(container_bits=(8, 16, 32), max_lanes=8, include_heterogeneous=True))
    if not is_link and arch.supports_mma(HwOperand.I8):
        i8_mma = arch.primary_cu.mma_for(HwOperand.I8)
        bits = ATOM_SPEC_BY_NAME[AtomKind.INT8.value].bitwidth
        best_mr_cfg: dict[tuple[int, int, int, bool], RadixSpec] = {}
        for unsigned in (False, True):
            for rad in synthesize_radix_configs(hw_a_bits=bits, hw_w_bits=bits, acc_bits=i8_mma.acc_bits,
                                                k_windows=(kt,), unsigned_intra_block=unsigned):
                proven = rad.max_proven_k_window(centered=True)
                if nt % rad.col_pack or not proven:
                    continue
                rad = replace(rad, k_window=min(rad.k_window, proven))
                key = (rad.row_pack, rad.col_pack, rad.q_w_max, unsigned)
                current = best_mr_cfg.get(key)
                if current is None or (rad.k_window, rad.q_a_max) > (current.k_window, current.q_a_max):
                    best_mr_cfg[key] = rad
        l0_atoms.extend(_radix_codec(ATOM_INT8, rad) for rad in best_mr_cfg.values())

    outliers = (ATOM_FP8_E4M3, ATOM_WIRE_BF16) if arch.supports_mma(HwOperand.FP8) else (ATOM_WIRE_BF16, ATOM_FP8_E4M3)
    hp_stratum: CodecExpr = _g_unfold(outliers[0].with_rounding(rm), norm_cands[0]) if has_norm_gauge else _g(outliers[0].with_rounding(rm))

    # Combinator 1: Basis/Gauge lifting + Combinator 2: SparseOutlierSplit + Combinator 3: Full-rank ResidualCode
    cands: list[CodecExpr] = []
    stratum_atoms: list[CodecExpr] = [hp_stratum]
    wrapped_bases: list[CodecExpr] = []  # unified base pool for SVD residual & subspace split combinators
    for lv in l0_atoms:
        is_fp4 = isinstance(lv, CodecAtom) and lv.kind == AtomKind.FP4_E2M1
        is_forbid = is_forbidden_dense_int8_codec(lv)
        if not is_forbid:
            cands.append(lv)
            if not is_link:
                cands.append(_g_fold(lv))
                cands.append(_g_fold(OrthoWrap(basis, lv)))
                if has_norm_gauge:
                    for nc in norm_cands:
                        cands.append(_g_unfold(lv, nc))
                        cands.append(_g_unfold(OrthoWrap(basis, lv), nc))
            else:
                cands.append(OrthoWrap(basis, lv))
        if not is_link:
            stratum_atoms.append(_g(lv) if is_fp4 or isinstance(lv, OzakiCrtCode) or (isinstance(lv, CodecAtom) and lv.kind in (AtomKind.BF16, AtomKind.FP8_E4M3)) else _g(OrthoWrap(basis, lv)))

        # Combinator 2: SparseOutlierSplit uniformly over sub-12-bit leaves
        if bulk_bpe_of(lv) < 12.0:
            for ko in (1, 2, 4):
                for oa in outliers:
                    cands.append(_g(OrthoWrap(basis, SparseOutlierSplit(ko, 64, oa, lv))))
                    if not is_link:
                        cands.append(_g(SparseOutlierSplit(ko, 64, oa, OrthoWrap(basis, lv))))
                        if is_fp4:
                            cands.append(_g(SparseOutlierSplit(ko, 64, oa, lv)))
                        if has_norm_gauge:
                            cands.append(_g_unfold(SparseOutlierSplit(ko, 64, oa, lv), norm_cands[0]))

        # Combinator 3: Full-rank 2-pass ResidualCode uniformly over eligible leaves
        lv_bpe = effective_bpe(lv)
        if isinstance(lv, CodecAtom) and lv.kind in (AtomKind.INT4, AtomKind.INT4_ASYM, AtomKind.LUT4_16, AtomKind.INT6):
            cands.append(_g(OrthoWrap(basis, ResidualCode(lv, lut2_g64, 0, nt, kt, not is_link))))
            if lv.kind == AtomKind.INT4:
                cands.append(_g(OrthoWrap(basis, ResidualCode(lv, lv, 0, nt, kt, not is_link))))
        elif is_fp4:
            cands.append(_g(ResidualCode(lv, lut2_g64, 0, nt, kt, not is_link)))
            if not is_link:
                cands.append(ResidualCode(_g(lv), _g(lv), 0, nt, kt, True))
        elif isinstance(lv, CodecAtom) and lv.kind == AtomKind.INT8 and not is_link:
            cands.append(OrthoWrap(basis, ResidualCode(lv, lv, 0, nt, kt, True)))
        elif isinstance(lv, CodecAtom) and lv.kind == AtomKind.BF16:
            cands.append(_g(ResidualCode(lv, ATOM_INT8, 0, nt, kt, not is_link)))
        elif isinstance(lv, MixedRadixPack) and not lv.carry_free_mma and lv_bpe <= 5.75:
            cands.append(_g(OrthoWrap(basis, ResidualCode(lv, lut2_g64, 0, nt, kt, True))))
        elif isinstance(lv, MixedRadixPack) and lv.carry_free_mma:
            mr_res = _g(OrthoWrap(basis, ResidualCode(lv, lv, 0, nt, kt, True)))
            mr_carry = _g(OrthoWrap(basis, RecurrentCarryCodec(lv, lv, True, 64)))
            cands.extend((mr_res, mr_carry))
            wrapped_bases.extend((mr_res, mr_carry))
            if effective_bpe(mr_res) < 6.0:
                cands.append(_g(OrthoWrap(basis, ResidualCode(ResidualCode(lv, lv, 0, nt, kt, True), lv, 0, nt, kt, True))))

        # Collect uniform wrapped base for SVD-residual & SubspaceSplitSum combinators
        if not is_link:
            if is_fp4:
                wrapped_bases.append(_g(lv))
            elif (
                (isinstance(lv, CodecAtom) and lv.kind in (AtomKind.INT4, AtomKind.INT4_ASYM, AtomKind.LUT4_16, AtomKind.INT6))
                or (lv == rvq2_2b)
                or (isinstance(lv, MixedRadixPack) and not lv.carry_free_mma and 2.5 <= lv_bpe <= 6.8)
                or (isinstance(lv, MixedRadixPack) and lv.carry_free_mma)
            ):
                wrapped_bases.append(_g(OrthoWrap(basis, lv)))

    # Combinator 4: Low-rank SVD ResidualCode & SubspaceSplitSum uniformly over ALL wrapped_bases
    if not is_link:
        ranks_svd = tuple(r for r in (16, 32, 64) if min(nt, kt) >= 128 and r * 4 < min(nt, kt))
        ranks_sub = tuple(r for r in (16, 32, 64) if kt >= 256 and r * 8 <= kt)
        for wb in wrapped_bases:
            wb_bpe = effective_bpe(wb)
            for r in ranks_svd:
                if r <= 32 or wb_bpe <= 6.2:
                    cands.append(ResidualCode(wb, ATOM_INT8, r, nt, kt, True))
            for r in ranks_sub:
                if r <= 32 or wb_bpe <= 5.5:
                    cands.append(SubspaceSplitSum(r, kt, ATOM_INT8, wb, n_total=nt))
                if r <= 32 and wb_bpe <= 5.5:
                    cands.append(SubspaceSplitSum(r, kt, hp_stratum, wb, n_total=nt))
    return cands, stratum_atoms


def solve_compositional_codec_dp(
    node_or_link: str | NodeArch | DirectedLink, *, channel_energies: Sequence[float] | None = None,
    tensor_moments: TensorMoments | None = None, partner_bases: Sequence[OrthoBasis] | None = None,
    depth_L: int = 3, depth_idx: int = 0, temperature: float = 0.7, m: int = 8, n: int = 4096, k: int = 4096,
    bw_gbs: float | None = None, basis_hoisted: bool | None = None, max_lyapunov_shift: float = 0.015,
    op_chain: Sequence[tuple[TileOp, str]] | None = None, require_measured: bool = False,
    node: str | NodeArch | None = None,
    cost_fn: Callable[[CodecFrontierPoint], Sequence[float]] | None = None,
    fastest_split: bool = False,
    pareto_axes: tuple[str, ...] = ("time", "bpe", "error"),
    candidate_filter: Callable[[CodecExpr], bool] | None = None,
    max_rel_rmse: float | None = None, max_kl: float = math.inf, output_codec: CodecExpr | None = None,
) -> tuple[CodecFrontierPoint, ...]:
    if tensor_moments is not None and (tensor_moments.measured_contraction_mse or tensor_moments.deferred_contraction_mse):
        max_rel_rmse = math.inf if max_rel_rmse is None else max_rel_rmse
        arch = resolve_target_node(node if node is not None else node_or_link)
        constrained = pareto_axes == ("time", "bpe") and math.isfinite(max_rel_rmse) and cost_fn is None and not op_chain
        def solve():
            return _solve_nax_contraction_frontier(
                arch, tensor_moments, m=m, n=n, k=k, max_rel_rmse=max_rel_rmse,
                max_kl=max_kl, temperature=temperature, output_codec=output_codec,
                constrained=constrained, fastest_split=fastest_split, cost_fn=cost_fn, candidate_filter=candidate_filter,
                op_chain=op_chain, channel_energies=channel_energies,
            )
        # Arbitrary callbacks can capture mutable budgets. Do not reuse a
        # frontier across different objectives or continuation programs.
        if cost_fn is not None or candidate_filter is not None or op_chain:
            return solve()
        key = (air_capability_fingerprint(arch), arch, m, n, k, temperature, output_codec, constrained)
        budgets = tensor_moments._contraction_frontiers.setdefault(key, {})
        limits = (max_rel_rmse, max_kl, fastest_split)
        if limits not in budgets:
            # Only a frontier retaining error can answer a tighter budget.
            for (rmse, kl, single), points in budgets.items():
                if not constrained and not single and rmse >= max_rel_rmse and kl >= max_kl:
                    feasible = tuple(p for p in points if p.kl <= max_kl and
                                     p.relative_mse <= max_rel_rmse**2)
                    budgets[limits] = feasible[:1] if fastest_split else feasible
                    break
            else:
                budgets[limits] = solve()
        return budgets[limits]
    if require_measured and (tensor_moments is None or not tensor_moments.is_measured):
        raise NoFeasiblePlanError("solve_compositional_codec_dp requires measured TensorMoments (is_measured=True)")
    is_link = isinstance(node_or_link, DirectedLink)
    link_obj: DirectedLink | None = node_or_link if isinstance(node_or_link, DirectedLink) else None
    arch, link_gbs = (resolve_target_node(node) if node is not None else M5_ULTRA_NODE, float(node_or_link.rate_gbs)) if isinstance(node_or_link, DirectedLink) else (resolve_target_node(node_or_link), 0.0)
    nt, kt, eff_bh = max(1, int(n)), max(1, int(k)), ((not is_link) if basis_hoisted is None else bool(basis_hoisted))
    basis = antithetic_fwht64_basis(depth_idx) if depth_idx > 0 else RAD_FWHT64_BASIS
    rm = RoundingMode.RTN if is_link else RoundingMode.LDLQ_HESSIAN
    eff_cost_fn = cost_fn or _default_codec_cost_vector

    # Stage A: Score the single compositional polycodec grammar
    cands, stratum_atoms = _enumerate_single_stratum_polycodecs(
        arch, is_link=is_link, basis=basis, rm=rm, nt=nt, kt=kt, tensor_moments=tensor_moments,
    )

    def _score_expr(ex: CodecExpr) -> CodecFrontierPoint:
        mom = evaluate_operator_moments(ex, channel_energies=channel_energies, tensor_moments=tensor_moments, partner_bases=partner_bases, k_dim=kt)
        bpe, snr, kl, tus = evaluate_codec_expr(ex, channel_energies=channel_energies, tensor_moments=tensor_moments, partner_bases=partner_bases, m=m, n=nt, k=kt, bw_gbs=bw_gbs, node_arch=arch, basis_hoisted=eff_bh, depth_L=depth_L, temperature=temperature, link=link_obj, moments=mom)
        if op_chain:
            tus = round(tus + price_chain_homomorphic_flow(ex, op_chain, node_arch=arch, num_elems=max(64, m * nt), link_gbs=link_gbs, channel_energies=channel_energies, total_width=kt).stay_encoded_us, 3)
        return CodecFrontierPoint(ex, bpe, snr, kl, tus, mom.lyapunov_shift, round(bulk_bpe_of(ex), 3), mom.rel_mse(depth_L=depth_L))

    scored: list[CodecFrontierPoint] = []
    stratum_scored: list[CodecFrontierPoint] = []
    seen_l: set[CodecExpr] = set()
    for ex in cands:
        if is_forbidden_dense_int8_codec(ex) or ex in seen_l:
            continue
        seen_l.add(ex)
        pt = _score_expr(ex)
        if candidate_filter is None or candidate_filter(ex):
            scored.append(pt)
        stratum_scored.append(pt)
    for ex in stratum_atoms:
        if ex in seen_l:
            continue
        seen_l.add(ex)
        stratum_scored.append(_score_expr(ex))

    # Stage B: K-axis BlockSplitSum waterfilling directly over K-local Stage-A Pareto frontier (zero hardcoded wf_pool!)
    if not is_link and kt >= 128 and (kt % 64) == 0:
        eff_ce: Sequence[float] | None = channel_energies if (channel_energies is not None and len(channel_energies) == kt) else (None if require_measured else [1.0] * kt)
        if eff_ce is not None:
            local = [p for p in stratum_scored if _is_k_local_stratum_codec(p.expr)]
            if not _has_calibrated_partition(tensor_moments, kt, 64):
                local = pareto_nondominated(local, eff_cost_fn)
            wf_pool = [p.expr for p in local]
            for bs_ex in solve_blocksplit_waterfilling(
                list(eff_ce), wf_pool, k_total=kt, node_arch=arch, m=m, n=nt, align_k=64,
                depth_L=depth_L, temperature=temperature, tensor_moments=tensor_moments, cost_fn=cost_fn,
            ):
                if is_forbidden_dense_int8_codec(bs_ex) or bs_ex in seen_l:
                    continue
                if candidate_filter is not None and not candidate_filter(bs_ex):
                    continue
                seen_l.add(bs_ex)
                scored.append(_score_expr(bs_ex))
        elif require_measured:
            raise NoFeasiblePlanError(f"solve_compositional_codec_dp(require_measured=True) requires measured channel_energies of length {kt}")

    feasible = [p for p in scored if p.kl <= max_kl and
                (max_rel_rmse is None or p.relative_mse <= max_rel_rmse**2)]
    pool = [p for p in feasible if p.lyapunov_shift <= max_lyapunov_shift] or feasible
    nd = pareto_nondominated(pool, eff_cost_fn)
    return tuple(sorted(nd, key=lambda p: tuple(float(v) for v in eff_cost_fn(p))))


def _default_operand_tuple_cost_vector(c: OperandTupleChoice) -> tuple[float, ...]:
    return (c.total_us, c.total_bpe, c.coupled_kl)


def _solve_joint_bilinear_blocksplit(
    fa: Sequence[CodecFrontierPoint],
    fw: Sequence[CodecFrontierPoint],
    *,
    node: NodeArch,
    channel_energies: Sequence[float],
    tensor_moments_a: TensorMoments | None,
    tensor_moments_w: TensorMoments | None,
    m: int, n: int, k: int, align_k: int = 64,
    depth_L: int = 3, temperature: float = 0.7,
) -> list[tuple[BlockSplitSum, BlockSplitSum]]:
    """Joint per-block bilinear ``(A, W)`` waterfilling producing aligned ``BlockSplitSum`` pairs."""
    ak = max(1, int(align_k))
    if k < 2 * ak or (k % ak) != 0 or len(channel_energies) != k:
        return []
    nb = k // ak
    a_single = [p for p in fa if not isinstance(p.expr, BlockSplitSum)]
    w_single = [p for p in fw if not isinstance(p.expr, BlockSplitSum)]
    if not a_single or not w_single:
        return []
    pair_specs: list[tuple[CodecExpr, CodecExpr, float, float]] = []
    score = _bilinear_scorer(node, m, n, ak, None, None, tensor_moments_a, tensor_moments_w, depth_L, temperature)
    for pa in a_single:
        for pw in w_single:
            bp = score(pa.expr, pw.expr)
            pair_specs.append((pa.expr, pw.expr, max(1e-6, bp.total_us - node.launch_alpha_us), bp.total_bpe))
    # Nondominated filter on (marginal_time_us, total_bpe, coupled_kl)
    use_blk_w = bool(tensor_moments_w is not None and tensor_moments_w.has_block_mse and len(tensor_moments_w.block_energy_fracs) == nb)
    use_blk_a = bool(tensor_moments_a is not None and tensor_moments_a.has_block_mse and len(tensor_moments_a.block_energy_fracs) == nb)
    if use_blk_w:
        assert tensor_moments_w is not None
        blk_ef = [float(e) for e in tensor_moments_w.block_energy_fracs]
    else:
        blk_raw = [sum(float(channel_energies[b * ak + j]) for j in range(ak)) for b in range(nb)]
        tot_b = max(sum(blk_raw), 1e-18)
        blk_ef = [v / tot_b for v in blk_raw]
    d_blk: list[list[float]] = []
    for b in range(nb):
        tma_b = tensor_moments_a.slice_for_blocks((b,)) if (use_blk_a and tensor_moments_a is not None) else tensor_moments_a
        tmw_b = tensor_moments_w.slice_for_blocks((b,)) if (use_blk_w and tensor_moments_w is not None) else tensor_moments_w
        row_d: list[float] = []
        for ae, we, _, _ in pair_specs:
            am = evaluate_operator_moments(ae, tensor_moments=tma_b)
            wm = evaluate_operator_moments(we, tensor_moments=tmw_b)
            ea, ew = am.variance_eps + am.bias_rms * am.bias_rms, wm.variance_eps + wm.bias_rms * wm.bias_rms
            cmse = ea + ew + ea * ew
            row_d.append(cmse)
        d_blk.append(row_d)
    out: list[tuple[BlockSplitSum, BlockSplitSum]] = []
    seen_sig: set[tuple[tuple[tuple[int, ...], CodecExpr, CodecExpr], ...]] = set()
    for r_vals in ([ps[2] for ps in pair_specs], [ps[3] for ps in pair_specs]):  # time_us and total_bpe basis functionals
        for assignment in _waterfilling_assignments(r_vals, ([ef * d for d in row] for ef, row in zip(blk_ef, d_blk, strict=True))):
            by_pi: dict[int, list[int]] = {}
            for b, pi in enumerate(assignment):
                by_pi.setdefault(pi, []).append(b)
            if len(by_pi) < 2:
                continue
            ordered = sorted(by_pi.items(), key=lambda kv: (-pair_specs[kv[0]][3], -pair_specs[kv[0]][2]))
            norm_g = [(pi_g, tuple(sorted(blks, key=lambda bb: -blk_ef[bb]))) for pi_g, blks in ordered]
            sig = tuple((blks, pair_specs[pi_g][0], pair_specs[pi_g][1]) for pi_g, blks in norm_g)
            if sig in seen_sig:
                continue
            seen_sig.add(sig)
            a_bs = _build_blocksplit_from_groups(norm_g, [ps[0] for ps in pair_specs], ak, k)
            w_bs = _build_blocksplit_from_groups(norm_g, [ps[1] for ps in pair_specs], ak, k)
            out.append((a_bs, w_bs))
    return out


def operand_frontiers(node, *, m, n, k, channel_energies, tensor_moments_a, tensor_moments_w,
                      depth_L, temperature, require_measured, depth_idx):
    def domain(width, moments):
        return solve_compositional_codec_dp(
            node, m=m, n=width, k=k, channel_energies=channel_energies, tensor_moments=moments,
            depth_L=depth_L, depth_idx=depth_idx, temperature=temperature, require_measured=require_measured)
    fa = domain(k, tensor_moments_a)
    fw = fa if n == k and tensor_moments_a is tensor_moments_w else domain(n, tensor_moments_w)
    extra = _solve_joint_bilinear_blocksplit(
        fa, fw, node=node, channel_energies=channel_energies, tensor_moments_a=tensor_moments_a,
        tensor_moments_w=tensor_moments_w, m=m, n=n, k=k, depth_L=depth_L, temperature=temperature,
    ) if channel_energies is not None else ()
    return fa, fw, extra


def solve_operand_tuple_dp(
    node_arch: str | NodeArch, *, m: int = 8, n: int = 4096, k: int = 4096, max_kl: float = 0.01,
    tensor_moments_a: TensorMoments | None = None, tensor_moments_w: TensorMoments | None = None,
    channel_energies: Sequence[float] | None = None, trunc_stage: int | None = None, depth_L: int = 3, temperature: float = 0.7,
    cost_fn: Callable[[OperandTupleChoice], Sequence[float]] | None = None,
    require_measured: bool = False,
) -> tuple[OperandTupleChoice, ...]:
    node = resolve_target_node(node_arch)
    fa, fw, extra = operand_frontiers(
        node, m=m, n=n, k=k, channel_energies=channel_energies, tensor_moments_a=tensor_moments_a,
        tensor_moments_w=tensor_moments_w, depth_L=depth_L, temperature=temperature,
        require_measured=require_measured, depth_idx=0,
    )
    def layout(expr):
        core = expr.unwrap_transforms().core
        if isinstance(core, BlockSplitSum):
            intervals = resolve_k_axis_block_split_strata(core, k)
            widths = tuple(w for _, w, _ in intervals) if intervals else tuple(s.width for s in core.strata if s.width)
            return core.perm_indices, widths
        return None

    weights = [(pw.expr, layout(pw.expr)) for pw in fw]

    @cache
    def compatible(key):
        return tuple(w for w, wk in weights if key is None or wk is None or key == wk)

    pairs = ((pa.expr, w) for pa in fa for w in compatible(layout(pa.expr)))
    score = _bilinear_scorer(node, m, n, k, trunc_stage, channel_energies, tensor_moments_a, tensor_moments_w, depth_L, temperature)
    raw: list[OperandTupleChoice] = []
    seen_p: set[tuple[CodecExpr, CodecExpr]] = set()
    for ae, we in chain(pairs, extra):
        pk = (ae, we)
        if pk in seen_p:
            continue
        seen_p.add(pk)
        bp = score(ae, we)
        if bp.coupled_kl <= max_kl + 1e-12:
            raw.append(OperandTupleChoice(ae, we, bp.total_bpe, bp.coupled_snr_db, bp.coupled_kl, bp.total_us, bp.mma_operand, bp.basis_cancelled))
    eff_cost_fn = cost_fn or _default_operand_tuple_cost_vector
    nd = pareto_nondominated(raw, eff_cost_fn)
    return tuple(sorted(nd, key=lambda c: tuple(float(v) for v in eff_cost_fn(c))))


@air_cache(128, 0)
def native_nax_codec_pool(node: NodeArch, k: int) -> tuple[CodecExpr, ...]:
    if not node.supports_isa("apple_nax"):
        return ()
    mma = node.primary_cu.mma_for(HwOperand.I8)
    if mma is None:
        return (ATOM_ZERO, ATOM_WIRE_BF16)
    i8 = ATOM_SPEC_BY_NAME[AtomKind.INT8.value]
    base, wide, base_f32, wide_f32 = (
        replace(ATOM_INT8, scale_fmt=fmt) for fmt in
        (ScaleFmt.BLK64_FP16, ScaleFmt.BLK128_FP16, ScaleFmt.BLK64_FP32, ScaleFmt.BLK128_FP32)
    )
    block = INT8_SCALE_LAYOUTS[base.scale_fmt][0]
    def radix_frontier(pack):
        configs = synthesize_radix_configs(hw_a_bits=i8.bitwidth, hw_w_bits=i8.bitwidth,
                                           acc_bits=mma.acc_bits, k_windows=(block,), pack=pack)
        # design/SPEC-14-polytopic-no-rejection-and-shared-tile-trunk.md#2
        by_digits = {}
        for rad in configs:
            key = rad.q_a_max, rad.q_w_max
            current = by_digits.get(key)
            if current is None or (rad.k_window, rad.base_w) > (current.k_window, current.base_w):
                by_digits[key] = rad
        return [_radix_codec(ATOM_INT8, rad) for rad in pareto_nondominated(
            tuple(by_digits.values()), lambda r: (-r.k_window, -r.q_a_max, -r.q_w_max), eps=0.0)]

    mrs = radix_frontier((1, 2))
    pool: list[CodecExpr] = [ATOM_ZERO, ATOM_WIRE_BF16, replace(ATOM_INT8, scale_fmt=ScaleFmt.PER_ROW_FP32), base, wide, base_f32, wide_f32,
                            ResidualCode(base, base, mmse_gauge=False), *_integer_crt_candidates(node, k, phase_bits=1, complex_support=False)]
    pool.append(replace(ATOM_INT8, scale_fmt=ScaleFmt.BLK512_FP16))
    pool.extend(replace(atom, scale_fmt=fmt) for atom in (ATOM_INT4, ATOM_INT2)
                for fmt in (base.scale_fmt, wide.scale_fmt, ScaleFmt.BLK512_FP16))
    if k % block == 0:
        pool.extend(StreamLutCode(bits, stages=stages, scale_fmt=base.scale_fmt)
                    for stages in (1, 2) for bits in (2, 4))
        pool.extend(SparseOutlierSplit(count, block, ATOM_FP32, replace(atom, scale_fmt=base.scale_fmt))
                    for atom in (ATOM_INT2, ATOM_INT4, ATOM_INT8) for count in (1, 2, 4))
    if node.supports_mma(HwOperand.F16):
        pool.append(replace(ATOM_FP16, scale_fmt=ScaleFmt.PER_ROW_FP32))
        pool.extend(replace(ATOM_FP16, scale_fmt=c.scale_fmt) for c in (base, wide, base_f32, wide_f32))
        pool.extend(replace(ATOM_FP16, scale_fmt=fmt) for fmt in (ScaleFmt.BLK512_FP16, ScaleFmt.BLK512_FP32))
    pool.extend(ResidualCode(base, replace(c, scale_fmt=base.scale_fmt), mmse_gauge=False)
                for c in (ATOM_INT4, ATOM_INT2))
    pool.extend(ResidualCode(base, mr, mmse_gauge=False) for mr in mrs)
    if k % i8.scale_block_elems == 0:
        pool.extend(replace(mr, scale_fmt=ScaleFmt.BLK64_FP32) for mr in mrs)
        from .hardware_model import air_capability_for_node
        dims = air_capability_for_node(node).nax_matrix_extents
        for pack in ((2, 2), (2, 3)):
            if all(any(d * factor in dims for d in dims) for factor in pack):
                pool.extend(replace(mr, scale_fmt=ScaleFmt.BLK64_FP32) for mr in radix_frontier(pack))
    if k % RAD_FWHT64_BASIS.block_size == 0:
        pool.append(OrthoWrap(RAD_FWHT64_BASIS, ATOM_LUT4_16))
    return tuple(pool)


@air_cache(128, 0)
def _nax_prices(node, m, n, k, output_bytes, source_bytes):
    from .tile_monoid_ir import nax_codec_roofline_us

    prices = ((nax_codec_roofline_us(c, node=node, m=m, n=n, k=k, source_bytes_per_elem=source_bytes, output_bytes_per_elem=output_bytes),
               effective_bpe(c, k_dim=k, rows=n), c) for c in native_nax_codec_pool(node, k))
    return tuple(sorted(prices, key=lambda item: item[:2]))


def _solve_nax_contraction_frontier(
    node: NodeArch, tm: TensorMoments, *, m: int, n: int, k: int,
    max_rel_rmse: float, max_kl: float, temperature: float, output_codec: CodecExpr | None,
    constrained: bool = False, fastest_split: bool = False,
    cost_fn: Callable[[CodecFrontierPoint], Sequence[float]] | None = None,
    candidate_filter: Callable[[CodecExpr], bool] | None = None,
    op_chain: Sequence[tuple[TileOp, str]] | None = None,
    channel_energies: Sequence[float] | None = None,
) -> tuple[CodecFrontierPoint, ...]:
    from .codec_micro_ir import lower_codec_to_transducer
    from .tile_monoid_ir import _nax_product_work, _nax_sram_bytes_per_us, nax_codec_roofline_us

    if tm.unresolved_signal:
        return ()
    pool = native_nax_codec_pool(node, k)
    output_bytes = effective_bpe(output_codec or ATOM_FP32) / 8
    def cost(codec: CodecExpr) -> float:
        return nax_codec_roofline_us(codec, node=node, m=m, n=n, k=k, source_bytes_per_elem=tm.contraction_source_bytes, output_bytes_per_elem=output_bytes)

    points: list[CodecFrontierPoint] = []

    def coordinates(point):
        return point.time_us, point.bpe, point.relative_mse

    def finish():
        objective = (lambda p: (p.time_us, p.bpe)) if constrained else cost_fn or coordinates
        frontier = pareto_nondominated(points, objective, eps=0.0)
        if constrained:
            frontier = pareto_nondominated(frontier, coordinates, eps=0.0)
        if fastest_split and frontier:
            return (min(frontier, key=coordinates),)
        return tuple(sorted(frontier, key=objective))

    def score(codec: CodecExpr, *, time_us: float | None = None, time_floor: float = 0.0) -> bool:
        if candidate_filter is not None and not isinstance(codec, BlockSplitSum) and not candidate_filter(codec):
            return False
        moments = evaluate_operator_moments(codec, tensor_moments=tm, k_dim=k, output_codec=output_codec)
        mse = moments.rel_mse()
        kl = calibrate_kl_from_mse(mse, temperature=temperature)
        rate = effective_bpe(codec, k_dim=k, rows=n)
        if math.isfinite(mse) and mse <= max_rel_rmse ** 2 and kl <= max_kl and not dominated(time_floor, rate, mse):
            elapsed = cost(codec) if time_us is None else time_us
            if op_chain:
                elapsed += price_chain_homomorphic_flow(
                    codec, op_chain, node_arch=node, num_elems=max(64, m*n),
                    channel_energies=channel_energies, total_width=k,
                ).stay_encoded_us
            points.append(CodecFrontierPoint(codec, rate, moments.snr_db, kl,
                                             elapsed, 0.0, bulk_bpe_of(codec), mse))
            return True
        return False

    from .codec_optimizer import ScaleRepresentabilityError

    rounding_mse = tm.output_codec_mse(output_codec) if output_codec is not None and tm.signal_energy > 0 else 0.0
    floor_kl = calibrate_kl_from_mse(rounding_mse, temperature=temperature)
    if rounding_mse > max_rel_rmse**2 or floor_kl > max_kl:
        return ()

    def envelope(norm, direction):
        def rounded(x):
            return max(0.0, math.nextafter(x, direction))
        squared = rounded(norm * norm)
        if rounding_mse:
            scale = rounded(1 + norm)
            squared = rounded(squared + rounded(rounding_mse * rounded(scale * scale)))
        return squared, rounded(calibrate_kl_from_mse(squared, temperature=temperature))

    witnesses = []

    def dominates(p, t, b, mse):
        if constrained:
            return p[0] <= t and p[1] <= b and (p[0] < t or p[1] < b)
        return (p[0] <= t and p[1] <= b and p[2] <= mse
                and (p[0] < t or p[1] < b or p[2] < mse))

    def dominated(t, b, mse):
        return cost_fn is None and any(dominates(p, t, b, mse) for p in witnesses)

    def certify(t, b, mse):
        if not dominated(t, b, mse):
            point = t, b, mse
            witnesses[:] = [p for p in witnesses if not dominates(point, *p)]
            witnesses.append(point)

    def outside_certificate(codec, start, length, ordered):
        if tm.contraction_certificate_floor is None:
            return False
        floor = tm.contraction_certificate_floor(codec, start, length, ordered)
        mse, kl = envelope(floor, -math.inf)
        return mse > max_rel_rmse**2 or kl > max_kl

    available = {c for c, _ in tm.measured_contraction_mse} | {c for c, _ in tm.deferred_contraction_mse}
    prices = [item for item in _nax_prices(node, m, n, k, output_bytes, tm.contraction_source_bytes) if item[2] in available]
    for t, b, c in prices:
        if dominated(t, b, rounding_mse):
            continue
        try:
            if outside_certificate(c, 0, k, False):
                continue
            if score(c, time_us=t) and cost_fn is None:
                point = points[-1]
                certify(*coordinates(point))
        except ScaleRepresentabilityError:
            continue

    block = tm.block_size
    blk_mse = dict(tm.measured_contraction_block_mse)
    strata = tm.contraction_strata or tuple(codec for codec in pool if codec in blk_mse)
    if len(strata) < 2 or k <= block:
        return finish()
    resources = tuple(nax_codec_roofline_us(codec, node=node, m=m, n=n, k=k,
                                          source_bytes_per_elem=tm.contraction_source_bytes, include_launch=False, include_output=False) / k for codec in strata)
    alignments = tuple(_contraction_block_alignment(codec, k, block) for codec in strata)
    # The waterfilling hull uses only resource and diagonal distortion. This
    # elimination does not apply to arbitrary pairs, where errors can cancel.
    active = []
    for i, c in enumerate(strata):
        try:
            if tm.contraction_blocks:
                blk_mse[c] = tm.contraction_blocks(c)
            active.append(i)
        except ScaleRepresentabilityError:
            continue
    distortion = tuple(zip(*(blk_mse[strata[i]] for i in active), strict=True))
    from .tile_monoid_ir import nax_mac_counts
    axes = (
        [resources[i] for i in active],
        [effective_bpe(strata[i], k_dim=k, rows=n) for i in active],
        [sum(count for _, count in nax_mac_counts(strata[i], node=node, m=m, n=n, k=k))
         / (m*n*k) for i in active],
    )
    runs_set = {
        tuple((active[c], sum(1 for _ in run)) for c, run in groupby(assignment))
        for axis in axes for assignment in _waterfilling_assignments(axis, distortion)
    } if active else set()

    # Close the waterfilling family under replacing a prefix of a two-run
    # encoding by a different head. This preserves the zero suffix even
    # when the independently optimal blocks have incompatible alignments.
    heads = {runs[0] for runs in runs_set if len(runs) > 1}
    tails = {runs[-1] for runs in runs_set if len(runs) > 1 and strata[runs[-1][0]] == ATOM_ZERO}
    for tail in tails:
        live = math.ceil(k / block) - tail[1]
        for head in heads:
            if head[1] < live and head[0] != tail[0]:
                runs_set.update((head, (ci, live - head[1]), tail) for ci in active
                                if ci not in (head[0], tail[0]))

    @cache
    def norm(ci, start, length):
        if tm.measure_contraction_split is None:
            return 0.0, math.inf
        try:
            if outside_certificate(strata[ci], start, length, True):
                return None
            mse = tm.measure_contraction_split(((start, length, strata[ci]),))
            if tm.contraction_norm_interval:
                return tm.contraction_norm_interval(strata[ci], start, length, mse)
            return 0.0, math.inf
        except ScaleRepresentabilityError:
            return None

    from .hardware_model import air_capability_for_node

    smallest = min(air_capability_for_node(node).nax_matrix_extents)
    parallel = min(node.total_cus, math.ceil(m/smallest) * math.ceil(n/smallest))
    cu = node.primary_cu
    scratch = {}
    sram_bw = _nax_sram_bytes_per_us(node)

    @cache
    def transducer(ci):
        return lower_codec_to_transducer(strata[ci], k, node)

    @cache
    def minimum_work(ci, length):
        codec = strata[ci]
        ts = transducer(ci)
        # Packed products have no native accumulator owner. They always
        # exchange, regardless of which owner wins the joint fold.
        products = tuple(_nax_product_work(
            ts, p, node, m, n, bool(p.radix_spec and (p.radix_spec.row_pack, p.radix_spec.col_pack) != (1, 1)),
            1, 1, 1, length) for p in ts.products)
        scratch[ci, length] = sum(p.scratch_bytes for p in products)
        # physical_cells >= M*N; T >= launch + sum(product MMA times).
        compute = sum(2 * (m*n // (p.row_pack*p.col_pack)) * p.physical_k * p.passes /
                      (node.mma_tflops(p.operand) * 1e6) for p in products)
        alu = sum(p.int_ops for p in products) / (node.alu_int_tops * 1e6)
        alu += sum(p.float_ops for p in products) / (node.alu_f32_tflops * 1e6)
        serial = (any(st.weight_bits < 8 for st in ts.strata)
                  or any(not cu.mma_for(p.operand).concurrent_with_alu for p in products))
        work = (compute + alu if serial else max(compute, alu)) * node.total_cus / parallel
        barriers = sum(2*p.windows for p in products if p.exchange)
        work += barriers * cu.barrier_latency_cycles / (cu.clock_ghz * 1e3)
        return math.nextafter(work, 0.0), length * effective_bpe(codec, k_dim=length, rows=n)

    # Nonidentity permutation requires a separate encoding launch, at
    # least one read per source element and the packed activation writes.
    permuted = bool(tm.contraction_permutation) and tm.contraction_permutation != tuple(range(k))
    bandwidth = node.total_dram_bw_gbs * 1e3

    @cache
    def packed_minimum(ci, length):
        ts = transducer(ci)
        return sum(math.ceil(m / (st.activation_radix_spec.row_pack if st.activation_radix_spec else 1))
                   * math.ceil(length * (16 if st.stratum_kind in (StratumKind.BF16, StratumKind.FP16) else st.residual_bits) / 8) for st in ts.strata if st.stratum_kind != StratumKind.ZERO and st.shared_activation is None)

    def pair_bound(hi, lo, width, compute):
        traffic = scratch[hi, width] + scratch[lo, k-width]
        time = node.launch_alpha_us + max(compute, traffic / sram_bw)
        if permuted:
            packed = packed_minimum(hi, width) + packed_minimum(lo, k-width)
            live = (width if strata[hi] != ATOM_ZERO else 0) + (k-width if strata[lo] != ATOM_ZERO else 0)
            time += node.launch_alpha_us + (tm.contraction_source_bytes * m * live + packed) / bandwidth
        return time

    def aligned_runs():
        if tm.cancelling_zero_subsets and ATOM_ZERO in strata:
            zero = strata.index(ATOM_ZERO)
            columns = [j for j, ci in enumerate(active) if ci != zero]
            for subset in tm.cancelling_zero_subsets(max_rel_rmse):
                live = sorted(set(range(len(distortion))).difference(subset))
                if not live or not columns:
                    continue
                rows = [[distortion[b][j] for j in columns] for b in live]
                assignment = [zero] * len(distortion)

                def record(choices):
                    for b, choice in zip(live, choices, strict=True):
                        assignment[b] = active[columns[choice]]
                    runs_set.add(tuple((ci, sum(1 for _ in run)) for ci, run in groupby(assignment)))

                for choice in range(len(columns)):
                    record([choice] * len(live))
                for axis in axes:
                    for choices in _waterfilling_assignments([axis[j] for j in columns], rows):
                        record(choices)
        yield from (runs for runs in sorted(runs_set) if len(runs) > 2)
        nb = math.ceil(k / block)
        for cut in range(1, nb):
            width = cut * block
            legal = [i for i, alignment in enumerate(alignments) if width % alignment == 0]
            # ||H + T|| <= budget => lo(T) <= hi(H) + budget and conversely.
            tails = [(lo, norm(lo, width, k-width)) for lo in legal]
            for hi in legal:
                head = norm(hi, 0, width)
                if head is None:
                    continue
                ceiling = math.nextafter(head[1] + max_rel_rmse, math.inf)
                for lo, tail in tails:
                    if hi != lo and tail is not None and tail[0] <= ceiling and (
                            head[0] <= math.nextafter(tail[1] + max_rel_rmse, math.inf)):
                        yield ((hi, cut), (lo, nb-cut))

    splits = []
    for runs in aligned_runs():
        start = 0
        split = []
        intervals = []
        for (ci, count), name in zip(runs, _stratum_names(len(runs)), strict=True):
            end = min(k, start + count * block)
            alignment = alignments[ci]
            if start % alignment or (end != k and end % alignment):
                break
            split.append(BlockStratum(name, end - start, strata[ci]))
            intervals.append((start, end - start, strata[ci]))
            start = end
        if start != k:
            continue
        work, bits = zip(*(minimum_work(ci, st.width) for (ci, _), st in zip(runs, split)))
        lower_time = node.launch_alpha_us + sum(work)
        if len(runs) == 2:
            lower_time = pair_bound(runs[0][0], runs[1][0], split[0].width, sum(work))
        rate = sum(bits) / k + (32.0 / n if permuted else 0.0)
        if dominated(lower_time, rate, rounding_mse):
            continue
        bounds = [norm(ci, start, length) for (ci, _), (start, length, _) in zip(runs, intervals)]
        if None in bounds:
            continue
        # max_i(lo_i - sum_{j != i} hi_j) >= 2 max_i(lo_i) - sum_j hi_j
        lower_norm = max(0.0, max(
            math.nextafter(lo - math.nextafter(math.fsum(
                hi for j, (_, hi) in enumerate(bounds) if j != i), math.inf), -math.inf)
            for i, (lo, _) in enumerate(bounds)))
        lower_mse, lower_kl = envelope(lower_norm, -math.inf)
        if lower_mse > max_rel_rmse**2 or lower_kl > max_kl:
            continue
        if dominated(lower_time, rate, lower_mse):
            continue
        codec = BlockSplitSum(tuple(split), tm.contraction_permutation, k)
        if candidate_filter is not None and not candidate_filter(codec):
            continue
        upper_norm = math.nextafter(math.fsum(hi for _, hi in bounds), math.inf)
        upper_mse, upper_kl = envelope(upper_norm, math.inf)
        elapsed = None
        if (cost_fn is None and not op_chain and math.isfinite(upper_mse)
                and upper_mse <= max_rel_rmse**2 and upper_kl <= max_kl
                and not dominated(lower_time, rate, upper_mse)):
            elapsed = cost(codec)
            certify(elapsed, rate, upper_mse)
        splits.append((elapsed if elapsed is not None else lower_time, rate, lower_mse, codec, elapsed))

    survivors = [s for s in splits if not dominated(*s[:3])]
    if tm.plan_contraction_splits is not None:
        tm.plan_contraction_splits(s[3].strata for s in survivors)
    for time_us, bpe, lower_mse, codec, elapsed in sorted(survivors, key=lambda split: split[:2]):
        if not dominated(time_us, bpe, lower_mse):
            try:
                if score(codec, time_floor=time_us, time_us=elapsed) and cost_fn is None:
                    point = points[-1]
                    certify(*coordinates(point))
            except ScaleRepresentabilityError:
                continue
    return finish()


def synthesize_codec_frontier(
    node_or_link: str | NodeArch | DirectedLink, *, tensor_moments: TensorMoments | None = None,
    depth_L: int = 3, temperature: float = 0.7, m: int = 8, n: int = 4096, k: int = 4096,
    max_lyapunov_shift: float = 0.015, node: str | NodeArch | None = None,
    max_rel_rmse: float | None = None, max_kl: float = math.inf, output_codec: CodecExpr | None = None,
) -> tuple[CodecFrontierPoint, ...]:
    return solve_compositional_codec_dp(
        node_or_link, tensor_moments=tensor_moments, depth_L=depth_L, temperature=temperature,
        m=m, n=n, k=k, max_lyapunov_shift=max_lyapunov_shift, node=node,
        max_rel_rmse=max_rel_rmse, max_kl=max_kl, output_codec=output_codec,
    )


@dataclass(frozen=True)
class CodecSynthesisResult:
    expr: CodecExpr; bpe: float; snr_db: float; kl_weight: float; predicted_us: float; candidates_evaluated: int
    eff_tflops: float = 0.0; eff_bw_gbs: float = 0.0


def synthesize_codec_expr(
    channel_norms: Sequence[float] | None, *, m: int, n: int, k: int, max_kl: float = 0.008, min_snr_db: float = 30.0,
    max_bpe: float | None = None, depth_L: int = 3, depth_idx: int = 0, temperature: float = 0.7,
    max_lyapunov_shift: float = 0.015, bw_gbs: float | None = None, node_arch: str | NodeArch = M5_ULTRA_NODE, basis_hoisted: bool = True,
) -> CodecSynthesisResult:
    node, kt, nt = resolve_target_node(node_arch), int(k), int(n)
    energies = [float(v) ** 2 for v in channel_norms] if (channel_norms is not None and len(channel_norms) == kt) else None
    pts = solve_compositional_codec_dp(
        node, channel_energies=energies, depth_L=depth_L, depth_idx=depth_idx, temperature=temperature,
        m=m, n=nt, k=kt, bw_gbs=bw_gbs, basis_hoisted=basis_hoisted, max_lyapunov_shift=max_lyapunov_shift,
    )
    stable = [p for p in pts if p.lyapunov_shift <= max_lyapunov_shift] or list(pts)
    best = select_roofline_pareto_optimal(stable, max_kl=max_kl, min_snr_db=min_snr_db, max_bpe=max_bpe)
    bt = max(best.time_us, 1e-6)
    return CodecSynthesisResult(best.expr, best.bpe, best.snr_db, best.kl, best.time_us, len(pts), round(2.0 * float(m) * float(nt) * float(kt) / (bt * 1e6), 2), round(2.0 * (float(nt) * float(kt) + float(m) * float(kt) + float(m) * float(nt)) / (bt * 1e3), 1))

_TARGET_ALIASES: dict[str, str] = {"sm120": "sm120_rtx5090", "cuda_sm120": "sm120_rtx5090", "rtx_5090": "sm120_rtx5090", "m5": "m5_ultra", "metal": "m5_ultra", "as5": "as5_metal4"}

def resolve_target_node(target: str | NodeArch) -> NodeArch:
    if isinstance(target, NodeArch): return target
    key = target.strip().lower().replace("-", "_")
    return get_node_arch(_TARGET_ALIASES.get(key, key))

def adjoint_codec_expr(expr: CodecExpr) -> CodecExpr:
    if isinstance(expr, (CodecAtom, StreamLutCode, LogRangeCode, OzakiCrtCode)): return replace(expr, is_adjoint=not expr.is_adjoint)
    if isinstance(expr, MixedRadixPack): return replace(expr, inner=adjoint_codec_expr(expr.inner), is_adjoint=not expr.is_adjoint)
    if isinstance(expr, DiagonalGauge): return replace(expr, inner=adjoint_codec_expr(expr.inner))
    if isinstance(expr, OrthoWrap):
        self_adj = expr.basis == IDENTITY_BASIS or expr.basis.is_self_adjoint
        return replace(expr, inner=adjoint_codec_expr(expr.inner), is_transposed=expr.is_transposed if self_adj else (not expr.is_transposed))
    if isinstance(expr, SparseOutlierSplit): return replace(expr, outlier=adjoint_codec_expr(expr.outlier), bulk=adjoint_codec_expr(expr.bulk))
    if isinstance(expr, BlockSplitSum): return replace(expr, strata=tuple(BlockStratum(s.name, s.width, adjoint_codec_expr(s.codec)) for s in expr.strata), is_adjoint=not expr.is_adjoint)
    if isinstance(expr, SubspaceSplitSum): return replace(expr, subspace=adjoint_codec_expr(expr.subspace), complement=adjoint_codec_expr(expr.complement), is_adjoint=not expr.is_adjoint)
    if isinstance(expr, ResidualCode): return replace(expr, base=adjoint_codec_expr(expr.base), residual=adjoint_codec_expr(expr.residual), n_total=expr.k_total, k_total=expr.n_total, is_adjoint=not expr.is_adjoint)
    if isinstance(expr, RecurrentCarryCodec): return replace(expr, base=adjoint_codec_expr(expr.base), carry=adjoint_codec_expr(expr.carry), is_adjoint=not expr.is_adjoint)
    if isinstance(expr, KVCacheCodec): return replace(expr, hot=adjoint_codec_expr(expr.hot), cold=adjoint_codec_expr(expr.cold), is_adjoint=not expr.is_adjoint)
    raise TypeError(f"Unsupported CodecExpr: {type(expr)}")

def is_homomorphic_for_monoid(expr: CodecExpr, monoid_kind: MonoidKind | MonoidCombineIR | PureMonoid, *, block_scalar_gain: bool = True) -> bool:
    mp = classify_monoid_algebra(monoid_kind)
    if not mp.is_known or mp.is_matrix_scan: return False
    rec = lambda sub: is_homomorphic_for_monoid(sub, monoid_kind, block_scalar_gain=block_scalar_gain)
    if isinstance(expr, CodecAtom): return True if mp.is_overwrite else (expr.kind != AtomKind.RVQ_27B if mp.is_nonlinear_coord else True)
    if isinstance(expr, StreamLutCode): return True if mp.is_overwrite else ((expr.group_dim == 1 and expr.lattice_coset is None and expr.entropy_wrap is None) if mp.is_nonlinear_coord else True)
    if isinstance(expr, (LogRangeCode, OzakiCrtCode)): return True if mp.is_overwrite else (not mp.is_nonlinear_coord)
    if isinstance(expr, MixedRadixPack): return True if mp.is_overwrite else (False if mp.is_nonlinear_coord else rec(expr.inner))
    if isinstance(expr, OrthoWrap):
        if expr.basis == IDENTITY_BASIS or expr.basis.kind in (OrthoKind.NONE, OrthoKind.PERM): return rec(expr.inner)
        if expr.basis.kind in (OrthoKind.RADEMACHER_FWHT, OrthoKind.PLAIN_FWHT, OrthoKind.ROTATION):
            return False if (mp.is_nonlinear_coord or (mp.is_affine_scan and not block_scalar_gain)) else rec(expr.inner)
        return rec(expr.inner) if (mp.is_overwrite or mp.is_sum_like) else False
    if isinstance(expr, DiagonalGauge):
        return False if ((mp.is_welford and expr.alpha != 0.0) or mp.is_product) else rec(expr.inner)
    if isinstance(expr, SparseOutlierSplit): return False if mp.is_nonlinear_coord else (rec(expr.outlier) and rec(expr.bulk))
    if isinstance(expr, BlockSplitSum): return all(rec(s.codec) for s in expr.strata if s.width > 0)
    if isinstance(expr, SubspaceSplitSum): return False if (mp.is_nonlinear_coord or (mp.is_affine_scan and not block_scalar_gain)) else (rec(expr.subspace) and rec(expr.complement))
    if isinstance(expr, ResidualCode): return False if (mp.is_nonlinear_coord or (mp.is_affine_scan and expr.rank_r > 0 and not block_scalar_gain)) else (rec(expr.base) and rec(expr.residual))
    if isinstance(expr, RecurrentCarryCodec): return False if mp.is_nonlinear_coord else (rec(expr.base) and rec(expr.carry))
    if isinstance(expr, KVCacheCodec): return rec(expr.hot) and rec(expr.cold)
    raise TypeError(f"Unsupported CodecExpr: {type(expr)}")

def is_ortho_invariant_op(op: TileOp | None) -> bool:
    return isinstance(op, Stream2COp) or (isinstance(op, RowFoldOp) and op.is_euclidean_norm)

def can_absorb_ortho_into_weight(op: TileOp | None) -> bool:
    return isinstance(op, ContractOp)

def lower_to_micro_ir(expr: CodecExpr, *, direction: Direction = Direction.DECODE, skip_fwht: bool = False) -> Any:
    from .codec_micro_ir import lower_codec_expr
    return lower_codec_expr(expr, direction=direction, skip_fwht=skip_fwht)

__all__ = [
    "ALG_C0_COMM", "ATOM_FP32", "ATOM_FP4_E2M1", "ATOM_FP8_E4M3", "ATOM_INT4", "ATOM_INT4_ASYM", "ATOM_INT6",
    "OutputRowSupport", "ATOM_FP16", "ATOM_INT2", "ATOM_INT8", "ATOM_LUT4_16", "ATOM_RVQ_27B", "ATOM_WIRE_BF16", "ATOM_ZERO", "AtomId",
    "AtomKind", "BasisKind", "BilinearPairSpec", "BilinearTerm", "BilinearTermExpr",
    "BlockSplitSum", "BlockStratum",
    "CODEC_DESC_MAGIC", "ChainHomomorphicCost", "CodecAtom", "CodecDescriptor", "CodecExpr", "CodecFrontierPoint",
    "CodecSynthesisResult", "CollectiveEffect", "DYADIC_LUT2_I8", "DataDomain", "DiagonalGauge",
    "EffectSpec", "EquivalenceWitness", "FP16_EQUIV_KL", "HomomorphismClass", "IDENTITY_BASIS", "KVCacheCodec", "KVViewMode", "KVViewSpec",
    "KernelScope", "LogRangeCode", "LoweringCertificate", "LutKind", "MemScope", "MixedRadixPack", "NoFeasiblePlanError",
    "NumericalProvenance", "NumericsContract", "OperandTupleChoice", "OperatorMoments", "OrthoBasis", "OrthoKind",
    "OrthoWrap", "OzakiCrtCode", "OzakiLayout", "RAD_FWHT64_BASIS", "RadixSpec", "RecurrentCarryCodec", "ResidualCode",
    "RoundingMode", "ScaleFmt", "ShardSpec", "SparseDtype", "SparseOutlierSplit", "StreamLutCode",
    "SubspaceSplitSum", "TensorMoments", "UnwrappedCodecExpr",
    "WaterfillingBreakpoint", "WaterfillingBreakpointTable", "WorkloadContract", "adjoint_codec_expr", "antithetic_fwht64_basis",
    "best_hw_operand_for_codec", "bulk_bpe_of", "calibrate_kl_from_mse", "can_absorb_ortho_into_weight",
    "codec_expr_structure", "codec_expr_tag", "codec_roofline_factors", "collectives_share_communicator", "crt_garner_constants", "descriptor_to_codec_expr",
    "effective_bpe", "effects_conflict", "evaluate_bilinear_pair", "evaluate_codec_expr", "evaluate_operator_moments",
    "is_forbidden_dense_int8_codec", "is_homomorphic_for_monoid", "is_ortho_invariant_op",
    "lower_expr_to_descriptor", "lower_to_micro_ir", "pareto_nondominated", "parse_codec_expr", "price_chain_homomorphic_flow",
    "primitive_phase_root", "project_codec_expr", "recover_walsh_row64", "resolve_k_axis_block_split_strata", "resolve_target_node",
    "select_by_cost_vector", "select_ozaki_moduli", "select_roofline_pareto_optimal", "solve_blocksplit_waterfilling",
    "solve_compositional_codec_dp", "solve_operand_tuple_dp", "synthesize_dense_radix_configs", "synthesize_radix_configs",
    "synthesize_codec_expr", "synthesize_codec_frontier", "synthesize_waterfilling_breakpoint_table", "term_homomorphic_classes", "to_bilinear_terms",
    "unwrap_codec_transforms", "verify_antithetic_pair_correlation", "walsh_row_mask64",
]
