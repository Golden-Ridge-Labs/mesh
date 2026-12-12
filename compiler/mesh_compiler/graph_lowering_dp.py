# SPDX-License-Identifier: Apache-2.0
"""Graph-Level ``(Basis, Gauge, Codec)`` Seam DP & Multi-ISA Lowering Planner.

Unifies phantom ``AlgebraicFrame`` (``basis_gauge_types.py``), ``TileMonoidProgram``
multi-ISA Pareto selection (``tile_monoid_ir.py``), and cooperative ``page_table_ir`` allocation
into a pure seam-DP compiler emitting ``SolvedTileGraph`` (with ``sync_edges`` and
``error_budget``). Zero AOT passthrough ops and zero nominal op-name selectlists.
"""

from __future__ import annotations

from .node_annotations import ADPhase, NodeAnnotations, SplitStage

from .physical_types import BufferOwnership, BufferRef, BufferRole, DomainSplitMode, MappingKind, MemoryModel

from .operation_types import ActivationKind, IndexMapKind, PointwiseKind, ScalarBinaryOp

from .operation_types import CollectiveAlgebra

from .codec_types import IndexDtype, ScaleGranularity, MicroAtom, KernelExecutionMode, Direction, ExecCodomain, ExecutionMode, StratumKind, StreamRole

import hashlib
import math
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace as dc_replace
from typing import Any, cast

from .abi_schema import (
    AtomId, BasisKind, CodecDescriptor, ScaleFmt, align_up_bytes,
    is_compressed_wire_codec, resolve_wire_page_spec,
)
from .algebra import (
    ContractOp, FrameCastOp, IndexMapOp,
    PointwiseOp, RowFoldOp, ScalarBinary, ScalarVar, ScanOp, Stream2COp, TileOp, TransferOp,
    scalar_expr_is_linear, scalar_expr_op_counts, tile_op_is_rematerializable, tile_op_label,
)
from .basis_gauge_types import (
    FWHT64_BASIS_TYPE, IDENTITY_BASIS_TYPE, UNIT_GAUGE_TYPE, AlgebraicFrame, BasisGaugeTypeError,
    BasisType, DiagGauge, ErrorBudget, ErrorCertificate, Fwht64Basis, GaugeType, IdentityBasis,
    MonoidKind, RopeBasis, ScanGainMode, SyncEdge, UnitGauge, WitnessTier, check_add,
    check_c0_order_monoid, check_c1_monoid, check_c2_affine_scan, check_c2_matrix_scan,
    check_rms_norm, derive_sync_edges_from_ops, parse_scan_gain_mode,
)
from .bisim_rewrites import canonicalize_graph_via_egraph, fuse_epilogue_and_transfer_ops
from .codec_algebra import (
    ATOM_FP4_E2M1, ATOM_FP8_E4M3, ATOM_FP16, ATOM_FP32, ATOM_INT4, ATOM_INT6, ATOM_INT8, ATOM_WIRE_BF16, ATOM_ZERO,
    IDENTITY_BASIS, AtomKind, BilinearPairSpec, BilinearTermExpr, BlockSplitSum, BlockStratum, CodecAtom, CodecExpr, DataDomain, ResidualCode, SubspaceSplitSum,
    DiagonalGauge, KVCacheCodec, MixedRadixPack, OrthoBasis, OrthoKind, OrthoWrap, OzakiCrtCode,
    RAD_FWHT64_BASIS, RadixSpec, RecurrentCarryCodec, SparseOutlierSplit,
    OutputRowSupport, StreamLutCode, TensorMoments, WaterfillingBreakpointTable, antithetic_fwht64_basis, calibrate_kl_from_mse, codec_expr_structure,
    recover_walsh_row64, resolve_k_axis_block_split_strata, walsh_row_mask64,
    effective_bpe, evaluate_bilinear_pair, evaluate_codec_expr, evaluate_operator_moments,
    is_forbidden_dense_int8_codec, is_homomorphic_for_monoid, lower_expr_to_descriptor, LowRankSupport, price_chain_homomorphic_flow,
    solve_compositional_codec_dp, solve_operand_tuple_dp, synthesize_waterfilling_breakpoint_table, to_bilinear_terms,
    unwrap_codec_transforms,
)
from .fabric_flow_ir import (
    CollectiveExecutionPlan, CrossingEpilogueFusion, DagExecutionSchedule, ExecutionLoweringPlan, ExecutionTransport,
    InterconnectFabric, OpConcurrencyPlan, OuterAxisFissionPlan, PersistentKernelPlan, TpRankCandidate, TriggerSource,
)
from .hardware_model import (
    CODOMAIN_TO_HW_OPERAND as _CODOMAIN_TO_HW_OPERAND,
    air_cache, air_capability_fingerprint,
    ClusterGraph, DmaDriverCaps, HwOperand, NodeArch, TransportProfile,
    derive_codec_bw, estimate_wire_transfer_us, extract_fabric_link_envelope, isa_engine_id,
)
from .topology import DirectedLink
from .codec_micro_ir import CodecTransducerSpec, lift_domain_to_codec_expr, lower_codec_to_transducer
from .contract_ir import EpilogueSpec, MixedTensorDomain, StreamingSoftmaxContract, TensorAtom, TensorContract, row_major_strides
from .numerics_ir import (
    COLLECTIVE_ALIASES as _COLL_KIND_MAP,
    IRNode, IRValue, SOURCE_DTYPE, SourceCall, MG_BUF_ARENA, MG_BUF_WEIGHT, MG_DTYPE_BF16, MG_DTYPE_F16, MG_DTYPE_F32, MG_DTYPE_I32,
    MG_DTYPE_U32, MG_EW_ADD, MG_OP_ELEMENTWISE, MG_OP_LINEAR, MeshIRGraph,
)
from .solver_ledger import EMPTY_SOLVER_LEDGER, SCOPE_EXECUTION_BACKEND, SCOPE_LOWERING, SCOPE_VERIFICATION, SolverLedger, require_solver_ledger
from .tile_monoid_ir import (
    AffineGuard, ClusterCollectiveSpec, DualViewPayloadMorphism, EpilogueNode, IndirectTileDomain,
    LayoutMorphism, LoweringISA, MapCoordNode, MonoidFoldNode, MonoidSpec, ParetoTilePlan,
    TensorType, TileMonoidProgram, lift_affine_scan_to_tile_ir,
    lift_contract_to_tile_ir, lift_matrix_scan_to_tile_ir, lift_pointwise_to_tile_ir,
    lift_recurrent_carry_to_tile_ir, lift_repr_convert_to_tile_ir, lift_rms_norm_to_tile_ir,
    lift_rope_to_tile_ir, lift_streaming_softmax_to_tile_ir, lift_transfer_to_tile_ir,
    lift_welford_to_tile_ir, nax_activation_seam_cost_us, pass_elaborate_multi_stratum_domains, pass_price_tile_plans, pass_select_pareto_tile_plans,
    sum_monoid, _overwrite_monoid,
)
from .page_table_ir import (
    BufferLifetime, CooperativePageTablePlan, OpScratchSpec, PersistentStatePort, ProgramPageTableEntry,
    WaveSlabLifetime, build_happens_before_closure, pack_cooperative_page_table, scratch_specs_to_lifetimes,
)

# ---------------------------------------------------------------------------
# 1. Single Physical-Bundle Edge Representation (PhysicalEdgeRepr) & Plan Dataclasses
# ---------------------------------------------------------------------------

_ATOM_CODOMAIN_INFO: dict[AtomKind, tuple[int, str, TensorAtom]] = {
    AtomKind.ZERO: (0, "zero", TensorAtom.ZERO), AtomKind.FP32: (2, "f32", TensorAtom.FP32),
    AtomKind.FP16: (0, "f16", TensorAtom.FP16), AtomKind.INT2: (0, "i8", TensorAtom.INT8_SYM),
    AtomKind.BF16: (0, "bf16", TensorAtom.BF16), AtomKind.FP8_E4M3: (0, "fp8", TensorAtom.FP8_E4M3),
    AtomKind.FP4_E2M1: (0, "fp4", TensorAtom.NVFP4_E2M1), AtomKind.INT6: (0, "i8", TensorAtom.INT8_SYM),
    AtomKind.INT4: (0, "i4", TensorAtom.INT4_SYM), AtomKind.LUT4_16: (0, "i4", TensorAtom.INT4_SYM),
    AtomKind.RVQ_27B: (0, "i4", TensorAtom.INT4_SYM), AtomKind.INT8: (0, "i8", TensorAtom.INT8_SYM),
    AtomKind.STREAM_LUT_I8: (0, "i8", TensorAtom.STREAM_LUT_I8),
}
_TENSOR_ATOM_INFO: dict[TensorAtom, tuple[ExecCodomain, float]] = {
    TensorAtom.FP16: (ExecCodomain.F16, 2.0),
    TensorAtom.ZERO: (ExecCodomain.ZERO, 0.0), TensorAtom.FP32: (ExecCodomain.F32, 4.0), TensorAtom.BF16: (ExecCodomain.BF16, 2.0),
    TensorAtom.FP8_E4M3: (ExecCodomain.FP8, 1.0), TensorAtom.INT8_SYM: (ExecCodomain.I8, 1.0), TensorAtom.STREAM_LUT_I8: (ExecCodomain.I8, 1.0),
    TensorAtom.INT4_SYM: (ExecCodomain.I4, 0.5), TensorAtom.NVFP4_E2M1: (ExecCodomain.FP4, 0.5),
}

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


def _codec_leaf(expr: CodecExpr) -> CodecExpr:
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


def _is_zero_codec_expr(codec: CodecExpr | None, *, is_zero_flag: bool = False) -> bool:
    if is_zero_flag or codec == ATOM_ZERO: return True
    if codec is None: return False
    leaves = _iter_codec_leaves(codec)
    return bool(leaves) and all(_is_zero_leaf(lf) for lf in leaves)


def _codec_basis_and_gauge(codec: CodecExpr) -> tuple[OrthoBasis, bool, bool]:
    bases: list[OrthoBasis] = []
    unfolded_diag = False
    stack: list[tuple[CodecExpr, frozenset[int]]] = [(codec, frozenset())]
    while stack:
        cur, ancestors = stack.pop()
        if id(cur) in ancestors:
            continue
        next_anc = ancestors | {id(cur)}
        unw = cur.unwrap_transforms()
        bases.extend(unw.ortho_bases)
        if any(not g.folded_into_norm for g in unw.gauges):
            unfolded_diag = True
        if unw.core is cur or id(unw.core) not in next_anc:
            core_anc = next_anc | {id(unw.core)}
            for ch in reversed(_iter_codec_children(unw.core)):
                stack.append((ch, core_anc))
    had_basis = next((b for b in bases if b == RAD_FWHT64_BASIS or b.is_hadamard), None)
    return (had_basis or IDENTITY_BASIS), (had_basis is not None), unfolded_diag

def _propagate_antithetic_walsh_row(expr: CodecExpr, walsh_row: int) -> CodecExpr:
    wr = int(walsh_row) & 63
    if wr == 0: return expr
    if isinstance(expr, OrthoWrap):
        nb = antithetic_fwht64_basis(wr, axis=expr.basis.axis) if expr.basis == RAD_FWHT64_BASIS else expr.basis
        return dc_replace(expr, basis=nb, inner=_propagate_antithetic_walsh_row(expr.inner, wr))
    if isinstance(expr, DiagonalGauge): return dc_replace(expr, inner=_propagate_antithetic_walsh_row(expr.inner, wr))
    if isinstance(expr, SparseOutlierSplit): return dc_replace(expr, bulk=_propagate_antithetic_walsh_row(expr.bulk, wr))
    if isinstance(expr, BlockSplitSum): return dc_replace(expr, strata=tuple(dc_replace(s, codec=_propagate_antithetic_walsh_row(s.codec, wr)) for s in expr.strata))
    return expr


@dataclass(frozen=True)
class PhysicalStreamSpec:
    """One typed physical tensor stream carried by an edge (data, row_scale, blk64_scale, or hi_data)."""

    role: StreamRole
    atom: TensorAtom
    granularity: str = "elem"
    q_max: int = 127
    extent_k: int = 0
    storage_dtype: ExecCodomain | None = None

    def __post_init__(self) -> None:
        q = int(self.q_max)
        if not (1 <= q <= 127):
            raise ValueError(f"PhysicalStreamSpec.q_max must be in [1, 127], got {q!r}")
        object.__setattr__(self, "q_max", q)
        ek = int(self.extent_k)
        if ek < 0:
            raise ValueError(f"PhysicalStreamSpec.extent_k must be >= 0, got {ek!r}")
        object.__setattr__(self, "extent_k", ek)


def _leaf_atom_and_scales(leaf: CodecExpr) -> tuple[TensorAtom, int, bool, bool]:
    """Classify a single leaf ``CodecExpr`` into ``(atom, default_q_max, needs_row_scale, needs_blk64_scale)``."""
    if isinstance(leaf, CodecAtom):
        _, _, ta = _ATOM_CODOMAIN_INFO.get(leaf.kind, (0, "i4", TensorAtom.INT4_SYM))
        dq = 31 if leaf.kind is AtomKind.INT6 else 127
        rs = ta in (TensorAtom.INT8_SYM, TensorAtom.STREAM_LUT_I8)
        bs = ta in (TensorAtom.FP8_E4M3, TensorAtom.INT4_SYM, TensorAtom.NVFP4_E2M1)
        return ta, dq, rs, bs
    if isinstance(leaf, StreamLutCode):
        ta = TensorAtom.STREAM_LUT_I8 if leaf.codebook_codomain == ExecCodomain.I8 else TensorAtom.BF16
        return ta, 127, (ta is TensorAtom.STREAM_LUT_I8), False
    if isinstance(leaf, MixedRadixPack):
        return TensorAtom.INT8_SYM, max(1, min(127, int(leaf.q_a_max))), True, False
    if isinstance(leaf, OzakiCrtCode):
        return TensorAtom.INT8_SYM, 127, True, False
    return TensorAtom.BF16, 127, False, False


def _default_streams_for_codec(
    codec: CodecExpr, *, is_zero: bool = False, index_dtype: IndexDtype = IndexDtype.NONE,
    row_scaled: bool | None = None, blk64_scaled: bool = False,
    q_max: int | None = None, hi_k: int = 0,
) -> tuple[PhysicalStreamSpec, ...]:
    if index_dtype is not IndexDtype.NONE:
        return (PhysicalStreamSpec(StreamRole.DATA, TensorAtom.FP32, "elem"),)
    if _is_zero_codec_expr(codec, is_zero_flag=is_zero):
        return (PhysicalStreamSpec(StreamRole.DATA, TensorAtom.ZERO, "elem"),)
    primary = _codec_leaf(codec)
    ta, def_q, p_rs, p_bs = _leaf_atom_and_scales(primary)
    eff_q = def_q if q_max is None else int(q_max)
    # Aggregate scale stream requirements across ALL non-zero leaves of composite trees (03 L17).
    all_leaves = [
        lf for lf in _iter_codec_leaves(codec)
        if not (lf == ATOM_ZERO or (isinstance(lf, CodecAtom) and lf.kind == AtomKind.ZERO))
    ]
    any_rs, any_bs = p_rs, p_bs
    for lf in all_leaves:
        _, _, l_rs, l_bs = _leaf_atom_and_scales(lf)
        any_rs = any_rs or l_rs
        any_bs = any_bs or l_bs
    eff_rs = any_rs if row_scaled is None else bool(row_scaled)
    eff_bs = bool(blk64_scaled) or (any_bs if len(all_leaves) > 1 else ((not eff_rs) and p_bs))
    s_list: list[PhysicalStreamSpec] = [PhysicalStreamSpec(StreamRole.DATA, ta, "elem", q_max=eff_q)]
    if eff_bs:
        s_list.append(PhysicalStreamSpec(StreamRole.BLK64_SCALE, TensorAtom.FP32, "blk64"))
    if eff_rs:
        s_list.append(PhysicalStreamSpec(StreamRole.ROW_SCALE, TensorAtom.FP32, "row"))
    if int(hi_k) > 0:
        s_list.append(PhysicalStreamSpec(StreamRole.HI_DATA, TensorAtom.BF16, "elem", extent_k=int(hi_k)))
    return tuple(s_list)


@dataclass(frozen=True)
class PhysicalEdgeRepr:
    """Single physical-bundle edge representation carrying ``(BasisType, GaugeType, CodecExpr, streams)``."""

    basis: BasisType = IDENTITY_BASIS_TYPE
    gauge: GaugeType = UNIT_GAUGE_TYPE
    codec: CodecExpr = ATOM_WIRE_BF16
    streams: tuple[PhysicalStreamSpec, ...] = (PhysicalStreamSpec(StreamRole.DATA, TensorAtom.BF16, "elem"),)
    index_dtype: IndexDtype = IndexDtype.NONE
    radix_pack: tuple[int, int] = (1, 1)
    skip_mask_block: int = 0
    active_block_frac: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.codec, CodecExpr):
            raise TypeError("PhysicalEdgeRepr requires a CodecExpr")
        if not isinstance(self.index_dtype, IndexDtype):
            raise TypeError("PhysicalEdgeRepr requires an IndexDtype")
        raw_st: Any = self.streams
        if not isinstance(raw_st, tuple) or not raw_st:
            raise ValueError(f"PhysicalEdgeRepr.streams must be a non-empty tuple of PhysicalStreamSpec, got {raw_st!r}")
        raw_rp: Any = self.radix_pack
        rp = (int(raw_rp[0]), int(raw_rp[1])) if isinstance(raw_rp, (tuple, list)) and len(raw_rp) == 2 else (1, 1)
        if rp[0] < 1 or rp[1] < 1:
            raise ValueError(f"PhysicalEdgeRepr.radix_pack entries must be >= 1, got {rp!r}")
        object.__setattr__(self, "radix_pack", rp)
        smb = int(self.skip_mask_block)
        if smb < 0 or (smb > 0 and (smb & (smb - 1)) != 0):
            raise ValueError(f"PhysicalEdgeRepr.skip_mask_block must be 0 or a power of two, got {smb!r}")
        object.__setattr__(self, "skip_mask_block", smb)
        abf = float(self.active_block_frac)
        if not (0.0 < abf <= 1.0):
            raise ValueError(f"PhysicalEdgeRepr.active_block_frac must be in (0, 1], got {abf!r}")
        object.__setattr__(self, "active_block_frac", abf)

    @classmethod
    def from_codec(
        cls, codec: CodecExpr, *, basis: BasisType | None = None, gauge: GaugeType | None = None,
        is_measure_zero: bool = False, index_dtype: IndexDtype = IndexDtype.NONE,
        streams: tuple[PhysicalStreamSpec, ...] | None = None,
        row_scaled: bool | None = None, blk64_scaled: bool = False,
        q_max: int | None = None, hi_k: int = 0,
        radix_pack: tuple[int, int] = (1, 1),
        skip_mask_block: int = 0, active_block_frac: float = 1.0,
    ) -> PhysicalEdgeRepr:
        if index_dtype is not IndexDtype.NONE:
            st = streams if streams is not None else _default_streams_for_codec(ATOM_FP32, index_dtype=index_dtype)
            return cls(IDENTITY_BASIS_TYPE, UNIT_GAUGE_TYPE, ATOM_FP32, st, index_dtype, radix_pack, skip_mask_block, active_block_frac)
        if _is_zero_codec_expr(codec, is_zero_flag=is_measure_zero):
            st = streams if streams is not None else _default_streams_for_codec(ATOM_ZERO, is_zero=True)
            return cls(IDENTITY_BASIS_TYPE, UNIT_GAUGE_TYPE, ATOM_ZERO, st, IndexDtype.NONE, radix_pack, skip_mask_block, active_block_frac)
        _, in_had, unfolded_diag = _codec_basis_and_gauge(codec)
        st = streams if streams is not None else _default_streams_for_codec(codec, row_scaled=row_scaled, blk64_scaled=blk64_scaled, q_max=q_max, hi_k=hi_k)
        def _collect_bases_and_gauges(expr: Any) -> tuple[list[Any], list[Any]]:
            bases_out: list[Any] = []
            gauges_out: list[Any] = []
            stack_bg: list[tuple[Any, frozenset[int]]] = [(expr, frozenset())]
            while stack_bg:
                cur_bg, anc_bg = stack_bg.pop()
                if not isinstance(cur_bg, CodecExpr) or id(cur_bg) in anc_bg:
                    continue
                next_anc = anc_bg | {id(cur_bg)}
                unw = cur_bg.unwrap_transforms()
                bases_out.extend(unw.ortho_bases)
                gauges_out.extend(unw.gauges)
                core = unw.core
                if core is cur_bg or id(core) not in next_anc:
                    core_anc = next_anc | {id(core)}
                    for ch in reversed(_iter_codec_children(core)):
                        stack_bg.append((ch, core_anc))
            return bases_out, gauges_out

        all_bases, all_gauges = _collect_bases_and_gauges(codec)
        eff_basis = basis
        if eff_basis is None:
            had_b = next((b for b in all_bases if getattr(b, "is_hadamard", False)), None)
            if had_b is not None:
                is_tr_b = any(isinstance(nd, OrthoWrap) and nd.basis == had_b and bool(nd.is_transposed) for nd in codec.walk())
                eff_basis = had_b.to_basis_type(is_transposed=is_tr_b)
            elif in_had:
                eff_basis = FWHT64_BASIS_TYPE
            else:
                eff_basis = IDENTITY_BASIS_TYPE
        eff_gauge = gauge
        if eff_gauge is None:
            uf_gauges = [g for g in all_gauges if not g.folded_into_norm]
            if uf_gauges:
                gid = (
                    f"diag_a{float(uf_gauges[0].alpha):g}"
                    if len(uf_gauges) == 1
                    else "diag_" + "+".join(f"a{float(g.alpha):g}" for g in uf_gauges)
                )
                eff_gauge = DiagGauge(gid, positive=True, alpha=float(uf_gauges[0].alpha) if len(uf_gauges) == 1 else None)
            else:
                eff_gauge = DiagGauge("coded", positive=True) if unfolded_diag else UNIT_GAUGE_TYPE
        return cls(
            eff_basis,
            eff_gauge,
            codec, st, IndexDtype.NONE, radix_pack, skip_mask_block, active_block_frac,
        )

    @property
    def data_stream(self) -> PhysicalStreamSpec:
        return next((s for s in self.streams if s.role == StreamRole.DATA), self.streams[0])

    @property
    def strata_terms(self) -> BilinearTermExpr:
        return to_bilinear_terms(self.codec)

    @property
    def is_multi_stratum(self) -> bool:
        return len(self.strata_terms.terms) > 1

    @property
    def radix_spec(self) -> RadixSpec | None:
        core = self.codec.unwrap_transforms().core
        return core.radix_spec if isinstance(core, MixedRadixPack) else None

    @property
    def tensor_atom(self) -> TensorAtom:
        return TensorAtom.FP32 if self.is_index else self.data_stream.atom

    @property
    def exec_codomain(self) -> ExecCodomain:
        return self.index_dtype.value if self.is_index else self.data_stream.storage_dtype or _TENSOR_ATOM_INFO[self.data_stream.atom][0]

    @property
    def bytes_per_elem(self) -> float:
        if self.is_index: return float(self.index_dtype.byte_width)
        if self.data_stream.storage_dtype == ExecCodomain.F16: return 2.0
        if self.data_stream.storage_dtype == ExecCodomain.I8: return 1.0
        if self.radix_pack[0] > 1: return 1.0 / float(self.radix_pack[0])
        return _TENSOR_ATOM_INFO[self.data_stream.atom][1]

    @property
    def outlier_split_k(self) -> int:
        return next((s.extent_k for s in self.streams if s.role == StreamRole.HI_DATA), 0)

    @property
    def q_max(self) -> int:
        return self.data_stream.q_max

    @property
    def has_row_scale(self) -> bool:
        return any(s.role == StreamRole.ROW_SCALE for s in self.streams)

    @property
    def has_blk64_scale(self) -> bool:
        return any(s.role == StreamRole.BLK64_SCALE for s in self.streams)

    frame = property(lambda self: AlgebraicFrame(self.basis, self.gauge))
    is_identity_basis = property(lambda self: isinstance(self.basis, IdentityBasis))
    is_fwht64 = property(lambda self: isinstance(self.basis, Fwht64Basis))
    is_rope = property(lambda self: isinstance(self.basis, RopeBasis))
    is_index = property(lambda self: self.index_dtype is not IndexDtype.NONE)
    is_radix_packed = property(lambda self: self.radix_pack != (1, 1))
    has_outlier_split = property(lambda self: self.outlier_split_k > 0)
    has_skip_mask = property(lambda self: self.skip_mask_block > 0)
    codec_label = property(lambda self: self.exec_codomain.value if self.is_index else self.codec.label())
    is_zero = property(lambda self: not self.is_index and self.tensor_atom is TensorAtom.ZERO)
    is_f32 = property(lambda self: not self.is_index and self.tensor_atom is TensorAtom.FP32)
    is_bf16 = property(lambda self: not self.is_index and self.tensor_atom is TensorAtom.BF16)
    is_fp8 = property(lambda self: not self.is_index and self.tensor_atom is TensorAtom.FP8_E4M3)
    is_i8 = property(lambda self: not self.is_index and self.exec_codomain == ExecCodomain.I8)
    is_subbyte_4b = property(lambda self: not self.is_index and self.exec_codomain in (ExecCodomain.I4, ExecCodomain.FP4))
    is_quantized = property(lambda self: not self.is_index and (self.is_fp8 or self.is_i8 or self.is_subbyte_4b))

    def pretty(self) -> str:
        st_s = "+".join(
            f"{s.role}:{s.atom.value}" + (f"@q{s.q_max}" if s.role == StreamRole.DATA and s.q_max < 127 else "") + (f"@k{s.extent_k}" if s.extent_k > 0 else "")
            for s in self.streams
        )
        rp = f", radix_pack={self.radix_pack[0]}x{self.radix_pack[1]}" if self.radix_pack != (1, 1) else ""
        sm_s = f", skip_mask={self.skip_mask_block}@{self.active_block_frac:.2f}" if self.skip_mask_block > 0 else ""
        return f"({self.basis.pretty()}, {self.gauge.pretty()}, {self.exec_codomain}, {self.codec_label}, [{st_s}]{rp}{sm_s})"


STD_F32_STATE = PhysicalEdgeRepr.from_codec(ATOM_FP32)
STD_I32_STATE = PhysicalEdgeRepr.from_codec(ATOM_FP32, index_dtype=IndexDtype.I32)
STD_U32_STATE = PhysicalEdgeRepr.from_codec(ATOM_FP32, index_dtype=IndexDtype.U32)
STD_BF16_STATE = PhysicalEdgeRepr.from_codec(ATOM_WIRE_BF16)
_NAX_F16_STATE = PhysicalEdgeRepr.from_codec(ATOM_FP16, streams=(PhysicalStreamSpec(StreamRole.DATA, TensorAtom.FP16, storage_dtype=ExecCodomain.F16),))
_NAX_I8_STATE = PhysicalEdgeRepr.from_codec(ATOM_INT8, streams=(PhysicalStreamSpec(StreamRole.DATA, TensorAtom.INT8_SYM, storage_dtype=ExecCodomain.I8),))
HAD64_BF16_STATE = PhysicalEdgeRepr.from_codec(OrthoWrap(RAD_FWHT64_BASIS, ATOM_WIRE_BF16))
STD_I6_STATE = PhysicalEdgeRepr.from_codec(ATOM_INT6, row_scaled=True, q_max=31)
HAD64_I6_STATE = PhysicalEdgeRepr.from_codec(OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT6), row_scaled=True, q_max=31)
STD_I8_STATE = PhysicalEdgeRepr.from_codec(ATOM_INT8)
HAD64_I8_STATE = PhysicalEdgeRepr.from_codec(OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT8))
RADIX2X8_I8_STATE = PhysicalEdgeRepr.from_codec(ATOM_INT8, radix_pack=(2, 8))
STD_FP8_STATE = PhysicalEdgeRepr.from_codec(ATOM_FP8_E4M3)
HAD64_FP8_STATE = PhysicalEdgeRepr.from_codec(OrthoWrap(RAD_FWHT64_BASIS, ATOM_FP8_E4M3))
HAD64_I4_STATE = PhysicalEdgeRepr.from_codec(OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT4))
STD_FP4_STATE = PhysicalEdgeRepr.from_codec(ATOM_FP4_E2M1)
SEL2_I4_STATE = PhysicalEdgeRepr.from_codec(SparseOutlierSplit(2, 64, ATOM_WIRE_BF16, ATOM_INT4))
HAD64_SEL2_I4_STATE = PhysicalEdgeRepr.from_codec(OrthoWrap(RAD_FWHT64_BASIS, SparseOutlierSplit(2, 64, ATOM_WIRE_BF16, ATOM_INT4)))
SEL2_FP8_STATE = PhysicalEdgeRepr.from_codec(SparseOutlierSplit(2, 64, ATOM_WIRE_BF16, ATOM_FP8_E4M3))
SEL2_FP4_STATE = PhysicalEdgeRepr.from_codec(SparseOutlierSplit(2, 64, ATOM_FP8_E4M3, ATOM_FP4_E2M1))
MR1X2_I8_STATE = PhysicalEdgeRepr.from_codec(MixedRadixPack(ATOM_INT8, 1, 2, 1, 64, 64, 1.0, q_a_max=3, q_w_max=1))
HAD64_MR1X2_I8_STATE = PhysicalEdgeRepr.from_codec(OrthoWrap(RAD_FWHT64_BASIS, MixedRadixPack(ATOM_INT8, 1, 2, 1, 64, 64, 1.0, q_a_max=3, q_w_max=1)))
HAD64_SLUT4_STATE = PhysicalEdgeRepr.from_codec(OrthoWrap(RAD_FWHT64_BASIS, StreamLutCode(4, 1, 1, ExecCodomain.I8, True, scale_fmt=ScaleFmt.BLK64_FP16)))
STD_ZERO_STATE = PhysicalEdgeRepr.from_codec(ATOM_ZERO)


def default_candidate_states_for_node(node: NodeArch) -> tuple[PhysicalEdgeRepr, ...]:
    """Derive honest physical edge candidate states directly from ``node.primary_cu.mma_units``."""
    states: list[PhysicalEdgeRepr] = [
        STD_BF16_STATE, HAD64_BF16_STATE,
        STD_I6_STATE, HAD64_I6_STATE,
        SEL2_I4_STATE, HAD64_SEL2_I4_STATE,
    ]
    if node.supports_mma(HwOperand.I8):
        states.extend((MR1X2_I8_STATE, HAD64_MR1X2_I8_STATE, HAD64_SLUT4_STATE))
    if node.supports_mma(HwOperand.FP8):
        states.extend((STD_FP8_STATE, HAD64_FP8_STATE, SEL2_FP8_STATE))
    if node.supports_mma(HwOperand.FP4):
        states.extend((STD_FP4_STATE, SEL2_FP4_STATE))
    return tuple(states)


@dataclass(frozen=True)
class ActivationAllocation:
    transducer: CodecTransducerSpec
    rows: int
    layout: tuple[int, int, int]
    conversion_us: float
    fused_us: float | None = None
    replaces_input: bool = False


@dataclass(frozen=True)
class OpNodeLoweringChoice:
    node_id: str; op_kind: str; input_state: PhysicalEdgeRepr; output_state: PhysicalEdgeRepr
    plan: ParetoTilePlan | None; isa: LoweringISA; node_est_us: float; fused_boundary_pack: bool
    tile_program: TileMonoidProgram | None = None
    wire_codec: CodecExpr | None = None
    weight_codec: CodecExpr | None = None
    bilinear_pair: BilinearPairSpec | None = None
    activation: ActivationAllocation | None = None
    epilogue: tuple[str, ...] = ()
    output_row_support: OutputRowSupport | None = None

    @property
    def nax_activation_fused(self) -> bool:
        return self.activation is not None and self.activation.fused_us is not None


def _pair_error(name: str, pair: BilinearPairSpec) -> ErrorCertificate:
    return ErrorCertificate(
        kl_divergence=pair.coupled_kl, rel_rmse_bound=math.sqrt(pair.coupled_mse),
        witness_tier=WitnessTier.RATE_DISTORTION, sources=((name, pair.w_expr),),
    )


@dataclass(frozen=True)
class AllocationOption:
    choice: OpNodeLoweringChoice
    error: ErrorCertificate
    epilogue_us: float


@dataclass(frozen=True)
class AllocationPolicy:
    """Logical ports and candidate annotations with a scheduled witness."""
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    options: tuple[AllocationOption, ...]
    selected: int
    start_us: float
    end_us: float

    @property
    def decision(self) -> AllocationOption:
        return self.options[self.selected]


@dataclass(frozen=True)
class SeamTransition:
    src_node: str; dst_node: str; src_state: PhysicalEdgeRepr; dst_state: PhysicalEdgeRepr
    transition_us: float; fused: bool; reason: str


@dataclass(frozen=True)
class GraphLoweringPlan:
    node_sku: str; choices: dict[str, OpNodeLoweringChoice]; seams: tuple[SeamTransition, ...]
    total_est_us: float; eliminated_seam_bytes: int; eliminated_seam_us: float
    shared_weight_conflicts: tuple[tuple[str, int, int], ...] = ()
    allocations: tuple[AllocationPolicy, ...] = ()
    allocated_error: ErrorCertificate = field(default_factory=ErrorCertificate.identity)
    sensitivities: tuple[tuple[int, float], ...] = ()

    def to_summary_dict(self) -> dict[str, Any]:
        fused = sum(1 for s in self.seams if s.fused)
        return {
            "node_sku": self.node_sku, "num_nodes": len(self.choices), "num_seams": len(self.seams),
            "fused_seams": fused, "zero_copy_seams": sum(1 for s in self.seams if s.src_state == s.dst_state),
            "materialized_seams": len(self.seams) - fused, "total_est_us": round(self.total_est_us, 4),
            "eliminated_seam_bytes": int(self.eliminated_seam_bytes), "eliminated_seam_us": round(self.eliminated_seam_us, 4),
            "shared_weight_conflicts": [
                {"weight_edge": w, "num_frames": nf, "extra_vram_bytes": eb}
                for w, nf, eb in self.shared_weight_conflicts
            ],
            "node_isas": {nid: ch.isa.value for nid, ch in self.choices.items()},
            "node_states": {nid: {"op_kind": ch.op_kind, "input_state": ch.input_state.pretty(), "output_state": ch.output_state.pretty(), "isa": ch.isa.value, "node_est_us": round(ch.node_est_us, 4), "fused_boundary_pack": ch.fused_boundary_pack} for nid, ch in self.choices.items()},
        }


# ---------------------------------------------------------------------------
# 2. Algebraic Legality (Closed TileOp Algebra) & Seam Cost
# ---------------------------------------------------------------------------


def _eff_dram_bytes_per_us(node: NodeArch) -> float:
    return max(1e-6, float(node.total_dram_bw_gbs) * float(node.mem_bw_efficiency) * 1e3)


def _nax_activation_seam_us(
    ts: CodecTransducerSpec, rows: int, source: PhysicalEdgeRepr, node: NodeArch, *,
    producer: TileMonoidProgram | None = None, producer_input_bytes: float = 0.0,
) -> float:
    if producer is None:
        return nax_activation_seam_cost_us(ts, rows, node, source.bytes_per_elem)
    alu_ops, sfu_ops = scalar_expr_op_counts(producer.op.expr)
    return nax_activation_seam_cost_us(
        ts, rows, node, producer_input_bytes,
        producer_alu_ops=alu_ops + 2 * source.is_bf16, producer_sfu_ops=sfu_ops,
    )


def _nax_activation_layout(prog: TileMonoidProgram) -> tuple[int, int, int]:
    from .tile_monoid_ir import layout_strides_2d

    return layout_strides_2d(
        prog.inputs[0].layout,
        def_sr=1 if prog.op.trans_a else prog.k, def_sc=prog.m if prog.op.trans_a else 1,
    )


def _nax_fused_seam_us(
    ts: CodecTransducerSpec, rows: int, source: PhysicalEdgeRepr, node: NodeArch,
    layout: tuple[int, int, int], producer: TileMonoidProgram, original: IRNode,
    inputs: Sequence[tuple[PhysicalEdgeRepr, int]],
) -> float:
    op = producer.op
    extent = rows * ts.k_dim
    effects = original.effects
    if (not isinstance(op, PointwiseOp) or op.broadcast_mod or effects.mutates
        or effects.collective is not None or effects.fence_scope != "NONE"
        or layout != (ts.k_dim, 1, 0)
        or not source.is_identity_basis or not (source.is_f32 or source.is_bf16)
        or int(producer.batch) * int(producer.m) * int(producer.n) != extent
        or len(inputs) != len(op.input_vars)
        or any(size != extent or not state.is_identity_basis or not (state.is_f32 or state.is_bf16)
               or state.has_row_scale or state.has_blk64_scale for state, size in inputs)):
        return math.inf
    return _nax_activation_seam_us(ts, rows, source, node, producer=producer,
                                   producer_input_bytes=sum(state.bytes_per_elem for state, _ in inputs))


def _supports_stream_ext(op: TileOp) -> bool:
    return isinstance(op, PointwiseOp) or (isinstance(op, RowFoldOp) and op.is_euclidean_norm and not op.is_bwd)


def _op_epilogue_fusible(op: TileOp) -> bool:
    if isinstance(op, PointwiseOp): return op.is_epilogue_fusible
    if isinstance(op, RowFoldOp): return op.is_norm
    if isinstance(op, Stream2COp): return op.is_standard_softmax
    return False


def check_op_state_legality(
    op: TileOp, state: PhysicalEdgeRepr, *, gain_mode: ScanGainMode = ScanGainMode.SCALAR,
    monoid_kind: MonoidKind | None = None, combine_ir: Any = None, scalar_norm_weight: bool = False, wire_hadamard_legal: bool = True,
) -> AlgebraicFrame:
    """Fail-closed Phase-1 ``Basis x Gauge`` legality check driven structurally by ``TileOp`` & ``MonoidCombineIR``."""
    from .algebra import (
        ALG_C1_LIFTED, GUMBEL_MAX_COMBINE_IR, MIN_COMBINE_IR,
        MonoidCombineIR, classify_monoid_algebra,
    )
    from .basis_gauge_types import check_monoid_fold

    top = op
    kind, frame = tile_op_label(top), state.frame
    eff_cir = combine_ir if isinstance(combine_ir, MonoidCombineIR) else (top.combine if isinstance(top, TransferOp) and isinstance(top.combine, MonoidCombineIR) else None)
    if eff_cir is not None:
        mp = classify_monoid_algebra(eff_cir)
        if mp.is_matrix_scan:
            return check_c2_matrix_scan(frame)
        if mp.is_affine_scan:
            return check_c2_affine_scan(frame, gain_mode=gain_mode)
        if mp.alg_class == ALG_C1_LIFTED:
            if mp.is_online_softmax:
                return check_c1_monoid(frame, MonoidKind.C1_ONLINE_SOFTMAX)
            if mp.is_welford:
                return check_c1_monoid(frame, MonoidKind.C1_WELFORD)
            if eff_cir == GUMBEL_MAX_COMBINE_IR:
                return check_c1_monoid(frame, MonoidKind.C1_GUMBEL_MAX)
            return check_c1_monoid(frame, MonoidKind.C1_ONLINE_LSE)
        if mp.is_nonlinear_coord and not mp.is_product:
            mk_ord = MonoidKind.C0_MIN if eff_cir == MIN_COMBINE_IR else MonoidKind.C0_MAX
            return check_c0_order_monoid(frame, mk_ord)
        if mp.is_nonlinear_coord and mp.is_product:
            if not frame.is_identity_basis or not frame.is_unit_gauge:
                raise BasisGaugeTypeError(f"Non-linear custom C0 monoid {eff_cir.scalar_carriers!r} requires (Identity, Unit), got {frame.pretty()}", op=kind, expected="(Identity, Unit)", actual=frame.pretty())
            return frame
        if isinstance(top, TransferOp) and (isinstance(frame.basis, RopeBasis) or (not wire_hadamard_legal and not frame.is_identity_basis)):
            raise BasisGaugeTypeError(f"transfer illegal frame {frame.pretty()}", op=kind, expected="(Identity, Unit)", actual=frame.pretty())
        return check_monoid_fold(frame, MonoidKind.C0_ADD, gain_mode=gain_mode)
    if monoid_kind is not None:
        if monoid_kind in (MonoidKind.C0_MAX, MonoidKind.C0_MIN): return check_c0_order_monoid(frame, monoid_kind)
        if monoid_kind is MonoidKind.C2_AFFINE_SCAN: return check_c2_affine_scan(frame, gain_mode=gain_mode)
        if monoid_kind is MonoidKind.C2_MATRIX_SCAN: return check_c2_matrix_scan(frame)
        if monoid_kind in (MonoidKind.C1_ONLINE_SOFTMAX, MonoidKind.C1_ONLINE_LSE, MonoidKind.C1_WELFORD, MonoidKind.C1_GUMBEL_MAX): return check_c1_monoid(frame, monoid_kind)
    if isinstance(top, ScanOp):
        if top.is_single_step: return check_add(frame, frame, op_name=kind)
        if top.is_matrix_scan: return check_c2_matrix_scan(frame)
        eff_gm = ScanGainMode.SCALAR if top.gain_rank == 0 else gain_mode
        return check_c2_affine_scan(frame, gain_mode=eff_gm)
    if isinstance(top, RowFoldOp):
        if ok := top.order_kind:
            return check_c0_order_monoid(frame, MonoidKind.C0_MIN if ok == MonoidKind.MIN else MonoidKind.C0_MAX)
        if top.is_norm:
            checked = check_rms_norm(frame)
            if not scalar_norm_weight and not frame.is_identity_basis: raise BasisGaugeTypeError(f"{kind} with affine weight requires Identity basis, got {frame.pretty()}", op=kind, expected="(Identity, Unit)", actual=frame.pretty())
            return check_c1_monoid(checked, MonoidKind.C1_WELFORD) if top.is_welford else checked
        return frame
    if isinstance(top, Stream2COp):
        if top.is_standard_softmax:
            checked = check_c1_monoid(frame, MonoidKind.C1_ONLINE_SOFTMAX)
            if not frame.is_unit_gauge: raise BasisGaugeTypeError(f"{kind} requires Unit gauge, got {frame.pretty()}", op=kind, expected="(Identity|FWHT64, Unit)", actual=frame.pretty())
            return checked
        return frame
    if isinstance(top, PointwiseOp):
        if not top.is_linear_in_basis:
            if not frame.is_identity_basis or not frame.is_unit_gauge: raise BasisGaugeTypeError(f"Nonlinear op {kind!r} requires (Identity, Unit), got {frame.pretty()}", op=kind, expected="(Identity, Unit)", actual=frame.pretty())
            return frame
        return check_add(frame, frame, op_name=kind) if top.is_additive else frame
    if isinstance(top, ContractOp):
        if isinstance(frame.basis, RopeBasis): raise BasisGaugeTypeError(f"{kind} cannot absorb position-dependent {frame.basis.pretty()}", op=kind, expected="Identity|FWHT64", actual=frame.pretty())
        return frame
    if isinstance(top, TransferOp):
        ck_t = top.collective_kind.canonical
        if isinstance(frame.basis, RopeBasis) or (not wire_hadamard_legal and not frame.is_identity_basis): raise BasisGaugeTypeError(f"transfer illegal frame {frame.pretty()}", op=kind, expected="(Identity, Unit)", actual=frame.pretty())
        if ck_t in (CollectiveAlgebra.ONLINE_SOFTMAX, CollectiveAlgebra.C1_ONLINE_SOFTMAX, CollectiveAlgebra.ONLINE_SOFTMAX_CP, CollectiveAlgebra.HIER_SOFTMAX_REDUCE):
            return check_c1_monoid(frame, MonoidKind.C1_ONLINE_SOFTMAX)
        if ck_t in (CollectiveAlgebra.ONLINE_LSE, CollectiveAlgebra.C1_ONLINE_LSE):
            return check_c1_monoid(frame, MonoidKind.C1_ONLINE_LSE)
        if ck_t in (CollectiveAlgebra.WELFORD, CollectiveAlgebra.C1_WELFORD):
            return check_c1_monoid(frame, MonoidKind.C1_WELFORD)
        if ck_t in (CollectiveAlgebra.GUMBEL_MAX, CollectiveAlgebra.C1_GUMBEL_MAX):
            return check_c1_monoid(frame, MonoidKind.C1_GUMBEL_MAX)
        if ck_t in (CollectiveAlgebra.AFFINE_SCAN, CollectiveAlgebra.C2_AFFINE_SCAN, CollectiveAlgebra.AFFINE_SCAN_FWD, CollectiveAlgebra.AFFINE_SCAN_REV, CollectiveAlgebra.PREFIX_SCAN, CollectiveAlgebra.SUFFIX_SCAN):
            return check_c2_affine_scan(frame, gain_mode=gain_mode)
        if ck_t in (CollectiveAlgebra.MATRIX_SCAN, CollectiveAlgebra.C2_MATRIX_SCAN):
            return check_c2_matrix_scan(frame)
        return check_add(frame, frame, op_name=kind)
    return frame


def _describe_seam_change(src: PhysicalEdgeRepr, dst: PhysicalEdgeRepr, *, fused: bool) -> str:
    parts = [p for p in (
        ("enter_fwht64" if (src.is_identity_basis and dst.is_fwht64) else ("exit_fwht64" if (src.is_fwht64 and dst.is_identity_basis) else "basis_cast")) if src.basis != dst.basis else "",
        "gauge_scale" if src.gauge != dst.gauge else "",
        f"{src.exec_codomain}_to_{dst.exec_codomain}" if (src.exec_codomain != dst.exec_codomain or src.codec != dst.codec or src.index_dtype != dst.index_dtype) else "",
        f"q{dst.q_max}" if src.q_max != dst.q_max else "",
        ("add_row_scale" if dst.has_row_scale else "drop_row_scale") if src.has_row_scale != dst.has_row_scale else "",
        f"radix_{dst.radix_pack[0]}x{dst.radix_pack[1]}" if src.radix_pack != dst.radix_pack else "",
        f"osplit_{dst.outlier_split_k}" if src.outlier_split_k != dst.outlier_split_k else "",
        f"skipmask_{dst.skip_mask_block}" if src.skip_mask_block != dst.skip_mask_block else "",
    ) if p]
    return f"{'fused_epilogue' if fused else 'materialized_seam'}_{'_'.join(parts)}" if parts else "zero_copy_identity_seam"


def estimate_seam_transition_us(
    src_state: PhysicalEdgeRepr, dst_state: PhysicalEdgeRepr, num_elems: int, node: NodeArch, *,
    producer_supports_fused_epilogue: bool = False, consumer_op: TileOp | None = None,
    consumer_gain_mode: ScanGainMode = ScanGainMode.SCALAR, consumer_monoid_kind: MonoidKind | None = None,
    consumer_scalar_norm_weight: bool = False, consumer_wire_hadamard_legal: bool = True,
    downstream_op_chain: Sequence[tuple[TileOp, str]] = (),
) -> tuple[float, bool, str]:
    if consumer_op is not None:
        check_op_state_legality(consumer_op, dst_state, gain_mode=consumer_gain_mode, monoid_kind=consumer_monoid_kind, scalar_norm_weight=consumer_scalar_norm_weight, wire_hadamard_legal=consumer_wire_hadamard_legal)
    if src_state == dst_state: return (0.0, True, "zero_copy_identity_seam")
    n_el, bw = max(1, int(num_elems)), _eff_dram_bytes_per_us(node)
    prem_pen = 0.0
    if downstream_op_chain and (src_state.is_fwht64 or src_state.is_quantized or src_state.is_multi_stratum) and dst_state.is_identity_basis and dst_state.is_bf16:
        prem_pen = price_chain_homomorphic_flow(src_state.codec, downstream_op_chain, node_arch=node, num_elems=n_el).premature_decode_penalty_us
    b_in, b_out, alu_us = float(n_el) * src_state.bytes_per_elem, float(n_el) * dst_state.bytes_per_elem, 0.0
    def _alu(n_b: float, bw_gbs: float) -> float:
        return 0.0 if bw_gbs <= 0.0 else (n_b / (bw_gbs * 1e3))
    if src_state.is_multi_stratum or dst_state.is_multi_stratum:
        s_map = {t: t for t in src_state.strata_terms.terms}
        d_map = {t: t for t in dst_state.strata_terms.terms}
        changed_frac = 0.0
        for tk, st_t in s_map.items():
            if tk not in d_map:
                changed_frac += st_t.width_frac
                alu_us += _alu(float(n_el) * st_t.width_frac * 2.0, derive_codec_bw(node, codec_expr_structure(st_t.codec), basis_hoisted=False)[1])
        for tk, dt_t in d_map.items():
            if tk not in s_map:
                alu_us += _alu(float(n_el) * dt_t.width_frac * 2.0, derive_codec_bw(node, codec_expr_structure(dt_t.codec), basis_hoisted=False)[0])
        frac = min(1.0, max(0.0, changed_frac if changed_frac > 0.0 else 1.0))
        b_in, b_out = b_in * frac, b_out * frac
    else:
        if src_state.is_quantized or src_state.is_fwht64:
            alu_us += _alu(float(n_el) * 2.0, derive_codec_bw(node, codec_expr_structure(src_state.codec), basis_hoisted=not (src_state.is_fwht64 and not dst_state.is_fwht64))[1])
        if dst_state.is_quantized or dst_state.is_fwht64:
            alu_us += _alu(float(n_el) * 2.0, derive_codec_bw(node, codec_expr_structure(dst_state.codec), basis_hoisted=not (dst_state.is_fwht64 and not src_state.is_fwht64))[0])
    if producer_supports_fused_epilogue and not src_state.is_quantized and not (src_state.basis != dst_state.basis and (src_state.is_rope or dst_state.is_rope)):
        return (round(alu_us + prem_pen, 4), True, _describe_seam_change(src_state, dst_state, fused=True))
    return (round(float(node.launch_alpha_us) + max((b_in + b_out) / bw, alu_us) + prem_pen, 4), False, _describe_seam_change(src_state, dst_state, fused=False))


def _seam_materialized_bytes(src: PhysicalEdgeRepr, dst: PhysicalEdgeRepr, num_elems: int) -> int:
    return 0 if src == dst else int(round(float(max(1, int(num_elems))) * (src.bytes_per_elem + dst.bytes_per_elem)))


# ---------------------------------------------------------------------------
# 3. MeshIRGraph Node Analysis & Full TileMonoidProgram Lifting (0 Passthrough)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _NodeSpec:
    idx: int; node_id: str; op_kind: str; op: TileOp
    batch: int; m: int; n: int; k: int; out_elems: int
    producer_supports_fused_epilogue: bool; gain_mode: ScanGainMode; monoid_kind: MonoidKind | None
    scalar_norm_weight: bool; causal: bool; d_k: int; d_v: int; kv_len: int
    attached_program: TileMonoidProgram | None; attached_contract: TensorContract | None; attached_softmax: StreamingSoftmaxContract | None
    w_is_had: bool = False; w_is_f32: bool = False; w_is_zero: bool = False
    weight_codec: CodecExpr | None = None; eff_weight_codec: CodecExpr | None = None
    weight_b_domain: MixedTensorDomain | None = None; kv_codec: CodecExpr | None = None
    in_is_f32: bool = False; out_is_f32: bool = False; wire_hadamard_legal: bool = True; layer_idx: int = 0
    w_outlier_split_k: int = 0; w_radix_pack: tuple[int, int] = (1, 1); w_q_a_max: int = 127
    shared_gauge_group: tuple[str, ...] = ()
    index_map_preserves_last_axis: bool = False
    ir_node: IRNode | None = field(default=None, compare=False)
    index_pullback: LayoutMorphism | None = None


def _extract_mixed_radix_from_codec(wc: Any) -> MixedRadixPack | None:
    return next((n for n in wc.walk() if isinstance(n, MixedRadixPack)), None) if isinstance(wc, CodecExpr) else None


@dataclass(frozen=True)
class _DataEdge:
    src_idx: int; dst_idx: int; val_name: str; num_elems: int


def _is_weight_value(val: IRValue | None) -> bool:
    return val is not None and val.is_weight


_MG_DTYPE_BYTES: dict[int, float] = {MG_DTYPE_BF16: 2.0, MG_DTYPE_F16: 2.0, MG_DTYPE_F32: 4.0, MG_DTYPE_I32: 4.0, MG_DTYPE_U32: 4.0}
_ATOM_ID_BYTES: dict[AtomId, float] = {
    AtomId.BF16: 2.0, AtomId.FP32: 4.0, AtomId.FP8_E4M3: 1.0, AtomId.INT8_SYM: 1.0,
    AtomId.STREAM_LUT_I8: 1.0, AtomId.INT4_SYM: 0.5, AtomId.FP4_E2M1: 0.5, AtomId.LUT4_16: 0.5, AtomId.ZERO: 0.0,
}


def _mg_dtype_nbytes(mg_dtype: int, codec_descriptor: Any = None) -> float:
    if codec_descriptor is not None and (atom := getattr(codec_descriptor, "atom", None)) in _ATOM_ID_BYTES:
        return _ATOM_ID_BYTES[atom]
    return _MG_DTYPE_BYTES.get(int(mg_dtype), 2.0)


def _value_elems(val: IRValue | None) -> int:
    if val is None: return 0
    if val.shape: return int(math.prod(max(1, int(d)) for d in val.shape))
    bpe = _mg_dtype_nbytes(int(val.mg_dtype), getattr(val, "codec_descriptor", None))
    return max(0, int(round(float(val.nbytes) / bpe))) if bpe > 0.0 else 0


def _infer_node_op(ir_node: IRNode) -> TileOp:
    # SourceCall expansion is checked at the boundary to physical planning.
    return cast(TileOp, ir_node.op)


def _weight_codec_is_hadamard(wc: Any) -> bool:
    if wc is None: return False
    if isinstance(wc, CodecExpr): return wc.has_hadamard_basis or any(isinstance(sub, OrthoWrap) and sub.basis.is_hadamard for sub in wc.walk())
    ib = getattr(wc, "basis", None)
    return ib is not None and (ib == RAD_FWHT64_BASIS or bool(getattr(ib, "is_hadamard", False)))


def _val_is_zero(val: IRValue | None) -> bool:
    if val is None: return False
    ce, cd = getattr(val, "codec_expr", None), getattr(val, "codec_descriptor", None)
    return (isinstance(ce, CodecExpr) and _is_zero_codec_expr(ce)) or (cd is not None and cd.atom == AtomId.ZERO)


def _is_non_trivial_codec_expr(expr: Any) -> bool:
    return isinstance(expr, CodecExpr) and not (isinstance(expr, CodecAtom) and expr.kind in (AtomKind.BF16, AtomKind.FP32))


def _val_is_plain_bf16(val: IRValue | None) -> bool:
    if val is None: return False
    ce = getattr(val, "codec_expr", None)
    if isinstance(ce, CodecExpr): return isinstance(ce, CodecAtom) and ce.kind is AtomKind.BF16
    cd = getattr(val, "codec_descriptor", None)
    return True if cd is None else cd.atom == AtomId.BF16


def _extract_hadamard_ortho_basis(
    eff_wc: CodecExpr | None,
    wc: Any,
    attrs: NodeAnnotations,
    w_val: IRValue | None,
    w_cd: Any,
    raw_b_dom: MixedTensorDomain | None,
    ec: TensorContract | None,
) -> OrthoBasis | None:
    """Return the active Hadamard ``OrthoBasis`` carried by a contraction's codec/frame, or None."""
    for c_cand in (eff_wc, wc):
        if isinstance(c_cand, CodecExpr):
            unw = c_cand.unwrap_transforms()
            for ob in unw.ortho_bases:
                if getattr(ob, "is_hadamard", False):
                    return ob
            if isinstance(unw.core, MixedRadixPack):
                inner_unw = unw.core.inner.unwrap_transforms()
                for ob in inner_unw.ortho_bases:
                    if getattr(ob, "is_hadamard", False):
                        return ob
    w_b = getattr(w_val, "basis", None) if w_val is not None else None
    if isinstance(w_b, OrthoBasis) and w_b.is_hadamard:
        return w_b
    if (
        (w_val is not None and getattr(w_val, "in_hadamard_basis", False))
        or (w_b is not None and (w_b == RAD_FWHT64_BASIS or getattr(w_b, "is_hadamard", False)))
        or bool((attrs.in_hadamard_basis if attrs.in_hadamard_basis is not None else False))
        or (w_cd is not None and w_cd.basis == BasisKind.FWHT64)
        or any(getattr(s, "basis", "id") == "fwht64" for d in (raw_b_dom, ec.b_domain if ec is not None else None) if d is not None for s in d.strata)
    ):
        return RAD_FWHT64_BASIS
    return None


def _is_had_act_act_ta(op: TileOp, eff_wc: Any) -> bool:
    """True for transposed-A activation-activation contractions (e.g. ``linear_dw``) operating in a Hadamard weight frame."""
    return isinstance(op, ContractOp) and bool(op.trans_a) and not bool(op.trans_b) and _weight_codec_is_hadamard(eff_wc)


def _had_bf16_state_from_codec(eff_wc: Any) -> PhysicalEdgeRepr:
    if isinstance(eff_wc, CodecExpr):
        for ob in eff_wc.unwrap_transforms().ortho_bases:
            if getattr(ob, "is_hadamard", False):
                return PhysicalEdgeRepr.from_codec(OrthoWrap(ob, ATOM_WIRE_BF16))
    return HAD64_BF16_STATE


def _resolve_weight_codec_and_domain(
    ir_node: IRNode, values: Mapping[str, IRValue], ec: TensorContract | None, tp: TileMonoidProgram | None = None,
) -> tuple[bool, bool, bool, Any, CodecExpr | None, MixedTensorDomain | None]:
    """Derive canonical ``(w_is_had, w_is_f32, w_is_zero, explicit_wc, eff_wc, b_domain)`` with zero boolean-flag matrices."""
    w_val = (values.get(ir_node.inputs[1]) if (len(ir_node.inputs) > 1 and ir_node.inputs[1] is not None) else None) or next((values[inp] for inp in ir_node.inputs if inp is not None and _is_weight_value(values.get(inp))), None)
    w_ce = getattr(w_val, "codec_expr", None) if w_val is not None else None
    eff_tp = tp if isinstance(tp, TileMonoidProgram) else (ir_node.attrs.tile_program if isinstance(ir_node.attrs.tile_program, TileMonoidProgram) else None)
    wc = ir_node.attrs.weight_codec or ir_node.attrs.codec_expr or (eff_tp.weight_codec if eff_tp is not None else None) or (w_ce if _is_non_trivial_codec_expr(w_ce) else None)
    w_cd = getattr(w_val, "codec_descriptor", None) if w_val is not None else None
    raw_b_dom: MixedTensorDomain | None = (
        ir_node.attrs.b_domain if isinstance(ir_node.attrs.b_domain, MixedTensorDomain)
        else (ec.b_domain if (ec is not None and ec.b_domain is not None)
              else (eff_tp.inputs[1].domain if (eff_tp is not None and len(eff_tp.inputs) >= 2)
                    else (w_val.mixed_domain if (w_val is not None and isinstance(getattr(w_val, "mixed_domain", None), MixedTensorDomain)) else None)))
    )
    if _val_is_zero(w_val) or _is_zero_codec_expr(wc if isinstance(wc, CodecExpr) else None):
        return False, False, True, (wc if wc is not None else ATOM_ZERO), ATOM_ZERO, raw_b_dom

    eff_wc: CodecExpr | None = wc if isinstance(wc, CodecExpr) else (w_ce if isinstance(w_ce, CodecExpr) else None)
    if eff_wc is None and raw_b_dom is not None:
        eff_wc = lift_domain_to_codec_expr(raw_b_dom) or raw_b_dom.to_codec_expr()
    if eff_wc is None and w_cd is not None:
        eff_wc = w_cd.to_codec_expr()
    if eff_wc is None and ir_node.attrs.fp8_scales is not None:
        eff_wc = ATOM_FP8_E4M3
    if eff_wc is None and ec is not None and ec.compute_atom is not TensorAtom.BF16:
        eff_wc = MixedTensorDomain.uniform(max(1, int(ec.K)), ec.compute_atom).to_codec_expr()
    if eff_wc is None:
        eff_wc = ATOM_FP32 if (w_val is not None and int(w_val.mg_dtype) == 2) else ATOM_WIRE_BF16

    w_b = getattr(w_val, "basis", None) if w_val is not None else None
    # For activation-activation transposed-A contractions (linear_dw: dW = dY^T @ X, trans_a=True, trans_b=False):
    # slot 0 (dY) MUST stay in Identity basis (contracted along axis 0), while on Hadamard-coded layers slot 1 (X)
    # stays in the forward Hadamard basis X_had = X @ H_K^T so dW_had = dY^T @ X_had = dW @ H_K^T directly in the
    # Hadamard weight frame without destroying weight_codec!
    is_act_act_ta = isinstance(ir_node.op, ContractOp) and bool(ir_node.op.trans_a) and not _is_weight_value(w_val)
    if is_act_act_ta:
        w_f32_ta = w_val is not None and int(w_val.mg_dtype) == 2
        had_b = _extract_hadamard_ortho_basis(eff_wc, wc, ir_node.attrs, w_val, w_cd, raw_b_dom, ec)
        if had_b is not None:
            had_wc: CodecExpr = OrthoWrap(had_b, ATOM_WIRE_BF16)
            return False, False, False, had_wc, had_wc, None
        if w_f32_ta:
            return False, True, False, None, ATOM_FP32, raw_b_dom
        return False, False, False, None, ATOM_WIRE_BF16, raw_b_dom
    w_had = bool(
        (w_val is not None and getattr(w_val, "in_hadamard_basis", False))
        or (w_b is not None and (w_b == RAD_FWHT64_BASIS or getattr(w_b, "is_hadamard", False)))
        or (ir_node.attrs.in_hadamard_basis if ir_node.attrs.in_hadamard_basis is not None else False) or _weight_codec_is_hadamard(eff_wc)
        or (w_cd is not None and w_cd.basis == BasisKind.FWHT64)
        or any(getattr(s, "basis", "id") == "fwht64" for d in (raw_b_dom, ec.b_domain if ec is not None else None) if d is not None for s in d.strata)
    )
    if w_had and not _weight_codec_is_hadamard(eff_wc):
        eff_wc = OrthoWrap(RAD_FWHT64_BASIS, eff_wc)
    eff_core = eff_wc.unwrap_transforms().core
    w_f32 = isinstance(eff_core, CodecAtom) and eff_core.kind is AtomKind.FP32
    return w_had, w_f32, False, wc, eff_wc, raw_b_dom


def _infer_scan_gain_mode(ir_node: IRNode, op: TileOp) -> ScanGainMode:
    if isinstance(af := ir_node.attrs.affine_scan, Mapping):
        if "is_block_scalar_gain" in af: return ScanGainMode.SCALAR if bool(af["is_block_scalar_gain"]) else ScanGainMode.DIAG
        if af.get("gain_mode") is not None: return parse_scan_gain_mode(af["gain_mode"])
    if (raw := (ir_node.attrs.scan_gain_mode if ir_node.attrs.scan_gain_mode is not None else ir_node.attrs.gain_mode)) is not None: return parse_scan_gain_mode(raw)
    if ir_node.attrs.is_block_scalar_gain is not None: return ScanGainMode.SCALAR if bool(ir_node.attrs.is_block_scalar_gain) else ScanGainMode.DIAG
    if isinstance(op, ScanOp):
        return ScanGainMode.MATRIX_WY if op.is_matrix_scan else (ScanGainMode.SCALAR if op.gain_rank == 0 else ScanGainMode.DIAG)
    return ScanGainMode.DIAG


def _c2_data_input(ir_node: IRNode, values: Mapping[str, IRValue]) -> IRValue | None:
    v0 = values.get(ir_node.inputs[0]) if (ir_node.inputs and ir_node.inputs[0] is not None) else None
    v1 = values.get(ir_node.inputs[1]) if (len(ir_node.inputs) > 1 and ir_node.inputs[1] is not None) else None
    if v1 is not None and not _is_weight_value(v1) and (v0 is None or (v0.shape and v1.shape and int(v1.shape[-1]) >= int(v0.shape[-1])) or (int(v0.mg_dtype) == 2 and int(v1.mg_dtype) != 2)):
        return v1
    return v0 if v0 is not None else v1


def _index_map_preserves_last_axis(op: TileOp, ir_node: IRNode, fin: IRValue | None, fout: IRValue | None) -> bool:
    """Return True iff ``IndexMapOp`` acts orthogonally to (or block-64-aligned on) the last axis."""
    if not isinstance(op, IndexMapOp):
        return False
    kind = op.kind
    ad = ir_node.attrs
    in_sh = tuple(int(d) for d in fin.shape) if (fin is not None and fin.shape) else ()
    out_sh = tuple(int(d) for d in fout.shape) if (fout is not None and fout.shape) else ()
    if kind == IndexMapKind.TRANSPOSE:
        raw_p = op.perm or ad.perm or ad.permute
        if not isinstance(raw_p, (tuple, list)) or not raw_p:
            return False
        r = len(raw_p)
        norm_p = tuple(int(a) % r for a in raw_p)
        return norm_p[-1] == r - 1
    if kind in (IndexMapKind.RESHAPE, IndexMapKind.VIEW, IndexMapKind.BROADCAST, IndexMapKind.SHIFT_PREV, IndexMapKind.SHIFT_NEXT):
        return bool(in_sh and out_sh and in_sh[-1] == out_sh[-1]) if kind not in (IndexMapKind.SHIFT_PREV, IndexMapKind.SHIFT_NEXT) else True
    if kind == IndexMapKind.SLICE:
        if not in_sh:
            return False
        r = len(in_sh)
        raw_d = (ad.slice_dim if ad.slice_dim is not None else ad.dim if ad.dim is not None else op.concat_dim)
        dim = int(raw_d) % r if raw_d is not None else 0
        if dim != r - 1:
            return True
        raw_st = next((v for v in (ad.slice_start, ad.slice_offset, ad.start) if v is not None), None)
        if raw_st is None:
            return False
        st_i = int(raw_st)
        step_i = int((ad.slice_step if ad.slice_step is not None else ad.step if ad.step is not None else 1) or 1)
        out_k = out_sh[-1] if out_sh else 0
        return st_i >= 0 and step_i == 1 and (st_i % 64) == 0 and out_k > 0 and (out_k % 64) == 0
    if kind == IndexMapKind.GATHER_ROWS:
        return True
    if kind == IndexMapKind.CONCAT:
        if not in_sh:
            return False
        r = len(in_sh)
        raw_d = (ad.dim if ad.dim is not None else op.concat_dim)
        dim = int(raw_d) % r if raw_d is not None else 0
        return dim != r - 1
    return False


def _build_index_map_pullback_layout(
    op: SolvedTileOp | IRNode,
    src_shape: tuple[int, ...],
    dst_shape: tuple[int, ...],
    elem_bytes: int,
) -> LayoutMorphism | None:
    """Build exact zero-copy ``LayoutMorphism`` pullback for ``transpose``/``slice``/``broadcast``/``reshape``."""
    top = op.op if isinstance(op, IRNode) else _solved_op_tile_op(op)
    if not isinstance(top, IndexMapOp) or not src_shape or not dst_shape:
        return None
    kind = top.kind
    ad = op.attrs
    eb = max(1, int(elem_bytes))
    base = LayoutMorphism(src_shape, row_major_strides(src_shape), eb)
    if kind in (IndexMapKind.RESHAPE, IndexMapKind.VIEW):
        if int(math.prod(src_shape)) != int(math.prod(dst_shape)):
            return None
        return LayoutMorphism(dst_shape, row_major_strides(dst_shape), eb)
    if kind == IndexMapKind.TRANSPOSE:
        r = len(src_shape)
        raw_p = top.perm or ad.perm or ad.permute
        if isinstance(raw_p, (tuple, list)) and len(raw_p) == r:
            perm = tuple(int(a) % r for a in raw_p)
        elif r == 2:
            perm = (1, 0)
        else:
            return None
        if sorted(perm) != list(range(r)) or tuple(src_shape[i] for i in perm) != dst_shape:
            return None
        return base.transpose(perm)
    if kind == IndexMapKind.SLICE:
        if len(src_shape) != len(dst_shape):
            return None
        r = len(src_shape)
        raw_d = (ad.slice_dim if ad.slice_dim is not None else ad.dim if ad.dim is not None else top.concat_dim)
        dim = int(raw_d) % r if raw_d is not None else 0
        raw_st = next((v for v in (ad.slice_start, ad.slice_offset, ad.start) if v is not None), None)
        if raw_st is None:
            if src_shape[dim] != dst_shape[dim]:
                return None
            st_i = 0
        else:
            st_i = int(raw_st)
        step_i = int((ad.slice_step if ad.slice_step is not None else ad.step if ad.step is not None else 1) or 1)
        if step_i <= 0 or st_i < 0:
            return None
        if any(i != dim and src_shape[i] != dst_shape[i] for i in range(r)):
            return None
        max_idx = st_i + max(0, dst_shape[dim] - 1) * step_i
        if dst_shape[dim] > 0 and max_idx >= src_shape[dim]:
            return None
        if step_i == 1:
            starts = tuple(st_i if i == dim else 0 for i in range(r))
            return base.subtile(starts, dst_shape)
        nst = list(base.strides)
        off_b = st_i * nst[dim] * eb
        nst[dim] *= step_i
        return LayoutMorphism(dst_shape, tuple(nst), eb, 0, 4, 7, off_b)
    if kind == IndexMapKind.BROADCAST:
        r_src, r_dst = len(src_shape), len(dst_shape)
        if r_dst < r_src:
            return None
        pad = r_dst - r_src
        sh_p = (1,) * pad + src_shape
        st_p = (0,) * pad + base.strides
        nst_b: list[int] = []
        for ds, ss, st in zip(dst_shape, sh_p, st_p):
            if ds == ss:
                nst_b.append(int(st))
            elif ss == 1 and ds >= 1:
                nst_b.append(0)
            else:
                return None
        return LayoutMorphism(dst_shape, tuple(nst_b), eb)
    return None


def _flatten_layout_to_2d(lm: LayoutMorphism, rows: int, cols: int) -> LayoutMorphism | None:
    """Flatten an N-D affine ``LayoutMorphism`` into an exact 2D ``(rows, cols)`` affine layout iff lossless."""
    if lm.composed_pair is not None or lm.effective_swizzle_stages or not lm.shape or int(lm.shape[-1]) != int(cols):
        return None
    if len(lm.shape) == 2:
        return lm if int(lm.shape[0]) == int(rows) else None
    if len(lm.shape) < 2 or int(math.prod(lm.shape[:-1])) != int(rows):
        return None
    lead_sh = lm.shape[:-1]
    lead_st = lm.strides[:-1]
    # All non-trivial leading axes must form a single constant affine progression.
    nz_axes = [(int(d), int(s)) for d, s in zip(lead_sh, lead_st) if int(d) > 1]
    if not nz_axes:
        sr_2d = 0
    else:
        sr_2d = nz_axes[-1][1]
        exp_st = sr_2d * nz_axes[-1][0]
        for d_i, s_i in reversed(nz_axes[:-1]):
            if s_i != exp_st:
                return None
            exp_st *= d_i
    return LayoutMorphism((int(rows), int(cols)), (sr_2d, int(lm.strides[-1])), lm.elem_bytes, 0, 4, 7, lm.offset_bytes)


def _infer_node_spec(idx: int, ir_node: IRNode, values: Mapping[str, IRValue], *, default_layer_idx: int = 0) -> _NodeSpec:
    op, ad = _infer_node_op(ir_node), ir_node.attrs
    op_kind = tile_op_label(op)
    nid = str((ad.node_id if ad.node_id is not None else ad.name) or f"n{idx}_{op_kind}")
    tp = ad.tile_program if isinstance(ad.tile_program, TileMonoidProgram) else None
    ec = ad.contract if isinstance(ad.contract, TensorContract) else None
    sc = ad.streaming_softmax if isinstance(ad.streaming_softmax, StreamingSoftmaxContract) else None
    is_rec_carry = isinstance(op, ScanOp) and op.is_single_step
    is_aff_scan = isinstance(op, ScanOp) and not op.is_matrix_scan and not is_rec_carry
    is_contraction = isinstance(op, ContractOp)
    is_stream2c = isinstance(op, Stream2COp)
    fin = _c2_data_input(ir_node, values) if is_aff_scan else next((values[nm] for nm in ir_node.inputs if nm is not None and nm in values), None)
    fout = next((values[nm] for nm in ir_node.outputs if nm is not None and nm in values), None)
    batch, m_dim, n_dim, k_dim = int((ad.B if ad.B is not None else ad.batch if ad.batch is not None else 1)), int((ad.M if ad.M is not None else ad.seq_len if ad.seq_len is not None else 0)), int((ad.N if ad.N is not None else ad.d_state if ad.d_state is not None else 0)), int((ad.K if ad.K is not None else 0))
    d_k, kv_len, causal = int((ad.D_k if ad.D_k is not None else ad.head_dim if ad.head_dim is not None else 128)), int((ad.KV_len if ad.KV_len is not None else ad.kv_len if ad.kv_len is not None else 0)), bool((ad.causal if ad.causal is not None else True))
    d_v = int((ad.D_v if ad.D_v is not None else d_k))

    pullback = (_build_index_map_pullback_layout(ir_node, tuple(fin.shape), tuple(fout.shape), 1)
                if isinstance(op, IndexMapOp) and fin is not None and fout is not None else None)
    if pullback is not None:
        batch = math.prod(pullback.shape[:-2])
        m_dim, n_dim = (1, pullback.shape[0]) if len(pullback.shape) == 1 else pullback.shape[-2:]
        k_dim = fin.shape[-1]
    elif ec is not None: batch, m_dim, n_dim, k_dim = max(1, int(ec.total_batch)), max(1, int(ec.M)), max(1, int(ec.N)), max(1, int(ec.K))
    elif sc is not None: batch, m_dim, kv_len, d_k, d_v, n_dim, k_dim, causal = max(1, int(sc.total_batch)), max(1, int(sc.Q_len)), max(1, int(sc.KV_len)), max(1, int(sc.D_k)), max(1, int(sc.D_v)), max(1, int(sc.D_v)), max(1, int(sc.KV_len)), bool(sc.causal)
    elif tp is not None:
        batch, m_dim, n_dim, k_dim, tm = max(1, int(tp.batch)), max(1, int(tp.m)), max(1, int(tp.n)), max(1, int(tp.k)), dict(tp.metadata)
        d_k, d_v = max(1, int(tm.get("D_k", d_k))), max(1, int(tm.get("D_v", d_v)))
        if tp.is_two_contract_stream: kv_len = max(1, int(tp.k))
    else:
        ish, osh = (fin.shape if fin is not None else ()), (fout.shape if fout is not None else ())
        if is_aff_scan or is_rec_carry:
            if is_rec_carry and len(ir_node.u) >= 2: m_dim, n_dim = m_dim or int(ir_node.u[0]), n_dim or int(ir_node.u[1])
            if len(ish) >= 3: batch, m_dim, n_dim = max(1, int(math.prod(ish[:-2]))), m_dim or int(ish[-2]), n_dim or int(ish[-1])
            elif len(ish) == 2: m_dim, n_dim = m_dim or int(ish[0]), n_dim or int(ish[1])
            k_dim = n_dim if is_rec_carry else m_dim
        elif is_stream2c:
            if len(osh) >= 3: batch, m_dim, d_k, d_v = max(1, int(math.prod(osh[:-2]))), m_dim or int(osh[-2]), int(osh[-1]), int(osh[-1])
            elif len(osh) == 2:
                m_dim, hid = m_dim or int(osh[0]), int(osh[1])
                if d_k > 0 and hid >= d_k and hid % d_k == 0: batch, d_v = max(batch, hid // d_k), d_k
                else: d_k = d_v = hid
            kv_len, n_dim, k_dim = kv_len or m_dim or 512, d_v, kv_len or m_dim or 512
        elif isinstance(op, ContractOp) and (op.trans_a or not op.trans_b):
            if len(ir_node.u) >= 3 and min(int(ir_node.u[0]), int(ir_node.u[1]), int(ir_node.u[2])) > 0: m_dim, n_dim, k_dim = int(ir_node.u[0]), int(ir_node.u[1]), int(ir_node.u[2])
            elif op.trans_a:
                if len(osh) >= 2: m_dim, n_dim = m_dim or int(osh[-2]), n_dim or int(osh[-1])
                if len(ish) >= 2: k_dim, m_dim = k_dim or int(math.prod(ish[:-1])), m_dim or int(ish[-1])
            else:
                if len(ish) >= 2: m_dim, k_dim = m_dim or int(math.prod(ish[:-1])), k_dim or int(ish[-1])
                if len(osh) >= 2: n_dim = n_dim or int(osh[-1])
        else:
            if len(ish) >= 2:
                w_val = next((values[nm] for nm in ir_node.inputs[1:] if nm is not None and nm in values), None) if is_contraction else None
                is_batched_c = (w_val is not None and len(w_val.shape) >= 3)
                if len(ish) >= 3 and (not is_contraction or is_batched_c): batch, m_dim = max(1, int(math.prod(ish[:-2]))), m_dim or int(ish[-2])
                else: m_dim = m_dim or int(math.prod(ish[:-1]))
                k_dim = k_dim or int(ish[-1])
            if len(osh) >= 2:
                w_rows_c = int(w_val.shape[-2]) if (is_contraction and w_val is not None and len(w_val.shape) >= 2) else 0
                out_cols = int(osh[-1])
                eff_n_o = w_rows_c if (w_rows_c > 0 and out_cols > w_rows_c and (out_cols % w_rows_c) == 0) else out_cols
                n_dim, m_dim = n_dim or eff_n_o, m_dim or int(math.prod(osh[:-1]))

    batch, m_dim, k_dim = max(1, batch), max(1, m_dim or 64), max(1, k_dim or n_dim or 256)
    n_dim, kv_len = max(1, n_dim or k_dim), (max(1, kv_len or m_dim) if is_stream2c else kv_len)
    out_elems = _value_elems(fout) or (batch * m_dim * n_dim)
    mk = op.reduction((ad.monoid_kind if ad.monoid_kind is not None else ad.monoid)) if isinstance(op, TransferOp) else None
    ep_flag = ad.producer_supports_fused_epilogue
    sup_ep = ep_flag if isinstance(ep_flag, bool) else _op_epilogue_fusible(op)
    w_had, w_f32, w_zero, wc, eff_wc, w_bdom = _resolve_weight_codec_and_domain(ir_node, values, ec, tp) if is_contraction else (False, False, False, None, None, None)
    if _is_had_act_act_ta(op, eff_wc):
        sup_ep = False
    if w_bdom is None and is_contraction and isinstance(eff_wc, CodecExpr) and not w_zero:
        w_bdom = MixedTensorDomain.from_codec_expr(eff_wc, k_dim)
    kvc = ad.kv_codec or (tp.kv_codec if tp is not None else None)
    if kvc is None and is_stream2c:
        kvc = next((ce_kv for inp in ir_node.inputs[1:] if inp is not None and (iv := values.get(inp)) is not None and (ce_kv := getattr(iv, "codec_expr", None)) is not None and (isinstance(ce_kv, KVCacheCodec) or (_is_non_trivial_codec_expr(ce_kv) and iv.domain in (DataDomain.KV_HOT, DataDomain.KV_COLD)))), None)
    in_f32 = bool((fin is not None and int(fin.mg_dtype) == 2) or (fin is None and int(ir_node.mg_dtype) == 2))
    out_f32 = bool((fout is not None and int(fout.mg_dtype) == 2) or (fout is None and int(ir_node.mg_dtype) == 2))
    wire_had = bool(ad.egraph_wire_hadamard_legal) if ad.egraph_wire_hadamard_legal is not None else not (mk in (MonoidKind.C0_MAX, MonoidKind.C0_MIN))
    raw_lidx = (ad.layer_idx if ad.layer_idx is not None else ad.antithetic_depth_idx)
    lidx = int(raw_lidx) if raw_lidx is not None else int(default_layer_idx)
    tspec_w: CodecTransducerSpec | None = lower_codec_to_transducer(eff_wc, k_dim, skip_fwht=(w_had or _is_had_act_act_ta(op, eff_wc))) if (is_contraction and isinstance(eff_wc, CodecExpr) and not w_zero) else None
    w_osplit = max(0, int((ad.outlier_split_k if ad.outlier_split_k is not None else 0) or 0))
    if w_osplit == 0 and tspec_w is not None and ExecCodomain.I8 in tspec_w.legal_codomains and tspec_w.k_hi > 0:
        w_osplit = int(tspec_w.k_hi)
    raw_rp = ad.radix_pack
    mr_wc = _extract_mixed_radix_from_codec(eff_wc) if (is_contraction and not w_zero) else None
    if isinstance(raw_rp, (tuple, list)) and len(raw_rp) == 2:
        w_rp = (max(1, int(raw_rp[0])), max(1, int(raw_rp[1])))
    elif mr_wc is not None and int(mr_wc.row_pack) > 1:
        w_rp = (int(mr_wc.row_pack), max(2, int(mr_wc.base_a)))
    else:
        w_rp = (1, 1)
    w_qa = max(1, min(127, int(mr_wc.q_a_max))) if mr_wc is not None else 127
    raw_sg = ad.egraph_shared_gauge_group
    w_sg = tuple(str(x) for x in raw_sg if str(x)) if isinstance(raw_sg, (tuple, list)) else ()
    im_pres_last = _index_map_preserves_last_axis(op, ir_node, fin, fout)
    eff_scalar_norm = bool((ad.scalar_norm_weight if ad.scalar_norm_weight is not None else False) or ad.egraph_uniform_factor_commutable)
    return _NodeSpec(idx, nid, op_kind, op, batch, m_dim, n_dim, k_dim, out_elems, sup_ep, _infer_scan_gain_mode(ir_node, op), mk, eff_scalar_norm, causal, d_k, d_v, kv_len, tp, ec, sc, w_had, w_f32, w_zero, wc, eff_wc, w_bdom, kvc, in_f32, out_f32, wire_had, lidx, w_osplit, w_rp, w_qa, w_sg, im_pres_last, ir_node, pullback)


def _infer_specs_for_graph(ir_graph: MeshIRGraph) -> list[_NodeSpec]:
    prod_of: dict[str, int] = {}
    had_depth: list[int] = [0] * len(ir_graph.nodes)
    is_had_c: list[bool] = []
    for nd in ir_graph.nodes:
        op = _infer_node_op(nd)
        if isinstance(op, ContractOp):
            ad = nd.attrs
            tp = ad.tile_program if isinstance(ad.tile_program, TileMonoidProgram) else None
            ec = ad.contract if isinstance(ad.contract, TensorContract) else None
            w_had, *_ = _resolve_weight_codec_and_domain(nd, ir_graph.values, ec, tp)
            is_had_c.append(bool(w_had))
        else:
            is_had_c.append(False)
    for i, nd in enumerate(ir_graph.nodes):
        pred_d = -1
        for inp in nd.inputs:
            if inp is not None and inp in prod_of and not _is_weight_value(ir_graph.values.get(inp)):
                p = prod_of[inp]
                pd = had_depth[p] + (1 if is_had_c[p] else 0)
                if pd > pred_d:
                    pred_d = pd
        had_depth[i] = max(0, pred_d)
        for out in nd.outputs:
            if out is not None:
                prod_of[out] = i
    return [
        _infer_node_spec(i, nd, ir_graph.values, default_layer_idx=had_depth[i] if is_had_c[i] else 0)
        for i, nd in enumerate(ir_graph.nodes)
    ]


def _solve_program_and_plan(prog: TileMonoidProgram, node: NodeArch, *, engine_id: str | None = None, exec_codomain: ExecCodomain | None = None) -> tuple[TileMonoidProgram, ParetoTilePlan]:
    solved = pass_select_pareto_tile_plans(pass_elaborate_multi_stratum_domains(prog, node), node, engine_id=engine_id, exec_codomain=exec_codomain)
    if solved.selected_plan is None:
        raise RuntimeError(f"pass_select_pareto_tile_plans returned no plan for {prog.name!r} (engine={engine_id!r}, codomain={exec_codomain!r}) on {node.sku_id!r}")
    return solved, solved.selected_plan


def _build_vector_tile_program(spec: _NodeSpec, op: IndexMapOp, in_atom: TensorAtom, out_atom: TensorAtom,
                               extra_meta: tuple[tuple[str, Any], ...]) -> TileMonoidProgram:
    name, batch, m, n = spec.node_id, spec.batch, spec.m, spec.n
    shape = (batch, m, n)
    eb = 4 if in_atom is TensorAtom.FP32 else (2 if in_atom is TensorAtom.BF16 else 1)
    pullback = spec.index_pullback
    if pullback is not None:
        layout = dc_replace(pullback, elem_bytes=eb, offset_bytes=pullback.offset_bytes * eb)
        extent, monoid = 1, _overwrite_monoid(m, n)
    else:
        layout = LayoutMorphism(shape, row_major_strides(shape), eb)
        extent, monoid = n, sum_monoid(m, n)
    t_in = TensorType("X", layout.shape, MixedTensorDomain.uniform(n, in_atom), layout)
    t_out = TensorType("Y", shape, MixedTensorDomain.uniform(n, out_atom), LayoutMorphism(shape, row_major_strides(shape), elem_bytes=4 if out_atom is TensorAtom.FP32 else (2 if out_atom is TensorAtom.BF16 else 1)))
    fold = MonoidFoldNode(f"{name}_fold", "col_blk", extent, min(64, extent), monoid, (MapCoordNode(f"{name}_map", "X", ("row_idx", "col_idx"), op.kind, guard=AffineGuard.bounds(n)),))
    return TileMonoidProgram(name, "vector", batch, m, n, n, (t_in,), fold, EpilogueNode(f"{name}_ep", ("acc",), "linear_epilogue", out_type=t_out), op, metadata=extra_meta)


def _rms_epilogue_and_atom(out_state: PhysicalEdgeRepr, epilogue_ops: tuple[PointwiseKind, ...]) -> tuple[tuple[str, ...], TensorAtom]:
    ep_k = tuple(str(e).strip().lower() for e in epilogue_ops if str(e).strip())
    for tag, cond, atom in (("quant_i8", out_state.has_row_scale and out_state.is_i8, TensorAtom.INT8_SYM), ("quant_fp8", out_state.is_fp8, TensorAtom.FP8_E4M3), ("quant_fp4", out_state.exec_codomain == ExecCodomain.FP4, TensorAtom.NVFP4_E2M1), ("quant_i4", out_state.exec_codomain == ExecCodomain.I4, TensorAtom.INT4_SYM)):
        if tag in ep_k or cond: return (ep_k if tag in ep_k else (*ep_k, tag), atom)
    return ep_k, out_state.tensor_atom

_INTERNAL_PRESERVE_SKIP_KEYS: frozenset[str] = frozenset({
    "contract", "tile_program", "streaming_softmax", "streaming_softmax_splitkv", "weight_codec", "kv_codec", "codec_expr",
    "indirect_domain", "dual_view_kv", "dual_view_morphism", "collective_spec", "selected_plan", "solver_plan",
    "pareto_frontier", "b_domain", "a_domain", "ops", "epilogue_ops", "epilogue_op_kinds",
})
_STALE_TP_META_SKIP_KEYS: frozenset[str] = frozenset({
    "k_raw", "has_perm", "trans_a", "trans_b", "split_stage", "split_factor", "split_axis", "split_chunk",
    "split_domain_extent", "split_partition_ranges", "deferred_epilogue", "src_basis", "dst_basis", "src_codomain",
    "dst_codomain", "src_gauge", "dst_gauge", "needs_fwht", "needs_gauge", "needs_quant", "antithetic_basis", "ortho_wrap", "walsh_row",
})
_TP_NONE_FIELDS = ("weight_codec", "kv_codec", "indirect_domain", "dual_view_kv", "collective_spec", "fabric_schedule")

def _resolve_preserved_attrs(spec: _NodeSpec, in_state: PhysicalEdgeRepr) -> tuple[dict[str, Any], dict[str, Any]]:
    ad, tp = (spec.ir_node.attrs if spec.ir_node is not None else NodeAnnotations()), spec.attached_program
    raw_dv = (ad.dual_view_kv if ad.dual_view_kv is not None else ad.dual_view_morphism)
    fields: dict[str, Any] = {k: v for k, v in (
        ("weight_codec", spec.weight_codec if spec.weight_codec is not None else (tp.weight_codec if tp is not None else None)),
        ("kv_codec", spec.kv_codec if spec.kv_codec is not None else (ad.kv_codec or (tp.kv_codec if tp is not None else None))),
        ("indirect_domain", ad.indirect_domain if isinstance(ad.indirect_domain, IndirectTileDomain) else (tp.indirect_domain if tp is not None else None)),
        ("dual_view_kv", raw_dv if isinstance(raw_dv, DualViewPayloadMorphism) else (tp.dual_view_kv if tp is not None else None)),
        ("collective_spec", ad.collective_spec if isinstance(ad.collective_spec, ClusterCollectiveSpec) else (tp.collective_spec if tp is not None else None)),
    ) if v is not None}
    if tp is not None:
        if tp.collective_schedule: fields["collective_schedule"] = tp.collective_schedule
        if tp.fabric_schedule is not None: fields["fabric_schedule"] = tp.fabric_schedule
        if float(tp.est_exposed_comm_us) != 0.0: fields["est_exposed_comm_us"] = float(tp.est_exposed_comm_us)
        if tp.arch_name: fields["arch_name"] = tp.arch_name
    meta_out: dict[str, Any] = {}
    for src, skip in ((tp.metadata if tp is not None else (), _INTERNAL_PRESERVE_SKIP_KEYS | _STALE_TP_META_SKIP_KEYS), (ad.present_fields(), _INTERNAL_PRESERVE_SKIP_KEYS)):
        for mk, mv in src:
            ks = str(mk)
            if not ks.startswith("_") and ks not in skip and mv is not None and (not isinstance(mv, str) or mv.strip()): meta_out[ks] = mv
    if "direct_ring_publish" not in meta_out and (str(meta_out.get("publish_mode", "")).strip().upper() == "DIRECT_RING" or (isinstance(spec.op, ContractOp) and spec.op.is_publish)):
        meta_out["direct_ring_publish"] = True
    if in_state.is_fwht64: meta_out["skip_fwht"] = True
    return fields, meta_out

def _apply_preserved_program_fields(prog: TileMonoidProgram, spec: _NodeSpec, in_state: PhysicalEdgeRepr, *, extra_meta: Mapping[str, Any] | None = None) -> TileMonoidProgram:
    fields, pmeta = _resolve_preserved_attrs(spec, in_state)
    upd: dict[str, Any] = {f: fields[f] for f in _TP_NONE_FIELDS if getattr(prog, f) is None and f in fields}
    if not prog.collective_schedule and "collective_schedule" in fields: upd["collective_schedule"] = fields["collective_schedule"]
    if float(prog.est_exposed_comm_us) == 0.0 and "est_exposed_comm_us" in fields: upd["est_exposed_comm_us"] = fields["est_exposed_comm_us"]
    if not prog.arch_name and "arch_name" in fields: upd["arch_name"] = fields["arch_name"]
    if spec.ir_node is not None:
        annotations = spec.ir_node.attrs
        if annotations.ad_phase is not None: upd["ad_phase"] = annotations.ad_phase
        if annotations.cta_traversal is not None: upd["cta_traversal"] = annotations.cta_traversal
    cur_meta = dict(prog.metadata); merged = dict(cur_meta)
    for k, v in pmeta.items():
        if k == "skip_fwht":
            if bool(v) or k not in merged: merged[k] = bool(v)
        elif k not in merged: merged[k] = v
    if extra_meta: merged.update(extra_meta)
    if merged != cur_meta:
        upd["metadata"] = tuple(merged.items())
        if prog.selected_plan is not None and merged.get("skip_fwht") != cur_meta.get("skip_fwht"): upd["selected_plan"] = None
    return dc_replace(prog, **upd) if upd else prog


def _can_reuse_attached_program(spec: _NodeSpec, in_state: PhysicalEdgeRepr, out_state: PhysicalEdgeRepr, epilogue_ops: tuple[PointwiseKind, ...] = ()) -> bool:
    tp = spec.attached_program
    if tp is None or tp.weight_codec != spec.weight_codec or (spec.kv_codec is not None and tp.kv_codec != spec.kv_codec): return False
    op, tp_op = spec.op, tp.op
    tm, ad = dict(tp.metadata), (spec.ir_node.attrs if spec.ir_node is not None else NodeAnnotations())
    if (ad.direct_ring_publish is not None and bool(tm.get("direct_ring_publish", False)) != bool(ad.direct_ring_publish)) or (ad.act_codomain is not None and ad.act_codomain != tm.get("act_codomain")):
        return False
    if type(tp_op) is not type(op): return False
    if isinstance(op, ContractOp) and isinstance(tp_op, ContractOp):
        if not op.trans_b and (tp_op.trans_a != op.trans_a or tp_op.trans_b): return False
        exp_wr = (int(in_state.basis.walsh_row) & 63) if isinstance(in_state.basis, Fwht64Basis) else (int(spec.layer_idx) & 63)
        expected_act = ad.resolve_activation()
        if expected_act != ActivationKind(dict(tp.epilogue.params).get("act") or ActivationKind.NONE) or exp_wr != int(tm.get("walsh_row", 0)): return False
        if spec.weight_b_domain is not None and len(tp.inputs) >= 2 and tp.inputs[1].domain != spec.weight_b_domain: return False
        if int(tm.get("skip_mask_block", 0) or 0) != in_state.skip_mask_block: return False
    elif isinstance(op, ScanOp) and isinstance(tp_op, ScanOp):
        if tp_op.is_matrix_scan != op.is_matrix_scan or tp_op.is_single_step != op.is_single_step: return False
        if not op.is_matrix_scan and not op.is_single_step and (tp_op.gain_rank == 0) != (spec.gain_mode is ScanGainMode.SCALAR): return False
    elif isinstance(op, RowFoldOp) and isinstance(tp_op, RowFoldOp):
        if op.is_norm and not tp_op.is_norm: return False
        if op.is_euclidean_norm and not tp_op.is_euclidean_norm: return False
    elif isinstance(op, FrameCastOp) and isinstance(tp_op, FrameCastOp):
        if tp_op.is_rope != op.is_rope: return False
    is_rms = isinstance(op, RowFoldOp) and op.is_euclidean_norm and not op.is_bwd
    want_ep, want_oa = _rms_epilogue_and_atom(out_state, epilogue_ops) if is_rms else (tuple(str(e).strip().lower() for e in epilogue_ops if str(e).strip()), out_state.tensor_atom)
    if (is_rms or want_ep) and tuple(str(e).strip().lower() for e in tp.epilogue_op_kinds if str(e).strip()) != want_ep: return False
    if _supports_stream_ext(op):
        raw_tm_rp = tm.get("radix_pack", (1, 1))
        tm_rp = (int(raw_tm_rp[0]), int(raw_tm_rp[1])) if isinstance(raw_tm_rp, (tuple, list)) and len(raw_tm_rp) == 2 else (1, 1)
        if tm_rp != out_state.radix_pack or int(tm.get("outlier_split_k", 0) or 0) != out_state.outlier_split_k or int(tm.get("q_a_max", 127) or 127) != out_state.q_max or int(tm.get("skip_mask_block", 0) or 0) != out_state.skip_mask_block: return False
    chk_b, wib, wob = isinstance(op, (ContractOp, Stream2COp)), ("fwht64" if in_state.is_fwht64 else "id"), ("fwht64" if out_state.is_fwht64 else "id")
    is_aff_tp = isinstance(tp_op, ScanOp) and not tp_op.is_matrix_scan and not tp_op.is_single_step
    if tp.inputs:
        idom = tp.inputs[1 if (is_aff_tp and len(tp.inputs) >= 2) else 0].domain
        if idom.primary_atom != in_state.tensor_atom or (chk_b and not all(getattr(s, "basis", "id") == wib for s in idom.strata)): return False
    if tp.epilogue.out_type is not None:
        odom = tp.epilogue.out_type.domain
        if odom.primary_atom != want_oa or (chk_b and not all(getattr(s, "basis", "id") == wob for s in odom.strata)): return False
    return True


def _resolve_b_domain_for_linear(spec: _NodeSpec, a_dom: MixedTensorDomain, eff_wc: Any) -> MixedTensorDomain:
    if spec.weight_b_domain is not None and int(spec.weight_b_domain.effective_k_raw) == int(spec.k): return spec.weight_b_domain
    if isinstance(spec.op, ContractOp) and spec.op.trans_a and not spec.op.trans_b: return a_dom
    use_wc = eff_wc if isinstance(eff_wc, CodecExpr) else spec.eff_weight_codec
    if isinstance(use_wc, CodecExpr) and not spec.w_is_zero: return MixedTensorDomain.from_codec_expr(use_wc, spec.k)
    return MixedTensorDomain.uniform(spec.k, TensorAtom.BF16, basis="fwht64" if spec.w_is_had else "id")


def _infer_collective_kind(op: TileOp) -> tuple[CollectiveAlgebra, CollectiveAlgebra]:
    raw = op.collective_kind if isinstance(op, (TransferOp, ContractOp)) else ""
    ck = raw or CollectiveAlgebra.P2P
    return _COLL_KIND_MAP.get(ck, (ck, ck))


def _stream_ext_meta(out_state: PhysicalEdgeRepr) -> dict[str, Any]:
    m: dict[str, Any] = {}
    if out_state.has_row_scale: m["scale_mode"] = ScaleGranularity.PER_ROW
    if out_state.is_radix_packed: m["radix_pack"] = out_state.radix_pack
    if out_state.q_max < 127: m["q_a_max"] = out_state.q_max
    if out_state.has_outlier_split: m["outlier_split_k"] = out_state.outlier_split_k
    if out_state.has_skip_mask:
        m["skip_mask_block"] = out_state.skip_mask_block
        m["active_block_frac"] = out_state.active_block_frac
    return m


def _build_transfer_tile_program(spec: _NodeSpec, in_state: PhysicalEdgeRepr, out_state: PhysicalEdgeRepr) -> TileMonoidProgram:
    ad = spec.ir_node.attrs if spec.ir_node is not None else NodeAnnotations()
    ck = _infer_collective_kind(spec.op)[0]
    is_red = ck in (CollectiveAlgebra.ALL_REDUCE, CollectiveAlgebra.REDUCE_SCATTER)
    ws = max(1, int((ad.world_size if ad.world_size is not None else ad.tp_size if ad.tp_size is not None else 2 if ck in (CollectiveAlgebra.ALL_REDUCE, CollectiveAlgebra.ALL_TO_ALL, CollectiveAlgebra.REDUCE_SCATTER) else 1) or 1))
    r_dim, c_dim = max(1, spec.batch * spec.m), max(1, spec.n)
    wce = _resolve_explicit_codec_pin(ad.wire_codec, ad.wire_codec_expr) or in_state.codec
    from .algebra import MonoidCombineIR as _MCIR
    op_cir = (spec.op.combine if isinstance(spec.op, TransferOp) else None) or (ad.combine_ir if ad.combine_ir is not None else ad.monoid_combine_ir)
    op_mk = spec.monoid_kind
    raw_cs = ad.carrier_shapes
    eff_cs = tuple(tuple(int(d) for d in sh) for sh in raw_cs) if isinstance(raw_cs, (tuple, list)) and raw_cs else None
    prog = lift_transfer_to_tile_ir(
        ck, r_dim, c_dim, ws,
        in_atom=in_state.tensor_atom, out_atom=out_state.tensor_atom,
        in_basis="fwht64" if in_state.is_fwht64 else "id",
        out_basis="fwht64" if out_state.is_fwht64 else "id",
        wire_codec=wce, wire_codec_expr=wce,
        is_linear_homomorphic=spec.wire_hadamard_legal if is_red else True,
        monoid_kind=op_mk,
        combine_ir=(op_cir if isinstance(op_cir, _MCIR) else None),
        is_block_scalar_gain=bool((ad.is_block_scalar_gain if ad.is_block_scalar_gain is not None else True)),
        wy_rank=(int(ad.wy_rank) if ad.wy_rank is not None else None),
        carrier_shapes=eff_cs,
        name=spec.node_id,
    )
    return _apply_preserved_program_fields(prog, spec, in_state)


def _is_custom_monoid_fold(op: TileOp) -> bool:
    return (isinstance(op, Stream2COp) and not op.is_standard_softmax) or (isinstance(op, RowFoldOp) and op.is_custom_fold)


def _build_tile_program_for_node(spec: _NodeSpec, in_state: PhysicalEdgeRepr, out_state: PhysicalEdgeRepr, epilogue_ops: tuple[PointwiseKind, ...] = ()) -> TileMonoidProgram:
    if spec.index_pullback is None and spec.attached_program is not None and (_is_custom_monoid_fold(spec.op) or _can_reuse_attached_program(spec, in_state, out_state, epilogue_ops=epilogue_ops)):
        return _apply_preserved_program_fields(spec.attached_program, spec, in_state)
    ia, oa, op, kind = in_state.tensor_atom, out_state.tensor_atom, spec.op, spec.op_kind
    ad = spec.ir_node.attrs if spec.ir_node is not None else NodeAnnotations()
    if isinstance(op, ContractOp):
        a_dom, o_dom = MixedTensorDomain.uniform(spec.k, ia, basis="fwht64" if in_state.is_fwht64 else "id"), MixedTensorDomain.uniform(spec.n, oa, basis="fwht64" if out_state.is_fwht64 else "id")
        ta, tb = (op.trans_a, op.trans_b) if spec.attached_contract is None or not op.trans_b else (bool(spec.attached_contract.trans_a), bool(spec.attached_contract.trans_b))
        a_sh = ((spec.batch, spec.k, spec.m) if ta else (spec.batch, spec.m, spec.k)) if spec.batch > 1 else ((spec.k, spec.m) if ta else (spec.m, spec.k))
        b_sh = ((spec.batch, spec.n, spec.k) if tb else (spec.batch, spec.k, spec.n)) if spec.batch > 1 else ((spec.n, spec.k) if tb else (spec.k, spec.n))
        w_row = (int(in_state.basis.walsh_row) & 63) if isinstance(in_state.basis, Fwht64Basis) else (int(spec.layer_idx) & 63)
        ant_basis = in_state.basis.to_ortho_basis()[0] if (isinstance(in_state.basis, Fwht64Basis) and in_state.basis.rad_sign_mask is not None) else antithetic_fwht64_basis(w_row)
        eff_wc = _propagate_antithetic_walsh_row(spec.weight_codec, w_row) if isinstance(spec.weight_codec, CodecExpr) else spec.weight_codec
        b_dom = _resolve_b_domain_for_linear(spec, a_dom, eff_wc)
        ec_ep = spec.attached_contract.epilogue if spec.attached_contract is not None else EpilogueSpec()
        merged_ep = dc_replace(ec_ep, act=ad.resolve_activation(ec_ep.act), softcap=float((ad.softcap if ad.softcap is not None else ec_ep.softcap)), scale=float((ad.scale if ad.scale is not None else ad.alpha if ad.alpha is not None else ec_ep.scale)))
        ec_built = dc_replace(spec.attached_contract, a_domain=a_dom, b_domain=b_dom, trans_a=ta, trans_b=tb, epilogue=merged_ep) if spec.attached_contract is not None else dc_replace(TensorContract.from_matmul(a_sh, b_sh, trans_a=ta, trans_b=tb, a_domain=a_dom, b_domain=b_dom), trans_a=ta, trans_b=tb, epilogue=merged_ep)
        c_attrs = ad.updated(
            walsh_row=w_row, weight_codec=eff_wc if eff_wc is not None else ad.weight_codec,
            skip_fwht=True if in_state.is_fwht64 or _is_had_act_act_ta(op, spec.eff_weight_codec) else ad.skip_fwht,
            skip_mask_block=in_state.skip_mask_block if in_state.has_skip_mask else ad.skip_mask_block,
            active_block_frac=in_state.active_block_frac if in_state.has_skip_mask else ad.active_block_frac,
        )
        prog = lift_contract_to_tile_ir(ec_built, out_domain=o_dom, epilogue_ops=epilogue_ops, attrs=c_attrs)
        extra_meta: dict[str, Any] = {"antithetic_basis": ant_basis}
        if in_state.is_fwht64 or out_state.is_fwht64 or spec.w_is_had: extra_meta["ortho_wrap"] = OrthoWrap(ant_basis, _codec_leaf(out_state.codec))
        if out_state.is_radix_packed:
            extra_meta["out_radix_pack"] = out_state.radix_pack
            extra_meta["out_q_a_max"] = int(out_state.q_max)
            extra_meta["scale_mode"] = ScaleGranularity.PER_ROW
        return _apply_preserved_program_fields(dc_replace(prog, weight_codec=eff_wc if eff_wc is not None else prog.weight_codec), spec, in_state, extra_meta=extra_meta)
    if isinstance(op, TransferOp):
        return _build_transfer_tile_program(spec, in_state, out_state)
    if isinstance(op, Stream2COp):
        ib = "fwht64" if in_state.is_fwht64 else "id"
        qd, vd = MixedTensorDomain.uniform(spec.d_k, ia, basis=ib), MixedTensorDomain.uniform(spec.d_v, ia, basis=ib)
        if spec.attached_softmax is not None:
            sc_eff = dc_replace(spec.attached_softmax, q_domain=qd, k_domain=spec.attached_softmax.k_domain or qd, v_domain=spec.attached_softmax.v_domain or vd)
        else:
            sc_eff = StreamingSoftmaxContract(
                (spec.batch,), (spec.m * spec.d_k,), (spec.kv_len * spec.d_k,), (spec.kv_len * spec.d_v,), (spec.m * spec.d_v,),
                spec.m, spec.kv_len, spec.d_k, spec.d_v, spec.d_k, 1, spec.d_k, 1, spec.d_v, 1, spec.d_v, 1,
                scale=float((ad.scale if ad.scale is not None else 1.0 / math.sqrt(float(max(1, spec.d_k))))), softcap=float((ad.softcap if ad.softcap is not None else 0.0)), causal=spec.causal,
                causal_diag=int((ad.causal_diag if ad.causal_diag is not None else 1)), window_size=int((ad.window_size if ad.window_size is not None else 0)), save_lse=bool((ad.save_lse if ad.save_lse is not None else False)),
                q_domain=qd, k_domain=qd, v_domain=vd, index_gather=ad.index_gather, adjoint_scatter=bool((ad.adjoint_scatter if ad.adjoint_scatter is not None else False)),
            )
        return _apply_preserved_program_fields(lift_streaming_softmax_to_tile_ir(sc_eff), spec, in_state)
    if isinstance(op, ScanOp):
        if op.is_single_step:
            dec_aware = bool((ad.decay_aware if ad.decay_aware is not None else len(spec.ir_node.inputs) >= 5 and spec.ir_node.inputs[4] is not None if spec.ir_node is not None else True))
            omd = bool((ad.one_minus_decay if ad.one_minus_decay is not None else bool(spec.ir_node.u[2] & 4) if spec.ir_node is not None and len(spec.ir_node.u) > 2 else False))
            return _apply_preserved_program_fields(lift_recurrent_carry_to_tile_ir(spec.batch, spec.m, spec.n, decay_aware=dec_aware, one_minus_decay=omd, atom=ia, block_size=max(1, int((ad.block_size if ad.block_size is not None else 64))), name=spec.node_id), spec, in_state)
        if op.is_matrix_scan:
            raw_wy = ad.wy_rank if ad.wy_rank is not None else (spec.attached_program.wy_rank if spec.attached_program else None)
            wy_rk = int(raw_wy) if (raw_wy is not None and int(raw_wy) > 0) else None
            return _apply_preserved_program_fields(lift_matrix_scan_to_tile_ir(spec.batch, spec.m, spec.d_k, spec.d_v, wy_rank=wy_rk, direction=op.direction, atom=ia, name=spec.node_id), spec, in_state)
        return _apply_preserved_program_fields(lift_affine_scan_to_tile_ir(spec.batch, spec.m, spec.n, is_block_scalar_gain=(spec.gain_mode is ScanGainMode.SCALAR), direction=op.direction, atom=ia, name=spec.node_id), spec, in_state)
    f0 = float(spec.ir_node.f[0]) if (spec.ir_node is not None and spec.ir_node.f) else 0.0
    if isinstance(op, RowFoldOp):
        if op.is_bwd or ad.ad_phase == ADPhase.BACKWARD:
            return _apply_preserved_program_fields(lift_rms_norm_to_tile_ir(spec.batch * spec.m, spec.k, eps=f0 if f0 > 0.0 else float((ad.eps if ad.eps is not None else 1e-06)), gemma_offset=bool((ad.gemma_offset if ad.gemma_offset is not None else False)), in_atom=ia, out_atom=oa, is_bwd=True, name=spec.node_id), spec, in_state, extra_meta={"ad_phase": ADPhase.BACKWARD})
        if op.is_welford:
            return _apply_preserved_program_fields(lift_welford_to_tile_ir(spec.batch, spec.m, spec.k, eps=f0 if f0 > 0.0 else float((ad.eps if ad.eps is not None else 1e-05)), atom=ia, name=spec.node_id), spec, in_state)
        if op.is_norm:
            ep_k, roa = _rms_epilogue_and_atom(out_state, epilogue_ops)
            return _apply_preserved_program_fields(lift_rms_norm_to_tile_ir(spec.batch * spec.m, spec.k, eps=f0 if f0 > 0.0 else float((ad.eps if ad.eps is not None else 1e-06)), gemma_offset=bool((ad.gemma_offset if ad.gemma_offset is not None else False)), in_atom=ia, out_atom=roa, epilogue_ops=tuple(EpilogueNode(f"ep_{i}", ("Y",), ek) for i, ek in enumerate(ep_k)), name=spec.node_id), spec, in_state, extra_meta=_stream_ext_meta(out_state) or None)
        raise ValueError(f"Row-fold node {spec.node_id!r} ({kind}) has no attached TileMonoidProgram or canonical norm lifter")
    if isinstance(op, FrameCastOp):
        if op.is_rope:
            nh = int((ad.num_heads if ad.num_heads is not None else ad.num_q_heads if ad.num_q_heads is not None else 0)) or 1
            n_non_none_in = len([i for i in (spec.ir_node.inputs if spec.ir_node is not None else ()) if i is not None])
            return _apply_preserved_program_fields(
                lift_rope_to_tile_ir(
                    int((ad.rows if ad.rows is not None else 0)) or (spec.m if nh > 1 else spec.batch * spec.m), nh,
                    int((ad.head_dim if ad.head_dim is not None else 0)) or spec.n,
                    inverse=bool((ad.inverse if ad.inverse is not None else ad.rope_inverse if ad.rope_inverse is not None else op.rope_inverse)),
                    atom=ia, name=spec.node_id,
                    rope_pos=(int(ad.rope_pos) if ad.rope_pos is not None else None),
                    rope_angle_rad=(float(ad.rope_angle_rad) if ad.rope_angle_rad is not None else None),
                    rope_base=float((ad.rope_base if ad.rope_base is not None else ad.theta_base if ad.theta_base is not None else ad.freq_base if ad.freq_base is not None else 10000.0)),
                    has_table_inputs=(n_non_none_in >= 3),
                ),
                spec, in_state,
            )
        r_rc, c_rc = max(1, spec.batch * spec.m), max(1, spec.n)
        return _apply_preserved_program_fields(lift_repr_convert_to_tile_ir(r_rc, c_rc, src_basis=str((ad.src_basis if ad.src_basis is not None else _basis_str(in_state))), dst_basis=str((ad.dst_basis if ad.dst_basis is not None else _basis_str(out_state))), src_codomain=in_state.exec_codomain, dst_codomain=out_state.exec_codomain, src_gauge=str((ad.src_gauge if ad.src_gauge is not None else 'unit' if isinstance(in_state.gauge, UnitGauge) else 'diag')), dst_gauge=str((ad.dst_gauge if ad.dst_gauge is not None else 'unit' if isinstance(out_state.gauge, UnitGauge) else 'diag')), name=spec.node_id), spec, in_state)
    if isinstance(op, PointwiseOp):
        pw = op.kind
        ep_k, poa = _rms_epilogue_and_atom(out_state, epilogue_ops)
        r_pw, c_pw, fv = max(1, spec.batch * spec.m), max(1, spec.n), (spec.ir_node.f if spec.ir_node is not None else ())
        alpha = float(fv[0]) if len(fv) > 0 else float((ad.alpha if ad.alpha is not None else 1.0))
        pw_meta = _stream_ext_meta(out_state)
        if "ifwht64" in ep_k and isinstance(in_state.basis, Fwht64Basis):
            pw_meta["rad_sign_mask"] = int(in_state.basis.effective_rad_sign_mask)
            pw_meta["skip_fwht"] = False
        elif "fwht64" in ep_k and isinstance(out_state.basis, Fwht64Basis):
            pw_meta["rad_sign_mask"] = int(out_state.basis.effective_rad_sign_mask)
        bmod = int(ad.shape[-1]) if (op.broadcast_mod > 0 and isinstance(ad.shape, (tuple, list)) and ad.shape) else (c_pw if op.broadcast_mod > 0 else 0)
        return _apply_preserved_program_fields(lift_pointwise_to_tile_ir(max(1, spec.out_elems or (r_pw * c_pw)), pw, rows=r_pw, cols=c_pw, in_atom=ia, out_atom=poa, alpha=1.0 if (alpha == 0.0 and pw not in (PointwiseKind.SCALE, PointwiseKind.ADD_SCALE, PointwiseKind.RES_SCALE, PointwiseKind.ADD_CONST, PointwiseKind.RSUB_CONST)) else alpha, beta=float(fv[1]) if len(fv) > 1 else float((ad.beta if ad.beta is not None else 0.0)), epilogue_ops=tuple(EpilogueNode(f"ep_{i}", ("Z",), ek) for i, ek in enumerate(ep_k)), expr=op.expr, broadcast_mod=bmod, is_bwd=op.is_bwd, bwd_of=op.bwd_of, name=spec.node_id), spec, in_state, extra_meta=pw_meta or None)
    if isinstance(op, IndexMapOp):
        im_meta: tuple[tuple[str, Any], ...] = (("op_family", "c0_index_map"), ("index_map_kind", op.kind))
        if op.kind in (IndexMapKind.SHIFT_PREV, IndexMapKind.SHIFT_NEXT):
            b_sp = max(1, int((ad.batch if ad.batch is not None else spec.batch) or spec.batch))
            l_sp = max(1, int((ad.seq_len if ad.seq_len is not None else spec.m) or spec.m))
            d_sp = max(1, int((ad.d_state if ad.d_state is not None else spec.n) or spec.n))
            im_meta = (*im_meta, ("batch", b_sp), ("seq_len", l_sp), ("d_state", d_sp), ("numel", b_sp * l_sp * d_sp))
        return _apply_preserved_program_fields(_build_vector_tile_program(spec, op, ia, oa, im_meta), spec, in_state)
    raise ValueError(f"Unsupported op {op!r} ({kind!r}) for node {spec.node_id!r} (refusing silent vector identity fallback)")


# ---------------------------------------------------------------------------
# 4. Node Cost Evaluator, DAG Extraction & Exact Frontier/Viterbi Seam DP
# ---------------------------------------------------------------------------

def _seam_convert_isa(node: NodeArch) -> LoweringISA:
    for isa in (LoweringISA.APPLE_SIMT, LoweringISA.SM120_SIMT, LoweringISA.PYTHON_REF):
        if node.supports_isa(isa):
            return isa
    return LoweringISA.PYTHON_REF


def _effective_dp_epilogue(spec: _NodeSpec, in_state: PhysicalEdgeRepr, out_state: PhysicalEdgeRepr) -> tuple[PointwiseKind, ...]:
    raw_alg = (spec.ir_node.attrs.epilogue_ops if spec.ir_node.attrs.epilogue_ops is not None else ()) if spec.ir_node is not None else ()
    alg_eps = tuple(PointwiseKind(getattr(e, "expr_kind", e)) for e in raw_alg)
    nat = _producer_native_output_state(spec, in_state)
    dp_ep = _epilogue_ops_for_transition(nat, out_state) if (spec.producer_supports_fused_epilogue and out_state != nat) else ()
    return tuple(dict.fromkeys((*alg_eps, *dp_ep)))


def _linear_port_codomain(spec: _NodeSpec, in_state: PhysicalEdgeRepr, node: NodeArch) -> ExecCodomain | None:
    if not isinstance(spec.op, ContractOp) or spec.w_is_zero:
        return None
    cd = in_state.exec_codomain
    if cd in (ExecCodomain.BF16, ExecCodomain.F32) and isinstance(spec.eff_weight_codec, CodecExpr):
        tspec = lower_codec_to_transducer(spec.eff_weight_codec, spec.k, node, skip_fwht=(spec.w_is_had or _is_had_act_act_ta(spec.op, spec.eff_weight_codec)))
        if tspec.needs_stratum_encoder(spec.out_is_f32) and node.supports_isa(LoweringISA.APPLE_NAX):
            return None
        if cd == ExecCodomain.BF16 and any(
            (ms := node.primary_cu.mma_for(hw_op)) is not None and ms.supports_online_input_quant
            for c in tspec.legal_codomains
            if (hw_op := _CODOMAIN_TO_HW_OPERAND.get(c)) is not None
        ):
            return None
    return cd if cd in (ExecCodomain.I8, ExecCodomain.BF16, ExecCodomain.FP8, ExecCodomain.FP4, ExecCodomain.I4) else None


def _staged_weight_gather(ts: CodecTransducerSpec, node: NodeArch) -> CodecTransducerSpec | None:
    """Gather A once for a shared K permutation when B decodes in the MMA tile."""
    if not ts.strata or not any(s.stratum_kind in (StratumKind.PIPE_I8, StratumKind.PIPE_BF16) for s in ts.strata):
        return None
    perms = ts.strata[0].permutations
    if not perms or any(s.permutations != perms or s.scale_fmt is not None or s.radix_spec or s.ozaki_spec
                        for s in ts.strata):
        return None
    if any(p.k_start or len(p.indices) != ts.k_dim for p in perms):
        return None
    dense = lower_codec_to_transducer(ATOM_WIRE_BF16, ts.k_dim, node)
    return dc_replace(dense, strata=(dc_replace(dense.strata[0], permutations=perms),))


def _price_tile_domain(
    spec: _NodeSpec, in_state: PhysicalEdgeRepr, out_state: PhysicalEdgeRepr, eff_dp_ep: tuple[str, ...],
    eid: str, node: NodeArch, plan_cache: dict[tuple[Any, ...], TileMonoidProgram],
    *, ceiling_us: float = math.inf,
) -> TileMonoidProgram | None:
    req_cd = _linear_port_codomain(spec, in_state, node)
    ckey = (air_capability_fingerprint(node), spec.idx, spec.eff_weight_codec, in_state, out_state, eff_dp_ep, eid, req_cd)
    if (cached := plan_cache.get(ckey)) is None:
        built = _build_tile_program_for_node(spec, in_state, out_state, epilogue_ops=eff_dp_ep)
        if (eid == "gpu" and in_state.is_bf16 and node.supports_isa(LoweringISA.APPLE_NAX)
                and isinstance(built.op, ContractOp) and built.batch == 1 and not built.op.trans_a
                and built.indirect_domain is None and isinstance(built.weight_codec, CodecExpr)
                and isinstance(built.weight_codec.unwrap_transforms().core, BlockSplitSum)):
            ts = lower_codec_to_transducer(built.weight_codec, built.k, node,
                                           skip_fwht=bool(dict(built.metadata).get("skip_fwht")))
            gather = _staged_weight_gather(ts, node)
            if gather is not None:
                built = dc_replace(built, metadata=(*built.metadata, ("activation_gather", gather)))
                req_cd = ExecCodomain.BF16
        if eff_dp_ep and not built.epilogue_op_kinds:
            built = dc_replace(built, epilogue_op_kinds=eff_dp_ep)
        if ceiling_us < math.inf:
            from .tile_monoid_ir import stream_gpu_floor_us
            # Account for rounding the tile to .001 us and the graph to .0001 us.
            if stream_gpu_floor_us(built, node) > ceiling_us + 0.001:
                return None
        cached = plan_cache[ckey] = pass_price_tile_plans(
            pass_elaborate_multi_stratum_domains(built, node), node, engine_id=eid, exec_codomain=req_cd,
        )
    return cached


def _can_compress_transfer(ck: CollectiveAlgebra, reduction_kind: MonoidKind, n_elems: int, wire_ok: bool, *, wire_codec: CodecExpr | None = None) -> bool:
    if not (wire_ok and n_elems >= 64 and (n_elems % 64) == 0):
        return False
    if ck in (CollectiveAlgebra.BROADCAST, CollectiveAlgebra.P2P, CollectiveAlgebra.ALLGATHER, CollectiveAlgebra.ALL_TO_ALL):
        return True
    if ck in (CollectiveAlgebra.ALLREDUCE, CollectiveAlgebra.REDUCESCATTER):
        # When no specific wire_codec is supplied yet, test coordinatewise INT8 admissibility so
        # non-Hadamard order monoids (c0_max/c0_min) are not prematurely pruned before candidate enumeration.
        eff_wc = wire_codec if wire_codec is not None else ATOM_INT8
        return is_homomorphic_for_monoid(eff_wc, reduction_kind)
    return False


def _transfer_codec_time_us(c_enc_us: float, n_elems: int, dram_bw: float, is_fwht64_exit: bool, is_fwht64_i8: bool) -> float:
    return (float(c_enc_us) + (float(n_elems) * (1.0625 - 2.0) / dram_bw if is_fwht64_i8 else 0.0)) if is_fwht64_exit else float(c_enc_us)


def _transfer_node_meta(spec: _NodeSpec) -> tuple[CollectiveAlgebra, MonoidKind, float, Any, Any]:
    ad = spec.ir_node.attrs if spec.ir_node is not None else NodeAnnotations()
    return _infer_collective_kind(spec.op)[1], spec.op.reduction((ad.monoid_kind if ad.monoid_kind is not None else ad.monoid)), float((ad.max_wire_kl if ad.max_wire_kl is not None else 0.01)), (ad.wire_codec if ad.wire_codec is not None else ad.wire_mode), ad.wire_codec_expr


def compute_physical_wire_transfer_cost(
    num_elems: int,
    wire_codec: CodecExpr,
    *,
    codec_expr: CodecExpr | None = None,
    raw_bytes_per_elem: float = 2.0,
    node: NodeArch | None = None,
    bw_gbs: float,
    latency_us: float,
    caps: DmaDriverCaps,
    basis_hoisted: bool = False,
    dram_bytes_per_us: float | None = None,
    is_fwht64_exit: bool = False,
    is_fwht64_i8_exit: bool = False,
    launch_alpha_us: float | None = None,
) -> tuple[float, int, float, float]:
    """Single source of truth for physical wire pages, wire bytes, codec time (us), and total transfer us.

    Shared verbatim by both ``graph_lowering_dp._evaluate_node_choices`` and ``bisim_rewrites.FabricCodecCostModel``
    so compressed short (<1 page) transfers charge full physical pages and hoisted-basis codecs price exact residual ALU.
    """
    ne = max(1, int(num_elems))
    pg_b = max(1, int(caps.page_bytes))
    la_us = float(launch_alpha_us) if launch_alpha_us is not None else (float(node.launch_alpha_us) if node is not None else 0.0)
    if is_compressed_wire_codec(wire_codec):
        bpp = resolve_wire_page_spec(wire_codec, page_bytes=pg_b)[0]
        n_pg = max(1, (max(1, (ne + 63) // 64) + bpp - 1) // bpp)
        wb = float(n_pg * pg_b)
        if codec_expr is not None and node is not None:
            inf_link = DirectedLink(0, 1, 1, 1e9, 0.0)
            _, _, _kl, c_enc_us = evaluate_codec_expr(
                codec_expr, m=1, n=max(64, ne), k=64, node_arch=node,
                basis_hoisted=bool(basis_hoisted), depth_L=1, link=inf_link, pipelined=True,
            )
            eff_dbw = float(dram_bytes_per_us) if dram_bytes_per_us is not None else _eff_dram_bytes_per_us(node)
            t_codec_us = _transfer_codec_time_us(float(c_enc_us), ne, eff_dbw, is_fwht64_exit, is_fwht64_i8_exit)
        else:
            t_codec_us = 0.0
    else:
        wb = float(ne) * float(raw_bytes_per_elem)
        n_pg = max(1, int(math.ceil(wb / float(pg_b))))
        t_codec_us = 0.0
    tot_us = estimate_wire_transfer_us(
        wb, n_pg, bw_gbs=bw_gbs, latency_us=latency_us, caps=caps, codec_us=t_codec_us, launch_alpha_us=la_us,
    )
    return wb, n_pg, t_codec_us, tot_us


def _evaluate_node_choices(
    spec: _NodeSpec, in_state: PhysicalEdgeRepr, out_state: PhysicalEdgeRepr, node: NodeArch,
    plan_cache: dict[tuple[Any, ...], TileMonoidProgram], *,
    cluster: ClusterGraph | None = None, fabric: Any = None, dma_caps: DmaDriverCaps | None = None,
    transport_profile: TransportProfile | None = None, link_bw_hint_gbs: float | None = None,
    incumbent_us: float = math.inf,
    op_chain: tuple[tuple[TileOp, str], ...] = (),
) -> list[tuple[OpNodeLoweringChoice, float]]:
    if isinstance(spec.op, TransferOp):
        caps = DmaDriverCaps.resolve(dma_caps, transport_profile=transport_profile, fabric=fabric)
        env = extract_fabric_link_envelope(
            cluster=cluster, fabric=fabric, transport_profile=transport_profile, dma_caps=caps,
            node=node, link_bw_hint_gbs=link_bw_hint_gbs, context=f"Transfer op {spec.node_id!r}",
        )
        lbw, llat = max(0.1, env.bw_gbs), env.latency_us
        ck, reduction_kind, max_wire_kl, raw_wc, raw_wce = _transfer_node_meta(spec)
        pinned_expr = _resolve_explicit_codec_pin(raw_wc, raw_wce)
        is_fwht64_i8_exit = out_state.is_fwht64 and out_state.is_i8 and (int(spec.n) == 64 or out_state.has_blk64_scale)
        is_fwht64_exit = is_fwht64_i8_exit or (out_state.is_fwht64 and out_state.is_bf16)
        if out_state.is_fwht64 and not is_fwht64_exit:
            return []
        can_comp = _can_compress_transfer(ck, reduction_kind, spec.out_elems, in_state.is_bf16)
        cand_exprs: list[CodecExpr] = []
        if pinned_expr is not None:
            pin_has_had = any(b.is_hadamard for b in unwrap_codec_transforms(pinned_expr).ortho_bases)
            pin_hom = (ck not in (CollectiveAlgebra.ALLREDUCE, CollectiveAlgebra.REDUCESCATTER)) or is_homomorphic_for_monoid(pinned_expr, reduction_kind)
            pin_had_ok = (not pin_has_had) or spec.wire_hadamard_legal
            if pin_hom and pin_had_ok and ((not is_fwht64_exit) or pin_has_had):
                cand_exprs.append(pinned_expr)
        elif can_comp and max_wire_kl > 0.0:
            for pt in solve_compositional_codec_dp(
                DirectedLink(0, 1, 1, max(0.1, lbw), max(0.0, llat)),
                depth_L=1, m=1, n=max(64, int(spec.out_elems)), k=64, op_chain=op_chain or None, node=node,
            ):
                if float(pt.kl) > max_wire_kl + 1e-12 or codec_expr_structure(pt.expr).requires_aot:
                    continue
                if ck in (CollectiveAlgebra.ALLREDUCE, CollectiveAlgebra.REDUCESCATTER) and not is_homomorphic_for_monoid(pt.expr, reduction_kind):
                    continue
                if is_fwht64_exit and not any(b.is_hadamard for b in unwrap_codec_transforms(pt.expr).ortho_bases):
                    continue
                if not spec.wire_hadamard_legal and any(b.is_hadamard for b in unwrap_codec_transforms(pt.expr).ortho_bases):
                    continue
                cand_exprs.append(pt.expr)
        elif not is_fwht64_exit:
            fb_in_ok = (
                (ck not in (CollectiveAlgebra.ALLREDUCE, CollectiveAlgebra.REDUCESCATTER) or is_homomorphic_for_monoid(in_state.codec, reduction_kind))
                and (spec.wire_hadamard_legal or not any(b.is_hadamard for b in unwrap_codec_transforms(in_state.codec).ortho_bases))
            )
            cand_exprs.append(in_state.codec if fb_in_ok else ATOM_WIRE_BF16)
        dram_bw = _eff_dram_bytes_per_us(node)
        x_opts: list[tuple[OpNodeLoweringChoice, float]] = []
        seen_tags: set[CodecExpr] = set()
        inf_link = DirectedLink(0, 1, 1, 1e9, 0.0)
        for c_expr in cand_exprs:
            cand_wc = c_expr
            if cand_wc in seen_tags:
                continue
            seen_tags.add(cand_wc)
            if is_compressed_wire_codec(cand_wc):
                _, _, c_kl, _ = evaluate_codec_expr(c_expr, m=1, n=max(64, spec.out_elems), k=64, node_arch=node, basis_hoisted=in_state.is_fwht64, depth_L=1, link=inf_link, pipelined=True)
                if pinned_expr is None and float(c_kl) > max_wire_kl + 1e-12: continue
            _, _, _, x_us = compute_physical_wire_transfer_cost(
                spec.out_elems, cand_wc, codec_expr=c_expr, raw_bytes_per_elem=in_state.bytes_per_elem,
                node=node, bw_gbs=lbw, latency_us=llat, caps=caps, basis_hoisted=in_state.is_fwht64,
                dram_bytes_per_us=dram_bw, is_fwht64_exit=is_fwht64_exit, is_fwht64_i8_exit=is_fwht64_i8_exit,
            )
            x_opts.append((OpNodeLoweringChoice(spec.node_id, spec.op_kind, in_state, out_state, None, _seam_convert_isa(node), x_us, is_fwht64_exit, None, wire_codec=cand_wc), 0.0))
        if not x_opts and not is_fwht64_exit:
            fb_ok = (
                (ck not in (CollectiveAlgebra.ALLREDUCE, CollectiveAlgebra.REDUCESCATTER) or is_homomorphic_for_monoid(in_state.codec, reduction_kind))
                and (spec.wire_hadamard_legal or not any(b.is_hadamard for b in unwrap_codec_transforms(in_state.codec).ortho_bases))
            )
            fb_expr = in_state.codec if fb_ok else ATOM_WIRE_BF16
            fb_tag = fb_expr
            _, _, _, fb_us = compute_physical_wire_transfer_cost(
                spec.out_elems, fb_tag, codec_expr=None, raw_bytes_per_elem=(in_state.bytes_per_elem if fb_ok else 2.0),
                node=node, bw_gbs=lbw, latency_us=llat, caps=caps, basis_hoisted=in_state.is_fwht64,
                dram_bytes_per_us=dram_bw,
            )
            x_opts.append((OpNodeLoweringChoice(spec.node_id, spec.op_kind, in_state, out_state, None, _seam_convert_isa(node), fb_us, False, None, wire_codec=fb_tag), 0.0))
        if not x_opts:
            return []
        ep = _effective_dp_epilogue(spec, in_state, out_state)
        prog = _price_tile_domain(spec, in_state, out_state, ep, "gpu", node, plan_cache)
        return [(dc_replace(ch, tile_program=prog, plan=tile, isa=tile.lowering_isa, epilogue=ep), cost)
                for ch, cost in x_opts for tile in prog.pareto_frontier]
    eff_dp_ep = _effective_dp_epilogue(spec, in_state, out_state)
    bw = _eff_dram_bytes_per_us(node)
    op = spec.op
    is_c_or_s2c = isinstance(op, (ContractOp, Stream2COp))
    delta_us = (float(spec.out_elems) * (out_state.bytes_per_elem - 2.0)) / bw if is_c_or_s2c else ((float(spec.out_elems) * (out_state.bytes_per_elem - in_state.bytes_per_elem)) / bw if (isinstance(op, RowFoldOp) and op.is_welford) else 0.0)
    fused_pack, ep_us = False, 0.0
    def _fused_enc_us(hoisted: bool) -> float:
        ebw = derive_codec_bw(node, codec_expr_structure(out_state.codec), basis_hoisted=hoisted)[0]
        return 0.0 if ebw <= 0.0 else (float(spec.out_elems) * 2.0) / (ebw * 1e3)
    if (isinstance(op, RowFoldOp) and op.is_norm) or isinstance(op, PointwiseOp):
        nb = in_state.basis if (((isinstance(op, RowFoldOp) and op.is_norm) and spec.scalar_norm_weight) or (isinstance(op, PointwiseOp) and op.is_linear_in_basis)) else IDENTITY_BASIS_TYPE
        if out_state.basis != nb or out_state.bytes_per_elem < 2.0: fused_pack, ep_us = True, _fused_enc_us(out_state.basis == nb)
    elif isinstance(op, Stream2COp) and op.is_standard_softmax and (out_state.basis != in_state.basis or out_state.bytes_per_elem < 2.0):
        fused_pack, ep_us = True, _fused_enc_us(out_state.basis == in_state.basis)
    ep_r = round(ep_us, 4)
    ant_tie_us = (
        -0.0001
        if (isinstance(op, ContractOp) and spec.w_is_had and int(spec.layer_idx) > 0 and isinstance(in_state.basis, Fwht64Basis) and (int(in_state.basis.walsh_row) & 63) == (int(spec.layer_idx) & 63))
        else 0.0
    )
    out = []
    engines = ["gpu"]
    if isinstance(op, ContractOp):
        engines.extend(e for e in ("ane", "sme2") if node.engine_spec(e) is not None)
    for eid in engines:
        try:
            prog = _price_tile_domain(spec, in_state, out_state, eff_dp_ep, eid, node, plan_cache,
                                      ceiling_us=incumbent_us - delta_us)
        except ValueError:
            continue
        if prog is None:
            continue
        w_ce = prog.weight_codec if isinstance(prog.weight_codec, CodecExpr) else spec.eff_weight_codec
        pairs = {}
        encoding = None
        gather = dict(prog.metadata).get("activation_gather")
        if gather is not None:
            encoding = ActivationAllocation(gather, prog.m, _nax_activation_layout(prog),
                _nax_activation_seam_us(gather, prog.m, in_state, node), replaces_input=True)
        for tile in prog.pareto_frontier:
            extra = delta_us
            activation = None
            pair = None
            if isinstance(op, ContractOp) and isinstance(w_ce, CodecExpr) and not spec.w_is_zero:
                act_codec = in_state.codec
                if tile.exec_mode == ExecutionMode.PER_STRATUM_NAX or (
                    eid != "gpu" and (in_state.is_f32 or tile.exec_codomain == ExecCodomain.I8)
                ):
                    if encoding is None:
                        ts = lower_codec_to_transducer(w_ce, prog.k, node,
                                                       skip_fwht=bool(dict(prog.metadata).get("skip_fwht", False)))
                        encoding = ActivationAllocation(ts, prog.m, _nax_activation_layout(prog),
                                                        _nax_activation_seam_us(ts, prog.m, in_state, node))
                    activation, extra = encoding, encoding.conversion_us
                    act_codec = w_ce
                elif gather is not None:
                    activation, extra = encoding, extra + encoding.conversion_us
                if act_codec not in pairs:
                    pairs[act_codec] = evaluate_bilinear_pair(act_codec, w_ce, node_arch=node, m=spec.m, n=spec.n, k=spec.k)
                pair = pairs[act_codec]
            duration = round(max(node.engine_spec(eid).launch_alpha_us, tile.est_us + extra + ep_us) + ant_tie_us, 4)
            out.append((OpNodeLoweringChoice(spec.node_id, spec.op_kind, in_state, out_state, tile,
                        tile.lowering_isa, duration, fused_pack, prog, weight_codec=w_ce, bilinear_pair=pair,
                        activation=activation, epilogue=eff_dp_ep), ep_r))
    return out


def _op_input_pool(spec: _NodeSpec, cand_tuple: tuple[PhysicalEdgeRepr, ...], pinned_in: PhysicalEdgeRepr | None) -> list[PhysicalEdgeRepr]:
    pool = list(cand_tuple)
    if pinned_in is not None and pinned_in != STD_ZERO_STATE and pinned_in not in pool: pool.append(pinned_in)
    if (spec.in_is_f32 or spec.w_is_f32) and STD_F32_STATE not in pool: pool.append(STD_F32_STATE)
    legal, last_err = [], None
    for st in pool:
        try:
            check_op_state_legality(spec.op, st, gain_mode=spec.gain_mode, monoid_kind=spec.monoid_kind, scalar_norm_weight=spec.scalar_norm_weight, wire_hadamard_legal=spec.wire_hadamard_legal)
            legal.append(st)
        except BasisGaugeTypeError as exc: last_err = exc
    if not legal: raise last_err if last_err is not None else BasisGaugeTypeError(f"No legal PhysicalEdgeRepr for {spec.node_id!r} ({spec.op_kind})", op=spec.op_kind)
    return legal


def _node_legal_input_states(spec: _NodeSpec, legal: list[PhysicalEdgeRepr], node: NodeArch, *, pinned_in: PhysicalEdgeRepr | None = None) -> list[PhysicalEdgeRepr]:
    if spec.w_is_zero: return [pinned_in] if (pinned_in is not None and pinned_in in legal) else legal
    op, kind = spec.op, spec.op_kind
    if isinstance(op, IndexMapOp):
        if spec.index_map_preserves_last_axis:
            if pinned_in is not None and pinned_in in legal and not pinned_in.is_rope:
                return [pinned_in]
            non_rope = [s for s in legal if not s.is_rope]
            if non_rope:
                return non_rope
        if pinned_in is not None and pinned_in in legal and pinned_in.is_identity_basis: return [pinned_in]
        id_unq = [s for s in legal if s.is_identity_basis and not s.is_quantized]
        if not id_unq:
            raise BasisGaugeTypeError(f"{spec.node_id} ({kind}) has no legal identity non-quantized input representation", op=kind, expected="(Identity, non-quantized)", actual=", ".join(s.pretty() for s in legal))
        return id_unq
    if isinstance(op, ContractOp):
        eff_wc_l = spec.eff_weight_codec
        oz_w_spec: OzakiCrtCode | None = None
        if isinstance(eff_wc_l, CodecExpr):
            tspec = lower_codec_to_transducer(eff_wc_l, spec.k, node, skip_fwht=spec.w_is_had)
            if tspec.needs_stratum_encoder(spec.out_is_f32) and node.supports_isa(LoweringISA.APPLE_NAX):
                dense = [s for s in legal if (s.is_bf16 or s.is_f32) and not (s.has_row_scale or s.has_blk64_scale) and (s.is_fwht64 if spec.w_is_had else s.is_identity_basis)]
                if dense:
                    if spec.in_is_f32:
                        return [s for s in dense if s.is_f32]
                    return [pinned_in] if pinned_in in dense else dense
            oz_w_spec = tspec.ozaki_spec if isinstance(tspec.ozaki_spec, OzakiCrtCode) else None
            legal_cds = {cd for cd in tspec.legal_codomains if cd in _CODOMAIN_TO_HW_OPERAND and node.supports_mma(_CODOMAIN_TO_HW_OPERAND[cd])}
            if tspec.is_direct_f32:
                legal_cds.add(ExecCodomain.F32)
            if not legal_cds:
                raise BasisGaugeTypeError(f"{spec.node_id} ({kind}) weight codec {eff_wc_l.label()!r} has no hardware-supported MMA codomain on {node.sku_id!r} (legal={tspec.legal_codomains!r})", op=kind, expected=str(tspec.legal_codomains), actual="()")
        else:
            legal_cds = {ExecCodomain.F32, ExecCodomain.BF16} if spec.in_is_f32 else {ExecCodomain.BF16}
        if oz_w_spec is not None and ExecCodomain.I8 in legal_cds:
            oz_in = [s for s in legal if s.codec == oz_w_spec]
            if pinned_in is not None and pinned_in in oz_in:
                return [pinned_in]
            if oz_in:
                return oz_in
        use_mr_i8 = ExecCodomain.I8 in legal_cds
        eff_rp = spec.w_radix_pack if use_mr_i8 else (1, 1)
        eff_qa = spec.w_q_a_max if use_mr_i8 else 127
        w_core_bs = eff_wc_l.unwrap_transforms().core if isinstance(eff_wc_l, CodecExpr) else None
        w_bs_widths = (
            tuple(int(st.width) for st in w_core_bs.strata if int(st.width) > 0)
            if isinstance(w_core_bs, BlockSplitSum) else ()
        )
        w_bs_perm = tuple(w_core_bs.perm_indices) if isinstance(w_core_bs, BlockSplitSum) else ()
        def _is_aligned_bs_or_mr_act(st_a: PhysicalEdgeRepr) -> bool:
            ac = st_a.codec.unwrap_transforms().core
            if isinstance(ac, BlockSplitSum) and w_bs_widths:
                a_widths = tuple(int(st.width) for st in ac.strata if int(st.width) > 0)
                phys_rp_ok = (st_a.radix_pack == eff_rp) if eff_rp != (1, 1) else (not st_a.is_radix_packed)
                phys_qa_ok = (st_a.q_max == eff_qa) if (eff_qa < 127 and st_a.is_i8) else (st_a.q_max in (31, 127) or not st_a.is_i8)
                phys_hi_ok = (
                    ((st_a.outlier_split_k == spec.w_outlier_split_k) if st_a.is_i8 else (not st_a.has_outlier_split))
                    if spec.w_outlier_split_k > 0 else (not st_a.has_outlier_split)
                )
                return (
                    a_widths == w_bs_widths
                    and tuple(ac.perm_indices) == w_bs_perm
                    and phys_rp_ok
                    and phys_qa_ok
                    and phys_hi_ok
                    and (st_a.is_fwht64 if spec.w_is_had else st_a.is_identity_basis)
                )
            if isinstance(ac, MixedRadixPack) and use_mr_i8 and isinstance(w_core_bs, MixedRadixPack):
                phys_rp_ok = (st_a.radix_pack == eff_rp) if eff_rp != (1, 1) else (not st_a.is_radix_packed)
                phys_qa_ok = (st_a.q_max == eff_qa)
                return (
                    st_a.is_i8
                    and int(ac.row_pack) == int(w_core_bs.row_pack)
                    and int(ac.base_a) == int(w_core_bs.base_a)
                    and int(ac.q_a_max) == int(w_core_bs.q_a_max)
                    and phys_rp_ok
                    and phys_qa_ok
                    and (st_a.is_fwht64 if spec.w_is_had else st_a.is_identity_basis)
                )
            return False
        def _is_dynamic_bs_or_mr(st_a: PhysicalEdgeRepr) -> bool:
            return isinstance(st_a.codec.unwrap_transforms().core, (BlockSplitSum, MixedRadixPack))
        basis_pool = [
            s for s in legal
            if not isinstance(s.codec.unwrap_transforms().core, OzakiCrtCode)
            and (
                _is_aligned_bs_or_mr_act(s)
                if _is_dynamic_bs_or_mr(s)
                else (
                    ((s.is_fwht64 and (not isinstance(s.basis, Fwht64Basis) or (int(s.basis.walsh_row) & 63) in (0, int(spec.layer_idx) & 63))) if spec.w_is_had else s.is_identity_basis)
                    and (s.radix_pack == eff_rp if eff_rp != (1, 1) else not s.is_radix_packed)
                    and (s.q_max == eff_qa if (eff_qa < 127 and s.is_i8) else (s.q_max in (31, 127) or not s.is_i8))
                    and (
                        ((s.outlier_split_k == spec.w_outlier_split_k) if s.is_i8 else (not s.has_outlier_split))
                        if spec.w_outlier_split_k > 0 else (not s.has_outlier_split)
                    )
                )
            )
        ]
        filt = [
            s for s in basis_pool
            if (
                _is_aligned_bs_or_mr_act(s)
                if _is_dynamic_bs_or_mr(s)
                else (
                    s.exec_codomain in legal_cds
                    and (s.has_row_scale if s.exec_codomain == ExecCodomain.I8 else True)
                    and (not s.is_quantized or not is_forbidden_dense_int8_codec(s.codec) or s.is_radix_packed or s.has_outlier_split)
                )
            )
        ]
        if pinned_in is not None and pinned_in in filt:
            prequant_alts = [
                s for s in filt
                if s != pinned_in
                and (hw_o := _CODOMAIN_TO_HW_OPERAND.get(s.exec_codomain)) is not None
                and (ms_o := node.primary_cu.mma_for(hw_o)) is not None
                and ms_o.supports_online_input_quant
            ]
            return [pinned_in, *prequant_alts]
        if spec.w_is_had and not filt:
            raise BasisGaugeTypeError(f"{spec.node_id} ({kind}) Hadamard weight requires FWHT64 input", op=kind, expected="(FWHT64, Unit)", actual=", ".join(s.pretty() for s in legal))
        if (eff_rp != (1, 1) or eff_qa < 127) and not filt:
            raise BasisGaugeTypeError(f"{spec.node_id} ({kind}) mixed-radix/quant weight requires matching radix_pack={eff_rp}, q_a_max={eff_qa} input", op=kind, expected=f"(i8, radix_pack={eff_rp}, q_a_max={eff_qa})", actual=", ".join(s.pretty() for s in legal))
        if not filt:
            raise BasisGaugeTypeError(f"{spec.node_id} ({kind}) has no legal input representation for hardware-supported codomains {sorted(legal_cds, key=lambda cd: cd.value)!r} on {node.sku_id!r}", op=kind, expected=str(sorted(legal_cds, key=lambda cd: cd.value)), actual=", ".join(s.pretty() for s in legal))
        return filt
    if pinned_in is not None and pinned_in in legal: return [pinned_in]
    unscaled_legal = [s for s in legal if not s.is_quantized and not s.has_row_scale and not s.has_blk64_scale and not s.is_radix_packed and not s.has_outlier_split]
    if (isinstance(op, ScanOp) and not op.is_matrix_scan) or isinstance(op, TransferOp) or _is_custom_monoid_fold(op):
        id_cand = [s for s in unscaled_legal if s.is_identity_basis]
        if id_cand: return id_cand
        id_all = [s for s in legal if s.is_identity_basis]
        if id_all: return id_all
        raise BasisGaugeTypeError(f"{spec.node_id} ({kind}) requires identity-basis input representation", op=kind, expected="IdentityBasis", actual=", ".join(s.pretty() for s in legal))
    if not unscaled_legal:
        raise BasisGaugeTypeError(f"{spec.node_id} ({kind}) has no unscaled legal input representation", op=kind, expected="unscaled", actual=", ".join(s.pretty() for s in legal))
    return unscaled_legal


def _feasible_output_states(spec: _NodeSpec, in_state: PhysicalEdgeRepr, candidates: tuple[PhysicalEdgeRepr, ...], *, pinned_out: PhysicalEdgeRepr | None = None) -> tuple[PhysicalEdgeRepr, ...]:
    op = spec.op
    if isinstance(op, ContractOp) and _is_had_act_act_ta(op, spec.eff_weight_codec):
        return (_had_bf16_state_from_codec(spec.eff_weight_codec),)
    if pinned_out is not None and pinned_out != STD_ZERO_STATE: return (pinned_out,)
    default_id_out = STD_F32_STATE if spec.out_is_f32 else (in_state if (in_state.is_identity_basis and not in_state.is_quantized) else STD_BF16_STATE)
    if isinstance(op, TransferOp):
        outs = [in_state]
        ck, reduction_kind, max_wire_kl, raw_wc, raw_wce = _transfer_node_meta(spec)
        pinned_expr = _resolve_explicit_codec_pin(raw_wc, raw_wce)
        can_had_exit = _can_compress_transfer(ck, reduction_kind, spec.out_elems, spec.wire_hadamard_legal) and ((pinned_expr is not None and any(b.is_hadamard for b in unwrap_codec_transforms(pinned_expr).ortho_bases)) or (pinned_expr is None and max_wire_kl > 0.0))
        if can_had_exit:
            for hs in candidates:
                if hs.is_fwht64 and (not hs.is_quantized or not is_forbidden_dense_int8_codec(hs.codec)) and not hs.is_radix_packed and not hs.has_outlier_split:
                    outs.append(hs)
        return tuple(dict.fromkeys(outs))
    if isinstance(op, IndexMapOp):
        return (in_state,) if spec.index_map_preserves_last_axis else (default_id_out,)
    if (isinstance(op, ScanOp) and op.is_single_step) or _is_custom_monoid_fold(op): return (default_id_out,)
    if isinstance(op, ScanOp) and not op.is_matrix_scan: return (in_state,) if (in_state.is_fwht64 and not in_state.is_quantized) else (default_id_out,)
    if isinstance(op, ContractOp):
        if _is_had_act_act_ta(op, spec.eff_weight_codec):
            return (_had_bf16_state_from_codec(spec.eff_weight_codec),)
        base_out = STD_F32_STATE if spec.out_is_f32 else STD_BF16_STATE
        nxt_wr = (int(spec.layer_idx) + 1) & 63
        had_outs = [
            s for s in candidates
            if s.is_fwht64 and s.is_bf16 and not s.has_row_scale and isinstance(s.gauge, UnitGauge)
            and not s.is_radix_packed and not s.has_outlier_split
            and (not isinstance(s.basis, Fwht64Basis) or (int(s.basis.walsh_row) & 63) in (0, nxt_wr))
        ] if spec.w_is_had else []
        mr_outs = [
            s for s in candidates
            if s.is_radix_packed and s.is_i8 and s.has_row_scale and not s.has_outlier_split
            and s.radix_pack[0] == spec.w_radix_pack[0]
            and (s.is_fwht64 if spec.w_is_had else s.is_identity_basis)
        ] if (spec.w_radix_pack[0] > 1 and not spec.out_is_f32) else []
        return tuple(dict.fromkeys([base_out, *had_outs, *mr_outs]))
    if spec.producer_supports_fused_epilogue:
        can_stream_ext = _supports_stream_ext(op)
        allow_diag = bool(spec.shared_gauge_group)
        out = [s for s in candidates if not s.is_rope and (not s.is_quantized or not is_forbidden_dense_int8_codec(s.codec) or s.is_radix_packed or s.has_outlier_split) and (isinstance(s.gauge, UnitGauge) or allow_diag) and (can_stream_ext or (not s.is_radix_packed and not s.has_outlier_split and s.q_max in (31, 127)))]
        if in_state not in out and not in_state.is_rope and (not in_state.is_quantized or not is_forbidden_dense_int8_codec(in_state.codec)) and (can_stream_ext or (not in_state.is_radix_packed and not in_state.has_outlier_split and in_state.q_max in (31, 127))): out.append(in_state)
        return tuple(out) if out else (default_id_out,)
    return tuple(dict.fromkeys([in_state, *([default_id_out] if in_state.is_identity_basis else [])]))


def _extract_dataflow_dag(ir_graph: MeshIRGraph, specs: Sequence[_NodeSpec]) -> tuple[list[int], list[_DataEdge]]:
    n = len(ir_graph.nodes)
    lw_exact: dict[str, int] = {}; lw_root: dict[str, int] = {}; edges: list[_DataEdge] = []; seen: set[tuple[int, int, str]] = set()
    adj: dict[int, list[int]] = {i: [] for i in range(n)}; indeg = [0] * n
    for idx, nd in enumerate(ir_graph.nodes):
        for inp in nd.inputs:
            if inp is None or _is_weight_value(ir_graph.values.get(inp)): continue
            src = lw_exact.get(inp, lw_root.get(ir_graph._root_buffer_name(inp)))
            if src is None or src == idx or (src, idx, inp) in seen: continue
            seen.add((src, idx, inp))
            edges.append(_DataEdge(src, idx, inp, _value_elems(ir_graph.values.get(inp)) or specs[src].out_elems))
            if idx not in adj[src]: adj[src].append(idx); indeg[idx] += 1
        for out in nd.outputs:
            if out is not None: lw_exact[out] = lw_root[ir_graph._root_buffer_name(out)] = idx
    import heapq
    q = [i for i in range(n) if indeg[i] == 0]
    heapq.heapify(q)
    topo: list[int] = []
    while q:
        u = heapq.heappop(q); topo.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0: heapq.heappush(q, v)
    if len(topo) < n:
        tset = set(topo); topo.extend(i for i in range(n) if i not in tset)
    return topo, edges


def _infer_external_value_state(val: IRValue) -> PhysicalEdgeRepr:
    if _val_is_zero(val): return STD_ZERO_STATE
    in_had = bool(val.in_hadamard_basis or val.basis.is_hadamard)
    if isinstance(ce := getattr(val, "codec_expr", None), CodecExpr) and not is_forbidden_dense_int8_codec(ce):
        if ce != ATOM_WIRE_BF16 and ce != ATOM_FP32:
            return PhysicalEdgeRepr.from_codec(ce)
    if val.mg_dtype == MG_DTYPE_I32: return STD_I32_STATE
    if val.mg_dtype == MG_DTYPE_U32: return STD_U32_STATE
    if int(val.mg_dtype) == 2: return STD_F32_STATE
    if (cd := getattr(val, "codec_descriptor", None)) is not None:
        desc_expr = cd.to_codec_expr()
        if not is_forbidden_dense_int8_codec(desc_expr) and desc_expr != ATOM_WIRE_BF16 and desc_expr != ATOM_FP32:
            return PhysicalEdgeRepr.from_codec(OrthoWrap(RAD_FWHT64_BASIS, desc_expr) if (in_had and not _weight_codec_is_hadamard(desc_expr)) else desc_expr)
    return HAD64_BF16_STATE if in_had else STD_BF16_STATE


def _spec_with_weight_codec(sp: _NodeSpec, wc: CodecExpr | None, node: NodeArch) -> _NodeSpec:
    if wc is None or (wc == sp.eff_weight_codec and sp.weight_codec == wc):
        return sp
    w_zero = _is_zero_codec_expr(wc)
    w_had = _weight_codec_is_hadamard(wc)
    w_core = wc.unwrap_transforms().core
    w_f32 = isinstance(w_core, CodecAtom) and w_core.kind is AtomKind.FP32
    w_bdom = None if w_zero else MixedTensorDomain.from_codec_expr(wc, sp.k)
    tspec_w = lower_codec_to_transducer(wc, sp.k, node, skip_fwht=w_had) if not w_zero else None
    w_osplit = int(tspec_w.k_hi) if (tspec_w is not None and ExecCodomain.I8 in tspec_w.legal_codomains and tspec_w.k_hi > 0) else 0
    mr_wc = _extract_mixed_radix_from_codec(wc) if not w_zero else None
    w_rp = (int(mr_wc.row_pack), max(2, int(mr_wc.base_a))) if (mr_wc is not None and int(mr_wc.row_pack) > 1) else (1, 1)
    w_qa = max(1, min(127, int(mr_wc.q_a_max))) if mr_wc is not None else 127
    return dc_replace(sp, w_is_had=w_had, w_is_f32=w_f32, w_is_zero=w_zero, weight_codec=wc, eff_weight_codec=wc, weight_b_domain=w_bdom, w_outlier_split_k=w_osplit, w_radix_pack=w_rp, w_q_a_max=w_qa)


def _extract_contract_telemetry(
    sp: _NodeSpec, ir_graph: MeshIRGraph,
) -> tuple[str | None, TensorMoments | None, TensorMoments | None, tuple[float, ...] | None]:
    """Extract per-op ``(w_edge, act_moments, weight_moments, channel_energies)`` from graph metadata/values."""
    w_edge = next(
        (inp for inp in (sp.ir_node.inputs[1:] if sp.ir_node is not None else ()) if inp is not None and _is_weight_value(ir_graph.values.get(inp))),
        None,
    )
    a_edge = sp.ir_node.inputs[0] if (sp.ir_node is not None and sp.ir_node.inputs) else None
    md = ir_graph.metadata if isinstance(ir_graph.metadata, Mapping) else {}
    tm_w_raw = md.get("weight_moments")
    tm_a_raw = md.get("activation_moments")
    ce_raw = md.get("channel_energies")
    tm_w_map: Mapping[Any, Any] = tm_w_raw if isinstance(tm_w_raw, Mapping) else {}
    tm_a_map: Mapping[Any, Any] = tm_a_raw if isinstance(tm_a_raw, Mapping) else {}
    ce_map: Mapping[Any, Any] = ce_raw if isinstance(ce_raw, Mapping) else {}
    tm_w = tm_w_map.get(w_edge) or tm_w_map.get(sp.node_id)
    if not isinstance(tm_w, TensorMoments):
        wv = ir_graph.values.get(w_edge) if w_edge is not None else None
        tm_w = getattr(wv, "tensor_moments", None) if wv is not None else None
    tm_a = tm_a_map.get(a_edge) or tm_a_map.get(sp.node_id)
    if not isinstance(tm_a, TensorMoments):
        av = ir_graph.values.get(a_edge) if a_edge is not None else None
        tm_a = getattr(av, "tensor_moments", None) if av is not None else None
    raw_ce = ce_map.get(w_edge) or ce_map.get(sp.node_id) or (sp.ir_node.attrs.channel_energies if sp.ir_node is not None else None)
    ch_e = tuple(float(v) for v in raw_ce) if isinstance(raw_ce, (list, tuple)) and len(raw_ce) == sp.k else None
    return (
        w_edge,
        tm_a if isinstance(tm_a, TensorMoments) else None,
        tm_w if isinstance(tm_w, TensorMoments) else None,
        ch_e,
    )


def _compute_jacobian_contract_allocations(
    specs: Sequence[_NodeSpec],
    ir_graph: MeshIRGraph,
    node: NodeArch,
    *,
    error_budget: ErrorBudget | None,
    edge_codec_constraints: Mapping[str, Sequence[CodecExpr]] | None,
) -> tuple[dict[int, float], dict[int, CodecExpr]]:
    """Jacobian sensitivities seed the search without partitioning its feasible set."""
    contracts = [sp for sp in specs if isinstance(sp.op, ContractOp) and not sp.w_is_zero]
    if not contracts:
        return {}, {}
    from .codec_algebra import NoFeasiblePlanError
    from .codec_optimizer import LayerCodecSpec, compute_depthwise_sensitivity, optimize_network_codecs
    md = ir_graph.metadata if isinstance(ir_graph.metadata, Mapping) else {}
    raw_specs: list[LayerCodecSpec] = []
    idx_by_name: dict[str, int] = {}
    for pos_i, sp in enumerate(contracts):
        _we, tm_a, tm_w, ch_e = _extract_contract_telemetry(sp, ir_graph)
        l_idx = int(sp.layer_idx) if int(sp.layer_idx) >= 0 else pos_i
        ch_norms = tuple(math.sqrt(max(0.0, float(v))) for v in ch_e) if ch_e is not None else None
        raw_specs.append(
            LayerCodecSpec(
                name=sp.node_id, layer_idx=l_idx, m=max(1, sp.m), n=max(1, sp.n), k=max(1, sp.k),
                channel_norms=ch_norms, tensor_moments=tm_w, act_moments=tm_a,
            )
        )
        idx_by_name[sp.node_id] = sp.idx
    weighted = compute_depthwise_sensitivity(
        raw_specs,
        layer_scalars=md.get("layer_scalars"),
        branch_gains=md.get("branch_gains"),
        empirical_sensitivities=md.get("empirical_sensitivities"),
    )
    sens_by_idx: dict[int, float] = {idx_by_name[ls.name]: max(1e-3, float(ls.fisher_sensitivity)) for ls in weighted}
    net_seeds: dict[int, CodecExpr] = {}
    if error_budget is not None and error_budget.min_witness_tier is not WitnessTier.EXACT:
        # Seed network-wide Jacobian-optimal discrete Pareto allocation for multi-layer unpinned graphs.
        unpinned_ws = [
            ls for ls in weighted
            if ls.k >= 64 and (ls.k % 64) == 0
            and not isinstance(specs[idx_by_name[ls.name]].weight_codec, CodecExpr)
            and not (
                edge_codec_constraints
                and (ir_nd := specs[idx_by_name[ls.name]].ir_node) is not None
                and any(inp in edge_codec_constraints for inp in ir_nd.inputs[1:] if inp is not None)
            )
        ]
        if len(unpinned_ws) > 1 and float(error_budget.max_total_kl) > 0.0:
            try:
                net_plan = optimize_network_codecs(
                    unpinned_ws, target=node, max_avg_bpe=None, max_total_kl=float(error_budget.max_total_kl),
                    temperature=float(error_budget.temperature),
                )
            except NoFeasiblePlanError:
                net_plan = None
            if net_plan is not None and net_plan.feasible:
                for asgn in net_plan.assignments:
                    if asgn.name in idx_by_name:
                        net_seeds[idx_by_name[asgn.name]] = asgn.expr
    return sens_by_idx, net_seeds


def _nax_contraction_moments(sp: _NodeSpec, graph: MeshIRGraph, node: NodeArch) -> TensorMoments | None:
    if not node.supports_isa(LoweringISA.APPLE_NAX) or not isinstance(sp.op, ContractOp):
        return None
    by_op = graph.metadata.get("contraction_moments")
    moments = by_op.get(sp.node_id) if isinstance(by_op, Mapping) else None
    if isinstance(moments, TensorMoments) and (moments.measured_contraction_mse or moments.deferred_contraction_mse):
        return moments
    return None


@dataclass(frozen=True)
class ActivationWaterfilling:
    node_arch: NodeArch
    m: int
    n: int
    align_k: int
    depth_L: int
    target_kl: float
    temperature: float

    @classmethod
    def standalone(cls, graph: SolvedTileGraph, node: NodeArch) -> ActivationWaterfilling:
        """Compatibility query for an explicitly requested free-standing encoder."""
        programs = [op.tile_program for op in graph.ops if op.tile_program is not None]
        return cls(node, max(1, max((p.m for p in programs), default=8)),
                   max(64, max((p.n for p in programs), default=4096)), 64, max(1, len(graph.ops)),
                   graph.error_budget.max_total_kl, graph.error_budget.temperature)

    def solve(self) -> WaterfillingBreakpointTable:
        return synthesize_waterfilling_breakpoint_table(
            node_arch=self.node_arch, m=self.m, n=self.n, align_k=self.align_k,
            depth_L=self.depth_L, target_kl=self.target_kl, temperature=self.temperature,
        )



_unmeasured_pairs = air_cache(16, 0)(solve_operand_tuple_dp)
_unmeasured_codecs = air_cache(16, 0)(solve_compositional_codec_dp)


def _weight_codec_candidates_for_node(
    sp: _NodeSpec, ir_graph: MeshIRGraph, node: NodeArch, *,
    error_budget: ErrorBudget | None,
    edge_codec_constraints: Mapping[str, Sequence[CodecExpr]] | None,
    n_contracts: int,
    hessian_trace: float = 1.0,
    net_seed_codec: CodecExpr | None = None,
    output_codec: CodecExpr | None = None,
) -> tuple[tuple[CodecExpr | None, ...], tuple[CodecExpr, ...]]:
    if not isinstance(sp.op, ContractOp) or sp.w_is_zero:
        return (sp.eff_weight_codec,), ()
    w_edge, tm_a, tm_w, ch_e = _extract_contract_telemetry(sp, ir_graph)
    if w_edge is None and edge_codec_constraints:
        w_edge = next((inp for inp in (sp.ir_node.inputs[1:] if sp.ir_node is not None else ()) if inp is not None and inp in edge_codec_constraints), None)
    if edge_codec_constraints and w_edge is not None and w_edge in edge_codec_constraints:
        cset = tuple(dict.fromkeys(edge_codec_constraints[w_edge]))
        if cset:
            return cset, ()
    if isinstance(sp.weight_codec, CodecExpr):
        return (sp.eff_weight_codec,), ()
    if error_budget is None or error_budget.min_witness_tier is WitnessTier.EXACT:
        return (sp.eff_weight_codec,), ()
    max_rmse_op, max_kl_op = error_budget.max_rel_rmse, error_budget.max_total_kl
    if (moments := _nax_contraction_moments(sp, ir_graph, node)) is not None:
        pts = solve_compositional_codec_dp(
            node, tensor_moments=moments, m=sp.m, n=sp.n, k=sp.k,
            pareto_axes=("time", "bpe", "error") if n_contracts > 1 or len(ir_graph.nodes) > 1 else ("time", "bpe"),
            max_rel_rmse=max_rmse_op, max_kl=max_kl_op / hessian_trace, output_codec=output_codec or (ATOM_FP32 if sp.out_is_f32 else None),
            temperature=error_budget.temperature,
        )
        # The GPU frontier cannot dominate a different engine's schedule.
        options = dict.fromkeys(pt.expr for pt in pts)
        if any(node.engine_spec(e) for e in ("ane", "sme2")):
            for codec, _ in (*moments.measured_contraction_mse, *moments.deferred_contraction_mse):
                if isinstance(codec, CodecAtom) and (codec.kind == AtomKind.BF16 or
                        (codec.kind == AtomKind.INT8 and codec.scale_fmt == ScaleFmt.PER_ROW_FP32)):
                    options[codec] = None
        return tuple(options), ()
    if error_budget.max_rel_rmse <= 0.0 or sp.k < 64 or (sp.k % 64) != 0:
        return (sp.eff_weight_codec,), ()
    min_snr_op = -20.0 * math.log10(max(1e-12, max_rmse_op))
    # Joint bilinear (A ⊗ W) operand-tuple DP (invokes _solve_joint_bilinear_blocksplit when channel_energies is present).
    unmeasured = tm_a is None and tm_w is None and ch_e is None
    solve_pairs = _unmeasured_pairs if unmeasured else solve_operand_tuple_dp
    solve_codecs = _unmeasured_codecs if unmeasured else solve_compositional_codec_dp
    pair_choices = solve_pairs(
        node, m=sp.m, n=sp.n, k=sp.k, max_kl=max_kl_op,
        tensor_moments_a=tm_a, tensor_moments_w=tm_w, channel_energies=ch_e,
        depth_L=max(1, n_contracts), temperature=float(error_budget.temperature),
    )
    pts = solve_codecs(
        node, channel_energies=ch_e, tensor_moments=tm_w, m=sp.m, n=sp.n, k=sp.k,
        depth_L=max(1, n_contracts), depth_idx=sp.layer_idx, temperature=float(error_budget.temperature),
    )
    feas = [
        pt for pt in pts
        if float(pt.snr_db) >= min_snr_op - 1e-9
    ]
    feas.sort(key=lambda pt: (float(pt.time_us), float(pt.bpe), -float(pt.snr_db)))
    base_lossless: CodecExpr = ATOM_FP32 if sp.w_is_f32 else ATOM_WIRE_BF16
    weights = {} if net_seed_codec is None else {net_seed_codec: None}
    activations = {}
    for pc in pair_choices:
        if float(pc.coupled_snr_db) >= min_snr_op - 1e-9:
            weights[pc.weight_codec] = None
            if not is_forbidden_dense_int8_codec(pc.act_codec):
                activations[pc.act_codec] = None
    weights.update(dict.fromkeys(pt.expr for pt in feas))
    weights[base_lossless] = None
    return tuple(weights), tuple(activations)


def _select_allocation(dp_state, backptrs, topo, ir_graph, domains):
    """Select a terminal witness once, then bind the priced tiles along its path."""
    def objective(key):
        elapsed, work = dp_state[key][:2]
        return (elapsed, key[-2], work) if len(topo) == 1 else (elapsed, work, key[-2])

    cur_k = min(dp_state, key=objective)
    allocated_error = cur_k[-1]
    policies = []
    seam_savings = 0.0
    ch_idx, ep_idx = {}, {}
    for step in range(len(topo) - 1, -1, -1):
        u = topo[step]
        cur_k, index, saved, fused, start, end = backptrs[step][cur_k]
        nd = ir_graph.nodes[u]
        seam_savings += saved
        option = domains[u][index]
        ch = option.choice
        ep_idx[u] = option.epilogue_us
        activation = dc_replace(ch.activation, fused_us=fused) if fused is not None else ch.activation
        selected = dc_replace(ch, tile_program=dc_replace(ch.tile_program, selected_plan=ch.plan),
                              activation=activation)
        options = (*domains[u][:index], dc_replace(option, choice=selected), *domains[u][index + 1:])
        policy = AllocationPolicy(tuple(x for x in nd.inputs if x is not None),
                                  tuple(x for x in nd.outputs if x is not None), options, index, start, end)
        policies.append(policy)
        ch_idx[u] = policy.decision.choice
    return ch_idx, ep_idx, tuple(reversed(policies)), allocated_error, seam_savings


def solve_graph_lowering_plan(
    ir_graph: MeshIRGraph, node: NodeArch, *, candidate_states: Sequence[PhysicalEdgeRepr] | None = None,
    output_names: Sequence[str] | None = None,
    retained_edge_names: Sequence[str] = (),
    pinned_edge_states: Mapping[str, PhysicalEdgeRepr] | None = None, cluster: ClusterGraph | None = None,
    dma_caps: DmaDriverCaps | None = None, fabric: Any = None, transport_profile: TransportProfile | None = None,
    error_budget: ErrorBudget | None = None,
    edge_codec_constraints: Mapping[str, Sequence[CodecExpr]] | None = None,
    memory_budget_bytes: int | None = None, max_weight_bpe: float | None = None,
) -> GraphLoweringPlan:
    """Minimize makespan under error and storage bounds, breaking single-op ties by rate."""
    if not ir_graph.nodes: return GraphLoweringPlan(node.sku_id, {}, (), 0.0, 0, 0.0)
    cands = list(dict.fromkeys(candidate_states)) if candidate_states is not None else list(default_candidate_states_for_node(node))
    if candidate_states is None and STD_F32_STATE not in cands and (any(int(v.mg_dtype) == 2 for v in ir_graph.values.values()) or any(int(nd.mg_dtype) == 2 for nd in ir_graph.nodes)): cands.append(STD_F32_STATE)
    specs = _infer_specs_for_graph(ir_graph)
    n_contracts = sum(1 for sp in specs if isinstance(sp.op, ContractOp))
    sensitivity, net_seeds = _compute_jacobian_contract_allocations(
        specs, ir_graph, node, error_budget=error_budget, edge_codec_constraints=edge_codec_constraints,
    )
    traces = ir_graph.metadata.get("hessian_traces") or {}
    curvature = {}
    for sp in specs:
        nd = ir_graph.nodes[sp.idx]
        names = (sp.node_id, *nd.outputs, *nd.inputs[1:])
        trace = next((traces[name] for name in names if name in traces), sensitivity.get(sp.idx, 1.0)**2)
        curvature[sp.idx] = max(1e-6, float(trace))
    w_cands_by_node: dict[int, tuple[CodecExpr | None, ...]] = {}
    paired_acts_by_node: dict[int, tuple[CodecExpr, ...]] = {}
    for sp in specs:
        output_codec = next((
            st.codec for out in ir_graph.nodes[sp.idx].outputs
            if (st := (pinned_edge_states or {}).get(out)) is not None
            and st.is_identity_basis and (st.is_f32 or st.is_bf16)
        ), None)
        wc_t, act_t = _weight_codec_candidates_for_node(
            sp, ir_graph, node, error_budget=error_budget, edge_codec_constraints=edge_codec_constraints,
            n_contracts=n_contracts,
            hessian_trace=curvature[sp.idx], net_seed_codec=net_seeds.get(sp.idx), output_codec=output_codec,
        )
        w_cands_by_node[sp.idx] = wc_t
        paired_acts_by_node[sp.idx] = act_t
    for sp in specs:
        for a_expr in paired_acts_by_node.get(sp.idx, ()):
            a_st = PhysicalEdgeRepr.from_codec(a_expr)
            if a_st != STD_ZERO_STATE and a_st not in cands:
                cands.append(a_st)
        for wc_cand in w_cands_by_node[sp.idx]:
            sp_w = _spec_with_weight_codec(sp, wc_cand, node)
            if isinstance(wc_cand, CodecExpr):
                ts_oz = lower_codec_to_transducer(wc_cand, sp.k, node, skip_fwht=sp_w.w_is_had)
                if isinstance(ts_oz.ozaki_spec, OzakiCrtCode):
                    oz_act_c: CodecExpr = OrthoWrap(RAD_FWHT64_BASIS, ts_oz.ozaki_spec) if sp_w.w_is_had else ts_oz.ozaki_spec
                    oz_st = PhysicalEdgeRepr.from_codec(oz_act_c, row_scaled=True, hi_k=sp_w.w_outlier_split_k)
                    if oz_st not in cands:
                        cands.append(oz_st)
                # Dynamic K-aligned BlockSplitSum activation states competing on the Viterbi Pareto frontier (03 L37).
                wc_unw = wc_cand.unwrap_transforms()
                if isinstance(wc_unw.core, BlockSplitSum) and resolve_k_axis_block_split_strata(wc_cand, sp.k) is not None:
                    active_ws = [st for st in wc_unw.core.strata if int(st.width) > 0]
                    if len(active_ws) > 1:
                        act_strata = tuple(active_ws)
                        bs_act_c: CodecExpr = BlockSplitSum(act_strata, perm_indices=wc_unw.core.perm_indices, k_total=wc_unw.core.k_total)
                        if sp_w.w_is_had:
                            bs_act_c = OrthoWrap(RAD_FWHT64_BASIS, bs_act_c)
                        has_mr_or_hi = (sp_w.w_q_a_max < 127) or (sp_w.w_outlier_split_k > 0) or (sp_w.w_radix_pack != (1, 1))
                        bs_act_st = PhysicalEdgeRepr.from_codec(
                            bs_act_c,
                            row_scaled=True if has_mr_or_hi else None,
                            radix_pack=sp_w.w_radix_pack,
                            q_max=(sp_w.w_q_a_max if sp_w.w_q_a_max < 127 else None),
                            hi_k=sp_w.w_outlier_split_k,
                        )
                        if bs_act_st not in cands:
                            cands.append(bs_act_st)
                # Dynamic dense/heterogeneous MixedRadixPack activation states (03 L37).
                if isinstance(wc_unw.core, MixedRadixPack):
                    mr_act_c: CodecExpr = OrthoWrap(RAD_FWHT64_BASIS, wc_unw.core) if sp_w.w_is_had else wc_unw.core
                    mr_act_st = PhysicalEdgeRepr.from_codec(
                        mr_act_c, row_scaled=True,
                        radix_pack=(max(1, int(wc_unw.core.row_pack)), max(2, int(wc_unw.core.base_a))) if int(wc_unw.core.row_pack) > 1 else (1, 1),
                        q_max=max(1, min(127, int(wc_unw.core.q_a_max))),
                    )
                    if mr_act_st not in cands:
                        cands.append(mr_act_st)
            if sp_w.w_is_had and candidate_states is None and isinstance(sp.op, ContractOp):
                wr_l = int(sp.layer_idx) & 63
                if wr_l > 0:
                    ant_b_l = antithetic_fwht64_basis(wr_l)
                    ant_bf16 = PhysicalEdgeRepr.from_codec(OrthoWrap(ant_b_l, ATOM_WIRE_BF16))
                    if ant_bf16 not in cands:
                        cands.append(ant_bf16)
                    if node.supports_mma(HwOperand.I8):
                        ant_i6 = PhysicalEdgeRepr.from_codec(OrthoWrap(ant_b_l, ATOM_INT6), row_scaled=True, q_max=31)
                        if ant_i6 not in cands:
                            cands.append(ant_i6)
            if sp_w.w_outlier_split_k > 0:
                for os_atom, os_qm in ((ATOM_INT8, 127), (ATOM_INT6, 31)):
                    os_base = OrthoWrap(RAD_FWHT64_BASIS, os_atom) if sp_w.w_is_had else os_atom
                    if (os_st := PhysicalEdgeRepr.from_codec(os_base, row_scaled=True, q_max=os_qm, hi_k=sp_w.w_outlier_split_k)) not in cands:
                        cands.append(os_st)
            if sp_w.w_radix_pack != (1, 1):
                rp_base = OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT8) if sp_w.w_is_had else ATOM_INT8
                if (rp_st := PhysicalEdgeRepr.from_codec(rp_base, radix_pack=sp_w.w_radix_pack, q_max=sp_w.w_q_a_max, hi_k=sp_w.w_outlier_split_k)) not in cands:
                    cands.append(rp_st)
            if sp_w.w_radix_pack == (1, 1) and sp_w.w_q_a_max < 127:
                qa_base = OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT6) if sp_w.w_is_had else ATOM_INT6
                if (qa_st := PhysicalEdgeRepr.from_codec(qa_base, row_scaled=True, q_max=sp_w.w_q_a_max, hi_k=sp_w.w_outlier_split_k)) not in cands:
                    cands.append(qa_st)
    if pinned_edge_states: cands.extend(s for s in pinned_edge_states.values() if s != STD_ZERO_STATE and s not in cands)
    cand_tuple = tuple(cands) or (STD_BF16_STATE,)
    topo, edges = _extract_dataflow_dag(ir_graph, specs)
    pos_topo = {u: p for p, u in enumerate(topo)}
    in_by_dst: dict[int, list[_DataEdge]] = {i: [] for i in range(len(specs))}
    out_by_src: dict[int, list[_DataEdge]] = {i: [] for i in range(len(specs))}
    for e in edges: in_by_dst[e.dst_idx].append(e); out_by_src[e.src_idx].append(e)
    last_cons = {u: max((pos_topo[e.dst_idx] for e in out_by_src[u]), default=-1) for u in range(len(specs))}
    ec_g, ef_g, etp_g, elink = cluster or ir_graph.metadata.get("cluster_graph"), fabric or ir_graph.metadata.get("resolved_fabric"), transport_profile or ir_graph.metadata.get("transport_profile"), ir_graph.metadata.get("link_gbs")
    edma = dma_caps or (DmaDriverCaps.from_transport_profile(etp_g) if etp_g is not None else getattr(ef_g, "dma_caps", None))
    pcache: dict[tuple[Any, ...], TileMonoidProgram] = {}
    external_names = {}
    ext_in_map, ext_out_map, out_set = {}, {}, (set(output_names) if output_names is not None else None)
    for i, nd in enumerate(ir_graph.nodes):
        if not in_by_dst[i]:
            op_i = specs[i].op
            is_aff_i = isinstance(op_i, ScanOp) and not op_i.is_matrix_scan and not op_i.is_single_step
            cval = _c2_data_input(nd, ir_graph.values) if is_aff_i else next((ir_graph.values[nm] for nm in nd.inputs if nm is not None and nm in ir_graph.values and not _is_weight_value(ir_graph.values[nm]) and int(ir_graph.values[nm].mg_dtype) not in (3, 4)), None)
            if cval is not None and not _is_weight_value(cval) and int(cval.mg_dtype) not in (3, 4):
                external_names[i] = cval.name
                ext_in_map[i] = (pinned_edge_states[cval.name] if (pinned_edge_states and cval.name in pinned_edge_states) else _infer_external_value_state(cval), _value_elems(cval) or specs[i].out_elems)
        if any(o is not None and o in out_set for o in nd.outputs) if out_set is not None else not out_by_src[i]:
            if (ov := next((ir_graph.values[o] for o in nd.outputs if o is not None and o in ir_graph.values and (out_set is None or o in out_set) and int(ir_graph.values[o].mg_dtype) not in (3, 4)), None)) is not None:
                ext_out_map[i] = (pinned_edge_states[ov.name] if (pinned_edge_states and ov.name in pinned_edge_states) else _infer_external_value_state(ov), _value_elems(ov) or specs[i].out_elems)
    node_opts: dict[int, list[tuple[OpNodeLoweringChoice, float]]] = {}
    def _downstream_chain(u_idx: int) -> tuple[tuple[TileOp, str], ...]:
        ch_list: list[tuple[TileOp, str]] = []; cur_i = u_idx
        while True:
            outs_i = out_by_src.get(cur_i)
            if not outs_i or len(outs_i) != 1: break
            nxt = outs_i[0].dst_idx; nsp = specs[nxt]
            ch_list.append((nsp.op, nsp.monoid_kind or MonoidKind.SUM)); cur_i = nxt
        return tuple(ch_list)
    for u in reversed(topo):
        sp, nd, p_in, p_out = specs[u], ir_graph.nodes[u], None, None
        u_chain = _downstream_chain(u) if isinstance(sp.op, TransferOp) else ()
        if pinned_edge_states:
            p_in_vals = [pinned_edge_states[nm] for nm in nd.inputs if nm is not None and nm in pinned_edge_states and not _is_weight_value(ir_graph.values.get(nm))]
            p_in = p_in_vals[0] if p_in_vals else None
            p_out_vals = [(nm, pinned_edge_states[nm]) for nm in nd.outputs if nm is not None and nm in pinned_edge_states and pinned_edge_states[nm] != STD_ZERO_STATE]
            uniq_p_out = list(dict.fromkeys(st for _, st in p_out_vals))
            if len(uniq_p_out) > 1:
                raise ValueError(f"Conflicting pinned_edge_states on outputs of node {sp.node_id!r}: " + ", ".join(f"{nm}={st.pretty()}" for nm, st in p_out_vals))
            p_out = uniq_p_out[0] if uniq_p_out else None
            if isinstance(sp.op, TransferOp) and p_in is not None and p_out is not None and p_in != STD_ZERO_STATE and p_in != p_out and not (p_in.is_bf16 and p_out.is_fwht64 and (p_out.is_i8 or p_out.is_bf16)):
                raise ValueError(f"Conflicting pinned_edge_states on transfer node {sp.node_id!r}: input={p_in.pretty()} != output={p_out.pretty()}")
        # Propagate compatible consumer demands before pricing producer tiles.
        demands = {}
        if p_out is None and sp.producer_supports_fused_epilogue and (
                len(out_by_src[u]) == 1 or sp.shared_gauge_group):
            for edge in out_by_src[u]:
                for consumer, _ in node_opts[edge.dst_idx]:
                    if not consumer.input_state.is_rope:
                        demands[consumer.input_state] = None
        # A stream alternative must beat the incumbent even if the alternative
        # makes every outgoing conversion free. Bound the incumbent by the most
        # expensive reachable conversion per use, including the external output.
        def boundary_ceiling(state):
            cost = 0.0
            if u in ext_out_map:
                dst, count = ext_out_map[u]
                cost += estimate_seam_transition_us(state, dst, count, node)[0]
            for edge in out_by_src[u]:
                consumers = node_opts[edge.dst_idx]
                if any(isa_engine_id(c.isa) != "gpu" or isinstance(specs[edge.dst_idx].op, TransferOp)
                       for c, _ in consumers):
                    return math.inf
                cost += max(estimate_seam_transition_us(state, dst, edge.num_elems, node)[0]
                            for dst in {c.input_state for c, _ in consumers})
            return cost

        ceilings = {}
        opts_u: list[tuple[OpNodeLoweringChoice, float]] = []
        budget_active_u = (error_budget is not None and isinstance(sp.op, ContractOp))
        max_rmse_u = float(error_budget.max_rel_rmse) if (budget_active_u and error_budget is not None) else float("inf")
        _we_u, tm_a_u, tm_w_u, ch_e_u = _extract_contract_telemetry(sp, ir_graph) if budget_active_u else (None, None, None, None)
        joint_moments = _nax_contraction_moments(sp, ir_graph, node) if budget_active_u else None
        row_supports = {}
        input_pools: dict[bool, list[PhysicalEdgeRepr]] = {}
        # Activation-activation contractions share the selected input state.
        # Keep the codomain tied through pricing, error accounting and binding.
        shared_rhs = (isinstance(sp.op, ContractOp) and sp.op.trans_a and not sp.op.trans_b
                      and sp.weight_codec is None and not sp.w_is_zero and sp.ir_node is not None
                      and len(sp.ir_node.inputs) > 1
                      and not _is_weight_value(ir_graph.values.get(sp.ir_node.inputs[1]))
                      and not (edge_codec_constraints or {}).get(sp.ir_node.inputs[1]))
        weight_options = w_cands_by_node[u]
        if shared_rhs:
            pool = _op_input_pool(sp, cand_tuple, p_in)
            paired = _node_legal_input_states(sp, pool, node, pinned_in=p_in)
            weight_options = tuple(dict.fromkeys([*weight_options, *(st.codec for st in paired)]))
        for wc_cand in weight_options:
            if joint_moments and wc_cand is not None and wc_cand in joint_moments.unrepresentable_scale_codecs:
                if len(weight_options) == 1:
                    raise ValueError(f"Unrepresentable block scales for {sp.node_id}:{wc_cand.label()} on calibration operands")
                continue
            sp_w = _spec_with_weight_codec(sp, wc_cand, node)
            try:
                needs_f32 = sp_w.in_is_f32 or sp_w.w_is_f32
                if needs_f32 not in input_pools:
                    input_pools[needs_f32] = _op_input_pool(sp_w, cand_tuple, p_in)
                in_sts = _node_legal_input_states(sp_w, input_pools[needs_f32], node, pinned_in=p_in)
                if shared_rhs:
                    in_sts = [st for st in in_sts if st.codec == wc_cand]
            except BasisGaugeTypeError:
                if len(weight_options) > 1:
                    continue
                raise
            if joint_moments is not None and wc_cand is not None and joint_moments.covers_contraction(wc_cand):
                for s_in in in_sts:
                    dense = (s_in.is_f32 if sp.in_is_f32 else s_in.is_bf16) and (
                        s_in.is_fwht64 if wc_cand.has_hadamard_basis else s_in.is_identity_basis
                    )
                    matching_encoding = s_in.codec == wc_cand and s_in.is_identity_basis
                    if not (dense or matching_encoding):
                        continue
                    for s_out in _feasible_output_states(sp_w, s_in, cand_tuple, pinned_out=p_out):
                        if not s_out.is_identity_basis or not (s_out.is_bf16 or s_out.is_f32):
                            continue
                        choices = _evaluate_node_choices(
                            sp_w, s_in, s_out, node, pcache, cluster=ec_g, fabric=ef_g, dma_caps=edma,
                            transport_profile=etp_g, link_bw_hint_gbs=elink, op_chain=u_chain,
                        )
                        for choice, ep in choices:
                            if choice.isa in (LoweringISA.APPLE_ANE, LoweringISA.APPLE_SME2):
                                if joint_moments.coprocessor_mse is None:
                                    raise ValueError(f"Missing {choice.isa} calibration for {sp.node_id}")
                                mse = joint_moments.coprocessor_mse(choice.isa, choice.plan.exec_codomain, s_out.codec)
                            else:
                                mse = evaluate_operator_moments(wc_cand, tensor_moments=joint_moments,
                                                                k_dim=sp.k, output_codec=s_out.codec).rel_mse()
                            if not math.isfinite(mse):
                                continue
                            variants = [(choice, mse)]
                            if (choice.plan.exec_mode == ExecutionMode.PER_STRATUM_NAX and sp.weight_codec is None
                                    and wc_cand != ATOM_ZERO and joint_moments.row_omission_bounds):
                                kl_scale = calibrate_kl_from_mse(1.0, temperature=error_budget.temperature,
                                                                 hessian_trace=curvature[sp.idx])
                                limit = min(max_rmse_u**2, error_budget.max_total_kl / kl_scale)
                                if mse not in row_supports:
                                    row_supports[mse] = joint_moments.row_support_within(mse, limit)
                                support, compact_mse = row_supports[mse]
                                if support is not None:
                                    variants.append((dc_replace(choice, output_row_support=support), compact_mse))
                            for variant, mse in variants:
                                kl = calibrate_kl_from_mse(mse, temperature=error_budget.temperature,
                                                           hessian_trace=curvature[sp.idx])
                                if mse > max_rmse_u ** 2 or kl > error_budget.max_total_kl:
                                    continue
                                pair = choice.bilinear_pair or evaluate_bilinear_pair(
                                    s_in.codec, wc_cand, node_arch=node, m=sp.m, n=sp.n, k=sp.k)
                                bpair = dc_replace(pair, coupled_mse=mse, coupled_snr_db=-10*math.log10(max(mse, 1e-30)),
                                                   coupled_kl=kl, measured_contraction=True, hessian_trace=curvature[sp.idx])
                                opts_u.append((dc_replace(variant, bilinear_pair=bpair), ep))
                continue
            w_rmse = 0.0
            activation_codec = None
            if budget_active_u and isinstance(wc_cand, CodecExpr) and node.supports_isa(LoweringISA.APPLE_NAX):
                ts = lower_codec_to_transducer(wc_cand, sp.k, node, skip_fwht=sp_w.w_is_had)
                if ts.needs_stratum_encoder(sp_w.out_is_f32) and _staged_weight_gather(ts, node) is None:
                    activation_codec = wc_cand
            if budget_active_u and isinstance(wc_cand, CodecExpr):
                wm_u = evaluate_operator_moments(wc_cand, channel_energies=ch_e_u, tensor_moments=tm_w_u)
                w_rmse = math.sqrt(wm_u.rel_mse())
            for s_in in in_sts:
                if budget_active_u:
                    act_codec = activation_codec if activation_codec is not None else s_in.codec
                    am_u = evaluate_operator_moments(act_codec, channel_energies=ch_e_u, tensor_moments=tm_a_u)
                    a_rmse = math.sqrt(am_u.rel_mse())
                    if (a_rmse + w_rmse) > max_rmse_u + 1e-12:
                        continue
                outputs = _feasible_output_states(sp_w, s_in, cand_tuple, pinned_out=p_out)
                if demands and STD_BF16_STATE in outputs:
                    outputs = tuple(dict.fromkeys((*outputs, *demands)))
                for s_out in outputs:
                    incumbent = math.inf
                    if isinstance(sp_w.op, Stream2COp):
                        incumbent = ceilings.get(s_in, math.inf)
                        if not in_by_dst[u] and u in ext_in_map:
                            incumbent = min(incumbent, ceilings.get(ext_in_map[u][0], math.inf))
                    options = _evaluate_node_choices(
                        sp_w, s_in, s_out, node, pcache, incumbent_us=incumbent,
                        cluster=ec_g, fabric=ef_g, dma_caps=edma, transport_profile=etp_g,
                        link_bw_hint_gbs=elink, op_chain=u_chain,
                    )
                    if options and isinstance(sp_w.op, Stream2COp):
                        bound = min(c.node_est_us for c, _ in options) + boundary_ceiling(s_out)
                        ceilings[s_in] = min(ceilings.get(s_in, math.inf), bound)
                    opts_u.extend(options)
        # The tile frontier remains on the program. Only distinct scheduling
        # interfaces need separate DP transitions. Strip overlap observes bm.
        strips = any(isinstance(specs[e.dst_idx].op, TransferOp) for e in out_by_src[u])
        interfaces = {}
        for choice, ep in opts_u:
            tile = choice.plan
            interface = (choice.input_state, choice.output_state, choice.weight_codec,
                         choice.output_row_support, choice.bilinear_pair.coupled_mse if choice.bilinear_pair else None,
                         choice.isa, choice.wire_codec, tile.exec_mode,
                         tile.exec_codomain, tile.split_factor, (tile.bm, tile.bn) if strips else None)
            if interface not in interfaces or choice.node_est_us < interfaces[interface][0].node_est_us:
                interfaces[interface] = choice, ep
        node_opts[u] = list(interfaces.values())
        if not node_opts[u]:
            raise ValueError(f"No feasible lowering option for node {sp.node_id!r} ({sp.op_kind}) on {node.sku_id!r}")
    SourceRef = tuple[str, int | None]
    SeamKey = tuple[SourceRef, PhysicalEdgeRepr, CodecTransducerSpec, int, tuple[int, int, int]]
    Conversion = tuple[str, PhysicalEdgeRepr, bool]
    LiveEdge = tuple[int, PhysicalEdgeRepr, str, OutputRowSupport | None]
    FrontierKey = tuple[tuple[LiveEdge, ...], frozenset[SeamKey | Conversion],
                        tuple[tuple[int, int], ...], tuple, float, ErrorCertificate]
    identity = ErrorCertificate.identity()
    reps = ir_graph.metadata.get("coded_edge_reps") or {}
    traces = ir_graph.metadata.get("hessian_traces") or {}
    weight_errors = {}
    def allocation_option(u: int, ch: OpNodeLoweringChoice, ep: float) -> AllocationOption:
        pair = ch.bilinear_pair
        if pair and pair.measured_contraction:
            return AllocationOption(ch, _pair_error(ch.node_id, pair), ep)
        wc = ch.weight_codec
        sp = specs[u]
        if (error_budget is None or not isinstance(sp.op, ContractOp) or sp.weight_codec is not None
                or not isinstance(wc, CodecExpr)):
            return AllocationOption(ch, identity, ep)
        name = next((x for x in ir_graph.nodes[u].inputs[1:] if x and _is_weight_value(ir_graph.values.get(x))),
                    f"{ch.node_id}:weight")
        key = (name, wc)
        if key not in weight_errors:
            trace = traces.get(name, sensitivity.get(u, 1.0) ** 2)
            weight_errors[key] = _codec_error(name, wc, error_budget.temperature, reps.get(name), trace)
        return AllocationOption(ch, weight_errors[key], ep)
    domains = {u: tuple(allocation_option(u, ch, ep) for ch, ep in opts) for u, opts in node_opts.items()}
    FrontierCost = tuple[float, float, dict[str, float], dict[int, tuple[float, float, int, int]]]
    Backpointer = tuple[FrontierKey, int, float, float | None, float, float]
    nax_keys: dict[tuple[int, int], tuple[SeamKey, float]] = {}
    last_seam_use: dict[SeamKey | Conversion, int] = {}
    shared_sources = set()
    remat = {u: nd.attrs.ad_phase == ADPhase.REMATERIALIZE
             for u, nd in enumerate(ir_graph.nodes)}
    fuseable: dict[int, int] = {}
    mutation_positions = tuple(pos_topo[i] for i, nd in enumerate(ir_graph.nodes) if nd.effects.mutates)
    uses: dict[str, int] = {}
    for nd in ir_graph.nodes:
        for name in nd.inputs:
            if name is not None:
                uses[name] = uses.get(name, 0) + 1
    for (name, _), err in weight_errors.items():
        if uses.get(name, 0) > 1:
            shared_sources.update(err.sources)
    retained = set(retained_edge_names) | set(output_names or ()) | set(pinned_edge_states or ())
    for u, opts in domains.items():
        sources = (external_names[u],) if u in external_names else tuple(e.val_name for e in in_by_dst[u])
        for oi, option in enumerate(opts):
            choice = option.choice
            for name in sources:
                if uses[name] > 1:
                    conv = (name, choice.input_state, remat[u])
                    last_seam_use[conv] = max(last_seam_use.get(conv, -1), pos_topo[u])
            allocation = choice.activation
            if allocation is None:
                continue
            src = ir_graph.nodes[u].inputs[0]
            parent = next((e.src_idx for e in in_by_dst[u] if e.val_name == src), None)
            key = ((src, parent), choice.input_state, allocation.transducer, allocation.rows, allocation.layout)
            nax_keys[u, oi] = (key, allocation.conversion_us)
            last_seam_use[key] = max(last_seam_use.get(key, -1), pos_topo[u])
            if (parent is not None and uses[src] == 1 and src not in retained and parent not in ext_out_map
                and len(in_by_dst[u]) == 1 and isinstance(specs[parent].op, PointwiseOp)):
                fuseable[parent] = u
    # The SM120 row encoder writes the physical activation atom. A compound
    # weight codec is not a witness that the activation retained its residuals.
    seam_errors = {}
    if error_budget is not None:
        for u, opts in domains.items():
            if not isinstance(specs[u].op, ContractOp) or specs[u].weight_codec is not None:
                continue
            names = (external_names[u],) if u in external_names else tuple(e.val_name for e in in_by_dst[u])
            for option in opts:
                ch = option.choice
                if ch.isa != LoweringISA.SM120_TC or (ch.bilinear_pair and ch.bilinear_pair.measured_contraction):
                    continue
                dst = ch.input_state
                atom = {ExecCodomain.BF16: ATOM_WIRE_BF16, ExecCodomain.FP8: ATOM_FP8_E4M3,
                        ExecCodomain.FP4: ATOM_FP4_E2M1}.get(dst.exec_codomain, dst.codec)
                for name in names:
                    key = (name, dst, remat[u])
                    if key not in seam_errors:
                        err = _codec_error(f"{name}:activation:{int(remat[u])}", atom, error_budget.temperature, None, None)
                        seam_errors[key] = err
                        if uses.get(name, 0) > 1:
                            shared_sources.update(err.sources)
    timed_producers = set(fuseable) | {e.src_idx for e in edges if isinstance(specs[e.dst_idx].op, TransferOp)}
    weight_caps = []
    if max_weight_bpe is not None:
        weight_caps.append(max_weight_bpe * sum(sp.n * sp.k for sp in specs if isinstance(sp.op, ContractOp)))
    if memory_budget_bytes is not None and len(topo) == 1 and isinstance(specs[0].op, ContractOp):
        weight_caps.append(8 * memory_budget_bytes)
    dp_state: dict[FrontierKey, FrontierCost] = {((), frozenset(), (), (), 0.0, identity): (0.0, 0.0, {}, {})}
    backptrs: list[dict[FrontierKey, Backpointer]] = []
    max_row_strips = max(1, int((edma or DmaDriverCaps()).max_row_strips))
    dram_bw_dp = _eff_dram_bytes_per_us(node)
    for step, u in enumerate(topo):
        sp_u, inc, ein, eout = specs[u], in_by_dst[u], ext_in_map.get(u), ext_out_map.get(u)
        track_rate = isinstance(sp_u.op, ContractOp) and (len(topo) == 1 or bool(weight_caps))
        nstate: dict[FrontierKey, FrontierCost] = {}
        sbp: dict[FrontierKey, Backpointer] = {}
        for fkey, (cur_ms, cur_work, eng_avail, pred_times) in dp_state.items():
            live_edges, encoded, pending, _, weight_bits, spent = fkey
            fmap = {p: (s, eng) for p, s, eng, _ in live_edges}
            kept = [edge for edge in live_edges if last_cons[edge[0]] > step]
            still_encoded = frozenset(key for key in encoded if last_seam_use[key] > step)
            producers = dict(pending)
            still_pending = tuple(pair for pair in pending if pos_topo[fuseable[pair[0]]] > step)
            for oi, option in enumerate(domains[u]):
                chu = option.choice
                charge = option.error
                shared = (charge is not identity and not (chu.bilinear_pair and chu.bilinear_pair.measured_contraction)
                          and charge.sources and charge.sources[0] in spent.sources)
                total = spent if charge is identity or shared else spent.compose(charge)
                if seam_errors:
                    sources = ((external_names[u], ein[0]),) if ein else ((e.val_name, fmap[e.src_idx][0]) for e in inc)
                    for name, src in sources:
                        if src == chu.input_state:
                            continue
                        conv = (name, chu.input_state, remat[u])
                        loss = seam_errors.get(conv)
                        if loss is not None and loss.sources and conv not in encoded:
                            total = total.compose(loss)
                if error_budget is not None and total is not spent and not total.is_within_budget(error_budget):
                    continue
                bits = weight_bits
                if chu.weight_codec is not None and (track_rate or (
                        chu.bilinear_pair and chu.bilinear_pair.measured_contraction)):
                    rows = chu.output_row_support.n_active if chu.output_row_support else sp_u.n
                    bits += rows * sp_u.k * effective_bpe(chu.weight_codec, k_dim=sp_u.k, rows=rows)
                u_eng, t_dur = ("dma_nhi" if isinstance(sp_u.op, TransferOp) else isa_engine_id(chu.isa)), float(chu.node_est_us)
                t_start, ssum, pipelined_end = float(eng_avail.get(u_eng, 0.0)), 0.0, None
                next_encoded, activation_savings, fused_duration = still_encoded, 0.0, None
                if seam := nax_keys.get((u, oi)):
                    key, seam_us = seam
                    if key in encoded:
                        t_dur -= seam_us
                        activation_savings = seam_us
                    if last_seam_use[key] > step:
                        next_encoded = still_encoded | {key}
                fused_producer_us = 0.0
                if ein:
                    e_tot = estimate_seam_transition_us(ein[0], chu.input_state, ein[1], node, producer_supports_fused_epilogue=False, consumer_op=sp_u.op, consumer_gain_mode=sp_u.gain_mode, consumer_monoid_kind=sp_u.monoid_kind, consumer_scalar_norm_weight=sp_u.scalar_norm_weight, consumer_wire_hadamard_legal=sp_u.wire_hadamard_legal)[0] + node.engine_handoff_us("gpu", u_eng, int(round(ein[1] * ein[0].bytes_per_elem)))
                    conv = (external_names[u], chu.input_state, remat[u])
                    if u_eng == "gpu" and ein[0] != chu.input_state:
                        if conv in encoded:
                            activation_savings += e_tot
                            e_tot = 0.0
                        if last_seam_use.get(conv, -1) > step:
                            next_encoded = next_encoded | {conv}
                    ssum += e_tot
                    t_start = (t_start + e_tot) if u_eng == "gpu" else max(t_start, float(eng_avail.get("gpu", 0.0)) + e_tot)
                for e in inc:
                    ssp, (src_st, src_eng) = specs[e.src_idx], fmap[e.src_idx]
                    p_start, p_end, p_bm, p_bn = pred_times.get(e.src_idx, (0.0, cur_ms, 32, 64))
                    s_seam = estimate_seam_transition_us(src_st, chu.input_state, e.num_elems, node, consumer_op=sp_u.op, consumer_gain_mode=sp_u.gain_mode, consumer_monoid_kind=sp_u.monoid_kind, consumer_scalar_norm_weight=sp_u.scalar_norm_weight, consumer_wire_hadamard_legal=sp_u.wire_hadamard_legal)[0]
                    s_ho = node.engine_handoff_us(src_eng, u_eng, int(round(e.num_elems * src_st.bytes_per_elem)))
                    if (seam and e.src_idx in producers and src_st == chu.input_state
                        and src_eng == u_eng == "gpu" and p_end == t_start
                        and not any(pos_topo[e.src_idx] < i <= step for i in mutation_positions)):
                        prior = domains[e.src_idx][producers[e.src_idx]].choice
                        original = ir_graph.nodes[e.src_idx]
                        if (prior.tile_program is not None and not prior.fused_boundary_pack
                                and tuple(ir_graph.nodes[e.src_idx].outputs) == (e.val_name,)
                                and not prior.epilogue):
                            _, source, ts, rows, layout = seam[0]
                            inputs = tuple((prior.input_state, _value_elems(ir_graph.values.get(name)))
                                           for name in original.inputs if name is not None)
                            fused_us = _nax_fused_seam_us(ts, rows, source, node, layout, prior.tile_program, original, inputs)
                            separate_us = p_end - p_start + seam[1]
                            if fused_us < separate_us:
                                fused_duration = fused_us
                                fused_producer_us = p_end - p_start
                                activation_savings = separate_us - fused_us
                                t_dur += fused_us - seam[1]
                                t_start = p_start
                                s_seam = s_ho = 0.0
                    if src_eng == u_eng == "gpu" and src_st != chu.input_state:
                        conv = (e.val_name, chu.input_state, remat[u])
                        if conv in encoded:
                            activation_savings += s_seam
                            s_seam = 0.0
                        if last_seam_use.get(conv, -1) > step:
                            next_encoded = next_encoded | {conv}
                    ssum += s_seam + s_ho
                    if isinstance(sp_u.op, TransferOp) and isinstance(ssp.op, ContractOp) and len(out_by_src[e.src_idx]) == 1 and len(inc) == 1 and s_seam <= 1e-9 and node.engine_supports_doorbell(src_eng, "dma_nhi"):
                        mr_p = _extract_mixed_radix_from_codec(ssp.weight_codec)
                        eff_p_bm = max(1, p_bm * (int(mr_p.row_pack) if mr_p is not None else 1))
                        eff_p_bn = max(1, p_bn * (int(mr_p.col_pack) if mr_p is not None else 1))
                        p_rows_tg = max(1, (int(ssp.m) + eff_p_bm - 1) // eff_p_bm)
                        is_cw = is_compressed_wire_codec(chu.wire_codec)
                        if (not is_cw) or ((int(ssp.n) % 64) == 0 and (eff_p_bn % 64) == 0):
                            if is_cw:
                                t_dur = max(float(node.launch_alpha_us), t_dur - float(node.launch_alpha_us) - (2.0 * float(e.num_elems) * 2.0) / dram_bw_dp)
                            strips = (max(1, min(p_rows_tg, max_row_strips)) if (int(ssp.m) % 2 == 0 and p_rows_tg >= 2) else 1) if is_cw else max(1, min(p_rows_tg, max_row_strips))
                            t_first = max(t_start, p_start + max(0.0, p_end - p_start) / float(strips) + s_ho)
                            pipelined_end = max(p_end + t_dur / float(strips) + s_ho, t_first + t_dur)
                        else:
                            t_start = max(t_start, p_end + s_seam + s_ho)
                    elif fused_duration is None:
                        t_start = max(t_start, p_end + s_seam + s_ho)
                t_end = pipelined_end if pipelined_end is not None else (t_start + t_dur)
                ext_tail = (estimate_seam_transition_us(chu.output_state, eout[0], eout[1], node, producer_supports_fused_epilogue=False)[0] + node.engine_handoff_us(u_eng, "gpu", int(round(eout[1] * eout[0].bytes_per_elem)))) if eout else 0.0
                ssum += ext_tail
                n_eng = dict(eng_avail); n_eng[u_eng] = max(float(n_eng.get(u_eng, 0.0)), t_end)
                n_ms, n_work = max(cur_ms, t_end + ext_tail), cur_work + t_dur + ssum - fused_producer_us
                n_pt = {p: pred_times[p] for p, *_ in kept if p in pred_times}
                if last_cons[u] > step: n_pt[u] = (t_start, t_end, int(getattr(chu.plan, "bm", 32) or 32) if chu.plan is not None else 32, int(getattr(chu.plan, "bn", 64) or 64) if chu.plan is not None else 64)
                next_edges = tuple(sorted([*kept, (u, chu.output_state, u_eng, chu.output_row_support)], key=lambda x: x[0])) if last_cons[u] > step else tuple(kept)
                if ir_graph.nodes[u].effects.mutates:
                    next_encoded = frozenset()
                next_pending = (*still_pending, (u, oi)) if u in fuseable else still_pending
                # Timing data used by a later fusion or pipelined transfer is
                # part of the continuation, even when the edge types coincide.
                timing = tuple((p, n_pt[p]) for p in sorted(n_pt) if p in timed_producers)
                if len(n_eng) > 1 or next_pending:
                    timing += tuple(sorted(n_eng.items()))
                nkey = (next_edges, next_encoded, next_pending, timing, bits, total)
                prev = nstate.get(nkey)
                if prev is None or (n_ms, n_work) < (prev[0] - 1e-9, prev[1]) or (abs(n_ms - prev[0]) <= 1e-9 and n_work < prev[1] - 1e-9):
                    nstate[nkey], sbp[nkey] = (n_ms, n_work, n_eng, n_pt), (fkey, oi, activation_savings, fused_duration, t_start, t_end)
        if not nstate:
            from .codec_algebra import NoFeasiblePlanError
            raise NoFeasiblePlanError(f"No allocation prefix through {sp_u.node_id} fits {error_budget}")
        # Compare only interchangeable continuations. Pending fusions read
        # predecessor times and tile geometry, so those remain in the key.
        if len(nstate) > 1 and (error_budget is not None or timed_producers):
            from .native_frontier import survivor_indices
            groups = {}
            for key, (_, _, engines, times) in nstate.items():
                err = key[-1]
                signature = (key[:-2], tuple(sorted(engines)), tuple(sorted(times.items())),
                             err.witness_tier, err.min_acc_bits, err.row_rmse_buckets,
                             tuple(x for x in err.sources if x in shared_sources))
                groups.setdefault(signature, []).append(key)
            for keys in groups.values():
                if len(keys) < 2:
                    continue
                def costs(k):
                    ms, work, engines, _ = nstate[k]
                    return (ms, work, k[-2], k[-1].kl_divergence, k[-1].rel_rmse_bound,
                            *(engines[e] for e in sorted(engines)))
                keep = set(survivor_indices((costs(k) for k in keys), 0.0))
                for i, key in enumerate(keys):
                    if i not in keep:
                        del nstate[key], sbp[key]
        dp_state = nstate; backptrs.append(sbp)
    if weight_caps:
        limit = min(weight_caps)
        minimum = min(key[-2] for key in dp_state)
        if minimum > limit:
            from .codec_algebra import NoFeasiblePlanError
            raise NoFeasiblePlanError(f"Minimum certified weight size {minimum} bits exceeds {limit} bits under {error_budget}")
        dp_state = {key: cost for key, cost in dp_state.items() if key[-2] <= limit}
    ch_idx, ep_idx, policies, allocated_error, seam_savings = _select_allocation(
        dp_state, backptrs, topo, ir_graph, domains,
    )
    seams, tot_seam, elim_b, elim_us, c_ep, c_ent, c_ext = [], 0.0, 0, 0.0, set(), set(), set()
    for e in edges:
        sch, dch, dsp = ch_idx[e.src_idx], ch_idx[e.dst_idx], specs[e.dst_idx]
        ts, isf, rsn = estimate_seam_transition_us(sch.output_state, dch.input_state, e.num_elems, node, consumer_op=dsp.op, consumer_gain_mode=dsp.gain_mode, consumer_monoid_kind=dsp.monoid_kind, consumer_scalar_norm_weight=dsp.scalar_norm_weight, consumer_wire_hadamard_legal=dsp.wire_hadamard_legal)
        seams.append(SeamTransition(sch.node_id, dch.node_id, sch.output_state, dch.input_state, ts, isf, rsn)); tot_seam += ts
        nb, nu = 0, 0.0
        if dch.input_state != STD_BF16_STATE and (e.src_idx, dch.input_state) not in c_ent:
            c_ent.add((e.src_idx, dch.input_state)); nu += estimate_seam_transition_us(STD_BF16_STATE, dch.input_state, e.num_elems, node)[0]; nb += _seam_materialized_bytes(STD_BF16_STATE, dch.input_state, e.num_elems)
        if sch.output_state != STD_BF16_STATE and sch.input_state == sch.output_state and e.src_idx not in c_ext:
            c_ext.add(e.src_idx); nu += estimate_seam_transition_us(sch.output_state, STD_BF16_STATE, e.num_elems, node)[0]; nb += _seam_materialized_bytes(sch.output_state, STD_BF16_STATE, e.num_elems)
        if sch.fused_boundary_pack and e.src_idx not in c_ep:
            c_ep.add(e.src_idx); au = ts + ep_idx[e.src_idx]
        else:
            au = ts
        elim_b += max(0, nb - (0 if isf else _seam_materialized_bytes(sch.output_state, dch.input_state, e.num_elems))); elim_us += max(0.0, nu - au)
    tot_ext = sum(estimate_seam_transition_us(es, ch_idx[i].input_state, nel, node, consumer_op=specs[i].op, consumer_gain_mode=specs[i].gain_mode, consumer_monoid_kind=specs[i].monoid_kind, consumer_scalar_norm_weight=specs[i].scalar_norm_weight, consumer_wire_hadamard_legal=specs[i].wire_hadamard_legal)[0] for i, (es, nel) in ext_in_map.items())
    sw_cons_dp: dict[str, list[tuple[int, OpNodeLoweringChoice]]] = {}
    for u in topo:
        nd_u, sp_u, ch_u = ir_graph.nodes[u], specs[u], ch_idx[u]
        if not isinstance(sp_u.op, ContractOp):
            continue
        is_act_act_u = isinstance(sp_u.op, ContractOp) and sp_u.op.trans_a and not sp_u.op.trans_b
        for ii_w, inp_w in enumerate(nd_u.inputs):
            if inp_w is None:
                continue
            val_w = ir_graph.values.get(inp_w)
            if _is_weight_value(val_w) or (not is_act_act_u and sp_u.weight_codec is not None and ii_w >= 1):
                sw_cons_dp.setdefault(inp_w, []).append((u, ch_u))
    sw_conflicts: list[tuple[str, int, int]] = []
    for w_nm, c_list in sw_cons_dp.items():
        if len(c_list) < 2:
            continue
        fks_dp: set[tuple[Any, ...]] = set()
        for _u, ch_u in c_list:
            wc_u = ch_u.weight_codec if isinstance(ch_u.weight_codec, CodecExpr) else (ch_u.tile_program.weight_codec if (ch_u.tile_program is not None and isinstance(ch_u.tile_program.weight_codec, CodecExpr)) else None)
            fks_dp.add(_consumer_weight_frame_key(ch_u.input_state, ch_u.output_state, wc_u, ch_u.plan, ch_u.isa, ch_u.output_row_support))
        if len(fks_dp) > 1:
            w_val = ir_graph.values.get(w_nm)
            w_el = _value_elems(w_val) if w_val is not None else 0
            w_nb = int(w_val.nbytes) if (w_val is not None and int(w_val.nbytes) > 0) else (w_el * 2)
            sw_conflicts.append((w_nm, len(fks_dp), (len(fks_dp) - 1) * max(0, w_nb)))
    return GraphLoweringPlan(node.sku_id, {ch.node_id: ch for ch in ch_idx.values()}, tuple(seams), round(sum(ch.node_est_us for ch in ch_idx.values()) + tot_seam + tot_ext - seam_savings, 4), int(elim_b), round(elim_us, 4), shared_weight_conflicts=tuple(sw_conflicts), allocations=policies, allocated_error=allocated_error, sensitivities=tuple(sensitivity.items()))


def _consumer_weight_frame_key(
    in_state: PhysicalEdgeRepr,
    out_state: PhysicalEdgeRepr,
    eff_wc: CodecExpr | None,
    plan: ParetoTilePlan | None,
    isa: LoweringISA,
    support: OutputRowSupport | None = None,
) -> tuple[tuple[Any, ...], tuple[Any, ...], CodecExpr | None, bool]:
    """Canonical order-independent frame key required on a consumed weight parameter."""
    if isinstance(in_state.basis, Fwht64Basis):
        in_bk: tuple[Any, ...] = (
            "fwht64", int(in_state.basis.walsh_row) & 63, int(in_state.basis.effective_rad_sign_mask),
            int(in_state.basis.block_size), bool(in_state.basis.is_transposed),
        )
    elif isinstance(eff_wc, CodecExpr):
        ow_list: list[tuple[str, int, int, bool]] = []
        cur_w: Any = eff_wc
        while isinstance(cur_w, (OrthoWrap, DiagonalGauge)):
            if isinstance(cur_w, OrthoWrap):
                ow_list.append((cur_w.basis.kind.value, int(cur_w.basis.block_size), int(cur_w.basis.rad_sign_mask), bool(cur_w.is_transposed)))
            cur_w = cur_w.inner
        in_bk = ("codec_ortho", tuple(ow_list)) if ow_list else ("id", 0, 0, 64, False)
    else:
        in_bk = ("id", 0, 0, 64, False)
    if isinstance(out_state.basis, Fwht64Basis):
        out_bk: tuple[Any, ...] = (
            "fwht64", int(out_state.basis.walsh_row) & 63, int(out_state.basis.effective_rad_sign_mask),
            int(out_state.basis.block_size), bool(out_state.basis.is_transposed),
        )
    else:
        out_bk = ("id", 0, 0, 64, False)
    exec_cd = plan.exec_codomain if plan is not None else None
    per_row_i8 = bool(exec_cd == ExecCodomain.I8 and isa == LoweringISA.APPLE_NAX)
    if support:
        in_bk = (*in_bk, support)
    return (in_bk, out_bk, eff_wc, per_row_i8)


# ---------------------------------------------------------------------------
# 5. SolvedTileGraph IR, Seam Rewriting Pass & Cooperative Page-Table Allocation
# ---------------------------------------------------------------------------

def _align_up_256(nb: int) -> int:
    return align_up_bytes(nb, 256)


def _compute_edge_nbytes(num_elems: int, state: PhysicalEdgeRepr) -> int:
    n = max(0, int(num_elems))
    if n == 0 or state.is_zero or state.bytes_per_elem <= 0.0: return 0
    if state.data_stream.storage_dtype: return int(n * state.bytes_per_elem)
    if state.is_index: return n * state.index_dtype.byte_width
    if state.is_radix_packed: return _align_up_256(n)
    unw = state.codec.unwrap_transforms()
    core = unw.core
    has_unfolded_gauge = any(not g.folded_into_norm for g in unw.gauges)
    if not has_unfolded_gauge and state.is_f32 and isinstance(core, CodecAtom) and core.kind == AtomKind.FP32:
        return n * 4
    if not has_unfolded_gauge and state.is_bf16 and isinstance(core, CodecAtom) and core.kind == AtomKind.BF16:
        return n * 2
    from .codec_micro_ir import codec_page_layout
    if isinstance(core, OzakiCrtCode):
        # Ozaki data edges carry slice-expanded (total_slices, *shape) i8 payloads; scales live in __row_scale.
        return _align_up_256(n)
    if isinstance(core, BlockSplitSum):
        active_st = [s for s in core.strata if int(s.width) > 0]
        sum_w = sum(int(s.width) for s in active_st)
        if sum_w > 64 and active_st:
            # K-axis BlockSplitSum partitions K into disjoint strata of width w_s; sum each stratum's exact byte extent.
            tot_k_bytes = 0
            for s in active_st:
                n_s = max(1, (n * int(s.width) + sum_w - 1) // sum_w)
                tot_k_bytes += _compute_edge_nbytes(n_s, PhysicalEdgeRepr.from_codec(s.codec))
            unpacked_min_bs = (n * 4) if state.is_f32 else ((n * 2) if state.is_bf16 else (n if (state.is_i8 or state.is_fp8) else 0))
            return _align_up_256(max(tot_k_bytes, unpacked_min_bs))
    lay = codec_page_layout(state.codec)
    # Exact unpacked codomain floor for runtime seam/compute kernels (e.g. ATOM_INT6 stored in unpacked i8 slots).
    unpacked_min = (n * 4) if state.is_f32 else ((n * 2) if state.is_bf16 else (n if (state.is_i8 or state.is_fp8) else 0))
    if lay.stream_specs:
        n_blks = max(1, (n + 63) // 64)
        bpp = max(1, int(lay.blocks_per_page))
        full_pages, rem_blks = divmod(n_blks, bpp)
        if rem_blks == 0:
            page_extent = full_pages * int(lay.page_bytes)
        else:
            tail = max(int(off) + rem_blks * max(1, int(bb)) for _nm, _dt, bb, off, _al in lay.stream_specs)
            page_extent = full_pages * int(lay.page_bytes) + tail
        return _align_up_256(max(page_extent, unpacked_min))
    return _align_up_256(max(unpacked_min, max(1, int(math.ceil(float(n) * state.bytes_per_elem)))))


def _epilogue_ops_for_transition(src: PhysicalEdgeRepr, dst: PhysicalEdgeRepr) -> tuple[PointwiseKind, ...]:
    if src == dst: return ()
    ops: list[PointwiseKind] = []
    sk, dk = src.exec_codomain, dst.exec_codomain
    sq, dq, bc, gc = src.is_quantized, dst.is_quantized, src.basis != dst.basis, src.gauge != dst.gauge
    if sq and (not dq or sk != dk or bc or gc or src.q_max != dst.q_max or src.has_row_scale != dst.has_row_scale):
        ops.append(PointwiseKind.DEQUANT_F32 if (dst.is_f32 and not bc and not gc) else PointwiseKind.DEQUANT_BF16)
    if gc: ops.extend((PointwiseKind.DIAG_SCALE,) if isinstance(src.gauge, UnitGauge) else ((PointwiseKind.DIAG_UNSCALE,) if isinstance(dst.gauge, UnitGauge) else (PointwiseKind.DIAG_UNSCALE, PointwiseKind.DIAG_SCALE)))
    if bc: ops.append(PointwiseKind.FWHT64 if (src.is_identity_basis and dst.is_fwht64) else (PointwiseKind.IFWHT64 if (src.is_fwht64 and dst.is_identity_basis) else PointwiseKind.BASIS_CAST))
    if dq and (not sq or sk != dk or bc or gc or src.q_max != dst.q_max or src.has_row_scale != dst.has_row_scale):
        ops.append(PointwiseKind.QUANT_FP8 if dst.is_fp8 else (PointwiseKind.QUANT_I8 if dst.is_i8 else PointwiseKind.QUANT_FP4))
    elif not sq and not dq and sk != dk:
        if dst.is_bf16: ops.append(PointwiseKind.CAST_BF16)
        elif dst.is_f32: ops.append(PointwiseKind.CAST_F32)
    return tuple(ops)


def _producer_native_output_state(spec: _NodeSpec, in_state: PhysicalEdgeRepr) -> PhysicalEdgeRepr:
    op = spec.op
    def _had_bf16_for(st: PhysicalEdgeRepr) -> PhysicalEdgeRepr:
        if isinstance(st.basis, Fwht64Basis) and (st.basis.walsh_row != 0 or st.basis.rad_sign_mask is not None):
            return PhysicalEdgeRepr.from_codec(OrthoWrap(st.basis.to_ortho_basis()[0], ATOM_WIRE_BF16))
        return HAD64_BF16_STATE
    if isinstance(op, RowFoldOp) and op.is_norm: return (_had_bf16_for(in_state) if in_state.is_fwht64 else STD_BF16_STATE) if spec.scalar_norm_weight else STD_BF16_STATE
    if isinstance(op, Stream2COp) and op.is_standard_softmax: return _had_bf16_for(in_state) if in_state.is_fwht64 else STD_BF16_STATE
    if _is_had_act_act_ta(op, spec.eff_weight_codec): return _had_bf16_state_from_codec(spec.eff_weight_codec)
    return (STD_F32_STATE if spec.out_is_f32 else STD_BF16_STATE) if (isinstance(op, ContractOp) or (isinstance(op, PointwiseOp) and op.is_binary and not op.is_linear_in_basis)) else in_state


@dataclass(frozen=True)
class SolvedTileEdge:
    name: str; shape: tuple[int, ...]; num_elems: int; state: PhysicalEdgeRepr
    nbytes: int; arena_offset_bytes: int; is_input: bool; is_output: bool; is_weight: bool
    producer_op_id: str | None


@dataclass(frozen=True)
class SolvedTileOp:
    op_id: str; op_kind: str; tile_program: TileMonoidProgram | None
    in_edges: tuple[str, ...]; out_edges: tuple[str, ...]
    in_state: PhysicalEdgeRepr; out_state: PhysicalEdgeRepr; lowering_isa: LoweringISA; plan: ParetoTilePlan | None
    fused_epilogue_ops: tuple[PointwiseKind, ...] = (); is_inserted_seam: bool = False
    seam_src_state: PhysicalEdgeRepr | None = None; seam_dst_state: PhysicalEdgeRepr | None = None
    est_us: float = 0.0; orig_ir_node: Any = None
    attrs: NodeAnnotations = NodeAnnotations(); scratch_ids: tuple[str, ...] = ()
    bilinear_pair: BilinearPairSpec | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "attrs", NodeAnnotations.ingest(self.attrs))


@dataclass(frozen=True)
class LoweringResidual:
    """Lossless residual witness for ``MeshIRGraph -> SolvedTileGraph`` (``IR -> IR' -> (IR, RESIDUAL)``)."""

    inserted_seam_op_ids: tuple[str, ...]
    fused_epilogue_op_ids: tuple[str, ...]
    rewired_edge_map: tuple[tuple[str, str], ...]
    stripped_output_sentinels: tuple[str, ...] = ()
    egraph_report: Any = None


@dataclass(frozen=True)
class SolvedTileGraph:
    node_sku: str; ops: tuple[SolvedTileOp, ...]; edges: dict[str, SolvedTileEdge]
    input_edges: tuple[str, ...]; output_edges: tuple[str, ...]; weight_edges: tuple[str, ...]
    page_table_plan: CooperativePageTablePlan; total_arena_bytes: int; dp_plan: GraphLoweringPlan
    fused_seam_count: int; materialized_seam_count: int; eliminated_seam_bytes: int; eliminated_seam_us: float
    scratch_specs: tuple[OpScratchSpec, ...] = (); scratch_offsets: dict[str, int] = field(default_factory=dict)
    buffer_lifetimes: tuple[BufferLifetime, ...] = (); persistent_state_ports: tuple[PersistentStatePort, ...] = ()
    slab_lifetimes: tuple[WaveSlabLifetime, ...] = ()
    egraph_report: Any = None; extensive_digest: str | None = None; timing_duals_summary: dict[str, dict[str, Any]] | None = None
    sync_edges: tuple[SyncEdge, ...] = (); error_budget: ErrorBudget = field(default_factory=ErrorBudget)
    error_certificate: ErrorCertificate = field(default_factory=ErrorCertificate.identity)
    solver_ledger: SolverLedger = field(default_factory=lambda: EMPTY_SOLVER_LEDGER)
    execution_schedule: DagExecutionSchedule | None = None
    source_graph: MeshIRGraph | None = field(default=None, repr=False)
    lowering_residual: LoweringResidual | None = field(default=None, repr=False)
    fabric: Any = field(default=None, repr=False)
    participants: tuple[Any, ...] = field(default=(), repr=False)

    phase_channels: int = 1
    scalar_specialization: SolvedTileGraph | None = field(default=None, repr=False)

    def __post_init__(self) -> None: require_solver_ledger(self.solver_ledger, context="SolvedTileGraph")

    @property
    def arena_plan(self) -> CooperativePageTablePlan:
        return self.page_table_plan

    @property
    def total_page_table_bytes(self) -> int:
        return int(self.page_table_plan.total_page_table_bytes)

    def recover_source(self) -> tuple[MeshIRGraph, LoweringResidual]:
        """Exact left-arrow inverse ``SolvedTileGraph -> (MeshIRGraph, LoweringResidual)``."""
        if self.source_graph is None or self.lowering_residual is None:
            raise ValueError("SolvedTileGraph missing source_graph/lowering_residual witness")
        return self.source_graph, self.lowering_residual

    def to_page_table_entry(self, program_id: str, *, phase_start: int = 0) -> ProgramPageTableEntry:
        return ProgramPageTableEntry(program_id, phase_start, self.buffer_lifetimes, self.slab_lifetimes, self.persistent_state_ports)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "node_sku": self.node_sku, "num_ops": len(self.ops), "num_inserted_seams": sum(1 for o in self.ops if o.is_inserted_seam),
            "num_edges": len(self.edges), "num_inputs": len(self.input_edges), "num_outputs": len(self.output_edges), "num_weights": len(self.weight_edges),
            "total_arena_bytes": int(self.total_arena_bytes), "total_page_table_bytes": int(self.page_table_plan.total_page_table_bytes),
            "unaliased_activation_bytes": int(self.page_table_plan.unaliased_transient_bytes),
            "arena_compression_ratio": round(self.page_table_plan.compression_ratio, 4), "scratch_count": len(self.scratch_specs),
            "scratch_unaliased_bytes": sum(sp.aligned_size_bytes for sp in self.scratch_specs), "buffer_lifetime_count": len(self.buffer_lifetimes),
            "persistent_state_ports": len(self.persistent_state_ports), "egraph_canonicalization": self.egraph_report.to_summary_dict() if self.egraph_report is not None else None,
            "extensive_digest": self.extensive_digest, "timing_duals_summary": self.timing_duals_summary, "sync_edge_count": len(self.sync_edges),
            "fused_seam_count": int(self.fused_seam_count), "materialized_seam_count": int(self.materialized_seam_count),
            "eliminated_seam_bytes": int(self.eliminated_seam_bytes), "eliminated_seam_us": round(self.eliminated_seam_us, 4), "total_est_us": round(self.dp_plan.total_est_us, 4),
            "ops": [{"op_id": o.op_id, "op_kind": o.op_kind, "isa": o.lowering_isa.value, "in_edges": list(o.in_edges), "out_edges": list(o.out_edges), "in_state": o.in_state.pretty(), "out_state": o.out_state.pretty(), "fused_epilogue_ops": list(o.fused_epilogue_ops), "scratch_ids": list(o.scratch_ids), "is_inserted_seam": o.is_inserted_seam, "est_us": round(o.est_us, 4)} for o in self.ops],
            "edges": {nm: {"shape": list(e.shape), "num_elems": int(e.num_elems), "state": e.state.pretty(), "nbytes": int(e.nbytes), "arena_offset_bytes": int(e.arena_offset_bytes), "is_input": e.is_input, "is_output": e.is_output, "is_weight": e.is_weight, "producer_op_id": e.producer_op_id} for nm, e in self.edges.items()},
        }


def _infer_edge_shape_and_elems(name: str, values: Mapping[str, IRValue], fallback: _NodeSpec | None = None) -> tuple[tuple[int, ...], int]:
    if (val := values.get(name)) is not None:
        sh = tuple(int(d) for d in val.shape)
        return sh, (_value_elems(val) or (int(math.prod(max(1, d) for d in sh)) if sh else 0))
    return (((fallback.batch, fallback.m, fallback.n) if fallback.batch > 1 else (fallback.m, fallback.n)), max(0, int(fallback.out_elems))) if fallback is not None else ((), 0)


def _solved_op_tile_op(sop: SolvedTileOp) -> TileOp:
    if sop.tile_program is None:
        raise TypeError(f"SolvedTileOp {sop.op_id!r} missing required tile_program")
    return sop.tile_program.op


def _infer_solved_op_scratch_specs(op_step: int, sop: SolvedTileOp, edge_shape: Mapping[str, tuple[int, ...]]) -> tuple[OpScratchSpec, ...]:
    if sop.attrs.split_stage is not None:
        # Explicit split-reduction stage ops materialize partial carriers as first-class SolvedTileGraph edges.
        return ()
    tp, batch, m_dim, n_dim, d_state, head_dim, q_len = sop.tile_program, 1, 0, 0, 0, 0, 0
    sop_op = _solved_op_tile_op(sop)
    is_s2c = isinstance(sop_op, Stream2COp)
    tm = dict(tp.metadata) if tp is not None else {}
    ir_a = sop.attrs
    is_dual = isinstance(sop_op, ContractOp) and (sop_op.is_dual or "gate_up_n" in tm or bool(tm.get("dual_contract_act")) or bool(ir_a.dual_contract_act))
    is_gath = isinstance(sop_op, Stream2COp) and (sop_op.has_index_gather or (tp is not None and (tp.indirect_domain is not None or bool(tm.get("index_gather")))) or bool(ir_a.index_gather))
    if tp is not None:
        batch, m_dim, n_dim = max(1, int(tp.batch)), max(0, int(tp.m)), max(0, int(tm.get("gate_up_n", tp.n)) if is_dual else int(tp.n))
        if tp.is_interval_scan: d_state = max(0, int(tp.n))
        if is_s2c: q_len, head_dim = max(0, int(tp.m)), max(0, int(tm.get("D_v", tm.get("D_k", tp.n))))
    osh, ish = (edge_shape.get(sop.out_edges[0], ()) if sop.out_edges else ()), (edge_shape.get(sop.in_edges[0], ()) if sop.in_edges else ())
    if m_dim <= 0 or n_dim <= 0:
        if len(osh) >= 3: batch, m_dim, n_dim = (max(1, int(math.prod(osh[:-2]))) if tp is None else batch), m_dim or int(osh[-2]), n_dim or int(osh[-1])
        elif len(osh) == 2: m_dim, n_dim = m_dim or int(osh[0]), n_dim or int(osh[1])
        elif len(ish) >= 2: m_dim, n_dim = m_dim or int(math.prod(ish[:-1])), n_dim or int(ish[-1])
    if is_gath and len(osh) >= 3: batch, q_len, head_dim = max(1, int(math.prod(osh[:-2]))), int(osh[-2]), int(osh[-1])
    if sop.plan is None:
        return ()
    from .tile_monoid_ir import TensorAtom, sparse_tile_max_tasks
    ind_s = tp.indirect_domain if tp is not None else None
    is_sp_m = tp is not None and ind_s is not None and str(ind_s.mode) == "grouped_moe"
    sp_max = sparse_tile_max_tasks(tp, int(sop.plan.bm), int(sop.plan.bn)) if (is_sp_m and tp is not None) else 0
    sp_gather = is_sp_m and ind_s is not None and bool(ind_s.gather_indices_buf)
    a_is_i8 = bool(tp is not None and tp.inputs and tp.inputs[0].primary_atom is TensorAtom.INT8_SYM)
    sp_xp_b = (max(1, int(ind_s.ragged_extent.total_extent) or m_dim) * max(1, int(tp.k)) * (1 if a_is_i8 else 2)) if (sp_gather and tp is not None and ind_s is not None) else 0
    sp_sap_b = (max(1, int(ind_s.ragged_extent.total_extent) or m_dim) * 4) if (sp_gather and a_is_i8 and ind_s is not None) else 0
    return sop.plan.workspace_demands(
        op_step, sop.op_id, batch=batch, m=m_dim, n=n_dim,
        d_state=d_state or n_dim, head_dim=head_dim or n_dim, q_len=q_len or m_dim,
        prog=tp,
        needs_gate_up_scratch=(is_dual and len(sop.out_edges) < 2),
        needs_fa4_lse_scratch=(is_gath and len(sop.out_edges) < 2),
        is_attention=is_s2c,
        sparse_max_tasks=sp_max, sparse_x_perm_bytes=sp_xp_b, sparse_sa_perm_bytes=sp_sap_b,
    )


def _op_all_read_edges(op: SolvedTileOp, valid_edges: Mapping[str, Any]) -> tuple[str, ...]:
    """Return every edge read by ``op`` (primary ``in_edges`` plus activation sidebands and epilogue inputs)."""
    op_ad = op.attrs
    out: list[str] = list(op.in_edges)
    for e in (op_ad.act_scale_edge, op_ad.act_hi_edge):
        if isinstance(e, str) and e in valid_edges and e not in out:
            out.append(e)
    for _r, e in (op_ad.act_sideband_edges or ()):
        if isinstance(e, str) and e in valid_edges and e not in out:
            out.append(e)
    for e in (op_ad.epilogue_in_edges or ()):
        if isinstance(e, str) and e in valid_edges and e not in out:
            out.append(e)
    return tuple(out)


def lower_split_reduction_to_solved_ops(
    sop: SolvedTileOp,
    *,
    edge_shapes: Mapping[str, tuple[int, ...]] | None = None,
) -> tuple[SolvedTileOp, SolvedTileOp, dict[str, tuple[tuple[int, ...], int, PhysicalEdgeRepr, int]]]:
    """Lower a split-reduction ``SolvedTileOp`` (``plan.split_factor > 1``) into explicit stage-1 & stage-2 ops.

    Synthesizes real FP32 partial-carrier ``SolvedTileEdge`` specs structurally from
    ``pass_split_reduction_axis(sop.tile_program, splits)`` so stage-1 and stage-2 participate
    in ``CooperativePageTablePlan`` scratch reuse, epilogue fusion, and ``direct_ring_publish``.
    """
    from .tile_monoid_ir import pass_split_reduction_axis

    if sop.tile_program is None or sop.plan is None or int(sop.plan.split_factor) <= 1:
        raise ValueError(f"Op {sop.op_id!r} is not a split-reduction op (split_factor={getattr(sop.plan, 'split_factor', 1)})")
    orig_prog = sop.tile_program
    ns = int(sop.plan.split_factor)
    sp_plan = pass_split_reduction_axis(orig_prog, splits=ns)
    sop_op = _solved_op_tile_op(sop)
    is_c2_scan = isinstance(sop_op, ScanOp) and not sop_op.is_single_step and not sop_op.is_matrix_scan
    is_s2c = isinstance(sop_op, Stream2COp)
    base_in_cnt = 3 if is_s2c else (2 if isinstance(sop_op, (ContractOp, ScanOp)) else 1)
    base_in_edges = tuple(sop.in_edges[:base_in_cnt])
    ep_in_edges = tuple(sop.in_edges[base_in_cnt:])

    partial_specs: dict[str, tuple[tuple[int, ...], int, PhysicalEdgeRepr, int]] = {}
    partial_names: list[str] = []
    purpose_map: dict[str, str] = {}
    s1_out_types = tuple(sp_plan.stage1_partial_prog.epilogue.out_types) or (
        (sp_plan.stage1_partial_prog.epilogue.out_type,) if sp_plan.stage1_partial_prog.epilogue.out_type is not None else ()
    )
    for pi, pt in enumerate(s1_out_types):
        p_nm = f"{sop.op_id}__split_p{pi}_{str(pt.name).lower()}"
        p_sh = tuple(max(1, int(d)) for d in pt.shape)
        p_el = int(math.prod(p_sh)) if p_sh else 1
        p_nb = max(16, p_el * 4)
        partial_specs[p_nm] = (p_sh, p_el, STD_F32_STATE, p_nb)
        partial_names.append(p_nm)
        purpose_map[f"partial_{pi}"] = p_nm
    if is_c2_scan and len(partial_names) >= 2:
        purpose_map["c2_chunk_a"] = partial_names[0]
        purpose_map["c2_chunk_b"] = partial_names[1]
    elif is_s2c and len(partial_names) >= 2:
        purpose_map["splitkv_partial"] = partial_names[0]
        purpose_map["splitkv_lse"] = partial_names[1]
    elif partial_names:
        purpose_map["splitk_partial"] = partial_names[0]

    split = sop.attrs.updated(split_factor=ns, split_parent_op_id=sop.op_id,
                              split_partial_edge_map=tuple(purpose_map.items()), split_plan=sp_plan)
    s1_attrs = split.updated(
        split_stage=SplitStage.PARTIAL, split_final_out_edges=tuple(sop.out_edges),
        epilogue_in_edges=ep_in_edges if is_c2_scan else (),
        has_bias=None, has_accum=None, act=None, activation=None, act_kind=None, epilogue=None,
        epilogue_ops=None, epilogue_op_kinds=None, direct_ring_publish=None, publish_mode=None, publish=None,
    )
    s2_attrs = split.updated(split_stage=SplitStage.FINAL, epilogue_in_edges=ep_in_edges)
    if not is_c2_scan:
        s2_attrs = s2_attrs.updated(act_sideband_edges=None, act_scale_edge=None, act_hi_edge=None)

    s1_prog = dc_replace(
        sp_plan.stage1_partial_prog,
        selected_plan=sop.plan,
        pareto_frontier=orig_prog.pareto_frontier,
        split_original_prog=orig_prog,
    )
    s2_prog = dc_replace(
        sp_plan.stage2_combine_prog,
        selected_plan=sop.plan,
        pareto_frontier=orig_prog.pareto_frontier,
        split_original_prog=orig_prog,
    )
    est_s1 = round(float(sop.est_us) * 0.85, 4)
    est_s2 = round(float(sop.est_us) - est_s1, 4)
    s1_out_edges = (*sop.out_edges, *partial_names) if is_c2_scan else tuple(partial_names)
    s2_in_edges = (*base_in_edges, *partial_names, *ep_in_edges) if is_c2_scan else (*partial_names, *ep_in_edges)
    s1_op = SolvedTileOp(
        op_id=f"{sop.op_id}__split_s1",
        op_kind=f"{sop.op_kind}_split_s1",
        in_edges=sop.in_edges if is_c2_scan else base_in_edges,
        out_edges=s1_out_edges,
        in_state=sop.in_state,
        out_state=STD_F32_STATE,
        lowering_isa=sop.lowering_isa,
        est_us=est_s1,
        tile_program=s1_prog,
        plan=sop.plan,
        is_inserted_seam=False,
        fused_epilogue_ops=sop.fused_epilogue_ops if is_c2_scan else (),
        attrs=s1_attrs,
        orig_ir_node=None,
        scratch_ids=(),
        bilinear_pair=sop.bilinear_pair,
    )
    s2_op = SolvedTileOp(
        op_id=f"{sop.op_id}__split_s2",
        op_kind=f"{sop.op_kind}_split_s2",
        in_edges=s2_in_edges,
        out_edges=sop.out_edges,
        in_state=STD_F32_STATE,
        out_state=sop.out_state,
        lowering_isa=sop.lowering_isa,
        est_us=est_s2,
        tile_program=s2_prog,
        plan=sop.plan,
        is_inserted_seam=False,
        fused_epilogue_ops=sop.fused_epilogue_ops,
        attrs=s2_attrs,
        orig_ir_node=sop.orig_ir_node,
        scratch_ids=(),
    )
    return s1_op, s2_op, partial_specs


def expand_split_reductions_in_solved_graph(solved: SolvedTileGraph) -> SolvedTileGraph:
    """Rewrite every ``split_factor > 1`` op in a ``SolvedTileGraph`` into explicit stage-1 & stage-2 ops."""
    if not any(
        op.plan is not None
        and int(op.plan.split_factor) > 1
        and op.tile_program is not None
        and op.attrs.split_stage is None
        and not isinstance(_solved_op_tile_op(op), TransferOp)
        for op in solved.ops
    ):
        return solved
    new_ops: list[SolvedTileOp] = []
    new_edges: dict[str, SolvedTileEdge] = dict(solved.edges)
    eshapes = {k: v.shape for k, v in solved.edges.items()}
    for op in solved.ops:
        if (
            op.plan is not None
            and int(op.plan.split_factor) > 1
            and op.tile_program is not None
            and op.attrs.split_stage is None
            and not isinstance(_solved_op_tile_op(op), TransferOp)
        ):
            s1_op, s2_op, pspecs = lower_split_reduction_to_solved_ops(op, edge_shapes=eshapes)
            for p_nm, (p_sh, p_el, p_st, p_nb) in pspecs.items():
                new_edges[p_nm] = SolvedTileEdge(p_nm, p_sh, p_el, p_st, p_nb, -1, False, False, False, s1_op.op_id)
            for oe in op.out_edges:
                if oe in new_edges:
                    new_edges[oe] = dc_replace(new_edges[oe], producer_op_id=s2_op.op_id)
            new_ops.extend((s1_op, s2_op))
        else:
            new_ops.append(op)
    fw_step: dict[str, int] = {}
    lr_step: dict[str, int] = {}
    use_steps_m: dict[str, set[int]] = {}
    hb_edges: list[tuple[int, int]] = []
    last_by_stream: dict[int, int] = {}
    exp_tx_rr = 0
    ws_s = max(1, int(getattr(solved, "world_size", 1) or 1))
    for step_i, op in enumerate(new_ops):
        sid, exp_tx_rr = _assign_op_stream_id(op, ws_s, exp_tx_rr)
        if sid in last_by_stream:
            hb_edges.append((last_by_stream[sid], step_i))
        last_by_stream[sid] = step_i
        for ie in _op_all_read_edges(op, new_edges):
            lr_step[ie] = max(lr_step.get(ie, step_i), step_i)
            use_steps_m.setdefault(ie, set()).add(step_i)
            if (p_step := fw_step.get(ie)) is not None and p_step != step_i:
                hb_edges.append((p_step, step_i))
        for oe in op.out_edges:
            fw_step.setdefault(oe, step_i)
            lr_step[oe] = max(lr_step.get(oe, step_i), step_i)
    dag_hb = build_happens_before_closure(len(new_ops), hb_edges) if len(last_by_stream) > 1 else None
    in_set, out_set, w_set = set(solved.input_edges), set(solved.output_edges), set(solved.weight_edges)
    pers_set = {e for p in solved.persistent_state_ports for e in (p.in_edge, p.out_edge, p.step_cursor_edge) if e is not None}
    new_sc: list[OpScratchSpec] = []
    cur_esh = {k: v.shape for k, v in new_edges.items()}
    for si, op in enumerate(new_ops):
        osp = _infer_solved_op_scratch_specs(si, op, cur_esh)
        if osp:
            new_sc.extend(osp)
        new_ops[si] = dc_replace(op, scratch_ids=tuple(s.scratch_id for s in osp))
    new_lt: list[BufferLifetime] = []
    for nm, ed in new_edges.items():
        if nm not in in_set and nm not in out_set and nm not in w_set and nm not in pers_set:
            ds = fw_step.get(nm, 0)
            new_lt.append(BufferLifetime(nm, ed.nbytes, ds, max(ds, lr_step.get(nm, ds)), 256, False, use_steps=tuple(sorted(use_steps_m.get(nm, {ds})))))
    lt_all = tuple(new_lt) + scratch_specs_to_lifetimes(new_sc)
    pt_plan = pack_cooperative_page_table(
        (ProgramPageTableEntry("main", 0, lt_all, solved.slab_lifetimes, solved.persistent_state_ports),),
        happens_before=dag_hb,
        strict_budget=False,
    )
    main_offs = pt_plan.offsets_for_role("main", BufferRole.TEMPORARY)
    for nm, ed in list(new_edges.items()):
        if nm not in in_set and nm not in out_set and nm not in w_set and nm not in pers_set and nm in main_offs:
            new_edges[nm] = dc_replace(ed, arena_offset_bytes=int(main_offs[nm]))
    sc_off = pt_plan.scratch_for("main")
    sync_edges = derive_sync_edges_from_ops(new_ops, unified_memory_fabric=False)
    return dc_replace(
        solved,
        ops=tuple(new_ops),
        edges=new_edges,
        page_table_plan=pt_plan,
        total_arena_bytes=int(pt_plan.transient_peak_bytes),
        scratch_specs=tuple(new_sc),
        scratch_offsets=sc_off,
        buffer_lifetimes=lt_all,
        sync_edges=sync_edges,
    )


def _expand_split_ops_before_packing(
    final_ops: list[SolvedTileOp],
    ref_order: list[str],
    seen_ref: set[str],
    eshape: dict[str, tuple[int, ...]],
    eelems: dict[str, int],
    estate: dict[str, PhysicalEdgeRepr],
    enbytes: dict[str, int],
    eprod: dict[str, str | None],
    eprod_us: dict[str, float],
    fw_step: dict[str, int],
    lr_step: dict[str, int],
    use_steps_map: dict[str, set[int]],
    in_set: set[str],
    out_set: set[str],
    w_set: set[str],
    pers_set: set[str],
    lifetimes: list[BufferLifetime],
) -> bool:
    """Expand ``split_factor > 1`` ops in ``final_ops`` into explicit stage-1 & stage-2 ops before page-table packing."""
    if not any(
        op.plan is not None
        and int(op.plan.split_factor) > 1
        and op.tile_program is not None
        and op.attrs.split_stage is None
        and not isinstance(_solved_op_tile_op(op), TransferOp)
        for op in final_ops
    ):
        return False
    expanded: list[SolvedTileOp] = []
    for op in final_ops:
        if (
            op.plan is not None
            and int(op.plan.split_factor) > 1
            and op.tile_program is not None
            and op.attrs.split_stage is None
            and not isinstance(_solved_op_tile_op(op), TransferOp)
        ):
            s1_op, s2_op, pspecs = lower_split_reduction_to_solved_ops(op, edge_shapes=eshape)
            for p_nm, (p_sh, p_el, p_st, p_nb) in pspecs.items():
                if p_nm not in seen_ref:
                    seen_ref.add(p_nm)
                    ref_order.append(p_nm)
                eshape[p_nm] = p_sh
                eelems[p_nm] = p_el
                estate[p_nm] = p_st
                enbytes[p_nm] = p_nb
                eprod[p_nm] = s1_op.op_id
                eprod_us[p_nm] = float(s1_op.est_us)
            for oe in op.out_edges:
                eprod[oe] = s2_op.op_id
            expanded.extend((s1_op, s2_op))
        else:
            expanded.append(op)
    final_ops[:] = expanded
    fw_step.clear(); lr_step.clear(); use_steps_map.clear(); lifetimes.clear()
    for si, op in enumerate(final_ops):
        for ie in _op_all_read_edges(op, estate):
            lr_step[ie] = max(lr_step.get(ie, si), si)
            use_steps_map.setdefault(ie, set()).add(si)
        for oe in op.out_edges:
            fw_step.setdefault(oe, si)
            lr_step[oe] = max(lr_step.get(oe, si), si)
    for nm in ref_order:
        if nm not in in_set and nm not in out_set and nm not in w_set and nm not in pers_set:
            ds = fw_step.get(nm, 0)
            u_steps = tuple(sorted(use_steps_map.get(nm, {ds})))
            lifetimes.append(BufferLifetime(nm, enbytes[nm], ds, max(ds, lr_step.get(nm, ds)), 256, False, remat_cost_us=eprod_us.get(nm, 0.0), use_steps=u_steps))
    return True


def _cluster_to_interconnect_fabric(cluster: ClusterGraph, caps: DmaDriverCaps | None) -> Any:
    from .fabric_flow_ir import InterconnectFabric, InterconnectLink, SyncDomain, TransferMechanism
    links, idx = [], 0
    for u, nbrs in cluster.topology.adj.items():
        if not isinstance(u, int): continue
        for v, dlk in nbrs.items():
            if not isinstance(v, int): continue
            nc = max(1, int(getattr(dlk, "cables", 1)))
            per_bw, lat = float(dlk.rate_gbs) / float(nc), float(dlk.latency_us)
            for ci in range(nc):
                links.append(InterconnectLink(f"cluster_c{ci}_n{u}_to_n{v}_{idx}", "direct-nhi", per_bw, lat, True, 8, int(u), int(v), 0, 0, per_bw, per_bw, TransferMechanism.TB5_MESH0_RDMA_WRITE, SyncDomain.MTL_SHARED_EVENT))
                idx += 1
    return InterconnectFabric("cluster_fabric", tuple(links), dma_caps=caps, node_arches={int(nid): arch for nid, arch in cluster.nodes if isinstance(nid, int)})


def _resolve_explicit_codec_pin(raw_wc: CodecExpr | None, raw_wce: CodecExpr | None) -> CodecExpr | None:
    pin = raw_wce or raw_wc
    if pin is not None and not isinstance(pin, CodecExpr):
        raise TypeError("Wire pins must be parsed at graph ingress")
    return pin


def lower_full_tensor_tp_collective(
    *, rows: int, cols: int, fabric: InterconnectFabric, candidate: TpRankCandidate, rank: int,
    requested_world_size: int, candidates: Sequence[TpRankCandidate] = (),
) -> CollectiveExecutionPlan:
    """Lower the selected rank assignment with the full-tensor GEMM/collective dependency."""
    from .fabric_flow_ir import solve_tp_candidate_collective

    plan = solve_tp_candidate_collective(m=rows, n=cols, fabric=fabric, candidate=candidate, rank=rank)
    return dc_replace(plan, requested_world_size=requested_world_size, tp_candidates=tuple(candidates))


def _solve_collective_plans_into_ledger(
    ledger: SolverLedger, final_ops: list[SolvedTileOp], final_edges: Mapping[str, SolvedTileEdge], node: NodeArch, *,
    world_size: int, rank: int, participants: Sequence[Any] | None, fabric: Any, cluster: ClusterGraph | None,
    dma_caps: DmaDriverCaps | None,
    output_edges: Sequence[str] = (), edge_shape: Mapping[str, tuple[int, ...]] | None = None,
) -> SolverLedger:
    transfer_ops = [op for op in final_ops if isinstance(_solved_op_tile_op(op), TransferOp)]
    eff_ws = max(int(world_size), len(participants) if participants is not None else (int(cluster.world_size) if (cluster is not None and cluster.world_size > 1) else 0))
    if not transfer_ops or eff_ws <= 1: return ledger
    from .fabric_flow_ir import InterconnectFabric, Placement, solve_collective_execution_plan
    eff_caps: DmaDriverCaps | None = dma_caps or ledger.get("dma_caps", "graph")
    eff_fab: InterconnectFabric | None = fabric if isinstance(fabric, InterconnectFabric) else ledger.get("fabric_topology", "graph")
    eff_cl: ClusterGraph | None = cluster if cluster is not None else ledger.get("cluster_placement", "graph")
    if eff_fab is None and eff_cl is not None and eff_cl.topology.adj: eff_fab = _cluster_to_interconnect_fabric(eff_cl, eff_caps)
    if eff_fab is None: return ledger
    if eff_caps is None: eff_caps = eff_fab.dma_caps or DmaDriverCaps()
    if participants is not None: eff_parts = tuple(p if isinstance(p, Placement) else Placement(int(p), 0) for p in participants)
    elif eff_cl is not None and len(eff_cl.node_ids) >= eff_ws: eff_parts = tuple(Placement(int(n), 0) for n in eff_cl.node_ids[:eff_ws])
    else:
        nids = list(dict.fromkeys(ep for lk in eff_fab.links for ep in (int(lk.src_node), int(lk.dst_node))))
        if len(nids) < eff_ws: return ledger
        eff_parts = tuple(Placement(n, 0) for n in nids[:eff_ws])
    for pk, pv in (("fabric_topology", eff_fab), ("dma_caps", eff_caps)):
        ledger = ledger.with_property(pk, "graph", pv, producer="graph_lowering_dp.compile_to_solved_tile_graph", consumer_scope=SCOPE_EXECUTION_BACKEND, allow_refine=True)
    edge_consumers: dict[str, int] = {}; prod_by_edge: dict[str, SolvedTileOp] = {}; prod_idx_by_edge: dict[str, int] = {}
    cons_ops_by_edge: dict[str, list[SolvedTileOp]] = {}
    for oi, op in enumerate(final_ops):
        for e in op.in_edges: edge_consumers[e] = edge_consumers.get(e, 0) + 1; cons_ops_by_edge.setdefault(e, []).append(op)
        for e in op.out_edges: prod_by_edge[e] = op; prod_idx_by_edge[e] = oi
    out_edge_set_c = set(output_edges)
    launch_alpha_c = float(node.launch_alpha_us)
    sram_cap_ep = max(4096, int(node.primary_cu.usable_sram_bytes))
    def _crossing_epilogue_save_us(xfer_op: SolvedTileOp, xfer_ck: CollectiveAlgebra, xfer_mk: MonoidKind, xfer_eb: int) -> float:
        if xfer_ck != CollectiveAlgebra.ALLREDUCE or xfer_mk != MonoidKind.SUM or xfer_op.out_state.is_fwht64 or not xfer_op.out_edges: return 0.0
        ar_o = xfer_op.out_edges[0]
        if ar_o in out_edge_set_c or len(c_list := cons_ops_by_edge.get(ar_o, [])) != 1: return 0.0
        c1, saved_u, cur_e, norm_c = c_list[0], 0.0, ar_o, None
        c1_op = _solved_op_tile_op(c1)
        if isinstance(c1_op, PointwiseOp) and c1_op.is_pure_add and len(c1.in_edges) == 2 and len(c1.out_edges) == 1:
            oth = c1.in_edges[1] if c1.in_edges[0] == ar_o else c1.in_edges[0]
            if oth != ar_o and oth in final_edges and final_edges[oth].nbytes == final_edges[ar_o].nbytes:
                saved_u += max(0.0, float(c1.est_us)) + launch_alpha_c
                cur_e = c1.out_edges[0]
                norm_c = next((x for x in cons_ops_by_edge.get(cur_e, ()) if x.op_id != c1.op_id and isinstance(xo := _solved_op_tile_op(x), RowFoldOp) and xo.is_euclidean_norm and not xo.is_bwd and x.in_edges and x.in_edges[0] == cur_e), None)
        elif isinstance(c1_op, RowFoldOp) and c1_op.is_euclidean_norm and not c1_op.is_bwd and c1.in_edges and c1.in_edges[0] == ar_o:
            norm_c = c1
        if norm_c is not None and len(norm_c.in_edges) >= 2 and len(norm_c.out_edges) == 1:
            se_c = final_edges.get(cur_e)
            n_cols = int(se_c.shape[-1]) if (se_c is not None and se_c.shape) else 0
            if 0 < n_cols and n_cols * xfer_eb <= sram_cap_ep:
                saved_u += max(0.0, float(norm_c.est_us)) + launch_alpha_c
        return saved_u
    peer_arches = {**{int(k): v for k, v in (getattr(eff_fab, "node_arches", None) or {}).items()}, int(eff_parts[min(int(rank), len(eff_parts) - 1)].node_id): node}
    for p_part in eff_parts: peer_arches.setdefault(int(p_part.node_id), node)
    rem_slots = max(1, int(eff_caps.direct_ring_slots) - 1)
    xfer_meta: dict[str, tuple[str, int, CodecExpr]] = {}
    for op in transfer_ops:
        if not op.in_edges or not op.out_edges: continue
        in_e, out_e = final_edges[op.in_edges[0]], final_edges[op.out_edges[0]]
        ma = op.attrs
        transfer = _solved_op_tile_op(op)
        ck = transfer.collective_kind.canonical
        root_r, src_r = int(ma.root_rank if ma.root_rank is not None else ma.root or 0), int(ma.src_rank if ma.src_rank is not None else ma.src or 0)
        dst_r = int(ma.dst_rank if ma.dst_rank is not None else ma.dst if ma.dst is not None else (src_r + 1) % len(eff_parts))
        st_in = in_e.state
        elem_b = st_in.index_dtype.byte_width if st_in.is_index else (4 if st_in.is_f32 else (2 if st_in.is_bf16 else (1 if st_in.is_quantized else (max(1, int(math.ceil(_mg_dtype_nbytes(int(op.orig_ir_node.mg_dtype))))) if (op.orig_ir_node is not None and hasattr(op.orig_ir_node, "mg_dtype")) else max(1, int(math.ceil(float(st_in.bytes_per_elem))))))))
        in_b, out_b = max(elem_b, int(in_e.nbytes)), max(elem_b, int(out_e.nbytes))
        shp = in_e.shape if ck != CollectiveAlgebra.REDUCESCATTER else out_e.shape
        if len(shp) >= 2: rows, cols = max(1, int(math.prod(max(1, int(d)) for d in shp[:-1]))), max(1, int(shp[-1]))
        else: nel = max(1, min(in_b, out_b) // elem_b); rows, cols = (nel // 64, 64) if (nel >= 64 and nel % 64 == 0) else (1, nel)
        pinned_expr = _resolve_explicit_codec_pin(ma.wire_codec or ma.wire_mode, ma.wire_codec_expr)
        prod_op, prod_idx = prod_by_edge.get(op.in_edges[0]), prod_idx_by_edge.get(op.in_edges[0])
        prod_is_contract = prod_op is not None and isinstance(_solved_op_tile_op(prod_op), ContractOp)
        has_fused_prod = prod_op is not None and not prod_op.is_inserted_seam and prod_is_contract and node.engine_supports_doorbell(isa_engine_id(prod_op.lowering_isa), "dma_nhi") and edge_consumers.get(op.in_edges[0], 0) == 1 and ck in (CollectiveAlgebra.ALLREDUCE, CollectiveAlgebra.BROADCAST, CollectiveAlgebra.P2P)
        prod_cands: list[tuple[ParetoTilePlan | None, float, int, int, int, int]] = []
        if has_fused_prod and prod_op is not None and prod_idx is not None:
            prod_wc = getattr(prod_op.tile_program, "weight_codec", None) if prod_op.tile_program is not None else None
            prod_mr = _extract_mixed_radix_from_codec(prod_wc)
            p_mr_rp = int(prod_mr.row_pack) if prod_mr is not None else 1
            p_mr_cp = int(prod_mr.col_pack) if prod_mr is not None else 1
            def _prod_geom(pl: ParetoTilePlan | None, p_isa: LoweringISA, p_us: float) -> tuple[ParetoTilePlan | None, float, int, int, int, int]:
                tm_v = (int(getattr(pl, "bm", getattr(pl, "tile_m", 32)) or 32) if pl is not None else 32) * p_mr_rp
                tn_v = (int(getattr(pl, "bn", getattr(pl, "tile_n", 64)) or 64) if pl is not None else 64) * p_mr_cp
                gr_v = max(1, (rows + max(1, tm_v) - 1) // max(1, tm_v))
                gc_v = max(1, (cols + max(1, tn_v) - 1) // max(1, tn_v))
                return (pl, max(0.0, float(p_us)), tm_v, tn_v, gr_v, gc_v)
            base_g = _prod_geom(prod_op.plan, prod_op.lowering_isa, prod_op.est_us)
            prod_cands.append(base_g)
            if prod_op.tile_program is not None and prod_op.tile_program.pareto_frontier:
                base_sc_sig = tuple((s.purpose, int(s.size_bytes)) for s in _infer_solved_op_scratch_specs(prod_idx, prod_op, edge_shape or {}))
                best_by_tile: dict[tuple[int, int, LoweringISA], ParetoTilePlan] = {}
                if prod_op.plan is not None:
                    best_by_tile[(int(prod_op.plan.bm), int(prod_op.plan.bn), prod_op.plan.lowering_isa)] = prod_op.plan
                for pl in prod_op.tile_program.pareto_frontier:
                    if not node.engine_supports_doorbell(isa_engine_id(pl.lowering_isa), "dma_nhi"): continue
                    if prod_op.plan is not None and pl.exec_codomain != prod_op.plan.exec_codomain: continue
                    alt_sc_sig = tuple((s.purpose, int(s.size_bytes)) for s in _infer_solved_op_scratch_specs(prod_idx, dc_replace(prod_op, plan=pl, lowering_isa=pl.lowering_isa), edge_shape or {}))
                    if alt_sc_sig != base_sc_sig: continue
                    tk = (int(pl.bm), int(pl.bn), pl.lowering_isa)
                    prev_pl = best_by_tile.get(tk)
                    if prev_pl is None or float(pl.est_us) < float(prev_pl.est_us) - 1e-9: best_by_tile[tk] = pl
                for pl in best_by_tile.values():
                    if pl != prod_op.plan: prod_cands.append(_prod_geom(pl, pl.lowering_isa, float(pl.est_us)))
        else:
            prod_cands.append((None, 0.0, 32, 64, 1, 1))
        up_cplan, used_up_cplan = ledger.get("crossing_transport", op.op_id), False
        if up_cplan is not None:
            used_up_cplan = True
        reduction_kind = transfer.reduction(ma.monoid_kind or ma.monoid)
        ep_fusion_save_us = _crossing_epilogue_save_us(op, ck, reduction_kind, elem_b)
        out_is_fwht64_i8 = bool(op.out_state.is_fwht64 and op.out_state.is_i8)
        out_is_fwht64_exit = out_is_fwht64_i8 or bool(op.out_state.is_fwht64 and op.out_state.is_bf16)
        eff_out_b = (max(elem_b, int(out_e.num_elems) * elem_b) if ck == CollectiveAlgebra.REDUCESCATTER else in_b) if out_is_fwht64_i8 else out_b
        shard_el, max_wire_kl = max(1, (int(out_e.num_elems) if ck == CollectiveAlgebra.REDUCESCATTER else int(in_e.num_elems)) if out_is_fwht64_i8 else ((out_b if ck == CollectiveAlgebra.REDUCESCATTER else min(in_b, out_b)) // elem_b)), float(ma.max_wire_kl if ma.max_wire_kl is not None else 0.01)
        any_prod_fused_had = any(has_fused_prod and (cols % 64) == 0 and (p_tn % 64) == 0 for _, _, _, p_tn, _, _ in prod_cands)
        can_comp = _can_compress_transfer(ck, reduction_kind, shard_el, elem_b == 2 and (not bool(st_in.is_quantized) or any_prod_fused_had))
        dp_ex = op.attrs.dp_wire_codec
        inter_lks = [lk for lk in eff_fab.links if not lk.is_intra_node] or list(eff_fab.links)
        if not inter_lks: raise ValueError(f"InterconnectFabric {eff_fab.fabric_id!r} has no links for collective op {op.op_id!r}")
        fab_bw = max(0.1, sum(float(lk.effective_bw_gbs()) for lk in inter_lks) / len(inter_lks))
        fab_lat = max((float(lk.latency_us) for lk in inter_lks), default=float(eff_caps.hop_alpha_us))
        wire_had_ok_c = bool(ma.egraph_wire_hadamard_legal if ma.egraph_wire_hadamard_legal is not None else reduction_kind in (MonoidKind.SUM, MonoidKind.OVERWRITE))
        def _coll_codec_legal(cx: CodecExpr) -> bool:
            c_had = any(b.is_hadamard for b in unwrap_codec_transforms(cx).ortho_bases)
            if ck in (CollectiveAlgebra.ALLREDUCE, CollectiveAlgebra.REDUCESCATTER) and not is_homomorphic_for_monoid(cx, reduction_kind):
                return False
            if c_had and not wire_had_ok_c:
                return False
            if out_is_fwht64_exit and not c_had:
                return False
            return True
        cand_exprs_c: list[CodecExpr] = []
        if pinned_expr is not None:
            if _coll_codec_legal(pinned_expr):
                cand_exprs_c.append(pinned_expr)
        elif can_comp and max_wire_kl > 0.0:
            for pt in solve_compositional_codec_dp(
                DirectedLink(0, 1, 1, fab_bw, fab_lat),
                depth_L=1, m=1, n=max(64, int(shard_el)), k=64, node=node,
            ):
                if float(pt.kl) > max_wire_kl + 1e-12 or codec_expr_structure(pt.expr).requires_aot:
                    continue
                if not _coll_codec_legal(pt.expr):
                    continue
                cand_exprs_c.append(pt.expr)
        if dp_ex is not None and _coll_codec_legal(dp_ex):
            cand_exprs_c.append(dp_ex)
        if not cand_exprs_c:
            cand_exprs_c.append(st_in.codec if _coll_codec_legal(st_in.codec) else ATOM_WIRE_BF16)
        dedup_cands = tuple(dict.fromkeys(cand_exprs_c))
        dram_bw_c = _eff_dram_bytes_per_us(node)
        placements = {}
        if len(eff_parts) >= 2 and peer_arches and (prod_is_contract or ma.global_k is not None or (prod_op is not None and isinstance(_solved_op_tile_op(prod_op), TransferOp))):
            from .fabric_flow_ir import solve_stage_participant_subset
            inherited = None
            if prod_op is not None and isinstance(_solved_op_tile_op(prod_op), TransferOp) and (prod_op.attrs.group if prod_op.attrs.group is not None else 'tp') == (ma.group or "tp"):
                inherited = ledger.get("stage_participant_subset", prod_op.op_id)
            p_wc = prod_op.tile_program.weight_codec if prod_op is not None and prod_op.tile_program else None
            p_k = max(64, int(ma.global_k or (prod_op.tile_program.k if prod_op and prod_op.tile_program else 0) or cols))
            for cx in dedup_cands:
                subset = inherited or solve_stage_participant_subset(
                    codec_expr=p_wc, m=max(1, int(rows)), n=max(1, int(cols)), k=p_k,
                    fabric=eff_fab, participants=eff_parts, node_arches=peer_arches, dma_caps=eff_caps,
                    elem_bytes=elem_b, collective_kind=ck, wire_codec=cx,
                    wire_ratio=max(0.25, float(effective_bpe(cx)) / 8.0), is_packed_wire=is_compressed_wire_codec(cx),
                )
                selected = set(subset.active_participants)
                placements[cx] = subset, tuple(p for p in eff_parts if p.node_id in selected) or eff_parts
        best_cexec, best_wc, best_fused, best_prod_plan, best_key = None, dedup_cands[0], False, (prod_op.plan if prod_op is not None else None), (float("inf"), float("inf"))
        sram_cap_c = int(node.primary_cu.usable_sram_bytes)
        inf_link_c = DirectedLink(0, 1, 1, 1e9, 0.0)
        for p_plan, p_us, p_tm, p_tn, p_grow, p_gcol in prod_cands:
            p_can_fused_had = bool(has_fused_prod and (cols % 64) == 0 and (p_tn % 64) == 0 and (p_tm * p_tn * 2 + (p_tm + p_tn) * 4 <= sram_cap_c))
            for cand_wc in dedup_cands:
                stage_sub_plan, active_parts = placements.get(cand_wc, (None, eff_parts))
                c_is_comp = is_compressed_wire_codec(cand_wc)
                c_leaf = _codec_leaf(cand_wc)
                c_is_float_unpacked = isinstance(c_leaf, CodecAtom) and c_leaf.kind in (AtomKind.BF16, AtomKind.FP32)
                c_ratio = max(0.25, float(effective_bpe(cand_wc)) / 8.0)
                c_packed, c_fused = (not c_is_float_unpacked), (p_can_fused_had if c_is_comp else has_fused_prod)
                c_use_strips = c_fused and ((not c_is_comp) or ((cols % 64) == 0 and (p_grow >= 2 or p_gcol >= 2)))
                eff_in_b = in_b if (c_is_comp or not c_packed) else max(1, int(round(rows * cols * c_ratio)))
                op_comb_ir = getattr(getattr(getattr(op.tile_program, "fold", None), "monoid", None), "combine_ir", None) if op.tile_program is not None else None
                cand_plan = solve_collective_execution_plan(rows=rows, cols=cols, elem_bytes=elem_b, wire_ratio=c_ratio, is_packed_wire=c_packed, grid_row=(p_grow if c_use_strips else 1), grid_col=(p_gcol if c_use_strips else 1), producer_compute_us=p_us, fabric=eff_fab, participants=active_parts, rank=min(int(rank), max(0, len(active_parts) - 1)), node_arches=peer_arches, dma_caps=eff_caps, remaining_ring_slots=rem_slots, collective_kind=ck, root_rank=root_r, src_rank=src_r, dst_rank=dst_r, in_bytes=eff_in_b, out_bytes=eff_out_b, wire_codec=cand_wc, producer_fused_stage0=c_fused, monoid_kind=reduction_kind, combine_ir=op_comb_ir, wire_codec_expr=cand_wc)
                if stage_sub_plan is not None:
                    cand_plan = dc_replace(
                        cand_plan, active_participants=stage_sub_plan.active_participants,
                        compute_ranks=stage_sub_plan.active_participants, requested_world_size=eff_ws,
                        contributors_mask=stage_sub_plan.contributors_mask, rank_shard_counts=stage_sub_plan.rank_shard_counts,
                    )
                t_codec_us, c_kl = 0.0, 0.0
                if c_is_comp:
                    for st in cand_plan.stages:
                        st_el = max(64, int(st.shard_bytes) // elem_b)
                        _, _, st_kl, st_enc_us = evaluate_codec_expr(cand_wc, m=1, n=st_el, k=64, node_arch=node, basis_hoisted=bool(st_in.is_fwht64), depth_L=1, link=inf_link_c, pipelined=True)
                        t_codec_us += _transfer_codec_time_us(float(st_enc_us), st_el, dram_bw_c, out_is_fwht64_exit, out_is_fwht64_i8)
                        c_kl = max(c_kl, float(st_kl))
                    if pinned_expr is None and not out_is_fwht64_exit and c_kl > max_wire_kl + 1e-12: continue
                    if c_fused:
                        t_codec_us = max(0.0, t_codec_us - float(node.launch_alpha_us) - (2.0 * float(shard_el) * 2.0) / dram_bw_c)
                ep_credit = ep_fusion_save_us if (not c_is_comp and cand_wc in (ATOM_WIRE_BF16, ATOM_FP32)) else 0.0
                cand_key = (max(0.0, float(cand_plan.est_us) + t_codec_us - ep_credit), c_kl)
                if cand_key < (best_key[0] - 1e-9, best_key[1]):
                    best_key, best_cexec, best_wc, best_fused, best_prod_plan = cand_key, cand_plan, cand_wc, c_fused, p_plan
                    best_expr = cand_wc
        assert best_cexec is not None
        stage_sub_plan, active_parts = placements.get(best_expr, (None, eff_parts))
        if stage_sub_plan is not None:
            ledger = ledger.with_property("stage_participant_subset", op.op_id, stage_sub_plan, producer="fabric_flow_ir.solve_stage_participant_subset", consumer_scope=SCOPE_EXECUTION_BACKEND, allow_refine=True)
        if has_fused_prod and prod_op is not None and prod_idx is not None and best_prod_plan is not None and best_prod_plan != prod_op.plan:
            new_ptp = dc_replace(prod_op.tile_program, selected_plan=best_prod_plan) if prod_op.tile_program is not None else None
            prod_op = dc_replace(prod_op, tile_program=new_ptp, plan=best_prod_plan, lowering_isa=best_prod_plan.lowering_isa, est_us=float(best_prod_plan.est_us))
            final_ops[prod_idx] = prod_op
            for pe in prod_op.out_edges: prod_by_edge[pe] = prod_op
        cexec = best_cexec; rem_slots = max(0, rem_slots - sum(int(st.ring_slots_used) for st in cexec.stages))
        xfer_meta[op.op_id] = (ck, len(cexec.stages), best_wc)
        ledger = ledger.with_property("collective_execution", op.op_id, cexec, producer="fabric_flow_ir.solve_collective_execution_plan", consumer_scope=SCOPE_EXECUTION_BACKEND, derived_from=(("crossing_transport", op.op_id),) if used_up_cplan else (), allow_refine=True)
        ledger = ledger.with_property("wire_codec", op.op_id, best_wc, producer="graph_lowering_dp._solve_collective_plans_into_ledger", consumer_scope=SCOPE_EXECUTION_BACKEND, derived_from=(("collective_execution", op.op_id),), allow_refine=True)
        pwc_ex = prod_op.tile_program.weight_codec if prod_op is not None and prod_op.tile_program else None
        if (ck == CollectiveAlgebra.ALLREDUCE and reduction_kind == MonoidKind.SUM and len(active_parts) >= 2
                and isinstance(pwc_ex, CodecExpr) and isinstance(pwc_ex.unwrap_transforms().core, BlockSplitSum)):
            from .fabric_flow_ir import solve_mixed_stratum_tp_plan
            sp_plan = solve_mixed_stratum_tp_plan(
                pwc_ex, m=rows, n=cols, k=int(prod_op.tile_program.k), fabric=eff_fab,
                participants=active_parts, node_arches=peer_arches, dma_caps=eff_caps,
                max_wire_kl=max_wire_kl, elem_bytes=elem_b, wire_expr=best_expr,
                bound_collective=cexec,
            )
            ledger = ledger.with_property("mixed_stratum_tp_plan", op.op_id, sp_plan, producer="fabric_flow_ir.solve_mixed_stratum_tp_plan", consumer_scope=SCOPE_EXECUTION_BACKEND, derived_from=(("collective_execution", op.op_id),), allow_refine=True)
        if best_fused and prod_op is not None and cexec.stages and (len(cexec.stages) == 1 or (int(cexec.stages[0].tx_row_offset) == 0 and int(cexec.stages[0].shard_bytes) == in_b)):
            st0_ax = str(getattr(cexec.stages[0], "strip_axis", "row") or "row")
            ledger = ledger.with_property("direct_ring_publish", op.op_id, prod_op.op_id, producer="graph_lowering_dp._solve_collective_plans_into_ledger", consumer_scope=SCOPE_EXECUTION_BACKEND, derived_from=(("collective_execution", op.op_id), ("wire_codec", op.op_id)), allow_refine=True)
            ledger = ledger.with_property("publish_wire_codec", prod_op.op_id, best_wc, producer="graph_lowering_dp._solve_collective_plans_into_ledger", consumer_scope=SCOPE_LOWERING, derived_from=(("collective_execution", op.op_id), ("wire_codec", op.op_id)), allow_refine=True)
            ledger = ledger.with_property("publish_wire_codec", op.op_id, best_wc, producer="graph_lowering_dp._solve_collective_plans_into_ledger", consumer_scope=SCOPE_LOWERING, derived_from=(("collective_execution", op.op_id), ("wire_codec", op.op_id)), allow_refine=True)
            ledger = ledger.with_property("publish_strip_axis", prod_op.op_id, st0_ax, producer="graph_lowering_dp._solve_collective_plans_into_ledger", consumer_scope=SCOPE_LOWERING, derived_from=(("collective_execution", op.op_id),), allow_refine=True)
    out_edge_set = set(output_edges)
    for p, c in zip(final_ops, final_ops[1:]):
        if p.op_id not in xfer_meta or c.op_id not in xfer_meta: continue
        if not (p.out_edges and c.in_edges and p.out_edges[0] == c.in_edges[0] and p.out_edges[0] not in out_edge_set and edge_consumers.get(p.out_edges[0], 0) == 1): continue
        pck, p_nst, pwc = xfer_meta[p.op_id]; cck, c_nst, cwc = xfer_meta[c.op_id]
        if p_nst == 1 and c_nst == 1 and pwc == cwc and ((is_compressed_wire_codec(pwc) and pck == CollectiveAlgebra.ALLREDUCE and cck == CollectiveAlgebra.ALLREDUCE) or ((not is_compressed_wire_codec(pwc)) and pck in (CollectiveAlgebra.ALLREDUCE, CollectiveAlgebra.REDUCESCATTER, CollectiveAlgebra.ALLGATHER, CollectiveAlgebra.ALL_TO_ALL) and cck in (CollectiveAlgebra.ALLREDUCE, CollectiveAlgebra.ALLGATHER))):
            ledger = ledger.with_property("chained_transfer", c.op_id, p.op_id, producer="graph_lowering_dp._solve_collective_plans_into_ledger", consumer_scope=SCOPE_EXECUTION_BACKEND, derived_from=(("collective_execution", p.op_id), ("collective_execution", c.op_id), ("wire_codec", p.op_id), ("wire_codec", c.op_id)), allow_refine=True)
    return ledger


def solve_cache_bounded_outer_fission(
    final_ops: Sequence[SolvedTileOp], final_edges: Mapping[str, SolvedTileEdge], ledger: SolverLedger,
    node: NodeArch, *, world_size: int = 1,
) -> OuterAxisFissionPlan:
    """Law 3: Cache-bounded outer-axis fission & software pipelining for ANY (Compute_t, AsyncOp_t) DAG."""
    cache_cap = sum(max(int(d.slc_bytes), int(d.l2_bytes)) for d in node.dies)
    cache_bw = sum(float(d.slc_bw_gbs if (d.slc_bytes > 0 and d.slc_bw_gbs > 0.0) else d.l2_bw_gbs) for d in node.dies)
    dram_bw = max(1.0, float(node.total_dram_bw_gbs) * float(node.mem_bw_efficiency))
    launch_us = float(node.launch_alpha_us)
    xfers = [op for op in final_ops if isinstance(_solved_op_tile_op(op), TransferOp)]
    outer_ext = 0
    for op in xfers:
        for ename in (*op.in_edges, *op.out_edges):
            if (ed := final_edges.get(ename)) is not None and not ed.is_weight and len(ed.shape) >= 2:
                d0 = int(ed.shape[0])
                if d0 >= 2:
                    outer_ext = d0 if outer_ext == 0 else min(outer_ext, d0)
    if outer_ext == 0:
        for ed in final_edges.values():
            if not ed.is_weight and len(ed.shape) >= 2 and int(ed.shape[0]) >= 2:
                outer_ext = int(ed.shape[0]) if outer_ext == 0 else min(outer_ext, int(ed.shape[0]))
    if not xfers or world_size <= 1 or outer_ext < 2 or cache_cap <= 0:
        reason = "no_multi_rank_transfers" if (not xfers or world_size <= 1) else ("outer_extent_lt_2" if outer_ext < 2 else "no_onchip_cache")
        return OuterAxisFissionPlan(False, 1, outer_ext, (outer_ext,) if outer_ext > 0 else (), 0, cache_cap, cache_bw, 0.0, 0.0, 1.0, tuple(x.op_id for x in xfers), reason)

    stages: list[tuple[str, int, float, float]] = []
    cur_weights: set[str] = set()
    cur_comp_us = 0.0
    op_by_id = {op.op_id: op for op in final_ops}
    for op in final_ops:
        if isinstance(_solved_op_tile_op(op), TransferOp):
            w_bytes = sum(int(final_edges[e].nbytes) for e in cur_weights if e in final_edges)
            w_dram_us = float(w_bytes) / (dram_bw * 1e3) if w_bytes > 0 else 0.0
            eff_comp = max(cur_comp_us, w_dram_us)
            cex = ledger.get("collective_execution", op.op_id)
            fused_pid = ledger.get("direct_ring_publish", op.op_id)
            fused_pus = float(op_by_id[fused_pid].est_us) if (isinstance(fused_pid, str) and fused_pid in op_by_id) else 0.0
            async_us = max(0.0, float(cex.est_us) - fused_pus) if cex is not None else float(op.est_us)
            if cex is not None and async_us <= 0.0:
                async_us = float(cex.est_us)
            stages.append((op.op_id, w_bytes, eff_comp, async_us))
            cur_weights.clear(); cur_comp_us = 0.0
        else:
            cur_comp_us += max(0.0, float(op.est_us))
            for e in op.in_edges:
                if (ed := final_edges.get(e)) is not None and ed.is_weight:
                    cur_weights.add(e)

    from .tile_morphism_ir import solve_fission_traversal_epochs
    stage_ids = tuple(tid for tid, _, _, _ in stages)
    edge_prod = {e: op for op in final_ops for e in op.out_edges}
    xfer_prod_ops = [
        edge_prod[e]
        for x in xfers
        for e in x.in_edges
        if e in edge_prod and not isinstance(_solved_op_tile_op(edge_prod[e]), TransferOp) and edge_prod[e].plan is not None
    ]
    if not xfer_prod_ops:
        first_x_idx = next((idx for idx, op in enumerate(final_ops) if isinstance(_solved_op_tile_op(op), TransferOp)), len(final_ops))
        xfer_prod_ops = [
            op for op in final_ops[:first_x_idx]
            if not isinstance(_solved_op_tile_op(op), TransferOp) and op.plan is not None
        ]
    fission_tile_m = max(
        (int(getattr(op.plan, "bm", 0) or getattr(op.plan, "tile_m", 0) or 1) for op in xfer_prod_ops),
        default=1,
    )
    f_sched = solve_fission_traversal_epochs(
        outer_ext,
        [(w_b, c_us, a_us) for _, w_b, c_us, a_us in stages],
        cache_cap_bytes=cache_cap, cache_bw_gbs=cache_bw, dram_bw_gbs=dram_bw,
        launch_alpha_us=launch_us, max_epochs=min(4, max(2, int(node.die_fabric.max_dbo_microbatches) * 2)),
        tile_m=max(1, fission_tile_m),
    )
    return OuterAxisFissionPlan(
        f_sched.enabled, f_sched.num_epochs, f_sched.outer_extent, f_sched.slice_extents,
        f_sched.working_set_bytes, cache_cap, cache_bw, f_sched.baseline_us, f_sched.pipelined_us,
        f_sched.speedup, stage_ids, f_sched.reason, epoch_bounds=f_sched.epoch_bounds,
    )


def _assign_op_stream_id(op: SolvedTileOp, world_size: int, tx_lane_rr: int) -> tuple[int, int]:
    """Canonical stream-lane assignment shared by page-table packing and execution scheduling."""
    op_ad = op.attrs
    tp_md = dict(op.tile_program.metadata) if op.tile_program is not None else {}
    explicit_sid = (op_ad.stream_id if op_ad.stream_id is not None else tp_md.get('stream_id', None))
    if explicit_sid is not None:
        return max(0, int(explicit_sid)), tx_lane_rr
    if world_size > 1 and isinstance(_solved_op_tile_op(op), TransferOp):
        return 1 + (tx_lane_rr % 2), tx_lane_rr + 1
    return 0, tx_lane_rr


def solve_dag_execution_schedule(
    final_ops: Sequence[SolvedTileOp], final_edges: Mapping[str, SolvedTileEdge], sync_edges: Sequence[SyncEdge],
    ledger: SolverLedger, node: NodeArch, *, output_edges: Sequence[str] = (), world_size: int = 1,
    writeback_pairs: Sequence[tuple[str, str, int]] = (),
    persistent_in_edges: Sequence[str] = (),
    page_table_plan: CooperativePageTablePlan | None = None,
    scratch_specs: Sequence[OpScratchSpec] = (),
    persistent_ports: Sequence[PersistentStatePort] = (),
    slabs: Sequence[WaveSlabLifetime] = (),
) -> DagExecutionSchedule:
    """Universal backend-agnostic DAG concurrency, crossing epilogue absorption, and outer-axis fission schedule."""
    out_set = set(output_edges)
    launch_us = float(node.launch_alpha_us)
    sram_cap = max(4096, int(node.primary_cu.usable_sram_bytes))
    consumers: dict[str, list[SolvedTileOp]] = {}
    for op in final_ops:
        for e in op.in_edges:
            consumers.setdefault(e, []).append(op)
    chain_pub_ops: set[str] = set()
    for (dom, _tid), prop in ledger.items():
        if dom == "chained_transfer" and isinstance(prop.value, str):
            chain_pub_ops.add(prop.value)

    fusions: dict[str, CrossingEpilogueFusion] = {}
    absorbed: dict[str, str] = {}
    total_saved = 0.0
    if world_size > 1:
        for op in final_ops:
            if not isinstance(_solved_op_tile_op(op), TransferOp) or not op.out_edges or op.op_id in chain_pub_ops:
                continue
            cex = ledger.get("collective_execution", op.op_id)
            transfer = _solved_op_tile_op(op)
            ck = cex.collective_kind if cex is not None else transfer.collective_kind.canonical
            mk = transfer.reduction(op.attrs.monoid_kind)
            wc = ledger.get("wire_codec", op.op_id) or ATOM_WIRE_BF16
            if ck != CollectiveAlgebra.ALLREDUCE or mk != MonoidKind.SUM or wc not in (ATOM_WIRE_BF16, ATOM_FP32) or op.out_state.is_fwht64:
                continue
            ar_out = op.out_edges[0]
            if ar_out in out_set or len(ar_cons := consumers.get(ar_out, [])) != 1:
                continue
            c1 = ar_cons[0]
            if c1.op_id in absorbed:
                continue
            res_in = res_out = res_oid = None
            emit_res = False
            norm_gamma = norm_oid = None
            norm_cols = 0
            norm_eps = 1e-6
            out_edge = ar_out
            cur_edge = ar_out
            saved = 0.0
            norm_cand: SolvedTileOp | None = None
            need_res_out = False
            c1_op = _solved_op_tile_op(c1)
            if isinstance(c1_op, PointwiseOp) and c1_op.is_pure_add and len(c1.in_edges) == 2 and len(c1.out_edges) == 1:
                other = c1.in_edges[1] if c1.in_edges[0] == ar_out else c1.in_edges[0]
                if other != ar_out and other in final_edges and final_edges[other].nbytes == final_edges[ar_out].nbytes:
                    res_in, res_out, res_oid, out_edge, cur_edge = other, c1.out_edges[0], c1.op_id, c1.out_edges[0], c1.out_edges[0]
                    saved += max(0.0, float(c1.est_us)) + launch_us
                    next_cons = [x for x in consumers.get(cur_edge, ()) if x.op_id != c1.op_id]
                    norm_cand = next((x for x in next_cons if isinstance(xo := _solved_op_tile_op(x), RowFoldOp) and xo.is_euclidean_norm and not xo.is_bwd and x.in_edges and x.in_edges[0] == cur_edge), None)
                    need_res_out = (cur_edge in out_set) or (len(next_cons) > 1)
            elif isinstance(c1_op, RowFoldOp) and c1_op.is_euclidean_norm and not c1_op.is_bwd and c1.in_edges and c1.in_edges[0] == ar_out:
                norm_cand = c1
            if norm_cand is not None and norm_cand.op_id not in absorbed and len(norm_cand.in_edges) >= 2 and len(norm_cand.out_edges) == 1:
                se = final_edges.get(cur_edge)
                cols = int(se.shape[-1]) if (se is not None and se.shape) else 0
                elem_b = 4 if op.in_state.is_f32 else 2
                if 0 < cols and cols * elem_b <= sram_cap:
                    nd_a = norm_cand.attrs
                    norm_gamma, norm_oid, norm_cols = norm_cand.in_edges[1], norm_cand.op_id, cols
                    norm_eps = float((nd_a.eps if nd_a.eps is not None else nd_a.rmsnorm_eps if nd_a.rmsnorm_eps is not None else 1e-06) or 1e-6)
                    out_edge = norm_cand.out_edges[0]
                    emit_res = bool(need_res_out and res_out is not None)
                    saved += max(0.0, float(norm_cand.est_us)) + launch_us
            if res_oid is not None or norm_oid is not None:
                fusions[op.op_id] = CrossingEpilogueFusion(op.op_id, out_edge, res_in, res_out, res_oid, emit_res, norm_gamma, norm_oid, norm_cols, norm_eps, round(saved, 4))
                total_saved += saved
                if res_oid is not None: absorbed[res_oid] = op.op_id
                if norm_oid is not None: absorbed[norm_oid] = op.op_id

    sync_before: dict[str, list[SyncEdge]] = {}
    for sy in sync_edges:
        if sy.dst_op_id:
            sync_before.setdefault(sy.dst_op_id, []).append(sy)
    op_plans: dict[str, OpConcurrencyPlan] = {}
    edge_prod_stream: dict[str | BufferRef, int] = {}
    op_stream: dict[str, int] = {}
    active_r: dict[int, set[str | BufferRef]] = {}
    active_w: dict[int, set[str | BufferRef]] = {}
    stream_has_prev: set[int] = set()
    prev_live_op: dict[int, str] = {}
    overlaps = 0
    tx_lane_rr = 0
    # Map every edge/scratch/slab/persistent buffer to its exact physical page-table byte interval [lo, hi) so
    # aliased transient/slab/scratch reuse enforces WAR/WAW/RAW memory barriers on concurrent encoders!
    edge_phys_range: dict[str | BufferRef, tuple[int, int]] = {}
    op_slabs: dict[str, list[BufferRef]] = {}
    program_id = page_table_plan.program_ids[0] if page_table_plan and len(page_table_plan.program_ids) == 1 else "main"

    def scratch_ref(symbol: str) -> BufferRef:
        return BufferRef(BufferOwnership.PROGRAM, program_id, symbol, BufferRole.SCRATCH)

    if page_table_plan is not None:
        aux_bytes: dict[str | BufferRef, int] = {}
        for _sp in scratch_specs:
            aux_bytes[scratch_ref(_sp.scratch_id)] = max(1, int(getattr(_sp, "size_bytes", 0) or 0))
        for _pp in persistent_ports:
            _psz = max(1, int(getattr(_pp, "size_bytes", 0) or 0))
            aux_bytes.setdefault(str(_pp.in_edge), _psz)
            aux_bytes.setdefault(str(_pp.out_edge), _psz)
        slab_refs: dict[str, list[BufferRef]] = {}
        for ref in page_table_plan.slab_offsets:
            slab_refs.setdefault(ref.symbol, []).append(ref)
        for slab in slabs:
            refs = slab_refs.get(slab.slab_id, ())
            for ref in refs:
                aux_bytes[ref] = slab.size_bytes
            for oi, op_s in enumerate(final_ops):
                if slab.publish_wave <= oi <= slab.max_peer_retire_wave:
                    op_slabs.setdefault(op_s.op_id, []).extend(refs)
        pt_offs: dict[str | BufferRef, int] = {}
        user_edges = {nm for nm, edge in final_edges.items() if edge.is_input or edge.is_output}
        pt_offs.update(page_table_plan.edge_offsets_for(program_id, user_edges))
        for (role, sym), off in page_table_plan.program_role_buffer_offsets.get(program_id, {}).items():
            pt_offs[BufferRef(BufferOwnership.PROGRAM, program_id, sym, role)] = off
        pers_offs = page_table_plan.persistent_offsets or {}
        # Also bind each persistent port's physical offset to its in_edge and out_edge names!
        for _pp in persistent_ports:
            if (p_off := pers_offs.get(str(_pp.port_id))) is not None:
                pt_offs.setdefault(str(_pp.in_edge), int(p_off))
                pt_offs.setdefault(str(_pp.out_edge), int(p_off))
        pt_offs.update(page_table_plan.slab_offsets)
        total_pt = max(1, int(getattr(page_table_plan, "total_page_table_bytes", 0) or 0))
        for _nm, _off in pt_offs.items():
            _se = final_edges.get(_nm)
            if _se is not None and int(getattr(_se, "nbytes", 0) or 0) > 0:
                _nb = int(_se.nbytes)
            elif _nm in aux_bytes:
                _nb = aux_bytes[_nm]
            else:
                # Fail-closed upper bound: extend to end of page table if extent metadata is absent
                _nb = max(256, total_pt - _off)
            edge_phys_range[_nm] = (_off, _off + _nb)

    def _ranges_for(names: Sequence[str | BufferRef]) -> list[tuple[int, int]]:
        return [edge_phys_range[nm] for nm in names if nm in edge_phys_range]

    def _ranges_overlap(a: Sequence[tuple[int, int]], b: Sequence[tuple[int, int]]) -> bool:
        for lo1, hi1 in a:
            for lo2, hi2 in b:
                if lo1 < hi2 and lo2 < hi1:
                    return True
        return False

    active_r_rng: dict[int, list[tuple[int, int]]] = {}
    active_w_rng: dict[int, list[tuple[int, int]]] = {}
    stream_last_rng_access: list[tuple[int, int, int]] = []
    stream_last_rng_write: list[tuple[int, int, int]] = []  # (lo, hi, stream_id)
    for op in final_ops:
        if op.op_id in absorbed:
            host_id = absorbed[op.op_id]
            h_sid = op_stream.get(host_id, 0)
            op_stream[op.op_id] = h_sid
            for oe in op.out_edges:
                edge_prod_stream[oe] = h_sid
            op_plans[op.op_id] = OpConcurrencyPlan(op.op_id, stream_id=h_sid, absorbed_into=host_id)
            continue
        is_tx_op = isinstance(_solved_op_tile_op(op), TransferOp)
        sid, tx_lane_rr = _assign_op_stream_id(op, world_size, tx_lane_rr)
        extra_slabs = tuple(op_slabs.get(op.op_id, ()))
        if is_tx_op and not extra_slabs and isinstance((_sid_a := op.attrs.slab_id), str) and _sid_a:
            extra_slabs = (BufferRef(BufferOwnership.WAVE, program_id, _sid_a, BufferRole.SLAB),)
        scratch_refs = tuple(scratch_ref(symbol) for symbol in op.scratch_ids)
        if (ef := fusions.get(op.op_id)) is not None:
            op_r = tuple(e for e in (*op.in_edges, ef.res_in_edge, ef.norm_gamma_edge, *scratch_refs, *extra_slabs) if e)
            op_w = tuple(e for e in (ef.out_edge, ef.res_out_edge if ef.emit_res_out else None, *scratch_refs, *extra_slabs) if e)
        else:
            op_r = tuple(op.in_edges) + scratch_refs + extra_slabs
            op_w = tuple(op.out_edges) + scratch_refs + extra_slabs
        waits: list[int] = []
        for ie in op_r:
            if (ps := edge_prod_stream.get(ie)) is not None and ps != sid and ps not in waits:
                waits.append(ps)
        cross_eng = False
        for sy in sync_before.get(op.op_id, ()):
            if (ps := op_stream.get(sy.src_op_id)) is not None and ps != sid and ps not in waits:
                waits.append(ps)
            if sy.is_cross_engine:
                cross_eng = True
        self_sync = False
        if world_size > 1 and is_tx_op:
            fused_pid = ledger.get("direct_ring_publish", op.op_id)
            cex = ledger.get("collective_execution", op.op_id)
            is_chained = ledger.get("chained_transfer", op.op_id) is not None
            if (
                isinstance(fused_pid, str)
                and (prev_live_op.get(0) == fused_pid or prev_live_op.get(sid) == fused_pid)
                and (not is_chained)
                and cex is not None
                and int(getattr(cex, "strip_count", 1) or 1) > 1
                and cex.collective_kind in (CollectiveAlgebra.ALLREDUCE, CollectiveAlgebra.REDUCESCATTER, CollectiveAlgebra.ALLGATHER, CollectiveAlgebra.P2P, CollectiveAlgebra.ALL_TO_ALL)
            ):
                self_sync = True
                # Producer fused strip-publish signals RX directly; avoid redundant full-stream join wait
                if (ps_f := op_stream.get(fused_pid)) is not None and ps_f in waits:
                    waits.remove(ps_f)
        ar = active_r.setdefault(sid, set())
        aw = active_w.setdefault(sid, set())
        ar_r = active_r_rng.setdefault(sid, [])
        aw_r = active_w_rng.setdefault(sid, [])
        er_s, ew_s = set(op_r), set(op_w)
        er_r, ew_r = _ranges_for(op_r), _ranges_for(op_w)
        for lo_w, hi_w in ew_r:
            for lo_p, hi_p, ps_p in stream_last_rng_access:
                if ps_p != sid and lo_w < hi_p and lo_p < hi_w and ps_p not in waits:
                    waits.append(ps_p)
        for lo_r, hi_r in er_r:
            for lo_p, hi_p, ps_p in stream_last_rng_write:
                if ps_p != sid and lo_r < hi_p and lo_p < hi_r and ps_p not in waits:
                    waits.append(ps_p)
        if self_sync:
            bar = False
            overlaps += 1
            ar.update(er_s); aw.update(ew_s)
            ar_r.extend(er_r); aw_r.extend(ew_r)
        else:
            phys_hazard = _ranges_overlap(er_r, aw_r) or _ranges_overlap(ew_r, ar_r) or _ranges_overlap(ew_r, aw_r)
            hazard = cross_eng or phys_hazard or bool((er_s & aw) or (ew_s & ar) or (ew_s & aw))
            if hazard and sid in stream_has_prev:
                bar = True
                ar.clear(); aw.clear()
                ar_r.clear(); aw_r.clear()
            else:
                bar = False
                if sid in stream_has_prev:
                    overlaps += 1
            ar.update(er_s); aw.update(ew_s)
            ar_r.extend(er_r); aw_r.extend(ew_r)
        for lo_a, hi_a in (*er_r, *ew_r):
            stream_last_rng_access.append((lo_a, hi_a, sid))
        for lo_w, hi_w in ew_r:
            stream_last_rng_write.append((lo_w, hi_w, sid))
        stream_has_prev.add(sid)
        prev_live_op[sid] = op.op_id
        op_stream[op.op_id] = sid
        for oe in op_w:
            edge_prod_stream[oe] = sid
        op_plans[op.op_id] = OpConcurrencyPlan(op.op_id, sid, bar, self_sync, tuple(waits), op_r, op_w)

    from .tile_morphism_ir import price_quotient_epoch_makespan
    mk_specs: list[tuple[str, str, float, int, tuple[str, ...]]] = []
    q_ov_pairs: dict[str, tuple[str, int]] = {}
    op_utils: dict[str, float] = {}
    edge_prod_op: dict[str, str] = {}
    total_cus = max(1, int(node.total_cus))
    for op in final_ops:
        if op.op_id in absorbed:
            continue
        is_tx_op = isinstance(_solved_op_tile_op(op), TransferOp)
        eng_id = "dma_nhi" if (world_size > 1 and is_tx_op) else isa_engine_id(op.lowering_isa)
        cex_m = ledger.get("collective_execution", op.op_id) if (world_size > 1 and is_tx_op) else None
        qp_m = getattr(cex_m, "quotient_plan", None) if cex_m is not None else None
        ng_op = max(1, int(getattr(qp_m, "total_groups", 0) or getattr(cex_m, "strip_count", 1) or 1)) if cex_m is not None else 1
        dur_op = (
            float(cex_m.est_us)
            if (cex_m is not None and float(cex_m.est_us) > 0.0)
            else max(0.05, float(op.est_us) - float(node.launch_alpha_us))
        )
        # Charge real physical engine capacity (fraction of CUs occupied by this op's grid):
        # low-occupancy independent streams overlap on shared CUs, while full-GPU ops serialize.
        if is_tx_op:
            op_utils[op.op_id] = 1.0
        elif op.tile_program is not None and op.plan is not None:
            bm_u = max(1, int(op.plan.bm))
            bn_u = max(1, int(op.plan.bn))
            g_tgs = max(1, ((max(1, int(op.tile_program.m)) + bm_u - 1) // bm_u) * ((max(1, int(op.tile_program.n)) + bn_u - 1) // bn_u) * max(1, int(op.plan.split_factor)))
            op_utils[op.op_id] = min(1.0, max(0.05, float(g_tgs) / float(total_cus)))
        else:
            op_utils[op.op_id] = 1.0
        deps_op = tuple(dict.fromkeys(edge_prod_op[e] for e in op.in_edges if e in edge_prod_op and edge_prod_op[e] != op.op_id))
        op_pl = op_plans.get(op.op_id)
        if world_size > 1 and is_tx_op and ng_op > 1 and op_pl is not None and op_pl.self_sync_prev:
            fp_id = ledger.get("direct_ring_publish", op.op_id)
            if isinstance(fp_id, str) and fp_id in deps_op:
                q_ov_pairs[op.op_id] = (fp_id, ng_op)
        mk_specs.append((op.op_id, eng_id, dur_op, ng_op, deps_op))
        for oe in op.out_edges:
            edge_prod_op[oe] = op.op_id
    mk_res = price_quotient_epoch_makespan(mk_specs, quotient_overlap_pairs=q_ov_pairs, op_utilizations=op_utils)
    q_rel_deps = tuple((dst, src, g) for dst, (src, g) in q_ov_pairs.items())

    fission = solve_cache_bounded_outer_fission(final_ops, final_edges, ledger, node, world_size=world_size)
    lower_plan = solve_execution_lowering_plan(
        final_ops, op_plans, absorbed, node,
        final_edges=final_edges, world_size=world_size,
        writeback_pairs=writeback_pairs, persistent_in_edges=persistent_in_edges,
        est_makespan_us=mk_res.makespan_us,
    )
    return DagExecutionSchedule(
        op_plans, fusions, absorbed, overlaps, fission, round(total_saved, 4), lower_plan,
        est_makespan_us=mk_res.makespan_us, quotient_overlap_us=mk_res.overlapped_us,
        quotient_release_deps=q_rel_deps,
    )


_EXEC_TRANSPORT_TABLE: Mapping[tuple[bool, bool, bool, bool], ExecutionTransport] = {
    (True, True, True, True): ExecutionTransport.HOST_SEGMENTED,
    (True, True, True, False): ExecutionTransport.HOST_SEGMENTED,
    (True, True, False, True): ExecutionTransport.HOST_SEGMENTED,
    (True, True, False, False): ExecutionTransport.HOST_SEGMENTED,
    (True, False, True, True): ExecutionTransport.HOST_SEGMENTED,
    (True, False, True, False): ExecutionTransport.HOST_SEGMENTED,
    (True, False, False, True): ExecutionTransport.HOST_SEGMENTED,
    (True, False, False, False): ExecutionTransport.HOST_SEGMENTED,
    (False, True, True, True): ExecutionTransport.PERSISTENT_MEGAKERNEL,
    (False, True, True, False): ExecutionTransport.PERSISTENT_ICB,
    (False, True, False, True): ExecutionTransport.DIRECT_CB,
    (False, True, False, False): ExecutionTransport.DIRECT_CB,
    (False, False, True, True): ExecutionTransport.DIRECT_CB,
    (False, False, True, False): ExecutionTransport.DIRECT_CB,
    (False, False, False, True): ExecutionTransport.DIRECT_CB,
    (False, False, False, False): ExecutionTransport.DIRECT_CB,
}


def _pow2_up_to(lo: int, hi: int) -> tuple[int, ...]:
    vals: list[int] = []
    v = max(1, int(lo))
    lim = max(v, int(hi))
    while v <= lim:
        vals.append(v)
        v <<= 1
    return tuple(vals)


def _persistent_barrier_us(node: NodeArch, grid_tgs: int, *, cross_domain: bool | None = None) -> float:
    cu = node.primary_cu
    wg_us = float(cu.barrier_latency_cycles) / (max(0.5, float(node.primary_die.clock_ghz)) * 1e3)
    if grid_tgs <= 1:
        return wg_us
    df = node.die_fabric
    is_xd = (df.active_domain_count(grid_tgs) > 1) if cross_domain is None else bool(cross_domain)
    if is_xd:
        dev_sync = df.sync_primitive("device")
        xdie_us = float(dev_sync.latency_us) if dev_sync is not None else float(df.cross_die_fence_us)
        dom_counts = df.domain_tg_counts(grid_tgs)
        part_tgs = sum(dom_counts)
    else:
        dom_sync = df.sync_primitive("domain")
        xdie_us = float(dom_sync.latency_us) if dom_sync is not None else 0.0
        part_tgs = int(grid_tgs)
    l2_rt_us = 2.0 * (float(node.primary_die.l2_latency_ns) * 1e-3 if not is_xd else float(node.primary_die.dram_latency_ns) * 1e-3)
    return 2.0 * wg_us + l2_rt_us + xdie_us + (4.0 / (max(0.5, float(node.primary_cu.clock_ghz)) * 1e3)) * float(part_tgs)


def _can_row_partition_across_domains(
    live_ops: Sequence[SolvedTileOp],
    edges: Mapping[str, SolvedTileEdge],
    chosen_tiles: Sequence[tuple[str, int, int, int]],
    active_doms: int,
    line_bytes: int,
    writeback_pairs: Sequence[tuple[str, str, int]] = (),
) -> bool:
    if active_doms <= 1:
        return True
    if not live_ops:
        return False
    tile_by_op = {oid: (bm, bn, bk) for oid, bm, bn, bk in chosen_tiles}
    outer_m: int | None = None
    has_quant_scales = False
    for op in live_ops:
        prog = op.tile_program
        if prog is None:
            return False
        if int(prog.batch) != 1 or prog.indirect_domain is not None:
            return False
        top = prog.op
        op_m = int(prog.m)
        if op_m <= 0 or (op_m % active_doms) != 0:
            return False
        rows_per_dom = op_m // active_doms
        if isinstance(top, ContractOp):
            if top.trans_a or top.is_grouped or top.is_publish or top.collective_kind:
                return False
            if op.plan is not None and int(op.plan.split_factor) > 1:
                return False
            bm = int(tile_by_op.get(op.op_id, (16, 0, 0))[0])
            if bm <= 0 or (rows_per_dom % bm) != 0:
                return False
            if prog.weight_codec is not None and prog.weight_codec != ATOM_WIRE_BF16:
                has_quant_scales = True
        elif isinstance(top, PointwiseOp):
            numel = int(dict(prog.metadata).get("numel", op_m * max(1, int(prog.n))))
            if numel <= 0 or numel % op_m:
                return False
            # A shard starts at phase zero of every periodic operand.
            if top.broadcast_mod and (numel // active_doms) % top.broadcast_mod:
                return False
        elif isinstance(top, RowFoldOp):
            combine = top.combine
            if (not combine.is_associative or not combine.is_commutative
                    or combine.vector_update is not None or top.is_bwd):
                return False
            has_quant_scales = True
        else:
            return False
        if outer_m is None:
            outer_m = op_m
        elif outer_m != op_m:
            return False
    if outer_m is None:
        return False
    rows_per_dom = outer_m // active_doms
    lb = max(1, int(line_bytes))
    if has_quant_scales and ((rows_per_dom * 4) % lb) != 0:
        return False
    for op in live_ops:
        for ename in op.out_edges:
            e = edges.get(ename)
            if e is not None and int(e.nbytes) > 0:
                if (int(e.nbytes) % (active_doms * lb)) != 0:
                    return False
    for _s, _d, sz in writeback_pairs:
        if int(sz) > 0 and (int(sz) % (active_doms * lb)) != 0:
            return False
    return True


def _estimate_cross_domain_exchange_us(
    cross_edges: Sequence[str],
    live_ops: Sequence[SolvedTileOp],
    edges: Mapping[str, SolvedTileEdge],
    chosen_tiles: Sequence[tuple[str, int, int, int]],
    node: NodeArch,
    active_doms: int,
    *,
    in_bytes: int,
    domain_split_mode: DomainSplitMode,
    input_names: Sequence[str] = (),
) -> float:
    if active_doms <= 1:
        return 0.0
    df = node.die_fabric
    fab = InterconnectFabric.for_single_node(node)
    id_links = fab.inter_die_links_for(0, 0)
    coh_ap = df.coherent_access_path()
    if id_links:
        coh_w_bw = min(float(lk.effective_bw_gbs()) for lk in id_links)
        coh_r_bw = min(float(lk.read_bw_gbs or lk.effective_bw_gbs()) for lk in id_links)
        alpha_fab_us = max(float(lk.latency_us) for lk in id_links)
    elif coh_ap is not None:
        coh_w_bw = max(1.0, float(coh_ap.write_bw_gbs))
        coh_r_bw = max(1.0, float(coh_ap.read_bw_gbs))
        alpha_fab_us = float(coh_ap.latency_ns) * 1e-3
    else:
        coh_w_bw = max(1.0, float(node.total_dram_bw_gbs) * float(node.mem_bw_efficiency))
        coh_r_bw = coh_w_bw
        alpha_fab_us = float(df.cross_die_fence_us)
    l2_dom_bw = max(1.0, float(node.primary_die.l2_bw_gbs))
    l2_dom_cap = max(1, int(node.primary_die.l2_bytes))
    dram_dom_bw = max(1.0, float(node.primary_die.dram_bw_gbs) * float(node.mem_bw_efficiency))
    intra_inv = df.intra_dispatch_invalidates_remote_l2()
    total_xd_us = 0.0
    line_b = max(1, int(df.coherence_line_bytes))
    rep_in_bytes = 0
    if not intra_inv:
        if domain_split_mode == DomainSplitMode.TILE_REPLICATED:
            rep_in_bytes = int(in_bytes)
        elif input_names:
            for nm in input_names:
                e_in = edges.get(nm)
                nb = int(e_in.nbytes) if e_in is not None else 0
                if nb <= 0:
                    continue
                row_sliced_ok = (nb % (active_doms * line_b)) == 0
                if row_sliced_ok:
                    for op in live_ops:
                        if nm not in op.in_edges:
                            continue
                        prog_o = op.tile_program
                        if prog_o is not None and isinstance(prog_o.op, ContractOp):
                            if any(ie == nm and idx > 0 for idx, ie in enumerate(op.in_edges)):
                                row_sliced_ok = False
                                break
                        else:
                            max_op_nb = max((int(edges[ie].nbytes) for ie in op.in_edges if ie in edges), default=nb)
                            if nb != max_op_nb:
                                row_sliced_ok = False
                                break
                if not row_sliced_ok:
                    rep_in_bytes += nb
    if rep_in_bytes > 0 and not intra_inv:
        eff_in_l2 = l2_dom_bw if rep_in_bytes <= l2_dom_cap else dram_dom_bw
        total_xd_us += (
            (float(rep_in_bytes) * float(active_doms - 1) / (coh_r_bw * 1e9))
            + (float(rep_in_bytes) / (eff_in_l2 * 1e9))
        ) * 1e6
    for en in cross_edges:
        e = edges.get(en)
        if e is None or int(e.nbytes) <= 0:
            continue
        b_edge = float(e.nbytes)
        if intra_inv:
            total_xd_us += alpha_fab_us + (b_edge * float(active_doms - 1) / (float(active_doms) * coh_r_bw * 1e9)) * 1e6
        else:
            eff_l2 = l2_dom_bw if b_edge <= float(l2_dom_cap) else dram_dom_bw
            t_replica_pull = (
                alpha_fab_us
                + (b_edge / (float(active_doms) * coh_w_bw * 1e9)) * 1e6
                + (b_edge / (coh_r_bw * 1e9)) * 1e6
                + (b_edge / (eff_l2 * 1e9)) * 1e6
            )
            total_xd_us += t_replica_pull
    return total_xd_us


def solve_persistent_kernel_plan(
    live_ops: Sequence[SolvedTileOp],
    edges: Mapping[str, SolvedTileEdge],
    node: NodeArch,
    *,
    input_names: Sequence[str] = (),
    output_names: Sequence[str] = (),
    writeback_pairs: Sequence[tuple[str, str, int]] = (),
) -> PersistentKernelPlan | None:
    """Jointly solve ``(grid_tgs, num_subgroups, per_op_tiles, domain_execution)`` from ``NodeArch`` occupancy, wave, and multi-domain fabric physics."""
    from .tile_monoid_ir import _evaluate_candidate_plan, is_megakernel_eligible

    if not is_megakernel_eligible(
        live_ops, edges, node,
        input_names=input_names, output_names=output_names, writeback_pairs=writeback_pairs,
    ):
        return None
    cu = node.primary_cu
    df = node.die_fabric
    pl = df.tg_placement
    total_cus = max(1, int(node.total_cus))
    warp_sz = max(1, int(cu.warp_size))
    ws = max(1, int(cu.warp_schedulers))
    max_nsg = min(ws, max(1, int(cu.max_threads_per_tg) // warp_sz))
    min_tile = 16
    dram_bw = max(1.0, float(node.total_dram_bw_gbs) * float(node.mem_bw_efficiency))
    l2_bw = max(1.0, sum(float(d.l2_bw_gbs) for d in node.dies))
    in_bytes = sum(int(edges[nm].nbytes) for nm in input_names if nm in edges)
    out_bytes = sum(int(edges[nm].nbytes) for nm in output_names if nm in edges)
    wb_bytes = sum(int(sz) for s, d, sz in writeback_pairs if sz > 0 and s != d)
    t_io_base = ((2.0 * float(in_bytes + out_bytes) / (dram_bw * 1e9)) + (float(in_bytes + wb_bytes * 2) / (l2_bw * 1e9))) * 1e6
    has_split_k = any(op.attrs.split_stage == SplitStage.PARTIAL for op in live_ops)
    n_nax_ops = sum(
        1 for op in live_ops
        if op.tile_program is not None and isinstance(op.tile_program.op, ContractOp)
        and not op.attrs.split_stage == SplitStage.FINAL
    )
    split_partial_bytes = sum(
        max(1, int(op.tile_program.batch))
        * max(1, int(getattr(op.plan, "split_factor", 1) or 1))
        * max(1, int(op.tile_program.m))
        * max(1, int(op.tile_program.n))
        * 4
        for op in live_ops
        if op.attrs.split_stage == SplitStage.PARTIAL and op.tile_program is not None and op.plan is not None
    )
    max_split_factor = max(
        (
            max(1, int(getattr(op.plan, "split_factor", 1) or 1))
            for op in live_ops
            if op.attrs.split_stage == SplitStage.PARTIAL and op.plan is not None
        ),
        default=1,
    )
    mega_extra_regs = 32 + 4 * min(4, len(live_ops)) + (28 * (n_nax_ops - 1) if (has_split_k and n_nax_ops >= 2) else 0)
    alpha_db = 0.65

    best_plan: PersistentKernelPlan | None = None
    best_cost = math.inf

    written_since_bar: set[str] = set()
    all_written_edges: set[str] = set()
    interior_edges: list[str] = []
    n_op_bars = 0
    for op_b in live_ops:
        in_e = set(op_b.in_edges)
        rw_e = in_e | set(op_b.out_edges)
        for en in (e for e in op_b.in_edges if e in all_written_edges):
            if en not in interior_edges:
                interior_edges.append(en)
        if written_since_bar & rw_e:
            n_op_bars += 1
            written_since_bar.clear()
        written_since_bar.update(op_b.out_edges)
        all_written_edges.update(op_b.out_edges)
    if written_since_bar:
        n_op_bars += 1
    interior_edges_t = tuple(interior_edges)

    for nsg in _pow2_up_to(1, max_nsg):
        threads = nsg * warp_sz
        coop_occ_cap = max(1, min(ws, (int(cu.max_warps_per_cu) // nsg) * 3 // 4))
        occ_body_cache: dict[tuple[int, int, int, int, int, int], float] = {}
        op_cands: list[list[tuple[int, int, int, int, int, float, int, int, Any]]] = []
        valid_nsg = True
        for op in live_ops:
            prog = op.tile_program
            assert prog is not None
            top = prog.op
            cands_i: list[tuple[int, int, int, int, int, float, int, int, Any]] = []
            if isinstance(top, ContractOp) and not op.attrs.split_stage == SplitStage.FINAL:
                M, N, K = int(prog.m), int(prog.n), int(prog.k)
                op_cd = op.plan.exec_codomain if op.plan is not None else ExecCodomain.BF16
                op_bk = int(op.plan.bk) if (op.plan is not None and int(op.plan.bk) > 0) else 64
                op_mode = op.plan.exec_mode if op.plan is not None else ExecutionMode.MMA
                op_sf = max(1, int(getattr(op.plan, "split_factor", 1) or 1)) if op.plan is not None else 1
                s1_share = 0.85 if op.attrs.split_stage == SplitStage.PARTIAL else 1.0
                max_bm = min(128, max(min_tile, 1 << (max(1, M) - 1).bit_length()))
                max_bn = min(128, max(min_tile, 1 << (max(1, N) - 1).bit_length()))
                for bm in _pow2_up_to(min_tile, max_bm):
                    for bn in _pow2_up_to(min_tile, max_bn):
                        p0 = _evaluate_candidate_plan(
                            prog, node, bm, bn, op_bk, 2, nsg, False,
                            split_override=op_sf, exec_mode=op_mode,
                            lowering_isa=LoweringISA.APPLE_NAX, exec_codomain_override=op_cd,
                            extra_regs=mega_extra_regs,
                        )
                        if p0 is None:
                            continue
                        safe_occ = max(1, min(int(p0.active_tgs_per_cu), coop_occ_cap))
                        n_tiles = max(1, int(prog.batch)) * math.ceil(M / bm) * math.ceil(N / bn) * op_sf
                        body_us = max(0.05, (float(p0.est_us) - float(node.launch_alpha_us)) * s1_share)
                        cands_i.append((bm, bn, op_bk, n_tiles, safe_occ, body_us, safe_occ, int(p0.sram_bytes), (prog, op_mode, op_cd, op_sf, s1_share)))
            elif op.attrs.split_stage == SplitStage.FINAL:
                numel = max(1, int(prog.batch) * int(prog.m) * int(prog.n))
                body_us = max(0.05, float(op.est_us) - float(node.launch_alpha_us))
                safe_occ = max(1, min(max(1, int(cu.max_warps_per_cu) // nsg), coop_occ_cap))
                n_tiles = max(1, math.ceil(numel / max(1, threads)))
                cands_i.append((0, 0, 0, n_tiles, safe_occ, body_us, safe_occ, 0, None))
            else:
                numel = int(dict(prog.metadata).get("numel", max(1, int(prog.batch) * int(prog.m) * int(prog.n))))
                p = _evaluate_candidate_plan(
                    prog, node, 16, min(64, max(1, int(prog.n))), min(64, max(1, int(prog.k))),
                    1, nsg, False, split_override=1, exec_mode=ExecutionMode.VECTOR, lowering_isa=LoweringISA.APPLE_SIMT,
                    extra_regs=mega_extra_regs,
                )
                body_us = max(0.05, (float(p.est_us) - float(node.launch_alpha_us)) if p is not None else ((float(numel) * 4.0 / (l2_bw * 1e9)) * 1e6))
                safe_occ = max(1, min(int(p.active_tgs_per_cu) if p is not None else max(1, int(cu.max_warps_per_cu) // nsg), coop_occ_cap))
                n_tiles = max(1, math.ceil(numel / max(1, threads))) if isinstance(top, PointwiseOp) else max(1, int(prog.batch) * int(prog.m))
                cands_i.append((0, 0, 0, n_tiles, safe_occ, body_us, safe_occ, int(p.sram_bytes) if p is not None else 0, None))
            if not cands_i:
                valid_nsg = False
                break
            op_cands.append(cands_i)
        if not valid_nsg:
            continue

        max_g_nsg = min(total_cus * max(c[4] for c in cands_i) for cands_i in op_cands)
        ec = df.execution_contract
        n_coh = max(1, int(df.coherence_domains))
        coh_vol = df.coherent_access_volatile()
        die0_cus = max(1, int(node.dies[0].cus_per_die) if node.dies else (total_cus // n_coh))
        can_bind_single = n_coh > 1 and ec.supports_domain_binding
        single_dom_cap = df.max_single_domain_tgs()
        pinned_single_cap = df.max_pinned_single_domain_tgs(die0_cus, max(c[4] for cands_i in op_cands for c in cands_i)) if can_bind_single else 0
        stripe_cycle_tgs = max(1, int(pl.block_tgs) * max(1, len(pl.cycle)))
        g_crit: set[int] = {max(1, min(total_cus, max_g_nsg)), max_g_nsg}
        if single_dom_cap > 0:
            g_crit.add(max(1, min(single_dom_cap, max_g_nsg)))
        if pinned_single_cap > 0:
            for k_d in range(1, (min(pinned_single_cap, max_g_nsg) // die0_cus) + 1):
                g_crit.add(k_d * die0_cus)
        if n_coh > 1 and stripe_cycle_tgs > 1:
            for k_cy in range(1, min(max_g_nsg, 2 * total_cus) // stripe_cycle_tgs + 1):
                g_crit.add(k_cy * stripe_cycle_tgs)
        for k_cu in range(1, (max_g_nsg // total_cus) + 1):
            g_crit.add(k_cu * total_cus)
        for cands_i in op_cands:
            for c in cands_i:
                g_crit.add(max(1, min(c[3], max_g_nsg)))

        for G in sorted(g_crit):
            if G < 1 or G > max_g_nsg:
                continue
            geom_list: list[tuple[str, tuple[int, ...], int, int, tuple[int, ...], str]] = []
            unp_counts = df.domain_tg_counts(G)
            unp_act = sum(1 for c in unp_counts if c > 0)
            geom_list.append(("unpinned", unp_counts, unp_act, total_cus, (), "none"))
            if can_bind_single and (not has_split_k) and G <= min(pinned_single_cap, max_g_nsg):
                pin1_ids = df.domain_binding_ids_for(1)
                if pin1_ids:
                    pin1_counts = (G,) + (0,) * (n_coh - 1)
                    if unp_act > 1:
                        geom_list.append(("pinned_single", pin1_counts, 1, die0_cus, pin1_ids, ec.domain_binding_recipe))
            if n_coh > 1 and ec.supports_independent_domain_megakernels and G >= n_coh:
                md_ids = df.domain_binding_ids_for(n_coh)
                md_counts = tuple((G + n_coh - 1 - d_i) // n_coh for d_i in range(n_coh))
                md_act = sum(1 for c in md_counts if c > 0)
                if md_act > 1 and len(md_ids) == md_act:
                    geom_list.append(("multi_dispatch", md_counts, md_act, total_cus, md_ids, ec.domain_binding_recipe))

            for geom_kind, dom_counts, active_doms, eff_cus, bind_ids, bind_recipe in geom_list:
                nz_doms = [c for c in dom_counts if c > 0]
                imbalance_scale = (float(max(nz_doms)) * float(active_doms) / float(max(1, sum(nz_doms)))) if active_doms > 1 else 1.0
                occ_g_cap = max(1, G // max(1, eff_cus))
                active_die_objs = tuple(
                    node.dies[d_i] for d_i, c_d in enumerate(dom_counts) if c_d > 0 and d_i < len(node.dies)
                )
                eval_node = (
                    dc_replace(node, dies=active_die_objs)
                    if (active_doms < n_coh and active_die_objs and len(active_die_objs) < len(node.dies))
                    else node
                )
                eval_cus = max(1, int(eval_node.total_cus))
                if eval_node is not node:
                    act_dram = max(1.0, float(eval_node.total_dram_bw_gbs) * float(eval_node.mem_bw_efficiency))
                    act_l2 = max(1.0, float(sum(d.l2_bw_gbs for d in eval_node.dies)))
                    eff_t_io = ((2.0 * float(in_bytes + out_bytes) / (act_dram * 1e9)) + (float(in_bytes + wb_bytes * 2) / (act_l2 * 1e9))) * 1e6
                else:
                    eff_t_io = t_io_base

                tile_modes: tuple[bool, ...] = (False, True) if active_doms > 1 else (False,)
                for prefer_row_local in tile_modes:
                    chosen_tiles: list[tuple[str, int, int, int]] = []
                    chosen_sram = 0
                    feasible_g = True
                    comp_us = 0.0
                    for op_idx, (op, cands_i) in enumerate(zip(live_ops, op_cands)):
                        prog_i = op.tile_program
                        r_dom_req = (int(prog_i.m) // active_doms) if (prefer_row_local and prog_i is not None and isinstance(prog_i.op, ContractOp) and int(prog_i.m) > 0 and (int(prog_i.m) % active_doms) == 0) else 0
                        best_op_us = math.inf
                        best_tie: tuple[int, int, int] = (-1, -10**9, -1)
                        best_c: tuple[int, int, int, int, int, float, int, int, Any] | None = None
                        for c in cands_i:
                            bm, bn, bk, n_tiles, safe_occ, body_us, raw_occ, sram_b, eval_ctx = c
                            if prefer_row_local and r_dom_req > 0 and bm > 0 and (r_dom_req % bm) != 0:
                                continue
                            if G > eff_cus * safe_occ:
                                continue
                            if any(
                                dom_counts[d_i] > (node.dies[d_i].cus_per_die if d_i < len(node.dies) else max(1, total_cus // max(1, len(dom_counts)))) * safe_occ
                                for d_i in range(len(dom_counts))
                            ):
                                continue
                            eff_body = body_us
                            need_reeval = (eval_node is not node) or (n_tiles > G and occ_g_cap < safe_occ)
                            if eval_ctx is not None and need_reeval:
                                ck = (op_idx, bm, bn, bk, min(occ_g_cap, safe_occ), active_doms)
                                cached_b = occ_body_cache.get(ck)
                                if cached_b is None:
                                    c_prog, c_mode, c_cd, c_sf, c_s1_sh = eval_ctx
                                    p_g = _evaluate_candidate_plan(
                                        c_prog, eval_node, bm, bn, bk, 2, nsg, False,
                                        split_override=c_sf, exec_mode=c_mode,
                                        lowering_isa=LoweringISA.APPLE_NAX, exec_codomain_override=c_cd,
                                        extra_regs=mega_extra_regs, max_occ_per_cu=min(occ_g_cap, safe_occ),
                                    )
                                    cached_b = max(0.05, (float(p_g.est_us) - float(eval_node.launch_alpha_us)) * c_s1_sh) if p_g is not None else body_us
                                    occ_body_cache[ck] = cached_b
                                eff_body = cached_b
                            elif eval_node is not node:
                                bw_frac = max(1e-3, float(eval_node.total_dram_bw_gbs) / max(1.0, float(node.total_dram_bw_gbs)))
                                eff_body = body_us / bw_frac
                            cu_slots0 = max(1, math.ceil(n_tiles / eval_cus) * eval_cus)
                            we0 = min(1.0, n_tiles / float(eval_cus)) if n_tiles < eval_cus else (n_tiles / float(cu_slots0))
                            active_cus = max(1, min(G, eff_cus))
                            we_g = we0 if n_tiles <= active_cus else (we0 * min(1.0, float(active_cus) / float(eval_cus)))
                            ws_ov_us = (
                                ((2.0 * float(cu.barrier_latency_cycles) + 4.0) / (max(0.5, float(cu.clock_ghz)) * 1e3))
                                * float(math.ceil(n_tiles / float(G)))
                                if (n_tiles > G and G > 1)
                                else 0.0
                            )
                            adj_us = (eff_body * (we0 / max(1e-3, we_g)) * imbalance_scale) + ws_ov_us
                            tie_k = (safe_occ, -sram_b, bm)
                            if adj_us < best_op_us - 1e-3 * max(1.0, best_op_us) or (
                                abs(adj_us - best_op_us) <= 1e-3 * max(1.0, best_op_us) and tie_k > best_tie
                            ):
                                best_op_us = adj_us
                                best_tie = tie_k
                                best_c = c
                        if best_c is None:
                            feasible_g = False
                            break
                        comp_us += best_op_us
                        chosen_sram = max(chosen_sram, int(best_c[7]))
                        chosen_tiles.append((op.op_id, best_c[0], best_c[1], best_c[2]))
                    if feasible_g and chosen_sram > 0:
                        sram_occ = max(1, int(cu.sram_bytes) // chosen_sram)
                        if G > eff_cus * sram_occ:
                            feasible_g = False
                    if not feasible_g:
                        continue

                    if active_doms <= 1:
                        bar_us = _persistent_barrier_us(node, G, cross_domain=False)
                        n_bars = n_op_bars + (1 if in_bytes > 0 else 0) + (1 if wb_bytes > 0 else 0)
                        cand_modes: list[tuple[KernelExecutionMode, bool, str, tuple[str, ...], str, float, float, float, bool]] = [
                            (KernelExecutionMode.SINGLE_DOMAIN, False, "none", (), "domain", float(n_bars) * bar_us, 0.0, alpha_db, False),
                        ]
                    else:
                        row_local = (not has_split_k) and _can_row_partition_across_domains(
                            live_ops, edges, chosen_tiles, active_doms, int(df.coherence_line_bytes),
                            writeback_pairs=writeback_pairs,
                        )
                        if prefer_row_local and not row_local:
                            continue
                        dom_split = DomainSplitMode.ROW_LOCAL if row_local else DomainSplitMode.TILE_REPLICATED
                        xd_edges = () if row_local else interior_edges_t
                        sync_mode = "device_invalidating" if df.intra_dispatch_invalidates_remote_l2() else ("domain" if row_local else "device_coherent")
                        bar_dom_us = _persistent_barrier_us(node, max(dom_counts), cross_domain=False)
                        bar_xd_us = _persistent_barrier_us(node, G, cross_domain=True)
                        has_phase3 = (wb_bytes > 0) or (out_bytes > 0)
                        out_edge_set = set(edges.keys()) - set(input_names)
                        wb_aliases_out = any(d_nm in out_edge_set and sz > 0 for _s_nm, d_nm, sz in writeback_pairs)
                        ing_bar_us = (bar_xd_us if df.intra_dispatch_invalidates_remote_l2() else bar_dom_us) if in_bytes > 0 else 0.0
                        wb_pub_bar_us = (bar_dom_us if row_local else bar_xd_us) if wb_aliases_out else 0.0
                        t_bar_common = (
                            bar_xd_us
                            + ing_bar_us
                            + float(n_op_bars) * (bar_dom_us if row_local else bar_xd_us)
                            + wb_pub_bar_us
                            + (bar_xd_us if has_phase3 else 0.0)
                        )
                        t_xd_us = _estimate_cross_domain_exchange_us(
                            xd_edges, live_ops, edges, chosen_tiles, node, active_doms,
                            in_bytes=in_bytes, domain_split_mode=dom_split, input_names=input_names,
                        )
                        if split_partial_bytes > 0 and dom_split == DomainSplitMode.TILE_REPLICATED and not df.intra_dispatch_invalidates_remote_l2():
                            # Uncached system_coherent.volatile FP32 partial-sum write+read + cross-die drain/invalidate per split slice
                            t_xd_us += (2.0 * float(split_partial_bytes) / (max(1.0, dram_bw * 0.15) * 1e9)) * 1e6 + 2.0 * float(max_split_factor) * bar_xd_us
                        cand_modes = []
                        if geom_kind == "unpinned" and ec.single_dispatch_spans_domains:
                            needs_prb = pl.mapping_kind == MappingKind.HARDWARE_PROBE
                            probe_tax = (0.05 * bar_xd_us) if needs_prb else 0.0
                            cand_modes.append((KernelExecutionMode.DIE_PARTITIONED, True, dom_split, xd_edges, sync_mode, t_bar_common + probe_tax, t_xd_us, alpha_db, needs_prb))
                        elif geom_kind == "multi_dispatch" and ec.supports_independent_domain_megakernels:
                            alpha_md = alpha_db + float(active_doms) * (float(node.launch_alpha_us) / 256.0)
                            cand_modes.append((KernelExecutionMode.MULTI_DISPATCH_DOMAIN, True, dom_split, xd_edges, sync_mode, t_bar_common, t_xd_us, alpha_md, False))

                    for exec_mode, dom_part, dom_split, xd_edges, sync_mode, t_bar_us, t_xd_us, eff_alpha, req_probe in cand_modes:
                        total_us = eff_alpha + eff_t_io + t_bar_us + t_xd_us + comp_us
                        if total_us < best_cost:
                            best_cost = total_us
                            best_plan = PersistentKernelPlan(
                                grid_tgs=G,
                                num_subgroups=nsg,
                                threads_per_tg=threads,
                                op_tile_shapes=tuple(chosen_tiles),
                                est_total_us=round(total_us, 4),
                                max_coresident_tgs=max_g_nsg,
                                active_domains=active_doms,
                                domain_tg_counts=dom_counts,
                                domain_partitioned=dom_part,
                                execution_mode=exec_mode,
                                domain_split_mode=dom_split,
                                cross_domain_edges=xd_edges,
                                sync_mode=sync_mode,
                                domain_binding_recipe=bind_recipe,
                                domain_binding_ids=bind_ids,
                                coherent_access_volatile=coh_vol,
                                entry_probe_required=req_probe,
                            )
    return best_plan


def solve_execution_lowering_plan(
    final_ops: Sequence[SolvedTileOp],
    op_plans: Mapping[str, OpConcurrencyPlan],
    absorbed_ops: Mapping[str, str],
    node: NodeArch,
    *,
    final_edges: Mapping[str, SolvedTileEdge] | None = None,
    world_size: int = 1,
    writeback_pairs: Sequence[tuple[str, str, int]] = (),
    persistent_in_edges: Sequence[str] = (),
    est_makespan_us: float | None = None,
) -> ExecutionLoweringPlan:
    live_ops = tuple(op for op in final_ops if op.op_id not in absorbed_ops)
    has_host_copro = any(op.lowering_isa in (LoweringISA.APPLE_ANE, LoweringISA.APPLE_SME2) for op in live_ops)
    uses_indirect = any(
        (op.tile_program is not None and op.tile_program.indirect_domain is not None)
        or (op.attrs.indirect_grid_edge is not None)
        for op in live_ops
    )
    num_streams = len({p.stream_id for p in op_plans.values()} | {0})
    supports_apple_mega = node.supports_isa(LoweringISA.APPLE_NAX) and node.supports_isa(LoweringISA.APPLE_SIMT)
    # Checklist 01 L35: Do NOT forcibly disable PERSISTENT_ICB / PERSISTENT_MEGAKERNEL solely because
    # num_streams > 1 or multi-rank transfers exist; persistent ICB/megakernel executes across quotient
    # streams without splitting into per-signal host MTLCommandBuffers!
    can_persistent = not uses_indirect and bool(live_ops)
    edges_m = final_edges or {}
    wb_in_names = {d for _s, d, sz in writeback_pairs if sz > 0} | {str(e) for e in persistent_in_edges}
    in_names = tuple(k for k, e in edges_m.items() if e.is_input and not e.is_weight and k not in wb_in_names)
    out_names = tuple(k for k, e in edges_m.items() if e.is_output)
    has_standalone_xfer = any(isinstance(_solved_op_tile_op(op), TransferOp) for op in live_ops)
    mega_plan = (
        solve_persistent_kernel_plan(
            live_ops, edges_m, node,
            input_names=in_names, output_names=out_names, writeback_pairs=writeback_pairs,
        )
        if (can_persistent and supports_apple_mega and not has_host_copro and not has_standalone_xfer and bool(edges_m))
        else None
    )
    est_comp = (
        max(0.05, float(est_makespan_us))
        if (est_makespan_us is not None and float(est_makespan_us) > 0.0)
        else sum(max(0.05, float(op.est_us) - float(node.launch_alpha_us)) for op in live_ops)
    )
    in_b = sum(int(edges_m[nm].nbytes) for nm in in_names if nm in edges_m)
    out_b = sum(int(edges_m[nm].nbytes) for nm in out_names if nm in edges_m)
    wb_b = sum(int(sz) for s, d, sz in writeback_pairs if sz > 0 and s != d)
    dram_bw_icb = max(1.0, float(node.total_dram_bw_gbs) * float(node.mem_bw_efficiency))
    wb_icb_us = (2.0 * float(wb_b) / (dram_bw_icb * 1e9)) * 1e6 if wb_b > 0 else 0.0
    inv_sync = node.die_fabric.invalidating_sync_primitive()
    icb_stage_alpha = (float(inv_sync.latency_us) + float(inv_sync.host_alpha_us)) if inv_sync is not None else float(node.launch_alpha_us)
    n_icb_stages = len(live_ops) + (1 if in_b > 0 else 0) + (1 if out_b > 0 else 0) + (1 if wb_b > 0 else 0) + 1
    icb_disp_us = icb_stage_alpha * float(n_icb_stages)
    t_icb_est = 0.65 + est_comp + wb_icb_us + icb_disp_us
    # Persistent megakernel vs persistent ICB vs direct CB selected strictly by modeled cost
    # (zero num_streams > 1 transport gates!).
    use_mega = mega_plan is not None and float(mega_plan.est_total_us) <= t_icb_est
    transport = _EXEC_TRANSPORT_TABLE[(has_host_copro, supports_apple_mega, can_persistent, use_mega)]
    first_is_xfer = bool(live_ops) and world_size > 1 and isinstance(_solved_op_tile_op(live_ops[0]), TransferOp)
    trigger = TriggerSource.RDMA_EPOCH if first_is_xfer else TriggerSource.CPU_SLC_DOORBELL
    watchdog_budget_us = 2_000_000.0
    if transport is ExecutionTransport.PERSISTENT_MEGAKERNEL and mega_plan is not None:
        disp_ov = _persistent_barrier_us(node, mega_plan.grid_tgs, cross_domain=(mega_plan.active_domains > 1)) * float(len(live_ops))
        eff_comp = max(0.0, float(mega_plan.est_total_us) - disp_ov - 0.65)
    else:
        disp_ov = icb_disp_us
        eff_comp = est_comp
    trig_ov = 0.0 if trigger is TriggerSource.RDMA_EPOCH else (0.65 if transport in (ExecutionTransport.PERSISTENT_MEGAKERNEL, ExecutionTransport.PERSISTENT_ICB) else 32.0)
    win = max(64, min(2048, int(watchdog_budget_us / max(eff_comp + disp_ov + trig_ov, 10.0))))
    bar_mask = tuple(bool(op_plans[op.op_id].barrier_before) for op in live_ops if op.op_id in op_plans)
    return ExecutionLoweringPlan(
        transport=transport, trigger=trigger, watchdog_budget_us=watchdog_budget_us,
        batch_window_steps=win, icb_barrier_mask=bar_mask,
        est_step_compute_us=round(eff_comp, 4), est_dispatch_overhead_us=round(disp_ov, 4),
        est_trigger_overhead_us=round(trig_ov, 4), uses_indirect_dispatch=uses_indirect,
        has_host_coprocessor=has_host_copro, num_streams=num_streams,
        persistent_kernel_plan=(mega_plan if transport is ExecutionTransport.PERSISTENT_MEGAKERNEL else None),
    )


def compute_transfer_slab_bytes(
    sop: SolvedTileOp,
    cex: Any,
    *,
    enbytes: Mapping[str, int],
    node: NodeArch,
    world_size: int,
    eff_dma_caps: Any = None,
) -> int:
    """Compute exact full transport slab footprint (payloads + per-peer RX + gens + flags + relays)."""
    edge_b = max((int(enbytes.get(e, 0)) for e in (*sop.in_edges, *sop.out_edges)), default=0)
    if edge_b <= 0:
        return 0
    is_apple = node.supports_isa(LoweringISA.APPLE_NAX) or node.memory_model == MemoryModel.UNIFIED_ZERO_COPY
    stages_c = tuple(getattr(cex, "stages", ()) or ()) if cex is not None else ()
    if is_apple:
        # Matches Mesh0AotSession.register_crossing exact page-table layout (16 KiB pages, gen_slots)
        pg = 16384
        gens = int(getattr(eff_dma_caps, "gen_slots", 2) or 2)
        tot_b = 0
        for st_c in (stages_c or (None,)):
            tx_p = max(1, int(getattr(st_c, "tx_pages", 0) or ((edge_b + pg - 1) // pg)))
            sh_p = max(1, int(getattr(st_c, "shard_pages", 0) or tx_p))
            sc_c = max(1, int(getattr(st_c, "strip_count", 1) or 1))
            n_rx = max(1, world_size - 1)
            n_relays = len(tuple(getattr(st_c, "route_edges", ()) or ())) if st_c is not None else 0
            per_gen = (
                (tx_p + 1 + max(1, n_rx) + n_rx * sh_p + n_relays * (sh_p + 1)) * pg
                + 4 * pg
                + sc_c * 4096
            )
            tot_b += pg + gens * per_gen
        return ((tot_b + pg - 1) // pg) * pg
    # SM120 IPC/NIC page-table footprint: per-stage tx_seq, tx_done, max_in_deg * (rx_buf + flag + aux + aux_flag + rx_seq)
    def _a256(x: int) -> int:
        return ((int(x) + 255) // 256) * 256
    tot_sm = 0
    for st_c in (stages_c or (None,)):
        st_b = max(edge_b, int(getattr(st_c, "shard_bytes", 0) or 0))
        fls = tuple(getattr(st_c, "flow_slices", ()) or ()) if st_c is not None else ()
        deg_map: dict[int, set[int]] = {}
        for fl in fls:
            if int(fl.src_rank) != int(fl.dst_rank):
                deg_map.setdefault(int(fl.dst_rank), set()).add(int(fl.src_rank))
        rhg_c = (getattr(st_c, "routing_hypergraph", None) if st_c is not None else None) or (getattr(cex, "routing_hypergraph", None) if cex is not None else None)
        phys_in_set: dict[int, set[int]] = {}
        phys_in_cnt: dict[int, int] = {}
        if rhg_c is not None:
            for hop_c in (getattr(rhg_c, "hops", ()) or ()):
                u_c = int(hop_c.src.node_id)
                v_c = int(hop_c.dst.node_id)
                if u_c != v_c:
                    phys_in_set.setdefault(v_c, set()).add(u_c)
                    phys_in_cnt[v_c] = phys_in_cnt.get(v_c, 0) + 1
        max_in_d = max(
            max((len(v) for v in deg_map.values()), default=0),
            max((len(v) for v in phys_in_set.values()), default=0),
            max(phys_in_cnt.values(), default=0),
            max(1, world_size - 1) if (not deg_map and not phys_in_set) else 1,
        )
        q_p_c = getattr(st_c, "quotient_plan", None) if st_c is not None else None
        n_qb_c = max(1, int(getattr(q_p_c, "total_groups", 0) or getattr(st_c, "strip_count", 1) or 1))
        st_b_eff = _a256(st_b + n_qb_c * 16)
        sub2d_b = 2 * (_a256(st_b) + n_qb_c * 256)
        monoid_unp_b = max_in_d * (_a256(st_b * 2) + n_qb_c * 256)
        tot_sm += (
            _a256(1024) + _a256(1024)
            + max_in_d * (st_b_eff + _a256(1024) + st_b_eff + _a256(1024) + _a256(1024))
            + sub2d_b + monoid_unp_b
        )
    return _a256(tot_sm)


def _lookup_weight_codec(edge_name: str, weight_codecs: Mapping[str, CodecExpr], *, val: IRValue | None = None, node_attrs: NodeAnnotations | None = None) -> CodecExpr | None:
    if (wc := weight_codecs.get(edge_name)) is not None: return wc
    if val is not None and val.tied_param_id and (wc := weight_codecs.get(val.tied_param_id)) is not None: return wc
    if node_attrs is not None and isinstance((wkey := node_attrs.weight_key), str) and wkey and (wc := weight_codecs.get(wkey)) is not None: return wc
    return next((weight_codecs[edge_name[len(p):]] for p in ("p_", "b_", "c_", "l__self___") if edge_name.startswith(p) and edge_name[len(p):] in weight_codecs), None)


def _extract_outer_transforms(expr: CodecExpr) -> tuple[CodecExpr, tuple[OrthoWrap | DiagonalGauge, ...]]:
    """Peel outer ``OrthoWrap`` / ``DiagonalGauge`` frames in exact non-commuting outer-to-inner order."""
    transforms: list[OrthoWrap | DiagonalGauge] = []
    cur: CodecExpr = expr
    while isinstance(cur, (OrthoWrap, DiagonalGauge)):
        transforms.append(cur)
        cur = cur.inner
    return cur, tuple(transforms)


def _rewrap_codec_transforms(core: CodecExpr, *, transforms: Sequence[OrthoWrap | DiagonalGauge]) -> CodecExpr:
    out: CodecExpr = core
    for tr in reversed(transforms):
        if isinstance(tr, DiagonalGauge):
            out = DiagonalGauge(out, alpha=float(tr.alpha), folded_into_norm=bool(tr.folded_into_norm), norm_codec=tr.norm_codec, fused_inline=bool(tr.fused_inline))
        else:
            out = OrthoWrap(tr.basis, out, is_transposed=bool(tr.is_transposed))
    return out


def _rewrite_factored_low_rank_contracts(
    ir_graph: MeshIRGraph,
    *,
    edge_codec_constraints: Mapping[str, Sequence[CodecExpr]] | None,
) -> tuple[MeshIRGraph, dict[str, tuple[CodecExpr, ...]] | None, dict[str, dict[str, Any]]]:
    """Lower ``SubspaceSplitSum`` & ``ResidualCode(rank_r > 0)`` contracts via ``to_bilinear_terms`` into two-stage factored contractions.

    Rewrites ``Y = Contract(X, W)`` where ``W = W_base + U @ V`` into:
      1. ``Y_base = Contract(X, W_base)``
      2. ``Z      = Contract(X, V)``        (shape ``[..., M, r_pad]``)
      3. ``Y_lr   = Contract(Z, U)``        (shape ``[..., M, N]``)
      4. ``Y      = Y_base + Y_lr``
    preserving outer ``OrthoWrap`` / ``DiagonalGauge`` frames on ``W_base`` and ``V`` so ``X`` shares one basis.
    """
    eff_c: dict[str, tuple[CodecExpr, ...]] | None = (
        {k: tuple(v) for k, v in edge_codec_constraints.items()} if edge_codec_constraints is not None else None
    )
    new_vals = dict(ir_graph.values)
    new_nodes: list[IRNode] = []
    factored_map: dict[str, dict[str, Any]] = dict(ir_graph.metadata.get("factored_low_rank_weights", {}) or {})
    rewritten_w_edges: set[str] = set()
    changed = False

    for idx, nd in enumerate(ir_graph.nodes):
        if not (isinstance(nd.op, ContractOp) and len(nd.inputs) >= 2 and len(nd.outputs) == 1 and nd.inputs[0] is not None and nd.inputs[1] is not None and nd.outputs[0] is not None):
            new_nodes.append(nd)
            continue
        x_nm, w_nm, y_nm = nd.inputs[0], nd.inputs[1], nd.outputs[0]
        w_iv, x_iv, y_iv = new_vals.get(w_nm), new_vals.get(x_nm), new_vals.get(y_nm)
        if w_iv is None or x_iv is None or y_iv is None or len(w_iv.shape) != 2 or len(x_iv.shape) < 2:
            new_nodes.append(nd)
            continue
        wc_raw: Any = w_iv.codec_expr or nd.attrs.weight_codec or nd.attrs.codec_expr
        if wc_raw is None and eff_c and w_nm in eff_c and len(eff_c[w_nm]) == 1:
            wc_raw = eff_c[w_nm][0]
        if not isinstance(wc_raw, CodecExpr):
            new_nodes.append(nd)
            continue
        n_dim, k_dim = int(w_iv.shape[0]), int(w_iv.shape[1])
        if n_dim < 2 or k_dim < 64:
            new_nodes.append(nd)
            continue
        bterms = to_bilinear_terms(wc_raw, total_width=k_dim)
        if not any(isinstance(t.support, LowRankSupport) and t.support.rank > 0 for t in bterms.terms):
            new_nodes.append(nd)
            continue
        core, outer_transforms = _extract_outer_transforms(wc_raw)
        if not isinstance(core, (SubspaceSplitSum, ResidualCode)) or int(core.rank_r) <= 0:
            new_nodes.append(nd)
            continue

        changed = True
        r_eff = max(1, min(int(core.rank_r), min(n_dim, k_dim) - 1))
        r_pad = ((r_eff + 63) // 64) * 64
        base_inner = core.complement if isinstance(core, SubspaceSplitSum) else core.base
        lr_inner = core.subspace if isinstance(core, SubspaceSplitSum) else core.residual
        from .codec_algebra import is_forbidden_dense_int8_codec
        if is_forbidden_dense_int8_codec(base_inner):
            base_inner = ATOM_WIRE_BF16
        if is_forbidden_dense_int8_codec(lr_inner):
            lr_inner = ATOM_WIRE_BF16
        base_codec = _rewrap_codec_transforms(base_inner, transforms=outer_transforms)
        v_codec = _rewrap_codec_transforms(lr_inner, transforms=outer_transforms)
        u_codec = lr_inner
        nid = str(nd.attrs.node_id or f"lr_{idx}")
        w_base_nm, w_v_nm, w_u_nm = f"{w_nm}__lr_base", f"{w_nm}__lr_v", f"{w_nm}__lr_u"
        y_base_nm, z_lr_nm, y_lr_nm = f"{y_nm}__lr_base", f"{y_nm}__lr_z", f"{y_nm}__lr_uv"

        elem_b = 4 if int(y_iv.mg_dtype) == MG_DTYPE_F32 else 2
        batch_dims = tuple(int(d) for d in x_iv.shape[:-2])
        m_dim = int(x_iv.shape[-2])
        b_prod = math.prod(batch_dims) if batch_dims else 1
        z_sh = (*batch_dims, m_dim, r_pad)
        y_sh = tuple(int(d) for d in y_iv.shape)
        if w_nm not in factored_map:
            new_vals[w_base_nm] = IRValue(w_base_nm, (n_dim, k_dim), w_iv.mg_dtype, n_dim * k_dim * 2, buf_kind=MG_BUF_WEIGHT, codec_expr=base_codec)
            new_vals[w_v_nm] = IRValue(w_v_nm, (r_pad, k_dim), w_iv.mg_dtype, r_pad * k_dim * 2, buf_kind=MG_BUF_WEIGHT, codec_expr=v_codec)
            new_vals[w_u_nm] = IRValue(w_u_nm, (n_dim, r_pad), w_iv.mg_dtype, n_dim * r_pad * 2, buf_kind=MG_BUF_WEIGHT, codec_expr=u_codec)
        new_vals[y_base_nm] = IRValue(y_base_nm, y_sh, y_iv.mg_dtype, b_prod * m_dim * n_dim * elem_b, buf_kind=MG_BUF_ARENA)
        new_vals[z_lr_nm] = IRValue(z_lr_nm, z_sh, y_iv.mg_dtype, b_prod * m_dim * r_pad * elem_b, buf_kind=MG_BUF_ARENA)
        new_vals[y_lr_nm] = IRValue(y_lr_nm, y_sh, y_iv.mg_dtype, b_prod * m_dim * n_dim * elem_b, buf_kind=MG_BUF_ARENA)

        extra_in = [inp for inp in nd.inputs[2:] if inp is not None]
        base_attrs = nd.attrs.updated(node_id=f"{nid}__lr_base", weight_codec=base_codec, codec_expr=None, epilogue_ops=None, activation=None)
        v_attrs = base_attrs.updated(node_id=f"{nid}__lr_v", weight_codec=v_codec)
        u_attrs = base_attrs.updated(node_id=f"{nid}__lr_u", weight_codec=u_codec)
        add_attrs = NodeAnnotations(node_id=f"{nid}__lr_add", epilogue_ops=nd.attrs.epilogue_ops, activation=nd.attrs.activation)

        m_tot = b_prod * m_dim
        new_nodes.extend([
            IRNode(MG_OP_LINEAR, nd.mg_dtype, [x_nm, w_base_nm, *extra_in], [y_base_nm], u=[m_tot, n_dim, k_dim, 0, 0, 0, 0, 0], attrs=base_attrs, op=nd.op),
            IRNode(MG_OP_LINEAR, nd.mg_dtype, [x_nm, w_v_nm], [z_lr_nm], u=[m_tot, r_pad, k_dim, 0, 0, 0, 0, 0], attrs=v_attrs, op=ContractOp()),
            IRNode(MG_OP_LINEAR, nd.mg_dtype, [z_lr_nm, w_u_nm], [y_lr_nm], u=[m_tot, n_dim, r_pad, 0, 0, 0, 0, 0], attrs=u_attrs, op=ContractOp()),
            IRNode(MG_OP_ELEMENTWISE, nd.mg_dtype, [y_base_nm, y_lr_nm], [y_nm], u=[b_prod * m_dim * n_dim, MG_EW_ADD, 0, 0, 0, 0, 0, 0], attrs=add_attrs, op=PointwiseOp(ScalarBinary(ScalarBinaryOp.ADD, ScalarVar("x"), ScalarVar("y")))),
        ])
        factored_map[w_nm] = {
            "orig_edge": w_nm,
            "base_edge": w_base_nm,
            "v_edge": w_v_nm,
            "u_edge": w_u_nm,
            "rank_r": r_eff,
            "r_pad": r_pad,
            "expr": wc_raw,
            "base_codec": base_codec,
            "v_codec": v_codec,
            "u_codec": u_codec,
            "kind": "subspace" if isinstance(core, SubspaceSplitSum) else "residual",
            "mmse_gauge": bool(getattr(core, "mmse_gauge", False)),
        }
        rewritten_w_edges.add(w_nm)
        if eff_c is not None:
            eff_c[w_base_nm] = (base_codec,)
            eff_c[w_v_nm] = (v_codec,)
            eff_c[w_u_nm] = (u_codec,)

    if not changed:
        return ir_graph, eff_c, factored_map
    still_used = {inp for n_cur in new_nodes for inp in n_cur.inputs if inp is not None}
    for orig_w in list(factored_map):
        if orig_w not in still_used:
            new_vals.pop(orig_w, None)
            if eff_c is not None and orig_w in rewritten_w_edges:
                eff_c.pop(orig_w, None)
    new_md = {**ir_graph.metadata, "factored_low_rank_weights": factored_map}
    return ir_graph.derive(values=new_vals, nodes=new_nodes, metadata=new_md, pass_name="compile_to_solved_tile_graph.rewrite_factored_low_rank"), eff_c, factored_map


def _bind_weight_codecs_to_graph(ir_graph: MeshIRGraph, weight_codecs: Mapping[str, CodecExpr], *, pinned_edge_states: Mapping[str, PhysicalEdgeRepr] | None = None) -> MeshIRGraph:
    if not weight_codecs: return ir_graph
    new_values, updated_weights, new_nodes, changed = dict(ir_graph.values), {}, [], False

    def _bind_val(we: str, wc: CodecExpr, k_hint: int = 0) -> bool:
        is_z = _is_zero_codec_expr(wc)
        if is_z:
            desc, basis_obj, in_had, mg_dt = CodecDescriptor(AtomId.ZERO, ScaleFmt.NONE, BasisKind.IDENTITY), IDENTITY_BASIS, False, 0
        else:
            basis_obj, in_had, _ = _codec_basis_and_gauge(wc)
            leaf = _codec_leaf(wc)
            desc = lower_expr_to_descriptor(wc) or lower_expr_to_descriptor(leaf) or CodecDescriptor(AtomId.INT8_SYM if in_had else AtomId.BF16, ScaleFmt.BLK64_FP16 if in_had else ScaleFmt.NONE, BasisKind.FWHT64 if in_had else BasisKind.IDENTITY)
            mg_dt = _ATOM_CODOMAIN_INFO.get(leaf.kind, (0, "i8", TensorAtom.INT8_SYM))[0] if isinstance(leaf, CodecAtom) else 0
        if pinned_edge_states and we in pinned_edge_states:
            pin_st, wc_st = pinned_edge_states[we], PhysicalEdgeRepr.from_codec(wc, is_measure_zero=is_z)
            if pin_st != STD_ZERO_STATE and pin_st != wc_st:
                raise ValueError(f"Conflicting pinned_edge_states and weight_codecs for weight edge {we!r}: pinned {pin_st.pretty()} vs codec {wc_st.pretty()}")
        updated_weights[we] = wc
        if we in new_values:
            ov = new_values[we]; nel = _value_elems(ov)
            nb = 0 if is_z else (max(1, int(math.ceil(nel * effective_bpe(wc) / 8.0))) if nel > 0 else ov.nbytes)
            k_ext = k_hint or (int(ov.shape[-1]) if ov.shape else 0)
            md = MixedTensorDomain.from_codec_expr(wc, k_ext) if (not is_z and k_ext > 0) else ov.mixed_domain
            new_values[we] = dc_replace(ov, mg_dtype=mg_dt if is_z or int(ov.mg_dtype) != 2 else ov.mg_dtype, nbytes=nb, buf_kind=MG_BUF_WEIGHT, domain=DataDomain.WEIGHT, in_hadamard_basis=in_had, basis=basis_obj, codec_expr=wc, codec_descriptor=desc, mixed_domain=md)
        return in_had

    for nd in ir_graph.nodes:
        if not isinstance(_infer_node_op(nd), ContractOp): new_nodes.append(nd); continue
        matched = next(((we, wc_c) for we in nd.inputs[1:] if we is not None and (_is_weight_value(iv := new_values.get(we)) or iv is None) and (wc_c := _lookup_weight_codec(we, weight_codecs, val=iv, node_attrs=nd.attrs)) is not None), None)
        if matched is None: new_nodes.append(nd); continue
        we, wc = matched
        k_hint = int((nd.attrs.K if nd.attrs.K is not None else 0)) or (int(ec_a.K) if isinstance(ec_a := nd.attrs.contract, TensorContract) else 0)
        in_had = _bind_val(we, wc, k_hint=k_hint)
        new_attrs = nd.attrs.updated(weight_codec=wc, codec_expr=wc)
        if in_had: new_attrs = new_attrs.updated(in_hadamard_basis=True)
        if not (_infer_node_op(nd).is_dual or _infer_node_op(nd).is_grouped) and _is_non_trivial_codec_expr(wc): new_attrs = new_attrs.updated(op_kind="wcodec_linear")
        if isinstance(ec_a := nd.attrs.contract, TensorContract) and not _is_zero_codec_expr(wc):
            new_attrs = new_attrs.updated(contract=dc_replace(ec_a, b_domain=MixedTensorDomain.from_codec_expr(wc, int(ec_a.K))))
        if isinstance(tp_a := nd.attrs.tile_program, TileMonoidProgram):
            tp_upd: dict[str, Any] = {"weight_codec": wc, "selected_plan": None} if tp_a.weight_codec != wc else {}
            if len(tp_a.inputs) >= 2 and not _is_zero_codec_expr(wc) and tp_a.inputs[1].domain != (b_dom := MixedTensorDomain.from_codec_expr(wc, max(1, int(tp_a.k)))):
                tp_upd["inputs"], tp_upd["selected_plan"] = (tp_a.inputs[0], dc_replace(tp_a.inputs[1], domain=b_dom), *tp_a.inputs[2:]), None
            if tp_upd: new_attrs = new_attrs.updated(tile_program=dc_replace(tp_a, **tp_upd))
        new_nodes.append(dc_replace(nd, attrs=new_attrs)); changed = True
    for vn, iv in list(new_values.items()):
        if vn not in updated_weights and _is_weight_value(iv) and (wc_c := _lookup_weight_codec(vn, weight_codecs, val=iv)) is not None: _bind_val(vn, wc_c); changed = True
    return ir_graph.derive(nodes=new_nodes, values=new_values, pass_name="graph_lowering_dp._bind_weight_codecs") if changed else ir_graph

def _extract_walsh_rows_for_codec(expr: CodecExpr) -> tuple[int, ...]:
    """Extract certifying antithetic Rademacher/Walsh row indices from ``OrthoBasis`` transforms.

    Unrecognized masks return empty so they conservatively compose in the correlated ``l1`` bucket.
    """
    rows: list[int] = []
    base_m = int(RAD_FWHT64_BASIS.rad_sign_mask)
    for b in expr.unwrap_transforms().ortho_bases:
        if b.kind == OrthoKind.RADEMACHER_FWHT:
            wr = recover_walsh_row64(int(b.rad_sign_mask) ^ base_m)
            if wr is not None:
                rows.append(int(wr))
    return tuple(dict.fromkeys(rows))


def _codec_error(name: str, expr: CodecExpr, temperature: float, rep: Any,
                 trace: float | None) -> ErrorCertificate:
    rows = _extract_walsh_rows_for_codec(expr)
    src = ((name, expr),)
    witness = getattr(rep, "rel_mse", getattr(rep, "distortion_mse", None))
    if getattr(rep, "codec", None) == expr and witness is not None:
        mse = float(witness() if callable(witness) else witness)
    else:
        mse = evaluate_operator_moments(expr).rel_mse(depth_L=1)
    if mse == 0:
        return ErrorCertificate.identity()
    curvature = max(1e-6, float(trace if trace is not None else getattr(rep, "hessian_trace", 1.0)))
    kl = calibrate_kl_from_mse(mse, temperature=temperature, hessian_trace=curvature, depth_L=1)
    return ErrorCertificate(kl, math.sqrt(mse),
                            WitnessTier.RATE_DISTORTION, 32, src, rows)


def _aggregate_error_certificate(
    final_ops: Sequence[SolvedTileOp],
    final_edges: Mapping[str, SolvedTileEdge],
    coded_edge_reps: Mapping[str, Any] | None = None,
    *,
    exclude_names: set[str] | frozenset[str] | None = None,
    temperature: float = 0.7,
    hessian_traces: Mapping[str, float] | None = None,
) -> ErrorCertificate:
    cert, seen, reps, excl = ErrorCertificate.identity(), set(), coded_edge_reps or {}, exclude_names or frozenset()
    h_map = hessian_traces or {}
    def _add_codec(name: str, expr: CodecExpr) -> None:
        nonlocal cert
        if name in excl or (name, expr) in seen or _is_zero_codec_expr(expr): return
        seen.add((name, expr))
        cert = cert.compose(_codec_error(name, expr, temperature, reps.get(name), h_map.get(name)))
    activation_images = {
        edge
        for op in final_ops if op.attrs.nax_activation_transducer is not None
        for edge in op.out_edges
    }
    calibrated_ops = tuple(op for op in final_ops if op.bilinear_pair and op.bilinear_pair.measured_contraction)
    # An inserted activation conversion is already in the joint residual
    # only when every consumer uses that measured operand representation.
    seam_images = {op.out_edges[0] for op in final_ops if op.is_inserted_seam and op.out_edges}
    covered_images = set()
    other_uses = set()
    for op in final_ops:
        pair = op.bilinear_pair
        for index, name in enumerate(op.in_edges):
            if name not in seam_images:
                continue
            edge = final_edges[name]
            if (index == 0 and pair and pair.measured_contraction and not edge.is_output
                    and edge.state.codec == pair.a_expr):
                covered_images.add(name)
            else:
                other_uses.add(name)
    activation_images.update(covered_images - other_uses)
    calibrated_weights = {
        edge for op in calibrated_ops for edge in op.in_edges if final_edges[edge].is_weight
    }
    for op in calibrated_ops:
        pair = op.bilinear_pair
        cert = cert.compose(_pair_error((op.attrs.split_parent_op_id if op.attrs.split_parent_op_id is not None else op.op_id), pair))
    measured_outputs = {e for op in calibrated_ops for e in op.out_edges}
    for op in calibrated_ops:
        measured_outputs.update((op.attrs.split_final_out_edges if op.attrs.split_final_out_edges is not None else ()))
    for ename, edge in final_edges.items():
        if edge.is_input or edge.is_weight or ename in measured_outputs:
            continue
        if ename not in activation_images and ename not in calibrated_weights and not edge.state.is_index and not edge.state.is_zero:
            _add_codec(ename, edge.state.codec)
    for op in final_ops:
        if op.bilinear_pair and op.bilinear_pair.measured_contraction:
            continue
        if op.plan is not None and op.plan.exec_mode == ExecutionMode.PER_STRATUM_NAX and op.bilinear_pair is not None:
            image = next((edge for _, edge in (op.attrs.act_sideband_edges or ()) if edge in activation_images), None)
            if image is not None:
                _add_codec(image, op.bilinear_pair.a_expr)
        if op.tile_program is not None:
            if isinstance(wc := op.tile_program.weight_codec, CodecExpr): _add_codec(next((e for e in op.in_edges[1:] if e in final_edges and final_edges[e].is_weight), f"{op.op_id}:weight"), wc)
            if isinstance(kvc := op.tile_program.kv_codec, CodecExpr): _add_codec(f"{op.op_id}:kv", kvc)
    return cert

def _basis_str(st: PhysicalEdgeRepr) -> str:
    return "fwht64" if st.is_fwht64 else ("rope" if st.is_rope else "identity")


def _phase_graph(
    graph: MeshIRGraph, node: NodeArch, codecs: Mapping[str, CodecExpr], channels: int, phase_bits: int,
    constraints: dict[str, Sequence[CodecExpr]], budget: ErrorBudget | None,
) -> tuple[MeshIRGraph, dict[str, CodecExpr]]:
    """Materialize coefficient strides before the DP prices edges and tiles."""
    from .codec_algebra import _integer_crt_candidates
    from .ozaki_cyclotomic import select_ozaki_moduli

    def physical(code: CodecExpr) -> OzakiCrtCode:
        if not isinstance(code, OzakiCrtCode):
            raise ValueError(f"Missing complex multiplication law for {code}")
        if code.phase_bits != phase_bits:
            mods = select_ozaki_moduli(mantissa_bits=code.mantissa_bits, phase_bits=phase_bits, num_moduli=code.num_moduli)
            code = dc_replace(code, phase_bits=phase_bits, moduli=mods)
        return dc_replace(code, is_complex=channels > 1, unsigned_intra_block=False)

    values = dict(graph.values)
    bindings = dict(codecs)
    nodes = []
    for name, v in graph.values.items():
        if v.phase_dtype is None:
            continue
        shape = (*v.shape[:-1], v.shape[-1] * channels)
        values[name] = dc_replace(v, shape=shape, nbytes=4 * math.prod(shape), mg_dtype=MG_DTYPE_F32,
                                  source_dtype=None, mixed_domain=None, codec_expr=ATOM_FP32,
                                  codec_descriptor=lower_expr_to_descriptor(ATOM_FP32))
    for nd in graph.nodes:
        if nd.attrs.is_graph_output or not any(graph.values[e].phase_dtype for e in (*nd.inputs, *nd.outputs) if e):
            nodes.append(nd)
            continue
        attrs = nd.attrs.updated(tile_program=None, contract=None, b_domain=None, torch_dtype=None, weight_dtype=None)
        u = list(nd.u)
        op = nd.op
        if isinstance(nd.op, ContractOp) and not nd.op.trans_a and nd.op.trans_b:
            weight = nd.inputs[1]
            assert weight is not None
            code = _lookup_weight_codec(weight, codecs, val=values[weight], node_attrs=nd.attrs) or nd.attrs.weight_codec
            if weight in constraints:
                constraints[weight] = tuple(physical(c) for c in constraints[weight])
            elif code is None and budget is not None:
                constraints[weight] = tuple(_integer_crt_candidates(node, u[2], phase_bits=phase_bits, complex_support=channels > 1))
            if code is not None or weight not in constraints:
                bindings[weight] = physical(code or OzakiCrtCode())
                attrs = attrs.updated(weight_codec=bindings[weight])
            u[2] *= channels
        elif isinstance(op, PointwiseOp) and scalar_expr_is_linear(op.expr):
            out = nd.outputs[0]
            assert out is not None
            attrs = attrs.updated(shape=values[out].shape)
            u[0] = math.prod(values[out].shape)
            op = dc_replace(op, broadcast_mod=op.broadcast_mod * channels)
        else:
            raise NotImplementedError(f"Missing phase propagation rule for {nd.op}")
        nodes.append(dc_replace(nd, mg_dtype=MG_DTYPE_F32, attrs=attrs, u=u, op=op))
    return graph.derive(values=values, nodes=nodes, pass_name="phase_coordinates"), bindings


def compile_to_solved_tile_graph(
    ir_graph: MeshIRGraph, node: NodeArch, *,
    candidate_states: Sequence[PhysicalEdgeRepr] | None = None, input_names: Sequence[str] | None = None,
    output_names: Sequence[str] | None = None, memory_budget_bytes: int | None = None,
    max_weight_bpe: float | None = None,
    state_pairs: Sequence[tuple[str, str]] = (), persistent_ports: Sequence[PersistentStatePort] = (),
    pinned_edge_states: Mapping[str, PhysicalEdgeRepr] | None = None, extensive_digest: str | None = None,
    timing_duals_summary: Mapping[str, Mapping[str, Any]] | None = None, cluster: ClusterGraph | None = None,
    dma_caps: DmaDriverCaps | None = None, fabric: Any = None, transport_profile: TransportProfile | None = None,
    error_budget: ErrorBudget | None = None, weight_codecs: Mapping[str, CodecExpr] | None = None,
    edge_codec_constraints: Mapping[str, Sequence[CodecExpr]] | None = None,
    world_size: int = 1, rank: int = 0, participants: Sequence[Any] | None = None,
) -> SolvedTileGraph:
    """Compile a canonical ``MeshIRGraph`` into a seam-closed ``SolvedTileGraph``."""
    aliases = ir_graph.metadata.get("source_aliases", {})
    if aliases:
        def resolve(name):
            return aliases.get(name, name)
        if output_names is not None:
            output_names = tuple(resolve(n) for n in output_names)
        state_pairs = tuple((resolve(a), resolve(b)) for a, b in state_pairs)
        if pinned_edge_states:
            pinned_edge_states = {resolve(n): v for n, v in pinned_edge_states.items()}
        if weight_codecs:
            weight_codecs = {resolve(n): v for n, v in weight_codecs.items()}
        if edge_codec_constraints:
            edge_codec_constraints = {resolve(n): v for n, v in edge_codec_constraints.items()}
    unresolved = [f"{nd.op.name}={nd.op.target}" for nd in ir_graph.nodes if isinstance(nd.op, SourceCall)]
    unresolved.extend(f"{v.name}={v.source_dtype}" for v in ir_graph.values.values() if v.mg_dtype == SOURCE_DTYPE)
    if unresolved:
        raise NotImplementedError("Missing physical lowering for captured expressions " + ", ".join(unresolved))
    options: dict[str, Any] = dict(candidate_states=candidate_states, input_names=input_names, output_names=output_names,
                   memory_budget_bytes=memory_budget_bytes, max_weight_bpe=max_weight_bpe, state_pairs=state_pairs, persistent_ports=persistent_ports,
                   pinned_edge_states=pinned_edge_states, extensive_digest=extensive_digest, timing_duals_summary=timing_duals_summary,
                   cluster=cluster, dma_caps=dma_caps, fabric=fabric, transport_profile=transport_profile, error_budget=error_budget,
                   edge_codec_constraints=edge_codec_constraints, world_size=world_size, rank=rank, participants=participants)
    from .plan_residency import solve_resident
    return solve_resident(ir_graph, node, weight_codecs, options, _solve_specializations)


def _solve_specializations(ir_graph, node, weight_codecs, options):
    edge_codec_constraints = options["edge_codec_constraints"]
    error_budget = options["error_budget"]
    if not any(v.phase_dtype for v in ir_graph.values.values()):
        if ir_graph.source_program is not None and weight_codecs:
            weight_codecs = {k: dc_replace(c, is_complex=False) if isinstance(c, OzakiCrtCode) else c
                             for k, c in weight_codecs.items()}
        return _compile_physical_graph(ir_graph, node, weight_codecs=weight_codecs, **options)
    codes = weight_codecs or {}
    widths = {code.phase_channels for code in codes.values() if isinstance(code, OzakiCrtCode) and code.phase_bits > 1}
    if len(widths) > 1:
        raise ValueError("A change of complex ring degree requires a coordinate conversion")
    degree = next(iter(widths), 2)

    def solve(channels: int) -> SolvedTileGraph:
        constraints = dict(edge_codec_constraints or {})
        physical, bindings = _phase_graph(ir_graph, node, codes, channels, degree.bit_length(), constraints, error_budget)
        plan = _compile_physical_graph(physical, node, weight_codecs=bindings, **{**options, "edge_codec_constraints": constraints})
        return dc_replace(plan, source_graph=ir_graph, phase_channels=channels)

    return dc_replace(solve(degree), scalar_specialization=solve(1))


def _compile_physical_graph(
    ir_graph: MeshIRGraph, node: NodeArch, *,
    candidate_states: Sequence[PhysicalEdgeRepr] | None = None, input_names: Sequence[str] | None = None,
    output_names: Sequence[str] | None = None, memory_budget_bytes: int | None = None,
    max_weight_bpe: float | None = None,
    state_pairs: Sequence[tuple[str, str]] = (), persistent_ports: Sequence[PersistentStatePort] = (),
    pinned_edge_states: Mapping[str, PhysicalEdgeRepr] | None = None, extensive_digest: str | None = None,
    timing_duals_summary: Mapping[str, Mapping[str, Any]] | None = None, cluster: ClusterGraph | None = None,
    dma_caps: DmaDriverCaps | None = None, fabric: Any = None, transport_profile: TransportProfile | None = None,
    error_budget: ErrorBudget | None = None, weight_codecs: Mapping[str, CodecExpr] | None = None,
    edge_codec_constraints: Mapping[str, Sequence[CodecExpr]] | None = None,
    world_size: int = 1, rank: int = 0, participants: Sequence[Any] | None = None,
) -> SolvedTileGraph:
    """Compile a canonical ``MeshIRGraph`` into a seam-closed ``SolvedTileGraph``."""
    orig_source_graph = ir_graph
    eff_pinned = dict(pinned_edge_states) if pinned_edge_states is not None else None
    eff_weight_codecs = dict(weight_codecs) if weight_codecs is not None else None
    eff_duals = {k: dict(v) for k, v in timing_duals_summary.items()} if timing_duals_summary is not None else None
    eff_digest = extensive_digest if extensive_digest is not None else (ir_graph.metadata.get("extensive_digest") if isinstance(ir_graph.metadata.get("extensive_digest"), str) else None)
    parent_ledger = require_solver_ledger(ir_graph.solver_ledger, context="compile_to_solved_tile_graph")
    eff_cluster = cluster if cluster is not None else parent_ledger.get("cluster_placement", "graph")
    eff_dma_caps = dma_caps if dma_caps is not None else parent_ledger.get("dma_caps", "graph")
    eff_fabric = fabric if fabric is not None else parent_ledger.get("fabric_topology", "graph")
    stripped_sentinels: tuple[str, ...] = ()
    if any(nd.attrs.is_graph_output and not nd.outputs for nd in ir_graph.nodes):
        stripped_sentinels = tuple(dict.fromkeys(inp for nd in ir_graph.nodes if nd.attrs.is_graph_output and not nd.outputs for inp in nd.inputs if inp is not None))
        if output_names is None:
            output_names = stripped_sentinels
        ir_graph = ir_graph.derive(nodes=[nd for nd in ir_graph.nodes if not (nd.attrs.is_graph_output and not nd.outputs)], pass_name="compile_to_solved_tile_graph.strip_output_sentinels")
    if eff_weight_codecs: ir_graph = _bind_weight_codecs_to_graph(ir_graph, eff_weight_codecs, pinned_edge_states=eff_pinned)
    ir_graph, eff_edge_constraints, factored_lr_map = _rewrite_factored_low_rank_contracts(ir_graph, edge_codec_constraints=edge_codec_constraints)
    egraph_rep = canonicalize_graph_via_egraph(ir_graph, node=node, fabric=eff_fabric or eff_cluster, transport_profile=transport_profile, dma_caps=eff_dma_caps) if ir_graph.nodes else None
    if egraph_rep is not None and isinstance(egraph_rep.graph, MeshIRGraph): ir_graph = egraph_rep.graph
    mg: MeshIRGraph = fuse_epilogue_and_transfer_ops(ir_graph, node=node, output_names=output_names) if ir_graph.nodes else ir_graph
    retained_edges = set(input_names or ()) | set(output_names or ()) | set(eff_pinned or ())
    retained_edges.update(e for pair in state_pairs for e in pair)
    retained_edges.update(e for port in persistent_ports for e in (port.in_edge, port.out_edge))
    dp_plan = solve_graph_lowering_plan(mg, node, candidate_states=candidate_states, output_names=output_names, retained_edge_names=tuple(retained_edges), pinned_edge_states=eff_pinned, cluster=eff_cluster, dma_caps=eff_dma_caps, fabric=eff_fabric, transport_profile=transport_profile, error_budget=error_budget, edge_codec_constraints=eff_edge_constraints,
                                        memory_budget_bytes=memory_budget_bytes, max_weight_bpe=max_weight_bpe)
    eff_budget = error_budget if error_budget is not None else ErrorBudget()

    if not mg.nodes:
        err_cert = ErrorCertificate.identity()
        if error_budget is not None: err_cert.verify_within_budget(error_budget, context="compile_to_solved_tile_graph(empty)")
        ledger = mg.solver_ledger.with_property("error_certificate", "graph", err_cert, producer="graph_lowering_dp.compile_to_solved_tile_graph", consumer_scope=SCOPE_VERIFICATION, allow_refine=True)
        seen_p = {(p.in_edge, p.out_edge) for p in persistent_ports}
        e_ports = (*persistent_ports, *(PersistentStatePort(f"state_{ie}", ie, oe, max(int(getattr(mg.values.get(ie), "nbytes", 0)), int(getattr(mg.values.get(oe), "nbytes", 0)))) for ie, oe in state_pairs if (ie, oe) not in seen_p))
        empty_pt = pack_cooperative_page_table((ProgramPageTableEntry("main", 0, (), (), e_ports),), max_total_bytes=memory_budget_bytes)
        ledger.assert_preserves(parent_ledger, pass_name="compile_to_solved_tile_graph(empty)")
        outputs = tuple(output_names or ())
        inputs = tuple(input_names) if input_names is not None else tuple(
            name for name, value in mg.values.items() if not _is_weight_value(value))
        weights = tuple(name for name in outputs if _is_weight_value(mg.values[name]))
        edges = {}
        for name in dict.fromkeys((*inputs, *outputs)):
            value = mg.values[name]
            state = eff_pinned[name] if eff_pinned and name in eff_pinned else _infer_external_value_state(value)
            size = _value_elems(value)
            edges[name] = SolvedTileEdge(name, tuple(value.shape), size, state, _compute_edge_nbytes(size, state),
                                         -1, name in inputs, name in outputs, name in weights, None)
        return SolvedTileGraph(node.sku_id, (), edges, inputs, outputs, weights, empty_pt, int(empty_pt.transient_peak_bytes), dp_plan, 0, 0, 0, 0.0, persistent_state_ports=e_ports, egraph_report=egraph_rep, extensive_digest=eff_digest, timing_duals_summary=eff_duals, error_budget=eff_budget, error_certificate=err_cert, solver_ledger=ledger, source_graph=orig_source_graph, lowering_residual=LoweringResidual((), (), (), stripped_sentinels, egraph_rep), fabric=fabric, participants=tuple(participants or ()))

    specs = _infer_specs_for_graph(mg)
    topo, _ = _extract_dataflow_dag(mg, specs)
    eff_out_idx, ep_ops_idx, est_idx = {}, {}, {}
    for u in topo:
        sp = specs[u]
        ch = dp_plan.choices[sp.node_id]
        eff_out_idx[u], est_idx[u] = ch.output_state, ch.node_est_us
        ep_ops_idx[u] = ch.epilogue

    estate: dict[str, PhysicalEdgeRepr] = {}; eshape: dict[str, tuple[int, ...]] = {}; eelems: dict[str, int] = {}
    eprod: dict[str, str | None] = {}; eprod_us: dict[str, float] = {}; eis_w: dict[str, bool] = {}

    def _reg_edge(nm: str, sh: tuple[int, ...], el: int, st: PhysicalEdgeRepr, prod: str | None, pus: float, is_w: bool = False) -> None:
        eshape[nm], eelems[nm], estate[nm], eprod[nm], eprod_us[nm], eis_w[nm] = sh, el, st, prod, pus, is_w

    def _skip_edge_state_check(op: TileOp, idx: int, n_in: int, st: PhysicalEdgeRepr) -> bool:
        is_aff = isinstance(op, ScanOp) and not op.is_matrix_scan and not op.is_single_step
        is_tx_aux = isinstance(op, TransferOp) and idx >= 1 and st == STD_F32_STATE
        return st.is_index or (is_aff and idx == 0 and n_in >= 2 and st == STD_F32_STATE) or (isinstance(op, ScanOp) and op.is_single_step and idx in (1, 2)) or is_tx_aux

    prod_ir = {o for nd in mg.nodes for o in nd.outputs if o is not None}
    for vn, iv in mg.values.items():
        if (wf := _is_weight_value(iv)) or vn not in prod_ir:
            vsh, vel = _infer_edge_shape_and_elems(vn, mg.values)
            _reg_edge(vn, vsh, vel, eff_pinned[vn] if (eff_pinned and vn in eff_pinned) else _infer_external_value_state(iv), None, 0.0, wf)
    w_states: dict[str, set[PhysicalEdgeRepr]] = {}; w_has_codec: dict[str, bool] = {}
    for u in topo:
        sp, ch = specs[u], dp_plan.choices[specs[u].node_id]
        for inp in mg.nodes[u].inputs:
            if inp is not None and _is_weight_value(mg.values.get(inp)):
                w_states.setdefault(inp, set()).add(ch.input_state)
                if sp.weight_codec is not None or ch.weight_codec is not None: w_has_codec[inp] = True
    for wn, ss in w_states.items():
        if (val := mg.values.get(wn)) is not None and len(ss) == 1 and not w_has_codec.get(wn, False) and _val_is_plain_bf16(val): estate[wn] = next(iter(ss))

    final_ops: list[SolvedTileOp] = []; conv_cache: dict[tuple[str, PhysicalEdgeRepr, bool], str] = {}
    sideband_edges_of: dict[str, dict[str, str]] = {}; hi_edge_of: dict[str, str] = {}; seam_ctr = 0

    def _primary_scale_edge(base_edge: str, st: PhysicalEdgeRepr | None = None) -> str | None:
        sb = sideband_edges_of.get(base_edge)
        if not sb:
            return None
        if st is not None and st.has_row_scale and "row_scale" in sb:
            return sb["row_scale"]
        if st is not None and st.has_blk64_scale and "blk64_scale" in sb:
            return sb["blk64_scale"]
        return sb.get("row_scale") or sb.get("blk64_scale") or next((v for k, v in sb.items() if "scale" in k), None)

    def _packed_shape(sh: tuple[int, ...], el: int, rp_r: int) -> tuple[tuple[int, ...], int]:
        if rp_r <= 1: return sh, el
        pk_sh = (*sh[:-2], (int(sh[-2]) + rp_r - 1) // rp_r, int(sh[-1])) if len(sh) >= 2 else (((el + rp_r - 1) // rp_r),)
        return pk_sh, int(math.prod(max(1, int(d)) for d in pk_sh))

    def _register_sideband_streams(base_edge: str, st: PhysicalEdgeRepr, sh: tuple[int, ...], el: int, prod_id: str, pus: float, *, include_hi: bool = True) -> list[str]:
        """Materialize auxiliary physical stream buffers uniformly from ``PhysicalEdgeRepr.streams`` and ``CodecMicroProgram`` ``BufferSpec``s."""
        extra_outs: list[str] = []
        sb_map = sideband_edges_of.setdefault(base_edge, {})
        s_rows = max(1, int(math.prod(sh[:-1]))) if len(sh) >= 2 else 1
        s_cols = max(1, int(sh[-1])) if sh else max(1, int(el))
        n_sblks = max(1, (s_cols + 63) // 64)
        for pstream in st.streams:
            if pstream.role == StreamRole.ROW_SCALE:
                se = f"{base_edge}__row_scale"
                sb_map["row_scale"] = se
                st_core = st.codec.unwrap_transforms().core
                if isinstance(st_core, OzakiCrtCode):
                    from . import ozaki_cyclotomic as _ozc
                    _oz_se = getattr(_ozc, "ozaki_scale_elements", None)
                    if callable(_oz_se):
                        is_cplx_oz = bool(st_core.is_complex and int(st_core.active_phase_channels) > 1)
                        eff_k_sc = max(1, s_cols // int(st_core.active_phase_channels)) if is_cplx_oz else s_cols
                        n_sc_el = int(_oz_se(s_rows, eff_k_sc, int(st_core.block_size), bool(st_core.unsigned_intra_block and not is_cplx_oz)))
                    else:
                        n_sc_el = (3 if bool(st_core.unsigned_intra_block) else 2) * s_rows
                    _reg_edge(se, (n_sc_el,), n_sc_el, STD_F32_STATE, prod_id, pus)
                else:
                    _reg_edge(se, (2 * s_rows,), 2 * s_rows, STD_F32_STATE, prod_id, pus)
                extra_outs.append(se)
            elif pstream.role == StreamRole.BLK64_SCALE:
                se = f"{base_edge}__blk64_scale"
                sb_map["blk64_scale"] = se
                _reg_edge(se, (s_rows, n_sblks) if len(sh) >= 2 else (max(1, (el + 63) // 64),), s_rows * n_sblks if len(sh) >= 2 else max(1, (el + 63) // 64), STD_F32_STATE, prod_id, pus)
                extra_outs.append(se)
            elif pstream.role == StreamRole.HI_DATA and include_hi:
                he = f"{base_edge}__outlier_hi"
                sb_map["hi_data"] = he
                hi_edge_of[base_edge] = he
                _reg_edge(he, sh, el, STD_BF16_STATE, prod_id, pus)
                extra_outs.append(he)
        # Derive any additional composite CodecMicroProgram BufferSpec sideband streams (e.g. sparse_idx, sparse_val, global_scale, prefixed rscale/scale).
        st_core = st.codec.unwrap_transforms().core
        if isinstance(st_core, (BlockSplitSum, ResidualCode, SubspaceSplitSum, SparseOutlierSplit, RecurrentCarryCodec, KVCacheCodec)):
            from .codec_micro_ir import QuantEncodeOp, lower_codec_expr
            from .ozaki_cyclotomic import ozaki_scale_elements
            enc_micro = lower_codec_expr(st.codec, direction=Direction.ENCODE, skip_fwht=True)
            s_cols = max(1, int(sh[-1])) if sh else max(1, int(el))
            n_blks_2d = (s_rows * max(1, (s_cols + 63) // 64)) if len(sh) >= 2 else max(1, (int(el) + 63) // 64)
            oz_scale_ops = {
                op.scale_buf: op
                for op in enc_micro.ops
                if isinstance(op, QuantEncodeOp) and op.atom_kind == MicroAtom.OZAKI_CRT_I8 and op.scale_buf
            }
            nv4_stratum_pfxs: set[str] = set()
            if isinstance(st_core, BlockSplitSum):
                active_bs = [s for s in st_core.strata if int(s.width) > 0]
                if len(active_bs) > 1:
                    for si_bs, s_bs in enumerate(active_bs):
                        sc_bs = s_bs.codec.unwrap_transforms().core
                        if isinstance(sc_bs, CodecAtom) and sc_bs.kind == AtomKind.FP4_E2M1:
                            nv4_stratum_pfxs.add(f"s{si_bs}_")
            for bsp in enc_micro.outputs:
                is_aux_nv4_data = bsp.role in (StreamRole.OUTPUT, StreamRole.PAYLOAD) and any(bsp.name == f"{p_nv}data" for p_nv in nv4_stratum_pfxs)
                if (bsp.role in (StreamRole.OUTPUT, StreamRole.PAYLOAD) and not is_aux_nv4_data) or bsp.is_scalar:
                    continue
                if bsp.role == StreamRole.ROW_SCALE and bsp.name in ("rscale", "row_scale") and "row_scale" in sb_map:
                    continue
                if bsp.role == StreamRole.SCALE and bsp.name == "scale" and "blk64_scale" in sb_map:
                    continue
                sb_key = bsp.name
                if sb_key in sb_map:
                    continue
                se_nm = f"{base_edge}__{bsp.name}"
                if se_nm in extra_outs:
                    continue
                sb_map[sb_key] = se_nm
                eb_sp = bsp.dtype.byte_width
                if bsp.name in oz_scale_ops:
                    oz_op = oz_scale_ops[bsp.name]
                    k_oz = max(1, (s_cols + (1 << max(0, int(oz_op.ozaki_phase_bits) - 1)) - 1) // (1 << max(0, int(oz_op.ozaki_phase_bits) - 1))) if (oz_op.ozaki_is_complex and int(oz_op.ozaki_phase_bits) > 1) else s_cols
                    sp_el = ozaki_scale_elements(s_rows, k_oz, int(oz_op.block_size), bool(oz_op.ozaki_unsigned and not oz_op.ozaki_is_complex))
                else:
                    sp_el = 1 if bsp.role == StreamRole.GLOBAL_SCALE else max(1, (n_blks_2d * max(1, int(bsp.block_bytes)) + eb_sp - 1) // eb_sp)
                sp_st = STD_F32_STATE if eb_sp == 4 else (STD_BF16_STATE if eb_sp == 2 else PhysicalEdgeRepr.from_codec(ATOM_INT8, row_scaled=False))
                _reg_edge(se_nm, (sp_el,), sp_el, sp_st, prod_id, pus)
                extra_outs.append(se_nm)
                if is_aux_nv4_data and "act_nv4_data" not in sb_map:
                    sb_map["act_nv4_data"] = se_nm
                elif any(bsp.name == f"{p_nv}scale" for p_nv in nv4_stratum_pfxs) and "act_nv4_scale" not in sb_map:
                    sb_map["act_nv4_scale"] = se_nm
        return extra_outs

    def _emit_seam(inp: str, cur_st: PhysicalEdgeRepr, tgt_st: PhysicalEdgeRepr, csh: tuple[int, ...], cel: int, cid: str, ce: str, extra_md: list[tuple[str, Any]], extra_attrs: list[tuple[str, Any]], *, override_us: float | None = None, add_row_scale: bool = False) -> str:
        s_rows = max(1, int(math.prod(csh[:-1]))) if len(csh) >= 2 else 1
        s_cols = max(1, int(csh[-1])) if csh else max(1, int(cel))
        sprog = lift_repr_convert_to_tile_ir(s_rows, s_cols, src_basis=_basis_str(cur_st), dst_basis=_basis_str(tgt_st), src_codomain=cur_st.exec_codomain, dst_codomain=tgt_st.exec_codomain, src_gauge="unit" if isinstance(cur_st.gauge, UnitGauge) else "diag", dst_gauge="unit" if isinstance(tgt_st.gauge, UnitGauge) else "diag", name=cid)
        seam_md = list(extra_md)
        emit_hi = False
        if add_row_scale and tgt_st.has_outlier_split and node.supports_isa(LoweringISA.SM120_SIMT):
            seam_md.append(("outlier_split_k", tgt_st.outlier_split_k))
            emit_hi = ce not in hi_edge_of
            if emit_hi:
                outputs = (StreamRole.ROW_SCALE, StreamRole.BLK64_SCALE, StreamRole.HI_DATA)
                roles = tuple(s.role for s in tgt_st.streams if s.role in outputs)
                seam_md.append(("outlier_output_index", 1 + roles.index(StreamRole.HI_DATA)))
        if cur_st.basis != tgt_st.basis:
            had_b_seam = tgt_st.basis if isinstance(tgt_st.basis, Fwht64Basis) else (cur_st.basis if isinstance(cur_st.basis, Fwht64Basis) else None)
            if had_b_seam is not None:
                seam_md += [
                    ("walsh_row", int(had_b_seam.walsh_row) & 63),
                    ("rad_sign_mask", int(had_b_seam.effective_rad_sign_mask)),
                ]
        oz_st = tgt_st.codec.unwrap_transforms().core
        if isinstance(oz_st, OzakiCrtCode):
            seam_md.append(("ozaki_layout", oz_st.layout(s_cols)))
        if tgt_st.has_skip_mask:
            seam_md += [("skip_mask_block", tgt_st.skip_mask_block), ("active_block_frac", tgt_st.active_block_frac)]
        if seam_md: sprog = dc_replace(sprog, metadata=tuple(sprog.metadata) + tuple(seam_md))
        ssolved, splan = _solve_program_and_plan(sprog, node)
        sus = float(splan.est_us) if override_us is None else override_us
        extra_seam_outs = _register_sideband_streams(ce, tgt_st, csh, cel, cid, sus, include_hi=emit_hi) if add_row_scale else []
        seam_outs: tuple[str, ...] = (ce, *extra_seam_outs)
        final_ops.append(SolvedTileOp(cid, "repr_convert", ssolved, (inp,), seam_outs, cur_st, tgt_st, splan.lowering_isa, splan, (), True, cur_st, tgt_st, sus, None, tuple(extra_attrs)))
        if isinstance(oz_st, OzakiCrtCode):
            pk_sh, pk_el = (int(oz_st.total_slices), *csh), int(cel) * int(oz_st.total_slices)
        else:
            pk_sh, pk_el = _packed_shape(csh, cel, int(tgt_st.radix_pack[0]))
        _reg_edge(ce, pk_sh, pk_el, tgt_st, cid, sus)
        return ce

    activation_seams: dict[tuple[str, CodecTransducerSpec, int, tuple[int, int, int]], tuple[tuple[str, str], ...]] = {}
    def _emit_nax_activation_seam(
        inp: str, weight: str, allocation: ActivationAllocation,
    ) -> tuple[tuple[str, str], ...]:
        from .nax_activation import activation_streams, permutation_streams

        nonlocal seam_ctr
        ts, rows, layout = allocation.transducer, allocation.rows, allocation.layout
        weight_arg = weight if permutation_streams(ts) else None
        key = (inp, ts, rows, layout)
        if key in activation_seams:
            return activation_seams[key]

        source = estate[inp]
        dtype = "float" if source.is_f32 else "bfloat"
        cid = f"nax_activation_{seam_ctr}"
        seam_ctr += 1
        prog = lift_repr_convert_to_tile_ir(rows, ts.k_dim, src_basis=_basis_str(source), dst_basis=_basis_str(source),
                                           src_codomain=source.exec_codomain, dst_codomain=source.exec_codomain, name=cid)
        est_us, fused_us = allocation.conversion_us, allocation.fused_us
        src_edges = (inp,)
        annotations = NodeAnnotations(nax_activation_transducer=ts, nax_activation_source_dtype=dtype,
                                      nax_activation_source_layout=layout, permutation_weight_edge=weight_arg)
        if fused_us is not None:
            idx = next(i for i, op in enumerate(final_ops) if op.out_edges == (inp,))
            prior = final_ops.pop(idx)
            est_us, src_edges = fused_us, prior.in_edges
            annotations = annotations.updated(nax_activation_producer=prior.tile_program,
                nax_activation_input_dtypes=tuple("float" if estate[e].is_f32 else "bfloat" for e in src_edges))
        prog = dc_replace(prog, metadata=tuple(prog.metadata) + tuple(annotations.present_fields()))
        solved, plan = _solve_program_and_plan(prog, node)
        streams = []
        for arg, dtype, shape in activation_streams(ts, rows):
            edge = f"{cid}__{arg}"
            state = {ExecCodomain.BF16: STD_BF16_STATE, ExecCodomain.F16: _NAX_F16_STATE, ExecCodomain.F32: STD_F32_STATE,
                     ExecCodomain.I8: _NAX_I8_STATE}[dtype]
            _reg_edge(edge, tuple(shape), math.prod(shape), state, cid, est_us)
            streams.append((arg, edge))
        bindings = tuple(streams)
        args = (*src_edges, weight_arg) if weight_arg is not None else src_edges
        final_ops.append(SolvedTileOp(cid, "repr_convert", solved, args, tuple(edge for _, edge in bindings),
                                     source, source, plan.lowering_isa, plan, (), True, source, source,
                                     est_us, None, annotations))
        activation_seams[key] = bindings
        return bindings

    req_in_set = set(input_names or ())
    for u in topo:
        sp, nd, ch = specs[u], mg.nodes[u], dp_plan.choices[specs[u].node_id]
        if ch.weight_codec is not None:
            sp = _spec_with_weight_codec(sp, ch.weight_codec, node)
        eo, ep_ops, rewired_in, orig_act_in = eff_out_idx[u], ep_ops_idx[u], [], None
        is_act_act = isinstance(sp.op, ContractOp) and sp.op.trans_a and not sp.op.trans_b
        for ii, inp in enumerate(nd.inputs):
            if inp is None: continue
            val = mg.values.get(inp)
            if _is_weight_value(val) or (not is_act_act and sp.weight_codec is not None and ii >= 1 and inp not in prod_ir and inp not in req_in_set):
                if inp not in estate:
                    ish, iel = _infer_edge_shape_and_elems(inp, mg.values)
                    _reg_edge(inp, ish, iel, _infer_external_value_state(val) if val is not None else ch.input_state, None, 0.0, True)
                eis_w[inp] = True
                if sp.weight_codec is not None: w_has_codec[inp] = True
                rewired_in.append(inp); continue
            if orig_act_in is None: orig_act_in = inp
            if inp not in estate:
                ish, iel = _infer_edge_shape_and_elems(inp, mg.values, sp)
                _reg_edge(inp, ish, iel, _infer_external_value_state(val) if val is not None else STD_BF16_STATE, None, 0.0)
            cur_st = estate[inp]
            tgt_st = _had_bf16_state_from_codec(sp.eff_weight_codec) if (ii == 1 and _is_had_act_act_ta(sp.op, sp.eff_weight_codec)) else ch.input_state
            if cur_st == tgt_st or _skip_edge_state_check(sp.op, ii, len(nd.inputs), cur_st):
                rewired_in.append(inp); continue
            is_remat_nd = nd.attrs.ad_phase == ADPhase.REMATERIALIZE
            if (ce := conv_cache.get((inp, tgt_st, is_remat_nd))) is None:
                cid = f"seam_{seam_ctr}_{inp}"
                tag = f"{'fwht64' if tgt_st.is_fwht64 else ('rope' if tgt_st.is_rope else 'id')}_{'u' if isinstance(tgt_st.gauge, UnitGauge) else 'd'}_{tgt_st.exec_codomain}"
                ce_nm, seam_ctr, cel, csh = f"{inp}__seam_{seam_ctr}_{tag}", seam_ctr + 1, eelems.get(inp, sp.out_elems), eshape.get(inp, ())
                sus, _, srsn = estimate_seam_transition_us(cur_st, tgt_st, cel, node, consumer_op=sp.op, consumer_gain_mode=sp.gain_mode, consumer_monoid_kind=sp.monoid_kind, consumer_scalar_norm_weight=sp.scalar_norm_weight, consumer_wire_hadamard_legal=sp.wire_hadamard_legal)
                s_md: list[tuple[str, Any]] = ([("rad_sign_mask", int(RAD_FWHT64_BASIS.rad_sign_mask))] if tgt_st.is_fwht64 else []) + ([("scale_mode", ScaleGranularity.PER_ROW)] if tgt_st.has_row_scale else [])
                if tgt_st.is_radix_packed: s_md.append(("radix_pack", tgt_st.radix_pack))
                if tgt_st.q_max < 127: s_md.append(("q_a_max", tgt_st.q_max))
                s_at: list[tuple[str, Any]] = [("epilogue_ops", _epilogue_ops_for_transition(cur_st, tgt_st)), ("reason", srsn), ("source_edge", inp)]
                if (se_in := _primary_scale_edge(inp, cur_st)) is not None:
                    s_at.append(("act_scale_edge", se_in))
                    if cur_st.has_row_scale: s_md.append(("src_scale_mode", ScaleGranularity.PER_ROW))
                if (sb_in := sideband_edges_of.get(inp)):
                    s_at.append(("act_sideband_edges", tuple(sorted(sb_in.items()))))
                if cur_st.is_bf16 and cur_st.is_identity_basis: hi_edge_of[ce_nm] = inp
                ce = conv_cache[(inp, tgt_st, is_remat_nd)] = _emit_seam(inp, cur_st, tgt_st, csh, cel, cid, ce_nm, s_md, s_at, override_us=sus, add_row_scale=True)
            rewired_in.append(ce)
        raw_out_names = tuple(o for o in nd.outputs if o is not None)
        out_names_list = list(raw_out_names)
        for oi_out, onm in enumerate(raw_out_names):
            osh, oel = _infer_edge_shape_and_elems(onm, mg.values, sp)
            can_pack_out = _supports_stream_ext(sp.op) or (isinstance(sp.op, ContractOp) and eo.is_radix_packed)
            pk_sh, pk_el = _packed_shape(osh, oel, int(eo.radix_pack[0]) if can_pack_out else 1)
            ov = mg.values.get(onm)
            is_aux_typed_out = (oi_out >= 1 and ov is not None and (isinstance(sp.op, TransferOp) or int(ov.mg_dtype) in (2, 3, 4)) and (int(ov.mg_dtype) == 2 and not eo.is_f32 or int(ov.mg_dtype) in (3, 4)))
            eff_edge_st = _infer_external_value_state(ov) if (ov is not None and ((isinstance(sp.op, IndexMapOp) and (int(ov.mg_dtype) in (3, 4) or (sp.index_pullback is None and not sp.index_map_preserves_last_axis))) or is_aux_typed_out)) else eo
            _reg_edge(onm, pk_sh, pk_el, eff_edge_st, sp.node_id, est_idx[u])
            is_comp_out = isinstance(
                eff_edge_st.codec.unwrap_transforms().core,
                (BlockSplitSum, ResidualCode, SubspaceSplitSum, SparseOutlierSplit, RecurrentCarryCodec, KVCacheCodec),
            )
            if len(eff_edge_st.streams) > 1 or is_comp_out:
                out_names_list.extend(_register_sideband_streams(onm, eff_edge_st, osh, oel, sp.node_id, est_idx[u]))
        out_names = tuple(out_names_list)

        op_in_state, op_plan, op_isa, tp_obj = ch.input_state, ch.plan, ch.isa, ch.tile_program
        if support := ch.output_row_support:
            tp_obj = dc_replace(tp_obj, n=support.n_active, metadata=(*tp_obj.metadata, ("output_row_support", support)))
        op_est_us = est_idx[u]
        active_wc = ch.weight_codec if isinstance(ch.weight_codec, CodecExpr) else (sp.weight_codec if isinstance(sp.weight_codec, CodecExpr) else (tp_obj.weight_codec if isinstance(tp_obj.weight_codec, CodecExpr) else None))

        op_attrs_d = nd.attrs
        if isinstance(sp.op, TransferOp) and ch.wire_codec: op_attrs_d = op_attrs_d.updated(dp_wire_codec=ch.wire_codec)
        if active_wc is not None: op_attrs_d = op_attrs_d.updated(codec_expr=active_wc, weight_codec=active_wc)
        if ch.bilinear_pair is not None: op_attrs_d = op_attrs_d.updated(bilinear_pair=ch.bilinear_pair)
        if bool(dict(tp_obj.metadata).get("skip_fwht", False)): op_attrs_d = op_attrs_d.updated(skip_fwht=True)
        if isinstance(sp.op, ContractOp):
            w_row = (int(op_in_state.basis.walsh_row) & 63) if isinstance(op_in_state.basis, Fwht64Basis) else (int(sp.layer_idx) & 63)
            ant_b_op = op_in_state.basis.to_ortho_basis()[0] if (isinstance(op_in_state.basis, Fwht64Basis) and op_in_state.basis.rad_sign_mask is not None) else antithetic_fwht64_basis(w_row)
            op_attrs_d = op_attrs_d.updated(walsh_row=w_row if op_attrs_d.walsh_row is None else op_attrs_d.walsh_row, antithetic_basis=op_attrs_d.antithetic_basis or ant_b_op)
            if ch.activation is not None and ch.weight_codec != ATOM_ZERO:
                a_edge, weight_edge = rewired_in[:2]
                bindings = _emit_nax_activation_seam(a_edge, weight_edge, ch.activation)
                if not ch.activation.replaces_input:
                    op_attrs_d = op_attrs_d.updated(act_sideband_edges=bindings)
                op_est_us -= ch.activation.conversion_us
                activation_edges = tuple(edge for _, edge in bindings)
                if ch.activation.replaces_input or (a_edge in prod_ir and not any(a_edge in prev.out_edges for prev in final_ops)):
                    rewired_in[0], *activation_edges = activation_edges
                rewired_in.extend(activation_edges)
            elif rewired_in:
                a_edge = rewired_in[0]
                if op_in_state.has_row_scale or op_in_state.has_blk64_scale:
                    if (se_nm := _primary_scale_edge(a_edge, op_in_state)) is not None: op_attrs_d = op_attrs_d.updated(act_scale_edge=se_nm)
                if (sb_a := sideband_edges_of.get(a_edge)):
                    op_attrs_d = op_attrs_d.updated(act_sideband_edges=tuple(sorted(sb_a.items())))
                if op_in_state.has_row_scale:
                    if (hi_nm := hi_edge_of.get(a_edge) or (orig_act_in if (orig_act_in is not None and orig_act_in != a_edge and estate.get(orig_act_in, STD_BF16_STATE).is_bf16) else None)) is not None: op_attrs_d = op_attrs_d.updated(act_hi_edge=hi_nm)
        final_ops.append(SolvedTileOp(sp.node_id, sp.op_kind, tp_obj, tuple(rewired_in), out_names, op_in_state, eo, op_isa, op_plan, ep_ops, False, None, None, op_est_us, nd, op_attrs_d, bilinear_pair=ch.bilinear_pair))
        if nd.effects.mutates:
            activation_seams.clear()
            conv_cache.clear()

    # Shared-weight multi-consumer frame coherence (Checklist 02 L39):
    # Price & materialize either (a) one shared image + output basis seam under tight VRAM budget,
    # or (b) deterministic, order-independent per-frame packed variants (edge_name, frame_key).
    shared_weight_variants: dict[str, dict[str, Any]] = {}
    w_consumers: dict[str, list[tuple[int, int]]] = {}
    for oi, op_c in enumerate(final_ops):
        if op_c.is_inserted_seam:
            continue
        for sl_i, ein_w in enumerate(op_c.in_edges):
            if eis_w.get(ein_w, False):
                w_consumers.setdefault(ein_w, []).append((oi, sl_i))
    resident_w_bytes_est = sum(
        (int(mg.values[wn].nbytes) if (wn in mg.values and int(mg.values[wn].nbytes) > 0) else _compute_edge_nbytes(eelems.get(wn, 0), estate[wn]))
        for wn in estate if eis_w.get(wn, False)
    )
    post_insert_seams: dict[int, list[SolvedTileOp]] = {}
    for w_nm in w_consumers:
        c_list = w_consumers[w_nm]
        if len(c_list) < 2:
            continue
        cons_fks: list[tuple[int, int, tuple[Any, ...], CodecExpr | None]] = []
        for oi, sl_i in c_list:
            op_c = final_ops[oi]
            ad_c = op_c.attrs
            wc_c = (
                op_c.tile_program.weight_codec
                if (op_c.tile_program is not None and isinstance(op_c.tile_program.weight_codec, CodecExpr))
                else (ad_c.weight_codec if isinstance(ad_c.weight_codec, CodecExpr) else None)
            )
            oe_st = estate.get(op_c.out_edges[0], op_c.out_state) if op_c.out_edges else op_c.out_state
            support = dict(op_c.tile_program.metadata).get("output_row_support") if op_c.tile_program else None
            fk_c = _consumer_weight_frame_key(op_c.in_state, oe_st, wc_c, op_c.plan, op_c.lowering_isa, support)
            cons_fks.append((oi, sl_i, fk_c, wc_c))
        unique_fks = sorted({fk_c for _, _, fk_c, _ in cons_fks}, key=repr)
        if len(unique_fks) <= 1:
            continue
        same_in_and_wc = len({(fk[0], fk[2], fk[3]) for fk in unique_fks}) == 1
        w_nel = eelems.get(w_nm, 0)
        w_sh = eshape.get(w_nm, ())
        w_base_st = estate[w_nm]
        w_one_bytes = max(
            1,
            int(mg.values[w_nm].nbytes) if (w_nm in mg.values and int(mg.values[w_nm].nbytes) > 0) else _compute_edge_nbytes(w_nel, w_base_st),
        )
        opt_b_extra_bytes = (len(unique_fks) - 1) * w_one_bytes
        opt_a_us = math.inf
        if same_in_and_wc:
            opt_a_us = 0.0
            for oi, _sl_i, fk_c, _wc_c in cons_fks:
                if fk_c[1][0] != "id":
                    op_c = final_ops[oi]
                    onm = op_c.out_edges[0] if op_c.out_edges else ""
                    if onm and onm in estate:
                        orig_out_st = estate[onm]
                        id_out_st = STD_F32_STATE if orig_out_st.is_f32 else STD_BF16_STATE
                        opt_a_us += estimate_seam_transition_us(id_out_st, orig_out_st, eelems.get(onm, 1), node)[0]
        use_opt_a = (
            same_in_and_wc
            and memory_budget_bytes is not None
            and (resident_w_bytes_est + opt_b_extra_bytes) > int(memory_budget_bytes)
        )
        if use_opt_a:
            # Option (a): keep one shared packed image (Identity output basis) + cheap output basis seam.
            shared_weight_variants[w_nm] = {
                "base_edge": w_nm,
                "frame_key": repr(unique_fks[0]),
                "mode": "shared_image_plus_epilogue_seam",
                "option_a_us": round(float(opt_a_us), 4),
                "option_b_extra_bytes": int(opt_b_extra_bytes),
            }
            for oi, _sl_i, fk_c, _wc_c in cons_fks:
                if fk_c[1][0] == "id":
                    continue
                op_c = final_ops[oi]
                if not op_c.out_edges:
                    continue
                onm = op_c.out_edges[0]
                orig_out_st = estate[onm]
                id_out_st = STD_F32_STATE if orig_out_st.is_f32 else STD_BF16_STATE
                pre_nm = f"{onm}__pre_out_basis_{seam_ctr}"
                seam_ctr += 1
                osh_c, oel_c = eshape.get(onm, ()), eelems.get(onm, 1)
                _reg_edge(pre_nm, osh_c, oel_c, id_out_st, op_c.op_id, op_c.est_us)
                new_outs = (pre_nm, *op_c.out_edges[1:])
                new_tp_c = op_c.tile_program
                if new_tp_c is not None and new_tp_c.epilogue.out_type is not None:
                    ot_c = new_tp_c.epilogue.out_type
                    id_dom = MixedTensorDomain.uniform(ot_c.domain.effective_k_raw, ot_c.domain.primary_atom, basis="id")
                    new_tp_c = dc_replace(new_tp_c, epilogue=dc_replace(new_tp_c.epilogue, out_type=dc_replace(ot_c, domain=id_dom)))
                final_ops[oi] = dc_replace(op_c, out_edges=new_outs, out_state=id_out_st, tile_program=new_tp_c)
                cid_out = f"seam_{seam_ctr}_{pre_nm}"
                seam_ctr += 1
                s_rows = max(1, int(math.prod(osh_c[:-1]))) if len(osh_c) >= 2 else 1
                s_cols = max(1, int(osh_c[-1])) if osh_c else max(1, int(oel_c))
                sprog_o = lift_repr_convert_to_tile_ir(s_rows, s_cols, src_basis="id", dst_basis="fwht64", src_codomain=id_out_st.exec_codomain, dst_codomain=orig_out_st.exec_codomain, name=cid_out)
                had_ob_o = orig_out_st.basis if isinstance(orig_out_st.basis, Fwht64Basis) else FWHT64_BASIS_TYPE
                sprog_o = dc_replace(sprog_o, metadata=tuple(sprog_o.metadata) + (("walsh_row", int(had_ob_o.walsh_row) & 63), ("rad_sign_mask", int(had_ob_o.effective_rad_sign_mask))))
                ssolved_o, splan_o = _solve_program_and_plan(sprog_o, node)
                sus_o = estimate_seam_transition_us(id_out_st, orig_out_st, oel_c, node)[0]
                eprod[onm] = cid_out
                post_insert_seams.setdefault(oi, []).append(
                    SolvedTileOp(cid_out, "repr_convert", ssolved_o, (pre_nm,), (onm,), id_out_st, orig_out_st, splan_o.lowering_isa, splan_o, (), True, id_out_st, orig_out_st, sus_o, None, (("epilogue_ops", _epilogue_ops_for_transition(id_out_st, orig_out_st)), ("reason", "shared_weight_out_basis_seam"), ("source_edge", pre_nm)))
                )
        else:
            # Option (b): materialize deterministic, order-independent per-frame packed variants.
            fk_to_var: dict[tuple[Any, ...], str] = {}
            fk_to_wc: dict[tuple[Any, ...], CodecExpr | None] = {}
            for _oi, _sl_i, fk_c, wc_c in cons_fks:
                fk_to_wc.setdefault(fk_c, wc_c)
            for fk_u in unique_fks:
                fk_hash = hashlib.sha1(repr(fk_u).encode("utf-8")).hexdigest()[:8]
                v_edge = f"{w_nm}__fv_{fk_hash}"
                fk_to_var[fk_u] = v_edge
                wc_u = fk_to_wc.get(fk_u)
                in_bk_u = fk_u[0]
                if isinstance(wc_u, CodecExpr):
                    v_st = PhysicalEdgeRepr.from_codec(wc_u)
                    if in_bk_u[0] == "fwht64" and not v_st.is_fwht64:
                        fb_u = Fwht64Basis(walsh_row=int(in_bk_u[1]) & 63, rad_sign_mask=int(in_bk_u[2]), block_size=int(in_bk_u[3]), is_transposed=bool(in_bk_u[4]))
                        v_st = dc_replace(v_st, basis=fb_u)
                else:
                    if in_bk_u[0] == "fwht64":
                        fb_u = Fwht64Basis(walsh_row=int(in_bk_u[1]) & 63, rad_sign_mask=int(in_bk_u[2]), block_size=int(in_bk_u[3]), is_transposed=bool(in_bk_u[4]))
                        v_st = dc_replace(w_base_st, basis=fb_u)
                    else:
                        v_st = dc_replace(w_base_st, basis=IDENTITY_BASIS_TYPE)
                _reg_edge(v_edge, w_sh, w_nel, v_st, None, 0.0, True)
                w_has_codec[v_edge] = bool(wc_u is not None)
                shared_weight_variants[v_edge] = {
                    "base_edge": w_nm,
                    "frame_key": repr(fk_u),
                    "in_basis": in_bk_u,
                    "out_basis": fk_u[1],
                    "wc_label": fk_u[2],
                    "per_row_i8": bool(fk_u[3]),
                    "mode": "per_frame_variant",
                    "option_a_us": None if math.isinf(opt_a_us) else round(float(opt_a_us), 4),
                    "option_b_extra_bytes": int(opt_b_extra_bytes),
                }
            for oi, sl_i, fk_c, _wc_c in cons_fks:
                op_c = final_ops[oi]
                new_ins = list(op_c.in_edges)
                new_ins[sl_i] = fk_to_var[fk_c]
                final_ops[oi] = dc_replace(op_c, in_edges=tuple(new_ins))
            resident_w_bytes_est += opt_b_extra_bytes
    if post_insert_seams:
        rebuilt_ops: list[SolvedTileOp] = []
        for oi, op_c in enumerate(final_ops):
            rebuilt_ops.append(op_c)
            if oi in post_insert_seams:
                rebuilt_ops.extend(post_insert_seams[oi])
        final_ops = rebuilt_ops

    # Zero-copy IndexMapOp pullback elision (Checklist 02 L46):
    # Rewrite transpose/slice/broadcast/reshape ops feeding ContractOp consumers directly into
    # composed LayoutMorphism pullbacks on TileMonoidProgram inputs, eliminating DRAM copies.
    elided_pullbacks: dict[str, dict[str, Any]] = {}
    pers_early = {e for p in state_pairs for e in p} | {e for p in persistent_ports for e in (p.in_edge, p.out_edge, p.step_cursor_edge) if e is not None}
    out_early = set(output_names) if output_names is not None else None
    while True:
        changed_pb = False
        edge_cons_pb: dict[str, list[tuple[int, int]]] = {}
        for oi_c, op_c in enumerate(final_ops):
            for sl_c, ein_c in enumerate(op_c.in_edges):
                edge_cons_pb.setdefault(ein_c, []).append((oi_c, sl_c))
        for oi_m, op_m in enumerate(final_ops):
            top_m = _solved_op_tile_op(op_m)
            if not isinstance(top_m, IndexMapOp) or top_m.kind not in (IndexMapKind.TRANSPOSE, IndexMapKind.SLICE, IndexMapKind.BROADCAST, IndexMapKind.RESHAPE, IndexMapKind.VIEW):
                continue
            if len(op_m.in_edges) != 1 or len(op_m.out_edges) != 1:
                continue
            src_e, dst_e = op_m.in_edges[0], op_m.out_edges[0]
            if src_e not in estate or dst_e not in estate or dst_e in pers_early or (out_early is not None and dst_e in out_early):
                continue
            cons_m = edge_cons_pb.get(dst_e, [])
            if not cons_m:
                continue
            src_st = estate[src_e]
            eb_m = 4 if src_st.is_f32 else (2 if src_st.is_bf16 else 1)
            lm_step = _build_index_map_pullback_layout(op_m, eshape.get(src_e, ()), eshape.get(dst_e, ()), eb_m)
            if lm_step is None:
                continue
            kind_m = top_m.kind
            ad_m = op_m.attrs
            can_elide_all = True
            planned_rewires: list[tuple[int, int, LayoutMorphism, bool]] = []
            for ci, cslot in cons_m:
                cop = final_ops[ci]
                ctop = _solved_op_tile_op(cop)
                ctp = cop.tile_program
                if not isinstance(ctop, ContractOp) or ctp is None or int(ctp.batch) != 1 or cslot not in (0, 1) or cslot >= len(ctp.inputs):
                    can_elide_all = False; break
                if cop.plan is not None and cop.plan.exec_mode == ExecutionMode.CODEBOOK_SPACE:
                    can_elide_all = False; break
                if isinstance(ctp.weight_codec, CodecExpr) and isinstance(ctp.weight_codec.unwrap_transforms().core, OzakiCrtCode):
                    can_elide_all = False; break
                if cslot == 0:
                    if cop.in_state != src_st:
                        can_elide_all = False; break
                    has_sb_scale = cop.in_state.has_row_scale or cop.in_state.has_blk64_scale or cop.in_state.is_radix_packed or cop.in_state.has_outlier_split
                    if has_sb_scale:
                        r_src = len(eshape.get(src_e, ()))
                        sl_dim = int((ad_m.slice_dim if ad_m.slice_dim is not None else ad_m.dim if ad_m.dim is not None else top_m.concat_dim) or 0) % max(1, r_src)
                        if not ((kind_m is IndexMapKind.RESHAPE and eshape.get(src_e, (0,))[-1] == eshape.get(dst_e, (-1,))[-1]) or (kind_m is IndexMapKind.SLICE and sl_dim != 0)):
                            can_elide_all = False; break
                    t_rows, t_cols = int(ctp.m), int(ctp.k)
                else:
                    wc_b_core = ctp.weight_codec.unwrap_transforms().core if isinstance(ctp.weight_codec, CodecExpr) else None
                    if eis_w.get(src_e, False) and isinstance(ctp.weight_codec, CodecExpr) and not (isinstance(wc_b_core, CodecAtom) and wc_b_core.kind in (AtomKind.BF16, AtomKind.FP32)):
                        can_elide_all = False; break
                    t_rows, t_cols = int(ctp.n), int(ctp.k)
                prev_lay = ctp.inputs[cslot].layout
                is_prev_custom = prev_lay is not None and (prev_lay.offset_bytes != 0 or not prev_lay.is_linearly_contiguous())
                eff_lm = lm_step.compose(prev_lay) if (is_prev_custom and prev_lay is not None) else lm_step
                lm_2d = _flatten_layout_to_2d(eff_lm, t_rows, t_cols)
                if lm_2d is None:
                    can_elide_all = False; break
                # Check if 2D transpose hardware flag needs flipping (sr == 1 and sc != 1).
                need_trans = bool(int(lm_2d.strides[-2]) == 1 and int(lm_2d.strides[-1]) != 1)
                if need_trans and cop.plan is not None and int(cop.plan.split_factor) > 1 and cop.lowering_isa not in (LoweringISA.SM120_TC, LoweringISA.SM120_SIMT):
                    can_elide_all = False; break
                # For slot 0 with TG-pipelined quantized weights or i8, disallow non-unit K stride unless hardware trans_a (sr == 1).
                if cslot == 0 and int(lm_2d.strides[-1]) != 1 and not need_trans:
                    if cop.plan is not None and cop.plan.exec_codomain == ExecCodomain.I8:
                        can_elide_all = False; break
                planned_rewires.append((ci, cslot, lm_2d, need_trans))
            if not can_elide_all:
                continue
            for ci, cslot, lm_2d, need_trans in planned_rewires:
                cop = final_ops[ci]
                ctp = cop.tile_program
                assert ctp is not None
                new_in_edges = list(cop.in_edges)
                new_in_edges[cslot] = src_e
                new_inputs = list(ctp.inputs)
                new_inputs[cslot] = dc_replace(new_inputs[cslot], layout=lm_2d)
                new_op_c = ctp.op
                new_md_list = [(k, v) for k, v in ctp.metadata if k != ("trans_a" if cslot == 0 else "trans_b")]
                if isinstance(new_op_c, ContractOp):
                    if cslot == 0:
                        new_op_c = dc_replace(new_op_c, trans_a=need_trans)
                        new_md_list.append(("trans_a", need_trans))
                    else:
                        new_tb = not need_trans
                        new_op_c = dc_replace(new_op_c, trans_b=new_tb)
                        new_md_list.append(("trans_b", new_tb))
                new_ctp = dc_replace(ctp, inputs=tuple(new_inputs), op=new_op_c, metadata=tuple(new_md_list))
                cop_ad = cop.attrs
                if cslot == 0:
                    if (se_src := _primary_scale_edge(src_e, cop.in_state)) is not None:
                        cop_ad = cop_ad.updated(act_scale_edge=se_src)
                    if (sb_src := sideband_edges_of.get(src_e)):
                        cop_ad = cop_ad.updated(act_sideband_edges=tuple(sorted(sb_src.items())))
                    if (hi_src := hi_edge_of.get(src_e)) is not None:
                        cop_ad = cop_ad.updated(act_hi_edge=hi_src)
                final_ops[ci] = dc_replace(cop, in_edges=tuple(new_in_edges), tile_program=new_ctp, attrs=cop_ad)
            elided_pullbacks[op_m.op_id] = {
                "kind": kind_m,
                "src_edge": src_e,
                "dst_edge": dst_e,
                "consumers": [final_ops[ci].op_id for ci, _, _, _ in planned_rewires],
                "layouts": [(final_ops[ci].op_id, list(lm.shape), list(lm.strides), int(lm.offset_bytes)) for ci, _, lm, _ in planned_rewires],
            }
            del final_ops[oi_m]
            changed_pb = True
            break
        if not changed_pb:
            break

    if pinned_edge_states:
        pin_out_names = list(output_names) if output_names is not None else [nm for nm in pinned_edge_states if nm in eprod]
        for onm in pin_out_names:
            tgt_st_p = pinned_edge_states.get(onm)
            if tgt_st_p is None or tgt_st_p == STD_ZERO_STATE or onm not in estate or estate[onm] == tgt_st_p:
                continue
            cur_st_p = estate[onm]
            prod_oi = next((i for i, op_c in enumerate(final_ops) if onm in op_c.out_edges), None)
            if prod_oi is None:
                continue
            pre_nm = f"{onm}__pre_pin_{seam_ctr}"
            cid_pin = f"seam_{seam_ctr}_{onm}_out"
            seam_ctr += 1
            osh_p, oel_p = eshape.get(onm, ()), eelems.get(onm, 1)
            prod_op_p = final_ops[prod_oi]
            _reg_edge(pre_nm, osh_p, oel_p, cur_st_p, prod_op_p.op_id, prod_op_p.est_us)
            final_ops[prod_oi] = dc_replace(
                prod_op_p,
                out_edges=tuple(pre_nm if oe == onm else oe for oe in prod_op_p.out_edges),
            )
            # Rewire any internal consumer expecting cur_st_p to read pre_nm directly
            for ci_p, op_cp in enumerate(final_ops):
                if ci_p != prod_oi and onm in op_cp.in_edges and op_cp.in_state == cur_st_p:
                    final_ops[ci_p] = dc_replace(op_cp, in_edges=tuple(pre_nm if ie == onm else ie for ie in op_cp.in_edges))
            sus_p = estimate_seam_transition_us(cur_st_p, tgt_st_p, oel_p, node)[0]
            s_md_p: list[tuple[str, Any]] = ([("rad_sign_mask", int(RAD_FWHT64_BASIS.rad_sign_mask))] if tgt_st_p.is_fwht64 else [])
            s_at_p: list[tuple[str, Any]] = [("epilogue_ops", _epilogue_ops_for_transition(cur_st_p, tgt_st_p)), ("reason", "pinned_output_state_seam"), ("source_edge", pre_nm)]
            _emit_seam(pre_nm, cur_st_p, tgt_st_p, osh_p, oel_p, cid_pin, onm, s_md_p, s_at_p, override_us=sus_p)

    consumed: set[str] = set(); produced: set[str] = set(); fw_step: dict[str, int] = {}; lr_step: dict[str, int] = {}; use_steps_map: dict[str, set[int]] = {}; ref_order: list[str] = []
    seen_ref: set[str] = set()
    hb_edges: list[tuple[int, int]] = []
    last_step_by_stream: dict[int, int] = {}
    pt_tx_lane_rr = 0
    for si, op in enumerate(final_ops):
        op_ad = op.attrs
        sid, pt_tx_lane_rr = _assign_op_stream_id(op, world_size, pt_tx_lane_rr)
        if sid in last_step_by_stream:
            hb_edges.append((last_step_by_stream[sid], si))
        last_step_by_stream[sid] = si
        sb_in_edges = tuple(
            e for _r, e in (op_ad.act_sideband_edges or ())
            if isinstance(e, str) and e in estate
        )
        for ein in (*op.in_edges, *(e for e in (op_ad.act_scale_edge, op_ad.act_hi_edge) if isinstance(e, str) and e in estate), *sb_in_edges):
            if ein not in seen_ref: seen_ref.add(ein); ref_order.append(ein)
            consumed.add(ein); lr_step[ein] = max(lr_step.get(ein, si), si)
            use_steps_map.setdefault(ein, set()).add(si)
            if (p_step := fw_step.get(ein)) is not None and p_step != si:
                hb_edges.append((p_step, si))
        for eout in op.out_edges:
            if eout not in seen_ref: seen_ref.add(eout); ref_order.append(eout)
            produced.add(eout); fw_step.setdefault(eout, si)
    dag_hb = build_happens_before_closure(len(final_ops), hb_edges) if len(last_step_by_stream) > 1 else None
    w_list = [nm for nm in ref_order if eis_w.get(nm, False)]; w_set, in_list, out_list = set(w_list), [], []
    for nm in (*(input_names or ()), *ref_order):
        if nm in estate and nm not in w_set and nm not in in_list and (nm in (input_names or ()) or nm not in produced):
            if nm not in seen_ref: seen_ref.add(nm); ref_order.append(nm)
            in_list.append(nm)
    if output_names is not None:
        for nm in output_names:
            if nm in estate and nm not in w_set and nm not in out_list:
                if nm not in seen_ref: seen_ref.add(nm); ref_order.append(nm)
                out_list.append(nm)
    else: out_list = [nm for nm in ref_order if nm in produced and nm not in consumed and nm not in w_set]
    in_set, out_set = set(in_list), set(out_list)
    pers_set = {e for p in state_pairs for e in p} | {e for p in persistent_ports for e in (p.in_edge, p.out_edge, p.step_cursor_edge) if e is not None}
    op_by_id = {op.op_id: op for op in final_ops}
    is_ad_graph = bool(mg.metadata.get("ad_differentiated", False))
    ad_remat_pinned = {str(x) for x in (mg.metadata.get("ad_remat_pinned") or ())}
    enbytes, lifetimes = {}, []
    for nm in ref_order:
        st, nel, val = estate[nm], eelems.get(nm, 0), mg.values.get(nm)
        if st.is_zero or st.bytes_per_elem <= 0.0 or _val_is_zero(val): nb = 0
        elif nm in w_set and val is not None and val.nbytes > 0: nb = int(val.nbytes) if (w_has_codec.get(nm, False) or not _val_is_plain_bf16(val)) else _compute_edge_nbytes(nel, st)
        elif val is not None and val.nbytes > 0 and (val.mg_dtype in (MG_DTYPE_I32, MG_DTYPE_U32) or st.is_index or st == _infer_external_value_state(val)): nb = int(val.nbytes)
        else: nb = _compute_edge_nbytes(nel, st)
        enbytes[nm] = nb
        if nm not in in_set and nm not in out_set and nm not in w_set and nm not in pers_set:
            ds = fw_step[nm]
            u_steps = tuple(sorted(use_steps_map.get(nm, {ds})))
            is_pinned = nm in ad_remat_pinned
            if is_ad_graph and not is_pinned:
                prod_op = op_by_id.get(eprod.get(nm) or "")
                p_ir = prod_op.orig_ir_node if (prod_op is not None and not prod_op.is_inserted_seam) else None
                can_remat = (
                    p_ir is not None
                    and p_ir.attrs.ad_phase == ADPhase.FORWARD
                    and not p_ir.effects.mutates
                    and p_ir.effects.collective is None
                    and p_ir.effects.fence_scope == "NONE"
                    and tile_op_is_rematerializable(p_ir.op)
                )
                is_pinned = not can_remat
            lifetimes.append(BufferLifetime(nm, nb, ds, max(ds, lr_step.get(nm, ds)), 256, is_pinned, remat_cost_us=eprod_us.get(nm, 0.0), use_steps=u_steps))
    rports, seen_sp = list(persistent_ports), {(p.in_edge, p.out_edge) for p in persistent_ports}
    for ie, oe in state_pairs:
        if (ie, oe) not in seen_sp:
            sz = lambda en: enbytes[en] if en in enbytes else (int(mg.values[en].nbytes) if (en in mg.values and mg.values[en].nbytes > 0) else _compute_edge_nbytes(_infer_edge_shape_and_elems(en, mg.values)[1], _infer_external_value_state(mg.values[en]) if en in mg.values else STD_BF16_STATE))
            rports.append(PersistentStatePort(f"state_{ie}", ie, oe, max(sz(ie), sz(oe)))); seen_sp.add((ie, oe))
    def _compute_transfer_slab_bytes(sop: SolvedTileOp, cex: Any) -> int:
        return compute_transfer_slab_bytes(
            sop, cex, enbytes=enbytes, node=node, world_size=world_size, eff_dma_caps=eff_dma_caps,
        )

    def _pack_page_table_with_workspaces(*, strict_budget: bool = False, cex_ledger: Any = None) -> tuple[list[OpScratchSpec], tuple[BufferLifetime, ...], tuple[WaveSlabLifetime, ...], CooperativePageTablePlan]:
        sc_l: list[OpScratchSpec] = []
        slabs_l: list[WaveSlabLifetime] = []
        is_apple_pt = node.supports_isa(LoweringISA.APPLE_NAX) or node.memory_model == MemoryModel.UNIFIED_ZERO_COPY
        for si, sop in enumerate(final_ops):
            osp = _infer_solved_op_scratch_specs(si, sop, eshape)
            if osp: sc_l.extend(osp)
            new_sids = tuple(s.scratch_id for s in osp)
            if new_sids != sop.scratch_ids: final_ops[si] = dc_replace(sop, scratch_ids=new_sids)
            if world_size > 1 and isinstance(_solved_op_tile_op(sop), TransferOp):
                cex_s = cex_ledger.get("collective_execution", sop.op_id) if cex_ledger is not None else None
                tx_bytes = _compute_transfer_slab_bytes(sop, cex_s)
                if tx_bytes > 0:
                    slabs_l.append(WaveSlabLifetime(f"__slab_{sop.op_id}", tx_bytes, si, si + 1, vc_id=len(slabs_l) & 0xFF, owner_op_id=sop.op_id))
        lt_t = tuple(lifetimes) + scratch_specs_to_lifetimes(sc_l)
        sl_t = tuple(slabs_l)
        return sc_l, lt_t, sl_t, pack_cooperative_page_table(
            (ProgramPageTableEntry("main", 0, lt_t, sl_t, tuple(rports)),),
            page_bytes=(16384 if (is_apple_pt and world_size > 1) else 4096),
            max_total_bytes=memory_budget_bytes, happens_before=dag_hb, strict_budget=strict_budget,
        )

    all_sc, all_lt, all_slabs, pt_plan = _pack_page_table_with_workspaces(strict_budget=False)
    if memory_budget_bytes is not None:
        while pt_plan.remat_checkpoints or int(pt_plan.total_page_table_bytes) > int(memory_budget_bytes):
            best_swap: tuple[float, int, ParetoTilePlan] | None = None
            for si, sop in enumerate(final_ops):
                if sop.plan is None or int(sop.plan.split_factor) <= 1 or sop.tile_program is None or not sop.tile_program.pareto_frontier: continue
                cur_sc_b = sum(int(s.size_bytes) for s in _infer_solved_op_scratch_specs(si, sop, eshape))
                if cur_sc_b <= 0: continue
                cands_low = [pl for pl in sop.tile_program.pareto_frontier if int(pl.split_factor) < int(sop.plan.split_factor) and pl.exec_codomain == sop.plan.exec_codomain]
                if not cands_low: continue
                pref_sp1 = [pl for pl in cands_low if int(pl.split_factor) == 1]
                alt = min(pref_sp1 or cands_low, key=lambda pl: (float(pl.est_us), int(pl.split_factor)))
                alt_sc_b = sum(int(s.size_bytes) for s in _infer_solved_op_scratch_specs(si, dc_replace(sop, plan=alt, lowering_isa=alt.lowering_isa), eshape))
                if alt_sc_b >= cur_sc_b: continue
                score = float(cur_sc_b - alt_sc_b) / max(0.01, float(alt.est_us) - float(sop.plan.est_us))
                if best_swap is None or score > best_swap[0]: best_swap = (score, si, alt)
            if best_swap is None: break
            _, swap_i, swap_pl = best_swap
            old_op = final_ops[swap_i]
            new_tp = dc_replace(old_op.tile_program, selected_plan=swap_pl) if old_op.tile_program is not None else None
            final_ops[swap_i] = dc_replace(old_op, tile_program=new_tp, plan=swap_pl, lowering_isa=swap_pl.lowering_isa, est_us=float(swap_pl.est_us))
            all_sc, all_lt, all_slabs, pt_plan = _pack_page_table_with_workspaces(strict_budget=False)
        if int(pt_plan.total_page_table_bytes) > int(memory_budget_bytes):
            raise ValueError(
                f"SolvedTileGraph page table exceeded memory_budget_bytes "
                f"({pt_plan.total_page_table_bytes} > {int(memory_budget_bytes)}) after rematerialization & split-K downgrade"
            )
    if _expand_split_ops_before_packing(
        final_ops, ref_order, seen_ref, eshape, eelems, estate, enbytes, eprod, eprod_us,
        fw_step, lr_step, use_steps_map, in_set, out_set, w_set, pers_set, lifetimes,
    ):
        hb_exp: list[tuple[int, int]] = []
        lbs_exp: dict[int, int] = {}
        exp_tx_rr = 0
        for si, op in enumerate(final_ops):
            sid, exp_tx_rr = _assign_op_stream_id(op, world_size, exp_tx_rr)
            if sid in lbs_exp:
                hb_exp.append((lbs_exp[sid], si))
            lbs_exp[sid] = si
            for ein in _op_all_read_edges(op, estate):
                if (p_step := fw_step.get(ein)) is not None and p_step != si:
                    hb_exp.append((p_step, si))
        dag_hb = build_happens_before_closure(len(final_ops), hb_exp) if len(lbs_exp) > 1 else None
        all_sc, all_lt, all_slabs, pt_plan = _pack_page_table_with_workspaces(strict_budget=False)
    main_offs, ckpt_set, final_edges = pt_plan.offsets_for_role("main", BufferRole.TEMPORARY), {ref.symbol for ref in pt_plan.remat_checkpoints if ref.program == "main" and ref.role == BufferRole.TEMPORARY}, {}
    sc_off = pt_plan.scratch_for("main")
    for nm in ref_order:
        ii, io, iw = nm in in_set, nm in out_set, nm in w_set
        if ii or io or iw or nm in pers_set or nm in ckpt_set: off = -1
        elif (poff := main_offs.get(nm)) is not None:
            if (off := int(poff)) < 0: raise RuntimeError(f"Intermediate edge {nm!r} received negative page_table offset={off}")
        else: raise RuntimeError(f"Intermediate edge {nm!r} has no page-table slot assignment")
        final_edges[nm] = SolvedTileEdge(nm, eshape.get(nm, ()), eelems.get(nm, 0), estate[nm], enbytes[nm], off, ii, io, iw, eprod.get(nm))
    for op in final_ops:
        op_t = _solved_op_tile_op(op)
        op_ad = op.attrs
        is_split_s2 = op_ad.split_stage == SplitStage.FINAL
        s2_partials = set(dict(op_ad.split_partial_edge_map or ()).values()) if is_split_s2 else set()
        activation_inputs = (set(dict(op_ad.act_sideband_edges or ()).values())
                             if op.plan is not None and op.plan.exec_mode == ExecutionMode.PER_STRATUM_NAX else set())
        for ei, enm in enumerate(op.in_edges):
            if enm not in final_edges: raise RuntimeError(f"Op {op.op_id!r} references unknown input edge {enm!r}")
            ed = final_edges[enm]
            if ed.is_weight or enm in activation_inputs or _skip_edge_state_check(op_t, ei, len(op.in_edges), ed.state): continue
            if is_split_s2 and enm not in s2_partials: continue
            exp_in_st = _had_bf16_state_from_codec(op.tile_program.weight_codec) if (ei == 1 and op.tile_program is not None and _is_had_act_act_ta(op_t, op.tile_program.weight_codec)) else op.in_state
            if ed.state != exp_in_st: raise RuntimeError(f"Representation mismatch at {op.op_id!r} ({op.op_kind}): {enm!r} {ed.state.pretty()} != {exp_in_st.pretty()}")
    raw_reps = mg.metadata.get("coded_edge_reps")
    raw_reps_m = raw_reps if isinstance(raw_reps, Mapping) else None
    jac_sens_map = dict(dp_plan.sensitivities)
    h_traces: dict[str, float] = {}
    md_ht = mg.metadata.get("hessian_traces") if isinstance(mg.metadata, Mapping) else None
    if isinstance(md_ht, Mapping):
        for hk, hv in md_ht.items():
            h_traces[str(hk)] = max(1e-6, float(hv))
    j_curv_by_op: dict[str, float] = {}
    for sp in specs:
        if sp.idx in jac_sens_map:
            # Logit variance scales quadratically with Jacobian sensitivity: H_eff = J_l^2 when explicit Hessian trace is absent.
            j_curv = float(jac_sens_map[sp.idx]) ** 2
            j_curv_by_op[sp.node_id] = j_curv
            h_traces.setdefault(f"{sp.node_id}:weight", j_curv)
            if sp.ir_node is not None:
                for inp in sp.ir_node.inputs:
                    if inp is not None and inp in final_edges:
                        h_traces.setdefault(inp, j_curv)
                for out_nm in sp.ir_node.outputs:
                    if out_nm is not None and out_nm in final_edges:
                        h_traces.setdefault(out_nm, j_curv)
    for op in final_ops:
        if (jc := j_curv_by_op.get(op.op_id)) is not None:
            for enm in (*op.in_edges, *op.out_edges):
                if enm in final_edges:
                    h_traces.setdefault(enm, jc)
    err_temp = float(eff_budget.temperature)
    err_cert = _aggregate_error_certificate(final_ops, final_edges, raw_reps_m, temperature=err_temp, hessian_traces=h_traces)
    if error_budget is not None:
        caller_pinned_err_names: set[str] = set(eff_pinned.keys()) if eff_pinned else set()
        if eff_weight_codecs:
            caller_pinned_err_names.update(eff_weight_codecs.keys())
        for vn, iv in mg.values.items():
            if vn in final_edges and final_edges[vn].is_weight and isinstance(iv.codec_expr, CodecExpr):
                caller_pinned_err_names.add(vn)
        for v_nm, v_info in shared_weight_variants.items():
            b_nm = str(v_info.get("base_edge", ""))
            if v_nm in final_edges and (b_nm in caller_pinned_err_names or (b_nm in mg.values and isinstance(mg.values[b_nm].codec_expr, CodecExpr))):
                caller_pinned_err_names.add(v_nm)
        pinned_op_ids: set[str] = set()
        for sp in specs:
            if isinstance(sp.weight_codec, CodecExpr) and sp.ir_node is not None:
                pinned_op_ids.add(sp.node_id)
                for inp in sp.ir_node.inputs[1:]:
                    if inp is not None and inp in final_edges and final_edges[inp].is_weight:
                        caller_pinned_err_names.add(inp)
                caller_pinned_err_names.add(f"{sp.node_id}:weight")
        if pinned_op_ids:
            edge_consumers: dict[str, set[str]] = {}
            for op in final_ops:
                for ein in op.in_edges:
                    edge_consumers.setdefault(ein, set()).add(op.op_id)
            for op in final_ops:
                if op.is_inserted_seam:
                    for eout in op.out_edges:
                        cons = edge_consumers.get(eout, set())
                        if cons and cons <= pinned_op_ids:
                            caller_pinned_err_names.add(eout)
        verify_cert = (
            _aggregate_error_certificate(final_ops, final_edges, raw_reps_m, exclude_names=caller_pinned_err_names, temperature=err_temp, hessian_traces=h_traces)
            if caller_pinned_err_names
            else err_cert
        )
        verify_cert.verify_within_budget(error_budget, context="compile_to_solved_tile_graph")
    ledger = mg.solver_ledger.with_property("error_certificate", "graph", err_cert, producer="graph_lowering_dp.compile_to_solved_tile_graph", consumer_scope=SCOPE_VERIFICATION, allow_refine=True)
    sync_edges = derive_sync_edges_from_ops(final_ops, unified_memory_fabric=(node.memory_model == MemoryModel.UNIFIED_ZERO_COPY))
    for op in final_ops:
        if op.orig_ir_node is not None and isinstance((orig_nid := op.orig_ir_node.attrs.node_id), str) and orig_nid and orig_nid != op.op_id:
            ledger = ledger.remap_target(orig_nid, op.op_id, reason="compile_to_solved_tile_graph.op_id")
    ledger = _solve_collective_plans_into_ledger(ledger, final_ops, final_edges, node, world_size=world_size, rank=rank, participants=participants, fabric=eff_fabric, cluster=eff_cluster, dma_caps=eff_dma_caps, output_edges=out_list, edge_shape=eshape)
    # Re-pack cooperative page table with exact solved collective transport slab footprints so
    # every simultaneously live stage/peer/generation/flag/relay span is colored within budget.
    if world_size > 1 and any(isinstance(_solved_op_tile_op(sop), TransferOp) for sop in final_ops):
        all_sc, all_lt, all_slabs, pt_plan = _pack_page_table_with_workspaces(strict_budget=(memory_budget_bytes is not None), cex_ledger=ledger)
        main_offs = pt_plan.offsets_for_role("main", BufferRole.TEMPORARY)
        sc_off = pt_plan.scratch_for("main")
        for nm, ed in list(final_edges.items()):
            if nm in main_offs and ed.arena_offset_bytes >= 0:
                final_edges[nm] = dc_replace(ed, arena_offset_bytes=int(main_offs[nm]))
    wb_pairs = tuple(
        (str(p.out_edge), str(p.in_edge), min(int(final_edges[p.in_edge].nbytes), int(final_edges[p.out_edge].nbytes)))
        for p in rports
        if p.in_edge in final_edges and p.out_edge in final_edges and p.in_edge != p.out_edge
    )
    pers_in_edges = tuple(dict.fromkeys(str(p.in_edge) for p in rports if p.in_edge in final_edges))
    exec_sched = solve_dag_execution_schedule(
        final_ops, final_edges, sync_edges, ledger, node,
        output_edges=out_list, world_size=world_size,
        writeback_pairs=wb_pairs, persistent_in_edges=pers_in_edges,
        page_table_plan=pt_plan, scratch_specs=all_sc, persistent_ports=rports, slabs=all_slabs,
    )
    ledger = ledger.with_property("dag_execution_schedule", "graph", exec_sched, producer="graph_lowering_dp.solve_dag_execution_schedule", consumer_scope=SCOPE_EXECUTION_BACKEND, allow_refine=True)
    if exec_sched.lowering_plan is not None:
        ledger = ledger.with_property("execution_lowering_plan", "graph", exec_sched.lowering_plan, producer="graph_lowering_dp.solve_execution_lowering_plan", consumer_scope=SCOPE_EXECUTION_BACKEND, allow_refine=True)
    if exec_sched.fission_plan is not None:
        ledger = ledger.with_property("outer_fission_plan", "graph", exec_sched.fission_plan, producer="graph_lowering_dp.solve_cache_bounded_outer_fission", consumer_scope=SCOPE_EXECUTION_BACKEND, allow_refine=True)
    if factored_lr_map:
        ledger = ledger.with_property("factored_low_rank_weights", "graph", factored_lr_map, producer="graph_lowering_dp._rewrite_factored_low_rank_contracts", consumer_scope=SCOPE_VERIFICATION, allow_refine=True)
    if shared_weight_variants:
        ledger = ledger.with_property("shared_weight_frame_variants", "graph", shared_weight_variants, producer="graph_lowering_dp.compile_to_solved_tile_graph", consumer_scope=SCOPE_VERIFICATION, allow_refine=True)
    if elided_pullbacks:
        ledger = ledger.with_property("elided_index_map_pullbacks", "graph", elided_pullbacks, producer="graph_lowering_dp.compile_to_solved_tile_graph", consumer_scope=SCOPE_VERIFICATION, allow_refine=True)
    ledger.assert_preserves(parent_ledger, pass_name="compile_to_solved_tile_graph")
    residual = LoweringResidual(
        inserted_seam_op_ids=tuple(o.op_id for o in final_ops if o.is_inserted_seam),
        fused_epilogue_op_ids=tuple(o.op_id for o in final_ops if o.fused_epilogue_ops),
        rewired_edge_map=tuple((o.out_edges[0], o.in_edges[0]) for o in final_ops if o.is_inserted_seam and o.in_edges and o.out_edges),
        stripped_output_sentinels=stripped_sentinels,
        egraph_report=egraph_rep,
    )
    return SolvedTileGraph(node.sku_id, tuple(final_ops), final_edges, tuple(in_list), tuple(out_list), tuple(w_list), pt_plan, int(pt_plan.transient_peak_bytes), dp_plan, sum(1 for s in dp_plan.seams if s.fused), sum(1 for o in final_ops if o.is_inserted_seam), int(dp_plan.eliminated_seam_bytes), float(dp_plan.eliminated_seam_us), tuple(all_sc), sc_off, all_lt, tuple(rports), all_slabs, egraph_rep, eff_digest, eff_duals, sync_edges, eff_budget, err_cert, solver_ledger=ledger, execution_schedule=exec_sched, source_graph=orig_source_graph, lowering_residual=residual, fabric=fabric, participants=tuple(participants or ()))


__all__ = [
    "ActivationAllocation", "AllocationOption", "AllocationPolicy",
    "ErrorBudget", "ErrorCertificate", "GraphLoweringPlan",
    "HAD64_BF16_STATE", "HAD64_FP8_STATE", "HAD64_I4_STATE", "HAD64_I6_STATE",
    "HAD64_I8_STATE", "HAD64_SEL2_I4_STATE", "LoweringResidual", "OpNodeLoweringChoice",
    "PhysicalEdgeRepr", "PhysicalStreamSpec", "RADIX2X8_I8_STATE",
    "STD_BF16_STATE", "STD_F32_STATE", "STD_FP4_STATE", "STD_FP8_STATE", "STD_I32_STATE", "STD_U32_STATE", "IndexDtype",
    "STD_I6_STATE", "STD_I8_STATE", "STD_ZERO_STATE", "SeamTransition",
    "SolvedTileEdge", "SolvedTileGraph", "SolvedTileOp",
    "check_op_state_legality", "compile_to_solved_tile_graph", "default_candidate_states_for_node",
    "estimate_seam_transition_us", "expand_split_reductions_in_solved_graph",
    "lower_split_reduction_to_solved_ops", "solve_cache_bounded_outer_fission",
    "solve_dag_execution_schedule", "solve_execution_lowering_plan",
    "solve_graph_lowering_plan", "solve_persistent_kernel_plan",
]
