# SPDX-License-Identifier: Apache-2.0
"""E-Graph Equality Saturation, Tier-1 Weak-Bisim Rewrites, and Epilogue Fusion."""

from __future__ import annotations

from .node_annotations import NodeAnnotations

from .operation_types import ActivationKind, PointwiseKind, CollectiveAlgebra, MonoidKind, RewriteOp, ScalarBinaryOp, ScalarUnaryOp, ScanDirection

from .codec_types import ExecCodomain

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, is_dataclass, replace
from typing import Any

from .algebra import (
    RMS_SQ_SUM_COMBINE_IR, ContractOp, FrameCastOp, IndexMapOp, PointwiseOp, RowFoldOp,
    ScalarBinary, ScalarConst, ScalarExpr, ScalarUnary, ScalarVar, TileOp, TransferOp,
    scalar_expr_from_op, scalar_expr_subst, scalar_expr_unary_activation, scalar_expr_vars, BUILTIN_COMBINE_IRS,
)
from .basis_gauge_types import (
    FWHT64_FRAME, IDENTITY_BASIS_TYPE, AlgebraicFrame, BasisGaugeTypeError,
    CollectiveAxisPayload, DiagGauge, DiagonalGaugePayload, ENodePayload,
    ErrorBudget, ErrorCertificate, FoldMonoidPayload, GenericENodePayload,
    OrthoBasisPayload, WitnessTier, check_monoid_fold, parse_enode_payload,
)
from .codec_algebra import (
    ATOM_FP4_E2M1, ATOM_INT8, ATOM_WIRE_BF16, RAD_FWHT64_BASIS, CodecExpr, DiagonalGauge, EquivalenceWitness,
    OrthoWrap, can_absorb_ortho_into_weight, codec_expr_structure, effective_bpe,
    evaluate_operator_moments, is_homomorphic_for_monoid, is_ortho_invariant_op,
)
from .hardware_model import (
    ClusterGraph, DmaDriverCaps, NodeArch, TransportProfile,
    derive_codec_bw, estimate_wire_transfer_us, extract_fabric_link_envelope,
)
from .numerics_ir import COLLECTIVE_ALIASES as _COLLECTIVE_ALIASES
from .solver_ledger import SCOPE_VERIFICATION

DEFAULT_EGRAPH_RULE_GROUPS: frozenset[str] = frozenset(
    {
        "weak_bisim",
        "collective_monoid",
        "ortho_hadamard",
        "adjoint",
        "rope_so2",
        "diag_gauge",
        "quant_gather_layout",
        "cut_vs_replicate",
        "factor_commute",
    }
)
_ADJOINT_OP_MAP: dict[RewriteOp, RewriteOp] = {
    RewriteOp.FWHT64: RewriteOp.FWHT64,
    RewriteOp.FWHT: RewriteOp.FWHT,
    RewriteOp.IFWHT64: RewriteOp.IFWHT64,
    RewriteOp.INV_FWHT: RewriteOp.INV_FWHT,
    RewriteOp.ROPE: RewriteOp.ROPE_INV,
    RewriteOp.ROPE_INV: RewriteOp.ROPE,
    RewriteOp.DIAG_GAUGE: RewriteOp.DIAG_GAUGE,
    RewriteOp.DIAG_GAUGE_INV: RewriteOp.DIAG_GAUGE_INV,
    RewriteOp.ALLGATHER: RewriteOp.REDUCESCATTER_SUM,
    RewriteOp.REDUCESCATTER_SUM: RewriteOp.ALLGATHER,
    RewriteOp.BROADCAST: RewriteOp.ALLREDUCE_SUM,
    RewriteOp.ALLREDUCE_SUM: RewriteOp.ALLREDUCE_SUM,
    RewriteOp.ALLREDUCE: RewriteOp.ALLREDUCE,
    RewriteOp.ALLTOALL: RewriteOp.ALLTOALL_T,
    RewriteOp.ALLTOALL_T: RewriteOp.ALLTOALL,
    RewriteOp.AFFINE_SCAN_FWD: RewriteOp.AFFINE_SCAN_REV,
    RewriteOp.AFFINE_SCAN_REV: RewriteOp.AFFINE_SCAN_FWD,
    RewriteOp.ONLINE_SOFTMAX_CP: RewriteOp.C0_SUM_DQ_RS_DKV,
}
_REV_ADJOINT_1ARY_MAP: dict[RewriteOp, RewriteOp] = {
    k: v
    for k, v in _ADJOINT_OP_MAP.items()
    if k
    in (
        RewriteOp.REDUCESCATTER_SUM,
        RewriteOp.ALLGATHER,
        RewriteOp.ALLREDUCE_SUM,
        RewriteOp.ALLTOALL_T,
        RewriteOp.ALLTOALL,
        RewriteOp.AFFINE_SCAN_REV,
        RewriteOp.AFFINE_SCAN_FWD,
        RewriteOp.FWHT64,
        RewriteOp.ROPE_INV,
        RewriteOp.ROPE,
        RewriteOp.DIAG_GAUGE,
        RewriteOp.DIAG_GAUGE_INV,
    )
}
_FWHT_OPS = frozenset({RewriteOp.FWHT64, RewriteOp.IFWHT64, RewriteOp.FWHT, RewriteOp.INV_FWHT})
_COLLECTIVE_OPS = frozenset(
    {
        RewriteOp.ALLREDUCE_SUM,
        RewriteOp.ALLREDUCE,
        RewriteOp.REDUCESCATTER_SUM,
        RewriteOp.REDUCESCATTER,
        RewriteOp.ALLGATHER,
        RewriteOp.BROADCAST,
        RewriteOp.P2P,
        RewriteOp.ALLTOALL,
        RewriteOp.ALLTOALL_T,
        RewriteOp.EP_DISPATCH,
        RewriteOp.AFFINE_SCAN_FWD,
        RewriteOp.AFFINE_SCAN_REV,
        RewriteOp.ONLINE_SOFTMAX_CP,
        RewriteOp.C0_SUM_DQ_RS_DKV,
    }
)
_QUANT_CODEC_OPS = frozenset(
    {RewriteOp.QUANT, RewriteOp.QUANT_NVFP4, RewriteOp.CODEC, RewriteOp.WIRE_ENCODE, RewriteOp.WIRE_CODEC}
)
_NON_LEAF_OPS = (
    _COLLECTIVE_OPS
    | _FWHT_OPS
    | _QUANT_CODEC_OPS
    | frozenset(
        {
            RewriteOp.COMPOSE,
            RewriteOp.ADJOINT,
            RewriteOp.FOLD_MONOID,
            RewriteOp.LINEAR,
            RewriteOp.MATMUL,
            RewriteOp.ROPE,
            RewriteOp.ROPE_INV,
            RewriteOp.DIAG_GAUGE,
            RewriteOp.DIAG_GAUGE_INV,
        }
    )
)
_EXTRA_LOCAL_DRAM_OPS = frozenset(
    {
        RewriteOp.ADD,
        RewriteOp.DOT_REL_ROPE,
        RewriteOp.LINEAR_LAYOUT,
        RewriteOp.ROPE_INV,
        RewriteOp.DIAG_GAUGE,
        RewriteOp.DIAG_GAUGE_INV,
        RewriteOp.GATHER,
        RewriteOp.T,
    }
)
_DEFAULT_OP_COSTS: dict[RewriteOp, float] = {
    RewriteOp.ALLREDUCE: 100.0,
    RewriteOp.ALLREDUCE_SUM: 100.0,
    RewriteOp.ALLGATHER: 60.0,
    RewriteOp.REDUCESCATTER_SUM: 60.0,
    RewriteOp.EP_DISPATCH: 80.0,
    RewriteOp.GATHER: 8.0,
    RewriteOp.FUSED_GATHER_RES_NORM: 5.0,
    RewriteOp.SEQ_BARRIER: 50.0,
    RewriteOp.PAR: 0.5,
    RewriteOp.FWHT: 12.0,
    RewriteOp.INV_FWHT: 12.0,
    RewriteOp.FWHT64: 12.0,
    RewriteOp.IFWHT64: 12.0,
    RewriteOp.ABSORB_FWHT64: 0.1,
    RewriteOp.ROPE: 6.0,
    RewriteOp.ROPE_INV: 6.0,
    RewriteOp.DOT: 2.0,
    RewriteOp.DOT_QK: 2.0,
    RewriteOp.DOT_REL_ROPE: 2.0,
    RewriteOp.DIAG_GAUGE: 6.0,
    RewriteOp.DIAG_GAUGE_INV: 6.0,
    RewriteOp.ABSORB_DIAG_GAUGE: 0.1,
    RewriteOp.ABSORB_DIAG_GAUGE_INV: 0.1,
    RewriteOp.TRANSPOSE: 6.0,
    RewriteOp.T: 6.0,
    RewriteOp.CONTRACT: 1.0,
    RewriteOp.LINEAR: 1.0,
    RewriteOp.LINEAR_LAYOUT: 1.0,
    RewriteOp.MATMUL: 1.0,
    RewriteOp.GEMM: 1.0,
    RewriteOp.RMS_NORM: 4.0,
    RewriteOp.RMSNORM: 4.0,
    RewriteOp.L2_NORM: 4.0,
    RewriteOp.L2NORM: 4.0,
    RewriteOp.LIFTED_NORM: 4.0,
    RewriteOp.INV_NORM: 2.0,
    RewriteOp.SCALE_FACTOR: 2.0,
    RewriteOp.SHARDED_SUBGRAPH: 10.0,
    RewriteOp.REPLICATED_SUBGRAPH: 25.0,
    RewriteOp.QUANT: 8.0,
    RewriteOp.QUANT_NVFP4: 8.0,
    RewriteOp.SOFTCAP: 4.0,
    RewriteOp.ADD: 2.0,
    RewriteOp.ADJOINT: 500.0,
    RewriteOp.COMPOSE: 0.1,
}
_UNARY_CANCEL_RULES: dict[tuple[RewriteOp, RewriteOp], tuple[str, str, bool]] = {
    (RewriteOp.INV_FWHT, RewriteOp.FWHT): ("weak_bisim", "egraph:cancel_fwht", False),
    (RewriteOp.FWHT, RewriteOp.INV_FWHT): ("weak_bisim", "egraph:cancel_fwht", False),
    (RewriteOp.ABSORB_FWHT64, RewriteOp.ABSORB_FWHT64): (
        "ortho_hadamard",
        "egraph:absorb_fwht64_involution",
        True,
    ),
    (RewriteOp.ROPE_INV, RewriteOp.ROPE): ("rope_so2", "egraph:cancel_rope", False),
    (RewriteOp.ROPE, RewriteOp.ROPE_INV): ("rope_so2", "egraph:cancel_rope_inv", False),
    (RewriteOp.DIAG_GAUGE_INV, RewriteOp.DIAG_GAUGE): ("diag_gauge", "egraph:cancel_diag_gauge", False),
    (RewriteOp.DIAG_GAUGE, RewriteOp.DIAG_GAUGE_INV): ("diag_gauge", "egraph:cancel_diag_gauge", False),
    (RewriteOp.ABSORB_DIAG_GAUGE, RewriteOp.ABSORB_DIAG_GAUGE_INV): (
        "diag_gauge",
        "egraph:cancel_absorb_diag_gauge",
        True,
    ),
    (RewriteOp.ABSORB_DIAG_GAUGE_INV, RewriteOp.ABSORB_DIAG_GAUGE): (
        "diag_gauge",
        "egraph:cancel_absorb_diag_gauge",
        True,
    ),
}
_UNARY_COMMUTE_RULES: dict[tuple[RewriteOp, RewriteOp], tuple[tuple[str, str], ...]] = {
    (RewriteOp.SOFTCAP, RewriteOp.ALLGATHER): (("weak_bisim", "egraph:commute_softcap"),),
    (RewriteOp.ALLGATHER, RewriteOp.SOFTCAP): (("collective_monoid", "egraph:commute_ag_softcap"),),
    (RewriteOp.QUANT_NVFP4, RewriteOp.EP_DISPATCH): (
        ("weak_bisim", "egraph:commute_quant"),
        ("quant_gather_layout", "egraph:commute_quant_ep_dispatch"),
    ),
    (RewriteOp.QUANT, RewriteOp.EP_DISPATCH): (("quant_gather_layout", "egraph:commute_quant_ep_dispatch"),),
    **{
        (a, q): (
            ("collective_monoid", "egraph:commute_ag_quant"),
            ("quant_gather_layout", "egraph:uncommute_quant_gather"),
        )
        for a in (RewriteOp.ALLGATHER,)
        for q in (RewriteOp.QUANT, RewriteOp.QUANT_NVFP4)
    },
    **{
        (q, RewriteOp.ALLGATHER): (
            ("collective_monoid", "egraph:commute_quant_ag"),
            ("quant_gather_layout", "egraph:commute_quant_gather"),
        )
        for q in (RewriteOp.QUANT, RewriteOp.QUANT_NVFP4)
    },
    **{
        (q, RewriteOp.GATHER): (("quant_gather_layout", "egraph:commute_quant_gather"),)
        for q in (RewriteOp.QUANT, RewriteOp.QUANT_NVFP4)
    },
    **{
        (d, q): (
            (
                "quant_gather_layout",
                "egraph:uncommute_quant_ep_dispatch"
                if d == RewriteOp.EP_DISPATCH
                else "egraph:uncommute_quant_gather",
            ),
        )
        for d in (RewriteOp.EP_DISPATCH, RewriteOp.GATHER)
        for q in (RewriteOp.QUANT, RewriteOp.QUANT_NVFP4)
    },
}
_COLL_KIND_ALIASES = {k: _COLLECTIVE_ALIASES.get(k, (k, k))[0] for k in CollectiveAlgebra}


def certificate_for_witnesses(witnesses: Sequence[EquivalenceWitness]) -> ErrorCertificate:
    tmap = {"exact": WitnessTier.EXACT, "weak_bisim": WitnessTier.WEAK_BISIM, "rate_distortion": WitnessTier.RATE_DISTORTION}
    cert = ErrorCertificate.identity()
    for w in witnesses:
        rmse = 0.0 if w.achieved_snr_db >= 100.0 else 10.0 ** (-max(0.0, float(w.achieved_snr_db)) / 20.0)
        cert = cert.compose(ErrorCertificate(max(0.0, float(w.eps_kl)), rmse, tmap.get(w.kind, WitnessTier.EMPIRICAL), 32, (w.rule,)))
    return cert


def adjoint_op(op_name: RewriteOp) -> RewriteOp | None:
    return _ADJOINT_OP_MAP.get(op_name)


def _payload_to_dict(payload: Any) -> dict[str, Any]:
    if not payload: return {}
    if isinstance(payload, FoldMonoidPayload): return {"monoid_kind": payload.monoid_kind, "scan_gain_mode": payload.scan_gain_mode, "block_scalar_gain": payload.block_scalar_gain, "codec_expr": payload.codec_expr, "positive": payload.positive}
    if isinstance(payload, DiagonalGaugePayload): return {"scale_id": payload.scale_id, "positive": payload.positive, "folded_into_norm": payload.folded_into_norm}
    if isinstance(payload, OrthoBasisPayload): return {"basis": payload.basis, "group_size": payload.group_size}
    if isinstance(payload, CollectiveAxisPayload): return {"axis": payload.axis, "group_name": payload.group_name, "wire_codec": payload.wire_codec}
    if isinstance(payload, GenericENodePayload): return dict(payload.items)
    if isinstance(payload, dict): return dict(payload)
    if isinstance(payload, (tuple, list)): return {it[0]: it[1] for it in payload if isinstance(it, tuple) and len(it) == 2 and isinstance(it[0], str)}
    return {"axis": payload, "value": payload} if isinstance(payload, str) else {}


def _payload_as_pairs(payload: tuple[tuple[str, object], ...] | ENodePayload) -> tuple[tuple[str, object], ...]:
    return payload if isinstance(payload, tuple) else tuple(sorted(_payload_to_dict(payload).items()))


def _same_collective_group(p1: Any, p2: Any) -> bool:
    if p1 == p2:
        return True
    d1, d2 = _payload_to_dict(p1), _payload_to_dict(p2)
    keys = ("axis", "axes", "group", "group_name")
    return any(k in d1 or k in d2 for k in keys) and all(d1.get(k) == d2.get(k) for k in keys)


def _fold_monoid_is_fwht_homomorphic(fold_nd: ENode) -> tuple[bool, MonoidKind]:
    pd = _payload_to_dict(fold_nd.payload)
    mk = MonoidKind(pd.get("monoid_kind", pd.get("monoid", pd.get("kind", MonoidKind.SUM))))
    typed = parse_enode_payload(RewriteOp.FOLD_MONOID, fold_nd.payload)
    if not isinstance(typed, FoldMonoidPayload): return False, mk
    try: check_monoid_fold(FWHT64_FRAME, typed.monoid_kind, gain_mode=typed.scan_gain_mode)
    except BasisGaugeTypeError: return False, mk
    re = typed.codec_expr
    oe: CodecExpr = re if isinstance(re, OrthoWrap) else OrthoWrap(RAD_FWHT64_BASIS, re if re is not None else ATOM_WIRE_BF16)
    return is_homomorphic_for_monoid(oe, mk, block_scalar_gain=typed.block_scalar_gain), mk


def _fold_monoid_is_diag_gauge_homomorphic(fold_nd: ENode, gauge_payload: Any = ()) -> tuple[bool, MonoidKind]:
    pd, gd = _payload_to_dict(fold_nd.payload), _payload_to_dict(gauge_payload)
    mk = MonoidKind(pd.get("monoid_kind", pd.get("monoid", pd.get("kind", MonoidKind.SUM))))
    tf, tg = parse_enode_payload(RewriteOp.FOLD_MONOID, fold_nd.payload), parse_enode_payload(RewriteOp.DIAG_GAUGE, gauge_payload)
    if not isinstance(tf, FoldMonoidPayload): return False, mk
    pos = bool(tg.positive) if (isinstance(tg, DiagonalGaugePayload) and ("positive" in gd or isinstance(gauge_payload, DiagonalGaugePayload))) else bool(gd.get("positive", pd.get("positive", True)))
    try: check_monoid_fold(AlgebraicFrame(IDENTITY_BASIS_TYPE, DiagGauge(tg.scale_id if isinstance(tg, DiagonalGaugePayload) else "default", positive=pos)), tf.monoid_kind, gain_mode=tf.scan_gain_mode)
    except BasisGaugeTypeError: return False, mk
    return is_homomorphic_for_monoid(DiagonalGauge(ATOM_WIRE_BF16, alpha=0.5, folded_into_norm=True), mk, block_scalar_gain=False), mk


@dataclass(frozen=True)
class ENode:
    op: RewriteOp
    children: tuple[int, ...] = ()
    payload: tuple[tuple[str, object], ...] | ENodePayload = ()
    tile_op: TileOp | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.op, RewriteOp):
            if self.op not in RewriteOp._value2member_map_ and not self.children:
                object.__setattr__(self, "payload", (*_payload_as_pairs(self.payload), ("name", self.op)))
                object.__setattr__(self, "op", RewriteOp.INPUT)
            else:
                object.__setattr__(self, "op", RewriteOp(self.op))

    def typed_payload(self) -> ENodePayload:
        return parse_enode_payload(self.op, self.payload)


@dataclass(frozen=True)
class ExtractedExpr:
    op: RewriteOp
    children: tuple[ExtractedExpr, ...] = ()
    payload: tuple[tuple[str, object], ...] = ()
    eclass_id: int = -1
    node_cost: float = 0.0
    total_cost: float = 0.0

    def pretty(self) -> str:
        args = [c.pretty() for c in self.children] + [f"{k}={v}" for k, v in self.payload]
        return f"{self.op}({', '.join(args)})" if args else self.op

    def contains_op(self, op_name: RewriteOp) -> bool:
        stack = [self]
        seen: set[int] = set()
        while stack:
            cur = stack.pop()
            cid = id(cur)
            if cid in seen:
                continue
            seen.add(cid)
            if cur.op == op_name:
                return True
            stack.extend(cur.children)
        return False


@dataclass(frozen=True)
class FabricCodecCostModel:
    """Physical fabric + codec + Lyapunov/KL cost model for ``EGraph`` extraction."""

    fabric: Any = None
    logical_bytes: float = 1024.0 * 1024.0
    codec_exprs: Mapping[str, CodecExpr] = field(default_factory=dict)
    max_kl_budget: float | None = None
    max_lyapunov_shift: float = 0.015
    depth_L: int = 3
    temperature: float = 0.7
    kl_penalty_weight: float = 100.0
    default_bw_gbs: float | None = None
    default_dram_bw_gbs: float | None = None
    default_world_size: int = 2
    node_arch: NodeArch | None = None
    transport_profile: TransportProfile | None = None
    dma_caps: DmaDriverCaps | None = None

    def _resolve_effective_node(self, fab_arches: Sequence[NodeArch] = ()) -> NodeArch | None:
        if self.node_arch is not None:
            return self.node_arch
        return min(fab_arches, key=lambda a: float(a.total_dram_bw_gbs)) if fab_arches else None

    def _resolve_node_dram_and_launch(self, fab_arches: Sequence[NodeArch] = ()) -> tuple[float, float]:
        if self.node_arch is not None:
            return (max(1.0, float(self.node_arch.total_dram_bw_gbs)), float(self.node_arch.launch_alpha_us))
        if fab_arches:
            return (max(1.0, min(float(a.total_dram_bw_gbs) for a in fab_arches)), max(float(a.launch_alpha_us) for a in fab_arches))
        if self.default_dram_bw_gbs is not None:
            return (max(1.0, float(self.default_dram_bw_gbs)), 0.0)
        raise ValueError("FabricCodecCostModel requires explicit node_arch, fabric with node_arches, or default_dram_bw_gbs")

    def _fabric_link_stats(self, fab: Any) -> tuple[float, float, int]:
        env = extract_fabric_link_envelope(
            fabric=fab,
            transport_profile=self.transport_profile,
            default_world_size=self.default_world_size,
            fallback_bw_gbs=self.default_bw_gbs,
            context="FabricCodecCostModel",
        )
        return (env.bw_gbs, env.latency_us, env.world_size)

    def fabric_params(self, axis: str | None = None) -> tuple[float, float, int, float, float]:
        _ = axis
        env = extract_fabric_link_envelope(
            cluster=self.fabric if isinstance(self.fabric, ClusterGraph) else None,
            fabric=None if isinstance(self.fabric, ClusterGraph) else self.fabric,
            transport_profile=self.transport_profile,
            node=self.node_arch,
            default_world_size=self.default_world_size,
            link_bw_hint_gbs=self.default_bw_gbs,
            fallback_bw_gbs=self.default_bw_gbs,
            context="FabricCodecCostModel",
        )
        if isinstance(self.fabric, ClusterGraph):
            fab_arches: Sequence[NodeArch] = tuple(a for _, a in self.fabric.nodes)
        elif self.fabric is not None and isinstance(fam := getattr(self.fabric, "node_arches", None), Mapping):
            fab_arches = tuple(fam.values())
        else:
            fab_arches = ()
        return (env.bw_gbs, env.latency_us, env.world_size, *self._resolve_node_dram_and_launch(fab_arches))

    def _effective_fab_arches(self) -> Sequence[NodeArch]:
        if isinstance(self.fabric, ClusterGraph):
            return tuple(a for _, a in self.fabric.nodes)
        if self.fabric is not None and isinstance(fam := getattr(self.fabric, "node_arches", None), Mapping):
            return tuple(fam.values())
        return ()

    def evaluate_codec(self, expr: CodecExpr) -> tuple[float, float, bool]:
        mom = evaluate_operator_moments(expr)
        mse = mom.rel_mse(depth_L=self.depth_L)
        return (effective_bpe(expr), mse, mom.lyapunov_stable(self.max_lyapunov_shift) and (self.max_kl_budget is None or mse <= float(self.max_kl_budget)))

    def resolve_codec_expr(self, nd: ENode, child_nodes: Sequence[ENode] = ()) -> tuple[CodecExpr | None, bool]:
        pd = _payload_to_dict(nd.payload)
        for codec in (pd.get("codec_expr"), pd.get("wire_codec_expr"), pd.get("codec"), pd.get("wire_codec")):
            if isinstance(codec, CodecExpr):
                return codec, False
        for k in (nd.op, "nvfp4" if nd.op == RewriteOp.QUANT_NVFP4 else None):
            if k in self.codec_exprs:
                return self.codec_exprs[k], False
        if nd.op in _COLLECTIVE_OPS:
            for cnd in child_nodes:
                if cnd.op in _QUANT_CODEC_OPS and (ce := self.resolve_codec_expr(cnd)[0]) is not None: return (ce, True)
            for fk in ("default", "wire"):
                if fk in self.codec_exprs: return (self.codec_exprs[fk], False)
        return (None, False)

    def node_cost(self, nd: ENode, child_nodes: Sequence[ENode] = ()) -> float:
        pd, op = _payload_to_dict(nd.payload), nd.op
        raw_eb = float(pd.get("elem_bytes", 2.0) or 2.0)
        if "logical_bytes" in pd:
            n_b = float(pd["logical_bytes"])
        elif "num_elems" in pd:
            n_b = float(pd["num_elems"]) * raw_eb
        else:
            n_b = float(self.logical_bytes)
        bw, alpha, p, dbw, lu = self.fabric_params(axis=pd.get("axis") if isinstance(pd.get("axis"), str) else None)
        eff_node = self._resolve_effective_node(self._effective_fab_arches())
        caps = DmaDriverCaps.resolve(self.dma_caps, fabric=self.fabric, transport_profile=self.transport_profile)
        pg_b = max(1, int(caps.page_bytes))
        p, rf = max(1, p), (float(max(1, p) - 1) / float(max(1, p)) if p > 1 else 0.0)
        raw_bpe = 8.0 * raw_eb
        ce, inh = self.resolve_codec_expr(nd, child_nodes=child_nodes)
        bpe, kl_pen = raw_bpe, 0.0
        if ce is not None:
            bpe, kl_v, ok = self.evaluate_codec(ce)
            if not ok: return math.inf
            kl_pen = 0.0 if inh else self.kl_penalty_weight * kl_v
        elif op in _QUANT_CODEC_OPS: bpe = float(pd.get("bpe", 4.5 if op == RewriteOp.QUANT_NVFP4 else 8.0))
        elif op in _COLLECTIVE_OPS:
            qc = next((c for c in child_nodes if c.op in _QUANT_CODEC_OPS), None)
            bpe = float(_payload_to_dict(qc.payload).get("bpe", 4.5 if qc.op == RewriteOp.QUANT_NVFP4 else 8.0)) if qc else float(pd.get("unquant_bpe", pd.get("bpe", raw_bpe)))
        tk = float(max(1, int(pd.get("top_k", 1)))) if op == RewriteOp.EP_DISPATCH else (float(max(1, int(_payload_to_dict(dc.payload).get("top_k", 1)))) if (op in _QUANT_CODEC_OPS and (dc := next((c for c in child_nodes if c.op == RewriteOp.EP_DISPATCH), None))) else 1.0)
        eff_b, wire_b = n_b * tk, n_b * tk * (bpe / raw_bpe)
        dram_bytes_per_us = max(1e-6, dbw * 1e3)
        dram_2x = lu + (2.0 * n_b / dram_bytes_per_us)
        skip_fwht = bool(pd.get("skip_fwht", False)) or any(c.op in _FWHT_OPS for c in child_nodes)
        no_enc = bpe >= raw_bpe or inh
        from .abi_schema import is_compressed_wire_codec
        wire_tag = ce or ATOM_WIRE_BF16
        is_comp_wire = is_compressed_wire_codec(wire_tag)
        codec_alu_us = 0.0
        if not no_enc:
            if ce is not None and eff_node is not None and not is_comp_wire:
                enc_bw, dec_bw = derive_codec_bw(eff_node, codec_expr_structure(ce), basis_hoisted=skip_fwht)
                codec_alu_us = (eff_b / (enc_bw * 1e3) if enc_bw > 0.0 else 0.0) + (eff_b / (dec_bw * 1e3) if dec_bw > 0.0 else 0.0)
            elif not is_comp_wire:
                codec_alu_us = dram_2x

        def _wire_stage_us(stage_bytes: float, hops: int, c_us: float, *, stage_elems: int | None = None) -> float:
            if p <= 1 and hops <= 0:
                return lu + c_us
            hop_lat = float(max(1, hops)) * alpha
            if is_comp_wire:
                from .graph_lowering_dp import compute_physical_wire_transfer_cost
                ne = max(1, int(stage_elems if stage_elems is not None else round(max(1.0, n_b * tk) / raw_eb)))
                _, _, _, tot_us = compute_physical_wire_transfer_cost(
                    ne, wire_tag, codec_expr=(None if no_enc else ce), raw_bytes_per_elem=raw_eb,
                    node=eff_node, bw_gbs=bw, latency_us=hop_lat, caps=caps,
                    basis_hoisted=skip_fwht, dram_bytes_per_us=dram_bytes_per_us, launch_alpha_us=lu,
                )
                return tot_us
            n_pg = max(1, int(math.ceil(max(1.0, stage_bytes) / float(pg_b))))
            return estimate_wire_transfer_us(stage_bytes, n_pg, bw_gbs=bw, latency_us=hop_lat, caps=caps, codec_us=c_us, launch_alpha_us=lu)

        ring_bytes = rf * wire_b
        ring_elems = max(1, int(round(rf * max(1.0, n_b * tk) / raw_eb))) if rf > 0.0 else max(1, int(round(max(1.0, n_b * tk) / raw_eb)))
        ring_hops = max(1, p - 1)
        if op in (RewriteOp.ALLREDUCE_SUM, RewriteOp.ALLREDUCE):
            if is_comp_wire:
                return 2.0 * _wire_stage_us(ring_bytes, ring_hops, 0.0, stage_elems=ring_elems) + kl_pen
            return 2.0 * _wire_stage_us(ring_bytes, ring_hops, 0.0) + codec_alu_us + kl_pen
        if op in (RewriteOp.REDUCESCATTER_SUM, RewriteOp.REDUCESCATTER, RewriteOp.ALLGATHER, RewriteOp.ALLTOALL, RewriteOp.ALLTOALL_T, RewriteOp.EP_DISPATCH):
            c_part = 0.0 if (no_enc or any(c.op in _QUANT_CODEC_OPS for c in child_nodes)) else codec_alu_us
            # Separate allgather immediately after reducescatter incurs an inter-collective fence/doorbell vs fused allreduce.
            sep_sync_us = float(caps.doorbell_alpha_us) if (op == RewriteOp.ALLGATHER and any(c.op in (RewriteOp.REDUCESCATTER_SUM, RewriteOp.REDUCESCATTER) for c in child_nodes)) else 0.0
            return _wire_stage_us(ring_bytes, ring_hops, c_part, stage_elems=ring_elems) + sep_sync_us + kl_pen
        if op == RewriteOp.BROADCAST:
            return _wire_stage_us(wire_b, max(1, math.ceil(math.log2(max(2, p)))), codec_alu_us, stage_elems=max(1, int(round(max(1.0, n_b * tk) / raw_eb)))) + kl_pen
        if op == RewriteOp.P2P:
            return _wire_stage_us(wire_b, 1, codec_alu_us, stage_elems=max(1, int(round(max(1.0, n_b * tk) / raw_eb)))) + kl_pen
        if op in (RewriteOp.AFFINE_SCAN_FWD, RewriteOp.AFFINE_SCAN_REV, RewriteOp.MATRIX_SCAN, RewriteOp.PREFIX_SCAN, RewriteOp.SUFFIX_SCAN):
            # Matches fabric_flow_ir.solve_collective_execution_plan C2 cut_exchange tree:
            # ceil(log2(W)) rounds, each transferring the full carrier wire_b over 1 hop.
            n_rnds = max(1, math.ceil(math.log2(max(2, p))))
            c2_elems = max(1, int(round(max(1.0, n_b * tk) / raw_eb)))
            return float(n_rnds) * _wire_stage_us(wire_b, 1, 0.0, stage_elems=c2_elems) + kl_pen
        if op in (RewriteOp.ONLINE_SOFTMAX_CP, RewriteOp.C0_SUM_DQ_RS_DKV, RewriteOp.ONLINE_LSE, RewriteOp.WELFORD, RewriteOp.GUMBEL_MAX):
            return _wire_stage_us(ring_bytes, ring_hops, 0.0, stage_elems=ring_elems) + kl_pen
        if op in _QUANT_CODEC_OPS:
            if ce is not None and eff_node is not None:
                enc_bw = derive_codec_bw(eff_node, codec_expr_structure(ce), basis_hoisted=bool(pd.get("skip_fwht", False)))[0]
                if enc_bw > 0.0:
                    return lu + ((eff_b + wire_b) / dram_bytes_per_us) + (eff_b / (enc_bw * 1e3)) + kl_pen
            return lu + ((eff_b + wire_b) / dram_bytes_per_us) + kl_pen
        if op == RewriteOp.SHARDED_SUBGRAPH:
            sb, cu = float(pd.get("state_bytes", n_b)), float(pd.get("compute_us", 0.0))
            return lu + ((sb / float(p)) / dram_bytes_per_us) + (cu / float(p))
        if op == RewriteOp.REPLICATED_SUBGRAPH:
            sb, cu = float(pd.get("state_bytes", n_b)), float(pd.get("compute_us", 0.0))
            return lu + (sb / dram_bytes_per_us) + cu
        if op == RewriteOp.INV_NORM: return lu + (n_b / dram_bytes_per_us)
        if op == RewriteOp.SCALE_FACTOR:
            return 0.05 if (len(child_nodes) >= 2 and isinstance(child_nodes[1].tile_op, ContractOp)) else dram_2x
        if op in _FWHT_OPS or op in _EXTRA_LOCAL_DRAM_OPS or isinstance(nd.tile_op, (ContractOp, RowFoldOp, IndexMapOp, FrameCastOp)): return dram_2x
        if op in (RewriteOp.ABSORB_DIAG_GAUGE, RewriteOp.ABSORB_DIAG_GAUGE_INV):
            fdr = float(pd.get("fold_distortion_ratio", 1.0))
            if fdr > 1.001:
                base_eps = float(pd.get("base_quant_mse", 0.005))
                t_eff = max(float(self.temperature), 0.05)
                fold_kl = 14.0 * max(0.0, fdr - 1.0) * base_eps / (2.0 * t_eff * t_eff)
                if self.max_kl_budget is not None and fold_kl > float(self.max_kl_budget): return math.inf
                return 0.05 + self.kl_penalty_weight * fold_kl
            return 0.05
        if op in (RewriteOp.ABSORB_FWHT64, RewriteOp.COMPOSE): return 0.05
        if op == RewriteOp.FOLD_MONOID: return lu + (3.0 * n_b / dram_bytes_per_us) + kl_pen
        if op == RewriteOp.FUSED_GATHER_RES_NORM:
            comm_p = _wire_stage_us(ring_bytes, ring_hops, 0.0) if pd.get("collective") == CollectiveAlgebra.ALLGATHER else 0.0
            return comm_p + lu + (2.5 * n_b / dram_bytes_per_us) + kl_pen
        if op == RewriteOp.SEQ_BARRIER: return 4.0 * alpha
        if op == RewriteOp.PAR: return 0.1
        if op == RewriteOp.ADJOINT: return 0.1 if (child_nodes and all(not c.children and c.op not in _NON_LEAF_OPS for c in child_nodes)) else 500.0 + alpha
        if op == RewriteOp.SOFTCAP: return (lu + (2.0 * n_b * float(p) / dram_bytes_per_us)) if (any(c.op == RewriteOp.ALLGATHER for c in child_nodes) and p > 1) else dram_2x
        if op == RewriteOp.PROJ: return 0.0
        return 0.0 if not nd.children else lu


class EGraph:
    """Hash-consed e-graph with congruence closure, equational saturation, and cost extraction."""

    def __init__(self) -> None:
        self._parent: list[int] = []
        self._classes: dict[int, list[ENode]] = {}
        self._hashcons: dict[ENode, int] = {}
        self._witnesses: list[EquivalenceWitness] = []
        self._witness_eclasses: list[tuple[int, EquivalenceWitness]] = []

    def find(self, eid: int) -> int:
        while self._parent[eid] != eid:
            self._parent[eid] = self._parent[self._parent[eid]]; eid = self._parent[eid]
        return eid

    def _canon(self, node: ENode) -> ENode: return ENode(node.op, tuple(self.find(c) for c in node.children), node.payload, node.tile_op)
    def _cls(self, eid: int) -> list[ENode]: return self._classes.get(self.find(eid), [])

    def add(self, node: ENode) -> int:
        cn = self._canon(node)
        if cn in self._hashcons: return self.find(self._hashcons[cn])
        eid = len(self._parent); self._parent.append(eid); self._classes[eid], self._hashcons[cn] = [cn], eid
        return eid

    def union(self, a: int, b: int, *, rule: str = "") -> int:
        ra, rb = self.find(a), self.find(b)
        if ra == rb: return ra
        if ra > rb: ra, rb = rb, ra
        self._parent[rb] = ra; self._classes[ra].extend(self._classes.pop(rb))
        if rule:
            w = EquivalenceWitness("weak_bisim", rule, 100.0, 0.0)
            self._witnesses.append(w); self._witness_eclasses.append((ra, w))
        return ra

    def rebuild(self) -> None:
        changed = True
        while changed:
            changed = False
            new_hc: dict[ENode, int] = {}
            merges: list[tuple[int, int]] = []
            for cid in list(self._classes):
                if self.find(cid) != cid: continue
                dedup, seen = [], set()
                for nd in self._classes[cid]:
                    cn = self._canon(nd)
                    if cn not in seen:
                        seen.add(cn); dedup.append(cn)
                        if cn in new_hc and self.find(new_hc[cn]) != cid: merges.append((new_hc[cn], cid))
                        else: new_hc[cn] = cid
                self._classes[cid] = dedup
            self._hashcons = new_hc
            for a, b in merges:
                if self.find(a) != self.find(b): self.union(a, b); changed = True

    def _pure_cls(self, eid: int) -> tuple[ENode, ...]:
        return tuple(n for n in self._cls(eid) if "effect_id" not in _payload_to_dict(n.payload))

    def _collect_adjoint_spines(self, eid: int, max_depth: int = 6, visited: frozenset[int] = frozenset()) -> list[tuple[list[tuple[str, Any]], int]]:
        cid = self.find(eid)
        if cid in visited or max_depth <= 0: return []
        nv = visited | {cid}
        res: list[tuple[list[tuple[str, Any]], int]] = []
        for nd in self._pure_cls(cid):
            if len(nd.children) == 1 and adjoint_op(nd.op) is not None:
                sub = self._collect_adjoint_spines(nd.children[0], max_depth - 1, nv)
                res.extend(([(nd.op, nd.payload), *sp], b) for sp, b in sub) if sub else res.append(([(nd.op, nd.payload)], nd.children[0]))
        return res

    def saturate_weak_bisim(self, *, max_iters: int = 8, max_nodes: int = 10000) -> int:
        en = {g: True for g in DEFAULT_EGRAPH_RULE_GROUPS}
        iters = 0
        for iters in range(1, max_iters + 1):
            pending: list[tuple[int, ENode, str]] = []
            for cid in list(self._classes):
                if self.find(cid) != cid: continue
                for nd in list(self._classes[cid]):
                    op, ch, pay = nd.op, nd.children, nd.payload
                    if "effect_id" in _payload_to_dict(pay):
                        continue
                    c0 = self._pure_cls(ch[0]) if len(ch) >= 1 else ()
                    c1 = self._pure_cls(ch[1]) if len(ch) >= 2 else ()
                    if len(ch) == 1:
                        for c in c0:
                            if len(c.children) != 1: continue
                            if (sp := _UNARY_CANCEL_RULES.get((op, c.op))) is not None and en[sp[0]] and (pay == c.payload):
                                pending.append((cid, ENode(RewriteOp.ID, (c.children[0],)), sp[1]))
                            pending.extend((cid, ENode(c.op, (self.add(ENode(op, (c.children[0],), pay)),), c.payload), rn) for grp, rn in _UNARY_COMMUTE_RULES.get((op, c.op), ()) if en[grp])
                    if op == RewriteOp.ADD and len(ch) == 2:
                        for ar_op, grp, rname in ((RewriteOp.ALLREDUCE, "weak_bisim", "egraph:coalesce_ar"), (RewriteOp.ALLREDUCE_SUM, "collective_monoid", "egraph:coalesce_ar_sum")):
                            if en[grp]: pending.extend((cid, ENode(ar_op, (self.add(ENode(RewriteOp.ADD, (na.children[0], nb.children[0]), pay if ar_op == RewriteOp.ALLREDUCE_SUM else ())),), na.payload), rname) for na in c0 if na.op == ar_op and len(na.children) == 1 for nb in c1 if nb.op == ar_op and len(nb.children) == 1 and na.payload == nb.payload)
                    if en["weak_bisim"] and op == RewriteOp.SEQ_BARRIER and len(ch) == 2 and _payload_to_dict(pay).get("disjoint_extents") is True:
                        pending.append((cid, ENode(RewriteOp.PAR, ch), "egraph:elim_spurious_barrier"))
                    if en["collective_monoid"] and len(ch) == 1:
                        if op == RewriteOp.ALLREDUCE_SUM:
                            pending.append((cid, ENode(RewriteOp.ALLGATHER, (self.add(ENode(RewriteOp.REDUCESCATTER_SUM, ch, pay)),), pay), "egraph:factor_ar_to_ag_rs"))
                            pending.extend((cid, ENode(RewriteOp.ADD, (self.add(ENode(RewriteOp.ALLREDUCE_SUM, (c.children[0],), pay)), self.add(ENode(RewriteOp.ALLREDUCE_SUM, (c.children[1],), pay))), c.payload), "egraph:distribute_ar_sum") for c in c0 if c.op == RewriteOp.ADD and len(c.children) == 2)
                        elif op == RewriteOp.ALLGATHER: pending.extend((cid, ENode(RewriteOp.ALLREDUCE_SUM, c.children, pay), "egraph:fuse_ag_rs_to_ar") for c in c0 if c.op == RewriteOp.REDUCESCATTER_SUM and len(c.children) == 1 and _same_collective_group(pay, c.payload) and pay == c.payload)
                        # NOTE: reducescatter_sum(allgather(x)) == W * x != x for W > 1; do NOT cancel sum-RS after AG unless normalized by 1/W.
                    if en["ortho_hadamard"]:
                        if op in (RewriteOp.FWHT64, RewriteOp.IFWHT64) and len(ch) == 1:
                            ax = _payload_to_dict(pay).get("axis")
                            for c in c0:
                                if c.op in (RewriteOp.FWHT64, RewriteOp.IFWHT64) and len(c.children) == 1 and (pay == c.payload or (ax is not None and ax == _payload_to_dict(c.payload).get("axis") and _payload_to_dict(pay).get("walsh_row") == _payload_to_dict(c.payload).get("walsh_row") and _payload_to_dict(pay).get("rad_sign_mask") == _payload_to_dict(c.payload).get("rad_sign_mask"))): pending.append((cid, ENode(RewriteOp.ID, (c.children[0],)), "egraph:fwht64_involution"))
                                elif can_absorb_ortho_into_weight(c.tile_op) and len(c.children) == 2 and not any(wn.op == RewriteOp.ABSORB_FWHT64 and _payload_to_dict(wn.payload).get("side") == "out" for wn in self._pure_cls(c.children[0])): pending.append((cid, ENode(c.op, (self.add(ENode(RewriteOp.ABSORB_FWHT64, (self.find(c.children[0]),), (("side", "out"),))), c.children[1]), c.payload, c.tile_op), f"egraph:absorb_fwht64_out:{c.op}"))
                        if is_ortho_invariant_op(nd.tile_op):
                            if len(ch) == 1: pending.extend((cid, ENode(op, (c.children[0],), pay, nd.tile_op), f"egraph:ortho_invariant:{op}") for c in c0 if c.op in _FWHT_OPS and len(c.children) == 1)
                            elif len(ch) == 2: pending.extend((cid, ENode(op, (ca.children[0], cb.children[0]), pay, nd.tile_op), f"egraph:ortho_invariant:{op}") for ca in c0 if ca.op in _FWHT_OPS and len(ca.children) == 1 for cb in c1 if cb.op == ca.op and len(cb.children) == 1 and ca.payload == cb.payload)
                        if can_absorb_ortho_into_weight(nd.tile_op) and len(ch) == 2:
                            wa, xr = [n for n in c0 if n.op == RewriteOp.ABSORB_FWHT64 and len(n.children) == 1], [n for n in c1 if n.op in (RewriteOp.FWHT64, RewriteOp.IFWHT64) and len(n.children) == 1]
                            pending.extend((cid, ENode(op, (wn.children[0], xn.children[0]), pay, nd.tile_op), f"egraph:unabsorb_fwht64:{op}") for wn in wa for xn in xr if wn.payload == xn.payload)
                            if not (wa and xr): pending.append((cid, ENode(op, (self.add(ENode(RewriteOp.ABSORB_FWHT64, (self.find(ch[0]),))), self.add(ENode(RewriteOp.FWHT64, (self.find(ch[1]),)))), pay, nd.tile_op), f"egraph:absorb_fwht64:{op}"))
                        if op == RewriteOp.FOLD_MONOID and len(ch) == 1 and not _payload_to_dict(pay).get("skip_fwht", False) and (hm_f := _fold_monoid_is_fwht_homomorphic(nd))[0]:
                            lp = tuple(sorted({**_payload_to_dict(pay), "skip_fwht": True}.items()))
                            pending.extend((cid, ENode(c.op, (self.add(ENode(RewriteOp.FOLD_MONOID, (c.children[0],), lp)),), c.payload, c.tile_op), f"egraph:homomorphic_skip_fwht:{hm_f[1]}") for c in c0 if c.op in (RewriteOp.IFWHT64, RewriteOp.FWHT64, RewriteOp.INV_FWHT) and len(c.children) == 1)
                        if op in _COLLECTIVE_OPS and len(ch) == 1 and not _payload_to_dict(pay).get("skip_fwht", False) and any(can_absorb_ortho_into_weight(c.tile_op) and len(c.children) == 2 and any(wn.op == RewriteOp.ABSORB_FWHT64 and _payload_to_dict(wn.payload).get("side") == "out" for wn in self._pure_cls(c.children[0])) for c in c0):
                            pending.append((cid, ENode(op, ch, tuple(sorted({**_payload_to_dict(pay), "skip_fwht": True}.items()))), f"egraph:skip_encode_fwht:{op}"))
                        if op in (RewriteOp.IFWHT64, RewriteOp.FWHT64, RewriteOp.INV_FWHT) and len(ch) == 1:
                            for fnd in c0:
                                if fnd.op == RewriteOp.FOLD_MONOID and fnd.children and (hm := _fold_monoid_is_fwht_homomorphic(fnd))[0]:
                                    unw = [next((cn.children[0] for cn in self._pure_cls(fc) if cn.op in (RewriteOp.FWHT64, RewriteOp.IFWHT64, RewriteOp.FWHT) and len(cn.children) == 1 and (cn.payload == pay or not cn.payload)), None) for fc in fnd.children]
                                    if all(u is not None for u in unw): pending.append((cid, ENode(RewriteOp.FOLD_MONOID, tuple(u for u in unw if u is not None), fnd.payload), f"egraph:homomorphic_fwht_cancel:{hm[1]}"))
                    if en["adjoint"] and len(ch) == 1:
                        if op == RewriteOp.ADJOINT:
                            if inners := [c for c in c0 if c.op == RewriteOp.ADJOINT and len(c.children) == 1]: pending.extend((cid, ENode(RewriteOp.ID, (c.children[0],)), "egraph:adjoint_involution") for c in inners)
                            else:
                                for c in c0:
                                    if c.op == RewriteOp.COMPOSE and len(c.children) >= 2: pending.append((cid, ENode(RewriteOp.COMPOSE, tuple(self.add(ENode(RewriteOp.ADJOINT, (k,))) for k in reversed(c.children)), c.payload), "egraph:adjoint_contravariant"))
                                    elif not c.children and (d := adjoint_op(c.op)) is not None: pending.append((cid, ENode(d, (), c.payload), f"egraph:adjoint_{c.op}_to_{d}"))
                                for spine, base_eid in self._collect_adjoint_spines(ch[0]):
                                    cur = self.add(ENode(RewriteOp.ADJOINT, (base_eid,)))
                                    for oi, pi in spine[:-1]: cur = self.add(ENode(adjoint_op(oi) or oi, (cur,), pi))
                                    oo, opay = spine[-1]; od = adjoint_op(oo) or oo
                                    pending.append((cid, ENode(od, (cur,), opay), f"egraph:adjoint_{oo}_to_{od}" if len(spine) == 1 else "egraph:adjoint_contravariant_chain"))
                        elif op in _REV_ADJOINT_1ARY_MAP and not (op == RewriteOp.ALLREDUCE_SUM and any(n.op == RewriteOp.ADJOINT and len(n.children) == 1 and any(b.op == RewriteOp.BROADCAST for b in self._pure_cls(n.children[0])) for n in self._pure_cls(cid))):
                            orig = _REV_ADJOINT_1ARY_MAP[op]
                            pending.extend((cid, ENode(RewriteOp.ADJOINT, (self.add(ENode(orig, (c.children[0],), pay)),)), f"egraph:adjoint_pull_{op}_to_{orig}") for c in c0 if c.op == RewriteOp.ADJOINT and len(c.children) == 1 and not any(len(x.children) == 1 and adjoint_op(x.op) is not None for x in self._pure_cls(c.children[0])))
                    if en["rope_so2"]:
                        if isinstance(nd.tile_op, RowFoldOp) and nd.tile_op.is_euclidean_norm and len(ch) == 1: pending.extend((cid, ENode(op, (c.children[0],), pay, nd.tile_op), f"egraph:rope_invariant:{op}") for c in c0 if c.op in (RewriteOp.ROPE, RewriteOp.ROPE_INV) and len(c.children) == 1)
                        elif op in (RewriteOp.DOT, RewriteOp.DOT_QK, RewriteOp.QK_DOT) and len(ch) == 2:
                            for cq in c0:
                                # Only factor relative RoPE onto Q when both Q and K have uniform scalar angle/pos (len==1).
                                # Per-row runtime (cos, sin) tables (len>1) define an N_q x N_k pairwise angle matrix that cannot be factored onto Q alone.
                                if cq.op != RewriteOp.ROPE or len(cq.children) != 1:
                                    continue
                                pq = _payload_to_dict(cq.payload)
                                for ck in c1:
                                    if ck.op != RewriteOp.ROPE or len(ck.children) != 1:
                                        continue
                                    pk = _payload_to_dict(ck.payload)
                                    bq, bk = pq.get("rope_base"), pk.get("rope_base")
                                    tq_id, tk_id = str(pq.get("theta_id", "default")), str(pk.get("theta_id", "default"))
                                    same_sched = (bq == bk) and (tq_id == tk_id)
                                    rp_d = dict(_payload_to_dict(pay))
                                    if ("rope_angle_rad" in pq) != ("rope_angle_rad" in pk):
                                        # Explicit rope_angle_rad overrides rope_pos in AIR/SM120; never equate mixed sides.
                                        continue
                                    if "rope_angle_rad" in pq and "rope_angle_rad" in pk:
                                        aq, ak = float(pq["rope_angle_rad"]), float(pk["rope_angle_rad"])
                                        if not same_sched and not (aq == 0.0 and ak == 0.0):
                                            continue
                                        rel_a = aq - ak
                                        rp_d["rel_angle_rad"] = rel_a
                                        rp_d["same_pos"] = (rel_a == 0.0)
                                    elif "rope_pos" in pq and "rope_pos" in pk:
                                        pos_q, pos_k = int(pq["rope_pos"]), int(pk["rope_pos"])
                                        if not same_sched and not (pos_q == 0 and pos_k == 0):
                                            continue
                                        rel_p = pos_q - pos_k
                                        rp_d["rel_pos"] = rel_p
                                        rp_d["same_pos"] = (rel_p == 0)
                                    elif ("rope_angle_rad" in pq or "rope_pos" in pq or "rope_angle_rad" in pk or "rope_pos" in pk):
                                        # Mixed angle vs position parameterization cannot be equated by theta_id alone.
                                        continue
                                    else:
                                        if not same_sched or cq.children[1:] != ck.children[1:]:
                                            continue
                                        rp_d["q_theta_id"] = tq_id
                                        rp_d["k_theta_id"] = tk_id
                                        rp_d["same_pos"] = bool(tq_id and tq_id == tk_id and tq_id != "default")
                                    if bq is not None:
                                        rp_d["rope_base"] = float(bq)
                                    pending.append((cid, ENode(RewriteOp.DOT_REL_ROPE, (cq.children[0], ck.children[0]), tuple(sorted(rp_d.items()))), "egraph:rope_rel_dot"))
                        elif op == RewriteOp.ADJOINT and len(ch) == 1: pending.extend((cid, ENode(RewriteOp.ROPE_INV if c.op == RewriteOp.ROPE else RewriteOp.ROPE, (self.add(ENode(RewriteOp.ADJOINT, (c.children[0],))),), c.payload), f"egraph:adjoint_{c.op}_to_{'rope_inv' if c.op == RewriteOp.ROPE else 'rope'}") for c in c0 if c.op in (RewriteOp.ROPE, RewriteOp.ROPE_INV) and len(c.children) == 1)
                    if en["diag_gauge"]:
                        if can_absorb_ortho_into_weight(nd.tile_op) and len(ch) == 2:
                            wc, xc = self.find(ch[0]), self.find(ch[1])
                            if not any(w.op in (RewriteOp.ABSORB_DIAG_GAUGE, RewriteOp.ABSORB_DIAG_GAUGE_INV) for w in c0): pending.extend((cid, ENode(op, (self.add(ENode(RewriteOp.ABSORB_DIAG_GAUGE if x.op == RewriteOp.DIAG_GAUGE_INV else RewriteOp.ABSORB_DIAG_GAUGE_INV, (wc,), x.payload)), x.children[0]), pay, nd.tile_op), f"egraph:{'absorb_diag_gauge' if x.op == RewriteOp.DIAG_GAUGE_INV else 'absorb_diag_gauge_inv'}:{op}") for x in c1 if x.op in (RewriteOp.DIAG_GAUGE, RewriteOp.DIAG_GAUGE_INV) and len(x.children) == 1)
                            if not any(x.op in (RewriteOp.DIAG_GAUGE, RewriteOp.DIAG_GAUGE_INV) for x in c1): pending.extend((cid, ENode(op, (w.children[0], self.add(ENode(RewriteOp.DIAG_GAUGE_INV if w.op == RewriteOp.ABSORB_DIAG_GAUGE else RewriteOp.DIAG_GAUGE, (xc,), w.payload))), pay, nd.tile_op), f"egraph:un{w.op}:{op}") for w in c0 if w.op in (RewriteOp.ABSORB_DIAG_GAUGE, RewriteOp.ABSORB_DIAG_GAUGE_INV) and len(w.children) == 1)
                        if op in (RewriteOp.DOT, RewriteOp.DOT_QK, RewriteOp.QK_DOT, RewriteOp.SOFTMAX_QK) and len(ch) == 2: pending.extend((cid, ENode(op, (ca.children[0], cb.children[0]), pay), f"egraph:diag_gauge_qk_cancel:{op}") for ca in c0 if ca.op in (RewriteOp.DIAG_GAUGE, RewriteOp.DIAG_GAUGE_INV) and len(ca.children) == 1 for cb in c1 if cb.op == (RewriteOp.DIAG_GAUGE_INV if ca.op == RewriteOp.DIAG_GAUGE else RewriteOp.DIAG_GAUGE) and len(cb.children) == 1 and (ca.payload == cb.payload))
                        if op in (RewriteOp.DIAG_GAUGE_INV, RewriteOp.DIAG_GAUGE) and len(ch) == 1:
                            idg = RewriteOp.DIAG_GAUGE if op == RewriteOp.DIAG_GAUGE_INV else RewriteOp.DIAG_GAUGE_INV
                            for fnd in c0:
                                if fnd.op == RewriteOp.FOLD_MONOID and fnd.children and (hm := _fold_monoid_is_diag_gauge_homomorphic(fnd, pay))[0]:
                                    unw = [next((cn.children[0] for cn in self._pure_cls(fc) if cn.op == idg and len(cn.children) == 1 and (cn.payload == pay) and not (hm[1] in ("c0_max", "max", "c0_min", "min") and _payload_to_dict(cn.payload).get("positive") is False)), None) for fc in fnd.children]
                                    if all(u is not None for u in unw): pending.append((cid, ENode(RewriteOp.FOLD_MONOID, tuple(u for u in unw if u is not None), fnd.payload), f"egraph:homomorphic_diag_gauge_cancel:{hm[1]}"))
                        if op == RewriteOp.ADJOINT and len(ch) == 1: pending.extend((cid, ENode(c.op, (self.add(ENode(RewriteOp.ADJOINT, (c.children[0],))),), c.payload), f"egraph:adjoint_{c.op}_to_{c.op}") for c in c0 if c.op in (RewriteOp.DIAG_GAUGE, RewriteOp.DIAG_GAUGE_INV) and len(c.children) == 1)
                    if en["quant_gather_layout"]:
                        if op in (RewriteOp.RMS_NORM, RewriteOp.RMSNORM) and len(ch) == 1:
                            for add_nd in c0:
                                if add_nd.op == RewriteOp.ADD and len(add_nd.children) == 2:
                                    for gp, rp in ((0, 1), (1, 0)): pending.extend((cid, ENode(RewriteOp.FUSED_GATHER_RES_NORM, (gnd.children[0], add_nd.children[rp]), tuple(sorted({**_payload_to_dict(pay), **_payload_to_dict(gnd.payload), **({"collective": "allgather"} if gnd.op == RewriteOp.ALLGATHER else {})}.items()))), "egraph:fuse_gather_res_norm") for gnd in self._pure_cls(add_nd.children[gp]) if gnd.op in (RewriteOp.GATHER, RewriteOp.ALLGATHER) and len(gnd.children) == 1)
                        elif op == RewriteOp.FUSED_GATHER_RES_NORM and len(ch) == 2:
                            fp = _payload_to_dict(pay); gpay = tuple((k, v) for k, v in fp.items() if k != "collective")
                            pending.append((cid, ENode(RewriteOp.RMS_NORM, (self.add(ENode(RewriteOp.ADD, (self.add(ENode(RewriteOp.ALLGATHER if fp.get("collective") == CollectiveAlgebra.ALLGATHER else RewriteOp.GATHER, (ch[0],), gpay)), ch[1]))),), gpay), "egraph:unfuse_gather_res_norm"))
                        elif op in (RewriteOp.LINEAR, RewriteOp.MATMUL, RewriteOp.GEMM) and len(ch) == 2: pending.extend((cid, ENode(RewriteOp.LINEAR_LAYOUT, (ch[0], tnd.children[0]), tuple(sorted({**_payload_to_dict(pay), **_payload_to_dict(tnd.payload), "layout_transposed": True}.items()))), "egraph:absorb_transpose_layout") for tnd in c1 if tnd.op in (RewriteOp.TRANSPOSE, RewriteOp.T) and len(tnd.children) == 1)
                        elif op == RewriteOp.LINEAR_LAYOUT and len(ch) == 2: pending.append((cid, ENode(RewriteOp.LINEAR, (ch[0], self.add(ENode(RewriteOp.TRANSPOSE, (ch[1],)))), tuple((k, v) for k, v in _payload_to_dict(pay).items() if k != "layout_transposed")), "egraph:unabsorb_transpose_layout"))
                    if en["cut_vs_replicate"]:
                        if op in (RewriteOp.ALLREDUCE, RewriteOp.ALLREDUCE_SUM) and len(ch) == 1:
                            for c in c0:
                                if c.op == RewriteOp.SHARDED_SUBGRAPH and _payload_to_dict(c.payload).get("replicated_input", True) is not False:
                                    pending.append((cid, ENode(RewriteOp.REPLICATED_SUBGRAPH, c.children, c.payload), "egraph:cut_to_replicated_subgraph"))
                        elif op == RewriteOp.REPLICATED_SUBGRAPH and not any(n.op in (RewriteOp.ALLREDUCE, RewriteOp.ALLREDUCE_SUM) for n in self._pure_cls(cid)):
                            ar_pay = tuple(sorted((k, v) for k, v in _payload_to_dict(pay).items() if k in ("axis", "group", "group_name", "logical_bytes", "wire_codec", "bpe", "codec_expr")))
                            pending.append((cid, ENode(RewriteOp.ALLREDUCE_SUM, (self.add(ENode(RewriteOp.SHARDED_SUBGRAPH, ch, pay)),), ar_pay), "egraph:replicate_to_cut_subgraph"))
                    if en["factor_commute"]:
                        if isinstance(nd.tile_op, ContractOp) and len(ch) == 2 and not any(n.op == RewriteOp.SCALE_FACTOR for n in self._pure_cls(cid)):
                            for xn in c1:
                                xpd = _payload_to_dict(xn.payload)
                                if xn.op == RewriteOp.SCALE_FACTOR and len(xn.children) == 2 and xpd.get("k_invariant", True) is not False:
                                    pending.append((cid, ENode(RewriteOp.SCALE_FACTOR, (xn.children[0], self.add(ENode(op, (ch[0], xn.children[1]), pay, nd.tile_op))), xn.payload), f"egraph:commute_uniform_factor:{op}"))
                                elif isinstance(xn.tile_op, RowFoldOp) and xn.tile_op.is_norm and len(xn.children) == 1 and xpd.get("has_nonuniform_gamma", False) is not True:
                                    s_eid = self.add(ENode(RewriteOp.INV_NORM, (xn.children[0],), xn.payload))
                                    pending.append((cid, ENode(RewriteOp.SCALE_FACTOR, (s_eid, self.add(ENode(op, (ch[0], xn.children[0]), pay, nd.tile_op))), (("k_invariant", True),)), f"egraph:commute_lifted_norm:{op}"))
                        elif op == RewriteOp.SCALE_FACTOR and len(ch) == 2 and _payload_to_dict(pay).get("k_invariant", True) is not False:
                            for cn in c1:
                                if isinstance(cn.tile_op, ContractOp) and len(cn.children) == 2 and not any(n.op == cn.op for n in self._pure_cls(cid)):
                                    pending.append((cid, ENode(cn.op, (cn.children[0], self.add(ENode(RewriteOp.SCALE_FACTOR, (ch[0], cn.children[1]), pay))), cn.payload, cn.tile_op), f"egraph:uncommute_uniform_factor:{cn.op}"))
            before = len(self._hashcons) + len(self._witnesses)
            for cid, rhs, rule in pending:
                if len(self._hashcons) >= max_nodes: break
                self.union(cid, rhs.children[0] if (rhs.op == RewriteOp.ID and len(rhs.children) == 1) else self.add(rhs), rule=rule)
            self.rebuild()
            if len(self._hashcons) + len(self._witnesses) == before: break
        return iters

    def extract(self, root_eid: int, cost_fn: Callable[[ENode], float] | None = None) -> tuple[float, ENode]:
        def _def_cost(nd: ENode) -> float:
            if nd.op == RewriteOp.ADJOINT and len(nd.children) == 1 and (cc := self._cls(nd.children[0])) and all(not n.children and n.op not in _NON_LEAF_OPS for n in cc): return 0.1
            if nd.op == RewriteOp.EP_DISPATCH and any(n.op in (RewriteOp.QUANT_NVFP4, RewriteOp.QUANT) for c in nd.children for n in self._cls(c)): return 22.5
            return _DEFAULT_OP_COSTS.get(nd.op, 1.0)
        cfn = cost_fn or _def_cost
        res_best: dict[int, tuple[float, ENode]] = {}
        for _ in range(len(self._classes) + 2):
            changed = False
            for cid, nodes in self._classes.items():
                if self.find(cid) == cid:
                    for nd in nodes:
                        if all(self.find(c) in res_best for c in nd.children):
                            ct = cfn(nd) + sum(res_best[self.find(c)][0] for c in nd.children)
                            if cid not in res_best or ct < res_best[cid][0]: res_best[cid], changed = (ct, nd), True
            if not changed: break
        return res_best[self.find(root_eid)]

    def _solve_best_with_model(self, cost_model: FabricCodecCostModel) -> dict[int, tuple[float, ENode, float, int]]:
        best: dict[int, tuple[float, ENode, float, int]] = {}
        for _ in range(max(4, len(self._classes) + 4)):
            changed = False
            for cid, nodes in self._classes.items():
                if self.find(cid) == cid:
                    for nd in nodes:
                        cids = tuple(self.find(c) for c in nd.children)
                        if all(c != cid and c in best for c in cids):
                            nc = float(cost_model.node_cost(nd, child_nodes=tuple(best[c][1] for c in cids)))
                            ct, depth = nc + sum(best[c][0] for c in cids), 1 + max((best[c][3] for c in cids), default=0)
                            if (prev := best.get(cid)) is None or ct < prev[0] or (ct == prev[0] and depth < prev[3]): best[cid], changed = (ct, nd, nc, depth), True
            if not changed: break
        return best

    def extract_with_model(
        self, root_eid: int, cost_model: FabricCodecCostModel, *,
        _best: dict[int, tuple[float, ENode, float, int]] | None = None,
        _memo: dict[int, ExtractedExpr] | None = None,
    ) -> tuple[float, ExtractedExpr, tuple[EquivalenceWitness, ...]]:
        best = _best if _best is not None else self._solve_best_with_model(cost_model)
        rcid = self.find(root_eid)
        best.setdefault(rcid, (math.inf, self._classes[rcid][0], math.inf, 1))
        visited, seen_w = set(), set()
        memo: dict[int, ExtractedExpr] = _memo if _memo is not None else {}

        def _build(eid: int, stack: frozenset[int]) -> ExtractedExpr:
            cid = self.find(eid); visited.add(cid)
            if cid not in stack and (cached := memo.get(cid)) is not None:
                return cached
            tot, nd, nc, _ = best[cid]
            in_cycle = cid in stack
            res = ExtractedExpr(nd.op, () if in_cycle else tuple(_build(c, stack | {cid}) for c in nd.children), _payload_as_pairs(nd.payload), cid, nc, tot)
            if not in_cycle:
                memo[cid] = res
            return res

        tree = _build(rcid, frozenset())
        out_ws: list[EquivalenceWitness] = []
        for we, w in self._witness_eclasses:
            if self.find(we) in visited and w not in seen_w:
                seen_w.add(w); out_ws.append(w)
        return (best[rcid][0], tree, tuple(out_ws))

    witnesses = property(lambda self: tuple(self._witnesses))
    error_certificate = property(lambda self: certificate_for_witnesses(self._witnesses))


@dataclass(frozen=True)
class EGraphCanonicalizationReport:
    cancelled_ortho_pairs: tuple[tuple[str, str], ...]
    shared_norm_gauge_groups: tuple[tuple[str, tuple[str, ...]], ...]
    collective_commutation_decisions: tuple[tuple[str, bool, str], ...]
    nodes_removed: int
    rewrites_applied: int
    graph: Any = field(default=None, compare=False, hash=False, repr=False)
    extracted_root_ops: tuple[tuple[str, str, float], ...] = ()
    witnesses: tuple[EquivalenceWitness, ...] = ()

    def to_summary_dict(self) -> dict[str, Any]:
        return {"cancelled_ortho_pairs": [list(p) for p in self.cancelled_ortho_pairs], "shared_norm_gauge_groups": [{"norm_node_id": n, "consumers": list(c)} for n, c in self.shared_norm_gauge_groups], "collective_commutation_decisions": [{"node_id": n, "stays_in_hadamard_on_wire": bool(s), "reason": r} for n, s, r in self.collective_commutation_decisions], "nodes_removed": int(self.nodes_removed), "rewrites_applied": int(self.rewrites_applied), "extracted_root_ops": [{"value": v, "op": o, "cost": round(float(c), 4)} for v, o, c in self.extracted_root_ops], "witness_count": len(self.witnesses)}


def _ir_node_id(node: Any, idx: int) -> str:
    ad = getattr(node, "attrs", None)
    raw = (ad.node_id or ad.fx_node or ad.name) if ad is not None else None
    return str(raw) if raw else f"n{idx}"


def _norm_basis_tag(raw: Any) -> str:
    s = str(raw or "identity").strip().lower()
    return "identity" if s in ("", "id", "identity", "canonical") else ("fwht64" if ("fwht" in s or "hadamard" in s) else s)


def _extract_repr_convert_spec(node: Any) -> tuple[str, str, str, str, str, str] | None:
    op = node.op
    if not isinstance(op, FrameCastOp) or op.is_rope: return None
    sb, db = _norm_basis_tag(op.src_basis), _norm_basis_tag(op.dst_basis)
    return (sb, db, op.src_codomain, op.dst_codomain, op.src_gauge, op.dst_gauge) if sb else None


def _node_logical_bytes(nd: Any, values: Mapping[str, Any]) -> int:
    for nm in (*(getattr(nd, "outputs", ()) or ()), *(getattr(nd, "inputs", ()) or ())):
        if nm is not None and (iv := values.get(nm)) is not None:
            nb = int(getattr(iv, "nbytes", 0) or 0)
            if nb > 0:
                return nb
    return 0


def _is_softcap_pointwise(op: Any, nd: Any, ad: Mapping[str, Any]) -> bool:
    if not isinstance(op, PointwiseOp):
        return False
    classified = _classify_simple_epilogue(op.expr)
    return classified is not None and classified[1] > 0


def _rewrite_kind(nd: Any) -> RewriteOp:
    op = getattr(nd, "op", None)
    if isinstance(tag := nd.attrs.rewrite_op, RewriteOp):
        return tag
    if isinstance(op, TransferOp) and op.collective_kind is CollectiveAlgebra.EP_DISPATCH:
        return RewriteOp.EP_DISPATCH
    if isinstance(op, FrameCastOp) and op.src_codomain != op.dst_codomain:
        return RewriteOp.QUANT_NVFP4 if op.dst_codomain is ExecCodomain.FP4 else RewriteOp.QUANT
    if isinstance(op, ContractOp) and nd.attrs.is_qk_dot:
        return RewriteOp.DOT_QK
    return RewriteOp.OPAQUE


def mesh_ir_to_egraph(
    ir_graph: Any,
) -> tuple[EGraph, dict[str, int], dict[int, int]]:
    """Bidirectional lift ``MeshIRGraph -> (EGraph, root_eids, node_map)`` preserving full op/effect/byte structure.

    Accepts either a ``MeshIRGraph`` or a raw ``Sequence[IRNode]`` for backward compatibility.
    ``root_eids`` maps every value name to its canonical e-class ID (with graph outputs in order);
    ``node_map`` maps each original ``IRNode`` index to its e-class ID.
    """
    nodes = list(getattr(ir_graph, "nodes", ir_graph) or ())
    values: Mapping[str, Any] = getattr(ir_graph, "values", None) or {}
    eg = EGraph()
    val_eid: dict[str, int] = {}
    node_eid: dict[int, int] = {}

    def _get_val(nm: str) -> int:
        if nm not in val_eid:
            val_eid[nm] = eg.add(ENode(RewriteOp.INPUT, (), (("name", nm),)))
        return val_eid[nm]

    for idx, nd in enumerate(nodes):
        inps = [nm for nm in (getattr(nd, "inputs", ()) or ()) if nm is not None]
        outs = [nm for nm in (getattr(nd, "outputs", ()) or ()) if nm is not None]
        ad = nd.attrs
        op = getattr(nd, "op", None)
        ch = tuple(_get_val(nm) for nm in inps)
        nb = _node_logical_bytes(nd, values)
        op_kind_s = _rewrite_kind(nd)
        eid: int
        nd_eff = getattr(nd, "effects", None)
        _has_distinct_effects = False
        if nd_eff is not None:
            _in_set = {str(x) for x in inps if x is not None}
            _out_set = {str(x) for x in outs if x is not None}
            _has_distinct_effects = bool(
                getattr(nd_eff, "mutates", ())
                or str(getattr(nd_eff, "fence_scope", "NONE") or "NONE").strip().upper() not in ("", "NONE")
                or str(getattr(nd_eff, "engine", "default") or "default").strip().lower() not in ("", "default")
                or any(str(r) not in _in_set for r in (getattr(nd_eff, "reads", ()) or ()))
                or any(str(w) not in _out_set for w in (getattr(nd_eff, "writes", ()) or ()))
            )

        def _add_enode(en_op_s: RewriteOp, ch_t: tuple[int, ...], pay_t: tuple[tuple[str, Any], ...], top_o: Any = None) -> int:
            if _has_distinct_effects:
                pay_t = tuple(sorted({**_payload_to_dict(pay_t), "effect_id": int(idx)}.items()))
            return eg.add(ENode(en_op_s, ch_t, pay_t, top_o))

        if isinstance(op, FrameCastOp) and len(ch) >= 1:
            sb, db = _norm_basis_tag(op.src_basis), _norm_basis_tag(op.dst_basis)
            if op.is_rope:
                en_op = RewriteOp.ROPE_INV if op.rope_inverse else RewriteOp.ROPE
                rp_items: list[tuple[str, Any]] = [("theta_id", str((ad.theta_id if ad.theta_id is not None else 'default')))]
                if ad.rope_angle_rad is not None:
                    rp_items.append(("rope_angle_rad", float(ad.rope_angle_rad)))
                elif ad.angle is not None:
                    rp_items.append(("rope_angle_rad", float(ad.angle)))
                if ad.rope_pos is not None:
                    rp_items.append(("rope_pos", int(ad.rope_pos)))
                elif ad.pos is not None:
                    rp_items.append(("rope_pos", int(ad.pos)))
                for base in (ad.rope_base, ad.theta_base, ad.freq_base, ad.base):
                    if base is not None:
                        rp_items.append(("rope_base", float(base)))
                        break
                pay = tuple(sorted(rp_items))
            elif (
                sb != db
                and {sb, db} == {"identity", "fwht64"}
                and op.src_codomain == op.dst_codomain
                and op.src_gauge == op.dst_gauge
            ):
                en_op = RewriteOp.FWHT64 if db == "fwht64" else RewriteOp.IFWHT64
                pay = (
                    ("axis", int((ad.axis if ad.axis is not None else -1))),
                    ("walsh_row", int((ad.walsh_row if ad.walsh_row is not None else 0))),
                    ("rad_sign_mask", int((ad.rad_sign_mask if ad.rad_sign_mask is not None else 0))),
                )
            elif op.src_gauge != op.dst_gauge and sb == db and op.src_codomain == op.dst_codomain:
                en_op = RewriteOp.DIAG_GAUGE_INV if "inv" in str(op.dst_gauge).lower() else RewriteOp.DIAG_GAUGE
                pay = (("positive", bool((ad.positive if ad.positive is not None else True))), ("scale_id", str((ad.scale_id if ad.scale_id is not None else op.dst_gauge or 'default'))))
            elif (
                (sb == db and op.src_gauge == op.dst_gauge and op.src_codomain != op.dst_codomain)
                or op_kind_s in (RewriteOp.QUANT, RewriteOp.QUANT_NVFP4)
            ):
                en_op = RewriteOp.QUANT_NVFP4 if (op_kind_s == RewriteOp.QUANT_NVFP4 or op.dst_codomain is ExecCodomain.FP4) else RewriteOp.QUANT
                qp_d: dict[str, Any] = {"bpe": float((ad.bpe if ad.bpe is not None else 4.5 if en_op == RewriteOp.QUANT_NVFP4 else 8.0))}
                if nb > 0:
                    qp_d["logical_bytes"] = nb
                if isinstance(ce := ad.codec_expr or ad.codec, CodecExpr):
                    qp_d["codec_expr"] = ce
                pay = tuple(sorted(qp_d.items()))
            else:
                en_op = RewriteOp.FRAME_CAST
                pay = (("src_basis", sb), ("dst_basis", db), ("src_codomain", op.src_codomain), ("dst_codomain", op.dst_codomain), ("src_gauge", op.src_gauge), ("dst_gauge", op.dst_gauge))
            eid = _add_enode(en_op, ch if en_op in (RewriteOp.ROPE, RewriteOp.ROPE_INV) else (ch[0],), pay, op)
        elif isinstance(op, RowFoldOp) and op.is_norm and len(ch) >= 1:
            # Non-uniform per-channel gamma blocks uniform scalar commutation unless scalar_norm_weight=True.
            has_gamma_inp = len(inps) >= 2 and not bool((ad.scalar_norm_weight if ad.scalar_norm_weight is not None else False))
            has_nonunif = bool((ad.has_nonuniform_gamma if ad.has_nonuniform_gamma is not None else has_gamma_inp))
            pay_n: list[tuple[str, Any]] = [("has_nonuniform_gamma", has_nonunif)]
            if nb > 0:
                pay_n.append(("logical_bytes", nb))
            eid = _add_enode(RewriteOp.LIFTED_NORM, (ch[0],), tuple(sorted(pay_n)), op)
        elif isinstance(op, ContractOp) and len(ch) >= 2:
            if op_kind_s in (RewriteOp.DOT, RewriteOp.DOT_QK, RewriteOp.QK_DOT):
                pay_qk: tuple[tuple[str, Any], ...] = tuple(sorted((("node_idx", idx), *( (("logical_bytes", nb),) if nb > 0 else () ))))
                eid = eg.add(ENode(RewriteOp.DOT_QK, (ch[0], ch[1], *ch[2:]), pay_qk, op))
            else:
                # EGraph contract convention puts (w_gate/weight, activation, *extra_inputs) so
                # 2-input factor_commute matches ch[1]=lifted_norm(x) while dual gate/up preserves w_up.
                pay_c: tuple[tuple[str, Any], ...] = tuple(sorted((("node_idx", idx), *( (("logical_bytes", nb),) if nb > 0 else () ))))
                eid = eg.add(ENode(RewriteOp.CONTRACT, (ch[1], ch[0], *ch[2:]), pay_c, op))
        elif isinstance(op, TransferOp) and op.collective_kind in (
            CollectiveAlgebra.NONE, CollectiveAlgebra.LOCAL_SLICE, CollectiveAlgebra.CUT_EXCHANGE,
            CollectiveAlgebra.ALL_TO_ALL_DISPATCH, CollectiveAlgebra.ALL_TO_ALL_COMBINE,
            CollectiveAlgebra.BASIS_TRANSFORM, CollectiveAlgebra.CODEC_TRANSCODE, CollectiveAlgebra.ROOTED_REDUCE,
        ):
            eid = _add_enode(RewriteOp.OPAQUE, ch, (("node_idx", idx),), op)
        elif isinstance(op, TransferOp) and len(ch) >= 1:
            raw_ck = op.collective_kind
            ck = _COLL_KIND_ALIASES[raw_ck]
            mk = op.reduction((ad.monoid_kind if ad.monoid_kind is not None else ad.monoid))
            if raw_ck == CollectiveAlgebra.EP_DISPATCH or op_kind_s == RewriteOp.EP_DISPATCH:
                en_op = RewriteOp.EP_DISPATCH
            elif ck == CollectiveAlgebra.ALL_REDUCE and mk is MonoidKind.SUM:
                en_op = RewriteOp.ALLREDUCE_SUM
            elif ck == CollectiveAlgebra.REDUCE_SCATTER and mk is MonoidKind.SUM:
                en_op = RewriteOp.REDUCESCATTER_SUM
            elif ck in (CollectiveAlgebra.AFFINE_SCAN_FWD, CollectiveAlgebra.AFFINE_SCAN_REV, CollectiveAlgebra.ONLINE_SOFTMAX_CP, CollectiveAlgebra.MATRIX_SCAN, CollectiveAlgebra.ONLINE_LSE, CollectiveAlgebra.WELFORD, CollectiveAlgebra.GUMBEL_MAX):
                en_op = RewriteOp(ck)
            elif ck in (CollectiveAlgebra.ONLINE_SOFTMAX, CollectiveAlgebra.C1_ONLINE_SOFTMAX, CollectiveAlgebra.HIER_SOFTMAX_REDUCE):
                en_op = RewriteOp.ONLINE_SOFTMAX_CP
            elif ck in (CollectiveAlgebra.AFFINE_SCAN, CollectiveAlgebra.C2_AFFINE_SCAN, CollectiveAlgebra.PREFIX_SCAN, CollectiveAlgebra.C2_SCAN, CollectiveAlgebra.C2_PREFIX_SCAN):
                en_op = RewriteOp.AFFINE_SCAN_REV if ScanDirection((ad.scan_direction if ad.scan_direction is not None else ScanDirection.FORWARD)) is ScanDirection.REVERSE else RewriteOp.AFFINE_SCAN_FWD
            elif ck == CollectiveAlgebra.SUFFIX_SCAN:
                en_op = RewriteOp.AFFINE_SCAN_REV
            else:
                en_op = RewriteOp.ALLTOALL if ck is CollectiveAlgebra.ALL_TO_ALL else RewriteOp(ck.canonical)
            ceff_grp = getattr(getattr(getattr(nd, "effects", None), "collective", None), "group_name", None)
            pay_d: dict[str, Any] = {"monoid_kind": mk, "group": str((ad.group if ad.group is not None else ad.group_name if ad.group_name is not None else ceff_grp or 'tp'))}
            if nb > 0:
                pay_d["logical_bytes"] = nb
            in_dt = int(getattr(values.get(inps[0]), "mg_dtype", getattr(nd, "mg_dtype", 0)) or 0) if inps else int(getattr(nd, "mg_dtype", 0) or 0)
            pay_d["elem_bytes"] = 4 if in_dt in (2, 3, 4) else 2
            if ad.top_k is not None:
                pay_d["top_k"] = int(ad.top_k)
            if isinstance(wire := ad.wire_codec_expr or ad.wire_codec, CodecExpr):
                pay_d["wire_codec"] = wire
            eid = _add_enode(en_op, ch, tuple(sorted(pay_d.items())), op)
        elif op_kind_s in (RewriteOp.QUANT, RewriteOp.QUANT_NVFP4):
            q_op = RewriteOp.QUANT_NVFP4 if op_kind_s == RewriteOp.QUANT_NVFP4 or ad.codec_expr == ATOM_FP4_E2M1 else RewriteOp.QUANT
            q_pay: dict[str, Any] = {"bpe": float((ad.bpe if ad.bpe is not None else 4.5 if q_op == RewriteOp.QUANT_NVFP4 else 8.0))}
            if nb > 0:
                q_pay["logical_bytes"] = nb
            if isinstance(ce := ad.codec_expr or ad.codec, CodecExpr):
                q_pay["codec_expr"] = ce
            eid = _add_enode(q_op, (ch[0],), tuple(sorted(q_pay.items())), op)
        elif _is_softcap_pointwise(op, nd, ad) and len(ch) == 1:
            sc_pay: dict[str, Any] = {"softcap": float((ad.softcap if ad.softcap is not None else 30.0))}
            if nb > 0:
                sc_pay["logical_bytes"] = nb
            eid = _add_enode(RewriteOp.SOFTCAP, (ch[0],), tuple(sorted(sc_pay.items())), op)
        elif op_kind_s in (RewriteOp.SHARDED_SUBGRAPH, RewriteOp.REPLICATED_SUBGRAPH) and len(ch) >= 1:
            sg_pay: dict[str, Any] = {
                "group": str((ad.group if ad.group is not None else 'tp')),
                "replicated_input": bool((ad.replicated_input if ad.replicated_input is not None else True)),
                "state_bytes": float((ad.state_bytes if ad.state_bytes is not None else nb or 1024)),
                "compute_us": float(ad.compute_us or 0.0),
            }
            if nb > 0:
                sg_pay["logical_bytes"] = nb
            eid = _add_enode(op_kind_s, ch, tuple(sorted(sg_pay.items())), op)
        elif isinstance(op, PointwiseOp) and op.is_additive and len(ch) == 2:
            eid = _add_enode(RewriteOp.ADD, ch, (("logical_bytes", nb),) if nb > 0 else (), op)
        else:
            op_tag = RewriteOp.OPAQUE
            eid = _add_enode(op_tag, ch, (("node_idx", idx),), op)
        node_eid[idx] = eid
        if outs:
            val_eid[outs[0]] = eid
            for oi, onm in enumerate(outs[1:], 1):
                val_eid[onm] = eg.add(ENode(RewriteOp.PROJ, (eid,), (("out_idx", oi),)))
    return eg, val_eid, node_eid


def _merge_node_numerics(a: Any, b: Any, nir: Any) -> Any:
    rank = {
        nir.NumericsContract.BIT_EXACT: 0,
        nir.NumericsContract.BOUNDED_ROUNDING: 1,
        nir.NumericsContract.TRUTH_RELATIVE_REFINEMENT: 2,
        nir.NumericsContract.APPROX_VARIANT: 3,
    }
    return b if rank.get(b, 0) > rank.get(a, 0) else a


def _shape_nbytes(shape: tuple[int, ...], mg_dtype: int) -> int:
    eb = 4 if int(mg_dtype) in (2, 3, 4) else 2
    return max(eb, int(math.prod(max(1, int(d)) for d in shape)) * eb)


def extracted_expr_to_mesh_ir(
    extracted: ExtractedExpr | Mapping[str, ExtractedExpr],
    template_graph: Any,
    *,
    root_outputs: Sequence[str] | None = None,
    witnesses: Sequence[EquivalenceWitness] = (),
    node_map: Mapping[int, int] | None = None,
    world_size: int | None = None,
) -> Any:
    """Lower extracted ``EGraph`` expression tree(s) back into a canonical ``MeshIRGraph``.

    Preserves ``IRValue`` metadata, ``RegionEffects``, ``NumericsContract``, ``ErrorCertificate``,
    and ``SolverLedger`` provenance, and lowers global e-graph rewrites end-to-end:
    - ``allreduce -> reducescatter + allgather``
    - ``quant`` / ``softcap`` commuting across ``allgather`` / ``ep_dispatch``
    - ``RMSNorm`` uniform factor commutation (``scale_factor(inv_norm(x), contract(w, x))``)
    - relative ``RoPE`` SO(2) dot cancellation (``dot_rel_rope(q, k)``)
    - ``cut_vs_replicate`` (``replicated_subgraph`` vs ``allreduce_sum(sharded_subgraph)``)
    """
    from . import numerics_ir as nir
    from .algebra import ALG_C0_COMM

    orig_nodes = list(getattr(template_graph, "nodes", ()) or ())
    orig_values: dict[str, Any] = {
        k: (replace(v) if (is_dataclass(v) and not isinstance(v, type)) else v)
        for k, v in (getattr(template_graph, "values", None) or {}).items()
    }
    orig_meta = dict(getattr(template_graph, "metadata", None) or {})
    orig_pass_log = list(getattr(template_graph, "pass_log", ()) or ())
    ledger = getattr(template_graph, "solver_ledger", None)

    if isinstance(extracted, ExtractedExpr):
        all_cons = {nm for nd in orig_nodes for nm in (getattr(nd, "inputs", ()) or ()) if nm is not None}
        default_roots = [nm for nd in orig_nodes for nm in (getattr(nd, "outputs", ()) or ()) if nm is not None and nm not in all_cons]
        r_name = (list(root_outputs)[0] if root_outputs else (default_roots[-1] if default_roots else "y_egraph"))
        roots_map: dict[str, ExtractedExpr] = {r_name: extracted}
    else:
        roots_map = dict(extracted)

    # Map original e-class IDs & op kinds back to original IRNodes for provenance preservation
    orig_by_eclass: dict[int, list[Any]] = {}
    if node_map:
        for nidx, eid in node_map.items():
            if 0 <= int(nidx) < len(orig_nodes):
                orig_by_eclass.setdefault(int(eid), []).append(orig_nodes[int(nidx)])
    orig_by_out: dict[str, Any] = {
        nm: nd for nd in orig_nodes for nm in (getattr(nd, "outputs", ()) or ()) if nm is not None
    }
    orig_by_kind_op = {}
    for nd in orig_nodes:
        if isinstance(nd.op, TransferOp):
            orig_by_kind_op.setdefault(TransferOp, nd)
        elif isinstance(nd.op, RowFoldOp) and nd.op.is_norm:
            orig_by_kind_op.setdefault(RowFoldOp, nd)

    eff_ws = int(world_size or 0)
    if eff_ws <= 1:
        for nd in orig_nodes:
            ad = nd.attrs
            if (ws_a := int((ad.world_size if ad.world_size is not None else ad.tp_size if ad.tp_size is not None else 0) or 0)) > 1:
                eff_ws = ws_a
                break
            eff_c = getattr(getattr(nd, "effects", None), "collective", None)
            if eff_c is not None and len(getattr(eff_c, "group_ranks", ()) or ()) > 1:
                eff_ws = len(eff_c.group_ranks)
                break
    eff_ws = max(1, eff_ws)

    new_nodes: list[Any] = []
    new_values: dict[str, Any] = dict(orig_values)
    memo: dict[tuple[Any, ...], str] = {}
    out_to_node_idx: dict[str, int] = {}
    emitted_roots: dict[str, str] = {}
    applied_rewrites: list[str] = []
    tmp_ctr = 0

    def _fresh(prefix: str, target_out: str | None = None) -> str:
        nonlocal tmp_ctr
        if target_out and target_out not in {o for n in new_nodes for o in n.outputs}:
            return target_out
        while True:
            cand = f"eg_{prefix}_{tmp_ctr}"
            tmp_ctr += 1
            if cand not in new_values:
                return cand

    def _val_template(nm: str | None) -> Any:
        if nm and nm in new_values:
            return new_values[nm]
        if nm and nm in orig_values:
            return orig_values[nm]
        return next(iter(orig_values.values()), None)

    def _ensure_val(nm: str, shape: tuple[int, ...], mg_dtype: int, ref_val: Any = None, *, is_had: bool | None = None) -> None:
        if nm in new_values:
            return
        nb = _shape_nbytes(shape, mg_dtype)
        if ref_val is not None and isinstance(ref_val, nir.IRValue):
            new_values[nm] = replace(
                ref_val,
                name=nm,
                shape=shape,
                mg_dtype=mg_dtype,
                nbytes=nb,
                buf_id=-1,
                buf_kind=nir.MG_BUF_ARENA,
                is_persistent=False,
                alias_of=None,
                alias_byte_off=0,
                in_hadamard_basis=ref_val.in_hadamard_basis if is_had is None else bool(is_had),
            )
        else:
            new_values[nm] = nir.IRValue(nm, shape, mg_dtype, nb, in_hadamard_basis=bool(is_had))

    def _lookup_orig(expr: ExtractedExpr, pd: Mapping[str, Any], target_out: str | None) -> Any:
        if "node_idx" in pd:
            ni = int(pd["node_idx"])
            if 0 <= ni < len(orig_nodes):
                return orig_nodes[ni]
        if target_out and target_out in orig_by_out:
            return orig_by_out[target_out]
        if expr.eclass_id in orig_by_eclass and orig_by_eclass[expr.eclass_id]:
            return orig_by_eclass[expr.eclass_id][0]
        return None

    def _remap_effects(orig_n: Any, new_inps: tuple[str, ...], new_outs: tuple[str, ...]) -> Any:
        src_eff = getattr(orig_n, "effects", None) if orig_n is not None else None
        if src_eff is None:
            return nir.EffectSpec(reads=new_inps, writes=new_outs)
        op_map: dict[str, str] = {}
        orig_inps = [str(x) for x in (getattr(orig_n, "inputs", ()) or ()) if x is not None]
        orig_outs = [str(x) for x in (getattr(orig_n, "outputs", ()) or ()) if x is not None]
        orig_in_set, orig_out_set = set(orig_inps), set(orig_outs)
        for o_i, n_i in zip(orig_inps, new_inps):
            op_map[o_i] = str(n_i)
        for o_o, n_o in zip(orig_outs, new_outs):
            op_map[o_o] = str(n_o)
        extra_reads = tuple(op_map.get(str(r), str(r)) for r in (getattr(src_eff, "reads", ()) or ()) if str(r) not in orig_in_set)
        extra_writes = tuple(op_map.get(str(w), str(w)) for w in (getattr(src_eff, "writes", ()) or ()) if str(w) not in orig_out_set)
        remapped_reads = tuple(dict.fromkeys((*new_inps, *extra_reads)))
        remapped_writes = tuple(dict.fromkeys((*new_outs, *extra_writes)))
        remapped_mut = tuple(dict.fromkeys(op_map.get(str(m), str(m)) for m in (getattr(src_eff, "mutates", ()) or ())))
        return replace(src_eff, reads=remapped_reads, writes=remapped_writes, mutates=remapped_mut)

    def _rename_emitted_val(old_nm: str, new_nm: str) -> None:
        if old_nm == new_nm:
            return
        for c_nd in new_nodes:
            c_inps = list(getattr(c_nd, "inputs", ()) or ())
            if old_nm in c_inps:
                c_nd.inputs = [new_nm if x == old_nm else x for x in c_inps]
            c_outs = list(getattr(c_nd, "outputs", ()) or ())
            if old_nm in c_outs:
                c_nd.outputs = [new_nm if x == old_nm else x for x in c_outs]
            c_eff = getattr(c_nd, "effects", None)
            if c_eff is not None and is_dataclass(c_eff) and not isinstance(c_eff, type):
                r_t = tuple(new_nm if x == old_nm else x for x in (getattr(c_eff, "reads", ()) or ()))
                w_t = tuple(new_nm if x == old_nm else x for x in (getattr(c_eff, "writes", ()) or ()))
                m_t = tuple(new_nm if x == old_nm else x for x in (getattr(c_eff, "mutates", ()) or ()))
                if r_t != c_eff.reads or w_t != c_eff.writes or m_t != c_eff.mutates:
                    c_nd.effects = replace(c_eff, reads=r_t, writes=w_t, mutates=m_t)
        if old_nm in new_values:
            old_v = new_values.pop(old_nm)
            if new_nm not in new_values:
                new_values[new_nm] = replace(old_v, name=new_nm)
        if old_nm in out_to_node_idx:
            out_to_node_idx[new_nm] = out_to_node_idx.pop(old_nm)
        for mk_k, mv_k in list(memo.items()):
            new_mk = (mk_k[0], tuple(new_nm if cn == old_nm else cn for cn in mk_k[1]), mk_k[2]) if (len(mk_k) == 3 and isinstance(mk_k[1], tuple)) else mk_k
            new_mv = new_nm if mv_k == old_nm else mv_k
            if new_mk != mk_k:
                memo.pop(mk_k, None)
            memo[new_mk] = new_mv

    def _emit(expr: ExtractedExpr, target_out: str | None = None) -> str:
        pd = _payload_to_dict(expr.payload)
        if expr.op == RewriteOp.INPUT:
            nm = str(pd.get("name", ""))
            if not nm:
                raise ValueError("ExtractedExpr input node missing 'name' payload")
            return nm
        if expr.op == RewriteOp.PROJ and len(expr.children) == 1:
            base_out = _emit(expr.children[0])
            oi = max(1, int(pd.get("out_idx", 1)))
            mkey_p = ("proj", (base_out,), expr.payload)
            if mkey_p in memo:
                if target_out is None or memo[mkey_p] == target_out:
                    return memo[mkey_p]
                if memo[mkey_p] not in emitted_roots.values():
                    _rename_emitted_val(memo[mkey_p], target_out)
                    return target_out
            ni = out_to_node_idx.get(base_out)
            if ni is not None and 0 <= ni < len(new_nodes):
                p_nd = new_nodes[ni]
                orig_p = orig_by_out.get(target_out) if target_out else None
                if orig_p is None:
                    orig_p = orig_by_out.get(base_out)
                if orig_p is None and expr.children[0].eclass_id in orig_by_eclass and orig_by_eclass[expr.children[0].eclass_id]:
                    orig_p = orig_by_eclass[expr.children[0].eclass_id][0]
                cur_outs = list(getattr(p_nd, "outputs", ()) or ())
                prev_nm: str | None = str(cur_outs[oi]) if (oi < len(cur_outs) and cur_outs[oi] is not None) else None
                if prev_nm is not None and (target_out is None or prev_nm == target_out):
                    out_nm_p = prev_nm
                else:
                    pref_target = target_out
                    if pref_target is None and orig_p is not None and oi < len(orig_p.outputs) and orig_p.outputs[oi] in roots_map:
                        pref_target = str(orig_p.outputs[oi])
                    out_nm_p = _fresh(f"proj{oi}", target_out=pref_target)
                    while len(cur_outs) <= oi:
                        cur_outs.append(None)
                    cur_outs[oi] = out_nm_p
                    p_nd.outputs = cur_outs
                    if prev_nm is not None and prev_nm != out_nm_p:
                        _rename_emitted_val(prev_nm, out_nm_p)
                ref_p = orig_values.get(target_out) if (target_out and target_out in orig_values) else (
                    orig_values.get(orig_p.outputs[oi]) if (orig_p is not None and oi < len(orig_p.outputs) and orig_p.outputs[oi] in orig_values) else _val_template(base_out)
                )
                p_sh = tuple(getattr(ref_p, "shape", (1, 64)) or (1, 64))
                p_dt = int(getattr(ref_p, "mg_dtype", nir.MG_DTYPE_BF16))
                _ensure_val(out_nm_p, p_sh, p_dt, ref_p)
                non_none_outs = tuple(str(o) for o in p_nd.outputs if o is not None)
                p_eff = getattr(p_nd, "effects", None)
                if p_eff is not None and is_dataclass(p_eff) and not isinstance(p_eff, type):
                    cleaned_w = tuple(dict.fromkeys((*(w for w in p_eff.writes if w != prev_nm), *non_none_outs)))
                    p_nd.effects = replace(p_eff, writes=cleaned_w)
                out_to_node_idx[out_nm_p] = ni
                memo[mkey_p] = out_nm_p
                return out_nm_p
            return base_out
        child_names = tuple(_emit(c) for c in expr.children)
        mkey = (expr.op, child_names, expr.payload)
        if mkey in memo:
            if target_out is None or memo[mkey] == target_out:
                return memo[mkey]
            if memo[mkey] not in emitted_roots.values():
                _rename_emitted_val(memo[mkey], target_out)
                return target_out

        orig_nd = _lookup_orig(expr, pd, target_out)
        base_num = getattr(orig_nd, "numerics", nir.NumericsContract.BOUNDED_ROUNDING)
        base_cert = getattr(orig_nd, "cert", None)
        base_eff = getattr(orig_nd, "effects", None)
        in0_nm = child_names[0] if child_names else None
        in0_v = _val_template(in0_nm)
        in0_sh = tuple(getattr(in0_v, "shape", (1, 64)) or (1, 64))
        in0_dt = int(getattr(in0_v, "mg_dtype", nir.MG_DTYPE_BF16))

        out_nm = _fresh(expr.op, target_out=target_out)
        if expr.op in (RewriteOp.REDUCESCATTER_SUM, RewriteOp.REDUCESCATTER, RewriteOp.ALLGATHER, RewriteOp.ALLREDUCE_SUM, RewriteOp.ALLREDUCE, RewriteOp.EP_DISPATCH, RewriteOp.ALLTOALL, RewriteOp.ALLTOALL_T, RewriteOp.BROADCAST, RewriteOp.AFFINE_SCAN_FWD, RewriteOp.AFFINE_SCAN_REV, RewriteOp.ONLINE_SOFTMAX_CP, RewriteOp.MATRIX_SCAN, RewriteOp.ONLINE_LSE, RewriteOp.WELFORD, RewriteOp.GUMBEL_MAX):
            ck_map = {
                RewriteOp.REDUCESCATTER_SUM: CollectiveAlgebra.REDUCE_SCATTER, RewriteOp.REDUCESCATTER: CollectiveAlgebra.REDUCE_SCATTER,
                RewriteOp.ALLGATHER: CollectiveAlgebra.ALL_GATHER, RewriteOp.ALLREDUCE_SUM: CollectiveAlgebra.ALL_REDUCE, RewriteOp.ALLREDUCE: CollectiveAlgebra.ALL_REDUCE,
                RewriteOp.EP_DISPATCH: CollectiveAlgebra.EP_DISPATCH, RewriteOp.ALLTOALL: CollectiveAlgebra.ALL_TO_ALL, RewriteOp.ALLTOALL_T: CollectiveAlgebra.ALLTOALL_T,
                RewriteOp.BROADCAST: CollectiveAlgebra.BROADCAST, RewriteOp.AFFINE_SCAN_FWD: CollectiveAlgebra.AFFINE_SCAN_FWD,
                RewriteOp.AFFINE_SCAN_REV: CollectiveAlgebra.AFFINE_SCAN_REV, RewriteOp.ONLINE_SOFTMAX_CP: CollectiveAlgebra.ONLINE_SOFTMAX,
                RewriteOp.MATRIX_SCAN: CollectiveAlgebra.MATRIX_SCAN, RewriteOp.ONLINE_LSE: CollectiveAlgebra.ONLINE_LSE,
                RewriteOp.WELFORD: CollectiveAlgebra.WELFORD, RewriteOp.GUMBEL_MAX: CollectiveAlgebra.GUMBEL_MAX,
            }
            ck = ck_map[expr.op]
            # Derive exact post-collective shape (shard rows on reduce_scatter, gather rows on all_gather)
            if target_out and target_out in orig_values:
                out_sh = tuple(orig_values[target_out].shape)
            elif ck == CollectiveAlgebra.REDUCE_SCATTER and eff_ws > 1 and len(in0_sh) >= 2 and in0_sh[0] >= eff_ws and (in0_sh[0] % eff_ws) == 0:
                out_sh = (in0_sh[0] // eff_ws, *in0_sh[1:])
            elif ck == CollectiveAlgebra.ALL_GATHER and eff_ws > 1 and len(in0_sh) >= 2:
                out_sh = (in0_sh[0] * eff_ws, *in0_sh[1:])
            else:
                out_sh = in0_sh
            _ensure_val(out_nm, out_sh, in0_dt, in0_v)
            tpl_tx = orig_nd if (orig_nd is not None and isinstance(orig_nd.op, TransferOp)) else orig_by_kind_op.get(TransferOp)
            gname = str(pd.get("group", (tpl_tx.attrs.group or "tp") if tpl_tx is not None else "tp"))
            mk = MonoidKind(pd.get("monoid_kind", ck.default_monoid))
            if ck.default_monoid is MonoidKind.OVERWRITE:
                mk = MonoidKind.OVERWRITE
            elif expr.op in (RewriteOp.ALLREDUCE_SUM, RewriteOp.REDUCESCATTER_SUM):
                mk = MonoidKind.SUM
            ceff = getattr(getattr(tpl_tx, "effects", None), "collective", None)
            ranks = tuple(getattr(ceff, "group_ranks", ()) or (tuple(range(eff_ws)) if eff_ws > 1 else ()))
            new_ceff = nir.CollectiveEffect(
                kind=ck.canonical,
                alg_class=int(getattr(ceff, "alg_class", ALG_C0_COMM) or ALG_C0_COMM),
                red_op=int(getattr(ceff, "red_op", 0) or 0),
                group_ranks=ranks,
                group_name=gname,
                payload_count=int(getattr(ceff, "payload_count", 1) or 1),
                sync_mode=str(getattr(ceff, "sync_mode", "event") or "event"),
            )
            eff_n = replace(
                _remap_effects(tpl_tx, tuple(child_names), (out_nm,)),
                collective=new_ceff,
            )
            tpl_tx_attrs = tpl_tx.attrs if tpl_tx is not None else NodeAnnotations()
            tpl_combine = getattr(getattr(tpl_tx, "op", None), "combine", None)
            if tpl_combine is None:
                tpl_combine = tpl_tx_attrs.combine_ir or tpl_tx_attrs.monoid_combine_ir
            tx_attrs = NodeAnnotations(
                node_id=f"eg_{expr.op}_{len(new_nodes)}", collective=True, collective_kind=ck,
                monoid_kind=mk, group=gname, world_size=eff_ws, tp_size=eff_ws,
                op_kind="ep_dispatch" if expr.op == RewriteOp.EP_DISPATCH else None,
                top_k=int(pd["top_k"]) if "top_k" in pd else None,
                wire_codec=pd.get("wire_codec"), wire_codec_expr=pd.get("wire_codec"),
                combine_ir=BUILTIN_COMBINE_IRS.get(mk, tpl_combine),
                global_k=tpl_tx_attrs.global_k,
                max_wire_kl=tpl_tx_attrs.max_wire_kl,
                root_rank=tpl_tx_attrs.root_rank,
                src_rank=tpl_tx_attrs.src_rank,
                dst_rank=tpl_tx_attrs.dst_rank,
                rank_row_counts=tpl_tx_attrs.rank_row_counts,
                monoid_combine_ir=tpl_tx_attrs.monoid_combine_ir,
                carrier_shapes=tpl_tx_attrs.carrier_shapes,
                wy_rank=tpl_tx_attrs.wy_rank,
                mat_k=tpl_tx_attrs.mat_k,
                carrier_vec_len=tpl_tx_attrs.carrier_vec_len,
                is_block_scalar_gain=tpl_tx_attrs.is_block_scalar_gain,
                scan_direction=tpl_tx_attrs.scan_direction,
                lse_base_e=tpl_tx_attrs.lse_base_e,
                scan_gain_mode=tpl_tx_attrs.scan_gain_mode,
                egraph_wire_hadamard_legal=tpl_tx_attrs.egraph_wire_hadamard_legal,
            )
            new_nodes.append(
                nir.IRNode(
                    kind=nir.MG_OP_EP_RDMA_DISPATCH if expr.op == RewriteOp.EP_DISPATCH else nir.MG_OP_ALLREDUCE,
                    mg_dtype=in0_dt,
                    inputs=list(child_names),
                    outputs=[out_nm],
                    u=[int(math.prod(out_sh)), 0, 0, 0, 0, 0, 0, 0],
                    attrs=tx_attrs,
                    effects=eff_n,
                    numerics=base_num,
                    cert=base_cert,
                    op=TransferOp(collective_kind=ck, combine=tpl_combine),
                )
            )
            if expr.op in (RewriteOp.REDUCESCATTER_SUM, RewriteOp.REDUCESCATTER):
                applied_rewrites.append("factor_ar_to_rs_ag")
        elif expr.op == RewriteOp.SOFTCAP:
            cap = float(pd.get("softcap", 30.0))
            _ensure_val(out_nm, in0_sh, in0_dt, in0_v)
            sc_expr = ScalarBinary(ScalarBinaryOp.MUL, ScalarConst(cap), ScalarUnary(ScalarUnaryOp.TANH, ScalarBinary(ScalarBinaryOp.DIV, ScalarVar("x"), ScalarConst(cap))))
            new_nodes.append(
                nir.IRNode(
                    kind=nir.MG_OP_ELEMENTWISE,
                    mg_dtype=in0_dt,
                    inputs=[child_names[0]],
                    outputs=[out_nm],
                    u=[nir.MG_EW_SOFTCAP, int(math.prod(in0_sh)), 0, 0, 0, 0, 0, 0],
                    attrs=NodeAnnotations(node_id=f"eg_softcap_{len(new_nodes)}", op_kind="softcap", softcap=cap),
                    effects=_remap_effects(orig_nd, (child_names[0],), (out_nm,)),
                    numerics=base_num,
                    cert=base_cert,
                    op=PointwiseOp(expr=sc_expr),
                )
            )
            applied_rewrites.append("commute_softcap")
        elif expr.op in (RewriteOp.QUANT, RewriteOp.QUANT_NVFP4):
            _ensure_val(out_nm, in0_sh, in0_dt, in0_v)
            q_codec = pd.get("codec_expr") or (ATOM_FP4_E2M1 if expr.op == RewriteOp.QUANT_NVFP4 else ATOM_INT8)
            new_nodes.append(
                nir.IRNode(
                    kind=nir.MG_OP_QUANT_MATERIALIZE,
                    mg_dtype=in0_dt,
                    inputs=[child_names[0]],
                    outputs=[out_nm],
                    u=[int(math.prod(in0_sh)), 0, 0, 0, 0, 0, 0, 0],
                    attrs=NodeAnnotations(node_id=f"eg_{expr.op}_{len(new_nodes)}", op_kind=expr.op, codec_expr=q_codec, bpe=float(pd.get("bpe", 4.5 if expr.op == RewriteOp.QUANT_NVFP4 else 8.0))),
                    effects=_remap_effects(orig_nd, (child_names[0],), (out_nm,)),
                    numerics=_merge_node_numerics(base_num, nir.NumericsContract.TRUTH_RELATIVE_REFINEMENT, nir),
                    cert=base_cert,
                    op=FrameCastOp(src_codomain=ExecCodomain.BF16, dst_codomain=ExecCodomain.FP4 if expr.op == RewriteOp.QUANT_NVFP4 else ExecCodomain.I8),
                )
            )
            applied_rewrites.append("commute_quant")
        elif expr.op == RewriteOp.INV_NORM:
            # Scalar per-row 1 / rms(x) of shape (*in0_sh[:-1], 1) in FP32
            inv_sh = (*in0_sh[:-1], 1) if len(in0_sh) >= 2 else (1,)
            _ensure_val(out_nm, inv_sh, nir.MG_DTYPE_F32, in0_v)
            tpl_norm = orig_by_kind_op.get(RowFoldOp)
            eps = float(tpl_norm.attrs.eps if tpl_norm is not None and tpl_norm.attrs.eps is not None else 1e-6)
            new_nodes.append(
                nir.IRNode(
                    kind=nir.MG_OP_RMS_NORM,
                    mg_dtype=nir.MG_DTYPE_F32,
                    inputs=[child_names[0]],
                    outputs=[out_nm],
                    u=[int(math.prod(in0_sh[:-1])) if len(in0_sh) >= 2 else 1, int(in0_sh[-1]), 0, 0, 0, 0, 0, 0],
                    attrs=NodeAnnotations(node_id=f"eg_inv_norm_{len(new_nodes)}", op_kind="inv_norm", eps=eps, scalar_norm_weight=True, inv_rms_only=True),
                    effects=_remap_effects(orig_nd, (child_names[0],), (out_nm,)),
                    numerics=base_num,
                    cert=base_cert,
                    op=RowFoldOp(combine=RMS_SQ_SUM_COMBINE_IR, has_affine_weight=False),
                )
            )
            applied_rewrites.append("commute_uniform_rmsnorm_factor")
        elif expr.op == RewriteOp.SCALE_FACTOR and len(child_names) == 2:
            # child_names[0] is scalar/row factor, child_names[1] is main tensor (e.g. contract(w, x))
            main_v = _val_template(child_names[1])
            main_sh = tuple(getattr(main_v, "shape", in0_sh) or in0_sh)
            main_dt = int(getattr(main_v, "mg_dtype", in0_dt))
            _ensure_val(out_nm, main_sh, main_dt, main_v)
            new_nodes.append(
                nir.IRNode(
                    kind=nir.MG_OP_ELEMENTWISE,
                    mg_dtype=main_dt,
                    inputs=[child_names[1], child_names[0]],
                    outputs=[out_nm],
                    u=[nir.MG_EW_MUL, int(math.prod(main_sh)), 0, 0, 0, 0, 0, 0],
                    attrs=NodeAnnotations(node_id=f"eg_scale_factor_{len(new_nodes)}", op_kind=expr.op, rewrite_op=expr.op, k_invariant=True),
                    effects=_remap_effects(orig_nd, (child_names[1], child_names[0]), (out_nm,)),
                    numerics=base_num,
                    cert=base_cert,
                    op=PointwiseOp(expr=ScalarBinary(ScalarBinaryOp.MUL, ScalarVar("x"), ScalarVar("y"))),
                )
            )
            applied_rewrites.append("commute_uniform_rmsnorm_factor")
        elif expr.op == RewriteOp.DOT_REL_ROPE and len(child_names) >= 2:
            q_v, k_v = _val_template(child_names[0]), _val_template(child_names[1])
            q_sh = tuple(getattr(q_v, "shape", in0_sh) or in0_sh)
            k_sh = tuple(getattr(k_v, "shape", in0_sh) or in0_sh)
            out_sh = tuple(orig_values[target_out].shape) if (target_out and target_out in orig_values) else (q_sh[0], k_sh[0])
            _ensure_val(out_nm, out_sh, in0_dt, q_v)
            m_d = int(q_sh[0]) if len(q_sh) >= 2 else 1
            n_d = int(k_sh[0]) if len(k_sh) >= 2 else 1
            k_d = int(q_sh[-1]) if q_sh else 64
            same_pos = bool(pd.get("same_pos", False))
            rel_angle_rad = pd.get("rel_angle_rad")
            rel_pos = pd.get("rel_pos")
            if rel_angle_rad is not None and float(rel_angle_rad) == 0.0:
                same_pos = True
            elif rel_pos is not None and int(rel_pos) == 0:
                same_pos = True
            q_eff = child_names[0]
            if not same_pos:
                # Exact SO(2) relative rotation: <R(theta_q) q, R(theta_k) k> == <R(theta_q - theta_k) q, k>
                q_rel_nm = _fresh(f"{child_names[0]}_rel_rope")
                _ensure_val(q_rel_nm, q_sh, in0_dt, q_v)
                rel_attrs = NodeAnnotations(
                    node_id=f"eg_rel_rope_{len(new_nodes)}",
                    op_kind="rope",
                    rope_relative=True,
                )
                if rel_angle_rad is not None:
                    rel_attrs = rel_attrs.updated(rope_angle_rad=float(rel_angle_rad))
                if rel_pos is not None:
                    rel_attrs = rel_attrs.updated(rope_pos=int(rel_pos))
                if "rope_base" in pd:
                    rel_attrs = rel_attrs.updated(rope_base=float(pd["rope_base"]))
                if "q_theta_id" in pd:
                    rel_attrs = rel_attrs.updated(q_theta_id=pd["q_theta_id"])
                if "k_theta_id" in pd:
                    rel_attrs = rel_attrs.updated(k_theta_id=pd["k_theta_id"])
                extra_rope_inps = list(child_names[2:])
                if "n_q_aux" in pd:
                    rel_attrs = rel_attrs.updated(n_q_aux=int(pd["n_q_aux"]))
                if "n_k_aux" in pd:
                    rel_attrs = rel_attrs.updated(n_k_aux=int(pd["n_k_aux"]))
                new_nodes.append(
                    nir.IRNode(
                        kind=nir.MG_OP_ELEMENTWISE,
                        mg_dtype=in0_dt,
                        inputs=[child_names[0], *extra_rope_inps],
                        outputs=[q_rel_nm],
                        u=[int(math.prod(q_sh)), 0, 0, 0, 0, 0, 0, 0],
                        attrs=rel_attrs,
                        effects=nir.EffectSpec(reads=(child_names[0], *extra_rope_inps), writes=(q_rel_nm,)),
                        numerics=base_num,
                        cert=base_cert,
                        op=FrameCastOp(is_rope=True, rope_inverse=False),
                    )
                )
                q_eff = q_rel_nm
            dot_attrs = NodeAnnotations(
                node_id=f"eg_dot_rel_rope_{len(new_nodes)}",
                op_kind=expr.op, rewrite_op=expr.op,
                relative_rope=True,
                is_qk_dot=True,
                same_pos_cancelled=same_pos,
            )
            if rel_angle_rad is not None:
                dot_attrs = dot_attrs.updated(rel_angle_rad=float(rel_angle_rad))
            if rel_pos is not None:
                dot_attrs = dot_attrs.updated(rel_pos=int(rel_pos))
            if "rope_base" in pd:
                dot_attrs = dot_attrs.updated(rope_base=float(pd["rope_base"]))
            new_nodes.append(
                nir.IRNode(
                    kind=nir.MG_OP_LINEAR,
                    mg_dtype=in0_dt,
                    inputs=[q_eff, child_names[1]],
                    outputs=[out_nm],
                    u=[m_d, n_d, k_d, 0, 0, 0, 0, 0],
                    attrs=dot_attrs,
                    effects=_remap_effects(orig_nd, (q_eff, child_names[1]), (out_nm,)),
                    numerics=base_num,
                    cert=base_cert,
                    op=ContractOp(),
                )
            )
            applied_rewrites.append("rope_so2_rel_dot_cancel")
        elif expr.op in (RewriteOp.REPLICATED_SUBGRAPH, RewriteOp.SHARDED_SUBGRAPH):
            out_sh = tuple(orig_values[target_out].shape) if (target_out and target_out in orig_values) else in0_sh
            _ensure_val(out_nm, out_sh, in0_dt, in0_v)
            new_nodes.append(
                nir.IRNode(
                    kind=getattr(orig_nd, "kind", nir.MG_OP_ELEMENTWISE),
                    mg_dtype=in0_dt,
                    inputs=list(child_names),
                    outputs=[out_nm],
                    u=list(getattr(orig_nd, "u", [int(math.prod(out_sh)), 0, 0, 0, 0, 0, 0, 0])),
                    attrs=(orig_nd.attrs if orig_nd is not None else NodeAnnotations()).updated(node_id=f"eg_{expr.op}_{len(new_nodes)}", op_kind=expr.op, rewrite_op=expr.op, replicated=expr.op == RewriteOp.REPLICATED_SUBGRAPH, state_bytes=float(pd.get("state_bytes", _shape_nbytes(out_sh, in0_dt))), compute_us=float(pd.get("compute_us", 0.0))),
                    effects=_remap_effects(orig_nd, tuple(child_names), (out_nm,)),
                    numerics=base_num,
                    cert=base_cert,
                    op=getattr(orig_nd, "op", PointwiseOp(expr=ScalarVar("x"))),
                )
            )
            applied_rewrites.append(f"cut_vs_replicate:{expr.op}")
        elif expr.op == RewriteOp.CONTRACT and len(child_names) >= 2:
            # EGraph stores (weight, activation, *extra); MeshIR ContractOp takes (activation, weight, *extra).
            ir_inps: list[str | None] = [child_names[1], child_names[0], *child_names[2:]]
            if orig_nd is not None and isinstance(orig_nd.op, ContractOp):
                cloned = _clone_ir_node(orig_nd, nir)
                cloned.inputs = list(ir_inps)
                cloned.outputs = [out_nm]
                cloned.effects = _remap_effects(orig_nd, tuple(x for x in ir_inps if x is not None), (out_nm,))
                ref_o = orig_values.get(orig_nd.outputs[0]) if (orig_nd.outputs and orig_nd.outputs[0]) else in0_v
                out_sh = tuple(getattr(ref_o, "shape", in0_sh) or in0_sh)
                out_dt = int(getattr(ref_o, "mg_dtype", in0_dt))
                _ensure_val(out_nm, out_sh, out_dt, ref_o)
                new_nodes.append(cloned)
            else:
                x_v, w_v = _val_template(child_names[1]), _val_template(child_names[0])
                x_sh = tuple(getattr(x_v, "shape", (1, 64)) or (1, 64))
                w_sh = tuple(getattr(w_v, "shape", (64, 64)) or (64, 64))
                out_sh = (*x_sh[:-1], w_sh[0])
                _ensure_val(out_nm, out_sh, in0_dt, x_v)
                new_nodes.append(
                    nir.IRNode(
                        kind=nir.MG_OP_LINEAR,
                        mg_dtype=in0_dt,
                        inputs=ir_inps,
                        outputs=[out_nm],
                        u=[int(math.prod(x_sh[:-1])) if len(x_sh) >= 2 else 1, int(w_sh[0]), int(x_sh[-1]), 0, 0, 0, 0, 0],
                        attrs=NodeAnnotations(node_id=f"eg_contract_{len(new_nodes)}"),
                        effects=_remap_effects(orig_nd, tuple(x for x in ir_inps if x is not None), (out_nm,)),
                        numerics=base_num,
                        cert=base_cert,
                        op=ContractOp(),
                    )
                )
        elif expr.op in (RewriteOp.FWHT64, RewriteOp.IFWHT64, RewriteOp.ROPE, RewriteOp.ROPE_INV, RewriteOp.DIAG_GAUGE, RewriteOp.DIAG_GAUGE_INV) and len(child_names) >= 1:
            _ensure_val(out_nm, in0_sh, in0_dt, in0_v, is_had=(expr.op == RewriteOp.FWHT64))
            if expr.op in (RewriteOp.ROPE, RewriteOp.ROPE_INV):
                fc_op = FrameCastOp(is_rope=True, rope_inverse=(expr.op == RewriteOp.ROPE_INV))
            elif expr.op in (RewriteOp.FWHT64, RewriteOp.IFWHT64):
                fc_op = FrameCastOp(src_basis="identity" if expr.op == RewriteOp.FWHT64 else "fwht64", dst_basis="fwht64" if expr.op == RewriteOp.FWHT64 else "identity")
            else:
                fc_op = FrameCastOp(src_gauge="unit", dst_gauge=str(pd.get("scale_id", "diag")))
            new_nodes.append(
                nir.IRNode(
                    kind=getattr(orig_nd, "kind", nir.MG_OP_ELEMENTWISE),
                    mg_dtype=in0_dt,
                    inputs=list(child_names),
                    outputs=[out_nm],
                    u=[int(math.prod(in0_sh)), 0, 0, 0, 0, 0, 0, 0],
                    attrs=NodeAnnotations(node_id=f"eg_{expr.op}_{len(new_nodes)}", **({k: v for k, v in pd.items()})),
                    effects=_remap_effects(orig_nd, tuple(child_names), (out_nm,)),
                    numerics=base_num,
                    cert=base_cert,
                    op=fc_op,
                )
            )
        elif expr.op == RewriteOp.ADD and len(child_names) == 2:
            _ensure_val(out_nm, in0_sh, in0_dt, in0_v)
            new_nodes.append(
                nir.IRNode(
                    kind=nir.MG_OP_ELEMENTWISE,
                    mg_dtype=in0_dt,
                    inputs=[child_names[0], child_names[1]],
                    outputs=[out_nm],
                    u=[nir.MG_EW_ADD, int(math.prod(in0_sh)), 0, 0, 0, 0, 0, 0],
                    attrs=(orig_nd.attrs if orig_nd is not None else NodeAnnotations()).updated(node_id=f"eg_add_{len(new_nodes)}", op_kind="add"),
                    effects=_remap_effects(orig_nd, (child_names[0], child_names[1]), (out_nm,)),
                    numerics=base_num,
                    cert=base_cert,
                    op=PointwiseOp(expr=ScalarBinary(ScalarBinaryOp.ADD, ScalarVar("x"), ScalarVar("y"))),
                )
            )
        elif orig_nd is not None:
            cloned = _clone_ir_node(orig_nd, nir)
            cloned.inputs = list(child_names) + list(cloned.inputs[len(child_names):])
            cloned.outputs = [out_nm] + list(cloned.outputs[1:])
            cloned.effects = _remap_effects(orig_nd, tuple(x for x in cloned.inputs if x is not None), tuple(x for x in cloned.outputs if x is not None))
            ref_o = orig_values.get(orig_nd.outputs[0]) if (orig_nd.outputs and orig_nd.outputs[0]) else in0_v
            _ensure_val(out_nm, tuple(getattr(ref_o, "shape", in0_sh) or in0_sh), int(getattr(ref_o, "mg_dtype", in0_dt)), ref_o)
            new_nodes.append(cloned)
        else:
            _ensure_val(out_nm, in0_sh, in0_dt, in0_v)
            new_nodes.append(
                nir.IRNode(
                    kind=nir.MG_OP_ELEMENTWISE,
                    mg_dtype=in0_dt,
                    inputs=list(child_names),
                    outputs=[out_nm],
                    u=[int(math.prod(in0_sh)), 0, 0, 0, 0, 0, 0, 0],
                    attrs=NodeAnnotations(node_id=f"eg_{expr.op}_{len(new_nodes)}", op_kind=expr.op, **pd),
                    effects=nir.EffectSpec(reads=tuple(child_names), writes=(out_nm,)),
                    numerics=base_num,
                    cert=base_cert,
                    op=PointwiseOp(expr=ScalarVar("x")),
                )
            )

        if new_nodes:
            out_to_node_idx[out_nm] = len(new_nodes) - 1
        memo[mkey] = out_nm
        return out_nm

    ordered_roots = sorted(roots_map.items(), key=lambda kv: (1 if kv[1].op == RewriteOp.PROJ else 0))
    for r_nm, r_expr in ordered_roots:
        emitted_roots[r_nm] = _emit(r_expr, target_out=r_nm)

    live_vals = {nm for nd in new_nodes for nm in (*(getattr(nd, "inputs", ()) or ()), *(getattr(nd, "outputs", ()) or ())) if nm is not None} | set(emitted_roots.values())
    pruned_values = {k: v for k, v in new_values.items() if k in live_vals or bool(getattr(v, "is_persistent", False))}

    err_cert = certificate_for_witnesses(witnesses)
    if ledger is not None and hasattr(ledger, "with_property"):
        ledger = ledger.with_property(
            "egraph_extracted_rewrites",
            "graph",
            tuple(dict.fromkeys(applied_rewrites)),
            producer="bisim_rewrites.extracted_expr_to_mesh_ir",
            consumer_scope=SCOPE_VERIFICATION,
            allow_refine=True,
        )
        ledger = ledger.with_property(
            "egraph_error_certificate",
            "graph",
            err_cert,
            producer="bisim_rewrites.extracted_expr_to_mesh_ir",
            consumer_scope=SCOPE_VERIFICATION,
            allow_refine=True,
        )

    orig_meta["egraph_extracted_rewrites"] = list(dict.fromkeys(applied_rewrites))
    orig_meta["egraph_error_certificate"] = {"kl_divergence": err_cert.kl_divergence, "rel_rmse_bound": err_cert.rel_rmse_bound, "witness_tier": err_cert.witness_tier.value, "sources": [s if isinstance(s, str) else (s[0], s[1].label()) for s in err_cert.sources]}
    orig_pass_log.append(f"extracted_expr_to_mesh_ir(nodes={len(new_nodes)},rewrites={len(applied_rewrites)})")
    return template_graph.derive(
        nodes=new_nodes,
        values=pruned_values,
        pass_log=orig_pass_log,
        metadata=orig_meta,
        solver_ledger=ledger,
        pass_name="extracted_expr_to_mesh_ir",
    )


def _has_non_cancellable_effects(nd: Any) -> bool:
    eff = getattr(nd, "effects", None)
    if eff is None: return False
    if str(getattr(eff, "fence_scope", "NONE") or "NONE").strip().upper() not in ("", "NONE") or bool(getattr(eff, "mutates", ())) or getattr(eff, "collective", None) is not None or str(getattr(eff, "engine", "default") or "default").strip().lower() not in ("", "default"): return True
    outs = {o for o in (getattr(nd, "outputs", ()) or ()) if o is not None}
    return any(w and w not in outs for w in (getattr(eff, "writes", ()) or ()))


def _clone_ir_node(nd: Any, nir: Any) -> Any:
    if isinstance(nd, nir.IRNode):
        return nd.clone()
    if is_dataclass(nd) and not isinstance(nd, type):
        kw: dict[str, Any] = {k: fn(v) for k, fn in (("inputs", list), ("outputs", list), ("attrs", NodeAnnotations.ingest)) if isinstance(v := getattr(nd, k, None), (list, dict))}
        if (eff := getattr(nd, "effects", None)) is not None and is_dataclass(eff) and not isinstance(eff, type): kw["effects"] = replace(eff)
        return replace(nd, **kw)
    return nd


def _resolve_chain(repl: Mapping[str, str], nm: str) -> str:
    cur, seen = nm, set()
    while cur in repl and cur not in seen: seen.add(cur); cur = repl[cur]
    return cur


def _remap_dead_ledger_keys(ledger: Any, dead_to_live: Mapping[str, str], *, reason: str) -> Any:
    if ledger is None or not dead_to_live or not (hasattr(ledger, "items") and hasattr(ledger, "remap_target")): return ledger
    cur = ledger
    for old_k, new_k in dead_to_live.items():
        if not old_k or not new_k or old_k == new_k: continue
        for d in [dom for (dom, tid), _ in cur.items() if tid == old_k]:
            if (ex := cur.get_property(d, new_k)) is not None:
                cur = cur.with_property(d, new_k, ex.value, producer=ex.producer, consumer_scope=ex.consumer_scope, derived_from=tuple(dict.fromkeys((*ex.derived_from, (d, old_k)))), supersedes=tuple(dict.fromkeys((*ex.supersedes, (d, old_k)))), allow_refine=True)
            else:
                cur = cur.remap_target(old_k, new_k, reason=reason, domains=frozenset({d}))
    return cur


def canonicalize_graph_via_egraph(
    ir_graph: Any,
    *,
    node: NodeArch | None = None,
    fabric: Any = None,
    transport_profile: TransportProfile | None = None,
    dma_caps: DmaDriverCaps | None = None,
    cost_model: FabricCodecCostModel | None = None,
) -> EGraphCanonicalizationReport:
    from . import numerics_ir as nir
    nodes = [_clone_ir_node(nd, nir) for nd in (getattr(ir_graph, "nodes", ()) or ())]
    raw_values = getattr(ir_graph, "values", None)
    values_d: dict[str, Any] = {k: (replace(v) if (is_dataclass(v) and not isinstance(v, type)) else v) for k, v in raw_values.items()} if isinstance(raw_values, Mapping) else {}
    meta_d, pass_log, ledger = dict(getattr(ir_graph, "metadata", None) or {}), list(getattr(ir_graph, "pass_log", ()) or ()), getattr(ir_graph, "solver_ledger", None)
    cancelled: list[tuple[str, str]] = []
    dead: set[str] = set()
    edge_repl: dict[str, str] = {}
    n_rem = n_rew = 0
    changed = True
    # Global whole-graph EGraph ingestion + saturation: proves multi-hop ortho/gauge/factor
    # equivalences in one shared e-graph instead of throwaway 3-node toy e-graphs.
    while changed:
        changed = False
        eg_pass, val_eids, _node_eids = mesh_ir_to_egraph(nodes)
        eg_pass.saturate_weak_bisim(max_iters=4)
        prod = {nm: i for i, nd in enumerate(nodes) for nm in (getattr(nd, "outputs", ()) or ()) if nm is not None}
        uses: dict[str, int] = {}
        for nd in nodes:
            for nm in getattr(nd, "inputs", ()) or ():
                if nm is not None: uses[nm] = uses.get(nm, 0) + 1
        for ib, nd_b in enumerate(nodes):
            sb, inb, outb = _extract_repr_convert_spec(nd_b), getattr(nd_b, "inputs", ()) or (), getattr(nd_b, "outputs", ()) or ()
            if sb is None or not inb or not outb or inb[0] is None or outb[0] is None: continue
            ia = prod.get(inb[0])
            if ia is None or ia == ib or any(v in values_d and bool(getattr(values_d[v], "is_persistent", False)) for v in (outb[0],)) or _has_non_cancellable_effects(nd_b): continue
            mid_single_use = (uses.get(inb[0], 0) == 1) and not (inb[0] in values_d and bool(getattr(values_d[inb[0]], "is_persistent", False))) and not _has_non_cancellable_effects(nodes[ia])
            sa, ina = _extract_repr_convert_spec(nodes[ia]), getattr(nodes[ia], "inputs", ()) or ()
            if sa is None or not ina or ina[0] is None: continue
            src_nm, mid_nm, dst_nm = ina[0], inb[0], outb[0]
            if not (sa[2] == sa[3] == sb[2] == sb[3] and sa[4] == sa[5] == sb[4] == sb[5]):
                continue
            if src_nm not in val_eids or dst_nm not in val_eids or eg_pass.find(val_eids[dst_nm]) != eg_pass.find(val_eids[src_nm]):
                continue
            drop_idxs = {ia, ib} if mid_single_use else {ib}
            for ic, nd_c in enumerate(nodes):
                if ic not in drop_idxs:
                    ci = getattr(nd_c, "inputs", None)
                    if isinstance(ci, list): ci[:] = [src_nm if nm == dst_nm else nm for nm in ci]
                    elif isinstance(ci, tuple) and dst_nm in ci: nd_c.inputs = tuple(src_nm if nm == dst_nm else nm for nm in ci)
                    ceff = getattr(nd_c, "effects", None)
                    if ceff is not None and is_dataclass(ceff) and not isinstance(ceff, type):
                        rwm = tuple(getattr(ceff, k, ()) or () for k in ("reads", "writes", "mutates"))
                        if any(dst_nm in s for s in rwm): nd_c.effects = replace(ceff, reads=tuple(src_nm if nm == dst_nm else nm for nm in rwm[0]), writes=tuple(src_nm if nm == dst_nm else nm for nm in rwm[1]), mutates=tuple(src_nm if nm == dst_nm else nm for nm in rwm[2]))
            for vk, vv in list(values_d.items()):
                if getattr(vv, "alias_of", None) == dst_nm:
                    if is_dataclass(vv) and not isinstance(vv, type): values_d[vk] = replace(vv, alias_of=src_nm)
                    else: vv.alias_of = src_nm
            edge_repl[dst_nm] = src_nm
            if mid_single_use:
                edge_repl[mid_nm] = src_nm
                dead.add(mid_nm)
            dead.add(dst_nm)
            cancelled.append((_ir_node_id(nodes[ia], ia), _ir_node_id(nd_b, ib)))
            nodes = [nd for i, nd in enumerate(nodes) if i not in drop_idxs]
            n_rem, n_rew, changed = n_rem + len(drop_idxs), n_rew + 1, True; break
    if n_rem > 0 and dead:
        live = {nm for nd in nodes for nm in (*(getattr(nd, "inputs", ()) or ()), *(getattr(nd, "outputs", ()) or ())) if nm is not None}
        dead_to_live = {dv: _resolve_chain(edge_repl, dv) for dv in (dead - live)}
        for dv in dead_to_live: values_d.pop(dv, None)
        if isinstance(raw_cer := meta_d.get("coded_edge_reps"), Mapping):
            cer = dict(raw_cer)
            for dv, tgt in dead_to_live.items():
                if dv in cer: cer.setdefault(tgt, cer.pop(dv))
            meta_d["coded_edge_reps"] = cer
        ledger = _remap_dead_ledger_keys(ledger, dead_to_live, reason="egraph_cancel_ortho_pair")
    # Saturate & extract the canonicalized whole-graph EGraph once with FabricCodecCostModel (when hardware context is available)
    mid_graph = ir_graph.derive(nodes=nodes, values=values_d, pass_log=pass_log, metadata=meta_d, solver_ledger=ledger, pass_name="canonicalize_graph_via_egraph.pre_extract") if hasattr(ir_graph, "derive") else None
    eg_final, final_val_eids, final_node_eids = mesh_ir_to_egraph(mid_graph if mid_graph is not None else nodes)
    eg_final.saturate_weak_bisim(max_iters=4)
    eff_cm = cost_model
    if eff_cm is None and (node is not None or fabric is not None or transport_profile is not None or dma_caps is not None):
        eff_cm = FabricCodecCostModel(fabric=fabric, node_arch=node, transport_profile=transport_profile, dma_caps=dma_caps)
    all_consumed = {nm for nd in nodes for nm in (getattr(nd, "inputs", ()) or ()) if nm is not None}
    root_vals = [nm for nd in nodes for nm in (getattr(nd, "outputs", ()) or ()) if nm is not None and nm not in all_consumed]
    extracted_roots: list[tuple[str, str, float]] = []
    extracted_trees: dict[str, ExtractedExpr] = {}
    all_witnesses: list[EquivalenceWitness] = []
    seen_w: set[EquivalenceWitness] = set()
    shared_best = eg_final._solve_best_with_model(eff_cm) if eff_cm is not None else None
    shared_memo: dict[int, ExtractedExpr] = {}
    for rnm in root_vals:
        if rnm in final_val_eids:
            if eff_cm is not None:
                rcost, rtree, rws = eg_final.extract_with_model(
                    final_val_eids[rnm], eff_cm, _best=shared_best, _memo=shared_memo,
                )
                extracted_roots.append((rnm, rtree.op, float(rcost)))
                extracted_trees[rnm] = rtree
                for w in rws:
                    if w not in seen_w:
                        seen_w.add(w); all_witnesses.append(w)
            else:
                rcost, rnd = eg_final.extract(final_val_eids[rnm])
                extracted_roots.append((rnm, rnd.op, float(rcost)))
                for w in eg_final.witnesses:
                    if w not in seen_w:
                        seen_w.add(w); all_witnesses.append(w)

    # Lower extracted global rewrites end-to-end when the extracted tree strictly rewrites a global pattern
    _GLOBAL_REWRITE_OPS = frozenset({RewriteOp.REDUCESCATTER_SUM, RewriteOp.DOT_REL_ROPE, RewriteOp.REPLICATED_SUBGRAPH, RewriteOp.SCALE_FACTOR})
    def _has_global_rewrite(t: ExtractedExpr, seen: set[int]) -> bool:
        stack = [t]
        while stack:
            cur = stack.pop()
            cid = id(cur)
            if cid in seen:
                continue
            seen.add(cid)
            if cur.op in _GLOBAL_REWRITE_OPS:
                return True
            if cur.op in (RewriteOp.ALLGATHER, RewriteOp.EP_DISPATCH) and any(c.op in (RewriteOp.SOFTCAP, RewriteOp.QUANT, RewriteOp.QUANT_NVFP4) for c in cur.children):
                return True
            stack.extend(cur.children)
        return False

    _global_seen: set[int] = set()
    if mid_graph is not None and extracted_trees and any(_has_global_rewrite(t, _global_seen) for t in extracted_trees.values()):
        orig_ops_set = {_rewrite_kind(nd) for nd in nodes}
        # Only materialize lowering when the extracted tree actually differs structurally from the input graph
        if any(
            (t.contains_op(RewriteOp.DOT_REL_ROPE) and RewriteOp.DOT_REL_ROPE not in orig_ops_set)
            or (t.contains_op(RewriteOp.REPLICATED_SUBGRAPH) and RewriteOp.REPLICATED_SUBGRAPH not in orig_ops_set)
            or (t.contains_op(RewriteOp.SCALE_FACTOR) and RewriteOp.SCALE_FACTOR not in orig_ops_set)
            or (t.contains_op(RewriteOp.REDUCESCATTER_SUM) and not any(isinstance(nd.op, TransferOp) and nd.op.collective_kind.canonical is CollectiveAlgebra.REDUCESCATTER for nd in nodes))
            or (t.op in (RewriteOp.ALLGATHER, RewriteOp.EP_DISPATCH) and any(c.op in (RewriteOp.SOFTCAP, RewriteOp.QUANT, RewriteOp.QUANT_NVFP4) for c in t.children))
            for t in extracted_trees.values()
        ):
            lowered_g = extracted_expr_to_mesh_ir(
                extracted_trees, mid_graph, witnesses=tuple(all_witnesses), node_map=final_node_eids,
            )
            nodes = list(lowered_g.nodes)
            values_d = dict(lowered_g.values)
            meta_d = dict(lowered_g.metadata)
            pass_log = list(lowered_g.pass_log)
            ledger = lowered_g.solver_ledger
            n_rew += max(1, len(meta_d.get("egraph_extracted_rewrites") or ()))

    nids, shared_g, comm_dec = [_ir_node_id(nd, i) for i, nd in enumerate(nodes)], [], []
    node_ops = [nd.op for nd in nodes]
    for i, nd in enumerate(nodes):
        ad, outs, op = nd.attrs, getattr(nd, "outputs", ()) or (), node_ops[i]
        if isinstance(op, RowFoldOp) and op.is_norm and outs and outs[0] is not None:
            cons_pairs = [(ci, nids[ci]) for ci, cn in enumerate(nodes) if ci != i and outs[0] in (getattr(cn, "inputs", ()) or ()) and isinstance(node_ops[ci], ContractOp)]
            cons = [cid_s for _, cid_s in cons_pairs]
            if len(cons) >= 2:
                shared_g.append((nids[i], tuple(cons))); n_rew += 1
                if isinstance(nd.attrs, NodeAnnotations): nd.attrs = nd.attrs.updated(egraph_shared_gauge_group=tuple(cons))
            # Query actual saturated consumer contract e-classes for scale_factor commutation
            comm_cons = tuple(
                cid_s for ci, cid_s in cons_pairs
                if ci in final_node_eids and any(en.op == RewriteOp.SCALE_FACTOR for en in eg_final._cls(final_node_eids[ci]))
            )
            if comm_cons and isinstance(nd.attrs, NodeAnnotations):
                nd.attrs = nd.attrs.updated(egraph_uniform_factor_commutable=comm_cons)
        if isinstance(op, TransferOp):
            ck = _COLL_KIND_ALIASES[op.collective_kind]
            mk = op.reduction((ad.monoid_kind if ad.monoid_kind is not None else ad.monoid))
            stays = ck in (CollectiveAlgebra.ALL_GATHER, CollectiveAlgebra.ALL_TO_ALL, CollectiveAlgebra.P2P) or _fold_monoid_is_fwht_homomorphic(ENode(RewriteOp.FOLD_MONOID, (), (("monoid_kind", mk),)))[0]
            if isinstance(nd.attrs, NodeAnnotations): nd.attrs = nd.attrs.updated(egraph_wire_hadamard_legal=stays)
            comm_dec.append((nids[i], stays, f"{ck}_hadamard_homomorphic({mk})" if stays else f"{ck}_non_homomorphic_monoid:{mk}")); n_rew += int(stays)
    summary_rep = EGraphCanonicalizationReport(tuple(cancelled), tuple(shared_g), tuple(comm_dec), n_rem, n_rew, extracted_root_ops=tuple(extracted_roots), witnesses=tuple(all_witnesses))
    meta_d["egraph_canonicalization"] = summary_rep.to_summary_dict()
    if n_rew > 0: pass_log.append(f"egraph_canonicalize(ortho_pairs={len(cancelled)},shared_norms={len(shared_g)},wire_had={sum(1 for _, s, _ in comm_dec if s)})")
    derived = ir_graph.derive(nodes=nodes, values=values_d, pass_log=pass_log, metadata=meta_d, solver_ledger=ledger, pass_name="canonicalize_graph_via_egraph") if hasattr(ir_graph, "derive") else None
    return EGraphCanonicalizationReport(tuple(cancelled), tuple(shared_g), tuple(comm_dec), n_rem, n_rew, graph=derived, extracted_root_ops=tuple(extracted_roots), witnesses=tuple(all_witnesses))


def _is_fusible_contract_node(nd: Any) -> bool:
    op = nd.op
    return isinstance(op, ContractOp) and not op.is_dual and not op.is_grouped


def _extract_fusible_unary_pointwise(nd: Any) -> tuple[str, ScalarExpr] | None:
    eff = getattr(nd, "effects", None)
    if eff is not None and (eff.mutates or eff.collective is not None or str(getattr(eff, "fence_scope", "NONE") or "NONE").strip().upper() not in ("", "NONE")): return None
    if len([x for x in (getattr(nd, "inputs", ()) or ()) if x is not None]) != 1 or len([x for x in (getattr(nd, "outputs", ()) or ()) if x is not None]) != 1: return None
    op = nd.op
    if not isinstance(op, PointwiseOp) or not op.is_fusible_unary_epilogue: return None
    return (op.kind, op.expr)


def _contract_base_epilogue_expr(attrs: NodeAnnotations) -> ScalarExpr:
    if isinstance(ex := attrs.epilogue_expr, (ScalarConst, ScalarVar, ScalarUnary, ScalarBinary)):
        return ex
    cur: ScalarExpr = ScalarVar("x")
    sc = float((attrs.alpha if attrs.alpha is not None else attrs.scale if attrs.scale is not None else 1.0) or 1.0)
    if sc != 1.0:
        cur = ScalarBinary(ScalarBinaryOp.MUL, ScalarConst(sc), cur)
    cap = float((attrs.softcap if attrs.softcap is not None else 0.0) or 0.0)
    if cap != 0.0:
        cur = ScalarBinary(ScalarBinaryOp.MUL, ScalarConst(cap), ScalarUnary(ScalarUnaryOp.TANH, ScalarBinary(ScalarBinaryOp.DIV, cur, ScalarConst(cap))))
    act = attrs.act if attrs.act is not None else attrs.act_kind
    if act in (ActivationKind.SILU, ActivationKind.GELU, ActivationKind.RELU, ActivationKind.TANH):
        cur = ScalarUnary(ScalarUnaryOp(act), cur)
    return cur


def _classify_simple_epilogue(expr: ScalarExpr) -> tuple[str, float, float] | None:
    if (act := scalar_expr_unary_activation(expr)) is not None:
        return (act, 0.0, 1.0)
    if isinstance(expr, ScalarBinary) and expr.op == ScalarBinaryOp.MUL:
        if isinstance(expr.a, ScalarConst) and expr.b == ScalarVar("x"):
            return ("", 0.0, float(expr.a.value))
        if isinstance(expr.b, ScalarConst) and expr.a == ScalarVar("x"):
            return ("", 0.0, float(expr.b.value))
        if isinstance(expr.a, ScalarConst) and isinstance(expr.b, ScalarUnary) and expr.b.op == ScalarUnaryOp.TANH:
            inner = expr.b.x
            if isinstance(inner, ScalarBinary) and inner.op == ScalarBinaryOp.DIV and inner.a == ScalarVar("x") and isinstance(inner.b, ScalarConst) and abs(float(inner.b.value) - float(expr.a.value)) < 1e-6:
                return ("", float(expr.a.value), 1.0)
    return None


def fuse_epilogue_and_transfer_ops(ir_graph: Any, *, node: NodeArch | None = None, output_names: Sequence[str] | None = None) -> Any:
    """Absorb single-use unary pointwise ops into producer contraction epilogues."""
    from . import numerics_ir as nir
    from .contract_ir import MixedTensorDomain, TensorAtom, TensorContract
    from .tile_monoid_ir import TileMonoidProgram

    raw_nodes = list(getattr(ir_graph, "nodes", ()) or ())
    if not raw_nodes: return ir_graph
    num_rank = {nir.NumericsContract.BIT_EXACT: 0, nir.NumericsContract.BOUNDED_ROUNDING: 1, nir.NumericsContract.TRUTH_RELATIVE_REFINEMENT: 2, nir.NumericsContract.APPROX_VARIANT: 3}
    nodes = [_clone_ir_node(nd, nir) for nd in raw_nodes]
    values = {k: replace(v) for k, v in (getattr(ir_graph, "values", {}) or {}).items()}
    meta, ledger = dict(getattr(ir_graph, "metadata", {}) or {}), getattr(ir_graph, "solver_ledger", None)
    explicit_outs: set[str] = {str(nm) for nm in (output_names or ())}
    if isinstance(mo := meta.get("output_names"), (list, tuple, set, frozenset)): explicit_outs.update(str(nm) for nm in mo)
    explicit_outs.update(nm for nd in nodes if nd.attrs.is_graph_output for nm in nd.inputs if nm is not None)
    n_ep_fused, dead_vals, dead_to_live_ep, changed = 0, set(), {}, True
    while changed:
        changed = False
        uses: dict[str, list[int]] = {}
        for idx, nd in enumerate(nodes):
            for inp in nd.inputs:
                if inp is not None: uses.setdefault(inp, []).append(idx)
        for pi, p_nd in enumerate(nodes):
            if not _is_fusible_contract_node(p_nd): continue
            p_outs = [o for o in p_nd.outputs if o is not None]
            if len(p_outs) != 1 or (p_out := p_outs[0]) in explicit_outs or (p_out in values and bool(getattr(values[p_out], "is_persistent", False))): continue
            cons = uses.get(p_out, [])
            if len(cons) != 1 or cons[0] == pi or (pw_info := _extract_fusible_unary_pointwise(c_nd := nodes[ci := cons[0]])) is None: continue
            pw_op, pw_expr = pw_info
            base_expr = _contract_base_epilogue_expr(p_nd.attrs)
            fvars = scalar_expr_vars(pw_expr)
            composed = scalar_expr_subst(pw_expr, next(iter(fvars)), base_expr) if fvars else pw_expr
            c_out = next(o for o in c_nd.outputs if o is not None)
            ep_list = [str(e).strip().lower() for e in ((p_nd.attrs.epilogue_ops if p_nd.attrs.epilogue_ops is not None else ()) if isinstance(p_nd.attrs.epilogue_ops, (list, tuple)) else ()) if str(e).strip()]
            if pw_op not in ep_list: ep_list.append(pw_op)
            p_nd.attrs = p_nd.attrs.updated(epilogue_ops=tuple(ep_list))
            simple = _classify_simple_epilogue(composed)
            if simple is not None:
                s_act, s_cap, s_sc = simple
                p_nd.attrs = p_nd.attrs.updated(epilogue_expr=None)
                p_nd.attrs = p_nd.attrs.updated(act=s_act, act_kind=s_act)
                p_nd.attrs = p_nd.attrs.updated(softcap=float(s_cap))
                p_nd.attrs = p_nd.attrs.updated(alpha=float(s_sc), scale=float(s_sc))
            else:
                p_nd.attrs = p_nd.attrs.updated(epilogue_expr=composed)
                p_nd.attrs = p_nd.attrs.updated(act="", act_kind="")
                p_nd.attrs = p_nd.attrs.updated(softcap=0.0)
                p_nd.attrs = p_nd.attrs.updated(alpha=1.0, scale=1.0)
            if (c_rep := c_nd.attrs.coded_out_rep) is not None: p_nd.attrs = p_nd.attrs.updated(coded_out_rep=c_rep)
            if c_nd.attrs.unfolded_diag: p_nd.attrs = p_nd.attrs.updated(unfolded_diag=True)
            p_eff, c_eff = p_nd.effects, c_nd.effects
            p_nd.effects = replace(p_eff, reads=tuple(dict.fromkeys((*p_eff.reads, *(r for r in c_eff.reads if r != p_out)))), writes=tuple(dict.fromkeys((*(c_out if w == p_out else w for w in p_eff.writes), *c_eff.writes))), mutates=tuple(dict.fromkeys((*p_eff.mutates, *c_eff.mutates))), fence_scope=p_eff.fence_scope if str(p_eff.fence_scope or "NONE").strip().upper() not in ("", "NONE") else c_eff.fence_scope, collective=p_eff.collective if p_eff.collective is not None else c_eff.collective, engine=p_eff.engine if str(p_eff.engine or "default").strip().lower() not in ("", "default") else c_eff.engine)
            if num_rank.get(c_nd.numerics, 0) > num_rank.get(p_nd.numerics, 0): p_nd.numerics = c_nd.numerics
            if c_nd.cert is not None:
                p_nd.cert = c_nd.cert if p_nd.cert is None else replace(p_nd.cert, witnesses=tuple(dict.fromkeys((*p_nd.cert.witnesses, *c_nd.cert.witnesses))), uniform_barrier_ok=bool(p_nd.cert.uniform_barrier_ok and c_nd.cert.uniform_barrier_ok), p2p_sync_cert=p_nd.cert.p2p_sync_cert or c_nd.cert.p2p_sync_cert, alignment_ok=bool(p_nd.cert.alignment_ok and c_nd.cert.alignment_ok), workspace_scope_id=p_nd.cert.workspace_scope_id or c_nd.cert.workspace_scope_id)
            eff_ep_expr = p_nd.attrs.epilogue_expr
            if isinstance(ec := p_nd.attrs.contract, TensorContract):
                p_nd.attrs = p_nd.attrs.updated(contract=replace(ec, epilogue=replace(ec.epilogue, act=p_nd.attrs.act if p_nd.attrs.act is not None else ec.epilogue.act, softcap=float((p_nd.attrs.softcap if p_nd.attrs.softcap is not None else ec.epilogue.softcap)), scale=float((p_nd.attrs.scale if p_nd.attrs.scale is not None else ec.epilogue.scale)), expr=eff_ep_expr)))
            p_nd.attrs = p_nd.attrs.updated(tile_plan=None)
            if isinstance(tp := p_nd.attrs.tile_program, TileMonoidProgram):
                prev_ep = dict(tp.epilogue.params)
                ep_d = {**prev_ep, "act": p_nd.attrs.act or ActivationKind.NONE, "softcap": float((p_nd.attrs.softcap if p_nd.attrs.softcap is not None else 0.0)), "alpha": float((p_nd.attrs.alpha if p_nd.attrs.alpha is not None else 1.0)), "epilogue_ops": tuple(ep_list)}
                if eff_ep_expr is not None: ep_d["epilogue_expr"] = eff_ep_expr
                else: ep_d.pop("epilogue_expr", None)
                md_d = {**{k: v for k, v in tp.metadata if k not in ("tile_plan", "epilogue_expr")}, "epilogue_op_kinds": tuple(ep_list)}
                if eff_ep_expr is not None: md_d["epilogue_expr"] = eff_ep_expr
                new_out_type, c_tp = tp.epilogue.out_type, c_nd.attrs.tile_program
                if isinstance(c_tp, TileMonoidProgram) and c_tp.epilogue.out_type is not None: new_out_type = c_tp.epilogue.out_type
                elif new_out_type is not None and c_out in values:
                    cv = values[c_out]
                    c_atom = TensorAtom.FP32 if int(cv.mg_dtype) == nir.MG_DTYPE_F32 else TensorAtom.BF16
                    new_dom = cv.mixed_domain if isinstance(getattr(cv, "mixed_domain", None), MixedTensorDomain) else MixedTensorDomain.uniform(max(1, int(tp.n)), c_atom, basis="fwht64" if bool(getattr(cv, "in_hadamard_basis", False)) else "id")
                    new_out_type = replace(new_out_type, domain=new_dom, layout=replace(new_out_type.layout, elem_bytes=4 if new_dom.primary_atom == TensorAtom.FP32 else 2))
                p_nd.attrs = p_nd.attrs.updated(tile_program=replace(tp, epilogue_op_kinds=tuple(map(PointwiseKind, ep_list)), epilogue=replace(tp.epilogue, params=tuple(ep_d.items()), out_type=new_out_type), metadata=tuple(md_d.items()), pareto_frontier=(), selected_plan=None))
            p_nd.outputs = [c_out if o == p_out else o for o in p_nd.outputs]
            nodes.pop(ci); dead_vals.add(p_out); dead_to_live_ep[p_out] = c_out; n_ep_fused += 1; changed = True; break
    if dead_vals:
        live = {nm for nd in nodes for nm in (*nd.inputs, *nd.outputs) if nm is not None}
        ep_remap = {dv: _resolve_chain(dead_to_live_ep, dv) for dv in (dead_vals - live)}
        for dv in ep_remap: values.pop(dv, None)
        ledger = _remap_dead_ledger_keys(ledger, ep_remap, reason="fuse_epilogue_and_transfer_ops")
    pass_log = list(getattr(ir_graph, "pass_log", ()) or ())
    if n_ep_fused > 0:
        pass_log.append(f"fuse_epilogue_and_transfer_ops(epilogue_fusions={n_ep_fused},transfer_tags=0)")
        meta["algebraic_fusion"] = {"epilogue_fusions": n_ep_fused, "transfer_tags": 0}
    return ir_graph.derive(nodes=nodes, values=values, pass_log=pass_log, metadata=meta, solver_ledger=ledger, pass_name="fuse_epilogue_and_transfer_ops")


__all__ = [
    "DEFAULT_EGRAPH_RULE_GROUPS", "EGraph", "EGraphCanonicalizationReport",
    "ENode", "ErrorBudget", "ErrorCertificate", "ExtractedExpr", "FabricCodecCostModel",
    "WitnessTier", "_fold_monoid_is_diag_gauge_homomorphic", "_fold_monoid_is_fwht_homomorphic",
    "adjoint_op", "canonicalize_graph_via_egraph", "certificate_for_witnesses",
    "extracted_expr_to_mesh_ir", "fuse_epilogue_and_transfer_ops", "mesh_ir_to_egraph",
]
