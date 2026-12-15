# SPDX-License-Identifier: Apache-2.0
"""Pareto RD-Codec Optimizer & Factored Offline Weight Packers."""

from __future__ import annotations

from .physical_types import TransformSide, PanelLayout

from .codec_types import Direction, ExecCodomain, ExecutionMode, StreamRole

import heapq
import math, os, tempfile, time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cache
from typing import TYPE_CHECKING, Any

import torch

from . import codec_algebra as ca
from .scaled_tiles import ScaledTiles
from .tile_codec import tensor_byte_view
from .abi_schema import (
    EDGE_BUFFER_ALIGN_BYTES, FP4_E2M1_LUT as _FP4_LUT, SYM_UNIFORM_16,
    STREAM_F32_LEVELS, STREAM_I8_LEVELS, align_up_bytes, ane_convolution_layout,
)
from .codec_algebra import (
    RAD_FWHT64_BASIS, AtomId, AtomKind, BasisKind, CodecDescriptor, CodecExpr, DataDomain,
    KVCacheCodec, LogRangeCode, NoFeasiblePlanError, OrthoBasis, OrthoKind, RecurrentCarryCodec,
    ScaleFmt, TensorMoments,
)
from .eager_guard import allow_compiler_frontend
from .codec_micro_ir import lower_codec_expr
from .hardware_model import ClusterGraph, HwOperand, NodeArch, derive_cut_comm_cost, extract_fabric_link_envelope

if TYPE_CHECKING:
    from .graph_lowering_dp import SolvedTileGraph

_MASK64 = (1 << 64) - 1

@dataclass(frozen=True)
class LayerCodecSpec:
    name: str; layer_idx: int; m: int; n: int; k: int
    fisher_sensitivity: float = 1.0; channel_norms: tuple[float, ...] | None = None; tensor_moments: TensorMoments | None = None
    is_recurrent: bool = False
    domain: DataDomain = DataDomain.WEIGHT; seq_len: int = 4096; hot_window: int = 128; key_value_tied: bool = False
    kv_mode: str = "standard"; kv_storage_factor: float | None = None; window_len: int = 0; basis_hoisted_qk: bool = True
    comm_cut_left: tuple[Any, ...] = (); comm_cut_right: tuple[Any, ...] = (); link_gbs: float | None = None
    pipelined: bool = True; in_switch_reduce: bool = False; error_feedback: bool = False; has_hessian: bool = False; hessian_64: Any = None
    act_moments: TensorMoments | None = None
    act_codec: CodecExpr | None = None
    partner_bases: tuple[OrthoBasis, ...] = ()
    preserve_sink: int = 0
    carry_choices: tuple[CodecExpr, ...] = ()
    min_bpe: float = 0.0
    max_bpe: float | None = None
    extra_candidates: tuple[CodecExpr, ...] = ()
    role: str = ""
    restrict_candidates: bool = False

@dataclass(frozen=True)
class LayerCodecCandidate:
    expr: CodecExpr; bpe: float; total_bytes: float; snr_db: float; weighted_kl: float; time_us: float
    lyapunov_shift: float; byte_time: float = 0.0; realized_rounding: str = "rtn"

@dataclass(frozen=True)
class LayerCodecAssignment:
    name: str; layer_idx: int; depth_idx: int; expr: CodecExpr; carry_codec: RecurrentCarryCodec | None
    bpe: float; total_bytes: float; snr_db: float; weighted_kl: float; time_us: float
    domain: DataDomain = DataDomain.WEIGHT; realized_rounding: str = "rtn"

@dataclass(frozen=True)
class NetworkCodecPlan:
    node_sku: str; assignments: tuple[LayerCodecAssignment, ...]; avg_bpe: float; total_weight_bytes: float
    total_weighted_kl: float; total_time_us: float; all_lyapunov_stable: bool
    domain_bytes: tuple[tuple[str, float], ...] = (); domain_time_us: tuple[tuple[str, float], ...] = ()
    feasible: bool = True; violations: tuple[str, ...] = ()

def _spec_elems(s: LayerCodecSpec) -> float:
    if s.domain in (DataDomain.KV_HOT, DataDomain.KV_COLD):
        es = min(max(1, int(s.seq_len)), int(s.window_len)) if int(s.window_len) > 0 else max(1, int(s.seq_len))
        return 2.0 * es * max(1, s.n) * max(1, s.k)
    return float(max(1, s.m) * max(1, s.n)) if s.domain == DataDomain.WIRE_COMM else float(s.n * s.k)

def _build_layer_frontier(
    spec: LayerCodecSpec, node: NodeArch, *, cluster: ClusterGraph | None, depth_L: int, depth_idx: int,
    temperature: float, max_lyapunov_shift: float,
    require_measured: bool,
) -> list[LayerCodecCandidate]:
    eff_bw, n_el, energies, rr, use_cut = node.total_dram_bw_gbs * 1e9, _spec_elems(spec), None, "rtn", False
    wire_link: ca.DirectedLink | None = None
    tm = spec.tensor_moments
    if spec.act_moments is not None and tm is not None and spec.act_moments.act_active_fraction < tm.act_active_fraction:
        tm = replace(tm, act_active_fraction=spec.act_moments.act_active_fraction)
    def _bpe_within_bounds(ex: CodecExpr) -> bool:
        eb = ca.effective_bpe(ex)
        if spec.min_bpe > 0.0 and eb < float(spec.min_bpe) - 1e-6:
            return False
        if spec.max_bpe is not None and eb > float(spec.max_bpe) + 1e-6:
            return False
        return True

    bpe_filter = _bpe_within_bounds if (spec.min_bpe > 0.0 or spec.max_bpe is not None) else None

    def candidates(target, k, depth):
        return ca.solve_compositional_codec_dp(
            target, node=node, channel_energies=energies, tensor_moments=tm, partner_bases=spec.partner_bases,
            depth_L=depth, depth_idx=depth_idx, temperature=temperature, m=spec.m, n=spec.n, k=k,
            max_lyapunov_shift=max_lyapunov_shift, require_measured=require_measured,
            candidate_filter=bpe_filter,
        )
    if spec.domain in (DataDomain.KV_HOT, DataDomain.KV_COLD):
        kv_pts = candidates(node, spec.k, depth_L)
        kv_strata = tuple(p.expr for p in kv_pts if ca._is_k_local_stratum_codec(p.expr))
        cands = [
            KVCacheCodec(hc, cc, spec.hot_window, spec.seq_len, spec.key_value_tied,
                         spec.preserve_sink, spec.kv_mode, spec.kv_storage_factor, spec.window_len, spec.basis_hoisted_qk)
            for hc in kv_strata for cc in kv_strata if not ca.is_forbidden_dense_int8_codec(cc)
        ]
    elif spec.domain == DataDomain.WIRE_COMM:
        use_cut = bool(cluster is not None and spec.comm_cut_left and spec.comm_cut_right)
        if use_cut:
            assert cluster is not None
            if (lgbs := cluster.cut_capacity_gbs(spec.comm_cut_left, spec.comm_cut_right)) <= 0.0:
                raise NoFeasiblePlanError(f"Disconnected cut for wire spec {spec.name!r}: {spec.comm_cut_left} -> {spec.comm_cut_right}")
            llat = cluster.subgroup_diameter_us(tuple(dict.fromkeys((*spec.comm_cut_left, *spec.comm_cut_right))))
        else:
            env = extract_fabric_link_envelope(cluster=cluster, node=node, link_bw_hint_gbs=spec.link_gbs, context=spec.name)
            lgbs, llat = env.bw_gbs, env.latency_us
        wire_link = ca.DirectedLink(0, 1, 1, float(lgbs), max(0.0, float(llat)))
        wire_pts = candidates(wire_link, spec.k, 1)
        cands = [pt.expr for pt in wire_pts]
    else:
        kt = spec.k
        if spec.channel_norms and len(spec.channel_norms) == kt:
            energies = [float(v) ** 2 for v in spec.channel_norms]
        elif require_measured:
            raise NoFeasiblePlanError(f"Layer {spec.name!r} requires measured channel_norms of length {kt} when require_measured=True")
        else:
            energies = None
        rr = "ldlq" if (spec.has_hessian or spec.hessian_64 is not None) else "rtn"
        if spec.restrict_candidates and spec.extra_candidates:
            cands = list(spec.extra_candidates)
        elif spec.extra_candidates and (spec.min_bpe >= 16.0 or (spec.max_bpe is not None and spec.max_bpe <= 2.25)):
            cands = list(spec.extra_candidates)
        else:
            cands = [pt.expr for pt in candidates(node, kt, depth_L)]
    if spec.extra_candidates:
        cands = list(dict.fromkeys((*cands, *spec.extra_candidates)))
    if bpe_filter is not None and not (spec.is_recurrent or spec.error_feedback):
        filtered = [ex for ex in cands if _bpe_within_bounds(ex)]
        if filtered:
            cands = filtered
    if spec.is_recurrent or spec.error_feedback:
        carries = spec.carry_choices or tuple(dict.fromkeys(cands))
        cands = (RecurrentCarryCodec(base, carry) for base in tuple(cands) for carry in carries)
    if spec.max_bpe is not None and float(spec.min_bpe) > float(spec.max_bpe) + 1e-9:
        raise ValueError(f"Contradictory bpe bounds on {spec.name!r}: min_bpe={spec.min_bpe} > max_bpe={spec.max_bpe}")
    pts, stable = [], []
    for ex in cands:
        mom = ca.evaluate_operator_moments(ex, channel_energies=energies, tensor_moments=tm, partner_bases=spec.partner_bases, k_dim=spec.k)
        bpe, snr, kl, tus = ca.evaluate_codec_expr(ex, channel_energies=energies, tensor_moments=tm, partner_bases=spec.partner_bases, m=int(spec.m), n=int(spec.n), k=int(spec.k), node_arch=node, basis_hoisted=True, depth_L=depth_L, temperature=temperature, link=wire_link, pipelined=bool(spec.pipelined), moments=mom)
        if spec.act_codec is not None and spec.domain == DataDomain.WEIGHT:
            bp = ca.evaluate_bilinear_pair(spec.act_codec, ex, node_arch=node, m=int(spec.m), n=int(spec.n), k=int(spec.k), channel_energies=energies, tensor_moments_a=spec.act_moments, tensor_moments_w=tm, depth_L=depth_L, temperature=temperature)
            kl, snr, tus = bp.coupled_kl, bp.coupled_snr_db, bp.total_us
        tb = n_el * (bpe / 8.0)
        if wire_link is not None and use_cut and cluster is not None:
            cc_cost = derive_cut_comm_cost(cluster, tuple(dict.fromkeys((*spec.comm_cut_left, *spec.comm_cut_right))), int(n_el), ca.codec_expr_structure(ex), pipelined=bool(spec.pipelined))
            tus, tb = round(cc_cost.time_us, 3), cc_cost.wire_bytes
        c = LayerCodecCandidate(ex, bpe, tb, snr, spec.fisher_sensitivity * kl, tus, mom.lyapunov_shift, tb + (tus * 1e-6) * eff_bw, rr)
        pts.append(c)
        if mom.lyapunov_stable(max_lyapunov_shift): stable.append(c)
    if not stable:
        msg = f"lyapunov_unstable({spec.name}): min_shift={min((p.lyapunov_shift for p in pts), default=math.inf):.6g} > {max_lyapunov_shift:.6g}"
        raise NoFeasiblePlanError(msg)
    if spec.min_bpe > 0.0:
        stable = [c for c in stable if c.bpe >= float(spec.min_bpe) - 1e-9]
    if spec.max_bpe is not None:
        stable = [c for c in stable if c.bpe <= float(spec.max_bpe) + 1e-9]
    if not stable:
        avail = sorted({round(p.bpe, 3) for p in pts})
        raise NoFeasiblePlanError(
            f"sensitivity_floor_infeasible({spec.name}, role={spec.role!r}): "
            f"required bpe in [{spec.min_bpe}, {spec.max_bpe}], available={avail}"
        )
    return stable


def _allocate_frontiers_lagrangian(
    frontiers: Sequence[Sequence[LayerCodecCandidate]],
    resource: Callable[[LayerCodecCandidate], float],
    byte_cap: float,
    kl_cap: float,
) -> list[int] | None:
    """Bounded-memory O(M log L) Lagrangian convex-hull RD allocator for deep (>48-stage) networks."""
    n_stages = len(frontiers)
    if n_stages == 0:
        return []
    # Build per-stage index ordering by (total_bytes, resource) and upper convex hull of -resource vs bytes
    sorted_idx: list[list[int]] = []
    hulls: list[list[int]] = []
    pos = [0] * n_stages
    cur_b = 0.0
    cur_kl = 0.0
    for i, fr in enumerate(frontiers):
        if not fr:
            return None
        order = sorted(range(len(fr)), key=lambda j: (fr[j].total_bytes, resource(fr[j]), fr[j].weighted_kl))
        # Keep only strictly decreasing resource along strictly increasing bytes
        monotone: list[int] = []
        best_r = math.inf
        for j in order:
            rv = resource(fr[j])
            if rv < best_r - 1e-15:
                monotone.append(j)
                best_r = rv
        sorted_idx.append(monotone)
        pos[i] = monotone[0]
        cur_b += fr[pos[i]].total_bytes
        cur_kl += fr[pos[i]].weighted_kl
        # Lower convex hull of resource(bytes) -> steepest marginal reduction first
        hull: list[int] = []
        for j in monotone:
            bj, rj = fr[j].total_bytes, resource(fr[j])
            while len(hull) >= 2:
                a, b = hull[-2], hull[-1]
                ba, ra = fr[a].total_bytes, resource(fr[a])
                bb, rb = fr[b].total_bytes, resource(fr[b])
                if (bb - ba) <= 0.0 or (bj - bb) <= 0.0:
                    hull.pop()
                    continue
                if (ra - rb) / (bb - ba) <= (rb - rj) / (bj - bb):
                    hull.pop()
                else:
                    break
            hull.append(j)
        hulls.append(hull)
    if cur_b > byte_cap + 1e-9:
        return None
    hull_step = [0] * n_stages
    heap: list[tuple[float, int, int]] = []
    for i in range(n_stages):
        if len(hulls[i]) > 1:
            j0, j1 = hulls[i][0], hulls[i][1]
            db = frontiers[i][j1].total_bytes - frontiers[i][j0].total_bytes
            dr = resource(frontiers[i][j0]) - resource(frontiers[i][j1])
            if db > 0.0 and dr > 0.0:
                heapq.heappush(heap, (-(dr / db), i, 1))
    while heap:
        _, i, step = heapq.heappop(heap)
        if step != hull_step[i] + 1:
            continue
        j_prev = pos[i]
        j_next = hulls[i][step]
        db = frontiers[i][j_next].total_bytes - frontiers[i][j_prev].total_bytes
        dkl = frontiers[i][j_next].weighted_kl - frontiers[i][j_prev].weighted_kl
        if cur_b + db <= byte_cap + 1e-9:
            pos[i] = j_next
            hull_step[i] = step
            cur_b += db
            cur_kl += dkl
            if step + 1 < len(hulls[i]):
                jn2 = hulls[i][step + 1]
                db2 = frontiers[i][jn2].total_bytes - frontiers[i][j_next].total_bytes
                dr2 = resource(frontiers[i][j_next]) - resource(frontiers[i][jn2])
                if db2 > 0.0 and dr2 > 0.0:
                    heapq.heappush(heap, (-(dr2 / db2), i, step + 1))
    # Residual knapsack polish: check any remaining monotone point that fits in leftover budget
    if cur_b < byte_cap:
        rem_steps: list[tuple[float, int, int]] = []
        for i in range(n_stages):
            cur_j = pos[i]
            cb, cr = frontiers[i][cur_j].total_bytes, resource(frontiers[i][cur_j])
            for j in sorted_idx[i]:
                db = frontiers[i][j].total_bytes - cb
                dr = cr - resource(frontiers[i][j])
                if db > 0.0 and dr > 0.0 and cur_b + db <= byte_cap + 1e-9:
                    rem_steps.append((-(dr / db), i, j))
        rem_steps.sort()
        for _, i, j in rem_steps:
            cur_j = pos[i]
            db = frontiers[i][j].total_bytes - frontiers[i][cur_j].total_bytes
            dr = resource(frontiers[i][cur_j]) - resource(frontiers[i][j])
            if db > 0.0 and dr > 0.0 and cur_b + db <= byte_cap + 1e-9:
                pos[i] = j
                cur_b += db
                cur_kl += frontiers[i][j].weighted_kl - frontiers[i][cur_j].weighted_kl
    if cur_kl > kl_cap + 1e-9:
        return None
    return pos


def optimize_network_codecs(
    layers: Sequence[LayerCodecSpec], target: str | NodeArch, *, cluster: ClusterGraph | None = None,
    max_avg_bpe: float | None = None, max_total_bytes: float | None = None, max_total_kl: float | None = None,
    temperature: float, max_lyapunov_shift: float = math.inf,
    cost_objective: str | Callable[[LayerCodecCandidate], float], vram_headroom_frac: float | None = None,
    require_measured: bool = False,
    cost_fn: Callable[[LayerCodecCandidate], Sequence[float]] | None = None,
) -> NetworkCodecPlan:
    if cluster is not None and not cluster.is_connected(): raise NoFeasiblePlanError(f"Disconnected ClusterGraph nodes={cluster.node_ids}")
    node = ca.resolve_target_node(target)
    if not layers: return NetworkCodecPlan(node.sku_id, (), 0.0, 0.0, 0.0, 0.0, True)
    from .native_frontier import allocate_frontiers
    resource = cost_objective if callable(cost_objective) else lambda x: float(getattr(x, cost_objective))
    total_p = sum(map(_spec_elems, layers))
    base_dram = (
        sum(float(n.total_dram_bytes) for n in cluster.nodes.values())
        if (cluster is not None and getattr(cluster, "nodes", None))
        else float(node.total_dram_bytes)
    )
    byte_cap = float(max_total_bytes) if max_total_bytes is not None else base_dram
    if vram_headroom_frac is not None:
        byte_cap = min(byte_cap, base_dram * vram_headroom_frac)
    if max_avg_bpe is not None:
        byte_cap = min(byte_cap, total_p * max_avg_bpe / 8)
    def axes(c):
        return (c.total_bytes, c.weighted_kl, resource(c), *(cost_fn(c) if cost_fn else ()))
    frontiers = []
    base_cache: dict[tuple[Any, ...], list[LayerCodecCandidate]] = {}
    for layer in layers:
        can_cache = (
            layer.channel_norms is None
            and layer.tensor_moments is None
            and layer.act_moments is None
            and layer.hessian_64 is None
            and not layer.comm_cut_left
            and not layer.comm_cut_right
            and not require_measured
        )
        if can_cache:
            ckey = (
                layer.domain, layer.m, layer.n, layer.k,
                layer.min_bpe, layer.max_bpe, layer.extra_candidates, layer.restrict_candidates,
                layer.is_recurrent, layer.error_feedback, layer.has_hessian,
                layer.kv_mode, layer.seq_len, layer.window_len, layer.hot_window,
                layer.key_value_tied, layer.preserve_sink, layer.kv_storage_factor,
                layer.basis_hoisted_qk, layer.pipelined, layer.link_gbs,
                layer.partner_bases, layer.act_codec, layer.carry_choices,
            )
            base_choices = base_cache.get(ckey)
            if base_choices is None:
                unit_layer = replace(layer, fisher_sensitivity=1.0)
                base_choices = _build_layer_frontier(
                    unit_layer, node, cluster=cluster, depth_L=len(layers), depth_idx=0,
                    temperature=temperature, max_lyapunov_shift=max_lyapunov_shift,
                    require_measured=require_measured,
                )
                base_cache[ckey] = base_choices
            f_sens = float(layer.fisher_sensitivity)
            choices = [replace(c, weighted_kl=c.weighted_kl * f_sens) for c in base_choices]
        else:
            choices = _build_layer_frontier(
                layer, node, cluster=cluster, depth_L=len(layers), depth_idx=layer.layer_idx,
                temperature=temperature, max_lyapunov_shift=max_lyapunov_shift,
                require_measured=require_measured,
            )
        frontiers.append(ca.pareto_nondominated(choices, axes, eps=0.0))
    kl_cap = math.inf if max_total_kl is None else max_total_kl
    if len(frontiers) > 48 and cost_fn is None:
        pos = _allocate_frontiers_lagrangian(frontiers, resource, byte_cap, kl_cap)
    else:
        pos = allocate_frontiers(frontiers, resource, byte_cap, kl_cap)
    if pos is None:
        raise NoFeasiblePlanError(f"No allocation within {byte_cap} bytes and {kl_cap} weighted KL")
    cur_b = cur_kl = 0.0
    assigns: list[LayerCodecAssignment] = []
    tot_t, max_shift = 0.0, -math.inf
    db: dict[str, float] = {}
    dt: dict[str, float] = {}
    for i, s in enumerate(layers):
        ch = frontiers[i][pos[i]]
        cur_b += ch.total_bytes
        cur_kl += ch.weighted_kl
        carry = ch.expr if isinstance(ch.expr, RecurrentCarryCodec) else None
        tot_t += ch.time_us
        max_shift = max(max_shift, ch.lyapunov_shift)
        db[s.domain.value], dt[s.domain.value] = db.get(s.domain.value, 0.0) + ch.total_bytes, dt.get(s.domain.value, 0.0) + ch.time_us
        assigns.append(LayerCodecAssignment(s.name, s.layer_idx, i, ch.expr, carry, ch.bpe, ch.total_bytes, ch.snr_db, ch.weighted_kl, ch.time_us, s.domain, ch.realized_rounding))
    return NetworkCodecPlan(
        node.sku_id, tuple(assigns), cur_b * 8 / total_p if total_p else 0.0, cur_b, cur_kl, tot_t,
        max_shift <= max_lyapunov_shift, tuple(sorted(db.items())), tuple(sorted(dt.items())),
    )


def compute_depthwise_sensitivity(
    layers: Sequence[LayerCodecSpec],
    *,
    layer_scalars: Mapping[int, float] | Sequence[float] | None = None,
    branch_gains: Mapping[str, float] | None = None,
    kv_fanout_targets: Mapping[str, Sequence[int]] | None = None,
    output_layer_names: Sequence[str] = (),
    output_layer_gain: float = 1.0,
    nonlinear_expansion: float = 0.0,
    empirical_sensitivities: Mapping[str, float] | None = None,
) -> list[LayerCodecSpec]:
    """Compute depthwise-recursion error-amplification weights for each LayerCodecSpec.

    Propagates residual-stream variance R_{l+1}^2 = s_l^2 * (R_l^2 + G_l^2) forward and
    linearized Jacobian sensitivity J_l backward across all depth indices, adding direct
    shared-KV fan-out paths and optional empirical/Fisher sensitivities.
    """
    if not layers:
        return []
    if layer_scalars is None and branch_gains is None and not output_layer_names and not kv_fanout_targets and not nonlinear_expansion:
        return [replace(s, fisher_sensitivity=(empirical_sensitivities or {}).get(s.name, s.fisher_sensitivity)) for s in layers]
    layer_ids = sorted({int(s.layer_idx) for s in layers if int(s.layer_idx) >= 0})
    n_depth = (max(layer_ids) + 1) if layer_ids else 1

    def _scalar_of(l_idx: int) -> float:
        if layer_scalars is None:
            return 1.0
        if isinstance(layer_scalars, Mapping):
            return max(1e-3, abs(float(layer_scalars.get(l_idx, 1.0))))
        return max(1e-3, abs(float(layer_scalars[l_idx]))) if 0 <= l_idx < len(layer_scalars) else 1.0

    # Aggregate branch variance G_l^2 per depth layer from branch_gains (default 1.0 per projection)
    g2_by_layer: dict[int, float] = {l: 0.0 for l in range(n_depth)}
    cnt_by_layer: dict[int, int] = {l: 0 for l in range(n_depth)}
    proj_g2: dict[str, float] = {}
    for s in layers:
        g = max(1e-4, float(branch_gains.get(s.name, 1.0))) if branch_gains else 1.0
        g2 = g * g
        proj_g2[s.name] = g2
        if 0 <= int(s.layer_idx) < n_depth:
            g2_by_layer[int(s.layer_idx)] += g2
            cnt_by_layer[int(s.layer_idx)] += 1
    for l in range(n_depth):
        if cnt_by_layer[l] > 0:
            g2_by_layer[l] /= float(cnt_by_layer[l])
        else:
            g2_by_layer[l] = 1.0

    # Forward residual-stream energy recurrence: R_{l+1}^2 = s_l^2 * (R_l^2 + G_l^2)
    r2_in = [1.0] * (n_depth + 1)
    alpha = [0.5] * n_depth
    tot_var = [2.0] * n_depth
    for l in range(n_depth):
        tv = max(r2_in[l] + g2_by_layer[l], 1e-12)
        tot_var[l] = tv
        alpha[l] = r2_in[l] / tv
        sl = _scalar_of(l)
        r2_in[l + 1] = max(1e-6, (sl * sl) * tv)

    # Backward sensitivity recurrence from final normalized hidden state (J_{n_depth} = 1.0)
    j_sens = [1.0] * (n_depth + 1)
    nl = max(0.0, float(nonlinear_expansion))
    for l in range(n_depth - 1, -1, -1):
        # Residual pass-through fraction alpha_l + nonlinear branch expansion (1 + nl) * (1 - alpha_l)
        j_sens[l] = j_sens[l + 1] * (alpha[l] + (1.0 + nl) * (1.0 - alpha[l]))

    out_tags = tuple(t.lower() for t in output_layer_names)
    raw_w: list[float] = []
    for s in layers:
        l_idx = int(s.layer_idx)
        lname = s.name.lower()
        if any(tag in lname for tag in out_tags):
            w = float(output_layer_gain)
        elif 0 <= l_idx < n_depth:
            # Amplitude-damped branch injection ratio avoids quadratic over-starvation of low-gain late layers
            beta_i = math.sqrt(proj_g2[s.name] / max(tot_var[l_idx], 1e-12))
            w = j_sens[l_idx + 1] * beta_i
            if kv_fanout_targets and s.name in kv_fanout_targets:
                for dst_l in kv_fanout_targets[s.name]:
                    dl = int(dst_l)
                    if 0 <= dl < n_depth:
                        w += j_sens[dl + 1] * math.sqrt(g2_by_layer[dl] / max(tot_var[dl], 1e-12))
        else:
            w = 1.0
        if empirical_sensitivities and s.name in empirical_sensitivities:
            w *= max(1e-6, float(empirical_sensitivities[s.name]))
        raw_w.append(max(1e-9, float(w)))

    mean_w = sum(raw_w) / float(len(raw_w)) if raw_w else 1.0
    return [replace(s, fisher_sensitivity=w / mean_w) for s, w in zip(layers, raw_w)]


# 2. Offline Compression, Quantizers & Descriptor Packers
def _fwht64_core(x: torch.Tensor, *, mask: int = 0, inverse: bool = False) -> torch.Tensor:
    sh, k = x.shape, int(x.shape[-1])
    if k == 0 or (k % 64) != 0: raise ValueError(f"Last dimension must be divisible by 64, got {k}")
    signs = torch.tensor([-1.0 if ((mask >> j) & 1) else 1.0 for j in range(64)], dtype=torch.float32, device=x.device) if mask else None
    y = x.to(torch.float32).reshape(-1, k // 64, 64)
    if signs is not None and not inverse: y = y * signs
    for shift in range(6):
        step = 1 << shift
        y = y.reshape(-1, k // 64, 32 // step, 2, step)
        y = torch.stack((y[..., 0, :] + y[..., 1, :], y[..., 0, :] - y[..., 1, :]), dim=-2).reshape(-1, k // 64, 64)
    y = y * 0.125
    if signs is not None and inverse: y = y * signs
    return y.reshape(sh)

def fwht64_antithetic_torch(x: torch.Tensor, *, depth_idx: int = 0, inverse: bool = False) -> torch.Tensor:
    return _fwht64_core(x, mask=(RAD_FWHT64_BASIS.rad_sign_mask ^ ca.walsh_row_mask64(depth_idx)) & _MASK64, inverse=inverse)

def solve_diagonal_gauge(weight: torch.Tensor, act_channel_max: torch.Tensor, *, alpha: float = 0.5, eps: float = 1e-5, max_ratio: float | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    w = weight.detach().to(torch.float32)
    w_rms = w.pow(2).mean(dim=0).sqrt()
    d = act_channel_max.detach().to(torch.float32).abs().clamp_min(eps).pow(alpha) / w_rms.clamp_min(max(eps, 0.1 * float(w_rms.median().item()))).pow(1.0 - alpha)
    d = d / torch.exp(d.clamp_min(1e-6).log().mean())
    if max_ratio is not None and float(max_ratio) > 1.0:
        d = d.clamp(1.0 / float(max_ratio), float(max_ratio))
    return d, w * d.unsqueeze(0)

def solve_optimal_diagonal_gauge(w_stack: torch.Tensor, act_rms: torch.Tensor, *, hessian_64: torch.Tensor | None = None, desc: CodecDescriptor | None = None, alphas: Sequence[float] = (0.0, 0.25, 0.5, 0.75)) -> tuple[torch.Tensor, float]:
    from .eager_guard import allow_compiler_frontend
    with allow_compiler_frontend("solve_optimal_diagonal_gauge"):
        w, k = w_stack.detach().to(torch.float32), int(w_stack.shape[1])
        if hessian_64 is None or (k % 64) != 0: return solve_diagonal_gauge(w, act_rms, alpha=0.5)[0], 0.5
        ws = w[:: max(1, int(w.shape[0]) // min(int(w.shape[0]), 256))].contiguous()
        h64 = hessian_64.detach().to(torch.float32)
        h64 = h64.unsqueeze(0).expand(k // 64, 64, 64) if h64.ndim == 2 else h64
        ev, best = desc or CodecDescriptor(AtomId.LUT4_16, ScaleFmt.BLK64_FP16, BasisKind.FWHT64, 0, 0), (float("inf"), torch.ones((k,), dtype=torch.float32, device=w.device), 0.0)
        for a in alphas:
            dc = torch.ones((k,), dtype=torch.float32, device=w.device) if a <= 0.0 else solve_diagonal_gauge(w, act_rms, alpha=float(a))[0]
            wt, id_ = ws * dc.unsqueeze(0), (1.0 / dc).reshape(k // 64, 64)
            diff = (wt - dequant_packed_codec_expr(wt, ev.to_codec_expr())[0]).reshape(int(wt.shape[0]), k // 64, 64)
            if (loss := float((torch.einsum("nbi,bij->nbj", diff, h64 * id_.unsqueeze(2) * id_.unsqueeze(1)) * diff).sum().item())) < best[0]: best = (loss, dc, float(a))
        return best[1], best[2]

def _ldlq_fb(hessian_64: torch.Tensor, n_blks: int, damp_frac: float, device: torch.device) -> torch.Tensor:
    h = hessian_64.detach().to(dtype=torch.float32, device=device)
    h = h.unsqueeze(0).expand(n_blks, 64, 64) if h.ndim == 2 else h
    if h.ndim != 3 or h.shape != (n_blks, 64, 64): raise ValueError(f"Expected hessian_64 [64,64] or [{n_blks},64,64], got {tuple(h.shape)}")
    dm = h.diagonal(dim1=-2, dim2=-1).mean(dim=-1, keepdim=True).unsqueeze(-1).clamp_min(1e-6)
    u = torch.linalg.cholesky(torch.linalg.inv(h + (damp_frac * dm) * torch.eye(64, dtype=torch.float32, device=device).unsqueeze(0))).transpose(-2, -1)
    return u / u.diagonal(dim1=-2, dim2=-1).clamp_min(1e-8).unsqueeze(-1)

def quantize_block64_ldlq(weight_rot: torch.Tensor, hessian_64: torch.Tensor | None = None, *, bits: int = 4, codebook: Sequence[float] | None = None, damp_frac: float = 0.15, per_row_scale: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    w = weight_rot.detach().to(torch.float32)
    n, k = w.shape
    if k % 64 != 0: raise ValueError(f"K={k} must be divisible by 64")
    nb, wb = k // 64, w.reshape(n, k // 64, 64)
    fb = _ldlq_fb(hessian_64, nb, damp_frac, w.device) if hessian_64 is not None else None
    cb, qmax = (torch.tensor(list(codebook), dtype=torch.float32, device=w.device) if codebook is not None else None), float((1 << (bits - 1)) - 1)
    if cb is not None:
        if per_row_scale:
            scales = _fit_codebook_scales(w, cb, bits=bits, scale_dtype=torch.float32).unsqueeze(-1).expand(n, nb).contiguous()
        else:
            scales = _fit_codebook_scales(wb, cb, bits=bits, scale_dtype=torch.float16).to(torch.float32)
    else:
        scales = (w.abs().amax(dim=-1, keepdim=True) / qmax).clamp_min(1e-8).expand(n, nb).contiguous() if per_row_scale else (wb.abs().amax(dim=-1) / qmax).clamp_min(1e-8).to(torch.float16).float().clamp_min(1e-8)
    inv_s = torch.where(scales > 0.0, 1.0 / scales.clamp_min(1e-18), torch.zeros_like(scales))
    if fb is None:
        z = wb * inv_s.unsqueeze(-1)
        if cb is not None:
            idx = (z.unsqueeze(-1) - cb).abs().argmin(dim=-1)
            return (cb[idx] * scales.unsqueeze(-1)).reshape(n, k), idx.to(torch.int32).reshape(n, k), scales
        qi = torch.round(z).clamp(-qmax, qmax)
        return (qi * scales.unsqueeze(-1)).reshape(n, k), (qi + qmax).to(torch.int32).reshape(n, k), scales
    work, q_out, codes = wb.clone(), torch.empty_like(wb), torch.empty((n, nb, 64), dtype=torch.int32, device=w.device)
    for j in range(64):
        col, z = work[:, :, j], work[:, :, j] * inv_s
        if cb is not None: idx = (z.unsqueeze(-1) - cb).abs().argmin(dim=-1); qv, codes[:, :, j] = cb[idx] * scales, idx.to(torch.int32)
        else: qi = torch.round(z).clamp(-qmax, qmax); qv, codes[:, :, j] = qi * scales, (qi + qmax).to(torch.int32)
        q_out[:, :, j] = qv
        if j + 1 < 64: work[:, :, j + 1 :] -= (col - qv).unsqueeze(-1) * fb[:, j, j + 1 :].unsqueeze(0)
    return q_out.reshape(n, k), codes.reshape(n, k), scales

def _truncated_svd(mat: torch.Tensor, rank_r: int, *, n_iter: int = 2, oversample: int = 8) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fast deterministic truncated SVD (exact for small matrices, Halko-Martinsson-Tropp randomized SVD for large)."""
    from .eager_guard import allow_compiler_frontend
    with allow_compiler_frontend("codec_optimizer._truncated_svd"):
        wf = mat.detach().to(torch.float32)
        m, n = int(wf.shape[0]), int(wf.shape[1])
        k_max = min(m, n)
        r = max(1, min(int(rank_r), k_max))
        if k_max <= 128 or (r + oversample) * 2 >= k_max:
            u, s, vh = torch.linalg.svd(wf, full_matrices=False)
            return u[:, :r], s[:r], vh[:r, :]
        q_dim = min(k_max, r + max(4, int(oversample)))
        gen = torch.Generator(device="cpu")
        gen.manual_seed(0x5F3759DF ^ (m * 131 + n))
        omega = (torch.randint(0, 2, (n, q_dim), generator=gen, dtype=torch.int8).to(torch.float32) * 2.0 - 1.0).to(device=wf.device)
        y = wf @ omega
        q, _ = torch.linalg.qr(y, mode="reduced")
        for _ in range(max(0, int(n_iter))):
            z, _ = torch.linalg.qr(wf.transpose(0, 1) @ q, mode="reduced")
            q, _ = torch.linalg.qr(wf @ z, mode="reduced")
        b = q.transpose(0, 1) @ wf
        ub, s, vh = torch.linalg.svd(b, full_matrices=False)
        u = q @ ub
        return u[:, :r], s[:r], vh[:r, :]


def pack_residual_svd_mmse(weight: torch.Tensor, weight_hat_base: torch.Tensor, rank_r: int, *, residual_bits: int = 8, mmse_gauge: bool = True) -> dict[str, torch.Tensor | float]:
    w, wb = weight.detach().to(torch.float32), weight_hat_base.detach().to(torch.float32)
    r = max(1, min(int(rank_r), min(w.shape) - 1))
    u, s, vh = _truncated_svd(w - wb, r, n_iter=2)
    ss = s[:r].clamp_min(0.0).sqrt()
    ur, vr = u[:, :r] * ss.unsqueeze(0), vh[:r, :] * ss.unsqueeze(1)
    if int(residual_bits) >= 16:
        aid = AtomId.FP32 if residual_bits == 32 else AtomId.BF16
        (ub, up), (vb, vp) = (_quantize_atom_2d(t, aid) for t in (ur, vr))
        w_hat = wb + ub.float() @ vb.float()
        gain = float((w * w_hat).sum().item()) / den if (mmse_gauge and (den := float((w_hat * w_hat).sum().item())) > 1e-12) else 1.0
        ones = torch.ones((r,), dtype=torch.float32, device=w.device)
        return {"w_hat": w_hat * gain, "u_int": up["data"], "u_scale": ones, "v_int": vp["data"], "v_scale": ones, "mmse_gain": gain}
    qmax = float((1 << (max(2, int(residual_bits)) - 1)) - 1)
    su, sv = (ur.abs().amax(dim=0, keepdim=True) / qmax).clamp_min(1e-8), (vr.abs().amax(dim=1, keepdim=True) / qmax).clamp_min(1e-8)
    uq, vq = torch.round(ur / su).clamp(-qmax, qmax), torch.round(vr / sv).clamp(-qmax, qmax)
    w_hat = wb + (uq * su) @ (vq * sv)
    gain = float((w * w_hat).sum().item()) / den if (mmse_gauge and (den := float((w_hat * w_hat).sum().item())) > 1e-12) else 1.0
    return {"w_hat": w_hat * gain, "u_int": uq.to(torch.int8).contiguous(), "u_scale": su.squeeze(0).contiguous(), "v_int": vq.to(torch.int8).contiguous(), "v_scale": sv.squeeze(1).contiguous(), "mmse_gain": gain}

def _pack_nib4(codes: torch.Tensor, n: int, k_half: int) -> torch.Tensor:
    cp = codes.reshape(n, k_half, 2)
    return ((cp[..., 0] & 0xF) | ((cp[..., 1] & 0xF) << 4)).to(torch.uint8).contiguous()

def _unpack_nib4(w_data: torch.Tensor, n: int, *tail: int) -> torch.Tensor:
    b = w_data.reshape(n, -1).to(torch.int64)
    return torch.stack((b & 0xF, (b >> 4) & 0xF), dim=-1).reshape(n, *tail)

def _pack_int6_words(codes: torch.Tensor, n: int, nb: int) -> torch.Tensor:
    c = codes.clamp(0, 62).reshape(n, nb, 4, 8, 2).to(torch.int64)
    p = (c[..., 0] & 63) | ((c[..., 1] & 63) << 6)
    return torch.stack((p[..., 0] | (p[..., 1] << 12) | ((p[..., 2] & 0xFF) << 24), (p[..., 2] >> 8) | (p[..., 3] << 4) | (p[..., 4] << 16) | ((p[..., 5] & 0xF) << 28), (p[..., 5] >> 4) | (p[..., 6] << 8) | (p[..., 7] << 20)), dim=-1)

def _fp4_nibble(q_in: torch.Tensor) -> torch.Tensor:
    av = q_in.abs()
    return ((q_in < 0).to(torch.uint8) << 3) | ((av > 0.25).to(torch.uint8) + (av >= 0.75).to(torch.uint8) + (av > 1.25).to(torch.uint8) + (av >= 1.75).to(torch.uint8) + (av > 2.5).to(torch.uint8) + (av >= 3.5).to(torch.uint8) + (av > 5.0).to(torch.uint8))

def quantize_nvfp4_2d(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    wf = w.detach().float().contiguous()
    n, k = wf.shape
    if k % 16 != 0: raise ValueError(f"NVFP4 requires K % 16 == 0, got {k}")
    rsc = max(float(wf.abs().amax().item()) / (6.0 * 448.0), 1e-12)
    blks = wf.reshape(n, k // 16, 16)
    sf_e4 = (blks.abs().amax(dim=-1) / (6.0 * rsc)).clamp(0.0, 448.0).to(torch.float8_e4m3fn)
    sf_v = sf_e4.float() * rsc
    return _pack_nib4(_fp4_nibble(blks * torch.where(sf_v > 0.0, 1.0 / sf_v, torch.zeros_like(sf_v)).unsqueeze(-1)), n, k // 2), sf_e4.view(torch.uint8).contiguous(), torch.tensor([rsc], dtype=torch.float32, device=w.device)

def quantize_nvfp4_ldlq_2d(weight: torch.Tensor, hessian_64: torch.Tensor, *, damp_frac: float = 0.15) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    wf = weight.detach().to(torch.float32).contiguous()
    n, k = int(wf.shape[0]), int(wf.shape[1])
    if (k % 64) != 0: return quantize_nvfp4_2d(wf)
    nb, rsc = k // 64, max(float(wf.abs().amax().item()) / (6.0 * 448.0), 1e-12)
    sf_e4 = (wf.reshape(n, k // 16, 16).abs().amax(dim=-1) / (6.0 * rsc)).clamp(0.0, 448.0).to(torch.float8_e4m3fn)
    sf_v = (sf_e4.float() * rsc).reshape(n, nb, 4)
    inv_sf, fb, lut = torch.where(sf_v > 0.0, 1.0 / sf_v, torch.zeros_like(sf_v)), _ldlq_fb(hessian_64, nb, damp_frac, wf.device), torch.tensor(_FP4_LUT, dtype=torch.float32, device=wf.device)
    work, nibs = wf.reshape(n, nb, 64).clone(), torch.empty((n, nb, 64), dtype=torch.uint8, device=wf.device)
    for j in range(64):
        sub, col = j >> 4, work[:, :, j]
        nibs[:, :, j] = nib = _fp4_nibble(col * inv_sf[:, :, sub])
        if j + 1 < 64: work[:, :, j + 1 :] -= (col - lut[nib.to(torch.int64)] * sf_v[:, :, sub]).unsqueeze(-1) * fb[:, j, j + 1 :].unsqueeze(0)
    return _pack_nib4(nibs, n, k // 2), sf_e4.view(torch.uint8).contiguous(), torch.tensor([rsc], dtype=torch.float32, device=wf.device)

class ScaleRepresentabilityError(ValueError):
    pass


def _quantize_symmetric_digits(
    values: torch.Tensor, qmax: float, *, scale_dtype: torch.dtype = torch.float32, zero_point: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize the last axis with absmax/qmax, preserving an exact zero block."""
    peak = values.abs().amax(dim=-1)
    scale = peak / qmax
    limits = torch.finfo(scale_dtype)
    minimum = limits.tiny if scale_dtype == torch.float16 else 0.0
    valid = (peak == 0) | ((scale > 0) & (scale >= minimum) & (scale <= limits.max))
    if not bool(valid.all()):
        raise ScaleRepresentabilityError(f"absmax/{qmax} is outside the usable {scale_dtype} scale range")
    stored = scale.to(scale_dtype)
    step = stored.float().unsqueeze(-1)
    normalized = values / torch.where(step == 0, 1.0, step)
    digits = (normalized + zero_point).round().clamp(zero_point - qmax, zero_point + qmax)
    return digits, stored


def _pack_signed_digits(digits, bits):
    if bits == 8:
        return digits.to(torch.int8).contiguous()
    lanes = 8 // bits
    padded = torch.nn.functional.pad(digits, (0, -digits.shape[-1] % lanes))
    groups = padded.reshape(len(digits), -1, lanes).int()
    shifts = torch.arange(lanes, device=digits.device, dtype=torch.int32) * bits
    return (((groups & ((1 << bits) - 1)) << shifts).sum(-1)).byte()


def _quantize_atom_2d(
    wf: torch.Tensor, atom_id: AtomId, *, scale_fmt: ScaleFmt | None = None,
    hessian_64: torch.Tensor | None = None, codebook: Sequence[float] = SYM_UNIFORM_16,
    per_row_i8: bool = False, emit_streams: bool = True,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Single canonical 2D atom quantizer + dequantizer shared by descriptors, micro-IR streams, and moment calibration."""
    n, k = int(wf.shape[0]), int(wf.shape[1])
    nb = k // 64
    is_row = per_row_i8 or (scale_fmt == ScaleFmt.PER_ROW_FP32)
    streams: dict[str, torch.Tensor] = {}
    if atom_id == AtomId.FP16:
        if scale_fmt is None:
            data = wf.half()
            return data.float(), {"data": data} if emit_streams else {}
        width, dtype, _ = ca.INT8_SCALE_LAYOUTS[scale_fmt]
        width = width or k
        blocks = torch.nn.functional.pad(wf, (0, -k % width)).reshape(n, -1, width)
        peak = blocks.abs().amax(-1)
        scale = peak.half() if dtype is ExecCodomain.F16 else peak
        if not bool((scale.isfinite() & ((peak == 0) | (scale > 0))).all()):
            raise ScaleRepresentabilityError("FP16 block peak outside scale range")
        step = scale.float().unsqueeze(-1)
        data = (blocks / torch.where(step == 0, 1, step)).half()
        if emit_streams:
            streams["data"] = data.reshape(n, -1)[:, :k].contiguous()
            if scale_fmt == ScaleFmt.PER_ROW_FP32:
                streams["rscale"] = scale[:, 0]
            else:
                streams["scale"] = scale
        return (data.float()*step).reshape(n, -1)[:, :k], streams
    if atom_id in (AtomId.INT8_SYM, AtomId.INT4_SYM, AtomId.INT2_SYM) and scale_fmt is not None:
        block_k, dtype, _ = ca.INT8_SCALE_LAYOUTS[scale_fmt]
        block_k = block_k or k
        nblocks = (k + block_k - 1) // block_k
        blocks = torch.nn.functional.pad(wf, (0, nblocks * block_k - k)).reshape(n, nblocks, block_k)
        qmax = ca.ATOM_SPECS[atom_id].quant_max_level
        digits, scales = _quantize_symmetric_digits(
            blocks, qmax, scale_dtype=torch.float16 if dtype is ExecCodomain.F16 else torch.float32,
        )
        scale_f32 = scales.float().unsqueeze(-1)
        data = digits.to(torch.int8)
        if emit_streams:
            streams["data"] = _pack_signed_digits(data.reshape(n, -1)[:, :k], ca.ATOM_SPECS[atom_id].bitwidth)
            streams["rscale" if scale_fmt == ScaleFmt.PER_ROW_FP32 else "scale"] = (
                scales[:, 0] if scale_fmt == ScaleFmt.PER_ROW_FP32 else scales
            ).contiguous()
        return (data.float() * scale_f32).reshape(n, -1)[:, :k].contiguous(), streams
    if atom_id == AtomId.ZERO:
        return torch.zeros_like(wf), streams
    if atom_id == AtomId.BF16:
        bf = wf.bfloat16()
        if emit_streams: streams["data"] = bf.view(torch.uint16).contiguous()
        return bf.to(torch.float32), streams
    if atom_id == AtomId.FP32:
        if emit_streams: streams["data"] = wf.contiguous()
        return wf, streams
    if atom_id == AtomId.FP4_E2M1:
        wd, wsc, wg = quantize_nvfp4_ldlq_2d(wf, hessian_64) if (hessian_64 is not None and (k % 64) == 0) else quantize_nvfp4_2d(wf)
        deq = (torch.tensor(_FP4_LUT, dtype=torch.float32, device=wf.device)[_unpack_nib4(wd, n, k // 16, 16)] * wsc.view(torch.float8_e4m3fn).to(torch.float32).reshape(n, k // 16, 1) * float(wg.item())).reshape(n, k)
        if emit_streams:
            streams["data"], streams["scale"], streams["gscale"] = wd.contiguous(), wsc.contiguous(), wg.to(torch.float32).reshape(1).contiguous()
            streams["rscale"] = (deq.abs().amax(dim=-1) / 126.0).clamp_min(1e-7).to(torch.float32).contiguous()
        return deq, streams
    if atom_id == AtomId.FP8_E4M3:
        blks = wf.reshape(n, k // 32, 32)
        exp_i = torch.ceil(torch.log2(blks.abs().amax(dim=-1).clamp_min(1e-12) / 448.0)).to(torch.int32).clamp(-126, 127)
        sc_f = torch.pow(2.0, exp_i.float())
        q8 = (blks / sc_f.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        if emit_streams:
            streams["data"], streams["scale"] = q8.view(torch.uint8).reshape(n, k).contiguous(), (exp_i + 127).to(torch.uint8).contiguous()
        return (q8.to(torch.float32) * sc_f.unsqueeze(-1)).reshape(n, k), streams
    if atom_id == AtomId.LUT4_16:
        lut_cb = tuple(codebook)[:16]
        if per_row_i8:
            lut_max = float(max(abs(v) for v in lut_cb))
            lut_i8 = torch.round(torch.tensor(list(lut_cb), dtype=torch.float32, device=wf.device) / lut_max * 127.0).clamp(-127, 127).to(torch.int8)
            rsc = (wf.abs().amax(dim=-1).clamp_min(1e-8) / 127.0).clamp_min(1e-8).to(torch.float32)
            idxs = ((wf / rsc.unsqueeze(-1)).unsqueeze(-1) - lut_i8.float()).abs().argmin(dim=-1)
            if emit_streams:
                streams["data"], streams["lut"], streams["rscale"] = _pack_nib4(idxs, n, nb * 32), lut_i8.contiguous(), rsc.contiguous()
            return (lut_i8.float()[idxs] * rsc.unsqueeze(-1)).reshape(n, k), streams
        q_hat, codes, sc = quantize_block64_ldlq(wf, hessian_64, bits=4, codebook=lut_cb)
        if emit_streams:
            streams["data"], streams["lut"], streams["scale"] = _pack_nib4(codes, n, nb * 32), torch.tensor(list(lut_cb), dtype=torch.float32, device=wf.device).contiguous(), sc.to(torch.float16).contiguous()
        return q_hat, streams
    if atom_id == AtomId.INT4_ASYM_ZP:
        wb = wf.reshape(n, nb, 64)
        mn16, sc16 = wb.amin(dim=-1).to(torch.float16), ((wb.amax(dim=-1) - wb.amin(dim=-1)) / 15.0).clamp_min(1e-7).to(torch.float16)
        scf, mnf = sc16.to(torch.float32), mn16.to(torch.float32)
        q = torch.round((wb - mnf.unsqueeze(-1)) / scf.unsqueeze(-1)).clamp(0, 15)
        if emit_streams:
            streams["data"], streams["scale"] = _pack_nib4(q.to(torch.int64), n, nb * 32), torch.stack((sc16, mn16), dim=-1).contiguous()
        return (q.float() * scf.unsqueeze(-1) + mnf.unsqueeze(-1)).reshape(n, k), streams
    if atom_id in (AtomId.INT4_SYM, AtomId.INT6_SYM, AtomId.INT8_SYM):
        bits = 4 if atom_id == AtomId.INT4_SYM else (6 if atom_id == AtomId.INT6_SYM else 8)
        qmax = (1 << (bits - 1)) - 1
        q_hat, codes, sc = quantize_block64_ldlq(wf, hessian_64, bits=bits, per_row_scale=is_row)
        if emit_streams:
            streams["rscale" if is_row else "scale"] = (sc[:, 0].to(torch.float32) if is_row else sc.to(torch.float16)).contiguous()
            if atom_id == AtomId.INT4_SYM:
                streams["data"] = _pack_nib4(((codes - qmax).to(torch.int32) & 0xF).to(torch.int64), n, nb * 32)
            elif atom_id == AtomId.INT6_SYM:
                streams["data"] = _pack_int6_words(codes, n, nb).to(torch.int32).reshape(n, nb, 12).contiguous()
            else:
                streams["data"] = (codes - 127).clamp(-127, 127).to(torch.int8).reshape(n, k).contiguous()
        return q_hat, streams
    if atom_id == AtomId.STREAM_LUT_I8:
        return _quantize_stream_lut_2d(wf, bits_per_index=2, stages=1, is_i8=True, scale_fmt=scale_fmt or ScaleFmt.PER_ROW_FP32, emit_streams=emit_streams)
    raise ValueError(f"Unsupported atom: {atom_id.name}")


def _pack_index_bits(idxs: torch.Tensor, b: int, n: int, nb: int) -> torch.Tensor:
    if b == 4:
        return _pack_nib4(idxs, n, nb * 32)
    codes = idxs.to(torch.uint8).reshape(n, nb, 64) & ((1 << b) - 1)
    if b in (3, 6):
        if b == 3:
            codes = codes[..., ::2] | (codes[..., 1::2] << 3)
        x, y, z, w = codes.reshape(n, nb, -1, 4).unbind(-1)
        return torch.stack((x | (y << 6), (y >> 2) | (z << 4), (z >> 4) | (w << 2)), dim=-1).flatten(-2)
    group = 8 // b
    packed = codes[..., ::group]
    for i in range(1, group):
        packed = packed | (codes[..., i::group] << (i * b))
    return packed


_LLOYD_MAX_STREAM_I8_LEVELS: dict[int, tuple[int, ...]] = {
    **STREAM_I8_LEVELS,
    2: (-3, -1, 1, 3),
    3: (-12, -8, -4, -1, 1, 4, 8, 12),
}
_LLOYD_MAX_STREAM_F32_LEVELS: dict[int, tuple[float, ...]] = {
    **STREAM_F32_LEVELS,
    2: (-1.0, -0.2998, 0.2998, 1.0),
    3: (-1.0, -0.6245, -0.3513, -0.1139, 0.1139, 0.3513, 0.6245, 1.0),
}
_LLOYD_MAX_OUTER_SIGMA: dict[int, float] = {1: 0.7979, 2: 1.5104, 3: 2.1520, 4: 2.7326, 6: 3.5000}


def _stream_lut_levels(bits_per_index: int, is_i8: bool) -> tuple[int, ...] | tuple[float, ...]:
    return (_LLOYD_MAX_STREAM_I8_LEVELS if is_i8 else _LLOYD_MAX_STREAM_F32_LEVELS)[int(bits_per_index)]


def _fit_codebook_scales(
    values: torch.Tensor,
    lut_f32: torch.Tensor,
    *,
    bits: int,
    scale_dtype: torch.dtype,
    n_iters: int = 3,
) -> torch.Tensor:
    """Compute MSE-optimal per-group scale for a codebook, preserving exact zero groups."""
    wf = values.to(torch.float32)
    lut = torch.sort(lut_f32.to(device=wf.device, dtype=torch.float32)).values
    mids = (0.5 * (lut[1:] + lut[:-1])).contiguous()
    max_lvl = float(lut.abs().amax().clamp_min(1e-8).item())
    amax = wf.abs().amax(dim=-1)
    nonzero = amax > 0.0
    rms = wf.pow(2).mean(dim=-1).sqrt()
    alpha = _LLOYD_MAX_OUTER_SIGMA.get(int(bits), max(1.0, 0.7 * float(bits)))
    sc_ls = (rms * (alpha / max_lvl)).clamp_min(1e-8)
    for _ in range(max(1, int(n_iters))):
        q = lut[torch.bucketize(wf / sc_ls.unsqueeze(-1), mids)]
        den = q.pow(2).sum(dim=-1)
        num = (wf * q).sum(dim=-1)
        sc_ls = torch.where((den > 0.0) & (num > 0.0), num / den.clamp_min(1e-18), sc_ls).clamp_min(1e-8)
    sc_abs = (amax / max_lvl).clamp_min(1e-8)
    if scale_dtype == torch.float16:
        f16_max = float(torch.finfo(torch.float16).max)
        sc_ls_q = torch.where(nonzero, sc_ls.clamp(1e-7, f16_max), torch.zeros_like(sc_ls)).to(torch.float16)
        sc_abs_q = torch.where(nonzero, sc_abs.clamp(1e-7, f16_max), torch.zeros_like(sc_abs)).to(torch.float16)
    else:
        sc_ls_q = torch.where(nonzero, sc_ls, torch.zeros_like(sc_ls)).to(scale_dtype)
        sc_abs_q = torch.where(nonzero, sc_abs, torch.zeros_like(sc_abs)).to(scale_dtype)
    sf_ls = sc_ls_q.to(torch.float32).unsqueeze(-1)
    sf_abs = sc_abs_q.to(torch.float32).unsqueeze(-1)
    q_ls = lut[torch.bucketize(wf / torch.where(sf_ls == 0.0, 1.0, sf_ls), mids)] * sf_ls
    q_abs = lut[torch.bucketize(wf / torch.where(sf_abs == 0.0, 1.0, sf_abs), mids)] * sf_abs
    err_ls = (wf - q_ls).pow(2).sum(dim=-1)
    err_abs = (wf - q_abs).pow(2).sum(dim=-1)
    return torch.where(err_abs < err_ls, sc_abs_q, sc_ls_q)


def _quantize_stream_lut_2d(
    wf: torch.Tensor, *, bits_per_index: int = 2, stages: int = 1, is_i8: bool = True,
    scale_fmt: ScaleFmt = ScaleFmt.PER_ROW_FP32, pfx: str = "", fixed_rscale: torch.Tensor | None = None,
    emit_streams: bool = True,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Single canonical 1-stage / multi-stage RVQ StreamLut quantizer shared by packers and moment calibration."""
    n, k = int(wf.shape[0]), int(wf.shape[1])
    nb, b, st_n = k // 64, int(bits_per_index), max(1, int(stages))
    levels = _stream_lut_levels(b, is_i8)
    lut = torch.tensor(levels, dtype=torch.int8 if is_i8 else torch.float32, device=wf.device)
    lut_f32 = lut.float()
    mids = (0.5 * (lut_f32[1:] + lut_f32[:-1])).contiguous()
    streams: dict[str, torch.Tensor] = {}
    wf_rem, wf_acc = wf.reshape(n, nb, 64).clone(), torch.zeros((n, nb, 64), dtype=torch.float32, device=wf.device)
    for st in range(st_n):
        spfx = f"{pfx}s{st}_" if st_n > 1 else pfx
        if scale_fmt == ScaleFmt.PER_ROW_FP32:
            if st == 0 and fixed_rscale is not None:
                rsc_st = fixed_rscale.clamp_min(1e-8).to(torch.float32)
            else:
                rsc_st = _fit_codebook_scales(wf_rem.reshape(n, k), lut_f32, bits=b, scale_dtype=torch.float32)
            sc_st = rsc_st.reshape(n, 1, 1)
            if emit_streams:
                streams[f"{spfx}rscale"] = rsc_st.contiguous()
                if st_n > 1 and st == 0: streams[f"{pfx}rscale"] = rsc_st.contiguous()
        elif scale_fmt == ScaleFmt.BLK64_FP16:
            bsc_st = _fit_codebook_scales(wf_rem, lut_f32, bits=b, scale_dtype=torch.float16)
            sc_st = bsc_st.to(torch.float32).reshape(n, nb, 1)
            if emit_streams:
                streams[f"{spfx}scale"] = bsc_st.contiguous()
        else:
            sc_st = torch.ones((n, 1, 1), dtype=torch.float32, device=wf.device)
        normalized = wf_rem / torch.where(sc_st == 0.0, 1.0, sc_st)
        idxs = torch.bucketize(normalized, mids)
        q_val = lut_f32[idxs] * sc_st
        wf_acc = wf_acc + q_val
        wf_rem = wf_rem - q_val
        if emit_streams:
            streams[f"{spfx}data"] = _pack_index_bits(idxs, b, n, nb).reshape(n, nb, -1).contiguous()
            streams[f"{spfx}lut"] = lut.contiguous()
    return wf_acc.reshape(n, k), streams


def _quantize_mixed_radix_lane_2d(wl: torch.Tensor, bv: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Canonical single-base blk64 mixed-radix quantizer returning ``(u_int64, scale_fp16, recon_f32)``."""
    midpoint = 0.5 * (bv - 1)
    if bv <= 5:
        lut = torch.arange(bv, dtype=torch.float32, device=wl.device) - midpoint
        scale = _fit_codebook_scales(wl, lut, bits=max(1, (bv - 1).bit_length()), scale_dtype=torch.float16)
        step = scale.float().unsqueeze(-1)
        norm = wl / torch.where(step == 0.0, 1.0, step)
        digits = (norm + midpoint).round().clamp(0.0, float(bv - 1))
        return digits.to(torch.int64), scale.unsqueeze(-1), (digits - midpoint) * step
    digits, scale = _quantize_symmetric_digits(wl, midpoint, scale_dtype=torch.float16, zero_point=midpoint)
    scale = scale.unsqueeze(-1)
    return digits.to(torch.int64), scale, (digits - midpoint) * scale.float()


def _quantize_carry_free_mr_2d(w_mr: torch.Tensor, qmax: int, *, unsigned_intra_block: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Canonical carry-free mixed-radix per-row quantizer returning ``(q_i32, rscale_f32, bias_f32)``."""
    qm = max(1, int(qmax))
    if unsigned_intra_block:
        w_min = w_mr.amin(dim=-1)
        w_max = w_mr.amax(dim=-1)
        is_sign_pure = (w_min >= 0.0) | (w_max <= 0.0)
        bias = torch.where(is_sign_pure, 0.5 * (w_min + w_max), w_mr.mean(dim=-1))
        wc = w_mr - bias.unsqueeze(-1)
    else:
        bias = torch.zeros((w_mr.shape[0],), dtype=torch.float32, device=w_mr.device)
        wc = w_mr
    digits, scale = _quantize_symmetric_digits(wc, qm)
    return digits.to(torch.int32), scale, bias


def _quantize_block_mr(
    values: torch.Tensor, limit: int, block: int, *, affine: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rows, k = values.shape
    parts = []
    for group in (values[:, :k // block * block], values[:, k // block * block:]):
        if group.numel():
            width = min(group.shape[-1], block)
            digits, scale, bias = _quantize_carry_free_mr_2d(group.reshape(-1, width), limit, unsigned_intra_block=affine)
            rec = digits.float() * scale[:, None] + bias[:, None]
            parts.append(tuple(t.reshape(rows, -1) for t in (digits, scale, bias, rec)))
    digits, scales, biases, reconstructed = (torch.cat(items, dim=1) for items in zip(*parts))
    return digits, torch.stack((scales, biases)) if affine else scales, reconstructed


def _pack_mr_digits(q: torch.Tensor, col_pack: int, base_w: int) -> torch.Tensor:
    n, k = q.shape
    n_pad = (-n) % col_pack
    digits = torch.nn.functional.pad(q, (0, 0, 0, n_pad)) if n_pad else q
    packed = torch.zeros(((n + n_pad) // col_pack, k), dtype=torch.int32, device=q.device)
    for lane in range(col_pack):
        packed += digits[lane::col_pack] * (base_w ** lane)
    return packed.clamp(-128, 127).to(torch.int8).contiguous()


def _activation_scale_format(fmt):
    if fmt == ScaleFmt.BLK512_FP16:
        return ScaleFmt.BLK512_FP32
    if fmt in (ScaleFmt.BLK64_FP16, ScaleFmt.BLK128_FP16):
        return ScaleFmt.BLK64_FP32 if fmt == ScaleFmt.BLK64_FP16 else ScaleFmt.BLK128_FP32
    return fmt


def bilinear_i8_operand_components(
    values: torch.Tensor, expr: ca.ResidualCode, *, streams: dict[str, torch.Tensor] | None = None, activation: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reconstruct the base, coarse base, and residual used in the three bilinear products."""
    values = values.float()
    block, _, _ = ca.INT8_SCALE_LAYOUTS[expr.base.scale_fmt]
    scale_key = "scale" if block else "rscale"
    fmt = _activation_scale_format(expr.base.scale_fmt) if activation and expr.packed_residual_bits == 8 else expr.base.scale_fmt
    base, packed = _quantize_atom_2d(values, AtomId.INT8_SYM, scale_fmt=fmt)
    base_scale = packed[scale_key].float()
    if streams is not None:
        streams.update({f"base_{key}": value for key, value in packed.items()})
    return _bilinear_components(values, expr, base, base_scale, streams, activation=activation)


def _bilinear_components(values, expr, base, base_scale, streams=None, *, activation=False):
    k = values.shape[-1]
    block = ca.INT8_SCALE_LAYOUTS[expr.base.scale_fmt][0]
    scale_key = "scale" if block else "rscale"
    qmax = ca.ATOM_SPECS[AtomId.INT8_SYM].quant_max_level

    def quantize(x, scale, limit):
        width = block or k
        if k % width:
            step = scale.reshape(len(values), -1).repeat_interleave(width, dim=-1)[:, :k]
        else:
            step = scale.reshape(len(values), -1, 1)
            x = x.reshape(len(values), -1, width)
        digits = (x / torch.where(step == 0, 1, step)).round_().clamp_(-limit, limit)
        data = digits.reshape_as(values).int() if streams is not None else None
        return data, (digits * step).reshape_as(values)

    radix = expr.residual.radix_spec if expr.is_bilinear_i8_mr else None
    res_limit = radix.q_w_max if radix else ca.ATOM_SPEC_BY_NAME[expr.residual.kind.value].quant_max_level
    packed_bits = expr.packed_residual_bits
    res_scale = base_scale / (8 if packed_bits == 2 else 2 * res_limit + 1)
    if packed_bits < 8 and ca.INT8_SCALE_LAYOUTS[expr.residual.scale_fmt][1] is ExecCodomain.F16:
        res_scale = res_scale.half()
    if packed_bits == 2:
        # Four midpoint levels in a base quantization cell, stored as
        # two's-complement j and expanded to the odd INT8 digit 2j+1.
        step = res_scale.float().repeat_interleave(block, -1)[:, :k]
        normalized = (values-base) / torch.where(step == 0, 1, step)
        res_digits = ((normalized-1)*0.5).round().clamp(-2, 1).int()
        residual = (2*res_digits+1).float()*step
    else:
        res_digits, residual = quantize(values - base, res_scale.float(), res_limit)
    coarse = base
    if streams is not None:
        streams[f"res_{scale_key}"] = res_scale
        streams["res_data"] = (
            _pack_mr_digits(res_digits, radix.col_pack, radix.base_w) if radix else _pack_signed_digits(res_digits, packed_bits)
        )
    if radix is not None:
        coarse_scale = base_scale * qmax / radix.q_a_max
        coarse_digits, coarse = quantize(base, coarse_scale, radix.q_a_max)
        if streams is not None:
            streams[f"base_coarse_{scale_key}"] = coarse_scale
            streams["base_coarse_data"] = _pack_mr_digits(coarse_digits, radix.row_pack, radix.base_a)
    return base, coarse, residual


def pack_ozaki_iii_2d(
    wf: torch.Tensor, expr: ca.OzakiCrtCode, *, emit_streams: bool = True, overflow_flag=None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Exact phase-absorbing block-scaled & cyclotomic supercomplex Ozaki-III / Ozaki-IIIC CRT packer.

    Returns ``(w_hat_f32, slices_i8[P*active_C_p, N, K_eff], rscale_eff_f32[planes * n_blocks * N])`` where:
      - ``eff_bk = ozaki_effective_block_size(K_eff, expr.block_size)``, ``n_blocks = K_eff // eff_bk``.
      - Plane 0: ``SW[(0 * n_blocks + b) * N + n] = rscale[b, n] * sqrt(prod(moduli))``
      - When ``expr.unsigned_intra_block`` is True (real tensors):
        Plane 1: ``mid_W[b, n]``, Plane 2: ``sum_Wc[b, n] = sum_{k in b} (w_int * rscale)``
        for exact per-block 2-FMA bilateral affine epilogue recovery:
            ``Y_b = (A_b^c @ W_b^c^T) + mid_W_b * sum(A_b) + mid_A_b * sum(W_b^c)``.
      - When ``is_cplx`` is True, evaluates exact forward cyclotomic NTT roots
        ``omega_{r,t} = zeta_j^{t(2r+1)} mod m_j`` across all ``c_p = 2^{p-1}`` supercomplex coordinates.
    """
    from .ozaki_cyclotomic import pack_ozaki_blocks

    rows, k = wf.shape
    cp = expr.active_phase_channels
    if wf.is_complex():
        from .phase_codec import coefficients
        if cp == 1 and bool(torch.count_nonzero(wf.imag)):
            raise ValueError("Nonreal weight reached scalar Ozaki packing without phase lowering")
        coords = coefficients(wf, cp)
    else:
        coords = list(torch.nn.functional.pad(wf, (0, -k % cp)).reshape(rows, -1, cp).unbind(-1))
    layout = expr.layout(k * cp if wf.is_complex() else k)
    hat, packed, scales = pack_ozaki_blocks(
        coords, layout.moduli, layout.phase_bits, expr.mantissa_bits, layout.block, layout.affine,
        emit_streams=emit_streams, overflow_flag=overflow_flag,
    )
    if wf.is_complex() and cp > 1:
        w_hat = torch.complex(hat[:, 0], hat[:, cp // 2])
    else:
        w_hat = hat.transpose(1, 2).reshape(rows, -1)[:, :k]
    return w_hat.contiguous(), packed, scales


# 3. Factored Offline Weight Packer for SolvedTileGraph
@dataclass(frozen=True)
class PackedWeightEntry:
    edge_name: str; state_dict_key: str; shape: tuple[int, ...]; num_elems: int; codec_label: str; exec_codomain: ExecCodomain
    basis: str; fwht64_absorbed: bool; raw_bytes: int; packed_bytes: int; aligned_bytes: int; byte_offset: int
    tail_scale_offset_bytes: int | None; align_bytes: int = EDGE_BUFFER_ALIGN_BYTES; storage_dtype: str = "bf16"
    scale_count: int = 0; stream_offsets: tuple[tuple[str, int, int], ...] = (); codec_expr: CodecExpr | None = None

@dataclass(frozen=True)
class PackedWeightBundle:
    node_sku: str; packed_tensors: dict[str, Any]; entries: dict[str, PackedWeightEntry]; packed_bytes: int; raw_bytes: int
    aligned_packed_bytes: int = 0; fwht64_absorbed_edges: tuple[str, ...] = (); align_bytes: int = EDGE_BUFFER_ALIGN_BYTES
    frame_variants: tuple[tuple[str, str, str], ...] = ()
    @property
    def compression_ratio(self) -> float: return 1.0 if self.packed_bytes <= 0 else float(self.raw_bytes) / float(self.packed_bytes)
    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "node_sku": self.node_sku, "num_weights": len(self.entries), "raw_bytes": int(self.raw_bytes),
            "packed_bytes": int(self.packed_bytes), "aligned_packed_bytes": int(self.aligned_packed_bytes),
            "compression_ratio": round(self.compression_ratio, 4), "align_bytes": int(self.align_bytes),
            "fwht64_absorbed_edges": list(self.fwht64_absorbed_edges),
            "frame_variants": [{"variant_edge": v, "base_edge": b, "frame_key": fk} for v, b, fk in self.frame_variants],
            "entries": {k: {f: list(e.shape) if f == "shape" else e.exec_codomain.value if f == "exec_codomain" else getattr(e, f) for f in ("state_dict_key", "shape", "num_elems", "codec_label", "exec_codomain", "basis", "fwht64_absorbed", "raw_bytes", "packed_bytes", "aligned_bytes", "byte_offset", "tail_scale_offset_bytes", "align_bytes", "storage_dtype", "scale_count")} for k, e in self.entries.items()},
        }

def _resolve_sd_key(edge_name: str, state_dict: Mapping[str, Any], key_map: Mapping[str, str] | None) -> str:
    if edge_name in state_dict: return edge_name
    if key_map and (m := key_map.get(edge_name)) in state_dict: return str(m)
    norm: dict[str, list[str]] = {}
    for k in state_dict: norm.setdefault(str(k).replace(".", "_"), []).append(str(k))
    for c in [edge_name, edge_name.replace(".", "_")] + [s for p in ("p_", "b_", "c_", "l__self___") if edge_name.startswith(p) for s in (edge_name[len(p):], edge_name[len(p):].replace(".", "_"))]:
        if (ms := norm.get(c)) and len(ms) == 1: return ms[0]
    raise KeyError(f"Weight edge {edge_name!r} not found in state_dict")

def _fwht_pow2_torch(x: torch.Tensor, mask: int = 0, *, inverse: bool = False) -> torch.Tensor:
    """Exact orthogonal Walsh-Hadamard transform on the last axis for any power-of-2 width ``w <= 64``."""
    w = int(x.shape[-1])
    if w <= 1:
        return x
    if (w & (w - 1)) != 0:
        raise ValueError(f"_fwht_pow2_torch requires power-of-2 width, got {w}")
    h = x.to(torch.float32)
    if mask and not inverse:
        signs = torch.tensor([-1.0 if ((mask >> i) & 1) else 1.0 for i in range(w)], dtype=torch.float32, device=h.device)
        h = h * signs
    step = 1
    while step < w:
        h = h.reshape(*h.shape[:-1], w // (2 * step), 2, step)
        a, b = h[..., 0, :], h[..., 1, :]
        h = torch.stack((a + b, a - b), dim=-2).reshape(*x.shape)
        step *= 2
    h = h * (1.0 / math.sqrt(float(w)))
    if mask and inverse:
        signs = torch.tensor([-1.0 if ((mask >> i) & 1) else 1.0 for i in range(w)], dtype=torch.float32, device=h.device)
        h = h * signs
    return h


def _apply_ortho_torch(wf: torch.Tensor, basis: Any, *, inverse: bool = False) -> torch.Tensor:
    if basis.kind == OrthoKind.PLAIN_FWHT:
        return _fwht64_core(wf) if int(wf.shape[-1]) >= 64 else _fwht_pow2_torch(wf, inverse=inverse)
    if basis.kind == OrthoKind.RADEMACHER_FWHT:
        m = int(basis.rad_sign_mask) & _MASK64
        return _fwht64_core(wf, mask=m, inverse=inverse) if int(wf.shape[-1]) >= 64 else _fwht_pow2_torch(wf, mask=m, inverse=inverse)
    return wf

def _pack_streams_recursive(wf: torch.Tensor, expr: CodecExpr, pfx: str, out: dict[str, torch.Tensor], *, fixed_rscale: torch.Tensor | None = None, absorb_fwht64: bool = True, per_row_i8: bool = False, act_rms: torch.Tensor | None = None) -> torch.Tensor:
    n, k = int(wf.shape[0]), int(wf.shape[1]); nb = k // 64
    if isinstance(expr, ca.DiagonalGauge):
        if expr.folded_into_norm:
            return _pack_streams_recursive(wf, expr.inner, pfx, out, fixed_rscale=fixed_rscale, absorb_fwht64=absorb_fwht64, per_row_i8=per_row_i8, act_rms=act_rms)
        # Per-K-channel gauge vector of length K (nb * 64 floats) matching air_emitter kb*64 indexing.
        # Uses calibrated activation RMS via solve_diagonal_gauge when supplied, else weight-RMS balancer.
        alpha = max(0.0, min(1.0, float(expr.alpha)))
        if act_rms is not None:
            a_vec = act_rms.detach().to(device=wf.device, dtype=torch.float32).reshape(-1)
            if int(a_vec.numel()) != k:
                raise ValueError(f"DiagonalGauge act_rms length {int(a_vec.numel())} != weight K={k}")
            d = solve_diagonal_gauge(wf, a_vec, alpha=alpha, max_ratio=8.0)[0].to(torch.float32).contiguous()
        else:
            chan_rms = wf.pow(2).mean(dim=0).sqrt().clamp_min(1e-6)
            geo = torch.exp(chan_rms.log().mean())
            d = (geo / chan_rms).pow(alpha).clamp(0.125, 8.0).to(torch.float32).contiguous()
        out[f"{pfx}diag"] = d
        w_scaled = (wf * d.unsqueeze(0)).contiguous()
        w_hat_scaled = _pack_streams_recursive(w_scaled, expr.inner, f"{pfx}dg_", out, fixed_rscale=fixed_rscale, absorb_fwht64=absorb_fwht64, per_row_i8=per_row_i8, act_rms=None)
        return (w_hat_scaled / d.unsqueeze(0)).contiguous()
    if isinstance(expr, ca.OrthoWrap):
        if not absorb_fwht64: return _pack_streams_recursive(wf, expr.inner, pfx, out, fixed_rscale=fixed_rscale, absorb_fwht64=False, per_row_i8=per_row_i8, act_rms=act_rms)
        tr_inv = bool(expr.is_transposed)
        wt_hat = _pack_streams_recursive(_apply_ortho_torch(wf, expr.basis, inverse=tr_inv), expr.inner, pfx, out, fixed_rscale=fixed_rscale, absorb_fwht64=True, per_row_i8=per_row_i8, act_rms=act_rms)
        return _apply_ortho_torch(wt_hat, expr.basis, inverse=not tr_inv)
    if isinstance(expr, ca.StreamLutCode):
        if expr.entropy_wrap in ("rans", "mealy_rans"):
            is_mealy = expr.entropy_wrap == "mealy_rans"
            n_st = max(1, int(expr.stages))
            from .codec_micro_ir import (
                _RANS_CUM_0, _RANS_CUM_1, _RANS_FSH_0, _RANS_FSH_1, _RANS_L, _RANS_LUT_0, _RANS_LUT_1,
            )
            fsh0_t = torch.tensor(_RANS_FSH_0, dtype=torch.int32, device=wf.device)
            cum0_t = torch.tensor(_RANS_CUM_0, dtype=torch.int32, device=wf.device)
            fsh1_t = torch.tensor(_RANS_FSH_1, dtype=torch.int32, device=wf.device)
            cum1_t = torch.tensor(_RANS_CUM_1, dtype=torch.int32, device=wf.device)
            lut_sz = 2048 if is_mealy else 1024
            lut_t = torch.zeros((lut_sz,), dtype=torch.int32, device=wf.device)
            lut_t[:32] = torch.tensor(_RANS_LUT_0, dtype=torch.int32, device=wf.device)
            if is_mealy:
                lut_t[32:64] = torch.tensor(_RANS_LUT_1, dtype=torch.int32, device=wf.device)
            wf_rem = wf.reshape(n, nb, 64).clone()
            wf_acc = torch.zeros_like(wf_rem)
            for st_i in range(n_st):
                spfx = f"{pfx}s{st_i}_" if n_st > 1 else pfx
                amax = wf_rem.abs().amax(dim=-1, keepdim=True)
                sc = (amax / 7.0).clamp_min(1e-7)
                inv = torch.where(amax > 1e-12, 7.0 / amax.clamp_min(1e-12), torch.zeros_like(amax))
                lat_off = torch.zeros_like(wf_rem)
                if expr.lattice_coset in ("e8", "d8", "d4") and st_i == n_st - 1:
                    g_sz = 8 if expr.lattice_coset in ("e8", "d8") else 4
                    wn = wf_rem * inv
                    wng = wn.reshape(n, nb, 64 // g_sz, g_sz)
                    e0 = (wng - torch.round(wng)).pow(2).sum(dim=-1)
                    e1 = ((wng - 0.0625) - torch.round(wng - 0.0625)).pow(2).sum(dim=-1)
                    cbit = (e1 < e0).to(torch.uint8)
                    out[f"{pfx}coset"] = cbit.contiguous()
                    lat_off = (cbit.to(torch.float32).unsqueeze(-1) * 0.0625).expand(n, nb, 64 // g_sz, g_sz).reshape(n, nb, 64)
                q_all = torch.round(wf_rem * inv - lat_off).clamp(-7.0, 7.0).to(torch.int32)
                q0, q1 = q_all[..., 0::2], q_all[..., 1::2]
                s0, s1 = (q0 + 7).to(torch.long), (q1 + 7).to(torch.long)
                if is_mealy:
                    neg0 = q0 < 0
                    f1sh = torch.where(neg0, fsh1_t[s1], fsh0_t[s1])
                    c1_v = torch.where(neg0, cum1_t[s1], cum0_t[s1])
                else:
                    f1sh, c1_v = fsh0_t[s1], cum0_t[s1]
                f1 = torch.ones_like(f1sh) << f1sh
                f0sh, c0_v = fsh0_t[s0], cum0_t[s0]
                f0 = torch.ones_like(f0sh) << f0sh
                # Exact Duda rANS 2-symbol encode with state-bound renormalization (x >= (L/M)*B * freq[s0] = 2048*freq[s0]):
                x_st = ((torch.full_like(f1sh, _RANS_L) >> f1sh) << 5) + c1_v + (_RANS_L & (f1 - 1))
                need_rn = x_st >= (f0 << 11)
                w_out = torch.where(need_rn, x_st & 0xFF, torch.zeros_like(x_st))
                cnt_out = need_rn.to(torch.uint16)
                x_st = torch.where(need_rn, x_st >> 8, x_st)
                st_final = ((x_st >> f0sh) << 5) + c0_v + (x_st & (f0 - 1))
                out[f"{spfx}rans_words"] = w_out.to(torch.uint16).contiguous()
                out[f"{spfx}rans_states"] = st_final.to(torch.int32).contiguous()
                out[f"{spfx}rans_counts"] = cnt_out.contiguous()
                out[f"{spfx}rans_lut"] = lut_t.clone().contiguous()
                if expr.scale_fmt == ScaleFmt.BLK64_FP16:
                    sc_h = sc.squeeze(-1).to(torch.float16).contiguous()
                    out[f"{spfx}scale"] = sc_h
                    sc_eff = sc_h.to(torch.float32).unsqueeze(-1)
                else:
                    out[f"{spfx}rscale"] = sc.squeeze(-1).to(torch.float32).contiguous()
                    sc_eff = sc
                q_val = (q_all.to(torch.float32) + lat_off) * sc_eff
                wf_acc = wf_acc + q_val
                wf_rem = wf_rem - q_val
            return wf_acc.reshape(n, k)
        w_hat, st_map = _quantize_stream_lut_2d(wf, bits_per_index=int(expr.bits_per_index), stages=int(expr.stages), is_i8=(expr.codebook_codomain == ExecCodomain.I8), scale_fmt=expr.scale_fmt, pfx=pfx, fixed_rscale=fixed_rscale, emit_streams=True)
        out.update(st_map)
        if expr.lattice_coset in ("e8", "d8", "d4"):
            g_sz = 8 if expr.lattice_coset in ("e8", "d8") else 4
            out[f"{pfx}coset"] = torch.zeros((n, nb, 64 // g_sz), dtype=torch.uint8, device=wf.device)
        return w_hat
    if isinstance(expr, ca.SparseOutlierSplit):
        if expr.native_i8_bulk:
            bulk, idx, values = _separate_topk(wf, expr.block_size, expr.k_outliers)
            out[f"{pfx}sp_idx"], out[f"{pfx}sp_val"] = idx.byte(), values
            rec = _pack_streams_recursive(bulk, expr.bulk, f"{pfx}bulk_", out)
            return rec.view(n, nb, expr.block_size).scatter_(-1, idx, values).view_as(wf)
        if (k_out := int(expr.k_outliers)) > 0:
            wb = wf.reshape(n, nb, 64)
            idx = torch.topk(wb.abs(), k=k_out, dim=-1, largest=True, sorted=True).indices
            val = torch.gather(wb, dim=-1, index=idx)
            out_atom = expr.outlier.kind if isinstance(expr.outlier, ca.CodecAtom) else AtomKind.BF16
            rsc_fix: torch.Tensor | None = None
            if out_atom == AtomKind.INT8 and isinstance(expr.bulk, ca.StreamLutCode):
                rsc_fix = (wf.abs().amax(dim=-1).clamp_min(1e-8) / 127.0).clamp_min(1e-8).to(torch.float32)
                vq = torch.round(val / rsc_fix.reshape(n, 1, 1)).clamp(-127, 127).to(torch.int8).contiguous()
                sp_hat = vq.float() * rsc_fix.reshape(n, 1, 1)
            elif out_atom == AtomKind.FP32: vq = sp_hat = val.to(torch.float32).contiguous()
            elif out_atom == AtomKind.FP8_E4M3: vq_f8 = val.clamp(-448.0, 448.0).to(torch.float8_e4m3fn); vq, sp_hat = vq_f8.view(torch.uint8).contiguous(), vq_f8.to(torch.float32)
            elif out_atom == AtomKind.INT8: vq = torch.round(val).clamp(-127, 127).to(torch.int8).contiguous(); sp_hat = vq.to(torch.float32)
            else: vq_bf = val.bfloat16(); vq, sp_hat = vq_bf.view(torch.uint16).contiguous(), vq_bf.to(torch.float32)
            bulk_hat = _pack_streams_recursive(wb.clone().scatter_add_(dim=-1, index=idx, src=-sp_hat).reshape(n, k), expr.bulk, f"{pfx}bulk_", out, fixed_rscale=rsc_fix, absorb_fwht64=absorb_fwht64)
            out[f"{pfx}sp_idx"], out[f"{pfx}sp_val"] = idx.to(torch.uint8).contiguous(), vq
            return bulk_hat.reshape(n, nb, 64).scatter_add_(dim=-1, index=idx, src=sp_hat).reshape(n, k)
        b_hat = _pack_streams_recursive(wf, expr.bulk, f"{pfx}bulk_", out, absorb_fwht64=absorb_fwht64)
        return b_hat + _pack_streams_recursive(wf - b_hat, expr.outlier, f"{pfx}out_", out, absorb_fwht64=absorb_fwht64)
    if isinstance(expr, ca.ResidualCode):
        if expr.is_bilinear_i8:
            streams = {}
            base, _, residual = bilinear_i8_operand_components(wf, expr, streams=streams)
            out.update({f"{pfx}{name}": tensor.contiguous() for name, tensor in streams.items()})
            total = base + residual
            if expr.mmse_gauge:
                gain = ((wf * total).sum() / total.square().sum().clamp_min(torch.finfo(total.dtype).tiny)).reshape(1)
                out[f"{pfx}mmse_gain"] = gain
                total = gain * total
            return total
        inner_per_row = per_row_i8 and (expr.rank_r > 0)
        b_hat = _pack_streams_recursive(wf, expr.base, f"{pfx}base_", out, absorb_fwht64=absorb_fwht64, per_row_i8=inner_per_row)
        if expr.rank_r > 0 and min(n, k) > 1:
            kind = expr.residual.kind if isinstance(expr.residual, ca.CodecAtom) else None
            res_bits = {AtomKind.FP32: 32, AtomKind.BF16: 16}.get(
                kind, 4 if ca.effective_bpe(expr.residual) <= 4.75 else 8
            )
            svd_pk = pack_residual_svd_mmse(wf, b_hat, int(expr.rank_r), residual_bits=res_bits, mmse_gauge=bool(expr.mmse_gauge))
            out[f"{pfx}res_u"] = svd_pk["u_int"]  # type: ignore[assignment]
            out[f"{pfx}res_u_scale"] = svd_pk["u_scale"]  # type: ignore[assignment]
            out[f"{pfx}res_v"] = svd_pk["v_int"]  # type: ignore[assignment]
            out[f"{pfx}res_v_scale"] = svd_pk["v_scale"]  # type: ignore[assignment]
            out[f"{pfx}res_scale"] = torch.tensor([float(svd_pk["mmse_gain"])], dtype=torch.float32, device=wf.device)
            if expr.mmse_gauge:
                out[f"{pfx}mmse_gain"] = out[f"{pfx}res_scale"]
            return svd_pk["w_hat"]  # type: ignore[return-value]
        tot = b_hat + _pack_streams_recursive(wf - b_hat, expr.residual, f"{pfx}res_", out, absorb_fwht64=absorb_fwht64, per_row_i8=inner_per_row)
        if expr.mmse_gauge:
            g = ((wf * tot).sum() / tot.pow(2).sum().clamp_min(1e-12)).clamp(0.5, 2.0).to(torch.float32).reshape(1)
            out[f"{pfx}mmse_gain"], tot = g.contiguous(), tot * g
            for sk in (f"{pfx}base_scale", f"{pfx}res_scale"):
                if sk in out and out[sk].is_floating_point():
                    out[sk] = (out[sk].float() * g).to(out[sk].dtype).contiguous()
        if f"{pfx}rscale" not in out:
            out[f"{pfx}rscale"] = (tot.abs().amax(dim=-1) / 126.0).clamp_min(1e-7).to(torch.float32).contiguous()
        return tot
    if (k_strata := ca.resolve_k_axis_block_split_strata(expr, k)) is not None:
        perm = expr.k_permutation(k)
        index = None
        if all(sc == ca.ATOM_ZERO for _, _, sc in k_strata):
            return torch.zeros_like(wf)
        if perm and perm != tuple(range(k)):
            index = torch.tensor(perm, dtype=torch.long, device=wf.device)
            out[f"{pfx}perm_indices"] = index.to(torch.uint32)
            if act_rms is not None:
                act_rms = act_rms.reshape(-1).to(wf.device).index_select(0, index)
        hat = torch.zeros_like(wf)
        for i, (k0, kl, s_codec) in enumerate(k_strata):
            if s_codec == ca.ATOM_ZERO:
                continue
            cols = slice(k0, k0 + kl)
            panel = wf.index_select(-1, index[cols]) if index is not None else wf[:, cols].contiguous()
            rms = act_rms.reshape(-1)[cols] if act_rms is not None else None
            hat[:, cols] = _pack_streams_recursive(panel, s_codec, f"{pfx}s{i}_", out, absorb_fwht64=absorb_fwht64, per_row_i8=per_row_i8, act_rms=rms)
        if index is not None:
            hat = torch.empty_like(hat).index_copy_(-1, index, hat)
        return hat
    if isinstance(expr, ca.BlockSplitSum):
        active = [s for s in expr.strata if s.width > 0]
        if len(active) == 1: return _pack_streams_recursive(wf, active[0].codec, pfx, out, absorb_fwht64=absorb_fwht64, per_row_i8=per_row_i8)
        wb, hat, pos = wf.reshape(n, nb, 64), torch.zeros((n, nb, 64), dtype=wf.dtype, device=wf.device), 0
        for i, bstr in enumerate(active):
            w_s = int(bstr.width)
            spfx = f"{pfx}s{i}_"
            s_out: dict[str, torch.Tensor] = {}
            slice_w = wb[..., pos : pos + w_s]
            # Handle inner OrthoWrap strictly inside the w_s-lane stratum (never inflating to 64 lanes).
            unw_b = bstr.codec.unwrap_transforms()
            inner_ortho_wraps = tuple(
                (tr.basis, bool(tr.is_transposed))
                for tr in unw_b.outer_to_inner
                if isinstance(tr, ca.OrthoWrap) and tr.basis != ca.IDENTITY_BASIS and tr.basis.kind != OrthoKind.NONE
            )
            inner_bases = tuple(b for b, _tr in inner_ortho_wraps)
            if inner_bases and w_s < 64 and ((w_s & (w_s - 1)) != 0 or w_s < 2):
                raise ValueError(f"BlockSplitSum inner Hadamard OrthoWrap requires power-of-two stratum width >= 2, got width={w_s}")
            if isinstance(unw_b.core, ca.OzakiCrtCode) and w_s < 64:
                # Pack compact Ozaki strata directly at exact width w_s while preserving outer DiagonalGauge & OrthoWrap streams.
                oz_in = slice_w.clone()
                cur_pfx = spfx
                inv_steps: list[tuple[str, Any]] = []
                for tr in unw_b.outer_to_inner:
                    if isinstance(tr, ca.DiagonalGauge):
                        if not tr.folded_into_norm:
                            oz_2d = oz_in.reshape(n, nb * w_s)
                            chan_rms = oz_2d.pow(2).mean(dim=0).sqrt().clamp_min(1e-6)
                            geo = torch.exp(chan_rms.log().mean())
                            alpha_g = max(0.0, min(1.0, float(tr.alpha)))
                            d_w = (geo / chan_rms).pow(alpha_g).clamp(0.125, 8.0).to(torch.float32).reshape(nb, w_s)
                            d_full = torch.ones((nb, 64), dtype=torch.float32, device=wf.device)
                            d_full[:, pos : pos + w_s] = d_w
                            out[f"{cur_pfx}diag"] = d_full.reshape(nb * 64).contiguous()
                            oz_in = (oz_in * d_w.unsqueeze(0)).contiguous()
                            inv_steps.append(("diag", d_w))
                            cur_pfx = f"{cur_pfx}dg_"
                    elif isinstance(tr, ca.OrthoWrap) and absorb_fwht64:
                        if tr.basis != ca.IDENTITY_BASIS and tr.basis.kind != OrthoKind.NONE:
                            tr_inv = bool(tr.is_transposed)
                            oz_in = _apply_ortho_torch(oz_in, tr.basis, inverse=tr_inv)
                            inv_steps.append(("ortho", (tr.basis, tr_inv)))
                oz_hat_flat, oz_sl_flat, oz_sc_flat = pack_ozaki_iii_2d(oz_in.reshape(n * nb, w_s).contiguous(), unw_b.core)
                oz_hat = oz_hat_flat.reshape(n, nb, w_s)
                for kind_inv, obj_inv in reversed(inv_steps):
                    if kind_inv == "ortho":
                        b_inv, tr_inv = obj_inv
                        oz_hat = _apply_ortho_torch(oz_hat, b_inv, inverse=not tr_inv)
                    else:
                        oz_hat = (oz_hat / obj_inv.unsqueeze(0)).contiguous()
                hat[..., pos : pos + w_s] = oz_hat
                n_sl_oz, k_ws_oz = int(oz_sl_flat.shape[0]), int(oz_sl_flat.shape[-1])
                out[f"{cur_pfx}data"] = oz_sl_flat.reshape(n_sl_oz, n, nb, k_ws_oz).contiguous()
                out[f"{cur_pfx}rscale"] = oz_sc_flat.contiguous()
                pos += w_s
                continue
            if absorb_fwht64 and inner_ortho_wraps:
                for b_in, tr_in in inner_ortho_wraps:
                    slice_w = _apply_ortho_torch(slice_w, b_in, inverse=tr_in)
                inner_expr = bstr.codec
                while isinstance(inner_expr, ca.OrthoWrap):
                    inner_expr = inner_expr.inner
                sub = torch.zeros_like(wb)
                sub[..., :w_s] = slice_w
                rec_sub = _pack_streams_recursive(sub.reshape(n, k), inner_expr, spfx, s_out, absorb_fwht64=False, per_row_i8=per_row_i8)
                rec_w = rec_sub.reshape(n, nb, 64)[..., :w_s]
                for b_in, tr_in in reversed(inner_ortho_wraps):
                    rec_w = _apply_ortho_torch(rec_w, b_in, inverse=not tr_in)
                hat[..., pos : pos + w_s] = rec_w
            else:
                sub = torch.zeros_like(wb)
                sub[..., :w_s] = slice_w
                rec_sub = _pack_streams_recursive(sub.reshape(n, k), bstr.codec, spfx, s_out, absorb_fwht64=absorb_fwht64, per_row_i8=per_row_i8)
                hat[..., pos : pos + w_s] = rec_sub.reshape(n, nb, 64)[..., :w_s]
            # Strictly compact every per-block payload & sub-block scale stream from 64 lanes down to exact w_s active lanes (zero 2x inflation, zero silent fallback).
            s_micro = lower_codec_expr(bstr.codec, direction=Direction.DECODE, skip_fwht=False)
            spec_by_nm = {f"{spfx}{sp.name}": sp for sp in s_micro.inputs}
            for k_nm, t_val in s_out.items():
                sp_m = spec_by_nm.get(k_nm)
                if sp_m is not None and sp_m.role in (StreamRole.PAYLOAD, StreamRole.OUTPUT) and sp_m.block_bytes > 0 and w_s < 64:
                    bb64 = int(sp_m.block_bytes)
                    bb_ws = max(1, (bb64 * w_s + 63) // 64)
                    r_stride = max(1, int(getattr(sp_m, "row_pack_stride", 1)))
                    n_eff_rows = (n + r_stride - 1) // r_stride
                    raw_u8 = t_val.contiguous().view(torch.uint8)
                    if isinstance(unw_b.core, ca.OzakiCrtCode) and t_val.ndim == 3:
                        n_sl = int(t_val.shape[0])
                        k_blk = int(t_val.shape[2]) // nb
                        active_cp = int(unw_b.core.phase_channels) if unw_b.core.is_complex else 1
                        k_ws = max(1, ((w_s + active_cp - 1) // active_cp) if unw_b.core.is_complex else w_s)
                        if int(t_val.shape[1]) != n or int(t_val.shape[2]) != nb * k_blk:
                            raise ValueError(f"BlockSplitSum Ozaki stratum {k_nm!r} unexpected shape {tuple(t_val.shape)}")
                        out[k_nm] = raw_u8.reshape(n_sl, n, nb, k_blk)[..., :k_ws].contiguous()
                    else:
                        if int(raw_u8.numel()) != n_eff_rows * nb * bb64:
                            raise ValueError(f"BlockSplitSum stratum {k_nm!r} expected {n_eff_rows * nb * bb64} payload bytes before compaction, got {int(raw_u8.numel())}")
                        out[k_nm] = raw_u8.reshape(n_eff_rows, nb, bb64)[..., :bb_ws].contiguous()
                elif sp_m is not None and sp_m.role == StreamRole.SCALE and sp_m.dtype == "u8" and sp_m.block_bytes in (2, 4) and w_s < 64:
                    sub_blk = 16 if sp_m.block_bytes == 4 else 32
                    n_sub_full = 64 // sub_blk
                    n_sub_ws = max(1, (w_s + sub_blk - 1) // sub_blk)
                    raw_u8 = t_val.contiguous().view(torch.uint8)
                    if int(raw_u8.numel()) != n * nb * n_sub_full:
                        raise ValueError(f"BlockSplitSum stratum {k_nm!r} expected {n * nb * n_sub_full} scale bytes before compaction, got {int(raw_u8.numel())}")
                    out[k_nm] = raw_u8.reshape(n, nb, n_sub_full)[..., :n_sub_ws].contiguous()
                else:
                    out[k_nm] = t_val
            pos += w_s
        return hat.reshape(n, k)
    if isinstance(expr, ca.SubspaceSplitSum):
        r = max(1, min(int(expr.rank_r), min(n, k) - 1)) if min(n, k) > 1 else 1
        sub_bpe = ca.effective_bpe(expr.subspace)
        sub_bits = 16 if sub_bpe >= 12.0 else (4 if sub_bpe <= 4.75 else 8)
        svd_pk = pack_residual_svd_mmse(wf, torch.zeros_like(wf), r, residual_bits=sub_bits, mmse_gauge=False)
        out[f"{pfx}sub_u"] = svd_pk["u_int"]  # type: ignore[assignment]
        out[f"{pfx}sub_u_scale"] = svd_pk["u_scale"]  # type: ignore[assignment]
        out[f"{pfx}sub_v"] = svd_pk["v_int"]  # type: ignore[assignment]
        out[f"{pfx}sub_v_scale"] = svd_pk["v_scale"]  # type: ignore[assignment]
        s_hat: torch.Tensor = svd_pk["w_hat"]  # type: ignore[assignment]
        return s_hat + _pack_streams_recursive(wf - s_hat, expr.complement, f"{pfx}comp_", out, absorb_fwht64=absorb_fwht64)
    if isinstance(expr, ca.RecurrentCarryCodec):
        b_hat = _pack_streams_recursive(wf, expr.base, f"{pfx}base_", out, absorb_fwht64=absorb_fwht64, per_row_i8=per_row_i8)
        return b_hat + _pack_streams_recursive(wf - b_hat, expr.carry, f"{pfx}carry_", out, absorb_fwht64=absorb_fwht64, per_row_i8=per_row_i8)
    if isinstance(expr, ca.LogRangeCode):
        codes, meta = pack_log_range_1d(wf, bits=int(expr.bits), block_size=int(expr.block_size))
        out[f"{pfx}data"], out[f"{pfx}scale"] = codes.contiguous(), meta.contiguous()
        return unpack_log_range_1d(codes, meta, int(wf.numel()), bits=int(expr.bits), block_size=int(expr.block_size)).reshape(n, k)
    if isinstance(expr, ca.OzakiCrtCode):
        w_hat, slices_i8, rscale_eff = pack_ozaki_iii_2d(wf, expr)
        out[f"{pfx}data"], out[f"{pfx}rscale"] = slices_i8, rscale_eff
        return w_hat
    if isinstance(expr, ca.MixedRadixPack):
        cp = max(1, int(expr.col_pack))
        pad_n = (cp - (n % cp)) % cp
        w_mr = torch.nn.functional.pad(wf, (0, 0, 0, pad_n)) if pad_n > 0 else wf
        n_mr = int(w_mr.shape[0])
        if not expr.carry_free_mma:
            rads, cb, wb = expr.effective_radices, int(expr.hw_w_bits), w_mr.reshape(n_mr, nb, 64)
            u_lanes, sc_lanes, h_vals = [], [], []
            for v, bv in enumerate(rads):
                uv, sc, _ = _quantize_mixed_radix_lane_2d(wb[v::cp], bv)
                u_lanes.append(uv); sc_lanes.append(sc); h_vals.append(0.5 * float(bv - 1))
            pk64, stride_r = torch.zeros((n_mr // cp, nb, 64), dtype=torch.int64, device=wf.device), 1
            for uv, bv in zip(u_lanes, rads):
                pk64 = pk64 + uv * stride_r; stride_r *= int(bv)
            if cb <= 8: out[f"{pfx}data"] = (pk64 & 0xFF).to(torch.uint8).reshape(n_mr // cp, k).contiguous()
            elif cb <= 16: out[f"{pfx}data"] = (pk64 & 0xFFFF).to(torch.int16).reshape(n_mr // cp, k).contiguous()
            else: out[f"{pfx}data"] = (pk64 & 0xFFFFFFFF).to(torch.int32).reshape(n_mr // cp, k).contiguous()
            sc_full = torch.empty((n_mr, nb), dtype=torch.float16, device=wf.device)
            for v, sc in enumerate(sc_lanes): sc_full[v::cp] = sc.squeeze(-1)
            out[f"{pfx}scale"] = sc_full[:n].contiguous()
            cur, rec = pk64.clone(), torch.empty((n_mr, nb, 64), dtype=torch.float32, device=wf.device)
            for v, (bv, hv, sc) in enumerate(zip(rads, h_vals, sc_lanes)):
                dv = cur % int(bv); cur = torch.div(cur, int(bv), rounding_mode="floor")
                rec[v::cp] = (dv.float() - hv) * sc.to(torch.float32)
            return rec[:n].reshape(n, k)
        if expr.scale_fmt == ScaleFmt.BLK64_FP32:
            block = ca.INT8_SCALE_LAYOUTS[expr.scale_fmt][0]
            digits, scales, reconstructed = _quantize_block_mr(wf, expr.q_w_max, block, affine=expr.unsigned_intra_block)
            out[f"{pfx}data"] = _pack_mr_digits(digits, cp, expr.base_w)
            out[f"{pfx}scale"] = scales.contiguous()
            return reconstructed
        bw = int(expr.base_w)
        q, sc, bias = _quantize_carry_free_mr_2d(w_mr, int(expr.q_w_max), unsigned_intra_block=bool(expr.unsigned_intra_block))
        out[f"{pfx}data"] = _pack_mr_digits(q, cp, bw)
        out[f"{pfx}rscale"] = (torch.cat([sc[:n], bias[:n]], dim=0) if expr.unsigned_intra_block else sc[:n]).to(torch.float32).contiguous()
        return (q[:n].float() * sc[:n].unsqueeze(-1) + bias[:n].unsqueeze(-1))
    if isinstance(expr, ca.CodecAtom):
        aid = ca._ATOM_KIND_TO_ID[expr.kind]
        w_hat, st_map = _quantize_atom_2d(wf, aid, scale_fmt=expr.scale_fmt, per_row_i8=per_row_i8, emit_streams=True)
        for k_s, v_s in st_map.items(): out[f"{pfx}{k_s}"] = v_s
        return w_hat
    raise ValueError(f"pack_codec_streams_for_micro_ir: unsupported CodecExpr {expr!r}")

def dequant_packed_codec_expr(weight: torch.Tensor, expr: CodecExpr, *, absorb_fwht64: bool = True, per_row_i8: bool = False, act_rms: torch.Tensor | None = None) -> tuple[torch.Tensor, int]:
    """Pack and reconstruct a 2D weight tensor through the exact recursive codec stream packer; returns (w_hat, packed_bytes)."""
    wf = weight.detach().contiguous()
    streams: dict[str, torch.Tensor] = {}
    w_hat = _pack_streams_recursive(wf, expr, "", streams, absorb_fwht64=absorb_fwht64, per_row_i8=per_row_i8, act_rms=act_rms)
    packed_bytes = sum(int(t.numel() * t.element_size()) for t in streams.values())
    return w_hat, packed_bytes


def pack_codec_streams_for_micro_ir(weight: torch.Tensor, expr: CodecExpr, *, align_bytes: int = EDGE_BUFFER_ALIGN_BYTES, absorb_fwht64: bool = True, per_row_i8: bool = False, act_rms: torch.Tensor | None = None) -> tuple[torch.Tensor, tuple[tuple[str, int, int], ...]]:
    wf = weight.detach().contiguous()
    streams: dict[str, torch.Tensor] = {}
    _pack_streams_recursive(wf, expr, "", streams, absorb_fwht64=absorb_fwht64, per_row_i8=per_row_i8, act_rms=act_rms)
    if (k_strata := ca.resolve_k_axis_block_split_strata(expr, int(wf.shape[-1]))) is not None:
        ordered = [f"s{i}_{sp.name}" for i, (_k0, _kl, sc) in enumerate(k_strata) for sp in lower_codec_expr(sc, direction=Direction.DECODE, skip_fwht=False).inputs if not sp.is_scalar and f"s{i}_{sp.name}" in streams]
    else:
        ordered = [sp.name for sp in lower_codec_expr(expr, direction=Direction.DECODE, skip_fwht=False).inputs if not sp.is_scalar and sp.name in streams]
    ordered.extend(k_nm for k_nm in streams if k_nm not in ordered)
    cursor, offsets, chunks = 0, [], []
    for nm in ordered:
        raw_u8 = streams[nm].contiguous().view(torch.uint8).reshape(-1)
        off, sz = align_up_bytes(cursor, align_bytes), int(raw_u8.numel())
        offsets.append((nm, off, sz)); chunks.append((off, raw_u8)); cursor = off + max(align_bytes, align_up_bytes(sz, align_bytes))
    buf = torch.zeros((cursor,), dtype=torch.uint8, device=wf.device)
    for off, raw_u8 in chunks:
        if raw_u8.numel() > 0: buf[off : off + int(raw_u8.numel())].copy_(raw_u8)
    return buf, tuple(offsets)

def fwht64_blocks(x: torch.Tensor, *, dim: int = -1) -> torch.Tensor:
    from .eager_guard import allow_compiler_frontend
    if x.ndim == 0: raise ValueError("fwht64_blocks requires ndim >= 1")
    nd = dim if dim >= 0 else x.ndim + dim
    if not (0 <= nd < x.ndim): raise ValueError(f"dim={dim} out of range for ndim={x.ndim}")
    with allow_compiler_frontend("codec_optimizer.fwht64_blocks"):
        m = x if nd == x.ndim - 1 else x.movedim(nd, -1)
        out = _fwht64_core(m).to(x.dtype)
        return (out if nd == x.ndim - 1 else out.movedim(-1, nd)).contiguous()

def pack_log_range_1d(w_1d: torch.Tensor, *, bits: int = 8, block_size: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack a 1D multiplicative operand (norm/gauge/scalar) into minimum-bitrate adaptive log2 codes + fp16 (lmin, signed_step)."""
    wf = w_1d.detach().to(torch.float32).reshape(-1)
    n = int(wf.numel())
    g = int(block_size) if int(block_size) > 0 else max(1, n)
    pad = (g - (n % g)) % g
    xp = torch.nn.functional.pad(wf, (0, pad)).reshape(-1, g)
    nb = int(xp.shape[0])
    has_neg = (xp < 0.0).any(dim=-1, keepdim=True)
    ax = xp.abs()
    nz = ax > 0.0
    lv = torch.log2(torch.where(nz, ax, 1.0))
    lv_hi = torch.where(nz, lv, torch.full_like(lv, -1e9)).amax(dim=-1, keepdim=True)
    lv_lo = torch.where(nz, lv, torch.full_like(lv, 1e9)).amin(dim=-1, keepdim=True)
    lv_lo = torch.where(lv_lo > 1e8, torch.zeros_like(lv_lo), lv_lo)
    lv_hi = torch.where(lv_hi < -1e8, torch.zeros_like(lv_hi), lv_hi)
    mag_bits = torch.where(has_neg, int(bits) - 1, int(bits))
    levels = (torch.pow(2.0, mag_bits.float()) - 2.0).clamp_min(1.0)
    step = ((lv_hi - lv_lo) / levels).clamp_min(1e-5)
    lmin_h = lv_lo.to(torch.float16).float()
    step_h = step.to(torch.float16).float().clamp_min(1e-4)
    idx = torch.round((lv - lmin_h) / step_h).clamp(min=0.0)
    idx = torch.minimum(idx, levels).to(torch.int32)
    mag_code = torch.where(nz, idx + 1, torch.zeros_like(idx))
    sign_bit = torch.where(has_neg & (xp < 0.0) & nz, 1 << (int(bits) - 1), 0)
    raw_codes = (mag_code | sign_bit).to(torch.uint8 if int(bits) <= 8 else torch.int16)
    signed_step = torch.where(has_neg, -step_h, step_h).to(torch.float16)
    meta = torch.cat([lmin_h.to(torch.float16), signed_step], dim=-1).reshape(nb, 2).contiguous()
    return raw_codes.reshape(-1)[:n].contiguous(), meta


def unpack_log_range_1d(codes: torch.Tensor, meta: torch.Tensor, n: int | None = None, *, bits: int = 8, block_size: int = 64) -> torch.Tensor:
    """Bit-exact inverse of ``pack_log_range_1d`` (matches the Metal inline decoder)."""
    c = codes.reshape(-1)
    n_out = int(c.numel()) if n is None else int(n)
    g = int(block_size) if int(block_size) > 0 else max(1, n_out)
    pad = (g - (n_out % g)) % g
    cp = torch.nn.functional.pad(c.to(torch.int32), (0, pad)).reshape(-1, g)
    mf = meta.to(torch.float32).reshape(-1, 2)
    lmin = mf[:, 0:1]
    sstep = mf[:, 1:2]
    is_signed = sstep < 0.0
    step = sstep.abs()
    sign_mask = 1 << (int(bits) - 1)
    mag_mask = sign_mask - 1
    mag = torch.where(is_signed, cp & mag_mask, cp)
    sgn = torch.where(is_signed & ((cp & sign_mask) != 0), -1.0, 1.0)
    nz = mag > 0
    val = sgn * torch.pow(2.0, lmin + (mag - 1).clamp_min(0).float() * step)
    return torch.where(nz, val, torch.zeros_like(val)).reshape(-1)[:n_out]


def _rel_mse_1d(orig: torch.Tensor, rec: torch.Tensor) -> float:
    of, rf = orig.float().reshape(-1), rec.float().reshape(-1)
    nz = of.abs() > 0.0
    if not bool(nz.any()): return 0.0
    return float(((of[nz] - rf[nz]) / of[nz]).pow(2).mean().item())


def measure_1d_norm_moments(nw: torch.Tensor | ScaledTiles) -> TensorMoments:
    """Measure scale spans before forming any bounded-range candidate."""
    if isinstance(nw, ScaledTiles):
        m, exponent = nw.parts()
    else:
        x = nw.detach()
        m, exponent = torch.frexp(x if x.is_floating_point() else x.float())
    m, exponent = m.float().reshape(-1), exponent.reshape(-1)
    n = m.numel()
    nz = m != 0
    if not bool(nz.any()):
        return TensorMoments(is_measured=True)
    has_neg = bool((m < 0).any())
    log_m = torch.log2(torch.where(nz, m.abs(), 1.0))
    e = exponent[nz]
    center = e.max()
    lv = (e - center).float() + log_m[nz]
    span_g = float(lv.max() - lv.min())
    dr_log = float(lv.max() - lv.median())
    dr = math.exp2(dr_log) if dr_log < 1024 else math.inf
    pad = -n % 64
    valid = torch.nn.functional.pad(nz, (0, pad)).reshape(-1, 64)
    eb = torch.nn.functional.pad(exponent, (0, pad)).reshape(-1, 64)
    anchor = torch.where(valid, eb, -(1 << 30)).amax(1, keepdim=True)
    logs = (eb - anchor).float() + torch.nn.functional.pad(log_m, (0, pad)).reshape(-1, 64)
    high = torch.where(valid, logs, -torch.inf).amax(1)
    low = torch.where(valid, logs, torch.inf).amin(1)
    span_64 = float((high - low)[valid.any(1)].square().mean().sqrt())
    summary = TensorMoments(is_measured=True, norm_dynamic_range=dr, norm_log2_span_global=span_g,
                            norm_log2_span_blk64=span_64, norm_has_neg=has_neg)
    if int(e.min()) < -148 or int(center) > 128:
        return summary
    if isinstance(nw, ScaledTiles):
        # Split the scale to avoid constructing 2^128 in FP32.
        wf = torch.ldexp(m * 2, exponent - 1)
    else:
        wf = nw.detach().float().reshape(-1)
    measured: list[tuple[ca.MeasurementKey, float]] = []
    for bits, blk in ((4, 64), (6, 64), (8, 0), (8, 64), (10, 0), (10, 64), (12, 0)):
        lc = LogRangeCode(bits, blk, has_neg, 32.0 if blk > 0 else 0.0)
        codes, meta = pack_log_range_1d(wf, bits=bits, block_size=blk)
        rec = unpack_log_range_1d(codes, meta, n, bits=bits, block_size=blk)
        measured.append((ca.MeasurementKey(lc), _rel_mse_1d(wf, rec)))
    e4_rec = wf.cpu().clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
    measured.append((ca.MeasurementKey(ca.ATOM_FP8_E4M3), _rel_mse_1d(wf.cpu(), e4_rec)))
    return replace(summary, measured_codec_mse=tuple(measured))


def _block64_order_moments(w_2d: torch.Tensor) -> tuple[tuple[float, float, float, float], tuple[float, float, float, float]]:
    n, k = int(w_2d.shape[0]), int(w_2d.shape[1])
    wb = w_2d.reshape(n, k // 64, 64).float()
    e2 = wb.pow(2)
    tot_e = e2.sum(dim=-1).clamp_min(1e-18)
    s2 = torch.sort(e2, dim=-1, descending=True).values
    peaks, fracs = [], []
    for ko in (0, 1, 2, 4):
        top_e = s2[..., :ko].sum(dim=-1) if ko > 0 else torch.zeros_like(tot_e)
        rem_e = (tot_e - top_e).clamp_min(1e-18)
        rem_rms2 = rem_e / float(64 - ko)
        pk = s2[..., ko] / rem_rms2
        peaks.append(float(pk.mean().item()))
        fracs.append(float((top_e / tot_e).mean().item()))
    return (peaks[0], peaks[1], peaks[2], peaks[3]), (fracs[0], fracs[1], fracs[2], fracs[3])


def _quant_sim_2d(wf: torch.Tensor, codec: ca.MeasurementSubject) -> torch.Tensor:
    if isinstance(codec, ca.CodecAtom):
        return _quantize_atom_2d(wf, ca._ATOM_KIND_TO_ID[codec.kind], scale_fmt=codec.scale_fmt, emit_streams=False)[0]
    if isinstance(codec, ca.StreamLutCode):
        return _quantize_stream_lut_2d(wf, bits_per_index=codec.bits_per_index, stages=codec.stages,
                                       is_i8=codec.codebook_codomain is ExecCodomain.I8,
                                       scale_fmt=codec.scale_fmt, emit_streams=False)[0]
    if isinstance(codec, ca.RadixMeasurement):
        if codec.block_scaled:
            _, _, rec = _quantize_mixed_radix_lane_2d(wf.reshape(wf.shape[0], -1, 64), codec.base)
            return rec.reshape_as(wf)
        q, sc, _ = _quantize_carry_free_mr_2d(wf, (codec.base - 1) // 2)
        return q.float() * sc.unsqueeze(-1)
    if isinstance(codec, ca.SparseOutlierSplit):
        return _quant_sim_sparse_2d(wf, codec.bulk, codec.k_outliers, codec.outlier)
    if isinstance(codec, (ca.ResidualCode, ca.RadixResidualMeasurement)):
        base = _quant_sim_2d(wf, codec.base)
        return base + _quant_sim_2d(wf - base, codec.residual)
    raise ValueError(f"Unsupported simulation codec: {codec!r}")


def _separate_topk(wf, block, count):
    values = wf.reshape(len(wf), -1, block)
    indices = values.abs().argsort(dim=-1, descending=True, stable=True)[..., :count].contiguous()
    return values.scatter(-1, indices, 0.0).view_as(wf), indices, values.gather(-1, indices)


def _quant_sim_sparse_2d(wf: torch.Tensor, bulk_codec: CodecExpr, k_outliers: int, outlier_codec: ca.CodecAtom) -> torch.Tensor:
    """Literal 64-element-block sparse-outlier + bulk quantization simulation."""
    n, k = int(wf.shape[0]), int(wf.shape[1])
    bulk, top_idx, top_vals = _separate_topk(wf, 64, k_outliers)
    q_bulk = _quant_sim_2d(bulk.reshape(n, k), bulk_codec).reshape(n, k // 64, 64)
    if outlier_codec.kind is AtomKind.FP8_E4M3:
        sc_o = (top_vals.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / 448.0)
        q_out = ((top_vals / sc_o).clamp(-448.0, 448.0).cpu().to(torch.float8_e4m3fn).float().to(wf.device)) * sc_o
    else:
        q_out = _quantize_atom_2d(top_vals.flatten(0, 1), ca._ATOM_KIND_TO_ID[outlier_codec.kind], emit_streams=False)[0].view_as(top_vals)
    q_bulk.scatter_(-1, top_idx, q_out)
    return q_bulk.reshape(n, k)


class OnlineActivationStats:
    """Running online per-channel activation second-moment tracker for closed-loop codec selection."""

    def __init__(self, width: int, *, ema_decay: float | None = None) -> None:
        if int(width) < 1:
            raise ValueError(f"OnlineActivationStats width must be >= 1, got {width}")
        self.width = int(width)
        self.ema_decay = float(ema_decay) if ema_decay is not None else None
        self._sum_sq: torch.Tensor | None = None
        self._count: int = 0
        self._nz_count: int = 0
        self._elem_count: int = 0

    def update(self, x: torch.Tensor, *, zero_tol: float = 1e-6) -> None:
        xf = x.detach().to(torch.float32).reshape(-1, self.width)
        n_rows = int(xf.shape[0])
        if n_rows <= 0:
            return
        batch_sq = xf.pow(2).mean(dim=0)
        if self._sum_sq is None:
            self._sum_sq = batch_sq.clone()
            self._count = n_rows
        elif self.ema_decay is not None:
            d = max(0.0, min(0.9999, self.ema_decay))
            self._sum_sq = self._sum_sq.to(batch_sq.device) * d + batch_sq * (1.0 - d)
            self._count += n_rows
        else:
            tot = self._count + n_rows
            self._sum_sq = (self._sum_sq.to(batch_sq.device) * float(self._count) + batch_sq * float(n_rows)) / float(tot)
            self._count = tot
        self._nz_count += int((xf.abs() > zero_tol).sum().item())
        self._elem_count += int(xf.numel())

    @property
    def num_samples(self) -> int:
        return self._count

    @property
    def active_fraction(self) -> float:
        return 1.0 if self._elem_count <= 0 else max(1e-3, min(1.0, float(self._nz_count) / float(self._elem_count)))

    def act_rms(self) -> torch.Tensor:
        if self._sum_sq is None:
            raise ValueError("OnlineActivationStats has no observations yet; call update(x) first")
        return self._sum_sq.clamp_min(1e-18).sqrt()


def _block64_online_rel_mse(
    ref_eff: torch.Tensor, err_eff: torch.Tensor, *, act_rms: torch.Tensor | None = None, block_size: int = 64,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Exact per-64-column-block online-weighted relative MSE and block energy fractions."""
    n_s, k = int(ref_eff.shape[0]), int(ref_eff.shape[1])
    nb = k // block_size
    if act_rms is not None:
        a = act_rms.to(device=ref_eff.device, dtype=torch.float32).reshape(1, k)
        ref_w = (ref_eff * a).reshape(n_s, nb, block_size)
        err_w = (err_eff * a).reshape(n_s, nb, block_size)
    else:
        ref_w = ref_eff.reshape(n_s, nb, block_size)
        err_w = err_eff.reshape(n_s, nb, block_size)
    blk_ref = ref_w.pow(2).sum(dim=(0, 2))
    blk_err = err_w.pow(2).sum(dim=(0, 2))
    tot_ref = max(float(blk_ref.sum().item()), 1e-24)
    blk_ef = tuple(float(v) / tot_ref for v in blk_ref.tolist())
    if act_rms is not None:
        blk_mse = tuple(
            (float(e) / float(r)) if float(r) > 1e-24 else 0.0
            for e, r in zip(blk_err.tolist(), blk_ref.tolist())
        )
        return blk_mse, blk_ef
    col_ref = ref_w.pow(2).sum(dim=0)
    col_err = err_w.pow(2).sum(dim=0)
    valid = col_ref > 1e-18
    e_list, r_list = blk_err.tolist(), blk_ref.tolist()
    blk_mse_l: list[float] = []
    for bi in range(nb):
        e_m = (float(e_list[bi]) / float(r_list[bi])) if float(r_list[bi]) > 1e-24 else 0.0
        vb = valid[bi]
        if bool(vb.any()):
            c_m = float((col_err[bi, vb] / col_ref[bi, vb]).clamp_max(100.0).mean().item())
            blk_mse_l.append(max(e_m, c_m))
        else:
            blk_mse_l.append(e_m)
    return tuple(blk_mse_l), blk_ef


def _channel_balanced_rel_mse(ref_eff: torch.Tensor, err_eff: torch.Tensor, *, act_rms: torch.Tensor | None = None) -> float:
    """Scale-invariant per-channel (or act_rms-weighted) relative MSE (single-block specialization of ``_block64_online_rel_mse``)."""
    return _block64_online_rel_mse(ref_eff, err_eff, act_rms=act_rms, block_size=int(ref_eff.shape[1]))[0][0]


def measure_2d_operand_moments(
    w_2d: torch.Tensor, *, norm_weight: torch.Tensor | None = None,
    act_rms: torch.Tensor | OnlineActivationStats | None = None, sample_rows: int = 512,
) -> tuple[TensorMoments, tuple[float, ...]]:
    """Measure exact per-block online-weighted operand statistics, fold-vs-unfold ratios, and raw-vs-FWHT64 MSE directly from (W, nw, act_rms)."""
    w_full = w_2d.detach().to(torch.float32)
    n_tot, k = int(w_full.shape[0]), int(w_full.shape[1])
    stride = max(1, n_tot // max(1, int(sample_rows)))
    ws = w_full[::stride].contiguous()
    act_af = 1.0
    if isinstance(act_rms, OnlineActivationStats):
        act_af = act_rms.active_fraction
        act_t: torch.Tensor | None = act_rms.act_rms().to(device=ws.device, dtype=torch.float32).reshape(k)
    elif act_rms is not None:
        act_t = act_rms.detach().to(device=ws.device, dtype=torch.float32).reshape(k)
    else:
        act_t = None
    nw = norm_weight.detach().to(device=ws.device, dtype=torch.float32).reshape(k) if norm_weight is not None else None
    w_eff = ws * nw.unsqueeze(0) if nw is not None else ws
    w_online = w_eff * act_t.unsqueeze(0) if act_t is not None else w_eff
    ch_norms = tuple(float(v) for v in w_online.pow(2).mean(dim=0).sqrt().tolist())
    raw_pk, raw_ef = _block64_order_moments(ws) if (k >= 64 and k % 64 == 0) else ((1.0, 1.0, 1.0, 1.0), (0.0, 1.0 / 64.0, 2.0 / 64.0, 3.0 / 64.0))
    if k >= 64 and k % 64 == 0:
        ws_rot = fwht64_antithetic_torch(ws, depth_idx=0, inverse=False)
        rot_pk, rot_ef = _block64_order_moments(ws_rot)
    else:
        ws_rot, rot_pk, rot_ef = ws, raw_pk, raw_ef
    measured: list[tuple[ca.MeasurementKey, float]] = []
    measured_blk: list[tuple[ca.MeasurementKey, tuple[float, ...]]] = []
    blk_ef_out: tuple[float, ...] = ()
    has_b64 = (k >= 64 and (k % 64) == 0)
    nm_m = measure_1d_norm_moments(nw) if nw is not None else None
    if nm_m is not None:
        measured.extend(nm_m.measured_codec_mse)
    radix_blk_bases = (3, 5, 6, 9, 15, 23, 39, 81)
    lut2 = ca.StreamLutCode(2, scale_fmt=ScaleFmt.BLK64_FP16)
    row_radices = tuple(ca.RadixMeasurement(b, False) for b in (3, 5, 7, 9))
    codecs_check = (
        ca.ATOM_WIRE_BF16, ca.ATOM_FP32, ca.ATOM_INT4_ASYM, ca.ATOM_INT4, ca.ATOM_LUT4_16,
        ca.ATOM_FP4_E2M1, ca.ATOM_INT6, ca.ATOM_FP8_E4M3, ca.ATOM_INT8, *row_radices,
        *(ca.StreamLutCode(bits, stages=stages, scale_fmt=ScaleFmt.BLK64_FP16)
          for bits, stages in ((2, 2), (2, 3), (4, 2), (4, 1), (3, 1), (2, 1), (1, 1))),
        *(ca.RadixMeasurement(b, True) for b in radix_blk_bases),
    )
    act_fp16_err_blk: tuple[float, ...] | None = None
    act_fp16_err_scalar = 0.0
    if nw is not None and has_b64:
        nw_blk = nw.reshape(k // 64, 64)
        nw_r = fwht64_antithetic_torch(nw_blk, depth_idx=0, inverse=False)
        nw_r_fp16 = fwht64_antithetic_torch(nw_r.to(torch.float16).float(), depth_idx=0, inverse=True)
        nz_nw = nw_blk.abs() > 1e-6
        if bool(nz_nw.any()):
            act_fp16_err_scalar = float((((nw_blk[nz_nw] - nw_r_fp16[nz_nw]) / nw_blk[nz_nw]).pow(2).clamp_max(10.0)).mean().item())
            act_fp16_err_blk = tuple(
                float((((nw_blk[bi, nz_nw[bi]] - nw_r_fp16[bi, nz_nw[bi]]) / nw_blk[bi, nz_nw[bi]]).pow(2).clamp_max(10.0)).mean().item())
                if bool(nz_nw[bi].any()) else 0.0
                for bi in range(k // 64)
            )
    wf_rot = fwht64_antithetic_torch(w_eff, depth_idx=0, inverse=False) if (nw is not None and has_b64) else None

    def _record_raw_and_rot(
        akey: ca.MeasurementSubject, *, record_unfolded: bool = False, folded: bool = False,
    ) -> torch.Tensor:
        nonlocal blk_ef_out
        src_raw, src_rot = (w_eff, wf_rot) if folded else (ws, ws_rot)
        wq = _quant_sim_2d(src_raw, akey)
        diff = (src_raw - wq) if (folded or nw is None) else ((ws - wq) * nw.unsqueeze(0))
        m_r = _channel_balanced_rel_mse(w_eff, diff, act_rms=act_t)
        if folded or record_unfolded: measured.append((ca.MeasurementKey(akey, False, folded), m_r))
        if not folded:
            measured.append((ca.MeasurementKey(akey, False), m_r))
        if has_b64 and src_rot is not None:
            b_r, blk_ef_c = _block64_online_rel_mse(w_eff, diff, act_rms=act_t, block_size=64)
            if not blk_ef_out: blk_ef_out = blk_ef_c
            if folded or record_unfolded: measured_blk.append((ca.MeasurementKey(akey, False, folded), b_r))
            if not folded:
                measured_blk.append((ca.MeasurementKey(akey, False), b_r))
            wq_r = fwht64_antithetic_torch(_quant_sim_2d(src_rot, akey), depth_idx=0, inverse=True)
            diff_r = (src_raw - wq_r) if (folded or nw is None) else ((ws - wq_r) * nw.unsqueeze(0))
            m_h = _channel_balanced_rel_mse(w_eff, diff_r, act_rms=act_t) + (0.0 if folded else act_fp16_err_scalar)
            if folded or record_unfolded: measured.append((ca.MeasurementKey(akey, True, folded), m_h))
            if not folded:
                measured.append((ca.MeasurementKey(akey, True), m_h))
            b_h_raw, _ = _block64_online_rel_mse(w_eff, diff_r, act_rms=act_t, block_size=64)
            b_h = tuple(b_h_raw[i] + act_fp16_err_blk[i] for i in range(len(b_h_raw))) if (not folded and act_fp16_err_blk is not None) else b_h_raw
            if folded or record_unfolded: measured_blk.append((ca.MeasurementKey(akey, True, folded), b_h))
            if not folded:
                measured_blk.append((ca.MeasurementKey(akey, True), b_h))
        return wq

    wq_int4_ref = None
    for codec in codecs_check:
        wq = _record_raw_and_rot(codec, record_unfolded=True)
        if codec == ca.ATOM_INT4:
            wq_int4_ref = wq
        if nw is not None:
            _record_raw_and_rot(codec, folded=True)
    if has_b64:
        for ko in (1, 2, 4):
            for outlier in (ca.ATOM_FP8_E4M3, ca.ATOM_WIRE_BF16):
                for bulk in (ca.ATOM_FP4_E2M1, ca.ATOM_INT4, ca.ATOM_INT6, ca.ATOM_LUT4_16):
                    _record_raw_and_rot(ca.SparseOutlierSplit(ko, 64, outlier, bulk))
        for leaf in (ca.ATOM_FP4_E2M1, ca.ATOM_INT4, ca.ATOM_INT8):
            _record_raw_and_rot(ca.ResidualCode(leaf, leaf))
        for radix in row_radices[:2]:
            _record_raw_and_rot(ca.RadixResidualMeasurement(radix, radix))
        if k % 128 == 0:
            for base in (ca.ATOM_LUT4_16, ca.ATOM_FP4_E2M1):
                _record_raw_and_rot(ca.ResidualCode(base, lut2))
    table = dict(measured)
    raw = table[ca.MeasurementKey(ca.ATOM_INT4, False, False)]
    rot = table.get(ca.MeasurementKey(ca.ATOM_INT4, True, False), 1.0)
    folded_raw = table.get(ca.MeasurementKey(ca.ATOM_INT4, False, True), raw)
    folded_rot = table.get(ca.MeasurementKey(ca.ATOM_INT4, True, True), rot)
    fdr_raw, fdr_rot = folded_raw / max(raw, 1e-18), folded_rot / max(rot, 1e-18)
    rvr_u, rvr_f = rot / max(raw, 1e-18), folded_rot / max(folded_raw, 1e-18)
    sub_ranks = tuple(r for r in (16, 32, 64) if r < min(int(ws.shape[0]), k))
    sub_efracs: list[tuple[int, float]] = []
    res_efracs: list[tuple[int, float]] = []
    if sub_ranks:
        rmax = max(sub_ranks)
        tot_w2 = max(float(ws.pow(2).sum().item()), 1e-24)
        _, s_primal, _ = _truncated_svd(ws, rmax, n_iter=2)
        cs_p = torch.cumsum(s_primal.pow(2), dim=0)
        for r in sub_ranks:
            sub_efracs.append((r, max(0.0, min(1.0, float(cs_p[r - 1].item()) / tot_w2))))
        if wq_int4_ref is not None:
            res_mat = ws - wq_int4_ref
            tot_r2 = max(float(res_mat.pow(2).sum().item()), 1e-24)
            _, s_res, _ = _truncated_svd(res_mat, rmax, n_iter=2)
            cs_r = torch.cumsum(s_res.pow(2), dim=0)
            for r in sub_ranks:
                res_efracs.append((r, max(0.0, min(1.0, float(cs_r[r - 1].item()) / tot_r2))))
    tm = TensorMoments(
        raw_bulk_peak_to_rms2=raw_pk, raw_topk_energy_frac=raw_ef,
        rot_bulk_peak_to_rms2=rot_pk, rot_topk_energy_frac=rot_ef,
        is_measured=True,
        fold_distortion_ratio_raw=fdr_raw, fold_distortion_ratio_rot=fdr_rot,
        rot_vs_raw_mse_ratio_unfolded=rvr_u, rot_vs_raw_mse_ratio_folded=rvr_f,
        norm_dynamic_range=nm_m.norm_dynamic_range if nm_m is not None else 1.0,
        norm_log2_span_global=nm_m.norm_log2_span_global if nm_m is not None else 0.0,
        norm_log2_span_blk64=nm_m.norm_log2_span_blk64 if nm_m is not None else 0.0,
        norm_has_neg=nm_m.norm_has_neg if nm_m is not None else False,
        measured_codec_mse=tuple(measured),
        subspace_energy_fracs=tuple(sub_efracs),
        residual_subspace_energy_fracs=tuple(res_efracs),
        act_active_fraction=act_af,
        block_size=64,
        block_energy_fracs=blk_ef_out,
        measured_block_codec_mse=tuple(measured_blk),
    )
    return tm, ch_norms


@allow_compiler_frontend("codec_optimizer.measure_nax_contraction_moments")
def measure_nax_contraction_moments(
    activation: torch.Tensor, weight: torch.Tensor, node: NodeArch, *,
    record_deferred_ms: Callable[[float], None] | None = None,
) -> TensorMoments:
    k = weight.shape[-1]
    a, w = activation.detach().reshape(-1, k), weight.detach()
    workspace = (16 << 20) // 4
    # Deferred measurements can outlive the caller's tensors. Spill snapshots
    # and reusable panels without keeping the entire codec pool resident.
    import mmap
    from functools import lru_cache

    @cache
    def backing():
        return tempfile.TemporaryFile(buffering=0)

    offsets = {}
    cursor = 0
    window = workspace * 4
    capacity = 0

    @lru_cache(maxsize=4)
    def pages(base, length):
        return mmap.mmap(backing().fileno(), length, access=mmap.ACCESS_WRITE, offset=base)

    def region(pos, size):
        nonlocal capacity
        base = pos // window * window
        end = (pos + size + window - 1) // window * window
        if end > capacity:
            capacity = max(end, cursor)
            backing().truncate(capacity)
        return memoryview(pages(base, end-base))[pos-base:pos-base+size]

    def reserve(size):
        nonlocal cursor
        pos = (cursor + 63) & -64
        cursor = pos + size
        return pos

    def write(pos, data):
        while data:
            written = os.pwrite(backing().fileno(), data, pos)
            if not written:
                raise OSError("Short calibration panel write")
            pos += written
            data = data[written:]

    def fetch(key, shape, offset=0):
        pos = offsets[key] + offset*4
        panel = region(pos, math.prod(shape)*4)
        return torch.frombuffer(panel, dtype=torch.float32).view(shape).clone()

    def channel_energy(x):
        cols = max(1, workspace // (4*len(x)))
        return torch.cat([panel.float().square().mean(dim=0) for panel in x.split(cols, dim=1)])

    a_diag = channel_energy(a)
    energy = a_diag * channel_energy(w)
    pool = ca.native_nax_codec_pool(node, k)
    i8 = node.primary_cu.mma_for(HwOperand.I8)
    blocks = [layout[0] for layout in ca.INT8_SCALE_LAYOUTS.values() if layout[0]]
    block = math.lcm(i8.tile_k, math.gcd(*blocks)) if i8 else node.primary_cu.mma_for(HwOperand.BF16).tile_k
    nb = math.ceil(k / block)
    perm = energy.argsort(descending=True, stable=True)
    identity = torch.equal(perm, torch.arange(k, device=perm.device))
    order = {codec: i for i, codec in enumerate(pool)}

    # Q_A = Q(x, q_a, fmt), Q_W = Q(w, q_w, fmt, affine).
    representatives = {}
    factors_by_side = ({}, {})
    equivalent = {}
    for codec in pool:
        if isinstance(codec, ca.MixedRadixPack):
            fmt = codec.scale_fmt, codec.unsigned_intra_block, codec.phase_bits
            equivalent[codec] = representatives.setdefault((codec.q_a_max, codec.q_w_max, fmt), codec)
            for side, limit in enumerate((codec.q_a_max, codec.q_w_max)):
                factors_by_side[side].setdefault((limit, fmt), codec)
        else:
            equivalent[codec] = codec

    def rel_mse(error_energy):
        if not math.isfinite(error_energy):
            raise ScaleRepresentabilityError("Nonfinite contraction error on calibration operands")
        error_energy = max(0.0, error_energy)
        if exact_zero:
            return 0.0
        return error_energy / signal_energy if lower_signal > 0 else math.inf

    from .tile_monoid_ir import LoweringISA

    @dataclass(frozen=True)
    class Offload:
        isa: LoweringISA
        codomain: ExecCodomain

    @cache
    def ane_scale_norm():
        # rdma/mesh-as4-ane.mm#emit_quant_proj_mil
        rows = max(1, workspace // (4*k))
        _, floor, target = ane_convolution_layout()
        peak = max(source(1, r, rows, False).abs().amax() for r in range(0, sizes[1], rows))
        return (peak / ca.ATOM_SPECS[AtomId.INT8_SYM].quant_max_level).clamp_min(floor) / target

    def operand_factors(x, codec, activation):
        if isinstance(codec, Offload):
            ane = codec.isa is LoweringISA.APPLE_ANE
            if codec.codomain is ExecCodomain.I8:
                qmax = ca.ATOM_SPECS[AtomId.INT8_SYM].quant_max_level
                digits, scale = _quantize_symmetric_digits(x, qmax)
                if ane and not activation:
                    norm = ane_scale_norm()
                    scale = (scale * norm.reciprocal()).half().float()
                    reconstructed = (digits * scale[:, None]).half().float() * norm
                else:
                    reconstructed = digits * scale[:, None]
            else:
                reconstructed = _quantize_atom_2d(x, AtomId.BF16, emit_streams=False)[0]
                if ane:
                    reconstructed = reconstructed.half().float()
            delta = x - reconstructed
            return (delta, reconstructed) if activation else (x, delta)

        if isinstance(codec, ca.ResidualCode):
            fmt = _activation_scale_format(codec.base.scale_fmt) if activation and codec.packed_residual_bits == 8 else codec.base.scale_fmt
            base, packed = _quantize_atom_2d(x, AtomId.INT8_SYM, scale_fmt=fmt)
            scale = packed["scale"].float()
            base, coarse, residual = _bilinear_components(x, codec, base, scale, activation=activation)
            delta = x - base
            remainder = delta - residual
            if not codec.is_bilinear_i8_mr:
                return (base, remainder, residual) if activation else (remainder, x, delta)
            if activation:
                return x, remainder, x - coarse, residual
            return remainder, base, residual, base - coarse
        centered = x
        if isinstance(codec, ca.OzakiCrtCode):
            reconstructed = pack_ozaki_iii_2d(x.to(device), codec, emit_streams=False)[0].to(x.device)
        elif isinstance(codec, ca.MixedRadixPack):
            width = ca.INT8_SCALE_LAYOUTS[codec.scale_fmt][0] or k
            affine = codec.unsigned_intra_block and not activation
            limit = codec.q_a_max if activation else codec.q_w_max
            _, scales, reconstructed = _quantize_block_mr(x, limit, width, affine=affine)
            if affine:
                centered = x - scales[1].repeat_interleave(width, -1)[:, :x.shape[1]]
        elif isinstance(codec, (ca.StreamLutCode, ca.SparseOutlierSplit)):
            reconstructed = _quant_sim_2d(x, codec)
        elif isinstance(codec, ca.OrthoWrap):
            centered = x = fwht64_antithetic_torch(x, depth_idx=0, inverse=False)
            reconstructed = x if activation else _quantize_atom_2d(
                x, ca._ATOM_KIND_TO_ID[codec.inner.kind], emit_streams=False)[0]
        else:
            fmt = _activation_scale_format(codec.scale_fmt) if activation and codec.kind != ca.AtomKind.FP16 else codec.scale_fmt
            reconstructed = _quantize_atom_2d(x, ca._ATOM_KIND_TO_ID[codec.kind], scale_fmt=fmt, emit_streams=False)[0]
        delta = x - reconstructed
        return (delta, reconstructed) if activation else (centered, delta)

    sizes = len(a), len(w)
    snapshots = {}
    for side, x in enumerate((a, w)):
        rows = max(1, workspace // (4*k))
        for layout in (PanelLayout.SOURCE,) if identity else (PanelLayout.SOURCE, PanelLayout.ORDERED):
            if sum(sizes)*k <= workspace//2:
                host = x.to(device="cpu", dtype=torch.float32, copy=True)
                snapshots[layout, side] = host if layout == PanelLayout.SOURCE else host.index_select(1, perm.cpu())
                continue
            base = reserve(len(x)*k*4)
            offsets[layout, side, 0] = base
            for start in range(0, len(x), rows):
                raw = x[start:start+rows].float()
                panel = raw if layout == PanelLayout.SOURCE else raw.index_select(1, perm)
                write(base + start*k*4, tensor_byte_view(panel))
                del raw, panel

    def source(side, row, rows, sorted_k):
        end = min(sizes[side], row+rows)
        key = PanelLayout.ORDERED if sorted_k and not identity else PanelLayout.SOURCE
        if snapshots:
            return snapshots[key, side][row:end]
        return fetch((key, side, 0), (end-row, k), row*k)

    # C_ij = <L_i.T L_j, R_i.T R_j>, 3 * edge² + 2 * rows * edge <= workspace.
    rows = 512
    edge = math.isqrt(workspace // 5)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    def row_scaled(codec):
        return isinstance(codec, ca.CodecAtom) and codec.scale_fmt == ScaleFmt.PER_ROW_FP32

    strata = tuple(c for c in pool if not row_scaled(c) and not isinstance(c, ca.OrthoWrap)
                   and (not isinstance(c, ca.MixedRadixPack) or c.scale_fmt == ScaleFmt.BLK64_FP32))

    @cache
    def operand_codec(side, codec):
        if isinstance(codec, ca.MixedRadixPack):
            limit = codec.q_w_max if side else codec.q_a_max
            return factors_by_side[side][limit, (codec.scale_fmt, codec.unsigned_intra_block, codec.phase_bits)]
        if side:
            return codec
        leaf = codec.bulk if isinstance(codec, ca.SparseOutlierSplit) else codec
        if isinstance(leaf, ca.StreamLutCode) or (isinstance(leaf, ca.CodecAtom)
                and leaf.kind in (AtomKind.INT2, AtomKind.INT4, AtomKind.INT8) and leaf.scale_fmt):
            return replace(ca.ATOM_INT8, scale_fmt=leaf.scale_fmt)
        return codec

    live = w.any(dim=0).index_select(0, perm).nonzero()
    suffix = math.ceil((int(live[-1, 0]) + 1) / block) if len(live) else 0
    zero_tail = set()
    shared = [set(), set()]
    for side in range(2):
        seen = set()
        for codec in set(equivalent.values()):
            key = operand_codec(side, codec)
            if key in seen:
                shared[side].add(key)
            seen.add(key)

    def covariance(left, right, sorted_k, region=None, requests=None, *, diagonal=False):
        start = time.perf_counter()
        try:
            return gram_table(left, right, sorted_k, region, requests, diagonal)
        finally:
            if left is not None and record_deferred_ms is not None:
                record_deferred_ms((time.perf_counter() - start) * 1e3)

    def gram_table(left, right, sorted_k, region, requests, diagonal):
        bounds = region or ((0, k), (0, k))
        same = left == right and bounds[0] == bounds[1]
        result = torch.zeros((nb, nb+3), device=device)
        table = result[:, :nb]
        prior = diagonals.get((left, sorted_k)) if same and not diagonal else None
        if prior is not None:
            table.copy_(prior)
        def factors(activation, codec, span, row, rows):
            start, end = span
            count = math.ceil((end - start) / block)
            raw = source(int(not activation), row, rows, sorted_k)[:, start:end].contiguous()
            raw = raw.to(device)
            parts = (raw,) if codec in (None, ca.ATOM_ZERO) else operand_factors(raw, codec, activation)
            pad = count * block - (end - start)
            if pad:
                parts = tuple(torch.nn.functional.pad(t, (0, pad)) for t in parts)
            return torch.cat([t.reshape(len(raw), count, block) for t in parts], dim=2)

        def terms(codec):
            if isinstance(codec, ca.ResidualCode):
                return 4 if codec.is_bilinear_i8_mr else 3
            return 1 if codec in (None, ca.ATOM_ZERO) else 2

        widths = tuple(math.ceil((end-start)/block) for start, end in bounds)
        di, dj = block * terms(left), block * terms(right)
        ni, nj = widths
        si, sj = max(1, edge // di), max(1, edge // dj)
        resident = max(sizes) <= rows and sum(sizes)*(ni*di + (0 if same else nj*dj)) <= workspace
        full = same and bounds[0] == (0, k)
        stream = (diagonal and not resident and isinstance(left, ca.MixedRadixPack)
                  and ca.INT8_SCALE_LAYOUTS[left.scale_fmt][0] == block)

        def panels(side, codec, span, count, width, step):
            codec = operand_codec(side, codec)
            size = sizes[side]
            batch = max(1, workspace // (16 * count * width))
            if not resident and isinstance(codec, (ca.MixedRadixPack, ca.ResidualCode)):
                batch = max(1, workspace // (16 * count * block))
            if resident or (snapshots and size*count*width <= workspace):
                key = side, codec, sorted_k
                if key in offsets:
                    slab = fetch(key, (size, nb, width))[:, span[0]//block:span[0]//block+count]
                    if resident:
                        slab = slab.to(device)
                elif resident and size <= batch:
                    slab = factors(side == 0, codec, span, 0, size)
                else:
                    slab = torch.empty((size, count, width), device=device if resident else "cpu")
                    for row in range(0, size, batch):
                        slab[row:row+batch].copy_(factors(side == 0, codec, span, row, batch))
                if full and (sorted_k or identity) and codec in strata and key not in offsets:
                    base = reserve(slab.nbytes)
                    write(base, tensor_byte_view(slab))
                    offsets[key] = base
                head = step - span[0] // block % step
                if head >= count:
                    return (slab.flatten(1),)
                return (slab[:, :head].flatten(1), *slab[:, head:].flatten(1).split(step*width, dim=1))
            key = side, codec, span, sorted_k
            full_key = side, codec, (0, k), sorted_k
            if full_key in offsets and span != (0, k):
                first = span[0] // block
                last = first + count
                return tuple(fetch(full_key, (size, min(step, nb-col)*width), size*col*width)
                             [:, max(0, first-col)*width:(last-col)*width]
                             for col in range(first//step*step, last, step))
            if key not in offsets:
                base = reserve(size * count * width * 4)
                for row in range(0, size, batch):
                    slab = factors(side == 0, codec, span, row, batch).cpu()
                    for col in range(0, count, step):
                        tile = slab[:, col:col+step]
                        pos = base + (size * col + row * tile.shape[1]) * width * 4
                        write(pos, tensor_byte_view(tile))
                    del tile, slab
                offsets[key] = base
            return tuple(fetch(key, (size, min(step, count-col)*width), size*col*width)
                         for col in range(0, count, step))

        lhs = None if stream else [panels(s, left, bounds[0], ni, di, si) for s in range(2)]
        rhs = lhs if same else [panels(s, right, bounds[1], nj, dj, sj) for s in range(2)]
        if full and not stream and (sorted_k or identity) and suffix < nb and left not in zero_tail:
            # W_factor[:, suffix:] = 0 => G_W[suffix:, :] = 0.
            if all(not bool(panel[:, max(0, suffix-col)*di:].any())
                   for col, panel in zip(range(0, nb, si), lhs[1]) if col+si > suffix):
                zero_tail.add(left)
        left_end = suffix if left in zero_tail and (sorted_k or identity) else nb
        right_end = suffix if right in zero_tail and (sorted_k or identity) else nb
        mi, mj = min(nb, si)*di, min(nb, sj)*dj
        buffers = torch.empty((2, mi*mj), device=device)
        height = min(rows, max(sizes))
        stage = None if resident or stream else torch.empty((height*(mi+mj),), device=device)
        partial_gram = None if resident else torch.empty(mi*mj, device=device)
        i = 0
        panel_widths = (tuple(min(si, ni-col) for col in range(0, ni, si)) if stream
                        else tuple(panel.size(1)//di for panel in lhs[0]))
        for ii, panel_width in enumerate(panel_widths):
            j = i if same else 0
            for jj in range(ii if same else 0, ii+1 if diagonal else len(rhs[0])):
                if prior is not None and ii == jj:
                    j += rhs[0][jj].size(1)//dj
                    continue
                if not (full and ii == jj) and (bounds[0][0]//block+i >= left_end or bounds[1][0]//block+j >= right_end):
                    j += rhs[0][jj].size(1)//dj
                    continue
                if requests:
                    x0, y0 = bounds[0][0] + i*block, bounds[1][0] + j*block
                    x1 = x0 + panel_width*block
                    y1 = y0 + rhs[0][jj].size(1)//dj*block
                    if not any(a < x1 and b > x0 and c < y1 and d > y0
                               for (a, b), (c, d) in requests):
                        j += (y1-y0)//block
                        continue

                def gram(side):
                    if stream:
                        p = q = panel_width * di
                    else:
                        u, v = lhs[side][ii], rhs[side][jj]
                        p, q = u.size(1), v.size(1)
                    acc = buffers[side, :p*q].view(p, q)
                    factor = operand_codec(side, left)
                    reuse = diagonal and factor in shared[side] and not resident
                    if reuse:
                        gram_key = "gram", side, factor, sorted_k, i, p
                        if gram_key in offsets:
                            return acc.copy_(fetch(gram_key, (p, p)), non_blocking=True)
                    if resident:
                        return acc.addmm_(u.T, v, beta=0)
                    for row in range(0, sizes[side], rows):
                        nr = min(rows, sizes[side]-row)
                        if stream:
                            span = i*block, min(k, (i+panel_width)*block)
                            x = y = factors(side == 0, factor, span, row, nr).flatten(1)
                        else:
                            x = stage[:nr*p].view(nr, p)
                            x.copy_(u[row:row+nr], non_blocking=True)
                            y = x
                            if u is not v:
                                y = stage[nr*p:nr*(p+q)].view(nr, q)
                                y.copy_(v[row:row+nr], non_blocking=True)
                        out = partial_gram[:p*q].view(p, q) if row else acc
                        torch.mm(x.T, y, out=out)
                        if row:
                            acc.add_(out)
                    if reuse:
                        pos = reserve(acc.nbytes)
                        write(pos, tensor_byte_view(acc))
                        offsets[gram_key] = pos
                    return acc

                g, h = gram(0), gram(1)
                if (full or diagonal) and i == j:
                    ga, gw = g.diagonal().view(-1, di), h.diagonal().view(-1, di)
                    result[i:i+len(ga), nb:] = torch.stack(((ga.sqrt()*gw.sqrt()).sum(1), ga.amax(1), gw.amax(1)), 1)
                g.mul_(h)
                u, v = bounds[0][0]//block+i, bounds[1][0]//block+j
                height, width = g.shape[0]//di, g.shape[1]//dj
                padded_h, padded_w = min(si, nb-u+u%si), min(sj, nb-v+v%sj)
                if (height, width) != (padded_h, padded_w):
                    padded = buffers[1, :padded_h*di*padded_w*dj].view(padded_h*di, padded_w*dj)
                    padded.zero_()
                    padded[:height*di, :width*dj].copy_(g)
                    g = padded
                cell = g.view(padded_h, di, padded_w, dj).sum(3).sum(1)[:height, :width]
                table[u:u+height, v:v+width] = cell
                if same and i != j:
                    table[v:v+width, u:u+height] = cell.T
                j += width
            i += panel_width
        result = result.cpu()
        if (full or diagonal) and prior is None and bool(result[:, nb:].isfinite().all()):
            stats = result[:, nb:].tolist()
            mass = [0]
            for value, _, _ in stats:
                mass.append(mass[-1] + int(math.ldexp(value, 149)))
            key = (left, sorted_k) if full else (left, sorted_k, ni)
            envelopes[key] = di, mass, max(v[1] for v in stats), max(v[2] for v in stats)
        host = result[:, :nb]
        if not bool(host.isfinite().all()):
            raise ScaleRepresentabilityError("Nonfinite contraction Gram on calibration operands")
        return host

    table_budget = (24 << 20) - sum(t.nbytes for t in snapshots.values()) if snapshots else window

    def store_table(table, spans=None):
        nonlocal table_budget
        (a0, a1), (w0, w1) = spans or ((0, k), (0, k))
        i, r = a0//block, w0//block
        cells = table[i:math.ceil(a1/block), r:math.ceil(w1/block)].contiguous()
        # A finite FP32 cell in units of 2^-149 needs at most 277 magnitude
        # bits. Allow for the full rectangle and a sign bit before spilling.
        h, w = cells.shape
        size = (278 + (h*w-1).bit_length() + 7) // 8
        stride = w + 1
        data = bytearray((h+1)*stride*size)
        above = [0]*stride
        for y, row in enumerate(cells.tolist(), 1):
            acc = 0
            for x, value in enumerate(row, 1):
                acc += int(math.ldexp(value, 149))
                above[x] += acc
                offset = (y*stride + x)*size
                data[offset:offset+size] = above[x].to_bytes(size, "little", signed=True)
        if len(data) <= table_budget:
            table_budget -= len(data)
            pos = bytes(data)
        else:
            pos = reserve(len(data))
            write(pos, data)
        return pos, i, r, stride, size, len(data)

    def rectangle(entry, i, j, r, s):
        pos, row, col, stride, size, length = entry
        page = memoryview(pos) if isinstance(pos, bytes) else region(pos, length)
        def at(y, x):
            start = ((y-row)*stride + x-col)*size
            return int.from_bytes(page[start:start+size], "little", signed=True)
        return math.ldexp(at(j, s) - at(i, s) - at(j, r) + at(i, r), -149)

    diagonals = {}
    envelopes = {}
    exact_zero = not bool(a.any()) or not bool(w.any())
    signal_table = covariance(None, None, not identity)
    signal_energy = max(0.0, math.fsum(signal_table.flatten().tolist()))
    if (None, not identity) in envelopes:
        envelopes[ca.ATOM_ZERO, False] = envelopes[ca.ATOM_ZERO, not identity] = envelopes[None, not identity]
    tables = {}

    def up(x):
        return math.nextafter(x, math.inf)

    def down(x):
        return math.nextafter(x, -math.inf)

    @cache
    def radius(key, lo, hi):
        if key not in envelopes:
            return math.inf
        width, prefix, peak_a, peak_w = envelopes[key]
        return gram_radius(width, width * (hi-lo), prefix[hi] - prefix[lo], peak_a, peak_w)

    def gram_radius(width, count, mass_units, peak_a, peak_w):
        depth = sum(min(n, rows) + math.ceil(n/rows) for n in sizes) + 2*width + 8
        if depth >= 2**23:
            return math.inf
        gamma = up(depth / (2**24 - depth))
        keep = down(1 - gamma)
        eta = math.ldexp(1.0, -126)
        # A flushed input costs at most eta times the other operand.
        # 2|x| <= 1+x² absorbs this loss into the relative term and
        # one absolute eta. Charge both inputs, product and addition.
        slack = up((4*depth*eta) / keep)
        a2 = up(up(peak_a + slack) / keep)
        w2 = up(up(peak_w + slack) / keep)
        # sqrt(x+s) <= sqrt(x)+sqrt(s), including zero diagonals.
        extra = up(up(math.sqrt(slack)) * up(up(math.sqrt(a2)) + up(math.sqrt(w2))))
        mass = up(up(math.ldexp(mass_units, -149)) + up(count * up(extra + slack)))
        mass = up(mass / down(keep * keep))
        relative = up(gamma * up(mass * mass))
        absolute = up(slack * up(1 + up(a2 + w2)))
        return up(relative + up(count*count * up(absolute / down(keep * keep))))

    @cache
    def norm_interval(codec, start, length, mse, *, ordered=True):
        if exact_zero:
            return 0.0, 0.0
        ds = radius((None, not identity), 0, nb)
        key = equivalent.get(codec, codec), ordered and not identity
        de = radius(key, start//block, math.ceil((start+length)/block))
        low_signal = down(signal_energy - ds)
        if not math.isfinite(de) or low_signal <= 0 or not math.isfinite(mse):
            return 0.0, math.inf
        low_energy = down(down(mse) * signal_energy)
        high_energy = up(up(mse) * signal_energy)
        lo = down(down(low_energy - de) / up(signal_energy + ds))
        hi = up(up(high_energy + de) / low_signal)
        return max(0.0, down(math.sqrt(max(0.0, lo)))), up(math.sqrt(hi))

    @cache
    @allow_compiler_frontend("codec_optimizer.measure_nax_contraction_moments")
    def self_gram(codec, sorted_k):
        table = signal_table if codec == ca.ATOM_ZERO else covariance(codec, codec, sorted_k)
        diagonals.pop((codec, sorted_k), None)
        if sorted_k or identity:
            tables[codec, codec] = store_table(table)
        return rel_mse(math.fsum(table.flatten().tolist())), tuple(map(rel_mse, table.diag().tolist()))

    @cache
    @allow_compiler_frontend("codec_optimizer.measure_nax_contraction_moments")
    def coprocessor_mse(isa, codomain, output):
        mode = Offload(isa, codomain)
        mse = self_gram(mode, False)[0]
        if exact_zero or not math.isfinite(mse):
            return mse
        mse = up(norm_interval(mode, 0, k, mse, ordered=False)[1] ** 2)
        # rdma/mesh-as4-ane.mm#emit_quant_proj_mil, rdma/mesh-sme2.c#mesh_sme2_gemm_bf16
        if isa is LoweringISA.APPLE_ANE:
            tile_k, _, _ = ane_convolution_layout()
            partials = math.ceil(k / tile_k)
            rounding = (2*partials - 1) * TensorMoments.output_codec_mse(ca.ATOM_FP16)
        elif codomain is ExecCodomain.I8:
            rounding = 2 * TensorMoments.output_codec_mse(ca.ATOM_FP32)
        else:
            rounding = k * TensorMoments.output_codec_mse(ca.ATOM_FP32)
        mse += rounding * (1 + math.sqrt(mse))**2
        return mse + TensorMoments.output_codec_mse(output) * (1 + math.sqrt(mse))**2

    @cache
    @allow_compiler_frontend("codec_optimizer.measure_nax_contraction_moments")
    def diagonal_mse(codec, ordered):
        if codec == ca.ATOM_ZERO or nb*block <= edge//4 or (codec, codec) in tables:
            return self_gram(codec, ordered)[1]
        table = covariance(codec, codec, ordered, diagonal=True)
        diagonals[codec, ordered] = table
        return tuple(map(rel_mse, table.diag().tolist()))

    def block_mse(codec):
        return diagonal_mse(equivalent[codec], not identity)

    @cache
    @allow_compiler_frontend("codec_optimizer.measure_nax_contraction_moments")
    def prefix_radius(c):
        # m(prefix) <= m(K), n(prefix) <= n(K), max(prefix) <= max(K).
        count = edge // (2*block)
        stop = count*block
        if not 0 < stop < k or identity:
            return None
        if isinstance(c, (ca.MixedRadixPack, ca.StreamLutCode, ca.SparseOutlierSplit)):
            if stop % ca._contraction_block_alignment(c, k, block) == 0:
                covariance(c, c, False, ((0, stop), (0, stop)), diagonal=True)
                key = c, False, count
                if key in envelopes:
                    return radius(key, 0, count)
        return None

    # R_i <= R_joint by monotonicity in width, count, mass and peaks.
    # R_i/S_lo <= min((max(0,E)+R_joint)/S_lo, (sum hi_j)^2).
    @cache
    def certificate_floor(codec, start, length, ordered):
        if exact_zero or lower_signal <= 0:
            return 0.0
        c = equivalent[codec]
        layout = ordered and not identity
        de = None if ordered else prefix_radius(c)
        if de is None:
            diagonal_mse(c, layout)
            de = radius((c, layout), start//block, math.ceil((start+length)/block))
        return max(0.0, down(math.sqrt(max(0.0, down(de / lower_signal)))))

    from .plan_residency import measurement_snapshot
    deferred = tuple((codec, measurement_snapshot(lambda c=equivalent[codec]: self_gram(c, False)[0])) for codec in pool)
    planned, coverage = {}, {}

    signal_blocks = signal_table.tolist()

    def cancelling_zero_subsets(max_rel_rmse):
        # G is already in contraction order. Extend each negative edge by
        # the block minimizing ||sum(Z) + b||², retaining intermediate sets
        # even when only a later union can fit the omission budget.
        gram = signal_blocks
        limit = up(up(max_rel_rmse**2) * signal_energy)
        # Any subset costs at least the sum of its diagonal entries
        # plus every negative entry in its rows (including outside it).
        floors = [down(math.fsum(v for j, v in enumerate(row) if j == i or v < 0))
                  for i, row in enumerate(gram)]
        negative = down(math.fsum(min(0, x) for x in floors))
        possible = [i for i, x in enumerate(floors) if down(max(0, x) + negative) <= limit]
        found = set()
        visited = set()

        def energy(indices):
            return math.fsum(gram[i][j] for i in indices for j in indices)

        for pos, i in enumerate(possible):
            for j in possible[:pos]:
                if gram[i][j] >= 0:
                    continue
                group = frozenset((i, j))
                while group not in visited:
                    visited.add(group)
                    total = energy(group)
                    if total <= limit and total < min(gram[b][b] for b in group):
                        found.add(group)
                    cross = ((math.fsum(gram[b][c] for c in group), b)
                             for b in possible if b not in group)
                    step = min(((gram[b][b] + 2 * cov, b) for cov, b in cross if cov < 0),
                               default=None)
                    if step is None:
                        break
                    group |= {step[1]}

        # Disjoint cancellations need not have any mutual covariance.
        nested = frozenset()
        for group in sorted(found, key=lambda z: (energy(z), tuple(sorted(z)))):
            union = nested | group
            if energy(union) <= limit:
                nested = union
                found.add(nested)
        return tuple(sorted(tuple(sorted(z)) for z in found))

    def plan_splits(splits):
        planned.clear()
        for split in splits:
            previous = []
            start = 0
            for st in split:
                codec = equivalent[st.codec]
                end = start + st.width
                for other, interval in previous:
                    if other == codec:
                        continue
                    key = other, codec
                    region = interval, (start, end)
                    if order[other] > order[codec]:
                        key, region = key[::-1], region[::-1]
                    planned.setdefault(key, set()).add(region)
                previous.append((codec, (start, end)))
                start = end

    def interval_covariance(left, right, i, j, r, s):
        if (i >= suffix and left in zero_tail) or (r >= suffix and right in zero_tail):
            return 0.0
        if order[left] > order[right]:
            left, right, i, j, r, s = right, left, r, s, i, j
        key = left, right
        if left == right:
            prior = diagonals.get((left, not identity))
            if prior is not None and (left, not identity) in envelopes:
                step = max(1, edge // envelopes[left, not identity][0])
                if min(i, r)//step == (max(j, s)-1)//step:
                    return math.fsum(prior[i:j, r:s].flatten().tolist())
            self_gram(left, not identity)
            return rectangle(tables[key], i, j, r, s)
        requested = ((i*block, min(k, j*block)), (r*block, min(k, s*block)))
        if key not in tables or requested not in coverage[key]:
            requests = planned.get(key, set()) | {requested}
            region = tuple((min(lo for lo, _ in spans), max(hi for _, hi in spans))
                           for spans in zip(*requests))
            try:
                table = covariance(left, right, not identity, region, requests)
            except ScaleRepresentabilityError:
                if len(requests) == 1:
                    raise
                region, requests = requested, {requested}
                table = covariance(left, right, not identity, region)
            tables[key] = store_table(table, region)
            coverage[key] = requests
        p = tables[left, right]
        return rectangle(p, i, j, r, s)

    @lru_cache(maxsize=nb*len(pool))
    def disjoint_zero_norm(omitted):
        # Partition the negative covariance graph into independent
        # cancellation searches. Cross-component error is bounded by
        # the triangle inequality, never assumed zero.
        unseen = {b for lo, hi in omitted for b in range(lo, hi)}
        components = []
        while unseen:
            group = [unseen.pop()]
            for i in group:
                neighbours = {j for j in unseen if signal_blocks[i][j] < 0}
                unseen -= neighbours
                group.extend(neighbours)
            components.append(group)
        if len(components) < 2:
            return math.inf
        d, prefix, pa, pw = envelopes[ca.ATOM_ZERO, not identity]
        norms = []
        for group in components:
            energy = math.fsum(signal_blocks[i][j] for i in group for j in group)
            mass = sum(prefix[i+1] - prefix[i] for i in group)
            uncertainty = gram_radius(d, d * len(group), mass, pa, pw)
            bound = up(max(0.0, up(energy)) + uncertainty)
            norms.append(up(math.sqrt(up(bound / lower_signal))))
        return up(math.fsum(norms))

    @lru_cache(maxsize=nb*len(pool))
    def measure_split(intervals):
        with allow_compiler_frontend("codec_optimizer.measure_nax_contraction_split"):
            blocks = tuple((equivalent[codec], start // block, math.ceil((start + length) / block))
                           for start, length, codec in intervals)
            if exact_zero:
                return 0.0
            if lower_signal <= 0:
                return math.inf
            energy = math.fsum(
                (1 if i == j else 2) * interval_covariance(c, d, start, end, ds, de)
                for i, (c, start, end) in enumerate(blocks)
                for j, (d, ds, de) in enumerate(blocks[:i + 1])
            )
            if len(blocks) == 1 and intervals[0][1] < k:
                return rel_mse(energy)
            # mass([F_i]) = sum_i mass(F_i), depth(i,j) <= depth(max(d_i,d_j)).
            width = count = mass = 0
            peak_a = peak_w = 0.0
            for codec, lo, hi in blocks:
                key = codec, not identity
                if key not in envelopes:
                    return math.inf
                d, prefix, pa, pw = envelopes[key]
                width = max(width, d)
                count += d * (hi - lo)
                mass += prefix[hi] - prefix[lo]
                peak_a, peak_w = max(peak_a, pa), max(peak_w, pw)
            uncertainty = gram_radius(width, count, mass, peak_a, peak_w)
            joint = up(up(max(0.0, up(energy)) + uncertainty) / lower_signal)
            # ||sum_i E_i||² <= min(joint, (sum_i hi(E_i))²).
            if len(blocks) == 1:
                return joint
            norms = [norm_interval(c, start, length, measure_split(((start, length, c),)))[1]
                     for start, length, c in intervals]
            triangle = up(math.fsum(norms))
            omitted = tuple((lo, hi) for c, lo, hi in blocks if c == ca.ATOM_ZERO)
            if omitted:
                live = [v for v, (c, _, _) in zip(norms, blocks, strict=True) if c != ca.ATOM_ZERO]
                triangle = min(triangle, up(math.fsum([disjoint_zero_norm(omitted), *live])))
            return min(joint, up(triangle * triangle))

    # tr(G_A G_row) <= tr(G_A) tr(G_row) for positive semidefinite Grams.
    # Bound FP32 reduction roundoff and flush-to-zero before taking the ratio.
    def trace_bound(diagonal, count):
        depth = count + 2
        if depth >= 2**24:
            return math.inf
        return up(up(diagonal + depth * 2.0**-126) / (1 - depth * 2.0**-24))

    lower_signal = down(signal_energy - radius((None, not identity), 0, nb))
    a_trace = up(math.fsum(trace_bound(x, len(a)) for x in a_diag.tolist()) * len(a))
    row_bounds = []
    for panel in w.split(max(1, workspace // k)):
        norms = panel.float().square().sum(dim=1).tolist()
        for norm, live in zip(norms, panel.any(dim=1).tolist()):
            bound = up(up(a_trace * trace_bound(norm, k)) / lower_signal) if lower_signal > 0 else math.inf
            row_bounds.append(bound if live else 0.0)

    return TensorMoments(
        is_measured=True, block_size=block, channel_product_energy=tuple(energy.tolist()),
        contraction_permutation=tuple(perm.tolist()), signal_energy=signal_energy,
        unresolved_signal=not exact_zero and lower_signal <= 0,
        row_omission_bounds=tuple(row_bounds), contraction_source_bytes=activation.element_size(),
        coprocessor_mse=measurement_snapshot(coprocessor_mse),
        contraction_norm_interval=measurement_snapshot(norm_interval),
        contraction_uniform_interval=measurement_snapshot(lambda c: norm_interval(c, 0, k, self_gram(equivalent[c], False)[0], ordered=False)),
        contraction_strata=strata, contraction_blocks=measurement_snapshot(block_mse),
        measure_contraction_split=measurement_snapshot(measure_split),
        cancelling_zero_subsets=measurement_snapshot(cancelling_zero_subsets),
        contraction_certificate_floor=measurement_snapshot(certificate_floor),
        plan_contraction_splits=measurement_snapshot(plan_splits), deferred_contraction_mse=deferred,
    )


def measure_operand_moments(
    tensor: torch.Tensor, *, norm_weight: torch.Tensor | None = None,
    act_rms: torch.Tensor | OnlineActivationStats | None = None, sample_rows: int = 512,
) -> tuple[TensorMoments, tuple[float, ...]]:
    """Unified operand-measured moment extractor for ANY 1D/2D/ND tensor (weights, diagonal scales, activations, projections)."""
    t = tensor.detach()
    if t.ndim == 1:
        tm = measure_1d_norm_moments(t)
        return tm, tuple(float(v) for v in t.abs().tolist())
    t2 = t.float().reshape(-1, int(t.shape[-1]))
    return measure_2d_operand_moments(t2, norm_weight=norm_weight, act_rms=act_rms, sample_rows=sample_rows)


def absorb_fwht64_into_linear_weight(weight: torch.Tensor, *, side: TransformSide = TransformSide.IN, norm_weight: torch.Tensor | None = None, allow_high_dr_fold: bool = False, max_norm_dynamic_range: float = 16.0) -> torch.Tensor:
    from .eager_guard import allow_compiler_frontend
    if weight.ndim < 2 or side not in (TransformSide.IN, TransformSide.OUT, TransformSide.BOTH): raise ValueError(f"Invalid weight.ndim={weight.ndim} or side={side!r}")
    if norm_weight is not None and side == TransformSide.OUT: raise ValueError("norm_weight requires side in ('in', 'both')")
    with allow_compiler_frontend("codec_optimizer.absorb_linear"):
        w = weight.float()
        if norm_weight is not None:
            if norm_weight.ndim != 1 or norm_weight.shape[0] != w.shape[-1]: raise ValueError(f"norm_weight shape {tuple(norm_weight.shape)} != ({w.shape[-1]},)")
            nw_f = norm_weight.to(device=w.device, dtype=torch.float32)
            ax = nw_f.abs(); nz = ax > 0.0
            if not allow_high_dr_fold and bool(nz.any()):
                dr = float((ax[nz].max() / ax[nz].median().clamp_min(1e-12)).item())
                if dr > float(max_norm_dynamic_range):
                    raise NoFeasiblePlanError(
                        f"Refusing unpriced norm fold with dynamic range {dr:.1f}x > {max_norm_dynamic_range:.1f}x; "
                        "price via measure_2d_operand_moments / solve_compositional_codec_dp or keep norm unfolded in LogRangeCode"
                    )
            w = w * nw_f.reshape((1,) * (w.ndim - 1) + (w.shape[-1],))
        if side in (TransformSide.IN, TransformSide.BOTH): w = fwht64_blocks(w, dim=-1)
        if side in (TransformSide.OUT, TransformSide.BOTH): w = fwht64_blocks(w, dim=-2)
        return w.to(weight.dtype).contiguous()

def pack_weights_for_solved_graph(
    solved: SolvedTileGraph,
    state_dict: Mapping[str, Any],
    *,
    weight_key_map: Mapping[str, str] | None = None,
    codec_exprs: Mapping[str, CodecExpr] | None = None,
    activation_stats: Mapping[str, OnlineActivationStats | torch.Tensor] | None = None,
) -> PackedWeightBundle:
    from .eager_guard import allow_compiler_frontend
    w_edges = list(dict.fromkeys([e for e in solved.weight_edges if e in solved.edges] + [e for e in sorted(solved.edges) if solved.edges[e].is_weight]))
    eff_state: dict[str, Any] = dict(state_dict)
    src_md = getattr(getattr(solved, "source_graph", None), "metadata", None)
    factored_lr = dict(src_md.get("factored_low_rank_weights", {}) or {}) if isinstance(src_md, Mapping) else {}
    if not factored_lr:
        fl_prop = solved.solver_ledger.get("factored_low_rank_weights", "graph") if getattr(solved, "solver_ledger", None) is not None else None
        if isinstance(fl_prop, Mapping):
            factored_lr = dict(fl_prop)
    if factored_lr:
        with allow_compiler_frontend("pack_weights_for_solved_graph.factored_low_rank"):
            for orig_w, finfo in factored_lr.items():
                b_edge, v_edge, u_edge = str(finfo["base_edge"]), str(finfo["v_edge"]), str(finfo["u_edge"])
                if b_edge in eff_state and v_edge in eff_state and u_edge in eff_state:
                    continue
                try:
                    sd_k = _resolve_sd_key(orig_w, eff_state, weight_key_map)
                except KeyError:
                    continue
                raw_orig = eff_state[sd_k]
                if not isinstance(raw_orig, torch.Tensor) or raw_orig.ndim != 2:
                    continue
                wf = raw_orig.detach().to(torch.float32).contiguous()
                n_d, k_d = int(wf.shape[0]), int(wf.shape[1])
                r_eff, r_pad = int(finfo["rank_r"]), int(finfo["r_pad"])
                if finfo.get("kind") == "subspace":
                    u_svd, s_svd, vh_svd = _truncated_svd(wf, r_eff, n_iter=2)
                    ss = s_svd[:r_eff].clamp_min(0.0).sqrt()
                    ur, vr = u_svd[:, :r_eff] * ss.unsqueeze(0), vh_svd[:r_eff, :] * ss.unsqueeze(1)
                    s_hat = ur @ vr
                    w_base_t = wf - s_hat
                    gain = 1.0
                else:
                    b_hat, _ = dequant_packed_codec_expr(wf, finfo["base_codec"], absorb_fwht64=True)
                    u_svd, s_svd, vh_svd = _truncated_svd(wf - b_hat, r_eff, n_iter=2)
                    ss = s_svd[:r_eff].clamp_min(0.0).sqrt()
                    ur, vr = u_svd[:, :r_eff] * ss.unsqueeze(0), vh_svd[:r_eff, :] * ss.unsqueeze(1)
                    u_tmp = torch.zeros((n_d, r_pad), dtype=torch.float32, device=wf.device)
                    v_tmp = torch.zeros((r_pad, k_d), dtype=torch.float32, device=wf.device)
                    u_tmp[:, :r_eff] = ur
                    v_tmp[:r_eff, :] = vr
                    if bool(finfo.get("mmse_gauge", False)):
                        u_hat_q, _ = dequant_packed_codec_expr(u_tmp, finfo["u_codec"], absorb_fwht64=True)
                        v_hat_q, _ = dequant_packed_codec_expr(v_tmp, finfo["v_codec"], absorb_fwht64=True)
                        w_tot_hat = b_hat + u_hat_q @ v_hat_q
                        den = float((w_tot_hat * w_tot_hat).sum().item())
                        gain = float((wf * w_tot_hat).sum().item()) / den if den > 1e-12 else 1.0
                    else:
                        gain = 1.0
                    w_base_t = wf * gain
                u_pad = torch.zeros((n_d, r_pad), dtype=torch.float32, device=wf.device)
                v_pad = torch.zeros((r_pad, k_d), dtype=torch.float32, device=wf.device)
                u_pad[:, :r_eff] = ur * gain
                v_pad[:r_eff, :] = vr
                eff_state[b_edge] = w_base_t.to(raw_orig.dtype).contiguous()
                eff_state[v_edge] = v_pad.to(raw_orig.dtype).contiguous()
                eff_state[u_edge] = u_pad.to(raw_orig.dtype).contiguous()
    variant_sd_keys: dict[str, str] = {}
    frame_variants_list: list[tuple[str, str, str]] = []
    sw_vars = solved.solver_ledger.get("shared_weight_frame_variants", "graph") if getattr(solved, "solver_ledger", None) is not None else None
    if isinstance(sw_vars, Mapping):
        for v_edge, v_info in sorted(sw_vars.items()):
            if not isinstance(v_info, Mapping) or v_info.get("mode") != "per_frame_variant":
                continue
            base_e = str(v_info.get("base_edge", ""))
            if not base_e:
                continue
            frame_variants_list.append((str(v_edge), base_e, str(v_info.get("frame_key", ""))))
            if v_edge not in eff_state:
                base_sd = _resolve_sd_key(base_e, eff_state, weight_key_map)
                eff_state[v_edge] = eff_state[base_sd]
                variant_sd_keys[str(v_edge)] = base_sd
    packed, entries, fwht_edges, cursor, tot_p, tot_r = {}, {}, [], 0, 0, 0
    dt_map = {ExecCodomain.F32: (torch.float32, "fp32"), ExecCodomain.F16: (torch.float16, "fp16"), ExecCodomain.BF16: (torch.bfloat16, "bf16")}
    with allow_compiler_frontend("pack_weights_for_solved_graph"):
        from .basis_gauge_types import Fwht64Basis
        for ename in w_edges:
            st, sd_key = solved.edges[ename].state, _resolve_sd_key(ename, eff_state, weight_key_map)
            rec_sd_key = variant_sd_keys.get(ename, sd_key)
            if not isinstance(raw := eff_state[sd_key], torch.Tensor): raise TypeError(f"Weight edge {ename!r} must be a torch.Tensor")
            w_raw = raw.detach()
            sh, nel, rbytes = tuple(int(d) for d in w_raw.shape), int(w_raw.numel()), int(w_raw.numel() * w_raw.element_size())
            out_had_basis: tuple[OrthoBasis, bool] | None = None
            w_ct_consumers = [op for op in solved.ops if ename in op.in_edges[1:] and op.tile_program is not None and op.tile_program.has_contraction]
            supports = {dict(op.tile_program.metadata).get("output_row_support") for op in w_ct_consumers}
            if len(supports) == 1 and (support := supports.pop()) is not None:
                axis = int(not w_ct_consumers[0].tile_program.op.trans_b)
                w_raw = w_raw.index_select(axis, torch.tensor(support.active_n_rows, device=w_raw.device))
            all_tb_false_w = bool(w_ct_consumers) and all(
                not bool(dict(op.tile_program.metadata).get("trans_b", True))
                for op in w_ct_consumers if op.tile_program is not None
            )
            out_axis_len = sh[1] if (w_raw.ndim == 2 and all_tb_false_w) else (sh[0] if w_raw.ndim == 2 else 0)
            if w_raw.ndim == 2 and out_axis_len >= 64 and (out_axis_len % 64) == 0:
                consumer_out_bases: list[tuple[OrthoBasis, bool] | None] = []
                for op in solved.ops:
                    op_a = op.attrs
                    eff_out_edges = tuple(op_a.split_final_out_edges or op.out_edges)
                    if ename in op.in_edges and eff_out_edges and (oe := solved.edges.get(eff_out_edges[0])) is not None:
                        if oe.state.is_fwht64:
                            if isinstance(oe.state.basis, Fwht64Basis):
                                consumer_out_bases.append(oe.state.basis.to_ortho_basis())
                            else:
                                ob_l = oe.state.codec.unwrap_transforms().ortho_bases if isinstance(oe.state.codec, CodecExpr) else ()
                                consumer_out_bases.append((ob_l[0] if ob_l else ca.RAD_FWHT64_BASIS, False))
                        else:
                            consumer_out_bases.append(None)
                unique_out_bases = list(dict.fromkeys(consumer_out_bases))
                # Only absorb output FWHT into the shared weight when ALL consumers agree on the exact (basis, is_transposed)
                out_had_basis = unique_out_bases[0] if (len(unique_out_bases) == 1 and unique_out_bases[0] is not None) else None
                if out_had_basis is not None:
                    out_ob, out_tr = out_had_basis
                    if all_tb_false_w:
                        # For trans_b=False (e.g. linear_dx = dY @ W), the output axis is axis 1 (last axis) of W.
                        w_raw = _apply_ortho_torch(w_raw.float().contiguous(), out_ob, inverse=out_tr).to(w_raw.dtype)
                    else:
                        # For trans_b=True (e.g. linear = X @ W^T), the output axis is axis 0 of W.
                        w_raw = _apply_ortho_torch(w_raw.float().transpose(0, 1).contiguous(), out_ob, inverse=out_tr).transpose(0, 1).contiguous().to(w_raw.dtype)
            cexpr = (
                ((codec_exprs.get(ename) or codec_exprs.get(rec_sd_key)) if codec_exprs else None)
                or next((ce for op in solved.ops if ename in op.in_edges for ce in (getattr(op.tile_program, "weight_codec", None), op.attrs.weight_codec, op.attrs.codec_expr, op.orig_ir_node.attrs.weight_codec if op.orig_ir_node else None, op.orig_ir_node.attrs.codec_expr if op.orig_ir_node else None) if isinstance(ce, CodecExpr)), None)
                or (st.codec if isinstance(st.codec, CodecExpr) else None)
            )
            is_plain_atom = cexpr is None or (isinstance((unw_c := cexpr.unwrap_transforms()).core, ca.CodecAtom) and unw_c.core.kind in (AtomKind.ZERO, AtomKind.BF16, AtomKind.FP32) and not any(not g.folded_into_norm for g in unw_c.gauges))
            ck = ExecCodomain.ZERO if cexpr == ca.ATOM_ZERO else st.exec_codomain
            if is_plain_atom and cexpr is not None and unw_c.core.kind in (AtomKind.BF16, AtomKind.FP32):
                ck = ExecCodomain.F32 if unw_c.core.kind is AtomKind.FP32 else ExecCodomain.BF16
            is_had = bool(st.is_fwht64) or (cexpr is not None and any(b.kind in (OrthoKind.PLAIN_FWHT, OrthoKind.RADEMACHER_FWHT) and int(b.block_size) == 64 for b in cexpr.unwrap_transforms().ortho_bases))
            tsoff, sc_cnt, eff_label = None, 0, st.codec_label
            s_offsets: tuple[tuple[str, int, int], ...] = ()
            stratum_weight = any(
                ename in op.in_edges[1:] and op.plan is not None and op.plan.exec_mode == ExecutionMode.PER_STRATUM_NAX
                for op in solved.ops
            )
            uses_explicit_k_layout = stratum_weight or cexpr is not None and any(
                (isinstance(part, ca.CodecAtom) and part.scale_fmt is not None)
                or (isinstance(part, ca.MixedRadixPack) and part.carry_free_mma and part.scale_fmt == ScaleFmt.BLK64_FP32)
                or (isinstance(part, ca.BlockSplitSum) and (bool(part.perm_indices) or part.tail_to_k))
                for part in cexpr.walk()
            )
            if cexpr is not None and w_raw.ndim == 2 and not uses_explicit_k_layout:
                logical_k = sh[0] if all_tb_false_w else sh[1]
                uses_explicit_k_layout = ca.resolve_k_axis_block_split_strata(cexpr, logical_k) is not None
            packed_input = w_raw.transpose(0, 1) if uses_explicit_k_layout and w_raw.ndim == 2 and all_tb_false_w else w_raw
            if cexpr is not None and (stratum_weight or not is_plain_atom) and packed_input.ndim == 2 and (
                uses_explicit_k_layout or (sh[1] >= 64 and sh[1] % 64 == 0)
            ):
                use_per_row_i8 = any(
                    ename in op.in_edges and op.plan is not None
                    and op.plan.exec_codomain == ExecCodomain.I8
                    and getattr(op.lowering_isa, "value", str(op.lowering_isa)) == "apple_nax"
                    for op in solved.ops
                )
                act_rms_w: torch.Tensor | None = None
                if activation_stats:
                    raw_as: Any = activation_stats.get(ename)
                    if raw_as is None:
                        raw_as = activation_stats.get(rec_sd_key)
                    if raw_as is None:
                        for op in solved.ops:
                            if ename in op.in_edges and op.in_edges:
                                raw_as = activation_stats.get(op.in_edges[0])
                                if raw_as is None:
                                    raw_as = activation_stats.get(op.op_id)
                                if raw_as is not None:
                                    break
                    if isinstance(raw_as, OnlineActivationStats):
                        if raw_as.num_samples > 0:
                            act_rms_w = raw_as.act_rms()
                    elif isinstance(raw_as, torch.Tensor):
                        act_rms_w = raw_as
                pt, s_offsets = pack_codec_streams_for_micro_ir(packed_input, cexpr, align_bytes=EDGE_BUFFER_ALIGN_BYTES, absorb_fwht64=True, per_row_i8=use_per_row_i8, act_rms=act_rms_w)
                pb, sdt, did_fwht, eff_label = int(pt.numel()), str(pt.dtype), bool(is_had or out_had_basis is not None), cexpr.label()
                if did_fwht: fwht_edges.append(ename)
            else:
                if is_had and nel > 0:
                    # Check whether all consumer contractions read this weight untransposed (trans_b=False, e.g. linear_dx = dY @ W).
                    # For trans_b=False, the contracted axis is axis 0 of W (not axis -1) and MUST match the consumer's A-input orthogonal basis!
                    w_consumers = [op for op in solved.ops if ename in op.in_edges[1:] and op.tile_program is not None and op.tile_program.has_contraction]
                    all_tb_false = bool(w_consumers) and all(
                        not bool(dict(op.tile_program.metadata).get("trans_b", True))
                        for op in w_consumers if op.tile_program is not None
                    )
                    in_ob_pairs: list[tuple[OrthoBasis, bool]] = []
                    if all_tb_false and isinstance(w_consumers[0].in_state.basis, Fwht64Basis):
                        in_ob_pairs = [w_consumers[0].in_state.basis.to_ortho_basis()]
                    elif cexpr is not None:
                        cur_ce: Any = cexpr
                        while isinstance(cur_ce, (ca.OrthoWrap, ca.DiagonalGauge)):
                            if isinstance(cur_ce, ca.OrthoWrap) and cur_ce.basis.kind in (OrthoKind.PLAIN_FWHT, OrthoKind.RADEMACHER_FWHT) and int(cur_ce.basis.block_size) == 64:
                                in_ob_pairs.append((cur_ce.basis, bool(cur_ce.is_transposed)))
                            cur_ce = cur_ce.inner
                    if not in_ob_pairs and isinstance(st.basis, Fwht64Basis):
                        in_ob_pairs = [st.basis.to_ortho_basis()]
                    if in_ob_pairs:
                        ww_f = w_raw.float()
                        if all_tb_false and ww_f.ndim == 2:
                            ww_t = ww_f.transpose(0, 1).contiguous()
                            for b_in, b_tr in in_ob_pairs:
                                ww_t = _apply_ortho_torch(ww_t, b_in, inverse=b_tr)
                            ww_f = ww_t.transpose(0, 1).contiguous()
                        else:
                            for b_in, b_tr in in_ob_pairs:
                                ww_f = _apply_ortho_torch(ww_f, b_in, inverse=b_tr)
                        ww, did_fwht = ww_f.to(w_raw.dtype).contiguous(), True
                    else:
                        ww, did_fwht = (absorb_fwht64_into_linear_weight(w_raw, side=TransformSide.OUT if all_tb_false else TransformSide.IN) if w_raw.ndim >= 2 else fwht64_blocks(w_raw, dim=-1)), True
                else:
                    ww, did_fwht = w_raw, bool(out_had_basis is not None)
                if did_fwht: fwht_edges.append(ename)
                if ck is ExecCodomain.ZERO: pt, pb, sdt = torch.empty((0,), dtype=torch.uint8, device=w_raw.device), 0, "zero"
                else:
                    pt, sdt = (ww.contiguous(), ck.value) if st.is_index else (ww.to(dt_map[ck][0]).contiguous(), dt_map[ck][1])
                    pb = int(pt.numel() * pt.element_size())
            boff, abytes = align_up_bytes(cursor, EDGE_BUFFER_ALIGN_BYTES), align_up_bytes(pb, EDGE_BUFFER_ALIGN_BYTES)
            cursor, tot_p, tot_r = boff + abytes, tot_p + pb, tot_r + rbytes
            packed[ename] = pt
            entries[ename] = PackedWeightEntry(ename, rec_sd_key, sh, nel, eff_label, st.exec_codomain, "fwht64" if (is_had or out_had_basis is not None) else ("rope" if st.is_rope else "identity"), did_fwht, rbytes, pb, abytes, boff, tsoff, EDGE_BUFFER_ALIGN_BYTES, sdt, sc_cnt, s_offsets, cexpr)
    return PackedWeightBundle(str(solved.node_sku), packed, entries, tot_p, tot_r, cursor, tuple(fwht_edges), EDGE_BUFFER_ALIGN_BYTES, tuple(frame_variants_list))

DEFAULT_SENSITIVITY_FLOOR_ROLES: dict[str, float] = {
    "router": 8.0,
    "mhc": 16.0,
    "engram_gate": 8.0,
    "layer0": 8.0,
    "lm_head": 8.0,
    "embed": 8.0,
    "csa2_indexer": 8.0,
}


def deepseek_floor_candidates(min_bpe: float) -> tuple[CodecExpr, ...]:
    cands: list[CodecExpr] = []
    if float(min_bpe) <= 8.0 + 1e-9:
        cands.extend((
            ca.OrthoWrap(RAD_FWHT64_BASIS, ca.DiagonalGauge(ca.ATOM_FP8_E4M3, alpha=0.5, folded_into_norm=True)),
            ca.ATOM_FP8_E4M3,
        ))
    cands.append(ca.ATOM_WIRE_BF16)
    return tuple(cands)


def deepseek_sub4_moe_candidates() -> tuple[CodecExpr, ...]:
    trit5 = ca.MixedRadixPack(
        ca.ATOM_INT2, row_pack=1, col_pack=5, base_a=1, base_w=3,
        q_a_max=1, q_w_max=1, hw_a_bits=8, hw_w_bits=8,
        carry_free_mma=False, scale_fmt=ScaleFmt.BLK64_FP16,
    )
    return (
        ca.OrthoWrap(RAD_FWHT64_BASIS, ca.DiagonalGauge(trit5, alpha=0.5, folded_into_norm=True)),
        ca.OrthoWrap(
            RAD_FWHT64_BASIS,
            ca.DiagonalGauge(ca.SparseOutlierSplit(1, 64, ca.ATOM_FP8_E4M3, trit5), alpha=0.5, folded_into_norm=True),
        ),
        ca.OrthoWrap(
            RAD_FWHT64_BASIS,
            ca.DiagonalGauge(
                ca.StreamLutCode(
                    bits_per_index=2, group_dim=1, stages=1, codebook_codomain=ExecCodomain.I8,
                    dyadic_default=True, block_size=64, scale_fmt=ScaleFmt.BLK64_FP16,
                ),
                alpha=0.5, folded_into_norm=True,
            ),
        ),
        ca.OrthoWrap(
            RAD_FWHT64_BASIS,
            ca.DiagonalGauge(
                ca.StreamLutCode(
                    bits_per_index=3, group_dim=1, stages=1, codebook_codomain=ExecCodomain.I8,
                    dyadic_default=True, block_size=64, scale_fmt=ScaleFmt.BLK64_FP16,
                ),
                alpha=0.5, folded_into_norm=True,
            ),
        ),
    )


def deepseek_dense_candidates() -> tuple[CodecExpr, ...]:
    return (
        ca.OrthoWrap(RAD_FWHT64_BASIS, ca.DiagonalGauge(ca.ATOM_FP4_E2M1, alpha=0.5, folded_into_norm=True)),
        ca.OrthoWrap(RAD_FWHT64_BASIS, ca.DiagonalGauge(ca.ATOM_INT4, alpha=0.5, folded_into_norm=True)),
        ca.OrthoWrap(RAD_FWHT64_BASIS, ca.DiagonalGauge(ca.ATOM_INT6, alpha=0.5, folded_into_norm=True)),
        ca.OrthoWrap(RAD_FWHT64_BASIS, ca.DiagonalGauge(ca.ATOM_FP8_E4M3, alpha=0.5, folded_into_norm=True)),
        ca.ATOM_FP8_E4M3,
        ca.ATOM_WIRE_BF16,
    )


def apply_sensitivity_floors(
    layers: Sequence[LayerCodecSpec],
    *,
    role_floors: Mapping[str, float] | None = None,
    moe_expert_bpe_range: tuple[float, float] = (1.6, 2.25),
    compact_frontier: bool = True,
) -> list[LayerCodecSpec]:
    floors = dict(DEFAULT_SENSITIVITY_FLOOR_ROLES)
    if role_floors:
        floors.update({str(k): float(v) for k, v in role_floors.items()})
    moe_lo, moe_hi = float(moe_expert_bpe_range[0]), float(moe_expert_bpe_range[1])
    moe_cands = deepseek_sub4_moe_candidates()
    dense_cands = deepseek_dense_candidates()
    out: list[LayerCodecSpec] = []
    for s in layers:
        role = s.role.strip().lower()
        lname = s.name.lower()
        if not role:
            if s.layer_idx == 0 and s.domain == DataDomain.WEIGHT:
                role = "layer0"
            elif "lm_head" in lname:
                role = "lm_head"
            elif "router" in lname or "gate.weight" in lname:
                role = "router"
            elif "mhc" in lname:
                role = "mhc"
            elif "engram" in lname and "gate" in lname:
                role = "engram_gate"
            elif "indexer" in lname:
                role = "csa2_indexer"
            elif "expert" in lname and "shared" not in lname:
                role = "moe_expert"
        min_bpe = max(float(s.min_bpe), float(floors.get(role, 0.0)))
        if s.layer_idx == 0 and s.domain == DataDomain.WEIGHT:
            min_bpe = max(min_bpe, float(floors.get("layer0", 8.0)))
        max_bpe = s.max_bpe
        extra = list(s.extra_candidates)
        restrict = bool(s.restrict_candidates)
        if min_bpe >= 8.0:
            extra.extend(deepseek_floor_candidates(min_bpe))
            restrict = restrict or compact_frontier
        elif role == "moe_expert":
            min_bpe = max(min_bpe, moe_lo)
            max_bpe = min(float(max_bpe), moe_hi) if max_bpe is not None else moe_hi
            extra.extend(moe_cands)
            restrict = restrict or compact_frontier
        elif compact_frontier and s.domain == DataDomain.WEIGHT:
            extra.extend(dense_cands)
            restrict = True
        out.append(replace(
            s, role=role, min_bpe=min_bpe, max_bpe=max_bpe,
            extra_candidates=tuple(dict.fromkeys(extra)), restrict_candidates=restrict,
        ))
    return out


@dataclass(frozen=True)
class QuantizedWeightArtifact:
    packed_u8: torch.Tensor
    stream_offsets: tuple[tuple[str, int, int], ...]
    w_hat: torch.Tensor
    diag_gauge: torch.Tensor
    codec_expr: CodecExpr
    raw_bytes: int
    packed_bytes: int
    realized_bpe: float
    snr_db: float
    rel_rmse: float


def _ldlq_block64_compensate(
    w_rot: torch.Tensor,
    h_rot: torch.Tensor,
    core_expr: CodecExpr,
    *,
    damp_frac: float = 0.15,
) -> torch.Tensor:
    n, k = int(w_rot.shape[0]), int(w_rot.shape[1])
    nb = k // 64
    fb = _ldlq_fb(h_rot, nb, damp_frac, w_rot.device)
    work = w_rot.reshape(n, nb, 64).clone()
    if isinstance(core_expr, ca.SparseOutlierSplit) and core_expr.k_outliers > 0:
        bulk_w, top_idx, top_vals = _separate_topk(w_rot, 64, int(core_expr.k_outliers))
        bulk_q = _ldlq_block64_compensate(bulk_w, h_rot, core_expr.bulk, damp_frac=damp_frac)
        return bulk_q.reshape(n, nb, 64).scatter(-1, top_idx, top_vals).reshape(n, k)
    if isinstance(core_expr, ca.MixedRadixPack):
        rads = core_expr.effective_radices
        qmax = max(1, (min(rads) - 1) // 2) if rads else max(1, int(core_expr.q_w_max))
        if qmax <= 2:
            lut_mr = torch.arange(-qmax, qmax + 1, dtype=torch.float32, device=w_rot.device)
            sc = _fit_codebook_scales(work, lut_mr, bits=max(1, (2 * qmax).bit_length()), scale_dtype=torch.float16).to(torch.float32)
        else:
            sc = (work.abs().amax(dim=-1) / float(qmax)).clamp_min(1e-8)
        inv_s = torch.where(sc > 0.0, 1.0 / sc.clamp_min(1e-18), torch.zeros_like(sc))
        q_out = torch.empty_like(work)
        for j in range(64):
            col = work[:, :, j]
            qv = torch.round(col * inv_s).clamp(-float(qmax), float(qmax)) * sc
            q_out[:, :, j] = qv
            if j + 1 < 64:
                work[:, :, j + 1 :] -= (col - qv).unsqueeze(-1) * fb[:, j, j + 1 :].unsqueeze(0)
        return q_out.reshape(n, k)
    if isinstance(core_expr, ca.StreamLutCode):
        levels = _stream_lut_levels(int(core_expr.bits_per_index), core_expr.codebook_codomain == ExecCodomain.I8)
        cb = torch.tensor(levels, dtype=torch.float32, device=w_rot.device)
        q_out, _, _ = quantize_block64_ldlq(
            w_rot, h_rot, bits=int(core_expr.bits_per_index), codebook=cb.tolist(),
            damp_frac=damp_frac, per_row_scale=(core_expr.scale_fmt == ScaleFmt.PER_ROW_FP32),
        )
        return q_out
    if isinstance(core_expr, ca.CodecAtom):
        if core_expr.kind == AtomKind.FP4_E2M1:
            wd, wsc, wg = quantize_nvfp4_ldlq_2d(w_rot, h_rot, damp_frac=damp_frac)
            return (
                torch.tensor(_FP4_LUT, dtype=torch.float32, device=w_rot.device)[_unpack_nib4(wd, n, k // 16, 16)]
                * wsc.view(torch.float8_e4m3fn).to(torch.float32).reshape(n, k // 16, 1)
                * float(wg.item())
            ).reshape(n, k)
        bits_map = {AtomKind.INT2: 2, AtomKind.INT4: 4, AtomKind.INT6: 6, AtomKind.INT8: 8}
        if core_expr.kind in bits_map:
            q_out, _, _ = quantize_block64_ldlq(w_rot, h_rot, bits=bits_map[core_expr.kind], damp_frac=damp_frac)
            return q_out
    return w_rot


def quantize_weight_fwht_diag_ldlq(
    weight: torch.Tensor,
    codec_expr: CodecExpr,
    *,
    act_rms: torch.Tensor | None = None,
    hessian_64: torch.Tensor | None = None,
    damp_frac: float = 0.15,
    alpha: float = 0.5,
    align_bytes: int = EDGE_BUFFER_ALIGN_BYTES,
) -> QuantizedWeightArtifact:
    from .eager_guard import allow_compiler_frontend
    with allow_compiler_frontend("codec_optimizer.quantize_weight_fwht_diag_ldlq"):
        if weight.ndim != 2:
            raise ValueError(f"quantize_weight_fwht_diag_ldlq expects 2D weight [N, K], got {tuple(weight.shape)}")
        wf = weight.detach().to(torch.float32).contiguous()
        n, k = int(wf.shape[0]), int(wf.shape[1])
        raw_bytes = int(weight.numel() * weight.element_size())
        unw = codec_expr.unwrap_transforms()
        has_diag = bool(unw.gauges)
        ortho_steps = tuple(
            (tr.basis, bool(tr.is_transposed))
            for tr in unw.outer_to_inner
            if isinstance(tr, ca.OrthoWrap) and tr.basis != ca.IDENTITY_BASIS and tr.basis.kind != OrthoKind.NONE
        )
        if (ortho_steps or hessian_64 is not None) and (k % 64) != 0:
            raise ValueError(f"FWHT64/LDLQ requires K divisible by 64, got shape {(n, k)}")
        if has_diag:
            if act_rms is not None and hessian_64 is not None:
                d, _ = solve_optimal_diagonal_gauge(wf, act_rms, hessian_64=hessian_64)
            elif act_rms is not None:
                d, _ = solve_diagonal_gauge(wf, act_rms, alpha=alpha, max_ratio=8.0)
            else:
                chan_rms = wf.pow(2).mean(dim=0).sqrt().clamp_min(1e-6)
                geo = torch.exp(chan_rms.log().mean())
                d = (geo / chan_rms).pow(alpha).clamp(0.125, 8.0).to(torch.float32).contiguous()
        else:
            d = torch.ones((k,), dtype=torch.float32, device=wf.device)
        w_work = (wf * d.unsqueeze(0)).contiguous()
        for basis, tr_inv in ortho_steps:
            w_work = _apply_ortho_torch(w_work, basis, inverse=tr_inv)
        if hessian_64 is not None and (k % 64) == 0:
            nb = k // 64
            h = hessian_64.detach().to(dtype=torch.float32, device=wf.device)
            h = h.unsqueeze(0).expand(nb, 64, 64) if h.ndim == 2 else h
            inv_d = (1.0 / d).reshape(nb, 64)
            h_rot = h * inv_d.unsqueeze(2) * inv_d.unsqueeze(1)
            for basis, tr_inv in ortho_steps:
                h_rot = _apply_ortho_torch(h_rot, basis, inverse=tr_inv)
                h_rot = _apply_ortho_torch(h_rot.transpose(-2, -1).contiguous(), basis, inverse=tr_inv).transpose(-2, -1).contiguous()
            w_work = _ldlq_block64_compensate(w_work, h_rot, unw.core, damp_frac=damp_frac)
        streams: dict[str, torch.Tensor] = {}
        w_hat_rot = _pack_streams_recursive(w_work, unw.core, "", streams, absorb_fwht64=False)
        ordered = [
            sp.name for sp in lower_codec_expr(unw.core, direction=Direction.DECODE, skip_fwht=True).inputs
            if not sp.is_scalar and sp.name in streams
        ]
        ordered.extend(k_nm for k_nm in streams if k_nm not in ordered)
        cursor, offsets, chunks = 0, [], []
        for nm in ordered:
            raw_u8 = streams[nm].contiguous().view(torch.uint8).reshape(-1)
            off, sz = align_up_bytes(cursor, align_bytes), int(raw_u8.numel())
            offsets.append((nm, off, sz))
            chunks.append((off, raw_u8))
            cursor = off + max(align_bytes, align_up_bytes(sz, align_bytes))
        buf = torch.zeros((cursor,), dtype=torch.uint8, device=wf.device)
        for off, raw_u8 in chunks:
            if raw_u8.numel() > 0:
                buf[off : off + int(raw_u8.numel())].copy_(raw_u8)
        w_hat = w_hat_rot
        for basis, tr_inv in reversed(ortho_steps):
            w_hat = _apply_ortho_torch(w_hat, basis, inverse=not tr_inv)
        w_hat = (w_hat / d.unsqueeze(0)).contiguous()
        err2 = float((wf - w_hat).pow(2).sum().item())
        sig2 = float(wf.pow(2).sum().item())
        rel_rmse = math.sqrt(err2 / max(sig2, 1e-18)) if sig2 > 0.0 else 0.0
        snr_db = 99.0 if err2 <= 1e-18 else 10.0 * math.log10(max(sig2, 1e-18) / err2)
        packed_bytes = sum(int(t.numel() * t.element_size()) for t in streams.values())
        realized_bpe = (8.0 * float(packed_bytes)) / float(max(1, n * k))
        return QuantizedWeightArtifact(
            packed_u8=buf,
            stream_offsets=tuple(offsets),
            w_hat=w_hat,
            diag_gauge=d,
            codec_expr=codec_expr,
            raw_bytes=raw_bytes,
            packed_bytes=packed_bytes,
            realized_bpe=realized_bpe,
            snr_db=snr_db,
            rel_rmse=rel_rmse,
        )


__all__ = [
    "DEFAULT_SENSITIVITY_FLOOR_ROLES", "SYM_UNIFORM_16", "LayerCodecAssignment", "LayerCodecCandidate", "LayerCodecSpec",
    "NetworkCodecPlan", "NoFeasiblePlanError", "OnlineActivationStats", "PackedWeightBundle", "PackedWeightEntry",
    "QuantizedWeightArtifact",
    "absorb_fwht64_into_linear_weight", "apply_sensitivity_floors", "compute_depthwise_sensitivity",
    "deepseek_dense_candidates", "deepseek_floor_candidates", "deepseek_sub4_moe_candidates",
    "dequant_packed_codec_expr", "fwht64_antithetic_torch", "fwht64_blocks",
    "measure_1d_norm_moments", "measure_2d_operand_moments", "measure_nax_contraction_moments", "measure_operand_moments",
    "optimize_network_codecs", "pack_codec_streams_for_micro_ir",
    "pack_log_range_1d", "pack_residual_svd_mmse", "pack_weights_for_solved_graph",
    "quantize_block64_ldlq", "quantize_nvfp4_2d", "quantize_nvfp4_ldlq_2d", "quantize_weight_fwht_diag_ldlq",
    "solve_diagonal_gauge", "solve_optimal_diagonal_gauge", "unpack_log_range_1d",
]
