# SPDX-License-Identifier: Apache-2.0
"""General SM 120 Compiler Passes: Fusion IR, Block-64 Wire Promotion & Microbatch Overlap.

Model-agnostic and runtime-agnostic compiler passes operating strictly on generic
quantized wire IR (`WireOpNode`, `BlockScaleWire`, `WireFormat`), algebraic transfer
ops (`TransferOp`), and SM 120 hardware topology parameters.

Pure Python stdlib + local compiler algebra only (zero numpy, zero top-level torch).
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Collection, Sequence
import contextlib
from dataclasses import dataclass, replace
import sys
from typing import Any, Literal, TypeVar

from .codec_algebra import CodecExpr
from .tile_morphism_ir import (
    BlockScaleWire,
    MicrobatchOverlapPlan,
    TileMorphismError,
    WireFormat,
    WireOpKind,
    WireOpNode,
    plan_microbatch_comm_overlap,
)

SM120_DEFAULT_SM_COUNT: int = 170
SM120_DEFAULT_DRAM_BW_BPS: float = 1.792e12
SM120_DEFAULT_L2_BYTES: int = 100_663_296
SM120_DEFAULT_LAUNCH_OVERHEAD_US: float = 3.5
SM120_BLK64_QUANTUM: int = 64
SM120_MAX_GRID_N_TILES: int = 65535

_RHandle = TypeVar("_RHandle")
_LOut = TypeVar("_LOut")
_ROut = TypeVar("_ROut")
_SOut = TypeVar("_SOut")


# ---------------------------------------------------------------------------
# Pass #3 Data Structures: Block-64 Wire Promotion, Horizontal & Epilogue Fusion
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WirePromotionRecord:
    """Audit record for one inter-CTA wire promoted from row-wide INT8 to block-64 UE8M0."""

    wire_id: str
    producer_op_id: str
    consumer_op_ids: tuple[str, ...]
    old_format: WireFormat
    new_format: WireFormat
    rows_m: int
    width_n: int
    block_size: int
    barrier_eliminated: bool
    eliminated_tmp_f32_bytes: int
    eliminated_tmp_done_bytes: int


@dataclass(frozen=True)
class Block64PromotionResult:
    """Output of ``promote_block64_wires`` proving cross-CTA barrier elimination."""

    ops: tuple[WireOpNode, ...]
    promotions: tuple[WirePromotionRecord, ...]
    promoted_wires: frozenset[str]
    barriers_eliminated: int
    eliminated_tmp_f32_bytes: int
    eliminated_tmp_done_bytes: int


@dataclass(frozen=True)
class EpilogueSpec:
    """Exact CTA-local epilogue specification fused into a producer contraction kernel."""

    epilogue_op_id: str
    epilogue_kind: WireOpKind
    eliminated_wires: tuple[str, ...]
    extra_input_wires: tuple[str, ...]
    output_wires: tuple[str, ...]
    output_wire_format: WireFormat
    out_n: int
    h_q: int = 0
    h_kv: int = 0
    head_dim: int = 0
    cta_local: bool = True
    attrs: tuple[tuple[str, Any], ...] = ()
    global_bytes_eliminated: int = 0


@dataclass(frozen=True)
class FusedHorizontalGemm:
    """Two or more compatible contractions sharing one activation wire merged along N."""

    fused_op_id: str
    members: tuple[WireOpNode, ...]
    x_wire_id: str
    input_wire_format: WireFormat
    m: int
    k: int
    n_slices: tuple[tuple[int, int], ...]
    total_n: int
    outputs: tuple[str, ...]
    output_wire_formats: tuple[WireFormat, ...]
    weight_ids: tuple[str, ...]
    weight_codecs: tuple[CodecExpr | str | None, ...]
    device_rank: int
    branch_epilogues: tuple[EpilogueSpec | None, ...] = ()
    needs_cross_cta_amax_barrier: bool = False
    activation_bytes_saved: int = 0
    launches_saved: int = 0
    estimated_savings_us: float = 0.0

    @property
    def inputs(self) -> tuple[str, ...]:
        seen: list[str] = []
        for mem in self.members:
            for w in mem.inputs:
                if w not in seen:
                    seen.append(w)
        for ep in self.branch_epilogues:
            if ep is not None:
                for w in ep.extra_input_wires:
                    if w not in seen:
                        seen.append(w)
        return tuple(seen)

    @property
    def original_op_ids(self) -> tuple[str, ...]:
        ids = [mem.op_id for mem in self.members]
        for ep in self.branch_epilogues:
            if ep is not None:
                ids.append(ep.epilogue_op_id)
        return tuple(ids)


@dataclass(frozen=True)
class FusedEpilogueGemm:
    """Producer contraction fused with a fanout-1 CTA-local epilogue, eliminating intermediate wire."""

    fused_op_id: str
    producer: WireOpNode | FusedHorizontalGemm
    epilogue: WireOpNode
    epilogue_spec: EpilogueSpec
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    eliminated_wires: tuple[str, ...]
    device_rank: int
    needs_cross_cta_amax_barrier: bool = False
    global_bytes_eliminated: int = 0
    launches_saved: int = 1

    @property
    def original_op_ids(self) -> tuple[str, ...]:
        if isinstance(self.producer, FusedHorizontalGemm):
            return (*self.producer.original_op_ids, self.epilogue.op_id)
        return (self.producer.op_id, self.epilogue.op_id)


@dataclass(frozen=True)
class FusedOpPlan:
    """One scheduled executable step in a lowered SM 120 fused wire graph."""

    step_id: str
    kind: Literal["unfused", "horizontal_gemm", "epilogue_gemm"]
    node: WireOpNode | FusedHorizontalGemm | FusedEpilogueGemm
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    device_rank: int
    original_op_ids: tuple[str, ...]
    needs_cross_cta_amax_barrier: bool


@dataclass(frozen=True)
class FusionPassResult:
    """Complete output of ``run_sm120_fusion_pass``."""

    plan: tuple[FusedOpPlan, ...]
    horizontal_fusions: tuple[FusedHorizontalGemm, ...]
    epilogue_fusions: tuple[FusedEpilogueGemm, ...]
    wire_promotions: tuple[WirePromotionRecord, ...]
    eliminated_wires: frozenset[str]
    original_op_count: int
    fused_op_count: int
    launches_saved: int
    activation_bytes_saved: int
    epilogue_wire_bytes_eliminated: int
    tmp_barrier_bytes_eliminated: int
    barriers_eliminated: int
    promoted_ops: tuple[WireOpNode, ...]


# ---------------------------------------------------------------------------
# Internal DAG Integrity & Reachability Helpers
# ---------------------------------------------------------------------------


def _validate_wire_dag(ops: Sequence[WireOpNode]) -> tuple[dict[str, int], dict[str, list[int]]]:
    """Validate unique op_ids, single-assignment wires, and DAG acyclicity."""
    seen_ids: set[str] = set()
    producer_of: dict[str, int] = {}
    consumers_of: dict[str, list[int]] = {}
    for idx, op in enumerate(ops):
        if not isinstance(op, WireOpNode):
            raise TypeError(f"Expected WireOpNode at index {idx}, got {type(op)!r}")
        if op.op_id in seen_ids:
            raise TileMorphismError(f"Duplicate WireOpNode op_id {op.op_id!r}")
        seen_ids.add(op.op_id)
        for w in op.outputs:
            if not w:
                raise TileMorphismError(f"WireOpNode {op.op_id!r} declares empty output wire name")
            if w in producer_of:
                prev = ops[producer_of[w]].op_id
                raise TileMorphismError(f"Wire {w!r} has multiple producers: {prev!r} and {op.op_id!r}")
            producer_of[w] = idx
    for idx, op in enumerate(ops):
        for w in op.inputs:
            if not w:
                raise TileMorphismError(f"WireOpNode {op.op_id!r} declares empty input wire name")
            consumers_of.setdefault(w, []).append(idx)

    # Check acyclicity via Kahn's algorithm
    n = len(ops)
    adj: list[set[int]] = [set() for _ in range(n)]
    indeg = [0] * n
    for idx, op in enumerate(ops):
        for w in op.inputs:
            p = producer_of.get(w)
            if p is not None and idx not in adj[p]:
                if p == idx:
                    raise TileMorphismError(f"Self-loop wire {w!r} on op {op.op_id!r}")
                adj[p].add(idx)
                indeg[idx] += 1
    q = deque(i for i in range(n) if indeg[i] == 0)
    visited = 0
    while q:
        u = q.popleft()
        visited += 1
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    if visited != n:
        raise TileMorphismError("Cycle detected in WireOpNode DAG")
    return producer_of, consumers_of


def _build_step_adj(
    steps: Sequence[tuple[int, tuple[str, ...], tuple[str, ...]]],
) -> tuple[dict[int, set[int]], dict[int, set[int]]]:
    """Return (adj, reachable) over active step IDs based on wire producer -> consumer edges."""
    prod_of: dict[str, int] = {}
    for sid, _ins, outs in steps:
        for w in outs:
            prod_of[w] = sid
    adj: dict[int, set[int]] = {sid: set() for sid, _ins, _outs in steps}
    for sid, ins, _outs in steps:
        for w in ins:
            p = prod_of.get(w)
            if p is not None and p != sid:
                adj[p].add(sid)
    reachable: dict[int, set[int]] = {}
    for sid in adj:
        seen: set[int] = set()
        dq = deque(adj[sid])
        while dq:
            cur = dq.popleft()
            if cur in seen:
                continue
            seen.add(cur)
            dq.extend(adj.get(cur, ()))
        reachable[sid] = seen
    return adj, reachable


def _would_merge_create_cycle(
    adj: dict[int, set[int]],
    merge_ids: frozenset[int],
) -> bool:
    """Return True iff contracting ``merge_ids`` into one supernode introduces a cycle.

    A contraction of ``S`` in a DAG remains acyclic iff no path leaves ``S`` to a vertex
    outside ``S`` and returns to ``S``.
    """
    outside_from_s: set[int] = set()
    dq: deque[int] = deque()
    for u in merge_ids:
        for v in adj.get(u, ()):
            if v not in merge_ids and v not in outside_from_s:
                outside_from_s.add(v)
                dq.append(v)
    while dq:
        cur = dq.popleft()
        for nxt in adj.get(cur, ()):
            if nxt in merge_ids:
                return True
            if nxt not in outside_from_s:
                outside_from_s.add(nxt)
                dq.append(nxt)
    return False


def _topo_sort_steps(
    step_ids: Sequence[int],
    adj: dict[int, set[int]],
    order_key: dict[int, int],
) -> tuple[int, ...]:
    """Deterministic topological order breaking ties by earliest original op index."""
    indeg: dict[int, int] = {sid: 0 for sid in step_ids}
    for u in step_ids:
        for v in adj.get(u, ()):
            if v in indeg:
                indeg[v] += 1
    ready = sorted((sid for sid, d in indeg.items() if d == 0), key=lambda s: order_key[s])
    out: list[int] = []
    while ready:
        cur = ready.pop(0)
        out.append(cur)
        for nxt in adj.get(cur, ()):
            if nxt in indeg:
                indeg[nxt] -= 1
                if indeg[nxt] == 0:
                    ready.append(nxt)
                    ready.sort(key=lambda s: order_key[s])
    if len(out) != len(step_ids):
        raise TileMorphismError("Cycle introduced during fusion pass")
    return tuple(out)


# ---------------------------------------------------------------------------
# Pass #3A: Block-64 Wire Promotion (ROW_I8_F32 -> BLK64_I8_UE8M0)
# ---------------------------------------------------------------------------


def promote_block64_wires(
    ops: Sequence[WireOpNode],
    *,
    promote_graph_outputs: bool = False,
) -> Block64PromotionResult:
    """Promote row-wide INT8 wires (`N % 64 == 0`) to group-64 `INT8 + UE8M0` wires.

    Because every 64-element scale block is strictly CTA-local on SM 120 (`BN % 64 == 0`),
    promoting a producer-to-consumer wire from ``WireFormat.ROW_I8_F32`` to
    ``WireFormat.BLK64_I8_UE8M0`` proves ``needs_cross_cta_amax_barrier = False`` and
    eliminates global ``tmp_f32`` (`4 * M * N` bytes) and ``tmp_done`` (`4 * M` bytes).
    """
    op_list = list(ops)
    if not op_list:
        return Block64PromotionResult((), (), frozenset(), 0, 0, 0)
    producer_of, consumers_of = _validate_wire_dag(op_list)

    promoted_wires: set[str] = set()
    records: list[WirePromotionRecord] = []
    producer_updates: dict[int, WireOpNode] = {}
    consumer_promote_flags: dict[int, set[str]] = {}

    for wire_id, p_idx in producer_of.items():
        prod = op_list[p_idx]
        if prod.output_wire_format != WireFormat.ROW_I8_F32:
            continue
        if prod.n <= 0 or (prod.n % SM120_BLK64_QUANTUM) != 0:
            continue
        cons_idxs = tuple(dict.fromkeys(consumers_of.get(wire_id, ())))
        if not cons_idxs and not promote_graph_outputs:
            continue

        # Check every consumer accepts BLK64_I8_UE8M0 on this edge without conflicting format
        all_compatible = True
        for c_idx in cons_idxs:
            cons = op_list[c_idx]
            if cons.x_wire_id == wire_id and cons.input_wire_format not in (
                WireFormat.ROW_I8_F32,
                WireFormat.BLK64_I8_UE8M0,
            ):
                all_compatible = False
                break
            if cons.kind == WireOpKind.SWIGLU and len(cons.inputs) >= 2:
                # Dual-input SwiGLU requires sibling input to also be block-64 compatible
                for sib_w in cons.inputs:
                    if sib_w == wire_id:
                        continue
                    sib_p_idx = producer_of.get(sib_w)
                    if sib_p_idx is not None:
                        sib_p = op_list[sib_p_idx]
                        if sib_p.output_wire_format == WireFormat.ROW_I8_F32 and (sib_p.n % SM120_BLK64_QUANTUM) != 0:
                            all_compatible = False
                            break
                        if sib_p.output_wire_format not in (WireFormat.ROW_I8_F32, WireFormat.BLK64_I8_UE8M0):
                            all_compatible = False
                            break
                if not all_compatible:
                    break
        if not all_compatible:
            continue

        promoted_wires.add(wire_id)
        had_barrier = bool(prod.needs_cross_cta_amax_barrier)
        tmp_f32_b = (prod.m * prod.n * 4) if had_barrier else 0
        tmp_done_b = (prod.m * 4) if had_barrier else 0
        producer_updates[p_idx] = replace(
            producer_updates.get(p_idx, prod),
            output_wire_format=WireFormat.BLK64_I8_UE8M0,
            needs_cross_cta_amax_barrier=False,
        )
        for c_idx in cons_idxs:
            consumer_promote_flags.setdefault(c_idx, set()).add(wire_id)
        records.append(
            WirePromotionRecord(
                wire_id=wire_id,
                producer_op_id=prod.op_id,
                consumer_op_ids=tuple(op_list[c].op_id for c in cons_idxs),
                old_format=WireFormat.ROW_I8_F32,
                new_format=WireFormat.BLK64_I8_UE8M0,
                rows_m=prod.m,
                width_n=prod.n,
                block_size=SM120_BLK64_QUANTUM,
                barrier_eliminated=had_barrier,
                eliminated_tmp_f32_bytes=tmp_f32_b,
                eliminated_tmp_done_bytes=tmp_done_b,
            )
        )

    out_ops: list[WireOpNode] = []
    for idx, op in enumerate(op_list):
        cur = op
        if cur.outputs and set(cur.outputs).issubset(promoted_wires):
            cur = producer_updates.get(idx, cur)
        pw = consumer_promote_flags.get(idx)
        if pw and (cur.x_wire_id in pw or (cur.kind == WireOpKind.SWIGLU and set(cur.inputs).issubset(pw))):
            if cur.input_wire_format == WireFormat.ROW_I8_F32:
                cur = replace(cur, input_wire_format=WireFormat.BLK64_I8_UE8M0)
        out_ops.append(cur)

    barriers_elim = sum(1 for r in records if r.barrier_eliminated)
    f32_elim = sum(r.eliminated_tmp_f32_bytes for r in records)
    done_elim = sum(r.eliminated_tmp_done_bytes for r in records)
    return Block64PromotionResult(
        ops=tuple(out_ops),
        promotions=tuple(records),
        promoted_wires=frozenset(promoted_wires),
        barriers_eliminated=barriers_elim,
        eliminated_tmp_f32_bytes=f32_elim,
        eliminated_tmp_done_bytes=done_elim,
    )


# ---------------------------------------------------------------------------
# Pass #3B: General Horizontal & Epilogue Fusion IR Pass
# ---------------------------------------------------------------------------


def _resolve_head_dim(prod_n: int, ep: WireOpNode) -> int:
    ad = ep.attr_dict()
    if "head_dim" in ad and int(ad["head_dim"]) > 0:
        return int(ad["head_dim"])
    if ep.h_q > 0 and prod_n % ep.h_q == 0:
        return prod_n // ep.h_q
    if ep.h_kv > 0 and prod_n % ep.h_kv == 0:
        return prod_n // ep.h_kv
    return 0


def _check_epilogue_compatible(
    prod_m: int,
    prod_n: int,
    ep: WireOpNode,
    *,
    is_dual_wire_swiglu: bool = False,
) -> tuple[bool, int]:
    """Validate shape and SM 120 CTA-locality invariants for fusing ``ep`` into producer."""
    if not ep.can_fuse_epilogue or not ep.kind.is_fusible_epilogue:
        return False, 0
    if ep.m != prod_m:
        return False, 0
    head_dim = _resolve_head_dim(prod_n, ep)
    if ep.kind == WireOpKind.ROPE:
        if ep.n != prod_n or (prod_n % 2) != 0:
            return False, 0
        if ep.h_q > 0 and ((prod_n % ep.h_q) != 0 or ((prod_n // ep.h_q) % 2) != 0):
            return False, 0
        if head_dim > 0 and ((prod_n % head_dim) != 0 or (head_dim % 2) != 0):
            return False, 0
        return True, head_dim
    if ep.kind == WireOpKind.KV_NORM_ROPE_PACK:
        if ep.n != prod_n or (prod_n % 2) != 0:
            return False, 0
        if ep.output_wire_format == WireFormat.BLK16_NVFP4 and (prod_n % 16) != 0:
            return False, 0
        if head_dim > 0 and (prod_n % head_dim) != 0:
            return False, 0
        return True, head_dim
    if ep.kind == WireOpKind.HC_POST:
        if ep.n != prod_n:
            return False, 0
        return True, head_dim
    if ep.kind == WireOpKind.SWIGLU:
        if is_dual_wire_swiglu:
            return (ep.n == prod_n), head_dim
        return (prod_n == 2 * ep.n), head_dim
    return False, 0


def _step_io(
    node: WireOpNode | FusedHorizontalGemm | FusedEpilogueGemm,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    return node.inputs, node.outputs


def run_sm120_fusion_pass(
    ops: Sequence[WireOpNode],
    *,
    sm_count: int = SM120_DEFAULT_SM_COUNT,
    dram_bw_Bps: float = SM120_DEFAULT_DRAM_BW_BPS,
    launch_overhead_us: float = SM120_DEFAULT_LAUNCH_OVERHEAD_US,
    promote_block64: bool = True,
    promote_graph_outputs: bool = False,
    keep_wires: Collection[str] = (),
) -> FusionPassResult:
    """Run SM 120 block-64 wire promotion, horizontal input-sharing fusion, and epilogue fusion.

    1. **Block-64 Wire Promotion** (when ``promote_block64=True``): Promotes every
       ``ROW_I8_F32`` inter-CTA wire with ``N % 64 == 0`` to ``BLK64_I8_UE8M0``,
       eliminating cross-CTA amax barriers (``tmp_f32`` & ``tmp_done``).
    2. **Horizontal Input-Sharing Fusion**: Detects any 2+ compatible contractions
       (``gemm`` / ``router``) reading the exact same ``(device_rank, x_wire_id, M, K,
       input_wire_format)`` that form an acyclic contractible antichain and merges them
       into a single ``FusedHorizontalGemm`` whenever reading ``x`` once reduces memory
       traffic and launch overhead.
    3. **Producer-Consumer Epilogue Fusion**: Detects any contraction (standalone
       ``gemm`` / ``grouped_moe_w13`` / ``grouped_moe_w2`` / ``router`` or
       ``FusedHorizontalGemm``) whose fanout-1 output wire(s) feed a CTA-local fusible
       epilogue (``rope``, ``kv_norm_rope_pack``, ``hc_post``, ``swiglu``) and fuses
       them into a ``FusedEpilogueGemm`` (or per-branch epilogue on a horizontal GEMM),
       eliminating the intermediate global wire buffer.
    """
    if int(sm_count) < 1:
        raise ValueError(f"sm_count must be >= 1, got {sm_count}")
    bw = float(dram_bw_Bps)
    if bw <= 0.0:
        raise ValueError(f"dram_bw_Bps must be > 0, got {dram_bw_Bps}")
    launch_us = float(launch_overhead_us)
    if launch_us < 0.0:
        raise ValueError(f"launch_overhead_us must be >= 0, got {launch_overhead_us}")

    orig_ops = tuple(ops)
    if not orig_ops:
        return FusionPassResult((), (), (), (), frozenset(), 0, 0, 0, 0, 0, 0, 0, ())
    _validate_wire_dag(orig_ops)
    keep_set = frozenset(str(w) for w in keep_wires)

    # Stage 1: Block-64 Wire Promotion
    if promote_block64:
        promo = promote_block64_wires(orig_ops, promote_graph_outputs=promote_graph_outputs)
        work_ops = promo.ops
        wire_promotions = promo.promotions
        barriers_eliminated = promo.barriers_eliminated
        tmp_barrier_bytes_eliminated = promo.eliminated_tmp_f32_bytes + promo.eliminated_tmp_done_bytes
    else:
        work_ops = orig_ops
        wire_promotions = ()
        barriers_eliminated = 0
        tmp_barrier_bytes_eliminated = 0

    # Active mutable graph of steps: sid -> node
    nodes: dict[int, WireOpNode | FusedHorizontalGemm | FusedEpilogueGemm] = {
        i: op for i, op in enumerate(work_ops)
    }
    order_key: dict[int, int] = {i: i for i in range(len(work_ops))}
    next_sid = len(work_ops)

    def _current_adj() -> tuple[dict[int, set[int]], dict[int, set[int]]]:
        specs = [(sid, *_step_io(nd)) for sid, nd in nodes.items()]
        return _build_step_adj(specs)

    # Stage 2: Horizontal Input-Sharing Fusion
    horizontal_fusions_map: dict[int, FusedHorizontalGemm] = {}
    buckets: dict[tuple[int, str, int, int, WireFormat], list[int]] = {}
    for sid, nd in nodes.items():
        if isinstance(nd, WireOpNode) and nd.kind.is_horizontal_fusible and nd.x_wire_id:
            bkey = (nd.device_rank, nd.x_wire_id, nd.m, nd.k, nd.input_wire_format)
            buckets.setdefault(bkey, []).append(sid)

    for (dev_rank, x_wire, m_val, k_val, in_fmt), cand_sids in buckets.items():
        if len(cand_sids) < 2:
            continue
        remaining = list(cand_sids)
        while len(remaining) >= 2:
            adj, reachable = _current_adj()
            group: list[int] = [remaining[0]]
            for sid in remaining[1:]:
                if any((sid in reachable[g]) or (g in reachable[sid]) for g in group):
                    continue
                trial_ids = frozenset((*group, sid))
                if _would_merge_create_cycle(adj, trial_ids):
                    continue
                trial_total_n = sum(nodes[g].n for g in trial_ids if isinstance(nodes[g], WireOpNode))
                if (trial_total_n + SM120_BLK64_QUANTUM - 1) // SM120_BLK64_QUANTUM > SM120_MAX_GRID_N_TILES:
                    continue
                group.append(sid)
            remaining = [sid for sid in remaining if sid not in group]
            if len(group) < 2:
                continue

            members = tuple(nodes[g] for g in group if isinstance(nodes[g], WireOpNode))
            x_bytes = in_fmt.tensor_bytes(m_val, k_val)
            act_saved = (len(members) - 1) * x_bytes
            launches_sv = len(members) - 1
            est_us = (float(act_saved) / bw) * 1e6 + float(launches_sv) * launch_us
            if est_us <= 0.0:
                continue

            n_slices: list[tuple[int, int]] = []
            cur_n = 0
            for mem in members:
                n_slices.append((cur_n, cur_n + mem.n))
                cur_n += mem.n
            hgemm = FusedHorizontalGemm(
                fused_op_id="horiz_" + "_".join(mem.op_id for mem in members),
                members=members,
                x_wire_id=x_wire,
                input_wire_format=in_fmt,
                m=m_val,
                k=k_val,
                n_slices=tuple(n_slices),
                total_n=cur_n,
                outputs=tuple(w for mem in members for w in mem.outputs),
                output_wire_formats=tuple(mem.output_wire_format for mem in members),
                weight_ids=tuple(mem.weight_id for mem in members),
                weight_codecs=tuple(mem.weight_codec for mem in members),
                device_rank=dev_rank,
                branch_epilogues=(None,) * len(members),
                needs_cross_cta_amax_barrier=any(bool(mem.needs_cross_cta_amax_barrier) for mem in members),
                activation_bytes_saved=act_saved,
                launches_saved=launches_sv,
                estimated_savings_us=round(est_us, 4),
            )
            min_ord = min(order_key[g] for g in group)
            for g in group:
                del nodes[g]
            nodes[next_sid] = hgemm
            order_key[next_sid] = min_ord
            horizontal_fusions_map[next_sid] = hgemm
            next_sid += 1

    # Stage 3: Producer-Consumer Epilogue Fusion
    epilogue_fusions: list[FusedEpilogueGemm] = []
    eliminated_wires: set[str] = set()

    def _wire_fanout_and_consumers() -> tuple[dict[str, int], dict[str, list[int]]]:
        fan: dict[str, int] = {}
        cons: dict[str, list[int]] = {}
        for sid, nd in nodes.items():
            ins, _ = _step_io(nd)
            for w in ins:
                fan[w] = fan.get(w, 0) + 1
                cons.setdefault(w, []).append(sid)
        return fan, cons

    # Process producers in topological order
    adj_cur, _ = _current_adj()
    ordered_sids = _topo_sort_steps(list(nodes.keys()), adj_cur, order_key)

    for sid in ordered_sids:
        if sid not in nodes:
            continue
        prod = nodes[sid]

        # Pattern A: Standalone contraction producer -> fanout-1 CTA-local epilogue
        if isinstance(prod, WireOpNode) and prod.kind.is_epilogue_producer and prod.can_fuse_epilogue:
            if len(prod.outputs) != 1:
                continue
            out_w = prod.outputs[0]
            if out_w in keep_set:
                continue
            fan, cons = _wire_fanout_and_consumers()
            if fan.get(out_w, 0) != 1:
                continue
            c_sid = cons[out_w][0]
            if c_sid not in nodes or c_sid == sid:
                continue
            ep = nodes[c_sid]
            if not isinstance(ep, WireOpNode) or ep.device_rank != prod.device_rank:
                continue
            ok, hdim = _check_epilogue_compatible(prod.m, prod.n, ep, is_dual_wire_swiglu=False)
            if not ok:
                continue
            adj_now, _ = _current_adj()
            if _would_merge_create_cycle(adj_now, frozenset((sid, c_sid))):
                continue

            extra_ins = tuple(w for w in ep.inputs if w != out_w)
            merged_ins = tuple(dict.fromkeys((*prod.inputs, *extra_ins)))
            elim_bytes = prod.output_wire_format.tensor_bytes(prod.m, prod.n)
            ep_spec = EpilogueSpec(
                epilogue_op_id=ep.op_id,
                epilogue_kind=ep.kind,
                eliminated_wires=(out_w,),
                extra_input_wires=extra_ins,
                output_wires=ep.outputs,
                output_wire_format=ep.output_wire_format,
                out_n=ep.n,
                h_q=ep.h_q or prod.h_q,
                h_kv=ep.h_kv or prod.h_kv,
                head_dim=hdim,
                cta_local=True,
                attrs=ep.attrs,
                global_bytes_eliminated=elim_bytes,
            )
            fused_ep = FusedEpilogueGemm(
                fused_op_id=f"fused_{prod.op_id}_{ep.op_id}",
                producer=prod,
                epilogue=ep,
                epilogue_spec=ep_spec,
                inputs=merged_ins,
                outputs=ep.outputs,
                eliminated_wires=(out_w,),
                device_rank=prod.device_rank,
                needs_cross_cta_amax_barrier=bool(ep.output_wire_format.requires_row_amax_reduction),
                global_bytes_eliminated=elim_bytes,
                launches_saved=1,
            )
            min_ord = min(order_key[sid], order_key[c_sid])
            del nodes[sid]
            del nodes[c_sid]
            nodes[next_sid] = fused_ep
            order_key[next_sid] = min_ord
            next_sid += 1
            epilogue_fusions.append(fused_ep)
            eliminated_wires.add(out_w)
            continue

        # Patterns B & C: FusedHorizontalGemm -> dual-wire SwiGLU OR per-branch epilogues
        if isinstance(prod, FusedHorizontalGemm):
            fan, cons = _wire_fanout_and_consumers()

            # Pattern B: Dual horizontal GEMM (gate + up) -> single SwiGLU
            if (
                len(prod.members) == 2
                and all(m.can_fuse_epilogue and len(m.outputs) == 1 for m in prod.members)
                and prod.members[0].n == prod.members[1].n
            ):
                w0, w1 = prod.members[0].outputs[0], prod.members[1].outputs[0]
                if (
                    w0 not in keep_set
                    and w1 not in keep_set
                    and fan.get(w0, 0) == 1
                    and fan.get(w1, 0) == 1
                    and cons[w0][0] == cons[w1][0]
                ):
                    c_sid = cons[w0][0]
                    ep = nodes.get(c_sid)
                    if (
                        isinstance(ep, WireOpNode)
                        and ep.kind == WireOpKind.SWIGLU
                        and ep.device_rank == prod.device_rank
                    ):
                        ok, hdim = _check_epilogue_compatible(
                            prod.m, prod.members[0].n, ep, is_dual_wire_swiglu=True
                        )
                        adj_now, _ = _current_adj()
                        if ok and not _would_merge_create_cycle(adj_now, frozenset((sid, c_sid))):
                            extra_ins = tuple(w for w in ep.inputs if w not in (w0, w1))
                            merged_ins = tuple(dict.fromkeys((*prod.inputs, *extra_ins)))
                            elim_bytes = (
                                prod.members[0].output_wire_format.tensor_bytes(prod.m, prod.members[0].n)
                                + prod.members[1].output_wire_format.tensor_bytes(prod.m, prod.members[1].n)
                            )
                            ep_spec = EpilogueSpec(
                                epilogue_op_id=ep.op_id,
                                epilogue_kind=ep.kind,
                                eliminated_wires=(w0, w1),
                                extra_input_wires=extra_ins,
                                output_wires=ep.outputs,
                                output_wire_format=ep.output_wire_format,
                                out_n=ep.n,
                                h_q=ep.h_q,
                                h_kv=ep.h_kv,
                                head_dim=hdim,
                                cta_local=True,
                                attrs=ep.attrs,
                                global_bytes_eliminated=elim_bytes,
                            )
                            fused_ep = FusedEpilogueGemm(
                                fused_op_id=f"fused_{prod.fused_op_id}_{ep.op_id}",
                                producer=prod,
                                epilogue=ep,
                                epilogue_spec=ep_spec,
                                inputs=merged_ins,
                                outputs=ep.outputs,
                                eliminated_wires=(w0, w1),
                                device_rank=prod.device_rank,
                                needs_cross_cta_amax_barrier=bool(ep.output_wire_format.requires_row_amax_reduction),
                                global_bytes_eliminated=elim_bytes,
                                launches_saved=1,
                            )
                            min_ord = min(order_key[sid], order_key[c_sid])
                            del nodes[sid]
                            del nodes[c_sid]
                            nodes[next_sid] = fused_ep
                            order_key[next_sid] = min_ord
                            next_sid += 1
                            epilogue_fusions.append(fused_ep)
                            eliminated_wires.update((w0, w1))
                            continue

            # Pattern C: Per-branch CTA-uniform epilogues on FusedHorizontalGemm
            cur_h = prod
            branch_eps = list(cur_h.branch_epilogues)
            branch_outs = [mem.outputs for mem in cur_h.members]
            branch_fmts = list(cur_h.output_wire_formats)
            changed_h = False
            for b_idx, mem in enumerate(cur_h.members):
                if not mem.can_fuse_epilogue or len(mem.outputs) != 1 or branch_eps[b_idx] is not None:
                    continue
                out_w = mem.outputs[0]
                if out_w in keep_set:
                    continue
                fan, cons = _wire_fanout_and_consumers()
                if fan.get(out_w, 0) != 1:
                    continue
                c_sid = cons[out_w][0]
                if c_sid not in nodes or c_sid == sid:
                    continue
                ep = nodes[c_sid]
                if not isinstance(ep, WireOpNode) or ep.device_rank != cur_h.device_rank:
                    continue
                if ep.kind not in (WireOpKind.ROPE, WireOpKind.KV_NORM_ROPE_PACK, WireOpKind.HC_POST):
                    continue
                ok, hdim = _check_epilogue_compatible(mem.m, mem.n, ep, is_dual_wire_swiglu=False)
                if not ok:
                    continue
                adj_now, _ = _current_adj()
                if _would_merge_create_cycle(adj_now, frozenset((sid, c_sid))):
                    continue

                extra_ins = tuple(w for w in ep.inputs if w != out_w)
                elim_bytes = mem.output_wire_format.tensor_bytes(mem.m, mem.n)
                ep_spec = EpilogueSpec(
                    epilogue_op_id=ep.op_id,
                    epilogue_kind=ep.kind,
                    eliminated_wires=(out_w,),
                    extra_input_wires=extra_ins,
                    output_wires=ep.outputs,
                    output_wire_format=ep.output_wire_format,
                    out_n=ep.n,
                    h_q=ep.h_q or mem.h_q,
                    h_kv=ep.h_kv or mem.h_kv,
                    head_dim=hdim,
                    cta_local=True,
                    attrs=ep.attrs,
                    global_bytes_eliminated=elim_bytes,
                )
                branch_eps[b_idx] = ep_spec
                branch_outs[b_idx] = ep.outputs
                branch_fmts[b_idx] = ep.output_wire_format
                cur_h = replace(
                    cur_h,
                    outputs=tuple(w for bo in branch_outs for w in bo),
                    output_wire_formats=tuple(branch_fmts),
                    branch_epilogues=tuple(branch_eps),
                    needs_cross_cta_amax_barrier=any(
                        (
                            bool(branch_eps[i].output_wire_format.requires_row_amax_reduction)
                            if branch_eps[i] is not None
                            else bool(cur_h.members[i].needs_cross_cta_amax_barrier)
                        )
                        for i in range(len(cur_h.members))
                    ),
                    launches_saved=cur_h.launches_saved + 1,
                )
                nodes[sid] = cur_h
                horizontal_fusions_map[sid] = cur_h
                del nodes[c_sid]
                changed_h = True
                merged_branch_ins = tuple(dict.fromkeys((*mem.inputs, *extra_ins)))
                epilogue_fusions.append(
                    FusedEpilogueGemm(
                        fused_op_id=f"fused_{mem.op_id}_{ep.op_id}",
                        producer=mem,
                        epilogue=ep,
                        epilogue_spec=ep_spec,
                        inputs=merged_branch_ins,
                        outputs=ep.outputs,
                        eliminated_wires=(out_w,),
                        device_rank=cur_h.device_rank,
                        needs_cross_cta_amax_barrier=bool(ep.output_wire_format.requires_row_amax_reduction),
                        global_bytes_eliminated=elim_bytes,
                        launches_saved=1,
                    )
                )
                eliminated_wires.add(out_w)
            if changed_h:
                horizontal_fusions_map[sid] = cur_h

    # Final deterministic topological schedule
    final_adj, _ = _current_adj()
    final_sids = _topo_sort_steps(list(nodes.keys()), final_adj, order_key)
    plan_steps: list[FusedOpPlan] = []
    for sid in final_sids:
        nd = nodes[sid]
        if isinstance(nd, WireOpNode):
            plan_steps.append(
                FusedOpPlan(
                    step_id=nd.op_id,
                    kind="unfused",
                    node=nd,
                    inputs=nd.inputs,
                    outputs=nd.outputs,
                    device_rank=nd.device_rank,
                    original_op_ids=(nd.op_id,),
                    needs_cross_cta_amax_barrier=bool(nd.needs_cross_cta_amax_barrier),
                )
            )
        elif isinstance(nd, FusedHorizontalGemm):
            plan_steps.append(
                FusedOpPlan(
                    step_id=nd.fused_op_id,
                    kind="horizontal_gemm",
                    node=nd,
                    inputs=nd.inputs,
                    outputs=nd.outputs,
                    device_rank=nd.device_rank,
                    original_op_ids=nd.original_op_ids,
                    needs_cross_cta_amax_barrier=bool(nd.needs_cross_cta_amax_barrier),
                )
            )
        else:
            plan_steps.append(
                FusedOpPlan(
                    step_id=nd.fused_op_id,
                    kind="epilogue_gemm",
                    node=nd,
                    inputs=nd.inputs,
                    outputs=nd.outputs,
                    device_rank=nd.device_rank,
                    original_op_ids=nd.original_op_ids,
                    needs_cross_cta_amax_barrier=bool(nd.needs_cross_cta_amax_barrier),
                )
            )

    horiz_tuple = tuple(horizontal_fusions_map[s] for s in sorted(horizontal_fusions_map))
    ep_tuple = tuple(epilogue_fusions)
    act_bytes_saved = sum(h.activation_bytes_saved for h in horiz_tuple)
    ep_bytes_elim = sum(e.global_bytes_eliminated for e in ep_tuple)

    return FusionPassResult(
        plan=tuple(plan_steps),
        horizontal_fusions=horiz_tuple,
        epilogue_fusions=ep_tuple,
        wire_promotions=wire_promotions,
        eliminated_wires=frozenset(eliminated_wires),
        original_op_count=len(orig_ops),
        fused_op_count=len(plan_steps),
        launches_saved=len(orig_ops) - len(plan_steps),
        activation_bytes_saved=act_bytes_saved,
        epilogue_wire_bytes_eliminated=ep_bytes_elim,
        tmp_barrier_bytes_eliminated=tmp_barrier_bytes_eliminated,
        barriers_eliminated=barriers_eliminated,
        promoted_ops=work_ops,
    )


# ---------------------------------------------------------------------------
# Pass #6 Runtime Executor: Generic Dual-Microbatch Overlap Helper
# ---------------------------------------------------------------------------


def _enter_stream(stream: Any) -> Any:
    if stream is None:
        return contextlib.nullcontext()
    if callable(stream):
        cm = stream()
        if hasattr(cm, "__enter__") and hasattr(cm, "__exit__"):
            return cm
        raise TypeError(f"Stream factory returned non-context-manager {type(cm)!r}")
    if hasattr(stream, "__enter__") and hasattr(stream, "__exit__"):
        return stream
    cuda_mod = sys.modules.get("torch.cuda")
    stream_ctx = getattr(cuda_mod, "stream", None) if cuda_mod is not None else None
    if callable(stream_ctx):
        return stream_ctx(stream)
    raise TypeError(f"Unsupported stream object {type(stream)!r}: expected context manager, factory, or CUDA stream")


def _default_concat_outputs(parts: tuple[Any, Any]) -> Any:
    a, b = parts
    if isinstance(a, list) and isinstance(b, list):
        return a + b
    if isinstance(a, tuple) and isinstance(b, tuple):
        return a + b
    if isinstance(a, bytes) and isinstance(b, bytes):
        return a + b
    if isinstance(a, bytearray) and isinstance(b, bytearray):
        return a + b
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and hasattr(torch_mod, "Tensor") and isinstance(a, torch_mod.Tensor) and isinstance(b, torch_mod.Tensor):
        return torch_mod.cat((a, b), dim=0)
    raise TypeError(
        f"Cannot auto-concatenate microbatch outputs of types ({type(a).__name__}, {type(b).__name__}); "
        "provide an explicit concat_fn"
    )


def execute_dual_microbatch_plan(
    plan: MicrobatchOverlapPlan,
    *,
    dispatch_remote_fn: Callable[[int, int], _RHandle],
    run_local_fn: Callable[[int, int], _LOut],
    wait_remote_fn: Callable[[_RHandle], _ROut],
    combine_fn: Callable[[_LOut, _ROut], _SOut],
    concat_fn: Callable[[tuple[_SOut, ...]], Any] | None = None,
    stream_a: Any | None = None,
    stream_b: Any | None = None,
) -> Any:
    """Execute any ``MicrobatchOverlapPlan`` (k=1 monolithic or k=2 dual-microbatch pipelined).

    For ``num_microbatches == 2`` with ``slices = ((lo_a, hi_a), (lo_b, hi_b))``:
      1. ``stream_a`` dispatches remote microbatch A while ``stream_b`` runs local compute on B.
      2. ``stream_a`` awaits remote A.
      3. ``stream_b`` dispatches remote microbatch B while ``stream_a`` runs local compute on A.
      4. ``stream_b`` awaits remote B.
      5. Combines ``(local_a, remote_a)`` and ``(local_b, remote_b)`` and concatenates in exact
         original slice order ``[A, B]``.
    """
    if not isinstance(plan, MicrobatchOverlapPlan):
        raise TypeError(f"Expected MicrobatchOverlapPlan, got {type(plan)!r}")
    if plan.num_microbatches not in (1, 2) or len(plan.slices) != plan.num_microbatches:
        raise ValueError(f"Malformed MicrobatchOverlapPlan: num_microbatches={plan.num_microbatches}, slices={plan.slices!r}")
    prev_end = 0
    for lo, hi in plan.slices:
        if lo != prev_end or hi <= lo:
            raise ValueError(f"Non-contiguous or empty slices in MicrobatchOverlapPlan: {plan.slices!r}")
        prev_end = hi
    if prev_end != plan.total_tokens:
        raise ValueError(f"Slices end at {prev_end} != plan.total_tokens={plan.total_tokens}")

    if plan.num_microbatches == 1:
        lo0, hi0 = plan.slices[0]
        with _enter_stream(stream_a):
            handle0 = dispatch_remote_fn(lo0, hi0)
            rem0 = wait_remote_fn(handle0)
            loc0 = run_local_fn(lo0, hi0)
            out0 = combine_fn(loc0, rem0)
        return concat_fn((out0,)) if concat_fn is not None else out0

    (lo_a, hi_a), (lo_b, hi_b) = plan.slices
    with _enter_stream(stream_a):
        handle_a = dispatch_remote_fn(lo_a, hi_a)
    with _enter_stream(stream_b):
        loc_b = run_local_fn(lo_b, hi_b)
    with _enter_stream(stream_a):
        rem_a = wait_remote_fn(handle_a)

    with _enter_stream(stream_b):
        handle_b = dispatch_remote_fn(lo_b, hi_b)
    with _enter_stream(stream_a):
        loc_a = run_local_fn(lo_a, hi_a)
    with _enter_stream(stream_b):
        rem_b = wait_remote_fn(handle_b)

    with _enter_stream(stream_a):
        out_a = combine_fn(loc_a, rem_a)
    with _enter_stream(stream_b):
        out_b = combine_fn(loc_b, rem_b)

    if concat_fn is not None:
        return concat_fn((out_a, out_b))
    return _default_concat_outputs((out_a, out_b))


__all__ = [
    "Block64PromotionResult",
    "BlockScaleWire",
    "EpilogueSpec",
    "FusedEpilogueGemm",
    "FusedHorizontalGemm",
    "FusedOpPlan",
    "FusionPassResult",
    "MicrobatchOverlapPlan",
    "SM120_BLK64_QUANTUM",
    "SM120_DEFAULT_DRAM_BW_BPS",
    "SM120_DEFAULT_L2_BYTES",
    "SM120_DEFAULT_LAUNCH_OVERHEAD_US",
    "SM120_DEFAULT_SM_COUNT",
    "SM120_MAX_GRID_N_TILES",
    "WireFormat",
    "WireOpKind",
    "WireOpNode",
    "WirePromotionRecord",
    "execute_dual_microbatch_plan",
    "plan_microbatch_comm_overlap",
    "promote_block64_wires",
    "run_sm120_fusion_pass",
]
