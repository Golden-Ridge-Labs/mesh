# SPDX-License-Identifier: Apache-2.0
"""Unified Scheduled Morphism on Distributed Tile Sets (TileSet -> TileSet).

Replaces five disconnected special cases (1D strip_count/strip_axis, unlowered
OuterAxisFissionPlan, hardcoded CTA swizzle width, whole-op OpConcurrencyPlan,
and named collective templates) with one occurrence-indexed computation DAG,
typed monoid reduction fibers, and a jointly solved physical realization
(Placement, Traversal bijection sigma, Synchronization quotient q).

Pure Python stdlib + local compiler algebra only (zero numpy).
"""

from __future__ import annotations

from .physical_types import AxisKind

from .operation_types import ScanDirection

from .operation_types import CollectiveAlgebra

from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum, StrEnum
import math
from typing import Any, Generic, Literal, TypeVar

from .algebra import ALG_C2_INTERVAL, MonoidCombineIR, TransferOp, classify_monoid_algebra
from .basis_gauge_types import AlgebraicFrame, ErrorCertificate, IDENTITY_FRAME, SyncDomainKind
from .codec_algebra import ATOM_WIRE_BF16, CodecExpr, adjoint_codec_expr, is_homomorphic_for_monoid
from .tile_monoid_ir import AffineGuard, IndirectTileDomain, LayoutMorphism

S = TypeVar("S")

MemSpace = Literal["REG", "SRAM", "L2_SLC", "HBM_UNIFIED", "RDMA_RING", "IPC_PEER"]
EngineKind = Literal["COMPUTE_CU", "COPY_DMA", "RDMA_NIC", "ANE_SME"]
OccPhase = Literal["compute", "copy", "hop_tx", "hop_rx", "fold", "use", "retire"]

Coord = tuple[int, ...]
Key = tuple[int, str, Coord]              # (ValueVersion, PortId, Coord)
Occ = tuple[Key, int, OccPhase]           # (Key, InstanceId, Phase)
SyncGroup = tuple[SyncDomainKind, int, int, int]  # (domain, channel, epoch, group_id)


class TileMorphismError(ValueError):
    """Raised when a TileMorphism or ScheduledTileMorphism violates an algebraic law."""


class VisibilityScope(str, Enum):
    THREAD = "thread"
    THREADGROUP = "threadgroup"
    DEVICE = "device"
    SYSTEM = "system"
    FABRIC = "fabric"


@dataclass(frozen=True)
class Locus:
    node_id: int
    device_id: int
    engine: EngineKind = "COMPUTE_CU"
    space: MemSpace = "HBM_UNIFIED"


@dataclass(frozen=True)
class TileIndexSpace:
    """Finite typed tile lattice I = disjoint_union_s prod_a [0, E_{s,a})."""

    axes: tuple[str, ...]
    strata_extents: tuple[tuple[int, ...], ...]
    tile_shape: tuple[int, ...]
    valid_lanes: Callable[[Coord], tuple[tuple[int, int], ...]] | None = None
    indirect_pullback: IndirectTileDomain | None = None

    def __post_init__(self) -> None:
        if not self.strata_extents:
            raise TileMorphismError("TileIndexSpace requires at least one stratum")
        n_ax = len(self.axes)
        for ex in self.strata_extents:
            if len(ex) != n_ax or any(int(d) < 0 for d in ex):
                raise TileMorphismError(f"Stratum extent {ex!r} incompatible with axes {self.axes!r}")

    def total_tiles(self) -> int:
        return sum(int(math.prod(max(0, int(d)) for d in ex)) for ex in self.strata_extents)

    def iter_coords(self) -> tuple[Coord, ...]:
        out: list[Coord] = []
        for s_idx, ex in enumerate(self.strata_extents):
            if any(int(d) <= 0 for d in ex):
                continue
            cur: list[Coord] = [(s_idx,)]
            for dim in ex:
                cur = [(*prefix, c) for prefix in cur for c in range(int(dim))]
            out.extend(cur)
        return tuple(out)


@dataclass(frozen=True)
class TileFiberState:
    """Complete representation sheaf value at a tile key."""

    frame: AlgebraicFrame = IDENTITY_FRAME
    codec: CodecExpr = ATOM_WIRE_BF16
    layout: LayoutMorphism = field(default_factory=lambda: LayoutMorphism((1,), (1,), 2))
    numerics_tag: str = "bounded_rounding"


@dataclass(frozen=True)
class DistributedTileSet:
    """Object in the category of distributed, framed, coded tile sets."""

    spaces: Mapping[tuple[int, str], TileIndexSpace]
    states: Mapping[Key, TileFiberState]
    owners: Mapping[Key, frozenset[Locus]]
    default_state: TileFiberState = field(default_factory=TileFiberState)

    def state_of(self, key: Key) -> TileFiberState:
        return self.states.get(key, self.default_state)

    def owners_of(self, key: Key) -> frozenset[Locus]:
        return self.owners.get(key, frozenset())

    def all_keys(self) -> tuple[Key, ...]:
        keys: list[Key] = []
        for (ver, port), sp in self.spaces.items():
            for coord in sp.iter_coords():
                keys.append((ver, port, coord))
        return tuple(keys)


@dataclass(frozen=True)
class MonoidSpecLaw(Generic[S]):
    """Algebraic reduction monoid with explicit structural law witness."""

    combine_ir: MonoidCombineIR
    is_associative: bool = True
    is_commutative: bool = True
    requires_contiguous_intervals: bool = False
    error_witness: ErrorCertificate = field(default_factory=ErrorCertificate.identity)

    def __post_init__(self) -> None:
        if int(self.combine_ir.alg_class) == ALG_C2_INTERVAL:
            object.__setattr__(self, "requires_contiguous_intervals", True)
            object.__setattr__(self, "is_commutative", False)

    @classmethod
    def from_combine_ir(
        cls, combine_ir: MonoidCombineIR, *, error_witness: ErrorCertificate | None = None
    ) -> MonoidSpecLaw[Any]:
        is_c2 = int(combine_ir.alg_class) == ALG_C2_INTERVAL
        return cls(
            combine_ir=combine_ir,
            is_associative=bool(combine_ir.is_associative),
            is_commutative=bool(combine_ir.is_commutative) and not is_c2,
            requires_contiguous_intervals=is_c2,
            error_witness=error_witness or ErrorCertificate.identity(),
        )


@dataclass(frozen=True)
class Term(Generic[S]):
    """One leaf occurrence contributing to an output fiber (retains multiplicity)."""

    occurrence: str
    reads: tuple[Key, ...]
    lift_op: str = "identity"
    valid: AffineGuard = field(default_factory=AffineGuard.always_true)
    interval: tuple[int, int] | None = None


@dataclass(frozen=True)
class Fiber(Generic[S]):
    """Reduction fiber F_u = pi^{-1}(u): ordered or unordered terms folded by monoid."""

    terms: tuple[Term[S], ...]
    order: tuple[tuple[str, str], ...] = ()
    monoid: MonoidSpecLaw[S] | None = None
    finish_op: str = "identity"

    def read_keys(self) -> tuple[Key, ...]:
        return tuple(k for t in self.terms for k in t.reads)


@dataclass(frozen=True)
class RegionEffects:
    reads: frozenset[Key] = frozenset()
    writes: frozenset[Key] = frozenset()
    mutates: frozenset[Key] = frozenset()
    external_tokens: frozenset[str] = frozenset()

    def compose(self, other: RegionEffects) -> RegionEffects:
        return RegionEffects(
            reads=self.reads | other.reads,
            writes=self.writes | other.writes,
            mutates=self.mutates | other.mutates,
            external_tokens=self.external_tokens | other.external_tokens,
        )


@dataclass(frozen=True)
class TileMorphism:
    """Semantic morphism F: dom -> cod over distributed tile sets."""

    name: str
    dom: DistributedTileSet
    cod: DistributedTileSet
    fibers: Mapping[Key, Fiber[Any]]
    internal_keys: tuple[Key, ...] = ()
    effects: RegionEffects = field(default_factory=RegionEffects)

    def direct_causality(self) -> dict[Key, frozenset[Key]]:
        return {o: frozenset(fib.read_keys()) for o, fib in self.fibers.items()}

    def boundary_causality(self) -> dict[Key, frozenset[Key]]:
        """Exact reachability relation D subset cod x dom through internal keys."""
        dom_keys = set(self.dom.all_keys()) | {
            k for fib in self.fibers.values() for k in fib.read_keys() if k not in self.fibers
        }
        memo: dict[Key, frozenset[Key]] = {}

        def _reach(k: Key, stack: frozenset[Key]) -> frozenset[Key]:
            if k in memo:
                return memo[k]
            if k in stack:
                raise TileMorphismError(f"Cycle detected in TileMorphism {self.name!r} at {k!r}")
            fib = self.fibers.get(k)
            if fib is None:
                res = frozenset({k}) if k in dom_keys else frozenset()
                memo[k] = res
                return res
            acc: set[Key] = set()
            nxt = stack | {k}
            for rk in fib.read_keys():
                if rk in self.fibers:
                    acc.update(_reach(rk, nxt))
                else:
                    acc.add(rk)
            memo[k] = frozenset(acc)
            return memo[k]

        return {o: _reach(o, frozenset()) for o in self.cod.all_keys() if o in self.fibers}


@dataclass(frozen=True)
class Hop:
    src: Locus
    dst: Locus
    link_id: str
    wire_codec: CodecExpr = ATOM_WIRE_BF16
    wire_layout: LayoutMorphism = field(default_factory=lambda: LayoutMorphism((1,), (1,), 2))
    vc_id: int = 0
    completion_scope: VisibilityScope = VisibilityScope.FABRIC
    is_reversed: bool = False


@dataclass(frozen=True)
class FoldVertex:
    locus: Locus
    monoid: MonoidSpecLaw[Any]
    state: TileFiberState
    input_intervals: tuple[tuple[int, int], ...] = ()


@dataclass(frozen=True)
class RoutingHypergraph:
    """Directed Steiner reduction/multicast hypergraph R_u for fiber F_u."""

    sources: tuple[tuple[Occ, Locus], ...]
    sinks: tuple[tuple[Occ, Locus], ...]
    hops: tuple[Hop, ...] = ()
    fold_vertices: tuple[FoldVertex, ...] = ()


@dataclass(frozen=True)
class PhysicalRegion:
    region_id: str
    offset_bytes: int
    size_bytes: int
    version: int = 0


@dataclass(frozen=True)
class Placement:
    at: Mapping[Occ, Locus]
    routes: Mapping[Key, RoutingHypergraph]
    layout: Mapping[Occ, LayoutMorphism]
    allocation: Mapping[Occ, PhysicalRegion] = field(default_factory=dict)


@dataclass(frozen=True)
class Traversal:
    """Bijection sigma: Occ -> range(|I|) + per-occurrence engine issue metadata."""

    rank: Mapping[Occ, int]
    issue: Mapping[Occ, tuple[EngineKind, int]] = field(default_factory=dict)

    def inverse_order(self) -> tuple[Occ, ...]:
        return tuple(occ for occ, _ in sorted(self.rank.items(), key=lambda kv: kv[1]))


@dataclass(frozen=True)
class Synchronization:
    """Sync quotient q: Occ ->> G, poset edges, waits, visibility, and page retirements."""

    group: Mapping[Occ, SyncGroup]
    quotient_dag: tuple[tuple[SyncGroup, SyncGroup], ...] = ()
    waits: tuple[tuple[Occ, SyncGroup], ...] = ()
    scope: Mapping[SyncGroup, VisibilityScope] = field(default_factory=dict)
    retire_after: tuple[tuple[tuple[str, int], SyncGroup], ...] = ()

    def fiber_cardinality(self, g: SyncGroup) -> int:
        return sum(1 for grp in self.group.values() if grp == g)


@dataclass(frozen=True)
class ScheduledTileMorphism:
    morphism: TileMorphism
    placement: Placement
    traversal: Traversal
    sync: Synchronization
    occ_deps: tuple[tuple[Occ, Occ], ...] = ()
    reindex: Mapping[tuple[Occ, Occ], Callable[[Coord], Coord]] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Composition & Algebraic Law Verification
# ---------------------------------------------------------------------------


def compose_tile_morphisms(f1: TileMorphism, f2: TileMorphism, *, name: str | None = None) -> TileMorphism:
    """Functorial composition F2 o F1 preserving causality, multiplicity, and effects."""
    if set(f1.cod.spaces.keys()) != set(f2.dom.spaces.keys()):
        raise TileMorphismError(
            f"Port isomorphism mismatch composing {f1.name!r} -> {f2.name!r}: "
            f"cod={sorted(f1.cod.spaces.keys())!r} vs dom={sorted(f2.dom.spaces.keys())!r}"
        )
    for port in f1.cod.spaces:
        sp1, sp2 = f1.cod.spaces[port], f2.dom.spaces[port]
        if (
            sp1.axes != sp2.axes
            or sp1.strata_extents != sp2.strata_extents
            or sp1.tile_shape != sp2.tile_shape
            or sp1.indirect_pullback != sp2.indirect_pullback
        ):
            raise TileMorphismError(f"TileIndexSpace mismatch at seam port {port!r}")
        if (sp1.valid_lanes is None) != (sp2.valid_lanes is None):
            raise TileMorphismError(f"valid_lanes presence mismatch at seam port {port!r}")
        if sp1.valid_lanes is not None and sp2.valid_lanes is not None:
            for c in sp1.iter_coords():
                if sp1.valid_lanes(c) != sp2.valid_lanes(c):
                    raise TileMorphismError(f"valid_lanes mismatch at seam port {port!r} coord {c!r}")
    for key in f2.dom.all_keys():
        s1, s2 = f1.cod.state_of(key), f2.dom.state_of(key)
        if s1.frame != s2.frame or s1.codec != s2.codec or s1.layout != s2.layout or s1.numerics_tag != s2.numerics_tag:
            raise TileMorphismError(f"TileFiberState mismatch at seam key {key!r}: {s1} vs {s2}")

    # Preserve internal producer keys; alpha-rename private f1 keys colliding with f2 outputs,
    # and alpha-rename private f2 keys colliding with f1 fibers, inputs, internal_keys, reads, OR effect keys.
    seam_keys = set(f1.cod.all_keys())
    f1_dom_keys = set(f1.dom.all_keys())
    f2_cod_keys = set(f2.cod.all_keys())
    f1_eff_keys = f1.effects.reads | f1.effects.writes | f1.effects.mutates
    f2_eff_keys = f2.effects.reads | f2.effects.writes | f2.effects.mutates
    f1_raw_occupied = (
        set(f1.fibers)
        | f1_dom_keys
        | set(f1.internal_keys)
        | {r for fib in f1.fibers.values() for r in fib.read_keys()}
        | f1_eff_keys
    )
    used_versions = (
        {k[0] for k in (f1_raw_occupied | f2_eff_keys | f2_cod_keys)}
        | {k[0] for k in f2.fibers}
        | {k[0] for k in f2.internal_keys}
    )
    next_ver = (max(used_versions) + 1) if used_versions else 1
    f1_private_keys = (set(f1.fibers) | set(f1.internal_keys)) - f1_dom_keys - seam_keys
    rename_f1: dict[Key, Key] = {}
    for k in dict.fromkeys((*f2_cod_keys, *f2_eff_keys)):
        if k in f1_raw_occupied:
            if k in f2_cod_keys and (k in f1_dom_keys or k in seam_keys):
                raise TileMorphismError(f"Output key collision {k!r} in composition {f1.name!r} -> {f2.name!r}")
            if k in f1_private_keys:
                new_k1: Key = (next_ver, k[1], k[2])
                next_ver += 1
                rename_f1[k] = new_k1

    def _remap_f1(k: Key) -> Key:
        return rename_f1.get(k, k)

    merged_fibers: dict[Key, Fiber[Any]] = {}
    for k, fib in f1.fibers.items():
        rk = _remap_f1(k)
        new_terms = tuple(replace(t, reads=tuple(_remap_f1(r) for r in t.reads)) for t in fib.terms)
        merged_fibers[rk] = replace(fib, terms=new_terms)
    f1_eff = RegionEffects(
        reads=frozenset(_remap_f1(k) for k in f1.effects.reads),
        writes=frozenset(_remap_f1(k) for k in f1.effects.writes),
        mutates=frozenset(_remap_f1(k) for k in f1.effects.mutates),
        external_tokens=f1.effects.external_tokens,
    )
    f1_internal_remapped = tuple(_remap_f1(k) for k in f1.internal_keys)
    f1_eff_remapped = f1_eff.reads | f1_eff.writes | f1_eff.mutates
    f1_occupied = (
        set(merged_fibers)
        | f1_dom_keys
        | set(f1_internal_remapped)
        | {r for fib in merged_fibers.values() for r in fib.read_keys()}
        | f1_eff_remapped
    )
    rename_f2: dict[Key, Key] = {}
    for k in dict.fromkeys((*f2.fibers.keys(), *f2.internal_keys)):
        if k in f1_occupied:
            if k in f2_cod_keys:
                raise TileMorphismError(f"Output key collision {k!r} in composition {f1.name!r} -> {f2.name!r}")
            new_k: Key = (next_ver, k[1], k[2])
            next_ver += 1
            rename_f2[k] = new_k

    def _remap_key(k: Key) -> Key:
        return rename_f2.get(k, k)

    for k, fib in f2.fibers.items():
        rk = _remap_key(k)
        new_terms = tuple(
            replace(t, reads=tuple(_remap_key(r) for r in t.reads))
            for t in fib.terms
        )
        merged_fibers[rk] = replace(fib, terms=new_terms)
    f2_eff = RegionEffects(
        reads=frozenset(_remap_key(k) for k in f2.effects.reads),
        writes=frozenset(_remap_key(k) for k in f2.effects.writes),
        mutates=frozenset(_remap_key(k) for k in f2.effects.mutates),
        external_tokens=f2.effects.external_tokens,
    )
    internal = tuple(dict.fromkeys((*f1_internal_remapped, *seam_keys, *(_remap_key(k) for k in f2.internal_keys))))
    return TileMorphism(
        name=name or f"({f2.name} o {f1.name})",
        dom=f1.dom,
        cod=f2.cod,
        fibers=merged_fibers,
        internal_keys=internal,
        effects=f1_eff.compose(f2_eff),
    )


def verify_zero_copy_swizzle_compatibility(
    prod_layout: LayoutMorphism,
    cons_layout: LayoutMorphism,
    sample_coords: Sequence[Coord],
    reindex: Callable[[Coord], Coord] | None = None,
) -> bool:
    """Law: addr_cons(j) == addr_prod(r(j)) for every valid lane coordinate j."""
    fn = reindex or (lambda c: c)
    return all(cons_layout.physical_byte_offset(c) == prod_layout.physical_byte_offset(fn(c)) for c in sample_coords)


def _is_acyclic(edges: Sequence[tuple[Any, Any]]) -> bool:
    adj: dict[Any, list[Any]] = {}
    indeg: dict[Any, int] = {}
    for u, v in edges:
        if u == v:
            return False
        adj.setdefault(u, []).append(v)
        indeg.setdefault(u, 0)
        indeg[v] = indeg.get(v, 0) + 1
    q = deque(n for n, d in indeg.items() if d == 0)
    visited = 0
    while q:
        cur = q.popleft()
        visited += 1
        for nxt in adj.get(cur, ()):
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                q.append(nxt)
    return visited == len(indeg)


def verify_scheduled_tile_morphism(sched: ScheduledTileMorphism) -> None:
    """Verify all six load-bearing algebraic laws on a ScheduledTileMorphism."""
    m, loc, sigma, sync = sched.morphism, sched.placement, sched.traversal, sched.sync
    occs = set(loc.at.keys())

    # 1. Traversal bijection sigma: I -> range(|I|)
    if set(sigma.rank.keys()) != occs:
        raise TileMorphismError("Traversal sigma domain does not match realized occurrence set")
    ranks = sorted(sigma.rank.values())
    if ranks != list(range(len(occs))):
        raise TileMorphismError("Traversal sigma is not a bijection onto range(|I|)")

    # 2. Causal monotonicity per locus & 4. Cross-engine quotient separation
    q_edges = set(sync.quotient_dag)
    # Transitive reachability in quotient_dag
    q_adj: dict[SyncGroup, set[SyncGroup]] = {}
    for ga, gb in q_edges:
        q_adj.setdefault(ga, set()).add(gb)

    def _q_reaches(src_g: SyncGroup, dst_g: SyncGroup) -> bool:
        if src_g == dst_g:
            return False
        seen = {src_g}
        dq = deque([src_g])
        while dq:
            cur = dq.popleft()
            for nxt in q_adj.get(cur, ()):
                if nxt == dst_g:
                    return True
                if nxt not in seen:
                    seen.add(nxt)
                    dq.append(nxt)
        return False

    for a, b in sched.occ_deps:
        if a not in occs or b not in occs:
            raise TileMorphismError(f"Dependency references unknown occurrence: {(a, b)!r}")
        la, lb = loc.at[a], loc.at[b]
        if la == lb and sigma.rank[a] >= sigma.rank[b]:
            raise TileMorphismError(f"Causal monotonicity violated on {la}: sigma({a})={sigma.rank[a]} >= sigma({b})={sigma.rank[b]}")
        if la.engine != lb.engine or la.node_id != lb.node_id or la.device_id != lb.device_id:
            ga_opt, gb_opt = sync.group.get(a), sync.group.get(b)
            if ga_opt is None or gb_opt is None or not _q_reaches(ga_opt, gb_opt):
                raise TileMorphismError(f"Cross-engine/rank dependency {a!r} -> {b!r} not separated in quotient DAG")

    # 3. Monoid-class fiber well-formedness & interior-hop codec homomorphism
    for key, rhg in loc.routes.items():
        fib = m.fibers.get(key)
        fib_mon_ir = fib.monoid.combine_ir if (fib is not None and fib.monoid is not None) else None
        for hop in rhg.hops:
            if fib_mon_ir is not None and not is_homomorphic_for_monoid(hop.wire_codec, fib_mon_ir):
                raise TileMorphismError(
                    f"Hop {hop.link_id!r} for {key!r} violates codec-monoid homomorphism "
                    f"({hop.wire_codec.label()} vs {classify_monoid_algebra(fib_mon_ir).canonical_name})"
                )
        for fv in rhg.fold_vertices:
            if fib_mon_ir is not None and fv.monoid.combine_ir != fib_mon_ir:
                raise TileMorphismError(
                    f"Fold vertex at {fv.locus} for {key!r} declares monoid "
                    f"{classify_monoid_algebra(fv.monoid.combine_ir).canonical_name!r} "
                    f"mismatched with fiber monoid {classify_monoid_algebra(fib_mon_ir).canonical_name!r}"
                )
            if not fv.monoid.is_associative:
                raise TileMorphismError(f"Non-associative fold vertex at {fv.locus} for {key!r} is illegal")
            if not is_homomorphic_for_monoid(fv.state.codec, fv.monoid.combine_ir):
                raise TileMorphismError(
                    f"Interior fold vertex at {fv.locus} for {key!r} violates codec-monoid homomorphism "
                    f"({fv.state.codec.label()} vs {classify_monoid_algebra(fv.monoid.combine_ir).canonical_name})"
                )
            if fv.monoid.requires_contiguous_intervals or int(fv.monoid.combine_ir.alg_class) == ALG_C2_INTERVAL:
                if not fv.input_intervals:
                    raise TileMorphismError(f"C2 interval fold at {fv.locus} for {key!r} missing required input_intervals")
                for iv in fv.input_intervals:
                    if int(iv[0]) >= int(iv[1]):
                        raise TileMorphismError(
                            f"C2 interval fold at {fv.locus} for {key!r} has empty or reversed interval {iv}"
                        )
                for iv_a, iv_b in zip(fv.input_intervals, fv.input_intervals[1:]):
                    if iv_a[1] != iv_b[0]:
                        raise TileMorphismError(
                            f"C2 interval fold at {fv.locus} for {key!r} combines non-adjacent intervals {iv_a} and {iv_b}"
                        )

    # 6. Zero-copy swizzle-address compatibility for same-region producer -> consumer deps
    for a, b in sched.occ_deps:
        ra, rb = loc.allocation.get(a), loc.allocation.get(b)
        la_m, lb_m = loc.layout.get(a), loc.layout.get(b)
        if ra is not None and rb is not None and ra == rb and la_m is not None and lb_m is not None:
            rfn = sched.reindex.get((a, b))
            if rfn is None and lb_m.shape != la_m.shape:
                raise TileMorphismError(f"Zero-copy shape mismatch between {a!r} ({la_m.shape}) and {b!r} ({lb_m.shape})")
            coords: list[Coord] = [()]
            for dim in lb_m.shape:
                coords = [(*p, i) for p in coords for i in range(max(1, int(dim)))]
            if not verify_zero_copy_swizzle_compatibility(la_m, lb_m, coords, reindex=rfn):
                raise TileMorphismError(f"Zero-copy swizzle mismatch between {a!r} and {b!r} on shared region {ra!r}")

    # 5. Acyclicity of combined wait + quotient + allocation-reuse graph
    graph_edges: list[tuple[Any, Any]] = [(("G", ga), ("G", gb)) for ga, gb in sync.quotient_dag]
    for occ, grp in sync.group.items():
        graph_edges.append((("O", occ), ("G", grp)))
    for occ, wait_grp in sync.waits:
        graph_edges.append((("G", wait_grp), ("O", occ)))
    for occ_a, occ_b in sched.occ_deps:
        graph_edges.append((("O", occ_a), ("O", occ_b)))
    # Resource reuse: any occurrence allocated to region (id, ver + 1) waits on retire_after((id, ver))
    by_reg_ver: dict[tuple[str, int], list[Occ]] = {}
    for occ, reg in loc.allocation.items():
        by_reg_ver.setdefault((reg.region_id, reg.version), []).append(occ)
    for (rid, ver), ret_grp in sync.retire_after:
        for nxt_occ in by_reg_ver.get((rid, ver + 1), ()):
            graph_edges.append((("G", ret_grp), ("O", nxt_occ)))
    if not _is_acyclic(graph_edges):
        raise TileMorphismError(f"Synchronization/retirement cycle detected in ScheduledTileMorphism {m.name!r}")


# ---------------------------------------------------------------------------
# Joint Lexicographic Swizzle-Quotient Traversal & Exact Projections
# ---------------------------------------------------------------------------


def _hilbert_2d_index(x: int, y: int, order: int) -> int:
    """Exact 2D Hilbert curve index for coordinates in [0, 2^order)^2."""
    d, s = 0, 1 << max(0, order - 1)
    cx, cy = int(x), int(y)
    while s > 0:
        rx = 1 if (cx & s) else 0
        ry = 1 if (cy & s) else 0
        d += s * s * ((3 * rx) ^ ry)
        if ry == 0:
            if rx == 1:
                cx = (s - 1) - cx
                cy = (s - 1) - cy
            cx, cy = cy, cx
        s >>= 1
    return d


def build_lex_swizzled_traversal(
    occs: Sequence[Occ],
    *,
    fission_epoch: Callable[[Occ], int],
    quotient: Mapping[Occ, SyncGroup],
    tile_xy: Callable[[Occ], tuple[int, int]],
    k_order: Callable[[Occ], int] | None = None,
    issue_of: Callable[[Occ], tuple[EngineKind, int]] | None = None,
) -> Traversal:
    """Build causal bijection sigma = rank(phi_cache, q, hilbert_2d_within_fiber, k_order).

    - When |G| == 1 (local GEMM), reduces to full-grid 2D Hilbert L2/SLC swizzle.
    - When |G| > 1 (distributed release), swizzles 2D tiles strictly INSIDE each release
      fiber q^{-1}(g) so epoch g=0 completes in O(|I|/|G|) without release starvation.
    - Leading fission_epoch phi_cache lowers cache-bounded outer fission directly into sigma.
    """
    k_fn = k_order or (lambda _o: 0)
    # Normalize per-fiber local coordinates for tight Hilbert order inside each q-fiber
    min_xy: dict[SyncGroup | None, tuple[int, int]] = {}
    max_xy: dict[SyncGroup | None, tuple[int, int]] = {}
    for o in occs:
        g = quotient.get(o)
        x, y = tile_xy(o)
        if g not in min_xy:
            min_xy[g] = (x, y)
            max_xy[g] = (x, y)
        else:
            min_xy[g] = (min(min_xy[g][0], x), min(min_xy[g][1], y))
            max_xy[g] = (max(max_xy[g][0], x), max(max_xy[g][1], y))
    fiber_ord: dict[SyncGroup | None, int] = {}
    for g, (x0, y0) in min_xy.items():
        span = max(1, max_xy[g][0] - x0 + 1, max_xy[g][1] - y0 + 1)
        fiber_ord[g] = max(1, int(math.ceil(math.log2(span))))

    def _sort_key(o: Occ) -> tuple[Any, ...]:
        g = quotient.get(o)
        x, y = tile_xy(o)
        x0, y0 = min_xy[g]
        g_key = (g[0].value, g[1], g[2], g[3]) if g is not None else ("", 0, 0, 0)
        return (int(fission_epoch(o)), g_key, _hilbert_2d_index(x - x0, y - y0, fiber_ord[g]), int(k_fn(o)), o)

    ordered = sorted(occs, key=_sort_key)
    rank = {o: idx for idx, o in enumerate(ordered)}
    issue = {o: issue_of(o) for o in ordered} if issue_of is not None else {}
    return Traversal(rank=rank, issue=issue)


def solve_quotient_blocks_2d(
    m_tiles: int,
    n_tiles: int,
    *,
    target_groups: int,
    prefer_axis: AxisKind = AxisKind.AUTO,
) -> tuple[int, int, Callable[[int, int], int]]:
    """General 2D tile-block quotient q: [0, m_tiles) x [0, n_tiles) ->> [0, G).

    Exact projections:
    - prefer_axis='row' -> 1D row strips (never collapses on n_tiles == 1).
    - prefer_axis='col' -> 1D col strips (works even when m_tiles == 1!).
    - prefer_axis='2d' / 'auto' -> balanced 2D blocks minimizing perimeter / L2 miss rate.
    """
    mt, nt = max(1, int(m_tiles)), max(1, int(n_tiles))
    g_req = max(1, min(int(target_groups), mt * nt))
    if prefer_axis == AxisKind.ROW:
        gm, gn = min(g_req, mt), 1
    elif prefer_axis == AxisKind.COL:
        gm, gn = 1, min(g_req, nt)
    else:
        best: tuple[float, int, int] | None = None
        for cand_m in range(1, min(g_req, mt) + 1):
            cand_n = max(1, min(nt, g_req // cand_m))
            prod = cand_m * cand_n
            if prod <= 0:
                continue
            # Prefer hitting target group count while keeping block aspect ratio close to square
            bm, bn = mt / cand_m, nt / cand_n
            score = abs(prod - g_req) * 100.0 + (bm + bn)
            if best is None or score < best[0]:
                best = (score, cand_m, cand_n)
        _, gm, gn = best or (0.0, 1, 1)
    sm = max(1, (mt + gm - 1) // gm)
    sn = max(1, (nt + gn - 1) // gn)

    def _q(tm: int, tn: int) -> int:
        return min(gm - 1, max(0, tm) // sm) * gn + min(gn - 1, max(0, tn) // sn)

    return gm, gn, _q


def _swap_hop_link_id_unordered(link_id: str, sn: int, dn: int, sg: int, dg: int) -> str:
    """Symmetric single-step directional token swap depending ONLY on unordered ``{(sn,sg),(dn,dg)}``."""
    a_n, b_n = (sn, dn) if sn <= dn else (dn, sn)
    a_g, b_g = (sg, dg) if sg <= dg else (dg, sg)
    pats: list[tuple[str, str]] = []
    if a_n != b_n:
        pats.extend((
            (f"_n{a_n}_to_n{b_n}", f"_n{b_n}_to_n{a_n}"),
            (f"n{a_n}_to_n{b_n}", f"n{b_n}_to_n{a_n}"),
            (f"_r{a_n}_to_r{b_n}", f"_r{b_n}_to_r{a_n}"),
            (f"r{a_n}_to_r{b_n}", f"r{b_n}_to_r{a_n}"),
            (f"_{a_n}_{b_n}", f"_{b_n}_{a_n}"),
        ))
    if a_g != b_g:
        pats.append((f"_g{a_g}_to_g{b_g}", f"_g{b_g}_to_g{a_g}"))
    for lo, hi in pats:
        if link_id.count(lo) + link_id.count(hi) == 1:
            return link_id.replace(lo, hi, 1) if lo in link_id else link_id.replace(hi, lo, 1)
    return link_id


def _reverse_hop_link_id(link_id: str, src: Locus, dst: Locus) -> str:
    """Exact involution on ALL strings ``Sigma*`` for every ``(src, dst)`` pair.

    Because ``g = _swap_hop_link_id_unordered`` depends only on the unordered pair
    ``{src, dst}``, returning ``g(s)`` iff ``g(g(s)) == s`` (else ``s``) guarantees
    ``_reverse_hop_link_id(_reverse_hop_link_id(s, src, dst), dst, src) == s`` universally.
    """
    if not link_id or (src.node_id == dst.node_id and src.device_id == dst.device_id):
        return link_id
    sn, dn, sg, dg = int(src.node_id), int(dst.node_id), int(src.device_id), int(dst.device_id)
    cand = _swap_hop_link_id_unordered(link_id, sn, dn, sg, dg)
    if cand != link_id and _swap_hop_link_id_unordered(cand, sn, dn, sg, dg) == link_id:
        return cand
    return link_id


def adjoint_routing_hypergraph(
    rhg: RoutingHypergraph,
    *,
    wire_codec_adjoint: Callable[[CodecExpr], CodecExpr] | None = None,
) -> RoutingHypergraph:
    """Contravariant dagger functor on a distributed ``RoutingHypergraph``.

    Swaps sources <-> sinks, reverses every directed ``Hop`` (preserving link identity
    direction reversal via ``is_reversed`` and transforming ``wire_codec`` via
    ``adjoint_codec_expr``), and reverses interval order on non-commutative C2
    ``FoldVertex`` reductions.
    """
    adj_c = wire_codec_adjoint or adjoint_codec_expr
    adj_hops = tuple(
        Hop(
            src=h.dst,
            dst=h.src,
            link_id=_reverse_hop_link_id(h.link_id, h.src, h.dst),
            wire_codec=adj_c(h.wire_codec),
            wire_layout=h.wire_layout,
            vc_id=h.vc_id,
            completion_scope=h.completion_scope,
            is_reversed=not h.is_reversed,
        )
        for h in reversed(rhg.hops)
    )
    adj_folds = tuple(
        FoldVertex(
            locus=fv.locus,
            monoid=fv.monoid,
            state=replace(fv.state, codec=adj_c(fv.state.codec)),
            input_intervals=(
                tuple(reversed(fv.input_intervals))
                if fv.monoid.requires_contiguous_intervals
                else fv.input_intervals
            ),
        )
        for fv in reversed(rhg.fold_vertices)
    )
    return RoutingHypergraph(
        sources=rhg.sinks,
        sinks=rhg.sources,
        hops=adj_hops,
        fold_vertices=adj_folds,
    )


def build_collective_routing_hypergraph(
    collective_kind: CollectiveAlgebra,
    participants: Sequence[Locus],
    *,
    wire_codec: CodecExpr = ATOM_WIRE_BF16,
    wire_layout: LayoutMorphism | None = None,
    monoid: MonoidSpecLaw[Any] | None = None,
    frame: AlgebraicFrame = IDENTITY_FRAME,
    root_rank: int | None = None,
    scan_direction: str = "forward",
    src_rank: int = 0,
    dst_rank: int = 1,
    port_name: str = "transfer",
) -> RoutingHypergraph:
    """Construct the full multi-rank ``RoutingHypergraph`` across all ``W`` participants."""
    loci = tuple(participants) if participants else (Locus(0, 0),)
    ws = len(loci)
    lay = wire_layout or LayoutMorphism((1,), (1,), 2)
    ck = CollectiveAlgebra(collective_kind)
    rr = int(root_rank) % ws if (root_rank is not None and ws > 0) else 0
    sr = int(src_rank) % ws if ws > 0 else 0
    dr = int(dst_rank) % ws if ws > 0 else 0

    def _occ(r: int, phase: OccPhase) -> Occ:
        return ((0, port_name, (r,)), 0, phase)

    def _hop(u: int, v: int, vc: int = 0) -> Hop:
        return Hop(
            src=loci[u],
            dst=loci[v],
            link_id=f"{ck}_r{u}_to_r{v}",
            wire_codec=wire_codec,
            wire_layout=lay,
            vc_id=vc & 0xFF,
            completion_scope=VisibilityScope.FABRIC,
        )

    fstate = TileFiberState(frame=frame, codec=wire_codec, layout=lay)
    sources: tuple[tuple[Occ, Locus], ...] = ()
    sinks: tuple[tuple[Occ, Locus], ...] = ()
    hops: list[Hop] = []
    folds: list[FoldVertex] = []
    if ws <= 1:
        sources = ((_occ(0, "hop_tx"), loci[0]),)
        sinks = ((_occ(0, "hop_rx"), loci[0]),)
    elif ck == CollectiveAlgebra.P2P:
        sources = ((_occ(sr, "hop_tx"), loci[sr]),)
        sinks = ((_occ(dr, "hop_rx"), loci[dr]),)
        if sr != dr:
            hops.append(_hop(sr, dr, 0))
    elif ck == CollectiveAlgebra.BROADCAST:
        sources = ((_occ(rr, "hop_tx"), loci[rr]),)
        sinks = tuple((_occ(r, "hop_rx"), loci[r]) for r in range(ws))
        for r in range(ws):
            if r != rr:
                hops.append(_hop(rr, r, r))
    elif ck in (CollectiveAlgebra.ALL_REDUCE, CollectiveAlgebra.ALLREDUCE, CollectiveAlgebra.ALLREDUCE_SUM) and root_rank is not None:
        sources = tuple((_occ(r, "hop_tx"), loci[r]) for r in range(ws))
        sinks = ((_occ(rr, "hop_rx"), loci[rr]),)
        for r in range(ws):
            if r != rr:
                hops.append(_hop(r, rr, r))
        if monoid is not None:
            folds.append(FoldVertex(loci[rr], monoid, fstate))
    elif ck in (CollectiveAlgebra.AFFINE_SCAN, CollectiveAlgebra.C2_AFFINE_SCAN, CollectiveAlgebra.AFFINE_SCAN_FWD, CollectiveAlgebra.AFFINE_SCAN_REV, CollectiveAlgebra.MATRIX_SCAN, CollectiveAlgebra.C2_MATRIX_SCAN, CollectiveAlgebra.MATRIX_SCAN_FWD, CollectiveAlgebra.MATRIX_SCAN_REV):
        is_rev = ck.is_reverse(ScanDirection(scan_direction))
        sources = tuple((_occ(r, "hop_tx"), loci[r]) for r in range(ws))
        sinks = tuple((_occ(r, "hop_rx"), loci[r]) for r in range(ws))
        stride = 1
        rnd = 0
        while stride < ws:
            for idx in range(ws - stride):
                u, v = (idx + stride, idx) if is_rev else (idx, idx + stride)
                hops.append(_hop(u, v, rnd))
            stride <<= 1
            rnd += 1
        if monoid is not None:
            for r in range(ws):
                ivs = ((r, r + 1), (r + 1, ws)) if is_rev else ((0, r), (r, r + 1))
                folds.append(FoldVertex(loci[r], monoid, fstate, input_intervals=ivs))
    else:
        # Symmetric all-to-all / all_reduce / reduce_scatter / all_gather / online_softmax across ALL W participants
        sources = tuple((_occ(r, "hop_tx"), loci[r]) for r in range(ws))
        sinks = tuple((_occ(r, "hop_rx"), loci[r]) for r in range(ws))
        if ws <= 4 or ck in (CollectiveAlgebra.ALL_TO_ALL, CollectiveAlgebra.ALLTOALL, CollectiveAlgebra.ALL_TO_ALL_DISPATCH, CollectiveAlgebra.ALL_TO_ALL_COMBINE, CollectiveAlgebra.EP_DISPATCH, CollectiveAlgebra.EP_COMBINE):
            for u in range(ws):
                for v in range(ws):
                    if u != v:
                        hops.append(_hop(u, v, u))
        else:
            for u in range(ws):
                hops.append(_hop(u, (u + 1) % ws, u))
        if monoid is not None:
            for r in range(ws):
                folds.append(FoldVertex(loci[r], monoid, fstate))
    return RoutingHypergraph(sources=sources, sinks=sinks, hops=tuple(hops), fold_vertices=tuple(folds))


# ---------------------------------------------------------------------------
# Unified Joint Schedule Solvers (Checklist 01 L25-L29)
# ---------------------------------------------------------------------------


def _balanced_bounds(total: int, parts: int) -> tuple[tuple[int, int], ...]:
    """Partition ``[0, total)`` into ``min(total, parts)`` nonempty balanced contiguous intervals."""
    t = max(1, int(total))
    p = max(1, min(int(parts), t))
    base, rem = divmod(t, p)
    out: list[tuple[int, int]] = []
    cur = 0
    for i in range(p):
        sz = base + (1 if i < rem else 0)
        out.append((cur, cur + sz))
        cur += sz
    return tuple(out)


@dataclass(frozen=True)
class QuotientBlockPlan:
    """Canonical ``SyncGroup`` quotient ``q: Occ ->> G`` over 2D/ND tile grids or ragged fibers."""

    m_tiles: int
    n_tiles: int
    gm: int
    gn: int
    total_groups: int
    axis_mode: AxisKind
    group_tile_counts: tuple[int, ...]
    ragged_group_extents: tuple[int, ...] = ()

    @property
    def strip_axis(self) -> AxisKind:
        return AxisKind.COL if self.axis_mode == AxisKind.COL else (AxisKind.TWO_D if self.axis_mode == AxisKind.TWO_D else AxisKind.ROW)

    @property
    def axis(self) -> AxisKind:
        return self.axis_mode

    @property
    def row_groups(self) -> int:
        return int(self.gm)

    @property
    def col_groups(self) -> int:
        return int(self.gn)

    @property
    def group_count(self) -> int:
        return int(self.total_groups)

    @property
    def strip_count(self) -> int:
        return int(self.total_groups)

    @property
    def blocks(self) -> tuple[tuple[int, int, int, int], ...]:
        """Exact nonempty 2D quotient block bounds ``(r0, r1, c0, c1)`` covering ``[0, m_tiles) x [0, n_tiles)``."""
        if self.axis_mode == AxisKind.RAGGED and self.ragged_group_extents:
            out_r: list[tuple[int, int, int, int]] = []
            cur = 0
            for ext in self.ragged_group_extents:
                if ext > 0:
                    out_r.append((cur, cur + ext, 0, self.n_tiles))
                    cur += ext
            return tuple(out_r)
        r_bnds = _balanced_bounds(self.m_tiles, self.gm)
        c_bnds = _balanced_bounds(self.n_tiles, self.gn)
        return tuple((r0, r1, c0, c1) for r0, r1 in r_bnds for c0, c1 in c_bnds)

    def group_of_tile(self, tm: int, tn: int) -> int:
        if self.axis_mode == AxisKind.RAGGED and self.ragged_group_extents:
            idx = max(0, int(tm))
            acc = 0
            for gi, ext in enumerate(self.ragged_group_extents):
                if idx < acc + ext:
                    return gi
                acc += ext
            return max(0, len(self.ragged_group_extents) - 1)
        r_bnds = _balanced_bounds(self.m_tiles, self.gm)
        c_bnds = _balanced_bounds(self.n_tiles, self.gn)
        tm_c = max(0, min(self.m_tiles - 1, int(tm)))
        tn_c = max(0, min(self.n_tiles - 1, int(tn)))
        gi = next((i for i, (r0, r1) in enumerate(r_bnds) if r0 <= tm_c < r1), len(r_bnds) - 1)
        gj = next((j for j, (c0, c1) in enumerate(c_bnds) if c0 <= tn_c < c1), len(c_bnds) - 1)
        return gi * len(c_bnds) + gj


def solve_sync_group_quotient(
    m_tiles: int,
    n_tiles: int,
    *,
    target_groups: int = 1,
    prefer_axis: AxisKind = AxisKind.AUTO,
    ragged_group_extents: Sequence[int] | None = None,
) -> QuotientBlockPlan:
    """Solve general ``SyncGroup`` quotient ``q: Occ ->> G`` (2D blocks, col strips when m==1, ragged fibers)."""
    if ragged_group_extents is not None and len(ragged_group_extents) > 0:
        exts = tuple(max(0, int(e)) for e in ragged_group_extents)
        non_empty = tuple(e for e in exts if e > 0) or (1,)
        tot_t = sum(non_empty)
        return QuotientBlockPlan(
            m_tiles=tot_t,
            n_tiles=max(1, int(n_tiles)),
            gm=len(non_empty),
            gn=1,
            total_groups=len(non_empty),
            axis_mode=AxisKind.RAGGED,
            group_tile_counts=tuple(e * max(1, int(n_tiles)) for e in non_empty),
            ragged_group_extents=non_empty,
        )
    mt, nt = max(1, int(m_tiles)), max(1, int(n_tiles))
    g_req = max(1, min(int(target_groups), mt * nt))
    ax_mode: AxisKind
    if prefer_axis == AxisKind.COL or (prefer_axis == AxisKind.AUTO and mt == 1 and nt >= 2 and g_req >= 2):
        gm, gn, ax_mode = 1, min(g_req, nt), AxisKind.COL
    elif prefer_axis == AxisKind.ROW or (prefer_axis == AxisKind.AUTO and nt == 1 and mt >= 2 and g_req >= 2):
        gm, gn, ax_mode = min(g_req, mt), 1, AxisKind.ROW
    elif prefer_axis == AxisKind.TWO_D and mt >= 2 and nt >= 2 and g_req >= 4:
        best_2d: tuple[int, int, int] | None = None
        for cand_gm in range(2, min(mt, g_req) + 1):
            cand_gn = min(nt, max(2, g_req // cand_gm))
            if cand_gm * cand_gn > g_req and cand_gn > 2:
                cand_gn -= 1
            if cand_gm >= 2 and cand_gn >= 2 and cand_gm * cand_gn <= g_req:
                score = (cand_gm * cand_gn, -abs(cand_gm - cand_gn))
                if best_2d is None or (score[0], score[1]) > (best_2d[0], best_2d[1]):
                    best_2d = (score[0], score[1], cand_gm)
        if best_2d is not None:
            gm = best_2d[2]
            gn = min(nt, max(2, g_req // gm))
            ax_mode = AxisKind.TWO_D
        else:
            gm, gn, _ = solve_quotient_blocks_2d(mt, nt, target_groups=g_req, prefer_axis=AxisKind.TWO_D)
            ax_mode = AxisKind.COL if (gm == 1 and gn > 1) else (AxisKind.ROW if (gn == 1) else AxisKind.TWO_D)
    else:
        gm, gn, _ = solve_quotient_blocks_2d(
            mt, nt, target_groups=g_req, prefer_axis=AxisKind.TWO_D if prefer_axis == AxisKind.RAGGED else prefer_axis,
        )
        ax_mode = AxisKind.COL if (gm == 1 and gn > 1) else (AxisKind.ROW if (gn == 1) else AxisKind.TWO_D)
    r_bnds = _balanced_bounds(mt, gm)
    c_bnds = _balanced_bounds(nt, gn)
    eff_gm, eff_gn = len(r_bnds), len(c_bnds)
    ax_mode = AxisKind.COL if (eff_gm == 1 and eff_gn > 1) else (AxisKind.ROW if (eff_gn == 1) else AxisKind.TWO_D)
    counts = tuple((r1 - r0) * (c1 - c0) for r0, r1 in r_bnds for c0, c1 in c_bnds)
    return QuotientBlockPlan(
        m_tiles=mt, n_tiles=nt, gm=eff_gm, gn=eff_gn, total_groups=len(counts),
        axis_mode=ax_mode, group_tile_counts=counts,
    )


@dataclass(frozen=True)
class CtaTraversalSpec:
    """Solved lexicographic traversal ``sigma = rank(phi_cache, q, swizzle_2D_within_fiber, k_order)``.

    Replaces hardcoded ``swz_w = 8`` (SM120) and Ozaki-only ``gm * 4`` (AIR) with an
    L2/SLC-capacity-derived swizzle width strictly inside each quotient fiber ``q^{-1}(g)``,
    guaranteeing release group ``g = 0`` completes in ``1/|G|`` of total steps.
    """

    m_tiles: int
    n_tiles: int
    quotient_gm: int
    quotient_gn: int
    swizzle_width: int
    fission_epochs: int = 1
    fission_m_bounds: tuple[tuple[int, int], ...] = ()
    l2_working_set_bytes: int = 0
    quotient_m_extents: tuple[int, ...] = ()
    quotient_n_extents: tuple[int, ...] = ()

    @property
    def total_tiles(self) -> int:
        return max(1, self.m_tiles * self.n_tiles)

    def _epoch_bounds(self) -> tuple[tuple[int, int], ...]:
        if self.fission_m_bounds:
            cleaned = tuple((int(lo), int(hi)) for lo, hi in self.fission_m_bounds if int(hi) > int(lo))
            if cleaned:
                if cleaned[0][0] != 0 or cleaned[-1][1] != int(self.m_tiles):
                    raise ValueError(
                        f"CtaTraversalSpec fission_m_bounds {cleaned} must cover [0, {self.m_tiles}) exactly"
                    )
                for (_, h0), (l1, _) in zip(cleaned, cleaned[1:]):
                    if h0 != l1:
                        raise ValueError(f"CtaTraversalSpec fission_m_bounds {cleaned} has gap/overlap at {h0} != {l1}")
                return cleaned
        return _balanced_bounds(self.m_tiles, self.fission_epochs)

    def _fibers(self) -> tuple[tuple[int, int, int, int, int, int, int], ...]:
        """Single source of truth for nonempty fibers ``(ep_idx, gid, step_off, m_lo, fm, n_lo, fn)``.

        Shared identically by ``invert_sigma``, ``group_tile_count``, ``emit_cuda_invert_sigma``,
        and ``emit_air_invert_sigma`` so Python, CUDA, and AIR agree bit-for-bit on uneven bounds.
        """
        bounds = self._epoch_bounds()
        gm = max(1, int(self.quotient_gm))
        gn = max(1, int(self.quotient_gn))
        mt = max(1, int(self.m_tiles))
        nt = max(1, int(self.n_tiles))
        if self.quotient_n_extents:
            n_exts = tuple(int(e) for e in self.quotient_n_extents)
            if any(e <= 0 for e in n_exts) or sum(n_exts) != nt:
                raise ValueError(
                    f"CtaTraversalSpec quotient_n_extents {n_exts} must be positive and sum to n_tiles={nt}"
                )
            c_bnds_l: list[tuple[int, int]] = []
            c_cur = 0
            for e in n_exts:
                c_bnds_l.append((c_cur, c_cur + e))
                c_cur += e
            c_bnds = tuple(c_bnds_l)
        else:
            c_bnds = _balanced_bounds(nt, gn)
        m_exts = tuple(int(e) for e in self.quotient_m_extents) if self.quotient_m_extents else ()
        g_m_spans: tuple[tuple[int, int], ...] = ()
        if m_exts:
            if any(e <= 0 for e in m_exts):
                raise ValueError(f"CtaTraversalSpec quotient_m_extents {m_exts} must all be positive")
            if sum(m_exts) == mt:
                ms_l: list[tuple[int, int]] = []
                m_cur = 0
                for e in m_exts:
                    ms_l.append((m_cur, m_cur + e))
                    m_cur += e
                g_m_spans = tuple(ms_l)
        out: list[tuple[int, int, int, int, int, int, int]] = []
        off = 0
        gid = 0
        for ep_idx, (ep_lo, ep_hi) in enumerate(bounds):
            ep_m = ep_hi - ep_lo
            if ep_m <= 0:
                continue
            if m_exts:
                if g_m_spans:
                    r_local = tuple(
                        (max(r0, ep_lo) - ep_lo, min(r1, ep_hi) - ep_lo)
                        for r0, r1 in g_m_spans
                        if min(r1, ep_hi) > max(r0, ep_lo)
                    )
                elif sum(m_exts) == ep_m:
                    rl_l: list[tuple[int, int]] = []
                    r_cur = 0
                    for e in m_exts:
                        rl_l.append((r_cur, r_cur + e))
                        r_cur += e
                    r_local = tuple(rl_l)
                else:
                    raise ValueError(
                        f"CtaTraversalSpec quotient_m_extents {m_exts} sum={sum(m_exts)} "
                        f"matches neither m_tiles={mt} nor epoch height ep_m={ep_m}"
                    )
            else:
                r_local = _balanced_bounds(ep_m, gm)
            for rl0, rl1 in r_local:
                m_lo = ep_lo + rl0
                fm = rl1 - rl0
                for n_lo, n_hi in c_bnds:
                    fn = n_hi - n_lo
                    if fm > 0 and fn > 0:
                        out.append((ep_idx, gid, off, m_lo, fm, n_lo, fn))
                        off += fm * fn
                        gid += 1
        return tuple(out)

    @property
    def total_groups(self) -> int:
        return max(1, len(self._fibers()))

    def invert_sigma(self, step: int) -> tuple[int, int, int, int]:
        """Exact bijection ``step in [0, m_tiles * n_tiles) -> (fission_ep, group_id, tm, tn)``."""
        s = int(step)
        if s < 0 or s >= self.m_tiles * self.n_tiles:
            raise IndexError(f"step={s} out of range [0, {self.m_tiles * self.n_tiles})")
        for ep_idx, gid, off, m_lo, fm, n_lo, fn in self._fibers():
            f_cnt = fm * fn
            if off <= s < off + f_cnt:
                rem_s = s - off
                sw = max(1, min(self.swizzle_width, fn))
                blk_sz = fm * sw
                blk_id = rem_s // blk_sz
                blk_rem = rem_s % blk_sz
                first_n = blk_id * sw
                cur_w = min(sw, fn - first_n)
                tm = m_lo + (blk_rem // cur_w)
                tn = n_lo + first_n + (blk_rem % cur_w)
                return (ep_idx, gid, tm, tn)
        raise IndexError(f"step={s} failed to map within {self.m_tiles}x{self.n_tiles}")

    def group_tile_count(self, group_id: int) -> int:
        g_req = int(group_id)
        for _ep, gid, _off, _m_lo, fm, _n_lo, fn in self._fibers():
            if gid == g_req:
                return fm * fn
        return 0

    def emit_cuda_invert_sigma(
        self, *, bm: int, bn: int, lin_var: str = "lin_cta", step_expr: str | None = None,
    ) -> list[str]:
        """Emit exact CUDA index calculation lowering ``invert_sigma(step)`` bit-for-bit into silicon.

        Shares the exact ``_fibers()`` partition with Python ``invert_sigma`` and AIR
        ``emit_air_invert_sigma`` (including uneven ``fission_m_bounds`` and non-divisible quotients).
        """
        sw = max(1, int(self.swizzle_width))
        fibers = self._fibers()
        step_src = step_expr if step_expr is not None else "blockIdx.y * g_n + blockIdx.x"
        if len(fibers) <= 1 and not self.fission_m_bounds and not self.quotient_m_extents and not self.quotient_n_extents:
            return [
                f"    const int32_t {lin_var} = ({step_src}), swz_w = {sw}, grp_sz = g_m * swz_w, grp_id = {lin_var} / grp_sz, rem_cta = {lin_var} % grp_sz;",
                f"    const int32_t first_n = grp_id * swz_w, cur_w = min(swz_w, g_n - first_n), bm0 = (rem_cta / cur_w) * {bm}, bn0 = (first_n + (rem_cta % cur_w)) * {bn};",
                "    const int32_t sigma_ep = 0, sigma_q_grp = 0;",
            ]
        nf = len(fibers)
        ep_arr = ", ".join(str(f[0]) for f in fibers)
        gid_arr = ", ".join(str(f[1]) for f in fibers)
        off_arr = ", ".join(str(f[2]) for f in fibers)
        mlo_arr = ", ".join(str(f[3]) for f in fibers)
        fm_arr = ", ".join(str(f[4]) for f in fibers)
        nlo_arr = ", ".join(str(f[5]) for f in fibers)
        fn_arr = ", ".join(str(f[6]) for f in fibers)
        return [
            f"    const int32_t {lin_var} = ({step_src});",
            f"    constexpr int32_t _sf_ep[{nf}] = {{{ep_arr}}};",
            f"    constexpr int32_t _sf_gid[{nf}] = {{{gid_arr}}};",
            f"    constexpr int32_t _sf_off[{nf}] = {{{off_arr}}};",
            f"    constexpr int32_t _sf_mlo[{nf}] = {{{mlo_arr}}};",
            f"    constexpr int32_t _sf_fm[{nf}] = {{{fm_arr}}};",
            f"    constexpr int32_t _sf_nlo[{nf}] = {{{nlo_arr}}};",
            f"    constexpr int32_t _sf_fn[{nf}] = {{{fn_arr}}};",
            f"    int32_t sigma_rem = {lin_var}, sigma_m0 = _sf_mlo[0], sigma_fm = _sf_fm[0], sigma_n0 = _sf_nlo[0], sigma_fn = _sf_fn[0], sigma_ep = _sf_ep[0], sigma_q_grp = _sf_gid[0];",
            "    #pragma unroll",
            f"    for (int32_t _fi = 0; _fi < {nf}; ++_fi) {{",
            "        const int32_t _fc = _sf_fm[_fi] * _sf_fn[_fi];",
            f"        if ({lin_var} >= _sf_off[_fi] && {lin_var} < _sf_off[_fi] + _fc) {{",
            f"            sigma_rem = {lin_var} - _sf_off[_fi]; sigma_m0 = _sf_mlo[_fi]; sigma_fm = _sf_fm[_fi];",
            "            sigma_n0 = _sf_nlo[_fi]; sigma_fn = _sf_fn[_fi]; sigma_ep = _sf_ep[_fi]; sigma_q_grp = _sf_gid[_fi]; break;",
            "        }",
            "    }",
            f"    const int32_t swz_w = min({sw}, max(1, sigma_fn));",
            "    const int32_t grp_sz = max(1, sigma_fm) * swz_w, grp_id = sigma_rem / grp_sz, rem_cta = sigma_rem % grp_sz;",
            "    const int32_t first_n = grp_id * swz_w, cur_w = max(1, min(swz_w, sigma_fn - first_n));",
            f"    const int32_t bm0 = (sigma_m0 + (rem_cta / cur_w)) * {bm}, bn0 = (sigma_n0 + first_n + (rem_cta % cur_w)) * {bn};",
        ]

    def emit_air_invert_sigma(
        self,
        step_var: str,
        *,
        tm_out: str = "%gx",
        tn_out: str = "%gy",
        qgrp_out: str | None = None,
        pfx: str = "sw",
    ) -> str:
        """Emit branch-free LLVM/AIR64 IR lowering ``invert_sigma(step) -> (tm_out, tn_out[, qgrp_out])``.

        Bit-for-bit identical to ``CtaTraversalSpec.invert_sigma`` for ALL ``(m_tiles, n_tiles)``
        including uneven ``fission_m_bounds``, non-divisible quotient blocks, and tail swizzle strips.
        """
        sw = max(1, int(self.swizzle_width))
        fibers = [(gid, off, m_lo, fm, n_lo, fn) for _ep, gid, off, m_lo, fm, n_lo, fn in self._fibers()]
        lines: list[str] = []
        def _udiv(dst: str, src: str, c: int) -> str:
            if c > 0 and (c & (c - 1)) == 0:
                sh = c.bit_length() - 1
                return f"  {dst} = lshr i32 {src}, {sh}" if sh > 0 else f"  {dst} = add nuw i32 {src}, 0"
            return f"  {dst} = udiv i32 {src}, {c}"

        def _urem(dst: str, src: str, c: int) -> str:
            if c > 0 and (c & (c - 1)) == 0:
                return f"  {dst} = and i32 {src}, {c - 1}"
            return f"  {dst} = urem i32 {src}, {c}"

        def _mul(dst: str, src: str, c: int) -> str:
            if c > 0 and (c & (c - 1)) == 0:
                sh = c.bit_length() - 1
                return f"  {dst} = shl nuw i32 {src}, {sh}" if sh > 0 else f"  {dst} = add nuw i32 {src}, 0"
            return f"  {dst} = mul nuw i32 {src}, {c}"

        if len(fibers) == 1:
            gid, _off, m_lo, fm, n_lo, fn = fibers[0]
            eff_sw = max(1, min(sw, fn))
            full_blks = fn // eff_sw
            tail_w = fn - full_blks * eff_sw
            blk_sz = fm * eff_sw
            if eff_sw == 1:
                if fm == 1:
                    lines.append(f"  {tm_out} = add nuw i32 0, 0")
                    lines.append(f"  {tn_out} = add nuw i32 {step_var}, 0")
                elif fn == 1:
                    lines.append(f"  {tm_out} = add nuw i32 {step_var}, 0")
                    lines.append(f"  {tn_out} = add nuw i32 0, 0")
                else:
                    lines.append(_urem(tm_out, step_var, fm))
                    lines.append(_udiv(tn_out, step_var, fm))
            elif tail_w == 0:
                lines.append(_udiv(f"%{pfx}_b", step_var, blk_sz))
                lines.append(_urem(f"%{pfx}_r", step_var, blk_sz))
                lines.append(_udiv(tm_out, f"%{pfx}_r", eff_sw))
                lines.append(_urem(f"%{pfx}_ln", f"%{pfx}_r", eff_sw))
                lines.append(_mul(f"%{pfx}_bn", f"%{pfx}_b", eff_sw))
                lines.append(f"  {tn_out} = add nuw i32 %{pfx}_bn, %{pfx}_ln")
            else:
                full_tiles = full_blks * blk_sz
                lines.append(f"  %{pfx}_tl = icmp uge i32 {step_var}, {full_tiles}")
                lines.append(f"  %{pfx}_b = udiv i32 {step_var}, {blk_sz}")
                lines.append(f"  %{pfx}_r = urem i32 {step_var}, {blk_sz}")
                lines.append(f"  %{pfx}_mn = udiv i32 %{pfx}_r, {eff_sw}")
                lines.append(f"  %{pfx}_ln = urem i32 %{pfx}_r, {eff_sw}")
                lines.append(f"  %{pfx}_bn = mul nuw i32 %{pfx}_b, {eff_sw}")
                lines.append(f"  %{pfx}_nn = add nuw i32 %{pfx}_bn, %{pfx}_ln")
                lines.append(f"  %{pfx}_tr = sub i32 {step_var}, {full_tiles}")
                lines.append(f"  %{pfx}_trc = select i1 %{pfx}_tl, i32 %{pfx}_tr, i32 0")
                lines.append(f"  %{pfx}_mt = udiv i32 %{pfx}_trc, {tail_w}")
                lines.append(f"  %{pfx}_lnt = urem i32 %{pfx}_trc, {tail_w}")
                lines.append(f"  %{pfx}_nt = add nuw i32 {full_blks * eff_sw}, %{pfx}_lnt")
                lines.append(f"  {tm_out} = select i1 %{pfx}_tl, i32 %{pfx}_mt, i32 %{pfx}_mn")
                lines.append(f"  {tn_out} = select i1 %{pfx}_tl, i32 %{pfx}_nt, i32 %{pfx}_nn")
            if qgrp_out is not None:
                lines.append(f"  {qgrp_out} = add nuw i32 0, {gid}")
            return "\n".join(lines) + "\n"

        # Multi-fiber (quotient |G| > 1 or fission_epochs > 1): straight-line select chain over fibers
        cur_m, cur_n, cur_g = "0", "0", "0"
        for fi, (gid, foff, m_lo, fm, n_lo, fn) in enumerate(fibers):
            f_end = foff + fm * fn
            eff_sw = max(1, min(sw, fn))
            full_blks = fn // eff_sw
            tail_w = fn - full_blks * eff_sw
            blk_sz = fm * eff_sw
            lines.append(f"  %{pfx}_ge{fi} = icmp uge i32 {step_var}, {foff}")
            lines.append(f"  %{pfx}_lt{fi} = icmp ult i32 {step_var}, {f_end}")
            lines.append(f"  %{pfx}_in{fi} = and i1 %{pfx}_ge{fi}, %{pfx}_lt{fi}")
            lines.append(f"  %{pfx}_sr{fi} = sub i32 {step_var}, {foff}")
            lines.append(f"  %{pfx}_fr{fi} = select i1 %{pfx}_in{fi}, i32 %{pfx}_sr{fi}, i32 0")
            if tail_w == 0:
                lines.append(f"  %{pfx}_b{fi} = udiv i32 %{pfx}_fr{fi}, {blk_sz}")
                lines.append(f"  %{pfx}_r{fi} = urem i32 %{pfx}_fr{fi}, {blk_sz}")
                lines.append(f"  %{pfx}_lm{fi} = udiv i32 %{pfx}_r{fi}, {eff_sw}")
                lines.append(f"  %{pfx}_ln{fi} = urem i32 %{pfx}_r{fi}, {eff_sw}")
                lines.append(f"  %{pfx}_bn{fi} = mul nuw i32 %{pfx}_b{fi}, {eff_sw}")
                lines.append(f"  %{pfx}_an{fi} = add nuw i32 %{pfx}_bn{fi}, %{pfx}_ln{fi}")
            else:
                full_tiles = full_blks * blk_sz
                lines.append(f"  %{pfx}_tl{fi} = icmp uge i32 %{pfx}_fr{fi}, {full_tiles}")
                lines.append(f"  %{pfx}_b{fi} = udiv i32 %{pfx}_fr{fi}, {blk_sz}")
                lines.append(f"  %{pfx}_r{fi} = urem i32 %{pfx}_fr{fi}, {blk_sz}")
                lines.append(f"  %{pfx}_mn{fi} = udiv i32 %{pfx}_r{fi}, {eff_sw}")
                lines.append(f"  %{pfx}_ln{fi} = urem i32 %{pfx}_r{fi}, {eff_sw}")
                lines.append(f"  %{pfx}_bn{fi} = mul nuw i32 %{pfx}_b{fi}, {eff_sw}")
                lines.append(f"  %{pfx}_nn{fi} = add nuw i32 %{pfx}_bn{fi}, %{pfx}_ln{fi}")
                lines.append(f"  %{pfx}_tr{fi} = sub i32 %{pfx}_fr{fi}, {full_tiles}")
                lines.append(f"  %{pfx}_tc{fi} = select i1 %{pfx}_tl{fi}, i32 %{pfx}_tr{fi}, i32 0")
                lines.append(f"  %{pfx}_mt{fi} = udiv i32 %{pfx}_tc{fi}, {tail_w}")
                lines.append(f"  %{pfx}_ltm{fi} = urem i32 %{pfx}_tc{fi}, {tail_w}")
                lines.append(f"  %{pfx}_nt{fi} = add nuw i32 {full_blks * eff_sw}, %{pfx}_ltm{fi}")
                lines.append(f"  %{pfx}_lm{fi} = select i1 %{pfx}_tl{fi}, i32 %{pfx}_mt{fi}, i32 %{pfx}_mn{fi}")
                lines.append(f"  %{pfx}_an{fi} = select i1 %{pfx}_tl{fi}, i32 %{pfx}_nt{fi}, i32 %{pfx}_nn{fi}")
            lines.append(f"  %{pfx}_gm{fi} = add nuw i32 {m_lo}, %{pfx}_lm{fi}")
            lines.append(f"  %{pfx}_gn{fi} = add nuw i32 {n_lo}, %{pfx}_an{fi}")
            is_last = fi + 1 == len(fibers)
            nm_m = tm_out if is_last else f"%{pfx}_am{fi}"
            nm_n = tn_out if is_last else f"%{pfx}_ao{fi}"
            lines.append(f"  {nm_m} = select i1 %{pfx}_in{fi}, i32 %{pfx}_gm{fi}, i32 {cur_m}")
            lines.append(f"  {nm_n} = select i1 %{pfx}_in{fi}, i32 %{pfx}_gn{fi}, i32 {cur_n}")
            if qgrp_out is not None:
                nm_g = qgrp_out if is_last else f"%{pfx}_ag{fi}"
                lines.append(f"  {nm_g} = select i1 %{pfx}_in{fi}, i32 {gid}, i32 {cur_g}")
                cur_g = nm_g
            cur_m, cur_n = nm_m, nm_n
        return "\n".join(lines) + "\n"


def solve_cta_swizzle_traversal(
    m_tiles: int,
    n_tiles: int,
    *,
    bm: int = 64,
    bn: int = 64,
    k_dim: int = 1024,
    l2_bytes: int = 16 * 1024 * 1024,
    elem_bytes_a: float = 2.0,
    elem_bytes_b: float = 1.0,
    quotient_gm: int = 1,
    quotient_gn: int = 1,
    fission_epochs: int = 1,
    fission_m_bounds: Sequence[tuple[int, int]] = (),
    wave_tiles: int = 0,
    quotient_m_extents: Sequence[int] = (),
    quotient_n_extents: Sequence[int] = (),
) -> CtaTraversalSpec:
    """Solve L2/SLC-optimal CTA swizzle width strictly within each ``(fission_epoch, quotient_group)`` fiber."""
    mt, nt = max(1, int(m_tiles)), max(1, int(n_tiles))
    q_m_exts = tuple(int(e) for e in quotient_m_extents if int(e) > 0)
    q_n_exts = tuple(int(e) for e in quotient_n_extents if int(e) > 0)
    gm = len(q_m_exts) if q_m_exts else max(1, min(int(quotient_gm), mt))
    gn = len(q_n_exts) if q_n_exts else max(1, min(int(quotient_gn), nt))
    ep_n = max(1, min(int(fission_epochs), mt))
    fm = max(q_m_exts) if q_m_exts else max(1, (mt + ep_n * gm - 1) // (ep_n * gm))
    fn = max(q_n_exts) if q_n_exts else max(1, (nt + gn - 1) // gn)
    # Working-set footprint of one swizzle strip of width W along N:
    # A strip reads (fm * bm * K * bpe_a) once per W columns and (W * bn * K * bpe_b) for B;
    # solve W to keep 75% of L2/SLC resident for both A-row reuse and B-column reuse!
    b_col_bytes = max(1.0, float(bn) * float(max(1, k_dim)) * max(0.25, float(elem_bytes_b)))
    a_tile_bytes = max(1.0, float(bm) * float(max(1, k_dim)) * max(0.25, float(elem_bytes_a)))
    usable_l2 = max(65536.0, 0.75 * float(max(65536, int(l2_bytes))))
    # If a fiber has only 1 row or 1 column, or fits inside a single GPU wave, 2D swizzling gives zero reuse.
    if fm <= 1 or fn <= 1 or (wave_tiles > 0 and (fm * fn) <= int(wave_tiles)):
        sw_w = 1
    else:
        w_raw = int(math.sqrt(max(1.0, (usable_l2 / (a_tile_bytes + b_col_bytes)) * (float(fn) / max(1.0, float(fm))))))
        w_cap = max(1, min(fn, int(usable_l2 // max(1.0, b_col_bytes * 2.0)) or 1))
        # Prefer clean powers of 2 within [1, min(fn, 8, w_cap)] so wide-N grids saturate L2/SM waves without starving N-reuse
        target_w = max(1, min(8, fn, w_cap, max(1, w_raw)))
        sw_w = 1
        while (sw_w << 1) <= target_w:
            sw_w <<= 1
        if sw_w > fn:
            sw_w = fn
    ws_bytes = int(round(min(fm, 4) * a_tile_bytes + sw_w * b_col_bytes))
    return CtaTraversalSpec(
        m_tiles=mt, n_tiles=nt, quotient_gm=gm, quotient_gn=gn,
        swizzle_width=max(1, sw_w), fission_epochs=ep_n,
        fission_m_bounds=tuple((int(lo), int(hi)) for lo, hi in fission_m_bounds),
        l2_working_set_bytes=ws_bytes,
        quotient_m_extents=q_m_exts,
        quotient_n_extents=q_n_exts,
    )


@dataclass(frozen=True)
class FissionEpochSchedule:
    """Cache-bounded outer-fission epoch component ``phi_cache`` lowered directly into ``Traversal``."""

    enabled: bool
    num_epochs: int
    outer_extent: int
    slice_extents: tuple[int, ...]
    epoch_bounds: tuple[tuple[int, int], ...]
    working_set_bytes: int
    baseline_us: float
    pipelined_us: float
    speedup: float
    reason: str

    def phi_cache(self, outer_coord: int) -> int:
        c = max(0, int(outer_coord))
        for ep, (lo, hi) in enumerate(self.epoch_bounds):
            if lo <= c < hi:
                return ep
        return max(0, len(self.epoch_bounds) - 1)


def solve_fission_traversal_epochs(
    outer_extent: int,
    stages: Sequence[tuple[int, float, float]],
    *,
    cache_cap_bytes: int,
    cache_bw_gbs: float,
    dram_bw_gbs: float,
    launch_alpha_us: float,
    max_epochs: int = 4,
    backend_lowers_fission: bool = True,
    tile_m: int = 1,
) -> FissionEpochSchedule:
    """Solve cache-bounded outer-fission ``phi_cache`` epochs quantized to producer ``tile_m`` height."""
    ext = max(0, int(outer_extent))
    tm = max(1, int(tile_m))
    n_tiles = max(1, (ext + tm - 1) // tm) if ext > 0 else 0
    max_ws = max((int(wb) for wb, _, _ in stages), default=0)
    base_us = sum(float(c) + float(a) for _, c, a in stages)
    if ext < 2 or n_tiles < 2 or not stages or cache_cap_bytes <= 0 or not backend_lowers_fission:
        reason = (
            "backend_fission_disabled" if not backend_lowers_fission
            else ("outer_extent_lt_2" if ext < 2 else ("outer_tiles_lt_2" if n_tiles < 2 else "no_fission_stages"))
        )
        bnds = ((0, ext),) if ext > 0 else ()
        return FissionEpochSchedule(False, 1, ext, (ext,) if ext > 0 else (), bnds, max_ws, round(base_us, 4), round(base_us, 4), 1.0, reason)
    if max_ws > int(0.85 * float(cache_cap_bytes)):
        return FissionEpochSchedule(False, 1, ext, (ext,), ((0, ext),), max_ws, round(base_us, 4), round(base_us, 4), 1.0, "working_set_exceeds_onchip_cache")
    eff_cache_bw = max(float(dram_bw_gbs), float(cache_bw_gbs), 1.0)
    eff_dram_bw = max(1.0, float(dram_bw_gbs))
    best_slices: tuple[int, ...] = (ext,)
    best_bnds: tuple[tuple[int, int], ...] = ((0, ext),)
    best_m, best_pipe = 1, base_us
    for m in range(2, min(n_tiles, max(2, int(max_epochs))) + 1):
        tile_bnds = _balanced_bounds(n_tiles, m)
        row_bnds = tuple((t0 * tm, min(ext, t1 * tm)) for t0, t1 in tile_bnds)
        slices = tuple(r1 - r0 for r0, r1 in row_bnds)
        if len(slices) != m or any(sz <= 0 for sz in slices):
            continue
        comp_free = 0.0
        async_done = [0.0] * m
        for w_b, c_us, a_us in stages:
            t_wd = float(w_b) / (eff_dram_bw * 1e3) if w_b > 0 else 0.0
            t_wc = float(w_b) / (eff_cache_bw * 1e3) if w_b > 0 else 0.0
            t_act = max(0.0, float(c_us) - t_wd)
            t_as = float(a_us) * (0.5 + 0.5 / float(m))
            next_done = [0.0] * m
            for s in range(m):
                t_c = (t_wd if s == 0 else t_wc) + t_act * (float(slices[s]) / float(ext)) + (float(launch_alpha_us) if s > 0 else 0.0)
                end_c = max(comp_free, async_done[s]) + t_c
                comp_free = end_c
                next_done[s] = end_c + t_as
            async_done = next_done
        tot_pipe = max(comp_free, max(async_done))
        if tot_pipe < best_pipe - 1e-3:
            best_m, best_pipe, best_slices, best_bnds = m, tot_pipe, slices, row_bnds
    enabled = best_m >= 2 and best_pipe < base_us - 1e-3
    sp = round(base_us / max(best_pipe, 1e-6), 4) if enabled else 1.0
    return FissionEpochSchedule(
        enabled=enabled, num_epochs=best_m, outer_extent=ext, slice_extents=best_slices,
        epoch_bounds=best_bnds, working_set_bytes=max_ws,
        baseline_us=round(base_us, 4), pipelined_us=round(best_pipe, 4), speedup=sp,
        reason="cache_resident_pipeline_overlap" if enabled else "no_net_latency_gain",
    )


@dataclass(frozen=True)
class SteinerRoutingSolution:
    """Topology-solved ``RoutingHypergraph`` over an arbitrary directed link graph."""

    hypergraph: RoutingHypergraph
    strategy: str  # "direct_clique" | "ring" | "butterfly" | "subgroup_tree" | "relay_switch" | "c2_interval_tree" | "steiner_arborescence"
    est_comm_us: float
    relay_loci: tuple[Locus, ...] = ()
    hop_depth: int = 1


def solve_steiner_placement_and_routing(
    participants: Sequence[Locus],
    links: Sequence[tuple[Locus, Locus, float, float, str]],
    *,
    demand_mode: CollectiveAlgebra = CollectiveAlgebra.ALL_REDUCE,
    payload_bytes: int = 4096,
    wire_codec: CodecExpr = ATOM_WIRE_BF16,
    wire_layout: LayoutMorphism | None = None,
    monoid: MonoidSpecLaw[Any] | None = None,
    frame: AlgebraicFrame = IDENTITY_FRAME,
    root_rank: int | None = None,
    src_rank: int = 0,
    dst_rank: int = 1,
    scan_direction: str = "forward",
    relay_candidates: Sequence[Locus] = (),
    port_name: str = "steiner_tx",
) -> SteinerRoutingSolution:
    """Solve minimum-makespan Steiner placement & routing over ANY arbitrary directed link graph.

    ``links`` entries are ``(src_locus, dst_locus, bw_gbs, latency_us, link_id)``.
    Works for arbitrary non-power-of-two participant counts (W=2,3,5,6,7,12,...),
    disconnected-clique relay topologies, heterogeneous subgroup trees, and exact
    contiguous-interval ``C2`` scan trees.
    """
    loci = tuple(participants) if participants else (Locus(0, 0),)
    ws = len(loci)
    lay = wire_layout or LayoutMorphism((1,), (1,), 2)
    fstate = TileFiberState(frame=frame, codec=wire_codec, layout=lay)
    dm = CollectiveAlgebra(demand_mode)
    pb = max(1, int(payload_bytes))

    def _occ(r: int, phase: OccPhase) -> Occ:
        return ((0, port_name, (r,)), 0, phase)

    # Build directed adjacency with (dst, bw_gbs, lat_us, link_id)
    adj: dict[Locus, list[tuple[Locus, float, float, str]]] = {}
    direct_edge: dict[tuple[Locus, Locus], tuple[float, float, str]] = {}
    for u, v, bw, lat, lid in links:
        ebw = max(1e-3, float(bw))
        elat = max(0.0, float(lat))
        adj.setdefault(u, []).append((v, ebw, elat, str(lid)))
        prev = direct_edge.get((u, v))
        if prev is None or (ebw > prev[0]) or (ebw == prev[0] and elat < prev[1]):
            direct_edge[(u, v)] = (ebw, elat, str(lid))

    def _shortest_path(u: Locus, v: Locus) -> tuple[list[tuple[Locus, Locus, float, float, str]], float]:
        if u == v:
            return [], 0.0
        # Dijkstra minimizing transfer time = lat_us + pb / (bw_gbs * 1e3)
        import heapq as _hq
        pq: list[tuple[float, int, Locus]] = [(0.0, 0, u)]
        best_cost: dict[Locus, float] = {u: 0.0}
        parent: dict[Locus, tuple[Locus, float, float, str]] = {}
        tie = 0
        while pq:
            c_cur, _, cur = _hq.heappop(pq)
            if cur == v:
                break
            if c_cur > best_cost.get(cur, math.inf) + 1e-12:
                continue
            for nxt, bw, lat, lid in adj.get(cur, ()):
                ec = lat + float(pb) / (bw * 1e3)
                nc = c_cur + ec
                if nc < best_cost.get(nxt, math.inf) - 1e-12:
                    best_cost[nxt] = nc
                    parent[nxt] = (cur, bw, lat, lid)
                    tie += 1
                    _hq.heappush(pq, (nc, tie, nxt))
        if v not in parent:
            raise TileMorphismError(f"Unreachable fabric route from {u} to {v}: no path in provided fabric links")
        path: list[tuple[Locus, Locus, float, float, str]] = []
        cur = v
        while cur != u:
            pu, bw, lat, lid = parent[cur]
            path.append((pu, cur, bw, lat, lid))
            cur = pu
        path.reverse()
        return path, best_cost[v]

    def _mk_hops_for_pair(u: Locus, v: Locus, vc: int = 0) -> tuple[list[Hop], float, set[Locus]]:
        path, cost = _shortest_path(u, v)
        out_h: list[Hop] = []
        relays: set[Locus] = set()
        for pu, pv, _bw, _lat, lid in path:
            out_h.append(Hop(src=pu, dst=pv, link_id=lid, wire_codec=wire_codec, wire_layout=lay, vc_id=vc & 0xFF, completion_scope=VisibilityScope.FABRIC))
            if pu != u and pu != v:
                relays.add(pu)
            if pv != u and pv != v:
                relays.add(pv)
        return out_h, cost, relays

    if ws <= 1:
        rhg0 = RoutingHypergraph(((_occ(0, "hop_tx"), loci[0]),), ((_occ(0, "hop_rx"), loci[0]),), (), ())
        return SteinerRoutingSolution(rhg0, "direct_clique", 0.0, (), 0)

    def _sort_loci(ls: Sequence[Locus] | set[Locus] | frozenset[Locus]) -> tuple[Locus, ...]:
        return tuple(sorted(ls, key=lambda l: (l.node_id, l.device_id, l.engine, str(l.space))))

    # 1. Point-to-point
    if dm == CollectiveAlgebra.P2P:
        sr, dr = int(src_rank) % ws, int(dst_rank) % ws
        hs, cost, rls = _mk_hops_for_pair(loci[sr], loci[dr], 0)
        rhg = RoutingHypergraph(((_occ(sr, "hop_tx"), loci[sr]),), ((_occ(dr, "hop_rx"), loci[dr]),), tuple(hs), ())
        return SteinerRoutingSolution(rhg, "relay_switch" if rls else "direct_clique", round(cost, 4), _sort_loci(rls), len(hs))

    # 2. C2 interval scan tree for ARBITRARY W >= 2 (non-power-of-two exact contiguous intervals!)
    if dm in (CollectiveAlgebra.AFFINE_SCAN, CollectiveAlgebra.C2_AFFINE_SCAN, CollectiveAlgebra.AFFINE_SCAN_FWD, CollectiveAlgebra.AFFINE_SCAN_REV, CollectiveAlgebra.MATRIX_SCAN, CollectiveAlgebra.C2_MATRIX_SCAN, CollectiveAlgebra.PREFIX_SCAN, CollectiveAlgebra.SUFFIX_SCAN):
        is_rev = dm.is_reverse(ScanDirection(scan_direction))
        sources = tuple((_occ(r, "hop_tx"), loci[r]) for r in range(ws))
        sinks = tuple((_occ(r, "hop_rx"), loci[r]) for r in range(ws))
        all_hops: list[Hop] = []
        all_relays: set[Locus] = set()
        total_us = 0.0
        # Exact contiguous-interval doubling tree working for ANY W (including W=3,5,6,7,12!):
        # Track each rank's current owned contiguous interval [lo_r, hi_r).
        # At round k (stride = 2^k), rank v merges with u = v - stride (fwd) or v + stride (rev),
        # preserving exact interval contiguity (lo_u, hi_u) + (lo_v, hi_v) with hi_u == lo_v!
        intervals: list[tuple[int, int]] = [(r, r + 1) for r in range(ws)]
        folds_c2: list[FoldVertex] = []
        stride = 1
        rnd = 0
        while stride < ws:
            rnd_max_us = 0.0
            next_ivs = list(intervals)
            for idx in range(ws - stride):
                u_i, v_i = (idx + stride, idx) if is_rev else (idx, idx + stride)
                hs, c_uv, rls = _mk_hops_for_pair(loci[u_i], loci[v_i], rnd)
                all_hops.extend(hs)
                all_relays.update(rls)
                rnd_max_us = max(rnd_max_us, c_uv)
                iv_u, iv_v = intervals[u_i], intervals[v_i]
                if is_rev:
                    # v owns [v, ...), u owns [..., hi_u); clip u's interval to start at iv_v[1] for exact adjacency!
                    adj_iv = (iv_v[1], iv_u[1])
                    if adj_iv[0] < adj_iv[1]:
                        if monoid is not None:
                            folds_c2.append(FoldVertex(loci[v_i], monoid, fstate, input_intervals=(iv_v, adj_iv)))
                        next_ivs[v_i] = (iv_v[0], adj_iv[1])
                else:
                    # u owns [lo_u, ...), v owns [..., v+1); clip u's interval to end at iv_v[0] for exact adjacency!
                    adj_iv = (iv_u[0], iv_v[0])
                    if adj_iv[0] < adj_iv[1]:
                        if monoid is not None:
                            folds_c2.append(FoldVertex(loci[v_i], monoid, fstate, input_intervals=(adj_iv, iv_v)))
                        next_ivs[v_i] = (adj_iv[0], iv_v[1])
            intervals = next_ivs
            total_us += rnd_max_us
            stride <<= 1
            rnd += 1
        rhg = RoutingHypergraph(sources=sources, sinks=sinks, hops=tuple(all_hops), fold_vertices=tuple(folds_c2))
        return SteinerRoutingSolution(rhg, "c2_interval_tree", round(total_us, 4), _sort_loci(all_relays), max(1, rnd))

    # 3. Single-source broadcast or rooted reduction -> minimum-cost Steiner arborescence over link graph
    if dm == CollectiveAlgebra.BROADCAST or (dm in (CollectiveAlgebra.ALL_REDUCE, CollectiveAlgebra.ALLREDUCE, CollectiveAlgebra.ROOTED_REDUCE) and root_rank is not None):
        rr = int(root_rank or 0) % ws
        is_bcast = (dm == CollectiveAlgebra.BROADCAST)
        # Prim-like Steiner arborescence over participant + relay graph rooted at loci[rr]
        reached: set[Locus] = {loci[rr]}
        remaining: set[Locus] = {loci[r] for r in range(ws) if r != rr}
        arb_hops: list[Hop] = []
        relays_used: set[Locus] = set()
        max_branch_us = 0.0
        dist_from_root: dict[Locus, float] = {loci[rr]: 0.0}
        vc = 0
        while remaining:
            best_choice: tuple[float, Locus, Locus, list[Hop], set[Locus]] | None = None
            for t in _sort_loci(remaining):
                for s in _sort_loci(reached):
                    try:
                        hs, c_st, rls = _mk_hops_for_pair(s, t, vc) if is_bcast else _mk_hops_for_pair(t, s, vc)
                    except TileMorphismError:
                        continue
                    tot_c = dist_from_root.get(s, 0.0) + c_st
                    if best_choice is None or tot_c < best_choice[0] - 1e-12:
                        best_choice = (tot_c, s, t, hs, rls)
            if best_choice is None:
                raise TileMorphismError(
                    f"Unreachable participant(s) {_sort_loci(remaining)} from reached {_sort_loci(reached)} in {dm!r}"
                )
            tot_c, _s, t, hs, rls = best_choice
            arb_hops.extend(hs)
            relays_used.update(rls)
            dist_from_root[t] = tot_c
            max_branch_us = max(max_branch_us, tot_c)
            reached.add(t)
            remaining.remove(t)
            vc += 1
        if is_bcast:
            rhg = RoutingHypergraph(((_occ(rr, "hop_tx"), loci[rr]),), tuple((_occ(r, "hop_rx"), loci[r]) for r in range(ws)), tuple(arb_hops), ())
        else:
            fvs = (FoldVertex(loci[rr], monoid, fstate),) if monoid is not None else ()
            rhg = RoutingHypergraph(tuple((_occ(r, "hop_tx"), loci[r]) for r in range(ws)), ((_occ(rr, "hop_rx"), loci[rr]),), tuple(arb_hops), fvs)
        strat = "relay_switch" if relays_used else "steiner_arborescence"
        return SteinerRoutingSolution(rhg, strat, round(max_branch_us, 4), _sort_loci(relays_used), max(1, len(arb_hops)))

    # 4. General symmetric collectives (all_reduce, reduce_scatter, all_gather, all_to_all, online_softmax):
    # Price & compare: (a) direct clique, (b) ring, (c) heterogeneous subgroup tree, (d) relay switch star!
    sources = tuple((_occ(r, "hop_tx"), loci[r]) for r in range(ws))
    sinks = tuple((_occ(r, "hop_rx"), loci[r]) for r in range(ws))
    fvs_all = tuple(FoldVertex(loci[r], monoid, fstate) for r in range(ws)) if monoid is not None else ()
    cands: list[SteinerRoutingSolution] = []

    # Candidate A: Direct clique (1-hop when all pairs have direct edges, else shortest-path mesh)
    if ws <= 6 or dm in (CollectiveAlgebra.ALL_TO_ALL, CollectiveAlgebra.ALLTOALL):
        cl_hops: list[Hop] = []
        cl_relays: set[Locus] = set()
        cl_max = 0.0
        cl_ok = True
        for u_c in range(ws):
            u_sum = 0.0
            for v_c in range(ws):
                if u_c == v_c:
                    continue
                try:
                    hs, c_uv, rls = _mk_hops_for_pair(loci[u_c], loci[v_c], u_c)
                except TileMorphismError:
                    cl_ok = False
                    break
                cl_hops.extend(hs)
                cl_relays.update(rls)
                u_sum += c_uv / float(ws) if dm in (CollectiveAlgebra.REDUCE_SCATTER, CollectiveAlgebra.ALL_TO_ALL, CollectiveAlgebra.ALLTOALL) else c_uv
            if not cl_ok:
                break
            cl_max = max(cl_max, u_sum)
        if cl_ok:
            cands.append(SteinerRoutingSolution(
                RoutingHypergraph(sources, sinks, tuple(cl_hops), fvs_all),
                "relay_switch" if cl_relays else "direct_clique",
                round(cl_max, 4), _sort_loci(cl_relays), 1 if not cl_relays else 2,
            ))

    # Candidate B: Ring (exact W-1 steps of pb/W for all_reduce / reduce_scatter / all_gather)
    if dm not in (CollectiveAlgebra.ALL_TO_ALL, CollectiveAlgebra.ALLTOALL):
        ring_hops: list[Hop] = []
        ring_relays: set[Locus] = set()
        ring_step_max = 0.0
        ring_ok = True
        for u_r in range(ws):
            v_r = (u_r + 1) % ws
            try:
                hs, c_uv, rls = _mk_hops_for_pair(loci[u_r], loci[v_r], u_r)
            except TileMorphismError:
                ring_ok = False
                break
            ring_hops.extend(hs)
            ring_relays.update(rls)
            ring_step_max = max(ring_step_max, c_uv)
        if ring_ok:
            ring_steps = (2 * (ws - 1)) if dm in (CollectiveAlgebra.ALL_REDUCE, CollectiveAlgebra.ALLREDUCE, CollectiveAlgebra.ONLINE_SOFTMAX) else (ws - 1)
            ring_cost = ring_steps * (ring_step_max / float(ws))
            cands.append(SteinerRoutingSolution(
                RoutingHypergraph(sources, sinks, tuple(ring_hops), fvs_all),
                "ring", round(ring_cost, 4), _sort_loci(ring_relays), ws - 1,
            ))

    # Candidate C: Heterogeneous subgroup tree (group fast intra-island ranks first, then cross-island exchange)
    if ws >= 4 and dm in (CollectiveAlgebra.ALL_REDUCE, CollectiveAlgebra.ALLREDUCE, CollectiveAlgebra.REDUCE_SCATTER, CollectiveAlgebra.ALL_GATHER):
        # Partition into fast intra-group clusters by grouping ranks sharing top-half link bandwidths
        bw_vals = sorted(bw for (_u, _v), (bw, _lat, _lid) in direct_edge.items() if _u in loci and _v in loci)
        med_bw = bw_vals[len(bw_vals) // 2] if bw_vals else 10.0
        visited_r: set[int] = set()
        groups_r: list[list[int]] = []
        for r in range(ws):
            if r in visited_r:
                continue
            comp = [r]
            visited_r.add(r)
            q_r = [r]
            while q_r:
                cur_r = q_r.pop()
                for nxt_r in range(ws):
                    if nxt_r not in visited_r:
                        e_f = direct_edge.get((loci[cur_r], loci[nxt_r]))
                        if e_f is not None and e_f[0] >= med_bw * 1.25:
                            visited_r.add(nxt_r)
                            comp.append(nxt_r)
                            q_r.append(nxt_r)
            groups_r.append(sorted(comp))
        if 2 <= len(groups_r) < ws:
            sg_hops: list[Hop] = []
            sg_relays: set[Locus] = set()
            intra_us = 0.0
            leaders: list[int] = []
            sg_ok = True
            for gi, grp in enumerate(groups_r):
                ldr = grp[0]
                leaders.append(ldr)
                for m_r in grp[1:]:
                    try:
                        hs1, c1, r1 = _mk_hops_for_pair(loci[m_r], loci[ldr], gi)
                        hs2, c2, r2 = _mk_hops_for_pair(loci[ldr], loci[m_r], gi + 16)
                    except TileMorphismError:
                        sg_ok = False
                        break
                    sg_hops.extend(hs1)
                    if dm in (CollectiveAlgebra.ALL_REDUCE, CollectiveAlgebra.ALLREDUCE, CollectiveAlgebra.ALL_GATHER):
                        sg_hops.extend(hs2)
                    sg_relays.update(r1 | r2)
                    intra_us = max(intra_us, c1 + (c2 if dm in (CollectiveAlgebra.ALL_REDUCE, CollectiveAlgebra.ALLREDUCE, CollectiveAlgebra.ALL_GATHER) else 0.0))
                if not sg_ok:
                    break
            inter_us = 0.0
            if sg_ok:
                for i_l, u_l in enumerate(leaders):
                    v_l = leaders[(i_l + 1) % len(leaders)]
                    try:
                        hs_l, c_l, r_l = _mk_hops_for_pair(loci[u_l], loci[v_l], 32 + i_l)
                    except TileMorphismError:
                        sg_ok = False
                        break
                    sg_hops.extend(hs_l)
                    sg_relays.update(r_l)
                    inter_us = max(inter_us, c_l * float(len(leaders) - 1) / float(max(1, len(leaders))))
            if sg_ok:
                cands.append(SteinerRoutingSolution(
                    RoutingHypergraph(sources, sinks, tuple(sg_hops), fvs_all),
                    "subgroup_tree", round(intra_us + inter_us, 4), _sort_loci(sg_relays), 3,
                ))

    # Candidate D: Explicit relay-switch star (when relay_candidates or non-participant high-degree hub exists)
    all_rel_cands = tuple(dict.fromkeys([*relay_candidates, *(l for l in adj if l not in loci)]))
    for hub in all_rel_cands:
        sw_hops: list[Hop] = []
        in_us = 0.0
        out_us = 0.0
        hub_ok = True
        for r in range(ws):
            try:
                hs_in, c_in, _ = _mk_hops_for_pair(loci[r], hub, r)
                hs_out, c_out, _ = _mk_hops_for_pair(hub, loci[r], ws + r)
            except TileMorphismError:
                hub_ok = False
                break
            sw_hops.extend(hs_in)
            sw_hops.extend(hs_out)
            in_us = max(in_us, c_in)
            out_us = max(out_us, c_out)
        if not hub_ok:
            continue
        fvs_hub = ((FoldVertex(hub, monoid, fstate),) + fvs_all) if monoid is not None else ()
        cands.append(SteinerRoutingSolution(
            RoutingHypergraph(sources, sinks, tuple(sw_hops), fvs_hub),
            "relay_switch", round(in_us + out_us, 4), (hub,), 2,
        ))

    if not cands:
        raise TileMorphismError(f"Unreachable participants: no valid Steiner routing candidate found for demand_mode={demand_mode!r} over {ws} participants")
    return min(cands, key=lambda s: (s.est_comm_us, s.hop_depth))


@dataclass(frozen=True)
class QuotientMakespanResult:
    """Resource-constrained quotient-epoch critical-path makespan (replaces additive stage sums)."""

    makespan_us: float
    additive_sum_us: float
    overlapped_us: float
    engine_finish_us: tuple[tuple[str, float], ...]
    op_start_end_us: tuple[tuple[str, float, float], ...]


def price_quotient_epoch_makespan(
    op_specs: Sequence[tuple[str, str, float, int, tuple[str, ...]]],
    *,
    quotient_overlap_pairs: Mapping[str, tuple[str, int]] = {},
    op_utilizations: Mapping[str, float] = {},
) -> QuotientMakespanResult:
    """Compute exact resource-constrained makespan over ``(op_id, engine_id, dur_us, n_groups, dep_op_ids)``.

    Physical engines share total capacity ``1.0``: concurrent streams on the same engine overlap
    only while their summed utilization ``<= 1.0`` (default ``1.0`` serializes full-engine work,
    while distinct physical engines such as ``apple_nax`` and ``dma_nhi`` overlap freely).
    When consumer ``dst`` is quotient-pipelined with producer ``src`` over ``G = max(1, n_groups)``
    release groups (``quotient_overlap_pairs[dst] = (src, G)``), ``dst`` starts as soon as
    group ``g = 0`` of ``src`` releases (at ``t_start(src) + dur(src) / G``) and cannot finish
    before ``t_end(src) + dur(dst) / G``.
    """
    eng_intervals: dict[str, list[tuple[float, float, float]]] = {}
    eng_finish: dict[str, float] = {}
    op_start: dict[str, float] = {}
    op_end: dict[str, float] = {}
    additive = 0.0

    def _earliest_fit(eng: str, earliest_t: float, dur: float, util: float, min_end: float = 0.0) -> float:
        ivs = eng_intervals.get(eng)
        if not ivs or (dur <= 0.0 and min_end <= earliest_t):
            return earliest_t
        u = min(1.0, max(0.01, float(util)))
        t = earliest_t
        while True:
            end_t = max(t + dur, min_end)
            if end_t <= t + 1e-12:
                return t
            overlap_end: float | None = None
            pts = sorted({t} | {st for st, en, _ in ivs if t < st < end_t} | {en for st, en, _ in ivs if t < en < end_t})
            for p in pts:
                active = [en for st, en, _uv in ivs if st <= p + 1e-12 and en > p + 1e-12]
                used = sum(uv for st, en, uv in ivs if st <= p + 1e-12 and en > p + 1e-12)
                if used + u > 1.0 + 1e-9 and active:
                    overlap_end = min(active)
                    break
            if overlap_end is None:
                return t
            t = max(t + 1e-6, overlap_end)

    for oid, eng, dur_raw, _ng, deps in op_specs:
        dur = max(0.0, float(dur_raw))
        util = min(1.0, max(0.01, float(op_utilizations.get(oid, 1.0))))
        additive += dur
        ready = 0.0
        q_pair = quotient_overlap_pairs.get(oid)
        q_src, q_g = (q_pair[0], max(1, int(q_pair[1]))) if q_pair is not None else ("", 1)
        min_end = 0.0
        for d in deps:
            if d not in op_end:
                continue
            if d == q_src and q_g > 1:
                src_dur = max(0.0, op_end[d] - op_start[d])
                g0_release = op_start[d] + src_dur / float(q_g)
                ready = max(ready, g0_release)
                min_end = max(min_end, op_end[d] + dur / float(q_g))
            else:
                ready = max(ready, op_end[d])
        t_st = _earliest_fit(eng, ready, dur, util, min_end=min_end)
        t_en = max(t_st + dur, min_end)
        op_start[oid] = t_st
        op_end[oid] = t_en
        eng_intervals.setdefault(eng, []).append((t_st, t_en, util))
        eng_finish[eng] = max(eng_finish.get(eng, 0.0), t_en)
    mk = max(op_end.values(), default=0.0)
    return QuotientMakespanResult(
        makespan_us=round(mk, 4),
        additive_sum_us=round(additive, 4),
        overlapped_us=round(max(0.0, additive - mk), 4),
        engine_finish_us=tuple(sorted((e, round(t, 4)) for e, t in eng_finish.items())),
        op_start_end_us=tuple((oid, round(op_start[oid], 4), round(op_end[oid], 4)) for oid, *_ in op_specs),
    )


# ---------------------------------------------------------------------------
# Generic Quantized Wire IR & Dual-Microbatch Overlap Planning
# ---------------------------------------------------------------------------


class WireFormat(StrEnum):
    """Canonical activation/inter-CTA wire quantization and storage layouts."""

    ROW_I8_F32 = "row_i8_f32"
    BLK64_I8_UE8M0 = "blk64_i8_ue8m0"
    BLK32_MXFP8_UE8M0 = "blk32_mxfp8_ue8m0"
    BLK16_NVFP4 = "blk16_nvfp4"
    FP16 = "fp16"
    BF16 = "bf16"
    FP32 = "fp32"
    INT8_RAW = "int8_raw"

    @property
    def block_size(self) -> int:
        if self == WireFormat.BLK64_I8_UE8M0:
            return 64
        if self == WireFormat.BLK32_MXFP8_UE8M0:
            return 32
        if self == WireFormat.BLK16_NVFP4:
            return 16
        if self == WireFormat.ROW_I8_F32:
            return 0
        return 1

    @property
    def scale_dtype(self) -> str:
        if self in (WireFormat.BLK64_I8_UE8M0, WireFormat.BLK32_MXFP8_UE8M0):
            return "ue8m0"
        if self == WireFormat.BLK16_NVFP4:
            return "fp8_e4m3"
        if self == WireFormat.ROW_I8_F32:
            return "fp32"
        return "none"

    @property
    def is_cta_local_quant(self) -> bool:
        return self in (
            WireFormat.BLK64_I8_UE8M0,
            WireFormat.BLK32_MXFP8_UE8M0,
            WireFormat.BLK16_NVFP4,
        )

    @property
    def requires_row_amax_reduction(self) -> bool:
        return self == WireFormat.ROW_I8_F32

    def data_bytes_per_row(self, cols: int) -> int:
        c = max(0, int(cols))
        if self == WireFormat.BLK16_NVFP4:
            return (c + 1) // 2
        if self in (WireFormat.FP16, WireFormat.BF16):
            return c * 2
        if self == WireFormat.FP32:
            return c * 4
        return c

    def scale_bytes_per_row(self, cols: int) -> int:
        c = max(0, int(cols))
        if c == 0:
            return 0
        if self == WireFormat.ROW_I8_F32:
            return 4
        if self == WireFormat.BLK64_I8_UE8M0:
            return (c + 63) // 64
        if self == WireFormat.BLK32_MXFP8_UE8M0:
            return (c + 31) // 32
        if self == WireFormat.BLK16_NVFP4:
            return (c + 15) // 16
        return 0

    def row_bytes(self, cols: int) -> int:
        return self.data_bytes_per_row(cols) + self.scale_bytes_per_row(cols)

    def tensor_bytes(self, rows: int, cols: int) -> int:
        return max(0, int(rows)) * self.row_bytes(cols)


@dataclass(frozen=True)
class BlockScaleWire:
    """Typed inter-CTA wire edge carrying quantized payload and block/row scale metadata."""

    wire_id: str
    wire_format: WireFormat
    rows: int
    cols: int
    block_size: int | None = None
    scale_dtype: str | None = None
    codec: CodecExpr | None = None

    def __post_init__(self) -> None:
        if not self.wire_id:
            raise TileMorphismError("BlockScaleWire requires non-empty wire_id")
        fmt = WireFormat(self.wire_format)
        object.__setattr__(self, "wire_format", fmt)
        r, c = int(self.rows), int(self.cols)
        if r < 1 or c < 1:
            raise TileMorphismError(f"BlockScaleWire {self.wire_id!r} requires positive (rows, cols), got {(r, c)}")
        object.__setattr__(self, "rows", r)
        object.__setattr__(self, "cols", c)
        bs = fmt.block_size if self.block_size is None else int(self.block_size)
        if bs < 0:
            raise TileMorphismError(f"BlockScaleWire {self.wire_id!r} block_size must be >= 0, got {bs}")
        object.__setattr__(self, "block_size", bs)
        sd = fmt.scale_dtype if self.scale_dtype is None else str(self.scale_dtype)
        object.__setattr__(self, "scale_dtype", sd)

    def data_bytes(self) -> int:
        return self.rows * self.wire_format.data_bytes_per_row(self.cols)

    def scale_bytes(self) -> int:
        return self.rows * self.wire_format.scale_bytes_per_row(self.cols)

    def total_bytes(self) -> int:
        return self.data_bytes() + self.scale_bytes()

    @property
    def is_block64_promotable(self) -> bool:
        return self.wire_format == WireFormat.ROW_I8_F32 and (self.cols % 64) == 0

    def promoted_to_blk64(self) -> BlockScaleWire:
        if not self.is_block64_promotable:
            raise TileMorphismError(
                f"BlockScaleWire {self.wire_id!r} ({self.wire_format.value}, cols={self.cols}) is not block-64 promotable"
            )
        return BlockScaleWire(
            wire_id=self.wire_id,
            wire_format=WireFormat.BLK64_I8_UE8M0,
            rows=self.rows,
            cols=self.cols,
            block_size=64,
            scale_dtype="ue8m0",
            codec=self.codec,
        )


class WireOpKind(StrEnum):
    """Generic model-agnostic op kinds over quantized compute/transfer wire graphs."""

    GEMM = "gemm"
    GROUPED_MOE_W13 = "grouped_moe_w13"
    GROUPED_MOE_W2 = "grouped_moe_w2"
    ROPE = "rope"
    KV_NORM_ROPE_PACK = "kv_norm_rope_pack"
    HC_POST = "hc_post"
    SWIGLU = "swiglu"
    ROUTER = "router"
    NORM = "norm"
    TRANSFER = "transfer"

    @property
    def is_contraction(self) -> bool:
        return self in (
            WireOpKind.GEMM,
            WireOpKind.GROUPED_MOE_W13,
            WireOpKind.GROUPED_MOE_W2,
            WireOpKind.ROUTER,
        )

    @property
    def is_horizontal_fusible(self) -> bool:
        return self in (WireOpKind.GEMM, WireOpKind.ROUTER)

    @property
    def is_epilogue_producer(self) -> bool:
        return self in (
            WireOpKind.GEMM,
            WireOpKind.GROUPED_MOE_W13,
            WireOpKind.GROUPED_MOE_W2,
            WireOpKind.ROUTER,
        )

    @property
    def is_fusible_epilogue(self) -> bool:
        return self in (
            WireOpKind.ROPE,
            WireOpKind.KV_NORM_ROPE_PACK,
            WireOpKind.HC_POST,
            WireOpKind.SWIGLU,
        )


@dataclass(frozen=True)
class WireOpNode:
    """Generic quantized compute/communication IR node for target fusion & wire passes."""

    op_id: str
    kind: WireOpKind
    inputs: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()
    m: int = 1
    n: int = 1
    k: int = 0
    h_q: int = 0
    h_kv: int = 0
    input_wire_format: WireFormat = WireFormat.ROW_I8_F32
    output_wire_format: WireFormat = WireFormat.ROW_I8_F32
    weight_codec: CodecExpr | str | None = None
    weight_id: str = ""
    can_fuse_epilogue: bool = True
    device_rank: int = 0
    needs_cross_cta_amax_barrier: bool | None = None
    attrs: tuple[tuple[str, Any], ...] = ()

    def __post_init__(self) -> None:
        if not self.op_id:
            raise TileMorphismError("WireOpNode requires non-empty op_id")
        kind_e = WireOpKind(self.kind)
        object.__setattr__(self, "kind", kind_e)
        in_w = tuple(str(w) for w in self.inputs)
        out_w = tuple(str(w) for w in self.outputs)
        object.__setattr__(self, "inputs", in_w)
        object.__setattr__(self, "outputs", out_w)
        m_i, n_i, k_i = int(self.m), int(self.n), int(self.k)
        hq_i, hkv_i, rk_i = int(self.h_q), int(self.h_kv), int(self.device_rank)
        if m_i < 1 or n_i < 1 or k_i < 0 or hq_i < 0 or hkv_i < 0 or rk_i < 0:
            raise TileMorphismError(
                f"WireOpNode {self.op_id!r} invalid shape/rank: "
                f"m={m_i}, n={n_i}, k={k_i}, h_q={hq_i}, h_kv={hkv_i}, device_rank={rk_i}"
            )
        if kind_e.is_contraction and k_i < 1:
            raise TileMorphismError(f"Contraction WireOpNode {self.op_id!r} ({kind_e.value}) requires k >= 1, got {k_i}")
        object.__setattr__(self, "m", m_i)
        object.__setattr__(self, "n", n_i)
        object.__setattr__(self, "k", k_i)
        object.__setattr__(self, "h_q", hq_i)
        object.__setattr__(self, "h_kv", hkv_i)
        object.__setattr__(self, "device_rank", rk_i)
        in_fmt = WireFormat(self.input_wire_format)
        out_fmt = WireFormat(self.output_wire_format)
        object.__setattr__(self, "input_wire_format", in_fmt)
        object.__setattr__(self, "output_wire_format", out_fmt)
        object.__setattr__(self, "can_fuse_epilogue", bool(self.can_fuse_epilogue))
        if self.needs_cross_cta_amax_barrier is None:
            needs_bar = bool(kind_e.is_contraction and out_fmt.requires_row_amax_reduction)
        else:
            needs_bar = bool(self.needs_cross_cta_amax_barrier)
        object.__setattr__(self, "needs_cross_cta_amax_barrier", needs_bar)
        if isinstance(self.attrs, Mapping):
            norm_attrs = tuple(sorted((str(ak), av) for ak, av in self.attrs.items()))
        else:
            norm_attrs = tuple((str(ak), av) for ak, av in self.attrs)
        object.__setattr__(self, "attrs", norm_attrs)

    @property
    def x_wire_id(self) -> str:
        return self.inputs[0] if self.inputs else ""

    @property
    def out_wire_id(self) -> str:
        return self.outputs[0] if self.outputs else ""

    def attr_dict(self) -> dict[str, Any]:
        return dict(self.attrs)

    def input_wire_spec(self) -> BlockScaleWire | None:
        if not self.x_wire_id:
            return None
        cols = self.k if self.kind.is_contraction else self.n
        return BlockScaleWire(self.x_wire_id, self.input_wire_format, self.m, cols)

    def output_wire_spec(self) -> BlockScaleWire | None:
        if not self.out_wire_id:
            return None
        return BlockScaleWire(self.out_wire_id, self.output_wire_format, self.m, self.n)


@dataclass(frozen=True)
class MicrobatchOverlapPlan:
    """Analytical and executable dual-microbatch communication-computation overlap schedule."""

    num_microbatches: Literal[1, 2]
    slices: tuple[tuple[int, int], ...]
    predicted_makespan_ms: float
    predicted_speedup: float
    overlap_hidden_ms: float
    stage_order: tuple[str, ...]
    total_tokens: int
    monolithic_makespan_ms: float
    dual_makespan_ms: float
    raw_overlap_ms: float
    reason: str
    collective_kind: CollectiveAlgebra | None = None
    sm_count: int = 170


_MONOLITHIC_STAGE_ORDER: tuple[str, ...] = (
    "dispatch_remote:A",
    "wait_remote:A",
    "run_local:A",
    "combine:A",
)
_DUAL_MICROBATCH_STAGE_ORDER: tuple[str, ...] = (
    "dispatch_remote:A",
    "run_local:B",
    "wait_remote:A",
    "dispatch_remote:B",
    "run_local:A",
    "wait_remote:B",
    "combine:A",
    "combine:B",
)


def plan_microbatch_comm_overlap(
    m: int,
    *,
    rtt_s: float = 0.0,
    payload_bytes_per_tok: int = 0,
    link_bw_Bps: float = 10e9,
    bw_Bps: float | None = None,
    t_remote_per_tok_s: float = 0.0,
    t_local_base_s: float = 0.0,
    t_local_per_tok_s: float = 0.0,
    t_local_fn: Callable[[int], float] | None = None,
    t_remote_fn: Callable[[int], float] | None = None,
    transfer_op: TransferOp | None = None,
    sm_count: int = 170,
    split_overhead_s: float = 5e-6,
    min_speedup: float = 1.0,
) -> MicrobatchOverlapPlan:
    """Analytically schedule monolithic (k=1) vs dual-microbatch (k=2) comm-compute overlap.

    Evaluates exact 2-engine critical-path makespan via ``price_quotient_epoch_makespan``:
    - ``k = 1``: monolithic serialized step ``T_remote(M) + T_local(M)`` on ``[(0, M)]``.
    - ``k = 2``: dual-microbatch ``M_a = M // 2, M_b = M - M_a`` across 2 streams where
      ``stream_a`` dispatches remote microbatch A while ``stream_b`` runs local compute on B,
      then ``stream_b`` dispatches remote B while ``stream_a`` runs local compute on A:
      ``max(T_remote(M_a), T_local(M_b)) + max(T_remote(M_b), T_local(M_a)) + split_overhead_s``.
    """
    m_i = int(m)
    if m_i < 1:
        raise ValueError(f"plan_microbatch_comm_overlap requires m >= 1, got {m_i}")
    eff_bw = float(bw_Bps) if bw_Bps is not None else float(link_bw_Bps)
    if eff_bw <= 0.0 or not math.isfinite(eff_bw):
        raise ValueError(f"link_bw_Bps must be finite and > 0, got {eff_bw}")
    rtt = float(rtt_s)
    pay_b = int(payload_bytes_per_tok)
    t_rem_tok = float(t_remote_per_tok_s)
    t_loc_base = float(t_local_base_s)
    t_loc_tok = float(t_local_per_tok_s)
    ovh = float(split_overhead_s)
    min_sp = float(min_speedup)
    sm_i = int(sm_count)
    if any(v < 0.0 or not math.isfinite(v) for v in (rtt, t_rem_tok, t_loc_base, t_loc_tok, ovh)) or pay_b < 0:
        raise ValueError("Timing and payload parameters must be finite and non-negative")
    if sm_i < 1:
        raise ValueError(f"sm_count must be >= 1, got {sm_i}")
    if min_sp < 1.0 or not math.isfinite(min_sp):
        raise ValueError(f"min_speedup must be finite and >= 1.0, got {min_sp}")
    if transfer_op is not None and not isinstance(transfer_op, TransferOp):
        raise TypeError(f"transfer_op must be a TransferOp or None, got {type(transfer_op)!r}")

    def _eval_remote_us(toks: int) -> float:
        if t_remote_fn is not None:
            v = float(t_remote_fn(toks))
            if v < 0.0 or not math.isfinite(v):
                raise ValueError(f"t_remote_fn({toks}) returned invalid duration {v}")
            return v * 1e6
        return (rtt + (float(toks * pay_b) / eff_bw) + float(toks) * t_rem_tok) * 1e6

    def _eval_local_us(toks: int) -> float:
        if t_local_fn is not None:
            v = float(t_local_fn(toks))
            if v < 0.0 or not math.isfinite(v):
                raise ValueError(f"t_local_fn({toks}) returned invalid duration {v}")
            return v * 1e6
        return (t_loc_base + float(toks) * t_loc_tok) * 1e6

    rem_full_us = _eval_remote_us(m_i)
    loc_full_us = _eval_local_us(m_i)
    mono_res = price_quotient_epoch_makespan((
        ("remote:A", "remote_link", rem_full_us, 1, ()),
        ("local:A", "local_compute", loc_full_us, 1, ("remote:A",)),
    ))
    mono_ms = mono_res.makespan_us / 1e3
    ck = transfer_op.collective_kind if transfer_op is not None else None

    if m_i < 2:
        return MicrobatchOverlapPlan(
            num_microbatches=1,
            slices=((0, m_i),),
            predicted_makespan_ms=round(mono_ms, 6),
            predicted_speedup=1.0,
            overlap_hidden_ms=0.0,
            stage_order=_MONOLITHIC_STAGE_ORDER,
            total_tokens=m_i,
            monolithic_makespan_ms=round(mono_ms, 6),
            dual_makespan_ms=round(mono_ms, 6),
            raw_overlap_ms=0.0,
            reason="m_lt_2",
            collective_kind=ck,
            sm_count=sm_i,
        )

    m_a = m_i // 2
    m_b = m_i - m_a
    rem_a_us = _eval_remote_us(m_a)
    rem_b_us = _eval_remote_us(m_b)
    loc_a_us = _eval_local_us(m_a)
    loc_b_us = _eval_local_us(m_b)
    dual_res = price_quotient_epoch_makespan((
        ("remote:A", "remote_link", rem_a_us, 1, ()),
        ("local:B", "local_compute", loc_b_us, 1, ()),
        ("remote:B", "remote_link", rem_b_us, 1, ("remote:A", "local:B")),
        ("local:A", "local_compute", loc_a_us, 1, ("remote:A", "local:B")),
    ))
    dual_ms = (dual_res.makespan_us + ovh * 1e6) / 1e3
    raw_ov_ms = dual_res.overlapped_us / 1e3

    use_dual = mono_ms > 0.0 and dual_ms < (mono_ms / min_sp) - 1e-9
    if use_dual:
        hidden_ms = max(0.0, mono_ms - dual_ms)
        speedup = mono_ms / max(dual_ms, 1e-12)
        return MicrobatchOverlapPlan(
            num_microbatches=2,
            slices=((0, m_a), (m_a, m_i)),
            predicted_makespan_ms=round(dual_ms, 6),
            predicted_speedup=round(speedup, 6),
            overlap_hidden_ms=round(hidden_ms, 6),
            stage_order=_DUAL_MICROBATCH_STAGE_ORDER,
            total_tokens=m_i,
            monolithic_makespan_ms=round(mono_ms, 6),
            dual_makespan_ms=round(dual_ms, 6),
            raw_overlap_ms=round(raw_ov_ms, 6),
            reason="dual_microbatch_overlap_beneficial",
            collective_kind=ck,
            sm_count=sm_i,
        )

    return MicrobatchOverlapPlan(
        num_microbatches=1,
        slices=((0, m_i),),
        predicted_makespan_ms=round(mono_ms, 6),
        predicted_speedup=1.0,
        overlap_hidden_ms=0.0,
        stage_order=_MONOLITHIC_STAGE_ORDER,
        total_tokens=m_i,
        monolithic_makespan_ms=round(mono_ms, 6),
        dual_makespan_ms=round(dual_ms, 6),
        raw_overlap_ms=round(raw_ov_ms, 6),
        reason="monolithic_faster_due_to_rtt_or_base_overhead",
        collective_kind=ck,
        sm_count=sm_i,
    )


__all__ = [
    "BlockScaleWire", "Coord", "CtaTraversalSpec", "DistributedTileSet", "EngineKind", "Fiber",
    "FissionEpochSchedule", "FoldVertex", "Hop", "Key", "Locus", "MemSpace",
    "MicrobatchOverlapPlan", "MonoidSpecLaw", "Occ", "OccPhase", "PhysicalRegion", "Placement",
    "QuotientBlockPlan", "QuotientMakespanResult", "RegionEffects", "RoutingHypergraph",
    "ScheduledTileMorphism", "SteinerRoutingSolution", "SyncGroup", "Synchronization", "Term",
    "TileFiberState", "TileIndexSpace", "TileMorphism", "TileMorphismError", "Traversal",
    "VisibilityScope", "WireFormat", "WireOpKind", "WireOpNode",
    "adjoint_routing_hypergraph", "build_collective_routing_hypergraph",
    "build_lex_swizzled_traversal", "compose_tile_morphisms", "plan_microbatch_comm_overlap",
    "price_quotient_epoch_makespan", "solve_cta_swizzle_traversal",
    "solve_fission_traversal_epochs", "solve_quotient_blocks_2d",
    "solve_steiner_placement_and_routing", "solve_sync_group_quotient",
    "verify_scheduled_tile_morphism", "verify_zero_copy_swizzle_compatibility",
]
