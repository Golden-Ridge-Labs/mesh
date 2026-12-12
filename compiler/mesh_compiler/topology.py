from collections import deque
from itertools import combinations
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class DirectedLink:
    src: object
    dst: object
    cables: int
    rate_gbs: float
    latency_us: float


class TopologyGraph:
    """Explicit physical fabric graph (nodes + heterogeneous multi-cable directed links)."""

    def __init__(self, nodes, links: list[DirectedLink]):
        self.nodes = tuple(nodes)
        self.links = tuple(links)
        self.adj: dict[object, dict[object, DirectedLink]] = {u: {} for u in self.nodes}
        for lk in self.links:
            prev = self.adj.setdefault(lk.src, {}).get(lk.dst)
            if prev is None:
                self.adj[lk.src][lk.dst] = lk
            else:
                self.adj[lk.src][lk.dst] = DirectedLink(
                    lk.src, lk.dst, prev.cables + lk.cables, prev.rate_gbs + lk.rate_gbs, min(prev.latency_us, lk.latency_us),
                )
            self.adj.setdefault(lk.dst, {})

    @classmethod
    def cluster_5node(cls, *, cable_bps: int | None = None) -> "TopologyGraph":
        from .hardware_model import resolve_transport_profile
        cable = resolve_transport_profile(cable_bps or 0, "tb5_direct_nhi")
        pairs = (("A", "B", 3), ("C", "D", 4), ("B", "D", 2), ("A", "C", 1),
                 ("A", "M", 1), ("B", "M", 1), ("C", "M", 1))
        return cls(("A", "B", "C", "D", "M"), [
            DirectedLink(src, dst, count, count * cable.rate_gbs, cable.latency_us)
            for u, v, count in pairs for src, dst in ((u, v), (v, u))
        ])

    @classmethod
    def torus(cls, rows: int, cols: int, *, twisted: bool = True, cable_gbs: float | None = None):
        from .hardware_model import resolve_transport_profile
        cable = resolve_transport_profile(0 if cable_gbs is None else cable_gbs * 8e9, "tb5_direct_nhi")
        cable_gbs, latency_us = cable.rate_gbs, cable.latency_us
        nodes = tuple((r, c) for r in range(rows) for c in range(cols))
        edges = set()
        for r, c in nodes:
            if cols > 1:
                edges.add(((r, c), (r, (c + 1) % cols)))
            if rows > 1:
                nc = (c + 1) % cols if (twisted and r == rows - 1) else c
                edges.add(((r, c), ((r + 1) % rows, nc)))
        links = [
            lk for u, v in sorted(edges) if u != v
            for lk in (DirectedLink(u, v, 1, cable_gbs, latency_us), DirectedLink(v, u, 1, cable_gbs, latency_us))
        ]
        return cls(nodes, links)

    @classmethod
    def rtx5090_cluster(
        cls, nodes: int = 2, gpus_per_node: int = 2, *,
        pcie_gbs: float | None = None, fabric_gbs: float | None = None,
    ) -> "TopologyGraph":
        from .hardware_model import resolve_transport_profile
        pcie = resolve_transport_profile(0 if pcie_gbs is None else pcie_gbs * 8e9, "pcie5_p2p")
        fabric = resolve_transport_profile(0 if fabric_gbs is None else fabric_gbs * 8e9, "roce_50g")
        pcie_gbs, pcie_latency_us = pcie.rate_gbs, pcie.latency_us
        fabric_gbs, fabric_latency_us = fabric.rate_gbs, fabric.latency_us
        ranks = tuple(range(nodes * gpus_per_node))
        links = [
            DirectedLink(n * gpus_per_node + i, n * gpus_per_node + j, 1, pcie_gbs, pcie_latency_us)
            for n in range(nodes) for i in range(gpus_per_node) for j in range(gpus_per_node) if i != j
        ]
        per_gpu_bw = fabric_gbs / max(1, gpus_per_node)
        links.extend(
            DirectedLink(n1 * gpus_per_node + g, n2 * gpus_per_node + g, 2, per_gpu_bw, fabric_latency_us)
            for n1 in range(nodes) for n2 in range(nodes) if n1 != n2 for g in range(gpus_per_node)
        )
        return cls(ranks, links)

    def hop_distances(self) -> dict[tuple, int]:
        dist = {}
        for s in self.nodes:
            d, q = {s: 0}, deque([s])
            while q:
                u = q.popleft()
                for v in self.adj[u]:
                    if v not in d:
                        d[v] = d[u] + 1
                        q.append(v)
            for t, val in d.items():
                dist[(s, t)] = val
        return dist

    def avg_distance(self, ranks=None) -> float:
        ranks = tuple(self.nodes if ranks is None else ranks)
        dist = self.hop_distances()
        vals = [dist[(u, v)] for u in ranks for v in ranks if u != v]
        return sum(vals) / len(vals) if vals else 0.0

    def egress_capacity(self, u) -> float:
        return sum(lk.rate_gbs for lk in self.links if lk.src == u)

    def ingress_capacity(self, u) -> float:
        return sum(lk.rate_gbs for lk in self.links if lk.dst == u)

    def max_flow(self, sources, sinks) -> float:
        """Exact Edmonds-Karp max-flow (GB/s) from super-source(sources) to super-sink(sinks)."""
        src_set, dst_set = set(sources), set(sinks)
        if not src_set or not dst_set or (src_set & dst_set):
            return math.inf
        S, T = ("__S__",), ("__T__",)
        cap: dict[object, dict[object, float]] = {S: {}, T: {}, **{u: {} for u in self.nodes}}
        inf = sum(lk.rate_gbs for lk in self.links) + 1.0
        for u in src_set:
            cap[S][u], cap[u][S] = inf, cap[u].get(S, 0.0)
        for v in dst_set:
            cap[v][T], cap[T][v] = inf, cap[T].get(v, 0.0)
        for lk in self.links:
            cap[lk.src][lk.dst] = cap[lk.src].get(lk.dst, 0.0) + lk.rate_gbs
            cap[lk.dst].setdefault(lk.src, 0.0)
        flow = 0.0
        while True:
            parent: dict[object, object] = {S: None}
            q = deque([S])
            while q and T not in parent:
                u = q.popleft()
                for v, c in cap[u].items():
                    if v not in parent and c > 1e-9:
                        parent[v] = u
                        q.append(v)
            if T not in parent:
                break
            aug, v = math.inf, T
            while v != S:
                u = parent[v]
                aug = min(aug, cap[u][v])
                v = u
            v = T
            while v != S:
                u = parent[v]
                cap[u][v] -= aug
                cap[v][u] = cap[v].get(u, 0.0) + aug
                v = u
            flow += aug
        return flow

    def bisection_capacity(self, ranks=None) -> tuple[float, tuple, tuple]:
        """Minimum balanced bisection cut (GB/s) over `ranks` (exact for |ranks| <= 12)."""
        ranks = tuple(self.nodes if ranks is None else ranks)
        n = len(ranks)
        half = n // 2
        if n <= 1:
            return math.inf, ranks, ()
        best_cap, best_s, best_t = math.inf, (), ()
        if n <= 12:
            fixed, rest = ranks[0], ranks[1:]
            for comb in combinations(rest, half - 1):
                s = (fixed, *comb)
                s_set = set(s)
                t = tuple(r for r in ranks if r not in s_set)
                c = self.max_flow(s, t)
                if c < best_cap:
                    best_cap, best_s, best_t = c, s, t
            return best_cap, best_s, best_t
        dist = self.hop_distances()
        for root in ranks:
            ordered = sorted(ranks, key=lambda u: (dist.get((root, u), 999), str(u)))
            s, t = tuple(ordered[:half]), tuple(ordered[half:])
            c = self.max_flow(s, t)
            if c < best_cap:
                best_cap, best_s, best_t = c, s, t
        return best_cap, best_s, best_t

    def bottleneck_rate_gbs(self, ranks=None) -> float:
        """Minimum directional per-rank bottleneck bandwidth (GB/s) across `ranks`."""
        nodes = tuple(self.nodes if ranks is None else ranks)
        p = len(nodes)
        if p <= 1:
            return 10.0
        rates = [cap for u in nodes if (cap := min(self.egress_capacity(u), self.ingress_capacity(u))) > 0.0]
        mid = p // 2
        if mid > 0:
            bis = self.bisection_capacity(nodes)[0] if p <= 10 else self.max_flow(nodes[:mid], nodes[mid:])
            if math.isfinite(bis) and bis > 0.0:
                rates.append(bis / mid)
        return min(rates) if rates else 10.0
