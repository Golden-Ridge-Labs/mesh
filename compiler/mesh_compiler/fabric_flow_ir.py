# SPDX-License-Identifier: Apache-2.0
"""Fabric Topology, Tile Transfer Graph, Coflow, & Linear Collective Typestate IR."""

from __future__ import annotations

from .physical_types import BufferRef, DomainBindingRecipe, DomainSplitMode, MemorySpace

from .operation_types import PointwiseKind, TokenOp

from .operation_types import CollectiveAlgebra, StageRole, GainMode, ScanDirection, MonoidKind, TransportKind

from .codec_types import KernelExecutionMode

from dataclasses import dataclass, field, replace
from enum import Enum
from functools import lru_cache
from itertools import combinations
import math
from typing import Any, Mapping, Optional, Sequence
from .abi_schema import is_compressed_wire_codec, resolve_wire_page_spec
from .algebra import ALG_C0_COMM, ALG_C2_INTERVAL, PureMonoid, classify_monoid_algebra
from .basis_gauge_types import SyncEdge, SyncTypestateError, verify_solved_sync_edges as _verify_sync_edges_bg
from .codec_algebra import (
    ATOM_FP32, ATOM_WIRE_BF16, ATOM_INT6, RAD_FWHT64_BASIS, CodecExpr, OrthoWrap, effective_bpe,
)
from .hardware_model import (
    TRANSPORT_DIRECT_RING, ClusterGraph, CodecStructure, CrossingLinkSummary, DieFabricCaps,
    DmaDriverCaps, InterDieSyncContract, NodeArch, derive_local_linear_cost, extract_link_summary_from_cluster,
    resolve_node_arch_from_model, resolve_transport_profile, solve_inter_die_overlap, solve_multipath_flow,
)
from .topology import DirectedLink, TopologyGraph

class LinearTypestateError(TypeError):
    """Raised when async stage tokens violate linearity or storage aliases overlap in time."""
@dataclass(frozen=True)
class TileStageToken: token_id: str; stage_id: int; phase_bit: int; buf_name: str; byte_offset: int; byte_len: int
@dataclass(frozen=True)
class AsyncOp:
    def __post_init__(self) -> None:
        object.__setattr__(self, "kind", TokenOp(self.kind))

    kind: TokenOp; token: TileStageToken; uses_hw_oob_zero: bool = False
@dataclass(frozen=True)
class AliasSlice: space: str; name: str; byte_offset: int; byte_len: int; live_start: int; live_end: int

DEFAULT_TRANSFER_CODEC: CodecExpr = OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT6)

@dataclass(frozen=True)
class Placement: node_id: int = 0; device_id: int = 0; space: MemorySpace = MemorySpace.HBM; domain_id: int = 0
class TileIndexMapKind(str, Enum): CONTIGUOUS = "contiguous"; GATHER = "gather"; SCATTER = "scatter"
@dataclass(frozen=True)
class TileIndexMap: kind: TileIndexMapKind = TileIndexMapKind.CONTIGUOUS; index_buf: str = ""; count_buf: str = ""
class RowOpKind(str, Enum): IDENTITY = "identity"; RMS_NORM = "rms_norm"; RESIDUAL_RMS_NORM = "residual_rms_norm"; SWIGLU = "swiglu"; GEGLU = "geglu"
class OrthoTransformKind(str, Enum): IDENTITY = "identity"; FWHT64 = "fwht64"
class StratumPackKind(str, Enum):
    STORE_BF16 = "store_bf16"; ROW_QUANT_I8 = "row_quant_i8"; ROW_QUANT_FP8 = "row_quant_fp8"
    TENSOR_QUANT_FP8 = "tensor_quant_fp8"; COL_TRANSPOSE_FP8 = "col_transpose_fp8"
    MIXED_NVFP4 = "mixed_nvfp4"; WIRE_HAD8 = "wire_had8"; WIRE_HAD6_PK = "wire_had6_pk"
class TransferMechanism(str, Enum):
    LOCAL_SRAM_FUSED = "local_sram_fused"; INTER_DIE_COHERENT = "inter_die_coherent"; POSTED_P2P_WRITE = "posted_p2p_write"; PULL_P2P_READ = "pull_p2p_read"
    HOST_PINNED_SOCKET_RAIL = "host_pinned_socket_rail"; RDMA_WRITE_IMM = "rdma_write_imm"; TB5_MESH0_RDMA_WRITE = "tb5_mesh0_rdma_write"
class SyncDomain(str, Enum):
    NONE = "none"; SYS_RELEASE_ACQUIRE = "sys_release_acquire"; HOST_PINNED_DOORBELL = "host_pinned_doorbell"
    RDMA_CQ = "rdma_cq"; MTL_SHARED_EVENT = "mtl_shared_event"

@dataclass(frozen=True)
class TileOpExpr:
    def __post_init__(self) -> None:
        object.__setattr__(self, "op", PointwiseKind(self.op))

    op: PointwiseKind; params: tuple[tuple[str, Any], ...] = (); child: "TileOpExpr | None" = None
    def depth(self) -> int: return 1 + (self.child.depth() if self.child is not None else 0)
    def param_dict(self) -> dict[str, Any]: return dict(self.params)
    def stages(self) -> tuple["TileOpExpr", ...]:
        out: list[TileOpExpr] = []
        cur: TileOpExpr | None = self
        while cur is not None: out.append(cur); cur = cur.child
        return tuple(reversed(out))
    def canonical_signature(self) -> str:
        return " -> ".join(f"{s.op}({','.join(f'{k}={v}' for k, v in s.params)})" if s.params else s.op for s in self.stages())
ir_source = lambda name, placement=Placement(): TileOpExpr(PointwiseKind.SOURCE, (("name", name), ("placement", placement)))
ir_pack = lambda child, kind: TileOpExpr(PointwiseKind.PACK, (("kind", kind.value),), child=child)
ir_ortho = lambda child, kind, *, walsh_row=0: child if kind == OrthoTransformKind.IDENTITY else TileOpExpr(PointwiseKind.ORTHO, (("kind", kind.value), ("walsh_row", int(walsh_row) & 63)), child=child)
def ir_row_op(child: TileOpExpr, kind: RowOpKind, *, eps: float = 1e-6, has_weight: bool = True, has_residual: bool = False) -> TileOpExpr:
    return child if kind == RowOpKind.IDENTITY else TileOpExpr(PointwiseKind.ROW_OP, (("kind", kind.value), ("eps", float(eps)), ("has_weight", bool(has_weight)), ("has_residual", bool(has_residual))), child=child)
@dataclass(frozen=True)
class InterconnectLink:
    def __post_init__(self) -> None:
        object.__setattr__(self, "transport", TransportKind(self.transport))

    link_id: str; transport: TransportKind; bandwidth_gbs: float; latency_us: float; full_duplex: bool = True; num_virtual_channels: int = 8
    src_node: int = 0; dst_node: int = 0; src_device: int = 0; dst_device: int = 0
    write_bw_gbs: Optional[float] = None; read_bw_gbs: Optional[float] = None
    preferred_mechanism: TransferMechanism = TransferMechanism.POSTED_P2P_WRITE
    sync_domain: SyncDomain = SyncDomain.SYS_RELEASE_ACQUIRE; rail_addr: str = ""
    src_domain: int = 0; dst_domain: int = 0
    def effective_bw_gbs(self, mechanism: Optional[TransferMechanism] = None) -> float:
        mech = mechanism or self.preferred_mechanism
        if mech == TransferMechanism.PULL_P2P_READ:
            if self.read_bw_gbs is not None: return max(0.05, float(self.read_bw_gbs))
            if self.transport == TransportKind.PCIE_P2P: return max(0.05, float(self.bandwidth_gbs) * 0.40)
        return max(0.05, float(self.write_bw_gbs if self.write_bw_gbs is not None else self.bandwidth_gbs))
    is_intra_node = property(lambda self: self.src_node == self.dst_node)
    is_intra_device = property(lambda self: self.src_node == self.dst_node and self.src_device == self.dst_device)
    is_inter_die = property(lambda self: self.is_intra_device and self.src_domain != self.dst_domain)
PCIE5_X16_P2P_LINK = InterconnectLink("pcie5_p2p_0", "pcie_p2p", 56.0, 2.5, True, 8, write_bw_gbs=56.0, read_bw_gbs=22.0, preferred_mechanism=TransferMechanism.POSTED_P2P_WRITE, sync_domain=SyncDomain.SYS_RELEASE_ACQUIRE)
_TB5_PROF = resolve_transport_profile(80_000_000_000, "direct-nhi")
TB5_MESH0_RDMA_LINK = InterconnectLink("mesh0_one_sided_0", getattr(_TB5_PROF, "transport", "direct-nhi"), _TB5_PROF.rate_gbs, _TB5_PROF.latency_us, True, 8, write_bw_gbs=_TB5_PROF.rate_gbs, read_bw_gbs=_TB5_PROF.rate_gbs, preferred_mechanism=TransferMechanism.TB5_MESH0_RDMA_WRITE, sync_domain=SyncDomain.MTL_SHARED_EVENT)

# 2. TileTransferEdge, Ortho Cancellation, C2 Prefix Scan, & Adjoint Functor

@dataclass(frozen=True)
class TileTransferEdge:
    def __post_init__(self) -> None:
        object.__setattr__(self, "monoid_kind", MonoidKind(self.monoid_kind))
        object.__setattr__(self, "scan_direction", ScanDirection(self.scan_direction))
        object.__setattr__(self, "scan_gain_mode", GainMode(self.scan_gain_mode))

    edge_id: str; src: Placement; dst: Placement; num_rows: int; row_elems: int
    src_index_map: TileIndexMap = field(default_factory=TileIndexMap); dst_index_map: TileIndexMap = field(default_factory=TileIndexMap)
    codec: CodecExpr = DEFAULT_TRANSFER_CODEC; monoid_kind: MonoidKind = MonoidKind.OVERWRITE; alg_class: int = ALG_C0_COMM
    aux_bytes_per_row: int = 0; compute_overlap_us: float = 0.0; preferred_chunks: int = 0
    transfer_mechanism: Optional[TransferMechanism] = None; sync_domain: Optional[SyncDomain] = None
    link_id: str = ""; tier: int = 0; depends_on: tuple[str, ...] = (); stream_depends_on: tuple[str, ...] = ()
    row_offset: int = 0; hop_parent_id: str = ""; src_basis: str = "identity"; dst_basis: str = "identity"
    skip_encode_fwht: bool = False; skip_decode_fwht: bool = False; is_block_scalar_gain: bool = True
    scan_direction: ScanDirection = ScanDirection.FORWARD; operand_order: str = "peer_left"
    interval: tuple[int, int] | None = None; scan_gain_mode: GainMode = GainMode.SCALAR; transition_transpose: bool = False
    effective_scalar_gain = property(lambda self: bool(self.is_block_scalar_gain and self.scan_gain_mode not in (GainMode.DIAG, GainMode.MATRIX_WY) and not classify_monoid_algebra(self.monoid_kind).is_matrix_scan))
    is_local_fusable = property(lambda self: self.src.node_id == self.dst.node_id and self.src.device_id == self.dst.device_id and self.src.domain_id == self.dst.domain_id)
    wire_bytes = property(lambda self: int(math.ceil(self.num_rows * self.row_elems * (effective_bpe(self.codec) / 8.0))) + self.num_rows * self.aux_bytes_per_row)

def _adjoint_index_map(imap: TileIndexMap) -> TileIndexMap:
    swap = {TileIndexMapKind.GATHER: TileIndexMapKind.SCATTER, TileIndexMapKind.SCATTER: TileIndexMapKind.GATHER}
    return replace(imap, kind=swap[imap.kind]) if imap.kind in swap else imap

def _reverse_link_id(link_id: str, src: Placement, dst: Placement) -> str:
    if not link_id or (src.node_id == dst.node_id and src.device_id == dst.device_id and src.domain_id == dst.domain_id): return link_id
    sn, dn, sg, dg, sd, dd = int(src.node_id), int(dst.node_id), int(src.device_id), int(dst.device_id), int(src.domain_id), int(dst.domain_id)
    pats: tuple[tuple[str, str], ...]
    if sn != dn:
        pats = ((f"_n{sn}_to_n{dn}", f"_n{dn}_to_n{sn}"), (f"n{sn}_to_n{dn}", f"n{dn}_to_n{sn}"), (f"ws{sn + 1}_to_ws{dn + 1}", f"ws{dn + 1}_to_ws{sn + 1}"))
    elif sg != dg:
        pats = ((f"_g{sg}_to_g{dg}", f"_g{dg}_to_g{sg}"), (f"_g{sg}_g{dg}", f"_g{dg}_g{sg}"))
    else:
        pats = ((f"_d{sd}_to_d{dd}", f"_d{dd}_to_d{sd}"), (f"_d{sd}_d{dd}", f"_d{dd}_d{sd}"))
    return next((link_id.replace(p, r, 1) for p, r in pats if p in link_id), "")

def adjoint_tile_transfer_edge(edge: TileTransferEdge) -> TileTransferEdge | tuple[TileTransferEdge, TileTransferEdge]:
    mp = classify_monoid_algebra(edge.monoid_kind)
    base = replace(edge, src=edge.dst, dst=edge.src, link_id=_reverse_link_id(edge.link_id, edge.src, edge.dst), src_index_map=_adjoint_index_map(edge.dst_index_map), dst_index_map=_adjoint_index_map(edge.src_index_map), src_basis=edge.dst_basis, dst_basis=edge.src_basis, skip_encode_fwht=edge.skip_decode_fwht, skip_decode_fwht=edge.skip_encode_fwht)
    if mp.is_online_softmax:
        c0 = replace(base, monoid_kind=MonoidKind.SUM, alg_class=ALG_C0_COMM, aux_bytes_per_row=0, hop_parent_id=edge.hop_parent_id or edge.edge_id)
        return (replace(c0, edge_id=f"{edge.edge_id}_bwd_dq"), replace(c0, edge_id=f"{edge.edge_id}_bwd_dkv"))
    if mp.alg_class == ALG_C2_INTERVAL or edge.alg_class == ALG_C2_INTERVAL:
        is_m = mp.is_matrix_scan or edge.scan_gain_mode == GainMode.MATRIX_WY
        return replace(base, scan_direction=ScanDirection.REVERSE if edge.scan_direction == ScanDirection.FORWARD else ScanDirection.FORWARD, operand_order="local_left" if edge.operand_order == "peer_left" else "peer_left", transition_transpose=(not edge.transition_transpose) if is_m else edge.transition_transpose)
    return base

_ADJOINT_DUAL_OPS = {
    CollectiveAlgebra.ALL_GATHER: CollectiveAlgebra.REDUCE_SCATTER, CollectiveAlgebra.ALLGATHER: CollectiveAlgebra.REDUCE_SCATTER, CollectiveAlgebra.LOCAL_SLICE: CollectiveAlgebra.ALL_GATHER,
    CollectiveAlgebra.REDUCE_SCATTER: CollectiveAlgebra.ALL_GATHER, CollectiveAlgebra.REDUCESCATTER: CollectiveAlgebra.ALL_GATHER, CollectiveAlgebra.REDUCESCATTER_SUM: CollectiveAlgebra.ALL_GATHER,
    CollectiveAlgebra.BROADCAST: CollectiveAlgebra.ALL_REDUCE, CollectiveAlgebra.ALL_TO_ALL: CollectiveAlgebra.ALL_TO_ALL, CollectiveAlgebra.ALLTOALL: CollectiveAlgebra.ALL_TO_ALL,
    CollectiveAlgebra.ALL_TO_ALL_DISPATCH: CollectiveAlgebra.ALL_TO_ALL_COMBINE, CollectiveAlgebra.EP_DISPATCH: CollectiveAlgebra.ALL_TO_ALL_COMBINE,
    CollectiveAlgebra.ALL_TO_ALL_COMBINE: CollectiveAlgebra.ALL_TO_ALL_DISPATCH, CollectiveAlgebra.EP_COMBINE: CollectiveAlgebra.ALL_TO_ALL_DISPATCH,
    CollectiveAlgebra.P2P: CollectiveAlgebra.P2P, CollectiveAlgebra.BASIS_TRANSFORM: CollectiveAlgebra.BASIS_TRANSFORM, CollectiveAlgebra.CODEC_TRANSCODE: CollectiveAlgebra.CODEC_TRANSCODE,
}
def adjoint_collective_op(op_kind: CollectiveAlgebra, *, root_rank: int | None = None, scan_direction: ScanDirection = ScanDirection.FORWARD) -> CollectiveAlgebra | tuple[CollectiveAlgebra, ...]:
    """Return the linear-algebraic adjoint collective kind(s) for a forward collective op."""
    k = CollectiveAlgebra(op_kind)
    if k in (CollectiveAlgebra.AFFINE_SCAN, CollectiveAlgebra.C2_AFFINE_SCAN, CollectiveAlgebra.AFFINE_SCAN_FWD, CollectiveAlgebra.AFFINE_SCAN_REV):
        return CollectiveAlgebra.AFFINE_SCAN_REV if (k == CollectiveAlgebra.AFFINE_SCAN_FWD or (k in (CollectiveAlgebra.AFFINE_SCAN, CollectiveAlgebra.C2_AFFINE_SCAN) and scan_direction == ScanDirection.FORWARD)) else CollectiveAlgebra.AFFINE_SCAN_FWD
    if k in (CollectiveAlgebra.MATRIX_SCAN, CollectiveAlgebra.C2_MATRIX_SCAN, CollectiveAlgebra.MATRIX_SCAN_FWD, CollectiveAlgebra.MATRIX_SCAN_REV):
        return CollectiveAlgebra.MATRIX_SCAN_REV if (k == CollectiveAlgebra.MATRIX_SCAN_FWD or (k in (CollectiveAlgebra.MATRIX_SCAN, CollectiveAlgebra.C2_MATRIX_SCAN) and scan_direction == ScanDirection.FORWARD)) else CollectiveAlgebra.MATRIX_SCAN_FWD
    if k in (CollectiveAlgebra.HIER_SOFTMAX_REDUCE, CollectiveAlgebra.ONLINE_SOFTMAX, CollectiveAlgebra.ONLINE_SOFTMAX_CP, CollectiveAlgebra.C1_ONLINE_SOFTMAX): return (CollectiveAlgebra.ALL_REDUCE, CollectiveAlgebra.REDUCE_SCATTER)
    if k in (CollectiveAlgebra.ALL_REDUCE, CollectiveAlgebra.ALLREDUCE, CollectiveAlgebra.ALLREDUCE_SUM): return CollectiveAlgebra.BROADCAST if root_rank is not None else CollectiveAlgebra.ALL_REDUCE
    if k in _ADJOINT_DUAL_OPS: return _ADJOINT_DUAL_OPS[k]
    raise ValueError(f"Unsupported collective op kind for adjoint: {op_kind!r}")

# 3. InterconnectFabric, Max-Flow Routing, & Hierarchical Decomposition

def _resolve_fabric_dma_caps(fabric: "InterconnectFabric", dma_caps: Optional[DmaDriverCaps] = None) -> DmaDriverCaps:
    return DmaDriverCaps.resolve(dma_caps, fabric=fabric)

def _ep(lk: InterconnectLink, use_dev: bool, is_dst: bool = False, use_dom: bool = False) -> Any:
    n, d, dom = (lk.dst_node, lk.dst_device, lk.dst_domain) if is_dst else (lk.src_node, lk.src_device, lk.src_domain)
    if use_dom:
        return (int(n), int(d), int(dom))
    return (int(n), int(d)) if use_dev else int(n)

@dataclass(frozen=True)
class InterconnectFabric:
    fabric_id: str; links: tuple[InterconnectLink, ...]; node_shares: tuple[tuple[int, float], ...] = ()
    dma_caps: Optional[DmaDriverCaps] = None; node_arches: dict[int, NodeArch] = field(default_factory=dict, hash=False)

    def link_by_id(self, link_id: str) -> Optional[InterconnectLink]: return next((lk for lk in self.links if lk.link_id == link_id), None)
    def node_share(self, node_id: int) -> float: return next((float(sh) for nid, sh in self.node_shares if nid == node_id), 1.0)
    def direct_links(self, src: Placement, dst: Placement) -> tuple[InterconnectLink, ...]:
        out: list[InterconnectLink] = []
        for lk in self.links:
            if lk.src_node != src.node_id or lk.dst_node != dst.node_id:
                continue
            if lk.is_intra_node and (lk.src_device != src.device_id or lk.dst_device != dst.device_id):
                continue
            if lk.src_domain != src.domain_id or lk.dst_domain != dst.domain_id:
                continue
            out.append(lk)
        return tuple(out)
    def inter_die_links_for(self, node_id: int, device_id: int = 0) -> tuple[InterconnectLink, ...]:
        existing = [lk for lk in self.links if lk.is_inter_die and lk.src_node == int(node_id) and lk.src_device == int(device_id)]
        existing_pairs = {(lk.src_domain, lk.dst_domain) for lk in existing}
        arch = self.node_arches.get(int(node_id))
        if arch is None or not arch.inter_die_links:
            return tuple(existing)
        eff = float(arch.inter_die_bw_efficiency)
        coh = arch.die_fabric.coherent_access_path()
        out: list[InterconnectLink] = list(existing)
        for lk in arch.inter_die_links:
            s_dom, d_dom = int(str(lk.src)), int(str(lk.dst))
            if (s_dom, d_dom) in existing_pairs:
                continue
            existing_pairs.add((s_dom, d_dom))
            raw_bw = max(0.05, float(lk.rate_gbs) * eff)
            w_bw = min(raw_bw, float(coh.write_bw_gbs)) if coh is not None else raw_bw
            r_bw = min(raw_bw, float(coh.read_bw_gbs)) if coh is not None else raw_bw
            out.append(InterconnectLink(
                link_id=f"inter_die_n{int(node_id)}_g{int(device_id)}_d{s_dom}_to_d{d_dom}",
                transport="inter_die_coherent",
                bandwidth_gbs=raw_bw,
                latency_us=float(lk.latency_us),
                full_duplex=True,
                num_virtual_channels=max(1, int(arch.die_fabric.max_dbo_microbatches)),
                src_node=int(node_id), dst_node=int(node_id),
                src_device=int(device_id), dst_device=int(device_id),
                write_bw_gbs=w_bw, read_bw_gbs=r_bw,
                preferred_mechanism=TransferMechanism.INTER_DIE_COHERENT,
                sync_domain=SyncDomain.SYS_RELEASE_ACQUIRE,
                src_domain=s_dom, dst_domain=d_dom,
            ))
        return tuple(out)
    def materialize_inter_die_links(self, *, device_ids: Mapping[int, Sequence[int]] | None = None) -> "InterconnectFabric":
        seen = {(lk.src_node, lk.src_device, lk.src_domain, lk.dst_node, lk.dst_device, lk.dst_domain, lk.transport) for lk in self.links}
        devs_by_node: dict[int, set[int]] = {}
        for lk in self.links:
            devs_by_node.setdefault(lk.src_node, set()).add(lk.src_device)
            devs_by_node.setdefault(lk.dst_node, set()).add(lk.dst_device)
        added: list[InterconnectLink] = []
        for nid in sorted(self.node_arches):
            ndevs = sorted(set(int(d) for d in device_ids[nid])) if (device_ids is not None and nid in device_ids) else sorted(devs_by_node.get(nid, {0}))
            for dev_id in ndevs:
                for lk in self.inter_die_links_for(nid, dev_id):
                    key = (lk.src_node, lk.src_device, lk.src_domain, lk.dst_node, lk.dst_device, lk.dst_domain, lk.transport)
                    if key not in seen:
                        seen.add(key)
                        added.append(lk)
        return self if not added else replace(self, links=self.links + tuple(added))
    @classmethod
    def for_single_node(cls, node: NodeArch, *, node_id: int = 0, device_id: int = 0) -> "InterconnectFabric":
        base = cls(fabric_id=f"node_{node.sku_id}_d{int(device_id)}", links=(), node_arches={int(node_id): node})
        return base.materialize_inter_die_links(device_ids={int(node_id): (int(device_id),)})
    def fastest_link(self, src: Placement, dst: Placement) -> Optional[InterconnectLink]:
        return max(c, key=lambda lk: (lk.effective_bw_gbs(), -lk.latency_us)) if (c := self.direct_links(src, dst)) else None

    def shortest_node_path(self, src_node: int, dst_node: int, payload_bytes: int = 65536) -> tuple[InterconnectLink, ...]:
        if src_node == dst_node: return ()
        adj: dict[int, list[InterconnectLink]] = {}
        for lk in self.links:
            if not lk.is_intra_node: adj.setdefault(lk.src_node, []).append(lk)
        dist, prev, vis = {src_node: 0.0}, {}, set()
        while (cur := min((n for n in dist if n not in vis), key=dist.__getitem__, default=None)) is not None and cur != dst_node:
            vis.add(cur)
            for lk in adj.get(cur, ()):
                if (nd := dist[cur] + lk.latency_us + (payload_bytes / max(1.0, lk.effective_bw_gbs() * 1e9)) * 1e6) < dist.get(lk.dst_node, float("inf")):
                    dist[lk.dst_node], prev[lk.dst_node] = nd, (cur, lk)
        if dst_node not in prev: raise LinearTypestateError(f"No directed path from node {src_node} to node {dst_node} in fabric {self.fabric_id!r}")
        path, n = [], dst_node
        while n != src_node: n, lk = prev[n]; path.append(lk)
        return tuple(reversed(path))

    @classmethod
    def from_mesh_stat(
        cls,
        stat: Mapping[str, Any],
        *,
        fabric_id: str = "live_mesh_stat",
        num_virtual_channels: int = 8,
        fallback_node_arch: Optional[NodeArch] = None,
        extra_links: Sequence[Mapping[str, Any]] = (),
    ) -> "InterconnectFabric":
        return cls.from_live_cluster_stats(
            (stat,),
            fabric_id=fabric_id,
            num_virtual_channels=num_virtual_channels,
            fallback_node_arch=fallback_node_arch,
            extra_links=extra_links,
        )

    @classmethod
    def from_live_cluster_stats(
        cls,
        stats: Sequence[Mapping[str, Any]],
        *,
        fabric_id: str = "live_mesh_cluster",
        num_virtual_channels: int = 8,
        fallback_node_arch: Optional[NodeArch] = None,
        extra_links: Sequence[Mapping[str, Any]] = (),
        node_models: Optional[Mapping[int, str]] = None,
    ) -> "InterconnectFabric":
        if not stats and not extra_links:
            raise ValueError("InterconnectFabric.from_live_cluster_stats requires at least one live mesh-stat record or live link")
        raw_s: Optional[DmaDriverCaps] = None
        peer_tr: dict[tuple[int, int], str] = {}
        map_links_seen: dict[tuple[int, int], list[tuple[int, str]]] = {}
        arches: dict[int, NodeArch] = {}
        for nid_k, ms_k in (node_models or {}).items():
            if ms_k:
                arches[int(nid_k)] = resolve_node_arch_from_model(str(ms_k))
            elif fallback_node_arch is not None and int(nid_k) not in arches:
                arches[int(nid_k)] = fallback_node_arch
        for st in stats:
            cur_s = DmaDriverCaps.from_mesh_stat(st)
            if raw_s is None or int(cur_s.lane_wr_depth) < int(raw_s.lane_wr_depth):
                raw_s = cur_s
            lnode = int(st.get("node", 0))
            paired: dict[tuple[int, int], list[tuple[int, str]]] = {}
            for pr in st.get("peers") or ():
                if not isinstance(pr, Mapping):
                    continue
                pn = int(pr.get("node", 0))
                if pn <= 0 or lnode <= 0 or pn == lnode:
                    continue
                phase = str(pr.get("phase", "")).strip().upper()
                if phase and phase != "PAIRED":
                    continue
                tr = str(pr.get("transport", "")).strip().lower()
                tn = "direct-nhi" if tr in ("direct-nhi", "direct_nhi", "nhi") else (tr or "ibv")
                pair = (min(lnode, pn), max(lnode, pn))
                if (bps := int(pr.get("bandwidth") or 0)) > 0:
                    paired.setdefault(pair, []).append((bps, tn))
                if pair not in peer_tr or tn == "direct-nhi":
                    peer_tr[pair] = tn
            local_pair_links: dict[tuple[int, int], list[tuple[int, str]]] = {}
            for e in ((st.get("map") or {}).get("links") or ()):
                if not (isinstance(e, Sequence) and not isinstance(e, (str, bytes)) and len(e) >= 2):
                    continue
                u, v = min(int(e[0]), int(e[1])), max(int(e[0]), int(e[1]))
                if u == v:
                    continue
                if len(e) <= 2 or e[2] is None or float(e[2]) <= 0.0:
                    raise ValueError(f"InterconnectFabric.from_mesh_stat link ({u}, {v}) missing positive rate_bps; refusing hardcoded default")
                tr_e = str(e[3]).strip().lower() if (len(e) > 3 and e[3] is not None and str(e[3]).strip()) else peer_tr.get((u, v), "ibv")
                local_pair_links.setdefault((u, v), []).append((int(e[2]), tr_e))
            for pair, cables in paired.items():
                local_pair_links.setdefault(pair, cables)
            for pair, elist in local_pair_links.items():
                if len(elist) > len(map_links_seen.get(pair, ())):
                    map_links_seen[pair] = elist
            for nd in st.get("nodes") or ():
                if not isinstance(nd, Mapping) or nd.get("node") is None:
                    continue
                nid, ms = int(nd["node"]), str(nd.get("model") or "").strip()
                if ms:
                    arches[nid] = resolve_node_arch_from_model(ms)
                elif fallback_node_arch is not None and nid not in arches:
                    arches[nid] = fallback_node_arch
        profs: list[Any] = []
        links: list[InterconnectLink] = []
        link_idx = 0
        for (u, v) in sorted(map_links_seen):
            for bps, tr_e in map_links_seen[(u, v)]:
                prof = resolve_transport_profile(bps, tr_e)
                profs.append(prof)
                for s, d in ((u, v), (v, u)):
                    trn, bw, lat = tr_e, prof.rate_gbs, prof.latency_us
                    links.append(InterconnectLink(
                        f"mesh0_c{link_idx}_n{s}_to_n{d}", trn, bw, lat, True,
                        int(num_virtual_channels), s, d, 0, 0, bw, bw,
                        TransferMechanism.TB5_MESH0_RDMA_WRITE, SyncDomain.MTL_SHARED_EVENT,
                    ))
                link_idx += 1
        for ex in extra_links:
            u, v = int(ex.get("u", 0)), int(ex.get("v", 0))
            if u == v:
                continue
            pair = (min(u, v), max(u, v))
            if pair in map_links_seen and not bool(ex.get("allow_parallel", False)):
                continue
            trn = str(ex.get("transport", "tb4_ip")).strip().lower()
            profile = {"pcie_gen5_x16": "pcie5_p2p", "cuda_ipc": "pcie5_p2p",
                       "nic_rail_tcp_zerocopy": "tcp", "nic_rail": "tcp"}.get(trn, trn)
            prof = resolve_transport_profile(int(ex.get("bandwidth_bps") or 0), profile)
            profs.append(prof)
            bw, lat = prof.rate_gbs, prof.latency_us
            p2p = prof.kind in (TransportKind.PCIE_P2P, TransportKind.NVLINK)
            if p2p:
                trn = TransportKind.CUDA_IPC if trn == "cuda_ipc" else prof.kind
                mech, sync = TransferMechanism.POSTED_P2P_WRITE, SyncDomain.SYS_RELEASE_ACQUIRE
            else:
                trn = TransportKind.NIC_RAIL if trn == "nic_rail_tcp_zerocopy" else trn
                mech, sync = TransferMechanism.HOST_PINNED_SOCKET_RAIL, SyncDomain.HOST_PINNED_DOORBELL
                if (bps := int(ex.get("bandwidth_bps") or 0)) > 0:
                    bw = bps / 8e9
                    if profile == "tcp" and (mtu := int(ex.get("mtu") or 0)) > 0:
                        bw *= mtu / (mtu + 38)
            links.extend(
                InterconnectLink(
                    f"live_ex{link_idx}_n{s}_to_n{d}", trn, bw, lat, True,
                    int(num_virtual_channels), s, d, 0, 0, bw, bw, mech, sync,
                )
                for s, d in ((u, v), (v, u))
            )
            link_idx += 1
        if raw_s is None:
            raw_s = DmaDriverCaps()
        for ex in extra_links:
            for end_k in ("u", "v"):
                nid_e = int(ex.get(end_k, 0)) if isinstance(ex, Mapping) else 0
                if nid_e > 0 and nid_e not in arches and fallback_node_arch is not None:
                    arches[nid_e] = fallback_node_arch
        eff_caps = DmaDriverCaps.from_transport_profiles(profs, structural=raw_s) if profs else raw_s
        return cls(fabric_id, tuple(links), dma_caps=eff_caps, node_arches=arches)

    def max_flow_paths(self, src_nodes: Sequence[Any], dst_nodes: Sequence[Any], *, max_hops: int = 4, forbidden_nodes: frozenset[Any] = frozenset(), include_intra_node: bool = False) -> tuple[tuple[tuple[InterconnectLink, ...], float], ...]:
        """Exact Edmonds-Karp max-flow with residual back-edges and flow-path decomposition."""
        use_dom = bool(include_intra_node and any(
            isinstance(x, Placement) or (isinstance(x, (tuple, list)) and len(x) >= 3)
            for x in (*src_nodes, *dst_nodes, *forbidden_nodes)
        ))
        def _norm_ep(x: Any) -> Any:
            if not include_intra_node:
                return int(x.node_id) if isinstance(x, Placement) else int(x)
            if isinstance(x, Placement):
                return (int(x.node_id), int(x.device_id), int(x.domain_id)) if use_dom else (int(x.node_id), int(x.device_id))
            if use_dom:
                return (int(x[0]), int(x[1]), int(x[2]) if len(x) >= 3 else 0)
            return (int(x[0]), int(x[1]))
        sset = {_norm_ep(n) for n in src_nodes}
        dset = {_norm_ep(n) for n in dst_nodes}
        forb_set = frozenset(_norm_ep(n) for n in forbidden_nodes)
        if not sset or not dset or (sset & dset): return ()
        cand = list(self.links) if include_intra_node else [lk for lk in self.links if not lk.is_intra_node]
        m = len(cand); to_ep: list[Any] = [None] * (2 * m); rcap: list[float] = [0.0] * (2 * m); adj: dict[Any, list[int]] = {}
        for i, lk in enumerate(cand):
            u, v = _ep(lk, include_intra_node, False, use_dom), _ep(lk, include_intra_node, True, use_dom)
            to_ep[2 * i], to_ep[2 * i + 1], rcap[2 * i] = v, u, float(lk.effective_bw_gbs())
            adj.setdefault(u, []).append(2 * i); adj.setdefault(v, []).append(2 * i + 1)
        def _bfs(a_map: dict[Any, list[int]], cap: list[float], nxt: Any, key_fn: Any, forb: frozenset[Any]) -> tuple[list[int], float] | None:
            q, par, vis, found, hd = [(s, 0) for s in sorted(sset)], {}, set(sset), None, 0
            while hd < len(q) and found is None:
                u, dep = q[hd]; hd += 1
                if dep >= max_hops: continue
                for ei in sorted(a_map.get(u, ()), key=key_fn):
                    v = nxt(ei)
                    if cap[ei] <= 1e-6 or (v in forb and v not in dset) or v in vis: continue
                    vis.add(v); par[v] = (u, ei)
                    if v in dset: found = v; break
                    q.append((v, dep + 1))
            if found is None: return None
            cur, bn, used = found, float("inf"), []
            while cur not in sset: pu, ei = par[cur]; used.append(ei); bn = min(bn, cap[ei]); cur = pu
            return used, bn
        while (aug := _bfs(adj, rcap, to_ep.__getitem__, lambda k: (-rcap[k], cand[k >> 1].latency_us), forb_set)) is not None:
            for ei in aug[0]: rcap[ei] -= aug[1]; rcap[ei ^ 1] += aug[1]
        f_rem = [rcap[2 * i + 1] for i in range(m)]
        f_adj: dict[Any, list[int]] = {}
        for i, lk in enumerate(cand):
            if f_rem[i] > 1e-6: f_adj.setdefault(_ep(lk, include_intra_node, False, use_dom), []).append(i)
        res: list[tuple[tuple[InterconnectLink, ...], float]] = []
        while (dec := _bfs(f_adj, f_rem, lambda li: _ep(cand[li], include_intra_node, True, use_dom), lambda k: (-f_rem[k], cand[k].latency_us), frozenset())) is not None:
            for li in dec[0]: f_rem[li] -= dec[1]
            res.append((tuple(cand[i] for i in reversed(dec[0])), dec[1]))
        return tuple(sorted(res, key=lambda x: (len(x[0]), -x[1])))

    def to_topology_graph(self, node_ids: Sequence[int] | None = None, *, include_intra_node: bool = False, include_domains: bool = False) -> TopologyGraph:
        grp: dict[tuple[Any, Any], list[InterconnectLink]] = {}
        disc = list(dict.fromkeys(int(n) for n in node_ids)) if (not include_intra_node and node_ids is not None) else []
        seen = set(disc)
        for lk in self.links:
            if not include_intra_node and lk.is_intra_node: continue
            u, v = _ep(lk, include_intra_node, False, include_domains), _ep(lk, include_intra_node, True, include_domains)
            if u == v: continue
            for pt in (u, v):
                if pt not in seen: seen.add(pt); disc.append(pt)
            grp.setdefault((u, v), []).append(lk)
        return TopologyGraph(tuple(disc), [DirectedLink(u, v, len(lks), sum(lk.effective_bw_gbs() for lk in lks), min(float(lk.latency_us) for lk in lks)) for (u, v), lks in grp.items()])

# 4. Linear Collective Typestate Verifiers & Unified Collective Solver

@dataclass(frozen=True)
class ClusterCollectiveSpec:
    def __post_init__(self) -> None:
        object.__setattr__(self, "transport", TransportKind(self.transport))

    world_size: int; rank: int; group_name: str; transport: TransportKind; alg_op: PureMonoid
    codec: CodecExpr = DEFAULT_TRANSFER_CODEC; link_bw_gbs: float = 56.0; link_latency_us: float = 2.5; pipeline_tiles: int = 0
@dataclass(frozen=True)
class CollectiveStageToken:
    token_id: str; group_name: str; tile_id: int; slot_id: int; codec: CodecExpr
    alg_class: int; red_op: int; wire_bytes: int; interval_lo: int = 0; interval_hi: int = 0
@dataclass(frozen=True)
class CollectiveOp:
    def __post_init__(self) -> None:
        object.__setattr__(self, "kind", TokenOp(self.kind))

    kind: TokenOp; token: CollectiveStageToken; overlapped_with_compute: bool = True

def _verify_linear_ops(ops: Sequence[Any], prod_k: TokenOp, cons_k: TokenOp, *, check_c2: bool = False) -> None:
    live: set[str] = set()
    done: set[str] = set()
    c2_by_grp: dict[str, list[tuple[int, int]]] = {}
    for op in ops:
        tid = op.token.token_id
        if op.kind == prod_k:
            if tid in live or tid in done: raise LinearTypestateError(f"Duplicate {prod_k} token: {tid!r}")
            live.add(tid)
        elif op.kind == cons_k:
            if tid not in live: raise LinearTypestateError(f"Awaiting unproduced or already-consumed token: {tid!r}")
            live.remove(tid); done.add(tid)
            if check_c2 and op.token.alg_class == ALG_C2_INTERVAL:
                c2_by_grp.setdefault(str(getattr(op.token, "group_name", "")), []).append((op.token.interval_lo, op.token.interval_hi))
        else: raise LinearTypestateError(f"Unknown op kind: {op.kind!r}")
    if live: raise LinearTypestateError(f"Unawaited (leaked) tokens: {sorted(live)}")
    for c2 in c2_by_grp.values():
        for i in range(1, len(c2)):
            if c2[i][0] != c2[i - 1][1]: raise LinearTypestateError(f"Non-contiguous ALG_C2_INTERVAL merge: {c2[i - 1]} -> {c2[i]}")
verify_linear_collective_tokens = lambda ops: _verify_linear_ops(ops, TokenOp.PUBLISH_TILE, TokenOp.AWAIT_COLLECTIVE, check_c2=True)
verify_linear_tokens = lambda ops: _verify_linear_ops(ops, TokenOp.ASYNC_LOAD, TokenOp.AWAIT_TOKEN, check_c2=False)
def verify_disjoint_aliases(slices: Sequence[AliasSlice]) -> None:
    for i, a in enumerate(slices):
        if a.live_end <= a.live_start or a.byte_len <= 0: raise LinearTypestateError(f"Invalid AliasSlice bounds: {a}")
        for b in slices[i + 1 :]:
            if a.space == b.space and a.byte_offset < b.byte_offset + b.byte_len and b.byte_offset < a.byte_offset + a.byte_len and a.live_start < b.live_end and b.live_start < a.live_end:
                raise LinearTypestateError(f"Conflicting live storage alias in {a.space}: {a.name} vs {b.name}")
def verify_solved_sync_edges(sync_edges: Sequence[SyncEdge], op_ids: Sequence[str]) -> None:
    try: _verify_sync_edges_bg(sync_edges, op_ids)
    except SyncTypestateError as exc: raise LinearTypestateError(str(exc)) from exc
@dataclass(frozen=True)
class StageFlowSlice:
    src_rank: int; dst_rank: int; src_page_base: int; strip_idx: int; path_ranks: tuple[int, ...]
    cable_indices: tuple[int, ...]; page_start: int; page_count: int; slot_id: int; bw_gbs: float
    relay_node_ids: tuple[int, ...] = ()
@dataclass(frozen=True)
class CollectiveStage:
    def __post_init__(self) -> None:
        object.__setattr__(self, "role", StageRole(self.role))
        object.__setattr__(self, "collective_kind", CollectiveAlgebra(self.collective_kind))

    stage_idx: int; role: StageRole; peer_mask: int; row_offset: int; row_count: int; skip_own_add: int
    strip_count: int; transport_mode: int; multipath: int; route_edges: tuple[dict[str, int], ...]; est_us: float
    tx_row_offset: int = 0; src_stage_idx: int = -1; own_stage_idx: int = -1; dst_is_final: bool = True; ring_slots_used: int = 0
    collective_kind: CollectiveAlgebra = CollectiveAlgebra.ALLREDUCE; shard_bytes: int = 0; shard_pages: int = 0; tx_pages: int = 0
    all_peer_masks: tuple[int, ...] = (); all_rx_row_offsets: tuple[int, ...] = (); all_tx_row_offsets: tuple[int, ...] = ()
    flow_slices: tuple[StageFlowSlice, ...] = (); root_rank: int = 0; src_rank: int = 0; dst_rank: int = 1; wire_codec: CodecExpr = ATOM_WIRE_BF16
    sync_contract: InterDieSyncContract = InterDieSyncContract()
    strip_axis: str = "row"
    producer_fused: bool = False
    chain_to_stage: int = -1
    rank_shard_bytes: tuple[int, ...] = ()
    rank_row_offsets: tuple[int, ...] = ()
    rank_shard_pages: tuple[int, ...] = ()
    rank_page_offsets: tuple[int, ...] = ()
    rank_row_counts: tuple[int, ...] = ()
    relay_ranks: tuple[int, ...] = ()
    routing_hypergraph: Any = None
    quotient_plan: Any = None
    discharged_crossing_transport: Any = None
    discharged_direct_ring_publish: Any = None
    discharged_chained_transfer: Any = None
    discharged_mixed_stratum_tp_plan: Any = None
    discharged_stage_participant_subset: Any = None
CollectiveStagePlan = CollectiveStage


@dataclass(frozen=True)
class CollectiveExecutionPlan:
    def __post_init__(self) -> None:
        object.__setattr__(self, "collective_kind", CollectiveAlgebra(self.collective_kind))

    stages: tuple[CollectiveStagePlan, ...]; est_us: float; bottleneck_node_id: int; strip_count: int
    participants: tuple[int, ...] = (); collective_kind: CollectiveAlgebra = CollectiveAlgebra.ALLREDUCE; world_size: int = 1
    in_bytes: int = 0; out_bytes: int = 0; elem_bytes: int = 2; row_bytes: int = 0; wire_codec: CodecExpr = ATOM_WIRE_BF16
    sync_contract: InterDieSyncContract = InterDieSyncContract()
    rank_row_counts: tuple[int, ...] = ()
    active_participants: tuple[int, ...] = ()
    contributors_mask: int = 0
    rank_shard_counts: tuple[int, ...] = ()
    routing_hypergraph: Any = None
    quotient_plan: Any = None
    discharged_crossing_transport: Any = None
    discharged_direct_ring_publish: Any = None
    discharged_chained_transfer: Any = None
    discharged_mixed_stratum_tp_plan: Any = None
    discharged_stage_participant_subset: Any = None
    compute_ranks: tuple[int, ...] = ()
    relay_ranks: tuple[int, ...] = ()
    requested_world_size: int = 0
    tp_candidates: tuple[TpRankCandidate, ...] = ()

@dataclass(frozen=True)
class TpRankCandidate:
    # Node IDs in communicator order. K extents are aligned to that order.
    participants: tuple[int, ...]
    compute_ranks: tuple[int, ...]
    relay_ranks: tuple[int, ...]
    rank_shard_counts: tuple[int, ...]
    cost_vector_us: tuple[float, float, float]  # makespan, compute, collective

@dataclass(frozen=True)
class StageParticipantSubsetPlan:
    active_participants: tuple[int, ...]
    dropped_participants: tuple[int, ...]
    contributors_mask: int
    rank_shard_counts: tuple[int, ...]
    active_compute_us: float
    active_comm_us: float
    active_makespan_us: float
    full_cluster_makespan_us: float
    speedup_vs_full: float

@dataclass(frozen=True)
class CrossingEpilogueFusion:
    transfer_op_id: str; out_edge: str
    res_in_edge: str | None = None; res_out_edge: str | None = None; res_op_id: str | None = None
    emit_res_out: bool = False; norm_gamma_edge: str | None = None; norm_op_id: str | None = None
    norm_cols: int = 0; norm_eps: float = 1e-6; est_saved_us: float = 0.0

@dataclass(frozen=True)
class OpConcurrencyPlan:
    op_id: str; stream_id: int = 0; barrier_before: bool = False; self_sync_prev: bool = False
    wait_streams: tuple[int, ...] = (); edge_reads: tuple[str | BufferRef, ...] = (); edge_writes: tuple[str | BufferRef, ...] = ()
    absorbed_into: str | None = None

@dataclass(frozen=True)
class OuterAxisFissionPlan:
    enabled: bool; fission_factor: int; outer_extent: int; slice_extents: tuple[int, ...]
    working_set_bytes: int; cache_cap_bytes: int; cache_bw_gbs: float
    baseline_us: float; pipelined_us: float; speedup: float
    stage_transfer_ids: tuple[str, ...] = (); reason: str = ""
    epoch_bounds: tuple[tuple[int, int], ...] = ()

class ExecutionTransport(str, Enum):
    PERSISTENT_MEGAKERNEL = "persistent_megakernel"
    PERSISTENT_ICB = "persistent_icb"
    DIRECT_CB = "direct_cb"
    HOST_SEGMENTED = "host_segmented"

class TriggerSource(str, Enum):
    CPU_SLC_DOORBELL = "cpu_slc_doorbell"
    RDMA_EPOCH = "rdma_epoch"
    AUTONOMOUS_LOOP = "autonomous_loop"

@dataclass(frozen=True)
class PersistentKernelPlan:
    grid_tgs: int
    num_subgroups: int
    threads_per_tg: int
    op_tile_shapes: tuple[tuple[str, int, int, int], ...]
    est_total_us: float
    max_coresident_tgs: int
    active_domains: int = 1
    domain_tg_counts: tuple[int, ...] = ()
    domain_partitioned: bool = False
    execution_mode: KernelExecutionMode = KernelExecutionMode.SINGLE_DOMAIN
    domain_split_mode: DomainSplitMode = DomainSplitMode.NONE
    cross_domain_edges: tuple[str, ...] = ()
    sync_mode: str = "domain"
    domain_binding_recipe: DomainBindingRecipe = DomainBindingRecipe.NONE
    domain_binding_ids: tuple[int, ...] = ()
    coherent_access_volatile: bool = True
    entry_probe_required: bool = False

@dataclass(frozen=True)
class ExecutionLoweringPlan:
    transport: ExecutionTransport
    trigger: TriggerSource
    watchdog_budget_us: float
    batch_window_steps: int
    icb_barrier_mask: tuple[bool, ...]
    est_step_compute_us: float
    est_dispatch_overhead_us: float
    est_trigger_overhead_us: float
    uses_indirect_dispatch: bool
    has_host_coprocessor: bool
    num_streams: int
    persistent_kernel_plan: PersistentKernelPlan | None = None

@dataclass(frozen=True)
class DagExecutionSchedule:
    op_plans: Mapping[str, OpConcurrencyPlan]
    crossing_fusions: Mapping[str, CrossingEpilogueFusion]
    absorbed_ops: Mapping[str, str]
    concurrent_overlaps: int
    fission_plan: OuterAxisFissionPlan | None = None
    total_est_saved_us: float = 0.0
    lowering_plan: ExecutionLoweringPlan | None = None
    est_makespan_us: float = 0.0
    quotient_overlap_us: float = 0.0
    quotient_release_deps: tuple[tuple[str, str, int], ...] = ()


@dataclass(frozen=True)
class StratumRankAssignment:
    """Disjoint rank-subgroup assignment for a single stratum of a multi-stratum ``BlockSplitSum``."""
    stratum_name: str; k_width: int; codec: CodecExpr; is_homomorphic: bool
    participants: tuple[int, ...]; wire_codec: CodecExpr
    compute_us: float; intra_comm_us: float; total_stratum_us: float
    collective_plan: Optional[CollectiveExecutionPlan] = None

    k_start: int = 0
    source_indices: tuple[int, ...] = ()

    @property
    def source_columns(self) -> Sequence[int]:
        return self.source_indices or range(self.k_start, self.k_start + self.k_width)


@dataclass(frozen=True)
class StratumPlacementPlan:
    """Heterogeneous stratum-to-rank-group partition minimizing makespan across mixed homomorphic/non-homomorphic strata."""
    assignments: tuple[StratumRankAssignment, ...]
    merge_comm_us: float; partitioned_est_us: float; uniform_est_us: float
    use_partitioned: bool; speedup: float; total_ranks: int
    partitioned_candidate: tuple[StratumRankAssignment, ...] = ()
    bound_collective: CollectiveExecutionPlan | None = None
    rank_intervals: tuple[tuple[int, int, int], ...] = ()

    def rank_columns(self, participant: int):
        """Intersect the selected contiguous K shards with each codec permutation."""
        for nid, lo, hi in self.rank_intervals:
            if nid == participant:
                for a in self.assignments:
                    start = max(lo - a.k_start, 0)
                    end = min(hi - a.k_start, a.k_width)
                    if start < end:
                        yield a, a.source_columns[start:end]
def _round_robin_partner(group_size: int, round_idx: int, pos: int) -> Optional[int]:
    g, t, p = int(group_size), int(round_idx), int(pos)
    if g <= 1: return None
    return (None if p == t else (2 * t - p) % g) if (g & 1) else (t if p == g - 1 else (g - 1 if p == t else (2 * t - p) % (g - 1)))
def _enumerate_divisor_chains(world_size: int, max_depth: int = 0) -> list[tuple[int, ...]]:
    chains: list[tuple[int, ...]] = [()]
    eff_depth = int(max_depth) if int(max_depth) > 0 else max(1, int(world_size).bit_length())
    def _rec(rem: int, pref: tuple[int, ...], dl: int) -> None:
        for g in range(2, rem // 2 + 1) if (rem >= 4 and dl > 0) else ():
            if rem % g == 0 and (k := rem // g) >= 2:
                chains.append(nxt := pref + (g,))
                if dl > 1 and k >= 4: _rec(k, nxt, dl - 1)
    if world_size >= 4 and eff_depth > 1: _rec(int(world_size), (), max(1, eff_depth - 1))
    return chains


_BNB_NODE_BUDGET = 16384


def _broadcast_1hop_phases(ws: int, root: int, direct_bw: Mapping[tuple[int, int], float], *, max_nodes: int = _BNB_NODE_BUDGET) -> list[list[tuple[int, int]]]:
    """Minimum-phase 1-hop broadcast tree covering all ``ws`` ranks from ``root`` via budgeted B&B."""
    have, full, phases = 1 << int(root), (1 << ws) - 1, []
    while have != full:
        srcs = [u for u in range(ws) if (have >> u) & 1]
        dsts = [v for v in range(ws) if not ((have >> v) & 1)]
        edges = [(u, v, bw) for u in srcs for v in dsts if (bw := direct_bw.get((u, v), 0.0)) > 0.0]
        if not edges: return []
        adj: dict[int, list[tuple[int, float]]] = {}
        for u, v, bw in edges: adj.setdefault(u, []).append((v, bw))
        for u in adj: adj[u].sort(key=lambda x: (-x[1], x[0]))
        act_srcs = sorted(adj, key=lambda u: (-adj[u][0][1], u))
        best_sc: tuple[int, float, float] | None = None
        best_m: list[tuple[int, int]] = []
        chosen: list[tuple[int, int]] = []
        expansions = 0
        def _dfs(si: int, used_v: int, mb: float, sb: float) -> None:
            nonlocal best_sc, best_m, expansions
            if expansions >= max_nodes and best_sc is not None: return
            if si >= len(act_srcs):
                if chosen:
                    sc = (len(chosen), mb, sb)
                    if best_sc is None or sc > best_sc: best_sc, best_m = sc, list(chosen)
                return
            if best_sc is not None and len(chosen) + (len(act_srcs) - si) < best_sc[0]: return
            expansions += 1
            u = act_srcs[si]
            for v, bw in adj[u]:
                if (used_v >> v) & 1: continue
                chosen.append((u, v))
                _dfs(si + 1, used_v | (1 << v), min(mb, bw), sb + bw)
                chosen.pop()
            _dfs(si + 1, used_v, mb, sb)
        _dfs(0, 0, math.inf, 0.0)
        if not best_m: return []
        phases.append(best_m)
        for _u, v in best_m: have |= 1 << v
    return phases

def _laminar_1hop_phases(ws: int, direct_bw: Mapping[tuple[int, int], float], *, max_nodes: int = _BNB_NODE_BUDGET) -> list[list[tuple[int, int, str]]]:
    """Minimum-phase 1-hop laminar matching decomposition covering all ``ws`` ranks via budgeted branch-and-bound."""
    def _is_lam(ms: Sequence[int]) -> bool:
        d = tuple(set(ms))
        return all((a & b) in (0, a, b) for i, a in enumerate(d) for b in d[i + 1 :])

    known, full, phases = [1 << i for i in range(ws)], (1 << ws) - 1, []
    while any(k != full for k in known):
        cands: list[tuple[int, int, str, int, float]] = []
        for u in range(ws):
            ku = known[u]
            for v in range(u + 1, ws):
                kv = known[v]
                if ku == kv: continue
                inter = ku & kv
                if inter == 0 and (b_uv := direct_bw.get((u, v), 0.0)) > 0.0 and (b_vu := direct_bw.get((v, u), 0.0)) > 0.0:
                    cands.append((u, v, "sym", ku.bit_count() + kv.bit_count(), min(b_uv, b_vu)))
                elif inter == ku and (b_vu := direct_bw.get((v, u), 0.0)) > 0.0:
                    cands.append((u, v, "v2u", kv.bit_count() - ku.bit_count(), b_vu))
                elif inter == kv and (b_uv := direct_bw.get((u, v), 0.0)) > 0.0:
                    cands.append((u, v, "u2v", ku.bit_count() - kv.bit_count(), b_uv))
        if not cands: return []
        cands.sort(key=lambda c: (-c[3], 0 if c[2] == "sym" else 1, -c[4], c[0], c[1]))
        adj: list[list[int]] = [[] for _ in range(ws)]
        max_u_gain = [0] * ws
        for idx, c in enumerate(cands):
            adj[c[0]].append(idx)
            if c[3] > max_u_gain[c[0]]: max_u_gain[c[0]] = c[3]
        best_k: tuple[int, int, float, float] | None = None
        best_p: list[int] = []
        chosen: list[int] = []
        expansions = 0
        def _dfs(ui: int, used: int, ck: list[int], tg: int, ns: int, mb: float, sb: float) -> None:
            nonlocal best_k, best_p, expansions
            if expansions >= max_nodes and best_k is not None: return
            while ui < ws and (used & (1 << ui)): ui += 1
            if ui >= ws:
                if chosen and _is_lam(ck):
                    k = (tg, ns, mb, sb)
                    if best_k is None or k > best_k: best_k, best_p = k, list(chosen)
                return
            rem_ub = sum(max_u_gain[r] for r in range(ui, ws) if not (used & (1 << r)))
            if best_k is not None and tg + rem_ub < best_k[0]: return
            expansions += 1
            for ci in adj[ui]:
                u, v, md, g, bw = cands[ci]
                if used & (1 << v): continue
                ou, ov = ck[u], ck[v]
                if md == "sym": ck[u] = ck[v] = ou | ov
                elif md == "v2u": ck[u] = ov
                else: ck[v] = ou
                if _is_lam(ck):
                    chosen.append(ci)
                    _dfs(ui + 1, used | (1 << u) | (1 << v), ck, tg + g, ns + (md == "sym"), min(mb, bw), sb + bw)
                    chosen.pop()
                ck[u], ck[v] = ou, ov
            _dfs(ui + 1, used, ck, tg, ns, mb, sb)
        _dfs(0, 0, list(known), 0, 0, math.inf, 0.0)
        pick = [(cands[i][0], cands[i][1], cands[i][2]) for i in best_p]
        if not pick: return []
        phases.append(pick)
        for u, v, md in pick:
            if md == "sym": known[u] = known[v] = known[u] | known[v]
            elif md == "v2u": known[u] = known[v]
            else: known[v] = known[u]
    return phases


def solve_fabric_rank_permutation(fabric: InterconnectFabric, participants: Sequence[Placement] | Sequence[int], *, max_nodes: int = _BNB_NODE_BUDGET) -> tuple[tuple[int, ...], float]:
    """Find physical node permutation maximizing bottleneck BW and minimizing hop latency via budgeted B&B."""
    nodes = [int(p.node_id) if isinstance(p, Placement) else int(p) for p in participants]
    ws = len(nodes)
    if ws <= 2: return tuple(nodes), 1.0
    dir_bw: dict[tuple[int, int], float] = {}
    dir_lat: dict[tuple[int, int], float] = {}
    for lk in fabric.links:
        if not lk.is_intra_node:
            k = (int(lk.src_node), int(lk.dst_node))
            dir_bw[k] = dir_bw.get(k, 0.0) + float(lk.effective_bw_gbs())
            dir_lat[k] = min(dir_lat.get(k, float("inf")), float(lk.latency_us))
    sym = lambda u, v: min(dir_bw.get((u, v), 0.0), dir_bw.get((v, u), 0.0))
    slat = lambda u, v: max(dir_lat.get((u, v), 1e6), dir_lat.get((v, u), 1e6)) if sym(u, v) > 0.0 else 1e6
    nbrs = [sorted((j for j in range(ws) if j != i), key=lambda j: (-1 if sym(nodes[i], nodes[j]) > 0.0 else 0, slat(nodes[i], nodes[j]), -sym(nodes[i], nodes[j]), j)) for i in range(ws)]
    max_inc = [max((sym(nodes[i], nodes[j]) for j in range(ws) if j != i), default=0.0) for i in range(ws)]
    min_inc_lat = [min((slat(nodes[i], nodes[j]) for j in range(ws) if j != i), default=1e6) for i in range(ws)]
    best_sc: tuple[int, float, float, float] | None = None
    best_ord: list[int] = []
    path = [0]
    expansions = 0
    def _bnb(cur: int, visited: int, cur_min: float, cur_sum: float, cur_lat: float) -> None:
        nonlocal best_sc, best_ord, expansions
        if expansions >= max_nodes and best_sc is not None: return
        if len(path) == ws:
            close_w = sym(nodes[cur], nodes[0])
            close_l = slat(nodes[cur], nodes[0])
            mb = min(cur_min, close_w)
            sc = (1 if mb > 0.0 else 0, round(mb, 6), round(-(cur_lat + close_l), 4), round(cur_sum + close_w, 6))
            if best_sc is None or sc > best_sc: best_sc, best_ord = sc, list(path)
            return
        if best_sc is not None:
            ub_min = cur_min
            ub_sum = cur_sum + max_inc[cur]
            lb_lat = cur_lat + min_inc_lat[cur]
            for j in range(ws):
                if not (visited & (1 << j)):
                    if max_inc[j] < ub_min: ub_min = max_inc[j]
                    ub_sum += max_inc[j]
                    lb_lat += min_inc_lat[j]
            if (1 if ub_min > 0.0 else 0, round(ub_min, 6), round(-lb_lat, 4), round(ub_sum, 6)) <= best_sc: return
        expansions += 1
        for nxt in nbrs[cur]:
            if visited & (1 << nxt): continue
            w = sym(nodes[cur], nodes[nxt])
            nmin = w if w < cur_min else cur_min
            if best_sc is not None and (1 if nmin > 0.0 else 0, round(nmin, 6)) < (best_sc[0], best_sc[1]): continue
            path.append(nxt)
            _bnb(nxt, visited | (1 << nxt), nmin, cur_sum + w, cur_lat + slat(nodes[cur], nodes[nxt]))
            path.pop()
    _bnb(0, 1, math.inf, 0.0, 0.0)
    best_p = tuple(nodes[i] for i in best_ord)
    return best_p, float(best_sc[1] if best_sc is not None else 0.0)

def _partition_ranks_balanced(rank_subset: tuple[int, ...], group_size: int, p_eps: Sequence[Any], dir_bw: Mapping[tuple[Any, Any], float], flow_fn: Any, *, max_nodes: int = _BNB_NODE_BUDGET) -> tuple[tuple[int, ...], ...]:
    m, g, items = len(rank_subset), int(group_size), tuple(sorted(int(r) for r in rank_subset)); k = m // g
    _pd = lambda a, b: 0.5 * (dir_bw.get((p_eps[a], p_eps[b]), 0.0) + dir_bw.get((p_eps[b], p_eps[a]), 0.0))
    _pf = lambda a, b: 0.0 if a == b else float(flow_fn(p_eps[a], p_eps[b]))
    pd_mat = {(a, b): _pd(a, b) for a in items for b in items if a != b}
    pf_mat = {(a, b): _pf(a, b) for a in items for b in items if a != b}
    edges_per_g = (g * (g - 1)) // 2
    def _sc(grps: Sequence[Sequence[int]]) -> tuple[float, float, float]:
        gds = [sum(pd_mat[(gr[i], gr[j])] for i in range(len(gr)) for j in range(i + 1, len(gr))) for gr in grps]
        return (round(sum(gds), 6), round(min(gds), 6), round(sum(pf_mat[(gr[i], gr[j])] for gr in grps for i in range(len(gr)) for j in range(i + 1, len(gr))), 6))
    best_g: list[list[int]] | None = None
    best_s = (-1.0, -1.0, -1.0)
    expansions = 0
    acc: list[list[int]] = []
    def _part_bnb(rem: tuple[int, ...], cur_sum: float, cur_min: float) -> None:
        nonlocal best_g, best_s, expansions
        if expansions >= max_nodes and best_g is not None: return
        if not rem:
            if (s := _sc(acc)) > best_s: best_s, best_g = s, [list(gr) for gr in acc]
            return
        if best_g is not None and edges_per_g > 0:
            rem_edges = sorted((pd_mat[(rem[i], rem[j])] for i in range(len(rem)) for j in range(i + 1, len(rem))), reverse=True)
            ub_sum = cur_sum + sum(rem_edges[: (len(rem) // g) * edges_per_g])
            if round(ub_sum, 6) < best_s[0]: return
        expansions += 1
        head, tail = rem[0], rem[1:]
        cand_pool = sorted(tail, key=lambda r: (-pd_mat[(head, r)], -pf_mat[(head, r)], r))
        for ch in combinations(cand_pool, g - 1):
            gr = [head, *ch]
            gd = sum(pd_mat[(gr[i], gr[j])] for i in range(g) for j in range(i + 1, g))
            cs = set(ch)
            acc.append(gr)
            _part_bnb(tuple(x for x in tail if x not in cs), cur_sum + gd, min(cur_min, gd))
            acc.pop()
            if expansions >= max_nodes and best_g is not None: return
    _part_bnb(items, 0.0, math.inf)
    if not best_g: raise AssertionError("No balanced partition found")
    ordered, cohorts = [tuple(sorted(best_g[0]))], [[r] for r in sorted(best_g[0])]
    for cg_t in (tuple(sorted(g_)) for g_ in best_g[1:]):
        pos_cands = [sorted(((min(pf_mat[(r, u)] for u in cohorts[p]), sum(pf_mat[(r, u)] for u in cohorts[p]), r) for r in cg_t), key=lambda x: (-x[0], -x[1], x[2])) for p in range(g)]
        max_pos_min = [pos_cands[p][0][0] for p in range(g)]
        best_cp_s: tuple[float, float] | None = None
        best_cp: tuple[int, ...] = cg_t
        asg_cur: list[int] = []
        used_r: set[int] = set()
        a_exp = 0
        def _align_bnb(p: int, c_min: float, c_sum: float) -> None:
            nonlocal best_cp_s, best_cp, a_exp
            if a_exp >= max_nodes and best_cp_s is not None: return
            if p == g:
                sc = (round(c_min, 6), round(c_sum, 6))
                if best_cp_s is None or sc > best_cp_s: best_cp_s, best_cp = sc, tuple(asg_cur)
                return
            if best_cp_s is not None:
                ub_min = min(c_min, min(max_pos_min[q] for q in range(p, g)))
                ub_sum = c_sum + sum(max_pos_min[q] for q in range(p, g))
                if (round(ub_min, 6), round(ub_sum, 6)) <= best_cp_s: return
            a_exp += 1
            for mn, _sm, r in pos_cands[p]:
                if r in used_r: continue
                nmin = mn if mn < c_min else c_min
                if best_cp_s is not None and round(nmin, 6) < best_cp_s[0]: continue
                used_r.add(r); asg_cur.append(r)
                _align_bnb(p + 1, nmin, c_sum + mn)
                asg_cur.pop(); used_r.remove(r)
        _align_bnb(0, math.inf, 0.0)
        ordered.append(best_cp)
        for p in range(g): cohorts[p].append(best_cp[p])
    return tuple(ordered)

def _slice_pages_proportional(pg0: int, pg1: int, weights: Sequence[float], tie_seed: int = 0) -> list[tuple[int, int, int]]:
    """Slice ``[pg0, pg1)`` across paths proportionally to ``weights`` (4-page blocks when sufficient pages exist, 1-page blocks otherwise)."""
    n, k = pg1 - pg0, len(weights)
    if n <= 0 or k <= 0: return []
    if k == 1 or n <= 4:
        max_w = max(weights); best = [i for i, w in enumerate(weights) if w >= max_w - 1e-9]
        return [(best[tie_seed % len(best)], pg0, n)]
    ws_pos = [max(1e-9, float(w)) for w in weights]
    blk = 4 if n >= 4 * k else 1
    n_blocks = (n + blk - 1) // blk
    if n_blocks <= k:
        alloc = [0] * k
        for idx in sorted(range(k), key=lambda i: (-weights[i], (i - tie_seed) % k))[:n_blocks]: alloc[idx] = 1
    else:
        tot_w = sum(ws_pos); exact = [n_blocks * (w / tot_w) for w in ws_pos]; alloc = [int(math.floor(x)) for x in exact]
        for i in sorted(range(k), key=lambda j: (-(exact[j] - alloc[j]), -weights[j], j))[: n_blocks - sum(alloc)]: alloc[i] += 1
    out, cur = [], pg0
    for i, nb in enumerate(alloc):
        if nb > 0 and cur < pg1 and (cnt := min(pg1 - cur, nb * blk)) > 0: out.append((i, cur, cnt)); cur += cnt
    return out

def _build_stage_flow_slices(
    fabric: InterconnectFabric, p_eps: Sequence[Any], flow_pairs: Sequence[tuple[int, ...]], *,
    shard_pages: int, strip_count: int, multipath: int, stage_idx: int, use_dev: bool,
) -> tuple[StageFlowSlice, ...]:
    """Lower exact Edmonds-Karp ``fabric.max_flow_paths`` decomposition into deterministic ``StageFlowSlice``s."""
    if not flow_pairs or shard_pages <= 0: return ()
    use_dom = bool(use_dev and p_eps and isinstance(p_eps[0], (tuple, list)) and len(p_eps[0]) >= 3)
    ep_to_rank = {ep: r for r, ep in enumerate(p_eps)}
    dir_links: dict[tuple[Any, Any], list[InterconnectLink]] = {}
    all_eps: set[Any] = set()
    for lk in fabric.links:
        if use_dev or not lk.is_intra_node:
            u, v = _ep(lk, use_dev, False, use_dom), _ep(lk, use_dev, True, use_dom)
            all_eps |= {u, v}
            dir_links.setdefault((u, v), []).append(lk)
    non_part_eps = frozenset(all_eps - frozenset(p_eps))
    link_cable_idx = {(u, v, lk.link_id): ci for (u, v), lks in dir_links.items() for ci, lk in enumerate(sorted(lks, key=lambda x: x.link_id))}
    path_cache: dict[tuple[int, int, int], list[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], float]]] = {}
    def _paths_for(sr: int, dr: int) -> list[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], float]]:
        ck = (sr, dr, int(multipath != 0))
        if ck not in path_cache:
            raw = next(
                (p for mh, fb in ((4, non_part_eps), (8, non_part_eps), (8, frozenset()))
                 if (p := fabric.max_flow_paths([p_eps[sr]], [p_eps[dr]], max_hops=mh, forbidden_nodes=fb, include_intra_node=use_dev))),
                (),
            )
            if not raw: raise LinearTypestateError(f"No directed fabric path from rank {sr} ({p_eps[sr]}) to rank {dr} ({p_eps[dr]}) in {fabric.fabric_id!r}")
            sel = [x for x in raw if len(x[0]) == min(len(p) for p, _ in raw)] if multipath == 0 else list(raw)
            parsed_paths: list[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], float]] = []
            for pth, bw in sel:
                p_r = (sr, *(ep_to_rank[v] for lk in pth if (v := _ep(lk, use_dev, True, use_dom)) in ep_to_rank))
                c_i = tuple(link_cable_idx[(_ep(lk, use_dev, False, use_dom), _ep(lk, use_dev, True, use_dom), lk.link_id)] for lk in pth)
                r_nids = tuple(int(lk.dst_node) for lk in pth[:-1])
                parsed_paths.append((p_r, c_i, r_nids, float(bw)))
            path_cache[ck] = parsed_paths
        return path_cache[ck]
    sc = max(1, int(strip_count)); out = []
    for fp in flow_pairs:
        s_r, d_r, src_pg_base = int(fp[0]), int(fp[1]), int(fp[2])
        pair_pgs = int(fp[3]) if len(fp) >= 4 else int(shard_pages)
        if pair_pgs <= 0:
            continue
        paths, slot_cur = _paths_for(s_r, d_r), 0; weights = [bw for _, _, _, bw in paths]
        eff_sc = min(sc, pair_pgs)
        pps = max(1, pair_pgs // eff_sc)
        for st in range(eff_sc):
            for pi, spg, npg in _slice_pages_proportional(st * pps, pair_pgs if st == eff_sc - 1 else (st + 1) * pps, weights, tie_seed=stage_idx):
                p_ranks, c_idxs, r_nids, bw = paths[pi]
                out.append(StageFlowSlice(s_r, d_r, src_pg_base, st, p_ranks, c_idxs, spg, npg, slot_cur, bw, relay_node_ids=r_nids))
                slot_cur += 1
    return tuple(out)

def _wire_codec_shard_pages(raw_bytes: int, elem_bytes: int, wire_codec: CodecExpr, page_bytes: int) -> int:
    wc = wire_codec
    if is_compressed_wire_codec(wc):
        bpp = resolve_wire_page_spec(wc, page_bytes=max(1, int(page_bytes)))[0]
        return max(1, (max(1, (max(1, int(raw_bytes) // max(1, int(elem_bytes))) + 63) // 64) + bpp - 1) // bpp)
    return max(1, (max(1, int(raw_bytes)) + max(1, int(page_bytes)) - 1) // max(1, int(page_bytes)))

def solve_collective_execution_plan(
    *, rows: int, cols: int, elem_bytes: int, wire_ratio: float, is_packed_wire: bool, grid_row: int,
    producer_compute_us: float, fabric: InterconnectFabric, participants: Sequence[Placement], rank: int = 0,
    node_arches: Optional[Mapping[int, NodeArch]] = None, dma_caps: Optional[DmaDriverCaps] = None,
    remaining_ring_slots: int = 1024,
    pages_per_frame_override: Optional[int] = None, producer_k: int = 0, producer_bpe: float = 8.5,
    collective_kind: CollectiveAlgebra = CollectiveAlgebra.ALLREDUCE, root_rank: int = 0, src_rank: int = 0, dst_rank: int = 1,
    in_bytes: Optional[int] = None, out_bytes: Optional[int] = None,
    wire_codec: CodecExpr = ATOM_WIRE_BF16, grid_col: int = 1, producer_fused_stage0: bool = False,
    rank_shard_rows: Optional[Sequence[int]] = None,
    relay_ranks: Sequence[int] = (),
    monoid_kind: MonoidKind | None = None,
    combine_ir: Any = None,
    wire_codec_expr: CodecExpr | None = None,
    full_tensor_stages: bool = False,
) -> CollectiveExecutionPlan:
    """Backend-agnostic AOT collective & streaming-tile polytope solver for any world size W >= 2."""
    ck, wc_norm = CollectiveAlgebra(collective_kind or CollectiveAlgebra.ALLREDUCE).canonical, wire_codec_expr or wire_codec
    is_comp_wc, eb = is_compressed_wire_codec(wc_norm), max(1, int(elem_bytes))
    ws, pn, my_r = len(participants), [int(p.node_id) for p in participants], max(0, min(int(rank), max(0, len(participants) - 1)))
    row_bytes_v = max(1, int(cols) * eb)
    tot_in_b = int(in_bytes) if in_bytes is not None else max(1, int(rows) * row_bytes_v)
    tot_out_b = int(out_bytes) if out_bytes is not None else tot_in_b
    stage_sync = InterDieSyncContract()
    from .hardware_model import allocate_heterogeneous_blocks_minmax
    raw_shares = [max(1e-6, float(fabric.node_share(nid))) for nid in pn]
    has_hetero_shares = bool(getattr(fabric, "node_shares", ())) and (max(raw_shares) - min(raw_shares) > 1e-6)
    explicit_ragged = rank_shard_rows is not None and len(rank_shard_rows) == ws and sum(max(0, int(x)) for x in rank_shard_rows) > 0
    if explicit_ragged and rank_shard_rows is not None:
        rank_row_counts = tuple(max(0, int(x)) for x in rank_shard_rows)
    elif ws > 1 and rows > 0 and has_hetero_shares:
        rank_row_counts = tuple(allocate_heterogeneous_blocks_minmax(raw_shares, [max(1, int(rows))] * ws, max(1, int(rows))))
    else:
        quotient, tail = divmod(int(rows), max(1, ws))
        rank_row_counts = tuple(quotient + (r < tail) for r in range(ws))
    switch_ranks: frozenset[int] = frozenset(int(r) for r in relay_ranks if 0 <= int(r) < ws) | (
        frozenset(r for r, rc in enumerate(rank_row_counts) if int(rc) == 0) if explicit_ragged else frozenset()
    )
    switch_ranks_tup = tuple(sorted(switch_ranks))
    def _annotate_stages(sts: tuple[CollectiveStagePlan, ...], base_us: float) -> tuple[tuple[CollectiveStagePlan, ...], float]:
        if not sts: return sts, base_us
        out_l = list(sts)
        kick_save = min((float(a.launch_alpha_us) for a in p_arches), default=(float(my_arch.launch_alpha_us) if my_arch is not None else 2.0))
        saved = 0.0
        if producer_fused_stage0 and out_l[0].tx_row_offset == 0 and any(fs.src_rank == my_r for fs in out_l[0].flow_slices):
            out_l[0] = replace(out_l[0], producer_fused=True)
        for i in range(len(out_l) - 1):
            sa, sb = out_l[i], out_l[i + 1]
            sa_rx = any(fs.dst_rank == my_r for fs in sa.flow_slices)
            sb_tx = any(fs.src_rank == my_r for fs in sb.flow_slices)
            can_chain_shape = (not sa.dst_is_final) and sa.row_offset == sb.tx_row_offset and sa.shard_bytes == sb.shard_bytes and sa.wire_codec == sb.wire_codec and sa.shard_pages == sb.tx_pages
            if not full_tensor_stages and sa_rx and sb_tx and can_chain_shape:
                out_l[i] = replace(sa, chain_to_stage=i + 1)
            # Only discount global makespan when chaining is rank-invariant across every stage-(i+1) sender
            # so all ranks in 0..ws-1 select the exact same collective schedule.
            if not full_tensor_stages and can_chain_shape and sb.flow_slices:
                rx_set = {int(fs.dst_rank) for fs in sa.flow_slices}
                tx_set = {int(fs.src_rank) for fs in sb.flow_slices}
                if tx_set and tx_set.issubset(rx_set):
                    saved += kick_save
        return tuple(out_l), round(max(0.0, base_us - saved), 4)
    my_arch = None
    _steiner_cache: dict[str, Any] = {}
    def _resolve_steiner(kind: str) -> Any:
        if ws < 1:
            return None
        cached = _steiner_cache.get(kind)
        if cached is not None:
            return cached
        from .algebra import (
            AFFINE_SCAN_COMBINE_IR,
            MATRIX_SCAN_COMBINE_IR,
            ONLINE_SOFTMAX_COMBINE_IR,
            SUM_COMBINE_IR,
            WELFORD_COMBINE_IR,
            MonoidCombineIR as _MCIR,
        )
        from .tile_morphism_ir import (
            Locus as _TMLocus,
            MonoidSpecLaw as _MonLaw,
            solve_steiner_placement_and_routing as _solve_steiner,
        )
        loci_p = tuple(_TMLocus(node_id=int(p.node_id), device_id=int(p.device_id)) for p in participants)
        fab_links = tuple(
            (
                _TMLocus(node_id=int(lk.src_node), device_id=int(lk.src_device)),
                _TMLocus(node_id=int(lk.dst_node), device_id=int(lk.dst_device)),
                float(lk.effective_bw_gbs()),
                float(lk.latency_us),
                str(getattr(lk, "link_id", "") or f"{lk.transport}_n{lk.src_node}_to_n{lk.dst_node}"),
            )
            for lk in getattr(fabric, "links", ())
        )
        from .algebra import BUILTIN_COMBINE_IRS
        mk = MonoidKind(monoid_kind) if monoid_kind else CollectiveAlgebra(kind).default_monoid
        c_ir = combine_ir if isinstance(combine_ir, _MCIR) else (
            None if mk is MonoidKind.OVERWRITE else BUILTIN_COMBINE_IRS.get(mk)
        )
        mon_law: _MonLaw[Any] | None = _MonLaw.from_combine_ir(c_ir) if c_ir is not None else None
        wc_ce = wc_norm
        rhg_sol = _solve_steiner(
            loci_p, fab_links, demand_mode=kind, payload_bytes=max(1, tot_in_b),
            wire_codec=wc_ce, monoid=mon_law,
            root_rank=int(root_rank) % ws if ws > 0 else 0,
            src_rank=int(src_rank) % ws if ws > 0 else 0,
            dst_rank=int(dst_rank) % ws if ws > 0 else 0,
            scan_direction=ScanDirection.REVERSE if kind in (CollectiveAlgebra.SUFFIX_SCAN, CollectiveAlgebra.AFFINE_SCAN_REV, CollectiveAlgebra.MATRIX_SCAN_REV) else ScanDirection.FORWARD,
        )
        _steiner_cache[kind] = rhg_sol
        return rhg_sol

    def _plan(sts: tuple[CollectiveStagePlan, ...], eu: float, bn: int, sc: int, kind: str) -> CollectiveExecutionPlan:
        from .tile_morphism_ir import solve_sync_group_quotient as _solve_q
        ann_sts, ann_us = _annotate_stages(sts, eu)
        s0_ax = str(ann_sts[0].strip_axis) if ann_sts else "row"
        pref_ax: Any = s0_ax if s0_ax in ("row", "col", "2d") else "auto"
        q_plan = _solve_q(
            max(1, int(grid_row)), max(1, int(grid_col)),
            target_groups=max(1, int(sc)), prefer_axis=pref_ax,
            ragged_group_extents=rank_row_counts if (explicit_ragged and len(rank_row_counts) == ws) else None,
        )
        rhg_sol = _resolve_steiner(kind)
        rhg_obj = rhg_sol.hypergraph if rhg_sol is not None else None
        ann_sts_q = tuple(
            replace(s, routing_hypergraph=(s.routing_hypergraph if s.routing_hypergraph is not None else rhg_obj), quotient_plan=q_plan)
            for s in ann_sts
        )
        return CollectiveExecutionPlan(
            ann_sts_q, ann_us, bn, sc, tuple(pn), kind, ws, tot_in_b, tot_out_b, eb, row_bytes_v,
            wire_codec=wc_norm, sync_contract=stage_sync, rank_row_counts=rank_row_counts,
            routing_hypergraph=rhg_obj, quotient_plan=q_plan,
            compute_ranks=tuple(nid for i, nid in enumerate(pn) if i not in switch_ranks),
            relay_ranks=tuple(pn[i] for i in switch_ranks_tup), requested_world_size=ws,
        )
    if ws <= 1 or rows <= 0 or cols <= 0: return _plan((), 0.0, pn[0] if pn else 0, 1, ck)
    caps = _resolve_fabric_dma_caps(fabric, dma_caps)
    pbytes, bstride, gslots, mstrips, rem_sl0 = max(1, int(caps.page_bytes)), max(1, int(caps.bulk_stride_pages)), max(1, int(caps.gen_slots)), max(1, int(caps.max_row_strips)), max(0, int(remaining_ring_slots))
    arches = {**dict(getattr(fabric, "node_arches", None) or {}), **({int(k): v for k, v in node_arches.items()} if node_arches else {})}
    bn_nid, bn_c, p_arches, p_codec = pn[0], -1.0, [], CodecStructure(bpe_payload=float(producer_bpe))
    tot_sh = max(1e-9, sum(raw_shares))
    for ri, nid in enumerate(pn):
        if (a := arches.get(nid)) is not None:
            p_arches.append(a)
            n_r = max(1, int(round(float(cols) * (raw_shares[ri] / tot_sh)))) if has_hetero_shares else max(1, int(cols))
            if (eu := float(derive_local_linear_cost(a, p_codec, max(1, int(rows)), n_r, max(1, int(producer_k or cols))).time_us)) > bn_c: bn_c, bn_nid = eu, nid
    comp_us, min_fq = max(0.0, float(producer_compute_us)) or (bn_c if producer_k > 0 and bn_c > 0.0 else 0.0), max((max(1, int(a.fwht_quantum)) for a in p_arches), default=64)
    my_arch = arches.get(pn[my_r]); my_df = my_arch.die_fabric if my_arch is not None else DieFabricCaps()
    stage_sync = solve_inter_die_overlap(my_arch, t_comp_us=comp_us, cross_die_bytes=float(tot_in_b), grid_tgs=max(1, int(grid_row)), spans_domains=True) if my_arch is not None else InterDieSyncContract()
    use_dom = (len({(int(p.node_id), int(p.device_id)) for p in participants}) < ws) or any(int(p.domain_id) != 0 for p in participants)
    use_dev = use_dom or (len(set(pn)) < ws)
    p_eps: list[Any] = (
        [(int(p.node_id), int(p.device_id), int(p.domain_id)) for p in participants] if use_dom
        else ([(int(p.node_id), int(p.device_id)) for p in participants] if use_dev else list(pn))
    )
    dir_bw: dict[tuple[Any, Any], float] = {}; all_fab_eps: set[Any] = set()
    for lk in fabric.links:
        if use_dev or not lk.is_intra_node: u, v = _ep(lk, use_dev, False, use_dom), _ep(lk, use_dev, True, use_dom); all_fab_eps |= {u, v}; dir_bw[(u, v)] = dir_bw.get((u, v), 0.0) + float(lk.effective_bw_gbs())
    fcache: dict[tuple[tuple[Any, ...], tuple[Any, ...]], float] = {}
    lscache: dict[tuple[int, tuple[int, ...]], CrossingLinkSummary] = {}
    def _cflow(sa: Sequence[Any], sb: Sequence[Any]) -> float:
        ka, kb = tuple(sorted(set(sa))), tuple(sorted(set(sb)))
        if not ka or not kb or (set(ka) & set(kb)): return 0.0
        if (ka, kb) not in fcache:
            ps = fabric.max_flow_paths(ka, kb, max_hops=6, forbidden_nodes=frozenset(), include_intra_node=use_dev)
            fcache[(ka, kb)] = sum(bw for _, bw in ps)
        return fcache[(ka, kb)]
    _flow = lambda nu, nv: 0.0 if nu == nv else _cflow((nu,), (nv,))
    topo = fabric.to_topology_graph(include_intra_node=True, include_domains=use_dom) if use_dev else fabric.to_topology_graph(pn)
    def _ep_arch(ep: Any) -> NodeArch:
        k = ep[0] if use_dev else ep
        if k in arches: return arches[k]
        if p_arches: return p_arches[0]
        raise ValueError(f"Missing NodeArch for fabric endpoint {ep!r}; provide fabric.node_arches or peer_arches")
    cluster = ClusterGraph(tuple((ep, _ep_arch(ep)) for ep in topo.nodes), topo) if len(topo.nodes) >= 2 else None
    all_r, all_s, fcuts_l, seen_c = tuple(range(ws)), frozenset(range(ws)), [], set()
    for gc in range(2, ws // 2 + 1) if ws >= 4 else ():
        if ws % gc == 0:
            for gr in _partition_ranks_balanced(all_r, gc, p_eps, dir_bw, _flow):
                sa, sb = frozenset(gr), all_s - frozenset(gr)
                if sa and sb and (ck2 := frozenset((sa, sb))) not in seen_c: seen_c.add(ck2); fcuts_l.append((sa, sb))
    fcuts = tuple(fcuts_l)
    def _get_ls(sr: int, prs: tuple[int, ...]) -> Optional[CrossingLinkSummary]:
        if cluster is None or not prs: return None
        if (sr, prs) not in lscache:
            if not (peps := tuple(p_eps[pr] for pr in prs if p_eps[pr] != p_eps[sr])): return None
            lscache[(sr, prs)] = extract_link_summary_from_cluster(cluster, p_eps[sr], peps)
        return lscache[(sr, prs)]
    def _project_route_edges(fslices: Sequence[StageFlowSlice], sr: int, mp: int) -> tuple[dict[str, int], ...]:
        """Project 4-page-aligned ``route_edges`` directly from ``StageFlowSlice``s (single source of truth)."""
        if mp == 0 or not fslices:
            return ()
        mine = [fs for fs in fslices if fs.src_rank == sr]
        if not mine or not any(len(fs.path_ranks) > 2 for fs in mine):
            return ()
        return tuple(
            {
                "dst_rank": int(fs.dst_rank),
                "relay_node": int(pn[fs.path_ranks[1]]) if len(fs.path_ranks) > 2 else 0,
                "page_start": int(fs.page_start),
                "page_count": int(fs.page_count),
            }
            for fs in mine
            if fs.page_count > 0
        )
    bpp_wc = resolve_wire_page_spec(wc_norm, page_bytes=pbytes)[0] if is_comp_wc else 0
    def _strip_aligned_comp_pages(sr_v: int, s_v: int) -> int:
        tot_b_v = max(1, (max(1, int(sr_v)) * max(1, int(cols))) // 64)
        bps_v = max(1, tot_b_v // max(1, int(s_v)))
        return max(1, int(s_v)) * max(1, (bps_v + bpp_wc - 1) // bpp_wc)
    def _solve_st(pms: Sequence[int], sr: int, sg: int, sc: float, enable_s: bool, asl: int, eppf: Optional[int] = None, efb: Optional[float] = None, sg_col: int = 1) -> tuple[int, int, int, float, int, str]:
        fb = max(1.0, float(efb)) if efb is not None else max(1.0, float(sr) * float(cols) * float(wire_ratio))
        ppf = max(1, int(eppf)) if eppf is not None else max(1, int(math.ceil(fb / float(pbytes))))
        bye, max_h, min_h, max_p, max_emp, min_mh, min_mp, cohs = False, 0, 0, 0, 0, float("inf"), float("inf"), set()
        for u in range(ws):
            pm = int(pms[u])
            if not (pu := tuple(r for r in range(ws) if r != u and (pm == 0 or ((pm >> r) & 1) != 0))): bye = True; continue
            cohs.add(tuple(sorted((u, *pu))))
            if (ls := _get_ls(u, pu)) is not None:
                max_h, min_h, max_p, max_emp = max(max_h, int(ls.max_hop)), max(min_h, int(ls.min_hop)), max(max_p, int(ls.n_peers)), max(max_emp, int(ls.extra_mp_hops))
                min_mh, min_mp = min(min_mh, max(1e-6, float(ls.min_hop_bw_gbs))), min(min_mp, max(1e-6, float(ls.mp_bw_gbs)))
        if max_p == 0: return (TRANSPORT_DIRECT_RING, 1, 0, round(sc, 4), 0, "row")
        min_mh = min_mh if math.isfinite(min_mh) else min((float(lk.effective_bw_gbs()) for lk in fabric.links), default=1.0)
        min_mp, cw = (min_mp if math.isfinite(min_mp) else min_mh), 0.0
        for u in range(ws):
            pm = int(pms[u])
            deg_u = sum(1 for v in range(ws) if v != u and (pm == 0 or ((pm >> v) & 1) != 0))
            if deg_u > 0:
                ebw = sum(bw for (s, _), bw in dir_bw.items() if s == p_eps[u])
                ibw = sum(bw for (_, d), bw in dir_bw.items() if d == p_eps[u])
                if ebw > 0.0 and ibw > 0.0: cw = max(cw, (deg_u * fb) / (min(ebw, ibw) * 1e3))
        for g in cohs:
            if len(g) == 2: cw = max(cw, fb / (max(1e-6, _flow(p_eps[g[0]], p_eps[g[1]])) * 1e3))
            elif len(g) >= 3:
                ha = len(g) // 2; bi = _partition_ranks_balanced(g, ha, p_eps, dir_bw, _flow) if (len(g) >= 4 and len(g) % 2 == 0) else (g[:ha], g[ha:])
                n_cross = sum(1 for u in bi[0] for v in bi[1] if int(pms[u]) == 0 or ((int(pms[u]) >> v) & 1) != 0)
                cw = max(cw, (float(max(1, n_cross)) * fb) / (max(1e-6, _cflow([p_eps[r] for r in bi[0]], [p_eps[r] for r in bi[1]])) * 1e3))
        for ca, cb in fcuts:
            lab = sum(1 for u in ca for v in cb if int(pms[u]) == 0 or ((int(pms[u]) >> v) & 1) != 0)
            lba = sum(1 for u in cb for v in ca if int(pms[u]) == 0 or ((int(pms[u]) >> v) & 1) != 0)
            if lab or lba:
                ea, eb_ = [p_eps[r] for r in ca], [p_eps[r] for r in cb]
                cw = max(cw, (lab * fb) / (max(1e-6, _cflow(ea, eb_)) * 1e3), (lba * fb) / (max(1e-6, _cflow(eb_, ea)) * 1e3))
        def _eval_s(s: int, axis: str = "row") -> tuple[float, int]:
            comp_div = (sr % s == 0) if axis == "row" else (cols % (s * 64) == 0)
            ep_s = _strip_aligned_comp_pages(sr, s) if (is_comp_wc and s > 1 and comp_div and (cols % 64) == 0) else ppf
            fb_s = float(ep_s * pbytes) if (is_comp_wc and s > 1 and comp_div and (cols % 64) == 0) else fb
            mp_s, _ = (0, 0.0) if full_tensor_stages else solve_multipath_flow(caps, max(1, ep_s // s), min_h, min_mh, min_mp, max_emp)
            cw_s = cw * (fb_s / max(1.0, fb))
            wus = max(fb_s / (max(1e-6, min_mp if mp_s else min_mh) * 1e3), cw_s if mp_s else cw_s * (min_mp / max(1e-6, min_mh)))
            doms, die_fence_us = max(1, int(my_df.coherence_domains)), float(my_df.cross_die_fence_us)
            die_pen = (s * die_fence_us + (die_fence_us if (s > 1 and (s % doms) != 0) else 0.0)) if doms > 1 else 0.0
            return (max(sc + wus / s, sc / s + wus) if (sc > 0.0 and s > 1) else (sc + wus)) + (max_h + (max_emp if mp_s else 0)) * float(caps.hop_alpha_us) + s * float(caps.doorbell_alpha_us) + 0.05 * (s - 1) + die_pen, int(mp_s)
        bu, bmp = _eval_s(1, "row"); bm, bs, bsl, baxis = TRANSPORT_DIRECT_RING, 1, gslots if asl >= gslots else 0, "row"
        if bye or asl < gslots or (is_packed_wire and not is_comp_wc): return (bm, bs, bmp, round(bu, 4), bsl, baxis)
        cand_pairs: list[tuple[int, str]] = [(1, "row")]
        if enable_s:
            if sg >= 2:
                if is_comp_wc:
                    cand_pairs.extend((s, "row") for s in range(2, min(mstrips, int(sg), int(sr)) + 1) if sg % s == 0 and sr % s == 0 and (cols % 64) == 0 and (_strip_aligned_comp_pages(sr, s) // s) >= 1 and gslots * s * 6 <= asl)
                else:
                    cand_pairs.extend((s, "row") for s in range(2, min(mstrips, int(sg), ppf) + 1) if sg % s == 0 and ppf % s == 0 and (ppf // s) >= 1 and gslots * s <= asl)
            if sg_col >= 2:
                if is_comp_wc:
                    cand_pairs.extend((s, "col") for s in range(2, min(mstrips, int(sg_col)) + 1) if sg_col % s == 0 and cols % (s * 64) == 0 and (_strip_aligned_comp_pages(sr, s) // s) >= 1 and gslots * s * 6 <= asl)
                else:
                    # Allow column strips even when sr == 1 (eff_rows == 1) and cols % (s * 4) == 0!
                    cand_pairs.extend((s, "col") for s in range(2, min(mstrips, int(sg_col), max(2, ppf)) + 1) if sg_col % s == 0 and cols % (s * 4) == 0 and (ppf % s == 0 or sr == 1) and gslots * s <= asl)
            if sg >= 2 and sg_col >= 2 and not is_comp_wc:
                # 2D SyncGroup quotient candidates (gm * gn = s)
                for s in range(4, min(mstrips, int(sg) * int(sg_col), ppf) + 1):
                    if ppf % s == 0 and (ppf // s) >= 1 and gslots * s <= asl:
                        cand_pairs.append((s, "2d"))
        for s, ax in cand_pairs:
            if (ev := _eval_s(s, ax))[0] < bu - 1e-9: bu, bm, bs, bmp, bsl, baxis = ev[0], TRANSPORT_DIRECT_RING, int(s), ev[1], gslots * int(s), ax
        return (bm, bs, bmp, round(bu, 4), bsl, baxis)
    def _mk(idx: int, role: StageRole, all_pms: Sequence[int], all_rx: Sequence[int], all_tx: Sequence[int], rcnt: int, skip: int, res: tuple[int, int, int, float, int, str], src_s: int, own_s: int, dfin: bool, *, eppf: Optional[int] = None, st_ck: CollectiveAlgebra = CollectiveAlgebra.ALLREDUCE, shard_b_ov: Optional[int] = None, tx_pages_ov: Optional[int] = None, flow_pairs_ov: Optional[Sequence[tuple[int, ...]]] = None, rank_bytes_ov: Optional[Sequence[int]] = None, rank_pages_ov: Optional[Sequence[int]] = None) -> CollectiveStagePlan:
        tm, sc, mp, est, sl, s_ax = res; pm, roff, tx = int(all_pms[my_r]), int(all_rx[my_r]), int(all_tx[my_r])
        sh_b = int(shard_b_ov) if shard_b_ov is not None else max(1, int(round(rcnt * cols * float(wire_ratio))))
        comp_div = (rcnt % sc == 0) if s_ax == "row" else (cols % (sc * 64) == 0)
        ppf = _strip_aligned_comp_pages(rcnt, sc) if (is_comp_wc and sc > 1 and comp_div and (cols % 64) == 0) else (max(1, int(eppf)) if eppf is not None else max(1, (sh_b + pbytes - 1) // pbytes))
        fpairs: tuple[tuple[int, ...], ...] = tuple(flow_pairs_ov) if flow_pairs_ov is not None else tuple((u, v, 0) for u in range(ws) for v in range(ws) if u != v and (int(all_pms[u]) == 0 or ((int(all_pms[u]) >> v) & 1) != 0))
        fslices = _build_stage_flow_slices(fabric, p_eps, fpairs, shard_pages=ppf, strip_count=sc, multipath=mp, stage_idx=idx, use_dev=use_dev)
        if rank_bytes_ov is not None and len(rank_bytes_ov) == ws:
            r_sh_bytes = tuple(max(0, int(b)) for b in rank_bytes_ov)
            r_row_offs_l: list[int] = []
            acc_r = 0
            for rc_r in rank_row_counts:
                r_row_offs_l.append(acc_r)
                acc_r += int(rc_r)
            r_row_offs = tuple(r_row_offs_l) if len(r_row_offs_l) == ws else tuple(int(x) for x in all_rx)
        elif len(rank_row_counts) == ws and sum(rank_row_counts) > 0:
            r_row_offs_l = []
            acc_r = 0
            for rc_r in rank_row_counts:
                r_row_offs_l.append(acc_r)
                acc_r += int(rc_r)
            r_sh_bytes = tuple(max(0, int(rc_r) * row_bytes_v) for rc_r in rank_row_counts)
            r_row_offs = tuple(r_row_offs_l)
        else:
            r_sh_bytes = tuple(sh_b for _ in range(ws))
            r_row_offs = tuple(int(x) for x in all_rx)
        if rank_pages_ov is not None and len(rank_pages_ov) == ws:
            r_sh_pages = tuple(max(0, int(p)) for p in rank_pages_ov)
        else:
            r_sh_pages = tuple(_wire_codec_shard_pages(rb, eb, wc_norm, pbytes) if rb > 0 else 0 for rb in r_sh_bytes)
        r_pg_offs_l: list[int] = []
        acc_p = 0
        for rp in r_sh_pages:
            r_pg_offs_l.append(acc_p)
            acc_p += int(rp)
        r_pg_offs = tuple(r_pg_offs_l)
        return CollectiveStagePlan(idx, role, pm, roff, rcnt, skip, sc, tm, mp, _project_route_edges(fslices, my_r, mp), est, tx, src_s, own_s, dfin, sl, st_ck, sh_b, ppf, int(tx_pages_ov) if tx_pages_ov is not None else ppf, tuple(int(x) for x in all_pms), tuple(int(x) for x in all_rx), tuple(int(x) for x in all_tx), fslices, int(root_rank) % ws, int(src_rank) % ws, int(dst_rank) % ws, wc_norm, stage_sync, strip_axis=s_ax, rank_shard_bytes=r_sh_bytes, rank_row_offsets=r_row_offs, rank_shard_pages=r_sh_pages, rank_page_offsets=r_pg_offs, rank_row_counts=rank_row_counts, relay_ranks=switch_ranks_tup)
    fmask, ppf_ov = (1 << ws) - 1, (max(1, int(pages_per_frame_override)) if pages_per_frame_override is not None else None)
    def _sh_spec(sh_b: int, div_rows: int = 0) -> tuple[int, float]:
        ep = (max(1, ppf_ov // max(1, div_rows)) if div_rows > 0 else ppf_ov) if ppf_ov is not None else _wire_codec_shard_pages(sh_b, eb, wc_norm, pbytes)
        return ep, (float(ep * pbytes) if is_comp_wc else float(sh_b))
    if ck in (CollectiveAlgebra.PREFIX_SCAN, CollectiveAlgebra.C2_SCAN, CollectiveAlgebra.C2_PREFIX_SCAN, CollectiveAlgebra.SUFFIX_SCAN, CollectiveAlgebra.MATRIX_SCAN, CollectiveAlgebra.C2_MATRIX_SCAN, CollectiveAlgebra.AFFINE_SCAN, CollectiveAlgebra.C2_AFFINE_SCAN, CollectiveAlgebra.AFFINE_SCAN_FWD, CollectiveAlgebra.AFFINE_SCAN_REV):
        sh_b_c2 = max(1, min(tot_in_b, tot_out_b)) if in_bytes is not None else max(1, int(rows * cols * eb))
        ep_c2, wfb_c2 = _sh_spec(sh_b_c2)
        rhg_c2_sol = _resolve_steiner(ck)
        rhg_c2 = rhg_c2_sol.hypergraph if rhg_c2_sol is not None else None
        from .tile_morphism_ir import RoutingHypergraph as _RHG
        locus_to_r = {(int(p.node_id), int(p.device_id)): r_i for r_i, p in enumerate(participants)}
        # Group solved RoutingHypergraph physical hops by round (vc_id) preserving multi-hop relay chains!
        hops_by_rnd: dict[int, list[Any]] = {}
        for hp in (rhg_c2.hops if rhg_c2 is not None else ()):
            hops_by_rnd.setdefault(int(hp.vc_id), []).append(hp)
        rnd_keys = sorted(hops_by_rnd.keys())
        c2_st, c2_rsl, c2_cus, last_w = [], rem_sl0, 0.0, [-1] * ws
        for st_idx, rk in enumerate(rnd_keys):
            rh_hops = tuple(hops_by_rnd[rk])
            pm_r, fp_r = [1 << u for u in range(ws)], []
            rx_ranks_rnd: set[int] = set()
            # Reconstruct logical (src_rank, dst_rank) endpoints across any intermediate relay hops in this round
            relay_chain_start: int | None = None
            for hp in rh_hops:
                sk = (int(hp.src.node_id), int(hp.src.device_id))
                dk = (int(hp.dst.node_id), int(hp.dst.device_id))
                su = locus_to_r.get(sk)
                dv = locus_to_r.get(dk)
                if su is not None and dv is not None:
                    pm_r[su] |= 1 << dv; pm_r[dv] |= 1 << su
                    fp_r.append((su, dv, 0))
                    rx_ranks_rnd.add(dv)
                    relay_chain_start = None
                elif su is not None and dv is None:
                    relay_chain_start = su
                elif su is None and dv is not None and relay_chain_start is not None:
                    pm_r[relay_chain_start] |= 1 << dv; pm_r[dv] |= 1 << relay_chain_start
                    fp_r.append((relay_chain_start, dv, 0))
                    rx_ranks_rnd.add(dv)
                    relay_chain_start = None
            res_r = _solve_st(pm_r, rows, 1, 0.0, False, c2_rsl, ep_c2, wfb_c2)
            c2_rsl, c2_cus = max(0, c2_rsl - res_r[4]), c2_cus + res_r[3]
            rnd_rhg = _RHG(
                sources=rhg_c2.sources if rhg_c2 is not None else (),
                sinks=rhg_c2.sinks if rhg_c2 is not None else (),
                hops=rh_hops,
                fold_vertices=tuple(
                    fv for fv in (rhg_c2.fold_vertices if rhg_c2 is not None else ())
                    if locus_to_r.get((int(fv.locus.node_id), int(fv.locus.device_id))) in rx_ranks_rnd
                ),
            )
            st_c2 = replace(
                _mk(st_idx, StageRole.CUT_EXCHANGE, pm_r, [0] * ws, [0] * ws, int(rows), 0, res_r, last_w[my_r], last_w[my_r], st_idx + 1 == len(rnd_keys), eppf=ep_c2, st_ck=ck, shard_b_ov=sh_b_c2, flow_pairs_ov=fp_r),
                routing_hypergraph=rnd_rhg,
            )
            c2_st.append(st_c2)
            for u in range(ws):
                if last_w[u] < 0 or u in rx_ranks_rnd:
                    last_w[u] = st_idx
        return _plan(tuple(c2_st), round(comp_us + c2_cus, 4), int(bn_nid), 1, ck)
    if ck != CollectiveAlgebra.ALLREDUCE:
        rr, sr_p, dr_p = int(root_rank) % ws, int(src_rank) % ws, int(dst_rank) % ws
        is_ragged_vcoll = ck in (CollectiveAlgebra.REDUCESCATTER, CollectiveAlgebra.ALLGATHER, CollectiveAlgebra.ALL_TO_ALL) and len(rank_row_counts) == ws and (
            explicit_ragged or (len(set(rank_row_counts)) > 1 and sum(rank_row_counts) == int(rows))
        )
        if is_ragged_vcoll:
            r_bytes_v = tuple(max(0, int(rc) * row_bytes_v) for rc in rank_row_counts)
            r_pages_v = tuple(_wire_codec_shard_pages(rb, eb, wc_norm, pbytes) if rb > 0 else 0 for rb in r_bytes_v)
            r_poffs_v: list[int] = []
            acc_pv = 0
            for rp in r_pages_v:
                r_poffs_v.append(acc_pv)
                acc_pv += rp
            pms_c = [fmask] * ws
            if ck == CollectiveAlgebra.ALLGATHER:
                fpairs_v: list[tuple[int, ...]] = [(u, v, 0, r_pages_v[u]) for u in range(ws) for v in range(ws) if u != v and r_pages_v[u] > 0]
                my_sh_b = max(1, r_bytes_v[my_r]) if r_bytes_v[my_r] > 0 else max(1, max(r_bytes_v))
                sh_p = max(1, max(r_pages_v))
                tx_p_v = max(1, r_pages_v[my_r])
                wire_fb = float(sum(r_pages_v) * pbytes) if is_comp_wc else float(sum(r_bytes_v))
            else:
                fpairs_v = [(u, v, r_poffs_v[v], r_pages_v[v]) for u in range(ws) for v in range(ws) if u != v and r_pages_v[v] > 0]
                my_sh_b = max(1, r_bytes_v[my_r]) if r_bytes_v[my_r] > 0 else max(1, max(r_bytes_v))
                sh_p = max(1, r_pages_v[my_r]) if r_pages_v[my_r] > 0 else max(1, max(r_pages_v))
                tx_p_v = max(1, sum(r_pages_v))
                wire_fb = float(sum(r_pages_v) * pbytes) if is_comp_wc else float(sum(r_bytes_v))
            res = _solve_st(pms_c, int(rows), max(1, int(grid_row)), comp_us, False, rem_sl0, max(1, max(r_pages_v)), wire_fb, sg_col=max(1, int(grid_col)))
            return _plan(
                (_mk(0, StageRole.V_RAGGED, pms_c, [0] * ws, [0] * ws, int(rank_row_counts[my_r]) if ck == CollectiveAlgebra.REDUCESCATTER else int(rows), 1 if (ck == CollectiveAlgebra.REDUCESCATTER and my_r in switch_ranks) else 0, res, -1, -1, True, eppf=sh_p, st_ck=ck, shard_b_ov=my_sh_b, tx_pages_ov=tx_p_v, flow_pairs_ov=fpairs_v, rank_bytes_ov=r_bytes_v, rank_pages_ov=r_pages_v),),
                round(res[3], 4), int(bn_nid), res[1], ck,
            )
        _non_ar = {
            CollectiveAlgebra.REDUCESCATTER: (tot_out_b if tot_in_b >= ws * tot_out_b else max(1, tot_in_b // ws), ws, [fmask] * ws, False, "scatter"),
            CollectiveAlgebra.ALLGATHER: (tot_in_b if tot_out_b >= ws * tot_in_b else max(1, tot_out_b // ws), 1, [fmask] * ws, False, "all"),
            CollectiveAlgebra.ALL_TO_ALL: (max(1, min(tot_in_b, tot_out_b) // ws), ws, [fmask] * ws, False, "scatter"),
            CollectiveAlgebra.BROADCAST: (max(1, min(tot_in_b, tot_out_b)), 1, [fmask if u == rr else ((1 << u) | (1 << rr)) for u in range(ws)], True, "bcast"),
            CollectiveAlgebra.P2P: (max(1, min(tot_in_b, tot_out_b)), 1, [((1 << sr_p) | (1 << dr_p)) if u in (sr_p, dr_p) else (1 << u) for u in range(ws)], True, "p2p"),
        }
        if ck not in _non_ar: raise ValueError(f"Unsupported collective_kind={collective_kind!r}")
        sh_b, tx_mul, pms_c, st_enable_s, mode = _non_ar[ck]; sh_p, wire_fb = _sh_spec(sh_b)
        fpairs_c = [(u, v, v * sh_p if mode == "scatter" else 0) for u in range(ws) for v in range(ws) if u != v] if mode in ("scatter", "all") else ([(rr, v, 0) for v in range(ws) if v != rr] if mode == "bcast" else ([] if sr_p == dr_p else [(sr_p, dr_p, 0)]))
        res = _solve_st(pms_c, rows, max(1, int(grid_row)), comp_us, st_enable_s, rem_sl0, sh_p, wire_fb, sg_col=max(1, int(grid_col)))
        best_non_ar = _plan((_mk(0, StageRole.FLAT, pms_c, [0] * ws, [0] * ws, int(rows), 0, res, -1, -1, True, eppf=sh_p, st_ck=ck, shard_b_ov=sh_b, tx_pages_ov=tx_mul * sh_p, flow_pairs_ov=fpairs_c),), round(res[3], 4), int(bn_nid), res[1], ck)
        if ck == CollectiveAlgebra.BROADCAST and ws >= 3:
            r_dir_bw_b = {(u, v): dir_bw[(p_eps[u], p_eps[v])] for u in range(ws) for v in range(ws) if u != v and dir_bw.get((p_eps[u], p_eps[v]), 0.0) > 0.0}
            if (b_phases := _broadcast_1hop_phases(ws, rr, r_dir_bw_b)) and len(b_phases) >= 1:
                b_stages, b_rsl, b_cus, last_w = [], rem_sl0, 0.0, [-1] * ws
                for pi, pairs_p in enumerate(b_phases):
                    pm_p, fp_p = [1 << u for u in range(ws)], []
                    for u, v in pairs_p:
                        pm_p[u] |= 1 << v; pm_p[v] |= 1 << u; fp_p.append((u, v, 0))
                    is_s0 = pi == 0
                    res_p = _solve_st(pm_p, rows, max(1, int(grid_row)) if is_s0 else 1, comp_us if is_s0 else 0.0, is_s0, b_rsl, sh_p, wire_fb, sg_col=max(1, int(grid_col)) if is_s0 else 1)
                    b_rsl, b_cus = max(0, b_rsl - res_p[4]), b_cus + res_p[3]
                    b_stages.append(_mk(pi, StageRole.CUT_EXCHANGE, pm_p, [0] * ws, [0] * ws, int(rows), 2, res_p, last_w[my_r], last_w[my_r], pi + 1 == len(b_phases), eppf=sh_p, st_ck=CollectiveAlgebra.BROADCAST, shard_b_ov=sh_b, flow_pairs_ov=fp_p))
                    for _u, v in pairs_p: last_w[v] = pi
                if (cand_b := _plan(tuple(b_stages), round(b_cus, 4), int(bn_nid), b_stages[0].strip_count if b_stages else 1, CollectiveAlgebra.BROADCAST)).est_us < best_non_ar.est_us - 1e-9:
                    best_non_ar = cand_b
        return best_non_ar
    if full_tensor_stages:
        direct_cables: dict[tuple[Any, Any], list[InterconnectLink]] = {}
        for link in sorted(fabric.links, key=lambda link: link.link_id):
            ends = (_ep(link, use_dev, False, use_dom), _ep(link, use_dev, True, use_dom))
            direct_cables.setdefault(ends, []).append(link)

    # Full-tensor TP crossings drain each scheduled page slice over its assigned cable.
    @lru_cache(maxsize=None)
    def _full_transfer_us(src: int, dst: int, pages: int, stage: int) -> float:
        slices = _build_stage_flow_slices(
            fabric, p_eps, ((src, dst, 0),), shard_pages=pages, strip_count=1,
            multipath=0, stage_idx=stage, use_dev=use_dev,
        )
        cables = direct_cables[p_eps[src], p_eps[dst]]
        return max(
            cables[flow.cable_indices[0]].latency_us + flow.page_count * pbytes / (flow.bw_gbs * 1e3)
            for flow in slices
        )

    def _full_stage_us(
        pairs: Sequence[tuple[int, int, int]], pages: int, stage: int,
        own: Sequence[bool], tensor_bytes: int,
    ) -> float:
        arrivals: dict[int, float] = {}
        inputs: dict[int, int] = {}
        for src, dst, _ in pairs:
            arrivals[dst] = max(arrivals.get(dst, 0.0), _full_transfer_us(src, dst, pages, stage))
            inputs[dst] = inputs.get(dst, 0) + 1
        # Await reads each received operand and any local partial, then writes the result.
        def _finish(dst: int) -> float:
            arch = arches.get(pn[dst])
            if arch is None:
                return arrivals[dst]
            n_inputs = inputs[dst] + int(own[dst])
            mem_us = (n_inputs + 1) * tensor_bytes / (arch.total_dram_bw_gbs * arch.mem_bw_efficiency * 1e3)
            alu_us = ((n_inputs - 1) * rows * cols / (arch.alu_f32_tflops * 1e6)
                      if arch.alu_f32_tflops > 0.0 else 0.0)
            return arrivals[dst] + max(mem_us, alu_us)
        return float(caps.doorbell_alpha_us) + max(map(_finish, arrivals))

    best, can_fact = None, (is_comp_wc or not is_packed_wire)
    if switch_ranks:
        chains = []
    elif full_tensor_stages:
        chains = [()] if all(dir_bw.get((u, v), 0.0) > 0.0 for u in p_eps for v in p_eps if u != v) else []
    else:
        chains = _enumerate_divisor_chains(ws) if can_fact else [()]
    for chain in chains:
        if not chain:
            sh_b_f = max(1, min(tot_in_b, tot_out_b)) if in_bytes is not None else max(1, int(rows * cols * eb))
            ep_f, wire_fb_f = _sh_spec(sh_b_f)
            if full_tensor_stages:
                pairs = [(u, v, 0) for u in range(ws) for v in range(ws) if u != v]
                est = comp_us + _full_stage_us(pairs, ep_f, 0, [True] * ws, sh_b_f)
                res = (TRANSPORT_DIRECT_RING, 1, 0, round(est, 4), gslots if rem_sl0 >= gslots else 0, "row")
            else:
                res = _solve_st([fmask] * ws, rows, max(1, int(grid_row)), comp_us, True, rem_sl0, ep_f, wire_fb_f, sg_col=max(1, int(grid_col)))
            cand = _plan((_mk(0, StageRole.FLAT, [fmask] * ws, [0] * ws, [0] * ws, int(rows), 0, res, -1, -1, True, eppf=ep_f, st_ck=CollectiveAlgebra.ALLREDUCE, shard_b_ov=sh_b_f),), round(res[3], 4), int(bn_nid), res[1], CollectiveAlgebra.ALLREDUCE)
            if best is None or cand.est_us < best.est_us - 1e-9: best = cand
            continue
        pg = math.prod(chain)
        if rows % pg != 0 or (lh := rows // pg) < 1 or (lh * cols) % min_fq != 0: continue
        cohs, lvls, valid = [all_r], [], True
        for gl in chain:
            lgr: list[tuple[int, ...]] = []
            nc: list[tuple[int, ...]] = []
            for coh in cohs:
                grps = _partition_ranks_balanced(coh, gl, p_eps, dir_bw, _flow)
                if any(all(_flow(p_eps[gr[i]], p_eps[gr[j]]) <= 0.0 for i in range(len(gr)) for j in range(i + 1, len(gr))) for gr in grps): valid = False; break
                lgr.extend(grps); nc.extend(tuple(grps[c][pos] for c in range(len(grps))) for pos in range(gl))
            if not valid: break
            lvls.append(lgr); cohs = nc
        if not valid: continue
        rg, rb, srl = [{r: (gr, p) for gr in lgr for p, r in enumerate(gr)} for lgr in lvls], [{r: 0 for r in range(ws)}], [int(rows)]
        for li, gl in enumerate(chain): sh = srl[-1] // gl; rb.append({r: rb[-1][r] + rg[li][r][1] * sh for r in range(ws)}); srl.append(sh)
        _rms = lambda li, gl, ri: [(1 << u) if (pp := _round_robin_partner(gl, ri, rg[li][u][1])) is None else ((1 << u) | (1 << rg[li][u][0][pp])) for u in range(ws)]
        stages: list[CollectiveStagePlan] = []
        rsl, cus, pout = rem_sl0, 0.0, -1
        def _run_stage(role: StageRole, pm: Sequence[int], rx: Sequence[int], tx: Sequence[int], sh_r: int, skip: int, ss: int, os_i: int, dfin: bool) -> None:
            nonlocal rsl, cus
            sh_b = max(1, int(sh_r) * int(cols) * eb); ep, wfb = _sh_spec(sh_b, int(rows) // max(1, sh_r))
            is_s0 = len(stages) == 0
            res = _solve_st(pm, sh_r, max(1, int(grid_row)) if is_s0 else 1, comp_us if is_s0 else 0.0, is_s0, rsl, ep, wfb, sg_col=max(1, int(grid_col)) if is_s0 else 1)
            rsl, cus = max(0, rsl - res[4]), cus + res[3]
            stages.append(_mk(len(stages), role, pm, rx, tx, sh_r, skip, res, ss, os_i, dfin, eppf=ep, st_ck=CollectiveAlgebra.ALLREDUCE, shard_b_ov=sh_b))
        for li, gl in enumerate(chain):
            sh, nr, ss, os_i = srl[li + 1], (gl - 1 if gl % 2 == 0 else gl), pout, pout
            for ri in range(nr):
                rx = [rb[li][u] + rg[li][u][1] * sh for u in range(ws)]
                tx = [rb[li][u] + (rg[li][u][1] if (p := _round_robin_partner(gl, ri, rg[li][u][1])) is None else p) * sh for u in range(ws)]
                _run_stage(StageRole.REDUCE_SCATTER, _rms(li, gl, ri), rx, tx, sh, 0, ss, os_i, False); os_i = len(stages) - 1
            pout = os_i
        lh, pmc = srl[-1], [0] * ws
        for coh in cohs:
            cm = sum(1 << u for u in coh)
            for u in coh: pmc[u] = cm
        cut_offs = [rb[-1][u] for u in range(ws)]
        _run_stage(StageRole.CUT_EXCHANGE, pmc, cut_offs, cut_offs, lh, 0, pout, pout, True)
        for li in range(len(chain) - 1, -1, -1):
            gl, sh = chain[li], srl[li + 1]
            for ri in range(gl - 1 if gl % 2 == 0 else gl):
                tx = [rb[li][u] + rg[li][u][1] * sh for u in range(ws)]
                rx = [tx[u] if (p := _round_robin_partner(gl, ri, rg[li][u][1])) is None else (rb[li][u] + p * sh) for u in range(ws)]
                bye = _round_robin_partner(gl, ri, rg[li][my_r][1]) is None
                _run_stage(StageRole.ALL_GATHER, _rms(li, gl, ri), rx, tx, sh, 0 if bye else 2, -1, -1, not bye)
        if best is None or (cand := _plan(tuple(stages), round(cus, 4), int(bn_nid), stages[0].strip_count if stages else 1, CollectiveAlgebra.ALLREDUCE)).est_us < best.est_us - 1e-9: best = cand
    if can_fact and ws >= 2 and not switch_ranks and not full_tensor_stages:
        r_dir_bw = {(u, v): dir_bw[(p_eps[u], p_eps[v])] for u in range(ws) for v in range(ws) if u != v and dir_bw.get((p_eps[u], p_eps[v]), 0.0) > 0.0}
        if (l_phases := _laminar_1hop_phases(ws, r_dir_bw)):
            sh_b_l = max(1, min(tot_in_b, tot_out_b)) if in_bytes is not None else max(1, int(rows * cols * eb))
            ep_l, wfb_l = _sh_spec(sh_b_l)
            l_stages, l_rsl, l_cus, last_w = [], rem_sl0, 0.0, [-1] * ws
            for pi, matching in enumerate(l_phases):
                pm_p, fp_p, my_skip = [1 << u for u in range(ws)], [], 2
                for u, v, md in matching:
                    pm_p[u] |= 1 << v; pm_p[v] |= 1 << u
                    if md == "sym":
                        fp_p.extend(((u, v, 0), (v, u, 0)))
                        if my_r in (u, v): my_skip = 0
                    else:
                        fp_p.append((u, v, 0) if md == "u2v" else (v, u, 0))
                is_s0 = pi == 0
                res_p = _solve_st(pm_p, rows, max(1, int(grid_row)) if is_s0 else 1, comp_us if is_s0 else 0.0, is_s0, l_rsl, ep_l, wfb_l, sg_col=max(1, int(grid_col)) if is_s0 else 1)
                l_rsl, l_cus = max(0, l_rsl - res_p[4]), l_cus + res_p[3]
                l_stages.append(_mk(pi, StageRole.CUT_EXCHANGE, pm_p, [0] * ws, [0] * ws, int(rows), my_skip, res_p, last_w[my_r], last_w[my_r], pi + 1 == len(l_phases), eppf=ep_l, st_ck=CollectiveAlgebra.ALLREDUCE, shard_b_ov=sh_b_l, flow_pairs_ov=fp_p))
                for u, v, md in matching:
                    if md == "sym": last_w[u] = last_w[v] = pi
                    elif md == "v2u": last_w[u] = pi
                    else: last_w[v] = pi
            if best is None or (cand_l := _plan(tuple(l_stages), round(l_cus, 4), int(bn_nid), l_stages[0].strip_count if l_stages else 1, CollectiveAlgebra.ALLREDUCE)).est_us < best.est_us - 1e-9: best = cand_l
    if (can_fact or bool(switch_ranks)) and ws >= 2:
        sh_b_r = max(1, min(tot_in_b, tot_out_b)) if in_bytes is not None else max(1, int(rows * cols * eb))
        ep_r, wfb_r = _sh_spec(sh_b_r)
        dir_lat: dict[tuple[Any, Any], float] = {}
        for lk in fabric.links:
            if use_dev or not lk.is_intra_node:
                lu, lv = _ep(lk, use_dev, False, use_dom), _ep(lk, use_dev, True, use_dom)
                dir_lat[(lu, lv)] = min(dir_lat.get((lu, lv), float("inf")), float(lk.latency_us))
        ring_order = list(range(ws))
        if not use_dev and ws >= 3:
            perm_nids, perm_bw = solve_fabric_rank_permutation(fabric, participants)
            if perm_bw > 0.0 and len(perm_nids) == ws:
                nid_to_r = {int(p.node_id): idx for idx, p in enumerate(participants)}
                if all(nid in nid_to_r for nid in perm_nids):
                    ring_order = [nid_to_r[nid] for nid in perm_nids]
        ring_edges_ok = all(
            dir_bw.get((p_eps[ring_order[u]], p_eps[ring_order[(u + 1) % ws]]), 0.0) > 0.0
            and dir_bw.get((p_eps[ring_order[(u + 1) % ws]], p_eps[ring_order[u]]), 0.0) > 0.0
            for u in range(ws)
        )
        if ring_edges_ok and not switch_ranks and not full_tensor_stages:
            ring_pairs = [(ring_order[u], ring_order[(u + 1) % ws]) for u in range(ws)]
            ring_bw = min(min(dir_bw[(p_eps[u], p_eps[v])], dir_bw[(p_eps[v], p_eps[u])]) for u, v in ring_pairs)
            edge_lats = [
                max(dir_lat.get((p_eps[u], p_eps[v]), float(caps.hop_alpha_us)), dir_lat.get((p_eps[v], p_eps[u]), float(caps.hop_alpha_us)))
                for u, v in ring_pairs
            ]
            if ws == 2:
                ring_lat_tot = edge_lats[0]
            else:
                half_h = ws // 2
                max_half_lat = max(sum(edge_lats[(i + k) % ws] for k in range(half_h)) for i in range(ws))
                ring_lat_tot = 2.0 * max_half_lat
            t_ring_comm = (float(ws - 1) / float(ws)) * (wfb_r / (max(1e-6, ring_bw) * 1e3)) + ring_lat_tot
            cand_s_r = [1]
            if int(grid_row) >= 2:
                cand_s_r.extend(s for s in range(2, min(mstrips, int(grid_row), int(rows)) + 1) if int(grid_row) % s == 0 and int(rows) % s == 0 and gslots * s <= rem_sl0)
            best_r_us, best_r_s = float("inf"), 1
            for s in cand_s_r:
                ev_r = (max(comp_us + t_ring_comm / s, comp_us / s + t_ring_comm) if (comp_us > 0.0 and s > 1) else (comp_us + t_ring_comm)) + s * float(caps.doorbell_alpha_us) + 0.05 * (s - 1)
                if ev_r < best_r_us - 1e-9:
                    best_r_us, best_r_s = ev_r, int(s)
            if ws == 2:
                pm_ring = [1 << u for u in range(ws)]
                fp_rs: list[tuple[int, int, int]] = []
                for u, v in ring_pairs:
                    pm_ring[u] |= 1 << v; pm_ring[v] |= 1 << u
                    fp_rs.extend(((u, v, 0), (v, u, 0)))
                res_rs = (TRANSPORT_DIRECT_RING, best_r_s, 0, round(best_r_us, 4), gslots * best_r_s if rem_sl0 >= gslots * best_r_s else 0, "row")
                cand_ring = _plan((_mk(0, StageRole.RING_ALLREDUCE, pm_ring, [0] * ws, [0] * ws, int(rows), 0, res_rs, -1, -1, True, eppf=ep_r, st_ck=CollectiveAlgebra.ALLREDUCE, shard_b_ov=sh_b_r, flow_pairs_ov=fp_rs),), round(best_r_us, 4), int(bn_nid), best_r_s, CollectiveAlgebra.ALLREDUCE)
            else:
                # True multi-stage ring allreduce for W >= 3: (W-1) reduce_scatter stages + (W-1) all_gather stages,
                # so every rank propagates & receives all W shards around the ring (never a 1-stage 2-neighbor stub!).
                base_sh = int(rows) // ws
                rem_sh = int(rows) % ws
                r_cnts_ring = [base_sh + (1 if k < rem_sh else 0) for k in range(ws)]
                r_offs_ring: list[int] = []
                acc_ro = 0
                for rc_k in r_cnts_ring:
                    r_offs_ring.append(acc_ro); acc_ro += rc_k
                max_sh_r = max(1, max(r_cnts_ring))
                sh_b_step = max(1, max_sh_r * int(cols) * eb)
                ep_step, _wfb_step = _sh_spec(sh_b_step, max(1, int(rows) // max_sh_r))
                n_ring_steps = 2 * (ws - 1)
                step_us = round(best_r_us / float(max(1, n_ring_steps)), 4)
                ring_stages: list[CollectiveStagePlan] = []
                inv_pos = {ring_order[i]: i for i in range(ws)}
                # Phase 1: W - 1 reduce_scatter stages
                for step in range(ws - 1):
                    pm_s = [1 << u for u in range(ws)]
                    tx_s = [0] * ws
                    rx_s = [0] * ws
                    fp_s: list[tuple[int, int, int]] = []
                    for pos, u in enumerate(ring_order):
                        v = ring_order[(pos + 1) % ws]
                        pm_s[u] |= 1 << v; pm_s[v] |= 1 << u
                        tx_shard = (pos - step) % ws
                        rx_shard = (pos - step - 1) % ws
                        tx_s[u] = r_offs_ring[tx_shard]
                        rx_s[u] = r_offs_ring[rx_shard]
                        fp_s.append((u, v, 0))
                    my_rx_sh = (inv_pos[my_r] - step - 1) % ws
                    my_rcnt = max(1, r_cnts_ring[my_rx_sh])
                    res_st = (TRANSPORT_DIRECT_RING, best_r_s if step == 0 else 1, 0, step_us, gslots if rem_sl0 >= gslots else 0, "row")
                    st_i = len(ring_stages)
                    ring_stages.append(
                        replace(
                            _mk(st_i, StageRole.REDUCE_SCATTER, pm_s, rx_s, tx_s, my_rcnt, 0, res_st, st_i - 1, st_i - 1, False, eppf=ep_step, st_ck=CollectiveAlgebra.ALLREDUCE, shard_b_ov=max(1, my_rcnt * int(cols) * eb), flow_pairs_ov=fp_s),
                            chain_to_stage=st_i + 1,
                        )
                    )
                # Phase 2: W - 1 all_gather stages (skip_own_add=2 pure overwrite)
                for step in range(ws - 1):
                    pm_s = [1 << u for u in range(ws)]
                    tx_s = [0] * ws
                    rx_s = [0] * ws
                    fp_s = []
                    for pos, u in enumerate(ring_order):
                        v = ring_order[(pos + 1) % ws]
                        pm_s[u] |= 1 << v; pm_s[v] |= 1 << u
                        tx_shard = (pos + 1 - step) % ws
                        rx_shard = (pos - step) % ws
                        tx_s[u] = r_offs_ring[tx_shard]
                        rx_s[u] = r_offs_ring[rx_shard]
                        fp_s.append((u, v, 0))
                    my_rx_sh = (inv_pos[my_r] - step) % ws
                    my_rcnt = max(1, r_cnts_ring[my_rx_sh])
                    res_st = (TRANSPORT_DIRECT_RING, 1, 0, step_us, gslots if rem_sl0 >= gslots else 0, "row")
                    st_i = len(ring_stages)
                    is_last_ag = (step == ws - 2)
                    ring_stages.append(
                        replace(
                            _mk(st_i, StageRole.ALL_GATHER, pm_s, rx_s, tx_s, my_rcnt, 2, res_st, st_i - 1, -1, is_last_ag, eppf=ep_step, st_ck=CollectiveAlgebra.ALLREDUCE, shard_b_ov=max(1, my_rcnt * int(cols) * eb), flow_pairs_ov=fp_s),
                            chain_to_stage=-1 if is_last_ag else st_i + 1,
                        )
                    )
                cand_ring = _plan(tuple(ring_stages), round(best_r_us, 4), int(bn_nid), best_r_s, CollectiveAlgebra.ALLREDUCE)
            if best is None or cand_ring.est_us < best.est_us - 1e-9:
                best = cand_ring
        # Multi-port packed streaming-reduction trees over the full physical fabric (including non-computing switch/relay nodes)
        if ws >= 2 and all_fab_eps:
            import heapq
            ep_to_r = {p_eps[u]: u for u in range(ws)}
            fab_adj_lat: dict[Any, list[tuple[Any, float, float]]] = {}
            for lk in fabric.links:
                if use_dev or not lk.is_intra_node:
                    lu, lv = _ep(lk, use_dev, False, use_dom), _ep(lk, use_dev, True, use_dom)
                    if lu in ep_to_r and lv in ep_to_r:
                        fab_adj_lat.setdefault(lu, []).append((lv, float(lk.latency_us), float(lk.effective_bw_gbs())))
            if any(p_eps[u] not in fab_adj_lat for u in range(ws)):
                fab_adj_lat.clear()
                for lk in fabric.links:
                    if use_dev or not lk.is_intra_node:
                        lu, lv = _ep(lk, use_dev, False, use_dom), _ep(lk, use_dev, True, use_dom)
                        fab_adj_lat.setdefault(lu, []).append((lv, float(lk.latency_us), float(lk.effective_bw_gbs())))
            def _dijkstra_lat(src_ep: Any) -> tuple[dict[Any, float], dict[Any, int], dict[Any, Any]]:
                dist_m: dict[Any, float] = {src_ep: 0.0}
                hops_m: dict[Any, int] = {src_ep: 0}
                par_m: dict[Any, Any] = {}
                hq: list[tuple[float, int, Any]] = [(0.0, 0, src_ep)]
                while hq:
                    d_cur, h_cur, u_ep = heapq.heappop(hq)
                    if d_cur > dist_m.get(u_ep, float("inf")) + 1e-9:
                        continue
                    for v_ep, l_uv, _bw_uv in fab_adj_lat.get(u_ep, ()):
                        if full_tensor_stages:
                            if v_ep not in ep_to_r or u_ep not in ep_to_r or (v_ep, u_ep) not in dir_bw:
                                continue
                            u, v = ep_to_r[u_ep], ep_to_r[v_ep]
                            l_uv = _full_transfer_us(u, v, ep_r, 0) + _full_transfer_us(v, u, ep_r, 0)
                        nd = d_cur + l_uv
                        if nd < dist_m.get(v_ep, float("inf")) - 1e-9:
                            dist_m[v_ep] = nd
                            hops_m[v_ep] = h_cur + 1
                            par_m[v_ep] = u_ep
                            heapq.heappush(hq, (nd, h_cur + 1, v_ep))
                return dist_m, hops_m, par_m
            best_root_ecc = float("inf")
            best_root_hops = 0
            best_root_idx = 0
            best_par_m: dict[Any, Any] = {}
            root_cands = list(switch_ranks_tup) + [r for r in range(ws) if r not in switch_ranks]
            def root_routes() -> Any:
                if not (full_tensor_stages and switch_ranks):
                    for root in root_cands:
                        yield root, *_dijkstra_lat(p_eps[root])
                    return
                # A relay must be internal to the reduction/broadcast tree.
                # Enumerate bidirectional spanning trees with that constraint.
                edges = [(u, v) for u, v in combinations(range(ws), 2)
                         if (p_eps[u], p_eps[v]) in dir_lat and (p_eps[v], p_eps[u]) in dir_lat]
                for tree in combinations(edges, ws - 1):
                    neighbors: list[list[int]] = [[] for _ in range(ws)]
                    for u, v in tree:
                        neighbors[u].append(v)
                        neighbors[v].append(u)
                    if any(len(neighbors[r]) < (2 if r in switch_ranks else 1) for r in range(ws)):
                        continue
                    for root in root_cands:
                        distance, hops, parents = {p_eps[root]: 0.0}, {p_eps[root]: 0}, {}
                        queue = [root]
                        for u in queue:
                            for v in neighbors[u]:
                                if p_eps[v] not in distance:
                                    distance[p_eps[v]] = distance[p_eps[u]] + dir_lat[p_eps[u], p_eps[v]]
                                    hops[p_eps[v]] = hops[p_eps[u]] + 1
                                    parents[p_eps[v]] = p_eps[u]
                                    queue.append(v)
                        yield root, distance, hops, parents

            def _tree_levels(root: int, parents: Mapping[Any, Any]):
                parent = {root: -1}
                for u in range(ws):
                    if u == root:
                        continue
                    cur = parents.get(p_eps[u])
                    while cur is not None and cur not in ep_to_r:
                        cur = parents.get(cur)
                    parent[u] = ep_to_r[cur] if cur is not None else root
                children: list[list[int]] = [[] for _ in range(ws)]
                for u in range(ws):
                    if u != root:
                        children[parent[u]].append(u)
                depth = {root: 0}
                queue = [root]
                for u in queue:
                    for v in children[u]:
                        depth[v] = depth[u] + 1
                        queue.append(v)
                max_depth = max(depth.values())
                has_contrib = [u not in switch_ranks for u in range(ws)]
                levels = []
                for d in range(max_depth, 0, -1):
                    pairs = [(u, parent[u], 0) for u in range(ws) if depth[u] == d and has_contrib[u]]
                    if pairs:
                        levels.append((True, pairs, tuple(has_contrib)))
                        for _, v, _ in pairs:
                            has_contrib[v] = True
                for d in range(max_depth):
                    pairs = [(u, v, 0) for u in range(ws) if depth[u] == d for v in children[u]]
                    levels.append((False, pairs, (False,) * ws))
                return levels, children, max_depth

            best_full_tensor_score = (math.inf, math.inf, True)
            best_stage_times: list[float] = []
            for r_cand, dm_c, hm_c, pm_c in root_routes():
                if not all(p_eps[u] in dm_c for u in range(ws)):
                    continue
                ecc_c = max(dm_c[p_eps[u]] for u in range(ws))
                mh_c = max(hm_c[p_eps[u]] for u in range(ws))
                if full_tensor_stages:
                    levels, _, _ = _tree_levels(r_cand, pm_c)
                    stage_times = [_full_stage_us(pairs, ep_r, i, own, sh_b_r)
                                   for i, (_, pairs, own) in enumerate(levels)]
                    score = (sum(stage_times), mh_c, r_cand not in switch_ranks)
                    if score >= best_full_tensor_score:
                        continue
                    best_full_tensor_score, best_stage_times = score, stage_times
                else:
                    relay_tie = (r_cand in switch_ranks and best_root_idx not in switch_ranks
                                 and abs(ecc_c - best_root_ecc) <= 1e-6 and mh_c <= best_root_hops)
                    faster = ecc_c < best_root_ecc - 1e-9 or (abs(ecc_c - best_root_ecc) <= 1e-9 and mh_c < best_root_hops)
                    if not (faster or relay_tie):
                        continue
                best_root_ecc, best_root_hops, best_root_idx, best_par_m = ecc_c, mh_c, r_cand, pm_c
            if math.isfinite(best_root_ecc):
                levels, t_children, max_d = _tree_levels(best_root_idx, best_par_m)
                if full_tensor_stages:
                    best_t_us, best_t_s = comp_us + sum(best_stage_times), 1
                else:
                    port_bw_min = min(
                        min(
                            sum(bw for (s_e, _), bw in dir_bw.items() if s_e == p_eps[u]),
                            sum(bw for (_, d_e), bw in dir_bw.items() if d_e == p_eps[u]),
                        )
                        for u in range(ws)
                    )
                    bisect_eff_bw = port_bw_min
                    if ws >= 3:
                        for ca, cb in fcuts:
                            if ca and cb:
                                ea, eb_ = [p_eps[r] for r in ca], [p_eps[r] for r in cb]
                                cut_bw = min(_cflow(ea, eb_), _cflow(eb_, ea))
                                if cut_bw > 0.0:
                                    min_side = min(len(ca), len(cb))
                                    bisect_eff_bw = min(bisect_eff_bw, cut_bw / float(max(1, min_side)))
                    eff_tree_bw = max(1e-6, min(port_bw_min, bisect_eff_bw))
                    t_tree_bw = 2.0 * (float(ws - 1) / float(ws)) * (wfb_r / (eff_tree_bw * 1e3))
                    t_tree_lat = 2.0 * best_root_ecc
                    cand_s_t = [1]
                    if int(grid_row) >= 2:
                        cand_s_t.extend(s for s in range(2, min(mstrips, int(grid_row), int(rows)) + 1) if int(grid_row) % s == 0 and int(rows) % s == 0 and gslots * s <= rem_sl0)
                    best_t_us, best_t_s = float("inf"), 1
                    for s in cand_s_t:
                        t_pipe_lat = t_tree_lat + (t_tree_bw / float(s)) * float(max(0, best_root_hops - 1)) * 0.25 if s > 1 else t_tree_lat
                        ev_t = (max(comp_us + t_tree_bw / s, comp_us / s + t_tree_bw) if (comp_us > 0.0 and s > 1) else (comp_us + t_tree_bw)) + t_pipe_lat + s * float(caps.doorbell_alpha_us) + 0.05 * (s - 1)
                        if ev_t < best_t_us - 1e-9:
                            best_t_us, best_t_s = ev_t, int(s)
                t_stages: list[CollectiveStagePlan] = []
                t_last_w = [-1] * ws
                t_has_state = [False] * ws
                n_tree_stages = max(1, 2 * max_d)
                st_est = round(best_t_us / float(n_tree_stages), 4)
                st_sl = gslots * best_t_s if rem_sl0 >= gslots * best_t_s * n_tree_stages else (gslots if rem_sl0 >= gslots * n_tree_stages else 0)
                for is_up, pairs, _ in levels:
                    pm = [1 << u for u in range(ws)]
                    for src, dst, _ in pairs:
                        pm[src] |= 1 << dst
                        pm[dst] |= 1 << src
                    my_rx = any(dst == my_r for _, dst, _ in pairs)
                    my_tx = any(src == my_r for src, _, _ in pairs)
                    src_s = t_last_w[my_r] if my_tx else -1
                    own_s = t_last_w[my_r] if is_up and my_rx and t_has_state[my_r] else -1
                    if is_up:
                        skip = int(my_rx and my_r in switch_ranks and not t_has_state[my_r])
                        final = my_rx and my_r == best_root_idx and my_r not in switch_ranks
                        role = StageRole.STREAMING_REDUCE_RELAY if my_r in switch_ranks and my_rx else StageRole.PACKED_TREE_ALLREDUCE
                    else:
                        skip = 2
                        final = my_rx and (my_r not in switch_ranks or not t_children[my_r])
                        role = StageRole.PACKED_TREE_BCAST
                    st_idx = len(t_stages)
                    est = round(best_stage_times[st_idx], 4) if full_tensor_stages else st_est
                    res = (TRANSPORT_DIRECT_RING, best_t_s if st_idx == 0 else 1, int(not full_tensor_stages), est, st_sl, "row")
                    t_stages.append(_mk(st_idx, role, pm, [0] * ws, [0] * ws, int(rows), skip, res, src_s, own_s, final, eppf=ep_r, st_ck=CollectiveAlgebra.ALLREDUCE, shard_b_ov=sh_b_r, flow_pairs_ov=pairs))
                    for _, dst, _ in pairs:
                        t_last_w[dst] = st_idx
                        t_has_state[dst] = True
                if t_stages:
                    cand_tree = _plan(tuple(t_stages), round(best_t_us, 4), int(bn_nid), t_stages[0].strip_count, CollectiveAlgebra.ALLREDUCE)
                    if best is None or cand_tree.est_us < best.est_us - 1e-9:
                        best = cand_tree
        for g0 in (range(2, ws) if not switch_ranks and not full_tensor_stages else ()):
            if ws % g0 != 0:
                continue
            g1 = ws // g0
            if g1 < 2:
                continue
            grp_nbr = lambda u, _g0=g0: (u // _g0) * _g0 + ((u + 1) % _g0)
            ax0_grp = all(dir_bw.get((p_eps[ring_order[u]], p_eps[ring_order[grp_nbr(u)]]), 0.0) > 0.0 and dir_bw.get((p_eps[ring_order[grp_nbr(u)]], p_eps[ring_order[u]]), 0.0) > 0.0 for u in range(ws))
            ax0_glb = all(dir_bw.get((p_eps[ring_order[u]], p_eps[ring_order[(u + 1) % ws]]), 0.0) > 0.0 and dir_bw.get((p_eps[ring_order[(u + 1) % ws]], p_eps[ring_order[u]]), 0.0) > 0.0 for u in range(ws))
            ax1_ok = all(dir_bw.get((p_eps[ring_order[u]], p_eps[ring_order[(u + g0) % ws]]), 0.0) > 0.0 and dir_bw.get((p_eps[ring_order[(u + g0) % ws]], p_eps[ring_order[u]]), 0.0) > 0.0 for u in range(ws))
            if not ((ax0_grp or ax0_glb) and ax1_ok):
                continue
            ax0_pairs = [(ring_order[u], ring_order[grp_nbr(u)]) for u in range(ws)] if ax0_grp else [(ring_order[u], ring_order[(u + 1) % ws]) for u in range(ws)]
            ax1_pairs = [(ring_order[u], ring_order[(u + g0) % ws]) for u in range(ws)]
            b0 = min(min(dir_bw[(p_eps[u], p_eps[v])], dir_bw[(p_eps[v], p_eps[u])]) for u, v in ax0_pairs)
            b1 = min(min(dir_bw[(p_eps[u], p_eps[v])], dir_bw[(p_eps[v], p_eps[u])]) for u, v in ax1_pairs)
            lat0 = max(max(dir_lat.get((p_eps[u], p_eps[v]), float(caps.hop_alpha_us)), dir_lat.get((p_eps[v], p_eps[u]), float(caps.hop_alpha_us))) for u, v in ax0_pairs)
            lat1 = max(max(dir_lat.get((p_eps[u], p_eps[v]), float(caps.hop_alpha_us)), dir_lat.get((p_eps[v], p_eps[u]), float(caps.hop_alpha_us))) for u, v in ax1_pairs)
            t_bw_2d = (float(g0 - 1) / float(g0)) * (wfb_r / (max(1e-6, b0) * 1e3)) + (float(g1 - 1) / float(g1)) * ((wfb_r / float(g0)) / (max(1e-6, b1) * 1e3))
            t_lat_2d = 2.0 * float(g0 // 2) * lat0 + (1.0 if g1 == 2 else 2.0 * float(g1 // 2)) * lat1
            t_2d_rsag = t_bw_2d + t_lat_2d
            if g0 == 2 and g1 == 2:
                t_2d_recdbl = (wfb_r / (max(1e-6, b0) * 1e3)) + (wfb_r / (max(1e-6, b1) * 1e3)) + lat0 + lat1
                t_2d_comm = min(t_2d_rsag, t_2d_recdbl)
            else:
                t_2d_comm = t_2d_rsag
            cand_s_2d = [1]
            if int(grid_row) >= 2:
                cand_s_2d.extend(s for s in range(2, min(mstrips, int(grid_row), int(rows)) + 1) if int(grid_row) % s == 0 and int(rows) % s == 0 and gslots * s <= rem_sl0)
            best_2d_us, best_2d_s = float("inf"), 1
            for s in cand_s_2d:
                ev_2d = (max(comp_us + t_2d_comm / s, comp_us / s + t_2d_comm) if (comp_us > 0.0 and s > 1) else (comp_us + t_2d_comm)) + s * float(caps.doorbell_alpha_us) + 0.05 * (s - 1)
                if ev_2d < best_2d_us - 1e-9:
                    best_2d_us, best_2d_s = ev_2d, int(s)
            pm_2d = [1 << u for u in range(ws)]
            for u, v in (*ax0_pairs, *ax1_pairs):
                pm_2d[u] |= 1 << v; pm_2d[v] |= 1 << u
            fp_2d = [(u, v, 0) for u, v in (*ax0_pairs, *ax1_pairs)]
            res_2d = (TRANSPORT_DIRECT_RING, best_2d_s, 0, round(best_2d_us, 4), gslots * best_2d_s if rem_sl0 >= gslots * best_2d_s else 0, "row")
            cand_2d = _plan((_mk(0, StageRole.RING2D_ALLREDUCE, pm_2d, [0] * ws, [0] * ws, int(rows), 0, res_2d, -1, -1, True, eppf=ep_r, st_ck=CollectiveAlgebra.ALLREDUCE, shard_b_ov=sh_b_r, flow_pairs_ov=fp_2d),), round(best_2d_us, 4), int(bn_nid), best_2d_s, CollectiveAlgebra.ALLREDUCE)
            if best is None or cand_2d.est_us < best.est_us - 1e-9:
                best = cand_2d
    if full_tensor_stages and best is None:
        raise LinearTypestateError(f"No full-tensor collective realizing relay ranks {switch_ranks_tup} on {pn}")
    assert best is not None
    return best


def solve_tp_candidate_collective(
    *, m: int, n: int, fabric: InterconnectFabric, candidate: TpRankCandidate, rank: int = 0,
) -> CollectiveExecutionPlan:
    """Project a solved TP assignment onto one rank of its direct-NHI communicator."""
    nodes = candidate.participants
    links = tuple(
        link for link in fabric.links
        if link.transport == TransportKind.DIRECT_NHI and link.src_node in nodes and link.dst_node in nodes
    )
    # A GEMM publishes the whole output before the first crossing can read it.
    plan = solve_collective_execution_plan(
        rows=m, cols=n, elem_bytes=2, wire_ratio=2.0, is_packed_wire=False, grid_row=1,
        producer_compute_us=0.0, fabric=replace(fabric, links=links),
        participants=tuple(Placement(nid) for nid in nodes), rank=rank,
        relay_ranks=tuple(nodes.index(nid) for nid in candidate.relay_ranks),
        rank_shard_rows=(m,) * len(nodes), full_tensor_stages=True,
    )
    return replace(
        plan, active_participants=candidate.compute_ranks,
        contributors_mask=sum(1 << i for i, k_r in enumerate(candidate.rank_shard_counts) if k_r > 0),
        rank_shard_counts=candidate.rank_shard_counts,
    )


def solve_tp_rank_candidates(
    *, m: int, n: int, k: int, codec_expr: CodecExpr, fabric: InterconnectFabric,
    participants: Sequence[Placement], requested_world_sizes: Sequence[int], grain: int = 64,
) -> tuple[TpRankCandidate, ...]:
    """Minimize modeled makespan for each requested compute/relay capability mix.

    For a fixed contributor set, repeatedly assigning the next grain to the
    earliest completion minimizes the maximum of monotone local costs.
    """
    from .codec_algebra import codec_expr_structure
    from .hardware_model import node_supports_codec_expr

    arches = fabric.node_arches
    nodes = tuple(sorted({int(p.node_id) for p in participants if int(p.node_id) in arches}))
    eligible = {nid for nid in nodes if node_supports_codec_expr(arches[nid], codec_expr, k)}
    structure = codec_expr_structure(codec_expr)
    unit = math.gcd(k, grain)
    units = k // unit
    adjacent = {(ln.src_node, ln.dst_node) for ln in fabric.links if ln.transport == TransportKind.DIRECT_NHI}

    @lru_cache(maxsize=None)
    def compute_cost(nid: int, count: int) -> float:
        return float(derive_local_linear_cost(arches[nid], structure, m, n, count * unit).time_us)

    @lru_cache(maxsize=None)
    def allocate(computers: tuple[int, ...]) -> tuple[tuple[int, ...], float]:
        counts = dict.fromkeys(computers, 1)
        for _ in range(units - len(computers)):
            nid = min(computers, key=lambda nid: (compute_cost(nid, counts[nid] + 1), counts[nid], nid))
            counts[nid] += 1
        return tuple(counts[nid] * unit for nid in computers), max(compute_cost(nid, counts[nid]) for nid in computers)

    best: dict[tuple[tuple[str, ...], tuple[str, ...]], TpRankCandidate] = {}
    for width in sorted({w for w in requested_world_sizes if w >= 2}):
        for members in combinations(nodes, width):
            connected = {members[0]}
            for _ in members[1:]:
                connected |= {v for u in connected for v in members if (u, v) in adjacent and (v, u) in adjacent}
            if len(connected) != width:
                continue
            legal = tuple(nid for nid in members if nid in eligible)
            for count in range(2, min(len(legal), units) + 1):
                for computes in combinations(legal, count):
                    relays = tuple(nid for nid in members if nid not in computes)
                    shards, compute_us = allocate(computes)
                    by_node = dict(zip(computes, shards))
                    candidate = TpRankCandidate(members, computes, relays, tuple(by_node.get(nid, 0) for nid in members), (0.0, 0.0, 0.0))
                    try:
                        collective = solve_tp_candidate_collective(m=m, n=n, fabric=fabric, candidate=candidate)
                    except LinearTypestateError:
                        continue
                    cost = (compute_us + collective.est_us, compute_us, collective.est_us)
                    key = (tuple(sorted(arches[nid].sku_id for nid in computes)),
                           tuple(sorted(arches[nid].sku_id for nid in relays)))
                    if key not in best or cost < best[key].cost_vector_us:
                        best[key] = replace(candidate, cost_vector_us=cost)
    return tuple(best[key] for key in sorted(best))


def solve_mixed_stratum_tp_plan(
    expr: Any,
    *,
    m: int,
    n: int,
    k: int,
    fabric: InterconnectFabric,
    participants: Sequence[Placement],
    node_arches: Optional[Mapping[int, NodeArch]] = None,
    dma_caps: Optional[DmaDriverCaps] = None,
    op_chain: Sequence[tuple[Any, str]] = (),
    max_wire_kl: float = 0.01,
    elem_bytes: int = 2,
    bound_collective: CollectiveExecutionPlan | None = None,
    wire_expr: CodecExpr | None = None,
) -> StratumPlacementPlan:
    """Compare uniform TP to contiguous rank groups over disjoint K intervals.

    Additive planes share their interval's source coordinates and assignment.
    The rank-count DP minimizes the maximum subgroup time for a fixed ring.
    """
    from .codec_algebra import (
        BlockSplitSum, codec_expr_structure, is_homomorphic_for_monoid,
        resolve_k_axis_block_split_strata,
        select_by_cost_vector, solve_compositional_codec_dp,
    )
    ws, pn = len(participants), tuple(int(p.node_id) for p in participants)
    arches = {**dict(getattr(fabric, "node_arches", None) or {}), **({int(kk): vv for kk, vv in node_arches.items()} if node_arches else {})}
    ref_arch = next((arches[nid] for nid in pn if nid in arches), None)
    if ref_arch is None:
        raise ValueError(f"solve_mixed_stratum_tp_plan requires NodeArch in fabric.node_arches or node_arches for participants={pn!r}")
    inter_lks = [lk for lk in fabric.links if not lk.is_intra_node] or list(fabric.links)
    if not inter_lks:
        raise ValueError(f"solve_mixed_stratum_tp_plan requires at least one link in InterconnectFabric {fabric.fabric_id!r}")
    link_bw = max(0.1, sum(float(lk.effective_bw_gbs()) for lk in inter_lks) / len(inter_lks))
    link_lat = max(float(lk.latency_us) for lk in inter_lks)
    unwrapped = expr.unwrap_transforms()
    core = unwrapped.core
    perm = core.k_permutation(k) if isinstance(core, BlockSplitSum) else ()
    intervals = resolve_k_axis_block_split_strata(core, k)
    if intervals:
        names = tuple(st.name for st in core.strata if st.width > 0)
    else:
        names, intervals = ("main",), ((0, k, core),)
    S = len(intervals)
    out_elems = max(64, int(m) * int(n))

    if wire_expr is None:
        wlink = DirectedLink(0, 1, 1, link_bw, link_lat)
        frontier = solve_compositional_codec_dp(wlink, node=ref_arch, depth_L=1, m=1, n=out_elems,
                                                k=64, op_chain=op_chain or None)
        feas = [pt for pt in frontier if pt.kl <= max_wire_kl + 1e-12
                and not codec_expr_structure(pt.expr).requires_aot
                and is_homomorphic_for_monoid(pt.expr, "c0_sum")]
        if feas:
            wire_expr = select_by_cost_vector(feas, lambda pt: (pt.time_us, pt.kl, pt.bpe)).expr
    uni_wc, uni_wr = ((wire_expr, max(0.25, effective_bpe(wire_expr) / 8.0))
                      if wire_expr is not None else (ATOM_FP32 if elem_bytes == 4 else ATOM_WIRE_BF16, float(elem_bytes)))
    stratum_meta: list[tuple[str, int, CodecExpr, bool, CodecStructure]] = []
    for name, (_, width, codec) in zip(names, intervals, strict=True):
        for wrap in reversed(unwrapped.outer_to_inner):
            codec = replace(wrap, inner=codec)
        is_hom = is_homomorphic_for_monoid(codec, "c0_sum")
        stratum_meta.append((name, width, codec, is_hom, codec_expr_structure(codec)))

    @lru_cache(None)
    def local_cost(i, nid, count):
        _, width, codec, _, structure = stratum_meta[i]
        return derive_local_linear_cost(arches.get(nid, ref_arch), structure, m, n,
                                        math.ceil(width / count),
                                        basis_hoisted=bool(codec.unwrap_transforms().ortho_bases)).time_us

    def assignment(i, ids, wire, compute, comm, plan):
        name, width, codec, hom, *_ = stratum_meta[i]
        start = intervals[i][0]
        return StratumRankAssignment(name, width, codec, hom, ids, wire, compute,
                                     comm, compute + comm, plan, start, perm[start:start + width])

    uni_comp = max(sum(local_cost(i, nid, ws) for i in range(S)) for nid in pn)
    uni_cplan = solve_collective_execution_plan(
        rows=int(m), cols=int(n), elem_bytes=elem_bytes, wire_ratio=uni_wr, is_packed_wire=is_compressed_wire_codec(uni_wc),
        grid_row=max(1, (int(m) + 31) // 32), producer_compute_us=uni_comp, fabric=fabric, participants=participants,
        node_arches=arches, dma_caps=dma_caps, collective_kind=CollectiveAlgebra.ALLREDUCE, wire_codec=uni_wc, wire_codec_expr=wire_expr,
    ) if ws >= 2 else None
    uni_us = float(uni_cplan.est_us) if uni_cplan is not None else uni_comp
    # Shard counts are indexed by original participant, including zeros.
    # A global K plan can address this codec only in the same coordinate space.
    counts = tuple(c for c in getattr(bound_collective, "rank_shard_counts", ()) if c)
    spans = ()
    if len(counts) == ws and sum(counts) == k:
        from itertools import accumulate
        spans = tuple((nid, end-count, end)
                      for nid, count, end in zip(pn, counts, accumulate(counts), strict=True))
    if spans:
        def costs_for_span(nid, lo, hi):
            for (start, width, _), (_, _, codec, _, structure) in zip(intervals, stratum_meta, strict=True):
                extent = min(start+width, hi) - max(start, lo)
                yield derive_local_linear_cost(arches.get(nid, ref_arch), structure, m, n, extent,
                    basis_hoisted=bool(codec.unwrap_transforms().ortho_bases)).time_us if extent > 0 else 0.0
        costs = max((tuple(costs_for_span(*span)) for span in spans), key=sum)
    else:
        divisor = ws if bound_collective is None else 1
        costs = max((tuple(local_cost(i, nid, divisor) for i in range(S)) for nid in pn), key=sum)
    reduction = bound_collective if bound_collective is not None else uni_cplan
    comm = max(0.0, reduction.est_us - sum(costs)) if reduction is not None else 0.0
    uniform = tuple(assignment(i, pn, uni_wc, costs[i], comm if i == S-1 else 0.0,
                               reduction if i == S-1 else None) for i in range(S))
    if S <= 1 or ws < S:
        return StratumPlacementPlan(uniform, 0.0, round(uni_us, 4), round(uni_us, 4), False, 1.0, ws,
                                    bound_collective=bound_collective, rank_intervals=spans)

    # Order participants along fabric ring so contiguous slices minimize cut hops
    perm_nids, _ = solve_fabric_rank_permutation(fabric, participants)
    by_nid = {int(p.node_id): p for p in participants}
    ordered_p = tuple(by_nid[nid] for nid in perm_nids if nid in by_nid) + tuple(p for p in participants if int(p.node_id) not in set(perm_nids))

    # Exact DP over (stratum_idx, ranks_used) minimizing max_s (stratum_total_us)
    # dp[(s, used)] = (makespan_us, tuple of (r_start, r_cnt, StratumRankAssignment))
    def _eval_slice(s_idx: int, r0: int, r_cnt: int) -> StratumRankAssignment:
        sub_p = ordered_p[r0 : r0 + r_cnt]
        sub_nids = tuple(int(p.node_id) for p in sub_p)
        c_us = max(local_cost(s_idx, nid, r_cnt) for nid in sub_nids)
        if r_cnt >= 2:
            cplan = solve_collective_execution_plan(
                rows=int(m), cols=int(n), elem_bytes=elem_bytes, wire_ratio=uni_wr, is_packed_wire=is_compressed_wire_codec(uni_wc),
                grid_row=max(1, (int(m) + 31) // 32), producer_compute_us=c_us, fabric=fabric, participants=sub_p,
                node_arches=arches, dma_caps=dma_caps, collective_kind=CollectiveAlgebra.ALLREDUCE, wire_codec=uni_wc, wire_codec_expr=wire_expr,
            )
            comm_s = max(0.0, float(cplan.est_us) - c_us)
        else:
            cplan, comm_s = None, 0.0
        return assignment(s_idx, sub_nids, uni_wc, c_us, comm_s, cplan)

    dp: dict[tuple[int, int], tuple[float, tuple[StratumRankAssignment, ...]]] = {(0, 0): (0.0, ())}
    for s_i in range(S):
        rem_strata = S - 1 - s_i
        nxt_dp: dict[tuple[int, int], tuple[float, tuple[StratumRankAssignment, ...]]] = {}
        for (_, used), (cur_ms, cur_asgn) in dp.items():
            max_cnt = ws - used - rem_strata
            for cnt in range(1, max_cnt + 1):
                asgn = _eval_slice(s_i, used, cnt)
                cand_ms = max(cur_ms, asgn.total_stratum_us)
                key = (s_i + 1, used + cnt)
                if key not in nxt_dp or cand_ms < nxt_dp[key][0] - 1e-9:
                    nxt_dp[key] = (cand_ms, cur_asgn + (asgn,))
        dp = nxt_dp

    best_ms, best_asgn = dp[(S, ws)]
    # Leaders exchange partial outputs in a common wire representation.
    merge_bytes = float(out_elems) * uni_wr
    merge_us = (link_lat + (merge_bytes / (link_bw * 1e3))) * float(max(0, S - 1))
    part_us = best_ms + merge_us
    use_part = bound_collective is None and part_us < uni_us - 1e-6
    speedup = round(uni_us / max(part_us, 1e-6), 4)
    return StratumPlacementPlan(best_asgn if use_part else uniform, round(merge_us, 4),
                                round(part_us, 4), round(uni_us, 4), use_part, speedup, ws,
                                best_asgn, bound_collective, spans)


def solve_stage_participant_subset(
    *,
    codec_expr: Any = None,
    m: int,
    n: int,
    k: int,
    fabric: InterconnectFabric,
    participants: Sequence[Placement],
    node_arches: Optional[Mapping[int, NodeArch]] = None,
    dma_caps: Optional[DmaDriverCaps] = None,
    elem_bytes: int = 2,
    collective_kind: CollectiveAlgebra = CollectiveAlgebra.ALLREDUCE,
    wire_codec: CodecExpr = ATOM_WIRE_BF16,
    wire_ratio: float = 2.0,
    is_packed_wire: bool = False,
    grain: int = 64,
) -> StageParticipantSubsetPlan:
    """Compare candidate participant subsets using integral K shards and arrival times."""
    from .codec_algebra import codec_expr_structure
    from .hardware_model import node_supports_codec_expr

    ws = len(participants)
    pn = tuple(int(p.node_id) for p in participants)
    if ws <= 1:
        return StageParticipantSubsetPlan(pn, (), (1 if ws == 1 else 0), (max(1, int(k)),) if ws == 1 else (), 0.0, 0.0, 0.0, 0.0, 1.0)
    arches = {**dict(getattr(fabric, "node_arches", None) or {}), **({int(kk): v for kk, v in node_arches.items()} if node_arches else {})}
    if not any(nid in arches for nid in pn):
        q, rem = divmod(int(k), ws)
        extents = tuple(q + (r < rem) for r in range(ws))
        count = min(ws, int(k))
        return StageParticipantSubsetPlan(pn[:count], pn[count:], (1 << count) - 1, extents, 0.0, 0.0, 0.0, 0.0, 1.0)
    ref_arch = next(arches[nid] for nid in pn if nid in arches)
    c_struct = codec_expr_structure(codec_expr) if codec_expr is not None else CodecStructure(bpe_payload=16.0)
    g = math.gcd(int(k), max(1, int(grain)))
    split_extent = int(k)
    tot_grains = split_extent // g
    probe_ext = max(g, split_extent // max(1, ws))

    link_bw_by_nid: dict[int, float] = {}
    min_lat_by_nid: dict[int, float] = {}
    edge_lats_all: list[float] = []
    for lk in fabric.links:
        if not lk.is_intra_node:
            sn = int(lk.src_node)
            link_bw_by_nid[sn] = link_bw_by_nid.get(sn, 0.0) + float(lk.effective_bw_gbs())
            min_lat_by_nid[sn] = min(min_lat_by_nid.get(sn, float("inf")), float(lk.latency_us))
            edge_lats_all.append(float(lk.latency_us))
    core_lat = min(edge_lats_all) if edge_lats_all else 0.0
    excess_lat_by_nid = {nid: max(0.0, float(min_lat_by_nid.get(nid, core_lat)) - core_lat) for nid in pn}

    legal_idx: list[int] = []
    speed_by_idx: dict[int, float] = {}
    for r, nid in enumerate(pn):
        a = arches.get(nid, ref_arch)
        if not node_supports_codec_expr(a, codec_expr, int(k)):
            continue
        t_p = float(derive_local_linear_cost(a, c_struct, max(1, int(m)), max(1, int(n)), probe_ext).time_us)
        if math.isfinite(t_p) and t_p > 0.0:
            legal_idx.append(r)
            speed_by_idx[r] = 1.0 / t_p
    if not legal_idx:
        raise ValueError(f"No participant in {pn!r} natively supports codec {codec_expr!r}")

    ordered_legal = sorted(
        legal_idx,
        key=lambda r: (-speed_by_idx[r], round(excess_lat_by_nid.get(pn[r], 0.0), 3), -link_bw_by_nid.get(pn[r], 0.0), r),
    )
    g_row = max(1, (int(m) + 31) // 32)

    def _eval_subset(sub_indices: Sequence[int], *, couple_arrival_lat: bool = False) -> tuple[float, float, float, tuple[int, ...], tuple[int, ...]]:
        # Exact Beaumont (2001) / Ibaraki-Katoh (1988) greedy min-max allocation on each rank's nondecreasing
        # compute (+ optional link-arrival latency offset tau_r so slower-link leaves finish compute early
        # and absorb their one-way injection latency into the fast backbone's compute).
        k_alloc = [0] * len(sub_indices)
        rank_arches = [arches.get(pn[r], ref_arch) for r in sub_indices]
        rank_tau = [excess_lat_by_nid.get(pn[r], 0.0) if couple_arrival_lat else 0.0 for r in sub_indices]
        cost_cache: dict[tuple[int, int], float] = {}
        def _rank_comp(li: int, grains_c: int) -> float:
            if grains_c <= 0:
                return 0.0
            key_c = (li, grains_c)
            if key_c not in cost_cache:
                cost_cache[key_c] = float(derive_local_linear_cost(rank_arches[li], c_struct, max(1, int(m)), max(1, int(n)), grains_c * g).time_us)
            return cost_cache[key_c]
        def _rank_arr(li: int, grains_c: int) -> float:
            return 0.0 if grains_c <= 0 else (_rank_comp(li, grains_c) + rank_tau[li])
        if len(sub_indices) == 1:
            k_alloc[0] = tot_grains
        else:
            for _ in range(tot_grains):
                best_li = min(range(len(sub_indices)), key=lambda li: (_rank_arr(li, k_alloc[li] + 1), k_alloc[li], -speed_by_idx[sub_indices[li]]))
                k_alloc[best_li] += 1
        full_shards = [0] * ws
        comp_us = 0.0
        arr_us = 0.0
        absorbed_us = 0.0
        for li, (r, gr_cnt) in enumerate(zip(sub_indices, k_alloc)):
            ext_r = int(gr_cnt) * g
            full_shards[r] = ext_r
            if gr_cnt > 0:
                c_r = _rank_comp(li, gr_cnt)
                comp_us = max(comp_us, c_r)
                arr_us = max(arr_us, c_r + rank_tau[li])
        active_sub = tuple(r for r, gr_cnt in zip(sub_indices, k_alloc) if gr_cnt > 0)
        if len(active_sub) <= 1:
            return comp_us, 0.0, comp_us, tuple(full_shards), active_sub
        # When couple_arrival_lat gave high-latency leaf nodes smaller shards so their ingest finishes by arr_us,
        # the leaf's one-way injection latency up to (comp_us - c_leaf) is overlapped with backbone compute!
        if couple_arrival_lat and any(rank_tau[li] > 1e-6 and k_alloc[li] > 0 for li in range(len(sub_indices))):
            max_tau_active = max((rank_tau[li] for li in range(len(sub_indices)) if k_alloc[li] > 0), default=0.0)
            absorbed_us = min(max_tau_active, max(0.0, comp_us - min(_rank_comp(li, k_alloc[li]) for li in range(len(sub_indices)) if k_alloc[li] > 0)))
        sub_parts = tuple(participants[r] for r in sorted(active_sub))
        cplan = solve_collective_execution_plan(
            rows=max(1, int(m)), cols=max(1, int(n)), elem_bytes=max(1, int(elem_bytes)),
            wire_ratio=float(wire_ratio), is_packed_wire=bool(is_packed_wire), grid_row=g_row,
            producer_compute_us=max(comp_us, arr_us - absorbed_us), fabric=fabric, participants=sub_parts,
            node_arches=arches, dma_caps=dma_caps, collective_kind=collective_kind, wire_codec=wire_codec,
        )
        raw_comm = max(0.0, float(cplan.est_us) - max(comp_us, arr_us - absorbed_us))
        eff_comm = max(0.0, raw_comm - absorbed_us)
        total_us = max(comp_us, comp_us + eff_comm)
        return comp_us, eff_comm, total_us, tuple(full_shards), active_sub

    full_c, full_cm, full_ms, full_sh, full_act = _eval_subset(ordered_legal, couple_arrival_lat=False)
    best_sub: tuple[int, ...] = full_act
    best_c, best_cm, best_ms, best_sh = full_c, full_cm, full_ms, full_sh

    # Candidate subsets:
    # 1. Full legal set with coupled arrival-time sharding (s_r in Z_>=0 absorbing high-latency link hops)
    # 2. Connected subgraphs induced by distinct link-latency tiers in the live fabric (zero hardcoded transport names)
    # 3. Compute+latency-ordered prefixes
    cand_sets: list[tuple[tuple[int, ...], bool]] = [(tuple(ordered_legal), True)]
    seen_cands: set[tuple[tuple[int, ...], bool]] = {(tuple(sorted(ordered_legal)), False)}
    if edge_lats_all:
        distinct_tiers = sorted({round(l, 2) for l in edge_lats_all})
        for l_cap in distinct_tiers[:-1]:
            tier_adj: dict[int, set[int]] = {}
            for lk in fabric.links:
                if not lk.is_intra_node and float(lk.latency_us) <= l_cap + 1e-3:
                    u, v = int(lk.src_node), int(lk.dst_node)
                    tier_adj.setdefault(u, set()).add(v)
                    tier_adj.setdefault(v, set()).add(u)
            tier_legal = [r for r in ordered_legal if pn[r] in tier_adj]
            if len(tier_legal) >= 2:
                # Largest connected component within this latency tier
                visited_t: set[int] = set()
                legal_by_nid = {pn[r]: r for r in tier_legal}
                best_comp: list[int] = []
                for r0 in tier_legal:
                    n0 = pn[r0]
                    if n0 in visited_t:
                        continue
                    comp_r: list[int] = []
                    q_t = [n0]
                    visited_t.add(n0)
                    while q_t:
                        cur_n = q_t.pop()
                        if cur_n in legal_by_nid:
                            comp_r.append(legal_by_nid[cur_n])
                        for nb in tier_adj.get(cur_n, ()):
                            if nb not in visited_t and nb in legal_by_nid:
                                visited_t.add(nb)
                                q_t.append(nb)
                    if len(comp_r) > len(best_comp):
                        best_comp = comp_r
                if len(best_comp) >= 2:
                    t_sorted = tuple(sorted(best_comp))
                    cand_sets.append((t_sorted, False))
                    cand_sets.append((t_sorted, True))
    for p_cnt in range(1, len(ordered_legal)):
        pref = tuple(ordered_legal[:p_cnt])
        cand_sets.append((pref, False))
        if any(excess_lat_by_nid.get(pn[r], 0.0) > 1e-6 for r in pref):
            cand_sets.append((pref, True))

    for cand, coup in cand_sets:
        ckey = (tuple(sorted(cand)), coup)
        if ckey in seen_cands:
            continue
        seen_cands.add(ckey)
        c_u, cm_u, ms_u, sh_u, act_u = _eval_subset(cand, couple_arrival_lat=coup)
        if ms_u < best_ms - 1e-6 or (abs(ms_u - best_ms) <= 1e-6 and len(act_u) < len(best_sub)):
            best_sub, best_c, best_cm, best_ms, best_sh = act_u, c_u, cm_u, ms_u, sh_u

    active_set = set(best_sub)
    active_nids = tuple(pn[r] for r in range(ws) if r in active_set)
    dropped_nids = tuple(pn[r] for r in range(ws) if r not in active_set)
    contrib_mask = sum(1 << r for r in active_set)
    spd = round(full_ms / max(best_ms, 1e-6), 4) if best_ms > 0.0 else 1.0
    return StageParticipantSubsetPlan(
        active_participants=active_nids,
        dropped_participants=dropped_nids,
        contributors_mask=contrib_mask,
        rank_shard_counts=best_sh,
        active_compute_us=round(best_c, 4),
        active_comm_us=round(best_cm, 4),
        active_makespan_us=round(best_ms, 4),
        full_cluster_makespan_us=round(full_ms, 4),
        speedup_vs_full=spd,
    )


__all__ = [
    "AliasSlice", "AsyncOp", "ClusterCollectiveSpec", "CollectiveExecutionPlan",
    "CollectiveOp", "CollectiveStage", "CollectiveStagePlan", "CollectiveStageToken", "CrossingEpilogueFusion", "DagExecutionSchedule",
    "ExecutionLoweringPlan", "ExecutionTransport", "PersistentKernelPlan", "TriggerSource",
    "InterconnectFabric", "InterconnectLink", "LinearTypestateError", "MemorySpace", "OpConcurrencyPlan",
    "OrthoTransformKind", "OuterAxisFissionPlan", "PCIE5_X16_P2P_LINK", "Placement", "RowOpKind",
    "StageFlowSlice", "StageParticipantSubsetPlan", "StratumPackKind", "StratumPlacementPlan", "StratumRankAssignment",
    "SyncDomain", "TB5_MESH0_RDMA_LINK", "TileIndexMap", "TileIndexMapKind", "TpRankCandidate",
    "TileOpExpr", "TileStageToken", "TileTransferEdge", "TransferMechanism",
    "DEFAULT_TRANSFER_CODEC", "adjoint_collective_op", "adjoint_tile_transfer_edge",
    "ir_ortho", "ir_pack", "ir_row_op", "ir_source", "solve_collective_execution_plan", "solve_fabric_rank_permutation",
    "solve_mixed_stratum_tp_plan", "solve_stage_participant_subset", "solve_tp_candidate_collective", "solve_tp_rank_candidates", "verify_disjoint_aliases",
    "verify_linear_collective_tokens", "verify_linear_tokens", "verify_solved_sync_edges",
]
