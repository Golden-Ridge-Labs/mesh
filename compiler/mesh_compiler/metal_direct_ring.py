# SPDX-License-Identifier: Apache-2.0
"""Singular AOT Static-Schedule Edge-DMA Runtime & AIR Lowerer (SPEC-09).

Lowers all compiled collectives (`allreduce`, `reducescatter`, `allgather`, `all_to_all`,
`broadcast`, `p2p`) across world sizes (2..32), topologies (1-hop + relay), and transports
(`direct-nhi` + `ibv`) onto the singular `mesh_aot_*` static TX/RX descriptor schedule.
"""

from __future__ import annotations

from .physical_types import BufferRef
from .operation_types import ScalarBinaryOp, ScalarCmpOp, ScalarUnaryOp, TransportKind

from .operation_types import AwaitMode, BarrierOrder, StageRole, CollectiveAlgebra, MonoidKind

from .codec_types import Direction

from .codec_algebra import CodecExpr, ATOM_WIRE_BF16, ATOM_FP32, codec_expr_tag, unwrap_codec_transforms

from collections.abc import Mapping, Sequence
import ctypes
from dataclasses import dataclass, replace
import hashlib
import struct
from threading import Lock
from typing import Any

from .abi_schema import METAL_TRANSPORT_OPCODE, METAL_TRANSPORT_KIND, MESH_PAGE_BYTES as _MESH_PAGE_BYTES, WIRE_CODEC_PAGE_SPEC, is_compressed_wire_codec, resolve_wire_page_spec
from .air_emitter import (
    AirKernelSpec,
    AirModuleBuilder,
    _emit_air_pub_epilogue_ir,
    _emit_fwht64_ssa,
    _emit_rad_sign_hoist,
    _f32_llvm_hex,
    compile_air_metallib,
)
from .hardware_model import AirCapability
from .page_table_ir import SlabOwnership, CooperativePageTablePlan, PersistentStatePort, ProgramPageTableEntry, pack_cooperative_page_table
from .solved_graph_executor import bind_cdll_symbols

_MTL_PAGE_ALIGN = 16384
_MESH_PORTS = 8
_K_GEN_SLOTS = 4
_MAX_ROW_STRIPS = 16
_AOT_TRAILER_BYTES = 64
_AOT_NO_RELAY = 0xFFFF
from .basis_gauge_types import RAD_FWHT64_BASIS

_RAD_SIGN_MASK = (~int(RAD_FWHT64_BASIS.rad_sign_mask)) & ((1 << 64) - 1)
_VALID_COLLECTIVES = frozenset({CollectiveAlgebra.ALLREDUCE, CollectiveAlgebra.REDUCESCATTER, CollectiveAlgebra.ALLGATHER, CollectiveAlgebra.ALL_TO_ALL, CollectiveAlgebra.BROADCAST, CollectiveAlgebra.P2P})
_REDUCE_COLLECTIVES = frozenset({"allreduce", "reducescatter"})
_GATHER_COLLECTIVES = frozenset({"allgather", "all_to_all"})


def wire_codec_pages_for_elems(n_elems: int, wire_codec: CodecExpr, *, elem_bytes: int = 2) -> int:
    wc = wire_codec
    if is_compressed_wire_codec(wc):
        bpp = resolve_wire_page_spec(wc)[0]
        return max(1, (max(1, (max(1, int(n_elems)) + 63) // 64) + bpp - 1) // bpp)
    return max(1, (max(1, int(n_elems)) * max(1, int(elem_bytes)) + _MESH_PAGE_BYTES - 1) // _MESH_PAGE_BYTES)


_u16, _u32, _u64, _f32, _vp, _ci, _cs = (
    ctypes.c_uint16, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_float, ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t,
)


class _MeshHdrPrefix(ctypes.Structure):
    _fields_ = tuple((n, _u32) for n in ("magic", "version", "pgsz", "block", "entries", "node", "streams", "clients")) + tuple(
        (n, _u64) for n in (
            "table_off", "arena_off", "ring_off", "pool_off", "bridge_off", "stream_off", "client_off", "data_off",
            "length", "boot", "bridge_pid", "serial", "attached", "map", "map_off", "map_version", "flat_pages",
        )
    )


class _MeshAotTxOp(ctypes.Structure):
    _fields_ = (("src_page", _u32), ("n_pages", _u16), ("tail_off", _u16), ("tail_page", _u32), ("flags", _u32))


class _MeshAotRxOp(ctypes.Structure):
    _fields_ = (("dst_page", _u32), ("n_pages", _u16), ("tail_off", _u16), ("tail_page", _u32), ("relay_port", _u16), ("relay_tx_op", _u16))


assert ctypes.sizeof(_MeshAotTxOp) == 16 and ctypes.sizeof(_MeshAotRxOp) == 16


class _MeshAotRingInfo(ctypes.Structure):
    _fields_ = (("num_slots", _u32), ("num_ports", _u32), ("base_ptr", _vp), ("map_bytes", _cs), ("port_kick_u64_off", _u32 * _MESH_PORTS))


class _MeshDmaCaps(ctypes.Structure):
    _fields_ = (
        tuple((n, _u32) for n in ("page_bytes", "bulk_stride_pages", "direct_ring_slots", "gpu_ring_slots", "gen_slots", "desc_flush_entries", "max_wrs_per_desc", "lane_wr_depth", "max_row_strips"))
        + (("hop_alpha_us", _f32), ("doorbell_alpha_us", _f32), ("db_gather_alpha_us", _f32), ("gpu_cores", _u32), ("gpu_sram_bytes", _u32))
    )


@dataclass(frozen=True)
class LiveMeshDmaCaps:
    page_bytes: int; bulk_stride_pages: int; direct_ring_slots: int; gpu_ring_slots: int; gen_slots: int
    lane_wr_depth: int; max_row_strips: int; hop_alpha_us: float; doorbell_alpha_us: float; db_gather_alpha_us: float
    is_direct_nhi: bool; is_aot_nhi: bool = True

@dataclass
class _GenStripPlan:
    pushes: tuple[tuple[int, int], ...]  # (port_idx, tx_op_idx)

@dataclass
class DirectRingCrossing:
    def __post_init__(self) -> None:
        object.__setattr__(self, "collective_kind", CollectiveAlgebra(self.collective_kind))
        object.__setattr__(self, "monoid_kind", MonoidKind(self.monoid_kind))
        object.__setattr__(self, "await_mode", AwaitMode(self.await_mode))

    crossing_id: int; op_id: str; collective_kind: CollectiveAlgebra; fused_producer_op_id: str | None
    in_bytes: int; out_bytes: int; xfer_bytes: int; shard_bytes: int; total_elems: int
    dtype_str: str; monoid_kind: MonoidKind; await_mode: AwaitMode; sharded_tx: bool; has_tx: bool
    tx_pages: int; rx_pages_per_peer: int; pages_per_frame: int; strip_count: int
    expected_tgs_per_strip: int; row_tiles_per_strip: int; n_peers: int; slots_per_peer: int
    tx_bufs: tuple[Any, ...]; rx_bufs: tuple[tuple[Any, ...], ...]; rx_peer_va_bufs: tuple[Any, ...]
    tx_trailer_bufs: tuple[Any, ...]; rx_trailer_bufs: tuple[Any, ...]; pub_cfg_bufs: tuple[Any, ...]
    pub_done_bufs: tuple[Any, ...]; await_cfg_bufs: tuple[Any, ...]; page_slot_buf: Any
    strip_plans: tuple[tuple[_GenStripPlan, ...], ...]; relay_bufs: tuple[Any, ...] = ()
    is_aot_nhi: bool = True; wire_codec: CodecExpr = ATOM_WIRE_BF16; sync_contract: Any = None
    slab_buf: Any = None; page_table_plan: CooperativePageTablePlan | None = None
    strip_axis: str = "row"; rows: int = 1; cols: int = 0
    rank_shard_bytes: tuple[int, ...] = ()
    rank_byte_offsets: tuple[int, ...] = ()
    skip_own_add: int = 0
    rank_shard_pages: tuple[int, ...] = ()
    rank_page_offsets: tuple[int, ...] = ()
    total_gather_pages: int = 0
    quotient_plan: Any = None
    page_table_slab_offset: int | None = None
    group_expected_counts: tuple[int, ...] = ()
    group_row_ends: tuple[int, ...] = ()


def compute_metal_group_expected_counts(
    eff_gx: int,
    eff_gy: int,
    *,
    strip_count: int,
    strip_axis: str = "row",
    q_plan: Any = None,
    fused_producer: bool = False,
) -> tuple[tuple[int, ...], int, int]:
    """Compute exact per-group completion thresholds ``(group_counts, fallback_exp, row_tiles_per_strip)``."""
    counts, exp0, rps, _ends = compute_metal_group_partition(
        eff_gx, eff_gy, strip_count=strip_count, strip_axis=strip_axis,
        q_plan=q_plan, fused_producer=fused_producer,
    )
    return counts, exp0, rps


def compute_metal_group_partition(
    eff_gx: int,
    eff_gy: int,
    *,
    strip_count: int,
    strip_axis: str = "row",
    q_plan: Any = None,
    fused_producer: bool = False,
) -> tuple[tuple[int, ...], int, int, tuple[int, ...]]:
    """Compute exact ``(group_counts, fallback_exp, row_tiles_per_strip, group_row_ends)`` for ``pub_cfg``."""
    from .tile_morphism_ir import _balanced_bounds

    def _prefix(vals: Sequence[int]) -> tuple[int, ...]:
        out: list[int] = []
        acc = 0
        for v in vals:
            acc += int(v)
            out.append(acc)
        return tuple(out)

    gx = max(1, int(eff_gx))
    gy = max(1, int(eff_gy))
    tot = gx * gy
    ax = str(strip_axis or "row").strip().lower()
    sc = max(1, int(strip_count))
    if q_plan is not None and fused_producer and int(getattr(q_plan, "group_count", 1) or 1) > 1:
        q_rg = max(1, int(getattr(q_plan, "row_groups", 1) or 1))
        q_cg = max(1, int(getattr(q_plan, "col_groups", 1) or 1))
        raw_gtc = tuple(int(c) for c in (getattr(q_plan, "group_tile_counts", ()) or ()) if int(c) > 0)
        raw_rag = tuple(int(e) for e in (getattr(q_plan, "ragged_group_extents", ()) or ()) if int(e) > 0)
        if ax == "ragged" and raw_rag:
            if sum(raw_rag) == gx:
                counts = tuple(e * gy for e in raw_rag)
                return counts, counts[0], max(1, raw_rag[0]), _prefix(raw_rag)
            if raw_gtc and sum(raw_gtc) == tot:
                return raw_gtc, raw_gtc[0], max(1, raw_gtc[0] // gy), _prefix(tuple(max(1, c // gy) for c in raw_gtc))
            r_bnds = _balanced_bounds(gx, min(gx, len(raw_rag)))
            counts = tuple((r1 - r0) * gy for r0, r1 in r_bnds)
            return counts, counts[0], max(1, r_bnds[0][1] - r_bnds[0][0]), tuple(r1 for _r0, r1 in r_bnds)
        if raw_gtc and sum(raw_gtc) == tot:
            rps = max(1, gy // q_cg) if ax == "col" else max(1, gx // q_rg)
            div = gx if ax == "col" else gy
            return raw_gtc, raw_gtc[0], rps, _prefix(tuple(max(1, c // max(1, div)) for c in raw_gtc))
        if ax == "2d":
            r_bnds = _balanced_bounds(gx, min(gx, q_rg))
            c_bnds = _balanced_bounds(gy, min(gy, q_cg))
            counts = tuple((r1 - r0) * (c1 - c0) for r0, r1 in r_bnds for c0, c1 in c_bnds)
            return counts, counts[0], max(1, r_bnds[0][1] - r_bnds[0][0]), tuple(r1 for _r0, r1 in r_bnds for _c0, _c1 in c_bnds)
        if ax == "col":
            c_bnds = _balanced_bounds(gy, min(gy, q_cg))
            counts = tuple(gx * (c1 - c0) for c0, c1 in c_bnds)
            return counts, counts[0], max(1, c_bnds[0][1] - c_bnds[0][0]), tuple(c1 for _c0, c1 in c_bnds)
        r_bnds = _balanced_bounds(gx, min(gx, q_rg))
        counts = tuple((r1 - r0) * gy for r0, r1 in r_bnds)
        return counts, counts[0], max(1, r_bnds[0][1] - r_bnds[0][0]), tuple(r1 for _r0, r1 in r_bnds)
    if ax == "col" and fused_producer:
        c_bnds = _balanced_bounds(gy, min(gy, sc))
        counts = tuple(gx * (c1 - c0) for c0, c1 in c_bnds)
        return counts, counts[0], max(1, c_bnds[0][1] - c_bnds[0][0]), tuple(c1 for _c0, c1 in c_bnds)
    r_bnds = _balanced_bounds(gx, min(gx, sc))
    counts = tuple((r1 - r0) * gy for r0, r1 in r_bnds)
    return counts, counts[0], max(1, r_bnds[0][1] - r_bnds[0][0]), tuple(r1 for _r0, r1 in r_bnds)


def pack_pub_cfg_words(
    *,
    strip_count: int,
    expected_tgs_per_strip: int,
    row_tiles_per_strip: int,
    total_qwords: int,
    group_expected_counts: Sequence[int],
    strip_pushes: Sequence[Sequence[tuple[int, int]]],
    port_u64_off: Sequence[int] | Mapping[int, int],
    sharded_tx: bool = False,
    pages_per_frame: int = 0,
    shard_bytes: int = 0,
    group_row_ends: Sequence[int] = (),
) -> tuple[list[int], list[tuple[int, int, int]]]:
    """Serialize ``pub_cfg`` with 4-word per-group entries ``(push_off, push_cnt, group_expected_tgs, group_row_end)``."""
    sc = max(1, int(strip_count))
    words = [sc, int(expected_tgs_per_strip), int(row_tiles_per_strip), int(total_qwords)] + [0] * (4 * sc)
    w_off = len(words)
    kick_meta: list[tuple[int, int, int]] = []
    acc_end = 0
    for s in range(sc):
        pushes = strip_pushes[s] if s < len(strip_pushes) else ()
        g_exp = int(group_expected_counts[s]) if s < len(group_expected_counts) else int(expected_tgs_per_strip)
        if s < len(group_row_ends) and int(group_row_ends[s]) > 0:
            g_end = int(group_row_ends[s])
        else:
            acc_end += max(0, g_exp)
            g_end = acc_end
        words[4 + 4 * s] = w_off
        words[5 + 4 * s] = len(pushes)
        words[6 + 4 * s] = max(0, g_exp)
        words[7 + 4 * s] = max(0, g_end)
        for port_idx, tx_op_idx in pushes:
            p_off = int(port_u64_off[port_idx])
            kick_meta.append((int(port_idx), w_off, p_off))
            words.extend((p_off, int(tx_op_idx) + 1, 0))
            w_off += 3
    if sharded_tx:
        words.extend((int(pages_per_frame), int(shard_bytes)))
    return words, kick_meta


def _bind_mesh0_aot_symbols(lib: ctypes.CDLL, ctx_ptr_ty: Any) -> None:
    P = ctypes.POINTER
    pu32, pu64, pdma, pri = P(_u32), P(_u64), P(_MeshDmaCaps), P(_MeshAotRingInfo)
    specs: tuple[tuple[str, list[Any], Any, bool], ...] = (
        ("mesh_switch_query_dma_caps", [ctx_ptr_ty, _u32, _u32, _u32, _u32, pdma], None, False),
        ("mesh_switch_query_dma_caps_for_peers", [ctx_ptr_ty, pu32, _u32, _u32, _u32, _u32, _u32, pdma], None, True),
        ("mesh_aot_query_peer_ports", [ctx_ptr_ty, _u32, pu32, pu64, _u32], _ci, False),
        ("mesh_aot_acquire_ports", [ctx_ptr_ty, pu32, _u32, pri], _ci, False),
        ("mesh_aot_unbind_ports", [ctx_ptr_ty, pu32, _u32, pu32], _ci, False),
        ("mesh_aot_flush_ports", [ctx_ptr_ty, pu32, pu32, _u32], _ci, False),
        ("mesh_aot_arm_port", [ctx_ptr_ty, _u32, P(_MeshAotTxOp), _u32, P(_MeshAotRxOp), _u32], _ci, False),
        ("mesh_aot_release_ports", [ctx_ptr_ty, pu32, _u32], None, False),
        ("mesh_coord_open", [ctx_ptr_ty, _ci, _ci, ctypes.c_char_p, _u32], _vp, False),
        ("mesh_coord_node", [_vp, _ci], _u32, False),
        ("mesh_coord_allgather", [_vp, _vp, _vp, _cs, _u32], _ci, False),
        ("mesh_coord_barrier", [_vp, _u32], _ci, False),
        ("mesh_coord_close", [_vp], None, False),
    )
    bind_cdll_symbols(lib, specs)


def _align_nocopy_region(ptr: int, nbytes: int) -> tuple[int, int, int]:
    aligned = ptr & ~(_MTL_PAGE_ALIGN - 1)
    bias = ptr - aligned
    return aligned, bias, ((bias + nbytes + _MTL_PAGE_ALIGN - 1) // _MTL_PAGE_ALIGN) * _MTL_PAGE_ALIGN


def _derive_comm_id(rank_count: int, graph_sig: str) -> str:
    return f"msg_{hashlib.sha256(f'mesh_solved_w{rank_count}:{graph_sig}'.encode('utf-8')).hexdigest()[:12]}"


def _require_page(buf: Any, label: str) -> int:
    p0 = buf.mesh0_base_page
    if p0 is None:
        raise RuntimeError(f"AOT {label} buffer is not /mesh0-backed")
    return int(p0)


class Mesh0AotSession:
    """Singular zero-copy `/mesh0` AOT Static-Schedule Edge-DMA session (direct-nhi + ibv + relay)."""

    def __init__(
        self,
        device: Any,
        *,
        rank: int,
        world_size: int,
        comm_id: str | None = None,
        graph_sig: str = "",
        gpu_cores: int = 32,
        gen_slots: int = _K_GEN_SLOTS,
        total_crossings: int = 1,
        timeout_ms: int = 30000,
        op_slabs: Mapping[str, SlabOwnership] | None = None,
        page_table_buf: Any | None = None,
    ) -> None:
        if device._mesh0 is None or not device._mesh0._attached:
            raise RuntimeError("Mesh0AotSession requires an attached /mesh0 MetalDevice")
        self._device, self._alloc = device, device._mesh0
        self._lib, self._ctx = self._alloc._lib, self._alloc._ctx
        self.rank, self.world_size = int(rank), int(world_size)
        self.gen_slots, self.total_crossings, self.timeout_ms = max(2, int(gen_slots)), max(1, int(total_crossings)), int(timeout_ms)
        self.op_slabs = dict(op_slabs or {})
        self.page_table_buf: Any | None = page_table_buf
        self._bound_slab_keys: set[str | BufferRef] = set()
        self._slab_cursors: dict[str | BufferRef, int] = {}
        self._closed = self._aot_acquired = self._aot_armed = False
        self._coord, self.aot_nhi = 0, True
        self._port_prod = (_u64 * _MESH_PORTS)()
        self.crossings: list[DirectRingCrossing] = []
        self._nocopy_views: list[Any] = []
        self._rank_direct_ports: dict[int, tuple[int, ...]] = {}
        self._all_aot_ports: tuple[int, ...] = ()
        self._port_tx_ops_by_gen: dict[int, list[list[_MeshAotTxOp]]] = {}
        self._port_rx_ops_by_gen: dict[int, list[list[_MeshAotRxOp]]] = {}
        self._rx_resident_bufs: list[Any] = []
        self._rx_resident_cache: tuple[Any, int] | None = None
        self._fast_step_plan: tuple[tuple[Any, ...], ...] = ()

        _bind_mesh0_aot_symbols(self._lib, ctypes.POINTER(type(self._ctx)))
        hdr = _MeshHdrPrefix.from_address(int(self._ctx.M))
        self.self_node, self.flat_pages = int(hdr.node), int(hdr.flat_pages)
        ctx_ref = ctypes.byref(self._ctx)

        cid = (comm_id or _derive_comm_id(self.world_size, graph_sig)).encode("utf-8")
        c_ptr = int(self._lib.mesh_coord_open(ctx_ref, self.rank, self.world_size, cid, self.timeout_ms) or 0)
        if not c_ptr:
            self.close()
            raise RuntimeError(f"mesh_coord_open failed (rank={self.rank}, world_size={self.world_size}, comm={cid!r})")
        self._coord = c_ptr
        self.rank_nodes = tuple(int(self._lib.mesh_coord_node(self._coord, r)) for r in range(self.world_size))
        self.peer_ranks = tuple(r for r in range(self.world_size) if r != self.rank)
        self.peer_nodes = tuple(self.rank_nodes[r] for r in self.peer_ranks)

        raw_caps = _MeshDmaCaps()
        if self.peer_nodes and hasattr(self._lib, "mesh_switch_query_dma_caps_for_peers"):
            pn_arr = (_u32 * len(self.peer_nodes))(*(int(x) for x in self.peer_nodes))
            self._lib.mesh_switch_query_dma_caps_for_peers(ctx_ref, pn_arr, len(self.peer_nodes), self.gen_slots, _MAX_ROW_STRIPS, int(gpu_cores), 32768, ctypes.byref(raw_caps))
        else:
            self._lib.mesh_switch_query_dma_caps(ctx_ref, self.gen_slots, _MAX_ROW_STRIPS, int(gpu_cores), 32768, ctypes.byref(raw_caps))

        local_adj, cand_all_ports, seen_p = [0] * self.world_size, [], set()
        for r in self.peer_ranks:
            p_arr, w_arr = (_u32 * _MESH_PORTS)(), (_u64 * _MESH_PORTS)()
            np_found = int(self._lib.mesh_aot_query_peer_ports(ctx_ref, int(self.rank_nodes[r]), p_arr, w_arr, _MESH_PORTS))
            if np_found > 0:
                p_tup = tuple(int(p_arr[i]) for i in range(np_found))
                self._rank_direct_ports[r], local_adj[r] = p_tup, np_found
                for p in p_tup:
                    if p not in seen_p:
                        seen_p.add(p)
                        cand_all_ports.append(p)
        self._adj: list[tuple[int, ...]] = self._allgather_u32(local_adj)
        if not cand_all_ports:
            self.close()
            raise RuntimeError(
                f"Rank {self.rank} (node {self.self_node}) has 0 live MESH_CABLE_AOT ports to peers {self.peer_nodes}. "
                "Reload mesh-flow so every direct-nhi / ibv link exposes its AOT channel."
            )

        ri, pa = _MeshAotRingInfo(), (_u32 * len(cand_all_ports))(*cand_all_ports)
        rc = int(self._lib.mesh_aot_acquire_ports(ctx_ref, pa, len(cand_all_ports), ctypes.byref(ri)))
        acq_ok = self._allgather_u32([1 if rc == 0 else 0])
        if not all(v[0] == 1 for v in acq_ok):
            if rc == 0:
                self._lib.mesh_aot_release_ports(ctx_ref, pa, len(cand_all_ports))
            self.close()
            raise RuntimeError(f"mesh_aot_acquire_ports failed across ranks (local rc={rc}, all={acq_ok})")

        self._aot_acquired = True
        self._all_aot_ports = tuple(cand_all_ports)
        self.num_slots, self.num_ports = int(ri.num_slots), int(ri.num_ports)
        self.port_u64_off = tuple(int(ri.port_kick_u64_off[p]) for p in range(_MESH_PORTS))
        self.gpu_ring_buf, self.gpu_ring_bias = self._wrap_nocopy(int(ri.base_ptr), int(ri.map_bytes))
        for p in self._all_aot_ports:
            self._port_tx_ops_by_gen[p] = [[] for _ in range(self.gen_slots)]
            self._port_rx_ops_by_gen[p] = [[] for _ in range(self.gen_slots)]

        self.caps = LiveMeshDmaCaps(
            int(raw_caps.page_bytes) or _MESH_PAGE_BYTES, int(raw_caps.bulk_stride_pages) or 8,
            int(raw_caps.direct_ring_slots) or 1024, int(raw_caps.gpu_ring_slots) or 1024,
            int(raw_caps.gen_slots) or self.gen_slots, int(raw_caps.lane_wr_depth) or 64,
            int(raw_caps.max_row_strips) or _MAX_ROW_STRIPS, float(raw_caps.hop_alpha_us),
            float(raw_caps.doorbell_alpha_us), float(raw_caps.db_gather_alpha_us), True, True,
        )

    @property
    def rx_resident_resources(self) -> tuple[Any, int] | None:
        if not self._rx_resident_bufs:
            return None
        if self._rx_resident_cache is None:
            self._rx_resident_cache = ((_vp * len(self._rx_resident_bufs))(*(int(b.handle) for b in self._rx_resident_bufs)), len(self._rx_resident_bufs))
        return self._rx_resident_cache

    def _wrap_nocopy(self, ptr: int, nbytes: int) -> tuple[Any, int]:
        aligned_ptr, bias, map_len = _align_nocopy_region(ptr, nbytes)
        buf = self._device.wrap_nocopy_view(aligned_ptr, map_len)
        self._nocopy_views.append(buf)
        return buf, bias

    def _allgather_u32(self, local_vals: Sequence[int]) -> list[tuple[int, ...]]:
        n = len(local_vals)
        send_buf, recv_buf = (_u32 * n)(*(int(v) for v in local_vals)), (_u32 * (self.world_size * n))()
        rc = int(self._lib.mesh_coord_allgather(self._coord, send_buf, recv_buf, n * 4, self.timeout_ms))
        if rc != 0:
            raise RuntimeError(f"mesh_coord_allgather failed rc={rc}")
        return [tuple(int(recv_buf[r * n + i]) for i in range(n)) for r in range(self.world_size)]

    def _drain_aot_ports(self) -> None:
        if not self._aot_acquired or not self._all_aot_ports:
            return
        n_p = len(self._all_aot_ports)
        pa, rx_armed_arr = (_u32 * n_p)(*self._all_aot_ports), (_u32 * n_p)()
        if (rc := int(self._lib.mesh_aot_unbind_ports(ctypes.byref(self._ctx), pa, n_p, rx_armed_arr))) != 0:
            raise RuntimeError(f"mesh_aot_unbind_ports failed rc={rc}")
        flat = [0] * (self.world_size * _MESH_PORTS)
        port_to_armed = {self._all_aot_ports[i]: int(rx_armed_arr[i]) for i in range(n_p)}
        for pr, ports_p in self._rank_direct_ports.items():
            for c_idx, port in enumerate(ports_p):
                flat[pr * _MESH_PORTS + c_idx] = port_to_armed[port]
        all_flat = self._allgather_u32(flat)
        peer_armed = [0] * n_p
        port_pos = {p: i for i, p in enumerate(self._all_aot_ports)}
        for pr, ports_p in self._rank_direct_ports.items():
            for c_idx, port in enumerate(ports_p):
                peer_armed[port_pos[port]] = int(all_flat[pr][self.rank * _MESH_PORTS + c_idx])
        if any(peer_armed) or any(int(rx_armed_arr[i]) for i in range(n_p)):
            if (rc := int(self._lib.mesh_aot_flush_ports(ctypes.byref(self._ctx), pa, (_u32 * n_p)(*peer_armed), n_p))) != 0:
                raise RuntimeError(f"mesh_aot_flush_ports failed rc={rc}")
        self._aot_armed = False
        self.barrier()

    def build_live_fabric(self, node_arch: Any = None) -> tuple[Any, Any, tuple[int, ...]]:
        """Build the authoritative live ``(InterconnectFabric, DmaDriverCaps, rank_nodes)`` from live ``/mesh0``."""
        from .bridge import probe_live_mesh0_stat
        from .fabric_flow_ir import InterconnectFabric, InterconnectLink, SyncDomain, TransferMechanism
        from .hardware_model import DmaDriverCaps, resolve_node_arch_from_model, resolve_transport_profile

        c = self.caps
        live_caps = DmaDriverCaps(
            page_bytes=int(c.page_bytes), bulk_stride_pages=int(c.bulk_stride_pages),
            direct_ring_slots=int(self.num_slots), gpu_ring_slots=int(self.num_slots), gen_slots=int(self.gen_slots),
            lane_wr_depth=int(c.lane_wr_depth), max_row_strips=int(c.max_row_strips),
        )
        stat = probe_live_mesh0_stat()
        smap = (stat.get("map") or {}) if (isinstance(stat, dict) and stat.get("up")) else {}
        default_tr = "direct-nhi" if c.is_direct_nhi else "ibv"
        pair_meta: dict[tuple[int, int], tuple[int, str]] = {}
        for e in (smap.get("links") or ()):
            if isinstance(e, (list, tuple)) and len(e) >= 2:
                a, b = int(e[0]), int(e[1])
                bps = int(e[2]) if (len(e) > 2 and e[2] is not None and float(e[2]) > 0.0) else 40_000_000_000
                tr = str(e[3]).strip().lower() if (len(e) > 3 and e[3] is not None and str(e[3]).strip()) else default_tr
                pair_meta[(min(a, b), max(a, b))] = (bps, tr)
        default_bps = 80_000_000_000 if any(v[0] >= 60_000_000_000 for v in pair_meta.values()) else 40_000_000_000
        profiles = []
        links, lid = [], 0
        for u in range(self.world_size):
            for v in range(u + 1, self.world_size):
                if (nc := min(int(self._adj[u][v]), int(self._adj[v][u]))) <= 0:
                    continue
                nu, nv = int(self.rank_nodes[u]), int(self.rank_nodes[v])
                bps, tr = pair_meta.get((min(nu, nv), max(nu, nv)), (default_bps, default_tr))
                prof = resolve_transport_profile(bps, tr)
                profiles.append(prof)
                bw, lat = prof.rate_gbs, prof.latency_us
                for ci in range(nc):
                    for s_n, d_n in ((nu, nv), (nv, nu)):
                        links.append(InterconnectLink(f"aot_c{ci:02d}_n{s_n}_to_n{d_n}_{lid}", tr, bw, lat, True, 8, s_n, d_n, 0, 0, bw, bw, TransferMechanism.TB5_MESH0_RDMA_WRITE, SyncDomain.MTL_SHARED_EVENT))
                    lid += 1
        arches: dict[int, Any] = {}
        for src_list in ((stat.get("nodes") if isinstance(stat, dict) else ()), (smap.get("nodes") or ())):
            for nd in (src_list or ()):
                if isinstance(nd, dict) and str(nd.get("model") or ""):
                    nid = nd.get("node") if "node" in nd else nd.get("id")
                    if nid is not None:
                        arches[int(nid)] = resolve_node_arch_from_model(str(nd["model"]))
        if node_arch is not None:
            for nid in self.rank_nodes:
                arches.setdefault(int(nid), node_arch)
        modeled = DmaDriverCaps.from_transport_profiles(profiles, structural=live_caps)
        live_caps = replace(modeled, lane_wr_depth=live_caps.lane_wr_depth)
        return InterconnectFabric("live_mesh0_aot", tuple(links), dma_caps=live_caps, node_arches=arches), live_caps, self.rank_nodes

    def register_crossing(
        self,
        *,
        op_id: str,
        owner_op_id: str,
        stage_plan: Any,
        fused_producer_op_id: str | None,
        total_elems: int,
        dtype_str: str,
        monoid_kind: MonoidKind,
        grid_x: int,
        grid_y: int,
        in_bytes: int | None = None,
        out_bytes: int | None = None,
        participants: Sequence[int] | None = None,
    ) -> DirectRingCrossing:
        """Pure branchless transducer lowering an upstream-solved ``CollectiveStagePlan`` to static AOT edge ops."""
        if stage_plan is None or not hasattr(stage_plan, "flow_slices"):
            raise TypeError(f"Mesh0AotSession.register_crossing({op_id!r}) requires an upstream-solved CollectiveStagePlan; got {type(stage_plan).__name__}")
        if participants:
            pt = tuple(int(x) for x in participants)
            if len(pt) != self.world_size:
                raise RuntimeError(f"Solved plan participants len={len(pt)} != live world_size={self.world_size}")
            if set(pt) == set(self.rank_nodes) and pt != self.rank_nodes:
                raise RuntimeError(f"Solved plan participants {pt} != live rendezvous rank_nodes {self.rank_nodes}")

        ck = stage_plan.collective_kind
        if ck not in _VALID_COLLECTIVES:
            raise ValueError(f"Unsupported collective_kind={ck!r}")
        wc = stage_plan.wire_codec
        if wc not in (ATOM_WIRE_BF16, ATOM_FP32) and not is_compressed_wire_codec(wc):
            raise ValueError(f"Unsupported solved wire_codec={wc!r} for {op_id!r}")
        role = stage_plan.role
        shard_bytes, shard_pages, tx_pages = max(1, int(stage_plan.shard_bytes)), max(1, int(stage_plan.shard_pages)), max(1, int(stage_plan.tx_pages))
        in_b = shard_bytes if in_bytes is None else int(in_bytes)
        out_b = shard_bytes if out_bytes is None else int(out_bytes)
        strip_count, flow_slices = max(1, int(stage_plan.strip_count)), tuple(stage_plan.flow_slices)

        rx_src_ranks = sorted({int(sl.src_rank) for sl in flow_slices if int(sl.dst_rank) == self.rank})
        has_tx = any(int(sl.src_rank) == self.rank for sl in flow_slices)
        skip_own = int(getattr(stage_plan, "skip_own_add", 0) or 0)
        if role in (StageRole.ALL_GATHER, StageRole.PACKED_TREE_BCAST) or skip_own == 2:
            await_mode = AwaitMode.COPY_RX if rx_src_ranks else AwaitMode.NOOP
        elif skip_own == 1:
            await_mode = AwaitMode.REDUCE_RX_ONLY if len(rx_src_ranks) >= 2 else (AwaitMode.COPY_RX if rx_src_ranks else AwaitMode.NOOP)
        elif role in (StageRole.REDUCE_SCATTER, StageRole.CUT_EXCHANGE):
            await_mode = AwaitMode.REDUCE if rx_src_ranks else (AwaitMode.COPY_LOCAL if int(stage_plan.own_stage_idx) < 0 else AwaitMode.NOOP)
        elif ck in _REDUCE_COLLECTIVES:
            await_mode = AwaitMode.REDUCE if rx_src_ranks else (AwaitMode.NOOP if role in (StageRole.PACKED_TREE_ALLREDUCE, StageRole.STREAMING_REDUCE_RELAY) else AwaitMode.COPY_LOCAL)
        elif ck in _GATHER_COLLECTIVES:
            await_mode = AwaitMode.GATHER
        else:
            await_mode = AwaitMode.COPY_RX if rx_src_ranks else AwaitMode.COPY_LOCAL
        raw_rsb = tuple(int(x) for x in (getattr(stage_plan, "rank_shard_bytes", ()) or ()))
        if len(raw_rsb) == self.world_size and sum(raw_rsb) > 0:
            rank_sh_bytes = raw_rsb
            acc_b = 0
            r_boffs: list[int] = []
            for rb in rank_sh_bytes:
                r_boffs.append(acc_b)
                acc_b += rb
            rank_byte_offs = tuple(r_boffs)
        else:
            rank_sh_bytes = tuple(shard_bytes for _ in range(self.world_size))
            rank_byte_offs = tuple(r * shard_bytes for r in range(self.world_size))
        raw_rsp = tuple(int(x) for x in (getattr(stage_plan, "rank_shard_pages", ()) or ()))
        if len(raw_rsp) == self.world_size and sum(raw_rsp) > 0:
            rank_sh_pages = raw_rsp
        else:
            rank_sh_pages = tuple(shard_pages for _ in range(self.world_size))
        acc_p = 0
        r_poffs: list[int] = []
        for rp in rank_sh_pages:
            r_poffs.append(acc_p)
            acc_p += rp
        rank_page_offs = tuple(r_poffs)
        total_gather_pages = max(1, sum(rank_sh_pages))
        sharded_tx = (ck in (CollectiveAlgebra.REDUCESCATTER, CollectiveAlgebra.ALL_TO_ALL)) and (
            is_compressed_wire_codec(wc)
            or any((rb % _MESH_PAGE_BYTES) != 0 for rb in rank_sh_bytes)
            or (len(set(rank_sh_bytes)) > 1)
        )

        q_plan = getattr(stage_plan, "quotient_plan", None)
        strip_axis = str(getattr(q_plan, "axis", None) or getattr(stage_plan, "strip_axis", "row") or "row").strip().lower()
        if q_plan is not None and int(getattr(q_plan, "group_count", 0) or 0) >= 1:
            strip_count = max(strip_count, int(q_plan.group_count))
        cr_rows = max(1, int(getattr(stage_plan, "row_count", 1) or 1))
        cr_cols = max(1, int(total_elems) // cr_rows)
        eff_gx = int(grid_x) if fused_producer_op_id is not None else tx_pages
        eff_gy = int(grid_y) if fused_producer_op_id is not None else 1
        group_expected_counts, expected_tgs_per_strip, row_tiles_per_strip, group_row_ends = compute_metal_group_partition(
            eff_gx, eff_gy,
            strip_count=strip_count, strip_axis=strip_axis, q_plan=q_plan,
            fused_producer=(fused_producer_op_id is not None),
        )
        strip_count = max(1, len(group_expected_counts))

        n_rx_peers = len(rx_src_ranks)
        rx_rank_to_slot = {sr: idx for idx, sr in enumerate(rx_src_ranks)}
        slots_per_peer, page_slot_map = 1, [0] * (max(1, n_rx_peers) * shard_pages)
        for sl in flow_slices:
            if int(sl.dst_rank) == self.rank:
                p_slot, sid = rx_rank_to_slot[int(sl.src_rank)], int(sl.slot_id)
                slots_per_peer = max(slots_per_peer, sid + 1)
                for pg in range(int(sl.page_start), min(shard_pages, int(sl.page_start) + int(sl.page_count))):
                    page_slot_map[p_slot * shard_pages + pg] = sid

        tx_events, rx_events = [], []
        for sl in flow_slices:
            path = sl.path_ranks
            if self.rank not in path:
                continue
            pos = path.index(self.rank)
            is_src, is_dst = (pos == 0), (pos == len(path) - 1)
            is_relay = not is_src and not is_dst
            s_r, d_r, st, sid = int(sl.src_rank), int(sl.dst_rank), int(sl.strip_idx), int(sl.slot_id)
            spg, npg, spb = int(sl.page_start), int(sl.page_count), int(sl.src_page_base)
            if is_src or is_relay:
                nxt = int(path[pos + 1])
                if not (out_ports := self._rank_direct_ports.get(nxt, ())):
                    raise RuntimeError(f"Solved path hop {self.rank}->{nxt} has 0 live AOT ports")
                tx_events.append((pos, s_r, d_r, st, sid, nxt, int(sl.cable_indices[pos]) % len(out_ports), spb, spg, npg, is_relay))
            if is_dst or is_relay:
                prv = int(path[pos - 1])
                if not (in_ports := self._rank_direct_ports.get(prv, ())):
                    raise RuntimeError(f"Solved path hop {prv}->{self.rank} has 0 live AOT ports")
                rx_events.append((pos - 1, s_r, d_r, st, sid, prv, int(sl.cable_indices[pos - 1]) % len(in_ports), spg, npg, is_relay))
        tx_events.sort(key=lambda e: e[:5])
        rx_events.sort(key=lambda e: e[:5])

        # Pack ALL crossing buffers (DMA TX/RX/trailers/relay + GPU control) into ONE cooperative page-table slab.
        page_slot_sz = max(256, len(page_slot_map) * 4)
        total_rx_trailer_bytes = max(_MESH_PAGE_BYTES, ((max(1, n_rx_peers) * slots_per_peer * _AOT_TRAILER_BYTES + _MESH_PAGE_BYTES - 1) // _MESH_PAGE_BYTES) * _MESH_PAGE_BYTES)
        n_non_relay_tx = sum(1 for e in tx_events if not e[10])
        pub_cfg_sz = max(256, (6 + 4 * strip_count + 3 * n_non_relay_tx) * 4)
        pub_done_sz = max(256, strip_count * 64)
        await_cfg_sz = max(256, (16 + 4 * total_gather_pages) * 4)
        va_sz = max(256, n_rx_peers * 8)
        def _port(pid: str, sz: int, al: int) -> PersistentStatePort:
            return PersistentStatePort(pid, pid, pid, sz, align_bytes=al)

        rx_peer_pages = tuple(
            max(1, rank_sh_pages[rx_src_ranks[p_idx]]) if await_mode == AwaitMode.GATHER else shard_pages
            for p_idx in range(n_rx_peers)
        )
        ports: list[PersistentStatePort] = [_port("page_slot", page_slot_sz, 256)]
        for g in range(self.gen_slots):
            ports.extend((
                _port(f"tx_{g}", tx_pages * _MESH_PAGE_BYTES, _MESH_PAGE_BYTES),
                _port(f"tx_tr_{g}", _MESH_PAGE_BYTES, _MESH_PAGE_BYTES),
                _port(f"rx_tr_{g}", total_rx_trailer_bytes, _MESH_PAGE_BYTES),
            ))
            for p_idx in range(n_rx_peers):
                ports.append(_port(f"rx_{g}_{p_idx}", rx_peer_pages[p_idx] * _MESH_PAGE_BYTES, _MESH_PAGE_BYTES))
            if n_rx_peers >= 2:
                ports.append(_port(f"rx_va_{g}", va_sz, 256))
            for r_idx, ev in enumerate(tx_events):
                if ev[10]:
                    ports.append(_port(f"relay_{g}_{r_idx}", (ev[9] + 1) * _MESH_PAGE_BYTES, _MESH_PAGE_BYTES))
            ports.extend((
                _port(f"pub_cfg_{g}", pub_cfg_sz, 256),
                _port(f"pub_done_{g}", pub_done_sz, 256),
                _port(f"await_cfg_{g}", await_cfg_sz, 256),
            ))
        pt_plan = pack_cooperative_page_table(
            (ProgramPageTableEntry(f"crossing_{len(self.crossings)}_{op_id}", 0, (), (), tuple(ports)),),
            page_bytes=_MESH_PAGE_BYTES,
        )
        slab = self.op_slabs.get(owner_op_id)
        req_bytes = int(pt_plan.total_page_table_bytes)
        if (
            slab is not None
            and self.page_table_buf is not None
            and getattr(self.page_table_buf, "mesh0_base_page", None) is not None
            and (slab.offset % _MESH_PAGE_BYTES) == 0
        ):
            slab_key, bound_slab_off, alloc_slab_sz = slab.slab_id, slab.offset, slab.size_bytes
            cur_off = int(self._slab_cursors.get(slab_key, bound_slab_off))
            cur_off = ((cur_off + _MESH_PAGE_BYTES - 1) // _MESH_PAGE_BYTES) * _MESH_PAGE_BYTES
            slab_end = bound_slab_off + alloc_slab_sz
            if alloc_slab_sz <= 0 or (cur_off + req_bytes) > slab_end:
                raise RuntimeError(
                    f"Mesh0AotSession slab {slab_key!r} overflow for {op_id!r}: "
                    f"need [{cur_off}, {cur_off + req_bytes}) ({req_bytes}B) exceeds colored slab "
                    f"[{bound_slab_off}, {slab_end}) ({alloc_slab_sz}B)"
                )
            if (cur_off + req_bytes) > int(self.page_table_buf.nbytes):
                raise RuntimeError(
                    f"Mesh0AotSession slab {slab_key!r} [{cur_off}, {cur_off + req_bytes}) "
                    f"exceeds page_table_buf size {int(self.page_table_buf.nbytes)}B"
                )
            slab_buf = self.page_table_buf.slice(cur_off, req_bytes)
            self._slab_cursors[slab_key] = cur_off + req_bytes
            self._bound_slab_keys.add(slab_key)
        else:
            slab_buf = self._device.alloc_buffer(req_bytes)
        po = pt_plan.persistent_offsets

        def _slice(pid: str, sz: int) -> Any:
            return slab_buf.slice(po[pid], sz)

        page_slot_buf = _slice("page_slot", page_slot_sz)
        page_slot_buf.copy_from_bytes(struct.pack(f"<{len(page_slot_map)}I", *page_slot_map))
        tx_bufs = tuple(_slice(f"tx_{g}", tx_pages * _MESH_PAGE_BYTES) for g in range(self.gen_slots))
        if n_rx_peers >= 2:
            self._rx_resident_bufs.append(slab_buf)
            self._rx_resident_cache = None

        rx_bufs, rx_peer_va_bufs, tx_trailer_bufs, rx_trailer_bufs = [], [], [], []
        pub_cfg_bufs, pub_done_bufs, await_cfg_bufs, strip_plans_all, relay_bufs_all = [], [], [], [], []

        for g in range(self.gen_slots):
            tx_p0 = _require_page(tx_bufs[g], "TX")
            tx_tr = _slice(f"tx_tr_{g}", _MESH_PAGE_BYTES)
            rx_tr = _slice(f"rx_tr_{g}", total_rx_trailer_bytes)
            tx_tr_p0, rx_tr_p0 = _require_page(tx_tr, "trailer"), _require_page(rx_tr, "trailer")

            g_rx_peers = tuple(_slice(f"rx_{g}_{p_idx}", rx_peer_pages[p_idx] * _MESH_PAGE_BYTES) for p_idx in range(n_rx_peers))
            if n_rx_peers >= 2:
                va_buf = _slice(f"rx_va_{g}", va_sz)
                va_buf.copy_from_bytes(struct.pack(f"<{n_rx_peers}Q", *(int(b.gpu_address) for b in g_rx_peers)))
                rx_peer_va_bufs.append(va_buf)

            strip_pushes: list[list[tuple[int, int]]] = [[] for _ in range(strip_count)]
            relay_stg: dict[tuple[int, int, int, int], tuple[int, int, int, int, int]] = {}
            for r_idx, (_pos, s_r, d_r, st, sid, nxt, out_cab, spb, spg, npg, is_relay) in enumerate(tx_events):
                out_port = self._rank_direct_ports[nxt][out_cab]
                tx_list = self._port_tx_ops_by_gen[out_port][g]
                local_tx_idx = len(tx_list)
                if not is_relay:
                    tx_list.append(_MeshAotTxOp(tx_p0 + spb + spg, npg, 0, tx_tr_p0, 0))
                    strip_pushes[st].append((out_port, local_tx_idx))
                else:
                    stg_buf = _slice(f"relay_{g}_{r_idx}", (npg + 1) * _MESH_PAGE_BYTES)
                    relay_bufs_all.append(stg_buf)
                    stg_p0 = _require_page(stg_buf, "relay")
                    tx_list.append(_MeshAotTxOp(stg_p0, npg, 0, stg_p0 + npg, 0))
                    relay_stg[(s_r, d_r, st, sid)] = (stg_p0, npg, stg_p0 + npg, out_port, local_tx_idx)

            for _in_hop, s_r, d_r, st, sid, prv, in_cab, spg, npg, is_relay in rx_events:
                in_port = self._rank_direct_ports[prv][in_cab]
                if not is_relay:
                    p_idx = rx_rank_to_slot[s_r]
                    rx_p0 = _require_page(g_rx_peers[p_idx], "RX")
                    rx_byte_off = (p_idx * slots_per_peer + sid) * _AOT_TRAILER_BYTES
                    self._port_rx_ops_by_gen[in_port][g].append(
                        _MeshAotRxOp(rx_p0 + spg, npg, rx_byte_off % _MESH_PAGE_BYTES, rx_tr_p0 + rx_byte_off // _MESH_PAGE_BYTES, _AOT_NO_RELAY, 0)
                    )
                else:
                    stg_p0, r_npg, stg_tpg, out_port, local_tx_idx = relay_stg[(s_r, d_r, st, sid)]
                    self._port_rx_ops_by_gen[in_port][g].append(_MeshAotRxOp(stg_p0, r_npg, 0, stg_tpg, out_port, local_tx_idx))

            g_plans = tuple(_GenStripPlan(tuple(ps)) for ps in strip_pushes)
            rx_bufs.append(g_rx_peers)
            tx_trailer_bufs.append(tx_tr)
            rx_trailer_bufs.append(rx_tr)
            strip_plans_all.append(g_plans)
            pub_cfg_bufs.append(_slice(f"pub_cfg_{g}", pub_cfg_sz))
            pub_done_bufs.append(_slice(f"pub_done_{g}", pub_done_sz))
            await_cfg_bufs.append(_slice(f"await_cfg_{g}", await_cfg_sz))

        crossing = DirectRingCrossing(
            len(self.crossings), op_id, ck, fused_producer_op_id, in_b, out_b, shard_bytes, shard_bytes, int(total_elems),
            dtype_str, monoid_kind, await_mode, sharded_tx, has_tx, tx_pages, shard_pages, shard_pages, strip_count,
            expected_tgs_per_strip, row_tiles_per_strip, n_rx_peers, slots_per_peer, tx_bufs, tuple(rx_bufs),
            tuple(rx_peer_va_bufs), tuple(tx_trailer_bufs), tuple(rx_trailer_bufs), tuple(pub_cfg_bufs),
            tuple(pub_done_bufs), tuple(await_cfg_bufs), page_slot_buf, tuple(strip_plans_all), tuple(relay_bufs_all),
            True, wc, getattr(stage_plan, "sync_contract", None), slab_buf, pt_plan, strip_axis, cr_rows, cr_cols,
            rank_shard_bytes=rank_sh_bytes, rank_byte_offsets=rank_byte_offs, skip_own_add=skip_own,
            rank_shard_pages=rank_sh_pages, rank_page_offsets=rank_page_offs, total_gather_pages=total_gather_pages,
            quotient_plan=q_plan, page_table_slab_offset=bound_slab_off,
            group_expected_counts=group_expected_counts,
            group_row_ends=group_row_ends,
        )
        self.crossings.append(crossing)
        return crossing

    def finalize(self) -> None:
        """Flatten per-generation TX/RX schedules 1-to-1, drain prior RX state, arm, and barrier."""
        if self._all_aot_ports:
            tx_gen_base: dict[int, list[int]] = {}
            flat_tx: dict[int, list[_MeshAotTxOp]] = {}
            for port in self._all_aot_ports:
                bases: list[int] = []
                f_tx: list[_MeshAotTxOp] = []
                for g in range(self.gen_slots):
                    bases.append(len(f_tx))
                    f_tx.extend(self._port_tx_ops_by_gen[port][g])
                tx_gen_base[port], flat_tx[port] = bases, f_tx
            for cr in self.crossings:
                cr.strip_plans = tuple(
                    tuple(_GenStripPlan(tuple((p, tx_gen_base[p][g] + l_idx) for p, l_idx in sp.pushes)) for sp in g_strips)
                    for g, g_strips in enumerate(cr.strip_plans)
                )
            self._drain_aot_ports()
            for port in self._all_aot_ports:
                tx_ops = flat_tx[port]
                rx_ops = [
                    _MeshAotRxOp(r.dst_page, r.n_pages, r.tail_off, r.tail_page, r.relay_port, tx_gen_base[r.relay_port][g] + r.relay_tx_op)
                    if r.relay_port < _MESH_PORTS else r
                    for g in range(self.gen_slots) for r in self._port_rx_ops_by_gen[port][g]
                ]
                tx_arr = (_MeshAotTxOp * max(1, len(tx_ops)))(*tx_ops) if tx_ops else None
                rx_arr = (_MeshAotRxOp * max(1, len(rx_ops)))(*rx_ops) if rx_ops else None
                if (rc := int(self._lib.mesh_aot_arm_port(ctypes.byref(self._ctx), int(port), tx_arr, len(tx_ops), rx_arr, len(rx_ops)))) != 0:
                    raise RuntimeError(f"mesh_aot_arm_port(port={port}, tx={len(tx_ops)}, rx={len(rx_ops)}) failed rc={rc}")
            self._aot_armed = True
        self._build_fast_step_plan()
        self.barrier()

    def _build_fast_step_plan(self) -> None:
        """Pre-populate static `pub_cfg`/`await_cfg` buffers once and cache direct ctypes patch pointers."""
        plans_by_g: list[tuple[Any, ...]] = []
        for g in range(self.gen_slots):
            entries: list[Any] = []
            for cr in self.crossings:
                elem_b_cr = 4 if str(cr.dtype_str).strip().lower() in ("f32", "fp32", "float32") else 2
                kick_bytes = int(cr.rank_shard_bytes[self.rank]) if (cr.collective_kind == CollectiveAlgebra.ALLGATHER and self.rank < len(cr.rank_shard_bytes) and cr.rank_shard_bytes[self.rank] > 0) else cr.in_bytes
                total_qwords = (kick_bytes // elem_b_cr) if is_compressed_wire_codec(cr.wire_codec) else (kick_bytes + 7) // 8
                words, kick_meta = pack_pub_cfg_words(
                    strip_count=cr.strip_count,
                    expected_tgs_per_strip=cr.expected_tgs_per_strip,
                    row_tiles_per_strip=cr.row_tiles_per_strip,
                    total_qwords=total_qwords,
                    group_expected_counts=cr.group_expected_counts,
                    strip_pushes=tuple(sp.pushes for sp in cr.strip_plans[g]),
                    port_u64_off=self.port_u64_off,
                    sharded_tx=bool(cr.sharded_tx),
                    pages_per_frame=cr.pages_per_frame,
                    shard_bytes=cr.shard_bytes,
                    group_row_ends=cr.group_row_ends,
                )
                cr.pub_cfg_bufs[g].copy_from_bytes(struct.pack(f"<{len(words)}I", *words))
                pps_aw = max(1, cr.pages_per_frame // max(1, cr.strip_count))
                aw_elems = (int(cr.rank_shard_bytes[self.rank]) // elem_b_cr) if (cr.collective_kind == CollectiveAlgebra.REDUCESCATTER and self.rank < len(cr.rank_shard_bytes) and cr.rank_shard_bytes[self.rank] > 0) else cr.total_elems
                bps_aw = max(1, ((aw_elems + 63) // 64) // max(1, cr.strip_count))
                rx_r_to_slot = {sr: idx for idx, sr in enumerate(sorted({r for r in range(self.world_size) if r != self.rank and (r >= len(cr.rank_shard_pages) or cr.rank_shard_pages[r] > 0)}))}
                local_insert_pos = sum(1 for sr in rx_r_to_slot if sr < self.rank)
                aw_words = [0, 0, aw_elems, cr.n_peers, cr.slots_per_peer, cr.pages_per_frame, cr.shard_bytes, self.rank, pps_aw, bps_aw, 0, cr.strip_count, local_insert_pos, 0, 0, 0]
                if len(cr.rank_shard_pages) == self.world_size and len(cr.rank_shard_bytes) == self.world_size:
                    for r_id in range(self.world_size):
                        r_pgs = int(cr.rank_shard_pages[r_id])
                        r_bo = int(cr.rank_byte_offsets[r_id])
                        r_bl = int(cr.rank_shard_bytes[r_id])
                        p_slot_u32 = 0xFFFFFFFF if r_id == self.rank else rx_r_to_slot.get(r_id, 0)
                        for pg_in in range(r_pgs):
                            aw_words.extend((p_slot_u32, pg_in, r_bo, r_bl))
                cr.await_cfg_bufs[g].copy_from_bytes(struct.pack(f"<{len(aw_words)}I", *aw_words))
                tx_ptr = ctypes.cast(int(cr.tx_trailer_bufs[g].ptr), ctypes.POINTER(_u64))
                aw_ep_ptr = ctypes.cast(int(cr.await_cfg_bufs[g].ptr), ctypes.POINTER(_u64))
                aw_lg_ptr = ctypes.cast(int(cr.await_cfg_bufs[g].ptr) + 40, ctypes.POINTER(_u32))
                pub_base = int(cr.pub_cfg_bufs[g].ptr)
                k_ptrs = tuple((p_idx, ctypes.cast(pub_base + wo * 4, ctypes.POINTER(_u32)), base_off) for p_idx, wo, base_off in kick_meta)
                entries.append((cr.crossing_id, tx_ptr, aw_ep_ptr, aw_lg_ptr, k_ptrs))
            plans_by_g.append(tuple(entries))
        self._fast_step_plan = tuple(plans_by_g)

    def barrier(self) -> None:
        if self._coord and (rc := int(self._lib.mesh_coord_barrier(self._coord, self.timeout_ms))) != 0:
            raise RuntimeError(f"mesh_coord_barrier failed rc={rc}")

    def _register_native_ring_patches(self, lib: ctypes.CDLL, graph: int) -> None:
        if not self.crossings:
            return
        if not self._fast_step_plan:
            self._build_fast_step_plan()
        if lib.mesh_metal_graph_set_ring_patch_counters(
            graph, max(1, len(self.crossings)), self.num_slots - 1, self._port_prod,
        ) != 0:
            raise RuntimeError("Failed to register native ring counters")
        word_ptr = ctypes.POINTER(_u32)
        for g_slot, crossings in enumerate(self._fast_step_plan):
            for cid, tx, await_epoch, local_gen, kicks in crossings:
                n = len(kicks)
                words = (word_ptr * n)(*(word for _, word, _ in kicks))
                ports = (_u32 * n)(*(port for port, _, _ in kicks))
                bases = (_u32 * n)(*(base for _, _, base in kicks))
                if lib.mesh_metal_graph_add_ring_crossing_patch(
                    graph, g_slot, cid, tx, await_epoch, local_gen, n, words, ports, bases,
                ) != 0:
                    raise RuntimeError(f"Failed to register native ring patch for crossing {cid}, slot {g_slot}")

    def prepare_step(self, step_gen: int) -> int:
        """Zero-allocation direct-pointer patch of per-step `epoch64`, `local_gen`, and kick-slot offsets."""
        sg = int(step_gen)
        g_slot, n_c, mask = sg % self.gen_slots, max(1, len(self.crossings)), self.num_slots - 1
        local_gen = (sg // self.gen_slots) + 1
        ep_base = sg * n_c + 1
        if not self._fast_step_plan:
            self._build_fast_step_plan()
        prod = self._port_prod
        for cid, tx_ptr, aw_ep_ptr, aw_lg_ptr, k_ptrs in self._fast_step_plan[g_slot]:
            ep = ep_base + cid
            tx_ptr[0] = ep
            aw_ep_ptr[0] = ep
            aw_lg_ptr[0] = local_gen
            for p_idx, k_ptr, base_off in k_ptrs:
                sl = prod[p_idx]
                prod[p_idx] = sl + 1
                k_ptr[0] = base_off + (sl & mask)
        return g_slot

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._aot_acquired:
            try:
                if self._aot_armed and self._coord:
                    self.barrier()
                    self._drain_aot_ports()
            finally:
                self._lib.mesh_aot_release_ports(ctypes.byref(self._ctx), (_u32 * len(self._all_aot_ports))(*self._all_aot_ports), len(self._all_aot_ports))
                self._aot_acquired = False
        for cr in self.crossings:
            if cr.slab_buf is not None:
                cr.slab_buf.close()
        self.crossings.clear()
        self._rx_resident_bufs.clear()
        self._rx_resident_cache = None
        for v in self._nocopy_views:
            v.close()
        self._nocopy_views.clear()
        if self._coord:
            self._lib.mesh_coord_close(self._coord)
            self._coord = 0


def _air_ld(w: int, ptr: str, coherent: bool) -> str:
    al = w // 8
    return f"call i{w} @air.load.system_coherent.volatile.i{w}.p1i{w}(i{w} addrspace(1)* noundef align {al} {ptr}) #9" if coherent else f"load i{w}, i{w} addrspace(1)* {ptr}, align {al}"


def _air_st(w: int, val: str, ptr: str, coherent: bool) -> str:
    al = w // 8
    return f"call void @air.store.system_coherent.volatile.i{w}.p1i{w}(i{w} {val}, i{w} addrspace(1)* noundef align {al} {ptr}) #9" if coherent else f"store i{w} {val}, i{w} addrspace(1)* {ptr}, align {al}"


def _emit_unpack_ir(w_var: str, pfx: str, is_f32: bool) -> tuple[str, tuple[str, ...]]:
    ls, vs = [], []
    n, bits, ity = (2, 32, "i32") if is_f32 else (4, 16, "i16")
    for k in range(n):
        sh = w_var if k == 0 else f"%{pfx}_s{k}"
        if k:
            ls.append(f"  {sh} = lshr i64 {w_var}, {k * bits}")
        ls.append(f"  %{pfx}_u{k} = trunc i64 {sh} to {ity}")
        if is_f32:
            ls.append(f"  %{pfx}_f{k} = bitcast i32 %{pfx}_u{k} to float")
        else:
            ls.append(f"  %{pfx}_b{k} = bitcast i16 %{pfx}_u{k} to bfloat")
            ls.append(f"  %{pfx}_f{k} = fpext bfloat %{pfx}_b{k} to float")
        vs.append(f"%{pfx}_f{k}")
    return "\n".join(ls), tuple(vs)


def _emit_comb_ir(a: str, b: str, dst: str, mk: MonoidKind) -> str:
    if mk == MonoidKind.SUM:
        return f"  {dst} = fadd fast float {a}, {b}"
    if mk == MonoidKind.MAX:
        return f"  {dst} = call fast float @air.fast_fmax.f32(float {a}, float {b}) #11"
    if mk == MonoidKind.MIN:
        return f"  {dst}_lt = fcmp fast olt float {a}, {b}\n  {dst} = select i1 {dst}_lt, float {a}, float {b}"
    return f"  {dst} = fadd fast float {b}, 0.000000e+00"


def emit_scalar_expr_air(expr: Any, env: dict[str, str], pfx: str, counter: list[int] | None = None) -> tuple[str, str]:
    """Lower an arbitrary ``ScalarExpr`` AST directly to Apple AIR64 LLVM IR SSA instructions."""
    from .algebra import ScalarBinary, ScalarConst, ScalarSelect, ScalarUnary, ScalarVar

    ctr = counter if counter is not None else [0]

    def _tmp() -> str:
        ctr[0] += 1
        return f"%{pfx}_t{ctr[0]}"

    if isinstance(expr, ScalarConst):
        return "", _f32_llvm_hex(float(expr.value))
    if isinstance(expr, ScalarVar):
        if expr.name not in env:
            raise KeyError(f"emit_scalar_expr_air: unbound variable {expr.name!r} (available={sorted(env)})")
        return "", env[expr.name]
    if isinstance(expr, ScalarUnary):
        ir_x, vx = emit_scalar_expr_air(expr.x, env, pfx, ctr)
        dst = _tmp()
        op = expr.op
        if op == ScalarUnaryOp.NEG:
            return f"{ir_x}  {dst} = fneg fast float {vx}\n", dst
        if op == ScalarUnaryOp.ABS:
            return f"{ir_x}  {dst} = call fast float @air.fast_fabs.f32(float {vx}) #4\n", dst
        if op == ScalarUnaryOp.EXP:
            return f"{ir_x}  {dst} = call fast float @air.fast_exp.f32(float {vx}) #4\n", dst
        if op == ScalarUnaryOp.LOG:
            return f"{ir_x}  {dst} = call fast float @air.fast_log.f32(float {vx}) #4\n", dst
        if op == ScalarUnaryOp.RSQRT:
            return f"{ir_x}  {dst} = call fast float @air.fast_rsqrt.f32(float {vx}) #4\n", dst
        if op == ScalarUnaryOp.SQRT:
            cpos, rsq, mul = _tmp(), _tmp(), _tmp()
            return (
                f"{ir_x}  {cpos} = fcmp fast ogt float {vx}, 0.000000e+00\n"
                f"  {rsq} = call fast float @air.fast_rsqrt.f32(float {vx}) #4\n"
                f"  {mul} = fmul fast float {vx}, {rsq}\n"
                f"  {dst} = select i1 {cpos}, float {mul}, float 0.000000e+00\n"
            ), dst
        if op == ScalarUnaryOp.TANH:
            return f"{ir_x}  {dst} = call fast float @air.fast_tanh.f32(float {vx}) #4\n", dst
        if op == ScalarUnaryOp.RELU:
            return f"{ir_x}  {dst} = call fast float @air.fast_fmax.f32(float {vx}, float 0.000000e+00) #4\n", dst
        if op == ScalarUnaryOp.SIGMOID:
            nx, ex, dn = _tmp(), _tmp(), _tmp()
            return (
                f"{ir_x}  {nx} = fneg fast float {vx}\n"
                f"  {ex} = call fast float @air.fast_exp.f32(float {nx}) #4\n"
                f"  {dn} = fadd fast float 1.000000e+00, {ex}\n"
                f"  {dst} = fdiv fast float 1.000000e+00, {dn}\n"
            ), dst
        if op == ScalarUnaryOp.SILU:
            nx, ex, dn, sg = _tmp(), _tmp(), _tmp(), _tmp()
            return (
                f"{ir_x}  {nx} = fneg fast float {vx}\n"
                f"  {ex} = call fast float @air.fast_exp.f32(float {nx}) #4\n"
                f"  {dn} = fadd fast float 1.000000e+00, {ex}\n"
                f"  {sg} = fdiv fast float 1.000000e+00, {dn}\n"
                f"  {dst} = fmul fast float {vx}, {sg}\n"
            ), dst
        raise ValueError(f"emit_scalar_expr_air: unsupported ScalarUnary op {op!r}")
    if isinstance(expr, ScalarBinary):
        ir_a, va = emit_scalar_expr_air(expr.a, env, pfx, ctr)
        ir_b, vb = emit_scalar_expr_air(expr.b, env, pfx, ctr)
        dst = _tmp()
        bop = expr.op
        if bop == ScalarBinaryOp.ADD:
            return f"{ir_a}{ir_b}  {dst} = fadd fast float {va}, {vb}\n", dst
        if bop == ScalarBinaryOp.SUB:
            return f"{ir_a}{ir_b}  {dst} = fsub fast float {va}, {vb}\n", dst
        if bop == ScalarBinaryOp.MUL:
            return f"{ir_a}{ir_b}  {dst} = fmul fast float {va}, {vb}\n", dst
        if bop == ScalarBinaryOp.DIV:
            return f"{ir_a}{ir_b}  {dst} = fdiv fast float {va}, {vb}\n", dst
        if bop == ScalarBinaryOp.MAX:
            return f"{ir_a}{ir_b}  {dst} = call fast float @air.fast_fmax.f32(float {va}, float {vb}) #4\n", dst
        if bop == ScalarBinaryOp.MIN:
            return f"{ir_a}{ir_b}  {dst} = call fast float @air.fast_fmin.f32(float {va}, float {vb}) #4\n", dst
        raise ValueError(f"emit_scalar_expr_air: unsupported ScalarBinary op {bop!r}")
    if isinstance(expr, ScalarSelect):
        ir_l, vl = emit_scalar_expr_air(expr.lhs, env, pfx, ctr)
        ir_r, vr = emit_scalar_expr_air(expr.rhs, env, pfx, ctr)
        ir_t, vt = emit_scalar_expr_air(expr.t_val, env, pfx, ctr)
        ir_f, vf = emit_scalar_expr_air(expr.f_val, env, pfx, ctr)
        pred_map = {ScalarCmpOp.LT: "olt", ScalarCmpOp.LE: "ole", ScalarCmpOp.GT: "ogt", ScalarCmpOp.GE: "oge", ScalarCmpOp.EQ: "oeq", ScalarCmpOp.NE: "one"}
        if expr.cmp_op not in pred_map:
            raise ValueError(f"emit_scalar_expr_air: unsupported ScalarSelect cmp_op {expr.cmp_op!r}")
        cc, dst = _tmp(), _tmp()
        return (
            f"{ir_l}{ir_r}{ir_t}{ir_f}"
            f"  {cc} = fcmp fast {pred_map[expr.cmp_op]} float {vl}, {vr}\n"
            f"  {dst} = select i1 {cc}, float {vt}, float {vf}\n"
        ), dst
    raise TypeError(f"emit_scalar_expr_air: unsupported node {type(expr).__name__}")


def _emit_monoid_combine_aot_ir(
    fold_name: str,
    f_params: Sequence[str],
    combine_ir: Any,
    *,
    carrier_vec_len: int,
    multi_peer: bool,
    local_cached: bool,
    chain_pub: bool,
    wait_local_done: bool,
    sync_contract: Any = None,
    mat_k: int = 0,
) -> str:
    """Emit a universal 1-TG-per-row AIR64 multi-rank fold directly from any ``MonoidCombineIR`` (C0/C1/C2/custom).

    Packed row wire layout (contiguous FP32 floats per row, zero intermediate DRAM materialization):
        - Standard ``MonoidCombineIR``: ``[s_0, ..., s_{ns-1}, v_0, ..., v_{D-1}]``
        - Non-commuting matrix scan (``mat_k >= 2``): ``[A_{0,0}..A_{K-1,K-1}, H_{0,0}..H_{K-1,V-1}]``
    ``cfg[12]`` carries ``local_insert_pos`` (``0..n_peers``) giving the local rank's exact position in
    ascending interval order so non-commutative C2 folds always compose ``I_0 ∘ I_1 ∘ ... ∘ I_{W-1}``.
    """
    chain_ir = _emit_air_pub_epilogue_ir("%group", pfx="mc_pub", sync_contract=sync_contract) if chain_pub else ""
    to_sym = f"@{fold_name}_aw_to"
    spin_ir = _emit_trailer_spin_ir(mode="row_range", bounded=True, barrier_order=BarrierOrder.FENCE_THEN_WG, wait_local_done=wait_local_done, timeout_flag_sym=to_sym)

    # Exact KxK non-commuting matrix scan fold: (A_R, H_R) ∘ (A_L, H_L) = (A_R @ A_L, A_R @ H_L + H_R)
    if int(mat_k) >= 2:
        K = int(mat_k)
        V = max(1, int(carrier_vec_len))
        a_sz = K * K
        h_sz = K * V
        row_f32 = a_sz + h_sz
        row_bytes = row_f32 * 4
        # Thread 0 performs exact ordered KxK + KxV composition in register/alloca scratch per row.
        # Allocate acc_a[K*K], acc_h[K*V], cur_a[K*K], cur_h[K*V], tmp_a[K*K], tmp_h[K*V] in addrspace(0) (private).
        def _ld_elem(is_loc_branch: bool, idx_expr: str, dst: str, pfx: str) -> str:
            if is_loc_branch:
                return (
                    f"  %{pfx}_idx = add nuw i64 %row_base, {idx_expr}\n"
                    f"  %{pfx}_p = getelementptr inbounds float, float addrspace(1)* %loc_f, i64 %{pfx}_idx\n"
                    f"  %{pfx}_i = bitcast float addrspace(1)* %{pfx}_p to i32 addrspace(1)*\n"
                    f"  %{pfx}_r = {_air_ld(32, f'%{pfx}_i', not local_cached)}\n"
                    f"  {dst} = bitcast i32 %{pfx}_r to float\n"
                )
            if multi_peer:
                va_ir, ptr_i32 = _emit_peer_va_ptr("%p_idx", f"%{pfx}_bo", "i32", pfx)
                return (
                    f"  %{pfx}_idx = add nuw i64 %row_base, {idx_expr}\n"
                    f"  %{pfx}_bo = shl nuw i64 %{pfx}_idx, 2\n{va_ir}"
                    f"  %{pfx}_r = {_air_ld(32, ptr_i32, True)}\n"
                    f"  {dst} = bitcast i32 %{pfx}_r to float\n"
                )
            return (
                f"  %{pfx}_idx = add nuw i64 %row_base, {idx_expr}\n"
                f"  %{pfx}_p = getelementptr inbounds float, float addrspace(1)* %rx0_f, i64 %{pfx}_idx\n"
                f"  %{pfx}_i = bitcast float addrspace(1)* %{pfx}_p to i32 addrspace(1)*\n"
                f"  %{pfx}_r = {_air_ld(32, f'%{pfx}_i', True)}\n"
                f"  {dst} = bitcast i32 %{pfx}_r to float\n"
            )

        ld_loc_all = "".join(
            _ld_elem(True, str(e), f"%loc_e{e}", f"ml{e}")
            + f"  %cl_p{e} = getelementptr inbounds [{row_f32} x float], [{row_f32} x float]* %cur_buf, i32 0, i32 {e}\n"
            + f"  store float %loc_e{e}, float* %cl_p{e}, align 4\n"
            for e in range(row_f32)
        )
        ld_peer_all = "".join(
            _ld_elem(False, str(e), f"%pr_e{e}", f"mp{e}")
            + f"  %cp_p{e} = getelementptr inbounds [{row_f32} x float], [{row_f32} x float]* %cur_buf, i32 0, i32 {e}\n"
            + f"  store float %pr_e{e}, float* %cp_p{e}, align 4\n"
            for e in range(row_f32)
        )
        init_copy = "".join(
            f"  %ic_sp{e} = getelementptr inbounds [{row_f32} x float], [{row_f32} x float]* %cur_buf, i32 0, i32 {e}\n"
            f"  %ic_v{e} = load float, float* %ic_sp{e}, align 4\n"
            f"  %ic_dp{e} = getelementptr inbounds [{row_f32} x float], [{row_f32} x float]* %acc_buf, i32 0, i32 {e}\n"
            f"  store float %ic_v{e}, float* %ic_dp{e}, align 4\n"
            for e in range(row_f32)
        )
        # Compose (A_L, H_L) = acc_buf followed by (A_R, H_R) = cur_buf => (A_R @ A_L, A_R @ H_L + H_R)
        mm_lines: list[str] = []
        for e in range(row_f32):
            mm_lines.append(
                f"  %al_p{e} = getelementptr inbounds [{row_f32} x float], [{row_f32} x float]* %acc_buf, i32 0, i32 {e}\n"
                f"  %al_{e} = load float, float* %al_p{e}, align 4\n"
                f"  %cr_p{e} = getelementptr inbounds [{row_f32} x float], [{row_f32} x float]* %cur_buf, i32 0, i32 {e}\n"
                f"  %cr_{e} = load float, float* %cr_p{e}, align 4\n"
            )
        for i in range(K):
            for j in range(K):
                acc_v = "0.000000e+00"
                for m in range(K):
                    pr = f"%ma_p_{i}_{j}_{m}"
                    sm = f"%ma_s_{i}_{j}_{m}"
                    mm_lines.append(f"  {pr} = fmul fast float %cr_{i * K + m}, %al_{m * K + j}\n")
                    mm_lines.append(f"  {sm} = fadd fast float {acc_v}, {pr}\n")
                    acc_v = sm
                idx_a = i * K + j
                mm_lines.append(
                    f"  %na_p{idx_a} = getelementptr inbounds [{row_f32} x float], [{row_f32} x float]* %acc_buf, i32 0, i32 {idx_a}\n"
                    f"  store float {acc_v}, float* %na_p{idx_a}, align 4\n"
                )
        for i in range(K):
            for j in range(V):
                acc_v = f"%cr_{a_sz + i * V + j}"
                for m in range(K):
                    pr = f"%mh_p_{i}_{j}_{m}"
                    sm = f"%mh_s_{i}_{j}_{m}"
                    mm_lines.append(f"  {pr} = fmul fast float %cr_{i * K + m}, %al_{a_sz + m * V + j}\n")
                    mm_lines.append(f"  {sm} = fadd fast float {acc_v}, {pr}\n")
                    acc_v = sm
                idx_h = a_sz + i * V + j
                mm_lines.append(
                    f"  %nh_p{idx_h} = getelementptr inbounds [{row_f32} x float], [{row_f32} x float]* %acc_buf, i32 0, i32 {idx_h}\n"
                    f"  store float {acc_v}, float* %nh_p{idx_h}, align 4\n"
                )
        st_out = "".join(
            f"  %so_p{e} = getelementptr inbounds [{row_f32} x float], [{row_f32} x float]* %acc_buf, i32 0, i32 {e}\n"
            f"  %so_v{e} = load float, float* %so_p{e}, align 4\n"
            f"  %so_b{e} = bitcast float %so_v{e} to i32\n"
            f"  %so_i{e} = add nuw i64 %row_base, {e}\n"
            f"  %so_gp{e} = getelementptr inbounds float, float addrspace(1)* %OUT, i64 %so_i{e}\n"
            f"  %so_gi{e} = bitcast float addrspace(1)* %so_gp{e} to i32 addrspace(1)*\n"
            f"  {_air_st(32, f'%so_b{e}', f'%so_gi{e}', chain_pub)}\n"
            for e in range(row_f32)
        )
        m_body = (
            f"  %acc_buf = alloca [{row_f32} x float], align 4\n"
            f"  %cur_buf = alloca [{row_f32} x float], align 4\n"
            "  %is_t0 = icmp eq i32 %tid, 0\n  br i1 %is_t0, label %m_start, label %m_exit\nm_start:\n"
            "  %n_steps = add nuw i32 %n_peers, 1\n  br label %ms_h\nms_h:\n"
            "  %step = phi i32 [ 0, %m_start ], [ %step_n, %ms_l ]\n"
            "  %st_ok = icmp ult i32 %step, %n_steps\n  br i1 %st_ok, label %ms_b, label %ms_x\nms_b:\n"
            "  %is_loc = icmp eq i32 %step, %loc_pos\n  br i1 %is_loc, label %ms_loc, label %ms_pr\nms_loc:\n"
            f"{ld_loc_all}  br label %ms_comb\nms_pr:\n"
            "  %gt_loc = icmp ugt i32 %step, %loc_pos\n  %step_m1 = sub i32 %step, 1\n"
            "  %p_idx = select i1 %gt_loc, i32 %step_m1, i32 %step\n"
            f"{ld_peer_all}  br label %ms_comb\nms_comb:\n"
            "  %is_s0 = icmp eq i32 %step, 0\n  br i1 %is_s0, label %ms_init, label %ms_mm\nms_init:\n"
            f"{init_copy}  br label %ms_l\nms_mm:\n"
            f"{''.join(mm_lines)}  br label %ms_l\nms_l:\n"
            "  %step_n = add nuw i32 %step, 1\n  br label %ms_h\nms_x:\n"
            f"{st_out}  br label %m_exit\nm_exit:\n"
        )
        return (
            f"\n{to_sym} = internal addrspace(3) global i32 undef, align 4\n"
            f"define void @{fold_name}({', '.join(f_params)}) local_unnamed_addr #0 {{\nentry:\n"
            f"{_emit_cfg_epoch_ir(((2, 'tot_el'), (3, 'n_peers'), (4, 'spp'), (5, 'sh_pg'), (10, 'loc_gen'), (11, 'n_st'), (12, 'loc_pos')))}"
            f"  %rb0 = mul nuw i32 %group, {row_bytes}\n  %rb1 = add nuw i32 %rb0, {max(0, row_bytes - 1)}\n"
            "  %pg_start = lshr i32 %rb0, 12\n  %pg_last = lshr i32 %rb1, 12\n  %pg_end_r = add nuw i32 %pg_last, 1\n"
            "  %pg_c = icmp ult i32 %pg_end_r, %sh_pg\n  %pg_end = select i1 %pg_c, i32 %pg_end_r, i32 %sh_pg\n"
            f"{spin_ir}"
            "  %loc_f = bitcast i64 addrspace(1)* %LOCAL_IN to float addrspace(1)*\n"
            + ("" if multi_peer else "  %rx0_f = bitcast i64 addrspace(1)* %RX_DATA_0 to float addrspace(1)*\n")
            + f"  %row64 = zext i32 %group to i64\n  %row_base = mul nuw i64 %row64, {row_f32}\n"
            f"{m_body}{chain_ir}  ret void\n}}\n"
        )

    sc_names = tuple(combine_ir.scalar_carriers)
    ns = len(sc_names)
    has_vec = bool(combine_ir.has_vector_carrier)
    is_comm = bool(getattr(combine_ir, "is_commutative", True))
    vec_d = max(1, int(carrier_vec_len)) if has_vec else 0
    row_f32 = max(1, ns + vec_d)
    row_bytes = row_f32 * 4

    # Load local row's scalar carriers into SSA
    loc_sc_lines: list[str] = []
    for si in range(ns):
        loc_sc_lines.append(
            f"  %lsc_p{si} = getelementptr inbounds float, float addrspace(1)* %loc_f, i64 %row_off{si}\n"
            f"  %lsc_i{si} = bitcast float addrspace(1)* %lsc_p{si} to i32 addrspace(1)*\n"
            f"  %lsc_r{si} = {_air_ld(32, f'%lsc_i{si}', not local_cached)}\n"
            f"  %lsc_{si} = bitcast i32 %lsc_r{si} to float\n"
        )
    row_off_lines = [f"  %row_off{si} = add nuw i64 %row_base, {si}\n" for si in range(ns)]

    # Build peer scalar load + combine step
    ctr = [0]
    peer_sc_loads: list[str] = []
    env_sc: dict[str, str] = {}
    if not multi_peer:
        for si, snm in enumerate(sc_names):
            peer_sc_loads.append(
                f"  %rsc_p{si} = getelementptr inbounds float, float addrspace(1)* %rx0_f, i64 %row_off{si}\n"
                f"  %rsc_i{si} = bitcast float addrspace(1)* %rsc_p{si} to i32 addrspace(1)*\n"
                f"  %rsc_r{si} = {_air_ld(32, f'%rsc_i{si}', True)}\n"
                f"  %rsc_{si} = bitcast i32 %rsc_r{si} to float\n"
            )
            if is_comm:
                env_sc[f"a_{snm}"] = f"%lsc_{si}"
                env_sc[f"b_{snm}"] = f"%rsc_{si}"
            else:
                peer_sc_loads.append(
                    f"  %ord_a{si} = select i1 %peer_left, float %rsc_{si}, float %lsc_{si}\n"
                    f"  %ord_b{si} = select i1 %peer_left, float %lsc_{si}, float %rsc_{si}\n"
                )
                env_sc[f"a_{snm}"] = f"%ord_a{si}"
                env_sc[f"b_{snm}"] = f"%ord_b{si}"
    elif is_comm:
        for si, snm in enumerate(sc_names):
            env_sc[f"a_{snm}"] = f"%acc_s{si}"
            env_sc[f"b_{snm}"] = f"%rsc_{si}"
            va_ir, ptr_i32 = _emit_peer_va_ptr("%fp", f"%row_boff{si}", "i32", f"mpsc{si}")
            peer_sc_loads.append(
                f"  %row_boff{si} = shl nuw i64 %row_off{si}, 2\n{va_ir}"
                f"  %rsc_r{si} = {_air_ld(32, ptr_i32, True)}\n"
                f"  %rsc_{si} = bitcast i32 %rsc_r{si} to float\n"
            )
    else:
        # Multi-peer non-commutative interval-ordered fold: step = 0..n_peers loads local at step==loc_pos, peer[p_idx] else
        for si, snm in enumerate(sc_names):
            env_sc[f"a_{snm}"] = f"%acc_s{si}"
            env_sc[f"b_{snm}"] = f"%cur_s{si}"
            va_ir, ptr_i32 = _emit_peer_va_ptr("%p_idx", f"%row_boff{si}", "i32", f"mpsc{si}")
            peer_sc_loads.append(
                f"  %row_boff{si} = shl nuw i64 %row_off{si}, 2\n{va_ir}"
                f"  %rsc_r{si} = {_air_ld(32, ptr_i32, True)}\n"
                f"  %rsc_{si} = bitcast i32 %rsc_r{si} to float\n"
            )
    sc_comb_lines: list[str] = []
    next_sc_vars: list[str] = []
    for si, (snm, upd_expr) in enumerate(zip(sc_names, combine_ir.combine_exprs)):
        c_ir, c_var = emit_scalar_expr_air(upd_expr, env_sc, f"sc{si}", ctr)
        sc_comb_lines.append(c_ir)
        next_sc_vars.append(c_var)
        env_sc[f"new_{snm}"] = c_var

    # Vector carrier combine (each thread handles stride-32 columns d = tid, tid+32, ...)
    def _emit_vec_combine_step(lv_var: str, rv_var: str, env_base: dict[str, str], pfx: str) -> tuple[str, str]:
        vu = combine_ir.vector_update
        assert vu is not None
        alpha_ir, alpha_v = emit_scalar_expr_air(vu[0], env_base, f"{pfx}_al", ctr)
        if is_comm:
            swapped_env: dict[str, str] = {}
            for si, snm in enumerate(sc_names):
                swapped_env[f"a_{snm}"] = env_base[f"b_{snm}"]
                swapped_env[f"b_{snm}"] = env_base[f"a_{snm}"]
                swapped_env[f"new_{snm}"] = env_base[f"new_{snm}"]
            beta_ir, beta_v = emit_scalar_expr_air(vu[0], swapped_env, f"{pfx}_bt", ctr)
        else:
            beta_ir, beta_v = emit_scalar_expr_air(vu[1], env_base, f"{pfx}_bt", ctr)
        t0 = f"%{pfx}_ma_{ctr[0]}"
        t1 = f"%{pfx}_mb_{ctr[0]}"
        t2 = f"%{pfx}_sum_{ctr[0]}"
        ctr[0] += 1
        comb_ir = (
            f"{alpha_ir}{beta_ir}"
            f"  {t0} = fmul fast float {alpha_v}, {lv_var}\n"
            f"  {t1} = fmul fast float {beta_v}, {rv_var}\n"
            f"  {t2} = fadd fast float {t0}, {t1}\n"
        )
        return comb_ir, t2

    vec_ir = ""
    if has_vec and combine_ir.vector_update is not None:
        if not multi_peer:
            if is_comm:
                vc_ir, vc_var = _emit_vec_combine_step("%lv_d", "%rv_d", env_sc, "vc")
                ord_v_ir = ""
            else:
                ord_v_ir = (
                    "  %ord_va = select i1 %peer_left, float %rv_d, float %lv_d\n"
                    "  %ord_vb = select i1 %peer_left, float %lv_d, float %rv_d\n"
                )
                vc_ir, vc_var = _emit_vec_combine_step("%ord_va", "%ord_vb", env_sc, "vc")
            vec_ir = (
                f"  br label %vl_h\nvl_h:\n"
                f"  %vd = phi i32 [ %tid, %sc_done ], [ %vd_n, %vl_l ]\n"
                f"  %vd_ok = icmp ult i32 %vd, {vec_d}\n"
                f"  br i1 %vd_ok, label %vl_b, label %vl_x\nvl_b:\n"
                f"  %vd64 = zext i32 %vd to i64\n"
                f"  %v_idx = add nuw i64 %row_vec_base, %vd64\n"
                f"  %lv_p = getelementptr inbounds float, float addrspace(1)* %loc_f, i64 %v_idx\n"
                f"  %lv_i = bitcast float addrspace(1)* %lv_p to i32 addrspace(1)*\n"
                f"  %lv_r = {_air_ld(32, '%lv_i', not local_cached)}\n"
                f"  %lv_d = bitcast i32 %lv_r to float\n"
                f"  %rv_p = getelementptr inbounds float, float addrspace(1)* %rx0_f, i64 %v_idx\n"
                f"  %rv_i = bitcast float addrspace(1)* %rv_p to i32 addrspace(1)*\n"
                f"  %rv_r = {_air_ld(32, '%rv_i', True)}\n"
                f"  %rv_d = bitcast i32 %rv_r to float\n"
                f"{ord_v_ir}{vc_ir}"
                f"  %ov_p = getelementptr inbounds float, float addrspace(1)* %OUT, i64 %v_idx\n"
                f"  %ov_i = bitcast float addrspace(1)* %ov_p to i32 addrspace(1)*\n"
                f"  %ov_b = bitcast float {vc_var} to i32\n"
                f"  {_air_st(32, '%ov_b', '%ov_i', chain_pub)}\n"
                f"  br label %vl_l\nvl_l:\n"
                f"  %vd_n = add nuw i32 %vd, 32\n"
                f"  br label %vl_h\nvl_x:\n"
            )
        elif is_comm:
            mp_sc_phis = "".join(f"  %acc_s{si} = phi float [ %lsc_{si}, %vl_b ], [ {next_sc_vars[si]}, %vpf_l ]\n" for si in range(ns))
            va_v_ir, v_ptr_i32 = _emit_peer_va_ptr("%fp", "%v_boff", "i32", "mpv")
            vc_ir, vc_var = _emit_vec_combine_step("%acc_v", "%rv_d", env_sc, "vcmp")
            vec_ir = (
                f"  br label %vl_h\nvl_h:\n"
                f"  %vd = phi i32 [ %tid, %aw_ok ], [ %vd_n, %vl_l ]\n"
                f"  %vd_ok = icmp ult i32 %vd, {vec_d}\n"
                f"  br i1 %vd_ok, label %vl_b, label %vl_x\nvl_b:\n"
                f"  %vd64 = zext i32 %vd to i64\n"
                f"  %v_idx = add nuw i64 %row_vec_base, %vd64\n"
                f"  %v_boff = shl nuw i64 %v_idx, 2\n"
                f"  %lv_p = getelementptr inbounds float, float addrspace(1)* %loc_f, i64 %v_idx\n"
                f"  %lv_i = bitcast float addrspace(1)* %lv_p to i32 addrspace(1)*\n"
                f"  %lv_r = {_air_ld(32, '%lv_i', not local_cached)}\n"
                f"  %lv_d = bitcast i32 %lv_r to float\n"
                f"  br label %vpf_h\nvpf_h:\n"
                f"  %fp = phi i32 [ 0, %vl_b ], [ %fp_n, %vpf_l ]\n"
                f"{mp_sc_phis}"
                f"  %acc_v = phi float [ %lv_d, %vl_b ], [ {vc_var}, %vpf_l ]\n"
                f"  %fp_ok = icmp ult i32 %fp, %n_peers\n"
                f"  br i1 %fp_ok, label %vpf_b, label %vpf_x\nvpf_b:\n"
                f"{''.join(peer_sc_loads)}{''.join(sc_comb_lines)}{va_v_ir}"
                f"  %rv_r = {_air_ld(32, v_ptr_i32, True)}\n"
                f"  %rv_d = bitcast i32 %rv_r to float\n"
                f"{vc_ir}"
                f"  br label %vpf_l\nvpf_l:\n"
                f"  %fp_n = add nuw i32 %fp, 1\n"
                f"  br label %vpf_h\nvpf_x:\n"
                f"  %ov_p = getelementptr inbounds float, float addrspace(1)* %OUT, i64 %v_idx\n"
                f"  %ov_i = bitcast float addrspace(1)* %ov_p to i32 addrspace(1)*\n"
                f"  %ov_b = bitcast float %acc_v to i32\n"
                f"  {_air_st(32, '%ov_b', '%ov_i', chain_pub)}\n"
                f"  %wr_sc = icmp eq i32 %vd, 0\n"
                f"  br i1 %wr_sc, label %wr_sc_t, label %vl_l\nwr_sc_t:\n"
                + "".join(
                    f"  %osc_p{si} = getelementptr inbounds float, float addrspace(1)* %OUT, i64 %row_off{si}\n"
                    f"  %osc_i{si} = bitcast float addrspace(1)* %osc_p{si} to i32 addrspace(1)*\n"
                    f"  %osc_b{si} = bitcast float %acc_s{si} to i32\n"
                    f"  {_air_st(32, f'%osc_b{si}', f'%osc_i{si}', chain_pub)}\n"
                    for si in range(ns)
                )
                + "  br label %vl_l\nvl_l:\n  %vd_n = add nuw i32 %vd, 32\n  br label %vl_h\nvl_x:\n"
            )
        else:
            # Multi-peer non-commutative interval-ordered vector fold
            mp_sc_phis = "".join(f"  %acc_s{si} = phi float [ 0.000000e+00, %vl_b ], [ %out_s{si}, %vpf_l ]\n" for si in range(ns))
            cur_s_phis = "".join(f"  %cur_s{si} = phi float [ %lsc_{si}, %vpf_loc ], [ %rsc_{si}, %vpf_pr ]\n" for si in range(ns))
            sel_s_out = "".join(f"  %out_s{si} = select i1 %is_s0, float %cur_s{si}, float {next_sc_vars[si]}\n" for si in range(ns))
            va_v_ir, v_ptr_i32 = _emit_peer_va_ptr("%p_idx", "%v_boff", "i32", "mpv")
            vc_ir, vc_var = _emit_vec_combine_step("%acc_v", "%cur_v", env_sc, "vcmp")
            vec_ir = (
                f"  %n_steps_v = add nuw i32 %n_peers, 1\n  br label %vl_h\nvl_h:\n"
                f"  %vd = phi i32 [ %tid, %aw_ok ], [ %vd_n, %vl_l ]\n"
                f"  %vd_ok = icmp ult i32 %vd, {vec_d}\n"
                f"  br i1 %vd_ok, label %vl_b, label %vl_x\nvl_b:\n"
                f"  %vd64 = zext i32 %vd to i64\n"
                f"  %v_idx = add nuw i64 %row_vec_base, %vd64\n"
                f"  %v_boff = shl nuw i64 %v_idx, 2\n"
                f"  %lv_p = getelementptr inbounds float, float addrspace(1)* %loc_f, i64 %v_idx\n"
                f"  %lv_i = bitcast float addrspace(1)* %lv_p to i32 addrspace(1)*\n"
                f"  %lv_r = {_air_ld(32, '%lv_i', not local_cached)}\n"
                f"  %lv_d = bitcast i32 %lv_r to float\n"
                f"  br label %vpf_h\nvpf_h:\n"
                f"  %step = phi i32 [ 0, %vl_b ], [ %step_n, %vpf_l ]\n"
                f"{mp_sc_phis}"
                f"  %acc_v = phi float [ 0.000000e+00, %vl_b ], [ %out_v, %vpf_l ]\n"
                f"  %fp_ok = icmp ult i32 %step, %n_steps_v\n"
                f"  br i1 %fp_ok, label %vpf_b, label %vpf_x\nvpf_b:\n"
                f"  %is_loc = icmp eq i32 %step, %loc_pos\n  br i1 %is_loc, label %vpf_loc, label %vpf_pr\nvpf_loc:\n"
                f"  br label %vpf_m\nvpf_pr:\n"
                f"  %gt_loc = icmp ugt i32 %step, %loc_pos\n  %step_m1 = sub i32 %step, 1\n"
                f"  %p_idx = select i1 %gt_loc, i32 %step_m1, i32 %step\n"
                f"{''.join(peer_sc_loads)}{va_v_ir}"
                f"  %rv_r = {_air_ld(32, v_ptr_i32, True)}\n"
                f"  %rv_d = bitcast i32 %rv_r to float\n"
                f"  br label %vpf_m\nvpf_m:\n"
                f"{cur_s_phis}"
                f"  %cur_v = phi float [ %lv_d, %vpf_loc ], [ %rv_d, %vpf_pr ]\n"
                f"  %is_s0 = icmp eq i32 %step, 0\n"
                f"{''.join(sc_comb_lines)}{vc_ir}{sel_s_out}"
                f"  %out_v = select i1 %is_s0, float %cur_v, float {vc_var}\n"
                f"  br label %vpf_l\nvpf_l:\n"
                f"  %step_n = add nuw i32 %step, 1\n"
                f"  br label %vpf_h\nvpf_x:\n"
                f"  %ov_p = getelementptr inbounds float, float addrspace(1)* %OUT, i64 %v_idx\n"
                f"  %ov_i = bitcast float addrspace(1)* %ov_p to i32 addrspace(1)*\n"
                f"  %ov_b = bitcast float %acc_v to i32\n"
                f"  {_air_st(32, '%ov_b', '%ov_i', chain_pub)}\n"
                f"  %wr_sc = icmp eq i32 %vd, 0\n"
                f"  br i1 %wr_sc, label %wr_sc_t, label %vl_l\nwr_sc_t:\n"
                + "".join(
                    f"  %osc_p{si} = getelementptr inbounds float, float addrspace(1)* %OUT, i64 %row_off{si}\n"
                    f"  %osc_i{si} = bitcast float addrspace(1)* %osc_p{si} to i32 addrspace(1)*\n"
                    f"  %osc_b{si} = bitcast float %acc_s{si} to i32\n"
                    f"  {_air_st(32, f'%osc_b{si}', f'%osc_i{si}', chain_pub)}\n"
                    for si in range(ns)
                )
                + "  br label %vl_l\nvl_l:\n  %vd_n = add nuw i32 %vd, 32\n  br label %vl_h\nvl_x:\n"
            )

    if not multi_peer:
        sc_store_ir = (
            "  %is_t0 = icmp eq i32 %tid, 0\n  br i1 %is_t0, label %wr_sc, label %sc_done\nwr_sc:\n"
            + "".join(
                f"  %osc_p{si} = getelementptr inbounds float, float addrspace(1)* %OUT, i64 %row_off{si}\n"
                f"  %osc_i{si} = bitcast float addrspace(1)* %osc_p{si} to i32 addrspace(1)*\n"
                f"  %osc_b{si} = bitcast float {next_sc_vars[si]} to i32\n"
                f"  {_air_st(32, f'%osc_b{si}', f'%osc_i{si}', chain_pub)}\n"
                for si in range(ns)
            )
            + "  br label %sc_done\nsc_done:\n"
        )
        peer_left_ir = "" if is_comm else "  %peer_left = icmp ne i32 %loc_pos, 0\n"
        fold_body = f"{peer_left_ir}{''.join(peer_sc_loads)}{''.join(sc_comb_lines)}{sc_store_ir}{vec_ir}"
    elif has_vec:
        fold_body = vec_ir
    elif is_comm:
        mp_sc_phis = "".join(f"  %acc_s{si} = phi float [ %lsc_{si}, %do_sc ], [ {next_sc_vars[si]}, %spf_l ]\n" for si in range(ns))
        fold_body = (
            "  %is_t0 = icmp eq i32 %tid, 0\n  br i1 %is_t0, label %do_sc, label %sc_exit\ndo_sc:\n"
            "  br label %spf_h\nspf_h:\n"
            f"  %fp = phi i32 [ 0, %do_sc ], [ %fp_n, %spf_l ]\n{mp_sc_phis}"
            "  %fp_ok = icmp ult i32 %fp, %n_peers\n  br i1 %fp_ok, label %spf_b, label %spf_x\nspf_b:\n"
            f"{''.join(peer_sc_loads)}{''.join(sc_comb_lines)}  br label %spf_l\nspf_l:\n"
            "  %fp_n = add nuw i32 %fp, 1\n  br label %spf_h\nspf_x:\n"
            + "".join(
                f"  %osc_p{si} = getelementptr inbounds float, float addrspace(1)* %OUT, i64 %row_off{si}\n"
                f"  %osc_i{si} = bitcast float addrspace(1)* %osc_p{si} to i32 addrspace(1)*\n"
                f"  %osc_b{si} = bitcast float %acc_s{si} to i32\n"
                f"  {_air_st(32, f'%osc_b{si}', f'%osc_i{si}', chain_pub)}\n"
                for si in range(ns)
            )
            + "  br label %sc_exit\nsc_exit:\n"
        )
    else:
        # Scalar-only multi-peer non-commutative interval-ordered fold
        mp_sc_phis = "".join(f"  %acc_s{si} = phi float [ 0.000000e+00, %do_sc ], [ %out_s{si}, %spf_l ]\n" for si in range(ns))
        cur_s_phis = "".join(f"  %cur_s{si} = phi float [ %lsc_{si}, %spf_loc ], [ %rsc_{si}, %spf_pr ]\n" for si in range(ns))
        sel_s_out = "".join(f"  %out_s{si} = select i1 %is_s0, float %cur_s{si}, float {next_sc_vars[si]}\n" for si in range(ns))
        fold_body = (
            "  %is_t0 = icmp eq i32 %tid, 0\n  br i1 %is_t0, label %do_sc, label %sc_exit\ndo_sc:\n"
            "  %n_steps_s = add nuw i32 %n_peers, 1\n  br label %spf_h\nspf_h:\n"
            f"  %step = phi i32 [ 0, %do_sc ], [ %step_n, %spf_l ]\n{mp_sc_phis}"
            "  %fp_ok = icmp ult i32 %step, %n_steps_s\n  br i1 %fp_ok, label %spf_b, label %spf_x\nspf_b:\n"
            "  %is_loc = icmp eq i32 %step, %loc_pos\n  br i1 %is_loc, label %spf_loc, label %spf_pr\nspf_loc:\n"
            "  br label %spf_m\nspf_pr:\n"
            "  %gt_loc = icmp ugt i32 %step, %loc_pos\n  %step_m1 = sub i32 %step, 1\n"
            "  %p_idx = select i1 %gt_loc, i32 %step_m1, i32 %step\n"
            f"{''.join(peer_sc_loads)}  br label %spf_m\nspf_m:\n"
            f"{cur_s_phis}  %is_s0 = icmp eq i32 %step, 0\n"
            f"{''.join(sc_comb_lines)}{sel_s_out}  br label %spf_l\nspf_l:\n"
            "  %step_n = add nuw i32 %step, 1\n  br label %spf_h\nspf_x:\n"
            + "".join(
                f"  %osc_p{si} = getelementptr inbounds float, float addrspace(1)* %OUT, i64 %row_off{si}\n"
                f"  %osc_i{si} = bitcast float addrspace(1)* %osc_p{si} to i32 addrspace(1)*\n"
                f"  %osc_b{si} = bitcast float %acc_s{si} to i32\n"
                f"  {_air_st(32, f'%osc_b{si}', f'%osc_i{si}', chain_pub)}\n"
                for si in range(ns)
            )
            + "  br label %sc_exit\nsc_exit:\n"
        )

    return (
        f"\n{to_sym} = internal addrspace(3) global i32 undef, align 4\n"
        f"define void @{fold_name}({', '.join(f_params)}) local_unnamed_addr #0 {{\nentry:\n"
        f"{_emit_cfg_epoch_ir(((2, 'tot_el'), (3, 'n_peers'), (4, 'spp'), (5, 'sh_pg'), (10, 'loc_gen'), (11, 'n_st'), (12, 'loc_pos')))}"
        f"  %rb0 = mul nuw i32 %group, {row_bytes}\n  %rb1 = add nuw i32 %rb0, {max(0, row_bytes - 1)}\n"
        "  %pg_start = lshr i32 %rb0, 12\n  %pg_last = lshr i32 %rb1, 12\n  %pg_end_r = add nuw i32 %pg_last, 1\n"
        "  %pg_c = icmp ult i32 %pg_end_r, %sh_pg\n  %pg_end = select i1 %pg_c, i32 %pg_end_r, i32 %sh_pg\n"
        f"{spin_ir}"
        "  %loc_f = bitcast i64 addrspace(1)* %LOCAL_IN to float addrspace(1)*\n"
        + ("" if multi_peer else "  %rx0_f = bitcast i64 addrspace(1)* %RX_DATA_0 to float addrspace(1)*\n")
        + f"  %row64 = zext i32 %group to i64\n  %row_base = mul nuw i64 %row64, {row_f32}\n"
        f"  %row_vec_base = add nuw i64 %row_base, {ns}\n"
        f"{''.join(row_off_lines)}{''.join(loc_sc_lines)}{fold_body}{chain_ir}  ret void\n}}\n"
    )


def _emit_pack_store_ir(is_f32: bool, out_ty: str, *, coherent_out: bool = False, fuse_residual: bool = False, col_strip_rows: int = 1, col_strip_n: int = 0) -> str:
    n_el, bits, ity, al = (2, 32, "i32", 4) if is_f32 else (4, 16, "i16", 2)
    is_col_scatter = (col_strip_rows > 1) and (col_strip_n > 0)
    def _map_idx(src_i: str, tag: str) -> tuple[str, str]:
        if not is_col_scatter:
            return "", src_i
        return (
            f"  %{tag}_s = udiv i64 {src_i}, %cs_sp_el\n  %{tag}_rm = urem i64 {src_i}, %cs_sp_el\n"
            f"  %{tag}_r = udiv i64 %{tag}_rm, %cs_w64\n  %{tag}_ci = urem i64 %{tag}_rm, %cs_w64\n"
            f"  %{tag}_sc = mul nuw i64 %{tag}_s, %cs_w64\n  %{tag}_gc = add nuw i64 %{tag}_sc, %{tag}_ci\n"
            f"  %{tag}_rr = mul nuw i64 %{tag}_r, {int(col_strip_n)}\n  %{tag}_oi = add nuw i64 %{tag}_rr, %{tag}_gc\n"
        ), f"%{tag}_oi"
    if not fuse_residual and not is_col_scatter:
        conv = (
            "".join(f"  %pu{k} = bitcast float %pa{k} to i32\n" for k in range(2))
            if is_f32 else
            "".join(f"  %pb{k} = fptrunc float %pa{k} to bfloat\n  %pu{k} = bitcast bfloat %pb{k} to i16\n" for k in range(4))
        )
        zexts = "".join(f"  %pz{k} = zext {ity} %pu{k} to i64\n" + (f"  %ps{k} = shl nuw i64 %pz{k}, {k * bits}\n" if k else "") for k in range(n_el))
        ors = "  %pw = or i64 %pz0, %ps1\n" if is_f32 else "  %po01 = or i64 %pz0, %ps1\n  %po23 = or i64 %ps2, %ps3\n  %pw = or i64 %po01, %po23\n"
        pack_fast = (
            f"{conv}{zexts}{ors}  %op64 = bitcast {out_ty} addrspace(1)* %OUT to i64 addrspace(1)*\n"
            f"  %opw = getelementptr inbounds i64, i64 addrspace(1)* %op64, i64 %lqw\n  {_air_st(64, '%pw', '%opw', coherent_out)}\n"
        )
        blocks = [f"  %eb_end = add nuw i64 %eb, {n_el}\n  %wo_full = icmp ule i64 %eb_end, %tel64\n  br i1 %wo_full, label %wo_fast, label %wo_slow\nwo_fast:\n{pack_fast}  br label %wo_done\nwo_slow:"]
    else:
        blocks = ["  br label %wo_slow\nwo_slow:"]
    for k in range(n_el):
        eidx, edef = ("%eb", "") if k == 0 else (f"%ei{k}", f"  %ei{k} = add nuw i64 %eb, {k}\n")
        map_ir, dst_idx = _map_idx(eidx, f"cs{k}")
        if fuse_residual:
            res_ld = (
                f"  %res_p{k} = getelementptr inbounds {out_ty}, {out_ty} addrspace(1)* %RES_IN, i64 {dst_idx}\n"
                f"  %res_r{k} = load {out_ty}, {out_ty} addrspace(1)* %res_p{k}, align {al}\n"
                + (f"  %res_f{k} = fadd fast float %pa{k}, %res_r{k}\n" if is_f32 else f"  %res_e{k} = fpext bfloat %res_r{k} to float\n  %res_f{k} = fadd fast float %pa{k}, %res_e{k}\n")
            )
            fv = f"%res_f{k}"
        else:
            res_ld, fv = "", f"%pa{k}"
        val_ir, v = ("", fv) if is_f32 else (f"  %ob{k} = fptrunc float {fv} to bfloat\n", f"%ob{k}")
        gep = f"  %op{k} = getelementptr inbounds {out_ty}, {out_ty} addrspace(1)* %OUT, i64 {dst_idx}\n"
        st = (
            f"  %opi{k} = bitcast {out_ty} addrspace(1)* %op{k} to {ity} addrspace(1)*\n  %ovi{k} = bitcast {out_ty} {v} to {ity}\n  {_air_st(bits, f'%ovi{k}', f'%opi{k}', True)}"
            if coherent_out else f"  store {out_ty} {v}, {out_ty} addrspace(1)* %op{k}, align {al}"
        )
        blocks.append(f"{edef}  %eok{k} = icmp ult i64 {eidx}, %tel64\n  br i1 %eok{k}, label %wo{k}_t, label %wo{k}_e\nwo{k}_t:\n{map_ir}{res_ld}{val_ir}{gep}{st}\n  br label %wo{k}_e\nwo{k}_e:")
    return "\n".join(blocks) + "\n  br label %wo_done\nwo_done:"


def _wire_codec_has_fwht(wire_codec: CodecExpr) -> bool:
    return any(b.is_hadamard for b in unwrap_codec_transforms(wire_codec).ortho_bases)


def _emit_codec_page_stream_ptrs(stream_specs: tuple[tuple[str, str, int, int, int], ...], page_i8: str, b_var: str, pfx: str) -> tuple[str, dict[str, str], dict[str, str]]:
    p, ptrs, bmap, bty = f"%{pfx}", [f"  %{pfx}_b64 = zext i32 {b_var} to i64"], {}, {}
    for nm, _dt, bb, off, _al in stream_specs:
        ptrs.append(f"  {p}_mo_{nm} = mul nuw i64 {p}_b64, {bb}\n  {p}_bo_{nm} = add nuw i64 {p}_mo_{nm}, {off}\n  {p}_sp_{nm} = getelementptr inbounds i8, i8 addrspace(1)* {page_i8}, i64 {p}_bo_{nm}")
        bmap[nm], bty[nm] = f"{p}_sp_{nm}", "i8"
    return "\n".join(ptrs) + "\n", bmap, bty


def _emit_codec_page_op_ir(wire_codec: CodecExpr, direction: Direction, page_i8: str, b_var: str, pfx: str, *, in_pair: tuple[str, str] | None = None, lane_var: str = "%lane", coherent: bool = True) -> str:
    from .codec_micro_ir import codec_page_layout, emit_codec_air_ssa, lower_codec_expr
    expr = wire_codec
    lay = codec_page_layout(expr, page_bytes=_MESH_PAGE_BYTES)
    prog = lower_codec_expr(expr, direction=direction, skip_fwht=True, wire_page_mode=True)
    ptr_ir, bmap, bty = _emit_codec_page_stream_ptrs(lay.stream_specs, page_i8, b_var, pfx)
    return ptr_ir + emit_codec_air_ssa(prog, pfx, coherent=coherent, lane_var=lane_var, in_pair=in_pair or ("", ""), buf_map=bmap, buf_types=bty)


def _emit_peer_va_ptr(peer_i32: str | None, byte_off: str, dst_ty: str, pfx: str) -> tuple[str, str]:
    p = f"%{pfx}"
    if peer_i32 is None:
        return f"  {p}_pb = load i64, i64 addrspace(1)* %RX_PEER_VA, align 8\n  {p}_va = add i64 {p}_pb, {byte_off}\n  {p}_pt = inttoptr i64 {p}_va to {dst_ty} addrspace(1)*\n", f"{p}_pt"
    return (
        f"  {p}_p64 = zext i32 {peer_i32} to i64\n  {p}_vap = getelementptr inbounds i64, i64 addrspace(1)* %RX_PEER_VA, i64 {p}_p64\n"
        f"  {p}_pb = load i64, i64 addrspace(1)* {p}_vap, align 8\n  {p}_va = add i64 {p}_pb, {byte_off}\n  {p}_pt = inttoptr i64 {p}_va to {dst_ty} addrspace(1)*\n"
    ), f"{p}_pt"


def _emit_page_i8_ptr(base_i64: str, qoff: str, pfx: str) -> tuple[str, str]:
    return f"  %{pfx}_p64 = getelementptr inbounds i64, i64 addrspace(1)* {base_i64}, i64 {qoff}\n  %{pfx}_p8 = bitcast i64 addrspace(1)* %{pfx}_p64 to i8 addrspace(1)*\n", f"%{pfx}_p8"


def _emit_bfloat_guarded_load_pair(buf_bf: str, out_pfx: str, lbl_pfx: str, *, base_off: str | None = None) -> str:
    return "".join(
        f"  br i1 %ok{k}, label %{lbl_pfx}{k}_t, label %{lbl_pfx}{k}_f\n{lbl_pfx}{k}_t:\n"
        + (f"  %{lbl_pfx}_i{k} = add nuw i64 {base_off}, %e{k}\n" if base_off else "")
        + f"  %{lbl_pfx}_p{k} = getelementptr inbounds bfloat, bfloat addrspace(1)* {buf_bf}, i64 {f'%{lbl_pfx}_i{k}' if base_off else f'%e{k}'}\n"
        f"  %{lbl_pfx}_b{k} = load bfloat, bfloat addrspace(1)* %{lbl_pfx}_p{k}, align 2\n  %{lbl_pfx}_f{k} = fpext bfloat %{lbl_pfx}_b{k} to float\n"
        f"  br label %{lbl_pfx}{k}_m\n{lbl_pfx}{k}_f:\n  br label %{lbl_pfx}{k}_m\n{lbl_pfx}{k}_m:\n"
        f"  %{out_pfx}{k} = phi float [ %{lbl_pfx}_f{k}, %{lbl_pfx}{k}_t ], [ 0.000000e+00, %{lbl_pfx}{k}_f ]\n"
        for k in (0, 1)
    )


def _emit_pub_had_flush_ir(
    BM: int, BN: int, N: int, max_wg: int, wire_codec: CodecExpr, sm_base_ptr: str, out_buf: str, *,
    pfx: str = "vp_had", row_base: str = "%row0", col_base: str = "%col0", sync_contract: Any = None,
    ext_m: Any = None, ext_n: Any = None, pred: bool = False, strided_f32: bool = False,
    row_tg_var: str = "%gx", out_buf_ty: str = "bfloat", rad_sign_mask: int | None = None, emit_pub_epilogue: bool = True,
    strip_axis: str = "row", M_rows: int = 1, qgrp_var: str | None = None,
) -> str:
    """Flush a TG-staged ``[BM x BN]`` BF16 tile directly as compressed ``CodecExpr`` wire pages + publish epilogue."""
    wc = wire_codec
    if not is_compressed_wire_codec(wc):
        raise ValueError(f"_emit_pub_had_flush_ir requires a compressed wire_codec, got {wire_codec!r}")
    if BM <= 0 or BN <= 0 or (BN % 64) != 0 or N <= 0 or (N % 64) != 0:
        raise ValueError(f"_emit_pub_had_flush_ir requires BM>0, BN%64==0, N%64==0; got BM={BM}, BN={BN}, N={N}")
    if max_wg < 32 or (max_wg % 32) != 0:
        raise ValueError(f"_emit_pub_had_flush_ir requires max_wg to be a positive multiple of 32, got {max_wg}")
    nsg, bpp, has_fwht = max_wg // 32, resolve_wire_page_spec(wc)[0], _wire_codec_has_fwht(wc)
    n_col_blks, n_row_blks = BN // 64, N // 64
    eff_mask = _RAD_SIGN_MASK if rad_sign_mask is None else (int(rad_sign_mask) & ((1 << 64) - 1))
    p = f"%{pfx}"
    tx_cast, tx64_var = ("", out_buf) if out_buf_ty == "i64" else (f"  {p}_tx64 = bitcast {out_buf_ty} addrspace(1)* {out_buf} to i64 addrspace(1)*\n", f"{p}_tx64")
    lr_calc = (f"  {p}_lr = add nuw i32 {p}_bi, 0\n  {p}_lc = add nuw i32 0, 0\n" if n_col_blks == 1
               else f"  {p}_lr = udiv i32 {p}_bi, {n_col_blks}\n  {p}_lcb = urem i32 {p}_bi, {n_col_blks}\n  {p}_lc = shl nuw i32 {p}_lcb, 6\n")
    pguard = (f"  {p}_rok = icmp ult i32 {p}_lr, {ext_m}\n  {p}_cok = icmp ult i32 {p}_lc, {ext_n}\n  {p}_ok = and i1 {p}_rok, {p}_cok\n  br i1 {p}_ok, label %{pfx}_go, label %{pfx}_latch\n{pfx}_go:\n"
              if (pred and ext_m is not None and ext_n is not None) else "")
    ld_ir = (
        f"  {p}_fp = getelementptr inbounds float, float addrspace(3)* {sm_base_ptr}, i64 {p}_si0_64\n  {p}_ip2 = bitcast float addrspace(3)* {p}_fp to <2 x i32> addrspace(3)*\n"
        f"  {p}_v32 = load <2 x i32>, <2 x i32> addrspace(3)* {p}_ip2, align 8\n  {p}_v16 = trunc <2 x i32> {p}_v32 to <2 x i16>\n  {p}_v2 = bitcast <2 x i16> {p}_v16 to <2 x bfloat>\n"
        if strided_f32 else
        f"  {p}_bp = getelementptr inbounds bfloat, bfloat addrspace(3)* {sm_base_ptr}, i64 {p}_si0_64\n  {p}_p2 = bitcast bfloat addrspace(3)* {p}_bp to <2 x bfloat> addrspace(3)*\n  {p}_v2 = load <2 x bfloat>, <2 x bfloat> addrspace(3)* {p}_p2, align 4\n"
    )
    cguard, g0_v, g1_v = (
        (f"  {p}_c1 = or i32 {p}_c0, 1\n  {p}_c0ok = icmp ult i32 {p}_c0, {ext_n}\n  {p}_c1ok = icmp ult i32 {p}_c1, {ext_n}\n"
         f"  {p}_g0 = select i1 {p}_c0ok, float {p}_f0, float 0.000000e+00\n  {p}_g1 = select i1 {p}_c1ok, float {p}_f1, float 0.000000e+00\n", f"{p}_g0", f"{p}_g1")
        if (pred and ext_n is not None) else ("", f"{p}_f0", f"{p}_f1")
    )
    if has_fwht:
        fw_ir, za, zb = _emit_fwht64_ssa(f"{p}_as", f"{p}_bs", f"{p}_lane", f"{pfx}_fw", apply_sign=False)
        sign_apply_ir = f"  {p}_as = fmul fast float {g0_v}, {p}_rs0\n  {p}_bs = fmul fast float {g1_v}, {p}_rs1\n{fw_ir}\n"
    else:
        sign_apply_ir, za, zb = "", g0_v, g1_v
    rs_ir = "".join(f"  {p}_rb{k} = lshr i64 {eff_mask}, {p}_j{k}_64\n  {p}_rp{k} = and i64 {p}_rb{k}, 1\n  {p}_rc{k} = icmp ne i64 {p}_rp{k}, 0\n  {p}_rs{k} = select i1 {p}_rc{k}, float 1.000000e+00, float -1.000000e+00\n" for k in (0, 1))
    pg_ir, p8 = _emit_page_i8_ptr(tx64_var, f"{p}_pgoff", f"{pfx}_pg")
    pk_ir = _emit_codec_page_op_ir(wc, Direction.ENCODE, p8, f"{p}_b", f"{pfx}_pk", in_pair=(za, zb), lane_var=f"{p}_lane", coherent=True)
    ep_ir = _emit_air_pub_epilogue_ir(row_tg_var, pfx=f"{pfx}_pub", sync_contract=sync_contract, qgrp_var=qgrp_var) if emit_pub_epilogue else ""
    is_col_strip = (strip_axis == "col") and emit_pub_epilogue
    if emit_pub_epilogue:
        strip_hdr = (
            f"  {p}_c0p = getelementptr inbounds i32, i32 addrspace(1)* %pub_cfg, i64 0\n"
            f"  {p}_ns = load i32, i32 addrspace(1)* {p}_c0p, align 4\n"
            f"  {p}_c2p = getelementptr inbounds i32, i32 addrspace(1)* %pub_cfg, i64 2\n"
            f"  {p}_rpsr = load i32, i32 addrspace(1)* {p}_c2p, align 4\n"
            f"  {p}_ms = icmp ugt i32 {p}_ns, 1\n"
            f"  {p}_rps = select i1 {p}_ms, i32 {p}_rpsr, i32 1\n"
            f"  {p}_sid = udiv i32 {row_tg_var}, {p}_rps\n"
            f"  {p}_gin = urem i32 {row_tg_var}, {p}_rps\n"
        )
        if is_col_strip:
            strip_body = (
                f"  {p}_scols = mul nuw i32 {p}_rps, {BN}\n  {p}_scblks = lshr i32 {p}_scols, 6\n"
                f"  {p}_sblks = mul nuw i32 {p}_scblks, {max(1, int(M_rows))}\n"
            )
            strip_tail = (
                f"  {p}_rbe = add nuw i32 {row_base}, 0\n  {p}_cbm = mul nuw i32 {p}_gin, {BN}\n"
                f"  {p}_cbe = select i1 {p}_ms, i32 {p}_cbm, i32 {col_base}\n"
                f"  {p}_rbs = select i1 {p}_ms, i32 {p}_scblks, i32 {n_row_blks}\n  {p}_rbs64 = zext i32 {p}_rbs to i64\n"
            )
        else:
            strip_body = f"  {p}_srows = mul nuw i32 {p}_rps, {BM}\n  {p}_sblks = mul nuw i32 {p}_srows, {n_row_blks}\n"
            strip_tail = f"  {p}_rbm = mul nuw i32 {p}_gin, {BM}\n  {p}_rbe = select i1 {p}_ms, i32 {p}_rbm, i32 {row_base}\n"
        strip_setup_ir = (
            f"{strip_hdr}{strip_body}"
            f"  {p}_sblkp = add nuw i32 {p}_sblks, {bpp - 1}\n  {p}_pps = udiv i32 {p}_sblkp, {bpp}\n"
            f"  {p}_sid64 = zext i32 {p}_sid to i64\n  {p}_pps64 = zext i32 {p}_pps to i64\n"
            f"  {p}_pgbm = mul nuw i64 {p}_sid64, {p}_pps64\n  {p}_pgb = select i1 {p}_ms, i64 {p}_pgbm, i64 0\n{strip_tail}"
        )
    else:
        strip_setup_ir = f"  {p}_pgb = add nuw i64 0, 0\n  {p}_rbe = add nuw i32 {row_base}, 0\n"
    cb_var, rbs_expr = (f"{p}_cbe", f"{p}_rbs64") if is_col_strip else (col_base, str(n_row_blks))
    gblk_ir = (
        f"  {p}_gr = add nuw i32 {p}_rbe, {p}_lr\n  {p}_gc = add nuw i32 {cb_var}, {p}_lc\n  {p}_gr64 = zext i32 {p}_gr to i64\n"
        f"  {p}_gcb = lshr i32 {p}_gc, 6\n  {p}_gcb64 = zext i32 {p}_gcb to i64\n"
        f"  {p}_grm = mul nuw i64 {p}_gr64, {rbs_expr}\n  {p}_gblk = add nuw i64 {p}_grm, {p}_gcb64\n"
    )
    return (
        f"  call void @air.wg.barrier(i32 2, i32 1) #15\n  br label %{pfx}_pre\n{pfx}_pre:\n"
        f"  {p}_sg = lshr i32 %tid, 5\n  {p}_lane = and i32 %tid, 31\n  {p}_lane2 = shl nuw i32 {p}_lane, 1\n  {p}_j0_64 = zext i32 {p}_lane2 to i64\n  {p}_j1_64 = or i64 {p}_j0_64, 1\n"
        f"{rs_ir}{tx_cast}{strip_setup_ir}  br label %{pfx}_hdr\n{pfx}_hdr:\n  {p}_bi = phi i32 [ {p}_sg, %{pfx}_pre ], [ {p}_bn, %{pfx}_latch ]\n"
        f"  {p}_bok = icmp ult i32 {p}_bi, {BM * n_col_blks}\n  br i1 {p}_bok, label %{pfx}_body, label %{pfx}_done\n{pfx}_body:\n{lr_calc}{pguard}"
        f"  {p}_c0 = add nuw i32 {p}_lc, {p}_lane2\n  {p}_rm = mul nuw i32 {p}_lr, {BN}\n  {p}_si0 = add nuw i32 {p}_rm, {p}_c0\n  {p}_si0_64 = zext i32 {p}_si0 to i64\n{ld_ir}"
        f"  {p}_b0 = extractelement <2 x bfloat> {p}_v2, i64 0\n  {p}_b1 = extractelement <2 x bfloat> {p}_v2, i64 1\n  {p}_f0 = fpext bfloat {p}_b0 to float\n  {p}_f1 = fpext bfloat {p}_b1 to float\n{cguard}{sign_apply_ir}"
        f"{gblk_ir}  {p}_pgi = udiv i64 {p}_gblk, {bpp}\n  {p}_pg = add nuw i64 {p}_pgb, {p}_pgi\n  {p}_rem = urem i64 {p}_gblk, {bpp}\n  {p}_b = trunc i64 {p}_rem to i32\n"
        f"  {p}_pgoff = shl nuw i64 {p}_pg, 9\n{pg_ir}{pk_ir}  br label %{pfx}_latch\n{pfx}_latch:\n  {p}_bn = add nuw i32 {p}_bi, {nsg}\n  br label %{pfx}_hdr\n{pfx}_done:\n{ep_ir}"
    )


def _stage_kick_abi(src_ty: str, tx_ty: str, sharded_tx: bool) -> tuple[tuple[tuple[str, str, str], ...], str]:
    args: list[tuple[str, str, str]] = [("buf_r", src_ty, "SRC"), ("buf_rw", tx_ty, "TX"), ("buf_rw", "i64", "pub_ring"), ("buf_rw", "i32", "pub_done"), ("buf_r", "i32", "pub_cfg")]
    params = [f"{src_ty} addrspace(1)* nocapture noundef readonly %SRC", f"{tx_ty} addrspace(1)* noundef %TX", "i64 addrspace(1)* noundef %pub_ring", "i32 addrspace(1)* noundef %pub_done", "i32 addrspace(1)* nocapture noundef readonly %pub_cfg"]
    if sharded_tx:
        args.append(("buf_r", "i32", "await_cfg"))
        params.append("i32 addrspace(1)* nocapture noundef readonly %await_cfg")
    return tuple(args + [("tid", "", "tid"), ("group_u1", "", "group")]), ", ".join(params + ["i32 noundef %tid", "i32 noundef %group"])


def _emit_compressed_blk_kernel(name: str, sig: str, pre_ir: str, body_ir: str, bpp: int, entry_lbl: str, epilogue_ir: str) -> str:
    return (
        f"\ndefine void @{name}({sig}) local_unnamed_addr #0 {{\nentry:\n"
        "  %sg = lshr i32 %tid, 5\n  %lane = and i32 %tid, 31\n  %lane2 = shl nuw i32 %lane, 1\n  %lane2_64 = zext i32 %lane2 to i64\n"
        f"{pre_ir}  br label %bh\nbh:\n  %b = phi i32 [ %sg, %{entry_lbl} ], [ %bn, %bl ]\n  %bok = icmp ult i32 %b, {bpp}\n  br i1 %bok, label %bb, label %bx\n"
        "bb:\n  %b64 = zext i32 %b to i64\n  %gblk = add nuw i64 %blk_pg_base, %b64\n  %ebase = shl nuw i64 %gblk, 6\n"
        "  %e0 = add nuw i64 %ebase, %lane2_64\n  %e1 = or i64 %e0, 1\n  %ok0 = icmp ult i64 %e0, %tot_el64\n  %ok1 = icmp ult i64 %e1, %tot_el64\n"
        f"  %any_ok = icmp ult i64 %ebase, %tot_el64\n  br i1 %any_ok, label %do_b, label %bx\ndo_b:\n{body_ir}  br label %bl\n"
        f"bl:\n  %bn = add nuw i32 %b, 8\n  br label %bh\nbx:\n{epilogue_ir}  ret void\n}}\n"
    )


def _emit_compressed_stage_kick_ir(kick_name: str, *, wire_codec: CodecExpr, sharded_tx: bool, sync_contract: Any = None, rad_sign_mask: int | None = None) -> tuple[AirKernelSpec, str]:
    bpp, has_fwht = resolve_wire_page_spec(wire_codec)[0], _wire_codec_has_fwht(wire_codec)
    eff_mask = _RAD_SIGN_MASK if rad_sign_mask is None else (int(rad_sign_mask) & ((1 << 64) - 1))
    fw_ir, za, zb = _emit_fwht64_ssa("%a0", "%a1", "%lane", "kfw", apply_sign=True) if has_fwht else ("", "%a0", "%a1")
    rad_ir = f"{_emit_rad_sign_hoist(eff_mask)}\n" if has_fwht else ""
    tx_ir, tx_p8 = _emit_page_i8_ptr("%TX", "%tx_pg_off64", "tx")
    pk_ir = _emit_codec_page_op_ir(wire_codec, Direction.ENCODE, tx_p8, "%b", "kpk", in_pair=(za, zb), coherent=True)
    k_args, sig = _stage_kick_abi("bfloat", "i64", sharded_tx)
    base_calc = (
        "  %g4 = shl nuw i32 %group, 2\n  %ge0 = add nuw i32 %g4, 16\n  %ge1 = add nuw i32 %ge0, 1\n  %ge2 = add nuw i32 %ge0, 2\n  %ge3 = add nuw i32 %ge0, 3\n"
        "  %ge1_64 = zext i32 %ge1 to i64\n  %ge2_64 = zext i32 %ge2 to i64\n  %ge3_64 = zext i32 %ge3 to i64\n"
        "  %pgip = getelementptr inbounds i32, i32 addrspace(1)* %await_cfg, i64 %ge1_64\n  %pg_in = load i32, i32 addrspace(1)* %pgip, align 4\n"
        "  %rbo_p = getelementptr inbounds i32, i32 addrspace(1)* %await_cfg, i64 %ge2_64\n  %r_boff = load i32, i32 addrspace(1)* %rbo_p, align 4\n"
        "  %rbl_p = getelementptr inbounds i32, i32 addrspace(1)* %await_cfg, i64 %ge3_64\n  %r_blen = load i32, i32 addrspace(1)* %rbl_p, align 4\n"
        "  %tot_el = lshr i32 %r_blen, 1\n  %tot_el64 = zext i32 %tot_el to i64\n  %src_bo_el = lshr i32 %r_boff, 1\n  %src_sh_base = zext i32 %src_bo_el to i64\n"
        f"  %pg_in64 = zext i32 %pg_in to i64\n  %pg64 = zext i32 %group to i64\n  %blk_pg_base = mul nuw i64 %pg_in64, {bpp}\n"
        if sharded_tx else
        f"  %telp = getelementptr inbounds i32, i32 addrspace(1)* %pub_cfg, i64 3\n  %tot_el = load i32, i32 addrspace(1)* %telp, align 4\n  %tot_el64 = zext i32 %tot_el to i64\n  %pg64 = zext i32 %group to i64\n  %src_sh_base = add nuw i64 0, 0\n  %blk_pg_base = mul nuw i64 %pg64, {bpp}\n"
    )
    pre_ir = f"{rad_ir}{base_calc}  %tx_pg_off64 = shl nuw i64 %pg64, 9\n{tx_ir}"
    body_ir = f"{_emit_bfloat_guarded_load_pair('%SRC', 'a', 'ld', base_off='%src_sh_base')}{fw_ir}\n{pk_ir}"
    return AirKernelSpec(kick_name, "air_dyn", 256, k_args), _emit_compressed_blk_kernel(kick_name, sig, pre_ir, body_ir, bpp, "entry", _emit_air_pub_epilogue_ir("%group", pfx="akpub", sync_contract=sync_contract))


def _emit_stage_kick_ir(kick_name: str, *, sharded_tx: bool, sync_contract: Any = None) -> tuple[AirKernelSpec, str]:
    bits, n_it, al = (16, 64, 2) if sharded_tx else (64, 16, 8)
    ty = f"i{bits}"
    k_args, sig = _stage_kick_abi(ty, ty, sharded_tx)
    if sharded_tx:
        setup = (
            "  %g4 = shl nuw i32 %group, 2\n  %ge0 = add nuw i32 %g4, 16\n  %ge1 = add nuw i32 %ge0, 1\n  %ge2 = add nuw i32 %ge0, 2\n  %ge3 = add nuw i32 %ge0, 3\n"
            "  %ge1_64 = zext i32 %ge1 to i64\n  %ge2_64 = zext i32 %ge2 to i64\n  %ge3_64 = zext i32 %ge3 to i64\n"
            "  %pgip = getelementptr inbounds i32, i32 addrspace(1)* %await_cfg, i64 %ge1_64\n  %pg_in = load i32, i32 addrspace(1)* %pgip, align 4\n"
            "  %rbo_p = getelementptr inbounds i32, i32 addrspace(1)* %await_cfg, i64 %ge2_64\n  %r_boff = load i32, i32 addrspace(1)* %rbo_p, align 4\n"
            "  %rbl_p = getelementptr inbounds i32, i32 addrspace(1)* %await_cfg, i64 %ge3_64\n  %r_blen = load i32, i32 addrspace(1)* %rbl_p, align 4\n"
            "  %lim = lshr i32 %r_blen, 1\n  %lim64 = zext i32 %lim to i64\n  %src_bo_el = lshr i32 %r_boff, 1\n  %src_base = zext i32 %src_bo_el to i64\n"
            "  %pg_in64 = zext i32 %pg_in to i64\n  %g64 = zext i32 %group to i64\n"
            "  %pg_off = shl nuw i64 %pg_in64, 11\n  %dst_base = shl nuw i64 %g64, 11\n"
        )
        idx_calc = "  %sidx = add nuw i64 %src_base, %chk_idx\n  %didx = add nuw i64 %dst_base, %u64\n"
    else:
        setup = "  %tqp = getelementptr inbounds i32, i32 addrspace(1)* %pub_cfg, i64 3\n  %lim = load i32, i32 addrspace(1)* %tqp, align 4\n  %pg64 = zext i32 %group to i64\n  %pg_off = shl nuw i64 %pg64, 9\n  %lim64 = zext i32 %lim to i64\n"
        idx_calc = "  %sidx = add nuw i64 %chk_idx, 0\n  %didx = add nuw i64 %chk_idx, 0\n"
    ir = (
        f"\ndefine void @{kick_name}({sig}) local_unnamed_addr #0 {{\nentry:\n{setup}  br label %st_h\n"
        f"st_h:\n  %it = phi i32 [ 0, %entry ], [ %it_n, %st_l ]\n  %it_ok = icmp ult i32 %it, {n_it}\n  br i1 %it_ok, label %st_b, label %st_x\n"
        "st_b:\n  %it5 = shl nuw i32 %it, 5\n  %uin = or i32 %it5, %tid\n  %u64 = zext i32 %uin to i64\n"
        "  %chk_idx = add nuw i64 %pg_off, %u64\n  %ok = icmp ult i64 %chk_idx, %lim64\n  br i1 %ok, label %st_cp, label %st_l\n"
        f"st_cp:\n{idx_calc}  %sp = getelementptr inbounds {ty}, {ty} addrspace(1)* %SRC, i64 %sidx\n  %sv = load {ty}, {ty} addrspace(1)* %sp, align {al}\n"
        f"  %dp = getelementptr inbounds {ty}, {ty} addrspace(1)* %TX, i64 %didx\n  {_air_st(bits, '%sv', '%dp', True)}\n  br label %st_l\n"
        f"st_l:\n  %it_n = add nuw i32 %it, 1\n  br label %st_h\nst_x:\n{_emit_air_pub_epilogue_ir('%group', pfx='akpub', sync_contract=sync_contract)}  ret void\n}}\n"
    )
    return AirKernelSpec(kick_name, "air_dyn", 32, k_args), ir


def _emit_cfg_epoch_ir(fields: Sequence[tuple[int, str]]) -> str:
    lines = [s for idx, var in ((0, "ep_lo"), (1, "ep_hi"), *fields) for s in (f"  %c{idx}p = getelementptr inbounds i32, i32 addrspace(1)* %CFG, i64 {idx}", f"  %{var} = load i32, i32 addrspace(1)* %c{idx}p, align 4")]
    return "\n".join(lines + ["  %eplo64 = zext i32 %ep_lo to i64", "  %ephi64 = zext i32 %ep_hi to i64", "  %ephish = shl nuw i64 %ephi64, 32", "  %exp_ep = or i64 %eplo64, %ephish"]) + "\n"


def _emit_coherent_poll_ir(
    ptr: str,
    bits: int,
    target: str,
    entry_lbl: str,
    done_lbl: str,
    pfx: str,
    *,
    bounded: bool = True,
    timeout_lbl: str | None = None,
) -> str:
    if timeout_lbl is None:
        raise ValueError("_emit_coherent_poll_ir requires explicit timeout_lbl (silent fallthrough to done_lbl is forbidden)")
    ty = f"i{bits}"
    spin_cap = 33554432 if bounded else 268435456
    st_br = f"  %{pfx}_m = icmp ult i32 %{pfx}_sn, {spin_cap}\n  br i1 %{pfx}_m, label %{pfx}_h, label %{timeout_lbl}\n"
    return (
        f"  br label %{pfx}_h\n{pfx}_h:\n"
        f"  %{pfx}_sp = phi i32 [ 0, %{entry_lbl} ], [ %{pfx}_sn, %{pfx}_st ]\n"
        f"  %{pfx}_v = {_air_ld(bits, ptr, True)}\n"
        f"  %{pfx}_hit = icmp uge {ty} %{pfx}_v, {target}\n"
        f"  br i1 %{pfx}_hit, label %{done_lbl}, label %{pfx}_c\n{pfx}_c:\n"
        f"  %{pfx}_am = and i32 %{pfx}_sp, 15\n  %{pfx}_af = icmp eq i32 %{pfx}_am, 0\n"
        f"  br i1 %{pfx}_af, label %{pfx}_fn, label %{pfx}_st\n{pfx}_fn:\n"
        f"  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9\n  br label %{pfx}_st\n{pfx}_st:\n"
        f"  %{pfx}_sn = add nuw i32 %{pfx}_sp, 1\n{st_br}"
    )


def _emit_trailer_spin_ir(
    *,
    mode: str,
    bounded: bool,
    barrier_order: BarrierOrder = BarrierOrder.WG_THEN_FENCE,
    wait_local_done: bool = False,
    timeout_flag_sym: str | None = None,
) -> str:
    to_init = ""
    to_lbl: str | None = None
    to_blk = ""
    to_chk = ""
    if timeout_flag_sym is not None:
        to_lbl = "aw_timeout"
        to_init = f"  %to_z = icmp eq i32 %tid, 0\n  br i1 %to_z, label %to_clr, label %to_go\nto_clr:\n  store i32 0, i32 addrspace(3)* {timeout_flag_sym}, align 4\n  br label %to_go\nto_go:\n"
        to_blk = f"aw_timeout:\n  store i32 1, i32 addrspace(3)* {timeout_flag_sym}, align 4\n  br label %aw_sync\n"
        to_chk = f"  %to_v = load i32, i32 addrspace(3)* {timeout_flag_sym}, align 4\n  %to_bad = icmp ne i32 %to_v, 0\n  br i1 %to_bad, label %aw_abort, label %aw_ok\naw_abort:\n  ret void\naw_ok:\n"
    init_entry = "to_go" if timeout_flag_sym is not None else "entry"
    loc_spin = ""
    if wait_local_done:
        if mode == "row_range":
            loc_spin = (
                "  %ld_is0 = icmp eq i32 %tid, 0\n  br i1 %ld_is0, label %ld_h0, label %ld_end\nld_h0:\n"
                f"  %ld_s = phi i32 [ 0, %{init_entry} ], [ %ld_s_nxt, %ld_nx ]\n  %ld_ok = icmp ult i32 %ld_s, %n_st\n  br i1 %ld_ok, label %ld_b, label %ld_end\nld_b:\n"
                "  %ld_s64 = zext i32 %ld_s to i64\n  %ld_off = shl nuw i64 %ld_s64, 4\n  %ld_go = add nuw i64 %ld_off, 2\n"
                f"  %ld_p = getelementptr inbounds i32, i32 addrspace(1)* %LOCAL_DONE, i64 %ld_go\n{_emit_coherent_poll_ir('%ld_p', 32, '%loc_gen', 'ld_b', 'ld_nx', 'ld', bounded=bounded, timeout_lbl=to_lbl)}"
                "ld_nx:\n  %ld_s_nxt = add nuw i32 %ld_s, 1\n  br label %ld_h0\nld_end:\n"
            )
        else:
            loc_spin = (
                "  %ld_is0 = icmp eq i32 %tid, 0\n  br i1 %ld_is0, label %ld_go, label %ld_end\nld_go:\n"
                "  %ld_pps_ok = icmp ugt i32 %pps, 0\n  %ld_pps = select i1 %ld_pps_ok, i32 %pps, i32 1\n"
                "  %ld_sid = udiv i32 %group, %ld_pps\n  %ld_s64 = zext i32 %ld_sid to i64\n"
                "  %ld_off = shl nuw i64 %ld_s64, 4\n  %ld_goff = add nuw i64 %ld_off, 2\n"
                f"  %ld_p = getelementptr inbounds i32, i32 addrspace(1)* %LOCAL_DONE, i64 %ld_goff\n{_emit_coherent_poll_ir('%ld_p', 32, '%loc_gen', 'ld_go', 'ld_end', 'ld', bounded=bounded, timeout_lbl=to_lbl)}ld_end:\n"
            )
    pre_lbl = "ld_end" if wait_local_done else init_entry
    if mode in ("all_peers", "gather_peer", "row_range"):
        p_var, g_var = ("%ap", "%ag" if mode == "row_range" else "%group") if mode != "gather_peer" else ("%p_idx", "%pg_in")
        if mode == "row_range":
            pre = f"  %is0 = icmp eq i32 %tid, 0\n  br i1 %is0, label %aw_h, label %aw_sync\naw_h:\n  %ap = phi i32 [ 0, %{pre_lbl} ], [ %ap_n, %aw_p_l ]\n  %ap_ok = icmp ult i32 %ap, %n_peers\n  br i1 %ap_ok, label %aw_g_h, label %aw_sync\naw_g_h:\n  %ag = phi i32 [ %pg_start, %aw_h ], [ %ag_n, %aw_done ]\n  %ag_ok = icmp ult i32 %ag, %pg_end\n  br i1 %ag_ok, label %aw_b, label %aw_p_l\n"
            done_blk = "aw_done:\n  %ag_n = add nuw i32 %ag, 1\n  br label %aw_g_h\naw_p_l:\n  %ap_n = add nuw i32 %ap, 1\n  br label %aw_h\n"
        elif mode == "all_peers":
            pre = f"  %is0 = icmp eq i32 %tid, 0\n  br i1 %is0, label %aw_h, label %aw_sync\naw_h:\n  %ap = phi i32 [ 0, %{pre_lbl} ], [ %ap_n, %aw_done ]\n  %ap_ok = icmp ult i32 %ap, %n_peers\n  br i1 %ap_ok, label %aw_b, label %aw_sync\n"
            done_blk = "aw_done:\n  %ap_n = add nuw i32 %ap, 1\n  br label %aw_h\n"
        else:
            pre = "  %is0 = icmp eq i32 %tid, 0\n  %need_aw = xor i1 %is_self, true\n  %do_aw = and i1 %is0, %need_aw\n  br i1 %do_aw, label %aw_b, label %aw_sync\n"
            done_blk = "aw_done:\n  br label %aw_sync\n"
        hdr = f"{to_init}{loc_spin}{pre}aw_b:\n  %ps_base = mul nuw i32 {p_var}, %sh_pg\n  %ps_idx = add nuw i32 %ps_base, {g_var}\n  %ps64 = zext i32 %ps_idx to i64\n  %psp = getelementptr inbounds i32, i32 addrspace(1)* %PAGE_SLOT, i64 %ps64\n  %sl_id = load i32, i32 addrspace(1)* %psp, align 4\n  %pm = mul nuw i32 {p_var}, %spp\n  %tslot = add nuw i32 %pm, %sl_id\n  %ts64 = zext i32 %tslot to i64\n"
    else:
        hdr = f"{to_init}{loc_spin}  %is0 = icmp eq i32 %tid, 0\n  br i1 %is0, label %aw_b, label %aw_sync\naw_b:\n  %ps64 = zext i32 %group to i64\n  %psp = getelementptr inbounds i32, i32 addrspace(1)* %PAGE_SLOT, i64 %ps64\n  %sl_id = load i32, i32 addrspace(1)* %psp, align 4\n  %ts64 = zext i32 %sl_id to i64\n"
        done_blk = "aw_done:\n  br label %aw_sync\n"
    bar = "  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9\n  call void @air.wg.barrier(i32 1, i32 2) #15\n" if barrier_order == BarrierOrder.FENCE_THEN_WG else "  call void @air.wg.barrier(i32 2, i32 1) #15\n  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9\n"
    return (
        f"{hdr}  %tq64 = shl nuw i64 %ts64, 3\n  %tp = getelementptr inbounds i64, i64 addrspace(1)* %RX_TRAILERS, i64 %tq64\n"
        f"{_emit_coherent_poll_ir('%tp', 64, '%exp_ep', 'aw_b', 'aw_done', 'sp', bounded=bounded, timeout_lbl=to_lbl)}{done_blk}{to_blk}aw_sync:\n{bar}{to_chk}"
    )


def _emit_fold_abi_signature(
    out_ty: str, *, local_cached: bool, multi_peer: bool, chain_pub: bool, has_out_scale: bool = False,
    wait_local_done: bool = False, fuse_residual: bool = False, fuse_rmsnorm: bool = False, has_res_out: bool = False,
) -> tuple[list[tuple[str, str, str]], list[str]]:
    rx_nm, rx_k = ("RX_PEER_VA", "buf_r") if multi_peer else ("RX_DATA_0", "buf_rw")
    args = [("buf_rw", "i64", "RX_TRAILERS"), ("buf_r" if local_cached else "buf_rw", "i64", "LOCAL_IN"), ("buf_rw" if chain_pub else "buf_w", out_ty, "OUT"), ("buf_r", "i32", "PAGE_SLOT"), ("buf_r", "i32", "CFG"), (rx_k, "i64", rx_nm)]
    params = ["i64 addrspace(1)* noundef %RX_TRAILERS", f"i64 addrspace(1)* {'nocapture noundef readonly ' if local_cached else 'noundef '}%LOCAL_IN", f"{out_ty} addrspace(1)* {'noundef ' if chain_pub else 'nocapture noundef writeonly '}%OUT", "i32 addrspace(1)* nocapture noundef readonly %PAGE_SLOT", "i32 addrspace(1)* nocapture noundef readonly %CFG", f"i64 addrspace(1)* {'nocapture noundef readonly ' if multi_peer else 'noundef '}%{rx_nm}"]
    if chain_pub:
        args.extend((("buf_rw", "i64", "pub_ring"), ("buf_rw", "i32", "pub_done"), ("buf_r", "i32", "pub_cfg")))
        params.extend(("i64 addrspace(1)* noundef %pub_ring", "i32 addrspace(1)* noundef %pub_done", "i32 addrspace(1)* nocapture noundef readonly %pub_cfg"))
    if has_out_scale:
        args.append(("buf_w", "float", "OUT_SCALE"))
        params.append("float addrspace(1)* nocapture noundef writeonly %OUT_SCALE")
    if wait_local_done:
        args.append(("buf_rw", "i32", "LOCAL_DONE"))
        params.append("i32 addrspace(1)* noundef %LOCAL_DONE")
    if fuse_residual:
        args.append(("buf_r", out_ty, "RES_IN"))
        params.append(f"{out_ty} addrspace(1)* nocapture noundef readonly %RES_IN")
    if fuse_rmsnorm:
        args.append(("buf_r", out_ty, "NORM_GAMMA"))
        params.append(f"{out_ty} addrspace(1)* nocapture noundef readonly %NORM_GAMMA")
        if has_res_out:
            args.append(("buf_w", out_ty, "RES_OUT"))
            params.append(f"{out_ty} addrspace(1)* nocapture noundef writeonly %RES_OUT")
    return args + [("tid", "", "tid"), ("group_u1", "", "group")], params + ["i32 noundef %tid", "i32 noundef %group"]


def _emit_fused_crossing_sum_norm_ir(
    fold_name: str, f_params: Sequence[str], *, is_f32: bool, out_ty: str, mk: MonoidKind, multi_peer: bool,
    local_cached: bool, cols: int, eps: float, fuse_residual: bool, has_res_out: bool,
    wait_local_done: bool, col_strip_rows: int = 1,
) -> str:
    """Emit 1-TG-per-row (256T) fused `MG_OP_CROSSING_SUM_NORM`: await + AllReduce (+ residual -> RES_OUT) + TG-SRAM RMSNorm -> OUT."""
    el_b, al = (4, 4) if is_f32 else (2, 2)
    sm_row = f"@{fold_name}_sm_row"
    sm_sq = f"@{fold_name}_sm_sq"
    inv_d_hex = _f32_llvm_hex(1.0 / float(max(1, cols)))
    eps_hex = _f32_llvm_hex(float(eps))
    is_col_strip = col_strip_rows > 1
    loc_elem = (
        f"  %cs_s = udiv i32 %c, %cs_w\n  %cs_ci = urem i32 %c, %cs_w\n"
        f"  %cs_s64 = zext i32 %cs_s to i64\n  %cs_ci64 = zext i32 %cs_ci to i64\n"
        f"  %cs_sr = mul nuw i64 %cs_s64, {int(col_strip_rows)}\n  %cs_rr = add nuw i64 %cs_sr, %row64\n"
        f"  %cs_ro = mul nuw i64 %cs_rr, %cs_w64\n  %src_idx = add nuw i64 %cs_ro, %cs_ci64\n"
        if is_col_strip else
        "  %src_idx = add nuw i64 %row_el_base, %c64\n"
    )
    loc_ld = (
        f"  %lp = getelementptr inbounds float, float addrspace(1)* %loc_el, i64 %src_idx\n  %lv_i = bitcast float addrspace(1)* %lp to i32 addrspace(1)*\n  %lv_r = {_air_ld(32, '%lv_i', not local_cached)}\n  %lv = bitcast i32 %lv_r to float\n"
        if is_f32 else
        f"  %lp = getelementptr inbounds bfloat, bfloat addrspace(1)* %loc_el, i64 %src_idx\n  %lv_i = bitcast bfloat addrspace(1)* %lp to i16 addrspace(1)*\n  %lv_r = {_air_ld(16, '%lv_i', not local_cached)}\n  %lv_b = bitcast i16 %lv_r to bfloat\n  %lv = fpext bfloat %lv_b to float\n"
    )
    if not multi_peer:
        rx_ld = (
            f"  %rp0 = getelementptr inbounds float, float addrspace(1)* %rx0_el, i64 %src_idx\n  %rp0i = bitcast float addrspace(1)* %rp0 to i32 addrspace(1)*\n  %rv0r = {_air_ld(32, '%rp0i', True)}\n  %rv0 = bitcast i32 %rv0r to float\n{_emit_comb_ir('%lv', '%rv0', '%sum_ar', mk)}\n"
            if is_f32 else
            f"  %rp0 = getelementptr inbounds bfloat, bfloat addrspace(1)* %rx0_el, i64 %src_idx\n  %rp0i = bitcast bfloat addrspace(1)* %rp0 to i16 addrspace(1)*\n  %rv0r = {_air_ld(16, '%rp0i', True)}\n  %rv0b = bitcast i16 %rv0r to bfloat\n  %rv0 = fpext bfloat %rv0b to float\n{_emit_comb_ir('%lv', '%rv0', '%sum_ar', mk)}\n"
        )
    else:
        bsh = 2 if is_f32 else 1
        va_ir, rvp = _emit_peer_va_ptr("%fp", "%src_boff", "i32" if is_f32 else "i16", "nrx")
        conv_rx = (
            f"  %rv_r = {_air_ld(32, rvp, True)}\n  %rv_f = bitcast i32 %rv_r to float\n"
            if is_f32 else
            f"  %rv_r = {_air_ld(16, rvp, True)}\n  %rv_b = bitcast i16 %rv_r to bfloat\n  %rv_f = fpext bfloat %rv_b to float\n"
        )
        rx_ld = (
            f"  %src_boff = shl nuw i64 %src_idx, {bsh}\n  br label %npf_h\nnpf_h:\n"
            "  %fp = phi i32 [ 0, %p1_b ], [ %fp_n, %npf_l ]\n  %sum_ar = phi float [ %lv, %p1_b ], [ %cb_f, %npf_l ]\n"
            f"  %fp_ok = icmp ult i32 %fp, %n_peers\n  br i1 %fp_ok, label %npf_b, label %npf_x\nnpf_b:\n{va_ir}{conv_rx}{_emit_comb_ir('%sum_ar', '%rv_f', '%cb_f', mk)}\n  br label %npf_l\nnpf_l:\n  %fp_n = add nuw i32 %fp, 1\n  br label %npf_h\nnpf_x:\n"
        )
    res_ir = (
        f"  %rsp = getelementptr inbounds {out_ty}, {out_ty} addrspace(1)* %RES_IN, i64 %out_idx\n  %rsv = load {out_ty}, {out_ty} addrspace(1)* %rsp, align {al}\n"
        + ("  %val_f = fadd fast float %sum_ar, %rsv\n" if is_f32 else "  %rsf = fpext bfloat %rsv to float\n  %val_f = fadd fast float %sum_ar, %rsf\n")
        if fuse_residual else "  %val_f = fadd fast float %sum_ar, 0.000000e+00\n"
    )
    res_st = (
        f"  %rop = getelementptr inbounds {out_ty}, {out_ty} addrspace(1)* %RES_OUT, i64 %out_idx\n"
        + ("  store float %val_f, float addrspace(1)* %rop, align 4\n" if is_f32 else "  %val_bf = fptrunc float %val_f to bfloat\n  store bfloat %val_bf, bfloat addrspace(1)* %rop, align 2\n")
        if has_res_out else ("" if is_f32 else "  %val_bf = fptrunc float %val_f to bfloat\n")
    )
    sm_st = (
        f"  %smp = getelementptr inbounds [{cols} x {out_ty}], [{cols} x {out_ty}] addrspace(3)* {sm_row}, i64 0, i64 %c64\n"
        f"  store {out_ty} {'%val_f' if is_f32 else '%val_bf'}, {out_ty} addrspace(3)* %smp, align {al}\n"
    )
    sm_ld = (
        f"  %smp2 = getelementptr inbounds [{cols} x {out_ty}], [{cols} x {out_ty}] addrspace(3)* {sm_row}, i64 0, i64 %c2_64\n"
        f"  %sv2 = load {out_ty}, {out_ty} addrspace(3)* %smp2, align {al}\n"
        + ("  %sf2 = fadd fast float %sv2, 0.000000e+00\n" if is_f32 else "  %sf2 = fpext bfloat %sv2 to float\n")
    )
    gm_ld = (
        f"  %gmp = getelementptr inbounds {out_ty}, {out_ty} addrspace(1)* %NORM_GAMMA, i64 %c2_64\n"
        f"  %gmv = load {out_ty}, {out_ty} addrspace(1)* %gmp, align {al}\n"
        + ("  %gmf = fadd fast float %gmv, 0.000000e+00\n" if is_f32 else "  %gmf = fpext bfloat %gmv to float\n")
    )
    cs_setup = (
        f"  %cs_d = select i1 %n_st_gt1, i32 %n_st, i32 1\n  %cs_w = udiv i32 {cols}, %cs_d\n  %cs_w64 = zext i32 %cs_w to i64\n"
        if is_col_strip else ""
    )
    row_pg_ir = (
        "  %pg_start = add nuw i32 0, 0\n  %pg_end = add nuw i32 %sh_pg, 0\n"
        if is_col_strip else
        f"  %rb0 = mul nuw i32 %group, {cols * el_b}\n  %rb1 = add nuw i32 %rb0, {cols * el_b - 1}\n"
        "  %pg_start = lshr i32 %rb0, 12\n  %pg_last = lshr i32 %rb1, 12\n  %pg_end_r = add nuw i32 %pg_last, 1\n"
        "  %pg_c = icmp ult i32 %pg_end_r, %sh_pg\n  %pg_end = select i1 %pg_c, i32 %pg_end_r, i32 %sh_pg\n"
    )
    to_sym = f"@{fold_name}_aw_to"
    spin_ir = _emit_trailer_spin_ir(mode="row_range", bounded=True, barrier_order=BarrierOrder.FENCE_THEN_WG, wait_local_done=wait_local_done, timeout_flag_sym=to_sym)
    return (
        f"\n{sm_row} = internal addrspace(3) global [{cols} x {out_ty}] undef, align 16\n"
        f"{sm_sq} = internal addrspace(3) global [8 x float] undef, align 16\n"
        f"{to_sym} = internal addrspace(3) global i32 undef, align 4\n"
        f"define void @{fold_name}({', '.join(f_params)}) local_unnamed_addr #0 {{\nentry:\n"
        f"{_emit_cfg_epoch_ir(((2, 'tot_el'), (3, 'n_peers'), (4, 'spp'), (5, 'sh_pg'), (10, 'loc_gen'), (11, 'n_st')))}"
        f"  %n_st_gt1 = icmp ugt i32 %n_st, 1\n{cs_setup}{row_pg_ir}{spin_ir}"
        f"  %loc_el = bitcast i64 addrspace(1)* %LOCAL_IN to {out_ty} addrspace(1)*\n"
        + ("" if multi_peer else f"  %rx0_el = bitcast i64 addrspace(1)* %RX_DATA_0 to {out_ty} addrspace(1)*\n")
        + f"  %row64 = zext i32 %group to i64\n  %row_el_base = mul nuw i64 %row64, {cols}\n  br label %p1_h\np1_h:\n"
        f"  %c = phi i32 [ %tid, %aw_ok ], [ %c_n, %p1_l ]\n  %sq = phi float [ 0.000000e+00, %aw_ok ], [ %sq_n, %p1_l ]\n"
        f"  %c_ok = icmp ult i32 %c, {cols}\n  br i1 %c_ok, label %p1_b, label %p1_x\np1_b:\n"
        f"  %c64 = zext i32 %c to i64\n  %out_idx = add nuw i64 %row_el_base, %c64\n{loc_elem}{loc_ld}{rx_ld}{res_ir}{res_st}{sm_st}"
        "  %vsq = fmul fast float %val_f, %val_f\n  %sq_n = fadd fast float %sq, %vsq\n  br label %p1_l\np1_l:\n"
        "  %c_n = add nuw i32 %c, 256\n  br label %p1_h\np1_x:\n"
        "  %sg = lshr i32 %tid, 5\n  %ln = and i32 %tid, 31\n  %sg_sq = call fast float @air.simd_sum.f32(float %sq) #15\n"
        "  %ln0 = icmp eq i32 %ln, 0\n  br i1 %ln0, label %wr_sq, label %rd_sq\nwr_sq:\n"
        f"  %sg64 = zext i32 %sg to i64\n  %sqp = getelementptr inbounds [8 x float], [8 x float] addrspace(3)* {sm_sq}, i64 0, i64 %sg64\n"
        "  store float %sg_sq, float addrspace(3)* %sqp, align 4\n  br label %rd_sq\nrd_sq:\n"
        "  call void @air.wg.barrier(i32 2, i32 1) #15\n"
        "  %in8 = icmp ult i32 %ln, 8\n  %ln64 = zext i32 %ln to i64\n"
        f"  %sqp2 = getelementptr inbounds [8 x float], [8 x float] addrspace(3)* {sm_sq}, i64 0, i64 %ln64\n"
        "  %sqv = select i1 %in8, float 0.000000e+00, float 0.000000e+00\n  br i1 %in8, label %ld_sq8, label %mr_sq8\nld_sq8:\n"
        "  %sql = load float, float addrspace(3)* %sqp2, align 4\n  br label %mr_sq8\nmr_sq8:\n"
        "  %sq_in = phi float [ %sql, %ld_sq8 ], [ %sqv, %rd_sq ]\n"
        f"  %tot_sq = call fast float @air.simd_sum.f32(float %sq_in) #15\n"
        f"  %msq = fmul fast float %tot_sq, {inv_d_hex}\n  %meps = fadd fast float %msq, {eps_hex}\n"
        "  %inv_rms = call fast float @air.fast_rsqrt.f32(float %meps) #4\n  br label %p2_h\np2_h:\n"
        f"  %c2 = phi i32 [ %tid, %mr_sq8 ], [ %c2_n, %p2_l ]\n  %c2_ok = icmp ult i32 %c2, {cols}\n  br i1 %c2_ok, label %p2_b, label %p2_x\np2_b:\n"
        f"  %c2_64 = zext i32 %c2 to i64\n  %o2_idx = add nuw i64 %row_el_base, %c2_64\n{sm_ld}{gm_ld}"
        "  %nv0 = fmul fast float %sf2, %inv_rms\n  %nv1 = fmul fast float %nv0, %gmf\n"
        f"  %op2 = getelementptr inbounds {out_ty}, {out_ty} addrspace(1)* %OUT, i64 %o2_idx\n"
        + ("  store float %nv1, float addrspace(1)* %op2, align 4\n" if is_f32 else "  %nv_bf = fptrunc float %nv1 to bfloat\n  store bfloat %nv_bf, bfloat addrspace(1)* %op2, align 2\n")
        + "  br label %p2_l\np2_l:\n  %c2_n = add nuw i32 %c2, 256\n  br label %p2_h\np2_x:\n  ret void\n}\n"
    )


def _emit_bfloat_guarded_store_pair(iz0: str, iz1: str, *, apply_sign: bool = True) -> str:
    pre = f"  %ov0 = fmul fast float {iz0}, %rs0\n  %ov1 = fmul fast float {iz1}, %rs1\n" if apply_sign else ""
    vs = ("%ov0", "%ov1") if apply_sign else (iz0, iz1)
    return pre + "".join(f"  br i1 %ok{k}, label %st{k}_t, label %st{k}_e\nst{k}_t:\n  %ob{k} = fptrunc float {vs[k]} to bfloat\n  %op{k} = getelementptr inbounds bfloat, bfloat addrspace(1)* %OUT, i64 %e{k}\n  store bfloat %ob{k}, bfloat addrspace(1)* %op{k}, align 2\n  br label %st{k}_e\nst{k}_e:\n" for k in (0, 1))


def _emit_fwht64_i8_guarded_store_pair(z0: str, z1: str, pfx: str = "fwq") -> str:
    p = f"%{pfx}"
    stores = "".join(f"  br i1 %ok{k}, label %{pfx}_st{k}_t, label %{pfx}_st{k}_e\n{pfx}_st{k}_t:\n  {p}_op{k} = getelementptr inbounds i8, i8 addrspace(1)* %OUT, i64 %e{k}\n  store i8 {p}_q{k}, i8 addrspace(1)* {p}_op{k}, align 1\n  br label %{pfx}_st{k}_e\n{pfx}_st{k}_e:\n" for k in (0, 1))
    return (
        f"  {p}_ab0 = call fast float @air.fast_fabs.f32(float {z0}) #4\n  {p}_ab1 = call fast float @air.fast_fabs.f32(float {z1}) #4\n"
        f"  {p}_abm = call fast float @air.fast_fmax.f32(float {p}_ab0, float {p}_ab1) #4\n  {p}_bmax = call fast float @air.simd_max.f32(float {p}_abm) #15\n"
        f"  {p}_sc = fdiv fast float {p}_bmax, 1.270000e+02\n  {p}_nz = fcmp fast ogt float {p}_bmax, 0x3D70000000000000\n"
        f"  {p}_invr = fdiv fast float 1.270000e+02, {p}_bmax\n  {p}_inv = select i1 {p}_nz, float {p}_invr, float 0.000000e+00\n"
        f"  {p}_s0 = fmul fast float {z0}, {p}_inv\n  {p}_s1 = fmul fast float {z1}, {p}_inv\n"
        f"  {p}_r0 = call fast float @air.fast_rint.f32(float {p}_s0) #4\n  {p}_r1 = call fast float @air.fast_rint.f32(float {p}_s1) #4\n"
        f"  {p}_c0 = call fast float @air.fast_clamp.f32(float {p}_r0, float -1.270000e+02, float 1.270000e+02) #4\n  {p}_c1 = call fast float @air.fast_clamp.f32(float {p}_r1, float -1.270000e+02, float 1.270000e+02) #4\n"
        f"  {p}_q0 = call i8 @air.convert.s.i8.f.f32(float {p}_c0) #4\n  {p}_q1 = call i8 @air.convert.s.i8.f.f32(float {p}_c1) #4\n{stores}"
        f"  {p}_l0 = icmp eq i32 %lane, 0\n  br i1 {p}_l0, label %{pfx}_scw, label %{pfx}_scd\n{pfx}_scw:\n  {p}_scp = getelementptr inbounds float, float addrspace(1)* %OUT_SCALE, i64 %gblk\n  store float {p}_sc, float addrspace(1)* {p}_scp, align 4\n  br label %{pfx}_scd\n{pfx}_scd:\n"
    )


def _emit_dual_width_copy_ir(*, out_ty: str, is_gather: bool, is_rx: bool, local_cached: bool, multi_peer: bool, chain_pub: bool) -> str:
    def _rx_ld(w: int, idx: str, dst: str, sfx: str) -> str:
        if not multi_peer:
            bc, base = ("", "%RX_DATA_0") if w == 64 else (f"  %rx16_{sfx} = bitcast i64 addrspace(1)* %RX_DATA_0 to i16 addrspace(1)*\n", f"%rx16_{sfx}")
            return f"{bc}  %rp{w}_{sfx} = getelementptr inbounds i{w}, i{w} addrspace(1)* {base}, i64 {idx}\n  {dst} = {_air_ld(w, f'%rp{w}_{sfx}', True)}"
        va_ir, va_p = _emit_peer_va_ptr("%p_idx" if is_gather else None, f"%sb_{sfx}", f"i{w}", f"cp{w}_{sfx}")
        return f"  %sb_{sfx} = shl nuw i64 {idx}, {3 if w == 64 else 1}\n{va_ir}  {dst} = {_air_ld(w, va_p, True)}"

    blocks = []
    for w, n_it, sh_b_shift, pg_shift, sfx in ((64, 16, 3, 9, "6"), (16, 64, 1, 11, "2")):
        idx_v, lim_v, dst_i, out_p = f"%src_{sfx}", f"%lim_{sfx}", f"%dst_{sfx}", f"%out_{sfx}"
        bc_loc, loc_base = ("", "%LOCAL_IN") if w == 64 else (f"  %loc16_{sfx} = bitcast i64 addrspace(1)* %LOCAL_IN to i16 addrspace(1)*\n", f"%loc16_{sfx}")
        if is_gather:
            init_off, pg_src = f"  %dsh32_{sfx} = lshr i32 %rank_boff, {sh_b_shift}\n  %dsh_{sfx} = zext i32 %dsh32_{sfx} to i64\n", "%pgi64_c"
            load_body = (
                f"  br i1 %is_self, label %cp{w}_loc, label %cp{w}_rx\ncp{w}_loc:\n  %lp_{sfx} = getelementptr inbounds i{w}, i{w} addrspace(1)* {loc_base}, i64 {idx_v}\n"
                f"  %lv_{sfx} = {_air_ld(w, f'%lp_{sfx}', not local_cached)}\n  br label %cp{w}_st\ncp{w}_rx:\n{_rx_ld(w, idx_v, f'%rv_{sfx}', sfx)}\n  br label %cp{w}_st\n"
                f"cp{w}_st:\n  %val_{sfx} = phi i{w} [ %lv_{sfx}, %cp{w}_loc ], [ %rv_{sfx}, %cp{w}_rx ]\n  {dst_i} = add nuw i64 %dsh_{sfx}, {idx_v}\n"
            )
            len_var = "%rank_blen"
        else:
            init_off, pg_src = "", "%fpg64"
            ld_ir = _rx_ld(w, idx_v, f"%val_{sfx}", sfx) if is_rx else f"  %lp_{sfx} = getelementptr inbounds i{w}, i{w} addrspace(1)* {loc_base}, i64 {idx_v}\n  %val_{sfx} = {_air_ld(w, f'%lp_{sfx}', not local_cached)}"
            load_body = f"{ld_ir}\n  {dst_i} = add nuw i64 {idx_v}, 0\n"
            len_var = "%tot_b"
        blocks.append(
            f"cp{w}_init:\n  %shn_{sfx} = lshr i32 {len_var}, {sh_b_shift}\n  {lim_v} = zext i32 %shn_{sfx} to i64\n{init_off}  %pg_{sfx} = shl nuw i64 {pg_src}, {pg_shift}\n"
            f"  {out_p} = bitcast {out_ty} addrspace(1)* %OUT to i{w} addrspace(1)*\n{bc_loc}  br label %cp{w}_h\n"
            f"cp{w}_h:\n  %it_{sfx} = phi i32 [ 0, %cp{w}_init ], [ %itn_{sfx}, %cp{w}_l ]\n  %ok_{sfx} = icmp ult i32 %it_{sfx}, {n_it}\n  br i1 %ok_{sfx}, label %cp{w}_b, label %done_all\n"
            f"cp{w}_b:\n  %its_{sfx} = shl nuw i32 %it_{sfx}, 5\n  %q_{sfx} = or i32 %its_{sfx}, %tid\n  %q64_{sfx} = zext i32 %q_{sfx} to i64\n  {idx_v} = add nuw i64 %pg_{sfx}, %q64_{sfx}\n  %in_{sfx} = icmp ult i64 {idx_v}, {lim_v}\n  br i1 %in_{sfx}, label %cp{w}_go, label %cp{w}_l\n"
            f"cp{w}_go:\n{load_body}  %dp_{sfx} = getelementptr inbounds i{w}, i{w} addrspace(1)* {out_p}, i64 {dst_i}\n  {_air_st(w, f'%val_{sfx}', f'%dp_{sfx}', chain_pub)}\n  br label %cp{w}_l\ncp{w}_l:\n  %itn_{sfx} = add nuw i32 %it_{sfx}, 1\n  br label %cp{w}_h\n"
        )
    return "".join(blocks)


def compile_mesh0_aot_collective_metallib(
    cap: AirCapability, *, dtype: str = "bf16", monoid_kind: MonoidKind = MonoidKind.SUM,
    await_mode: AwaitMode = AwaitMode.REDUCE, n_peers: int = 1, local_cached: bool = False, sharded_tx: bool = False,
    chain_pub: bool = False, wire_codec: CodecExpr = ATOM_WIRE_BF16, out_basis: str = "id", rad_sign_mask: int | None = None,
    sync_contract: Any = None,
    wait_local_done: bool = False, fuse_residual: bool = False, fuse_rmsnorm: bool = False,
    rmsnorm_cols: int = 0, rmsnorm_eps: float = 1e-6, has_res_out: bool = False,
    col_strip_rows: int = 1, col_strip_n: int = 0,
    combine_ir: Any = None, carrier_vec_len: int = 0, mat_k: int = 0,
) -> tuple[bytes, tuple[str, str]]:
    """Compile the singular SPEC-09 AOT stage-kick + await kernel for ALL collectives, monoids (C0/C1/C2/custom), codecs & world sizes (2..32)."""
    from .algebra import (
        BUILTIN_COMBINE_IRS, MAX_COMBINE_IR, MIN_COMBINE_IR, OVERWRITE_COMBINE_IR,
        SUM_COMBINE_IR, MonoidCombineIR,
    )

    if not isinstance(cap, AirCapability):
        raise TypeError(f"compile_mesh0_aot_collective_metallib requires an explicit AirCapability operand; got {type(cap).__name__}")
    is_f32, mk, wc, ob = str(dtype).strip().lower() in ("f32", "fp32", "float32"), MonoidKind(monoid_kind), wire_codec, str(out_basis or "id").strip().lower()
    resolved_cir: MonoidCombineIR | None = combine_ir if isinstance(combine_ir, MonoidCombineIR) else None
    is_native_c0 = mk in (MonoidKind.SUM, MonoidKind.MAX, MonoidKind.MIN, MonoidKind.OVERWRITE)
    is_custom_or_higher_cir = (
        resolved_cir is not None
        and resolved_cir not in (SUM_COMBINE_IR, MAX_COMBINE_IR, MIN_COMBINE_IR, OVERWRITE_COMBINE_IR)
    )
    is_general_monoid = is_custom_or_higher_cir or (not is_native_c0)
    if is_general_monoid and resolved_cir is None:
        resolved_cir = BUILTIN_COMBINE_IRS.get(mk)
        if resolved_cir is None:
            raise ValueError(f"Unsupported AOT monoid_kind={monoid_kind!r}")
    if await_mode not in (AwaitMode.REDUCE, AwaitMode.REDUCE_RX_ONLY, AwaitMode.GATHER, AwaitMode.COPY_RX, AwaitMode.COPY_LOCAL): raise ValueError(f"Unsupported AOT await_mode={await_mode!r}")
    if wc not in (ATOM_WIRE_BF16, ATOM_FP32) and not is_compressed_wire_codec(wc): raise ValueError(f"Unsupported AOT wire_codec={wire_codec!r}")
    if ob not in ("id", "fwht64_i8", "fwht64_bf16"): raise ValueError(f"Unsupported AOT out_basis={out_basis!r}; expected 'id', 'fwht64_i8', or 'fwht64_bf16'")
    if is_compressed_wire_codec(wc) and (is_f32 or is_general_monoid or (await_mode in (AwaitMode.REDUCE, AwaitMode.REDUCE_RX_ONLY) and mk != MonoidKind.SUM) or await_mode in (AwaitMode.GATHER, AwaitMode.COPY_LOCAL)):
        raise ValueError(f"Illegal compressed wire_codec={wc!r} for dtype={dtype!r}, await_mode={await_mode!r}, monoid_kind={mk!r} (silent bf16 downgrade forbidden)")
    is_comp = is_compressed_wire_codec(wc)
    has_fwht = _wire_codec_has_fwht(wc) if is_comp else False
    is_fwht64_i8, is_fwht64_bf16 = ob == "fwht64_i8", ob == "fwht64_bf16"
    if (is_fwht64_i8 or is_fwht64_bf16) and (not is_comp or not has_fwht or chain_pub):
        raise ValueError(f"AOT out_basis={ob!r} requires Hadamard compressed wire_codec and chain_pub=False; got wire_codec={wc!r}, chain_pub={chain_pub}")
    eff_fuse_norm = bool(fuse_rmsnorm and (not is_comp) and (not is_general_monoid) and (not chain_pub) and await_mode == AwaitMode.REDUCE and int(rmsnorm_cols) > 0 and int(rmsnorm_cols) <= (8192 if is_f32 else 16384))
    eff_fuse_res = bool(fuse_residual and (not is_comp) and (not is_general_monoid) and (not chain_pub) and await_mode == AwaitMode.REDUCE)
    eff_res_out = bool(eff_fuse_norm and has_res_out)
    eff_cs_rows = int(col_strip_rows) if (int(col_strip_rows) > 1 and int(col_strip_n) > 0 and not chain_pub) else 1
    eff_rad_mask, np_int = (_RAD_SIGN_MASK if rad_sign_mask is None else (int(rad_sign_mask) & ((1 << 64) - 1))), max(0, int(n_peers))
    multi_peer, out_ty = np_int >= 2, ("float" if (is_f32 or is_general_monoid) else "bfloat")
    ob_tag = "_fwht64i8" if is_fwht64_i8 else ("_fwht64bf16" if is_fwht64_bf16 else "")
    fu_tag = f"{'_wld' if wait_local_done else ''}{'_res' if eff_fuse_res else ''}{f'_rms{int(rmsnorm_cols)}' if eff_fuse_norm else ''}{'_ro' if eff_res_out else ''}{f'_cs{eff_cs_rows}x{int(col_strip_n)}' if eff_cs_rows > 1 else ''}"
    cir_sig = (
        f"{'_'.join(resolved_cir.scalar_carriers)}_{hashlib.sha256(repr(resolved_cir).encode('utf-8')).hexdigest()[:8]}"
        if resolved_cir is not None
        else ""
    )
    mc_tag = f"_cir_{cir_sig}_d{int(carrier_vec_len)}{f'_mk{int(mat_k)}' if int(mat_k) >= 2 else ''}" if (is_general_monoid and resolved_cir is not None) else ""
    tag = f"aot_{await_mode}_{'f32' if (is_f32 or is_general_monoid) else 'bf16'}_{mk}_{codec_expr_tag(wc)}_{'mp' if multi_peer else f'p{np_int}'}{'_lc' if local_cached else ''}{'_stx' if sharded_tx else ''}{'_cp' if chain_pub else ''}{ob_tag}{fu_tag}{mc_tag}"
    kick_name, fold_name = f"air_mesh0_aot_stage_kick_{tag}", f"air_mesh0_aot_await_{tag}"
    chain_ir = _emit_air_pub_epilogue_ir("%group", pfx="afpub", sync_contract=sync_contract) if chain_pub else ""

    def _comp_exit(v0: str, v1: str) -> str:
        if is_fwht64_i8: return _emit_fwht64_i8_guarded_store_pair(v0, v1, "fwq")
        if is_fwht64_bf16 or not has_fwht: return _emit_bfloat_guarded_store_pair(v0, v1, apply_sign=False)
        ifw_ir, iz0, iz1 = _emit_fwht64_ssa(v0, v1, "%lane", "ifw", apply_sign=False)
        return f"{ifw_ir}\n{_emit_bfloat_guarded_store_pair(iz0, iz1)}"

    if is_comp:
        bpp = resolve_wire_page_spec(wc)[0]
        sp_kick, ir_kick = _emit_compressed_stage_kick_ir(kick_name, wire_codec=wc, sharded_tx=sharded_tx, sync_contract=sync_contract, rad_sign_mask=eff_rad_mask)
        f_args, f_params = _emit_fold_abi_signature("i64" if chain_pub else ("i8" if is_fwht64_i8 else "bfloat"), local_cached=local_cached, multi_peer=multi_peer, chain_pub=chain_pub, has_out_scale=is_fwht64_i8, wait_local_done=wait_local_done)
        if await_mode in (AwaitMode.REDUCE, AwaitMode.REDUCE_RX_ONLY):
            is_rx_only = await_mode == AwaitMode.REDUCE_RX_ONLY
            loc_ir, loc_p8 = ("", "") if is_rx_only else _emit_page_i8_ptr("%LOCAL_IN", "%pg_qoff", "loc")
            if is_rx_only:
                if multi_peer:
                    va0_ir, r0_p8 = _emit_peer_va_ptr(None, "%pg_boff", "i8", "mp0")
                    loc_init_ir, l0_v, l1_v = va0_ir + _emit_codec_page_op_ir(wc, Direction.DECODE, r0_p8, "%b", "lu", coherent=True), "%lu_out_a", "%lu_out_b"
                else:
                    r0_ir, r0_p8 = _emit_page_i8_ptr("%RX_DATA_0", "%pg_qoff", "rx0")
                    loc_init_ir, l0_v, l1_v = r0_ir + _emit_codec_page_op_ir(wc, Direction.DECODE, r0_p8, "%b", "lu", coherent=True), "%lu_out_a", "%lu_out_b"
            elif local_cached:
                lfw_ir, l0_v, l1_v = _emit_fwht64_ssa("%la0", "%la1", "%lane", "lfw", apply_sign=True) if has_fwht else ("", "%la0", "%la1")
                loc_init_ir = f"  %loc_bf = bitcast i64 addrspace(1)* %LOCAL_IN to bfloat addrspace(1)*\n{_emit_bfloat_guarded_load_pair('%loc_bf', 'la', 'lld')}{lfw_ir}\n"
            else:
                loc_init_ir, l0_v, l1_v = _emit_codec_page_op_ir(wc, Direction.DECODE, loc_p8, "%b", "lu", coherent=False), "%lu_out_a", "%lu_out_b"
            if not multi_peer:
                if is_rx_only:
                    rx_ptr_setup = ""
                    peer_fold_ir = f"  %sum0 = fadd fast float {l0_v}, 0.000000e+00\n  %sum1 = fadd fast float {l1_v}, 0.000000e+00\n"
                else:
                    rx_ptr_setup, rx0_p8 = _emit_page_i8_ptr("%RX_DATA_0", "%pg_qoff", "rx0")
                    ru_ir = _emit_codec_page_op_ir(wc, Direction.DECODE, rx0_p8, "%b", "ru0", coherent=True)
                    peer_fold_ir = f"{ru_ir}  %sum0 = fadd fast float {l0_v}, %ru0_out_a\n  %sum1 = fadd fast float {l1_v}, %ru0_out_b\n"
            else:
                va_ir, rxp_p8 = _emit_peer_va_ptr("%fp", "%pg_boff", "i8", "mp")
                ru_ir = _emit_codec_page_op_ir(wc, Direction.DECODE, rxp_p8, "%b", "rup", coherent=True)
                fp_start = 1 if is_rx_only else 0
                peer_fold_ir = (
                    f"  br label %pf_h\npf_h:\n  %fp = phi i32 [ {fp_start}, %loc_dn ], [ %fp_n, %pf_l ]\n  %sum0 = phi float [ {l0_v}, %loc_dn ], [ %n0, %pf_l ]\n  %sum1 = phi float [ {l1_v}, %loc_dn ], [ %n1, %pf_l ]\n"
                    f"  %fp_ok = icmp ult i32 %fp, %n_peers\n  br i1 %fp_ok, label %pf_b, label %pf_x\npf_b:\n{va_ir}{ru_ir}  %n0 = fadd fast float %sum0, %rup_out_a\n  %n1 = fadd fast float %sum1, %rup_out_b\n  br label %pf_l\npf_l:\n  %fp_n = add nuw i32 %fp, 1\n  br label %pf_h\npf_x:\n"
                )
                rx_ptr_setup = ""
            out_ptr_setup, out_write_ir = ((_emit_page_i8_ptr("%OUT", "%pg_qoff", "out")[0], _emit_codec_page_op_ir(wc, Direction.ENCODE, "%out_p8", "%b", "cpk", in_pair=("%sum0", "%sum1"), coherent=True)) if chain_pub else ("", _comp_exit("%sum0", "%sum1")))
            cfg_fields = ((2, "tot_el"), (3, "n_peers"), (4, "spp"), (5, "sh_pg"), (8, "pps"), (9, "bps")) + (((10, "loc_gen"),) if wait_local_done else ())
            to_sym_c = f"@{fold_name}_aw_to"
            cfg_ir, spin_ir = _emit_cfg_epoch_ir(cfg_fields), _emit_trailer_spin_ir(mode="all_peers", bounded=False, barrier_order=BarrierOrder.FENCE_THEN_WG, wait_local_done=wait_local_done, timeout_flag_sym=to_sym_c)
            ptr_setup = f"  %pg_qoff = shl nuw i64 %pg64, 9\n  %pg_boff = shl nuw i64 %pg64, 12\n{loc_ir}{rx_ptr_setup}{out_ptr_setup}"
            blk_body = f"{loc_init_ir}  br label %loc_dn\nloc_dn:\n{peer_fold_ir}{out_write_ir}"
        else:
            to_sym_c = f"@{fold_name}_aw_to"
            cfg_ir, spin_ir = _emit_cfg_epoch_ir(((2, "tot_el"), (8, "pps"), (9, "bps"))), _emit_trailer_spin_ir(mode="single_rx", bounded=False, barrier_order=BarrierOrder.FENCE_THEN_WG, timeout_flag_sym=to_sym_c)
            if multi_peer:
                va_ir, rx0_p8 = _emit_peer_va_ptr(None, "%pg_boff", "i8", "srx")
                ptr_setup = f"  %pg_boff = shl nuw i64 %pg64, 12\n{va_ir}"
            else:
                rx_ir, rx0_p8 = _emit_page_i8_ptr("%RX_DATA_0", "%pg_qoff", "rx0")
                ptr_setup = f"  %pg_qoff = shl nuw i64 %pg64, 9\n{rx_ir}"
            blk_body = _emit_codec_page_op_ir(wc, Direction.DECODE, rx0_p8, "%b", "ru0", coherent=True) + _comp_exit("%ru0_out_a", "%ru0_out_b")
        rad_hoist_ir = "" if ((not has_fwht) or ((is_fwht64_i8 or is_fwht64_bf16) and not local_cached)) else f"{_emit_rad_sign_hoist(eff_rad_mask)}\n"
        strip_map_ir = (
            f"  %pps_ok = icmp ugt i32 %pps, 0\n  %pps_s = select i1 %pps_ok, i32 %pps, i32 1\n"
            f"  %s_id = udiv i32 %group, %pps_s\n  %pg_ins = urem i32 %group, %pps_s\n"
            f"  %s_id64 = zext i32 %s_id to i64\n  %pg_ins64 = zext i32 %pg_ins to i64\n  %bps64 = zext i32 %bps to i64\n"
            f"  %s_bbase = mul nuw i64 %s_id64, %bps64\n  %pg_bins = mul nuw i64 %pg_ins64, {bpp}\n"
            f"  %blk_pg_base = add nuw i64 %s_bbase, %pg_bins\n"
            f"  %s_blim = add nuw i64 %s_bbase, %bps64\n  %s_elim = shl nuw i64 %s_blim, 6\n"
            f"  %tot_el_r = zext i32 %tot_el to i64\n  %use_sl = icmp ult i64 %s_elim, %tot_el_r\n"
            f"  %tot_el64 = select i1 %use_sl, i64 %s_elim, i64 %tot_el_r\n"
        )
        pre_ir = f"{rad_hoist_ir}{cfg_ir}{spin_ir}  %pg64 = zext i32 %group to i64\n{strip_map_ir}{ptr_setup}"
        ir_fold, fold_threads = f"\n{to_sym_c} = internal addrspace(3) global i32 undef, align 4\n" + _emit_compressed_blk_kernel(fold_name, ", ".join(f_params), pre_ir, blk_body, bpp, "aw_ok", chain_ir), 256
    elif is_general_monoid and resolved_cir is not None and await_mode in (AwaitMode.REDUCE, AwaitMode.REDUCE_RX_ONLY):
        sp_kick, ir_kick = _emit_stage_kick_ir(kick_name, sharded_tx=sharded_tx, sync_contract=sync_contract)
        f_args, f_params = _emit_fold_abi_signature("float", local_cached=local_cached, multi_peer=multi_peer, chain_pub=chain_pub, wait_local_done=wait_local_done)
        ir_fold = _emit_monoid_combine_aot_ir(
            fold_name, f_params, resolved_cir,
            carrier_vec_len=int(carrier_vec_len), multi_peer=multi_peer, local_cached=local_cached,
            chain_pub=chain_pub, wait_local_done=wait_local_done, sync_contract=sync_contract,
            mat_k=int(mat_k),
        )
        fold_threads = 32
    else:
        sp_kick, ir_kick = _emit_stage_kick_ir(kick_name, sharded_tx=sharded_tx, sync_contract=sync_contract)
        f_args, f_params = _emit_fold_abi_signature(out_ty, local_cached=local_cached, multi_peer=multi_peer, chain_pub=chain_pub, wait_local_done=wait_local_done, fuse_residual=eff_fuse_res, fuse_rmsnorm=eff_fuse_norm, has_res_out=eff_res_out)
        if eff_fuse_norm:
            ir_fold = _emit_fused_crossing_sum_norm_ir(
                fold_name, f_params, is_f32=is_f32, out_ty=out_ty, mk=mk, multi_peer=multi_peer,
                local_cached=local_cached, cols=int(rmsnorm_cols), eps=float(rmsnorm_eps),
                fuse_residual=eff_fuse_res, has_res_out=eff_res_out, wait_local_done=wait_local_done,
                col_strip_rows=eff_cs_rows,
            )
            fold_threads = 256
        elif await_mode in (AwaitMode.REDUCE, AwaitMode.REDUCE_RX_ONLY):
            is_rx_only = await_mode == AwaitMode.REDUCE_RX_ONLY
            n_el = 2 if is_f32 else 4
            lu_ir, lv = _emit_unpack_ir("%lw", "lv", is_f32)
            stores_ir = _emit_pack_store_ir(is_f32, out_ty, coherent_out=chain_pub, fuse_residual=eff_fuse_res, col_strip_rows=eff_cs_rows, col_strip_n=int(col_strip_n))
            if is_rx_only:
                if multi_peer:
                    va0_ir, rap0 = _emit_peer_va_ptr(None, "%lqwb", "i64", "rva0")
                    init_ld_ir = f"  %lqwb = shl nuw i64 %lqw, 3\n{va0_ir}  %lw = {_air_ld(64, rap0, True)}\n{lu_ir}\n"
                else:
                    init_ld_ir = f"  %lp = getelementptr inbounds i64, i64 addrspace(1)* %RX_DATA_0, i64 %lqw\n  %lw = {_air_ld(64, '%lp', True)}\n{lu_ir}\n"
            else:
                init_ld_ir = f"  %lp = getelementptr inbounds i64, i64 addrspace(1)* %LOCAL_IN, i64 %lqw\n  %lw = {_air_ld(64, '%lp', not local_cached)}\n{lu_ir}\n"
            if not multi_peer:
                if is_rx_only:
                    fold_body = "\n".join(f"  %pa{k} = fadd fast float {lv[k]}, 0.000000e+00" for k in range(n_el)) + "\n"
                else:
                    ru_ir, rv = _emit_unpack_ir("%rw_0", "rv0", is_f32)
                    comb = "\n".join(_emit_comb_ir(lv[k], rv[k], f"%pa{k}", mk) for k in range(n_el))
                    fold_body = f"  %rp_0 = getelementptr inbounds i64, i64 addrspace(1)* %RX_DATA_0, i64 %lqw\n  %rw_0 = {_air_ld(64, '%rp_0', True)}\n{ru_ir}\n{comb}\n"
            else:
                ru_ir, rv = _emit_unpack_ir("%rw", "rv", is_f32)
                va_ir, rap = _emit_peer_va_ptr("%fp", "%lqwb", "i64", "rva")
                fp_start = 1 if is_rx_only else 0
                lqwb_def = "" if is_rx_only else "  %lqwb = shl nuw i64 %lqw, 3\n"
                phis = "\n".join(f"  %pa{k} = phi float [ {lv[k]}, %fl_b ], [ %cb{k}, %pf_l ]" for k in range(n_el))
                comb = "\n".join(_emit_comb_ir(f"%pa{k}", rv[k], f"%cb{k}", mk) for k in range(n_el))
                fold_body = f"{lqwb_def}  br label %pf_h\npf_h:\n  %fp = phi i32 [ {fp_start}, %fl_b ], [ %fp_n, %pf_l ]\n{phis}\n  %fp_ok = icmp ult i32 %fp, %n_peers\n  br i1 %fp_ok, label %pf_b, label %pf_x\npf_b:\n{va_ir}  %rw = {_air_ld(64, rap, True)}\n{ru_ir}\n{comb}\n  br label %pf_l\npf_l:\n  %fp_n = add nuw i32 %fp, 1\n  br label %pf_h\npf_x:\n"
            cfg_fields_u = ((2, "tot_el"), (3, "n_peers"), (4, "spp"), (5, "sh_pg"), (8, "pps"), (11, "n_st")) + (((10, "loc_gen"),) if wait_local_done else ())
            cs_pre = (
                f"  %cs_gt1 = icmp ugt i32 %n_st, 1\n  %cs_d = select i1 %cs_gt1, i32 %n_st, i32 1\n"
                f"  %cs_w = udiv i32 {int(col_strip_n)}, %cs_d\n  %cs_w64 = zext i32 %cs_w to i64\n"
                f"  %cs_sp_el = mul nuw i64 %cs_w64, {int(eff_cs_rows)}\n"
                if eff_cs_rows > 1 else ""
            )
            to_sym_u = f"@{fold_name}_aw_to"
            ir_fold = (
                f"\n{to_sym_u} = internal addrspace(3) global i32 undef, align 4\n"
                f"\ndefine void @{fold_name}({', '.join(f_params)}) local_unnamed_addr #0 {{\nentry:\n"
                f"{_emit_cfg_epoch_ir(cfg_fields_u)}{_emit_trailer_spin_ir(mode='all_peers', bounded=True, wait_local_done=wait_local_done, timeout_flag_sym=to_sym_u)}"
                f"{cs_pre}  %fpg64 = zext i32 %group to i64\n  %fpg_qw = shl nuw i64 %fpg64, 9\n  %tel64 = zext i32 %tot_el to i64\n  br label %fl_h\n"
                "fl_h:\n  %it = phi i32 [ 0, %aw_ok ], [ %it_n, %fl_l ]\n  %it_ok = icmp ult i32 %it, 16\n  br i1 %it_ok, label %fl_b, label %fl_x\n"
                f"fl_b:\n  %fi5 = shl nuw i32 %it, 5\n  %fqin = or i32 %fi5, %tid\n  %fq64 = zext i32 %fqin to i64\n  %lqw = add nuw i64 %fpg_qw, %fq64\n{init_ld_ir}{fold_body}  %eb = shl nuw i64 %lqw, {1 if is_f32 else 2}\n{stores_ir}\n  br label %fl_l\nfl_l:\n  %it_n = add nuw i32 %it, 1\n  br label %fl_h\nfl_x:\n{chain_ir}  ret void\n}}\n"
            )
            fold_threads = 32
        elif await_mode == AwaitMode.GATHER:
            to_sym_g = f"@{fold_name}_aw_to"
            ir_fold = (
                f"\n{to_sym_g} = internal addrspace(3) global i32 undef, align 4\n"
                f"\ndefine void @{fold_name}({', '.join(f_params)}) local_unnamed_addr #0 {{\nentry:\n{_emit_cfg_epoch_ir(((4, 'spp'), (5, 'sh_pg'), (6, 'tot_b'), (7, 'self_r')))}"
                "  %g4 = shl nuw i32 %group, 2\n  %ge0 = add nuw i32 %g4, 16\n  %ge1 = add nuw i32 %ge0, 1\n  %ge2 = add nuw i32 %ge0, 2\n  %ge3 = add nuw i32 %ge0, 3\n"
                "  %ge0_64 = zext i32 %ge0 to i64\n  %ge1_64 = zext i32 %ge1 to i64\n  %ge2_64 = zext i32 %ge2 to i64\n  %ge3_64 = zext i32 %ge3 to i64\n"
                "  %srp = getelementptr inbounds i32, i32 addrspace(1)* %CFG, i64 %ge0_64\n  %p_idx = load i32, i32 addrspace(1)* %srp, align 4\n"
                "  %pip = getelementptr inbounds i32, i32 addrspace(1)* %CFG, i64 %ge1_64\n  %pg_in = load i32, i32 addrspace(1)* %pip, align 4\n"
                "  %bop = getelementptr inbounds i32, i32 addrspace(1)* %CFG, i64 %ge2_64\n  %rank_boff = load i32, i32 addrspace(1)* %bop, align 4\n"
                "  %blp = getelementptr inbounds i32, i32 addrspace(1)* %CFG, i64 %ge3_64\n  %rank_blen = load i32, i32 addrspace(1)* %blp, align 4\n"
                "  %is_self = icmp eq i32 %p_idx, -1\n"
                f"{_emit_trailer_spin_ir(mode='gather_peer', bounded=True, timeout_flag_sym=to_sym_g)}  %bo_bl = or i32 %rank_boff, %rank_blen\n  %sh_m8 = and i32 %bo_bl, 7\n  %use_64 = icmp eq i32 %sh_m8, 0\n  %pgi64_c = zext i32 %pg_in to i64\n  br i1 %use_64, label %cp64_init, label %cp16_init\n"
                f"{_emit_dual_width_copy_ir(out_ty=out_ty, is_gather=True, is_rx=False, local_cached=local_cached, multi_peer=multi_peer, chain_pub=chain_pub)}done_all:\n{chain_ir}  ret void\n}}\n"
            )
            fold_threads = 32
        else:
            is_rx = await_mode == AwaitMode.COPY_RX
            to_sym_r = f"@{fold_name}_aw_to"
            to_decl_r = f"\n{to_sym_r} = internal addrspace(3) global i32 undef, align 4\n" if is_rx else ""
            aw_sec = _emit_trailer_spin_ir(mode="single_rx", bounded=True, timeout_flag_sym=to_sym_r) if is_rx else "  br label %aw_sync\naw_sync:\n"
            ir_fold = (
                f"{to_decl_r}\ndefine void @{fold_name}({', '.join(f_params)}) local_unnamed_addr #0 {{\nentry:\n{_emit_cfg_epoch_ir(((6, 'tot_b'),))}{aw_sec}"
                "  %bm8 = and i32 %tot_b, 7\n  %use_64 = icmp eq i32 %bm8, 0\n  %fpg64 = zext i32 %group to i64\n  br i1 %use_64, label %cp64_init, label %cp16_init\n"
                f"{_emit_dual_width_copy_ir(out_ty=out_ty, is_gather=False, is_rx=is_rx, local_cached=local_cached, multi_peer=multi_peer, chain_pub=chain_pub)}done_all:\n{chain_ir}  ret void\n}}\n"
            )
            fold_threads = 32

    mb = AirModuleBuilder(cap, module_name=f"mesh0_aot_{tag}")
    mb._register(sp_kick, ir_kick)
    mb._register(AirKernelSpec(fold_name, "air_dyn", fold_threads, tuple(f_args)), ir_fold)
    return compile_air_metallib(mb.build_ir(), cap), (kick_name, fold_name)


def build_transfer_bindings(
    session: Mesh0AotSession, crossing: DirectRingCrossing, *, in_buf: Any, in_off: int, out_buf: Any,
    out_off: int, local_cached: bool, chain_pub: bool, local_in_buf: Any = None, local_in_off: int | None = None,
    out_scale_buf: Any = None, out_scale_off: int = 0, wait_local_done: bool = False,
    res_in_buf: Any = None, res_in_off: int = 0, norm_gamma_buf: Any = None, norm_gamma_off: int = 0,
    res_out_buf: Any = None, res_out_off: int = 0,
) -> tuple[tuple[tuple[tuple[int, Any, int], ...], ...], tuple[tuple[tuple[int, Any, int], ...], ...]]:
    """Build per-generation `(kick_gen, fold_gen)` buffer-binding tables for the singular AOT primitive."""
    is_sharded = crossing.collective_kind in (CollectiveAlgebra.REDUCESCATTER, CollectiveAlgebra.ALL_TO_ALL)
    loc_b = in_buf if local_in_buf is None else local_in_buf
    rank_off = (
        int(crossing.rank_byte_offsets[session.rank])
        if (is_sharded and session.rank < len(crossing.rank_byte_offsets))
        else (session.rank * crossing.shard_bytes if is_sharded else 0)
    )
    loc_o = (in_off + rank_off) if local_in_off is None else int(local_in_off)
    loc_tx_off = (
        int(crossing.rank_page_offsets[session.rank]) * _MESH_PAGE_BYTES
        if (is_sharded and session.rank < len(crossing.rank_page_offsets))
        else ((session.rank * crossing.pages_per_frame * _MESH_PAGE_BYTES) if is_sharded else 0)
    )
    use_in_direct = (local_cached or (not crossing.has_tx)) and (loc_o % (2 if is_compressed_wire_codec(crossing.wire_codec) else 8) == 0)

    kick_list, fold_list = [], []
    for g in range(session.gen_slots):
        kb = [(0, in_buf, in_off), (1, crossing.tx_bufs[g], 0), (2, session.gpu_ring_buf, session.gpu_ring_bias), (3, crossing.pub_done_bufs[g], 0), (4, crossing.pub_cfg_bufs[g], 0)]
        if crossing.sharded_tx:
            kb.append((5, crossing.await_cfg_bufs[g], 0))
        kick_list.append(tuple(kb))
        rx_buf = crossing.rx_peer_va_bufs[g] if crossing.n_peers >= 2 else (crossing.rx_bufs[g][0] if crossing.n_peers == 1 else crossing.tx_bufs[g])
        fb = [
            (0, crossing.rx_trailer_bufs[g], 0),
            (1, loc_b, loc_o) if use_in_direct else (1, crossing.tx_bufs[g], loc_tx_off),
            (2, out_buf, out_off), (3, crossing.page_slot_buf, 0), (4, crossing.await_cfg_bufs[g], 0), (5, rx_buf, 0),
        ]
        if chain_pub:
            fb.extend(((6, session.gpu_ring_buf, session.gpu_ring_bias), (7, crossing.pub_done_bufs[g], 0), (8, crossing.pub_cfg_bufs[g], 0)))
        if out_scale_buf is not None:
            fb.append((len(fb), out_scale_buf, int(out_scale_off)))
        if wait_local_done:
            fb.append((len(fb), crossing.pub_done_bufs[g], 0))
        if res_in_buf is not None:
            fb.append((len(fb), res_in_buf, int(res_in_off)))
        if norm_gamma_buf is not None:
            fb.append((len(fb), norm_gamma_buf, int(norm_gamma_off)))
            if res_out_buf is not None:
                fb.append((len(fb), res_out_buf, int(res_out_off)))
        fold_list.append(tuple(fb))
    return tuple(kick_list), tuple(fold_list)



@dataclass(frozen=True)
class MetalCollectiveStage:
    pso: Any
    grid: tuple[int, int, int]
    tg: tuple[int, int, int]
    gen_bindings: Sequence[Sequence[tuple[int, Any, int]]] | Mapping[int, Sequence[tuple[int, Any, int]]]
    barrier_before: bool


class NativeMetalCollectiveExecutor:
    """Replay finalized session stages on Metal. Close the executor before its session."""

    def __init__(
        self, dev: Any, session: Mesh0AotSession, stage_ops: Sequence[MetalCollectiveStage | Mapping[str, Any]],
        *, requested_transport: TransportKind = TransportKind.PERSISTENT_ICB, batch_window_steps: int = 256,
    ) -> None:
        from .metal_solved_exec import _load_metal_graph_exec_lib, _set_native_icb_controls

        req = METAL_TRANSPORT_OPCODE[TransportKind(requested_transport)]
        stages = tuple(MetalCollectiveStage(**op) if isinstance(op, Mapping) else op for op in stage_ops)
        if not stages:
            raise ValueError("NativeMetalCollectiveExecutor requires at least one stage")
        self._session = session
        self._device = dev
        self._stages = stages
        self._lock = Lock()
        self._lib = lib = _load_metal_graph_exec_lib()
        self._graph = graph = lib.mesh_metal_graph_create(
            dev.device_handle, dev.queue_handle, session.gen_slots, 1, None, None, None,
        )
        if not graph:
            raise RuntimeError("Failed to create a native Metal collective graph")
        try:
            if req == 0 and lib.mesh_metal_graph_available(dev.device_handle) >= 4:
                if any(not lib.mesh_metal_pipeline_supports_icb(stage.pso.handle) for stage in stages):
                    raise ValueError("Persistent ICB stages require ICB-capable Metal pipelines")
                _set_native_icb_controls(lib, graph, dev)
            for resources in (dev.mesh0_extent_resources, session.rx_resident_resources):
                if resources is not None:
                    handles, count = resources
                    for i in range(count):
                        if lib.mesh_metal_graph_add_resident(graph, handles[i]) != 0:
                            raise RuntimeError("Failed to register a native Metal collective resource")
            session._register_native_ring_patches(lib, graph)
            for stage in stages:
                self._add_stage(stage)
            rc = lib.mesh_metal_graph_finalize_with_plan(graph, req, batch_window_steps)
            if rc != 0:
                raise RuntimeError(f"Native Metal collective finalization failed (rc={rc})")
            self.active_transport = METAL_TRANSPORT_KIND[lib.mesh_metal_graph_active_transport(graph)]
            self.timing_source = (
                "gpu_counters" if lib.mesh_metal_graph_uses_gpu_counters(graph)
                else "coherent_markers" if self.active_transport == TransportKind.PERSISTENT_ICB else "command_buffer"
            )
        except BaseException:
            self.close()
            raise

    def _add_stage(self, stage: MetalCollectiveStage) -> None:
        by_gen = tuple(stage.gen_bindings[g] for g in range(self._session.gen_slots))
        count = len(by_gen[0])
        if any(len(bindings) != count for bindings in by_gen):
            raise ValueError("Metal collective binding counts must agree across generations")
        bindings = tuple(binding for generation in by_gen for binding in generation)
        n = len(bindings)
        handles = (_vp * n)(*(buf.handle for _, buf, _ in bindings))
        offsets = (_u64 * n)(*(buf.base_offset + off for _, buf, off in bindings))
        indices = (_u32 * n)(*(idx for idx, _, _ in bindings))
        if self._lib.mesh_metal_graph_add_dispatch_step(
            self._graph, 0, int(stage.barrier_before), stage.pso.handle, *stage.grid, *stage.tg,
            0, None, 0, count, handles, offsets, indices, 0, None, None, None,
        ) < 0:
            raise RuntimeError("Failed to add a native Metal collective stage")

    def run_step(self, step_gen: int) -> dict[str, float | str]:
        return self.run_steps(step_gen, 1)[0]

    def run_steps(self, start_step_gen: int, n_steps: int) -> list[dict[str, float | str]]:
        """Run consecutive generations synchronously in one native call."""
        from .metal_solved_exec import _MetalStepTiming

        if start_step_gen < 0 or n_steps < 0 or start_step_gen + n_steps > 1 << 64:
            raise ValueError("Invalid Metal collective generation range")
        timings = (_MetalStepTiming * n_steps)()
        with self._lock:
            if not self._graph:
                raise RuntimeError("Native Metal collective executor is closed")
            rc = self._lib.mesh_metal_graph_run_collective_steps(self._graph, start_step_gen, n_steps, timings)
        if rc != 0:
            raise RuntimeError(f"Native Metal collective execution failed (rc={rc})")
        return [timing.as_dict(self.active_transport) for timing in timings]

    def close(self) -> None:
        with self._lock:
            if self._graph:
                if self._lib.mesh_metal_graph_drain(self._graph) != 0:
                    raise RuntimeError("Timed out draining the native Metal collective")
                self._lib.mesh_metal_graph_destroy(self._graph)
                self._graph = 0
                self._stages = ()
                self._session = self._device = None

    def __del__(self) -> None:
        if getattr(self, "_graph", 0):
            self.close()

__all__ = [
    "DirectRingCrossing", "LiveMeshDmaCaps", "Mesh0AotSession", "MetalCollectiveStage", "NativeMetalCollectiveExecutor",
    "WIRE_CODEC_PAGE_SPEC", "_emit_pub_had_flush_ir", "build_transfer_bindings",
    "compile_mesh0_aot_collective_metallib", "compute_metal_group_expected_counts",
    "emit_scalar_expr_air", "pack_pub_cfg_words", "wire_codec_pages_for_elems",
]
