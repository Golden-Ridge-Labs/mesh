# SPDX-License-Identifier: Apache-2.0
"""Single-Dispatch Compositional Persistent Apple AIR Mega-Kernel Compiler.

Zero op- or codec-specific IR duplication: lifts the exact AIR functions emitted by
``emit_nax_composed_gemm`` and ``tile_air_lowering`` into ``internal alwaysinline``
helpers with hoisted dynamic allocas and aliased TG-SRAM, composed inside one
cooperative persistent grid loop with grid barriers and SLC input/output rings.
"""

from __future__ import annotations

from .physical_types import MegaBindingRole, MegaBinding, DispatchKind, DomainBindingRecipe, DomainSplitMode, MappingKind

from .codec_types import KernelExecutionMode

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import re
from typing import Any

from .air_emitter import (
    AirKernelSpec,
    AirModuleBuilder,
    _format_air_sig,
    compile_air_metallib,
)
from .algebra import ContractOp, PointwiseOp, RowFoldOp
from .fabric_flow_ir import PersistentKernelPlan
from .hardware_model import AirCapability, NodeArch, TGPlacementLaw, air_capability_for_node
from .tile_monoid_ir import LoweringISA, TileMonoidProgram, resolve_canonical_epilogue, is_megakernel_eligible

MEGA_CTRL_BYTES = 16384
MEGA_RING_SLOTS = 64
MEGA_IDLE_SPINS = 200_000
MEGA_BARRIER_MAX_SPINS = 12_000_000
MEGA_CTRL_HB_IDX = 384
MEGA_CTRL_ABORT_IDX = 416
PTR_TAB_SLOT_BASE = 1000

_ELEM_BYTES: dict[str, int] = {
    "i8": 1, "i16": 2, "half": 2, "bfloat": 2, "i32": 4, "float": 4, "i64": 8, "double": 8,
}
_TG_GLOBAL_RE = re.compile(
    r"^@([A-Za-z0-9_.$]+)\s*=\s*internal\s+(?:unnamed_addr\s+)?addrspace\(3\)\s+global\s+\[(\d+)\s+x\s+([a-z0-9]+)\]\s+undef,\s*align\s+(\d+)\s*$",
    re.MULTILINE,
)
_INTERNAL_GLOBAL_RE = re.compile(r"^@([A-Za-z0-9_.$]+)\s*=\s*internal\b", re.MULTILINE)
_INTERNAL_FN_RE = re.compile(r"^define\s+internal\s+[^@\n]*@([A-Za-z0-9_.$]+)\(", re.MULTILINE)
_DEF_RE = re.compile(
    r"^define\s+void\s+@([A-Za-z0-9_.$]+)\((.+)\)\s*(?:local_unnamed_addr\s*)?#(\d+)\s*\{",
    re.MULTILINE,
)
_SZ_CALL_RE = re.compile(r"^\s*(%[A-Za-z0-9_.]+)\s*=\s*tail\s+call\s+i64\s+(@[A-Za-z0-9_.$]+)\(\)\s*#(?:9|11)\s*$", re.MULTILINE)
_DYN_ALLOCA_RE = re.compile(r"^\s*(%[A-Za-z0-9_.]+)\s*=\s*alloca\s+i8,\s*i64\s+(%[A-Za-z0-9_.]+),\s*align\s+(\d+)\s*$", re.MULTILINE)


def _proven_ptr_align(base_off: int, extra_off: int = 0) -> int:
    off = int(base_off) + int(extra_off)
    if off <= 0:
        return 256
    return min(256, off & -off)


def _intervals_overlap(a: Sequence[tuple[int, int, int]], b: Sequence[tuple[int, int, int]]) -> bool:
    for h1, s1, e1 in a:
        for h2, s2, e2 in b:
            if h1 == h2 and s1 < e2 and s2 < e1:
                return True
    return False


_UNKNOWN_PROV = -1
_PTR_GEP_RE = re.compile(r"^\s*(%[A-Za-z0-9_.]+)\s*=\s*getelementptr\b[^,\n]*,\s*[^,\n]*addrspace\([12]\)\*\s+([^,\s]+)")
_PTR_CAST_RE = re.compile(
    r"^\s*(%[A-Za-z0-9_.]+)\s*=\s*(?:bitcast|addrspacecast)\s+[^,\n]*addrspace\([12]\)\*\s+([^\s]+)\s+to\s+[^,\n]*addrspace\([12]\)\*"
)
_PTR_SEL_RE = re.compile(
    r"^\s*(%[A-Za-z0-9_.]+)\s*=\s*select\s+i1\s+[^,]+,\s*[^,\n]*addrspace\([12]\)\*\s+([^,\s]+)\s*,\s*[^,\n]*addrspace\([12]\)\*\s+([^,\s]+)\s*$"
)
_PTR_PHI_RE = re.compile(r"^\s*(%[A-Za-z0-9_.]+)\s*=\s*phi\s+[^\[\n]*addrspace\([12]\)\*(.+)$")
_GLOBAL_LD_RE = re.compile(
    r"^(\s*%[A-Za-z0-9_.]+)\s*=\s*load\s+([^,\n]+),\s*[^,\n]+addrspace\(([12])\)\*\s+(%[A-Za-z0-9_.]+),\s*align\s+(\d+)\s*$"
)
_GLOBAL_ST_RE = re.compile(
    r"^(\s*store\s+[^,\n]+,\s*[^,\n]+addrspace\(1\)\*\s+(%[A-Za-z0-9_.]+),\s*align\s+\d+)\s*$"
)


def _annotate_helper_alias_scopes(
    body_ir: str,
    buf_param_names: Sequence[str],
    disjoint_pairs: frozenset[tuple[int, int]],
    imm_indices: frozenset[int],
    alloc_md: Any,
    domain_name: str,
) -> str:
    if not buf_param_names or (not disjoint_pairs and not imm_indices):
        return body_ir
    prov: dict[str, set[int]] = {pn: {idx} for idx, pn in enumerate(buf_param_names)}
    lines = body_ir.splitlines()
    edges_def: list[tuple[str, tuple[str, ...]]] = []
    for ln in lines:
        m_g = _PTR_GEP_RE.match(ln)
        if m_g:
            dst, src = m_g.group(1), m_g.group(2)
            prov.setdefault(dst, set())
            edges_def.append((dst, (src,)))
            continue
        m_c = _PTR_CAST_RE.match(ln)
        if m_c:
            dst, src = m_c.group(1), m_c.group(2)
            prov.setdefault(dst, set())
            edges_def.append((dst, (src,)))
            continue
        m_s = _PTR_SEL_RE.match(ln)
        if m_s:
            dst, v1, v2 = m_s.group(1), m_s.group(2), m_s.group(3)
            prov.setdefault(dst, set())
            edges_def.append((dst, (v1, v2)))
            continue
        m_p = _PTR_PHI_RE.match(ln)
        if m_p:
            dst, rhs = m_p.group(1), m_p.group(2)
            inc = tuple(tok.strip() for tok in re.findall(r"\[\s*([^,\]]+?)\s*,", rhs))
            prov.setdefault(dst, set())
            edges_def.append((dst, inc if inc else ("__unknown__",)))
            continue
    while True:
        changed = False
        for dst, ops in edges_def:
            cur = prov[dst]
            before = len(cur)
            for op in ops:
                if op in prov:
                    cur.update(prov[op])
                else:
                    cur.add(_UNKNOWN_PROV)
            if len(cur) != before:
                changed = True
        if not changed:
            break

    n_args = len(buf_param_names)
    noalias_peers: dict[int, list[int]] = {
        i: [j for j in range(n_args) if j != i and ((i, j) in disjoint_pairs or (j, i) in disjoint_pairs)]
        for i in range(n_args)
    }
    active_args = [i for i in range(n_args) if noalias_peers[i]]
    scope_id: dict[int, int] = {}
    scope_list_id: dict[int, int] = {}
    noalias_list_id: dict[int, int] = {}
    decl_lines: list[str] = []
    if active_args:
        dom_id = alloc_md(f'distinct !{{!{{self}}, !"{domain_name}"}}')
        for i in active_args:
            sid = alloc_md(f'distinct !{{!{{self}}, !{dom_id}, !"arg{i}"}}')
            scope_id[i] = sid
            lid = alloc_md(f"!{{!{sid}}}")
            scope_list_id[i] = lid
            decl_lines.append(f"  call void @llvm.experimental.noalias.scope.decl(metadata !{lid})")
        for i in active_args:
            peer_sids = [f"!{scope_id[j]}" for j in noalias_peers[i] if j in scope_id]
            if peer_sids:
                noalias_list_id[i] = alloc_md(f"!{{{', '.join(peer_sids)}}}")

    out_lines: list[str] = []
    inserted_decls = False
    for ln in lines:
        if (not inserted_decls) and decl_lines and ln.strip() == "entry:":
            out_lines.append(ln)
            out_lines.extend(decl_lines)
            inserted_decls = True
            continue
        m_ld = _GLOBAL_LD_RE.match(ln)
        if m_ld:
            ptr = m_ld.group(4)
            roots_p = prov.get(ptr)
            if roots_p and len(roots_p) == 1:
                idx = next(iter(roots_p))
                if idx >= 0:
                    sfx = ""
                    if idx in imm_indices:
                        sfx += ", !invariant.load !10"
                    if idx in scope_list_id and idx in noalias_list_id:
                        sfx += f", !alias.scope !{scope_list_id[idx]}, !noalias !{noalias_list_id[idx]}"
                    if sfx:
                        out_lines.append(ln + sfx)
                        continue
        m_st = _GLOBAL_ST_RE.match(ln)
        if m_st:
            ptr = m_st.group(2)
            roots_p = prov.get(ptr)
            if roots_p and len(roots_p) == 1:
                idx = next(iter(roots_p))
                if idx >= 0 and idx in scope_list_id and idx in noalias_list_id:
                    out_lines.append(f"{ln}, !alias.scope !{scope_list_id[idx]}, !noalias !{noalias_list_id[idx]}")
                    continue
        out_lines.append(ln)
    return "\n".join(out_lines) + "\n"


@dataclass(frozen=True)
class MegakernelArtifact:
    kernel_name: str
    metallib_bytes: bytes
    grid_tgs: int
    threads_per_tg: int
    num_ops: int
    bindings: tuple[MegaBinding, ...]
    l2_mirror_edges: tuple[tuple[str, int], ...]
    in_slot_offsets: tuple[tuple[str, int, int], ...]
    in_slot_stride: int
    out_slot_offsets: tuple[tuple[str, int, int], ...]
    out_slot_stride: int
    bound_bufs: tuple[tuple[int, Any, int], ...] = ()
    const_slab_bytes: bytes = b""
    const_slab_slot: int = -1
    has_gen_slot_bufs: bool = False
    domain_replica_edges: tuple[tuple[str, int, int], ...] = ()
    domain_dispatches: tuple[tuple[str, int, int, bool], ...] = ()
    domain_binding_recipe: DomainBindingRecipe = DomainBindingRecipe.NONE


def _align16(n: int) -> int:
    return (int(n) + 15) & ~15


def _emit_domain_index_ir(
    pl: TGPlacementLaw, n_doms: int, dom_tgs: int, wg_size: int, *, simd_width: int,
    grid_tgs: int = 1, dom_sm_sym: str = "", dom_counts: Sequence[int] = (),
    range_mds: tuple[int, int, int] = (0, 0, 0),
) -> str:
    """Resolve ``(%dom_id, %dom_id64, %local_tg, %dom_tgs, %dom_threads, %dom_tid)`` from ``TGPlacementLaw``."""
    d_cnt = max(1, int(n_doms))
    act_pairs = [(d, int(c)) for d, c in enumerate(dom_counts) if int(c) > 0]
    if len(act_pairs) != d_cnt:
        act_pairs = [(d, int(dom_tgs)) for d in range(d_cnt)]
    total_doms = max(d_cnt, len(dom_counts))
    phys_to_dense = {d: idx for idx, (d, _) in enumerate(act_pairs)}
    if d_cnt <= 1 or pl.mapping_kind == MappingKind.UNIFORM:
        return (
            "  %dom_id = add i32 0, 0\n"
            "  %dom_id64 = zext i32 %dom_id to i64\n"
            "  %local_tg = add i32 %tg_id, 0\n"
            f"  %dom_tgs = add i32 {int(dom_tgs)}, 0\n"
            f"  %dom_threads = add i32 {int(dom_tgs) * int(wg_size)}, 0\n"
            "  %dom_tid = add i32 %gid, 0\n"
        )
    if pl.mapping_kind == MappingKind.HARDWARE_PROBE and d_cnt == 2 and (wg_size == simd_width or dom_sm_sym):
        use_shfl_bcast = (int(wg_size) == simd_width)
        dsm_geps = "" if use_shfl_bcast else (
            f"  %p_dsm0 = getelementptr inbounds [3 x i32], [3 x i32] addrspace(3)* {dom_sm_sym}, i64 0, i64 0\n"
            f"  %p_dsm1 = getelementptr inbounds [3 x i32], [3 x i32] addrspace(3)* {dom_sm_sym}, i64 0, i64 1\n"
            f"  %p_dsm2 = getelementptr inbounds [3 x i32], [3 x i32] addrspace(3)* {dom_sm_sym}, i64 0, i64 2\n"
        )
        abort_dsm = "" if use_shfl_bcast else (
            f"  store i32 0, i32 addrspace(3)* %p_dsm0, align 4\n"
            f"  store i32 0, i32 addrspace(3)* %p_dsm1, align 4\n"
            f"  store i32 1, i32 addrspace(3)* %p_dsm2, align 4\n"
        )
        fin2_dsm = "" if use_shfl_bcast else (
            f"  store i32 %dp_d, i32 addrspace(3)* %p_dsm0, align 4\n"
            f"  store i32 %dp_lt, i32 addrspace(3)* %p_dsm1, align 4\n"
            f"  store i32 %dp_dt, i32 addrspace(3)* %p_dsm2, align 4\n"
        )
        join_ir = (
            f"dp_join:\n"
            f"  %dp_d_m = phi i32 [ 0, %dp_entry ], [ 0, %dp_abort ], [ %dp_d, %dp_fin2 ]\n"
            f"  %dp_lt_m = phi i32 [ 0, %dp_entry ], [ 0, %dp_abort ], [ %dp_lt, %dp_fin2 ]\n"
            f"  %dp_dt_m = phi i32 [ 1, %dp_entry ], [ 1, %dp_abort ], [ %dp_dt, %dp_fin2 ]\n"
            f"  %dom_id = call i32 @air.simd_shuffle.i32(i32 %dp_d_m, i16 0) #15\n"
            f"  %local_tg = call i32 @air.simd_shuffle.i32(i32 %dp_lt_m, i16 0) #15\n"
            f"  %dom_tgs = call i32 @air.simd_shuffle.i32(i32 %dp_dt_m, i16 0) #15\n"
            f"  %__dp_dt_lo = icmp uge i32 %dom_tgs, 1\n  call void @llvm.assume(i1 %__dp_dt_lo)\n"
            f"  %__dp_dt_hi = icmp ule i32 %dom_tgs, {max(1, int(grid_tgs))}\n  call void @llvm.assume(i1 %__dp_dt_hi)\n"
            if use_shfl_bcast else
            f"dp_join:\n"
            f"  call void @air.wg.barrier(i32 3, i32 1) #15\n"
            f"  %dom_id = load i32, i32 addrspace(3)* %p_dsm0, align 4{f', !range !{range_mds[0]}' if range_mds[0] else ''}\n"
            f"  %local_tg = load i32, i32 addrspace(3)* %p_dsm1, align 4{f', !range !{range_mds[1]}' if range_mds[1] else ''}\n"
            f"  %dom_tgs = load i32, i32 addrspace(3)* %p_dsm2, align 4{f', !range !{range_mds[2]}' if range_mds[2] else ''}\n"
        )
        return (
            f"  %p_prb = getelementptr inbounds i32, i32 addrspace(1)* %CTRL, i64 3072\n"
            f"  %p_pbc1 = getelementptr inbounds i32, i32 addrspace(1)* %CTRL, i64 3104\n"
            f"  %p_pbs1 = getelementptr inbounds i32, i32 addrspace(1)* %CTRL, i64 3136\n"
            f"  %p_pbc2 = getelementptr inbounds i32, i32 addrspace(1)* %CTRL, i64 3168\n"
            f"  %p_pbs2 = getelementptr inbounds i32, i32 addrspace(1)* %CTRL, i64 3200\n"
            f"  %p_dcnt0 = getelementptr inbounds i32, i32 addrspace(1)* %CTRL, i64 3232\n"
            f"  %p_dcnt1 = getelementptr inbounds i32, i32 addrspace(1)* %CTRL, i64 3264\n"
            f"{dsm_geps}"
            f"  br label %dp_entry\ndp_entry:\n"
            f"  br i1 %is_t0, label %dp_t0, label %dp_join\n"
            f"dp_t0:\n"
            f"  br i1 %is_ltg, label %dp_w, label %dp_b1\n"
            f"dp_w:\n"
            f"  store volatile i32 222, i32 addrspace(1)* %p_prb, align 4\n"
            f"  br label %dp_b1\n"
            f"dp_b1:\n"
            f"  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9\n"
            f"  %dp_o1 = call i32 @air.atomic.global.add.u.i32(i32 addrspace(1)* nocapture %p_pbc1, i32 1, i32 0, i32 3, i1 true) #9\n"
            f"  %dp_l1 = icmp eq i32 %dp_o1, {grid_tgs - 1}\n"
            f"  br i1 %dp_l1, label %dp_r1, label %dp_s1\n"
            f"dp_r1:\n"
            f"  call void @air.atomic.global.store.i32(i32 addrspace(1)* nocapture %p_pbc1, i32 0, i32 0, i32 3, i1 true) #9\n"
            f"  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9\n"
            f"  call void @air.atomic.global.store.i32(i32 addrspace(1)* nocapture %p_pbs1, i32 1, i32 0, i32 3, i1 true) #9\n"
            f"  br label %dp_rd\n"
            f"dp_s1:\n"
            f"  %dp_sp1 = phi i32 [ 0, %dp_b1 ], [ %dp_sp1n, %dp_s1c ]\n"
            f"  %dp_v1 = call i32 @air.atomic.global.load.i32(i32 addrspace(1)* nocapture %p_pbs1, i32 0, i32 3, i1 true) #9\n"
            f"  %dp_ok1 = icmp eq i32 %dp_v1, 1\n"
            f"  br i1 %dp_ok1, label %dp_rd, label %dp_s1c\n"
            f"dp_s1c:\n"
            f"  %dp_sp1n = add nuw i32 %dp_sp1, 1\n"
            f"  %dp_to1 = icmp uge i32 %dp_sp1n, {MEGA_BARRIER_MAX_SPINS}\n"
            f"  br i1 %dp_to1, label %dp_abort, label %dp_s1, !llvm.loop !97\n"
            f"dp_rd:\n"
            f"  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9\n"
            f"  %dp_pv = load volatile i32, i32 addrspace(1)* %p_prb, align 4\n"
            f"  %dp_is0 = icmp eq i32 %dp_pv, 222\n"
            f"  %dp_d = select i1 %dp_is0, i32 0, i32 1\n"
            f"  %dp_cp = select i1 %dp_is0, i32 addrspace(1)* %p_dcnt0, i32 addrspace(1)* %p_dcnt1\n"
            f"  %dp_lt = call i32 @air.atomic.global.add.u.i32(i32 addrspace(1)* nocapture %dp_cp, i32 1, i32 0, i32 3, i1 true) #9\n"
            f"  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9\n"
            f"  %dp_o2 = call i32 @air.atomic.global.add.u.i32(i32 addrspace(1)* nocapture %p_pbc2, i32 1, i32 0, i32 3, i1 true) #9\n"
            f"  %dp_l2 = icmp eq i32 %dp_o2, {grid_tgs - 1}\n"
            f"  br i1 %dp_l2, label %dp_r2, label %dp_s2\n"
            f"dp_r2:\n"
            f"  call void @air.atomic.global.store.i32(i32 addrspace(1)* nocapture %p_pbc2, i32 0, i32 0, i32 3, i1 true) #9\n"
            f"  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9\n"
            f"  call void @air.atomic.global.store.i32(i32 addrspace(1)* nocapture %p_pbs2, i32 1, i32 0, i32 3, i1 true) #9\n"
            f"  br label %dp_fin\n"
            f"dp_s2:\n"
            f"  %dp_sp2 = phi i32 [ 0, %dp_rd ], [ %dp_sp2n, %dp_s2c ]\n"
            f"  %dp_v2 = call i32 @air.atomic.global.load.i32(i32 addrspace(1)* nocapture %p_pbs2, i32 0, i32 3, i1 true) #9\n"
            f"  %dp_ok2 = icmp eq i32 %dp_v2, 1\n"
            f"  br i1 %dp_ok2, label %dp_fin, label %dp_s2c\n"
            f"dp_s2c:\n"
            f"  %dp_sp2n = add nuw i32 %dp_sp2, 1\n"
            f"  %dp_to2 = icmp uge i32 %dp_sp2n, {MEGA_BARRIER_MAX_SPINS}\n"
            f"  br i1 %dp_to2, label %dp_abort, label %dp_s2, !llvm.loop !97\n"
            f"dp_abort:\n"
            f"{abort_dsm}"
            f"  call void @air.store.system_coherent.volatile.i32.p1i32(i32 1, i32 addrspace(1)* noundef align 4 %p_abort) #9\n"
            f"  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9\n"
            f"  br label %dp_join\n"
            f"dp_fin:\n"
            f"  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9\n"
            f"  br i1 %is_ltg, label %dp_clr, label %dp_fin2\n"
            f"dp_clr:\n"
            f"  store volatile i32 0, i32 addrspace(1)* %p_prb, align 4\n"
            f"  br label %dp_fin2\n"
            f"dp_fin2:\n"
            f"  %dp_dt0 = call i32 @air.atomic.global.load.i32(i32 addrspace(1)* nocapture %dp_cp, i32 0, i32 3, i1 true) #9\n"
            f"  %dp_dtok = icmp ugt i32 %dp_dt0, 0\n"
            f"  %dp_dt = select i1 %dp_dtok, i32 %dp_dt0, i32 1\n"
            f"{fin2_dsm}"
            f"  br label %dp_join\n"
            f"{join_ir}"
            f"  %dom_id64 = zext i32 %dom_id to i64\n"
            f"  %dom_threads = mul nuw i32 %dom_tgs, {wg_size}\n"
            f"  %__dp_dg = mul nuw i32 %local_tg, {wg_size}\n"
            f"  %dom_tid = add nuw i32 %__dp_dg, %tid\n"
        )
    lines: list[str] = []
    if pl.mapping_kind in (MappingKind.BLOCK_CYCLE, MappingKind.EXPLICIT_AFFINITY):
        b = 1 if pl.mapping_kind == MappingKind.EXPLICIT_AFFINITY else max(1, int(pl.block_tgs))
        cyc = pl.cycle if pl.cycle else tuple(range(total_doms))
        clen = len(cyc)
        ph = 0 if pl.mapping_kind == MappingKind.EXPLICIT_AFFINITY else (int(pl.phase_blocks) % clen)
        rot_dense = [phys_to_dense.get(int(cyc[(idx_r + ph) % clen]) % total_doms, 0) for idx_r in range(clen)]
        lines.append(f"  %__dp_blk = udiv i32 %tg_id, {b}\n")
        lines.append(f"  %__dp_inb = urem i32 %tg_id, {b}\n")
        lines.append(f"  %__dp_ci = urem i32 %__dp_blk, {clen}\n")
        if tuple(rot_dense) == tuple(range(clen)) and clen == d_cnt:
            lines.append("  %dom_id = add i32 %__dp_ci, 0\n")
            lines.append(f"  %__dp_cy = udiv i32 %__dp_blk, {clen}\n")
            lines.append(f"  %__dp_lt0 = mul nuw i32 %__dp_cy, {b}\n")
            lines.append("  %local_tg = add nuw i32 %__dp_lt0, %__dp_inb\n")
        else:
            cur_d = f"i32 {rot_dense[0]}"
            occ_per_dom = [sum(1 for cd in rot_dense if cd == dd) for dd in range(d_cnt)]
            pref_in_cyc: list[int] = []
            seen_c = [0] * d_cnt
            for cd in rot_dense:
                pref_in_cyc.append(seen_c[cd])
                seen_c[cd] += 1
            cur_p = f"i32 {pref_in_cyc[0]}"
            cur_m = f"i32 {occ_per_dom[rot_dense[0]]}"
            for idx_c in range(1, clen):
                cd = rot_dense[idx_c]
                lines.append(f"  %__dp_eq_{idx_c} = icmp eq i32 %__dp_ci, {idx_c}\n")
                lines.append(f"  %__dp_d_{idx_c} = select i1 %__dp_eq_{idx_c}, i32 {cd}, {cur_d}\n")
                lines.append(f"  %__dp_p_{idx_c} = select i1 %__dp_eq_{idx_c}, i32 {pref_in_cyc[idx_c]}, {cur_p}\n")
                lines.append(f"  %__dp_m_{idx_c} = select i1 %__dp_eq_{idx_c}, i32 {occ_per_dom[cd]}, {cur_m}\n")
                cur_d = f"i32 %__dp_d_{idx_c}"
                cur_p = f"i32 %__dp_p_{idx_c}"
                cur_m = f"i32 %__dp_m_{idx_c}"
            lines.append(f"  %dom_id = add {cur_d}, 0\n")
            lines.append(f"  %__dp_cy = udiv i32 %__dp_blk, {clen}\n")
            lines.append(f"  %__dp_cb = mul nuw {cur_m}, %__dp_cy\n")
            lines.append(f"  %__dp_bo = add nuw i32 %__dp_cb, {cur_p.split()[-1]}\n")
            lines.append(f"  %__dp_lt0 = mul nuw i32 %__dp_bo, {b}\n")
            lines.append("  %local_tg = add nuw i32 %__dp_lt0, %__dp_inb\n")
    elif pl.mapping_kind == MappingKind.CONTIGUOUS:
        if len({c for _, c in act_pairs}) == 1:
            lines.append(f"  %dom_id = udiv i32 %tg_id, {max(1, act_pairs[0][1])}\n")
            lines.append(f"  %local_tg = urem i32 %tg_id, {max(1, act_pairs[0][1])}\n")
        else:
            cur_d_c = "i32 0"
            cur_s_c = "i32 0"
            pref = act_pairs[0][1]
            for di_c in range(1, d_cnt):
                lines.append(f"  %__dp_ge_{di_c} = icmp uge i32 %tg_id, {pref}\n")
                lines.append(f"  %__dp_cd_{di_c} = select i1 %__dp_ge_{di_c}, i32 {di_c}, {cur_d_c}\n")
                lines.append(f"  %__dp_cs_{di_c} = select i1 %__dp_ge_{di_c}, i32 {pref}, {cur_s_c}\n")
                cur_d_c = f"i32 %__dp_cd_{di_c}"
                cur_s_c = f"i32 %__dp_cs_{di_c}"
                pref += act_pairs[di_c][1]
            lines.append(f"  %dom_id = add {cur_d_c}, 0\n")
            lines.append(f"  %local_tg = sub nuw i32 %tg_id, {cur_s_c.split()[-1]}\n")
    else:
        lines.append(f"  %dom_id = urem i32 %tg_id, {d_cnt}\n")
        lines.append(f"  %local_tg = udiv i32 %tg_id, {d_cnt}\n")
    lines.append("  %dom_id64 = zext i32 %dom_id to i64\n")
    if len({c for _, c in act_pairs}) == 1:
        eq_c = act_pairs[0][1]
        lines.append(f"  %dom_tgs = add i32 {eq_c}, 0\n")
        lines.append(f"  %dom_threads = add i32 {eq_c * int(wg_size)}, 0\n")
    else:
        cur_dt = f"i32 {act_pairs[0][1]}"
        for idx_dt in range(1, d_cnt):
            lines.append(f"  %__dt_eq_{idx_dt} = icmp eq i32 %dom_id, {idx_dt}\n")
            lines.append(f"  %__dt_v_{idx_dt} = select i1 %__dt_eq_{idx_dt}, i32 {act_pairs[idx_dt][1]}, {cur_dt}\n")
            cur_dt = f"i32 %__dt_v_{idx_dt}"
        lines.append(f"  %dom_tgs = add {cur_dt}, 0\n")
        lines.append(f"  %dom_threads = mul nuw i32 %dom_tgs, {wg_size}\n")
    lines.append(f"  %__dp_dg = mul nuw i32 %local_tg, {wg_size}\n")
    lines.append("  %dom_tid = add nuw i32 %__dp_dg, %tid\n")
    return "".join(lines)


def _emit_grid_barrier(
    tag: str,
    sense_in: str,
    sense_out: str,
    n_tgs: int | str,
    *,
    sys_flush: bool = False,
    cross_die: bool = False,
    reset_ptrs: Sequence[str] = (),
    abort_lbl: str = "exit_abort",
    bcnt_ptr: str = "%p_bcnt",
    bsense_ptr: str = "%p_bsense",
) -> str:
    """Cooperative grid or intra-domain barrier with bounded spin limit, heartbeat, SLC coherence, and abort escape."""
    sc = 3 if (cross_die or sys_flush) else 2
    pre_sys = "  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9\n" if (sys_flush or cross_die) else ""
    post_sys = "  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9\n" if cross_die else ""
    rst_ir = "".join(
        f"  call void @air.atomic.global.store.i32(i32 addrspace(1)* nocapture {rp}, i32 0, i32 0, i32 {sc}, i1 true) #9\n"
        for rp in reset_ptrs
    )
    if isinstance(n_tgs, int) and n_tgs == 1:
        return f"{pre_sys}  call void @air.wg.barrier(i32 3, i32 1) #15\n{rst_ir}{post_sys}  {sense_out} = add i32 {sense_in}, 0\n"
    if isinstance(n_tgs, str):
        last_cmp_ir = f"  %{tag}_nt1 = sub i32 {n_tgs}, 1\n  %{tag}_last = icmp eq i32 %{tag}_old, %{tag}_nt1\n"
    else:
        last_cmp_ir = f"  %{tag}_last = icmp eq i32 %{tag}_old, {n_tgs - 1}\n"
    abort_chk = (
        f"  %{tag}_abj = load i32, i32 addrspace(3)* %p_smabort, align 4\n"
        f"  %{tag}_ab_ex = icmp ne i32 %{tag}_abj, 0\n"
        f"  br i1 %{tag}_ab_ex, label %{abort_lbl}, label %{tag}_cont\n"
        f"{tag}_cont:\n"
        if abort_lbl else ""
    )
    return (
        f"{pre_sys}"
        f"  call void @air.wg.barrier(i32 1, i32 1) #15\n"
        f"  %{tag}_ns = xor i32 {sense_in}, 1\n"
        f"  %{tag}_t0 = icmp eq i32 %tid, 0\n"
        f"  br i1 %{tag}_t0, label %{tag}_lead, label %{tag}_join\n"
        f"{tag}_lead:\n"
        f"  call void @air.atomic.fence(i32 1, i32 5, i32 {sc}) #9\n"
        f"  %{tag}_ab0 = call i32 @air.atomic.global.load.i32(i32 addrspace(1)* nocapture %p_abort, i32 0, i32 {sc}, i1 true) #9\n"
        f"  %{tag}_has_ab0 = icmp ne i32 %{tag}_ab0, 0\n"
        f"  br i1 %{tag}_has_ab0, label %{tag}_t0_ab, label %{tag}_arr\n"
        f"{tag}_arr:\n"
        f"  %{tag}_old = call i32 @air.atomic.global.add.u.i32(i32 addrspace(1)* nocapture {bcnt_ptr}, i32 1, i32 0, i32 {sc}, i1 true) #9\n"
        f"{last_cmp_ir}"
        f"  br i1 %{tag}_last, label %{tag}_rel, label %{tag}_wait\n"
        f"{tag}_rel:\n"
        f"  call void @air.atomic.global.store.i32(i32 addrspace(1)* nocapture {bcnt_ptr}, i32 0, i32 0, i32 {sc}, i1 true) #9\n"
        f"{rst_ir}"
        f"  call void @air.atomic.fence(i32 1, i32 5, i32 {sc}) #9\n"
        f"  call void @air.atomic.global.store.i32(i32 addrspace(1)* nocapture {bsense_ptr}, i32 %{tag}_ns, i32 0, i32 {sc}, i1 true) #9\n"
        f"  store i32 0, i32 addrspace(3)* %p_smabort, align 4\n"
        f"  br label %{tag}_join\n"
        f"{tag}_wait:\n"
        f"  %{tag}_sp = phi i32 [ 0, %{tag}_arr ], [ %{tag}_spn, %{tag}_wlim ]\n"
        f"  %{tag}_sv = call i32 @air.atomic.global.load.i32(i32 addrspace(1)* nocapture {bsense_ptr}, i32 0, i32 {sc}, i1 true) #9\n"
        f"  %{tag}_ok = icmp eq i32 %{tag}_sv, %{tag}_ns\n"
        f"  br i1 %{tag}_ok, label %{tag}_waited, label %{tag}_wchk\n"
        f"{tag}_wchk:\n"
        f"  %{tag}_ab = call i32 @air.atomic.global.load.i32(i32 addrspace(1)* nocapture %p_abort, i32 0, i32 {sc}, i1 true) #9\n"
        f"  %{tag}_has_ab = icmp ne i32 %{tag}_ab, 0\n"
        f"  br i1 %{tag}_has_ab, label %{tag}_t0_ab, label %{tag}_wnxt\n"
        f"{tag}_wnxt:\n"
        f"  %{tag}_spn = add nuw i32 %{tag}_sp, 1\n"
        f"  %{tag}_hbm = and i32 %{tag}_spn, 4095\n"
        f"  %{tag}_dohb = icmp eq i32 %{tag}_hbm, 0\n"
        f"  br i1 %{tag}_dohb, label %{tag}_hb, label %{tag}_wlim\n"
        f"{tag}_hb:\n"
        f"  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9\n"
        f"  call void @air.store.system_coherent.volatile.i32.p1i32(i32 %{tag}_spn, i32 addrspace(1)* noundef align 4 %p_hb) #9\n"
        f"  %{tag}_abs = call i32 @air.load.system_coherent.volatile.i32.p1i32(i32 addrspace(1)* noundef align 4 %p_abort) #9\n"
        f"  %{tag}_gv = call i32 @air.load.system_coherent.volatile.i32.p1i32(i32 addrspace(1)* noundef align 4 %p_go) #9\n"
        f"  %{tag}_stop_g = icmp eq i32 %{tag}_gv, -1\n"
        f"  %{tag}_stop_a = icmp ne i32 %{tag}_abs, 0\n"
        f"  %{tag}_stop = or i1 %{tag}_stop_g, %{tag}_stop_a\n"
        f"  br i1 %{tag}_stop, label %{tag}_setab, label %{tag}_wlim\n"
        f"{tag}_wlim:\n"
        f"  %{tag}_to = icmp uge i32 %{tag}_spn, {MEGA_BARRIER_MAX_SPINS}\n"
        f"  br i1 %{tag}_to, label %{tag}_setab, label %{tag}_wait, !llvm.loop !97\n"
        f"{tag}_setab:\n"
        f"  call void @air.atomic.global.store.i32(i32 addrspace(1)* nocapture %p_abort, i32 1, i32 0, i32 {sc}, i1 true) #9\n"
        f"  call void @air.store.system_coherent.volatile.i32.p1i32(i32 1, i32 addrspace(1)* noundef align 4 %p_abort) #9\n"
        f"  call void @air.atomic.global.store.i32(i32 addrspace(1)* nocapture {bsense_ptr}, i32 %{tag}_ns, i32 0, i32 {sc}, i1 true) #9\n"
        f"  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9\n"
        f"  br label %{tag}_t0_ab\n"
        f"{tag}_t0_ab:\n"
        f"  store i32 1, i32 addrspace(3)* %p_smabort, align 4\n"
        f"  br label %{tag}_join\n"
        f"{tag}_waited:\n"
        f"  call void @air.atomic.fence(i32 1, i32 5, i32 {sc}) #9\n"
        f"  %{tag}_abw = call i32 @air.atomic.global.load.i32(i32 addrspace(1)* nocapture %p_abort, i32 0, i32 {sc}, i1 true) #9\n"
        f"  store i32 %{tag}_abw, i32 addrspace(3)* %p_smabort, align 4\n"
        f"  br label %{tag}_join\n"
        f"{tag}_join:\n"
        f"  call void @air.wg.barrier(i32 3, i32 1) #15\n"
        f"{post_sys}"
        f"  {sense_out} = add i32 %{tag}_ns, 0\n"
        f"{abort_chk}"
    )


def _emit_bulk_copy_ir(
    tag: str, src_i8: str, dst_i8: str, nbytes: int, total_threads: int | str,
    *, src_slc: bool, dst_slc: bool, prev_lbl: str,
    tid_var: str = "%gid", base_off_var: str | None = None,
    coh_volatile: bool = True,
    src_align: int = 1, dst_align: int = 1,
    src_scope_md: str = "", dst_scope_md: str = "",
    decl_mds: Sequence[int] = (),
    is_disjoint: bool = True,
) -> tuple[str, str]:
    al_src = max(1, int(src_align))
    al_dst = max(1, int(dst_align))
    al_min = min(al_src, al_dst)
    csfx = ".volatile" if coh_volatile else ""
    ld_attr = "#9" if coh_volatile else "#13"
    st_attr = "#9" if coh_volatile else "#14"
    lines: list[str] = [f"  br label %{tag}_pre\n{tag}_pre:\n"]
    for dmd in decl_mds:
        lines.append(f"  call void @llvm.experimental.noalias.scope.decl(metadata !{dmd})\n")
    cur_prev = f"{tag}_pre"
    eff_src, eff_dst = src_i8, dst_i8
    if base_off_var is not None:
        lines.append(
            f"  %{tag}_sb = getelementptr inbounds i8, i8 addrspace(1)* {src_i8}, i64 {base_off_var}\n"
            f"  %{tag}_db = getelementptr inbounds i8, i8 addrspace(1)* {dst_i8}, i64 {base_off_var}\n"
        )
        eff_src, eff_dst = f"%{tag}_sb", f"%{tag}_db"
    if (not is_disjoint) and nbytes > 0:
        lines.append(
            f"  %{tag}_is_l0 = icmp eq i32 {tid_var}, 0\n"
            f"  br i1 %{tag}_is_l0, label %{tag}_ov_go, label %{tag}_ov_done\n{tag}_ov_go:\n"
            f"  %{tag}_su = ptrtoint i8 addrspace(1)* {eff_src} to i64\n"
            f"  %{tag}_du = ptrtoint i8 addrspace(1)* {eff_dst} to i64\n"
            f"  %{tag}_bwd = icmp ugt i64 %{tag}_du, %{tag}_su\n"
            f"  br label %{tag}_ov_h\n{tag}_ov_h:\n"
            f"  %{tag}_ok_i = phi i64 [ 0, %{tag}_ov_go ], [ %{tag}_ok_n, %{tag}_ov_b ]\n"
            f"  %{tag}_ok_c = icmp ult i64 %{tag}_ok_i, {nbytes}\n"
            f"  br i1 %{tag}_ok_c, label %{tag}_ov_b, label %{tag}_ov_done\n{tag}_ov_b:\n"
            f"  %{tag}_bi = sub nuw i64 {nbytes - 1}, %{tag}_ok_i\n"
            f"  %{tag}_idx = select i1 %{tag}_bwd, i64 %{tag}_bi, i64 %{tag}_ok_i\n"
            f"  %{tag}_osp = getelementptr inbounds i8, i8 addrspace(1)* {eff_src}, i64 %{tag}_idx\n"
            + (
                f"  %{tag}_ov = call i8 @air.load.system_coherent{csfx}.i8.p1i8(i8 addrspace(1)* noundef align 1 %{tag}_osp) {ld_attr}\n"
                if src_slc else
                f"  %{tag}_ov = load i8, i8 addrspace(1)* %{tag}_osp, align 1\n"
            )
            + f"  %{tag}_odp = getelementptr inbounds i8, i8 addrspace(1)* {eff_dst}, i64 %{tag}_idx\n"
            + (
                f"  call void @air.store.system_coherent{csfx}.i8.p1i8(i8 %{tag}_ov, i8 addrspace(1)* noundef align 1 %{tag}_odp) {st_attr}\n"
                if dst_slc else
                f"  store i8 %{tag}_ov, i8 addrspace(1)* %{tag}_odp, align 1\n"
            )
            + f"  %{tag}_ok_n = add nuw i64 %{tag}_ok_i, 1\n  br label %{tag}_ov_h, !llvm.loop !98\n{tag}_ov_done:\n"
        )
        _ = prev_lbl
        return "".join(lines), f"{tag}_ov_done"
    done_off = 0
    if (not src_slc) and (not dst_slc) and al_min >= 16 and nbytes >= 16:
        n128 = nbytes // 16
        lines.append(
            f"  %{tag}_s128 = bitcast i8 addrspace(1)* {eff_src} to <2 x i64> addrspace(1)*\n"
            f"  %{tag}_d128 = bitcast i8 addrspace(1)* {eff_dst} to <2 x i64> addrspace(1)*\n"
            f"  br label %{tag}_h128\n{tag}_h128:\n"
            f"  %{tag}_q = phi i32 [ {tid_var}, %{cur_prev} ], [ %{tag}_qn, %{tag}_b128 ]\n"
            f"  %{tag}_qok = icmp ult i32 %{tag}_q, {n128}\n"
            f"  br i1 %{tag}_qok, label %{tag}_b128, label %{tag}_e128\n{tag}_b128:\n"
            f"  %{tag}_q64 = zext i32 %{tag}_q to i64\n"
            f"  %{tag}_sp128 = getelementptr inbounds <2 x i64>, <2 x i64> addrspace(1)* %{tag}_s128, i64 %{tag}_q64\n"
            f"  %{tag}_v128 = load <2 x i64>, <2 x i64> addrspace(1)* %{tag}_sp128, align 16{src_scope_md}\n"
            f"  %{tag}_dp128 = getelementptr inbounds <2 x i64>, <2 x i64> addrspace(1)* %{tag}_d128, i64 %{tag}_q64\n"
            f"  store <2 x i64> %{tag}_v128, <2 x i64> addrspace(1)* %{tag}_dp128, align 16{dst_scope_md}\n"
            f"  %{tag}_qn = add nuw i32 %{tag}_q, {total_threads}\n  br label %{tag}_h128, !llvm.loop !98\n{tag}_e128:\n"
        )
        cur_prev = f"{tag}_e128"
        done_off = n128 * 16
    rem_bytes = nbytes - done_off
    use_64 = (rem_bytes >= 8) and (al_min >= 8 or ((not src_slc) and (not dst_slc)))
    n64 = (rem_bytes // 8) if use_64 else 0
    if n64 > 0:
        al64_s = min(8, al_src)
        al64_d = min(8, al_dst)
        if done_off > 0:
            lines.append(
                f"  %{tag}_s64_b = getelementptr inbounds i8, i8 addrspace(1)* {eff_src}, i64 {done_off}\n"
                f"  %{tag}_d64_b = getelementptr inbounds i8, i8 addrspace(1)* {eff_dst}, i64 {done_off}\n"
                f"  %{tag}_s64 = bitcast i8 addrspace(1)* %{tag}_s64_b to i64 addrspace(1)*\n"
                f"  %{tag}_d64 = bitcast i8 addrspace(1)* %{tag}_d64_b to i64 addrspace(1)*\n"
            )
        else:
            lines.append(
                f"  %{tag}_s64 = bitcast i8 addrspace(1)* {eff_src} to i64 addrspace(1)*\n"
                f"  %{tag}_d64 = bitcast i8 addrspace(1)* {eff_dst} to i64 addrspace(1)*\n"
            )
        lines.append(
            f"  br label %{tag}_h64\n{tag}_h64:\n"
            f"  %{tag}_i = phi i32 [ {tid_var}, %{cur_prev} ], [ %{tag}_in, %{tag}_b64 ]\n"
            f"  %{tag}_ok = icmp ult i32 %{tag}_i, {n64}\n"
            f"  br i1 %{tag}_ok, label %{tag}_b64, label %{tag}_e64\n{tag}_b64:\n"
            f"  %{tag}_i64 = zext i32 %{tag}_i to i64\n"
            f"  %{tag}_sp = getelementptr inbounds i64, i64 addrspace(1)* %{tag}_s64, i64 %{tag}_i64\n"
            + (
                f"  %{tag}_v = call i64 @air.load.system_coherent{csfx}.i64.p1i64(i64 addrspace(1)* noundef align {al64_s} %{tag}_sp) {ld_attr}{src_scope_md}\n"
                if src_slc else
                f"  %{tag}_v = load i64, i64 addrspace(1)* %{tag}_sp, align {al64_s}{src_scope_md}\n"
            )
            + f"  %{tag}_dp = getelementptr inbounds i64, i64 addrspace(1)* %{tag}_d64, i64 %{tag}_i64\n"
            + (
                f"  call void @air.store.system_coherent{csfx}.i64.p1i64(i64 %{tag}_v, i64 addrspace(1)* noundef align {al64_d} %{tag}_dp) {st_attr}{dst_scope_md}\n"
                if dst_slc else
                f"  store i64 %{tag}_v, i64 addrspace(1)* %{tag}_dp, align {al64_d}{dst_scope_md}\n"
            )
            + f"  %{tag}_in = add nuw i32 %{tag}_i, {total_threads}\n  br label %{tag}_h64, !llvm.loop !98\n{tag}_e64:\n"
        )
        cur_prev = f"{tag}_e64"
        done_off += n64 * 8
    rem_b = nbytes - done_off
    use_16 = (rem_b >= 2) and (al_min >= 2 or ((not src_slc) and (not dst_slc)))
    n16 = (rem_b // 2) if use_16 else 0
    if n16 > 0:
        al16_s = min(2, al_src)
        al16_d = min(2, al_dst)
        lines.append(
            f"  %{tag}_st = getelementptr inbounds i8, i8 addrspace(1)* {eff_src}, i64 {done_off}\n"
            f"  %{tag}_dt = getelementptr inbounds i8, i8 addrspace(1)* {eff_dst}, i64 {done_off}\n"
            f"  %{tag}_s16 = bitcast i8 addrspace(1)* %{tag}_st to i16 addrspace(1)*\n"
            f"  %{tag}_d16 = bitcast i8 addrspace(1)* %{tag}_dt to i16 addrspace(1)*\n"
            f"  br label %{tag}_h16\n{tag}_h16:\n"
            f"  %{tag}_j = phi i32 [ {tid_var}, %{cur_prev} ], [ %{tag}_jn, %{tag}_b16 ]\n"
            f"  %{tag}_jok = icmp ult i32 %{tag}_j, {n16}\n"
            f"  br i1 %{tag}_jok, label %{tag}_b16, label %{tag}_e16\n{tag}_b16:\n"
            f"  %{tag}_j64 = zext i32 %{tag}_j to i64\n"
            f"  %{tag}_sp16 = getelementptr inbounds i16, i16 addrspace(1)* %{tag}_s16, i64 %{tag}_j64\n"
            + (
                f"  %{tag}_v16 = call i16 @air.load.system_coherent{csfx}.i16.p1i16(i16 addrspace(1)* noundef align {al16_s} %{tag}_sp16) {ld_attr}{src_scope_md}\n"
                if src_slc else
                f"  %{tag}_v16 = load i16, i16 addrspace(1)* %{tag}_sp16, align {al16_s}{src_scope_md}\n"
            )
            + f"  %{tag}_dp16 = getelementptr inbounds i16, i16 addrspace(1)* %{tag}_d16, i64 %{tag}_j64\n"
            + (
                f"  call void @air.store.system_coherent{csfx}.i16.p1i16(i16 %{tag}_v16, i16 addrspace(1)* noundef align {al16_d} %{tag}_dp16) {st_attr}{dst_scope_md}\n"
                if dst_slc else
                f"  store i16 %{tag}_v16, i16 addrspace(1)* %{tag}_dp16, align {al16_d}{dst_scope_md}\n"
            )
            + f"  %{tag}_jn = add nuw i32 %{tag}_j, {total_threads}\n  br label %{tag}_h16, !llvm.loop !98\n{tag}_e16:\n"
        )
        cur_prev = f"{tag}_e16"
        done_off += n16 * 2
    rem_1 = nbytes - done_off
    if rem_1 > 0:
        lines.append(
            f"  %{tag}_st8 = getelementptr inbounds i8, i8 addrspace(1)* {eff_src}, i64 {done_off}\n"
            f"  %{tag}_dt8 = getelementptr inbounds i8, i8 addrspace(1)* {eff_dst}, i64 {done_off}\n"
            f"  br label %{tag}_h8\n{tag}_h8:\n"
            f"  %{tag}_k = phi i32 [ {tid_var}, %{cur_prev} ], [ %{tag}_kn, %{tag}_b8 ]\n"
            f"  %{tag}_kok = icmp ult i32 %{tag}_k, {rem_1}\n"
            f"  br i1 %{tag}_kok, label %{tag}_b8, label %{tag}_e8\n{tag}_b8:\n"
            f"  %{tag}_k64 = zext i32 %{tag}_k to i64\n"
            f"  %{tag}_sp8 = getelementptr inbounds i8, i8 addrspace(1)* %{tag}_st8, i64 %{tag}_k64\n"
            + (
                f"  %{tag}_v8 = call i8 @air.load.system_coherent{csfx}.i8.p1i8(i8 addrspace(1)* noundef align 1 %{tag}_sp8) {ld_attr}{src_scope_md}\n"
                if src_slc else
                f"  %{tag}_v8 = load i8, i8 addrspace(1)* %{tag}_sp8, align 1{src_scope_md}\n"
            )
            + f"  %{tag}_dp8 = getelementptr inbounds i8, i8 addrspace(1)* %{tag}_dt8, i64 %{tag}_k64\n"
            + (
                f"  call void @air.store.system_coherent{csfx}.i8.p1i8(i8 %{tag}_v8, i8 addrspace(1)* noundef align 1 %{tag}_dp8) {st_attr}{dst_scope_md}\n"
                if dst_slc else
                f"  store i8 %{tag}_v8, i8 addrspace(1)* %{tag}_dp8, align 1{dst_scope_md}\n"
            )
            + f"  %{tag}_kn = add nuw i32 %{tag}_k, {total_threads}\n  br label %{tag}_h8, !llvm.loop !98\n{tag}_e8:\n"
        )
        cur_prev = f"{tag}_e8"
    _ = prev_lbl
    return "".join(lines), cur_prev


@dataclass(frozen=True)
class _LiftedKernel:
    helper_name: str
    module_prefix: str
    body_ir: str
    buf_llvm_tys: tuple[str, ...]
    buf_param_names: tuple[str, ...]
    sys_kinds: tuple[tuple[str, str], ...]
    hoisted_allocas: tuple[tuple[str, int], ...]
    tg_arrays: tuple[tuple[str, int, str, int], ...]
    tg_frame_bytes: int
    max_tg_align: int


_PRESERVE_PARAM_ATTR_RE = re.compile(
    r"\b(?:readonly|writeonly|nocapture|noundef|nonnull|align\s+\d+|dereferenceable\(\d+\))\b"
)


def _parse_llvm_param(p_str: str) -> tuple[str, str, bool, str]:
    s = p_str.strip()
    m_name = re.search(r"(%[A-Za-z0-9_.]+)\s*$", s)
    if not m_name:
        raise ValueError(f"Cannot parse LLVM parameter name from {s!r}")
    pname = m_name.group(1)
    if "addrspace(1)*" in s or "addrspace(2)*" in s:
        m_ty = re.match(r"^(.+?addrspace\([12]\)\*)", s)
        if not m_ty:
            raise ValueError(f"Cannot parse addrspace pointer type from {s!r}")
        lty = m_ty.group(1).strip()
        mid_s = s[m_ty.end() : m_name.start()]
        attrs = " ".join(_PRESERVE_PARAM_ATTR_RE.findall(mid_s))
        return lty, pname, True, attrs
    m_st = re.match(r"^(<\d+\s+x\s+[a-z0-9]+>|[a-z0-9]+)(?=\s)", s)
    if not m_st:
        raise ValueError(f"Cannot parse scalar/vector LLVM type from {s!r}")
    lty = m_st.group(1).strip()
    mid_s = s[m_st.end() : m_name.start()]
    attrs = " ".join(_PRESERVE_PARAM_ATTR_RE.findall(mid_s))
    return lty, pname, False, attrs


def _infer_sys_kind(llvm_ty: str, pname: str, schema_sys: Sequence[str], sys_idx: int) -> str:
    if sys_idx < len(schema_sys):
        return schema_sys[sys_idx]
    nm = pname.lstrip("%")
    if llvm_ty == "<2 x i32>":
        return "group_u2"
    if llvm_ty == "<3 x i32>":
        return "group_u3"
    if nm == "lane":
        return "lane"
    if nm == "sg":
        return "sg"
    if nm == "gid":
        return "gid_u1"
    return "tid"


def _lift_kernel_ir(
    air_ir: str,
    arg_schema: Sequence[tuple[str, str, str]],
    helper_name: str,
    *,
    kernel_name: str = "",
) -> _LiftedKernel:
    def_matches = list(_DEF_RE.finditer(air_ir))
    if not def_matches:
        raise ValueError(f"Cannot locate AIR kernel definition in IR for {helper_name!r}")
    m_def = next((m for m in def_matches if kernel_name and m.group(1) == kernel_name), def_matches[0])
    # Extract exact balanced body of the selected kernel (supports multi-kernel AIR modules like Split-K + sk_reduce)
    body_start = m_def.end()
    depth = 1
    close_pos = -1
    for ci in range(body_start, len(air_ir)):
        ch = air_ir[ci]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                close_pos = ci
                break
    if close_pos < 0:
        raise ValueError(f"Unterminated AIR kernel body for {helper_name!r}")
    fn_body = air_ir[body_start:close_pos]
    # Keep only module-level globals/helpers before the first kernel definition in prefix
    prefix = air_ir[: def_matches[0].start()]
    params_raw = m_def.group(2)

    tg_arrays: list[tuple[str, int, str, int]] = []
    tg_off = 0
    max_tg_align = 16

    def _strip_tg(m: re.Match[str]) -> str:
        nonlocal tg_off, max_tg_align
        sym, cnt_s, ety, al_s = m.group(1), m.group(2), m.group(3), m.group(4)
        cnt, al = int(cnt_s), max(16, int(al_s))
        max_tg_align = max(max_tg_align, al)
        eb = _ELEM_BYTES.get(ety, 4)
        tg_off = (tg_off + al - 1) & ~(al - 1)
        tg_arrays.append((sym, cnt, ety, tg_off))
        tg_off += cnt * eb
        return ""

    clean_prefix = _TG_GLOBAL_RE.sub(_strip_tg, prefix)

    # Alpha-rename module-level internal globals/helpers per lifted kernel so
    # distinct kernels sharing a symbol prefix (e.g. different codecs with identical
    # tile/shape) never collide on @<kname>_dlo / @<kname>_szlo in the merged module.
    scoped_syms: list[tuple[str, str]] = []
    seen_scoped: set[str] = set()
    for pat, tag in ((_INTERNAL_GLOBAL_RE, "g"), (_INTERNAL_FN_RE, "f")):
        for m_sym in pat.finditer(clean_prefix):
            old_sym = m_sym.group(1)
            if old_sym not in seen_scoped:
                seen_scoped.add(old_sym)
                scoped_syms.append((old_sym, f"{helper_name}_{tag}{len(scoped_syms)}"))
    for old_sym, new_sym in scoped_syms:
        sym_pat = rf"(?<![A-Za-z0-9_.])@{re.escape(old_sym)}(?![A-Za-z0-9_.])"
        clean_prefix = re.sub(sym_pat, f"@{new_sym}", clean_prefix)
        fn_body = re.sub(sym_pat, f"@{new_sym}", fn_body)

    sz_var_to_fn: dict[str, str] = {}
    for m_sz in _SZ_CALL_RE.finditer(fn_body):
        sz_var_to_fn[m_sz.group(1)] = m_sz.group(2)

    hoisted_vars: list[tuple[str, str, int]] = []
    kept_lines: list[str] = []
    for line in fn_body.splitlines():
        m_da = _DYN_ALLOCA_RE.match(line)
        if m_da and m_da.group(2) in sz_var_to_fn:
            hoisted_vars.append((m_da.group(1), sz_var_to_fn[m_da.group(2)], int(m_da.group(3))))
            continue
        kept_lines.append(line)
    body_no_da = "\n".join(kept_lines) + "\n"
    final_lines: list[str] = []
    for line in body_no_da.splitlines():
        m_sz2 = _SZ_CALL_RE.match(line)
        if m_sz2:
            sv = m_sz2.group(1)
            if len(re.findall(rf"(?<![A-Za-z0-9_.]){re.escape(sv)}(?![A-Za-z0-9_.])", body_no_da)) <= 1:
                continue
        final_lines.append(line)
    body_clean = "\n".join(final_lines) + "\n"

    schema_sys = [ak for ak, _, _ in arg_schema if ak not in ("buf_r", "buf_w", "buf_rw", "const_f32", "const_buf")]
    buf_tys: list[str] = []
    buf_pnames: list[str] = []
    sys_kinds: list[tuple[str, str]] = []
    clean_params: list[str] = []
    sys_i = 0
    for p_str in params_raw.split(","):
        if not p_str.strip():
            continue
        lty, pname, is_buf, pattrs = _parse_llvm_param(p_str)
        p_decl = f"{lty} {pattrs} {pname}" if pattrs else f"{lty} {pname}"
        if is_buf:
            buf_tys.append(lty)
            buf_pnames.append(pname)
            clean_params.append(p_decl)
        else:
            sk = _infer_sys_kind(lty, pname, schema_sys, sys_i)
            sys_i += 1
            sys_kinds.append((sk, lty))
            clean_params.append(p_decl)
    for av, _sfn, _al in hoisted_vars:
        clean_params.append(f"i8* {av}")

    hdr = f"define internal void @{helper_name}({', '.join(clean_params)}) alwaysinline {{\n"
    return _LiftedKernel(
        helper_name=helper_name,
        module_prefix=clean_prefix,
        body_ir=hdr + body_clean + "}\n",
        buf_llvm_tys=tuple(buf_tys),
        buf_param_names=tuple(buf_pnames),
        sys_kinds=tuple(sys_kinds),
        hoisted_allocas=tuple((sfn, al) for _, sfn, al in hoisted_vars),
        tg_arrays=tuple(tg_arrays),
        tg_frame_bytes=_align16(tg_off),
        max_tg_align=max_tg_align,
    )


_STORE_GLOBAL_RE = re.compile(
    r"^(\s*)store\s+(volatile\s+)?(i8|i16|bfloat|half|float|i32|i64|<2 x bfloat>|<4 x i32>)\s+(%[A-Za-z0-9_.]+|[-0-9.eE+]+|0x[0-9a-fA-F]+),\s*(?:i8|i16|bfloat|half|float|i32|i64|<2 x bfloat>|<4 x i32>)\s+addrspace\(1\)\*\s+(%[A-Za-z0-9_.]+),\s*align\s+(\d+)((?:\s*,\s*![A-Za-z0-9_.]+\s+![0-9]+)*)\s*$",
    re.MULTILINE,
)


def _rewrite_cross_die_global_stores(body_ir: str, tag_pfx: str, *, coh_volatile: bool = True) -> str:
    """Rewrite all global scalar/vec stores to SLC system-coherent stores for tile-replicated multi-domain edges."""
    ctr = [0]

    def _sub(m: re.Match[str]) -> str:
        i = ctr[0]
        ctr[0] = i + 1
        ind, vol_kw, ty, val, ptr, al_s, md_tail = (
            m.group(1), m.group(2), m.group(3), m.group(4), m.group(5), m.group(6), m.group(7) or ""
        )
        eff_vol = bool(coh_volatile or vol_kw)
        csfx = ".volatile" if eff_vol else ""
        cattr = "#9" if eff_vol else "#14"
        al = max(1, int(al_s))
        if ty == "i8":
            return f"{ind}call void @air.store.system_coherent{csfx}.i8.p1i8(i8 {val}, i8 addrspace(1)* noundef align {al} {ptr}) {cattr}{md_tail}"
        if ty == "i16":
            return f"{ind}call void @air.store.system_coherent{csfx}.i16.p1i16(i16 {val}, i16 addrspace(1)* noundef align {al} {ptr}) {cattr}{md_tail}"
        if ty in ("bfloat", "half"):
            return (
                f"{ind}%__xd_v_{tag_pfx}_{i} = bitcast {ty} {val} to i16\n"
                f"{ind}%__xd_p_{tag_pfx}_{i} = bitcast {ty} addrspace(1)* {ptr} to i16 addrspace(1)*\n"
                f"{ind}call void @air.store.system_coherent{csfx}.i16.p1i16(i16 %__xd_v_{tag_pfx}_{i}, i16 addrspace(1)* noundef align {al} %__xd_p_{tag_pfx}_{i}) {cattr}{md_tail}"
            )
        if ty == "i32":
            return f"{ind}call void @air.store.system_coherent{csfx}.i32.p1i32(i32 {val}, i32 addrspace(1)* noundef align {al} {ptr}) {cattr}{md_tail}"
        if ty in ("float", "<2 x bfloat>"):
            return (
                f"{ind}%__xd_v_{tag_pfx}_{i} = bitcast {ty} {val} to i32\n"
                f"{ind}%__xd_p_{tag_pfx}_{i} = bitcast {ty} addrspace(1)* {ptr} to i32 addrspace(1)*\n"
                f"{ind}call void @air.store.system_coherent{csfx}.i32.p1i32(i32 %__xd_v_{tag_pfx}_{i}, i32 addrspace(1)* noundef align {al} %__xd_p_{tag_pfx}_{i}) {cattr}{md_tail}"
            )
        if ty == "<4 x i32>":
            al8 = min(8, al)
            return (
                f"{ind}%__xd_v_{tag_pfx}_{i} = bitcast <4 x i32> {val} to <2 x i64>\n"
                f"{ind}%__xd_v0_{tag_pfx}_{i} = extractelement <2 x i64> %__xd_v_{tag_pfx}_{i}, i32 0\n"
                f"{ind}%__xd_v1_{tag_pfx}_{i} = extractelement <2 x i64> %__xd_v_{tag_pfx}_{i}, i32 1\n"
                f"{ind}%__xd_p0_{tag_pfx}_{i} = bitcast <4 x i32> addrspace(1)* {ptr} to i64 addrspace(1)*\n"
                f"{ind}%__xd_p1_{tag_pfx}_{i} = getelementptr inbounds i64, i64 addrspace(1)* %__xd_p0_{tag_pfx}_{i}, i64 1\n"
                f"{ind}call void @air.store.system_coherent{csfx}.i64.p1i64(i64 %__xd_v0_{tag_pfx}_{i}, i64 addrspace(1)* noundef align {al8} %__xd_p0_{tag_pfx}_{i}) {cattr}{md_tail}\n"
                f"{ind}call void @air.store.system_coherent{csfx}.i64.p1i64(i64 %__xd_v1_{tag_pfx}_{i}, i64 addrspace(1)* noundef align {al8} %__xd_p1_{tag_pfx}_{i}) {cattr}{md_tail}"
            )
        return f"{ind}call void @air.store.system_coherent{csfx}.i64.p1i64(i64 {val}, i64 addrspace(1)* noundef align {al} {ptr}) {cattr}{md_tail}"

    return _STORE_GLOBAL_RE.sub(_sub, body_ir)


def _rewrite_tg_refs(body_ir: str, tg_arrays: Sequence[tuple[str, int, str, int]], tg_sym: str, max_sram: int) -> str:
    if not tg_arrays:
        return body_ir
    setup_lines: list[str] = []
    out = body_ir
    for ti, (sym, cnt, ety, off) in enumerate(tg_arrays):
        p_i8 = f"%__m_tgp_{ti}"
        p_arr = f"%__m_tga_{ti}"
        setup_lines.append(
            f"  {p_i8} = getelementptr inbounds [{max_sram} x i8], [{max_sram} x i8] addrspace(3)* {tg_sym}, i64 0, i64 {off}\n"
            f"  {p_arr} = bitcast i8 addrspace(3)* {p_i8} to [{cnt} x {ety}] addrspace(3)*\n"
        )
        out = re.sub(rf"(?<![A-Za-z0-9_.])@{re.escape(sym)}(?![A-Za-z0-9_.])", p_arr, out)
    entry_m = re.search(r"(^entry:\s*\n)", out, re.MULTILINE)
    if not entry_m:
        raise ValueError("Lifted AIR kernel missing entry: block")
    return out[: entry_m.end()] + "".join(setup_lines) + out[entry_m.end() :]


def compile_persistent_megakernel(
    dispatches: Sequence[Any],
    node: NodeArch,
    *,
    kernel_plan: PersistentKernelPlan,
    input_names: Sequence[str],
    output_names: Sequence[str],
    writeback_pairs: Sequence[tuple[str, str, int]],
    edge_bindings: Mapping[str, tuple[Any, int, int]],
    op_traversals: Mapping[str, Any] | None = None,
    gen_slots: int = 1,
    kernel_name: str = "air_mesh_persistent_megakernel",
) -> MegakernelArtifact | None:
    """Compose already-lowered Apple AIR dispatches into ONE cooperative persistent megakernel.

    Supports single-die and multi-die (UltraFusion ``coherence_domains > 1``) GPUs, unbounded
    buffer counts via GPU device-pointer table (``%PTR_TAB``), inline ``const_f32`` slabs,
    indirect dispatch grids, sub-WG non-barrier helpers, and per-gen-slot collective dispatches.
    """
    if not dispatches:
        return None
    if kernel_plan.execution_mode not in (KernelExecutionMode.SINGLE_DOMAIN, KernelExecutionMode.DIE_PARTITIONED, KernelExecutionMode.MULTI_DISPATCH_DOMAIN):
        return None
    is_multi_disp = kernel_plan.execution_mode == KernelExecutionMode.MULTI_DISPATCH_DOMAIN
    coh_vol = bool(kernel_plan.coherent_access_volatile)
    cap: AirCapability = air_capability_for_node(node)
    df = node.die_fabric
    pl = df.tg_placement
    line_b = max(1, int(df.coherence_line_bytes))
    cu = node.primary_cu
    n_tgs = int(kernel_plan.grid_tgs)
    nsg = int(kernel_plan.num_subgroups)
    wg_size = int(kernel_plan.threads_per_tg)
    if n_tgs < 1 or nsg < 1 or (nsg & (nsg - 1)) != 0 or wg_size != nsg * cu.warp_size:
        return None
    dom_counts = kernel_plan.domain_tg_counts or df.domain_tg_counts(n_tgs)
    active_doms = int(kernel_plan.active_domains) if kernel_plan.active_domains > 0 else df.active_domain_count(n_tgs)
    dom_part = (bool(kernel_plan.domain_partitioned) or is_multi_disp) and active_doms > 1
    if is_multi_disp and not dom_part:
        return None
    intra_inv = df.intra_dispatch_invalidates_remote_l2()
    n_doms = active_doms if dom_part else 1
    act_dom_pairs = [(d_i, int(c)) for d_i, c in enumerate(dom_counts) if int(c) > 0]
    if dom_part:
        act_c = [c for _, c in act_dom_pairs]
        if len(act_c) != n_doms or sum(act_c) != n_tgs:
            return None
        dom_tgs = act_c[0]
        max_dom_tgs = max(act_c)
        equal_dom_counts = len(set(act_c)) == 1
    else:
        dom_tgs = n_tgs
        max_dom_tgs = n_tgs
        equal_dom_counts = True
    dom_threads = dom_tgs * wg_size
    cross_die = dom_part
    bar_sc = 3 if cross_die else 2
    total_threads = n_tgs * wg_size
    eff_gen_slots = max(1, int(gen_slots))

    # 1. Lift each unique kernel AIR body via the single unified emitter's output
    lifted_by_key: dict[tuple[str, str], _LiftedKernel] = {}
    disp_lifted: list[_LiftedKernel] = []
    disp_is_sub_wg: list[bool] = []
    max_sram = 0
    for d in dispatches:
        air_ir = str(getattr(d, "air_ir", "") or "")
        kname = str(getattr(d, "kernel_name", "") or "")
        if not air_ir or not kname or getattr(d, "host_fn", None) is not None or getattr(d, "blit_step", None) is not None:
            return None
        lkey = (kname, air_ir)
        if lkey not in lifted_by_key:
            try:
                lk = _lift_kernel_ir(air_ir, getattr(d, "arg_schema", ()), f"__mfn_{len(lifted_by_key)}_{kname}", kernel_name=kname)
            except ValueError:
                return None
            lifted_by_key[lkey] = lk
            max_sram = max(max_sram, lk.tg_frame_bytes)
        lk = lifted_by_key[lkey]
        op_wg = int(d.threadgroup[0]) * int(d.threadgroup[1]) * int(d.threadgroup[2])
        is_gid_elem = any(sk in ("gid_u1", "gid_u2") for sk, _ in lk.sys_kinds)
        sub_wg = False
        if (not is_gid_elem) and op_wg != wg_size:
            if op_wg < wg_size and not d.effects.workgroup_barrier:
                sub_wg = True
            else:
                return None
        n_total_b = len(d.buffer_bindings) + len(getattr(d, "const_bindings", ()) or ())
        if n_total_b != len(lk.buf_llvm_tys):
            return None
        if any(sk not in ("tid", "lane", "sg", "group_u1", "group_u2", "group_u3", "gid_u1", "gid_u2") for sk, _ in lk.sys_kinds):
            return None
        disp_lifted.append(lk)
        disp_is_sub_wg.append(sub_wg)

    ws_slots_per_op = n_doms if dom_part else 1
    ws_limit = 2048 if dom_part else 4096
    any_worksteal = any(
        max_dom_tgs > 1
        and getattr(d, "indirect_buffer", None) is None
        and ("gid_u1" not in [sk for sk, _ in lk.sys_kinds])
        and ("gid_u2" not in [sk for sk, _ in lk.sys_kinds])
        and ((max(1, int(d.grid[0])) * max(1, int(d.grid[1])) * max(1, int(d.grid[2]))) > n_tgs)
        and (512 + 32 * ((di + 1) * ws_slots_per_op) <= ws_limit)
        for di, (d, lk) in enumerate(zip(dispatches, disp_lifted))
    )
    use_hw_probe = bool(kernel_plan.entry_probe_required)
    if use_hw_probe and (is_multi_disp or (not dom_part) or n_doms != 2):
        return None
    dynamic_dom_tgs = use_hw_probe or is_multi_disp or (dom_part and not equal_dom_counts)
    dom_tgs_ref: int | str = "%dom_tgs" if dynamic_dom_tgs else dom_tgs
    dom_threads_ref: int | str = "%dom_threads" if dynamic_dom_tgs else dom_threads
    from .scheduled_tile_ir import persistent_sram
    if persistent_sram(max_sram, n_tgs, wg_size // cu.warp_size, any_worksteal, use_hw_probe) > cu.usable_sram_bytes:
        return None

    # 2. Deduplicate all bound MetalBuffers & const slabs into the unbounded GPU Device-Pointer Table (%PTR_TAB)
    buf_key_to_sym: dict[tuple[int, int], str] = {}
    buf_key_is_write: dict[tuple[int, int], bool] = {}
    buf_key_is_rw: dict[tuple[int, int], bool] = {}
    buf_key_nbytes: dict[tuple[int, int], int] = {}
    buf_key_order: list[tuple[int, int]] = []
    buf_key_obj: dict[tuple[int, int], tuple[Any, int]] = {}

    def _reg_buf(buf: Any, off: int, is_write: bool, *, is_rw: bool = False, nbytes: int = 0) -> tuple[int, int]:
        key = (int(buf.handle), int(buf.base_offset) + int(off))
        if key not in buf_key_to_sym:
            buf_key_to_sym[key] = f"%B{len(buf_key_order)}"
            buf_key_order.append(key)
            buf_key_obj[key] = (buf, int(off))
            buf_key_is_write[key] = bool(is_write)
            buf_key_is_rw[key] = bool(is_rw)
            est_nb = int(nbytes) if int(nbytes) > 0 else max(0, int(getattr(buf, "nbytes", 0)) - int(off))
            buf_key_nbytes[key] = est_nb
        else:
            if is_write:
                buf_key_is_write[key] = True
            if is_rw:
                buf_key_is_rw[key] = True
            if int(nbytes) > 0:
                buf_key_nbytes[key] = max(buf_key_nbytes.get(key, 0), int(nbytes))
        return key

    in_keys: dict[str, tuple[int, int]] = {}
    out_keys: dict[str, tuple[int, int]] = {}
    for nm, (eb, eo, enb) in edge_bindings.items():
        k_e = (int(eb.handle), int(eb.base_offset) + int(eo))
        buf_key_nbytes[k_e] = max(buf_key_nbytes.get(k_e, 0), int(enb))
    for nm in input_names:
        eb, eo, enb = edge_bindings[nm]
        in_keys[nm] = _reg_buf(eb, eo, False, nbytes=int(enb))
    for nm in output_names:
        eb, eo, enb = edge_bindings[nm]
        out_keys[nm] = _reg_buf(eb, eo, True, nbytes=int(enb))
    for s_nm, d_nm, sz in writeback_pairs:
        if sz > 0:
            sb, so, _ = edge_bindings[s_nm]
            db, do, _ = edge_bindings[d_nm]
            _reg_buf(sb, so, False, nbytes=int(sz))
            _reg_buf(db, do, True, nbytes=int(sz))

    const_chunks = bytearray()
    disp_arg_specs: list[list[tuple[str, Any, bool]]] = []
    disp_read_keys: list[set[tuple[int, int]]] = []
    disp_write_keys: list[set[tuple[int, int]]] = []
    disp_ind_keys: list[tuple[int, int] | None] = []
    disp_needs_sys: list[bool] = []
    gen_slot_tables: list[tuple[tuple[Any, int], ...]] = []
    read_keys: set[tuple[int, int]] = {
        (int(edge_bindings[s][0].handle), int(edge_bindings[s][0].base_offset) + int(edge_bindings[s][1]))
        for s, _d, sz in writeback_pairs if sz > 0
    }
    for d, lk in zip(dispatches, disp_lifted):
        schema_bufs = [ak for ak, _, _ in getattr(d, "arg_schema", ()) if ak in ("buf_r", "buf_w", "buf_rw", "const_f32")]
        gen_b = getattr(d, "gen_buffer_bindings", ()) or ()
        has_gb = bool(gen_b) and len(gen_b) >= eff_gen_slots
        d_specs: list[tuple[str, Any, bool]] = []
        dr_keys: set[tuple[int, int]] = set()
        dw_keys: set[tuple[int, int]] = set()

        merged: list[tuple[int, str, Any]] = []
        for idx_b, (sl, mbuf, moff) in enumerate(d.buffer_bindings):
            merged.append((int(sl), "buf", (idx_b, mbuf, moff)))
        for sl_c, raw_c in (getattr(d, "const_bindings", ()) or ()):
            merged.append((int(sl_c), "const", bytes(raw_c)))
        merged.sort(key=lambda item: item[0])

        is_coll = d.dispatch_kind == DispatchKind.COLLECTIVE
        for bi, (sl, kind_m, payload) in enumerate(merged):
            ak_b = schema_bufs[bi] if bi < len(schema_bufs) else ("buf_w" if bi == len(merged) - 1 else "buf_r")
            if kind_m == "const":
                pad = (_align16(len(const_chunks)) - len(const_chunks))
                if pad:
                    const_chunks.extend(b"\x00" * pad)
                c_off = len(const_chunks)
                const_chunks.extend(payload if payload else b"\x00" * 16)
                d_specs.append(("const", c_off, False))
            else:
                idx_b, mbuf, moff = payload
                is_w = ak_b != "buf_r"
                is_rw = ak_b == "buf_rw"
                gen_entries: list[tuple[Any, int]] | None = None
                if has_gb:
                    g_list: list[tuple[Any, int]] = []
                    g_keys: set[tuple[int, int]] = set()
                    for g in range(eff_gen_slots):
                        match_g = next(((gb, go) for gsl, gb, go in gen_b[g] if int(gsl) == sl), (mbuf, moff))
                        g_list.append((match_g[0], int(match_g[1])))
                        gk = (int(match_g[0].handle), int(match_g[0].base_offset) + int(match_g[1]))
                        g_keys.add(gk)
                        if ak_b != "buf_w":
                            dr_keys.add(gk)
                        if is_w:
                            dw_keys.add(gk)
                        else:
                            read_keys.add(gk)
                    if len(g_keys) > 1:
                        gen_entries = g_list
                if gen_entries is not None:
                    gt_id = len(gen_slot_tables)
                    gen_slot_tables.append(tuple(gen_entries))
                    d_specs.append(("gen_buf", gt_id, is_w))
                else:
                    k = _reg_buf(mbuf, moff, is_w, is_rw=is_rw)
                    d_specs.append(("buf", k, is_w))
                    if ak_b != "buf_w":
                        dr_keys.add(k)
                    if is_w:
                        dw_keys.add(k)
                    else:
                        read_keys.add(k)
        ind_b = getattr(d, "indirect_buffer", None)
        if ind_b is not None:
            ik = _reg_buf(ind_b, int(getattr(d, "indirect_offset_bytes", 0) or 0), False)
            dr_keys.add(ik)
            read_keys.add(ik)
            disp_ind_keys.append(ik)
        else:
            disp_ind_keys.append(None)
        disp_arg_specs.append(d_specs)
        disp_read_keys.append(dr_keys)
        disp_write_keys.append(dw_keys)
        disp_needs_sys.append(is_coll)

    # Verify structural row_local alignment across all lowered dispatches; otherwise lower as tile_replicated.
    if not dom_part:
        eff_split = DomainSplitMode.NONE
    else:
        can_rl = (kernel_plan.domain_split_mode == DomainSplitMode.ROW_LOCAL)
        if can_rl:
            for d, lk, ind_k, need_sys in zip(dispatches, disp_lifted, disp_ind_keys, disp_needs_sys):
                if ind_k is not None or need_sys:
                    can_rl = False
                    break
                sys_n = [sk for sk, _ in lk.sys_kinds]
                gx_d, gy_d, gz_d = max(1, int(d.grid[0])), max(1, int(d.grid[1])), max(1, int(d.grid[2]))
                op_wg_d = max(1, int(d.threadgroup[0]) * int(d.threadgroup[1]) * int(d.threadgroup[2]))
                if "gid_u2" in sys_n:
                    can_rl = False
                    break
                if "gid_u1" in sys_n:
                    if ((gx_d * op_wg_d) % n_doms) != 0:
                        can_rl = False
                        break
                elif (gx_d % n_doms) != 0 or gz_d != 1:
                    can_rl = False
                    break
        if can_rl:
            for nm in output_names:
                nb_o = int(edge_bindings[nm][2])
                if nb_o > 0 and (nb_o % (n_doms * line_b)) != 0:
                    can_rl = False
                    break
        if can_rl:
            for _s, _d, sz in writeback_pairs:
                if sz <= 0 or _s == _d:
                    continue
                if (int(sz) % (n_doms * line_b)) != 0:
                    can_rl = False
                    break
                _sb, _so, _ = edge_bindings[_s]
                _db, _do, _ = edge_bindings[_d]
                _sa = int(_sb.base_offset) + int(_so)
                _da = int(_db.base_offset) + int(_do)
                if _intervals_overlap(((int(_sb.handle), _sa, _sa + int(sz)),), ((int(_db.handle), _da, _da + int(sz)),)):
                    can_rl = False
                    break
        eff_split = DomainSplitMode.ROW_LOCAL if can_rl else DomainSplitMode.TILE_REPLICATED

    need_slc_stores = (eff_split == DomainSplitMode.TILE_REPLICATED) and (not intra_inv)
    if need_slc_stores and any(d.effects.cooperative_store for d in dispatches):
        return None

    # Identify interior cross-domain keys (written by an earlier op and read by a later op) for per-domain L2 replicas
    xd_interior_keys: list[tuple[int, int]] = []
    if need_slc_stores:
        seen_written: set[tuple[int, int]] = set()
        for dr_keys, dw_keys in zip(disp_read_keys, disp_write_keys):
            for rk in sorted(seen_written & dr_keys):
                if (rk not in dw_keys) and buf_key_nbytes.get(rk, 0) > 0 and rk not in xd_interior_keys:
                    xd_interior_keys.append(rk)
            seen_written.update(dw_keys)

    in_mirrors: list[tuple[str, int]] = []
    in_mirror_is_dom_rep: dict[str, bool] = {}
    key_to_mirror: dict[tuple[int, int], str] = {}
    for nm in input_names:
        k = in_keys[nm]
        nb = int(edge_bindings[nm][2])
        if (k in read_keys or nm in out_keys) and nb > 0:
            sym = f"%L2IN{len(in_mirrors)}"
            in_mirrors.append((nm, max(16, nb)))
            key_to_mirror[k] = sym
            row_sliced_ok = True
            for d_i, lk_i, d_sp_i, dr_i in zip(dispatches, disp_lifted, disp_arg_specs, disp_read_keys):
                if k not in dr_i:
                    continue
                is_gid_disp = any(sk in ("gid_u1", "gid_u2") for sk, _ in lk_i.sys_kinds)
                if is_gid_disp:
                    max_disp_nb = max((int(edge_bindings[en][2]) for en in edge_bindings if (int(edge_bindings[en][0].handle), int(edge_bindings[en][0].base_offset) + int(edge_bindings[en][1])) in dr_i), default=nb)
                    if nb != max_disp_nb:
                        row_sliced_ok = False
                        break
                else:
                    for bi_c, (ka_c, va_c, is_w_c) in enumerate(d_sp_i):
                        if ka_c == "buf" and va_c == k and (not is_w_c) and bi_c != 0:
                            row_sliced_ok = False
                            break
                    if not row_sliced_ok:
                        break
            use_rep = dom_part and (not intra_inv) and (eff_split == DomainSplitMode.TILE_REPLICATED or (not row_sliced_ok) or (nb % (n_doms * line_b)) != 0)
            in_mirror_is_dom_rep[nm] = use_rep

    # Top-level Metal slots: ALWAYS <= 4 (0=CTRL, 1=PTR_TAB, 2=RING_IN?, 3=RING_OUT?)
    bindings = [MegaBinding(MegaBindingRole.CONTROL, 0), MegaBinding(MegaBindingRole.POINTER_TABLE, 1)]
    dyn_args: list[tuple[str, str, str]] = [("buf_rw", "i32", "CTRL"), ("const_buf", "i64", "PTR_TAB")]
    if input_names:
        bindings.append(MegaBinding(MegaBindingRole.RING_IN, len(bindings)))
        dyn_args.append(("buf_r", "u8", "RING_IN"))
    if output_names:
        bindings.append(MegaBinding(MegaBindingRole.RING_OUT, len(bindings)))
        dyn_args.append(("buf_rw", "u8", "RING_OUT"))
    dyn_args.extend([("tid", "", "tid"), ("group_u2", "", "group")])

    # Assign unbounded GPU pointer-table indices (encoded as slot = PTR_TAB_SLOT_BASE + tidx)
    bound_bufs: list[tuple[int, Any, int]] = []
    pt_loads: list[tuple[str, int, int, bool]] = []  # (sym, tidx, proven_align, is_const_slab)
    dom_pt_loads: list[tuple[str, int, int]] = []  # (sym, base_t, proven_align)
    domain_replica_edges: list[tuple[str, int, int]] = []
    buf_key_align: dict[tuple[int, int], int] = {}
    buf_key_intervals: dict[tuple[int, int], tuple[tuple[int, int, int], ...]] = {}
    pt_next = 0
    for ki, key in enumerate(buf_key_order):
        tidx = pt_next
        pt_next += 1
        mbuf, moff = buf_key_obj[key]
        bound_bufs.append((PTR_TAB_SLOT_BASE + tidx, mbuf, moff))
        al_k = _proven_ptr_align(int(mbuf.base_offset), int(moff))
        buf_key_align[key] = al_k
        nb_k = int(buf_key_nbytes.get(key, 0))
        abs_o = int(mbuf.base_offset) + int(moff)
        buf_key_intervals[key] = ((int(mbuf.handle), abs_o, abs_o + nb_k) if nb_k > 0 else (int(mbuf.handle), 0, 1 << 62),)
        pt_loads.append((f"%B{ki}", tidx, al_k, False))
    l2_mirror_slots: list[tuple[int, str]] = []
    mirror_intervals: dict[str, tuple[tuple[int, int, int], ...]] = {}
    for mi, (nm, nb_m) in enumerate(in_mirrors):
        msym_i = f"%L2IN{mi}"
        mirror_intervals[msym_i] = ((-(1000 + mi), 0, max(16, int(nb_m))),)
        if in_mirror_is_dom_rep.get(nm, False):
            base_t = pt_next
            rep_id = f"__in_{nm}"
            domain_replica_edges.append((rep_id, max(16, nb_m), n_doms))
            for d_i in range(n_doms):
                bindings.append(MegaBinding(MegaBindingRole.REPLICA, PTR_TAB_SLOT_BASE + base_t + d_i, f"{rep_id}@{d_i}"))
            pt_next += n_doms
            dom_pt_loads.append((msym_i, base_t, 256))
        else:
            tidx = pt_next
            pt_next += 1
            bindings.append(MegaBinding(MegaBindingRole.MIRROR, PTR_TAB_SLOT_BASE + tidx, nm))
            l2_mirror_slots.append((PTR_TAB_SLOT_BASE + tidx, nm))
            pt_loads.append((msym_i, tidx, 256, False))
    key_to_dom_rep: dict[tuple[int, int], tuple[str, int]] = {}
    dom_rep_intervals: dict[str, tuple[tuple[int, int, int], ...]] = {}
    for ri, rk in enumerate(xd_interior_keys):
        nb_r = max(16, int(buf_key_nbytes[rk]))
        base_t = pt_next
        rep_id = f"__xd_{ri}"
        rsym = f"%DREP{ri}"
        dom_rep_intervals[rsym] = ((-(2000 + ri), 0, nb_r),)
        domain_replica_edges.append((rep_id, nb_r, n_doms))
        for d_i in range(n_doms):
            bindings.append(MegaBinding(MegaBindingRole.REPLICA, PTR_TAB_SLOT_BASE + base_t + d_i, f"{rep_id}@{d_i}"))
        pt_next += n_doms
        dom_pt_loads.append((rsym, base_t, 256))
        key_to_dom_rep[rk] = (rsym, nb_r)
    const_slab_slot = -1
    if const_chunks:
        tidx = pt_next
        pt_next += 1
        const_slab_slot = PTR_TAB_SLOT_BASE + tidx
        pt_loads.append(("%CONST_SLAB", tidx, 256, True))
    gen_slot_base_tidx: list[int] = []
    gen_slot_aligns: list[int] = []
    gen_slot_intervals: list[tuple[tuple[int, int, int], ...]] = []
    for g_entries in gen_slot_tables:
        base_t = pt_next
        gen_slot_base_tidx.append(base_t)
        g_al = 256
        g_ivs: list[tuple[int, int, int]] = []
        for g_i, (gb, go) in enumerate(g_entries):
            bound_bufs.append((PTR_TAB_SLOT_BASE + base_t + g_i, gb, go))
            g_al = min(g_al, _proven_ptr_align(int(gb.base_offset), int(go)))
            g_abs = int(gb.base_offset) + int(go)
            g_nb = max(0, int(getattr(gb, "nbytes", 0)) - int(go))
            g_ivs.append((int(gb.handle), g_abs, g_abs + g_nb) if g_nb > 0 else (int(gb.handle), 0, 1 << 62))
        gen_slot_aligns.append(g_al)
        gen_slot_intervals.append(tuple(g_ivs))
        pt_next += len(g_entries)

    # 3. Ring slot layouts
    in_slot_offsets: list[tuple[str, int, int]] = []
    cur_off = 0
    for nm in input_names:
        nb = int(edge_bindings[nm][2])
        in_slot_offsets.append((nm, cur_off, nb))
        cur_off += _align16(max(16, nb))
    in_slot_stride = max(16, cur_off)

    out_slot_offsets: list[tuple[str, int, int]] = []
    out_off_map: dict[str, tuple[int, int]] = {}
    cur_off = 0
    for nm in output_names:
        nb = int(edge_bindings[nm][2])
        out_slot_offsets.append((nm, cur_off, nb))
        out_off_map[nm] = (cur_off, nb)
        cur_off += _align16(max(16, nb))
    out_slot_stride = max(16, cur_off)

    # Metadata allocator for megakernel-owned !alias.scope, !noalias, and !range nodes (IDs 200..399+)
    extra_md_defs: list[str] = []
    md_next = [200]

    def _alloc_md(expr_tpl: str) -> int:
        mid_v = md_next[0]
        md_next[0] = mid_v + 1
        expr = expr_tpl.replace("{self}", str(mid_v))
        extra_md_defs.append(f"!{mid_v} = {expr}")
        return mid_v

    def _alloc_pair_scopes(tag_s: str) -> tuple[str, str, tuple[int, int]]:
        dom_id = _alloc_md(f'distinct !{{!{{self}}, !"mega_cpy_{tag_s}"}}')
        s_src = _alloc_md(f'distinct !{{!{{self}}, !{dom_id}, !"src"}}')
        s_dst = _alloc_md(f'distinct !{{!{{self}}, !{dom_id}, !"dst"}}')
        l_src = _alloc_md(f"!{{!{s_src}}}")
        l_dst = _alloc_md(f"!{{!{s_dst}}}")
        return f", !alias.scope !{l_src}, !noalias !{l_dst}", f", !alias.scope !{l_dst}, !noalias !{l_src}", (l_src, l_dst)

    # Identify all physical intervals ever written across the megakernel (to prove immutable read-only buffers)
    written_intervals: list[tuple[int, int, int]] = []
    for key_w, is_w in buf_key_is_write.items():
        if is_w and key_w in buf_key_intervals:
            written_intervals.extend(buf_key_intervals[key_w])
    for dw_s in disp_write_keys:
        for kw in dw_s:
            if kw in buf_key_intervals:
                written_intervals.extend(buf_key_intervals[kw])
    for nm_in in input_names:
        k_in = in_keys[nm_in]
        if k_in in buf_key_intervals:
            written_intervals.extend(buf_key_intervals[k_in])

    def _spec_arg_intervals(kind_a: str, val_a: Any, is_w_arg: bool) -> tuple[tuple[tuple[int, int, int], ...], bool]:
        if kind_a == "const":
            co = int(val_a)
            return (((-3000, co, co + 16),), True)
        if kind_a == "gen_buf":
            return (gen_slot_intervals[int(val_a)], False)
        if (not is_w_arg) and val_a in key_to_dom_rep:
            rsym = key_to_dom_rep[val_a][0]
            return (dom_rep_intervals[rsym], False)
        if val_a in key_to_mirror:
            msym = key_to_mirror[val_a]
            return (mirror_intervals[msym], False)
        ivs = buf_key_intervals.get(val_a, ((-9999, 0, 1 << 62),))
        is_imm = (not is_w_arg) and (not _intervals_overlap(ivs, written_intervals))
        return (ivs, is_imm)

    # 4. Module-level decls: aliased TG-SRAM (max alignment preserved) + alias-specialized lifted helpers
    max_tg_align = max([16] + [lk.max_tg_align for lk in lifted_by_key.values()])
    any_strict_ieee = any(d.effects.strict_ieee for d in dispatches)
    tg_sym = f"@{kernel_name}_tg"
    top_decls: list[str] = [
        f"@{kernel_name}_abort_sm = internal unnamed_addr addrspace(3) global [1 x i32] undef, align 4",
    ]
    if n_tgs == 1:
        top_decls.append(f"@{kernel_name}_sm_cmd = internal unnamed_addr addrspace(3) global [2 x i32] undef, align 4")
    if any_worksteal and wg_size > cu.warp_size:
        top_decls.append(f"@{kernel_name}_wtile = internal unnamed_addr addrspace(3) global [1 x i32] undef, align 4")
    dom_sm_sym = f"@{kernel_name}_dom_sm" if (use_hw_probe and wg_size > cu.warp_size) else ""
    if dom_sm_sym:
        top_decls.append(f"{dom_sm_sym} = internal unnamed_addr addrspace(3) global [3 x i32] undef, align 4")
    if max_sram > 0:
        top_decls.append(f"{tg_sym} = internal unnamed_addr addrspace(3) global [{max_sram} x i8] undef, align {max_tg_align}")

    base_lifted_ir: dict[str, tuple[str, str]] = {}
    for lidx, lk in enumerate(lifted_by_key.values()):
        mpfx = lk.module_prefix
        bir = _rewrite_tg_refs(lk.body_ir, lk.tg_arrays, tg_sym, max_sram)
        if mpfx.strip():
            for gm in re.finditer(r"(?m)^(@[A-Za-z0-9_.$]+)\s*=", mpfx):
                gsym = gm.group(1)
                if not gsym.startswith("@llvm."):
                    new_g = f"{gsym}_lk{lidx}"
                    pat = re.compile(re.escape(gsym) + r"(?![A-Za-z0-9_.$])")
                    mpfx = pat.sub(new_g, mpfx)
                    bir = pat.sub(new_g, bir)
            top_decls.append(mpfx)
        base_lifted_ir[lk.helper_name] = (bir, f"k{lidx}")

    spec_helper_name: dict[tuple[str, frozenset[tuple[int, int]], frozenset[int]], str] = {}
    disp_helper_names: list[str] = []
    for di, (lk, d_specs) in enumerate(zip(disp_lifted, disp_arg_specs)):
        arg_ivs: list[tuple[tuple[int, int, int], ...]] = []
        imm_set: set[int] = set()
        for bi, (ka, va, iw) in enumerate(d_specs):
            ivs, is_imm = _spec_arg_intervals(ka, va, iw)
            arg_ivs.append(ivs)
            if is_imm:
                imm_set.add(bi)
        disj: set[tuple[int, int]] = set()
        for i in range(len(arg_ivs)):
            for j in range(i + 1, len(arg_ivs)):
                if not _intervals_overlap(arg_ivs[i], arg_ivs[j]):
                    disj.add((i, j))
        disj_f = frozenset(disj)
        imm_f = frozenset(imm_set)
        skey = (lk.helper_name, disj_f, imm_f)
        hname = spec_helper_name.get(skey)
        if hname is None:
            sidx = len(spec_helper_name)
            hname = lk.helper_name if not any(k[0] == lk.helper_name for k in spec_helper_name) else f"{lk.helper_name}_a{sidx}"
            spec_helper_name[skey] = hname
            base_bir, ktag = base_lifted_ir[lk.helper_name]
            bir_s = base_bir if hname == lk.helper_name else base_bir.replace(f"@{lk.helper_name}(", f"@{hname}(", 1)
            bir_s = _annotate_helper_alias_scopes(bir_s, lk.buf_param_names, disj_f, imm_f, _alloc_md, f"mega_op_{hname}")
            if need_slc_stores:
                bir_s = _rewrite_cross_die_global_stores(bir_s, f"{ktag}_{sidx}", coh_volatile=coh_vol)
            top_decls.append(bir_s)
        disp_helper_names.append(hname)

    # 5. Hoist dynamic allocas ONCE into megakernel entry: (reused across all ops & steps)
    max_ha_counts: dict[tuple[str, int], int] = {}
    for lk in lifted_by_key.values():
        cnts: dict[tuple[str, int], int] = {}
        for sfn, al in lk.hoisted_allocas:
            cnts[(sfn, al)] = cnts.get((sfn, al), 0) + 1
        for k_ha, c_ha in cnts.items():
            max_ha_counts[k_ha] = max(max_ha_counts.get(k_ha, 0), c_ha)

    entry_ir: list[str] = [
        f"  %p_smabort = getelementptr inbounds [1 x i32], [1 x i32] addrspace(3)* @{kernel_name}_abort_sm, i64 0, i64 0\n",
    ]
    if max_sram > 0:
        entry_ir.append(
            f"  %__m_tg_base = getelementptr inbounds [{max_sram} x i8], [{max_sram} x i8] addrspace(3)* {tg_sym}, i64 0, i64 0\n"
        )
    if n_tgs == 1:
        entry_ir.append(
            f"  %p_smcmd = getelementptr inbounds [2 x i32], [2 x i32] addrspace(3)* @{kernel_name}_sm_cmd, i64 0, i64 0\n"
            f"  %p_smslot = getelementptr inbounds [2 x i32], [2 x i32] addrspace(3)* @{kernel_name}_sm_cmd, i64 0, i64 1\n"
        )
    if any_worksteal and wg_size > cu.warp_size:
        entry_ir.append(
            f"  %p_wtile = getelementptr inbounds [1 x i32], [1 x i32] addrspace(3)* @{kernel_name}_wtile, i64 0, i64 0\n"
        )
    sz_fn_var: dict[str, str] = {}
    ha_pool: dict[tuple[str, int], list[str]] = {}
    for sfn_i, (sfn, al) in enumerate(sorted(max_ha_counts)):
        if sfn not in sz_fn_var:
            sv = f"%__msz_{len(sz_fn_var)}"
            sz_fn_var[sfn] = sv
            entry_ir.append(f"  {sv} = tail call i64 {sfn}() #11\n")
        sv = sz_fn_var[sfn]
        ha_pool[(sfn, al)] = []
        for idx_a in range(max_ha_counts[(sfn, al)]):
            av = f"%__mha_{sfn_i}_{idx_a}"
            ha_pool[(sfn, al)].append(av)
            entry_ir.append(f"  {av} = alloca i8, i64 {sv}, align {al}\n")

    for psym, tidx, al_p, is_cslab in pt_loads:
        ptr_as = "addrspace(2)*" if is_cslab else "addrspace(1)*"
        assume_al = (
            f'  call void @llvm.assume(i1 true) [ "align"(i8 {ptr_as} {psym}, i64 {al_p}) ]\n'
            if al_p >= 4 else ""
        )
        entry_ir.append(
            f"  %ptp_{tidx} = getelementptr inbounds i64, i64 addrspace(2)* %PTR_TAB, i64 {tidx}\n"
            f"  %ptv_{tidx} = load i64, i64 addrspace(2)* %ptp_{tidx}, align 8, !invariant.load !10\n"
            f"  {psym} = inttoptr i64 %ptv_{tidx} to i8 {ptr_as}\n{assume_al}"
        )

    probe_range_mds = (
        (_alloc_md("!{i32 0, i32 2}"), _alloc_md(f"!{{i32 0, i32 {max(1, n_tgs)}}}"), _alloc_md(f"!{{i32 1, i32 {max(2, n_tgs + 1)}}}"))
        if use_hw_probe else (0, 0, 0)
    )
    if is_multi_disp:
        dom_idx_ir = (
            "  %dom_id = add i32 %__md_dom_id, 0\n"
            "  %dom_id64 = zext i32 %dom_id to i64\n"
            "  %local_tg = add i32 %__md_raw_tg, 0\n"
            "  %dom_tgs = add i32 %__md_dom_tgs, 0\n"
            f"  %__e_dom_ok = icmp ult i32 %dom_id, {n_doms}\n  call void @llvm.assume(i1 %__e_dom_ok)\n"
            "  %__e_ltg_ok = icmp ult i32 %local_tg, %dom_tgs\n  call void @llvm.assume(i1 %__e_ltg_ok)\n"
            f"  %dom_threads = mul nuw i32 %dom_tgs, {wg_size}\n"
            f"  %__dp_dg = mul nuw i32 %local_tg, {wg_size}\n"
            "  %dom_tid = add nuw i32 %__dp_dg, %tid\n"
        )
    else:
        dom_idx_ir = (
            _emit_domain_index_ir(pl, n_doms, dom_tgs, wg_size, simd_width=cu.warp_size, grid_tgs=n_tgs, dom_sm_sym=dom_sm_sym, dom_counts=dom_counts, range_mds=probe_range_mds)
            + f"  %__e_dom_ok = icmp ult i32 %dom_id, {n_doms}\n  call void @llvm.assume(i1 %__e_dom_ok)\n"
            + f"  %__e_ltg_ok = icmp ult i32 %local_tg, {dom_tgs_ref}\n  call void @llvm.assume(i1 %__e_ltg_ok)\n"
        ) if dom_part else ""
    dom_bar_ptrs_ir = (
        "  %__db_off = mul nuw i64 %dom_id64, 64\n"
        "  %__db_c = add nuw i64 2048, %__db_off\n"
        "  %__db_s = add nuw i64 %__db_c, 32\n"
        "  %p_dbc = getelementptr inbounds i32, i32 addrspace(1)* %CTRL, i64 %__db_c\n"
        "  %p_dbs = getelementptr inbounds i32, i32 addrspace(1)* %CTRL, i64 %__db_s\n"
        if dom_part else ""
    )
    dom_pt_ir = "".join(
        f"  %dpt_i_{base_t} = add nuw i64 {base_t}, %dom_id64\n"
        f"  %dpt_p_{base_t} = getelementptr inbounds i64, i64 addrspace(2)* %PTR_TAB, i64 %dpt_i_{base_t}\n"
        f"  %dpt_v_{base_t} = load i64, i64 addrspace(2)* %dpt_p_{base_t}, align 8, !invariant.load !10\n"
        f"  {dsym} = inttoptr i64 %dpt_v_{base_t} to i8 addrspace(1)*\n"
        f'  call void @llvm.assume(i1 true) [ "align"(i8 addrspace(1)* {dsym}, i64 {al_d}) ]\n'
        for dsym, base_t, al_d in dom_pt_loads
    )

    tg_extract_ir = (
        "  %__md_raw_tg = extractelement <2 x i32> %group, i64 0\n"
        "  %__e_tg_ok = icmp ult i32 %__md_raw_tg, %__md_dom_tgs\n"
        "  call void @llvm.assume(i1 %__e_tg_ok)\n"
        "  %tg_id = add nuw i32 %__md_raw_tg, %__md_tg_off\n"
        if is_multi_disp else
        f"  %tg_id = extractelement <2 x i32> %group, i64 0\n"
        f"  %__e_tg_ok = icmp ult i32 %tg_id, {n_tgs}\n"
        f"  call void @llvm.assume(i1 %__e_tg_ok)\n"
    )
    entry_ir.append(
        f"{tg_extract_ir}"
        f"  %__e_tid_ok = icmp ult i32 %tid, {wg_size}\n"
        f"  call void @llvm.assume(i1 %__e_tid_ok)\n"
        f"  %gid_b = mul nuw i32 %tg_id, {wg_size}\n"
        f"  %gid = add nuw i32 %gid_b, %tid\n"
        f"  %lane = and i32 %tid, 31\n"
        f"  %sg = lshr i32 %tid, 5\n"
        f"  %is_ltg = icmp eq i32 %tg_id, 0\n  %is_t0 = icmp eq i32 %tid, 0\n  %is_g0 = and i1 %is_ltg, %is_t0\n"
        f"  %p_go = getelementptr inbounds i32, i32 addrspace(1)* %CTRL, i64 0\n"
        f"  %p_done = getelementptr inbounds i32, i32 addrspace(1)* %CTRL, i64 32\n"
        f"  %p_bcnt = getelementptr inbounds i32, i32 addrspace(1)* %CTRL, i64 64\n"
        f"  %p_bsense = getelementptr inbounds i32, i32 addrspace(1)* %CTRL, i64 96\n"
        f"  %p_cmd = getelementptr inbounds i32, i32 addrspace(1)* %CTRL, i64 128\n"
        f"  %p_aslot = getelementptr inbounds i32, i32 addrspace(1)* %CTRL, i64 160\n"
        f"  %p_cbdone = getelementptr inbounds i32, i32 addrspace(1)* %CTRL, i64 192\n"
        f"  %p_cbep = getelementptr inbounds i32, i32 addrspace(1)* %CTRL, i64 224\n"
        f"  %p_hb = getelementptr inbounds i32, i32 addrspace(1)* %CTRL, i64 {MEGA_CTRL_HB_IDX}\n"
        f"  %p_abort = getelementptr inbounds i32, i32 addrspace(1)* %CTRL, i64 {MEGA_CTRL_ABORT_IDX}\n"
        f"{dom_idx_ir}{dom_bar_ptrs_ir}{dom_pt_ir}"
    )
    entry_ir.append(
        f"  br i1 %is_t0, label %entry_achk, label %entry_ajoin\n"
        f"entry_achk:\n"
        f"  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9\n"
        f"  %entry_av = call i32 @air.load.system_coherent.volatile.i32.p1i32(i32 addrspace(1)* noundef align 4 %p_abort) #9\n"
        f"  store i32 %entry_av, i32 addrspace(3)* %p_smabort, align 4\n"
        f"  br label %entry_ajoin\n"
        f"entry_ajoin:\n"
        f"  call void @air.wg.barrier(i32 3, i32 1) #15\n"
        f"  %entry_sma = load i32, i32 addrspace(3)* %p_smabort, align 4\n"
        f"  %entry_bad = icmp ne i32 %entry_sma, 0\n"
        f"  br i1 %entry_bad, label %exit_abort, label %step_hdr\n"
    )

    # 6. Phase 1: SLC input ingest -> domain-private or single-domain L2 mirror
    ingest_parts: list[str] = []
    cur_sense = "%sense_w"
    cur_dsense = "%dsense"
    cur_prev = "step_work"
    if in_mirrors:
        for ii, (nm, roff, nb) in enumerate(in_slot_offsets):
            k_in = in_keys[nm]
            if k_in not in key_to_mirror or nb <= 0:
                continue
            dsym = buf_key_to_sym[k_in]
            msym = key_to_mirror[k_in]
            ingest_parts.append(
                f"  %in_rbase_{ii} = mul i64 %slot64, {in_slot_stride}\n"
                f"  %in_roff_{ii} = add i64 %in_rbase_{ii}, {roff}\n"
                f"  %in_r_{ii} = getelementptr inbounds i8, i8 addrspace(1)* %RING_IN, i64 %in_roff_{ii}\n"
                f"  %in_src_{ii} = select i1 %is_direct, i8 addrspace(1)* {dsym}, i8 addrspace(1)* %in_r_{ii}\n"
            )
            in_al = min(buf_key_align.get(k_in, 1), _proven_ptr_align(in_slot_stride), _proven_ptr_align(roff))
            ing_s_md, ing_d_md, ing_decls = _alloc_pair_scopes(f"ing_{ii}")
            if dom_part and (not intra_inv):
                if in_mirror_is_dom_rep.get(nm, False):
                    cpy_ir, cur_prev = _emit_bulk_copy_ir(
                        f"ing_{ii}", f"%in_src_{ii}", msym, nb, dom_threads_ref,
                        src_slc=True, dst_slc=False, prev_lbl=cur_prev, tid_var="%dom_tid", coh_volatile=coh_vol,
                        src_align=in_al, dst_align=256, src_scope_md=ing_s_md, dst_scope_md=ing_d_md, decl_mds=ing_decls,
                    )
                else:
                    slice_b = nb // n_doms
                    sl_al = _proven_ptr_align(slice_b)
                    ingest_parts.append(f"  %in_doff_{ii} = mul nuw i64 %dom_id64, {slice_b}\n")
                    cpy_ir, cur_prev = _emit_bulk_copy_ir(
                        f"ing_{ii}", f"%in_src_{ii}", msym, slice_b, dom_threads_ref,
                        src_slc=True, dst_slc=False, prev_lbl=cur_prev,
                        tid_var="%dom_tid", base_off_var=f"%in_doff_{ii}", coh_volatile=coh_vol,
                        src_align=min(in_al, sl_al), dst_align=min(256, sl_al), src_scope_md=ing_s_md, dst_scope_md=ing_d_md, decl_mds=ing_decls,
                    )
            else:
                cpy_ir, cur_prev = _emit_bulk_copy_ir(
                    f"ing_{ii}", f"%in_src_{ii}", msym, nb, total_threads,
                    src_slc=True, dst_slc=False, prev_lbl=cur_prev, coh_volatile=coh_vol,
                    src_align=in_al, dst_align=256, src_scope_md=ing_s_md, dst_scope_md=ing_d_md, decl_mds=ing_decls,
                )
            ingest_parts.append(cpy_ir)
        if dom_part and (not intra_inv):
            ingest_parts.append(_emit_grid_barrier(
                "bar_ing", cur_dsense, "%dsense_ing", dom_tgs_ref,
                cross_die=False, bcnt_ptr="%p_dbc", bsense_ptr="%p_dbs",
            ))
            cur_dsense = "%dsense_ing"
        else:
            ingest_parts.append(_emit_grid_barrier("bar_ing", cur_sense, "%sense_ing", n_tgs, cross_die=cross_die))
            cur_sense = "%sense_ing"

    # 7. Phase 2: Call each lifted dispatch helper inside a persistent grid/domain loop
    op_irs: list[str] = []
    written_since_bar: set[tuple[int, int]] = set()
    read_since_bar: set[tuple[int, int]] = set()
    pending_dom_pulls: set[tuple[int, int]] = set()
    pending_wctrs: list[str] = []
    pending_dom_wctrs: list[str] = []

    def _keys_overlap(ks_a: set[tuple[int, int]], ks_b: set[tuple[int, int]]) -> bool:
        if ks_a & ks_b:
            return True
        for h1, o1 in ks_a:
            n1 = max(1, int(buf_key_nbytes.get((h1, o1), 0) or 1))
            e1 = o1 + n1
            for h2, o2 in ks_b:
                if h1 == h2:
                    n2 = max(1, int(buf_key_nbytes.get((h2, o2), 0) or 1))
                    if o1 < o2 + n2 and o2 < e1:
                        return True
        return False

    for di, (d, lk, d_specs, dr_keys, dw_keys, ind_k, is_sub_wg, need_sys) in enumerate(
        zip(dispatches, disp_lifted, disp_arg_specs, disp_read_keys, disp_write_keys, disp_ind_keys, disp_is_sub_wg, disp_needs_sys)
    ):
        pre_bar_ir = ""
        dep_hit = _keys_overlap(written_since_bar, dr_keys | dw_keys) or _keys_overlap(read_since_bar, dw_keys)
        pull_needed = sorted(pending_dom_pulls & dr_keys) if need_slc_stores else []
        if dep_hit or (need_sys and (written_since_bar or read_since_bar or pending_wctrs or pending_dom_wctrs)):
            if dom_part and eff_split == DomainSplitMode.ROW_LOCAL and (not need_sys):
                pre_ds = f"%dsense_pre_{di}"
                pre_bar_ir = _emit_grid_barrier(
                    f"bar_pre_{di}", cur_dsense, pre_ds, dom_tgs_ref,
                    cross_die=False, reset_ptrs=pending_dom_wctrs, bcnt_ptr="%p_dbc", bsense_ptr="%p_dbs",
                )
                cur_dsense = pre_ds
                written_since_bar.clear()
                read_since_bar.clear()
                pending_dom_wctrs.clear()
            else:
                dom_rst_ir = ""
                if pending_dom_wctrs:
                    pre_ds_r = f"%dsense_rst_{di}"
                    dom_rst_ir = _emit_grid_barrier(
                        f"bar_drst_{di}", cur_dsense, pre_ds_r, dom_tgs_ref,
                        cross_die=False, reset_ptrs=pending_dom_wctrs, bcnt_ptr="%p_dbc", bsense_ptr="%p_dbs",
                    )
                    cur_dsense = pre_ds_r
                    pending_dom_wctrs.clear()
                pre_sense = f"%sense_pre_{di}"
                pre_bar_ir = dom_rst_ir + _emit_grid_barrier(
                    f"bar_pre_{di}", cur_sense, pre_sense, n_tgs,
                    sys_flush=(need_sys or need_slc_stores), cross_die=cross_die, reset_ptrs=pending_wctrs,
                )
                cur_sense = pre_sense
                written_since_bar.clear()
                read_since_bar.clear()
                pending_wctrs.clear()
        if pull_needed:
            pull_prev = f"bar_pre_{di}_cont" if pre_bar_ir else f"op_{di}"
            pull_ir_parts: list[str] = []
            for pk_i, rk in enumerate(pull_needed):
                rsym, nb_r = key_to_dom_rep[rk]
                p_s_md, p_d_md, p_decls = _alloc_pair_scopes(f"pull_{di}_{pk_i}")
                p_ir, pull_prev = _emit_bulk_copy_ir(
                    f"pull_{di}_{pk_i}", buf_key_to_sym[rk], rsym, nb_r, dom_threads_ref,
                    src_slc=True, dst_slc=False, prev_lbl=pull_prev, tid_var="%dom_tid", coh_volatile=coh_vol,
                    src_align=buf_key_align.get(rk, 1), dst_align=256, src_scope_md=p_s_md, dst_scope_md=p_d_md, decl_mds=p_decls,
                )
                pull_ir_parts.append(p_ir)
            pull_ds = f"%dsense_pull_{di}"
            pull_ir_parts.append(_emit_grid_barrier(
                f"bar_pull_{di}", cur_dsense, pull_ds, dom_tgs_ref,
                cross_die=False, bcnt_ptr="%p_dbc", bsense_ptr="%p_dbs",
            ))
            cur_dsense = pull_ds
            pre_bar_ir += "".join(pull_ir_parts)
            pending_dom_pulls.difference_update(pull_needed)
        cast_lines: list[str] = []
        buf_call_args: list[str] = []
        hname_di = disp_helper_names[di]
        for bi, ((kind_a, val_a, is_w_arg), lty) in enumerate(zip(d_specs, lk.buf_llvm_tys)):
            if kind_a == "const":
                raw_sym = f"%d{di}_cb{bi}"
                cast_lines.append(f"  {raw_sym} = getelementptr inbounds i8, i8 addrspace(2)* %CONST_SLAB, i64 {int(val_a)}\n")
                raw_as = "addrspace(2)*"
            elif kind_a == "gen_buf":
                gt_i = int(val_a)
                base_t = gen_slot_base_tidx[gt_i]
                g_al = gen_slot_aligns[gt_i]
                raw_sym = f"%d{di}_gb{bi}"
                g_assume = f'  call void @llvm.assume(i1 true) [ "align"(i8 addrspace(1)* {raw_sym}, i64 {g_al}) ]\n' if g_al >= 4 else ""
                cast_lines.append(
                    f"  %d{di}_gi{bi} = add nuw i64 {base_t}, %slot64\n"
                    f"  %d{di}_gp{bi} = getelementptr inbounds i64, i64 addrspace(2)* %PTR_TAB, i64 %d{di}_gi{bi}\n"
                    f"  %d{di}_gv{bi} = load i64, i64 addrspace(2)* %d{di}_gp{bi}, align 8, !invariant.load !10\n"
                    f"  {raw_sym} = inttoptr i64 %d{di}_gv{bi} to i8 addrspace(1)*\n{g_assume}"
                )
                raw_as = "addrspace(1)*"
            else:
                if (not is_w_arg) and val_a in key_to_dom_rep:
                    raw_sym = key_to_dom_rep[val_a][0]
                else:
                    raw_sym = key_to_mirror.get(val_a, buf_key_to_sym[val_a])
                raw_as = "addrspace(1)*"
            if lty == f"i8 {raw_as}":
                buf_call_args.append(f"i8 {raw_as} {raw_sym}")
            elif raw_as in lty:
                csym = f"%d{di}_b{bi}"
                cast_lines.append(f"  {csym} = bitcast i8 {raw_as} {raw_sym} to {lty}\n")
                buf_call_args.append(f"{lty} {csym}")
            else:
                csym = f"%d{di}_b{bi}"
                cast_lines.append(f"  {csym} = addrspacecast i8 {raw_as} {raw_sym} to {lty}\n")
                buf_call_args.append(f"{lty} {csym}")

        ha_used: dict[tuple[str, int], int] = {}
        ha_call_args: list[str] = []
        for sfn, al in lk.hoisted_allocas:
            idx_u = ha_used.get((sfn, al), 0)
            ha_used[(sfn, al)] = idx_u + 1
            ha_call_args.append(f"i8* {ha_pool[(sfn, al)][idx_u]}")

        gx, gy, gz = max(1, int(d.grid[0])), max(1, int(d.grid[1])), max(1, int(d.grid[2]))
        op_wg = max(1, int(d.threadgroup[0]) * int(d.threadgroup[1]) * int(d.threadgroup[2]))
        sys_names = [sk for sk, _ in lk.sys_kinds]

        if "gid_u1" in sys_names:
            tot_g = gx * op_wg
            call_args = list(buf_call_args)
            for sk, lty in lk.sys_kinds:
                call_args.append(f"{lty} %d{di}_i" if sk == "gid_u1" else f"{lty} %{sk}")
            call_args.extend(ha_call_args)
            if dom_part:
                if eff_split == DomainSplitMode.ROW_LOCAL:
                    dom_tot = tot_g // n_doms
                    cast_lines.append(
                        f"  %d{di}_db = mul nuw i32 %dom_id, {dom_tot}\n"
                        f"  %d{di}_de = add nuw i32 %d{di}_db, {dom_tot}\n"
                        f"  %d{di}_i0 = add nuw i32 %d{di}_db, %dom_tid\n"
                    )
                else:
                    cast_lines.append(
                        f"  %d{di}_d1 = add nuw i32 %dom_id, 1\n"
                        f"  %d{di}_db0 = mul nuw i32 %dom_id, {tot_g}\n"
                        f"  %d{di}_db = udiv i32 %d{di}_db0, {n_doms}\n"
                        f"  %d{di}_de0 = mul nuw i32 %d{di}_d1, {tot_g}\n"
                        f"  %d{di}_de = udiv i32 %d{di}_de0, {n_doms}\n"
                        f"  %d{di}_i0 = add nuw i32 %d{di}_db, %dom_tid\n"
                    )
                loop_ir = (
                    f"  br label %d{di}_hdr\nd{di}_hdr:\n"
                    f"  %d{di}_i = phi i32 [ %d{di}_i0, %op_{di}_go ], [ %d{di}_in, %d{di}_body ]\n"
                    f"  %d{di}_ok = icmp ult i32 %d{di}_i, %d{di}_de\n"
                    f"  br i1 %d{di}_ok, label %d{di}_body, label %d{di}_done\nd{di}_body:\n"
                    f"  call void @{hname_di}({', '.join(call_args)})\n"
                    f"  %d{di}_in = add nuw i32 %d{di}_i, {dom_threads_ref}\n  br label %d{di}_hdr, !llvm.loop !98\n"
                )
            else:
                loop_ir = (
                    f"  br label %d{di}_hdr\nd{di}_hdr:\n"
                    f"  %d{di}_i = phi i32 [ %gid, %op_{di}_go ], [ %d{di}_in, %d{di}_body ]\n"
                    f"  %d{di}_ok = icmp ult i32 %d{di}_i, {tot_g}\n"
                    f"  br i1 %d{di}_ok, label %d{di}_body, label %d{di}_done\nd{di}_body:\n"
                    f"  call void @{hname_di}({', '.join(call_args)})\n"
                    f"  %d{di}_in = add nuw i32 %d{di}_i, {total_threads}\n  br label %d{di}_hdr, !llvm.loop !98\n"
                )
        elif "gid_u2" in sys_names:
            tot_x = gx * max(1, int(d.threadgroup[0]))
            tot_y = gy * max(1, int(d.threadgroup[1]))
            tot_g = tot_x * tot_y
            call_args = list(buf_call_args)
            for sk, lty in lk.sys_kinds:
                call_args.append(f"{lty} %d{di}_g2" if sk == "gid_u2" else f"{lty} %{sk}")
            call_args.extend(ha_call_args)
            if dom_part:
                cast_lines.append(
                    f"  %d{di}_d1 = add nuw i32 %dom_id, 1\n"
                    f"  %d{di}_db0 = mul nuw i32 %dom_id, {tot_g}\n"
                    f"  %d{di}_db = udiv i32 %d{di}_db0, {n_doms}\n"
                    f"  %d{di}_de0 = mul nuw i32 %d{di}_d1, {tot_g}\n"
                    f"  %d{di}_de = udiv i32 %d{di}_de0, {n_doms}\n"
                    f"  %d{di}_i0 = add nuw i32 %d{di}_db, %dom_tid\n"
                )
                i_start, i_end, i_stride = f"%d{di}_i0", f"%d{di}_de", str(dom_threads_ref)
            else:
                i_start, i_end, i_stride = "%gid", str(tot_g), str(total_threads)
            loop_ir = (
                f"  br label %d{di}_hdr\nd{di}_hdr:\n"
                f"  %d{di}_i = phi i32 [ {i_start}, %op_{di}_go ], [ %d{di}_in, %d{di}_body ]\n"
                f"  %d{di}_ok = icmp ult i32 %d{di}_i, {i_end}\n"
                f"  br i1 %d{di}_ok, label %d{di}_body, label %d{di}_done\nd{di}_body:\n"
                f"  %d{di}_gx = urem i32 %d{di}_i, {tot_x}\n  %d{di}_gy = udiv i32 %d{di}_i, {tot_x}\n"
                f"  %d{di}_g2a = insertelement <2 x i32> undef, i32 %d{di}_gx, i64 0\n"
                f"  %d{di}_g2 = insertelement <2 x i32> %d{di}_g2a, i32 %d{di}_gy, i64 1\n"
                f"  call void @{hname_di}({', '.join(call_args)})\n"
                f"  %d{di}_in = add nuw i32 %d{di}_i, {i_stride}\n  br label %d{di}_hdr, !llvm.loop !98\n"
            )
        else:
            if ind_k is not None:
                isym = buf_key_to_sym[ind_k]
                cast_lines.append(
                    f"  %d{di}_ip = bitcast i8 addrspace(1)* {isym} to i32 addrspace(1)*\n"
                    f"  %d{di}_igx_p = getelementptr inbounds i32, i32 addrspace(1)* %d{di}_ip, i64 0\n"
                    f"  %d{di}_igy_p = getelementptr inbounds i32, i32 addrspace(1)* %d{di}_ip, i64 1\n"
                    f"  %d{di}_igz_p = getelementptr inbounds i32, i32 addrspace(1)* %d{di}_ip, i64 2\n"
                    f"  %d{di}_igx_r = load i32, i32 addrspace(1)* %d{di}_igx_p, align 4\n"
                    f"  %d{di}_igy_r = load i32, i32 addrspace(1)* %d{di}_igy_p, align 4\n"
                    f"  %d{di}_igz_r = load i32, i32 addrspace(1)* %d{di}_igz_p, align 4\n"
                    f"  %d{di}_igx_ok = icmp ugt i32 %d{di}_igx_r, 0\n"
                    f"  %d{di}_igx = select i1 %d{di}_igx_ok, i32 %d{di}_igx_r, i32 1\n"
                    f"  %d{di}_igxy = mul nuw i32 %d{di}_igx_r, %d{di}_igy_r\n"
                    f"  %d{di}_igxy_ok = icmp ugt i32 %d{di}_igxy, 0\n"
                    f"  %d{di}_igxy_s = select i1 %d{di}_igxy_ok, i32 %d{di}_igxy, i32 1\n"
                    f"  %d{di}_nt = mul nuw i32 %d{di}_igxy, %d{di}_igz_r\n"
                )
                n_tiles_val = f"%d{di}_nt"
            else:
                n_tiles = gx * gy * gz
                n_tiles_val = str(n_tiles)

            dom_row_mode = dom_part and (eff_split == DomainSplitMode.ROW_LOCAL) and (ind_k is None)
            dom_rep_mode = dom_part and (not dom_row_mode) and (ind_k is None)
            if dom_row_mode:
                gx_d = gx // n_doms
                dom_tiles = gx_d * gy * gz
                cast_lines.append(f"  %d{di}_gxb = mul nuw i32 %dom_id, {gx_d}\n")
                t_lim_val = str(dom_tiles)
            elif dom_rep_mode:
                cast_lines.append(
                    f"  %d{di}_d1 = add nuw i32 %dom_id, 1\n"
                    f"  %d{di}_tb0 = mul nuw i32 %dom_id, {n_tiles}\n"
                    f"  %d{di}_tb = udiv i32 %d{di}_tb0, {n_doms}\n"
                    f"  %d{di}_te0 = mul nuw i32 %d{di}_d1, {n_tiles}\n"
                    f"  %d{di}_te = udiv i32 %d{di}_te0, {n_doms}\n"
                    f"  %d{di}_tcnt = sub nuw i32 %d{di}_te, %d{di}_tb\n"
                )
                t_lim_val = f"%d{di}_tcnt"
            else:
                t_lim_val = n_tiles_val

            decomp_lines: list[str] = []
            call_args = list(buf_call_args)
            t_glob = f"%d{di}_tg" if dom_rep_mode else f"%d{di}_t"
            if dom_rep_mode:
                decomp_lines.append(f"  %d{di}_tg = add nuw i32 %d{di}_tb, %d{di}_t\n")
            for sk, lty in lk.sys_kinds:
                if sk == "group_u1":
                    if dom_row_mode:
                        decomp_lines.append(f"  %d{di}_g1 = add nuw i32 %d{di}_gxb, %d{di}_t\n")
                        call_args.append(f"i32 %d{di}_g1")
                    else:
                        call_args.append(f"i32 {t_glob}")
                elif sk == "group_u2":
                    if dom_row_mode:
                        if gy == 1:
                            decomp_lines.append(
                                f"  %d{di}_gx = add nuw i32 %d{di}_gxb, %d{di}_t\n"
                                f"  %d{di}_g2a = insertelement <2 x i32> undef, i32 %d{di}_gx, i64 0\n"
                                f"  %d{di}_g2 = insertelement <2 x i32> %d{di}_g2a, i32 0, i64 1\n"
                            )
                        elif gx_d == 1:
                            decomp_lines.append(
                                f"  %d{di}_g2a = insertelement <2 x i32> undef, i32 %d{di}_gxb, i64 0\n"
                                f"  %d{di}_g2 = insertelement <2 x i32> %d{di}_g2a, i32 %d{di}_t, i64 1\n"
                            )
                        else:
                            decomp_lines.append(
                                f"  %d{di}_gxl = urem i32 %d{di}_t, {gx_d}\n  %d{di}_gy = udiv i32 %d{di}_t, {gx_d}\n"
                                f"  %d{di}_gx = add nuw i32 %d{di}_gxb, %d{di}_gxl\n"
                                f"  %d{di}_g2a = insertelement <2 x i32> undef, i32 %d{di}_gx, i64 0\n"
                                f"  %d{di}_g2 = insertelement <2 x i32> %d{di}_g2a, i32 %d{di}_gy, i64 1\n"
                            )
                    elif ind_k is not None:
                        decomp_lines.append(
                            f"  %d{di}_gx = urem i32 {t_glob}, %d{di}_igx\n  %d{di}_gy = udiv i32 {t_glob}, %d{di}_igx\n"
                            f"  %d{di}_g2a = insertelement <2 x i32> undef, i32 %d{di}_gx, i64 0\n"
                            f"  %d{di}_g2 = insertelement <2 x i32> %d{di}_g2a, i32 %d{di}_gy, i64 1\n"
                        )
                    elif gy == 1:
                        decomp_lines.append(
                            f"  %d{di}_g2a = insertelement <2 x i32> undef, i32 {t_glob}, i64 0\n"
                            f"  %d{di}_g2 = insertelement <2 x i32> %d{di}_g2a, i32 0, i64 1\n"
                        )
                    elif gx == 1:
                        decomp_lines.append(
                            f"  %d{di}_g2a = insertelement <2 x i32> undef, i32 0, i64 0\n"
                            f"  %d{di}_g2 = insertelement <2 x i32> %d{di}_g2a, i32 {t_glob}, i64 1\n"
                        )
                    else:
                        from .tile_morphism_ir import CtaTraversalSpec, solve_cta_swizzle_traversal
                        d_oid = d.parent_op_id or d.op_id
                        if d.dispatch_kind in (DispatchKind.FRAME_CAST, DispatchKind.EMBEDDED_TRAVERSAL):
                            mk_trav = CtaTraversalSpec(m_tiles=gx, n_tiles=gy, quotient_gm=1, quotient_gn=1, swizzle_width=1)
                        else:
                            pre_trav = op_traversals.get(d_oid) if op_traversals else None
                            if isinstance(pre_trav, CtaTraversalSpec) and pre_trav.m_tiles == gx and pre_trav.n_tiles == gy:
                                mk_trav = pre_trav
                            else:
                                # Use real tile geometry (bm, bn, k) from kernel_plan.op_tile_shapes when available
                                tile_sh = next(
                                    ((int(bm_s), int(bn_s), int(k_s)) for oid_s, bm_s, bn_s, k_s in (kernel_plan.op_tile_shapes or ()) if oid_s == d_oid),
                                    (64, 64, 1024),
                                )
                                mk_slc_b = sum(max(int(die.slc_bytes), int(die.l2_bytes)) for die in node.dies) or (16 * 1024 * 1024)
                                mk_trav = solve_cta_swizzle_traversal(
                                    gx, gy, bm=max(1, tile_sh[0]), bn=max(1, tile_sh[1]), k_dim=max(1, tile_sh[2]),
                                    l2_bytes=mk_slc_b, wave_tiles=int(getattr(node, "total_cus", 0) or 0),
                                )
                        decomp_lines.append(
                            mk_trav.emit_air_invert_sigma(t_glob, tm_out=f"%d{di}_gx", tn_out=f"%d{di}_gy", pfx=f"d{di}_sw")
                            + f"  %d{di}_g2a = insertelement <2 x i32> undef, i32 %d{di}_gx, i64 0\n"
                            + f"  %d{di}_g2 = insertelement <2 x i32> %d{di}_g2a, i32 %d{di}_gy, i64 1\n"
                        )
                    call_args.append(f"<2 x i32> %d{di}_g2")
                elif sk == "group_u3":
                    if ind_k is not None:
                        decomp_lines.append(
                            f"  %d{di}_gz = udiv i32 {t_glob}, %d{di}_igxy_s\n  %d{di}_rem = urem i32 {t_glob}, %d{di}_igxy_s\n"
                            f"  %d{di}_gx = urem i32 %d{di}_rem, %d{di}_igx\n  %d{di}_gy = udiv i32 %d{di}_rem, %d{di}_igx\n"
                            f"  %d{di}_g3a = insertelement <3 x i32> undef, i32 %d{di}_gx, i64 0\n"
                            f"  %d{di}_g3b = insertelement <3 x i32> %d{di}_g3a, i32 %d{di}_gy, i64 1\n"
                            f"  %d{di}_g3 = insertelement <3 x i32> %d{di}_g3b, i32 %d{di}_gz, i64 2\n"
                        )
                    else:
                        gxy = gx * gy
                        decomp_lines.append(
                            f"  %d{di}_gz = udiv i32 {t_glob}, {gxy}\n  %d{di}_rem = urem i32 {t_glob}, {gxy}\n"
                            f"  %d{di}_gx = urem i32 %d{di}_rem, {gx}\n  %d{di}_gy = udiv i32 %d{di}_rem, {gx}\n"
                            f"  %d{di}_g3a = insertelement <3 x i32> undef, i32 %d{di}_gx, i64 0\n"
                            f"  %d{di}_g3b = insertelement <3 x i32> %d{di}_g3a, i32 %d{di}_gy, i64 1\n"
                            f"  %d{di}_g3 = insertelement <3 x i32> %d{di}_g3b, i32 %d{di}_gz, i64 2\n"
                        )
                    call_args.append(f"<3 x i32> %d{di}_g3")
                else:
                    call_args.append(f"{lty} %{sk}")
            call_args.extend(ha_call_args)
            call_stmt = f"  call void @{hname_di}({', '.join(call_args)})\n"
            if is_sub_wg:
                call_block = (
                    f"{''.join(decomp_lines)}"
                    f"  %d{di}_swg = icmp ult i32 %tid, {op_wg}\n"
                    f"  br i1 %d{di}_swg, label %d{di}_swg_go, label %d{di}_latch\n"
                    f"d{di}_swg_go:\n"
                    f"{call_stmt}"
                    f"  br label %d{di}_latch\nd{di}_latch:\n"
                )
            else:
                call_block = f"{''.join(decomp_lines)}{call_stmt}  br label %d{di}_latch\nd{di}_latch:\n"
            use_dom_ws = (dom_row_mode or dom_rep_mode) and (max_dom_tgs > 1) and ((gx * gy * gz) > n_tgs) and (512 + 32 * ((di + 1) * n_doms) <= 2048)
            use_glob_ws = (not dom_part) and (ind_k is None) and (n_tgs > 1) and ((gx * gy * gz) > n_tgs) and (512 + 32 * di < 4096)
            if use_dom_ws or use_glob_ws:
                wptr = f"%p_wctr_{di}"
                if use_dom_ws:
                    base_idx = 512 + 32 * (di * n_doms)
                    entry_ir.insert(-1, (
                        f"  %__wc_o_{di} = mul nuw i64 %dom_id64, 32\n"
                        f"  %__wc_i_{di} = add nuw i64 {base_idx}, %__wc_o_{di}\n"
                        f"  {wptr} = getelementptr inbounds i32, i32 addrspace(1)* %CTRL, i64 %__wc_i_{di}\n"
                    ))
                    pending_dom_wctrs.append(wptr)
                    ws_sc = 2
                else:
                    entry_ir.insert(-1, f"  {wptr} = getelementptr inbounds i32, i32 addrspace(1)* %CTRL, i64 {512 + 32 * di}\n")
                    pending_wctrs.append(wptr)
                    ws_sc = bar_sc
                if wg_size == cu.warp_size:
                    loop_ir = (
                        f"  br label %d{di}_hdr\nd{di}_hdr:\n"
                        f"  br i1 %is_t0, label %d{di}_steal, label %d{di}_bcast\nd{di}_steal:\n"
                        f"  %d{di}_st = call i32 @air.atomic.global.add.u.i32(i32 addrspace(1)* nocapture {wptr}, i32 1, i32 0, i32 {ws_sc}, i1 true) #10\n"
                        f"  br label %d{di}_bcast\nd{di}_bcast:\n"
                        f"  %d{di}_st_m = phi i32 [ %d{di}_st, %d{di}_steal ], [ 0, %d{di}_hdr ]\n"
                        f"  %d{di}_t = call i32 @air.simd_shuffle.i32(i32 %d{di}_st_m, i16 0) #15\n"
                        f"  %d{di}_ok = icmp ult i32 %d{di}_t, {t_lim_val}\n"
                        f"  br i1 %d{di}_ok, label %d{di}_body, label %d{di}_done\nd{di}_body:\n"
                        f"{call_block}"
                        f"  br label %d{di}_hdr, !llvm.loop !98\n"
                    )
                else:
                    loop_ir = (
                        f"  br label %d{di}_hdr\nd{di}_hdr:\n"
                        f"  br i1 %is_t0, label %d{di}_steal, label %d{di}_bcast\nd{di}_steal:\n"
                        f"  %d{di}_st = call i32 @air.atomic.global.add.u.i32(i32 addrspace(1)* nocapture {wptr}, i32 1, i32 0, i32 {ws_sc}, i1 true) #10\n"
                        f"  store i32 %d{di}_st, i32 addrspace(3)* %p_wtile, align 4\n"
                        f"  br label %d{di}_bcast\nd{di}_bcast:\n"
                        f"  call void @air.wg.barrier(i32 2, i32 1) #15\n"
                        f"  %d{di}_t = load i32, i32 addrspace(3)* %p_wtile, align 4\n"
                        f"  call void @air.wg.barrier(i32 2, i32 1) #15\n"
                        f"  %d{di}_ok = icmp ult i32 %d{di}_t, {t_lim_val}\n"
                        f"  br i1 %d{di}_ok, label %d{di}_body, label %d{di}_done\nd{di}_body:\n"
                        f"{call_block}"
                        f"  br label %d{di}_hdr, !llvm.loop !98\n"
                    )
            else:
                t_init = "%local_tg" if (dom_row_mode or dom_rep_mode) else "%tg_id"
                t_step = dom_tgs_ref if (dom_row_mode or dom_rep_mode) else n_tgs
                loop_ir = (
                    f"  br label %d{di}_hdr\nd{di}_hdr:\n"
                    f"  %d{di}_t = phi i32 [ {t_init}, %op_{di}_go ], [ %d{di}_tn, %d{di}_latch ]\n"
                    f"  %d{di}_ok = icmp ult i32 %d{di}_t, {t_lim_val}\n"
                    f"  br i1 %d{di}_ok, label %d{di}_body, label %d{di}_done\nd{di}_body:\n"
                    f"{call_block}"
                    f"  %d{di}_tn = add nuw i32 %d{di}_t, {t_step}\n  br label %d{di}_hdr, !llvm.loop !98\n"
                )
        written_since_bar.update(dw_keys)
        read_since_bar.update(dr_keys)
        if need_slc_stores:
            pending_dom_pulls.update(wk for wk in dw_keys if wk in key_to_dom_rep)
        post_bar_ir = ""
        if (di == len(dispatches) - 1 and (written_since_bar or pending_wctrs or pending_dom_wctrs)) or need_sys:
            if dom_part and eff_split == DomainSplitMode.ROW_LOCAL and (not need_sys):
                nxt_ds = f"%dsense_op_{di}"
                post_bar_ir = _emit_grid_barrier(
                    f"bar_op_{di}", cur_dsense, nxt_ds, dom_tgs_ref,
                    cross_die=False, reset_ptrs=pending_dom_wctrs, bcnt_ptr="%p_dbc", bsense_ptr="%p_dbs",
                )
                cur_dsense = nxt_ds
                written_since_bar.clear()
                read_since_bar.clear()
                pending_dom_wctrs.clear()
            else:
                dom_rst_p = ""
                if pending_dom_wctrs:
                    nxt_ds_r = f"%dsense_op_rst_{di}"
                    dom_rst_p = _emit_grid_barrier(
                        f"bar_op_drst_{di}", cur_dsense, nxt_ds_r, dom_tgs_ref,
                        cross_die=False, reset_ptrs=pending_dom_wctrs, bcnt_ptr="%p_dbc", bsense_ptr="%p_dbs",
                    )
                    cur_dsense = nxt_ds_r
                    pending_dom_wctrs.clear()
                nxt_sense = f"%sense_op_{di}"
                post_bar_ir = dom_rst_p + _emit_grid_barrier(
                    f"bar_op_{di}", cur_sense, nxt_sense, n_tgs,
                    sys_flush=(need_sys or need_slc_stores), cross_die=cross_die, reset_ptrs=pending_wctrs,
                )
                cur_sense = nxt_sense
                written_since_bar.clear()
                read_since_bar.clear()
                pending_wctrs.clear()
        wg_tg_bar = "  call void @air.wg.barrier(i32 2, i32 1) #15\n" if wg_size > cu.warp_size else ""
        op_tg_life_s = (
            f"  call void @llvm.lifetime.start.p3i8(i64 {lk.tg_frame_bytes}, i8 addrspace(3)* %__m_tg_base)\n{wg_tg_bar}"
            if lk.tg_frame_bytes > 0 else ""
        )
        op_tg_life_e = (
            f"{wg_tg_bar}  call void @llvm.lifetime.end.p3i8(i64 {lk.tg_frame_bytes}, i8 addrspace(3)* %__m_tg_base)\n"
            if lk.tg_frame_bytes > 0 else ""
        )
        op_irs.append(f"op_{di}:\n{pre_bar_ir}  br label %op_{di}_go\nop_{di}_go:\n{op_tg_life_s}{''.join(cast_lines)}{loop_ir}d{di}_done:\n{op_tg_life_e}{post_bar_ir}  br label %op_{di + 1}\n")

    # 8. Phase 3: State writebacks & SLC output publish
    phase3_parts: list[str] = []
    p3_prev = f"op_{len(dispatches)}"
    wb_written_keys: set[tuple[int, int]] = set()
    any_wb_overlap = False
    for wi, (s_nm, d_nm, sz) in enumerate(writeback_pairs):
        if sz <= 0 or s_nm == d_nm:
            continue
        sk = (int(edge_bindings[s_nm][0].handle), int(edge_bindings[s_nm][0].base_offset) + int(edge_bindings[s_nm][1]))
        dk = (int(edge_bindings[d_nm][0].handle), int(edge_bindings[d_nm][0].base_offset) + int(edge_bindings[d_nm][1]))
        wb_s_ivs = mirror_intervals[key_to_mirror[sk]] if sk in key_to_mirror else ((sk[0], sk[1], sk[1] + int(sz)),)
        wb_d_ivs = mirror_intervals[key_to_mirror[dk]] if dk in key_to_mirror else ((dk[0], dk[1], dk[1] + int(sz)),)
        wb_s_al = 256 if sk in key_to_mirror else buf_key_align.get(sk, 1)
        wb_d_al = 256 if dk in key_to_mirror else buf_key_align.get(dk, 1)
        wb_disjoint = not _intervals_overlap(wb_s_ivs, wb_d_ivs)
        if sk in wb_written_keys and (wb_disjoint or not dom_part):
            if dom_part and eff_split == DomainSplitMode.ROW_LOCAL and (not any_wb_overlap):
                nxt_ds = f"%dsense_wb_{wi}"
                phase3_parts.append(_emit_grid_barrier(f"bar_wb_{wi}", cur_dsense, nxt_ds, dom_tgs_ref, cross_die=False, bcnt_ptr="%p_dbc", bsense_ptr="%p_dbs"))
                cur_dsense = nxt_ds
            else:
                nxt_s = f"%sense_wb_{wi}"
                phase3_parts.append(_emit_grid_barrier(f"bar_wb_{wi}", cur_sense, nxt_s, n_tgs, sys_flush=(need_slc_stores or any_wb_overlap), cross_die=cross_die))
                cur_sense = nxt_s
            wb_written_keys.clear()
        wb_decls: tuple[int, ...]
        if wb_disjoint:
            wb_s_md, wb_d_md, wb_decls = _alloc_pair_scopes(f"wb_{wi}")
        else:
            wb_s_md, wb_d_md, wb_decls = "", "", ()
        if dom_part and eff_split == DomainSplitMode.ROW_LOCAL and wb_disjoint:
            wb_sl = sz // n_doms
            wbs_al = _proven_ptr_align(wb_sl)
            phase3_parts.append(f"  %wb_doff_{wi} = mul nuw i64 %dom_id64, {wb_sl}\n")
            cpy_ir, p3_prev = _emit_bulk_copy_ir(
                f"wb_{wi}", key_to_mirror.get(sk, buf_key_to_sym[sk]), key_to_mirror.get(dk, buf_key_to_sym[dk]),
                wb_sl, dom_threads_ref, src_slc=False, dst_slc=False, prev_lbl=p3_prev,
                tid_var="%dom_tid", base_off_var=f"%wb_doff_{wi}", coh_volatile=coh_vol,
                src_align=min(wb_s_al, wbs_al), dst_align=min(wb_d_al, wbs_al),
                src_scope_md=wb_s_md, dst_scope_md=wb_d_md, decl_mds=wb_decls, is_disjoint=wb_disjoint,
            )
            phase3_parts.append(cpy_ir)
        else:
            if (not wb_disjoint) and dom_part:
                any_wb_overlap = True
                nxt_pre = f"%sense_wb_ovpre_{wi}"
                phase3_parts.append(_emit_grid_barrier(f"bar_wb_ovpre_{wi}", cur_sense, nxt_pre, n_tgs, sys_flush=True, cross_die=cross_die))
                cur_sense = nxt_pre
                wb_written_keys.clear()
            ov_slc = need_slc_stores or ((not wb_disjoint) and dom_part)
            cpy_ir, p3_prev = _emit_bulk_copy_ir(
                f"wb_{wi}", key_to_mirror.get(sk, buf_key_to_sym[sk]), key_to_mirror.get(dk, buf_key_to_sym[dk]),
                sz, total_threads, src_slc=ov_slc, dst_slc=ov_slc, prev_lbl=p3_prev, coh_volatile=coh_vol,
                src_align=wb_s_al, dst_align=wb_d_al,
                src_scope_md=wb_s_md, dst_scope_md=wb_d_md, decl_mds=wb_decls, is_disjoint=wb_disjoint,
            )
            phase3_parts.append(cpy_ir)
            if (not wb_disjoint) and dom_part:
                nxt_post = f"%sense_wb_ovpost_{wi}"
                phase3_parts.append(_emit_grid_barrier(f"bar_wb_ovpost_{wi}", cur_sense, nxt_post, n_tgs, sys_flush=True, cross_die=cross_die))
                cur_sense = nxt_post
        wb_written_keys.add(dk)
    if wb_written_keys and any(out_keys[o_nm] in wb_written_keys for o_nm in output_names if out_off_map[o_nm][1] > 0):
        if dom_part and eff_split == DomainSplitMode.ROW_LOCAL and (not any_wb_overlap):
            phase3_parts.append(_emit_grid_barrier("bar_wb_pub", cur_dsense, "%dsense_wb_pub", dom_tgs_ref, cross_die=False, bcnt_ptr="%p_dbc", bsense_ptr="%p_dbs"))
            cur_dsense = "%dsense_wb_pub"
        else:
            phase3_parts.append(_emit_grid_barrier("bar_wb_pub", cur_sense, "%sense_wb_pub", n_tgs, sys_flush=(need_slc_stores or any_wb_overlap), cross_die=cross_die))
            cur_sense = "%sense_wb_pub"
    for oi, o_nm in enumerate(output_names):
        o_roff, nb = out_off_map[o_nm]
        if nb <= 0:
            continue
        ok = out_keys[o_nm]
        ssym = key_to_mirror.get(ok, buf_key_to_sym[ok])
        dsym = buf_key_to_sym[ok]
        phase3_parts.append(
            f"  %pub_rb_{oi} = mul i64 %slot64, {out_slot_stride}\n"
            f"  %pub_ro_{oi} = add i64 %pub_rb_{oi}, {o_roff}\n"
            f"  %pub_dr_{oi} = getelementptr inbounds i8, i8 addrspace(1)* %RING_OUT, i64 %pub_ro_{oi}\n"
            f"  %pub_dst_{oi} = select i1 %is_direct, i8 addrspace(1)* {dsym}, i8 addrspace(1)* %pub_dr_{oi}\n"
        )
        pub_s_al = 256 if ok in key_to_mirror else buf_key_align.get(ok, 1)
        pub_d_al = min(buf_key_align.get(ok, 1), _proven_ptr_align(out_slot_stride), _proven_ptr_align(o_roff))
        # Note: in direct mode (%is_direct=true) without mirror, ssym == dsym so only tag noalias when mirrored!
        pub_decls: tuple[int, ...]
        if ok in key_to_mirror:
            pub_s_md, pub_d_md, pub_decls = _alloc_pair_scopes(f"pub_{oi}")
        else:
            pub_s_md, pub_d_md, pub_decls = "", "", ()
        if dom_part and eff_split == DomainSplitMode.ROW_LOCAL:
            pub_sl = nb // n_doms
            psl_al = _proven_ptr_align(pub_sl)
            phase3_parts.append(f"  %pub_doff_{oi} = mul nuw i64 %dom_id64, {pub_sl}\n")
            cpy_ir, p3_prev = _emit_bulk_copy_ir(
                f"pub_{oi}", ssym, f"%pub_dst_{oi}", pub_sl, dom_threads_ref,
                src_slc=False, dst_slc=True, prev_lbl=p3_prev,
                tid_var="%dom_tid", base_off_var=f"%pub_doff_{oi}", coh_volatile=coh_vol,
                src_align=min(pub_s_al, psl_al), dst_align=min(pub_d_al, psl_al),
                src_scope_md=pub_s_md, dst_scope_md=pub_d_md, decl_mds=pub_decls,
            )
        else:
            cpy_ir, p3_prev = _emit_bulk_copy_ir(
                f"pub_{oi}", ssym, f"%pub_dst_{oi}", nb, total_threads,
                src_slc=need_slc_stores, dst_slc=True, prev_lbl=p3_prev, coh_volatile=coh_vol,
                src_align=pub_s_al, dst_align=pub_d_al,
                src_scope_md=pub_s_md, dst_scope_md=pub_d_md, decl_mds=pub_decls,
            )
        phase3_parts.append(cpy_ir)
    if phase3_parts:
        phase3_parts.append(_emit_grid_barrier("bar_post", cur_sense, "%sense_post", n_tgs, sys_flush=True, cross_die=cross_die))
        cur_sense = "%sense_post"

    cmd_st_1 = (
        "  store i32 1, i32 addrspace(3)* %p_smcmd, align 4\n  store i32 %r_slot, i32 addrspace(3)* %p_smslot, align 4\n"
        if n_tgs == 1 else
        f"  call void @air.atomic.global.store.i32(i32 addrspace(1)* nocapture %p_aslot, i32 %r_slot, i32 0, i32 {bar_sc}, i1 true) #9\n"
        f"  call void @air.atomic.global.store.i32(i32 addrspace(1)* nocapture %p_cmd, i32 1, i32 0, i32 {bar_sc}, i1 true) #9\n"
    )
    cmd_st_0 = (
        "  store i32 0, i32 addrspace(3)* %p_smcmd, align 4\n"
        if n_tgs == 1 else
        f"  call void @air.atomic.global.store.i32(i32 addrspace(1)* nocapture %p_cmd, i32 0, i32 0, i32 {bar_sc}, i1 true) #9\n"
    )
    cmd_ld = (
        "  %cmd_v = load i32, i32 addrspace(3)* %p_smcmd, align 4\n  %slot_v = load i32, i32 addrspace(3)* %p_smslot, align 4\n"
        if n_tgs == 1 else
        f"  %cmd_v = call i32 @air.atomic.global.load.i32(i32 addrspace(1)* nocapture %p_cmd, i32 0, i32 {bar_sc}, i1 true) #9\n"
        f"  %slot_v = call i32 @air.atomic.global.load.i32(i32 addrspace(1)* nocapture %p_aslot, i32 0, i32 {bar_sc}, i1 true) #9\n"
    )
    dsense_phi = f"  %dsense = phi i32 [ 0, %entry_ajoin ], [ {cur_dsense}, %step_latch ]\n" if dom_part else ""

    mega_buf_contracts: list[tuple[str, int, int, bool]] = [
        ("CTRL", MEGA_CTRL_BYTES, 128, False),
        ("PTR_TAB", max(16, pt_next * 8), 16, True),
    ]
    if input_names:
        mega_buf_contracts.append(("RING_IN", max(16, in_slot_stride * MEGA_RING_SLOTS), 16, False))
    if output_names:
        mega_buf_contracts.append(("RING_OUT", max(16, out_slot_stride * MEGA_RING_SLOTS), 16, False))
    mega_bc_map = {nm: (sz, al, imm) for nm, sz, al, imm in mega_buf_contracts}

    fwd_sig_parts: list[str] = []
    fwd_call_parts: list[str] = []
    for ak, aty, anm in dyn_args:
        ir_ty = "i8" if aty == "u8" else aty
        if ak == "const_buf":
            sz_b, al_b, _ = mega_bc_map[anm]
            fwd_sig_parts.append(f"{ir_ty} addrspace(2)* noalias nocapture noundef readonly nonnull dereferenceable({sz_b}) align {al_b} %{anm}")
            fwd_call_parts.append(f"{ir_ty} addrspace(2)* %{anm}")
        elif ak in ("buf_r", "buf_w", "buf_rw"):
            acc = " readonly" if ak == "buf_r" else (" writeonly" if ak == "buf_w" else "")
            sz_b, al_b, _ = mega_bc_map[anm]
            fwd_sig_parts.append(f"{ir_ty} addrspace(1)* noalias nocapture noundef{acc} nonnull dereferenceable({sz_b}) align {al_b} %{anm}")
            fwd_call_parts.append(f"{ir_ty} addrspace(1)* %{anm}")
        else:
            st = "i32" if ak == "tid" else "<2 x i32>"
            fwd_sig_parts.append(f"{st} noundef %{anm}")
            fwd_call_parts.append(f"{st} %{anm}")
    fwd_sig = ", ".join(fwd_sig_parts)
    fwd_call = ", ".join(fwd_call_parts)
    mega_entry_sig = _format_air_sig(dyn_args, buf_contracts=mega_bc_map, proven_noalias=True)
    body_fn_hdr = (
        f"define internal void @__{kernel_name}_body({fwd_sig}, i32 %__md_dom_id, i32 %__md_dom_tgs, i32 %__md_tg_off) alwaysinline {{\nentry:\n"
        if is_multi_disp else
        f"define void @{kernel_name}({mega_entry_sig}) local_unnamed_addr #0 {{\nentry:\n"
    )
    ir_body = (
        "\n" + "\n".join(top_decls) + "\n"
        + body_fn_hdr
        + "".join(entry_ir)
        + f"step_hdr:\n"
        f"  %seq = phi i32 [ 1, %entry_ajoin ], [ %seq_n, %step_latch ]\n"
        f"  %sense = phi i32 [ 0, %entry_ajoin ], [ {cur_sense}, %step_latch ]\n"
        f"{dsense_phi}"
        f"  br i1 %is_g0, label %poll_hdr, label %wake_bar\n"
        f"poll_hdr:\n"
        f"  %spin = phi i32 [ 0, %step_hdr ], [ %spin_n, %poll_lim ]\n"
        f"  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9\n"
        f"  %gv = call i32 @air.load.system_coherent.volatile.i32.p1i32(i32 addrspace(1)* noundef align 4 %p_go) #9\n"
        f"  %is_stop = icmp eq i32 %gv, -1\n"
        f"  br i1 %is_stop, label %poll_exit, label %poll_chk\n"
        f"poll_chk:\n"
        f"  %go_ok = icmp uge i32 %gv, %seq\n"
        f"  br i1 %go_ok, label %poll_go, label %poll_cont\n"
        f"poll_cont:\n"
        f"  %spin_n = add nuw i32 %spin, 1\n"
        f"  %phbm = and i32 %spin_n, 4095\n"
        f"  %pdohb = icmp eq i32 %phbm, 0\n"
        f"  br i1 %pdohb, label %poll_hb, label %poll_lim\n"
        f"poll_hb:\n"
        f"  call void @air.store.system_coherent.volatile.i32.p1i32(i32 %spin_n, i32 addrspace(1)* noundef align 4 %p_hb) #9\n"
        f"  br label %poll_lim\n"
        f"poll_lim:\n"
        f"  %to = icmp uge i32 %spin_n, {MEGA_IDLE_SPINS}\n"
        f"  br i1 %to, label %poll_exit, label %poll_hdr, !llvm.loop !97\n"
        f"poll_go:\n"
        f"  %seq_m = and i32 %seq, {MEGA_RING_SLOTS - 1}\n"
        f"  %seq_m64 = zext i32 %seq_m to i64\n"
        f"  %r_idx = add nuw i64 %seq_m64, 256\n"
        f"  %p_rslot = getelementptr inbounds i32, i32 addrspace(1)* %CTRL, i64 %r_idx\n"
        f"  %r_slot = call i32 @air.load.system_coherent.volatile.i32.p1i32(i32 addrspace(1)* noundef align 4 %p_rslot) #9\n"
        f"{cmd_st_1}  br label %wake_bar\n"
        f"poll_exit:\n"
        f"{cmd_st_0}  br label %wake_bar\n"
        f"wake_bar:\n"
        f"{_emit_grid_barrier('bar_wake', '%sense', '%sense_w', n_tgs, cross_die=cross_die)}"
        f"{cmd_ld}"
        f"  %run_step = icmp ne i32 %cmd_v, 0\n"
        f"  br i1 %run_step, label %step_work, label %exit_pre\n"
        f"step_work:\n"
        f"  %is_direct = icmp slt i32 %slot_v, 0\n"
        f"  %slot_cl = select i1 %is_direct, i32 0, i32 %slot_v\n"
        f"  %slot64 = zext i32 %slot_cl to i64\n"
        + "".join(ingest_parts)
        + "  br label %op_0\n"
        + "".join(op_irs)
        + f"op_{len(dispatches)}:\n"
        + "".join(phase3_parts)
        + "  br i1 %is_g0, label %sig_done, label %step_latch\n"
        f"sig_done:\n"
        f"  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9\n"
        f"  call void @air.store.system_coherent.volatile.i32.p1i32(i32 %seq, i32 addrspace(1)* noundef align 4 %p_done) #9\n"
        f"  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9\n"
        f"  br label %step_latch\n"
        f"step_latch:\n"
        f"  %seq_n = add nuw i32 %seq, 1\n"
        f"  br label %step_hdr, !llvm.loop !97\n"
        f"exit_pre:\n"
        f"{_emit_grid_barrier('bar_exit', '%sense_w', '%sense_ex', n_tgs, cross_die=cross_die, abort_lbl='')}"
        f"  br i1 %is_g0, label %exit_sig, label %exit_ret\n"
        f"exit_sig:\n"
        f"  br i1 %is_g0, label %exit_sig_do, label %exit_ret\n"
        f"exit_abort:\n"
        f"  br i1 %is_t0, label %exit_abort_do, label %exit_ret\n"
        f"exit_abort_do:\n"
        f"  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9\n"
        f"  call void @air.store.system_coherent.volatile.i32.p1i32(i32 1, i32 addrspace(1)* noundef align 4 %p_abort) #9\n"
        f"  br label %exit_sig_do\n"
        f"exit_sig_do:\n"
        + (
            "  call void @air.atomic.global.store.i32(i32 addrspace(1)* nocapture %p_pbc1, i32 0, i32 0, i32 3, i1 true) #9\n"
            "  call void @air.atomic.global.store.i32(i32 addrspace(1)* nocapture %p_pbs1, i32 0, i32 0, i32 3, i1 true) #9\n"
            "  call void @air.atomic.global.store.i32(i32 addrspace(1)* nocapture %p_pbc2, i32 0, i32 0, i32 3, i1 true) #9\n"
            "  call void @air.atomic.global.store.i32(i32 addrspace(1)* nocapture %p_pbs2, i32 0, i32 0, i32 3, i1 true) #9\n"
            "  call void @air.atomic.global.store.i32(i32 addrspace(1)* nocapture %p_dcnt0, i32 0, i32 0, i32 3, i1 true) #9\n"
            "  call void @air.atomic.global.store.i32(i32 addrspace(1)* nocapture %p_dcnt1, i32 0, i32 0, i32 3, i1 true) #9\n"
            if use_hw_probe else ""
        )
        + f"  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9\n"
        f"  %ep_v = call i32 @air.load.system_coherent.volatile.i32.p1i32(i32 addrspace(1)* noundef align 4 %p_cbep) #9\n"
        f"  call void @air.store.system_coherent.volatile.i32.p1i32(i32 %ep_v, i32 addrspace(1)* noundef align 4 %p_cbdone) #9\n"
        f"  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9\n"
        f"  br label %exit_ret\n"
        f"exit_ret:\n"
        f"  ret void\n}}\n"
    )

    mb = AirModuleBuilder(cap, module_name=f"mesh_mega_{kernel_name}")
    mb.add_metadata_defs(extra_md_defs)
    bind_ids = tuple(int(x) for x in kernel_plan.domain_binding_ids)
    bind_recipe = kernel_plan.domain_binding_recipe
    use_bind = bind_recipe != DomainBindingRecipe.NONE and bool(bind_ids)
    domain_dispatches: list[tuple[str, int, int, bool]] = []
    if is_multi_disp:
        if (not use_bind) or len(bind_ids) < len(act_dom_pairs):
            return None
        tg_off = 0
        for d_idx, (_phys_d, c_d) in enumerate(act_dom_pairs):
            dk_name = f"{kernel_name}_d{d_idx}"
            wrap_ir = (
                (ir_body if d_idx == 0 else "")
                + f"define void @{dk_name}({mega_entry_sig}) local_unnamed_addr #0 {{\nentry:\n"
                + f"  call void @__{kernel_name}_body({fwd_call}, i32 {d_idx}, i32 {c_d}, i32 {tg_off})\n"
                + "  ret void\n}\n"
            )
            entry = mb._register(
                AirKernelSpec(dk_name, "air_dyn", wg_size, dyn_args=tuple(dyn_args), strict_ieee=any_strict_ieee, is_persistent=True, buf_contracts=tuple(mega_buf_contracts)),
                wrap_ir,
            )
            cg_i = bind_ids[d_idx] if use_bind else 0
            domain_dispatches.append((entry.name, int(c_d), int(cg_i), bool(use_bind)))
            tg_off += int(c_d)
    else:
        entry = mb._register(
            AirKernelSpec(kernel_name, "air_dyn", wg_size, dyn_args=tuple(dyn_args), strict_ieee=any_strict_ieee, is_persistent=True, buf_contracts=tuple(mega_buf_contracts)),
            ir_body,
        )
        kernel_name = entry.name
        domain_dispatches.append((kernel_name, int(n_tgs), int(bind_ids[0]) if use_bind else 0, bool(use_bind)))
    mlib = compile_air_metallib(mb.build_ir(), cap)
    return MegakernelArtifact(
        kernel_name=kernel_name,
        metallib_bytes=mlib,
        grid_tgs=n_tgs,
        threads_per_tg=wg_size,
        num_ops=len(dispatches),
        bindings=tuple(bindings),
        l2_mirror_edges=tuple(in_mirrors),
        in_slot_offsets=tuple(in_slot_offsets),
        in_slot_stride=in_slot_stride,
        out_slot_offsets=tuple(out_slot_offsets),
        out_slot_stride=out_slot_stride,
        bound_bufs=tuple(bound_bufs),
        const_slab_bytes=bytes(const_chunks),
        const_slab_slot=const_slab_slot,
        has_gen_slot_bufs=bool(gen_slot_tables),
        domain_replica_edges=tuple(domain_replica_edges),
        domain_dispatches=tuple(domain_dispatches),
        domain_binding_recipe=bind_recipe,
    )


__all__ = [
    "MEGA_CTRL_BYTES",
    "MEGA_IDLE_SPINS",
    "MEGA_RING_SLOTS",
    "MegakernelArtifact",
    "compile_persistent_megakernel",
    "is_megakernel_eligible",
]
