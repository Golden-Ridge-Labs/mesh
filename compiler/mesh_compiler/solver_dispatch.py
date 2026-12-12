# SPDX-License-Identifier: Apache-2.0
"""Zero-Heuristic Multi-ISA Solver-Closed Lowering Dispatcher."""

from __future__ import annotations


from .node_annotations import ADPhase, NodeAnnotations, SplitStage

from .physical_types import DispatchKind

from .codec_types import ExecCodomain, ExecutionMode

from .codec_algebra import ATOM_WIRE_BF16

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
import inspect
import math
from typing import Any, Callable

from .algebra import (
    ContractOp, IndexMapOp, PointwiseOp, RowFoldOp,
    ScalarBinary, ScalarConst, ScalarExpr, ScalarSelect, ScalarUnary, ScalarVar, ScanOp,
    eval_scalar_expr, scalar_expr_from_op, scalar_expr_unary_activation,
)
from .basis_gauge_types import type_check_program
from .codec_micro_ir import lift_domain_to_codec_expr, lower_codec_to_transducer
from .contract_ir import EpilogueSpec, TensorAtom
from .graph_lowering_dp import SolvedTileGraph, SolvedTileOp
from .hardware_model import NodeArch
from .solver_ledger import EMPTY_SOLVER_LEDGER, SolverLedger, require_solver_ledger
from .tile_monoid_ir import (
    CanonicalEpiloguePlan, ContractNode, LoweringISA, MapCoordNode, ParetoTilePlan, TileMonoidProgram,
    pass_elaborate_multi_stratum_domains,
    pass_select_pareto_tile_plans, pass_split_reduction_axis,
    resolve_canonical_epilogue,
)
from .vreg_verifier import KernelLaunchContract


@dataclass(frozen=True)
class IndirectGridSpec:
    """GPU-driven indirect threadgroup dispatch specification (zero host readback)."""
    indirect_edge: str; offset_bytes: int = 0; max_grid: tuple[int, int, int] = (1, 1, 1)
    predicate_edge: str | None = None; ragged_offsets_edge: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.indirect_edge, str) or not self.indirect_edge.strip():
            raise ValueError(f"IndirectGridSpec.indirect_edge must be non-empty, got {self.indirect_edge!r}")
        if isinstance(self.offset_bytes, bool) or not isinstance(self.offset_bytes, int) or self.offset_bytes < 0 or (self.offset_bytes % 4) != 0:
            raise ValueError(f"IndirectGridSpec.offset_bytes must be non-negative 4-byte aligned, got {self.offset_bytes!r}")
        if len(self.max_grid) != 3 or any(isinstance(d, bool) or not isinstance(d, int) or d < 1 for d in self.max_grid):
            raise ValueError(f"IndirectGridSpec.max_grid must be 3 positive ints, got {self.max_grid!r}")
        if self.predicate_edge is not None and not self.predicate_edge.strip():
            raise ValueError("IndirectGridSpec.predicate_edge must be None or non-empty")
        if self.ragged_offsets_edge is not None and not self.ragged_offsets_edge.strip():
            raise ValueError("IndirectGridSpec.ragged_offsets_edge must be None or non-empty")


def extract_indirect_grid_spec(op_attrs: NodeAnnotations | None, tile_program: TileMonoidProgram | None = None) -> IndirectGridSpec | None:
    attrs = NodeAnnotations.ingest(op_attrs)
    meta = {str(k): v for k, v in tile_program.metadata} if (tile_program and tile_program.metadata) else {}
    if attrs.indirect_grid_spec is not None: return attrs.indirect_grid_spec
    if isinstance(indirect := meta.get("indirect_grid_spec"), IndirectGridSpec): return indirect
    raw_ind = attrs.indirect_grid_edge or attrs.indirect_edge or meta.get("indirect_grid_edge") or meta.get("indirect_edge")
    raw_rag = attrs.ragged_offsets_edge or meta.get("ragged_offsets_edge")
    raw_pred = attrs.predicate_edge or meta.get("predicate_edge")
    raw_off = (attrs.indirect_offset_bytes if attrs.indirect_offset_bytes is not None else attrs.offset_bytes if attrs.offset_bytes is not None else meta.get('indirect_offset_bytes', 0))
    raw_max = attrs.indirect_max_grid or attrs.max_grid or meta.get("indirect_max_grid")
    default_max = (1, 1, 1)
    if (ind_dom := tile_program.indirect_domain if tile_program is not None else None) is not None:
        raw_rag, raw_ind = raw_rag or ind_dom.ragged_extent.offsets_buf, raw_ind or ind_dom.ragged_extent.counts_buf
        default_max = (max(1, int(ind_dom.group_count)), max(1, int(ind_dom.ragged_extent.max_extent)), 1)
    if not raw_ind or not str(raw_ind).strip(): return None
    if raw_max is None: max_grid = default_max
    elif isinstance(raw_max, (tuple, list)) and len(raw_max) == 3 and all(int(x) >= 1 for x in raw_max):
        max_grid = (int(raw_max[0]), int(raw_max[1]), int(raw_max[2]))
    else: raise ValueError(f"Expected 3-tuple of positive ints for max_grid, got {raw_max!r}")
    return IndirectGridSpec(str(raw_ind).strip(), int(raw_off or 0), max_grid, str(raw_pred).strip() if (raw_pred and str(raw_pred).strip()) else None, str(raw_rag).strip() if (raw_rag and str(raw_rag).strip()) else None)


@dataclass(frozen=True)
class LoweredDispatchArtifact:
    isa: LoweringISA; plan: ParetoTilePlan; node_name: str; est_us: float; stage_count: int
    kernel_names: tuple[str, ...]; launch_contracts: tuple[KernelLaunchContract, ...]
    metallib_bytes: bytes | None = None; cuda_sources: tuple[Any, ...] = ()
    aot_library: str | None = None; aot_symbol: str | None = None
    air_reports: tuple[Any, ...] = (); frontier: tuple[ParetoTilePlan, ...] = (); metadata: tuple[tuple[str, Any], ...] = ()
    python_ref_fn: Callable[..., Any] | None = None
    air_ir_bodies: tuple[str, ...] = ()


EmitterFn = Callable[[TileMonoidProgram, ParetoTilePlan, NodeArch], LoweredDispatchArtifact]
_NAX_ATOM_STR = {TensorAtom.BF16: "bf16", TensorAtom.INT8_SYM: "i8", TensorAtom.INT4_SYM: "i4"}

_COPROCESSOR_TABLE: dict[LoweringISA, tuple[str, str, str, dict[str, tuple[str, str, str]]]] = {
    LoweringISA.APPLE_ANE: ("apple_ane", "libmesh-as4-ane.dylib", "create_symbol", {"i4": ("mesh_as4_ane_create_w4a8", "mesh_as4_ane_exec_w8a8", "w4a8"), "i8": ("mesh_as4_ane_create_w8a8", "mesh_as4_ane_exec_w8a8", "w8a8"), "bf16": ("mesh_as4_ane_create_fp16", "mesh_as4_ane_exec_fp16", "fp16")}),
    LoweringISA.APPLE_SME2: ("apple_sme2", "libmesh-sme2.dylib", "pack_symbol", {"i4": ("mesh_sme2_pack_w_i4", "mesh_sme2_gemm_i8_bf16", "i4_bf16"), "i8": ("mesh_sme2_pack_w_i8", "mesh_sme2_gemm_i8_bf16", "i8_bf16"), "bf16": ("mesh_sme2_pack_w_bf16", "mesh_sme2_gemm_bf16", "bf16")}),
}

def _ep_suffix(ep_spec: EpilogueSpec | None, pub_mode: bool) -> str:
    return (
        (f"_{ep_spec.act}" if (ep_spec and ep_spec.act) else "")
        + ("_cap" if (ep_spec and ep_spec.softcap != 0.0) else "")
        + ("_sc" if (ep_spec and ep_spec.scale != 1.0) else "")
        + (f"_se{abs(hash(repr(ep_spec.expr))) % 100000}" if (ep_spec and ep_spec.expr is not None) else "")
        + ("_pub" if pub_mode else "")
    )


def _extract_epilogue_spec(prog: TileMonoidProgram) -> EpilogueSpec | None:
    """Project canonical epilogue into scalar ``EpilogueSpec`` without rejecting."""
    ep_plan: CanonicalEpiloguePlan = resolve_canonical_epilogue(prog)
    if ep_plan.scalar_expr is not None:
        return EpilogueSpec(expr=ep_plan.scalar_expr)
    act = ep_plan.act or ""
    if not act or scalar_expr_unary_activation(scalar_expr_from_op(act)) is None:
        act = ""
    return None if (ep_plan.alpha == 1.0 and ep_plan.softcap == 0.0 and not act) else EpilogueSpec(scale=ep_plan.alpha, act=act, softcap=ep_plan.softcap)

def _air_artifact(
    isa: LoweringISA, prog: TileMonoidProgram, plan: ParetoTilePlan, node: NodeArch, mlib: bytes, *,
    specs: Sequence[Any] = (), reports: Sequence[Any] = (),
    contracts: Sequence[KernelLaunchContract] = (),
) -> LoweredDispatchArtifact:
    names = tuple(r.kernel_name for r in reports) if reports else tuple(sp.name for sp in specs)
    sram_b = max(0, int(plan.sram_bytes))
    eff_contracts = (
        tuple(contracts) if contracts else (
            tuple(r.launch_contract if r.launch_contract is not None else KernelLaunchContract(r.kernel_name, (max(1, int(r.max_wg_size)), 1, 1), sram_b, min_ptr_align_bytes=16, arg_schema=tuple(r.arg_schema)) for r in reports)
            if reports else tuple(KernelLaunchContract(sp.name, (sp.max_wg_size, 1, 1), sram_b, min_ptr_align_bytes=16, arg_schema=tuple(sp.dyn_args)) for sp in specs)
        )
    )
    if specs:
        eff_contracts = tuple(
            replace(lc, effects=source.effects, stream_bindings=source.stream_bindings, high_stratum=source.high_stratum,
                    dispatch_kind=DispatchKind.EMBEDDED_TRAVERSAL if source.embedded_traversal else lc.dispatch_kind)
            for source, lc in zip(specs, eff_contracts, strict=True)
        )
    ir_bodies = (
        tuple(str(getattr(r, "air_ir", "")) for r in reports) if reports
        else tuple(str(getattr(sp, "air_ir", "")) for sp in specs)
    )
    return LoweredDispatchArtifact(isa, plan, node.sku_id, plan.est_us, len(names), names, eff_contracts, metallib_bytes=mlib, air_reports=tuple(reports), frontier=prog.pareto_frontier, air_ir_bodies=ir_bodies)

def _cuda_artifact(isa: LoweringISA, prog: TileMonoidProgram, plan: ParetoTilePlan, node: NodeArch, sources: Sequence[Any]) -> LoweredDispatchArtifact:
    contracts = tuple(s.launch_contract for s in sources)
    if any(c is None for c in contracts): raise RuntimeError(f"{isa.value} source missing launch_contract")
    return LoweredDispatchArtifact(isa, plan, node.sku_id, plan.est_us, len(sources), tuple(getattr(s, "kernel_name", getattr(s, "name", "")) for s in sources), contracts, cuda_sources=tuple(sources), frontier=prog.pareto_frontier)

def _require_air_cap(node: NodeArch) -> Any:
    from .hardware_model import air_capability_for_node
    return air_capability_for_node(node)

def _nax_atom(atom: TensorAtom) -> str:
    if atom not in _NAX_ATOM_STR:
        raise ValueError(f"Unsupported TensorAtom for NAX lowering: {atom!r}")
    return _NAX_ATOM_STR[atom]

def _emit_apple_nax_contract(prog: TileMonoidProgram, plan: ParetoTilePlan, node: NodeArch) -> LoweredDispatchArtifact:
    """Single parametric Apple NAX ``C0_COMM`` contraction emitter (direct, mixed-stratum, codec, MR, codebook)."""
    from .air_emitter import AirModuleBuilder, compile_air_metallib
    from .tile_monoid_ir import reject_dense_int8_materialization, sparse_tile_max_tasks
    reject_dense_int8_materialization(prog)
    isa, cap, meta = LoweringISA.APPLE_NAX, _require_air_cap(node), dict(prog.metadata)
    ind = prog.indirect_domain
    is_sparse_moe = ind is not None and str(ind.mode) == "grouped_moe"
    sp_gather_a = ind is not None and is_sparse_moe and bool(ind.gather_indices_buf)
    sp_n_stride = int(meta.get("sparse_n_stride", int(prog.n))) if is_sparse_moe else None
    bm, bn, nsg, splits = int(plan.bm), int(plan.bn), int(plan.num_subgroups), max(1, int(plan.split_factor))
    sram_b, pub_mode = int(node.primary_cu.usable_sram_bytes), bool(meta.get("direct_ring_publish", False))
    pwc, ep_spec = meta.get("publish_wire_codec") or ATOM_WIRE_BF16, _extract_epilogue_spec(prog)
    p_sax = str(meta.get("publish_strip_axis", "row") or "row").strip().lower()
    sfx, smb = _ep_suffix(ep_spec, pub_mode), int(getattr(plan, "skip_mask_block", 0))
    sp_kw: dict[str, Any] = {"sparse_tiles": is_sparse_moe, "sparse_gather_a": False, "sparse_n_stride": sp_n_stride, "publish_strip_axis": p_sax}
    mb = AirModuleBuilder(cap, module_name="mesh_solver_nax_gemm")
    extra_md: tuple[tuple[str, Any], ...] = (("direct_ring_publish", True),) if pub_mode else ()

    eff_wc = prog.weight_codec if prog.weight_codec is not None else (lift_domain_to_codec_expr(prog.inputs[1].domain) if len(prog.inputs) >= 2 else None)
    if eff_wc is None:
        raise ValueError(f"APPLE_NAX({prog.name!r}): contraction has no weight codec or RHS domain")
    ta = prog.op.trans_a if isinstance(prog.op, ContractOp) else bool(meta.get("trans_a", False))
    tb = prog.op.trans_b if isinstance(prog.op, ContractOp) else bool(meta.get("trans_b", True))
    lay_a = prog.inputs[0].layout if prog.inputs else None
    lay_b = prog.inputs[1].layout if len(prog.inputs) >= 2 else None
    lay_o = prog.epilogue.out_type.layout if prog.epilogue.out_type is not None else None
    lay_kw: dict[str, Any] = {"layout_a": lay_a, "layout_b": lay_b, "layout_o": lay_o}
    lay_tag_parts: list[str] = []
    for l_pfx, l_obj, d_sr, d_sc in (
        ("la", lay_a, 1 if ta else int(prog.k), int(prog.m) if ta else 1),
        ("lb", lay_b, int(prog.k) if tb else 1, 1 if tb else int(prog.n)),
        ("lo", lay_o, int(prog.n), 1),
    ):
        if l_obj is not None and len(l_obj.strides) >= 2:
            eb_l = max(1, int(l_obj.elem_bytes))
            off_l = int(l_obj.offset_bytes) // eb_l
            sr_l, sc_l = int(l_obj.strides[-2]), int(l_obj.strides[-1])
            if sr_l != d_sr or sc_l != d_sc or off_l != 0:
                lay_tag_parts.append(f"{l_pfx}_{sr_l}_{sc_l}_{off_l}")
    lsfx = ("_" + "_".join(lay_tag_parts)) if lay_tag_parts else ""
    tsfx = f"_t{int(ta)}{int(tb)}" if (ta or not tb) else ""
    tsfx = f"{tsfx}{lsfx}"
    skip_fwht, exec_cd = bool(meta.get("skip_fwht", False)), plan.exec_codomain
    coh_out = bool(meta.get("coherent_out", False))
    coh_out_vol = bool(meta.get("coherent_out_volatile", True))
    sk_sfx = f"_sk{splits}" if splits > 1 else ""
    if coh_out:
        sfx = f"{sfx}_coh{'' if coh_out_vol else 'nv'}"
    cb_s, cb_g = int(getattr(plan, "codebook_space_s", 0)), int(getattr(plan, "codebook_group_dim", 1))
    tspec = lower_codec_to_transducer(eff_wc, int(prog.k), node, skip_fwht=skip_fwht)
    if support := meta.get("output_row_support"):
        tspec = replace(tspec, output_row_support=support)
    meta_d = dict(prog.metadata)
    trav_kw: dict[str, Any] = {}
    if prog.cta_traversal is not None:
        trav_kw["cta_traversal"] = prog.cta_traversal
    if int(meta_d.get("fission_epochs", 1) or 1) > 1:
        trav_kw["fission_epochs"] = int(meta_d["fission_epochs"])
    if meta_d.get("fission_m_bounds"):
        trav_kw["fission_m_bounds"] = tuple(tuple(int(x) for x in b) for b in meta_d["fission_m_bounds"])
    if int(meta_d.get("quotient_gm", 1) or 1) > 1:
        trav_kw["quotient_gm"] = int(meta_d["quotient_gm"])
    if int(meta_d.get("quotient_gn", 1) or 1) > 1:
        trav_kw["quotient_gn"] = int(meta_d["quotient_gn"])
    if meta_d.get("quotient_m_extents"):
        trav_kw["quotient_m_extents"] = tuple(int(e) for e in meta_d["quotient_m_extents"])
    if meta_d.get("quotient_n_extents"):
        trav_kw["quotient_n_extents"] = tuple(int(e) for e in meta_d["quotient_n_extents"])
    if plan.exec_mode == ExecutionMode.PER_STRATUM_NAX:
        spec = mb.emit_nax_composed_gemm(
            f"air_nax_strata_{prog.name}_{bm}x{bn}_sg{nsg}{sk_sfx}{sfx}",
            K=int(prog.k), N=int(prog.n), BM=bm, BN=bn, M_exact=int(prog.m),
            nsg=nsg, simd_width=node.primary_cu.warp_size, cacheline_bytes=node.primary_cu.cacheline_bytes, transducer_spec=tspec, plan=plan, epilogue_spec=ep_spec,
            output_float=prog.epilogue.out_type.domain.strata[0].atom is TensorAtom.FP32,
            sram_budget_bytes=int(plan.sram_bytes), coherent_out=coh_out, coherent_out_volatile=coh_out_vol,
            split_k=splits, **lay_kw, **trav_kw,
        )
        extra_md = (("dyn_args", tuple(spec.dyn_args)), ("packed_weight_streams", spec.packed_weight_streams)) + extra_md
    elif (not is_sparse_moe) and plan.exec_mode == ExecutionMode.CODEBOOK_SPACE and cb_s > 0:
        if splits > 1:
            raise ValueError(f"APPLE_NAX codebook_space does not support split_factor={splits}")
        spec = mb.emit_nax_composed_gemm(f"air_nax_cb{cb_s}g{cb_g}_{prog.name}_{bm}x{bn}_sg{nsg}{f'_sm{smb}' if smb > 0 else ''}{sfx}", K=int(prog.k), N=int(prog.n), BM=bm, BN=bn, nsg=nsg, M_exact=int(prog.m), skip_mask_block=smb, epilogue_spec=ep_spec, plan=plan, sram_budget_bytes=sram_b, codebook_cfg=(cb_s, cb_g), coherent_out=coh_out, coherent_out_volatile=coh_out_vol, **trav_kw)
        extra_md = (("dyn_args", tuple(spec.dyn_args)), ("fast_mma_image", f"codebook_space:S={cb_s}:G={cb_g}")) + extra_md
    elif (not is_sparse_moe) and tspec.ozaki_spec is not None and exec_cd == ExecCodomain.I8:
        oz = tspec.ozaki_spec
        spec = mb.emit_nax_composed_gemm(
            f"air_nax_oz3_p{oz.phase_bits}_m{len(oz.moduli)}_{'u' if oz.unsigned_intra_block else 's'}_{prog.name}_{bm}x{bn}_sg{nsg}{sk_sfx}{sfx}",
            K=int(prog.k), N=int(prog.n), BM=bm, BN=bn,
            nsg=nsg, M_exact=int(prog.m), epilogue_spec=ep_spec, plan=plan,
            ozaki_cfg=oz.layout(prog.k),
            coherent_out=coh_out, coherent_out_volatile=coh_out_vol, split_k=splits, **trav_kw,
        )
        extra_md = (("dyn_args", tuple(spec.dyn_args)), ("fast_mma_image", f"ozaki3:p{oz.phase_bits}:m{len(oz.moduli)}")) + extra_md
    elif exec_cd == ExecCodomain.I8 and ExecCodomain.I8 in tspec.legal_codomains:
        k_hi, mr = int(tspec.k_hi), tspec.radix_spec
        is_direct_hw = (mr is not None) or tspec.direct_hw_i8 or tspec.direct_hw_i4
        lo_base_idx = len(tspec.hi_strata)
        nax_st = None if is_direct_hw else (
            tuple((s.k_start, s.k_len, s.micro, s.stream_prefix or f"w_s{lo_base_idx + si}_") for si, s in enumerate(tspec.lo_strata))
            if len(tspec.strata) >= 2 else ((k_hi, int(prog.k) - k_hi, tspec.lo_strata[0].micro, "w_"),)
        )
        mr_strata_arg = (
            tuple(
                (
                    int(st.k_start), int(st.k_len),
                    f"{st.stream_prefix}data", f"{st.stream_prefix}rscale",
                    int(st.radix_spec.base_a), int(st.radix_spec.base_w),
                    st.radix_spec.proven_k_window(), str(st.gain_stream),
                )
                for st in tspec.mr_strata
            )
            if (mr is not None and len(tspec.mr_strata) > 1) else None
        )
        ms_tag = f"_ms{len(mr_strata_arg)}" if mr_strata_arg is not None else ""
        raw_orp = dict(prog.metadata).get("out_radix_pack", (1, 1))
        out_rp = (int(raw_orp[0]), int(raw_orp[1])) if (isinstance(raw_orp, (tuple, list)) and len(raw_orp) == 2 and int(raw_orp[0]) > 1) else (1, 1)
        orp_tag = f"_orp{out_rp[0]}x{out_rp[1]}" if out_rp[0] > 1 else ""
        spec = mb.emit_nax_composed_gemm(
            f"air_nax_i8_{'mr_' + mr.pack_mode + ms_tag if mr is not None else ('hw' if is_direct_hw else 'pipe')}_hi{k_hi}_{prog.name}_{bm}x{bn}_sg{nsg}{f'_sm{smb}' if smb > 0 else ''}{orp_tag}{sk_sfx}{tsfx}{sfx}",
            K=int(prog.k), N=int(prog.n), BM=bm, BN=bn,
            atom_a="i8", atom_b=("i4" if tspec.direct_hw_i4 else "i8"),
            strata=nax_st, k_hi=k_hi, nsg=nsg,
            bk_step=(None if is_direct_hw else int(plan.bk)),
            pack_mode=(mr.packing if mr is not None else (1, 1)),
            base_a=(mr.base_a if mr is not None else 1),
            base_w=(mr.base_w if mr is not None else 64),
            K_win=(mr.proven_k_window() if mr is not None else None),
            mr_radix=mr, mr_stratum_radices=tuple(st.radix_spec for st in tspec.mr_strata) if mr_strata_arg else (),
            M_exact=int(prog.m), trans_a=ta, trans_b=tb, epilogue_spec=ep_spec, pub_mode=pub_mode, publish_wire_codec=pwc,
            plan=plan, sram_budget_bytes=sram_b, spec_kind="air_dyn",
            buf_names=({"A_hi": "A_hi", "W_hi": "W_hi", "A_lo": "X", "W_data": "W_pk", "sA": "SX", "sW": "SW", "O": "Y"} if mr is not None else None),
            use_coop_store=(False if mr is not None else None),
            skip_mask_block=(smb if is_direct_hw else 0),
            mr_strata=mr_strata_arg,
            mr_unsigned=bool(mr is not None and mr.unsigned_intra_block),
            out_radix_pack=out_rp, coherent_out=coh_out, coherent_out_volatile=coh_out_vol, split_k=splits, **lay_kw, **sp_kw, **trav_kw,
        )
        if mr is not None:
            extra_md = (("logical_bm", bm * int(mr.row_pack)), ("logical_bn", bn * int(mr.col_pack))) + extra_md
        extra_md = (("dyn_args", tuple(spec.dyn_args)), ("fast_mma_image", f"int8@int8:{'mr_' + mr.pack_mode if mr is not None else 'pipe'}:hi{k_hi}")) + extra_md
    elif tspec.is_direct_bf16 or tspec.is_direct_f32:
        a_atom, b_atom = _nax_atom(prog.inputs[0].primary_atom), _nax_atom(prog.inputs[1].primary_atom)
        if a_atom == "i8" or b_atom == "i8":
            raise ValueError(f"APPLE_NAX({prog.name!r}): forbidden bare dense INT8 materialization across all tiles")
        k_kind = "air_dyn" if (pub_mode or coh_out or smb > 0 or is_sparse_moe or splits > 1) else "gemm_bf16"
        spec = mb.emit_nax_composed_gemm(f"air_nax_gemm_{prog.name}_{bm}x{bn}_sg{nsg}{f'_sm{smb}' if smb > 0 else ''}{sk_sfx}{tsfx}{sfx}", K=int(prog.k), N=int(prog.n), BM=bm, BN=bn, atom_a=a_atom, atom_b=b_atom, nsg=nsg, M_exact=int(prog.m), trans_a=ta, trans_b=tb, pub_mode=pub_mode, publish_wire_codec=pwc, epilogue_spec=ep_spec, plan=plan, sram_budget_bytes=sram_b, spec_kind=k_kind, buf_names={"A_lo": "X", "W_data": "W", "sA": "SX", "sW": "SW", "O": "Y"}, skip_mask_block=smb, coherent_out=coh_out, coherent_out_volatile=coh_out_vol, split_k=splits, **lay_kw, **sp_kw, **trav_kw)
        if is_sparse_moe or coh_out or splits > 1:
            extra_md = (("dyn_args", tuple(spec.dyn_args)),) + extra_md
    else:
        if tspec.ozaki_spec is not None or tspec.radix_spec is not None or ExecCodomain.BF16 not in tspec.legal_codomains:
            raise ValueError(f"APPLE_NAX({prog.name!r}): illegal exec_codomain={exec_cd!r} for codec {eff_wc.label()!r} (legal={tspec.legal_codomains!r}); BF16 fallback forbidden")
        nax_st = (
            tuple((s.k_start, s.k_len, s.micro, s.stream_prefix or f"w_s{si}_") for si, s in enumerate(tspec.strata))
            if len(tspec.strata) >= 2 else ((0, int(prog.k), tspec.strata[0].micro, "w_"),)
        )
        spec = mb.emit_nax_composed_gemm(f"air_nax_bf16_pipe_{prog.name}_{bm}x{bn}_sg{nsg}{sk_sfx}{tsfx}{sfx}", K=int(prog.k), N=int(prog.n), BM=bm, BN=bn, atom_a="bf16", atom_b="bf16", strata=nax_st, nsg=nsg, bk_step=int(plan.bk), sram_budget_bytes=sram_b, plan=plan, M_exact=int(prog.m), trans_a=ta, trans_b=tb, pub_mode=pub_mode, publish_wire_codec=pwc, epilogue_spec=ep_spec, spec_kind="air_dyn", buf_names={"A_lo": "X", "O": "Y"}, coherent_out=coh_out, coherent_out_volatile=coh_out_vol, split_k=splits, **lay_kw, **sp_kw, **trav_kw)
        extra_md = (("dyn_args", tuple(spec.dyn_args)),) + extra_md
    cdiv = lambda a, d: (int(a) + int(d) - 1) // max(1, int(d))
    emd0 = dict(extra_md)
    eff_bm, eff_bn = int(emd0.get("logical_bm", bm)), int(emd0.get("logical_bn", bn))
    b_dim = max(1, int(prog.batch))
    sram_plan = max(0, int(plan.sram_bytes))
    contracts_out: list[KernelLaunchContract] = []
    if is_sparse_moe:
        assert ind is not None
        lm_sp, ln_sp = eff_bm, eff_bn
        max_tasks = sparse_tile_max_tasks(prog, lm_sp, ln_sp)
        compact_spec = mb.emit_sparse_tile_compact(f"{spec.name}_compact", num_groups=int(ind.group_count), N=int(prog.n), LM=lm_sp, LN=ln_sp, max_tasks=max_tasks)
        sp_sc: list[tuple[str, str, int]] = [("TILE_TASKS", "sparse_tile_tasks", max(1, max_tasks) * 16), ("INDIRECT_ARGS", "sparse_indirect_args", 16)]
        c_schema = tuple(compact_spec.dyn_args) or (("buf_r", "i32", "EXPERT_OFFSETS"), ("buf_w", "i32", "TILE_TASKS"), ("buf_w", "i32", "INDIRECT_ARGS"), ("tid", "", "tid"))
        contracts_out.append(KernelLaunchContract(compact_spec.name, (32, 1, 1), 0, min_ptr_align_bytes=16, launch_grid=(1, 1, 1), arg_schema=c_schema, scratch_overrides=tuple(sp_sc)))
        if sp_gather_a:
            tot_r_g = max(1, int(ind.ragged_extent.total_extent) or int(prog.m))
            a_is_bf16 = not (prog.inputs and prog.inputs[0].primary_atom is TensorAtom.INT8_SYM)
            gather_spec = mb.emit_sparse_gather_rows(f"{spec.name}_gather", tot_r=tot_r_g, K=int(prog.k), is_bf16=a_is_bf16, has_scales=(not a_is_bf16))
            xp_b_sz = tot_r_g * max(1, int(prog.k)) * (2 if a_is_bf16 else 1)
            g_sc = (*sp_sc, ("X_PERM", "sparse_x_perm", xp_b_sz), *((("SX_PERM", "sparse_sa_perm", tot_r_g * 4),) if not a_is_bf16 else ()))
            gemm_sc = (*sp_sc, ("X", "sparse_x_perm", xp_b_sz), ("A_lo", "sparse_x_perm", xp_b_sz), *((("SX", "sparse_sa_perm", tot_r_g * 4), ("sA", "sparse_sa_perm", tot_r_g * 4)) if not a_is_bf16 else ()))
            contracts_out.append(KernelLaunchContract(gather_spec.name, (128, 1, 1), 0, min_ptr_align_bytes=16, launch_grid=(tot_r_g, 1, 1), arg_schema=tuple(gather_spec.dyn_args), scratch_overrides=g_sc))
            contracts_out.append(KernelLaunchContract(spec.name, (spec.max_wg_size, 1, 1), sram_plan, min_ptr_align_bytes=16, launch_grid=(max(1, max_tasks), 1, 1), arg_schema=tuple(spec.dyn_args), scratch_overrides=gemm_sc, indirect_args_purpose="sparse_indirect_args"))
            extra_md = extra_md + (
                ("sparse_tile_worklist", True), ("sparse_max_tasks", max_tasks), ("sparse_gather_rows", True),
                ("sparse_tot_r", tot_r_g), ("sparse_a_is_bf16", a_is_bf16),
                ("compact_dyn_args", c_schema), ("gather_dyn_args", tuple(gather_spec.dyn_args)), ("dyn_args", tuple(spec.dyn_args)),
            )
            specs_out: tuple[Any, ...] = (compact_spec, gather_spec, spec)
        else:
            contracts_out.append(KernelLaunchContract(spec.name, (spec.max_wg_size, 1, 1), sram_plan, min_ptr_align_bytes=16, launch_grid=(max(1, max_tasks), 1, 1), arg_schema=tuple(spec.dyn_args), scratch_overrides=tuple(sp_sc), indirect_args_purpose="sparse_indirect_args"))
            extra_md = extra_md + (("sparse_tile_worklist", True), ("sparse_max_tasks", max_tasks), ("sparse_gather_rows", False), ("compact_dyn_args", c_schema), ("dyn_args", tuple(spec.dyn_args)))
            specs_out = (compact_spec, spec)
    elif splits > 1:
        if b_dim != 1:
            raise ValueError(f"APPLE_NAX split_k={splits} requires batch=1, got batch={b_dim}")
        red_spec = mb.emit_splitk_reduce_f32_to_bf16(
            f"{spec.name}_sk_reduce", M=int(prog.m), N=int(prog.n), split_k=splits,
            epilogue_spec=ep_spec, coherent_out=coh_out,
        )
        sk_sc = (("PARTIAL", "splitk_partial", b_dim * splits * int(prog.m) * int(prog.n) * 4),)
        specs_out = (spec, red_spec)
        dyn_a = tuple(emd0.get("dyn_args") or spec.dyn_args)
        contracts_out.append(KernelLaunchContract(spec.name, (spec.max_wg_size, 1, 1), sram_plan, min_ptr_align_bytes=16, launch_grid=(cdiv(int(prog.m), eff_bm), cdiv(int(prog.n), eff_bn), b_dim * splits), arg_schema=dyn_a, scratch_overrides=sk_sc))
        contracts_out.append(KernelLaunchContract(red_spec.name, (red_spec.max_wg_size, 1, 1), 0, min_ptr_align_bytes=16, launch_grid=(cdiv(int(prog.m) * int(prog.n), 256), 1, 1), arg_schema=tuple(red_spec.dyn_args), scratch_overrides=sk_sc))
    else:
        specs_out = (spec,)
        dyn_a = tuple(emd0.get("dyn_args") or ())
        contracts_out.append(KernelLaunchContract(spec.name, (spec.max_wg_size, 1, 1), sram_plan, min_ptr_align_bytes=16, launch_grid=(cdiv(int(prog.m), eff_bm), cdiv(int(prog.n), eff_bn), b_dim), arg_schema=dyn_a))
    art = _air_artifact(isa, prog, plan, node, compile_air_metallib(mb.build_ir(), cap), specs=specs_out, contracts=contracts_out)
    return replace(art, metadata=art.metadata + extra_md) if extra_md else art

def _parse_p_quant_atom(raw: Any, v_domain: Any) -> TensorAtom:
    if raw is None:
        q_atoms = (TensorAtom.FP8_E4M3, TensorAtom.INT8_SYM, TensorAtom.NVFP4_E2M1, TensorAtom.INT4_SYM)
        return TensorAtom(v_domain.primary_atom) if (v_domain is not None and v_domain.is_uniform and v_domain.primary_atom in q_atoms) else TensorAtom.BF16
    if isinstance(raw, TensorAtom): return raw
    if isinstance(raw, int) and not isinstance(raw, bool): return TensorAtom(raw)
    if isinstance(raw, str):
        tok = raw.strip().lower()
        for atom in TensorAtom:
            if tok in (atom.name.lower(), str(atom.value).lower()): return atom
    raise ValueError(f"Unsupported p_quant_atom={raw!r}")

def _transduce_attn_layout(tensor: Any, default_bs: int, default_row_s: int, default_col_s: int) -> tuple[tuple[int, ...], int, int]:
    layout = getattr(tensor, "layout", None)
    if layout is not None and len(layout.strides) >= 2:
        return (tuple(int(s) for s in layout.strides[:-2]) if len(layout.strides) >= 3 else (default_bs,)), int(layout.strides[-2]), int(layout.strides[-1])
    return (default_bs,), default_row_s, default_col_s

def _emit_apple_nax_2c_stream(prog: TileMonoidProgram, plan: ParetoTilePlan, node: NodeArch) -> LoweredDispatchArtifact:
    from .air_emitter import AirModuleBuilder, compile_air_metallib
    from .contract_ir import StreamingSoftmaxContract, StreamingSoftmaxSchedule
    if prog.kv_codec is not None or prog.indirect_domain is not None or prog.dual_view_kv is not None:
        raise ValueError(f"APPLE_NAX 2-contract stream cannot emit kv_codec/indirect/dual_view program {prog.name!r}; AOT solver must route to APPLE_SIMT")
    isa, cap, meta = LoweringISA.APPLE_NAX, _require_air_cap(node), dict(prog.metadata)
    sram_b, b_dim, q_len, kv_len = int(node.primary_cu.usable_sram_bytes), max(1, int(prog.batch)), int(prog.m), int(prog.k)
    d_k, d_v, causal = int(meta.get("D_k", 128)), int(meta.get("D_v", int(prog.n))), bool(meta.get("causal", False))
    bq, bkv, bv = int(plan.bm), int(plan.bk), int(plan.bn)
    num_warps, splits, stages = max(1, int(plan.num_subgroups)), max(1, int(plan.split_factor)), max(1, int(plan.stages))
    scale, causal_diag = 1.0 / math.sqrt(max(1, d_k)), 1
    for bn in prog.fold.body:
        if isinstance(bn, MapCoordNode):
            pd = dict(bn.params)
            if "scale" in pd or "causal_diag" in pd:
                scale, causal_diag = float(pd.get("scale", scale)), int(pd.get("causal_diag", causal_diag))
    qd, kd, vd = prog.inputs[0].domain, prog.inputs[1].domain, prog.inputs[2].domain
    p_quant_atom = _parse_p_quant_atom(meta.get("p_quant_atom", meta.get("p_atom")), vd)
    bs_q, sq_m, sq_d = _transduce_attn_layout(prog.inputs[0], q_len * d_k, d_k, 1)
    bs_k, sk_l, sk_d = _transduce_attn_layout(prog.inputs[1], kv_len * d_k, d_k, 1)
    bs_v, sv_l, sv_d = _transduce_attn_layout(prog.inputs[2], kv_len * d_v, d_v, 1)
    bs_o, so_m, so_d = _transduce_attn_layout(prog.epilogue.out_type, q_len * d_v, d_v, 1)
    q_layout = getattr(prog.inputs[0], "layout", None)
    batch_dims: tuple[int, ...] = tuple(int(x) for x in q_layout.shape[:-2]) if (q_layout is not None and len(q_layout.shape) >= 3 and math.prod(int(x) for x in q_layout.shape[:-2]) == b_dim) else (b_dim,)
    raw_bdims = meta.get("batch_dims")
    if isinstance(raw_bdims, (tuple, list)) and len(raw_bdims) > len(batch_dims) and math.prod(int(x) for x in raw_bdims) == b_dim:
        m_bs = tuple(meta.get(k) for k in ("batch_strides_q", "batch_strides_k", "batch_strides_v", "batch_strides_o"))
        if all(isinstance(s, (tuple, list)) and len(s) == len(raw_bdims) for s in m_bs):
            batch_dims = tuple(int(x) for x in raw_bdims)
            bs_q, bs_k, bs_v, bs_o = (tuple(int(x) for x in s) for s in m_bs)  # type: ignore[union-attr]
    sched = StreamingSoftmaxSchedule(bq=bq, bkv=bkv, full_dv_resident=bool(plan.full_dv_resident), use_exp2=True, split_causal_loops=True, conditional_rescale=True, rescale_threshold=0.0, reverse_causal_grid=causal, pipeline_stages=stages, num_warps=num_warps, q_domain=qd, k_domain=kd, v_domain=vd, p_quant_atom=p_quant_atom, split_kv=splits, swizzle_bits=int(plan.swizzle_bits), tile_program=prog)
    sc = replace(prog.source_contract, schedule=sched) if isinstance(prog.source_contract, StreamingSoftmaxContract) else StreamingSoftmaxContract(batch_dims=batch_dims, batch_strides_q=bs_q, batch_strides_k=bs_k, batch_strides_v=bs_v, batch_strides_o=bs_o, Q_len=q_len, KV_len=kv_len, D_k=d_k, D_v=d_v, stride_q_m=sq_m, stride_q_d=sq_d, stride_k_l=sk_l, stride_k_d=sk_d, stride_v_l=sv_l, stride_v_d=sv_d, stride_o_m=so_m, stride_o_d=so_d, scale=scale, softcap=float(meta.get("softcap", 0.0)), causal=causal, causal_diag=causal_diag, window_size=int(meta.get("window_size", 0)), save_lse=bool(meta.get("save_lse", False)), q_domain=qd, k_domain=kd, v_domain=vd, schedule=sched, index_gather=meta.get("index_gather"), adjoint_scatter=bool(meta.get("adjoint_scatter", False)))
    kname, mb = f"air_nax_attn_{prog.name}_q{bq}_kv{bkv}_sk{splits}", AirModuleBuilder(cap, module_name="mesh_solver_nax_attn")
    cdiv = lambda a, d: (int(a) + int(d) - 1) // max(1, int(d))
    gq, gv, sram_plan = cdiv(q_len, bq), cdiv(d_v, bv), max(0, int(plan.sram_bytes))
    s1_spec = mb.emit_streaming_softmax(kname, sc, num_splits=splits, bv_tile=bv, sram_budget_bytes=sram_b, plan=plan)
    if splits > 1:
        s2_spec = mb.emit_monoid_split_combine(f"{kname}_combine", total_batch=b_dim, Q_len=q_len, D_v=d_v, num_splits=splits)
        s1_schema = tuple([*(("buf_r", "bfloat", f"IN{i}") for i in range(len(prog.inputs))), ("buf_w", "float", "PARTIAL_O"), ("buf_w", "float", "PARTIAL_LSE")])
        s2_schema = (("buf_r", "float", "PARTIAL_O"), ("buf_r", "float", "PARTIAL_LSE"), ("buf_w", "bfloat", "O"))
        sc_ov = (("PARTIAL_O", "splitkv_partial", b_dim * splits * q_len * d_v * 4), ("PARTIAL_LSE", "splitkv_lse", b_dim * splits * q_len * 4))
        specs = [s1_spec, s2_spec]
        contracts = [
            KernelLaunchContract(s1_spec.name, (s1_spec.max_wg_size, 1, 1), sram_plan, min_ptr_align_bytes=16, launch_grid=(gq, gv, b_dim * splits), arg_schema=s1_schema, scratch_overrides=sc_ov),
            KernelLaunchContract(s2_spec.name, (s2_spec.max_wg_size, 1, 1), 0, min_ptr_align_bytes=16, launch_grid=(q_len, b_dim, 1), arg_schema=s2_schema, scratch_overrides=sc_ov),
        ]
    else:
        specs = [s1_spec]
        contracts = [KernelLaunchContract(s1_spec.name, (s1_spec.max_wg_size, 1, 1), sram_plan, min_ptr_align_bytes=16, launch_grid=(gq, gv, b_dim), flat_io_all_outputs=True)]
    return _air_artifact(isa, prog, plan, node, compile_air_metallib(mb.build_ir(), cap), specs=specs, contracts=contracts)

def _emit_apple_nax(prog: TileMonoidProgram, plan: ParetoTilePlan, node: NodeArch) -> LoweredDispatchArtifact:
    return _emit_apple_nax_2c_stream(prog, plan, node) if prog.is_two_contract_stream else _emit_apple_nax_contract(prog, plan, node)

def _emit_apple_simt(prog: TileMonoidProgram, plan: ParetoTilePlan, node: NodeArch) -> LoweredDispatchArtifact:
    from .tile_air_lowering import compile_chunked_c2_affine_scan_air_metallib, compile_split_reduction_air_metallib, compile_tile_monoid_air_metallib
    from .tile_monoid_ir import reject_dense_int8_materialization
    reject_dense_int8_materialization(prog)
    cap, skip_fwht = _require_air_cap(node), bool(dict(prog.metadata).get("skip_fwht", False))
    metadata = dict(prog.metadata)
    if (transducer := metadata.get("nax_activation_transducer")) is not None:
        from .air_emitter import AirModuleBuilder, compile_air_metallib
        from .nax_activation import activation_grid_columns, emit_activation_seam
        builder = AirModuleBuilder(cap)
        name = f"air_tm_seam_strata_{prog.name}"
        source_dtype = metadata["nax_activation_source_dtype"]
        cu = node.primary_cu
        columns = activation_grid_columns(transducer, cu.warp_size)
        subgroups = min(columns, cu.max_threads_per_tg // cu.warp_size,
                        (cu.max_warps_per_cu + cu.max_resident_tgs_per_cu - 1) // cu.max_resident_tgs_per_cu)
        if (producer := metadata.get("nax_activation_producer")) is not None:
            from .tile_air_lowering import emit_pointwise_nax_activation
            seam, ir = emit_pointwise_nax_activation(
                name, transducer, prog.m, producer, source_dtype, metadata["nax_activation_input_dtypes"],
                simd_width=cu.warp_size, subgroups=subgroups, cacheline_bytes=cu.cacheline_bytes, source_layout=metadata.get("nax_activation_source_layout"),
            )
        else:
            coherent_in_va = source_dtype == "bfloat" and bool(metadata.get("coherent_in_va"))
            seam, ir = emit_activation_seam(
                name + ("_cohva" if coherent_in_va else ""), transducer, prog.m, simd_width=cu.warp_size, subgroups=subgroups, cacheline_bytes=cu.cacheline_bytes,
                source_args=(("buf_r", source_dtype, "X"),), coherent_in_va=coherent_in_va,
                source_layout=metadata.get("nax_activation_source_layout"),
            )
        seam = builder._register(seam, ir)
        launch = KernelLaunchContract(
            seam.name, (seam.max_wg_size, 1, 1), 0,
            launch_grid=((columns + subgroups - 1) // subgroups, prog.m, 1), arg_schema=seam.dyn_args,
        )
        return _air_artifact(LoweringISA.APPLE_SIMT, prog, plan, node,
                             compile_air_metallib(builder.build_ir(), cap), specs=(seam,), contracts=(launch,))
    if isinstance(prog.op, ScanOp) and not prog.op.is_single_step and not prog.op.is_matrix_scan and int(plan.split_factor) > 1:
        mlib, reps = compile_chunked_c2_affine_scan_air_metallib(prog, splits=max(2, int(plan.split_factor)), cap=cap, plan=plan, node=node)
    elif int(plan.split_factor) > 1 and not prog.is_elementwise_map:
        sp = pass_split_reduction_axis(prog, splits=max(2, int(plan.split_factor)))
        mlib, reps = compile_split_reduction_air_metallib(sp, cap=cap, weight_codec=prog.weight_codec, kv_codec=prog.kv_codec, skip_fwht=skip_fwht, plan=plan, node=node)
    else:
        mlib, reps = compile_tile_monoid_air_metallib([prog], cap=cap, weight_codec=prog.weight_codec, kv_codec=prog.kv_codec, skip_fwht=skip_fwht, plan=plan, node=node)
    return _air_artifact(LoweringISA.APPLE_SIMT, prog, plan, node, mlib, reports=reps)

def _emit_apple_coprocessor(isa: LoweringISA, prog: TileMonoidProgram, plan: ParetoTilePlan, node: NodeArch) -> LoweredDispatchArtifact:
    from .tile_monoid_ir import reject_dense_int8_materialization
    reject_dense_int8_materialization(prog)
    bm, bn, bk = int(plan.bm), int(plan.bn), int(plan.bk)
    a_atom, b_atom = prog.inputs[0].primary_atom, prog.inputs[1].primary_atom
    if prog.weight_codec is not None:
        ts = lower_codec_to_transducer(prog.weight_codec, int(prog.k), node, skip_fwht=bool(dict(prog.metadata).get("skip_fwht", False)))
        key = "i4" if ts.direct_hw_i4 else "i8" if plan.exec_codomain == ExecCodomain.I8 else "bf16"
    else:
        key = "i4" if b_atom is TensorAtom.INT4_SYM else "bf16"
    engine, aot_lib, aux_key, sym_table = _COPROCESSOR_TABLE[isa]
    aux_sym, exec_sym, dtype_tag = sym_table[key]
    kname = f"{engine}_{dtype_tag}_{prog.name}_m{int(prog.m)}_n{int(prog.n)}_k{int(prog.k)}_{bm}x{bn}x{bk}"
    return LoweredDispatchArtifact(isa, plan, node.sku_id, plan.est_us, 1, (kname,), (KernelLaunchContract(kname, (1, 1, 1), 0, min_ptr_align_bytes=64),), aot_library=aot_lib, aot_symbol=exec_sym, frontier=prog.pareto_frontier, metadata=(("engine", engine), (aux_key, aux_sym), ("exec_symbol", exec_sym), ("dtype_tag", dtype_tag), ("m", int(prog.m)), ("n", int(prog.n)), ("k", int(prog.k)), ("bm", bm), ("bn", bn), ("bk", bk), ("split_factor", int(plan.split_factor)), ("a_atom", a_atom.value), ("b_atom", b_atom.value)))

def _attach_sm120_tc_grid(src: Any, grid: tuple[int, int, int]) -> Any:
    if getattr(src, "launch_grid", None) is not None:
        return src
    lc = getattr(src, "launch_contract", None)
    new_lc = replace(lc, launch_grid=grid) if lc is not None else KernelLaunchContract(str(getattr(src, "kernel_name", "sm120_tc")), tuple(getattr(src, "default_block", (128, 1, 1))), max(0, int(getattr(src, "smem_bytes", 0))), min_ptr_align_bytes=16, launch_grid=grid)
    return replace(src, launch_grid=grid, launch_contract=new_lc)

def _emit_sm120_tc(prog: TileMonoidProgram, plan: ParetoTilePlan, node: NodeArch) -> LoweredDispatchArtifact:
    from .tile_monoid_ir import reject_dense_int8_materialization
    reject_dense_int8_materialization(prog)
    meta = dict(prog.metadata)
    act_cd = meta.get("act_codomain")
    skip_fwht, exec_cd = bool(meta.get("skip_fwht", False)), plan.exec_codomain
    is_fp8 = prog.weight_codec is None and exec_cd == ExecCodomain.FP8
    is_nvfp4 = prog.weight_codec is None and exec_cd == ExecCodomain.FP4
    b, m, n, k, splits = max(1, int(prog.batch)), max(1, int(prog.m)), max(1, int(prog.n)), max(1, int(prog.k)), max(1, int(plan.split_factor))
    cdiv = lambda a, d: (int(a) + int(d) - 1) // max(1, int(d))
    srcs: Sequence[Any]
    if prog.is_two_contract_stream:
        from .sm120_tc_jit import lower_tc_streaming_softmax_to_sm120_cuda
        bq, bkv, save_lse = int(plan.bm), int(plan.bk), bool(meta.get("save_lse", False))
        is_bwd = (prog is not None and prog.ad_phase == ADPhase.BACKWARD)
        use_skv = splits > 1 and prog.indirect_domain is None and prog.dual_view_kv is None and not is_bwd
        fa_srcs = lower_tc_streaming_softmax_to_sm120_cuda(
            prog, is_bwd=is_bwd, paged=(prog.indirect_domain is not None and prog.dual_view_kv is None and not is_bwd),
            split_kv=(splits if use_skv else 1), dual_view_kv=prog.dual_view_kv,
            bq=bq, bkv=bkv, save_lse=save_lse, plan=plan, kv_codec=prog.kv_codec,
        )
        if use_skv and len(fa_srcs) == 2:
            srcs = (_attach_sm120_tc_grid(fa_srcs[0], (cdiv(m, bq), splits, b)), _attach_sm120_tc_grid(fa_srcs[1], (m, b, 1)))
        elif is_bwd:
            srcs = (_attach_sm120_tc_grid(fa_srcs[0], (cdiv(k, bkv), b, 1)),)
        else:
            srcs = (_attach_sm120_tc_grid(fa_srcs[0], (cdiv(m, bq), b, 1)),)
    else:
        bm, bn, bk, stages = int(plan.bm), int(plan.bn), int(plan.bk), int(plan.stages)
        from .sm120_tc_jit import lower_tc_gemm_to_sm120_cuda, lower_tc_splitk_gemm_to_sm120_cuda
        tc_kw: dict[str, Any] = {"bm": bm, "bn": bn, "bk": bk, "stages": stages, "plan": plan, "is_fp8": is_fp8, "is_nvfp4": is_nvfp4, "weight_codec": prog.weight_codec, "act_codomain": act_cd, "skip_fwht": skip_fwht}
        if splits > 1:
            s1, s2 = lower_tc_splitk_gemm_to_sm120_cuda(prog, split_k=splits, **tc_kw)
            bx2 = max(1, int(s2.default_block[0]))
            vec2 = max(1, int(dict(getattr(s2, "tile_config", ()) or ()).get("vec", 1)))
            srcs = (_attach_sm120_tc_grid(s1, (cdiv(n, bn), cdiv(m, bm), b * splits)), _attach_sm120_tc_grid(s2, (cdiv(b * m * n, bx2 * vec2), 1, 1)))
        else:
            s0 = lower_tc_gemm_to_sm120_cuda(prog, **tc_kw)
            srcs = (_attach_sm120_tc_grid(s0, (cdiv(n, bn), cdiv(m, bm), b)),)
    return _cuda_artifact(LoweringISA.SM120_TC, prog, plan, node, srcs)

def _emit_sm120_simt(prog: TileMonoidProgram, plan: ParetoTilePlan, node: NodeArch) -> LoweredDispatchArtifact:
    from .tile_monoid_ir import reject_dense_int8_materialization
    reject_dense_int8_materialization(prog)
    skip_fwht = bool(dict(prog.metadata).get("skip_fwht", False))
    if isinstance(prog.op, ScanOp) and not prog.op.is_single_step and not prog.op.is_matrix_scan and int(plan.split_factor) > 1:
        from .sm120_jit_codegen import lower_chunked_c2_affine_scan_to_sm120_cuda
        srcs: Sequence[Any] = lower_chunked_c2_affine_scan_to_sm120_cuda(prog, splits=max(2, int(plan.split_factor)), plan=plan)
    else:
        from .sm120_jit_codegen import lower_tile_monoid_to_sm120_cuda
        srcs = (lower_tile_monoid_to_sm120_cuda(prog, plan=plan, weight_codec=prog.weight_codec, kv_codec=prog.kv_codec, skip_fwht=skip_fwht),)
    return _cuda_artifact(LoweringISA.SM120_SIMT, prog, plan, node, srcs)


def _emit_python_ref(prog: TileMonoidProgram, plan: ParetoTilePlan, node: NodeArch) -> LoweredDispatchArtifact:
    """Universal bottom lowerer: literal nested Python for-loops with ``.tolist()`` and sync at every loop depth."""
    ep_plan = resolve_canonical_epilogue(prog)
    ta = prog.op.trans_a if isinstance(prog.op, ContractOp) else bool(dict(prog.metadata).get("trans_a", False))
    tb = prog.op.trans_b if isinstance(prog.op, ContractOp) else bool(dict(prog.metadata).get("trans_b", True))
    ep_expr: ScalarExpr | None = ep_plan.scalar_expr if isinstance(ep_plan.scalar_expr, ScalarExpr) else (scalar_expr_from_op(ep_plan.act) if ep_plan.act else None)
    alpha, softcap = float(ep_plan.alpha), float(ep_plan.softcap)
    kname = f"python_ref_{prog.name}"

    def _apply_ep(v: float) -> float:
        if ep_plan.scalar_expr is not None and ep_expr is not None:
            return eval_scalar_expr(ep_expr, {"x": v})
        if alpha != 1.0: v *= alpha
        if softcap > 0.0: v = eval_scalar_expr(scalar_expr_from_op("softcap", alpha=softcap), {"x": v})
        if ep_expr is not None: v = eval_scalar_expr(ep_expr, {"x": v})
        return v

    def _run_python_ref(*inputs: Any, sync: Callable[[], None] | None = None) -> list[Any]:
        _sync = sync if sync is not None else (lambda: None)
        _sync()
        raw = [x.tolist() if hasattr(x, "tolist") else x for x in inputs]
        if prog.has_contraction and not prog.is_two_contract_stream:
            A, B = raw[0], raw[1]
            m_dim, n_dim, k_dim = int(prog.m), int(prog.n), int(prog.k)
            out: list[list[float]] = []
            for i in range(m_dim):
                _sync()
                row: list[float] = []
                for j in range(n_dim):
                    _sync()
                    acc = 0.0
                    for k_i in range(k_dim):
                        _sync()
                        av = float(A[k_i][i] if ta else A[i][k_i])
                        bv = float(B[j][k_i] if tb else B[k_i][j])
                        acc += av * bv
                    row.append(_apply_ep(acc))
                out.append(row)
            return out
        if isinstance(prog.op, IndexMapOp) and prog.op.kind in ("shift_prev", "shift_next"):
            meta_sp = dict(prog.metadata)
            b_sp = max(1, int(meta_sp.get("batch", prog.batch)))
            l_sp = max(1, int(meta_sp.get("seq_len", prog.m)))
            d_sp = max(1, int(meta_sp.get("d_state", prog.n)))
            is_next_sp = (prog.op.kind == "shift_next")
            def _flatten(obj: Any) -> list[float]:
                if isinstance(obj, list):
                    acc_f: list[float] = []
                    for item in obj:
                        acc_f.extend(_flatten(item))
                    return acc_f
                return [float(obj)]
            flat_in = _flatten(raw[0])
            out_sp: list[list[list[float]]] = []
            for bi in range(b_sp):
                b_mat: list[list[float]] = []
                for ti in range(l_sp):
                    _sync()
                    if (ti == l_sp - 1) if is_next_sp else (ti == 0):
                        b_mat.append([0.0] * d_sp)
                    else:
                        base_i = (bi * l_sp + (ti + 1 if is_next_sp else ti - 1)) * d_sp
                        b_mat.append([_apply_ep(flat_in[base_i + di]) for di in range(d_sp)])
                out_sp.append(b_mat)
            return out_sp[0] if b_sp == 1 else out_sp
        if isinstance(prog.op, PointwiseOp):
            ex = prog.op.expr
            A0 = raw[0]
            B0 = raw[1] if len(raw) > 1 else None
            out_pw: list[list[float]] = []
            for i, row_a in enumerate(A0):
                _sync()
                row_b = B0[i] if (B0 is not None and i < len(B0)) else None
                out_r: list[float] = []
                for j, xv in enumerate(row_a):
                    _sync()
                    env = {"x": float(xv), "y": float(row_b[j]) if (row_b is not None and j < len(row_b)) else 0.0}
                    out_r.append(_apply_ep(eval_scalar_expr(ex, env)))
                out_pw.append(out_r)
            return out_pw
        if isinstance(prog.op, RowFoldOp):
            cir = prog.monoid.resolved_combine_ir
            A0 = raw[0]
            out_rf: list[list[float]] = []
            for row_a in A0:
                _sync()
                state = [float(v) for v in cir.identities]
                for xv in row_a:
                    _sync()
                    lifted = [eval_scalar_expr(le, {"x": float(xv)}) for le in cir.lift_exprs]
                    c_env: dict[str, float] = {}
                    for ci, cn in enumerate(cir.scalar_carriers):
                        c_env[f"a_{cn}"] = state[ci]
                        c_env[f"b_{cn}"] = lifted[ci]
                    state = [eval_scalar_expr(ce, c_env) for ce in cir.combine_exprs]
                f_env = {cn: state[ci] for ci, cn in enumerate(cir.scalar_carriers)}
                out_rf.append([_apply_ep(eval_scalar_expr(fe, f_env)) for fe in cir.finalize_exprs])
            return out_rf
        return raw[0] if raw else []

    lc = KernelLaunchContract(kname, (1, 1, 1), 0, min_ptr_align_bytes=1, launch_grid=(1, 1, 1))
    return LoweredDispatchArtifact(
        LoweringISA.PYTHON_REF, plan, node.sku_id, plan.est_us, 1, (kname,), (lc,),
        frontier=prog.pareto_frontier, metadata=(("universal_bottom", True),), python_ref_fn=_run_python_ref,
    )


def _bind_isa(fn: Callable[[LoweringISA, TileMonoidProgram, ParetoTilePlan, NodeArch], LoweredDispatchArtifact], isa: LoweringISA) -> EmitterFn:
    return lambda p, pl, n: fn(isa, p, pl, n)

EMITTERS: dict[LoweringISA, EmitterFn] = {
    LoweringISA.APPLE_NAX: _emit_apple_nax,
    LoweringISA.APPLE_SIMT: _emit_apple_simt,
    LoweringISA.APPLE_ANE: _bind_isa(_emit_apple_coprocessor, LoweringISA.APPLE_ANE),
    LoweringISA.APPLE_SME2: _bind_isa(_emit_apple_coprocessor, LoweringISA.APPLE_SME2),
    LoweringISA.SM120_TC: _emit_sm120_tc,
    LoweringISA.SM120_SIMT: _emit_sm120_simt,
    LoweringISA.PYTHON_REF: _emit_python_ref,
}
assert set(EMITTERS.keys()) == set(LoweringISA), "Incomplete LoweringISA emitter table"


def _plan_compatible_with_node(prog: TileMonoidProgram, plan: ParetoTilePlan, node: NodeArch) -> bool:
    if not node.supports_isa(plan.lowering_isa): return False
    return not (prog.arch_name and str(prog.arch_name).strip().lower() != str(node.sku_id).strip().lower())

def _replace_plan_in_frontier(frontier: tuple[ParetoTilePlan, ...], old_plan: ParetoTilePlan, new_plan: ParetoTilePlan) -> tuple[ParetoTilePlan, ...]:
    if not frontier: return (new_plan,)
    out = [new_plan if p == old_plan else p for p in frontier]
    return tuple(out) if any(p == old_plan for p in frontier) else tuple(out) + (new_plan,)

def _merge_epilogue_op_kinds(prog: TileMonoidProgram, extra_ops: Sequence[Any]) -> TileMonoidProgram:
    if not extra_ops: return prog
    raw_ex = prog.epilogue_op_kinds
    ex_seq: Sequence[Any] = raw_ex if isinstance(raw_ex, (tuple, list)) else ((raw_ex,) if raw_ex else ())
    merged, seen = [], set()
    for item in (*ex_seq, *extra_ops):
        if (norm := str(getattr(item, "expr_kind", item) or "").strip().lower()) and norm not in seen:
            seen.add(norm); merged.append(item)
    return replace(prog, epilogue_op_kinds=tuple(merged))

def _slice_split_stage_artifact(art: LoweredDispatchArtifact, split_stage: SplitStage) -> LoweredDispatchArtifact:
    idx = split_stage - 1
    if idx < 0 or idx >= len(art.kernel_names):
        return art
    return replace(
        art,
        stage_count=1,
        kernel_names=(art.kernel_names[idx],),
        launch_contracts=(art.launch_contracts[idx],) if idx < len(art.launch_contracts) else art.launch_contracts,
        cuda_sources=(art.cuda_sources[idx],) if idx < len(art.cuda_sources) else (),
        air_reports=(art.air_reports[idx],) if idx < len(art.air_reports) else (),
        air_ir_bodies=(art.air_ir_bodies[idx],) if idx < len(art.air_ir_bodies) else (),
    )


def _emit_with_split_stage(
    prog: TileMonoidProgram,
    plan: ParetoTilePlan,
    node: NodeArch,
) -> LoweredDispatchArtifact:
    split_stage = prog.split_stage
    orig_prog = prog.split_original_prog
    if split_stage is not None and isinstance(orig_prog, TileMonoidProgram):
        eff_orig = orig_prog
        if split_stage == SplitStage.FINAL and (ep_k := prog.epilogue_op_kinds):
            eff_orig = _merge_epilogue_op_kinds(eff_orig, ep_k if isinstance(ep_k, (tuple, list)) else (ep_k,))
        eff_orig = replace(eff_orig, selected_plan=plan)
        full_art = EMITTERS[plan.lowering_isa](eff_orig, plan, node)
        if len(full_art.kernel_names) >= 2:
            return _slice_split_stage_artifact(full_art, split_stage)
        if plan.lowering_isa is LoweringISA.SM120_SIMT and split_stage == SplitStage.FINAL:
            from .sm120_jit_codegen import emit_sm120_monoid_fold_cuda
            fold_src = emit_sm120_monoid_fold_cuda(prog.monoid.resolved_combine_ir, carrier_vec_len=int(prog.n))
            return _cuda_artifact(LoweringISA.SM120_SIMT, prog, plan, node, (fold_src,))
        return full_art
    return EMITTERS[plan.lowering_isa](prog, plan, node)


def solve_and_lower(prog: TileMonoidProgram, node: NodeArch, *, measure_fn: Callable[[ParetoTilePlan], float] | None = None, force_resolve: bool = False) -> LoweredDispatchArtifact:
    if prog.split_stage is not None and isinstance(orig_prog := prog.split_original_prog, TileMonoidProgram):
        eff_plan = prog.selected_plan or orig_prog.selected_plan
        if force_resolve or eff_plan is None or not _plan_compatible_with_node(orig_prog, eff_plan, node):
            solved_orig = pass_select_pareto_tile_plans(pass_elaborate_multi_stratum_domains(orig_prog, node), node, measure_fn=measure_fn)
            eff_plan = solved_orig.selected_plan
        if eff_plan is None:
            raise RuntimeError(f"No feasible lowering plan for split stage of {prog.name!r} on {node.sku_id!r}")
        return _emit_with_split_stage(prog, eff_plan, node)
    type_check_program(prog, weight_codec=prog.weight_codec, kv_codec=prog.kv_codec)
    existing = prog.selected_plan
    if not force_resolve and existing is not None and _plan_compatible_with_node(prog, existing, node):
        solved = prog
        plan: ParetoTilePlan | None = replace(existing, est_us=round(float(measure_fn(existing)), 3)) if measure_fn is not None else existing
        if plan is not existing:
            assert plan is not None
            solved = replace(solved, selected_plan=plan, pareto_frontier=_replace_plan_in_frontier(solved.pareto_frontier, existing, plan))
    else:
        solved = pass_select_pareto_tile_plans(pass_elaborate_multi_stratum_domains(prog, node), node, measure_fn=measure_fn)
        plan = solved.selected_plan
    if plan is None: raise RuntimeError(f"No feasible lowering plan for {prog.name!r} on {node.sku_id!r}")
    return EMITTERS[plan.lowering_isa](solved, plan, node)


@dataclass(frozen=True)
class LoweredSolvedGraph:
    solved_graph: Any; artifacts: tuple[tuple[str, LoweredDispatchArtifact], ...]; total_est_us: float
    solver_ledger: SolverLedger = EMPTY_SOLVER_LEDGER

    def __post_init__(self) -> None:
        require_solver_ledger(self.solver_ledger, context="LoweredSolvedGraph")
        if (parent := getattr(self.solved_graph, "solver_ledger", None)) is not None:
            self.solver_ledger.assert_preserves(parent, pass_name="LoweredSolvedGraph")

    @property
    def node_sku(self) -> str: return str(getattr(self.solved_graph, "node_sku", ""))
    @property
    def total_arena_bytes(self) -> int: return int(getattr(self.solved_graph, "total_arena_bytes", 0))
    @property
    def fused_seam_count(self) -> int: return int(getattr(self.solved_graph, "fused_seam_count", 0))
    @property
    def materialized_seam_count(self) -> int: return int(getattr(self.solved_graph, "materialized_seam_count", 0))
    def recover_source(self) -> Any: return self.solved_graph.recover_source()


def lower_solved_tile_graph(solved: SolvedTileGraph, node: NodeArch, *, measure_fn: Callable[[Any], float] | None = None) -> LoweredSolvedGraph:
    lowered: list[tuple[str, LoweredDispatchArtifact]] = []; updated_ops: list[SolvedTileOp] = []
    for op in solved.ops:
        if (prog := op.tile_program) is None: raise ValueError(f"SolvedTileOp {op.op_id!r} missing pre-lifted TileMonoidProgram")
        if op.fused_epilogue_ops: prog = _merge_epilogue_op_kinds(prog, op.fused_epilogue_ops)
        orig_plan = op.plan
        if orig_plan is None or orig_plan.lowering_isa is not op.lowering_isa:
            raise ValueError(f"SolvedTileOp {op.op_id!r} missing or mismatched ParetoTilePlan")
        if prog.split_stage is None:
            type_check_program(prog, weight_codec=prog.weight_codec, kv_codec=prog.kv_codec)
        plan = orig_plan
        if measure_fn is not None:
            plan = replace(orig_plan, est_us=round(float(measure_fn(orig_plan)), 3))
            prog = replace(prog, selected_plan=plan, pareto_frontier=_replace_plan_in_frontier(prog.pareto_frontier, orig_plan, plan))
            updated_ops.append(replace(op, plan=plan, est_us=float(plan.est_us), tile_program=prog))
        else: updated_ops.append(op if prog is op.tile_program else replace(op, tile_program=prog))
        lowered.append((op.op_id, _emit_with_split_stage(prog, plan, node)))
    if measure_fn is not None:
        total_est_us = round(sum(float(art.est_us) for _, art in lowered), 3)
        out_solved = replace(solved, ops=tuple(updated_ops), dp_plan=replace(solved.dp_plan, total_est_us=total_est_us))
    else:
        total_est_us = float(solved.dp_plan.total_est_us)
        out_solved = solved if all(u is o for u, o in zip(updated_ops, solved.ops)) else replace(solved, ops=tuple(updated_ops))
    return LoweredSolvedGraph(out_solved, tuple(lowered), total_est_us, solver_ledger=out_solved.solver_ledger)


__all__ = [
    "EMITTERS", "EmitterFn", "IndirectGridSpec", "LoweredDispatchArtifact",
    "LoweredSolvedGraph", "extract_indirect_grid_spec", "lower_solved_tile_graph", "solve_and_lower",
]
