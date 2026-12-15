# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single Parametric SM120 Tensor-Core MMA/TMA C1 Contraction & FlashAttention Transducer."""

from __future__ import annotations

from .node_annotations import ADPhase

from .physical_types import KernelKind, RopeLayout

from .operation_types import MonoidKind, StageRole
from .codec_types import BufferDtype, MicroAtom, Packing, ScaleEncoding, ScaleGranularity, Direction, ExecCodomain, StreamRole, StratumKind

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import inspect
import math
import re
from typing import Any

from .abi_schema import emit_tail_scale_offset_c_expr
from .basis_gauge_types import OrthoKind, RAD_FWHT64_BASIS, type_check_program
from .codec_algebra import (
    AtomKind,
    CodecAtom,
    CodecExpr,
    DiagonalGauge,
    KVCacheCodec,
    MixedRadixPack,
    OrthoWrap,
    OzakiCrtCode,
    ScaleFmt,
    SparseOutlierSplit,
    StreamLutCode,
    crt_garner_constants,
)
from .codec_micro_ir import (
    DequantAtomOp, LoadBitsOp, ScaleApplyOp,
    CodecMicroProgram,
    CodecTransducerSpec,
    Sm120CopackedTileSpec,
    TransducerStratum,
    describe_sm120_copacked_tile,
    emit_codec_cuda,
    lift_domain_to_codec_expr,
    lower_codec_expr,
    lower_codec_to_transducer,
    plan_sm120_cta_lut_preload,
    plan_sm120_sub4_decode_cost,
    sm120_raw_payload,
)
from .scheduled_tile_ir import (
    sm120_fragment_windows, sm120_ozaki_blocks, sm120_product_passes, sm120_sparse_tail_v4, sm120_stage_bytes, sm120_staging,
)
from .contract_ir import IndexGatherSpec, MixedTensorDomain, StratumSpec, TensorAtom
from .sm120_jit_codegen import (
    EpilogueOp,
    Sm120CompiledKernel,
    Sm120JitCache,
    Sm120JitKernelSource,
    _build_jit_source,
    _collect_effective_epilogues,
    get_default_sm120_jit_cache,
)
from .sm120_nvrtc_runtime import (
    SM120_FULL_WARP_XOR_MASKS_DESC as _SM120_FULL_WARP_XOR_MASKS_DESC,
    SM120_QUAD_XOR_MASKS,
    TC_NVRTC_PRELUDE,
    cuda_codec_params_and_call_args,
    cuda_codec_spec_type,
    emit_scalar_epilogue_ops as _emit_scalar_epilogue_stmts,
    emit_smem_swizzle_fn,
    emit_xor_reduce_stmts,
    extract_guard_bounds,
    fmt_f32,
    sanitize_ident,
)
from .tile_monoid_ir import (
    ContractNode,
    LayoutMorphism,
    MapCoordNode,
    ParetoTilePlan,
    TileMonoidProgram,
    resolve_canonical_epilogue,
)

_RAW_CTY_MAP = {"u8": "uint8_t", "i8": "int8_t", "u16": "uint16_t", "u32": "uint32_t", "bf16": "uint16_t", "f16": "uint16_t", "f32": "float"}
_LOG2E = 1.4426950408889634074
_LN2 = 0.6931471805599453094

_NVFP4_MMA_HELPER = """\
__device__ __forceinline__ void mma_nvfp4_e2m1_m16n8k64(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{0,0},{%11},{0,0};\\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
#else
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}
__device__ __forceinline__ uint32_t load_sf4_u32(
    const uint8_t* base, int32_t row, int32_t max_r, int32_t sf_cols, int32_t sf_c0, int32_t sf_end) {
    if (row >= max_r || sf_c0 >= sf_end) return 0U;
    const uint8_t* p = base + (int64_t)row * sf_cols + sf_c0;
    if (sf_c0 + 4 <= sf_end && ((reinterpret_cast<uintptr_t>(p) & 3ULL) == 0ULL)) return *reinterpret_cast<const uint32_t*>(p);
    uint32_t v = 0U;\n#pragma unroll
    for (int i = 0; i < 4; ++i) if (sf_c0 + i < sf_end) v |= (static_cast<uint32_t>(p[i]) << (i * 8));
    return v;
}
"""
_MXFP8_MMA_HELPER = """\
__device__ __forceinline__ void mma_mxf8_e4m3_m16n8k32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{0,0},{%11},{0,0};\\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
#else
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}
"""
_MXFP4_MMA_HELPER = """\
__device__ __forceinline__ void mma_mxf4_e4m3_e2m1_m16n8k32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{0,0},{%11},{0,0};\\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
#else
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}
"""
_S8_MMA_HELPER = """\
__device__ __forceinline__ void mma_s8_m16n8k32(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, int32_t c0, int32_t c1, int32_t c2, int32_t c3) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(c0), "r"(c1), "r"(c2), "r"(c3));
}
"""


def _collect_epilogues(prog: TileMonoidProgram | None, epilogue_ops: Sequence[Any]) -> tuple[EpilogueOp, ...]:
    return _collect_effective_epilogues(prog, epilogue_ops, scalar_only=True, emitter_label="TC")


def _emit_epilogue_fn(ep_ops: tuple[EpilogueOp, ...], *, res_is_bf16: bool, res_is_i8: bool = False) -> tuple[list[str], list[tuple[str, str, str]], list[str], str]:
    if not ep_ops:
        return [], [], [], ""
    stmts, extra_p, feats = _emit_scalar_epilogue_stmts("v", ep_ops, col_expr="col", out_idx_expr="out_idx", res_is_bf16=res_is_bf16, res_is_i8=res_is_i8, indent="    ")
    fn = [f"__device__ __forceinline__ float tc_apply_ep(float v, int32_t col, int64_t out_idx{''.join(f', {d}' for d, _, _ in extra_p)}) {{", *stmts, "    return v;", "}"]
    return fn, extra_p, feats, "".join(f", {n}" for _, n, _ in extra_p)


def _emit_tc_kernel(
    *, kname: str, helpers: Sequence[str], params: Sequence[tuple[str, str, str]], body_stmts: Sequence[str],
    program_kind: str, monoid_kind: MonoidKind, tile_config: tuple[tuple[str, Any], ...], epilogue_ops: tuple[EpilogueOp, ...],
    threads: int, smem_bytes: int, features: Sequence[str], stage_role: StageRole, output_param_names: tuple[str, ...],
    weight_param_names: tuple[str, ...] = (), launch_bounds: int | None = None,
    launch_grid: tuple[int, int, int] | None = None, ptr_bindings: tuple[tuple[str, str, str], ...] = (),
) -> Sm120JitKernelSource:
    lb = f"__launch_bounds__({launch_bounds}) " if launch_bounds is not None else ""
    sig = ",\n    ".join(p[0] for p in params)
    return _build_jit_source(
        kernel_name=kname, helpers=list(helpers),
        body_lines=[f'extern "C" __global__ void {lb}{kname}(\n    {sig}\n) {{', *body_stmts, "}"],
        program_kind=program_kind, monoid_kind=monoid_kind, tile_config=tile_config, epilogue_ops=epilogue_ops,
        params=params, default_block=(threads, 1, 1), smem_bytes=smem_bytes, features=features,
        stage_role=stage_role, output_param_names=output_param_names, weight_param_names=weight_param_names,
        launch_grid=launch_grid, ptr_bindings=ptr_bindings,
    )


def _resolve_out_bf16(prog: TileMonoidProgram | None, out_bf16: bool | None) -> bool:
    return bool(out_bf16) if out_bf16 is not None else bool(prog is not None and prog.outputs and prog.outputs[0].primary_atom == TensorAtom.BF16)


def _resolve_out_codomain(
    prog: TileMonoidProgram | None,
    out_bf16: bool | None,
    out_codomain: ExecCodomain | None = None,
    *,
    default_codomain: ExecCodomain = ExecCodomain.F32,
) -> ExecCodomain:
    if out_codomain is not None:
        if out_codomain not in (ExecCodomain.I8, ExecCodomain.BF16, ExecCodomain.F32):
            raise NotImplementedError(f"TODO: SM 120 TC output codomain {out_codomain!r} not implemented")
        return out_codomain
    pm = getattr(prog, "page_map", None) if prog is not None else None
    if pm is not None and getattr(pm, "output", None) is not None:
        return ExecCodomain.I8
    if out_bf16 is not None:
        return ExecCodomain.BF16 if out_bf16 else ExecCodomain.F32
    if prog is not None and prog.outputs:
        pa = prog.outputs[0].primary_atom
        if pa == TensorAtom.INT8_SYM:
            return ExecCodomain.I8
        if pa == TensorAtom.BF16:
            return ExecCodomain.BF16
        if pa == TensorAtom.FP32:
            return ExecCodomain.F32
        raise NotImplementedError(f"TODO: SM 120 TC output TensorAtom {pa!r} not implemented")
    return default_codomain


def _emit_codec_cuda_for_codomain(
    micro: CodecMicroProgram,
    fn_name: str,
    *,
    codomain: ExecCodomain,
    row_var: str | None = None,
) -> str:
    if codomain not in (ExecCodomain.I8, ExecCodomain.F32):
        raise NotImplementedError(f"TODO: SM 120 emit_codec_cuda unsupported codomain={codomain!r}")
    if "codomain" in inspect.signature(emit_codec_cuda).parameters:
        return emit_codec_cuda(micro, fn_name, codomain=codomain, row_var=row_var)
    from .codec_micro_ir import CodecMicroEmitter, CudaBackend
    return CodecMicroEmitter(CudaBackend(codomain, row_var=row_var)).emit(micro, fn_name)


_SM120_I8_MICRO_ATOMS = frozenset({
    MicroAtom.ZERO, MicroAtom.INT2, MicroAtom.INT4, MicroAtom.INT8,
    MicroAtom.LUT_I8, MicroAtom.LATTICE_E8_I8, MicroAtom.LATTICE_D4_I8,
    MicroAtom.RANS_I8, MicroAtom.MEALY_RANS_I8, MicroAtom.MIXED_RADIX_I8,
    MicroAtom.OZAKI_CRT_I8,
})


def _codec_micro_supports_i8(micro: CodecMicroProgram | None, st: TransducerStratum | None = None) -> bool:
    if micro is None:
        return False
    from .codec_micro_ir import CombineStrataOp, DiagonalGaugeOp, MmseGainOp, OrthoTransformOp
    from .codec_types import CombineKind
    if any(
        isinstance(op, (OrthoTransformOp, DiagonalGaugeOp, MmseGainOp))
        or (isinstance(op, CombineStrataOp) and op.kind != CombineKind.SPARSE_OUTLIER)
        for op in micro.ops
    ):
        return False
    if any(isinstance(op, ScaleApplyOp) and op.scale_fmt == ScaleEncoding.FP16_ZP for op in micro.ops):
        return False
    deqs = [op for op in micro.ops if isinstance(op, DequantAtomOp)]
    if not deqs:
        return False
    if all((op.output_codomain == ExecCodomain.I8) or (op.atom_kind in _SM120_I8_MICRO_ATOMS) for op in deqs):
        return True
    return bool(st is not None and (ExecCodomain.I8 in st.legal_codomains or st.stratum_kind in (StratumKind.PIPE_I8, StratumKind.DIRECT_I8)))


def _codec_micro_has_blk_scale(micro: CodecMicroProgram | None) -> bool:
    return bool(
        micro is not None
        and any((not sp.is_scalar) and sp.role == StreamRole.SCALE and sp.block_bytes > 0 for sp in micro.inputs)
    )


def _extract_i8_blk_scale_loader(
    micro: CodecMicroProgram | None, arg_prefix: str, nkb_expr: str,
) -> Callable[[str, str], str] | None:
    if micro is None:
        return None
    sc_specs = [sp for sp in micro.inputs if (not sp.is_scalar) and sp.role == StreamRole.SCALE and sp.block_bytes > 0]
    if len(sc_specs) != 1:
        return None
    sp = sc_specs[0]
    sc_ops = [op for op in micro.ops if isinstance(op, ScaleApplyOp) and op.scale_buf == sp.name]
    if sc_ops and int(sc_ops[0].block_size) != 64:
        return None
    sfmt = sc_ops[0].scale_fmt if sc_ops else ScaleEncoding.F32
    if sfmt == ScaleEncoding.FP16_ZP:
        return None
    sym = f"{arg_prefix}{sp.name}"
    if sp.dtype == BufferDtype.F32 or sfmt == ScaleEncoding.F32:
        return lambda col_e, kb_e: f"__ldg(&{sym}[(int64_t)({col_e}) * ({nkb_expr}) + ({kb_e})])"
    if sp.dtype == BufferDtype.F16 or sfmt == ScaleEncoding.FP16:
        return lambda col_e, kb_e: f"__half2float(*reinterpret_cast<const __half*>(&{sym}[(int64_t)({col_e}) * ({nkb_expr}) + ({kb_e})]))"
    if sp.dtype == BufferDtype.U8 and sfmt == ScaleEncoding.E4M3:
        return lambda col_e, kb_e: f"fp8_e4m3_to_f32(static_cast<uint8_t>({sym}[(int64_t)({col_e}) * ({nkb_expr}) + ({kb_e})]))"
    if sp.dtype == BufferDtype.U8 and sfmt == ScaleEncoding.E8M0:
        return lambda col_e, kb_e: f"__uint_as_float(static_cast<uint32_t>({sym}[(int64_t)({col_e}) * ({nkb_expr}) + ({kb_e})]) << 23U)"
    return None


def _emit_s8_blk64_scaled_mma_lines(
    *, tm: int, tn: int, bk_sub: int, row_v4: int, swz_fn: str,
    blk_sc_loader: Callable[[str, str], str] | None, nkb_expr: str, k_tile_expr: str,
    extra_col_mul: str = "", extra_scalar_mul: str = "", a_blk_sc_sym: str = "",
    sb_sym: str = "sB", acc_sym: str = "acc", single_row_a: bool = False,
    indent: str = "            ",
) -> list[str]:
    lines: list[str] = []
    for kb_s in range(bk_sub):
        kb_e = f"(({k_tile_expr}) * {bk_sub} + {kb_s})" if bk_sub > 1 else f"({k_tile_expr})"
        lines.append(f"{indent}{{")
        lines.append(f"{indent}    int32_t t_acc[{tm}][{tn}][4];")
        lines.append(f"{indent}    #pragma unroll")
        lines.append(f"{indent}    for (int mi = 0; mi < {tm}; ++mi) for (int ni = 0; ni < {tn}; ++ni) t_acc[mi][ni][0] = t_acc[mi][ni][1] = t_acc[mi][ni][2] = t_acc[mi][ni][3] = 0;")
        for sub_k in (kb_s * 2, kb_s * 2 + 1):
            lines.append(f"{indent}    {{")
            lines.extend(_emit_mma_inner_loop(
                tm=tm, tn=tn, k_per_stage=bk_sub * 2, row_v4=row_v4, swz_fn=swz_fn,
                mma_fn="mma_s8_m16n8k32", is_s8=True, indent=indent + "        ",
                sb_sym=sb_sym, acc_sym="t_acc", kk_expr=str(sub_k), single_row_a=single_row_a,
            ))
            lines.append(f"{indent}    }}")
        lines.append(f"{indent}    const int32_t _kbi = {kb_e}, _t_col_off = (lane & 3) << 1;")
        lines.append(f"{indent}    if (_kbi < ({nkb_expr})) {{")
        if a_blk_sc_sym:
            lines.append(f"{indent}        float _as0[{tm}], _as1[{tm}];")
            if single_row_a:
                lines.append(f"{indent}        _as0[0] = {a_blk_sc_sym}[{kb_s}]; _as1[0] = _as0[0];")
            else:
                lines.append(f"{indent}        #pragma unroll")
                lines.append(f"{indent}        for (int mi = 0; mi < {tm}; ++mi) {{")
                lines.append(f"{indent}            const int32_t _rl0 = wm_id * {tm * 16} + mi * 16 + (lane >> 2);")
                lines.append(f"{indent}            _as0[mi] = {a_blk_sc_sym}[_rl0 * {bk_sub} + {kb_s}];")
                lines.append(f"{indent}            _as1[mi] = {a_blk_sc_sym}[(_rl0 + 8) * {bk_sub} + {kb_s}];")
                lines.append(f"{indent}        }}")
        lines.append(f"{indent}        #pragma unroll")
        lines.append(f"{indent}        for (int ni = 0; ni < {tn}; ++ni) {{")
        lines.append(f"{indent}            const int32_t _c0 = bn0 + wn_id * {tn * 8} + ni * 8 + _t_col_off, _c1 = _c0 + 1;")
        c0_x = f" * {extra_col_mul}[_c0]" if extra_col_mul else ""
        c1_x = f" * {extra_col_mul}[_c1]" if extra_col_mul else ""
        if blk_sc_loader is not None:
            ws0_expr = f"{blk_sc_loader('_c0', '_kbi')}{c0_x}{extra_scalar_mul}"
            ws1_expr = f"{blk_sc_loader('_c1', '_kbi')}{c1_x}{extra_scalar_mul}"
        else:
            ws0_expr = f"1.0f{c0_x}{extra_scalar_mul}"
            ws1_expr = f"1.0f{c1_x}{extra_scalar_mul}"
        lines.append(f"{indent}            const float _ws0 = (_c0 < N) ? ({ws0_expr}) : 0.0f;")
        lines.append(f"{indent}            const float _ws1 = (_c1 < N) ? ({ws1_expr}) : 0.0f;")
        lines.append(f"{indent}            #pragma unroll")
        lines.append(f"{indent}            for (int mi = 0; mi < {tm}; ++mi) {{")
        sc0_0 = "_ws0 * _as0[mi]" if a_blk_sc_sym else "_ws0"
        sc0_1 = "_ws1 * _as0[mi]" if a_blk_sc_sym else "_ws1"
        sc1_0 = "_ws0 * _as1[mi]" if a_blk_sc_sym else "_ws0"
        sc1_1 = "_ws1 * _as1[mi]" if a_blk_sc_sym else "_ws1"
        lines.append(f"{indent}                {acc_sym}[mi][ni][0] = fmaf(sm120_i22_to_f32_no_i2f(t_acc[mi][ni][0]), {sc0_0}, {acc_sym}[mi][ni][0]);")
        lines.append(f"{indent}                {acc_sym}[mi][ni][1] = fmaf(sm120_i22_to_f32_no_i2f(t_acc[mi][ni][1]), {sc0_1}, {acc_sym}[mi][ni][1]);")
        if not single_row_a:
            lines.append(f"{indent}                {acc_sym}[mi][ni][2] = fmaf(sm120_i22_to_f32_no_i2f(t_acc[mi][ni][2]), {sc1_0}, {acc_sym}[mi][ni][2]);")
            lines.append(f"{indent}                {acc_sym}[mi][ni][3] = fmaf(sm120_i22_to_f32_no_i2f(t_acc[mi][ni][3]), {sc1_1}, {acc_sym}[mi][ni][3]);")
        lines.append(f"{indent}            }}")
        lines.append(f"{indent}        }}")
        lines.append(f"{indent}    }}")
        lines.append(f"{indent}}}")
    return lines


def _codec_is_flat_lowbit_for_nvfp4(micro: CodecMicroProgram | None, st: TransducerStratum | None = None) -> bool:
    if not _codec_micro_supports_i8(micro, st):
        return False
    assert micro is not None
    if st is not None and int(getattr(st, "weight_bits", 8)) in (2, 3):
        return True
    loads = [op for op in micro.ops if isinstance(op, LoadBitsOp)]
    return bool(loads) and all(op.packing in (Packing.PACKED_B2, Packing.PACKED_B3) or int(op.bitwidth) in (2, 3) for op in loads)


def _extract_nvfp4_blk_scale_info(micro: CodecMicroProgram, arg_prefix: str, kb_expr: str, nkb_expr: str, k_guard: str) -> tuple[str, str]:
    sc_specs = [sp for sp in micro.inputs if not sp.is_scalar and sp.role == StreamRole.SCALE and sp.block_bytes > 0]
    if not sc_specs:
        return "", "none"
    sp = sc_specs[0]
    sc_ops = [op for op in micro.ops if isinstance(op, ScaleApplyOp) and op.scale_buf == sp.name]
    sfmt = sc_ops[0].scale_fmt if sc_ops else ScaleEncoding.F32
    idx_e = f"(int64_t)n_row * {nkb_expr} + {kb_expr}"
    if sfmt == ScaleEncoding.FP16_ZP:
        raise NotImplementedError("TODO: SM 120 direct integer-to-NVFP4 path does not support affine FP16_ZP scale_fmt")
    if sp.dtype == BufferDtype.U8 and sfmt == ScaleEncoding.E4M3:
        return f"((n_row < N{k_guard}) ? static_cast<uint8_t>({arg_prefix}{sp.name}[{idx_e}]) : 0U)", "e4m3"
    if sp.dtype == BufferDtype.U8 and sfmt == ScaleEncoding.E8M0:
        return f"((n_row < N{k_guard}) ? static_cast<uint8_t>({arg_prefix}{sp.name}[{idx_e}]) : 0U)", "e8m0"
    if sp.dtype == BufferDtype.F16 or sfmt == ScaleEncoding.FP16:
        return f"((n_row < N{k_guard}) ? static_cast<uint16_t>({arg_prefix}{sp.name}[{idx_e}]) : 0U)", "f16"
    if sp.dtype == BufferDtype.F32 or sfmt == ScaleEncoding.F32:
        return f"((n_row < N{k_guard}) ? __float_as_uint({arg_prefix}{sp.name}[{idx_e}]) : 0U)", "f32"
    raise NotImplementedError(f"TODO: SM 120 direct integer-to-NVFP4 unsupported block scale dtype={sp.dtype!r} fmt={sfmt!r}")


_ACT_ATOM_MAP = {TensorAtom.FP32: ExecCodomain.F32, TensorAtom.BF16: ExecCodomain.BF16, TensorAtom.FP8_E4M3: ExecCodomain.FP8, TensorAtom.INT8_SYM: ExecCodomain.I8, TensorAtom.NVFP4_E2M1: ExecCodomain.FP4}


def _resolve_act_codomain(prog: TileMonoidProgram | None, act_codomain: ExecCodomain | None) -> ExecCodomain:
    if act_codomain is not None:
        c = act_codomain
    elif prog is not None and prog.inputs:
        pa = prog.inputs[0].primary_atom
        if pa not in _ACT_ATOM_MAP:
            raise ValueError(f"Unsupported activation TensorAtom for SM120 TC lowering: {pa!r}")
        c = _ACT_ATOM_MAP[pa]
    else:
        raise ValueError("SM120 TC lowering requires explicit act_codomain or typed prog.inputs[0]")
    if c not in (ExecCodomain.F32, ExecCodomain.BF16, ExecCodomain.I8, ExecCodomain.FP8, ExecCodomain.FP4, ExecCodomain.MIXED_BF16_NVFP4):
        raise ValueError(f"Unsupported act_codomain={c!r}")
    return c


def _resolve_trans(prog: TileMonoidProgram | None) -> tuple[bool, bool]:
    m: dict[str, Any] = dict(prog.metadata) if prog is not None else {}
    return bool(m.get("trans_a", False)), bool(m.get("trans_b", True))


def _extract_custom_layout_2d(
    layout: LayoutMorphism | None,
    *,
    rows: int,
    cols: int,
    is_col_major_default: bool = False,
) -> tuple[int, int, int, int] | None:
    """Return ``(batch_stride, row_stride, col_stride, offset_elems)`` iff ``layout`` deviates from default contiguous."""
    if layout is None or len(layout.strides) < 2:
        return None
    eb = max(1, int(layout.elem_bytes))
    off_el = int(layout.offset_bytes) // eb
    sr, sc = int(layout.strides[-2]), int(layout.strides[-1])
    sb = int(layout.strides[-3]) if len(layout.strides) >= 3 else (int(rows) * int(cols))
    def_sr, def_sc = (1, int(rows)) if is_col_major_default else (int(cols), 1)
    def_sb = int(rows) * int(cols)
    if sr == def_sr and sc == def_sc and off_el == 0 and (len(layout.strides) < 3 or sb == def_sb):
        return None
    return (sb, sr, sc, off_el)


def _resolve_plan(prog: TileMonoidProgram | None, plan: ParetoTilePlan | None) -> ParetoTilePlan:
    eff = plan if plan is not None else (prog.selected_plan if prog is not None else None)
    if eff is None:
        raise ValueError("SM120 TC lowering requires a solved ParetoTilePlan operand; refusing silent default synthesis")
    return eff


def _build_smem_layout(
    rows: int, cols: int, elem_bytes: int, *, plan: ParetoTilePlan | None = None,
    swizzle_bits: int | None = None, swizzle_base: int | None = None, swizzle_shift: int | None = None,
) -> LayoutMorphism:
    """Construct SMEM LayoutMorphism purely arithmetically from a solved ParetoTilePlan."""
    if plan is None and (swizzle_bits is None or swizzle_base is None or swizzle_shift is None):
        raise ValueError("_build_smem_layout requires a solved ParetoTilePlan or explicit (swizzle_bits, swizzle_base, swizzle_shift) operands")
    row_bytes = int(cols) * int(elem_bytes)
    sbase = int(swizzle_base if swizzle_base is not None else plan.swizzle_base)  # type: ignore[union-attr]
    p_shift = int(swizzle_shift if swizzle_shift is not None else plan.swizzle_shift)  # type: ignore[union-attr]
    if row_bytes < (1 << sbase) or (row_bytes & (row_bytes - 1)) != 0:
        return LayoutMorphism((int(rows), int(cols)), (int(cols), 1), int(elem_bytes), 0, sbase, p_shift)
    row_log2 = int(round(math.log2(row_bytes)))
    raw_bits = int(swizzle_bits if swizzle_bits is not None else plan.swizzle_bits)  # type: ignore[union-attr]
    eff_bits = min(max(0, raw_bits), max(0, row_log2 - sbase))
    eff_shift = int(swizzle_shift) if swizzle_shift is not None else (max(row_log2, p_shift) if eff_bits <= 0 else (row_log2 + 1 if (eff_bits < raw_bits and row_log2 == sbase + 2) else row_log2))
    return LayoutMorphism((int(rows), int(cols)), (int(cols), 1), int(elem_bytes), eff_bits, sbase, eff_shift)


def _warp_layout(bm: int, bn: int, plan: ParetoTilePlan) -> tuple[int, int, int, int, int, int]:
    from .scheduled_tile_ir import sm120_warp_grid
    mm, mn, width = plan.mma_layout
    grid = sm120_warp_grid(bm, bn, plan.num_subgroups, mm, mn)
    if grid is None or grid != plan.warp_grid:
        raise ValueError(f"Inconsistent solved SM120 warp grid {plan.warp_grid} for {bm}x{bn}")
    wm, wn = grid
    return wm, wn, wm * wn, wm * wn * width, bm // wm // mm, bn // wn // mn


# ---- 1. Shared TC GEMM Building Blocks ----


def _emit_tc_raw_b_cp_async(*, smem_braw_v4: int, raw_v4: int, threads: int, raw_ptr: str, nkb_expr: str, block_bytes: int, zfill_ptr: str, bk_sub: int = 1, sb_raw_sym: str = "sB_raw", indent: str = "            ") -> list[str]:
    rv_tile = raw_v4 * bk_sub
    if (int(block_bytes) % 16) == 0:
        return [
            f"{indent}#pragma unroll\n{indent}for (int idx = tid; idx < {smem_braw_v4}; idx += {threads}) {{",
            f"{indent}    const int r = idx / {rv_tile}, c16 = idx - r * {rv_tile}, kb_s = c16 / {raw_v4}, cb = c16 - kb_s * {raw_v4}, gr = bn0 + r, gkb = k_tile * {bk_sub} + kb_s; u128_t* dst_p = {sb_raw_sym} + r * {rv_tile} + c16;",
            f"{indent}    const uint8_t* src_p = reinterpret_cast<const uint8_t*>({raw_ptr}) + ((int64_t)gr * {nkb_expr} + gkb) * {block_bytes}LL + cb * 16;",
            f"{indent}    if (gr < N && gkb < {nkb_expr}) {{\n{indent}        if ((reinterpret_cast<uintptr_t>(src_p) & 15ULL) == 0ULL) cp_async_16B(dst_p, src_p);\n{indent}        else {{\n{indent}            uint8_t* d8 = reinterpret_cast<uint8_t*>(dst_p);\n{indent}            #pragma unroll\n{indent}            for (int _bi = 0; _bi < 16; ++_bi) d8[_bi] = src_p[_bi];\n{indent}        }}\n{indent}    }}",
            f"{indent}    else cp_async_16B_zfill_u32(cvta_shared_u32(dst_p), reinterpret_cast<const uint8_t*>({zfill_ptr}), 0);",
            f"{indent}}}",
        ]
    # Non-16B block_bytes (e.g. SparseOutlierSplit or 3-bit 24B blocks): safe byte copy avoids misaligned cp.async.16B faults.
    return [
        f"{indent}#pragma unroll\n{indent}for (int idx = tid; idx < {smem_braw_v4}; idx += {threads}) {{",
        f"{indent}    const int r = idx / {rv_tile}, c16 = idx - r * {rv_tile}, kb_s = c16 / {raw_v4}, cb = c16 - kb_s * {raw_v4}, gr = bn0 + r, gkb = k_tile * {bk_sub} + kb_s; uint8_t* d8 = reinterpret_cast<uint8_t*>({sb_raw_sym} + r * {rv_tile} + c16);",
        f"{indent}    const int rem_b = (gr < N && gkb < {nkb_expr}) ? min(16, max(0, {int(block_bytes)} - cb * 16)) : 0;",
        f"{indent}    const uint8_t* src_p = reinterpret_cast<const uint8_t*>({raw_ptr}) + ((int64_t)gr * {nkb_expr} + gkb) * {int(block_bytes)}LL + cb * 16;",
        f"{indent}    #pragma unroll\n{indent}    for (int _bi = 0; _bi < 16; ++_bi) d8[_bi] = (_bi < rem_b) ? src_p[_bi] : 0U;",
        f"{indent}}}",
    ]


def _emit_tc_codec_b_unpack(
    *, bn: int, total_warps: int, dec_fn: str, call_args: str, row_v4: int, swz_fn: str,
    bk_sub: int = 1, nkb_expr: str = "", target_mxfp8: bool = False, target_i8: bool = False,
    target_nvfp4: bool = False, k_per_stage: int = 2, uniform_scale_expr: str = "",
    nvfp4_scale_expr: str = "", nvfp4_scale_kind: str = "none", sb_sym: str = "sB", indent: str = "            ",
) -> list[str]:
    if sum((bool(target_mxfp8), bool(target_i8), bool(target_nvfp4))) > 1:
        raise ValueError("At most one of target_mxfp8, target_i8, target_nvfp4 may be True")
    is_int_dec = bool(target_i8 or target_nvfp4)

    def _store_lines(kb_e: str, sub_ind: str) -> list[str]:
        if target_i8:
            c16_e = f"(({kb_e}) * 4 + (lane >> 3))" if kb_e else "(lane >> 3)"
            return [
                f"{sub_ind}reinterpret_cast<uint16_t*>({sb_sym} + r * {row_v4} + {swz_fn}(r, {c16_e}))[lane & 7] = static_cast<uint16_t>(static_cast<uint8_t>(w0)) | (static_cast<uint16_t>(static_cast<uint8_t>(w1)) << 8U);",
            ]
        if target_nvfp4:
            c16_e = f"(({kb_e}) * 2 + (lane >> 4))" if kb_e else "(lane >> 4)"
            ks_e = kb_e if kb_e else "0"
            if nvfp4_scale_kind == "none" or not nvfp4_scale_expr:
                sf_stmt = f"{sub_ind}const uint8_t sign_xor = 0U; const uint8_t sf_u = (am16 == 0U) ? 0U : static_cast<uint8_t>((7U + s_shift) << 3U);"
            elif nvfp4_scale_kind == "e4m3":
                sf_stmt = f"{sub_ind}const uint8_t sb_raw = {nvfp4_scale_expr}; const uint8_t sign_xor = (sb_raw & 0x80U) ? 0x88U : 0U; const uint32_t sb_u = sb_raw & 0x7FU; const uint8_t sf_u = (sb_u == 0U) ? 0U : static_cast<uint8_t>(min(0x7EU, sb_u + (s_shift << 3U)));"
            elif nvfp4_scale_kind == "e8m0":
                sf_stmt = f"{sub_ind}const uint8_t sign_xor = 0U; const uint8_t sf_u = sm120_e8m0_to_ue4m3({nvfp4_scale_expr}, s_shift);"
            elif nvfp4_scale_kind == "f16":
                sf_stmt = f"{sub_ind}uint8_t sign_xor = 0U; const uint8_t sf_u = sm120_f16_bits_to_ue4m3_signed({nvfp4_scale_expr}, s_shift, sign_xor);"
            elif nvfp4_scale_kind == "f32":
                sf_stmt = f"{sub_ind}uint8_t sign_xor = 0U; const uint8_t sf_u = sm120_f32_bits_to_ue4m3_signed({nvfp4_scale_expr}, s_shift, sign_xor);"
            else:
                raise NotImplementedError(f"TODO: SM 120 target_nvfp4 unsupported nvfp4_scale_kind={nvfp4_scale_kind!r}")
            return [
                f"{sub_ind}const uint32_t aw0 = static_cast<uint32_t>(w0 < 0 ? -static_cast<int32_t>(w0) : static_cast<int32_t>(w0));",
                f"{sub_ind}const uint32_t aw1 = static_cast<uint32_t>(w1 < 0 ? -static_cast<int32_t>(w1) : static_cast<int32_t>(w1));",
                f"{sub_ind}uint32_t am16 = (aw0 > aw1) ? aw0 : aw1;",
                f"{sub_ind}am16 = max(am16, __shfl_xor_sync(0xFFFFFFFFU, am16, 4)); am16 = max(am16, __shfl_xor_sync(0xFFFFFFFFU, am16, 2)); am16 = max(am16, __shfl_xor_sync(0xFFFFFFFFU, am16, 1));",
                f"{sub_ind}const uint32_t s_shift = sm120_i8_amax_to_e2m1_shift(am16);",
                sf_stmt,
                f"{sub_ind}const uint32_t w_pair = static_cast<uint32_t>(static_cast<uint8_t>(w0)) | (static_cast<uint32_t>(static_cast<uint8_t>(w1)) << 8U);",
                f"{sub_ind}const uint32_t w4 = w_pair | (__shfl_xor_sync(0xFFFFFFFFU, w_pair, 1) << 16U);",
                f"{sub_ind}const uint32_t pk8_s = static_cast<uint32_t>(sm120_i8x2_to_e2m1x2_shifted(w0, w1, s_shift) ^ sign_xor);",
                f"{sub_ind}const uint32_t p16_s = pk8_s | (__shfl_xor_sync(0xFFFFFFFFU, pk8_s, 1) << 8U);",
                f"{sub_ind}const uint32_t sx16 = static_cast<uint32_t>(sign_xor) | (static_cast<uint32_t>(sign_xor) << 8U);",
                f"{sub_ind}const uint32_t p16 = (s_shift == 0U) ? (static_cast<uint32_t>(sm120_i8x4_small_to_e2m1x4_prmt(w4)) ^ sx16) : p16_s;",
                f"{sub_ind}const uint32_t p32 = p16 | (__shfl_xor_sync(0xFFFFFFFFU, p16, 2) << 16U);",
                f"{sub_ind}if ((lane & 3) == 0) reinterpret_cast<uint32_t*>(sB + r * {row_v4} + {swz_fn}(r, {c16_e}))[(lane >> 2) & 3] = p32;",
                f"{sub_ind}const uint32_t sf0 = __shfl_sync(0xFFFFFFFFU, static_cast<uint32_t>(sf_u), 0), sf1 = __shfl_sync(0xFFFFFFFFU, static_cast<uint32_t>(sf_u), 8), sf2 = __shfl_sync(0xFFFFFFFFU, static_cast<uint32_t>(sf_u), 16), sf3 = __shfl_sync(0xFFFFFFFFU, static_cast<uint32_t>(sf_u), 24);",
                f"{sub_ind}if (lane == 0) sSFB[r * {k_per_stage} + {ks_e}] = sf0 | (sf1 << 8U) | (sf2 << 16U) | (sf3 << 24U);",
            ]
        if target_mxfp8:
            c16_e = f"(({kb_e}) * 4 + (lane >> 3))" if kb_e else "(lane >> 3)"
            ks_e = f"(({kb_e}) * 2 + (lane >> 4))" if kb_e else "(lane >> 4)"
            if uniform_scale_expr:
                sc_lines = [
                    f"{sub_ind}const uint32_t sc_u = __float_as_uint(fmaxf(fabsf({uniform_scale_expr}) * _lut_amax_inv448, 1.17549435e-38f)), exp_u = min(254U, max(1U, ((sc_u + 0x007FFFFFU) >> 23U) & 0xFFU));",
                ]
            else:
                sc_lines = [
                    f"{sub_ind}float m32 = fmaxf(fabsf(w0), fabsf(w1)); m32 = fmaxf(m32, __shfl_xor_sync(0xFFFFFFFFU, m32, 8)); m32 = fmaxf(m32, __shfl_xor_sync(0xFFFFFFFFU, m32, 4)); m32 = fmaxf(m32, __shfl_xor_sync(0xFFFFFFFFU, m32, 2)); m32 = fmaxf(m32, __shfl_xor_sync(0xFFFFFFFFU, m32, 1));",
                    f"{sub_ind}const uint32_t sc_u = __float_as_uint(fmaxf(m32 * (1.0f / 448.0f), 1.17549435e-38f)), exp_u = min(254U, max(1U, ((sc_u + 0x007FFFFFU) >> 23U) & 0xFFU));",
                ]
            return [
                *sc_lines,
                f"{sub_ind}const float inv_s = __uint_as_float((254U - exp_u) << 23U);",
                f"{sub_ind}reinterpret_cast<uint16_t*>(sB + r * {row_v4} + {swz_fn}(r, {c16_e}))[lane & 7] = sm120_pack_e4m3x2(w0 * inv_s, w1 * inv_s);",
                f"{sub_ind}if ((lane & 15) == 0) sSFB[r * {k_per_stage} + {ks_e}] = exp_u;",
            ]
        c16_e = f"(({kb_e}) * 64 + (lane << 1)) >> 3" if kb_e else "(lane << 1) >> 3"
        return [f"{sub_ind}reinterpret_cast<uint32_t*>(sB + r * {row_v4} + {swz_fn}(r, {c16_e}))[lane & 3] = pack_bf16x2(w0, w1);"]

    w_decl = "int8_t w0 = 0, w1 = 0;" if is_int_dec else "float w0 = 0.0f, w1 = 0.0f;"
    unr = f"{indent}#pragma unroll\n" if ((bn // max(1, total_warps)) <= 4 and not target_mxfp8 and not target_nvfp4) else ""
    if bk_sub <= 1:
        return [
            f"{unr}{indent}for (int r = wid; r < {bn}; r += {total_warps}) {{",
            f"{indent}    int n_row = bn0 + r; {w_decl} if (n_row < N) {dec_fn}({call_args}, lane, w0, w1);",
            *_store_lines("", f"{indent}    "),
            f"{indent}}}",
        ]
    k_guard = f" && k_blk < {nkb_expr}" if nkb_expr else ""
    return [
        f"{unr}{indent}for (int r = wid; r < {bn}; r += {total_warps}) {{",
        f"{indent}    const int n_row = bn0 + r;",
        f"{indent}    #pragma unroll\n{indent}    for (int kb_s = 0; kb_s < {bk_sub}; ++kb_s) {{",
        f"{indent}        const int k_blk = k_tile * {bk_sub} + kb_s; {w_decl} if (n_row < N{k_guard}) {dec_fn}({call_args}, lane, w0, w1);",
        *_store_lines("kb_s", f"{indent}        "),
        f"{indent}    }}",
        f"{indent}}}",
    ]


def _emit_tc_bf16_stage(*, symbol: str, rows: int, bk: int, threads: int, row_stride: str,
                        col_stride: str, src: ExecCodomain, residual: str = "false") -> list[str]:
    if src != ExecCodomain.F32:
        raise NotImplementedError(
            f"TODO: SM 120 _emit_tc_bf16_stage forbids quantized src={src!r} bounce through f32_to_bf16_rn; use masked NVFP4/INT8 staging"
        )
    left = symbol == "A"
    dst, batch, base, limit = ("sA", "a_batch", "bm0", "M") if left else ("sB", "b_batch", "bn0", "N")
    return [
        f"            for (int idx = tid; idx < {rows * bk}; idx += {threads}) {{",
        f"                const int r = idx / {bk}, c = idx % {bk}, gr = {base} + r, gc = k_off + c;",
        f"                const int64_t off = {batch} + (int64_t)gr * {row_stride} + (int64_t)gc * {col_stride};",
        f"                const float x = (gr < {limit} && gc < K) ? {symbol}[off] : 0.0f;",
        "                const uint16_t hi = f32_to_bf16_rn(x);",
        f"                reinterpret_cast<uint16_t*>({dst} + r * {bk // 8} + tc_swz(r, c >> 3))[c & 7] = {residual} ? f32_to_bf16_rn(x - bf16_to_f32(hi)) : hi;",
        "            }",
    ]


def _emit_tc_i8_masked_stage(
    *, symbol: str, dst: str, rows: int, bk: int, threads: int, row_base: str, row_lim: str,
    k_off_expr: str, k_lim_expr: str, row_stride: str, col_stride: str, swz_fn: str,
    batch_expr: str = "a_batch", input_page: Any = None, indent: str = "            ",
) -> list[str]:
    row_v4 = bk // 16
    if input_page is not None:
        layout = input_page.layout
        smap = layout.stream_map()
        if "data" not in smap:
            raise NotImplementedError(f"TODO: SM 120 CodecPage input missing 'data' stream: {sorted(smap)}")
        _, data_bb, data_off, _ = smap["data"]
        bpp, pg_b = int(layout.blocks_per_page), int(layout.page_bytes)
        return [
            f"{indent}for (int idx = tid; idx < {rows * bk}; idx += {threads}) {{",
            f"{indent}    const int r = idx / {bk}, c = idx % {bk}, gr = {row_base} + r, gc = ({k_off_expr}) + c;",
            f"{indent}    int8_t v = 0;",
            f"{indent}    if (gr < {row_lim} && gc < {k_lim_expr}) {{",
            f"{indent}        const int64_t lin = {batch_expr} + (int64_t)gr * ({row_stride}) + (int64_t)gc * ({col_stride});",
            f"{indent}        const int64_t blk = lin >> 6, pg = blk / {bpp}, blk_pg = blk - pg * {bpp};",
            f"{indent}        v = reinterpret_cast<const int8_t*>(reinterpret_cast<const uint8_t*>({symbol}) + pg * {pg_b}LL + {data_off}LL + blk_pg * {data_bb}LL)[lin & 63];",
            f"{indent}    }}",
            f"{indent}    reinterpret_cast<int8_t*>({dst} + r * {row_v4} + {swz_fn}(r, c >> 4))[c & 15] = v;",
            f"{indent}}}",
        ]
    return [
        f"{indent}for (int idx = tid; idx < {rows * bk}; idx += {threads}) {{",
        f"{indent}    const int r = idx / {bk}, c = idx % {bk}, gr = {row_base} + r, gc = ({k_off_expr}) + c;",
        f"{indent}    const int64_t off = {batch_expr} + (int64_t)gr * ({row_stride}) + (int64_t)gc * ({col_stride});",
        f"{indent}    reinterpret_cast<int8_t*>({dst} + r * {row_v4} + {swz_fn}(r, c >> 4))[c & 15] = (gr < {row_lim} && gc < {k_lim_expr}) ? {symbol}[off] : static_cast<int8_t>(0);",
        f"{indent}}}",
    ]


def _emit_tc_i8_to_nvfp4_a_stage(
    *, total_v4: int, row_v4: int, threads: int, k_per_stage: int, swz_fn: str,
    a_sr_expr: str = "K", a_sc: int = 1, indent: str = "        ",
) -> list[str]:
    """Pure-integer cooperative INT8 -> NVFP4 (E2M1 + UE4M3) A staging with zero I2F."""
    idx_e = "(int64_t)(gc + sb * 16 + j)" if a_sc == 1 else f"(int64_t)(gc + sb * 16 + j) * {a_sc}"
    return [
        f"{indent}for (int hr = tid; hr < {total_v4}; hr += {threads}) {{",
        f"{indent}    const int r = hr / {row_v4}, c16 = hr - r * {row_v4}, gr = bm0 + r, gc = k_off + c16 * 32;",
        f"{indent}    uint32_t pk_w[4] = {{0U, 0U, 0U, 0U}}; uint8_t sf_pair[2] = {{0U, 0U}};",
        f"{indent}    if (gr < M && gc < K) {{",
        f"{indent}        const int8_t* a_row_p = A + a_batch + (int64_t)gr * ({a_sr_expr});",
        f"{indent}        #pragma unroll\n{indent}        for (int sb = 0; sb < 2; ++sb) {{",
        f"{indent}            int8_t vals[16]; uint32_t amax_i = 0U;",
        f"{indent}            #pragma unroll\n{indent}            for (int j = 0; j < 16; ++j) {{ const int8_t v = (gc + sb * 16 + j < K) ? a_row_p[{idx_e}] : static_cast<int8_t>(0); vals[j] = v; const uint32_t av = static_cast<uint32_t>(v < 0 ? -static_cast<int32_t>(v) : static_cast<int32_t>(v)); if (av > amax_i) amax_i = av; }}",
        f"{indent}            const uint32_t s_shift = sm120_i8_amax_to_e2m1_shift(amax_i);",
        f"{indent}            sf_pair[sb] = (amax_i == 0U) ? 0U : static_cast<uint8_t>((7U + s_shift) << 3U);",
        f"{indent}            uint32_t w0 = 0U, w1 = 0U;",
        f"{indent}            #pragma unroll\n{indent}            for (int j = 0; j < 4; ++j) {{ w0 |= static_cast<uint32_t>(sm120_i8x2_to_e2m1x2_shifted(vals[j * 2], vals[j * 2 + 1], s_shift)) << (j * 8); w1 |= static_cast<uint32_t>(sm120_i8x2_to_e2m1x2_shifted(vals[8 + j * 2], vals[8 + j * 2 + 1], s_shift)) << (j * 8); }}",
        f"{indent}            pk_w[sb * 2] = w0; pk_w[sb * 2 + 1] = w1;",
        f"{indent}        }}",
        f"{indent}    }}",
        f"{indent}    u128_t pk16 = {{pk_w[0], pk_w[1], pk_w[2], pk_w[3]}}; *(sA + r * {row_v4} + {swz_fn}(r, c16)) = pk16;",
        f"{indent}    reinterpret_cast<uint16_t*>(sSFA + r * {k_per_stage})[c16] = static_cast<uint16_t>(sf_pair[0]) | (static_cast<uint16_t>(sf_pair[1]) << 8U);",
        f"{indent}}}",
    ]


def _emit_tc_nvfp4_masked_stage(
    *, bm: int, threads: int, a_nv_ptr: str, k_off_expr: str, dst_data_sym: str, dst_sf_sym: str,
    indent: str = "            ",
) -> list[str]:
    """Masked NVFP4 (32B packed nibbles + 4B UE4M3 scales per 64-K row) SMEM staging with zero f32_to_bf16_rn."""
    return [
        f"{indent}for (int idx = tid; idx < {bm * 32}; idx += {threads}) {{",
        f"{indent}    const int r = idx >> 5, b_col = idx & 31, gr = bm0 + r, gc = ({k_off_expr}) + (b_col << 1);",
        f"{indent}    uint8_t pk = 0U;",
        f"{indent}    if (gr < M && gc < K) {{ pk = {a_nv_ptr}[a_nv_batch + (int64_t)gr * k_half + (gc >> 1)]; if (gc + 1 >= K) pk &= 0x0FU; }}",
        f"{indent}    {dst_data_sym}[idx] = pk;",
        f"{indent}}}",
        f"{indent}for (int idx = tid; idx < {bm * 4}; idx += {threads}) {{",
        f"{indent}    const int r = idx >> 2, s_col = idx & 3, gr = bm0 + r, gc = ({k_off_expr}) + (s_col << 4);",
        f"{indent}    {dst_sf_sym}[idx] = (gr < M && gc < K) ? sfA_tail[a_sf_batch + (int64_t)gr * sf_cols + (gc >> 4)] : 0U;",
        f"{indent}}}",
    ]


def _emit_tc_bf16_to_nvfp4_b_stage(
    *, total_v4: int, row_v4: int, threads: int, k_per_stage: int, swz_fn: str,
    b_ptr_expr: str, b_sr_expr: str, k_off_expr: str, k_lim_expr: str, indent: str = "            ",
) -> list[str]:
    """Cooperative BF16 weight -> NVFP4 E2M1 + UE4M3 staging into sB/sSFB (zero f32_to_bf16_rn)."""
    return [
        f"{indent}for (int hr = tid; hr < {total_v4}; hr += {threads}) {{",
        f"{indent}    const int r = hr / {row_v4}, c16 = hr - r * {row_v4}, gr = bn0 + r, gc = ({k_off_expr}) + c16 * 32;",
        f"{indent}    uint32_t pk_w[4] = {{0U, 0U, 0U, 0U}}; uint8_t sf_pair[2] = {{0U, 0U}};",
        f"{indent}    if (gr < N && gc < {k_lim_expr}) {{",
        f"{indent}        const uint16_t* b_row_p = {b_ptr_expr} + (int64_t)gr * ({b_sr_expr}) + gc;",
        f"{indent}        #pragma unroll\n{indent}        for (int sb = 0; sb < 2; ++sb) {{",
        f"{indent}            float vals[16]; float amax = 0.0f;",
        f"{indent}            #pragma unroll\n{indent}            for (int j = 0; j < 16; ++j) {{ const float v = (gc + sb * 16 + j < {k_lim_expr}) ? bf16_to_f32(b_row_p[sb * 16 + j]) : 0.0f; vals[j] = v; amax = fmaxf(amax, fabsf(v)); }}",
        f"{indent}            const uint8_t sfu = f32_to_ue4m3_rn(amax * (1.0f / 6.0f)); sf_pair[sb] = sfu; const float inv_s = (sfu != 0U) ? (1.0f / ue4m3_to_f32_u(sfu)) : 0.0f;",
        f"{indent}            pk_w[sb * 2] = pack_e2m1x8_f32(vals[0]*inv_s, vals[1]*inv_s, vals[2]*inv_s, vals[3]*inv_s, vals[4]*inv_s, vals[5]*inv_s, vals[6]*inv_s, vals[7]*inv_s);",
        f"{indent}            pk_w[sb * 2 + 1] = pack_e2m1x8_f32(vals[8]*inv_s, vals[9]*inv_s, vals[10]*inv_s, vals[11]*inv_s, vals[12]*inv_s, vals[13]*inv_s, vals[14]*inv_s, vals[15]*inv_s);",
        f"{indent}        }}",
        f"{indent}    }}",
        f"{indent}    u128_t pk16 = {{pk_w[0], pk_w[1], pk_w[2], pk_w[3]}}; *(sB + r * {row_v4} + {swz_fn}(r, c16)) = pk16;",
        f"{indent}    reinterpret_cast<uint16_t*>(sSFB + r * {k_per_stage})[c16] = static_cast<uint16_t>(sf_pair[0]) | (static_cast<uint16_t>(sf_pair[1]) << 8U);",
        f"{indent}}}",
    ]


def _emit_tc_gemm_cp_async_stage(
    *, smem_ptr: str, total_v4: int, row_v4: int, threads: int, row_base: str, row_lim: str, k_off_expr: str,
    k_lim_expr: str, epv: int, elem_bytes: int, g_ptr_expr: str, fast_flag: str | None, swz_fn: str,
    is_nvfp4: bool = False, zero_only_fallback: bool = False, zfill_ptr: str = "", indent: str = "        ",
) -> list[str]:
    """Emit cooperative 16B ``cp.async`` tile loader (BF16 / FP8 / NVFP4)."""
    cond = f"{fast_flag} && gr < {row_lim} && gc + {epv - 1} < {k_lim_expr}" if fast_flag else f"gr < {row_lim} && gc + {epv - 1} < {k_lim_expr}"
    if zero_only_fallback:
        branch = [f"{indent}    if ({cond}) cp_async_16B(dst_p, {g_ptr_expr}); else cp_async_16B_zfill_u32(cvta_shared_u32(dst_p), {zfill_ptr}, 0);"]
    else:
        vb_e = f"min(16, ({k_lim_expr} - gc) >> 1)" if is_nvfp4 else f"min(16, ({k_lim_expr} - gc) * {elem_bytes})"
        branch = [
            f"{indent}    if ({cond}) cp_async_16B(dst_p, {g_ptr_expr});",
            f"{indent}    else cp_async_16B_zfill_u32(cvta_shared_u32(dst_p), {g_ptr_expr}, (gr < {row_lim} && gc < {k_lim_expr}) ? {vb_e} : 0);",
        ]
    return [
        f"{indent}#pragma unroll\n{indent}for (int idx = tid; idx < {total_v4}; idx += {threads}) {{",
        f"{indent}    const int r = idx / {row_v4}, c16 = idx - r * {row_v4}, gr = {row_base} + r, gc = {k_off_expr} + c16 * {epv}; u128_t* dst_p = {smem_ptr} + r * {row_v4} + {swz_fn}(r, c16);",
        *branch, f"{indent}}}",
    ]


def _emit_tc_gemm_nvfp4_sf_stage(*, dst_sf: str, src_sf_expr: str, rows: int, threads: int, row_base: str, row_lim: str, sf_cols_expr: str, sf_c0_expr: str, k_per_stage: int, indent: str = "        ") -> list[str]:
    if k_per_stage == 2:
        return [
            f'{indent}for (int r = tid; r < {rows}; r += {threads}) {{ const int gr = {row_base} + r, sc = ({sf_c0_expr}); const uint8_t* sp = ({src_sf_expr}) + (int64_t)gr * ({sf_cols_expr}) + sc; '
            f'if (gr < {row_lim} && sc + 7 < ({sf_cols_expr}) && ((reinterpret_cast<uintptr_t>(sp) & 7ULL) == 0ULL)) asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"(cvta_shared_u32({dst_sf} + r * 2)), "l"(sp)); '
            f'else {{ {dst_sf}[r * 2] = load_sf4_u32({src_sf_expr}, gr, {row_lim}, {sf_cols_expr}, sc, {sf_cols_expr}); {dst_sf}[r * 2 + 1] = load_sf4_u32({src_sf_expr}, gr, {row_lim}, {sf_cols_expr}, sc + 4, {sf_cols_expr}); }} }}'
        ]
    if k_per_stage == 1:
        return [
            f'{indent}for (int r = tid; r < {rows}; r += {threads}) {{ const int gr = {row_base} + r, sc = ({sf_c0_expr}); const uint8_t* sp = ({src_sf_expr}) + (int64_t)gr * ({sf_cols_expr}) + sc; '
            f'if (gr < {row_lim} && sc + 3 < ({sf_cols_expr}) && ((reinterpret_cast<uintptr_t>(sp) & 3ULL) == 0ULL)) asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(cvta_shared_u32({dst_sf} + r)), "l"(sp)); '
            f'else {dst_sf}[r] = load_sf4_u32({src_sf_expr}, gr, {row_lim}, {sf_cols_expr}, sc, {sf_cols_expr}); }}'
        ]
    return [f"{indent}for (int r = tid; r < {rows}; r += {threads}) for (int ks = 0; ks < {k_per_stage}; ++ks) {dst_sf}[r * {k_per_stage} + ks] = load_sf4_u32({src_sf_expr}, {row_base} + r, {row_lim}, {sf_cols_expr}, ({sf_c0_expr}) + ks * 4, {sf_cols_expr});"]


def _emit_tc_gemm_bf16_to_nvfp4_a_stage(*, total_v4: int, row_v4: int, threads: int, k_per_stage: int, swz_fn: str, a_sr_expr: str = "K", a_sc: int = 1, indent: str = "        ") -> list[str]:
    """Emit cooperative online BF16 -> NVFP4 E2M1 + UE4M3 scale quantization into ``sA`` / ``sSFA``."""
    unpack_v = [
        f"{indent}                vals[{i*2}]=__uint_as_float(v{i//4}.{c}<<16U); vals[{i*2+1}]=__uint_as_float(v{i//4}.{c}&0xFFFF0000U);"
        for i, c in enumerate(("x", "y", "z", "w", "x", "y", "z", "w"))
    ]
    if a_sc == 1:
        row_ptr_line = f"{indent}        const uint16_t* a_row_p = A + a_batch + (int64_t)gr * ({a_sr_expr}) + gc;\n{indent}        #pragma unroll\n{indent}        for (int sb = 0; sb < 2; ++sb) {{"
        ld_lines = [
            f"{indent}            if (fast_a && gc + sb * 16 + 15 < K) {{ const uint4 v0 = reinterpret_cast<const uint4*>(a_row_p + sb * 16)[0], v1 = reinterpret_cast<const uint4*>(a_row_p + sb * 16)[1];",
            *unpack_v,
            f"{indent}            }} else {{\n{indent}                #pragma unroll\n{indent}                for (int j = 0; j < 16; ++j) vals[j] = (gc + sb * 16 + j < K) ? bf16_to_f32(a_row_p[sb * 16 + j]) : 0.0f;\n{indent}            }}",
        ]
    else:
        row_ptr_line = f"{indent}        const uint16_t* a_row_p = A + a_batch + (int64_t)gr * ({a_sr_expr});\n{indent}        #pragma unroll\n{indent}        for (int sb = 0; sb < 2; ++sb) {{"
        ld_lines = [
            f"{indent}            #pragma unroll\n{indent}            for (int j = 0; j < 16; ++j) vals[j] = (gc + sb * 16 + j < K) ? bf16_to_f32(a_row_p[(int64_t)(gc + sb * 16 + j) * {a_sc}]) : 0.0f;",
        ]
    return [
        f"{indent}for (int hr = tid; hr < {total_v4}; hr += {threads}) {{",
        f"{indent}    const int r = hr / {row_v4}, c16 = hr - r * {row_v4}, gr = bm0 + r, gc = k_off + c16 * 32;",
        f"{indent}    uint32_t pk_w[4] = {{0U, 0U, 0U, 0U}}; uint8_t sf_pair[2] = {{0U, 0U}};",
        f"{indent}    if (gr < M && gc < K) {{",
        row_ptr_line,
        f"{indent}            float vals[16]; float amax = 0.0f;",
        *ld_lines,
        f"{indent}            #pragma unroll\n{indent}            for (int j = 0; j < 16; ++j) amax = fmaxf(amax, fabsf(vals[j]));",
        f"{indent}            uint8_t sfu = f32_to_ue4m3_rn(amax * (1.0f / 6.0f)); sf_pair[sb] = sfu; float inv_s = (sfu != 0U) ? (1.0f / ue4m3_to_f32_u(sfu)) : 0.0f;",
        f"{indent}            pk_w[sb * 2] = pack_e2m1x8_f32(vals[0]*inv_s, vals[1]*inv_s, vals[2]*inv_s, vals[3]*inv_s, vals[4]*inv_s, vals[5]*inv_s, vals[6]*inv_s, vals[7]*inv_s);",
        f"{indent}            pk_w[sb * 2 + 1] = pack_e2m1x8_f32(vals[8]*inv_s, vals[9]*inv_s, vals[10]*inv_s, vals[11]*inv_s, vals[12]*inv_s, vals[13]*inv_s, vals[14]*inv_s, vals[15]*inv_s);",
        f"{indent}        }}",
        f"{indent}    }}",
        f"{indent}    u128_t pk16 = {{pk_w[0], pk_w[1], pk_w[2], pk_w[3]}}; *(sA + r * {row_v4} + {swz_fn}(r, c16)) = pk16;",
        f"{indent}    reinterpret_cast<uint16_t*>(sSFA + r * {k_per_stage})[c16] = static_cast<uint16_t>(sf_pair[0]) | (static_cast<uint16_t>(sf_pair[1]) << 8);",
        f"{indent}}}",
    ]


def _emit_tc_gemm_bf16_to_mxfp8_a_stage(*, bm: int, row_v4: int, threads: int, k_per_stage: int, swz_fn: str, a_sr_expr: str = "K", a_sc: int = 1, indent: str = "        ") -> list[str]:
    """Emit cooperative online BF16 -> OCP MXFP8 E4M3 + UE8M0 scale quantization into ``sA`` / ``sSFA``."""
    unpack_v = [
        f"{indent}            vals[{i*2}]=__uint_as_float(v{i//4}.{c}<<16U); vals[{i*2+1}]=__uint_as_float(v{i//4}.{c}&0xFFFF0000U);"
        for i, c in enumerate(("x", "y", "z", "w", "x", "y", "z", "w", "x", "y", "z", "w", "x", "y", "z", "w"))
    ]
    pack_p = [
        f"{indent}        pk_w[{w}] = static_cast<uint32_t>(sm120_pack_e4m3x2(vals[{w*4}]*inv_s, vals[{w*4+1}]*inv_s)) | (static_cast<uint32_t>(sm120_pack_e4m3x2(vals[{w*4+2}]*inv_s, vals[{w*4+3}]*inv_s)) << 16U);"
        for w in range(8)
    ]
    if a_sc == 1:
        ld_lines = [
            f"{indent}        const uint16_t* a_row_p = A + a_batch + (int64_t)gr * ({a_sr_expr}) + gc; float vals[32]; float amax = 0.0f;",
            f"{indent}        if (fast_a && gc + 31 < K) {{ const uint4 v0 = reinterpret_cast<const uint4*>(a_row_p)[0], v1 = reinterpret_cast<const uint4*>(a_row_p)[1], v2 = reinterpret_cast<const uint4*>(a_row_p)[2], v3 = reinterpret_cast<const uint4*>(a_row_p)[3];",
            *unpack_v,
            f"{indent}        }} else {{\n{indent}            #pragma unroll\n{indent}            for (int j = 0; j < 32; ++j) vals[j] = (gc + j < K) ? bf16_to_f32(a_row_p[j]) : 0.0f;\n{indent}        }}",
        ]
    else:
        ld_lines = [
            f"{indent}        const uint16_t* a_row_p = A + a_batch + (int64_t)gr * ({a_sr_expr}); float vals[32]; float amax = 0.0f;",
            f"{indent}        #pragma unroll\n{indent}        for (int j = 0; j < 32; ++j) vals[j] = (gc + j < K) ? bf16_to_f32(a_row_p[(int64_t)(gc + j) * {a_sc}]) : 0.0f;",
        ]
    return [
        f"{indent}for (int blk = tid; blk < {bm * k_per_stage}; blk += {threads}) {{",
        f"{indent}    const int r = blk / {k_per_stage}, kk = blk - r * {k_per_stage}, gr = bm0 + r, gc = k_off + kk * 32;",
        f"{indent}    uint32_t pk_w[8] = {{0U,0U,0U,0U,0U,0U,0U,0U}}; uint32_t exp_u = 127U;",
        f"{indent}    if (gr < M && gc < K) {{",
        *ld_lines,
        f"{indent}        #pragma unroll\n{indent}        for (int j = 0; j < 32; ++j) amax = fmaxf(amax, fabsf(vals[j]));",
        f"{indent}        const float sc_raw = fmaxf(amax * (1.0f / 448.0f), 1.17549435e-38f);",
        f"{indent}        const uint32_t sc_u = __float_as_uint(sc_raw);",
        f"{indent}        exp_u = min(254U, max(1U, ((sc_u + 0x007FFFFFU) >> 23U) & 0xFFU));",
        f"{indent}        const float inv_s = __uint_as_float((254U - exp_u) << 23U);",
        *pack_p,
        f"{indent}    }}",
        f"{indent}    u128_t pk0 = {{pk_w[0], pk_w[1], pk_w[2], pk_w[3]}}, pk1 = {{pk_w[4], pk_w[5], pk_w[6], pk_w[7]}};",
        f"{indent}    *(sA + r * {row_v4} + {swz_fn}(r, kk * 2)) = pk0; *(sA + r * {row_v4} + {swz_fn}(r, kk * 2 + 1)) = pk1;",
        f"{indent}    sSFA[r * {k_per_stage} + kk] = exp_u;",
        f"{indent}}}",
    ]


def _emit_tc_gemm_mxfp8_sf_stage(*, dst_sf: str, src_sf_expr: str, rows: int, threads: int, row_base: str, row_lim: str, sf_cols_expr: str, sf_c0_expr: str, k_per_stage: int, indent: str = "        ") -> list[str]:
    if k_per_stage == 2:
        return [
            f"{indent}for (int r = tid; r < {rows}; r += {threads}) {{ const int gr = {row_base} + r, sc = ({sf_c0_expr}); const uint8_t* sp = ({src_sf_expr}) + (int64_t)gr * ({sf_cols_expr}) + sc; "
            f"if (gr < {row_lim} && sc + 1 < ({sf_cols_expr}) && ((reinterpret_cast<uintptr_t>(sp) & 1ULL) == 0ULL)) {{ const uint16_t v = __ldg(reinterpret_cast<const uint16_t*>(sp)); {dst_sf}[r * 2] = v & 0xFFU; {dst_sf}[r * 2 + 1] = v >> 8U; }} "
            f"else {{ {dst_sf}[r * 2] = (gr < {row_lim} && sc < ({sf_cols_expr})) ? static_cast<uint32_t>(sp[0]) : 127U; {dst_sf}[r * 2 + 1] = (gr < {row_lim} && sc + 1 < ({sf_cols_expr})) ? static_cast<uint32_t>(sp[1]) : 127U; }} }}"
        ]
    if k_per_stage == 4:
        return [
            f"{indent}for (int r = tid; r < {rows}; r += {threads}) {{ const int gr = {row_base} + r, sc = ({sf_c0_expr}); const uint8_t* sp = ({src_sf_expr}) + (int64_t)gr * ({sf_cols_expr}) + sc; "
            f"if (gr < {row_lim} && sc + 3 < ({sf_cols_expr}) && ((reinterpret_cast<uintptr_t>(sp) & 3ULL) == 0ULL)) {{ const uint32_t v = __ldg(reinterpret_cast<const uint32_t*>(sp)); {dst_sf}[r * 4] = v & 0xFFU; {dst_sf}[r * 4 + 1] = (v >> 8U) & 0xFFU; {dst_sf}[r * 4 + 2] = (v >> 16U) & 0xFFU; {dst_sf}[r * 4 + 3] = v >> 24U; }} "
            f"else for (int ks = 0; ks < 4; ++ks) {dst_sf}[r * 4 + ks] = (gr < {row_lim} && sc + ks < ({sf_cols_expr})) ? static_cast<uint32_t>(sp[ks]) : 127U; }}"
        ]
    return [f"{indent}for (int r = tid; r < {rows}; r += {threads}) {{ const int gr = {row_base} + r; for (int ks = 0; ks < {k_per_stage}; ++ks) {{ const int sc = ({sf_c0_expr}) + ks; {dst_sf}[r * {k_per_stage} + ks] = (gr < {row_lim} && sc < ({sf_cols_expr})) ? static_cast<uint32_t>(({src_sf_expr})[(int64_t)gr * ({sf_cols_expr}) + sc]) : 127U; }} }}"]


def _emit_tc_nvfp4_a_stage(*, prequant_a: bool, a_nv_sym: str, smem_a_v4: int, row_v4: int, bm: int, threads: int, k_per_stage: int, swz_fn: str, a_sr_expr: str = "K", a_sc: int = 1, indent: str = "        ") -> list[str]:
    if prequant_a:
        return [
            *_emit_tc_gemm_cp_async_stage(smem_ptr="sA", total_v4=smem_a_v4, row_v4=row_v4, threads=threads, row_base="bm0", row_lim="M", k_off_expr="k_off", k_lim_expr="K", epv=32, elem_bytes=1, g_ptr_expr=f"{a_nv_sym} + a_nv_batch + (int64_t)gr * k_half + (gc >> 1)", fast_flag="fast_a_nv", swz_fn=swz_fn, is_nvfp4=True, indent=indent),
            *_emit_tc_gemm_nvfp4_sf_stage(dst_sf="sSFA", src_sf_expr="sfA_tail + a_sf_batch", rows=bm, threads=threads, row_base="bm0", row_lim="M", sf_cols_expr="sf_cols", sf_c0_expr="k_off >> 4", k_per_stage=k_per_stage, indent=indent),
        ]
    return _emit_tc_gemm_bf16_to_nvfp4_a_stage(total_v4=smem_a_v4, row_v4=row_v4, threads=threads, k_per_stage=k_per_stage, swz_fn=swz_fn, a_sr_expr=a_sr_expr, a_sc=a_sc, indent=indent)


def _emit_tc_nvfp4_a_tail_setup(a_nv_ptr: str) -> list[str]:
    sf_off = emit_tail_scale_offset_c_expr("((int64_t)B * M * (K >> 1))", elem_bytes=1)
    return [
        "    const int32_t k_half = K >> 1, sf_cols = K >> 4;",
        "    const int64_t a_nv_batch = (int64_t)b * M * k_half, a_sf_batch = (int64_t)b * M * sf_cols;",
        f"    const uint8_t* sfA_tail = {a_nv_ptr} + {sf_off};",
        f"    const bool fast_a_nv = ((k_half & 15) == 0) && ((reinterpret_cast<uintptr_t>({a_nv_ptr} + a_nv_batch) & 15ULL) == 0ULL);",
    ]


def _resolve_sm120_cta_traversal(
    prog: TileMonoidProgram | None, *, bm: int, bn: int, elem_bytes_a: float = 2.0, elem_bytes_b: float = 1.0,
) -> Any:
    from .tile_morphism_ir import CtaTraversalSpec, solve_cta_swizzle_traversal
    meta = dict(prog.metadata) if prog is not None else {}
    if prog is not None and isinstance(prog.cta_traversal, CtaTraversalSpec):
        return prog.cta_traversal
    m_v = max(1, int(prog.m)) if prog is not None else max(bm, 64)
    n_v = max(1, int(prog.n)) if prog is not None else max(bn, 64)
    k_v = max(1, int(prog.k)) if prog is not None else 1024
    mt = max(1, (m_v + bm - 1) // bm)
    nt = max(1, (n_v + bn - 1) // bn)
    q_gm = max(1, int(meta.get("quotient_gm", 1) or 1))
    q_gn = max(1, int(meta.get("quotient_gn", 1) or 1))
    q_m_exts = tuple(int(e) for e in (meta.get("quotient_m_extents") or ()) if int(e) > 0)
    q_n_exts = tuple(int(e) for e in (meta.get("quotient_n_extents") or ()) if int(e) > 0)
    f_ep = max(1, int(meta.get("fission_epochs", 1) or 1))
    f_bnds = tuple((int(a), int(b)) for a, b in (meta.get("fission_m_bounds") or ()))
    l2_b = max(1024 * 1024, int(meta.get("l2_bytes", 96 * 1024 * 1024) or (96 * 1024 * 1024)))
    return solve_cta_swizzle_traversal(
        mt, nt, bm=bm, bn=bn, k_dim=k_v, l2_bytes=l2_b,
        elem_bytes_a=elem_bytes_a, elem_bytes_b=elem_bytes_b,
        quotient_gm=q_gm, quotient_gn=q_gn, fission_epochs=f_ep,
        fission_m_bounds=f_bnds, quotient_m_extents=q_m_exts, quotient_n_extents=q_n_exts,
    )


def _emit_tc_gemm_group_publish_epilogue(cta_trav: Any, *, has_pub_doorbell: bool) -> list[str]:
    """Checklist 01 L34: per-group atomic completion counter + system visibility fence + transport doorbell."""
    if not has_pub_doorbell:
        return []
    n_grps = max(1, int(cta_trav.total_groups))
    cnts = ", ".join(str(max(1, int(cta_trav.group_tile_count(g)))) for g in range(n_grps))
    return [
        "    __syncthreads();",
        "    if (tid == 0 && pub_group_done != nullptr && pub_doorbell != nullptr) {",
        f"        const uint32_t _grp_exp[{n_grps}] = {{ {cnts} }};",
        f"        if (sigma_q_grp >= 0 && sigma_q_grp < {n_grps}) {{",
        "            __threadfence_system();",
        "            if (atomicAdd(&pub_group_done[sigma_q_grp], 1U) + 1U == _grp_exp[sigma_q_grp]) {",
        "                pub_group_done[sigma_q_grp] = 0U;",
        "                __threadfence_system();",
        "                atomicExch(&pub_doorbell[sigma_q_grp], pub_epoch);",
        "            }",
        "        }",
        "    }",
    ]


def _emit_tc_gemm_cta_prologue(*, bm: int, bn: int, wn: int, split_k: int, bk: int | None = None, smem_decls: Sequence[str] = (), cta_trav: Any = None, step_expr: str | None = None) -> list[str]:
    batch_lines = (
        ["    const int32_t b = blockIdx.z / split_k, sp = blockIdx.z % split_k;", *([f"    const int32_t total_kt = (K + {bk} - 1) / {bk}, kt_per = (total_kt + split_k - 1) / split_k, kt_start = min(total_kt, sp * kt_per), kt_end = min(total_kt, kt_start + kt_per);"] if bk is not None else [])]
        if split_k > 1 else
        ["    const int32_t b = blockIdx.z;", *([f"    const int32_t kt_start = 0, kt_end = (K + {bk} - 1) / {bk};"] if bk is not None else [])]
    )
    trav_lines = (
        cta_trav.emit_cuda_invert_sigma(bm=bm, bn=bn, step_expr=step_expr)
        if cta_trav is not None
        else [
            f"    const int32_t lin_cta = ({step_expr if step_expr is not None else 'blockIdx.y * g_n + blockIdx.x'}), swz_w = min(8, max(1, g_n)), grp_sz = g_m * swz_w, grp_id = lin_cta / grp_sz, rem_cta = lin_cta % grp_sz;",
            f"    const int32_t first_n = grp_id * swz_w, cur_w = min(swz_w, g_n - first_n), bm0 = (rem_cta / cur_w) * {bm}, bn0 = (first_n + (rem_cta % cur_w)) * {bn};",
            "    const int32_t sigma_ep = 0, sigma_q_grp = 0;",
        ]
    )
    return [
        "    extern __shared__ u128_t smem[];", *smem_decls,
        "    const int32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3;",
        f"    const int32_t wm_id = wid / {wn}, wn_id = wid % {wn}, g_m = (M + {bm} - 1) / {bm}, g_n = (N + {bn} - 1) / {bn};",
        *trav_lines,
        *batch_lines, "    if (b >= B) return;",
    ]


def _emit_tc_gemm_acc_zero(tm: int, tn: int, *, is_i32: bool = False) -> list[str]:
    if is_i32:
        return [f"    int32_t acc[{tm}][{tn}][4];\n    #pragma unroll\n    for (int i = 0; i < {tm}; ++i) for (int j = 0; j < {tn}; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0;"]
    return [f"    float acc[{tm}][{tn}][4];\n    #pragma unroll\n    for (int i = 0; i < {tm}; ++i) for (int j = 0; j < {tn}; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;"]


def _emit_codec_page_i8_store_stmt(idx_var: str, q_expr: str, sc_expr: str, output_page: Any, *, indent: str = "        ") -> list[str]:
    layout = output_page.layout
    smap = layout.stream_map()
    if "data" not in smap:
        raise NotImplementedError(f"TODO: SM 120 CodecPage output missing 'data' stream: {sorted(smap)}")
    _, data_bb, data_off, _ = smap["data"]
    bpp, pg_b = int(layout.blocks_per_page), int(layout.page_bytes)
    lines = [
        f"{indent}{{ const int64_t _blk = ({idx_var}) >> 6, _pg = _blk / {bpp}, _bpg = _blk - _pg * {bpp};",
        f"{indent}  reinterpret_cast<int8_t*>(O + _pg * {pg_b}LL + {data_off}LL + _bpg * {data_bb}LL)[({idx_var}) & 63] = ({q_expr});",
    ]
    if "scale" in smap:
        sc_dt, sc_bb, sc_off, _ = smap["scale"]
        if sc_dt == BufferDtype.F32:
            sc_st = f"*reinterpret_cast<float*>(O + _pg * {pg_b}LL + {sc_off}LL + _bpg * {sc_bb}LL) = ({sc_expr});"
        elif sc_dt == BufferDtype.F16:
            sc_st = f"*reinterpret_cast<__half*>(O + _pg * {pg_b}LL + {sc_off}LL + _bpg * {sc_bb}LL) = f32_to_f16_rn({sc_expr});"
        elif sc_dt in (BufferDtype.U8, BufferDtype.FP8):
            sc_st = f"*(O + _pg * {pg_b}LL + {sc_off}LL + _bpg * {sc_bb}LL) = f32_to_ue4m3_rn({sc_expr});"
        else:
            raise NotImplementedError(f"TODO: SM 120 CodecPage output scale dtype {sc_dt!r} not implemented")
        lines.append(f"{indent}  if ((({idx_var}) & 63LL) == 0LL) {{ {sc_st} }}")
    lines.append(f"{indent}}}")
    return lines


def _emit_tc_gemm_epilogue_store(
    *, tm: int, tn: int, eff_out_bf16: bool, eff_eps: tuple[EpilogueOp, ...], ep_call: str, split_k: int,
    scale_mul: str = "", row_scale_sym: str = "", col_scale_sym: str = "",
    o_layout_strides: tuple[int, int, int, int] | None = None,
    out_codomain: ExecCodomain | None = None, acc_is_i32: bool = False, output_page: Any = None,
) -> list[str]:
    eff_ocd = out_codomain if out_codomain is not None else (ExecCodomain.BF16 if eff_out_bf16 else ExecCodomain.F32)
    if split_k > 1 or o_layout_strides is None:
        o_base = "((int64_t)b * split_k + sp) * M * N" if split_k > 1 else "(int64_t)b * M * N"
        o_sr_expr, o_sc_mul = "N", ""
    else:
        o_sb, o_sr, o_sc, o_off = o_layout_strides
        o_base = f"(int64_t)b * {o_sb} + {o_off}"
        o_sr_expr = str(o_sr)
        o_sc_mul = "" if o_sc == 1 else f" * {o_sc}"

    if eff_ocd == ExecCodomain.I8:
        if split_k > 1:
            raise ValueError("Split-K stage 1 partials must accumulate in FP32, not INT8")
        if acc_is_i32 and eff_eps:
            raise NotImplementedError("TODO: SM 120 pure-INT8 TC GEMM scalar float epilogue ops require Tier-2 4xi8 SWAR fusion")
        tail_off_e = emit_tail_scale_offset_c_expr("((int64_t)B * M * N)", elem_bytes=1)
        hdr = [
            f"    const int64_t o_base = {o_base}; const int32_t g_id = lane >> 2, t_id = (lane & 3) << 1;",
            "    const float o_blk_sc = sm120_dyadic_inv_scale_f32(dyadic_m, dyadic_shift);",
            *([] if output_page is not None else [f"    float* o_scales = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(O) + ({tail_off_e}));"]),
        ]
        r0_sc = f"{scale_mul} * {row_scale_sym}[(int64_t)b * M + r0]" if row_scale_sym else scale_mul
        r1_sc = f"{scale_mul} * {row_scale_sym}[(int64_t)b * M + r1]" if row_scale_sym else scale_mul
        c0_sc = f" * {col_scale_sym}[c0]" if col_scale_sym else ""
        c1_sc = f" * {col_scale_sym}[c1]" if col_scale_sym else ""

        def _f_ep(v_expr: str, c_var: str, i_var: str) -> str:
            return f"tc_apply_ep({v_expr}, {c_var}, {i_var}{ep_call})" if eff_eps else v_expr

        loop_body: list[str] = [
            f"    #pragma unroll\n    for (int mi = 0; mi < {tm}; ++mi) for (int ni = 0; ni < {tn}; ++ni) {{",
            f"        const int32_t r0 = bm0 + wm_id * {tm * 16} + mi * 16 + g_id, r1 = r0 + 8, c0 = bn0 + wn_id * {tn * 8} + ni * 8 + t_id, c1 = c0 + 1;",
            f"        const int64_t i0 = o_base + (int64_t)r0 * {o_sr_expr} + (int64_t)c0{o_sc_mul};",
            f"        const int64_t i1 = o_base + (int64_t)r0 * {o_sr_expr} + (int64_t)c1{o_sc_mul};",
            f"        const int64_t i2 = o_base + (int64_t)r1 * {o_sr_expr} + (int64_t)c0{o_sc_mul};",
            f"        const int64_t i3 = o_base + (int64_t)r1 * {o_sr_expr} + (int64_t)c1{o_sc_mul};",
        ]
        if acc_is_i32:
            loop_body.append(
                "        const uint32_t q4 = sm120_dyadic_sr_i32x4_to_i8x4(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3], dyadic_m, dyadic_shift, prng_seed, static_cast<uint32_t>(i0));"
            )
        else:
            loop_body.extend([
                f"        const int32_t fx0 = (r0 < M && c0 < N) ? sm120_f32_to_fixed_i32({_f_ep(f'acc[mi][ni][0]{r0_sc}{c0_sc}', 'c0', 'i0')}, 16) : 0;",
                f"        const int32_t fx1 = (r0 < M && c1 < N) ? sm120_f32_to_fixed_i32({_f_ep(f'acc[mi][ni][1]{r0_sc}{c1_sc}', 'c1', 'i1')}, 16) : 0;",
                f"        const int32_t fx2 = (r1 < M && c0 < N) ? sm120_f32_to_fixed_i32({_f_ep(f'acc[mi][ni][2]{r1_sc}{c0_sc}', 'c0', 'i2')}, 16) : 0;",
                f"        const int32_t fx3 = (r1 < M && c1 < N) ? sm120_f32_to_fixed_i32({_f_ep(f'acc[mi][ni][3]{r1_sc}{c1_sc}', 'c1', 'i3')}, 16) : 0;",
                "        const uint32_t q4 = sm120_dyadic_sr_i32x4_to_i8x4(fx0, fx1, fx2, fx3, dyadic_m, dyadic_shift + 16, prng_seed, static_cast<uint32_t>(i0));",
            ])
        for cond, iv, sh in (("r0 < M && c0 < N", "i0", 0), ("r0 < M && c1 < N", "i1", 8), ("r1 < M && c0 < N", "i2", 16), ("r1 < M && c1 < N", "i3", 24)):
            q_ex = f"static_cast<int8_t>((q4 >> {sh}U) & 0xFFU)" if sh else "static_cast<int8_t>(q4 & 0xFFU)"
            if output_page is not None:
                loop_body.append(f"        if ({cond}) {{")
                loop_body.extend(_emit_codec_page_i8_store_stmt(iv, q_ex, "o_blk_sc", output_page, indent="            "))
                loop_body.append("        }")
            else:
                loop_body.append(f"        if ({cond}) {{ O[{iv}] = {q_ex}; if (({iv} & 63LL) == 0LL) o_scales[{iv} >> 6] = o_blk_sc; }}")
        loop_body.append("    }")
        return hdr + loop_body

    def _st(c_var: str, i_var: str) -> str:
        e = f"tc_apply_ep(v, {c_var}, {i_var}{ep_call})" if eff_eps else "v"
        return f"f32_to_bf16_rn({e})" if eff_out_bf16 else e
    r0_sc = f"{scale_mul} * {row_scale_sym}[(int64_t)b * M + r0]" if row_scale_sym else scale_mul
    r1_sc = f"{scale_mul} * {row_scale_sym}[(int64_t)b * M + r1]" if row_scale_sym else scale_mul
    c0_sc = f" * {col_scale_sym}[c0]" if col_scale_sym else ""
    c1_sc = f" * {col_scale_sym}[c1]" if col_scale_sym else ""
    acc_rd = (lambda idx: f"sm120_i32_to_f32_no_i2f(acc[mi][ni][{idx}])") if acc_is_i32 else (lambda idx: f"acc[mi][ni][{idx}]")
    return [
        f"    const int64_t o_base = {o_base}; const int32_t g_id = lane >> 2, t_id = (lane & 3) << 1;",
        f"    #pragma unroll\n    for (int mi = 0; mi < {tm}; ++mi) for (int ni = 0; ni < {tn}; ++ni) {{",
        f"        int r0 = bm0 + wm_id * {tm * 16} + mi * 16 + g_id, r1 = r0 + 8, c0 = bn0 + wn_id * {tn * 8} + ni * 8 + t_id, c1 = c0 + 1;",
        f"        if (r0 < M && c0 < N) {{ int64_t i0 = o_base + (int64_t)r0 * {o_sr_expr} + (int64_t)c0{o_sc_mul}; float v = {acc_rd(0)}{r0_sc}{c0_sc}; O[i0] = {_st('c0', 'i0')}; }}",
        f"        if (r0 < M && c1 < N) {{ int64_t i1 = o_base + (int64_t)r0 * {o_sr_expr} + (int64_t)c1{o_sc_mul}; float v = {acc_rd(1)}{r0_sc}{c1_sc}; O[i1] = {_st('c1', 'i1')}; }}",
        f"        if (r1 < M && c0 < N) {{ int64_t i2 = o_base + (int64_t)r1 * {o_sr_expr} + (int64_t)c0{o_sc_mul}; float v = {acc_rd(2)}{r1_sc}{c0_sc}; O[i2] = {_st('c0', 'i2')}; }}",
        f"        if (r1 < M && c1 < N) {{ int64_t i3 = o_base + (int64_t)r1 * {o_sr_expr} + (int64_t)c1{o_sc_mul}; float v = {acc_rd(3)}{r1_sc}{c1_sc}; O[i3] = {_st('c1', 'i3')}; }}",
        "    }",
    ]


def _emit_mma_inner_loop(
    *, tm: int, tn: int, k_per_stage: int, row_v4: int, swz_fn: str, mma_fn: str, mma_k_v4: int = 2,
    is_nvfp4_sf: bool = False, is_s8: bool = False, kk_expr: str | None = None, indent: str = "        ",
    sa_sym: str = "sA", sb_sym: str = "sB", ssfa_sym: str = "sSFA", ssfb_sym: str = "sSFB", acc_sym: str = "acc",
    s8_k_span: tuple[int, int] | None = None, single_row_a: bool = False,
) -> list[str]:
    sf_a = ", sfa[mi]" if is_nvfp4_sf else ""
    in_b = f"{indent}    " if kk_expr is None else indent
    kk_v = "kk" if kk_expr is None else f"({kk_expr})"
    def _mma_call(mi_e: str, ni_e: str, b0_e: str, b1_e: str, sfb_e: str = "") -> str:
        d = f"{acc_sym}[{mi_e}][{ni_e}]"
        c_tail = f", {d}[0], {d}[1], {d}[2], {d}[3]" if is_s8 else ""
        return f"{mma_fn}({d}[0], {d}[1], {d}[2], {d}[3], ra[{mi_e}][0], ra[{mi_e}][1], ra[{mi_e}][2], ra[{mi_e}][3], {b0_e}, {b1_e}{sf_a}{sfb_e}{c_tail});"
    a_masks = []
    if s8_k_span is not None:
        lo, hi = s8_k_span
        for reg in range(4):
            byte_masks = []
            for byte in range(4):
                k_byte = f"(lane & 3) * 4 + {reg // 2 * 16 + byte}"
                byte_masks.append(f"(({lo} <= {k_byte} && {k_byte} < {hi}) ? 0x{255 << (8 * byte):08x}u : 0u)")
            a_masks.append(f"{in_b}    ra[mi][{reg}] &= " + " | ".join(byte_masks) + ";")
    lines: list[str] = [f"{indent}#pragma unroll\n{indent}for (int kk = 0; kk < {k_per_stage}; ++kk) {{"] if kk_expr is None else []
    a_ld_lines = (
        [
            f"{in_b}    int ac16 = {kk_v} * {mma_k_v4} + ((lane >> 4) & 1);",
            f"{in_b}    ldmatrix_x4(ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], {sa_sym} + ac16);",
        ]
        if single_row_a
        else [
            f"{in_b}    int ar = wm_id * {tm * 16} + mi * 16 + (lane & 15), ac16 = {kk_v} * {mma_k_v4} + ((lane >> 4) & 1);",
            f"{in_b}    ldmatrix_x4(ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], {sa_sym} + ar * {row_v4} + {swz_fn}(ar, ac16));",
        ]
    )
    lines.extend([
        f"{in_b}uint32_t ra[{tm}][4];" + (f" uint32_t sfa[{tm}];" if is_nvfp4_sf else ""),
        f"{in_b}#pragma unroll\n{in_b}for (int mi = 0; mi < {tm}; ++mi) {{",
        *a_ld_lines,
        *a_masks,
        *([f"{in_b}    sfa[mi] = {ssfa_sym}[(wm_id * {tm * 16} + mi * 16 + gid + (tid4 & 1) * 8) * {k_per_stage} + {kk_v}];"] if is_nvfp4_sf else []),
        f"{in_b}}}",
    ])
    if tn % 2 == 0 and tn >= 2:
        lines.extend([
            f"{in_b}#pragma unroll\n{in_b}for (int np = 0; np < {tn // 2}; ++np) {{",
            f"{in_b}    int br = wn_id * {tn * 8} + np * 16 + ((lane & 7) | ((lane & 16) >> 1)), bc16 = {kk_v} * {mma_k_v4} + ((lane >> 3) & 1);",
            f"{in_b}    uint32_t b0, b1, b2, b3; ldmatrix_x4(b0, b1, b2, b3, {sb_sym} + br * {row_v4} + {swz_fn}(br, bc16));",
            *([f"{in_b}    uint32_t sfb0 = {ssfb_sym}[(wn_id * {tn * 8} + np * 16 + gid) * {k_per_stage} + {kk_v}], sfb1 = {ssfb_sym}[(wn_id * {tn * 8} + np * 16 + 8 + gid) * {k_per_stage} + {kk_v}];"] if is_nvfp4_sf else []),
            f"{in_b}    #pragma unroll\n{in_b}    for (int mi = 0; mi < {tm}; ++mi) {{",
            f"{in_b}        {_mma_call('mi', 'np * 2', 'b0', 'b1', ', sfb0' if is_nvfp4_sf else '')}",
            f"{in_b}        {_mma_call('mi', 'np * 2 + 1', 'b2', 'b3', ', sfb1' if is_nvfp4_sf else '')}",
            f"{in_b}    }}",
            f"{in_b}}}",
        ])
    else:
        lines.extend([
            f"{in_b}uint32_t rb[{tn}][2];" + (f" uint32_t sfb[{tn}];" if is_nvfp4_sf else ""),
            f"{in_b}#pragma unroll\n{in_b}for (int ni = 0; ni < {tn}; ++ni) {{",
            f"{in_b}    int br = wn_id * {tn * 8} + ni * 8 + (lane & 7), bc16 = {kk_v} * {mma_k_v4} + ((lane >> 3) & 1);",
            f"{in_b}    uint32_t t2, t3; ldmatrix_x4(rb[ni][0], rb[ni][1], t2, t3, {sb_sym} + br * {row_v4} + {swz_fn}(br, bc16));",
            *([f"{in_b}    sfb[ni] = {ssfb_sym}[(wn_id * {tn * 8} + ni * 8 + gid) * {k_per_stage} + {kk_v}];"] if is_nvfp4_sf else []),
            f"{in_b}}}",
            f"{in_b}#pragma unroll\n{in_b}for (int mi = 0; mi < {tm}; ++mi) for (int ni = 0; ni < {tn}; ++ni)",
            f"{in_b}    {_mma_call('mi', 'ni', 'rb[ni][0]', 'rb[ni][1]', ', sfb[ni]' if is_nvfp4_sf else '')}",
        ])
    if kk_expr is None:
        lines.append(f"{indent}}}")
    return lines


def _emit_stratum_pipeline(
    *, stages: int, split_k: int, sk_tot_expr: str, stg_v4: int, sa_v4: int, sb_v4: int, bm: int, kps: int,
    k_off_expr: str, ld_body: list[str], mma_lines: list[str], is_nvfp4_sf: bool = False, use_raw_b: bool = False,
    post_wait_unpack: list[str] | None = None, post_mma_decode: list[str] | None = None,
    pre_computed_kt: bool = False, kt_setup_lines: Sequence[str] | None = None, post_sync: bool = True,
) -> list[str]:
    """Emit multi-stage ``cp.async`` prologue + main loop for a single stratum."""
    wait_line = ["            cp_async_wait<0>();"] if stages == 2 else [f"            if (step + {stages - 1} < n_kt) {{ cp_async_wait<{stages - 2}>(); }} else {{ cp_async_wait<0>(); }}"]
    b_sym_ld = "sB_raw" if use_raw_b else "sB"
    sf_ld = [f"            uint32_t* sSFA = reinterpret_cast<uint32_t*>({b_sym_ld} + {sb_v4}), *sSFB = sSFA + {bm * kps};"] if is_nvfp4_sf else []
    sf_use = [f"            const uint32_t* sSFA = reinterpret_cast<const uint32_t*>({b_sym_ld} + {sb_v4}); {'uint32_t*' if use_raw_b else 'const uint32_t*'} sSFB = {'const_cast<uint32_t*>(sSFA + ' + str(bm * kps) + ')' if use_raw_b else 'sSFA + ' + str(bm * kps)};"] if is_nvfp4_sf else []
    kt_hdr = (
        list(kt_setup_lines) if kt_setup_lines is not None else (
            ["        const int32_t kt0 = kt_start, kt1 = kt_end, n_kt = kt1 - kt0;"] if pre_computed_kt
            else [f"        const int32_t sk_tot = {sk_tot_expr};", ("        const int32_t sk_per = (sk_tot + split_k - 1) / split_k, kt0 = min(sk_tot, sp * sk_per), kt1 = min(sk_tot, kt0 + sk_per), n_kt = kt1 - kt0;" if split_k > 1 else "        const int32_t kt0 = 0, kt1 = sk_tot, n_kt = kt1 - kt0;")]
        )
    )
    use_stage = (
        [f"            const u128_t* sA = smem + (step % {stages}) * {stg_v4}, *sB_raw = sA + {sa_v4}; u128_t* sB = sB_scratch; const int32_t k_tile = kt0 + step;", *sf_use, *(post_wait_unpack or []), "            __syncthreads();"]
        if use_raw_b else [f"            const u128_t* sA = smem + (step % {stages}) * {stg_v4}, *sB = sA + {sa_v4};", *sf_use]
    )
    dec_sf = [f"            uint32_t* sSFB = reinterpret_cast<uint32_t*>(sB + {sb_v4}) + {bm * kps};"] if is_nvfp4_sf else []
    pre_extra = [f"        auto dec_b = [&](int stg, int k_tile) {{ u128_t* sB = smem + stg * {stg_v4} + {sa_v4};", *dec_sf, *post_mma_decode, "        };"] if post_mma_decode else []
    pre_call = f"        for (int p_i = 0; p_i < {stages - 1}; ++p_i) if (p_i < n_kt) {{ ld_stg(p_i, kt0 + p_i); dec_b(p_i, kt0 + p_i); }}" if post_mma_decode else f"        for (int p_i = 0; p_i < {stages - 1}; ++p_i) if (p_i < n_kt) ld_stg(p_i, kt0 + p_i);"
    return [
        *kt_hdr,
        f"        auto ld_stg = [&](int stg, int k_tile) {{\n            const int32_t k_off = {k_off_expr}; u128_t* sA = smem + stg * {stg_v4}, *{'sB_raw' if use_raw_b else 'sB'} = sA + {sa_v4};",
        *sf_ld, *ld_body, "        };", *pre_extra, pre_call,
        "        for (int step = 0; step < n_kt; ++step) {",
        *wait_line, f"            __syncthreads(); const int pf = step + {stages - 1}; if (pf < n_kt) ld_stg(pf % {stages}, kt0 + pf);",
        *use_stage, *mma_lines, *([f"            if (pf < n_kt) dec_b(pf % {stages}, kt0 + pf);"] if post_mma_decode else []), "        }",
        *(["        cp_async_wait<0>(); __syncthreads();"] if post_sync else []),
    ]


# ---- 2. Single Unified Parametric SM120 C1 TC Contraction Transducer ----


def _emit_mr_radix_flush(indent: str, *, ra: int, rw: int, tm: int, tn: int, ba_s: int, bw_s: int, dst_acc: str) -> list[str]:
    places = sorted((ba_s**u * bw_s**v, u, v) for u in range(ra) for v in range(rw))
    lines = [
        f"{indent}#pragma unroll",
        f"{indent}for (int mi = 0; mi < {tm}; ++mi) for (int ni = 0; ni < {tn}; ++ni) for (int e = 0; e < 4; ++e) {{",
        f"{indent}    int32_t rest = i_acc[mi][ni][e]; i_acc[mi][ni][e] = 0;",
    ]
    for place, u, v in reversed(places):
        if place == 1:
            lines.append(f"{indent}    {dst_acc}[{u}][{v}][mi][ni][e] += rest;")
        else:
            tag = f"_{u}_{v}"
            lines.extend((
                f"{indent}    const int32_t rem{tag} = rest % {place};",
                f"{indent}    const int32_t adj{tag} = (rem{tag} > {place // 2}) - (rem{tag} < {-(place // 2)});",
                f"{indent}    const int32_t q{tag} = rest / {place} + adj{tag};",
                f"{indent}    {dst_acc}[{u}][{v}][mi][ni][e] += q{tag};",
                f"{indent}    rest = rem{tag} - adj{tag} * {place};",
            ))
    return [*lines, f"{indent}}}"]


def _emit_unified_tc_gemm(
    prog: TileMonoidProgram | None, *, bm: int, bn: int, bk: int, stages: int, split_k: int = 1,
    is_fp8: bool = False, is_nvfp4: bool = False, scale_mode: ScaleGranularity = ScaleGranularity.NONE,
    weight_codec: CodecExpr | None = None, act_codomain: ExecCodomain | None = None, out_bf16: bool | None = None,
    out_codomain: ExecCodomain | None = None,
    epilogue_ops: Sequence[Any] = (), skip_fwht: bool = False, kernel_name: str | None = None,
    plan: ParetoTilePlan | None = None, swizzle_bits: int | None = None, swizzle_base: int | None = None,
    swizzle_shift: int | None = None,
) -> Sm120JitKernelSource:
    """Single unified parametric SM120 C1 TC contraction transducer (BF16/FP8/MXFP8/NVFP4/INT8/CodecMicroIR/BlockSplitSum/MixedRadix/OzakiCRT)."""
    eff_plan = _resolve_plan(prog, plan)
    eff_bm, eff_bn, eff_bk, eff_stages = _resolve_gemm_tile(eff_plan, bm, bn, bk, stages)
    if prog is not None and weight_codec is None:
        weight_codec = getattr(prog, "weight_codec", None)
    eff_skip_fwht = bool(skip_fwht or (prog is not None and (bool(dict(prog.metadata).get("skip_fwht", False)) or resolve_canonical_epilogue(prog).skip_fwht)))
    swz_kw: dict[str, Any] = {"plan": eff_plan, "swizzle_bits": swizzle_bits, "swizzle_base": swizzle_base, "swizzle_shift": swizzle_shift}
    eff_wc: CodecExpr | None = weight_codec
    if prog is not None:
        type_check_program(prog, skip_fwht=eff_skip_fwht, weight_codec=eff_wc)
        if not any(isinstance(n, ContractNode) for n in prog.fold.body):
            raise ValueError(f"TileMonoidProgram {prog.name!r} has no ContractNode")
        if eff_wc is None and len(prog.inputs) >= 2:
            eff_wc = lift_domain_to_codec_expr(prog.inputs[1].domain)
    tspec: CodecTransducerSpec | None = lower_codec_to_transducer(eff_wc, int(prog.k) if prog is not None else 0, skip_fwht=eff_skip_fwht) if eff_wc is not None else None
    eff_sk = max(1, int(split_k))
    page_map = getattr(prog, "page_map", None) if prog is not None else None
    input_page_a = page_map.inputs[0][2] if (page_map is not None and getattr(page_map, "inputs", None)) else None
    output_page = getattr(page_map, "output", None) if (page_map is not None and eff_sk == 1) else None
    eff_out_cd = ExecCodomain.F32 if eff_sk > 1 else _resolve_out_codomain(prog, out_bf16, out_codomain)
    eff_out_i8 = eff_out_cd == ExecCodomain.I8
    eff_out_bf16 = eff_out_cd == ExecCodomain.BF16
    eff_eps = () if eff_sk > 1 else _collect_epilogues(prog, epilogue_ops)
    ep_fn, ep_params, ep_feats, ep_call = _emit_epilogue_fn(eff_eps, res_is_bf16=eff_out_bf16, res_is_i8=eff_out_i8)
    dyadic_params: list[tuple[str, str, str]] = (
        [("int32_t dyadic_m", "dyadic_m", "i32"), ("int32_t dyadic_shift", "dyadic_shift", "i32"), ("uint32_t prng_seed", "prng_seed", "u32")]
        if eff_out_i8 else []
    )
    wm, wn, total_warps, threads, tm, tn = _warp_layout(eff_bm, eff_bn, eff_plan)

    staged_type = ExecCodomain.I8 if is_fp8 else (ExecCodomain.FP4 if is_nvfp4 else eff_plan.exec_codomain)
    staging = sm120_staging(tspec, eff_bm, eff_bn, eff_bk, eff_stages, staged_type)

    # Mode A: Ozaki-III / Ozaki-IIIC multi-slice s8 CRT contraction (zero plan clamps)
    if tspec is not None and isinstance(tspec.ozaki_spec, OzakiCrtCode):
        if eff_out_i8:
            raise NotImplementedError("TODO: SM 120 Ozaki-III CRT INT8 dyadic output epilogue not yet implemented")
        oz = tspec.ozaki_spec
        if eff_bk < 32 or (eff_bk % 32) != 0:
            raise ValueError(f"SM120 Ozaki CRT lowering requires plan.bk to be a positive multiple of 32, got {eff_bk}")
        if eff_stages < 2:
            raise ValueError(f"SM120 Ozaki CRT lowering requires plan.stages >= 2, got {eff_stages}")
        row_v4, k_per_stage = eff_bk // 16, eff_bk // 32
        smem_a_v4, smem_b_v4 = eff_bm * row_v4, eff_bn * row_v4
        stg_v4 = staging.strata[0].stage_bytes // 16
        swz_fn_src, swz_tag = emit_smem_swizzle_fn("tc_oz_swz", _build_smem_layout(max(eff_bm, eff_bn), eff_bk, 1, **swz_kw))
        o_ty = "uint16_t" if eff_out_bf16 else "float"
        from .ozaki_cyclotomic import build_ozaki_modulus_plans
        layout = oz.layout(int(prog.k))
        mods, c_p, eff_unsigned = layout.moduli, layout.channels, layout.affine
        is_cplx_out = c_p > 1
        k_eff, eff_oz_bk = layout.width, layout.block
        n_blk, kt_per_blk = sm120_ozaki_blocks(layout, eff_bk)
        product, mod_plans = build_ozaki_modulus_plans(mods, phase_bits=int(oz.phase_bits), active_channels=c_p, k_dim=eff_oz_bk)
        base_nm = prog.name if prog is not None else "ozaki3"
        kname = sanitize_ident(kernel_name or f"sm120_tc_oz3_p{oz.phase_bits}_m{len(mods)}_{'u' if eff_unsigned else 's'}_bk{eff_oz_bk}_{base_nm}_{eff_bm}x{eff_bn}x{eff_bk}_s{eff_stages}")
        mma_s8 = _emit_mma_inner_loop(tm=tm, tn=tn, k_per_stage=k_per_stage, row_v4=row_v4, swz_fn="tc_oz_swz", mma_fn="mma_s8_m16n8k32", is_s8=True, indent="                ", acc_sym="i_acc")
        slice_loops: list[str] = []
        s_idx = 0
        exact = product < (1 << 32)
        word = "uint32_t" if exact else "float"
        for pl in mod_plans:
            mj, m_bar, u_bias = pl.modulus, pl.barrett_mul, pl.unsigned_bias
            inv_mf = fmt_f32(1.0 / float(mj))
            # uj < mj, so the term fits a word. Subtracting P on carry or
            # overflow restores the canonical representative modulo P.
            combine = [
                f"                const uint32_t term = uj * {product // mj}U;",
                "                const uint32_t sum = f_hi[t_i][mi][ni][e] + term;",
                f"                f_hi[t_i][mi][ni][e] = sum < term || sum >= {product}U ? sum - {product}U : sum;",
            ] if exact else [
                f"                float trm = static_cast<float>(uj) * {inv_mf}, hi = f_hi[t_i][mi][ni][e], s = __fadd_rn(hi, trm), v = __fsub_rn(s, hi);",
                "                f_hi[t_i][mi][ni][e] = s; f_lo[t_i][mi][ni][e] = __fadd_rn(f_lo[t_i][mi][ni][e], __fadd_rn(__fsub_rn(hi, __fsub_rn(s, v)), __fsub_rn(trm, v)));",
            ]
            ch_blocks: list[str] = [
                f"        {{ // Ozaki-IIIC modulus {mj} (p={oz.phase_bits}, c_p={c_p}, all-{c_p} fused Barrett inv-NTT)",
                f"            uint32_t ntt_acc[{c_p}][{tm}][{tn}][4];",
                f"            #pragma unroll\n            for (int t_i = 0; t_i < {c_p}; ++t_i) for (int mi = 0; mi < {tm}; ++mi) for (int ni = 0; ni < {tn}; ++ni) for (int e = 0; e < 4; ++e) ntt_acc[t_i][mi][ni][e] = 0U;",
            ]
            for r_idx in range(c_p):
                ld_oz = [
                    *_emit_tc_gemm_cp_async_stage(smem_ptr="sA", total_v4=smem_a_v4, row_v4=row_v4, threads=threads, row_base="bm0", row_lim="M", k_off_expr="k_off", k_lim_expr="k_blk_end", epv=16, elem_bytes=1, g_ptr_expr="A_s + (int64_t)gr * k_eff + gc", fast_flag="fast_a", swz_fn="tc_oz_swz", indent="                    "),
                    *_emit_tc_gemm_cp_async_stage(smem_ptr="sB", total_v4=smem_b_v4, row_v4=row_v4, threads=threads, row_base="bn0", row_lim="N", k_off_expr="k_off", k_lim_expr="k_blk_end", epv=16, elem_bytes=1, g_ptr_expr="W_s + (int64_t)gr * k_eff + gc", fast_flag="fast_w", swz_fn="tc_oz_swz", indent="                    "),
                    "                    cp_async_commit();",
                ]
                pipe = _emit_stratum_pipeline(stages=eff_stages, split_k=1, sk_tot_expr="", stg_v4=stg_v4, sa_v4=smem_a_v4, sb_v4=smem_b_v4, bm=eff_bm, kps=k_per_stage, k_off_expr=f"b * {eff_oz_bk} + k_tile * {eff_bk}", ld_body=ld_oz, mma_lines=mma_s8, kt_setup_lines=[f"                const int32_t kt0 = 0, n_kt = {kt_per_blk};"], post_sync=True)
                ntt_updates = [f"                    ntt_acc[{t_i}][mi][ni][e] += r_mod * {int(pl.fused_inv_ntt_garner[t_i][r_idx])}U;" for t_i in range(c_p)]
                r_expr = (
                    [
                        f"                    const uint32_t up = static_cast<uint32_t>(i_acc[mi][ni][e] + {u_bias});",
                        f"                    const uint32_t r_mod = up - __umulhi(up, {m_bar}U) * {mj}U;",
                        *ntt_updates,
                    ]
                    if u_bias is not None else [
                        f"                    const int32_t iv = i_acc[mi][ni][e]; const uint32_t ax = (iv < 0) ? static_cast<uint32_t>(-iv) : static_cast<uint32_t>(iv);",
                        f"                    uint32_t r0 = ax - __umulhi(ax, {m_bar}U) * {mj}U; if (r0 >= {mj}U) r0 -= {mj}U;",
                        f"                    const uint32_t r_mod = (iv < 0 && r0 != 0U) ? ({mj}U - r0) : r0;",
                        *ntt_updates,
                    ]
                )
                ch_blocks.extend([
                    f"            {{ // channel {r_idx} (slice {s_idx})",
                    f"                #pragma unroll\n                for (int mi = 0; mi < {tm}; ++mi) for (int ni = 0; ni < {tn}; ++ni) for (int e = 0; e < 4; ++e) i_acc[mi][ni][e] = 0;",
                    f"                const int8_t* A_s = A + static_cast<int64_t>({s_idx}) * slice_a, *W_s = W_data + static_cast<int64_t>({s_idx}) * slice_w;",
                    *pipe,
                    f"                #pragma unroll\n                for (int mi = 0; mi < {tm}; ++mi) for (int ni = 0; ni < {tn}; ++ni) for (int e = 0; e < 4; ++e) {{",
                    *r_expr,
                    "                }",
                    "            }",
                ])
                s_idx += 1
            ch_blocks.extend([
                f"            #pragma unroll\n            for (int t_i = 0; t_i < {c_p}; ++t_i) for (int mi = 0; mi < {tm}; ++mi) for (int ni = 0; ni < {tn}; ++ni) for (int e = 0; e < 4; ++e) {{",
                f"                const uint32_t mu = ntt_acc[t_i][mi][ni][e]; uint32_t uj = mu - __umulhi(mu, {m_bar}U) * {mj}U; if (uj >= {mj}U) uj -= {mj}U;",
                *combine,
                "            }",
                "        }",
            ])
            slice_loops.extend(ch_blocks)
        if exact:
            frac_e = ("const uint32_t residue = f_hi[t_i][mi][ni][e]; "
                      f"const int32_t centered = static_cast<int32_t>(residue > {product // 2}U ? residue - {product}U : residue); "
                      f"const float frac = static_cast<float>(centered) * {fmt_f32(1.0 / product)};")
        else:
            frac_e = "const float hi = f_hi[t_i][mi][ni][e], frac = __fadd_rn(__fsub_rn(hi, rintf(hi)), f_lo[t_i][mi][ni][e]);"
        flo_decl = "" if exact else f" float f_lo[{c_p}][{tm}][{tn}][4];"
        clear = "f_hi[t_i][mi][ni][e] = 0;" + ("" if exact else " f_lo[t_i][mi][ni][e] = 0.0f;")
        flo_zero = f"        #pragma unroll\n        for (int t_i = 0; t_i < {c_p}; ++t_i) for (int mi = 0; mi < {tm}; ++mi) for (int ni = 0; ni < {tn}; ++ni) for (int e = 0; e < 4; ++e) {{ {clear} }}"
        sa_hoist = [
            f"        float sa0[{tm}][2], sw0[{tn}][2];" + (f" float sa1[{tm}][2], sa2[{tm}][2], sw1[{tn}][2], sw2[{tn}][2];" if eff_unsigned else ""),
            f"        #pragma unroll\n        for (int mi = 0; mi < {tm}; ++mi) {{ const int32_t r0 = bm0 + wm_id * {tm * 16} + mi * 16 + g_r, r1 = r0 + 8; sa0[mi][0] = (r0 < M) ? SA[sa_b + r0] : 0.0f; sa0[mi][1] = (r1 < M) ? SA[sa_b + r1] : 0.0f;" + (" sa1[mi][0] = (r0 < M) ? SA[sa_pl + sa_b + r0] : 0.0f; sa1[mi][1] = (r1 < M) ? SA[sa_pl + sa_b + r1] : 0.0f; sa2[mi][0] = (r0 < M) ? SA[2 * sa_pl + sa_b + r0] : 0.0f; sa2[mi][1] = (r1 < M) ? SA[2 * sa_pl + sa_b + r1] : 0.0f;" if eff_unsigned else "") + " }",
            f"        #pragma unroll\n        for (int ni = 0; ni < {tn}; ++ni) {{ const int32_t c0 = bn0 + wn_id * {tn * 8} + ni * 8 + g_c, c1 = c0 + 1; sw0[ni][0] = (c0 < N) ? SW[sw_b + c0] : 0.0f; sw0[ni][1] = (c1 < N) ? SW[sw_b + c1] : 0.0f;" + (" sw1[ni][0] = (c0 < N) ? SW[sw_pl + sw_b + c0] : 0.0f; sw1[ni][1] = (c1 < N) ? SW[sw_pl + sw_b + c1] : 0.0f; sw2[ni][0] = (c0 < N) ? SW[2 * sw_pl + sw_b + c0] : 0.0f; sw2[ni][1] = (c1 < N) ? SW[2 * sw_pl + sw_b + c1] : 0.0f;" if eff_unsigned else "") + " }",
        ]
        bias_hoisted = " + fmaf(sa1[mi][er], sw1[ni][ec], sa2[mi][er] * sw2[ni][ec])" if eff_unsigned else ""
        accumulate = (
            f"float bv = frac * sc_mn; bv = bv{bias_hoisted}; y_acc[t_i][mi][ni][e] += bv;"
            if eff_unsigned else "y_acc[t_i][mi][ni][e] = fmaf(frac, sc_mn, y_acc[t_i][mi][ni][e]);"
        )
        if n_blk > 1:
            body = [
                "    extern __shared__ u128_t smem[];",
                "    const int32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, g_r = lane >> 2, g_c = (lane & 3) << 1;",
                f"    const int32_t wm_id = wid / {wn}, wn_id = wid % {wn}, bm0 = static_cast<int32_t>(blockIdx.y) * {eff_bm}, bn0 = static_cast<int32_t>(blockIdx.x) * {eff_bn};",
                f"    const int32_t k_eff = {k_eff}, n_blk = {n_blk}, n_kt_all = (k_eff + {eff_bk} - 1) / {eff_bk};",
                "    const int64_t slice_a = static_cast<int64_t>(M) * k_eff, slice_w = static_cast<int64_t>(N) * k_eff;",
                "    const int64_t sa_pl = static_cast<int64_t>(n_blk) * M, sw_pl = static_cast<int64_t>(n_blk) * N;",
                "    const bool fast_a = ((k_eff & 15) == 0) && ((reinterpret_cast<uintptr_t>(A) & 15ULL) == 0ULL), fast_w = ((k_eff & 15) == 0) && ((reinterpret_cast<uintptr_t>(W_data) & 15ULL) == 0ULL);",
                f"    int32_t i_acc[{tm}][{tn}][4]; {word} f_hi[{c_p}][{tm}][{tn}][4];{flo_decl} float y_acc[{c_p}][{tm}][{tn}][4];",
                f"    #pragma unroll\n    for (int t_i = 0; t_i < {c_p}; ++t_i) for (int mi = 0; mi < {tm}; ++mi) for (int ni = 0; ni < {tn}; ++ni) for (int e = 0; e < 4; ++e) y_acc[t_i][mi][ni][e] = 0.0f;",
                "    for (int32_t b = 0; b < n_blk; ++b) {",
                f"        const int32_t k_blk_end = min(k_eff, (b + 1) * {eff_oz_bk});",
                "        const int64_t sa_b = static_cast<int64_t>(b) * M, sw_b = static_cast<int64_t>(b) * N;",
                flo_zero,
                *slice_loops,
                *sa_hoist,
                f"        #pragma unroll\n        for (int mi = 0; mi < {tm}; ++mi) for (int ni = 0; ni < {tn}; ++ni) for (int e = 0; e < 4; ++e) {{",
                "            const int er = e >> 1, ec = e & 1; const float sc_mn = sa0[mi][er] * sw0[ni][ec];",
                f"            #pragma unroll\n            for (int t_i = 0; t_i < {c_p}; ++t_i) {{ {frac_e} {accumulate} }} }}",
                "    }",
                f"    #pragma unroll\n    for (int mi = 0; mi < {tm}; ++mi) for (int ni = 0; ni < {tn}; ++ni) {{",
                f"        const int32_t mp0 = bm0 + wm_id * {tm * 16} + mi * 16 + g_r, np0 = bn0 + wn_id * {tn * 8} + ni * 8 + g_c;",
                "        const int32_t mr_e[4] = { mp0, mp0, mp0 + 8, mp0 + 8 }, nc_e[4] = { np0, np0 + 1, np0, np0 + 1 };",
                "        #pragma unroll\n        for (int e = 0; e < 4; ++e) { const int32_t rm = mr_e[e], cn = nc_e[e]; if (rm >= M || cn >= N) continue;",
                f"            #pragma unroll\n            for (int t_i = 0; t_i < {c_p}; ++t_i) {{ const int64_t o_idx = {f'static_cast<int64_t>(rm) * (N * {c_p}) + static_cast<int64_t>(cn) * {c_p} + t_i' if is_cplx_out else 'static_cast<int64_t>(rm) * N + cn'}; float val = y_acc[t_i][mi][ni][e]; {'if (t_i == 0) val = tc_apply_ep(val, cn, o_idx' + ep_call + ');' if (ep_fn and not is_cplx_out) else ''} O[o_idx] = {'f32_to_bf16_rn(val)' if eff_out_bf16 else 'val'}; }} }}",
                "    }",
            ]
        else:
            body = [
                "    extern __shared__ u128_t smem[];",
                "    const int32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, g_r = lane >> 2, g_c = (lane & 3) << 1;",
                f"    const int32_t wm_id = wid / {wn}, wn_id = wid % {wn}, bm0 = static_cast<int32_t>(blockIdx.y) * {eff_bm}, bn0 = static_cast<int32_t>(blockIdx.x) * {eff_bn};",
                f"    const int32_t k_eff = {k_eff}, k_blk_end = k_eff, b = 0, n_kt_all = (k_eff + {eff_bk} - 1) / {eff_bk};",
                "    const int64_t slice_a = static_cast<int64_t>(M) * k_eff, slice_w = static_cast<int64_t>(N) * k_eff;",
                "    const int64_t sa_pl = M, sw_pl = N, sa_b = 0, sw_b = 0;",
                "    const bool fast_a = ((k_eff & 15) == 0) && ((reinterpret_cast<uintptr_t>(A) & 15ULL) == 0ULL), fast_w = ((k_eff & 15) == 0) && ((reinterpret_cast<uintptr_t>(W_data) & 15ULL) == 0ULL);",
                f"    int32_t i_acc[{tm}][{tn}][4]; {word} f_hi[{c_p}][{tm}][{tn}][4];{flo_decl}",
                flo_zero,
                *slice_loops,
                *sa_hoist,
                f"    #pragma unroll\n    for (int mi = 0; mi < {tm}; ++mi) for (int ni = 0; ni < {tn}; ++ni) {{",
                f"        const int32_t mp0 = bm0 + wm_id * {tm * 16} + mi * 16 + g_r, np0 = bn0 + wn_id * {tn * 8} + ni * 8 + g_c;",
                "        const int32_t mr_e[4] = { mp0, mp0, mp0 + 8, mp0 + 8 }, nc_e[4] = { np0, np0 + 1, np0, np0 + 1 };",
                "        #pragma unroll\n        for (int e = 0; e < 4; ++e) { const int32_t rm = mr_e[e], cn = nc_e[e]; if (rm >= M || cn >= N) continue;",
                "            const int er = e >> 1, ec = e & 1; const float sc_mn = sa0[mi][er] * sw0[ni][ec];",
                f"            #pragma unroll\n            for (int t_i = 0; t_i < {c_p}; ++t_i) {{ {frac_e} float val = frac * sc_mn; if (t_i == 0) val = val{bias_hoisted}; const int64_t o_idx = {f'static_cast<int64_t>(rm) * (N * {c_p}) + static_cast<int64_t>(cn) * {c_p} + t_i' if is_cplx_out else 'static_cast<int64_t>(rm) * N + cn'}; {'if (t_i == 0) val = tc_apply_ep(val, cn, o_idx' + ep_call + ');' if (ep_fn and not is_cplx_out) else ''} O[o_idx] = {'f32_to_bf16_rn(val)' if eff_out_bf16 else 'val'}; }} }}",
                "    }",
            ]
        params = [
            ("const int8_t* __restrict__ A", "A", "ptr"), ("const float* __restrict__ SA", "SA", "ptr"),
            ("const int8_t* __restrict__ W_data", "W_data", "ptr"), ("const float* __restrict__ SW", "SW", "ptr"),
            (f"{o_ty}* __restrict__ O", "O", "ptr"), ("int32_t M", "M", "i32"), ("int32_t N", "N", "i32"), ("int32_t K", "K", "i32"), *ep_params,
        ]
        lgrid = ((int(prog.n) + eff_bn - 1) // eff_bn, (int(prog.m) + eff_bm - 1) // eff_bm, 1) if prog is not None else None
        ep_ptr_binds = tuple((pn, "in_edge", str(2 + i)) for i, (_, pn, ct) in enumerate(ep_params) if ct == "ptr")
        return _emit_tc_kernel(
            kname=kname, helpers=[TC_NVRTC_PRELUDE, swz_fn_src, _S8_MMA_HELPER, *ep_fn], params=params, body_stmts=body,
            program_kind="tc_ozaki3_s8_gemm", monoid_kind=MonoidKind.SUM,
            tile_config=(("bm", eff_bm), ("bn", eff_bn), ("bk", eff_bk), ("stages", eff_stages), ("ozaki_moduli", mods), ("ozaki_phase_bits", int(oz.phase_bits)), ("ozaki_block_size", eff_oz_bk)),
            epilogue_ops=eff_eps, threads=threads, smem_bytes=staging.sram_bytes(),
            features=["cp.async.s8_pipelined", "ldmatrix.m8n8.x4", swz_tag, "mma.sync.m16n8k32.s8", f"ozaki3:p{oz.phase_bits}:m{len(mods)}:bk{eff_oz_bk}", *ep_feats],
            stage_role=StageRole.TC_OZAKI3_S8_GEMM, output_param_names=("O",), weight_param_names=("W_data", "SW"),
            launch_bounds=threads, launch_grid=lgrid,
            ptr_bindings=(("A", "in_edge", "0"), ("SA", "act_sideband", StreamRole.ROW_SCALE), ("W_data", "weight_stream", "data"), ("SW", "weight_stream", "rscale"), ("O", "out_edge", "0"), *ep_ptr_binds),
        )

    # Mode B: Single or multi-stratum MixedRadix s8 (+ optional BF16/NVFP4 aux K-strata)
    mr_entries: list[tuple[int, TransducerStratum, MixedRadixPack]] = []
    if tspec is not None:
        for si, st in enumerate(tspec.strata):
            _st_core = st.codec.unwrap_transforms().core
            if staging.strata[si].operand == ExecCodomain.I8 and isinstance(_st_core, MixedRadixPack):
                mr_entries.append((si, st, _st_core))
    if mr_entries:
        assert tspec is not None
        if eff_bk < 32 or (eff_bk % 32) != 0:
            raise ValueError(f"SM120 mixed-radix TC lowering requires plan.bk to be a positive multiple of 32 (mma_s8_m16n8k32), got {eff_bk}")
        if eff_stages < 2:
            raise ValueError(f"SM120 pipelined mixed-radix TC lowering requires plan.stages >= 2, got {eff_stages}")
        mr_sis = {si for si, _, _ in mr_entries}
        mr0 = mr_entries[0][2]
        ra, rw, ba, bw = max(1, int(mr0.row_pack)), max(1, int(mr0.col_pack)), max(1, int(mr0.base_a)), max(2, int(mr0.base_w))
        if any(int(mc.row_pack) != ra or int(mc.col_pack) != rw for _, _, mc in mr_entries):
            raise ValueError(f"Multi-stratum SM120 MR composition requires uniform (row_pack, col_pack), got {[(int(mc.row_pack), int(mc.col_pack)) for _, _, mc in mr_entries]}")
        kw = mr0.radix_spec.proven_k_window()
        non_mr = [(si, st) for si, st in enumerate(tspec.strata) if si not in mr_sis and st.stratum_kind != StratumKind.ZERO]
        eff_khi, hi_stream = 0, ""
        aux_strata: list[tuple[int, int, str, str]] = []
        for si, st in non_mr:
            pfx = st.stream_path
            if st.is_pure_bf16:
                if len(non_mr) == 1 and st.k_start == 0:
                    eff_khi, hi_stream = int(st.k_len), f"{pfx}data"
                else:
                    aux_strata.append((int(st.k_start), int(st.k_len), "bf16", pfx))
            elif st.is_pure_nvfp4 and (int(st.k_len) % 64) == 0:
                aux_strata.append((int(st.k_start), int(st.k_len), "nvfp4", pfx))
            else:
                raise ValueError(f"SM120 MR K-axis split non-MR stratum {(st.k_start, st.k_len, st.codec)} cannot be silently coerced")
        multi_mr = len(mr_entries) > 1
        eff_mr_strata: tuple[tuple[int, int | None, Any, str, str, str, str, str], ...] = (
            tuple((int(st.k_start), int(st.k_len), mc, f"W_s{idx}", f"SW_s{idx}", f"{st.stream_path}data", f"{st.stream_path}rscale", st.gain_path) for idx, (si, st, mc) in enumerate(mr_entries))
            if multi_mr else
            ((int(mr_entries[0][1].k_start) if (len(tspec.strata) > 1) else eff_khi, int(mr_entries[0][1].k_len) if len(tspec.strata) > 1 else None, mr0, "W", "SW", f"{mr_entries[0][1].stream_path}data", f"{mr_entries[0][1].stream_path}rscale", mr_entries[0][1].gain_path),)
        )
        all_aux: tuple[tuple[int, int, str, str, str], ...] = (
            *(((0, eff_khi, "bf16", "W_hi", hi_stream or "s0_data"),) if eff_khi > 0 else ()),
            *((int(ak0), int(akl), akind, f"W_aux{ai}", apfx) for ai, (ak0, akl, akind, apfx) in enumerate(aux_strata)),
        )
        row_v4, k_per_stage = eff_bk // 16, eff_bk // 32
        smem_a_v4, smem_b_v4 = eff_bm * row_v4, eff_bn * row_v4
        stg_v4 = staging.strata[mr_entries[0][0]].stage_bytes // 16
        has_aux_bf16 = any(p.operand == ExecCodomain.BF16 for p in staging.strata)
        nv4_stg_v4 = next((p.stage_bytes // 16 for p in staging.strata if p.operand == ExecCodomain.FP4), 0)
        has_aux_nv4 = bool(nv4_stg_v4)
        swz_fn_src, swz_tag = emit_smem_swizzle_fn("tc_mr_swz", _build_smem_layout(max(eff_bm, eff_bn), eff_bk, 1, **swz_kw))
        hi_swz_src = emit_smem_swizzle_fn("tc_mr_hi_swz", _build_smem_layout(max(eff_bm, eff_bn), 32, 2, **swz_kw))[0] if has_aux_bf16 else ""
        nv4_swz_src = emit_smem_swizzle_fn("tc_mr_nv4_swz", _build_smem_layout(max(eff_bm, eff_bn), 32, 1, **swz_kw))[0] if has_aux_nv4 else ""
        st_tag = (f"_ms{len(eff_mr_strata)}" if multi_mr else "") + (f"_aux{len(aux_strata)}" if aux_strata else "")
        kname = sanitize_ident(kernel_name or f"sm120_tc_mr{ra}x{rw}_ba{ba}_bw{bw}{st_tag}_hi{eff_khi}_{eff_bm}x{eff_bn}x{eff_bk}s{eff_stages}{'_sk' + str(eff_sk) if eff_sk > 1 else ''}")
        o_ty = ("uint8_t" if output_page is not None else "int8_t") if eff_out_i8 else ("uint16_t" if eff_out_bf16 else "float")
        aux_params: list[tuple[str, str, str]] = []
        aux_binds: list[tuple[str, str, str]] = []
        if has_aux_bf16:
            aux_params.append(("const uint16_t* __restrict__ A_hi", "A_hi", "ptr"))
            aux_binds.append(("A_hi", "act_sideband", "hi_data"))
        if has_aux_nv4:
            aux_params.extend([("const uint8_t* __restrict__ A_nv4_data", "A_nv4_data", "ptr"), ("const uint8_t* __restrict__ A_nv4_scale", "A_nv4_scale", "ptr")])
            aux_binds.extend([("A_nv4_data", "act_sideband", StreamRole.NV4_DATA), ("A_nv4_scale", "act_sideband", StreamRole.NV4_SCALE)])
        for _ak0, _akl, akind, asym, apfx in all_aux:
            if akind == "bf16":
                aux_params.append((f"const uint16_t* __restrict__ {asym}", asym, "ptr"))
                aux_binds.append((asym, "weight_stream", apfx if asym == "W_hi" else f"{apfx}data"))
            else:
                aux_params.extend([(f"const uint8_t* __restrict__ {asym}_data", f"{asym}_data", "ptr"), (f"const uint8_t* __restrict__ {asym}_scale", f"{asym}_scale", "ptr"), (f"const float* __restrict__ {asym}_gscale", f"{asym}_gscale", "ptr")])
                aux_binds.extend([(f"{asym}_data", "weight_stream", f"{apfx}data"), (f"{asym}_scale", "weight_stream", f"{apfx}scale"), (f"{asym}_gscale", "weight_stream", f"{apfx}gscale")])
        uniq_gains = list(dict.fromkeys(gs for *_, gs in eff_mr_strata if gs))
        gain_sym_map = {gs: f"GAIN_s{gi}" for gi, gs in enumerate(uniq_gains)}
        w_params = [p for _sk0, _skl, _smr, wsym, swsym, _ws, _sws, _gs in eff_mr_strata for p in ((f"const int8_t* __restrict__ {wsym}", wsym, "ptr"), (f"const float* __restrict__ {swsym}", swsym, "ptr"))] + [(f"const float* __restrict__ {gsym}", gsym, "ptr") for gsym in gain_sym_map.values()]
        w_binds = tuple(b for _sk0, _skl, _smr, wsym, swsym, ws, sws, _gs in eff_mr_strata for b in ((wsym, "weight_stream", ws), (swsym, "weight_stream", sws))) + tuple((gsym, "weight_stream", gs) for gs, gsym in gain_sym_map.items())
        params = [
            ("const int8_t* __restrict__ A", "A", "ptr"), ("const float* __restrict__ SA", "SA", "ptr"),
            *aux_params, *w_params,
            (f"{o_ty}* __restrict__ O", "O", "ptr"), ("int32_t M", "M", "i32"), ("int32_t N", "N", "i32"), ("int32_t K", "K", "i32"),
            *([("int32_t split_k", "split_k", "i32")] if eff_sk > 1 else []), *dyadic_params, *ep_params,
        ]
        mr_loop_lines: list[str] = [f"    int32_t s_acc[RA][RW][{tm}][{tn}][4];"]
        acc_dst = "s_acc"
        for si, (sk0, skl, smr, wsym, swsym, _ws, _sws, s_gs) in enumerate(eff_mr_strata):
            s_ba, s_bw = max(1, int(smr.base_a)), max(2, int(smr.base_w))
            s_kw = smr.radix_spec.proven_k_window()
            s_spk, klen_e = max(1, s_kw // eff_bk), ("k_lo" if skl is None else str(skl))
            if s_kw < eff_bk:
                mma_k = 32
                s_fek = max(1, s_kw // mma_k)
                s_mma: list[str] = []
                flush = _emit_mr_radix_flush("            ", ra=ra, rw=rw, tm=tm, tn=tn,
                                            ba_s=s_ba, bw_s=s_bw, dst_acc=acc_dst)
                for kk_i in range(k_per_stage):
                    if s_kw < mma_k:
                        # A fragment mask zero-pads each proven subwindow to the native MMA K.
                        for span in sm120_fragment_windows(mma_k, s_kw):
                            s_mma.extend(["            {", *_emit_mma_inner_loop(
                                tm=tm, tn=tn, k_per_stage=1, row_v4=row_v4, swz_fn="tc_mr_swz",
                                mma_fn="mma_s8_m16n8k32", is_s8=True, kk_expr=str(kk_i),
                                indent="                ", acc_sym="i_acc", s8_k_span=span,
                            ), "            }", *flush])
                    else:
                        s_mma.extend(["            {", *_emit_mma_inner_loop(
                            tm=tm, tn=tn, k_per_stage=1, row_v4=row_v4, swz_fn="tc_mr_swz",
                            mma_fn="mma_s8_m16n8k32", is_s8=True, kk_expr=str(kk_i),
                            indent="                ", acc_sym="i_acc",
                        ), "            }"])
                        if (kk_i + 1) % s_fek == 0 or kk_i + 1 == k_per_stage:
                            s_mma.extend(flush)
            else:
                mma_all = _emit_mma_inner_loop(tm=tm, tn=tn, k_per_stage=k_per_stage, row_v4=row_v4, swz_fn="tc_mr_swz", mma_fn="mma_s8_m16n8k32", is_s8=True, indent="            ", acc_sym="i_acc")
                flush_l = _emit_mr_radix_flush("            " if s_spk == 1 else "                ", ra=ra, rw=rw, tm=tm, tn=tn, ba_s=s_ba, bw_s=s_bw, dst_acc=acc_dst)
                s_mma = [*mma_all, *flush_l] if s_spk == 1 else [*mma_all, f"            if (((step + 1) % {s_spk}) == 0 || (step + 1) == n_kt) {{", *flush_l, "            }"]
            s_ld = [
                *_emit_tc_gemm_cp_async_stage(smem_ptr="sA", total_v4=smem_a_v4, row_v4=row_v4, threads=threads, row_base="bm0", row_lim="m_pk_tot", k_off_expr="k_off", k_lim_expr=klen_e, epv=16, elem_bytes=1, g_ptr_expr=f"A + (int64_t)gr * K + {sk0} + gc", fast_flag="fast_a_s", swz_fn="tc_mr_swz", indent="            "),
                *_emit_tc_gemm_cp_async_stage(smem_ptr="sB", total_v4=smem_b_v4, row_v4=row_v4, threads=threads, row_base="bn0", row_lim="n_pk_tot", k_off_expr="k_off", k_lim_expr=klen_e, epv=16, elem_bytes=1, g_ptr_expr=f"{wsym} + (int64_t)gr * {klen_e} + gc", fast_flag="fast_w_s", swz_fn="tc_mr_swz", indent="            "),
                "            cp_async_commit();",
            ]
            kt_s = (
                [f"        const int32_t total_kt_s = ({klen_e} + {eff_bk} - 1) / {eff_bk}, kt_gran_s = {s_spk};",
                 "        const int32_t n_grp_s = (total_kt_s + kt_gran_s - 1) / kt_gran_s, grp_per_s = (n_grp_s + split_k - 1) / split_k;",
                 "        const int32_t kt0 = min(total_kt_s, sp * grp_per_s * kt_gran_s), kt1 = min(total_kt_s, (sp + 1) * grp_per_s * kt_gran_s), n_kt = kt1 - kt0;"]
                if eff_sk > 1 else
                [f"        const int32_t kt0 = 0, n_kt = ({klen_e} + {eff_bk} - 1) / {eff_bk};"]
            )
            pipe_s = _emit_stratum_pipeline(stages=eff_stages, split_k=eff_sk, sk_tot_expr="", stg_v4=stg_v4, sa_v4=smem_a_v4, sb_v4=smem_b_v4, bm=eff_bm, kps=k_per_stage, k_off_expr=f"k_tile * {eff_bk}", ld_body=s_ld, mma_lines=s_mma, kt_setup_lines=kt_s, post_sync=True)
            g_mul = f" * {gain_sym_map[s_gs]}[0]" if s_gs else ""
            s_bias_term = (f" + ({'((sp == 0) ? ' if eff_sk > 1 else ''}((rm < M && cn < N) ? (SA[M + rm] * {swsym}[N + cn]{g_mul}) : 0.0f){' : 0.0f)' if eff_sk > 1 else ''})" if bool(smr.unsigned_intra_block) else "")
            scale_op = f"f_acc[u][v][mi][ni][e] += sm120_i32_to_f32_no_i2f(s_acc[u][v][mi][ni][e]) * sa_v * ((cn < N) ? {swsym}[cn] : 0.0f){g_mul}{s_bias_term};" if multi_mr else f"f_acc[u][v][mi][ni][e] = sm120_i32_to_f32_no_i2f(s_acc[u][v][mi][ni][e]) * sa_v * ((cn < N) ? {swsym}[cn] : 0.0f){g_mul}{s_bias_term};"
            mr_loop_lines.extend([
                f"    {{ // MR stratum {si}: k0={sk0}, k_len={klen_e}, ba={s_ba}, bw={s_bw}, kw={s_kw}",
                f"        #pragma unroll\n        for (int mi = 0; mi < {tm}; ++mi) for (int ni = 0; ni < {tn}; ++ni) for (int e = 0; e < 4; ++e) {{ i_acc[mi][ni][e] = 0; for (int u = 0; u < RA; ++u) for (int v = 0; v < RW; ++v) s_acc[u][v][mi][ni][e] = 0; }}",
                f"        const bool fast_a_s = ((K & 15) == 0) && (({sk0} & 15) == 0) && ((reinterpret_cast<uintptr_t>(A) & 15ULL) == 0ULL);",
                f"        const bool fast_w_s = (({klen_e} & 15) == 0) && ((reinterpret_cast<uintptr_t>({wsym}) & 15ULL) == 0ULL);",
                *pipe_s,
                f"        #pragma unroll\n        for (int mi = 0; mi < {tm}; ++mi) for (int ni = 0; ni < {tn}; ++ni) {{",
                f"            const int32_t mp0 = bm0 + wm_id * {tm * 16} + mi * 16 + g_r, np0 = bn0 + wn_id * {tn * 8} + ni * 8 + g_c;",
                "            const int32_t mr_e[4] = { mp0, mp0, mp0 + 8, mp0 + 8 }, nc_e[4] = { np0, np0 + 1, np0, np0 + 1 };",
                "            #pragma unroll\n            for (int e = 0; e < 4; ++e) for (int u = 0; u < RA; ++u) { int32_t rm = mr_e[e] * RA + u; float sa_v = (rm < M) ? SA[rm] : 0.0f;",
                f"                for (int v = 0; v < RW; ++v) {{ int32_t cn = nc_e[e] * RW + v; {scale_op} }} }}",
                "        }",
                "    }",
            ])
        aux_tc_lines: list[str] = []
        if all_aux:
            aux_tc_lines.extend(["    if (sp == 0) {", "        cp_async_wait<0>(); __syncthreads();", *(["        const bool fast_ahi = ((K & 7) == 0) && ((reinterpret_cast<uintptr_t>(A_hi) & 15ULL) == 0ULL);"] if has_aux_bf16 else [])])
            for ai, (ak0, akl, akind, asym, _apfx) in enumerate(all_aux):
                if akind == "bf16":
                    bf16_mma = _emit_mma_inner_loop(tm=tm, tn=tn, k_per_stage=2, row_v4=4, swz_fn="tc_mr_hi_swz", mma_fn="mma_bf16_m16n8k16", indent="                        ", sa_sym="sA_aux", sb_sym="sB_aux", acc_sym="f_acc[u][v]")
                    aux_tc_lines.extend([
                        f"        {{ // Aux BF16 stratum {ai}: k0={ak0}, kl={akl}",
                        f"            u128_t* sA_aux = smem, *sB_aux = smem + {eff_bm * 4}; const bool fast_w_aux = (({akl} & 7) == 0) && ((reinterpret_cast<uintptr_t>({asym}) & 15ULL) == 0ULL);",
                        f"            for (int32_t kh0 = 0; kh0 < {akl}; kh0 += 32) {{",
                        "                #pragma unroll\n                for (int u = 0; u < RA; ++u) {",
                        f"                    #pragma unroll\n                    for (int idx = tid; idx < {eff_bm * 4}; idx += {threads}) {{ const int r = idx >> 2, c16 = idx & 3, gr = (bm0 + r) * RA + u, gc = {ak0} + kh0 + (c16 << 3); u128_t* dst_p = sA_aux + r * 4 + tc_mr_hi_swz(r, c16); if (fast_ahi && gr < M && gc + 7 < {ak0 + akl}) cp_async_16B(dst_p, A_hi + static_cast<int64_t>(gr) * K + gc); else cp_async_16B_zfill_u32(cvta_shared_u32(dst_p), A_hi + static_cast<int64_t>(gr) * K + gc, (gr < M && gc < {ak0 + akl}) ? min(16, ({ak0 + akl} - gc) * 2) : 0); }}",
                        "                    #pragma unroll\n                    for (int v = 0; v < RW; ++v) {",
                        f"                        #pragma unroll\n                        for (int idx = tid; idx < {eff_bn * 4}; idx += {threads}) {{ const int r = idx >> 2, c16 = idx & 3, gr = (bn0 + r) * RW + v, gc = kh0 + (c16 << 3); u128_t* dst_p = sB_aux + r * 4 + tc_mr_hi_swz(r, c16); if (fast_w_aux && gr < N && gc + 7 < {akl}) cp_async_16B(dst_p, {asym} + static_cast<int64_t>(gr) * {akl} + gc); else cp_async_16B_zfill_u32(cvta_shared_u32(dst_p), {asym} + static_cast<int64_t>(gr) * {akl} + gc, (gr < N && gc < {akl}) ? min(16, ({akl} - gc) * 2) : 0); }}",
                        "                        cp_async_commit(); cp_async_wait<0>(); __syncthreads();", *bf16_mma, "                        __syncthreads();",
                        "                    }", "                }", "            }", "        }",
                    ])
                else:
                    nv4_mma = _emit_mma_inner_loop(tm=tm, tn=tn, k_per_stage=1, row_v4=2, swz_fn="tc_mr_nv4_swz", mma_fn="mma_nvfp4_e2m1_m16n8k64", is_nvfp4_sf=True, indent="                        ", sa_sym="sA_aux", sb_sym="sB_aux", ssfa_sym="sSFA_aux", ssfb_sym="sSFB_aux", acc_sym="nv_acc")
                    def _emit_nv4_st(step_e: str, stg_e: str, ind: str) -> list[str]:
                        return [
                            f"{ind}{{ const int32_t kh0 = ({step_e}) << 6; u128_t* sA_st = smem + ({stg_e}) * {nv4_stg_v4}, *sB_st = sA_st + {eff_bm * 2}; uint32_t* sSFA_st = reinterpret_cast<uint32_t*>(sB_st + {eff_bn * 2}), *sSFB_st = sSFA_st + {eff_bm};",
                            f"{ind}    for (int idx = tid; idx < {eff_bm * 2}; idx += {threads}) {{ const int r = idx >> 1, c16 = idx & 1, gr = (bm0 + r) * RA + u, gc = {ak0} + kh0 + (c16 << 5); u128_t* dst_p = sA_st + r * 2 + tc_mr_nv4_swz(r, c16); cp_async_16B_zfill_u32(cvta_shared_u32(dst_p), A_nv4_data + static_cast<int64_t>(gr) * k_nv4_bytes + (gc >> 1), (gr < M && gc < {ak0 + akl}) ? min(16, ({ak0 + akl} - gc) >> 1) : 0); }}",
                            f"{ind}    for (int idx = tid; idx < {eff_bn * 2}; idx += {threads}) {{ const int r = idx >> 1, c16 = idx & 1, gr = (bn0 + r) * RW + v, gc = kh0 + (c16 << 5); u128_t* dst_p = sB_st + r * 2 + tc_mr_nv4_swz(r, c16); cp_async_16B_zfill_u32(cvta_shared_u32(dst_p), {asym}_data + static_cast<int64_t>(gr) * {akl // 2} + (gc >> 1), (gr < N && gc < {akl}) ? min(16, ({akl} - gc) >> 1) : 0); }}",
                            f"{ind}    for (int r = tid; r < {eff_bm}; r += {threads}) sSFA_st[r] = load_sf4_u32(A_nv4_scale, (bm0 + r) * RA + u, M, k_nv4_sf, ({ak0} + kh0) >> 4, {(ak0 + akl) >> 4});",
                            f"{ind}    for (int r = tid; r < {eff_bn}; r += {threads}) sSFB_st[r] = load_sf4_u32({asym}_scale, (bn0 + r) * RW + v, N, {akl // 16}, kh0 >> 4, {akl // 16});",
                            f"{ind}    cp_async_commit(); }}",
                        ]
                    aux_tc_lines.extend([
                        f"        {{ // Pipelined 2-stage Aux NVFP4 stratum {ai}: k0={ak0}, kl={akl}",
                        f"            const float gs_aux = {asym}_gscale[0]; const int32_t k_nv4_bytes = K >> 1, k_nv4_sf = K >> 4, n_ksteps = ({akl} + 63) >> 6;",
                        "            if (gs_aux != 0.0f && n_ksteps > 0) {",
                        "                #pragma unroll\n                for (int u = 0; u < RA; ++u) for (int v = 0; v < RW; ++v) {",
                        f"                    float nv_acc[{tm}][{tn}][4];\n                    #pragma unroll\n                    for (int mi = 0; mi < {tm}; ++mi) for (int ni = 0; ni < {tn}; ++ni) for (int e = 0; e < 4; ++e) nv_acc[mi][ni][e] = 0.0f;",
                        *_emit_nv4_st("0", "0", "                    "),
                        "                    for (int32_t stp = 0; stp < n_ksteps; ++stp) {",
                        "                        if (stp + 1 < n_ksteps) {", *_emit_nv4_st("stp + 1", "(stp + 1) & 1", "                            "), "                        }",
                        "                        if (stp + 1 < n_ksteps) cp_async_wait<1>(); else cp_async_wait<0>(); __syncthreads();",
                        f"                        u128_t* sA_aux = smem + (stp & 1) * {nv4_stg_v4}, *sB_aux = sA_aux + {eff_bm * 2}; uint32_t* sSFA_aux = reinterpret_cast<uint32_t*>(sB_aux + {eff_bn * 2}), *sSFB_aux = sSFA_aux + {eff_bm};",
                        *nv4_mma, "                        __syncthreads();",
                        "                    }",
                        f"                    #pragma unroll\n                    for (int mi = 0; mi < {tm}; ++mi) for (int ni = 0; ni < {tn}; ++ni) for (int e = 0; e < 4; ++e) f_acc[u][v][mi][ni][e] = fmaf(nv_acc[mi][ni][e], gs_aux, f_acc[u][v][mi][ni][e]);",
                        "                }", "            }", "        }",
                    ])
            aux_tc_lines.append("    }")
        mr_out_hdr: list[str] = []
        if eff_out_i8:
            mr_tail_off = emit_tail_scale_offset_c_expr("(static_cast<int64_t>(M) * static_cast<int64_t>(N))", elem_bytes=1)
            mr_out_hdr = [
                "    const float o_blk_sc = sm120_dyadic_inv_scale_f32(dyadic_m, dyadic_shift);",
                *([] if output_page is not None else [f"    float* o_scales = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(O) + ({mr_tail_off}));"]),
            ]
            if output_page is not None:
                mr_store_inner = [
                    f"            for (int v = 0; v < RW; ++v) {{ int32_t cn = nc_e[e] * RW + v; if (cn >= N) continue; const int64_t o_idx = static_cast<int64_t>(rm) * N + cn; float val = f_acc[u][v][mi][ni][e]; {'val = tc_apply_ep(val, cn, o_idx' + ep_call + ');' if ep_fn else ''} const uint32_t h0 = sm120_sr_hash_u32(prng_seed, static_cast<uint32_t>(o_idx)), h1 = sm120_sr_hash_u32(prng_seed, static_cast<uint32_t>(o_idx) + 1U); const int8_t qv = sm120_dyadic_sr_i32_to_i8(sm120_f32_to_fixed_i32(val, 16), dyadic_m, dyadic_shift + 16, h0, h1);",
                    *_emit_codec_page_i8_store_stmt("o_idx", "qv", "o_blk_sc", output_page, indent="                "),
                    "            } }",
                ]
            else:
                mr_store_inner = [
                    f"            for (int v = 0; v < RW; ++v) {{ int32_t cn = nc_e[e] * RW + v; if (cn >= N) continue; const int64_t o_idx = static_cast<int64_t>(rm) * N + cn; float val = f_acc[u][v][mi][ni][e]; {'val = tc_apply_ep(val, cn, o_idx' + ep_call + ');' if ep_fn else ''} const uint32_t h0 = sm120_sr_hash_u32(prng_seed, static_cast<uint32_t>(o_idx)), h1 = sm120_sr_hash_u32(prng_seed, static_cast<uint32_t>(o_idx) + 1U); O[o_idx] = sm120_dyadic_sr_i32_to_i8(sm120_f32_to_fixed_i32(val, 16), dyadic_m, dyadic_shift + 16, h0, h1); if ((o_idx & 63LL) == 0LL) o_scales[o_idx >> 6] = o_blk_sc; }} }}",
                ]
        else:
            mr_store_inner = [
                f"            for (int v = 0; v < RW; ++v) {{ int32_t cn = nc_e[e] * RW + v; if (cn >= N) continue; const int64_t o_idx = static_cast<int64_t>(rm) * N + cn; float val = f_acc[u][v][mi][ni][e]; {'val = tc_apply_ep(val, cn, o_idx' + ep_call + ');' if ep_fn else ''} O[o_base + o_idx] = {'f32_to_bf16_rn(val)' if eff_out_bf16 else 'val'}; }} }}",
            ]
        mr_trav = _resolve_sm120_cta_traversal(prog, bm=eff_bm * ra, bn=eff_bn * rw, elem_bytes_a=1.0, elem_bytes_b=1.0)
        body = [
            f"    constexpr int RA = {ra}, RW = {rw}, K_HI = {eff_khi}; extern __shared__ u128_t smem[];",
            "    const int32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3, g_r = gid, g_c = tid4 << 1;",
            f"    const int32_t m_pk_tot = (M + RA - 1) / RA, n_pk_tot = (N + RW - 1) / RW, k_lo = max(0, K - K_HI); (void)k_lo;",
            f"    const int32_t wm_id = wid / {wn}, wn_id = wid % {wn}, g_m = (m_pk_tot + {eff_bm} - 1) / {eff_bm}, g_n = (n_pk_tot + {eff_bn} - 1) / {eff_bn};",
            *mr_trav.emit_cuda_invert_sigma(bm=eff_bm, bn=eff_bn),
            "    (void)sigma_q_grp;",
            f"    const int32_t sp = {'blockIdx.z' if eff_sk > 1 else '0'}; (void)sp; const int64_t o_base = {'static_cast<int64_t>(sp) * static_cast<int64_t>(M) * static_cast<int64_t>(N)' if eff_sk > 1 else '0LL'};",
            f"    int32_t i_acc[{tm}][{tn}][4]; float f_acc[RA][RW][{tm}][{tn}][4];",
            f"    #pragma unroll\n    for (int mi = 0; mi < {tm}; ++mi) for (int ni = 0; ni < {tn}; ++ni) for (int e = 0; e < 4; ++e) {{ i_acc[mi][ni][e] = 0; for (int u = 0; u < RA; ++u) for (int v = 0; v < RW; ++v) f_acc[u][v][mi][ni][e] = 0.0f; }}",
            *mr_loop_lines, *aux_tc_lines, *mr_out_hdr,
            f"    #pragma unroll\n    for (int mi = 0; mi < {tm}; ++mi) for (int ni = 0; ni < {tn}; ++ni) {{",
            f"        const int32_t mp0 = bm0 + wm_id * {tm * 16} + mi * 16 + g_r, np0 = bn0 + wn_id * {tn * 8} + ni * 8 + g_c;",
            "        const int32_t mr_e[4] = { mp0, mp0, mp0 + 8, mp0 + 8 }, nc_e[4] = { np0, np0 + 1, np0, np0 + 1 };",
            "        #pragma unroll\n        for (int e = 0; e < 4; ++e) for (int u = 0; u < RA; ++u) { int32_t rm = mr_e[e] * RA + u; if (rm >= M) continue;",
            *mr_store_inner,
            "    }",
        ]
        lgrid = (((((int(prog.n) + rw - 1) // rw) + eff_bn - 1) // eff_bn), (((int(prog.m) + ra - 1) // ra) + eff_bm - 1) // eff_bm, eff_sk) if prog is not None else None
        o_bind_mr = ("O", "scratch_out", "splitk_partial") if eff_sk > 1 else ("O", "out_edge", "0")
        ep_ptr_binds = tuple((pn, "ep_in", str(i)) for i, (_, pn, ct) in enumerate(ep_params) if ct == "ptr")
        w_pnames_mr = tuple(p[1] for p in (*aux_params, *w_params) if p[1] not in ("A_hi", "A_nv4_data", "A_nv4_scale"))
        return _emit_tc_kernel(
            kname=kname, helpers=[TC_NVRTC_PRELUDE, swz_fn_src, *([hi_swz_src] if hi_swz_src else []), *([nv4_swz_src, _NVFP4_MMA_HELPER] if has_aux_nv4 else []), _S8_MMA_HELPER, *ep_fn],
            params=params, body_stmts=body, program_kind="tc_gemm_splitk_s1" if eff_sk > 1 else "tc_mixed_radix_s8_gemm", monoid_kind=MonoidKind.SUM,
            tile_config=(("bm", eff_bm), ("bn", eff_bn), ("bk", eff_bk), ("stages", eff_stages), ("split_k", eff_sk), ("row_pack", ra), ("col_pack", rw), ("base_a", ba), ("base_w", bw), ("k_window", kw), *([("mr_strata", len(eff_mr_strata))] if multi_mr else []), *([("aux_strata", len(aux_strata))] if aux_strata else []), *([("k_hi", eff_khi)] if eff_khi > 0 else [])),
            epilogue_ops=eff_eps, threads=threads, smem_bytes=staging.sram_bytes(),
            features=["cp.async.s8_pipelined", "ldmatrix.m8n8.x4", swz_tag, "mma.sync.m16n8k32.s8", "centered_radix_extract", f"mixed_radix_{ra}x{rw}", f"base_a={ba}", f"base_w={bw}", f"k_window={kw}", *([f"mr_strata={len(eff_mr_strata)}"] if multi_mr else []), *([f"aux_strata={len(aux_strata)}"] if aux_strata else []), *(["mma.sync.m16n8k16.bf16"] if has_aux_bf16 else []), *(["mma.sync.m16n8k64.nvfp4", "cp.async.nvfp4_2stage"] if has_aux_nv4 else []), *ep_feats],
            stage_role=StageRole.TC_SPLITK_S1 if eff_sk > 1 else StageRole.TC_MIXED_RADIX_S8_GEMM, output_param_names=("O",), weight_param_names=w_pnames_mr,
            launch_bounds=threads, launch_grid=lgrid,
            ptr_bindings=(("A", "in_edge", "0"), ("SA", "act_sideband", StreamRole.ROW_SCALE), *aux_binds, *w_binds, o_bind_mr, *ep_ptr_binds),
        )

    # Mode C: Multi-stratum K-axis BlockSplitSum (NVFP4 + INT8 + BF16 + CodecMicroIR)
    if prog is not None and tspec is not None and (len(tspec.strata) > 1 or not tspec.products):
        final_gain_param = f"w_{tspec.final_gain_path}" if tspec.products and tspec.final_gain_path else None
        eff_act = _resolve_act_codomain(prog, act_codomain)
        smem_a_bf16_v4, smem_b_bf16_v4 = eff_bm * 8, eff_bn * 8
        swz_bf16_src, swz_tag = emit_smem_swizzle_fn("tc_swz", _build_smem_layout(max(eff_bm, eff_bn), 128, 1, **swz_kw))
        swz_i8_src = emit_smem_swizzle_fn("tc_swz_i8", _build_smem_layout(max(eff_bm, eff_bn), 64, 1, **swz_kw))[0]
        swz_f4_128_src = emit_smem_swizzle_fn("tc_swz_f4_128", _build_smem_layout(max(eff_bm, eff_bn), 64, 1, **swz_kw))[0]
        swz_f4_64_src = emit_smem_swizzle_fn("tc_swz_f4_64", _build_smem_layout(max(eff_bm, eff_bn), 32, 1, **swz_kw))[0]
        kname = sanitize_ident(kernel_name or f"sm120_tc_bs_{prog.name}_{eff_bm}x{eff_bn}_s{eff_stages}{'_sk' + str(eff_sk) if eff_sk > 1 else ''}")
        meta_strata: list[dict[str, Any]] = []
        has_nvfp4 = has_bf16_mma = has_s8_mma = False
        helpers: list[str] = [TC_NVRTC_PRELUDE, swz_bf16_src]
        params = (
            [("const uint16_t* __restrict__ A", "A", "ptr"), ("const uint8_t* __restrict__ A_nvfp4", "A_nvfp4", "ptr")] if eff_act == ExecCodomain.MIXED_BF16_NVFP4
            else ([("const uint8_t* __restrict__ A", "A", "ptr")] if eff_act == ExecCodomain.FP4 else [("const uint16_t* __restrict__ A", "A", "ptr")])
        )
        if eff_act in (ExecCodomain.FP8, ExecCodomain.I8, ExecCodomain.F32):
            src_ty = {ExecCodomain.FP8: "uint8_t", ExecCodomain.I8: ("uint8_t" if input_page_a is not None else "int8_t"), ExecCodomain.F32: "float"}[eff_act]
            params = [(f"const {src_ty}* __restrict__ A", "A", "ptr")]
            if eff_act == ExecCodomain.I8 and input_page_a is None:
                params.append(("const float* __restrict__ A_sc", "A_sc", "ptr"))
        weight_start = len(params)
        stream_paths: dict[str, str] = {}
        lut_budget_total, lut_total = int(eff_plan.lut_sram_bytes), 0
        lut_decls: list[str] = []
        lut_preload: list[str] = []
        c_pipe_bytes = staging.pipeline_bytes
        c_scratch_bytes = staging.scratch_bytes
        for si, st in enumerate(tspec.strata):
            if st.stratum_kind == StratumKind.ZERO:
                continue
            k0, kl, s_micro = int(st.k_start), int(st.k_len), st.micro
            pfx = st.stream_prefix
            stream_paths.update((pfx + key, st.stream_path + key) for key in ("data", "scale", "gscale"))
            s_bk = staging.strata[si].depth
            s_stage_v4 = staging.strata[si].stage_bytes // 16
            if staging.strata[si].operand == ExecCodomain.FP4:
                has_nvfp4 = True
                s_rv4, s_kps = s_bk // 32, s_bk // 64
                s_sm_a, s_sm_b = eff_bm * s_rv4, eff_bn * s_rv4
                params.extend([(f"const uint8_t* __restrict__ {pfx}data", f"{pfx}data", "ptr"), (f"const uint8_t* __restrict__ {pfx}scale", f"{pfx}scale", "ptr"), (f"const float* __restrict__ {pfx}gscale", f"{pfx}gscale", "ptr")])
                meta_strata.append({"si": si, "kind": "nvfp4", "k0": k0, "kl": kl, "pfx": pfx, "bk": s_bk, "rv4": s_rv4, "kps": s_kps, "sm_a": s_sm_a, "sm_b": s_sm_b, "stage_v4": s_stage_v4})
            elif st.is_pure_bf16:
                if eff_act == ExecCodomain.FP4:
                    has_nvfp4 = True
                    s_bk_n = 64
                    s_rv4, s_kps = s_bk_n // 32, s_bk_n // 64
                    s_sm_a, s_sm_b = eff_bm * s_rv4, eff_bn * s_rv4
                    st_b, sc_b, _ = sm120_stage_bytes(eff_bm, eff_bn, s_bk_n, ExecCodomain.FP4)
                    c_pipe_bytes = max(c_pipe_bytes, st_b * eff_stages)
                    c_scratch_bytes = max(c_scratch_bytes, sc_b)
                    params.append((f"const uint16_t* __restrict__ {pfx}data", f"{pfx}data", "ptr"))
                    meta_strata.append({"si": si, "kind": "bf16_to_nvfp4", "k0": k0, "kl": kl, "pfx": pfx, "bk": s_bk_n, "rv4": s_rv4, "kps": s_kps, "sm_a": s_sm_a, "sm_b": s_sm_b, "stage_v4": st_b // 16})
                elif eff_act in (ExecCodomain.I8, ExecCodomain.FP8):
                    raise NotImplementedError(f"TODO: SM 120 Mode C bf16_direct tail stratum with act={eff_act!r} forbids f32_to_bf16_rn bounce")
                else:
                    has_bf16_mma = True
                    params.append((f"const uint16_t* __restrict__ {pfx}data", f"{pfx}data", "ptr"))
                    meta_strata.append({"si": si, "kind": "bf16_direct", "k0": k0, "kl": kl, "pfx": pfx, "stage_v4": s_stage_v4})
            else:
                s_i8_ok = _codec_micro_supports_i8(s_micro, st)
                s_has_blk_sc = _codec_micro_has_blk_scale(s_micro)
                s_lowbit_nv4 = _codec_is_flat_lowbit_for_nvfp4(s_micro, st)
                s_blk_loader = _extract_i8_blk_scale_loader(s_micro, pfx, str(kl // 64)) if s_has_blk_sc else None
                use_s_nv4 = s_i8_ok and (
                    eff_act in (ExecCodomain.FP4, ExecCodomain.MIXED_BF16_NVFP4)
                    or eff_plan.exec_codomain == ExecCodomain.FP4
                    or (s_lowbit_nv4 and eff_act == ExecCodomain.I8 and s_has_blk_sc)
                    or (s_lowbit_nv4 and eff_act == ExecCodomain.BF16 and eff_plan.exec_codomain not in (ExecCodomain.BF16, ExecCodomain.FP8))
                )
                use_s_i8 = (not use_s_nv4) and s_i8_ok and (eff_act == ExecCodomain.I8) and ((not s_has_blk_sc) or (s_blk_loader is not None))
                if eff_act in (ExecCodomain.I8, ExecCodomain.FP8, ExecCodomain.FP4) and not (use_s_i8 or use_s_nv4):
                    raise NotImplementedError(f"TODO: SM 120 Mode C codec stratum {si} with act={eff_act!r} requires I8/NVFP4 decoder (no f32_to_bf16_rn fallback)")
                s_dec_fn = sanitize_ident(f"{kname}_dec_s{si}")
                raw_sp = sm120_raw_payload(s_micro)
                use_raw = raw_sp is not None
                raw_v4 = (int(raw_sp.block_bytes) // 16) if raw_sp is not None else 0
                raw_bb = int(raw_sp.block_bytes) if raw_sp is not None else 0
                l_var = f"s_lut_s{si}"
                l_lines, ptr_ov, l_sm, _ = plan_sm120_cta_lut_preload(s_micro, pfx, smem_base_expr=l_var, threads=threads, lut_budget_bytes=max(0, lut_budget_total - lut_total))
                if l_sm:
                    lut_decls.append(f"    u128_t* {l_var} = s_lut_root + {lut_total // 16};"); lut_preload.extend(l_lines); lut_total += l_sm
                if use_raw and raw_sp is not None:
                    ptr_ov = {**ptr_ov, raw_sp.name: f"reinterpret_cast<const {_RAW_CTY_MAP.get(raw_sp.dtype, 'uint8_t')}*>(sB_raw + r * {raw_v4})"}
                if use_s_i8:
                    has_s8_mma = True
                    s_bk_i8 = 64
                    st_b, sc_b, _ = sm120_stage_bytes(eff_bm, eff_bn, s_bk_i8, ExecCodomain.I8, raw_bb)
                    c_pipe_bytes = max(c_pipe_bytes, st_b * eff_stages)
                    c_scratch_bytes = max(c_scratch_bytes, sc_b)
                    helpers.append(_emit_codec_cuda_for_codomain(s_micro, s_dec_fn, codomain=ExecCodomain.I8))
                    w_p, w_call = cuda_codec_params_and_call_args(s_micro, pfx, f"(int64_t)n_row * {kl // s_bk_i8} + k_tile", "k_tile", row_idx_expr="n_row", ptr_overrides=ptr_ov, stream_paths=stream_paths, stream_path=st.stream_path)
                    params.extend(w_p)
                    s_rs_sps = [sp for sp in s_micro.inputs if (not sp.is_scalar) and sp.role == StreamRole.ROW_SCALE]
                    s_gs_sps = [sp for sp in s_micro.inputs if (not sp.is_scalar) and sp.role == StreamRole.GLOBAL_SCALE]
                    s_rs_sym = f"{pfx}{s_rs_sps[0].name}" if s_rs_sps else ""
                    s_gs_sym = f"{pfx}{s_gs_sps[0].name}" if s_gs_sps else ""
                    s_braw_v4 = (eff_bn * raw_v4) if use_raw else (eff_bn * 4)
                    meta_strata.append({"si": si, "kind": "codec_i8", "k0": k0, "kl": kl, "pfx": pfx, "bk": s_bk_i8, "s_dec_fn": s_dec_fn, "b_dec": ", ".join(w_call), "use_raw": use_raw, "raw_sp": raw_sp, "raw_v4": raw_v4, "s_braw_v4": s_braw_v4, "stage_v4": st_b // 16, "blk_loader": s_blk_loader, "rscale_sym": s_rs_sym, "gscale_sym": s_gs_sym})
                elif use_s_nv4:
                    has_nvfp4 = True
                    s_bk_n = 64
                    st_b, sc_b, _ = sm120_stage_bytes(eff_bm, eff_bn, s_bk_n, ExecCodomain.FP4, raw_bb)
                    c_pipe_bytes = max(c_pipe_bytes, st_b * eff_stages)
                    c_scratch_bytes = max(c_scratch_bytes, sc_b)
                    helpers.append(_emit_codec_cuda_for_codomain(s_micro, s_dec_fn, codomain=ExecCodomain.I8))
                    w_p, w_call = cuda_codec_params_and_call_args(s_micro, pfx, f"(int64_t)n_row * {kl // s_bk_n} + k_tile", "k_tile", row_idx_expr="n_row", ptr_overrides=ptr_ov, stream_paths=stream_paths, stream_path=st.stream_path)
                    params.extend(w_p)
                    nv_sc_e, nv_sc_k = _extract_nvfp4_blk_scale_info(s_micro, pfx, "k_tile", str(kl // s_bk_n), "")
                    s_braw_v4 = (eff_bn * raw_v4) if use_raw else (eff_bn * 2)
                    meta_strata.append({"si": si, "kind": "codec_nvfp4", "k0": k0, "kl": kl, "pfx": pfx, "bk": s_bk_n, "s_dec_fn": s_dec_fn, "b_dec": ", ".join(w_call), "use_raw": use_raw, "raw_sp": raw_sp, "raw_v4": raw_v4, "s_braw_v4": s_braw_v4, "stage_v4": st_b // 16, "nv_sc_e": nv_sc_e, "nv_sc_k": nv_sc_k})
                else:
                    has_bf16_mma = True
                    helpers.append(_emit_codec_cuda_for_codomain(s_micro, s_dec_fn, codomain=ExecCodomain.F32))
                    w_p, w_call = cuda_codec_params_and_call_args(s_micro, pfx, f"(int64_t)n_row * {kl // s_bk} + k_tile", "k_tile", row_idx_expr="n_row", ptr_overrides=ptr_ov, stream_paths=stream_paths, stream_path=st.stream_path)
                    params.extend(w_p)
                    s_braw_v4 = (eff_bn * raw_v4) if use_raw else smem_b_bf16_v4
                    meta_strata.append({"si": si, "kind": "codec_bf16", "k0": k0, "kl": kl, "pfx": pfx, "s_dec_fn": s_dec_fn, "b_dec": ", ".join(w_call), "use_raw": use_raw, "raw_sp": raw_sp, "raw_v4": raw_v4, "s_braw_v4": s_braw_v4, "stage_v4": s_stage_v4})
        if final_gain_param:
            stream_paths[final_gain_param] = tspec.final_gain_path
            params.append((f"const float* __restrict__ {final_gain_param}", final_gain_param, "ptr"))
        if has_nvfp4:
            helpers.extend([swz_f4_128_src, swz_f4_64_src, _NVFP4_MMA_HELPER])
        if has_s8_mma:
            helpers.extend([swz_i8_src, _S8_MMA_HELPER])
        all_i8_strata = bool(meta_strata) and all(
            m["kind"] == "codec_i8" and m.get("blk_loader") is None and not m.get("rscale_sym") and not m.get("gscale_sym")
            for m in meta_strata
        )
        nv_strata = [m for m in meta_strata if m["kind"] == "nvfp4"]
        a_nv_ptr = "A_nvfp4" if eff_act == ExecCodomain.MIXED_BF16_NVFP4 else "A"
        stratum_blocks: list[str] = ["    float acc_gs = 1.0f;"] if nv_strata else []
        for oi, ms in enumerate(nv_strata + [m for m in meta_strata if m["kind"] != "nvfp4"]):
            si, kind, k0, kl, pfx = ms["si"], ms["kind"], ms["k0"], ms["kl"], ms["pfx"]
            if kind == "nvfp4":
                s_bk, s_rv4, s_kps, s_sm_a, s_sm_b = ms["bk"], ms["rv4"], ms["kps"], ms["sm_a"], ms["sm_b"]
                swz_fn, is_first_nv, is_last_nv = f"tc_swz_f4_{s_bk}", (oi == 0), (oi == len(nv_strata) - 1)
                mma_f4 = _emit_mma_inner_loop(tm=tm, tn=tn, k_per_stage=s_kps, row_v4=s_rv4, swz_fn=swz_fn,
                                              mma_fn="mma_nvfp4_e2m1_m16n8k64", is_nvfp4_sf=True, indent="            ")
                gs_pre = [f"        acc_gs = {pfx}gscale[0];"] if is_first_nv else [
                    f"        const float cur_gs_{si} = {pfx}gscale[0];",
                    f"        if (cur_gs_{si} != 0.0f) {{ const float gs_ratio_{si} = acc_gs / cur_gs_{si};\n            #pragma unroll\n            for (int mi = 0; mi < {tm}; ++mi) for (int ni = 0; ni < {tn}; ++ni) for (int c = 0; c < 4; ++c) acc[mi][ni][c] *= gs_ratio_{si}; acc_gs = cur_gs_{si}; }}",
                ]
                ld_a_nv = (
                    _emit_tc_i8_to_nvfp4_a_stage(total_v4=s_sm_a, row_v4=s_rv4, threads=threads, k_per_stage=s_kps, swz_fn=swz_fn, indent="            ")
                    if eff_act == ExecCodomain.I8
                    else _emit_tc_nvfp4_a_stage(prequant_a=(eff_act in (ExecCodomain.FP4, ExecCodomain.MIXED_BF16_NVFP4)), a_nv_sym=a_nv_ptr, smem_a_v4=s_sm_a, row_v4=s_rv4, bm=eff_bm, threads=threads, k_per_stage=s_kps, swz_fn=swz_fn, indent="            ")
                )
                ld_b_nv = [
                    *_emit_tc_gemm_cp_async_stage(smem_ptr="sB", total_v4=s_sm_b, row_v4=s_rv4, threads=threads, row_base="bn0", row_lim="N", k_off_expr=f"k_tile * {s_bk}", k_lim_expr=str(kl), epv=32, elem_bytes=1, g_ptr_expr=f"{pfx}data + (int64_t)gr * {kl // 2} + (gc >> 1)", fast_flag=None, swz_fn=swz_fn, is_nvfp4=True, zero_only_fallback=True, zfill_ptr=f"{pfx}data", indent="            "),
                    *_emit_tc_gemm_nvfp4_sf_stage(dst_sf="sSFB", src_sf_expr=f"{pfx}scale", rows=eff_bn, threads=threads, row_base="bn0", row_lim="N", sf_cols_expr=str(kl // 16), sf_c0_expr=f"(k_tile * {s_bk}) >> 4", k_per_stage=s_kps, indent="            "),
                ]
                gs_post = [f"        #pragma unroll\n        for (int mi = 0; mi < {tm}; ++mi) for (int ni = 0; ni < {tn}; ++ni) for (int c = 0; c < 4; ++c) acc[mi][ni][c] *= acc_gs;"] if is_last_nv else []
                pipe = _emit_stratum_pipeline(stages=eff_stages, split_k=eff_sk, sk_tot_expr=str((kl + s_bk - 1) // s_bk), stg_v4=ms["stage_v4"], sa_v4=s_sm_a, sb_v4=s_sm_b, bm=eff_bm, kps=s_kps, k_off_expr=f"{k0} + k_tile * {s_bk}", ld_body=[*ld_a_nv, *ld_b_nv, "            cp_async_commit();"], mma_lines=mma_f4, is_nvfp4_sf=True)
                stratum_blocks.append("\n".join([f"    {{ // Stratum {si} (NVFP4 BK={s_bk})", *gs_pre, *([f"        if ({pfx}gscale[0] != 0.0f) {{"] if not is_first_nv else []), *pipe, *(["        }"] if not is_first_nv else []), *gs_post, "    }"]))
                continue
            if kind == "bf16_to_nvfp4":
                s_bk, s_rv4, s_kps, s_sm_a, s_sm_b = ms["bk"], ms["rv4"], ms["kps"], ms["sm_a"], ms["sm_b"]
                mma_f4 = _emit_mma_inner_loop(tm=tm, tn=tn, k_per_stage=s_kps, row_v4=s_rv4, swz_fn="tc_swz_f4_64", mma_fn="mma_nvfp4_e2m1_m16n8k64", is_nvfp4_sf=True, indent="            ")
                ld_a_nv = _emit_tc_nvfp4_a_stage(prequant_a=True, a_nv_sym=a_nv_ptr, smem_a_v4=s_sm_a, row_v4=s_rv4, bm=eff_bm, threads=threads, k_per_stage=s_kps, swz_fn="tc_swz_f4_64", indent="            ")
                ld_b_nv = _emit_tc_bf16_to_nvfp4_b_stage(total_v4=s_sm_b, row_v4=s_rv4, threads=threads, k_per_stage=s_kps, swz_fn="tc_swz_f4_64", b_ptr_expr=f"{pfx}data", b_sr_expr=str(kl), k_off_expr=f"k_tile * {s_bk}", k_lim_expr=str(kl), indent="            ")
                pipe = _emit_stratum_pipeline(stages=eff_stages, split_k=eff_sk, sk_tot_expr=str((kl + s_bk - 1) // s_bk), stg_v4=ms["stage_v4"], sa_v4=s_sm_a, sb_v4=s_sm_b, bm=eff_bm, kps=s_kps, k_off_expr=f"{k0} + k_tile * {s_bk}", ld_body=[*ld_a_nv, *ld_b_nv, "            cp_async_commit();"], mma_lines=mma_f4, is_nvfp4_sf=True)
                stratum_blocks.append("\n".join([f"    {{ // Stratum {si} (BF16->NVFP4 masked tail)", *pipe, "    }"]))
                continue
            if kind == "codec_nvfp4":
                s_bk, s_rv4, s_kps = ms["bk"], 2, 1
                s_sm_a = eff_bm * s_rv4
                nkb = kl // s_bk
                use_raw, raw_sp, raw_v4, s_braw_v4 = ms["use_raw"], ms["raw_sp"], ms["raw_v4"], ms["s_braw_v4"]
                mma_f4 = _emit_mma_inner_loop(tm=tm, tn=tn, k_per_stage=s_kps, row_v4=s_rv4, swz_fn="tc_swz_f4_64", mma_fn="mma_nvfp4_e2m1_m16n8k64", is_nvfp4_sf=True, indent="            ")
                ld_a_nv = (
                    _emit_tc_i8_to_nvfp4_a_stage(total_v4=s_sm_a, row_v4=s_rv4, threads=threads, k_per_stage=s_kps, swz_fn="tc_swz_f4_64", indent="            ")
                    if eff_act == ExecCodomain.I8
                    else _emit_tc_nvfp4_a_stage(prequant_a=(eff_act in (ExecCodomain.FP4, ExecCodomain.MIXED_BF16_NVFP4)), a_nv_sym=a_nv_ptr, smem_a_v4=s_sm_a, row_v4=s_rv4, bm=eff_bm, threads=threads, k_per_stage=s_kps, swz_fn="tc_swz_f4_64", indent="            ")
                )
                ld_raw = _emit_tc_raw_b_cp_async(smem_braw_v4=s_braw_v4, raw_v4=raw_v4, threads=threads, raw_ptr=f"{pfx}{raw_sp.name}", nkb_expr=str(nkb), block_bytes=int(raw_sp.block_bytes), zfill_ptr=f"{pfx}{raw_sp.name}") if (use_raw and raw_sp is not None) else []
                unpack = _emit_tc_codec_b_unpack(bn=eff_bn, total_warps=total_warps, dec_fn=ms["s_dec_fn"], call_args=ms["b_dec"], row_v4=s_rv4, swz_fn="tc_swz_f4_64", target_nvfp4=True, k_per_stage=s_kps, nvfp4_scale_expr=ms["nv_sc_e"], nvfp4_scale_kind=ms["nv_sc_k"])
                pipe = _emit_stratum_pipeline(stages=eff_stages, split_k=eff_sk, sk_tot_expr=str(nkb), stg_v4=ms["stage_v4"], sa_v4=s_sm_a, sb_v4=s_braw_v4, bm=eff_bm, kps=s_kps, k_off_expr=f"{k0} + k_tile * {s_bk}", ld_body=[*ld_a_nv, *ld_raw, "            cp_async_commit();"] if use_raw else [*ld_a_nv, "            cp_async_commit();", *unpack], mma_lines=mma_f4, is_nvfp4_sf=True, use_raw_b=use_raw, post_wait_unpack=unpack if use_raw else None)
                stratum_blocks.append("\n".join([f"    {{ // Stratum {si} (Codec->NVFP4 PRMT)", *pipe, "    }"]))
                continue
            if kind == "codec_i8":
                s_bk, s_rv4, s_kps = ms["bk"], 4, 2
                s_sm_a = eff_bm * s_rv4
                nkb = kl // s_bk
                use_raw, raw_sp, raw_v4, s_braw_v4 = ms["use_raw"], ms["raw_sp"], ms["raw_v4"], ms["s_braw_v4"]
                s_blk_loader = ms.get("blk_loader")
                s_rs_sym, s_gs_sym = ms.get("rscale_sym", ""), ms.get("gscale_sym", "")
                s_gs_mul = f" * {s_gs_sym}[0]" if s_gs_sym else ""
                if s_blk_loader is not None:
                    mma_s8 = _emit_s8_blk64_scaled_mma_lines(
                        tm=tm, tn=tn, bk_sub=1, row_v4=s_rv4, swz_fn="tc_swz_i8",
                        blk_sc_loader=s_blk_loader, nkb_expr=str(nkb), k_tile_expr="(kt0 + step)",
                        extra_col_mul=s_rs_sym, extra_scalar_mul=s_gs_mul, indent="            ",
                    )
                    i8_pre, i8_post = [], []
                else:
                    acc_sym_i8 = "acc" if all_i8_strata else "i_acc_s"
                    mma_s8 = _emit_mma_inner_loop(tm=tm, tn=tn, k_per_stage=s_kps, row_v4=s_rv4, swz_fn="tc_swz_i8", mma_fn="mma_s8_m16n8k32", is_s8=True, indent="            ", acc_sym=acc_sym_i8)
                    i8_pre = [] if all_i8_strata else [f"        int32_t i_acc_s[{tm}][{tn}][4];\n        #pragma unroll\n        for (int mi = 0; mi < {tm}; ++mi) for (int ni = 0; ni < {tn}; ++ni) i_acc_s[mi][ni][0] = i_acc_s[mi][ni][1] = i_acc_s[mi][ni][2] = i_acc_s[mi][ni][3] = 0;"]
                    if all_i8_strata:
                        i8_post = []
                    elif s_rs_sym or s_gs_sym:
                        c0_m = f"((_c0 < N) ? {s_rs_sym}[_c0] : 0.0f)" if s_rs_sym else "1.0f"
                        c1_m = f"((_c1 < N) ? {s_rs_sym}[_c1] : 0.0f)" if s_rs_sym else "1.0f"
                        i8_post = [
                            "        const int32_t _p_col_off = (lane & 3) << 1;",
                            f"        #pragma unroll\n        for (int ni = 0; ni < {tn}; ++ni) {{ const int32_t _c0 = bn0 + wn_id * {tn * 8} + ni * 8 + _p_col_off, _c1 = _c0 + 1; const float _ms0 = {c0_m}{s_gs_mul}, _ms1 = {c1_m}{s_gs_mul};",
                            f"            #pragma unroll\n            for (int mi = 0; mi < {tm}; ++mi) {{ acc[mi][ni][0] = fmaf(sm120_i32_to_f32_no_i2f(i_acc_s[mi][ni][0]), _ms0, acc[mi][ni][0]); acc[mi][ni][1] = fmaf(sm120_i32_to_f32_no_i2f(i_acc_s[mi][ni][1]), _ms1, acc[mi][ni][1]); acc[mi][ni][2] = fmaf(sm120_i32_to_f32_no_i2f(i_acc_s[mi][ni][2]), _ms0, acc[mi][ni][2]); acc[mi][ni][3] = fmaf(sm120_i32_to_f32_no_i2f(i_acc_s[mi][ni][3]), _ms1, acc[mi][ni][3]); }} }}",
                        ]
                    else:
                        i8_post = [f"        #pragma unroll\n        for (int mi = 0; mi < {tm}; ++mi) for (int ni = 0; ni < {tn}; ++ni) for (int c = 0; c < 4; ++c) acc[mi][ni][c] += sm120_i32_to_f32_no_i2f(i_acc_s[mi][ni][c]);"]
                ld_a_i8 = _emit_tc_i8_masked_stage(symbol="A", dst="sA", rows=eff_bm, bk=s_bk, threads=threads, row_base="bm0", row_lim="M", k_off_expr="k_off", k_lim_expr="K", row_stride="K", col_stride="1", swz_fn="tc_swz_i8", input_page=input_page_a, indent="            ")
                ld_raw = _emit_tc_raw_b_cp_async(smem_braw_v4=s_braw_v4, raw_v4=raw_v4, threads=threads, raw_ptr=f"{pfx}{raw_sp.name}", nkb_expr=str(nkb), block_bytes=int(raw_sp.block_bytes), zfill_ptr=f"{pfx}{raw_sp.name}") if (use_raw and raw_sp is not None) else []
                unpack = _emit_tc_codec_b_unpack(bn=eff_bn, total_warps=total_warps, dec_fn=ms["s_dec_fn"], call_args=ms["b_dec"], row_v4=s_rv4, swz_fn="tc_swz_i8", target_i8=True)
                pipe = _emit_stratum_pipeline(stages=eff_stages, split_k=eff_sk, sk_tot_expr=str(nkb), stg_v4=ms["stage_v4"], sa_v4=s_sm_a, sb_v4=s_braw_v4, bm=eff_bm, kps=s_kps, k_off_expr=f"{k0} + k_tile * {s_bk}", ld_body=[*ld_a_i8, *ld_raw, "            cp_async_commit();"] if use_raw else [*ld_a_i8, "            cp_async_commit();", *unpack], mma_lines=mma_s8, use_raw_b=use_raw, post_wait_unpack=unpack if use_raw else None)
                stratum_blocks.append("\n".join([f"    {{ // Stratum {si} (Codec INT8 mma_s8)", *i8_pre, *pipe, *i8_post, "    }"]))
                continue
            s_bk = staging.strata[si].depth
            s_kps, s_rv4 = s_bk // 16, s_bk // 8
            mma_bf16_lines = _emit_mma_inner_loop(tm=tm, tn=tn, k_per_stage=s_kps, row_v4=s_rv4,
                                                  swz_fn="tc_swz", mma_fn="mma_bf16_m16n8k16", indent="            ")
            nkb, s_stage_v4 = kl // s_bk, ms["stage_v4"]
            ld_a_bf16 = (
                _emit_tc_bf16_stage(symbol="A", rows=eff_bm, bk=s_bk, threads=threads, row_stride="K", col_stride="1", src=eff_act)
                if eff_act == ExecCodomain.F32
                else _emit_tc_gemm_cp_async_stage(smem_ptr="sA", total_v4=smem_a_bf16_v4, row_v4=s_rv4, threads=threads, row_base="bm0", row_lim="M", k_off_expr="k_off", k_lim_expr="K", epv=8, elem_bytes=2, g_ptr_expr="A + a_batch + (int64_t)gr * K + gc", fast_flag="fast_a", swz_fn="tc_swz", indent="            ")
            )
            if kind == "bf16_direct":
                ld_b = _emit_tc_gemm_cp_async_stage(smem_ptr="sB", total_v4=smem_b_bf16_v4, row_v4=s_rv4, threads=threads, row_base="bn0", row_lim="N", k_off_expr=f"k_tile * {s_bk}", k_lim_expr=str(kl), epv=8, elem_bytes=2, g_ptr_expr=f"{pfx}data + (int64_t)gr * {kl} + gc", fast_flag=None, swz_fn="tc_swz", zero_only_fallback=True, zfill_ptr=f"{pfx}data", indent="            ")
                pipe = _emit_stratum_pipeline(stages=eff_stages, split_k=eff_sk, sk_tot_expr=str(nkb), stg_v4=s_stage_v4, sa_v4=smem_a_bf16_v4, sb_v4=smem_b_bf16_v4, bm=eff_bm, kps=s_kps, k_off_expr=f"{k0} + k_tile * {s_bk}", ld_body=[*ld_a_bf16, *ld_b, "            cp_async_commit();"], mma_lines=mma_bf16_lines)
            else:
                use_raw, raw_sp, raw_v4, s_braw_v4 = ms["use_raw"], ms["raw_sp"], ms["raw_v4"], ms["s_braw_v4"]
                ld_raw = _emit_tc_raw_b_cp_async(smem_braw_v4=s_braw_v4, raw_v4=raw_v4, threads=threads, raw_ptr=f"{pfx}{raw_sp.name}", nkb_expr=str(nkb), block_bytes=int(raw_sp.block_bytes), zfill_ptr=f"{pfx}{raw_sp.name}") if (use_raw and raw_sp is not None) else []
                unpack = _emit_tc_codec_b_unpack(bn=eff_bn, total_warps=total_warps, dec_fn=ms["s_dec_fn"], call_args=ms["b_dec"], row_v4=s_rv4, swz_fn="tc_swz")
                pipe = _emit_stratum_pipeline(stages=eff_stages, split_k=eff_sk, sk_tot_expr=str(nkb), stg_v4=s_stage_v4, sa_v4=smem_a_bf16_v4, sb_v4=s_braw_v4, bm=eff_bm, kps=s_kps, k_off_expr=f"{k0} + k_tile * {s_bk}", ld_body=[*ld_a_bf16, *ld_raw, "            cp_async_commit();"] if use_raw else [*ld_a_bf16, "            cp_async_commit();", *unpack], mma_lines=mma_bf16_lines, use_raw_b=use_raw, post_wait_unpack=unpack if use_raw else None)
            stratum_blocks.append("\n".join([f"    {{ // Stratum {si}", *pipe, "    }"]))
        o_ty = ("uint8_t" if output_page is not None else "int8_t") if eff_out_i8 else ("uint16_t" if eff_out_bf16 else "float")
        w_pnames = tuple(pn for _, pn, ct in params[weight_start:] if ct == "ptr")
        params.extend([(f"{o_ty}* __restrict__ O", "O", "ptr"), ("int32_t B", "B", "i32"), ("int32_t M", "M", "i32"), ("int32_t N", "N", "i32"), ("int32_t K", "K", "i32"), *([("int32_t split_k", "split_k", "i32")] if eff_sk > 1 else []), *dyadic_params, *ep_params])
        setup_a = (["    const int64_t a_batch = (int64_t)b * M * K; const bool fast_a = ((K & 7) == 0) && ((reinterpret_cast<uintptr_t>(A + a_batch) & 15ULL) == 0ULL);"] if eff_act in (ExecCodomain.BF16, ExecCodomain.MIXED_BF16_NVFP4) else []) + (_emit_tc_nvfp4_a_tail_setup(a_nv_ptr) if eff_act in (ExecCodomain.FP4, ExecCodomain.MIXED_BF16_NVFP4) else [])
        if eff_act in (ExecCodomain.FP8, ExecCodomain.I8, ExecCodomain.F32):
            setup_a = ["    const int64_t a_batch = (int64_t)b * M * K;"]
        if not meta_strata:
            setup_a = []
        c_sram_base = max(c_pipe_bytes + c_scratch_bytes, staging.tail_bytes)
        smem_decls = ([f"    u128_t* sB_scratch = smem + {c_pipe_bytes // 16};"] if c_scratch_bytes else []) + ([f"    u128_t* s_lut_root = smem + {c_sram_base // 16};", *lut_decls] if lut_total else [])
        ms_trav = _resolve_sm120_cta_traversal(prog, bm=eff_bm, bn=eff_bn, elem_bytes_a=1.0 if eff_act == ExecCodomain.I8 else 2.0, elem_bytes_b=1.0)
        body = [
            *_emit_tc_gemm_cta_prologue(bm=eff_bm, bn=eff_bn, wn=wn, split_k=eff_sk, smem_decls=smem_decls, cta_trav=ms_trav), "    (void)sigma_q_grp;", *setup_a, *lut_preload,
            *_emit_tc_gemm_acc_zero(tm, tn, is_i32=all_i8_strata), *stratum_blocks,
            *_emit_tc_gemm_epilogue_store(tm=tm, tn=tn, eff_out_bf16=eff_out_bf16, eff_eps=eff_eps, ep_call=ep_call, split_k=eff_sk, scale_mul=f" * {final_gain_param}[0]" if final_gain_param else "", row_scale_sym=("A_sc" if (eff_act == ExecCodomain.I8 and input_page_a is None and not eff_out_i8) else ""), out_codomain=eff_out_cd, acc_is_i32=all_i8_strata, output_page=output_page),
        ]
        c_pbinds: tuple[tuple[str, str, str], ...] = ()
        if eff_sk > 1 or eff_act == ExecCodomain.I8 or eff_out_i8:
            ep_set_c = {pn for _, pn, ct in ep_params if ct == "ptr"}
            c_pb_l: list[tuple[str, str, str]] = []
            in_i_c, ep_i_c = 0, 0
            for _, pn, ct in params:
                if ct != "ptr":
                    continue
                if pn == "O":
                    c_pb_l.append((pn, "scratch_out", "splitk_partial") if eff_sk > 1 else (pn, "out_edge", "0"))
                elif pn == "A_sc":
                    c_pb_l.append((pn, "act_sideband", StreamRole.ROW_SCALE))
                elif pn in ep_set_c:
                    c_pb_l.append((pn, "ep_in", str(ep_i_c)))
                    ep_i_c += 1
                elif pn in stream_paths:
                    c_pb_l.append((pn, "weight_stream", stream_paths[pn]))
                    in_i_c = max(in_i_c, 2)
                else:
                    c_pb_l.append((pn, "in_edge", str(in_i_c)))
                    in_i_c += 1
            c_pbinds = tuple(c_pb_l)
        return _emit_tc_kernel(
            kname=kname, helpers=[*helpers, *ep_fn], params=params, body_stmts=body,
            program_kind="tc_gemm_splitk_s1" if eff_sk > 1 else "tc_gemm", monoid_kind=MonoidKind.SUM,
            tile_config=(("bm", eff_bm), ("bn", eff_bn), ("bk", eff_bk), ("stages", eff_stages), ("split_k", eff_sk), ("trans_a", False), ("trans_b", True), ("out_codomain", eff_out_cd.value)),
            epilogue_ops=eff_eps, threads=threads, smem_bytes=max(c_pipe_bytes + c_scratch_bytes + lut_total, staging.tail_bytes),
            features=(*(["mma:mma_nvfp4_e2m1_m16n8k64"] if has_nvfp4 else []), *(["mma:mma_s8_m16n8k32"] if has_s8_mma else []), *(["mma:mma_bf16_m16n8k16"] if has_bf16_mma else []), *(["dyadic_sr_i8_epilogue"] if eff_out_i8 else []), f"block_split_strata={len(tspec.strata)}", f"act:{eff_act}", f"tile={eff_bm}x{eff_bn}", f"stages={eff_stages}", swz_tag, *ep_feats),
            stage_role=StageRole.TC_SPLITK_S1 if eff_sk > 1 else StageRole.TC_GEMM, output_param_names=("O",), weight_param_names=w_pnames, launch_bounds=threads, ptr_bindings=c_pbinds,
        )

    # Mode D: Single-stratum contraction (BF16 / FP8 / MXFP8 / NVFP4 / INT8 / CodecMicroIR)
    st0 = tspec.strata[0] if (tspec is not None and tspec.strata) else None
    is_direct_w_bf16 = bool(tspec is not None and tspec.is_direct_bf16)
    direct_w_f32 = bool(tspec is not None and tspec.is_direct_f32)
    weight_micro = None if is_direct_w_bf16 or direct_w_f32 else (st0.micro if st0 is not None else None)
    sp_nvfp4 = st0.sparse_nvfp4 if st0 is not None else None
    eff_nvfp4 = bool(is_nvfp4) or (eff_wc is None and not is_fp8 and prog is not None and len(prog.inputs) >= 2 and prog.inputs[0].domain.is_uniform and prog.inputs[1].domain.is_uniform and prog.inputs[0].primary_atom == TensorAtom.NVFP4_E2M1 and prog.inputs[1].primary_atom == TensorAtom.NVFP4_E2M1)
    trans_a, trans_b = _resolve_trans(prog)
    eff_act = ExecCodomain.FP4 if eff_nvfp4 else (ExecCodomain.FP8 if is_fp8 else _resolve_act_codomain(prog, act_codomain))
    is_w_nvfp4 = bool(st0 is not None and (st0.is_pure_nvfp4 or sp_nvfp4 is not None))
    is_w_mxfp8 = bool(st0 is not None and st0.is_pure_fp8 and not is_w_nvfp4)
    w_i8_ok = _codec_micro_supports_i8(weight_micro, st0)
    w_has_blk_sc = _codec_micro_has_blk_scale(weight_micro)
    w_lowbit_nv4 = _codec_is_flat_lowbit_for_nvfp4(weight_micro, st0)
    w_blk_loader = _extract_i8_blk_scale_loader(weight_micro, "w_", "num_k_blks") if w_has_blk_sc else None
    use_w4a4_nvfp4_tc = weight_micro is not None and eff_act in (ExecCodomain.BF16, ExecCodomain.FP4, ExecCodomain.MIXED_BF16_NVFP4, ExecCodomain.I8) and not trans_a and eff_bk in (64, 128) and is_w_nvfp4
    use_w8a8_mxfp8_tc = weight_micro is not None and eff_act in (ExecCodomain.BF16, ExecCodomain.FP8) and not trans_a and eff_bk in (64, 128) and is_w_mxfp8 and not use_w4a4_nvfp4_tc
    use_codec_nvfp4_tc = (
        weight_micro is not None and not is_w_nvfp4 and not is_w_mxfp8 and not trans_a
        and eff_bk in (64, 128) and w_i8_ok
        and (
            eff_plan.exec_codomain == ExecCodomain.FP4
            or eff_act in (ExecCodomain.FP4, ExecCodomain.MIXED_BF16_NVFP4)
            or (w_lowbit_nv4 and eff_act == ExecCodomain.I8 and w_has_blk_sc and w_blk_loader is None)
            or (w_lowbit_nv4 and eff_act == ExecCodomain.BF16 and eff_plan.exec_codomain not in (ExecCodomain.BF16, ExecCodomain.FP8))
        )
    )
    use_codec_i8_tc = (
        weight_micro is not None and not is_w_nvfp4 and not is_w_mxfp8 and not use_codec_nvfp4_tc and not trans_a
        and eff_bk >= 64 and (eff_bk % 64) == 0 and w_i8_ok
        and eff_act == ExecCodomain.I8
        and ((not w_has_blk_sc) or (w_blk_loader is not None))
    )
    use_codec_mxfp8_tc = weight_micro is not None and not is_w_nvfp4 and not is_w_mxfp8 and not use_codec_i8_tc and not use_codec_nvfp4_tc and eff_plan.exec_codomain == ExecCodomain.FP8 and eff_act in (ExecCodomain.BF16, ExecCodomain.FP8) and not trans_a and eff_bk in (64, 128)
    use_any_mxfp8_mma = use_w8a8_mxfp8_tc or use_codec_mxfp8_tc
    if is_w_mxfp8 and not use_w8a8_mxfp8_tc:
        raise ValueError(f"SM120 OCP MXFP8 weight requires native mma_mxf8_e4m3_m16n8k32 (eff_act={eff_act!r}, trans_a={trans_a}, bk={eff_bk}); BF16 software-unpack fallback is forbidden")
    use_w4a4_prequant_a = (use_w4a4_nvfp4_tc or use_codec_nvfp4_tc) and eff_act in (ExecCodomain.FP4, ExecCodomain.MIXED_BF16_NVFP4)
    use_w8a8_prequant_a = use_any_mxfp8_mma and eff_act == ExecCodomain.FP8
    use_nvfp4_mma = eff_nvfp4 or use_w4a4_nvfp4_tc or use_codec_nvfp4_tc
    use_s8_mma = use_codec_i8_tc
    use_block_sf_mma = use_nvfp4_mma or use_any_mxfp8_mma
    raw_b_spec = sm120_raw_payload(weight_micro) if (weight_micro is not None and not use_w4a4_nvfp4_tc and not use_w8a8_mxfp8_tc) else None
    stage_raw_b, raw_b_v4 = (raw_b_spec is not None), (((int(raw_b_spec.block_bytes) + 15) // 16) if raw_b_spec is not None else 0)
    elem_bytes = 1 if (is_fp8 or use_any_mxfp8_mma or use_s8_mma) else 2
    mma_k = 64 if use_nvfp4_mma else (32 if (is_fp8 or use_any_mxfp8_mma or use_s8_mma) else 16)
    mma_fn = "mma_nvfp4_e2m1_m16n8k64" if use_nvfp4_mma else ("mma_s8_m16n8k32" if use_s8_mma else ("mma_mxf8_e4m3_m16n8k32" if use_any_mxfp8_mma else ("mma_fp8_e4m3_m16n8k32" if is_fp8 else "mma_bf16_m16n8k16")))
    row_bytes = (eff_bk // 2) if use_nvfp4_mma else (eff_bk * elem_bytes)
    row_v4 = row_bytes // 16
    swz_fn_src, swz_tag = emit_smem_swizzle_fn("tc_swz", _build_smem_layout(max(eff_bm, eff_bn), row_bytes, 1, **swz_kw))
    helpers = [TC_NVRTC_PRELUDE, swz_fn_src, *([_NVFP4_MMA_HELPER] if use_nvfp4_mma else []), *([_MXFP8_MMA_HELPER] if use_any_mxfp8_mma else []), *([_S8_MMA_HELPER] if use_s8_mma else [])]
    w_dec_fn = ""
    wc_core_d = weight_codec.unwrap_transforms().core if isinstance(weight_codec, CodecExpr) else None
    mr_dense_cp = max(1, int(wc_core_d.col_pack)) if (isinstance(wc_core_d, MixedRadixPack) and not wc_core_d.carry_free_mma) else 1
    if mr_dense_cp > 1:
        stage_raw_b = False
    if weight_micro is not None and not use_w4a4_nvfp4_tc and not use_w8a8_mxfp8_tc:
        w_dec_fn = sanitize_ident(f"{kernel_name or 'tc'}_dec_w")
        dec_cod = ExecCodomain.I8 if (use_codec_i8_tc or use_codec_nvfp4_tc) else ExecCodomain.F32
        helpers.append(_emit_codec_cuda_for_codomain(weight_micro, w_dec_fn, codomain=dec_cod, row_var="row_idx" if mr_dense_cp > 1 else None))
    a_ty = "uint8_t" if (is_fp8 or eff_nvfp4 or (use_w4a4_prequant_a and eff_act == ExecCodomain.FP4) or eff_act == ExecCodomain.FP8 or (eff_act == ExecCodomain.I8 and input_page_a is not None)) else ("int8_t" if eff_act == ExecCodomain.I8 else "uint16_t")
    o_ty = ("uint8_t" if output_page is not None else "int8_t") if eff_out_i8 else ("uint16_t" if eff_out_bf16 else "float")
    if eff_act == ExecCodomain.F32:
        a_ty = "float"
    need_act_scale = (not is_fp8) and (not eff_nvfp4) and (not use_any_mxfp8_mma) and (input_page_a is None) and (eff_act in (ExecCodomain.I8, ExecCodomain.FP8))
    params = (
        [("const uint16_t* __restrict__ A", "A", "ptr"), ("const uint8_t* __restrict__ A_nvfp4", "A_nvfp4", "ptr")]
        if ((use_w4a4_nvfp4_tc or use_codec_nvfp4_tc) and eff_act == ExecCodomain.MIXED_BF16_NVFP4)
        else [(f"const {a_ty}* __restrict__ A", "A", "ptr"), *([("const float* __restrict__ A_sc", "A_sc", "ptr")] if need_act_scale else [])]
    )
    lut_lines: list[str] = []
    lut_smem = 0
    lut_feats: list[str] = []
    weight_start = len(params)
    stream_paths = {}
    b_dec_args, uniform_sc_expr, nvfp4_sc_expr, nvfp4_sc_kind = "", "", "", "none"
    codec_row_scale_sym, codec_gscale_sym = "", ""
    if use_w4a4_nvfp4_tc:
        path = "bulk_" if sp_nvfp4 is not None else ""
        w_pfx = f"w_{path}"
        stream_paths.update((w_pfx + key, path + key) for key in ("data", "scale", "gscale"))
        if sp_nvfp4 is not None:
            stream_paths.update(w_sp_idx="sp_idx", w_sp_val="sp_val")
        params.extend([(f"const uint8_t* __restrict__ {w_pfx}data", f"{w_pfx}data", "ptr"), (f"const uint8_t* __restrict__ {w_pfx}scale", f"{w_pfx}scale", "ptr"), (f"const float* __restrict__ {w_pfx}gscale", f"{w_pfx}gscale", "ptr")])
        if sp_nvfp4 is not None:
            params.extend([("const uint8_t* __restrict__ w_sp_idx", "w_sp_idx", "ptr"), (f"const { {'bf16': 'uint16_t', 'fp8': 'uint8_t', 'f32': 'float'}[sp_nvfp4[1]] }* __restrict__ w_sp_val", "w_sp_val", "ptr")])
    elif use_w8a8_mxfp8_tc:
        stream_paths.update(w_data="data", w_scale="scale")
        params.extend([("const uint8_t* __restrict__ w_data", "w_data", "ptr"), ("const uint8_t* __restrict__ w_scale", "w_scale", "ptr")])
    elif weight_micro is not None:
        if eff_bk < 64 or (eff_bk % 64) != 0:
            raise ValueError(f"SM120 codec weight_micro requires bk to be a positive multiple of 64, got bk={eff_bk}")
        bk_sub = eff_bk // 64
        lut_lines, ptr_ov, lut_smem, lut_feats = plan_sm120_cta_lut_preload(weight_micro, "w_", smem_base_expr="s_lut_base", threads=threads, lut_budget_bytes=int(eff_plan.lut_sram_bytes))
        if use_codec_nvfp4_tc:
            kb_e = "k_blk" if bk_sub > 1 else "k_tile"
            kg_e = " && k_blk < num_k_blks" if bk_sub > 1 else ""
            nvfp4_sc_expr, nvfp4_sc_kind = _extract_nvfp4_blk_scale_info(weight_micro, "w_", kb_e, "num_k_blks", kg_e)
        if use_codec_i8_tc or use_codec_nvfp4_tc:
            rscale_sps = [sp for sp in weight_micro.inputs if not sp.is_scalar and sp.role == StreamRole.ROW_SCALE]
            gscale_sps = [sp for sp in weight_micro.inputs if not sp.is_scalar and sp.role == StreamRole.GLOBAL_SCALE]
            if rscale_sps:
                codec_row_scale_sym = f"w_{rscale_sps[0].name}"
            if gscale_sps:
                codec_gscale_sym = f"w_{gscale_sps[0].name}"
        if use_codec_mxfp8_tc:
            lut_sp_l = [sp for sp in weight_micro.inputs if not sp.is_scalar and sp.role == StreamRole.LUT and sp.dtype == BufferDtype.F32 and sp.name in ptr_ov and sp.block_bytes > 0]
            sc_sp_l = [sp for sp in weight_micro.inputs if not sp.is_scalar and sp.role == StreamRole.SCALE and sp.dtype in (BufferDtype.F16, BufferDtype.F32) and sp.block_bytes in (2, 4)]
            other_sp_l = [sp for sp in weight_micro.inputs if not sp.is_scalar and sp.role not in (StreamRole.PAYLOAD, StreamRole.LUT, StreamRole.SCALE)]
            if len(lut_sp_l) == 1 and len(sc_sp_l) == 1 and not other_sp_l and all(
                isinstance(op, (LoadBitsOp, ScaleApplyOp)) or
                (isinstance(op, DequantAtomOp) and op.atom_kind is MicroAtom.LUT16
                 and op.lut_buf == lut_sp_l[0].name) for op in weight_micro.ops):
                n_lut_el = max(1, int(lut_sp_l[0].block_bytes) // 4)
                s_lut_sym = ptr_ov[lut_sp_l[0].name]
                lut_lines.append(f"    float _lut_amax = 0.0f; for (int _li = 0; _li < {n_lut_el}; ++_li) _lut_amax = fmaxf(_lut_amax, fabsf({s_lut_sym}[_li])); const float _lut_amax_inv448 = _lut_amax * (1.0f / 448.0f);")
                kb_e = "k_blk" if bk_sub > 1 else "k_tile"
                kg_e = " && k_blk < num_k_blks" if bk_sub > 1 else ""
                sc_p = f"w_{sc_sp_l[0].name}[(int64_t)n_row * num_k_blks + {kb_e}]"
                sc_ld = f"__half2float(*reinterpret_cast<const __half*>(&{sc_p}))" if sc_sp_l[0].dtype == BufferDtype.F16 else f"__ldg(&{sc_p})"
                uniform_sc_expr = f"((n_row < N{kg_e}) ? {sc_ld} : 0.0f)"
        if stage_raw_b and raw_b_spec is not None:
            raw_off = f"(r * {bk_sub} + kb_s) * {raw_b_v4}" if bk_sub > 1 else f"r * {raw_b_v4}"
            ptr_ov = {**ptr_ov, raw_b_spec.name: f"reinterpret_cast<const {_RAW_CTY_MAP.get(raw_b_spec.dtype, 'uint8_t')}*>(sB_raw + {raw_off})"}
        k_blk_expr = "k_blk" if bk_sub > 1 else "k_tile"
        if mr_dense_cp > 1:
            for sp_mr in weight_micro.inputs:
                if sp_mr.role == StreamRole.PAYLOAD and sp_mr.name not in ptr_ov:
                    _ct_mr, eb_mr = cuda_codec_spec_type(sp_mr)
                    epb_mr = max(1, int(sp_mr.block_bytes) // eb_mr)
                    ptr_ov = {**ptr_ov, sp_mr.name: f"w_{sp_mr.name} + ((int64_t)(n_row / {mr_dense_cp}) * num_k_blks + {k_blk_expr}) * {epb_mr}LL"}
        w_p, w_call = cuda_codec_params_and_call_args(weight_micro, "w_", f"(int64_t)n_row * num_k_blks + {k_blk_expr}", k_blk_expr, row_idx_expr="n_row", ptr_overrides=ptr_ov, stream_paths=stream_paths)
        params.extend(w_p); b_dec_args = ", ".join(w_call)
        if mr_dense_cp > 1:
            b_dec_args = f"{b_dec_args}, static_cast<uint32_t>(n_row)" if b_dec_args else "static_cast<uint32_t>(n_row)"
    else:
        if is_direct_w_bf16 or direct_w_f32: stream_paths["w_data"] = "data"
        b_param_nm = "w_data" if is_direct_w_bf16 or direct_w_f32 else "B_mat"
        params.append((f"const {'float' if direct_w_f32 else ('uint8_t' if (is_fp8 or eff_nvfp4) else 'uint16_t')}* __restrict__ {b_param_nm}", b_param_nm, "ptr"))
        if eff_nvfp4:
            params.extend([("const uint8_t* __restrict__ sfA", "sfA", "ptr"), ("const uint8_t* __restrict__ sfB", "sfB", "ptr")])
    w_pnames = tuple(pn for _, pn, ct in params[weight_start:] if ct == "ptr" and pn != "sfA")
    params.extend([
        (f"{o_ty}* __restrict__ O", "O", "ptr"),
        *([("float scale_a", "scale_a", "f32"), ("float scale_b", "scale_b", "f32")] if ((is_fp8 or eff_nvfp4) and scale_mode == ScaleGranularity.PER_TENSOR) else []),
        ("int32_t B", "B", "i32"), ("int32_t M", "M", "i32"), ("int32_t N", "N", "i32"), ("int32_t K", "K", "i32"),
        *([("int32_t split_k", "split_k", "i32")] if eff_sk > 1 else []), *dyadic_params, *ep_params,
    ])
    k_per_stage, smem_a_v4, smem_b_v4 = eff_bk // mma_k, eff_bm * row_v4, eff_bn * row_v4
    bk_sub_eff = max(1, eff_bk // 64) if (weight_micro is not None and not use_w4a4_nvfp4_tc and not use_w8a8_mxfp8_tc) else 1
    smem_braw_v4 = (eff_bn * raw_b_v4 * bk_sub_eff) if stage_raw_b else 0
    if use_codec_i8_tc or use_codec_nvfp4_tc:
        d_raw_bb = int(raw_b_spec.block_bytes) if (stage_raw_b and raw_b_spec is not None) else 0
        d_stg_b, d_scr_b, _ = sm120_stage_bytes(eff_bm, eff_bn, eff_bk, ExecCodomain.FP4 if use_codec_nvfp4_tc else ExecCodomain.I8, d_raw_bb)
        stage_v4 = d_stg_b // 16
        d_pipe_bytes = d_stg_b * eff_stages
        d_scratch_bytes = d_scr_b
        d_sram_base = max(d_pipe_bytes + d_scratch_bytes, staging.tail_bytes)
    else:
        stage_v4 = staging.strata[0].stage_bytes // 16
        d_pipe_bytes = staging.pipeline_bytes
        d_scratch_bytes = staging.scratch_bytes
        d_sram_base = staging.sram_bytes()
    a_lay_custom = _extract_custom_layout_2d(prog.inputs[0].layout, rows=int(prog.m), cols=int(prog.k), is_col_major_default=trans_a) if (prog is not None and prog.inputs) else None
    b_lay_custom = _extract_custom_layout_2d(prog.inputs[1].layout, rows=int(prog.n), cols=int(prog.k), is_col_major_default=(not trans_b)) if (prog is not None and len(prog.inputs) >= 2 and weight_micro is None and not eff_nvfp4 and not use_w4a4_nvfp4_tc and not use_w8a8_mxfp8_tc) else None
    o_lay_custom = _extract_custom_layout_2d(prog.epilogue.out_type.layout, rows=int(prog.m), cols=int(prog.n), is_col_major_default=False) if (prog is not None and prog.epilogue.out_type is not None and eff_sk == 1) else None
    lay_sfx = ""
    lay_feats: list[str] = []
    if a_lay_custom is not None:
        lay_sfx += f"_la_{a_lay_custom[1]}_{a_lay_custom[2]}_{a_lay_custom[3]}"
        lay_feats.append(f"layout_a={a_lay_custom}")
    if b_lay_custom is not None:
        lay_sfx += f"_lb_{b_lay_custom[1]}_{b_lay_custom[2]}_{b_lay_custom[3]}"
        lay_feats.append(f"layout_b={b_lay_custom}")
    if o_lay_custom is not None:
        lay_sfx += f"_lo_{o_lay_custom[1]}_{o_lay_custom[2]}_{o_lay_custom[3]}"
        lay_feats.append(f"layout_o={o_lay_custom}")
    base = prog.name if prog is not None else ("nvfp4_gemm" if use_nvfp4_mma else ("s8_gemm" if use_s8_mma else ("mxfp8_gemm" if use_any_mxfp8_mma else ("fp8_gemm" if is_fp8 else "gemm"))))
    trans_sfx = f"_ta{int(trans_a)}_tb{int(trans_b)}" if (trans_a, trans_b) != (False, True) else ""
    cod_sfx = "_nvfp4" if use_nvfp4_mma else ("_s8" if use_s8_mma else ("_mxfp8" if use_any_mxfp8_mma else ("_fp8" if is_fp8 else "")))
    out_sfx = "_oi8" if eff_out_i8 else ""
    kname = sanitize_ident(kernel_name or f"sm120_tc_{base}_{eff_bm}x{eff_bn}x{eff_bk}_s{eff_stages}{'_sk' + str(eff_sk) if eff_sk > 1 else ''}{cod_sfx}{out_sfx}{trans_sfx}{lay_sfx}")
    epv, (sh, msk, c_ty) = (32 if use_nvfp4_mma else (16 // elem_bytes)), ((4, 15, "int8_t" if use_s8_mma else "uint8_t") if elem_bytes == 1 else (3, 7, "uint16_t"))
    a_sr_e = str(a_lay_custom[1]) if a_lay_custom is not None else "K"
    a_sc_i = int(a_lay_custom[2]) if a_lay_custom is not None else 1
    load_b_raw: list[str] = []
    if use_w4a4_nvfp4_tc:
        path = "bulk_" if sp_nvfp4 is not None else ""
        w_pfx = f"w_{path}"
        stream_paths.update((w_pfx + key, path + key) for key in ("data", "scale", "gscale"))
        if sp_nvfp4 is not None:
            stream_paths.update(w_sp_idx="sp_idx", w_sp_val="sp_val")
        load_a = (
            _emit_tc_i8_to_nvfp4_a_stage(total_v4=smem_a_v4, row_v4=row_v4, threads=threads, k_per_stage=k_per_stage, swz_fn="tc_swz", a_sr_expr=a_sr_e, a_sc=a_sc_i)
            if eff_act == ExecCodomain.I8
            else _emit_tc_nvfp4_a_stage(prequant_a=use_w4a4_prequant_a, a_nv_sym="A_nvfp4" if eff_act == ExecCodomain.MIXED_BF16_NVFP4 else "A", smem_a_v4=smem_a_v4, row_v4=row_v4, bm=eff_bm, threads=threads, k_per_stage=k_per_stage, swz_fn="tc_swz", a_sr_expr=a_sr_e, a_sc=a_sc_i)
        )
        load_b = [
            *_emit_tc_gemm_cp_async_stage(smem_ptr="sB", total_v4=smem_b_v4, row_v4=row_v4, threads=threads, row_base="bn0", row_lim="N", k_off_expr="k_off", k_lim_expr="K", epv=32, elem_bytes=1, g_ptr_expr=f"{w_pfx}data + (int64_t)gr * k_half + (gc >> 1)", fast_flag="fast_b", swz_fn="tc_swz", is_nvfp4=True),
            *_emit_tc_gemm_nvfp4_sf_stage(dst_sf="sSFB", src_sf_expr=f"{w_pfx}scale", rows=eff_bn, threads=threads, row_base="bn0", row_lim="N", sf_cols_expr="sf_cols", sf_c0_expr="k_off >> 4", k_per_stage=k_per_stage),
        ]
    elif use_codec_nvfp4_tc:
        load_a = (
            _emit_tc_i8_to_nvfp4_a_stage(total_v4=smem_a_v4, row_v4=row_v4, threads=threads, k_per_stage=k_per_stage, swz_fn="tc_swz", a_sr_expr=a_sr_e, a_sc=a_sc_i)
            if eff_act == ExecCodomain.I8
            else _emit_tc_nvfp4_a_stage(prequant_a=use_w4a4_prequant_a, a_nv_sym="A_nvfp4" if eff_act == ExecCodomain.MIXED_BF16_NVFP4 else "A", smem_a_v4=smem_a_v4, row_v4=row_v4, bm=eff_bm, threads=threads, k_per_stage=k_per_stage, swz_fn="tc_swz", a_sr_expr=a_sr_e, a_sc=a_sc_i)
        )
    elif use_codec_i8_tc:
        if input_page_a is not None or a_lay_custom is not None:
            load_a = _emit_tc_i8_masked_stage(symbol="A", dst="sA", rows=eff_bm, bk=eff_bk, threads=threads, row_base="bm0", row_lim="M", k_off_expr="k_off", k_lim_expr="K", row_stride=a_sr_e, col_stride=str(a_sc_i), swz_fn="tc_swz", input_page=input_page_a, indent="        ")
        else:
            load_a = _emit_tc_gemm_cp_async_stage(smem_ptr="sA", total_v4=smem_a_v4, row_v4=row_v4, threads=threads, row_base="bm0", row_lim="M", k_off_expr="k_off", k_lim_expr="K", epv=16, elem_bytes=1, g_ptr_expr="A + a_batch + (int64_t)gr * K + gc", fast_flag="fast_a", swz_fn="tc_swz")
    elif use_any_mxfp8_mma:
        load_a = (
            [
                *_emit_tc_gemm_cp_async_stage(smem_ptr="sA", total_v4=smem_a_v4, row_v4=row_v4, threads=threads, row_base="bm0", row_lim="M", k_off_expr="k_off", k_lim_expr="K", epv=16, elem_bytes=1, g_ptr_expr="A + a_batch + (int64_t)gr * K + gc", fast_flag="fast_a", swz_fn="tc_swz"),
                *_emit_tc_gemm_mxfp8_sf_stage(dst_sf="sSFA", src_sf_expr="sfA_tail + a_sf_batch", rows=eff_bm, threads=threads, row_base="bm0", row_lim="M", sf_cols_expr="sf_cols", sf_c0_expr="k_off >> 5", k_per_stage=k_per_stage),
            ]
            if use_w8a8_prequant_a else _emit_tc_gemm_bf16_to_mxfp8_a_stage(bm=eff_bm, row_v4=row_v4, threads=threads, k_per_stage=k_per_stage, swz_fn="tc_swz", a_sr_expr=a_sr_e, a_sc=a_sc_i)
        )
        if use_w8a8_mxfp8_tc:
            load_b = [
                *_emit_tc_gemm_cp_async_stage(smem_ptr="sB", total_v4=smem_b_v4, row_v4=row_v4, threads=threads, row_base="bn0", row_lim="N", k_off_expr="k_off", k_lim_expr="K", epv=16, elem_bytes=1, g_ptr_expr="w_data + (int64_t)gr * K + gc", fast_flag="fast_b", swz_fn="tc_swz"),
                *_emit_tc_gemm_mxfp8_sf_stage(dst_sf="sSFB", src_sf_expr="w_scale", rows=eff_bn, threads=threads, row_base="bn0", row_lim="N", sf_cols_expr="sf_cols", sf_c0_expr="k_off >> 5", k_per_stage=k_per_stage),
            ]
    elif use_nvfp4_mma:
        load_a = [*_emit_tc_gemm_cp_async_stage(smem_ptr="sA", total_v4=smem_a_v4, row_v4=row_v4, threads=threads, row_base="bm0", row_lim="M", k_off_expr="k_off", k_lim_expr="K", epv=32, elem_bytes=1, g_ptr_expr="A + a_batch + (int64_t)gr * k_half + (gc >> 1)", fast_flag="fast_a", swz_fn="tc_swz", is_nvfp4=True), *_emit_tc_gemm_nvfp4_sf_stage(dst_sf="sSFA", src_sf_expr="sfA + a_sf_batch", rows=eff_bm, threads=threads, row_base="bm0", row_lim="M", sf_cols_expr="sf_cols", sf_c0_expr="k_off >> 4", k_per_stage=k_per_stage)]
        load_b = [*_emit_tc_gemm_cp_async_stage(smem_ptr="sB", total_v4=smem_b_v4, row_v4=row_v4, threads=threads, row_base="bn0", row_lim="N", k_off_expr="k_off", k_lim_expr="K", epv=32, elem_bytes=1, g_ptr_expr="B_mat + b_batch + (int64_t)gr * k_half + (gc >> 1)", fast_flag="fast_b", swz_fn="tc_swz", is_nvfp4=True), *_emit_tc_gemm_nvfp4_sf_stage(dst_sf="sSFB", src_sf_expr="sfB + b_sf_batch", rows=eff_bn, threads=threads, row_base="bn0", row_lim="N", sf_cols_expr="sf_cols", sf_c0_expr="k_off >> 4", k_per_stage=k_per_stage)]
    elif eff_act == ExecCodomain.F32:
        a_row, a_col = (a_sr_e, str(a_sc_i)) if a_lay_custom else (("1", "M") if trans_a else ("K", "1"))
        load_a = _emit_tc_bf16_stage(symbol="A", rows=eff_bm, bk=eff_bk, threads=threads, row_stride=a_row, col_stride=a_col, src=eff_act, residual="a_res")
    elif a_lay_custom is not None and (is_fp8 or eff_act == ExecCodomain.BF16):
        _a_sb, a_sr, a_sc, a_off = a_lay_custom
        if a_sc == 1 and (a_sr % epv) == 0 and (a_off % epv) == 0:
            load_a = _emit_tc_gemm_cp_async_stage(smem_ptr="sA", total_v4=smem_a_v4, row_v4=row_v4, threads=threads, row_base="bm0", row_lim="M", k_off_expr="k_off", k_lim_expr="K", epv=epv, elem_bytes=elem_bytes, g_ptr_expr=f"A + a_batch + (int64_t)gr * {a_sr} + gc", fast_flag="fast_a", swz_fn="tc_swz")
        else:
            a_c_term = "gc" if a_sc == 1 else f"(int64_t)gc * {a_sc}"
            load_a = [f"        for (int idx = tid; idx < {eff_bm * eff_bk}; idx += {threads}) {{ int r = idx / {eff_bk}, c = idx % {eff_bk}, gr = bm0 + r, gc = k_off + c; reinterpret_cast<{c_ty}*>(sA + r * {row_v4} + tc_swz(r, c >> {sh}))[c & {msk}] = (gr < M && gc < K) ? A[a_batch + (int64_t)gr * {a_sr} + {a_c_term}] : 0; }}"]
    elif (is_fp8 or eff_act == ExecCodomain.BF16) and not trans_a:
        load_a = _emit_tc_gemm_cp_async_stage(smem_ptr="sA", total_v4=smem_a_v4, row_v4=row_v4, threads=threads, row_base="bm0", row_lim="M", k_off_expr="k_off", k_lim_expr="K", epv=epv, elem_bytes=elem_bytes, g_ptr_expr="A + a_batch + (int64_t)gr * K + gc", fast_flag="fast_a", swz_fn="tc_swz")
    elif trans_a:
        load_a = [f"        for (int idx = tid; idx < {eff_bm * eff_bk}; idx += {threads}) {{ int r = idx / {eff_bk}, c = idx % {eff_bk}, gr = bm0 + r, gc = k_off + c; reinterpret_cast<{c_ty}*>(sA + r * {row_v4} + tc_swz(r, c >> {sh}))[c & {msk}] = (gr < M && gc < K) ? A[a_batch + (int64_t)gc * M + gr] : 0; }}"]
    else:
        raise NotImplementedError(
            f"TODO: SM 120 TC GEMM Mode D forbids f32_to_bf16_rn dequant bounce for act={eff_act!r} (weight_micro={weight_micro is not None}, w_i8_ok={w_i8_ok})"
        )
    if not eff_nvfp4 and not use_w4a4_nvfp4_tc and not use_w8a8_mxfp8_tc:
        if weight_micro is not None:
            if stage_raw_b and raw_b_spec is not None:
                load_b_raw = _emit_tc_raw_b_cp_async(smem_braw_v4=smem_braw_v4, raw_v4=raw_b_v4, threads=threads, raw_ptr=f"w_{raw_b_spec.name}", nkb_expr="num_k_blks", block_bytes=int(raw_b_spec.block_bytes), zfill_ptr="A", bk_sub=bk_sub_eff)
            load_b = _emit_tc_codec_b_unpack(
                bn=eff_bn, total_warps=total_warps, dec_fn=w_dec_fn, call_args=b_dec_args, row_v4=row_v4, swz_fn="tc_swz",
                bk_sub=bk_sub_eff, nkb_expr="num_k_blks", target_mxfp8=use_codec_mxfp8_tc, target_i8=use_codec_i8_tc,
                target_nvfp4=use_codec_nvfp4_tc, k_per_stage=k_per_stage, uniform_scale_expr=uniform_sc_expr,
                nvfp4_scale_expr=nvfp4_sc_expr, nvfp4_scale_kind=nvfp4_sc_kind,
            )
        elif direct_w_f32:
            b_row, b_col = (str(b_lay_custom[1]), str(b_lay_custom[2])) if b_lay_custom else (("K", "1") if trans_b else ("1", "N"))
            load_b = _emit_tc_bf16_stage(symbol="w_data", rows=eff_bn, bk=eff_bk, threads=threads, row_stride=b_row, col_stride=b_col, src=ExecCodomain.F32, residual="w_res")
        elif b_lay_custom is not None:
            _b_sb, b_sr, b_sc, b_off = b_lay_custom
            b_sym = "w_data" if is_direct_w_bf16 else "B_mat"
            if b_sc == 1 and (b_sr % epv) == 0 and (b_off % epv) == 0:
                load_b = _emit_tc_gemm_cp_async_stage(smem_ptr="sB", total_v4=smem_b_v4, row_v4=row_v4, threads=threads, row_base="bn0", row_lim="N", k_off_expr="k_off", k_lim_expr="K", epv=epv, elem_bytes=elem_bytes, g_ptr_expr=f"{b_sym} + b_batch + (int64_t)gr * {b_sr} + gc", fast_flag="fast_b", swz_fn="tc_swz", indent="            ")
            else:
                b_c_term = "gc" if b_sc == 1 else f"(int64_t)gc * {b_sc}"
                load_b = [f"            for (int idx = tid; idx < {eff_bn * eff_bk}; idx += {threads}) {{ int r = idx / {eff_bk}, c = idx % {eff_bk}, gr = bn0 + r, gc = k_off + c; reinterpret_cast<{c_ty}*>(sB + r * {row_v4} + tc_swz(r, c >> {sh}))[c & {msk}] = (gr < N && gc < K) ? {b_sym}[b_batch + (int64_t)gr * {b_sr} + {b_c_term}] : 0; }}"]
        elif trans_b:
            b_sym = "w_data" if is_direct_w_bf16 else "B_mat"
            load_b = _emit_tc_gemm_cp_async_stage(smem_ptr="sB", total_v4=smem_b_v4, row_v4=row_v4, threads=threads, row_base="bn0", row_lim="N", k_off_expr="k_off", k_lim_expr="K", epv=epv, elem_bytes=elem_bytes, g_ptr_expr=f"{b_sym} + b_batch + (int64_t)gr * K + gc", fast_flag="fast_b", swz_fn="tc_swz", indent="            ")
        else:
            b_sym = "w_data" if is_direct_w_bf16 else "B_mat"
            load_b = [f"            for (int idx = tid; idx < {eff_bn * eff_bk}; idx += {threads}) {{ int r = idx / {eff_bk}, c = idx % {eff_bk}, gr = bn0 + r, gc = k_off + c; reinterpret_cast<{c_ty}*>(sB + r * {row_v4} + tc_swz(r, c >> {sh}))[c & {msk}] = (gr < N && gc < K) ? {b_sym}[b_batch + (int64_t)gc * N + gr] : 0; }}"]
    fp8_sc = ("" if sp_nvfp4 is not None else " * w_gscale[0]") if use_w4a4_nvfp4_tc else (
        f" * {codec_gscale_sym}[0]" if ((use_codec_i8_tc or use_codec_nvfp4_tc) and codec_gscale_sym and not eff_out_i8) else
        (" * (scale_a * scale_b)" if ((is_fp8 or eff_nvfp4) and scale_mode == ScaleGranularity.PER_TENSOR) else "")
    )
    d_s8_blk_scaled = bool(use_s8_mma and w_blk_loader is not None)
    d_acc_is_i32 = bool(use_s8_mma and not d_s8_blk_scaled)
    ep_row_sc = "A_sc" if (need_act_scale and (not eff_out_i8 or d_s8_blk_scaled)) else ""
    ep_col_sc = codec_row_scale_sym if ((use_codec_i8_tc or use_codec_nvfp4_tc) and codec_row_scale_sym and (not eff_out_i8 or d_s8_blk_scaled)) else ""
    if d_s8_blk_scaled and w_blk_loader is not None:
        mma_lines = _emit_s8_blk64_scaled_mma_lines(
            tm=tm, tn=tn, bk_sub=bk_sub_eff, row_v4=row_v4, swz_fn="tc_swz",
            blk_sc_loader=w_blk_loader, nkb_expr="num_k_blks", k_tile_expr="(kt0 + step)",
            indent="            ",
        )
    else:
        mma_lines = _emit_mma_inner_loop(tm=tm, tn=tn, k_per_stage=k_per_stage, row_v4=row_v4, swz_fn="tc_swz", mma_fn=mma_fn, is_nvfp4_sf=use_block_sf_mma, is_s8=use_s8_mma, indent="            ")
    sparse_tail_lines: list[str] = []
    if use_w4a4_nvfp4_tc and sp_nvfp4 is not None:
        sp_k, sp_vty_tag = sp_nvfp4
        val_dec = (lambda e: f"bf16_to_f32({e})") if sp_vty_tag == "bf16" else ((lambda e: f"fp8_e4m3_to_f32({e})") if sp_vty_tag == "fp8" else (lambda e: e))
        sp_sa_v4, sp_i_v4, sp_v_v4 = sm120_sparse_tail_v4(eff_bm, eff_bn, sp_k)
        sp_a_bf16_ld = (
            [
                "            #pragma unroll",
                f"            for (int idx = tid; idx < {sp_sa_v4}; idx += {threads}) {{",
                f"                const int r = idx >> 3, c8 = idx & 7, gr = bm0 + r, gc = k_base + (c8 << 3); u128_t* dst_p = smem + r * 8 + c8; const uint16_t* sp_g = A + a_batch + (int64_t)gr * ({a_sr_e}) + gc;",
                "                if (gr < M && gc + 7 < K && ((reinterpret_cast<uintptr_t>(sp_g) & 15ULL) == 0ULL)) cp_async_16B(dst_p, sp_g);",
                "                else {",
                "                    uint16_t* d16 = reinterpret_cast<uint16_t*>(dst_p);",
                "                    #pragma unroll",
                "                    for (int _ki = 0; _ki < 8; ++_ki) d16[_ki] = (gr < M && gc + _ki < K) ? sp_g[_ki] : 0U;",
                "                }",
                "            }",
                "            cp_async_commit();",
            ]
            if a_sc_i == 1 else
            [
                "            #pragma unroll",
                f"            for (int idx = tid; idx < {sp_sa_v4}; idx += {threads}) {{",
                f"                const int r = idx >> 3, c8 = idx & 7, gr = bm0 + r, gc = k_base + (c8 << 3); uint16_t* d16 = reinterpret_cast<uint16_t*>(smem + r * 8 + c8); const uint16_t* sp_row = A + a_batch + (int64_t)gr * ({a_sr_e});",
                "                #pragma unroll",
                f"                for (int _ki = 0; _ki < 8; ++_ki) d16[_ki] = (gr < M && gc + _ki < K) ? sp_row[(int64_t)(gc + _ki) * {a_sc_i}] : 0U;",
                "            }",
                "            cp_async_commit();",
            ]
        )
        if eff_act == ExecCodomain.FP4:
            sp_ld_a = _emit_tc_nvfp4_masked_stage(bm=eff_bm, threads=threads, a_nv_ptr="A", k_off_expr="k_base", dst_data_sym="sA_nv_sp", dst_sf_sym="sSFA_sp")
            sp_smem_a_decl = f"        uint8_t* sA_nv_sp = reinterpret_cast<uint8_t*>(smem); uint8_t* sSFA_sp = sA_nv_sp + {eff_bm * 32}; uint8_t* s_sp_i = reinterpret_cast<uint8_t*>(smem + {sp_sa_v4}); float* s_sp_v = reinterpret_cast<float*>(smem + {sp_sa_v4 + sp_i_v4});"
            sp_a_rd = lambda lr, kk: f"(fp4_e2m1_to_f32((({kk}) & 1) ? (sA_nv_sp[(({lr}) << 5) + (({kk}) >> 1)] >> 4U) : (sA_nv_sp[(({lr}) << 5) + (({kk}) >> 1)] & 0x0FU)) * ue4m3_to_f32_u(sSFA_sp[(({lr}) << 2) + (({kk}) >> 4)]))"
        elif eff_act == ExecCodomain.I8:
            sp_ld_a = [
                f"            for (int idx = tid; idx < {eff_bm * 64}; idx += {threads}) {{ const int r = idx >> 6, c = idx & 63, gr = bm0 + r, gc = k_base + c; sA_i8_sp[idx] = (gr < M && gc < K) ? A[a_batch + (int64_t)gr * ({a_sr_e}) + (int64_t)gc * {a_sc_i}] : static_cast<int8_t>(0); }}",
            ]
            sp_smem_a_decl = f"        int8_t* sA_i8_sp = reinterpret_cast<int8_t*>(smem); uint8_t* s_sp_i = reinterpret_cast<uint8_t*>(smem + {sp_sa_v4}); float* s_sp_v = reinterpret_cast<float*>(smem + {sp_sa_v4 + sp_i_v4});"
            sp_a_rd = lambda lr, kk: f"sm120_i32_to_f32_no_i2f(static_cast<int32_t>(sA_i8_sp[(({lr}) << 6) + ({kk})]))"
        else:
            sp_ld_a = sp_a_bf16_ld
            sp_smem_a_decl = f"        uint16_t* sA_sp = reinterpret_cast<uint16_t*>(smem); uint8_t* s_sp_i = reinterpret_cast<uint8_t*>(smem + {sp_sa_v4}); float* s_sp_v = reinterpret_cast<float*>(smem + {sp_sa_v4 + sp_i_v4});"
            sp_a_rd = lambda lr, kk: f"bf16_to_f32(sA_sp[(({lr}) << 6) + ({kk})])"
        sparse_tail_lines = [
            f"    {{ const float gs_bulk = w_bulk_gscale[0];\n        #pragma unroll\n        for (int mi = 0; mi < {tm}; ++mi) for (int ni = 0; ni < {tn}; ++ni) for (int c = 0; c < 4; ++c) acc[mi][ni][c] *= gs_bulk;\n        cp_async_wait<0>(); __syncthreads();",
            sp_smem_a_decl,
            f"        const int32_t sp_kb_tot = K >> 6, sp_kb0 = kt_start * {eff_bk // 64}, sp_kb1 = min(sp_kb_tot, kt_end * {eff_bk // 64}), g_id_sp = lane >> 2, t_id_sp = (lane & 3) << 1;",
            "        for (int32_t kb = sp_kb0; kb < sp_kb1; ++kb) {",
            "            const int32_t k_base = kb << 6;", *sp_ld_a,
            f"            for (int idx = tid; idx < {eff_bn * sp_k}; idx += {threads}) {{ const int r = idx / {sp_k}, s = idx - r * {sp_k}, gr = bn0 + r; if (gr < N) {{ int64_t off = ((int64_t)gr * sp_kb_tot + kb) * {sp_k} + s; s_sp_i[idx] = w_sp_idx[off]; s_sp_v[idx] = {val_dec('w_sp_val[off]')}; }} else {{ s_sp_i[idx] = 0U; s_sp_v[idx] = 0.0f; }} }}",
            *(["            cp_async_wait<0>();"] if eff_act not in (ExecCodomain.FP4, ExecCodomain.I8) else []), "            __syncthreads();",
            f"            #pragma unroll\n            for (int ni = 0; ni < {tn}; ++ni) {{ const int lc0 = wn_id * {tn * 8} + ni * 8 + t_id_sp, lc1 = lc0 + 1;\n#pragma unroll\n                for (int s = 0; s < {sp_k}; ++s) {{ const float v0 = s_sp_v[lc0 * {sp_k} + s], v1 = s_sp_v[lc1 * {sp_k} + s]; const int32_t k0 = static_cast<int32_t>(s_sp_i[lc0 * {sp_k} + s]), k1 = static_cast<int32_t>(s_sp_i[lc1 * {sp_k} + s]);\n#pragma unroll\n                    for (int mi = 0; mi < {tm}; ++mi) {{ const int lr0 = wm_id * {tm * 16} + mi * 16 + g_id_sp, lr1 = lr0 + 8; if (v0 != 0.0f) {{ acc[mi][ni][0] = fmaf({sp_a_rd('lr0', 'k0')}, v0, acc[mi][ni][0]); acc[mi][ni][2] = fmaf({sp_a_rd('lr1', 'k0')}, v0, acc[mi][ni][2]); }} if (v1 != 0.0f) {{ acc[mi][ni][1] = fmaf({sp_a_rd('lr0', 'k1')}, v1, acc[mi][ni][1]); acc[mi][ni][3] = fmaf({sp_a_rd('lr1', 'k1')}, v1, acc[mi][ni][3]); }} }} }} }}",
            "            __syncthreads();", "        }", "    }",
        ]
    a_batch_expr = f"(int64_t)b * {a_lay_custom[0]} + {a_lay_custom[3]}" if a_lay_custom is not None else "(int64_t)b * M * K"
    b_batch_expr = f"(int64_t)b * {b_lay_custom[0]} + {b_lay_custom[3]}" if b_lay_custom is not None else "(int64_t)b * N * K"
    a_align_sr = str(a_lay_custom[1]) if a_lay_custom is not None else "K"
    b_align_sr = str(b_lay_custom[1]) if b_lay_custom is not None else "K"
    if use_w4a4_nvfp4_tc or use_codec_nvfp4_tc:
        a_nv_sym = "A_nvfp4" if eff_act == ExecCodomain.MIXED_BF16_NVFP4 else "A"
        batch_setup = [
            *(_emit_tc_nvfp4_a_tail_setup(a_nv_sym) + ([f"    const int64_t a_batch = {a_batch_expr};"] if eff_act == ExecCodomain.MIXED_BF16_NVFP4 else []) if use_w4a4_prequant_a else [f"    const int32_t k_half = K >> 1, sf_cols = K >> 4; const int64_t a_batch = {a_batch_expr};", f"    const bool fast_a = ((({a_align_sr}) & {15 if eff_act == ExecCodomain.I8 else 7}) == 0) && ((reinterpret_cast<uintptr_t>(A + a_batch) & 15ULL) == 0ULL);"]),
            *([f"    const bool fast_b = ((k_half & 15) == 0) && ((reinterpret_cast<uintptr_t>({'w_bulk_data' if sp_nvfp4 is not None else 'w_data'}) & 15ULL) == 0ULL);"] if use_w4a4_nvfp4_tc else []),
        ]
    elif use_any_mxfp8_mma:
        mx_sf_off = emit_tail_scale_offset_c_expr("((int64_t)B * M * K)", elem_bytes=1)
        batch_setup = [
            f"    const int32_t sf_cols = K >> 5; const int64_t a_batch = {a_batch_expr};",
            *([f"    const int64_t a_sf_batch = (int64_t)b * M * sf_cols; const uint8_t* sfA_tail = A + {mx_sf_off};"] if use_w8a8_prequant_a else []),
            f"    const bool fast_a = ((({a_align_sr}) & {15 if use_w8a8_prequant_a else 7}) == 0) && ((reinterpret_cast<uintptr_t>(A + a_batch) & 15ULL) == 0ULL);",
            *(["    const bool fast_b = ((K & 15) == 0) && ((reinterpret_cast<uintptr_t>(w_data) & 15ULL) == 0ULL);"] if use_w8a8_mxfp8_tc else []),
        ]
    elif eff_nvfp4:
        batch_setup = [
            "    const int32_t k_half = K >> 1, sf_cols = K >> 4; const int64_t a_batch = (int64_t)b * M * k_half, b_batch = (int64_t)b * N * k_half, a_sf_batch = (int64_t)b * M * sf_cols, b_sf_batch = (int64_t)b * N * sf_cols;",
            "    const bool fast_a = ((k_half & 15) == 0) && ((reinterpret_cast<uintptr_t>(A + a_batch) & 15ULL) == 0ULL), fast_b = ((k_half & 15) == 0) && ((reinterpret_cast<uintptr_t>(B_mat + b_batch) & 15ULL) == 0ULL);",
        ]
    else:
        batch_setup = [
            f"    const int64_t a_batch = {a_batch_expr}, b_batch = {b_batch_expr};",
            f"    const bool fast_a = ((({a_align_sr}) & {epv - 1}) == 0) && ((reinterpret_cast<uintptr_t>(A + a_batch) & 15ULL) == 0ULL);",
            *([f"    const bool fast_b = ((({b_align_sr}) & {epv - 1}) == 0) && ((reinterpret_cast<uintptr_t>({'w_data' if is_direct_w_bf16 or direct_w_f32 else 'B_mat'} + b_batch) & 15ULL) == 0ULL);"] if (weight_micro is None and (trans_b or b_lay_custom is not None)) else []),
        ]
    smem_decls = ([f"    u128_t* sB_scratch = smem + {d_pipe_bytes // 16};"] if stage_raw_b else []) + ([f"    u128_t* s_lut_base = smem + {d_sram_base // 16};"] if lut_smem else [])
    is_codec_unpack = weight_micro is not None and not use_w4a4_nvfp4_tc and not use_w8a8_mxfp8_tc
    pipe_lines = _emit_stratum_pipeline(stages=eff_stages, split_k=eff_sk, sk_tot_expr="", stg_v4=stage_v4, sa_v4=smem_a_v4, sb_v4=smem_braw_v4 if stage_raw_b else smem_b_v4, bm=eff_bm, kps=k_per_stage, k_off_expr=f"k_tile * {eff_bk}", ld_body=[*load_a, *(load_b_raw if stage_raw_b else ([] if is_codec_unpack else load_b)), "            cp_async_commit();"], mma_lines=mma_lines, is_nvfp4_sf=use_block_sf_mma, use_raw_b=stage_raw_b, post_wait_unpack=load_b if stage_raw_b else None, post_mma_decode=load_b if (is_codec_unpack and not stage_raw_b) else None, pre_computed_kt=True, post_sync=False)
    passes = sm120_product_passes(tspec, eff_act == ExecCodomain.F32)
    if passes > 1:
        pipe_lines = [
            f"    for (int product = 0; product < {passes}; ++product) {{",
            f"        const bool a_res = (product & 1) != 0, w_res = product >= {2 if eff_act == ExecCodomain.F32 else 1};",
            *pipe_lines,
            "        __syncthreads();",
            "    }",
        ]
    uni_trav = _resolve_sm120_cta_traversal(prog, bm=eff_bm, bn=eff_bn, elem_bytes_a=float(elem_bytes), elem_bytes_b=0.5 if use_nvfp4_mma else float(elem_bytes))
    prog_md = dict(prog.metadata) if prog is not None else {}
    has_pub_db = bool(prog_md.get("emit_group_publish_doorbell", False))
    use_pers_loop = bool(prog_md.get("persistent_cta_loop", False)) or has_pub_db or (int(uni_trav.total_groups) > 1)
    if has_pub_db:
        params.extend([("uint32_t* __restrict__ pub_group_done", "pub_group_done", "ptr"), ("uint32_t* __restrict__ pub_doorbell", "pub_doorbell", "ptr"), ("uint32_t pub_epoch", "pub_epoch", "u32")])
    ep_store_d = _emit_tc_gemm_epilogue_store(
        tm=tm, tn=tn, eff_out_bf16=eff_out_bf16, eff_eps=eff_eps, ep_call=ep_call, split_k=eff_sk,
        scale_mul=fp8_sc, row_scale_sym=ep_row_sc, col_scale_sym=ep_col_sc, o_layout_strides=o_lay_custom,
        out_codomain=eff_out_cd, acc_is_i32=d_acc_is_i32, output_page=output_page,
    )
    if use_pers_loop:
        batch_lines_p = (
            ["    const int32_t b = blockIdx.z / split_k, sp = blockIdx.z % split_k;", f"    const int32_t total_kt = (K + {eff_bk} - 1) / {eff_bk}, kt_per = (total_kt + split_k - 1) / split_k, kt_start = min(total_kt, sp * kt_per), kt_end = min(total_kt, kt_start + kt_per);"]
            if eff_sk > 1 else
            ["    const int32_t b = blockIdx.z;", f"    const int32_t kt_start = 0, kt_end = (K + {eff_bk} - 1) / {eff_bk};"]
        )
        body = [
            "    extern __shared__ u128_t smem[];", *smem_decls,
            "    const int32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3;",
            f"    const int32_t wm_id = wid / {wn}, wn_id = wid % {wn}, g_m = (M + {eff_bm} - 1) / {eff_bm}, g_n = (N + {eff_bn} - 1) / {eff_bn};",
            *batch_lines_p, *batch_setup,
            *([f"    const int32_t num_k_blks = (K + 63) / 64;"] if is_codec_unpack else []), *lut_lines,
            "    const int32_t _tot_tiles = g_m * g_n, _grid_stride = max(1, (int32_t)(gridDim.y * gridDim.x));",
            "    for (int32_t _pstep = blockIdx.y * (int32_t)gridDim.x + blockIdx.x; _pstep < _tot_tiles; _pstep += _grid_stride) {",
            *uni_trav.emit_cuda_invert_sigma(bm=eff_bm, bn=eff_bn, step_expr="_pstep"),
            *(["    (void)sigma_ep;"] if has_pub_db else ["    (void)sigma_ep; (void)sigma_q_grp;"]),
            *_emit_tc_gemm_acc_zero(tm, tn, is_i32=d_acc_is_i32), "    {", *pipe_lines, "    }", *sparse_tail_lines,
            *ep_store_d,
            *_emit_tc_gemm_group_publish_epilogue(uni_trav, has_pub_doorbell=has_pub_db),
            "    __syncthreads();",
            "    }",
        ]
    else:
        body = [
            *_emit_tc_gemm_cta_prologue(bm=eff_bm, bn=eff_bn, wn=wn, split_k=eff_sk, bk=eff_bk, smem_decls=smem_decls, cta_trav=uni_trav), *batch_setup,
            *(["    (void)sigma_ep;"] if has_pub_db else ["    (void)sigma_ep; (void)sigma_q_grp;"]),
            *([f"    const int32_t num_k_blks = (K + 63) / 64;"] if is_codec_unpack else []), *lut_lines,
            *_emit_tc_gemm_acc_zero(tm, tn, is_i32=d_acc_is_i32), "    {", *pipe_lines, "    }", *sparse_tail_lines,
            *ep_store_d,
            *_emit_tc_gemm_group_publish_epilogue(uni_trav, has_pub_doorbell=has_pub_db),
        ]
    pbinds: tuple[tuple[str, str, str], ...] = ()
    o_bind_d = ("O", "scratch_out", "splitk_partial") if eff_sk > 1 else ("O", "out_edge", "0")
    if need_act_scale or eff_sk > 1 or has_pub_db or eff_out_i8 or input_page_a is not None:
        ep_set_d = {pn for _, pn, ct in ep_params if ct == "ptr"}
        pb_l: list[tuple[str, str, str]] = []
        in_i_d, ep_i_d = 0, 0
        for _, pn, ct in params:
            if ct != "ptr":
                continue
            if pn == "O":
                pb_l.append(o_bind_d)
            elif pn == "A_sc":
                pb_l.append((pn, "act_sideband", StreamRole.ROW_SCALE))
            elif pn == "pub_group_done":
                pb_l.append((pn, "pub_group_done", "0"))
            elif pn == "pub_doorbell":
                pb_l.append((pn, "pub_doorbell", "0"))
            elif pn in ep_set_d:
                pb_l.append((pn, "ep_in", str(ep_i_d)))
                ep_i_d += 1
            elif pn in stream_paths:
                pb_l.append((pn, "weight_stream", stream_paths[pn]))
                in_i_d = max(in_i_d, 2)
            else:
                pb_l.append((pn, "in_edge", str(in_i_d)))
                in_i_d += 1
        pbinds = tuple(pb_l)
    return _emit_tc_kernel(
        kname=kname, helpers=[*helpers, *ep_fn], params=params, body_stmts=body,
        program_kind="tc_gemm_splitk_s1" if eff_sk > 1 else ("tc_nvfp4_gemm" if use_nvfp4_mma else ("tc_s8_gemm" if use_s8_mma else ("tc_fp8_gemm" if is_fp8 else "tc_gemm"))),
        monoid_kind=MonoidKind.SUM, tile_config=(("bm", eff_bm), ("bn", eff_bn), ("bk", eff_bk), ("stages", eff_stages), ("split_k", eff_sk), ("trans_a", trans_a), ("trans_b", trans_b), ("out_codomain", eff_out_cd.value)),
        epilogue_ops=eff_eps, threads=threads, smem_bytes=max(d_pipe_bytes + d_scratch_bytes + lut_smem, staging.tail_bytes),
        features=[f"mma:{mma_fn}", f"products={passes}", f"tile={eff_bm}x{eff_bn}x{eff_bk}", f"stages={eff_stages}", swz_tag, f"act:{eff_act}", *(["codec_i8_smem"] if use_codec_i8_tc else []), *(["codec_int_to_nvfp4_prmt"] if use_codec_nvfp4_tc else []), *(["dyadic_sr_i8_epilogue"] if eff_out_i8 else []), *lut_feats, *lay_feats, *ep_feats],
        stage_role=StageRole.TC_SPLITK_S1 if eff_sk > 1 else StageRole.TC_GEMM, output_param_names=("O",), weight_param_names=w_pnames, launch_bounds=threads, ptr_bindings=pbinds,
    )


def _emit_splitk_reduce(
    kname: str, eff_eps: tuple[EpilogueOp, ...], out_bf16: bool, split_k: int, *,
    out_codomain: ExecCodomain | None = None, output_page: Any = None,
) -> Sm120JitKernelSource:
    eff_ocd = out_codomain if out_codomain is not None else (ExecCodomain.BF16 if out_bf16 else ExecCodomain.F32)
    eff_out_i8 = eff_ocd == ExecCodomain.I8
    eff_out_bf16 = eff_ocd == ExecCodomain.BF16
    ep_fn, ep_p, ep_f, ep_call = _emit_epilogue_fn(eff_eps, res_is_bf16=eff_out_bf16, res_is_i8=eff_out_i8)
    o_ty = ("uint8_t" if output_page is not None else "int8_t") if eff_out_i8 else ("uint16_t" if eff_out_bf16 else "float")
    dyadic_p = [("int32_t dyadic_m", "dyadic_m", "i32"), ("int32_t dyadic_shift", "dyadic_shift", "i32"), ("uint32_t prng_seed", "prng_seed", "u32")] if eff_out_i8 else []
    params = [("const float* __restrict__ partial", "partial", "ptr"), (f"{o_ty}* __restrict__ O", "O", "ptr"), ("int32_t B", "B", "i32"), ("int32_t M", "M", "i32"), ("int32_t N", "N", "i32"), ("int32_t split_k", "split_k", "i32"), *dyadic_p, *ep_p]
    if eff_eps:
        val_i = lambda k: f"tc_apply_ep(s{k}, col + {k}, base_idx + {k}{ep_call})"
    else:
        val_i = lambda k: f"s{k}"
    sc_val = f"tc_apply_ep(sum, col, idx{ep_call})" if eff_eps else "sum"
    if eff_out_i8:
        tail_off_e = emit_tail_scale_offset_c_expr("tot", elem_bytes=1)
        scale_setup = [
            "    const float o_blk_sc = sm120_dyadic_inv_scale_f32(dyadic_m, dyadic_shift);",
            *([] if output_page is not None else [f"    float* o_scales = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(O) + ({tail_off_e}));"]),
        ]
        if output_page is not None:
            vec_store_lines = [
                f"        const uint32_t q4 = sm120_dyadic_sr_i32x4_to_i8x4(sm120_f32_to_fixed_i32({val_i(0)}, 16), sm120_f32_to_fixed_i32({val_i(1)}, 16), sm120_f32_to_fixed_i32({val_i(2)}, 16), sm120_f32_to_fixed_i32({val_i(3)}, 16), dyadic_m, dyadic_shift + 16, prng_seed, static_cast<uint32_t>(base_idx));",
                "        for (int _k = 0; _k < 4; ++_k) {",
                "            const int64_t _i = base_idx + _k;",
                *_emit_codec_page_i8_store_stmt("_i", "static_cast<int8_t>((q4 >> (_k * 8)) & 0xFFU)", "o_blk_sc", output_page, indent="            "),
                "        }",
            ]
            sc_store_lines = [
                f"        const uint32_t h0 = sm120_sr_hash_u32(prng_seed, static_cast<uint32_t>(idx)), h1 = sm120_sr_hash_u32(prng_seed, static_cast<uint32_t>(idx) + 1U);",
                f"        const int8_t qv = sm120_dyadic_sr_i32_to_i8(sm120_f32_to_fixed_i32({sc_val}, 16), dyadic_m, dyadic_shift + 16, h0, h1);",
                *_emit_codec_page_i8_store_stmt("idx", "qv", "o_blk_sc", output_page, indent="        "),
            ]
        else:
            vec_store_lines = [
                f"        const uint32_t q4 = sm120_dyadic_sr_i32x4_to_i8x4(sm120_f32_to_fixed_i32({val_i(0)}, 16), sm120_f32_to_fixed_i32({val_i(1)}, 16), sm120_f32_to_fixed_i32({val_i(2)}, 16), sm120_f32_to_fixed_i32({val_i(3)}, 16), dyadic_m, dyadic_shift + 16, prng_seed, static_cast<uint32_t>(base_idx));",
                "        reinterpret_cast<uint32_t*>(O)[vec_idx] = q4;",
                "        if ((base_idx & 63LL) == 0LL) o_scales[base_idx >> 6] = o_blk_sc;",
            ]
            sc_store_lines = [
                f"        const uint32_t h0 = sm120_sr_hash_u32(prng_seed, static_cast<uint32_t>(idx)), h1 = sm120_sr_hash_u32(prng_seed, static_cast<uint32_t>(idx) + 1U);",
                f"        O[idx] = sm120_dyadic_sr_i32_to_i8(sm120_f32_to_fixed_i32({sc_val}, 16), dyadic_m, dyadic_shift + 16, h0, h1);",
                "        if ((idx & 63LL) == 0LL) o_scales[idx >> 6] = o_blk_sc;",
            ]
    elif eff_out_bf16:
        scale_setup = []
        vec_store_lines = [
            f"        uint2 out_v; out_v.x = static_cast<uint32_t>(f32_to_bf16_rn({val_i(0)})) | (static_cast<uint32_t>(f32_to_bf16_rn({val_i(1)})) << 16U); "
            f"out_v.y = static_cast<uint32_t>(f32_to_bf16_rn({val_i(2)})) | (static_cast<uint32_t>(f32_to_bf16_rn({val_i(3)})) << 16U); "
            f"reinterpret_cast<uint2*>(O)[vec_idx] = out_v;"
        ]
        sc_store_lines = [f"        O[idx] = f32_to_bf16_rn({sc_val});"]
    else:
        scale_setup = []
        vec_store_lines = [f"        reinterpret_cast<float4*>(O)[vec_idx] = make_float4({val_i(0)}, {val_i(1)}, {val_i(2)}, {val_i(3)});"]
        sc_store_lines = [f"        O[idx] = {sc_val};"]
    body = [
        "    const int64_t vec_idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x, mn = (int64_t)M * N, tot = (int64_t)B * mn, base_idx = vec_idx << 2;",
        "    if (base_idx >= tot) return;",
        *scale_setup,
        "    const int32_t b = (B == 1) ? 0 : static_cast<int32_t>(base_idx / mn);",
        "    const int64_t rem = (B == 1) ? base_idx : (base_idx - (int64_t)b * mn);",
        "    if (((mn & 3LL) == 0LL) && ((N & 3) == 0) && base_idx + 3LL < tot) {",
        "        const int32_t col = static_cast<int32_t>(rem % N); float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;",
        "        const int64_t p_base = ((int64_t)b * split_k) * mn + rem;",
        "        #pragma unroll 4",
        "        for (int32_t sp = 0; sp < split_k; ++sp) { const float4 v = *reinterpret_cast<const float4*>(partial + p_base + (int64_t)sp * mn); s0 += v.x; s1 += v.y; s2 += v.z; s3 += v.w; }",
        *vec_store_lines,
        "        return;",
        "    }",
        "    for (int32_t k = 0; k < 4; ++k) {",
        "        const int64_t idx = base_idx + k; if (idx >= tot) break;",
        "        const int32_t bk = (B == 1) ? 0 : static_cast<int32_t>(idx / mn), rk = static_cast<int32_t>(idx - (int64_t)bk * mn), col = rk % N; float sum = 0.0f;",
        "        for (int32_t sp = 0; sp < split_k; ++sp) sum += partial[((int64_t)bk * split_k + sp) * mn + rk];",
        *sc_store_lines,
        "    }",
    ]
    ep_pbinds_sk = tuple((pn, "ep_in", str(i)) for i, (_, pn, ct) in enumerate(ep_p) if ct == "ptr")
    return _emit_tc_kernel(
        kname=kname, helpers=[TC_NVRTC_PRELUDE, *ep_fn], params=params, body_stmts=body,
        program_kind="tc_gemm_splitk_s2", monoid_kind=MonoidKind.SUM, tile_config=(("split_k", split_k), ("vec", 4), ("out_codomain", eff_ocd.value)),
        epilogue_ops=eff_eps, threads=256, smem_bytes=0, features=("tc_splitk_reduce", "vec4", *(["dyadic_sr_i8_epilogue"] if eff_out_i8 else []), *ep_f),
        stage_role=StageRole.TC_SPLITK_S2, output_param_names=("O",),
        ptr_bindings=(("partial", "scratch_in", "splitk_partial"), ("O", "out_edge", "0"), *ep_pbinds_sk),
    )


def _resolve_gemm_tile(eff_plan: ParetoTilePlan, bm: int | None, bn: int | None, bk: int | None, stages: int | None) -> tuple[int, int, int, int]:
    ebm = int(eff_plan.bm if bm is None else bm)
    ebn = int(eff_plan.bn if bn is None else bn)
    ebk = int(eff_plan.bk if bk is None else bk)
    estg = int(eff_plan.stages if stages is None else stages)
    if not (0 < ebm <= 512 and 0 < ebn <= 512 and 0 < ebk <= 1024 and 0 < estg <= 16):
        raise ValueError(f"SM120 TC GEMM tile dimensions out of valid hardware bounds: bm={ebm}, bn={ebn}, bk={ebk}, stages={estg}")
    return (ebm, ebn, ebk, estg)


def lower_tc_gemm_to_sm120_cuda(prog: TileMonoidProgram | None = None, *, bm: int | None = None, bn: int | None = None, bk: int | None = None, stages: int | None = None, plan: ParetoTilePlan | None = None, swizzle_bits: int | None = None, swizzle_base: int | None = None, swizzle_shift: int | None = None, epilogue_ops: Sequence[Any] = (), is_fp8: bool = False, is_nvfp4: bool = False, scale_mode: ScaleGranularity | None = None, out_bf16: bool | None = None, out_codomain: ExecCodomain | None = None, weight_codec: CodecExpr | None = None, act_codomain: ExecCodomain | None = None, skip_fwht: bool = False, kernel_name: str | None = None) -> Sm120JitKernelSource:
    if prog is not None:
        from dataclasses import replace as _rpl
        from .tile_monoid_ir import reject_dense_int8_materialization
        reject_dense_int8_materialization(_rpl(prog, weight_codec=weight_codec) if weight_codec is not None else prog)
    eff_plan = _resolve_plan(prog, plan)
    eff_bm, eff_bn, eff_bk, eff_stages = _resolve_gemm_tile(eff_plan, bm, bn, bk, stages)
    eff_sc = scale_mode if scale_mode is not None else (ScaleGranularity.PER_TENSOR if is_fp8 else ScaleGranularity.NONE)
    eff_wc = None if (is_fp8 or is_nvfp4) else (weight_codec if weight_codec is not None else (getattr(prog, "weight_codec", None) if prog is not None else None))
    return _emit_unified_tc_gemm(prog, bm=eff_bm, bn=eff_bn, bk=eff_bk, stages=eff_stages, is_fp8=is_fp8, is_nvfp4=is_nvfp4, scale_mode=eff_sc, weight_codec=eff_wc, act_codomain=act_codomain, out_bf16=out_bf16, out_codomain=out_codomain, epilogue_ops=epilogue_ops, skip_fwht=skip_fwht, kernel_name=kernel_name, plan=eff_plan, swizzle_bits=swizzle_bits, swizzle_base=swizzle_base, swizzle_shift=swizzle_shift)


def lower_tc_splitk_gemm_to_sm120_cuda(prog: TileMonoidProgram | None = None, *, split_k: int | None = None, bm: int | None = None, bn: int | None = None, bk: int | None = None, stages: int | None = None, plan: ParetoTilePlan | None = None, swizzle_bits: int | None = None, swizzle_base: int | None = None, swizzle_shift: int | None = None, epilogue_ops: Sequence[Any] = (), is_fp8: bool = False, is_nvfp4: bool = False, scale_mode: ScaleGranularity | None = None, out_bf16: bool | None = None, out_codomain: ExecCodomain | None = None, weight_codec: CodecExpr | None = None, act_codomain: ExecCodomain | None = None, skip_fwht: bool = False, kernel_name: str | None = None) -> tuple[Sm120JitKernelSource, Sm120JitKernelSource]:
    eff_plan = _resolve_plan(prog, plan)
    eff_sk = int(eff_plan.split_factor if split_k is None else split_k)
    if eff_sk < 2:
        raise ValueError(f"split_k must be >= 2, got {eff_sk}")
    eff_bm, eff_bn, eff_bk, eff_stages = _resolve_gemm_tile(eff_plan, bm, bn, bk, stages)
    eff_sc = scale_mode if scale_mode is not None else (ScaleGranularity.PER_TENSOR if is_fp8 else ScaleGranularity.NONE)
    eff_wc = None if (is_fp8 or is_nvfp4) else (weight_codec if weight_codec is not None else (getattr(prog, "weight_codec", None) if prog is not None else None))
    eff_ocd = _resolve_out_codomain(prog, out_bf16, out_codomain)
    pm = getattr(prog, "page_map", None) if prog is not None else None
    out_pg = getattr(pm, "output", None) if pm is not None else None
    s1 = _emit_unified_tc_gemm(prog, bm=eff_bm, bn=eff_bn, bk=eff_bk, stages=eff_stages, split_k=eff_sk, is_fp8=is_fp8, is_nvfp4=is_nvfp4, scale_mode=eff_sc, weight_codec=eff_wc, act_codomain=act_codomain, out_bf16=False, out_codomain=ExecCodomain.F32, skip_fwht=skip_fwht, kernel_name=(f"{kernel_name}_s1" if kernel_name else None), plan=eff_plan, swizzle_bits=swizzle_bits, swizzle_base=swizzle_base, swizzle_shift=swizzle_shift)
    return s1, _emit_splitk_reduce(sanitize_ident(f"{kernel_name or s1.kernel_name}_reduce"), _collect_epilogues(prog, epilogue_ops), eff_ocd == ExecCodomain.BF16, eff_sk, out_codomain=eff_ocd, output_page=out_pg)


# ---- 3. Composable SM120 Tensor-Core FlashAttention Suite (Fwd, Paged, NVFP4 Paged-Gather, Split-KV, Dual-View, Bwd) ----


def _ep_wrap(val_expr: str, col_expr: str, idx_expr: str, has_ep: bool, ep_call_suffix: str) -> str:
    return f"tc_apply_ep({val_expr}, {col_expr}, {idx_expr}{ep_call_suffix})" if has_ep else val_expr


def _codec_is_nvfp4(expr: CodecExpr | None) -> bool:
    if expr is None:
        return False
    if isinstance(expr, KVCacheCodec):
        return _codec_is_nvfp4(expr.hot) or _codec_is_nvfp4(expr.cold)
    if isinstance(expr, CodecAtom):
        return expr.kind == AtomKind.FP4_E2M1
    return any(_codec_is_nvfp4(c) for c in expr.children())


def _resolve_fa_q_codomain(prog: TileMonoidProgram | None, q_codomain: ExecCodomain | None) -> ExecCodomain:
    if q_codomain is not None:
        if q_codomain not in (ExecCodomain.FP4, ExecCodomain.I8, ExecCodomain.BF16):
            raise NotImplementedError(f"TODO: SM 120 NVFP4 paged FA Q codomain {q_codomain!r} not implemented")
        return q_codomain
    if prog is not None and prog.inputs:
        qa = prog.inputs[0].primary_atom
        if qa == TensorAtom.NVFP4_E2M1:
            return ExecCodomain.FP4
        if qa == TensorAtom.INT8_SYM:
            return ExecCodomain.I8
        if qa == TensorAtom.BF16:
            return ExecCodomain.BF16
        raise NotImplementedError(f"TODO: SM 120 NVFP4 paged FA Q TensorAtom {qa!r} not implemented")
    return ExecCodomain.BF16


def _fa_out_ptr_param(ctx: _FaFwdCtx) -> tuple[str, str, str]:
    if ctx.out_codomain == ExecCodomain.I8:
        return ("uint8_t* __restrict__ O", "O", "ptr") if ctx.output_page is not None else ("int8_t* __restrict__ O", "O", "ptr")
    if ctx.out_codomain == ExecCodomain.F32:
        return ("float* __restrict__ O", "O", "ptr")
    return ("uint16_t* __restrict__ O", "O", "ptr")


def _fa_dyadic_params(ctx: _FaFwdCtx) -> list[tuple[str, str, str]]:
    if ctx.out_codomain != ExecCodomain.I8:
        return []
    return [("int32_t dyadic_m", "dyadic_m", "i32"), ("int32_t dyadic_shift", "dyadic_shift", "i32"), ("uint32_t prng_seed", "prng_seed", "u32")]


def _fa_out_features(ctx: _FaFwdCtx) -> list[str]:
    if ctx.out_codomain == ExecCodomain.I8:
        return ["phase4_dyadic_sr_i8_wire", "codec_page_out_soa_4kb" if ctx.output_page is not None else "tail_scale_f32"]
    if ctx.out_codomain == ExecCodomain.F32:
        return ["out_f32"]
    return []


@dataclass(frozen=True)
class _FaConfig:
    bq: int; bkv: int; head_dim: int; head_dim_v: int; causal: bool; causal_diag: int; window_size: int; softcap: float; scale: float; save_lse: bool
    d16: int; k_tiles: int; d_n8: int; dv_n8: int; kv_n8: int; kv_k16: int; rows_per_it: int; load_iters: int; smem_it_bytes: int; row16_bytes: int
    scale_l2: float; has_softcap: bool; has_window: bool


@dataclass(frozen=True)
class _FaFwdCtx:
    plan: ParetoTilePlan; cfg: _FaConfig; eff_eps: tuple[EpilogueOp, ...]; ep_fn_lines: list[str]
    ep_params: list[tuple[str, str, str]]; ep_feats: list[str]; ep_call_suffix: str
    out_codomain: ExecCodomain; output_page: Any


def _resolve_fa_config(
    prog: TileMonoidProgram | None, *, bq: int, bkv: int, head_dim: int | None, head_dim_v: int | None = None,
    causal: bool | None, softcap: float | None, window_size: int | None, scale: float | None,
    causal_diag: int | None, save_lse: bool | None, default_save_lse: bool = True,
    require_bkv64: bool = False, allow_asym_hd: bool = False,
) -> _FaConfig:
    if require_bkv64 and (bq != 64 or bkv != 64):
        raise ValueError(f"TC FlashAttention requires bq=64, bkv=64 (4 warps x 16), got bq={bq}, bkv={bkv}")
    if bq != 64 or bkv not in (32, 64):
        raise ValueError(f"TC FlashAttention requires bq=64 and bkv in {{32, 64}}, got bq={bq}, bkv={bkv}")
    ir_hd, ir_hdv, ir_causal, ir_diag, ir_win, ir_cap, ir_scale, ir_lse = 64, None, True, 1, 0, 0.0, None, default_save_lse
    if prog is not None:
        type_check_program(prog)
        meta: dict[str, Any] = dict(prog.metadata)
        ep_pd: dict[str, Any] = dict(prog.epilogue.params)
        ir_hd = int(meta["D_k"]) if "D_k" in meta else (int(prog.inputs[0].shape[-1]) if prog.inputs else 64)
        ir_hdv = int(meta["D_v"]) if "D_v" in meta else (int(prog.outputs[0].shape[-1]) if prog.outputs else ir_hd)
        score_node = next((n for n in prog.fold.body if isinstance(n, MapCoordNode)), None)
        if score_node is not None:
            g_c, g_d, g_w = extract_guard_bounds(score_node.guard)
            sm_pd: dict[str, Any] = dict(score_node.params)
            ir_causal, ir_diag, ir_win = bool(sm_pd.get("causal", g_c)), int(sm_pd.get("causal_diag", g_d)), int(sm_pd.get("window_size", g_w))
            ir_cap, ir_scale = float(sm_pd.get("softcap", meta.get("softcap", 0.0))), (float(sm_pd["scale"]) if "scale" in sm_pd else None)
        else:
            ir_causal, ir_win, ir_cap = bool(meta.get("causal", True)), int(meta.get("window_size", 0)), float(meta.get("softcap", 0.0))
        ir_lse = bool(ep_pd.get("save_lse", meta.get("save_lse", default_save_lse)))
    eff_hd = int(ir_hd if head_dim is None else head_dim)
    eff_hdv = int((ir_hdv if ir_hdv is not None else eff_hd) if head_dim_v is None else head_dim_v)
    if allow_asym_hd:
        if eff_hd < 16 or (eff_hd % 16) != 0:
            raise ValueError(f"NVFP4 paged FlashAttention requires head_dim_k to be a positive multiple of 16, got {eff_hd}")
        if eff_hdv < 16 or (eff_hdv % 16) != 0:
            raise ValueError(f"NVFP4 paged FlashAttention requires head_dim_v to be a positive multiple of 16, got {eff_hdv}")
    else:
        if eff_hd not in (64, 128):
            raise ValueError(f"head_dim must be in {{64, 128}}, got head_dim={eff_hd}")
        if eff_hdv != eff_hd:
            raise NotImplementedError(f"TODO: SM 120 BF16 TC FlashAttention asymmetric head_dim_k={eff_hd} != head_dim_v={eff_hdv} requires NVFP4 paged-gather path")
    eff_scale = float(scale) if scale is not None else (float(ir_scale) if ir_scale is not None else 1.0 / math.sqrt(eff_hd))
    eff_cap, eff_win, d16 = float(ir_cap if softcap is None else softcap), int(ir_win if window_size is None else window_size), eff_hd // 8
    rows_per_it = max(1, 128 // max(1, d16))
    return _FaConfig(bq, bkv, eff_hd, eff_hdv, bool(ir_causal if causal is None else causal), int(ir_diag if causal_diag is None else causal_diag), eff_win, eff_cap, eff_scale, bool(ir_lse if save_lse is None else save_lse), d16, eff_hd // 16, d16, eff_hdv // 8, bkv // 8, bkv // 16, rows_per_it, max(1, bkv // rows_per_it), rows_per_it * d16 * 16, 16 * d16 * 16, eff_scale * _LOG2E, eff_cap > 0.0, eff_win > 0)


def _prepare_fa_fwd(
    prog: TileMonoidProgram | None, *, bq: int | None, bkv: int | None, head_dim: int | None, head_dim_v: int | None = None,
    causal: bool | None, softcap: float | None, window_size: int | None, scale: float | None,
    causal_diag: int | None, save_lse: bool | None, epilogue_ops: Sequence[Any], plan: ParetoTilePlan | None,
    default_save_lse: bool = True, out_codomain: ExecCodomain | None = None, out_bf16: bool | None = None,
    require_bkv64: bool = False, allow_asym_hd: bool = False,
) -> _FaFwdCtx:
    eff_plan = _resolve_plan(prog, plan)
    cfg = _resolve_fa_config(
        prog, bq=int(eff_plan.bm if bq is None else bq), bkv=int(eff_plan.bk if bkv is None else bkv),
        head_dim=head_dim, head_dim_v=head_dim_v, causal=causal, softcap=softcap, window_size=window_size,
        scale=scale, causal_diag=causal_diag, save_lse=save_lse, default_save_lse=default_save_lse,
        require_bkv64=require_bkv64, allow_asym_hd=allow_asym_hd,
    )
    eff_eps = _collect_epilogues(prog, epilogue_ops)
    eff_out_cd = _resolve_out_codomain(prog, out_bf16, out_codomain, default_codomain=ExecCodomain.BF16)
    pm = getattr(prog, "page_map", None) if prog is not None else None
    out_pg = getattr(pm, "output", None) if pm is not None else None
    ep_fn, ep_params, ep_feats, ep_call = _emit_epilogue_fn(
        eff_eps, res_is_bf16=(eff_out_cd == ExecCodomain.BF16), res_is_i8=(eff_out_cd == ExecCodomain.I8),
    )
    return _FaFwdCtx(eff_plan, cfg, eff_eps, ep_fn, ep_params, ep_feats, ep_call, eff_out_cd, out_pg)


def _fa_guard_tags(cfg: _FaConfig, *, include_lse: bool = True, eff_eps: tuple[EpilogueOp, ...] = ()) -> list[str]:
    return [*(["causal"] if cfg.causal else []), *([f"win{cfg.window_size}"] if cfg.has_window else []), *([f"cap{cfg.softcap:g}".replace(".", "p")] if cfg.has_softcap else []), *(["lse"] if (include_lse and cfg.save_lse) else []), *(["_".join(op.kind for op in eff_eps)] if eff_eps else [])]


def _fa_guard_features(cfg: _FaConfig, *, dynamic_diag: bool = False) -> list[str]:
    return [*(["causal" if dynamic_diag else f"causal(diag={cfg.causal_diag})"] if cfg.causal else []), *([f"window({cfg.window_size})"] if cfg.has_window else []), *([f"softcap({cfg.softcap:g})"] if cfg.has_softcap else [])]


def _emit_fa_mma_fn(fn_name: str, out_n8: int, k_steps: int, row16_bytes: int, *, trans_b: bool, zero_init: bool) -> list[str]:
    ld = "ldmatrix_x4_trans_u32" if trans_b else "ldmatrix_x4_u32"
    off_e = "sB_base[np_n & 3] + static_cast<uint32_t>((np_n >> 2) * 128U + nk * ROW16_BYTES)" if trans_b else "sB_base[nk & 3] + static_cast<uint32_t>((nk >> 2) * 128U + np_n * ROW16_BYTES)"
    m_call = lambda fn, k: f"{fn}(acc[2*np][0], acc[2*np][1], acc[2*np][2], acc[2*np][3], rA[{k}][0], rA[{k}][1], rA[{k}][2], rA[{k}][3], b0, b1); {fn}(acc[2*np+1][0], acc[2*np+1][1], acc[2*np+1][2], acc[2*np+1][3], rA[{k}][0], rA[{k}][1], rA[{k}][2], rA[{k}][3], b2, b3);"
    mma_lines = [f"        if (ks == 0) {{ {m_call('mma_bf16_m16n8k16_zero', '0')} }} else {{ {m_call('mma_bf16_m16n8k16', 'ks')} }}"] if zero_init else [f"        {m_call('mma_bf16_m16n8k16', 'ks')}"]
    return [
        f"__device__ __forceinline__ void {fn_name}(float (&acc)[{out_n8}][4], const uint32_t (&rA)[{k_steps}][4], const uint32_t (&sB_base)[4]) {{",
        f"    constexpr int NP_CNT = {out_n8 // 2}, STEPS = {k_steps * (out_n8 // 2)}; constexpr uint32_t ROW16_BYTES = {row16_bytes}U;",
        f"    uint32_t b0, b1, b2, b3, nb0, nb1, nb2, nb3; {ld}(b0, b1, b2, b3, sB_base[0]);",
        f"    #pragma unroll\n    for (int step = 0; step < STEPS; ++step) {{ const int ks = step / NP_CNT, np = step - ks * NP_CNT;",
        f"        if (step + 1 < STEPS) {{ const int nk = (step + 1) / NP_CNT, np_n = (step + 1) - nk * NP_CNT; {ld}(nb0, nb1, nb2, nb3, {off_e}); }}",
        *mma_lines, "        b0 = nb0; b1 = nb1; b2 = nb2; b3 = nb3;", "    }", "}",
    ]


def _emit_fa_kv_bounds(cfg: _FaConfig, *, diag_expr: str | None = None, split_kv: int | None = None, compute_inner: bool = True) -> list[str]:
    lines: list[str] = [
        *([f"    const int32_t total_kv_tiles = (KV_len + {cfg.bkv - 1}) / {cfg.bkv}, tiles_per_split = (total_kv_tiles + {split_kv - 1}) / {split_kv}, part_t_beg = sp * tiles_per_split; int32_t part_t_end = min(total_kv_tiles, part_t_beg + tiles_per_split);"] if split_kv is not None else []),
        *([f"    const int32_t dyn_diag = {diag_expr}; (void)dyn_diag;"] if diag_expr is not None else []),
        "    int32_t k_beg = 0, k_end = KV_len;",
        *([f"    const int32_t c_end = {f'q0 + {cfg.bq - 1} + dyn_diag' if diag_expr is not None else f'q0 + {cfg.bq - 1 + cfg.causal_diag}'}; if (c_end < k_end) k_end = (c_end > 0) ? c_end : 0;"] if cfg.causal else []),
        *([f"    const int32_t w_lo = q0 - {cfg.window_size - 1}; if (w_lo > k_beg) k_beg = w_lo;", *([f"    const int32_t w_hi = q0 + {cfg.bq - 1 + cfg.window_size}; if (w_hi < k_end) k_end = w_hi;"] if not cfg.causal else [])] if cfg.has_window else []),
        f"    {'int32_t' if split_kv is not None else 'const int32_t'} t_beg = k_beg / {cfg.bkv}, t_end = (k_end + {cfg.bkv - 1}) / {cfg.bkv};",
        *(["    if (t_beg < part_t_beg) t_beg = part_t_beg; if (t_end > part_t_end) t_end = part_t_end;"] if split_kv is not None else []),
    ]
    if not compute_inner:
        return lines
    return lines + [
        f"    int32_t inner_beg = t_beg, k_full_end = (KV_len / {cfg.bkv}) * {cfg.bkv};",
        *([f"    const int32_t c_full = q0 + {cfg.causal_diag}, c_full_al = (c_full > 0) ? (c_full & ~({cfg.bkv} - 1)) : 0; if (c_full_al < k_full_end) k_full_end = c_full_al;"] if cfg.causal else []),
        *([f"    const int32_t w_inner_k = q0 + {cfg.bq - 1} - {cfg.window_size - 1}; if (w_inner_k > 0) {{ const int32_t wb = (w_inner_k + {cfg.bkv - 1}) / {cfg.bkv}; if (wb > inner_beg) inner_beg = wb; }}", *([f"    const int32_t w_full_hi = q0 + {cfg.window_size}, w_full_al = (w_full_hi > 0) ? (w_full_hi & ~({cfg.bkv} - 1)) : 0; if (w_full_al < k_full_end) k_full_end = w_full_al;"] if not cfg.causal else [])] if cfg.has_window else []),
        f"    int32_t inner_end = min(t_end, k_full_end / {cfg.bkv}); if (inner_end < inner_beg) inner_end = inner_beg;",
    ]


def _emit_fa_softmax_step(cfg: _FaConfig, *, is_inner: bool, sp_var: str = "sp", use_dyn_diag: bool = False, indent: str = "        ") -> list[str]:
    lines = [f"{indent}float rm0 = -1.0e30f, rm1 = -1.0e30f;\n{indent}#pragma unroll\n{indent}for (int n = 0; n < {cfg.kv_n8}; ++n) {{"]
    if is_inner and not cfg.has_softcap:
        lines.append(f"{indent}    rm0 = fmaxf(rm0, fmaxf({sp_var}.s[n][0], {sp_var}.s[n][1])); rm1 = fmaxf(rm1, fmaxf({sp_var}.s[n][2], {sp_var}.s[n][3]));")
    else:
        if not is_inner:
            lines.append(f"{indent}    const int32_t kg_a = k0 + n * 8 + tid4 * 2, kg_b = kg_a + 1;")
        diag_term = "dyn_diag" if use_dyn_diag else str(cfg.causal_diag)
        def _logit(se: str, qe: str, ke: str) -> str:
            val = f"(tanhf({se} * {fmt_f32(cfg.scale / cfg.softcap)}) * {fmt_f32(cfg.softcap * _LOG2E)})" if cfg.has_softcap else f"({se} * {fmt_f32(cfg.scale_l2)})"
            if is_inner: return val
            conds = [f"{ke} >= KV_len", *([f"{ke} >= {qe} + {diag_term}"] if cfg.causal else []), *([f"{qe} - {ke} >= {cfg.window_size}"] if cfg.has_window else []), *([f"{ke} - {qe} >= {cfg.window_size}"] if (cfg.has_window and not cfg.causal) else [])]
            return f"(({' || '.join(conds)}) ? -1.0e30f : {val})"
        lines.extend([
            f"{indent}    {sp_var}.s[n][0] = {_logit(f'{sp_var}.s[n][0]', 'qg0', 'kg_a')}; {sp_var}.s[n][1] = {_logit(f'{sp_var}.s[n][1]', 'qg0', 'kg_b')}; {sp_var}.s[n][2] = {_logit(f'{sp_var}.s[n][2]', 'qg1', 'kg_a')}; {sp_var}.s[n][3] = {_logit(f'{sp_var}.s[n][3]', 'qg1', 'kg_b')};",
            f"{indent}    rm0 = fmaxf(rm0, fmaxf({sp_var}.s[n][0], {sp_var}.s[n][1])); rm1 = fmaxf(rm1, fmaxf({sp_var}.s[n][2], {sp_var}.s[n][3]));",
        ])
    lines.extend([f"{indent}}}", *emit_xor_reduce_stmts("rm0", "max", SM120_QUAD_XOR_MASKS, indent=indent), *emit_xor_reduce_stmts("rm1", "max", SM120_QUAD_XOR_MASKS, indent=indent)])
    if is_inner and not cfg.has_softcap:
        lines.append(f"{indent}rm0 *= {fmt_f32(cfg.scale_l2)}; rm1 *= {fmt_f32(cfg.scale_l2)};")
    for rm, m, l, c0, c1 in (("rm0", "m0", "l0", "0", "1"), ("rm1", "m1", "l1", "2", "3")):
        lines.append(f"{indent}if ({rm} > -1.0e20f) {{ if ({m} <= -1.0e20f) {{ {m} = {rm}; }} else if ({rm} > {m}) {{ const float a = exp2f({m} - {rm}); {l} *= a;\n#pragma unroll\n{indent}    for (int d = 0; d < {cfg.d_n8}; ++d) {{ rO[d][{c0}] *= a; rO[d][{c1}] *= a; }} {m} = {rm}; }} }}")
    def _prob(se: str, me: str, nme: str) -> str:
        return f"exp2f(fmaf({se}, {fmt_f32(cfg.scale_l2)}, {nme}))" if (is_inner and not cfg.has_softcap) else (f"exp2f({se} - {me})" if is_inner else f"(({se} <= -1.0e20f) ? 0.0f : exp2f({se} - {me}))")
    return lines + [
        f"{indent}const float nm0 = -m0, nm1 = -m1; (void)nm0; (void)nm1; float rs0 = 0.0f, rs1 = 0.0f;\n{indent}#pragma unroll\n{indent}for (int ks = 0; ks < {cfg.kv_k16}; ++ks) {{ const int n0 = 2 * ks, n1 = 2 * ks + 1;",
        f"{indent}    const float p00 = {_prob(f'{sp_var}.s[n0][0]', 'm0', 'nm0')}, p01 = {_prob(f'{sp_var}.s[n0][1]', 'm0', 'nm0')}, p02 = {_prob(f'{sp_var}.s[n0][2]', 'm1', 'nm1')}, p03 = {_prob(f'{sp_var}.s[n0][3]', 'm1', 'nm1')};",
        f"{indent}    const float p10 = {_prob(f'{sp_var}.s[n1][0]', 'm0', 'nm0')}, p11 = {_prob(f'{sp_var}.s[n1][1]', 'm0', 'nm0')}, p12 = {_prob(f'{sp_var}.s[n1][2]', 'm1', 'nm1')}, p13 = {_prob(f'{sp_var}.s[n1][3]', 'm1', 'nm1')};",
        f"{indent}    rs0 += (p00 + p01) + (p10 + p11); rs1 += (p02 + p03) + (p12 + p13);",
        f"{indent}    {sp_var}.p[ks][0] = pack_bf16x2(p00, p01); {sp_var}.p[ks][1] = pack_bf16x2(p02, p03); {sp_var}.p[ks][2] = pack_bf16x2(p10, p11); {sp_var}.p[ks][3] = pack_bf16x2(p12, p13);",
        f"{indent}}}", *emit_xor_reduce_stmts("rs0", "sum", SM120_QUAD_XOR_MASKS, indent=indent), *emit_xor_reduce_stmts("rs1", "sum", SM120_QUAD_XOR_MASKS, indent=indent), f"{indent}l0 += rs0; l1 += rs1;",
    ]


def _emit_fa_q_stage_and_ldmatrix(swz_fn: str, *, row_step_var: str = "kv_row_step", indent: str = "    ") -> list[str]:
    return [
        f"{indent}{{ const uint16_t* gQ_cur = Q_b + static_cast<int64_t>(q0 + ld_r0) * HEAD_DIM + ld_c16 * 8; constexpr int Q_LOAD_ITERS = BQ / ROWS_PER_IT;\n{indent}    #pragma unroll\n{indent}    for (int it = 0; it < Q_LOAD_ITERS; ++it) {{ if (q0 + ld_r0 + it * ROWS_PER_IT < Q_len) cp_async_16B_u32(sK_base_u32 + static_cast<uint32_t>(it) * SMEM_IT_BYTES, gQ_cur + it * {row_step_var}); else cp_async_16B_zfill_u32(sK_base_u32 + static_cast<uint32_t>(it) * SMEM_IT_BYTES, Q_b, 0); }} }}",
        f"{indent}cp_async_commit(); cp_async_wait<0>(); __syncthreads(); uint32_t rQ[K_TILES][4]; const int q_ld_row = warp * 16 + (lane & 15), q_ld_hi = lane >> 4;",
        f"{indent}if (warp_active) {{\n#pragma unroll\n{indent}    for (int kt = 0; kt < K_TILES; ++kt) ldmatrix_x4(rQ[kt][0], rQ[kt][1], rQ[kt][2], rQ[kt][3], &sK[q_ld_row * D16 + {swz_fn}(q_ld_row, kt * 2 + q_ld_hi)]); }} __syncthreads();",
    ]


def _emit_fa_kv_cp_async_lambdas(inner_name: str, bound_name: str, zfill_ptr: str) -> list[str]:
    return [
        f"    auto {inner_name} = [&](uint32_t smem_base, const uint16_t* g_base, int64_t r_step) {{\n#pragma unroll\n        for (int it = 0; it < LOAD_ITERS; ++it) cp_async_16B_u32(smem_base + static_cast<uint32_t>(it) * SMEM_IT_BYTES, g_base + it * r_step); }};",
        f"    auto {bound_name} = [&](uint32_t smem_base, const uint16_t* g_base, int64_t r_step, int32_t r_start, int32_t r_max) {{\n#pragma unroll\n        for (int it = 0; it < LOAD_ITERS; ++it) {{ if (r_start + ld_r0 + it * ROWS_PER_IT < r_max) cp_async_16B_u32(smem_base + static_cast<uint32_t>(it) * SMEM_IT_BYTES, g_base + it * r_step); else cp_async_16B_zfill_u32(smem_base + static_cast<uint32_t>(it) * SMEM_IT_BYTES, {zfill_ptr}, 0); }} }};",
    ]


def _emit_fa_output_store(
    cfg: _FaConfig, *, batch_var: str, has_ep: bool, ep_call_suffix: str, partial_f32: bool = False,
    out_codomain: ExecCodomain = ExecCodomain.BF16, output_page: Any = None,
    head_dim_v_sym: str = "HEAD_DIM", dv_n8_sym: str = "D_N8", dv_col_off_expr: str = "0",
    total_batch_expr: str = "batch", v_gscale_expr: str = "1.0f", indent: str = "    ",
) -> list[str]:
    ln2_lit = fmt_f32(_LN2)
    num_e = f"({v_gscale_expr})" if v_gscale_expr != "1.0f" else "1.0f"
    lines = [f"{indent}const float inv_l0 = (l0 > 0.0f) ? ({num_e} / l0) : 0.0f, inv_l1 = (l1 > 0.0f) ? ({num_e} / l1) : 0.0f;"]
    if partial_f32:
        for ri, qg, mv, lv, il, c0, c1 in ((0, "qg0", "m0", "l0", "inv_l0", "0", "1"), (1, "qg1", "m1", "l1", "inv_l1", "2", "3")):
            lines.append(
                f"{indent}if ({qg} < Q_len) {{ float* row_o{ri} = O_part_b + static_cast<int64_t>({qg}) * {head_dim_v_sym};\n"
                f"{indent}    #pragma unroll\n"
                f"{indent}    for (int d = 0; d < {dv_n8_sym}; ++d) {{ const int32_t c0 = ({dv_col_off_expr}) + d * 8 + tid4 * 2; if (c0 < {head_dim_v_sym}) row_o{ri}[c0] = rO[d][{c0}] * {il}; if (c0 + 1 < {head_dim_v_sym}) row_o{ri}[c0 + 1] = rO[d][{c1}] * {il}; }}"
                f" if (tid4 == 0) LSE_part_b[{qg}] = ({lv} > 0.0f) ? ({mv} * {ln2_lit} + logf({lv})) : -__uint_as_float(0x7F800000U); }}"
            )
        return lines

    lse_guard = "dv_col_off == 0 && " if dv_col_off_expr == "dv_col_off" else ""
    if out_codomain == ExecCodomain.I8:
        tot_elems = f"(static_cast<int64_t>({total_batch_expr}) * static_cast<int64_t>(Q_len) * {head_dim_v_sym})"
        tail_off_e = emit_tail_scale_offset_c_expr(tot_elems, elem_bytes=1)
        lines.append(f"{indent}const float o_blk_sc = sm120_dyadic_inv_scale_f32(dyadic_m, dyadic_shift);")
        if output_page is None:
            lines.append(f"{indent}float* o_scales = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(O) + ({tail_off_e}));")
        lines.extend([
            f"{indent}const int64_t row_off0 = (static_cast<int64_t>({batch_var}) * Q_len + qg0) * {head_dim_v_sym};",
            f"{indent}const int64_t row_off1 = (static_cast<int64_t>({batch_var}) * Q_len + qg1) * {head_dim_v_sym};",
            f"{indent}#pragma unroll",
            f"{indent}for (int d = 0; d < {dv_n8_sym}; ++d) {{",
            f"{indent}    const int32_t c0 = ({dv_col_off_expr}) + d * 8 + tid4 * 2, c1 = c0 + 1;",
            f"{indent}    const int64_t i0 = row_off0 + c0, i1 = row_off0 + c1, i2 = row_off1 + c0, i3 = row_off1 + c1;",
            f"{indent}    const int32_t fx0 = (qg0 < Q_len && c0 < {head_dim_v_sym}) ? sm120_f32_to_fixed_i32({_ep_wrap('rO[d][0] * inv_l0', 'c0', 'i0', has_ep, ep_call_suffix)}, 16) : 0;",
            f"{indent}    const int32_t fx1 = (qg0 < Q_len && c1 < {head_dim_v_sym}) ? sm120_f32_to_fixed_i32({_ep_wrap('rO[d][1] * inv_l0', 'c1', 'i1', has_ep, ep_call_suffix)}, 16) : 0;",
            f"{indent}    const int32_t fx2 = (qg1 < Q_len && c0 < {head_dim_v_sym}) ? sm120_f32_to_fixed_i32({_ep_wrap('rO[d][2] * inv_l1', 'c0', 'i2', has_ep, ep_call_suffix)}, 16) : 0;",
            f"{indent}    const int32_t fx3 = (qg1 < Q_len && c1 < {head_dim_v_sym}) ? sm120_f32_to_fixed_i32({_ep_wrap('rO[d][3] * inv_l1', 'c1', 'i3', has_ep, ep_call_suffix)}, 16) : 0;",
            f"{indent}    const uint32_t q4 = sm120_dyadic_sr_i32x4_to_i8x4(fx0, fx1, fx2, fx3, dyadic_m, dyadic_shift + 16, prng_seed, static_cast<uint32_t>(i0));",
        ])
        for cond, iv, sh in (
            (f"qg0 < Q_len && c0 < {head_dim_v_sym}", "i0", 0),
            (f"qg0 < Q_len && c1 < {head_dim_v_sym}", "i1", 8),
            (f"qg1 < Q_len && c0 < {head_dim_v_sym}", "i2", 16),
            (f"qg1 < Q_len && c1 < {head_dim_v_sym}", "i3", 24),
        ):
            q_ex = f"static_cast<int8_t>((q4 >> {sh}U) & 0xFFU)" if sh else "static_cast<int8_t>(q4 & 0xFFU)"
            if output_page is not None:
                lines.append(f"{indent}    if ({cond}) {{")
                lines.extend(_emit_codec_page_i8_store_stmt(iv, q_ex, "o_blk_sc", output_page, indent=f"{indent}        "))
                lines.append(f"{indent}    }}")
            else:
                lines.append(f"{indent}    if ({cond}) {{ O[{iv}] = {q_ex}; if (({iv} & 63LL) == 0LL) o_scales[{iv} >> 6] = o_blk_sc; }}")
        lines.append(f"{indent}}}")
        if cfg.save_lse:
            for qg, mv, lv in (("qg0", "m0", "l0"), ("qg1", "m1", "l1")):
                lines.append(f"{indent}if ({lse_guard}{qg} < Q_len && LSE != nullptr && tid4 == 0) LSE[static_cast<int64_t>({batch_var}) * Q_len + {qg}] = ({lv} > 0.0f) ? ({mv} * {ln2_lit} + logf({lv})) : -__uint_as_float(0x7F800000U);")
        return lines

    for ri, qg, mv, lv, il, c0, c1 in ((0, "qg0", "m0", "l0", "inv_l0", "0", "1"), (1, "qg1", "m1", "l1", "inv_l1", "2", "3")):
        v0 = _ep_wrap(f"rO[d][{c0}] * {il}", "c0", f"row_off{ri} + c0", has_ep, ep_call_suffix)
        v1 = _ep_wrap(f"rO[d][{c1}] * {il}", "c0 + 1", f"row_off{ri} + c0 + 1", has_ep, ep_call_suffix)
        lse_st = f" if ({lse_guard}LSE != nullptr && tid4 == 0) LSE[static_cast<int64_t>({batch_var}) * Q_len + {qg}] = ({lv} > 0.0f) ? ({mv} * {ln2_lit} + logf({lv})) : -__uint_as_float(0x7F800000U);" if cfg.save_lse else ""
        if out_codomain == ExecCodomain.F32:
            st_body = f"if (c0 < {head_dim_v_sym}) O[row_off{ri} + c0] = {v0}; if (c0 + 1 < {head_dim_v_sym}) O[row_off{ri} + c0 + 1] = {v1};"
        else:
            st_body = f"if (c0 + 1 < {head_dim_v_sym}) *reinterpret_cast<uint32_t*>(O + row_off{ri} + c0) = pack_bf16x2({v0}, {v1}); else if (c0 < {head_dim_v_sym}) O[row_off{ri} + c0] = f32_to_bf16_rn({v0});"
        lines.append(
            f"{indent}if ({qg} < Q_len) {{ const int64_t row_off{ri} = (static_cast<int64_t>({batch_var}) * Q_len + {qg}) * {head_dim_v_sym};\n"
            f"{indent}    #pragma unroll\n"
            f"{indent}    for (int d = 0; d < {dv_n8_sym}; ++d) {{ const int32_t c0 = ({dv_col_off_expr}) + d * 8 + tid4 * 2; {st_body} }}{lse_st} }}"
        )
    return lines


def _emit_fa_standard_tile_body(cfg: _FaConfig, *, is_inner: bool, qk_fn: str, pv_fn: str, sp_var: str = "sp") -> list[str]:
    ld_v = "        load_kv_inner(sV_base_u32, gV_cur, kv_row_step);" if is_inner else "        load_kv_bound(sV_base_u32, gV_cur, kv_row_step, k0, KV_len);"
    return [
        f"        const int32_t k0 = tile * {cfg.bkv}; cp_async_wait<0>(); __syncthreads();",
        ld_v, f"        cp_async_commit(); gV_cur += kv_tile_step; union {{ float s[KV_N8][4]; uint32_t p[KV_K16][4]; }} {sp_var};",
        f"        if (warp_active) {{ {qk_fn}({sp_var}.s, rQ, sK_ld_base);", *_emit_fa_softmax_step(cfg, is_inner=is_inner, sp_var=sp_var), "        }",
        f"        cp_async_wait<0>(); __syncthreads(); if (tile + 1 < t_end) {{ if (tile + 1 >= inner_beg && tile + 1 < inner_end) load_kv_inner(sK_base_u32, gK_cur, kv_row_step); else load_kv_bound(sK_base_u32, gK_cur, kv_row_step, (tile + 1) * {cfg.bkv}, KV_len); cp_async_commit(); gK_cur += kv_tile_step; }}",
        f"        if (warp_active) {pv_fn}(rO, {sp_var}.p, sV_ld_base);",
    ]


def _emit_fa_ld_base_setup(swz_fn: str, *, dual_u: bool = False) -> list[str]:
    assigns = [f"            sK_ld_base[t4] = cvta_shared_u32(&sK[k_r_off * D16 + {swz_fn}(k_r_off, t4 * 2 + k_c_off)]);"] + (
        [f"            sU0_ld_base[t4] = cvta_shared_u32(&sU0[v_r_off * D16 + {swz_fn}(v_r_off, t4 * 2 + v_c_off)]); sU1_ld_base[t4] = cvta_shared_u32(&sU1[v_r_off * D16 + {swz_fn}(v_r_off, t4 * 2 + v_c_off)]);"]
        if dual_u else [f"            sV_ld_base[t4] = cvta_shared_u32(&sV[v_r_off * D16 + {swz_fn}(v_r_off, t4 * 2 + v_c_off)]);"]
    )
    return [
        "        uint32_t sK_ld_base[4], sU0_ld_base[4], sU1_ld_base[4];" if dual_u else "        uint32_t sK_ld_base[4], sV_ld_base[4];",
        "        const int k_mat = lane >> 3, k_r_off = (k_mat >> 1) * 8 + (lane & 7), k_c_off = k_mat & 1, v_r_off = lane & 15, v_c_off = lane >> 4;\n        #pragma unroll\n        for (int t4 = 0; t4 < 4; ++t4) {", *assigns, "        }",
    ]


def _emit_fa_3zone_loop(*, swz_fn: str, ptr_inits: list[str], first_tile_inner: str, first_tile_bound: str, advance_line: str, bound_body: list[str], inner_body: list[str], pre_ld_lines: Sequence[str] = (), dual_u: bool = False) -> list[str]:
    """Emit shared 3-zone ``[t_beg..inner_beg, inner_beg..inner_end, inner_end..t_end]`` KV loop."""
    return [
        "    if (t_beg < t_end) {", *pre_ld_lines, *_emit_fa_ld_base_setup(swz_fn, dual_u=dual_u), *ptr_inits,
        f"        if (t_beg >= inner_beg && t_beg < inner_end) {{ {first_tile_inner} }} else {{ {first_tile_bound} }} cp_async_commit(); {advance_line}",
        "        for (int32_t tile = t_beg; tile < inner_beg; ++tile) {", *bound_body, "        }",
        "        for (int32_t tile = inner_beg; tile < inner_end; ++tile) {", *inner_body, "        }",
        "        for (int32_t tile = inner_end; tile < t_end; ++tile) {", *bound_body, "        }", "    }",
    ]


def _emit_fa_common_thread_and_ro_init() -> list[str]:
    return [
        "    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3;",
        "    const int32_t qg0 = q0 + warp * 16 + gid, qg1 = qg0 + 8; const bool warp_active = (q0 + warp * 16 < Q_len); const int ld_r0 = tid / D16, ld_c16 = tid - ld_r0 * D16;",
    ]


def _emit_fa_ro_zero_init() -> list[str]:
    return ["    float rO[D_N8][4];\n    #pragma unroll\n    for (int d = 0; d < D_N8; ++d) rO[d][0] = rO[d][1] = rO[d][2] = rO[d][3] = 0.0f;\n    float m0 = -1.0e30f, m1 = -1.0e30f, l0 = 0.0f, l1 = 0.0f;"]


def _emit_fa_fwd_kernel(
    ctx: _FaFwdCtx, *, kname: str, kernel_kind: KernelKind, swz_fn_name: str, qk_fn_name: str, pv_fn_name: str,
    smem_tiles: int, params: list[tuple[str, str, str]], extra_constexprs: list[str], smem_decls: list[str],
    header_setup: list[str], main_loop_lines: list[str], batch_var: str, tile_config: tuple[tuple[str, Any], ...],
    features: list[str], partial_f32: bool = False, swizzle_bits: int | None = None,
    swizzle_base: int | None = None, swizzle_shift: int | None = None, extra_helpers: Sequence[str] = (),
    ptr_bindings: tuple[tuple[str, str, str], ...] = (), total_batch_expr: str = "batch",
) -> Sm120JitKernelSource:
    """Composable forward TC-FlashAttention kernel assembler."""
    cfg = ctx.cfg
    swz_fn_decl, swz_tag = emit_smem_swizzle_fn(swz_fn_name, _build_smem_layout(cfg.bkv, cfg.head_dim, 2, plan=ctx.plan, swizzle_bits=swizzle_bits, swizzle_base=swizzle_base, swizzle_shift=swizzle_shift))
    ep_fn, ep_suf, eff_eps = ([], "", ()) if partial_f32 else (ctx.ep_fn_lines, ctx.ep_call_suffix, ctx.eff_eps)
    helpers = [
        TC_NVRTC_PRELUDE, swz_fn_decl, *extra_helpers, *ep_fn,
        *_emit_fa_mma_fn(qk_fn_name, cfg.kv_n8, cfg.k_tiles, cfg.row16_bytes, trans_b=False, zero_init=True),
        *_emit_fa_mma_fn(pv_fn_name, cfg.d_n8, cfg.kv_k16, cfg.row16_bytes, trans_b=True, zero_init=False),
    ]
    body = [
        f"    constexpr int BQ = {cfg.bq}, BKV = {cfg.bkv}, HEAD_DIM = {cfg.head_dim}, D16 = {cfg.d16}, K_TILES = {cfg.k_tiles}, D_N8 = {cfg.d_n8}, KV_N8 = {cfg.kv_n8}, KV_K16 = {cfg.kv_k16}, ROWS_PER_IT = {cfg.rows_per_it}, LOAD_ITERS = {cfg.load_iters}; constexpr uint32_t SMEM_IT_BYTES = {cfg.smem_it_bytes}U;",
        *extra_constexprs, "    extern __shared__ u128_t smem_raw[];", *smem_decls, *header_setup, *main_loop_lines,
        *_emit_fa_output_store(
            cfg, batch_var=batch_var, has_ep=bool(ep_fn), ep_call_suffix=ep_suf, partial_f32=partial_f32,
            out_codomain=ctx.out_codomain, output_page=ctx.output_page, total_batch_expr=total_batch_expr,
        ),
    ]
    out_feats = [] if partial_f32 else _fa_out_features(ctx)
    return _emit_tc_kernel(
        kname=kname, helpers=helpers, params=params, body_stmts=body, program_kind=kernel_kind, monoid_kind=MonoidKind.ONLINE_SOFTMAX,
        tile_config=tile_config + (() if partial_f32 else (("out_codomain", ctx.out_codomain.value),)), epilogue_ops=eff_eps, threads=128, smem_bytes=smem_tiles * cfg.bkv * cfg.d16 * 16,
        features=[swz_tag if f == "__SWZ_TAG__" else f for f in features] + out_feats,
        stage_role=StageRole.TC_SPLITKV_FA_S1 if kernel_kind == KernelKind.TC_SPLITKV_FA_S1 else StageRole.TC_FA,
        output_param_names=tuple(p[1] for p in params if p[2] == "ptr" and p[1] in ("O", "O_partial", "LSE", "LSE_partial")), launch_bounds=128,
        ptr_bindings=ptr_bindings,
    )


def _emit_standard_fa_stage1(ctx: _FaFwdCtx, *, kname: str, pfx: str, split_kv: int | None, extra_helpers: Sequence[str] = (), extra_feats: Sequence[str] = (), extra_tcfg: tuple[tuple[str, Any], ...] = (), swizzle_bits: int | None = None, swizzle_base: int | None = None, swizzle_shift: int | None = None) -> Sm120JitKernelSource:
    cfg, is_skv = ctx.cfg, split_kv is not None
    swz, qk, pv = f"{pfx}_swz16", f"{pfx}_qk_mma", f"{pfx}_pv_mma"
    params: list[tuple[str, str, str]] = [
        ("const uint16_t* __restrict__ Q", "Q", "ptr"), ("const uint16_t* __restrict__ K", "K", "ptr"), ("const uint16_t* __restrict__ V", "V", "ptr"),
        *([("float* __restrict__ O_partial", "O_partial", "ptr"), ("float* __restrict__ LSE_partial", "LSE_partial", "ptr")] if is_skv else [_fa_out_ptr_param(ctx), *([("float* __restrict__ LSE", "LSE", "ptr")] if cfg.save_lse else [])]),
        ("int32_t batch", "batch", "i32"), ("int32_t Q_len", "Q_len", "i32"), ("int32_t KV_len", "KV_len", "i32"),
        *([] if is_skv else _fa_dyadic_params(ctx)), *([] if is_skv else ctx.ep_params),
    ]
    header_setup = [
        "    const int32_t q0 = static_cast<int32_t>(blockIdx.x) * BQ, sp = static_cast<int32_t>(blockIdx.y), b = static_cast<int32_t>(blockIdx.z); if (b >= batch || sp >= SPLIT_KV || q0 >= Q_len) return;" if is_skv
        else "    const int32_t q0 = static_cast<int32_t>(blockIdx.x) * BQ, b = static_cast<int32_t>(blockIdx.y); if (b >= batch || q0 >= Q_len) return;",
        *_emit_fa_common_thread_and_ro_init(),
        "    const uint16_t* Q_b = Q + static_cast<int64_t>(b) * Q_len * HEAD_DIM, *K_b = K + static_cast<int64_t>(b) * KV_len * HEAD_DIM, *V_b = V + static_cast<int64_t>(b) * KV_len * HEAD_DIM;",
        *(["    const int64_t part_bh = static_cast<int64_t>(sp) * batch + b; float* O_part_b = O_partial + part_bh * Q_len * HEAD_DIM, *LSE_part_b = LSE_partial + part_bh * Q_len;"] if is_skv else []),
        f"    const uint32_t sK_base_u32 = cvta_shared_u32(&sK[ld_r0 * D16 + {swz}(ld_r0, ld_c16)]), sV_base_u32 = cvta_shared_u32(&sV[ld_r0 * D16 + {swz}(ld_r0, ld_c16)]);",
        "    const int64_t kv_row_step = static_cast<int64_t>(ROWS_PER_IT) * HEAD_DIM, kv_tile_step = static_cast<int64_t>(BKV) * HEAD_DIM;",
        *_emit_fa_kv_cp_async_lambdas("load_kv_inner", "load_kv_bound", "K_b"),
        *([] if is_skv else _emit_fa_q_stage_and_ldmatrix(swz)), *_emit_fa_ro_zero_init(), *_emit_fa_kv_bounds(cfg, split_kv=split_kv),
    ]
    sp_v = "sp_u" if is_skv else "sp"
    main_loop = _emit_fa_3zone_loop(
        swz_fn=swz, pre_ld_lines=_emit_fa_q_stage_and_ldmatrix(swz, indent="        ") if is_skv else (),
        ptr_inits=["        const uint16_t* gK_cur = K_b + static_cast<int64_t>(t_beg * BKV + ld_r0) * HEAD_DIM + ld_c16 * 8, *gV_cur = V_b + static_cast<int64_t>(t_beg * BKV + ld_r0) * HEAD_DIM + ld_c16 * 8;"],
        first_tile_inner="load_kv_inner(sK_base_u32, gK_cur, kv_row_step);", first_tile_bound="load_kv_bound(sK_base_u32, gK_cur, kv_row_step, t_beg * BKV, KV_len);",
        advance_line="gK_cur += kv_tile_step;", bound_body=_emit_fa_standard_tile_body(cfg, is_inner=False, qk_fn=qk, pv_fn=pv, sp_var=sp_v), inner_body=_emit_fa_standard_tile_body(cfg, is_inner=True, qk_fn=qk, pv_fn=pv, sp_var=sp_v),
    )
    base_tcfg = (("bq", cfg.bq), ("bkv", cfg.bkv), ("head_dim", cfg.head_dim), ("causal", cfg.causal), ("causal_diag", cfg.causal_diag), ("window_size", cfg.window_size), ("softcap", cfg.softcap), ("scale", cfg.scale))
    return _emit_fa_fwd_kernel(
        ctx, kname=kname, kernel_kind=KernelKind.TC_SPLITKV_FA_S1 if is_skv else KernelKind.TC_FA, swz_fn_name=swz, qk_fn_name=qk, pv_fn_name=pv, smem_tiles=2, params=params,
        extra_constexprs=[f"    constexpr int SPLIT_KV = {split_kv};"] if is_skv else [], smem_decls=["    u128_t* sK = smem_raw, *sV = smem_raw + BKV * D16;"],
        header_setup=header_setup, main_loop_lines=main_loop, batch_var="b",
        tile_config=((("split_kv", split_kv),) + base_tcfg) if is_skv else (base_tcfg + (("save_lse", cfg.save_lse), *extra_tcfg)),
        features=["mma.sync.m16n8k16.bf16.qk", "mma.sync.m16n8k16.bf16.pv", "ldmatrix.m8n8.x4", "ldmatrix.m8n8.x4.trans", "cp.async.kv_double_buf", "__SWZ_TAG__", *(["empty_partition_neginf_safe", f"split_kv={split_kv}"] if is_skv else []), f"head_dim={cfg.head_dim}", f"tile={cfg.bq}x{cfg.bkv}", *_fa_guard_features(cfg), *extra_feats],
        partial_f32=is_skv, swizzle_bits=swizzle_bits, swizzle_base=swizzle_base, swizzle_shift=swizzle_shift, extra_helpers=extra_helpers,
        ptr_bindings=(("Q", "in_edge", "0"), ("K", "in_edge", "1"), ("V", "in_edge", "2"), ("O_partial", "scratch_out", "splitkv_partial"), ("LSE_partial", "scratch_out", "splitkv_lse")) if is_skv else (),
    )


def _emit_nvfp4_paged_fa_kernel(
    ctx: _FaFwdCtx, *, prog: TileMonoidProgram | None, kname: str, eff_ps: int, eff_hq: int, eff_hkv: int,
    q_codomain: ExecCodomain, shared_kv_pool: bool, v_dim_offset: int, index_gather: IndexGatherSpec | None,
    explicit_causal_diag: int | None, swizzle_bits: int | None, swizzle_base: int | None, swizzle_shift: int | None,
) -> Sm120JitKernelSource:
    """SM 120 native NVFP4 (FP4 E2M1 + UE4M3/16) indexed paged-gather FlashAttention kernel."""
    cfg = ctx.cfg
    if cfg.bq != 64 or cfg.bkv != 64:
        raise ValueError(f"SM 120 NVFP4 paged FlashAttention requires bq=64, bkv=64, got bq={cfg.bq}, bkv={cfg.bkv}")
    if shared_kv_pool and (v_dim_offset < 0 or (v_dim_offset % 16) != 0):
        raise ValueError(f"shared_kv_pool requires v_dim_offset >= 0 and divisible by 16, got {v_dim_offset}")
    gqa_ratio = eff_hq // eff_hkv
    dk, dv = cfg.head_dim, cfg.head_dim_v
    dk_pad = ((dk + 63) // 64) * 64
    dk_k64, dk_v4, dk_g16, dk_bytes = dk_pad // 64, dk_pad // 32, dk // 16, dk // 2
    dv_tile = min(128, ((dv + 15) // 16) * 16)
    dv_tiles = (dv + dv_tile - 1) // dv_tile
    dv_n8, dv_g16, dv_tile_bytes = dv_tile // 8, dv_tile // 16, dv_tile // 2
    dv_raw_stride = dv_tile_bytes + 4
    kv_head_stride = int(index_gather.kv_head_stride) if (index_gather is not None and int(index_gather.kv_head_stride) > 0) else eff_ps
    if shared_kv_pool:
        shared_row_elems = max(dk, v_dim_offset + dv)
        k_row_bytes, k_row_sf = shared_row_elems // 2, shared_row_elems // 16
        v_row_bytes, v_row_sf = shared_row_elems // 2, shared_row_elems // 16
        v_byte_off, v_sf_off = v_dim_offset // 2, v_dim_offset // 16
    else:
        k_row_bytes, k_row_sf = dk // 2, dk // 16
        v_row_bytes, v_row_sf = dv // 2, dv // 16
        v_byte_off, v_sf_off = 0, 0

    ig_enabled = index_gather is not None
    ig_ctx_len = int(index_gather.ctx_len) if ig_enabled else 0
    ig_has_self = 1 if (ig_enabled and index_gather.has_self_kv) else 0
    ig_topo_id = int(index_gather.topology_id) if ig_enabled else 0
    ig_blk_sz = max(1, int(index_gather.block_size)) if ig_enabled else 1
    ig_sub_blk_sz = max(1, int(index_gather.sub_block_size)) if ig_enabled else 1
    ig_k_base = int(index_gather.k_base) if ig_enabled else 0
    ig_has_valid = bool(ig_enabled and index_gather.ctx_valid_name)

    swz_fn_decl, swz_tag = emit_smem_swizzle_fn(
        "tc_nv4fa_swz",
        _build_smem_layout(64, dk_pad // 2, 1, plan=ctx.plan, swizzle_bits=swizzle_bits, swizzle_base=swizzle_base, swizzle_shift=swizzle_shift),
    )

    q_ptr_decl = {
        ExecCodomain.FP4: "const uint8_t* __restrict__ Q",
        ExecCodomain.I8: "const int8_t* __restrict__ Q",
        ExecCodomain.BF16: "const uint16_t* __restrict__ Q",
    }[q_codomain]
    params: list[tuple[str, str, str]] = [(q_ptr_decl, "Q", "ptr")]
    pbinds: list[tuple[str, str, str]] = [("Q", "in_edge", "0")]
    in_idx = 1
    if shared_kv_pool:
        params.extend([
            ("const uint8_t* __restrict__ KV_cache", "KV_cache", "ptr"),
            ("const int32_t* __restrict__ block_tables", "block_tables", "ptr"),
            ("const int32_t* __restrict__ seq_lens", "seq_lens", "ptr"),
            ("const uint8_t* __restrict__ KV_scale", "KV_scale", "ptr"),
            ("const float* __restrict__ kv_gscale", "kv_gscale", "ptr"),
        ])
        for nm in ("KV_cache", "block_tables", "seq_lens", "KV_scale", "kv_gscale"):
            pbinds.append((nm, "in_edge", str(in_idx))); in_idx += 1
    else:
        params.extend([
            ("const uint8_t* __restrict__ K_cache", "K_cache", "ptr"),
            ("const uint8_t* __restrict__ V_cache", "V_cache", "ptr"),
            ("const int32_t* __restrict__ block_tables", "block_tables", "ptr"),
            ("const int32_t* __restrict__ seq_lens", "seq_lens", "ptr"),
            ("const uint8_t* __restrict__ K_scale", "K_scale", "ptr"),
            ("const uint8_t* __restrict__ V_scale", "V_scale", "ptr"),
            ("const float* __restrict__ k_gscale", "k_gscale", "ptr"),
            ("const float* __restrict__ v_gscale", "v_gscale", "ptr"),
        ])
        for nm in ("K_cache", "V_cache", "block_tables", "seq_lens", "K_scale", "V_scale", "k_gscale", "v_gscale"):
            pbinds.append((nm, "in_edge", str(in_idx))); in_idx += 1
    if ig_enabled:
        params.append(("const int32_t* __restrict__ ctx_idx", "ctx_idx", "ptr"))
        pbinds.append(("ctx_idx", "in_edge", str(in_idx))); in_idx += 1
        params.append(("const uint8_t* __restrict__ ctx_valid", "ctx_valid", "ptr"))
        pbinds.append(("ctx_valid", "in_edge", str(in_idx))); in_idx += 1
    if q_codomain == ExecCodomain.FP4:
        params.extend([("const uint8_t* __restrict__ Q_scale", "Q_scale", "ptr"), ("const float* __restrict__ q_gscale", "q_gscale", "ptr")])
        pbinds.extend([("Q_scale", "in_edge", str(in_idx)), ("q_gscale", "in_edge", str(in_idx + 1))]); in_idx += 2
    elif q_codomain == ExecCodomain.I8:
        params.append(("const float* __restrict__ q_gscale", "q_gscale", "ptr"))
        pbinds.append(("q_gscale", "in_edge", str(in_idx))); in_idx += 1
    params.append(_fa_out_ptr_param(ctx))
    pbinds.append(("O", "out_edge", "0"))
    if cfg.save_lse:
        params.append(("float* __restrict__ LSE", "LSE", "ptr"))
        pbinds.append(("LSE", "out_edge", "1"))
    params.extend([
        ("int32_t batch_seqs", "batch_seqs", "i32"),
        ("int32_t Q_len", "Q_len", "i32"),
        ("int32_t max_pages", "max_pages", "i32"),
        *_fa_dyadic_params(ctx),
        *ctx.ep_params,
    ])
    for i, (_, pn, ct) in enumerate(ctx.ep_params):
        if ct == "ptr":
            pbinds.append((pn, "ep_in", str(i)))

    k_cache_sym = "KV_cache" if shared_kv_pool else "K_cache"
    v_cache_sym = "KV_cache" if shared_kv_pool else "V_cache"
    k_scale_sym = "KV_scale" if shared_kv_pool else "K_scale"
    v_scale_sym = "KV_scale" if shared_kv_pool else "V_scale"
    k_gs_expr = "((kv_gscale != nullptr) ? kv_gscale[0] : 1.0f)" if shared_kv_pool else "((k_gscale != nullptr) ? k_gscale[0] : 1.0f)"
    v_gs_expr = "((kv_gscale != nullptr) ? kv_gscale[0] : 1.0f)" if shared_kv_pool else "((v_gscale != nullptr) ? v_gscale[0] : 1.0f)"
    q_gs_expr = "((q_gscale != nullptr) ? q_gscale[0] : 1.0f)" if q_codomain in (ExecCodomain.FP4, ExecCodomain.I8) else "1.0f"

    if q_codomain == ExecCodomain.FP4:
        q_stage_inner = [
            "            const int64_t qr_i = static_cast<int64_t>(b_flat) * Q_len + (q0 + r);",
            "            const uint8_t* sq_p = Q + qr_i * DK_BYTES + g * 8;",
            "            *reinterpret_cast<uint32_t*>(dst_8b) = *reinterpret_cast<const uint32_t*>(sq_p);",
            "            *reinterpret_cast<uint32_t*>(dst_8b + 4) = *reinterpret_cast<const uint32_t*>(sq_p + 4);",
            "            *dst_sf = Q_scale[qr_i * DK_G16 + g];",
        ]
    elif q_codomain == ExecCodomain.I8:
        q_stage_inner = [
            "            const int64_t qr_i = static_cast<int64_t>(b_flat) * Q_len + (q0 + r);",
            "            const int8_t* sq_p = Q + qr_i * HEAD_DIM_K + g * 16;",
            "            int8_t qv[16]; uint8_t amax_i8 = 0U;",
            "            #pragma unroll\n            for (int i = 0; i < 16; ++i) { const int8_t x = sq_p[i]; qv[i] = x; const uint8_t ax = static_cast<uint8_t>((x < 0) ? -static_cast<int32_t>(x) : static_cast<int32_t>(x)); if (ax > amax_i8) amax_i8 = ax; }",
            "            const uint32_t s_sh = sm120_i8_amax_to_e2m1_shift(amax_i8);",
            "            #pragma unroll\n            for (int p = 0; p < 8; ++p) dst_8b[p] = sm120_i8x2_to_e2m1x2_shifted(qv[2 * p], qv[2 * p + 1], s_sh);",
            "            uint8_t s_xor = 0U; *dst_sf = (amax_i8 == 0U) ? 0U : sm120_f32_bits_to_ue4m3_signed(0x3F800000U, s_sh, s_xor);",
        ]
    else:
        q_stage_inner = [
            "            const int64_t qr_i = static_cast<int64_t>(b_flat) * Q_len + (q0 + r);",
            "            const uint16_t* sq_p = Q + qr_i * HEAD_DIM_K + g * 16;",
            "            float qf[16]; float amax_q = 0.0f;",
            "            #pragma unroll\n            for (int i = 0; i < 16; ++i) { const float v = bf16_to_f32(sq_p[i]); qf[i] = v; amax_q = fmaxf(amax_q, fabsf(v)); }",
            "            uint8_t sf_q = (amax_q > 0.0f) ? f32_to_ue4m3_rn(amax_q * 0.1666666716337204f) : 0U;",
            "            if (amax_q > 0.0f && sf_q == 0U) sf_q = 1U;",
            "            const float inv_q = (sf_q != 0U) ? (1.0f / ue4m3_to_f32_u(sf_q)) : 0.0f;",
            "            #pragma unroll\n            for (int p = 0; p < 8; ++p) dst_8b[p] = pack_e2m1x2_rn(qf[2 * p] * inv_q, qf[2 * p + 1] * inv_q);",
            "            *dst_sf = sf_q;",
        ]

    c_hi_expr = f"(q_idx + {int(explicit_causal_diag)})" if explicit_causal_diag is not None else "(q_abs + 1)"
    valid_lines: list[str] = [
        "    auto is_valid_kv = [&](int32_t q_idx, int32_t slot, int32_t pos) -> bool {",
        "        if (q_idx >= Q_len || slot >= total_slots || pos < 0 || pos >= seq_len) return false;",
        "        const int32_t q_abs = q_base + q_idx; (void)q_abs;",
    ]
    if ig_enabled:
        valid_lines.append("        if (slot < ctx_len) {")
        if cfg.causal:
            valid_lines.append(f"            if (pos >= {c_hi_expr}) return false;")
        if cfg.has_window:
            valid_lines.append(f"            if (q_abs - pos >= {cfg.window_size}) return false;")
            if not cfg.causal:
                valid_lines.append(f"            if (pos - q_abs >= {cfg.window_size}) return false;")
        valid_lines.append("            return true;")
        valid_lines.append("        }")
        if ig_has_self:
            valid_lines.extend([
                "        const int32_t local = slot - ctx_len;",
                f"        const int32_t q_blk = q_idx / {ig_blk_sz}, q_sl = q_idx - q_blk * {ig_blk_sz};",
                f"        const int32_t k_blk = local / {ig_blk_sz}, k_sl = local - k_blk * {ig_blk_sz};",
                "        if (k_blk != q_blk) return false;",
            ])
            if ig_topo_id == 1:
                valid_lines.append("        if (k_sl > q_sl) return false;")
            elif ig_topo_id == 2:
                valid_lines.append(f"        if ((k_sl / {ig_sub_blk_sz}) > (q_sl / {ig_sub_blk_sz})) return false;")
            if cfg.has_window:
                valid_lines.append(f"        if (q_abs - pos >= {cfg.window_size}) return false;")
            valid_lines.append("        return true;")
        else:
            valid_lines.append("        return false;")
    else:
        if cfg.causal:
            valid_lines.append(f"        if (pos >= {c_hi_expr}) return false;")
        if cfg.has_window:
            valid_lines.append(f"        if (q_abs - pos >= {cfg.window_size}) return false;")
            if not cfg.causal:
                valid_lines.append(f"        if (pos - q_abs >= {cfg.window_size}) return false;")
        valid_lines.append("        return true;")
    valid_lines.append("    };")

    if ig_enabled:
        slot_pos_lines = [
            "            if (tid < 64) {",
            "                const int32_t slot = k0 + tid; int32_t pos = -1;",
            "                if (slot < total_slots) {",
            "                    if (slot < ctx_len) {",
            "                        const int64_t ci = ctx_base + slot;",
            f"                        pos = ctx_idx[ci] + {ig_k_base};",
            *(["                        if (ctx_valid != nullptr && ctx_valid[ci] == 0U) pos = -1;"] if ig_has_valid else ["                        if (ctx_valid != nullptr && ctx_valid[ci] == 0U) pos = -1;"]),
            "                    } else {",
            "                        pos = q_base + (slot - ctx_len);",
            "                    }",
            "                }",
            "                sSlotPos[tid] = pos;",
            "            }",
        ]
        tile_bounds_lines = [
            f"    const int32_t ctx_len = ({ig_ctx_len} > 0) ? {ig_ctx_len} : seq_len;",
            "    const int32_t self_avail = (seq_len > ctx_len) ? (seq_len - ctx_len) : 0;",
            f"    const int32_t total_slots = {ig_has_self} ? (ctx_len + ((Q_len < self_avail) ? Q_len : self_avail)) : ctx_len;",
            "    const int64_t ctx_base = static_cast<int64_t>(b_seq) * ctx_len;",
            "    const int32_t t_beg = 0, t_end = (total_slots + 63) / 64;",
        ]
    else:
        slot_pos_lines = [
            "            if (tid < 64) { const int32_t slot = k0 + tid; sSlotPos[tid] = (slot < total_slots) ? slot : -1; }",
        ]
        c_end_e = f"(q0 + 63 + {int(explicit_causal_diag)})" if explicit_causal_diag is not None else "(q_base + q0 + 64)"
        tile_bounds_lines = [
            "    const int32_t total_slots = seq_len;",
            "    int32_t k_beg = 0, k_end = total_slots;",
            *([f"    const int32_t c_end = {c_end_e}; if (c_end < k_end) k_end = (c_end > 0) ? c_end : 0;"] if cfg.causal else []),
            *([f"    const int32_t w_lo = q_base + q0 - {cfg.window_size - 1}; if (w_lo > k_beg) k_beg = w_lo;", *([f"    const int32_t w_hi = q_base + q0 + {63 + cfg.window_size}; if (w_hi < k_end) k_end = w_hi;"] if not cfg.causal else [])] if cfg.has_window else []),
            "    const int32_t t_beg = k_beg / 64, t_end = (k_end + 63) / 64;",
        ]

    logit_expr = (
        f"(tanhf(s_raw * eff_s_inv_cap) * {fmt_f32(cfg.softcap * _LOG2E)})"
        if cfg.has_softcap else "(s_raw * eff_scale_l2)"
    )

    smem_bytes = (((64 * dk_v4 * 16) + (64 * dk_k64 * 4) + 256 + (dv_tile * 2 * 16) + (64 * dv_raw_stride) + (64 * dv_g16) + 15) // 16) * 16

    body = [
        f"    constexpr int HEAD_DIM_K = {dk}, HEAD_DIM_V = {dv}, DK_PAD = {dk_pad}, DK_K64 = {dk_k64}, DK_V4 = {dk_v4}, DK_G16 = {dk_g16}, DK_BYTES = {dk_bytes};",
        f"    constexpr int DV_TILE = {dv_tile}, DV_TILES = {dv_tiles}, DV_N8 = {dv_n8}, DV_G16 = {dv_g16}, DV_RAW_STRIDE = {dv_raw_stride};",
        f"    constexpr int PAGE_SIZE = {eff_ps}, KV_HEAD_STRIDE = {kv_head_stride}, NUM_Q_HEADS = {eff_hq}, NUM_KV_HEADS = {eff_hkv}, GQA_RATIO = {gqa_ratio};",
        f"    constexpr int K_ROW_BYTES = {k_row_bytes}, K_ROW_SF = {k_row_sf}, V_ROW_BYTES = {v_row_bytes}, V_ROW_SF = {v_row_sf}, V_BYTE_OFF = {v_byte_off}, V_SF_OFF = {v_sf_off};",
        "    extern __shared__ u128_t smem_raw[];",
        "    u128_t* sQK_u128 = smem_raw;",
        "    uint32_t* sSFQK = reinterpret_cast<uint32_t*>(sQK_u128 + 64 * DK_V4);",
        "    int32_t* sSlotPos = reinterpret_cast<int32_t*>(sSFQK + 64 * DK_K64);",
        "    u128_t* sV_T = reinterpret_cast<u128_t*>(sSlotPos + 64);",
        "    uint8_t* sV_raw = reinterpret_cast<uint8_t*>(sV_T + DV_TILE * 2);",
        "    uint8_t* sV_sf = sV_raw + 64 * DV_RAW_STRIDE;",
        "    const int32_t q0 = static_cast<int32_t>(blockIdx.x) * 64, b_flat = static_cast<int32_t>(blockIdx.y), b_seq = b_flat / NUM_Q_HEADS, h_kv = (b_flat - b_seq * NUM_Q_HEADS) / GQA_RATIO;",
        "    if (b_seq >= batch_seqs || q0 >= Q_len) return;",
        "    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3;",
        "    const int32_t qg0 = q0 + warp * 16 + gid, qg1 = qg0 + 8; const bool warp_active = (q0 + warp * 16 < Q_len);",
        "    const int32_t sl_raw = seq_lens[b_seq], seq_len = (sl_raw > 0) ? sl_raw : 0;",
        "    const int32_t q_base = (seq_len >= Q_len) ? (seq_len - Q_len) : 0;",
        "    const int32_t* bt = block_tables + static_cast<int64_t>(b_seq) * max_pages;",
        f"    const float q_gs = {q_gs_expr}, k_gs = {k_gs_expr}, v_gs = {v_gs_expr};",
        f"    const float eff_scale = {fmt_f32(cfg.scale)} * q_gs * k_gs;",
        f"    const float eff_scale_l2 = eff_scale * {fmt_f32(_LOG2E)}; (void)eff_scale_l2;",
        *([f"    const float eff_s_inv_cap = eff_scale * {fmt_f32(1.0 / cfg.softcap)};"] if cfg.has_softcap else []),
        *tile_bounds_lines,
        *valid_lines,
        "    for (int blk = tid; blk < 64 * (DK_K64 * 4); blk += 128) {",
        "        const int r = blk / (DK_K64 * 4), g = blk - r * (DK_K64 * 4);",
        "        const int c_v4 = g >> 1, half_v4 = g & 1;",
        "        uint8_t* dst_8b = reinterpret_cast<uint8_t*>(&sQK_u128[r * DK_V4 + tc_nv4fa_swz(r, c_v4)]) + half_v4 * 8;",
        "        uint8_t* dst_sf = reinterpret_cast<uint8_t*>(&sSFQK[r * DK_K64 + (g >> 2)]) + (g & 3);",
        "        if (q0 + r < Q_len && g < DK_G16) {",
        *q_stage_inner,
        "        } else {",
        "            *reinterpret_cast<uint32_t*>(dst_8b) = 0U; *reinterpret_cast<uint32_t*>(dst_8b + 4) = 0U; *dst_sf = 0U;",
        "        }",
        "    }",
        "    __syncthreads();",
        "    uint32_t rQ[DK_K64][4], rSFQ[DK_K64];",
        "    if (warp_active) {",
        "        const int q_ar = warp * 16 + (lane & 15), q_sf_r = warp * 16 + gid + (tid4 & 1) * 8;",
        "        #pragma unroll\n        for (int kk = 0; kk < DK_K64; ++kk) {",
        "            const int ac16 = kk * 2 + ((lane >> 4) & 1);",
        "            ldmatrix_x4(rQ[kk][0], rQ[kk][1], rQ[kk][2], rQ[kk][3], &sQK_u128[q_ar * DK_V4 + tc_nv4fa_swz(q_ar, ac16)]);",
        "            rSFQ[kk] = sSFQK[q_sf_r * DK_K64 + kk];",
        "        }",
        "    }",
        "    __syncthreads();",
        "    for (int dv_blk = static_cast<int>(blockIdx.z); dv_blk < DV_TILES; dv_blk += static_cast<int>(gridDim.z)) {",
        "        const int32_t dv_col_off = dv_blk * DV_TILE;",
        "        float rO[DV_N8][4];\n        #pragma unroll\n        for (int d = 0; d < DV_N8; ++d) rO[d][0] = rO[d][1] = rO[d][2] = rO[d][3] = 0.0f;",
        "        float m0 = -1.0e30f, m1 = -1.0e30f, l0 = 0.0f, l1 = 0.0f;",
        "        for (int32_t tile = t_beg; tile < t_end; ++tile) {",
        "            const int32_t k0 = tile * 64;",
        *slot_pos_lines,
        "            __syncthreads();",
        "            for (int blk = tid; blk < 64 * (DK_K64 * 4); blk += 128) {",
        "                const int t = blk / (DK_K64 * 4), g = blk - t * (DK_K64 * 4);",
        "                const int c_v4 = g >> 1, half_v4 = g & 1;",
        "                uint8_t* dst_8b = reinterpret_cast<uint8_t*>(&sQK_u128[t * DK_V4 + tc_nv4fa_swz(t, c_v4)]) + half_v4 * 8;",
        "                uint8_t* dst_sf = reinterpret_cast<uint8_t*>(&sSFQK[t * DK_K64 + (g >> 2)]) + (g & 3);",
        "                const int32_t pos = sSlotPos[t];",
        "                if (pos >= 0 && pos < seq_len && g < DK_G16) {",
        "                    const int32_t pg = pos / PAGE_SIZE, poff = pos - pg * PAGE_SIZE;",
        "                    const int64_t tok = (static_cast<int64_t>(bt[pg]) * NUM_KV_HEADS + h_kv) * KV_HEAD_STRIDE + poff;",
        f"                    const uint8_t* src_k = {k_cache_sym} + tok * K_ROW_BYTES + g * 8;",
        "                    *reinterpret_cast<uint32_t*>(dst_8b) = *reinterpret_cast<const uint32_t*>(src_k);",
        "                    *reinterpret_cast<uint32_t*>(dst_8b + 4) = *reinterpret_cast<const uint32_t*>(src_k + 4);",
        f"                    *dst_sf = {k_scale_sym}[tok * K_ROW_SF + g];",
        "                } else {",
        "                    *reinterpret_cast<uint32_t*>(dst_8b) = 0U; *reinterpret_cast<uint32_t*>(dst_8b + 4) = 0U; *dst_sf = 0U;",
        "                }",
        "            }",
        "            for (int blk = tid; blk < 64 * DV_G16; blk += 128) {",
        "                const int t = blk / DV_G16, g = blk - t * DV_G16;",
        "                const int32_t pos = sSlotPos[t];",
        "                uint8_t* dst_v = sV_raw + t * DV_RAW_STRIDE + g * 8;",
        "                if (pos >= 0 && pos < seq_len && (dv_col_off + g * 16) < HEAD_DIM_V) {",
        "                    const int32_t pg = pos / PAGE_SIZE, poff = pos - pg * PAGE_SIZE;",
        "                    const int64_t tok = (static_cast<int64_t>(bt[pg]) * NUM_KV_HEADS + h_kv) * KV_HEAD_STRIDE + poff;",
        f"                    const uint8_t* src_v = {v_cache_sym} + tok * V_ROW_BYTES + V_BYTE_OFF + (dv_col_off >> 1) + g * 8;",
        "                    *reinterpret_cast<uint32_t*>(dst_v) = *reinterpret_cast<const uint32_t*>(src_v);",
        "                    *reinterpret_cast<uint32_t*>(dst_v + 4) = *reinterpret_cast<const uint32_t*>(src_v + 4);",
        f"                    sV_sf[t * DV_G16 + g] = {v_scale_sym}[tok * V_ROW_SF + V_SF_OFF + (dv_col_off >> 4) + g];",
        "                } else {",
        "                    *reinterpret_cast<uint32_t*>(dst_v) = 0U; *reinterpret_cast<uint32_t*>(dst_v + 4) = 0U; sV_sf[t * DV_G16 + g] = 0U;",
        "                }",
        "            }",
        "            __syncthreads();",
        "            if (tid < DV_TILE) {",
        "                const int d = tid, col_byte = d >> 1, nib_sh = (d & 1) << 2;",
        "                #pragma unroll\n                for (int w = 0; w < 8; ++w) {",
        "                    uint32_t pack = 0U;",
        "                    #pragma unroll\n                    for (int i = 0; i < 8; ++i) {",
        "                        const uint32_t nb = (static_cast<uint32_t>(sV_raw[(w * 8 + i) * DV_RAW_STRIDE + col_byte]) >> nib_sh) & 0xFU;",
        "                        pack |= nb << (i * 4);",
        "                    }",
        "                    reinterpret_cast<uint32_t*>(&sV_T[d * 2 + ((w >> 2) ^ (d & 1))])[w & 3] = pack;",
        "                }",
        "            }",
        "            __syncthreads();",
        "            if (warp_active) {",
        "                float rS[8][4];\n                #pragma unroll\n                for (int n = 0; n < 8; ++n) rS[n][0] = rS[n][1] = rS[n][2] = rS[n][3] = 0.0f;",
        "                #pragma unroll\n                for (int kk = 0; kk < DK_K64; ++kk) {",
        "                    #pragma unroll\n                    for (int np = 0; np < 4; ++np) {",
        "                        const int br = np * 16 + ((lane & 7) | ((lane & 16) >> 1)), bc16 = kk * 2 + ((lane >> 3) & 1);",
        "                        uint32_t b0, b1, b2, b3;",
        "                        ldmatrix_x4(b0, b1, b2, b3, &sQK_u128[br * DK_V4 + tc_nv4fa_swz(br, bc16)]);",
        "                        const uint32_t sfb0 = sSFQK[(np * 16 + gid) * DK_K64 + kk], sfb1 = sSFQK[(np * 16 + 8 + gid) * DK_K64 + kk];",
        "                        mma_nvfp4_e2m1_m16n8k64(rS[2 * np][0], rS[2 * np][1], rS[2 * np][2], rS[2 * np][3], rQ[kk][0], rQ[kk][1], rQ[kk][2], rQ[kk][3], b0, b1, rSFQ[kk], sfb0);",
        "                        mma_nvfp4_e2m1_m16n8k64(rS[2 * np + 1][0], rS[2 * np + 1][1], rS[2 * np + 1][2], rS[2 * np + 1][3], rQ[kk][0], rQ[kk][1], rQ[kk][2], rQ[kk][3], b2, b3, rSFQ[kk], sfb1);",
        "                    }",
        "                }",
        "                float rm0 = -1.0e30f, rm1 = -1.0e30f;",
        "                #pragma unroll\n                for (int n = 0; n < 8; ++n) {",
        "                    const int loc_a = n * 8 + tid4 * 2, loc_b = loc_a + 1;",
        "                    const int32_t sl_a = k0 + loc_a, sl_b = k0 + loc_b, pa = sSlotPos[loc_a], pb = sSlotPos[loc_b];",
        f"                    {{ const float s_raw = rS[n][0]; rS[n][0] = is_valid_kv(qg0, sl_a, pa) ? {logit_expr} : -1.0e30f; }}",
        f"                    {{ const float s_raw = rS[n][1]; rS[n][1] = is_valid_kv(qg0, sl_b, pb) ? {logit_expr} : -1.0e30f; }}",
        f"                    {{ const float s_raw = rS[n][2]; rS[n][2] = is_valid_kv(qg1, sl_a, pa) ? {logit_expr} : -1.0e30f; }}",
        f"                    {{ const float s_raw = rS[n][3]; rS[n][3] = is_valid_kv(qg1, sl_b, pb) ? {logit_expr} : -1.0e30f; }}",
        "                    rm0 = fmaxf(rm0, fmaxf(rS[n][0], rS[n][1])); rm1 = fmaxf(rm1, fmaxf(rS[n][2], rS[n][3]));",
        "                }",
        *emit_xor_reduce_stmts("rm0", "max", SM120_QUAD_XOR_MASKS, indent="                "),
        *emit_xor_reduce_stmts("rm1", "max", SM120_QUAD_XOR_MASKS, indent="                "),
        "                if (rm0 > -1.0e20f) { if (m0 <= -1.0e20f) { m0 = rm0; } else if (rm0 > m0) { const float a = exp2f(m0 - rm0); l0 *= a;\n#pragma unroll\n                    for (int d = 0; d < DV_N8; ++d) { rO[d][0] *= a; rO[d][1] *= a; } m0 = rm0; } }",
        "                if (rm1 > -1.0e20f) { if (m1 <= -1.0e20f) { m1 = rm1; } else if (rm1 > m1) { const float a = exp2f(m1 - rm1); l1 *= a;\n#pragma unroll\n                    for (int d = 0; d < DV_N8; ++d) { rO[d][2] *= a; rO[d][3] *= a; } m1 = rm1; } }",
        "                float rP[8][4]; float rs0 = 0.0f, rs1 = 0.0f;",
        "                #pragma unroll\n                for (int n = 0; n < 8; ++n) {",
        "                    const float p0 = (rS[n][0] <= -1.0e20f) ? 0.0f : exp2f(rS[n][0] - m0);",
        "                    const float p1 = (rS[n][1] <= -1.0e20f) ? 0.0f : exp2f(rS[n][1] - m0);",
        "                    const float p2 = (rS[n][2] <= -1.0e20f) ? 0.0f : exp2f(rS[n][2] - m1);",
        "                    const float p3 = (rS[n][3] <= -1.0e20f) ? 0.0f : exp2f(rS[n][3] - m1);",
        "                    rP[n][0] = p0; rP[n][1] = p1; rP[n][2] = p2; rP[n][3] = p3;",
        "                    rs0 += p0 + p1; rs1 += p2 + p3;",
        "                }",
        *emit_xor_reduce_stmts("rs0", "sum", SM120_QUAD_XOR_MASKS, indent="                "),
        *emit_xor_reduce_stmts("rs1", "sum", SM120_QUAD_XOR_MASKS, indent="                "),
        "                l0 += rs0; l1 += rs1;",
        "                const int qbase = lane & ~3; const uint32_t t4_sh = static_cast<uint32_t>(tid4) << 3U;",
        "                #pragma unroll\n                for (int g = 0; g < DV_G16; ++g) {",
        "                    if (dv_col_off + g * 16 >= HEAD_DIM_V) continue;",
        "                    uint8_t pb0[8], pb1[8], sf0[4], sf1[4];",
        "                    #pragma unroll\n                    for (int bk = 0; bk < 4; ++bk) {",
        "                        const int n0 = 2 * bk, n1 = n0 + 1;",
        "                        const float v0a = ue4m3_to_f32_u(sV_sf[(n0 * 8 + tid4 * 2) * DV_G16 + g]);",
        "                        const float v0b = ue4m3_to_f32_u(sV_sf[(n0 * 8 + tid4 * 2 + 1) * DV_G16 + g]);",
        "                        const float v1a = ue4m3_to_f32_u(sV_sf[(n1 * 8 + tid4 * 2) * DV_G16 + g]);",
        "                        const float v1b = ue4m3_to_f32_u(sV_sf[(n1 * 8 + tid4 * 2 + 1) * DV_G16 + g]);",
        "                        const float t0_00 = rP[n0][0] * v0a, t0_01 = rP[n0][1] * v0b, t0_10 = rP[n1][0] * v1a, t0_11 = rP[n1][1] * v1b;",
        "                        const float t1_00 = rP[n0][2] * v0a, t1_01 = rP[n0][3] * v0b, t1_10 = rP[n1][2] * v1a, t1_11 = rP[n1][3] * v1b;",
        "                        float am0 = fmaxf(fmaxf(fabsf(t0_00), fabsf(t0_01)), fmaxf(fabsf(t0_10), fabsf(t0_11)));",
        "                        float am1 = fmaxf(fmaxf(fabsf(t1_00), fabsf(t1_01)), fmaxf(fabsf(t1_10), fabsf(t1_11)));",
        *emit_xor_reduce_stmts("am0", "max", SM120_QUAD_XOR_MASKS, indent="                        "),
        *emit_xor_reduce_stmts("am1", "max", SM120_QUAD_XOR_MASKS, indent="                        "),
        "                        uint8_t s0 = (am0 > 0.0f) ? f32_to_ue4m3_rn(am0 * 0.1666666716337204f) : 0U; if (am0 > 0.0f && s0 == 0U) s0 = 1U;",
        "                        uint8_t s1 = (am1 > 0.0f) ? f32_to_ue4m3_rn(am1 * 0.1666666716337204f) : 0U; if (am1 > 0.0f && s1 == 0U) s1 = 1U;",
        "                        const float inv0 = (s0 != 0U) ? (1.0f / ue4m3_to_f32_u(s0)) : 0.0f, inv1 = (s1 != 0U) ? (1.0f / ue4m3_to_f32_u(s1)) : 0.0f;",
        "                        sf0[bk] = s0; sf1[bk] = s1;",
        "                        pb0[n0] = pack_e2m1x2_rn(t0_00 * inv0, t0_01 * inv0); pb0[n1] = pack_e2m1x2_rn(t0_10 * inv0, t0_11 * inv0);",
        "                        pb1[n0] = pack_e2m1x2_rn(t1_00 * inv1, t1_01 * inv1); pb1[n1] = pack_e2m1x2_rn(t1_10 * inv1, t1_11 * inv1);",
        "                    }",
        "                    const uint32_t w0_lo = static_cast<uint32_t>(pb0[0]) | (static_cast<uint32_t>(pb0[1]) << 8U) | (static_cast<uint32_t>(pb0[2]) << 16U) | (static_cast<uint32_t>(pb0[3]) << 24U);",
        "                    const uint32_t w0_hi = static_cast<uint32_t>(pb0[4]) | (static_cast<uint32_t>(pb0[5]) << 8U) | (static_cast<uint32_t>(pb0[6]) << 16U) | (static_cast<uint32_t>(pb0[7]) << 24U);",
        "                    const uint32_t w1_lo = static_cast<uint32_t>(pb1[0]) | (static_cast<uint32_t>(pb1[1]) << 8U) | (static_cast<uint32_t>(pb1[2]) << 16U) | (static_cast<uint32_t>(pb1[3]) << 24U);",
        "                    const uint32_t w1_hi = static_cast<uint32_t>(pb1[4]) | (static_cast<uint32_t>(pb1[5]) << 8U) | (static_cast<uint32_t>(pb1[6]) << 16U) | (static_cast<uint32_t>(pb1[7]) << 24U);",
        "                    auto quad_tr4 = [&](uint32_t w) -> uint32_t {",
        "                        const uint32_t q0w = __shfl_sync(0xffffffffu, w, qbase + 0), q1w = __shfl_sync(0xffffffffu, w, qbase + 1);",
        "                        const uint32_t q2w = __shfl_sync(0xffffffffu, w, qbase + 2), q3w = __shfl_sync(0xffffffffu, w, qbase + 3);",
        "                        return ((q0w >> t4_sh) & 0xFFU) | (((q1w >> t4_sh) & 0xFFU) << 8U) | (((q2w >> t4_sh) & 0xFFU) << 16U) | (((q3w >> t4_sh) & 0xFFU) << 24U);",
        "                    };",
        "                    const uint32_t a0 = quad_tr4(w0_lo), a1 = quad_tr4(w1_lo), a2 = quad_tr4(w0_hi), a3 = quad_tr4(w1_hi);",
        "                    const uint32_t sfa0 = static_cast<uint32_t>(sf0[0]) | (static_cast<uint32_t>(sf0[1]) << 8U) | (static_cast<uint32_t>(sf0[2]) << 16U) | (static_cast<uint32_t>(sf0[3]) << 24U);",
        "                    const uint32_t sfa1 = static_cast<uint32_t>(sf1[0]) | (static_cast<uint32_t>(sf1[1]) << 8U) | (static_cast<uint32_t>(sf1[2]) << 16U) | (static_cast<uint32_t>(sf1[3]) << 24U);",
        "                    const uint32_t sfa = ((tid4 & 1) == 0) ? sfa0 : sfa1;",
        "                    const int vbr = g * 16 + ((lane & 7) | ((lane & 16) >> 1)), vbc = (lane >> 3) & 1;",
        "                    uint32_t vb0, vb1, vb2, vb3; ldmatrix_x4(vb0, vb1, vb2, vb3, &sV_T[vbr * 2 + (vbc ^ (vbr & 1))]);",
        "                    mma_nvfp4_e2m1_m16n8k64(rO[2 * g][0], rO[2 * g][1], rO[2 * g][2], rO[2 * g][3], a0, a1, a2, a3, vb0, vb1, sfa, 0x38383838U);",
        "                    mma_nvfp4_e2m1_m16n8k64(rO[2 * g + 1][0], rO[2 * g + 1][1], rO[2 * g + 1][2], rO[2 * g + 1][3], a0, a1, a2, a3, vb2, vb3, sfa, 0x38383838U);",
        "                }",
        "            }",
        "            __syncthreads();",
        "        }",
        *_emit_fa_output_store(
            cfg, batch_var="b_flat", has_ep=bool(ctx.ep_fn_lines), ep_call_suffix=ctx.ep_call_suffix,
            partial_f32=False, out_codomain=ctx.out_codomain, output_page=ctx.output_page,
            head_dim_v_sym="HEAD_DIM_V", dv_n8_sym="DV_N8", dv_col_off_expr="dv_col_off",
            total_batch_expr="(static_cast<int64_t>(batch_seqs) * NUM_Q_HEADS)", v_gscale_expr="v_gs", indent="        ",
        ),
        "    }",
    ]
    helpers = [TC_NVRTC_PRELUDE, swz_fn_decl, _NVFP4_MMA_HELPER, *ctx.ep_fn_lines]
    feats = [
        "mma.sync.m16n8k64.nvfp4.paged_qk", "mma.sync.m16n8k64.nvfp4.paged_pv", "nvfp4_e2m1_ue4m3_kv",
        "zero_v_dequant_scale_fold", "indirect:paged_kv", swz_tag,
        f"q_codomain={q_codomain.value}", f"head_dim_k={dk}", f"head_dim_v={dv}", f"page_size={eff_ps}",
        f"kv_head_stride={kv_head_stride}", f"gqa={eff_hq}:{eff_hkv}", "tile=64x64",
        *(["shared_kv_pool", f"v_dim_offset={v_dim_offset}"] if shared_kv_pool else ["separate_kv_pools"]),
        *([f"index_gather:{index_gather.topology}", f"ig_block={ig_blk_sz}", f"ig_sub_block={ig_sub_blk_sz}", *(["dspark_self_kv"] if ig_has_self else [])] if ig_enabled else []),
        *_fa_guard_features(cfg, dynamic_diag=(explicit_causal_diag is None)),
        *(["save_lse"] if cfg.save_lse else []),
        *_fa_out_features(ctx), *ctx.ep_feats,
    ]
    tcfg = (
        ("bq", 64), ("bkv", 64), ("head_dim", dk), ("head_dim_k", dk), ("head_dim_v", dv),
        ("page_size", eff_ps), ("kv_head_stride", kv_head_stride), ("num_q_heads", eff_hq), ("num_kv_heads", eff_hkv),
        ("nvfp4_kv", True), ("shared_kv_pool", shared_kv_pool), ("v_dim_offset", v_dim_offset),
        ("q_codomain", q_codomain.value), ("out_codomain", ctx.out_codomain.value),
        ("index_gather", index_gather.topology if ig_enabled else None),
        ("causal", cfg.causal), ("window_size", cfg.window_size), ("softcap", cfg.softcap), ("scale", cfg.scale), ("save_lse", cfg.save_lse),
    )
    return _emit_tc_kernel(
        kname=kname, helpers=helpers, params=params, body_stmts=body,
        program_kind=KernelKind.TC_PAGED_FA, monoid_kind=MonoidKind.ONLINE_SOFTMAX,
        tile_config=tcfg, epilogue_ops=ctx.eff_eps, threads=128, smem_bytes=smem_bytes,
        features=feats, stage_role=StageRole.TC_FA,
        output_param_names=tuple(p[1] for p in params if p[2] == "ptr" and p[1] in ("O", "LSE")),
        launch_bounds=128, ptr_bindings=tuple(pbinds),
    )


def _resolve_fa_kv_codec_helpers(prog: TileMonoidProgram | None, kv_codec: CodecExpr | None) -> tuple[CodecExpr | None, list[str], list[str]]:
    eff_kvc = kv_codec if kv_codec is not None else (getattr(prog, "kv_codec", None) if prog is not None else None)
    if eff_kvc is None:
        return None, [], []
    micro = lower_codec_expr(eff_kvc, direction=Direction.DECODE, skip_fwht=bool(getattr(eff_kvc, "basis_hoisted_qk", True)))
    cd = ExecCodomain.I8 if _codec_micro_supports_i8(micro) else ExecCodomain.F32
    dec_src = _emit_codec_cuda_for_codomain(micro, "tc_fa_kv_codec_decode", codomain=cd)
    return eff_kvc, [dec_src], [f"kv_codec:{eff_kvc.label()}"]


def lower_tc_streaming_softmax_to_sm120_cuda(
    prog: TileMonoidProgram | None = None, *,
    is_bwd: bool = False, paged: bool = False, split_kv: int = 1, dual_view_kv: Any = None,
    bq: int | None = None, bkv: int | None = None, head_dim: int | None = None, head_dim_v: int | None = None,
    page_size: int | None = None, num_q_heads: int | None = None, num_kv_heads: int | None = None,
    causal: bool | None = None, softcap: float | None = None, window_size: int | None = None,
    scale: float | None = None, causal_diag: int | None = None, save_lse: bool | None = None,
    norm_eps: float | None = None, rope_style: str | None = None,
    epilogue_ops: Sequence[Any] = (), kernel_name: str | None = None, plan: ParetoTilePlan | None = None,
    swizzle_bits: int | None = None, swizzle_base: int | None = None, swizzle_shift: int | None = None,
    kv_codec: CodecExpr | None = None,
    out_codomain: ExecCodomain | None = None, out_bf16: bool | None = None,
    nvfp4_kv: bool | None = None, shared_kv_pool: bool | None = None, v_dim_offset: int = 0,
    index_gather: IndexGatherSpec | None = None, q_codomain: ExecCodomain | None = None,
) -> tuple[Sm120JitKernelSource, ...]:
    """Single parameterized SM120 C2 online-softmax TC transducer (standard, bwd, paged, NVFP4 paged-gather, split-KV, dual-view)."""
    meta: dict[str, Any] = dict(prog.metadata) if prog is not None else {}
    eff_bwd = bool(is_bwd or (prog is not None and prog.ad_phase == ADPhase.BACKWARD))
    dv = dual_view_kv if dual_view_kv is not None else (getattr(prog, "dual_view_kv", None) if prog is not None else None)
    eff_ig = index_gather if index_gather is not None else (meta.get("index_gather") if isinstance(meta.get("index_gather"), IndexGatherSpec) else None)
    eff_kvc_raw = kv_codec if kv_codec is not None else (getattr(prog, "kv_codec", None) if prog is not None else None)
    eff_paged = bool(paged or (prog is not None and prog.indirect_domain is not None and dv is None and not eff_bwd) or (eff_ig is not None and dv is None and not eff_bwd))
    if eff_bwd:
        eff_plan = _resolve_plan(prog, plan)
        eff_bq, eff_bkv = int(eff_plan.bm if bq is None else bq), int(eff_plan.bk if bkv is None else bkv)
        cfg = _resolve_fa_config(prog, bq=eff_bq, bkv=eff_bkv, head_dim=head_dim, causal=causal, softcap=softcap, window_size=window_size, scale=scale, causal_diag=causal_diag, save_lse=False, default_save_lse=False, require_bkv64=True)
        kv_d16, q_k16, q_load_iters, p_row16_bytes = eff_bkv // 8, eff_bq // 16, eff_bq // cfg.rows_per_it, 16 * (eff_bkv // 8) * 16
        smem_bytes = (2 * eff_bkv * cfg.d16 + 2 * eff_bq * cfg.d16 + 2 * eff_bq * kv_d16) * 16 + 2 * eff_bq * 4
        kname = sanitize_ident(kernel_name or f"sm120_tc_fa_bwd_{prog.name if prog is not None else 'fa_bwd'}_{'_'.join([f'd{cfg.head_dim}', f'q{eff_bq}kv{eff_bkv}', *_fa_guard_tags(cfg, include_lse=False)])}")
        params = [("const uint16_t* __restrict__ Q", "Q", "ptr"), ("const uint16_t* __restrict__ K", "K", "ptr"), ("const uint16_t* __restrict__ V", "V", "ptr"), ("const uint16_t* __restrict__ O", "O", "ptr"), ("const uint16_t* __restrict__ dO", "dO", "ptr"), ("const float* __restrict__ LSE", "LSE", "ptr"), ("float* __restrict__ dQ", "dQ", "ptr"), ("float* __restrict__ dK", "dK", "ptr"), ("float* __restrict__ dV", "dV", "ptr"), ("int32_t batch", "batch", "i32"), ("int32_t Q_len", "Q_len", "i32"), ("int32_t KV_len", "KV_len", "i32")]
        q_bounds = [
            "    int32_t q_beg = 0, q_end = Q_len;",
            *([f"    const int32_t c_qbeg = kv0 - {cfg.causal_diag - 1}; if (c_qbeg > q_beg) q_beg = c_qbeg;"] if cfg.causal else []),
            *([f"    const int32_t w_qend = kv0 + {eff_bkv - 1 + cfg.window_size}; if (w_qend < q_end) q_end = w_qend;", *([f"    const int32_t w_qbeg = kv0 - {cfg.window_size - 1}; if (w_qbeg > q_beg) q_beg = w_qbeg;"] if not cfg.causal else [])] if cfg.has_window else []),
            f"    const int32_t qt_beg = q_beg / {eff_bq}, qt_end = (q_end + {eff_bq - 1}) / {eff_bq};",
        ]
        scale_lit, cap_lit, s_inv_cap = fmt_f32(cfg.scale), (fmt_f32(cfg.softcap) if cfg.has_softcap else ""), (fmt_f32(cfg.scale / cfg.softcap) if cfg.has_softcap else "")
        def _emit_p_elem(idx: int, qe: str, ke: str, le: str) -> str:
            mc = " || ".join([f"{qe} >= Q_len", f"{ke} >= KV_len", *([f"{ke} >= {qe} + {cfg.causal_diag}"] if cfg.causal else []), *([f"{qe} - {ke} >= {cfg.window_size}"] if cfg.has_window else []), *([f"{ke} - {qe} >= {cfg.window_size}"] if (cfg.has_window and not cfg.causal) else [])])
            if cfg.has_softcap:
                return f"                float p{idx} = 0.0f, fac{idx} = 0.0f; if (!({mc}) && {le} > -1.0e20f) {{ const float t{idx} = tanhf(rS[n][{idx}] * {s_inv_cap}); p{idx} = expf({cap_lit} * t{idx} - {le}); fac{idx} = p{idx} * (1.0f - t{idx} * t{idx}); }} rS[n][{idx}] = fac{idx};"
            return f"                float p{idx} = 0.0f; if (!({mc}) && {le} > -1.0e20f) p{idx} = expf(rS[n][{idx}] * {scale_lit} - {le}); rS[n][{idx}] = p{idx};"
        bwd_swz_decl, bwd_swz_tag = emit_smem_swizzle_fn("tc_fa_bwd_swz16", _build_smem_layout(eff_bkv, cfg.head_dim, 2, plan=eff_plan, swizzle_bits=swizzle_bits, swizzle_base=swizzle_base, swizzle_shift=swizzle_shift))
        helpers = [
            TC_NVRTC_PRELUDE, bwd_swz_decl,
            *_emit_fa_mma_fn("tc_fa_bwd_qk_mma", cfg.kv_n8, cfg.k_tiles, cfg.row16_bytes, trans_b=False, zero_init=True),
            *_emit_fa_mma_fn("tc_fa_bwd_dq_mma", cfg.d_n8, cfg.kv_k16, cfg.row16_bytes, trans_b=True, zero_init=True),
            f"__device__ __forceinline__ void tc_fa_bwd_dkv_mma(float (&rAcc)[{cfg.d_n8}][4], uint32_t sMatT_base, const uint32_t (&sB_trans_base)[4]) {{\n    constexpr int DP_CNT = {cfg.d_n8 // 2}; constexpr uint32_t ROW16_BYTES = {cfg.row16_bytes}U, P_ROW16_BYTES = {p_row16_bytes}U;\n    #pragma unroll\n    for (int qs = 0; qs < {q_k16}; ++qs) {{ uint32_t a0, a1, a2, a3; ldmatrix_x4_trans_u32(a0, a1, a2, a3, sMatT_base + static_cast<uint32_t>(qs) * P_ROW16_BYTES);\n        #pragma unroll\n        for (int dp = 0; dp < DP_CNT; ++dp) {{ uint32_t b0, b1, b2, b3; ldmatrix_x4_trans_u32(b0, b1, b2, b3, sB_trans_base[dp & 3] + static_cast<uint32_t>((dp >> 2) * 128U + qs * ROW16_BYTES)); mma_bf16_m16n8k16(rAcc[2*dp][0], rAcc[2*dp][1], rAcc[2*dp][2], rAcc[2*dp][3], a0, a1, a2, a3, b0, b1); mma_bf16_m16n8k16(rAcc[2*dp+1][0], rAcc[2*dp+1][1], rAcc[2*dp+1][2], rAcc[2*dp+1][3], a0, a1, a2, a3, b2, b3); }} }}\n}}",
        ]
        body = [
            f"    constexpr int BQ = {eff_bq}, BKV = {eff_bkv}, HEAD_DIM = {cfg.head_dim}, D16 = {cfg.d16}, KV_D16 = {kv_d16}, K_TILES = {cfg.k_tiles}, D_N8 = {cfg.d_n8}, KV_N8 = {cfg.kv_n8}, KV_K16 = {cfg.kv_k16}, ROWS_PER_IT = {cfg.rows_per_it}, KV_LOAD_ITERS = {cfg.load_iters}, Q_LOAD_ITERS = {q_load_iters}; constexpr uint32_t SMEM_IT_BYTES = {cfg.smem_it_bytes}U;",
            "    extern __shared__ u128_t smem_raw[]; u128_t* sK = smem_raw, *sV = sK + BKV * D16, *sQ = sV + BKV * D16, *sdO = sQ + BQ * D16, *sP = sdO + BQ * D16, *sdS = sP + BQ * KV_D16; float* sD = reinterpret_cast<float*>(sdS + BQ * KV_D16), *sLSE = sD + BQ;",
            "    const int32_t kv0 = static_cast<int32_t>(blockIdx.x) * BKV, b = static_cast<int32_t>(blockIdx.y); if (b >= batch || kv0 >= KV_len) return;",
            "    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3, ld_r0 = tid / D16, ld_c16 = tid - ld_r0 * D16; const int64_t row_step = static_cast<int64_t>(ROWS_PER_IT) * HEAD_DIM;",
            "    const uint16_t* Q_b = Q + static_cast<int64_t>(b) * Q_len * HEAD_DIM, *K_b = K + static_cast<int64_t>(b) * KV_len * HEAD_DIM, *V_b = V + static_cast<int64_t>(b) * KV_len * HEAD_DIM, *O_b = O + static_cast<int64_t>(b) * Q_len * HEAD_DIM, *dO_b = dO + static_cast<int64_t>(b) * Q_len * HEAD_DIM;",
            "    const float* LSE_b = LSE + static_cast<int64_t>(b) * Q_len; float* dQ_b = dQ + static_cast<int64_t>(b) * Q_len * HEAD_DIM, *dK_b = dK + static_cast<int64_t>(b) * KV_len * HEAD_DIM, *dV_b = dV + static_cast<int64_t>(b) * KV_len * HEAD_DIM;",
            "    const uint32_t sK_base_u32 = cvta_shared_u32(&sK[ld_r0 * D16 + tc_fa_bwd_swz16(ld_r0, ld_c16)]), sV_base_u32 = cvta_shared_u32(&sV[ld_r0 * D16 + tc_fa_bwd_swz16(ld_r0, ld_c16)]), sQ_base_u32 = cvta_shared_u32(&sQ[ld_r0 * D16 + tc_fa_bwd_swz16(ld_r0, ld_c16)]), sdO_base_u32 = cvta_shared_u32(&sdO[ld_r0 * D16 + tc_fa_bwd_swz16(ld_r0, ld_c16)]);",
            "    { const uint16_t* gK_cur = K_b + static_cast<int64_t>(kv0 + ld_r0) * HEAD_DIM + ld_c16 * 8, *gV_cur = V_b + static_cast<int64_t>(kv0 + ld_r0) * HEAD_DIM + ld_c16 * 8;\n        #pragma unroll\n        for (int it = 0; it < KV_LOAD_ITERS; ++it) { if (kv0 + ld_r0 + it * ROWS_PER_IT < KV_len) { cp_async_16B_u32(sK_base_u32 + static_cast<uint32_t>(it) * SMEM_IT_BYTES, gK_cur + it * row_step); cp_async_16B_u32(sV_base_u32 + static_cast<uint32_t>(it) * SMEM_IT_BYTES, gV_cur + it * row_step); } else { cp_async_16B_zfill_u32(sK_base_u32 + static_cast<uint32_t>(it) * SMEM_IT_BYTES, K_b, 0); cp_async_16B_zfill_u32(sV_base_u32 + static_cast<uint32_t>(it) * SMEM_IT_BYTES, V_b, 0); } } }",
            "    cp_async_commit(); cp_async_wait<0>(); __syncthreads();",
            "    uint32_t sK_ld_base[4], sV_ld_base[4], sK_trans_base[4], sQ_trans_base[4], sdO_trans_base[4];",
            "    const int k_mat = lane >> 3, k_r_off = (k_mat >> 1) * 8 + (lane & 7), k_c_off = k_mat & 1, t_r_off = lane & 15, t_c_off = lane >> 4, pt_c = warp * 2 + k_c_off, q_ld_row = warp * 16 + (lane & 15), q_ld_hi = lane >> 4;",
            "    #pragma unroll\n    for (int t4 = 0; t4 < 4; ++t4) { sK_ld_base[t4] = cvta_shared_u32(&sK[k_r_off * D16 + tc_fa_bwd_swz16(k_r_off, t4 * 2 + k_c_off)]); sV_ld_base[t4] = cvta_shared_u32(&sV[k_r_off * D16 + tc_fa_bwd_swz16(k_r_off, t4 * 2 + k_c_off)]); sK_trans_base[t4] = cvta_shared_u32(&sK[t_r_off * D16 + tc_fa_bwd_swz16(t_r_off, t4 * 2 + t_c_off)]); sQ_trans_base[t4] = cvta_shared_u32(&sQ[t_r_off * D16 + tc_fa_bwd_swz16(t_r_off, t4 * 2 + t_c_off)]); sdO_trans_base[t4] = cvta_shared_u32(&sdO[t_r_off * D16 + tc_fa_bwd_swz16(t_r_off, t4 * 2 + t_c_off)]); }",
            "    const uint32_t sP_t_base = cvta_shared_u32(&sP[k_r_off * KV_D16 + tc_fa_bwd_swz16(k_r_off, pt_c)]), sdS_t_base = cvta_shared_u32(&sdS[k_r_off * KV_D16 + tc_fa_bwd_swz16(k_r_off, pt_c)]);",
            "    float rdK[D_N8][4], rdV[D_N8][4];\n    #pragma unroll\n    for (int d = 0; d < D_N8; ++d) { rdK[d][0]=rdK[d][1]=rdK[d][2]=rdK[d][3]=0.0f; rdV[d][0]=rdV[d][1]=rdV[d][2]=rdV[d][3]=0.0f; }",
            *q_bounds,
            "    for (int32_t q_tile = qt_beg; q_tile < qt_end; ++q_tile) {",
            "        const int32_t q0 = q_tile * BQ;",
            "        { const uint16_t* gQ_cur = Q_b + static_cast<int64_t>(q0 + ld_r0) * HEAD_DIM + ld_c16 * 8, *gdO_cur = dO_b + static_cast<int64_t>(q0 + ld_r0) * HEAD_DIM + ld_c16 * 8;\n            #pragma unroll\n            for (int it = 0; it < Q_LOAD_ITERS; ++it) { if (q0 + ld_r0 + it * ROWS_PER_IT < Q_len) { cp_async_16B_u32(sQ_base_u32 + static_cast<uint32_t>(it) * SMEM_IT_BYTES, gQ_cur + it * row_step); cp_async_16B_u32(sdO_base_u32 + static_cast<uint32_t>(it) * SMEM_IT_BYTES, gdO_cur + it * row_step); } else { cp_async_16B_zfill_u32(sQ_base_u32 + static_cast<uint32_t>(it) * SMEM_IT_BYTES, Q_b, 0); cp_async_16B_zfill_u32(sdO_base_u32 + static_cast<uint32_t>(it) * SMEM_IT_BYTES, dO_b, 0); } } }",
            "        cp_async_commit();",
            f"        #pragma unroll\n        for (int r_it = 0; r_it < 16; ++r_it) {{ const int r_loc = warp * 16 + r_it; const int32_t qg = q0 + r_loc; float d_acc = 0.0f; if (qg < Q_len) {{ const uint16_t* o_row = O_b + static_cast<int64_t>(qg) * HEAD_DIM, *do_row = dO_b + static_cast<int64_t>(qg) * HEAD_DIM;\n#pragma unroll\n            for (int u = 0; u < {cfg.head_dim // 32}; ++u) {{ const int c = lane + u * 32; d_acc = fmaf(bf16_to_f32(do_row[c]), bf16_to_f32(o_row[c]), d_acc); }} }} d_acc = warp_reduce_sum(d_acc); if (lane == 0) {{ sD[r_loc] = d_acc; sLSE[r_loc] = (qg < Q_len) ? LSE_b[qg] : -1.0e30f; }} }}",
            "        cp_async_wait<0>(); __syncthreads(); {",
            "            uint32_t rQ[K_TILES][4];\n#pragma unroll\n            for (int kt = 0; kt < K_TILES; ++kt) ldmatrix_x4(rQ[kt][0], rQ[kt][1], rQ[kt][2], rQ[kt][3], &sQ[q_ld_row * D16 + tc_fa_bwd_swz16(q_ld_row, kt * 2 + q_ld_hi)]);",
            "            float rS[KV_N8][4]; tc_fa_bwd_qk_mma(rS, rQ, sK_ld_base); const int r0_loc = warp * 16 + gid, r1_loc = r0_loc + 8; const int32_t qg0 = q0 + r0_loc, qg1 = q0 + r1_loc; const float lse0 = sLSE[r0_loc], lse1 = sLSE[r1_loc], D0 = sD[r0_loc], D1 = sD[r1_loc];",
            "            #pragma unroll\n            for (int n = 0; n < KV_N8; ++n) { const int32_t kg_a = kv0 + n * 8 + tid4 * 2, kg_b = kg_a + 1;",
            _emit_p_elem(0, "qg0", "kg_a", "lse0"), _emit_p_elem(1, "qg0", "kg_b", "lse0"), _emit_p_elem(2, "qg1", "kg_a", "lse1"), _emit_p_elem(3, "qg1", "kg_b", "lse1"),
            "                reinterpret_cast<uint32_t*>(&sP[r0_loc * KV_D16 + tc_fa_bwd_swz16(r0_loc, n)])[tid4] = pack_bf16x2(p0, p1); reinterpret_cast<uint32_t*>(&sP[r1_loc * KV_D16 + tc_fa_bwd_swz16(r1_loc, n)])[tid4] = pack_bf16x2(p2, p3); }",
            "            uint32_t rdO[K_TILES][4];\n#pragma unroll\n            for (int kt = 0; kt < K_TILES; ++kt) ldmatrix_x4(rdO[kt][0], rdO[kt][1], rdO[kt][2], rdO[kt][3], &sdO[q_ld_row * D16 + tc_fa_bwd_swz16(q_ld_row, kt * 2 + q_ld_hi)]);",
            "            float rdP[KV_N8][4]; tc_fa_bwd_qk_mma(rdP, rdO, sV_ld_base); uint32_t r_ds[KV_K16][4];",
            "            #pragma unroll\n            for (int ks = 0; ks < KV_K16; ++ks) { const int n0 = 2 * ks, n1 = 2 * ks + 1;",
            "                const uint32_t pk00 = pack_bf16x2(rS[n0][0]*(rdP[n0][0]-D0), rS[n0][1]*(rdP[n0][1]-D0)), pk02 = pack_bf16x2(rS[n0][2]*(rdP[n0][2]-D1), rS[n0][3]*(rdP[n0][3]-D1)), pk10 = pack_bf16x2(rS[n1][0]*(rdP[n1][0]-D0), rS[n1][1]*(rdP[n1][1]-D0)), pk12 = pack_bf16x2(rS[n1][2]*(rdP[n1][2]-D1), rS[n1][3]*(rdP[n1][3]-D1));",
            "                r_ds[ks][0] = pk00; r_ds[ks][1] = pk02; r_ds[ks][2] = pk10; r_ds[ks][3] = pk12;",
            "                reinterpret_cast<uint32_t*>(&sdS[r0_loc * KV_D16 + tc_fa_bwd_swz16(r0_loc, n0)])[tid4] = pk00; reinterpret_cast<uint32_t*>(&sdS[r1_loc * KV_D16 + tc_fa_bwd_swz16(r1_loc, n0)])[tid4] = pk02; reinterpret_cast<uint32_t*>(&sdS[r0_loc * KV_D16 + tc_fa_bwd_swz16(r0_loc, n1)])[tid4] = pk10; reinterpret_cast<uint32_t*>(&sdS[r1_loc * KV_D16 + tc_fa_bwd_swz16(r1_loc, n1)])[tid4] = pk12; }",
            "            float rdQ[D_N8][4]; tc_fa_bwd_dq_mma(rdQ, r_ds, sK_trans_base);",
            *[f"            if ({qg} < Q_len) {{ float* dq_row = dQ_b + static_cast<int64_t>({qg}) * HEAD_DIM;\n#pragma unroll\n                for (int d = 0; d < D_N8; ++d) {{ const int c0 = d * 8 + tid4 * 2; atomicAdd(dq_row + c0, rdQ[d][{i0}] * {scale_lit}); atomicAdd(dq_row + c0 + 1, rdQ[d][{i1}] * {scale_lit}); }} }}" for qg, i0, i1 in (("qg0", 0, 1), ("qg1", 2, 3))],
            "        } __syncthreads(); tc_fa_bwd_dkv_mma(rdV, sP_t_base, sdO_trans_base); tc_fa_bwd_dkv_mma(rdK, sdS_t_base, sQ_trans_base); __syncthreads();",
            "    }",
            "    const int32_t kvg0 = kv0 + warp * 16 + gid, kvg1 = kvg0 + 8;",
            *[f"    if ({kvg} < KV_len) {{ float* dk_r = dK_b + static_cast<int64_t>({kvg}) * HEAD_DIM, *dv_r = dV_b + static_cast<int64_t>({kvg}) * HEAD_DIM;\n#pragma unroll\n        for (int d = 0; d < D_N8; ++d) {{ const int c0 = d * 8 + tid4 * 2; dk_r[c0] = rdK[d][{i0}] * {scale_lit}; dk_r[c0+1] = rdK[d][{i1}] * {scale_lit}; dv_r[c0] = rdV[d][{i0}]; dv_r[c0+1] = rdV[d][{i1}]; }} }}" for kvg, i0, i1 in (("kvg0", 0, 1), ("kvg1", 2, 3))],
        ]
        return (_emit_tc_kernel(
            kname=kname, helpers=helpers, params=params, body_stmts=body, program_kind="tc_fa_bwd", monoid_kind=MonoidKind.ONLINE_SOFTMAX,
            tile_config=(("bq", eff_bq), ("bkv", eff_bkv), ("head_dim", cfg.head_dim), ("causal", cfg.causal), ("causal_diag", cfg.causal_diag), ("window_size", cfg.window_size), ("softcap", cfg.softcap), ("scale", cfg.scale)),
            epilogue_ops=(), threads=128, smem_bytes=smem_bytes,
            features=["mma.sync.m16n8k16.bf16.fa_bwd_5gemm", "ldmatrix.m8n8.x4", "ldmatrix.m8n8.x4.trans", "fused_D_dot", bwd_swz_tag, f"head_dim={cfg.head_dim}", f"tile={eff_bq}x{eff_bkv}", *([f"causal(diag={cfg.causal_diag})"] if cfg.causal else []), *([f"window({cfg.window_size})"] if cfg.has_window else []), *([f"softcap_deriv({cfg.softcap:g})"] if cfg.has_softcap else [])],
            stage_role=StageRole.TC_FA_BWD, output_param_names=("dQ", "dK", "dV"), launch_bounds=128,
        ),)

    if dv is not None:
        apply_k_norm, apply_k_rope, rope_inverse = bool(getattr(dv, "apply_k_norm", True)), bool(getattr(dv, "apply_k_rope", True)), bool(getattr(dv, "rope_inverse", False))
        rope_theta = float(getattr(dv, "rope_theta", 10000.0))
        eff_norm_eps = float(getattr(dv, "norm_eps", 1e-6) if norm_eps is None else norm_eps)
        if not math.isfinite(rope_theta) or rope_theta <= 0.0:
            raise ValueError(f"dual_view_kv.rope_theta must be positive finite, got {rope_theta!r}")
        if not math.isfinite(eff_norm_eps) or eff_norm_eps <= 0.0:
            raise ValueError(f"dual_view_kv.norm_eps must be positive finite, got {eff_norm_eps!r}")
        def layout(value):
            raw = str(value).strip().lower()
            return RopeLayout.NEOX if raw == "half" else RopeLayout(raw)
        dv_style = layout(getattr(dv, "rope_layout", RopeLayout.NEOX))
        r_style = dv_style if rope_style is None else layout(rope_style)
        if dv_style == RopeLayout.INTERLEAVED and not hasattr(dv, "rope_style"):
            r_style = dv_style
        ctx = _prepare_fa_fwd(prog, bq=bq, bkv=bkv, head_dim=head_dim, head_dim_v=head_dim_v, causal=causal, softcap=softcap, window_size=window_size, scale=scale, causal_diag=causal_diag, save_lse=save_lse, epilogue_ops=epilogue_ops, plan=plan, default_save_lse=True, out_codomain=out_codomain, out_bf16=out_bf16)
        cfg = ctx.cfg
        half_d, pairs_per_lane, inv_d = cfg.head_dim // 2, (cfg.head_dim // 2) // 32, 1.0 / float(cfg.head_dim)
        dv_flags = [r_style, *(["nonorm"] if not apply_k_norm else []), *(["norope"] if not apply_k_rope else (["invrope"] if rope_inverse else []))]
        kname = sanitize_ident(kernel_name or f"sm120_tc_dv_fa_{prog.name if prog is not None else 'dual_view_fa'}_{'_'.join([f'd{cfg.head_dim}', f'q{cfg.bq}kv{cfg.bkv}', *dv_flags, *_fa_guard_tags(cfg, eff_eps=ctx.eff_eps)])}")
        params = [("const uint16_t* __restrict__ Q", "Q", "ptr"), ("const uint16_t* __restrict__ U", "U", "ptr"), ("const float* __restrict__ w_k", "w_k", "ptr"), ("const float* __restrict__ cos_buf", "cos_buf", "ptr"), ("const float* __restrict__ sin_buf", "sin_buf", "ptr"), _fa_out_ptr_param(ctx), *([("float* __restrict__ LSE", "LSE", "ptr")] if cfg.save_lse else []), ("int32_t batch", "batch", "i32"), ("int32_t Q_len", "Q_len", "i32"), ("int32_t KV_len", "KV_len", "i32"), *_fa_dyadic_params(ctx), *ctx.ep_params]
        col_lo_e, col_hi_e = ("pair_i", "(pair_i + HALF_D)") if r_style == RopeLayout.NEOX else ("(pair_i * 2)", "(pair_i * 2 + 1)")
        norm_red = [*emit_xor_reduce_stmts("sq", "sum", _SM120_FULL_WARP_XOR_MASKS_DESC, indent="            "), f"            const float inv_rms = rsqrtf(sq * {fmt_f32(inv_d)} + {fmt_f32(eff_norm_eps)});"] if apply_k_norm else []
        norm_app = "const float nl = u_lo[p] * inv_rms * ((w_k != nullptr) ? w_k[col_lo] : 1.0f), nh = u_hi[p] * inv_rms * ((w_k != nullptr) ? w_k[col_hi] : 1.0f);" if apply_k_norm else "const float nl = u_lo[p], nh = u_hi[p];"
        if apply_k_rope:
            lo_rot, hi_rot = ("fmaf(nl, cv, nh * sv)", "fmaf(nh, cv, -nl * sv)") if rope_inverse else ("fmaf(nl, cv, -nh * sv)", "fmaf(nh, cv, nl * sv)")
            rope_app = f"float cv, sv; if (cos_buf != nullptr && sin_buf != nullptr) {{ const int64_t r_idx = static_cast<int64_t>(pos) * HALF_D + pair_i; cv = cos_buf[r_idx]; sv = sin_buf[r_idx]; }} else {{ __sincosf(static_cast<float>(pos) * powf({fmt_f32(rope_theta)}, -2.0f * static_cast<float>(pair_i) * {fmt_f32(inv_d)}), &sv, &cv); }} dst_lo[col_lo & 7] = f32_to_bf16_rn({lo_rot}); dst_hi[col_hi & 7] = f32_to_bf16_rn({hi_rot});"
        else:
            rope_app = "dst_lo[col_lo & 7] = f32_to_bf16_rn(nl); dst_hi[col_hi & 7] = f32_to_bf16_rn(nh);"
        transform_u_to_k = [
            "    auto transform_u_to_k = [&](const u128_t* __restrict__ sU_src, u128_t* __restrict__ sK_dst, int32_t k0) {\n        #pragma unroll\n        for (int r = warp; r < BKV; r += 4) {",
            "            const int32_t pos = k0 + r; float u_lo[PAIRS_PER_LANE], u_hi[PAIRS_PER_LANE];" + (" float sq = 0.0f;" if apply_k_norm else ""),
            f"            #pragma unroll\n            for (int p = 0; p < PAIRS_PER_LANE; ++p) {{ const int pair_i = lane + p * 32, col_lo = {col_lo_e}, col_hi = {col_hi_e}; const float vl = bf16_to_f32(reinterpret_cast<const uint16_t*>(&sU_src[r * D16 + tc_dv_swz16(r, col_lo >> 3)])[col_lo & 7]), vh = bf16_to_f32(reinterpret_cast<const uint16_t*>(&sU_src[r * D16 + tc_dv_swz16(r, col_hi >> 3)])[col_hi & 7]); u_lo[p] = vl; u_hi[p] = vh;{' sq = fmaf(vl, vl, fmaf(vh, vh, sq));' if apply_k_norm else ''} }}",
            *norm_red,
            f"            #pragma unroll\n            for (int p = 0; p < PAIRS_PER_LANE; ++p) {{ const int pair_i = lane + p * 32, col_lo = {col_lo_e}, col_hi = {col_hi_e}; uint16_t* dst_lo = reinterpret_cast<uint16_t*>(&sK_dst[r * D16 + tc_dv_swz16(r, col_lo >> 3)]), *dst_hi = reinterpret_cast<uint16_t*>(&sK_dst[r * D16 + tc_dv_swz16(r, col_hi >> 3)]); if (pos < KV_len) {{ {norm_app} {rope_app} }} else {{ dst_lo[col_lo & 7] = 0U; dst_hi[col_hi & 7] = 0U; }} }}",
            "        } };",
        ]
        def _dv_tile(is_inner: bool) -> list[str]:
            return [
                f"        const int32_t k0 = tile * {cfg.bkv}; const int cur = (tile - t_beg) & 1, nxt = cur ^ 1; cp_async_wait<0>(); __syncthreads();",
                f"        if (tile + 1 < t_end) {{ const uint32_t nxt_u_base = (nxt == 0) ? sU0_base_u32 : sU1_base_u32; if (tile + 1 >= inner_beg && tile + 1 < inner_end) load_u_inner(nxt_u_base, gU_cur, kv_row_step); else load_u_bound(nxt_u_base, gU_cur, kv_row_step, (tile + 1) * {cfg.bkv}, KV_len); cp_async_commit(); gU_cur += kv_tile_step; }}",
                "        transform_u_to_k((cur == 0) ? sU0 : sU1, sK, k0); __syncthreads(); union { float s[KV_N8][4]; uint32_t p[KV_K16][4]; } sp;",
                "        if (warp_active) { tc_dv_qk_mma(sp.s, rQ, sK_ld_base);", *_emit_fa_softmax_step(cfg, is_inner=is_inner), "            tc_dv_pv_mma(rO, sp.p, (cur == 0) ? sU0_ld_base : sU1_ld_base); } __syncthreads();",
            ]
        header_setup = [
            "    const int32_t q0 = static_cast<int32_t>(blockIdx.x) * BQ, b = static_cast<int32_t>(blockIdx.y); if (b >= batch || q0 >= Q_len) return;",
            *_emit_fa_common_thread_and_ro_init(),
            "    const uint16_t* Q_b = Q + static_cast<int64_t>(b) * Q_len * HEAD_DIM, *U_b = U + static_cast<int64_t>(b) * KV_len * HEAD_DIM;",
            "    const uint32_t sK_base_u32 = cvta_shared_u32(&sK[ld_r0 * D16 + tc_dv_swz16(ld_r0, ld_c16)]), sU0_base_u32 = cvta_shared_u32(&sU0[ld_r0 * D16 + tc_dv_swz16(ld_r0, ld_c16)]), sU1_base_u32 = cvta_shared_u32(&sU1[ld_r0 * D16 + tc_dv_swz16(ld_r0, ld_c16)]);",
            "    const int64_t kv_row_step = static_cast<int64_t>(ROWS_PER_IT) * HEAD_DIM, kv_tile_step = static_cast<int64_t>(BKV) * HEAD_DIM;",
            *_emit_fa_kv_cp_async_lambdas("load_u_inner", "load_u_bound", "U_b"), *transform_u_to_k,
            *_emit_fa_q_stage_and_ldmatrix("tc_dv_swz16"), *_emit_fa_ro_zero_init(), *_emit_fa_kv_bounds(cfg),
        ]
        main_loop = _emit_fa_3zone_loop(swz_fn="tc_dv_swz16", dual_u=True, ptr_inits=["        const uint16_t* gU_cur = U_b + static_cast<int64_t>(t_beg * BKV + ld_r0) * HEAD_DIM + ld_c16 * 8;"], first_tile_inner="load_u_inner(sU0_base_u32, gU_cur, kv_row_step);", first_tile_bound="load_u_bound(sU0_base_u32, gU_cur, kv_row_step, t_beg * BKV, KV_len);", advance_line="gU_cur += kv_tile_step;", bound_body=_dv_tile(is_inner=False), inner_body=_dv_tile(is_inner=True))
        return (_emit_fa_fwd_kernel(
            ctx, kname=kname, kernel_kind=KernelKind.TC_DUAL_VIEW_FA, swz_fn_name="tc_dv_swz16", qk_fn_name="tc_dv_qk_mma", pv_fn_name="tc_dv_pv_mma", smem_tiles=3, params=params,
            extra_constexprs=[f"    constexpr int HALF_D = {half_d}, PAIRS_PER_LANE = {pairs_per_lane};"],
            smem_decls=["    u128_t* sK = smem_raw, *sU0 = sK + BKV * D16, *sU1 = sU0 + BKV * D16;"], header_setup=header_setup, main_loop_lines=main_loop, batch_var="b",
            tile_config=(("bq", cfg.bq), ("bkv", cfg.bkv), ("head_dim", cfg.head_dim), ("causal", cfg.causal), ("causal_diag", cfg.causal_diag), ("window_size", cfg.window_size), ("softcap", cfg.softcap), ("scale", cfg.scale), ("norm_eps", float(eff_norm_eps)), ("rope_style", r_style), ("apply_k_norm", apply_k_norm), ("apply_k_rope", apply_k_rope), ("rope_theta", rope_theta), ("rope_inverse", rope_inverse), ("save_lse", cfg.save_lse)),
            features=["shared_payload_dual_view", "single_kv_pool_U", *(["on_the_fly_rmsnorm_K"] if apply_k_norm else ["no_k_norm"]), *(["on_the_fly_rope_K", f"rope:{r_style}", f"rope_theta={rope_theta:g}", *(["rope_inverse"] if rope_inverse else [])] if apply_k_rope else ["no_k_rope"]), "mma.sync.m16n8k16.bf16.qk", "mma.sync.m16n8k16.bf16.pv", "ldmatrix.m8n8.x4", "ldmatrix.m8n8.x4.trans", "cp.async.u_double_buf", "__SWZ_TAG__", f"head_dim={cfg.head_dim}", f"tile={cfg.bq}x{cfg.bkv}", *_fa_guard_features(cfg), *(["save_lse"] if cfg.save_lse else []), *ctx.ep_feats],
            swizzle_bits=swizzle_bits, swizzle_base=swizzle_base, swizzle_shift=swizzle_shift,
        ),)

    if eff_paged:
        ir_ps = int(prog.indirect_domain.page_size) if (prog is not None and prog.indirect_domain is not None and prog.indirect_domain.page_size > 0) else int(meta.get("page_size", 16))
        ir_hq = int(meta.get("num_q_heads", 1))
        eff_ps = int(ir_ps if page_size is None else page_size)
        if eff_ps < 1:
            raise ValueError(f"page_size must be >= 1, got page_size={eff_ps}")
        eff_hq, eff_hkv = max(1, int(ir_hq if num_q_heads is None else num_q_heads)), max(1, int(meta.get("num_kv_heads", ir_hq) if num_kv_heads is None else num_kv_heads))
        if eff_hq % eff_hkv != 0:
            raise ValueError(f"num_q_heads ({eff_hq}) must be divisible by num_kv_heads ({eff_hkv})")
        gqa_ratio = eff_hq // eff_hkv
        kv_atom_nvfp4 = bool(prog is not None and len(prog.inputs) >= 2 and prog.inputs[1].primary_atom == TensorAtom.NVFP4_E2M1)
        eff_shared_pool = bool(shared_kv_pool) if shared_kv_pool is not None else bool(
            meta.get("shared_kv_pool", False)
            or (isinstance(eff_kvc_raw, KVCacheCodec) and (eff_kvc_raw.key_value_tied or eff_kvc_raw.kv_mode in ("tied_kv", "mla_latent")))
        )
        use_nvfp4_kv = bool(nvfp4_kv) if nvfp4_kv is not None else bool(eff_shared_pool or kv_atom_nvfp4 or _codec_is_nvfp4(eff_kvc_raw) or (eff_ig is not None))
        if use_nvfp4_kv:
            eff_q_cd = _resolve_fa_q_codomain(prog, q_codomain)
            ctx = _prepare_fa_fwd(
                prog, bq=(64 if bq is None else bq), bkv=(64 if bkv is None else bkv),
                head_dim=head_dim, head_dim_v=head_dim_v, causal=causal, softcap=softcap,
                window_size=window_size, scale=scale, causal_diag=causal_diag, save_lse=save_lse,
                epilogue_ops=epilogue_ops, plan=plan, default_save_lse=False,
                out_codomain=out_codomain, out_bf16=out_bf16, require_bkv64=True, allow_asym_hd=True,
            )
            cfg = ctx.cfg
            ig_tag = [f"ig_{eff_ig.topology}"] if eff_ig is not None else []
            pool_tag = ["sharedkv"] if eff_shared_pool else []
            out_tag = [f"out_{ctx.out_codomain.value}"] if ctx.out_codomain != ExecCodomain.BF16 else []
            kname = sanitize_ident(
                kernel_name or f"sm120_tc_nvfp4_paged_fa_{prog.name if prog is not None else 'paged_fa'}_"
                + "_".join([f"dk{cfg.head_dim}dv{cfg.head_dim_v}", f"p{eff_ps}", f"hq{eff_hq}hkv{eff_hkv}", *pool_tag, *ig_tag, *out_tag, *_fa_guard_tags(cfg, eff_eps=ctx.eff_eps)])
            )
            return (_emit_nvfp4_paged_fa_kernel(
                ctx, prog=prog, kname=kname, eff_ps=eff_ps, eff_hq=eff_hq, eff_hkv=eff_hkv,
                q_codomain=eff_q_cd, shared_kv_pool=eff_shared_pool, v_dim_offset=int(v_dim_offset),
                index_gather=eff_ig, explicit_causal_diag=causal_diag,
                swizzle_bits=swizzle_bits, swizzle_base=swizzle_base, swizzle_shift=swizzle_shift,
            ),)
        if eff_ig is not None:
            raise NotImplementedError("TODO: SM 120 BF16 paged FlashAttention with IndexGatherSpec requires nvfp4_kv=True")
        if eff_shared_pool:
            raise NotImplementedError("TODO: SM 120 BF16 paged FlashAttention with shared_kv_pool requires nvfp4_kv=True")
        ctx = _prepare_fa_fwd(prog, bq=bq, bkv=bkv, head_dim=head_dim, head_dim_v=head_dim_v, causal=causal, softcap=softcap, window_size=window_size, scale=scale, causal_diag=causal_diag, save_lse=save_lse, epilogue_ops=epilogue_ops, plan=plan, default_save_lse=False, out_codomain=out_codomain, out_bf16=out_bf16)
        cfg = ctx.cfg
        kname = sanitize_ident(kernel_name or f"sm120_tc_paged_fa_{prog.name if prog is not None else 'paged_fa'}_{'_'.join([f'd{cfg.head_dim}', f'p{eff_ps}', f'hq{eff_hq}hkv{eff_hkv}', f'q{cfg.bq}kv{cfg.bkv}', *_fa_guard_tags(cfg, eff_eps=ctx.eff_eps)])}")
        params = [("const uint16_t* __restrict__ Q", "Q", "ptr"), ("const uint16_t* __restrict__ K_cache", "K_cache", "ptr"), ("const uint16_t* __restrict__ V_cache", "V_cache", "ptr"), ("const int32_t* __restrict__ block_tables", "block_tables", "ptr"), ("const int32_t* __restrict__ seq_lens", "seq_lens", "ptr"), _fa_out_ptr_param(ctx), *([("float* __restrict__ LSE", "LSE", "ptr")] if cfg.save_lse else []), ("int32_t batch_seqs", "batch_seqs", "i32"), ("int32_t Q_len", "Q_len", "i32"), ("int32_t max_pages", "max_pages", "i32"), *_fa_dyadic_params(ctx), *ctx.ep_params]
        diag_expr = f"{int(causal_diag)}" if causal_diag is not None else "((KV_len >= Q_len) ? (KV_len - Q_len + 1) : 1)"
        header_setup = [
            "    const int32_t q0 = static_cast<int32_t>(blockIdx.x) * BQ, b_flat = static_cast<int32_t>(blockIdx.y), b_seq = b_flat / NUM_Q_HEADS, h_kv = (b_flat - b_seq * NUM_Q_HEADS) / GQA_RATIO; if (b_seq >= batch_seqs || q0 >= Q_len) return;",
            "    const int32_t KV_len = seq_lens[b_seq]; const int32_t* bt = block_tables + static_cast<int64_t>(b_seq) * max_pages;",
            *_emit_fa_common_thread_and_ro_init(),
            "    const uint16_t* Q_b = Q + static_cast<int64_t>(b_flat) * Q_len * HEAD_DIM;",
            "    const uint32_t sK_base_u32 = cvta_shared_u32(&sK[ld_r0 * D16 + tc_pfa_swz16(ld_r0, ld_c16)]), sV_base_u32 = cvta_shared_u32(&sV[ld_r0 * D16 + tc_pfa_swz16(ld_r0, ld_c16)]); const int64_t q_row_step = static_cast<int64_t>(ROWS_PER_IT) * HEAD_DIM;",
            "    auto load_paged_kv = [&](uint32_t smem_base, const uint16_t* cache_ptr, int32_t k_start) {\n        #pragma unroll\n        for (int it = 0; it < LOAD_ITERS; ++it) { const int32_t k_row = k_start + ld_r0 + it * ROWS_PER_IT; if (k_row < KV_len) { const int32_t page_idx = k_row / PAGE_SIZE, page_off = k_row - page_idx * PAGE_SIZE; cp_async_16B_u32(smem_base + static_cast<uint32_t>(it) * SMEM_IT_BYTES, cache_ptr + ((static_cast<int64_t>(bt[page_idx]) * NUM_KV_HEADS + h_kv) * PAGE_SIZE + page_off) * HEAD_DIM + ld_c16 * 8); } else cp_async_16B_zfill_u32(smem_base + static_cast<uint32_t>(it) * SMEM_IT_BYTES, cache_ptr, 0); } };",
            *_emit_fa_q_stage_and_ldmatrix("tc_pfa_swz16", row_step_var="q_row_step"), *_emit_fa_ro_zero_init(), *_emit_fa_kv_bounds(cfg, diag_expr=diag_expr, compute_inner=False),
        ]
        main_loop = [
            "    if (t_beg < t_end) {", *_emit_fa_ld_base_setup("tc_pfa_swz16"),
            "        load_paged_kv(sK_base_u32, K_cache, t_beg * BKV); cp_async_commit();",
            "        for (int32_t tile = t_beg; tile < t_end; ++tile) { const int32_t k0 = tile * BKV; cp_async_wait<0>(); __syncthreads(); load_paged_kv(sV_base_u32, V_cache, k0); cp_async_commit(); union { float s[KV_N8][4]; uint32_t p[KV_K16][4]; } sp;",
            "            if (warp_active) { tc_pfa_qk_mma(sp.s, rQ, sK_ld_base);", *_emit_fa_softmax_step(cfg, is_inner=False, use_dyn_diag=True, indent="                "), "            }",
            "            cp_async_wait<0>(); __syncthreads(); if (tile + 1 < t_end) { load_paged_kv(sK_base_u32, K_cache, (tile + 1) * BKV); cp_async_commit(); } if (warp_active) tc_pfa_pv_mma(rO, sp.p, sV_ld_base); }", "    }",
        ]
        return (_emit_fa_fwd_kernel(
            ctx, kname=kname, kernel_kind=KernelKind.TC_PAGED_FA, swz_fn_name="tc_pfa_swz16", qk_fn_name="tc_pfa_qk_mma", pv_fn_name="tc_pfa_pv_mma", smem_tiles=2, params=params,
            extra_constexprs=[f"    constexpr int PAGE_SIZE = {eff_ps}, NUM_Q_HEADS = {eff_hq}, NUM_KV_HEADS = {eff_hkv}, GQA_RATIO = {gqa_ratio};"],
            smem_decls=["    u128_t* sK = smem_raw, *sV = smem_raw + BKV * D16;"], header_setup=header_setup, main_loop_lines=main_loop, batch_var="b_flat",
            tile_config=(("bq", cfg.bq), ("bkv", cfg.bkv), ("head_dim", cfg.head_dim), ("page_size", eff_ps), ("num_q_heads", eff_hq), ("num_kv_heads", eff_hkv), ("causal", cfg.causal), ("window_size", cfg.window_size), ("softcap", cfg.softcap), ("scale", cfg.scale), ("save_lse", cfg.save_lse)),
            features=["mma.sync.m16n8k16.bf16.paged_qk", "mma.sync.m16n8k16.bf16.paged_pv", "indirect:paged_kv", "ldmatrix.m8n8.x4", "ldmatrix.m8n8.x4.trans", "cp.async.paged_kv_double_buf", "__SWZ_TAG__", f"head_dim={cfg.head_dim}", f"page_size={eff_ps}", f"gqa={eff_hq}:{eff_hkv}", f"tile={cfg.bq}x{cfg.bkv}", *_fa_guard_features(cfg, dynamic_diag=True), *(["save_lse"] if cfg.save_lse else []), *ctx.ep_feats],
            swizzle_bits=swizzle_bits, swizzle_base=swizzle_base, swizzle_shift=swizzle_shift,
            total_batch_expr="(static_cast<int64_t>(batch_seqs) * NUM_Q_HEADS)",
        ),)

    ctx = _prepare_fa_fwd(prog, bq=bq, bkv=bkv, head_dim=head_dim, head_dim_v=head_dim_v, causal=causal, softcap=softcap, window_size=window_size, scale=scale, causal_diag=causal_diag, save_lse=save_lse, epilogue_ops=epilogue_ops, plan=plan, default_save_lse=True, out_codomain=out_codomain, out_bf16=out_bf16)
    cfg = ctx.cfg
    eff_skv = max(1, int(split_kv if split_kv > 1 else ctx.plan.split_factor))
    eff_kvc, kv_helpers, kv_feats = _resolve_fa_kv_codec_helpers(prog, kv_codec)
    if eff_skv > 1:
        kbase = sanitize_ident(kernel_name or f"sm120_tc_splitkv_{prog.name if prog is not None else 'fa'}_{'_'.join([f'skv{eff_skv}', f'd{cfg.head_dim}', f'q{cfg.bq}kv{cfg.bkv}', *_fa_guard_tags(cfg, include_lse=False)])}")
        stage1 = _emit_standard_fa_stage1(ctx, kname=sanitize_ident(f"{kbase}_s1_partial"), pfx="tc_skv", split_kv=eff_skv, extra_helpers=kv_helpers, extra_feats=kv_feats, extra_tcfg=(("kv_codec", eff_kvc.label()),) if eff_kvc is not None else (), swizzle_bits=swizzle_bits, swizzle_base=swizzle_base, swizzle_shift=swizzle_shift)
        eff_save_lse = bool(True if save_lse is None else save_lse)
        s2_params = [("const float* __restrict__ O_partial", "O_partial", "ptr"), ("const float* __restrict__ LSE_partial", "LSE_partial", "ptr"), _fa_out_ptr_param(ctx), *([("float* __restrict__ LSE", "LSE", "ptr")] if eff_save_lse else []), ("int32_t batch", "batch", "i32"), ("int32_t Q_len", "Q_len", "i32"), *_fa_dyadic_params(ctx), *ctx.ep_params]
        s2_val_e = _ep_wrap("out_val", "d", "out_idx", bool(ctx.ep_fn_lines), ctx.ep_call_suffix)
        if ctx.out_codomain == ExecCodomain.I8:
            s2_tot_e = "(static_cast<int64_t>(batch) * static_cast<int64_t>(Q_len) * HEAD_DIM)"
            s2_tail_off = emit_tail_scale_offset_c_expr(s2_tot_e, elem_bytes=1)
            s2_store = [
                f"    const float o_blk_sc = sm120_dyadic_inv_scale_f32(dyadic_m, dyadic_shift);",
                f"    const int32_t fx_v = sm120_f32_to_fixed_i32({s2_val_e}, 16);",
                "    const uint32_t h0 = sm120_sr_hash_u32(prng_seed, static_cast<uint32_t>(out_idx)), h1 = sm120_sr_hash_u32(prng_seed, static_cast<uint32_t>(out_idx) ^ 0x9E3779B9U);",
                "    const int8_t q_i8 = sm120_dyadic_sr_i32_to_i8(fx_v, dyadic_m, dyadic_shift + 16, h0, h1);",
                *(
                    _emit_codec_page_i8_store_stmt("out_idx", "q_i8", "o_blk_sc", ctx.output_page, indent="    ")
                    if ctx.output_page is not None
                    else [f"    O[out_idx] = q_i8; if ((out_idx & 63LL) == 0LL) reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(O) + ({s2_tail_off}))[out_idx >> 6] = o_blk_sc;"]
                ),
            ]
        elif ctx.out_codomain == ExecCodomain.F32:
            s2_store = [f"    O[out_idx] = {s2_val_e};"]
        else:
            s2_store = [f"    O[out_idx] = f32_to_bf16_rn({s2_val_e});"]
        s2_body = [
            f"    constexpr int SPLIT_KV = {eff_skv}, HEAD_DIM = {cfg.head_dim};",
            "    const int32_t q = static_cast<int32_t>(blockIdx.x), b = static_cast<int32_t>(blockIdx.y), d = static_cast<int32_t>(threadIdx.x); if (b >= batch || q >= Q_len || d >= HEAD_DIM) return;",
            "    const int64_t bh_q_stride = static_cast<int64_t>(batch) * Q_len, lse_off = static_cast<int64_t>(b) * Q_len + q; float lse_vals[SPLIT_KV], m_max = -__uint_as_float(0x7F800000U);",
            "    #pragma unroll\n    for (int sp = 0; sp < SPLIT_KV; ++sp) { const float lv = LSE_partial[static_cast<int64_t>(sp) * bh_q_stride + lse_off]; lse_vals[sp] = lv; if (lv > -1.0e30f && lv > m_max) m_max = lv; }",
            "    float acc = 0.0f, sum_w = 0.0f, final_lse = -__uint_as_float(0x7F800000U);",
            "    if (m_max > -1.0e30f) {\n        #pragma unroll\n        for (int sp = 0; sp < SPLIT_KV; ++sp) { const float lv = lse_vals[sp]; if (lv > -1.0e30f) { const float w = expf(lv - m_max); sum_w += w; acc = fmaf(w, O_partial[(static_cast<int64_t>(sp) * bh_q_stride + lse_off) * HEAD_DIM + d], acc); } }\n        final_lse = (sum_w > 0.0f) ? (m_max + logf(sum_w)) : -__uint_as_float(0x7F800000U); }",
            "    const float out_val = (sum_w > 0.0f) ? (acc / sum_w) : 0.0f; const int64_t out_idx = lse_off * HEAD_DIM + d; (void)out_idx;",
            *s2_store,
            *(["    if (d == 0 && LSE != nullptr) LSE[lse_off] = final_lse;"] if eff_save_lse else []),
        ]
        ep_pbinds_fa = tuple((pn, "ep_in", str(i)) for i, (_, pn, ct) in enumerate(ctx.ep_params) if ct == "ptr")
        stage2 = _emit_tc_kernel(
            kname=sanitize_ident(f"{kbase}_s2_combine"), helpers=[TC_NVRTC_PRELUDE, *ctx.ep_fn_lines], params=s2_params, body_stmts=s2_body,
            program_kind="tc_splitkv_fa_s2", monoid_kind=MonoidKind.ONLINE_SOFTMAX, tile_config=(("split_kv", eff_skv), ("head_dim", cfg.head_dim), ("save_lse", eff_save_lse), ("out_codomain", ctx.out_codomain.value)),
            epilogue_ops=ctx.eff_eps, threads=cfg.head_dim, smem_bytes=0,
            features=["alg_c1_lifted_lse_combine", "empty_partition_neginf_safe", f"split_kv={eff_skv}", f"head_dim={cfg.head_dim}", f"tile={cfg.bq}x{cfg.bkv}", *_fa_guard_features(cfg), *(["save_lse"] if eff_save_lse else []), *_fa_out_features(ctx), *ctx.ep_feats],
            stage_role=StageRole.TC_SPLITKV_FA_S2, output_param_names=tuple(p[1] for p in s2_params if p[2] == "ptr" and p[1] in ("O", "LSE")), launch_bounds=cfg.head_dim,
            ptr_bindings=(("O_partial", "scratch_in", "splitkv_partial"), ("LSE_partial", "scratch_in", "splitkv_lse"), ("O", "out_edge", "0"), *([("LSE", "out_edge", "1")] if eff_save_lse else ()), *ep_pbinds_fa),
        )
        return stage1, stage2
    kname = sanitize_ident(kernel_name or f"sm120_tc_fa_{prog.name if prog is not None else 'fa'}_{'_'.join([f'd{cfg.head_dim}', f'q{cfg.bq}kv{cfg.bkv}', *_fa_guard_tags(cfg, eff_eps=ctx.eff_eps)])}")
    return (_emit_standard_fa_stage1(ctx, kname=kname, pfx="tc_fa", split_kv=None, extra_helpers=kv_helpers, extra_feats=[*(["save_lse"] if cfg.save_lse else []), *kv_feats, *ctx.ep_feats], extra_tcfg=(("kv_codec", eff_kvc.label()),) if eff_kvc is not None else (), swizzle_bits=swizzle_bits, swizzle_base=swizzle_base, swizzle_shift=swizzle_shift),)


def compile_and_load_tc_kernel(source: Sm120JitKernelSource, *, device: int = 0, cache: Sm120JitCache | None = None) -> Sm120CompiledKernel:
    return (cache or get_default_sm120_jit_cache()).get_or_compile(source, device=device)


# ---- 4. Native Blackwell SM 120 Zero-Float-Dequant MXFP8 / MXFP4 / Sub4-I8 Wire GEMMs ----

_PTX_I2F_RE = re.compile(r"\bcvt(?:\.[a-z0-9]+)*\.f(?:16|32|64)\.(?:s|u)(?:8|16|32|64)\b")
_PTX_F2I_RE = re.compile(r"\bcvt(?:\.[a-z0-9]+)*\.(?:s|u)(?:8|16|32|64)\.f(?:16|32|64)\b")
_PTX_BF16_CVT_RE = re.compile(r"\bcvt(?:\.[a-z0-9]+)*\.bf16")


def _require_sm120_torch_device(device: Any) -> int:
    import torch

    if not torch.cuda.is_available():
        raise NotImplementedError("TODO: SM 120 TC GEMM targets CUDA SM 120 only; CUDA is unavailable.")
    dev = torch.device(device)
    if dev.type != "cuda":
        raise NotImplementedError(f"TODO: SM 120 TC GEMM targets CUDA SM 120 only; got device {dev!r}.")
    dev_idx = torch.cuda.current_device() if dev.index is None else int(dev.index)
    major, minor = torch.cuda.get_device_capability(dev_idx)
    if major < 12:
        raise NotImplementedError(
            f"TODO: SM 120 TC GEMM targets CUDA SM 120 (cc >= 12.0) only; got {major}.{minor} on cuda:{dev_idx}."
        )
    return dev_idx


def _validate_wire_gemm_tile(
    bm: int,
    bn: int,
    bk: int,
    stages: int,
    *,
    require_even_tn: bool = False,
) -> tuple[int, int, int, int, int, int, int, int]:
    ebm, ebn, ebk, estg = int(bm), int(bn), int(bk), int(stages)
    if ebm not in (16, 32, 64):
        raise ValueError(f"SM 120 wire TC GEMM requires bm in (16, 32, 64), got {ebm}")
    if ebn not in (32, 64, 128):
        raise ValueError(f"SM 120 wire TC GEMM requires bn in (32, 64, 128), got {ebn}")
    if ebk not in (64, 128):
        raise ValueError(f"SM 120 wire TC GEMM requires bk in (64, 128), got {ebk}")
    if estg not in (2, 3):
        raise ValueError(f"SM 120 wire TC GEMM requires stages in (2, 3), got {estg}")
    if ebm == 16:
        wm, wn = 1, 4
        if require_even_tn and ebn < 64:
            raise ValueError(f"SM 120 wire TC GEMM with bm=16 and even tn requires bn >= 64, got {ebn}")
    else:
        wm, wn = 2, 2
    tm, tn = ebm // (wm * 16), ebn // (wn * 8)
    if require_even_tn and ((tn & 1) != 0 or tn < 2):
        raise ValueError(f"SM 120 wire TC GEMM requires even tn >= 2, got tn={tn} for bm={ebm}, bn={ebn}")
    return ebm, ebn, ebk, estg, wm, wn, tm, tn


def _choose_sm120_decode_split_k(
    *,
    m: int,
    n_g: int,
    k_g: int,
    groups: int,
    bn: int,
    bk: int,
    split_k: int | None,
    min_active_ctas: int = 170,
    max_split_k: int = 16,
) -> int:
    n_kt = max(1, (int(k_g) + int(bk) - 1) // int(bk))
    if split_k is not None:
        sk = int(split_k)
        if sk < 1:
            raise ValueError(f"split_k must be >= 1, got {sk}")
        return max(1, min(sk, n_kt))
    if int(m) > 16 or n_kt < 4:
        return 1
    g_n = max(1, (int(n_g) + int(bn) - 1) // int(bn))
    base_ctas = g_n * max(1, int(groups))
    if base_ctas >= int(min_active_ctas):
        return 1
    need = (int(min_active_ctas) + base_ctas - 1) // base_ctas
    cap = min(int(max_split_k), max(1, n_kt // 4))
    return max(1, min(need, cap))


def _emit_wire_gemm_epilogue(
    *,
    bm: int,
    bn: int,
    tm: int,
    tn: int,
    wn: int,
    threads: int,
    groups: int,
    out_mode: str,
    has_a_row_scale: bool,
    acc_is_i32: bool = False,
    extra_col_scale: str = "",
    extra_gscale: str = "",
    split_k_capable: bool = True,
    dyadic_scale: bool = True,
    nullable_scales: bool = False,
    i32_frac_bits: int = 16,
) -> list[str]:
    acc_e = (lambda i: f"sm120_i32_to_f32_no_i2f(acc[mi][ni][{i}])") if acc_is_i32 else (lambda i: f"acc[mi][ni][{i}]")
    gs_e = f" * {extra_gscale}[0]" if extra_gscale else ""
    if has_a_row_scale:
        if nullable_scales:
            r0_decl = f"        const float s_r0 = (r0 < M) ? (((A_row_scale != nullptr) ? A_row_scale[r0] : 1.0f){gs_e}) : 0.0f;"
            r1_decl = f"        const float s_r1 = (r1 < M) ? (((A_row_scale != nullptr) ? A_row_scale[r1] : 1.0f){gs_e}) : 0.0f;"
            r_loc_expr = f"(((A_row_scale != nullptr) ? A_row_scale[r] : 1.0f){gs_e})"
        else:
            r0_decl = f"        const float s_r0 = (r0 < M) ? (A_row_scale[r0]{gs_e}) : 0.0f;"
            r1_decl = f"        const float s_r1 = (r1 < M) ? (A_row_scale[r1]{gs_e}) : 0.0f;"
            r_loc_expr = f"(A_row_scale[r]{gs_e})"
        r0_mul, r1_mul = " * s_r0", " * s_r1"
    elif extra_gscale:
        r0_decl = f"        const float s_r0 = {extra_gscale}[0];"
        r1_decl = "        const float s_r1 = s_r0;"
        r_loc_expr = f"{extra_gscale}[0]"
        r0_mul, r1_mul = " * s_r0", " * s_r1"
    else:
        r0_decl, r1_decl, r0_mul, r1_mul = "", "", "", ""
        r_loc_expr = "1.0f"
    if extra_col_scale:
        if nullable_scales:
            c0_mul = f" * ((({extra_col_scale}) != nullptr) ? {extra_col_scale}[c0] : 1.0f)"
            c1_mul = f" * ((({extra_col_scale}) != nullptr) ? {extra_col_scale}[c1] : 1.0f)"
            c_loc_expr = f"((({extra_col_scale}) != nullptr) ? {extra_col_scale}[c] : 1.0f)"
        else:
            c0_mul = f" * {extra_col_scale}[c0]"
            c1_mul = f" * {extra_col_scale}[c1]"
            c_loc_expr = f"{extra_col_scale}[c]"
    else:
        c0_mul, c1_mul = "", ""
        c_loc_expr = "1.0f"

    def _i32_store_expr(raw_i32_e: str, sr_e: str, sc_e: str) -> str:
        if nullable_scales and (has_a_row_scale or extra_col_scale):
            cond_parts: list[str] = []
            if has_a_row_scale:
                cond_parts.append("(A_row_scale != nullptr)")
            if extra_col_scale:
                cond_parts.append(f"({extra_col_scale} != nullptr)")
            cond = " || ".join(cond_parts)
            return f"(({cond}) ? sm120_f32_to_fixed_i32(sm120_i32_to_f32_no_i2f({raw_i32_e}) * ({sr_e}) * ({sc_e}), {i32_frac_bits}) : ({raw_i32_e}))"
        if has_a_row_scale or extra_col_scale:
            return f"sm120_f32_to_fixed_i32(sm120_i32_to_f32_no_i2f({raw_i32_e}) * ({sr_e}) * ({sc_e}), {i32_frac_bits})"
        return raw_i32_e

    # Vectorized 4xi8 SWAR + dyadic UE8M0 quantization epilogue for the final N-tile CTA.
    def _emit_last_cta_i8_quantize(indent: str) -> list[str]:
        scale_lines = (
            [
                f"{indent}    float o_sc = 1.0f, inv_sc = 0.0f;",
                f"{indent}    sm120_ue8m0_dyadic_scale_from_amax_u32(amax_u, o_sc, inv_sc);",
            ]
            if dyadic_scale
            else [
                f"{indent}    const float amax = __uint_as_float(amax_u);",
                f"{indent}    const float o_sc = (amax > 1.0e-12f) ? (amax * (1.0f / 127.0f)) : 1.0f;",
                f"{indent}    const float inv_sc = (amax > 1.0e-12f) ? (127.0f / amax) : 0.0f;",
            ]
        )
        return [
            f"{indent}if (tid < {bm}) {{",
            f"{indent}    const int32_t r = bm0 + tid;",
            f"{indent}    if (r < M) {{ sRowAmaxOut[tid] = tmp_amax_u32[r]; tmp_amax_u32[r] = 0U; }}",
            f"{indent}}}",
            f"{indent}if (tid == 0) tmp_done[blockIdx.y] = 0U;",
            f"{indent}__syncthreads();",
            f"{indent}const bool vec4_ok = ((total_n & 3LL) == 0LL) && ((reinterpret_cast<uintptr_t>(O_i8) & 3ULL) == 0ULL) && ((reinterpret_cast<uintptr_t>(tmp_f32) & 15ULL) == 0ULL);",
            f"{indent}for (int32_t r_loc = 0; r_loc < {bm}; ++r_loc) {{",
            f"{indent}    const int32_t r = bm0 + r_loc;",
            f"{indent}    if (r >= M) break;",
            f"{indent}    const uint32_t amax_u = sRowAmaxOut[r_loc];",
            *scale_lines,
            f"{indent}    if (tid == 0) O_row_scale[r] = o_sc;",
            f"{indent}    const int64_t row_off = static_cast<int64_t>(r) * total_n;",
            f"{indent}    if (vec4_ok) {{",
            f"{indent}        const int32_t n4 = static_cast<int32_t>(total_n >> 2);",
            f"{indent}        const float4* src4 = reinterpret_cast<const float4*>(tmp_f32 + row_off);",
            f"{indent}        uint32_t* dst4 = reinterpret_cast<uint32_t*>(O_i8 + row_off);",
            f"{indent}        for (int32_t c4 = tid; c4 < n4; c4 += {threads}) {{",
            f"{indent}            const float4 vf = src4[c4];",
            f"{indent}            dst4[c4] = sm120_f32x4_sr_to_i8x4_no_f2i(vf.x * inv_sc, vf.y * inv_sc, vf.z * inv_sc, vf.w * inv_sc, prng_seed, static_cast<uint32_t>(row_off + (c4 << 2)));",
            f"{indent}        }}",
            f"{indent}    }} else {{",
            f"{indent}        for (int32_t c = tid; c < static_cast<int32_t>(total_n); c += {threads}) {{",
            f"{indent}            const float v = tmp_f32[row_off + c] * inv_sc;",
            f"{indent}            const uint32_t h = sm120_sr_hash_u32(prng_seed, static_cast<uint32_t>(row_off + c));",
            f"{indent}            O_i8[row_off + c] = sm120_f32_sr_to_i8_no_f2i(v, h);",
            f"{indent}        }}",
            f"{indent}    }}",
            f"{indent}}}",
        ]

    # Direct (split_k == 1) store for f32 / bf16 / i32.
    def _emit_direct_non_i8(indent: str) -> list[str]:
        if out_mode == "i32":
            sc0_s = f"((({extra_col_scale}) != nullptr) ? {extra_col_scale}[c0] : 1.0f)" if (extra_col_scale and nullable_scales) else (f"{extra_col_scale}[c0]" if extra_col_scale else "1.0f")
            sc1_s = f"((({extra_col_scale}) != nullptr) ? {extra_col_scale}[c1] : 1.0f)" if (extra_col_scale and nullable_scales) else (f"{extra_col_scale}[c1]" if extra_col_scale else "1.0f")
            sr0_s = "s_r0" if r0_decl else "1.0f"
            sr1_s = "s_r1" if r1_decl else "1.0f"
            st0 = _i32_store_expr("acc[mi][ni][0]", sr0_s, sc0_s)
            st1 = _i32_store_expr("acc[mi][ni][1]", sr0_s, sc1_s)
            st2 = _i32_store_expr("acc[mi][ni][2]", sr1_s, sc0_s)
            st3 = _i32_store_expr("acc[mi][ni][3]", sr1_s, sc1_s)
        else:
            st = (lambda expr: f"f32_to_bf16_rn({expr})") if out_mode == "bf16" else (lambda expr: expr)
            st0 = st(f"{acc_e(0)}{r0_mul}{c0_mul}")
            st1 = st(f"{acc_e(1)}{r0_mul}{c1_mul}")
            st2 = st(f"{acc_e(2)}{r1_mul}{c0_mul}")
            st3 = st(f"{acc_e(3)}{r1_mul}{c1_mul}")
        return [
            f"{indent}#pragma unroll\n{indent}for (int mi = 0; mi < {tm}; ++mi) {{",
            f"{indent}    const int32_t r0 = bm0 + wm_id * {tm * 16} + mi * 16 + g_id, r1 = r0 + 8;",
            *([f"{indent}{r0_decl.lstrip()}", f"{indent}{r1_decl.lstrip()}"] if r0_decl else []),
            f"{indent}    #pragma unroll\n{indent}    for (int ni = 0; ni < {tn}; ++ni) {{",
            f"{indent}        const int32_t c0 = bn0 + wn_id * {tn * 8} + ni * 8 + t_id, c1 = c0 + 1;",
            f"{indent}        if (r0 < M && c0 < N) O[static_cast<int64_t>(r0) * total_n + g_col_off + c0] = {st0};",
            f"{indent}        if (r0 < M && c1 < N) O[static_cast<int64_t>(r0) * total_n + g_col_off + c1] = {st1};",
            f"{indent}        if (r1 < M && c0 < N) O[static_cast<int64_t>(r1) * total_n + g_col_off + c0] = {st2};",
            f"{indent}        if (r1 < M && c1 < N) O[static_cast<int64_t>(r1) * total_n + g_col_off + c1] = {st3};",
            f"{indent}    }}",
            f"{indent}}}",
        ]

    # Split-K (> 1) partial store + self-resetting last-split tile reduction.
    def _emit_splitk_epilogue(indent: str) -> list[str]:
        sp_ptr_decl = (
            f"{indent}int32_t* sp_buf = reinterpret_cast<int32_t*>(tmp_split);"
            if acc_is_i32
            else f"{indent}float* sp_buf = tmp_split;"
        )
        sum_decl = f"{indent}    int32_t sum_v = 0;" if acc_is_i32 else f"{indent}    float sum_v = 0.0f;"
        if out_mode == "i32":
            val_store = [
                f"{indent}    const float sr = {r_loc_expr}, sc = {c_loc_expr}; (void)sr; (void)sc;",
                f"{indent}    O[elem_off] = {_i32_store_expr('sum_v', 'sr', 'sc')};",
            ]
        elif out_mode == "bf16":
            val_e = "sm120_i32_to_f32_no_i2f(sum_v)" if acc_is_i32 else "sum_v"
            val_store = [
                f"{indent}    const float val = ({val_e}) * ({r_loc_expr}) * ({c_loc_expr});",
                f"{indent}    O[elem_off] = f32_to_bf16_rn(val);",
            ]
        elif out_mode == "f32":
            val_e = "sm120_i32_to_f32_no_i2f(sum_v)" if acc_is_i32 else "sum_v"
            val_store = [
                f"{indent}    const float val = ({val_e}) * ({r_loc_expr}) * ({c_loc_expr});",
                f"{indent}    O[elem_off] = val;",
            ]
        else:
            val_e = "sm120_i32_to_f32_no_i2f(sum_v)" if acc_is_i32 else "sum_v"
            val_store = [
                f"{indent}    const float val = ({val_e}) * ({r_loc_expr}) * ({c_loc_expr});",
                f"{indent}    tmp_f32[elem_off] = val;",
                f"{indent}    const uint32_t au = __float_as_uint(fabsf(val));",
                f"{indent}    if (au != 0U) atomicMax(&sRowAmaxU32[r_loc], au);",
            ]
        i8_tail = (
            [
                f"{indent}__syncthreads();",
                f"{indent}if (tid < tile_rows) {{",
                f"{indent}    const uint32_t rm_u = sRowAmaxU32[tid];",
                f"{indent}    if (rm_u != 0U) atomicMax(&tmp_amax_u32[bm0 + tid], rm_u);",
                f"{indent}}}",
                f"{indent}__syncthreads();",
                f"{indent}if (tid == 0) {{",
                f"{indent}    const uint32_t expected = static_cast<uint32_t>((N + {bn - 1}) / {bn}) * {groups}U;",
                f"{indent}    const uint32_t prev = sm120_atom_add_acq_rel_gpu_u32(&tmp_done[blockIdx.y], 1U);",
                f"{indent}    sIsLast[0] = (prev + 1U == expected) ? 1U : 0U;",
                f"{indent}}}",
                f"{indent}__syncthreads();",
                f"{indent}if (sIsLast[0] != 0U) {{",
                *_emit_last_cta_i8_quantize(indent + "    "),
                f"{indent}}}",
            ]
            if out_mode == "i8"
            else []
        )
        return [
            sp_ptr_decl,
            f"{indent}const int64_t split_plane = static_cast<int64_t>(M) * total_n;",
            f"{indent}const int64_t sp_base = static_cast<int64_t>(sp) * split_plane;",
            f"{indent}#pragma unroll\n{indent}for (int mi = 0; mi < {tm}; ++mi) {{",
            f"{indent}    const int32_t r0 = bm0 + wm_id * {tm * 16} + mi * 16 + g_id, r1 = r0 + 8;",
            f"{indent}    #pragma unroll\n{indent}    for (int ni = 0; ni < {tn}; ++ni) {{",
            f"{indent}        const int32_t c0 = bn0 + wn_id * {tn * 8} + ni * 8 + t_id, c1 = c0 + 1;",
            f"{indent}        if (r0 < M && c0 < N) sp_buf[sp_base + static_cast<int64_t>(r0) * total_n + g_col_off + c0] = acc[mi][ni][0];",
            f"{indent}        if (r0 < M && c1 < N) sp_buf[sp_base + static_cast<int64_t>(r0) * total_n + g_col_off + c1] = acc[mi][ni][1];",
            f"{indent}        if (r1 < M && c0 < N) sp_buf[sp_base + static_cast<int64_t>(r1) * total_n + g_col_off + c0] = acc[mi][ni][2];",
            f"{indent}        if (r1 < M && c1 < N) sp_buf[sp_base + static_cast<int64_t>(r1) * total_n + g_col_off + c1] = acc[mi][ni][3];",
            f"{indent}    }}",
            f"{indent}}}",
            f"{indent}__syncthreads();",
            f"{indent}const int32_t g_n_ctas = (N + {bn - 1}) / {bn};",
            f"{indent}const int32_t tile_id = (static_cast<int32_t>(blockIdx.y) * {groups} + g) * g_n_ctas + static_cast<int32_t>(blockIdx.x);",
            f"{indent}if (tid == 0) {{",
            f"{indent}    const uint32_t prev_sp = sm120_atom_add_acq_rel_gpu_u32(&tmp_split_done[tile_id], 1U);",
            f"{indent}    sIsLast[1] = (prev_sp + 1U == static_cast<uint32_t>(split_k)) ? 1U : 0U;",
            f"{indent}}}",
            f"{indent}__syncthreads();",
            f"{indent}if (sIsLast[1] == 0U) return;",
            f"{indent}if (tid == 0) tmp_split_done[tile_id] = 0U;",
            *([f"{indent}if (tid < {bm}) sRowAmaxU32[tid] = 0U;"] if out_mode == "i8" else []),
            f"{indent}__syncthreads();",
            f"{indent}const int32_t tile_rows = min({bm}, M - bm0), tile_cols = min({bn}, N - bn0);",
            f"{indent}const int32_t tile_elems = tile_rows * tile_cols;",
            f"{indent}for (int32_t idx = tid; idx < tile_elems; idx += {threads}) {{",
            f"{indent}    const int32_t r_loc = idx / tile_cols, c_loc = idx - r_loc * tile_cols;",
            f"{indent}    const int32_t r = bm0 + r_loc, c = bn0 + c_loc;",
            f"{indent}    const int64_t elem_off = static_cast<int64_t>(r) * total_n + g_col_off + c;",
            sum_decl,
            f"{indent}    for (int32_t sp_i = 0; sp_i < split_k; ++sp_i) sum_v += sp_buf[static_cast<int64_t>(sp_i) * split_plane + elem_off];",
            *val_store,
            f"{indent}}}",
            *i8_tail,
        ]

    smem_ep_hdr = [
        "    cp_async_wait<0>();",
        "    __syncthreads();",
        "    float* sWarpAmax = reinterpret_cast<float*>(smem); (void)sWarpAmax;",
        f"    uint32_t* sRowAmaxU32 = reinterpret_cast<uint32_t*>(sWarpAmax + {wn * bm}); (void)sRowAmaxU32;",
        f"    uint32_t* sRowAmaxOut = sRowAmaxU32 + {bm}; (void)sRowAmaxOut;",
        f"    uint32_t* sIsLast = sRowAmaxOut + {bm}; (void)sIsLast;",
        "    const int32_t g_id = lane >> 2, t_id = (lane & 3) << 1;",
        f"    const int64_t total_n = static_cast<int64_t>(N) * {groups}, g_col_off = static_cast<int64_t>(g) * N;",
    ]

    if out_mode in ("f32", "bf16", "i32"):
        if not split_k_capable:
            return [
                "    const int32_t g_id = lane >> 2, t_id = (lane & 3) << 1;",
                f"    const int64_t total_n = static_cast<int64_t>(N) * {groups}, g_col_off = static_cast<int64_t>(g) * N;",
                *_emit_direct_non_i8("    "),
            ]
        return [
            *smem_ep_hdr,
            "    if (split_k <= 1) {",
            *_emit_direct_non_i8("        "),
            "        return;",
            "    }",
            *_emit_splitk_epilogue("    "),
        ]

    # out_mode == "i8" (supports both split_k == 1 fast path and split_k > 1 decode path).
    sk1_i8_lines = [
        f"        for (int _i = tid; _i < {wn * bm}; _i += {threads}) sWarpAmax[_i] = 0.0f;",
        "        __syncthreads();",
        f"        #pragma unroll\n        for (int mi = 0; mi < {tm}; ++mi) {{",
        f"            const int32_t r0_loc = wm_id * {tm * 16} + mi * 16 + g_id, r1_loc = r0_loc + 8;",
        "            const int32_t r0 = bm0 + r0_loc, r1 = bm0 + r1_loc;",
        *([f"            {r0_decl.lstrip()}", f"            {r1_decl.lstrip()}"] if r0_decl else []),
        "            float am0 = 0.0f, am1 = 0.0f;",
        f"            #pragma unroll\n            for (int ni = 0; ni < {tn}; ++ni) {{",
        f"                const int32_t c0 = bn0 + wn_id * {tn * 8} + ni * 8 + t_id, c1 = c0 + 1;",
        f"                if (r0 < M && c0 < N) {{ const float v0 = {acc_e(0)}{r0_mul}{c0_mul}; tmp_f32[static_cast<int64_t>(r0) * total_n + g_col_off + c0] = v0; am0 = fmaxf(am0, fabsf(v0)); }}",
        f"                if (r0 < M && c1 < N) {{ const float v1 = {acc_e(1)}{r0_mul}{c1_mul}; tmp_f32[static_cast<int64_t>(r0) * total_n + g_col_off + c1] = v1; am0 = fmaxf(am0, fabsf(v1)); }}",
        f"                if (r1 < M && c0 < N) {{ const float v2 = {acc_e(2)}{r1_mul}{c0_mul}; tmp_f32[static_cast<int64_t>(r1) * total_n + g_col_off + c0] = v2; am1 = fmaxf(am1, fabsf(v2)); }}",
        f"                if (r1 < M && c1 < N) {{ const float v3 = {acc_e(3)}{r1_mul}{c1_mul}; tmp_f32[static_cast<int64_t>(r1) * total_n + g_col_off + c1] = v3; am1 = fmaxf(am1, fabsf(v3)); }}",
        "            }",
        "            am0 = sm120_quad_reduce_max(am0);",
        "            am1 = sm120_quad_reduce_max(am1);",
        f"            if ((lane & 3) == 0) {{ sWarpAmax[wn_id * {bm} + r0_loc] = am0; sWarpAmax[wn_id * {bm} + r1_loc] = am1; }}",
        "        }",
        "        __syncthreads();",
        f"        if (tid < {bm}) {{",
        "            const int32_t r = bm0 + tid;",
        "            if (r < M) {",
        "                float row_m = 0.0f;",
        f"                #pragma unroll\n                for (int _w = 0; _w < {wn}; ++_w) row_m = fmaxf(row_m, sWarpAmax[_w * {bm} + tid]);",
        "                if (row_m > 0.0f) atomicMax(&tmp_amax_u32[r], __float_as_uint(row_m));",
        "            }",
        "        }",
        "        __syncthreads();",
        "        if (tid == 0) {",
        f"            const uint32_t expected = static_cast<uint32_t>((N + {bn - 1}) / {bn}) * {groups}U;",
        "            const uint32_t prev = sm120_atom_add_acq_rel_gpu_u32(&tmp_done[blockIdx.y], 1U);",
        "            sIsLast[0] = (prev + 1U == expected) ? 1U : 0U;",
        "        }",
        "        __syncthreads();",
        "        if (sIsLast[0] != 0U) {",
        *_emit_last_cta_i8_quantize("            "),
        "        }",
    ]
    if not split_k_capable:
        return [
            *smem_ep_hdr,
            *[ln[4:] for ln in sk1_i8_lines],
        ]
    return [
        *smem_ep_hdr,
        "    if (split_k <= 1) {",
        *sk1_i8_lines,
        "        return;",
        "    }",
        *_emit_splitk_epilogue("    "),
    ]


def _emit_wire_mxfp_gemm_cuda(
    *,
    w_is_fp4: bool,
    act_mode: str,
    out_mode: str,
    groups: int,
    w_scale_row_block: int,
    bm: int,
    bn: int,
    bk: int,
    stages: int,
    kernel_name: str | None,
) -> Sm120JitKernelSource:
    if act_mode not in ("i8", "mxfp8_raw", "bf16"):
        raise ValueError(f"Unsupported act_mode={act_mode!r}; expected one of ('i8', 'mxfp8_raw', 'bf16')")
    if out_mode not in ("i8", "bf16", "f32"):
        raise ValueError(f"Unsupported out_mode={out_mode!r}; expected one of ('i8', 'bf16', 'f32')")
    eff_g = int(groups)
    eff_wsrb = int(w_scale_row_block)
    if eff_g < 1:
        raise ValueError(f"groups must be >= 1, got {eff_g}")
    if eff_wsrb not in (1, 32, 64, 128):
        raise ValueError(f"w_scale_row_block must be one of (1, 32, 64, 128), got {eff_wsrb}")

    ebm, ebn, ebk, estg, wm, wn, tm, tn = _validate_wire_gemm_tile(
        bm, bn, bk, stages, require_even_tn=(not w_is_fp4),
    )
    threads = wm * wn * 32
    k_per_stage = ebk // 32
    row_v4_a = ebk // 16
    row_v4_b = (ebk // 32) if w_is_fp4 else (ebk // 16)
    smem_a_v4 = ebm * row_v4_a
    smem_b_v4 = ebn * row_v4_b
    use_sfa_smem = act_mode != "i8"
    sfa_v4 = ((ebm * k_per_stage + 3) // 4) if use_sfa_smem else 0
    sfb_v4 = (ebn * k_per_stage + 3) // 4
    stage_v4 = smem_a_v4 + smem_b_v4 + sfa_v4 + sfb_v4
    ep_smem_bytes = (((wn * ebm + 2 * ebm + 8) * 4 + 15) // 16) * 16
    smem_bytes = max(estg * stage_v4 * 16, ep_smem_bytes)

    swz_a_mask = row_v4_a - 1
    swz_b_mask = row_v4_b - 1
    swz_helpers = [
        f"__device__ __forceinline__ int mxfp_swz_a(int r, int c16) {{ return c16 ^ (r & {swz_a_mask}); }}",
        *(
            [f"__device__ __forceinline__ int mxfp_swz_b4(int r, int c16) {{ return c16 ^ (r & {swz_b_mask}); }}"]
            if w_is_fp4 else []
        ),
    ]

    # Parameter list (matches exact documented wire ABI).
    params: list[tuple[str, str, str]] = []
    if act_mode == "i8":
        params.extend([
            ("const int8_t* __restrict__ A", "A", "ptr"),
            ("const float* __restrict__ A_row_scale", "A_row_scale", "ptr"),
        ])
    elif act_mode == "mxfp8_raw":
        params.extend([
            ("const uint8_t* __restrict__ A_fp8", "A_fp8", "ptr"),
            ("const uint8_t* __restrict__ A_scale", "A_scale", "ptr"),
        ])
    else:
        params.append(("const uint16_t* __restrict__ A_bf16", "A_bf16", "ptr"))

    w_name = "W_fp4" if w_is_fp4 else "W_fp8"
    params.extend([
        (f"const uint8_t* __restrict__ {w_name}", w_name, "ptr"),
        ("const uint8_t* __restrict__ W_scale", "W_scale", "ptr"),
    ])

    if out_mode == "i8":
        params.extend([
            ("int8_t* __restrict__ O_i8", "O_i8", "ptr"),
            ("float* __restrict__ O_row_scale", "O_row_scale", "ptr"),
            ("float* __restrict__ tmp_f32", "tmp_f32", "ptr"),
            ("uint32_t* __restrict__ tmp_amax_u32", "tmp_amax_u32", "ptr"),
            ("uint32_t* __restrict__ tmp_done", "tmp_done", "ptr"),
        ])
        out_pnames: tuple[str, ...] = ("O_i8", "O_row_scale")
    elif out_mode == "bf16":
        params.append(("uint16_t* __restrict__ O", "O", "ptr"))
        out_pnames = ("O",)
    else:
        params.append(("float* __restrict__ O", "O", "ptr"))
        out_pnames = ("O",)

    params.extend([
        ("float* __restrict__ tmp_split", "tmp_split", "ptr"),
        ("uint32_t* __restrict__ tmp_split_done", "tmp_split_done", "ptr"),
        ("int32_t M", "M", "i32"),
        ("int32_t N", "N", "i32"),
        ("int32_t K", "K", "i32"),
        ("int32_t split_k", "split_k", "i32"),
        *([("uint32_t prng_seed", "prng_seed", "u32")] if out_mode == "i8" else []),
    ])

    # Activation staging into sA (and sSFA when act_mode != "i8").
    if act_mode == "mxfp8_raw":
        ld_a_lines = [
            f"            #pragma unroll\n            for (int idx = tid; idx < {smem_a_v4}; idx += {threads}) {{",
            f"                const int r = idx / {row_v4_a}, c16 = idx - r * {row_v4_a}, gr = bm0 + r, gc = k_off + (c16 << 4);",
            f"                u128_t* dst_p = sA + r * {row_v4_a} + mxfp_swz_a(r, c16);",
            f"                const uint8_t* src_p = A_fp8 + (static_cast<int64_t>(gr) * {eff_g} + g) * K + gc;",
            "                if (fast_a && gr < M && gc + 15 < K) cp_async_16B(dst_p, src_p);",
            "                else if (gr < M && gc < K) cp_async_16B_zfill_u32(cvta_shared_u32(dst_p), src_p, min(16, K - gc));",
            "                else cp_async_16B_zfill_u32(cvta_shared_u32(dst_p), A_fp8, 0);",
            "            }",
            f"            for (int r = tid; r < {ebm}; r += {threads}) {{",
            "                const int gr = bm0 + r, sc0 = k_off >> 5;",
            f"                const uint8_t* sp = A_scale + (static_cast<int64_t>(gr) * {eff_g} + g) * sf_cols + sc0;",
            f"                #pragma unroll\n                for (int ks = 0; ks < {k_per_stage}; ++ks) sSFA[r * {k_per_stage} + ks] = (gr < M && sc0 + ks < sf_cols) ? static_cast<uint32_t>(sp[ks]) : 127U;",
            "            }",
        ]
        fast_a_stmt = "    const bool fast_a = ((K & 15) == 0) && ((reinterpret_cast<uintptr_t>(A_fp8) & 15ULL) == 0ULL);"
    elif act_mode == "i8":
        ld_a_lines = [
            f"            #pragma unroll\n            for (int idx = tid; idx < {smem_a_v4}; idx += {threads}) {{",
            f"                const int r = idx / {row_v4_a}, c16 = idx - r * {row_v4_a}, gr = bm0 + r, gc = k_off + (c16 << 4);",
            "                uint32_t w0 = 0U, w1 = 0U, w2 = 0U, w3 = 0U;",
            "                if (gr < M && gc < K) {",
            f"                    const int8_t* src_p = A + (static_cast<int64_t>(gr) * {eff_g} + g) * K + gc;",
            "                    if (fast_a && gc + 15 < K) {",
            "                        const uint4 v = *reinterpret_cast<const uint4*>(src_p);",
            "                        w0 = sm120_i8x4_to_e4m3x4_no_i2f(v.x);",
            "                        w1 = sm120_i8x4_to_e4m3x4_no_i2f(v.y);",
            "                        w2 = sm120_i8x4_to_e4m3x4_no_i2f(v.z);",
            "                        w3 = sm120_i8x4_to_e4m3x4_no_i2f(v.w);",
            "                    } else {",
            "                        uint8_t eb[16];",
            "                        #pragma unroll\n                        for (int j = 0; j < 16; ++j) eb[j] = (gc + j < K) ? sm120_i8_to_e4m3_no_i2f(src_p[j]) : 0U;",
            "                        w0 = static_cast<uint32_t>(eb[0]) | (static_cast<uint32_t>(eb[1]) << 8U) | (static_cast<uint32_t>(eb[2]) << 16U) | (static_cast<uint32_t>(eb[3]) << 24U);",
            "                        w1 = static_cast<uint32_t>(eb[4]) | (static_cast<uint32_t>(eb[5]) << 8U) | (static_cast<uint32_t>(eb[6]) << 16U) | (static_cast<uint32_t>(eb[7]) << 24U);",
            "                        w2 = static_cast<uint32_t>(eb[8]) | (static_cast<uint32_t>(eb[9]) << 8U) | (static_cast<uint32_t>(eb[10]) << 16U) | (static_cast<uint32_t>(eb[11]) << 24U);",
            "                        w3 = static_cast<uint32_t>(eb[12]) | (static_cast<uint32_t>(eb[13]) << 8U) | (static_cast<uint32_t>(eb[14]) << 16U) | (static_cast<uint32_t>(eb[15]) << 24U);",
            "                    }",
            "                }",
            "                u128_t pk = {w0, w1, w2, w3};",
            f"                *(sA + r * {row_v4_a} + mxfp_swz_a(r, c16)) = pk;",
            "            }",
        ]
        fast_a_stmt = "    const bool fast_a = ((K & 15) == 0) && ((reinterpret_cast<uintptr_t>(A) & 15ULL) == 0ULL);"
    else:
        unpack_bf16 = [
            f"                        vals[{i*2}]=__uint_as_float(v{i//4}.{c}<<16U); vals[{i*2+1}]=__uint_as_float(v{i//4}.{c}&0xFFFF0000U);"
            for i, c in enumerate(("x", "y", "z", "w", "x", "y", "z", "w", "x", "y", "z", "w", "x", "y", "z", "w"))
        ]
        pack_e4m3 = [
            f"                        pk_w[{w}] = static_cast<uint32_t>(sm120_pack_e4m3x2(vals[{w*4}]*inv_s, vals[{w*4+1}]*inv_s)) | (static_cast<uint32_t>(sm120_pack_e4m3x2(vals[{w*4+2}]*inv_s, vals[{w*4+3}]*inv_s)) << 16U);"
            for w in range(8)
        ]
        ld_a_lines = [
            f"            for (int blk = tid; blk < {ebm * k_per_stage}; blk += {threads}) {{",
            f"                const int r = blk / {k_per_stage}, kk = blk - r * {k_per_stage}, gr = bm0 + r, gc = k_off + (kk << 5);",
            "                uint32_t pk_w[8] = {0U,0U,0U,0U,0U,0U,0U,0U}; uint32_t exp_u = 127U;",
            "                if (gr < M && gc < K) {",
            f"                    const uint16_t* a_row_p = A_bf16 + (static_cast<int64_t>(gr) * {eff_g} + g) * K + gc; float vals[32]; float amax = 0.0f;",
            "                    if (fast_a && gc + 31 < K) {",
            "                        const uint4 v0 = reinterpret_cast<const uint4*>(a_row_p)[0], v1 = reinterpret_cast<const uint4*>(a_row_p)[1], v2 = reinterpret_cast<const uint4*>(a_row_p)[2], v3 = reinterpret_cast<const uint4*>(a_row_p)[3];",
            *unpack_bf16,
            "                    } else {",
            "                        #pragma unroll\n                        for (int j = 0; j < 32; ++j) vals[j] = (gc + j < K) ? bf16_to_f32(a_row_p[j]) : 0.0f;",
            "                    }",
            "                    #pragma unroll\n                    for (int j = 0; j < 32; ++j) amax = fmaxf(amax, fabsf(vals[j]));",
            "                    if (amax > 0.0f) {",
            "                        const float sc_raw = fmaxf(amax * (1.0f / 448.0f), 1.17549435e-38f);",
            "                        const uint32_t sc_u = __float_as_uint(sc_raw);",
            "                        exp_u = min(254U, max(1U, ((sc_u + 0x007FFFFFU) >> 23U) & 0xFFU));",
            "                        const float inv_s = __uint_as_float((254U - exp_u) << 23U);",
            *pack_e4m3,
            "                    }",
            "                }",
            "                u128_t pk0 = {pk_w[0], pk_w[1], pk_w[2], pk_w[3]}, pk1 = {pk_w[4], pk_w[5], pk_w[6], pk_w[7]};",
            f"                *(sA + r * {row_v4_a} + mxfp_swz_a(r, kk * 2)) = pk0;",
            f"                *(sA + r * {row_v4_a} + mxfp_swz_a(r, kk * 2 + 1)) = pk1;",
            f"                sSFA[r * {k_per_stage} + kk] = exp_u;",
            "            }",
        ]
        fast_a_stmt = "    const bool fast_a = ((K & 7) == 0) && ((reinterpret_cast<uintptr_t>(A_bf16) & 15ULL) == 0ULL);"

    # Weight staging into sB and sSFB.
    sf_row_expr = "gr" if eff_wsrb == 1 else (f"(gr >> {eff_wsrb.bit_length() - 1})" if (eff_wsrb & (eff_wsrb - 1)) == 0 else f"(gr / {eff_wsrb})")
    ld_sfb_lines = [
        f"            for (int r = tid; r < {ebn}; r += {threads}) {{",
        "                const int gr = bn0 + r, sc0 = k_off >> 5;",
        f"                const int sf_r = {sf_row_expr};",
        "                const uint8_t* sp = W_scale + (static_cast<int64_t>(g) * n_sf_rows + sf_r) * sf_cols + sc0;",
        f"                #pragma unroll\n                for (int ks = 0; ks < {k_per_stage}; ++ks) sSFB[r * {k_per_stage} + ks] = (gr < N && sc0 + ks < sf_cols) ? static_cast<uint32_t>(sp[ks]) : 127U;",
        "            }",
    ]
    if w_is_fp4:
        ld_b_lines = [
            f"            #pragma unroll\n            for (int idx = tid; idx < {smem_b_v4}; idx += {threads}) {{",
            f"                const int r = idx / {row_v4_b}, c16 = idx - r * {row_v4_b}, gr = bn0 + r, gc_b = (k_off >> 1) + (c16 << 4);",
            f"                u128_t* dst_p = sB + r * {row_v4_b} + mxfp_swz_b4(r, c16);",
            "                const uint8_t* src_p = W_fp4 + (static_cast<int64_t>(g) * N + gr) * k_half + gc_b;",
            "                if (fast_b && gr < N && gc_b + 15 < k_half) cp_async_16B(dst_p, src_p);",
            "                else if (gr < N && gc_b < k_half) cp_async_16B_zfill_u32(cvta_shared_u32(dst_p), src_p, min(16, k_half - gc_b));",
            "                else cp_async_16B_zfill_u32(cvta_shared_u32(dst_p), W_fp4, 0);",
            "            }",
            *ld_sfb_lines,
        ]
        fast_b_stmt = "    const int32_t k_half = K >> 1; const bool fast_b = ((k_half & 15) == 0) && ((reinterpret_cast<uintptr_t>(W_fp4) & 15ULL) == 0ULL);"
    else:
        ld_b_lines = [
            f"            #pragma unroll\n            for (int idx = tid; idx < {smem_b_v4}; idx += {threads}) {{",
            f"                const int r = idx / {row_v4_b}, c16 = idx - r * {row_v4_b}, gr = bn0 + r, gc = k_off + (c16 << 4);",
            f"                u128_t* dst_p = sB + r * {row_v4_b} + mxfp_swz_a(r, c16);",
            "                const uint8_t* src_p = W_fp8 + (static_cast<int64_t>(g) * N + gr) * K + gc;",
            "                if (fast_b && gr < N && gc + 15 < K) cp_async_16B(dst_p, src_p);",
            "                else if (gr < N && gc < K) cp_async_16B_zfill_u32(cvta_shared_u32(dst_p), src_p, min(16, K - gc));",
            "                else cp_async_16B_zfill_u32(cvta_shared_u32(dst_p), W_fp8, 0);",
            "            }",
            *ld_sfb_lines,
        ]
        fast_b_stmt = "    const bool fast_b = ((K & 15) == 0) && ((reinterpret_cast<uintptr_t>(W_fp8) & 15ULL) == 0ULL);"

    # MMA inner loop.
    sfa_arg = "sfa[mi]" if use_sfa_smem else "127U"
    mma_lines: list[str] = [
        f"            #pragma unroll\n            for (int kk = 0; kk < {k_per_stage}; ++kk) {{",
        f"                uint32_t ra[{tm}][4];" + (f" uint32_t sfa[{tm}];" if use_sfa_smem else ""),
        f"                #pragma unroll\n                for (int mi = 0; mi < {tm}; ++mi) {{",
        f"                    const int ar = wm_id * {tm * 16} + mi * 16 + (lane & 15), ac16 = kk * 2 + ((lane >> 4) & 1);",
        f"                    ldmatrix_x4(ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], sA + ar * {row_v4_a} + mxfp_swz_a(ar, ac16));",
        *(
            [f"                    sfa[mi] = sSFA[(wm_id * {tm * 16} + mi * 16 + gid + (tid4 & 1) * 8) * {k_per_stage} + kk];"]
            if use_sfa_smem else []
        ),
        "                }",
    ]
    if w_is_fp4:
        mma_lines.extend([
            f"                #pragma unroll\n                for (int ni = 0; ni < {tn}; ++ni) {{",
            f"                    const int br = wn_id * {tn * 8} + ni * 8 + gid;",
            f"                    const uint16_t* bp = reinterpret_cast<const uint16_t*>(sB + br * {row_v4_b} + mxfp_swz_b4(br, kk));",
            "                    const uint32_t b0 = sm120_e2m1x4_packed16_to_mxf8f6f4_b32(bp[tid4]);",
            "                    const uint32_t b1 = sm120_e2m1x4_packed16_to_mxf8f6f4_b32(bp[4 + tid4]);",
            f"                    const uint32_t sfb = sSFB[br * {k_per_stage} + kk];",
            f"                    #pragma unroll\n                    for (int mi = 0; mi < {tm}; ++mi) {{",
            f"                        mma_mxf4_e4m3_e2m1_m16n8k32(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3], ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], b0, b1, {sfa_arg}, sfb);",
            "                    }",
            "                }",
            "            }",
        ])
    else:
        mma_lines.extend([
            f"                #pragma unroll\n                for (int np = 0; np < {tn // 2}; ++np) {{",
            f"                    const int br = wn_id * {tn * 8} + np * 16 + ((lane & 7) | ((lane & 16) >> 1)), bc16 = kk * 2 + ((lane >> 3) & 1);",
            f"                    uint32_t b0, b1, b2, b3; ldmatrix_x4(b0, b1, b2, b3, sB + br * {row_v4_b} + mxfp_swz_a(br, bc16));",
            f"                    const uint32_t sfb0 = sSFB[(wn_id * {tn * 8} + np * 16 + gid) * {k_per_stage} + kk];",
            f"                    const uint32_t sfb1 = sSFB[(wn_id * {tn * 8} + np * 16 + 8 + gid) * {k_per_stage} + kk];",
            f"                    #pragma unroll\n                    for (int mi = 0; mi < {tm}; ++mi) {{",
            f"                        mma_mxf8_e4m3_m16n8k32(acc[mi][np * 2][0], acc[mi][np * 2][1], acc[mi][np * 2][2], acc[mi][np * 2][3], ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], b0, b1, {sfa_arg}, sfb0);",
            f"                        mma_mxf8_e4m3_m16n8k32(acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1], acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3], ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], b2, b3, {sfa_arg}, sfb1);",
            "                    }",
            "                }",
            "            }",
        ])

    sf_ld_decl = (
        f"            uint32_t* sSFA = reinterpret_cast<uint32_t*>(sB + {smem_b_v4}); uint32_t* sSFB = sSFA + {sfa_v4 * 4};"
        if use_sfa_smem else
        f"            uint32_t* sSFB = reinterpret_cast<uint32_t*>(sB + {smem_b_v4});"
    )
    sf_use_decl = (
        f"            const uint32_t* sSFA = reinterpret_cast<const uint32_t*>(sB + {smem_b_v4}); const uint32_t* sSFB = sSFA + {sfa_v4 * 4};"
        if use_sfa_smem else
        f"            const uint32_t* sSFB = reinterpret_cast<const uint32_t*>(sB + {smem_b_v4});"
    )
    wait_stmt = "            cp_async_wait<0>();" if estg == 2 else f"            if (step + {estg - 1} < n_kt) {{ cp_async_wait<{estg - 2}>(); }} else {{ cp_async_wait<0>(); }}"

    ep_lines = _emit_wire_gemm_epilogue(
        bm=ebm, bn=ebn, tm=tm, tn=tn, wn=wn, threads=threads, groups=eff_g,
        out_mode=out_mode, has_a_row_scale=(act_mode == "i8"),
        split_k_capable=True, dyadic_scale=True,
    )

    body = [
        "    extern __shared__ u128_t smem[];",
        "    const int32_t tid = static_cast<int32_t>(threadIdx.x), wid = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3;",
        f"    const int32_t wm_id = wid / {wn}, wn_id = wid % {wn};",
        f"    const int32_t bn0 = static_cast<int32_t>(blockIdx.x) * {ebn}, bm0 = static_cast<int32_t>(blockIdx.y) * {ebm};",
        "    const int32_t eff_sk = (split_k > 1) ? split_k : 1;",
        "    const int32_t g = static_cast<int32_t>(blockIdx.z) / eff_sk, sp = static_cast<int32_t>(blockIdx.z) - g * eff_sk;",
        f"    if (g >= {eff_g} || bm0 >= M || bn0 >= N) return;",
        f"    const int32_t sf_cols = (K + 31) >> 5, n_sf_rows = (N + {eff_wsrb - 1}) / {eff_wsrb};",
        fast_a_stmt,
        fast_b_stmt,
        *_emit_tc_gemm_acc_zero(tm, tn, is_i32=False),
        f"    const int32_t total_kt = (K + {ebk - 1}) / {ebk};",
        "    const int32_t kt_per = (total_kt + eff_sk - 1) / eff_sk;",
        "    const int32_t kt_start = min(total_kt, sp * kt_per), kt_end = min(total_kt, kt_start + kt_per), n_kt = kt_end - kt_start;",
        "    auto ld_stg = [&](int stg, int k_tile) {",
        f"        const int32_t k_off = k_tile * {ebk};",
        f"        u128_t* sA = smem + stg * {stage_v4}, *sB = sA + {smem_a_v4};",
        sf_ld_decl,
        *ld_a_lines,
        *ld_b_lines,
        "        cp_async_commit();",
        "    };",
        f"    for (int p_i = 0; p_i < {estg - 1}; ++p_i) if (p_i < n_kt) ld_stg(p_i, kt_start + p_i);",
        "    for (int step = 0; step < n_kt; ++step) {",
        wait_stmt,
        f"        __syncthreads(); const int pf = step + {estg - 1}; if (pf < n_kt) ld_stg(pf % {estg}, kt_start + pf);",
        f"        const u128_t* sA = smem + (step % {estg}) * {stage_v4}, *sB = sA + {smem_a_v4};",
        sf_use_decl,
        *mma_lines,
        "    }",
        *ep_lines,
    ]

    tag = "mxfp4" if w_is_fp4 else "mxfp8"
    kname = sanitize_ident(
        kernel_name
        or f"sm120_tc_{tag}_a{act_mode}_o{out_mode}_g{eff_g}_rb{eff_wsrb}_{ebm}x{ebn}x{ebk}s{estg}"
    )
    mma_feat = "mma:mma_mxf4_e4m3_e2m1_m16n8k32" if w_is_fp4 else "mma:mma_mxf8_e4m3_m16n8k32"
    return _emit_tc_kernel(
        kname=kname,
        helpers=[TC_NVRTC_PRELUDE, *swz_helpers, _MXFP4_MMA_HELPER if w_is_fp4 else _MXFP8_MMA_HELPER],
        params=params,
        body_stmts=body,
        program_kind=f"tc_{tag}_wire_gemm",
        monoid_kind=MonoidKind.SUM,
        tile_config=(
            ("bm", ebm), ("bn", ebn), ("bk", ebk), ("stages", estg),
            ("groups", eff_g), ("w_scale_row_block", eff_wsrb),
            ("act_mode", act_mode), ("out_mode", out_mode),
        ),
        epilogue_ops=(),
        threads=threads,
        smem_bytes=smem_bytes,
        features=[
            mma_feat, f"act_mode={act_mode}", f"out_mode={out_mode}",
            f"groups={eff_g}", f"w_scale_row_block={eff_wsrb}",
            f"tile={ebm}x{ebn}x{ebk}", f"stages={estg}",
            *(["zero_i2f_i8_to_e4m3"] if act_mode == "i8" else []),
            *(["dynamic_row_sr_i8_epilogue"] if out_mode == "i8" else []),
        ],
        stage_role=StageRole.TC_GEMM,
        output_param_names=out_pnames,
        weight_param_names=(w_name, "W_scale"),
        launch_bounds=threads,
    )


def emit_sm120_mxfp8_gemm_cuda(
    act_mode: str = "i8",
    out_mode: str = "i8",
    *,
    groups: int = 1,
    w_scale_row_block: int = 32,
    bm: int = 32,
    bn: int = 64,
    bk: int = 64,
    stages: int = 2,
    kernel_name: str | None = None,
) -> Sm120JitKernelSource:
    """Emit native Blackwell SM 120 zero-float-dequant MXFP8 TC GEMM (`e4m3 x e4m3` with `ue8m0` block scales)."""
    return _emit_wire_mxfp_gemm_cuda(
        w_is_fp4=False,
        act_mode=act_mode,
        out_mode=out_mode,
        groups=groups,
        w_scale_row_block=w_scale_row_block,
        bm=bm,
        bn=bn,
        bk=bk,
        stages=stages,
        kernel_name=kernel_name,
    )


def emit_sm120_mxfp4_gemm_cuda(
    act_mode: str = "i8",
    out_mode: str = "i8",
    *,
    groups: int = 1,
    w_scale_row_block: int = 1,
    bm: int = 32,
    bn: int = 64,
    bk: int = 64,
    stages: int = 2,
    kernel_name: str | None = None,
) -> Sm120JitKernelSource:
    """Emit native Blackwell SM 120 zero-float-dequant MXFP4 TC GEMM (`e4m3 x e2m1` with `ue8m0` block scales)."""
    return _emit_wire_mxfp_gemm_cuda(
        w_is_fp4=True,
        act_mode=act_mode,
        out_mode=out_mode,
        groups=groups,
        w_scale_row_block=w_scale_row_block,
        bm=bm,
        bn=bn,
        bk=bk,
        stages=stages,
        kernel_name=kernel_name,
    )


def _peel_sub4_wire_codec(
    weight_codec: CodecExpr,
    *,
    fwht64_act: bool,
    fwht64_rad_mask: int | None,
) -> tuple[CodecExpr, bool, int, int]:
    """Peel ``OrthoWrap`` / folded ``DiagonalGauge`` / ``SparseOutlierSplit(ATOM_INT8, bulk)`` for SM 120 sub-4-bit I8 GEMM."""
    eff_fwht64 = bool(fwht64_act)
    ortho_mask: int | None = None
    cur: CodecExpr = weight_codec
    while isinstance(cur, (OrthoWrap, DiagonalGauge)):
        if isinstance(cur, OrthoWrap):
            b = cur.basis
            if b.kind == OrthoKind.NONE:
                cur = cur.inner
            elif b.kind in (OrthoKind.PLAIN_FWHT, OrthoKind.RADEMACHER_FWHT):
                if int(b.block_size) != 64:
                    raise NotImplementedError(
                        f"TODO: SM 120 emit_sm120_sub4_i8_gemm_cuda requires FWHT block_size=64, got {b.block_size}"
                    )
                if cur.is_transposed:
                    raise NotImplementedError(
                        "TODO: SM 120 emit_sm120_sub4_i8_gemm_cuda does not support transposed OrthoWrap yet"
                    )
                eff_fwht64 = True
                m_val = 0 if b.kind == OrthoKind.PLAIN_FWHT else (int(b.rad_sign_mask) & 0xFFFFFFFFFFFFFFFF)
                if ortho_mask is None:
                    ortho_mask = m_val
                cur = cur.inner
            else:
                raise NotImplementedError(
                    f"TODO: SM 120 emit_sm120_sub4_i8_gemm_cuda unsupported OrthoBasis {b!r}"
                )
        else:
            if not cur.folded_into_norm:
                raise NotImplementedError(
                    "TODO: SM 120 emit_sm120_sub4_i8_gemm_cuda requires DiagonalGauge(folded_into_norm=True)"
                )
            cur = cur.inner

    if fwht64_rad_mask is not None:
        eff_rad_mask = int(fwht64_rad_mask) & 0xFFFFFFFFFFFFFFFF
    elif ortho_mask is not None:
        eff_rad_mask = ortho_mask
    elif eff_fwht64:
        eff_rad_mask = int(RAD_FWHT64_BASIS.rad_sign_mask) & 0xFFFFFFFFFFFFFFFF
    else:
        eff_rad_mask = 0

    sparse_k = 0
    if isinstance(cur, SparseOutlierSplit):
        if int(cur.block_size) != 64:
            raise NotImplementedError(
                f"TODO: SM 120 emit_sm120_sub4_i8_gemm_cuda requires SparseOutlierSplit block_size=64, got {cur.block_size}"
            )
        sparse_k = int(cur.k_outliers)
        if sparse_k > 0:
            if not (isinstance(cur.outlier, CodecAtom) and cur.outlier.kind == AtomKind.INT8):
                raise NotImplementedError(
                    f"TODO: SM 120 emit_sm120_sub4_i8_gemm_cuda SparseOutlierSplit requires ATOM_INT8 outlier, got {cur.outlier!r}"
                )
        cur = cur.bulk
        while isinstance(cur, DiagonalGauge):
            if not cur.folded_into_norm:
                raise NotImplementedError(
                    "TODO: SM 120 emit_sm120_sub4_i8_gemm_cuda requires DiagonalGauge(folded_into_norm=True)"
                )
            cur = cur.inner
    return cur, eff_fwht64, eff_rad_mask, sparse_k


def _try_describe_fast_sub4(
    weight_codec: CodecExpr,
    *,
    fwht64_act: bool,
    fwht64_rad_mask: int | None,
    copacked: bool,
) -> Sm120CopackedTileSpec | None:
    """Describe ``trit5`` / ``lut2b`` / ``lut3b`` / ``swar_tans`` sub-4 codecs for the unified register-direct backend."""
    try:
        spec = describe_sm120_copacked_tile(weight_codec, 64, 64)
    except NotImplementedError:
        if copacked:
            raise
        return None
    eff_fwht64 = bool(fwht64_act) or bool(spec.has_fwht64)
    if fwht64_rad_mask is not None:
        eff_mask = int(fwht64_rad_mask) & 0xFFFFFFFFFFFFFFFF
    elif spec.has_fwht64:
        eff_mask = int(spec.rad_sign_mask) & 0xFFFFFFFFFFFFFFFF
    elif eff_fwht64:
        eff_mask = int(RAD_FWHT64_BASIS.rad_sign_mask) & 0xFFFFFFFFFFFFFFFF
    else:
        eff_mask = 0
    if eff_fwht64 != spec.has_fwht64 or eff_mask != spec.rad_sign_mask:
        from dataclasses import replace as _dc_replace
        spec = _dc_replace(spec, has_fwht64=eff_fwht64, rad_sign_mask=eff_mask)
    return spec


def _emit_sub4_a_stage_lines(
    *,
    bm: int,
    row_v4: int,
    bk_sub: int,
    threads: int,
    total_warps: int,
    fwht64_act: bool,
    rad_mask: int,
    sa_sc_off_v4: int,
    flat_dp4a: bool = False,
) -> list[str]:
    if not fwht64_act:
        if flat_dp4a:
            return [
                f"            for (int idx = tid; idx < m_tile * {row_v4}; idx += {threads}) {{",
                f"                const int r = idx / {row_v4}, c16 = idx - r * {row_v4}, gr = bm0 + r, gc = k_off + (c16 << 4);",
                "                u128_t* dst_p = sA + idx;",
                "                const int8_t* src_p = A + static_cast<int64_t>(gr) * K + gc;",
                "                if (fast_a && gc + 15 < K) cp_async_16B(dst_p, src_p);",
                "                else if (gc < K) cp_async_16B_zfill_u32(cvta_shared_u32(dst_p), src_p, min(16, K - gc));",
                "                else cp_async_16B_zfill_u32(cvta_shared_u32(dst_p), A, 0);",
                "            }",
            ]
        smem_a_v4 = bm * row_v4
        return [
            f"            #pragma unroll\n            for (int idx = tid; idx < {smem_a_v4}; idx += {threads}) {{",
            f"                const int r = idx / {row_v4}, c16 = idx - r * {row_v4}, gr = bm0 + r, gc = k_off + (c16 << 4);",
            f"                u128_t* dst_p = sA + r * {row_v4} + sub4_swz(r, c16);",
            "                const int8_t* src_p = A + static_cast<int64_t>(gr) * K + gc;",
            "                if (fast_a && gr < M && gc + 15 < K) cp_async_16B(dst_p, src_p);",
            "                else if (gr < M && gc < K) cp_async_16B_zfill_u32(cvta_shared_u32(dst_p), src_p, min(16, K - gc));",
            "                else cp_async_16B_zfill_u32(cvta_shared_u32(dst_p), A, 0);",
            "            }",
        ]
    r_expr = f"rb / {bk_sub}" if bk_sub > 1 else "rb"
    kbs_expr = f"rb - r * {bk_sub}" if bk_sub > 1 else "0"
    if flat_dp4a:
        return [
            f"            float* sA_blk_sc = reinterpret_cast<float*>(sA + {sa_sc_off_v4});",
            f"            for (int rb = wid; rb < m_tile * {bk_sub}; rb += {total_warps}) {{",
            f"                const int r = {r_expr}, kb_s = {kbs_expr};",
            "                const int32_t gr = bm0 + r, gc = k_off + kb_s * 64 + (lane << 1);",
            "                int8_t a0 = 0, a1 = 0;",
            "                const int64_t row_off = static_cast<int64_t>(gr) * K;",
            "                if (fast_a && gc + 1 < K) {",
            "                    const uint16_t p16 = *reinterpret_cast<const uint16_t*>(A + row_off + gc);",
            "                    a0 = static_cast<int8_t>(p16 & 0xFFU); a1 = static_cast<int8_t>(p16 >> 8U);",
            "                } else {",
            "                    if (gc < K) a0 = A[row_off + gc];",
            "                    if (gc + 1 < K) a1 = A[row_off + gc + 1];",
            "                }",
            "                int8_t q0 = 0, q1 = 0; float blk_sc = 0.125f;",
            f"                sm120_fwht64_i8_pair_to_i8_blk_no_i2f(a0, a1, 0x{rad_mask:016X}ULL, static_cast<unsigned int>(lane), q0, q1, blk_sc);",
            f"                reinterpret_cast<uint16_t*>(sA + (r * {bk_sub} + kb_s) * 4)[lane] = static_cast<uint16_t>(static_cast<uint8_t>(q0)) | (static_cast<uint16_t>(static_cast<uint8_t>(q1)) << 8U);",
            f"                if (lane == 0) sA_blk_sc[r * {bk_sub} + kb_s] = blk_sc;",
            "            }",
        ]
    return [
        f"            float* sA_blk_sc = reinterpret_cast<float*>(sA + {sa_sc_off_v4});",
        f"            for (int rb = wid; rb < {bm * bk_sub}; rb += {total_warps}) {{",
        f"                const int r = {r_expr}, kb_s = {kbs_expr};",
        "                const int32_t gr = bm0 + r;",
        "                if (gr < M) {",
        "                    const int32_t gc = k_off + kb_s * 64 + (lane << 1);",
        "                    int8_t a0 = 0, a1 = 0;",
        "                    const int64_t row_off = static_cast<int64_t>(gr) * K;",
        "                    if (fast_a && gc + 1 < K) {",
        "                        const uint16_t p16 = *reinterpret_cast<const uint16_t*>(A + row_off + gc);",
        "                        a0 = static_cast<int8_t>(p16 & 0xFFU); a1 = static_cast<int8_t>(p16 >> 8U);",
        "                    } else {",
        "                        if (gc < K) a0 = A[row_off + gc];",
        "                        if (gc + 1 < K) a1 = A[row_off + gc + 1];",
        "                    }",
        "                    int8_t q0 = 0, q1 = 0; float blk_sc = 0.125f;",
        f"                    sm120_fwht64_i8_pair_to_i8_blk_no_i2f(a0, a1, 0x{rad_mask:016X}ULL, static_cast<unsigned int>(lane), q0, q1, blk_sc);",
        "                    const int c16 = kb_s * 4 + (lane >> 3);",
        f"                    reinterpret_cast<uint16_t*>(sA + r * {row_v4} + sub4_swz(r, c16))[lane & 7] = static_cast<uint16_t>(static_cast<uint8_t>(q0)) | (static_cast<uint16_t>(static_cast<uint8_t>(q1)) << 8U);",
        f"                    if (lane == 0) sA_blk_sc[r * {bk_sub} + kb_s] = blk_sc;",
        "                } else if (lane == 0) {",
        f"                    sA_blk_sc[r * {bk_sub} + kb_s] = 0.0f;",
        "                }",
        "            }",
    ]


def _emit_sub4_sparse_overwrite_block(
    *,
    row_v4: int,
    sparse_k: int,
    kb_s_expr: str,
    indent: str,
    sb_sym: str = "sB",
    sp_idx_sym: str = "w_sp_idx",
    sp_val_sym: str = "w_sp_val",
    swz_fn: str = "sub4_swz",
) -> list[str]:
    return [
        f"{indent}const int64_t sp_base = (static_cast<int64_t>(n_row) * num_k_blks + k_blk) * {sparse_k}LL;",
        f"{indent}#pragma unroll",
        f"{indent}for (int _s = 0; _s < {sparse_k}; ++_s) {{",
        f"{indent}    const uint32_t sp_j = static_cast<uint32_t>({sp_idx_sym}[sp_base + _s]);",
        f"{indent}    if (sp_j < 64U) {{",
        f"{indent}        const int sc16 = ({kb_s_expr}) * 4 + static_cast<int>(sp_j >> 4U);",
        f"{indent}        reinterpret_cast<int8_t*>({sb_sym} + r * {row_v4} + {swz_fn}(r, sc16))[sp_j & 15U] = {sp_val_sym}[sp_base + _s];",
        f"{indent}    }}",
        f"{indent}}}",
    ]


@dataclass
class _FastSub4ProjSetup:
    spec: Sm120CopackedTileSpec
    params: list[tuple[str, str, str]]
    slot_ptr_lines: list[str]
    lut_lines: list[str]
    lut_smem: int
    lut_feats: list[str]
    lut_syms: tuple[str, ...]
    row_scale_sym: str
    dec_feats: list[str]


def _setup_fast_sub4_proj(
    spec: Sm120CopackedTileSpec,
    *,
    proj_prefix: str,
    copacked: bool,
    s_lut_base_expr: str,
    threads: int,
    slot_stride_mode: bool,
    init_shared_t5_lut: bool = True,
) -> _FastSub4ProjSetup:
    arg_prefix = f"{proj_prefix}bulk_" if spec.sparse_k > 0 else proj_prefix
    tag = sanitize_ident(proj_prefix.rstrip("_") or "w")
    row_scale_sym = ""
    params: list[tuple[str, str, str]] = []
    lut_lines: list[str] = []
    lut_smem = 0
    lut_feats: list[str] = []
    lut_syms: tuple[str, ...] = ()

    if copacked:
        cop_sym = f"{proj_prefix}copack"
        params.append((f"const uint8_t* __restrict__ {cop_sym}", cop_sym, "ptr"))
        if spec.lut_stream_name is not None:
            lsym = f"{proj_prefix}{spec.lut_stream_name}"
            lcty = "uint32_t" if spec.bulk_kind == "swar_tans" else "int8_t"
            params.append((f"const {lcty}* __restrict__ {lsym}", lsym, "ptr"))
        if spec.scale_fmt == ScaleFmt.PER_ROW_FP32:
            row_scale_sym = f"{arg_prefix}rscale"
            params.append((f"const float* __restrict__ {row_scale_sym}", row_scale_sym, "ptr"))
    else:
        data_sym = f"{arg_prefix}data"
        if spec.bulk_kind == "swar_tans":
            st_sym = f"{arg_prefix}tans_states"
            tlut_sym = f"{arg_prefix}tans_lut"
            params.extend([
                (f"const uint32_t* __restrict__ {data_sym}", data_sym, "ptr"),
                (f"const uint32_t* __restrict__ {st_sym}", st_sym, "ptr"),
                (f"const uint32_t* __restrict__ {tlut_sym}", tlut_sym, "ptr"),
            ])
        elif spec.bulk_kind in ("lut2b", "lut3b"):
            lsym = f"{arg_prefix}lut"
            params.extend([
                (f"const uint8_t* __restrict__ {data_sym}", data_sym, "ptr"),
                (f"const int8_t* __restrict__ {lsym}", lsym, "ptr"),
            ])
        else:
            params.append((f"const uint8_t* __restrict__ {data_sym}", data_sym, "ptr"))
        if spec.scale_fmt == ScaleFmt.BLK64_FP16:
            sc_sym = f"{arg_prefix}scale"
            params.append((f"const uint16_t* __restrict__ {sc_sym}", sc_sym, "ptr"))
        elif spec.scale_fmt == ScaleFmt.BLK64_FP32:
            sc_sym = f"{arg_prefix}scale"
            params.append((f"const float* __restrict__ {sc_sym}", sc_sym, "ptr"))
        elif spec.scale_fmt == ScaleFmt.BLK32_E8M0:
            sc_sym = f"{arg_prefix}scale"
            params.append((f"const uint8_t* __restrict__ {sc_sym}", sc_sym, "ptr"))
        elif spec.scale_fmt == ScaleFmt.PER_ROW_FP32:
            row_scale_sym = f"{arg_prefix}rscale"
            params.append((f"const float* __restrict__ {row_scale_sym}", row_scale_sym, "ptr"))
        if spec.sparse_k > 0:
            params.extend([
                (f"const uint8_t* __restrict__ {proj_prefix}sp_idx", f"{proj_prefix}sp_idx", "ptr"),
                (f"const int8_t* __restrict__ {proj_prefix}sp_val", f"{proj_prefix}sp_val", "ptr"),
            ])

    if spec.bulk_kind == "trit5":
        lut_syms = ("s_t5lut",)
        if init_shared_t5_lut:
            t5_probe = MixedRadixPack(
                CodecAtom(AtomKind.INT2, 0.25), row_pack=1, col_pack=2, base_a=1, base_w=16,
                k_window=64, q_a_max=1, q_w_max=1, carry_free_mma=True,
                scale_fmt=ScaleFmt.BLK64_FP16, storage_packing="trit5",
            )
            lut_lines, _, lut_smem, lut_feats = plan_sm120_cta_lut_preload(
                t5_probe, arg_prefix, smem_base_expr=s_lut_base_expr, threads=threads,
                lut_budget_bytes=2048, trit5_lut_sym="s_t5lut",
            )
    elif spec.bulk_kind == "lut2b":
        lsym = f"{proj_prefix}{spec.lut_stream_name}" if copacked else f"{arg_prefix}lut"
        rvar = f"lut4_{tag}"
        lut_syms = (rvar,)
        lut_lines = [
            f"    const uint32_t {rvar} = static_cast<uint32_t>(static_cast<uint8_t>({lsym}[0]))"
            f" | (static_cast<uint32_t>(static_cast<uint8_t>({lsym}[1])) << 8U)"
            f" | (static_cast<uint32_t>(static_cast<uint8_t>({lsym}[2])) << 16U)"
            f" | (static_cast<uint32_t>(static_cast<uint8_t>({lsym}[3])) << 24U);",
        ]
        lut_feats = ["reg_prmt_lut4"]
    elif spec.bulk_kind == "lut3b":
        lsym = f"{proj_prefix}{spec.lut_stream_name}" if copacked else f"{arg_prefix}lut"
        rlo, rhi = f"lut8_lo_{tag}", f"lut8_hi_{tag}"
        lut_syms = (rlo, rhi)
        lut_lines = [
            f"    const uint32_t {rlo} = static_cast<uint32_t>(static_cast<uint8_t>({lsym}[0]))"
            f" | (static_cast<uint32_t>(static_cast<uint8_t>({lsym}[1])) << 8U)"
            f" | (static_cast<uint32_t>(static_cast<uint8_t>({lsym}[2])) << 16U)"
            f" | (static_cast<uint32_t>(static_cast<uint8_t>({lsym}[3])) << 24U);",
            f"    const uint32_t {rhi} = static_cast<uint32_t>(static_cast<uint8_t>({lsym}[4]))"
            f" | (static_cast<uint32_t>(static_cast<uint8_t>({lsym}[5])) << 8U)"
            f" | (static_cast<uint32_t>(static_cast<uint8_t>({lsym}[6])) << 16U)"
            f" | (static_cast<uint32_t>(static_cast<uint8_t>({lsym}[7])) << 24U);",
        ]
        lut_feats = ["reg_prmt_lut8"]
    elif spec.bulk_kind == "swar_tans":
        lsym = f"{proj_prefix}{spec.lut_stream_name}" if copacked else f"{arg_prefix}tans_lut"
        svar = f"s_tans_lut_{tag}"
        lut_syms = (svar,)
        lut_smem = 128
        lut_lines = [
            f"    uint32_t* {svar} = reinterpret_cast<uint32_t*>({s_lut_base_expr});",
            f"    if (tid < 32) {svar}[tid] = __ldg({lsym} + tid);",
            "    __syncthreads();",
        ]
        lut_feats = ["smem_tans_lut32"]

    if slot_stride_mode:
        final_params, slot_ptr_lines = _make_slot_stride_params(params)
    else:
        final_params, slot_ptr_lines = params, []

    dec_feats = [
        f"{spec.bulk_kind}_reg_direct",
        "copacked_64x64_v1" if copacked else "legacy_raw_stage",
    ]
    return _FastSub4ProjSetup(
        spec=spec,
        params=final_params,
        slot_ptr_lines=slot_ptr_lines,
        lut_lines=lut_lines,
        lut_smem=lut_smem,
        lut_feats=lut_feats,
        lut_syms=lut_syms,
        row_scale_sym=row_scale_sym,
        dec_feats=dec_feats,
    )


def _emit_fast_sub4_scale_expr(
    spec: Sm120CopackedTileSpec,
    raw_u8_sym: str,
    r_expr: str,
    half_expr: str = "0",
) -> str:
    if spec.scale_fmt == ScaleFmt.BLK64_FP16:
        base = f"__half2float(*reinterpret_cast<const __half*>({raw_u8_sym} + {spec.scale_off} + ({r_expr}) * 2))"
    elif spec.scale_fmt == ScaleFmt.BLK64_FP32:
        base = f"reinterpret_cast<const float*>({raw_u8_sym} + {spec.scale_off})[{r_expr}]"
    elif spec.scale_fmt == ScaleFmt.BLK32_E8M0:
        base = f"__uint_as_float(static_cast<uint32_t>({raw_u8_sym}[{spec.scale_off} + ({r_expr}) * 2 + ({half_expr})]) << 23U)"
    elif spec.scale_bytes_per_row == 1:
        base = f"__uint_as_float(static_cast<uint32_t>({raw_u8_sym}[{spec.scale_off} + ({r_expr})]) << 23U)"
    else:
        base = "1.0f"
    if spec.bulk_kind == "trit5" and spec.w_mul == 1:
        return "0.0625f" if base == "1.0f" else f"(({base}) * 0.0625f)"
    return base


def _emit_fast_sub4_load_raw_tile(
    spec: Sm120CopackedTileSpec,
    *,
    proj_prefix: str,
    copacked: bool,
    s_raw_sym: str,
    bk_sub: int,
    threads: int,
    indent: str = "            ",
) -> list[str]:
    arg_prefix = f"{proj_prefix}bulk_" if spec.sparse_k > 0 else proj_prefix
    lines: list[str] = []
    if copacked:
        cop_sym = f"{proj_prefix}copack"
        for kb_s in range(bk_sub):
            k_blk_e = f"(k_tile * {bk_sub} + {kb_s})" if bk_sub > 1 else "k_tile"
            dst_e = f"({s_raw_sym} + {kb_s * spec.tile_v4})" if kb_s > 0 else s_raw_sym
            lines.extend([
                f"{indent}{{",
                f"{indent}    const int32_t _kb = {k_blk_e};",
                f"{indent}    u128_t* _dst_t = {dst_e};",
                f"{indent}    if (_kb < num_k_blks && bn0 < N) {{",
                f"{indent}        const uint8_t* _src_t = {cop_sym} + (static_cast<int64_t>(bn0 >> 6) * num_k_blks + _kb) * {spec.tile_bytes}LL;",
                f"{indent}        #pragma unroll",
                f"{indent}        for (int _idx = tid; _idx < {spec.tile_v4}; _idx += {threads}) cp_async_16B(_dst_t + _idx, _src_t + (_idx << 4));",
                f"{indent}    }} else {{",
                f"{indent}        #pragma unroll",
                f"{indent}        for (int _idx = tid; _idx < {spec.tile_v4}; _idx += {threads}) cp_async_16B_zfill_u32(cvta_shared_u32(_dst_t + _idx), {cop_sym}, 0);",
                f"{indent}    }}",
                f"{indent}}}",
            ])
        return lines

    # Upgraded legacy separate-stream loader staging into the identical 64x64 s_raw tile format.
    data_sym = f"{arg_prefix}data"
    sc_sym = f"{arg_prefix}scale"
    sp_idx_sym = f"{proj_prefix}sp_idx"
    sp_val_sym = f"{proj_prefix}sp_val"
    for kb_s in range(bk_sub):
        k_blk_e = f"(k_tile * {bk_sub} + {kb_s})" if bk_sub > 1 else "k_tile"
        dst_e = f"({s_raw_sym} + {kb_s * spec.tile_v4})" if kb_s > 0 else s_raw_sym
        lines.extend([
            f"{indent}{{",
            f"{indent}    const int32_t _kb = {k_blk_e};",
            f"{indent}    uint8_t* _raw = reinterpret_cast<uint8_t*>({dst_e});",
        ])
        if spec.bulk_kind == "trit5":
            lines.extend([
                f"{indent}    {{",
                f"{indent}        const int _r = tid >> 1, _h = tid & 1; const int32_t _gr = bn0 + _r;",
                f"{indent}        uint8_t* _d = _raw + _r * 13;",
                f"{indent}        if (_gr < N && _kb < num_k_blks) {{",
                f"{indent}            const uint8_t* _s = {data_sym} + (static_cast<int64_t>(_gr) * num_k_blks + _kb) * 13LL;",
                f"{indent}            if (_h == 0) {{\n{indent}                #pragma unroll\n{indent}                for (int _i = 0; _i < 7; ++_i) _d[_i] = __ldg(_s + _i); }}",
                f"{indent}            else {{\n{indent}                #pragma unroll\n{indent}                for (int _i = 7; _i < 13; ++_i) _d[_i] = __ldg(_s + _i); }}",
                f"{indent}        }} else {{",
                f"{indent}            if (_h == 0) {{\n{indent}                #pragma unroll\n{indent}                for (int _i = 0; _i < 7; ++_i) _d[_i] = 121U; }}",
                f"{indent}            else {{\n{indent}                #pragma unroll\n{indent}                for (int _i = 7; _i < 13; ++_i) _d[_i] = 121U; }}",
                f"{indent}        }}",
                f"{indent}    }}",
            ])
        elif spec.bulk_kind == "lut2b":
            lines.extend([
                f"{indent}    if (tid < 64) {{",
                f"{indent}        const int32_t _gr = bn0 + tid;",
                f"{indent}        u128_t* _d16 = reinterpret_cast<u128_t*>(_raw) + tid;",
                f"{indent}        if (_gr < N && _kb < num_k_blks) {{",
                f"{indent}            const uint8_t* _s = {data_sym} + (static_cast<int64_t>(_gr) * num_k_blks + _kb) * 16LL;",
                f"{indent}            if ((reinterpret_cast<uintptr_t>(_s) & 15ULL) == 0ULL) cp_async_16B(_d16, _s);",
                f"{indent}            else {{ uint8_t* _d8 = reinterpret_cast<uint8_t*>(_d16);\n{indent}                #pragma unroll\n{indent}                for (int _i = 0; _i < 16; ++_i) _d8[_i] = __ldg(_s + _i); }}",
                f"{indent}        }} else cp_async_16B_zfill_u32(cvta_shared_u32(_d16), {data_sym}, 0);",
                f"{indent}    }}",
            ])
        elif spec.bulk_kind == "lut3b":
            lines.extend([
                f"{indent}    {{",
                f"{indent}        const int _r = tid >> 1, _h = tid & 1; const int32_t _gr = bn0 + _r;",
                f"{indent}        uint8_t* _d = _raw + _r * 24 + _h * 12;",
                f"{indent}        if (_gr < N && _kb < num_k_blks) {{",
                f"{indent}            const uint8_t* _s = {data_sym} + (static_cast<int64_t>(_gr) * num_k_blks + _kb) * 24LL + _h * 12;",
                f"{indent}            if ((reinterpret_cast<uintptr_t>(_s) & 3ULL) == 0ULL) {{",
                f"{indent}                uint32_t* _d32 = reinterpret_cast<uint32_t*>(_d); const uint32_t* _s32 = reinterpret_cast<const uint32_t*>(_s);",
                f"{indent}                _d32[0] = __ldg(_s32); _d32[1] = __ldg(_s32 + 1); _d32[2] = __ldg(_s32 + 2);",
                f"{indent}            }} else {{\n{indent}                #pragma unroll\n{indent}                for (int _i = 0; _i < 12; ++_i) _d[_i] = __ldg(_s + _i); }}",
                f"{indent}        }} else {{ uint32_t* _d32 = reinterpret_cast<uint32_t*>(_d); _d32[0] = 0U; _d32[1] = 0U; _d32[2] = 0U; }}",
                f"{indent}    }}",
            ])
        elif spec.bulk_kind == "swar_tans":
            st_sym = f"{arg_prefix}tans_states"
            lines.extend([
                f"{indent}    if (tid < 64) {{",
                f"{indent}        const int32_t _gr = bn0 + tid;",
                f"{indent}        uint32_t* _d32 = reinterpret_cast<uint32_t*>(_raw + tid * 20);",
                f"{indent}        if (_gr < N && _kb < num_k_blks) {{",
                f"{indent}            const int64_t _bi = static_cast<int64_t>(_gr) * num_k_blks + _kb;",
                f"{indent}            const uint32_t* _sw = {data_sym} + _bi * 4LL;",
                f"{indent}            _d32[0] = __ldg(_sw); _d32[1] = __ldg(_sw + 1); _d32[2] = __ldg(_sw + 2); _d32[3] = __ldg(_sw + 3);",
                f"{indent}            _d32[4] = __ldg({st_sym} + _bi);",
                f"{indent}        }} else {{ _d32[0] = 0U; _d32[1] = 0U; _d32[2] = 0U; _d32[3] = 0U; _d32[4] = 0U; }}",
                f"{indent}    }}",
            ])
        if spec.sparse_k > 0:
            lines.extend([
                f"{indent}    if (tid < 64) {{",
                f"{indent}        const int32_t _gr = bn0 + tid;",
                f"{indent}        uint8_t* _di = _raw + {spec.sp_idx_off} + tid * {spec.sparse_k};",
                f"{indent}        int8_t* _dv = reinterpret_cast<int8_t*>(_raw + {spec.sp_val_off}) + tid * {spec.sparse_k};",
                f"{indent}        if (_gr < N && _kb < num_k_blks) {{",
                f"{indent}            const int64_t _sb = (static_cast<int64_t>(_gr) * num_k_blks + _kb) * {spec.sparse_k}LL;",
                f"{indent}            #pragma unroll",
                f"{indent}            for (int _s = 0; _s < {spec.sparse_k}; ++_s) {{ _di[_s] = __ldg({sp_idx_sym} + _sb + _s); _dv[_s] = __ldg({sp_val_sym} + _sb + _s); }}",
                f"{indent}        }} else {{",
                f"{indent}            #pragma unroll",
                f"{indent}            for (int _s = 0; _s < {spec.sparse_k}; ++_s) {{ _di[_s] = 255U; _dv[_s] = 0; }}",
                f"{indent}        }}",
                f"{indent}    }}",
            ])
        if spec.scale_bytes_per_row > 0:
            if spec.scale_fmt == ScaleFmt.BLK64_FP16:
                st_stmt = f"reinterpret_cast<uint16_t*>(_raw + {spec.scale_off})[tid] = (_gr < N && _kb < num_k_blks) ? __ldg({sc_sym} + static_cast<int64_t>(_gr) * num_k_blks + _kb) : 0U;"
            elif spec.scale_fmt == ScaleFmt.BLK64_FP32:
                st_stmt = f"reinterpret_cast<float*>(_raw + {spec.scale_off})[tid] = (_gr < N && _kb < num_k_blks) ? __ldg({sc_sym} + static_cast<int64_t>(_gr) * num_k_blks + _kb) : 0.0f;"
            elif spec.scale_fmt == ScaleFmt.BLK32_E8M0:
                st_stmt = f"{{ const int64_t _sb = (static_cast<int64_t>(_gr) * num_k_blks + _kb) * 2LL; _raw[{spec.scale_off} + tid * 2] = (_gr < N && _kb < num_k_blks) ? __ldg({sc_sym} + _sb) : 0U; _raw[{spec.scale_off} + tid * 2 + 1] = (_gr < N && _kb < num_k_blks) ? __ldg({sc_sym} + _sb + 1) : 0U; }}"
            else:
                st_stmt = f"_raw[{spec.scale_off} + tid] = (_gr < N && _kb < num_k_blks) ? __ldg({sc_sym} + static_cast<int64_t>(_gr) * num_k_blks + _kb) : 0U;"
            lines.extend([
                f"{indent}    if (tid < 64) {{ const int32_t _gr = bn0 + tid; {st_stmt} }}",
            ])
        lines.append(f"{indent}}}")
    return lines


def _emit_fast_sub4_dp4a_proj(
    spec: Sm120CopackedTileSpec,
    *,
    s_raw_sym: str,
    s_a_sym: str,
    s_asc_sym: str,
    acc_expr: str,
    lut_syms: tuple[str, ...],
    bk_sub: int,
    m_mode: str,  # "single" | "multi8"
    indent: str = "            ",
) -> list[str]:
    """Emit warp-uniform register-direct DP4A inner loop for one projection over ``bk_sub`` K-blocks.

    Caller provides ``r = ((wid >> 1) << 5) + lane`` (0..63), ``half = wid & 1`` (0 or 1),
    and flat row-major ``sA`` (``4 * bk_sub`` u128 per row).
    """
    lines: list[str] = []
    if spec.bulk_kind == "swar_tans":
        # Sequential 4-way tANS per row: half == 0 decodes all 16 words & computes full 64-elem DP4A; half == 1 skips.
        tlut = lut_syms[0]
        lines.append(f"{indent}if (half == 0) {{")
        for kb_s in range(bk_sub):
            raw_e = f"reinterpret_cast<const uint8_t*>({s_raw_sym} + {kb_s * spec.tile_v4})"
            w_sc_e = _emit_fast_sub4_scale_expr(spec, "_raw", "r", "0")
            lines.extend([
                f"{indent}    {{",
                f"{indent}        const uint8_t* _raw = {raw_e};",
                f"{indent}        const uint32_t* _row_u32 = reinterpret_cast<const uint32_t*>(_raw + r * 20);",
                f"{indent}        uint32_t _w[16];",
                f"{indent}        sm120_swar_tans_decode_row64_mul(_row_u32, _row_u32[4], {tlut}, {spec.w_mul}, _w);",
            ])
            if spec.sparse_k > 0:
                lines.extend([
                    f"{indent}        const uint8_t* _spi = _raw + {spec.sp_idx_off} + r * {spec.sparse_k};",
                    f"{indent}        const int8_t* _spv = reinterpret_cast<const int8_t*>(_raw + {spec.sp_val_off}) + r * {spec.sparse_k};",
                    f"{indent}        #pragma unroll",
                    f"{indent}        for (int _s = 0; _s < {spec.sparse_k}; ++_s) {{",
                    f"{indent}            const uint32_t _js = static_cast<uint32_t>(_spi[_s]); const int8_t _vs = _spv[_s];",
                    f"{indent}            #pragma unroll",
                    f"{indent}            for (int _wi = 0; _wi < 16; ++_wi) _w[_wi] = sm120_sparse_override_k4(_w[_wi], static_cast<uint32_t>(_wi << 2), _js, _vs);",
                    f"{indent}        }}",
                ])
            lines.append(f"{indent}        const float _wsc = {w_sc_e};")
            if m_mode == "single":
                asc_e = f"{s_asc_sym}[{kb_s}]" if s_asc_sym else "1.0f"
                lines.extend([
                    f"{indent}        const uint4* _ap = reinterpret_cast<const uint4*>({s_a_sym} + {kb_s * 4});",
                    f"{indent}        int32_t _dot = 0;",
                    f"{indent}        #pragma unroll",
                    f"{indent}        for (int _q = 0; _q < 4; ++_q) {{ const uint4 _av = _ap[_q]; _dot = sm120_dp4a_s32(_av.x, _w[_q*4], _dot); _dot = sm120_dp4a_s32(_av.y, _w[_q*4+1], _dot); _dot = sm120_dp4a_s32(_av.z, _w[_q*4+2], _dot); _dot = sm120_dp4a_s32(_av.w, _w[_q*4+3], _dot); }}",
                    f"{indent}        {acc_expr} = fmaf(sm120_i22_to_f32_no_i2f(_dot), _wsc * ({asc_e}), {acc_expr});",
                ])
            else:
                asc_e = f"{s_asc_sym}[_mi * {bk_sub} + {kb_s}]" if s_asc_sym else "1.0f"
                lines.extend([
                    f"{indent}        #pragma unroll",
                    f"{indent}        for (int _mi = 0; _mi < 8; ++_mi) if (_mi < m_tile) {{",
                    f"{indent}            const uint4* _ap = reinterpret_cast<const uint4*>({s_a_sym} + (_mi * {bk_sub} + {kb_s}) * 4);",
                    f"{indent}            int32_t _dot = 0;",
                    f"{indent}            #pragma unroll",
                    f"{indent}            for (int _q = 0; _q < 4; ++_q) {{ const uint4 _av = _ap[_q]; _dot = sm120_dp4a_s32(_av.x, _w[_q*4], _dot); _dot = sm120_dp4a_s32(_av.y, _w[_q*4+1], _dot); _dot = sm120_dp4a_s32(_av.z, _w[_q*4+2], _dot); _dot = sm120_dp4a_s32(_av.w, _w[_q*4+3], _dot); }}",
                    f"{indent}            {acc_expr}[_mi] = fmaf(sm120_i22_to_f32_no_i2f(_dot), _wsc * ({asc_e}), {acc_expr}[_mi]);",
                    f"{indent}        }}",
                ])
            lines.append(f"{indent}    }}")
        lines.append(f"{indent}}}")
        return lines

    for kb_s in range(bk_sub):
        raw_e = f"reinterpret_cast<const uint8_t*>({s_raw_sym} + {kb_s * spec.tile_v4})"
        w_sc_e = _emit_fast_sub4_scale_expr(spec, "_raw", "r", "half")
        lines.extend([
            f"{indent}{{",
            f"{indent}    const uint8_t* _raw = {raw_e};",
            f"{indent}    const uint8_t* _row_b = _raw + r * {spec.bulk_bytes_per_row};",
            f"{indent}    uint32_t _w[8];",
        ])
        if spec.bulk_kind == "trit5":
            lines.append(f"{indent}    if (half == 0) sm120_trit5_decode_half0_mul16(_row_b, {lut_syms[0]}, _w); else sm120_trit5_decode_half1_mul16(_row_b, {lut_syms[0]}, _w);")
            elem_fn = lambda j_e: f"sm120_trit5_elem_mul16(_row_b, {lut_syms[0]}, {j_e})"
        elif spec.bulk_kind == "lut2b":
            lines.append(f"{indent}    sm120_lut2b_decode_half(_row_b, {lut_syms[0]}, half, _w);")
            elem_fn = lambda j_e: f"sm120_lut2b_elem(_row_b, {lut_syms[0]}, {j_e})"
        else:
            lines.append(f"{indent}    sm120_lut3b_decode_half(_row_b, {lut_syms[0]}, {lut_syms[1]}, half, _w);")
            elem_fn = lambda j_e: f"sm120_lut3b_elem(_row_b, {lut_syms[0]}, {lut_syms[1]}, {j_e})"

        lines.append(f"{indent}    const float _wsc = {w_sc_e};")

        # Precompute branchless sparse outlier deltas ONCE (amortized across all m_tile rows!).
        sp_n_own = (spec.sparse_k + 1) // 2
        if spec.sparse_k > 0:
            lines.extend([
                f"{indent}    const uint8_t* _spi = _raw + {spec.sp_idx_off} + r * {spec.sparse_k};",
                f"{indent}    const int8_t* _spv = reinterpret_cast<const int8_t*>(_raw + {spec.sp_val_off}) + r * {spec.sparse_k};",
                f"{indent}    uint32_t _sp_j[{sp_n_own}]; int32_t _sp_d[{sp_n_own}];",
                f"{indent}    #pragma unroll",
                f"{indent}    for (int _oi = 0; _oi < {sp_n_own}; ++_oi) {{",
                f"{indent}        const int _s = (_oi << 1) + half;",
                f"{indent}        uint32_t _js = 0U; int32_t _dl = 0;",
                f"{indent}        if (_s < {spec.sparse_k}) {{",
                f"{indent}            const uint32_t _jr = static_cast<uint32_t>(_spi[_s]);",
                f"{indent}            bool _act = (_jr < 64U);",
                f"{indent}            #pragma unroll",
                f"{indent}            for (int _s2 = _s + 1; _s2 < {spec.sparse_k}; ++_s2) if (static_cast<uint32_t>(_spi[_s2]) == _jr) _act = false;",
                f"{indent}            _js = _jr & 63U;",
                f"{indent}            if (_act) _dl = static_cast<int32_t>(_spv[_s]) - static_cast<int32_t>({elem_fn('_js')});",
                f"{indent}        }}",
                f"{indent}        _sp_j[_oi] = _js; _sp_d[_oi] = _dl;",
                f"{indent}    }}",
            ])

        if m_mode == "single":
            asc_e = f"{s_asc_sym}[{kb_s}]" if s_asc_sym else "1.0f"
            lines.extend([
                f"{indent}    const uint4* _ap = reinterpret_cast<const uint4*>({s_a_sym} + {kb_s * 4}) + (half << 1);",
                f"{indent}    const uint4 _a0 = _ap[0], _a1 = _ap[1];",
                f"{indent}    int32_t _dot = 0;",
                f"{indent}    _dot = sm120_dp4a_s32(_a0.x, _w[0], _dot); _dot = sm120_dp4a_s32(_a0.y, _w[1], _dot);",
                f"{indent}    _dot = sm120_dp4a_s32(_a0.z, _w[2], _dot); _dot = sm120_dp4a_s32(_a0.w, _w[3], _dot);",
                f"{indent}    _dot = sm120_dp4a_s32(_a1.x, _w[4], _dot); _dot = sm120_dp4a_s32(_a1.y, _w[5], _dot);",
                f"{indent}    _dot = sm120_dp4a_s32(_a1.z, _w[6], _dot); _dot = sm120_dp4a_s32(_a1.w, _w[7], _dot);",
            ])
            if spec.sparse_k > 0:
                lines.extend([
                    f"{indent}    const int8_t* _sa8 = reinterpret_cast<const int8_t*>({s_a_sym} + {kb_s * 4});",
                    f"{indent}    #pragma unroll",
                    f"{indent}    for (int _oi = 0; _oi < {sp_n_own}; ++_oi) _dot += static_cast<int32_t>(_sa8[_sp_j[_oi]]) * _sp_d[_oi];",
                ])
            lines.append(f"{indent}    {acc_expr} = fmaf(sm120_i22_to_f32_no_i2f(_dot), _wsc * ({asc_e}), {acc_expr});")
        else:
            asc_e = f"{s_asc_sym}[_mi * {bk_sub} + {kb_s}]" if s_asc_sym else "1.0f"
            lines.extend([
                f"{indent}    #pragma unroll",
                f"{indent}    for (int _mi = 0; _mi < 8; ++_mi) if (_mi < m_tile) {{",
                f"{indent}        const uint4* _ap = reinterpret_cast<const uint4*>({s_a_sym} + (_mi * {bk_sub} + {kb_s}) * 4) + (half << 1);",
                f"{indent}        const uint4 _a0 = _ap[0], _a1 = _ap[1];",
                f"{indent}        int32_t _dot = 0;",
                f"{indent}        _dot = sm120_dp4a_s32(_a0.x, _w[0], _dot); _dot = sm120_dp4a_s32(_a0.y, _w[1], _dot);",
                f"{indent}        _dot = sm120_dp4a_s32(_a0.z, _w[2], _dot); _dot = sm120_dp4a_s32(_a0.w, _w[3], _dot);",
                f"{indent}        _dot = sm120_dp4a_s32(_a1.x, _w[4], _dot); _dot = sm120_dp4a_s32(_a1.y, _w[5], _dot);",
                f"{indent}        _dot = sm120_dp4a_s32(_a1.z, _w[6], _dot); _dot = sm120_dp4a_s32(_a1.w, _w[7], _dot);",
            ])
            if spec.sparse_k > 0:
                lines.extend([
                    f"{indent}        const int8_t* _sa8 = reinterpret_cast<const int8_t*>({s_a_sym} + (_mi * {bk_sub} + {kb_s}) * 4);",
                    f"{indent}        #pragma unroll",
                    f"{indent}        for (int _oi = 0; _oi < {sp_n_own}; ++_oi) _dot += static_cast<int32_t>(_sa8[_sp_j[_oi]]) * _sp_d[_oi];",
                ])
            lines.extend([
                f"{indent}        {acc_expr}[_mi] = fmaf(sm120_i22_to_f32_no_i2f(_dot), _wsc * ({asc_e}), {acc_expr}[_mi]);",
                f"{indent}    }}",
            ])
        lines.append(f"{indent}}}")
    return lines


def _emit_fast_sub4_imma_proj(
    spec: Sm120CopackedTileSpec,
    *,
    tm: int,
    tn: int,
    bk_sub: int,
    row_v4: int,
    swz_fn: str,
    s_raw_sym: str,
    s_a_sym: str,
    s_asc_sym: str,
    acc_sym: str,
    lut_syms: tuple[str, ...],
    indent: str = "            ",
) -> list[str]:
    """Emit register-direct ``mma_s8_m16n8k32`` (IMMA) for ``M > 8`` decoding directly from ``s_raw`` (zero unpacked ``sB``!)."""
    lines: list[str] = []
    for kb_s in range(bk_sub):
        raw_e = f"reinterpret_cast<const uint8_t*>({s_raw_sym} + {kb_s * spec.tile_v4})"
        lines.extend([
            f"{indent}{{",
            f"{indent}    const uint8_t* _raw = {raw_e};",
            f"{indent}    int32_t t_acc[{tm}][{tn}][4];",
            f"{indent}    #pragma unroll",
            f"{indent}    for (int mi = 0; mi < {tm}; ++mi) for (int ni = 0; ni < {tn}; ++ni) t_acc[mi][ni][0] = t_acc[mi][ni][1] = t_acc[mi][ni][2] = t_acc[mi][ni][3] = 0;",
        ])
        if spec.bulk_kind == "swar_tans":
            lines.extend([
                f"{indent}    uint32_t ra[2][{tm}][4];",
                f"{indent}    #pragma unroll",
                f"{indent}    for (int kk = 0; kk < 2; ++kk) {{",
                f"{indent}        #pragma unroll",
                f"{indent}        for (int mi = 0; mi < {tm}; ++mi) {{",
                f"{indent}            const int ar = wm_id * {tm * 16} + mi * 16 + (lane & 15), ac16 = ({kb_s * 2} + kk) * 2 + ((lane >> 4) & 1);",
                f"{indent}            ldmatrix_x4(ra[kk][mi][0], ra[kk][mi][1], ra[kk][mi][2], ra[kk][mi][3], {s_a_sym} + ar * {row_v4} + {swz_fn}(ar, ac16));",
                f"{indent}        }}",
                f"{indent}    }}",
                f"{indent}    #pragma unroll",
                f"{indent}    for (int ni = 0; ni < {tn}; ++ni) {{",
                f"{indent}        const int32_t br = wn_id * {tn * 8} + ni * 8 + gid;",
                f"{indent}        const uint32_t* _row_u32 = reinterpret_cast<const uint32_t*>(_raw + br * 20);",
                f"{indent}        uint32_t _tw[16];",
                f"{indent}        sm120_swar_tans_decode_row64_mul(_row_u32, _row_u32[4], {lut_syms[0]}, {spec.w_mul}, _tw);",
            ])
            if spec.sparse_k > 0:
                lines.extend([
                    f"{indent}        const uint8_t* _spi = _raw + {spec.sp_idx_off} + br * {spec.sparse_k};",
                    f"{indent}        const int8_t* _spv = reinterpret_cast<const int8_t*>(_raw + {spec.sp_val_off}) + br * {spec.sparse_k};",
                    f"{indent}        #pragma unroll",
                    f"{indent}        for (int _s = 0; _s < {spec.sparse_k}; ++_s) {{",
                    f"{indent}            const uint32_t _js = static_cast<uint32_t>(_spi[_s]); const int8_t _vs = _spv[_s];",
                    f"{indent}            #pragma unroll",
                    f"{indent}            for (int _wi = 0; _wi < 16; ++_wi) _tw[_wi] = sm120_sparse_override_k4(_tw[_wi], static_cast<uint32_t>(_wi << 2), _js, _vs);",
                    f"{indent}        }}",
                ])
            lines.extend([
                f"{indent}        #pragma unroll",
                f"{indent}        for (int kk = 0; kk < 2; ++kk) {{",
                f"{indent}            const uint32_t b0 = _tw[(kk << 3) + tid4], b1 = _tw[(kk << 3) + 4 + tid4];",
                f"{indent}            #pragma unroll",
                f"{indent}            for (int mi = 0; mi < {tm}; ++mi)",
                f"{indent}                mma_s8_m16n8k32(t_acc[mi][ni][0], t_acc[mi][ni][1], t_acc[mi][ni][2], t_acc[mi][ni][3], ra[kk][mi][0], ra[kk][mi][1], ra[kk][mi][2], ra[kk][mi][3], b0, b1, t_acc[mi][ni][0], t_acc[mi][ni][1], t_acc[mi][ni][2], t_acc[mi][ni][3]);",
                f"{indent}        }}",
                f"{indent}    }}",
            ])
        else:
            def _dec_k4(k_e: str) -> str:
                if spec.bulk_kind == "trit5":
                    return f"sm120_trit5_decode_k4_mul16(_row_b, {lut_syms[0]}, {k_e})"
                if spec.bulk_kind == "lut2b":
                    return f"sm120_lut2b_decode_k4(_row_b, {lut_syms[0]}, {k_e})"
                return f"sm120_lut3b_decode_k4(_row_b, {lut_syms[0]}, {lut_syms[1]}, {k_e})"

            is_blk32_e8m0 = (spec.scale_fmt == ScaleFmt.BLK32_E8M0)
            lines.extend([
                f"{indent}    #pragma unroll",
                f"{indent}    for (int kk = 0; kk < 2; ++kk) {{",
                *(
                    [
                        f"{indent}        #pragma unroll",
                        f"{indent}        for (int mi = 0; mi < {tm}; ++mi) for (int ni = 0; ni < {tn}; ++ni) t_acc[mi][ni][0] = t_acc[mi][ni][1] = t_acc[mi][ni][2] = t_acc[mi][ni][3] = 0;",
                    ]
                    if is_blk32_e8m0 else []
                ),
                f"{indent}        uint32_t ra[{tm}][4];",
                f"{indent}        #pragma unroll",
                f"{indent}        for (int mi = 0; mi < {tm}; ++mi) {{",
                f"{indent}            const int ar = wm_id * {tm * 16} + mi * 16 + (lane & 15), ac16 = ({kb_s * 2} + kk) * 2 + ((lane >> 4) & 1);",
                f"{indent}            ldmatrix_x4(ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], {s_a_sym} + ar * {row_v4} + {swz_fn}(ar, ac16));",
                f"{indent}        }}",
                f"{indent}        const uint32_t _k0 = static_cast<uint32_t>(kk * 32 + (tid4 << 2)), _k1 = _k0 + 16U;",
                f"{indent}        #pragma unroll",
                f"{indent}        for (int ni = 0; ni < {tn}; ++ni) {{",
                f"{indent}            const int32_t br = wn_id * {tn * 8} + ni * 8 + gid;",
                f"{indent}            const uint8_t* _row_b = _raw + br * {spec.bulk_bytes_per_row};",
                f"{indent}            uint32_t b0 = {_dec_k4('_k0')}, b1 = {_dec_k4('_k1')};",
            ])
            if spec.sparse_k > 0:
                lines.extend([
                    f"{indent}            const uint8_t* _spi = _raw + {spec.sp_idx_off} + br * {spec.sparse_k};",
                    f"{indent}            const int8_t* _spv = reinterpret_cast<const int8_t*>(_raw + {spec.sp_val_off}) + br * {spec.sparse_k};",
                    f"{indent}            #pragma unroll",
                    f"{indent}            for (int _s = 0; _s < {spec.sparse_k}; ++_s) {{",
                    f"{indent}                const uint32_t _js = static_cast<uint32_t>(_spi[_s]); const int8_t _vs = _spv[_s];",
                    f"{indent}                b0 = sm120_sparse_override_k4(b0, _k0, _js, _vs);",
                    f"{indent}                b1 = sm120_sparse_override_k4(b1, _k1, _js, _vs);",
                    f"{indent}            }}",
                ])
            lines.extend([
                f"{indent}            #pragma unroll",
                f"{indent}            for (int mi = 0; mi < {tm}; ++mi)",
                f"{indent}                mma_s8_m16n8k32(t_acc[mi][ni][0], t_acc[mi][ni][1], t_acc[mi][ni][2], t_acc[mi][ni][3], ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], b0, b1, t_acc[mi][ni][0], t_acc[mi][ni][1], t_acc[mi][ni][2], t_acc[mi][ni][3]);",
                f"{indent}        }}",
            ])
            if is_blk32_e8m0:
                ws0_e = _emit_fast_sub4_scale_expr(spec, "_raw", "_cl0", "kk")
                ws1_e = _emit_fast_sub4_scale_expr(spec, "_raw", "_cl1", "kk")
                lines.extend([
                    f"{indent}        const int32_t _t_col_off = tid4 << 1;",
                    *(
                        [
                            f"{indent}        float _as0[{tm}], _as1[{tm}];",
                            f"{indent}        #pragma unroll",
                            f"{indent}        for (int mi = 0; mi < {tm}; ++mi) {{ const int32_t _rl0 = wm_id * {tm * 16} + mi * 16 + gid; _as0[mi] = {s_asc_sym}[_rl0 * {bk_sub} + {kb_s}]; _as1[mi] = {s_asc_sym}[(_rl0 + 8) * {bk_sub} + {kb_s}]; }}",
                        ]
                        if s_asc_sym else []
                    ),
                    f"{indent}        #pragma unroll",
                    f"{indent}        for (int ni = 0; ni < {tn}; ++ni) {{",
                    f"{indent}            const int32_t _cl0 = wn_id * {tn * 8} + ni * 8 + _t_col_off, _cl1 = _cl0 + 1;",
                    f"{indent}            const float _ws0 = (bn0 + _cl0 < N) ? ({ws0_e}) : 0.0f;",
                    f"{indent}            const float _ws1 = (bn0 + _cl1 < N) ? ({ws1_e}) : 0.0f;",
                    f"{indent}            #pragma unroll",
                    f"{indent}            for (int mi = 0; mi < {tm}; ++mi) {{",
                    f"{indent}                {acc_sym}[mi][ni][0] = fmaf(sm120_i22_to_f32_no_i2f(t_acc[mi][ni][0]), {'_ws0 * _as0[mi]' if s_asc_sym else '_ws0'}, {acc_sym}[mi][ni][0]);",
                    f"{indent}                {acc_sym}[mi][ni][1] = fmaf(sm120_i22_to_f32_no_i2f(t_acc[mi][ni][1]), {'_ws1 * _as0[mi]' if s_asc_sym else '_ws1'}, {acc_sym}[mi][ni][1]);",
                    f"{indent}                {acc_sym}[mi][ni][2] = fmaf(sm120_i22_to_f32_no_i2f(t_acc[mi][ni][2]), {'_ws0 * _as1[mi]' if s_asc_sym else '_ws0'}, {acc_sym}[mi][ni][2]);",
                    f"{indent}                {acc_sym}[mi][ni][3] = fmaf(sm120_i22_to_f32_no_i2f(t_acc[mi][ni][3]), {'_ws1 * _as1[mi]' if s_asc_sym else '_ws1'}, {acc_sym}[mi][ni][3]);",
                    f"{indent}            }}",
                    f"{indent}        }}",
                ])
            lines.append(f"{indent}    }}")

        if spec.scale_fmt != ScaleFmt.BLK32_E8M0:
            ws0_e = _emit_fast_sub4_scale_expr(spec, "_raw", "_cl0", "0")
            ws1_e = _emit_fast_sub4_scale_expr(spec, "_raw", "_cl1", "0")
            lines.extend([
                f"{indent}    const int32_t _t_col_off = tid4 << 1;",
                *(
                    [
                        f"{indent}    float _as0[{tm}], _as1[{tm}];",
                        f"{indent}    #pragma unroll",
                        f"{indent}    for (int mi = 0; mi < {tm}; ++mi) {{ const int32_t _rl0 = wm_id * {tm * 16} + mi * 16 + gid; _as0[mi] = {s_asc_sym}[_rl0 * {bk_sub} + {kb_s}]; _as1[mi] = {s_asc_sym}[(_rl0 + 8) * {bk_sub} + {kb_s}]; }}",
                    ]
                    if s_asc_sym else []
                ),
                f"{indent}    #pragma unroll",
                f"{indent}    for (int ni = 0; ni < {tn}; ++ni) {{",
                f"{indent}        const int32_t _cl0 = wn_id * {tn * 8} + ni * 8 + _t_col_off, _cl1 = _cl0 + 1;",
                f"{indent}        const float _ws0 = (bn0 + _cl0 < N) ? ({ws0_e}) : 0.0f;",
                f"{indent}        const float _ws1 = (bn0 + _cl1 < N) ? ({ws1_e}) : 0.0f;",
                f"{indent}        #pragma unroll",
                f"{indent}        for (int mi = 0; mi < {tm}; ++mi) {{",
                f"{indent}            {acc_sym}[mi][ni][0] = fmaf(sm120_i22_to_f32_no_i2f(t_acc[mi][ni][0]), {'_ws0 * _as0[mi]' if s_asc_sym else '_ws0'}, {acc_sym}[mi][ni][0]);",
                f"{indent}            {acc_sym}[mi][ni][1] = fmaf(sm120_i22_to_f32_no_i2f(t_acc[mi][ni][1]), {'_ws1 * _as0[mi]' if s_asc_sym else '_ws1'}, {acc_sym}[mi][ni][1]);",
                f"{indent}            {acc_sym}[mi][ni][2] = fmaf(sm120_i22_to_f32_no_i2f(t_acc[mi][ni][2]), {'_ws0 * _as1[mi]' if s_asc_sym else '_ws0'}, {acc_sym}[mi][ni][2]);",
                f"{indent}            {acc_sym}[mi][ni][3] = fmaf(sm120_i22_to_f32_no_i2f(t_acc[mi][ni][3]), {'_ws1 * _as1[mi]' if s_asc_sym else '_ws1'}, {acc_sym}[mi][ni][3]);",
                f"{indent}        }}",
                f"{indent}    }}",
            ])
        lines.append(f"{indent}}}")
    return lines


def _emit_fast_sub4_dp4a_gemm_epilogue(
    *,
    ebm: int,
    ebn: int,
    threads: int,
    out_mode: str,
    extra_col_scale: str = "",
    extra_gscale: str = "",
    indent: str = "        ",
) -> list[str]:
    """Emit coalesced DP4A epilogue for ``m_tile <= 8`` (half==0 holds ``acc[0..7]`` for ``col = bn0 + r``)."""
    gs_e = f" * {extra_gscale}[0]" if extra_gscale else ""
    cs_e = (lambda c: f" * {extra_col_scale}[{c}]" if extra_col_scale else "")
    lines: list[str] = [
        f"{indent}cp_async_wait<0>();",
        f"{indent}__syncthreads();",
        f"{indent}float* sRed = reinterpret_cast<float*>(smem);",
        f"{indent}if (half == 1) {{",
        f"{indent}    #pragma unroll",
        f"{indent}    for (int _mi = 0; _mi < 8; ++_mi) if (_mi < m_tile) sRed[_mi * 64 + r] = acc_d[_mi];",
        f"{indent}}}",
        f"{indent}__syncthreads();",
        f"{indent}if (half == 0) {{",
        f"{indent}    #pragma unroll",
        f"{indent}    for (int _mi = 0; _mi < 8; ++_mi) if (_mi < m_tile) acc_d[_mi] += sRed[_mi * 64 + r];",
        f"{indent}}}",
        f"{indent}__syncthreads();",
        f"{indent}float* sWarpAmax = reinterpret_cast<float*>(smem);",
        f"{indent}uint32_t* sRowAmaxU32 = reinterpret_cast<uint32_t*>(sWarpAmax + 16);",
        f"{indent}uint32_t* sRowAmaxOut = sRowAmaxU32 + 8;",
        f"{indent}uint32_t* sIsLast = sRowAmaxOut + 8;",
        f"{indent}const int32_t col = bn0 + r;",
        f"{indent}if (eff_sk <= 1) {{",
    ]
    if out_mode in ("f32", "bf16"):
        st_v = "f32_to_bf16_rn(_v)" if out_mode == "bf16" else "_v"
        lines.extend([
            f"{indent}    if (half == 0 && col < N) {{",
            f"{indent}        const float _cs = 1.0f{cs_e('col')}{gs_e};",
            f"{indent}        #pragma unroll",
            f"{indent}        for (int _mi = 0; _mi < 8; ++_mi) if (_mi < m_tile) {{",
            f"{indent}            const int32_t _rr = bm0 + _mi;",
            f"{indent}            const float _v = acc_d[_mi] * A_row_scale[_rr] * _cs;",
            f"{indent}            O[static_cast<int64_t>(_rr) * N + col] = {st_v};",
            f"{indent}        }}",
            f"{indent}    }}",
        ])
    else:
        lines.extend([
            f"{indent}    const float _cs = (col < N) ? (1.0f{cs_e('col')}{gs_e}) : 0.0f;",
            f"{indent}    #pragma unroll",
            f"{indent}    for (int _mi = 0; _mi < 8; ++_mi) if (_mi < m_tile) {{",
            f"{indent}        const int32_t _rr = bm0 + _mi;",
            f"{indent}        float _v = 0.0f;",
            f"{indent}        if (half == 0 && col < N) {{ _v = acc_d[_mi] * A_row_scale[_rr] * _cs; tmp_f32[static_cast<int64_t>(_rr) * N + col] = _v; }}",
            f"{indent}        float _wm = sm120_warp_reduce_max(fabsf(_v));",
            f"{indent}        if (half == 0 && lane == 0) sWarpAmax[_mi * 2 + (wid >> 1)] = _wm;",
            f"{indent}    }}",
            f"{indent}    __syncthreads();",
            f"{indent}    if (tid < m_tile) {{",
            f"{indent}        const float _rm = fmaxf(sWarpAmax[tid * 2], sWarpAmax[tid * 2 + 1]);",
            f"{indent}        if (_rm > 0.0f) atomicMax(&tmp_amax_u32[bm0 + tid], __float_as_uint(_rm));",
            f"{indent}    }}",
        ])
    lines.extend([
        f"{indent}}} else {{",
        f"{indent}    const int64_t plane = static_cast<int64_t>(M) * N;",
        f"{indent}    if (half == 0 && col < N) {{",
        f"{indent}        #pragma unroll",
        f"{indent}        for (int _mi = 0; _mi < 8; ++_mi) if (_mi < m_tile)",
        f"{indent}            tmp_split[static_cast<int64_t>(sp) * plane + static_cast<int64_t>(bm0 + _mi) * N + col] = acc_d[_mi];",
        f"{indent}    }}",
        f"{indent}    __syncthreads();",
        f"{indent}    const int32_t g_n_ctas = (N + {ebn - 1}) / {ebn};",
        f"{indent}    const int32_t tile_id = static_cast<int32_t>(blockIdx.y) * g_n_ctas + static_cast<int32_t>(blockIdx.x);",
        f"{indent}    if (tid == 0) {{",
        f"{indent}        const uint32_t prev_sp = sm120_atom_add_acq_rel_gpu_u32(&tmp_split_done[tile_id], 1U);",
        f"{indent}        sIsLast[1] = (prev_sp + 1U == static_cast<uint32_t>(eff_sk)) ? 1U : 0U;",
        f"{indent}    }}",
        f"{indent}    __syncthreads();",
        f"{indent}    if (sIsLast[1] == 0U) return;",
        f"{indent}    if (tid == 0) tmp_split_done[tile_id] = 0U;",
        *(
            [
                f"{indent}    if (tid < 8) sRowAmaxU32[tid] = 0U;",
                f"{indent}    __syncthreads();",
            ]
            if out_mode == "i8" else []
        ),
        f"{indent}    const int32_t tile_cols = min({ebn}, N - bn0);",
        f"{indent}    const int32_t tile_elems = m_tile * tile_cols;",
        f"{indent}    for (int32_t idx = tid; idx < tile_elems; idx += {threads}) {{",
        f"{indent}        const int32_t r_loc = idx / tile_cols, c_loc = idx - r_loc * tile_cols;",
        f"{indent}        const int32_t _rr = bm0 + r_loc, _cc = bn0 + c_loc;",
        f"{indent}        const int64_t _o = static_cast<int64_t>(_rr) * N + _cc;",
        f"{indent}        float _sv = 0.0f;",
        f"{indent}        for (int32_t sp_i = 0; sp_i < eff_sk; ++sp_i) _sv += tmp_split[static_cast<int64_t>(sp_i) * plane + _o];",
        f"{indent}        const float _v = _sv * A_row_scale[_rr]{cs_e('_cc')}{gs_e};",
        *(
            [
                f"{indent}        tmp_f32[_o] = _v;",
                f"{indent}        const uint32_t _au = __float_as_uint(fabsf(_v)); if (_au != 0U) atomicMax(&sRowAmaxU32[r_loc], _au);",
            ]
            if out_mode == "i8" else
            [f"{indent}        O[_o] = {'f32_to_bf16_rn(_v)' if out_mode == 'bf16' else '_v'};"]
        ),
        f"{indent}    }}",
        *(
            [
                f"{indent}    __syncthreads();",
                f"{indent}    if (tid < m_tile) {{ const uint32_t _rmu = sRowAmaxU32[tid]; if (_rmu != 0U) atomicMax(&tmp_amax_u32[bm0 + tid], _rmu); }}",
            ]
            if out_mode == "i8" else []
        ),
        f"{indent}}}",
    ])
    if out_mode == "i8":
        lines.extend([
            f"{indent}__syncthreads();",
            f"{indent}if (tid == 0) {{",
            f"{indent}    const uint32_t expected = static_cast<uint32_t>((N + {ebn - 1}) / {ebn});",
            f"{indent}    const uint32_t prev = sm120_atom_add_acq_rel_gpu_u32(&tmp_done[blockIdx.y], 1U);",
            f"{indent}    sIsLast[0] = (prev + 1U == expected) ? 1U : 0U;",
            f"{indent}}}",
            f"{indent}__syncthreads();",
            f"{indent}if (sIsLast[0] != 0U) {{",
            f"{indent}    if (tid < m_tile) {{ const int32_t _rr = bm0 + tid; sRowAmaxOut[tid] = tmp_amax_u32[_rr]; tmp_amax_u32[_rr] = 0U; }}",
            f"{indent}    if (tid == 0) tmp_done[blockIdx.y] = 0U;",
            f"{indent}    __syncthreads();",
            f"{indent}    const bool vec4_ok = ((N & 3) == 0) && ((reinterpret_cast<uintptr_t>(O_i8) & 3ULL) == 0ULL) && ((reinterpret_cast<uintptr_t>(tmp_f32) & 15ULL) == 0ULL);",
            f"{indent}    for (int32_t r_loc = 0; r_loc < m_tile; ++r_loc) {{",
            f"{indent}        const int32_t _rr = bm0 + r_loc;",
            f"{indent}        float o_sc = 1.0f, inv_sc = 0.0f;",
            f"{indent}        sm120_ue8m0_dyadic_scale_from_amax_u32(sRowAmaxOut[r_loc], o_sc, inv_sc);",
            f"{indent}        if (tid == 0) O_row_scale[_rr] = o_sc;",
            f"{indent}        const int64_t row_off = static_cast<int64_t>(_rr) * N;",
            f"{indent}        if (vec4_ok) {{",
            f"{indent}            const int32_t n4 = N >> 2;",
            f"{indent}            const float4* src4 = reinterpret_cast<const float4*>(tmp_f32 + row_off);",
            f"{indent}            uint32_t* dst4 = reinterpret_cast<uint32_t*>(O_i8 + row_off);",
            f"{indent}            for (int32_t c4 = tid; c4 < n4; c4 += {threads}) {{",
            f"{indent}                const float4 vf = src4[c4];",
            f"{indent}                dst4[c4] = sm120_f32x4_sr_to_i8x4_no_f2i(vf.x * inv_sc, vf.y * inv_sc, vf.z * inv_sc, vf.w * inv_sc, prng_seed, static_cast<uint32_t>(row_off + (c4 << 2)));",
            f"{indent}            }}",
            f"{indent}        }} else {{",
            f"{indent}            for (int32_t c = tid; c < N; c += {threads}) {{",
            f"{indent}                const float _v = tmp_f32[row_off + c] * inv_sc;",
            f"{indent}                O_i8[row_off + c] = sm120_f32_sr_to_i8_no_f2i(_v, sm120_sr_hash_u32(prng_seed, static_cast<uint32_t>(row_off + c)));",
            f"{indent}            }}",
            f"{indent}        }}",
            f"{indent}    }}",
            f"{indent}}}",
        ])
    lines.append(f"{indent}return;")
    return lines


def _emit_sub4_mr_scale_spec(
    scale_fmt: ScaleFmt, arg_prefix: str,
) -> tuple[tuple[str, str, str], Callable[[str, str], str] | None, str]:
    if scale_fmt == ScaleFmt.BLK64_FP16:
        sym = f"{arg_prefix}scale"
        return (f"const uint16_t* __restrict__ {sym}", sym, "ptr"), (
            lambda col_e, kb_e, _s=sym: f"__half2float(*reinterpret_cast<const __half*>(&{_s}[(int64_t)({col_e}) * (num_k_blks) + ({kb_e})]))"
        ), ""
    if scale_fmt == ScaleFmt.BLK64_FP32:
        sym = f"{arg_prefix}scale"
        return (f"const float* __restrict__ {sym}", sym, "ptr"), (
            lambda col_e, kb_e, _s=sym: f"{_s}[(int64_t)({col_e}) * (num_k_blks) + ({kb_e})]"
        ), ""
    if scale_fmt == ScaleFmt.PER_ROW_FP32:
        sym = f"{arg_prefix}rscale"
        return (f"const float* __restrict__ {sym}", sym, "ptr"), None, sym
    raise NotImplementedError(
        f"TODO: SM 120 emit_sm120_sub4_i8_gemm_cuda unsupported MixedRadixPack scale_fmt={scale_fmt!r}"
    )


def emit_sm120_sub4_i8_gemm_cuda(
    weight_codec: CodecExpr,
    *,
    out_mode: str = "i8",
    fwht64_act: bool = False,
    fwht64_rad_mask: int | None = None,
    bm: int = 32,
    bn: int = 64,
    bk: int = 64,
    stages: int | None = None,
    copacked: bool = False,
    kernel_name: str | None = None,
) -> Sm120JitKernelSource:
    """Emit zero-I2F SM 120 sub-4-bit GEMM with coalesced ``cp.async.16B`` raw-tile pipeline, shared-LUT / PRMT register-direct decode, ``M<=8`` DP4A fast path, and ``M>8`` IMMA path."""
    if out_mode not in ("i8", "bf16", "f32"):
        raise ValueError(f"Unsupported out_mode={out_mode!r}; expected one of ('i8', 'bf16', 'f32')")
    eff_stages_in = (3 if copacked else 2) if stages is None else int(stages)
    ebm, ebn, ebk, estg, wm, wn, tm, tn = _validate_wire_gemm_tile(bm, bn, bk, eff_stages_in)
    if copacked and ebn != 64:
        raise ValueError(f"copacked_64x64_v1 requires bn=64, got bn={ebn}")
    threads = wm * wn * 32
    total_warps = wm * wn
    row_v4 = ebk // 16
    k_per_stage = ebk // 32
    bk_sub = ebk // 64
    smem_a_v4 = ebm * row_v4
    smem_b_v4 = ebn * row_v4

    bulk_codec, eff_fwht64, eff_rad_mask, sparse_k = _peel_sub4_wire_codec(
        weight_codec, fwht64_act=fwht64_act, fwht64_rad_mask=fwht64_rad_mask,
    )
    fast_spec = (
        _try_describe_fast_sub4(
            weight_codec, fwht64_act=fwht64_act, fwht64_rad_mask=fwht64_rad_mask, copacked=copacked,
        )
        if ebn == 64 else None
    )
    if copacked and fast_spec is None:
        raise NotImplementedError(
            f"TODO: SM 120 emit_sm120_sub4_i8_gemm_cuda copacked=True requires trit5/lut2b/lut3b/swar_tans, got {weight_codec!r}"
        )

    fwht_tag = ""
    if eff_fwht64:
        def_mask = int(RAD_FWHT64_BASIS.rad_sign_mask) & 0xFFFFFFFFFFFFFFFF
        fwht_tag = "_fwht64" if eff_rad_mask == def_mask else f"_fwht64_m{eff_rad_mask & 0xFFFF:04x}"
    cop_tag = "_copack" if copacked else ""
    kname = sanitize_ident(
        kernel_name or f"sm120_tc_sub4_i8_{weight_codec.label()}{fwht_tag}{cop_tag}_o{out_mode}_{ebm}x{ebn}x{ebk}s{estg}"
    )
    swz_mask = row_v4 - 1
    swz_src = f"__device__ __forceinline__ int sub4_swz(int r, int c16) {{ return c16 ^ (r & {swz_mask}); }}"

    if fast_spec is not None:
        setup = _setup_fast_sub4_proj(
            fast_spec, proj_prefix="w_", copacked=copacked, s_lut_base_expr="s_lut_base",
            threads=threads, slot_stride_mode=False, init_shared_t5_lut=True,
        )
        w_params = setup.params
        w_pnames = tuple(pn for _, pn, ct in w_params if ct == "ptr")
        params: list[tuple[str, str, str]] = [
            ("const int8_t* __restrict__ A", "A", "ptr"),
            ("const float* __restrict__ A_row_scale", "A_row_scale", "ptr"),
            *w_params,
        ]
        if out_mode == "i8":
            params.extend([
                ("int8_t* __restrict__ O_i8", "O_i8", "ptr"),
                ("float* __restrict__ O_row_scale", "O_row_scale", "ptr"),
                ("float* __restrict__ tmp_f32", "tmp_f32", "ptr"),
                ("uint32_t* __restrict__ tmp_amax_u32", "tmp_amax_u32", "ptr"),
                ("uint32_t* __restrict__ tmp_done", "tmp_done", "ptr"),
            ])
            out_pnames: tuple[str, ...] = ("O_i8", "O_row_scale")
        elif out_mode == "bf16":
            params.append(("uint16_t* __restrict__ O", "O", "ptr"))
            out_pnames = ("O",)
        else:
            params.append(("float* __restrict__ O", "O", "ptr"))
            out_pnames = ("O",)
        params.extend([
            ("float* __restrict__ tmp_split", "tmp_split", "ptr"),
            ("uint32_t* __restrict__ tmp_split_done", "tmp_split_done", "ptr"),
            ("int32_t M", "M", "i32"),
            ("int32_t N", "N", "i32"),
            ("int32_t K", "K", "i32"),
            ("int32_t split_k", "split_k", "i32"),
            *([("uint32_t prng_seed", "prng_seed", "u32")] if out_mode == "i8" else []),
        ])

        smem_b_raw_v4 = fast_spec.tile_v4 * bk_sub
        smem_asc_v4 = ((ebm * bk_sub + 3) // 4) if eff_fwht64 else 0
        sa_sc_off_v4 = smem_a_v4 + smem_b_raw_v4
        stage_v4 = sa_sc_off_v4 + smem_asc_v4
        pipe_bytes = stage_v4 * 16 * estg
        lut_base_v4 = pipe_bytes // 16
        ep_smem_bytes = max(2048, (((wn * ebm + 2 * ebm + 8) * 4 + 15) // 16) * 16)
        smem_bytes = max(pipe_bytes + setup.lut_smem, ep_smem_bytes)
        wait_stmt = (
            "            cp_async_wait<0>();"
            if estg == 2 else
            f"            if (step + {estg - 1} < n_kt) {{ cp_async_wait<{estg - 2}>(); }} else {{ cp_async_wait<0>(); }}"
        )

        load_b_raw = _emit_fast_sub4_load_raw_tile(
            fast_spec, proj_prefix="w_", copacked=copacked, s_raw_sym="sB_raw",
            bk_sub=bk_sub, threads=threads, indent="            ",
        )
        load_a_dp4a = _emit_sub4_a_stage_lines(
            bm=ebm, row_v4=row_v4, bk_sub=bk_sub, threads=threads, total_warps=total_warps,
            fwht64_act=eff_fwht64, rad_mask=eff_rad_mask, sa_sc_off_v4=sa_sc_off_v4, flat_dp4a=True,
        )
        load_a_imma = _emit_sub4_a_stage_lines(
            bm=ebm, row_v4=row_v4, bk_sub=bk_sub, threads=threads, total_warps=total_warps,
            fwht64_act=eff_fwht64, rad_mask=eff_rad_mask, sa_sc_off_v4=sa_sc_off_v4, flat_dp4a=False,
        )
        s_asc_sym = "sA_blk_sc" if eff_fwht64 else ""
        dp4a_m1 = _emit_fast_sub4_dp4a_proj(
            fast_spec, s_raw_sym="sB_raw", s_a_sym="sA", s_asc_sym=s_asc_sym,
            acc_expr="acc_d[0]", lut_syms=setup.lut_syms, bk_sub=bk_sub, m_mode="single", indent="                ",
        )
        dp4a_m8 = _emit_fast_sub4_dp4a_proj(
            fast_spec, s_raw_sym="sB_raw", s_a_sym="sA", s_asc_sym=s_asc_sym,
            acc_expr="acc_d", lut_syms=setup.lut_syms, bk_sub=bk_sub, m_mode="multi8", indent="                ",
        )
        imma_lines = _emit_fast_sub4_imma_proj(
            fast_spec, tm=tm, tn=tn, bk_sub=bk_sub, row_v4=row_v4, swz_fn="sub4_swz",
            s_raw_sym="sB_raw", s_a_sym="sA", s_asc_sym=s_asc_sym,
            acc_sym="acc", lut_syms=setup.lut_syms, indent="            ",
        )
        dp4a_ep = _emit_fast_sub4_dp4a_gemm_epilogue(
            ebm=ebm, ebn=ebn, threads=threads, out_mode=out_mode,
            extra_col_scale=setup.row_scale_sym, indent="        ",
        )
        imma_ep = _emit_wire_gemm_epilogue(
            bm=ebm, bn=ebn, tm=tm, tn=tn, wn=wn, threads=threads, groups=1,
            out_mode=out_mode, has_a_row_scale=True, acc_is_i32=False,
            extra_col_scale=setup.row_scale_sym, extra_gscale="",
            split_k_capable=True, dyadic_scale=True,
        )
        asc_decl = [f"            const float* sA_blk_sc = reinterpret_cast<const float*>(sA + {sa_sc_off_v4});"] if eff_fwht64 else []
        body = [
            "    extern __shared__ u128_t smem[];",
            *([f"    u128_t* s_lut_base = smem + {lut_base_v4};"] if setup.lut_smem else []),
            "    const int32_t tid = static_cast<int32_t>(threadIdx.x), wid = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3;",
            "    (void)gid; (void)tid4;",
            f"    const int32_t wm_id = wid / {wn}, wn_id = wid % {wn};",
            f"    const int32_t bn0 = static_cast<int32_t>(blockIdx.x) * {ebn}, bm0 = static_cast<int32_t>(blockIdx.y) * {ebm}, g = 0; (void)g;",
            "    const int32_t eff_sk = (split_k > 1) ? split_k : 1;",
            "    const int32_t sp = static_cast<int32_t>(blockIdx.z);",
            "    if (bm0 >= M || bn0 >= N || sp >= eff_sk) return;",
            f"    const int32_t m_tile = min({ebm}, M - bm0);",
            f"    const int32_t num_k_blks = (K + 63) / 64, total_kt = (K + {ebk - 1}) / {ebk};",
            "    const int32_t kt_per = (total_kt + eff_sk - 1) / eff_sk;",
            "    const int32_t kt_start = min(total_kt, sp * kt_per), kt_end = min(total_kt, kt_start + kt_per), n_kt = kt_end - kt_start;",
            "    const bool fast_a = ((K & 15) == 0) && ((reinterpret_cast<uintptr_t>(A) & 15ULL) == 0ULL);",
            *setup.lut_lines,
            "    if (m_tile <= 8) {",
            "        const int32_t r = ((wid >> 1) << 5) + lane, half = wid & 1;",
            "        float acc_d[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};",
            "        auto ld_dp4a = [&](int stg, int k_tile) {",
            f"            const int32_t k_off = k_tile * {ebk};",
            f"            u128_t* sA = smem + stg * {stage_v4}, *sB_raw = sA + {smem_a_v4};",
            *load_a_dp4a,
            *load_b_raw,
            "            cp_async_commit();",
            "        };",
            f"        for (int p_i = 0; p_i < {estg - 1}; ++p_i) if (p_i < n_kt) ld_dp4a(p_i, kt_start + p_i);",
            "        for (int step = 0; step < n_kt; ++step) {",
            wait_stmt,
            f"            __syncthreads(); const int pf = step + {estg - 1}; if (pf < n_kt) ld_dp4a(pf % {estg}, kt_start + pf);",
            f"            const u128_t* sA = smem + (step % {estg}) * {stage_v4}, *sB_raw = sA + {smem_a_v4};",
            *asc_decl,
            "            if (m_tile == 1) {",
            *dp4a_m1,
            "            } else {",
            *dp4a_m8,
            "            }",
            "        }",
            *dp4a_ep,
            "    }",
            *_emit_tc_gemm_acc_zero(tm, tn, is_i32=False),
            "    {",
            "        auto ld_imma = [&](int stg, int k_tile) {",
            f"            const int32_t k_off = k_tile * {ebk};",
            f"            u128_t* sA = smem + stg * {stage_v4}, *sB_raw = sA + {smem_a_v4};",
            *load_a_imma,
            *load_b_raw,
            "            cp_async_commit();",
            "        };",
            f"        for (int p_i = 0; p_i < {estg - 1}; ++p_i) if (p_i < n_kt) ld_imma(p_i, kt_start + p_i);",
            "        for (int step = 0; step < n_kt; ++step) {",
            wait_stmt,
            f"            __syncthreads(); const int pf = step + {estg - 1}; if (pf < n_kt) ld_imma(pf % {estg}, kt_start + pf);",
            f"            const u128_t* sA = smem + (step % {estg}) * {stage_v4}, *sB_raw = sA + {smem_a_v4};",
            *asc_decl,
            *imma_lines,
            "        }",
            "    }",
            *imma_ep,
        ]
        return _emit_tc_kernel(
            kname=kname,
            helpers=[TC_NVRTC_PRELUDE, swz_src, _S8_MMA_HELPER],
            params=params,
            body_stmts=body,
            program_kind="tc_sub4_i8_wire_gemm",
            monoid_kind=MonoidKind.SUM,
            tile_config=(
                ("bm", ebm), ("bn", ebn), ("bk", ebk), ("stages", estg),
                ("out_mode", out_mode), ("codec", weight_codec.label()),
                ("fwht64_act", eff_fwht64), ("sparse_k", sparse_k),
                ("copacked", bool(copacked)),
            ),
            epilogue_ops=(),
            threads=threads,
            smem_bytes=smem_bytes,
            features=[
                "mma:mma_s8_m16n8k32",
                "dp4a_decode_m8_fastpath",
                "reg_direct_sub4_no_sb",
                "act_mode=i8",
                f"out_mode={out_mode}",
                *setup.dec_feats,
                *(["fwht64_act_no_i2f"] if eff_fwht64 else []),
                *([f"sparse_outlier_k{sparse_k}_branchless"] if sparse_k > 0 else []),
                "s8_blk64_scaled_no_i2f",
                *(["dynamic_row_sr_i8_epilogue"] if out_mode == "i8" else []),
                f"tile={ebm}x{ebn}x{ebk}",
                f"stages={estg}",
                *setup.lut_feats,
            ],
            stage_role=StageRole.TC_GEMM,
            output_param_names=out_pnames,
            weight_param_names=w_pnames,
            launch_bounds=threads,
        )

    # Generic fallback for non-trit5/lut2b/lut3b/swar_tans CodecExprs (copacked=False only).
    arg_prefix = "w_bulk_" if sparse_k > 0 else "w_"
    sparse_params: list[tuple[str, str, str]] = (
        [
            ("const uint8_t* __restrict__ w_sp_idx", "w_sp_idx", "ptr"),
            ("const int8_t* __restrict__ w_sp_val", "w_sp_val", "ptr"),
        ]
        if sparse_k > 0 else []
    )
    extra_helpers: list[str] = []
    weight_micro = lower_codec_expr(bulk_codec, direction=Direction.DECODE, skip_fwht=True)
    if not _codec_micro_supports_i8(weight_micro):
        raise NotImplementedError(
            f"TODO: SM 120 emit_sm120_sub4_i8_gemm_cuda requires an I8-decodable CodecExpr, got {weight_codec!r}"
        )
    w_has_blk_sc = _codec_micro_has_blk_scale(weight_micro)
    w_blk_loader = _extract_i8_blk_scale_loader(weight_micro, arg_prefix, "num_k_blks") if w_has_blk_sc else None
    if w_has_blk_sc and w_blk_loader is None:
        raise NotImplementedError(
            f"TODO: SM 120 emit_sm120_sub4_i8_gemm_cuda unsupported block scale format in {weight_codec!r}"
        )
    rscale_sps = [sp for sp in weight_micro.inputs if not sp.is_scalar and sp.role == StreamRole.ROW_SCALE]
    gscale_sps = [sp for sp in weight_micro.inputs if not sp.is_scalar and sp.role == StreamRole.GLOBAL_SCALE]
    codec_row_scale_sym = f"{arg_prefix}{rscale_sps[0].name}" if rscale_sps else ""
    codec_gscale_sym = f"{arg_prefix}{gscale_sps[0].name}" if gscale_sps else ""

    raw_b_spec = sm120_raw_payload(weight_micro)
    stage_raw_b = raw_b_spec is not None and int(raw_b_spec.block_bytes) > 0
    raw_b_v4 = ((int(raw_b_spec.block_bytes) + 15) // 16) if (stage_raw_b and raw_b_spec is not None) else 0
    smem_braw_v4 = (ebn * raw_b_v4 * bk_sub) if stage_raw_b else 0

    lut_lines, ptr_ov, lut_smem, lut_feats = plan_sm120_cta_lut_preload(
        weight_micro, arg_prefix, smem_base_expr="s_lut_base", threads=threads, lut_budget_bytes=2048,
    )
    if stage_raw_b and raw_b_spec is not None:
        raw_off = f"(r * {bk_sub} + kb_s) * {raw_b_v4}" if bk_sub > 1 else f"r * {raw_b_v4}"
        ptr_ov = {
            **ptr_ov,
            raw_b_spec.name: f"reinterpret_cast<const {_RAW_CTY_MAP.get(raw_b_spec.dtype, 'uint8_t')}*>(sB_raw + {raw_off})",
        }
    k_blk_expr = "k_blk" if bk_sub > 1 else "k_tile"
    stream_paths: dict[str, str] = {}
    w_base_params, w_call = cuda_codec_params_and_call_args(
        weight_micro,
        arg_prefix,
        f"(int64_t)n_row * num_k_blks + {k_blk_expr}",
        k_blk_expr,
        row_idx_expr="n_row",
        ptr_overrides=ptr_ov,
        stream_paths=stream_paths,
    )
    w_params = [*w_base_params, *sparse_params]
    b_dec_args = ", ".join(w_call)
    w_dec_fn = sanitize_ident(f"{kname}_dec_w")
    extra_helpers.append(_emit_codec_cuda_for_codomain(weight_micro, w_dec_fn, codomain=ExecCodomain.I8))
    load_b_raw: list[str] = []
    if stage_raw_b and raw_b_spec is not None:
        load_b_raw = _emit_tc_raw_b_cp_async(
            smem_braw_v4=smem_braw_v4,
            raw_v4=raw_b_v4,
            threads=threads,
            raw_ptr=f"{arg_prefix}{raw_b_spec.name}",
            nkb_expr="num_k_blks",
            block_bytes=int(raw_b_spec.block_bytes),
            zfill_ptr="A",
            bk_sub=bk_sub,
        )
    unpack_b = _emit_tc_codec_b_unpack(
        bn=ebn,
        total_warps=total_warps,
        dec_fn=w_dec_fn,
        call_args=b_dec_args,
        row_v4=row_v4,
        swz_fn="sub4_swz",
        bk_sub=bk_sub,
        nkb_expr="num_k_blks",
        target_i8=True,
    )
    if sparse_k > 0:
        unpack_b.extend([
            "            __syncwarp();",
            f"            if (lane == 0) for (int r = wid; r < {ebn}; r += {total_warps}) {{",
            "                const int32_t n_row = bn0 + r;",
            "                if (n_row < N) {",
            f"                    #pragma unroll\n                    for (int kb_s = 0; kb_s < {bk_sub}; ++kb_s) {{",
            f"                        const int32_t k_blk = k_tile * {bk_sub} + kb_s;",
            "                        if (k_blk < num_k_blks) {",
            *_emit_sub4_sparse_overwrite_block(row_v4=row_v4, sparse_k=sparse_k, kb_s_expr="kb_s", indent="                            "),
            "                        }",
            "                    }",
            "                }",
            "            }",
        ])
    dec_feats = ["codec_i8_smem"]

    params = [
        ("const int8_t* __restrict__ A", "A", "ptr"),
        ("const float* __restrict__ A_row_scale", "A_row_scale", "ptr"),
        *w_params,
    ]
    w_pnames = tuple(pn for _, pn, ct in w_params if ct == "ptr")
    if out_mode == "i8":
        params.extend([
            ("int8_t* __restrict__ O_i8", "O_i8", "ptr"),
            ("float* __restrict__ O_row_scale", "O_row_scale", "ptr"),
            ("float* __restrict__ tmp_f32", "tmp_f32", "ptr"),
            ("uint32_t* __restrict__ tmp_amax_u32", "tmp_amax_u32", "ptr"),
            ("uint32_t* __restrict__ tmp_done", "tmp_done", "ptr"),
        ])
        out_pnames = ("O_i8", "O_row_scale")
    elif out_mode == "bf16":
        params.append(("uint16_t* __restrict__ O", "O", "ptr"))
        out_pnames = ("O",)
    else:
        params.append(("float* __restrict__ O", "O", "ptr"))
        out_pnames = ("O",)
    params.extend([
        ("float* __restrict__ tmp_split", "tmp_split", "ptr"),
        ("uint32_t* __restrict__ tmp_split_done", "tmp_split_done", "ptr"),
        ("int32_t M", "M", "i32"),
        ("int32_t N", "N", "i32"),
        ("int32_t K", "K", "i32"),
        ("int32_t split_k", "split_k", "i32"),
        *([("uint32_t prng_seed", "prng_seed", "u32")] if out_mode == "i8" else []),
    ])

    smem_b_stage_v4 = smem_braw_v4 if stage_raw_b else smem_b_v4
    smem_asc_v4 = ((ebm * bk_sub + 3) // 4) if eff_fwht64 else 0
    sa_sc_off_v4 = smem_a_v4 + smem_b_stage_v4
    stage_v4 = sa_sc_off_v4 + smem_asc_v4
    pipe_bytes = stage_v4 * 16 * estg
    scratch_bytes = (smem_b_v4 * 16) if stage_raw_b else 0
    lut_base_v4 = (pipe_bytes + scratch_bytes) // 16
    ep_smem_bytes = (((wn * ebm + 2 * ebm + 8) * 4 + 15) // 16) * 16
    smem_bytes = max(pipe_bytes + scratch_bytes + lut_smem, ep_smem_bytes)

    load_a = _emit_sub4_a_stage_lines(
        bm=ebm, row_v4=row_v4, bk_sub=bk_sub, threads=threads, total_warps=total_warps,
        fwht64_act=eff_fwht64, rad_mask=eff_rad_mask, sa_sc_off_v4=sa_sc_off_v4,
    )
    use_blk_scaled_mma = (w_blk_loader is not None) or eff_fwht64
    acc_is_i32 = not use_blk_scaled_mma
    if use_blk_scaled_mma:
        mma_prefix = [f"            const float* sA_blk_sc = reinterpret_cast<const float*>(sA + {sa_sc_off_v4});"] if eff_fwht64 else []
        mma_lines = [
            *mma_prefix,
            *_emit_s8_blk64_scaled_mma_lines(
                tm=tm, tn=tn, bk_sub=bk_sub, row_v4=row_v4, swz_fn="sub4_swz",
                blk_sc_loader=w_blk_loader, nkb_expr="num_k_blks", k_tile_expr="(kt0 + step)",
                a_blk_sc_sym="sA_blk_sc" if eff_fwht64 else "",
                indent="            ",
            ),
        ]
    else:
        mma_lines = _emit_mma_inner_loop(
            tm=tm, tn=tn, k_per_stage=k_per_stage, row_v4=row_v4, swz_fn="sub4_swz",
            mma_fn="mma_s8_m16n8k32", is_s8=True, indent="            ",
        )

    pipe_lines = _emit_stratum_pipeline(
        stages=estg,
        split_k=1,
        sk_tot_expr="",
        stg_v4=stage_v4,
        sa_v4=smem_a_v4,
        sb_v4=smem_b_stage_v4,
        bm=ebm,
        kps=k_per_stage,
        k_off_expr=f"k_tile * {ebk}",
        ld_body=[*load_a, *(load_b_raw if stage_raw_b else []), "            cp_async_commit();"],
        mma_lines=mma_lines,
        is_nvfp4_sf=False,
        use_raw_b=stage_raw_b,
        post_wait_unpack=unpack_b if stage_raw_b else None,
        post_mma_decode=unpack_b if not stage_raw_b else None,
        pre_computed_kt=True,
        post_sync=False,
    )

    ep_lines = _emit_wire_gemm_epilogue(
        bm=ebm, bn=ebn, tm=tm, tn=tn, wn=wn, threads=threads, groups=1,
        out_mode=out_mode, has_a_row_scale=True, acc_is_i32=acc_is_i32,
        extra_col_scale=codec_row_scale_sym, extra_gscale=codec_gscale_sym,
        split_k_capable=True, dyadic_scale=True,
    )
    smem_decls = [
        *([f"    u128_t* sB_scratch = smem + {pipe_bytes // 16};"] if stage_raw_b else []),
        *([f"    u128_t* s_lut_base = smem + {lut_base_v4};"] if lut_smem else []),
    ]
    body = [
        "    extern __shared__ u128_t smem[];",
        *smem_decls,
        "    const int32_t tid = static_cast<int32_t>(threadIdx.x), wid = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3;",
        "    (void)gid; (void)tid4;",
        f"    const int32_t wm_id = wid / {wn}, wn_id = wid % {wn};",
        f"    const int32_t bn0 = static_cast<int32_t>(blockIdx.x) * {ebn}, bm0 = static_cast<int32_t>(blockIdx.y) * {ebm}, g = 0; (void)g;",
        "    const int32_t eff_sk = (split_k > 1) ? split_k : 1;",
        "    const int32_t sp = static_cast<int32_t>(blockIdx.z);",
        "    if (bm0 >= M || bn0 >= N || sp >= eff_sk) return;",
        f"    const int32_t num_k_blks = (K + 63) / 64, total_kt = (K + {ebk - 1}) / {ebk};",
        "    const int32_t kt_per = (total_kt + eff_sk - 1) / eff_sk;",
        "    const int32_t kt_start = min(total_kt, sp * kt_per), kt_end = min(total_kt, kt_start + kt_per);",
        "    const bool fast_a = ((K & 15) == 0) && ((reinterpret_cast<uintptr_t>(A) & 15ULL) == 0ULL);",
        *lut_lines,
        *_emit_tc_gemm_acc_zero(tm, tn, is_i32=acc_is_i32),
        "    {",
        *pipe_lines,
        "    }",
        *ep_lines,
    ]
    return _emit_tc_kernel(
        kname=kname,
        helpers=[TC_NVRTC_PRELUDE, swz_src, _S8_MMA_HELPER, *extra_helpers],
        params=params,
        body_stmts=body,
        program_kind="tc_sub4_i8_wire_gemm",
        monoid_kind=MonoidKind.SUM,
        tile_config=(
            ("bm", ebm), ("bn", ebn), ("bk", ebk), ("stages", estg),
            ("out_mode", out_mode), ("codec", weight_codec.label()),
            ("fwht64_act", eff_fwht64), ("sparse_k", sparse_k),
            ("copacked", False),
        ),
        epilogue_ops=(),
        threads=threads,
        smem_bytes=smem_bytes,
        features=[
            "mma:mma_s8_m16n8k32",
            "act_mode=i8",
            f"out_mode={out_mode}",
            *dec_feats,
            *(["fwht64_act_no_i2f"] if eff_fwht64 else []),
            *([f"sparse_outlier_k{sparse_k}_overwrite"] if sparse_k > 0 else []),
            *(["s8_blk64_scaled_no_i2f"] if not acc_is_i32 else ["s8_i32_no_i2f"]),
            *(["dynamic_row_sr_i8_epilogue"] if out_mode == "i8" else []),
            f"tile={ebm}x{ebn}x{ebk}",
            f"stages={estg}",
            *lut_feats,
        ],
        stage_role=StageRole.TC_GEMM,
        output_param_names=out_pnames,
        weight_param_names=w_pnames,
        launch_bounds=threads,
    )


class Sm120WireGemmWorkspace:
    """Per-device reusable scratch arena for dynamic per-row ``out_mode='i8'`` and Split-K SM 120 TC GEMMs.

    ``tmp_amax_u32``, ``tmp_done``, and ``tmp_split_done`` are zero-initialized on allocation/growth
    and reset to zero by the last arriving CTA of each tile/row, so repeated GEMM launches incur
    zero host sync and zero memset (100% CUDA-Graph capturable).
    """

    def __init__(self, device: int | str | Any) -> None:
        import torch

        self.dev_idx = _require_sm120_torch_device(device)
        self.device = torch.device("cuda", self.dev_idx)
        self._tmp_f32: Any = None
        self._tmp_amax: Any = None
        self._tmp_done: Any = None
        self._tmp_split: Any = None
        self._tmp_split_done: Any = None

    def ensure(self, m: int, total_n: int, g_m: int) -> tuple[int, int, int]:
        import torch

        need_f32 = max(1, int(m) * int(total_n))
        need_amax = max(1, int(m))
        need_done = max(1, int(g_m))
        with torch.cuda.device(self.device):
            if self._tmp_f32 is None or int(self._tmp_f32.numel()) < need_f32:
                self._tmp_f32 = torch.empty((need_f32,), dtype=torch.float32, device=self.device)
            if self._tmp_amax is None or int(self._tmp_amax.numel()) < need_amax:
                self._tmp_amax = torch.zeros((need_amax,), dtype=torch.int32, device=self.device)
            if self._tmp_done is None or int(self._tmp_done.numel()) < need_done:
                self._tmp_done = torch.zeros((need_done,), dtype=torch.int32, device=self.device)
        return (
            int(self._tmp_f32.data_ptr()),
            int(self._tmp_amax.data_ptr()),
            int(self._tmp_done.data_ptr()),
        )

    def ensure_splitk(
        self,
        m: int,
        total_n: int,
        g_m: int,
        g_n: int,
        groups: int,
        split_k: int,
        *,
        need_wire: bool = True,
        split_planes: int | None = None,
        split_done_tiles: int | None = None,
    ) -> tuple[int, int, int, int, int]:
        import torch

        if need_wire:
            tmp_f32_p, tmp_amax_p, tmp_done_p = self.ensure(m, total_n, g_m)
        else:
            tmp_f32_p = tmp_amax_p = tmp_done_p = 0
        eff_planes = int(split_planes) if split_planes is not None else int(split_k)
        if eff_planes <= 1 and split_done_tiles is None:
            return tmp_f32_p, tmp_amax_p, tmp_done_p, 0, 0
        need_sp = max(1, eff_planes * max(1, int(m)) * max(1, int(total_n)))
        need_sd = (
            max(1, int(split_done_tiles))
            if split_done_tiles is not None
            else max(1, int(g_m) * max(1, int(groups)) * max(1, int(g_n)))
        )
        with torch.cuda.device(self.device):
            if self._tmp_split is None or int(self._tmp_split.numel()) < need_sp:
                self._tmp_split = torch.empty((need_sp,), dtype=torch.float32, device=self.device)
            if self._tmp_split_done is None or int(self._tmp_split_done.numel()) < need_sd:
                self._tmp_split_done = torch.zeros((need_sd,), dtype=torch.int32, device=self.device)
        return (
            tmp_f32_p,
            tmp_amax_p,
            tmp_done_p,
            int(self._tmp_split.data_ptr()),
            int(self._tmp_split_done.data_ptr()),
        )


_DEFAULT_WIRE_WORKSPACES: dict[int, Sm120WireGemmWorkspace] = {}


def _get_wire_workspace(device: Any, workspace: Sm120WireGemmWorkspace | None) -> Sm120WireGemmWorkspace:
    dev_idx = _require_sm120_torch_device(device)
    if workspace is not None:
        if workspace.dev_idx != dev_idx:
            raise ValueError(f"Workspace is on cuda:{workspace.dev_idx}, expected cuda:{dev_idx}")
        return workspace
    ws = _DEFAULT_WIRE_WORKSPACES.get(dev_idx)
    if ws is None:
        ws = Sm120WireGemmWorkspace(dev_idx)
        _DEFAULT_WIRE_WORKSPACES[dev_idx] = ws
    return ws


def _tile_dim_from_compiled(compiled: Sm120CompiledKernel, key: str, default: int) -> int:
    for k, v in compiled.source.tile_config:
        if k == key:
            return int(v)
    return int(default)


def audit_sm120_ptx_zero_dequant(
    compiled: Sm120CompiledKernel,
    *,
    allow_bf16_out: bool = False,
) -> dict[str, int]:
    """Audit compiled SM 120 PTX for zero integer<->float conversions and zero BF16 bounce on I8 wire."""
    ptx_text = compiled.ptx.decode("utf-8", errors="replace")
    code_lines = [ln for ln in ptx_text.splitlines() if not ln.lstrip().startswith("//")]
    ptx_code = "\n".join(code_lines)
    i2f_n = len(_PTX_I2F_RE.findall(ptx_code))
    f2i_n = len(_PTX_F2I_RE.findall(ptx_code))
    bf16_cvt_n = len(_PTX_BF16_CVT_RE.findall(ptx_code))
    src_body = compiled.source.cuda_source.split('extern "C" __global__', 1)[-1]
    f32_to_bf16_src_n = src_body.count("f32_to_bf16_rn(")
    mma_mxf_n = ptx_code.count("mma.sync.aligned.kind::mxf8f6f4")
    mma_s8_n = ptx_code.count("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32")
    stats = {
        "i2f_ptx": i2f_n,
        "f2i_ptx": f2i_n,
        "bf16_cvt_ptx": bf16_cvt_n,
        "f32_to_bf16_rn_src": f32_to_bf16_src_n,
        "mma_mxf8f6f4_ptx": mma_mxf_n,
        "mma_s8_ptx": mma_s8_n,
    }
    if i2f_n > 0 or f2i_n > 0:
        raise RuntimeError(
            f"SM 120 kernel {compiled.source.kernel_name!r} failed zero-I2F/F2I PTX audit: {stats}"
        )
    if (not allow_bf16_out) and (bf16_cvt_n > 0 or f32_to_bf16_src_n > 0):
        raise RuntimeError(
            f"SM 120 wire kernel {compiled.source.kernel_name!r} emitted prohibited BF16 conversion: {stats}"
        )
    return stats


def _run_wire_mxfp_gemm(
    compiled: Sm120CompiledKernel,
    *,
    w_is_fp4: bool,
    act_mode: str,
    out_mode: str,
    a: Any,
    w_data: Any,
    w_scale: Any,
    a_scale: Any = None,
    groups: int = 1,
    split_k: int | None = None,
    prng_seed: int = 0x12345678,
    workspace: Sm120WireGemmWorkspace | None = None,
    out: Any = None,
    out_scale: Any = None,
) -> Any:
    import torch

    dev_idx = _require_sm120_torch_device(a.device)
    dev = torch.device("cuda", dev_idx)
    eff_g = int(groups)
    a_c = a.contiguous()
    w_c = w_data.contiguous()
    ws_c = w_scale.contiguous()
    if w_c.element_size() != 1 or ws_c.element_size() != 1:
        raise ValueError(f"Expected 1-byte weight & scale elements, got {w_c.dtype} and {ws_c.dtype}")

    if w_c.ndim == 2:
        if int(w_c.size(0)) % eff_g != 0:
            raise ValueError(f"Weight rows {w_c.size(0)} not divisible by groups={eff_g}")
        n_g = int(w_c.size(0)) // eff_g
        k_g = int(w_c.size(1)) * (2 if w_is_fp4 else 1)
    elif w_c.ndim == 3:
        if int(w_c.size(0)) != eff_g:
            raise ValueError(f"Weight dim0={w_c.size(0)} != groups={eff_g}")
        n_g = int(w_c.size(1))
        k_g = int(w_c.size(2)) * (2 if w_is_fp4 else 1)
    else:
        raise ValueError(f"Expected 2D or 3D weight tensor, got shape {tuple(w_c.shape)}")

    if int(a_c.numel()) % (eff_g * k_g) != 0:
        raise ValueError(f"Activation shape {tuple(a_c.shape)} incompatible with groups={eff_g}, k_g={k_g}")
    m = int(a_c.numel()) // (eff_g * k_g)
    total_n = eff_g * n_g

    if act_mode == "i8":
        if a_c.dtype != torch.int8:
            raise ValueError(f"act_mode='i8' requires torch.int8 activation, got {a_c.dtype}")
        if a_scale is None:
            raise ValueError("act_mode='i8' requires a_scale (A_row_scale: [M] float32)")
        a_sc_c = a_scale.contiguous()
        if a_sc_c.dtype != torch.float32 or int(a_sc_c.numel()) < m:
            raise ValueError(f"Expected float32 a_scale of len >= {m}, got {a_sc_c.dtype} {tuple(a_sc_c.shape)}")
        act_ptrs = [int(a_c.data_ptr()), int(a_sc_c.data_ptr())]
    elif act_mode == "mxfp8_raw":
        if a_c.element_size() != 1:
            raise ValueError(f"act_mode='mxfp8_raw' requires 1-byte FP8 activation, got {a_c.dtype}")
        if a_scale is None:
            raise ValueError("act_mode='mxfp8_raw' requires a_scale (UE8M0 [M, G*K_g//32])")
        a_sc_c = a_scale.contiguous()
        if a_sc_c.element_size() != 1:
            raise ValueError(f"act_mode='mxfp8_raw' requires 1-byte UE8M0 a_scale, got {a_sc_c.dtype}")
        act_ptrs = [int(a_c.data_ptr()), int(a_sc_c.data_ptr())]
    elif act_mode == "bf16":
        if a_c.dtype != torch.bfloat16:
            raise ValueError(f"act_mode='bf16' requires torch.bfloat16 activation, got {a_c.dtype}")
        act_ptrs = [int(a_c.data_ptr())]
    else:
        raise ValueError(f"Unsupported act_mode={act_mode!r}")

    bm = _tile_dim_from_compiled(compiled, "bm", 32)
    bn = _tile_dim_from_compiled(compiled, "bn", 64)
    bk = _tile_dim_from_compiled(compiled, "bk", 64)
    g_n = (n_g + bn - 1) // bn
    g_m = (m + bm - 1) // bm
    has_sk_param = "split_k" in compiled.source.param_names
    eff_sk = (
        _choose_sm120_decode_split_k(m=m, n_g=n_g, k_g=k_g, groups=eff_g, bn=bn, bk=bk, split_k=split_k)
        if has_sk_param
        else 1
    )

    if out_mode == "i8":
        o_t = torch.empty((m, total_n), dtype=torch.int8, device=dev) if out is None else out
        os_t = torch.empty((m,), dtype=torch.float32, device=dev) if out_scale is None else out_scale
        if m == 0 or n_g == 0:
            return o_t, os_t
        ws = _get_wire_workspace(dev, workspace)
        tmp_f32_p, tmp_amax_p, tmp_done_p, tmp_sp_p, tmp_spd_p = ws.ensure_splitk(
            m, total_n, g_m, g_n, eff_g, eff_sk, need_wire=True,
        )
        args: list[Any] = [
            *act_ptrs,
            int(w_c.data_ptr()),
            int(ws_c.data_ptr()),
            int(o_t.data_ptr()),
            int(os_t.data_ptr()),
            tmp_f32_p,
            tmp_amax_p,
            tmp_done_p,
            *([tmp_sp_p, tmp_spd_p] if has_sk_param else []),
            m,
            n_g,
            k_g,
            *([eff_sk] if has_sk_param else []),
            int(prng_seed) & 0xFFFFFFFF,
        ]
        with torch.cuda.device(dev):
            compiled.launch((g_n, g_m, eff_g * eff_sk), args, stream=torch.cuda.current_stream(dev).cuda_stream)
        return o_t, os_t

    o_dtype = torch.bfloat16 if out_mode == "bf16" else torch.float32
    o_t = torch.empty((m, total_n), dtype=o_dtype, device=dev) if out is None else out
    if m == 0 or n_g == 0:
        return o_t
    if eff_sk > 1:
        ws = _get_wire_workspace(dev, workspace)
        _, _, _, tmp_sp_p, tmp_spd_p = ws.ensure_splitk(
            m, total_n, g_m, g_n, eff_g, eff_sk, need_wire=False,
        )
    else:
        tmp_sp_p = tmp_spd_p = 0
    args = [
        *act_ptrs,
        int(w_c.data_ptr()),
        int(ws_c.data_ptr()),
        int(o_t.data_ptr()),
        *([tmp_sp_p, tmp_spd_p] if has_sk_param else []),
        m,
        n_g,
        k_g,
        *([eff_sk] if has_sk_param else []),
    ]
    with torch.cuda.device(dev):
        compiled.launch((g_n, g_m, eff_g * eff_sk), args, stream=torch.cuda.current_stream(dev).cuda_stream)
    return o_t


def run_sm120_mxfp8_gemm(
    compiled: Sm120CompiledKernel,
    *,
    act_mode: str,
    out_mode: str,
    a: Any,
    w_fp8: Any,
    w_scale: Any,
    a_scale: Any = None,
    groups: int = 1,
    split_k: int | None = None,
    prng_seed: int = 0x12345678,
    workspace: Sm120WireGemmWorkspace | None = None,
    out: Any = None,
    out_scale: Any = None,
) -> Any:
    """Launch a compiled ``emit_sm120_mxfp8_gemm_cuda`` kernel on SM 120 (with auto Split-K on decode)."""
    return _run_wire_mxfp_gemm(
        compiled,
        w_is_fp4=False,
        act_mode=act_mode,
        out_mode=out_mode,
        a=a,
        w_data=w_fp8,
        w_scale=w_scale,
        a_scale=a_scale,
        groups=groups,
        split_k=split_k,
        prng_seed=prng_seed,
        workspace=workspace,
        out=out,
        out_scale=out_scale,
    )


def run_sm120_mxfp4_gemm(
    compiled: Sm120CompiledKernel,
    *,
    act_mode: str,
    out_mode: str,
    a: Any,
    w_fp4: Any,
    w_scale: Any,
    a_scale: Any = None,
    groups: int = 1,
    split_k: int | None = None,
    prng_seed: int = 0x12345678,
    workspace: Sm120WireGemmWorkspace | None = None,
    out: Any = None,
    out_scale: Any = None,
) -> Any:
    """Launch a compiled ``emit_sm120_mxfp4_gemm_cuda`` kernel on SM 120 (with auto Split-K on decode)."""
    return _run_wire_mxfp_gemm(
        compiled,
        w_is_fp4=True,
        act_mode=act_mode,
        out_mode=out_mode,
        a=a,
        w_data=w_fp4,
        w_scale=w_scale,
        a_scale=a_scale,
        groups=groups,
        split_k=split_k,
        prng_seed=prng_seed,
        workspace=workspace,
        out=out,
        out_scale=out_scale,
    )


def run_sm120_sub4_i8_gemm(
    compiled: Sm120CompiledKernel,
    *,
    out_mode: str,
    a_i8: Any,
    a_row_scale: Any,
    streams: Mapping[str, Any],
    n_dim: int,
    k_dim: int,
    split_k: int | None = None,
    prng_seed: int = 0x12345678,
    workspace: Sm120WireGemmWorkspace | None = None,
    out: Any = None,
    out_scale: Any = None,
) -> Any:
    """Launch a compiled ``emit_sm120_sub4_i8_gemm_cuda`` kernel on SM 120 (with auto Split-K on decode)."""
    import torch

    dev_idx = _require_sm120_torch_device(a_i8.device)
    dev = torch.device("cuda", dev_idx)
    a_c = a_i8.contiguous()
    sc_c = a_row_scale.contiguous()
    if a_c.dtype != torch.int8:
        raise ValueError(f"Expected int8 activation, got {a_c.dtype}")
    if sc_c.dtype != torch.float32:
        raise ValueError(f"Expected float32 a_row_scale, got {sc_c.dtype}")
    k_i, n_i = int(k_dim), int(n_dim)
    if "w_copack" in compiled.source.param_names and ((n_i % 64) != 0 or (k_i % 64) != 0):
        raise ValueError(f"copacked_64x64_v1 kernel requires N, K divisible by 64, got N={n_i}, K={k_i}")
    if int(a_c.numel()) % k_i != 0:
        raise ValueError(f"Activation numel {a_c.numel()} not divisible by k_dim={k_i}")
    m = int(a_c.numel()) // k_i
    bm = _tile_dim_from_compiled(compiled, "bm", 32)
    bn = _tile_dim_from_compiled(compiled, "bn", 64)
    bk = _tile_dim_from_compiled(compiled, "bk", 64)
    g_n = (n_i + bn - 1) // bn
    g_m = (m + bm - 1) // bm
    has_sk_param = "split_k" in compiled.source.param_names
    eff_sk = (
        _choose_sm120_decode_split_k(m=m, n_g=n_i, k_g=k_i, groups=1, bn=bn, bk=bk, split_k=split_k)
        if has_sk_param
        else 1
    )

    if out_mode == "i8":
        o_t = torch.empty((m, n_i), dtype=torch.int8, device=dev) if out is None else out
        os_t = torch.empty((m,), dtype=torch.float32, device=dev) if out_scale is None else out_scale
        if m == 0 or n_i == 0:
            return o_t, os_t
        ws = _get_wire_workspace(dev, workspace)
        tmp_f32_p, tmp_amax_p, tmp_done_p, tmp_sp_p, tmp_spd_p = ws.ensure_splitk(
            m, n_i, g_m, g_n, 1, eff_sk, need_wire=True,
        )
    else:
        o_dtype = torch.bfloat16 if out_mode == "bf16" else torch.float32
        o_t = torch.empty((m, n_i), dtype=o_dtype, device=dev) if out is None else out
        os_t = None
        if m == 0 or n_i == 0:
            return o_t
        if eff_sk > 1:
            ws = _get_wire_workspace(dev, workspace)
            tmp_f32_p, tmp_amax_p, tmp_done_p, tmp_sp_p, tmp_spd_p = ws.ensure_splitk(
                m, n_i, g_m, g_n, 1, eff_sk, need_wire=False,
            )
        else:
            tmp_f32_p = tmp_amax_p = tmp_done_p = tmp_sp_p = tmp_spd_p = 0

    args: list[Any] = []
    for pn in compiled.source.param_names:
        if pn == "A":
            args.append(int(a_c.data_ptr()))
        elif pn == "A_row_scale":
            args.append(int(sc_c.data_ptr()))
        elif pn.startswith("w_"):
            sk = pn[2:]
            if sk not in streams:
                raise KeyError(f"Missing sub4 weight stream {sk!r} for {compiled.source.kernel_name!r} (have {sorted(streams)})")
            args.append(int(streams[sk].data_ptr()))
        elif pn in ("O", "O_i8"):
            args.append(int(o_t.data_ptr()))
        elif pn == "O_row_scale":
            assert os_t is not None
            args.append(int(os_t.data_ptr()))
        elif pn == "tmp_f32":
            args.append(tmp_f32_p)
        elif pn == "tmp_amax_u32":
            args.append(tmp_amax_p)
        elif pn == "tmp_done":
            args.append(tmp_done_p)
        elif pn == "tmp_split":
            args.append(tmp_sp_p)
        elif pn == "tmp_split_done":
            args.append(tmp_spd_p)
        elif pn == "M":
            args.append(m)
        elif pn == "N":
            args.append(n_i)
        elif pn == "K":
            args.append(k_i)
        elif pn == "split_k":
            args.append(eff_sk)
        elif pn == "prng_seed":
            args.append(int(prng_seed) & 0xFFFFFFFF)
        else:
            raise RuntimeError(f"Unsupported parameter {pn!r} in {compiled.source.kernel_name!r}")

    with torch.cuda.device(dev):
        compiled.launch((g_n, g_m, eff_sk), args, stream=torch.cuda.current_stream(dev).cuda_stream)
    return (o_t, os_t) if out_mode == "i8" else o_t


def emit_sm120_i8_perchannel_gemm_cuda(
    out_mode: str = "i32",
    *,
    bm: int = 16,
    bn: int = 64,
    bk: int = 64,
    stages: int = 2,
    i32_frac_bits: int = 16,
    kernel_name: str | None = None,
) -> Sm120JitKernelSource:
    """Emit native SM 120 zero-I2F/zero-F2I per-channel INT8 ``mma_s8_m16n8k32`` GEMM (``lm_head``/``router``/``indexer``/``hc_fn``).

    Supports ``out_mode='i32'`` (scaled Q15.16 ``int32`` logits when scales provided, or raw ``int32`` IMMA
    accumulators when ``a_row_scale=None`` and ``w_col_scale=None``), ``out_mode='i8'`` (dyadic UE8M0 +
    vectorized 4xi8 zero-F2I SR), ``out_mode='f32'``, and ``out_mode='bf16'``, all with runtime Split-K decode.
    """
    if out_mode not in ("i32", "i8", "f32", "bf16"):
        raise NotImplementedError(
            f"TODO: SM 120 emit_sm120_i8_perchannel_gemm_cuda unsupported out_mode={out_mode!r}"
        )
    ebm, ebn, ebk, estg, wm, wn, tm, tn = _validate_wire_gemm_tile(bm, bn, bk, stages)
    threads = wm * wn * 32
    row_v4 = ebk // 16
    k_per_stage = ebk // 32
    smem_a_v4 = ebm * row_v4
    smem_b_v4 = ebn * row_v4
    stage_v4 = smem_a_v4 + smem_b_v4
    pipe_bytes = stage_v4 * 16 * estg
    ep_smem_bytes = (((wn * ebm + 2 * ebm + 8) * 4 + 15) // 16) * 16
    smem_bytes = max(pipe_bytes, ep_smem_bytes)

    swz_mask = row_v4 - 1
    swz_src = f"__device__ __forceinline__ int i8pc_swz(int r, int c16) {{ return c16 ^ (r & {swz_mask}); }}"
    kname = sanitize_ident(
        kernel_name or f"sm120_tc_i8pc_o{out_mode}_fb{int(i32_frac_bits)}_{ebm}x{ebn}x{ebk}s{estg}"
    )

    params: list[tuple[str, str, str]] = [
        ("const int8_t* __restrict__ A", "A", "ptr"),
        ("const float* __restrict__ A_row_scale", "A_row_scale", "ptr"),
        ("const int8_t* __restrict__ W", "W", "ptr"),
        ("const float* __restrict__ W_col_scale", "W_col_scale", "ptr"),
    ]
    if out_mode == "i8":
        params.extend([
            ("int8_t* __restrict__ O_i8", "O_i8", "ptr"),
            ("float* __restrict__ O_row_scale", "O_row_scale", "ptr"),
            ("float* __restrict__ tmp_f32", "tmp_f32", "ptr"),
            ("uint32_t* __restrict__ tmp_amax_u32", "tmp_amax_u32", "ptr"),
            ("uint32_t* __restrict__ tmp_done", "tmp_done", "ptr"),
        ])
        out_pnames: tuple[str, ...] = ("O_i8", "O_row_scale")
    elif out_mode == "i32":
        params.append(("int32_t* __restrict__ O", "O", "ptr"))
        out_pnames = ("O",)
    elif out_mode == "bf16":
        params.append(("uint16_t* __restrict__ O", "O", "ptr"))
        out_pnames = ("O",)
    else:
        params.append(("float* __restrict__ O", "O", "ptr"))
        out_pnames = ("O",)
    params.extend([
        ("float* __restrict__ tmp_split", "tmp_split", "ptr"),
        ("uint32_t* __restrict__ tmp_split_done", "tmp_split_done", "ptr"),
        ("int32_t M", "M", "i32"),
        ("int32_t N", "N", "i32"),
        ("int32_t K", "K", "i32"),
        ("int32_t split_k", "split_k", "i32"),
        *([("uint32_t prng_seed", "prng_seed", "u32")] if out_mode == "i8" else []),
    ])

    ld_a = _emit_tc_gemm_cp_async_stage(
        smem_ptr="sA", total_v4=smem_a_v4, row_v4=row_v4, threads=threads,
        row_base="bm0", row_lim="M", k_off_expr="k_off", k_lim_expr="K",
        epv=16, elem_bytes=1, g_ptr_expr="A + static_cast<int64_t>(gr) * K + gc",
        fast_flag="fast_a", swz_fn="i8pc_swz", indent="            ",
    )
    ld_b = _emit_tc_gemm_cp_async_stage(
        smem_ptr="sB", total_v4=smem_b_v4, row_v4=row_v4, threads=threads,
        row_base="bn0", row_lim="N", k_off_expr="k_off", k_lim_expr="K",
        epv=16, elem_bytes=1, g_ptr_expr="W + static_cast<int64_t>(gr) * K + gc",
        fast_flag="fast_w", swz_fn="i8pc_swz", indent="            ",
    )
    mma_lines = _emit_mma_inner_loop(
        tm=tm, tn=tn, k_per_stage=k_per_stage, row_v4=row_v4, swz_fn="i8pc_swz",
        mma_fn="mma_s8_m16n8k32", is_s8=True, indent="            ",
    )
    pipe_lines = _emit_stratum_pipeline(
        stages=estg, split_k=1, sk_tot_expr="", stg_v4=stage_v4, sa_v4=smem_a_v4, sb_v4=smem_b_v4,
        bm=ebm, kps=k_per_stage, k_off_expr=f"k_tile * {ebk}",
        ld_body=[*ld_a, *ld_b, "            cp_async_commit();"],
        mma_lines=mma_lines, is_nvfp4_sf=False, use_raw_b=False,
        pre_computed_kt=True, post_sync=False,
    )
    ep_lines = _emit_wire_gemm_epilogue(
        bm=ebm, bn=ebn, tm=tm, tn=tn, wn=wn, threads=threads, groups=1,
        out_mode=out_mode, has_a_row_scale=True, acc_is_i32=True,
        extra_col_scale="W_col_scale", split_k_capable=True, dyadic_scale=True,
        nullable_scales=(out_mode == "i32"), i32_frac_bits=int(i32_frac_bits),
    )
    body = [
        "    extern __shared__ u128_t smem[];",
        "    const int32_t tid = static_cast<int32_t>(threadIdx.x), wid = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3;",
        "    (void)gid; (void)tid4;",
        f"    const int32_t wm_id = wid / {wn}, wn_id = wid % {wn};",
        f"    const int32_t bn0 = static_cast<int32_t>(blockIdx.x) * {ebn}, bm0 = static_cast<int32_t>(blockIdx.y) * {ebm}, g = 0; (void)g;",
        "    const int32_t eff_sk = (split_k > 1) ? split_k : 1;",
        "    const int32_t sp = static_cast<int32_t>(blockIdx.z);",
        "    if (bm0 >= M || bn0 >= N || sp >= eff_sk) return;",
        f"    const int32_t total_kt = (K + {ebk - 1}) / {ebk};",
        "    const int32_t kt_per = (total_kt + eff_sk - 1) / eff_sk;",
        "    const int32_t kt_start = min(total_kt, sp * kt_per), kt_end = min(total_kt, kt_start + kt_per);",
        "    const bool fast_a = ((K & 15) == 0) && ((reinterpret_cast<uintptr_t>(A) & 15ULL) == 0ULL);",
        "    const bool fast_w = ((K & 15) == 0) && ((reinterpret_cast<uintptr_t>(W) & 15ULL) == 0ULL);",
        *_emit_tc_gemm_acc_zero(tm, tn, is_i32=True),
        "    {",
        *pipe_lines,
        "    }",
        *ep_lines,
    ]
    return _emit_tc_kernel(
        kname=kname,
        helpers=[TC_NVRTC_PRELUDE, swz_src, _S8_MMA_HELPER],
        params=params,
        body_stmts=body,
        program_kind="tc_i8_perchannel_gemm",
        monoid_kind=MonoidKind.SUM,
        tile_config=(
            ("bm", ebm), ("bn", ebn), ("bk", ebk), ("stages", estg),
            ("out_mode", out_mode), ("i32_frac_bits", int(i32_frac_bits)),
        ),
        epilogue_ops=(),
        threads=threads,
        smem_bytes=smem_bytes,
        features=[
            "mma:mma_s8_m16n8k32",
            "act_mode=i8",
            "weight_mode=i8_perchannel",
            f"out_mode={out_mode}",
            "split_k_decode",
            *(["dyadic_row_sr_i8_epilogue"] if out_mode == "i8" else []),
            *(["q15_16_i32_logit_epilogue"] if out_mode == "i32" else []),
            f"tile={ebm}x{ebn}x{ebk}",
            f"stages={estg}",
        ],
        stage_role=StageRole.TC_GEMM,
        output_param_names=out_pnames,
        weight_param_names=("W", "W_col_scale"),
        launch_bounds=threads,
    )


def run_sm120_i8_perchannel_gemm(
    compiled: Sm120CompiledKernel,
    *,
    out_mode: str,
    a_i8: Any,
    w_i8: Any,
    a_row_scale: Any = None,
    w_col_scale: Any = None,
    split_k: int | None = None,
    prng_seed: int = 0x12345678,
    workspace: Sm120WireGemmWorkspace | None = None,
    out: Any = None,
    out_scale: Any = None,
) -> Any:
    """Launch a compiled ``emit_sm120_i8_perchannel_gemm_cuda`` kernel on SM 120."""
    import torch

    if out_mode not in ("i32", "i8", "f32", "bf16"):
        raise NotImplementedError(f"TODO: SM 120 run_sm120_i8_perchannel_gemm unsupported out_mode={out_mode!r}")
    dev_idx = _require_sm120_torch_device(a_i8.device)
    dev = torch.device("cuda", dev_idx)
    a_c = a_i8.contiguous()
    w_c = w_i8.contiguous()
    if a_c.dtype != torch.int8 or w_c.dtype != torch.int8:
        raise ValueError(f"Expected int8 A and W, got {a_c.dtype} and {w_c.dtype}")
    if w_c.ndim != 2:
        raise ValueError(f"Expected 2D [N, K] W, got shape {tuple(w_c.shape)}")
    n_i, k_i = int(w_c.size(0)), int(w_c.size(1))
    if int(a_c.numel()) % k_i != 0:
        raise ValueError(f"Activation numel {a_c.numel()} not divisible by K={k_i}")
    m = int(a_c.numel()) // k_i

    if a_row_scale is None:
        if out_mode != "i32":
            raise ValueError(f"out_mode={out_mode!r} requires a_row_scale ([M] float32)")
        a_sc_p = 0
    else:
        asc_c = a_row_scale.contiguous()
        if asc_c.dtype != torch.float32 or int(asc_c.numel()) < m:
            raise ValueError(f"Expected float32 a_row_scale len >= {m}, got {asc_c.dtype} {tuple(asc_c.shape)}")
        a_sc_p = int(asc_c.data_ptr())

    if w_col_scale is None:
        if out_mode != "i32":
            raise ValueError(f"out_mode={out_mode!r} requires w_col_scale ([N] float32)")
        w_sc_p = 0
    else:
        wsc_c = w_col_scale.contiguous()
        if wsc_c.dtype != torch.float32 or int(wsc_c.numel()) < n_i:
            raise ValueError(f"Expected float32 w_col_scale len >= {n_i}, got {wsc_c.dtype} {tuple(wsc_c.shape)}")
        w_sc_p = int(wsc_c.data_ptr())

    bm = _tile_dim_from_compiled(compiled, "bm", 16)
    bn = _tile_dim_from_compiled(compiled, "bn", 64)
    bk = _tile_dim_from_compiled(compiled, "bk", 64)
    g_n = (n_i + bn - 1) // bn
    g_m = (m + bm - 1) // bm
    eff_sk = _choose_sm120_decode_split_k(m=m, n_g=n_i, k_g=k_i, groups=1, bn=bn, bk=bk, split_k=split_k)

    if out_mode == "i8":
        o_t = torch.empty((m, n_i), dtype=torch.int8, device=dev) if out is None else out
        os_t = torch.empty((m,), dtype=torch.float32, device=dev) if out_scale is None else out_scale
        if m == 0 or n_i == 0:
            return o_t, os_t
        ws = _get_wire_workspace(dev, workspace)
        tmp_f32_p, tmp_amax_p, tmp_done_p, tmp_sp_p, tmp_spd_p = ws.ensure_splitk(
            m, n_i, g_m, g_n, 1, eff_sk, need_wire=True,
        )
        args: list[Any] = [
            int(a_c.data_ptr()), a_sc_p, int(w_c.data_ptr()), w_sc_p,
            int(o_t.data_ptr()), int(os_t.data_ptr()),
            tmp_f32_p, tmp_amax_p, tmp_done_p, tmp_sp_p, tmp_spd_p,
            m, n_i, k_i, eff_sk, int(prng_seed) & 0xFFFFFFFF,
        ]
        with torch.cuda.device(dev):
            compiled.launch((g_n, g_m, eff_sk), args, stream=torch.cuda.current_stream(dev).cuda_stream)
        return o_t, os_t

    o_dtype = torch.int32 if out_mode == "i32" else (torch.bfloat16 if out_mode == "bf16" else torch.float32)
    o_t = torch.empty((m, n_i), dtype=o_dtype, device=dev) if out is None else out
    if m == 0 or n_i == 0:
        return o_t
    if eff_sk > 1:
        ws = _get_wire_workspace(dev, workspace)
        _, _, _, tmp_sp_p, tmp_spd_p = ws.ensure_splitk(
            m, n_i, g_m, g_n, 1, eff_sk, need_wire=False,
        )
    else:
        tmp_sp_p = tmp_spd_p = 0
    args = [
        int(a_c.data_ptr()), a_sc_p, int(w_c.data_ptr()), w_sc_p,
        int(o_t.data_ptr()), tmp_sp_p, tmp_spd_p,
        m, n_i, k_i, eff_sk,
    ]
    with torch.cuda.device(dev):
        compiled.launch((g_n, g_m, eff_sk), args, stream=torch.cuda.current_stream(dev).cuda_stream)
    return o_t


# ---- 5. Fused MoE w1+w3+SwiGLU & Zero-Sync Grouped Indirect MoE GEMMs (MXFP4 / MXFP8 / Sub-4) ----


@dataclass
class _Sub4ProjPlan:
    params: list[tuple[str, str, str]]
    slot_ptr_lines: list[str]
    helpers: list[str]
    lut_lines: list[str]
    lut_smem: int
    lut_feats: list[str]
    stage_raw_b: bool
    smem_braw_v4: int
    load_b_raw: list[str]
    unpack_b: list[str]
    w_blk_loader: Callable[[str, str], str] | None
    row_scale_sym: str
    gscale_sym: str
    dec_feats: list[str]


def _make_slot_stride_params(
    base_params: Sequence[tuple[str, str, str]],
) -> tuple[list[tuple[str, str, str]], list[str]]:
    """Convert raw pointer params into ``(<name>_base, <name>_stride)`` + per-slot pointer bindings."""
    out_params: list[tuple[str, str, str]] = []
    bind_lines: list[str] = []
    for decl, pname, cty in base_params:
        if cty != "ptr":
            out_params.append((decl, pname, cty))
            continue
        ptr_ty = decl.rsplit(pname, 1)[0].strip()
        # Strip __restrict__ from cast type if present.
        cast_ty = ptr_ty.replace("__restrict__", "").strip()
        out_params.append((f"{ptr_ty} {pname}_base", f"{pname}_base", "ptr"))
        out_params.append((f"int64_t {pname}_stride", f"{pname}_stride", "i64"))
        bind_lines.append(
            f"    {ptr_ty} {pname} = reinterpret_cast<{cast_ty}>("
            f"reinterpret_cast<const uint8_t*>({pname}_base) + static_cast<int64_t>(slot) * {pname}_stride);"
        )
    return out_params, bind_lines


def _plan_sub4_proj_decode(
    *,
    bulk_codec: CodecExpr,
    sparse_k: int,
    proj_prefix: str,
    sb_sym: str,
    sb_raw_sym: str,
    s_lut_base_expr: str,
    swz_fn: str,
    bn: int,
    row_v4: int,
    bk_sub: int,
    threads: int,
    total_warps: int,
    dec_fn_name: str,
    include_shared_helper: bool = True,
    slot_stride_mode: bool = False,
) -> _Sub4ProjPlan:
    arg_prefix = f"{proj_prefix}bulk_" if sparse_k > 0 else proj_prefix
    sp_idx_sym = f"{proj_prefix}sp_idx"
    sp_val_sym = f"{proj_prefix}sp_val"
    sparse_params: list[tuple[str, str, str]] = (
        [
            (f"const uint8_t* __restrict__ {sp_idx_sym}", sp_idx_sym, "ptr"),
            (f"const int8_t* __restrict__ {sp_val_sym}", sp_val_sym, "ptr"),
        ]
        if sparse_k > 0 else []
    )
    helpers: list[str] = []
    lut_lines: list[str] = []
    lut_smem = 0
    lut_feats: list[str] = []
    row_scale_sym = ""
    gscale_sym = ""
    w_blk_loader: Callable[[str, str], str] | None = None
    stage_raw_b = False
    smem_braw_v4 = 0
    load_b_raw: list[str] = []
    unpack_b: list[str] = []
    w_params: list[tuple[str, str, str]] = []
    dec_feats: list[str] = []

    if isinstance(bulk_codec, MixedRadixPack) and bulk_codec.storage_packing in ("trit5", "swar_tans"):
        raise NotImplementedError(
            f"TODO: SM 120 _plan_sub4_proj_decode requires bn=64 fast register-direct path for storage_packing={bulk_codec.storage_packing!r}"
        )
    else:
        weight_micro = lower_codec_expr(bulk_codec, direction=Direction.DECODE, skip_fwht=True)
        if not _codec_micro_supports_i8(weight_micro):
            raise NotImplementedError(
                f"TODO: SM 120 MoE Sub-4 kernel requires an I8-decodable CodecExpr, got {bulk_codec!r}"
            )
        w_has_blk_sc = _codec_micro_has_blk_scale(weight_micro)
        w_blk_loader = _extract_i8_blk_scale_loader(weight_micro, arg_prefix, "num_k_blks") if w_has_blk_sc else None
        if w_has_blk_sc and w_blk_loader is None:
            raise NotImplementedError(
                f"TODO: SM 120 MoE Sub-4 kernel unsupported block scale format in {bulk_codec!r}"
            )
        rscale_sps = [sp for sp in weight_micro.inputs if not sp.is_scalar and sp.role == StreamRole.ROW_SCALE]
        gscale_sps = [sp for sp in weight_micro.inputs if not sp.is_scalar and sp.role == StreamRole.GLOBAL_SCALE]
        row_scale_sym = f"{arg_prefix}{rscale_sps[0].name}" if rscale_sps else ""
        gscale_sym = f"{arg_prefix}{gscale_sps[0].name}" if gscale_sps else ""

        raw_b_spec = sm120_raw_payload(weight_micro)
        stage_raw_b = raw_b_spec is not None and int(raw_b_spec.block_bytes) > 0
        raw_b_v4 = ((int(raw_b_spec.block_bytes) + 15) // 16) if (stage_raw_b and raw_b_spec is not None) else 0
        smem_braw_v4 = (bn * raw_b_v4 * bk_sub) if stage_raw_b else 0

        lut_lines, ptr_ov, lut_smem, lut_feats = plan_sm120_cta_lut_preload(
            weight_micro, arg_prefix, smem_base_expr=s_lut_base_expr, threads=threads, lut_budget_bytes=2048,
        )
        if stage_raw_b and raw_b_spec is not None:
            raw_off = f"(r * {bk_sub} + kb_s) * {raw_b_v4}" if bk_sub > 1 else f"r * {raw_b_v4}"
            ptr_ov = {
                **ptr_ov,
                raw_b_spec.name: f"reinterpret_cast<const {_RAW_CTY_MAP.get(raw_b_spec.dtype, 'uint8_t')}*>({sb_raw_sym} + {raw_off})",
            }
        k_blk_expr = "k_blk" if bk_sub > 1 else "k_tile"
        w_base_params, w_call = cuda_codec_params_and_call_args(
            weight_micro,
            arg_prefix,
            f"(int64_t)n_row * num_k_blks + {k_blk_expr}",
            k_blk_expr,
            row_idx_expr="n_row",
            ptr_overrides=ptr_ov,
            stream_paths={},
        )
        w_params = [*w_base_params, *sparse_params]
        if include_shared_helper:
            helpers.append(_emit_codec_cuda_for_codomain(weight_micro, dec_fn_name, codomain=ExecCodomain.I8))
        if stage_raw_b and raw_b_spec is not None:
            load_b_raw = _emit_tc_raw_b_cp_async(
                smem_braw_v4=smem_braw_v4,
                raw_v4=raw_b_v4,
                threads=threads,
                raw_ptr=f"{arg_prefix}{raw_b_spec.name}",
                nkb_expr="num_k_blks",
                block_bytes=int(raw_b_spec.block_bytes),
                zfill_ptr="A",
                bk_sub=bk_sub,
                sb_raw_sym=sb_raw_sym,
            )
        unpack_b = _emit_tc_codec_b_unpack(
            bn=bn,
            total_warps=total_warps,
            dec_fn=dec_fn_name,
            call_args=", ".join(w_call),
            row_v4=row_v4,
            swz_fn=swz_fn,
            bk_sub=bk_sub,
            nkb_expr="num_k_blks",
            target_i8=True,
            sb_sym=sb_sym,
        )
        if sparse_k > 0:
            unpack_b.extend([
                "            __syncwarp();",
                f"            if (lane == 0) for (int r = wid; r < {bn}; r += {total_warps}) {{",
                "                const int32_t n_row = bn0 + r;",
                "                if (n_row < N) {",
                f"                    #pragma unroll\n                    for (int kb_s = 0; kb_s < {bk_sub}; ++kb_s) {{",
                f"                        const int32_t k_blk = k_tile * {bk_sub} + kb_s;",
                "                        if (k_blk < num_k_blks) {",
                *_emit_sub4_sparse_overwrite_block(
                    row_v4=row_v4, sparse_k=sparse_k, kb_s_expr="kb_s", indent="                            ",
                    sb_sym=sb_sym, sp_idx_sym=sp_idx_sym, sp_val_sym=sp_val_sym, swz_fn=swz_fn,
                ),
                "                        }",
                "                    }",
                "                }",
                "            }",
            ])
        dec_feats.append("codec_i8_smem")

    if slot_stride_mode:
        final_params, slot_ptr_lines = _make_slot_stride_params(w_params)
    else:
        final_params, slot_ptr_lines = w_params, []

    return _Sub4ProjPlan(
        params=final_params,
        slot_ptr_lines=slot_ptr_lines,
        helpers=helpers,
        lut_lines=lut_lines,
        lut_smem=lut_smem,
        lut_feats=lut_feats,
        stage_raw_b=stage_raw_b,
        smem_braw_v4=smem_braw_v4,
        load_b_raw=load_b_raw,
        unpack_b=unpack_b,
        w_blk_loader=w_blk_loader,
        row_scale_sym=row_scale_sym,
        gscale_sym=gscale_sym,
        dec_feats=dec_feats,
    )


def _emit_single_row_a_load(
    *,
    kind: str,
    row_v4_a: int,
    bk_sub: int,
    fwht64_act: bool,
    rad_mask: int,
    sa_sc_off_v4: int,
    a_row_expr: str,
    indent: str = "        ",
) -> list[str]:
    if kind in ("mxfp4", "mxfp8"):
        return [
            f"{indent}if (tid < {row_v4_a}) {{",
            f"{indent}    const int32_t gc = k_off + (tid << 4);",
            f"{indent}    uint32_t w0 = 0U, w1 = 0U, w2 = 0U, w3 = 0U;",
            f"{indent}    if (gc < K) {{",
            f"{indent}        const int8_t* src_p = A + static_cast<int64_t>({a_row_expr}) * K + gc;",
            f"{indent}        if (fast_a && gc + 15 < K) {{",
            f"{indent}            const uint4 v = *reinterpret_cast<const uint4*>(src_p);",
            f"{indent}            w0 = sm120_i8x4_to_e4m3x4_no_i2f(v.x); w1 = sm120_i8x4_to_e4m3x4_no_i2f(v.y);",
            f"{indent}            w2 = sm120_i8x4_to_e4m3x4_no_i2f(v.z); w3 = sm120_i8x4_to_e4m3x4_no_i2f(v.w);",
            f"{indent}        }} else {{",
            f"{indent}            uint8_t eb[16];",
            f"{indent}            #pragma unroll\n{indent}            for (int j = 0; j < 16; ++j) eb[j] = (gc + j < K) ? sm120_i8_to_e4m3_no_i2f(src_p[j]) : 0U;",
            f"{indent}            w0 = static_cast<uint32_t>(eb[0]) | (static_cast<uint32_t>(eb[1]) << 8U) | (static_cast<uint32_t>(eb[2]) << 16U) | (static_cast<uint32_t>(eb[3]) << 24U);",
            f"{indent}            w1 = static_cast<uint32_t>(eb[4]) | (static_cast<uint32_t>(eb[5]) << 8U) | (static_cast<uint32_t>(eb[6]) << 16U) | (static_cast<uint32_t>(eb[7]) << 24U);",
            f"{indent}            w2 = static_cast<uint32_t>(eb[8]) | (static_cast<uint32_t>(eb[9]) << 8U) | (static_cast<uint32_t>(eb[10]) << 16U) | (static_cast<uint32_t>(eb[11]) << 24U);",
            f"{indent}            w3 = static_cast<uint32_t>(eb[12]) | (static_cast<uint32_t>(eb[13]) << 8U) | (static_cast<uint32_t>(eb[14]) << 16U) | (static_cast<uint32_t>(eb[15]) << 24U);",
            f"{indent}        }}",
            f"{indent}    }}",
            f"{indent}    u128_t pk = {{w0, w1, w2, w3}}; sA[tid] = pk;",
            f"{indent}}}",
        ]
    if not fwht64_act:
        return [
            f"{indent}if (tid < {row_v4_a}) {{",
            f"{indent}    const int32_t gc = k_off + (tid << 4);",
            f"{indent}    const int8_t* src_p = A + static_cast<int64_t>({a_row_expr}) * K + gc;",
            f"{indent}    if (fast_a && gc + 15 < K) cp_async_16B(sA + tid, src_p);",
            f"{indent}    else if (gc < K) cp_async_16B_zfill_u32(cvta_shared_u32(sA + tid), src_p, min(16, K - gc));",
            f"{indent}    else cp_async_16B_zfill_u32(cvta_shared_u32(sA + tid), A, 0);",
            f"{indent}}}",
        ]
    return [
        f"{indent}if (wid < {bk_sub}) {{",
        f"{indent}    float* sA_blk_sc = reinterpret_cast<float*>(sA + {sa_sc_off_v4});",
        f"{indent}    const int32_t gc = k_off + wid * 64 + (lane << 1);",
        f"{indent}    const int64_t row_off = static_cast<int64_t>({a_row_expr}) * K;",
        f"{indent}    int8_t a0 = 0, a1 = 0;",
        f"{indent}    if (fast_a && gc + 1 < K) {{",
        f"{indent}        const uint16_t p16 = *reinterpret_cast<const uint16_t*>(A + row_off + gc);",
        f"{indent}        a0 = static_cast<int8_t>(p16 & 0xFFU); a1 = static_cast<int8_t>(p16 >> 8U);",
        f"{indent}    }} else {{",
        f"{indent}        if (gc < K) a0 = A[row_off + gc];",
        f"{indent}        if (gc + 1 < K) a1 = A[row_off + gc + 1];",
        f"{indent}    }}",
        f"{indent}    int8_t q0 = 0, q1 = 0; float blk_sc = 0.125f;",
        f"{indent}    sm120_fwht64_i8_pair_to_i8_blk_no_i2f(a0, a1, 0x{rad_mask:016X}ULL, static_cast<unsigned int>(lane), q0, q1, blk_sc);",
        f"{indent}    reinterpret_cast<uint16_t*>(sA + wid * 4 + (lane >> 3))[lane & 7] = static_cast<uint16_t>(static_cast<uint8_t>(q0)) | (static_cast<uint16_t>(static_cast<uint8_t>(q1)) << 8U);",
        f"{indent}    if (lane == 0) sA_blk_sc[wid] = blk_sc;",
        f"{indent}}}",
    ]


def emit_sm120_moe_fused_w13_swiglu_cuda(
    weight_kind: str = "mxfp4",
    *,
    weight_codec: CodecExpr | None = None,
    swiglu_limit: float = 10.0,
    fwht64_act: bool = False,
    fwht64_rad_mask: int | None = None,
    w_scale_row_block: int = 1,
    bm: int = 16,
    bn: int = 64,
    bk: int = 64,
    stages: int | None = None,
    copacked: bool = False,
    kernel_name: str | None = None,
) -> Sm120JitKernelSource:
    """Emit single-launch SM 120 fused ``w1 (gate) + w3 (up) + SwiGLU -> INT8 wire (mid_i8, mid_sc)``.

    Reads ``A_i8`` (and computes fused in-register ``FWHT64`` when enabled) ONCE, accumulates both
    ``w1`` and ``w3`` in registers, applies clamped ``SwiGLU`` (``silu(min(gate, limit)) * clamp(up, -limit, limit)``),
    and quantizes directly into ``(mid_i8, mid_sc)`` with dyadic UE8M0 scale + 4xi8 zero-F2I SR + Split-K.
    Supports ``weight_kind`` in ``('mxfp4', 'mxfp8', 'sub4')`` and ``copacked_64x64_v1`` sub-4 tiles.
    """
    wk = str(weight_kind).strip().lower()
    if wk not in ("mxfp4", "mxfp8", "sub4"):
        raise NotImplementedError(f"TODO: SM 120 emit_sm120_moe_fused_w13_swiglu_cuda unsupported weight_kind={weight_kind!r}")
    if wk == "sub4" and weight_codec is None:
        raise ValueError("weight_kind='sub4' requires an explicit weight_codec: CodecExpr")
    eff_stages_in = (3 if (wk == "sub4" and copacked) else 2) if stages is None else int(stages)
    ebm, ebn, ebk, estg, wm, wn, tm, tn = _validate_wire_gemm_tile(
        bm, bn, bk, eff_stages_in, require_even_tn=(wk == "mxfp8"),
    )
    if wk == "sub4" and copacked and ebn != 64:
        raise ValueError(f"copacked_64x64_v1 requires bn=64, got bn={ebn}")
    threads = wm * wn * 32
    total_warps = wm * wn
    k_per_stage = ebk // 32
    bk_sub = ebk // 64
    row_v4_a = ebk // 16
    lim_f = float(swiglu_limit)
    lim_lit = fmt_f32(lim_f)
    lim_tag = f"lim{int(round(lim_f * 100))}" if lim_f > 0.0 else "nolim"

    helpers: list[str] = [TC_NVRTC_PRELUDE]
    lut_lines: list[str] = []
    lut_smem = 0
    lut_feats: list[str] = []
    w_params: list[tuple[str, str, str]] = []
    extra_feats: list[str] = []
    acc_is_i32 = False
    c1_scale_sym = ""
    c3_scale_sym = ""
    g1_scale_sym = ""
    g3_scale_sym = ""
    codec_label = wk
    eff_fwht64 = False
    sparse_k = 0

    if wk in ("mxfp4", "mxfp8"):
        w_is_fp4 = wk == "mxfp4"
        eff_wsrb = int(w_scale_row_block)
        if eff_wsrb not in (1, 32, 64, 128):
            raise ValueError(f"w_scale_row_block must be one of (1, 32, 64, 128), got {eff_wsrb}")
        row_v4_b = (ebk // 32) if w_is_fp4 else (ebk // 16)
        smem_a_v4 = ebm * row_v4_a
        smem_b_v4 = ebn * row_v4_b
        sfb_v4 = (ebn * k_per_stage + 3) // 4
        stage_v4 = smem_a_v4 + 2 * smem_b_v4 + 2 * sfb_v4
        pipe_bytes = estg * stage_v4 * 16
        ep_smem_bytes = (((wn * ebm + 2 * ebm + 8) * 4 + 15) // 16) * 16
        smem_bytes = max(pipe_bytes, ep_smem_bytes)

        helpers.extend([
            f"__device__ __forceinline__ int f13_swz_a(int r, int c16) {{ return c16 ^ (r & {row_v4_a - 1}); }}",
            *(
                [f"__device__ __forceinline__ int f13_swz_b4(int r, int c16) {{ return c16 ^ (r & {row_v4_b - 1}); }}"]
                if w_is_fp4 else []
            ),
            _MXFP4_MMA_HELPER if w_is_fp4 else _MXFP8_MMA_HELPER,
        ])
        w_params = [
            ("const uint8_t* __restrict__ W1_data", "W1_data", "ptr"),
            ("const uint8_t* __restrict__ W1_scale", "W1_scale", "ptr"),
            ("const uint8_t* __restrict__ W3_data", "W3_data", "ptr"),
            ("const uint8_t* __restrict__ W3_scale", "W3_scale", "ptr"),
        ]
        sf_row_expr = "gr" if eff_wsrb == 1 else (f"(gr >> {eff_wsrb.bit_length() - 1})" if (eff_wsrb & (eff_wsrb - 1)) == 0 else f"(gr / {eff_wsrb})")
        ld_a = [
            f"            #pragma unroll\n            for (int idx = tid; idx < {smem_a_v4}; idx += {threads}) {{",
            f"                const int r = idx / {row_v4_a}, c16 = idx - r * {row_v4_a}, gr = bm0 + r, gc = k_off + (c16 << 4);",
            "                uint32_t w0 = 0U, w1 = 0U, w2 = 0U, w3 = 0U;",
            "                if (gr < M && gc < K) {",
            "                    const int8_t* src_p = A + static_cast<int64_t>(gr) * K + gc;",
            "                    if (fast_a && gc + 15 < K) {",
            "                        const uint4 v = *reinterpret_cast<const uint4*>(src_p);",
            "                        w0 = sm120_i8x4_to_e4m3x4_no_i2f(v.x); w1 = sm120_i8x4_to_e4m3x4_no_i2f(v.y);",
            "                        w2 = sm120_i8x4_to_e4m3x4_no_i2f(v.z); w3 = sm120_i8x4_to_e4m3x4_no_i2f(v.w);",
            "                    } else {",
            "                        uint8_t eb[16];",
            "                        #pragma unroll\n                        for (int j = 0; j < 16; ++j) eb[j] = (gc + j < K) ? sm120_i8_to_e4m3_no_i2f(src_p[j]) : 0U;",
            "                        w0 = static_cast<uint32_t>(eb[0]) | (static_cast<uint32_t>(eb[1]) << 8U) | (static_cast<uint32_t>(eb[2]) << 16U) | (static_cast<uint32_t>(eb[3]) << 24U);",
            "                        w1 = static_cast<uint32_t>(eb[4]) | (static_cast<uint32_t>(eb[5]) << 8U) | (static_cast<uint32_t>(eb[6]) << 16U) | (static_cast<uint32_t>(eb[7]) << 24U);",
            "                        w2 = static_cast<uint32_t>(eb[8]) | (static_cast<uint32_t>(eb[9]) << 8U) | (static_cast<uint32_t>(eb[10]) << 16U) | (static_cast<uint32_t>(eb[11]) << 24U);",
            "                        w3 = static_cast<uint32_t>(eb[12]) | (static_cast<uint32_t>(eb[13]) << 8U) | (static_cast<uint32_t>(eb[14]) << 16U) | (static_cast<uint32_t>(eb[15]) << 24U);",
            "                    }",
            "                }",
            "                u128_t pk = {w0, w1, w2, w3};",
            f"                *(sA + r * {row_v4_a} + f13_swz_a(r, c16)) = pk;",
            "            }",
        ]
        def _ld_b_pair(w_ptr: str, s_ptr: str, sb_dst: str, sfb_dst: str, fast_flag: str) -> list[str]:
            if w_is_fp4:
                ld_d = [
                    f"            #pragma unroll\n            for (int idx = tid; idx < {smem_b_v4}; idx += {threads}) {{",
                    f"                const int r = idx / {row_v4_b}, c16 = idx - r * {row_v4_b}, gr = bn0 + r, gc_b = (k_off >> 1) + (c16 << 4);",
                    f"                u128_t* dst_p = {sb_dst} + r * {row_v4_b} + f13_swz_b4(r, c16);",
                    f"                const uint8_t* src_p = {w_ptr} + static_cast<int64_t>(gr) * k_half + gc_b;",
                    f"                if ({fast_flag} && gr < N && gc_b + 15 < k_half) cp_async_16B(dst_p, src_p);",
                    f"                else if (gr < N && gc_b < k_half) cp_async_16B_zfill_u32(cvta_shared_u32(dst_p), src_p, min(16, k_half - gc_b));",
                    f"                else cp_async_16B_zfill_u32(cvta_shared_u32(dst_p), {w_ptr}, 0);",
                    "            }",
                ]
            else:
                ld_d = [
                    f"            #pragma unroll\n            for (int idx = tid; idx < {smem_b_v4}; idx += {threads}) {{",
                    f"                const int r = idx / {row_v4_b}, c16 = idx - r * {row_v4_b}, gr = bn0 + r, gc = k_off + (c16 << 4);",
                    f"                u128_t* dst_p = {sb_dst} + r * {row_v4_b} + f13_swz_a(r, c16);",
                    f"                const uint8_t* src_p = {w_ptr} + static_cast<int64_t>(gr) * K + gc;",
                    f"                if ({fast_flag} && gr < N && gc + 15 < K) cp_async_16B(dst_p, src_p);",
                    f"                else if (gr < N && gc < K) cp_async_16B_zfill_u32(cvta_shared_u32(dst_p), src_p, min(16, K - gc));",
                    f"                else cp_async_16B_zfill_u32(cvta_shared_u32(dst_p), {w_ptr}, 0);",
                    "            }",
                ]
            return [
                *ld_d,
                f"            for (int r = tid; r < {ebn}; r += {threads}) {{",
                "                const int gr = bn0 + r, sc0 = k_off >> 5;",
                f"                const int sf_r = {sf_row_expr};",
                f"                const uint8_t* sp_p = {s_ptr} + static_cast<int64_t>(sf_r) * sf_cols + sc0;",
                f"                #pragma unroll\n                for (int ks = 0; ks < {k_per_stage}; ++ks) {sfb_dst}[r * {k_per_stage} + ks] = (gr < N && sc0 + ks < sf_cols) ? static_cast<uint32_t>(sp_p[ks]) : 127U;",
                "            }",
            ]
        mma_lines = [
            f"            #pragma unroll\n            for (int kk = 0; kk < {k_per_stage}; ++kk) {{",
            f"                uint32_t ra[{tm}][4];",
            f"                #pragma unroll\n                for (int mi = 0; mi < {tm}; ++mi) {{",
            f"                    const int ar = wm_id * {tm * 16} + mi * 16 + (lane & 15), ac16 = kk * 2 + ((lane >> 4) & 1);",
            f"                    ldmatrix_x4(ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], sA + ar * {row_v4_a} + f13_swz_a(ar, ac16));",
            "                }",
        ]
        if w_is_fp4:
            for sb_s, sfb_s, acc_s in (("sB1", "sSFB1", "acc_g"), ("sB3", "sSFB3", "acc_u")):
                mma_lines.extend([
                    f"                #pragma unroll\n                for (int ni = 0; ni < {tn}; ++ni) {{",
                    f"                    const int br = wn_id * {tn * 8} + ni * 8 + gid;",
                    f"                    const uint16_t* bp = reinterpret_cast<const uint16_t*>({sb_s} + br * {row_v4_b} + f13_swz_b4(br, kk));",
                    "                    const uint32_t b0 = sm120_e2m1x4_packed16_to_mxf8f6f4_b32(bp[tid4]);",
                    "                    const uint32_t b1 = sm120_e2m1x4_packed16_to_mxf8f6f4_b32(bp[4 + tid4]);",
                    f"                    const uint32_t sfb = {sfb_s}[br * {k_per_stage} + kk];",
                    f"                    #pragma unroll\n                    for (int mi = 0; mi < {tm}; ++mi) mma_mxf4_e4m3_e2m1_m16n8k32({acc_s}[mi][ni][0], {acc_s}[mi][ni][1], {acc_s}[mi][ni][2], {acc_s}[mi][ni][3], ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], b0, b1, 127U, sfb);",
                    "                }",
                ])
        else:
            for sb_s, sfb_s, acc_s in (("sB1", "sSFB1", "acc_g"), ("sB3", "sSFB3", "acc_u")):
                mma_lines.extend([
                    f"                #pragma unroll\n                for (int np = 0; np < {tn // 2}; ++np) {{",
                    f"                    const int br = wn_id * {tn * 8} + np * 16 + ((lane & 7) | ((lane & 16) >> 1)), bc16 = kk * 2 + ((lane >> 3) & 1);",
                    f"                    uint32_t b0, b1, b2, b3; ldmatrix_x4(b0, b1, b2, b3, {sb_s} + br * {row_v4_b} + f13_swz_a(br, bc16));",
                    f"                    const uint32_t sfb0 = {sfb_s}[(wn_id * {tn * 8} + np * 16 + gid) * {k_per_stage} + kk];",
                    f"                    const uint32_t sfb1 = {sfb_s}[(wn_id * {tn * 8} + np * 16 + 8 + gid) * {k_per_stage} + kk];",
                    f"                    #pragma unroll\n                    for (int mi = 0; mi < {tm}; ++mi) {{",
                    f"                        mma_mxf8_e4m3_m16n8k32({acc_s}[mi][np * 2][0], {acc_s}[mi][np * 2][1], {acc_s}[mi][np * 2][2], {acc_s}[mi][np * 2][3], ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], b0, b1, 127U, sfb0);",
                    f"                        mma_mxf8_e4m3_m16n8k32({acc_s}[mi][np * 2 + 1][0], {acc_s}[mi][np * 2 + 1][1], {acc_s}[mi][np * 2 + 1][2], {acc_s}[mi][np * 2 + 1][3], ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], b2, b3, 127U, sfb1);",
                    "                    }",
                    "                }",
                ])
        mma_lines.append("            }")
        wait_stmt = "        cp_async_wait<0>();" if estg == 2 else f"        if (step + {estg - 1} < n_kt) {{ cp_async_wait<{estg - 2}>(); }} else {{ cp_async_wait<0>(); }}"
        kloop_setup = [
            f"    const int32_t sf_cols = (K + 31) >> 5, n_sf_rows = (N + {eff_wsrb - 1}) / {eff_wsrb}; (void)n_sf_rows;",
            "    const bool fast_a = ((K & 15) == 0) && ((reinterpret_cast<uintptr_t>(A) & 15ULL) == 0ULL);",
            *(
                [
                    "    const int32_t k_half = K >> 1;",
                    "    const bool fast_b1 = ((k_half & 15) == 0) && ((reinterpret_cast<uintptr_t>(W1_data) & 15ULL) == 0ULL);",
                    "    const bool fast_b3 = ((k_half & 15) == 0) && ((reinterpret_cast<uintptr_t>(W3_data) & 15ULL) == 0ULL);",
                ]
                if w_is_fp4 else
                [
                    "    const bool fast_b1 = ((K & 15) == 0) && ((reinterpret_cast<uintptr_t>(W1_data) & 15ULL) == 0ULL);",
                    "    const bool fast_b3 = ((K & 15) == 0) && ((reinterpret_cast<uintptr_t>(W3_data) & 15ULL) == 0ULL);",
                ]
            ),
        ]
        kloop_body = [
            "    auto ld_stg = [&](int stg, int k_tile) {",
            f"        const int32_t k_off = k_tile * {ebk};",
            f"        u128_t* sA = smem + stg * {stage_v4}, *sB1 = sA + {smem_a_v4}, *sB3 = sB1 + {smem_b_v4};",
            f"        uint32_t* sSFB1 = reinterpret_cast<uint32_t*>(sB3 + {smem_b_v4}), *sSFB3 = sSFB1 + {sfb_v4 * 4};",
            *ld_a,
            *_ld_b_pair("W1_data", "W1_scale", "sB1", "sSFB1", "fast_b1"),
            *_ld_b_pair("W3_data", "W3_scale", "sB3", "sSFB3", "fast_b3"),
            "        cp_async_commit();",
            "    };",
            f"    for (int p_i = 0; p_i < {estg - 1}; ++p_i) if (p_i < n_kt) ld_stg(p_i, kt_start + p_i);",
            "    for (int step = 0; step < n_kt; ++step) {",
            wait_stmt,
            f"        __syncthreads(); const int pf = step + {estg - 1}; if (pf < n_kt) ld_stg(pf % {estg}, kt_start + pf);",
            f"        const u128_t* sA = smem + (step % {estg}) * {stage_v4}, *sB1 = sA + {smem_a_v4}, *sB3 = sB1 + {smem_b_v4};",
            f"        const uint32_t* sSFB1 = reinterpret_cast<const uint32_t*>(sB3 + {smem_b_v4}), *sSFB3 = sSFB1 + {sfb_v4 * 4};",
            *mma_lines,
            "    }",
        ]
        smem_decls: list[str] = []
        extra_feats.append("mma:mma_mxf4_e4m3_e2m1_m16n8k32" if w_is_fp4 else "mma:mma_mxf8_e4m3_m16n8k32")
    else:
        assert weight_codec is not None
        bulk_codec, eff_fwht64, eff_rad_mask, sparse_k = _peel_sub4_wire_codec(
            weight_codec, fwht64_act=fwht64_act, fwht64_rad_mask=fwht64_rad_mask,
        )
        fast_spec = (
            _try_describe_fast_sub4(
                weight_codec, fwht64_act=fwht64_act, fwht64_rad_mask=fwht64_rad_mask, copacked=copacked,
            )
            if ebn == 64 else None
        )
        if copacked and fast_spec is None:
            raise NotImplementedError(
                f"TODO: SM 120 emit_sm120_moe_fused_w13_swiglu_cuda copacked=True requires trit5/lut2b/lut3b/swar_tans, got {weight_codec!r}"
            )
        cop_tag = "_copack" if copacked else ""
        codec_label = f"sub4_{weight_codec.label()}" + ("_fwht64" if eff_fwht64 else "") + cop_tag
        row_v4 = ebk // 16
        smem_a_v4 = ebm * row_v4
        smem_b_v4 = ebn * row_v4
        if fast_spec is not None:
            s1 = _setup_fast_sub4_proj(
                fast_spec, proj_prefix="w1_", copacked=copacked, s_lut_base_expr="s_lut_base1",
                threads=threads, slot_stride_mode=False, init_shared_t5_lut=True,
            )
            s3 = _setup_fast_sub4_proj(
                fast_spec, proj_prefix="w3_", copacked=copacked, s_lut_base_expr="s_lut_base3",
                threads=threads, slot_stride_mode=False, init_shared_t5_lut=False,
            )
            swz_src = f"__device__ __forceinline__ int sub4_swz(int r, int c16) {{ return c16 ^ (r & {row_v4 - 1}); }}"
            helpers.extend([swz_src, _S8_MMA_HELPER])
            w_params = [*s1.params, *s3.params]
            c1_scale_sym, c3_scale_sym = s1.row_scale_sym, s3.row_scale_sym
            smem_b_each_v4 = fast_spec.tile_v4 * bk_sub
            smem_asc_v4 = ((ebm * bk_sub + 3) // 4) if eff_fwht64 else 0
            sa_sc_off_v4 = smem_a_v4 + 2 * smem_b_each_v4
            stage_v4 = sa_sc_off_v4 + smem_asc_v4
            pipe_bytes = stage_v4 * 16 * estg
            lut1_off_v4 = pipe_bytes // 16
            lut3_off_v4 = lut1_off_v4 + (s1.lut_smem // 16)
            lut_smem = s1.lut_smem + s3.lut_smem
            ep_smem_bytes = max(4096, (((wn * ebm + 2 * ebm + 8) * 4 + 15) // 16) * 16)
            smem_bytes = max(pipe_bytes + lut_smem, ep_smem_bytes)
            wait_stmt = (
                "            cp_async_wait<0>();"
                if estg == 2 else
                f"            if (step + {estg - 1} < n_kt) {{ cp_async_wait<{estg - 2}>(); }} else {{ cp_async_wait<0>(); }}"
            )
            load_a_dp4a = _emit_sub4_a_stage_lines(
                bm=ebm, row_v4=row_v4, bk_sub=bk_sub, threads=threads, total_warps=total_warps,
                fwht64_act=eff_fwht64, rad_mask=eff_rad_mask, sa_sc_off_v4=sa_sc_off_v4, flat_dp4a=True,
            )
            load_a_imma = _emit_sub4_a_stage_lines(
                bm=ebm, row_v4=row_v4, bk_sub=bk_sub, threads=threads, total_warps=total_warps,
                fwht64_act=eff_fwht64, rad_mask=eff_rad_mask, sa_sc_off_v4=sa_sc_off_v4, flat_dp4a=False,
            )
            load_b1 = _emit_fast_sub4_load_raw_tile(
                fast_spec, proj_prefix="w1_", copacked=copacked, s_raw_sym="sB1_raw",
                bk_sub=bk_sub, threads=threads, indent="            ",
            )
            load_b3 = _emit_fast_sub4_load_raw_tile(
                fast_spec, proj_prefix="w3_", copacked=copacked, s_raw_sym="sB3_raw",
                bk_sub=bk_sub, threads=threads, indent="            ",
            )
            s_asc_sym = "sA_blk_sc" if eff_fwht64 else ""
            asc_decl = [f"            const float* sA_blk_sc = reinterpret_cast<const float*>(sA + {sa_sc_off_v4});"] if eff_fwht64 else []
            dp4a_g_m1 = _emit_fast_sub4_dp4a_proj(
                fast_spec, s_raw_sym="sB1_raw", s_a_sym="sA", s_asc_sym=s_asc_sym,
                acc_expr="acc_gd[0]", lut_syms=s1.lut_syms, bk_sub=bk_sub, m_mode="single", indent="                ",
            )
            dp4a_u_m1 = _emit_fast_sub4_dp4a_proj(
                fast_spec, s_raw_sym="sB3_raw", s_a_sym="sA", s_asc_sym=s_asc_sym,
                acc_expr="acc_ud[0]", lut_syms=s3.lut_syms, bk_sub=bk_sub, m_mode="single", indent="                ",
            )
            dp4a_g_m8 = _emit_fast_sub4_dp4a_proj(
                fast_spec, s_raw_sym="sB1_raw", s_a_sym="sA", s_asc_sym=s_asc_sym,
                acc_expr="acc_gd", lut_syms=s1.lut_syms, bk_sub=bk_sub, m_mode="multi8", indent="                ",
            )
            dp4a_u_m8 = _emit_fast_sub4_dp4a_proj(
                fast_spec, s_raw_sym="sB3_raw", s_a_sym="sA", s_asc_sym=s_asc_sym,
                acc_expr="acc_ud", lut_syms=s3.lut_syms, bk_sub=bk_sub, m_mode="multi8", indent="                ",
            )
            imma_g = _emit_fast_sub4_imma_proj(
                fast_spec, tm=tm, tn=tn, bk_sub=bk_sub, row_v4=row_v4, swz_fn="sub4_swz",
                s_raw_sym="sB1_raw", s_a_sym="sA", s_asc_sym=s_asc_sym,
                acc_sym="acc_g", lut_syms=s1.lut_syms, indent="            ",
            )
            imma_u = _emit_fast_sub4_imma_proj(
                fast_spec, tm=tm, tn=tn, bk_sub=bk_sub, row_v4=row_v4, swz_fn="sub4_swz",
                s_raw_sym="sB3_raw", s_a_sym="sA", s_asc_sym=s_asc_sym,
                acc_sym="acc_u", lut_syms=s3.lut_syms, indent="            ",
            )
            c1_m_f = (lambda c: f" * {c1_scale_sym}[{c}]" if c1_scale_sym else "")
            c3_m_f = (lambda c: f" * {c3_scale_sym}[{c}]" if c3_scale_sym else "")
            dp4a_w13_ep = [
                "        cp_async_wait<0>();",
                "        __syncthreads();",
                "        float* sRedG = reinterpret_cast<float*>(smem);",
                "        float* sRedU = sRedG + 512;",
                "        if (half == 1) {",
                "            #pragma unroll",
                "            for (int _mi = 0; _mi < 8; ++_mi) if (_mi < m_tile) { sRedG[_mi * 64 + r] = acc_gd[_mi]; sRedU[_mi * 64 + r] = acc_ud[_mi]; }",
                "        }",
                "        __syncthreads();",
                "        if (half == 0) {",
                "            #pragma unroll",
                "            for (int _mi = 0; _mi < 8; ++_mi) if (_mi < m_tile) { acc_gd[_mi] += sRedG[_mi * 64 + r]; acc_ud[_mi] += sRedU[_mi * 64 + r]; }",
                "        }",
                "        __syncthreads();",
                "        float* sWarpAmax = reinterpret_cast<float*>(smem);",
                "        uint32_t* sRowAmaxU32 = reinterpret_cast<uint32_t*>(sWarpAmax + 16);",
                "        uint32_t* sRowAmaxOut = sRowAmaxU32 + 8;",
                "        uint32_t* sIsLast = sRowAmaxOut + 8;",
                "        const int32_t col = bn0 + r;",
                f"        constexpr float kSwigluLimitD = {lim_lit};",
                "        if (eff_sk <= 1) {",
                "            #pragma unroll",
                "            for (int _mi = 0; _mi < 8; ++_mi) if (_mi < m_tile) {",
                "                const int32_t _rr = bm0 + _mi;",
                "                float _v = 0.0f;",
                f"                if (half == 0 && col < N) {{ const float _sa = A_row_scale[_rr]; _v = sm120_f32_swiglu_clamped(acc_gd[_mi] * _sa{c1_m_f('col')}, acc_ud[_mi] * _sa{c3_m_f('col')}, kSwigluLimitD); tmp_f32[static_cast<int64_t>(_rr) * N + col] = _v; }}",
                "                float _wm = sm120_warp_reduce_max(fabsf(_v));",
                "                if (half == 0 && lane == 0) sWarpAmax[_mi * 2 + (wid >> 1)] = _wm;",
                "            }",
                "            __syncthreads();",
                "            if (tid < m_tile) {",
                "                const float _rm = fmaxf(sWarpAmax[tid * 2], sWarpAmax[tid * 2 + 1]);",
                "                if (_rm > 0.0f) atomicMax(&tmp_amax_u32[bm0 + tid], __float_as_uint(_rm));",
                "            }",
                "        } else {",
                "            const int64_t plane = static_cast<int64_t>(M) * N;",
                "            const int64_t sp_g = static_cast<int64_t>(sp * 2) * plane, sp_u = sp_g + plane;",
                "            if (half == 0 && col < N) {",
                "                #pragma unroll",
                "                for (int _mi = 0; _mi < 8; ++_mi) if (_mi < m_tile) { const int64_t _o = static_cast<int64_t>(bm0 + _mi) * N + col; tmp_split[sp_g + _o] = acc_gd[_mi]; tmp_split[sp_u + _o] = acc_ud[_mi]; }",
                "            }",
                "            __syncthreads();",
                f"            const int32_t g_n_ctas = (N + {ebn - 1}) / {ebn};",
                "            const int32_t tile_id = static_cast<int32_t>(blockIdx.y) * g_n_ctas + static_cast<int32_t>(blockIdx.x);",
                "            if (tid == 0) { const uint32_t prev_sp = sm120_atom_add_acq_rel_gpu_u32(&tmp_split_done[tile_id], 1U); sIsLast[1] = (prev_sp + 1U == static_cast<uint32_t>(eff_sk)) ? 1U : 0U; }",
                "            __syncthreads();",
                "            if (sIsLast[1] == 0U) return;",
                "            if (tid == 0) tmp_split_done[tile_id] = 0U;",
                "            if (tid < 8) sRowAmaxU32[tid] = 0U;",
                "            __syncthreads();",
                f"            const int32_t tile_cols = min({ebn}, N - bn0), tile_elems = m_tile * tile_cols;",
                f"            for (int32_t idx = tid; idx < tile_elems; idx += {threads}) {{",
                "                const int32_t r_loc = idx / tile_cols, c_loc = idx - r_loc * tile_cols;",
                "                const int32_t _rr = bm0 + r_loc, _cc = bn0 + c_loc;",
                "                const int64_t _o = static_cast<int64_t>(_rr) * N + _cc;",
                "                float _sg = 0.0f, _su = 0.0f;",
                "                for (int32_t sp_i = 0; sp_i < eff_sk; ++sp_i) { const int64_t _b = static_cast<int64_t>(sp_i * 2) * plane + _o; _sg += tmp_split[_b]; _su += tmp_split[_b + plane]; }",
                f"                const float _sa = A_row_scale[_rr]; const float _v = sm120_f32_swiglu_clamped(_sg * _sa{c1_m_f('_cc')}, _su * _sa{c3_m_f('_cc')}, kSwigluLimitD);",
                "                tmp_f32[_o] = _v;",
                "                const uint32_t _au = __float_as_uint(fabsf(_v)); if (_au != 0U) atomicMax(&sRowAmaxU32[r_loc], _au);",
                "            }",
                "            __syncthreads();",
                "            if (tid < m_tile) { const uint32_t _rmu = sRowAmaxU32[tid]; if (_rmu != 0U) atomicMax(&tmp_amax_u32[bm0 + tid], _rmu); }",
                "        }",
                "        __syncthreads();",
                "        if (tid == 0) {",
                f"            const uint32_t expected = static_cast<uint32_t>((N + {ebn - 1}) / {ebn});",
                "            const uint32_t prev = sm120_atom_add_acq_rel_gpu_u32(&tmp_done[blockIdx.y], 1U);",
                "            sIsLast[0] = (prev + 1U == expected) ? 1U : 0U;",
                "        }",
                "        __syncthreads();",
                "        if (sIsLast[0] != 0U) {",
                "            if (tid < m_tile) { const int32_t _rr = bm0 + tid; sRowAmaxOut[tid] = tmp_amax_u32[_rr]; tmp_amax_u32[_rr] = 0U; }",
                "            if (tid == 0) tmp_done[blockIdx.y] = 0U;",
                "            __syncthreads();",
                "            const bool vec4_ok = ((N & 3) == 0) && ((reinterpret_cast<uintptr_t>(O_i8) & 3ULL) == 0ULL) && ((reinterpret_cast<uintptr_t>(tmp_f32) & 15ULL) == 0ULL);",
                "            for (int32_t r_loc = 0; r_loc < m_tile; ++r_loc) {",
                "                const int32_t _rr = bm0 + r_loc;",
                "                float o_sc = 1.0f, inv_sc = 0.0f;",
                "                sm120_ue8m0_dyadic_scale_from_amax_u32(sRowAmaxOut[r_loc], o_sc, inv_sc);",
                "                if (tid == 0) O_row_scale[_rr] = o_sc;",
                "                const int64_t row_off = static_cast<int64_t>(_rr) * N;",
                "                if (vec4_ok) {",
                "                    const int32_t n4 = N >> 2;",
                "                    const float4* src4 = reinterpret_cast<const float4*>(tmp_f32 + row_off);",
                "                    uint32_t* dst4 = reinterpret_cast<uint32_t*>(O_i8 + row_off);",
                f"                    for (int32_t c4 = tid; c4 < n4; c4 += {threads}) {{",
                "                        const float4 vf = src4[c4];",
                "                        dst4[c4] = sm120_f32x4_sr_to_i8x4_no_f2i(vf.x * inv_sc, vf.y * inv_sc, vf.z * inv_sc, vf.w * inv_sc, prng_seed, static_cast<uint32_t>(row_off + (c4 << 2)));",
                "                    }",
                "                } else {",
                f"                    for (int32_t c = tid; c < N; c += {threads}) {{",
                "                        const float _v = tmp_f32[row_off + c] * inv_sc;",
                "                        O_i8[row_off + c] = sm120_f32_sr_to_i8_no_f2i(_v, sm120_sr_hash_u32(prng_seed, static_cast<uint32_t>(row_off + c)));",
                "                    }",
                "                }",
                "            }",
                "        }",
                "        return;",
            ]
            smem_decls = [
                *([f"    u128_t* s_lut_base1 = smem + {lut1_off_v4};"] if s1.lut_smem else []),
                *([f"    u128_t* s_lut_base3 = smem + {lut3_off_v4};"] if s3.lut_smem else []),
            ]
            lut_lines = [*s1.lut_lines, *s3.lut_lines]
            lut_feats = [*s1.lut_feats]
            kloop_setup = [
                f"    const int32_t m_tile = min({ebm}, M - bm0);",
                "    const int32_t num_k_blks = (K + 63) / 64;",
                "    const bool fast_a = ((K & 15) == 0) && ((reinterpret_cast<uintptr_t>(A) & 15ULL) == 0ULL);",
            ]
            kloop_body = [
                "    if (m_tile <= 8) {",
                "        const int32_t r = ((wid >> 1) << 5) + lane, half = wid & 1;",
                "        float acc_gd[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};",
                "        float acc_ud[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};",
                "        auto ld_dp4a = [&](int stg, int k_tile) {",
                f"            const int32_t k_off = k_tile * {ebk};",
                f"            u128_t* sA = smem + stg * {stage_v4}, *sB1_raw = sA + {smem_a_v4}, *sB3_raw = sB1_raw + {smem_b_each_v4};",
                *load_a_dp4a, *load_b1, *load_b3,
                "            cp_async_commit();",
                "        };",
                f"        for (int p_i = 0; p_i < {estg - 1}; ++p_i) if (p_i < n_kt) ld_dp4a(p_i, kt_start + p_i);",
                "        for (int step = 0; step < n_kt; ++step) {",
                wait_stmt,
                f"            __syncthreads(); const int pf = step + {estg - 1}; if (pf < n_kt) ld_dp4a(pf % {estg}, kt_start + pf);",
                f"            const u128_t* sA = smem + (step % {estg}) * {stage_v4}, *sB1_raw = sA + {smem_a_v4}, *sB3_raw = sB1_raw + {smem_b_each_v4};",
                *asc_decl,
                "            if (m_tile == 1) {",
                *dp4a_g_m1,
                *dp4a_u_m1,
                "            } else {",
                *dp4a_g_m8,
                *dp4a_u_m8,
                "            }",
                "        }",
                *dp4a_w13_ep,
                "    }",
                "    auto ld_imma = [&](int stg, int k_tile) {",
                f"        const int32_t k_off = k_tile * {ebk};",
                f"        u128_t* sA = smem + stg * {stage_v4}, *sB1_raw = sA + {smem_a_v4}, *sB3_raw = sB1_raw + {smem_b_each_v4};",
                *load_a_imma, *load_b1, *load_b3,
                "        cp_async_commit();",
                "    };",
                f"    for (int p_i = 0; p_i < {estg - 1}; ++p_i) if (p_i < n_kt) ld_imma(p_i, kt_start + p_i);",
                "    for (int step = 0; step < n_kt; ++step) {",
                wait_stmt.replace("            ", "        ", 1),
                f"        __syncthreads(); const int pf = step + {estg - 1}; if (pf < n_kt) ld_imma(pf % {estg}, kt_start + pf);",
                f"        const u128_t* sA = smem + (step % {estg}) * {stage_v4}, *sB1_raw = sA + {smem_a_v4}, *sB3_raw = sB1_raw + {smem_b_each_v4};",
                *asc_decl,
                *imma_g,
                *imma_u,
                "    }",
            ]
            acc_is_i32 = False
            extra_feats.extend([
                "mma:mma_s8_m16n8k32",
                "dp4a_decode_m8_fastpath",
                "reg_direct_sub4_no_sb",
                *s1.dec_feats,
                *(["fwht64_act_no_i2f"] if eff_fwht64 else []),
                *([f"sparse_outlier_k{sparse_k}_branchless"] if sparse_k > 0 else []),
            ])
        else:
            dec_fn_nm = sanitize_ident(f"f13_dec_{weight_codec.label()}")
            p1 = _plan_sub4_proj_decode(
                bulk_codec=bulk_codec, sparse_k=sparse_k, proj_prefix="w1_",
                sb_sym="sB1", sb_raw_sym="sB1_raw",
                s_lut_base_expr="s_lut_base1", swz_fn="sub4_swz",
                bn=ebn, row_v4=row_v4, bk_sub=bk_sub, threads=threads, total_warps=total_warps,
                dec_fn_name=dec_fn_nm, include_shared_helper=True, slot_stride_mode=False,
            )
            if p1.stage_raw_b:
                p1 = _plan_sub4_proj_decode(
                    bulk_codec=bulk_codec, sparse_k=sparse_k, proj_prefix="w1_",
                    sb_sym="sB_scratch", sb_raw_sym="sB1_raw",
                    s_lut_base_expr="s_lut_base1", swz_fn="sub4_swz",
                    bn=ebn, row_v4=row_v4, bk_sub=bk_sub, threads=threads, total_warps=total_warps,
                    dec_fn_name=dec_fn_nm, include_shared_helper=True, slot_stride_mode=False,
                )
                p3 = _plan_sub4_proj_decode(
                    bulk_codec=bulk_codec, sparse_k=sparse_k, proj_prefix="w3_",
                    sb_sym="sB_scratch", sb_raw_sym="sB3_raw",
                    s_lut_base_expr="s_lut_base3", swz_fn="sub4_swz",
                    bn=ebn, row_v4=row_v4, bk_sub=bk_sub, threads=threads, total_warps=total_warps,
                    dec_fn_name=dec_fn_nm, include_shared_helper=False, slot_stride_mode=False,
                )
            else:
                p3 = _plan_sub4_proj_decode(
                    bulk_codec=bulk_codec, sparse_k=sparse_k, proj_prefix="w3_",
                    sb_sym="sB3", sb_raw_sym="sB3_raw",
                    s_lut_base_expr="s_lut_base3", swz_fn="sub4_swz",
                    bn=ebn, row_v4=row_v4, bk_sub=bk_sub, threads=threads, total_warps=total_warps,
                    dec_fn_name=dec_fn_nm, include_shared_helper=False, slot_stride_mode=False,
                )
            swz_src = f"__device__ __forceinline__ int sub4_swz(int r, int c16) {{ return c16 ^ (r & {row_v4 - 1}); }}"
            helpers.extend([swz_src, _S8_MMA_HELPER, *p1.helpers])
            w_params = [*p1.params, *p3.params]
            c1_scale_sym, c3_scale_sym = p1.row_scale_sym, p3.row_scale_sym
            g1_scale_sym, g3_scale_sym = p1.gscale_sym, p3.gscale_sym
            smem_b_each_v4 = p1.smem_braw_v4 if p1.stage_raw_b else smem_b_v4
            smem_asc_v4 = ((ebm * bk_sub + 3) // 4) if eff_fwht64 else 0
            sa_sc_off_v4 = smem_a_v4 + 2 * smem_b_each_v4
            stage_v4 = sa_sc_off_v4 + smem_asc_v4
            pipe_bytes = stage_v4 * 16 * estg
            scratch_bytes = (smem_b_v4 * 16) if p1.stage_raw_b else 0
            lut1_off_v4 = (pipe_bytes + scratch_bytes) // 16
            lut3_off_v4 = lut1_off_v4 + (p1.lut_smem // 16)
            lut_smem = p1.lut_smem + p3.lut_smem
            ep_smem_bytes = (((wn * ebm + 2 * ebm + 8) * 4 + 15) // 16) * 16
            smem_bytes = max(pipe_bytes + scratch_bytes + lut_smem, ep_smem_bytes)
            smem_decls = [
                *([f"    u128_t* sB_scratch = smem + {pipe_bytes // 16};"] if p1.stage_raw_b else []),
                *([f"    u128_t* s_lut_base1 = smem + {lut1_off_v4};"] if p1.lut_smem else []),
                *([f"    u128_t* s_lut_base3 = smem + {lut3_off_v4};"] if p3.lut_smem else []),
            ]
            lut_lines = [*p1.lut_lines, *p3.lut_lines]
            lut_feats = [*p1.lut_feats]
            load_a = _emit_sub4_a_stage_lines(
                bm=ebm, row_v4=row_v4, bk_sub=bk_sub, threads=threads, total_warps=total_warps,
                fwht64_act=eff_fwht64, rad_mask=eff_rad_mask, sa_sc_off_v4=sa_sc_off_v4,
            )
            use_blk_scaled_mma = (p1.w_blk_loader is not None) or eff_fwht64
            acc_is_i32 = not use_blk_scaled_mma
            if use_blk_scaled_mma:
                mma_prefix = [f"            const float* sA_blk_sc = reinterpret_cast<const float*>(sA + {sa_sc_off_v4});"] if eff_fwht64 else []
                mma_g = _emit_s8_blk64_scaled_mma_lines(
                    tm=tm, tn=tn, bk_sub=bk_sub, row_v4=row_v4, swz_fn="sub4_swz",
                    blk_sc_loader=p1.w_blk_loader, nkb_expr="num_k_blks", k_tile_expr="(kt_start + step)",
                    a_blk_sc_sym="sA_blk_sc" if eff_fwht64 else "",
                    sb_sym="sB_scratch" if p1.stage_raw_b else "sB1", acc_sym="acc_g", indent="            ",
                )
                mma_u = _emit_s8_blk64_scaled_mma_lines(
                    tm=tm, tn=tn, bk_sub=bk_sub, row_v4=row_v4, swz_fn="sub4_swz",
                    blk_sc_loader=p3.w_blk_loader, nkb_expr="num_k_blks", k_tile_expr="(kt_start + step)",
                    a_blk_sc_sym="sA_blk_sc" if eff_fwht64 else "",
                    sb_sym="sB_scratch" if p1.stage_raw_b else "sB3", acc_sym="acc_u", indent="            ",
                )
            else:
                mma_prefix = []
                mma_g = _emit_mma_inner_loop(
                    tm=tm, tn=tn, k_per_stage=k_per_stage, row_v4=row_v4, swz_fn="sub4_swz",
                    mma_fn="mma_s8_m16n8k32", is_s8=True, sb_sym="sB_scratch" if p1.stage_raw_b else "sB1",
                    acc_sym="acc_g", indent="            ",
                )
                mma_u = _emit_mma_inner_loop(
                    tm=tm, tn=tn, k_per_stage=k_per_stage, row_v4=row_v4, swz_fn="sub4_swz",
                    mma_fn="mma_s8_m16n8k32", is_s8=True, sb_sym="sB_scratch" if p1.stage_raw_b else "sB3",
                    acc_sym="acc_u", indent="            ",
                )
            wait_stmt = "        cp_async_wait<0>();" if estg == 2 else f"        if (step + {estg - 1} < n_kt) {{ cp_async_wait<{estg - 2}>(); }} else {{ cp_async_wait<0>(); }}"
            kloop_setup = [
                "    const int32_t num_k_blks = (K + 63) / 64;",
                "    const bool fast_a = ((K & 15) == 0) && ((reinterpret_cast<uintptr_t>(A) & 15ULL) == 0ULL);",
            ]
            if p1.stage_raw_b:
                kloop_body = [
                    "    auto ld_stg = [&](int stg, int k_tile) {",
                    f"        const int32_t k_off = k_tile * {ebk};",
                    f"        u128_t* sA = smem + stg * {stage_v4}, *sB1_raw = sA + {smem_a_v4}, *sB3_raw = sB1_raw + {smem_b_each_v4};",
                    *load_a, *p1.load_b_raw, *p3.load_b_raw,
                    "        cp_async_commit();",
                    "    };",
                    f"    for (int p_i = 0; p_i < {estg - 1}; ++p_i) if (p_i < n_kt) ld_stg(p_i, kt_start + p_i);",
                    "    for (int step = 0; step < n_kt; ++step) {",
                    wait_stmt,
                    f"        __syncthreads(); const int pf = step + {estg - 1}; if (pf < n_kt) ld_stg(pf % {estg}, kt_start + pf);",
                    f"        const u128_t* sA = smem + (step % {estg}) * {stage_v4}, *sB1_raw = sA + {smem_a_v4}, *sB3_raw = sB1_raw + {smem_b_each_v4};",
                    "        const int32_t k_tile = kt_start + step;",
                    *mma_prefix,
                    *p1.unpack_b,
                    "        __syncthreads();",
                    *mma_g,
                    "        __syncthreads();",
                    *p3.unpack_b,
                    "        __syncthreads();",
                    *mma_u,
                    "    }",
                ]
            else:
                kloop_body = [
                    "    auto ld_stg = [&](int stg, int k_tile) {",
                    f"        const int32_t k_off = k_tile * {ebk};",
                    f"        u128_t* sA = smem + stg * {stage_v4};",
                    *load_a,
                    "        cp_async_commit();",
                    "    };",
                    "    auto dec_b = [&](int stg, int k_tile) {",
                    f"        u128_t* sB1 = smem + stg * {stage_v4} + {smem_a_v4}, *sB3 = sB1 + {smem_b_each_v4};",
                    *p1.unpack_b,
                    *p3.unpack_b,
                    "    };",
                    f"    for (int p_i = 0; p_i < {estg - 1}; ++p_i) if (p_i < n_kt) {{ ld_stg(p_i, kt_start + p_i); dec_b(p_i, kt_start + p_i); }}",
                    "    for (int step = 0; step < n_kt; ++step) {",
                    wait_stmt,
                    f"        __syncthreads(); const int pf = step + {estg - 1}; if (pf < n_kt) ld_stg(pf % {estg}, kt_start + pf);",
                    f"        const u128_t* sA = smem + (step % {estg}) * {stage_v4}, *sB1 = sA + {smem_a_v4}, *sB3 = sB1 + {smem_b_each_v4};",
                    *mma_prefix,
                    *mma_g,
                    *mma_u,
                    f"        if (pf < n_kt) dec_b(pf % {estg}, kt_start + pf);",
                    "    }",
                ]
            extra_feats.extend([
                "mma:mma_s8_m16n8k32",
                *p1.dec_feats,
                *(["fwht64_act_no_i2f"] if eff_fwht64 else []),
                *([f"sparse_outlier_k{sparse_k}_overwrite"] if sparse_k > 0 else []),
            ])

    # Fused SwiGLU epilogue (split_k == 1 fast path & split_k > 1 decode path).
    acc_g_e = (lambda i: f"sm120_i32_to_f32_no_i2f(acc_g[mi][ni][{i}])") if acc_is_i32 else (lambda i: f"acc_g[mi][ni][{i}]")
    acc_u_e = (lambda i: f"sm120_i32_to_f32_no_i2f(acc_u[mi][ni][{i}])") if acc_is_i32 else (lambda i: f"acc_u[mi][ni][{i}]")
    g1_m = f" * {g1_scale_sym}[0]" if g1_scale_sym else ""
    g3_m = f" * {g3_scale_sym}[0]" if g3_scale_sym else ""
    c1_m = lambda c: (f" * {c1_scale_sym}[{c}]" if c1_scale_sym else "")
    c3_m = lambda c: (f" * {c3_scale_sym}[{c}]" if c3_scale_sym else "")
    sp_ty = "int32_t" if acc_is_i32 else "float"
    sp_to_f = (lambda s: f"sm120_i32_to_f32_no_i2f({s})") if acc_is_i32 else (lambda s: s)

    last_cta_quant = [
        f"        if (tid < {ebm}) {{ const int32_t r = bm0 + tid; if (r < M) {{ sRowAmaxOut[tid] = tmp_amax_u32[r]; tmp_amax_u32[r] = 0U; }} }}",
        "        if (tid == 0) tmp_done[blockIdx.y] = 0U;",
        "        __syncthreads();",
        "        const bool vec4_ok = ((N & 3) == 0) && ((reinterpret_cast<uintptr_t>(O_i8) & 3ULL) == 0ULL) && ((reinterpret_cast<uintptr_t>(tmp_f32) & 15ULL) == 0ULL);",
        f"        for (int32_t r_loc = 0; r_loc < {ebm}; ++r_loc) {{",
        "            const int32_t r = bm0 + r_loc; if (r >= M) break;",
        "            float o_sc = 1.0f, inv_sc = 0.0f;",
        "            sm120_ue8m0_dyadic_scale_from_amax_u32(sRowAmaxOut[r_loc], o_sc, inv_sc);",
        "            if (tid == 0) O_row_scale[r] = o_sc;",
        "            const int64_t row_off = static_cast<int64_t>(r) * N;",
        "            if (vec4_ok) {",
        "                const int32_t n4 = N >> 2;",
        "                const float4* src4 = reinterpret_cast<const float4*>(tmp_f32 + row_off);",
        "                uint32_t* dst4 = reinterpret_cast<uint32_t*>(O_i8 + row_off);",
        f"                for (int32_t c4 = tid; c4 < n4; c4 += {threads}) {{",
        "                    const float4 vf = src4[c4];",
        "                    dst4[c4] = sm120_f32x4_sr_to_i8x4_no_f2i(vf.x * inv_sc, vf.y * inv_sc, vf.z * inv_sc, vf.w * inv_sc, prng_seed, static_cast<uint32_t>(row_off + (c4 << 2)));",
        "                }",
        "            } else {",
        f"                for (int32_t c = tid; c < N; c += {threads}) {{",
        "                    const float v = tmp_f32[row_off + c] * inv_sc;",
        "                    O_i8[row_off + c] = sm120_f32_sr_to_i8_no_f2i(v, sm120_sr_hash_u32(prng_seed, static_cast<uint32_t>(row_off + c)));",
        "                }",
        "            }",
        "        }",
    ]

    ep_lines = [
        "    cp_async_wait<0>();",
        "    __syncthreads();",
        "    float* sWarpAmax = reinterpret_cast<float*>(smem);",
        f"    uint32_t* sRowAmaxU32 = reinterpret_cast<uint32_t*>(sWarpAmax + {wn * ebm});",
        f"    uint32_t* sRowAmaxOut = sRowAmaxU32 + {ebm};",
        f"    uint32_t* sIsLast = sRowAmaxOut + {ebm};",
        "    const int32_t g_id = lane >> 2, t_id = (lane & 3) << 1;",
        f"    constexpr float kSwigluLimit = {lim_lit};",
        "    if (eff_sk <= 1) {",
        f"        for (int _i = tid; _i < {wn * ebm}; _i += {threads}) sWarpAmax[_i] = 0.0f;",
        "        __syncthreads();",
        f"        #pragma unroll\n        for (int mi = 0; mi < {tm}; ++mi) {{",
        f"            const int32_t r0_loc = wm_id * {tm * 16} + mi * 16 + g_id, r1_loc = r0_loc + 8;",
        "            const int32_t r0 = bm0 + r0_loc, r1 = bm0 + r1_loc;",
        "            const float sa0 = (r0 < M) ? A_row_scale[r0] : 0.0f, sa1 = (r1 < M) ? A_row_scale[r1] : 0.0f;",
        "            float am0 = 0.0f, am1 = 0.0f;",
        f"            #pragma unroll\n            for (int ni = 0; ni < {tn}; ++ni) {{",
        f"                const int32_t c0 = bn0 + wn_id * {tn * 8} + ni * 8 + t_id, c1 = c0 + 1;",
        f"                if (r0 < M && c0 < N) {{ const float v = sm120_f32_swiglu_clamped({acc_g_e(0)} * sa0{g1_m}{c1_m('c0')}, {acc_u_e(0)} * sa0{g3_m}{c3_m('c0')}, kSwigluLimit); tmp_f32[static_cast<int64_t>(r0) * N + c0] = v; am0 = fmaxf(am0, fabsf(v)); }}",
        f"                if (r0 < M && c1 < N) {{ const float v = sm120_f32_swiglu_clamped({acc_g_e(1)} * sa0{g1_m}{c1_m('c1')}, {acc_u_e(1)} * sa0{g3_m}{c3_m('c1')}, kSwigluLimit); tmp_f32[static_cast<int64_t>(r0) * N + c1] = v; am0 = fmaxf(am0, fabsf(v)); }}",
        f"                if (r1 < M && c0 < N) {{ const float v = sm120_f32_swiglu_clamped({acc_g_e(2)} * sa1{g1_m}{c1_m('c0')}, {acc_u_e(2)} * sa1{g3_m}{c3_m('c0')}, kSwigluLimit); tmp_f32[static_cast<int64_t>(r1) * N + c0] = v; am1 = fmaxf(am1, fabsf(v)); }}",
        f"                if (r1 < M && c1 < N) {{ const float v = sm120_f32_swiglu_clamped({acc_g_e(3)} * sa1{g1_m}{c1_m('c1')}, {acc_u_e(3)} * sa1{g3_m}{c3_m('c1')}, kSwigluLimit); tmp_f32[static_cast<int64_t>(r1) * N + c1] = v; am1 = fmaxf(am1, fabsf(v)); }}",
        "            }",
        "            am0 = sm120_quad_reduce_max(am0); am1 = sm120_quad_reduce_max(am1);",
        f"            if ((lane & 3) == 0) {{ sWarpAmax[wn_id * {ebm} + r0_loc] = am0; sWarpAmax[wn_id * {ebm} + r1_loc] = am1; }}",
        "        }",
        "        __syncthreads();",
        f"        if (tid < {ebm}) {{",
        "            const int32_t r = bm0 + tid;",
        "            if (r < M) {",
        "                float row_m = 0.0f;",
        f"                #pragma unroll\n                for (int _w = 0; _w < {wn}; ++_w) row_m = fmaxf(row_m, sWarpAmax[_w * {ebm} + tid]);",
        "                if (row_m > 0.0f) atomicMax(&tmp_amax_u32[r], __float_as_uint(row_m));",
        "            }",
        "        }",
        "    } else {",
        f"        {sp_ty}* sp_buf = reinterpret_cast<{sp_ty}*>(tmp_split);",
        "        const int64_t plane = static_cast<int64_t>(M) * N;",
        "        const int64_t sp_g = static_cast<int64_t>(sp * 2) * plane, sp_u = sp_g + plane;",
        f"        #pragma unroll\n        for (int mi = 0; mi < {tm}; ++mi) {{",
        f"            const int32_t r0 = bm0 + wm_id * {tm * 16} + mi * 16 + g_id, r1 = r0 + 8;",
        f"            #pragma unroll\n            for (int ni = 0; ni < {tn}; ++ni) {{",
        f"                const int32_t c0 = bn0 + wn_id * {tn * 8} + ni * 8 + t_id, c1 = c0 + 1;",
        "                if (r0 < M && c0 < N) { const int64_t o = static_cast<int64_t>(r0) * N + c0; sp_buf[sp_g + o] = acc_g[mi][ni][0]; sp_buf[sp_u + o] = acc_u[mi][ni][0]; }",
        "                if (r0 < M && c1 < N) { const int64_t o = static_cast<int64_t>(r0) * N + c1; sp_buf[sp_g + o] = acc_g[mi][ni][1]; sp_buf[sp_u + o] = acc_u[mi][ni][1]; }",
        "                if (r1 < M && c0 < N) { const int64_t o = static_cast<int64_t>(r1) * N + c0; sp_buf[sp_g + o] = acc_g[mi][ni][2]; sp_buf[sp_u + o] = acc_u[mi][ni][2]; }",
        "                if (r1 < M && c1 < N) { const int64_t o = static_cast<int64_t>(r1) * N + c1; sp_buf[sp_g + o] = acc_g[mi][ni][3]; sp_buf[sp_u + o] = acc_u[mi][ni][3]; }",
        "            }",
        "        }",
        "        __syncthreads();",
        f"        const int32_t g_n_ctas = (N + {ebn - 1}) / {ebn};",
        "        const int32_t tile_id = static_cast<int32_t>(blockIdx.y) * g_n_ctas + static_cast<int32_t>(blockIdx.x);",
        "        if (tid == 0) {",
        "            const uint32_t prev_sp = sm120_atom_add_acq_rel_gpu_u32(&tmp_split_done[tile_id], 1U);",
        "            sIsLast[1] = (prev_sp + 1U == static_cast<uint32_t>(eff_sk)) ? 1U : 0U;",
        "        }",
        "        __syncthreads();",
        "        if (sIsLast[1] == 0U) return;",
        "        if (tid == 0) tmp_split_done[tile_id] = 0U;",
        f"        if (tid < {ebm}) sRowAmaxU32[tid] = 0U;",
        "        __syncthreads();",
        f"        const int32_t tile_rows = min({ebm}, M - bm0), tile_cols = min({ebn}, N - bn0);",
        "        const int32_t tile_elems = tile_rows * tile_cols;",
        f"        for (int32_t idx = tid; idx < tile_elems; idx += {threads}) {{",
        "            const int32_t r_loc = idx / tile_cols, c_loc = idx - r_loc * tile_cols;",
        "            const int32_t r = bm0 + r_loc, c = bn0 + c_loc;",
        "            const int64_t o = static_cast<int64_t>(r) * N + c;",
        f"            {sp_ty} sg = 0, su = 0;",
        "            for (int32_t sp_i = 0; sp_i < eff_sk; ++sp_i) { const int64_t b = static_cast<int64_t>(sp_i * 2) * plane + o; sg += sp_buf[b]; su += sp_buf[b + plane]; }",
        "            const float sa = A_row_scale[r];",
        f"            const float gv = {sp_to_f('sg')} * sa{g1_m}{c1_m('c')};",
        f"            const float uv = {sp_to_f('su')} * sa{g3_m}{c3_m('c')};",
        "            const float v = sm120_f32_swiglu_clamped(gv, uv, kSwigluLimit);",
        "            tmp_f32[o] = v;",
        "            const uint32_t au = __float_as_uint(fabsf(v)); if (au != 0U) atomicMax(&sRowAmaxU32[r_loc], au);",
        "        }",
        "        __syncthreads();",
        "        if (tid < tile_rows) { const uint32_t rm_u = sRowAmaxU32[tid]; if (rm_u != 0U) atomicMax(&tmp_amax_u32[bm0 + tid], rm_u); }",
        "    }",
        "    __syncthreads();",
        "    if (tid == 0) {",
        f"        const uint32_t expected = static_cast<uint32_t>((N + {ebn - 1}) / {ebn});",
        "        const uint32_t prev = sm120_atom_add_acq_rel_gpu_u32(&tmp_done[blockIdx.y], 1U);",
        "        sIsLast[0] = (prev + 1U == expected) ? 1U : 0U;",
        "    }",
        "    __syncthreads();",
        "    if (sIsLast[0] != 0U) {",
        *last_cta_quant,
        "    }",
    ]

    params: list[tuple[str, str, str]] = [
        ("const int8_t* __restrict__ A", "A", "ptr"),
        ("const float* __restrict__ A_row_scale", "A_row_scale", "ptr"),
        *w_params,
        ("int8_t* __restrict__ O_i8", "O_i8", "ptr"),
        ("float* __restrict__ O_row_scale", "O_row_scale", "ptr"),
        ("float* __restrict__ tmp_f32", "tmp_f32", "ptr"),
        ("uint32_t* __restrict__ tmp_amax_u32", "tmp_amax_u32", "ptr"),
        ("uint32_t* __restrict__ tmp_done", "tmp_done", "ptr"),
        ("float* __restrict__ tmp_split", "tmp_split", "ptr"),
        ("uint32_t* __restrict__ tmp_split_done", "tmp_split_done", "ptr"),
        ("int32_t M", "M", "i32"),
        ("int32_t N", "N", "i32"),
        ("int32_t K", "K", "i32"),
        ("int32_t split_k", "split_k", "i32"),
        ("uint32_t prng_seed", "prng_seed", "u32"),
    ]
    acc_ty = "int32_t" if acc_is_i32 else "float"
    acc_zero_v = "0" if acc_is_i32 else "0.0f"
    body = [
        "    extern __shared__ u128_t smem[];",
        *smem_decls,
        "    const int32_t tid = static_cast<int32_t>(threadIdx.x), wid = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3;",
        "    (void)gid; (void)tid4;",
        f"    const int32_t wm_id = wid / {wn}, wn_id = wid % {wn};",
        f"    const int32_t bn0 = static_cast<int32_t>(blockIdx.x) * {ebn}, bm0 = static_cast<int32_t>(blockIdx.y) * {ebm};",
        "    const int32_t eff_sk = (split_k > 1) ? split_k : 1;",
        "    const int32_t sp = static_cast<int32_t>(blockIdx.z);",
        "    if (bm0 >= M || bn0 >= N || sp >= eff_sk) return;",
        f"    const int32_t total_kt = (K + {ebk - 1}) / {ebk};",
        "    const int32_t kt_per = (total_kt + eff_sk - 1) / eff_sk;",
        "    const int32_t kt_start = min(total_kt, sp * kt_per), kt_end = min(total_kt, kt_start + kt_per), n_kt = kt_end - kt_start;",
        *kloop_setup,
        *lut_lines,
        f"    {acc_ty} acc_g[{tm}][{tn}][4], acc_u[{tm}][{tn}][4];",
        f"    #pragma unroll\n    for (int i = 0; i < {tm}; ++i) for (int j = 0; j < {tn}; ++j) {{ acc_g[i][j][0]=acc_g[i][j][1]=acc_g[i][j][2]=acc_g[i][j][3]={acc_zero_v}; acc_u[i][j][0]=acc_u[i][j][1]=acc_u[i][j][2]=acc_u[i][j][3]={acc_zero_v}; }}",
        *kloop_body,
        *ep_lines,
    ]
    kname = sanitize_ident(
        kernel_name or f"sm120_moe_fused_w13_swiglu_{codec_label}_{lim_tag}_{ebm}x{ebn}x{ebk}s{estg}"
    )
    return _emit_tc_kernel(
        kname=kname,
        helpers=helpers,
        params=params,
        body_stmts=body,
        program_kind="tc_moe_fused_w13_swiglu",
        monoid_kind=MonoidKind.SUM,
        tile_config=(
            ("bm", ebm), ("bn", ebn), ("bk", ebk), ("stages", estg),
            ("weight_kind", wk), ("swiglu_limit", lim_f),
            ("fwht64_act", eff_fwht64), ("sparse_k", sparse_k),
            ("copacked", bool(copacked and wk == "sub4")),
        ),
        epilogue_ops=(),
        threads=threads,
        smem_bytes=smem_bytes,
        features=[
            "fused_w13_swiglu",
            "single_read_a_i8",
            "dyadic_4xi8_swar_epilogue",
            "split_k_decode",
            *extra_feats,
            *lut_feats,
            f"tile={ebm}x{ebn}x{ebk}",
        ],
        stage_role=StageRole.TC_GEMM,
        output_param_names=("O_i8", "O_row_scale"),
        weight_param_names=tuple(pn for _, pn, ct in w_params if ct == "ptr"),
        launch_bounds=threads,
    )


def run_sm120_moe_fused_w13_swiglu(
    compiled: Sm120CompiledKernel,
    *,
    a_i8: Any,
    a_row_scale: Any,
    w1_data: Any = None,
    w1_scale: Any = None,
    w3_data: Any = None,
    w3_scale: Any = None,
    w1_streams: Mapping[str, Any] | None = None,
    w3_streams: Mapping[str, Any] | None = None,
    n_dim: int | None = None,
    k_dim: int | None = None,
    split_k: int | None = None,
    prng_seed: int = 0x12345678,
    workspace: Sm120WireGemmWorkspace | None = None,
    out: Any = None,
    out_scale: Any = None,
) -> tuple[Any, Any]:
    """Launch a compiled ``emit_sm120_moe_fused_w13_swiglu_cuda`` kernel on SM 120."""
    import torch

    dev_idx = _require_sm120_torch_device(a_i8.device)
    dev = torch.device("cuda", dev_idx)
    a_c = a_i8.contiguous()
    sc_c = a_row_scale.contiguous()
    if a_c.dtype != torch.int8:
        raise ValueError(f"Expected int8 a_i8, got {a_c.dtype}")
    if sc_c.dtype != torch.float32:
        raise ValueError(f"Expected float32 a_row_scale, got {sc_c.dtype}")

    wk = next((str(v) for k, v in compiled.source.tile_config if k == "weight_kind"), "mxfp4")
    if wk in ("mxfp4", "mxfp8"):
        if w1_data is None or w1_scale is None or w3_data is None or w3_scale is None:
            raise ValueError(f"weight_kind={wk!r} requires w1_data, w1_scale, w3_data, w3_scale")
        w1_c, w1s_c = w1_data.contiguous(), w1_scale.contiguous()
        w3_c, w3s_c = w3_data.contiguous(), w3_scale.contiguous()
        n_i = int(w1_c.size(0)) if n_dim is None else int(n_dim)
        k_i = (int(w1_c.size(1)) * (2 if wk == "mxfp4" else 1)) if k_dim is None else int(k_dim)
    else:
        if w1_streams is None or w3_streams is None or n_dim is None or k_dim is None:
            raise ValueError("weight_kind='sub4' requires w1_streams, w3_streams, n_dim, and k_dim")
        n_i, k_i = int(n_dim), int(k_dim)
        if "w1_copack" in compiled.source.param_names and ((n_i % 64) != 0 or (k_i % 64) != 0):
            raise ValueError(f"copacked_64x64_v1 kernel requires N, K divisible by 64, got N={n_i}, K={k_i}")
        w1_c = w1s_c = w3_c = w3s_c = None

    if int(a_c.numel()) % k_i != 0:
        raise ValueError(f"a_i8 numel {a_c.numel()} not divisible by k_dim={k_i}")
    m = int(a_c.numel()) // k_i
    bm = _tile_dim_from_compiled(compiled, "bm", 16)
    bn = _tile_dim_from_compiled(compiled, "bn", 64)
    bk = _tile_dim_from_compiled(compiled, "bk", 64)
    g_n = (n_i + bn - 1) // bn
    g_m = (m + bm - 1) // bm
    eff_sk = _choose_sm120_decode_split_k(m=m, n_g=n_i, k_g=k_i, groups=1, bn=bn, bk=bk, split_k=split_k)

    o_t = torch.empty((m, n_i), dtype=torch.int8, device=dev) if out is None else out
    os_t = torch.empty((m,), dtype=torch.float32, device=dev) if out_scale is None else out_scale
    if m == 0 or n_i == 0:
        return o_t, os_t

    ws = _get_wire_workspace(dev, workspace)
    tmp_f32_p, tmp_amax_p, tmp_done_p, tmp_sp_p, tmp_spd_p = ws.ensure_splitk(
        m, n_i, g_m, g_n, 1, eff_sk, need_wire=True,
        split_planes=(2 * eff_sk) if eff_sk > 1 else 1,
    )

    args: list[Any] = []
    for pn in compiled.source.param_names:
        if pn == "A":
            args.append(int(a_c.data_ptr()))
        elif pn == "A_row_scale":
            args.append(int(sc_c.data_ptr()))
        elif pn == "W1_data":
            args.append(int(w1_c.data_ptr()))
        elif pn == "W1_scale":
            args.append(int(w1s_c.data_ptr()))
        elif pn == "W3_data":
            args.append(int(w3_c.data_ptr()))
        elif pn == "W3_scale":
            args.append(int(w3s_c.data_ptr()))
        elif pn.startswith("w1_"):
            assert w1_streams is not None
            sk = pn[3:]
            if sk not in w1_streams:
                raise KeyError(f"Missing w1 sub4 stream {sk!r} (have {sorted(w1_streams)})")
            args.append(int(w1_streams[sk].data_ptr()))
        elif pn.startswith("w3_"):
            assert w3_streams is not None
            sk = pn[3:]
            if sk not in w3_streams:
                raise KeyError(f"Missing w3 sub4 stream {sk!r} (have {sorted(w3_streams)})")
            args.append(int(w3_streams[sk].data_ptr()))
        elif pn == "O_i8":
            args.append(int(o_t.data_ptr()))
        elif pn == "O_row_scale":
            args.append(int(os_t.data_ptr()))
        elif pn == "tmp_f32":
            args.append(tmp_f32_p)
        elif pn == "tmp_amax_u32":
            args.append(tmp_amax_p)
        elif pn == "tmp_done":
            args.append(tmp_done_p)
        elif pn == "tmp_split":
            args.append(tmp_sp_p)
        elif pn == "tmp_split_done":
            args.append(tmp_spd_p)
        elif pn == "M":
            args.append(m)
        elif pn == "N":
            args.append(n_i)
        elif pn == "K":
            args.append(k_i)
        elif pn == "split_k":
            args.append(eff_sk)
        elif pn == "prng_seed":
            args.append(int(prng_seed) & 0xFFFFFFFF)
        else:
            raise RuntimeError(f"Unsupported parameter {pn!r} in {compiled.source.kernel_name!r}")

    with torch.cuda.device(dev):
        compiled.launch((g_n, g_m, eff_sk), args, stream=torch.cuda.current_stream(dev).cuda_stream)
    return o_t, os_t


def _resolve_grouped_ptr_and_stride(
    val: Any,
    key: str,
    slot_stride_bytes: int | Mapping[str, int] | None,
) -> tuple[int, int]:
    short_key = key.split("_", 1)[1] if "_" in key else key
    if isinstance(val, int):
        ptr = int(val)
        if isinstance(slot_stride_bytes, Mapping):
            if key in slot_stride_bytes:
                return ptr, int(slot_stride_bytes[key])
            if short_key in slot_stride_bytes:
                return ptr, int(slot_stride_bytes[short_key])
            raise KeyError(f"Missing slot_stride_bytes for stream {key!r}")
        if isinstance(slot_stride_bytes, int):
            return ptr, int(slot_stride_bytes)
        raise ValueError(f"Passing raw device pointer for {key!r} requires explicit slot_stride_bytes")
    t = val.contiguous()
    ptr = int(t.data_ptr())
    if isinstance(slot_stride_bytes, Mapping):
        if key in slot_stride_bytes:
            return ptr, int(slot_stride_bytes[key])
        if short_key in slot_stride_bytes:
            return ptr, int(slot_stride_bytes[short_key])
    if isinstance(slot_stride_bytes, int):
        return ptr, int(slot_stride_bytes)
    stride = (int(t.stride(0)) * int(t.element_size())) if t.ndim >= 2 else 0
    return ptr, stride


def emit_sm120_moe_grouped_w13_swiglu_cuda(
    weight_kind: str = "mxfp4",
    *,
    weight_codec: CodecExpr | None = None,
    swiglu_limit: float = 10.0,
    fwht64_act: bool = False,
    fwht64_rad_mask: int | None = None,
    w_scale_row_block: int = 1,
    bn: int = 64,
    bk: int = 64,
    stages: int | None = None,
    copacked: bool = False,
    kernel_name: str | None = None,
) -> Sm120JitKernelSource:
    """Emit zero-CPU-sync, CUDA-Graph-capturable SM 120 grouped indirect MoE ``w1+w3+SwiGLU`` kernel (Launch 1 of 2).

    Dispatches all active local ``(token, topk_slot)`` pairs in a single grid ``(ceil(N/bn), M*K_top, split_k)``,
    indexing resident VRAM expert slots via GPU ``expert_to_slot[topk_indices[pair_id]]`` and ``slot_stride_bytes``,
    skipping remote EP experts outside ``[rank_expert_start, rank_expert_end)``, and emitting ``(mid_i8, mid_sc)``.
    For sub-4 codecs (``trit5`` / ``lut2b`` / ``lut3b`` / ``swar_tans``), uses warp-parallel register-direct ``DP4A``
    with coalesced ``cp.async.16B`` raw-tile pipelining (``copacked_64x64_v1`` when ``copacked=True``).
    """
    wk = str(weight_kind).strip().lower()
    if wk not in ("mxfp4", "sub4"):
        raise NotImplementedError(f"TODO: SM 120 emit_sm120_moe_grouped_w13_swiglu_cuda unsupported weight_kind={weight_kind!r}")
    if wk == "sub4" and weight_codec is None:
        raise ValueError("weight_kind='sub4' requires an explicit weight_codec: CodecExpr")
    eff_stages_in = (3 if (wk == "sub4" and copacked) else 2) if stages is None else int(stages)
    _, ebn, ebk, estg, wm, wn, tm, tn = _validate_wire_gemm_tile(16, bn, bk, eff_stages_in)
    if wk == "sub4" and copacked and ebn != 64:
        raise ValueError(f"copacked_64x64_v1 requires bn=64, got bn={ebn}")
    threads = wm * wn * 32
    total_warps = wm * wn
    k_per_stage = ebk // 32
    bk_sub = ebk // 64
    row_v4_a = ebk // 16
    lim_f = float(swiglu_limit)
    lim_lit = fmt_f32(lim_f)
    lim_tag = f"lim{int(round(lim_f * 100))}" if lim_f > 0.0 else "nolim"

    helpers: list[str] = [TC_NVRTC_PRELUDE]
    lut_lines: list[str] = []
    lut_smem = 0
    lut_feats: list[str] = []
    w_params: list[tuple[str, str, str]] = []
    slot_ptr_lines: list[str] = []
    extra_feats: list[str] = []
    acc_is_i32 = False
    use_fast_dp4a = False
    c1_scale_sym = ""
    c3_scale_sym = ""
    g1_scale_sym = ""
    g3_scale_sym = ""
    codec_label = wk
    eff_fwht64 = False
    sparse_k = 0

    if wk == "mxfp4":
        eff_wsrb = int(w_scale_row_block)
        if eff_wsrb not in (1, 32, 64, 128):
            raise ValueError(f"w_scale_row_block must be one of (1, 32, 64, 128), got {eff_wsrb}")
        row_v4_b = ebk // 32
        smem_a_v4 = row_v4_a  # single-row broadcast sA!
        smem_b_v4 = ebn * row_v4_b
        sfb_v4 = (ebn * k_per_stage + 3) // 4
        stage_v4 = smem_a_v4 + 2 * smem_b_v4 + 2 * sfb_v4
        pipe_bytes = estg * stage_v4 * 16
        ep_smem_bytes = 64
        smem_bytes = max(pipe_bytes, ep_smem_bytes)
        helpers.extend([
            f"__device__ __forceinline__ int gw13_swz_b4(int r, int c16) {{ return c16 ^ (r & {row_v4_b - 1}); }}",
            _MXFP4_MMA_HELPER,
        ])
        w_base_params = [
            ("const uint8_t* __restrict__ W1_data", "W1_data", "ptr"),
            ("const uint8_t* __restrict__ W1_scale", "W1_scale", "ptr"),
            ("const uint8_t* __restrict__ W3_data", "W3_data", "ptr"),
            ("const uint8_t* __restrict__ W3_scale", "W3_scale", "ptr"),
        ]
        w_params, slot_ptr_lines = _make_slot_stride_params(w_base_params)
        sf_row_expr = "gr" if eff_wsrb == 1 else (f"(gr >> {eff_wsrb.bit_length() - 1})" if (eff_wsrb & (eff_wsrb - 1)) == 0 else f"(gr / {eff_wsrb})")
        ld_a = _emit_single_row_a_load(
            kind="mxfp4", row_v4_a=row_v4_a, bk_sub=bk_sub, fwht64_act=False,
            rad_mask=0, sa_sc_off_v4=0, a_row_expr="m_tok", indent="        ",
        )
        def _ld_b4(w_ptr: str, s_ptr: str, sb_dst: str, sfb_dst: str, fast_flag: str) -> list[str]:
            return [
                f"        #pragma unroll\n        for (int idx = tid; idx < {smem_b_v4}; idx += {threads}) {{",
                f"            const int r = idx / {row_v4_b}, c16 = idx - r * {row_v4_b}, gr = bn0 + r, gc_b = (k_off >> 1) + (c16 << 4);",
                f"            u128_t* dst_p = {sb_dst} + r * {row_v4_b} + gw13_swz_b4(r, c16);",
                f"            const uint8_t* src_p = {w_ptr} + static_cast<int64_t>(gr) * k_half + gc_b;",
                f"            if ({fast_flag} && gr < N && gc_b + 15 < k_half) cp_async_16B(dst_p, src_p);",
                f"            else if (gr < N && gc_b < k_half) cp_async_16B_zfill_u32(cvta_shared_u32(dst_p), src_p, min(16, k_half - gc_b));",
                f"            else cp_async_16B_zfill_u32(cvta_shared_u32(dst_p), {w_ptr}, 0);",
                "        }",
                f"        for (int r = tid; r < {ebn}; r += {threads}) {{",
                "            const int gr = bn0 + r, sc0 = k_off >> 5;",
                f"            const int sf_r = {sf_row_expr};",
                f"            const uint8_t* sp_p = {s_ptr} + static_cast<int64_t>(sf_r) * sf_cols + sc0;",
                f"            #pragma unroll\n            for (int ks = 0; ks < {k_per_stage}; ++ks) {sfb_dst}[r * {k_per_stage} + ks] = (gr < N && sc0 + ks < sf_cols) ? static_cast<uint32_t>(sp_p[ks]) : 127U;",
                "        }",
            ]
        mma_lines = [
            f"        #pragma unroll\n        for (int kk = 0; kk < {k_per_stage}; ++kk) {{",
            "            uint32_t ra0, ra1, ra2, ra3;",
            "            ldmatrix_x4(ra0, ra1, ra2, ra3, sA + kk * 2 + ((lane >> 4) & 1));",
        ]
        for sb_s, sfb_s, acc_s in (("sB1", "sSFB1", "acc_g"), ("sB3", "sSFB3", "acc_u")):
            mma_lines.extend([
                f"            #pragma unroll\n            for (int ni = 0; ni < {tn}; ++ni) {{",
                f"                const int br = wn_id * {tn * 8} + ni * 8 + gid;",
                f"                const uint16_t* bp = reinterpret_cast<const uint16_t*>({sb_s} + br * {row_v4_b} + gw13_swz_b4(br, kk));",
                "                const uint32_t b0 = sm120_e2m1x4_packed16_to_mxf8f6f4_b32(bp[tid4]);",
                "                const uint32_t b1 = sm120_e2m1x4_packed16_to_mxf8f6f4_b32(bp[4 + tid4]);",
                f"                const uint32_t sfb = {sfb_s}[br * {k_per_stage} + kk];",
                f"                mma_mxf4_e4m3_e2m1_m16n8k32({acc_s}[0][ni][0], {acc_s}[0][ni][1], {acc_s}[0][ni][2], {acc_s}[0][ni][3], ra0, ra1, ra2, ra3, b0, b1, 127U, sfb);",
                "            }",
            ])
        mma_lines.append("        }")
        wait_stmt = "        cp_async_wait<0>();" if estg == 2 else f"        if (step + {estg - 1} < n_kt) {{ cp_async_wait<{estg - 2}>(); }} else {{ cp_async_wait<0>(); }}"
        kloop_setup = [
            f"    const int32_t sf_cols = (K + 31) >> 5, n_sf_rows = (N + {eff_wsrb - 1}) / {eff_wsrb}, k_half = K >> 1; (void)n_sf_rows;",
            "    const bool fast_a = ((K & 15) == 0) && ((reinterpret_cast<uintptr_t>(A) & 15ULL) == 0ULL);",
            "    const bool fast_b1 = ((k_half & 15) == 0) && ((reinterpret_cast<uintptr_t>(W1_data) & 15ULL) == 0ULL);",
            "    const bool fast_b3 = ((k_half & 15) == 0) && ((reinterpret_cast<uintptr_t>(W3_data) & 15ULL) == 0ULL);",
        ]
        kloop_body = [
            "    auto ld_stg = [&](int stg, int k_tile) {",
            f"        const int32_t k_off = k_tile * {ebk};",
            f"        u128_t* sA = smem + stg * {stage_v4}, *sB1 = sA + {smem_a_v4}, *sB3 = sB1 + {smem_b_v4};",
            f"        uint32_t* sSFB1 = reinterpret_cast<uint32_t*>(sB3 + {smem_b_v4}), *sSFB3 = sSFB1 + {sfb_v4 * 4};",
            *ld_a,
            *_ld_b4("W1_data", "W1_scale", "sB1", "sSFB1", "fast_b1"),
            *_ld_b4("W3_data", "W3_scale", "sB3", "sSFB3", "fast_b3"),
            "        cp_async_commit();",
            "    };",
            f"    for (int p_i = 0; p_i < {estg - 1}; ++p_i) if (p_i < n_kt) ld_stg(p_i, kt_start + p_i);",
            "    for (int step = 0; step < n_kt; ++step) {",
            wait_stmt,
            f"        __syncthreads(); const int pf = step + {estg - 1}; if (pf < n_kt) ld_stg(pf % {estg}, kt_start + pf);",
            f"        const u128_t* sA = smem + (step % {estg}) * {stage_v4}, *sB1 = sA + {smem_a_v4}, *sB3 = sB1 + {smem_b_v4};",
            f"        const uint32_t* sSFB1 = reinterpret_cast<const uint32_t*>(sB3 + {smem_b_v4}), *sSFB3 = sSFB1 + {sfb_v4 * 4};",
            *mma_lines,
            "    }",
        ]
        smem_decls: list[str] = []
        extra_feats.append("mma:mma_mxf4_e4m3_e2m1_m16n8k32")
    else:
        assert weight_codec is not None
        bulk_codec, eff_fwht64, eff_rad_mask, sparse_k = _peel_sub4_wire_codec(
            weight_codec, fwht64_act=fwht64_act, fwht64_rad_mask=fwht64_rad_mask,
        )
        fast_spec = (
            _try_describe_fast_sub4(
                weight_codec, fwht64_act=fwht64_act, fwht64_rad_mask=fwht64_rad_mask, copacked=copacked,
            )
            if ebn == 64 else None
        )
        if copacked and fast_spec is None:
            raise NotImplementedError(
                f"TODO: SM 120 emit_sm120_moe_grouped_w13_swiglu_cuda copacked=True requires trit5/lut2b/lut3b/swar_tans, got {weight_codec!r}"
            )
        cop_tag = "_copack" if copacked else ""
        codec_label = f"sub4_{weight_codec.label()}" + ("_fwht64" if eff_fwht64 else "") + cop_tag
        row_v4 = ebk // 16
        smem_a_v4 = row_v4  # single-row broadcast sA!
        smem_b_v4 = ebn * row_v4
        if fast_spec is not None:
            use_fast_dp4a = True
            s1 = _setup_fast_sub4_proj(
                fast_spec, proj_prefix="w1_", copacked=copacked, s_lut_base_expr="s_lut_base1",
                threads=threads, slot_stride_mode=True, init_shared_t5_lut=True,
            )
            s3 = _setup_fast_sub4_proj(
                fast_spec, proj_prefix="w3_", copacked=copacked, s_lut_base_expr="s_lut_base3",
                threads=threads, slot_stride_mode=True, init_shared_t5_lut=False,
            )
            w_params = [*s1.params, *s3.params]
            slot_ptr_lines = [*s1.slot_ptr_lines, *s3.slot_ptr_lines]
            c1_scale_sym, c3_scale_sym = s1.row_scale_sym, s3.row_scale_sym
            smem_b_each_v4 = fast_spec.tile_v4 * bk_sub
            smem_asc_v4 = 1 if eff_fwht64 else 0
            sa_sc_off_v4 = smem_a_v4 + 2 * smem_b_each_v4
            stage_v4 = sa_sc_off_v4 + smem_asc_v4
            pipe_bytes = stage_v4 * 16 * estg
            lut1_off_v4 = pipe_bytes // 16
            lut3_off_v4 = lut1_off_v4 + (s1.lut_smem // 16)
            lut_smem = s1.lut_smem + s3.lut_smem
            smem_bytes = max(pipe_bytes + lut_smem, 640)
            smem_decls = [
                *([f"    u128_t* s_lut_base1 = smem + {lut1_off_v4};"] if s1.lut_smem else []),
                *([f"    u128_t* s_lut_base3 = smem + {lut3_off_v4};"] if s3.lut_smem else []),
            ]
            lut_lines = [*s1.lut_lines, *s3.lut_lines]
            lut_feats = [*s1.lut_feats]
            load_a = _emit_single_row_a_load(
                kind="sub4", row_v4_a=row_v4, bk_sub=bk_sub, fwht64_act=eff_fwht64,
                rad_mask=eff_rad_mask, sa_sc_off_v4=sa_sc_off_v4, a_row_expr="m_tok", indent="        ",
            )
            load_b1 = _emit_fast_sub4_load_raw_tile(
                fast_spec, proj_prefix="w1_", copacked=copacked, s_raw_sym="sB1_raw",
                bk_sub=bk_sub, threads=threads, indent="        ",
            )
            load_b3 = _emit_fast_sub4_load_raw_tile(
                fast_spec, proj_prefix="w3_", copacked=copacked, s_raw_sym="sB3_raw",
                bk_sub=bk_sub, threads=threads, indent="        ",
            )
            s_asc_sym = "sA_blk_sc" if eff_fwht64 else ""
            asc_decl = [f"        const float* sA_blk_sc = reinterpret_cast<const float*>(sA + {sa_sc_off_v4});"] if eff_fwht64 else []
            dp4a_g = _emit_fast_sub4_dp4a_proj(
                fast_spec, s_raw_sym="sB1_raw", s_a_sym="sA", s_asc_sym=s_asc_sym,
                acc_expr="acc_g_v", lut_syms=s1.lut_syms, bk_sub=bk_sub, m_mode="single", indent="        ",
            )
            dp4a_u = _emit_fast_sub4_dp4a_proj(
                fast_spec, s_raw_sym="sB3_raw", s_a_sym="sA", s_asc_sym=s_asc_sym,
                acc_expr="acc_u_v", lut_syms=s3.lut_syms, bk_sub=bk_sub, m_mode="single", indent="        ",
            )
            wait_stmt = "        cp_async_wait<0>();" if estg == 2 else f"        if (step + {estg - 1} < n_kt) {{ cp_async_wait<{estg - 2}>(); }} else {{ cp_async_wait<0>(); }}"
            kloop_setup = [
                "    const int32_t num_k_blks = (K + 63) / 64;",
                "    const bool fast_a = ((K & 15) == 0) && ((reinterpret_cast<uintptr_t>(A) & 15ULL) == 0ULL);",
                "    const int32_t r = ((wid >> 1) << 5) + lane, half = wid & 1;",
            ]
            kloop_body = [
                "    auto ld_stg = [&](int stg, int k_tile) {",
                f"        const int32_t k_off = k_tile * {ebk};",
                f"        u128_t* sA = smem + stg * {stage_v4}, *sB1_raw = sA + {smem_a_v4}, *sB3_raw = sB1_raw + {smem_b_each_v4};",
                *load_a, *load_b1, *load_b3,
                "        cp_async_commit();",
                "    };",
                f"    for (int p_i = 0; p_i < {estg - 1}; ++p_i) if (p_i < n_kt) ld_stg(p_i, kt_start + p_i);",
                "    for (int step = 0; step < n_kt; ++step) {",
                wait_stmt,
                f"        __syncthreads(); const int pf = step + {estg - 1}; if (pf < n_kt) ld_stg(pf % {estg}, kt_start + pf);",
                f"        const u128_t* sA = smem + (step % {estg}) * {stage_v4}, *sB1_raw = sA + {smem_a_v4}, *sB3_raw = sB1_raw + {smem_b_each_v4};",
                *asc_decl,
                *dp4a_g,
                *dp4a_u,
                "    }",
            ]
            extra_feats.extend([
                "dp4a_warp_parallel_grouped",
                "reg_direct_sub4_no_sb",
                *s1.dec_feats,
                *(["fwht64_act_no_i2f"] if eff_fwht64 else []),
                *([f"sparse_outlier_k{sparse_k}_branchless"] if sparse_k > 0 else []),
            ])
        else:
            dec_fn_nm = sanitize_ident(f"gw13_dec_{weight_codec.label()}")
            p1 = _plan_sub4_proj_decode(
                bulk_codec=bulk_codec, sparse_k=sparse_k, proj_prefix="w1_",
                sb_sym="sB1", sb_raw_sym="sB1_raw", s_lut_base_expr="s_lut_base1", swz_fn="sub4_swz",
                bn=ebn, row_v4=row_v4, bk_sub=bk_sub, threads=threads, total_warps=total_warps,
                dec_fn_name=dec_fn_nm, include_shared_helper=True, slot_stride_mode=True,
            )
            if p1.stage_raw_b:
                p1 = _plan_sub4_proj_decode(
                    bulk_codec=bulk_codec, sparse_k=sparse_k, proj_prefix="w1_",
                    sb_sym="sB_scratch", sb_raw_sym="sB1_raw", s_lut_base_expr="s_lut_base1", swz_fn="sub4_swz",
                    bn=ebn, row_v4=row_v4, bk_sub=bk_sub, threads=threads, total_warps=total_warps,
                    dec_fn_name=dec_fn_nm, include_shared_helper=True, slot_stride_mode=True,
                )
                p3 = _plan_sub4_proj_decode(
                    bulk_codec=bulk_codec, sparse_k=sparse_k, proj_prefix="w3_",
                    sb_sym="sB_scratch", sb_raw_sym="sB3_raw", s_lut_base_expr="s_lut_base3", swz_fn="sub4_swz",
                    bn=ebn, row_v4=row_v4, bk_sub=bk_sub, threads=threads, total_warps=total_warps,
                    dec_fn_name=dec_fn_nm, include_shared_helper=False, slot_stride_mode=True,
                )
            else:
                p3 = _plan_sub4_proj_decode(
                    bulk_codec=bulk_codec, sparse_k=sparse_k, proj_prefix="w3_",
                    sb_sym="sB3", sb_raw_sym="sB3_raw", s_lut_base_expr="s_lut_base3", swz_fn="sub4_swz",
                    bn=ebn, row_v4=row_v4, bk_sub=bk_sub, threads=threads, total_warps=total_warps,
                    dec_fn_name=dec_fn_nm, include_shared_helper=False, slot_stride_mode=True,
                )
            swz_src = f"__device__ __forceinline__ int sub4_swz(int r, int c16) {{ return c16 ^ (r & {row_v4 - 1}); }}"
            helpers.extend([swz_src, _S8_MMA_HELPER, *p1.helpers])
            w_params = [*p1.params, *p3.params]
            slot_ptr_lines = [*p1.slot_ptr_lines, *p3.slot_ptr_lines]
            c1_scale_sym, c3_scale_sym = p1.row_scale_sym, p3.row_scale_sym
            g1_scale_sym, g3_scale_sym = p1.gscale_sym, p3.gscale_sym
            smem_b_each_v4 = p1.smem_braw_v4 if p1.stage_raw_b else smem_b_v4
            smem_asc_v4 = 1 if eff_fwht64 else 0
            sa_sc_off_v4 = smem_a_v4 + 2 * smem_b_each_v4
            stage_v4 = sa_sc_off_v4 + smem_asc_v4
            pipe_bytes = stage_v4 * 16 * estg
            scratch_bytes = (smem_b_v4 * 16) if p1.stage_raw_b else 0
            lut1_off_v4 = (pipe_bytes + scratch_bytes) // 16
            lut3_off_v4 = lut1_off_v4 + (p1.lut_smem // 16)
            lut_smem = p1.lut_smem + p3.lut_smem
            smem_bytes = max(pipe_bytes + scratch_bytes + lut_smem, 64)
            smem_decls = [
                *([f"    u128_t* sB_scratch = smem + {pipe_bytes // 16};"] if p1.stage_raw_b else []),
                *([f"    u128_t* s_lut_base1 = smem + {lut1_off_v4};"] if p1.lut_smem else []),
                *([f"    u128_t* s_lut_base3 = smem + {lut3_off_v4};"] if p3.lut_smem else []),
            ]
            lut_lines = [*p1.lut_lines, *p3.lut_lines]
            lut_feats = [*p1.lut_feats]
            load_a = _emit_single_row_a_load(
                kind="sub4", row_v4_a=row_v4, bk_sub=bk_sub, fwht64_act=eff_fwht64,
                rad_mask=eff_rad_mask, sa_sc_off_v4=sa_sc_off_v4, a_row_expr="m_tok", indent="        ",
            )
            use_blk_scaled_mma = (p1.w_blk_loader is not None) or eff_fwht64
            acc_is_i32 = not use_blk_scaled_mma
            if use_blk_scaled_mma:
                mma_prefix = [f"            const float* sA_blk_sc = reinterpret_cast<const float*>(sA + {sa_sc_off_v4});"] if eff_fwht64 else []
                mma_g = _emit_s8_blk64_scaled_mma_lines(
                    tm=1, tn=tn, bk_sub=bk_sub, row_v4=row_v4, swz_fn="sub4_swz",
                    blk_sc_loader=p1.w_blk_loader, nkb_expr="num_k_blks", k_tile_expr="(kt_start + step)",
                    a_blk_sc_sym="sA_blk_sc" if eff_fwht64 else "",
                    sb_sym="sB_scratch" if p1.stage_raw_b else "sB1", acc_sym="acc_g", single_row_a=True, indent="            ",
                )
                mma_u = _emit_s8_blk64_scaled_mma_lines(
                    tm=1, tn=tn, bk_sub=bk_sub, row_v4=row_v4, swz_fn="sub4_swz",
                    blk_sc_loader=p3.w_blk_loader, nkb_expr="num_k_blks", k_tile_expr="(kt_start + step)",
                    a_blk_sc_sym="sA_blk_sc" if eff_fwht64 else "",
                    sb_sym="sB_scratch" if p1.stage_raw_b else "sB3", acc_sym="acc_u", single_row_a=True, indent="            ",
                )
            else:
                mma_prefix = []
                mma_g = _emit_mma_inner_loop(
                    tm=1, tn=tn, k_per_stage=k_per_stage, row_v4=row_v4, swz_fn="sub4_swz",
                    mma_fn="mma_s8_m16n8k32", is_s8=True, sb_sym="sB_scratch" if p1.stage_raw_b else "sB1",
                    acc_sym="acc_g", single_row_a=True, indent="            ",
                )
                mma_u = _emit_mma_inner_loop(
                    tm=1, tn=tn, k_per_stage=k_per_stage, row_v4=row_v4, swz_fn="sub4_swz",
                    mma_fn="mma_s8_m16n8k32", is_s8=True, sb_sym="sB_scratch" if p1.stage_raw_b else "sB3",
                    acc_sym="acc_u", single_row_a=True, indent="            ",
                )
            wait_stmt = "        cp_async_wait<0>();" if estg == 2 else f"        if (step + {estg - 1} < n_kt) {{ cp_async_wait<{estg - 2}>(); }} else {{ cp_async_wait<0>(); }}"
            kloop_setup = [
                "    const int32_t num_k_blks = (K + 63) / 64;",
                "    const bool fast_a = ((K & 15) == 0) && ((reinterpret_cast<uintptr_t>(A) & 15ULL) == 0ULL);",
            ]
            if p1.stage_raw_b:
                kloop_body = [
                    "    auto ld_stg = [&](int stg, int k_tile) {",
                    f"        const int32_t k_off = k_tile * {ebk};",
                    f"        u128_t* sA = smem + stg * {stage_v4}, *sB1_raw = sA + {smem_a_v4}, *sB3_raw = sB1_raw + {smem_b_each_v4};",
                    *load_a, *p1.load_b_raw, *p3.load_b_raw,
                    "        cp_async_commit();",
                    "    };",
                    f"    for (int p_i = 0; p_i < {estg - 1}; ++p_i) if (p_i < n_kt) ld_stg(p_i, kt_start + p_i);",
                    "    for (int step = 0; step < n_kt; ++step) {",
                    wait_stmt,
                    f"        __syncthreads(); const int pf = step + {estg - 1}; if (pf < n_kt) ld_stg(pf % {estg}, kt_start + pf);",
                    f"        const u128_t* sA = smem + (step % {estg}) * {stage_v4}, *sB1_raw = sA + {smem_a_v4}, *sB3_raw = sB1_raw + {smem_b_each_v4};",
                    "        const int32_t k_tile = kt_start + step;",
                    *mma_prefix,
                    *p1.unpack_b,
                    "        __syncthreads();",
                    *mma_g,
                    "        __syncthreads();",
                    *p3.unpack_b,
                    "        __syncthreads();",
                    *mma_u,
                    "    }",
                ]
            else:
                kloop_body = [
                    "    auto ld_stg = [&](int stg, int k_tile) {",
                    f"        const int32_t k_off = k_tile * {ebk};",
                    f"        u128_t* sA = smem + stg * {stage_v4};",
                    *load_a,
                    "        cp_async_commit();",
                    "    };",
                    "    auto dec_b = [&](int stg, int k_tile) {",
                    f"        u128_t* sB1 = smem + stg * {stage_v4} + {smem_a_v4}, *sB3 = sB1 + {smem_b_each_v4};",
                    *p1.unpack_b,
                    *p3.unpack_b,
                    "    };",
                    f"    for (int p_i = 0; p_i < {estg - 1}; ++p_i) if (p_i < n_kt) {{ ld_stg(p_i, kt_start + p_i); dec_b(p_i, kt_start + p_i); }}",
                    "    for (int step = 0; step < n_kt; ++step) {",
                    wait_stmt,
                    f"        __syncthreads(); const int pf = step + {estg - 1}; if (pf < n_kt) ld_stg(pf % {estg}, kt_start + pf);",
                    f"        const u128_t* sA = smem + (step % {estg}) * {stage_v4}, *sB1 = sA + {smem_a_v4}, *sB3 = sB1 + {smem_b_each_v4};",
                    *mma_prefix,
                    *mma_g,
                    *mma_u,
                    f"        if (pf < n_kt) dec_b(pf % {estg}, kt_start + pf);",
                    "    }",
                ]
            extra_feats.extend([
                "mma:mma_s8_m16n8k32",
                *p1.dec_feats,
                *(["fwht64_act_no_i2f"] if eff_fwht64 else []),
                *([f"sparse_outlier_k{sparse_k}_overwrite"] if sparse_k > 0 else []),
            ])

    acc_g_e = (lambda i: f"sm120_i32_to_f32_no_i2f(acc_g[0][ni][{i}])") if acc_is_i32 else (lambda i: f"acc_g[0][ni][{i}]")
    acc_u_e = (lambda i: f"sm120_i32_to_f32_no_i2f(acc_u[0][ni][{i}])") if acc_is_i32 else (lambda i: f"acc_u[0][ni][{i}]")
    g1_m = f" * {g1_scale_sym}[0]" if g1_scale_sym else ""
    g3_m = f" * {g3_scale_sym}[0]" if g3_scale_sym else ""
    c1_m = lambda c: (f" * {c1_scale_sym}[{c}]" if c1_scale_sym else "")
    c3_m = lambda c: (f" * {c3_scale_sym}[{c}]" if c3_scale_sym else "")
    sp_ty = "int32_t" if acc_is_i32 else "float"
    sp_to_f = (lambda s: f"sm120_i32_to_f32_no_i2f({s})") if acc_is_i32 else (lambda s: s)
    acc_ty = "int32_t" if acc_is_i32 else "float"
    acc_zero_v = "0" if acc_is_i32 else "0.0f"

    if use_fast_dp4a:
        ep_store_no_sk = [
            "        const int32_t col = bn0 + r;",
            "        float am = 0.0f;",
            "        if (half == 0 && col < N) {",
            f"            const float v = sm120_f32_swiglu_clamped(acc_g_v * sa_row{g1_m}{c1_m('col')}, acc_u_v * sa_row{g3_m}{c3_m('col')}, kSwigluLimit);",
            "            tmp_f32[row_off + col] = v; am = fabsf(v);",
            "        }",
        ]
        ep_store_sk = [
            "        const int32_t col = bn0 + r;",
            "        if (half == 0 && col < N) { sp_buf[sp_g + col] = acc_g_v; sp_buf[sp_u + col] = acc_u_v; }",
        ]
        ep_pre_reduce = [
            "    cp_async_wait<0>();",
            "    __syncthreads();",
            "    float* sRedG = reinterpret_cast<float*>(smem);",
            "    float* sRedU = sRedG + 64;",
            "    if (half == 1) { sRedG[r] = acc_g_v; sRedU[r] = acc_u_v; }",
            "    __syncthreads();",
            "    if (half == 0) { acc_g_v += sRedG[r]; acc_u_v += sRedU[r]; }",
            "    __syncthreads();",
        ]
        acc_decls = ["    float acc_g_v = 0.0f, acc_u_v = 0.0f;"]
    else:
        ep_store_no_sk = [
            "        float am = 0.0f;",
            "        if (gid == 0) {",
            f"            #pragma unroll\n            for (int ni = 0; ni < {tn}; ++ni) {{",
            f"                const int32_t c0 = bn0 + wn_id * {tn * 8} + ni * 8 + t_id, c1 = c0 + 1;",
            f"                if (c0 < N) {{ const float v = sm120_f32_swiglu_clamped({acc_g_e(0)} * sa_row{g1_m}{c1_m('c0')}, {acc_u_e(0)} * sa_row{g3_m}{c3_m('c0')}, kSwigluLimit); tmp_f32[row_off + c0] = v; am = fmaxf(am, fabsf(v)); }}",
            f"                if (c1 < N) {{ const float v = sm120_f32_swiglu_clamped({acc_g_e(1)} * sa_row{g1_m}{c1_m('c1')}, {acc_u_e(1)} * sa_row{g3_m}{c3_m('c1')}, kSwigluLimit); tmp_f32[row_off + c1] = v; am = fmaxf(am, fabsf(v)); }}",
            "            }",
            "        }",
        ]
        ep_store_sk = [
            "        if (gid == 0) {",
            f"            #pragma unroll\n            for (int ni = 0; ni < {tn}; ++ni) {{",
            f"                const int32_t c0 = bn0 + wn_id * {tn * 8} + ni * 8 + t_id, c1 = c0 + 1;",
            "                if (c0 < N) { sp_buf[sp_g + c0] = acc_g[0][ni][0]; sp_buf[sp_u + c0] = acc_u[0][ni][0]; }",
            "                if (c1 < N) { sp_buf[sp_g + c1] = acc_g[0][ni][1]; sp_buf[sp_u + c1] = acc_u[0][ni][1]; }",
            "            }",
            "        }",
        ]
        ep_pre_reduce = [
            "    cp_async_wait<0>();",
            "    __syncthreads();",
        ]
        acc_decls = [
            f"    {acc_ty} acc_g[1][{tn}][4], acc_u[1][{tn}][4];",
            f"    #pragma unroll\n    for (int j = 0; j < {tn}; ++j) {{ acc_g[0][j][0]=acc_g[0][j][1]=acc_g[0][j][2]=acc_g[0][j][3]={acc_zero_v}; acc_u[0][j][0]=acc_u[0][j][1]=acc_u[0][j][2]=acc_u[0][j][3]={acc_zero_v}; }}",
        ]

    ep_lines = [
        *ep_pre_reduce,
        "    float* sWarpAmax = reinterpret_cast<float*>(smem);",
        "    uint32_t* sIsLast = reinterpret_cast<uint32_t*>(sWarpAmax + 8);",
        "    const int32_t t_id = (lane & 3) << 1; (void)t_id;",
        "    const int64_t row_off = static_cast<int64_t>(pair_id) * N;",
        f"    constexpr float kSwigluLimit = {lim_lit};",
        "    const float sa_row = A_row_scale[m_tok];",
        "    if (eff_sk <= 1) {",
        *ep_store_no_sk,
        "        am = sm120_warp_reduce_max(am);",
        "        if (lane == 0) sWarpAmax[wid] = am;",
        "        __syncthreads();",
        "        if (tid == 0) {",
        "            const float tm = fmaxf(fmaxf(sWarpAmax[0], sWarpAmax[1]), fmaxf(sWarpAmax[2], sWarpAmax[3]));",
        "            if (tm > 0.0f) atomicMax(&tmp_amax_u32[pair_id], __float_as_uint(tm));",
        "        }",
        "    } else {",
        f"        {sp_ty}* sp_buf = reinterpret_cast<{sp_ty}*>(tmp_split);",
        "        const int64_t plane = static_cast<int64_t>(n_pairs) * N;",
        "        const int64_t sp_g = static_cast<int64_t>(sp * 2) * plane + row_off, sp_u = sp_g + plane;",
        *ep_store_sk,
        "        __syncthreads();",
        f"        const int32_t g_n_ctas = (N + {ebn - 1}) / {ebn};",
        "        const int32_t tile_id = pair_id * g_n_ctas + static_cast<int32_t>(blockIdx.x);",
        "        if (tid == 0) {",
        "            const uint32_t prev_sp = sm120_atom_add_acq_rel_gpu_u32(&tmp_split_done[tile_id], 1U);",
        "            sIsLast[1] = (prev_sp + 1U == static_cast<uint32_t>(eff_sk)) ? 1U : 0U;",
        "        }",
        "        __syncthreads();",
        "        if (sIsLast[1] == 0U) return;",
        "        if (tid == 0) tmp_split_done[tile_id] = 0U;",
        f"        const int32_t tile_cols = min({ebn}, N - bn0);",
        "        float my_a = 0.0f;",
        "        if (tid < tile_cols) {",
        "            const int32_t c = bn0 + tid;",
        f"            {sp_ty} sg = 0, su = 0;",
        "            for (int32_t sp_i = 0; sp_i < eff_sk; ++sp_i) { const int64_t b = static_cast<int64_t>(sp_i * 2) * plane + row_off + c; sg += sp_buf[b]; su += sp_buf[b + plane]; }",
        f"            const float gv = {sp_to_f('sg')} * sa_row{g1_m}{c1_m('c')};",
        f"            const float uv = {sp_to_f('su')} * sa_row{g3_m}{c3_m('c')};",
        "            const float v = sm120_f32_swiglu_clamped(gv, uv, kSwigluLimit);",
        "            tmp_f32[row_off + c] = v; my_a = fabsf(v);",
        "        }",
        "        my_a = sm120_warp_reduce_max(my_a);",
        "        if (lane == 0) sWarpAmax[wid] = my_a;",
        "        __syncthreads();",
        "        if (tid == 0) {",
        "            const float tm = fmaxf(fmaxf(sWarpAmax[0], sWarpAmax[1]), fmaxf(sWarpAmax[2], sWarpAmax[3]));",
        "            if (tm > 0.0f) atomicMax(&tmp_amax_u32[pair_id], __float_as_uint(tm));",
        "        }",
        "    }",
        "    __syncthreads();",
        "    if (tid == 0) {",
        f"        const uint32_t expected = static_cast<uint32_t>((N + {ebn - 1}) / {ebn});",
        "        const uint32_t prev = sm120_atom_add_acq_rel_gpu_u32(&tmp_done[pair_id], 1U);",
        "        sIsLast[0] = (prev + 1U == expected) ? 1U : 0U;",
        "    }",
        "    __syncthreads();",
        "    if (sIsLast[0] != 0U) {",
        "        if (tid == 0) { sIsLast[2] = tmp_amax_u32[pair_id]; tmp_amax_u32[pair_id] = 0U; tmp_done[pair_id] = 0U; }",
        "        __syncthreads();",
        "        float o_sc = 1.0f, inv_sc = 0.0f;",
        "        sm120_ue8m0_dyadic_scale_from_amax_u32(sIsLast[2], o_sc, inv_sc);",
        "        if (tid == 0) O_row_scale[pair_id] = o_sc;",
        "        const bool vec4_ok = ((N & 3) == 0) && ((reinterpret_cast<uintptr_t>(O_i8 + row_off) & 3ULL) == 0ULL) && ((reinterpret_cast<uintptr_t>(tmp_f32 + row_off) & 15ULL) == 0ULL);",
        "        if (vec4_ok) {",
        "            const int32_t n4 = N >> 2;",
        "            const float4* src4 = reinterpret_cast<const float4*>(tmp_f32 + row_off);",
        "            uint32_t* dst4 = reinterpret_cast<uint32_t*>(O_i8 + row_off);",
        f"            for (int32_t c4 = tid; c4 < n4; c4 += {threads}) {{",
        "                const float4 vf = src4[c4];",
        "                dst4[c4] = sm120_f32x4_sr_to_i8x4_no_f2i(vf.x * inv_sc, vf.y * inv_sc, vf.z * inv_sc, vf.w * inv_sc, prng_seed, static_cast<uint32_t>(row_off + (c4 << 2)));",
        "            }",
        "        } else {",
        f"            for (int32_t c = tid; c < N; c += {threads}) {{",
        "                const float v = tmp_f32[row_off + c] * inv_sc;",
        "                O_i8[row_off + c] = sm120_f32_sr_to_i8_no_f2i(v, sm120_sr_hash_u32(prng_seed, static_cast<uint32_t>(row_off + c)));",
        "            }",
        "        }",
        "    }",
    ]

    params: list[tuple[str, str, str]] = [
        ("const int8_t* __restrict__ A", "A", "ptr"),
        ("const float* __restrict__ A_row_scale", "A_row_scale", "ptr"),
        ("const int32_t* __restrict__ topk_indices", "topk_indices", "ptr"),
        ("const int32_t* __restrict__ expert_to_slot", "expert_to_slot", "ptr"),
        *w_params,
        ("int8_t* __restrict__ O_i8", "O_i8", "ptr"),
        ("float* __restrict__ O_row_scale", "O_row_scale", "ptr"),
        ("float* __restrict__ tmp_f32", "tmp_f32", "ptr"),
        ("uint32_t* __restrict__ tmp_amax_u32", "tmp_amax_u32", "ptr"),
        ("uint32_t* __restrict__ tmp_done", "tmp_done", "ptr"),
        ("float* __restrict__ tmp_split", "tmp_split", "ptr"),
        ("uint32_t* __restrict__ tmp_split_done", "tmp_split_done", "ptr"),
        ("int32_t M", "M", "i32"),
        ("int32_t K_top", "K_top", "i32"),
        ("int32_t N", "N", "i32"),
        ("int32_t K", "K", "i32"),
        ("int32_t n_experts", "n_experts", "i32"),
        ("int32_t rank_expert_start", "rank_expert_start", "i32"),
        ("int32_t rank_expert_end", "rank_expert_end", "i32"),
        ("int32_t split_k", "split_k", "i32"),
        ("uint32_t prng_seed", "prng_seed", "u32"),
    ]
    body = [
        "    extern __shared__ u128_t smem[];",
        *smem_decls,
        "    const int32_t tid = static_cast<int32_t>(threadIdx.x), wid = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3;",
        "    (void)gid; (void)tid4;",
        f"    const int32_t wm_id = 0, wn_id = wid; (void)wm_id; (void)wn_id;",
        f"    const int32_t bn0 = static_cast<int32_t>(blockIdx.x) * {ebn};",
        "    const int32_t pair_id = static_cast<int32_t>(blockIdx.y);",
        "    const int32_t n_pairs = M * K_top;",
        "    const int32_t eff_sk = (split_k > 1) ? split_k : 1;",
        "    const int32_t sp = static_cast<int32_t>(blockIdx.z);",
        "    if (pair_id >= n_pairs || bn0 >= N || sp >= eff_sk) return;",
        "    const int32_t eid = topk_indices[pair_id];",
        "    const bool is_local = (eid >= rank_expert_start && eid < rank_expert_end && eid >= 0 && eid < n_experts);",
        "    const int32_t slot = is_local ? expert_to_slot[eid] : -1;",
        "    if (slot < 0) {",
        "        if (blockIdx.x == 0 && sp == 0 && tid == 0) O_row_scale[pair_id] = 0.0f;",
        "        return;",
        "    }",
        "    const int32_t m_tok = pair_id / K_top;",
        *slot_ptr_lines,
        f"    const int32_t total_kt = (K + {ebk - 1}) / {ebk};",
        "    const int32_t kt_per = (total_kt + eff_sk - 1) / eff_sk;",
        "    const int32_t kt_start = min(total_kt, sp * kt_per), kt_end = min(total_kt, kt_start + kt_per), n_kt = kt_end - kt_start;",
        *kloop_setup,
        *lut_lines,
        *acc_decls,
        *kloop_body,
        *ep_lines,
    ]
    kname = sanitize_ident(
        kernel_name or f"sm120_moe_grouped_w13_swiglu_{codec_label}_{lim_tag}_n{ebn}k{ebk}s{estg}"
    )
    return _emit_tc_kernel(
        kname=kname,
        helpers=helpers,
        params=params,
        body_stmts=body,
        program_kind="tc_moe_grouped_w13_swiglu",
        monoid_kind=MonoidKind.SUM,
        tile_config=(
            ("bn", ebn), ("bk", ebk), ("stages", estg),
            ("weight_kind", wk), ("swiglu_limit", lim_f),
            ("fwht64_act", eff_fwht64), ("sparse_k", sparse_k),
            ("copacked", bool(copacked and wk == "sub4")),
        ),
        epilogue_ops=(),
        threads=threads,
        smem_bytes=smem_bytes,
        features=[
            "grouped_indirect_moe",
            "zero_cpu_sync",
            "cuda_graph_capturable",
            "single_row_broadcast_sA",
            "fused_w13_swiglu",
            "dyadic_4xi8_swar_epilogue",
            *extra_feats,
            *lut_feats,
        ],
        stage_role=StageRole.TC_GEMM,
        output_param_names=("O_i8", "O_row_scale"),
        weight_param_names=tuple(pn for _, pn, ct in w_params if ct == "ptr"),
        launch_bounds=threads,
    )


def run_sm120_moe_grouped_w13_swiglu(
    compiled: Sm120CompiledKernel,
    *,
    a_i8: Any,
    a_row_scale: Any,
    topk_indices: Any,
    expert_to_slot: Any = None,
    n_dim: int,
    k_dim: int,
    slab: Any = None,
    w1_data: Any = None,
    w1_scale: Any = None,
    w3_data: Any = None,
    w3_scale: Any = None,
    w1_streams: Mapping[str, Any] | None = None,
    w3_streams: Mapping[str, Any] | None = None,
    slot_stride_bytes: int | Mapping[str, int] | None = None,
    rank_expert_start: int = 0,
    rank_expert_end: int | None = None,
    split_k: int | None = None,
    prng_seed: int = 0x12345678,
    workspace: Sm120WireGemmWorkspace | None = None,
    out: Any = None,
    out_scale: Any = None,
) -> tuple[Any, Any]:
    """Launch compiled ``emit_sm120_moe_grouped_w13_swiglu_cuda`` with ZERO CPU sync (100% CUDA-Graph capturable)."""
    import torch

    if slab is not None:
        sl = getattr(slab, "slab", slab)
        if expert_to_slot is None:
            expert_to_slot = sl.expert_to_slot
        if slot_stride_bytes is None:
            slot_stride_bytes = int(sl.slot_stride_bytes)
        if w1_data is None and getattr(sl, "w1_base_ptr", 0):
            w1_data = int(sl.w1_base_ptr)
        if w1_scale is None and getattr(sl, "w1_scale_base_ptr", 0):
            w1_scale = int(sl.w1_scale_base_ptr)
        if w3_data is None and getattr(sl, "w3_base_ptr", 0):
            w3_data = int(sl.w3_base_ptr)
        if w3_scale is None and getattr(sl, "w3_scale_base_ptr", 0):
            w3_scale = int(sl.w3_scale_base_ptr)
        if w1_streams is None and getattr(sl, "w1_stream_ptrs", None):
            w1_streams = sl.w1_stream_ptrs
        if w3_streams is None and getattr(sl, "w3_stream_ptrs", None):
            w3_streams = sl.w3_stream_ptrs
    if expert_to_slot is None:
        raise ValueError("expert_to_slot (or slab with .expert_to_slot) is required")

    dev_idx = _require_sm120_torch_device(a_i8.device)
    dev = torch.device("cuda", dev_idx)
    a_c = a_i8.contiguous()
    sc_c = a_row_scale.contiguous()
    idx_c = topk_indices.contiguous()
    ets_c = expert_to_slot.contiguous()
    if a_c.dtype != torch.int8 or sc_c.dtype != torch.float32:
        raise ValueError(f"Expected int8 a_i8 & float32 a_row_scale, got {a_c.dtype}, {sc_c.dtype}")
    if idx_c.dtype != torch.int32 or ets_c.dtype != torch.int32:
        raise ValueError(f"Expected int32 topk_indices & expert_to_slot, got {idx_c.dtype}, {ets_c.dtype}")
    if idx_c.ndim != 2:
        raise ValueError(f"Expected 2D [M, K_top] topk_indices, got {tuple(idx_c.shape)}")

    m, k_top = int(idx_c.size(0)), int(idx_c.size(1))
    n_i, k_i = int(n_dim), int(k_dim)
    if "w1_copack_base" in compiled.source.param_names and ((n_i % 64) != 0 or (k_i % 64) != 0):
        raise ValueError(
            f"copacked_64x64_v1 requires N and K to be multiples of 64, got N={n_i}, K={k_i}"
        )
    n_experts = int(ets_c.numel())
    r_start = int(rank_expert_start)
    r_end = n_experts if rank_expert_end is None else int(rank_expert_end)
    n_pairs = m * k_top

    bn = _tile_dim_from_compiled(compiled, "bn", 64)
    bk = _tile_dim_from_compiled(compiled, "bk", 64)
    g_n = (n_i + bn - 1) // bn
    eff_sk = _choose_sm120_decode_split_k(
        m=1, n_g=n_i, k_g=k_i, groups=max(1, n_pairs if (r_end - r_start) >= n_experts else max(1, (n_pairs * (r_end - r_start) + n_experts - 1) // max(1, n_experts))),
        bn=bn, bk=bk, split_k=split_k,
    )

    o_t = torch.empty((m, k_top, n_i), dtype=torch.int8, device=dev) if out is None else out
    os_t = torch.empty((m, k_top), dtype=torch.float32, device=dev) if out_scale is None else out_scale
    if n_pairs == 0 or n_i == 0:
        return o_t, os_t

    ws = _get_wire_workspace(dev, workspace)
    tmp_f32_p, tmp_amax_p, tmp_done_p, tmp_sp_p, tmp_spd_p = ws.ensure_splitk(
        n_pairs, n_i, n_pairs, g_n, 1, eff_sk, need_wire=True,
        split_planes=(2 * eff_sk) if eff_sk > 1 else 1,
        split_done_tiles=(n_pairs * g_n) if eff_sk > 1 else None,
    )

    wk = next((str(v) for k, v in compiled.source.tile_config if k == "weight_kind"), "mxfp4")
    ptr_map: dict[str, tuple[int, int]] = {}
    if wk == "mxfp4":
        for nm, val in (("W1_data", w1_data), ("W1_scale", w1_scale), ("W3_data", w3_data), ("W3_scale", w3_scale)):
            if val is None:
                raise ValueError(f"weight_kind='mxfp4' requires {nm}")
            ptr_map[nm] = _resolve_grouped_ptr_and_stride(val, nm, slot_stride_bytes)
    else:
        if w1_streams is None or w3_streams is None:
            raise ValueError("weight_kind='sub4' requires w1_streams and w3_streams")
        for pfx, smap in (("w1_", w1_streams), ("w3_", w3_streams)):
            for sk, val in smap.items():
                ptr_map[f"{pfx}{sk}"] = _resolve_grouped_ptr_and_stride(val, f"{pfx}{sk}", slot_stride_bytes)

    args: list[Any] = []
    for pn in compiled.source.param_names:
        if pn == "A":
            args.append(int(a_c.data_ptr()))
        elif pn == "A_row_scale":
            args.append(int(sc_c.data_ptr()))
        elif pn == "topk_indices":
            args.append(int(idx_c.data_ptr()))
        elif pn == "expert_to_slot":
            args.append(int(ets_c.data_ptr()))
        elif pn.endswith("_base") and pn[:-5] in ptr_map:
            args.append(ptr_map[pn[:-5]][0])
        elif pn.endswith("_stride") and pn[:-7] in ptr_map:
            args.append(ptr_map[pn[:-7]][1])
        elif pn == "O_i8":
            args.append(int(o_t.data_ptr()))
        elif pn == "O_row_scale":
            args.append(int(os_t.data_ptr()))
        elif pn == "tmp_f32":
            args.append(tmp_f32_p)
        elif pn == "tmp_amax_u32":
            args.append(tmp_amax_p)
        elif pn == "tmp_done":
            args.append(tmp_done_p)
        elif pn == "tmp_split":
            args.append(tmp_sp_p)
        elif pn == "tmp_split_done":
            args.append(tmp_spd_p)
        elif pn == "M":
            args.append(m)
        elif pn == "K_top":
            args.append(k_top)
        elif pn == "N":
            args.append(n_i)
        elif pn == "K":
            args.append(k_i)
        elif pn == "n_experts":
            args.append(n_experts)
        elif pn == "rank_expert_start":
            args.append(r_start)
        elif pn == "rank_expert_end":
            args.append(r_end)
        elif pn == "split_k":
            args.append(eff_sk)
        elif pn == "prng_seed":
            args.append(int(prng_seed) & 0xFFFFFFFF)
        else:
            raise RuntimeError(f"Unsupported parameter {pn!r} in {compiled.source.kernel_name!r}")

    with torch.cuda.device(dev):
        compiled.launch((g_n, n_pairs, eff_sk), args, stream=torch.cuda.current_stream(dev).cuda_stream)
    return o_t, os_t


def emit_sm120_moe_grouped_w2_reduce_cuda(
    weight_kind: str = "mxfp4",
    *,
    weight_codec: CodecExpr | None = None,
    out_mode: str = "i8",
    fwht64_act: bool = False,
    fwht64_rad_mask: int | None = None,
    w_scale_row_block: int = 1,
    bn: int = 64,
    bk: int = 64,
    stages: int | None = None,
    copacked: bool = False,
    kernel_name: str | None = None,
) -> Sm120JitKernelSource:
    """Emit zero-CPU-sync, CUDA-Graph-capturable SM 120 grouped indirect MoE ``w2 + weighted reduce`` kernel (Launch 2 of 2).

    Computes ``y[m] = sum_{tk in local(m)} topk_weights[m, tk] * (mid[m, tk] @ w2[slot]^T) (+ optional shared_i8[m])``
    across all active local experts and tokens in ONE launch, emitting ``INT8`` wire ``(y_i8, y_sc)`` (or ``f32``/``bf16``)
    with zero CPU sync, zero float atomics, and safe zero output even when 0 experts are local to this EP rank.
    """
    wk = str(weight_kind).strip().lower()
    if wk not in ("mxfp4", "sub4"):
        raise NotImplementedError(f"TODO: SM 120 emit_sm120_moe_grouped_w2_reduce_cuda unsupported weight_kind={weight_kind!r}")
    if out_mode not in ("i8", "f32", "bf16"):
        raise NotImplementedError(f"TODO: SM 120 emit_sm120_moe_grouped_w2_reduce_cuda unsupported out_mode={out_mode!r}")
    if wk == "sub4" and weight_codec is None:
        raise ValueError("weight_kind='sub4' requires an explicit weight_codec: CodecExpr")
    eff_stages = (3 if (copacked and wk == "sub4") else 2) if stages is None else int(stages)
    _, ebn, ebk, estg, wm, wn, tm, tn = _validate_wire_gemm_tile(16, bn, bk, eff_stages)
    threads = wm * wn * 32
    total_warps = wm * wn
    k_per_stage = ebk // 32
    bk_sub = ebk // 64
    row_v4_a = ebk // 16

    helpers: list[str] = [TC_NVRTC_PRELUDE]
    lut_lines: list[str] = []
    lut_smem = 0
    lut_feats: list[str] = []
    w_params: list[tuple[str, str, str]] = []
    slot_ptr_lines: list[str] = []
    extra_feats: list[str] = []
    acc_is_i32 = False
    use_fast_dp4a = False
    c2_scale_sym = ""
    g2_scale_sym = ""
    codec_label = wk
    eff_fwht64 = False
    sparse_k = 0

    if wk == "mxfp4":
        eff_wsrb = int(w_scale_row_block)
        if eff_wsrb not in (1, 32, 64, 128):
            raise ValueError(f"w_scale_row_block must be one of (1, 32, 64, 128), got {eff_wsrb}")
        row_v4_b = ebk // 32
        smem_a_v4 = row_v4_a
        smem_b_v4 = ebn * row_v4_b
        sfb_v4 = (ebn * k_per_stage + 3) // 4
        stage_v4 = smem_a_v4 + smem_b_v4 + sfb_v4
        pipe_bytes = estg * stage_v4 * 16
        smem_bytes = max(pipe_bytes, 64)
        helpers.extend([
            f"__device__ __forceinline__ int gw2_swz_b4(int r, int c16) {{ return c16 ^ (r & {row_v4_b - 1}); }}",
            _MXFP4_MMA_HELPER,
        ])
        w_params, slot_ptr_lines = _make_slot_stride_params([
            ("const uint8_t* __restrict__ W2_data", "W2_data", "ptr"),
            ("const uint8_t* __restrict__ W2_scale", "W2_scale", "ptr"),
        ])
        sf_row_expr = "gr" if eff_wsrb == 1 else (f"(gr >> {eff_wsrb.bit_length() - 1})" if (eff_wsrb & (eff_wsrb - 1)) == 0 else f"(gr / {eff_wsrb})")
        ld_a = _emit_single_row_a_load(
            kind="mxfp4", row_v4_a=row_v4_a, bk_sub=bk_sub, fwht64_act=False,
            rad_mask=0, sa_sc_off_v4=0, a_row_expr="pair_id", indent="        ",
        )
        ld_b = [
            f"        #pragma unroll\n        for (int idx = tid; idx < {smem_b_v4}; idx += {threads}) {{",
            f"            const int r = idx / {row_v4_b}, c16 = idx - r * {row_v4_b}, gr = bn0 + r, gc_b = (k_off >> 1) + (c16 << 4);",
            f"            u128_t* dst_p = sB + r * {row_v4_b} + gw2_swz_b4(r, c16);",
            "            const uint8_t* src_p = W2_data + static_cast<int64_t>(gr) * k_half + gc_b;",
            "            if (fast_b && gr < N && gc_b + 15 < k_half) cp_async_16B(dst_p, src_p);",
            "            else if (gr < N && gc_b < k_half) cp_async_16B_zfill_u32(cvta_shared_u32(dst_p), src_p, min(16, k_half - gc_b));",
            "            else cp_async_16B_zfill_u32(cvta_shared_u32(dst_p), W2_data, 0);",
            "        }",
            f"        for (int r = tid; r < {ebn}; r += {threads}) {{",
            "            const int gr = bn0 + r, sc0 = k_off >> 5;",
            f"            const int sf_r = {sf_row_expr};",
            "            const uint8_t* sp_p = W2_scale + static_cast<int64_t>(sf_r) * sf_cols + sc0;",
            f"            #pragma unroll\n            for (int ks = 0; ks < {k_per_stage}; ++ks) sSFB[r * {k_per_stage} + ks] = (gr < N && sc0 + ks < sf_cols) ? static_cast<uint32_t>(sp_p[ks]) : 127U;",
            "        }",
        ]
        mma_lines = [
            f"        #pragma unroll\n        for (int kk = 0; kk < {k_per_stage}; ++kk) {{",
            "            uint32_t ra0, ra1, ra2, ra3;",
            "            ldmatrix_x4(ra0, ra1, ra2, ra3, sA + kk * 2 + ((lane >> 4) & 1));",
            f"            #pragma unroll\n            for (int ni = 0; ni < {tn}; ++ni) {{",
            f"                const int br = wn_id * {tn * 8} + ni * 8 + gid;",
            f"                const uint16_t* bp = reinterpret_cast<const uint16_t*>(sB + br * {row_v4_b} + gw2_swz_b4(br, kk));",
            "                const uint32_t b0 = sm120_e2m1x4_packed16_to_mxf8f6f4_b32(bp[tid4]);",
            "                const uint32_t b1 = sm120_e2m1x4_packed16_to_mxf8f6f4_b32(bp[4 + tid4]);",
            f"                const uint32_t sfb = sSFB[br * {k_per_stage} + kk];",
            "                mma_mxf4_e4m3_e2m1_m16n8k32(acc[0][ni][0], acc[0][ni][1], acc[0][ni][2], acc[0][ni][3], ra0, ra1, ra2, ra3, b0, b1, 127U, sfb);",
            "            }",
            "        }",
        ]
        wait_stmt = "        cp_async_wait<0>();" if estg == 2 else f"        if (step + {estg - 1} < n_kt) {{ cp_async_wait<{estg - 2}>(); }} else {{ cp_async_wait<0>(); }}"
        kloop_setup = [
            f"        const int32_t sf_cols = (K + 31) >> 5, n_sf_rows = (N + {eff_wsrb - 1}) / {eff_wsrb}, k_half = K >> 1; (void)n_sf_rows;",
            "        const bool fast_a = ((K & 15) == 0) && ((reinterpret_cast<uintptr_t>(A) & 15ULL) == 0ULL);",
            "        const bool fast_b = ((k_half & 15) == 0) && ((reinterpret_cast<uintptr_t>(W2_data) & 15ULL) == 0ULL);",
        ]
        kloop_body = [
            "        auto ld_stg = [&](int stg, int k_tile) {",
            f"            const int32_t k_off = k_tile * {ebk};",
            f"            u128_t* sA = smem + stg * {stage_v4}, *sB = sA + {smem_a_v4};",
            f"            uint32_t* sSFB = reinterpret_cast<uint32_t*>(sB + {smem_b_v4});",
            *ld_a, *ld_b,
            "            cp_async_commit();",
            "        };",
            f"        for (int p_i = 0; p_i < {estg - 1}; ++p_i) if (p_i < n_kt) ld_stg(p_i, kt_start + p_i);",
            "        for (int step = 0; step < n_kt; ++step) {",
            wait_stmt,
            f"            __syncthreads(); const int pf = step + {estg - 1}; if (pf < n_kt) ld_stg(pf % {estg}, kt_start + pf);",
            f"            const u128_t* sA = smem + (step % {estg}) * {stage_v4}, *sB = sA + {smem_a_v4};",
            f"            const uint32_t* sSFB = reinterpret_cast<const uint32_t*>(sB + {smem_b_v4});",
            *mma_lines,
            "        }",
        ]
        smem_decls: list[str] = []
        extra_feats.append("mma:mma_mxf4_e4m3_e2m1_m16n8k32")
    else:
        assert weight_codec is not None
        bulk_codec, eff_fwht64, eff_rad_mask, sparse_k = _peel_sub4_wire_codec(
            weight_codec, fwht64_act=fwht64_act, fwht64_rad_mask=fwht64_rad_mask,
        )
        fast_spec = (
            _try_describe_fast_sub4(
                weight_codec, fwht64_act=fwht64_act, fwht64_rad_mask=fwht64_rad_mask, copacked=copacked,
            )
            if ebn == 64 else None
        )
        if copacked and fast_spec is None:
            raise NotImplementedError(
                f"TODO: SM 120 emit_sm120_moe_grouped_w2_reduce_cuda copacked=True requires bn=64 and trit5/lut2b/lut3b/swar_tans, got bn={ebn}, codec={weight_codec!r}"
            )
        cop_tag = "_copack" if copacked else ""
        codec_label = f"sub4_{weight_codec.label()}" + ("_fwht64" if eff_fwht64 else "") + cop_tag
        row_v4 = ebk // 16
        smem_a_v4 = row_v4
        smem_b_v4 = ebn * row_v4
        if fast_spec is not None:
            use_fast_dp4a = True
            s2 = _setup_fast_sub4_proj(
                fast_spec, proj_prefix="w2_", copacked=copacked, s_lut_base_expr="s_lut_base",
                threads=threads, slot_stride_mode=True, init_shared_t5_lut=True,
            )
            w_params = s2.params
            slot_ptr_lines = s2.slot_ptr_lines
            c2_scale_sym = s2.row_scale_sym
            smem_b_stage_v4 = fast_spec.tile_v4 * bk_sub
            smem_asc_v4 = 1 if eff_fwht64 else 0
            sa_sc_off_v4 = smem_a_v4 + smem_b_stage_v4
            stage_v4 = sa_sc_off_v4 + smem_asc_v4
            pipe_bytes = stage_v4 * 16 * estg
            lut_off_v4 = pipe_bytes // 16
            lut_smem = s2.lut_smem
            smem_bytes = max(pipe_bytes + lut_smem, 320)
            smem_decls = [
                *([f"    u128_t* s_lut_base = smem + {lut_off_v4};"] if s2.lut_smem else []),
            ]
            lut_lines = s2.lut_lines
            lut_feats = s2.lut_feats
            load_a = _emit_single_row_a_load(
                kind="sub4", row_v4_a=row_v4, bk_sub=bk_sub, fwht64_act=eff_fwht64,
                rad_mask=eff_rad_mask, sa_sc_off_v4=sa_sc_off_v4, a_row_expr="pair_id", indent="            ",
            )
            load_b2 = _emit_fast_sub4_load_raw_tile(
                fast_spec, proj_prefix="w2_", copacked=copacked, s_raw_sym="sB_raw",
                bk_sub=bk_sub, threads=threads, indent="            ",
            )
            s_asc_sym = "sA_blk_sc" if eff_fwht64 else ""
            asc_decl = [f"            const float* sA_blk_sc = reinterpret_cast<const float*>(sA + {sa_sc_off_v4});"] if eff_fwht64 else []
            dp4a_v = _emit_fast_sub4_dp4a_proj(
                fast_spec, s_raw_sym="sB_raw", s_a_sym="sA", s_asc_sym=s_asc_sym,
                acc_expr="acc_v", lut_syms=s2.lut_syms, bk_sub=bk_sub, m_mode="single", indent="            ",
            )
            wait_stmt = "            cp_async_wait<0>();" if estg == 2 else f"            if (step + {estg - 1} < n_kt) {{ cp_async_wait<{estg - 2}>(); }} else {{ cp_async_wait<0>(); }}"
            kloop_setup = [
                "        const int32_t num_k_blks = (K + 63) / 64;",
                "        const bool fast_a = ((K & 15) == 0) && ((reinterpret_cast<uintptr_t>(A) & 15ULL) == 0ULL);",
                "        const int32_t r = ((wid >> 1) << 5) + lane, half = wid & 1;",
            ]
            kloop_body = [
                "        auto ld_stg = [&](int stg, int k_tile) {",
                f"            const int32_t k_off = k_tile * {ebk};",
                f"            u128_t* sA = smem + stg * {stage_v4}, *sB_raw = sA + {smem_a_v4};",
                *load_a, *load_b2,
                "            cp_async_commit();",
                "        };",
                f"        for (int p_i = 0; p_i < {estg - 1}; ++p_i) if (p_i < n_kt) ld_stg(p_i, kt_start + p_i);",
                "        for (int step = 0; step < n_kt; ++step) {",
                wait_stmt,
                f"            __syncthreads(); const int pf = step + {estg - 1}; if (pf < n_kt) ld_stg(pf % {estg}, kt_start + pf);",
                f"            const u128_t* sA = smem + (step % {estg}) * {stage_v4}, *sB_raw = sA + {smem_a_v4};",
                *asc_decl,
                *dp4a_v,
                "        }",
            ]
            extra_feats.extend([
                "dp4a_warp_parallel_grouped",
                "reg_direct_sub4_no_sb",
                *s2.dec_feats,
                *(["fwht64_act_no_i2f"] if eff_fwht64 else []),
                *([f"sparse_outlier_k{sparse_k}_branchless"] if sparse_k > 0 else []),
            ])
        else:
            dec_fn_nm = sanitize_ident(f"gw2_dec_{weight_codec.label()}")
            p2 = _plan_sub4_proj_decode(
                bulk_codec=bulk_codec, sparse_k=sparse_k, proj_prefix="w2_",
                sb_sym="sB", sb_raw_sym="sB_raw", s_lut_base_expr="s_lut_base", swz_fn="sub4_swz",
                bn=ebn, row_v4=row_v4, bk_sub=bk_sub, threads=threads, total_warps=total_warps,
                dec_fn_name=dec_fn_nm, include_shared_helper=True, slot_stride_mode=True,
            )
            if p2.stage_raw_b:
                p2 = _plan_sub4_proj_decode(
                    bulk_codec=bulk_codec, sparse_k=sparse_k, proj_prefix="w2_",
                    sb_sym="sB_scratch", sb_raw_sym="sB_raw", s_lut_base_expr="s_lut_base", swz_fn="sub4_swz",
                    bn=ebn, row_v4=row_v4, bk_sub=bk_sub, threads=threads, total_warps=total_warps,
                    dec_fn_name=dec_fn_nm, include_shared_helper=True, slot_stride_mode=True,
                )
            swz_src = f"__device__ __forceinline__ int sub4_swz(int r, int c16) {{ return c16 ^ (r & {row_v4 - 1}); }}"
            helpers.extend([swz_src, _S8_MMA_HELPER, *p2.helpers])
            w_params = p2.params
            slot_ptr_lines = p2.slot_ptr_lines
            c2_scale_sym, g2_scale_sym = p2.row_scale_sym, p2.gscale_sym
            smem_b_stage_v4 = p2.smem_braw_v4 if p2.stage_raw_b else smem_b_v4
            smem_asc_v4 = 1 if eff_fwht64 else 0
            sa_sc_off_v4 = smem_a_v4 + smem_b_stage_v4
            stage_v4 = sa_sc_off_v4 + smem_asc_v4
            pipe_bytes = stage_v4 * 16 * estg
            scratch_bytes = (smem_b_v4 * 16) if p2.stage_raw_b else 0
            lut_off_v4 = (pipe_bytes + scratch_bytes) // 16
            lut_smem = p2.lut_smem
            smem_bytes = max(pipe_bytes + scratch_bytes + lut_smem, 64)
            smem_decls = [
                *([f"    u128_t* sB_scratch = smem + {pipe_bytes // 16};"] if p2.stage_raw_b else []),
                *([f"    u128_t* s_lut_base = smem + {lut_off_v4};"] if p2.lut_smem else []),
            ]
            lut_lines = p2.lut_lines
            lut_feats = p2.lut_feats
            load_a = _emit_single_row_a_load(
                kind="sub4", row_v4_a=row_v4, bk_sub=bk_sub, fwht64_act=eff_fwht64,
                rad_mask=eff_rad_mask, sa_sc_off_v4=sa_sc_off_v4, a_row_expr="pair_id", indent="            ",
            )
            use_blk_scaled_mma = (p2.w_blk_loader is not None) or eff_fwht64
            acc_is_i32 = not use_blk_scaled_mma
            if use_blk_scaled_mma:
                mma_prefix = [f"            const float* sA_blk_sc = reinterpret_cast<const float*>(sA + {sa_sc_off_v4});"] if eff_fwht64 else []
                mma_lines = [
                    *mma_prefix,
                    *_emit_s8_blk64_scaled_mma_lines(
                        tm=1, tn=tn, bk_sub=bk_sub, row_v4=row_v4, swz_fn="sub4_swz",
                        blk_sc_loader=p2.w_blk_loader, nkb_expr="num_k_blks", k_tile_expr="(kt_start + step)",
                        a_blk_sc_sym="sA_blk_sc" if eff_fwht64 else "",
                        sb_sym="sB_scratch" if p2.stage_raw_b else "sB", acc_sym="acc", single_row_a=True, indent="            ",
                    ),
                ]
            else:
                mma_lines = _emit_mma_inner_loop(
                    tm=1, tn=tn, k_per_stage=k_per_stage, row_v4=row_v4, swz_fn="sub4_swz",
                    mma_fn="mma_s8_m16n8k32", is_s8=True, sb_sym="sB_scratch" if p2.stage_raw_b else "sB",
                    acc_sym="acc", single_row_a=True, indent="            ",
                )
            wait_stmt = "            cp_async_wait<0>();" if estg == 2 else f"            if (step + {estg - 1} < n_kt) {{ cp_async_wait<{estg - 2}>(); }} else {{ cp_async_wait<0>(); }}"
            kloop_setup = [
                "        const int32_t num_k_blks = (K + 63) / 64;",
                "        const bool fast_a = ((K & 15) == 0) && ((reinterpret_cast<uintptr_t>(A) & 15ULL) == 0ULL);",
            ]
            if p2.stage_raw_b:
                kloop_body = [
                    "        auto ld_stg = [&](int stg, int k_tile) {",
                    f"            const int32_t k_off = k_tile * {ebk};",
                    f"            u128_t* sA = smem + stg * {stage_v4}, *sB_raw = sA + {smem_a_v4};",
                    *load_a, *p2.load_b_raw,
                    "            cp_async_commit();",
                    "        };",
                    f"        for (int p_i = 0; p_i < {estg - 1}; ++p_i) if (p_i < n_kt) ld_stg(p_i, kt_start + p_i);",
                    "        for (int step = 0; step < n_kt; ++step) {",
                    wait_stmt,
                    f"            __syncthreads(); const int pf = step + {estg - 1}; if (pf < n_kt) ld_stg(pf % {estg}, kt_start + pf);",
                    f"            const u128_t* sA = smem + (step % {estg}) * {stage_v4}, *sB_raw = sA + {smem_a_v4};",
                    "            const int32_t k_tile = kt_start + step;",
                    *p2.unpack_b,
                    "            __syncthreads();",
                    *mma_lines,
                    "        }",
                ]
            else:
                kloop_body = [
                    "        auto ld_stg = [&](int stg, int k_tile) {",
                    f"            const int32_t k_off = k_tile * {ebk};",
                    f"            u128_t* sA = smem + stg * {stage_v4};",
                    *load_a,
                    "            cp_async_commit();",
                    "        };",
                    "        auto dec_b = [&](int stg, int k_tile) {",
                    f"            u128_t* sB = smem + stg * {stage_v4} + {smem_a_v4};",
                    *p2.unpack_b,
                    "        };",
                    f"        for (int p_i = 0; p_i < {estg - 1}; ++p_i) if (p_i < n_kt) {{ ld_stg(p_i, kt_start + p_i); dec_b(p_i, kt_start + p_i); }}",
                    "        for (int step = 0; step < n_kt; ++step) {",
                    wait_stmt,
                    f"            __syncthreads(); const int pf = step + {estg - 1}; if (pf < n_kt) ld_stg(pf % {estg}, kt_start + pf);",
                    f"            const u128_t* sA = smem + (step % {estg}) * {stage_v4}, *sB = sA + {smem_a_v4};",
                    *mma_lines,
                    f"            if (pf < n_kt) dec_b(pf % {estg}, kt_start + pf);",
                    "        }",
                ]
            extra_feats.extend([
                "mma:mma_s8_m16n8k32",
                *p2.dec_feats,
                *(["fwht64_act_no_i2f"] if eff_fwht64 else []),
                *([f"sparse_outlier_k{sparse_k}_overwrite"] if sparse_k > 0 else []),
            ])

    acc_e = (lambda i: f"sm120_i32_to_f32_no_i2f(acc[0][ni][{i}])") if acc_is_i32 else (lambda i: f"acc[0][ni][{i}]")
    g2_m = f" * {g2_scale_sym}[0]" if g2_scale_sym else ""
    c2_m = lambda c: (f" * {c2_scale_sym}[{c}]" if c2_scale_sym else "")
    acc_ty = "int32_t" if acc_is_i32 else "float"
    acc_zero_v = "0" if acc_is_i32 else "0.0f"

    params: list[tuple[str, str, str]] = [
        ("const int8_t* __restrict__ A", "A", "ptr"),
        ("const float* __restrict__ A_row_scale", "A_row_scale", "ptr"),
        ("const int32_t* __restrict__ topk_indices", "topk_indices", "ptr"),
        ("const float* __restrict__ topk_weights", "topk_weights", "ptr"),
        ("const int32_t* __restrict__ expert_to_slot", "expert_to_slot", "ptr"),
        *w_params,
        ("const int8_t* __restrict__ shared_i8", "shared_i8", "ptr"),
        ("const float* __restrict__ shared_scale", "shared_scale", "ptr"),
    ]
    if out_mode == "i8":
        params.extend([
            ("int8_t* __restrict__ O_i8", "O_i8", "ptr"),
            ("float* __restrict__ O_row_scale", "O_row_scale", "ptr"),
            ("float* __restrict__ tmp_f32", "tmp_f32", "ptr"),
            ("uint32_t* __restrict__ tmp_amax_u32", "tmp_amax_u32", "ptr"),
            ("uint32_t* __restrict__ tmp_done", "tmp_done", "ptr"),
        ])
        out_pnames: tuple[str, ...] = ("O_i8", "O_row_scale")
    elif out_mode == "bf16":
        params.append(("uint16_t* __restrict__ O", "O", "ptr"))
        out_pnames = ("O",)
    else:
        params.append(("float* __restrict__ O", "O", "ptr"))
        out_pnames = ("O",)
    params.extend([
        ("float* __restrict__ tmp_split", "tmp_split", "ptr"),
        ("uint32_t* __restrict__ tmp_split_done", "tmp_split_done", "ptr"),
        ("int32_t M", "M", "i32"),
        ("int32_t K_top", "K_top", "i32"),
        ("int32_t N", "N", "i32"),
        ("int32_t K", "K", "i32"),
        ("int32_t n_experts", "n_experts", "i32"),
        ("int32_t rank_expert_start", "rank_expert_start", "i32"),
        ("int32_t rank_expert_end", "rank_expert_end", "i32"),
        ("int32_t split_k", "split_k", "i32"),
        *([("uint32_t prng_seed", "prng_seed", "u32")] if out_mode == "i8" else []),
    ])

    if out_mode == "i8":
        reduce_finish = [
            "    float my_a = 0.0f;",
            "    if (tid < tile_cols) {",
            "        const int32_t c = bn0 + tid;",
            "        float sum_v = 0.0f;",
            "        for (int32_t p = 0; p < total_planes; ++p) sum_v += tmp_split[static_cast<int64_t>(p) * m_plane + m_row_off + c];",
            "        if (shared_i8 != nullptr && shared_scale != nullptr) sum_v = fmaf(sm120_i22_to_f32_no_i2f(static_cast<int32_t>(shared_i8[m_row_off + c])), shared_scale[m_tok], sum_v);",
            "        tmp_f32[m_row_off + c] = sum_v; my_a = fabsf(sum_v);",
            "    }",
            "    my_a = sm120_warp_reduce_max(my_a);",
            "    if (lane == 0) sWarpAmax[wid] = my_a;",
            "    __syncthreads();",
            "    if (tid == 0) {",
            "        const float tm = fmaxf(fmaxf(sWarpAmax[0], sWarpAmax[1]), fmaxf(sWarpAmax[2], sWarpAmax[3]));",
            "        if (tm > 0.0f) atomicMax(&tmp_amax_u32[m_tok], __float_as_uint(tm));",
            "        const uint32_t prev = sm120_atom_add_acq_rel_gpu_u32(&tmp_done[m_tok], 1U);",
            "        sIsLast[0] = (prev + 1U == static_cast<uint32_t>(g_n_ctas)) ? 1U : 0U;",
            "    }",
            "    __syncthreads();",
            "    if (sIsLast[0] != 0U) {",
            "        if (tid == 0) { sIsLast[2] = tmp_amax_u32[m_tok]; tmp_amax_u32[m_tok] = 0U; tmp_done[m_tok] = 0U; }",
            "        __syncthreads();",
            "        float o_sc = 1.0f, inv_sc = 0.0f;",
            "        sm120_ue8m0_dyadic_scale_from_amax_u32(sIsLast[2], o_sc, inv_sc);",
            "        if (tid == 0) O_row_scale[m_tok] = o_sc;",
            "        const bool vec4_ok = ((N & 3) == 0) && ((reinterpret_cast<uintptr_t>(O_i8 + m_row_off) & 3ULL) == 0ULL) && ((reinterpret_cast<uintptr_t>(tmp_f32 + m_row_off) & 15ULL) == 0ULL);",
            "        if (vec4_ok) {",
            "            const int32_t n4 = N >> 2;",
            "            const float4* src4 = reinterpret_cast<const float4*>(tmp_f32 + m_row_off);",
            "            uint32_t* dst4 = reinterpret_cast<uint32_t*>(O_i8 + m_row_off);",
            f"            for (int32_t c4 = tid; c4 < n4; c4 += {threads}) {{",
            "                const float4 vf = src4[c4];",
            "                dst4[c4] = sm120_f32x4_sr_to_i8x4_no_f2i(vf.x * inv_sc, vf.y * inv_sc, vf.z * inv_sc, vf.w * inv_sc, prng_seed, static_cast<uint32_t>(m_row_off + (c4 << 2)));",
            "            }",
            "        } else {",
            f"            for (int32_t c = tid; c < N; c += {threads}) {{",
            "                const float v = tmp_f32[m_row_off + c] * inv_sc;",
            "                O_i8[m_row_off + c] = sm120_f32_sr_to_i8_no_f2i(v, sm120_sr_hash_u32(prng_seed, static_cast<uint32_t>(m_row_off + c)));",
            "            }",
            "        }",
            "    }",
        ]
    else:
        st_fn = "f32_to_bf16_rn(sum_v)" if out_mode == "bf16" else "sum_v"
        reduce_finish = [
            "    if (tid < tile_cols) {",
            "        const int32_t c = bn0 + tid;",
            "        float sum_v = 0.0f;",
            "        for (int32_t p = 0; p < total_planes; ++p) sum_v += tmp_split[static_cast<int64_t>(p) * m_plane + m_row_off + c];",
            "        if (shared_i8 != nullptr && shared_scale != nullptr) sum_v = fmaf(sm120_i22_to_f32_no_i2f(static_cast<int32_t>(shared_i8[m_row_off + c])), shared_scale[m_tok], sum_v);",
            f"        O[m_row_off + c] = {st_fn};",
            "    }",
        ]

    body = [
        "    extern __shared__ u128_t smem[];",
        *smem_decls,
        "    const int32_t tid = static_cast<int32_t>(threadIdx.x), wid = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3;",
        "    (void)gid; (void)tid4;",
        "    const int32_t wm_id = 0, wn_id = wid; (void)wm_id;",
        f"    const int32_t bn0 = static_cast<int32_t>(blockIdx.x) * {ebn};",
        "    const int32_t pair_id = static_cast<int32_t>(blockIdx.y);",
        "    const int32_t n_pairs = M * K_top;",
        "    const int32_t eff_sk = (split_k > 1) ? split_k : 1;",
        "    const int32_t sp = static_cast<int32_t>(blockIdx.z);",
        "    if (pair_id >= n_pairs || bn0 >= N || sp >= eff_sk) return;",
        "    const int32_t m_tok = pair_id / K_top, tk = pair_id - m_tok * K_top;",
        "    const int32_t eid = topk_indices[pair_id];",
        "    const bool is_local = (eid >= rank_expert_start && eid < rank_expert_end && eid >= 0 && eid < n_experts);",
        "    const int32_t slot = is_local ? expert_to_slot[eid] : -1;",
        "    const int64_t m_plane = static_cast<int64_t>(M) * N;",
        "    const int64_t m_row_off = static_cast<int64_t>(m_tok) * N;",
        "    const int64_t dst_plane_off = static_cast<int64_t>(sp * K_top + tk) * m_plane + m_row_off;",
        f"    const int32_t tile_cols = min({ebn}, N - bn0);",
        "    if (slot < 0) {",
        "        if (tid < tile_cols) tmp_split[dst_plane_off + bn0 + tid] = 0.0f;",
        "    } else {",
        *slot_ptr_lines,
        f"        const int32_t total_kt = (K + {ebk - 1}) / {ebk};",
        "        const int32_t kt_per = (total_kt + eff_sk - 1) / eff_sk;",
        "        const int32_t kt_start = min(total_kt, sp * kt_per), kt_end = min(total_kt, kt_start + kt_per), n_kt = kt_end - kt_start;",
        *kloop_setup,
        *lut_lines,
        *(
            [
                "        float acc_v = 0.0f;",
                *kloop_body,
                "        cp_async_wait<0>();",
                "        __syncthreads();",
                "        float* sRed = reinterpret_cast<float*>(smem);",
                "        if (half == 1) sRed[r] = acc_v;",
                "        __syncthreads();",
                "        const float sc_tok = A_row_scale[pair_id] * topk_weights[pair_id];",
                "        if (half == 0) {",
                "            const int32_t col = bn0 + r;",
                f"            if (col < N) tmp_split[dst_plane_off + col] = (acc_v + sRed[r]) * sc_tok{g2_m}{c2_m('col')};",
                "        }",
            ]
            if use_fast_dp4a
            else [
                f"        {acc_ty} acc[1][{tn}][4];",
                f"        #pragma unroll\n        for (int j = 0; j < {tn}; ++j) acc[0][j][0]=acc[0][j][1]=acc[0][j][2]=acc[0][j][3]={acc_zero_v};",
                *kloop_body,
                "        cp_async_wait<0>();",
                "        const float sc_tok = A_row_scale[pair_id] * topk_weights[pair_id];",
                "        const int32_t t_id = (lane & 3) << 1;",
                "        if (gid == 0) {",
                f"            #pragma unroll\n            for (int ni = 0; ni < {tn}; ++ni) {{",
                f"                const int32_t c0 = bn0 + wn_id * {tn * 8} + ni * 8 + t_id, c1 = c0 + 1;",
                f"                if (c0 < N) tmp_split[dst_plane_off + c0] = {acc_e(0)} * sc_tok{g2_m}{c2_m('c0')};",
                f"                if (c1 < N) tmp_split[dst_plane_off + c1] = {acc_e(1)} * sc_tok{g2_m}{c2_m('c1')};",
                "            }",
                "        }",
            ]
        ),
        "    }",
        "    __syncthreads();",
        "    float* sWarpAmax = reinterpret_cast<float*>(smem); (void)sWarpAmax;",
        "    uint32_t* sIsLast = reinterpret_cast<uint32_t*>(sWarpAmax + 8);",
        f"    const int32_t g_n_ctas = (N + {ebn - 1}) / {ebn};",
        "    const int32_t tile_id = m_tok * g_n_ctas + static_cast<int32_t>(blockIdx.x);",
        "    const int32_t total_planes = K_top * eff_sk;",
        "    if (tid == 0) {",
        "        const uint32_t prev_p = sm120_atom_add_acq_rel_gpu_u32(&tmp_split_done[tile_id], 1U);",
        "        sIsLast[1] = (prev_p + 1U == static_cast<uint32_t>(total_planes)) ? 1U : 0U;",
        "    }",
        "    __syncthreads();",
        "    if (sIsLast[1] == 0U) return;",
        "    if (tid == 0) tmp_split_done[tile_id] = 0U;",
        "    __syncthreads();",
        *reduce_finish,
    ]
    kname = sanitize_ident(
        kernel_name or f"sm120_moe_grouped_w2_reduce_{codec_label}_o{out_mode}_n{ebn}k{ebk}s{estg}"
    )
    return _emit_tc_kernel(
        kname=kname,
        helpers=helpers,
        params=params,
        body_stmts=body,
        program_kind="tc_moe_grouped_w2_reduce",
        monoid_kind=MonoidKind.SUM,
        tile_config=(
            ("bn", ebn), ("bk", ebk), ("stages", estg),
            ("weight_kind", wk), ("out_mode", out_mode),
            ("fwht64_act", eff_fwht64), ("sparse_k", sparse_k),
            ("copacked", bool(copacked and wk == "sub4")),
        ),
        epilogue_ops=(),
        threads=threads,
        smem_bytes=smem_bytes,
        features=[
            "grouped_indirect_moe",
            "zero_cpu_sync",
            "cuda_graph_capturable",
            "single_row_broadcast_sA",
            "fused_weighted_topk_reduce",
            f"out_mode={out_mode}",
            *(["dyadic_4xi8_swar_epilogue"] if out_mode == "i8" else []),
            *extra_feats,
            *lut_feats,
        ],
        stage_role=StageRole.TC_GEMM,
        output_param_names=out_pnames,
        weight_param_names=tuple(pn for _, pn, ct in w_params if ct == "ptr"),
        launch_bounds=threads,
    )


def run_sm120_moe_grouped_w2_reduce(
    compiled: Sm120CompiledKernel,
    *,
    mid_i8: Any,
    mid_scale: Any,
    topk_indices: Any,
    topk_weights: Any,
    expert_to_slot: Any = None,
    n_dim: int,
    k_dim: int,
    out_mode: str = "i8",
    slab: Any = None,
    w2_data: Any = None,
    w2_scale: Any = None,
    w2_streams: Mapping[str, Any] | None = None,
    slot_stride_bytes: int | Mapping[str, int] | None = None,
    rank_expert_start: int = 0,
    rank_expert_end: int | None = None,
    shared_i8: Any = None,
    shared_scale: Any = None,
    split_k: int | None = None,
    prng_seed: int = 0x12345678,
    workspace: Sm120WireGemmWorkspace | None = None,
    out: Any = None,
    out_scale: Any = None,
) -> Any:
    """Launch compiled ``emit_sm120_moe_grouped_w2_reduce_cuda`` with ZERO CPU sync (100% CUDA-Graph capturable)."""
    import torch

    if slab is not None:
        sl = getattr(slab, "slab", slab)
        if expert_to_slot is None:
            expert_to_slot = sl.expert_to_slot
        if slot_stride_bytes is None:
            slot_stride_bytes = int(sl.slot_stride_bytes)
        if w2_data is None and getattr(sl, "w2_base_ptr", 0):
            w2_data = int(sl.w2_base_ptr)
        if w2_scale is None and getattr(sl, "w2_scale_base_ptr", 0):
            w2_scale = int(sl.w2_scale_base_ptr)
        if w2_streams is None and getattr(sl, "w2_stream_ptrs", None):
            w2_streams = sl.w2_stream_ptrs
    if expert_to_slot is None:
        raise ValueError("expert_to_slot (or slab with .expert_to_slot) is required")

    if out_mode not in ("i8", "f32", "bf16"):
        raise NotImplementedError(f"TODO: SM 120 run_sm120_moe_grouped_w2_reduce unsupported out_mode={out_mode!r}")
    dev_idx = _require_sm120_torch_device(mid_i8.device)
    dev = torch.device("cuda", dev_idx)
    a_c = mid_i8.contiguous()
    sc_c = mid_scale.contiguous()
    idx_c = topk_indices.contiguous()
    wt_c = topk_weights.contiguous()
    ets_c = expert_to_slot.contiguous()
    if a_c.dtype != torch.int8 or sc_c.dtype != torch.float32:
        raise ValueError(f"Expected int8 mid_i8 & float32 mid_scale, got {a_c.dtype}, {sc_c.dtype}")
    if idx_c.dtype != torch.int32 or wt_c.dtype != torch.float32 or ets_c.dtype != torch.int32:
        raise ValueError(f"Expected int32 topk_indices/expert_to_slot & float32 topk_weights")
    if idx_c.ndim != 2:
        raise ValueError(f"Expected 2D [M, K_top] topk_indices, got {tuple(idx_c.shape)}")

    m, k_top = int(idx_c.size(0)), int(idx_c.size(1))
    n_i, k_i = int(n_dim), int(k_dim)
    if "w2_copack_base" in compiled.source.param_names and ((n_i % 64) != 0 or (k_i % 64) != 0):
        raise ValueError(
            f"copacked_64x64_v1 requires N and K to be multiples of 64, got N={n_i}, K={k_i}"
        )
    n_experts = int(ets_c.numel())
    r_start = int(rank_expert_start)
    r_end = n_experts if rank_expert_end is None else int(rank_expert_end)
    n_pairs = m * k_top

    bn = _tile_dim_from_compiled(compiled, "bn", 64)
    bk = _tile_dim_from_compiled(compiled, "bk", 64)
    g_n = (n_i + bn - 1) // bn
    eff_sk = _choose_sm120_decode_split_k(
        m=1, n_g=n_i, k_g=k_i, groups=max(1, n_pairs if (r_end - r_start) >= n_experts else max(1, (n_pairs * (r_end - r_start) + n_experts - 1) // max(1, n_experts))),
        bn=bn, bk=bk, split_k=split_k,
    )

    sh_i8_p = int(shared_i8.contiguous().data_ptr()) if shared_i8 is not None else 0
    sh_sc_p = int(shared_scale.contiguous().data_ptr()) if shared_scale is not None else 0

    if out_mode == "i8":
        o_t = torch.empty((m, n_i), dtype=torch.int8, device=dev) if out is None else out
        os_t = torch.empty((m,), dtype=torch.float32, device=dev) if out_scale is None else out_scale
        if m == 0 or n_i == 0:
            return o_t, os_t
        ws = _get_wire_workspace(dev, workspace)
        tmp_f32_p, tmp_amax_p, tmp_done_p, tmp_sp_p, tmp_spd_p = ws.ensure_splitk(
            m, n_i, m, g_n, 1, eff_sk, need_wire=True,
            split_planes=max(1, k_top * eff_sk),
            split_done_tiles=max(1, m * g_n),
        )
    else:
        o_dtype = torch.bfloat16 if out_mode == "bf16" else torch.float32
        o_t = torch.empty((m, n_i), dtype=o_dtype, device=dev) if out is None else out
        os_t = None
        if m == 0 or n_i == 0:
            return o_t
        ws = _get_wire_workspace(dev, workspace)
        tmp_f32_p, tmp_amax_p, tmp_done_p, tmp_sp_p, tmp_spd_p = ws.ensure_splitk(
            m, n_i, m, g_n, 1, eff_sk, need_wire=False,
            split_planes=max(1, k_top * eff_sk),
            split_done_tiles=max(1, m * g_n),
        )

    wk = next((str(v) for k, v in compiled.source.tile_config if k == "weight_kind"), "mxfp4")
    ptr_map: dict[str, tuple[int, int]] = {}
    if wk == "mxfp4":
        for nm, val in (("W2_data", w2_data), ("W2_scale", w2_scale)):
            if val is None:
                raise ValueError(f"weight_kind='mxfp4' requires {nm}")
            ptr_map[nm] = _resolve_grouped_ptr_and_stride(val, nm, slot_stride_bytes)
    else:
        if w2_streams is None:
            raise ValueError("weight_kind='sub4' requires w2_streams")
        for sk, val in w2_streams.items():
            ptr_map[f"w2_{sk}"] = _resolve_grouped_ptr_and_stride(val, f"w2_{sk}", slot_stride_bytes)

    args: list[Any] = []
    for pn in compiled.source.param_names:
        if pn == "A":
            args.append(int(a_c.data_ptr()))
        elif pn == "A_row_scale":
            args.append(int(sc_c.data_ptr()))
        elif pn == "topk_indices":
            args.append(int(idx_c.data_ptr()))
        elif pn == "topk_weights":
            args.append(int(wt_c.data_ptr()))
        elif pn == "expert_to_slot":
            args.append(int(ets_c.data_ptr()))
        elif pn.endswith("_base") and pn[:-5] in ptr_map:
            args.append(ptr_map[pn[:-5]][0])
        elif pn.endswith("_stride") and pn[:-7] in ptr_map:
            args.append(ptr_map[pn[:-7]][1])
        elif pn == "shared_i8":
            args.append(sh_i8_p)
        elif pn == "shared_scale":
            args.append(sh_sc_p)
        elif pn in ("O", "O_i8"):
            args.append(int(o_t.data_ptr()))
        elif pn == "O_row_scale":
            assert os_t is not None
            args.append(int(os_t.data_ptr()))
        elif pn == "tmp_f32":
            args.append(tmp_f32_p)
        elif pn == "tmp_amax_u32":
            args.append(tmp_amax_p)
        elif pn == "tmp_done":
            args.append(tmp_done_p)
        elif pn == "tmp_split":
            args.append(tmp_sp_p)
        elif pn == "tmp_split_done":
            args.append(tmp_spd_p)
        elif pn == "M":
            args.append(m)
        elif pn == "K_top":
            args.append(k_top)
        elif pn == "N":
            args.append(n_i)
        elif pn == "K":
            args.append(k_i)
        elif pn == "n_experts":
            args.append(n_experts)
        elif pn == "rank_expert_start":
            args.append(r_start)
        elif pn == "rank_expert_end":
            args.append(r_end)
        elif pn == "split_k":
            args.append(eff_sk)
        elif pn == "prng_seed":
            args.append(int(prng_seed) & 0xFFFFFFFF)
        else:
            raise RuntimeError(f"Unsupported parameter {pn!r} in {compiled.source.kernel_name!r}")

    with torch.cuda.device(dev):
        compiled.launch((g_n, n_pairs, eff_sk), args, stream=torch.cuda.current_stream(dev).cuda_stream)
    return (o_t, os_t) if out_mode == "i8" else o_t


__all__ = [
    "Sm120WireGemmWorkspace",
    "audit_sm120_ptx_zero_dequant",
    "compile_and_load_tc_kernel",
    "emit_sm120_i8_perchannel_gemm_cuda",
    "emit_sm120_moe_fused_w13_swiglu_cuda",
    "emit_sm120_moe_grouped_w13_swiglu_cuda",
    "emit_sm120_moe_grouped_w2_reduce_cuda",
    "emit_sm120_mxfp4_gemm_cuda",
    "emit_sm120_mxfp8_gemm_cuda",
    "emit_sm120_sub4_i8_gemm_cuda",
    "lower_tc_gemm_to_sm120_cuda",
    "lower_tc_splitk_gemm_to_sm120_cuda",
    "lower_tc_streaming_softmax_to_sm120_cuda",
    "run_sm120_i8_perchannel_gemm",
    "run_sm120_moe_fused_w13_swiglu",
    "run_sm120_moe_grouped_w13_swiglu",
    "run_sm120_moe_grouped_w2_reduce",
    "run_sm120_mxfp4_gemm",
    "run_sm120_mxfp8_gemm",
    "run_sm120_sub4_i8_gemm",
]
