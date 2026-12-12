# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single Parametric SM120 Tensor-Core MMA/TMA C1 Contraction & FlashAttention Transducer."""

from __future__ import annotations

from .node_annotations import ADPhase

from .physical_types import KernelKind, RopeLayout

from .operation_types import MonoidKind, StageRole
from .codec_types import BufferDtype, MicroAtom, ScaleGranularity, Direction, ExecCodomain, StreamRole

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Any

from .abi_schema import emit_tail_scale_offset_c_expr
from .basis_gauge_types import type_check_program
from .codec_algebra import (
    CodecExpr,
    MixedRadixPack,
    OzakiCrtCode,
    crt_garner_constants,
)
from .codec_micro_ir import (
    DequantAtomOp, LoadBitsOp, ScaleApplyOp,
    CodecMicroProgram,
    CodecTransducerSpec,
    TransducerStratum,
    emit_codec_cuda,
    lift_domain_to_codec_expr,
    lower_codec_expr,
    lower_codec_to_transducer, sm120_raw_payload, sm120_stage_bytes,
)
from .contract_ir import MixedTensorDomain, StratumSpec, TensorAtom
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
    plan_sm120_cta_lut_preload,
    sanitize_ident,
)
from .tile_monoid_ir import (
    ContractNode,
    LayoutMorphism,
    MapCoordNode,
    ParetoTilePlan,
    TileMonoidProgram,
    _solve_sm120_warp_grid,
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


def _emit_epilogue_fn(ep_ops: tuple[EpilogueOp, ...], *, res_is_bf16: bool) -> tuple[list[str], list[tuple[str, str, str]], list[str], str]:
    if not ep_ops:
        return [], [], [], ""
    stmts, extra_p, feats = _emit_scalar_epilogue_stmts("v", ep_ops, col_expr="col", out_idx_expr="out_idx", res_is_bf16=res_is_bf16, indent="    ")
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


def _warp_layout(bm: int, bn: int, num_subgroups: int, warp_grid: tuple[int, int] = (0, 0)) -> tuple[int, int, int, int, int, int]:
    wg_m, wg_n = int(warp_grid[0]), int(warp_grid[1])
    if (wg_m, wg_n) != (0, 0):
        wm, wn = wg_m, wg_n
        if wm <= 0 or wn <= 0:
            raise ValueError(f"warp_grid dimensions must be positive, got {warp_grid!r}")
        if wm * wn != int(num_subgroups):
            raise ValueError(f"Solved warp_grid={warp_grid!r} disagrees with num_subgroups={int(num_subgroups)}")
    else:
        nsg = int(num_subgroups)
        if nsg <= 0:
            raise ValueError(f"num_subgroups must be positive, got {nsg}")
        solved_wg = _solve_sm120_warp_grid(bm, bn, nsg)
        if solved_wg is None:
            raise ValueError(f"No valid SM120 TC warp layout for bm={bm}, bn={bn}, num_subgroups={nsg}")
        wm, wn = solved_wg
    tm, tn = bm // wm // 16, bn // wn // 8
    if tm <= 0 or tn <= 0 or wm * 16 * tm != bm or wn * 8 * tn != bn:
        raise ValueError(f"Invalid SM120 TC warp layout ({wm}x{wn}) for tile {bm}x{bn}")
    return wm, wn, wm * wn, wm * wn * 32, tm, tn


# ---- 1. Shared TC GEMM Building Blocks ----


def _emit_tc_raw_b_cp_async(*, smem_braw_v4: int, raw_v4: int, threads: int, raw_ptr: str, nkb_expr: str, block_bytes: int, zfill_ptr: str, bk_sub: int = 1, indent: str = "            ") -> list[str]:
    rv_tile = raw_v4 * bk_sub
    if (int(block_bytes) % 16) == 0:
        return [
            f"{indent}#pragma unroll\n{indent}for (int idx = tid; idx < {smem_braw_v4}; idx += {threads}) {{",
            f"{indent}    const int r = idx / {rv_tile}, c16 = idx - r * {rv_tile}, kb_s = c16 / {raw_v4}, cb = c16 - kb_s * {raw_v4}, gr = bn0 + r, gkb = k_tile * {bk_sub} + kb_s; u128_t* dst_p = sB_raw + r * {rv_tile} + c16;",
            f"{indent}    const uint8_t* src_p = reinterpret_cast<const uint8_t*>({raw_ptr}) + ((int64_t)gr * {nkb_expr} + gkb) * {block_bytes}LL + cb * 16;",
            f"{indent}    if (gr < N && gkb < {nkb_expr}) {{\n{indent}        if ((reinterpret_cast<uintptr_t>(src_p) & 15ULL) == 0ULL) cp_async_16B(dst_p, src_p);\n{indent}        else {{\n{indent}            uint8_t* d8 = reinterpret_cast<uint8_t*>(dst_p);\n{indent}            #pragma unroll\n{indent}            for (int _bi = 0; _bi < 16; ++_bi) d8[_bi] = src_p[_bi];\n{indent}        }}\n{indent}    }}",
            f"{indent}    else cp_async_16B_zfill_u32(cvta_shared_u32(dst_p), reinterpret_cast<const uint8_t*>({zfill_ptr}), 0);",
            f"{indent}}}",
        ]
    # Non-16B block_bytes (e.g. SparseOutlierSplit or 3-bit 24B blocks): safe byte copy avoids misaligned cp.async.16B faults.
    return [
        f"{indent}#pragma unroll\n{indent}for (int idx = tid; idx < {smem_braw_v4}; idx += {threads}) {{",
        f"{indent}    const int r = idx / {rv_tile}, c16 = idx - r * {rv_tile}, kb_s = c16 / {raw_v4}, cb = c16 - kb_s * {raw_v4}, gr = bn0 + r, gkb = k_tile * {bk_sub} + kb_s; uint8_t* d8 = reinterpret_cast<uint8_t*>(sB_raw + r * {rv_tile} + c16);",
        f"{indent}    const int rem_b = (gr < N && gkb < {nkb_expr}) ? min(16, max(0, {int(block_bytes)} - cb * 16)) : 0;",
        f"{indent}    const uint8_t* src_p = reinterpret_cast<const uint8_t*>({raw_ptr}) + ((int64_t)gr * {nkb_expr} + gkb) * {int(block_bytes)}LL + cb * 16;",
        f"{indent}    #pragma unroll\n{indent}    for (int _bi = 0; _bi < 16; ++_bi) d8[_bi] = (_bi < rem_b) ? src_p[_bi] : 0U;",
        f"{indent}}}",
    ]


def _emit_tc_codec_b_unpack(*, bn: int, total_warps: int, dec_fn: str, call_args: str, row_v4: int, swz_fn: str, bk_sub: int = 1, nkb_expr: str = "", target_mxfp8: bool = False, k_per_stage: int = 2, uniform_scale_expr: str = "", indent: str = "            ") -> list[str]:
    def _store_lines(kb_e: str, sub_ind: str) -> list[str]:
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

    unr = f"{indent}#pragma unroll\n" if ((bn // max(1, total_warps)) <= 4 and not target_mxfp8) else ""
    if bk_sub <= 1:
        return [
            f"{unr}{indent}for (int r = wid; r < {bn}; r += {total_warps}) {{",
            f"{indent}    int n_row = bn0 + r; float w0 = 0.0f, w1 = 0.0f; if (n_row < N) {dec_fn}({call_args}, lane, w0, w1);",
            *_store_lines("", f"{indent}    "),
            f"{indent}}}",
        ]
    k_guard = f" && k_blk < {nkb_expr}" if nkb_expr else ""
    return [
        f"{unr}{indent}for (int r = wid; r < {bn}; r += {total_warps}) {{",
        f"{indent}    const int n_row = bn0 + r;",
        f"{indent}    #pragma unroll\n{indent}    for (int kb_s = 0; kb_s < {bk_sub}; ++kb_s) {{",
        f"{indent}        const int k_blk = k_tile * {bk_sub} + kb_s; float w0 = 0.0f, w1 = 0.0f; if (n_row < N{k_guard}) {dec_fn}({call_args}, lane, w0, w1);",
        *_store_lines("kb_s", f"{indent}        "),
        f"{indent}    }}",
        f"{indent}}}",
    ]


def _emit_tc_bf16_stage(*, symbol: str, rows: int, bk: int, threads: int, row_stride: str,
                        col_stride: str, src: ExecCodomain, residual: str = "false") -> list[str]:
    left = symbol == "A"
    dst, batch, base, limit = ("sA", "a_batch", "bm0", "M") if left else ("sB", "b_batch", "bn0", "N")
    value = f"{symbol}[off]"
    if src == ExecCodomain.FP8:
        tail = emit_tail_scale_offset_c_expr("((int64_t)B * M * K)", elem_bytes=1)
        value = f"fp8_e4m3_to_f32(A[off]) * __uint_as_float(static_cast<uint32_t>(A[{tail} + (off >> 5)]) << 23U)"
    elif src == ExecCodomain.I8:
        value = "static_cast<float>(A[off]) * A_sc[(int64_t)b * M + gr]"
    return [
        f"            for (int idx = tid; idx < {rows * bk}; idx += {threads}) {{",
        f"                const int r = idx / {bk}, c = idx % {bk}, gr = {base} + r, gc = k_off + c;",
        f"                const int64_t off = {batch} + (int64_t)gr * {row_stride} + (int64_t)gc * {col_stride};",
        f"                const float x = (gr < {limit} && gc < K) ? {value} : 0.0f;",
        "                const uint16_t hi = f32_to_bf16_rn(x);",
        f"                reinterpret_cast<uint16_t*>({dst} + r * {bk // 8} + tc_swz(r, c >> 3))[c & 7] = {residual} ? f32_to_bf16_rn(x - bf16_to_f32(hi)) : hi;",
        "            }",
    ]


def _emit_tc_nvfp4_dequant_a(*, bm: int, threads: int, a_nv_ptr: str, k_off_expr: str, dst_stmt: str, indent: str = "            ") -> list[str]:
    return [
        f"{indent}for (int idx = tid; idx < {bm * 64}; idx += {threads}) {{",
        f"{indent}    const int r = idx >> 6, c = idx & 63, gr = bm0 + r, gc = {k_off_expr} + c; uint16_t bv = 0;",
        f"{indent}    if (gr < M && gc < K) {{ uint8_t pk = {a_nv_ptr}[a_nv_batch + (int64_t)gr * k_half + (gc >> 1)], nib = (gc & 1) ? (pk >> 4) : (pk & 0x0FU); bv = f32_to_bf16_rn(fp4_e2m1_to_f32(nib) * ue4m3_to_f32_u(sfA_tail[a_sf_batch + (int64_t)gr * sf_cols + (gc >> 4)])); }}",
        f"{indent}    {dst_stmt}",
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


def _emit_tc_gemm_acc_zero(tm: int, tn: int) -> list[str]:
    return [f"    float acc[{tm}][{tn}][4];\n    #pragma unroll\n    for (int i = 0; i < {tm}; ++i) for (int j = 0; j < {tn}; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;"]


def _emit_tc_gemm_epilogue_store(*, tm: int, tn: int, eff_out_bf16: bool, eff_eps: tuple[EpilogueOp, ...], ep_call: str, split_k: int, scale_mul: str = "", row_scale_sym: str = "", o_layout_strides: tuple[int, int, int, int] | None = None) -> list[str]:
    if split_k > 1 or o_layout_strides is None:
        o_base = "((int64_t)b * split_k + sp) * M * N" if split_k > 1 else "(int64_t)b * M * N"
        o_sr_expr, o_sc_mul = "N", ""
    else:
        o_sb, o_sr, o_sc, o_off = o_layout_strides
        o_base = f"(int64_t)b * {o_sb} + {o_off}"
        o_sr_expr = str(o_sr)
        o_sc_mul = "" if o_sc == 1 else f" * {o_sc}"
    def _st(c_var: str, i_var: str) -> str:
        e = f"tc_apply_ep(v, {c_var}, {i_var}{ep_call})" if eff_eps else "v"
        return f"f32_to_bf16_rn({e})" if eff_out_bf16 else e
    r0_sc = f"{scale_mul} * {row_scale_sym}[(int64_t)b * M + r0]" if row_scale_sym else scale_mul
    r1_sc = f"{scale_mul} * {row_scale_sym}[(int64_t)b * M + r1]" if row_scale_sym else scale_mul
    return [
        f"    const int64_t o_base = {o_base}; const int32_t g_id = lane >> 2, t_id = (lane & 3) << 1;",
        f"    #pragma unroll\n    for (int mi = 0; mi < {tm}; ++mi) for (int ni = 0; ni < {tn}; ++ni) {{",
        f"        int r0 = bm0 + wm_id * {tm * 16} + mi * 16 + g_id, r1 = r0 + 8, c0 = bn0 + wn_id * {tn * 8} + ni * 8 + t_id, c1 = c0 + 1;",
        f"        if (r0 < M && c0 < N) {{ int64_t i0 = o_base + (int64_t)r0 * {o_sr_expr} + (int64_t)c0{o_sc_mul}; float v = acc[mi][ni][0]{r0_sc}; O[i0] = {_st('c0', 'i0')}; }}",
        f"        if (r0 < M && c1 < N) {{ int64_t i1 = o_base + (int64_t)r0 * {o_sr_expr} + (int64_t)c1{o_sc_mul}; float v = acc[mi][ni][1]{r0_sc}; O[i1] = {_st('c1', 'i1')}; }}",
        f"        if (r1 < M && c0 < N) {{ int64_t i2 = o_base + (int64_t)r1 * {o_sr_expr} + (int64_t)c0{o_sc_mul}; float v = acc[mi][ni][2]{r1_sc}; O[i2] = {_st('c0', 'i2')}; }}",
        f"        if (r1 < M && c1 < N) {{ int64_t i3 = o_base + (int64_t)r1 * {o_sr_expr} + (int64_t)c1{o_sc_mul}; float v = acc[mi][ni][3]{r1_sc}; O[i3] = {_st('c1', 'i3')}; }}",
        "    }",
    ]


def _emit_mma_inner_loop(
    *, tm: int, tn: int, k_per_stage: int, row_v4: int, swz_fn: str, mma_fn: str, mma_k_v4: int = 2,
    is_nvfp4_sf: bool = False, is_s8: bool = False, kk_expr: str | None = None, indent: str = "        ",
    sa_sym: str = "sA", sb_sym: str = "sB", ssfa_sym: str = "sSFA", ssfb_sym: str = "sSFB", acc_sym: str = "acc",
    s8_k_span: tuple[int, int] | None = None,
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
    lines.extend([
        f"{in_b}uint32_t ra[{tm}][4];" + (f" uint32_t sfa[{tm}];" if is_nvfp4_sf else ""),
        f"{in_b}#pragma unroll\n{in_b}for (int mi = 0; mi < {tm}; ++mi) {{",
        f"{in_b}    int ar = wm_id * {tm * 16} + mi * 16 + (lane & 15), ac16 = {kk_v} * {mma_k_v4} + ((lane >> 4) & 1);",
        f"{in_b}    ldmatrix_x4(ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], {sa_sym} + ar * {row_v4} + {swz_fn}(ar, ac16));",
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
            lines.append(f"{indent}    {dst_acc}[{u}][{v}][mi][ni][e] += static_cast<float>(rest);")
        else:
            tag = f"_{u}_{v}"
            lines.extend((
                f"{indent}    const int32_t rem{tag} = rest % {place};",
                f"{indent}    const int32_t adj{tag} = (rem{tag} > {place // 2}) - (rem{tag} < {-(place // 2)});",
                f"{indent}    const int32_t q{tag} = rest / {place} + adj{tag};",
                f"{indent}    {dst_acc}[{u}][{v}][mi][ni][e] += static_cast<float>(q{tag});",
                f"{indent}    rest = rem{tag} - adj{tag} * {place};",
            ))
    return [*lines, f"{indent}}}"]


def _emit_unified_tc_gemm(
    prog: TileMonoidProgram | None, *, bm: int, bn: int, bk: int, stages: int, split_k: int = 1,
    is_fp8: bool = False, is_nvfp4: bool = False, scale_mode: ScaleGranularity = ScaleGranularity.NONE,
    weight_codec: CodecExpr | None = None, act_codomain: ExecCodomain | None = None, out_bf16: bool | None = None,
    epilogue_ops: Sequence[Any] = (), skip_fwht: bool = False, kernel_name: str | None = None,
    plan: ParetoTilePlan | None = None, swizzle_bits: int | None = None, swizzle_base: int | None = None,
    swizzle_shift: int | None = None,
) -> Sm120JitKernelSource:
    """Single unified parametric SM120 C1 TC contraction transducer (BF16/FP8/MXFP8/NVFP4/CodecMicroIR/BlockSplitSum/MixedRadix/OzakiCRT)."""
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
    eff_out_bf16 = False if eff_sk > 1 else _resolve_out_bf16(prog, out_bf16)
    eff_eps = () if eff_sk > 1 else _collect_epilogues(prog, epilogue_ops)
    ep_fn, ep_params, ep_feats, ep_call = _emit_epilogue_fn(eff_eps, res_is_bf16=eff_out_bf16)
    wm, wn, total_warps, threads, tm, tn = _warp_layout(eff_bm, eff_bn, int(eff_plan.num_subgroups), eff_plan.warp_grid)

    # Mode A: Ozaki-III / Ozaki-IIIC multi-slice s8 CRT contraction (zero plan clamps)
    if tspec is not None and isinstance(tspec.ozaki_spec, OzakiCrtCode):
        oz = tspec.ozaki_spec
        if eff_bk < 32 or (eff_bk % 32) != 0:
            raise ValueError(f"SM120 Ozaki CRT lowering requires plan.bk to be a positive multiple of 32, got {eff_bk}")
        if eff_stages < 2:
            raise ValueError(f"SM120 Ozaki CRT lowering requires plan.stages >= 2, got {eff_stages}")
        row_v4, k_per_stage = eff_bk // 16, eff_bk // 32
        smem_a_v4, smem_b_v4 = eff_bm * row_v4, eff_bn * row_v4
        stg_v4 = smem_a_v4 + smem_b_v4
        smem_bytes = eff_stages * stg_v4 * 16
        swz_fn_src, swz_tag = emit_smem_swizzle_fn("tc_oz_swz", _build_smem_layout(max(eff_bm, eff_bn), eff_bk, 1, **swz_kw))
        o_ty = "uint16_t" if eff_out_bf16 else "float"
        from .ozaki_cyclotomic import build_ozaki_modulus_plans
        layout = oz.layout(int(prog.k))
        mods, c_p, eff_unsigned = layout.moduli, layout.channels, layout.affine
        is_cplx_out = c_p > 1
        k_eff, eff_oz_bk = layout.width, layout.block
        n_blk = k_eff // eff_oz_bk
        kt_per_blk = max(1, (eff_oz_bk + eff_bk - 1) // eff_bk)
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
            epilogue_ops=eff_eps, threads=threads, smem_bytes=smem_bytes,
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
            if st.radix_spec is not None and isinstance(_st_core, MixedRadixPack):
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
        non_mr = [(si, st) for si, st in enumerate(tspec.strata) if si not in mr_sis]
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
            ((int(mr_entries[0][1].k_start) if (len(tspec.strata) > 1) else eff_khi, int(mr_entries[0][1].k_len) if aux_strata else None, mr0, "W", "SW", f"{mr_entries[0][1].stream_path}data", f"{mr_entries[0][1].stream_path}rscale", mr_entries[0][1].gain_path),)
        )
        all_aux: tuple[tuple[int, int, str, str, str], ...] = (
            *(((0, eff_khi, "bf16", "W_hi", hi_stream or "s0_data"),) if eff_khi > 0 else ()),
            *((int(ak0), int(akl), akind, f"W_aux{ai}", apfx) for ai, (ak0, akl, akind, apfx) in enumerate(aux_strata)),
        )
        row_v4, k_per_stage = eff_bk // 16, eff_bk // 32
        smem_a_v4, smem_b_v4 = eff_bm * row_v4, eff_bn * row_v4
        stg_v4 = smem_a_v4 + smem_b_v4
        has_aux_bf16, has_aux_nv4 = eff_khi > 0 or any(k_a == "bf16" for _, _, k_a, _ in aux_strata), any(k_a == "nvfp4" for _, _, k_a, _ in aux_strata)
        nv4_stg_v4 = (eff_bm + eff_bn) * 2 + ((eff_bm + eff_bn) * 4 + 15) // 16
        smem_bytes = max(eff_stages * stg_v4, (eff_bm + eff_bn) * 4 if has_aux_bf16 else 0, (2 * nv4_stg_v4) if has_aux_nv4 else 0) * 16
        swz_fn_src, swz_tag = emit_smem_swizzle_fn("tc_mr_swz", _build_smem_layout(max(eff_bm, eff_bn), eff_bk, 1, **swz_kw))
        hi_swz_src = emit_smem_swizzle_fn("tc_mr_hi_swz", _build_smem_layout(max(eff_bm, eff_bn), 32, 2, **swz_kw))[0] if has_aux_bf16 else ""
        nv4_swz_src = emit_smem_swizzle_fn("tc_mr_nv4_swz", _build_smem_layout(max(eff_bm, eff_bn), 32, 1, **swz_kw))[0] if has_aux_nv4 else ""
        st_tag = (f"_ms{len(eff_mr_strata)}" if multi_mr else "") + (f"_aux{len(aux_strata)}" if aux_strata else "")
        kname = sanitize_ident(kernel_name or f"sm120_tc_mr{ra}x{rw}_ba{ba}_bw{bw}{st_tag}_hi{eff_khi}_{eff_bm}x{eff_bn}x{eff_bk}s{eff_stages}{'_sk' + str(eff_sk) if eff_sk > 1 else ''}")
        o_ty = "uint16_t" if eff_out_bf16 else "float"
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
            *([("int32_t split_k", "split_k", "i32")] if eff_sk > 1 else []), *ep_params,
        ]
        mr_loop_lines: list[str] = [f"    float s_acc[RA][RW][{tm}][{tn}][4];"] if multi_mr else []
        acc_dst = "s_acc" if multi_mr else "f_acc"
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
                        for start in range(0, mma_k, s_kw):
                            s_mma.extend(["            {", *_emit_mma_inner_loop(
                                tm=tm, tn=tn, k_per_stage=1, row_v4=row_v4, swz_fn="tc_mr_swz",
                                mma_fn="mma_s8_m16n8k32", is_s8=True, kk_expr=str(kk_i),
                                indent="                ", acc_sym="i_acc", s8_k_span=(start, min(mma_k, start + s_kw)),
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
            scale_op = f"f_acc[u][v][mi][ni][e] += s_acc[u][v][mi][ni][e] * sa_v * ((cn < N) ? {swsym}[cn] : 0.0f){g_mul}{s_bias_term};" if multi_mr else f"f_acc[u][v][mi][ni][e] = f_acc[u][v][mi][ni][e] * sa_v * ((cn < N) ? {swsym}[cn] : 0.0f){g_mul}{s_bias_term};"
            mr_loop_lines.extend([
                f"    {{ // MR stratum {si}: k0={sk0}, k_len={klen_e}, ba={s_ba}, bw={s_bw}, kw={s_kw}",
                *([f"        #pragma unroll\n        for (int mi = 0; mi < {tm}; ++mi) for (int ni = 0; ni < {tn}; ++ni) for (int e = 0; e < 4; ++e) {{ i_acc[mi][ni][e] = 0; for (int u = 0; u < RA; ++u) for (int v = 0; v < RW; ++v) s_acc[u][v][mi][ni][e] = 0.0f; }}"] if multi_mr else []),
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
            *mr_loop_lines, *aux_tc_lines,
            f"    #pragma unroll\n    for (int mi = 0; mi < {tm}; ++mi) for (int ni = 0; ni < {tn}; ++ni) {{",
            f"        const int32_t mp0 = bm0 + wm_id * {tm * 16} + mi * 16 + g_r, np0 = bn0 + wn_id * {tn * 8} + ni * 8 + g_c;",
            "        const int32_t mr_e[4] = { mp0, mp0, mp0 + 8, mp0 + 8 }, nc_e[4] = { np0, np0 + 1, np0, np0 + 1 };",
            "        #pragma unroll\n        for (int e = 0; e < 4; ++e) for (int u = 0; u < RA; ++u) { int32_t rm = mr_e[e] * RA + u; if (rm >= M) continue;",
            f"            for (int v = 0; v < RW; ++v) {{ int32_t cn = nc_e[e] * RW + v; if (cn >= N) continue; const int64_t o_idx = static_cast<int64_t>(rm) * N + cn; float val = f_acc[u][v][mi][ni][e]; {'val = tc_apply_ep(val, cn, o_idx' + ep_call + ');' if ep_fn else ''} O[o_base + o_idx] = {'f32_to_bf16_rn(val)' if eff_out_bf16 else 'val'}; }} }}",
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
            epilogue_ops=eff_eps, threads=threads, smem_bytes=smem_bytes,
            features=["cp.async.s8_pipelined", "ldmatrix.m8n8.x4", swz_tag, "mma.sync.m16n8k32.s8", "centered_radix_extract", f"mixed_radix_{ra}x{rw}", f"base_a={ba}", f"base_w={bw}", f"k_window={kw}", *([f"mr_strata={len(eff_mr_strata)}"] if multi_mr else []), *([f"aux_strata={len(aux_strata)}"] if aux_strata else []), *(["mma.sync.m16n8k16.bf16"] if has_aux_bf16 else []), *(["mma.sync.m16n8k64.nvfp4", "cp.async.nvfp4_2stage"] if has_aux_nv4 else []), *ep_feats],
            stage_role=StageRole.TC_SPLITK_S1 if eff_sk > 1 else StageRole.TC_MIXED_RADIX_S8_GEMM, output_param_names=("O",), weight_param_names=w_pnames_mr,
            launch_bounds=threads, launch_grid=lgrid,
            ptr_bindings=(("A", "in_edge", "0"), ("SA", "act_sideband", StreamRole.ROW_SCALE), *aux_binds, *w_binds, o_bind_mr, *ep_ptr_binds),
        )

    # Mode C: Multi-stratum K-axis BlockSplitSum (NVFP4 + BF16 + CodecMicroIR)
    if prog is not None and tspec is not None and len(tspec.strata) > 1:
        final_gain_param = f"w_{tspec.final_gain_path}" if tspec.final_gain_path else None
        eff_act = _resolve_act_codomain(prog, act_codomain)
        smem_a_bf16_v4, smem_b_bf16_v4 = eff_bm * 8, eff_bn * 8
        swz_bf16_src, swz_tag = emit_smem_swizzle_fn("tc_swz", _build_smem_layout(max(eff_bm, eff_bn), 128, 1, **swz_kw))
        swz_f4_128_src = emit_smem_swizzle_fn("tc_swz_f4_128", _build_smem_layout(max(eff_bm, eff_bn), 64, 1, **swz_kw))[0]
        swz_f4_64_src = emit_smem_swizzle_fn("tc_swz_f4_64", _build_smem_layout(max(eff_bm, eff_bn), 32, 1, **swz_kw))[0]
        kname = sanitize_ident(kernel_name or f"sm120_tc_bs_{prog.name}_{eff_bm}x{eff_bn}_s{eff_stages}{'_sk' + str(eff_sk) if eff_sk > 1 else ''}")
        meta_strata: list[dict[str, Any]] = []
        has_nvfp4 = has_bf16_mma = need_sb_scratch = False
        helpers: list[str] = [TC_NVRTC_PRELUDE, swz_bf16_src]
        params = (
            [("const uint16_t* __restrict__ A", "A", "ptr"), ("const uint8_t* __restrict__ A_nvfp4", "A_nvfp4", "ptr")] if eff_act == ExecCodomain.MIXED_BF16_NVFP4
            else ([("const uint8_t* __restrict__ A", "A", "ptr")] if eff_act == ExecCodomain.FP4 else [("const uint16_t* __restrict__ A", "A", "ptr")])
        )
        if eff_act in (ExecCodomain.FP8, ExecCodomain.I8, ExecCodomain.F32):
            src_ty = {ExecCodomain.FP8: "uint8_t", ExecCodomain.I8: "int8_t", ExecCodomain.F32: "float"}[eff_act]
            params = [(f"const {src_ty}* __restrict__ A", "A", "ptr")]
            if eff_act == ExecCodomain.I8:
                params.append(("const float* __restrict__ A_sc", "A_sc", "ptr"))
        weight_start = len(params)
        stream_paths: dict[str, str] = {}
        lut_budget_total, lut_total, max_stage_v4 = int(eff_plan.lut_sram_bytes), 0, 0
        lut_decls: list[str] = []
        lut_preload: list[str] = []
        mma_bf16_lines = _emit_mma_inner_loop(tm=tm, tn=tn, k_per_stage=4, row_v4=8, swz_fn="tc_swz", mma_fn="mma_bf16_m16n8k16", indent="            ")
        mma_f4 = {
            128: _emit_mma_inner_loop(tm=tm, tn=tn, k_per_stage=2, row_v4=4, swz_fn="tc_swz_f4_128", mma_fn="mma_nvfp4_e2m1_m16n8k64", is_nvfp4_sf=True, indent="            "),
            64: _emit_mma_inner_loop(tm=tm, tn=tn, k_per_stage=1, row_v4=2, swz_fn="tc_swz_f4_64", mma_fn="mma_nvfp4_e2m1_m16n8k64", is_nvfp4_sf=True, indent="            "),
        }
        for si, st in enumerate(tspec.strata):
            k0, kl, s_micro = int(st.k_start), int(st.k_len), st.micro
            pfx = st.stream_prefix
            stream_paths.update((pfx + key, st.stream_path + key) for key in ("data", "scale", "gscale"))
            if st.is_pure_nvfp4 and (kl % 64) == 0:
                s_bk = eff_bk if eff_bk in (64, 128) else 64
                has_nvfp4 = True
                s_rv4, s_kps = s_bk // 32, s_bk // 64
                s_sm_a, s_sm_b = eff_bm * s_rv4, eff_bn * s_rv4
                s_stage_v4 = sm120_stage_bytes(eff_bm, eff_bn, s_bk, ExecCodomain.FP4)[0] // 16
                max_stage_v4 = max(max_stage_v4, s_stage_v4)
                params.extend([(f"const uint8_t* __restrict__ {pfx}data", f"{pfx}data", "ptr"), (f"const uint8_t* __restrict__ {pfx}scale", f"{pfx}scale", "ptr"), (f"const float* __restrict__ {pfx}gscale", f"{pfx}gscale", "ptr")])
                meta_strata.append({"si": si, "kind": "nvfp4", "k0": k0, "kl": kl, "pfx": pfx, "bk": s_bk, "rv4": s_rv4, "kps": s_kps, "sm_a": s_sm_a, "sm_b": s_sm_b, "stage_v4": s_stage_v4})
            elif st.is_pure_bf16:
                has_bf16_mma = True
                s_stage_v4 = smem_a_bf16_v4 + smem_b_bf16_v4
                max_stage_v4 = max(max_stage_v4, s_stage_v4)
                params.append((f"const uint16_t* __restrict__ {pfx}data", f"{pfx}data", "ptr"))
                meta_strata.append({"si": si, "kind": "bf16_direct", "k0": k0, "kl": kl, "pfx": pfx, "stage_v4": s_stage_v4})
            else:
                has_bf16_mma = True
                s_dec_fn = sanitize_ident(f"{kname}_dec_s{si}")
                helpers.append(emit_codec_cuda(s_micro, s_dec_fn))
                raw_sp = sm120_raw_payload(s_micro)
                use_raw = raw_sp is not None
                need_sb_scratch = need_sb_scratch or use_raw
                raw_v4 = (int(raw_sp.block_bytes) // 16) if raw_sp is not None else 0
                s_braw_v4 = (eff_bn * raw_v4) if use_raw else smem_b_bf16_v4
                s_stage_v4 = sm120_stage_bytes(eff_bm, eff_bn, 64, ExecCodomain.BF16, raw_v4 * 16)[0] // 16
                max_stage_v4 = max(max_stage_v4, s_stage_v4)
                l_var = f"s_lut_s{si}"
                l_lines, ptr_ov, l_sm, _ = plan_sm120_cta_lut_preload(s_micro, pfx, smem_base_expr=l_var, threads=threads, lut_budget_bytes=max(0, lut_budget_total - lut_total))
                if l_sm:
                    lut_decls.append(f"    u128_t* {l_var} = s_lut_root + {lut_total // 16};"); lut_preload.extend(l_lines); lut_total += l_sm
                if use_raw and raw_sp is not None:
                    ptr_ov = {**ptr_ov, raw_sp.name: f"reinterpret_cast<const {_RAW_CTY_MAP.get(raw_sp.dtype, 'uint8_t')}*>(sB_raw + r * {raw_v4})"}
                w_p, w_call = cuda_codec_params_and_call_args(s_micro, pfx, f"(int64_t)n_row * {kl // 64} + k_tile", "k_tile", row_idx_expr="n_row", ptr_overrides=ptr_ov, stream_paths=stream_paths, stream_path=st.stream_path)
                params.extend(w_p)
                meta_strata.append({"si": si, "kind": "codec_bf16", "k0": k0, "kl": kl, "pfx": pfx, "s_dec_fn": s_dec_fn, "b_dec": ", ".join(w_call), "use_raw": use_raw, "raw_sp": raw_sp, "raw_v4": raw_v4, "s_braw_v4": s_braw_v4, "stage_v4": s_stage_v4})
        if final_gain_param:
            stream_paths[final_gain_param] = tspec.final_gain_path
            params.append((f"const float* __restrict__ {final_gain_param}", final_gain_param, "ptr"))
        if has_nvfp4:
            helpers.extend([swz_f4_128_src, swz_f4_64_src, _NVFP4_MMA_HELPER])
        nv_strata = [m for m in meta_strata if m["kind"] == "nvfp4"]
        a_nv_ptr = "A_nvfp4" if eff_act == ExecCodomain.MIXED_BF16_NVFP4 else "A"
        stratum_blocks: list[str] = ["    float acc_gs = 1.0f;"] if nv_strata else []
        for oi, ms in enumerate(nv_strata + [m for m in meta_strata if m["kind"] != "nvfp4"]):
            si, kind, k0, kl, pfx = ms["si"], ms["kind"], ms["k0"], ms["kl"], ms["pfx"]
            if kind == "nvfp4":
                s_bk, s_rv4, s_kps, s_sm_a, s_sm_b = ms["bk"], ms["rv4"], ms["kps"], ms["sm_a"], ms["sm_b"]
                swz_fn, is_first_nv, is_last_nv = f"tc_swz_f4_{s_bk}", (oi == 0), (oi == len(nv_strata) - 1)
                gs_pre = [f"        acc_gs = {pfx}gscale[0];"] if is_first_nv else [
                    f"        const float cur_gs_{si} = {pfx}gscale[0];",
                    f"        if (cur_gs_{si} != 0.0f) {{ const float gs_ratio_{si} = acc_gs / cur_gs_{si};\n            #pragma unroll\n            for (int mi = 0; mi < {tm}; ++mi) for (int ni = 0; ni < {tn}; ++ni) for (int c = 0; c < 4; ++c) acc[mi][ni][c] *= gs_ratio_{si}; acc_gs = cur_gs_{si}; }}",
                ]
                ld_a_nv = _emit_tc_nvfp4_a_stage(prequant_a=(eff_act in (ExecCodomain.FP4, ExecCodomain.MIXED_BF16_NVFP4)), a_nv_sym=a_nv_ptr, smem_a_v4=s_sm_a, row_v4=s_rv4, bm=eff_bm, threads=threads, k_per_stage=s_kps, swz_fn=swz_fn, indent="            ")
                ld_b_nv = [
                    *_emit_tc_gemm_cp_async_stage(smem_ptr="sB", total_v4=s_sm_b, row_v4=s_rv4, threads=threads, row_base="bn0", row_lim="N", k_off_expr=f"k_tile * {s_bk}", k_lim_expr=str(kl), epv=32, elem_bytes=1, g_ptr_expr=f"{pfx}data + (int64_t)gr * {kl // 2} + (gc >> 1)", fast_flag=None, swz_fn=swz_fn, is_nvfp4=True, zero_only_fallback=True, zfill_ptr=f"{pfx}data", indent="            "),
                    *_emit_tc_gemm_nvfp4_sf_stage(dst_sf="sSFB", src_sf_expr=f"{pfx}scale", rows=eff_bn, threads=threads, row_base="bn0", row_lim="N", sf_cols_expr=str(kl // 16), sf_c0_expr=f"(k_tile * {s_bk}) >> 4", k_per_stage=s_kps, indent="            "),
                ]
                gs_post = [f"        #pragma unroll\n        for (int mi = 0; mi < {tm}; ++mi) for (int ni = 0; ni < {tn}; ++ni) for (int c = 0; c < 4; ++c) acc[mi][ni][c] *= acc_gs;"] if is_last_nv else []
                pipe = _emit_stratum_pipeline(stages=eff_stages, split_k=eff_sk, sk_tot_expr=str((kl + s_bk - 1) // s_bk), stg_v4=ms["stage_v4"], sa_v4=s_sm_a, sb_v4=s_sm_b, bm=eff_bm, kps=s_kps, k_off_expr=f"{k0} + k_tile * {s_bk}", ld_body=[*ld_a_nv, *ld_b_nv, "            cp_async_commit();"], mma_lines=mma_f4[s_bk], is_nvfp4_sf=True)
                stratum_blocks.append("\n".join([f"    {{ // Stratum {si} (NVFP4 BK={s_bk})", *gs_pre, *([f"        if ({pfx}gscale[0] != 0.0f) {{"] if not is_first_nv else []), *pipe, *(["        }"] if not is_first_nv else []), *gs_post, "    }"]))
                continue
            nkb, s_stage_v4 = kl // 64, ms["stage_v4"]
            ld_a_bf16 = (
                _emit_tc_bf16_stage(symbol="A", rows=eff_bm, bk=64, threads=threads, row_stride="K", col_stride="1", src=eff_act)
                if eff_act in (ExecCodomain.FP8, ExecCodomain.I8, ExecCodomain.F32)
                else _emit_tc_nvfp4_dequant_a(bm=eff_bm, threads=threads, a_nv_ptr=a_nv_ptr, k_off_expr="k_off", dst_stmt="reinterpret_cast<uint16_t*>(sA + r * 8 + tc_swz(r, c >> 3))[c & 7] = bv;")
                if eff_act == ExecCodomain.FP4
                else _emit_tc_gemm_cp_async_stage(smem_ptr="sA", total_v4=smem_a_bf16_v4, row_v4=8, threads=threads, row_base="bm0", row_lim="M", k_off_expr="k_off", k_lim_expr="K", epv=8, elem_bytes=2, g_ptr_expr="A + a_batch + (int64_t)gr * K + gc", fast_flag="fast_a", swz_fn="tc_swz", indent="            ")
            )
            if kind == "bf16_direct":
                ld_b = _emit_tc_gemm_cp_async_stage(smem_ptr="sB", total_v4=smem_b_bf16_v4, row_v4=8, threads=threads, row_base="bn0", row_lim="N", k_off_expr="k_tile * 64", k_lim_expr=str(kl), epv=8, elem_bytes=2, g_ptr_expr=f"{pfx}data + (int64_t)gr * {kl} + gc", fast_flag=None, swz_fn="tc_swz", zero_only_fallback=True, zfill_ptr=f"{pfx}data", indent="            ")
                pipe = _emit_stratum_pipeline(stages=eff_stages, split_k=eff_sk, sk_tot_expr=str(nkb), stg_v4=s_stage_v4, sa_v4=smem_a_bf16_v4, sb_v4=smem_b_bf16_v4, bm=eff_bm, kps=4, k_off_expr=f"{k0} + k_tile * 64", ld_body=[*ld_a_bf16, *ld_b, "            cp_async_commit();"], mma_lines=mma_bf16_lines)
            else:
                use_raw, raw_sp, raw_v4, s_braw_v4 = ms["use_raw"], ms["raw_sp"], ms["raw_v4"], ms["s_braw_v4"]
                ld_raw = _emit_tc_raw_b_cp_async(smem_braw_v4=s_braw_v4, raw_v4=raw_v4, threads=threads, raw_ptr=f"{pfx}{raw_sp.name}", nkb_expr=str(nkb), block_bytes=int(raw_sp.block_bytes), zfill_ptr=f"{pfx}{raw_sp.name}") if (use_raw and raw_sp is not None) else []
                unpack = _emit_tc_codec_b_unpack(bn=eff_bn, total_warps=total_warps, dec_fn=ms["s_dec_fn"], call_args=ms["b_dec"], row_v4=8, swz_fn="tc_swz")
                pipe = _emit_stratum_pipeline(stages=eff_stages, split_k=eff_sk, sk_tot_expr=str(nkb), stg_v4=s_stage_v4, sa_v4=smem_a_bf16_v4, sb_v4=s_braw_v4, bm=eff_bm, kps=4, k_off_expr=f"{k0} + k_tile * 64", ld_body=[*ld_a_bf16, *ld_raw, "            cp_async_commit();"] if use_raw else [*ld_a_bf16, "            cp_async_commit();", *unpack], mma_lines=mma_bf16_lines, use_raw_b=use_raw, post_wait_unpack=unpack if use_raw else None)
            stratum_blocks.append("\n".join([f"    {{ // Stratum {si}", *pipe, "    }"]))
        o_ty = "uint16_t" if eff_out_bf16 else "float"
        w_pnames = tuple(pn for _, pn, ct in params[weight_start:] if ct == "ptr")
        params.extend([(f"{o_ty}* __restrict__ O", "O", "ptr"), ("int32_t B", "B", "i32"), ("int32_t M", "M", "i32"), ("int32_t N", "N", "i32"), ("int32_t K", "K", "i32"), *([("int32_t split_k", "split_k", "i32")] if eff_sk > 1 else []), *ep_params])
        sb_scratch_v4 = smem_b_bf16_v4 if need_sb_scratch else 0
        setup_a = (["    const int64_t a_batch = (int64_t)b * M * K; const bool fast_a = ((K & 7) == 0) && ((reinterpret_cast<uintptr_t>(A + a_batch) & 15ULL) == 0ULL);"] if eff_act in (ExecCodomain.BF16, ExecCodomain.MIXED_BF16_NVFP4) else []) + (_emit_tc_nvfp4_a_tail_setup(a_nv_ptr) if eff_act in (ExecCodomain.FP4, ExecCodomain.MIXED_BF16_NVFP4) else [])
        if eff_act in (ExecCodomain.FP8, ExecCodomain.I8, ExecCodomain.F32):
            setup_a = ["    const int64_t a_batch = (int64_t)b * M * K;"]
        smem_decls = ([f"    u128_t* sB_scratch = smem + {eff_stages * max_stage_v4};"] if need_sb_scratch else []) + ([f"    u128_t* s_lut_root = smem + {eff_stages * max_stage_v4 + sb_scratch_v4};", *lut_decls] if lut_total else [])
        ms_trav = _resolve_sm120_cta_traversal(prog, bm=eff_bm, bn=eff_bn, elem_bytes_a=2.0, elem_bytes_b=1.0)
        body = [*_emit_tc_gemm_cta_prologue(bm=eff_bm, bn=eff_bn, wn=wn, split_k=eff_sk, smem_decls=smem_decls, cta_trav=ms_trav), "    (void)sigma_q_grp;", *setup_a, *lut_preload, *_emit_tc_gemm_acc_zero(tm, tn), *stratum_blocks, *_emit_tc_gemm_epilogue_store(tm=tm, tn=tn, eff_out_bf16=eff_out_bf16, eff_eps=eff_eps, ep_call=ep_call, split_k=eff_sk, scale_mul=f" * {final_gain_param}[0]" if final_gain_param else "")]
        c_pbinds: tuple[tuple[str, str, str], ...] = ()
        if eff_sk > 1 or eff_act == ExecCodomain.I8:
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
            tile_config=(("bm", eff_bm), ("bn", eff_bn), ("bk", eff_bk), ("stages", eff_stages), ("split_k", eff_sk), ("trans_a", False), ("trans_b", True)),
            epilogue_ops=eff_eps, threads=threads, smem_bytes=(eff_stages * max_stage_v4 + sb_scratch_v4) * 16 + lut_total,
            features=(*(["mma:mma_nvfp4_e2m1_m16n8k64"] if has_nvfp4 else []), *(["mma:mma_bf16_m16n8k16"] if has_bf16_mma else []), f"block_split_strata={len(tspec.strata)}", f"act:{eff_act}", f"tile={eff_bm}x{eff_bn}", f"stages={eff_stages}", swz_tag, *ep_feats),
            stage_role=StageRole.TC_SPLITK_S1 if eff_sk > 1 else StageRole.TC_GEMM, output_param_names=("O",), weight_param_names=w_pnames, launch_bounds=threads, ptr_bindings=c_pbinds,
        )

    # Mode D: Single-stratum contraction (BF16 / FP8 / MXFP8 / NVFP4 / CodecMicroIR)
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
    use_w4a4_nvfp4_tc = weight_micro is not None and eff_act in (ExecCodomain.BF16, ExecCodomain.FP4, ExecCodomain.MIXED_BF16_NVFP4) and not trans_a and eff_bk in (64, 128) and is_w_nvfp4
    use_w8a8_mxfp8_tc = weight_micro is not None and eff_act in (ExecCodomain.BF16, ExecCodomain.FP8) and not trans_a and eff_bk in (64, 128) and is_w_mxfp8 and not use_w4a4_nvfp4_tc
    use_codec_mxfp8_tc = weight_micro is not None and not is_w_nvfp4 and not is_w_mxfp8 and eff_plan.exec_codomain == ExecCodomain.FP8 and eff_act in (ExecCodomain.BF16, ExecCodomain.FP8) and not trans_a and eff_bk in (64, 128)
    use_any_mxfp8_mma = use_w8a8_mxfp8_tc or use_codec_mxfp8_tc
    if is_w_mxfp8 and not use_w8a8_mxfp8_tc:
        raise ValueError(f"SM120 OCP MXFP8 weight requires native mma_mxf8_e4m3_m16n8k32 (eff_act={eff_act!r}, trans_a={trans_a}, bk={eff_bk}); BF16 software-unpack fallback is forbidden")
    use_w4a4_prequant_a = use_w4a4_nvfp4_tc and eff_act in (ExecCodomain.FP4, ExecCodomain.MIXED_BF16_NVFP4)
    use_w8a8_prequant_a = use_any_mxfp8_mma and eff_act == ExecCodomain.FP8
    use_nvfp4_mma = eff_nvfp4 or use_w4a4_nvfp4_tc
    use_block_sf_mma = use_nvfp4_mma or use_any_mxfp8_mma
    raw_b_spec = sm120_raw_payload(weight_micro) if (weight_micro is not None and not use_w4a4_nvfp4_tc and not use_w8a8_mxfp8_tc) else None
    stage_raw_b, raw_b_v4 = (raw_b_spec is not None), ((int(raw_b_spec.block_bytes) // 16) if raw_b_spec is not None else 0)
    elem_bytes = 1 if (is_fp8 or use_any_mxfp8_mma) else 2
    mma_k = 64 if use_nvfp4_mma else (32 if (is_fp8 or use_any_mxfp8_mma) else 16)
    mma_fn = "mma_nvfp4_e2m1_m16n8k64" if use_nvfp4_mma else ("mma_mxf8_e4m3_m16n8k32" if use_any_mxfp8_mma else ("mma_fp8_e4m3_m16n8k32" if is_fp8 else "mma_bf16_m16n8k16"))
    row_bytes = (eff_bk // 2) if use_nvfp4_mma else (eff_bk * elem_bytes)
    row_v4 = row_bytes // 16
    swz_fn_src, swz_tag = emit_smem_swizzle_fn("tc_swz", _build_smem_layout(max(eff_bm, eff_bn), row_bytes, 1, **swz_kw))
    helpers = [TC_NVRTC_PRELUDE, swz_fn_src, *([_NVFP4_MMA_HELPER] if use_nvfp4_mma else []), *([_MXFP8_MMA_HELPER] if use_any_mxfp8_mma else [])]
    w_dec_fn = ""
    wc_core_d = weight_codec.unwrap_transforms().core if isinstance(weight_codec, CodecExpr) else None
    mr_dense_cp = max(1, int(wc_core_d.col_pack)) if (isinstance(wc_core_d, MixedRadixPack) and not wc_core_d.carry_free_mma) else 1
    if mr_dense_cp > 1:
        stage_raw_b = False
    if weight_micro is not None and not use_w4a4_nvfp4_tc and not use_w8a8_mxfp8_tc:
        w_dec_fn = sanitize_ident(f"{kernel_name or 'tc'}_dec_w")
        helpers.append(emit_codec_cuda(weight_micro, w_dec_fn, row_var="row_idx" if mr_dense_cp > 1 else None))
    a_ty = "uint8_t" if (is_fp8 or eff_nvfp4 or (use_w4a4_nvfp4_tc and eff_act == ExecCodomain.FP4) or eff_act == ExecCodomain.FP8) else ("int8_t" if eff_act == ExecCodomain.I8 else "uint16_t")
    o_ty = "uint16_t" if eff_out_bf16 else "float"
    if eff_act == ExecCodomain.F32:
        a_ty = "float"
    need_act_scale = (not is_fp8) and (not eff_nvfp4) and (not use_any_mxfp8_mma) and (eff_act in (ExecCodomain.I8, ExecCodomain.FP8))
    params = (
        [("const uint16_t* __restrict__ A", "A", "ptr"), ("const uint8_t* __restrict__ A_nvfp4", "A_nvfp4", "ptr")]
        if (use_w4a4_nvfp4_tc and eff_act == ExecCodomain.MIXED_BF16_NVFP4)
        else [(f"const {a_ty}* __restrict__ A", "A", "ptr"), *([("const float* __restrict__ A_sc", "A_sc", "ptr")] if need_act_scale else [])]
    )
    lut_lines: list[str] = []
    lut_smem = 0
    lut_feats: list[str] = []
    weight_start = len(params)
    stream_paths = {}
    b_dec_args, uniform_sc_expr = "", ""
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
        *([("int32_t split_k", "split_k", "i32")] if eff_sk > 1 else []), *ep_params,
    ])
    k_per_stage, smem_a_v4, smem_b_v4 = eff_bk // mma_k, eff_bm * row_v4, eff_bn * row_v4
    bk_sub_eff = max(1, eff_bk // 64) if (weight_micro is not None and not use_w4a4_nvfp4_tc and not use_w8a8_mxfp8_tc) else 1
    smem_braw_v4 = (eff_bn * raw_b_v4 * bk_sub_eff) if stage_raw_b else 0
    staged_type = ExecCodomain.FP4 if use_nvfp4_mma else (ExecCodomain.FP8 if use_any_mxfp8_mma else (ExecCodomain.I8 if is_fp8 else ExecCodomain.BF16))
    stage_bytes, scratch_bytes, _ = sm120_stage_bytes(eff_bm, eff_bn, eff_bk, staged_type, raw_b_v4 * 16 if stage_raw_b else 0)
    stage_v4, sb_scratch_v4 = stage_bytes // 16, scratch_bytes // 16
    total_smem = eff_stages * stage_bytes + scratch_bytes + lut_smem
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
    base = prog.name if prog is not None else ("nvfp4_gemm" if eff_nvfp4 else ("mxfp8_gemm" if use_any_mxfp8_mma else ("fp8_gemm" if is_fp8 else "gemm")))
    trans_sfx = f"_ta{int(trans_a)}_tb{int(trans_b)}" if (trans_a, trans_b) != (False, True) else ""
    kname = sanitize_ident(kernel_name or f"sm120_tc_{base}_{eff_bm}x{eff_bn}x{eff_bk}_s{eff_stages}{'_sk' + str(eff_sk) if eff_sk > 1 else ''}{'_nvfp4' if eff_nvfp4 else ('_mxfp8' if use_any_mxfp8_mma else ('_fp8' if is_fp8 else ''))}{trans_sfx}{lay_sfx}")
    epv, (sh, msk, c_ty) = (32 if use_nvfp4_mma else (16 // elem_bytes)), ((4, 15, "uint8_t") if elem_bytes == 1 else (3, 7, "uint16_t"))
    a_sr_e = str(a_lay_custom[1]) if a_lay_custom is not None else "K"
    a_sc_i = int(a_lay_custom[2]) if a_lay_custom is not None else 1
    load_b_raw: list[str] = []
    if use_w4a4_nvfp4_tc:
        path = "bulk_" if sp_nvfp4 is not None else ""
        w_pfx = f"w_{path}"
        stream_paths.update((w_pfx + key, path + key) for key in ("data", "scale", "gscale"))
        if sp_nvfp4 is not None:
            stream_paths.update(w_sp_idx="sp_idx", w_sp_val="sp_val")
        load_a = _emit_tc_nvfp4_a_stage(prequant_a=use_w4a4_prequant_a, a_nv_sym="A_nvfp4" if eff_act == ExecCodomain.MIXED_BF16_NVFP4 else "A", smem_a_v4=smem_a_v4, row_v4=row_v4, bm=eff_bm, threads=threads, k_per_stage=k_per_stage, swz_fn="tc_swz", a_sr_expr=a_sr_e, a_sc=a_sc_i)
        load_b = [
            *_emit_tc_gemm_cp_async_stage(smem_ptr="sB", total_v4=smem_b_v4, row_v4=row_v4, threads=threads, row_base="bn0", row_lim="N", k_off_expr="k_off", k_lim_expr="K", epv=32, elem_bytes=1, g_ptr_expr=f"{w_pfx}data + (int64_t)gr * k_half + (gc >> 1)", fast_flag="fast_b", swz_fn="tc_swz", is_nvfp4=True),
            *_emit_tc_gemm_nvfp4_sf_stage(dst_sf="sSFB", src_sf_expr=f"{w_pfx}scale", rows=eff_bn, threads=threads, row_base="bn0", row_lim="N", sf_cols_expr="sf_cols", sf_c0_expr="k_off >> 4", k_per_stage=k_per_stage),
        ]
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
        a_idx_e = f"a_batch + (int64_t)gr * {a_sr_e} + (int64_t)gc * {a_sc_i}" if a_lay_custom is not None else "a_batch + (int64_t)gr * K + gc"
        deq_a = f"fp8_e4m3_to_f32(A[{a_idx_e}]) * A_sc[(int64_t)b * M + gr]" if eff_act == ExecCodomain.FP8 else f"static_cast<float>(A[{a_idx_e}]) * A_sc[(int64_t)b * M + gr]"
        load_a = [f"        for (int idx = tid; idx < {eff_bm * eff_bk}; idx += {threads}) {{ int r = idx / {eff_bk}, c = idx % {eff_bk}, gr = bm0 + r, gc = k_off + c; reinterpret_cast<uint16_t*>(sA + r * {row_v4} + tc_swz(r, c >> 3))[c & 7] = (gr < M && gc < K) ? f32_to_bf16_rn({deq_a}) : 0; }}"]
    if not eff_nvfp4 and not use_w4a4_nvfp4_tc and not use_w8a8_mxfp8_tc:
        if weight_micro is not None:
            if stage_raw_b and raw_b_spec is not None:
                load_b_raw = _emit_tc_raw_b_cp_async(smem_braw_v4=smem_braw_v4, raw_v4=raw_b_v4, threads=threads, raw_ptr=f"w_{raw_b_spec.name}", nkb_expr="num_k_blks", block_bytes=int(raw_b_spec.block_bytes), zfill_ptr="A", bk_sub=bk_sub_eff)
            load_b = _emit_tc_codec_b_unpack(bn=eff_bn, total_warps=total_warps, dec_fn=w_dec_fn, call_args=b_dec_args, row_v4=row_v4, swz_fn="tc_swz", bk_sub=bk_sub_eff, nkb_expr="num_k_blks", target_mxfp8=use_codec_mxfp8_tc, k_per_stage=k_per_stage, uniform_scale_expr=uniform_sc_expr)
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
    fp8_sc = ("" if sp_nvfp4 is not None else " * w_gscale[0]") if use_w4a4_nvfp4_tc else (" * (scale_a * scale_b)" if ((is_fp8 or eff_nvfp4) and scale_mode == ScaleGranularity.PER_TENSOR) else "")
    mma_lines = _emit_mma_inner_loop(tm=tm, tn=tn, k_per_stage=k_per_stage, row_v4=row_v4, swz_fn="tc_swz", mma_fn=mma_fn, is_nvfp4_sf=use_block_sf_mma, indent="            ")
    sparse_tail_lines: list[str] = []
    if use_w4a4_nvfp4_tc and sp_nvfp4 is not None:
        sp_k, sp_vty_tag = sp_nvfp4
        val_dec = (lambda e: f"bf16_to_f32({e})") if sp_vty_tag == "bf16" else ((lambda e: f"fp8_e4m3_to_f32({e})") if sp_vty_tag == "fp8" else (lambda e: e))
        sp_sa_v4, sp_i_v4, sp_v_v4 = eff_bm * 8, (eff_bn * sp_k + 15) // 16, (eff_bn * sp_k * 4 + 15) // 16
        total_smem = max(total_smem, (sp_sa_v4 + sp_i_v4 + sp_v_v4) * 16)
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
        sp_ld_a = (
            _emit_tc_nvfp4_dequant_a(bm=eff_bm, threads=threads, a_nv_ptr="A", k_off_expr="k_base", dst_stmt="sA_sp[r * 64 + c] = bv;") if eff_act == ExecCodomain.FP4
            else sp_a_bf16_ld
        )
        sparse_tail_lines = [
            f"    {{ const float gs_bulk = w_bulk_gscale[0];\n        #pragma unroll\n        for (int mi = 0; mi < {tm}; ++mi) for (int ni = 0; ni < {tn}; ++ni) for (int c = 0; c < 4; ++c) acc[mi][ni][c] *= gs_bulk;\n        cp_async_wait<0>(); __syncthreads();",
            f"        uint16_t* sA_sp = reinterpret_cast<uint16_t*>(smem); uint8_t* s_sp_i = reinterpret_cast<uint8_t*>(smem + {sp_sa_v4}); float* s_sp_v = reinterpret_cast<float*>(smem + {sp_sa_v4 + sp_i_v4});",
            f"        const int32_t sp_kb_tot = K >> 6, sp_kb0 = kt_start * {eff_bk // 64}, sp_kb1 = min(sp_kb_tot, kt_end * {eff_bk // 64}), g_id_sp = lane >> 2, t_id_sp = (lane & 3) << 1;",
            "        for (int32_t kb = sp_kb0; kb < sp_kb1; ++kb) {",
            "            const int32_t k_base = kb << 6;", *sp_ld_a,
            f"            for (int idx = tid; idx < {eff_bn * sp_k}; idx += {threads}) {{ const int r = idx / {sp_k}, s = idx - r * {sp_k}, gr = bn0 + r; if (gr < N) {{ int64_t off = ((int64_t)gr * sp_kb_tot + kb) * {sp_k} + s; s_sp_i[idx] = w_sp_idx[off]; s_sp_v[idx] = {val_dec('w_sp_val[off]')}; }} else {{ s_sp_i[idx] = 0U; s_sp_v[idx] = 0.0f; }} }}",
            *(["            cp_async_wait<0>();"] if eff_act != ExecCodomain.FP4 else []), "            __syncthreads();",
            f"            #pragma unroll\n            for (int ni = 0; ni < {tn}; ++ni) {{ const int lc0 = wn_id * {tn * 8} + ni * 8 + t_id_sp, lc1 = lc0 + 1;\n#pragma unroll\n                for (int s = 0; s < {sp_k}; ++s) {{ const float v0 = s_sp_v[lc0 * {sp_k} + s], v1 = s_sp_v[lc1 * {sp_k} + s]; const int32_t k0 = static_cast<int32_t>(s_sp_i[lc0 * {sp_k} + s]), k1 = static_cast<int32_t>(s_sp_i[lc1 * {sp_k} + s]);\n#pragma unroll\n                    for (int mi = 0; mi < {tm}; ++mi) {{ const int lr0 = wm_id * {tm * 16} + mi * 16 + g_id_sp, lr1 = lr0 + 8; if (v0 != 0.0f) {{ acc[mi][ni][0] = fmaf(bf16_to_f32(sA_sp[(lr0 << 6) + k0]), v0, acc[mi][ni][0]); acc[mi][ni][2] = fmaf(bf16_to_f32(sA_sp[(lr1 << 6) + k0]), v0, acc[mi][ni][2]); }} if (v1 != 0.0f) {{ acc[mi][ni][1] = fmaf(bf16_to_f32(sA_sp[(lr0 << 6) + k1]), v1, acc[mi][ni][1]); acc[mi][ni][3] = fmaf(bf16_to_f32(sA_sp[(lr1 << 6) + k1]), v1, acc[mi][ni][3]); }} }} }} }}",
            "            __syncthreads();", "        }", "    }",
        ]
    a_batch_expr = f"(int64_t)b * {a_lay_custom[0]} + {a_lay_custom[3]}" if a_lay_custom is not None else "(int64_t)b * M * K"
    b_batch_expr = f"(int64_t)b * {b_lay_custom[0]} + {b_lay_custom[3]}" if b_lay_custom is not None else "(int64_t)b * N * K"
    a_align_sr = str(a_lay_custom[1]) if a_lay_custom is not None else "K"
    b_align_sr = str(b_lay_custom[1]) if b_lay_custom is not None else "K"
    if use_w4a4_nvfp4_tc:
        a_nv_sym = "A_nvfp4" if eff_act == ExecCodomain.MIXED_BF16_NVFP4 else "A"
        batch_setup = [
            *(_emit_tc_nvfp4_a_tail_setup(a_nv_sym) + ([f"    const int64_t a_batch = {a_batch_expr};"] if eff_act == ExecCodomain.MIXED_BF16_NVFP4 else []) if use_w4a4_prequant_a else [f"    const int32_t k_half = K >> 1, sf_cols = K >> 4; const int64_t a_batch = {a_batch_expr};", f"    const bool fast_a = ((({a_align_sr}) & 7) == 0) && ((reinterpret_cast<uintptr_t>(A + a_batch) & 15ULL) == 0ULL);"]),
            f"    const bool fast_b = ((k_half & 15) == 0) && ((reinterpret_cast<uintptr_t>({'w_bulk_data' if sp_nvfp4 is not None else 'w_data'}) & 15ULL) == 0ULL);",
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
    smem_decls = ([f"    u128_t* sB_scratch = smem + {eff_stages * stage_v4};"] if stage_raw_b else []) + ([f"    u128_t* s_lut_base = smem + {eff_stages * stage_v4 + sb_scratch_v4};"] if lut_smem else [])
    is_codec_bf16 = weight_micro is not None and not use_w4a4_nvfp4_tc and not use_w8a8_mxfp8_tc
    pipe_lines = _emit_stratum_pipeline(stages=eff_stages, split_k=eff_sk, sk_tot_expr="", stg_v4=stage_v4, sa_v4=smem_a_v4, sb_v4=smem_braw_v4 if stage_raw_b else smem_b_v4, bm=eff_bm, kps=k_per_stage, k_off_expr=f"k_tile * {eff_bk}", ld_body=[*load_a, *(load_b_raw if stage_raw_b else ([] if is_codec_bf16 else load_b)), "            cp_async_commit();"], mma_lines=mma_lines, is_nvfp4_sf=use_block_sf_mma, use_raw_b=stage_raw_b, post_wait_unpack=load_b if stage_raw_b else None, post_mma_decode=load_b if (is_codec_bf16 and not stage_raw_b) else None, pre_computed_kt=True, post_sync=False)
    passes = (2 if eff_act == ExecCodomain.F32 else 1) * (2 if direct_w_f32 else 1)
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
            *([f"    const int32_t num_k_blks = (K + 63) / 64;"] if is_codec_bf16 else []), *lut_lines,
            "    const int32_t _tot_tiles = g_m * g_n, _grid_stride = max(1, (int32_t)(gridDim.y * gridDim.x));",
            "    for (int32_t _pstep = blockIdx.y * (int32_t)gridDim.x + blockIdx.x; _pstep < _tot_tiles; _pstep += _grid_stride) {",
            *uni_trav.emit_cuda_invert_sigma(bm=eff_bm, bn=eff_bn, step_expr="_pstep"),
            *(["    (void)sigma_ep;"] if has_pub_db else ["    (void)sigma_ep; (void)sigma_q_grp;"]),
            *_emit_tc_gemm_acc_zero(tm, tn), "    {", *pipe_lines, "    }", *sparse_tail_lines,
            *_emit_tc_gemm_epilogue_store(tm=tm, tn=tn, eff_out_bf16=eff_out_bf16, eff_eps=eff_eps, ep_call=ep_call, split_k=eff_sk, scale_mul=fp8_sc, row_scale_sym="", o_layout_strides=o_lay_custom),
            *_emit_tc_gemm_group_publish_epilogue(uni_trav, has_pub_doorbell=has_pub_db),
            "    __syncthreads();",
            "    }",
        ]
    else:
        body = [
            *_emit_tc_gemm_cta_prologue(bm=eff_bm, bn=eff_bn, wn=wn, split_k=eff_sk, bk=eff_bk, smem_decls=smem_decls, cta_trav=uni_trav), *batch_setup,
            *(["    (void)sigma_ep;"] if has_pub_db else ["    (void)sigma_ep; (void)sigma_q_grp;"]),
            *([f"    const int32_t num_k_blks = (K + 63) / 64;"] if is_codec_bf16 else []), *lut_lines,
            *_emit_tc_gemm_acc_zero(tm, tn), "    {", *pipe_lines, "    }", *sparse_tail_lines,
            *_emit_tc_gemm_epilogue_store(tm=tm, tn=tn, eff_out_bf16=eff_out_bf16, eff_eps=eff_eps, ep_call=ep_call, split_k=eff_sk, scale_mul=fp8_sc, row_scale_sym="", o_layout_strides=o_lay_custom),
            *_emit_tc_gemm_group_publish_epilogue(uni_trav, has_pub_doorbell=has_pub_db),
        ]
    pbinds: tuple[tuple[str, str, str], ...] = ()
    o_bind_d = ("O", "scratch_out", "splitk_partial") if eff_sk > 1 else ("O", "out_edge", "0")
    if need_act_scale or eff_sk > 1 or has_pub_db:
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
        program_kind="tc_gemm_splitk_s1" if eff_sk > 1 else ("tc_nvfp4_gemm" if eff_nvfp4 else ("tc_fp8_gemm" if is_fp8 else "tc_gemm")),
        monoid_kind=MonoidKind.SUM, tile_config=(("bm", eff_bm), ("bn", eff_bn), ("bk", eff_bk), ("stages", eff_stages), ("split_k", eff_sk), ("trans_a", trans_a), ("trans_b", trans_b)),
        epilogue_ops=eff_eps, threads=threads, smem_bytes=total_smem,
        features=[f"mma:{mma_fn}", f"products={passes}", f"tile={eff_bm}x{eff_bn}x{eff_bk}", f"stages={eff_stages}", swz_tag, f"act:{eff_act}", *lut_feats, *lay_feats, *ep_feats],
        stage_role=StageRole.TC_SPLITK_S1 if eff_sk > 1 else StageRole.TC_GEMM, output_param_names=("O",), weight_param_names=w_pnames, launch_bounds=threads, ptr_bindings=pbinds,
    )


def _emit_splitk_reduce(kname: str, eff_eps: tuple[EpilogueOp, ...], out_bf16: bool, split_k: int) -> Sm120JitKernelSource:
    ep_fn, ep_p, ep_f, ep_call = _emit_epilogue_fn(eff_eps, res_is_bf16=out_bf16)
    o_ty = "uint16_t" if out_bf16 else "float"
    params = [("const float* __restrict__ partial", "partial", "ptr"), (f"{o_ty}* __restrict__ O", "O", "ptr"), ("int32_t B", "B", "i32"), ("int32_t M", "M", "i32"), ("int32_t N", "N", "i32"), ("int32_t split_k", "split_k", "i32"), *ep_p]
    if eff_eps:
        val_i = lambda k: f"tc_apply_ep(s{k}, col + {k}, base_idx + {k}{ep_call})"
    else:
        val_i = lambda k: f"s{k}"
    if out_bf16:
        vec_store = (
            f"        uint2 out_v; out_v.x = static_cast<uint32_t>(f32_to_bf16_rn({val_i(0)})) | (static_cast<uint32_t>(f32_to_bf16_rn({val_i(1)})) << 16U); "
            f"out_v.y = static_cast<uint32_t>(f32_to_bf16_rn({val_i(2)})) | (static_cast<uint32_t>(f32_to_bf16_rn({val_i(3)})) << 16U); "
            f"reinterpret_cast<uint2*>(O)[vec_idx] = out_v;"
        )
    else:
        vec_store = f"        reinterpret_cast<float4*>(O)[vec_idx] = make_float4({val_i(0)}, {val_i(1)}, {val_i(2)}, {val_i(3)});"
    sc_val = f"tc_apply_ep(sum, col, idx{ep_call})" if eff_eps else "sum"
    body = [
        "    const int64_t vec_idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x, mn = (int64_t)M * N, tot = (int64_t)B * mn, base_idx = vec_idx << 2;",
        "    if (base_idx >= tot) return;",
        "    const int32_t b = (B == 1) ? 0 : static_cast<int32_t>(base_idx / mn);",
        "    const int64_t rem = (B == 1) ? base_idx : (base_idx - (int64_t)b * mn);",
        "    if (((mn & 3LL) == 0LL) && ((N & 3) == 0) && base_idx + 3LL < tot) {",
        "        const int32_t col = static_cast<int32_t>(rem % N); float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;",
        "        const int64_t p_base = ((int64_t)b * split_k) * mn + rem;",
        "        #pragma unroll 4",
        "        for (int32_t sp = 0; sp < split_k; ++sp) { const float4 v = *reinterpret_cast<const float4*>(partial + p_base + (int64_t)sp * mn); s0 += v.x; s1 += v.y; s2 += v.z; s3 += v.w; }",
        vec_store,
        "        return;",
        "    }",
        "    for (int32_t k = 0; k < 4; ++k) {",
        "        const int64_t idx = base_idx + k; if (idx >= tot) break;",
        "        const int32_t bk = (B == 1) ? 0 : static_cast<int32_t>(idx / mn), rk = static_cast<int32_t>(idx - (int64_t)bk * mn), col = rk % N; float sum = 0.0f;",
        "        for (int32_t sp = 0; sp < split_k; ++sp) sum += partial[((int64_t)bk * split_k + sp) * mn + rk];",
        f"        O[idx] = {'f32_to_bf16_rn(' + sc_val + ')' if out_bf16 else sc_val};",
        "    }",
    ]
    ep_pbinds_sk = tuple((pn, "ep_in", str(i)) for i, (_, pn, ct) in enumerate(ep_p) if ct == "ptr")
    return _emit_tc_kernel(
        kname=kname, helpers=[TC_NVRTC_PRELUDE, *ep_fn], params=params, body_stmts=body,
        program_kind="tc_gemm_splitk_s2", monoid_kind=MonoidKind.SUM, tile_config=(("split_k", split_k), ("vec", 4)),
        epilogue_ops=eff_eps, threads=256, smem_bytes=0, features=("tc_splitk_reduce", "vec4", *ep_f),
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


def lower_tc_gemm_to_sm120_cuda(prog: TileMonoidProgram | None = None, *, bm: int | None = None, bn: int | None = None, bk: int | None = None, stages: int | None = None, plan: ParetoTilePlan | None = None, swizzle_bits: int | None = None, swizzle_base: int | None = None, swizzle_shift: int | None = None, epilogue_ops: Sequence[Any] = (), is_fp8: bool = False, is_nvfp4: bool = False, scale_mode: ScaleGranularity | None = None, out_bf16: bool | None = None, weight_codec: CodecExpr | None = None, act_codomain: ExecCodomain | None = None, skip_fwht: bool = False, kernel_name: str | None = None) -> Sm120JitKernelSource:
    if prog is not None:
        from dataclasses import replace as _rpl
        from .tile_monoid_ir import reject_dense_int8_materialization
        reject_dense_int8_materialization(_rpl(prog, weight_codec=weight_codec) if weight_codec is not None else prog)
    eff_plan = _resolve_plan(prog, plan)
    eff_bm, eff_bn, eff_bk, eff_stages = _resolve_gemm_tile(eff_plan, bm, bn, bk, stages)
    eff_sc = scale_mode if scale_mode is not None else (ScaleGranularity.PER_TENSOR if is_fp8 else ScaleGranularity.NONE)
    eff_wc = None if (is_fp8 or is_nvfp4) else (weight_codec if weight_codec is not None else (getattr(prog, "weight_codec", None) if prog is not None else None))
    return _emit_unified_tc_gemm(prog, bm=eff_bm, bn=eff_bn, bk=eff_bk, stages=eff_stages, is_fp8=is_fp8, is_nvfp4=is_nvfp4, scale_mode=eff_sc, weight_codec=eff_wc, act_codomain=act_codomain, out_bf16=out_bf16, epilogue_ops=epilogue_ops, skip_fwht=skip_fwht, kernel_name=kernel_name, plan=eff_plan, swizzle_bits=swizzle_bits, swizzle_base=swizzle_base, swizzle_shift=swizzle_shift)


def lower_tc_splitk_gemm_to_sm120_cuda(prog: TileMonoidProgram | None = None, *, split_k: int | None = None, bm: int | None = None, bn: int | None = None, bk: int | None = None, stages: int | None = None, plan: ParetoTilePlan | None = None, swizzle_bits: int | None = None, swizzle_base: int | None = None, swizzle_shift: int | None = None, epilogue_ops: Sequence[Any] = (), is_fp8: bool = False, is_nvfp4: bool = False, scale_mode: ScaleGranularity | None = None, out_bf16: bool | None = None, weight_codec: CodecExpr | None = None, act_codomain: ExecCodomain | None = None, skip_fwht: bool = False, kernel_name: str | None = None) -> tuple[Sm120JitKernelSource, Sm120JitKernelSource]:
    eff_plan = _resolve_plan(prog, plan)
    eff_sk = int(eff_plan.split_factor if split_k is None else split_k)
    if eff_sk < 2:
        raise ValueError(f"split_k must be >= 2, got {eff_sk}")
    eff_bm, eff_bn, eff_bk, eff_stages = _resolve_gemm_tile(eff_plan, bm, bn, bk, stages)
    eff_sc = scale_mode if scale_mode is not None else (ScaleGranularity.PER_TENSOR if is_fp8 else ScaleGranularity.NONE)
    eff_wc = None if (is_fp8 or is_nvfp4) else (weight_codec if weight_codec is not None else (getattr(prog, "weight_codec", None) if prog is not None else None))
    s1 = _emit_unified_tc_gemm(prog, bm=eff_bm, bn=eff_bn, bk=eff_bk, stages=eff_stages, split_k=eff_sk, is_fp8=is_fp8, is_nvfp4=is_nvfp4, scale_mode=eff_sc, weight_codec=eff_wc, act_codomain=act_codomain, out_bf16=False, skip_fwht=skip_fwht, kernel_name=(f"{kernel_name}_s1" if kernel_name else None), plan=eff_plan, swizzle_bits=swizzle_bits, swizzle_base=swizzle_base, swizzle_shift=swizzle_shift)
    return s1, _emit_splitk_reduce(sanitize_ident(f"{kernel_name or s1.kernel_name}_reduce"), _collect_epilogues(prog, epilogue_ops), _resolve_out_bf16(prog, out_bf16), eff_sk)


# ---- 3. Composable SM120 Tensor-Core FlashAttention Suite (Fwd, Paged, Split-KV, Dual-View, Bwd) ----


def _ep_wrap(val_expr: str, col_expr: str, idx_expr: str, has_ep: bool, ep_call_suffix: str) -> str:
    return f"tc_apply_ep({val_expr}, {col_expr}, {idx_expr}{ep_call_suffix})" if has_ep else val_expr


@dataclass(frozen=True)
class _FaConfig:
    bq: int; bkv: int; head_dim: int; causal: bool; causal_diag: int; window_size: int; softcap: float; scale: float; save_lse: bool
    d16: int; k_tiles: int; d_n8: int; kv_n8: int; kv_k16: int; rows_per_it: int; load_iters: int; smem_it_bytes: int; row16_bytes: int
    scale_l2: float; has_softcap: bool; has_window: bool


@dataclass(frozen=True)
class _FaFwdCtx:
    plan: ParetoTilePlan; cfg: _FaConfig; eff_eps: tuple[EpilogueOp, ...]; ep_fn_lines: list[str]
    ep_params: list[tuple[str, str, str]]; ep_feats: list[str]; ep_call_suffix: str


def _resolve_fa_config(
    prog: TileMonoidProgram | None, *, bq: int, bkv: int, head_dim: int | None, causal: bool | None,
    softcap: float | None, window_size: int | None, scale: float | None, causal_diag: int | None,
    save_lse: bool | None, default_save_lse: bool = True, require_bkv64: bool = False,
) -> _FaConfig:
    if require_bkv64 and (bq != 64 or bkv != 64):
        raise ValueError(f"TC FlashAttention backward requires bq=64, bkv=64 (4 warps x 16), got bq={bq}, bkv={bkv}")
    if bq != 64 or bkv not in (32, 64):
        raise ValueError(f"TC FlashAttention requires bq=64 and bkv in {{32, 64}}, got bq={bq}, bkv={bkv}")
    ir_hd, ir_causal, ir_diag, ir_win, ir_cap, ir_scale, ir_lse = 64, True, 1, 0, 0.0, None, default_save_lse
    if prog is not None:
        type_check_program(prog)
        meta: dict[str, Any] = dict(prog.metadata)
        ep_pd: dict[str, Any] = dict(prog.epilogue.params)
        ir_hd = int(meta["D_k"]) if "D_k" in meta else (int(prog.inputs[0].shape[-1]) if prog.inputs else 64)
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
    if eff_hd not in (64, 128):
        raise ValueError(f"head_dim must be in {{64, 128}}, got head_dim={eff_hd}")
    eff_scale = float(scale) if scale is not None else (float(ir_scale) if ir_scale is not None else 1.0 / math.sqrt(eff_hd))
    eff_cap, eff_win, d16 = float(ir_cap if softcap is None else softcap), int(ir_win if window_size is None else window_size), eff_hd // 8
    rows_per_it = 128 // d16
    return _FaConfig(bq, bkv, eff_hd, bool(ir_causal if causal is None else causal), int(ir_diag if causal_diag is None else causal_diag), eff_win, eff_cap, eff_scale, bool(ir_lse if save_lse is None else save_lse), d16, eff_hd // 16, d16, bkv // 8, bkv // 16, rows_per_it, bkv // rows_per_it, rows_per_it * d16 * 16, 16 * d16 * 16, eff_scale * _LOG2E, eff_cap > 0.0, eff_win > 0)


def _prepare_fa_fwd(prog: TileMonoidProgram | None, *, bq: int | None, bkv: int | None, head_dim: int | None, causal: bool | None, softcap: float | None, window_size: int | None, scale: float | None, causal_diag: int | None, save_lse: bool | None, epilogue_ops: Sequence[Any], plan: ParetoTilePlan | None, default_save_lse: bool = True) -> _FaFwdCtx:
    eff_plan = _resolve_plan(prog, plan)
    cfg = _resolve_fa_config(prog, bq=int(eff_plan.bm if bq is None else bq), bkv=int(eff_plan.bk if bkv is None else bkv), head_dim=head_dim, causal=causal, softcap=softcap, window_size=window_size, scale=scale, causal_diag=causal_diag, save_lse=save_lse, default_save_lse=default_save_lse)
    eff_eps = _collect_epilogues(prog, epilogue_ops)
    return _FaFwdCtx(eff_plan, cfg, eff_eps, *_emit_epilogue_fn(eff_eps, res_is_bf16=True))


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


def _emit_fa_output_store(cfg: _FaConfig, *, batch_var: str, has_ep: bool, ep_call_suffix: str, partial_f32: bool = False) -> list[str]:
    ln2_lit = fmt_f32(_LN2)
    lines = ["    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f, inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;"]
    for ri, qg, mv, lv, il, c0, c1 in ((0, "qg0", "m0", "l0", "inv_l0", "0", "1"), (1, "qg1", "m1", "l1", "inv_l1", "2", "3")):
        if partial_f32:
            lines.append(f"    if ({qg} < Q_len) {{ float* row_o{ri} = O_part_b + static_cast<int64_t>({qg}) * HEAD_DIM;\n        #pragma unroll\n        for (int d = 0; d < D_N8; ++d) {{ const int32_t c0 = d * 8 + tid4 * 2; row_o{ri}[c0] = rO[d][{c0}] * {il}; row_o{ri}[c0 + 1] = rO[d][{c1}] * {il}; }} if (tid4 == 0) LSE_part_b[{qg}] = ({lv} > 0.0f) ? ({mv} * {ln2_lit} + logf({lv})) : -__uint_as_float(0x7F800000U); }}")
        else:
            v0, v1 = _ep_wrap(f"rO[d][{c0}] * {il}", "c0", f"row_off{ri} + c0", has_ep, ep_call_suffix), _ep_wrap(f"rO[d][{c1}] * {il}", "c0 + 1", f"row_off{ri} + c0 + 1", has_ep, ep_call_suffix)
            lse_st = f" if (LSE != nullptr && tid4 == 0) LSE[static_cast<int64_t>({batch_var}) * Q_len + {qg}] = ({lv} > 0.0f) ? ({mv} * {ln2_lit} + logf({lv})) : -__uint_as_float(0x7F800000U);" if cfg.save_lse else ""
            lines.append(f"    if ({qg} < Q_len) {{ const int64_t row_off{ri} = (static_cast<int64_t>({batch_var}) * Q_len + {qg}) * HEAD_DIM; uint16_t* row_o{ri} = O_b + static_cast<int64_t>({qg}) * HEAD_DIM;\n        #pragma unroll\n        for (int d = 0; d < D_N8; ++d) {{ const int32_t c0 = d * 8 + tid4 * 2; *reinterpret_cast<uint32_t*>(row_o{ri} + c0) = pack_bf16x2({v0}, {v1}); }}{lse_st} }}")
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
    ptr_bindings: tuple[tuple[str, str, str], ...] = (),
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
        *_emit_fa_output_store(cfg, batch_var=batch_var, has_ep=bool(ep_fn), ep_call_suffix=ep_suf, partial_f32=partial_f32),
    ]
    return _emit_tc_kernel(
        kname=kname, helpers=helpers, params=params, body_stmts=body, program_kind=kernel_kind, monoid_kind=MonoidKind.ONLINE_SOFTMAX,
        tile_config=tile_config, epilogue_ops=eff_eps, threads=128, smem_bytes=smem_tiles * cfg.bkv * cfg.d16 * 16,
        features=[swz_tag if f == "__SWZ_TAG__" else f for f in features],
        stage_role=StageRole.TC_SPLITKV_FA_S1 if kernel_kind == KernelKind.TC_SPLITKV_FA_S1 else StageRole.TC_FA,
        output_param_names=tuple(p[1] for p in params if p[2] == "ptr" and p[1] in ("O", "O_partial", "LSE", "LSE_partial")), launch_bounds=128,
        ptr_bindings=ptr_bindings,
    )


def _emit_standard_fa_stage1(ctx: _FaFwdCtx, *, kname: str, pfx: str, split_kv: int | None, extra_helpers: Sequence[str] = (), extra_feats: Sequence[str] = (), extra_tcfg: tuple[tuple[str, Any], ...] = (), swizzle_bits: int | None = None, swizzle_base: int | None = None, swizzle_shift: int | None = None) -> Sm120JitKernelSource:
    cfg, is_skv = ctx.cfg, split_kv is not None
    swz, qk, pv = f"{pfx}_swz16", f"{pfx}_qk_mma", f"{pfx}_pv_mma"
    params: list[tuple[str, str, str]] = [
        ("const uint16_t* __restrict__ Q", "Q", "ptr"), ("const uint16_t* __restrict__ K", "K", "ptr"), ("const uint16_t* __restrict__ V", "V", "ptr"),
        *([("float* __restrict__ O_partial", "O_partial", "ptr"), ("float* __restrict__ LSE_partial", "LSE_partial", "ptr")] if is_skv else [("uint16_t* __restrict__ O", "O", "ptr"), *([("float* __restrict__ LSE", "LSE", "ptr")] if cfg.save_lse else [])]),
        ("int32_t batch", "batch", "i32"), ("int32_t Q_len", "Q_len", "i32"), ("int32_t KV_len", "KV_len", "i32"), *([] if is_skv else ctx.ep_params),
    ]
    header_setup = [
        "    const int32_t q0 = static_cast<int32_t>(blockIdx.x) * BQ, sp = static_cast<int32_t>(blockIdx.y), b = static_cast<int32_t>(blockIdx.z); if (b >= batch || sp >= SPLIT_KV || q0 >= Q_len) return;" if is_skv
        else "    const int32_t q0 = static_cast<int32_t>(blockIdx.x) * BQ, b = static_cast<int32_t>(blockIdx.y); if (b >= batch || q0 >= Q_len) return;",
        *_emit_fa_common_thread_and_ro_init(),
        "    const uint16_t* Q_b = Q + static_cast<int64_t>(b) * Q_len * HEAD_DIM, *K_b = K + static_cast<int64_t>(b) * KV_len * HEAD_DIM, *V_b = V + static_cast<int64_t>(b) * KV_len * HEAD_DIM;",
        "    const int64_t part_bh = static_cast<int64_t>(sp) * batch + b; float* O_part_b = O_partial + part_bh * Q_len * HEAD_DIM, *LSE_part_b = LSE_partial + part_bh * Q_len;" if is_skv else "    uint16_t* O_b = O + static_cast<int64_t>(b) * Q_len * HEAD_DIM;",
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


def _resolve_fa_kv_codec_helpers(prog: TileMonoidProgram | None, kv_codec: CodecExpr | None) -> tuple[CodecExpr | None, list[str], list[str]]:
    eff_kvc = kv_codec if kv_codec is not None else (getattr(prog, "kv_codec", None) if prog is not None else None)
    if eff_kvc is None:
        return None, [], []
    dec_src = emit_codec_cuda(lower_codec_expr(eff_kvc, direction=Direction.DECODE, skip_fwht=bool(getattr(eff_kvc, "basis_hoisted_qk", True))), "tc_fa_kv_codec_decode")
    return eff_kvc, [dec_src], [f"kv_codec:{eff_kvc.label()}"]


def lower_tc_streaming_softmax_to_sm120_cuda(
    prog: TileMonoidProgram | None = None, *,
    is_bwd: bool = False, paged: bool = False, split_kv: int = 1, dual_view_kv: Any = None,
    bq: int | None = None, bkv: int | None = None, head_dim: int | None = None,
    page_size: int | None = None, num_q_heads: int | None = None, num_kv_heads: int | None = None,
    causal: bool | None = None, softcap: float | None = None, window_size: int | None = None,
    scale: float | None = None, causal_diag: int | None = None, save_lse: bool | None = None,
    norm_eps: float | None = None, rope_style: str | None = None,
    epilogue_ops: Sequence[Any] = (), kernel_name: str | None = None, plan: ParetoTilePlan | None = None,
    swizzle_bits: int | None = None, swizzle_base: int | None = None, swizzle_shift: int | None = None,
    kv_codec: CodecExpr | None = None,
) -> tuple[Sm120JitKernelSource, ...]:
    """Single parameterized SM120 C2 online-softmax TC transducer (standard, bwd, paged, split-KV, dual-view)."""
    meta: dict[str, Any] = dict(prog.metadata) if prog is not None else {}
    eff_bwd = bool(is_bwd or (prog is not None and prog.ad_phase == ADPhase.BACKWARD))
    dv = dual_view_kv if dual_view_kv is not None else (getattr(prog, "dual_view_kv", None) if prog is not None else None)
    eff_paged = bool(paged or (prog is not None and prog.indirect_domain is not None and dv is None and not eff_bwd))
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
        ctx = _prepare_fa_fwd(prog, bq=bq, bkv=bkv, head_dim=head_dim, causal=causal, softcap=softcap, window_size=window_size, scale=scale, causal_diag=causal_diag, save_lse=save_lse, epilogue_ops=epilogue_ops, plan=plan, default_save_lse=True)
        cfg = ctx.cfg
        half_d, pairs_per_lane, inv_d = cfg.head_dim // 2, (cfg.head_dim // 2) // 32, 1.0 / float(cfg.head_dim)
        dv_flags = [r_style, *(["nonorm"] if not apply_k_norm else []), *(["norope"] if not apply_k_rope else (["invrope"] if rope_inverse else []))]
        kname = sanitize_ident(kernel_name or f"sm120_tc_dv_fa_{prog.name if prog is not None else 'dual_view_fa'}_{'_'.join([f'd{cfg.head_dim}', f'q{cfg.bq}kv{cfg.bkv}', *dv_flags, *_fa_guard_tags(cfg, eff_eps=ctx.eff_eps)])}")
        params = [("const uint16_t* __restrict__ Q", "Q", "ptr"), ("const uint16_t* __restrict__ U", "U", "ptr"), ("const float* __restrict__ w_k", "w_k", "ptr"), ("const float* __restrict__ cos_buf", "cos_buf", "ptr"), ("const float* __restrict__ sin_buf", "sin_buf", "ptr"), ("uint16_t* __restrict__ O", "O", "ptr"), *([("float* __restrict__ LSE", "LSE", "ptr")] if cfg.save_lse else []), ("int32_t batch", "batch", "i32"), ("int32_t Q_len", "Q_len", "i32"), ("int32_t KV_len", "KV_len", "i32"), *ctx.ep_params]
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
            "    const uint16_t* Q_b = Q + static_cast<int64_t>(b) * Q_len * HEAD_DIM, *U_b = U + static_cast<int64_t>(b) * KV_len * HEAD_DIM; uint16_t* O_b = O + static_cast<int64_t>(b) * Q_len * HEAD_DIM;",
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
        ctx = _prepare_fa_fwd(prog, bq=bq, bkv=bkv, head_dim=head_dim, causal=causal, softcap=softcap, window_size=window_size, scale=scale, causal_diag=causal_diag, save_lse=save_lse, epilogue_ops=epilogue_ops, plan=plan, default_save_lse=False)
        cfg = ctx.cfg
        ir_ps = int(prog.indirect_domain.page_size) if (prog is not None and prog.indirect_domain is not None and prog.indirect_domain.page_size > 0) else int(meta.get("page_size", 16))
        ir_hq = int(meta.get("num_q_heads", 1))
        eff_ps = int(ir_ps if page_size is None else page_size)
        if eff_ps < 1:
            raise ValueError(f"page_size must be >= 1, got page_size={eff_ps}")
        eff_hq, eff_hkv = max(1, int(ir_hq if num_q_heads is None else num_q_heads)), max(1, int(meta.get("num_kv_heads", ir_hq) if num_kv_heads is None else num_kv_heads))
        if eff_hq % eff_hkv != 0:
            raise ValueError(f"num_q_heads ({eff_hq}) must be divisible by num_kv_heads ({eff_hkv})")
        gqa_ratio = eff_hq // eff_hkv
        kname = sanitize_ident(kernel_name or f"sm120_tc_paged_fa_{prog.name if prog is not None else 'paged_fa'}_{'_'.join([f'd{cfg.head_dim}', f'p{eff_ps}', f'hq{eff_hq}hkv{eff_hkv}', f'q{cfg.bq}kv{cfg.bkv}', *_fa_guard_tags(cfg, eff_eps=ctx.eff_eps)])}")
        params = [("const uint16_t* __restrict__ Q", "Q", "ptr"), ("const uint16_t* __restrict__ K_cache", "K_cache", "ptr"), ("const uint16_t* __restrict__ V_cache", "V_cache", "ptr"), ("const int32_t* __restrict__ block_tables", "block_tables", "ptr"), ("const int32_t* __restrict__ seq_lens", "seq_lens", "ptr"), ("uint16_t* __restrict__ O", "O", "ptr"), *([("float* __restrict__ LSE", "LSE", "ptr")] if cfg.save_lse else []), ("int32_t batch_seqs", "batch_seqs", "i32"), ("int32_t Q_len", "Q_len", "i32"), ("int32_t max_pages", "max_pages", "i32"), *ctx.ep_params]
        diag_expr = f"{int(causal_diag)}" if causal_diag is not None else "((KV_len >= Q_len) ? (KV_len - Q_len + 1) : 1)"
        header_setup = [
            "    const int32_t q0 = static_cast<int32_t>(blockIdx.x) * BQ, b_flat = static_cast<int32_t>(blockIdx.y), b_seq = b_flat / NUM_Q_HEADS, h_kv = (b_flat - b_seq * NUM_Q_HEADS) / GQA_RATIO; if (b_seq >= batch_seqs || q0 >= Q_len) return;",
            "    const int32_t KV_len = seq_lens[b_seq]; const int32_t* bt = block_tables + static_cast<int64_t>(b_seq) * max_pages;",
            *_emit_fa_common_thread_and_ro_init(),
            "    const uint16_t* Q_b = Q + static_cast<int64_t>(b_flat) * Q_len * HEAD_DIM; uint16_t* O_b = O + static_cast<int64_t>(b_flat) * Q_len * HEAD_DIM;",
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
        ),)

    ctx = _prepare_fa_fwd(prog, bq=bq, bkv=bkv, head_dim=head_dim, causal=causal, softcap=softcap, window_size=window_size, scale=scale, causal_diag=causal_diag, save_lse=save_lse, epilogue_ops=epilogue_ops, plan=plan, default_save_lse=True)
    cfg = ctx.cfg
    eff_skv = max(1, int(split_kv if split_kv > 1 else ctx.plan.split_factor))
    eff_kvc, kv_helpers, kv_feats = _resolve_fa_kv_codec_helpers(prog, kv_codec)
    if eff_skv > 1:
        kbase = sanitize_ident(kernel_name or f"sm120_tc_splitkv_{prog.name if prog is not None else 'fa'}_{'_'.join([f'skv{eff_skv}', f'd{cfg.head_dim}', f'q{cfg.bq}kv{cfg.bkv}', *_fa_guard_tags(cfg, include_lse=False)])}")
        stage1 = _emit_standard_fa_stage1(ctx, kname=sanitize_ident(f"{kbase}_s1_partial"), pfx="tc_skv", split_kv=eff_skv, extra_helpers=kv_helpers, extra_feats=kv_feats, extra_tcfg=(("kv_codec", eff_kvc.label()),) if eff_kvc is not None else (), swizzle_bits=swizzle_bits, swizzle_base=swizzle_base, swizzle_shift=swizzle_shift)
        eff_save_lse = bool(True if save_lse is None else save_lse)
        s2_params = [("const float* __restrict__ O_partial", "O_partial", "ptr"), ("const float* __restrict__ LSE_partial", "LSE_partial", "ptr"), ("uint16_t* __restrict__ O", "O", "ptr"), *([("float* __restrict__ LSE", "LSE", "ptr")] if eff_save_lse else []), ("int32_t batch", "batch", "i32"), ("int32_t Q_len", "Q_len", "i32"), *ctx.ep_params]
        s2_body = [
            f"    constexpr int SPLIT_KV = {eff_skv}, HEAD_DIM = {cfg.head_dim};",
            "    const int32_t q = static_cast<int32_t>(blockIdx.x), b = static_cast<int32_t>(blockIdx.y), d = static_cast<int32_t>(threadIdx.x); if (b >= batch || q >= Q_len || d >= HEAD_DIM) return;",
            "    const int64_t bh_q_stride = static_cast<int64_t>(batch) * Q_len, lse_off = static_cast<int64_t>(b) * Q_len + q; float lse_vals[SPLIT_KV], m_max = -__uint_as_float(0x7F800000U);",
            "    #pragma unroll\n    for (int sp = 0; sp < SPLIT_KV; ++sp) { const float lv = LSE_partial[static_cast<int64_t>(sp) * bh_q_stride + lse_off]; lse_vals[sp] = lv; if (lv > -1.0e30f && lv > m_max) m_max = lv; }",
            "    float acc = 0.0f, sum_w = 0.0f, final_lse = -__uint_as_float(0x7F800000U);",
            "    if (m_max > -1.0e30f) {\n        #pragma unroll\n        for (int sp = 0; sp < SPLIT_KV; ++sp) { const float lv = lse_vals[sp]; if (lv > -1.0e30f) { const float w = expf(lv - m_max); sum_w += w; acc = fmaf(w, O_partial[(static_cast<int64_t>(sp) * bh_q_stride + lse_off) * HEAD_DIM + d], acc); } }\n        final_lse = (sum_w > 0.0f) ? (m_max + logf(sum_w)) : -__uint_as_float(0x7F800000U); }",
            f"    const float out_val = (sum_w > 0.0f) ? (acc / sum_w) : 0.0f; const int64_t out_idx = lse_off * HEAD_DIM + d; (void)out_idx; O[out_idx] = f32_to_bf16_rn({_ep_wrap('out_val', 'd', 'out_idx', bool(ctx.ep_fn_lines), ctx.ep_call_suffix)});",
            *(["    if (d == 0 && LSE != nullptr) LSE[lse_off] = final_lse;"] if eff_save_lse else []),
        ]
        ep_pbinds_fa = tuple((pn, "ep_in", str(i)) for i, (_, pn, ct) in enumerate(ctx.ep_params) if ct == "ptr")
        stage2 = _emit_tc_kernel(
            kname=sanitize_ident(f"{kbase}_s2_combine"), helpers=[TC_NVRTC_PRELUDE, *ctx.ep_fn_lines], params=s2_params, body_stmts=s2_body,
            program_kind="tc_splitkv_fa_s2", monoid_kind=MonoidKind.ONLINE_SOFTMAX, tile_config=(("split_kv", eff_skv), ("head_dim", cfg.head_dim), ("save_lse", eff_save_lse)),
            epilogue_ops=ctx.eff_eps, threads=cfg.head_dim, smem_bytes=0,
            features=["alg_c1_lifted_lse_combine", "empty_partition_neginf_safe", f"split_kv={eff_skv}", f"head_dim={cfg.head_dim}", f"tile={cfg.bq}x{cfg.bkv}", *_fa_guard_features(cfg), *(["save_lse"] if eff_save_lse else []), *ctx.ep_feats],
            stage_role=StageRole.TC_SPLITKV_FA_S2, output_param_names=tuple(p[1] for p in s2_params if p[2] == "ptr" and p[1] in ("O", "LSE")), launch_bounds=cfg.head_dim,
            ptr_bindings=(("O_partial", "scratch_in", "splitkv_partial"), ("LSE_partial", "scratch_in", "splitkv_lse"), ("O", "out_edge", "0"), *([("LSE", "out_edge", "1")] if eff_save_lse else ()), *ep_pbinds_fa),
        )
        return stage1, stage2
    kname = sanitize_ident(kernel_name or f"sm120_tc_fa_{prog.name if prog is not None else 'fa'}_{'_'.join([f'd{cfg.head_dim}', f'q{cfg.bq}kv{cfg.bkv}', *_fa_guard_tags(cfg, eff_eps=ctx.eff_eps)])}")
    return (_emit_standard_fa_stage1(ctx, kname=kname, pfx="tc_fa", split_kv=None, extra_helpers=kv_helpers, extra_feats=[*(["save_lse"] if cfg.save_lse else []), *kv_feats, *ctx.ep_feats], extra_tcfg=(("kv_codec", eff_kvc.label()),) if eff_kvc is not None else (), swizzle_bits=swizzle_bits, swizzle_base=swizzle_base, swizzle_shift=swizzle_shift),)


def compile_and_load_tc_kernel(source: Sm120JitKernelSource, *, device: int = 0, cache: Sm120JitCache | None = None) -> Sm120CompiledKernel:
    return (cache or get_default_sm120_jit_cache()).get_or_compile(source, device=device)


__all__ = [
    "compile_and_load_tc_kernel", "lower_tc_gemm_to_sm120_cuda",
    "lower_tc_splitk_gemm_to_sm120_cuda", "lower_tc_streaming_softmax_to_sm120_cuda",
]
