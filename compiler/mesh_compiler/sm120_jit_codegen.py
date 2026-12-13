# SPDX-License-Identifier: Apache-2.0
"""Compositional TileMonoidIR -> SM120 Single-Kernel JIT Codegen & NVRTC Cache."""

from __future__ import annotations

from .node_annotations import ADPhase

from .operation_types import IndirectDirection

from .operation_types import ActivationKind, BindingRole, IndexMapKind, PointwiseKind, ScalarBinaryOp, ScalarCmpOp, ScalarUnaryOp, StageRole

from .codec_types import BUFFER_ABI, BufferDtype, ScaleGranularity, Direction, ExecCodomain

import hashlib
import math
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, assert_never

from .abi_schema import TAIL_SCALE_ALIGN_BYTES, emit_tail_scale_offset_c_expr, tail_scale_offset_bytes
from .algebra import (
    ALG_C0_COMM, ALG_C1_LIFTED, ALG_C2_INTERVAL, ONLINE_LSE_COMBINE_IR, WELFORD_COMBINE_IR,
    FrameCastOp, IndexMapOp, MonoidCombineIR, PointwiseOp, RowFoldOp,
    ScalarBinary, ScalarConst, ScalarExpr, ScalarSelect, ScalarUnary, ScalarVar, ScanOp,
    classify_monoid_algebra, scalar_expr_from_op, scalar_expr_unary_activation, tile_op_label,
)
from .basis_gauge_types import (
    IndirectMode,
    MonoidKind,
    ScanDirection,
    parse_indirect_mode,
    parse_monoid_kind,
    parse_scan_direction,
    parse_tile_monoid_metadata,
    type_check_program,
)
from .codec_algebra import CodecExpr
from .codec_micro_ir import CodecMicroProgram, emit_codec_cuda, lower_codec_expr
from .contract_ir import ATOM_STORAGE, TensorAtom
from .sm120_nvrtc_runtime import (
    SM120_COMMON_INCLUDE as _SM120_COMMON_INCLUDE,
    SM120_FULL_WARP_XOR_MASKS_DESC as _SM120_FULL_WARP_XOR_MASKS_DESC,
    SM120_WARP_SIZE as _SM120_WARP_SIZE,
    Sm120CompiledKernelBase,
    Sm120NvrtcCacheBase,
    cuda_codec_params_and_call_args as _cuda_codec_params_and_call_args,
    dedup_cuda_includes as _dedup_cuda_includes,
    emit_scalar_epilogue_ops as _emit_scalar_epilogue_stmts,
    extract_guard_bounds as _extract_guard_bounds,
    fmt_f32 as _fmt_f32,
    plan_sm120_cta_lut_preload as _plan_sm120_cta_lut_preload,
    sanitize_ident as _sanitize_ident,
)
from .tile_monoid_ir import (
    ContractNode,
    EpilogueNode,
    FpContract,
    MapCoordNode,
    ParetoTilePlan,
    TileMonoidProgram,
    TileTransferEdge,
    resolve_canonical_epilogue,
)
from .vreg_verifier import KernelLaunchContract

_NOOP_KINDS = ("", "none", "id", "identity")


@dataclass(frozen=True)
class EpilogueOp:
    """Composable post-fold epilogue operation compiled structurally via ``ScalarExpr`` or block transform."""
    def __post_init__(self) -> None:
        object.__setattr__(self, "kind", PointwiseKind(self.kind))


    kind: PointwiseKind
    params: tuple[tuple[str, Any], ...] = ()

    def param_dict(self) -> dict[str, Any]:
        return dict(self.params)

    @property
    def is_block_transform(self) -> bool:
        return self.kind in (PointwiseKind.FWHT64, PointwiseKind.IFWHT64)

    @property
    def is_quantize(self) -> bool:
        return self.kind in (PointwiseKind.QUANT_FP4, PointwiseKind.QUANT_FP8, PointwiseKind.QUANT_I8)

    @property
    def is_scalar_register_op(self) -> bool:
        return (not self.is_block_transform) and (not self.is_quantize)

    def resolved_scalar_expr(self) -> ScalarExpr | None:
        if not self.is_scalar_register_op:
            return None
        pd = self.param_dict()
        if isinstance(pd.get("expr"), ScalarExpr):
            return pd["expr"]
        if self.kind == PointwiseKind.BIAS:
            return ScalarBinary(ScalarBinaryOp.ADD, ScalarVar("x"), ScalarVar("bias"))
        if self.kind == PointwiseKind.RESIDUAL_ADD:
            beta = float(pd.get("beta", pd.get("value", 1.0)))
            rhs: ScalarExpr = ScalarVar("residual") if beta == 1.0 else ScalarBinary(ScalarBinaryOp.MUL, ScalarConst(beta), ScalarVar("residual"))
            return ScalarBinary(ScalarBinaryOp.ADD, ScalarVar("x"), rhs)
        if self.kind == PointwiseKind.SCALE:
            alpha = float(pd.get("alpha", pd.get("value", 1.0)))
            return ScalarVar("x") if alpha == 1.0 else ScalarBinary(ScalarBinaryOp.MUL, ScalarConst(alpha), ScalarVar("x"))
        if self.kind == PointwiseKind.SOFTCAP:
            cap = float(pd.get("cap", pd.get("softcap", pd.get("value", 0.0))))
            return ScalarVar("x") if cap <= 0.0 else scalar_expr_from_op(PointwiseKind.SOFTCAP, alpha=cap)
        ex = scalar_expr_from_op(self.kind, alpha=float(pd.get("alpha", pd.get("value", 1.0))), beta=float(pd.get("beta", 0.0)))
        if ex == ScalarVar("x") and self.kind not in (PointwiseKind.COPY, PointwiseKind.CAST, PointwiseKind.ELEMENTWISE, PointwiseKind.POINTWISE, PointwiseKind.BIAS_BWD):
            raise ValueError(f"EpilogueOp kind={self.kind!r} does not lower to a ScalarExpr, block transform, or quantizer")
        return ex


def normalize_epilogue_ops(epilogue_ops: Sequence[Any]) -> tuple[EpilogueOp, ...]:
    """Normalize heterogeneous epilogue specs into canonical ``EpilogueOp`` tuples."""
    def kind(value: PointwiseKind | ActivationKind | str) -> PointwiseKind | None:
        if isinstance(value, PointwiseKind):
            return value
        if isinstance(value, ActivationKind):
            return None if value in (ActivationKind.NONE, ActivationKind.IDENTITY, ActivationKind.NONE_ACT) else PointwiseKind(value)
        token = value.strip().lower()
        return None if token in _NOOP_KINDS else PointwiseKind(token)

    out: list[EpilogueOp] = []
    for item in epilogue_ops:
        if isinstance(item, EpilogueOp):
            out.append(item)
        elif isinstance(item, EpilogueNode) or (hasattr(item, "kind") and hasattr(item, "params")):
            if (k := kind(item.expr_kind if isinstance(item, EpilogueNode) else item.kind)) is not None:
                out.append(EpilogueOp(k, tuple(item.params)))
        elif isinstance(item, str):
            if (k := kind(item)) is not None:
                out.append(EpilogueOp(k))
        elif isinstance(item, dict):
            if (k := kind(item["kind"])) is not None:
                out.append(EpilogueOp(k, tuple(sorted((x, v) for x, v in item.items() if x != "kind"))))
        elif isinstance(item, (tuple, list)) and len(item) >= 1:
            if (k := kind(item[0])) is None:
                continue
            if len(item) == 1:
                out.append(EpilogueOp(k))
            elif len(item) == 2 and isinstance(item[1], dict):
                out.append(EpilogueOp(k, tuple(sorted(item[1].items()))))
            elif len(item) == 2:
                pk = {PointwiseKind.SOFTCAP: "cap", PointwiseKind.SCALE: "alpha", PointwiseKind.RESIDUAL_ADD: "beta"}.get(k, "value")
                out.append(EpilogueOp(k, ((pk, item[1]),)))
            else:
                raise ValueError(f"Cannot parse epilogue tuple: {item!r}")
        else:
            raise TypeError(f"Unsupported epilogue op spec: {item!r}")
    return tuple(out)


@dataclass(frozen=True)
class Sm120JitKernelSource:
    """Generated specialized SM120 CUDA kernel source and launch ABI metadata (SIMT & TC)."""

    kernel_name: str
    cuda_source: str
    source_sha256: str
    program_kind: str
    monoid_kind: MonoidKind
    epilogue_ops: tuple[EpilogueOp, ...]
    param_names: tuple[str, ...]
    param_ctypes: tuple[str, ...]
    default_block: tuple[int, int, int]
    smem_bytes: int
    features: tuple[str, ...]
    transfer_emit_mode: str = "none"
    launch_contract: KernelLaunchContract | None = None
    tile_config: tuple[tuple[str, Any], ...] = ()
    stage_role: StageRole = StageRole.NONE
    output_param_names: tuple[str, ...] = ()
    weight_param_names: tuple[str, ...] = ()
    launch_grid: tuple[int, int, int] | None = None
    ptr_bindings: tuple[tuple[str, BindingRole, str], ...] = ()

    @property
    def kernel_kind(self) -> str:
        return self.program_kind

    def __post_init__(self) -> None:
        object.__setattr__(self, "monoid_kind", MonoidKind(self.monoid_kind))
        object.__setattr__(self, "stage_role", StageRole(self.stage_role))
        object.__setattr__(self, "ptr_bindings", tuple((name, BindingRole(role), key) for name, role, key in self.ptr_bindings))
        if self.launch_contract is None:
            object.__setattr__(
                self, "launch_contract",
                KernelLaunchContract(
                    kernel_name=self.kernel_name, required_block_dim=self.default_block,
                    min_smem_bytes=max(0, int(self.smem_bytes)), min_ptr_align_bytes=16,
                    launch_grid=self.launch_grid,
                ),
            )
        elif self.launch_grid is not None and self.launch_contract.launch_grid is None:
            object.__setattr__(self, "launch_contract", replace(self.launch_contract, launch_grid=self.launch_grid))


def _plan_num_warps(plan: ParetoTilePlan | None, *, min_warps: int = 1, max_warps: int = 32) -> int:
    if plan is None or int(plan.num_subgroups) <= 0:
        raise ValueError("SM120 SIMT lowering requires a solved ParetoTilePlan with num_subgroups > 0")
    return max(min_warps, min(max_warps, int(plan.num_subgroups)))


def _atom_is_bf16(atom: TensorAtom | None) -> bool:
    return atom == TensorAtom.BF16


def _c_elem_type(is_bf16: bool) -> str:
    return "uint16_t" if is_bf16 else "float"


def _load_expr(ptr_expr: str, is_bf16: bool) -> str:
    return f"bf16_to_f32({ptr_expr})" if is_bf16 else ptr_expr


def _store_expr(val_expr: str, is_bf16: bool) -> str:
    return f"f32_to_bf16_rn({val_expr})" if is_bf16 else val_expr


def _fma_expr(a: str, b: str, c: str, fp_contract: FpContract) -> str:
    return f"__fadd_rn(__fmul_rn({a}, {b}), {c})" if fp_contract == FpContract.IEEE_RN else f"fmaf({a}, {b}, {c})"


def _collect_effective_epilogues(
    prog: TileMonoidProgram | None, epilogue_ops: Sequence[Any], *, scalar_only: bool = False, emitter_label: str = "SIMT",
) -> tuple[EpilogueOp, ...]:
    """Merge canonical ``resolve_canonical_epilogue(prog)`` with explicit composed ``epilogue_ops``."""
    explicit = normalize_epilogue_ops(epilogue_ops)
    merged: list[EpilogueOp] = []
    seen = {op.kind for op in explicit}
    if prog is not None:
        cep = resolve_canonical_epilogue(prog)
        is_moe = prog.indirect_domain is not None and prog.indirect_domain.mode == IndirectMode.GROUPED_MOE

        def _add(op: EpilogueOp) -> None:
            if op.kind not in seen:
                merged.append(op)
                seen.add(op.kind)

        def _add_act(act: ActivationKind | None) -> None:
            if not act or act in (ActivationKind.IDENTITY, ActivationKind.NONE_ACT):
                return
            kind = PointwiseKind(act)
            if is_moe and (act in (ActivationKind.SWIGLU, ActivationKind.GEGLU) or scalar_expr_unary_activation(scalar_expr_from_op(kind)) is not None):
                return
            _add(EpilogueOp(kind))

        if cep.scalar_expr is not None:
            _add(EpilogueOp(PointwiseKind.SCALAR_EXPR, (("expr", cep.scalar_expr),)))
        else:
            if cep.alpha != 1.0:
                _add(EpilogueOp(PointwiseKind.SCALE, (("alpha", float(cep.alpha)),)))
            if cep.has_bias:
                _add(EpilogueOp(PointwiseKind.BIAS))
            if cep.softcap > 0.0:
                _add(EpilogueOp(PointwiseKind.SOFTCAP, (("cap", float(cep.softcap)),)))
            _add_act(cep.act)
        if cep.has_residual:
            _add(EpilogueOp(PointwiseKind.RESIDUAL_ADD, (("beta", float(cep.beta) if float(cep.beta) != 0.0 else 1.0),)))

        raw_decl = dict(prog.epilogue.params).get("epilogue_ops") or dict(prog.metadata).get("epilogue_ops") or ()
        out_atom = prog.epilogue.out_type.primary_atom if prog.epilogue.out_type is not None else (prog.outputs[0].primary_atom if prog.outputs else None)
        if cep.scalar_expr is None:
            for dop in normalize_epilogue_ops(raw_decl) if raw_decl else ():
                _add(dop)
            if cep.emit_fwht64:
                _add(EpilogueOp(PointwiseKind.FWHT64))
            if cep.quantizes_i8:
                _add(EpilogueOp(PointwiseKind.QUANT_I8))
            if cep.quantizes_fp8:
                _add(EpilogueOp(PointwiseKind.QUANT_FP8))

    merged.extend(explicit)
    res = tuple(op for op in merged if op.is_scalar_register_op) if scalar_only else tuple(merged)
    _ = emitter_label
    return res


def _resolve_transfer_mode(prog: TileMonoidProgram, transfer_node: TileTransferEdge | None) -> str:
    if transfer_node is not None:
        return "p2p_push_signal"
    return "st_release_sys" if (prog.collective_spec is not None or prog.collective_schedule or prog.fabric_schedule is not None) else "none"


def _transfer_tail_params_and_stmt(transfer_mode: str) -> tuple[list[tuple[str, str, str]], list[str], list[str]]:
    if transfer_mode == "none":
        return [], [], []
    return (
        [
            ("const uint32_t* __restrict__ vc_dev_seq", "vc_dev_seq", "ptr"),
            ("uint32_t* __restrict__ vc_dev_done", "vc_dev_done", "ptr"),
            ("uint32_t* __restrict__ vc_peer_flag", "vc_peer_flag", "ptr"),
            ("int32_t vc_id", "vc_id", "i32"),
        ],
        [
            "    if (vc_peer_flag != nullptr && vc_dev_seq != nullptr && vc_dev_done != nullptr) {",
            "        signal_vc_last_cta(vc_dev_seq, vc_dev_done, vc_peer_flag, vc_id);",
            "    }",
        ],
        [f"transfer:{transfer_mode}"],
    )


def _build_jit_source(
    *, kernel_name: str, helpers: list[str], body_lines: list[str], program_kind: str, monoid_kind: MonoidKind,
    epilogue_ops: tuple[EpilogueOp, ...], params: Sequence[tuple[str, str, str]], default_block: tuple[int, int, int],
    smem_bytes: int, features: Sequence[str], transfer_mode: str = "none", tile_config: tuple[tuple[str, Any], ...] = (),
    stage_role: StageRole = "", output_param_names: tuple[str, ...] = (), weight_param_names: tuple[str, ...] = (),
    launch_grid: tuple[int, int, int] | None = None, ptr_bindings: tuple[tuple[str, str, str], ...] = (),
) -> Sm120JitKernelSource:
    cuda_source = _dedup_cuda_includes("\n".join(helpers + body_lines) + "\n")
    return Sm120JitKernelSource(
        kernel_name=kernel_name, cuda_source=cuda_source, source_sha256=hashlib.sha256(cuda_source.encode("utf-8")).hexdigest(),
        program_kind=program_kind, monoid_kind=monoid_kind, epilogue_ops=epilogue_ops,
        param_names=tuple(p[1] for p in params), param_ctypes=tuple(p[2] for p in params), default_block=default_block,
        smem_bytes=smem_bytes, features=tuple(features), transfer_emit_mode=transfer_mode, tile_config=tile_config,
        stage_role=stage_role, output_param_names=output_param_names, weight_param_names=weight_param_names,
        launch_grid=launch_grid, ptr_bindings=ptr_bindings,
    )


def _emit_kernel(
    *, kernel_name: str, params: Sequence[tuple[str, str, str]], body_stmts: Sequence[str], program_kind: str, monoid_kind: MonoidKind,
    epilogue_ops: tuple[EpilogueOp, ...], default_block: tuple[int, int, int], smem_bytes: int, features: Sequence[str],
    stage_role: StageRole, output_param_names: tuple[str, ...], weight_param_names: tuple[str, ...] = (),
    extra_helpers: Sequence[str] = (), bf16: bool = False, atomic_bf16: bool = False, transfer_mode: str = "none",
    tile_config: tuple[tuple[str, Any], ...] = (), launch_bounds: int | None = None,
    launch_grid: tuple[int, int, int] | None = None, ptr_bindings: tuple[tuple[str, str, str], ...] = (),
) -> Sm120JitKernelSource:
    tx_p, tx_tail, tx_f = _transfer_tail_params_and_stmt(transfer_mode)
    full_params = [*params, *tx_p]
    helpers = [_SM120_COMMON_INCLUDE, *extra_helpers]
    _ = (bf16, atomic_bf16)
    lb = f"__launch_bounds__({launch_bounds})\n" if launch_bounds is not None else ""
    sig = ",\n    ".join(p[0] for p in full_params)
    body = [f'extern "C" __global__ void {lb}{kernel_name}(\n    {sig}) {{', *body_stmts, *tx_tail, "}"]
    return _build_jit_source(
        kernel_name=kernel_name, helpers=helpers, body_lines=body, program_kind=program_kind, monoid_kind=monoid_kind,
        epilogue_ops=epilogue_ops, params=full_params, default_block=default_block, smem_bytes=smem_bytes,
        features=[*features, *tx_f], transfer_mode=transfer_mode, tile_config=tile_config, stage_role=stage_role,
        output_param_names=output_param_names, weight_param_names=weight_param_names,
        launch_grid=launch_grid, ptr_bindings=ptr_bindings,
    )


def _step_params(prog: TileMonoidProgram) -> tuple[MapCoordNode | None, dict[str, Any]]:
    nd = next((n for n in prog.fold.body if isinstance(n, MapCoordNode)), None)
    return nd, (dict(nd.params) if nd is not None else {})


def _emit_blk64_quant_store(quant_mode: ExecCodomain, *, cols_var: str, need_sc_idx: bool = True) -> list[str]:
    """Emit shared block-64 INT8 or OCP MXFP8 (block-32 UE8M0) quantization + tail scale write."""
    if quant_mode == ExecCodomain.FP8:
        return [
            "        float m32 = fmaxf(fabsf(v0), fabsf(v1)); m32 = fmaxf(m32, __shfl_xor_sync(0xFFFFFFFFU, m32, 8)); m32 = fmaxf(m32, __shfl_xor_sync(0xFFFFFFFFU, m32, 4)); m32 = fmaxf(m32, __shfl_xor_sync(0xFFFFFFFFU, m32, 2)); m32 = fmaxf(m32, __shfl_xor_sync(0xFFFFFFFFU, m32, 1));",
            "        const uint32_t sc_u = __float_as_uint(fmaxf(m32 * (1.0f / 448.0f), 1.17549435e-38f));",
            "        const uint32_t exp_u = min(254U, max(1U, ((sc_u + 0x007FFFFFU) >> 23U) & 0xFFU));",
            "        const float inv_s = __uint_as_float((254U - exp_u) << 23U);",
            "        const uint16_t pk = pack_e4m3x2_rn(v0 * inv_s, v1 * inv_s);",
            f"        if (c0 < {cols_var}) O[row_off + c0] = static_cast<uint8_t>(pk & 0xFFU);",
            f"        if (c1 < {cols_var}) O[row_off + c1] = static_cast<uint8_t>(pk >> 8U);",
            f"        if ((lane & 15) == 0 && (c0 + 31) < {cols_var}) o_mxfp8_sf[(row_off >> 5) + (blk << 1) + (lane >> 4)] = static_cast<uint8_t>(exp_u);",
        ]
    sc_decl = ["        const int64_t sc_idx = (row_off + (static_cast<int64_t>(blk) << 6)) >> 6;"] if need_sc_idx else []
    return [
        "        const float amax = warp_reduce_max(fmaxf(fabsf(v0), fabsf(v1)));",
        "        const float sc = (amax > 1e-8f) ? (amax / 127.0f) : 1.0f, inv_sc = 1.0f / sc;",
        f"        if (c0 < {cols_var}) O[row_off + c0] = static_cast<int8_t>(__float2int_rn(fminf(127.0f, fmaxf(-127.0f, v0 * inv_sc))));",
        f"        if (c1 < {cols_var}) O[row_off + c1] = static_cast<int8_t>(__float2int_rn(fminf(127.0f, fmaxf(-127.0f, v1 * inv_sc))));",
        *sc_decl,
        "        if (lane == 0 && sc_idx < total_scale_blks) o_scales[sc_idx] = sc;",
    ]



# ---------------------------------------------------------------------------
# Specialized AST Lowering Emitters
# ---------------------------------------------------------------------------


def _emit_c0_row_reduce_kernel(
    prog: TileMonoidProgram, combine_kind: str, ep_ops: tuple[EpilogueOp, ...], kernel_name: str, transfer_mode: str, *, plan: ParetoTilePlan | None = None,
) -> Sm120JitKernelSource:
    n_warps = _plan_num_warps(plan)
    in_bf16 = _atom_is_bf16(prog.inputs[0].primary_atom if prog.inputs else TensorAtom.FP32)
    o_bf16 = _atom_is_bf16(prog.epilogue.out_type.primary_atom if prog.epilogue.out_type else TensorAtom.FP32)
    id_val, acc_expr, warp_fn = {
        "max": ("-__uint_as_float(0x7F800000U)", "fmaxf(acc, v)", "warp_reduce_max"),
        "min": ("__uint_as_float(0x7F800000U)", "fminf(acc, v)", "warp_reduce_min"),
    }.get(combine_kind, ("0.0f", "acc + v", "warp_reduce_sum"))
    ep_stmts, ep_params, ep_feats = _emit_scalar_epilogue_stmts("res", ep_ops, col_expr="row", out_idx_expr="out_idx", res_is_bf16=o_bf16, indent="        ")
    body = [
        f"    __shared__ float sm[{n_warps}];",
        "    const int32_t row = static_cast<int32_t>(blockIdx.x), b = static_cast<int32_t>(blockIdx.y); if (b >= batch || row >= M) return;",
        "    const int32_t tid = static_cast<int32_t>(threadIdx.x), warp = tid >> 5, lane = tid & 31;",
        f"    const int64_t row_off = (static_cast<int64_t>(b) * M + row) * K; float acc = {id_val};",
        f"    for (int32_t k = tid; k < K; k += static_cast<int32_t>(blockDim.x)) {{ const float v = {_load_expr('X[row_off + k]', in_bf16)}; acc = {acc_expr}; }}",
        f"    acc = {warp_fn}(acc); if (lane == 0) sm[warp] = acc; __syncthreads();",
        "    if (warp == 0) {",
        f"        float res = {warp_fn}((lane < {n_warps}) ? sm[lane] : {id_val});",
        "        if (lane == 0) { const int64_t out_idx = static_cast<int64_t>(b) * M + row;",
        *ep_stmts, f"            O[out_idx] = {_store_expr('res', o_bf16)};",
        "        }",
        "    }",
    ]
    return _emit_kernel(
        kernel_name=kernel_name, params=[(f"const {_c_elem_type(in_bf16)}* __restrict__ X", "X", "ptr"), (f"{_c_elem_type(o_bf16)}* __restrict__ O", "O", "ptr"), ("int32_t batch", "batch", "i32"), ("int32_t M", "M", "i32"), ("int32_t K", "K", "i32"), *ep_params],
        body_stmts=body, program_kind=prog.kind, monoid_kind=combine_kind, epilogue_ops=ep_ops,
        default_block=(n_warps * _SM120_WARP_SIZE, 1, 1), smem_bytes=n_warps * 4, features=[f"c0_reduce:{combine_kind}", *ep_feats],
        stage_role=StageRole.ROW_REDUCE, output_param_names=("O",), bf16=(in_bf16 or o_bf16),
        transfer_mode=transfer_mode, tile_config=(("num_warps", n_warps),),
    )


def _emit_c1_welford_kernel(
    prog: TileMonoidProgram, ep_ops: tuple[EpilogueOp, ...], kernel_name: str, transfer_mode: str, *, plan: ParetoTilePlan | None = None,
) -> Sm120JitKernelSource:
    n_warps = _plan_num_warps(plan)
    in_bf16 = _atom_is_bf16(prog.inputs[0].primary_atom if prog.inputs else TensorAtom.FP32)
    o_bf16 = _atom_is_bf16(prog.epilogue.out_type.primary_atom if prog.epilogue.out_type else TensorAtom.FP32)
    meta_d: dict[str, Any] = dict(prog.metadata)
    ep_d: dict[str, Any] = dict(prog.epilogue.params)
    eps = float(ep_d.get("eps", meta_d.get("eps", 1e-5)))
    emit_norm = bool(prog.epilogue.out_type is not None and len(prog.epilogue.out_type.shape) >= 3 and int(prog.epilogue.out_type.shape[-1]) == int(prog.k))
    scalar_eps = tuple(op for op in ep_ops if op.is_scalar_register_op)
    ep_stmts, ep_params, ep_feats = _emit_scalar_epilogue_stmts("nw_v", scalar_eps, col_expr="k", out_idx_expr="out_idx", res_is_bf16=o_bf16, indent="            ")
    welford_v = f"({_load_expr('X[row_off + k]', in_bf16)} - row_mean) * inv_std"
    norm_block = [
        "    __syncthreads();",
        f"    if (out_norm != nullptr) {{ const float row_mean = sm_m[0], inv_std = rsqrtf((sm_c[0] > 0.0f ? (sm_m2[0] / sm_c[0]) : 0.0f) + {_fmt_f32(eps)});",
        f"        for (int32_t k = tid; k < K; k += static_cast<int32_t>(blockDim.x)) {{ const int64_t out_idx = row_off + k; (void)out_idx; float nw_v = {welford_v};",
        *ep_stmts,
        f"            out_norm[out_idx] = {_store_expr('nw_v', o_bf16)}; }} }}",
    ] if emit_norm else []
    body = [
        f"    __shared__ float sm_c[{n_warps}], sm_m[{n_warps}], sm_m2[{n_warps}];",
        "    const int32_t row = static_cast<int32_t>(blockIdx.x), b = static_cast<int32_t>(blockIdx.y); if (b >= batch || row >= M) return;",
        "    const int32_t tid = static_cast<int32_t>(threadIdx.x), warp = tid >> 5, lane = tid & 31;",
        "    const int64_t row_off = (static_cast<int64_t>(b) * M + row) * K; float c = 0.0f, m = 0.0f, m2 = 0.0f;",
        f"    for (int32_t k = tid; k < K; k += static_cast<int32_t>(blockDim.x)) {{ const float x = {_load_expr('X[row_off + k]', in_bf16)}; c += 1.0f; const float delta = x - m; m += delta / c; m2 += delta * (x - m); }}",
        *[f"    chan_welford_combine(c, m, m2, __shfl_xor_sync(0xFFFFFFFFU, c, {int(m)}), __shfl_xor_sync(0xFFFFFFFFU, m, {int(m)}), __shfl_xor_sync(0xFFFFFFFFU, m2, {int(m)}));" for m in _SM120_FULL_WARP_XOR_MASKS_DESC],
        "    if (lane == 0) { sm_c[warp] = c; sm_m[warp] = m; sm_m2[warp] = m2; }",
        "    __syncthreads();",
        "    if (tid == 0) {",
        f"        float tc = sm_c[0], tm = sm_m[0], tm2 = sm_m2[0];\n        #pragma unroll\n        for (int w = 1; w < {n_warps}; ++w) chan_welford_combine(tc, tm, tm2, sm_c[w], sm_m[w], sm_m2[w]);",
        "        sm_c[0] = tc; sm_m[0] = tm; sm_m2[0] = tm2; const int64_t out_idx = static_cast<int64_t>(b) * M + row;",
        "        if (out_mean != nullptr) out_mean[out_idx] = tm; if (out_var != nullptr) out_var[out_idx] = (tc > 0.0f) ? (tm2 / tc) : 0.0f;",
        "    }",
        *norm_block,
    ]
    params = [
        (f"const {_c_elem_type(in_bf16)}* __restrict__ X", "X", "ptr"), ("float* __restrict__ out_mean", "out_mean", "ptr"),
        ("float* __restrict__ out_var", "out_var", "ptr"),
        *([(f"{_c_elem_type(o_bf16)}* __restrict__ out_norm", "out_norm", "ptr")] if emit_norm else []),
        ("int32_t batch", "batch", "i32"), ("int32_t M", "M", "i32"), ("int32_t K", "K", "i32"), *ep_params,
    ]
    return _emit_kernel(
        kernel_name=kernel_name, params=params, body_stmts=body, program_kind=prog.kind, monoid_kind=MonoidKind.WELFORD, epilogue_ops=ep_ops,
        default_block=(n_warps * _SM120_WARP_SIZE, 1, 1), smem_bytes=n_warps * 12,
        features=["c1_welford_chan", *(["welford_norm"] if emit_norm else []), *ep_feats], stage_role=StageRole.WELFORD,
        output_param_names=("out_mean", "out_var", *(["out_norm"] if emit_norm else [])),
        bf16=(in_bf16 or o_bf16), transfer_mode=transfer_mode, tile_config=(("num_warps", n_warps),),
    )


def _emit_c1_online_lse_kernel(
    prog: TileMonoidProgram, ep_ops: tuple[EpilogueOp, ...], kernel_name: str, transfer_mode: str, *, plan: ParetoTilePlan | None = None,
) -> Sm120JitKernelSource:
    n_warps = _plan_num_warps(plan)
    c_node = next((n for n in prog.fold.body if isinstance(n, ContractNode)), None)
    meta: dict[str, Any] = dict(prog.metadata)
    _, st_pd = _step_params(prog)
    softcap, scale = float(st_pd.get("softcap", meta.get("softcap", 0.0))), float(st_pd.get("scale", 1.0))
    mod_stmts, mod_feats = [], []
    if scale != 1.0:
        mod_stmts.append(f"        val *= {_fmt_f32(scale)};"); mod_feats.append(f"scale({scale:g})")
    if softcap > 0.0:
        mod_stmts.append(f"        val = {_fmt_f32(softcap)} * tanhf(val * {_fmt_f32(1.0 / softcap)});"); mod_feats.append(f"softcap({softcap:g})")
    ep_stmts, ep_params, ep_feats = _emit_scalar_epilogue_stmts("lse", ep_ops, col_expr="row", out_idx_expr="out_idx", res_is_bf16=False, indent="        ")
    if c_node is not None:
        h_bf16, w_bf16 = _atom_is_bf16(c_node.lhs.primary_atom), _atom_is_bf16(c_node.rhs.primary_atom)
        h_ty, w_ty = _c_elem_type(h_bf16), _c_elem_type(w_bf16)
        loop = [
            f"    if (row >= M) return;\n    const {h_ty}* h_row = H + static_cast<int64_t>(row) * D;",
            "    float m_loc = -__uint_as_float(0x7F800000U), s_loc = 0.0f;",
            "    for (int32_t v = tid; v < V; v += static_cast<int32_t>(blockDim.x)) {",
            f"        const {w_ty}* w_row = W + static_cast<int64_t>(v) * D; float val = 0.0f;",
            f"        for (int32_t d = 0; d < D; ++d) val = {_fma_expr(_load_expr('h_row[d]', h_bf16), _load_expr('w_row[d]', w_bf16), 'val', c_node.fp_contract)};",
            *mod_stmts, "        online_lse_pair(m_loc, s_loc, val, 1.0f);", "    }",
        ]
        params = [(f"const {h_ty}* __restrict__ H", "H", "ptr"), (f"const {w_ty}* __restrict__ W", "W", "ptr"), ("float* __restrict__ out_lse", "out_lse", "ptr"), ("int32_t M", "M", "i32"), ("int32_t V", "V", "i32"), ("int32_t D", "D", "i32"), *ep_params]
        out_idx_e, need_bf16, c_feats = "static_cast<int64_t>(row)", (h_bf16 or w_bf16), ["fused_contract_lse"]
    else:
        in_bf16 = _atom_is_bf16(prog.inputs[0].primary_atom if prog.inputs else TensorAtom.FP32)
        loop = [
            "    const int32_t b = static_cast<int32_t>(blockIdx.y); if (b >= batch || row >= M) return;",
            "    const int64_t row_off = (static_cast<int64_t>(b) * M + row) * K; float m_loc = -__uint_as_float(0x7F800000U), s_loc = 0.0f;",
            "    for (int32_t k = tid; k < K; k += static_cast<int32_t>(blockDim.x)) {",
            f"        float val = {_load_expr('X[row_off + k]', in_bf16)};", *mod_stmts, "        online_lse_pair(m_loc, s_loc, val, 1.0f);", "    }",
        ]
        params = [(f"const {_c_elem_type(in_bf16)}* __restrict__ X", "X", "ptr"), ("float* __restrict__ out_lse", "out_lse", "ptr"), ("int32_t batch", "batch", "i32"), ("int32_t M", "M", "i32"), ("int32_t K", "K", "i32"), *ep_params]
        out_idx_e, need_bf16, c_feats = "static_cast<int64_t>(b) * M + row", in_bf16, []
    body = [
        f"    __shared__ float sm_m[{n_warps}], sm_s[{n_warps}];",
        "    const int32_t row = static_cast<int32_t>(blockIdx.x), tid = static_cast<int32_t>(threadIdx.x), warp = tid >> 5, lane = tid & 31;",
        *loop,
        *[f"    online_lse_pair(m_loc, s_loc, __shfl_xor_sync(0xFFFFFFFFU, m_loc, {int(m)}), __shfl_xor_sync(0xFFFFFFFFU, s_loc, {int(m)}));" for m in _SM120_FULL_WARP_XOR_MASKS_DESC],
        "    if (lane == 0) { sm_m[warp] = m_loc; sm_s[warp] = s_loc; }",
        "    __syncthreads();",
        "    if (tid == 0) {",
        f"        float tm = sm_m[0], ts = sm_s[0];\n        #pragma unroll\n        for (int w = 1; w < {n_warps}; ++w) online_lse_pair(tm, ts, sm_m[w], sm_s[w]);",
        f"        float lse = (ts > 0.0f) ? (tm + logf(ts)) : -__uint_as_float(0x7F800000U); const int64_t out_idx = {out_idx_e};",
        *ep_stmts, "        out_lse[out_idx] = lse;",
        "    }",
    ]
    return _emit_kernel(
        kernel_name=kernel_name, params=params, body_stmts=body, program_kind=prog.kind, monoid_kind=MonoidKind.ONLINE_LSE, epilogue_ops=ep_ops,
        default_block=(n_warps * _SM120_WARP_SIZE, 1, 1), smem_bytes=n_warps * 8,
        features=["c1_online_lse", *mod_feats, *c_feats, *ep_feats], stage_role=StageRole.ONLINE_LSE,
        output_param_names=("out_lse",), weight_param_names=("W",) if c_node is not None else (),
        bf16=need_bf16, transfer_mode=transfer_mode, tile_config=(("num_warps", n_warps),),
    )


def _emit_recurrent_carry(
    prog: TileMonoidProgram, ep_ops: tuple[EpilogueOp, ...], kname: str, tx_mode: str, *, plan: ParetoTilePlan | None = None,
) -> Sm120JitKernelSource:
    """Emit canonical SM120 block-64 Sigma-Delta recurrent carry kernel (32 lanes x 2 elems)."""
    meta: dict[str, Any] = dict(prog.metadata)
    ep_pd: dict[str, Any] = dict(prog.epilogue.params)
    block_size = int(meta.get("block_size", ep_pd.get("block_size", 64)))
    decay_aware = bool(meta.get("decay_aware", ep_pd.get("decay_aware", True)))
    one_minus_decay = bool(meta.get("one_minus_decay", ep_pd.get("one_minus_decay", False)))
    scalar_eps = tuple(op for op in ep_ops if op.is_scalar_register_op)
    ep0_stmts, ep_params, ep_feats = _emit_scalar_epilogue_stmts("s", scalar_eps, col_expr="c0", out_idx_expr="ii", res_is_bf16=True, indent="            ")
    ep1_stmts, _, _ = _emit_scalar_epilogue_stmts("s", scalar_eps, col_expr="c1", out_idx_expr="ii", res_is_bf16=True, indent="            ")
    _ = plan
    params = [
        ("const uint16_t* __restrict__ h_base", "h_base", "ptr"), ("const int8_t* __restrict__ h_carry_q", "h_carry_q", "ptr"),
        ("const __half* __restrict__ h_carry_sc", "h_carry_sc", "ptr"), ("const uint16_t* __restrict__ u_in", "u_in", "ptr"),
        ("const uint16_t* __restrict__ decay", "decay", "ptr"), ("uint16_t* __restrict__ out_base", "out_base", "ptr"),
        ("int8_t* __restrict__ out_carry_q", "out_carry_q", "ptr"), ("__half* __restrict__ out_carry_sc", "out_carry_sc", "ptr"),
        ("int32_t M", "M", "i32"), ("int32_t D", "D", "i32"), ("uint32_t flags", "flags", "u32"), *ep_params,
    ]
    def _step(c_v: str, r_v: str, eps_st: list[str]) -> str:
        ep_s = ("\n".join(eps_st) + "\n") if eps_st else ""
        return (
            f"        if ({c_v} < D) {{ const int64_t ii = (int64_t)row * D + {c_v}; "
            "const float hb = bf16_to_f32(h_base[ii]), hc = has_carry ? (static_cast<float>(h_carry_q[ii]) * prev_sc) : 0.0f, u = bf16_to_f32(u_in[ii]); "
            "float a = 1.0f; if (use_decay) { const float dv = bf16_to_f32(decay[ii]); a = omd ? (1.0f - dv) : dv; } "
            f"float s = fmaf(a, hb + hc, u);\n{ep_s}            const uint16_t ob = f32_to_bf16_rn(s); out_base[ii] = ob; {r_v} = s - bf16_to_f32(ob); }}"
        )
    body = [
        "    const int32_t blk = blockIdx.x, row = blockIdx.y, lane = threadIdx.x & 31, n_blk = (D + 63) >> 6;",
        "    if (row < M && blk < n_blk) {",
        "        const int64_t bidx = (int64_t)row * n_blk + blk;",
        "        const bool has_carry = ((flags & 2U) == 0U) && (h_carry_q != nullptr) && (h_carry_sc != nullptr);",
        "        const float prev_sc = has_carry ? __half2float(h_carry_sc[bidx]) : 0.0f;",
        "        const bool use_decay = ((flags & 1U) != 0U) && (decay != nullptr), omd = (flags & 4U) != 0U;",
        "        const int32_t c0 = (blk << 6) + (lane << 1), c1 = c0 + 1; float rem0 = 0.0f, rem1 = 0.0f;",
        _step("c0", "rem0", ep0_stmts), _step("c1", "rem1", ep1_stmts),
        "        const float amax = warp_reduce_max(fmaxf(fabsf(rem0), fabsf(rem1))), sc = fmaxf(amax / 127.0f, 1e-12f), inv_sc = 1.0f / sc;",
        "        if (c0 < D) { int q = __float2int_rn(rem0 * inv_sc); out_carry_q[(int64_t)row * D + c0] = static_cast<int8_t>(q < -127 ? -127 : (q > 127 ? 127 : q)); }",
        "        if (c1 < D) { int q = __float2int_rn(rem1 * inv_sc); out_carry_q[(int64_t)row * D + c1] = static_cast<int8_t>(q < -127 ? -127 : (q > 127 ? 127 : q)); }",
        "        if (lane == 0) out_carry_sc[bidx] = f32_to_f16_rn(sc);",
        "    }",
    ]
    return _emit_kernel(
        kernel_name=kname, params=params, body_stmts=body, program_kind="recurrent_carry", monoid_kind=MonoidKind.AFFINE_SCAN,
        epilogue_ops=ep_ops, default_block=(32, 1, 1), smem_bytes=0,
        features=["recurrent_carry:blk64_bf16_i8", f"decay_aware={int(decay_aware)}", f"one_minus_decay={int(one_minus_decay)}", *ep_feats],
        stage_role=StageRole.RECURRENT_CARRY, output_param_names=("out_base", "out_carry_q", "out_carry_sc"),
        bf16=True, transfer_mode=tx_mode,
        tile_config=(("block_size", block_size), ("decay_aware", decay_aware), ("one_minus_decay", one_minus_decay)),
    )


def _emit_c2_affine_scan_family(
    prog: TileMonoidProgram, ep_ops: tuple[EpilogueOp, ...], base_kname: str, *,
    mode: str, splits: int = 1, transfer_mode: str = "none", plan: ParetoTilePlan | None = None,
) -> tuple[Sm120JitKernelSource, ...]:
    """Unified C2 affine scan emitter covering single-stage and zero-scratch 2-stage chunked."""
    n_warps = _plan_num_warps(plan)
    threads = n_warps * _SM120_WARP_SIZE
    step_node, st_pd = _step_params(prog)
    direction = prog.op.direction
    is_scalar_gain = bool(prog.fold.monoid.is_block_scalar_gain)
    fp_contract = step_node.fp_contract if step_node is not None else FpContract.FMA_FUSED
    b_atom = prog.inputs[1].primary_atom if len(prog.inputs) > 1 else TensorAtom.FP32
    b_bf16, o_bf16 = _atom_is_bf16(b_atom), _atom_is_bf16(prog.epilogue.out_type.primary_atom if prog.epilogue.out_type else b_atom)
    ep_stmts, ep_params, ep_feats = _emit_scalar_epilogue_stmts("out_val", ep_ops, col_expr="d", out_idx_expr="idx", res_is_bf16=o_bf16, indent="        ")
    b_ty, o_ty = _c_elem_type(b_bf16), _c_elem_type(o_bf16)
    is_fwd = direction == ScanDirection.FORWARD
    t_expr = "t" if is_fwd else "(t + 1)"
    a_expr = f"A_decay[static_cast<int64_t>(b) * L + {t_expr}]" if is_scalar_gain else f"A_decay[(static_cast<int64_t>(b) * L + {t_expr}) * D + d]"
    first_cond, gain_tag = ("(t == 0)" if is_fwd else "(t == L - 1)"), ("scalar" if is_scalar_gain else "diag")
    dim_p = [("int32_t batch", "batch", "i32"), ("int32_t L", "L", "i32"), ("int32_t D", "D", "i32")]

    def _scan_loop(t_lo: str, t_hi: str, st_var: str, *, track_prod: bool = False, out_cond: str = "") -> list[str]:
        hdr = f"for (int32_t t = {t_lo}; t < {t_hi}; ++t)" if is_fwd else f"for (int32_t t = {t_hi} - 1; t >= {t_lo}; --t)"
        store_lines = [f"        float out_val = {st_var};", *ep_stmts, f"        Y_out[idx] = {_store_expr('out_val', o_bf16)};"]
        if out_cond:
            store_lines = [f"        if ({out_cond}) {{", *[f"    {s}" for s in store_lines], "        }"]
        return [
            f"    {hdr} {{",
            "        const int64_t idx = (static_cast<int64_t>(b) * L + t) * D + d;",
            f"        const float bv = {_load_expr('B_input[idx]', b_bf16)}, av = {first_cond} ? 0.0f : {a_expr};",
            *(["        prod_a *= av;"] if track_prod else []),
            f"        {st_var} = {_fma_expr('av', st_var, 'bv', fp_contract)};",
            *store_lines, "    }",
        ]

    if mode == "single":
        body = [
            "    const int32_t d = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x), b = static_cast<int32_t>(blockIdx.y);",
            "    if (b >= batch || d >= D || L <= 0) return; float st = 0.0f;",
            *_scan_loop("0", "L", "st"),
        ]
        return (_emit_kernel(
            kernel_name=base_kname, params=[("const float* __restrict__ A_decay", "A_decay", "ptr"), (f"const {b_ty}* __restrict__ B_input", "B_input", "ptr"), (f"{o_ty}* __restrict__ Y_out", "Y_out", "ptr"), *dim_p, *ep_params],
            body_stmts=body, program_kind=prog.kind, monoid_kind=MonoidKind.AFFINE_SCAN, epilogue_ops=ep_ops,
            default_block=(threads, 1, 1), smem_bytes=0, features=[f"c2_affine_scan:{direction}:{gain_tag}", *ep_feats],
            stage_role=StageRole.C2_AFFINE_SCAN, output_param_names=("Y_out",), bf16=(b_bf16 or o_bf16),
            transfer_mode=transfer_mode, tile_config=(("num_warps", n_warps),),
        ),)

    first_sp = "0" if is_fwd else "(SPLITS - 1)"
    carry_loop = "for (int32_t k = 0; k < sp; ++k)" if is_fwd else "for (int32_t k = SPLITS - 1; k > sp; --k)"
    chunk_coord = [
        f"    constexpr int32_t SPLITS = {splits};",
        "    const int32_t d = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x), sp = static_cast<int32_t>(blockIdx.y), b = static_cast<int32_t>(blockIdx.z);",
        "    if (b >= batch || sp >= SPLITS || d >= D || L <= 0) return;",
        "    const int32_t chunk = (L + SPLITS - 1) / SPLITS, t_start = sp * chunk, t_end = (t_start + chunk < L) ? (t_start + chunk) : L; if (t_start >= L) return;",
    ]
    z_params = [
        ("const float* __restrict__ A_decay", "A_decay", "ptr"), (f"const {b_ty}* __restrict__ B_input", "B_input", "ptr"),
        ("float* __restrict__ chunk_a", "chunk_a", "ptr"), ("float* __restrict__ chunk_b", "chunk_b", "ptr"),
        (f"{o_ty}* __restrict__ Y_out", "Y_out", "ptr"), *dim_p, *ep_params,
    ]
    if is_scalar_gain:
        s1_store = "    if (d == 0) chunk_a[static_cast<int64_t>(b) * SPLITS + sp] = prod_a; chunk_b[(static_cast<int64_t>(b) * SPLITS + sp) * D + d] = loc_s;"
        s2_carry = f"    {carry_loop} {{ const int64_t ca_k = static_cast<int64_t>(b) * SPLITS + k, cb_k = (static_cast<int64_t>(b) * SPLITS + k) * D + d; state = {_fma_expr('chunk_a[ca_k]', 'state', 'chunk_b[cb_k]', fp_contract)}; }}"
    else:
        s1_store = "    const int64_t c_idx = (static_cast<int64_t>(b) * SPLITS + sp) * D + d; chunk_a[c_idx] = prod_a; chunk_b[c_idx] = loc_s;"
        s2_carry = f"    {carry_loop} {{ const int64_t ck = (static_cast<int64_t>(b) * SPLITS + k) * D + d; state = {_fma_expr('chunk_a[ck]', 'state', 'chunk_b[ck]', fp_contract)}; }}"
    s1_body = [
        *chunk_coord, f"    float prod_a = 1.0f, loc_s = 0.0f; const bool is_first_chunk = (sp == {first_sp});",
        *_scan_loop("t_start", "t_end", "loc_s", track_prod=True, out_cond="is_first_chunk"),
        s1_store,
    ]
    s2_body = [
        *chunk_coord, f"    if (sp == {first_sp}) return; float state = 0.0f;",
        s2_carry,
        *_scan_loop("t_start", "t_end", "state"),
    ]
    base_f = [f"c2_affine_scan:{direction}:{gain_tag}", f"splits={splits}", "zero_scratch_chunked"]
    tcfg = (("splits", splits), ("num_warps", n_warps))
    ep_pbinds_c2 = tuple((pn, "ep_in", str(i)) for i, (_, pn, ct) in enumerate(ep_params) if ct == "ptr")
    return (
        _emit_kernel(kernel_name=_sanitize_ident(f"{base_kname}_z1_summary"), params=z_params, body_stmts=s1_body, program_kind=f"{prog.kind}_chunked_s1", monoid_kind=MonoidKind.AFFINE_SCAN, epilogue_ops=ep_ops, default_block=(threads, 1, 1), smem_bytes=0, features=[*base_f, "stage1:zero_scratch_summary", *ep_feats], stage_role=StageRole.C2_CHUNKED_S1, output_param_names=("chunk_a", "chunk_b", "Y_out"), bf16=(b_bf16 or o_bf16), tile_config=tcfg, ptr_bindings=(("A_decay", "in_edge", "0"), ("B_input", "in_edge", "1"), ("chunk_a", "scratch_out", "c2_chunk_a"), ("chunk_b", "scratch_out", "c2_chunk_b"), ("Y_out", "out_edge", "0"), *ep_pbinds_c2)),
        _emit_kernel(kernel_name=_sanitize_ident(f"{base_kname}_z2_apply"), params=z_params, body_stmts=s2_body, program_kind=f"{prog.kind}_chunked_s2", monoid_kind=MonoidKind.AFFINE_SCAN, epilogue_ops=ep_ops, default_block=(threads, 1, 1), smem_bytes=0, features=[*base_f, "stage2:zero_scratch_prefix_apply", *ep_feats], stage_role=StageRole.C2_CHUNKED_S2, output_param_names=("Y_out",), bf16=(b_bf16 or o_bf16), tile_config=tcfg, ptr_bindings=(("A_decay", "in_edge", "0"), ("B_input", "in_edge", "1"), ("chunk_a", "scratch_in", "c2_chunk_a"), ("chunk_b", "scratch_in", "c2_chunk_b"), ("Y_out", "out_edge", "0"), *ep_pbinds_c2)),
    )


def _emit_c2_matrix_scan_kernel(
    prog: TileMonoidProgram, ep_ops: tuple[EpilogueOp, ...], kernel_name: str, transfer_mode: str, *, plan: ParetoTilePlan | None = None,
) -> Sm120JitKernelSource:
    n_warps = _plan_num_warps(plan)
    meta: dict[str, Any] = dict(prog.metadata)
    dk, dv, wy_rank = prog.m, prog.n, prog.wy_rank
    is_rev = prog.op.direction is ScanDirection.REVERSE or bool(meta.get("transition_transpose", False))
    in_bf16 = _atom_is_bf16(prog.inputs[0].primary_atom if prog.inputs else TensorAtom.FP32)
    o_bf16 = _atom_is_bf16(prog.epilogue.out_type.primary_atom if prog.epilogue.out_type else TensorAtom.FP32)
    in_ty, o_ty = _c_elem_type(in_bf16), _c_elem_type(o_bf16)
    scalar_eps = tuple(op for op in ep_ops if op.is_scalar_register_op)
    ep_stmts, ep_params, ep_feats = _emit_scalar_epilogue_stmts("out_val", scalar_eps, col_expr="v", out_idx_expr="out_idx", res_is_bf16=o_bf16, indent="            ")
    t_loop = "for (int32_t t = L - 1; t >= 0; --t)" if is_rev else "for (int32_t t = 0; t < L; ++t)"
    t_a, is_first = ("(t + 1)", "(t == L - 1)") if is_rev else ("t", "(t == 0)")

    if wy_rank > 0:
        params = [("const float* __restrict__ alpha", "alpha", "ptr"), (f"const {in_ty}* __restrict__ WY_W", "WY_W", "ptr"), (f"const {in_ty}* __restrict__ WY_Y", "WY_Y", "ptr"), (f"const {in_ty}* __restrict__ B_in", "B_in", "ptr"), (f"{o_ty}* __restrict__ S_out", "S_out", "ptr"), ("int32_t batch", "batch", "i32"), ("int32_t L", "L", "i32"), *ep_params]
        l_mat, r_mat = ("WY_Y", "WY_W") if is_rev else ("WY_W", "WY_Y")
        body = [
            f"    constexpr int32_t DK = {dk}, DV = {dv}, R = {wy_rank}; __shared__ float sm_s[DK * DV], sm_proj[R * DV];",
            "    const int32_t b = static_cast<int32_t>(blockIdx.x), tid = static_cast<int32_t>(threadIdx.x); if (b >= batch || L <= 0) return;",
            "    for (int32_t i = tid; i < DK * DV; i += static_cast<int32_t>(blockDim.x)) sm_s[i] = 0.0f; __syncthreads();",
            f"    {t_loop} {{",
            f"        const float a_val = {is_first} ? 0.0f : alpha[static_cast<int64_t>(b) * L + {t_a}];",
            f"        const int64_t mat_off = (static_cast<int64_t>(b) * L + {t_a}) * DK * R, b_off = (static_cast<int64_t>(b) * L + t) * DK * DV;",
            f"        if (!{is_first}) for (int32_t idx = tid; idx < R * DV; idx += static_cast<int32_t>(blockDim.x)) {{",
            f"            const int32_t r = idx / DV, v = idx - r * DV; float acc = 0.0f; for (int32_t k = 0; k < DK; ++k) acc = fmaf({_load_expr(f'{r_mat}[mat_off + k * R + r]', in_bf16)}, sm_s[k * DV + v], acc); sm_proj[idx] = acc;",
            "        }",
            "        __syncthreads();",
            "        for (int32_t idx = tid; idx < DK * DV; idx += static_cast<int32_t>(blockDim.x)) {",
            f"            const int32_t k = idx / DV, v = idx - k * DV; float val = {_load_expr('B_in[b_off + idx]', in_bf16)};",
            f"            if (!{is_first}) {{ float wy_corr = 0.0f; for (int32_t r = 0; r < R; ++r) wy_corr = fmaf({_load_expr(f'{l_mat}[mat_off + k * R + r]', in_bf16)}, sm_proj[r * DV + v], wy_corr); val = fmaf(a_val, sm_s[idx], val) - wy_corr; }}",
            "            sm_s[idx] = val; const int64_t out_idx = b_off + idx; (void)out_idx; float out_val = val;",
            *ep_stmts,
            f"            S_out[out_idx] = {_store_expr('out_val', o_bf16)};",
            "        }",
            "        __syncthreads();",
            "    }",
        ]
        smem_bytes, mode_tag = (dk * dv + wy_rank * dv) * 4, f"wy_r{wy_rank}"
    else:
        params = [(f"const {in_ty}* __restrict__ A_trans", "A_trans", "ptr"), (f"const {in_ty}* __restrict__ B_in", "B_in", "ptr"), (f"{o_ty}* __restrict__ S_out", "S_out", "ptr"), ("int32_t batch", "batch", "i32"), ("int32_t L", "L", "i32"), *ep_params]
        a_idx = "j * DK + k" if is_rev else "k * DK + j"
        body = [
            f"    constexpr int32_t DK = {dk}, DV = {dv}; __shared__ float sm_prev[DK * DV], sm_next[DK * DV];",
            "    const int32_t b = static_cast<int32_t>(blockIdx.x), tid = static_cast<int32_t>(threadIdx.x); if (b >= batch || L <= 0) return;",
            "    for (int32_t i = tid; i < DK * DV; i += static_cast<int32_t>(blockDim.x)) sm_prev[i] = 0.0f; __syncthreads();",
            f"    {t_loop} {{",
            f"        const int64_t a_off = (static_cast<int64_t>(b) * L + {t_a}) * DK * DK, b_off = (static_cast<int64_t>(b) * L + t) * DK * DV;",
            "        for (int32_t idx = tid; idx < DK * DV; idx += static_cast<int32_t>(blockDim.x)) {",
            f"            const int32_t k = idx / DV, v = idx - k * DV; float val = {_load_expr('B_in[b_off + idx]', in_bf16)};",
            f"            if (!{is_first}) for (int32_t j = 0; j < DK; ++j) val = fmaf({_load_expr(f'A_trans[a_off + {a_idx}]', in_bf16)}, sm_prev[j * DV + v], val);",
            "            sm_next[idx] = val; const int64_t out_idx = b_off + idx; (void)out_idx; float out_val = val;",
            *ep_stmts,
            f"            S_out[out_idx] = {_store_expr('out_val', o_bf16)};",
            "        }",
            "        __syncthreads(); for (int32_t i = tid; i < DK * DV; i += static_cast<int32_t>(blockDim.x)) sm_prev[i] = sm_next[i]; __syncthreads();",
            "    }",
        ]
        smem_bytes, mode_tag = 2 * dk * dv * 4, "full"

    return _emit_kernel(
        kernel_name=kernel_name, params=params, body_stmts=body, program_kind=prog.kind, monoid_kind=MonoidKind.MATRIX_SCAN, epilogue_ops=ep_ops,
        default_block=(n_warps * _SM120_WARP_SIZE, 1, 1), smem_bytes=smem_bytes,
        features=[f"c2_matrix_scan:{'reverse' if is_rev else 'forward'}:{mode_tag}", *ep_feats], stage_role=StageRole.C2_MATRIX_SCAN,
        output_param_names=("S_out",), bf16=(in_bf16 or o_bf16), transfer_mode=transfer_mode, tile_config=(("num_warps", n_warps),),
    )


def _emit_indirect_grouped_moe_kernel(
    prog: TileMonoidProgram, ep_ops: tuple[EpilogueOp, ...], kernel_name: str, transfer_mode: str, *,
    weight_micro: CodecMicroProgram | None = None, plan: ParetoTilePlan | None = None,
) -> Sm120JitKernelSource:
    """Lower ``IndirectTileDomain(mode='grouped_moe')`` into ragged grouped MoE GEMM/GEMV."""
    n_warps = _plan_num_warps(plan, max_warps=8)
    ind = prog.indirect_domain
    assert ind is not None and ind.mode == IndirectMode.GROUPED_MOE
    is_bwd = ind.direction is IndirectDirection.BACKWARD
    c_node = next((n for n in prog.fold.body if isinstance(n, ContractNode)), None)
    activation = ActivationKind.NONE if is_bwd else (resolve_canonical_epilogue(prog).act or ActivationKind.NONE)
    is_gated = activation in (ActivationKind.SWIGLU, ActivationKind.GEGLU)

    x_bf16 = _atom_is_bf16(c_node.lhs.primary_atom if c_node is not None else (prog.inputs[0].primary_atom if prog.inputs else TensorAtom.BF16))
    w_bf16 = _atom_is_bf16(c_node.rhs.primary_atom if c_node is not None else (prog.inputs[1].primary_atom if len(prog.inputs) > 1 else TensorAtom.BF16))
    o_bf16 = _atom_is_bf16(prog.epilogue.out_type.primary_atom if prog.epilogue.out_type is not None else (TensorAtom.FP32 if is_bwd else TensorAtom.BF16))
    fp_contract = c_node.fp_contract if c_node is not None else FpContract.FMA_FUSED
    ep_stmts, ep_params, ep_feats = _emit_scalar_epilogue_stmts("val", ep_ops, col_expr="col", out_idx_expr="out_idx", res_is_bf16=o_bf16, indent="        ")
    x_ty, w_ty, o_ty = _c_elem_type(x_bf16), _c_elem_type(w_bf16), _c_elem_type(o_bf16)
    extra_h: list[str] = []
    feats = ["indirect:grouped_moe", f"direction:{'backward' if is_bwd else 'forward'}", f"act:{activation.value or 'none'}", f"fp:{fp_contract.value}"]
    w_rows_e = "(static_cast<int64_t>(N_out) * 2LL)" if is_gated else "static_cast<int64_t>(N_out)"

    if weight_micro is not None:
        codec_fn = f"{kernel_name}_decode_w"
        extra_h.append(emit_codec_cuda(weight_micro, codec_fn))
        w_params, g_args = _cuda_codec_params_and_call_args(weight_micro, "W_", "blk_idx_gate", "static_cast<int64_t>(kb)")
        _, u_args = _cuda_codec_params_and_call_args(weight_micro, "W_", "blk_idx_up", "static_cast<int64_t>(kb)")
        feats.extend(["grouped_moe_codec_micro_ir", f"codec_bpe:{weight_micro.effective_bpe:.3f}", "sparse_2d_tile_tasks"])
        g_cs, u_cs = ", ".join([*g_args, "lane", "wg_a", "wg_b"]), ", ".join([*u_args, "lane", "wu_a", "wu_b"])
        dot_lines = [
            f"    const int32_t n_blocks = K >> 6; const int64_t w_exp_rows = static_cast<int64_t>(e) * {w_rows_e}, w_gate_blk_base = (w_exp_rows + col) * n_blocks;",
            *(["    const int64_t w_up_blk_base = (w_exp_rows + col + N_out) * n_blocks;"] if is_gated else []),
            "    float acc_gate[4] = {0.0f, 0.0f, 0.0f, 0.0f};" + (" float acc_up[4] = {0.0f, 0.0f, 0.0f, 0.0f};" if is_gated else ""),
            "    for (int32_t kb = 0; kb < n_blocks; ++kb) {",
            f"        const int32_t k0 = (kb << 6) + static_cast<int32_t>(lane << 1);",
            f"        const int64_t blk_idx_gate = w_gate_blk_base + kb; float wg_a = 0.0f, wg_b = 0.0f; {codec_fn}({g_cs});",
            *([f"        const int64_t blk_idx_up = w_up_blk_base + kb; float wu_a = 0.0f, wu_b = 0.0f; {codec_fn}({u_cs});"] if is_gated else []),
            "        #pragma unroll",
            "        for (int r = 0; r < 4; ++r) {",
            f"            const float xa = {_load_expr('x_rows[r][k0]', x_bf16)}, xb = {_load_expr('x_rows[r][k0 + 1]', x_bf16)};",
            f"            acc_gate[r] = {_fma_expr('xa', 'wg_a', 'acc_gate[r]', fp_contract)}; acc_gate[r] = {_fma_expr('xb', 'wg_b', 'acc_gate[r]', fp_contract)};",
            *([f"            acc_up[r] = {_fma_expr('xa', 'wu_a', 'acc_up[r]', fp_contract)}; acc_up[r] = {_fma_expr('xb', 'wu_b', 'acc_up[r]', fp_contract)};"] if is_gated else []),
            "        }",
            "    }",
        ]
    else:
        w_params = [(f"const {w_ty}* __restrict__ W", "W", "ptr")]
        feats.append("sparse_2d_tile_tasks")
        dot_lines = [
            f"    const int64_t w_exp_rows = static_cast<int64_t>(e) * {w_rows_e}; const {w_ty}* w_gate = W + (w_exp_rows + col) * K;",
            *([f"    const {w_ty}* w_up = W + (w_exp_rows + col + N_out) * K;"] if is_gated else []),
            "    float acc_gate[4] = {0.0f, 0.0f, 0.0f, 0.0f};" + (" float acc_up[4] = {0.0f, 0.0f, 0.0f, 0.0f};" if is_gated else ""),
            "    for (int32_t k = static_cast<int32_t>(lane); k < K; k += 32) {",
            f"        const float wg = {_load_expr('w_gate[k]', w_bf16)};" + (f" const float wu = {_load_expr('w_up[k]', w_bf16)};" if is_gated else ""),
            "        #pragma unroll",
            "        for (int r = 0; r < 4; ++r) {",
            f"            const float xv = {_load_expr('x_rows[r][k]', x_bf16)}; acc_gate[r] = {_fma_expr('xv', 'wg', 'acc_gate[r]', fp_contract)};",
            *([f"            acc_up[r] = {_fma_expr('xv', 'wu', 'acc_up[r]', fp_contract)};"] if is_gated else []),
            "        }",
            "    }",
        ]

    act_e = {
        ActivationKind.SWIGLU: "(ag / (1.0f + expf(-ag))) * au",
        ActivationKind.GEGLU: "(0.5f * ag * (1.0f + tanhf(0.7978845608f * (ag + 0.044715f * ag * ag * ag)))) * au",
        ActivationKind.SILU: "ag / (1.0f + expf(-ag))",
        ActivationKind.GELU: "0.5f * ag * (1.0f + tanhf(0.7978845608f * (ag + 0.044715f * ag * ag * ag)))",
        ActivationKind.RELU: "fmaxf(ag, 0.0f)",
    }.get(activation, "ag")
    store_st = ("            atomicAdd_bf16(&O[out_idx], val);" if o_bf16 else "            atomicAdd(&O[out_idx], val);") if is_bwd else f"            O[out_idx] = {_store_expr('val', o_bf16)};"
    params = [
        (f"const {x_ty}* __restrict__ X", "X", "ptr"), *w_params,
        ("const int32_t* __restrict__ tile_tasks", "tile_tasks", "ptr"), ("const int32_t* __restrict__ token_indices", "token_indices", "ptr"),
        (f"{o_ty}* __restrict__ O", "O", "ptr"), ("int32_t num_experts", "num_experts", "i32"), ("int32_t K", "K", "i32"), ("int32_t N_out", "N_out", "i32"), *ep_params,
    ]
    body = [
        "    const int32_t task_id = static_cast<int32_t>(blockIdx.x); const uint32_t lane = static_cast<uint32_t>(threadIdx.x);",
        "    const int32_t e = tile_tasks[task_id * 4 + 0], m_start = tile_tasks[task_id * 4 + 1], m_len = tile_tasks[task_id * 4 + 2], col = tile_tasks[task_id * 4 + 3] + static_cast<int32_t>(threadIdx.y);",
        "    if (e < 0 || e >= num_experts || col >= N_out || m_len <= 0) return;",
        f"    const {x_ty}* x_rows[4]; int32_t tok_ids[4];",
        "    #pragma unroll",
        "    for (int r = 0; r < 4; ++r) {",
        "        const int32_t slot = m_start + ((r < m_len) ? r : 0);",
        "        tok_ids[r] = (token_indices != nullptr) ? token_indices[slot] : slot;",
        f"        x_rows[r] = X + static_cast<int64_t>({'slot' if is_bwd else 'tok_ids[r]'}) * K;",
        "    }",
        *dot_lines,
        "    #pragma unroll",
        "    for (int r = 0; r < 4; ++r) {",
        "        const float ag = warp_reduce_sum(acc_gate[r]);" + (" const float au = warp_reduce_sum(acc_up[r]);" if is_gated else ""),
        f"        if (lane == 0U && r < m_len) {{ const int64_t out_idx = static_cast<int64_t>({'tok_ids[r]' if is_bwd else '(m_start + r)'}) * N_out + col; (void)out_idx; float val = {act_e};",
        *ep_stmts, store_st, "        }",
        "    }",
    ]
    w_pnames = tuple(p[1] for p in params if p[2] == "ptr" and (p[1].startswith("w_") or p[1] in ("W", "W_gate", "W_up")))
    return _emit_kernel(
        kernel_name=kernel_name, params=params, body_stmts=body, program_kind=prog.kind, monoid_kind=prog.monoid.combine_kind,
        epilogue_ops=ep_ops, default_block=(32, n_warps, 1), smem_bytes=0, features=[*feats, *ep_feats], stage_role=StageRole.GROUPED_MOE,
        output_param_names=("O",), weight_param_names=w_pnames, extra_helpers=extra_h,
        bf16=(x_bf16 or o_bf16 or (w_bf16 and weight_micro is None)), atomic_bf16=(is_bwd and o_bf16),
        transfer_mode=transfer_mode, tile_config=(("num_warps", n_warps),),
    )


def _emit_indirect_ragged_ep_kernel(
    prog: TileMonoidProgram, ep_ops: tuple[EpilogueOp, ...], kernel_name: str, transfer_mode: str, *, plan: ParetoTilePlan | None = None,
) -> Sm120JitKernelSource:
    """Lower ``IndirectTileDomain(mode='ragged_ep')`` into dispatch (gather) or combine (weighted scatter-add)."""
    n_warps = _plan_num_warps(plan)
    ind = prog.indirect_domain
    assert ind is not None and ind.mode == IndirectMode.RAGGED_EP
    direction = ind.direction
    if direction not in (IndirectDirection.DISPATCH, IndirectDirection.COMBINE):
        raise ValueError(f"Unsupported ragged_ep direction: {direction!r}")
    is_dispatch = direction is IndirectDirection.DISPATCH
    in_atom = prog.inputs[0].primary_atom if prog.inputs else TensorAtom.BF16
    in_bf16, o_bf16 = _atom_is_bf16(in_atom), _atom_is_bf16(prog.epilogue.out_type.primary_atom if prog.epilogue.out_type is not None else in_atom)
    ep_stmts, ep_params, ep_feats = _emit_scalar_epilogue_stmts("val", ep_ops, col_expr="h", out_idx_expr="out_idx", res_is_bf16=o_bf16, indent="    ")
    idx_pname = "gather_indices" if is_dispatch else "scatter_indices"
    params = [
        (f"const {_c_elem_type(in_bf16)}* __restrict__ X_in", "X_in", "ptr"),
        (f"const int32_t* __restrict__ {idx_pname}", idx_pname, "ptr"),
        *([("const float* __restrict__ weights", "weights", "ptr")] if not is_dispatch else []),
        ("const int32_t* __restrict__ rank_offsets", "rank_offsets", "ptr"),
        (f"{_c_elem_type(o_bf16)}* __restrict__ X_out", "X_out", "ptr"),
        ("int32_t num_ranks", "num_ranks", "i32"), ("int32_t total_routed", "total_routed", "i32"), ("int32_t H", "H", "i32"), *ep_params,
    ]
    op_lines = (
        [
            "    const int32_t tok_id = gather_indices[slot]; const int64_t in_idx = static_cast<int64_t>(tok_id) * H + h, out_idx = static_cast<int64_t>(slot) * H + h; (void)out_idx;",
            f"    float val = {_load_expr('X_in[in_idx]', in_bf16)};", *ep_stmts, f"    X_out[out_idx] = {_store_expr('val', o_bf16)};",
        ] if is_dispatch else [
            "    const int32_t tok_id = scatter_indices[slot]; const float w = (weights != nullptr) ? weights[slot] : 1.0f;",
            f"    const int64_t in_idx = static_cast<int64_t>(slot) * H + h, out_idx = static_cast<int64_t>(tok_id) * H + h; float val = {_load_expr('X_in[in_idx]', in_bf16)} * w;",
            *ep_stmts, "    atomicAdd_bf16(&X_out[out_idx], val);" if o_bf16 else "    atomicAdd(&X_out[out_idx], val);",
        ]
    )
    body = [
        "    const int32_t h = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x), slot = static_cast<int32_t>(blockIdx.y);",
        "    const int32_t eff_total = (rank_offsets != nullptr && num_ranks > 0) ? rank_offsets[num_ranks] : total_routed; if (slot >= eff_total || h >= H) return;",
        *op_lines,
    ]
    return _emit_kernel(
        kernel_name=kernel_name, params=params, body_stmts=body, program_kind=prog.kind, monoid_kind=prog.monoid.combine_kind,
        epilogue_ops=ep_ops, default_block=(n_warps * _SM120_WARP_SIZE, 1, 1), smem_bytes=0,
        features=["indirect:ragged_ep", "ep:dispatch_gather" if is_dispatch else "ep:combine_weighted_scatter_add", *ep_feats],
        stage_role=StageRole.RAGGED_EP, output_param_names=("X_out",), bf16=(in_bf16 or o_bf16), atomic_bf16=((not is_dispatch) and o_bf16),
        transfer_mode=transfer_mode, tile_config=(("num_warps", n_warps),),
    )


def _resolve_row_output_repr(
    prog: TileMonoidProgram, ep_ops: tuple[EpilogueOp, ...], *, out_atom: TensorAtom, emitter: str,
) -> tuple[ScaleGranularity, tuple[int, int], int, int, bool, ExecCodomain | None]:
    """Parse explicit output representation metadata (scale_mode, radix_pack, q_a_max, outlier_split_k, fwht64, quant_mode)."""
    del emitter
    meta = dict(prog.metadata)
    scale_mode = meta.get("scale_mode", ScaleGranularity.NONE)
    raw_rp = meta.get("radix_pack", (1, 1))
    ra, ba = (int(raw_rp[0]), int(raw_rp[1])) if (isinstance(raw_rp, (tuple, list)) and len(raw_rp) == 2) else (1, 1)
    qa = max(1, min(127, int(meta.get("q_a_max", 127) or 127)))
    k_hi = max(0, int(meta.get("outlier_split_k", 0) or 0))
    has_fwht = any(op.kind in (PointwiseKind.FWHT64, PointwiseKind.IFWHT64) for op in ep_ops)
    quant_mode = (
        ExecCodomain.I8 if (any(op.kind == PointwiseKind.QUANT_I8 for op in ep_ops) or out_atom is TensorAtom.INT8_SYM or ra > 1 or qa < 127 or k_hi > 0 or scale_mode == ScaleGranularity.PER_ROW)
        else (ExecCodomain.FP8 if (any(op.kind == PointwiseKind.QUANT_FP8 for op in ep_ops) or out_atom is TensorAtom.FP8_E4M3)
        else (ExecCodomain.FP4 if (any(op.kind == PointwiseKind.QUANT_FP4 for op in ep_ops) or out_atom is TensorAtom.NVFP4_E2M1) else None))
    )
    if (ra > 1 or k_hi > 0) and scale_mode != ScaleGranularity.PER_ROW:
        scale_mode = ScaleGranularity.PER_ROW
    return scale_mode, (ra, ba), qa, k_hi, has_fwht, quant_mode


def _emit_row_transform_kernel(
    prog: TileMonoidProgram,
    ep_ops: tuple[EpilogueOp, ...],
    kernel_name: str,
    transfer_mode: str,
    *,
    plan: ParetoTilePlan | None = None,
    stage_role: StageRole = "repr_convert",
    features: Sequence[str] = (),
    in_params: Sequence[tuple[str, str, str]] | None = None,
    in_ptr_bindings: Sequence[tuple[str, str, str]] | None = None,
    dim_param: str = "cols",
    src_cod: ExecCodomain | None = None,
    dst_cod: ExecCodomain | None = None,
    eval_val_expr: Callable[[str, str], str] | None = None,
    is_rms: bool = False,
    rms_x_expr: Callable[[str, str], str] | None = None,
    rms_w_expr: Callable[[str], str] | None = None,
    rms_eps: float = 1e-6,
    emit_o_hi_if_k_hi: bool = False,
    weight_param_names: tuple[str, ...] = (),
    extra_helpers: Sequence[str] = (),
    in_bf16_flag: bool = False,
    use_grid_y_blk_stride: bool | None = None,
) -> Sm120JitKernelSource:
    """Unified SM120 row-transform transducer composing input eval/RMSNorm, epilogue, FWHT64, and dense/blk64/NVFP4/per-row-i8/Ozaki-CRT output."""
    n_warps = _plan_num_warps(plan)
    meta, (_, st_pd) = dict(prog.metadata), _step_params(prog)
    rows_total = max(1, int(prog.batch * prog.m))
    ty_map = {ExecCodomain.F32: "float", ExecCodomain.BF16: "uint16_t", ExecCodomain.I8: "int8_t", ExecCodomain.FP8: "uint8_t", ExecCodomain.FP4: "uint8_t"}
    is_rc = in_params is None
    src_basis = str(meta.get("src_basis", st_pd.get("src_basis", "identity"))).strip().lower()
    dst_basis = str(meta.get("dst_basis", st_pd.get("dst_basis", "identity"))).strip().lower()
    eff_src_cod = src_cod or meta.get("src_codomain", st_pd.get("src_codomain", ExecCodomain.BF16))
    out_atom = prog.epilogue.out_type.primary_atom if prog.epilogue.out_type else (prog.inputs[0].primary_atom if prog.inputs else TensorAtom.BF16)
    default_dst = meta.get("dst_codomain", st_pd.get("dst_codomain", ExecCodomain.BF16)) if is_rc else (ExecCodomain.I8 if out_atom is TensorAtom.INT8_SYM else (ExecCodomain.FP8 if out_atom is TensorAtom.FP8_E4M3 else (ExecCodomain.FP4 if out_atom is TensorAtom.NVFP4_E2M1 else (ExecCodomain.BF16 if _atom_is_bf16(out_atom) else ExecCodomain.F32))))
    eff_dst_cod = dst_cod or default_dst
    scale_mode, (ra, ba), q_a_max, k_hi, ep_fwht, quant_mode = _resolve_row_output_repr(
        prog, ep_ops, out_atom=(TensorAtom.INT8_SYM if eff_dst_cod == ExecCodomain.I8 else (TensorAtom.FP8_E4M3 if eff_dst_cod == ExecCodomain.FP8 else (TensorAtom.NVFP4_E2M1 if eff_dst_cod == ExecCodomain.FP4 else out_atom))),
        emitter="_emit_row_transform_kernel",
    )
    if not is_rc and quant_mode is not None:
        eff_dst_cod = quant_mode
    has_fwht = bool(ep_fwht or (is_rc and (bool(meta.get("emit_fwht64", False)) or ((src_basis != dst_basis) and ("fwht" in src_basis or "fwht" in dst_basis)))))
    scalar_eps = tuple(op for op in ep_ops if op.kind not in (PointwiseKind.FWHT64, PointwiseKind.IFWHT64, PointwiseKind.QUANT_I8, PointwiseKind.QUANT_FP8, PointwiseKind.QUANT_FP4))
    rad_mask = int(meta.get("rad_sign_mask", st_pd.get("rad_sign_mask", resolve_canonical_epilogue(prog).rad_sign_mask)) or resolve_canonical_epilogue(prog).rad_sign_mask) & ((1 << 64) - 1)
    src_scale_mode = meta.get("src_scale_mode", st_pd.get("src_scale_mode", ScaleGranularity.NONE)) if is_rc else ScaleGranularity.NONE
    src_pr_i8 = is_rc and eff_src_cod == ExecCodomain.I8 and src_scale_mode == ScaleGranularity.PER_ROW
    oz_layout = meta.get("ozaki_layout")
    eff_features = list(features) if features else [f"repr_convert:{src_basis}_{eff_src_cod}_to_{dst_basis}_{eff_dst_cod}"]
    al = tail_scale_offset_bytes(1, elem_bytes=1, align=TAIL_SCALE_ALIGN_BYTES)
    if is_rc:
        eff_in_params: list[tuple[str, str, str]] = [
            (f"const {ty_map[eff_src_cod]}* __restrict__ X", "X", "ptr"),
            *([("const float* __restrict__ SX_IN", "SX_IN", "ptr")] if src_pr_i8 else []),
        ]
        eff_in_pbinds: tuple[tuple[str, str, str], ...] = (
            ("X", "in_edge", "0"),
            *((("SX_IN", "act_scale", "act_scale_edge"),) if src_pr_i8 else ()),
        )
        sc_off_e = emit_tail_scale_offset_c_expr(f"(static_cast<int64_t>(rows) * {dim_param})", elem_bytes=1, align=al)
        nv4_off_e = emit_tail_scale_offset_c_expr(f"((static_cast<int64_t>(rows) * {dim_param}) >> 1)", elem_bytes=1, align=al)
        if src_pr_i8:
            eff_eval: Callable[[str, str], str] = lambda ro, c: f"(static_cast<float>(X[{ro} + {c}]) * SX_IN[row])"
        elif eff_src_cod == ExecCodomain.I8:
            eff_eval = lambda ro, c: f"(static_cast<float>(X[{ro} + {c}]) * reinterpret_cast<const float*>(reinterpret_cast<const uint8_t*>(X) + ({sc_off_e}))[({ro} + {c}) >> 6])"
        elif eff_src_cod == ExecCodomain.FP8:
            eff_eval = lambda ro, c: f"(fp8_e4m3_to_f32(X[{ro} + {c}]) * __uint_as_float(static_cast<uint32_t>((reinterpret_cast<const uint8_t*>(X) + ({sc_off_e}))[({ro} + {c}) >> 5]) << 23U))"
        elif eff_src_cod == ExecCodomain.FP4:
            eff_eval = lambda ro, c: f"(fp4_e2m1_to_f32((X[({ro} + {c}) >> 1] >> ((({ro} + {c}) & 1) << 2)) & 0x0FU) * ue4m3_to_f32_u((reinterpret_cast<const uint8_t*>(X) + ({nv4_off_e}))[({ro} + {c}) >> 4]))"
        else:
            eff_eval = lambda ro, c: _load_expr(f"X[{ro} + {c}]", eff_src_cod == ExecCodomain.BF16)
        eff_in_bf16 = eff_src_cod == ExecCodomain.BF16
    else:
        assert in_params is not None and in_ptr_bindings is not None
        eff_in_params = list(in_params)
        eff_in_pbinds = tuple(in_ptr_bindings)
        eff_eval = eval_val_expr if eval_val_expr is not None else (lambda ro, c: "0.0f")
        eff_in_bf16 = in_bf16_flag

    ep_stmts_ev, ep_params_ev, ep_feats_ev = _emit_scalar_epilogue_stmts("_ev", scalar_eps, col_expr="_c", out_idx_expr="_oidx", res_is_bf16=False, indent=" ")
    ep_body_ev = " ".join(s.strip() for s in ep_stmts_ev)
    ep_ptr_binds_ev = tuple((p[1], "ep_in", str(i)) for i, p in enumerate(ep_params_ev) if p[2] == "ptr")

    def _val_expr(ro: str, c: str, rstd_e: str) -> str:
        raw = f"({rms_x_expr(ro, c)} * {rstd_e} * {rms_w_expr(c)})" if (is_rms and rms_x_expr and rms_w_expr) else eff_eval(ro, c)
        if not ep_body_ev:
            return raw
        return f"([&](){{ float _ev = ({raw}); const int32_t _c = ({c}); const int64_t _oidx = ({ro}) + _c; (void)_c; (void)_oidx; {ep_body_ev} return _ev; }}())"

    is_inv_fwht = bool(
        any(op.kind == PointwiseKind.IFWHT64 for op in ep_ops)
        or ("fwht" in src_basis and "fwht" not in dst_basis)
    )
    rad_flip = (
        f"if (({rad_mask}ULL >> (static_cast<unsigned int>(lane) << 1)) & 1ULL) v0 = -v0; "
        f"if (({rad_mask}ULL >> ((static_cast<unsigned int>(lane) << 1) + 1U)) & 1ULL) v1 = -v1;"
    ) if (has_fwht and rad_mask) else ""
    rad_flip_pre = rad_flip if (rad_flip and not is_inv_fwht) else ""
    rad_flip_post = rad_flip if (rad_flip and is_inv_fwht) else ""

    if eff_dst_cod == ExecCodomain.I8 and oz_layout is not None:
        from .ozaki_cyclotomic import build_ozaki_modulus_plans
        oz_mods, oz_p = oz_layout.moduli, oz_layout.phase_bits
        c_p, cols_eff, eff_bk = oz_layout.channels, oz_layout.width, oz_layout.block
        is_cplx_ntt = c_p > 1
        n_blk = cols_eff // eff_bk
        q_max_i, eff_unsigned = oz_layout.peak, oz_layout.affine
        m_prod, mod_plans = build_ozaki_modulus_plans(oz_mods, phase_bits=oz_p, active_channels=c_p, k_dim=eff_bk)
        q_max_f, sqrt_m = float(q_max_i), math.sqrt(float(m_prod))
        mod_stmts: list[str] = []
        s_idx = 0
        if is_cplx_ntt:
            for pl in mod_plans:
                mi, m_bar = pl.modulus, pl.barrett_mul
                ntt_bias = ((c_p * (q_max_i + 2) * mi + mi - 1) // mi) * mi
                for r_i in range(c_p):
                    terms = " + ".join(f"q_c[{t_i}] * {int(pl.fwd_ntt_roots[r_i][t_i])}" for t_i in range(c_p))
                    mod_stmts.append(f"            {{ const uint32_t up = static_cast<uint32_t>(({terms}) + {ntt_bias}); uint32_t rm = up - __umulhi(up, {m_bar}U) * {mi}U; if (rm >= {mi}U) rm -= {mi}U; int32_t rc = (rm > {mi // 2}U) ? (static_cast<int32_t>(rm) - {mi}) : static_cast<int32_t>(rm); O[static_cast<int64_t>({s_idx}) * slice_el + rb_eff + cg] = static_cast<int8_t>(rc); }}")
                    s_idx += 1
        else:
            for pl in mod_plans:
                mi, m_bar = pl.modulus, pl.barrett_mul
                q_bias = ((q_max_i + 2 + mi - 1) // mi) * mi
                mod_stmts.append(f"            {{ const uint32_t up = static_cast<uint32_t>(qi + {q_bias}); uint32_t rm = up - __umulhi(up, {m_bar}U) * {mi}U; if (rm >= {mi}U) rm -= {mi}U; int32_t rc = (rm > {mi // 2}U) ? (static_cast<int32_t>(rm) - {mi}) : static_cast<int32_t>(rm); int8_t b8 = static_cast<int8_t>(rc);")
                for _r in range(c_p):
                    mod_stmts.append(f"              O[static_cast<int64_t>({s_idx}) * slice_el + rb_eff + cg] = b8;")
                    s_idx += 1
                mod_stmts.append("            }")
        body_oz: list[str] = [
            f"    const int32_t row = static_cast<int32_t>(blockIdx.x); if (row >= rows || {dim_param} <= 0) return;",
            f"    const int32_t k_eff = {cols_eff}, eff_bk = {eff_bk}, n_blk = {n_blk};",
            f"    const int64_t rb = static_cast<int64_t>(row) * {dim_param}, rb_eff = static_cast<int64_t>(row) * k_eff, slice_el = static_cast<int64_t>(rows) * k_eff, pl_str = static_cast<int64_t>(n_blk) * rows;",
            "    const int32_t tid = static_cast<int32_t>(threadIdx.x), wid = tid >> 5, lane = tid & 31, nw = static_cast<int32_t>(blockDim.x) >> 5;",
            "    extern __shared__ float sm[];",
        ]
        if is_rms and rms_x_expr and rms_w_expr:
            body_oz.extend([
                "    float ss = 0.0f;",
                f"    for (int32_t c = tid; c < {dim_param}; c += static_cast<int32_t>(blockDim.x)) {{ const float xv = {rms_x_expr('rb', 'c')}; ss = fmaf(xv, xv, ss); }}",
                "    ss = warp_reduce_sum(ss); if (lane == 0) sm[wid] = ss; __syncthreads();",
                "    float tot_ss = 0.0f; for (int32_t w = 0; w < nw; ++w) tot_ss += sm[w];",
                f"    const float rstd_u = rsqrtf(tot_ss / static_cast<float>({dim_param}) + {_fmt_f32(rms_eps)}); __syncthreads();",
            ])
        else:
            body_oz.append("    const float rstd_u = 1.0f; (void)rstd_u;")
        body_oz.append("    for (int32_t b = 0; b < n_blk; ++b) {")
        body_oz.append("        const int32_t k0 = b * eff_bk; const int64_t sc_i = static_cast<int64_t>(b) * rows + row;")
        if is_cplx_ntt:
            body_oz.extend([
                f"        const int32_t k0_raw = k0 * {c_p}, blk_raw = min(eff_bk * {c_p}, {dim_param} - k0_raw); float am = 0.0f;",
                f"        for (int32_t cl = tid; cl < blk_raw; cl += static_cast<int32_t>(blockDim.x)) am = fmaxf(am, fabsf({_val_expr('rb', '(k0_raw + cl)', 'rstd_u')}));",
                "        am = warp_reduce_max(am); if (lane == 0) sm[wid] = am; __syncthreads();",
                "        float ram = 0.0f; for (int32_t w = 0; w < nw; ++w) ram = fmaxf(ram, sm[w]);",
                f"        const float safe_am = fmaxf(ram, 1e-12f), rsc = safe_am / {_fmt_f32(q_max_f)}, inv_sc = {_fmt_f32(q_max_f)} / safe_am;",
                f"        if (tid == 0) SY_OUT[sc_i] = rsc * {_fmt_f32(sqrt_m)};",
                "        for (int32_t cl = tid; cl < eff_bk; cl += static_cast<int32_t>(blockDim.x)) {",
                f"            const int32_t cg = k0 + cl; int32_t q_c[{c_p}];",
                f"            #pragma unroll\n            for (int t_i = 0; t_i < {c_p}; ++t_i) q_c[t_i] = cg * {c_p} + t_i < {dim_param} ? __float2int_rn(({_val_expr('rb', f'(cg * {c_p} + t_i)', 'rstd_u')}) * inv_sc) : 0;",
                *mod_stmts,
                "        } __syncthreads();",
            ])
        elif eff_unsigned:
            body_oz.extend([
                "        float amx = -1.0e30f, amn = 1.0e30f, rsm = 0.0f;",
                f"        for (int32_t cl = tid; cl < eff_bk; cl += static_cast<int32_t>(blockDim.x)) {{ const int32_t cg = k0 + cl; const float vv = {_val_expr('rb', 'cg', 'rstd_u')}; amx = fmaxf(amx, vv); amn = fminf(amn, vv); rsm += vv; }}",
                "        amx = warp_reduce_max(amx); amn = warp_reduce_min(amn); rsm = warp_reduce_sum(rsm); if (lane == 0) { sm[wid] = amx; sm[nw + wid] = amn; sm[2 * nw + wid] = rsm; } __syncthreads();",
                "        float rmx = -1.0e30f, rmn = 1.0e30f, tot_rsm = 0.0f; for (int32_t w = 0; w < nw; ++w) { rmx = fmaxf(rmx, sm[w]); rmn = fminf(rmn, sm[nw + w]); tot_rsm += sm[2 * nw + w]; }",
                "        const float mid_a = tot_rsm / static_cast<float>(eff_bk), half_sp = fmaxf(fmaxf(rmx - mid_a, mid_a - rmn), 1e-12f);",
                f"        const float rsc = half_sp / {_fmt_f32(q_max_f)}, inv_sc = {_fmt_f32(q_max_f)} / half_sp;",
                f"        if (tid == 0) {{ SY_OUT[sc_i] = rsc * {_fmt_f32(sqrt_m)}; SY_OUT[pl_str + sc_i] = tot_rsm; SY_OUT[2 * pl_str + sc_i] = mid_a; }}",
                "        for (int32_t cl = tid; cl < eff_bk; cl += static_cast<int32_t>(blockDim.x)) {",
                f"            const int32_t cg = k0 + cl; const int32_t qi = __float2int_rn((({_val_expr('rb', 'cg', 'rstd_u')}) - mid_a) * inv_sc);",
                *mod_stmts,
                "        } __syncthreads();",
            ])
        else:
            body_oz.extend([
                "        float am = 0.0f;",
                f"        for (int32_t cl = tid; cl < eff_bk; cl += static_cast<int32_t>(blockDim.x)) am = fmaxf(am, fabsf({_val_expr('rb', '(k0 + cl)', 'rstd_u')}));",
                "        am = warp_reduce_max(am); if (lane == 0) sm[wid] = am; __syncthreads();",
                "        float ram = 0.0f; for (int32_t w = 0; w < nw; ++w) ram = fmaxf(ram, sm[w]);",
                f"        const float safe_am = fmaxf(ram, 1e-12f), rsc = safe_am / {_fmt_f32(q_max_f)}, inv_sc = {_fmt_f32(q_max_f)} / safe_am;",
                f"        if (tid == 0) SY_OUT[sc_i] = rsc * {_fmt_f32(sqrt_m)};",
                "        for (int32_t cl = tid; cl < eff_bk; cl += static_cast<int32_t>(blockDim.x)) {",
                f"            const int32_t cg = k0 + cl; const int32_t qi = __float2int_rn(({_val_expr('rb', 'cg', 'rstd_u')}) * inv_sc);",
                *mod_stmts,
                "        } __syncthreads();",
            ])
        body_oz.append("    }")
        params_oz = [*eff_in_params, ("int8_t* __restrict__ O", "O", "ptr"), ("float* __restrict__ SY_OUT", "SY_OUT", "ptr"), ("int32_t rows", "rows", "i32"), (f"int32_t {dim_param}", dim_param, "i32"), *ep_params_ev]
        pbinds_oz = (*eff_in_pbinds, ("O", "out_edge", "0"), ("SY_OUT", "out_edge", "1"), *ep_ptr_binds_ev)
        return _emit_kernel(
            kernel_name=kernel_name, params=params_oz, body_stmts=body_oz, program_kind=prog.kind, monoid_kind=prog.monoid.combine_kind,
            epilogue_ops=ep_ops, default_block=(n_warps * _SM120_WARP_SIZE, 1, 1), smem_bytes=n_warps * (12 if eff_unsigned else 4),
            features=[*eff_features, f"ozaki3_quant:p{oz_p}:m{len(oz_mods)}:bk{eff_bk}", *ep_feats_ev], stage_role=stage_role,
            output_param_names=("O", "SY_OUT"), weight_param_names=weight_param_names, extra_helpers=extra_helpers,
            bf16=eff_in_bf16, transfer_mode=transfer_mode, tile_config=(("num_warps", n_warps), ("ozaki_block_size", eff_bk)),
            launch_grid=(rows_total, 1, 1), ptr_bindings=pbinds_oz,
        )

    if eff_dst_cod == ExecCodomain.I8 and scale_mode == ScaleGranularity.PER_ROW:
        is_tern = q_a_max == 1
        use_rms_q = (not is_tern) and (2 <= q_a_max <= 15)
        rms_alpha = 2.4 if q_a_max <= 3 else (2.9 if q_a_max <= 5 else (3.1 if q_a_max <= 7 else 3.5))
        hi_output = meta.get("outlier_output_index", 2 if emit_o_hi_if_k_hi else None)
        emit_o_hi = hi_output is not None and k_hi > 0
        red_op = "warp_reduce_sum" if (is_tern or use_rms_q) else "warp_reduce_max"
        stat_scale_e = (
            "fmaxf((tot_st * rstd_v) / static_cast<float>(k_lo), 1e-7f)" if is_tern
            else (f"fmaxf(sqrtf((tot_st * rstd_v * rstd_v) / static_cast<float>(k_lo)) * {_fmt_f32(rms_alpha / float(q_a_max))}, 1e-7f)" if use_rms_q
            else "fmaxf((tot_st * rstd_v) / static_cast<float>(QA), 1e-7f)")
        )
        stat_scale_no_rms = (
            "fmaxf(tot_st / static_cast<float>(k_lo), 1e-7f)" if is_tern
            else (f"fmaxf(sqrtf(tot_st / static_cast<float>(k_lo)) * {_fmt_f32(rms_alpha / float(q_a_max))}, 1e-7f)" if use_rms_q
            else "fmaxf(tot_st / static_cast<float>(QA), 1e-7f)")
        )
        body: list[str] = [
            f"    constexpr int32_t RA = {ra}, BA = {ba}, QA = {q_a_max}, NW = {n_warps}, K_HI = {k_hi};",
            "    __shared__ float sm_a[NW], sm_b[NW], sm_c[NW], sm_stat[RA], sm_rstd[RA];",
            "    const int32_t grp = static_cast<int32_t>(blockIdx.x), tid = static_cast<int32_t>(threadIdx.x), warp = tid >> 5, lane = tid & 31;",
            f"    if (grp * RA >= rows || {dim_param} <= 0) return;",
            f"    const int32_t k_lo = max(1, {dim_param} - K_HI);",
        ]
        fuse_rms_stat = bool(is_rms and rms_x_expr and rms_w_expr and not has_fwht and not scalar_eps)
        body.append("    for (int32_t u = 0; u < RA; ++u) {")
        body.append("        const int32_t row = grp * RA + u;")
        body.append("        if (row >= rows) { if (tid == 0) { sm_rstd[u] = 1.0f; sm_stat[u] = 1.0f; } __syncthreads(); continue; }")
        body.append(f"        const int64_t row_off = static_cast<int64_t>(row) * {dim_param};")
        if fuse_rms_stat:
            assert rms_x_expr is not None and rms_w_expr is not None
            st_upd = "acc_st += fabsf(vw);" if is_tern else ("acc_st = fmaf(vw, vw, acc_st);" if use_rms_q else "acc_st = fmaxf(acc_st, fabsf(vw));")
            body.extend([
                "        float acc_ss = 0.0f, acc_st = 0.0f, acc_sm = 0.0f;",
                f"        for (int32_t c = tid; c < {dim_param}; c += NW * 32) {{ const float xv = {rms_x_expr('row_off', 'c')}; acc_ss = fmaf(xv, xv, acc_ss); if (c >= K_HI) {{ const float vw = xv * {rms_w_expr('c')}; {st_upd} acc_sm += vw; }} }}",
                f"        acc_ss = warp_reduce_sum(acc_ss); acc_st = {red_op}(acc_st); acc_sm = warp_reduce_sum(acc_sm); if (lane == 0) {{ sm_a[warp] = acc_ss; sm_b[warp] = acc_st; sm_c[warp] = acc_sm; }} __syncthreads();",
                f"        if (warp == 0) {{ float tot_ss = warp_reduce_sum((lane < NW) ? sm_a[lane] : 0.0f), tot_st = {red_op}((lane < NW) ? sm_b[lane] : 0.0f), tot_sm = warp_reduce_sum((lane < NW) ? sm_c[lane] : 0.0f); if (lane == 0) {{ const float rstd_v = rsqrtf(tot_ss / static_cast<float>({dim_param}) + {_fmt_f32(rms_eps)}); sm_rstd[u] = rstd_v; sm_stat[u] = {stat_scale_e}; SX[rows + row] = tot_sm * rstd_v; }} }} __syncthreads();",
                "        const float rstd_u = sm_rstd[u];",
            ])
            if emit_o_hi:
                body.append(f"        for (int32_t c = tid; c < K_HI && c < {dim_param}; c += NW * 32) O_hi[row_off + c] = f32_to_bf16_rn({_val_expr('row_off', 'c', 'rstd_u')});")
        else:
            if is_rms:
                assert rms_x_expr is not None and rms_w_expr is not None
                body.extend([
                    "        float acc_ss = 0.0f;",
                    f"        for (int32_t c = tid; c < {dim_param}; c += NW * 32) {{ const float xv = {rms_x_expr('row_off', 'c')}; acc_ss = fmaf(xv, xv, acc_ss); }}",
                    "        acc_ss = warp_reduce_sum(acc_ss); if (lane == 0) sm_a[warp] = acc_ss; __syncthreads();",
                    f"        if (warp == 0) {{ float tot = warp_reduce_sum((lane < NW) ? sm_a[lane] : 0.0f); if (lane == 0) sm_rstd[u] = rsqrtf(tot / static_cast<float>({dim_param}) + {_fmt_f32(rms_eps)}); }} __syncthreads();",
                    "        const float rstd_u = sm_rstd[u];",
                ])
            else:
                body.append("        if (tid == 0) sm_rstd[u] = 1.0f; const float rstd_u = 1.0f; (void)rstd_u;")
            if emit_o_hi:
                body.append(f"        for (int32_t c = tid; c < K_HI && c < {dim_param}; c += NW * 32) O_hi[row_off + c] = f32_to_bf16_rn({_val_expr('row_off', 'c', 'rstd_u')});")
            body.append("        float acc_st = 0.0f, acc_sm = 0.0f;")
            if has_fwht:
                st_fw = "acc_st += fabsf(v0) + fabsf(v1);" if is_tern else ("acc_st = fmaf(v0, v0, fmaf(v1, v1, acc_st));" if use_rms_q else "acc_st = fmaxf(acc_st, fmaxf(fabsf(v0), fabsf(v1)));")
                body.extend([
                    f"        for (int32_t blk = warp; blk < ((k_lo + 63) >> 6); blk += NW) {{ const int32_t c0 = K_HI + (blk << 6) + (lane << 1), c1 = c0 + 1;",
                    f"            float v0 = (c0 < {dim_param}) ? ({_val_expr('row_off', 'c0', 'rstd_u')}) : 0.0f, v1 = (c1 < {dim_param}) ? ({_val_expr('row_off', 'c1', 'rstd_u')}) : 0.0f;",
                    *([f"            {rad_flip_pre}"] if rad_flip_pre else []),
                    "            fwht64_warp_pair(v0, v1, static_cast<unsigned int>(lane));",
                    *([f"            {rad_flip_post}"] if rad_flip_post else []),
                    f"            {st_fw} acc_sm += v0 + v1; }}",
                ])
            else:
                st_sc = "acc_st += fabsf(v);" if is_tern else ("acc_st = fmaf(v, v, acc_st);" if use_rms_q else "acc_st = fmaxf(acc_st, fabsf(v));")
                body.append(f"        for (int32_t c = K_HI + tid; c < {dim_param}; c += NW * 32) {{ const float v = {_val_expr('row_off', 'c', 'rstd_u')}; {st_sc} acc_sm += v; }}")
            body.extend([
                f"        acc_st = {red_op}(acc_st); acc_sm = warp_reduce_sum(acc_sm); if (lane == 0) {{ sm_b[warp] = acc_st; sm_c[warp] = acc_sm; }} __syncthreads();",
                f"        if (warp == 0) {{ float tot_st = {red_op}((lane < NW) ? sm_b[lane] : 0.0f), tot_sm = warp_reduce_sum((lane < NW) ? sm_c[lane] : 0.0f); if (lane == 0) {{ sm_stat[u] = {stat_scale_no_rms}; SX[rows + row] = tot_sm; }} }} __syncthreads();",
            ])
        if not is_tern:
            body.append("        if (tid == 0) SX[row] = sm_stat[u];")
        body.append("    }")
        body.append(f"    const int64_t pk_off = static_cast<int64_t>(grp) * {dim_param};")
        body.append("    float inv_s_u[RA], rstd_l[RA];\n    #pragma unroll\n    for (int32_t u = 0; u < RA; ++u) { inv_s_u[u] = 1.0f / sm_stat[u]; rstd_l[u] = sm_rstd[u]; }")
        if is_tern:
            body.append("    float dot_u[RA], cnt_u[RA];\n    #pragma unroll\n    for (int32_t u = 0; u < RA; ++u) { dot_u[u] = 0.0f; cnt_u[u] = 0.0f; }")
        if has_fwht:
            body.extend([
                "    for (int32_t blk = warp; blk < ((k_lo + 63) >> 6); blk += NW) {",
                "        const int32_t c0 = K_HI + (blk << 6) + (lane << 1), c1 = c0 + 1;",
                "        int32_t pk0 = 0, pk1 = 0, rad = 1;",
                "        #pragma unroll",
                "        for (int32_t u = 0; u < RA; ++u) {",
                "            const int32_t row = grp * RA + u;",
                "            if (row < rows) {",
                f"                const int64_t row_off = static_cast<int64_t>(row) * {dim_param};",
                f"                float v0 = (c0 < {dim_param}) ? ({_val_expr('row_off', 'c0', 'rstd_l[u]')}) : 0.0f;",
                f"                float v1 = (c1 < {dim_param}) ? ({_val_expr('row_off', 'c1', 'rstd_l[u]')}) : 0.0f;",
                *([f"                {rad_flip_pre}"] if rad_flip_pre else []),
                "                fwht64_warp_pair(v0, v1, static_cast<unsigned int>(lane));",
                *([f"                {rad_flip_post}"] if rad_flip_post else []),
                "                const int32_t q0 = max(-QA, min(QA, __float2int_rn(v0 * inv_s_u[u]))), q1 = max(-QA, min(QA, __float2int_rn(v1 * inv_s_u[u])));",
                "                pk0 += q0 * rad; pk1 += q1 * rad;",
                *([f"                if (c0 < {dim_param}) {{ dot_u[u] = fmaf(v0, static_cast<float>(q0), dot_u[u]); cnt_u[u] += fabsf(static_cast<float>(q0)); }}",
                   f"                if (c1 < {dim_param}) {{ dot_u[u] = fmaf(v1, static_cast<float>(q1), dot_u[u]); cnt_u[u] += fabsf(static_cast<float>(q1)); }}"] if is_tern else []),
                "            }",
                "            rad *= BA;",
                "        }",
                f"        if (c0 < {dim_param}) O[pk_off + c0] = static_cast<int8_t>(max(-128, min(127, pk0)));",
                f"        if (c1 < {dim_param}) O[pk_off + c1] = static_cast<int8_t>(max(-128, min(127, pk1)));",
                "    }",
            ])
        else:
            body.extend([
                f"    for (int32_t c = K_HI + tid; c < {dim_param}; c += NW * 32) {{",
                "        int32_t pk = 0, rad = 1;",
                "        #pragma unroll",
                "        for (int32_t u = 0; u < RA; ++u) {",
                "            const int32_t row = grp * RA + u;",
                "            if (row < rows) {",
                f"                const int64_t row_off = static_cast<int64_t>(row) * {dim_param};",
                f"                const float y = {_val_expr('row_off', 'c', 'rstd_l[u]')};",
                "                const int32_t q = max(-QA, min(QA, __float2int_rn(y * inv_s_u[u])));",
                "                pk += q * rad;",
                *(["                dot_u[u] = fmaf(y, static_cast<float>(q), dot_u[u]); cnt_u[u] += fabsf(static_cast<float>(q));"] if is_tern else []),
                "            }",
                "            rad *= BA;",
                "        }",
                "        O[pk_off + c] = static_cast<int8_t>(max(-128, min(127, pk)));",
                "    }",
            ])
        if is_tern:
            body.extend([
                "    for (int32_t u = 0; u < RA; ++u) {",
                "        const int32_t row = grp * RA + u; if (row >= rows) continue;",
                "        float d = warp_reduce_sum(dot_u[u]), cn = warp_reduce_sum(cnt_u[u]);",
                "        if (lane == 0) { sm_a[warp] = d; sm_b[warp] = cn; } __syncthreads();",
                "        if (warp == 0) { float td = warp_reduce_sum((lane < NW) ? sm_a[lane] : 0.0f), tc = warp_reduce_sum((lane < NW) ? sm_b[lane] : 0.0f); if (lane == 0) SX[row] = fmaxf(td / fmaxf(tc, 1.0f), 1e-7f); } __syncthreads();",
                "    }",
            ])
        o_hi_p = [("uint16_t* __restrict__ O_hi", "O_hi", "ptr")] if emit_o_hi else []
        o_hi_b = (("O_hi", "out_edge", str(hi_output)),) if emit_o_hi else ()
        params = [*eff_in_params, ("int8_t* __restrict__ O", "O", "ptr"), ("float* __restrict__ SX", "SX", "ptr"), *o_hi_p, ("int32_t rows", "rows", "i32"), (f"int32_t {dim_param}", dim_param, "i32"), *ep_params_ev]
        pbinds = (*eff_in_pbinds, ("O", "out_edge", "0"), ("SX", "out_edge", "1"), *o_hi_b, *ep_ptr_binds_ev)
        return _emit_kernel(
            kernel_name=kernel_name, params=params, body_stmts=body, program_kind=prog.kind, monoid_kind=prog.monoid.combine_kind,
            epilogue_ops=ep_ops, default_block=(n_warps * _SM120_WARP_SIZE, 1, 1), smem_bytes=0,
            features=[*eff_features, f"per_row_i8:ra{ra}_ba{ba}_qa{q_a_max}", *([f"outlier_split_k={k_hi}"] if k_hi > 0 else []), *(["ep:fwht64"] if has_fwht else []), *ep_feats_ev],
            stage_role=stage_role, output_param_names=("O", "SX", *(["O_hi"] if o_hi_p else [])), weight_param_names=weight_param_names,
            extra_helpers=extra_helpers, bf16=(eff_in_bf16 or bool(o_hi_p)), transfer_mode=transfer_mode,
            tile_config=(("num_warps", n_warps), ("row_pack", ra), ("base_a", ba), ("q_a_max", q_a_max), *([("outlier_split_k", k_hi)] if k_hi > 0 else [])),
            launch_grid=((rows_total + ra - 1) // ra, 1, 1), ptr_bindings=pbinds,
        )

    # Single-pass block-64 / NVFP4 / dense row transform (for repr_convert, rms_norm forward, and row-mode pointwise)
    grid_y_blk = is_rc if use_grid_y_blk_stride is None else bool(use_grid_y_blk_stride)
    o_bf16 = eff_dst_cod == ExecCodomain.BF16
    src_q, dst_q, src_nv4, dst_nv4 = (is_rc and eff_src_cod in (ExecCodomain.I8, ExecCodomain.FP8)), (eff_dst_cod in (ExecCodomain.I8, ExecCodomain.FP8)), (is_rc and eff_src_cod == ExecCodomain.FP4), (eff_dst_cod == ExecCodomain.FP4)
    is_id = bool(is_rc and (not has_fwht) and (eff_src_cod == eff_dst_cod) and ra == 1 and q_a_max == 127 and k_hi == 0 and scale_mode == src_scale_mode and not scalar_eps)
    row_expr = "static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(gridDim.x) + static_cast<int32_t>(blockIdx.x)" if (is_rms and not grid_y_blk) else "static_cast<int32_t>(blockIdx.x)"
    body = [
        *([f"    __shared__ float sm_ss[{n_warps}], sm_rstd;"] if is_rms else []),
        f"    const int32_t row = {row_expr}; if (row >= rows || {dim_param} <= 0) return;",
        "    const int32_t tid = static_cast<int32_t>(threadIdx.x), warp = tid >> 5, lane = tid & 31, num_warps = static_cast<int32_t>(blockDim.x) >> 5;",
        f"    const int64_t row_off = static_cast<int64_t>(row) * {dim_param}, total_elems = static_cast<int64_t>(rows) * {dim_param};",
    ]
    if is_rms:
        assert rms_x_expr is not None and rms_w_expr is not None
        body.extend([
            "    float ss = 0.0f;",
            f"    for (int32_t c = tid; c < {dim_param}; c += static_cast<int32_t>(blockDim.x)) {{ const float xv = {rms_x_expr('row_off', 'c')}; ss = fmaf(xv, xv, ss); }}",
            "    ss = warp_reduce_sum(ss); if (lane == 0) sm_ss[warp] = ss; __syncthreads();",
            f"    if (warp == 0) {{ float tot = warp_reduce_sum((lane < {n_warps}) ? sm_ss[lane] : 0.0f); if (lane == 0) sm_rstd = rsqrtf(tot / static_cast<float>({dim_param}) + {_fmt_f32(rms_eps)}); }}",
            "    __syncthreads(); const float rstd = sm_rstd;",
        ])
    if is_rms and not dst_q and not dst_nv4 and not has_fwht:
        assert rms_x_expr is not None and rms_w_expr is not None
        ep_stmts, ep_params, ep_feats = _emit_scalar_epilogue_stmts("val", scalar_eps, col_expr="c", out_idx_expr="out_idx", res_is_bf16=o_bf16, indent="        ")
        body.extend([
            f"    for (int32_t c = tid; c < {dim_param}; c += static_cast<int32_t>(blockDim.x)) {{",
            f"        const int64_t out_idx = row_off + c; (void)out_idx; float val = {rms_x_expr('row_off', 'c')} * rstd * {rms_w_expr('c')};",
            *ep_stmts,
            f"        O[out_idx] = {_store_expr('val', o_bf16)};",
            "    }",
        ])
    else:
        body.append(
            f"    const int32_t n_blk64 = ({dim_param} + 63) >> 6, blk_start = {'static_cast<int32_t>(blockIdx.y) * num_warps + warp' if grid_y_blk else 'warp'}, blk_stride = {'static_cast<int32_t>(gridDim.y) * num_warps' if grid_y_blk else 'num_warps'};"
        )
        src_fp8_mx, dst_fp8_mx = (is_rc and eff_src_cod == ExecCodomain.FP8), (eff_dst_cod == ExecCodomain.FP8)
        src_i8_b64, dst_i8_b64 = (is_rc and eff_src_cod == ExecCodomain.I8 and not src_pr_i8), (eff_dst_cod == ExecCodomain.I8)
        if src_i8_b64 or dst_i8_b64 or src_fp8_mx or dst_fp8_mx:
            body.append(f"    const int64_t scale_byte_off = {emit_tail_scale_offset_c_expr('total_elems', elem_bytes=1, align=al)}, total_scale_blks = total_elems >> 6;")
        if src_nv4 or dst_nv4:
            body.append(f"    const int64_t nvfp4_sf_byte_off = {emit_tail_scale_offset_c_expr('(total_elems >> 1)', elem_bytes=1, align=al)};")
        if src_i8_b64:
            body.append("    const float* x_scales = reinterpret_cast<const float*>(reinterpret_cast<const uint8_t*>(X) + scale_byte_off);")
        if dst_i8_b64:
            body.append("    float* o_scales = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(O) + scale_byte_off);")
        if src_fp8_mx:
            body.append("    const uint8_t* x_mxfp8_sf = reinterpret_cast<const uint8_t*>(X) + scale_byte_off;")
        if dst_fp8_mx:
            body.append("    uint8_t* o_mxfp8_sf = reinterpret_cast<uint8_t*>(O) + scale_byte_off;")
        if src_nv4:
            body.append("    const uint8_t* x_nvfp4_sf = reinterpret_cast<const uint8_t*>(X) + nvfp4_sf_byte_off;")
        if dst_nv4:
            body.append("    uint8_t* o_nvfp4_sf = reinterpret_cast<uint8_t*>(O) + nvfp4_sf_byte_off;")
        body.append("    for (int32_t blk = blk_start; blk < n_blk64; blk += blk_stride) {")
        body.append("        const int32_t c0 = (blk << 6) + (lane << 1), c1 = c0 + 1;")
        if is_id:
            ep_params, ep_feats = [], []
            body.extend([
                f"        if (c1 < {dim_param}) O[(row_off >> 1) + (blk << 5) + lane] = X[(row_off >> 1) + (blk << 5) + lane];",
                f"        if ((lane & 7) == 0 && (c0 + 15) < {dim_param}) o_nvfp4_sf[(row_off >> 4) + (blk << 2) + (lane >> 3)] = x_nvfp4_sf[(row_off >> 4) + (blk << 2) + (lane >> 3)];",
            ] if src_nv4 else [
                f"        if (c0 < {dim_param}) O[row_off + c0] = X[row_off + c0]; if (c1 < {dim_param}) O[row_off + c1] = X[row_off + c1];",
                *(["        const int64_t sc_idx = (row_off + (static_cast<int64_t>(blk) << 6)) >> 6; if (lane == 0 && sc_idx < total_scale_blks) o_scales[sc_idx] = x_scales[sc_idx];"] if src_i8_b64 else []),
                *([f"        if ((lane & 15) == 0 && (c0 + 31) < {dim_param}) o_mxfp8_sf[(row_off >> 5) + (blk << 1) + (lane >> 4)] = x_mxfp8_sf[(row_off >> 5) + (blk << 1) + (lane >> 4)];"] if src_fp8_mx else []),
            ])
        else:
            if is_rms:
                assert rms_x_expr is not None and rms_w_expr is not None
                body.append(f"        float v0 = (c0 < {dim_param}) ? ({rms_x_expr('row_off', 'c0')} * rstd * {rms_w_expr('c0')}) : 0.0f, v1 = (c1 < {dim_param}) ? ({rms_x_expr('row_off', 'c1')} * rstd * {rms_w_expr('c1')}) : 0.0f;")
            elif not is_rc:
                body.append(f"        float v0 = (c0 < {dim_param}) ? ({eff_eval('row_off', 'c0')}) : 0.0f, v1 = (c1 < {dim_param}) ? ({eff_eval('row_off', 'c1')}) : 0.0f;")
            elif src_nv4:
                body.append(f"        float v0 = 0.0f, v1 = 0.0f; if (c1 < {dim_param}) {{ const uint8_t pk = X[(row_off >> 1) + (blk << 5) + lane]; const float sf = ue4m3_to_f32_u(x_nvfp4_sf[(row_off >> 4) + (blk << 2) + (lane >> 3)]); v0 = fp4_e2m1_to_f32(pk & 0x0FU) * sf; v1 = fp4_e2m1_to_f32(pk >> 4U) * sf; }}")
            elif src_fp8_mx:
                body.extend([
                    "        const float in_sc = __uint_as_float(static_cast<uint32_t>(x_mxfp8_sf[(row_off >> 5) + (blk << 1) + (lane >> 4)]) << 23U);",
                    f"        float v0 = (c0 < {dim_param}) ? (fp8_e4m3_to_f32(X[row_off + c0]) * in_sc) : 0.0f, v1 = (c1 < {dim_param}) ? (fp8_e4m3_to_f32(X[row_off + c1]) * in_sc) : 0.0f;",
                ])
            elif src_q:
                sc_stmt = "        const float in_sc = SX_IN[row];" if src_pr_i8 else "        const int64_t sc_idx = (row_off + (static_cast<int64_t>(blk) << 6)) >> 6; const float in_sc = (sc_idx < total_scale_blks) ? x_scales[sc_idx] : 1.0f;"
                body.extend([
                    sc_stmt,
                    f"        float v0 = (c0 < {dim_param}) ? (static_cast<float>(X[row_off + c0]) * in_sc) : 0.0f, v1 = (c1 < {dim_param}) ? (static_cast<float>(X[row_off + c1]) * in_sc) : 0.0f;",
                ])
            elif eff_src_cod == ExecCodomain.BF16:
                body.append(f"        float v0 = 0.0f, v1 = 0.0f; if (c1 < {dim_param} && ((row_off & 1) == 0)) {{ uint32_t p32 = *reinterpret_cast<const uint32_t*>(X + row_off + c0); v0 = bf16_to_f32(static_cast<uint16_t>(p32 & 0xFFFFU)); v1 = bf16_to_f32(static_cast<uint16_t>(p32 >> 16U)); }} else {{ if (c0 < {dim_param}) v0 = bf16_to_f32(X[row_off + c0]); if (c1 < {dim_param}) v1 = bf16_to_f32(X[row_off + c1]); }}")
            else:
                body.append(f"        float v0 = (c0 < {dim_param}) ? X[row_off + c0] : 0.0f, v1 = (c1 < {dim_param}) ? X[row_off + c1] : 0.0f;")
            ep0_stmts, ep_params, ep_feats = _emit_scalar_epilogue_stmts("v0", scalar_eps, col_expr="c0", out_idx_expr="(row_off + c0)", res_is_bf16=o_bf16, indent="        ")
            ep1_stmts, _, _ = _emit_scalar_epilogue_stmts("v1", scalar_eps, col_expr="c1", out_idx_expr="(row_off + c1)", res_is_bf16=o_bf16, indent="        ")
            if scalar_eps:
                body.append(f"        if (c0 < {dim_param}) {{ {' '.join(s.strip() for s in ep0_stmts)} }} if (c1 < {dim_param}) {{ {' '.join(s.strip() for s in ep1_stmts)} }}")
            if has_fwht:
                if rad_flip_pre:
                    body.append(f"        {rad_flip_pre}")
                body.append("        fwht64_warp_pair(v0, v1, static_cast<unsigned int>(lane));")
                if rad_flip_post:
                    body.append(f"        {rad_flip_post}")
            if dst_q:
                body.extend(_emit_blk64_quant_store(eff_dst_cod, cols_var=dim_param, need_sc_idx=(not src_i8_b64)))
            elif dst_nv4:
                body.extend([
                    "        float m16 = fmaxf(fabsf(v0), fabsf(v1)); m16 = fmaxf(m16, __shfl_xor_sync(0xFFFFFFFFU, m16, 4)); m16 = fmaxf(m16, __shfl_xor_sync(0xFFFFFFFFU, m16, 2)); m16 = fmaxf(m16, __shfl_xor_sync(0xFFFFFFFFU, m16, 1));",
                    "        const uint8_t sfu = f32_to_ue4m3_rn(m16 * (1.0f / 6.0f)); const float inv_s = (sfu != 0U) ? (1.0f / ue4m3_to_f32_u(sfu)) : 0.0f;",
                    f"        if (c1 < {dim_param}) O[(row_off >> 1) + (blk << 5) + lane] = pack_e2m1x2_rn(v0 * inv_s, v1 * inv_s);",
                    f"        if ((lane & 7) == 0 && (c0 + 15) < {dim_param}) o_nvfp4_sf[(row_off >> 4) + (blk << 2) + (lane >> 3)] = sfu;",
                ])
            elif o_bf16:
                body.append(f"        if (c1 < {dim_param} && ((row_off & 1) == 0)) {{ *reinterpret_cast<uint32_t*>(O + row_off + c0) = static_cast<uint32_t>(f32_to_bf16_rn(v0)) | (static_cast<uint32_t>(f32_to_bf16_rn(v1)) << 16U); }} else {{ if (c0 < {dim_param}) O[row_off + c0] = f32_to_bf16_rn(v0); if (c1 < {dim_param}) O[row_off + c1] = f32_to_bf16_rn(v1); }}")
            else:
                body.append(f"        if (c0 < {dim_param}) O[row_off + c0] = v0; if (c1 < {dim_param}) O[row_off + c1] = v1;")
        body.append("    }")

    ep_ptr_b = tuple((p[1], "ep_in", str(i)) for i, p in enumerate(ep_params) if p[2] == "ptr")
    params_out = [*eff_in_params, (f"{ty_map[eff_dst_cod]}* __restrict__ O", "O", "ptr"), ("int32_t rows", "rows", "i32"), (f"int32_t {dim_param}", dim_param, "i32"), *ep_params]
    pbinds_out = (*eff_in_pbinds, ("O", "out_edge", "0"), *ep_ptr_b) if (src_pr_i8 or stage_role == StageRole.POINTWISE) else ()
    lg = (rows_total, 1, 1) if stage_role == StageRole.POINTWISE else None
    extra_feats = [f"quant={quant_mode}"] if not is_rc else []
    fwht_feat = ["ep:fwht64" if not is_rc else "fwht64"] if has_fwht else []
    return _emit_kernel(
        kernel_name=kernel_name, params=params_out, body_stmts=body, program_kind=prog.kind, monoid_kind=prog.monoid.combine_kind,
        epilogue_ops=ep_ops, default_block=(n_warps * _SM120_WARP_SIZE, 1, 1), smem_bytes=0,
        features=[*eff_features, *extra_feats, *fwht_feat, *ep_feats], stage_role=stage_role,
        output_param_names=("O",), weight_param_names=weight_param_names, extra_helpers=extra_helpers,
        bf16=(eff_in_bf16 or o_bf16), transfer_mode=transfer_mode, tile_config=(("num_warps", n_warps),),
        launch_grid=lg, ptr_bindings=pbinds_out,
    )


def _emit_rms_norm_kernel(
    prog: TileMonoidProgram, ep_ops: tuple[EpilogueOp, ...], kernel_name: str, transfer_mode: str, *,
    backward: bool = False, plan: ParetoTilePlan | None = None,
) -> Sm120JitKernelSource:
    """Emit warp-reduced BF16/FP32 RMSNorm forward (+ optional FWHT64/I8/FP8) or backward (dX + atomic dW)."""
    n_warps = _plan_num_warps(plan)
    meta, ep_pd = dict(prog.metadata), dict(prog.epilogue.params)
    _, st_pd = _step_params(prog)
    eps = float(meta.get("eps", ep_pd.get("eps", st_pd.get("eps", 1e-6))))
    gemma_offset = bool(meta.get("gemma_offset", ep_pd.get("gemma_offset", st_pd.get("gemma_offset", False))))
    in_atom = prog.inputs[0].primary_atom if prog.inputs else TensorAtom.BF16
    w_atom = prog.inputs[1].primary_atom if len(prog.inputs) > 1 else in_atom
    out_atom = prog.epilogue.out_type.primary_atom if prog.epilogue.out_type else in_atom
    in_bf16, w_bf16 = _atom_is_bf16(in_atom), _atom_is_bf16(w_atom)

    def _w_expr(c_var: str) -> str:
        raw_w = _load_expr(f"W[{c_var}]", w_bf16)
        return f"((W != nullptr) ? {f'({raw_w} + 1.0f)' if gemma_offset else raw_w} : 1.0f)"

    row_hdr = [
        "    const int32_t row = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(gridDim.x) + static_cast<int32_t>(blockIdx.x); if (row >= rows || dim <= 0) return;",
        "    const int32_t tid = static_cast<int32_t>(threadIdx.x), warp = tid >> 5, lane = tid & 31; const int64_t row_off = static_cast<int64_t>(row) * dim;",
    ]
    if backward:
        o_bf16 = _atom_is_bf16(out_atom)
        in_ty, w_ty, o_ty = _c_elem_type(in_bf16), _c_elem_type(w_bf16), _c_elem_type(o_bf16)
        scalar_eps = tuple(op for op in ep_ops if op.is_scalar_register_op)
        ep_stmts, ep_params, ep_feats = _emit_scalar_epilogue_stmts("dx_v", scalar_eps, col_expr="c", out_idx_expr="out_idx", res_is_bf16=o_bf16, indent="        ")
        dw_add = "atomicAdd_bf16(&dW[c], dyv * xv * rstd);" if o_bf16 else "atomicAdd(&dW[c], dyv * xv * rstd);"
        body = [
            f"    __shared__ float sm_ss[{n_warps}], sm_dot[{n_warps}], sm_rstd, sm_coeff;", *row_hdr,
            "    float ss = 0.0f, dot = 0.0f;",
            f"    for (int32_t c = tid; c < dim; c += static_cast<int32_t>(blockDim.x)) {{ const float xv = {_load_expr('X[row_off + c]', in_bf16)}, dyv = {_load_expr('dY[row_off + c]', in_bf16)}, wv = {_w_expr('c')}; ss = fmaf(xv, xv, ss); dot = fmaf(dyv * wv, xv, dot); }}",
            "    ss = warp_reduce_sum(ss); dot = warp_reduce_sum(dot); if (lane == 0) { sm_ss[warp] = ss; sm_dot[warp] = dot; } __syncthreads();",
            f"    if (warp == 0) {{ float tot_ss = warp_reduce_sum((lane < {n_warps}) ? sm_ss[lane] : 0.0f), tot_dot = warp_reduce_sum((lane < {n_warps}) ? sm_dot[lane] : 0.0f);",
            f"        if (lane == 0) {{ const float inv_d = 1.0f / static_cast<float>(dim), rstd = rsqrtf(tot_ss * inv_d + {_fmt_f32(eps)}); sm_rstd = rstd; sm_coeff = tot_dot * rstd * rstd * inv_d; }} }}",
            "    __syncthreads(); const float rstd = sm_rstd, coeff = sm_coeff;",
            f"    for (int32_t c = tid; c < dim; c += static_cast<int32_t>(blockDim.x)) {{ const int64_t out_idx = row_off + c; (void)out_idx; const float xv = {_load_expr('X[out_idx]', in_bf16)}, dyv = {_load_expr('dY[out_idx]', in_bf16)}, wv = {_w_expr('c')}; float dx_v = rstd * (dyv * wv - xv * coeff);",
            *ep_stmts,
            f"        dX[out_idx] = {_store_expr('dx_v', o_bf16)}; if (dW != nullptr) {dw_add} }}",
        ]
        return _emit_kernel(
            kernel_name=kernel_name, params=[(f"const {in_ty}* __restrict__ dY", "dY", "ptr"), (f"const {in_ty}* __restrict__ X", "X", "ptr"), (f"const {w_ty}* __restrict__ W", "W", "ptr"), (f"{o_ty}* __restrict__ dX", "dX", "ptr"), (f"{o_ty}* __restrict__ dW", "dW", "ptr"), ("int32_t rows", "rows", "i32"), ("int32_t dim", "dim", "i32"), *ep_params],
            body_stmts=body, program_kind=prog.kind, monoid_kind=prog.monoid.combine_kind, epilogue_ops=ep_ops,
            default_block=(n_warps * _SM120_WARP_SIZE, 1, 1), smem_bytes=0, features=["rms_norm_bwd", f"gemma_offset={int(gemma_offset)}", *ep_feats],
            stage_role=StageRole.RMS_NORM, output_param_names=("dX", "dW"), weight_param_names=("W",),
            bf16=(in_bf16 or w_bf16 or o_bf16), atomic_bf16=o_bf16,
            transfer_mode=transfer_mode, tile_config=(("num_warps", n_warps),),
        )

    return _emit_row_transform_kernel(
        prog, ep_ops, kernel_name, transfer_mode, plan=plan,
        stage_role=StageRole.RMS_NORM, features=["rms_norm", f"gemma_offset={int(gemma_offset)}"],
        in_params=[(f"const {_c_elem_type(in_bf16)}* __restrict__ X", "X", "ptr"), (f"const {_c_elem_type(w_bf16)}* __restrict__ W", "W", "ptr")],
        in_ptr_bindings=(("X", "in_edge", "0"), ("W", "in_edge", "1")), dim_param="dim",
        is_rms=True, rms_x_expr=lambda ro, c: _load_expr(f"X[{ro} + {c}]", in_bf16), rms_w_expr=_w_expr, rms_eps=eps,
        emit_o_hi_if_k_hi=True, weight_param_names=("W",), in_bf16_flag=(in_bf16 or w_bf16), use_grid_y_blk_stride=False,
    )


_CUDA_COORDINATE = {
    BufferDtype.F16: ("__half2float({})", "__float2half_rn({})", "__half"),
    BufferDtype.BF16: ("bf16_to_f32({})", "f32_to_bf16_rn({})", BUFFER_ABI[BufferDtype.BF16].cuda_type),
    BufferDtype.F32: ("{}", "{}", BUFFER_ABI[BufferDtype.F32].cuda_type),
}


def _emit_page_kernel(prog, ep_ops, name, mode):
    from .codec_micro_ir import emit_page_cuda
    spec = prog.page_map
    body = ["const unsigned lane = threadIdx.x, block = blockIdx.x, i = block*64 + 2*lane;"]
    helpers, params, bindings = [], [], []
    def bind(page, buf, direction):
        layout = page.layout
        fn = name + "_page_" + buf
        helpers.append(emit_page_cuda(page, fn, direction))
        return fn, f"{buf} + size_t(block / {layout.blocks_per_page}) * {layout.page_bytes}, block % {layout.blocks_per_page}"

    pair = ("a", "b")
    for k, (_, atom, page) in enumerate(spec.inputs):
        buf = f"X{k}"
        bindings.append((buf, "in_edge", str(k)))
        if page:
            ty = BUFFER_ABI[BufferDtype.U8].cuda_type
        else:
            read, _, ty = _CUDA_COORDINATE[ATOM_STORAGE[atom].buffer]
        params.append((f"const {ty}* __restrict__ {buf}", buf, "ptr"))
        if page:
            fn, addr = bind(page, buf, Direction.DECODE)
            body.append(f"float a{k},b{k}; {fn}({addr},lane,a{k},b{k});")
        else:
            for j,v in enumerate(pair):
                at = f"(i+{j})"
                if k == 1 and spec.op.broadcast_mod:
                    at += f" % {spec.op.broadcast_mod}"
                load = read.format(f"{buf}[{at}]")
                body.append(f"const float {v}{k} = i+{j} < {spec.lanes} ? {load} : 0;")
    if spec.op.phase:
        def scalar(expr, env):
            var = f"t{len(body)}"
            body.append(f"const float {var} = {_emit_scalar_expr_cuda(expr,env)};")
            return var
        def gather(v, index, group):
            return v if group == 1 else f"__shfl_sync(0xffffffffu,{v},{index},{group})"
        def choose(values):
            v = values[0]
            for k, item in enumerate(values[1:],1):
                v = f"((lane & {len(values)-1}) == {k} ? {item} : {v})"
            return v
        coords = spec.op.phase.emit({v:(f"a{k}",f"b{k}") for k,v in enumerate(spec.op.input_vars)},
                                    scalar, lambda a: (f"cosf({a})",f"sinf({a})"),
                                    lambda y,x: f"atan2f({y},{x})", gather, choose)
    else:
        coords = tuple(_emit_scalar_expr_cuda(spec.op.expr, {var: f"{v}{k}" for k,var in enumerate(spec.op.input_vars)}) for v in pair)
    for j,v in enumerate(pair):
        body.append(f"const float {v} = i+{j} < {spec.lanes} ? {coords[j]} : 0;")
    if spec.output:
        fn, addr = bind(spec.output, "O", Direction.ENCODE)
        ty = "uint8_t"
        body.append(f"{fn}(a,b,{addr},lane);")
    else:
        _, write, ty = _CUDA_COORDINATE[ATOM_STORAGE[spec.atom].buffer]
        for j,v in enumerate(pair):
            body.append(f"if (i+{j} < {spec.lanes}) O[i+{j}] = {write.format(v)};")
    params.append((f"{ty}* __restrict__ O", "O", "ptr"))
    role = StageRole.POINTWISE if isinstance(prog.op, PointwiseOp) else StageRole.REPR_CONVERT
    return _emit_kernel(kernel_name=name, params=params, body_stmts=body, program_kind=prog.kind,
        monoid_kind=prog.monoid.combine_kind, epilogue_ops=ep_ops, extra_helpers=helpers,
        default_block=(_SM120_WARP_SIZE,1,1), launch_grid=(spec.blocks,1,1),
        smem_bytes=0, features=["codec_page"], stage_role=role, output_param_names=("O",),
        transfer_mode=mode, ptr_bindings=(*bindings, ("O", "out_edge", "0")))


def _emit_pointwise_kernel(
    prog: TileMonoidProgram, ep_ops: tuple[EpilogueOp, ...], kernel_name: str, transfer_mode: str, *, plan: ParetoTilePlan | None = None,
) -> Sm120JitKernelSource:
    """Emit SM120 pointwise kernel directly from ``PointwiseOp.expr: ScalarExpr``."""
    view = prog.inputs[0].layout if isinstance(prog.op, IndexMapOp) else None
    pw_op = PointwiseOp() if view is not None else prog.op
    if not isinstance(pw_op, PointwiseOp):
        raise TypeError(f"Expected PointwiseOp for SM120 pointwise kernel, got {type(prog.op).__name__}")
    n_warps = _plan_num_warps(plan)
    meta = dict(prog.metadata)
    in_vars = pw_op.input_vars
    n_in = len(in_vars)
    in_ptrs = tuple(chr(ord("A") + i) if i < 6 else f"IN{i}" for i in range(n_in))
    in_locals = tuple(f"v{i}" for i in range(n_in))
    in_atom = prog.inputs[0].primary_atom if prog.inputs else TensorAtom.BF16
    out_atom = prog.epilogue.out_type.primary_atom if prog.epilogue.out_type else in_atom
    scale_mode, _, _, _, has_fwht64, quant_mode = _resolve_row_output_repr(prog, ep_ops, out_atom=out_atom, emitter="_emit_pointwise_kernel")
    scalar_eps = tuple(op for op in ep_ops if op.kind not in (PointwiseKind.FWHT64, PointwiseKind.IFWHT64, PointwiseKind.QUANT_I8, PointwiseKind.QUANT_FP8, PointwiseKind.QUANT_FP4))
    in_bf16, o_bf16 = _atom_is_bf16(in_atom), (quant_mode is None) and _atom_is_bf16(out_atom)
    in_ty, o_ty = _c_elem_type(in_bf16), _c_elem_type(o_bf16)
    y_mod = max(0, int(pw_op.broadcast_mod or meta.get("y_mod", 0)))
    cuda_expr = _emit_scalar_expr_cuda(pw_op.expr, {in_vars[i]: in_locals[i] for i in range(n_in)})
    pw_lbl = tile_op_label(pw_op)
    in_params = [(f"const {in_ty}* __restrict__ {p}", p, "ptr") for p in in_ptrs]
    in_ptr_bindings = tuple((p, "in_edge", str(i)) for i, p in enumerate(in_ptrs))

    def _pw_eval(ro: str, c: str) -> str:
        loads = " ".join(
            f"const float {in_locals[i]} = {_load_expr(f'{in_ptrs[i]}[({ro} + {c}) % {y_mod}]' if (i == 1 and y_mod > 0) else f'{in_ptrs[i]}[{ro} + {c}]', in_bf16)};"
            for i in range(n_in)
        )
        return f"([&](){{ {loads} return {cuda_expr}; }}())"

    if has_fwht64 or quant_mode is not None or (scale_mode == ScaleGranularity.PER_ROW) or "ozaki_layout" in meta:
        return _emit_row_transform_kernel(
            prog, ep_ops, kernel_name, transfer_mode, plan=plan,
            stage_role=StageRole.POINTWISE, features=[f"pointwise:{pw_lbl}"],
            in_params=in_params, in_ptr_bindings=in_ptr_bindings, dim_param="cols",
            eval_val_expr=_pw_eval, emit_o_hi_if_k_hi=True, in_bf16_flag=in_bf16, use_grid_y_blk_stride=False,
        )
    ep_stmts, ep_params, ep_feats = _emit_scalar_epilogue_stmts("out_v", scalar_eps, col_expr="static_cast<int32_t>(idx)", out_idx_expr="idx", res_is_bf16=o_bf16, indent="        ")
    def index_expr(op: str, lhs: str, rhs: str) -> str:
        token = {"add": "+", "mul": "*", "udiv": "/", "urem": "%"}[op]
        return f"({lhs} {token} {rhs})"

    load_stmts = []
    for i in range(n_in):
        idx = f"(idx % {y_mod})" if i == 1 and y_mod else "idx"
        src_idx = prog.input_element_index(i, idx, index_expr)
        value = _load_expr(f"{in_ptrs[i]}[{src_idx}]", in_bf16)
        load_stmts.append(f"        const float {in_locals[i]} = {value};")
    body = [
        "    const int64_t tid = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) + static_cast<int64_t>(threadIdx.x);",
        "    const int64_t stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x), n_tot = static_cast<int64_t>(numel);",
        f"    for (int64_t idx = tid; idx < n_tot && idx < {int(meta.get('numel', prog.batch * prog.m * prog.n))}LL; idx += stride) {{",
        *load_stmts,
        f"        float out_v = {cuda_expr};",
        *ep_stmts, f"        O[idx] = {_store_expr('out_v', o_bf16)};",
        "    }",
    ]
    return _emit_kernel(
        kernel_name=kernel_name, params=[*in_params, (f"{o_ty}* __restrict__ O", "O", "ptr"), ("int32_t numel", "numel", "i32"), *ep_params],
        body_stmts=body, program_kind=prog.kind, monoid_kind=prog.monoid.combine_kind, epilogue_ops=ep_ops,
        default_block=(n_warps * _SM120_WARP_SIZE, 1, 1), smem_bytes=0, features=[f"pointwise:{pw_lbl}", *ep_feats],
        stage_role=StageRole.POINTWISE, output_param_names=("O",), bf16=(in_bf16 or o_bf16),
        transfer_mode=transfer_mode, tile_config=(("num_warps", n_warps),),
        ptr_bindings=(*in_ptr_bindings, ("O", "out_edge", "0")),
    )


def _emit_rope_kernel(
    prog: TileMonoidProgram, ep_ops: tuple[EpilogueOp, ...], kernel_name: str, transfer_mode: str, *, plan: ParetoTilePlan | None = None,
) -> Sm120JitKernelSource:
    """Emit SO(2) pairwise rotary position embedding kernel over ``(rows, head_dim)``."""
    n_warps = _plan_num_warps(plan)
    meta, (_, st_pd) = dict(prog.metadata), _step_params(prog)
    num_heads = max(1, int(meta.get("num_heads", st_pd.get("num_heads", 1))))
    rope_sign = float(meta.get("rope_sign", st_pd.get("sign", -1.0 if bool(meta.get("inverse", st_pd.get("inverse", False))) else 1.0)))
    inline_tables = prog.rope is not None
    in_atom = prog.inputs[0].primary_atom if prog.inputs else TensorAtom.BF16
    in_bf16, o_bf16 = _atom_is_bf16(in_atom), _atom_is_bf16(prog.epilogue.out_type.primary_atom if prog.epilogue.out_type else in_atom)
    scalar_eps = tuple(op for op in ep_ops if op.is_scalar_register_op)
    ep0_stmts, ep_params, ep_feats = _emit_scalar_epilogue_stmts("o0", scalar_eps, col_expr="j", out_idx_expr="(row_off + j)", res_is_bf16=o_bf16, indent="        ")
    ep1_stmts, _, _ = _emit_scalar_epilogue_stmts("o1", scalar_eps, col_expr="(j + half)", out_idx_expr="(row_off + j + half)", res_is_bf16=o_bf16, indent="        ")
    if inline_tables:
        if prog.rope.angle_rad is not None:
            th_expr = _fmt_f32(float(prog.rope.angle_rad))
        else:
            r_pos = float(prog.rope.position)
            r_base = max(1.0001, float(prog.rope.base))
            th_expr = f"({_fmt_f32(r_pos)} * powf({_fmt_f32(r_base)}, -2.0f * static_cast<float>(j) / static_cast<float>(head_dim)))"
        cs_stmt = f"        float s_raw = 0.0f, c = 1.0f; __sincosf({th_expr}, &s_raw, &c); const float s = s_raw * ROPE_SIGN, a = {_load_expr('X[row_off + j]', in_bf16)}, b = {_load_expr('X[row_off + j + half]', in_bf16)};"
        params = [(f"const {_c_elem_type(in_bf16)}* __restrict__ X", "X", "ptr"), (f"{_c_elem_type(o_bf16)}* __restrict__ O", "O", "ptr"), ("int32_t rows", "rows", "i32"), ("int32_t head_dim", "head_dim", "i32"), *ep_params]
    else:
        cs_stmt = f"        const float c = cos[cs_off + j], s = sin[cs_off + j] * ROPE_SIGN, a = {_load_expr('X[row_off + j]', in_bf16)}, b = {_load_expr('X[row_off + j + half]', in_bf16)};"
        params = [(f"const {_c_elem_type(in_bf16)}* __restrict__ X", "X", "ptr"), ("const float* __restrict__ cos", "cos", "ptr"), ("const float* __restrict__ sin", "sin", "ptr"), (f"{_c_elem_type(o_bf16)}* __restrict__ O", "O", "ptr"), ("int32_t rows", "rows", "i32"), ("int32_t head_dim", "head_dim", "i32"), *ep_params]
    body = [
        f"    constexpr int32_t NUM_HEADS = {num_heads}; constexpr float ROPE_SIGN = {_fmt_f32(rope_sign)};",
        "    const int32_t row = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(gridDim.x) + static_cast<int32_t>(blockIdx.x); if (row >= rows || head_dim <= 0) return;",
        "    const int32_t half = head_dim >> 1, tok = static_cast<int32_t>(blockIdx.x) / NUM_HEADS; const int64_t row_off = static_cast<int64_t>(row) * head_dim, cs_off = static_cast<int64_t>(tok) * half;",
        "    for (int32_t j = static_cast<int32_t>(threadIdx.x); j < half; j += static_cast<int32_t>(blockDim.x)) {",
        cs_stmt,
        "        float o0 = fmaf(a, c, -b * s), o1 = fmaf(a, s, b * c);",
        *ep0_stmts, *ep1_stmts,
        f"        O[row_off + j] = {_store_expr('o0', o_bf16)}; O[row_off + j + half] = {_store_expr('o1', o_bf16)};",
        "    }",
        f"    if ((head_dim & 1) != 0 && threadIdx.x == 0) O[row_off + head_dim - 1] = {_store_expr(_load_expr('X[row_off + head_dim - 1]', in_bf16), o_bf16)};",
    ]
    return _emit_kernel(
        kernel_name=kernel_name, params=params,
        body_stmts=body, program_kind=prog.kind, monoid_kind=prog.monoid.combine_kind, epilogue_ops=ep_ops,
        default_block=(n_warps * _SM120_WARP_SIZE, 1, 1), smem_bytes=0,
        features=[f"rope:sign={rope_sign:g}", f"num_heads={num_heads}", *ep_feats], stage_role=StageRole.ROPE,
        output_param_names=("O",), bf16=(in_bf16 or o_bf16), transfer_mode=transfer_mode, tile_config=(("num_warps", n_warps),),
    )



def _emit_shift_prev_kernel(
    prog: TileMonoidProgram, ep_ops: tuple[EpilogueOp, ...], kernel_name: str, transfer_mode: str, *, plan: ParetoTilePlan | None = None,
) -> Sm120JitKernelSource:
    """Emit SM120 kernel for ``IndexMapOp(kind='shift_prev' | 'shift_next')`` along sequence axis."""
    n_warps = _plan_num_warps(plan)
    meta = dict(prog.metadata)
    l_dim = max(1, int(meta.get("seq_len", prog.m)))
    d_dim = max(1, int(meta.get("d_state", prog.n)))
    is_next = isinstance(prog.op, IndexMapOp) and prog.op.kind == IndexMapKind.SHIFT_NEXT
    in_atom = prog.inputs[0].primary_atom if prog.inputs else TensorAtom.BF16
    out_atom = prog.epilogue.out_type.primary_atom if prog.epilogue.out_type else in_atom
    in_bf16, o_bf16 = _atom_is_bf16(in_atom), _atom_is_bf16(out_atom)
    in_ty, o_ty = _c_elem_type(in_bf16), _c_elem_type(o_bf16)
    edge_cond = "t == (SEQ_LEN - 1LL)" if is_next else "t == 0LL"
    src_ref = "X[idx + D_STRIDE]" if is_next else "X[idx - D_STRIDE]"
    tag = "shift_next" if is_next else "shift_prev"
    body = [
        "    const int64_t tid = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) + static_cast<int64_t>(threadIdx.x);",
        "    const int64_t stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x), n_tot = static_cast<int64_t>(numel);",
        f"    constexpr int64_t SEQ_LEN = {l_dim}LL, D_STRIDE = {d_dim}LL;",
        "    for (int64_t idx = tid; idx < n_tot; idx += stride) {",
        "        const int64_t t = (idx / D_STRIDE) % SEQ_LEN;",
        f"        const float out_v = ({edge_cond}) ? 0.0f : {_load_expr(src_ref, in_bf16)};",
        f"        O[idx] = {_store_expr('out_v', o_bf16)};",
        "    }",
    ]
    params = [
        (f"const {in_ty}* __restrict__ X", "X", "ptr"),
        (f"{o_ty}* __restrict__ O", "O", "ptr"),
        ("int32_t numel", "numel", "i32"),
    ]
    return _emit_kernel(
        kernel_name=kernel_name, params=params, body_stmts=body, program_kind="index_map",
        monoid_kind=prog.monoid.combine_kind, epilogue_ops=ep_ops,
        default_block=(n_warps * _SM120_WARP_SIZE, 1, 1), smem_bytes=0,
        features=[f"{tag}:L={l_dim},D={d_dim}"], stage_role=StageRole.POINTWISE,
        output_param_names=("O",), bf16=(in_bf16 or o_bf16), transfer_mode=transfer_mode,
        tile_config=(("num_warps", n_warps),),
    )


def _emit_scalar_expr_cuda(expr: ScalarExpr, env: Mapping[str, str]) -> str:
    if isinstance(expr, ScalarConst):
        return _fmt_f32(float(expr.value))
    if isinstance(expr, ScalarVar):
        return env[expr.name]
    if isinstance(expr, ScalarUnary):
        v = _emit_scalar_expr_cuda(expr.x, env)
        op = expr.op
        if op == ScalarUnaryOp.EXP: return f"__expf(fminf(fmaxf(({v}), -88.0f), 88.0f))"
        if op == ScalarUnaryOp.EXP2: return f"exp2f(fminf(fmaxf(({v}), -126.0f), 126.0f))"
        if op == ScalarUnaryOp.LOG: return f"__logf(fmaxf({v}, 1e-30f))"
        if op == ScalarUnaryOp.LOG2: return f"log2f(fmaxf({v}, 1e-30f))"
        if op == ScalarUnaryOp.SQRT: return f"sqrtf(fmaxf({v}, 0.0f))"
        if op == ScalarUnaryOp.RSQRT: return f"rsqrtf(fmaxf({v}, 1e-30f))"
        if op == ScalarUnaryOp.ABS: return f"fabsf({v})"
        if op == ScalarUnaryOp.NEG: return f"(-({v}))"
        if op == ScalarUnaryOp.TANH: return f"tanhf({v})"
        if op == ScalarUnaryOp.RELU: return f"fmaxf({v}, 0.0f)"
        if op == ScalarUnaryOp.SIGMOID: return f"(1.0f / (1.0f + __expf(-fminf(fmaxf(({v}), -88.0f), 88.0f))))"
        if op == ScalarUnaryOp.SILU: return f"(([&](float _x){{ return _x / (1.0f + __expf(-fminf(fmaxf(_x, -88.0f), 88.0f))); }})({v}))"
        if op == ScalarUnaryOp.GELU: return f"(([&](float _x){{ return 0.5f * _x * (1.0f + tanhf(0.7978845608f * (_x + 0.044715f * _x * _x * _x))); }})({v}))"
        if op == ScalarUnaryOp.RECIP: return f"(([&](float _x){{ return fabsf(_x) >= 1e-30f ? (1.0f / _x) : 0.0f; }})({v}))"
        raise ValueError(f"Unsupported CUDA ScalarUnary op={op!r}")
    if isinstance(expr, ScalarBinary):
        a, b = _emit_scalar_expr_cuda(expr.a, env), _emit_scalar_expr_cuda(expr.b, env)
        bop = expr.op
        if bop == ScalarBinaryOp.ADD: return f"(({a}) + ({b}))"
        if bop == ScalarBinaryOp.SUB: return f"(({a}) - ({b}))"
        if bop == ScalarBinaryOp.MUL: return f"(({a}) * ({b}))"
        if bop == ScalarBinaryOp.DIV: return f"(([&](float _a, float _b){{ return fabsf(_b) >= 1e-30f ? (_a / _b) : 0.0f; }})({a}, {b}))"
        if bop == ScalarBinaryOp.MAX: return f"fmaxf({a}, {b})"
        if bop == ScalarBinaryOp.MIN: return f"fminf({a}, {b})"
        if bop == ScalarBinaryOp.COPYSIGN: return f"copysignf({a}, {b})"
        if bop == ScalarBinaryOp.POW: return f"(([&](float _a, float _b){{ if (_b == 0.0f) return 1.0f; if (_a <= 1e-30f) return 0.0f; return __expf(fminf(fmaxf(_b * __logf(_a), -88.0f), 88.0f)); }})({a}, {b}))"
        raise ValueError(f"Unsupported CUDA ScalarBinary op={bop!r}")
    if isinstance(expr, ScalarSelect):
        l, r = _emit_scalar_expr_cuda(expr.lhs, env), _emit_scalar_expr_cuda(expr.rhs, env)
        tv, fv = _emit_scalar_expr_cuda(expr.t_val, env), _emit_scalar_expr_cuda(expr.f_val, env)
        cmp_s = {ScalarCmpOp.GT: ">", ScalarCmpOp.GE: ">=", ScalarCmpOp.LT: "<", ScalarCmpOp.LE: "<=", ScalarCmpOp.EQ: "==", ScalarCmpOp.NE: "!="}[expr.cmp_op]
        return f"((({l}) {cmp_s} ({r})) ? ({tv}) : ({fv}))"
    raise TypeError(f"Unsupported CUDA ScalarExpr: {type(expr)!r}")


def _emit_generic_row_fold_cuda(
    prog: TileMonoidProgram, ep_ops: tuple[EpilogueOp, ...], kernel_name: str, transfer_mode: str, *, plan: ParetoTilePlan | None = None,
) -> Sm120JitKernelSource:
    """Generic SM120 CUDA compiler for ANY 0-contract ``MonoidCombineIR`` row reduction."""
    cir: MonoidCombineIR = prog.monoid.resolved_combine_ir
    B, M, K = max(1, int(prog.batch)), max(1, int(prog.m)), max(1, int(prog.k))
    n_out = max(1, len(cir.finalize_exprs))
    x_bf = _atom_is_bf16(prog.inputs[0].primary_atom if prog.inputs else TensorAtom.BF16)
    o_bf = _atom_is_bf16(prog.epilogue.out_type.primary_atom if prog.epilogue.out_type is not None else TensorAtom.FP32)
    scale_v = float(dict(prog.metadata).get("scale", 1.0))
    init_decls = [f"    float c_{i} = {_fmt_f32(float(idv))};" for i, idv in enumerate(cir.identities)]
    lifted_lines = [f"        const float lf_{i} = {_emit_scalar_expr_cuda(le, {'x': 'xv'})};" for i, le in enumerate(cir.lift_exprs)]
    step_env: dict[str, str] = {"x": "xv"}
    for ci, cn in enumerate(cir.scalar_carriers):
        step_env[f"a_{cn}"] = f"c_{ci}"
        step_env[f"b_{cn}"] = f"lf_{ci}"
    comb_lines = [f"        const float nc_{i} = {_emit_scalar_expr_cuda(ce, step_env)};" for i, ce in enumerate(cir.combine_exprs)]
    comb_assign = [f"        c_{i} = nc_{i};" for i in range(len(cir.scalar_carriers))]
    shfl_env: dict[str, str] = {}
    for ci, cn in enumerate(cir.scalar_carriers):
        shfl_env[f"a_{cn}"] = f"c_{ci}"
        shfl_env[f"b_{cn}"] = f"pc_{ci}"
    shfl_block = [
        "    #pragma unroll",
        "    for (int mask = 16; mask > 0; mask >>= 1) {",
        *[f"        const float pc_{i} = __shfl_xor_sync(0xFFFFFFFFU, c_{i}, mask);" for i in range(len(cir.scalar_carriers))],
        *[f"        const float sc_{i} = {_emit_scalar_expr_cuda(ce, shfl_env)};" for i, ce in enumerate(cir.combine_exprs)],
        *[f"        c_{i} = sc_{i};" for i in range(len(cir.scalar_carriers))],
        "    }",
    ]
    fenv = {cn: f"c_{ci}" for ci, cn in enumerate(cir.scalar_carriers)}
    fenv["count_n"] = "static_cast<float>(K)"
    store_lines = [
        f"        O[o_base + {oi}] = {_store_expr(_emit_scalar_expr_cuda(fe, fenv), o_bf)};"
        for oi, fe in enumerate(cir.finalize_exprs)
    ]
    body = [
        "    const int32_t row = static_cast<int32_t>(blockIdx.x), b = static_cast<int32_t>(blockIdx.y), lane = static_cast<int32_t>(threadIdx.x);",
        "    if (row >= M || b >= B) return;",
        "    const int64_t x_base = (static_cast<int64_t>(b) * M + row) * K;",
        f"    const int64_t o_base = (static_cast<int64_t>(b) * M + row) * {n_out};",
        *init_decls,
        "    for (int32_t k = lane; k < K; k += 32) {",
        f"        float xv = {_load_expr('X[x_base + k]', x_bf)};",
        *([f"        xv *= {_fmt_f32(scale_v)};"] if scale_v != 1.0 else []),
        *lifted_lines,
        *comb_lines,
        *comb_assign,
        "    }",
        *shfl_block,
        "    if (lane == 0) {",
        *store_lines,
        "    }",
    ]
    params = [
        (f"const {_c_elem_type(x_bf)}* __restrict__ X", "X", "ptr"),
        (f"{_c_elem_type(o_bf)}* __restrict__ O", "O", "ptr"),
        ("int32_t B", "B", "i32"), ("int32_t M", "M", "i32"), ("int32_t K", "K", "i32"),
    ]
    return _emit_kernel(
        kernel_name=kernel_name, params=params, body_stmts=body, program_kind="streaming_row_fold", monoid_kind=prog.monoid.combine_kind,
        epilogue_ops=ep_ops, default_block=(32, 1, 1), smem_bytes=0, features=("generic_monoid_combine_ir",),
        stage_role=StageRole.ROW_REDUCE, output_param_names=("O",), bf16=(x_bf or o_bf), transfer_mode=transfer_mode,
        launch_grid=(M, B, 1),
    )


def _emit_generic_streaming_2c_cuda(
    prog: TileMonoidProgram, ep_ops: tuple[EpilogueOp, ...], kernel_name: str, transfer_mode: str, *, plan: ParetoTilePlan | None = None,
) -> Sm120JitKernelSource:
    """Generic SM120 CUDA compiler for ANY 2-contract streaming ``MonoidCombineIR`` fold."""
    cir: MonoidCombineIR = prog.monoid.resolved_combine_ir
    assert cir.vector_update is not None and cir.vector_finalize is not None
    c_nodes = prog.contracts
    B, Q_len, KV_len = max(1, int(prog.batch)), max(1, int(c_nodes[0].m)), max(1, int(c_nodes[0].n))
    D_k, D_v = max(1, int(c_nodes[0].k)), max(1, int(c_nodes[1].n))
    q_bf = _atom_is_bf16(c_nodes[0].lhs.primary_atom)
    k_bf = _atom_is_bf16(c_nodes[0].rhs.primary_atom)
    v_bf = _atom_is_bf16(c_nodes[1].rhs.primary_atom)
    o_bf = _atom_is_bf16(prog.epilogue.out_type.primary_atom if prog.epilogue.out_type is not None else TensorAtom.BF16)
    meta = dict(prog.metadata)
    scale_v, softcap_v = float(meta.get("scale", 1.0)), float(meta.get("softcap", 0.0))
    causal, cdiag = bool(meta.get("causal", False)), int(meta.get("causal_diag", 1))
    slots = (D_v + 31) // 32
    init_decls = [f"    float c_{i} = {_fmt_f32(float(idv))};" for i, idv in enumerate(cir.identities)]
    lifted_lines = [f"        const float lf_{i} = {_emit_scalar_expr_cuda(le, {'x': 'score'})};" for i, le in enumerate(cir.lift_exprs)]
    step_env: dict[str, str] = {"x": "score"}
    for ci, cn in enumerate(cir.scalar_carriers):
        step_env[f"a_{cn}"] = f"c_{ci}"
        step_env[f"b_{cn}"] = f"lf_{ci}"
    comb_lines = [f"        const float nc_{i} = {_emit_scalar_expr_cuda(ce, step_env)};" for i, ce in enumerate(cir.combine_exprs)]
    vu_env = {**step_env, **{f"new_{cn}": f"nc_{ci}" for ci, cn in enumerate(cir.scalar_carriers)}}
    alpha_expr = _emit_scalar_expr_cuda(cir.vector_update[0], vu_env)
    beta_expr = _emit_scalar_expr_cuda(cir.vector_update[1], vu_env)
    fenv = {cn: f"c_{ci}" for ci, cn in enumerate(cir.scalar_carriers)}
    fenv["count_n"] = "static_cast<float>(KV_len)"
    fin_expr = _emit_scalar_expr_cuda(cir.vector_finalize, {**fenv, cir.vector_carrier_name: "o_reg[s]"})
    guard_line = [f"        if (kv > q + {cdiag - 1}) continue;"] if causal else []
    body = [
        "    const int32_t q = static_cast<int32_t>(blockIdx.x), b = static_cast<int32_t>(blockIdx.y), lane = static_cast<int32_t>(threadIdx.x);",
        "    if (q >= Q_len || b >= B) return;",
        f"    const int64_t q_base = (static_cast<int64_t>(b) * Q_len + q) * {D_k};",
        f"    const int64_t k_b_base = static_cast<int64_t>(b) * KV_len * {D_k};",
        f"    const int64_t v_b_base = static_cast<int64_t>(b) * KV_len * {D_v};",
        f"    const int64_t o_base = (static_cast<int64_t>(b) * Q_len + q) * {D_v};",
        *init_decls,
        f"    float o_reg[{slots}];",
        f"    #pragma unroll\n    for (int s = 0; s < {slots}; ++s) o_reg[s] = 0.0f;",
        "    for (int32_t kv = 0; kv < KV_len; ++kv) {",
        *guard_line,
        "        float dot = 0.0f;",
        f"        for (int32_t d = lane; d < {D_k}; d += 32) dot = fmaf({_load_expr('Q[q_base + d]', q_bf)}, {_load_expr(f'K[k_b_base + static_cast<int64_t>(kv) * {D_k} + d]', k_bf)}, dot);",
        "        float score = warp_reduce_sum(dot);",
        *([f"        score *= {_fmt_f32(scale_v)};"] if scale_v != 1.0 else []),
        *([f"        score = {_fmt_f32(softcap_v)} * tanhf(score / {_fmt_f32(softcap_v)});"] if softcap_v > 0.0 else []),
        *lifted_lines,
        *comb_lines,
        f"        const float alpha = {alpha_expr};",
        f"        const float beta = {beta_expr};",
        *[f"        c_{i} = nc_{i};" for i in range(len(cir.scalar_carriers))],
        f"        const int64_t v_row = v_b_base + static_cast<int64_t>(kv) * {D_v};",
        f"        #pragma unroll\n        for (int s = 0; s < {slots}; ++s) {{ const int32_t d = lane + s * 32; if (d < {D_v}) o_reg[s] = fmaf(beta, {_load_expr('V[v_row + d]', v_bf)}, alpha * o_reg[s]); }}",
        "    }",
        f"    #pragma unroll\n    for (int s = 0; s < {slots}; ++s) {{ const int32_t d = lane + s * 32; if (d < {D_v}) O[o_base + d] = {_store_expr(fin_expr, o_bf)}; }}",
    ]
    params = [
        (f"const {_c_elem_type(q_bf)}* __restrict__ Q", "Q", "ptr"),
        (f"const {_c_elem_type(k_bf)}* __restrict__ K", "K", "ptr"),
        (f"const {_c_elem_type(v_bf)}* __restrict__ V", "V", "ptr"),
        (f"{_c_elem_type(o_bf)}* __restrict__ O", "O", "ptr"),
        ("int32_t B", "B", "i32"), ("int32_t Q_len", "Q_len", "i32"), ("int32_t KV_len", "KV_len", "i32"),
    ]
    return _emit_kernel(
        kernel_name=kernel_name, params=params, body_stmts=body, program_kind="streaming_fold", monoid_kind=prog.monoid.combine_kind,
        epilogue_ops=ep_ops, default_block=(32, 1, 1), smem_bytes=0, features=("generic_monoid_combine_ir", "streaming_2c"),
        stage_role=StageRole.SIMT_SOFTMAX, output_param_names=("O",), bf16=(q_bf or k_bf or v_bf or o_bf), transfer_mode=transfer_mode,
        launch_grid=(Q_len, B, 1),
    )


def _with_explicit_sm120_grid(src: Sm120JitKernelSource, prog: TileMonoidProgram, plan: ParetoTilePlan | None) -> Sm120JitKernelSource:
    if src.launch_grid is not None:
        return src
    b, m, n = max(1, int(prog.batch)), max(1, int(prog.m)), max(1, int(prog.n))
    bx, by, _ = src.default_block
    tcfg = dict(src.tile_config)
    role = src.stage_role
    sf = max(1, int(tcfg.get("splits", tcfg.get("split_k", plan.split_factor if plan is not None else 1))))
    if role == StageRole.POINTWISE:
        grid = ((b * m * n + bx - 1) // bx, 1, 1)
    elif role == StageRole.REPR_CONVERT:
        nw = max(1, int(tcfg.get("num_warps", max(1, bx // 32))))
        grid = (b * m, max(1, ((n + 63) // 64 + nw - 1) // nw), 1)
    elif role == StageRole.RECURRENT_CARRY:
        grid = ((n + 63) // 64, b * m, 1)
    elif role in (StageRole.C2_CHUNKED_S1, StageRole.C2_CHUNKED_S2, StageRole.C2_AFFINE_SCAN_SPLIT_S1, StageRole.C2_AFFINE_SCAN_SPLIT_S2):
        grid = ((n + bx - 1) // bx, max(2, sf), b)
    elif role == StageRole.C2_AFFINE_SCAN:
        grid = ((n + bx - 1) // bx, b, 1)
    elif role == StageRole.C2_MATRIX_SCAN:
        grid = (b, 1, 1)
    elif role == StageRole.GROUPED_MOE:
        from .tile_monoid_ir import sparse_tile_max_tasks
        grid = (max(1, sparse_tile_max_tasks(prog, 4, max(1, by))), 1, 1)
    elif role == StageRole.RAGGED_EP:
        grid = ((n + bx - 1) // bx, m, 1)
    else:
        grid = (m, b, 1)
    lc = replace(src.launch_contract, launch_grid=grid) if src.launch_contract is not None else KernelLaunchContract(src.kernel_name, src.default_block, max(0, int(src.smem_bytes)), min_ptr_align_bytes=16, launch_grid=grid)
    return replace(src, launch_grid=grid, launch_contract=lc)


def lower_tile_monoid_to_sm120_cuda(
    prog: TileMonoidProgram, *, plan: ParetoTilePlan | None = None, epilogue_ops: Sequence[Any] = (),
    kernel_name: str | None = None, transfer_node: TileTransferEdge | None = None,
    weight_codec: CodecExpr | None = None, kv_codec: CodecExpr | None = None, skip_fwht: bool = False,
) -> Sm120JitKernelSource:
    """Lower a ``TileMonoidProgram`` AST into a single minimal specialized SM120 CUDA kernel."""
    eff_plan = plan if plan is not None else prog.selected_plan
    weight_codec = weight_codec if weight_codec is not None else getattr(prog, "weight_codec", None)
    kv_codec = kv_codec if kv_codec is not None else getattr(prog, "kv_codec", None)
    from dataclasses import replace as _rpl
    from .tile_monoid_ir import reject_dense_int8_materialization
    reject_dense_int8_materialization(_rpl(prog, weight_codec=weight_codec, kv_codec=kv_codec))
    eff_skip_fwht = bool(skip_fwht or bool(dict(prog.metadata).get("skip_fwht", False)) or resolve_canonical_epilogue(prog).skip_fwht)
    type_check_program(prog, skip_fwht=eff_skip_fwht, weight_codec=weight_codec, kv_codec=kv_codec)
    eff_eps = _collect_effective_epilogues(prog, epilogue_ops)
    mon_kind = mon_enum = prog.fold.monoid.combine_kind
    tx_mode = _resolve_transfer_mode(prog, transfer_node)
    weight_micro = lower_codec_expr(weight_codec, direction=Direction.DECODE, skip_fwht=eff_skip_fwht) if weight_codec is not None else None
    kv_micro = lower_codec_expr(kv_codec, direction=Direction.DECODE, skip_fwht=eff_skip_fwht) if kv_codec is not None else None

    ep_sig = "_".join(op.kind for op in eff_eps) if eff_eps else "id"
    _meta = parse_tile_monoid_metadata(prog.metadata)
    _step_nd, _st_pd = _step_params(prog)
    dir_sig = "_rev" if parse_scan_direction(str(_st_pd.get("direction", _meta.get("scan_direction", _meta.get("direction", "forward"))))) == ScanDirection.REVERSE else ""
    ind = prog.indirect_domain
    ind_sig = f"_{ind.mode}_{ind.direction}" if ind is not None else ""
    codec_sig = (f"_wc{int(round(weight_micro.effective_bpe * 100))}" if weight_micro is not None else "") + (f"_kvc{int(round(kv_micro.effective_bpe * 100))}" if kv_micro is not None else "")
    _raw_meta = dict(prog.metadata)
    _ta, _tb = bool(_raw_meta.get("trans_a", False)), bool(_raw_meta.get("trans_b", True))
    trans_sig = f"_ta{int(_ta)}_tb{int(_tb)}" if (_ta, _tb) != (False, True) else ""
    kname = _sanitize_ident(kernel_name or f"sm120_jit_{prog.name}_{mon_kind}{ind_sig}{dir_sig}{trans_sig}{codec_sig}_{ep_sig}")

    if prog.page_map is not None:
        return _emit_page_kernel(prog, eff_eps, kname, tx_mode)
    if ind is not None:
        ind_mode = parse_indirect_mode(ind.mode)
        if ind_mode == IndirectMode.GROUPED_MOE:
            return _with_explicit_sm120_grid(_emit_indirect_grouped_moe_kernel(prog, eff_eps, kname, tx_mode, weight_micro=weight_micro, plan=eff_plan), prog, eff_plan)
        if ind_mode == IndirectMode.PAGED_KV:
            raise ValueError(f"SM120 paged_kv attention ({prog.name!r}) lowers exclusively via canonical SM120_TC in sm120_tc_jit.py")
        elif ind_mode == IndirectMode.RAGGED_EP:
            return _with_explicit_sm120_grid(_emit_indirect_ragged_ep_kernel(prog, eff_eps, kname, tx_mode, plan=eff_plan), prog, eff_plan)
        else:
            assert_never(ind_mode)

    cir = prog.monoid.resolved_combine_ir
    mp = classify_monoid_algebra(cir)
    c_nodes = prog.contracts
    op = prog.op
    if isinstance(op, ScanOp) and op.is_single_step:
        return _with_explicit_sm120_grid(_emit_recurrent_carry(prog, eff_eps, kname, tx_mode, plan=eff_plan), prog, eff_plan)
    if not c_nodes and isinstance(op, RowFoldOp) and (op.is_euclidean_norm or op.is_bwd):
        is_bwd = op.is_bwd or (prog is not None and prog.ad_phase == ADPhase.BACKWARD)
        return _with_explicit_sm120_grid(_emit_rms_norm_kernel(prog, eff_eps, kname, tx_mode, backward=is_bwd, plan=eff_plan), prog, eff_plan)
    if not c_nodes and isinstance(op, FrameCastOp) and op.is_rope:
        return _with_explicit_sm120_grid(_emit_rope_kernel(prog, eff_eps, kname, tx_mode, plan=eff_plan), prog, eff_plan)
    if not c_nodes and isinstance(op, FrameCastOp) and not op.is_rope:
        return _with_explicit_sm120_grid(_emit_row_transform_kernel(prog, eff_eps, kname, tx_mode, plan=eff_plan), prog, eff_plan)
    if not c_nodes and isinstance(op, IndexMapOp) and op.kind in (IndexMapKind.SHIFT_PREV, IndexMapKind.SHIFT_NEXT):
        return _with_explicit_sm120_grid(_emit_shift_prev_kernel(prog, eff_eps, kname, tx_mode, plan=eff_plan), prog, eff_plan)
    if not c_nodes and prog.is_elementwise_map:
        return _with_explicit_sm120_grid(_emit_pointwise_kernel(prog, eff_eps, kname, tx_mode, plan=eff_plan), prog, eff_plan)
    if len(c_nodes) >= 2 and cir.has_vector_carrier:
        if cir.is_standard_online_softmax():
            raise ValueError(f"SM120 online_softmax ({prog.name!r}) lowers exclusively via canonical SM120_TC in sm120_tc_jit.py")
        return _emit_generic_streaming_2c_cuda(prog, eff_eps, kname, tx_mode, plan=eff_plan)
    if c_nodes and prog.monoid.alg_class == ALG_C0_COMM:
        raise ValueError(f"SM120 C0 contractions ({prog.name!r}) lower exclusively via canonical SM120_TC in sm120_tc_jit.py")

    if prog.monoid.alg_class == ALG_C1_LIFTED:
        if cir == WELFORD_COMBINE_IR:
            return _with_explicit_sm120_grid(_emit_c1_welford_kernel(prog, eff_eps, kname, tx_mode, plan=eff_plan), prog, eff_plan)
        if cir == ONLINE_LSE_COMBINE_IR:
            return _with_explicit_sm120_grid(_emit_c1_online_lse_kernel(prog, eff_eps, kname, tx_mode, plan=eff_plan), prog, eff_plan)
        return _emit_generic_row_fold_cuda(prog, eff_eps, kname, tx_mode, plan=eff_plan)
    if prog.monoid.alg_class == ALG_C2_INTERVAL:
        if mp.is_affine_scan:
            return _with_explicit_sm120_grid(_emit_c2_affine_scan_family(prog, eff_eps, kname, mode="single", transfer_mode=tx_mode, plan=eff_plan)[0], prog, eff_plan)
        if mp.is_matrix_scan:
            return _with_explicit_sm120_grid(_emit_c2_matrix_scan_kernel(prog, eff_eps, kname, tx_mode, plan=eff_plan), prog, eff_plan)
        raise ValueError(f"Unsupported C2 interval monoid {cir!r} in program {prog.name!r}")
    if prog.monoid.alg_class == ALG_C0_COMM and not c_nodes:
        if mon_enum in (MonoidKind.C0_MAX, MonoidKind.C0_MIN):
            return _with_explicit_sm120_grid(_emit_c0_row_reduce_kernel(prog, "max" if mon_enum == MonoidKind.C0_MAX else "min", eff_eps, kname, tx_mode, plan=eff_plan), prog, eff_plan)
        return _emit_generic_row_fold_cuda(prog, eff_eps, kname, tx_mode, plan=eff_plan)
    raise ValueError(f"Unsupported TileMonoidProgram monoid combine_ir={cir!r} in program {prog.name!r}")


def lower_chunked_c2_affine_scan_to_sm120_cuda(
    prog: TileMonoidProgram, *, splits: int | None = None, plan: ParetoTilePlan | None = None,
    epilogue_ops: Sequence[Any] = (), kernel_name: str | None = None,
) -> tuple[Sm120JitKernelSource, Sm120JitKernelSource]:
    """Lower a ``C2_AFFINE_SCAN`` program into a zero-scratch 2-stage chunked prefix scan."""
    eff_plan = plan if plan is not None else prog.selected_plan
    if splits is None:
        if eff_plan is None:
            raise ValueError(f"lower_chunked_c2_affine_scan_to_sm120_cuda({prog.name!r}) requires an explicit splits or solved ParetoTilePlan operand")
        eff_splits = int(eff_plan.split_factor)
    else:
        eff_splits = int(splits)
    if eff_splits < 2:
        raise ValueError(f"splits must be >= 2 for chunked C2 affine scan, got {eff_splits}")
    type_check_program(prog)
    if not classify_monoid_algebra(prog.fold.monoid.resolved_combine_ir).is_affine_scan:
        raise ValueError(f"Expected affine_scan monoid, got {prog.fold.monoid.resolved_combine_ir!r}")
    eff_eps = _collect_effective_epilogues(prog, epilogue_ops)
    base_kname = _sanitize_ident(kernel_name or f"sm120_jit_c2_chunked_{prog.name}_sp{eff_splits}_{'_'.join(op.kind for op in eff_eps) if eff_eps else 'id'}")
    s1, s2 = _emit_c2_affine_scan_family(prog, eff_eps, base_kname, mode="zero_scratch", splits=eff_splits, plan=eff_plan)
    return _with_explicit_sm120_grid(s1, prog, eff_plan), _with_explicit_sm120_grid(s2, prog, eff_plan)


@dataclass
class Sm120CompiledKernel(Sm120CompiledKernelBase[Sm120JitKernelSource]):
    """Loaded SM120 JIT kernel handle bound to a CUDA driver module & function."""


class Sm120JitCache(Sm120NvrtcCacheBase[Sm120JitKernelSource, Sm120CompiledKernel]):
    """SHA-256 content-hashed in-memory and optional disk JIT cache for SM120 kernels."""

    _env_cache_dir_var = "SM120_JIT_CACHE_DIR"
    _program_name = "sm120_jit_kernel.cu"
    _nvcc_prefix = "sm120_jit_"
    _pass_smem_on_load = True
    _compiled_cls = Sm120CompiledKernel

    def compile_program(
        self, prog: TileMonoidProgram, *, plan: ParetoTilePlan | None = None, epilogue_ops: Sequence[Any] = (),
        kernel_name: str | None = None, transfer_node: TileTransferEdge | None = None, weight_codec: CodecExpr | None = None,
        kv_codec: CodecExpr | None = None, skip_fwht: bool = False, device: int = 0, arch: str | None = None,
    ) -> Sm120CompiledKernel:
        """End-to-end ``TileMonoidProgram -> SM120 CUDA -> PTX -> CUfunction``."""
        src = lower_tile_monoid_to_sm120_cuda(
            prog, plan=plan, epilogue_ops=epilogue_ops, kernel_name=kernel_name,
            transfer_node=transfer_node, weight_codec=weight_codec, kv_codec=kv_codec, skip_fwht=skip_fwht,
        )
        return self.get_or_compile(src, device=device, arch=arch)


_GLOBAL_JIT_CACHE: Sm120JitCache | None = None
_GLOBAL_JIT_LOCK = threading.Lock()


def get_default_sm120_jit_cache() -> Sm120JitCache:
    """Return process-wide default ``Sm120JitCache`` instance."""
    global _GLOBAL_JIT_CACHE
    with _GLOBAL_JIT_LOCK:
        if _GLOBAL_JIT_CACHE is None:
            _GLOBAL_JIT_CACHE = Sm120JitCache()
        return _GLOBAL_JIT_CACHE


def emit_sm120_wire_codec_kernels(wire_codec: CodecExpr, *, page_bytes: int = 4096, skip_fwht: bool = False) -> tuple[Sm120JitKernelSource, Sm120JitKernelSource]:
    """Emit SM120 CUDA wire-page pack & unpack kernels purely from ``CodecMicroIR`` + ``codec_page_layout``."""
    from .codec_algebra import codec_expr_tag
    from .codec_micro_ir import codec_page_layout, emit_codec_page_pack_cuda, emit_codec_page_unpack_cuda, lower_codec_expr
    expr = wire_codec
    wname = _sanitize_ident(codec_expr_tag(expr))
    enc_micro = lower_codec_expr(expr, direction=Direction.ENCODE, skip_fwht=skip_fwht, wire_page_mode=True)
    dec_micro = lower_codec_expr(expr, direction=Direction.DECODE, skip_fwht=skip_fwht, wire_page_mode=True)
    playout = codec_page_layout(enc_micro, page_bytes=page_bytes)
    bpp = int(playout.blocks_per_page)
    smap = playout.stream_map()
    enc_aux_specs = [sp for sp in enc_micro.inputs if (not sp.is_scalar) and (sp.name not in smap)]
    dec_aux_specs = [sp for sp in dec_micro.inputs if (not sp.is_scalar) and (sp.name not in smap)]
    enc_aux_params = [(f"const {BUFFER_ABI[sp.dtype].cuda_type}* __restrict__ p_{sp.name}", f"p_{sp.name}", "ptr") for sp in enc_aux_specs]
    dec_aux_params = [(f"const {BUFFER_ABI[sp.dtype].cuda_type}* __restrict__ p_{sp.name}", f"p_{sp.name}", "ptr") for sp in dec_aux_specs]
    enc_aux_sfx = "".join(f", p_{sp.name}" for sp in enc_aux_specs)
    dec_aux_sfx = "".join(f", p_{sp.name}" for sp in dec_aux_specs)

    def _mk(role: str, params: list[tuple[str, str, str]], dev_fn: str, out_n: str, blk_lines: list[str]) -> Sm120JitKernelSource:
        fn = f"sm120_{role}_{wname}"
        body = [
            f"    constexpr int BPP = {bpp}, PAGE_B = {int(page_bytes)};",
            "    const int32_t pg = static_cast<int32_t>(blockIdx.x), warp = static_cast<int32_t>(threadIdx.x) >> 5, lane = static_cast<int32_t>(threadIdx.x) & 31;",
            f"    {'const ' if role == StageRole.WIRE_UNPACK else ''}uint8_t* pg_ptr = PAGES + static_cast<int64_t>(pg) * PAGE_B;",
            "    for (int32_t b = warp; b < BPP; b += 4) {",
            "        const int64_t eb = (static_cast<int64_t>(pg) * BPP + b) * 64, i0 = eb + lane * 2, i1 = i0 + 1;",
            *blk_lines, "    }",
        ]
        return _emit_kernel(
            kernel_name=fn, params=params, body_stmts=body, program_kind=role, monoid_kind=MonoidKind.OVERWRITE, epilogue_ops=(),
            default_block=(128, 1, 1), smem_bytes=0, features=(f"wire_codec:{wname}", "codec_micro_ir"),
            stage_role=role, output_param_names=(out_n,), extra_helpers=(dev_fn,), bf16=True,
            tile_config=(("wire_codec", wname), ("blocks_per_page", bpp), ("page_bytes", int(page_bytes))), launch_bounds=128,
        )

    pk = _mk(
        "wire_pack", [("const uint16_t* __restrict__ X", "X", "ptr"), ("uint8_t* __restrict__ PAGES", "PAGES", "ptr"), ("int32_t total_elems", "total_elems", "i32"), *enc_aux_params],
        emit_codec_page_pack_cuda(expr, f"sm120_wire_pack_{wname}_blk", page_bytes=page_bytes, skip_fwht=skip_fwht), "PAGES",
        ["        float a = (i0 < total_elems) ? bf16_to_f32(X[i0]) : 0.0f, bb = (i1 < total_elems) ? bf16_to_f32(X[i1]) : 0.0f;",
         f"        sm120_wire_pack_{wname}_blk(a, bb, pg_ptr, static_cast<uint32_t>(b), static_cast<uint32_t>(lane){enc_aux_sfx});"],
    )
    up = _mk(
        "wire_unpack", [("const uint8_t* __restrict__ PAGES", "PAGES", "ptr"), ("uint16_t* __restrict__ O", "O", "ptr"), ("int32_t total_elems", "total_elems", "i32"), *dec_aux_params],
        emit_codec_page_unpack_cuda(expr, f"sm120_wire_unpack_{wname}_blk", page_bytes=page_bytes, skip_fwht=skip_fwht), "O",
        ["        float oa = 0.0f, ob = 0.0f;",
         f"        sm120_wire_unpack_{wname}_blk(pg_ptr, static_cast<uint32_t>(b), static_cast<uint32_t>(lane), oa, ob{dec_aux_sfx});",
         "        if (i0 < total_elems) O[i0] = f32_to_bf16_rn(oa); if (i1 < total_elems) O[i1] = f32_to_bf16_rn(ob);"],
    )
    return pk, up


def emit_sm120_monoid_fold_cuda(
    combine_ir: MonoidCombineIR,
    *,
    carrier_vec_len: int = 0,
    mat_k: int = 0,
    two_input: bool = False,
    kernel_name: str | None = None,
) -> Sm120JitKernelSource:
    """Emit an SM120 CUDA multi-partition / multi-rank partial-carrier fold for ANY ``MonoidCombineIR``."""
    import hashlib as _hl

    sig = _hl.sha256(repr(combine_ir).encode("utf-8")).hexdigest()[:8]
    if int(mat_k) >= 2:
        K = int(mat_k)
        V = max(1, int(carrier_vec_len))
        a_sz = K * K
        h_sz = K * V
        row_f32 = a_sz + h_sz
        if two_input:
            kname = _sanitize_ident(kernel_name or f"sm120_monoid_pair_fold_matscan_{sig}_k{K}_v{V}")
            body_m2 = [
                "    const int32_t row = static_cast<int32_t>(blockIdx.x);",
                "    const int32_t lane = static_cast<int32_t>(threadIdx.x);",
                "    if (lane != 0 || row >= rows) return;",
                f"    constexpr int32_t K = {K}, V = {V}, A_SZ = {a_sz}, H_SZ = {h_sz}, ROW_F32 = {row_f32};",
                "    const int64_t r_off = static_cast<int64_t>(row) * ROW_F32;",
                "    const float* lhs = (local_is_left != 0 ? LOCAL : PEER) + r_off;",
                "    const float* rhs = (local_is_left != 0 ? PEER : LOCAL) + r_off;",
                "    const float* la = lhs; const float* lh = lhs + A_SZ;",
                "    const float* ra = rhs; const float* rh = rhs + A_SZ;",
                "    float out_a[A_SZ], out_h[H_SZ];",
                "    for (int32_t i = 0; i < K; ++i) {",
                "        for (int32_t j = 0; j < K; ++j) {",
                "            float s = 0.0f;",
                "            for (int32_t m = 0; m < K; ++m) s = fmaf(ra[i * K + m], la[m * K + j], s);",
                "            out_a[i * K + j] = s;",
                "        }",
                "        for (int32_t j = 0; j < V; ++j) {",
                "            float s = rh[i * V + j];",
                "            for (int32_t m = 0; m < K; ++m) s = fmaf(ra[i * K + m], lh[m * V + j], s);",
                "            out_h[i * V + j] = s;",
                "        }",
                "    }",
                "    for (int32_t i = 0; i < A_SZ; ++i) OUT[r_off + i] = out_a[i];",
                "    for (int32_t i = 0; i < H_SZ; ++i) OUT[r_off + A_SZ + i] = out_h[i];",
            ]
            params_m2 = [
                ("const float* __restrict__ LOCAL", "LOCAL", "ptr"),
                ("const float* __restrict__ PEER", "PEER", "ptr"),
                ("float* __restrict__ OUT", "OUT", "ptr"),
                ("int32_t rows", "rows", "i32"),
                ("int32_t local_is_left", "local_is_left", "i32"),
            ]
            return _emit_kernel(
                kernel_name=kname, params=params_m2, body_stmts=body_m2, program_kind="monoid_combine_pair_fold",
                monoid_kind=MonoidKind.MATRIX_SCAN, epilogue_ops=(), default_block=(32, 1, 1), smem_bytes=0,
                features=("generic_monoid_combine_ir", "two_input_pair_fold", f"mat_k:{K}", f"mat_v:{V}", f"row_f32:{row_f32}"),
                stage_role=StageRole.MONOID_FOLD, output_param_names=("OUT",), bf16=False,
                ptr_bindings=(("LOCAL", "in_edge", "0"), ("PEER", "in_edge", "1"), ("OUT", "out_edge", "0")),
            )
        kname = _sanitize_ident(kernel_name or f"sm120_monoid_fold_matscan_{sig}_k{K}_v{V}")
        body_m = [
            "    const int32_t row = static_cast<int32_t>(blockIdx.x);",
            "    const int32_t lane = static_cast<int32_t>(threadIdx.x);",
            "    if (lane != 0 || row >= rows || n_parts <= 0) return;",
            f"    constexpr int32_t K = {K}, V = {V}, A_SZ = {a_sz}, H_SZ = {h_sz}, ROW_F32 = {row_f32};",
            "    const int64_t row_stride = static_cast<int64_t>(rows) * ROW_F32;",
            "    const int64_t r_off = static_cast<int64_t>(row) * ROW_F32;",
            "    float acc_a[A_SZ], acc_h[H_SZ], tmp_a[A_SZ], tmp_h[H_SZ];",
            "    for (int32_t i = 0; i < A_SZ; ++i) acc_a[i] = PARTIALS[r_off + i];",
            "    for (int32_t i = 0; i < H_SZ; ++i) acc_h[i] = PARTIALS[r_off + A_SZ + i];",
            "    for (int32_t p = 1; p < n_parts; ++p) {",
            "        const int64_t p_off = static_cast<int64_t>(p) * row_stride + r_off;",
            "        const float* ra = PARTIALS + p_off;",
            "        const float* rh = PARTIALS + p_off + A_SZ;",
            "        for (int32_t i = 0; i < K; ++i) {",
            "            for (int32_t j = 0; j < K; ++j) {",
            "                float s = 0.0f;",
            "                for (int32_t m = 0; m < K; ++m) s = fmaf(ra[i * K + m], acc_a[m * K + j], s);",
            "                tmp_a[i * K + j] = s;",
            "            }",
            "            for (int32_t j = 0; j < V; ++j) {",
            "                float s = rh[i * V + j];",
            "                for (int32_t m = 0; m < K; ++m) s = fmaf(ra[i * K + m], acc_h[m * V + j], s);",
            "                tmp_h[i * V + j] = s;",
            "            }",
            "        }",
            "        for (int32_t i = 0; i < A_SZ; ++i) acc_a[i] = tmp_a[i];",
            "        for (int32_t i = 0; i < H_SZ; ++i) acc_h[i] = tmp_h[i];",
            "    }",
            "    for (int32_t i = 0; i < A_SZ; ++i) OUT[r_off + i] = acc_a[i];",
            "    for (int32_t i = 0; i < H_SZ; ++i) OUT[r_off + A_SZ + i] = acc_h[i];",
        ]
        params_m = [
            ("const float* __restrict__ PARTIALS", "PARTIALS", "ptr"),
            ("float* __restrict__ OUT", "OUT", "ptr"),
            ("int32_t rows", "rows", "i32"),
            ("int32_t n_parts", "n_parts", "i32"),
        ]
        return _emit_kernel(
            kernel_name=kname, params=params_m, body_stmts=body_m, program_kind="monoid_combine_fold",
            monoid_kind=MonoidKind.MATRIX_SCAN, epilogue_ops=(), default_block=(32, 1, 1), smem_bytes=0,
            features=("generic_monoid_combine_ir", f"mat_k:{K}", f"mat_v:{V}", f"row_f32:{row_f32}"),
            stage_role=StageRole.MONOID_FOLD, output_param_names=("OUT",), bf16=False,
            ptr_bindings=(("PARTIALS", "in_edge", "0"), ("OUT", "out_edge", "0")),
        )

    sc_names = tuple(combine_ir.scalar_carriers)
    ns = len(sc_names)
    has_vec = bool(combine_ir.has_vector_carrier and combine_ir.vector_update is not None)
    vec_d = max(1, int(carrier_vec_len)) if has_vec else 0
    row_f32 = max(1, ns + vec_d)
    if two_input:
        kname = _sanitize_ident(kernel_name or f"sm120_monoid_pair_fold_{'_'.join(sc_names)}_{sig}_d{vec_d}")
        body2: list[str] = [
            "    const int32_t row = static_cast<int32_t>(blockIdx.x);",
            "    const int32_t lane = static_cast<int32_t>(threadIdx.x);",
            "    if (row >= rows) return;",
            f"    constexpr int32_t ROW_F32 = {row_f32};",
            f"    constexpr int32_t NS = {ns};",
            "    const int64_t r_off = static_cast<int64_t>(row) * ROW_F32;",
            "    const float* lhs = (local_is_left != 0 ? LOCAL : PEER) + r_off;",
            "    const float* rhs = (local_is_left != 0 ? PEER : LOCAL) + r_off;",
            *[f"    const float s_{i} = lhs[{i}];" for i in range(ns)],
            *[f"    const float p_{i} = rhs[{i}];" for i in range(ns)],
        ]
        env_sc2: dict[str, str] = {}
        for ci, cn in enumerate(sc_names):
            env_sc2[f"a_{cn}"] = f"s_{ci}"
            env_sc2[f"b_{cn}"] = f"p_{ci}"
        comb_sc2 = [f"    const float ns_{i} = {_emit_scalar_expr_cuda(ce, env_sc2)};" for i, ce in enumerate(combine_ir.combine_exprs)]
        for ci, cn in enumerate(sc_names):
            env_sc2[f"new_{cn}"] = f"ns_{ci}"
        body2.extend(comb_sc2)
        if has_vec:
            vu2 = combine_ir.vector_update
            assert vu2 is not None
            alpha2 = _emit_scalar_expr_cuda(vu2[0], env_sc2)
            if bool(combine_ir.is_commutative):
                sw2 = {**{f"a_{cn}": f"p_{ci}" for ci, cn in enumerate(sc_names)}, **{f"b_{cn}": f"s_{ci}" for ci, cn in enumerate(sc_names)}, **{f"new_{cn}": f"ns_{ci}" for ci, cn in enumerate(sc_names)}}
                beta2 = _emit_scalar_expr_cuda(vu2[0], sw2)
            else:
                beta2 = _emit_scalar_expr_cuda(vu2[1], env_sc2)
            body2.extend([
                f"    const float alpha = {alpha2};",
                f"    const float beta = {beta2};",
                f"    for (int32_t d = lane; d < {vec_d}; d += 32) {{",
                "        OUT[r_off + NS + d] = alpha * lhs[NS + d] + beta * rhs[NS + d];",
                "    }",
            ])
        body2.extend([
            "    if (lane == 0) {",
            *[f"        OUT[r_off + {i}] = ns_{i};" for i in range(ns)],
            "    }",
        ])
        params2 = [
            ("const float* __restrict__ LOCAL", "LOCAL", "ptr"),
            ("const float* __restrict__ PEER", "PEER", "ptr"),
            ("float* __restrict__ OUT", "OUT", "ptr"),
            ("int32_t rows", "rows", "i32"),
            ("int32_t local_is_left", "local_is_left", "i32"),
        ]
        return _emit_kernel(
            kernel_name=kname, params=params2, body_stmts=body2, program_kind="monoid_combine_pair_fold",
            monoid_kind=MonoidKind.CUSTOM, epilogue_ops=(), default_block=(32, 1, 1), smem_bytes=0,
            features=("generic_monoid_combine_ir", "two_input_pair_fold", f"row_f32:{row_f32}"), stage_role=StageRole.MONOID_FOLD,
            output_param_names=("OUT",), bf16=False,
            ptr_bindings=(("LOCAL", "in_edge", "0"), ("PEER", "in_edge", "1"), ("OUT", "out_edge", "0")),
        )

    kname = _sanitize_ident(kernel_name or f"sm120_monoid_fold_{'_'.join(sc_names)}_{sig}_d{vec_d}")
    body: list[str] = [
        "    const int32_t row = static_cast<int32_t>(blockIdx.x);",
        "    const int32_t lane = static_cast<int32_t>(threadIdx.x);",
        "    if (row >= rows || n_parts <= 0) return;",
        f"    constexpr int32_t ROW_F32 = {row_f32};",
        f"    constexpr int32_t NS = {ns};",
        "    const int64_t row_stride = static_cast<int64_t>(rows) * ROW_F32;",
        "    const int64_t r_off = static_cast<int64_t>(row) * ROW_F32;",
        *[f"    float s_{i} = PARTIALS[r_off + {i}];" for i in range(ns)],
    ]
    env_sc: dict[str, str] = {}
    for ci, cn in enumerate(sc_names):
        env_sc[f"a_{cn}"] = f"s_{ci}"
        env_sc[f"b_{cn}"] = f"p_{ci}"
    comb_sc = [f"        const float ns_{i} = {_emit_scalar_expr_cuda(ce, env_sc)};" for i, ce in enumerate(combine_ir.combine_exprs)]
    for ci, cn in enumerate(sc_names):
        env_sc[f"new_{cn}"] = f"ns_{ci}"
    if has_vec:
        vu = combine_ir.vector_update
        assert vu is not None
        vec_env_sc: dict[str, str] = {}
        for ci, cn in enumerate(sc_names):
            vec_env_sc[f"a_{cn}"] = f"vs_{ci}"
            vec_env_sc[f"b_{cn}"] = f"p_{ci}"
        vec_comb_sc = [f"            const float ns_{i} = {_emit_scalar_expr_cuda(ce, vec_env_sc)};" for i, ce in enumerate(combine_ir.combine_exprs)]
        for ci, cn in enumerate(sc_names):
            vec_env_sc[f"new_{cn}"] = f"ns_{ci}"
        alpha_c = _emit_scalar_expr_cuda(vu[0], vec_env_sc)
        if bool(combine_ir.is_commutative):
            swapped_env: dict[str, str] = {}
            for ci, cn in enumerate(sc_names):
                swapped_env[f"a_{cn}"] = f"p_{ci}"
                swapped_env[f"b_{cn}"] = f"vs_{ci}"
                swapped_env[f"new_{cn}"] = f"ns_{ci}"
            beta_c = _emit_scalar_expr_cuda(vu[0], swapped_env)
        else:
            beta_c = _emit_scalar_expr_cuda(vu[1], vec_env_sc)
        body.extend([
            f"    for (int32_t d = lane; d < {vec_d}; d += 32) {{",
            *[f"        float vs_{i} = s_{i};" for i in range(ns)],
            "        float acc_v = PARTIALS[r_off + NS + d];",
            "        for (int32_t p = 1; p < n_parts; ++p) {",
            "            const int64_t p_off = static_cast<int64_t>(p) * row_stride + r_off;",
            *[f"            const float p_{i} = PARTIALS[p_off + {i}];" for i in range(ns)],
            *vec_comb_sc,
            f"            const float alpha = {alpha_c};",
            f"            const float beta = {beta_c};",
            "            const float pv = PARTIALS[p_off + NS + d];",
            "            acc_v = alpha * acc_v + beta * pv;",
            *[f"            vs_{i} = ns_{i};" for i in range(ns)],
            "        }",
            "        OUT[r_off + NS + d] = acc_v;",
            "        if (d == 0) {",
            *[f"            OUT[r_off + {i}] = vs_{i};" for i in range(ns)],
            "        }",
            "    }",
        ])
    else:
        body.extend([
            "    if (lane == 0) {",
            "        for (int32_t p = 1; p < n_parts; ++p) {",
            "            const int64_t p_off = static_cast<int64_t>(p) * row_stride + r_off;",
            *[f"            const float p_{i} = PARTIALS[p_off + {i}];" for i in range(ns)],
            *comb_sc,
            *[f"            s_{i} = ns_{i};" for i in range(ns)],
            "        }",
            *[f"        OUT[r_off + {i}] = s_{i};" for i in range(ns)],
            "    }",
        ])
    params = [
        ("const float* __restrict__ PARTIALS", "PARTIALS", "ptr"),
        ("float* __restrict__ OUT", "OUT", "ptr"),
        ("int32_t rows", "rows", "i32"),
        ("int32_t n_parts", "n_parts", "i32"),
    ]
    return _emit_kernel(
        kernel_name=kname, params=params, body_stmts=body, program_kind="monoid_combine_fold",
        monoid_kind=MonoidKind.CUSTOM, epilogue_ops=(), default_block=(32, 1, 1), smem_bytes=0,
        features=("generic_monoid_combine_ir", f"row_f32:{row_f32}"), stage_role=StageRole.MONOID_FOLD,
        output_param_names=("OUT",), bf16=False,
    )


__all__ = [
    "EpilogueOp", "Sm120CompiledKernel", "Sm120JitCache", "Sm120JitKernelSource",
    "emit_sm120_monoid_fold_cuda", "emit_sm120_wire_codec_kernels", "get_default_sm120_jit_cache",
    "lower_chunked_c2_affine_scan_to_sm120_cuda", "lower_tile_monoid_to_sm120_cuda", "normalize_epilogue_ops",
]
