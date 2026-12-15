# SPDX-License-Identifier: Apache-2.0
"""Compositional TileMonoidIR -> SM120 Single-Kernel JIT Codegen & NVRTC Cache."""

from __future__ import annotations

from .node_annotations import ADPhase

from .operation_types import IndirectDirection

from .operation_types import ActivationKind, BindingRole, IndexMapKind, PointwiseKind, ScalarBinaryOp, ScalarCmpOp, ScalarUnaryOp, StageRole

from .codec_types import BUFFER_ABI, BufferDtype, ScaleGranularity, Direction, ExecCodomain, StreamRole

import hashlib
import inspect
import math
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal, assert_never

from .abi_schema import TAIL_SCALE_ALIGN_BYTES, emit_tail_scale_offset_c_expr, tail_scale_offset_bytes
from .algebra import (
    ALG_C0_COMM, ALG_C1_LIFTED, ALG_C2_INTERVAL, GUMBEL_MAX_COMBINE_IR, ONLINE_LSE_COMBINE_IR,
    ONLINE_SOFTMAX_COMBINE_IR, WELFORD_COMBINE_IR,
    ContractOp, FrameCastOp, IndexMapOp, MonoidCombineIR, PointwiseOp, RowFoldOp,
    ScalarBinary, ScalarConst, ScalarExpr, ScalarSelect, ScalarUnary, ScalarVar, ScanOp,
    Stream2COp, TransferOp,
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

    x_atom = c_node.lhs.primary_atom if c_node is not None else (prog.inputs[0].primary_atom if prog.inputs else TensorAtom.BF16)
    w_atom = c_node.rhs.primary_atom if c_node is not None else (prog.inputs[1].primary_atom if len(prog.inputs) > 1 else TensorAtom.BF16)
    o_atom = prog.epilogue.out_type.primary_atom if prog.epilogue.out_type is not None else (TensorAtom.FP32 if is_bwd else TensorAtom.BF16)
    if x_atom not in (TensorAtom.BF16, TensorAtom.FP32):
        raise NotImplementedError(f"TODO: SM 120 grouped_moe unsupported activation atom {x_atom!r} (expected BF16/FP32)")
    if o_atom not in (TensorAtom.BF16, TensorAtom.FP32):
        raise NotImplementedError(f"TODO: SM 120 grouped_moe unsupported output atom {o_atom!r} (expected BF16/FP32)")
    if weight_micro is None and w_atom not in (TensorAtom.BF16, TensorAtom.FP32):
        raise NotImplementedError(f"TODO: SM 120 grouped_moe dense weight unsupported atom {w_atom!r} (expected BF16/FP32)")
    x_bf16 = _atom_is_bf16(x_atom)
    w_bf16 = _atom_is_bf16(w_atom)
    o_bf16 = _atom_is_bf16(o_atom)
    fp_contract = c_node.fp_contract if c_node is not None else FpContract.FMA_FUSED
    ep_stmts, ep_params, ep_feats = _emit_scalar_epilogue_stmts("val", ep_ops, col_expr="col", out_idx_expr="out_idx", res_is_bf16=o_bf16, indent="        ")
    x_ty, w_ty, o_ty = _c_elem_type(x_bf16), _c_elem_type(w_bf16), _c_elem_type(o_bf16)
    extra_h: list[str] = []
    feats = ["indirect:grouped_moe", f"direction:{'backward' if is_bwd else 'forward'}", f"act:{activation.value or 'none'}", f"fp:{fp_contract.value}"]
    w_rows_e = "(static_cast<int64_t>(N_out) * 2LL)" if is_gated else "static_cast<int64_t>(N_out)"

    if weight_micro is not None:
        codec_fn = f"{kernel_name}_decode_w"
        extra_h.append(emit_codec_cuda(weight_micro, codec_fn, codomain=ExecCodomain.F32))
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


_SM120_SWAR_I8_HELPERS = r"""
static __device__ __forceinline__ int32_t sm120_swar_dp4a_s8(uint32_t a, uint32_t b, int32_t c) {
    int32_t d;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

static __device__ __forceinline__ uint32_t sm120_swar_load_u32(const int8_t* p, int32_t rem) {
    if (rem >= 4 && ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u)) {
        return *reinterpret_cast<const uint32_t*>(p);
    }
    uint32_t w = 0u;
    if (rem > 0) w |= static_cast<uint32_t>(static_cast<uint8_t>(p[0]));
    if (rem > 1) w |= static_cast<uint32_t>(static_cast<uint8_t>(p[1])) << 8;
    if (rem > 2) w |= static_cast<uint32_t>(static_cast<uint8_t>(p[2])) << 16;
    if (rem > 3) w |= static_cast<uint32_t>(static_cast<uint8_t>(p[3])) << 24;
    return w;
}

static __device__ __forceinline__ void sm120_swar_store_u32(int8_t* p, uint32_t w, int32_t rem) {
    if (rem >= 4 && ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u)) {
        *reinterpret_cast<uint32_t*>(p) = w;
        return;
    }
    if (rem > 0) p[0] = static_cast<int8_t>(w & 0xFFu);
    if (rem > 1) p[1] = static_cast<int8_t>((w >> 8) & 0xFFu);
    if (rem > 2) p[2] = static_cast<int8_t>((w >> 16) & 0xFFu);
    if (rem > 3) p[3] = static_cast<int8_t>((w >> 24) & 0xFFu);
}

static __device__ __forceinline__ bool sm120_swar_f32_decompose_q15(float s, uint32_t& m_q15, int32_t& exp_p2) {
    const uint32_t u = __float_as_uint(s) & 0x7FFFFFFFu;
    const uint32_t e_raw = (u >> 23) & 0xFFu;
    if (e_raw == 0u) {
        m_q15 = 0u;
        exp_p2 = -126;
        return false;
    }
    m_q15 = 0x8000u | ((u >> 8) & 0x7FFFu);
    exp_p2 = static_cast<int32_t>(e_raw) - 127;
    return true;
}

static __device__ __forceinline__ float sm120_swar_u32_exp_to_f32(uint32_t v, int32_t exp_p2) {
    if (v == 0u) return 0.0f;
    const int32_t lz = __clz(v);
    const int32_t ieee_e = exp_p2 + (31 - lz) + 127;
    if (ieee_e <= 0) return 0.0f;
    if (ieee_e >= 255) return __uint_as_float(0x7F7FFFFFu);
    const uint32_t sh = (lz <= 8) ? (v >> (8 - lz)) : (v << (lz - 8));
    return __uint_as_float((static_cast<uint32_t>(ieee_e) << 23) | (sh & 0x7FFFFFu));
}

static __device__ __forceinline__ float sm120_swar_i32_exp_to_f32(int32_t v, int32_t exp_p2) {
    if (v == 0) return 0.0f;
    const uint32_t sign = (v < 0) ? 0x80000000u : 0u;
    const uint32_t mag = (v < 0) ? (0u - static_cast<uint32_t>(v)) : static_cast<uint32_t>(v);
    return __uint_as_float(sign | __float_as_uint(sm120_swar_u32_exp_to_f32(mag, exp_p2)));
}

static __device__ __forceinline__ void sm120_swar_mul_q15(
    uint32_t ma, int32_t ea, uint32_t mb, int32_t eb, uint32_t& mo, int32_t& eo
) {
    if (ma == 0u || mb == 0u) {
        mo = 0u;
        eo = -126;
        return;
    }
    uint32_t p = static_cast<uint32_t>((static_cast<uint64_t>(ma) * static_cast<uint64_t>(mb)) >> 15);
    int32_t e = ea + eb;
    if (p >= 0x10000u) {
        p >>= 1;
        e += 1;
    }
    mo = p;
    eo = e;
}

static __device__ __forceinline__ void sm120_swar_rsqrt_u64(
    uint64_t x, int32_t x_exp, uint32_t& out_m_q15, int32_t& out_exp
) {
    static constexpr uint16_t RSQRT_LUT[48] = {
        32268, 31332, 30474, 29682, 28949, 28268, 27632, 27038,
        26481, 25956, 25462, 24994, 24552, 24132, 23733, 23354,
        22992, 22646, 22315, 21999, 21695, 21404, 21124, 20855,
        20596, 20346, 20106, 19873, 19649, 19431, 19221, 19018,
        18821, 18630, 18444, 18264, 18090, 17920, 17755, 17594,
        17438, 17285, 17137, 16992, 16851, 16714, 16579, 16448
    };
    if (x == 0ull) {
        out_m_q15 = 0x8000u;
        out_exp = 0;
        return;
    }
    const int32_t msb = 63 - __clzll(static_cast<long long>(x));
    const int32_t total_msb = msb + x_exp;
    const int32_t k_even = total_msb & ~1;
    const int32_t rem = total_msb - k_even;
    const int32_t sh = msb - (14 + rem);
    const uint32_t m_q14 = (sh >= 0) ? static_cast<uint32_t>(x >> sh) : static_cast<uint32_t>(x << (-sh));
    uint32_t idx = (m_q14 >> 10);
    idx = (idx < 16u) ? 0u : ((idx > 63u) ? 47u : (idx - 16u));
    uint32_t y = static_cast<uint32_t>(RSQRT_LUT[idx]);
    const uint64_t y2 = static_cast<uint64_t>(y) * static_cast<uint64_t>(y);
    const uint64_t my2_q15 = (static_cast<uint64_t>(m_q14) * (y2 >> 15)) >> 14;
    const int64_t three_minus = (3LL << 15) - static_cast<int64_t>(my2_q15);
    y = (three_minus > 0LL) ? static_cast<uint32_t>((static_cast<uint64_t>(y) * static_cast<uint64_t>(three_minus)) >> 16) : y;
    int32_t e_out = -(k_even >> 1);
    while (y < 0x8000u && y != 0u) {
        y <<= 1;
        e_out -= 1;
    }
    while (y >= 0x10000u) {
        y >>= 1;
        e_out += 1;
    }
    out_m_q15 = y;
    out_exp = e_out;
}

static __device__ __forceinline__ void sm120_swar_recip_u64(
    uint64_t x, int32_t x_exp, uint32_t& out_m_q15, int32_t& out_exp
) {
    static constexpr uint16_t RECIP_LUT[32] = {
        32264, 31301, 30394, 29537, 28728, 27962, 27236, 26546,
        25891, 25267, 24672, 24105, 23564, 23046, 22550, 22075,
        21620, 21183, 20764, 20361, 19973, 19600, 19240, 18893,
        18559, 18236, 17924, 17623, 17332, 17050, 16777, 16513
    };
    if (x == 0ull) {
        out_m_q15 = 0u;
        out_exp = -126;
        return;
    }
    const int32_t msb = 63 - __clzll(static_cast<long long>(x));
    const int32_t sh = msb - 15;
    const uint32_t m_q15 = (sh >= 0) ? static_cast<uint32_t>(x >> sh) : static_cast<uint32_t>(x << (-sh));
    uint32_t idx = (m_q15 >> 10);
    idx = (idx < 32u) ? 0u : ((idx > 63u) ? 31u : (idx - 32u));
    uint32_t y = static_cast<uint32_t>(RECIP_LUT[idx]);
    const uint32_t my_q15 = static_cast<uint32_t>((static_cast<uint64_t>(m_q15) * static_cast<uint64_t>(y)) >> 15);
    const uint32_t two_minus = ((2u << 15) > my_q15) ? ((2u << 15) - my_q15) : 1u;
    y = static_cast<uint32_t>((static_cast<uint64_t>(y) * static_cast<uint64_t>(two_minus)) >> 15);
    int32_t e_out = -(msb + x_exp);
    while (y < 0x8000u && y != 0u) {
        y <<= 1;
        e_out -= 1;
    }
    while (y >= 0x10000u) {
        y >>= 1;
        e_out += 1;
    }
    out_m_q15 = y;
    out_exp = e_out;
}

static __device__ __forceinline__ int32_t sm120_swar_ln_u64_q44(uint64_t x, int32_t x_exp) {
    static constexpr uint8_t LN_LUT_Q44[16] = {0, 1, 2, 3, 4, 5, 5, 6, 7, 7, 8, 9, 9, 10, 10, 11};
    if (x == 0ull) return -4096;
    const int32_t msb = 63 - __clzll(static_cast<long long>(x));
    const int32_t e_tot = msb + x_exp;
    const int32_t sh = msb - 4;
    const uint32_t f4 = ((sh >= 0) ? static_cast<uint32_t>(x >> sh) : static_cast<uint32_t>(x << (-sh))) & 0xFu;
    const int32_t ln2_part = (e_tot * 2839 + ((e_tot >= 0) ? 128 : -128)) >> 8;
    return ln2_part + static_cast<int32_t>(LN_LUT_Q44[f4]);
}

static __device__ __forceinline__ uint32_t sm120_swar_hash32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7FEB352Du;
    x ^= x >> 15;
    x *= 0x846CA68Bu;
    x ^= x >> 16;
    return x;
}

static __device__ __forceinline__ uint32_t sm120_swar_prmt32_u8x4(
    uint32_t idx4,
    uint32_t t0l, uint32_t t0h, uint32_t t1l, uint32_t t1h,
    uint32_t t2l, uint32_t t2h, uint32_t t3l, uint32_t t3h
) {
    const uint32_t sel = (idx4 & 7u)
        | (((idx4 >> 8) & 7u) << 4)
        | (((idx4 >> 16) & 7u) << 8)
        | (((idx4 >> 24) & 7u) << 12);
    const uint32_t v0 = __byte_perm(t0l, t0h, sel);
    const uint32_t v1 = __byte_perm(t1l, t1h, sel);
    const uint32_t v2 = __byte_perm(t2l, t2h, sel);
    const uint32_t v3 = __byte_perm(t3l, t3h, sel);
    const uint32_t b3 = (idx4 & 0x08080808u) << 4;
    const uint32_t m3 = (b3 - (b3 >> 7)) | b3;
    const uint32_t b4 = (idx4 & 0x10101010u) << 3;
    const uint32_t m4 = (b4 - (b4 >> 7)) | b4;
    const uint32_t v01 = (v0 & ~m3) | (v1 & m3);
    const uint32_t v23 = (v2 & ~m3) | (v3 & m3);
    return (v01 & ~m4) | (v23 & m4);
}

static __device__ __forceinline__ void sm120_swar_abs_relu_i8x4(uint32_t x4, uint32_t& relu_q4, uint32_t& abs_q4) {
    const uint32_t s = x4 & 0x80808080u;
    const uint32_t neg_mask = (s - (s >> 7)) | s;
    relu_q4 = x4 & ~neg_mask;
    abs_q4 = (x4 ^ neg_mask) + (s >> 7);
}

static __device__ __forceinline__ uint32_t sm120_swar_silu_i8x4(
    uint32_t x4, uint32_t sx_m15, int32_t sx_e, uint32_t inv_sx_m15, int32_t inv_sx_e
) {
    uint32_t relu_q4, abs_q4;
    sm120_swar_abs_relu_i8x4(x4, relu_q4, abs_q4);
    const int32_t sh_u = 11 - sx_e;
    const int32_t sh_inv = 24 - inv_sx_e;
    uint32_t idx_lo4 = 0u, idx_hi4 = 0u, frac4 = 0u, zero_mask = 0u, oob_mask = 0u;
    #pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t aq = (abs_q4 >> (l * 8)) & 0xFFu;
        uint32_t u_q4 = 0u;
        if (sh_u <= 0) {
            u_q4 = (aq == 0u) ? 0u : 128u;
        } else if (sh_u < 31) {
            u_q4 = static_cast<uint32_t>((static_cast<uint64_t>(aq) * static_cast<uint64_t>(sx_m15) + (1ull << (sh_u - 1))) >> sh_u);
        }
        if (u_q4 == 0u) zero_mask |= (0xFFu << (l * 8));
        const uint32_t idx = u_q4 >> 2;
        if (idx >= 32u) oob_mask |= (0xFFu << (l * 8));
        const uint32_t ilo = (idx < 31u) ? idx : 31u;
        const uint32_t ihi = (idx < 31u) ? (idx + 1u) : 31u;
        idx_lo4 |= (ilo << (l * 8));
        idx_hi4 |= (ihi << (l * 8));
        frac4 |= ((u_q4 & 3u) << (l * 8));
    }
    const uint32_t glo4 = sm120_swar_prmt32_u8x4(
        idx_lo4, 0x7B613800u, 0x858C8F8Au, 0x55616E7Au, 0x2C353E49u,
        0x15191F25u, 0x090B0E11u, 0x04050608u, 0x02020303u
    );
    const uint32_t ghi4 = sm120_swar_prmt32_u8x4(
        idx_hi4, 0x7B613800u, 0x858C8F8Au, 0x55616E7Au, 0x2C353E49u,
        0x15191F25u, 0x090B0E11u, 0x04050608u, 0x02020303u
    );
    uint32_t g_q4 = 0u;
    #pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t shl = static_cast<uint32_t>(l * 8);
        const uint32_t aq = (abs_q4 >> shl) & 0xFFu;
        const uint32_t half_aq = (aq + 1u) >> 1;
        uint32_t gq = 0u;
        if ((zero_mask >> shl) & 1u) {
            gq = half_aq;
        } else if (!((oob_mask >> shl) & 1u)) {
            const uint32_t glo = (glo4 >> shl) & 0xFFu;
            const uint32_t ghi = (ghi4 >> shl) & 0xFFu;
            const uint32_t fr = (frac4 >> shl) & 3u;
            const uint32_t g_q9 = (glo * (4u - fr) + ghi * fr + 2u) >> 2;
            if (sh_inv <= 0) {
                gq = half_aq;
            } else if (sh_inv < 40) {
                const uint64_t num = static_cast<uint64_t>(g_q9) * static_cast<uint64_t>(inv_sx_m15) + (1ull << (sh_inv - 1));
                const uint64_t qv = num >> sh_inv;
                gq = (qv > static_cast<uint64_t>(half_aq)) ? half_aq : static_cast<uint32_t>(qv);
            }
        }
        g_q4 |= ((gq & 0x7Fu) << shl);
    }
    return ((relu_q4 ^ 0x80808080u) - g_q4) ^ 0x80808080u;
}

static __device__ __forceinline__ uint32_t sm120_swar_e5m2_from_q52_4x(uint32_t u4) {
    return 0x3C3C3C3Cu - u4;
}

static __device__ __forceinline__ uint32_t sm120_swar_e5m2_to_q16(uint32_t b) {
    const uint32_t exp5 = (b >> 2) & 0x1Fu;
    const uint32_t mant2 = b & 3u;
    return (exp5 == 0u) ? mant2 : ((4u | mant2) << (exp5 - 1u));
}

static __device__ __forceinline__ uint32_t sm120_swar_gumbel_q44_4x(uint32_t u4) {
    const uint32_t idx4 = (u4 >> 3) & 0x1F1F1F1Fu;
    const uint32_t gc = sm120_swar_prmt32_u8x4(
        idx4, 0xF3F1EEE9u, 0xFAF9F7F5u, 0x00FEFDFBu, 0x05040201u,
        0x0B0A0807u, 0x13110F0Du, 0x1E1B1815u, 0x42312822u
    );
    const uint32_t sel_t = (u4 & 7u)
        | (((u4 >> 8) & 7u) << 4)
        | (((u4 >> 16) & 7u) << 8)
        | (((u4 >> 24) & 7u) << 12);
    const uint32_t gt = __byte_perm(0x413D3B38u, 0x64524A45u, sel_t);
    const uint32_t t_hi = ((idx4 + 0x01010101u) & 0x20202020u) << 2;
    const uint32_t m_tail = (t_hi - (t_hi >> 7)) | t_hi;
    return (gc & ~m_tail) | (gt & m_tail);
}

static __device__ __forceinline__ uint32_t sm120_swar_min_shift_for_i8(uint32_t max_abs) {
    if (max_abs <= 127u) return 0u;
    uint32_t q = (max_abs - 1u) / 127u;
    uint32_t sh = 32u - static_cast<uint32_t>(__clz(q));
    if (sh < 24u && max_abs > (127u << sh)) sh += 1u;
    return sh;
}

static __device__ __forceinline__ uint32_t sm120_swar_sr_quant_i8x4(
    int32_t v0, int32_t v1, int32_t v2, int32_t v3, uint32_t sh, uint32_t h0, uint32_t h1
) {
    const int32_t vs[4] = {v0, v1, v2, v3};
    const uint32_t rs[4] = {h0 & 0xFFFFu, h0 >> 16, h1 & 0xFFFFu, h1 >> 16};
    const uint32_t mask = (sh == 0u) ? 0u : ((sh >= 16u) ? 0xFFFFu : ((1u << sh) - 1u));
    uint32_t out = 0u;
    #pragma unroll
    for (int l = 0; l < 4; ++l) {
        const int32_t v = vs[l];
        const uint32_t mag = (v < 0) ? (0u - static_cast<uint32_t>(v)) : static_cast<uint32_t>(v);
        uint32_t qm = (sh == 0u) ? mag : ((mag + (rs[l] & mask)) >> sh);
        if (qm > 127u) qm = 127u;
        const int32_t qi = (v < 0) ? -static_cast<int32_t>(qm) : static_cast<int32_t>(qm);
        out |= (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi))) << (l * 8));
    }
    return out;
}

static __device__ __forceinline__ uint32_t sm120_swar_warp_max_u32(uint32_t v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint32_t o = __shfl_xor_sync(0xFFFFFFFFu, v, off);
        if (o > v) v = o;
    }
    return v;
}

static __device__ __forceinline__ int32_t sm120_swar_warp_max_i32(int32_t v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const int32_t o = __shfl_xor_sync(0xFFFFFFFFu, v, off);
        if (o > v) v = o;
    }
    return v;
}

static __device__ __forceinline__ int32_t sm120_swar_warp_sum_i32(int32_t v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

static __device__ __forceinline__ uint64_t sm120_swar_warp_sum_u64(uint64_t v) {
    unsigned long long acc = static_cast<unsigned long long>(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    }
    return static_cast<uint64_t>(acc);
}

static __device__ __forceinline__ uint16_t sm120_swar_add_bf16_bits(uint16_t a, uint16_t b) {
    const float fa = __uint_as_float(static_cast<uint32_t>(a) << 16);
    const float fb = __uint_as_float(static_cast<uint32_t>(b) << 16);
    const uint32_t bits = __float_as_uint(fa + fb);
    return static_cast<uint16_t>((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
}

static __device__ __forceinline__ bool sm120_swar_u32_decompose_q15(uint32_t v, uint32_t& m_q15, int32_t& exp_p2) {
    if (v == 0u) {
        m_q15 = 0u;
        exp_p2 = -126;
        return false;
    }
    const int32_t msb = 31 - __clz(v);
    m_q15 = (msb >= 15) ? (v >> (msb - 15)) : (v << (15 - msb));
    exp_p2 = msb;
    return true;
}

static __device__ __forceinline__ bool sm120_swar_f32_decompose_q15_signed(
    float s, uint32_t& m_q15, int32_t& exp_p2, int32_t& sign
) {
    const uint32_t raw = __float_as_uint(s);
    sign = ((raw & 0x80000000u) != 0u) ? -1 : 1;
    const uint32_t u = raw & 0x7FFFFFFFu;
    const uint32_t e_raw = (u >> 23) & 0xFFu;
    if (e_raw == 0u) {
        m_q15 = 0u;
        exp_p2 = -126;
        return false;
    }
    m_q15 = 0x8000u | ((u >> 8) & 0x7FFFu);
    exp_p2 = static_cast<int32_t>(e_raw) - 127;
    return true;
}

static __device__ __forceinline__ int8_t sm120_swar_f32_to_i8_sr(float qf, uint32_t rand16) {
    const uint32_t u = __float_as_uint(qf);
    const bool neg = (u >> 31) != 0u;
    const uint32_t e_raw = (u >> 23) & 0xFFu;
    if (e_raw < 111u) return static_cast<int8_t>(0);
    if (e_raw >= 134u) return static_cast<int8_t>(neg ? -127 : 127);
    const uint32_t m24 = 0x800000u | (u & 0x7FFFFFu);
    const uint32_t mag_q16 = m24 >> (134u - e_raw);
    uint32_t qm = (mag_q16 + (rand16 & 0xFFFFu)) >> 16;
    if (qm > 127u) qm = 127u;
    return static_cast<int8_t>(neg ? -static_cast<int32_t>(qm) : static_cast<int32_t>(qm));
}

static __device__ __forceinline__ uint16_t sm120_swar_i32_exp_to_bf16(int32_t v, int32_t exp_p2) {
    if (v == 0) return static_cast<uint16_t>(0u);
    const uint32_t sign = (v < 0) ? 0x8000u : 0u;
    const uint32_t mag = (v < 0) ? (0u - static_cast<uint32_t>(v)) : static_cast<uint32_t>(v);
    const int32_t lz = __clz(mag);
    const uint32_t norm = mag << lz;
    const uint32_t top8 = norm >> 24;
    const uint32_t rem = norm & 0xFFFFFFu;
    const uint32_t lsb = top8 & 1u;
    uint32_t rounded = top8 + ((rem > 0x800000u || (rem == 0x800000u && lsb != 0u)) ? 1u : 0u);
    int32_t ieee_e = exp_p2 + (31 - lz) + 127;
    if (rounded >= 0x100u) {
        rounded >>= 1;
        ieee_e += 1;
    }
    if (ieee_e <= 0) return static_cast<uint16_t>(sign);
    if (ieee_e >= 255) return static_cast<uint16_t>(sign | 0x7F7Fu);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(ieee_e) << 7) | (rounded & 0x7Fu));
}

static __device__ __forceinline__ uint32_t sm120_swar_sr_quant_full_i8x4(
    int32_t v0, int32_t v1, int32_t v2, int32_t v3,
    uint32_t q_mul, int32_t q_sh, uint32_t h0, uint32_t h1
) {
    const int32_t vs[4] = {v0, v1, v2, v3};
    const uint32_t rs[4] = {h0 & 0xFFFFu, h0 >> 16, h1 & 0xFFFFu, h1 >> 16};
    uint32_t out = 0u;
    #pragma unroll
    for (int l = 0; l < 4; ++l) {
        const int32_t v = vs[l];
        const uint32_t mag = (v < 0) ? (0u - static_cast<uint32_t>(v)) : static_cast<uint32_t>(v);
        uint32_t qm = 0u;
        if (q_sh <= 0) {
            qm = (mag > 0u) ? 127u : 0u;
        } else if (q_sh < 48) {
            const uint64_t prod = static_cast<uint64_t>(mag) * static_cast<uint64_t>(q_mul);
            const uint64_t dith = (q_sh >= 16)
                ? (static_cast<uint64_t>(rs[l]) << (q_sh - 16))
                : (static_cast<uint64_t>(rs[l]) & ((1ull << q_sh) - 1ull));
            const uint64_t qv = (prod + dith) >> q_sh;
            qm = (qv > 127ull) ? 127u : static_cast<uint32_t>(qv);
        }
        const int32_t qi = (v < 0) ? -static_cast<int32_t>(qm) : static_cast<int32_t>(qm);
        out |= (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi))) << (l * 8));
    }
    return out;
}

static __device__ __forceinline__ void sm120_swar_silu_q4_i8x4(
    uint32_t x4, uint32_t sx_m15, int32_t sx_e, uint32_t inv_sx_m15, int32_t inv_sx_e, int32_t out_q4[4]
) {
    uint32_t relu_q4, abs_q4;
    sm120_swar_abs_relu_i8x4(x4, relu_q4, abs_q4);
    const int32_t sh_u = 11 - sx_e;
    const int32_t sh_inv = 20 - inv_sx_e;
    uint32_t idx_lo4 = 0u, idx_hi4 = 0u, frac4 = 0u, zero_mask = 0u, oob_mask = 0u;
    #pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t aq = (abs_q4 >> (l * 8)) & 0xFFu;
        uint32_t u_q4 = 0u;
        if (sh_u <= 0) {
            u_q4 = (aq == 0u) ? 0u : 128u;
        } else if (sh_u < 31) {
            u_q4 = static_cast<uint32_t>((static_cast<uint64_t>(aq) * static_cast<uint64_t>(sx_m15) + (1ull << (sh_u - 1))) >> sh_u);
        }
        if (u_q4 == 0u) zero_mask |= (0xFFu << (l * 8));
        const uint32_t idx = u_q4 >> 2;
        if (idx >= 32u) oob_mask |= (0xFFu << (l * 8));
        const uint32_t ilo = (idx < 31u) ? idx : 31u;
        const uint32_t ihi = (idx < 31u) ? (idx + 1u) : 31u;
        idx_lo4 |= (ilo << (l * 8));
        idx_hi4 |= (ihi << (l * 8));
        frac4 |= ((u_q4 & 3u) << (l * 8));
    }
    const uint32_t glo4 = sm120_swar_prmt32_u8x4(
        idx_lo4, 0x7B613800u, 0x858C8F8Au, 0x55616E7Au, 0x2C353E49u,
        0x15191F25u, 0x090B0E11u, 0x04050608u, 0x02020303u
    );
    const uint32_t ghi4 = sm120_swar_prmt32_u8x4(
        idx_hi4, 0x7B613800u, 0x858C8F8Au, 0x55616E7Au, 0x2C353E49u,
        0x15191F25u, 0x090B0E11u, 0x04050608u, 0x02020303u
    );
    #pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t shl = static_cast<uint32_t>(l * 8);
        const uint32_t aq = (abs_q4 >> shl) & 0xFFu;
        const uint32_t rq = (relu_q4 >> shl) & 0xFFu;
        const uint32_t half_aq_q4 = aq << 3;
        uint32_t gq_q4 = 0u;
        if ((zero_mask >> shl) & 1u) {
            gq_q4 = half_aq_q4;
        } else if (!((oob_mask >> shl) & 1u)) {
            const uint32_t glo = (glo4 >> shl) & 0xFFu;
            const uint32_t ghi = (ghi4 >> shl) & 0xFFu;
            const uint32_t fr = (frac4 >> shl) & 3u;
            const uint32_t g_q9 = (glo * (4u - fr) + ghi * fr + 2u) >> 2;
            if (sh_inv <= 0) {
                gq_q4 = half_aq_q4;
            } else if (sh_inv < 40) {
                const uint64_t num = static_cast<uint64_t>(g_q9) * static_cast<uint64_t>(inv_sx_m15) + (1ull << (sh_inv - 1));
                const uint64_t qv = num >> sh_inv;
                gq_q4 = (qv > static_cast<uint64_t>(half_aq_q4)) ? half_aq_q4 : static_cast<uint32_t>(qv);
            }
        }
        out_q4[l] = (static_cast<int32_t>(rq) << 4) - static_cast<int32_t>(gq_q4);
    }
}

static __device__ __forceinline__ int32_t sm120_swar_f32_to_q52_signed(float u_f) {
    const uint32_t u = __float_as_uint(u_f);
    const bool neg = (u >> 31) != 0u;
    const uint32_t e_raw = (u >> 23) & 0xFFu;
    if (e_raw < 126u) return 0;
    if (e_raw >= 150u) return neg ? -8388608 : 8388608;
    const uint32_t m24 = 0x800000u | (u & 0x7FFFFFu);
    const uint32_t sh = 150u - e_raw;
    const int32_t mag = static_cast<int32_t>((m24 + (1u << (sh - 1u))) >> sh);
    return neg ? -mag : mag;
}

static __device__ __forceinline__ float sm120_swar_e5m2_to_f32_no_i2f(uint32_t b) {
    const uint32_t e5 = (b >> 2) & 0x1Fu;
    const uint32_t m2 = b & 3u;
    if (e5 == 0u) {
        return (m2 == 0u) ? 0.0f : __uint_as_float(((110u + (m2 >> 1)) << 23) | ((m2 & 1u) << 22));
    }
    return __uint_as_float(((e5 + 112u) << 23) | (m2 << 21));
}

static __device__ __forceinline__ float sm120_swar_ldcg_f32(const float* p) {
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p));
    return v;
}

static __device__ __forceinline__ uint32_t sm120_swar_ldcg_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

static __device__ __forceinline__ float sm120_swar_ue8m0_to_f32(uint8_t e8) {
    return (e8 == 0u) ? 0.0f : __uint_as_float(static_cast<uint32_t>(e8) << 23u);
}

static __device__ __forceinline__ void sm120_swar_amax_to_ue8m0_inv(
    float amax, uint8_t& exp_u8, float& inv_s
) {
    if (!(amax > 1e-30f)) {
        exp_u8 = static_cast<uint8_t>(0u);
        inv_s = 0.0f;
        return;
    }
    const uint32_t sc_u = __float_as_uint(fmaxf(amax * (1.0f / 127.0f), 1.17549435e-38f));
    const uint32_t raw_e = ((sc_u + 0x007FFFFFu) >> 23u) & 0xFFu;
    const uint32_t exp_u = (raw_e < 1u) ? 1u : ((raw_e > 253u) ? 253u : raw_e);
    exp_u8 = static_cast<uint8_t>(exp_u);
    inv_s = __uint_as_float((254u - exp_u) << 23u);
}

static __device__ __forceinline__ float sm120_swar_q14_to_f32(int16_t v) {
    return fmaf(__uint_as_float(0x4B400000u + static_cast<uint32_t>(static_cast<int32_t>(v))), 6.103515625e-5f, -768.0f);
}

static __device__ __forceinline__ int8_t sm120_swar_f32_rn_to_i8_no_f2i(float val_scaled) {
    const float cl = fmaxf(-127.0f, fminf(127.0f, val_scaled));
    const uint32_t bits = __float_as_uint(__fadd_rn(cl, 12582912.0f));
    const int32_t qi = static_cast<int32_t>(bits - 0x4B400000u);
    return static_cast<int8_t>(qi < -127 ? -127 : (qi > 127 ? 127 : qi));
}

static __device__ __forceinline__ int8_t sm120_swar_f32_to_i8_opt_sr(
    float val_scaled, uint32_t prng_seed, uint32_t rand_u32
) {
    return (prng_seed == 0u)
        ? sm120_swar_f32_rn_to_i8_no_f2i(val_scaled)
        : sm120_f32_sr_to_i8_no_f2i(val_scaled, rand_u32);
}

static __device__ __forceinline__ float sm120_swar_expf_no_cvt(float x) {
    if (x < -88.0f) return 0.0f;
    const float cl = fminf(88.0f, x);
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(cl * 1.44269504088896340736f));
    return y;
}

static __device__ __forceinline__ float sm120_swar_logf_no_cvt(float x) {
    float y;
    asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(fmaxf(x, 1.17549435e-38f)));
    return y * 0.69314718055994530942f;
}

static __device__ __forceinline__ float sm120_swar_sqrtf_no_cvt(float x) {
    float y;
    asm("sqrt.rn.f32 %0, %1;" : "=f"(y) : "f"(fmaxf(x, 0.0f)));
    return y;
}

static __device__ __forceinline__ float sm120_swar_rsqrtf_no_cvt(float x) {
    float y;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(fmaxf(x, 1.17549435e-38f)));
    return y;
}

static __device__ __forceinline__ float sm120_swar_sigmoid_no_cvt(float x) {
    return 1.0f / (1.0f + sm120_swar_expf_no_cvt(-x));
}

static __device__ __forceinline__ float sm120_swar_softplus_no_cvt(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return sm120_swar_expf_no_cvt(x);
    return sm120_swar_logf_no_cvt(1.0f + sm120_swar_expf_no_cvt(x));
}

static __device__ __forceinline__ uint32_t sm120_swar_f32_to_ord_u32(float f) {
    const uint32_t u = __float_as_uint(f);
    return u ^ ((u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u);
}
"""


@dataclass(frozen=True)
class _Int8PageLayoutInfo:
    bpp: int
    page_bytes: int
    data_off: int
    data_bb: int
    scale_off: int
    scale_bb: int
    scale_dtype: BufferDtype
    sp_idx_off: int = -1
    sp_idx_bb: int = 0
    sp_val_off: int = -1
    sp_val_bb: int = 0
    sp_val_dtype: BufferDtype | None = None

    @property
    def has_outliers(self) -> bool:
        return self.sp_idx_off >= 0 and self.sp_val_off >= 0 and self.sp_idx_bb > 0


def _inspect_int8_page(page: Any) -> _Int8PageLayoutInfo:
    from .codec_algebra import AtomKind, SparseOutlierSplit, primary_codec_leaf
    expr = getattr(getattr(page, "encoder", None), "source_expr", None)
    if expr is None:
        raise NotImplementedError("TODO: SM120 Tier-2 4x_i8 SWAR page kernel requires CodecPage.encoder.source_expr")
    core = expr.unwrap_transforms().core
    if isinstance(core, SparseOutlierSplit):
        core = core.bulk.unwrap_transforms().core
    leaf = primary_codec_leaf(core)
    if getattr(leaf, "kind", None) != AtomKind.INT8:
        raise NotImplementedError(f"TODO: SM120 Tier-2 4x_i8 SWAR page kernel does not yet support non-INT8 codec leaf {leaf!r}")
    lay = page.layout
    smap = lay.stream_map()
    role_by_name = {b.name: b.role for b in page.encoder.outputs}
    data_spec = scale_spec = sp_idx_spec = sp_val_spec = None
    for nm, (dt, bb, off, _al) in smap.items():
        role = role_by_name.get(nm)
        if role in (StreamRole.OUTPUT, StreamRole.PAYLOAD) and data_spec is None:
            data_spec = (BufferDtype(dt), int(bb), int(off))
        elif role in (StreamRole.SCALE, StreamRole.GLOBAL_SCALE, StreamRole.BLK64_SCALE, StreamRole.ROW_SCALE) and scale_spec is None:
            scale_spec = (BufferDtype(dt), int(bb), int(off))
        elif role == StreamRole.SPARSE_IDX and sp_idx_spec is None:
            sp_idx_spec = (BufferDtype(dt), int(bb), int(off))
        elif role == StreamRole.SPARSE_VAL and sp_val_spec is None:
            sp_val_spec = (BufferDtype(dt), int(bb), int(off))
    if data_spec is None or data_spec[1] != 64:
        raise NotImplementedError(f"TODO: SM120 Tier-2 4x_i8 SWAR page kernel requires 64B INT8 payload stream (got {data_spec!r} for {expr!r})")
    if scale_spec is None or scale_spec[0] != BufferDtype.F32:
        raise NotImplementedError(f"TODO: SM120 Tier-2 4x_i8 SWAR page kernel requires F32 block scale stream (got {scale_spec!r} for {expr!r})")
    return _Int8PageLayoutInfo(
        bpp=int(lay.blocks_per_page),
        page_bytes=int(lay.page_bytes),
        data_off=data_spec[2],
        data_bb=data_spec[1],
        scale_off=scale_spec[2],
        scale_bb=scale_spec[1],
        scale_dtype=scale_spec[0],
        sp_idx_off=sp_idx_spec[2] if sp_idx_spec is not None else -1,
        sp_idx_bb=sp_idx_spec[1] if sp_idx_spec is not None else 0,
        sp_val_off=sp_val_spec[2] if sp_val_spec is not None else -1,
        sp_val_bb=sp_val_spec[1] if sp_val_spec is not None else 0,
        sp_val_dtype=sp_val_spec[0] if sp_val_spec is not None else None,
    )


def _page_slot_addr_expr(buf: str, blk_expr: str, info: _Int8PageLayoutInfo) -> tuple[str, str]:
    pg_base = f"({buf} + (static_cast<size_t>({blk_expr}) / {info.bpp}u) * {info.page_bytes}u)"
    slot = f"(static_cast<uint32_t>({blk_expr}) % {info.bpp}u)"
    return (
        f"reinterpret_cast<const uint32_t*>({pg_base} + {info.data_off}u + {slot} * 64u)",
        f"reinterpret_cast<const float*>({pg_base} + {info.scale_off}u)[{slot}]",
    )


def _page_slot_addr_expr_mut(buf: str, blk_expr: str, info: _Int8PageLayoutInfo) -> tuple[str, str]:
    pg_base = f"({buf} + (static_cast<size_t>({blk_expr}) / {info.bpp}u) * {info.page_bytes}u)"
    slot = f"(static_cast<uint32_t>({blk_expr}) % {info.bpp}u)"
    return (
        f"reinterpret_cast<uint32_t*>({pg_base} + {info.data_off}u + {slot} * 64u)",
        f"reinterpret_cast<float*>({pg_base} + {info.scale_off}u)[{slot}]",
    )


def _emit_swar_i8_rms_norm_kernel(
    prog: TileMonoidProgram, ep_ops: tuple[EpilogueOp, ...], kernel_name: str, transfer_mode: str, *,
    plan: ParetoTilePlan | None = None, in_page: Any = None, out_page: Any = None,
) -> Sm120JitKernelSource:
    """Emit SM120 Tier-2 4x_i8 SWAR __dp4a Hadamard RMSNorm (INT32 acc + LUT rsqrt, zero I2F)."""
    n_warps = _plan_num_warps(plan)
    meta, ep_pd = dict(prog.metadata), dict(prog.epilogue.params)
    _, st_pd = _step_params(prog)
    eps = float(meta.get("eps", ep_pd.get("eps", st_pd.get("eps", 1e-6))))
    gemma_offset = bool(meta.get("gemma_offset", ep_pd.get("gemma_offset", st_pd.get("gemma_offset", False))))
    has_tail_in = bool(meta.get("has_tail_scale", False) or meta.get("src_scale_mode") == ScaleGranularity.BLOCK64)
    has_tail_out = bool(meta.get("has_tail_scale", False) or meta.get("scale_mode") == ScaleGranularity.BLOCK64)
    in_info = _inspect_int8_page(in_page) if in_page is not None else None
    out_info = _inspect_int8_page(out_page) if out_page is not None else None
    w_atom = prog.inputs[1].primary_atom if len(prog.inputs) > 1 else TensorAtom.INT8_SYM
    if w_atom != TensorAtom.INT8_SYM and len(prog.inputs) > 1:
        raise NotImplementedError(f"TODO: SM120 Tier-2 4x_i8 SWAR RMSNorm requires INT8_SYM weight (got {w_atom!r})")
    al = TAIL_SCALE_ALIGN_BYTES
    x_ty = "uint8_t" if in_info is not None else "int8_t"
    o_ty = "uint8_t" if out_info is not None else "int8_t"
    params: list[tuple[str, str, str]] = [
        (f"const {x_ty}* __restrict__ X", "X", "ptr"),
        ("const int8_t* __restrict__ W", "W", "ptr"),
        (f"{o_ty}* __restrict__ O", "O", "ptr"),
        ("int32_t rows", "rows", "i32"),
        ("int32_t dim", "dim", "i32"),
        ("float scale_a", "scale_a", "f32"),
        ("float scale_w", "scale_w", "f32"),
        ("float scale_o", "scale_o", "f32"),
    ]
    pbinds = [("X", "in_edge", "0"), ("W", "in_edge", "1"), ("O", "out_edge", "0")]
    body: list[str] = [
        f"    __shared__ uint64_t sm_ss[{n_warps}];",
        f"    __shared__ int32_t sm_emax[{n_warps}];",
        "    __shared__ uint32_t sm_rstd_m; __shared__ int32_t sm_rstd_e;",
        "    const int32_t row = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(gridDim.x) + static_cast<int32_t>(blockIdx.x);",
        "    if (row >= rows || dim <= 0) return;",
        "    const int32_t tid = static_cast<int32_t>(threadIdx.x), warp = tid >> 5, lane = tid & 31;",
        f"    const int32_t n_blk64 = (dim + 63) >> 6, num_warps = {n_warps};",
        "    const int64_t row_off = static_cast<int64_t>(row) * dim;",
        "    const int64_t total_elems = static_cast<int64_t>(rows) * dim; (void)total_elems; (void)row_off;",
        "    const int64_t row_blk_base = static_cast<int64_t>(row) * n_blk64;",
    ]
    if has_tail_in and in_info is None:
        body.append(f"    const float* x_tail_sc = reinterpret_cast<const float*>(reinterpret_cast<const uint8_t*>(X) + {emit_tail_scale_offset_c_expr('total_elems', elem_bytes=1, align=al)});")
    if has_tail_out and out_info is None:
        body.append(f"    float* o_tail_sc = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(O) + {emit_tail_scale_offset_c_expr('total_elems', elem_bytes=1, align=al)});")
    if in_info is not None:
        blk_d_expr, blk_s_expr = _page_slot_addr_expr("X", "gblk", in_info)
        load_scale_stmt = f"const float blk_s = {blk_s_expr};"
        load_x4_stmt = f"const uint32_t x4 = {blk_d_expr}[lane];"
    elif has_tail_in:
        load_scale_stmt = "const float blk_s = x_tail_sc[gblk];"
        load_x4_stmt = "const uint32_t x4 = sm120_swar_load_u32(X + row_off + c4, dim - c4);"
    else:
        load_scale_stmt = "const float blk_s = scale_a;"
        load_x4_stmt = "const uint32_t x4 = sm120_swar_load_u32(X + row_off + c4, dim - c4);"
    body.extend([
        "    int32_t local_emax = -126;",
        "    for (int32_t blk = warp; blk < n_blk64; blk += num_warps) {",
        "        const int64_t gblk = row_blk_base + blk;",
        f"        {load_scale_stmt}",
        "        uint32_t bm15; int32_t be;",
        "        if (sm120_swar_f32_decompose_q15(blk_s, bm15, be) && be > local_emax) local_emax = be;",
        "    }",
        "    local_emax = sm120_swar_warp_max_i32(local_emax);",
        "    if (lane == 0) sm_emax[warp] = local_emax;",
        "    __syncthreads();",
        "    if (warp == 0) {",
        f"        int32_t rm = (lane < {n_warps}) ? sm_emax[lane] : -126;",
        "        rm = sm120_swar_warp_max_i32(rm);",
        "        if (lane == 0) sm_emax[0] = rm;",
        "    }",
        "    __syncthreads();",
        "    const int32_t row_emax = sm_emax[0];",
        "    uint64_t ss_acc = 0ull;",
        "    for (int32_t blk = warp; blk < n_blk64; blk += num_warps) {",
        "        const int64_t gblk = row_blk_base + blk;",
        f"        {load_scale_stmt}",
        "        uint32_t bm15; int32_t be;",
        "        const bool nz = sm120_swar_f32_decompose_q15(blk_s, bm15, be);",
        "        int32_t b_sq = 0;",
        "        if (lane < 16) {",
        "            const int32_t c4 = (blk << 6) + (lane << 2);",
        "            if (c4 < dim) {",
        f"                {load_x4_stmt}",
        "                b_sq = sm120_swar_dp4a_s8(x4, x4, 0);",
        "            }",
        "        }",
        "        b_sq = sm120_swar_warp_sum_i32(b_sq);",
        "        if (lane == 0 && nz && b_sq > 0) {",
        "            const uint32_t m8 = bm15 >> 7;",
        "            const uint32_t m8_sq = m8 * m8;",
        "            const int32_t d_e = (row_emax - be) << 1;",
        "            if (d_e >= 0 && d_e < 48) {",
        "                ss_acc += (static_cast<uint64_t>(static_cast<uint32_t>(b_sq)) * static_cast<uint64_t>(m8_sq)) >> d_e;",
        "            }",
        "        }",
        "    }",
        "    if (lane == 0) sm_ss[warp] = ss_acc;",
        "    __syncthreads();",
        "    if (warp == 0) {",
        f"        uint64_t tot_ss = sm120_swar_warp_sum_u64((lane < {n_warps}) ? sm_ss[lane] : 0ull);",
        "        if (lane == 0) {",
        f"            uint32_t eps_m15; int32_t eps_e; sm120_swar_f32_decompose_q15({_fmt_f32(eps)}, eps_m15, eps_e);",
        "            const int32_t ss_exp = (row_emax << 1) - 16;",
        "            const int32_t eps_sh = (eps_e - 15) - ss_exp;",
        "            uint64_t eps_scaled = 1ull;",
        "            if (eps_m15 != 0u) {",
        "                const uint64_t ed = static_cast<uint64_t>(eps_m15) * static_cast<uint64_t>(dim);",
        "                if (eps_sh >= 0 && eps_sh < 32) eps_scaled = ed << eps_sh;",
        "                else if (eps_sh < 0 && (-eps_sh) < 48) eps_scaled = ed >> (-eps_sh);",
        "            }",
        "            const uint64_t denom = tot_ss + (eps_scaled > 0ull ? eps_scaled : 1ull);",
        "            uint32_t r_m15; int32_t r_e;",
        "            sm120_swar_rsqrt_u64(denom, ss_exp, r_m15, r_e);",
        "            uint32_t inv_sqd_m; int32_t inv_sqd_e;",
        "            sm120_swar_rsqrt_u64(static_cast<uint64_t>(dim), 0, inv_sqd_m, inv_sqd_e);",
        "            uint32_t sqd_m; int32_t sqd_e;",
        "            sm120_swar_recip_u64(static_cast<uint64_t>(inv_sqd_m), inv_sqd_e - 15, sqd_m, sqd_e);",
        "            uint32_t rs_m; int32_t rs_e;",
        "            sm120_swar_mul_q15(r_m15, r_e, sqd_m, sqd_e, rs_m, rs_e);",
        "            sm_rstd_m = rs_m; sm_rstd_e = rs_e;",
        "        }",
        "    }",
        "    __syncthreads();",
        "    const uint32_t rstd_m15 = sm_rstd_m; const int32_t rstd_e = sm_rstd_e;",
        "    uint32_t sw_m15; int32_t sw_e;",
        "    const bool has_sw = sm120_swar_f32_decompose_q15(scale_w, sw_m15, sw_e);",
        "    uint32_t so_m15; int32_t so_e;",
        "    const bool has_so = sm120_swar_f32_decompose_q15(scale_o, so_m15, so_e);",
        "    uint32_t inv_so_m15 = 0x8000u; int32_t inv_so_e = 0;",
        "    if (has_so) sm120_swar_recip_u64(static_cast<uint64_t>(so_m15), so_e - 15, inv_so_m15, inv_so_e);",
        "    for (int32_t blk = warp; blk < n_blk64; blk += num_warps) {",
        "        const int64_t gblk = row_blk_base + blk;",
        f"        {load_scale_stmt}",
        "        uint32_t bm15; int32_t be;",
        "        const bool b_nz = sm120_swar_f32_decompose_q15(blk_s, bm15, be);",
        "        uint32_t comb_m; int32_t comb_e;",
        "        sm120_swar_mul_q15(bm15, be, rstd_m15, rstd_e, comb_m, comb_e);",
        "        if (W != nullptr && has_sw) sm120_swar_mul_q15(comb_m, comb_e, sw_m15, sw_e, comb_m, comb_e);",
        "        int32_t p0 = 0, p1 = 0, p2 = 0, p3 = 0;",
        "        uint32_t lmax = 0u;",
        "        const int32_t c4 = (blk << 6) + (lane << 2);",
        "        if (lane < 16 && c4 < dim && b_nz) {",
        f"            {load_x4_stmt}",
        "            const uint32_t w4 = (W != nullptr) ? sm120_swar_load_u32(W + c4, dim - c4) : 0x01010101u;",
        f"            const int32_t g_add = {1 if gemma_offset else 0};",
        "            const int32_t x0 = static_cast<int8_t>(x4 & 0xFFu), x1 = static_cast<int8_t>((x4 >> 8) & 0xFFu);",
        "            const int32_t x2 = static_cast<int8_t>((x4 >> 16) & 0xFFu), x3 = static_cast<int8_t>((x4 >> 24) & 0xFFu);",
        "            const int32_t w0 = static_cast<int8_t>(w4 & 0xFFu) + g_add, w1 = static_cast<int8_t>((w4 >> 8) & 0xFFu) + g_add;",
        "            const int32_t w2 = static_cast<int8_t>((w4 >> 16) & 0xFFu) + g_add, w3 = static_cast<int8_t>((w4 >> 24) & 0xFFu) + g_add;",
        "            p0 = x0 * w0; p1 = x1 * w1; p2 = x2 * w2; p3 = x3 * w3;",
        "            const uint32_t a0 = (p0 < 0) ? (0u - static_cast<uint32_t>(p0)) : static_cast<uint32_t>(p0);",
        "            const uint32_t a1 = (p1 < 0) ? (0u - static_cast<uint32_t>(p1)) : static_cast<uint32_t>(p1);",
        "            const uint32_t a2 = (p2 < 0) ? (0u - static_cast<uint32_t>(p2)) : static_cast<uint32_t>(p2);",
        "            const uint32_t a3 = (p3 < 0) ? (0u - static_cast<uint32_t>(p3)) : static_cast<uint32_t>(p3);",
        "            lmax = max(max(a0, a1), max(a2, a3));",
        "        }",
    ])
    if out_info is not None or has_tail_out:
        body.extend([
            "        const uint32_t bmax = sm120_swar_warp_max_u32(lmax);",
            "        const uint32_t sh = sm120_swar_min_shift_for_i8(bmax);",
            "        uint32_t o4 = 0u;",
            "        if (lane < 16 && c4 < dim && bmax > 0u) {",
            "            const uint32_t rnd = (sh > 0u) ? (1u << (sh - 1u)) : 0u;",
            "            const int32_t pv[4] = {p0, p1, p2, p3};",
            "            #pragma unroll",
            "            for (int l = 0; l < 4; ++l) {",
            "                const uint32_t mag = (pv[l] < 0) ? (0u - static_cast<uint32_t>(pv[l])) : static_cast<uint32_t>(pv[l]);",
            "                uint32_t qm = (sh == 0u) ? mag : ((mag + rnd) >> sh);",
            "                if (qm > 127u) qm = 127u;",
            "                const int32_t qi = (pv[l] < 0) ? -static_cast<int32_t>(qm) : static_cast<int32_t>(qm);",
            "                o4 |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi))) << (l * 8);",
            "            }",
            "        }",
        ])
        if out_info is not None:
            od_expr, os_expr = _page_slot_addr_expr_mut("O", "gblk", out_info)
            body.extend([
                f"        if (lane < 16) {od_expr}[lane] = o4;",
                f"        if (lane == 0) {os_expr} = (bmax > 0u) ? sm120_swar_u32_exp_to_f32(comb_m, comb_e - 15 + static_cast<int32_t>(sh)) : 0.0f;",
            ])
        else:
            body.extend([
                "        if (lane < 16 && c4 < dim) sm120_swar_store_u32(O + row_off + c4, o4, dim - c4);",
                "        if (lane == 0) o_tail_sc[gblk] = (bmax > 0u) ? sm120_swar_u32_exp_to_f32(comb_m, comb_e - 15 + static_cast<int32_t>(sh)) : 0.0f;",
            ])
    else:
        body.extend([
            "        uint32_t q_m15; int32_t q_e;",
            "        sm120_swar_mul_q15(comb_m, comb_e, inv_so_m15, inv_so_e, q_m15, q_e);",
            "        const int32_t q_sh = 15 - q_e;",
            "        uint32_t o4 = 0u;",
            "        if (lane < 16 && c4 < dim && b_nz) {",
            "            const int32_t pv[4] = {p0, p1, p2, p3};",
            "            #pragma unroll",
            "            for (int l = 0; l < 4; ++l) {",
            "                const uint32_t mag = (pv[l] < 0) ? (0u - static_cast<uint32_t>(pv[l])) : static_cast<uint32_t>(pv[l]);",
            "                uint32_t qm = 0u;",
            "                if (q_sh <= 0) qm = (mag > 0u) ? 127u : 0u;",
            "                else if (q_sh < 48) {",
            "                    const uint64_t val = (static_cast<uint64_t>(mag) * static_cast<uint64_t>(q_m15) + (1ull << (q_sh - 1))) >> q_sh;",
            "                    qm = (val > 127ull) ? 127u : static_cast<uint32_t>(val);",
            "                }",
            "                const int32_t qi = (pv[l] < 0) ? -static_cast<int32_t>(qm) : static_cast<int32_t>(qm);",
            "                o4 |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi))) << (l * 8);",
            "            }",
            "            sm120_swar_store_u32(O + row_off + c4, o4, dim - c4);",
            "        }",
        ])
    body.append("    }")
    rows_total = max(1, int(prog.batch) * int(prog.m))
    return _emit_kernel(
        kernel_name=kernel_name, params=params, body_stmts=body, program_kind=prog.kind,
        monoid_kind=prog.monoid.combine_kind, epilogue_ops=ep_ops, default_block=(n_warps * _SM120_WARP_SIZE, 1, 1),
        smem_bytes=0, features=["swar_i8", "dp4a_rms_norm", "lut_rsqrt", f"gemma_offset={int(gemma_offset)}"],
        stage_role=StageRole.RMS_NORM, output_param_names=("O",), weight_param_names=("W",),
        extra_helpers=(_SM120_SWAR_I8_HELPERS,), transfer_mode=transfer_mode,
        tile_config=(("num_warps", n_warps),), launch_grid=(rows_total, 1, 1), ptr_bindings=tuple(pbinds),
    )


def _emit_swar_i8_softmax_kernel(
    prog: TileMonoidProgram, ep_ops: tuple[EpilogueOp, ...], kernel_name: str, transfer_mode: str, *,
    plan: ParetoTilePlan | None = None, in_page: Any = None, out_page: Any = None,
) -> Sm120JitKernelSource:
    """Emit SM120 Tier-2 4x_i8 SWAR Q5.2 + 0x3C3C3C3C -> FP8 E5M2 Softmax (or integer LSE, zero I2F)."""
    n_warps = _plan_num_warps(plan)
    meta = dict(prog.metadata)
    cir = prog.monoid.resolved_combine_ir
    is_lse_only = (cir == ONLINE_LSE_COMBINE_IR or prog.monoid.combine_kind == MonoidKind.ONLINE_LSE) and int(prog.n) == 1
    out_atom = prog.epilogue.out_type.primary_atom if prog.epilogue.out_type is not None else TensorAtom.INT8_SYM
    out_is_e5m2 = (bool(meta.get("out_fp8_e5m2", False)) or out_atom == TensorAtom.FP8_E4M3) and out_page is None and not is_lse_only
    in_info = _inspect_int8_page(in_page) if in_page is not None else None
    out_info = _inspect_int8_page(out_page) if out_page is not None else None
    has_tail_in = bool(meta.get("has_tail_scale", False) or meta.get("src_scale_mode") == ScaleGranularity.BLOCK64)
    has_tail_out = bool(meta.get("has_tail_scale", False) or meta.get("scale_mode") == ScaleGranularity.BLOCK64)
    al = TAIL_SCALE_ALIGN_BYTES
    x_ty = "uint8_t" if in_info is not None else "int8_t"
    o_ty = "float" if is_lse_only else ("uint8_t" if (out_info is not None or out_is_e5m2) else "int8_t")
    params: list[tuple[str, str, str]] = [
        (f"const {x_ty}* __restrict__ X", "X", "ptr"),
        (f"{o_ty}* __restrict__ O", "O", "ptr"),
        ("int32_t rows", "rows", "i32"),
        ("int32_t k", "k", "i32"),
        ("float scale", "scale", "f32"),
        ("float scale_a", "scale_a", "f32"),
    ]
    pbinds = (("X", "in_edge", "0"), ("O", "out_edge", "0"))
    body: list[str] = [
        f"    __shared__ int32_t sm_max[{n_warps}];",
        f"    __shared__ int32_t sm_emax[{n_warps}];",
        f"    __shared__ uint64_t sm_sum[{n_warps}];",
        "    __shared__ uint32_t sm_inv_m; __shared__ int32_t sm_inv_e;",
        "    const int32_t row = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(gridDim.x) + static_cast<int32_t>(blockIdx.x);",
        "    if (row >= rows || k <= 0) return;",
        "    const int32_t tid = static_cast<int32_t>(threadIdx.x), warp = tid >> 5, lane = tid & 31;",
        f"    const int32_t n_blk64 = (k + 63) >> 6, num_warps = {n_warps};",
        "    const int64_t row_off = static_cast<int64_t>(row) * k;",
        "    const int64_t total_elems = static_cast<int64_t>(rows) * k; (void)total_elems; (void)row_off;",
        "    const int64_t row_blk_base = static_cast<int64_t>(row) * n_blk64;",
        "    uint32_t sc_m15; int32_t sc_e;",
        "    if (!sm120_swar_f32_decompose_q15(scale, sc_m15, sc_e)) { sc_m15 = 0x8000u; sc_e = 0; }",
    ]
    if has_tail_in and in_info is None:
        body.append(f"    const float* x_tail_sc = reinterpret_cast<const float*>(reinterpret_cast<const uint8_t*>(X) + {emit_tail_scale_offset_c_expr('total_elems', elem_bytes=1, align=al)});")
    if has_tail_out and out_info is None and not is_lse_only and not out_is_e5m2:
        body.append(f"    float* o_tail_sc = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(O) + {emit_tail_scale_offset_c_expr('total_elems', elem_bytes=1, align=al)});")
    if in_info is not None:
        blk_d_expr, blk_s_expr = _page_slot_addr_expr("X", "gblk", in_info)
        load_scale_stmt = f"const float blk_s = {blk_s_expr};"
        load_x4_stmt = f"const uint32_t x4 = {blk_d_expr}[lane];"
    elif has_tail_in:
        load_scale_stmt = "const float blk_s = x_tail_sc[gblk];"
        load_x4_stmt = "const uint32_t x4 = sm120_swar_load_u32(X + row_off + c4, k - c4);"
    else:
        load_scale_stmt = "const float blk_s = scale_a;"
        load_x4_stmt = "const uint32_t x4 = sm120_swar_load_u32(X + row_off + c4, k - c4);"
    # Align all logits in the row to a common Q8 fixed-point exponent row_emax so both uniform & paged blk64 scales work seamlessly!
    body.extend([
        "    int32_t loc_emax = -126;",
        "    for (int32_t blk = warp; blk < n_blk64; blk += num_warps) {",
        "        const int64_t gblk = row_blk_base + blk;",
        f"        {load_scale_stmt}",
        "        uint32_t bm15; int32_t be;",
        "        if (sm120_swar_f32_decompose_q15(blk_s, bm15, be) && be > loc_emax) loc_emax = be;",
        "    }",
        "    loc_emax = sm120_swar_warp_max_i32(loc_emax);",
        "    if (lane == 0) sm_emax[warp] = loc_emax;",
        "    __syncthreads();",
        "    if (warp == 0) {",
        f"        int32_t rm = (lane < {n_warps}) ? sm_emax[lane] : -126;",
        "        rm = sm120_swar_warp_max_i32(rm);",
        "        if (lane == 0) sm_emax[0] = rm;",
        "    }",
        "    __syncthreads();",
        "    const int32_t row_emax = sm_emax[0];",
        "    int32_t loc_max = -2147483647;",
        "    for (int32_t blk = warp; blk < n_blk64; blk += num_warps) {",
        "        const int64_t gblk = row_blk_base + blk;",
        f"        {load_scale_stmt}",
        "        uint32_t bm15; int32_t be;",
        "        const bool nz = sm120_swar_f32_decompose_q15(blk_s, bm15, be);",
        "        const int32_t de = row_emax - be;",
        "        const int32_t w8 = (nz && de >= 0 && de < 16) ? static_cast<int32_t>((bm15 >> 7) >> de) : 0;",
        "        const int32_t c4 = (blk << 6) + (lane << 2);",
        "        if (lane < 16 && c4 < k) {",
        f"            {load_x4_stmt}",
        "            #pragma unroll",
        "            for (int l = 0; l < 4; ++l) {",
        "                if (c4 + l < k) {",
        "                    const int32_t v = static_cast<int32_t>(static_cast<int8_t>((x4 >> (l * 8)) & 0xFFu)) * w8;",
        "                    if (v > loc_max) loc_max = v;",
        "                }",
        "            }",
        "        }",
        "    }",
        "    loc_max = sm120_swar_warp_max_i32(loc_max);",
        "    if (lane == 0) sm_max[warp] = loc_max;",
        "    __syncthreads();",
        "    if (warp == 0) {",
        f"        int32_t rm = (lane < {n_warps}) ? sm_max[lane] : -2147483647;",
        "        rm = sm120_swar_warp_max_i32(rm);",
        "        if (lane == 0) sm_max[0] = rm;",
        "    }",
        "    __syncthreads();",
        "    const int32_t row_max_q = sm_max[0];",
        "    // Convert diff_q * 2^(row_emax - 8) * scale * log2(e) * 4 into Q5.2 u in [0, 60]",
        "    uint32_t l2e_m15; int32_t l2e_e;",
        "    sm120_swar_mul_q15(sc_m15, sc_e, 47274u, 0, l2e_m15, l2e_e); // log2(e) ~= 47274 / 32768",
        "    const int32_t q52_sh = 21 - (row_emax + l2e_e);",
        "    uint64_t loc_sum = 0ull;",
        "    for (int32_t blk = warp; blk < n_blk64; blk += num_warps) {",
        "        const int64_t gblk = row_blk_base + blk;",
        f"        {load_scale_stmt}",
        "        uint32_t bm15; int32_t be;",
        "        const bool nz = sm120_swar_f32_decompose_q15(blk_s, bm15, be);",
        "        const int32_t de = row_emax - be;",
        "        const int32_t w8 = (nz && de >= 0 && de < 16) ? static_cast<int32_t>((bm15 >> 7) >> de) : 0;",
        "        const int32_t c4 = (blk << 6) + (lane << 2);",
        "        if (lane < 16 && c4 < k) {",
        f"            {load_x4_stmt}",
        "            uint32_t u4 = 0u;",
        "            #pragma unroll",
        "            for (int l = 0; l < 4; ++l) {",
        "                uint32_t u_q52 = 60u;",
        "                if (c4 + l < k) {",
        "                    const int32_t v = static_cast<int32_t>(static_cast<int8_t>((x4 >> (l * 8)) & 0xFFu)) * w8;",
        "                    const uint32_t diff = static_cast<uint32_t>(row_max_q - v);",
        "                    if (q52_sh <= 0) u_q52 = (diff == 0u) ? 0u : 60u;",
        "                    else if (q52_sh < 40) {",
        "                        const uint64_t t = (static_cast<uint64_t>(diff) * static_cast<uint64_t>(l2e_m15) + (1ull << (q52_sh - 1))) >> q52_sh;",
        "                        u_q52 = (t > 60ull) ? 60u : static_cast<uint32_t>(t);",
        "                    } else u_q52 = 0u;",
        "                }",
        "                u4 |= (u_q52 << (l * 8));",
        "            }",
        "            const uint32_t e5m2_4x = sm120_swar_e5m2_from_q52_4x(u4);",
        "            #pragma unroll",
        "            for (int l = 0; l < 4; ++l) {",
        "                if (c4 + l < k) loc_sum += static_cast<uint64_t>(sm120_swar_e5m2_to_q16((e5m2_4x >> (l * 8)) & 0xFFu));",
        "            }",
        "        }",
        "    }",
        "    loc_sum = sm120_swar_warp_sum_u64(loc_sum);",
        "    if (lane == 0) sm_sum[warp] = loc_sum;",
        "    __syncthreads();",
        "    if (warp == 0) {",
        f"        uint64_t tot_sum = sm120_swar_warp_sum_u64((lane < {n_warps}) ? sm_sum[lane] : 0ull);",
        "        if (lane == 0) {",
        "            if (tot_sum == 0ull) tot_sum = 1ull;",
        "            sm_sum[0] = tot_sum;",
        "            uint32_t im; int32_t ie;",
        "            sm120_swar_recip_u64(tot_sum, -16, im, ie);",
        "            sm_inv_m = im; sm_inv_e = ie;",
        "        }",
        "    }",
        "    __syncthreads();",
    ])
    if is_lse_only:
        body.extend([
            "    if (tid == 0) {",
            "        const int32_t ln_sum_q44 = sm120_swar_ln_u64_q44(sm_sum[0], -16);",
            "        const int32_t sh_m = 19 - (row_emax + sc_e);",
            "        int32_t max_q44 = 0;",
            "        const uint32_t m_mag = (row_max_q < 0) ? (0u - static_cast<uint32_t>(row_max_q)) : static_cast<uint32_t>(row_max_q);",
            "        if (sh_m > 0 && sh_m < 40) {",
            "            const uint32_t mv = static_cast<uint32_t>((static_cast<uint64_t>(m_mag) * static_cast<uint64_t>(sc_m15) + (1ull << (sh_m - 1))) >> sh_m);",
            "            max_q44 = (row_max_q < 0) ? -static_cast<int32_t>(mv) : static_cast<int32_t>(mv);",
            "        }",
            "        O[row] = sm120_swar_i32_exp_to_f32(max_q44 + ln_sum_q44, -4);",
            "    }",
        ])
    else:
        body.extend([
            "    const uint32_t inv_m15 = sm_inv_m; const int32_t inv_e = sm_inv_e;",
            "    // prob_q7 = round(e5m2_q16 * inv_sum * 127) where prob in [0, 1]",
            "    const int32_t p_sh = 31 - inv_e;",
            "    for (int32_t blk = warp; blk < n_blk64; blk += num_warps) {",
            "        const int64_t gblk = row_blk_base + blk;",
            f"        {load_scale_stmt}",
            "        uint32_t bm15; int32_t be;",
            "        const bool nz = sm120_swar_f32_decompose_q15(blk_s, bm15, be);",
            "        const int32_t de = row_emax - be;",
            "        const int32_t w8 = (nz && de >= 0 && de < 16) ? static_cast<int32_t>((bm15 >> 7) >> de) : 0;",
            "        const int32_t c4 = (blk << 6) + (lane << 2);",
            "        uint32_t o4 = 0u;",
            "        if (lane < 16 && c4 < k) {",
            f"            {load_x4_stmt}",
            "            uint32_t u4 = 0u;",
            "            #pragma unroll",
            "            for (int l = 0; l < 4; ++l) {",
            "                uint32_t u_q52 = 60u;",
            "                if (c4 + l < k) {",
            "                    const int32_t v = static_cast<int32_t>(static_cast<int8_t>((x4 >> (l * 8)) & 0xFFu)) * w8;",
            "                    const uint32_t diff = static_cast<uint32_t>(row_max_q - v);",
            "                    if (q52_sh <= 0) u_q52 = (diff == 0u) ? 0u : 60u;",
            "                    else if (q52_sh < 40) {",
            "                        const uint64_t t = (static_cast<uint64_t>(diff) * static_cast<uint64_t>(l2e_m15) + (1ull << (q52_sh - 1))) >> q52_sh;",
            "                        u_q52 = (t > 60ull) ? 60u : static_cast<uint32_t>(t);",
            "                    } else u_q52 = 0u;",
            "                }",
            "                u4 |= (u_q52 << (l * 8));",
            "            }",
            "            const uint32_t e5m2_4x = sm120_swar_e5m2_from_q52_4x(u4);",
            "            #pragma unroll",
            "            for (int l = 0; l < 4; ++l) {",
            "                const uint32_t eq16 = sm120_swar_e5m2_to_q16((e5m2_4x >> (l * 8)) & 0xFFu);",
        ])
        if out_is_e5m2:
            body.extend([
                "                const uint64_t prod = static_cast<uint64_t>(eq16) * static_cast<uint64_t>(inv_m15);",
                "                uint32_t out_b = 0u;",
                "                if (prod > 0ull) {",
                "                    const int32_t msb = 63 - __clzll(static_cast<long long>(prod));",
                "                    const int32_t e_val = msb - 31 + inv_e + 15;",
                "                    if (e_val >= 30) out_b = 0x7Bu;",
                "                    else if (e_val >= 1) {",
                "                        const uint32_t m2 = (msb >= 2) ? static_cast<uint32_t>((prod >> (msb - 2)) & 3ull) : 0u;",
                "                        out_b = (static_cast<uint32_t>(e_val) << 2) | m2;",
                "                    }",
                "                }",
                "                o4 |= ((out_b & 0xFFu) << (l * 8));",
            ])
        else:
            body.extend([
                "                uint32_t q7 = 0u;",
                "                if (p_sh <= 0) q7 = (eq16 > 0u) ? 127u : 0u;",
                "                else if (p_sh < 48) {",
                "                    const uint64_t val = (static_cast<uint64_t>(eq16) * static_cast<uint64_t>(inv_m15) * 127ull + (1ull << (p_sh - 1))) >> p_sh;",
                "                    q7 = (val > 127ull) ? 127u : static_cast<uint32_t>(val);",
                "                }",
                "                o4 |= ((q7 & 0x7Fu) << (l * 8));",
            ])
        body.append("            }")
        body.append("        }")
        if out_info is not None:
            od_expr, os_expr = _page_slot_addr_expr_mut("O", "gblk", out_info)
            body.extend([
                f"        if (lane < 16) {od_expr}[lane] = o4;",
                f"        if (lane == 0) {os_expr} = 0.0078740157f; // 1.0f / 127.0f",
            ])
        elif out_is_e5m2:
            body.append("        if (lane < 16 && c4 < k) sm120_swar_store_u32(reinterpret_cast<int8_t*>(O) + row_off + c4, o4, k - c4);")
        else:
            body.append("        if (lane < 16 && c4 < k) sm120_swar_store_u32(O + row_off + c4, o4, k - c4);")
            if has_tail_out:
                body.append("        if (lane == 0) o_tail_sc[gblk] = 0.0078740157f;")
        body.append("    }")
    rows_total = max(1, int(prog.batch) * int(prog.m))
    return _emit_kernel(
        kernel_name=kernel_name, params=params, body_stmts=body, program_kind=prog.kind,
        monoid_kind=prog.monoid.combine_kind, epilogue_ops=ep_ops, default_block=(n_warps * _SM120_WARP_SIZE, 1, 1),
        smem_bytes=0, features=["swar_i8", "q52_e5m2_softmax", "zero_i2f"],
        stage_role=StageRole.MONOID_FOLD, output_param_names=("O",),
        extra_helpers=(_SM120_SWAR_I8_HELPERS,), transfer_mode=transfer_mode,
        tile_config=(("num_warps", n_warps),), launch_grid=(rows_total, 1, 1), ptr_bindings=pbinds,
    )


def _emit_swar_i8_gumbel_max_kernel(
    prog: TileMonoidProgram, ep_ops: tuple[EpilogueOp, ...], kernel_name: str, transfer_mode: str, *,
    plan: ParetoTilePlan | None = None, in_page: Any = None,
) -> Sm120JitKernelSource:
    """Emit SM120 Tier-2 clipped-window 4x_i8 Gumbel-Max sampling (PRMT inverse-CDF LUT, zero logf/I2F)."""
    n_warps = _plan_num_warps(plan)
    meta = dict(prog.metadata)
    n_out = max(1, int(prog.n))
    out_atom = prog.epilogue.out_type.primary_atom if prog.epilogue.out_type is not None else TensorAtom.INT8_SYM
    out_is_i32 = bool(meta.get("out_int32", False)) or (n_out == 1 and out_atom != TensorAtom.FP32)
    in_info = _inspect_int8_page(in_page) if in_page is not None else None
    has_tail_in = bool(meta.get("has_tail_scale", False) or meta.get("src_scale_mode") == ScaleGranularity.BLOCK64)
    al = TAIL_SCALE_ALIGN_BYTES
    x_ty = "uint8_t" if in_info is not None else "int8_t"
    o_ty = "int32_t" if out_is_i32 else "float"
    params: list[tuple[str, str, str]] = [
        (f"const {x_ty}* __restrict__ X", "X", "ptr"),
        (f"{o_ty}* __restrict__ O", "O", "ptr"),
        ("int32_t rows", "rows", "i32"),
        ("int32_t k", "k", "i32"),
        ("float scale_a", "scale_a", "f32"),
        ("float temperature", "temperature", "f32"),
        ("float gumbel_window", "gumbel_window", "f32"),
        ("uint32_t prng_seed", "prng_seed", "u32"),
    ]
    pbinds = (("X", "in_edge", "0"), ("O", "out_edge", "0"))
    body: list[str] = [
        f"    __shared__ int32_t sm_max[{n_warps}];",
        f"    __shared__ int32_t sm_emax[{n_warps}];",
        f"    __shared__ int32_t sm_key[{n_warps}];",
        f"    __shared__ int32_t sm_id[{n_warps}];",
        f"    __shared__ uint64_t sm_sum[{n_warps}];",
        "    const int32_t row = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(gridDim.x) + static_cast<int32_t>(blockIdx.x);",
        "    if (row >= rows || k <= 0) return;",
        "    const int32_t tid = static_cast<int32_t>(threadIdx.x), warp = tid >> 5, lane = tid & 31;",
        f"    const int32_t n_blk64 = (k + 63) >> 6, num_warps = {n_warps};",
        "    const int64_t row_off = static_cast<int64_t>(row) * k;",
        "    const int64_t total_elems = static_cast<int64_t>(rows) * k; (void)total_elems; (void)row_off;",
        "    const int64_t row_blk_base = static_cast<int64_t>(row) * n_blk64;",
        "    uint32_t tm15; int32_t te; uint32_t inv_t_m15 = 0x8000u; int32_t inv_t_e = 0;",
        "    if (sm120_swar_f32_decompose_q15(temperature, tm15, te)) sm120_swar_recip_u64(static_cast<uint64_t>(tm15), te - 15, inv_t_m15, inv_t_e);",
        "    uint32_t wm15; int32_t we;",
        "    if (!sm120_swar_f32_decompose_q15(gumbel_window, wm15, we)) { wm15 = 0x8000u; we = 4; }",
        "    const int32_t win_sh = 11 - we;",
        "    const int32_t win_q44 = (win_sh <= 0) ? 256 : ((win_sh < 31) ? static_cast<int32_t>((wm15 + (1u << (win_sh - 1))) >> win_sh) : 16);",
    ]
    if has_tail_in and in_info is None:
        body.append(f"    const float* x_tail_sc = reinterpret_cast<const float*>(reinterpret_cast<const uint8_t*>(X) + {emit_tail_scale_offset_c_expr('total_elems', elem_bytes=1, align=al)});")
    if in_info is not None:
        blk_d_expr, blk_s_expr = _page_slot_addr_expr("X", "gblk", in_info)
        load_scale_stmt = f"const float blk_s = {blk_s_expr};"
        load_x4_stmt = f"const uint32_t x4 = {blk_d_expr}[lane];"
    elif has_tail_in:
        load_scale_stmt = "const float blk_s = x_tail_sc[gblk];"
        load_x4_stmt = "const uint32_t x4 = sm120_swar_load_u32(X + row_off + c4, k - c4);"
    else:
        load_scale_stmt = "const float blk_s = scale_a;"
        load_x4_stmt = "const uint32_t x4 = sm120_swar_load_u32(X + row_off + c4, k - c4);"
    body.extend([
        "    int32_t loc_emax = -126;",
        "    for (int32_t blk = warp; blk < n_blk64; blk += num_warps) {",
        "        const int64_t gblk = row_blk_base + blk;",
        f"        {load_scale_stmt}",
        "        uint32_t bm15; int32_t be;",
        "        if (sm120_swar_f32_decompose_q15(blk_s, bm15, be) && be > loc_emax) loc_emax = be;",
        "    }",
        "    loc_emax = sm120_swar_warp_max_i32(loc_emax);",
        "    if (lane == 0) sm_emax[warp] = loc_emax;",
        "    __syncthreads();",
        "    if (warp == 0) {",
        f"        int32_t rm = (lane < {n_warps}) ? sm_emax[lane] : -126;",
        "        rm = sm120_swar_warp_max_i32(rm);",
        "        if (lane == 0) sm_emax[0] = rm;",
        "    }",
        "    __syncthreads();",
        "    const int32_t row_emax = sm_emax[0];",
        "    int32_t loc_max = -2147483647;",
        "    for (int32_t blk = warp; blk < n_blk64; blk += num_warps) {",
        "        const int64_t gblk = row_blk_base + blk;",
        f"        {load_scale_stmt}",
        "        uint32_t bm15; int32_t be;",
        "        const bool nz = sm120_swar_f32_decompose_q15(blk_s, bm15, be);",
        "        const int32_t de = row_emax - be;",
        "        const int32_t w8 = (nz && de >= 0 && de < 16) ? static_cast<int32_t>((bm15 >> 7) >> de) : 0;",
        "        const int32_t c4 = (blk << 6) + (lane << 2);",
        "        if (lane < 16 && c4 < k) {",
        f"            {load_x4_stmt}",
        "            #pragma unroll",
        "            for (int l = 0; l < 4; ++l) {",
        "                if (c4 + l < k) {",
        "                    const int32_t v = static_cast<int32_t>(static_cast<int8_t>((x4 >> (l * 8)) & 0xFFu)) * w8;",
        "                    if (v > loc_max) loc_max = v;",
        "                }",
        "            }",
        "        }",
        "    }",
        "    loc_max = sm120_swar_warp_max_i32(loc_max);",
        "    if (lane == 0) sm_max[warp] = loc_max;",
        "    __syncthreads();",
        "    if (warp == 0) {",
        f"        int32_t rm = (lane < {n_warps}) ? sm_max[lane] : -2147483647;",
        "        rm = sm120_swar_warp_max_i32(rm);",
        "        if (lane == 0) sm_max[0] = rm;",
        "    }",
        "    __syncthreads();",
        "    const int32_t row_max_q = sm_max[0];",
        "    const int32_t q44_sh = 19 - (row_emax + inv_t_e);",
        "    uint32_t l2e_m15; int32_t l2e_e;",
        "    sm120_swar_mul_q15(inv_t_m15, inv_t_e, 47274u, 0, l2e_m15, l2e_e);",
        "    const int32_t q52_sh = 21 - (row_emax + l2e_e);",
        "    int32_t best_key = -2147483647;",
        "    int32_t best_id = 0;",
        "    uint64_t loc_sum = 0ull;",
        "    const uint32_t row_seed = sm120_swar_hash32(prng_seed ^ (static_cast<uint32_t>(row) * 0x9E3779B9u));",
        "    for (int32_t blk = warp; blk < n_blk64; blk += num_warps) {",
        "        const int64_t gblk = row_blk_base + blk;",
        f"        {load_scale_stmt}",
        "        uint32_t bm15; int32_t be;",
        "        const bool nz = sm120_swar_f32_decompose_q15(blk_s, bm15, be);",
        "        const int32_t de = row_emax - be;",
        "        const int32_t w8 = (nz && de >= 0 && de < 16) ? static_cast<int32_t>((bm15 >> 7) >> de) : 0;",
        "        const int32_t c4 = (blk << 6) + (lane << 2);",
        "        if (lane < 16 && c4 < k) {",
        f"            {load_x4_stmt}",
        "            const uint32_t u_rand4 = sm120_swar_hash32(row_seed ^ (static_cast<uint32_t>(c4 >> 2) * 0x85EBCA6Bu));",
        "            const uint32_t g_q44_4 = sm120_swar_gumbel_q44_4x(u_rand4);",
        "            uint32_t u52_4 = 0u;",
        "            #pragma unroll",
        "            for (int l = 0; l < 4; ++l) {",
        "                const int32_t col = c4 + l;",
        "                uint32_t u52 = 60u;",
        "                if (col < k) {",
        "                    const int32_t v = static_cast<int32_t>(static_cast<int8_t>((x4 >> (l * 8)) & 0xFFu)) * w8;",
        "                    const uint32_t diff = static_cast<uint32_t>(row_max_q - v);",
        "                    int32_t diff_q44 = 0;",
        "                    if (q44_sh <= 0) diff_q44 = (diff == 0u) ? 0 : (win_q44 + 1);",
        "                    else if (q44_sh < 40) {",
        "                        const uint64_t dq = (static_cast<uint64_t>(diff) * static_cast<uint64_t>(inv_t_m15) + (1ull << (q44_sh - 1))) >> q44_sh;",
        "                        diff_q44 = (dq > static_cast<uint64_t>(win_q44 + 1)) ? (win_q44 + 1) : static_cast<int32_t>(dq);",
        "                    }",
        "                    if (diff_q44 <= win_q44) {",
        "                        const int32_t g_val = static_cast<int32_t>(static_cast<int8_t>((g_q44_4 >> (l * 8)) & 0xFFu));",
        "                        const int32_t key_i = -diff_q44 + g_val;",
        "                        if (key_i > best_key || (key_i == best_key && col < best_id)) {",
        "                            best_key = key_i; best_id = col;",
        "                        }",
        "                    }",
        "                    if (q52_sh <= 0) u52 = (diff == 0u) ? 0u : 60u;",
        "                    else if (q52_sh < 40) {",
        "                        const uint64_t t = (static_cast<uint64_t>(diff) * static_cast<uint64_t>(l2e_m15) + (1ull << (q52_sh - 1))) >> q52_sh;",
        "                        u52 = (t > 60ull) ? 60u : static_cast<uint32_t>(t);",
        "                    } else u52 = 0u;",
        "                }",
        "                u52_4 |= (u52 << (l * 8));",
        "            }",
        "            const uint32_t e5m2_4x = sm120_swar_e5m2_from_q52_4x(u52_4);",
        "            #pragma unroll",
        "            for (int l = 0; l < 4; ++l) {",
        "                if (c4 + l < k) loc_sum += static_cast<uint64_t>(sm120_swar_e5m2_to_q16((e5m2_4x >> (l * 8)) & 0xFFu));",
        "            }",
        "        }",
        "    }",
        "    #pragma unroll",
        "    for (int off = 16; off > 0; off >>= 1) {",
        "        const int32_t pk = __shfl_xor_sync(0xFFFFFFFFu, best_key, off);",
        "        const int32_t pi = __shfl_xor_sync(0xFFFFFFFFu, best_id, off);",
        "        if (pk > best_key || (pk == best_key && pi < best_id)) { best_key = pk; best_id = pi; }",
        "    }",
        "    loc_sum = sm120_swar_warp_sum_u64(loc_sum);",
        "    if (lane == 0) { sm_key[warp] = best_key; sm_id[warp] = best_id; sm_sum[warp] = loc_sum; }",
        "    __syncthreads();",
        "    if (warp == 0) {",
        f"        int32_t wk = (lane < {n_warps}) ? sm_key[lane] : -2147483647;",
        f"        int32_t wi = (lane < {n_warps}) ? sm_id[lane] : 2147483647;",
        f"        uint64_t ws = sm120_swar_warp_sum_u64((lane < {n_warps}) ? sm_sum[lane] : 0ull);",
        "        #pragma unroll",
        "        for (int off = 16; off > 0; off >>= 1) {",
        "            const int32_t pk = __shfl_xor_sync(0xFFFFFFFFu, wk, off);",
        "            const int32_t pi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);",
        "            if (pk > wk || (pk == wk && pi < wi)) { wk = pk; wi = pi; }",
        "        }",
        "        if (lane == 0) {",
    ])
    if out_is_i32 and n_out == 1:
        body.append("            O[row] = wi;")
    elif out_is_i32:
        body.extend([
            "            const int32_t ln_q44 = sm120_swar_ln_u64_q44(ws > 0ull ? ws : 1ull, -16);",
            f"            O[static_cast<int64_t>(row) * {n_out} + 0] = wk;",
            f"            if ({n_out} > 1) O[static_cast<int64_t>(row) * {n_out} + 1] = wi;",
            f"            if ({n_out} > 2) O[static_cast<int64_t>(row) * {n_out} + 2] = ln_q44;",
        ])
    else:
        body.extend([
            "            const int32_t ln_q44 = sm120_swar_ln_u64_q44(ws > 0ull ? ws : 1ull, -16);",
            "            int32_t max_q44 = 0;",
            "            const uint32_t mm = (row_max_q < 0) ? (0u - static_cast<uint32_t>(row_max_q)) : static_cast<uint32_t>(row_max_q);",
            "            if (q44_sh > 0 && q44_sh < 40) {",
            "                const uint32_t mv = static_cast<uint32_t>((static_cast<uint64_t>(mm) * static_cast<uint64_t>(inv_t_m15) + (1ull << (q44_sh - 1))) >> q44_sh);",
            "                max_q44 = (row_max_q < 0) ? -static_cast<int32_t>(mv) : static_cast<int32_t>(mv);",
            "            }",
            f"            O[static_cast<int64_t>(row) * {n_out} + 0] = sm120_swar_i32_exp_to_f32(max_q44 + wk, -4);",
            f"            if ({n_out} > 1) O[static_cast<int64_t>(row) * {n_out} + 1] = sm120_swar_i32_exp_to_f32(wi, 0);",
            f"            if ({n_out} > 2) O[static_cast<int64_t>(row) * {n_out} + 2] = sm120_swar_i32_exp_to_f32(max_q44 + ln_q44, -4);",
        ])
    body.extend(["        }", "    }"])
    rows_total = max(1, int(prog.batch) * int(prog.m))
    return _emit_kernel(
        kernel_name=kernel_name, params=params, body_stmts=body, program_kind=prog.kind,
        monoid_kind=prog.monoid.combine_kind, epilogue_ops=ep_ops, default_block=(n_warps * _SM120_WARP_SIZE, 1, 1),
        smem_bytes=0, features=["swar_i8", "clipped_window_gumbel_max", "prmt_inv_cdf", "zero_i2f"],
        stage_role=StageRole.MONOID_FOLD, output_param_names=("O",),
        extra_helpers=(_SM120_SWAR_I8_HELPERS,), transfer_mode=transfer_mode,
        tile_config=(("num_warps", n_warps),), launch_grid=(rows_total, 1, 1), ptr_bindings=pbinds,
    )


def _emit_swar_i8_pointwise_kernel(
    prog: TileMonoidProgram, ep_ops: tuple[EpilogueOp, ...], kernel_name: str, transfer_mode: str, *,
    plan: ParetoTilePlan | None = None, in_pages: tuple[Any, ...] = (), out_page: Any = None,
) -> Sm120JitKernelSource:
    """Emit SM120 Tier-2 4x_i8 SWAR Pointwise kernel (PRMT SiLU/SwiGLU, SR ResidualAdd + protected outliers, zero I2F)."""
    pw_op = prog.op if isinstance(prog.op, PointwiseOp) else PointwiseOp()
    kind = pw_op.kind
    supported_unary = (PointwiseKind.SILU, PointwiseKind.RELU, PointwiseKind.ABS, PointwiseKind.NEG, PointwiseKind.COPY, PointwiseKind.CAST, PointwiseKind.ELEMENTWISE, PointwiseKind.POINTWISE, PointwiseKind.SCALE)
    supported_binary = (PointwiseKind.SWIGLU, PointwiseKind.ADD, PointwiseKind.C0_ADD, PointwiseKind.RESIDUAL_ADD, PointwiseKind.ELEMWISE_ADD, PointwiseKind.RES_SCALE, PointwiseKind.SUB, PointwiseKind.MUL, PointwiseKind.MAX, PointwiseKind.MIN)
    if kind not in (*supported_unary, *supported_binary):
        raise NotImplementedError(f"TODO: SM120 Tier-2 4x_i8 SWAR pointwise kernel for op={kind!r} (expr={pw_op.expr!r})")
    if pw_op.phase:
        raise NotImplementedError(f"TODO: SM120 Tier-2 4x_i8 SWAR phase-codec pointwise kernel for op={kind!r}")
    is_bin = kind in supported_binary
    is_res_add = kind in (PointwiseKind.ADD, PointwiseKind.C0_ADD, PointwiseKind.RESIDUAL_ADD, PointwiseKind.ELEMWISE_ADD, PointwiseKind.RES_SCALE, PointwiseKind.SUB)
    meta = dict(prog.metadata)
    k_hi = max(0, int(meta.get("outlier_split_k", 0) or 0))
    has_tail_in = bool(meta.get("has_tail_scale", False) or meta.get("src_scale_mode") == ScaleGranularity.BLOCK64)
    has_tail_out = bool(meta.get("has_tail_scale", False) or meta.get("scale_mode") == ScaleGranularity.BLOCK64)
    in0_page = in_pages[0] if len(in_pages) >= 1 else None
    in1_page = in_pages[1] if len(in_pages) >= 2 else None
    in0_info = _inspect_int8_page(in0_page) if in0_page is not None else None
    in1_info = _inspect_int8_page(in1_page) if in1_page is not None else None
    out_info = _inspect_int8_page(out_page) if out_page is not None else None
    al = TAIL_SCALE_ALIGN_BYTES
    rows_total = max(1, int(prog.batch) * int(prog.m))
    cols_total = max(1, int(prog.n))
    total_lanes = rows_total * cols_total
    n_blks = (total_lanes + 63) // 64
    x0_ty = "uint8_t" if in0_info is not None else "int8_t"
    x1_ty = "uint8_t" if in1_info is not None else "int8_t"
    o_ty = "uint8_t" if out_info is not None else "int8_t"
    params: list[tuple[str, str, str]] = [(f"const {x0_ty}* __restrict__ X", "X", "ptr")]
    pbinds: list[tuple[str, str, str]] = [("X", "in_edge", "0")]
    if is_bin:
        params.append((f"const {x1_ty}* __restrict__ Y", "Y", "ptr"))
        pbinds.append(("Y", "in_edge", "1"))
    params.append((f"{o_ty}* __restrict__ O", "O", "ptr"))
    pbinds.append(("O", "out_edge", "0"))
    if is_res_add and k_hi > 0:
        params.extend([
            ("const float* __restrict__ A_hi", "A_hi", "ptr"),
            ("const float* __restrict__ B_hi", "B_hi", "ptr"),
            ("float* __restrict__ O_hi", "O_hi", "ptr"),
        ])
        pbinds.extend([("A_hi", "in_edge", "2"), ("B_hi", "in_edge", "3"), ("O_hi", "out_edge", "1")])
    params.extend([
        ("int32_t rows", "rows", "i32"),
        ("int32_t cols", "cols", "i32"),
        ("float scale_a", "scale_a", "f32"),
    ])
    if is_bin:
        params.append(("float scale_b", "scale_b", "f32"))
    params.extend([
        ("float scale_o", "scale_o", "f32"),
        ("float alpha", "alpha", "f32"),
        ("uint32_t prng_seed", "prng_seed", "u32"),
    ])
    if is_res_add and k_hi > 0:
        params.append(("int32_t k_hi", "k_hi", "i32"))
    body: list[str] = [
        "    const int64_t blk = static_cast<int64_t>(blockIdx.x);",
        "    const int32_t lane = static_cast<int32_t>(threadIdx.x);",
        "    const int64_t total_elems = static_cast<int64_t>(rows) * cols;",
        "    const int64_t blk_base = blk << 6;",
        "    if (blk_base >= total_elems) return;",
        "    const int64_t elem4 = blk_base + (static_cast<int64_t>(lane) << 2);",
        "    const int32_t rem4 = (elem4 < total_elems) ? (((total_elems - elem4) < 4) ? static_cast<int32_t>(total_elems - elem4) : 4) : 0;",
    ]
    if has_tail_in and in0_info is None:
        body.append(f"    const float* x_tail_sc = reinterpret_cast<const float*>(reinterpret_cast<const uint8_t*>(X) + {emit_tail_scale_offset_c_expr('total_elems', elem_bytes=1, align=al)});")
    if is_bin and has_tail_in and in1_info is None:
        body.append(f"    const float* y_tail_sc = reinterpret_cast<const float*>(reinterpret_cast<const uint8_t*>(Y) + {emit_tail_scale_offset_c_expr('total_elems', elem_bytes=1, align=al)});")
    if has_tail_out and out_info is None:
        body.append(f"    float* o_tail_sc = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(O) + {emit_tail_scale_offset_c_expr('total_elems', elem_bytes=1, align=al)});")
    if in0_info is not None:
        xd_e, xs_e = _page_slot_addr_expr("X", "blk", in0_info)
        body.extend([
            f"    const float sa = {xs_e};",
            f"    const uint32_t x4 = (lane < 16) ? {xd_e}[lane] : 0u;",
        ])
    elif has_tail_in:
        body.extend([
            "    const float sa = x_tail_sc[blk];",
            "    const uint32_t x4 = (lane < 16 && rem4 > 0) ? sm120_swar_load_u32(X + elem4, rem4) : 0u;",
        ])
    else:
        body.extend([
            "    const float sa = scale_a;",
            "    const uint32_t x4 = (lane < 16 && rem4 > 0) ? sm120_swar_load_u32(X + elem4, rem4) : 0u;",
        ])
    if is_bin:
        if in1_info is not None:
            yd_e, ys_e = _page_slot_addr_expr("Y", "blk", in1_info)
            body.extend([
                f"    const float sb = {ys_e};",
                f"    const uint32_t y4 = (lane < 16) ? {yd_e}[lane] : 0u;",
            ])
        elif has_tail_in:
            body.extend([
                "    const float sb = y_tail_sc[blk];",
                "    const uint32_t y4 = (lane < 16 && rem4 > 0) ? sm120_swar_load_u32(Y + elem4, rem4) : 0u;",
            ])
        else:
            body.extend([
                "    const float sb = scale_b;",
                "    const uint32_t y4 = (lane < 16 && rem4 > 0) ? sm120_swar_load_u32(Y + elem4, rem4) : 0u;",
            ])
    body.extend([
        "    uint32_t sa_m15; int32_t sa_e;",
        "    const bool sa_nz = sm120_swar_f32_decompose_q15(sa, sa_m15, sa_e);",
        "    uint32_t o4 = 0u;",
        "    float out_s = sa;",
    ])
    feat_tag = f"swar_{kind.value}"
    if kind == PointwiseKind.SILU:
        feat_tag = "prmt_even_residual_silu"
        body.extend([
            "    uint32_t inv_sa_m15 = 0x8000u; int32_t inv_sa_e = 0;",
            "    if (sa_nz) sm120_swar_recip_u64(static_cast<uint64_t>(sa_m15), sa_e - 15, inv_sa_m15, inv_sa_e);",
            "    if (lane < 16) o4 = sa_nz ? sm120_swar_silu_i8x4(x4, sa_m15, sa_e, inv_sa_m15, inv_sa_e) : 0u;",
            "    out_s = sa;",
        ])
    elif kind == PointwiseKind.SWIGLU:
        feat_tag = "prmt_even_residual_swiglu"
        body.extend([
            "    uint32_t inv_sa_m15 = 0x8000u; int32_t inv_sa_e = 0;",
            "    if (sa_nz) sm120_swar_recip_u64(static_cast<uint64_t>(sa_m15), sa_e - 15, inv_sa_m15, inv_sa_e);",
            "    uint32_t sb_m15; int32_t sb_e;",
            "    const bool sb_nz = sm120_swar_f32_decompose_q15(sb, sb_m15, sb_e);",
            "    const uint32_t s4 = (lane < 16 && sa_nz) ? sm120_swar_silu_i8x4(x4, sa_m15, sa_e, inv_sa_m15, inv_sa_e) : 0u;",
            "    int32_t p0 = 0, p1 = 0, p2 = 0, p3 = 0; uint32_t lmax = 0u;",
            "    if (lane < 16 && sa_nz && sb_nz) {",
            "        p0 = static_cast<int32_t>(static_cast<int8_t>(s4 & 0xFFu)) * static_cast<int32_t>(static_cast<int8_t>(y4 & 0xFFu));",
            "        p1 = static_cast<int32_t>(static_cast<int8_t>((s4 >> 8) & 0xFFu)) * static_cast<int32_t>(static_cast<int8_t>((y4 >> 8) & 0xFFu));",
            "        p2 = static_cast<int32_t>(static_cast<int8_t>((s4 >> 16) & 0xFFu)) * static_cast<int32_t>(static_cast<int8_t>((y4 >> 16) & 0xFFu));",
            "        p3 = static_cast<int32_t>(static_cast<int8_t>((s4 >> 24) & 0xFFu)) * static_cast<int32_t>(static_cast<int8_t>((y4 >> 24) & 0xFFu));",
            "        const uint32_t a0 = (p0 < 0) ? (0u - static_cast<uint32_t>(p0)) : static_cast<uint32_t>(p0);",
            "        const uint32_t a1 = (p1 < 0) ? (0u - static_cast<uint32_t>(p1)) : static_cast<uint32_t>(p1);",
            "        const uint32_t a2 = (p2 < 0) ? (0u - static_cast<uint32_t>(p2)) : static_cast<uint32_t>(p2);",
            "        const uint32_t a3 = (p3 < 0) ? (0u - static_cast<uint32_t>(p3)) : static_cast<uint32_t>(p3);",
            "        lmax = max(max(a0, a1), max(a2, a3));",
            "    }",
            "    uint32_t prod_m; int32_t prod_e;",
            "    sm120_swar_mul_q15(sa_m15, sa_e, sb_m15, sb_e, prod_m, prod_e);",
        ])
        if out_info is not None or has_tail_out:
            body.extend([
                "    const uint32_t bmax = sm120_swar_warp_max_u32(lmax);",
                "    const uint32_t sh = sm120_swar_min_shift_for_i8(bmax);",
                "    const uint32_t h0 = sm120_swar_hash32(prng_seed ^ static_cast<uint32_t>((blk << 4) + lane));",
                "    const uint32_t h1 = sm120_swar_hash32(h0 ^ 0xA5A5A5A5u);",
                "    if (lane < 16) o4 = (bmax > 0u) ? sm120_swar_sr_quant_i8x4(p0, p1, p2, p3, sh, h0, h1) : 0u;",
                "    out_s = (bmax > 0u) ? sm120_swar_u32_exp_to_f32(prod_m, prod_e - 15 + static_cast<int32_t>(sh)) : 0.0f;",
            ])
        else:
            body.extend([
                "    uint32_t so_m; int32_t so_e; uint32_t inv_so_m = 0x8000u; int32_t inv_so_e = 0;",
                "    if (sm120_swar_f32_decompose_q15(scale_o, so_m, so_e)) sm120_swar_recip_u64(static_cast<uint64_t>(so_m), so_e - 15, inv_so_m, inv_so_e);",
                "    uint32_t qm; int32_t qe; sm120_swar_mul_q15(prod_m, prod_e, inv_so_m, inv_so_e, qm, qe);",
                "    const int32_t qsh = 15 - qe;",
                "    if (lane < 16 && sa_nz && sb_nz) {",
                "        const int32_t pv[4] = {p0, p1, p2, p3};",
                "        #pragma unroll",
                "        for (int l = 0; l < 4; ++l) {",
                "            const uint32_t mag = (pv[l] < 0) ? (0u - static_cast<uint32_t>(pv[l])) : static_cast<uint32_t>(pv[l]);",
                "            uint32_t qv = 0u;",
                "            if (qsh <= 0) qv = (mag > 0u) ? 127u : 0u;",
                "            else if (qsh < 48) { const uint64_t t = (static_cast<uint64_t>(mag) * static_cast<uint64_t>(qm) + (1ull << (qsh - 1))) >> qsh; qv = (t > 127ull) ? 127u : static_cast<uint32_t>(t); }",
                "            const int32_t qi = (pv[l] < 0) ? -static_cast<int32_t>(qv) : static_cast<int32_t>(qv);",
                "            o4 |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi))) << (l * 8);",
                "        }",
                "    }",
                "    out_s = scale_o;",
            ])
    elif is_res_add:
        feat_tag = "swar_sr_residual_add"
        sub_sign = -1 if kind == PointwiseKind.SUB else 1
        use_alpha = kind == PointwiseKind.RES_SCALE
        body.extend([
            "    uint32_t sb_m15; int32_t sb_e;",
            "    bool sb_nz = sm120_swar_f32_decompose_q15(sb, sb_m15, sb_e);",
            f"    int32_t b_sgn = {sub_sign};",
        ])
        if use_alpha:
            body.extend([
                "    uint32_t al_m15; int32_t al_e;",
                "    if (sm120_swar_f32_decompose_q15(alpha, al_m15, al_e)) {",
                "        if ((__float_as_uint(alpha) & 0x80000000u) != 0u) b_sgn = -b_sgn;",
                "        sm120_swar_mul_q15(sb_m15, sb_e, al_m15, al_e, sb_m15, sb_e);",
                "    } else { sb_nz = false; sb_m15 = 0u; }",
            ])
        body.extend([
            "    const int32_t e_max = (sa_nz && sb_nz) ? ((sa_e > sb_e) ? sa_e : sb_e) : (sa_nz ? sa_e : sb_e);",
            "    const int32_t da = e_max - sa_e, db = e_max - sb_e;",
            "    const int32_t wa = (sa_nz && da >= 0 && da < 16) ? static_cast<int32_t>((sa_m15 >> 8) >> da) : 0;",
            "    const int32_t wb = (sb_nz && db >= 0 && db < 16) ? (b_sgn * static_cast<int32_t>((sb_m15 >> 8) >> db)) : 0;",
            "    int32_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0; uint32_t lmax = 0u;",
            "    if (lane < 16) {",
            "        acc0 = static_cast<int32_t>(static_cast<int8_t>(x4 & 0xFFu)) * wa + static_cast<int32_t>(static_cast<int8_t>(y4 & 0xFFu)) * wb;",
            "        acc1 = static_cast<int32_t>(static_cast<int8_t>((x4 >> 8) & 0xFFu)) * wa + static_cast<int32_t>(static_cast<int8_t>((y4 >> 8) & 0xFFu)) * wb;",
            "        acc2 = static_cast<int32_t>(static_cast<int8_t>((x4 >> 16) & 0xFFu)) * wa + static_cast<int32_t>(static_cast<int8_t>((y4 >> 16) & 0xFFu)) * wb;",
            "        acc3 = static_cast<int32_t>(static_cast<int8_t>((x4 >> 24) & 0xFFu)) * wa + static_cast<int32_t>(static_cast<int8_t>((y4 >> 24) & 0xFFu)) * wb;",
            "        const uint32_t a0 = (acc0 < 0) ? (0u - static_cast<uint32_t>(acc0)) : static_cast<uint32_t>(acc0);",
            "        const uint32_t a1 = (acc1 < 0) ? (0u - static_cast<uint32_t>(acc1)) : static_cast<uint32_t>(acc1);",
            "        const uint32_t a2 = (acc2 < 0) ? (0u - static_cast<uint32_t>(acc2)) : static_cast<uint32_t>(acc2);",
            "        const uint32_t a3 = (acc3 < 0) ? (0u - static_cast<uint32_t>(acc3)) : static_cast<uint32_t>(acc3);",
            "        lmax = max(max(a0, a1), max(a2, a3));",
            "    }",
            "    const uint32_t h0 = sm120_swar_hash32(prng_seed ^ (static_cast<uint32_t>((blk << 4) + lane) * 0x9E3779B9u));",
            "    const uint32_t h1 = sm120_swar_hash32(h0 ^ 0xA5A5A5A5u);",
        ])
        if out_info is not None or has_tail_out:
            body.extend([
                "    const uint32_t bmax = sm120_swar_warp_max_u32(lmax);",
                "    const uint32_t sh = sm120_swar_min_shift_for_i8(bmax);",
                "    if (lane < 16) o4 = (bmax > 0u) ? sm120_swar_sr_quant_i8x4(acc0, acc1, acc2, acc3, sh, h0, h1) : 0u;",
                "    out_s = (bmax > 0u) ? sm120_swar_u32_exp_to_f32(1u, e_max - 7 + static_cast<int32_t>(sh)) : 0.0f;",
            ])
        else:
            body.extend([
                "    uint32_t so_m; int32_t so_e; uint32_t inv_so_m = 0x8000u; int32_t inv_so_e = 0;",
                "    if (sm120_swar_f32_decompose_q15(scale_o, so_m, so_e)) sm120_swar_recip_u64(static_cast<uint64_t>(so_m), so_e - 15, inv_so_m, inv_so_e);",
                "    const int32_t sh_fixed = 22 - (e_max + inv_so_e);",
                "    if (lane < 16) {",
                "        const int32_t vs[4] = {acc0, acc1, acc2, acc3};",
                "        const uint32_t rs[4] = {h0 & 0xFFFFu, h0 >> 16, h1 & 0xFFFFu, h1 >> 16};",
                "        #pragma unroll",
                "        for (int l = 0; l < 4; ++l) {",
                "            const uint32_t mag = (vs[l] < 0) ? (0u - static_cast<uint32_t>(vs[l])) : static_cast<uint32_t>(vs[l]);",
                "            uint32_t qm = 0u;",
                "            if (sh_fixed <= 0) qm = (mag > 0u) ? 127u : 0u;",
                "            else if (sh_fixed < 48) {",
                "                const uint64_t prod = static_cast<uint64_t>(mag) * static_cast<uint64_t>(inv_so_m);",
                "                const uint64_t dith = (sh_fixed >= 16) ? (static_cast<uint64_t>(rs[l]) << (sh_fixed - 16)) : (static_cast<uint64_t>(rs[l]) & ((1ull << sh_fixed) - 1ull));",
                "                const uint64_t qv = (prod + dith) >> sh_fixed;",
                "                qm = (qv > 127ull) ? 127u : static_cast<uint32_t>(qv);",
                "            }",
                "            const int32_t qi = (vs[l] < 0) ? -static_cast<int32_t>(qm) : static_cast<int32_t>(qm);",
                "            o4 |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi))) << (l * 8);",
                "        }",
                "    }",
                "    out_s = scale_o;",
            ])
        if k_hi > 0:
            body.extend([
                "    if (A_hi != nullptr && B_hi != nullptr && O_hi != nullptr) {",
                "        for (int64_t r = blk; r < static_cast<int64_t>(rows); r += static_cast<int64_t>(gridDim.x)) {",
                "            for (int32_t j = lane; j < k_hi; j += 32) {",
                "                const int64_t hi_i = r * k_hi + j;",
                f"                O_hi[hi_i] = A_hi[hi_i] + ({'alpha * ' if use_alpha else ('-' if sub_sign < 0 else '')}B_hi[hi_i]);",
                "            }",
                "        }",
                "    }",
            ])
    elif kind == PointwiseKind.RELU:
        body.append("    if (lane < 16) { uint32_t r4, a4; sm120_swar_abs_relu_i8x4(x4, r4, a4); o4 = r4; }")
    elif kind == PointwiseKind.ABS:
        body.extend([
            "    if (lane < 16) {",
            "        uint32_t r4, a4; sm120_swar_abs_relu_i8x4(x4, r4, a4);",
            "        const uint32_t hi80 = a4 & 0x80808080u;",
            "        o4 = a4 - (hi80 >> 7);",
            "    }",
        ])
    elif kind == PointwiseKind.NEG:
        body.extend([
            "    if (lane < 16) {",
            "        #pragma unroll",
            "        for (int l = 0; l < 4; ++l) {",
            "            int32_t v = -static_cast<int32_t>(static_cast<int8_t>((x4 >> (l * 8)) & 0xFFu));",
            "            if (v > 127) v = 127;",
            "            o4 |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(v))) << (l * 8);",
            "        }",
            "    }",
        ])
    elif kind in (PointwiseKind.COPY, PointwiseKind.CAST, PointwiseKind.ELEMENTWISE, PointwiseKind.POINTWISE):
        body.append("    if (lane < 16) o4 = x4;")
    elif kind == PointwiseKind.SCALE:
        body.extend([
            "    if (lane < 16) o4 = x4;",
            "    uint32_t al_m15; int32_t al_e;",
            "    if (sm120_swar_f32_decompose_q15(alpha, al_m15, al_e)) {",
            "        uint32_t om; int32_t oe; sm120_swar_mul_q15(sa_m15, sa_e, al_m15, al_e, om, oe);",
            "        out_s = sm120_swar_u32_exp_to_f32(om, oe - 15);",
            "    } else { o4 = 0u; out_s = 0.0f; }",
        ])
    elif kind == PointwiseKind.MUL:
        body.extend([
            "    uint32_t sb_m15; int32_t sb_e;",
            "    const bool sb_nz = sm120_swar_f32_decompose_q15(sb, sb_m15, sb_e);",
            "    int32_t p0 = 0, p1 = 0, p2 = 0, p3 = 0; uint32_t lmax = 0u;",
            "    if (lane < 16 && sa_nz && sb_nz) {",
            "        p0 = static_cast<int32_t>(static_cast<int8_t>(x4 & 0xFFu)) * static_cast<int32_t>(static_cast<int8_t>(y4 & 0xFFu));",
            "        p1 = static_cast<int32_t>(static_cast<int8_t>((x4 >> 8) & 0xFFu)) * static_cast<int32_t>(static_cast<int8_t>((y4 >> 8) & 0xFFu));",
            "        p2 = static_cast<int32_t>(static_cast<int8_t>((x4 >> 16) & 0xFFu)) * static_cast<int32_t>(static_cast<int8_t>((y4 >> 16) & 0xFFu));",
            "        p3 = static_cast<int32_t>(static_cast<int8_t>((x4 >> 24) & 0xFFu)) * static_cast<int32_t>(static_cast<int8_t>((y4 >> 24) & 0xFFu));",
            "        lmax = max(max((p0 < 0 ? 0u - static_cast<uint32_t>(p0) : static_cast<uint32_t>(p0)), (p1 < 0 ? 0u - static_cast<uint32_t>(p1) : static_cast<uint32_t>(p1))), max((p2 < 0 ? 0u - static_cast<uint32_t>(p2) : static_cast<uint32_t>(p2)), (p3 < 0 ? 0u - static_cast<uint32_t>(p3) : static_cast<uint32_t>(p3))));",
            "    }",
            "    const uint32_t bmax = sm120_swar_warp_max_u32(lmax);",
            "    const uint32_t sh = sm120_swar_min_shift_for_i8(bmax);",
            "    const uint32_t h0 = sm120_swar_hash32(prng_seed ^ static_cast<uint32_t>((blk << 4) + lane));",
            "    const uint32_t h1 = sm120_swar_hash32(h0 ^ 0xA5A5A5A5u);",
            "    if (lane < 16) o4 = (bmax > 0u) ? sm120_swar_sr_quant_i8x4(p0, p1, p2, p3, sh, h0, h1) : 0u;",
            "    uint32_t pm; int32_t pe; sm120_swar_mul_q15(sa_m15, sa_e, sb_m15, sb_e, pm, pe);",
            "    out_s = (bmax > 0u) ? sm120_swar_u32_exp_to_f32(pm, pe - 15 + static_cast<int32_t>(sh)) : 0.0f;",
        ])
    else:  # MAX / MIN
        cmp_op = ">" if kind == PointwiseKind.MAX else "<"
        body.extend([
            "    uint32_t sb_m15; int32_t sb_e;",
            "    const bool sb_nz = sm120_swar_f32_decompose_q15(sb, sb_m15, sb_e);",
            "    const int32_t e_max = (sa_nz && sb_nz) ? ((sa_e > sb_e) ? sa_e : sb_e) : (sa_nz ? sa_e : sb_e);",
            "    const int32_t da = e_max - sa_e, db = e_max - sb_e;",
            "    const int32_t wa = (sa_nz && da >= 0 && da < 16) ? static_cast<int32_t>((sa_m15 >> 8) >> da) : 0;",
            "    const int32_t wb = (sb_nz && db >= 0 && db < 16) ? static_cast<int32_t>((sb_m15 >> 8) >> db) : 0;",
            "    int32_t r0 = 0, r1 = 0, r2 = 0, r3 = 0; uint32_t lmax = 0u;",
            "    if (lane < 16) {",
            "        int32_t res[4];",
            "        #pragma unroll",
            "        for (int l = 0; l < 4; ++l) {",
            "            const int32_t va = static_cast<int32_t>(static_cast<int8_t>((x4 >> (l * 8)) & 0xFFu)) * wa;",
            "            const int32_t vb = static_cast<int32_t>(static_cast<int8_t>((y4 >> (l * 8)) & 0xFFu)) * wb;",
            f"            res[l] = (va {cmp_op} vb) ? va : vb;",
            "            const uint32_t a = (res[l] < 0) ? (0u - static_cast<uint32_t>(res[l])) : static_cast<uint32_t>(res[l]);",
            "            if (a > lmax) lmax = a;",
            "        }",
            "        r0 = res[0]; r1 = res[1]; r2 = res[2]; r3 = res[3];",
            "    }",
            "    const uint32_t bmax = sm120_swar_warp_max_u32(lmax);",
            "    const uint32_t sh = sm120_swar_min_shift_for_i8(bmax);",
            "    const uint32_t h0 = sm120_swar_hash32(prng_seed ^ static_cast<uint32_t>((blk << 4) + lane));",
            "    const uint32_t h1 = sm120_swar_hash32(h0 ^ 0xA5A5A5A5u);",
            "    if (lane < 16) o4 = (bmax > 0u) ? sm120_swar_sr_quant_i8x4(r0, r1, r2, r3, sh, h0, h1) : 0u;",
            "    out_s = (bmax > 0u) ? sm120_swar_u32_exp_to_f32(1u, e_max - 7 + static_cast<int32_t>(sh)) : 0.0f;",
        ])
    if out_info is not None:
        od_e, os_e = _page_slot_addr_expr_mut("O", "blk", out_info)
        body.extend([
            f"    if (lane < 16) {od_e}[lane] = o4;",
            f"    if (lane == 0) {os_e} = out_s;",
        ])
        if out_info.has_outliers and in0_info is not None and in0_info.has_outliers:
            o_pg = f"(O + (static_cast<size_t>(blk) / {out_info.bpp}u) * {out_info.page_bytes}u)"
            o_sl = f"(static_cast<uint32_t>(blk) % {out_info.bpp}u)"
            a_pg = f"(X + (static_cast<size_t>(blk) / {in0_info.bpp}u) * {in0_info.page_bytes}u)"
            a_sl = f"(static_cast<uint32_t>(blk) % {in0_info.bpp}u)"
            k_sp = min(out_info.sp_idx_bb, in0_info.sp_idx_bb)
            if is_res_add and in1_info is not None and in1_info.has_outliers:
                b_pg = f"(Y + (static_cast<size_t>(blk) / {in1_info.bpp}u) * {in1_info.page_bytes}u)"
                b_sl = f"(static_cast<uint32_t>(blk) % {in1_info.bpp}u)"
                body.extend([
                    f"    if (lane < {k_sp}) {{",
                    f"        const uint8_t ia = ({a_pg} + {in0_info.sp_idx_off}u + {a_sl} * {in0_info.sp_idx_bb}u)[lane];",
                    f"        const uint16_t va = reinterpret_cast<const uint16_t*>({a_pg} + {in0_info.sp_val_off}u + {a_sl} * {in0_info.sp_val_bb}u)[lane];",
                    f"        const uint8_t ib = ({b_pg} + {in1_info.sp_idx_off}u + {b_sl} * {in1_info.sp_idx_bb}u)[lane];",
                    f"        const uint16_t vb = reinterpret_cast<const uint16_t*>({b_pg} + {in1_info.sp_val_off}u + {b_sl} * {in1_info.sp_val_bb}u)[lane];",
                    f"        ({o_pg} + {out_info.sp_idx_off}u + {o_sl} * {out_info.sp_idx_bb}u)[lane] = ia;",
                    f"        reinterpret_cast<uint16_t*>({o_pg} + {out_info.sp_val_off}u + {o_sl} * {out_info.sp_val_bb}u)[lane] = (ia == ib) ? sm120_swar_add_bf16_bits(va, vb) : va;",
                    "    }",
                ])
            else:
                body.extend([
                    f"    if (lane < {k_sp}) {{",
                    f"        ({o_pg} + {out_info.sp_idx_off}u + {o_sl} * {out_info.sp_idx_bb}u)[lane] = ({a_pg} + {in0_info.sp_idx_off}u + {a_sl} * {in0_info.sp_idx_bb}u)[lane];",
                    f"        reinterpret_cast<uint16_t*>({o_pg} + {out_info.sp_val_off}u + {o_sl} * {out_info.sp_val_bb}u)[lane] = reinterpret_cast<const uint16_t*>({a_pg} + {in0_info.sp_val_off}u + {a_sl} * {in0_info.sp_val_bb}u)[lane];",
                    "    }",
                ])
    else:
        body.append("    (void)out_s;")
        body.append("    if (lane < 16 && rem4 > 0) sm120_swar_store_u32(O + elem4, o4, rem4);")
        if has_tail_out:
            body.append("    if (lane == 0) o_tail_sc[blk] = out_s;")
    role = StageRole.POINTWISE if isinstance(prog.op, PointwiseOp) else StageRole.REPR_CONVERT
    return _emit_kernel(
        kernel_name=kernel_name, params=params, body_stmts=body, program_kind=prog.kind,
        monoid_kind=prog.monoid.combine_kind, epilogue_ops=ep_ops, default_block=(_SM120_WARP_SIZE, 1, 1),
        smem_bytes=0, features=["swar_i8", feat_tag, "zero_i2f", *(["codec_page"] if (in0_info or out_info) else [])],
        stage_role=role, output_param_names=("O", *(["O_hi"] if (is_res_add and k_hi > 0) else [])),
        extra_helpers=(_SM120_SWAR_I8_HELPERS,), transfer_mode=transfer_mode,
        launch_grid=(max(1, n_blks), 1, 1), ptr_bindings=tuple(pbinds),
    )


def _emit_swar_i8_page_contract_kernel(
    prog: TileMonoidProgram, ep_ops: tuple[EpilogueOp, ...], kernel_name: str, transfer_mode: str, *,
    plan: ParetoTilePlan | None = None,
) -> Sm120JitKernelSource:
    """Emit SM120 Tier-2 4x_i8 SWAR dp4a ContractOp kernel directly on INT8 CodecPages (zero I2F)."""
    spec = prog.page_map
    assert spec is not None
    in0_p = spec.inputs[0][2] if len(spec.inputs) >= 1 else None
    in1_p = spec.inputs[1][2] if len(spec.inputs) >= 2 else None
    out_p = spec.output
    a_info = _inspect_int8_page(in0_p) if in0_p is not None else None
    b_info = _inspect_int8_page(in1_p) if in1_p is not None else None
    o_info = _inspect_int8_page(out_p) if out_p is not None else None
    a_ty = "uint8_t" if a_info is not None else "int8_t"
    b_ty = "uint8_t" if b_info is not None else "int8_t"
    o_ty = "uint8_t" if o_info is not None else "int8_t"
    meta = dict(prog.metadata)
    use_dyadic = (o_info is None) or ("dyadic_m" in meta) or ("dyadic_shift" in meta)
    params = [
        (f"const {a_ty}* __restrict__ A", "A", "ptr"),
        (f"const {b_ty}* __restrict__ B", "B", "ptr"),
        (f"{o_ty}* __restrict__ O", "O", "ptr"),
        ("int32_t M", "M", "i32"),
        ("int32_t N", "N", "i32"),
        ("int32_t K", "K", "i32"),
        *( [("int32_t dyadic_m", "dyadic_m", "i32"), ("int32_t dyadic_shift", "dyadic_shift", "i32")] if use_dyadic else [] ),
        ("uint32_t prng_seed", "prng_seed", "u32"),
        ("float scale_a", "scale_a", "f32"),
        ("float scale_b", "scale_b", "f32"),
    ]
    a_load = (
        f"const uint32_t a4 = {_page_slot_addr_expr('A', 'a_blk', a_info)[0]}[k4]; const float sa = {_page_slot_addr_expr('A', 'a_blk', a_info)[1]};"
        if a_info is not None else
        "const uint32_t a4 = sm120_swar_load_u32(A + static_cast<int64_t>(row) * K + (kb << 6) + (k4 << 2), K - ((kb << 6) + (k4 << 2))); const float sa = scale_a;"
    )
    b_load = (
        f"const uint32_t b4 = {_page_slot_addr_expr('B', 'b_blk', b_info)[0]}[k4]; const float sb = {_page_slot_addr_expr('B', 'b_blk', b_info)[1]};"
        if b_info is not None else
        "const uint32_t b4 = sm120_swar_load_u32(B + static_cast<int64_t>(col) * K + (kb << 6) + (k4 << 2), K - ((kb << 6) + (k4 << 2))); const float sb = scale_b;"
    )
    body = [
        "    const int32_t row = static_cast<int32_t>(blockIdx.y);",
        "    const int32_t n_blk = static_cast<int32_t>(blockIdx.x);",
        "    const int32_t lane = static_cast<int32_t>(threadIdx.x);",
        "    const int32_t n_blks_k = (K + 63) >> 6, n_blks_n = (N + 63) >> 6;",
        "    if (row >= M || n_blk >= n_blks_n) return;",
        "    int32_t acc_pair[2] = {0, 0};",
        "    int32_t acc_e[2] = {-126, -126};",
        "    for (int32_t kb = 0; kb < n_blks_k; ++kb) {",
        "        const int64_t a_blk = static_cast<int64_t>(row) * n_blks_k + kb;",
        "        const int32_t col0 = (n_blk << 6) + (lane << 1);",
        "        #pragma unroll",
        "        for (int p = 0; p < 2; ++p) {",
        "            const int32_t col = col0 + p;",
        "            if (col < N) {",
        "                const int64_t b_blk = static_cast<int64_t>(col) * n_blks_k + kb;",
        "                int32_t dot = 0;",
        "                uint32_t sam = 0x8000u, sbm = 0x8000u; int32_t sae = 0, sbe = 0;",
        "                #pragma unroll",
        "                for (int32_t k4 = 0; k4 < 16; ++k4) {",
        "                    if ((kb << 6) + (k4 << 2) < K) {",
        f"                        {a_load}",
        f"                        {b_load}",
        "                        dot = sm120_swar_dp4a_s8(a4, b4, dot);",
        "                        if (k4 == 0) { sm120_swar_f32_decompose_q15(sa, sam, sae); sm120_swar_f32_decompose_q15(sb, sbm, sbe); }",
        "                    }",
        "                }",
        "                uint32_t pm; int32_t pe; sm120_swar_mul_q15(sam, sae, sbm, sbe, pm, pe);",
        "                const int32_t term = static_cast<int32_t>((static_cast<int64_t>(dot) * static_cast<int64_t>(pm >> 7)) >> 8);",
        "                if (acc_pair[p] == 0) { acc_pair[p] = term; acc_e[p] = pe; }",
        "                else if (term != 0) {",
        "                    if (pe > acc_e[p]) {",
        "                        const int32_t sh_d = pe - acc_e[p];",
        "                        acc_pair[p] = ((sh_d < 31) ? (acc_pair[p] >> sh_d) : 0) + term;",
        "                        acc_e[p] = pe;",
        "                    } else {",
        "                        const int32_t sh_d = acc_e[p] - pe;",
        "                        acc_pair[p] += (sh_d < 31) ? (term >> sh_d) : 0;",
        "                    }",
        "                }",
        "            }",
        "        }",
        "    }",
        "    const int32_t blk_emax = sm120_swar_warp_max_i32(max(acc_e[0], acc_e[1]));",
        "    #pragma unroll",
        "    for (int p = 0; p < 2; ++p) {",
        "        const int32_t sh_a = blk_emax - acc_e[p];",
        "        acc_pair[p] = (sh_a >= 0 && sh_a < 31) ? (acc_pair[p] >> sh_a) : 0;",
        "    }",
        "    const int32_t row_emax = blk_emax;",
        "    const int64_t o_blk = static_cast<int64_t>(row) * n_blks_n + n_blk;",
        "    uint32_t lmax = max((acc_pair[0] < 0 ? 0u - static_cast<uint32_t>(acc_pair[0]) : static_cast<uint32_t>(acc_pair[0])), (acc_pair[1] < 0 ? 0u - static_cast<uint32_t>(acc_pair[1]) : static_cast<uint32_t>(acc_pair[1])));",
        "    const uint32_t bmax = sm120_swar_warp_max_u32(lmax);",
        *(["    const uint32_t sh = (dyadic_m > 0) ? static_cast<uint32_t>(max(0, dyadic_shift)) : sm120_swar_min_shift_for_i8(bmax);"] if use_dyadic else ["    const uint32_t sh = sm120_swar_min_shift_for_i8(bmax);"]),
        "    const uint32_t h0 = sm120_swar_hash32(prng_seed ^ static_cast<uint32_t>((o_blk << 5) + lane));",
        "    int8_t q_out[2] = {0, 0};",
        "    #pragma unroll",
        "    for (int p = 0; p < 2; ++p) {",
        *(["        int64_t v = (dyadic_m > 0) ? (static_cast<int64_t>(acc_pair[p]) * static_cast<int64_t>(dyadic_m)) : static_cast<int64_t>(acc_pair[p]);"] if use_dyadic else ["        int64_t v = static_cast<int64_t>(acc_pair[p]);"]),
        "        const uint64_t mag = (v < 0) ? (0ull - static_cast<uint64_t>(v)) : static_cast<uint64_t>(v);",
        "        const uint32_t r = (p == 0) ? (h0 & 0xFFFFu) : (h0 >> 16);",
        "        const uint64_t mask = (sh == 0u) ? 0ull : ((sh >= 16u) ? 0xFFFFull : ((1ull << sh) - 1ull));",
        "        uint64_t qm = (sh == 0u) ? mag : ((mag + (static_cast<uint64_t>(r) & mask)) >> sh);",
        "        if (qm > 127ull) qm = 127ull;",
        "        q_out[p] = static_cast<int8_t>((v < 0) ? -static_cast<int32_t>(qm) : static_cast<int32_t>(qm));",
        "    }",
    ]
    if o_info is not None:
        od_e, os_e = _page_slot_addr_expr_mut("O", "o_blk", o_info)
        body.extend([
            f"    reinterpret_cast<int8_t*>({od_e})[lane * 2 + 0] = q_out[0];",
            f"    reinterpret_cast<int8_t*>({od_e})[lane * 2 + 1] = q_out[1];",
            f"    if (lane == 0) {os_e} = (bmax > 0u) ? sm120_swar_u32_exp_to_f32(1u, row_emax + static_cast<int32_t>(sh)) : 0.0f;",
        ])
    else:
        body.extend([
            "    const int32_t col0 = (n_blk << 6) + (lane << 1);",
            "    if (col0 < N) O[static_cast<int64_t>(row) * N + col0] = q_out[0];",
            "    if (col0 + 1 < N) O[static_cast<int64_t>(row) * N + col0 + 1] = q_out[1];",
        ])
    m_dim, n_dim = max(1, int(prog.batch) * int(prog.m)), max(1, int(prog.n))
    return _emit_kernel(
        kernel_name=kernel_name, params=params, body_stmts=body, program_kind=prog.kind,
        monoid_kind=prog.monoid.combine_kind, epilogue_ops=ep_ops, default_block=(_SM120_WARP_SIZE, 1, 1),
        smem_bytes=0, features=["swar_i8", "codec_page", "dp4a_page_contract", "zero_i2f"],
        stage_role=StageRole.TC_GEMM, output_param_names=("O",), extra_helpers=(_SM120_SWAR_I8_HELPERS,),
        transfer_mode=transfer_mode, launch_grid=((n_dim + 63) // 64, m_dim, 1),
        ptr_bindings=(("A", "in_edge", "0"), ("B", "in_edge", "1"), ("O", "out_edge", "0")),
    )


def _emit_swar_i8_page_stream2c_kernel(
    prog: TileMonoidProgram, ep_ops: tuple[EpilogueOp, ...], kernel_name: str, transfer_mode: str, *,
    plan: ParetoTilePlan | None = None,
) -> Sm120JitKernelSource:
    """Emit SM120 Tier-2 4x_i8 SWAR Stream2COp kernel (dp4a QK^T + Q5.2->E5M2 Softmax + dp4a PV) on INT8 CodecPages."""
    spec = prog.page_map
    assert spec is not None
    q_p = spec.inputs[0][2] if len(spec.inputs) >= 1 else None
    k_p = spec.inputs[1][2] if len(spec.inputs) >= 2 else None
    v_p = spec.inputs[2][2] if len(spec.inputs) >= 3 else None
    o_p = spec.output
    q_info = _inspect_int8_page(q_p) if q_p is not None else None
    k_info = _inspect_int8_page(k_p) if k_p is not None else None
    v_info = _inspect_int8_page(v_p) if v_p is not None else None
    o_info = _inspect_int8_page(o_p) if o_p is not None else None
    q_ty = "uint8_t" if q_info is not None else "int8_t"
    k_ty = "uint8_t" if k_info is not None else "int8_t"
    v_ty = "uint8_t" if v_info is not None else "int8_t"
    o_ty = "uint8_t" if o_info is not None else "int8_t"
    params = [
        (f"const {q_ty}* __restrict__ Q", "Q", "ptr"),
        (f"const {k_ty}* __restrict__ K", "K", "ptr"),
        (f"const {v_ty}* __restrict__ V", "V", "ptr"),
        (f"{o_ty}* __restrict__ O", "O", "ptr"),
        ("int32_t B", "B", "i32"),
        ("int32_t M", "M", "i32"),
        ("int32_t KV", "KV", "i32"),
        ("int32_t Dk", "Dk", "i32"),
        ("int32_t Dv", "Dv", "i32"),
        ("float scale", "scale", "f32"),
        ("float scale_a", "scale_a", "f32"),
        ("uint32_t prng_seed", "prng_seed", "u32"),
    ]
    q_load = (
        f"const uint32_t q4 = {_page_slot_addr_expr('Q', 'q_blk', q_info)[0]}[d4]; const float sq = {_page_slot_addr_expr('Q', 'q_blk', q_info)[1]};"
        if q_info is not None else
        "const uint32_t q4 = sm120_swar_load_u32(Q + (static_cast<int64_t>(b) * M + q_row) * Dk + (db << 6) + (d4 << 2), Dk - ((db << 6) + (d4 << 2))); const float sq = scale_a;"
    )
    k_load = (
        f"const uint32_t k4 = {_page_slot_addr_expr('K', 'k_blk', k_info)[0]}[d4]; const float sk = {_page_slot_addr_expr('K', 'k_blk', k_info)[1]};"
        if k_info is not None else
        "const uint32_t k4 = sm120_swar_load_u32(K + (static_cast<int64_t>(b) * KV + kv_row) * Dk + (db << 6) + (d4 << 2), Dk - ((db << 6) + (d4 << 2))); const float sk = scale_a;"
    )
    v_load = (
        f"const int8_t v_el = reinterpret_cast<const int8_t*>({_page_slot_addr_expr('V', 'v_blk', v_info)[0]})[d_in]; const float sv = {_page_slot_addr_expr('V', 'v_blk', v_info)[1]};"
        if v_info is not None else
        "const int8_t v_el = V[(static_cast<int64_t>(b) * KV + kv_row) * Dv + d_col]; const float sv = scale_a;"
    )
    body = [
        "    const int32_t q_row = static_cast<int32_t>(blockIdx.x), b = static_cast<int32_t>(blockIdx.y), lane = static_cast<int32_t>(threadIdx.x);",
        "    if (b >= B || q_row >= M) return;",
        "    const int32_t dk_blks = (Dk + 63) >> 6, dv_blks = (Dv + 63) >> 6;",
        "    uint32_t sc_m15; int32_t sc_e;",
        "    if (!sm120_swar_f32_decompose_q15(scale, sc_m15, sc_e)) { sc_m15 = 0x8000u; sc_e = 0; }",
        "    uint32_t l2e_m15; int32_t l2e_e;",
        "    sm120_swar_mul_q15(sc_m15, sc_e, 47274u, 0, l2e_m15, l2e_e);",
        "    int32_t max_score = -2147483647;",
        "    for (int32_t kv_row = 0; kv_row < KV; ++kv_row) {",
        "        int32_t dot = 0;",
        "        for (int32_t db = 0; db < dk_blks; ++db) {",
        "            const int64_t q_blk = (static_cast<int64_t>(b) * M + q_row) * dk_blks + db;",
        "            const int64_t k_blk = (static_cast<int64_t>(b) * KV + kv_row) * dk_blks + db;",
        "            if (lane < 16 && (db << 6) + (lane << 2) < Dk) {",
        "                const int32_t d4 = lane;",
        f"                {q_load}",
        f"                {k_load}",
        "                (void)sq; (void)sk;",
        "                dot = sm120_swar_dp4a_s8(q4, k4, dot);",
        "            }",
        "        }",
        "        dot = sm120_swar_warp_sum_i32(dot);",
        "        if (dot > max_score) max_score = dot;",
        "    }",
        "    for (int32_t vb = 0; vb < dv_blks; ++vb) {",
        "        int64_t acc_pair[2] = {0LL, 0LL};",
        "        uint64_t w_sum = 0ull;",
        "        float last_sv = scale_a;",
        "        for (int32_t kv_row = 0; kv_row < KV; ++kv_row) {",
        "            int32_t dot = 0;",
        "            float sq0 = scale_a, sk0 = scale_a;",
        "            for (int32_t db = 0; db < dk_blks; ++db) {",
        "                const int64_t q_blk = (static_cast<int64_t>(b) * M + q_row) * dk_blks + db;",
        "                const int64_t k_blk = (static_cast<int64_t>(b) * KV + kv_row) * dk_blks + db;",
        "                if (lane < 16 && (db << 6) + (lane << 2) < Dk) {",
        "                    const int32_t d4 = lane;",
        f"                    {q_load}",
        f"                    {k_load}",
        "                    if (db == 0 && lane == 0) { sq0 = sq; sk0 = sk; }",
        "                    dot = sm120_swar_dp4a_s8(q4, k4, dot);",
        "                }",
        "            }",
        "            dot = sm120_swar_warp_sum_i32(dot);",
        "            sq0 = __shfl_sync(0xFFFFFFFFu, sq0, 0); sk0 = __shfl_sync(0xFFFFFFFFu, sk0, 0);",
        "            uint32_t sqm, skm, qkm; int32_t sqe, ske, qke;",
        "            sm120_swar_f32_decompose_q15(sq0, sqm, sqe); sm120_swar_f32_decompose_q15(sk0, skm, ske);",
        "            sm120_swar_mul_q15(sqm, sqe, skm, ske, qkm, qke);",
        "            uint32_t tot_m; int32_t tot_e; sm120_swar_mul_q15(qkm, qke, l2e_m15, l2e_e, tot_m, tot_e);",
        "            const int32_t q52_sh = 13 - tot_e;",
        "            const uint32_t diff = static_cast<uint32_t>(max_score - dot);",
        "            uint32_t u52 = 60u;",
        "            if (q52_sh <= 0) u52 = (diff == 0u) ? 0u : 60u;",
        "            else if (q52_sh < 40) { const uint64_t t = (static_cast<uint64_t>(diff) * static_cast<uint64_t>(tot_m) + (1ull << (q52_sh - 1))) >> q52_sh; u52 = (t > 60ull) ? 60u : static_cast<uint32_t>(t); }",
        "            else u52 = 0u;",
        "            const uint32_t e5m2 = sm120_swar_e5m2_from_q52_4x(u52) & 0xFFu;",
        "            const uint32_t w_q16 = sm120_swar_e5m2_to_q16(e5m2);",
        "            w_sum += static_cast<uint64_t>(w_q16);",
        "            const int64_t v_blk = (static_cast<int64_t>(b) * KV + kv_row) * dv_blks + vb;",
        "            #pragma unroll",
        "            for (int p = 0; p < 2; ++p) {",
        "                const int32_t d_in = (lane << 1) + p;",
        "                const int32_t d_col = (vb << 6) + d_in;",
        "                if (d_col < Dv) {",
        f"                    {v_load}",
        "                    last_sv = sv;",
        "                    acc_pair[p] += static_cast<int64_t>(w_q16) * static_cast<int64_t>(v_el);",
        "                }",
        "            }",
        "        }",
        "        uint32_t inv_m15; int32_t inv_e;",
        "        sm120_swar_recip_u64(w_sum > 0ull ? w_sum : 1ull, 0, inv_m15, inv_e);",
        "        const int32_t nsh = 15 - inv_e;",
        "        int8_t q_out[2] = {0, 0};",
        "        #pragma unroll",
        "        for (int p = 0; p < 2; ++p) {",
        "            const uint64_t mag = (acc_pair[p] < 0LL) ? (0ull - static_cast<uint64_t>(acc_pair[p])) : static_cast<uint64_t>(acc_pair[p]);",
        "            uint64_t qm = 0ull;",
        "            if (nsh <= 0) qm = (mag > 0ull) ? 127ull : 0ull;",
        "            else if (nsh < 56) qm = (mag * static_cast<uint64_t>(inv_m15) + (1ull << (nsh - 1))) >> nsh;",
        "            if (qm > 127ull) qm = 127ull;",
        "            q_out[p] = static_cast<int8_t>((acc_pair[p] < 0LL) ? -static_cast<int32_t>(qm) : static_cast<int32_t>(qm));",
        "        }",
        "        const int64_t o_blk = (static_cast<int64_t>(b) * M + q_row) * dv_blks + vb;",
    ]
    if o_info is not None:
        od_e, os_e = _page_slot_addr_expr_mut("O", "o_blk", o_info)
        body.extend([
            f"        reinterpret_cast<int8_t*>({od_e})[lane * 2 + 0] = q_out[0];",
            f"        reinterpret_cast<int8_t*>({od_e})[lane * 2 + 1] = q_out[1];",
            f"        if (lane == 0) {os_e} = last_sv;",
        ])
    else:
        body.extend([
            "        (void)last_sv;",
            "        const int32_t d0 = (vb << 6) + (lane << 1);",
            "        if (d0 < Dv) O[(static_cast<int64_t>(b) * M + q_row) * Dv + d0] = q_out[0];",
            "        if (d0 + 1 < Dv) O[(static_cast<int64_t>(b) * M + q_row) * Dv + d0 + 1] = q_out[1];",
        ])
    body.append("    }")
    b_dim, m_dim = max(1, int(prog.batch)), max(1, int(prog.m))
    return _emit_kernel(
        kernel_name=kernel_name, params=params, body_stmts=body, program_kind=prog.kind,
        monoid_kind=prog.monoid.combine_kind, epilogue_ops=ep_ops, default_block=(_SM120_WARP_SIZE, 1, 1),
        smem_bytes=0, features=["swar_i8", "codec_page", "dp4a_page_stream2c", "q52_e5m2_softmax", "zero_i2f"],
        stage_role=StageRole.TC_FA, output_param_names=("O",), extra_helpers=(_SM120_SWAR_I8_HELPERS,),
        transfer_mode=transfer_mode, launch_grid=(m_dim, b_dim, 1),
        ptr_bindings=(("Q", "in_edge", "0"), ("K", "in_edge", "1"), ("V", "in_edge", "2"), ("O", "out_edge", "0")),
    )


def emit_sm120_i8_transfer_fold_cuda(
    *,
    monoid_kind: MonoidKind = MonoidKind.SUM,
    page: Any = None,
    has_sideband_scale: bool = False,
    is_blk64_scale: bool = False,
    has_tail_scale: bool = False,
    kernel_name: str | None = None,
) -> Sm120JitKernelSource:
    """Emit SM120 Tier-2 4x_i8 SWAR quantized INT8 + scale peer-fold kernel for TransferOp collectives (zero I2F/BF16)."""
    if monoid_kind not in (MonoidKind.SUM, MonoidKind.C0_ADD, MonoidKind.C0_MAX, MonoidKind.C0_MIN, MonoidKind.OVERWRITE):
        raise NotImplementedError(f"TODO: SM120 Tier-2 4x_i8 SWAR TransferOp fold for monoid={monoid_kind!r}")
    p_info = _inspect_int8_page(page) if page is not None else None
    mode_tag = "page" if p_info is not None else ("sb_blk64" if (has_sideband_scale and is_blk64_scale) else ("sb_row" if has_sideband_scale else ("tail" if has_tail_scale else "flat")))
    kname = _sanitize_ident(kernel_name or f"sm120_swar_i8_tx_fold_{monoid_kind.value}_{mode_tag}")
    al = TAIL_SCALE_ALIGN_BYTES
    is_sum = monoid_kind in (MonoidKind.SUM, MonoidKind.C0_ADD)
    is_overwrite = monoid_kind == MonoidKind.OVERWRITE
    cmp_op = ">" if monoid_kind == MonoidKind.C0_MAX else "<"
    if p_info is not None:
        params = [
            ("const uint8_t* __restrict__ A", "A", "ptr"),
            ("const uint8_t* __restrict__ B", "B", "ptr"),
            ("uint8_t* __restrict__ O", "O", "ptr"),
            ("int32_t num_blocks", "num_blocks", "i32"),
            ("uint32_t prng_seed", "prng_seed", "u32"),
        ]
        ad_e, as_e = _page_slot_addr_expr("A", "blk", p_info)
        bd_e, bs_e = _page_slot_addr_expr("B", "blk", p_info)
        od_e, os_e = _page_slot_addr_expr_mut("O", "blk", p_info)
        body = [
            "    const int64_t blk = static_cast<int64_t>(blockIdx.x);",
            "    const int32_t lane = static_cast<int32_t>(threadIdx.x);",
            "    if (blk >= static_cast<int64_t>(num_blocks)) return;",
            f"    const float sa = {as_e}, sb = {bs_e};",
            f"    const uint32_t a4 = (lane < 16) ? {ad_e}[lane] : 0u;",
            f"    const uint32_t b4 = (lane < 16) ? {bd_e}[lane] : 0u;",
        ]
        if is_overwrite:
            body.extend([
                f"    if (lane < 16) {od_e}[lane] = b4;",
                f"    if (lane == 0) {os_e} = sb;",
            ])
        else:
            body.extend([
                "    uint32_t sa_m15, sb_m15; int32_t sa_e, sb_e;",
                "    const bool sa_nz = sm120_swar_f32_decompose_q15(sa, sa_m15, sa_e);",
                "    const bool sb_nz = sm120_swar_f32_decompose_q15(sb, sb_m15, sb_e);",
                "    const int32_t e_max = (sa_nz && sb_nz) ? ((sa_e > sb_e) ? sa_e : sb_e) : (sa_nz ? sa_e : sb_e);",
                "    const int32_t da = e_max - sa_e, db = e_max - sb_e;",
                "    const int32_t wa = (sa_nz && da >= 0 && da < 16) ? static_cast<int32_t>((sa_m15 >> 8) >> da) : 0;",
                "    const int32_t wb = (sb_nz && db >= 0 && db < 16) ? static_cast<int32_t>((sb_m15 >> 8) >> db) : 0;",
                "    int32_t r0 = 0, r1 = 0, r2 = 0, r3 = 0; uint32_t lmax = 0u;",
                "    if (lane < 16) {",
                "        int32_t res[4];",
                "        #pragma unroll",
                "        for (int l = 0; l < 4; ++l) {",
                "            const int32_t va = static_cast<int32_t>(static_cast<int8_t>((a4 >> (l * 8)) & 0xFFu)) * wa;",
                "            const int32_t vb = static_cast<int32_t>(static_cast<int8_t>((b4 >> (l * 8)) & 0xFFu)) * wb;",
                f"            res[l] = {'va + vb' if is_sum else f'(va {cmp_op} vb) ? va : vb'};",
                "            const uint32_t am = (res[l] < 0) ? (0u - static_cast<uint32_t>(res[l])) : static_cast<uint32_t>(res[l]);",
                "            if (am > lmax) lmax = am;",
                "        }",
                "        r0 = res[0]; r1 = res[1]; r2 = res[2]; r3 = res[3];",
                "    }",
                "    const uint32_t bmax = sm120_swar_warp_max_u32(lmax);",
                "    const uint32_t sh = sm120_swar_min_shift_for_i8(bmax);",
                "    const uint32_t h0 = sm120_swar_hash32(prng_seed ^ (static_cast<uint32_t>((blk << 4) + lane) * 0x9E3779B9u));",
                "    const uint32_t h1 = sm120_swar_hash32(h0 ^ 0xA5A5A5A5u);",
                f"    if (lane < 16) {od_e}[lane] = (bmax > 0u) ? sm120_swar_sr_quant_i8x4(r0, r1, r2, r3, sh, h0, h1) : 0u;",
                f"    if (lane == 0) {os_e} = (bmax > 0u) ? sm120_swar_u32_exp_to_f32(1u, e_max - 7 + static_cast<int32_t>(sh)) : 0.0f;",
            ])
        if p_info.has_outliers:
            o_pg = f"(O + (static_cast<size_t>(blk) / {p_info.bpp}u) * {p_info.page_bytes}u)"
            o_sl = f"(static_cast<uint32_t>(blk) % {p_info.bpp}u)"
            a_pg = f"(A + (static_cast<size_t>(blk) / {p_info.bpp}u) * {p_info.page_bytes}u)"
            b_pg = f"(B + (static_cast<size_t>(blk) / {p_info.bpp}u) * {p_info.page_bytes}u)"
            body.extend([
                f"    if (lane < {p_info.sp_idx_bb}) {{",
                f"        const uint8_t ia = ({a_pg} + {p_info.sp_idx_off}u + {o_sl} * {p_info.sp_idx_bb}u)[lane];",
                f"        const uint16_t va = reinterpret_cast<const uint16_t*>({a_pg} + {p_info.sp_val_off}u + {o_sl} * {p_info.sp_val_bb}u)[lane];",
                f"        const uint8_t ib = ({b_pg} + {p_info.sp_idx_off}u + {o_sl} * {p_info.sp_idx_bb}u)[lane];",
                f"        const uint16_t vb = reinterpret_cast<const uint16_t*>({b_pg} + {p_info.sp_val_off}u + {o_sl} * {p_info.sp_val_bb}u)[lane];",
                f"        ({o_pg} + {p_info.sp_idx_off}u + {o_sl} * {p_info.sp_idx_bb}u)[lane] = {'ib' if is_overwrite else 'ia'};",
                f"        reinterpret_cast<uint16_t*>({o_pg} + {p_info.sp_val_off}u + {o_sl} * {p_info.sp_val_bb}u)[lane] = {'vb' if is_overwrite else '(ia == ib ? sm120_swar_add_bf16_bits(va, vb) : va)'};",
                "    }",
            ])
        return _emit_kernel(
            kernel_name=kname, params=params, body_stmts=body, program_kind="i8_transfer_fold",
            monoid_kind=monoid_kind, epilogue_ops=(), default_block=(_SM120_WARP_SIZE, 1, 1), smem_bytes=0,
            features=("swar_i8", "codec_page", "i8_transfer_fold", "zero_i2f"), stage_role=StageRole.MONOID_FOLD,
            output_param_names=("O",), extra_helpers=(_SM120_SWAR_I8_HELPERS,),
            ptr_bindings=(("A", "in_edge", "0"), ("B", "in_edge", "1"), ("O", "out_edge", "0")),
        )
    # Flat INT8 + separate sideband scale (per-row or blk64) OR flat INT8 + tail-scale
    if has_sideband_scale:
        params = [
            ("const int8_t* __restrict__ A", "A", "ptr"),
            ("const float* __restrict__ SA", "SA", "ptr"),
            ("const int8_t* __restrict__ B", "B", "ptr"),
            ("const float* __restrict__ SB", "SB", "ptr"),
            ("int8_t* __restrict__ O", "O", "ptr"),
            ("float* __restrict__ SO", "SO", "ptr"),
            ("int32_t rows", "rows", "i32"),
            ("int32_t cols", "cols", "i32"),
            ("uint32_t prng_seed", "prng_seed", "u32"),
        ]
        out_pnames = ("O", "SO")
    else:
        params = [
            ("const int8_t* __restrict__ A", "A", "ptr"),
            ("const int8_t* __restrict__ B", "B", "ptr"),
            ("int8_t* __restrict__ O", "O", "ptr"),
            ("int32_t rows", "rows", "i32"),
            ("int32_t cols", "cols", "i32"),
            ("uint32_t prng_seed", "prng_seed", "u32"),
        ]
        out_pnames = ("O",)
    if has_sideband_scale and not is_blk64_scale:
        # Per-row scale: 1 CTA/warp per row reduces full row with one shared row scale
        body = [
            "    const int32_t row = static_cast<int32_t>(blockIdx.x), lane = static_cast<int32_t>(threadIdx.x);",
            "    if (row >= rows || cols <= 0) return;",
            "    const int64_t row_off = static_cast<int64_t>(row) * cols;",
            "    const float sa = SA[row], sb = SB[row];",
            "    uint32_t sa_m15, sb_m15; int32_t sa_e, sb_e;",
            "    const bool sa_nz = sm120_swar_f32_decompose_q15(sa, sa_m15, sa_e);",
            "    const bool sb_nz = sm120_swar_f32_decompose_q15(sb, sb_m15, sb_e);",
            "    const int32_t e_max = (sa_nz && sb_nz) ? ((sa_e > sb_e) ? sa_e : sb_e) : (sa_nz ? sa_e : sb_e);",
            "    const int32_t da = e_max - sa_e, db = e_max - sb_e;",
            "    const int32_t wa = (sa_nz && da >= 0 && da < 16) ? static_cast<int32_t>((sa_m15 >> 8) >> da) : 0;",
            "    const int32_t wb = (sb_nz && db >= 0 && db < 16) ? static_cast<int32_t>((sb_m15 >> 8) >> db) : 0;",
            "    uint32_t lmax = 0u;",
            "    for (int32_t c4 = lane << 2; c4 < cols; c4 += 128) {",
            "        const uint32_t a4 = sm120_swar_load_u32(A + row_off + c4, cols - c4);",
            "        const uint32_t b4 = sm120_swar_load_u32(B + row_off + c4, cols - c4);",
            "        #pragma unroll",
            "        for (int l = 0; l < 4; ++l) {",
            "            if (c4 + l < cols) {",
            "                const int32_t va = static_cast<int32_t>(static_cast<int8_t>((a4 >> (l * 8)) & 0xFFu)) * wa;",
            "                const int32_t vb = static_cast<int32_t>(static_cast<int8_t>((b4 >> (l * 8)) & 0xFFu)) * wb;",
            f"                const int32_t rv = {'va + vb' if is_sum else f'(va {cmp_op} vb) ? va : vb'};",
            "                const uint32_t am = (rv < 0) ? (0u - static_cast<uint32_t>(rv)) : static_cast<uint32_t>(rv);",
            "                if (am > lmax) lmax = am;",
            "            }",
            "        }",
            "    }",
            "    const uint32_t rmax = sm120_swar_warp_max_u32(lmax);",
            "    const uint32_t sh = sm120_swar_min_shift_for_i8(rmax);",
            "    for (int32_t c4 = lane << 2; c4 < cols; c4 += 128) {",
            "        const uint32_t a4 = sm120_swar_load_u32(A + row_off + c4, cols - c4);",
            "        const uint32_t b4 = sm120_swar_load_u32(B + row_off + c4, cols - c4);",
            "        int32_t r[4] = {0, 0, 0, 0};",
            "        #pragma unroll",
            "        for (int l = 0; l < 4; ++l) {",
            "            const int32_t va = static_cast<int32_t>(static_cast<int8_t>((a4 >> (l * 8)) & 0xFFu)) * wa;",
            "            const int32_t vb = static_cast<int32_t>(static_cast<int8_t>((b4 >> (l * 8)) & 0xFFu)) * wb;",
            f"            r[l] = {'va + vb' if is_sum else f'(va {cmp_op} vb) ? va : vb'};",
            "        }",
            "        const uint32_t h0 = sm120_swar_hash32(prng_seed ^ (static_cast<uint32_t>(row_off + c4) * 0x9E3779B9u));",
            "        const uint32_t h1 = sm120_swar_hash32(h0 ^ 0xA5A5A5A5u);",
            "        const uint32_t o4 = (rmax > 0u) ? sm120_swar_sr_quant_i8x4(r[0], r[1], r[2], r[3], sh, h0, h1) : 0u;",
            "        sm120_swar_store_u32(O + row_off + c4, o4, cols - c4);",
            "    }",
            "    if (lane == 0) SO[row] = (rmax > 0u) ? sm120_swar_u32_exp_to_f32(1u, e_max - 7 + static_cast<int32_t>(sh)) : 0.0f;",
        ]
    else:
        body = [
            "    const int64_t blk = static_cast<int64_t>(blockIdx.x);",
            "    const int32_t lane = static_cast<int32_t>(threadIdx.x);",
            "    const int64_t total_elems = static_cast<int64_t>(rows) * cols;",
            "    const int64_t blk_base = blk << 6;",
            "    if (blk_base >= total_elems) return;",
            "    const int64_t elem4 = blk_base + (static_cast<int64_t>(lane) << 2);",
            "    const int32_t rem4 = (elem4 < total_elems) ? (((total_elems - elem4) < 4) ? static_cast<int32_t>(total_elems - elem4) : 4) : 0;",
        ]
        if has_tail_scale:
            body.extend([
                f"    const int64_t sc_off = {emit_tail_scale_offset_c_expr('total_elems', elem_bytes=1, align=al)};",
                "    const float sa = reinterpret_cast<const float*>(reinterpret_cast<const uint8_t*>(A) + sc_off)[blk];",
                "    const float sb = reinterpret_cast<const float*>(reinterpret_cast<const uint8_t*>(B) + sc_off)[blk];",
                "    float* so_ptr = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(O) + sc_off);",
            ])
        elif has_sideband_scale:
            body.extend([
                "    const float sa = SA[blk], sb = SB[blk];",
                "    float* so_ptr = SO;",
            ])
        else:
            body.extend(["    const float sa = 1.0f, sb = 1.0f;"])
        body.extend([
            "    const uint32_t a4 = (lane < 16 && rem4 > 0) ? sm120_swar_load_u32(A + elem4, rem4) : 0u;",
            "    const uint32_t b4 = (lane < 16 && rem4 > 0) ? sm120_swar_load_u32(B + elem4, rem4) : 0u;",
            "    uint32_t sa_m15, sb_m15; int32_t sa_e, sb_e;",
            "    const bool sa_nz = sm120_swar_f32_decompose_q15(sa, sa_m15, sa_e);",
            "    const bool sb_nz = sm120_swar_f32_decompose_q15(sb, sb_m15, sb_e);",
            "    const int32_t e_max = (sa_nz && sb_nz) ? ((sa_e > sb_e) ? sa_e : sb_e) : (sa_nz ? sa_e : sb_e);",
            "    const int32_t da = e_max - sa_e, db = e_max - sb_e;",
            "    const int32_t wa = (sa_nz && da >= 0 && da < 16) ? static_cast<int32_t>((sa_m15 >> 8) >> da) : 0;",
            "    const int32_t wb = (sb_nz && db >= 0 && db < 16) ? static_cast<int32_t>((sb_m15 >> 8) >> db) : 0;",
            "    int32_t r0 = 0, r1 = 0, r2 = 0, r3 = 0; uint32_t lmax = 0u;",
            "    if (lane < 16 && rem4 > 0) {",
            "        int32_t res[4];",
            "        #pragma unroll",
            "        for (int l = 0; l < 4; ++l) {",
            "            const int32_t va = static_cast<int32_t>(static_cast<int8_t>((a4 >> (l * 8)) & 0xFFu)) * wa;",
            "            const int32_t vb = static_cast<int32_t>(static_cast<int8_t>((b4 >> (l * 8)) & 0xFFu)) * wb;",
            f"            res[l] = {'va + vb' if is_sum else f'(va {cmp_op} vb) ? va : vb'};",
            "            const uint32_t am = (res[l] < 0) ? (0u - static_cast<uint32_t>(res[l])) : static_cast<uint32_t>(res[l]);",
            "            if (am > lmax) lmax = am;",
            "        }",
            "        r0 = res[0]; r1 = res[1]; r2 = res[2]; r3 = res[3];",
            "    }",
            "    const uint32_t bmax = sm120_swar_warp_max_u32(lmax);",
            "    const uint32_t sh = sm120_swar_min_shift_for_i8(bmax);",
            "    const uint32_t h0 = sm120_swar_hash32(prng_seed ^ (static_cast<uint32_t>((blk << 4) + lane) * 0x9E3779B9u));",
            "    const uint32_t h1 = sm120_swar_hash32(h0 ^ 0xA5A5A5A5u);",
            "    const uint32_t o4 = (bmax > 0u) ? sm120_swar_sr_quant_i8x4(r0, r1, r2, r3, sh, h0, h1) : 0u;",
            "    if (lane < 16 && rem4 > 0) sm120_swar_store_u32(O + elem4, o4, rem4);",
            *(["    if (lane == 0) so_ptr[blk] = (bmax > 0u) ? sm120_swar_u32_exp_to_f32(1u, e_max - 7 + static_cast<int32_t>(sh)) : 0.0f;"] if (has_tail_scale or has_sideband_scale) else []),
        ])
    return _emit_kernel(
        kernel_name=kname, params=params, body_stmts=body, program_kind="i8_transfer_fold",
        monoid_kind=monoid_kind, epilogue_ops=(), default_block=(_SM120_WARP_SIZE, 1, 1), smem_bytes=0,
        features=("swar_i8", "i8_transfer_fold", f"mode:{mode_tag}", "zero_i2f"), stage_role=StageRole.MONOID_FOLD,
        output_param_names=out_pnames, extra_helpers=(_SM120_SWAR_I8_HELPERS,),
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
    if not backward and in_atom == TensorAtom.INT8_SYM:
        return _emit_swar_i8_rms_norm_kernel(prog, ep_ops, kernel_name, transfer_mode, plan=plan)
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


def _emit_page_kernel(prog, ep_ops, name, mode, *, plan: ParetoTilePlan | None = None):
    spec = prog.page_map
    assert spec is not None
    if isinstance(spec.op, RowFoldOp):
        if not spec.has_int8_page:
            raise NotImplementedError(f"TODO: SM120 non-INT8 RowFoldOp PageMap kernel for {prog.name!r}")
        in_page = spec.inputs[0][2] if spec.inputs else None
        cir = prog.monoid.resolved_combine_ir
        if spec.op.is_euclidean_norm:
            return _emit_swar_i8_rms_norm_kernel(prog, ep_ops, name, mode, plan=plan, in_page=in_page, out_page=spec.output)
        if cir == GUMBEL_MAX_COMBINE_IR or prog.monoid.combine_kind == MonoidKind.GUMBEL_MAX:
            return _emit_swar_i8_gumbel_max_kernel(prog, ep_ops, name, mode, plan=plan, in_page=in_page)
        if cir in (ONLINE_SOFTMAX_COMBINE_IR, ONLINE_LSE_COMBINE_IR) or prog.monoid.combine_kind in (MonoidKind.ONLINE_SOFTMAX, MonoidKind.ONLINE_LSE):
            return _emit_swar_i8_softmax_kernel(prog, ep_ops, name, mode, plan=plan, in_page=in_page, out_page=spec.output)
        raise NotImplementedError(f"TODO: SM120 Tier-2 4x_i8 SWAR RowFoldOp PageMap kernel for combine={prog.monoid.combine_kind!r}")
    if isinstance(spec.op, ContractOp):
        if not spec.has_int8_page:
            raise NotImplementedError(f"TODO: SM120 non-INT8 ContractOp PageMap kernel for {prog.name!r} (use SM120_TC)")
        return _emit_swar_i8_page_contract_kernel(prog, ep_ops, name, mode, plan=plan)
    if isinstance(spec.op, Stream2COp):
        if not spec.has_int8_page:
            raise NotImplementedError(f"TODO: SM120 non-INT8 Stream2COp PageMap kernel for {prog.name!r} (use SM120_TC)")
        return _emit_swar_i8_page_stream2c_kernel(prog, ep_ops, name, mode, plan=plan)
    if isinstance(spec.op, TransferOp):
        if not spec.has_int8_page:
            raise NotImplementedError(f"TODO: SM120 non-INT8 TransferOp PageMap kernel for {prog.name!r}")
        pg = spec.output or next((p for _, _, p in spec.inputs if p is not None), None)
        tx_src = emit_sm120_i8_transfer_fold_cuda(monoid_kind=spec.op.reduction(prog.monoid.combine_kind), page=pg, kernel_name=name)
        g = (max(1, int(spec.blocks)), 1, 1)
        lc = KernelLaunchContract(tx_src.kernel_name, tx_src.default_block, 0, min_ptr_align_bytes=16, launch_grid=g)
        return replace(tx_src, launch_grid=g, launch_contract=lc)
    if spec.has_int8_page:
        return _emit_swar_i8_pointwise_kernel(
            prog, ep_ops, name, mode, plan=plan,
            in_pages=tuple(p for _, _, p in spec.inputs),
            out_page=spec.output,
        )
    from .codec_micro_ir import emit_page_cuda
    body = ["const unsigned lane = threadIdx.x, block = blockIdx.x, i = block*64 + 2*lane;"]
    helpers, params, bindings = [], [], []
    def bind(page, buf, direction):
        layout = page.layout
        fn = name + "_page_" + buf
        helpers.append(emit_page_cuda(page, fn, direction, codomain=ExecCodomain.F32))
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
    if in_atom == TensorAtom.INT8_SYM and not pw_op.is_bwd and view is None:
        return _emit_swar_i8_pointwise_kernel(prog, ep_ops, kernel_name, transfer_mode, plan=plan)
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

    if prog.page_map is not None and (ind is None or parse_indirect_mode(ind.mode) != IndirectMode.GROUPED_MOE):
        return _emit_page_kernel(prog, eff_eps, kname, tx_mode, plan=eff_plan)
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
    if not c_nodes and isinstance(op, RowFoldOp) and prog.inputs and prog.inputs[0].primary_atom == TensorAtom.INT8_SYM:
        if cir == GUMBEL_MAX_COMBINE_IR or mon_enum == MonoidKind.GUMBEL_MAX:
            return _with_explicit_sm120_grid(_emit_swar_i8_gumbel_max_kernel(prog, eff_eps, kname, tx_mode, plan=eff_plan), prog, eff_plan)
        if cir in (ONLINE_SOFTMAX_COMBINE_IR, ONLINE_LSE_COMBINE_IR) or mon_enum in (MonoidKind.ONLINE_SOFTMAX, MonoidKind.ONLINE_LSE):
            return _with_explicit_sm120_grid(_emit_swar_i8_softmax_kernel(prog, eff_eps, kname, tx_mode, plan=eff_plan), prog, eff_plan)
        raise NotImplementedError(f"TODO: SM120 Tier-2 4x_i8 SWAR RowFoldOp for combine_ir={cir!r} ({prog.name!r})")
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
        emit_codec_page_pack_cuda(expr, f"sm120_wire_pack_{wname}_blk", page_bytes=page_bytes, skip_fwht=skip_fwht, codomain=ExecCodomain.F32), "PAGES",
        ["        float a = (i0 < total_elems) ? bf16_to_f32(X[i0]) : 0.0f, bb = (i1 < total_elems) ? bf16_to_f32(X[i1]) : 0.0f;",
         f"        sm120_wire_pack_{wname}_blk(a, bb, pg_ptr, static_cast<uint32_t>(b), static_cast<uint32_t>(lane){enc_aux_sfx});"],
    )
    up = _mk(
        "wire_unpack", [("const uint8_t* __restrict__ PAGES", "PAGES", "ptr"), ("uint16_t* __restrict__ O", "O", "ptr"), ("int32_t total_elems", "total_elems", "i32"), *dec_aux_params],
        emit_codec_page_unpack_cuda(expr, f"sm120_wire_unpack_{wname}_blk", page_bytes=page_bytes, skip_fwht=skip_fwht, codomain=ExecCodomain.F32), "O",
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


def _f32_to_q15_consts(val: float) -> tuple[int, int]:
    v = abs(float(val))
    if v == 0.0:
        return 0, -126
    m, e = math.frexp(v)
    m_q15 = int(round(m * 65536.0))
    exp_p2 = e - 1
    if m_q15 >= 65536:
        m_q15 >>= 1
        exp_p2 += 1
    return m_q15, exp_p2


def emit_sm120_swar_rmsnorm_blk64_cuda(
    dim: int,
    eps: float = 1e-6,
    *,
    act_mode: Literal["i8", "blk64_i8"] = "blk64_i8",
    out_mode: Literal["i8", "blk64_i8"] = "blk64_i8",
    weight_mode: Literal["bf16", "i8"] = "bf16",
    kernel_name: str | None = None,
) -> Sm120JitKernelSource:
    """Emit standalone SM 120 SWAR RMSNorm kernel with ``blk64_i8`` UE8M0 input and/or output wires (0 I2F/F2I/BF16)."""
    d_val = int(dim)
    if d_val <= 0 or (d_val % 64) != 0:
        raise ValueError(f"dim must be a positive multiple of 64 for blk64 RMSNorm, got {dim}")
    if float(eps) < 0.0:
        raise ValueError(f"eps must be >= 0, got {eps}")
    if act_mode not in ("i8", "blk64_i8"):
        raise ValueError(f"Unsupported act_mode={act_mode!r}; expected 'i8' or 'blk64_i8'")
    if out_mode not in ("i8", "blk64_i8"):
        raise ValueError(f"Unsupported out_mode={out_mode!r}; expected 'i8' or 'blk64_i8'")
    if weight_mode not in ("bf16", "i8"):
        raise ValueError(f"Unsupported weight_mode={weight_mode!r}; expected 'bf16' or 'i8'")

    n_warps = 4
    threads = n_warps * _SM120_WARP_SIZE
    n_blk64 = d_val // 64
    n_iters = (n_blk64 + n_warps - 1) // n_warps
    cache_in_regs = n_iters <= 12
    kname = _sanitize_ident(
        kernel_name or f"sm120_swar_rmsnorm_blk64_{act_mode}_to_{out_mode}_{weight_mode}_d{d_val}"
    )

    x_sc_param = (
        ("const uint8_t* __restrict__ x_scale", "x_scale", "ptr")
        if act_mode == "blk64_i8"
        else ("const float* __restrict__ x_scale", "x_scale", "ptr")
    )
    o_sc_param = (
        ("uint8_t* __restrict__ o_scale", "o_scale", "ptr")
        if out_mode == "blk64_i8"
        else ("float* __restrict__ o_scale", "o_scale", "ptr")
    )
    if weight_mode == "bf16":
        w_params: list[tuple[str, str, str]] = [("const uint16_t* __restrict__ W", "W", "ptr")]
        w_load0 = "((W != nullptr) ? bf16_to_f32(W[c0]) : 1.0f)"
        w_load1 = "((W != nullptr) ? bf16_to_f32(W[c1]) : 1.0f)"
    else:
        w_params = [
            ("const int8_t* __restrict__ W", "W", "ptr"),
            ("float w_scale", "w_scale", "f32"),
        ]
        w_load0 = "((W != nullptr) ? (sm120_i22_to_f32_no_i2f(static_cast<int32_t>(W[c0])) * w_scale) : 1.0f)"
        w_load1 = "((W != nullptr) ? (sm120_i22_to_f32_no_i2f(static_cast<int32_t>(W[c1])) * w_scale) : 1.0f)"

    params: list[tuple[str, str, str]] = [
        ("const int8_t* __restrict__ X", "X", "ptr"),
        x_sc_param,
        *w_params,
        ("int8_t* __restrict__ O", "O", "ptr"),
        o_sc_param,
        ("int32_t rows", "rows", "i32"),
        ("uint32_t prng_seed", "prng_seed", "u32"),
    ]
    sx_expr = (
        "sm120_swar_ue8m0_to_f32(x_scale[row_s_off + blk])"
        if act_mode == "blk64_i8"
        else "x_scale[row]"
    )

    body: list[str] = [
        f"    constexpr int32_t DIM = {d_val}, N_BLK64 = {n_blk64}, N_ITERS = {n_iters};",
        f"    constexpr float INV_DIM = {_fmt_f32(1.0 / float(d_val))}, EPS = {_fmt_f32(float(eps))};",
        f"    __shared__ float sm_red[{n_warps}];",
        "    const int32_t row = static_cast<int32_t>(blockIdx.x);",
        "    if (row >= rows) return;",
        "    const int32_t tid = static_cast<int32_t>(threadIdx.x), warp = tid >> 5, lane = tid & 31;",
        "    const int64_t row_off = static_cast<int64_t>(row) * DIM;",
        "    const int64_t row_s_off = static_cast<int64_t>(row) * N_BLK64;",
        "    (void)row_s_off;",
        "    float loc_ss = 0.0f;",
    ]
    if cache_in_regs:
        body.extend([
            "    float x0_buf[N_ITERS], x1_buf[N_ITERS];",
            "    #pragma unroll",
            "    for (int it = 0; it < N_ITERS; ++it) {",
            f"        const int32_t blk = warp + it * {n_warps};",
            "        if (blk < N_BLK64) {",
            "            const int32_t c0 = (blk << 6) + (lane << 1), c1 = c0 + 1;",
            f"            const float sx = {sx_expr};",
            "            const float v0 = sm120_i22_to_f32_no_i2f(static_cast<int32_t>(X[row_off + c0])) * sx;",
            "            const float v1 = sm120_i22_to_f32_no_i2f(static_cast<int32_t>(X[row_off + c1])) * sx;",
            "            x0_buf[it] = v0; x1_buf[it] = v1;",
            "            loc_ss = fmaf(v0, v0, fmaf(v1, v1, loc_ss));",
            "        } else {",
            "            x0_buf[it] = 0.0f; x1_buf[it] = 0.0f;",
            "        }",
            "    }",
        ])
    else:
        body.extend([
            f"    for (int32_t blk = warp; blk < N_BLK64; blk += {n_warps}) {{",
            "        const int32_t c0 = (blk << 6) + (lane << 1), c1 = c0 + 1;",
            f"        const float sx = {sx_expr};",
            "        const float v0 = sm120_i22_to_f32_no_i2f(static_cast<int32_t>(X[row_off + c0])) * sx;",
            "        const float v1 = sm120_i22_to_f32_no_i2f(static_cast<int32_t>(X[row_off + c1])) * sx;",
            "        loc_ss = fmaf(v0, v0, fmaf(v1, v1, loc_ss));",
            "    }",
        ])

    body.extend([
        f"    const float tot_ss = sm120_block_reduce_sum<{threads}>(loc_ss, sm_red);",
        "    const float rstd = sm120_swar_rsqrtf_no_cvt(fmaf(tot_ss, INV_DIM, EPS));",
        "    const uint32_t row_seed = sm120_swar_hash32(prng_seed ^ (static_cast<uint32_t>(row) * 0x9E3779B9u));",
    ])

    if out_mode == "blk64_i8":
        if cache_in_regs:
            body.extend([
                "    #pragma unroll",
                "    for (int it = 0; it < N_ITERS; ++it) {",
                f"        const int32_t blk = warp + it * {n_warps};",
                "        if (blk < N_BLK64) {",
                "            const int32_t c0 = (blk << 6) + (lane << 1), c1 = c0 + 1;",
                f"            const float y0 = x0_buf[it] * rstd * {w_load0};",
                f"            const float y1 = x1_buf[it] * rstd * {w_load1};",
                "            const float amax = warp_reduce_max(fmaxf(fabsf(y0), fabsf(y1)));",
                "            uint8_t exp_u8 = 0u; float inv_s = 0.0f;",
                "            sm120_swar_amax_to_ue8m0_inv(amax, exp_u8, inv_s);",
                "            const uint32_t h0 = sm120_swar_hash32(row_seed ^ (static_cast<uint32_t>(c0) * 0x85EBCA6Bu));",
                "            const uint32_t h1 = sm120_swar_hash32(h0 ^ 0xA5A5A5A5u);",
                "            O[row_off + c0] = sm120_swar_f32_to_i8_opt_sr(y0 * inv_s, prng_seed, h0);",
                "            O[row_off + c1] = sm120_swar_f32_to_i8_opt_sr(y1 * inv_s, prng_seed, h1);",
                "            if (lane == 0) o_scale[row_s_off + blk] = exp_u8;",
                "        }",
                "    }",
            ])
        else:
            body.extend([
                f"    for (int32_t blk = warp; blk < N_BLK64; blk += {n_warps}) {{",
                "        const int32_t c0 = (blk << 6) + (lane << 1), c1 = c0 + 1;",
                f"        const float sx = {sx_expr};",
                f"        const float y0 = sm120_i22_to_f32_no_i2f(static_cast<int32_t>(X[row_off + c0])) * sx * rstd * {w_load0};",
                f"        const float y1 = sm120_i22_to_f32_no_i2f(static_cast<int32_t>(X[row_off + c1])) * sx * rstd * {w_load1};",
                "        const float amax = warp_reduce_max(fmaxf(fabsf(y0), fabsf(y1)));",
                "        uint8_t exp_u8 = 0u; float inv_s = 0.0f;",
                "        sm120_swar_amax_to_ue8m0_inv(amax, exp_u8, inv_s);",
                "        const uint32_t h0 = sm120_swar_hash32(row_seed ^ (static_cast<uint32_t>(c0) * 0x85EBCA6Bu));",
                "        const uint32_t h1 = sm120_swar_hash32(h0 ^ 0xA5A5A5A5u);",
                "        O[row_off + c0] = sm120_swar_f32_to_i8_opt_sr(y0 * inv_s, prng_seed, h0);",
                "        O[row_off + c1] = sm120_swar_f32_to_i8_opt_sr(y1 * inv_s, prng_seed, h1);",
                "        if (lane == 0) o_scale[row_s_off + blk] = exp_u8;",
                "    }",
            ])
    else:
        body.append("    float loc_amax = 0.0f;")
        if cache_in_regs:
            body.extend([
                "    #pragma unroll",
                "    for (int it = 0; it < N_ITERS; ++it) {",
                f"        const int32_t blk = warp + it * {n_warps};",
                "        if (blk < N_BLK64) {",
                "            const int32_t c0 = (blk << 6) + (lane << 1), c1 = c0 + 1;",
                f"            const float y0 = x0_buf[it] * rstd * {w_load0};",
                f"            const float y1 = x1_buf[it] * rstd * {w_load1};",
                "            x0_buf[it] = y0; x1_buf[it] = y1;",
                "            loc_amax = fmaxf(loc_amax, fmaxf(fabsf(y0), fabsf(y1)));",
                "        }",
                "    }",
                f"    const float row_amax = sm120_block_reduce_max<{threads}>(loc_amax, sm_red);",
                "    if (tid == 0) o_scale[row] = (row_amax > 1e-12f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;",
                "    const float inv_s = (row_amax > 1e-12f) ? (127.0f / row_amax) : 0.0f;",
                "    #pragma unroll",
                "    for (int it = 0; it < N_ITERS; ++it) {",
                f"        const int32_t blk = warp + it * {n_warps};",
                "        if (blk < N_BLK64) {",
                "            const int32_t c0 = (blk << 6) + (lane << 1), c1 = c0 + 1;",
                "            const uint32_t h0 = sm120_swar_hash32(row_seed ^ (static_cast<uint32_t>(c0) * 0x85EBCA6Bu));",
                "            const uint32_t h1 = sm120_swar_hash32(h0 ^ 0xA5A5A5A5u);",
                "            O[row_off + c0] = sm120_swar_f32_to_i8_opt_sr(x0_buf[it] * inv_s, prng_seed, h0);",
                "            O[row_off + c1] = sm120_swar_f32_to_i8_opt_sr(x1_buf[it] * inv_s, prng_seed, h1);",
                "        }",
                "    }",
            ])
        else:
            body.extend([
                f"    for (int32_t blk = warp; blk < N_BLK64; blk += {n_warps}) {{",
                "        const int32_t c0 = (blk << 6) + (lane << 1), c1 = c0 + 1;",
                f"        const float sx = {sx_expr};",
                f"        const float y0 = sm120_i22_to_f32_no_i2f(static_cast<int32_t>(X[row_off + c0])) * sx * rstd * {w_load0};",
                f"        const float y1 = sm120_i22_to_f32_no_i2f(static_cast<int32_t>(X[row_off + c1])) * sx * rstd * {w_load1};",
                "        loc_amax = fmaxf(loc_amax, fmaxf(fabsf(y0), fabsf(y1)));",
                "    }",
                f"    const float row_amax = sm120_block_reduce_max<{threads}>(loc_amax, sm_red);",
                "    if (tid == 0) o_scale[row] = (row_amax > 1e-12f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;",
                "    const float inv_s = (row_amax > 1e-12f) ? (127.0f / row_amax) : 0.0f;",
                f"    for (int32_t blk = warp; blk < N_BLK64; blk += {n_warps}) {{",
                "        const int32_t c0 = (blk << 6) + (lane << 1), c1 = c0 + 1;",
                f"        const float sx = {sx_expr};",
                f"        const float y0 = sm120_i22_to_f32_no_i2f(static_cast<int32_t>(X[row_off + c0])) * sx * rstd * {w_load0};",
                f"        const float y1 = sm120_i22_to_f32_no_i2f(static_cast<int32_t>(X[row_off + c1])) * sx * rstd * {w_load1};",
                "        const uint32_t h0 = sm120_swar_hash32(row_seed ^ (static_cast<uint32_t>(c0) * 0x85EBCA6Bu));",
                "        const uint32_t h1 = sm120_swar_hash32(h0 ^ 0xA5A5A5A5u);",
                "        O[row_off + c0] = sm120_swar_f32_to_i8_opt_sr(y0 * inv_s, prng_seed, h0);",
                "        O[row_off + c1] = sm120_swar_f32_to_i8_opt_sr(y1 * inv_s, prng_seed, h1);",
                "    }",
            ])

    return _emit_kernel(
        kernel_name=kname, params=params, body_stmts=body, program_kind="swar_rmsnorm_blk64",
        monoid_kind=MonoidKind.RMS_SQ_SUM, epilogue_ops=(), default_block=(threads, 1, 1), smem_bytes=0,
        features=("swar_i8", "rmsnorm_blk64", f"act_{act_mode}", f"out_{out_mode}", "blk64_ue8m0", "zero_i2f", "zero_f2i"),
        stage_role=StageRole.RMS_NORM, output_param_names=("O", "o_scale"), weight_param_names=("W",),
        extra_helpers=(_SM120_SWAR_I8_HELPERS,), bf16=False,
        tile_config=(("num_warps", n_warps), ("dim", d_val), ("act_mode", act_mode), ("out_mode", out_mode)),
        ptr_bindings=(("X", "in_edge", "0"), ("x_scale", "in_edge", "1"), ("W", "in_edge", "2"), ("O", "out_edge", "0"), ("o_scale", "out_edge", "1")),
    )


def emit_sm120_swar_i8_rmsnorm_wire_cuda(
    dim: int,
    eps: float = 1e-6,
    *,
    in_mode: Literal["i8", "bf16", "blk64_i8"] = "i8",
    out_mode: Literal["i8", "blk64_i8"] = "i8",
    weight_mode: Literal["bf16", "i8"] = "bf16",
    kernel_name: str | None = None,
) -> Sm120JitKernelSource:
    """Emit standalone SM 120 Tier-2 4x_i8 SWAR RMSNorm wire kernel (0 I2F/F2I/f32_to_bf16_rn)."""
    if in_mode == "blk64_i8" or out_mode == "blk64_i8":
        if in_mode == "bf16":
            raise ValueError("in_mode='bf16' with out_mode='blk64_i8' is not supported; use act_mode='i8' or 'blk64_i8'")
        return emit_sm120_swar_rmsnorm_blk64_cuda(
            dim=dim,
            eps=eps,
            act_mode="blk64_i8" if in_mode == "blk64_i8" else "i8",
            out_mode=out_mode,
            weight_mode=weight_mode,
            kernel_name=kernel_name,
        )
    d_val = int(dim)
    if d_val <= 0:
        raise ValueError(f"dim must be > 0, got {dim}")
    if float(eps) < 0.0:
        raise ValueError(f"eps must be >= 0, got {eps}")
    if in_mode not in ("i8", "bf16"):
        raise ValueError(f"Unsupported in_mode={in_mode!r}; expected 'i8', 'bf16', or 'blk64_i8'")
    if out_mode != "i8":
        raise ValueError(f"Unsupported out_mode={out_mode!r}; expected 'i8' or 'blk64_i8'")
    if weight_mode not in ("bf16", "i8"):
        raise ValueError(f"Unsupported weight_mode={weight_mode!r}; expected 'bf16' or 'i8'")
    if in_mode == "bf16" and weight_mode != "bf16":
        raise NotImplementedError(f"TODO: SM120 SWAR wire RMSNorm in_mode='bf16' with weight_mode={weight_mode!r}")

    n_warps = 4
    threads = n_warps * _SM120_WARP_SIZE
    kname = _sanitize_ident(kernel_name or f"sm120_swar_i8_rmsnorm_wire_{in_mode}_{weight_mode}_d{d_val}")

    if in_mode == "bf16":
        params = [
            ("const uint16_t* __restrict__ X", "X", "ptr"),
            ("const uint16_t* __restrict__ W", "W", "ptr"),
            ("int8_t* __restrict__ O", "O", "ptr"),
            ("float* __restrict__ o_scale", "o_scale", "ptr"),
            ("int32_t rows", "rows", "i32"),
            ("uint32_t prng_seed", "prng_seed", "u32"),
        ]
        body = [
            f"    constexpr int32_t DIM = {d_val};",
            f"    constexpr float INV_DIM = {_fmt_f32(1.0 / float(d_val))};",
            f"    constexpr float EPS = {_fmt_f32(float(eps))};",
            f"    __shared__ float sm_red[{n_warps}];",
            "    __shared__ float sm_rstd, sm_inv_sc;",
            "    const int32_t row = static_cast<int32_t>(blockIdx.x);",
            "    if (row >= rows) return;",
            "    const int32_t tid = static_cast<int32_t>(threadIdx.x), warp = tid >> 5, lane = tid & 31;",
            "    const int64_t row_off = static_cast<int64_t>(row) * DIM;",
            "    float ss = 0.0f;",
            f"    for (int32_t c = tid; c < DIM; c += {threads}) {{",
            "        const float xv = bf16_to_f32(X[row_off + c]);",
            "        ss = fmaf(xv, xv, ss);",
            "    }",
            "    ss = warp_reduce_sum(ss);",
            "    if (lane == 0) sm_red[warp] = ss;",
            "    __syncthreads();",
            "    if (warp == 0) {",
            f"        const float tot_ss = warp_reduce_sum((lane < {n_warps}) ? sm_red[lane] : 0.0f);",
            "        if (lane == 0) sm_rstd = rsqrtf(tot_ss * INV_DIM + EPS);",
            "    }",
            "    __syncthreads();",
            "    const float rstd = sm_rstd;",
            "    float amax = 0.0f;",
            f"    for (int32_t c = tid; c < DIM; c += {threads}) {{",
            "        const float wv = (W != nullptr) ? bf16_to_f32(W[c]) : 1.0f;",
            "        const float yv = bf16_to_f32(X[row_off + c]) * rstd * wv;",
            "        amax = fmaxf(amax, fabsf(yv));",
            "    }",
            "    amax = warp_reduce_max(amax);",
            "    if (lane == 0) sm_red[warp] = amax;",
            "    __syncthreads();",
            "    if (warp == 0) {",
            f"        const float row_amax = warp_reduce_max((lane < {n_warps}) ? sm_red[lane] : 0.0f);",
            "        if (lane == 0) {",
            "            const float osc = (row_amax > 1e-12f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;",
            "            o_scale[row] = osc;",
            "            sm_inv_sc = (row_amax > 1e-12f) ? (127.0f / row_amax) : 0.0f;",
            "        }",
            "    }",
            "    __syncthreads();",
            "    const float inv_sc = sm_inv_sc;",
            "    const uint32_t row_seed = sm120_swar_hash32(prng_seed ^ (static_cast<uint32_t>(row) * 0x9E3779B9u));",
            f"    for (int32_t c4 = tid * 4; c4 < DIM; c4 += {threads * 4}) {{",
            "        const uint32_t h0 = sm120_swar_hash32(row_seed ^ (static_cast<uint32_t>(c4 >> 2) * 0x85EBCA6Bu));",
            "        const uint32_t h1 = sm120_swar_hash32(h0 ^ 0xA5A5A5A5u);",
            "        const uint32_t rs[4] = {h0 & 0xFFFFu, h0 >> 16, h1 & 0xFFFFu, h1 >> 16};",
            "        uint32_t o4 = 0u;",
            "        #pragma unroll",
            "        for (int l = 0; l < 4; ++l) {",
            "            const int32_t c = c4 + l;",
            "            if (c < DIM) {",
            "                const float wv = (W != nullptr) ? bf16_to_f32(W[c]) : 1.0f;",
            "                const float qf = bf16_to_f32(X[row_off + c]) * rstd * wv * inv_sc;",
            "                const int8_t qi = sm120_swar_f32_to_i8_sr(qf, rs[l]);",
            "                o4 |= static_cast<uint32_t>(static_cast<uint8_t>(qi)) << (l * 8);",
            "            }",
            "        }",
            "        sm120_swar_store_u32(O + row_off + c4, o4, DIM - c4);",
            "    }",
        ]
        return _emit_kernel(
            kernel_name=kname, params=params, body_stmts=body, program_kind="swar_i8_rmsnorm_wire",
            monoid_kind=MonoidKind.RMS_SQ_SUM, epilogue_ops=(), default_block=(threads, 1, 1), smem_bytes=0,
            features=("swar_i8", "rmsnorm_wire", "in_bf16", "zero_i2f", "zero_f2i"),
            stage_role=StageRole.RMS_NORM, output_param_names=("O", "o_scale"), weight_param_names=("W",),
            extra_helpers=(_SM120_SWAR_I8_HELPERS,), bf16=True,
            tile_config=(("num_warps", n_warps), ("dim", d_val)),
            ptr_bindings=(("X", "in_edge", "0"), ("W", "in_edge", "1"), ("O", "out_edge", "0"), ("o_scale", "out_edge", "1")),
        )

    ed_m15, ed_e = _f32_to_q15_consts(float(eps) * float(d_val))
    sqd_m15, sqd_e = _f32_to_q15_consts(math.sqrt(float(d_val)))
    inv127_m15, inv127_e = _f32_to_q15_consts(1.0 / 127.0)
    is_w_bf16 = weight_mode == "bf16"

    if is_w_bf16:
        params = [
            ("const int8_t* __restrict__ X", "X", "ptr"),
            ("const float* __restrict__ x_scale", "x_scale", "ptr"),
            ("const uint16_t* __restrict__ W", "W", "ptr"),
            ("int8_t* __restrict__ O", "O", "ptr"),
            ("float* __restrict__ o_scale", "o_scale", "ptr"),
            ("int32_t rows", "rows", "i32"),
            ("uint32_t prng_seed", "prng_seed", "u32"),
        ]
    else:
        params = [
            ("const int8_t* __restrict__ X", "X", "ptr"),
            ("const float* __restrict__ x_scale", "x_scale", "ptr"),
            ("const int8_t* __restrict__ W", "W", "ptr"),
            ("float w_scale", "w_scale", "f32"),
            ("int8_t* __restrict__ O", "O", "ptr"),
            ("float* __restrict__ o_scale", "o_scale", "ptr"),
            ("int32_t rows", "rows", "i32"),
            ("uint32_t prng_seed", "prng_seed", "u32"),
        ]

    body = [
        f"    constexpr int32_t DIM = {d_val};",
        f"    constexpr uint32_t ED_M15 = {ed_m15}u; constexpr int32_t ED_E = {ed_e};",
        f"    constexpr uint32_t SQD_M15 = {sqd_m15}u; constexpr int32_t SQD_E = {sqd_e};",
        f"    constexpr uint32_t INV127_M15 = {inv127_m15}u; constexpr int32_t INV127_E = {inv127_e};",
        f"    __shared__ uint64_t sm_sq[{n_warps}];",
        f"    __shared__ int32_t sm_we[{n_warps}];",
        f"    __shared__ uint32_t sm_max[{n_warps}];",
        "    __shared__ uint32_t sm_alpha_m, sm_q_mul;",
        "    __shared__ int32_t sm_alpha_e, sm_q_sh, sm_w_emax, sm_sx_sgn;",
        "    __shared__ uint32_t sm_row_max;",
        "    const int32_t row = static_cast<int32_t>(blockIdx.x);",
        "    if (row >= rows) return;",
        "    const int32_t tid = static_cast<int32_t>(threadIdx.x), warp = tid >> 5, lane = tid & 31;",
        "    const int64_t row_off = static_cast<int64_t>(row) * DIM;",
        "    int32_t loc_sq = 0;",
        "    int32_t loc_we = 0;",
        f"    for (int32_t c4 = tid * 4; c4 < DIM; c4 += {threads * 4}) {{",
        "        const uint32_t x4 = sm120_swar_load_u32(X + row_off + c4, DIM - c4);",
        "        loc_sq = sm120_swar_dp4a_s8(x4, x4, loc_sq);",
        *(
            [
                "        if (W != nullptr) {",
                "            #pragma unroll",
                "            for (int l = 0; l < 4; ++l) {",
                "                if (c4 + l < DIM) {",
                "                    const int32_t we = static_cast<int32_t>((W[c4 + l] >> 7) & 0xFFu);",
                "                    if (we > loc_we) loc_we = we;",
                "                }",
                "            }",
                "        }",
            ]
            if is_w_bf16
            else []
        ),
        "    }",
        "    const uint64_t w_sq = sm120_swar_warp_sum_u64(static_cast<uint64_t>(static_cast<uint32_t>(loc_sq)));",
        "    const int32_t w_we = sm120_swar_warp_max_i32(loc_we);",
        "    if (lane == 0) { sm_sq[warp] = w_sq; sm_we[warp] = w_we; }",
        "    __syncthreads();",
        "    if (warp == 0) {",
        f"        const uint64_t tot_sq = sm120_swar_warp_sum_u64((lane < {n_warps}) ? sm_sq[lane] : 0ull);",
        f"        const int32_t max_we = sm120_swar_warp_max_i32((lane < {n_warps}) ? sm_we[lane] : 0);",
        "        if (lane == 0) {",
        "            sm_w_emax = (W != nullptr) ? max_we : 127;",
        "            uint32_t sx_m15; int32_t sx_e, sx_sgn;",
        "            const bool sx_nz = sm120_swar_f32_decompose_q15_signed(x_scale[row], sx_m15, sx_e, sx_sgn);",
        "            sm_sx_sgn = sx_sgn;",
        "            if (!sx_nz || tot_sq == 0ull) {",
        "                sm_alpha_m = 0u; sm_alpha_e = -126;",
        "            } else {",
        "                const uint64_t sx2_m15 = (static_cast<uint64_t>(sx_m15) * static_cast<uint64_t>(sx_m15)) >> 15;",
        "                const uint64_t ss_val = tot_sq * sx2_m15;",
        "                const int32_t ss_exp = (sx_e << 1) - 15;",
        "                uint64_t denom = ss_val;",
        "                int32_t denom_exp = ss_exp;",
        "                if (ED_M15 != 0u) {",
        "                    const int32_t d_sh = (ED_E - 15) - ss_exp;",
        "                    if (d_sh <= -48) { denom = ss_val; denom_exp = ss_exp; }",
        "                    else if (d_sh <= 0) { denom = ss_val + (static_cast<uint64_t>(ED_M15) >> (-d_sh)); denom_exp = ss_exp; }",
        "                    else if (d_sh < 48) { denom = (ss_val >> d_sh) + static_cast<uint64_t>(ED_M15); denom_exp = ED_E - 15; }",
        "                    else { denom = static_cast<uint64_t>(ED_M15); denom_exp = ED_E - 15; }",
        "                }",
        "                uint32_t r_m, rstd_m, a_m; int32_t r_e, rstd_e, a_e;",
        "                sm120_swar_rsqrt_u64(denom > 0ull ? denom : 1ull, denom_exp, r_m, r_e);",
        "                sm120_swar_mul_q15(r_m, r_e, SQD_M15, SQD_E, rstd_m, rstd_e);",
        "                sm120_swar_mul_q15(rstd_m, rstd_e, sx_m15, sx_e, a_m, a_e);",
        *(
            []
            if is_w_bf16
            else [
                "                if (W != nullptr) {",
                "                    uint32_t sw_m; int32_t sw_e, sw_sgn;",
                "                    if (sm120_swar_f32_decompose_q15_signed(w_scale, sw_m, sw_e, sw_sgn)) {",
                "                        sm_sx_sgn *= sw_sgn;",
                "                        sm120_swar_mul_q15(a_m, a_e, sw_m, sw_e, a_m, a_e);",
                "                    } else { a_m = 0u; a_e = -126; }",
                "                }",
            ]
        ),
        "                sm_alpha_m = a_m; sm_alpha_e = a_e;",
        "            }",
        "        }",
        "    }",
        "    __syncthreads();",
        "    const uint32_t alpha_m = sm_alpha_m; const int32_t alpha_e = sm_alpha_e;",
        "    const int32_t w_emax = sm_w_emax; const int32_t sx_sgn = sm_sx_sgn;",
        f"    if (alpha_m == 0u{(' || w_emax <= 0' if is_w_bf16 else '')}) {{",
        "        if (tid == 0) o_scale[row] = 0.0f;",
        f"        for (int32_t c4 = tid * 4; c4 < DIM; c4 += {threads * 4}) sm120_swar_store_u32(O + row_off + c4, 0u, DIM - c4);",
        "        return;",
        "    }",
    ]

    if is_w_bf16:
        prod_eval_lines = [
            "            const uint16_t wu = (W != nullptr && c4 + l < DIM) ? W[c4 + l] : static_cast<uint16_t>(0x3F80u);",
            "            const int32_t we = static_cast<int32_t>((wu >> 7) & 0xFFu);",
            "            int32_t wa = 0;",
            "            if (we > 0 && c4 + l < DIM) {",
            "                const int32_t de = w_emax - we;",
            "                if (de >= 0 && de < 23) {",
            "                    const uint32_t wm = (0x80u | static_cast<uint32_t>(wu & 0x7Fu)) << 15;",
            "                    const int32_t mag_w = static_cast<int32_t>(wm >> de);",
            "                    wa = ((wu & 0x8000u) != 0u) ? -mag_w : mag_w;",
            "                }",
            "            }",
            "            const int32_t xq = static_cast<int32_t>(static_cast<int8_t>((x4 >> (l * 8)) & 0xFFu)) * sx_sgn;",
            "            pv[l] = xq * wa;",
        ]
        oscale_exp_expr = "os_e + w_emax - 164"
    else:
        prod_eval_lines = [
            "            const int32_t xq = static_cast<int32_t>(static_cast<int8_t>((x4 >> (l * 8)) & 0xFFu)) * sx_sgn;",
            "            const int32_t wq = (W != nullptr && c4 + l < DIM) ? static_cast<int32_t>(W[c4 + l]) : 1;",
            "            pv[l] = (c4 + l < DIM) ? (xq * wq) : 0;",
        ]
        oscale_exp_expr = "os_e - 15"

    body.extend([
        "    uint32_t lmax = 0u;",
        f"    for (int32_t c4 = tid * 4; c4 < DIM; c4 += {threads * 4}) {{",
        "        const uint32_t x4 = sm120_swar_load_u32(X + row_off + c4, DIM - c4);",
        "        int32_t pv[4];",
        "        #pragma unroll",
        "        for (int l = 0; l < 4; ++l) {",
        *prod_eval_lines,
        "            const uint32_t ap = (pv[l] < 0) ? (0u - static_cast<uint32_t>(pv[l])) : static_cast<uint32_t>(pv[l]);",
        "            if (ap > lmax) lmax = ap;",
        "        }",
        "    }",
        "    lmax = sm120_swar_warp_max_u32(lmax);",
        "    if (lane == 0) sm_max[warp] = lmax;",
        "    __syncthreads();",
        "    if (warp == 0) {",
        f"        const uint32_t rmax = sm120_swar_warp_max_u32((lane < {n_warps}) ? sm_max[lane] : 0u);",
        "        if (lane == 0) {",
        "            sm_row_max = rmax;",
        "            if (rmax == 0u) {",
        "                o_scale[row] = 0.0f; sm_q_mul = 0u; sm_q_sh = 16;",
        "            } else {",
        "                uint32_t inv_m; int32_t inv_e;",
        "                sm120_swar_recip_u64(static_cast<uint64_t>(rmax), 0, inv_m, inv_e);",
        "                sm_q_mul = 127u * inv_m;",
        "                sm_q_sh = 15 - inv_e;",
        "                uint32_t rm_m, r127_m, os_m; int32_t rm_e, r127_e, os_e;",
        "                sm120_swar_u32_decompose_q15(rmax, rm_m, rm_e);",
        "                sm120_swar_mul_q15(rm_m, rm_e, INV127_M15, INV127_E, r127_m, r127_e);",
        "                sm120_swar_mul_q15(r127_m, r127_e, alpha_m, alpha_e, os_m, os_e);",
        f"                o_scale[row] = sm120_swar_u32_exp_to_f32(os_m, {oscale_exp_expr});",
        "            }",
        "        }",
        "    }",
        "    __syncthreads();",
        "    const uint32_t row_max = sm_row_max, q_mul = sm_q_mul;",
        "    const int32_t q_sh = sm_q_sh;",
        "    const uint32_t row_seed = sm120_swar_hash32(prng_seed ^ (static_cast<uint32_t>(row) * 0x9E3779B9u));",
        f"    for (int32_t c4 = tid * 4; c4 < DIM; c4 += {threads * 4}) {{",
        "        uint32_t o4 = 0u;",
        "        if (row_max > 0u) {",
        "            const uint32_t x4 = sm120_swar_load_u32(X + row_off + c4, DIM - c4);",
        "            int32_t pv[4];",
        "            #pragma unroll",
        "            for (int l = 0; l < 4; ++l) {",
        *prod_eval_lines,
        "            }",
        "            const uint32_t h0 = sm120_swar_hash32(row_seed ^ (static_cast<uint32_t>(c4 >> 2) * 0x85EBCA6Bu));",
        "            const uint32_t h1 = sm120_swar_hash32(h0 ^ 0xA5A5A5A5u);",
        "            o4 = sm120_swar_sr_quant_full_i8x4(pv[0], pv[1], pv[2], pv[3], q_mul, q_sh, h0, h1);",
        "        }",
        "        sm120_swar_store_u32(O + row_off + c4, o4, DIM - c4);",
        "    }",
    ])
    return _emit_kernel(
        kernel_name=kname, params=params, body_stmts=body, program_kind="swar_i8_rmsnorm_wire",
        monoid_kind=MonoidKind.RMS_SQ_SUM, epilogue_ops=(), default_block=(threads, 1, 1), smem_bytes=0,
        features=("swar_i8", "dp4a_rms_norm", "rmsnorm_wire", "zero_i2f", "zero_f2i"),
        stage_role=StageRole.RMS_NORM, output_param_names=("O", "o_scale"), weight_param_names=("W",),
        extra_helpers=(_SM120_SWAR_I8_HELPERS,), bf16=False,
        tile_config=(("num_warps", n_warps), ("dim", d_val)),
        ptr_bindings=(("X", "in_edge", "0"), ("x_scale", "in_edge", "1"), ("W", "in_edge", "2"), ("O", "out_edge", "0"), ("o_scale", "out_edge", "1")),
    )


def emit_sm120_swar_i8_swiglu_wire_cuda(
    *,
    swiglu_limit: float = 10.0,
    act_mode: Literal["i8", "blk64_i8"] = "i8",
    out_mode: Literal["i8", "blk64_i8"] = "i8",
    kernel_name: str | None = None,
) -> Sm120JitKernelSource:
    """Emit standalone SM 120 Tier-2 4x_i8 SWAR SwiGLU wire kernel with swiglu_limit clamp (0 I2F/F2I/f32_to_bf16_rn)."""
    if act_mode not in ("i8", "blk64_i8"):
        raise ValueError(f"Unsupported act_mode={act_mode!r}; expected 'i8' or 'blk64_i8'")
    if out_mode not in ("i8", "blk64_i8"):
        raise ValueError(f"Unsupported out_mode={out_mode!r}; expected 'i8' or 'blk64_i8'")
    lim = float(swiglu_limit)
    has_lim = lim > 0.0
    lim_tag = f"lim{int(round(lim * 100))}" if has_lim else "nolim"

    if act_mode == "blk64_i8" or out_mode == "blk64_i8":
        n_warps = 4
        threads = n_warps * _SM120_WARP_SIZE
        kname = _sanitize_ident(
            kernel_name or f"sm120_swar_swiglu_blk64_{act_mode}_to_{out_mode}_{lim_tag}"
        )
        g_sc_param = (
            ("const uint8_t* __restrict__ gate_sc", "gate_sc", "ptr")
            if act_mode == "blk64_i8"
            else ("const float* __restrict__ gate_sc", "gate_sc", "ptr")
        )
        u_sc_param = (
            ("const uint8_t* __restrict__ up_sc", "up_sc", "ptr")
            if act_mode == "blk64_i8"
            else ("const float* __restrict__ up_sc", "up_sc", "ptr")
        )
        o_sc_param = (
            ("uint8_t* __restrict__ o_scale", "o_scale", "ptr")
            if out_mode == "blk64_i8"
            else ("float* __restrict__ o_scale", "o_scale", "ptr")
        )
        params = [
            ("const int8_t* __restrict__ gate_q", "gate_q", "ptr"),
            g_sc_param,
            ("const int8_t* __restrict__ up_q", "up_q", "ptr"),
            u_sc_param,
            ("int8_t* __restrict__ O", "O", "ptr"),
            o_sc_param,
            ("int32_t rows", "rows", "i32"),
            ("int32_t dim", "dim", "i32"),
            ("uint32_t prng_seed", "prng_seed", "u32"),
        ]
        sg_expr = (
            "sm120_swar_ue8m0_to_f32(gate_sc[static_cast<int64_t>(row) * n_blk64 + blk])"
            if act_mode == "blk64_i8"
            else "gate_sc[row]"
        )
        su_expr = (
            "sm120_swar_ue8m0_to_f32(up_sc[static_cast<int64_t>(row) * n_blk64 + blk])"
            if act_mode == "blk64_i8"
            else "up_sc[row]"
        )
        clamp_g0 = "g0 = fminf(g0, LIM); g1 = fminf(g1, LIM);" if has_lim else ""
        clamp_u0 = "u0 = fmaxf(-LIM, fminf(LIM, u0)); u1 = fmaxf(-LIM, fminf(LIM, u1));" if has_lim else ""
        if out_mode == "blk64_i8":
            body = [
                f"    constexpr float LIM = {_fmt_f32(lim)};",
                "    (void)LIM;",
                "    const int32_t tid = static_cast<int32_t>(threadIdx.x), warp = tid >> 5, lane = tid & 31;",
                "    const int32_t n_blk64 = dim >> 6;",
                "    const int64_t gblk = static_cast<int64_t>(blockIdx.x) * 4 + warp;",
                "    const int64_t total_blks = static_cast<int64_t>(rows) * n_blk64;",
                "    if (gblk >= total_blks || n_blk64 <= 0) return;",
                "    const int32_t row = static_cast<int32_t>(gblk / n_blk64);",
                "    const int32_t blk = static_cast<int32_t>(gblk - static_cast<int64_t>(row) * n_blk64);",
                "    const int32_t c0 = (blk << 6) + (lane << 1), c1 = c0 + 1;",
                "    const int64_t row_off = static_cast<int64_t>(row) * dim;",
                f"    const float sg = {sg_expr};",
                f"    const float su = {su_expr};",
                "    float g0 = sm120_i22_to_f32_no_i2f(static_cast<int32_t>(gate_q[row_off + c0])) * sg;",
                "    float g1 = sm120_i22_to_f32_no_i2f(static_cast<int32_t>(gate_q[row_off + c1])) * sg;",
                "    float u0 = sm120_i22_to_f32_no_i2f(static_cast<int32_t>(up_q[row_off + c0])) * su;",
                "    float u1 = sm120_i22_to_f32_no_i2f(static_cast<int32_t>(up_q[row_off + c1])) * su;",
                *( [f"    {clamp_g0}", f"    {clamp_u0}"] if has_lim else [] ),
                "    const float y0 = (g0 * sm120_swar_sigmoid_no_cvt(g0)) * u0;",
                "    const float y1 = (g1 * sm120_swar_sigmoid_no_cvt(g1)) * u1;",
                "    const float amax = warp_reduce_max(fmaxf(fabsf(y0), fabsf(y1)));",
                "    uint8_t exp_u8 = 0u; float inv_s = 0.0f;",
                "    sm120_swar_amax_to_ue8m0_inv(amax, exp_u8, inv_s);",
                "    const uint32_t blk_seed = sm120_swar_hash32(prng_seed ^ (static_cast<uint32_t>(gblk) * 0x9E3779B9u));",
                "    const uint32_t h0 = sm120_swar_hash32(blk_seed ^ (static_cast<uint32_t>(lane) * 0x85EBCA6Bu));",
                "    const uint32_t h1 = sm120_swar_hash32(h0 ^ 0xA5A5A5A5u);",
                "    O[row_off + c0] = sm120_swar_f32_to_i8_opt_sr(y0 * inv_s, prng_seed, h0);",
                "    O[row_off + c1] = sm120_swar_f32_to_i8_opt_sr(y1 * inv_s, prng_seed, h1);",
                "    if (lane == 0) o_scale[gblk] = exp_u8;",
            ]
        else:
            body = [
                f"    constexpr float LIM = {_fmt_f32(lim)};",
                "    (void)LIM;",
                f"    __shared__ float sm_red[{n_warps}];",
                "    const int32_t row = static_cast<int32_t>(blockIdx.x);",
                "    const int32_t n_blk64 = dim >> 6;",
                "    if (row >= rows || n_blk64 <= 0) return;",
                "    const int32_t tid = static_cast<int32_t>(threadIdx.x), warp = tid >> 5, lane = tid & 31;",
                "    const int64_t row_off = static_cast<int64_t>(row) * dim;",
                "    float loc_amax = 0.0f;",
                f"    for (int32_t blk = warp; blk < n_blk64; blk += {n_warps}) {{",
                "        const int32_t c0 = (blk << 6) + (lane << 1), c1 = c0 + 1;",
                f"        const float sg = {sg_expr};",
                f"        const float su = {su_expr};",
                "        float g0 = sm120_i22_to_f32_no_i2f(static_cast<int32_t>(gate_q[row_off + c0])) * sg;",
                "        float g1 = sm120_i22_to_f32_no_i2f(static_cast<int32_t>(gate_q[row_off + c1])) * sg;",
                "        float u0 = sm120_i22_to_f32_no_i2f(static_cast<int32_t>(up_q[row_off + c0])) * su;",
                "        float u1 = sm120_i22_to_f32_no_i2f(static_cast<int32_t>(up_q[row_off + c1])) * su;",
                *( [f"        {clamp_g0}", f"        {clamp_u0}"] if has_lim else [] ),
                "        const float y0 = (g0 * sm120_swar_sigmoid_no_cvt(g0)) * u0;",
                "        const float y1 = (g1 * sm120_swar_sigmoid_no_cvt(g1)) * u1;",
                "        loc_amax = fmaxf(loc_amax, fmaxf(fabsf(y0), fabsf(y1)));",
                "    }",
                f"    const float row_amax = sm120_block_reduce_max<{threads}>(loc_amax, sm_red);",
                "    if (tid == 0) o_scale[row] = (row_amax > 1e-12f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;",
                "    const float inv_s = (row_amax > 1e-12f) ? (127.0f / row_amax) : 0.0f;",
                "    const uint32_t row_seed = sm120_swar_hash32(prng_seed ^ (static_cast<uint32_t>(row) * 0x9E3779B9u));",
                f"    for (int32_t blk = warp; blk < n_blk64; blk += {n_warps}) {{",
                "        const int32_t c0 = (blk << 6) + (lane << 1), c1 = c0 + 1;",
                f"        const float sg = {sg_expr};",
                f"        const float su = {su_expr};",
                "        float g0 = sm120_i22_to_f32_no_i2f(static_cast<int32_t>(gate_q[row_off + c0])) * sg;",
                "        float g1 = sm120_i22_to_f32_no_i2f(static_cast<int32_t>(gate_q[row_off + c1])) * sg;",
                "        float u0 = sm120_i22_to_f32_no_i2f(static_cast<int32_t>(up_q[row_off + c0])) * su;",
                "        float u1 = sm120_i22_to_f32_no_i2f(static_cast<int32_t>(up_q[row_off + c1])) * su;",
                *( [f"        {clamp_g0}", f"        {clamp_u0}"] if has_lim else [] ),
                "        const float y0 = (g0 * sm120_swar_sigmoid_no_cvt(g0)) * u0;",
                "        const float y1 = (g1 * sm120_swar_sigmoid_no_cvt(g1)) * u1;",
                "        const uint32_t h0 = sm120_swar_hash32(row_seed ^ (static_cast<uint32_t>(c0) * 0x85EBCA6Bu));",
                "        const uint32_t h1 = sm120_swar_hash32(h0 ^ 0xA5A5A5A5u);",
                "        O[row_off + c0] = sm120_swar_f32_to_i8_opt_sr(y0 * inv_s, prng_seed, h0);",
                "        O[row_off + c1] = sm120_swar_f32_to_i8_opt_sr(y1 * inv_s, prng_seed, h1);",
                "    }",
            ]
        return _emit_kernel(
            kernel_name=kname, params=params, body_stmts=body, program_kind="swar_swiglu_blk64",
            monoid_kind=MonoidKind.OVERWRITE, epilogue_ops=(), default_block=(threads, 1, 1), smem_bytes=0,
            features=("swar_i8", "swiglu_blk64", f"act_{act_mode}", f"out_{out_mode}", f"swiglu_limit={lim:g}", "blk64_ue8m0", "zero_i2f", "zero_f2i"),
            stage_role=StageRole.POINTWISE, output_param_names=("O", "o_scale"),
            extra_helpers=(_SM120_SWAR_I8_HELPERS,), bf16=False,
            tile_config=(("num_warps", n_warps), ("swiglu_limit", lim), ("act_mode", act_mode), ("out_mode", out_mode)),
            ptr_bindings=(("gate_q", "in_edge", "0"), ("gate_sc", "in_edge", "1"), ("up_q", "in_edge", "2"), ("up_sc", "in_edge", "3"), ("O", "out_edge", "0"), ("o_scale", "out_edge", "1")),
        )

    lim_m15, lim_e = _f32_to_q15_consts(lim) if has_lim else (0, -126)
    inv127_m15, inv127_e = _f32_to_q15_consts(1.0 / 127.0)
    n_warps = 4
    threads = n_warps * _SM120_WARP_SIZE
    kname = _sanitize_ident(kernel_name or f"sm120_swar_i8_swiglu_wire_{lim_tag}")

    params = [
        ("const int8_t* __restrict__ gate_q", "gate_q", "ptr"),
        ("const float* __restrict__ gate_sc", "gate_sc", "ptr"),
        ("const int8_t* __restrict__ up_q", "up_q", "ptr"),
        ("const float* __restrict__ up_sc", "up_sc", "ptr"),
        ("int8_t* __restrict__ O", "O", "ptr"),
        ("float* __restrict__ o_scale", "o_scale", "ptr"),
        ("int32_t rows", "rows", "i32"),
        ("int32_t dim", "dim", "i32"),
        ("uint32_t prng_seed", "prng_seed", "u32"),
    ]
    clamp_setup = [
        "            int32_t g_max_q = 127, u_max_q = 127;",
        *(
            [
                "            {",
                "                uint32_t gl_m; int32_t gl_e;",
                "                sm120_swar_mul_q15(LIM_M15, LIM_E, inv_sg_m, inv_sg_e, gl_m, gl_e);",
                "                if (gl_e < 0) g_max_q = 0;",
                "                else if (gl_e < 7) {",
                "                    const int32_t sh = 15 - gl_e;",
                "                    const uint32_t qv = (gl_m + (1u << (sh - 1))) >> sh;",
                "                    g_max_q = (qv > 127u) ? 127 : static_cast<int32_t>(qv);",
                "                }",
                "                uint32_t inv_su_m; int32_t inv_su_e;",
                "                sm120_swar_recip_u64(static_cast<uint64_t>(su_m), su_e - 15, inv_su_m, inv_su_e);",
                "                uint32_t ul_m; int32_t ul_e;",
                "                sm120_swar_mul_q15(LIM_M15, LIM_E, inv_su_m, inv_su_e, ul_m, ul_e);",
                "                if (ul_e < 0) u_max_q = 0;",
                "                else if (ul_e < 7) {",
                "                    const int32_t sh = 15 - ul_e;",
                "                    const uint32_t qv = (ul_m + (1u << (sh - 1))) >> sh;",
                "                    u_max_q = (qv > 127u) ? 127 : static_cast<int32_t>(qv);",
                "                }",
                "            }",
            ]
            if has_lim
            else []
        ),
        "            sm_g_max_q = g_max_q; sm_u_max_q = u_max_q;",
    ]
    eval_chunk = [
        "        uint32_t g4 = sm120_swar_load_u32(gate_q + row_off + c4, dim - c4);",
        "        const uint32_t u4 = sm120_swar_load_u32(up_q + row_off + c4, dim - c4);",
        *(
            [
                "        if (g_max_q < 127) {",
                "            uint32_t gc = 0u;",
                "            #pragma unroll",
                "            for (int l = 0; l < 4; ++l) {",
                "                int32_t gv = static_cast<int32_t>(static_cast<int8_t>((g4 >> (l * 8)) & 0xFFu));",
                "                if (gv > g_max_q) gv = g_max_q;",
                "                gc |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(gv))) << (l * 8);",
                "            }",
                "            g4 = gc;",
                "        }",
            ]
            if has_lim
            else []
        ),
        "        int32_t s_q4[4];",
        "        sm120_swar_silu_q4_i8x4(g4, sg_m, sg_e, inv_sg_m, inv_sg_e, s_q4);",
        "        int32_t pv[4];",
        "        #pragma unroll",
        "        for (int l = 0; l < 4; ++l) {",
        "            int32_t uv = (c4 + l < dim) ? static_cast<int32_t>(static_cast<int8_t>((u4 >> (l * 8)) & 0xFFu)) : 0;",
        *(
            [
                "            if (uv > u_max_q) uv = u_max_q;",
                "            else if (uv < -u_max_q) uv = -u_max_q;",
            ]
            if has_lim
            else []
        ),
        "            pv[l] = (c4 + l < dim) ? (s_q4[l] * uv) : 0;",
        "        }",
    ]
    body = [
        f"    constexpr uint32_t LIM_M15 = {lim_m15}u; constexpr int32_t LIM_E = {lim_e};",
        f"    constexpr uint32_t INV127_M15 = {inv127_m15}u; constexpr int32_t INV127_E = {inv127_e};",
        "    (void)LIM_M15; (void)LIM_E;",
        f"    __shared__ uint32_t sm_max[{n_warps}];",
        "    __shared__ uint32_t sm_sg_m, sm_inv_sg_m, sm_prod_m, sm_q_mul, sm_row_max;",
        "    __shared__ int32_t sm_sg_e, sm_inv_sg_e, sm_prod_e, sm_q_sh, sm_g_max_q, sm_u_max_q, sm_active;",
        "    const int32_t row = static_cast<int32_t>(blockIdx.x);",
        "    if (row >= rows || dim <= 0) return;",
        "    const int32_t tid = static_cast<int32_t>(threadIdx.x), warp = tid >> 5, lane = tid & 31;",
        "    const int64_t row_off = static_cast<int64_t>(row) * dim;",
        "    if (tid == 0) {",
        "        uint32_t sg_m, su_m; int32_t sg_e, su_e;",
        "        const bool sg_nz = sm120_swar_f32_decompose_q15(gate_sc[row], sg_m, sg_e);",
        "        const bool su_nz = sm120_swar_f32_decompose_q15(up_sc[row], su_m, su_e);",
        "        if (!sg_nz || !su_nz) {",
        "            sm_active = 0; o_scale[row] = 0.0f;",
        "        } else {",
        "            sm_active = 1;",
        "            uint32_t inv_sg_m; int32_t inv_sg_e;",
        "            sm120_swar_recip_u64(static_cast<uint64_t>(sg_m), sg_e - 15, inv_sg_m, inv_sg_e);",
        "            uint32_t pm; int32_t pe;",
        "            sm120_swar_mul_q15(sg_m, sg_e, su_m, su_e, pm, pe);",
        "            sm_sg_m = sg_m; sm_sg_e = sg_e;",
        "            sm_inv_sg_m = inv_sg_m; sm_inv_sg_e = inv_sg_e;",
        "            sm_prod_m = pm; sm_prod_e = pe;",
        *clamp_setup,
        "        }",
        "    }",
        "    __syncthreads();",
        "    if (sm_active == 0) {",
        f"        for (int32_t c4 = tid * 4; c4 < dim; c4 += {threads * 4}) sm120_swar_store_u32(O + row_off + c4, 0u, dim - c4);",
        "        return;",
        "    }",
        "    const uint32_t sg_m = sm_sg_m, inv_sg_m = sm_inv_sg_m;",
        "    const int32_t sg_e = sm_sg_e, inv_sg_e = sm_inv_sg_e;",
        "    const int32_t g_max_q = sm_g_max_q, u_max_q = sm_u_max_q;",
        "    (void)g_max_q; (void)u_max_q;",
        "    uint32_t lmax = 0u;",
        f"    for (int32_t c4 = tid * 4; c4 < dim; c4 += {threads * 4}) {{",
        *eval_chunk,
        "        #pragma unroll",
        "        for (int l = 0; l < 4; ++l) {",
        "            const uint32_t ap = (pv[l] < 0) ? (0u - static_cast<uint32_t>(pv[l])) : static_cast<uint32_t>(pv[l]);",
        "            if (ap > lmax) lmax = ap;",
        "        }",
        "    }",
        "    lmax = sm120_swar_warp_max_u32(lmax);",
        "    if (lane == 0) sm_max[warp] = lmax;",
        "    __syncthreads();",
        "    if (warp == 0) {",
        f"        const uint32_t rmax = sm120_swar_warp_max_u32((lane < {n_warps}) ? sm_max[lane] : 0u);",
        "        if (lane == 0) {",
        "            sm_row_max = rmax;",
        "            if (rmax == 0u) {",
        "                o_scale[row] = 0.0f; sm_q_mul = 0u; sm_q_sh = 16;",
        "            } else {",
        "                uint32_t inv_m; int32_t inv_e;",
        "                sm120_swar_recip_u64(static_cast<uint64_t>(rmax), 0, inv_m, inv_e);",
        "                sm_q_mul = 127u * inv_m;",
        "                sm_q_sh = 15 - inv_e;",
        "                uint32_t rm_m, r127_m, os_m; int32_t rm_e, r127_e, os_e;",
        "                sm120_swar_u32_decompose_q15(rmax, rm_m, rm_e);",
        "                sm120_swar_mul_q15(rm_m, rm_e, INV127_M15, INV127_E, r127_m, r127_e);",
        "                sm120_swar_mul_q15(r127_m, r127_e, sm_prod_m, sm_prod_e, os_m, os_e);",
        "                o_scale[row] = sm120_swar_u32_exp_to_f32(os_m, os_e - 19);",
        "            }",
        "        }",
        "    }",
        "    __syncthreads();",
        "    const uint32_t row_max = sm_row_max, q_mul = sm_q_mul;",
        "    const int32_t q_sh = sm_q_sh;",
        "    const uint32_t row_seed = sm120_swar_hash32(prng_seed ^ (static_cast<uint32_t>(row) * 0x9E3779B9u));",
        f"    for (int32_t c4 = tid * 4; c4 < dim; c4 += {threads * 4}) {{",
        "        uint32_t o4 = 0u;",
        "        if (row_max > 0u) {",
        *eval_chunk,
        "            const uint32_t h0 = sm120_swar_hash32(row_seed ^ (static_cast<uint32_t>(c4 >> 2) * 0x85EBCA6Bu));",
        "            const uint32_t h1 = sm120_swar_hash32(h0 ^ 0xA5A5A5A5u);",
        "            o4 = sm120_swar_sr_quant_full_i8x4(pv[0], pv[1], pv[2], pv[3], q_mul, q_sh, h0, h1);",
        "        }",
        "        sm120_swar_store_u32(O + row_off + c4, o4, dim - c4);",
        "    }",
    ]
    return _emit_kernel(
        kernel_name=kname, params=params, body_stmts=body, program_kind="swar_i8_swiglu_wire",
        monoid_kind=MonoidKind.OVERWRITE, epilogue_ops=(), default_block=(threads, 1, 1), smem_bytes=0,
        features=("swar_i8", "prmt_even_residual_swiglu", "swiglu_wire", f"swiglu_limit={lim:g}", "zero_i2f", "zero_f2i"),
        stage_role=StageRole.POINTWISE, output_param_names=("O", "o_scale"),
        extra_helpers=(_SM120_SWAR_I8_HELPERS,), bf16=False,
        tile_config=(("num_warps", n_warps), ("swiglu_limit", lim)),
        ptr_bindings=(("gate_q", "in_edge", "0"), ("gate_sc", "in_edge", "1"), ("up_q", "in_edge", "2"), ("up_sc", "in_edge", "3"), ("O", "out_edge", "0"), ("o_scale", "out_edge", "1")),
    )


def emit_sm120_swar_i8_residual_add_wire_cuda(
    *,
    kernel_name: str | None = None,
) -> Sm120JitKernelSource:
    """Emit standalone SM 120 Tier-2 4x_i8 SWAR weighted residual add wire kernel (0 I2F/F2I/f32_to_bf16_rn)."""
    inv127_m15, inv127_e = _f32_to_q15_consts(1.0 / 127.0)
    n_warps = 4
    threads = n_warps * _SM120_WARP_SIZE
    kname = _sanitize_ident(kernel_name or "sm120_swar_i8_residual_add_wire")

    params = [
        ("const int8_t* __restrict__ acc_q", "acc_q", "ptr"),
        ("const float* __restrict__ acc_sc", "acc_sc", "ptr"),
        ("const int8_t* __restrict__ src_q", "src_q", "ptr"),
        ("const float* __restrict__ src_sc", "src_sc", "ptr"),
        ("const float* __restrict__ row_weights", "row_weights", "ptr"),
        ("int8_t* __restrict__ out_q", "out_q", "ptr"),
        ("float* __restrict__ out_sc", "out_sc", "ptr"),
        ("int32_t rows", "rows", "i32"),
        ("int32_t dim", "dim", "i32"),
        ("float alpha", "alpha", "f32"),
        ("uint32_t prng_seed", "prng_seed", "u32"),
    ]
    body = [
        f"    constexpr uint32_t INV127_M15 = {inv127_m15}u; constexpr int32_t INV127_E = {inv127_e};",
        f"    __shared__ uint32_t sm_max[{n_warps}];",
        "    __shared__ int32_t sm_wa, sm_wb, sm_emax, sm_q_sh;",
        "    __shared__ uint32_t sm_q_mul, sm_row_max;",
        "    const int32_t row = static_cast<int32_t>(blockIdx.x);",
        "    if (row >= rows || dim <= 0) return;",
        "    const int32_t tid = static_cast<int32_t>(threadIdx.x), warp = tid >> 5, lane = tid & 31;",
        "    const int64_t row_off = static_cast<int64_t>(row) * dim;",
        "    if (tid == 0) {",
        "        uint32_t sa_m, sb_m; int32_t sa_e, sb_e, sa_sgn, sb_sgn;",
        "        const bool sa_nz = sm120_swar_f32_decompose_q15_signed(acc_sc[row], sa_m, sa_e, sa_sgn);",
        "        bool sb_nz = sm120_swar_f32_decompose_q15_signed(src_sc[row], sb_m, sb_e, sb_sgn);",
        "        uint32_t al_m; int32_t al_e, al_sgn;",
        "        if (sm120_swar_f32_decompose_q15_signed(alpha, al_m, al_e, al_sgn)) {",
        "            sb_sgn *= al_sgn;",
        "            if (sb_nz) sm120_swar_mul_q15(sb_m, sb_e, al_m, al_e, sb_m, sb_e);",
        "        } else { sb_nz = false; sb_m = 0u; }",
        "        if (row_weights != nullptr && sb_nz) {",
        "            uint32_t rw_m; int32_t rw_e, rw_sgn;",
        "            if (sm120_swar_f32_decompose_q15_signed(row_weights[row], rw_m, rw_e, rw_sgn)) {",
        "                sb_sgn *= rw_sgn;",
        "                sm120_swar_mul_q15(sb_m, sb_e, rw_m, rw_e, sb_m, sb_e);",
        "            } else { sb_nz = false; sb_m = 0u; }",
        "        }",
        "        const int32_t emax = (sa_nz && sb_nz) ? ((sa_e > sb_e) ? sa_e : sb_e) : (sa_nz ? sa_e : sb_e);",
        "        const int32_t da = emax - sa_e, db = emax - sb_e;",
        "        sm_emax = emax;",
        "        sm_wa = (sa_nz && da >= 0 && da < 21) ? (sa_sgn * static_cast<int32_t>((sa_m << 6) >> da)) : 0;",
        "        sm_wb = (sb_nz && db >= 0 && db < 21) ? (sb_sgn * static_cast<int32_t>((sb_m << 6) >> db)) : 0;",
        "    }",
        "    __syncthreads();",
        "    const int32_t wa = sm_wa, wb = sm_wb, emax = sm_emax;",
        "    if (wa == 0 && wb == 0) {",
        "        if (tid == 0) out_sc[row] = 0.0f;",
        f"        for (int32_t c4 = tid * 4; c4 < dim; c4 += {threads * 4}) sm120_swar_store_u32(out_q + row_off + c4, 0u, dim - c4);",
        "        return;",
        "    }",
        "    uint32_t lmax = 0u;",
        f"    for (int32_t c4 = tid * 4; c4 < dim; c4 += {threads * 4}) {{",
        "        const uint32_t a4 = (wa != 0) ? sm120_swar_load_u32(acc_q + row_off + c4, dim - c4) : 0u;",
        "        const uint32_t b4 = (wb != 0) ? sm120_swar_load_u32(src_q + row_off + c4, dim - c4) : 0u;",
        "        #pragma unroll",
        "        for (int l = 0; l < 4; ++l) {",
        "            if (c4 + l < dim) {",
        "                const int32_t acc = static_cast<int32_t>(static_cast<int8_t>((a4 >> (l * 8)) & 0xFFu)) * wa + static_cast<int32_t>(static_cast<int8_t>((b4 >> (l * 8)) & 0xFFu)) * wb;",
        "                const uint32_t mag = (acc < 0) ? (0u - static_cast<uint32_t>(acc)) : static_cast<uint32_t>(acc);",
        "                if (mag > lmax) lmax = mag;",
        "            }",
        "        }",
        "    }",
        "    lmax = sm120_swar_warp_max_u32(lmax);",
        "    if (lane == 0) sm_max[warp] = lmax;",
        "    __syncthreads();",
        "    if (warp == 0) {",
        f"        const uint32_t rmax = sm120_swar_warp_max_u32((lane < {n_warps}) ? sm_max[lane] : 0u);",
        "        if (lane == 0) {",
        "            sm_row_max = rmax;",
        "            if (rmax == 0u) {",
        "                out_sc[row] = 0.0f; sm_q_mul = 0u; sm_q_sh = 16;",
        "            } else {",
        "                uint32_t inv_m; int32_t inv_e;",
        "                sm120_swar_recip_u64(static_cast<uint64_t>(rmax), 0, inv_m, inv_e);",
        "                sm_q_mul = 127u * inv_m;",
        "                sm_q_sh = 15 - inv_e;",
        "                uint32_t rm_m, os_m; int32_t rm_e, os_e;",
        "                sm120_swar_u32_decompose_q15(rmax, rm_m, rm_e);",
        "                sm120_swar_mul_q15(rm_m, rm_e, INV127_M15, INV127_E, os_m, os_e);",
        "                out_sc[row] = sm120_swar_u32_exp_to_f32(os_m, os_e + emax - 36);",
        "            }",
        "        }",
        "    }",
        "    __syncthreads();",
        "    const uint32_t row_max = sm_row_max, q_mul = sm_q_mul;",
        "    const int32_t q_sh = sm_q_sh;",
        "    const uint32_t row_seed = sm120_swar_hash32(prng_seed ^ (static_cast<uint32_t>(row) * 0x9E3779B9u));",
        f"    for (int32_t c4 = tid * 4; c4 < dim; c4 += {threads * 4}) {{",
        "        uint32_t o4 = 0u;",
        "        if (row_max > 0u) {",
        "            const uint32_t a4 = (wa != 0) ? sm120_swar_load_u32(acc_q + row_off + c4, dim - c4) : 0u;",
        "            const uint32_t b4 = (wb != 0) ? sm120_swar_load_u32(src_q + row_off + c4, dim - c4) : 0u;",
        "            int32_t av[4];",
        "            #pragma unroll",
        "            for (int l = 0; l < 4; ++l) {",
        "                av[l] = (c4 + l < dim) ? (static_cast<int32_t>(static_cast<int8_t>((a4 >> (l * 8)) & 0xFFu)) * wa + static_cast<int32_t>(static_cast<int8_t>((b4 >> (l * 8)) & 0xFFu)) * wb) : 0;",
        "            }",
        "            const uint32_t h0 = sm120_swar_hash32(row_seed ^ (static_cast<uint32_t>(c4 >> 2) * 0x85EBCA6Bu));",
        "            const uint32_t h1 = sm120_swar_hash32(h0 ^ 0xA5A5A5A5u);",
        "            o4 = sm120_swar_sr_quant_full_i8x4(av[0], av[1], av[2], av[3], q_mul, q_sh, h0, h1);",
        "        }",
        "        sm120_swar_store_u32(out_q + row_off + c4, o4, dim - c4);",
        "    }",
    ]
    return _emit_kernel(
        kernel_name=kname, params=params, body_stmts=body, program_kind="swar_i8_residual_add_wire",
        monoid_kind=MonoidKind.C0_ADD, epilogue_ops=(), default_block=(threads, 1, 1), smem_bytes=0,
        features=("swar_i8", "swar_sr_residual_add", "residual_add_wire", "zero_i2f", "zero_f2i"),
        stage_role=StageRole.POINTWISE, output_param_names=("out_q", "out_sc"),
        extra_helpers=(_SM120_SWAR_I8_HELPERS,), bf16=False,
        tile_config=(("num_warps", n_warps),),
        ptr_bindings=(("acc_q", "in_edge", "0"), ("acc_sc", "in_edge", "1"), ("src_q", "in_edge", "2"), ("src_sc", "in_edge", "3"), ("row_weights", "in_edge", "4"), ("out_q", "out_edge", "0"), ("out_sc", "out_edge", "1")),
    )


def emit_sm120_swar_weighted_sum_k_blk64_i8_cuda(
    *,
    max_k: int = 8,
    act_mode: Literal["i8", "blk64_i8"] = "blk64_i8",
    out_mode: Literal["i8", "blk64_i8"] = "blk64_i8",
    kernel_name: str | None = None,
) -> Sm120JitKernelSource:
    """Emit SM 120 SWAR K-way weighted sum with ``blk64_i8`` UE8M0 input and/or output wires (0 I2F/F2I/BF16)."""
    mk = int(max_k)
    if mk < 1 or mk > 16:
        raise ValueError(f"max_k must be in [1, 16], got {max_k}")
    if act_mode not in ("i8", "blk64_i8"):
        raise ValueError(f"Unsupported act_mode={act_mode!r}; expected 'i8' or 'blk64_i8'")
    if out_mode not in ("i8", "blk64_i8"):
        raise ValueError(f"Unsupported out_mode={out_mode!r}; expected 'i8' or 'blk64_i8'")
    n_warps = 4
    threads = n_warps * _SM120_WARP_SIZE
    kname = _sanitize_ident(
        kernel_name or f"sm120_swar_weighted_sum_k{mk}_blk64_{act_mode}_to_{out_mode}"
    )
    x_sc_param = (
        ("const uint8_t* __restrict__ X_sc", "X_sc", "ptr")
        if act_mode == "blk64_i8"
        else ("const float* __restrict__ X_sc", "X_sc", "ptr")
    )
    o_sc_param = (
        ("uint8_t* __restrict__ out_sc", "out_sc", "ptr")
        if out_mode == "blk64_i8"
        else ("float* __restrict__ out_sc", "out_sc", "ptr")
    )
    params = [
        ("const int8_t* __restrict__ X_q", "X_q", "ptr"),
        x_sc_param,
        ("const float* __restrict__ weights", "weights", "ptr"),
        ("int8_t* __restrict__ out_q", "out_q", "ptr"),
        o_sc_param,
        ("int32_t rows", "rows", "i32"),
        ("int32_t k_active", "k_active", "i32"),
        ("int32_t dim", "dim", "i32"),
        ("uint32_t prng_seed", "prng_seed", "u32"),
    ]
    sk_expr = (
        "sm120_swar_ue8m0_to_f32(X_sc[(rk_base + k) * n_blk64 + blk])"
        if act_mode == "blk64_i8"
        else "X_sc[rk_base + k]"
    )
    if out_mode == "blk64_i8":
        body = [
            f"    constexpr int32_t MAX_K = {mk};",
            "    const int32_t tid = static_cast<int32_t>(threadIdx.x), warp = tid >> 5, lane = tid & 31;",
            "    const int32_t n_blk64 = dim >> 6;",
            "    const int64_t gblk = static_cast<int64_t>(blockIdx.x) * 4 + warp;",
            "    const int64_t total_blks = static_cast<int64_t>(rows) * n_blk64;",
            "    if (gblk >= total_blks || n_blk64 <= 0) return;",
            "    const int32_t row = static_cast<int32_t>(gblk / n_blk64);",
            "    const int32_t blk = static_cast<int32_t>(gblk - static_cast<int64_t>(row) * n_blk64);",
            "    const int32_t c0 = (blk << 6) + (lane << 1), c1 = c0 + 1;",
            "    const int32_t k_eff = (k_active < MAX_K) ? k_active : MAX_K;",
            "    const int64_t rk_base = static_cast<int64_t>(row) * k_active;",
            "    const int64_t row_off = static_cast<int64_t>(row) * dim;",
            "    float acc0 = 0.0f, acc1 = 0.0f;",
            "    for (int32_t k = 0; k < k_eff; ++k) {",
            f"        float sk = {sk_expr};",
            "        if (weights != nullptr) sk *= weights[rk_base + k];",
            "        if (sk == 0.0f) continue;",
            "        const int64_t x_off = (rk_base + k) * dim;",
            "        acc0 = fmaf(sm120_i22_to_f32_no_i2f(static_cast<int32_t>(X_q[x_off + c0])), sk, acc0);",
            "        acc1 = fmaf(sm120_i22_to_f32_no_i2f(static_cast<int32_t>(X_q[x_off + c1])), sk, acc1);",
            "    }",
            "    const float amax = warp_reduce_max(fmaxf(fabsf(acc0), fabsf(acc1)));",
            "    uint8_t exp_u8 = 0u; float inv_s = 0.0f;",
            "    sm120_swar_amax_to_ue8m0_inv(amax, exp_u8, inv_s);",
            "    const uint32_t blk_seed = sm120_swar_hash32(prng_seed ^ (static_cast<uint32_t>(gblk) * 0x9E3779B9u));",
            "    const uint32_t h0 = sm120_swar_hash32(blk_seed ^ (static_cast<uint32_t>(lane) * 0x85EBCA6Bu));",
            "    const uint32_t h1 = sm120_swar_hash32(h0 ^ 0xA5A5A5A5u);",
            "    out_q[row_off + c0] = sm120_swar_f32_to_i8_opt_sr(acc0 * inv_s, prng_seed, h0);",
            "    out_q[row_off + c1] = sm120_swar_f32_to_i8_opt_sr(acc1 * inv_s, prng_seed, h1);",
            "    if (lane == 0) out_sc[gblk] = exp_u8;",
        ]
    else:
        body = [
            f"    constexpr int32_t MAX_K = {mk};",
            f"    __shared__ float sm_red[{n_warps}];",
            "    const int32_t row = static_cast<int32_t>(blockIdx.x);",
            "    const int32_t n_blk64 = dim >> 6;",
            "    if (row >= rows || n_blk64 <= 0) return;",
            "    const int32_t tid = static_cast<int32_t>(threadIdx.x), warp = tid >> 5, lane = tid & 31;",
            "    const int32_t k_eff = (k_active < MAX_K) ? k_active : MAX_K;",
            "    const int64_t rk_base = static_cast<int64_t>(row) * k_active;",
            "    const int64_t row_off = static_cast<int64_t>(row) * dim;",
            "    float loc_amax = 0.0f;",
            f"    for (int32_t blk = warp; blk < n_blk64; blk += {n_warps}) {{",
            "        const int32_t c0 = (blk << 6) + (lane << 1), c1 = c0 + 1;",
            "        float acc0 = 0.0f, acc1 = 0.0f;",
            "        for (int32_t k = 0; k < k_eff; ++k) {",
            f"            float sk = {sk_expr};",
            "            if (weights != nullptr) sk *= weights[rk_base + k];",
            "            if (sk == 0.0f) continue;",
            "            const int64_t x_off = (rk_base + k) * dim;",
            "            acc0 = fmaf(sm120_i22_to_f32_no_i2f(static_cast<int32_t>(X_q[x_off + c0])), sk, acc0);",
            "            acc1 = fmaf(sm120_i22_to_f32_no_i2f(static_cast<int32_t>(X_q[x_off + c1])), sk, acc1);",
            "        }",
            "        loc_amax = fmaxf(loc_amax, fmaxf(fabsf(acc0), fabsf(acc1)));",
            "    }",
            f"    const float row_amax = sm120_block_reduce_max<{threads}>(loc_amax, sm_red);",
            "    if (tid == 0) out_sc[row] = (row_amax > 1e-12f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;",
            "    const float inv_s = (row_amax > 1e-12f) ? (127.0f / row_amax) : 0.0f;",
            "    const uint32_t row_seed = sm120_swar_hash32(prng_seed ^ (static_cast<uint32_t>(row) * 0x9E3779B9u));",
            f"    for (int32_t blk = warp; blk < n_blk64; blk += {n_warps}) {{",
            "        const int32_t c0 = (blk << 6) + (lane << 1), c1 = c0 + 1;",
            "        float acc0 = 0.0f, acc1 = 0.0f;",
            "        for (int32_t k = 0; k < k_eff; ++k) {",
            f"            float sk = {sk_expr};",
            "            if (weights != nullptr) sk *= weights[rk_base + k];",
            "            if (sk == 0.0f) continue;",
            "            const int64_t x_off = (rk_base + k) * dim;",
            "            acc0 = fmaf(sm120_i22_to_f32_no_i2f(static_cast<int32_t>(X_q[x_off + c0])), sk, acc0);",
            "            acc1 = fmaf(sm120_i22_to_f32_no_i2f(static_cast<int32_t>(X_q[x_off + c1])), sk, acc1);",
            "        }",
            "        const uint32_t h0 = sm120_swar_hash32(row_seed ^ (static_cast<uint32_t>(c0) * 0x85EBCA6Bu));",
            "        const uint32_t h1 = sm120_swar_hash32(h0 ^ 0xA5A5A5A5u);",
            "        out_q[row_off + c0] = sm120_swar_f32_to_i8_opt_sr(acc0 * inv_s, prng_seed, h0);",
            "        out_q[row_off + c1] = sm120_swar_f32_to_i8_opt_sr(acc1 * inv_s, prng_seed, h1);",
            "    }",
        ]
    return _emit_kernel(
        kernel_name=kname, params=params, body_stmts=body, program_kind="swar_weighted_sum_k_blk64",
        monoid_kind=MonoidKind.C0_ADD, epilogue_ops=(), default_block=(threads, 1, 1), smem_bytes=0,
        features=("swar_i8", f"weighted_sum_k{mk}", f"act_{act_mode}", f"out_{out_mode}", "blk64_ue8m0", "zero_i2f", "zero_f2i"),
        stage_role=StageRole.POINTWISE, output_param_names=("out_q", "out_sc"),
        extra_helpers=(_SM120_SWAR_I8_HELPERS,), bf16=False,
        tile_config=(("num_warps", n_warps), ("max_k", mk), ("act_mode", act_mode), ("out_mode", out_mode)),
        ptr_bindings=(("X_q", "in_edge", "0"), ("X_sc", "in_edge", "1"), ("weights", "in_edge", "2"), ("out_q", "out_edge", "0"), ("out_sc", "out_edge", "1")),
    )


def emit_sm120_swar_i8_weighted_sum_k_cuda(
    *,
    max_k: int = 8,
    act_mode: Literal["i8", "blk64_i8"] = "i8",
    out_mode: Literal["i8", "bf16", "blk64_i8"] = "i8",
    kernel_name: str | None = None,
) -> Sm120JitKernelSource:
    """Emit standalone SM 120 Tier-2 4x_i8 SWAR K-way weighted sum kernel (0 I2F/F2I/f32_to_bf16_rn)."""
    if act_mode == "blk64_i8" or out_mode == "blk64_i8":
        if out_mode == "bf16":
            raise ValueError("act_mode='blk64_i8' with out_mode='bf16' is not supported; use out_mode='i8' or 'blk64_i8'")
        return emit_sm120_swar_weighted_sum_k_blk64_i8_cuda(
            max_k=max_k,
            act_mode=act_mode,
            out_mode=out_mode,
            kernel_name=kernel_name,
        )
    mk = int(max_k)
    if mk < 1 or mk > 16:
        raise ValueError(f"max_k must be in [1, 16], got {max_k}")
    if out_mode not in ("i8", "bf16"):
        raise ValueError(f"Unsupported out_mode={out_mode!r}; expected 'i8', 'bf16', or 'blk64_i8'")
    inv127_m15, inv127_e = _f32_to_q15_consts(1.0 / 127.0)
    n_warps = 4
    threads = n_warps * _SM120_WARP_SIZE
    kname = _sanitize_ident(kernel_name or f"sm120_swar_i8_weighted_sum_k{mk}_{out_mode}")

    if out_mode == "i8":
        params = [
            ("const int8_t* __restrict__ X_q", "X_q", "ptr"),
            ("const float* __restrict__ X_sc", "X_sc", "ptr"),
            ("const float* __restrict__ weights", "weights", "ptr"),
            ("int8_t* __restrict__ out_q", "out_q", "ptr"),
            ("float* __restrict__ out_sc", "out_sc", "ptr"),
            ("int32_t rows", "rows", "i32"),
            ("int32_t k_active", "k_active", "i32"),
            ("int32_t dim", "dim", "i32"),
            ("uint32_t prng_seed", "prng_seed", "u32"),
        ]
        out_pnames = ("out_q", "out_sc")
        pbinds = (("X_q", "in_edge", "0"), ("X_sc", "in_edge", "1"), ("weights", "in_edge", "2"), ("out_q", "out_edge", "0"), ("out_sc", "out_edge", "1"))
    else:
        params = [
            ("const int8_t* __restrict__ X_q", "X_q", "ptr"),
            ("const float* __restrict__ X_sc", "X_sc", "ptr"),
            ("const float* __restrict__ weights", "weights", "ptr"),
            ("uint16_t* __restrict__ out_bf16", "out_bf16", "ptr"),
            ("int32_t rows", "rows", "i32"),
            ("int32_t k_active", "k_active", "i32"),
            ("int32_t dim", "dim", "i32"),
        ]
        out_pnames = ("out_bf16",)
        pbinds = (("X_q", "in_edge", "0"), ("X_sc", "in_edge", "1"), ("weights", "in_edge", "2"), ("out_bf16", "out_edge", "0"))

    body = [
        f"    constexpr int32_t MAX_K = {mk};",
        f"    constexpr uint32_t INV127_M15 = {inv127_m15}u; constexpr int32_t INV127_E = {inv127_e};",
        "    (void)INV127_M15; (void)INV127_E;",
        f"    __shared__ int32_t sm_wk[MAX_K];",
        "    __shared__ int32_t sm_emax, sm_any;",
        *(
            [
                f"    __shared__ uint32_t sm_max[{n_warps}];",
                "    __shared__ uint32_t sm_q_mul, sm_row_max;",
                "    __shared__ int32_t sm_q_sh;",
            ]
            if out_mode == "i8"
            else []
        ),
        "    const int32_t row = static_cast<int32_t>(blockIdx.x);",
        "    if (row >= rows || dim <= 0) return;",
        "    const int32_t tid = static_cast<int32_t>(threadIdx.x), warp = tid >> 5, lane = tid & 31;",
        "    (void)warp; (void)lane;",
        "    const int32_t k_eff = (k_active < MAX_K) ? k_active : MAX_K;",
        "    const int64_t row_off = static_cast<int64_t>(row) * dim;",
        "    const int64_t rk_base = static_cast<int64_t>(row) * k_active;",
        "    if (tid == 0) {",
        "        uint32_t em[MAX_K]; int32_t ee[MAX_K], es[MAX_K]; bool enz[MAX_K];",
        "        int32_t emax = -126; int32_t any_nz = 0;",
        "        for (int32_t k = 0; k < k_eff; ++k) {",
        "            uint32_t sm; int32_t se, ss;",
        "            bool nz = sm120_swar_f32_decompose_q15_signed(X_sc[rk_base + k], sm, se, ss);",
        "            if (nz && weights != nullptr) {",
        "                uint32_t wm; int32_t we, ws;",
        "                if (sm120_swar_f32_decompose_q15_signed(weights[rk_base + k], wm, we, ws)) {",
        "                    ss *= ws;",
        "                    sm120_swar_mul_q15(sm, se, wm, we, sm, se);",
        "                } else { nz = false; sm = 0u; }",
        "            }",
        "            em[k] = sm; ee[k] = se; es[k] = ss; enz[k] = nz;",
        "            if (nz) { if (!any_nz || se > emax) emax = se; any_nz = 1; }",
        "        }",
        "        sm_emax = emax; sm_any = any_nz;",
        "        for (int32_t k = 0; k < k_eff; ++k) {",
        "            const int32_t de = emax - ee[k];",
        "            sm_wk[k] = (enz[k] && de >= 0 && de < 18) ? (es[k] * static_cast<int32_t>((em[k] << 3) >> de)) : 0;",
        "        }",
        "    }",
        "    __syncthreads();",
        "    if (sm_any == 0 || k_eff <= 0) {",
        *(
            [
                "        if (tid == 0) out_sc[row] = 0.0f;",
                f"        for (int32_t c4 = tid * 4; c4 < dim; c4 += {threads * 4}) sm120_swar_store_u32(out_q + row_off + c4, 0u, dim - c4);",
            ]
            if out_mode == "i8"
            else [
                f"        for (int32_t c = tid; c < dim; c += {threads}) out_bf16[row_off + c] = static_cast<uint16_t>(0u);",
            ]
        ),
        "        return;",
        "    }",
        "    const int32_t emax = sm_emax;",
    ]
    accum_loop = [
        "        int32_t av[4] = {0, 0, 0, 0};",
        "        for (int32_t k = 0; k < k_eff; ++k) {",
        "            const int32_t wk = sm_wk[k];",
        "            if (wk == 0) continue;",
        "            const int64_t x_off = (rk_base + k) * dim + c4;",
        "            const uint32_t x4 = sm120_swar_load_u32(X_q + x_off, dim - c4);",
        "            #pragma unroll",
        "            for (int l = 0; l < 4; ++l) {",
        "                av[l] += static_cast<int32_t>(static_cast<int8_t>((x4 >> (l * 8)) & 0xFFu)) * wk;",
        "            }",
        "        }",
    ]
    if out_mode == "i8":
        body.extend([
            "    uint32_t lmax = 0u;",
            f"    for (int32_t c4 = tid * 4; c4 < dim; c4 += {threads * 4}) {{",
            *accum_loop,
            "        #pragma unroll",
            "        for (int l = 0; l < 4; ++l) {",
            "            if (c4 + l < dim) {",
            "                const uint32_t mag = (av[l] < 0) ? (0u - static_cast<uint32_t>(av[l])) : static_cast<uint32_t>(av[l]);",
            "                if (mag > lmax) lmax = mag;",
            "            }",
            "        }",
            "    }",
            "    lmax = sm120_swar_warp_max_u32(lmax);",
            "    if (lane == 0) sm_max[warp] = lmax;",
            "    __syncthreads();",
            "    if (warp == 0) {",
            f"        const uint32_t rmax = sm120_swar_warp_max_u32((lane < {n_warps}) ? sm_max[lane] : 0u);",
            "        if (lane == 0) {",
            "            sm_row_max = rmax;",
            "            if (rmax == 0u) {",
            "                out_sc[row] = 0.0f; sm_q_mul = 0u; sm_q_sh = 16;",
            "            } else {",
            "                uint32_t inv_m; int32_t inv_e;",
            "                sm120_swar_recip_u64(static_cast<uint64_t>(rmax), 0, inv_m, inv_e);",
            "                sm_q_mul = 127u * inv_m;",
            "                sm_q_sh = 15 - inv_e;",
            "                uint32_t rm_m, os_m; int32_t rm_e, os_e;",
            "                sm120_swar_u32_decompose_q15(rmax, rm_m, rm_e);",
            "                sm120_swar_mul_q15(rm_m, rm_e, INV127_M15, INV127_E, os_m, os_e);",
            "                out_sc[row] = sm120_swar_u32_exp_to_f32(os_m, os_e + emax - 33);",
            "            }",
            "        }",
            "    }",
            "    __syncthreads();",
            "    const uint32_t row_max = sm_row_max, q_mul = sm_q_mul;",
            "    const int32_t q_sh = sm_q_sh;",
            "    const uint32_t row_seed = sm120_swar_hash32(prng_seed ^ (static_cast<uint32_t>(row) * 0x9E3779B9u));",
            f"    for (int32_t c4 = tid * 4; c4 < dim; c4 += {threads * 4}) {{",
            "        uint32_t o4 = 0u;",
            "        if (row_max > 0u) {",
            *accum_loop,
            "            const uint32_t h0 = sm120_swar_hash32(row_seed ^ (static_cast<uint32_t>(c4 >> 2) * 0x85EBCA6Bu));",
            "            const uint32_t h1 = sm120_swar_hash32(h0 ^ 0xA5A5A5A5u);",
            "            o4 = sm120_swar_sr_quant_full_i8x4(av[0], av[1], av[2], av[3], q_mul, q_sh, h0, h1);",
            "        }",
            "        sm120_swar_store_u32(out_q + row_off + c4, o4, dim - c4);",
            "    }",
        ])
    else:
        body.extend([
            f"    for (int32_t c4 = tid * 4; c4 < dim; c4 += {threads * 4}) {{",
            *accum_loop,
            "        #pragma unroll",
            "        for (int l = 0; l < 4; ++l) {",
            "            if (c4 + l < dim) out_bf16[row_off + c4 + l] = sm120_swar_i32_exp_to_bf16(av[l], emax - 18);",
            "        }",
            "    }",
        ])

    return _emit_kernel(
        kernel_name=kname, params=params, body_stmts=body, program_kind="swar_i8_weighted_sum_k",
        monoid_kind=MonoidKind.C0_ADD, epilogue_ops=(), default_block=(threads, 1, 1), smem_bytes=0,
        features=("swar_i8", f"weighted_sum_k{mk}", f"out_{out_mode}", "zero_i2f", "zero_f2i"),
        stage_role=StageRole.POINTWISE, output_param_names=out_pnames,
        extra_helpers=(_SM120_SWAR_I8_HELPERS,), bf16=False,
        tile_config=(("num_warps", n_warps), ("max_k", mk)),
        ptr_bindings=pbinds,
    )


def emit_sm120_swar_i8_gumbel_max_wire_cuda(
    *,
    kernel_name: str | None = None,
) -> Sm120JitKernelSource:
    """Emit standalone SM 120 Tier-2 clipped-window 4x_i8 SWAR Gumbel-Max / greedy argmax wire kernel (0 I2F/F2I)."""
    n_warps = 8
    threads = n_warps * _SM120_WARP_SIZE
    kname = _sanitize_ident(kernel_name or "sm120_swar_i8_gumbel_max_wire")

    params = [
        ("const int8_t* __restrict__ X", "X", "ptr"),
        ("const float* __restrict__ x_scale", "x_scale", "ptr"),
        ("int32_t* __restrict__ O", "O", "ptr"),
        ("int32_t rows", "rows", "i32"),
        ("int32_t vocab_size", "vocab_size", "i32"),
        ("float temperature", "temperature", "f32"),
        ("float gumbel_window", "gumbel_window", "f32"),
        ("uint32_t prng_seed", "prng_seed", "u32"),
    ]
    body = [
        f"    __shared__ int32_t sm_key[{n_warps}];",
        f"    __shared__ int32_t sm_id[{n_warps}];",
        "    __shared__ uint32_t sm_r_m15;",
        "    __shared__ int32_t sm_r_e, sm_win_q44, sm_sx_sgn, sm_sx_nz, sm_row_max;",
        "    const int32_t row = static_cast<int32_t>(blockIdx.x);",
        "    if (row >= rows || vocab_size <= 0) return;",
        "    const int32_t tid = static_cast<int32_t>(threadIdx.x), warp = tid >> 5, lane = tid & 31;",
        "    const int64_t row_off = static_cast<int64_t>(row) * vocab_size;",
        "    const uint32_t t_bits = __float_as_uint(temperature);",
        "    const bool is_greedy = ((t_bits & 0x80000000u) != 0u) || ((t_bits & 0x7FFFFFFFu) == 0u);",
        "    if (tid == 0) {",
        "        uint32_t sx_m; int32_t sx_e, sx_sgn;",
        "        const bool sx_nz = sm120_swar_f32_decompose_q15_signed(x_scale[row], sx_m, sx_e, sx_sgn);",
        "        sm_sx_sgn = sx_sgn; sm_sx_nz = sx_nz ? 1 : 0;",
        "        if (!is_greedy) {",
        "            uint32_t tm; int32_t te;",
        "            uint32_t inv_tm = 0x8000u; int32_t inv_te = 0;",
        "            if (sm120_swar_f32_decompose_q15(temperature, tm, te)) {",
        "                sm120_swar_recip_u64(static_cast<uint64_t>(tm), te - 15, inv_tm, inv_te);",
        "            }",
        "            uint32_t rm; int32_t re;",
        "            sm120_swar_mul_q15(sx_m, sx_e, inv_tm, inv_te, rm, re);",
        "            sm_r_m15 = rm; sm_r_e = re;",
        "            uint32_t wm; int32_t we;",
        "            if (!sm120_swar_f32_decompose_q15(gumbel_window, wm, we)) { wm = 0x8000u; we = 4; }",
        "            const int32_t win_sh = 11 - we;",
        "            sm_win_q44 = (win_sh <= 0) ? 256 : ((win_sh < 31) ? static_cast<int32_t>((wm + (1u << (win_sh - 1))) >> win_sh) : 16);",
        "        }",
        "    }",
        "    __syncthreads();",
        "    const int32_t sx_sgn = sm_sx_sgn;",
        "    if (is_greedy) {",
        "        int32_t best_v = -2147483647, best_id = 0;",
        f"        for (int32_t c4 = tid * 4; c4 < vocab_size; c4 += {threads * 4}) {{",
        "            const uint32_t x4 = sm120_swar_load_u32(X + row_off + c4, vocab_size - c4);",
        "            #pragma unroll",
        "            for (int l = 0; l < 4; ++l) {",
        "                const int32_t col = c4 + l;",
        "                if (col < vocab_size) {",
        "                    const int32_t v = static_cast<int32_t>(static_cast<int8_t>((x4 >> (l * 8)) & 0xFFu)) * sx_sgn;",
        "                    if (v > best_v || (v == best_v && col < best_id)) { best_v = v; best_id = col; }",
        "                }",
        "            }",
        "        }",
        "        #pragma unroll",
        "        for (int off = 16; off > 0; off >>= 1) {",
        "            const int32_t pv = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);",
        "            const int32_t pi = __shfl_xor_sync(0xFFFFFFFFu, best_id, off);",
        "            if (pv > best_v || (pv == best_v && pi < best_id)) { best_v = pv; best_id = pi; }",
        "        }",
        "        if (lane == 0) { sm_key[warp] = best_v; sm_id[warp] = best_id; }",
        "        __syncthreads();",
        "        if (warp == 0) {",
        f"            int32_t wv = (lane < {n_warps}) ? sm_key[lane] : -2147483647;",
        f"            int32_t wi = (lane < {n_warps}) ? sm_id[lane] : 2147483647;",
        "            #pragma unroll",
        "            for (int off = 16; off > 0; off >>= 1) {",
        "                const int32_t pv = __shfl_xor_sync(0xFFFFFFFFu, wv, off);",
        "                const int32_t pi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);",
        "                if (pv > wv || (pv == wv && pi < wi)) { wv = pv; wi = pi; }",
        "            }",
        "            if (lane == 0) O[row] = wi;",
        "        }",
        "        return;",
        "    }",
        "    int32_t loc_max = -2147483647;",
        f"    for (int32_t c4 = tid * 4; c4 < vocab_size; c4 += {threads * 4}) {{",
        "        const uint32_t x4 = sm120_swar_load_u32(X + row_off + c4, vocab_size - c4);",
        "        #pragma unroll",
        "        for (int l = 0; l < 4; ++l) {",
        "            if (c4 + l < vocab_size) {",
        "                const int32_t v = static_cast<int32_t>(static_cast<int8_t>((x4 >> (l * 8)) & 0xFFu)) * sx_sgn;",
        "                if (v > loc_max) loc_max = v;",
        "            }",
        "        }",
        "    }",
        "    loc_max = sm120_swar_warp_max_i32(loc_max);",
        "    if (lane == 0) sm_key[warp] = loc_max;",
        "    __syncthreads();",
        "    if (warp == 0) {",
        f"        const int32_t rm = sm120_swar_warp_max_i32((lane < {n_warps}) ? sm_key[lane] : -2147483647);",
        "        if (lane == 0) sm_row_max = rm;",
        "    }",
        "    __syncthreads();",
        "    const int32_t row_max_q = sm_row_max, win_q44 = sm_win_q44, sx_nz = sm_sx_nz;",
        "    const uint32_t r_m15 = sm_r_m15;",
        "    const int32_t q44_sh = 11 - sm_r_e;",
        "    const uint32_t row_seed = sm120_swar_hash32(prng_seed ^ (static_cast<uint32_t>(row) * 0x9E3779B9u));",
        "    int32_t best_key = -2147483647, best_id = 0;",
        f"    for (int32_t c4 = tid * 4; c4 < vocab_size; c4 += {threads * 4}) {{",
        "        const uint32_t x4 = sm120_swar_load_u32(X + row_off + c4, vocab_size - c4);",
        "        const uint32_t u_rand4 = sm120_swar_hash32(row_seed ^ (static_cast<uint32_t>(c4 >> 2) * 0x85EBCA6Bu));",
        "        const uint32_t g_q44_4 = sm120_swar_gumbel_q44_4x(u_rand4);",
        "        #pragma unroll",
        "        for (int l = 0; l < 4; ++l) {",
        "            const int32_t col = c4 + l;",
        "            if (col < vocab_size) {",
        "                const int32_t v = static_cast<int32_t>(static_cast<int8_t>((x4 >> (l * 8)) & 0xFFu)) * sx_sgn;",
        "                const uint32_t diff = static_cast<uint32_t>(row_max_q - v);",
        "                int32_t diff_q44 = 0;",
        "                if (sx_nz != 0) {",
        "                    if (q44_sh <= 0) diff_q44 = (diff == 0u) ? 0 : (win_q44 + 1);",
        "                    else if (q44_sh < 40) {",
        "                        const uint64_t dq = (static_cast<uint64_t>(diff) * static_cast<uint64_t>(r_m15) + (1ull << (q44_sh - 1))) >> q44_sh;",
        "                        diff_q44 = (dq > static_cast<uint64_t>(win_q44 + 1)) ? (win_q44 + 1) : static_cast<int32_t>(dq);",
        "                    }",
        "                }",
        "                if (diff_q44 <= win_q44) {",
        "                    const int32_t g_val = static_cast<int32_t>(static_cast<int8_t>((g_q44_4 >> (l * 8)) & 0xFFu));",
        "                    const int32_t key_i = -diff_q44 + g_val;",
        "                    if (key_i > best_key || (key_i == best_key && col < best_id)) { best_key = key_i; best_id = col; }",
        "                }",
        "            }",
        "        }",
        "    }",
        "    #pragma unroll",
        "    for (int off = 16; off > 0; off >>= 1) {",
        "        const int32_t pk = __shfl_xor_sync(0xFFFFFFFFu, best_key, off);",
        "        const int32_t pi = __shfl_xor_sync(0xFFFFFFFFu, best_id, off);",
        "        if (pk > best_key || (pk == best_key && pi < best_id)) { best_key = pk; best_id = pi; }",
        "    }",
        "    if (lane == 0) { sm_key[warp] = best_key; sm_id[warp] = best_id; }",
        "    __syncthreads();",
        "    if (warp == 0) {",
        f"        int32_t wk = (lane < {n_warps}) ? sm_key[lane] : -2147483647;",
        f"        int32_t wi = (lane < {n_warps}) ? sm_id[lane] : 2147483647;",
        "        #pragma unroll",
        "        for (int off = 16; off > 0; off >>= 1) {",
        "            const int32_t pk = __shfl_xor_sync(0xFFFFFFFFu, wk, off);",
        "            const int32_t pi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);",
        "            if (pk > wk || (pk == wk && pi < wi)) { wk = pk; wi = pi; }",
        "        }",
        "        if (lane == 0) O[row] = wi;",
        "    }",
    ]
    return _emit_kernel(
        kernel_name=kname, params=params, body_stmts=body, program_kind="swar_i8_gumbel_max_wire",
        monoid_kind=MonoidKind.GUMBEL_MAX, epilogue_ops=(), default_block=(threads, 1, 1), smem_bytes=0,
        features=("swar_i8", "clipped_window_gumbel_max", "prmt_inv_cdf", "zero_i2f", "zero_f2i"),
        stage_role=StageRole.MONOID_FOLD, output_param_names=("O",),
        extra_helpers=(_SM120_SWAR_I8_HELPERS,), bf16=False,
        tile_config=(("num_warps", n_warps),),
        ptr_bindings=(("X", "in_edge", "0"), ("x_scale", "in_edge", "1"), ("O", "out_edge", "0")),
    )


def emit_sm120_hc_sinkhorn_cuda(
    *,
    hc_mult: int = 4,
    sinkhorn_iters: int = 20,
    eps: float = 1e-6,
    kernel_name: str | None = None,
) -> Sm120JitKernelSource:
    """Emit native SM 120 CUDA kernel matching DeepSeek-1214 hc_split_sinkhorn bit-exact (zero TileLang)."""
    hc = int(hc_mult)
    iters = int(sinkhorn_iters)
    if hc < 1 or hc > 8:
        raise ValueError(f"hc_mult must be in [1, 8], got {hc_mult}")
    if iters < 1:
        raise ValueError(f"sinkhorn_iters must be >= 1, got {sinkhorn_iters}")
    if float(eps) < 0.0:
        raise ValueError(f"eps must be >= 0, got {eps}")
    mix_hc = (2 + hc) * hc
    threads = 128
    kname = _sanitize_ident(kernel_name or f"sm120_hc_sinkhorn_hc{hc}_it{iters}")
    params = [
        ("const float* __restrict__ mixes", "mixes", "ptr"),
        ("const float* __restrict__ hc_scale", "hc_scale", "ptr"),
        ("const float* __restrict__ hc_base", "hc_base", "ptr"),
        ("float* __restrict__ pre", "pre", "ptr"),
        ("float* __restrict__ post", "post", "ptr"),
        ("float* __restrict__ comb", "comb", "ptr"),
        ("int32_t n", "n", "i32"),
    ]
    body = [
        f"    constexpr int32_t HC = {hc}, MIX_HC = {mix_hc}, ITERS = {iters};",
        f"    constexpr float EPS = {_fmt_f32(float(eps))};",
        "    const int32_t i = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);",
        "    if (i >= n) return;",
        "    const float* m_row = mixes + static_cast<int64_t>(i) * MIX_HC;",
        "    const float s0 = hc_scale[0], s1 = hc_scale[1], s2 = hc_scale[2];",
        "    #pragma unroll",
        "    for (int j = 0; j < HC; ++j) {",
        "        const float vp = m_row[j] * s0 + hc_base[j];",
        "        pre[static_cast<int64_t>(i) * HC + j] = (1.0f / (1.0f + expf(-vp))) + EPS;",
        "    }",
        "    #pragma unroll",
        "    for (int j = 0; j < HC; ++j) {",
        "        const float vq = m_row[j + HC] * s1 + hc_base[j + HC];",
        "        post[static_cast<int64_t>(i) * HC + j] = 2.0f / (1.0f + expf(-vq));",
        "    }",
        "    float c[HC * HC];",
        "    #pragma unroll",
        "    for (int j = 0; j < HC; ++j) {",
        "        #pragma unroll",
        "        for (int k = 0; k < HC; ++k) {",
        "            const int idx = j * HC + k + HC * 2;",
        "            c[j * HC + k] = m_row[idx] * s2 + hc_base[idx];",
        "        }",
        "    }",
        "    #pragma unroll",
        "    for (int j = 0; j < HC; ++j) {",
        "        float rmax = c[j * HC];",
        "        #pragma unroll",
        "        for (int k = 1; k < HC; ++k) rmax = fmaxf(rmax, c[j * HC + k]);",
        "        float rsum = 0.0f;",
        "        #pragma unroll",
        "        for (int k = 0; k < HC; ++k) {",
        "            c[j * HC + k] = expf(c[j * HC + k] - rmax);",
        "            rsum += c[j * HC + k];",
        "        }",
        "        const float inv_rs = 1.0f / rsum;",
        "        #pragma unroll",
        "        for (int k = 0; k < HC; ++k) c[j * HC + k] = c[j * HC + k] * inv_rs + EPS;",
        "    }",
        "    #pragma unroll",
        "    for (int k = 0; k < HC; ++k) {",
        "        float csum = 0.0f;",
        "        #pragma unroll",
        "        for (int j = 0; j < HC; ++j) csum += c[j * HC + k];",
        "        const float inv_cs = 1.0f / (csum + EPS);",
        "        #pragma unroll",
        "        for (int j = 0; j < HC; ++j) c[j * HC + k] *= inv_cs;",
        "    }",
        "    for (int it = 0; it < ITERS - 1; ++it) {",
        "        #pragma unroll",
        "        for (int j = 0; j < HC; ++j) {",
        "            float rsum = 0.0f;",
        "            #pragma unroll",
        "            for (int k = 0; k < HC; ++k) rsum += c[j * HC + k];",
        "            const float inv_rs = 1.0f / (rsum + EPS);",
        "            #pragma unroll",
        "            for (int k = 0; k < HC; ++k) c[j * HC + k] *= inv_rs;",
        "        }",
        "        #pragma unroll",
        "        for (int k = 0; k < HC; ++k) {",
        "            float csum = 0.0f;",
        "            #pragma unroll",
        "            for (int j = 0; j < HC; ++j) csum += c[j * HC + k];",
        "            const float inv_cs = 1.0f / (csum + EPS);",
        "            #pragma unroll",
        "            for (int j = 0; j < HC; ++j) c[j * HC + k] *= inv_cs;",
        "        }",
        "    }",
        "    float* c_out = comb + static_cast<int64_t>(i) * (HC * HC);",
        "    #pragma unroll",
        "    for (int idx = 0; idx < HC * HC; ++idx) c_out[idx] = c[idx];",
    ]
    return _emit_kernel(
        kernel_name=kname, params=params, body_stmts=body, program_kind="hc_split_sinkhorn",
        monoid_kind=MonoidKind.ONLINE_SOFTMAX, epilogue_ops=(), default_block=(threads, 1, 1), smem_bytes=0,
        features=("sm120_hc_sinkhorn", f"hc_mult={hc}", f"sinkhorn_iters={iters}"),
        stage_role=StageRole.POINTWISE, output_param_names=("pre", "post", "comb"), bf16=False,
        tile_config=(("hc_mult", hc), ("sinkhorn_iters", iters)),
        ptr_bindings=(("mixes", "in_edge", "0"), ("hc_scale", "in_edge", "1"), ("hc_base", "in_edge", "2"), ("pre", "out_edge", "0"), ("post", "out_edge", "1"), ("comb", "out_edge", "2")),
    )


def emit_sm120_sparse_attn_cuda(
    *,
    head_dim: int = 512,
    kernel_name: str | None = None,
) -> Sm120JitKernelSource:
    """Emit native SM 120 CUDA sparse MQA attention with attn_sink + topk_idxs (zero TileLang)."""
    d_val = int(head_dim)
    if d_val <= 0:
        raise ValueError(f"head_dim must be > 0, got {head_dim}")
    threads = 128
    ept = (d_val + threads - 1) // threads
    vec4 = (d_val % (threads * 4)) == 0
    kname = _sanitize_ident(kernel_name or f"sm120_sparse_attn_d{d_val}")
    params = [
        ("const uint16_t* __restrict__ Q", "Q", "ptr"),
        ("const uint16_t* __restrict__ KV", "KV", "ptr"),
        ("const float* __restrict__ attn_sink", "attn_sink", "ptr"),
        ("const int32_t* __restrict__ topk_idxs", "topk_idxs", "ptr"),
        ("uint16_t* __restrict__ O", "O", "ptr"),
        ("int32_t B", "B", "i32"),
        ("int32_t M", "M", "i32"),
        ("int32_t H", "H", "i32"),
        ("int32_t N_kv", "N_kv", "i32"),
        ("int32_t topk", "topk", "i32"),
        ("float softmax_scale", "softmax_scale", "f32"),
    ]
    if vec4:
        n_v4 = d_val // (threads * 4)
        load_q = [
            f"    float q_reg[{n_v4 * 4}]; float o_reg[{n_v4 * 4}];",
            f"    const uint2* q_v4 = reinterpret_cast<const uint2*>(Q + q_off);",
            "    #pragma unroll",
            f"    for (int v = 0; v < {n_v4}; ++v) {{",
            f"        const uint2 raw = q_v4[v * {threads} + tid];",
            "        q_reg[v * 4 + 0] = bf16_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFu));",
            "        q_reg[v * 4 + 1] = bf16_to_f32(static_cast<uint16_t>(raw.x >> 16));",
            "        q_reg[v * 4 + 2] = bf16_to_f32(static_cast<uint16_t>(raw.y & 0xFFFFu));",
            "        q_reg[v * 4 + 3] = bf16_to_f32(static_cast<uint16_t>(raw.y >> 16));",
            "        o_reg[v * 4 + 0] = 0.0f; o_reg[v * 4 + 1] = 0.0f; o_reg[v * 4 + 2] = 0.0f; o_reg[v * 4 + 3] = 0.0f;",
            "    }",
        ]
        step_kv = [
            f"            float kv_reg[{n_v4 * 4}];",
            "            const uint2* kv_v4 = reinterpret_cast<const uint2*>(KV + kv_b_off + static_cast<int64_t>(idx) * D);",
            "            float dot = 0.0f;",
            "            #pragma unroll",
            f"            for (int v = 0; v < {n_v4}; ++v) {{",
            f"                const uint2 raw = kv_v4[v * {threads} + tid];",
            "                kv_reg[v * 4 + 0] = bf16_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFu));",
            "                kv_reg[v * 4 + 1] = bf16_to_f32(static_cast<uint16_t>(raw.x >> 16));",
            "                kv_reg[v * 4 + 2] = bf16_to_f32(static_cast<uint16_t>(raw.y & 0xFFFFu));",
            "                kv_reg[v * 4 + 3] = bf16_to_f32(static_cast<uint16_t>(raw.y >> 16));",
            "                dot = fmaf(q_reg[v * 4 + 0], kv_reg[v * 4 + 0], dot);",
            "                dot = fmaf(q_reg[v * 4 + 1], kv_reg[v * 4 + 1], dot);",
            "                dot = fmaf(q_reg[v * 4 + 2], kv_reg[v * 4 + 2], dot);",
            "                dot = fmaf(q_reg[v * 4 + 3], kv_reg[v * 4 + 3], dot);",
            "            }",
        ]
        acc_count = n_v4 * 4
        store_o = [
            "    uint2* o_v4 = reinterpret_cast<uint2*>(O + q_off);",
            "    #pragma unroll",
            f"    for (int v = 0; v < {n_v4}; ++v) {{",
            "        const uint32_t b0 = static_cast<uint32_t>(f32_to_bf16_rn(o_reg[v * 4 + 0] * inv_l));",
            "        const uint32_t b1 = static_cast<uint32_t>(f32_to_bf16_rn(o_reg[v * 4 + 1] * inv_l));",
            "        const uint32_t b2 = static_cast<uint32_t>(f32_to_bf16_rn(o_reg[v * 4 + 2] * inv_l));",
            "        const uint32_t b3 = static_cast<uint32_t>(f32_to_bf16_rn(o_reg[v * 4 + 3] * inv_l));",
            f"        o_v4[v * {threads} + tid] = make_uint2(b0 | (b1 << 16), b2 | (b3 << 16));",
            "    }",
        ]
    else:
        load_q = [
            f"    float q_reg[{ept}]; float o_reg[{ept}];",
            "    #pragma unroll",
            f"    for (int e = 0; e < {ept}; ++e) {{",
            f"        const int32_t d = tid + e * {threads};",
            "        q_reg[e] = (d < D) ? bf16_to_f32(Q[q_off + d]) : 0.0f;",
            "        o_reg[e] = 0.0f;",
            "    }",
        ]
        step_kv = [
            f"            float kv_reg[{ept}];",
            "            const uint16_t* kv_row = KV + kv_b_off + static_cast<int64_t>(idx) * D;",
            "            float dot = 0.0f;",
            "            #pragma unroll",
            f"            for (int e = 0; e < {ept}; ++e) {{",
            f"                const int32_t d = tid + e * {threads};",
            "                kv_reg[e] = (d < D) ? bf16_to_f32(kv_row[d]) : 0.0f;",
            "                dot = fmaf(q_reg[e], kv_reg[e], dot);",
            "            }",
        ]
        acc_count = ept
        store_o = [
            "    #pragma unroll",
            f"    for (int e = 0; e < {ept}; ++e) {{",
            f"        const int32_t d = tid + e * {threads};",
            "        if (d < D) O[q_off + d] = f32_to_bf16_rn(o_reg[e] * inv_l);",
            "    }",
        ]

    body = [
        f"    constexpr int32_t D = {d_val};",
        "    __shared__ float sm_red[4];",
        f"    __shared__ int32_t sm_idx[{threads}];",
        "    const int32_t h = static_cast<int32_t>(blockIdx.x), m = static_cast<int32_t>(blockIdx.y), b = static_cast<int32_t>(blockIdx.z);",
        "    if (h >= H || m >= M || b >= B) return;",
        "    const int32_t tid = static_cast<int32_t>(threadIdx.x);",
        "    const int64_t q_off = ((static_cast<int64_t>(b) * M + m) * H + h) * D;",
        "    const int64_t kv_b_off = static_cast<int64_t>(b) * N_kv * D;",
        "    const int64_t idx_off = (static_cast<int64_t>(b) * M + m) * topk;",
        *load_q,
        "    float m_cur = -1.0e30f, l_cur = 0.0f;",
        f"    for (int32_t t0 = 0; t0 < topk; t0 += {threads}) {{",
        f"        const int32_t chunk = (topk - t0 < {threads}) ? (topk - t0) : {threads};",
        "        sm_idx[tid] = (tid < chunk) ? topk_idxs[idx_off + t0 + tid] : -1;",
        "        __syncthreads();",
        "        for (int32_t u = 0; u < chunk; ++u) {",
        "            const int32_t idx = sm_idx[u];",
        "            if (idx < 0 || idx >= N_kv) continue;",
        *step_kv,
        "            const float score = sm120_block_reduce_sum<128>(dot, sm_red) * softmax_scale;",
        "            const float m_new = fmaxf(m_cur, score);",
        "            const float alpha = (l_cur > 0.0f) ? expf(m_cur - m_new) : 0.0f;",
        "            const float w = expf(score - m_new);",
        "            l_cur = l_cur * alpha + w;",
        "            m_cur = m_new;",
        "            #pragma unroll",
        f"            for (int e = 0; e < {acc_count}; ++e) o_reg[e] = fmaf(w, kv_reg[e], o_reg[e] * alpha);",
        "        }",
        "        __syncthreads();",
        "    }",
        "    float inv_l = 0.0f;",
        "    if (l_cur > 0.0f) {",
        "        const float sink_v = attn_sink[h];",
        "        const float m_fin = fmaxf(m_cur, sink_v);",
        "        const float s_old = expf(m_cur - m_fin);",
        "        const float l_fin = l_cur * s_old + expf(sink_v - m_fin);",
        "        inv_l = (l_fin > 0.0f) ? (s_old / l_fin) : 0.0f;",
        "    }",
        *store_o,
    ]
    return _emit_kernel(
        kernel_name=kname, params=params, body_stmts=body, program_kind="sm120_sparse_attn",
        monoid_kind=MonoidKind.ONLINE_SOFTMAX, epilogue_ops=(), default_block=(threads, 1, 1), smem_bytes=0,
        features=("sm120_sparse_attn", f"head_dim={d_val}", "attn_sink", "online_softmax"),
        stage_role=StageRole.SIMT_SOFTMAX, output_param_names=("O",), bf16=True,
        tile_config=(("head_dim", d_val), ("threads", threads)),
        ptr_bindings=(("Q", "in_edge", "0"), ("KV", "in_edge", "1"), ("attn_sink", "in_edge", "2"), ("topk_idxs", "in_edge", "3"), ("O", "out_edge", "0")),
    )


def emit_sm120_kv_quant_nvfp4_cuda(
    *,
    head_dim: int = 512,
    kernel_name: str | None = None,
) -> Sm120JitKernelSource:
    """Emit SM 120 NVFP4 KV-cache quantizer (E2M1 + UE4M3/16 + row gscale, 0 I2F/F2I/f32_to_bf16_rn)."""
    d_val = int(head_dim)
    if d_val <= 0 or (d_val % 16) != 0:
        raise ValueError(f"head_dim must be a positive multiple of 16 for NVFP4 KV quant, got {head_dim}")
    threads = 128
    n_blk16 = d_val // 16
    kname = _sanitize_ident(kernel_name or f"sm120_kv_quant_nvfp4_d{d_val}")
    params = [
        ("const uint16_t* __restrict__ KV_bf16", "KV_bf16", "ptr"),
        ("uint8_t* __restrict__ kv_fp4", "kv_fp4", "ptr"),
        ("uint8_t* __restrict__ kv_sf", "kv_sf", "ptr"),
        ("float* __restrict__ kv_gscale", "kv_gscale", "ptr"),
        ("int32_t rows", "rows", "i32"),
    ]
    body = [
        f"    constexpr int32_t D = {d_val}, D_HALF = {d_val // 2}, N_BLK16 = {n_blk16};",
        "    __shared__ float sm_red[4];",
        "    const int32_t row = static_cast<int32_t>(blockIdx.x);",
        "    if (row >= rows) return;",
        "    const int32_t tid = static_cast<int32_t>(threadIdx.x);",
        "    const int32_t quad_id = tid >> 2, quad_lane = tid & 3;",
        "    const uint16_t* row_in = KV_bf16 + static_cast<int64_t>(row) * D;",
        "    uint8_t* row_fp4 = kv_fp4 + static_cast<int64_t>(row) * D_HALF;",
        "    uint8_t* row_sf = kv_sf + static_cast<int64_t>(row) * N_BLK16;",
        "    float loc_amax = 0.0f;",
        f"    for (int32_t d = tid; d < D; d += {threads}) loc_amax = fmaxf(loc_amax, fabsf(bf16_to_f32(row_in[d])));",
        "    const float row_amax = sm120_block_reduce_max<128>(loc_amax, sm_red);",
        "    const float gscale = (row_amax > 1e-12f) ? (row_amax * (1.0f / (448.0f * 6.0f))) : 0.0f;",
        "    const float inv_gscale = (row_amax > 1e-12f) ? ((448.0f * 6.0f) / row_amax) : 0.0f;",
        "    if (tid == 0) kv_gscale[row] = gscale;",
        "    for (int32_t b16 = quad_id; b16 < N_BLK16; b16 += 32) {",
        "        const int32_t d0 = (b16 << 4) + (quad_lane << 2);",
        "        const float v0 = bf16_to_f32(row_in[d0 + 0]);",
        "        const float v1 = bf16_to_f32(row_in[d0 + 1]);",
        "        const float v2 = bf16_to_f32(row_in[d0 + 2]);",
        "        const float v3 = bf16_to_f32(row_in[d0 + 3]);",
        "        const float qmax = sm120_quad_reduce_max(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));",
        "        const float raw_sf = qmax * (1.0f / 6.0f) * inv_gscale;",
        "        uint8_t dummy_sgn = 0u;",
        "        const uint8_t sf_u8 = (qmax > 0.0f && inv_gscale > 0.0f) ? sm120_f32_bits_to_ue4m3_signed(__float_as_uint(raw_sf), 0u, dummy_sgn) : static_cast<uint8_t>(0u);",
        "        const float sf_f = ue4m3_to_f32_u(sf_u8);",
        "        const float inv_blk = (sf_f > 0.0f && gscale > 0.0f) ? (1.0f / (sf_f * gscale)) : 0.0f;",
        "        row_fp4[(d0 >> 1) + 0] = pack_e2m1x2_rn(v0 * inv_blk, v1 * inv_blk);",
        "        row_fp4[(d0 >> 1) + 1] = pack_e2m1x2_rn(v2 * inv_blk, v3 * inv_blk);",
        "        if (quad_lane == 0) row_sf[b16] = sf_u8;",
        "    }",
    ]
    return _emit_kernel(
        kernel_name=kname, params=params, body_stmts=body, program_kind="sm120_kv_quant_nvfp4",
        monoid_kind=MonoidKind.OVERWRITE, epilogue_ops=(), default_block=(threads, 1, 1), smem_bytes=0,
        features=("sm120_kv_quant_nvfp4", f"head_dim={d_val}", "zero_i2f", "zero_f2i"),
        stage_role=StageRole.REPR_CONVERT, output_param_names=("kv_fp4", "kv_sf", "kv_gscale"), bf16=True,
        tile_config=(("head_dim", d_val), ("threads", threads)),
        ptr_bindings=(("KV_bf16", "in_edge", "0"), ("kv_fp4", "out_edge", "0"), ("kv_sf", "out_edge", "1"), ("kv_gscale", "out_edge", "2")),
    )


def precompute_rope_q14_tables(
    dim: int,
    seqlen: int,
    *,
    original_seq_len: int = 0,
    base: float = 10000.0,
    factor: float = 1.0,
    beta_fast: float = 32.0,
    beta_slow: float = 1.0,
    freqs_cis: Any | None = None,
    device: Any | None = None,
    return_packed: bool = False,
) -> tuple[Any, Any] | tuple[Any, Any, Any]:
    """Precompute Q1.14 fixed-point int16 RoPE ``(cos_i16, sin_i16)`` tables (scale 2^-14, optional packed u32 pairs)."""
    import torch

    if freqs_cis is not None:
        cos_f = freqs_cis.real.to(torch.float32)
        sin_f = freqs_cis.imag.to(torch.float32)
        if device is not None:
            cos_f = cos_f.to(device=device)
            sin_f = sin_f.to(device=device)
    else:
        d_val = int(dim)
        s_val = int(seqlen)
        if d_val <= 0 or (d_val % 2) != 0:
            raise ValueError(f"dim must be a positive even integer, got {dim}")
        if s_val <= 0:
            raise ValueError(f"seqlen must be > 0, got {seqlen}")
        freqs = 1.0 / (float(base) ** (torch.arange(0, d_val, 2, dtype=torch.float32, device=device) / float(d_val)))
        if int(original_seq_len) > 0:
            def _corrected_dim(rotations: float) -> float:
                return d_val * math.log(float(original_seq_len) / (rotations * 2.0 * math.pi)) / (2.0 * math.log(float(base)))

            low = max(math.floor(_corrected_dim(float(beta_fast))), 0)
            high = min(math.ceil(_corrected_dim(float(beta_slow))), d_val - 1)
            ramp = ((torch.arange(d_val // 2, dtype=torch.float32, device=device) - float(low)) / max(float(high - low), 1e-3)).clamp(0.0, 1.0)
            smooth = 1.0 - ramp
            freqs = freqs / float(factor) * (1.0 - smooth) + freqs * smooth
        t = torch.arange(s_val, dtype=torch.float32, device=device)
        angles = torch.outer(t, freqs)
        cos_f = torch.cos(angles)
        sin_f = torch.sin(angles)

    cos_i16 = torch.round(cos_f * 16384.0).clamp(-16384.0, 16384.0).to(torch.int16).contiguous()
    sin_i16 = torch.round(sin_f * 16384.0).clamp(-16384.0, 16384.0).to(torch.int16).contiguous()
    if return_packed:
        packed_u32 = ((cos_i16.to(torch.int32) & 0xFFFF) | ((sin_i16.to(torch.int32) & 0xFFFF) << 16)).contiguous()
        return cos_i16, sin_i16, packed_u32
    return cos_i16, sin_i16


def emit_sm120_kv_norm_rope_nvfp4_cuda(
    *,
    head_dim: int = 512,
    eps: float = 1e-6,
    weight_mode: Literal["bf16", "i8"] = "bf16",
    act_mode: Literal["i8", "blk64_i8"] = "i8",
    kernel_name: str | None = None,
) -> Sm120JitKernelSource:
    """Emit fused SM 120 INT8-wire KV RMSNorm + Q1.14 RoPE -> NVFP4 KV cache kernel (0 I2F/F2I/BF16)."""
    d_val = int(head_dim)
    if d_val <= 0 or (d_val % 16) != 0:
        raise ValueError(f"head_dim must be a positive multiple of 16, got {head_dim}")
    if act_mode not in ("i8", "blk64_i8"):
        raise ValueError(f"Unsupported act_mode={act_mode!r}; expected 'i8' or 'blk64_i8'")
    if act_mode == "blk64_i8" and (d_val % 64) != 0:
        raise ValueError(f"head_dim must be a multiple of 64 for act_mode='blk64_i8', got {head_dim}")
    if float(eps) < 0.0:
        raise ValueError(f"eps must be >= 0, got {eps}")
    if weight_mode not in ("bf16", "i8"):
        raise ValueError(f"Unsupported weight_mode={weight_mode!r}; expected 'bf16' or 'i8'")
    threads = 128
    n_blk16 = d_val // 16
    n_blk64 = d_val // 64
    n_steps = (n_blk16 + 31) // 32
    act_tag = "_blk64" if act_mode == "blk64_i8" else ""
    kname = _sanitize_ident(kernel_name or f"sm120_kv_norm_rope_nvfp4_d{d_val}_{weight_mode}{act_tag}")

    if weight_mode == "bf16":
        w_params: list[tuple[str, str, str]] = [("const uint16_t* __restrict__ kv_norm_w", "kv_norm_w", "ptr")]
        w_load_l = "((kv_norm_w != nullptr) ? bf16_to_f32(kv_norm_w[d0 + l]) : 1.0f)"
    else:
        w_params = [
            ("const int8_t* __restrict__ kv_norm_w", "kv_norm_w", "ptr"),
            ("float kv_norm_w_sc", "kv_norm_w_sc", "f32"),
        ]
        w_load_l = "((kv_norm_w != nullptr) ? (sm120_i22_to_f32_no_i2f(static_cast<int32_t>(kv_norm_w[d0 + l])) * kv_norm_w_sc) : 1.0f)"

    kv_sc_param = (
        ("const uint8_t* __restrict__ kv_sc", "kv_sc", "ptr")
        if act_mode == "blk64_i8"
        else ("const float* __restrict__ kv_sc", "kv_sc", "ptr")
    )
    params: list[tuple[str, str, str]] = [
        ("const int8_t* __restrict__ kv_i8", "kv_i8", "ptr"),
        kv_sc_param,
        *w_params,
        ("const int16_t* __restrict__ cos_i16", "cos_i16", "ptr"),
        ("const int16_t* __restrict__ sin_i16", "sin_i16", "ptr"),
        ("uint8_t* __restrict__ kv_fp4", "kv_fp4", "ptr"),
        ("uint8_t* __restrict__ kv_sf", "kv_sf", "ptr"),
        ("float* __restrict__ kv_gscale", "kv_gscale", "ptr"),
        ("const int32_t* __restrict__ dst_slots", "dst_slots", "ptr"),
        ("int32_t rows", "rows", "i32"),
        ("int32_t seqlen", "seqlen", "i32"),
        ("int32_t rope_dim", "rope_dim", "i32"),
    ]
    if act_mode == "blk64_i8":
        load_and_rms = [
            f"    constexpr int32_t N_BLK64 = {n_blk64};",
            "    const uint8_t* row_sc = kv_sc + static_cast<int64_t>(row) * N_BLK64;",
            "    float vals[N_STEPS * 4];",
            "    float loc_ss = 0.0f;",
            "    #pragma unroll",
            "    for (int st = 0; st < N_STEPS; ++st) {",
            "        const int32_t b16 = quad_id + st * 32;",
            "        if (b16 < N_BLK16) {",
            "            const int32_t d0 = (b16 << 4) + (quad_lane << 2);",
            "            const float bs = sm120_swar_ue8m0_to_f32(row_sc[b16 >> 2]);",
            "            const uint32_t x4 = *reinterpret_cast<const uint32_t*>(row_in + d0);",
            "            const int32_t sq_i = sm120_swar_dp4a_s8(x4, x4, 0);",
            "            loc_ss = fmaf(sm120_i22_to_f32_no_i2f(sq_i), bs * bs, loc_ss);",
            "            vals[st * 4 + 0] = sm120_i22_to_f32_no_i2f(static_cast<int32_t>(static_cast<int8_t>(x4 & 0xFFu))) * bs;",
            "            vals[st * 4 + 1] = sm120_i22_to_f32_no_i2f(static_cast<int32_t>(static_cast<int8_t>((x4 >> 8) & 0xFFu))) * bs;",
            "            vals[st * 4 + 2] = sm120_i22_to_f32_no_i2f(static_cast<int32_t>(static_cast<int8_t>((x4 >> 16) & 0xFFu))) * bs;",
            "            vals[st * 4 + 3] = sm120_i22_to_f32_no_i2f(static_cast<int32_t>(static_cast<int8_t>((x4 >> 24) & 0xFFu))) * bs;",
            "        } else {",
            "            vals[st * 4 + 0] = 0.0f; vals[st * 4 + 1] = 0.0f; vals[st * 4 + 2] = 0.0f; vals[st * 4 + 3] = 0.0f;",
            "        }",
            "    }",
            "    const float tot_ss = sm120_block_reduce_sum<128>(loc_ss, sm_red);",
            "    const float eff_sc = (tot_ss > 0.0f) ? sm120_swar_rsqrtf_no_cvt(fmaf(tot_ss, INV_D, EPS)) : 0.0f;",
        ]
    else:
        load_and_rms = [
            "    __shared__ uint64_t sm_sq[4];",
            "    float vals[N_STEPS * 4];",
            "    int32_t loc_sq = 0;",
            "    #pragma unroll",
            "    for (int st = 0; st < N_STEPS; ++st) {",
            "        const int32_t b16 = quad_id + st * 32;",
            "        if (b16 < N_BLK16) {",
            "            const int32_t d0 = (b16 << 4) + (quad_lane << 2);",
            "            const uint32_t x4 = *reinterpret_cast<const uint32_t*>(row_in + d0);",
            "            loc_sq = sm120_swar_dp4a_s8(x4, x4, loc_sq);",
            "            vals[st * 4 + 0] = sm120_i22_to_f32_no_i2f(static_cast<int32_t>(static_cast<int8_t>(x4 & 0xFFu)));",
            "            vals[st * 4 + 1] = sm120_i22_to_f32_no_i2f(static_cast<int32_t>(static_cast<int8_t>((x4 >> 8) & 0xFFu)));",
            "            vals[st * 4 + 2] = sm120_i22_to_f32_no_i2f(static_cast<int32_t>(static_cast<int8_t>((x4 >> 16) & 0xFFu)));",
            "            vals[st * 4 + 3] = sm120_i22_to_f32_no_i2f(static_cast<int32_t>(static_cast<int8_t>((x4 >> 24) & 0xFFu)));",
            "        } else {",
            "            vals[st * 4 + 0] = 0.0f; vals[st * 4 + 1] = 0.0f; vals[st * 4 + 2] = 0.0f; vals[st * 4 + 3] = 0.0f;",
            "        }",
            "    }",
            "    const uint64_t w_sq = sm120_swar_warp_sum_u64(static_cast<uint64_t>(static_cast<uint32_t>(loc_sq)));",
            "    if (lane == 0) sm_sq[warp] = w_sq;",
            "    __syncthreads();",
            "    if (warp == 0) {",
            "        const uint64_t tot_sq = sm120_swar_warp_sum_u64((lane < 4) ? sm_sq[lane] : 0ull);",
            "        if (lane == 0) {",
            "            const float x_sc = kv_sc[row];",
            "            const float sq_f = sm120_u32_to_f32_no_i2f(static_cast<uint32_t>(tot_sq));",
            "            const float denom = fmaf(sq_f * (x_sc * x_sc), INV_D, EPS);",
            "            sm_red[0] = (tot_sq > 0ull && x_sc != 0.0f) ? (x_sc * sm120_swar_rsqrtf_no_cvt(denom)) : 0.0f;",
            "        }",
            "    }",
            "    __syncthreads();",
            "    const float eff_sc = sm_red[0];",
        ]
    body = [
        f"    constexpr int32_t D = {d_val}, D_HALF = {d_val // 2}, N_BLK16 = {n_blk16}, N_STEPS = {n_steps};",
        f"    constexpr float INV_D = {_fmt_f32(1.0 / float(d_val))}, EPS = {_fmt_f32(float(eps))};",
        "    __shared__ float sm_red[4];",
        "    const int32_t row = static_cast<int32_t>(blockIdx.x);",
        "    if (row >= rows) return;",
        "    const int64_t out_row = (dst_slots != nullptr) ? static_cast<int64_t>(dst_slots[row]) : static_cast<int64_t>(row);",
        "    if (out_row < 0) return;",
        "    const int32_t tid = static_cast<int32_t>(threadIdx.x), warp = tid >> 5, lane = tid & 31;",
        "    (void)warp; (void)lane;",
        "    const int32_t quad_id = tid >> 2, quad_lane = tid & 3;",
        "    const int8_t* row_in = kv_i8 + static_cast<int64_t>(row) * D;",
        "    uint8_t* row_fp4 = kv_fp4 + out_row * D_HALF;",
        "    uint8_t* row_sf = kv_sf + out_row * N_BLK16;",
        *load_and_rms,
        "    const int32_t rope_start = D - rope_dim;",
        "    const int32_t pos_m = (seqlen > 0) ? (row % seqlen) : row;",
        "    const int32_t r_pairs = rope_dim >> 1;",
        "    const bool has_rope = (cos_i16 != nullptr && sin_i16 != nullptr && rope_dim > 0);",
        "    const int16_t* cos_row = has_rope ? (cos_i16 + static_cast<int64_t>(pos_m) * r_pairs) : nullptr;",
        "    const int16_t* sin_row = has_rope ? (sin_i16 + static_cast<int64_t>(pos_m) * r_pairs) : nullptr;",
        "    float loc_amax = 0.0f;",
        "    #pragma unroll",
        "    for (int st = 0; st < N_STEPS; ++st) {",
        "        const int32_t b16 = quad_id + st * 32;",
        "        if (b16 < N_BLK16) {",
        "            const int32_t d0 = (b16 << 4) + (quad_lane << 2);",
        "            #pragma unroll",
        "            for (int l = 0; l < 4; ++l) {",
        f"                vals[st * 4 + l] = vals[st * 4 + l] * eff_sc * {w_load_l};",
        "            }",
        "            if (has_rope) {",
        "                if (d0 >= rope_start) {",
        "                    const int32_t p0 = (d0 - rope_start) >> 1;",
        "                    const float c0 = sm120_swar_q14_to_f32(cos_row[p0]);",
        "                    const float s0 = sm120_swar_q14_to_f32(sin_row[p0]);",
        "                    const float r0 = vals[st * 4 + 0], i0 = vals[st * 4 + 1];",
        "                    vals[st * 4 + 0] = fmaf(r0, c0, -i0 * s0);",
        "                    vals[st * 4 + 1] = fmaf(r0, s0, i0 * c0);",
        "                }",
        "                if (d0 + 2 >= rope_start) {",
        "                    const int32_t p1 = ((d0 + 2) - rope_start) >> 1;",
        "                    const float c1 = sm120_swar_q14_to_f32(cos_row[p1]);",
        "                    const float s1 = sm120_swar_q14_to_f32(sin_row[p1]);",
        "                    const float r1 = vals[st * 4 + 2], i1 = vals[st * 4 + 3];",
        "                    vals[st * 4 + 2] = fmaf(r1, c1, -i1 * s1);",
        "                    vals[st * 4 + 3] = fmaf(r1, s1, i1 * c1);",
        "                }",
        "            }",
        "            loc_amax = fmaxf(loc_amax, fmaxf(fmaxf(fabsf(vals[st * 4 + 0]), fabsf(vals[st * 4 + 1])), fmaxf(fabsf(vals[st * 4 + 2]), fabsf(vals[st * 4 + 3]))));",
        "        }",
        "    }",
        "    const float row_amax = sm120_block_reduce_max<128>(loc_amax, sm_red);",
        "    const float gscale = (row_amax > 1e-12f) ? (row_amax * (1.0f / (448.0f * 6.0f))) : 0.0f;",
        "    const float inv_gscale = (row_amax > 1e-12f) ? ((448.0f * 6.0f) / row_amax) : 0.0f;",
        "    if (tid == 0) kv_gscale[out_row] = gscale;",
        "    #pragma unroll",
        "    for (int st = 0; st < N_STEPS; ++st) {",
        "        const int32_t b16 = quad_id + st * 32;",
        "        if (b16 < N_BLK16) {",
        "            const int32_t d0 = (b16 << 4) + (quad_lane << 2);",
        "            const float v0 = vals[st * 4 + 0], v1 = vals[st * 4 + 1], v2 = vals[st * 4 + 2], v3 = vals[st * 4 + 3];",
        "            const float qmax = sm120_quad_reduce_max(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));",
        "            const float raw_sf = qmax * (1.0f / 6.0f) * inv_gscale;",
        "            uint8_t dummy_sgn = 0u;",
        "            const uint8_t sf_u8 = (qmax > 0.0f && inv_gscale > 0.0f) ? sm120_f32_bits_to_ue4m3_signed(__float_as_uint(raw_sf), 0u, dummy_sgn) : static_cast<uint8_t>(0u);",
        "            const float sf_f = ue4m3_to_f32_u(sf_u8);",
        "            const float inv_blk = (sf_f > 0.0f && gscale > 0.0f) ? (1.0f / (sf_f * gscale)) : 0.0f;",
        "            row_fp4[(d0 >> 1) + 0] = pack_e2m1x2_rn(v0 * inv_blk, v1 * inv_blk);",
        "            row_fp4[(d0 >> 1) + 1] = pack_e2m1x2_rn(v2 * inv_blk, v3 * inv_blk);",
        "            if (quad_lane == 0) row_sf[b16] = sf_u8;",
        "        }",
        "    }",
    ]
    return _emit_kernel(
        kernel_name=kname, params=params, body_stmts=body, program_kind="sm120_kv_norm_rope_nvfp4",
        monoid_kind=MonoidKind.RMS_SQ_SUM, epilogue_ops=(), default_block=(threads, 1, 1), smem_bytes=0,
        features=("sm120_kv_norm_rope_nvfp4", f"head_dim={d_val}", f"w_{weight_mode}", "q14_rope", "zero_i2f", "zero_f2i"),
        stage_role=StageRole.RMS_NORM, output_param_names=("kv_fp4", "kv_sf", "kv_gscale"), weight_param_names=("kv_norm_w",),
        extra_helpers=(_SM120_SWAR_I8_HELPERS,), bf16=False,
        tile_config=(("head_dim", d_val), ("threads", threads), ("weight_mode", weight_mode)),
        ptr_bindings=(("kv_i8", "in_edge", "0"), ("kv_sc", "in_edge", "1"), ("kv_norm_w", "in_edge", "2"), ("cos_i16", "in_edge", "3"), ("sin_i16", "in_edge", "4"), ("kv_fp4", "out_edge", "0"), ("kv_sf", "out_edge", "1"), ("kv_gscale", "out_edge", "2")),
    )


def emit_sm120_q_rope_i8_cuda(
    *,
    head_dim: int = 512,
    inverse: bool = False,
    act_mode: Literal["i8", "blk64_i8"] = "i8",
    kernel_name: str | None = None,
) -> Sm120JitKernelSource:
    """Emit SM 120 Q1.14 mantissa-form FFMA RoPE on INT8 wire Q -> per-head INT8 wire (0 I2F/F2I/BF16)."""
    d_val = int(head_dim)
    if d_val <= 0 or (d_val % 2) != 0:
        raise ValueError(f"head_dim must be a positive even integer, got {head_dim}")
    if act_mode not in ("i8", "blk64_i8"):
        raise ValueError(f"Unsupported act_mode={act_mode!r}; expected 'i8' or 'blk64_i8'")
    if act_mode == "blk64_i8" and (d_val % 64) != 0:
        raise ValueError(f"head_dim must be a multiple of 64 for act_mode='blk64_i8', got {head_dim}")
    threads = 128
    n_pairs = d_val // 2
    n_blk64 = d_val // 64
    ppt = (n_pairs + threads - 1) // threads
    dir_tag = "inv" if inverse else "fwd"
    act_tag = "_blk64" if act_mode == "blk64_i8" else ""
    kname = _sanitize_ident(kernel_name or f"sm120_q_rope_i8_d{d_val}_{dir_tag}{act_tag}")
    q_sc_param = (
        ("const uint8_t* __restrict__ q_sc", "q_sc", "ptr")
        if act_mode == "blk64_i8"
        else ("const float* __restrict__ q_sc", "q_sc", "ptr")
    )
    params = [
        ("const int8_t* __restrict__ q_i8", "q_i8", "ptr"),
        q_sc_param,
        ("const int16_t* __restrict__ cos_i16", "cos_i16", "ptr"),
        ("const int16_t* __restrict__ sin_i16", "sin_i16", "ptr"),
        ("int8_t* __restrict__ out_i8", "out_i8", "ptr"),
        ("float* __restrict__ out_sc", "out_sc", "ptr"),
        ("int32_t B", "B", "i32"),
        ("int32_t seqlen", "seqlen", "i32"),
        ("int32_t H", "H", "i32"),
        ("int32_t rope_dim", "rope_dim", "i32"),
        ("int32_t q_sc_per_head", "q_sc_per_head", "i32"),
        ("uint32_t prng_seed", "prng_seed", "u32"),
    ]
    rot_re = "fmaf(r0, c0, i0 * s0)" if inverse else "fmaf(r0, c0, -i0 * s0)"
    rot_im = "fmaf(i0, c0, -r0 * s0)" if inverse else "fmaf(r0, s0, i0 * c0)"
    if act_mode == "blk64_i8":
        sc_setup = [
            f"    constexpr int32_t N_BLK64 = {n_blk64};",
            "    (void)q_sc_per_head;",
            "    const uint8_t* head_sc = q_sc + head_idx * N_BLK64;",
        ]
        load_pair = [
            "            const float bs = sm120_swar_ue8m0_to_f32(head_sc[d0 >> 6]);",
            "            float r0 = sm120_i22_to_f32_no_i2f(static_cast<int32_t>(q_i8[q_off + d0])) * bs;",
            "            float i0 = sm120_i22_to_f32_no_i2f(static_cast<int32_t>(q_i8[q_off + d0 + 1])) * bs;",
        ]
        out_sc_lines = [
            "    const bool nz = (head_amax > 1e-12f);",
            "    if (tid == 0) out_sc[head_idx] = nz ? (head_amax * (1.0f / 127.0f)) : 0.0f;",
            "    const float inv_sc = nz ? (127.0f / head_amax) : 0.0f;",
        ]
    else:
        sc_setup = [
            "    const float in_sc = q_sc[(q_sc_per_head != 0) ? head_idx : tok];",
        ]
        load_pair = [
            "            float r0 = sm120_i22_to_f32_no_i2f(static_cast<int32_t>(q_i8[q_off + d0]));",
            "            float i0 = sm120_i22_to_f32_no_i2f(static_cast<int32_t>(q_i8[q_off + d0 + 1]));",
        ]
        out_sc_lines = [
            "    const bool nz = (head_amax > 1e-12f && in_sc != 0.0f);",
            "    if (tid == 0) out_sc[head_idx] = nz ? (head_amax * fabsf(in_sc) * (1.0f / 127.0f)) : 0.0f;",
            "    const float inv_sc = nz ? (((in_sc < 0.0f) ? -127.0f : 127.0f) / head_amax) : 0.0f;",
        ]
    body = [
        f"    constexpr int32_t D = {d_val}, N_PAIRS = {n_pairs}, PPT = {ppt};",
        "    __shared__ float sm_red[4];",
        "    const int32_t h = static_cast<int32_t>(blockIdx.x), m = static_cast<int32_t>(blockIdx.y), b = static_cast<int32_t>(blockIdx.z);",
        "    if (h >= H || m >= seqlen || b >= B) return;",
        "    const int32_t tid = static_cast<int32_t>(threadIdx.x);",
        "    const int64_t tok = static_cast<int64_t>(b) * seqlen + m;",
        "    const int64_t head_idx = tok * H + h;",
        "    const int64_t q_off = head_idx * D;",
        *sc_setup,
        "    const int32_t rope_start = D - rope_dim;",
        "    const int32_t r_pairs = rope_dim >> 1;",
        "    const bool has_rope = (cos_i16 != nullptr && sin_i16 != nullptr && rope_dim > 0);",
        "    const int16_t* cos_row = has_rope ? (cos_i16 + static_cast<int64_t>(m) * r_pairs) : nullptr;",
        "    const int16_t* sin_row = has_rope ? (sin_i16 + static_cast<int64_t>(m) * r_pairs) : nullptr;",
        "    float vr[PPT], vi[PPT];",
        "    float loc_amax = 0.0f;",
        "    #pragma unroll",
        "    for (int e = 0; e < PPT; ++e) {",
        f"        const int32_t p = tid + e * {threads};",
        "        if (p < N_PAIRS) {",
        "            const int32_t d0 = p << 1;",
        *load_pair,
        "            if (has_rope && d0 >= rope_start) {",
        "                const int32_t rp = (d0 - rope_start) >> 1;",
        "                const float c0 = sm120_swar_q14_to_f32(cos_row[rp]);",
        "                const float s0 = sm120_swar_q14_to_f32(sin_row[rp]);",
        f"                const float nr = {rot_re};",
        f"                const float ni = {rot_im};",
        "                r0 = nr; i0 = ni;",
        "            }",
        "            vr[e] = r0; vi[e] = i0;",
        "            loc_amax = fmaxf(loc_amax, fmaxf(fabsf(r0), fabsf(i0)));",
        "        } else {",
        "            vr[e] = 0.0f; vi[e] = 0.0f;",
        "        }",
        "    }",
        "    const float head_amax = sm120_block_reduce_max<128>(loc_amax, sm_red);",
        *out_sc_lines,
        "    const uint32_t h_seed = sm120_swar_hash32(prng_seed ^ (static_cast<uint32_t>(head_idx) * 0x9E3779B9u));",
        "    #pragma unroll",
        "    for (int e = 0; e < PPT; ++e) {",
        f"        const int32_t p = tid + e * {threads};",
        "        if (p < N_PAIRS) {",
        "            const int32_t d0 = p << 1;",
        "            const uint32_t rnd = sm120_swar_hash32(h_seed ^ (static_cast<uint32_t>(p) * 0x85EBCA6Bu));",
        "            const uint32_t rnd2 = sm120_swar_hash32(rnd ^ 0xA5A5A5A5u);",
        "            out_i8[q_off + d0] = sm120_swar_f32_to_i8_opt_sr(vr[e] * inv_sc, prng_seed, rnd);",
        "            out_i8[q_off + d0 + 1] = sm120_swar_f32_to_i8_opt_sr(vi[e] * inv_sc, prng_seed, rnd2);",
        "        }",
        "    }",
    ]
    return _emit_kernel(
        kernel_name=kname, params=params, body_stmts=body, program_kind="sm120_q_rope_i8",
        monoid_kind=MonoidKind.OVERWRITE, epilogue_ops=(), default_block=(threads, 1, 1), smem_bytes=0,
        features=("sm120_q_rope_i8", f"head_dim={d_val}", f"rope_{dir_tag}", f"act_{act_mode}", "q14_rope", "zero_i2f", "zero_f2i"),
        stage_role=StageRole.POINTWISE, output_param_names=("out_i8", "out_sc"),
        extra_helpers=(_SM120_SWAR_I8_HELPERS,), bf16=False,
        tile_config=(("head_dim", d_val), ("threads", threads), ("inverse", inverse), ("act_mode", act_mode)),
        ptr_bindings=(("q_i8", "in_edge", "0"), ("q_sc", "in_edge", "1"), ("cos_i16", "in_edge", "2"), ("sin_i16", "in_edge", "3"), ("out_i8", "out_edge", "0"), ("out_sc", "out_edge", "1")),
    )


def emit_sm120_nvfp4_sparse_attn_cuda(
    *,
    head_dim: int = 512,
    out_mode: Literal["i8", "bf16"] = "i8",
    q_is_i8: bool = False,
    q_sc_per_head: bool = True,
    rope_is_q14: bool = False,
    mqa_tc: bool = False,
    kernel_name: str | None = None,
) -> Sm120JitKernelSource:
    """Emit SM 120 NVFP4-KV sparse attention with Q5.2->E5M2 SWAR softmax (or MQA/GQA TC lowering when ``mqa_tc=True``), optional INT8-wire Q, Q1.14/F32 inverse RoPE, and I8/BF16 output (0 I2F/F2I)."""
    if mqa_tc:
        if not q_is_i8:
            raise ValueError("mqa_tc=True requires q_is_i8=True")
        return emit_sm120_nvfp4_mqa_tc_sparse_attn_cuda(
            head_dim=head_dim,
            q_sc_per_head=q_sc_per_head,
            kernel_name=kernel_name,
        )
    d_val = int(head_dim)
    if d_val <= 0 or (d_val % 16) != 0:
        raise ValueError(f"head_dim must be a positive multiple of 16 for NVFP4 sparse attention, got {head_dim}")
    if out_mode not in ("i8", "bf16"):
        raise ValueError(f"Unsupported out_mode={out_mode!r}; expected 'i8' or 'bf16'")
    threads = 128
    vec4 = (d_val % (threads * 4)) == 0
    q_tag = "_qi8" + ("_ph" if q_sc_per_head else "_pt") if q_is_i8 else ""
    r_tag = "_rq14" if rope_is_q14 else ""
    kname = _sanitize_ident(kernel_name or f"sm120_nvfp4_sparse_attn_d{d_val}_{out_mode}{q_tag}{r_tag}")

    q_in_params = (
        [
            ("const int8_t* __restrict__ Q", "Q", "ptr"),
            ("const float* __restrict__ Q_scale", "Q_scale", "ptr"),
        ]
        if q_is_i8
        else [("const uint16_t* __restrict__ Q", "Q", "ptr")]
    )
    rope_in_params = (
        [
            ("const int16_t* __restrict__ rope_cos_i16", "rope_cos_i16", "ptr"),
            ("const int16_t* __restrict__ rope_sin_i16", "rope_sin_i16", "ptr"),
        ]
        if rope_is_q14
        else [("const float* __restrict__ rope_cos_sin", "rope_cos_sin", "ptr")]
    )
    common_in = [
        *q_in_params,
        ("const uint8_t* __restrict__ KV_fp4", "KV_fp4", "ptr"),
        ("const uint8_t* __restrict__ KV_sf", "KV_sf", "ptr"),
        ("const float* __restrict__ KV_gscale", "KV_gscale", "ptr"),
        ("const float* __restrict__ attn_sink", "attn_sink", "ptr"),
        ("const int32_t* __restrict__ topk_idxs", "topk_idxs", "ptr"),
        *rope_in_params,
    ]
    in_pbinds = tuple((p[1], "in_edge", str(i)) for i, p in enumerate(common_in))
    if out_mode == "i8":
        params = [
            *common_in,
            ("int8_t* __restrict__ O_i8", "O_i8", "ptr"),
            ("float* __restrict__ O_row_scale", "O_row_scale", "ptr"),
            ("float* __restrict__ tmp_f32", "tmp_f32", "ptr"),
            ("uint32_t* __restrict__ tmp_amax_u32", "tmp_amax_u32", "ptr"),
            ("uint32_t* __restrict__ tmp_done", "tmp_done", "ptr"),
            ("int32_t B", "B", "i32"),
            ("int32_t M", "M", "i32"),
            ("int32_t H", "H", "i32"),
            ("int32_t N_kv", "N_kv", "i32"),
            ("int32_t topk", "topk", "i32"),
            ("int32_t rope_dim", "rope_dim", "i32"),
            ("float softmax_scale", "softmax_scale", "f32"),
            ("uint32_t prng_seed", "prng_seed", "u32"),
        ]
        out_pnames = ("O_i8", "O_row_scale")
        pbinds = (*in_pbinds, ("O_i8", "out_edge", "0"), ("O_row_scale", "out_edge", "1"))
    else:
        params = [
            *common_in,
            ("uint16_t* __restrict__ O_bf16", "O_bf16", "ptr"),
            ("int32_t B", "B", "i32"),
            ("int32_t M", "M", "i32"),
            ("int32_t H", "H", "i32"),
            ("int32_t N_kv", "N_kv", "i32"),
            ("int32_t topk", "topk", "i32"),
            ("int32_t rope_dim", "rope_dim", "i32"),
            ("float softmax_scale", "softmax_scale", "f32"),
        ]
        out_pnames = ("O_bf16",)
        pbinds = (*in_pbinds, ("O_bf16", "out_edge", "0"))

    q_sc_setup = (
        [
            f"    const float eff_sm_scale = softmax_scale * Q_scale[{'((static_cast<int64_t>(b) * M + m) * H + h)' if q_sc_per_head else '(static_cast<int64_t>(b) * M + m)'}];"
        ]
        if q_is_i8
        else ["    const float eff_sm_scale = softmax_scale;"]
    )

    if vec4:
        n_v4 = d_val // (threads * 4)
        acc_count = n_v4 * 4
        if q_is_i8:
            load_q = [
                f"    float q_reg[{acc_count}]; float o_reg[{acc_count}];",
                "    const uint32_t* q_v4 = reinterpret_cast<const uint32_t*>(Q + q_off);",
                "    #pragma unroll",
                f"    for (int v = 0; v < {n_v4}; ++v) {{",
                f"        const uint32_t raw = q_v4[v * {threads} + tid];",
                "        q_reg[v * 4 + 0] = sm120_i22_to_f32_no_i2f(static_cast<int32_t>(static_cast<int8_t>(raw & 0xFFu)));",
                "        q_reg[v * 4 + 1] = sm120_i22_to_f32_no_i2f(static_cast<int32_t>(static_cast<int8_t>((raw >> 8) & 0xFFu)));",
                "        q_reg[v * 4 + 2] = sm120_i22_to_f32_no_i2f(static_cast<int32_t>(static_cast<int8_t>((raw >> 16) & 0xFFu)));",
                "        q_reg[v * 4 + 3] = sm120_i22_to_f32_no_i2f(static_cast<int32_t>(static_cast<int8_t>((raw >> 24) & 0xFFu)));",
                "        o_reg[v * 4 + 0] = 0.0f; o_reg[v * 4 + 1] = 0.0f; o_reg[v * 4 + 2] = 0.0f; o_reg[v * 4 + 3] = 0.0f;",
                "    }",
            ]
        else:
            load_q = [
                f"    float q_reg[{acc_count}]; float o_reg[{acc_count}];",
                "    const uint2* q_v4 = reinterpret_cast<const uint2*>(Q + q_off);",
                "    #pragma unroll",
                f"    for (int v = 0; v < {n_v4}; ++v) {{",
                f"        const uint2 raw = q_v4[v * {threads} + tid];",
                "        q_reg[v * 4 + 0] = bf16_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFu));",
                "        q_reg[v * 4 + 1] = bf16_to_f32(static_cast<uint16_t>(raw.x >> 16));",
                "        q_reg[v * 4 + 2] = bf16_to_f32(static_cast<uint16_t>(raw.y & 0xFFFFu));",
                "        q_reg[v * 4 + 3] = bf16_to_f32(static_cast<uint16_t>(raw.y >> 16));",
                "        o_reg[v * 4 + 0] = 0.0f; o_reg[v * 4 + 1] = 0.0f; o_reg[v * 4 + 2] = 0.0f; o_reg[v * 4 + 3] = 0.0f;",
                "    }",
            ]
        step_kv = [
            f"            float kv_reg[{acc_count}];",
            "            const uint16_t* kv_p2 = reinterpret_cast<const uint16_t*>(KV_fp4 + (kv_b_idx + idx) * D_HALF);",
            "            const uint8_t* kv_srow = KV_sf + (kv_b_idx + idx) * N_BLK16;",
            "            const float gs = KV_gscale[kv_b_idx + idx];",
            "            float dot = 0.0f;",
            "            #pragma unroll",
            f"            for (int v = 0; v < {n_v4}; ++v) {{",
            f"                const int32_t g = v * {threads} + tid;",
            "                const uint16_t pk2 = kv_p2[g];",
            "                const float blk_sc = ue4m3_to_f32_u(kv_srow[g >> 2]) * gs;",
            "                kv_reg[v * 4 + 0] = fp4_e2m1_to_f32(static_cast<uint8_t>(pk2 & 0x0Fu)) * blk_sc;",
            "                kv_reg[v * 4 + 1] = fp4_e2m1_to_f32(static_cast<uint8_t>((pk2 >> 4) & 0x0Fu)) * blk_sc;",
            "                kv_reg[v * 4 + 2] = fp4_e2m1_to_f32(static_cast<uint8_t>((pk2 >> 8) & 0x0Fu)) * blk_sc;",
            "                kv_reg[v * 4 + 3] = fp4_e2m1_to_f32(static_cast<uint8_t>((pk2 >> 12) & 0x0Fu)) * blk_sc;",
            "                dot = fmaf(q_reg[v * 4 + 0], kv_reg[v * 4 + 0], dot);",
            "                dot = fmaf(q_reg[v * 4 + 1], kv_reg[v * 4 + 1], dot);",
            "                dot = fmaf(q_reg[v * 4 + 2], kv_reg[v * 4 + 2], dot);",
            "                dot = fmaf(q_reg[v * 4 + 3], kv_reg[v * 4 + 3], dot);",
            "            }",
        ]
        if rope_is_q14:
            norm_and_rope = [
                "    const int32_t rope_start = D - rope_dim;",
                "    const int32_t r_pairs = rope_dim >> 1;",
                "    const bool has_rope = (rope_cos_i16 != nullptr && rope_sin_i16 != nullptr && rope_dim > 0);",
                "    const int16_t* cos_row = has_rope ? (rope_cos_i16 + static_cast<int64_t>(m) * r_pairs) : nullptr;",
                "    const int16_t* sin_row = has_rope ? (rope_sin_i16 + static_cast<int64_t>(m) * r_pairs) : nullptr;",
                "    #pragma unroll",
                f"    for (int v = 0; v < {n_v4}; ++v) {{",
                "        o_reg[v * 4 + 0] *= inv_l; o_reg[v * 4 + 1] *= inv_l;",
                "        o_reg[v * 4 + 2] *= inv_l; o_reg[v * 4 + 3] *= inv_l;",
                "        if (has_rope) {",
                f"            const int32_t d0 = (v * {threads} + tid) * 4;",
                "            if (d0 >= rope_start) {",
                "                const int32_t p0 = (d0 - rope_start) >> 1;",
                "                const float c0 = sm120_swar_q14_to_f32(cos_row[p0]), s0 = sm120_swar_q14_to_f32(sin_row[p0]);",
                "                const float r0 = o_reg[v * 4 + 0], i0 = o_reg[v * 4 + 1];",
                "                o_reg[v * 4 + 0] = fmaf(r0, c0, i0 * s0);",
                "                o_reg[v * 4 + 1] = fmaf(i0, c0, -r0 * s0);",
                "            }",
                "            if (d0 + 2 >= rope_start) {",
                "                const int32_t p1 = ((d0 + 2) - rope_start) >> 1;",
                "                const float c1 = sm120_swar_q14_to_f32(cos_row[p1]), s1 = sm120_swar_q14_to_f32(sin_row[p1]);",
                "                const float r1 = o_reg[v * 4 + 2], i1 = o_reg[v * 4 + 3];",
                "                o_reg[v * 4 + 2] = fmaf(r1, c1, i1 * s1);",
                "                o_reg[v * 4 + 3] = fmaf(i1, c1, -r1 * s1);",
                "            }",
                "        }",
                "    }",
            ]
        else:
            norm_and_rope = [
                "    const int32_t rope_start = D - rope_dim;",
                "    const float* cs_row = (rope_cos_sin != nullptr && rope_dim > 0) ? (rope_cos_sin + static_cast<int64_t>(m) * rope_dim) : nullptr;",
                "    #pragma unroll",
                f"    for (int v = 0; v < {n_v4}; ++v) {{",
                "        o_reg[v * 4 + 0] *= inv_l; o_reg[v * 4 + 1] *= inv_l;",
                "        o_reg[v * 4 + 2] *= inv_l; o_reg[v * 4 + 3] *= inv_l;",
                "        if (cs_row != nullptr) {",
                f"            const int32_t d0 = (v * {threads} + tid) * 4;",
                "            if (d0 >= rope_start) {",
                "                const int32_t ro = d0 - rope_start;",
                "                const float c0 = cs_row[ro + 0], s0 = cs_row[ro + 1];",
                "                const float r0 = o_reg[v * 4 + 0], i0 = o_reg[v * 4 + 1];",
                "                o_reg[v * 4 + 0] = fmaf(r0, c0, i0 * s0);",
                "                o_reg[v * 4 + 1] = fmaf(i0, c0, -r0 * s0);",
                "            }",
                "            if (d0 + 2 >= rope_start) {",
                "                const int32_t ro = (d0 + 2) - rope_start;",
                "                const float c1 = cs_row[ro + 0], s1 = cs_row[ro + 1];",
                "                const float r1 = o_reg[v * 4 + 2], i1 = o_reg[v * 4 + 3];",
                "                o_reg[v * 4 + 2] = fmaf(r1, c1, i1 * s1);",
                "                o_reg[v * 4 + 3] = fmaf(i1, c1, -r1 * s1);",
                "            }",
                "        }",
                "    }",
            ]
        write_tmp_or_bf16 = (
            [
                "    float loc_amax = 0.0f;",
                "    float* dst_f32 = tmp_f32 + q_off;",
                "    #pragma unroll",
                f"    for (int v = 0; v < {n_v4}; ++v) {{",
                f"        const int32_t d0 = (v * {threads} + tid) * 4;",
                "        dst_f32[d0 + 0] = o_reg[v * 4 + 0]; dst_f32[d0 + 1] = o_reg[v * 4 + 1];",
                "        dst_f32[d0 + 2] = o_reg[v * 4 + 2]; dst_f32[d0 + 3] = o_reg[v * 4 + 3];",
                "        loc_amax = fmaxf(loc_amax, fmaxf(fmaxf(fabsf(o_reg[v * 4 + 0]), fabsf(o_reg[v * 4 + 1])), fmaxf(fabsf(o_reg[v * 4 + 2]), fabsf(o_reg[v * 4 + 3]))));",
                "    }",
            ]
            if out_mode == "i8"
            else [
                "    uint2* o_v4 = reinterpret_cast<uint2*>(O_bf16 + q_off);",
                "    #pragma unroll",
                f"    for (int v = 0; v < {n_v4}; ++v) {{",
                "        const uint32_t b0 = static_cast<uint32_t>(f32_to_bf16_rn(o_reg[v * 4 + 0]));",
                "        const uint32_t b1 = static_cast<uint32_t>(f32_to_bf16_rn(o_reg[v * 4 + 1]));",
                "        const uint32_t b2 = static_cast<uint32_t>(f32_to_bf16_rn(o_reg[v * 4 + 2]));",
                "        const uint32_t b3 = static_cast<uint32_t>(f32_to_bf16_rn(o_reg[v * 4 + 3]));",
                f"        o_v4[v * {threads} + tid] = make_uint2(b0 | (b1 << 16), b2 | (b3 << 16));",
                "    }",
            ]
        )
    else:
        n_pairs = d_val // 2
        ppt = (n_pairs + threads - 1) // threads
        acc_count = ppt * 2
        q_elem_load = (
            lambda off_s: f"sm120_i22_to_f32_no_i2f(static_cast<int32_t>(Q[{off_s}]))"
            if q_is_i8
            else f"bf16_to_f32(Q[{off_s}])"
        )
        load_q = [
            f"    float q_reg[{acc_count}]; float o_reg[{acc_count}];",
            "    #pragma unroll",
            f"    for (int e = 0; e < {ppt}; ++e) {{",
            f"        const int32_t p = tid + e * {threads};",
            "        const int32_t d0 = p * 2;",
            f"        q_reg[e * 2 + 0] = (d0 < D) ? {q_elem_load('q_off + d0 + 0')} : 0.0f;",
            f"        q_reg[e * 2 + 1] = (d0 < D) ? {q_elem_load('q_off + d0 + 1')} : 0.0f;",
            "        o_reg[e * 2 + 0] = 0.0f; o_reg[e * 2 + 1] = 0.0f;",
            "    }",
        ]
        step_kv = [
            f"            float kv_reg[{acc_count}];",
            "            const uint8_t* kv_b = KV_fp4 + (kv_b_idx + idx) * D_HALF;",
            "            const uint8_t* kv_srow = KV_sf + (kv_b_idx + idx) * N_BLK16;",
            "            const float gs = KV_gscale[kv_b_idx + idx];",
            "            float dot = 0.0f;",
            "            #pragma unroll",
            f"            for (int e = 0; e < {ppt}; ++e) {{",
            f"                const int32_t p = tid + e * {threads};",
            "                if (p < D_HALF) {",
            "                    const uint8_t pk = kv_b[p];",
            "                    const float blk_sc = ue4m3_to_f32_u(kv_srow[p >> 3]) * gs;",
            "                    kv_reg[e * 2 + 0] = fp4_e2m1_to_f32(pk & 0x0Fu) * blk_sc;",
            "                    kv_reg[e * 2 + 1] = fp4_e2m1_to_f32(pk >> 4) * blk_sc;",
            "                    dot = fmaf(q_reg[e * 2 + 0], kv_reg[e * 2 + 0], dot);",
            "                    dot = fmaf(q_reg[e * 2 + 1], kv_reg[e * 2 + 1], dot);",
            "                } else { kv_reg[e * 2 + 0] = 0.0f; kv_reg[e * 2 + 1] = 0.0f; }",
            "            }",
        ]
        if rope_is_q14:
            norm_and_rope = [
                "    const int32_t rope_start = D - rope_dim;",
                "    const int32_t r_pairs = rope_dim >> 1;",
                "    const bool has_rope = (rope_cos_i16 != nullptr && rope_sin_i16 != nullptr && rope_dim > 0);",
                "    const int16_t* cos_row = has_rope ? (rope_cos_i16 + static_cast<int64_t>(m) * r_pairs) : nullptr;",
                "    const int16_t* sin_row = has_rope ? (rope_sin_i16 + static_cast<int64_t>(m) * r_pairs) : nullptr;",
                "    #pragma unroll",
                f"    for (int e = 0; e < {ppt}; ++e) {{",
                f"        const int32_t d0 = (tid + e * {threads}) * 2;",
                "        o_reg[e * 2 + 0] *= inv_l; o_reg[e * 2 + 1] *= inv_l;",
                "        if (has_rope && d0 < D && d0 >= rope_start) {",
                "            const int32_t p0 = (d0 - rope_start) >> 1;",
                "            const float c0 = sm120_swar_q14_to_f32(cos_row[p0]), s0 = sm120_swar_q14_to_f32(sin_row[p0]);",
                "            const float r0 = o_reg[e * 2 + 0], i0 = o_reg[e * 2 + 1];",
                "            o_reg[e * 2 + 0] = fmaf(r0, c0, i0 * s0);",
                "            o_reg[e * 2 + 1] = fmaf(i0, c0, -r0 * s0);",
                "        }",
                "    }",
            ]
        else:
            norm_and_rope = [
                "    const int32_t rope_start = D - rope_dim;",
                "    const float* cs_row = (rope_cos_sin != nullptr && rope_dim > 0) ? (rope_cos_sin + static_cast<int64_t>(m) * rope_dim) : nullptr;",
                "    #pragma unroll",
                f"    for (int e = 0; e < {ppt}; ++e) {{",
                f"        const int32_t d0 = (tid + e * {threads}) * 2;",
                "        o_reg[e * 2 + 0] *= inv_l; o_reg[e * 2 + 1] *= inv_l;",
                "        if (cs_row != nullptr && d0 < D && d0 >= rope_start) {",
                "            const int32_t ro = d0 - rope_start;",
                "            const float c0 = cs_row[ro + 0], s0 = cs_row[ro + 1];",
                "            const float r0 = o_reg[e * 2 + 0], i0 = o_reg[e * 2 + 1];",
                "            o_reg[e * 2 + 0] = fmaf(r0, c0, i0 * s0);",
                "            o_reg[e * 2 + 1] = fmaf(i0, c0, -r0 * s0);",
                "        }",
                "    }",
            ]
        write_tmp_or_bf16 = (
            [
                "    float loc_amax = 0.0f;",
                "    float* dst_f32 = tmp_f32 + q_off;",
                "    #pragma unroll",
                f"    for (int e = 0; e < {ppt}; ++e) {{",
                f"        const int32_t d0 = (tid + e * {threads}) * 2;",
                "        if (d0 < D) {",
                "            dst_f32[d0 + 0] = o_reg[e * 2 + 0]; dst_f32[d0 + 1] = o_reg[e * 2 + 1];",
                "            loc_amax = fmaxf(loc_amax, fmaxf(fabsf(o_reg[e * 2 + 0]), fabsf(o_reg[e * 2 + 1])));",
                "        }",
                "    }",
            ]
            if out_mode == "i8"
            else [
                "    #pragma unroll",
                f"    for (int e = 0; e < {ppt}; ++e) {{",
                f"        const int32_t d0 = (tid + e * {threads}) * 2;",
                "        if (d0 < D) {",
                "            O_bf16[q_off + d0 + 0] = f32_to_bf16_rn(o_reg[e * 2 + 0]);",
                "            O_bf16[q_off + d0 + 1] = f32_to_bf16_rn(o_reg[e * 2 + 1]);",
                "        }",
                "    }",
            ]
        )

    i8_epilogue = (
        [
            "    const float head_amax = sm120_block_reduce_max<128>(loc_amax, sm_red);",
            "    const int32_t tok = b * M + m;",
            "    if (tid == 0) atomicMax(&tmp_amax_u32[tok], __float_as_uint(head_amax));",
            "    __threadfence();",
            "    __syncthreads();",
            "    if (tid == 0) sm_is_last = (atomicAdd(&tmp_done[tok], 1u) == static_cast<uint32_t>(H - 1)) ? 1 : 0;",
            "    __syncthreads();",
            "    if (sm_is_last != 0) {",
            "        const float row_amax = __uint_as_float(sm120_swar_ldcg_u32(&tmp_amax_u32[tok]));",
            "        __syncthreads();",
            "        if (tid == 0) {",
            "            tmp_amax_u32[tok] = 0u;",
            "            tmp_done[tok] = 0u;",
            "            O_row_scale[tok] = (row_amax > 1e-12f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;",
            "        }",
            "        const float inv_sc = (row_amax > 1e-12f) ? (127.0f / row_amax) : 0.0f;",
            "        const int32_t row_elems = H * D;",
            "        const int64_t tok_off = static_cast<int64_t>(tok) * row_elems;",
            "        const uint32_t row_seed = sm120_swar_hash32(prng_seed ^ (static_cast<uint32_t>(tok) * 0x9E3779B9u));",
            f"        for (int32_t c4 = tid * 4; c4 < row_elems; c4 += {threads * 4}) {{",
            "            const uint32_t h0 = sm120_swar_hash32(row_seed ^ (static_cast<uint32_t>(c4 >> 2) * 0x85EBCA6Bu));",
            "            const uint32_t h1 = sm120_swar_hash32(h0 ^ 0xA5A5A5A5u);",
            "            const uint32_t rs[4] = {h0 & 0xFFFFu, h0 >> 16, h1 & 0xFFFFu, h1 >> 16};",
            "            uint32_t o4 = 0u;",
            "            #pragma unroll",
            "            for (int l = 0; l < 4; ++l) {",
            "                if (c4 + l < row_elems) {",
            "                    const int8_t qi = sm120_swar_f32_to_i8_sr(sm120_swar_ldcg_f32(&tmp_f32[tok_off + c4 + l]) * inv_sc, rs[l]);",
            "                    o4 |= static_cast<uint32_t>(static_cast<uint8_t>(qi)) << (l * 8);",
            "                }",
            "            }",
            "            sm120_swar_store_u32(O_i8 + tok_off + c4, o4, row_elems - c4);",
            "        }",
            "    }",
        ]
        if out_mode == "i8"
        else []
    )

    body = [
        f"    constexpr int32_t D = {d_val}, D_HALF = {d_val // 2}, N_BLK16 = {d_val // 16};",
        "    constexpr float LOG2E_X4 = 5.770780163555854f;",
        "    __shared__ float sm_red[4];",
        f"    __shared__ int32_t sm_idx[{threads}];",
        *(["    __shared__ int32_t sm_is_last;"] if out_mode == "i8" else []),
        "    const int32_t h = static_cast<int32_t>(blockIdx.x), m = static_cast<int32_t>(blockIdx.y), b = static_cast<int32_t>(blockIdx.z);",
        "    if (h >= H || m >= M || b >= B) return;",
        "    const int32_t tid = static_cast<int32_t>(threadIdx.x);",
        "    const int64_t q_off = ((static_cast<int64_t>(b) * M + m) * H + h) * D;",
        "    const int64_t kv_b_idx = static_cast<int64_t>(b) * N_kv;",
        "    const int64_t idx_off = (static_cast<int64_t>(b) * M + m) * topk;",
        *q_sc_setup,
        *load_q,
        "    int32_t m_q52 = -16777216;",
        "    float l_cur = 0.0f;",
        f"    for (int32_t t0 = 0; t0 < topk; t0 += {threads}) {{",
        f"        const int32_t chunk = (topk - t0 < {threads}) ? (topk - t0) : {threads};",
        "        sm_idx[tid] = (tid < chunk) ? topk_idxs[idx_off + t0 + tid] : -1;",
        "        __syncthreads();",
        "        for (int32_t u = 0; u < chunk; ++u) {",
        "            const int32_t idx = sm_idx[u];",
        "            if (idx < 0 || idx >= N_kv) continue;",
        *step_kv,
        "            const float score = sm120_block_reduce_sum<128>(dot, sm_red) * eff_sm_scale;",
        "            const int32_t s_q52 = sm120_swar_f32_to_q52_signed(score * LOG2E_X4);",
        "            const int32_t s_ceil4 = (s_q52 + 3) & ~3;",
        "            const int32_t m_new = (l_cur > 0.0f) ? ((s_ceil4 > m_q52) ? s_ceil4 : m_q52) : s_ceil4;",
        "            const int32_t d_sc_i = m_new - s_q52;",
        "            const uint32_t u_sc = (d_sc_i <= 0) ? 0u : ((d_sc_i > 60) ? 60u : static_cast<uint32_t>(d_sc_i));",
        "            const int32_t d_al_i = (l_cur > 0.0f) ? (m_new - m_q52) : 60;",
        "            const uint32_t u_al = (d_al_i <= 0) ? 0u : ((d_al_i > 60) ? 60u : static_cast<uint32_t>(d_al_i));",
        "            const uint32_t ep = sm120_swar_e5m2_from_q52_4x(u_sc | (u_al << 8));",
        "            const float w = sm120_swar_e5m2_to_f32_no_i2f(ep & 0xFFu);",
        "            const float alpha = (l_cur > 0.0f) ? sm120_swar_e5m2_to_f32_no_i2f((ep >> 8) & 0xFFu) : 0.0f;",
        "            l_cur = fmaf(l_cur, alpha, w);",
        "            m_q52 = m_new;",
        "            #pragma unroll",
        f"            for (int e = 0; e < {acc_count}; ++e) o_reg[e] = fmaf(w, kv_reg[e], o_reg[e] * alpha);",
        "        }",
        "        __syncthreads();",
        "    }",
        "    float inv_l = 0.0f;",
        "    if (l_cur > 0.0f) {",
        "        const int32_t snk_q52 = sm120_swar_f32_to_q52_signed(attn_sink[h] * LOG2E_X4);",
        "        const int32_t snk_ceil4 = (snk_q52 + 3) & ~3;",
        "        const int32_t m_fin = (snk_ceil4 > m_q52) ? snk_ceil4 : m_q52;",
        "        const int32_t d_old_i = m_fin - m_q52;",
        "        const int32_t d_snk_i = m_fin - snk_q52;",
        "        const uint32_t u_old = (d_old_i <= 0) ? 0u : ((d_old_i > 60) ? 60u : static_cast<uint32_t>(d_old_i));",
        "        const uint32_t u_snk = (d_snk_i <= 0) ? 0u : ((d_snk_i > 60) ? 60u : static_cast<uint32_t>(d_snk_i));",
        "        const uint32_t ep = sm120_swar_e5m2_from_q52_4x(u_old | (u_snk << 8));",
        "        const float s_old = sm120_swar_e5m2_to_f32_no_i2f(ep & 0xFFu);",
        "        const float s_snk = sm120_swar_e5m2_to_f32_no_i2f((ep >> 8) & 0xFFu);",
        "        const float l_fin = fmaf(l_cur, s_old, s_snk);",
        "        inv_l = (l_fin > 0.0f) ? (s_old / l_fin) : 0.0f;",
        "    }",
        *norm_and_rope,
        *write_tmp_or_bf16,
        *i8_epilogue,
    ]
    return _emit_kernel(
        kernel_name=kname, params=params, body_stmts=body, program_kind="sm120_nvfp4_sparse_attn",
        monoid_kind=MonoidKind.ONLINE_SOFTMAX, epilogue_ops=(), default_block=(threads, 1, 1), smem_bytes=0,
        features=(
            "sm120_nvfp4_sparse_attn", f"head_dim={d_val}", f"out_{out_mode}",
            "q_i8" if q_is_i8 else "q_bf16", "q14_rope" if rope_is_q14 else "f32_rope",
            "q52_e5m2_softmax", "fused_inv_rope", "zero_i2f", "zero_f2i",
        ),
        stage_role=StageRole.SIMT_SOFTMAX, output_param_names=out_pnames,
        extra_helpers=(_SM120_SWAR_I8_HELPERS,), bf16=(out_mode == "bf16"),
        tile_config=(("head_dim", d_val), ("threads", threads), ("out_mode", out_mode), ("q_is_i8", q_is_i8), ("rope_is_q14", rope_is_q14)),
        ptr_bindings=pbinds,
    )


_SM120_MQA_TC_MMA_HELPERS = r"""
struct __align__(16) sm120_mqa_u128_t { uint32_t x, y, z, w; };

static __device__ __forceinline__ uint32_t sm120_mqa_cvta_shared_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

static __device__ __forceinline__ void sm120_mqa_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p
) {
    const uint32_t addr = sm120_mqa_cvta_shared_u32(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

static __device__ __forceinline__ void sm120_mqa_mma_s8_m16n8k32_zero(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    int32_t z = 0;
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(z));
}

static __device__ __forceinline__ void sm120_mqa_mma_mxf4_e4m3_e2m1_m16n8k32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{0,0},{%11},{0,0};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

static __device__ __forceinline__ float sm120_mqa_ex2_approx_ftz(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

static __device__ __forceinline__ float sm120_mqa_lg2_approx_ftz(float x) {
    float y;
    asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(fmaxf(x, 1.17549435e-38f)));
    return y;
}

static __device__ __forceinline__ float sm120_mqa_e2m1_to_f32_fast(uint32_t nib) {
    const uint32_t mag = nib & 7u;
    const uint32_t exp_m = (mag == 0u) ? 0u : ((mag > 1u) ? (0xFCu + mag) : 0xFCu);
    return __uint_as_float(((nib & 8u) << 28u) | (exp_m << 22u));
}

static __device__ __forceinline__ uint32_t sm120_mqa_f32_to_u8_i8_noclamp(float v) {
    const uint32_t bits = __float_as_uint(__fadd_rn(v, 12582912.0f));
    return (bits - 0x4B400000u) & 0xFFu;
}

static __device__ __forceinline__ uint32_t sm120_mqa_e2m1x4_sc_to_i8x4(uint32_t nib4, float sc) {
    const uint32_t b0 = sm120_mqa_f32_to_u8_i8_noclamp(sm120_mqa_e2m1_to_f32_fast(nib4) * sc);
    const uint32_t b1 = sm120_mqa_f32_to_u8_i8_noclamp(sm120_mqa_e2m1_to_f32_fast(nib4 >> 4) * sc);
    const uint32_t b2 = sm120_mqa_f32_to_u8_i8_noclamp(sm120_mqa_e2m1_to_f32_fast(nib4 >> 8) * sc);
    const uint32_t b3 = sm120_mqa_f32_to_u8_i8_noclamp(sm120_mqa_e2m1_to_f32_fast(nib4 >> 12) * sc);
    return b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
}

static __device__ __forceinline__ float4 sm120_mqa_ldcg_f32x4(const float* p) {
    float4 v;
    asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
    return v;
}

static __device__ __forceinline__ void sm120_mqa_amax_to_e4m3_ue8m0(
    float amax, uint32_t& exp_u, float& inv_s
) {
    if (!(amax > 0.0f)) {
        exp_u = 127u;
        inv_s = 0.0f;
        return;
    }
    const uint32_t sc_u = __float_as_uint(fmaxf(amax * (1.0f / 448.0f), 1.17549435e-38f));
    const uint32_t raw_e = ((sc_u + 0x007FFFFFu) >> 23u) & 0xFFu;
    exp_u = (raw_e < 1u) ? 1u : ((raw_e > 253u) ? 253u : raw_e);
    inv_s = __uint_as_float((254u - exp_u) << 23u);
}
"""


def select_sm120_mqa_split_kv(
    *,
    bsz: int,
    seqlen: int,
    n_heads: int,
    n_kv_heads: int,
    topk_len: int,
    sm_count: int = 170,
    tile_bn: int = 32,
    max_splits: int = 64,
) -> int:
    """Choose generic SM 120 Split-KV partition count purely from tensor geometry and SM count."""
    b = max(1, int(bsz))
    m = max(1, int(seqlen))
    nh = max(1, int(n_heads))
    nkv = max(1, int(n_kv_heads))
    tk = max(0, int(topk_len))
    sms = max(1, int(sm_count))
    bn = max(1, int(tile_bn))
    cap = max(1, int(max_splits))
    if tk < 128 or (nh % nkv) != 0:
        return 1
    q_group = nh // nkv
    q_tiles_per_kv = (q_group + 15) // 16
    grid_base = b * m * nkv * q_tiles_per_kv
    target_ctas = sms * 2
    if grid_base >= target_ctas:
        return 1
    max_by_tk = max(1, tk // bn)
    max_sp = max(1, min(target_ctas // max(1, grid_base), max_by_tk, cap))
    best_sp = 1
    best_cost = float("inf")
    for sp in range(1, max_sp + 1):
        sp_chunk = (tk + sp - 1) // sp
        tiles = (sp_chunk + bn - 1) // bn
        waves = (grid_base * sp + target_ctas - 1) // target_ctas
        cost = float(waves * tiles) + 0.015 * float(sp)
        if cost < best_cost:
            best_cost = cost
            best_sp = sp
    return best_sp


def emit_sm120_nvfp4_mqa_tc_sparse_attn_cuda(
    *,
    head_dim: int = 512,
    q_sc_per_head: bool = True,
    tile_bn: int = 32,
    kernel_name: str | None = None,
) -> Sm120JitKernelSource:
    """Emit SM 120 MQA/GQA Tensor-Core (IMMA s8x8 QK + QMMA.SF MXFP4 e4m3xe2m1 PV) + Split-KV NVFP4 sparse attention kernel (0 I2F/F2I/BF16)."""
    d_val = int(head_dim)
    bn = int(tile_bn)
    if d_val <= 0 or (d_val % 64) != 0:
        raise ValueError(f"head_dim must be a positive multiple of 64 for MQA TC NVFP4 sparse attention, got {head_dim}")
    if bn != 32:
        raise ValueError(f"Unsupported tile_bn={tile_bn}; expected 32")
    if (d_val % 256) == 0:
        n_warps = 4
    elif (d_val % 128) == 0:
        n_warps = 2
    else:
        n_warps = 1
    threads = n_warps * _SM120_WARP_SIZE
    d_w = d_val // n_warps
    k32_total = d_val // 32
    k32_per_warp = d_w // 32
    dw_g16 = d_w // 16
    dw_n8 = d_w // 8
    row_v4_k = d_val // 16
    swz_mask = 7 if (row_v4_k % 8) == 0 else 3
    work_per_warp = max(2048, 16 * d_w)

    def _align16(x: int) -> int:
        return (x + 15) & ~15

    off_sk = 0
    sz_sk = bn * d_val
    off_svt = _align16(off_sk + sz_sk)
    sz_svt = d_val * 16
    off_swork = _align16(off_svt + sz_svt)
    sz_swork = n_warps * work_per_warp
    off_skv_sf = _align16(off_swork + sz_swork)
    sz_skv_sf = bn * (d_val // 16)
    off_ssfk = _align16(off_skv_sf + sz_skv_sf)
    sz_ssfk = bn * k32_total * 4
    off_skv_gs = _align16(off_ssfk + sz_ssfk)
    sz_skv_gs = bn * 4
    off_sidx = _align16(off_skv_gs + sz_skv_gs)
    sz_sidx = bn * 4
    off_sqsc = _align16(off_sidx + sz_sidx)
    sz_sqsc = 16 * 4
    off_svmask = _align16(off_sqsc + sz_sqsc)
    smem_bytes = _align16(off_svmask + 16)

    q_tag = "ph" if q_sc_per_head else "pt"
    kname = _sanitize_ident(kernel_name or f"sm120_nvfp4_mqa_tc_sparse_attn_d{d_val}_{q_tag}_bn{bn}")

    params: list[tuple[str, str, str]] = [
        ("const int8_t* __restrict__ Q", "Q", "ptr"),
        ("const float* __restrict__ Q_scale", "Q_scale", "ptr"),
        ("const uint8_t* __restrict__ KV_fp4", "KV_fp4", "ptr"),
        ("const uint8_t* __restrict__ KV_sf", "KV_sf", "ptr"),
        ("const float* __restrict__ KV_gscale", "KV_gscale", "ptr"),
        ("const int32_t* __restrict__ topk_idxs", "topk_idxs", "ptr"),
        ("float* __restrict__ O_partial", "O_partial", "ptr"),
        ("float* __restrict__ LSE_partial", "LSE_partial", "ptr"),
        ("int32_t B", "B", "i32"),
        ("int32_t M", "M", "i32"),
        ("int32_t H", "H", "i32"),
        ("int32_t H_kv", "H_kv", "i32"),
        ("int32_t N_kv", "N_kv", "i32"),
        ("int32_t topk", "topk", "i32"),
        ("int32_t split_kv", "split_kv", "i32"),
        ("int32_t idx_has_kv_head", "idx_has_kv_head", "i32"),
        ("float softmax_scale", "softmax_scale", "f32"),
    ]
    pbinds = (
        ("Q", "in_edge", "0"), ("Q_scale", "in_edge", "1"),
        ("KV_fp4", "in_edge", "2"), ("KV_sf", "in_edge", "3"), ("KV_gscale", "in_edge", "4"),
        ("topk_idxs", "in_edge", "5"),
        ("O_partial", "out_edge", "0"), ("LSE_partial", "out_edge", "1"),
    )

    qsc_load_expr = (
        "Q_scale[tok * H + h_abs]"
        if q_sc_per_head
        else "Q_scale[tok]"
    )

    if n_warps > 1:
        reduce_s_stmts = [
            "        float* sS_my = reinterpret_cast<float*>(sWork + w * WORK_PER_WARP);",
            "        #pragma unroll",
            "        for (int n = 0; n < 4; ++n) {",
            "            sS_my[(n * 4 + 0) * 32 + lane] = rS[n][0];",
            "            sS_my[(n * 4 + 1) * 32 + lane] = rS[n][1];",
            "            sS_my[(n * 4 + 2) * 32 + lane] = rS[n][2];",
            "            sS_my[(n * 4 + 3) * 32 + lane] = rS[n][3];",
            "        }",
            "        __syncthreads();",
            "        #pragma unroll",
            "        for (int n = 0; n < 4; ++n) {",
            "            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;",
            "            #pragma unroll",
            f"            for (int u = 0; u < {n_warps}; ++u) {{",
            "                const float* sS_u = reinterpret_cast<const float*>(sWork + u * WORK_PER_WARP);",
            "                a0 += sS_u[(n * 4 + 0) * 32 + lane];",
            "                a1 += sS_u[(n * 4 + 1) * 32 + lane];",
            "                a2 += sS_u[(n * 4 + 2) * 32 + lane];",
            "                a3 += sS_u[(n * 4 + 3) * 32 + lane];",
            "            }",
            "            rS[n][0] = a0; rS[n][1] = a1; rS[n][2] = a2; rS[n][3] = a3;",
            "        }",
        ]
    else:
        reduce_s_stmts = []

    body = [
        f"    constexpr int32_t D = {d_val}, D_HALF = {d_val // 2}, N_BLK16 = {d_val // 16};",
        f"    constexpr int32_t K32_TOTAL = {k32_total}, N_WARPS = {n_warps}, D_W = {d_w}, K32_PER_WARP = {k32_per_warp};",
        f"    constexpr int32_t DW_G16 = {dw_g16}, DW_N8 = {dw_n8}, ROW_V4_K = {row_v4_k}, SWZ_MASK = {swz_mask};",
        f"    constexpr int32_t WORK_PER_WARP = {work_per_warp}, RAW_ROW_BYTES = {d_w // 2};",
        "    constexpr float LOG2E = 1.44269504088896340736f;",
        "    extern __shared__ uint8_t smem_dyn[];",
        f"    sm120_mqa_u128_t* sK = reinterpret_cast<sm120_mqa_u128_t*>(smem_dyn + {off_sk});",
        f"    sm120_mqa_u128_t* sV_T = reinterpret_cast<sm120_mqa_u128_t*>(smem_dyn + {off_svt});",
        f"    uint8_t* sWork = smem_dyn + {off_swork};",
        f"    uint8_t* sKV_sf = smem_dyn + {off_skv_sf};",
        f"    float* sSFK = reinterpret_cast<float*>(smem_dyn + {off_ssfk});",
        f"    float* sKV_gs = reinterpret_cast<float*>(smem_dyn + {off_skv_gs});",
        f"    int32_t* sIdx = reinterpret_cast<int32_t*>(smem_dyn + {off_sidx});",
        f"    float* sQ_sc_log2 = reinterpret_cast<float*>(smem_dyn + {off_sqsc});",
        f"    uint32_t* sValidMask = reinterpret_cast<uint32_t*>(smem_dyn + {off_svmask});",
        "    const int32_t q_group = H / H_kv;",
        "    const int32_t q_tiles_per_kv = (q_group + 15) >> 4;",
        "    const int32_t tile_flat = static_cast<int32_t>(blockIdx.x);",
        "    const int32_t sp = static_cast<int32_t>(blockIdx.y);",
        "    const int32_t tok = static_cast<int32_t>(blockIdx.z);",
        "    if (tok >= B * M || sp >= split_kv) return;",
        "    const int32_t h_kv = tile_flat / q_tiles_per_kv;",
        "    const int32_t q_tile = tile_flat - h_kv * q_tiles_per_kv;",
        "    if (h_kv >= H_kv) return;",
        "    const int32_t q_h_base = h_kv * q_group + q_tile * 16;",
        "    const int32_t q_h_end = (h_kv + 1) * q_group;",
        "    const int32_t b = tok / M;",
        "    const int32_t tid = static_cast<int32_t>(threadIdx.x), w = tid >> 5, lane = tid & 31;",
        "    const int32_t gid = lane >> 2, tid4 = lane & 3;",
        "    const int32_t qbase = lane & ~3;",
        "    const int32_t src_a = qbase + ((tid4 & 1) << 1);",
        "    const int32_t src_b = src_a + 1;",
        "    const uint32_t sh_h = static_cast<uint32_t>(tid4 >> 1) << 4u;",
        "    if (tid < 16) {",
        "        const int32_t h_abs = q_h_base + tid;",
        f"        sQ_sc_log2[tid] = (h_abs < q_h_end) ? (softmax_scale * LOG2E * {qsc_load_expr}) : 0.0f;",
        "    }",
        "    const bool fast_q = ((reinterpret_cast<uintptr_t>(Q) & 15ULL) == 0ULL);",
        f"    for (int32_t idx = tid; idx < 16 * ROW_V4_K; idx += {threads}) {{",
        "        const int32_t r = idx / ROW_V4_K, c16 = idx - r * ROW_V4_K;",
        "        const int32_t h_abs = q_h_base + r;",
        "        sm120_mqa_u128_t pk = {0u, 0u, 0u, 0u};",
        "        if (h_abs < q_h_end) {",
        "            const int8_t* qp = Q + (static_cast<int64_t>(tok) * H + h_abs) * D + (c16 << 4);",
        "            if (fast_q) {",
        "                const uint4 qv = *reinterpret_cast<const uint4*>(qp);",
        "                pk = {qv.x, qv.y, qv.z, qv.w};",
        "            } else {",
        "                uint32_t wv[4] = {0u, 0u, 0u, 0u};",
        "                #pragma unroll",
        "                for (int j = 0; j < 16; ++j) {",
        "                    wv[j >> 2] |= static_cast<uint32_t>(static_cast<uint8_t>(qp[j])) << ((j & 3) * 8);",
        "                }",
        "                pk = {wv[0], wv[1], wv[2], wv[3]};",
        "            }",
        "        }",
        "        sK[r * ROW_V4_K + (c16 ^ (r & SWZ_MASK))] = pk;",
        "    }",
        "    __syncthreads();",
        "    uint32_t rQ[K32_PER_WARP][4];",
        "    {",
        "        const int32_t ar = lane & 15;",
        "        const int32_t ac_base = w * (K32_PER_WARP * 2) + ((lane >> 4) & 1);",
        "        #pragma unroll",
        "        for (int kk = 0; kk < K32_PER_WARP; ++kk) {",
        "            const int32_t ac16 = ac_base + kk * 2;",
        "            sm120_mqa_ldmatrix_x4(rQ[kk][0], rQ[kk][1], rQ[kk][2], rQ[kk][3], sK + ar * ROW_V4_K + (ac16 ^ (ar & SWZ_MASK)));",
        "        }",
        "    }",
        "    const float sc0 = sQ_sc_log2[gid];",
        "    const float sc1 = sQ_sc_log2[gid + 8];",
        "    __syncthreads();",
        "    float rO[DW_N8][4];",
        "    #pragma unroll",
        "    for (int ni = 0; ni < DW_N8; ++ni) { rO[ni][0] = 0.0f; rO[ni][1] = 0.0f; rO[ni][2] = 0.0f; rO[ni][3] = 0.0f; }",
        "    float m0 = -1.0e30f, m1 = -1.0e30f, l0 = 0.0f, l1 = 0.0f;",
        "    bool has0 = false, has1 = false;",
        "    const int32_t sp_chunk = (topk + split_kv - 1) / split_kv;",
        "    const int32_t t_beg = sp * sp_chunk;",
        "    const int32_t t_end = (t_beg + sp_chunk < topk) ? (t_beg + sp_chunk) : topk;",
        "    const int64_t kv_b_idx = static_cast<int64_t>(b) * N_kv;",
        "    const int64_t idx_off = (idx_has_kv_head ? (static_cast<int64_t>(tok) * H_kv + h_kv) : static_cast<int64_t>(tok)) * topk;",
        "    const bool fast_kv = ((reinterpret_cast<uintptr_t>(KV_fp4) & 15ULL) == 0ULL);",
        "    for (int32_t t0 = t_beg; t0 < t_end; t0 += 32) {",
        "        if (tid < 32) {",
        "            const int32_t t_pos = t0 + tid;",
        "            const int32_t idx = (t_pos < t_end) ? topk_idxs[idx_off + t_pos] : -1;",
        "            const bool valid = (idx >= 0 && idx < N_kv);",
        "            sIdx[tid] = valid ? idx : -1;",
        "            sKV_gs[tid] = valid ? KV_gscale[(kv_b_idx + idx) * H_kv + h_kv] : 0.0f;",
        "            const uint32_t vm = __ballot_sync(0xFFFFFFFFu, valid);",
        "            if (tid == 0) sValidMask[0] = vm;",
        "        }",
        "        __syncthreads();",
        "        const uint32_t valid_mask = sValidMask[0];",
        "        if (valid_mask == 0u) { __syncthreads(); continue; }",
        f"        for (int32_t blk = tid; blk < 32 * K32_TOTAL; blk += {threads}) {{",
        "            const int32_t t = blk / K32_TOTAL;",
        "            const int32_t k32 = blk - t * K32_TOTAL;",
        "            const int32_t idx = sIdx[t];",
        "            uint4 raw_fp4 = {0u, 0u, 0u, 0u};",
        "            uint8_t sf0 = 0u, sf1 = 0u;",
        "            if (idx >= 0) {",
        "                const int64_t kv_row = (kv_b_idx + idx) * H_kv + h_kv;",
        "                const uint8_t* kv_p = KV_fp4 + kv_row * D_HALF + (k32 << 4);",
        "                if (fast_kv) {",
        "                    raw_fp4 = *reinterpret_cast<const uint4*>(kv_p);",
        "                } else {",
        "                    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(kv_p);",
        "                    raw_fp4 = make_uint4(p32[0], p32[1], p32[2], p32[3]);",
        "                }",
        "                const uint8_t* sf_p = KV_sf + kv_row * N_BLK16 + (k32 << 1);",
        "                sf0 = sf_p[0]; sf1 = sf_p[1];",
        "            }",
        "            sKV_sf[t * N_BLK16 + (k32 << 1) + 0] = sf0;",
        "            sKV_sf[t * N_BLK16 + (k32 << 1) + 1] = sf1;",
        "            const int32_t dst_w = k32 / K32_PER_WARP;",
        "            const int32_t loc_k32 = k32 - dst_w * K32_PER_WARP;",
        "            uint4* dst_raw = reinterpret_cast<uint4*>(sWork + dst_w * WORK_PER_WARP);",
        "            dst_raw[t * K32_PER_WARP + loc_k32] = raw_fp4;",
        "            const uint8_t sf_max = (sf0 > sf1) ? sf0 : sf1;",
        "            const float sf_max_f = ue4m3_to_f32_u(sf_max);",
        "            const float blk_sc = sf_max_f * (6.0f / 127.0f);",
        "            const float inv_blk = (sf_max_f > 0.0f) ? (127.0f / (6.0f * sf_max_f)) : 0.0f;",
        "            const float ksc0 = ue4m3_to_f32_u(sf0) * inv_blk;",
        "            const float ksc1 = ue4m3_to_f32_u(sf1) * inv_blk;",
        "            sm120_mqa_u128_t e0 = {",
        "                sm120_mqa_e2m1x4_sc_to_i8x4(raw_fp4.x, ksc0),",
        "                sm120_mqa_e2m1x4_sc_to_i8x4(raw_fp4.x >> 16, ksc0),",
        "                sm120_mqa_e2m1x4_sc_to_i8x4(raw_fp4.y, ksc0),",
        "                sm120_mqa_e2m1x4_sc_to_i8x4(raw_fp4.y >> 16, ksc0),",
        "            };",
        "            sm120_mqa_u128_t e1 = {",
        "                sm120_mqa_e2m1x4_sc_to_i8x4(raw_fp4.z, ksc1),",
        "                sm120_mqa_e2m1x4_sc_to_i8x4(raw_fp4.z >> 16, ksc1),",
        "                sm120_mqa_e2m1x4_sc_to_i8x4(raw_fp4.w, ksc1),",
        "                sm120_mqa_e2m1x4_sc_to_i8x4(raw_fp4.w >> 16, ksc1),",
        "            };",
        "            sK[t * ROW_V4_K + (((k32 << 1) + 0) ^ (t & SWZ_MASK))] = e0;",
        "            sK[t * ROW_V4_K + (((k32 << 1) + 1) ^ (t & SWZ_MASK))] = e1;",
        "            sSFK[t * K32_TOTAL + k32] = blk_sc;",
        "        }",
        "        __syncthreads();",
        "        {",
        "            const uint8_t* raw_b = sWork + w * WORK_PER_WARP;",
        "            sm120_mqa_u128_t* vt_w = sV_T + w * D_W;",
        "            for (int32_t c = lane; c < RAW_ROW_BYTES; c += 32) {",
        "                uint32_t lo_w[4], hi_w[4];",
        "                #pragma unroll",
        "                for (int g4 = 0; g4 < 4; ++g4) {",
        "                    uint32_t p_lo = 0u, p_hi = 0u;",
        "                    #pragma unroll",
        "                    for (int i = 0; i < 8; ++i) {",
        "                        const uint8_t b_val = raw_b[(g4 * 8 + i) * RAW_ROW_BYTES + c];",
        "                        p_lo |= static_cast<uint32_t>(b_val & 0x0Fu) << (i * 4);",
        "                        p_hi |= static_cast<uint32_t>(b_val >> 4) << (i * 4);",
        "                    }",
        "                    lo_w[g4] = p_lo; hi_w[g4] = p_hi;",
        "                }",
        "                vt_w[c * 2 + 0] = {lo_w[0], lo_w[1], lo_w[2], lo_w[3]};",
        "                vt_w[c * 2 + 1] = {hi_w[0], hi_w[1], hi_w[2], hi_w[3]};",
        "            }",
        "        }",
        "        __syncwarp();",
        "        float rS[4][4];",
        "        #pragma unroll",
        "        for (int n = 0; n < 4; ++n) { rS[n][0] = 0.0f; rS[n][1] = 0.0f; rS[n][2] = 0.0f; rS[n][3] = 0.0f; }",
        "        #pragma unroll",
        "        for (int kk = 0; kk < K32_PER_WARP; ++kk) {",
        "            const int32_t k32_abs = w * K32_PER_WARP + kk;",
        "            #pragma unroll",
        "            for (int np = 0; np < 2; ++np) {",
        "                const int32_t br = np * 16 + ((lane & 7) | ((lane & 16) >> 1));",
        "                const int32_t bc16 = (k32_abs << 1) + ((lane >> 3) & 1);",
        "                uint32_t b0, b1, b2, b3;",
        "                sm120_mqa_ldmatrix_x4(b0, b1, b2, b3, sK + br * ROW_V4_K + (bc16 ^ (br & SWZ_MASK)));",
        "                int32_t d0, d1, d2, d3;",
        "                sm120_mqa_mma_s8_m16n8k32_zero(d0, d1, d2, d3, rQ[kk][0], rQ[kk][1], rQ[kk][2], rQ[kk][3], b0, b1);",
        "                const float k0a = sSFK[(np * 16 + tid4 * 2 + 0) * K32_TOTAL + k32_abs];",
        "                const float k0b = sSFK[(np * 16 + tid4 * 2 + 1) * K32_TOTAL + k32_abs];",
        "                rS[np * 2][0] = fmaf(sm120_i22_to_f32_no_i2f(d0), k0a, rS[np * 2][0]);",
        "                rS[np * 2][1] = fmaf(sm120_i22_to_f32_no_i2f(d1), k0b, rS[np * 2][1]);",
        "                rS[np * 2][2] = fmaf(sm120_i22_to_f32_no_i2f(d2), k0a, rS[np * 2][2]);",
        "                rS[np * 2][3] = fmaf(sm120_i22_to_f32_no_i2f(d3), k0b, rS[np * 2][3]);",
        "                sm120_mqa_mma_s8_m16n8k32_zero(d0, d1, d2, d3, rQ[kk][0], rQ[kk][1], rQ[kk][2], rQ[kk][3], b2, b3);",
        "                const float k1a = sSFK[(np * 16 + 8 + tid4 * 2 + 0) * K32_TOTAL + k32_abs];",
        "                const float k1b = sSFK[(np * 16 + 8 + tid4 * 2 + 1) * K32_TOTAL + k32_abs];",
        "                rS[np * 2 + 1][0] = fmaf(sm120_i22_to_f32_no_i2f(d0), k1a, rS[np * 2 + 1][0]);",
        "                rS[np * 2 + 1][1] = fmaf(sm120_i22_to_f32_no_i2f(d1), k1b, rS[np * 2 + 1][1]);",
        "                rS[np * 2 + 1][2] = fmaf(sm120_i22_to_f32_no_i2f(d2), k1a, rS[np * 2 + 1][2]);",
        "                rS[np * 2 + 1][3] = fmaf(sm120_i22_to_f32_no_i2f(d3), k1b, rS[np * 2 + 1][3]);",
        "            }",
        "        }",
        *reduce_s_stmts,
        "        float rm0 = -1.0e30f, rm1 = -1.0e30f;",
        "        #pragma unroll",
        "        for (int n = 0; n < 4; ++n) {",
        "            const int32_t ta = n * 8 + tid4 * 2, tb = ta + 1;",
        "            const bool va = ((valid_mask >> ta) & 1u) != 0u;",
        "            const bool vb = ((valid_mask >> tb) & 1u) != 0u;",
        "            const float ga = sKV_gs[ta], gb = sKV_gs[tb];",
        "            rS[n][0] = va ? (rS[n][0] * sc0 * ga) : -1.0e30f;",
        "            rS[n][1] = vb ? (rS[n][1] * sc0 * gb) : -1.0e30f;",
        "            rS[n][2] = va ? (rS[n][2] * sc1 * ga) : -1.0e30f;",
        "            rS[n][3] = vb ? (rS[n][3] * sc1 * gb) : -1.0e30f;",
        "            rm0 = fmaxf(rm0, fmaxf(rS[n][0], rS[n][1]));",
        "            rm1 = fmaxf(rm1, fmaxf(rS[n][2], rS[n][3]));",
        "        }",
        "        rm0 = sm120_quad_reduce_max(rm0);",
        "        rm1 = sm120_quad_reduce_max(rm1);",
        "        if (!has0) { m0 = rm0; has0 = true; }",
        "        else if (rm0 > m0) {",
        "            const float diff = m0 - rm0;",
        "            const float alpha = (diff < -126.0f) ? 0.0f : sm120_mqa_ex2_approx_ftz(diff);",
        "            l0 *= alpha;",
        "            #pragma unroll",
        "            for (int ni = 0; ni < DW_N8; ++ni) { rO[ni][0] *= alpha; rO[ni][1] *= alpha; }",
        "            m0 = rm0;",
        "        }",
        "        if (!has1) { m1 = rm1; has1 = true; }",
        "        else if (rm1 > m1) {",
        "            const float diff = m1 - rm1;",
        "            const float alpha = (diff < -126.0f) ? 0.0f : sm120_mqa_ex2_approx_ftz(diff);",
        "            l1 *= alpha;",
        "            #pragma unroll",
        "            for (int ni = 0; ni < DW_N8; ++ni) { rO[ni][2] *= alpha; rO[ni][3] *= alpha; }",
        "            m1 = rm1;",
        "        }",
        "        float rP[4][4];",
        "        float rs0 = 0.0f, rs1 = 0.0f;",
        "        #pragma unroll",
        "        for (int n = 0; n < 4; ++n) {",
        "            const int32_t ta = n * 8 + tid4 * 2, tb = ta + 1;",
        "            const bool va = ((valid_mask >> ta) & 1u) != 0u;",
        "            const bool vb = ((valid_mask >> tb) & 1u) != 0u;",
        "            const float ga = sKV_gs[ta], gb = sKV_gs[tb];",
        "            const float d0 = rS[n][0] - m0, d1 = rS[n][1] - m0;",
        "            const float d2 = rS[n][2] - m1, d3 = rS[n][3] - m1;",
        "            const float p0 = (va && d0 >= -126.0f) ? sm120_mqa_ex2_approx_ftz(d0) : 0.0f;",
        "            const float p1 = (vb && d1 >= -126.0f) ? sm120_mqa_ex2_approx_ftz(d1) : 0.0f;",
        "            const float p2 = (va && d2 >= -126.0f) ? sm120_mqa_ex2_approx_ftz(d2) : 0.0f;",
        "            const float p3 = (vb && d3 >= -126.0f) ? sm120_mqa_ex2_approx_ftz(d3) : 0.0f;",
        "            rs0 += p0 + p1; rs1 += p2 + p3;",
        "            rP[n][0] = p0 * ga; rP[n][1] = p1 * gb;",
        "            rP[n][2] = p2 * ga; rP[n][3] = p3 * gb;",
        "        }",
        "        l0 += sm120_quad_reduce_sum(rs0);",
        "        l1 += sm120_quad_reduce_sum(rs1);",
        "        const sm120_mqa_u128_t* vt_w = sV_T + w * D_W;",
        "        #pragma unroll",
        "        for (int g = 0; g < DW_G16; ++g) {",
        "            const int32_t g_abs = w * DW_G16 + g;",
        "            float t0[4][2], t1[4][2];",
        "            float am0 = 0.0f, am1 = 0.0f;",
        "            #pragma unroll",
        "            for (int n = 0; n < 4; ++n) {",
        "                const int32_t ta = n * 8 + tid4 * 2, tb = ta + 1;",
        "                const float vsa = ue4m3_to_f32_u(sKV_sf[ta * N_BLK16 + g_abs]);",
        "                const float vsb = ue4m3_to_f32_u(sKV_sf[tb * N_BLK16 + g_abs]);",
        "                t0[n][0] = rP[n][0] * vsa; t0[n][1] = rP[n][1] * vsb;",
        "                t1[n][0] = rP[n][2] * vsa; t1[n][1] = rP[n][3] * vsb;",
        "                am0 = fmaxf(am0, fmaxf(fabsf(t0[n][0]), fabsf(t0[n][1])));",
        "                am1 = fmaxf(am1, fmaxf(fabsf(t1[n][0]), fabsf(t1[n][1])));",
        "            }",
        "            am0 = sm120_quad_reduce_max(am0);",
        "            am1 = sm120_quad_reduce_max(am1);",
        "            uint32_t sfa0 = 127u, sfa1 = 127u;",
        "            float inv0 = 0.0f, inv1 = 0.0f;",
        "            sm120_mqa_amax_to_e4m3_ue8m0(am0, sfa0, inv0);",
        "            sm120_mqa_amax_to_e4m3_ue8m0(am1, sfa1, inv1);",
        "            const uint32_t lo0 = static_cast<uint32_t>(sm120_pack_e4m3x2(t0[0][0] * inv0, t0[0][1] * inv0)) | (static_cast<uint32_t>(sm120_pack_e4m3x2(t0[1][0] * inv0, t0[1][1] * inv0)) << 16u);",
        "            const uint32_t hi0 = static_cast<uint32_t>(sm120_pack_e4m3x2(t0[2][0] * inv0, t0[2][1] * inv0)) | (static_cast<uint32_t>(sm120_pack_e4m3x2(t0[3][0] * inv0, t0[3][1] * inv0)) << 16u);",
        "            const uint32_t lo1 = static_cast<uint32_t>(sm120_pack_e4m3x2(t1[0][0] * inv1, t1[0][1] * inv1)) | (static_cast<uint32_t>(sm120_pack_e4m3x2(t1[1][0] * inv1, t1[1][1] * inv1)) << 16u);",
        "            const uint32_t hi1 = static_cast<uint32_t>(sm120_pack_e4m3x2(t1[2][0] * inv1, t1[2][1] * inv1)) | (static_cast<uint32_t>(sm120_pack_e4m3x2(t1[3][0] * inv1, t1[3][1] * inv1)) << 16u);",
        "            const uint32_t a0 = ((__shfl_sync(0xFFFFFFFFu, lo0, src_a) >> sh_h) & 0xFFFFu) | (((__shfl_sync(0xFFFFFFFFu, lo0, src_b) >> sh_h) & 0xFFFFu) << 16u);",
        "            const uint32_t a1 = ((__shfl_sync(0xFFFFFFFFu, lo1, src_a) >> sh_h) & 0xFFFFu) | (((__shfl_sync(0xFFFFFFFFu, lo1, src_b) >> sh_h) & 0xFFFFu) << 16u);",
        "            const uint32_t a2 = ((__shfl_sync(0xFFFFFFFFu, hi0, src_a) >> sh_h) & 0xFFFFu) | (((__shfl_sync(0xFFFFFFFFu, hi0, src_b) >> sh_h) & 0xFFFFu) << 16u);",
        "            const uint32_t a3 = ((__shfl_sync(0xFFFFFFFFu, hi1, src_a) >> sh_h) & 0xFFFFu) | (((__shfl_sync(0xFFFFFFFFu, hi1, src_b) >> sh_h) & 0xFFFFu) << 16u);",
        "            const uint32_t sfa = ((tid4 & 1) == 0) ? sfa0 : sfa1;",
        "            #pragma unroll",
        "            for (int sub = 0; sub < 2; ++sub) {",
        "                const int32_t ni = g * 2 + sub;",
        "                const uint16_t* bp = reinterpret_cast<const uint16_t*>(vt_w + ni * 8 + gid);",
        "                const uint32_t b0 = sm120_e2m1x4_packed16_to_mxf8f6f4_b32(bp[tid4]);",
        "                const uint32_t b1 = sm120_e2m1x4_packed16_to_mxf8f6f4_b32(bp[4 + tid4]);",
        "                sm120_mqa_mma_mxf4_e4m3_e2m1_m16n8k32(rO[ni][0], rO[ni][1], rO[ni][2], rO[ni][3], a0, a1, a2, a3, b0, b1, sfa, 127u);",
        "            }",
        "        }",
        "        __syncthreads();",
        "    }",
        "    const int32_t h0 = q_h_base + gid, h1 = q_h_base + gid + 8;",
        "    const int64_t sp_head_base = (static_cast<int64_t>(tok) * split_kv + sp) * H;",
        "    const float inv_l0 = (has0 && l0 > 0.0f) ? (1.0f / l0) : 0.0f;",
        "    const float inv_l1 = (has1 && l1 > 0.0f) ? (1.0f / l1) : 0.0f;",
        "    const float lse0 = (has0 && l0 > 0.0f) ? (m0 + sm120_mqa_lg2_approx_ftz(l0)) : sm120_neg_inf_f32();",
        "    const float lse1 = (has1 && l1 > 0.0f) ? (m1 + sm120_mqa_lg2_approx_ftz(l1)) : sm120_neg_inf_f32();",
        "    const int32_t d_off = w * D_W;",
        "    if (h0 < q_h_end) {",
        "        float* o0_dst = O_partial + (sp_head_base + h0) * D + d_off;",
        "        #pragma unroll",
        "        for (int ni = 0; ni < DW_N8; ++ni) {",
        "            *reinterpret_cast<float2*>(o0_dst + ni * 8 + tid4 * 2) = make_float2(rO[ni][0] * inv_l0, rO[ni][1] * inv_l0);",
        "        }",
        "        if (w == 0 && tid4 == 0) LSE_partial[sp_head_base + h0] = lse0;",
        "    }",
        "    if (h1 < q_h_end) {",
        "        float* o1_dst = O_partial + (sp_head_base + h1) * D + d_off;",
        "        #pragma unroll",
        "        for (int ni = 0; ni < DW_N8; ++ni) {",
        "            *reinterpret_cast<float2*>(o1_dst + ni * 8 + tid4 * 2) = make_float2(rO[ni][2] * inv_l1, rO[ni][3] * inv_l1);",
        "        }",
        "        if (w == 0 && tid4 == 0) LSE_partial[sp_head_base + h1] = lse1;",
        "    }",
    ]
    return _emit_kernel(
        kernel_name=kname, params=params, body_stmts=body, program_kind="sm120_nvfp4_mqa_tc_sparse_attn",
        monoid_kind=MonoidKind.ONLINE_SOFTMAX, epilogue_ops=(), default_block=(threads, 1, 1), smem_bytes=smem_bytes,
        features=(
            "sm120_nvfp4_mqa_tc_sparse_attn", f"head_dim={d_val}", f"tile_bn={bn}", f"warps={n_warps}",
            "mma:imma_s8_s8_qk", "mma:mxf8f6f4_e4m3_e2m1_pv",
            "zero_v_dequant_scale_fold", "q_i8_no_i2f", "split_kv", "gqa_mqa_generic",
            "zero_i2f", "zero_f2i",
        ),
        stage_role=StageRole.TC_FA, output_param_names=("O_partial", "LSE_partial"),
        extra_helpers=(_SM120_SWAR_I8_HELPERS, _SM120_MQA_TC_MMA_HELPERS), bf16=False,
        tile_config=(("head_dim", d_val), ("tile_bn", bn), ("n_warps", n_warps), ("threads", threads), ("q_sc_per_head", q_sc_per_head)),
        ptr_bindings=pbinds,
    )


def emit_sm120_nvfp4_mqa_splitkv_combine_cuda(
    *,
    head_dim: int = 512,
    out_mode: Literal["i8", "bf16"] = "i8",
    rope_is_q14: bool = True,
    max_splits: int = 64,
    kernel_name: str | None = None,
) -> Sm120JitKernelSource:
    """Emit SM 120 ALG_C1_LIFTED online-LSE Split-KV combine + attn_sink + fused Q1.14/F32 inverse RoPE -> INT8 wire (0 I2F/F2I/BF16)."""
    d_val = int(head_dim)
    ms = int(max_splits)
    if d_val <= 0 or (d_val % 16) != 0:
        raise ValueError(f"head_dim must be a positive multiple of 16, got {head_dim}")
    if out_mode not in ("i8", "bf16"):
        raise ValueError(f"Unsupported out_mode={out_mode!r}; expected 'i8' or 'bf16'")
    if ms < 1 or ms > 64:
        raise ValueError(f"max_splits must be in [1, 64], got {max_splits}")

    threads = 256 if d_val >= 256 else 128
    n_warps_cb = threads // _SM120_WARP_SIZE
    vec4 = (d_val % (threads * 4)) == 0
    r_tag = "_rq14" if rope_is_q14 else ""
    kname = _sanitize_ident(kernel_name or f"sm120_nvfp4_mqa_splitkv_combine_d{d_val}_{out_mode}{r_tag}")

    rope_in_params = (
        [
            ("const int16_t* __restrict__ rope_cos_i16", "rope_cos_i16", "ptr"),
            ("const int16_t* __restrict__ rope_sin_i16", "rope_sin_i16", "ptr"),
        ]
        if rope_is_q14
        else [("const float* __restrict__ rope_cos_sin", "rope_cos_sin", "ptr")]
    )
    common_in = [
        ("const float* __restrict__ O_partial", "O_partial", "ptr"),
        ("const float* __restrict__ LSE_partial", "LSE_partial", "ptr"),
        ("const float* __restrict__ attn_sink", "attn_sink", "ptr"),
        *rope_in_params,
    ]
    in_pbinds = tuple((p[1], "in_edge", str(i)) for i, p in enumerate(common_in))
    if out_mode == "i8":
        params = [
            *common_in,
            ("int8_t* __restrict__ O_i8", "O_i8", "ptr"),
            ("float* __restrict__ O_row_scale", "O_row_scale", "ptr"),
            ("float* __restrict__ tmp_f32", "tmp_f32", "ptr"),
            ("uint32_t* __restrict__ tmp_amax_u32", "tmp_amax_u32", "ptr"),
            ("uint32_t* __restrict__ tmp_done", "tmp_done", "ptr"),
            ("int32_t B", "B", "i32"),
            ("int32_t M", "M", "i32"),
            ("int32_t H", "H", "i32"),
            ("int32_t split_kv", "split_kv", "i32"),
            ("int32_t rope_dim", "rope_dim", "i32"),
            ("uint32_t prng_seed", "prng_seed", "u32"),
        ]
        out_pnames = ("O_i8", "O_row_scale")
        pbinds = (*in_pbinds, ("O_i8", "out_edge", "0"), ("O_row_scale", "out_edge", "1"))
    else:
        params = [
            *common_in,
            ("uint16_t* __restrict__ O_bf16", "O_bf16", "ptr"),
            ("int32_t B", "B", "i32"),
            ("int32_t M", "M", "i32"),
            ("int32_t H", "H", "i32"),
            ("int32_t split_kv", "split_kv", "i32"),
            ("int32_t rope_dim", "rope_dim", "i32"),
        ]
        out_pnames = ("O_bf16",)
        pbinds = (*in_pbinds, ("O_bf16", "out_edge", "0"))

    if vec4:
        n_v4 = d_val // (threads * 4)
        acc_count = n_v4 * 4
        combine_loop = [
            f"    float o_reg[{acc_count}];",
            "    #pragma unroll",
            f"    for (int i = 0; i < {acc_count}; ++i) o_reg[i] = 0.0f;",
            "    const int64_t tok_sp_base = static_cast<int64_t>(tok) * split_kv;",
            "    for (int32_t s = 0; s < split_kv; ++s) {",
            "        const float ws = sm_w[s];",
            "        if (ws == 0.0f) continue;",
            "        const float4* src_v4 = reinterpret_cast<const float4*>(O_partial + ((tok_sp_base + s) * H + h) * D);",
            "        #pragma unroll",
            f"        for (int v = 0; v < {n_v4}; ++v) {{",
            f"            const float4 pv = src_v4[v * {threads} + tid];",
            "            o_reg[v * 4 + 0] = fmaf(ws, pv.x, o_reg[v * 4 + 0]);",
            "            o_reg[v * 4 + 1] = fmaf(ws, pv.y, o_reg[v * 4 + 1]);",
            "            o_reg[v * 4 + 2] = fmaf(ws, pv.z, o_reg[v * 4 + 2]);",
            "            o_reg[v * 4 + 3] = fmaf(ws, pv.w, o_reg[v * 4 + 3]);",
            "        }",
            "    }",
        ]
        if rope_is_q14:
            inv_rope = [
                "    const int32_t rope_start = D - rope_dim;",
                "    const int32_t r_pairs = rope_dim >> 1;",
                "    const bool has_rope = (rope_cos_i16 != nullptr && rope_sin_i16 != nullptr && rope_dim > 0);",
                "    const int16_t* cos_row = has_rope ? (rope_cos_i16 + static_cast<int64_t>(m) * r_pairs) : nullptr;",
                "    const int16_t* sin_row = has_rope ? (rope_sin_i16 + static_cast<int64_t>(m) * r_pairs) : nullptr;",
                "    if (has_rope) {",
                "        #pragma unroll",
                f"        for (int v = 0; v < {n_v4}; ++v) {{",
                f"            const int32_t d0 = (v * {threads} + tid) * 4;",
                "            if (d0 >= rope_start) {",
                "                const int32_t p0 = (d0 - rope_start) >> 1;",
                "                const float c0 = sm120_swar_q14_to_f32(cos_row[p0]), s0 = sm120_swar_q14_to_f32(sin_row[p0]);",
                "                const float r0 = o_reg[v * 4 + 0], i0 = o_reg[v * 4 + 1];",
                "                o_reg[v * 4 + 0] = fmaf(r0, c0, i0 * s0);",
                "                o_reg[v * 4 + 1] = fmaf(i0, c0, -r0 * s0);",
                "            }",
                "            if (d0 + 2 >= rope_start) {",
                "                const int32_t p1 = ((d0 + 2) - rope_start) >> 1;",
                "                const float c1 = sm120_swar_q14_to_f32(cos_row[p1]), s1 = sm120_swar_q14_to_f32(sin_row[p1]);",
                "                const float r1 = o_reg[v * 4 + 2], i1 = o_reg[v * 4 + 3];",
                "                o_reg[v * 4 + 2] = fmaf(r1, c1, i1 * s1);",
                "                o_reg[v * 4 + 3] = fmaf(i1, c1, -r1 * s1);",
                "            }",
                "        }",
                "    }",
            ]
        else:
            inv_rope = [
                "    const int32_t rope_start = D - rope_dim;",
                "    const float* cs_row = (rope_cos_sin != nullptr && rope_dim > 0) ? (rope_cos_sin + static_cast<int64_t>(m) * rope_dim) : nullptr;",
                "    if (cs_row != nullptr) {",
                "        #pragma unroll",
                f"        for (int v = 0; v < {n_v4}; ++v) {{",
                f"            const int32_t d0 = (v * {threads} + tid) * 4;",
                "            if (d0 >= rope_start) {",
                "                const int32_t ro = d0 - rope_start;",
                "                const float c0 = cs_row[ro + 0], s0 = cs_row[ro + 1];",
                "                const float r0 = o_reg[v * 4 + 0], i0 = o_reg[v * 4 + 1];",
                "                o_reg[v * 4 + 0] = fmaf(r0, c0, i0 * s0);",
                "                o_reg[v * 4 + 1] = fmaf(i0, c0, -r0 * s0);",
                "            }",
                "            if (d0 + 2 >= rope_start) {",
                "                const int32_t ro = (d0 + 2) - rope_start;",
                "                const float c1 = cs_row[ro + 0], s1 = cs_row[ro + 1];",
                "                const float r1 = o_reg[v * 4 + 2], i1 = o_reg[v * 4 + 3];",
                "                o_reg[v * 4 + 2] = fmaf(r1, c1, i1 * s1);",
                "                o_reg[v * 4 + 3] = fmaf(i1, c1, -r1 * s1);",
                "            }",
                "        }",
                "    }",
            ]
        write_out = (
            [
                "    float loc_amax = 0.0f;",
                "    float4* dst_v4 = reinterpret_cast<float4*>(tmp_f32 + q_off);",
                "    #pragma unroll",
                f"    for (int v = 0; v < {n_v4}; ++v) {{",
                f"        dst_v4[v * {threads} + tid] = make_float4(o_reg[v * 4 + 0], o_reg[v * 4 + 1], o_reg[v * 4 + 2], o_reg[v * 4 + 3]);",
                "        loc_amax = fmaxf(loc_amax, fmaxf(fmaxf(fabsf(o_reg[v * 4 + 0]), fabsf(o_reg[v * 4 + 1])), fmaxf(fabsf(o_reg[v * 4 + 2]), fabsf(o_reg[v * 4 + 3]))));",
                "    }",
            ]
            if out_mode == "i8"
            else [
                "    uint2* o_v4 = reinterpret_cast<uint2*>(O_bf16 + q_off);",
                "    #pragma unroll",
                f"    for (int v = 0; v < {n_v4}; ++v) {{",
                "        const uint32_t b0 = static_cast<uint32_t>(f32_to_bf16_rn(o_reg[v * 4 + 0]));",
                "        const uint32_t b1 = static_cast<uint32_t>(f32_to_bf16_rn(o_reg[v * 4 + 1]));",
                "        const uint32_t b2 = static_cast<uint32_t>(f32_to_bf16_rn(o_reg[v * 4 + 2]));",
                "        const uint32_t b3 = static_cast<uint32_t>(f32_to_bf16_rn(o_reg[v * 4 + 3]));",
                f"        o_v4[v * {threads} + tid] = make_uint2(b0 | (b1 << 16), b2 | (b3 << 16));",
                "    }",
            ]
        )
    else:
        n_pairs = d_val // 2
        ppt = (n_pairs + threads - 1) // threads
        acc_count = ppt * 2
        combine_loop = [
            f"    float o_reg[{acc_count}];",
            "    #pragma unroll",
            f"    for (int i = 0; i < {acc_count}; ++i) o_reg[i] = 0.0f;",
            "    const int64_t tok_sp_base = static_cast<int64_t>(tok) * split_kv;",
            "    for (int32_t s = 0; s < split_kv; ++s) {",
            "        const float ws = sm_w[s];",
            "        if (ws == 0.0f) continue;",
            "        const float* src_row = O_partial + ((tok_sp_base + s) * H + h) * D;",
            "        #pragma unroll",
            f"        for (int e = 0; e < {ppt}; ++e) {{",
            f"            const int32_t d0 = (tid + e * {threads}) * 2;",
            "            if (d0 < D) {",
            "                const float2 pv = *reinterpret_cast<const float2*>(src_row + d0);",
            "                o_reg[e * 2 + 0] = fmaf(ws, pv.x, o_reg[e * 2 + 0]);",
            "                o_reg[e * 2 + 1] = fmaf(ws, pv.y, o_reg[e * 2 + 1]);",
            "            }",
            "        }",
            "    }",
        ]
        if rope_is_q14:
            inv_rope = [
                "    const int32_t rope_start = D - rope_dim;",
                "    const int32_t r_pairs = rope_dim >> 1;",
                "    const bool has_rope = (rope_cos_i16 != nullptr && rope_sin_i16 != nullptr && rope_dim > 0);",
                "    const int16_t* cos_row = has_rope ? (rope_cos_i16 + static_cast<int64_t>(m) * r_pairs) : nullptr;",
                "    const int16_t* sin_row = has_rope ? (rope_sin_i16 + static_cast<int64_t>(m) * r_pairs) : nullptr;",
                "    if (has_rope) {",
                "        #pragma unroll",
                f"        for (int e = 0; e < {ppt}; ++e) {{",
                f"            const int32_t d0 = (tid + e * {threads}) * 2;",
                "            if (d0 < D && d0 >= rope_start) {",
                "                const int32_t p0 = (d0 - rope_start) >> 1;",
                "                const float c0 = sm120_swar_q14_to_f32(cos_row[p0]), s0 = sm120_swar_q14_to_f32(sin_row[p0]);",
                "                const float r0 = o_reg[e * 2 + 0], i0 = o_reg[e * 2 + 1];",
                "                o_reg[e * 2 + 0] = fmaf(r0, c0, i0 * s0);",
                "                o_reg[e * 2 + 1] = fmaf(i0, c0, -r0 * s0);",
                "            }",
                "        }",
                "    }",
            ]
        else:
            inv_rope = [
                "    const int32_t rope_start = D - rope_dim;",
                "    const float* cs_row = (rope_cos_sin != nullptr && rope_dim > 0) ? (rope_cos_sin + static_cast<int64_t>(m) * rope_dim) : nullptr;",
                "    if (cs_row != nullptr) {",
                "        #pragma unroll",
                f"        for (int e = 0; e < {ppt}; ++e) {{",
                f"            const int32_t d0 = (tid + e * {threads}) * 2;",
                "            if (d0 < D && d0 >= rope_start) {",
                "                const int32_t ro = d0 - rope_start;",
                "                const float c0 = cs_row[ro + 0], s0 = cs_row[ro + 1];",
                "                const float r0 = o_reg[e * 2 + 0], i0 = o_reg[e * 2 + 1];",
                "                o_reg[e * 2 + 0] = fmaf(r0, c0, i0 * s0);",
                "                o_reg[e * 2 + 1] = fmaf(i0, c0, -r0 * s0);",
                "            }",
                "        }",
                "    }",
            ]
        write_out = (
            [
                "    float loc_amax = 0.0f;",
                "    float* dst_f32 = tmp_f32 + q_off;",
                "    #pragma unroll",
                f"    for (int e = 0; e < {ppt}; ++e) {{",
                f"        const int32_t d0 = (tid + e * {threads}) * 2;",
                "        if (d0 < D) {",
                "            *reinterpret_cast<float2*>(dst_f32 + d0) = make_float2(o_reg[e * 2 + 0], o_reg[e * 2 + 1]);",
                "            loc_amax = fmaxf(loc_amax, fmaxf(fabsf(o_reg[e * 2 + 0]), fabsf(o_reg[e * 2 + 1])));",
                "        }",
                "    }",
            ]
            if out_mode == "i8"
            else [
                "    #pragma unroll",
                f"    for (int e = 0; e < {ppt}; ++e) {{",
                f"        const int32_t d0 = (tid + e * {threads}) * 2;",
                "        if (d0 < D) {",
                "            O_bf16[q_off + d0 + 0] = f32_to_bf16_rn(o_reg[e * 2 + 0]);",
                "            O_bf16[q_off + d0 + 1] = f32_to_bf16_rn(o_reg[e * 2 + 1]);",
                "        }",
                "    }",
            ]
        )

    i8_epilogue = (
        [
            f"    const float head_amax = sm120_block_reduce_max<{threads}>(loc_amax, sm_red);",
            "    if (tid == 0) atomicMax(&tmp_amax_u32[tok], __float_as_uint(head_amax));",
            "    __threadfence();",
            "    __syncthreads();",
            "    if (tid == 0) sm_is_last = (atomicAdd(&tmp_done[tok], 1u) == static_cast<uint32_t>(H - 1)) ? 1 : 0;",
            "    __syncthreads();",
            "    if (sm_is_last != 0) {",
            "        const float row_amax = __uint_as_float(sm120_swar_ldcg_u32(&tmp_amax_u32[tok]));",
            "        __syncthreads();",
            "        if (tid == 0) {",
            "            tmp_amax_u32[tok] = 0u;",
            "            tmp_done[tok] = 0u;",
            "            O_row_scale[tok] = (row_amax > 1e-12f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;",
            "        }",
            "        const float inv_sc = (row_amax > 1e-12f) ? (127.0f / row_amax) : 0.0f;",
            "        const int32_t row_elems = H * D;",
            "        const int64_t tok_off = static_cast<int64_t>(tok) * row_elems;",
            "        const uint32_t row_seed = sm120_swar_hash32(prng_seed ^ (static_cast<uint32_t>(tok) * 0x9E3779B9u));",
            "        if (prng_seed == 0u) {",
            f"            for (int32_t c4 = tid * 4; c4 < row_elems; c4 += {threads * 4}) {{",
            "                const float4 vf = sm120_mqa_ldcg_f32x4(tmp_f32 + tok_off + c4);",
            "                const uint32_t q0 = static_cast<uint8_t>(sm120_swar_f32_rn_to_i8_no_f2i(vf.x * inv_sc));",
            "                const uint32_t q1 = static_cast<uint8_t>(sm120_swar_f32_rn_to_i8_no_f2i(vf.y * inv_sc));",
            "                const uint32_t q2 = static_cast<uint8_t>(sm120_swar_f32_rn_to_i8_no_f2i(vf.z * inv_sc));",
            "                const uint32_t q3 = static_cast<uint8_t>(sm120_swar_f32_rn_to_i8_no_f2i(vf.w * inv_sc));",
            "                *reinterpret_cast<uint32_t*>(O_i8 + tok_off + c4) = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);",
            "            }",
            "        } else {",
            f"            for (int32_t c4 = tid * 4; c4 < row_elems; c4 += {threads * 4}) {{",
            "                const float4 vf = sm120_mqa_ldcg_f32x4(tmp_f32 + tok_off + c4);",
            "                const uint32_t h0 = sm120_swar_hash32(row_seed ^ (static_cast<uint32_t>(c4 >> 2) * 0x85EBCA6Bu));",
            "                const uint32_t h1 = sm120_swar_hash32(h0 ^ 0xA5A5A5A5u);",
            "                const uint32_t q0 = static_cast<uint8_t>(sm120_f32_sr_to_i8_no_f2i(vf.x * inv_sc, h0));",
            "                const uint32_t q1 = static_cast<uint8_t>(sm120_f32_sr_to_i8_no_f2i(vf.y * inv_sc, h0 * 0x85EBCA6Bu));",
            "                const uint32_t q2 = static_cast<uint8_t>(sm120_f32_sr_to_i8_no_f2i(vf.z * inv_sc, h1));",
            "                const uint32_t q3 = static_cast<uint8_t>(sm120_f32_sr_to_i8_no_f2i(vf.w * inv_sc, h1 * 0xC2B2AE35u));",
            "                *reinterpret_cast<uint32_t*>(O_i8 + tok_off + c4) = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);",
            "            }",
            "        }",
            "    }",
        ]
        if out_mode == "i8"
        else []
    )

    body = [
        f"    constexpr int32_t D = {d_val}, MAX_SPLITS = {ms};",
        "    constexpr float LOG2E = 1.44269504088896340736f;",
        f"    __shared__ float sm_red[{n_warps_cb}];",
        "    __shared__ float sm_w[MAX_SPLITS];",
        *(["    __shared__ int32_t sm_is_last;"] if out_mode == "i8" else []),
        "    const int32_t h = static_cast<int32_t>(blockIdx.x), m = static_cast<int32_t>(blockIdx.y), b = static_cast<int32_t>(blockIdx.z);",
        "    if (h >= H || m >= M || b >= B) return;",
        "    const int32_t tid = static_cast<int32_t>(threadIdx.x);",
        "    const int32_t tok = b * M + m;",
        "    const int64_t q_off = (static_cast<int64_t>(tok) * H + h) * D;",
        "    if (tid < 32) {",
        "        const int32_t lane = tid;",
        "        const int64_t lse_base = static_cast<int64_t>(tok) * split_kv;",
        "        const float l0 = (lane < split_kv) ? LSE_partial[(lse_base + lane) * H + h] : sm120_neg_inf_f32();",
        "        const float l1 = (lane + 32 < split_kv && lane + 32 < MAX_SPLITS) ? LSE_partial[(lse_base + lane + 32) * H + h] : sm120_neg_inf_f32();",
        "        const bool v0 = sm120_is_finite_f32(l0), v1 = sm120_is_finite_f32(l1);",
        "        const uint32_t any_mask = __ballot_sync(0xFFFFFFFFu, v0 || v1);",
        "        if (any_mask != 0u) {",
        "            const float snk = (attn_sink != nullptr) ? (attn_sink[h] * LOG2E) : -1.0e30f;",
        "            const float ml = fmaxf(v0 ? l0 : -1.0e30f, v1 ? l1 : -1.0e30f);",
        "            const float m_all = fmaxf(warp_reduce_max(ml), snk);",
        "            const float w0 = (v0 && (l0 - m_all) >= -126.0f) ? sm120_mqa_ex2_approx_ftz(l0 - m_all) : 0.0f;",
        "            const float w1 = (v1 && (l1 - m_all) >= -126.0f) ? sm120_mqa_ex2_approx_ftz(l1 - m_all) : 0.0f;",
        "            const float w_snk = (attn_sink != nullptr && (snk - m_all) >= -126.0f) ? sm120_mqa_ex2_approx_ftz(snk - m_all) : 0.0f;",
        "            const float denom = w_snk + warp_reduce_sum(w0 + w1);",
        "            const float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;",
        "            if (lane < split_kv && lane < MAX_SPLITS) sm_w[lane] = w0 * inv_d;",
        "            if (lane + 32 < split_kv && lane + 32 < MAX_SPLITS) sm_w[lane + 32] = w1 * inv_d;",
        "        } else {",
        "            if (lane < split_kv && lane < MAX_SPLITS) sm_w[lane] = 0.0f;",
        "            if (lane + 32 < split_kv && lane + 32 < MAX_SPLITS) sm_w[lane + 32] = 0.0f;",
        "        }",
        "    }",
        "    __syncthreads();",
        *combine_loop,
        *inv_rope,
        *write_out,
        *i8_epilogue,
    ]
    return _emit_kernel(
        kernel_name=kname, params=params, body_stmts=body, program_kind="sm120_nvfp4_mqa_splitkv_combine",
        monoid_kind=MonoidKind.ONLINE_SOFTMAX, epilogue_ops=(), default_block=(threads, 1, 1), smem_bytes=0,
        features=(
            "sm120_nvfp4_mqa_splitkv_combine", f"head_dim={d_val}", f"out_{out_mode}",
            "alg_c1_lifted_online_lse", "q14_rope" if rope_is_q14 else "f32_rope",
            "fused_inv_rope", "zero_i2f", "zero_f2i",
        ),
        stage_role=StageRole.MONOID_FOLD, output_param_names=out_pnames,
        extra_helpers=(_SM120_SWAR_I8_HELPERS, _SM120_MQA_TC_MMA_HELPERS), bf16=(out_mode == "bf16"),
        tile_config=(("head_dim", d_val), ("threads", threads), ("out_mode", out_mode), ("rope_is_q14", rope_is_q14), ("max_splits", ms)),
        ptr_bindings=pbinds,
    )


def emit_sm120_quant_blk64_i8_cuda(
    *,
    in_dtype: Literal["bf16", "f32"] = "bf16",
    kernel_name: str | None = None,
) -> Sm120JitKernelSource:
    """Emit SM 120 block-64 INT8 + UE8M0 packer for embeddings / residual stream initialization (0 I2F/F2I/BF16 out)."""
    if in_dtype not in ("bf16", "f32"):
        raise ValueError(f"Unsupported in_dtype={in_dtype!r}; expected 'bf16' or 'f32'")
    in_bf16 = in_dtype == "bf16"
    threads = 128
    kname = _sanitize_ident(kernel_name or f"sm120_quant_blk64_i8_{in_dtype}")
    in_cty = "uint16_t" if in_bf16 else "float"
    load_v0 = "bf16_to_f32(X[base + c0])" if in_bf16 else "X[base + c0]"
    load_v1 = "bf16_to_f32(X[base + c1])" if in_bf16 else "X[base + c1]"
    params = [
        (f"const {in_cty}* __restrict__ X", "X", "ptr"),
        ("int8_t* __restrict__ out_q", "out_q", "ptr"),
        ("uint8_t* __restrict__ out_s", "out_s", "ptr"),
        ("int32_t rows", "rows", "i32"),
        ("int32_t dim", "dim", "i32"),
        ("uint32_t prng_seed", "prng_seed", "u32"),
    ]
    body = [
        "    const int32_t tid = static_cast<int32_t>(threadIdx.x), warp = tid >> 5, lane = tid & 31;",
        "    const int32_t n_blk64 = dim >> 6;",
        "    const int64_t gblk = static_cast<int64_t>(blockIdx.x) * 4 + warp;",
        "    const int64_t total_blks = static_cast<int64_t>(rows) * n_blk64;",
        "    if (gblk >= total_blks || n_blk64 <= 0) return;",
        "    const int64_t base = gblk << 6;",
        "    const int32_t c0 = lane << 1, c1 = c0 + 1;",
        f"    const float v0 = {load_v0};",
        f"    const float v1 = {load_v1};",
        "    const float amax = warp_reduce_max(fmaxf(fabsf(v0), fabsf(v1)));",
        "    uint8_t exp_u8 = 0u; float inv_s = 0.0f;",
        "    sm120_swar_amax_to_ue8m0_inv(amax, exp_u8, inv_s);",
        "    const uint32_t h0 = sm120_swar_hash32(prng_seed ^ (static_cast<uint32_t>(gblk) * 0x9E3779B9u) ^ (static_cast<uint32_t>(lane) * 0x85EBCA6Bu));",
        "    const uint32_t h1 = sm120_swar_hash32(h0 ^ 0xA5A5A5A5u);",
        "    out_q[base + c0] = sm120_swar_f32_to_i8_opt_sr(v0 * inv_s, prng_seed, h0);",
        "    out_q[base + c1] = sm120_swar_f32_to_i8_opt_sr(v1 * inv_s, prng_seed, h1);",
        "    if (lane == 0) out_s[gblk] = exp_u8;",
    ]
    return _emit_kernel(
        kernel_name=kname, params=params, body_stmts=body, program_kind="sm120_quant_blk64_i8",
        monoid_kind=MonoidKind.OVERWRITE, epilogue_ops=(), default_block=(threads, 1, 1), smem_bytes=0,
        features=("sm120_quant_blk64_i8", f"in_{in_dtype}", "ue8m0", "zero_i2f", "zero_f2i"),
        stage_role=StageRole.REPR_CONVERT, output_param_names=("out_q", "out_s"),
        extra_helpers=(_SM120_SWAR_I8_HELPERS,), bf16=False,
        tile_config=(("threads", threads), ("in_dtype", in_dtype)),
        ptr_bindings=(("X", "in_edge", "0"), ("out_q", "out_edge", "0"), ("out_s", "out_edge", "1")),
    )


def emit_sm120_hc_mix_pre_norm_cuda(
    *,
    dim: int = 5120,
    hc_mult: int = 4,
    sinkhorn_iters: int = 20,
    norm_eps: float = 1e-20,
    hc_eps: float = 1e-6,
    weight_mode: Literal["bf16", "i8"] = "bf16",
    out_mode: Literal["i8", "blk64_i8"] = "i8",
    kernel_name: str | None = None,
) -> Sm120JitKernelSource:
    """Emit fused SM 120 block-64 INT8 hc_mixes + Sinkhorn + hc_pre + RMSNorm -> INT8 / blk64_i8 wire kernel (0 I2F/F2I/BF16)."""
    d_val = int(dim)
    hc = int(hc_mult)
    iters = int(sinkhorn_iters)
    if d_val <= 0 or (d_val % 64) != 0:
        raise ValueError(f"dim must be a positive multiple of 64, got {dim}")
    if hc < 1 or hc > 8:
        raise ValueError(f"hc_mult must be in [1, 8], got {hc_mult}")
    if iters < 1:
        raise ValueError(f"sinkhorn_iters must be >= 1, got {sinkhorn_iters}")
    if float(norm_eps) < 0.0 or float(hc_eps) < 0.0:
        raise ValueError(f"norm_eps and hc_eps must be >= 0, got {norm_eps}, {hc_eps}")
    if weight_mode not in ("bf16", "i8"):
        raise ValueError(f"Unsupported weight_mode={weight_mode!r}; expected 'bf16' or 'i8'")
    if out_mode not in ("i8", "blk64_i8"):
        raise ValueError(f"Unsupported out_mode={out_mode!r}; expected 'i8' or 'blk64_i8'")

    mix_hc = (2 + hc) * hc
    threads = 256
    n_warps = threads // 32
    n_blk64 = d_val // 64
    n_d_quads = d_val // 4
    n_iters_b = (n_d_quads + threads - 1) // threads
    cache_in_regs = n_iters_b <= 8
    out_tag = "_blk64" if out_mode == "blk64_i8" else ""
    kname = _sanitize_ident(kernel_name or f"sm120_hc_mix_pre_norm_d{d_val}_hc{hc}_it{iters}_{weight_mode}{out_tag}")

    if weight_mode == "bf16":
        w_params: list[tuple[str, str, str]] = [("const uint16_t* __restrict__ norm_w", "norm_w", "ptr")]
        w_load_l = "((norm_w != nullptr) ? bf16_to_f32(norm_w[c4 + l]) : 1.0f)"
        w_load0 = "((norm_w != nullptr) ? bf16_to_f32(norm_w[c0]) : 1.0f)"
        w_load1 = "((norm_w != nullptr) ? bf16_to_f32(norm_w[c1]) : 1.0f)"
    else:
        w_params = [
            ("const int8_t* __restrict__ norm_w", "norm_w", "ptr"),
            ("float norm_w_sc", "norm_w_sc", "f32"),
        ]
        w_load_l = "((norm_w != nullptr) ? (sm120_i22_to_f32_no_i2f(static_cast<int32_t>(norm_w[c4 + l])) * norm_w_sc) : 1.0f)"
        w_load0 = "((norm_w != nullptr) ? (sm120_i22_to_f32_no_i2f(static_cast<int32_t>(norm_w[c0])) * norm_w_sc) : 1.0f)"
        w_load1 = "((norm_w != nullptr) ? (sm120_i22_to_f32_no_i2f(static_cast<int32_t>(norm_w[c1])) * norm_w_sc) : 1.0f)"

    x_sc_param = (
        ("uint8_t* __restrict__ x_sc", "x_sc", "ptr")
        if out_mode == "blk64_i8"
        else ("float* __restrict__ x_sc", "x_sc", "ptr")
    )
    params: list[tuple[str, str, str]] = [
        ("const int8_t* __restrict__ h_q", "h_q", "ptr"),
        ("const uint8_t* __restrict__ h_s", "h_s", "ptr"),
        ("const int8_t* __restrict__ hc_fn_q", "hc_fn_q", "ptr"),
        ("const float* __restrict__ hc_fn_sc", "hc_fn_sc", "ptr"),
        ("const float* __restrict__ hc_scale", "hc_scale", "ptr"),
        ("const float* __restrict__ hc_base", "hc_base", "ptr"),
        ("const float* __restrict__ pre_in", "pre_in", "ptr"),
        *w_params,
        ("int8_t* __restrict__ x_i8", "x_i8", "ptr"),
        x_sc_param,
        ("float* __restrict__ pre_out", "pre_out", "ptr"),
        ("float* __restrict__ post_out", "post_out", "ptr"),
        ("float* __restrict__ comb_out", "comb_out", "ptr"),
        ("int32_t rows", "rows", "i32"),
        ("uint32_t prng_seed", "prng_seed", "u32"),
    ]

    if out_mode == "blk64_i8":
        n_blk_iters = (n_blk64 + n_warps - 1) // n_warps
        cache_blk = n_blk_iters <= 12
        if cache_blk:
            stage_b = [
                f"    constexpr int32_t N_BLK_ITERS = {n_blk_iters};",
                "    const int32_t warp_b = tid >> 5, lane_b = tid & 31;",
                "    float xb0[N_BLK_ITERS], xb1[N_BLK_ITERS];",
                "    float loc_x_ss = 0.0f;",
                "    #pragma unroll",
                "    for (int it = 0; it < N_BLK_ITERS; ++it) {",
                f"        const int32_t blk = warp_b + it * {n_warps};",
                "        if (blk < N_BLK64) {",
                "            const int32_t c0 = (blk << 6) + (lane_b << 1), c1 = c0 + 1;",
                "            float x0 = 0.0f, x1 = 0.0f;",
                "            #pragma unroll",
                "            for (int j = 0; j < HC; ++j) {",
                "                const float pj_s = sm_pre[j] * sm120_swar_ue8m0_to_f32(h_s[row_s_off + static_cast<int64_t>(j) * N_BLK64 + blk]);",
                "                const int64_t hj_off = row_h_off + static_cast<int64_t>(j) * DIM;",
                "                x0 = fmaf(pj_s, sm120_i22_to_f32_no_i2f(static_cast<int32_t>(h_q[hj_off + c0])), x0);",
                "                x1 = fmaf(pj_s, sm120_i22_to_f32_no_i2f(static_cast<int32_t>(h_q[hj_off + c1])), x1);",
                "            }",
                "            xb0[it] = x0; xb1[it] = x1;",
                "            loc_x_ss = fmaf(x0, x0, fmaf(x1, x1, loc_x_ss));",
                "        } else {",
                "            xb0[it] = 0.0f; xb1[it] = 0.0f;",
                "        }",
                "    }",
                f"    const float tot_x_ss = sm120_block_reduce_sum<{threads}>(loc_x_ss, sm_red);",
                "    const float rstd_x = sm120_swar_rsqrtf_no_cvt(fmaf(tot_x_ss, INV_D, NORM_EPS));",
                "    const uint32_t row_seed = sm120_swar_hash32(prng_seed ^ (static_cast<uint32_t>(row) * 0x9E3779B9u));",
                "    #pragma unroll",
                "    for (int it = 0; it < N_BLK_ITERS; ++it) {",
                f"        const int32_t blk = warp_b + it * {n_warps};",
                "        if (blk < N_BLK64) {",
                "            const int32_t c0 = (blk << 6) + (lane_b << 1), c1 = c0 + 1;",
                f"            const float y0 = xb0[it] * rstd_x * {w_load0};",
                f"            const float y1 = xb1[it] * rstd_x * {w_load1};",
                "            const float amax = warp_reduce_max(fmaxf(fabsf(y0), fabsf(y1)));",
                "            uint8_t exp_u8 = 0u; float inv_s = 0.0f;",
                "            sm120_swar_amax_to_ue8m0_inv(amax, exp_u8, inv_s);",
                "            const uint32_t h0 = sm120_swar_hash32(row_seed ^ (static_cast<uint32_t>(c0) * 0x85EBCA6Bu));",
                "            const uint32_t h1 = sm120_swar_hash32(h0 ^ 0xA5A5A5A5u);",
                "            x_i8[static_cast<int64_t>(row) * DIM + c0] = sm120_swar_f32_to_i8_opt_sr(y0 * inv_s, prng_seed, h0);",
                "            x_i8[static_cast<int64_t>(row) * DIM + c1] = sm120_swar_f32_to_i8_opt_sr(y1 * inv_s, prng_seed, h1);",
                "            if (lane_b == 0) x_sc[static_cast<int64_t>(row) * N_BLK64 + blk] = exp_u8;",
                "        }",
                "    }",
            ]
        else:
            stage_b = [
                "    const int32_t warp_b = tid >> 5, lane_b = tid & 31;",
                "    float loc_x_ss = 0.0f;",
                f"    for (int32_t blk = warp_b; blk < N_BLK64; blk += {n_warps}) {{",
                "        const int32_t c0 = (blk << 6) + (lane_b << 1), c1 = c0 + 1;",
                "        float x0 = 0.0f, x1 = 0.0f;",
                "        #pragma unroll",
                "        for (int j = 0; j < HC; ++j) {",
                "            const float pj_s = sm_pre[j] * sm120_swar_ue8m0_to_f32(h_s[row_s_off + static_cast<int64_t>(j) * N_BLK64 + blk]);",
                "            const int64_t hj_off = row_h_off + static_cast<int64_t>(j) * DIM;",
                "            x0 = fmaf(pj_s, sm120_i22_to_f32_no_i2f(static_cast<int32_t>(h_q[hj_off + c0])), x0);",
                "            x1 = fmaf(pj_s, sm120_i22_to_f32_no_i2f(static_cast<int32_t>(h_q[hj_off + c1])), x1);",
                "        }",
                "        loc_x_ss = fmaf(x0, x0, fmaf(x1, x1, loc_x_ss));",
                "    }",
                f"    const float tot_x_ss = sm120_block_reduce_sum<{threads}>(loc_x_ss, sm_red);",
                "    const float rstd_x = sm120_swar_rsqrtf_no_cvt(fmaf(tot_x_ss, INV_D, NORM_EPS));",
                "    const uint32_t row_seed = sm120_swar_hash32(prng_seed ^ (static_cast<uint32_t>(row) * 0x9E3779B9u));",
                f"    for (int32_t blk = warp_b; blk < N_BLK64; blk += {n_warps}) {{",
                "        const int32_t c0 = (blk << 6) + (lane_b << 1), c1 = c0 + 1;",
                "        float x0 = 0.0f, x1 = 0.0f;",
                "        #pragma unroll",
                "        for (int j = 0; j < HC; ++j) {",
                "            const float pj_s = sm_pre[j] * sm120_swar_ue8m0_to_f32(h_s[row_s_off + static_cast<int64_t>(j) * N_BLK64 + blk]);",
                "            const int64_t hj_off = row_h_off + static_cast<int64_t>(j) * DIM;",
                "            x0 = fmaf(pj_s, sm120_i22_to_f32_no_i2f(static_cast<int32_t>(h_q[hj_off + c0])), x0);",
                "            x1 = fmaf(pj_s, sm120_i22_to_f32_no_i2f(static_cast<int32_t>(h_q[hj_off + c1])), x1);",
                "        }",
                f"        const float y0 = x0 * rstd_x * {w_load0};",
                f"        const float y1 = x1 * rstd_x * {w_load1};",
                "        const float amax = warp_reduce_max(fmaxf(fabsf(y0), fabsf(y1)));",
                "        uint8_t exp_u8 = 0u; float inv_s = 0.0f;",
                "        sm120_swar_amax_to_ue8m0_inv(amax, exp_u8, inv_s);",
                "        const uint32_t h0 = sm120_swar_hash32(row_seed ^ (static_cast<uint32_t>(c0) * 0x85EBCA6Bu));",
                "        const uint32_t h1 = sm120_swar_hash32(h0 ^ 0xA5A5A5A5u);",
                "        x_i8[static_cast<int64_t>(row) * DIM + c0] = sm120_swar_f32_to_i8_opt_sr(y0 * inv_s, prng_seed, h0);",
                "        x_i8[static_cast<int64_t>(row) * DIM + c1] = sm120_swar_f32_to_i8_opt_sr(y1 * inv_s, prng_seed, h1);",
                "        if (lane_b == 0) x_sc[static_cast<int64_t>(row) * N_BLK64 + blk] = exp_u8;",
                "    }",
            ]
    elif cache_in_regs:
        stage_b = [
            f"    float xbuf[{n_iters_b * 4}];",
            "    float loc_x_ss = 0.0f;",
            "    #pragma unroll",
            f"    for (int it = 0; it < {n_iters_b}; ++it) {{",
            f"        const int32_t gq = tid + it * {threads};",
            "        if (gq < N_D_QUADS) {",
            "            const int32_t c4 = gq << 2;",
            "            const int32_t blk = gq >> 4;",
            "            float x0 = 0.0f, x1 = 0.0f, x2 = 0.0f, x3 = 0.0f;",
            "            #pragma unroll",
            "            for (int j = 0; j < HC; ++j) {",
            "                const float pj_s = sm_pre[j] * sm120_swar_ue8m0_to_f32(h_s[row_s_off + static_cast<int64_t>(j) * N_BLK64 + blk]);",
            "                const uint32_t hj4 = *reinterpret_cast<const uint32_t*>(h_q + row_h_off + static_cast<int64_t>(j) * DIM + c4);",
            "                x0 = fmaf(pj_s, sm120_i22_to_f32_no_i2f(static_cast<int32_t>(static_cast<int8_t>(hj4 & 0xFFu))), x0);",
            "                x1 = fmaf(pj_s, sm120_i22_to_f32_no_i2f(static_cast<int32_t>(static_cast<int8_t>((hj4 >> 8) & 0xFFu))), x1);",
            "                x2 = fmaf(pj_s, sm120_i22_to_f32_no_i2f(static_cast<int32_t>(static_cast<int8_t>((hj4 >> 16) & 0xFFu))), x2);",
            "                x3 = fmaf(pj_s, sm120_i22_to_f32_no_i2f(static_cast<int32_t>(static_cast<int8_t>((hj4 >> 24) & 0xFFu))), x3);",
            "            }",
            "            xbuf[it * 4 + 0] = x0; xbuf[it * 4 + 1] = x1; xbuf[it * 4 + 2] = x2; xbuf[it * 4 + 3] = x3;",
            "            loc_x_ss = fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, fmaf(x3, x3, loc_x_ss))));",
            "        } else {",
            "            xbuf[it * 4 + 0] = 0.0f; xbuf[it * 4 + 1] = 0.0f; xbuf[it * 4 + 2] = 0.0f; xbuf[it * 4 + 3] = 0.0f;",
            "        }",
            "    }",
            f"    const float tot_x_ss = sm120_block_reduce_sum<{threads}>(loc_x_ss, sm_red);",
            "    const float rstd_x = sm120_swar_rsqrtf_no_cvt(fmaf(tot_x_ss, INV_D, NORM_EPS));",
            "    float loc_amax = 0.0f;",
            "    #pragma unroll",
            f"    for (int it = 0; it < {n_iters_b}; ++it) {{",
            f"        const int32_t gq = tid + it * {threads};",
            "        if (gq < N_D_QUADS) {",
            "            const int32_t c4 = gq << 2;",
            "            #pragma unroll",
            "            for (int l = 0; l < 4; ++l) {",
            f"                const float yv = xbuf[it * 4 + l] * rstd_x * {w_load_l};",
            "                xbuf[it * 4 + l] = yv;",
            "                loc_amax = fmaxf(loc_amax, fabsf(yv));",
            "            }",
            "        }",
            "    }",
            f"    const float row_amax = sm120_block_reduce_max<{threads}>(loc_amax, sm_red);",
            "    if (tid == 0) x_sc[row] = (row_amax > 1e-12f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;",
            "    const float inv_sc = (row_amax > 1e-12f) ? (127.0f / row_amax) : 0.0f;",
            "    const uint32_t row_seed = sm120_swar_hash32(prng_seed ^ (static_cast<uint32_t>(row) * 0x9E3779B9u));",
            "    #pragma unroll",
            f"    for (int it = 0; it < {n_iters_b}; ++it) {{",
            f"        const int32_t gq = tid + it * {threads};",
            "        if (gq < N_D_QUADS) {",
            "            const int32_t c4 = gq << 2;",
            "            const uint32_t h0 = sm120_swar_hash32(row_seed ^ (static_cast<uint32_t>(gq) * 0x85EBCA6Bu));",
            "            const uint32_t h1 = sm120_swar_hash32(h0 ^ 0xA5A5A5A5u);",
            "            const uint32_t h2 = sm120_swar_hash32(h1 ^ 0x3C3C3C3Cu);",
            "            const uint32_t h3 = sm120_swar_hash32(h2 ^ 0x69696969u);",
            "            const uint32_t q0 = static_cast<uint8_t>(sm120_swar_f32_to_i8_opt_sr(xbuf[it * 4 + 0] * inv_sc, prng_seed, h0));",
            "            const uint32_t q1 = static_cast<uint8_t>(sm120_swar_f32_to_i8_opt_sr(xbuf[it * 4 + 1] * inv_sc, prng_seed, h1));",
            "            const uint32_t q2 = static_cast<uint8_t>(sm120_swar_f32_to_i8_opt_sr(xbuf[it * 4 + 2] * inv_sc, prng_seed, h2));",
            "            const uint32_t q3 = static_cast<uint8_t>(sm120_swar_f32_to_i8_opt_sr(xbuf[it * 4 + 3] * inv_sc, prng_seed, h3));",
            "            *reinterpret_cast<uint32_t*>(x_i8 + static_cast<int64_t>(row) * DIM + c4) = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);",
            "        }",
            "    }",
        ]
    else:
        stage_b = [
            "    float loc_x_ss = 0.0f;",
            f"    for (int32_t gq = tid; gq < N_D_QUADS; gq += {threads}) {{",
            "        const int32_t c4 = gq << 2, blk = gq >> 4;",
            "        float x0 = 0.0f, x1 = 0.0f, x2 = 0.0f, x3 = 0.0f;",
            "        #pragma unroll",
            "        for (int j = 0; j < HC; ++j) {",
            "            const float pj_s = sm_pre[j] * sm120_swar_ue8m0_to_f32(h_s[row_s_off + static_cast<int64_t>(j) * N_BLK64 + blk]);",
            "            const uint32_t hj4 = *reinterpret_cast<const uint32_t*>(h_q + row_h_off + static_cast<int64_t>(j) * DIM + c4);",
            "            x0 = fmaf(pj_s, sm120_i22_to_f32_no_i2f(static_cast<int32_t>(static_cast<int8_t>(hj4 & 0xFFu))), x0);",
            "            x1 = fmaf(pj_s, sm120_i22_to_f32_no_i2f(static_cast<int32_t>(static_cast<int8_t>((hj4 >> 8) & 0xFFu))), x1);",
            "            x2 = fmaf(pj_s, sm120_i22_to_f32_no_i2f(static_cast<int32_t>(static_cast<int8_t>((hj4 >> 16) & 0xFFu))), x2);",
            "            x3 = fmaf(pj_s, sm120_i22_to_f32_no_i2f(static_cast<int32_t>(static_cast<int8_t>((hj4 >> 24) & 0xFFu))), x3);",
            "        }",
            "        loc_x_ss = fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, fmaf(x3, x3, loc_x_ss))));",
            "    }",
            f"    const float tot_x_ss = sm120_block_reduce_sum<{threads}>(loc_x_ss, sm_red);",
            "    const float rstd_x = sm120_swar_rsqrtf_no_cvt(fmaf(tot_x_ss, INV_D, NORM_EPS));",
            "    float loc_amax = 0.0f;",
            f"    for (int32_t gq = tid; gq < N_D_QUADS; gq += {threads}) {{",
            "        const int32_t c4 = gq << 2, blk = gq >> 4;",
            "        float xv[4] = {0.0f, 0.0f, 0.0f, 0.0f};",
            "        #pragma unroll",
            "        for (int j = 0; j < HC; ++j) {",
            "            const float pj_s = sm_pre[j] * sm120_swar_ue8m0_to_f32(h_s[row_s_off + static_cast<int64_t>(j) * N_BLK64 + blk]);",
            "            const uint32_t hj4 = *reinterpret_cast<const uint32_t*>(h_q + row_h_off + static_cast<int64_t>(j) * DIM + c4);",
            "            #pragma unroll",
            "            for (int l = 0; l < 4; ++l) xv[l] = fmaf(pj_s, sm120_i22_to_f32_no_i2f(static_cast<int32_t>(static_cast<int8_t>((hj4 >> (l * 8)) & 0xFFu))), xv[l]);",
            "        }",
            "        #pragma unroll",
            f"        for (int l = 0; l < 4; ++l) loc_amax = fmaxf(loc_amax, fabsf(xv[l] * rstd_x * {w_load_l}));",
            "    }",
            f"    const float row_amax = sm120_block_reduce_max<{threads}>(loc_amax, sm_red);",
            "    if (tid == 0) x_sc[row] = (row_amax > 1e-12f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;",
            "    const float inv_sc = (row_amax > 1e-12f) ? (127.0f / row_amax) : 0.0f;",
            "    const uint32_t row_seed = sm120_swar_hash32(prng_seed ^ (static_cast<uint32_t>(row) * 0x9E3779B9u));",
            f"    for (int32_t gq = tid; gq < N_D_QUADS; gq += {threads}) {{",
            "        const int32_t c4 = gq << 2, blk = gq >> 4;",
            "        float xv[4] = {0.0f, 0.0f, 0.0f, 0.0f};",
            "        #pragma unroll",
            "        for (int j = 0; j < HC; ++j) {",
            "            const float pj_s = sm_pre[j] * sm120_swar_ue8m0_to_f32(h_s[row_s_off + static_cast<int64_t>(j) * N_BLK64 + blk]);",
            "            const uint32_t hj4 = *reinterpret_cast<const uint32_t*>(h_q + row_h_off + static_cast<int64_t>(j) * DIM + c4);",
            "            #pragma unroll",
            "            for (int l = 0; l < 4; ++l) xv[l] = fmaf(pj_s, sm120_i22_to_f32_no_i2f(static_cast<int32_t>(static_cast<int8_t>((hj4 >> (l * 8)) & 0xFFu))), xv[l]);",
            "        }",
            "        const uint32_t h0 = sm120_swar_hash32(row_seed ^ (static_cast<uint32_t>(gq) * 0x85EBCA6Bu));",
            "        const uint32_t h1 = sm120_swar_hash32(h0 ^ 0xA5A5A5A5u);",
            "        const uint32_t h2 = sm120_swar_hash32(h1 ^ 0x3C3C3C3Cu);",
            "        const uint32_t h3 = sm120_swar_hash32(h2 ^ 0x69696969u);",
            "        const uint32_t hs[4] = {h0, h1, h2, h3};",
            "        uint32_t o4 = 0u;",
            "        #pragma unroll",
            "        for (int l = 0; l < 4; ++l) {",
            f"            const float yv = xv[l] * rstd_x * {w_load_l};",
            "            o4 |= static_cast<uint32_t>(static_cast<uint8_t>(sm120_swar_f32_to_i8_opt_sr(yv * inv_sc, prng_seed, hs[l]))) << (l * 8);",
            "        }",
            "        *reinterpret_cast<uint32_t*>(x_i8 + static_cast<int64_t>(row) * DIM + c4) = o4;",
            "    }",
        ]

    body = [
        f"    constexpr int32_t DIM = {d_val}, HC = {hc}, MIX_HC = {mix_hc}, ITERS = {iters};",
        f"    constexpr int32_t N_BLK64 = {n_blk64}, HC_DIM = {hc * d_val}, N_HC_QUADS = {(hc * d_val) // 4}, N_D_QUADS = {n_d_quads};",
        f"    constexpr float INV_HC_DIM = {_fmt_f32(1.0 / float(hc * d_val))}, INV_D = {_fmt_f32(1.0 / float(d_val))};",
        f"    constexpr float NORM_EPS = {_fmt_f32(float(norm_eps))}, HC_EPS = {_fmt_f32(float(hc_eps))};",
        f"    __shared__ float sm_red[{n_warps}];",
        f"    __shared__ float sm_mix[MIX_HC];",
        f"    __shared__ float sm_pre[HC];",
        "    const int32_t row = static_cast<int32_t>(blockIdx.x);",
        "    if (row >= rows) return;",
        "    const int32_t tid = static_cast<int32_t>(threadIdx.x);",
        "    const int64_t row_h_off = static_cast<int64_t>(row) * HC_DIM;",
        "    const int64_t row_s_off = static_cast<int64_t>(row) * (HC * N_BLK64);",
        "    float loc_h_ss = 0.0f;",
        "    float acc[MIX_HC];",
        "    #pragma unroll",
        "    for (int m = 0; m < MIX_HC; ++m) acc[m] = 0.0f;",
        f"    for (int32_t g = tid; g < N_HC_QUADS; g += {threads}) {{",
        "        const float s_h = sm120_swar_ue8m0_to_f32(h_s[row_s_off + (g >> 4)]);",
        "        const uint32_t h4 = *reinterpret_cast<const uint32_t*>(h_q + row_h_off + (g << 2));",
        "        const int32_t sq_i = sm120_swar_dp4a_s8(h4, h4, 0);",
        "        loc_h_ss = fmaf(sm120_i22_to_f32_no_i2f(sq_i), s_h * s_h, loc_h_ss);",
        "        #pragma unroll",
        "        for (int m = 0; m < MIX_HC; ++m) {",
        "            const uint32_t w4 = *reinterpret_cast<const uint32_t*>(hc_fn_q + static_cast<int64_t>(m) * HC_DIM + (g << 2));",
        "            const int32_t d_i = sm120_swar_dp4a_s8(h4, w4, 0);",
        "            acc[m] = fmaf(sm120_i22_to_f32_no_i2f(d_i), s_h, acc[m]);",
        "        }",
        "    }",
        f"    const float tot_h_ss = sm120_block_reduce_sum<{threads}>(loc_h_ss, sm_red);",
        "    const float rsqrt_h = sm120_swar_rsqrtf_no_cvt(fmaf(tot_h_ss, INV_HC_DIM, NORM_EPS));",
        "    #pragma unroll",
        "    for (int m = 0; m < MIX_HC; ++m) {",
        f"        const float tm = sm120_block_reduce_sum<{threads}>(acc[m], sm_red);",
        "        if (tid == 0) sm_mix[m] = tm * hc_fn_sc[m] * rsqrt_h;",
        "    }",
        "    __syncthreads();",
        "    if (tid == 0) {",
        "        const float s0 = hc_scale[0], s1 = hc_scale[1], s2 = hc_scale[2];",
        "        #pragma unroll",
        "        for (int j = 0; j < HC; ++j) {",
        "            const float vp = fmaf(sm_mix[j], s0, hc_base[j]);",
        "            const float pv = sm120_swar_sigmoid_no_cvt(vp) + HC_EPS;",
        "            if (pre_out != nullptr) pre_out[static_cast<int64_t>(row) * HC + j] = pv;",
        "            sm_pre[j] = (pre_in != nullptr) ? pre_in[static_cast<int64_t>(row) * HC + j] : pv;",
        "        }",
        "        #pragma unroll",
        "        for (int j = 0; j < HC; ++j) {",
        "            const float vq = fmaf(sm_mix[j + HC], s1, hc_base[j + HC]);",
        "            post_out[static_cast<int64_t>(row) * HC + j] = 2.0f * sm120_swar_sigmoid_no_cvt(vq);",
        "        }",
        "        float c[HC * HC];",
        "        #pragma unroll",
        "        for (int j = 0; j < HC; ++j) {",
        "            #pragma unroll",
        "            for (int k = 0; k < HC; ++k) {",
        "                const int idx = j * HC + k + HC * 2;",
        "                c[j * HC + k] = fmaf(sm_mix[idx], s2, hc_base[idx]);",
        "            }",
        "        }",
        "        #pragma unroll",
        "        for (int j = 0; j < HC; ++j) {",
        "            float rmax = c[j * HC];",
        "            #pragma unroll",
        "            for (int k = 1; k < HC; ++k) rmax = fmaxf(rmax, c[j * HC + k]);",
        "            float rsum = 0.0f;",
        "            #pragma unroll",
        "            for (int k = 0; k < HC; ++k) {",
        "                c[j * HC + k] = sm120_swar_expf_no_cvt(c[j * HC + k] - rmax);",
        "                rsum += c[j * HC + k];",
        "            }",
        "            const float inv_rs = 1.0f / rsum;",
        "            #pragma unroll",
        "            for (int k = 0; k < HC; ++k) c[j * HC + k] = fmaf(c[j * HC + k], inv_rs, HC_EPS);",
        "        }",
        "        #pragma unroll",
        "        for (int k = 0; k < HC; ++k) {",
        "            float csum = 0.0f;",
        "            #pragma unroll",
        "            for (int j = 0; j < HC; ++j) csum += c[j * HC + k];",
        "            const float inv_cs = 1.0f / (csum + HC_EPS);",
        "            #pragma unroll",
        "            for (int j = 0; j < HC; ++j) c[j * HC + k] *= inv_cs;",
        "        }",
        "        for (int it = 0; it < ITERS - 1; ++it) {",
        "            #pragma unroll",
        "            for (int j = 0; j < HC; ++j) {",
        "                float rsum = 0.0f;",
        "                #pragma unroll",
        "                for (int k = 0; k < HC; ++k) rsum += c[j * HC + k];",
        "                const float inv_rs = 1.0f / (rsum + HC_EPS);",
        "                #pragma unroll",
        "                for (int k = 0; k < HC; ++k) c[j * HC + k] *= inv_rs;",
        "            }",
        "            #pragma unroll",
        "            for (int k = 0; k < HC; ++k) {",
        "                float csum = 0.0f;",
        "                #pragma unroll",
        "                for (int j = 0; j < HC; ++j) csum += c[j * HC + k];",
        "                const float inv_cs = 1.0f / (csum + HC_EPS);",
        "                #pragma unroll",
        "                for (int j = 0; j < HC; ++j) c[j * HC + k] *= inv_cs;",
        "            }",
        "        }",
        "        float* c_dst = comb_out + static_cast<int64_t>(row) * (HC * HC);",
        "        #pragma unroll",
        "        for (int idx = 0; idx < HC * HC; ++idx) c_dst[idx] = c[idx];",
        "    }",
        "    __syncthreads();",
        *stage_b,
    ]
    return _emit_kernel(
        kernel_name=kname, params=params, body_stmts=body, program_kind="sm120_hc_mix_pre_norm",
        monoid_kind=MonoidKind.RMS_SQ_SUM, epilogue_ops=(), default_block=(threads, 1, 1), smem_bytes=0,
        features=("sm120_hc_mix_pre_norm", f"dim={d_val}", f"hc_mult={hc}", f"sinkhorn_iters={iters}", "blk64_ue8m0", "zero_i2f", "zero_f2i"),
        stage_role=StageRole.RMS_NORM, output_param_names=("x_i8", "x_sc", "pre_out", "post_out", "comb_out"),
        weight_param_names=("hc_fn_q", "norm_w"), extra_helpers=(_SM120_SWAR_I8_HELPERS,), bf16=False,
        tile_config=(("dim", d_val), ("hc_mult", hc), ("sinkhorn_iters", iters), ("threads", threads)),
        ptr_bindings=(
            ("h_q", "in_edge", "0"), ("h_s", "in_edge", "1"), ("hc_fn_q", "in_edge", "2"), ("hc_fn_sc", "in_edge", "3"),
            ("hc_scale", "in_edge", "4"), ("hc_base", "in_edge", "5"), ("pre_in", "in_edge", "6"), ("norm_w", "in_edge", "7"),
            ("x_i8", "out_edge", "0"), ("x_sc", "out_edge", "1"), ("pre_out", "out_edge", "2"), ("post_out", "out_edge", "3"), ("comb_out", "out_edge", "4"),
        ),
    )


def emit_sm120_hc_post_blk64_i8_cuda(
    *,
    hc_mult: int = 4,
    act_mode: Literal["i8", "blk64_i8"] = "i8",
    kernel_name: str | None = None,
) -> Sm120JitKernelSource:
    """Emit SM 120 block-64 INT8 + UE8M0 Hyper-Connections post-merge (post * y + comb @ h, in-place safe, 0 I2F/F2I/BF16)."""
    hc = int(hc_mult)
    if hc < 1 or hc > 8:
        raise ValueError(f"hc_mult must be in [1, 8], got {hc_mult}")
    if act_mode not in ("i8", "blk64_i8"):
        raise ValueError(f"Unsupported act_mode={act_mode!r}; expected 'i8' or 'blk64_i8'")
    threads = 128
    act_tag = "_yblk64" if act_mode == "blk64_i8" else ""
    kname = _sanitize_ident(kernel_name or f"sm120_hc_post_blk64_i8_hc{hc}{act_tag}")
    y_sc_param = (
        ("const uint8_t* __restrict__ y_sc", "y_sc", "ptr")
        if act_mode == "blk64_i8"
        else ("const float* __restrict__ y_sc", "y_sc", "ptr")
    )
    sy_stmt = (
        "    const float sy = sm120_swar_ue8m0_to_f32(y_sc[gblk]);"
        if act_mode == "blk64_i8"
        else "    const float sy = y_sc[row];"
    )
    params = [
        ("const int8_t* __restrict__ y_i8", "y_i8", "ptr"),
        y_sc_param,
        ("const int8_t* __restrict__ h_q_in", "h_q_in", "ptr"),
        ("const uint8_t* __restrict__ h_s_in", "h_s_in", "ptr"),
        ("const float* __restrict__ post", "post", "ptr"),
        ("const float* __restrict__ comb", "comb", "ptr"),
        ("int8_t* __restrict__ h_q_out", "h_q_out", "ptr"),
        ("uint8_t* __restrict__ h_s_out", "h_s_out", "ptr"),
        ("int32_t rows", "rows", "i32"),
        ("int32_t dim", "dim", "i32"),
        ("uint32_t prng_seed", "prng_seed", "u32"),
    ]
    body = [
        f"    constexpr int32_t HC = {hc};",
        "    const int32_t tid = static_cast<int32_t>(threadIdx.x), warp = tid >> 5, lane = tid & 31;",
        "    const int32_t n_blk64 = dim >> 6;",
        "    const int64_t gblk = static_cast<int64_t>(blockIdx.x) * 4 + warp;",
        "    const int64_t total_blks = static_cast<int64_t>(rows) * n_blk64;",
        "    if (gblk >= total_blks || n_blk64 <= 0) return;",
        "    const int32_t row = static_cast<int32_t>(gblk / n_blk64);",
        "    const int32_t blk = static_cast<int32_t>(gblk - static_cast<int64_t>(row) * n_blk64);",
        "    const int32_t c0 = (blk << 6) + (lane << 1), c1 = c0 + 1;",
        "    const int64_t y_base = static_cast<int64_t>(row) * dim;",
        sy_stmt,
        "    const float yf0 = sm120_i22_to_f32_no_i2f(static_cast<int32_t>(y_i8[y_base + c0])) * sy;",
        "    const float yf1 = sm120_i22_to_f32_no_i2f(static_cast<int32_t>(y_i8[y_base + c1])) * sy;",
        "    float hf0[HC], hf1[HC];",
        "    #pragma unroll",
        "    for (int k = 0; k < HC; ++k) {",
        "        const int64_t hk_s = (static_cast<int64_t>(row) * HC + k) * n_blk64 + blk;",
        "        const int64_t hk_q = (static_cast<int64_t>(row) * HC + k) * dim;",
        "        const float sk = sm120_swar_ue8m0_to_f32(h_s_in[hk_s]);",
        "        hf0[k] = sm120_i22_to_f32_no_i2f(static_cast<int32_t>(h_q_in[hk_q + c0])) * sk;",
        "        hf1[k] = sm120_i22_to_f32_no_i2f(static_cast<int32_t>(h_q_in[hk_q + c1])) * sk;",
        "    }",
        "    const float* post_row = post + static_cast<int64_t>(row) * HC;",
        "    const float* comb_row = comb + static_cast<int64_t>(row) * (HC * HC);",
        "    const uint32_t blk_seed = sm120_swar_hash32(prng_seed ^ (static_cast<uint32_t>(gblk) * 0x9E3779B9u));",
        "    #pragma unroll",
        "    for (int j = 0; j < HC; ++j) {",
        "        const float pj = post_row[j];",
        "        float out0 = pj * yf0;",
        "        float out1 = pj * yf1;",
        "        #pragma unroll",
        "        for (int k = 0; k < HC; ++k) {",
        "            const float c_kj = comb_row[k * HC + j];",
        "            out0 = fmaf(c_kj, hf0[k], out0);",
        "            out1 = fmaf(c_kj, hf1[k], out1);",
        "        }",
        "        const float amax = warp_reduce_max(fmaxf(fabsf(out0), fabsf(out1)));",
        "        uint8_t exp_u8 = 0u; float inv_s = 0.0f;",
        "        sm120_swar_amax_to_ue8m0_inv(amax, exp_u8, inv_s);",
        "        const uint32_t h0 = sm120_swar_hash32(blk_seed ^ (static_cast<uint32_t>(j * 32 + lane) * 0x85EBCA6Bu));",
        "        const uint32_t h1 = sm120_swar_hash32(h0 ^ 0xA5A5A5A5u);",
        "        const int64_t hj_s = (static_cast<int64_t>(row) * HC + j) * n_blk64 + blk;",
        "        const int64_t hj_q = (static_cast<int64_t>(row) * HC + j) * dim;",
        "        h_q_out[hj_q + c0] = sm120_swar_f32_to_i8_opt_sr(out0 * inv_s, prng_seed, h0);",
        "        h_q_out[hj_q + c1] = sm120_swar_f32_to_i8_opt_sr(out1 * inv_s, prng_seed, h1);",
        "        if (lane == 0) h_s_out[hj_s] = exp_u8;",
        "    }",
    ]
    return _emit_kernel(
        kernel_name=kname, params=params, body_stmts=body, program_kind="sm120_hc_post_blk64_i8",
        monoid_kind=MonoidKind.C0_ADD, epilogue_ops=(), default_block=(threads, 1, 1), smem_bytes=0,
        features=("sm120_hc_post_blk64_i8", f"hc_mult={hc}", "blk64_ue8m0", "inplace_safe", "zero_i2f", "zero_f2i"),
        stage_role=StageRole.POINTWISE, output_param_names=("h_q_out", "h_s_out"),
        extra_helpers=(_SM120_SWAR_I8_HELPERS,), bf16=False,
        tile_config=(("hc_mult", hc), ("threads", threads)),
        ptr_bindings=(
            ("y_i8", "in_edge", "0"), ("y_sc", "in_edge", "1"), ("h_q_in", "in_edge", "2"), ("h_s_in", "in_edge", "3"),
            ("post", "in_edge", "4"), ("comb", "in_edge", "5"), ("h_q_out", "out_edge", "0"), ("h_s_out", "out_edge", "1"),
        ),
    )


def emit_sm120_swar_weighted_sum_k_i8_cuda(
    *,
    max_k: int = 8,
    act_mode: Literal["i8", "blk64_i8"] = "i8",
    out_mode: Literal["i8", "blk64_i8"] = "i8",
    kernel_name: str | None = None,
) -> Sm120JitKernelSource:
    """Emit SM 120 Tier-2 4xi8 SWAR K-way weighted sum directly to INT8 / blk64_i8 wire (out_q, out_sc) (0 I2F/F2I/BF16)."""
    if act_mode == "blk64_i8" or out_mode == "blk64_i8":
        return emit_sm120_swar_weighted_sum_k_blk64_i8_cuda(
            max_k=max_k,
            act_mode=act_mode,
            out_mode=out_mode,
            kernel_name=kernel_name,
        )
    return emit_sm120_swar_i8_weighted_sum_k_cuda(
        max_k=max_k,
        out_mode="i8",
        kernel_name=kernel_name or f"sm120_swar_weighted_sum_k{int(max_k)}_i8",
    )


def emit_sm120_moe_router_i8_cuda(
    *,
    dim: int = 5120,
    n_experts: int = 384,
    topk: int = 6,
    score_func: Literal["sqrtsoftplus", "sigmoid", "softmax"] = "sqrtsoftplus",
    norm_topk_prob: bool = True,
    route_scale: float = 1.5,
    act_mode: Literal["i8", "blk64_i8"] = "i8",
    kernel_name: str | None = None,
) -> Sm120JitKernelSource:
    """Emit SM 120 INT8-wire / blk64_i8 MoE router (DP4A + mantissa-FFMA + score_func + warp top-k, 0 I2F/F2I/BF16)."""
    d_val = int(dim)
    ne = int(n_experts)
    tk = int(topk)
    if d_val <= 0 or (d_val % 4) != 0:
        raise ValueError(f"dim must be a positive multiple of 4, got {dim}")
    if act_mode not in ("i8", "blk64_i8"):
        raise ValueError(f"Unsupported act_mode={act_mode!r}; expected 'i8' or 'blk64_i8'")
    if act_mode == "blk64_i8" and (d_val % 64) != 0:
        raise ValueError(f"dim must be a positive multiple of 64 for act_mode='blk64_i8', got {dim}")
    if ne < 1 or ne > 4096:
        raise ValueError(f"n_experts must be in [1, 4096], got {n_experts}")
    if tk < 1 or tk > ne or tk > 32:
        raise ValueError(f"topk must be in [1, min(32, n_experts)], got {topk}")
    if score_func not in ("sqrtsoftplus", "sigmoid", "softmax"):
        raise ValueError(f"Unsupported score_func={score_func!r}; expected 'sqrtsoftplus', 'sigmoid', or 'softmax'")

    threads = 256
    n_warps = threads // 32
    d_quads = d_val // 4
    n_blk64 = d_val // 64
    act_tag = "_blk64" if act_mode == "blk64_i8" else ""
    kname = _sanitize_ident(kernel_name or f"sm120_moe_router_i8_d{d_val}_e{ne}_k{tk}_{score_func}{act_tag}")
    x_sc_param = (
        ("const uint8_t* __restrict__ X_sc", "X_sc", "ptr")
        if act_mode == "blk64_i8"
        else ("const float* __restrict__ X_sc", "X_sc", "ptr")
    )
    params = [
        ("const int8_t* __restrict__ X_i8", "X_i8", "ptr"),
        x_sc_param,
        ("const int8_t* __restrict__ W_i8", "W_i8", "ptr"),
        ("const float* __restrict__ W_sc", "W_sc", "ptr"),
        ("const float* __restrict__ bias", "bias", "ptr"),
        ("int32_t* __restrict__ topk_indices", "topk_indices", "ptr"),
        ("float* __restrict__ topk_weights", "topk_weights", "ptr"),
        ("int32_t M", "M", "i32"),
    ]
    if score_func == "softmax":
        score_block = [
            "    float loc_max = -__uint_as_float(0x7F800000u);",
            f"    for (int32_t e = tid; e < N_EXPERTS; e += {threads}) loc_max = fmaxf(loc_max, sm_logits[e]);",
            f"    const float max_l = sm120_block_reduce_max<{threads}>(loc_max, sm_red);",
            "    float loc_sum = 0.0f;",
            f"    for (int32_t e = tid; e < N_EXPERTS; e += {threads}) {{",
            "        const float ex = sm120_swar_expf_no_cvt(sm_logits[e] - max_l);",
            "        sm_scores[e] = ex;",
            "        loc_sum += ex;",
            "    }",
            f"    const float tot_sum = sm120_block_reduce_sum<{threads}>(loc_sum, sm_red);",
            "    const float inv_sum = (tot_sum > 0.0f) ? (1.0f / tot_sum) : 0.0f;",
            f"    for (int32_t e = tid; e < N_EXPERTS; e += {threads}) {{",
            "        const float sc = sm_scores[e] * inv_sum;",
            "        sm_scores[e] = sc;",
            "        sm_biased[e] = sc + ((bias != nullptr) ? bias[e] : 0.0f);",
            "    }",
        ]
    elif score_func == "sigmoid":
        score_block = [
            f"    for (int32_t e = tid; e < N_EXPERTS; e += {threads}) {{",
            "        const float sc = sm120_swar_sigmoid_no_cvt(sm_logits[e]);",
            "        sm_scores[e] = sc;",
            "        sm_biased[e] = sc + ((bias != nullptr) ? bias[e] : 0.0f);",
            "    }",
        ]
    else:
        score_block = [
            f"    for (int32_t e = tid; e < N_EXPERTS; e += {threads}) {{",
            "        const float sc = sm120_swar_sqrtf_no_cvt(sm120_swar_softplus_no_cvt(sm_logits[e]));",
            "        sm_scores[e] = sc;",
            "        sm_biased[e] = sc + ((bias != nullptr) ? bias[e] : 0.0f);",
            "    }",
        ]

    norm_stmt = (
        [
            "            float wsum = 0.0f;",
            "            #pragma unroll",
            "            for (int t = 0; t < TOPK; ++t) wsum += sel_w[t];",
            "            const float inv_w = ROUTE_SCALE / (wsum + 1.0e-20f);",
            "            #pragma unroll",
            "            for (int t = 0; t < TOPK; ++t) {",
            "                topk_indices[static_cast<int64_t>(row) * TOPK + t] = sel_idx[t];",
            "                topk_weights[static_cast<int64_t>(row) * TOPK + t] = sel_w[t] * inv_w;",
            "            }",
        ]
        if (norm_topk_prob and tk > 1)
        else [
            "            #pragma unroll",
            "            for (int t = 0; t < TOPK; ++t) {",
            "                topk_indices[static_cast<int64_t>(row) * TOPK + t] = sel_idx[t];",
            "                topk_weights[static_cast<int64_t>(row) * TOPK + t] = sel_w[t] * ROUTE_SCALE;",
            "            }",
        ]
    )

    if act_mode == "blk64_i8":
        router_sm_sc = [f"    constexpr int32_t N_BLK64 = {n_blk64};", "    __shared__ float sm_x_sc[N_BLK64];"]
        router_load_sc = [
            f"    for (int32_t b = tid; b < N_BLK64; b += {threads}) sm_x_sc[b] = sm120_swar_ue8m0_to_f32(X_sc[static_cast<int64_t>(row) * N_BLK64 + b]);",
        ]
        router_dot_loop = [
            "    const int32_t half = lane >> 4, ql = lane & 15;",
            f"    for (int32_t e = warp; e < N_EXPERTS; e += {n_warps}) {{",
            "        const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(W_i8 + static_cast<int64_t>(e) * DIM);",
            "        float acc_f = 0.0f;",
            "        for (int32_t blk = half; blk < N_BLK64; blk += 2) {",
            "            const int32_t q = (blk << 4) + ql;",
            "            const int32_t d = sm120_swar_dp4a_s8(sm_x[q], w_u32[q], 0);",
            "            acc_f = fmaf(sm120_i22_to_f32_no_i2f(d), sm_x_sc[blk], acc_f);",
            "        }",
            "        acc_f = warp_reduce_sum(acc_f);",
            "        if (lane == 0) sm_logits[e] = acc_f * W_sc[e];",
            "    }",
        ]
    else:
        router_sm_sc = []
        router_load_sc = []
        router_dot_loop = [
            "    const float x_sc = X_sc[row];",
            f"    for (int32_t e = warp; e < N_EXPERTS; e += {n_warps}) {{",
            "        const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(W_i8 + static_cast<int64_t>(e) * DIM);",
            "        int32_t acc = 0;",
            "        for (int32_t q = lane; q < D_QUADS; q += 32) {",
            "            acc = sm120_swar_dp4a_s8(sm_x[q], w_u32[q], acc);",
            "        }",
            "        acc = sm120_swar_warp_sum_i32(acc);",
            "        if (lane == 0) sm_logits[e] = sm120_i32_to_f32_no_i2f(acc) * (x_sc * W_sc[e]);",
            "    }",
        ]

    body = [
        f"    constexpr int32_t DIM = {d_val}, D_QUADS = {d_quads}, N_EXPERTS = {ne}, TOPK = {tk};",
        f"    constexpr float ROUTE_SCALE = {_fmt_f32(float(route_scale))};",
        f"    __shared__ uint32_t sm_x[D_QUADS];",
        *router_sm_sc,
        f"    __shared__ float sm_logits[N_EXPERTS];",
        f"    __shared__ float sm_scores[N_EXPERTS];",
        f"    __shared__ float sm_biased[N_EXPERTS];",
        f"    __shared__ float sm_red[{n_warps}];",
        "    const int32_t row = static_cast<int32_t>(blockIdx.x);",
        "    if (row >= M) return;",
        "    const int32_t tid = static_cast<int32_t>(threadIdx.x), warp = tid >> 5, lane = tid & 31;",
        "    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(X_i8 + static_cast<int64_t>(row) * DIM);",
        f"    for (int32_t q = tid; q < D_QUADS; q += {threads}) sm_x[q] = x_u32[q];",
        *router_load_sc,
        "    __syncthreads();",
        *router_dot_loop,
        "    __syncthreads();",
        *score_block,
        "    __syncthreads();",
        "    if (warp == 0) {",
        "        int32_t sel_idx[TOPK];",
        "        float sel_w[TOPK];",
        "        #pragma unroll",
        "        for (int t = 0; t < TOPK; ++t) {",
        "            float bv = -__uint_as_float(0x7F800000u);",
        "            unsigned int bi = 0xFFFFFFFFu;",
        "            for (int32_t e = lane; e < N_EXPERTS; e += 32) {",
        "                const float v = sm_biased[e];",
        "                if (v > bv || (v == bv && static_cast<unsigned int>(e) < bi)) {",
        "                    bv = v; bi = static_cast<unsigned int>(e);",
        "                }",
        "            }",
        "            sm120_warp_argmax_pair(bv, bi);",
        "            if (lane == 0) {",
        "                const int32_t ei = (bi < static_cast<unsigned int>(N_EXPERTS)) ? static_cast<int32_t>(bi) : 0;",
        "                sel_idx[t] = ei;",
        "                sel_w[t] = sm_scores[ei];",
        "                sm_biased[ei] = -__uint_as_float(0x7F800000u);",
        "            }",
        "            __syncwarp();",
        "        }",
        "        if (lane == 0) {",
        *norm_stmt,
        "        }",
        "    }",
    ]
    return _emit_kernel(
        kernel_name=kname, params=params, body_stmts=body, program_kind="sm120_moe_router_i8",
        monoid_kind=MonoidKind.ONLINE_SOFTMAX, epilogue_ops=(), default_block=(threads, 1, 1), smem_bytes=0,
        features=("sm120_moe_router_i8", f"dim={d_val}", f"n_experts={ne}", f"topk={tk}", f"score={score_func}", "dp4a", "zero_i2f", "zero_f2i"),
        stage_role=StageRole.ROW_REDUCE, output_param_names=("topk_indices", "topk_weights"), weight_param_names=("W_i8",),
        extra_helpers=(_SM120_SWAR_I8_HELPERS,), bf16=False,
        tile_config=(("dim", d_val), ("n_experts", ne), ("topk", tk), ("score_func", score_func), ("threads", threads)),
        ptr_bindings=(("X_i8", "in_edge", "0"), ("X_sc", "in_edge", "1"), ("W_i8", "in_edge", "2"), ("W_sc", "in_edge", "3"), ("bias", "in_edge", "4"), ("topk_indices", "out_edge", "0"), ("topk_weights", "out_edge", "1")),
    )


def emit_sm120_engram_qk_gate_blk64_i8_cuda(
    *,
    dim: int = 5120,
    hc_mult: int = 4,
    eps: float = 1e-20,
    qk_weight_mode: Literal["f32", "bf16"] = "f32",
    kv_mode: Literal["i8", "blk64_i8"] = "i8",
    kernel_name: str | None = None,
) -> Sm120JitKernelSource:
    """Emit SM 120 Engram QK-gate kernel: INT8/blk64-INT8 wkv + block-64 INT8 h -> updated block-64 INT8 h (in-place safe, 0 I2F/F2I/BF16)."""
    d_val = int(dim)
    hc = int(hc_mult)
    if d_val <= 0 or (d_val % 64) != 0:
        raise ValueError(f"dim must be a positive multiple of 64, got {dim}")
    if hc < 1 or hc > 8:
        raise ValueError(f"hc_mult must be in [1, 8], got {hc_mult}")
    if float(eps) < 0.0:
        raise ValueError(f"eps must be >= 0, got {eps}")
    if qk_weight_mode not in ("f32", "bf16"):
        raise ValueError(f"Unsupported qk_weight_mode={qk_weight_mode!r}; expected 'f32' or 'bf16'")
    if kv_mode not in ("i8", "blk64_i8"):
        raise ValueError(f"Unsupported kv_mode={kv_mode!r}; expected 'i8' or 'blk64_i8'")

    threads = 128
    n_blk64 = d_val // 64
    kv_tag = "_kvblk64" if kv_mode == "blk64_i8" else ""
    kname = _sanitize_ident(kernel_name or f"sm120_engram_qk_gate_blk64_i8_d{d_val}_hc{hc}_{qk_weight_mode}{kv_tag}")
    w_cty = "float" if qk_weight_mode == "f32" else "uint16_t"
    w_load = (lambda expr: expr) if qk_weight_mode == "f32" else (lambda expr: f"bf16_to_f32({expr})")
    kv_sc_param = (
        ("const uint8_t* __restrict__ kv_sc", "kv_sc", "ptr")
        if kv_mode == "blk64_i8"
        else ("const float* __restrict__ kv_sc", "kv_sc", "ptr")
    )

    params = [
        ("const int8_t* __restrict__ kv_i8", "kv_i8", "ptr"),
        kv_sc_param,
        ("const int8_t* __restrict__ h_q_in", "h_q_in", "ptr"),
        ("const uint8_t* __restrict__ h_s_in", "h_s_in", "ptr"),
        (f"const {w_cty}* __restrict__ qk_weight", "qk_weight", "ptr"),
        ("int8_t* __restrict__ h_q_out", "h_q_out", "ptr"),
        ("uint8_t* __restrict__ h_s_out", "h_s_out", "ptr"),
        ("int32_t rows", "rows", "i32"),
        ("uint32_t prng_seed", "prng_seed", "u32"),
    ]
    if kv_mode == "blk64_i8":
        kv_sc_setup = [
            "    const int64_t kv_sc_row_off = static_cast<int64_t>(row) * ((HC + 1) * N_BLK64);",
            "    const int64_t key_sc_off = kv_sc_row_off + static_cast<int64_t>(j) * N_BLK64;",
            "    const int64_t val_sc_off = kv_sc_row_off + static_cast<int64_t>(HC) * N_BLK64;",
        ]
        k_sc_decl = ["        const float s_k = sm120_swar_ue8m0_to_f32(kv_sc[key_sc_off + blk]);"]
        k_sc_sym = "s_k"
        gate_v_pre: list[str] = []
        gate_v_loop = ["        const float gate_v_sc = gate * sm120_swar_ue8m0_to_f32(kv_sc[val_sc_off + blk]);"]
    else:
        kv_sc_setup = ["    const float s_kv = kv_sc[row];"]
        k_sc_decl = []
        k_sc_sym = "s_kv"
        gate_v_pre = ["    const float gate_v_sc = gate * s_kv;"]
        gate_v_loop = []

    body = [
        f"    constexpr int32_t DIM = {d_val}, HC = {hc}, N_BLK64 = {n_blk64};",
        f"    constexpr float INV_D = {_fmt_f32(1.0 / float(d_val))}, INV_SQRT_D = {_fmt_f32(float(d_val) ** -0.5)}, EPS = {_fmt_f32(float(eps))};",
        "    __shared__ float sm_red[4];",
        "    const int32_t j = static_cast<int32_t>(blockIdx.x), row = static_cast<int32_t>(blockIdx.y);",
        "    if (j >= HC || row >= rows) return;",
        "    const int32_t tid = static_cast<int32_t>(threadIdx.x), warp = tid >> 5, lane = tid & 31;",
        "    const int64_t kv_row_off = static_cast<int64_t>(row) * ((HC + 1) * DIM);",
        "    const int64_t key_off = kv_row_off + static_cast<int64_t>(j) * DIM;",
        "    const int64_t val_off = kv_row_off + static_cast<int64_t>(HC) * DIM;",
        "    const int64_t hq_off = (static_cast<int64_t>(row) * HC + j) * DIM;",
        "    const int64_t hs_off = (static_cast<int64_t>(row) * HC + j) * N_BLK64;",
        "    const int64_t w_off = static_cast<int64_t>(j) * DIM;",
        *kv_sc_setup,
        "    float loc_h_ss = 0.0f, loc_k_ss = 0.0f, loc_dot = 0.0f;",
        "    for (int32_t blk = warp; blk < N_BLK64; blk += 4) {",
        "        const float s_h = sm120_swar_ue8m0_to_f32(h_s_in[hs_off + blk]);",
        *k_sc_decl,
        "        const int32_t c0 = (blk << 6) + (lane << 1), c1 = c0 + 1;",
        "        const float hf0 = sm120_i22_to_f32_no_i2f(static_cast<int32_t>(h_q_in[hq_off + c0])) * s_h;",
        "        const float hf1 = sm120_i22_to_f32_no_i2f(static_cast<int32_t>(h_q_in[hq_off + c1])) * s_h;",
        f"        const float kf0 = sm120_i22_to_f32_no_i2f(static_cast<int32_t>(kv_i8[key_off + c0])) * {k_sc_sym};",
        f"        const float kf1 = sm120_i22_to_f32_no_i2f(static_cast<int32_t>(kv_i8[key_off + c1])) * {k_sc_sym};",
        f"        const float w0 = {w_load('qk_weight[w_off + c0]')};",
        f"        const float w1 = {w_load('qk_weight[w_off + c1]')};",
        "        loc_h_ss = fmaf(hf0, hf0, fmaf(hf1, hf1, loc_h_ss));",
        "        loc_k_ss = fmaf(kf0, kf0, fmaf(kf1, kf1, loc_k_ss));",
        "        loc_dot = fmaf(hf0 * w0, kf0, fmaf(hf1 * w1, kf1, loc_dot));",
        "    }",
        "    const float tot_h_ss = sm120_block_reduce_sum<128>(loc_h_ss, sm_red);",
        "    const float tot_k_ss = sm120_block_reduce_sum<128>(loc_k_ss, sm_red);",
        "    const float tot_dot = sm120_block_reduce_sum<128>(loc_dot, sm_red);",
        "    const float rstd = sm120_swar_rsqrtf_no_cvt(fmaf(tot_h_ss, INV_D, EPS)) * sm120_swar_rsqrtf_no_cvt(fmaf(tot_k_ss, INV_D, EPS));",
        "    const float dot_v = tot_dot * rstd * INV_SQRT_D;",
        "    const float abs_dot = fmaxf(fabsf(dot_v), 1.0e-6f);",
        "    const float sgn_sqrt = (dot_v < 0.0f) ? -sm120_swar_sqrtf_no_cvt(abs_dot) : sm120_swar_sqrtf_no_cvt(abs_dot);",
        "    const float gate = sm120_swar_sigmoid_no_cvt(sgn_sqrt);",
        *gate_v_pre,
        "    const uint32_t rj_seed = sm120_swar_hash32(prng_seed ^ (static_cast<uint32_t>(row * HC + j) * 0x9E3779B9u));",
        "    for (int32_t blk = warp; blk < N_BLK64; blk += 4) {",
        "        const float s_h = sm120_swar_ue8m0_to_f32(h_s_in[hs_off + blk]);",
        *gate_v_loop,
        "        const int32_t c0 = (blk << 6) + (lane << 1), c1 = c0 + 1;",
        "        const float hf0 = sm120_i22_to_f32_no_i2f(static_cast<int32_t>(h_q_in[hq_off + c0])) * s_h;",
        "        const float hf1 = sm120_i22_to_f32_no_i2f(static_cast<int32_t>(h_q_in[hq_off + c1])) * s_h;",
        "        const float vq0 = sm120_i22_to_f32_no_i2f(static_cast<int32_t>(kv_i8[val_off + c0]));",
        "        const float vq1 = sm120_i22_to_f32_no_i2f(static_cast<int32_t>(kv_i8[val_off + c1]));",
        "        const float out0 = fmaf(gate_v_sc, vq0, hf0);",
        "        const float out1 = fmaf(gate_v_sc, vq1, hf1);",
        "        const float amax = warp_reduce_max(fmaxf(fabsf(out0), fabsf(out1)));",
        "        uint8_t exp_u8 = 0u; float inv_s = 0.0f;",
        "        sm120_swar_amax_to_ue8m0_inv(amax, exp_u8, inv_s);",
        "        const uint32_t h0 = sm120_swar_hash32(rj_seed ^ (static_cast<uint32_t>(blk * 32 + lane) * 0x85EBCA6Bu));",
        "        const uint32_t h1 = sm120_swar_hash32(h0 ^ 0xA5A5A5A5u);",
        "        h_q_out[hq_off + c0] = sm120_swar_f32_to_i8_opt_sr(out0 * inv_s, prng_seed, h0);",
        "        h_q_out[hq_off + c1] = sm120_swar_f32_to_i8_opt_sr(out1 * inv_s, prng_seed, h1);",
        "        if (lane == 0) h_s_out[hs_off + blk] = exp_u8;",
        "    }",
    ]
    return _emit_kernel(
        kernel_name=kname, params=params, body_stmts=body, program_kind="sm120_engram_qk_gate_blk64_i8",
        monoid_kind=MonoidKind.RMS_SQ_SUM, epilogue_ops=(), default_block=(threads, 1, 1), smem_bytes=0,
        features=("sm120_engram_qk_gate_blk64_i8", f"dim={d_val}", f"hc_mult={hc}", f"kv_mode={kv_mode}", "blk64_ue8m0", "inplace_safe", "zero_i2f", "zero_f2i"),
        stage_role=StageRole.POINTWISE, output_param_names=("h_q_out", "h_s_out"), weight_param_names=("qk_weight",),
        extra_helpers=(_SM120_SWAR_I8_HELPERS,), bf16=False,
        tile_config=(("dim", d_val), ("hc_mult", hc), ("kv_mode", kv_mode), ("threads", threads)),
        ptr_bindings=(("kv_i8", "in_edge", "0"), ("kv_sc", "in_edge", "1"), ("h_q_in", "in_edge", "2"), ("h_s_in", "in_edge", "3"), ("qk_weight", "in_edge", "4"), ("h_q_out", "out_edge", "0"), ("h_s_out", "out_edge", "1")),
    )


def emit_sm120_compressor_i8_cuda(
    *,
    dim: int = 5120,
    head_dim: int = 512,
    compress_ratio: int = 2,
    eps: float = 1e-20,
    weight_mode: Literal["bf16", "i8"] = "bf16",
    act_mode: Literal["i8", "blk64_i8"] = "i8",
    kernel_name: str | None = None,
) -> Sm120JitKernelSource:
    """Emit SM 120 INT8-wire KV compressor (wkv + gated softmax + RMSNorm + Q1.14 RoPE -> NVFP4 + optional pre-RoPE INT8 latent, 0 I2F/F2I/BF16)."""
    d_in = int(dim)
    d_out = int(head_dim)
    ratio = int(compress_ratio)
    if d_in <= 0 or (d_in % 4) != 0:
        raise ValueError(f"dim must be a positive multiple of 4, got {dim}")
    if act_mode not in ("i8", "blk64_i8"):
        raise ValueError(f"Unsupported act_mode={act_mode!r}; expected 'i8' or 'blk64_i8'")
    if act_mode == "blk64_i8" and (d_in % 64) != 0:
        raise ValueError(f"dim must be a positive multiple of 64 for act_mode='blk64_i8', got {dim}")
    if d_out <= 0 or (d_out % 16) != 0:
        raise ValueError(f"head_dim must be a positive multiple of 16, got {head_dim}")
    if ratio < 1 or ratio > 8:
        raise ValueError(f"compress_ratio must be in [1, 8], got {compress_ratio}")
    if float(eps) < 0.0:
        raise ValueError(f"eps must be >= 0, got {eps}")
    if weight_mode not in ("bf16", "i8"):
        raise ValueError(f"Unsupported weight_mode={weight_mode!r}; expected 'bf16' or 'i8'")

    threads = 256
    n_warps = threads // 32
    in_quads = d_in // 4
    in_blk64 = d_in // 64
    n_blk16 = d_out // 16
    n_steps = (n_blk16 + 31) // 32
    act_tag = "_blk64" if act_mode == "blk64_i8" else ""
    kname = _sanitize_ident(kernel_name or f"sm120_compressor_i8_d{d_in}_hd{d_out}_r{ratio}_{weight_mode}{act_tag}")

    gate_params: list[tuple[str, str, str]] = (
        [
            ("const int8_t* __restrict__ wgate_i8", "wgate_i8", "ptr"),
            ("const float* __restrict__ wgate_sc", "wgate_sc", "ptr"),
        ]
        if ratio > 1
        else []
    )
    if weight_mode == "bf16":
        norm_params: list[tuple[str, str, str]] = [("const uint16_t* __restrict__ norm_w", "norm_w", "ptr")]
        norm_w_l = "((norm_w != nullptr) ? bf16_to_f32(norm_w[d0 + l]) : 1.0f)"
    else:
        norm_params = [
            ("const int8_t* __restrict__ norm_w", "norm_w", "ptr"),
            ("float norm_w_sc", "norm_w_sc", "f32"),
        ]
        norm_w_l = "((norm_w != nullptr) ? (sm120_i22_to_f32_no_i2f(static_cast<int32_t>(norm_w[d0 + l])) * norm_w_sc) : 1.0f)"

    x_sc_param = (
        ("const uint8_t* __restrict__ x_sc", "x_sc", "ptr")
        if act_mode == "blk64_i8"
        else ("const float* __restrict__ x_sc", "x_sc", "ptr")
    )
    params: list[tuple[str, str, str]] = [
        ("const int8_t* __restrict__ x_i8", "x_i8", "ptr"),
        x_sc_param,
        ("const int8_t* __restrict__ wkv_i8", "wkv_i8", "ptr"),
        ("const float* __restrict__ wkv_sc", "wkv_sc", "ptr"),
        *gate_params,
        *norm_params,
        ("const int16_t* __restrict__ cos_i16", "cos_i16", "ptr"),
        ("const int16_t* __restrict__ sin_i16", "sin_i16", "ptr"),
        ("uint8_t* __restrict__ out_fp4", "out_fp4", "ptr"),
        ("uint8_t* __restrict__ out_sf", "out_sf", "ptr"),
        ("float* __restrict__ out_gscale", "out_gscale", "ptr"),
        ("int8_t* __restrict__ out_latent_i8", "out_latent_i8", "ptr"),
        ("float* __restrict__ out_latent_sc", "out_latent_sc", "ptr"),
        ("const int32_t* __restrict__ dst_slots", "dst_slots", "ptr"),
        ("int32_t n_blocks", "n_blocks", "i32"),
        ("int32_t seq_blocks", "seq_blocks", "i32"),
        ("int32_t rope_dim", "rope_dim", "i32"),
        ("uint32_t prng_seed", "prng_seed", "u32"),
    ]

    if act_mode == "blk64_i8":
        comp_sm_sc = [f"    constexpr int32_t IN_BLK64 = {in_blk64};", "    __shared__ float sm_x_sc[RATIO * IN_BLK64];"]
        comp_load_sc = [
            f"    for (int32_t b = tid; b < RATIO * IN_BLK64; b += {threads}) sm_x_sc[b] = sm120_swar_ue8m0_to_f32(x_sc[static_cast<int64_t>(blk) * (RATIO * IN_BLK64) + b]);",
        ]
        if ratio == 1:
            proj_body = [
                "    const int32_t half = lane >> 4, ql = lane & 15;",
                f"    for (int32_t d = warp; d < D_OUT; d += {n_warps}) {{",
                "        const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(wkv_i8 + static_cast<int64_t>(d) * D_IN);",
                "        float acc_f = 0.0f;",
                "        for (int32_t b64 = half; b64 < IN_BLK64; b64 += 2) {",
                "            const int32_t q = (b64 << 4) + ql;",
                "            const int32_t dv = sm120_swar_dp4a_s8(sm_x[q], w_u32[q], 0);",
                "            acc_f = fmaf(sm120_i22_to_f32_no_i2f(dv), sm_x_sc[b64], acc_f);",
                "        }",
                "        acc_f = warp_reduce_sum(acc_f);",
                "        if (lane == 0) sm_kv[d] = acc_f * wkv_sc[d];",
                "    }",
            ]
        else:
            proj_body = [
                "    const int32_t half = lane >> 4, ql = lane & 15;",
                f"    for (int32_t d = warp; d < D_OUT; d += {n_warps}) {{",
                "        const uint32_t* wkv_u32 = reinterpret_cast<const uint32_t*>(wkv_i8 + static_cast<int64_t>(d) * D_IN);",
                "        const uint32_t* wg_u32 = reinterpret_cast<const uint32_t*>(wgate_i8 + static_cast<int64_t>(d) * D_IN);",
                "        const float sc_kv_d = wkv_sc[d], sc_g_d = wgate_sc[d];",
                "        float kv_r[RATIO], sc_r[RATIO];",
                "        #pragma unroll",
                "        for (int r = 0; r < RATIO; ++r) {",
                "            float acc_kv = 0.0f, acc_g = 0.0f;",
                "            const uint32_t* xr = sm_x + r * IN_QUADS;",
                "            const float* xsr = sm_x_sc + r * IN_BLK64;",
                "            for (int32_t b64 = half; b64 < IN_BLK64; b64 += 2) {",
                "                const int32_t q = (b64 << 4) + ql;",
                "                const uint32_t xv = xr[q];",
                "                const float xs_b = xsr[b64];",
                "                acc_kv = fmaf(sm120_i22_to_f32_no_i2f(sm120_swar_dp4a_s8(xv, wkv_u32[q], 0)), xs_b, acc_kv);",
                "                acc_g = fmaf(sm120_i22_to_f32_no_i2f(sm120_swar_dp4a_s8(xv, wg_u32[q], 0)), xs_b, acc_g);",
                "            }",
                "            acc_kv = warp_reduce_sum(acc_kv);",
                "            acc_g = warp_reduce_sum(acc_g);",
                "            if (lane == 0) {",
                "                kv_r[r] = acc_kv * sc_kv_d;",
                "                sc_r[r] = acc_g * sc_g_d;",
                "            }",
                "        }",
                "        if (lane == 0) {",
                "            float smax = sc_r[0];",
                "            #pragma unroll",
                "            for (int r = 1; r < RATIO; ++r) smax = fmaxf(smax, sc_r[r]);",
                "            float wsum = 0.0f, num = 0.0f;",
                "            #pragma unroll",
                "            for (int r = 0; r < RATIO; ++r) {",
                "                const float wr = sm120_swar_expf_no_cvt(sc_r[r] - smax);",
                "                wsum += wr;",
                "                num = fmaf(wr, kv_r[r], num);",
                "            }",
                "            sm_kv[d] = (wsum > 0.0f) ? (num / wsum) : 0.0f;",
                "        }",
                "    }",
            ]
    elif ratio == 1:
        comp_sm_sc = []
        comp_load_sc = []
        proj_body = [
            f"    for (int32_t d = warp; d < D_OUT; d += {n_warps}) {{",
            "        const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(wkv_i8 + static_cast<int64_t>(d) * D_IN);",
            "        int32_t acc = 0;",
            "        for (int32_t q = lane; q < IN_QUADS; q += 32) {",
            "            acc = sm120_swar_dp4a_s8(sm_x[q], w_u32[q], acc);",
            "        }",
            "        acc = sm120_swar_warp_sum_i32(acc);",
            "        if (lane == 0) sm_kv[d] = sm120_i32_to_f32_no_i2f(acc) * (x_sc[blk] * wkv_sc[d]);",
            "    }",
        ]
    else:
        comp_sm_sc = []
        comp_load_sc = []
        proj_body = [
            f"    for (int32_t d = warp; d < D_OUT; d += {n_warps}) {{",
            "        const uint32_t* wkv_u32 = reinterpret_cast<const uint32_t*>(wkv_i8 + static_cast<int64_t>(d) * D_IN);",
            "        const uint32_t* wg_u32 = reinterpret_cast<const uint32_t*>(wgate_i8 + static_cast<int64_t>(d) * D_IN);",
            "        const float sc_kv_d = wkv_sc[d], sc_g_d = wgate_sc[d];",
            "        float kv_r[RATIO], sc_r[RATIO];",
            "        #pragma unroll",
            "        for (int r = 0; r < RATIO; ++r) {",
            "            int32_t acc_kv = 0, acc_g = 0;",
            "            const uint32_t* xr = sm_x + r * IN_QUADS;",
            "            for (int32_t q = lane; q < IN_QUADS; q += 32) {",
            "                const uint32_t xv = xr[q];",
            "                acc_kv = sm120_swar_dp4a_s8(xv, wkv_u32[q], acc_kv);",
            "                acc_g = sm120_swar_dp4a_s8(xv, wg_u32[q], acc_g);",
            "            }",
            "            acc_kv = sm120_swar_warp_sum_i32(acc_kv);",
            "            acc_g = sm120_swar_warp_sum_i32(acc_g);",
            "            if (lane == 0) {",
            "                const float xs = x_sc[static_cast<int64_t>(blk) * RATIO + r];",
            "                kv_r[r] = sm120_i32_to_f32_no_i2f(acc_kv) * (xs * sc_kv_d);",
            "                sc_r[r] = sm120_i32_to_f32_no_i2f(acc_g) * (xs * sc_g_d);",
            "            }",
            "        }",
            "        if (lane == 0) {",
            "            float smax = sc_r[0];",
            "            #pragma unroll",
            "            for (int r = 1; r < RATIO; ++r) smax = fmaxf(smax, sc_r[r]);",
            "            float wsum = 0.0f, num = 0.0f;",
            "            #pragma unroll",
            "            for (int r = 0; r < RATIO; ++r) {",
            "                const float wr = sm120_swar_expf_no_cvt(sc_r[r] - smax);",
            "                wsum += wr;",
            "                num = fmaf(wr, kv_r[r], num);",
            "            }",
            "            sm_kv[d] = (wsum > 0.0f) ? (num / wsum) : 0.0f;",
            "        }",
            "    }",
        ]

    body = [
        f"    constexpr int32_t D_IN = {d_in}, IN_QUADS = {in_quads}, D_OUT = {d_out}, D_HALF = {d_out // 2}, N_BLK16 = {n_blk16}, N_STEPS = {n_steps}, RATIO = {ratio};",
        f"    constexpr float INV_D_OUT = {_fmt_f32(1.0 / float(d_out))}, EPS = {_fmt_f32(float(eps))};",
        "    __shared__ uint32_t sm_x[RATIO * IN_QUADS];",
        *comp_sm_sc,
        "    __shared__ float sm_kv[D_OUT];",
        f"    __shared__ float sm_red[{n_warps}];",
        "    const int32_t blk = static_cast<int32_t>(blockIdx.x);",
        "    if (blk >= n_blocks) return;",
        "    const int64_t out_row = (dst_slots != nullptr) ? static_cast<int64_t>(dst_slots[blk]) : static_cast<int64_t>(blk);",
        "    if (out_row < 0) return;",
        "    const int32_t tid = static_cast<int32_t>(threadIdx.x), warp = tid >> 5, lane = tid & 31;",
        "    const uint32_t* x_blk_u32 = reinterpret_cast<const uint32_t*>(x_i8 + static_cast<int64_t>(blk) * (RATIO * D_IN));",
        f"    for (int32_t q = tid; q < RATIO * IN_QUADS; q += {threads}) sm_x[q] = x_blk_u32[q];",
        *comp_load_sc,
        "    __syncthreads();",
        *proj_body,
        "    __syncthreads();",
        "    float loc_ss = 0.0f;",
        f"    for (int32_t d = tid; d < D_OUT; d += {threads}) {{ const float v = sm_kv[d]; loc_ss = fmaf(v, v, loc_ss); }}",
        f"    const float tot_ss = sm120_block_reduce_sum<{threads}>(loc_ss, sm_red);",
        "    const float rstd = sm120_swar_rsqrtf_no_cvt(fmaf(tot_ss, INV_D_OUT, EPS));",
        "    const int32_t quad_id = tid >> 2, quad_lane = tid & 3;",
        "    float vals[N_STEPS * 4];",
        "    float loc_lat_amax = 0.0f;",
        "    if (tid < 128) {",
        "        #pragma unroll",
        "        for (int st = 0; st < N_STEPS; ++st) {",
        "            const int32_t b16 = quad_id + st * 32;",
        "            if (b16 < N_BLK16) {",
        "                const int32_t d0 = (b16 << 4) + (quad_lane << 2);",
        "                #pragma unroll",
        "                for (int l = 0; l < 4; ++l) {",
        f"                    const float v = sm_kv[d0 + l] * rstd * {norm_w_l};",
        "                    vals[st * 4 + l] = v;",
        "                    loc_lat_amax = fmaxf(loc_lat_amax, fabsf(v));",
        "                }",
        "            } else {",
        "                vals[st * 4 + 0] = 0.0f; vals[st * 4 + 1] = 0.0f; vals[st * 4 + 2] = 0.0f; vals[st * 4 + 3] = 0.0f;",
        "            }",
        "        }",
        "    }",
        "    if (out_latent_i8 != nullptr && out_latent_sc != nullptr) {",
        f"        const float lat_amax = sm120_block_reduce_max<{threads}>(loc_lat_amax, sm_red);",
        "        if (tid == 0) out_latent_sc[blk] = (lat_amax > 1e-12f) ? (lat_amax * (1.0f / 127.0f)) : 0.0f;",
        "        const float inv_lat = (lat_amax > 1e-12f) ? (127.0f / lat_amax) : 0.0f;",
        "        if (tid < 128) {",
        "            int8_t* lat_dst = out_latent_i8 + static_cast<int64_t>(blk) * D_OUT;",
        "            const uint32_t l_seed = sm120_swar_hash32(prng_seed ^ (static_cast<uint32_t>(blk) * 0x9E3779B9u));",
        "            #pragma unroll",
        "            for (int st = 0; st < N_STEPS; ++st) {",
        "                const int32_t b16 = quad_id + st * 32;",
        "                if (b16 < N_BLK16) {",
        "                    const int32_t d0 = (b16 << 4) + (quad_lane << 2);",
        "                    const uint32_t h0 = sm120_swar_hash32(l_seed ^ (static_cast<uint32_t>(d0) * 0x85EBCA6Bu));",
        "                    const uint32_t h1 = sm120_swar_hash32(h0 ^ 0xA5A5A5A5u);",
        "                    const uint32_t h2 = sm120_swar_hash32(h1 ^ 0x3C3C3C3Cu);",
        "                    const uint32_t h3 = sm120_swar_hash32(h2 ^ 0x69696969u);",
        "                    const uint32_t q0 = static_cast<uint8_t>(sm120_swar_f32_to_i8_opt_sr(vals[st * 4 + 0] * inv_lat, prng_seed, h0));",
        "                    const uint32_t q1 = static_cast<uint8_t>(sm120_swar_f32_to_i8_opt_sr(vals[st * 4 + 1] * inv_lat, prng_seed, h1));",
        "                    const uint32_t q2 = static_cast<uint8_t>(sm120_swar_f32_to_i8_opt_sr(vals[st * 4 + 2] * inv_lat, prng_seed, h2));",
        "                    const uint32_t q3 = static_cast<uint8_t>(sm120_swar_f32_to_i8_opt_sr(vals[st * 4 + 3] * inv_lat, prng_seed, h3));",
        "                    *reinterpret_cast<uint32_t*>(lat_dst + d0) = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);",
        "                }",
        "            }",
        "        }",
        "    }",
        "    const int32_t rope_start = D_OUT - rope_dim;",
        "    const int32_t pos_b = (seq_blocks > 0) ? (blk % seq_blocks) : blk;",
        "    const int32_t r_pairs = rope_dim >> 1;",
        "    const bool has_rope = (cos_i16 != nullptr && sin_i16 != nullptr && rope_dim > 0);",
        "    const int16_t* cos_row = has_rope ? (cos_i16 + static_cast<int64_t>(pos_b) * r_pairs) : nullptr;",
        "    const int16_t* sin_row = has_rope ? (sin_i16 + static_cast<int64_t>(pos_b) * r_pairs) : nullptr;",
        "    float loc_amax = 0.0f;",
        "    if (tid < 128) {",
        "        #pragma unroll",
        "        for (int st = 0; st < N_STEPS; ++st) {",
        "            const int32_t b16 = quad_id + st * 32;",
        "            if (b16 < N_BLK16) {",
        "                const int32_t d0 = (b16 << 4) + (quad_lane << 2);",
        "                if (has_rope) {",
        "                    if (d0 >= rope_start) {",
        "                        const int32_t p0 = (d0 - rope_start) >> 1;",
        "                        const float c0 = sm120_swar_q14_to_f32(cos_row[p0]), s0 = sm120_swar_q14_to_f32(sin_row[p0]);",
        "                        const float r0 = vals[st * 4 + 0], i0 = vals[st * 4 + 1];",
        "                        vals[st * 4 + 0] = fmaf(r0, c0, -i0 * s0);",
        "                        vals[st * 4 + 1] = fmaf(r0, s0, i0 * c0);",
        "                    }",
        "                    if (d0 + 2 >= rope_start) {",
        "                        const int32_t p1 = ((d0 + 2) - rope_start) >> 1;",
        "                        const float c1 = sm120_swar_q14_to_f32(cos_row[p1]), s1 = sm120_swar_q14_to_f32(sin_row[p1]);",
        "                        const float r1 = vals[st * 4 + 2], i1 = vals[st * 4 + 3];",
        "                        vals[st * 4 + 2] = fmaf(r1, c1, -i1 * s1);",
        "                        vals[st * 4 + 3] = fmaf(r1, s1, i1 * c1);",
        "                    }",
        "                }",
        "                loc_amax = fmaxf(loc_amax, fmaxf(fmaxf(fabsf(vals[st * 4 + 0]), fabsf(vals[st * 4 + 1])), fmaxf(fabsf(vals[st * 4 + 2]), fabsf(vals[st * 4 + 3]))));",
        "            }",
        "        }",
        "    }",
        f"    const float row_amax = sm120_block_reduce_max<{threads}>(loc_amax, sm_red);",
        "    const float gscale = (row_amax > 1e-12f) ? (row_amax * (1.0f / (448.0f * 6.0f))) : 0.0f;",
        "    const float inv_gscale = (row_amax > 1e-12f) ? ((448.0f * 6.0f) / row_amax) : 0.0f;",
        "    if (tid == 0) out_gscale[out_row] = gscale;",
        "    if (tid < 128) {",
        "        uint8_t* row_fp4 = out_fp4 + out_row * D_HALF;",
        "        uint8_t* row_sf = out_sf + out_row * N_BLK16;",
        "        #pragma unroll",
        "        for (int st = 0; st < N_STEPS; ++st) {",
        "            const int32_t b16 = quad_id + st * 32;",
        "            if (b16 < N_BLK16) {",
        "                const int32_t d0 = (b16 << 4) + (quad_lane << 2);",
        "                const float v0 = vals[st * 4 + 0], v1 = vals[st * 4 + 1], v2 = vals[st * 4 + 2], v3 = vals[st * 4 + 3];",
        "                const float qmax = sm120_quad_reduce_max(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));",
        "                const float raw_sf = qmax * (1.0f / 6.0f) * inv_gscale;",
        "                uint8_t dummy_sgn = 0u;",
        "                const uint8_t sf_u8 = (qmax > 0.0f && inv_gscale > 0.0f) ? sm120_f32_bits_to_ue4m3_signed(__float_as_uint(raw_sf), 0u, dummy_sgn) : static_cast<uint8_t>(0u);",
        "                const float sf_f = ue4m3_to_f32_u(sf_u8);",
        "                const float inv_blk = (sf_f > 0.0f && gscale > 0.0f) ? (1.0f / (sf_f * gscale)) : 0.0f;",
        "                row_fp4[(d0 >> 1) + 0] = pack_e2m1x2_rn(v0 * inv_blk, v1 * inv_blk);",
        "                row_fp4[(d0 >> 1) + 1] = pack_e2m1x2_rn(v2 * inv_blk, v3 * inv_blk);",
        "                if (quad_lane == 0) row_sf[b16] = sf_u8;",
        "            }",
        "        }",
        "    }",
    ]
    return _emit_kernel(
        kernel_name=kname, params=params, body_stmts=body, program_kind="sm120_compressor_i8",
        monoid_kind=MonoidKind.RMS_SQ_SUM, epilogue_ops=(), default_block=(threads, 1, 1), smem_bytes=0,
        features=("sm120_compressor_i8", f"dim={d_in}", f"head_dim={d_out}", f"ratio={ratio}", "q14_rope", "nvfp4_out", "zero_i2f", "zero_f2i"),
        stage_role=StageRole.RMS_NORM, output_param_names=("out_fp4", "out_sf", "out_gscale"), weight_param_names=("wkv_i8", "norm_w"),
        extra_helpers=(_SM120_SWAR_I8_HELPERS,), bf16=False,
        tile_config=(("dim", d_in), ("head_dim", d_out), ("compress_ratio", ratio), ("threads", threads)),
        ptr_bindings=(("x_i8", "in_edge", "0"), ("x_sc", "in_edge", "1"), ("wkv_i8", "in_edge", "2"), ("wkv_sc", "in_edge", "3"), ("out_fp4", "out_edge", "0"), ("out_sf", "out_edge", "1"), ("out_gscale", "out_edge", "2")),
    )


def emit_sm120_indexer_i8_cuda(
    *,
    n_heads: int = 32,
    head_dim: int = 128,
    fuse_weights_proj: bool = False,
    x_dim: int = 5120,
    x_act_mode: Literal["i8", "blk64_i8"] = "i8",
    kernel_name: str | None = None,
) -> Sm120JitKernelSource:
    """Emit SM 120 INT8 sparse indexer (q_i8 . index_k_i8 + integer SWAR ReLU + exact 8-pass radix top-k & optional candidate blocks, 0 I2F/F2I/BF16)."""
    nh = int(n_heads)
    hd = int(head_dim)
    xd = int(x_dim)
    if nh < 1 or nh > 128:
        raise ValueError(f"n_heads must be in [1, 128], got {n_heads}")
    if hd <= 0 or (hd % 4) != 0:
        raise ValueError(f"head_dim must be a positive multiple of 4, got {head_dim}")
    if x_act_mode not in ("i8", "blk64_i8"):
        raise ValueError(f"Unsupported x_act_mode={x_act_mode!r}; expected 'i8' or 'blk64_i8'")
    if fuse_weights_proj and (xd <= 0 or (xd % 4) != 0):
        raise ValueError(f"x_dim must be a positive multiple of 4 when fuse_weights_proj=True, got {x_dim}")
    if fuse_weights_proj and x_act_mode == "blk64_i8" and (xd % 64) != 0:
        raise ValueError(f"x_dim must be a positive multiple of 64 for x_act_mode='blk64_i8', got {x_dim}")

    threads = 256
    n_warps = threads // 32
    hd_quads = hd // 4
    h_steps = (nh + 31) // 32
    f_tag = f"_fwp{xd}{'_blk64' if x_act_mode == 'blk64_i8' else ''}" if fuse_weights_proj else ""
    kname = _sanitize_ident(kernel_name or f"sm120_indexer_i8_h{nh}_d{hd}{f_tag}")

    x_sc_param = (
        ("const uint8_t* __restrict__ x_sc", "x_sc", "ptr")
        if x_act_mode == "blk64_i8"
        else ("const float* __restrict__ x_sc", "x_sc", "ptr")
    )
    weight_params: list[tuple[str, str, str]] = (
        [
            ("const int8_t* __restrict__ x_i8", "x_i8", "ptr"),
            x_sc_param,
            ("const int8_t* __restrict__ wp_i8", "wp_i8", "ptr"),
            ("const float* __restrict__ wp_sc", "wp_sc", "ptr"),
            ("float weight_scale", "weight_scale", "f32"),
        ]
        if fuse_weights_proj
        else [("const float* __restrict__ weights_f32", "weights_f32", "ptr")]
    )
    params: list[tuple[str, str, str]] = [
        ("const int8_t* __restrict__ q_i8", "q_i8", "ptr"),
        ("const float* __restrict__ q_sc", "q_sc", "ptr"),
        ("const int8_t* __restrict__ k_i8", "k_i8", "ptr"),
        ("const float* __restrict__ k_sc", "k_sc", "ptr"),
        *weight_params,
        ("const uint8_t* __restrict__ cand_mask", "cand_mask", "ptr"),
        ("const int32_t* __restrict__ compress_lens", "compress_lens", "ptr"),
        ("float* __restrict__ scores_ws", "scores_ws", "ptr"),
        ("int32_t* __restrict__ topk_idxs_out", "topk_idxs_out", "ptr"),
        ("uint8_t* __restrict__ cand_out", "cand_out", "ptr"),
        ("int32_t B", "B", "i32"),
        ("int32_t S", "S", "i32"),
        ("int32_t N_k", "N_k", "i32"),
        ("int32_t topk", "topk", "i32"),
        ("int32_t idx_offset", "idx_offset", "i32"),
        ("int32_t cand_topk_blocks", "cand_topk_blocks", "i32"),
        ("int32_t cand_block_size", "cand_block_size", "i32"),
    ]

    if fuse_weights_proj and x_act_mode == "blk64_i8":
        wp_setup = [
            f"    constexpr int32_t X_DIM = {xd}, X_BLK64 = {xd // 64};",
            "    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x_i8 + tok * X_DIM);",
            "    const uint8_t* x_sc_row = x_sc + tok * X_BLK64;",
            "    const int32_t half = lane >> 4, ql = lane & 15;",
            f"    for (int32_t h = warp; h < H; h += {n_warps}) {{",
            "        const uint32_t* wp_u32 = reinterpret_cast<const uint32_t*>(wp_i8 + static_cast<int64_t>(h) * X_DIM);",
            "        float acc_f = 0.0f;",
            "        for (int32_t b64 = half; b64 < X_BLK64; b64 += 2) {",
            "            const int32_t q = (b64 << 4) + ql;",
            "            const int32_t dv = sm120_swar_dp4a_s8(x_u32[q], wp_u32[q], 0);",
            "            acc_f = fmaf(sm120_i22_to_f32_no_i2f(dv), sm120_swar_ue8m0_to_f32(x_sc_row[b64]), acc_f);",
            "        }",
            "        acc_f = warp_reduce_sum(acc_f);",
            "        if (lane == 0) sm_eff_w[h] = acc_f * (weight_scale * wp_sc[h]) * q_sc[tok * H + h];",
            "    }",
        ]
    elif fuse_weights_proj:
        wp_setup = [
            f"    constexpr int32_t X_DIM = {xd}, X_QUADS = {xd // 4};",
            "    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x_i8 + tok * X_DIM);",
            "    const float xs_w = x_sc[tok] * weight_scale;",
            f"    for (int32_t h = warp; h < H; h += {n_warps}) {{",
            "        const uint32_t* wp_u32 = reinterpret_cast<const uint32_t*>(wp_i8 + static_cast<int64_t>(h) * X_DIM);",
            "        int32_t acc = 0;",
            "        for (int32_t q = lane; q < X_QUADS; q += 32) acc = sm120_swar_dp4a_s8(x_u32[q], wp_u32[q], acc);",
            "        acc = sm120_swar_warp_sum_i32(acc);",
            "        if (lane == 0) sm_eff_w[h] = sm120_i32_to_f32_no_i2f(acc) * (xs_w * wp_sc[h]) * q_sc[tok * H + h];",
            "    }",
        ]
    else:
        wp_setup = [
            f"    for (int32_t h = tid; h < H; h += {threads}) {{",
            "        sm_eff_w[h] = weights_f32[tok * H + h] * q_sc[tok * H + h];",
            "    }",
        ]

    body = [
        f"    constexpr int32_t H = {nh}, D = {hd}, D_QUADS = {hd_quads}, Q_STRIDE = {hd_quads + 1}, H_STEPS = {h_steps};",
        "    __shared__ uint32_t sm_q[H * Q_STRIDE];",
        f"    __shared__ uint32_t sm_k[{n_warps} * D_QUADS];",
        "    __shared__ float sm_eff_w[H];",
        "    __shared__ uint32_t sm_hist[16];",
        f"    __shared__ uint32_t sm_warp_cnt[{n_warps}];",
        "    __shared__ uint32_t sm_prefix;",
        "    __shared__ int32_t sm_rem_k;",
        "    const int32_t s = static_cast<int32_t>(blockIdx.x), b = static_cast<int32_t>(blockIdx.y);",
        "    if (s >= S || b >= B) return;",
        "    const int32_t tid = static_cast<int32_t>(threadIdx.x), warp = tid >> 5, lane = tid & 31;",
        "    const int64_t tok = static_cast<int64_t>(b) * S + s;",
        "    const int32_t comp_len_row = (compress_lens != nullptr) ? compress_lens[tok] : N_k;",
        "    const int32_t k_eff = (topk < N_k) ? topk : N_k;",
        "    int32_t* out_idx_row = topk_idxs_out + tok * topk;",
        "    if (N_k <= 0) {",
        f"        for (int32_t i = tid; i < topk; i += {threads}) out_idx_row[i] = -1;",
        "        return;",
        "    }",
        "    const uint32_t* q_u32 = reinterpret_cast<const uint32_t*>(q_i8 + tok * (H * D));",
        f"    for (int32_t idx = tid; idx < H * D_QUADS; idx += {threads}) {{",
        "        const int32_t h = idx / D_QUADS;",
        "        const int32_t j = idx - h * D_QUADS;",
        "        sm_q[h * Q_STRIDE + j] = q_u32[idx];",
        "    }",
        *wp_setup,
        "    __syncthreads();",
        "    float* row_scores = scores_ws + tok * N_k;",
        "    const uint8_t* row_cmask = (cand_mask != nullptr) ? (cand_mask + tok * N_k) : nullptr;",
        "    const int64_t k_b_off = static_cast<int64_t>(b) * N_k;",
        f"    for (int32_t t = warp; t < N_k; t += {n_warps}) {{",
        "        const bool valid_t = (t < comp_len_row) && (row_cmask == nullptr || row_cmask[t] != 0u);",
        "        if (!valid_t) {",
        "            if (lane == 0) row_scores[t] = -__uint_as_float(0x7F800000u);",
        "            continue;",
        "        }",
        "        const uint32_t* kt_u32 = reinterpret_cast<const uint32_t*>(k_i8 + (k_b_off + t) * D);",
        "        uint32_t* sk = sm_k + warp * D_QUADS;",
        "        for (int32_t j = lane; j < D_QUADS; j += 32) sk[j] = kt_u32[j];",
        "        __syncwarp();",
        "        float lane_sum = 0.0f;",
        "        #pragma unroll",
        "        for (int hs = 0; hs < H_STEPS; ++hs) {",
        "            const int32_t h = hs * 32 + lane;",
        "            if (h < H) {",
        "                int32_t acc = 0;",
        "                const uint32_t* qh = sm_q + h * Q_STRIDE;",
        "                #pragma unroll",
        "                for (int32_t j = 0; j < D_QUADS; ++j) acc = sm120_swar_dp4a_s8(qh[j], sk[j], acc);",
        "                const int32_t acc_pos = (acc > 0) ? acc : 0;",
        "                lane_sum = fmaf(sm120_i32_to_f32_no_i2f(acc_pos), sm_eff_w[h], lane_sum);",
        "            }",
        "        }",
        "        const float total = warp_reduce_sum(lane_sum) * k_sc[k_b_off + t];",
        "        if (lane == 0) row_scores[t] = total;",
        "    }",
        "    __syncthreads();",
        "    if (cand_out != nullptr && cand_block_size > 0 && cand_topk_blocks > 0) {",
        "        const int32_t num_blks = (N_k + cand_block_size - 1) / cand_block_size;",
        "        const int32_t b_topk = (cand_topk_blocks < num_blks) ? cand_topk_blocks : num_blks;",
        "        const int32_t last_blk = (comp_len_row > 0) ? ((comp_len_row - 1) / cand_block_size) : -1;",
        "        uint8_t* row_cout = cand_out + tok * N_k;",
        "        uint32_t b_prefix = 0u;",
        "        int32_t b_rem = b_topk;",
        "        for (int pass = 0; pass < 8; ++pass) {",
        "            const uint32_t shift = 28u - static_cast<uint32_t>(pass) * 4u;",
        "            const uint32_t pmask = (pass == 0) ? 0u : (~0u << (shift + 4u));",
        "            if (tid < 16) sm_hist[tid] = 0u;",
        "            __syncthreads();",
        f"            for (int32_t bk = tid; bk < num_blks; bk += {threads}) {{",
        "                float bs = -__uint_as_float(0x7F800000u);",
        "                if (bk == last_blk) { bs = __uint_as_float(0x7F800000u); }",
        "                else {",
        "                    const int32_t t0 = bk * cand_block_size;",
        "                    const int32_t t1 = (t0 + cand_block_size < N_k) ? (t0 + cand_block_size) : N_k;",
        "                    for (int32_t t = t0; t < t1; ++t) bs = fmaxf(bs, row_scores[t]);",
        "                }",
        "                const uint32_t key = sm120_swar_f32_to_ord_u32(bs);",
        "                if ((key & pmask) == b_prefix) atomicAdd(&sm_hist[(key >> shift) & 0xFu], 1u);",
        "            }",
        "            __syncthreads();",
        "            if (tid == 0) {",
        "                int32_t r = b_rem; uint32_t p = b_prefix;",
        "                for (int nb = 15; nb >= 0; --nb) {",
        "                    const int32_t cnt = static_cast<int32_t>(sm_hist[nb]);",
        "                    if (cnt >= r) { p |= (static_cast<uint32_t>(nb) << shift); break; }",
        "                    r -= cnt;",
        "                }",
        "                sm_prefix = p; sm_rem_k = r;",
        "            }",
        "            __syncthreads();",
        "            b_prefix = sm_prefix; b_rem = sm_rem_k;",
        "        }",
        "        const uint32_t neg_inf_key = sm120_swar_f32_to_ord_u32(-__uint_as_float(0x7F800000u));",
        "        int32_t prev_ties = 0;",
        f"        for (int32_t bk0 = 0; bk0 < num_blks; bk0 += {threads}) {{",
        "            const int32_t bk = bk0 + tid;",
        "            bool is_gt = false, is_eq = false, valid_bs = false;",
        "            if (bk < num_blks) {",
        "                float bs = -__uint_as_float(0x7F800000u);",
        "                if (bk == last_blk) { bs = __uint_as_float(0x7F800000u); }",
        "                else {",
        "                    const int32_t t0 = bk * cand_block_size;",
        "                    const int32_t t1 = (t0 + cand_block_size < N_k) ? (t0 + cand_block_size) : N_k;",
        "                    for (int32_t t = t0; t < t1; ++t) bs = fmaxf(bs, row_scores[t]);",
        "                }",
        "                const uint32_t key = sm120_swar_f32_to_ord_u32(bs);",
        "                valid_bs = (key > neg_inf_key);",
        "                is_gt = valid_bs && (key > b_prefix);",
        "                is_eq = valid_bs && (key == b_prefix);",
        "            }",
        "            const uint32_t eq_mask = __ballot_sync(0xFFFFFFFFu, is_eq);",
        "            const uint32_t eq_lane_rank = static_cast<uint32_t>(__popc(eq_mask & ((1u << lane) - 1u)));",
        "            if (lane == 0) sm_warp_cnt[warp] = static_cast<uint32_t>(__popc(eq_mask));",
        "            __syncthreads();",
        "            uint32_t eq_w_off = 0u, tot_eq_chunk = 0u;",
        f"            for (int w = 0; w < {n_warps}; ++w) {{ if (w < warp) eq_w_off += sm_warp_cnt[w]; tot_eq_chunk += sm_warp_cnt[w]; }}",
        "            const bool keep = is_gt || (is_eq && (prev_ties + static_cast<int32_t>(eq_w_off + eq_lane_rank) < b_rem));",
        "            if (bk < num_blks) {",
        "                const int32_t t0 = bk * cand_block_size;",
        "                const int32_t t1 = (t0 + cand_block_size < N_k) ? (t0 + cand_block_size) : N_k;",
        "                for (int32_t t = t0; t < t1; ++t) row_cout[t] = keep ? static_cast<uint8_t>(1u) : static_cast<uint8_t>(0u);",
        "            }",
        "            prev_ties += static_cast<int32_t>(tot_eq_chunk);",
        "            __syncthreads();",
        "        }",
        "    }",
        "    if (k_eff <= 0) {",
        f"        for (int32_t i = tid; i < topk; i += {threads}) out_idx_row[i] = -1;",
        "        return;",
        "    }",
        "    if (N_k <= topk) {",
        f"        for (int32_t t = tid; t < topk; t += {threads}) {{",
        "            out_idx_row[t] = (t < N_k && t < comp_len_row) ? (t + idx_offset) : -1;",
        "        }",
        "        return;",
        "    }",
        "    uint32_t prefix = 0u;",
        "    int32_t rem_k = k_eff;",
        "    for (int pass = 0; pass < 8; ++pass) {",
        "        const uint32_t shift = 28u - static_cast<uint32_t>(pass) * 4u;",
        "        const uint32_t pmask = (pass == 0) ? 0u : (~0u << (shift + 4u));",
        "        if (tid < 16) sm_hist[tid] = 0u;",
        "        __syncthreads();",
        f"        for (int32_t t = tid; t < N_k; t += {threads}) {{",
        "            const uint32_t key = sm120_swar_f32_to_ord_u32(row_scores[t]);",
        "            if ((key & pmask) == prefix) atomicAdd(&sm_hist[(key >> shift) & 0xFu], 1u);",
        "        }",
        "        __syncthreads();",
        "        if (tid == 0) {",
        "            int32_t r = rem_k; uint32_t p = prefix;",
        "            for (int nb = 15; nb >= 0; --nb) {",
        "                const int32_t cnt = static_cast<int32_t>(sm_hist[nb]);",
        "                if (cnt >= r) { p |= (static_cast<uint32_t>(nb) << shift); break; }",
        "                r -= cnt;",
        "            }",
        "            sm_prefix = p; sm_rem_k = r;",
        "        }",
        "        __syncthreads();",
        "        prefix = sm_prefix; rem_k = sm_rem_k;",
        "    }",
        "    int32_t prev_ties = 0, prev_out = 0;",
        f"    for (int32_t t0 = 0; t0 < N_k; t0 += {threads}) {{",
        "        const int32_t t = t0 + tid;",
        "        bool is_gt = false, is_eq = false;",
        "        if (t < N_k) {",
        "            const uint32_t key = sm120_swar_f32_to_ord_u32(row_scores[t]);",
        "            is_gt = (key > prefix);",
        "            is_eq = (key == prefix);",
        "        }",
        "        const uint32_t eq_mask = __ballot_sync(0xFFFFFFFFu, is_eq);",
        "        const uint32_t eq_lane_rank = static_cast<uint32_t>(__popc(eq_mask & ((1u << lane) - 1u)));",
        "        if (lane == 0) sm_warp_cnt[warp] = static_cast<uint32_t>(__popc(eq_mask));",
        "        __syncthreads();",
        "        uint32_t eq_w_off = 0u, tot_eq = 0u;",
        f"        for (int w = 0; w < {n_warps}; ++w) {{ if (w < warp) eq_w_off += sm_warp_cnt[w]; tot_eq += sm_warp_cnt[w]; }}",
        "        __syncthreads();",
        "        const bool take = is_gt || (is_eq && (prev_ties + static_cast<int32_t>(eq_w_off + eq_lane_rank) < rem_k));",
        "        const uint32_t tk_mask = __ballot_sync(0xFFFFFFFFu, take);",
        "        const uint32_t tk_lane_rank = static_cast<uint32_t>(__popc(tk_mask & ((1u << lane) - 1u)));",
        "        if (lane == 0) sm_warp_cnt[warp] = static_cast<uint32_t>(__popc(tk_mask));",
        "        __syncthreads();",
        "        uint32_t tk_w_off = 0u, tot_tk = 0u;",
        f"        for (int w = 0; w < {n_warps}; ++w) {{ if (w < warp) tk_w_off += sm_warp_cnt[w]; tot_tk += sm_warp_cnt[w]; }}",
        "        const int32_t out_pos = prev_out + static_cast<int32_t>(tk_w_off + tk_lane_rank);",
        "        if (take && out_pos < k_eff) {",
        "            out_idx_row[out_pos] = (t < comp_len_row) ? (t + idx_offset) : -1;",
        "        }",
        "        prev_ties += static_cast<int32_t>(tot_eq);",
        "        prev_out += static_cast<int32_t>(tot_tk);",
        "        __syncthreads();",
        "    }",
        f"    for (int32_t i = k_eff + tid; i < topk; i += {threads}) out_idx_row[i] = -1;",
    ]
    return _emit_kernel(
        kernel_name=kname, params=params, body_stmts=body, program_kind="sm120_indexer_i8",
        monoid_kind=MonoidKind.C0_MAX, epilogue_ops=(), default_block=(threads, 1, 1), smem_bytes=0,
        features=("sm120_indexer_i8", f"n_heads={nh}", f"head_dim={hd}", "dp4a", "swar_relu", "radix_topk", "zero_i2f", "zero_f2i"),
        stage_role=StageRole.ROW_REDUCE, output_param_names=("topk_idxs_out",),
        extra_helpers=(_SM120_SWAR_I8_HELPERS,), bf16=False,
        tile_config=(("n_heads", nh), ("head_dim", hd), ("fuse_weights_proj", fuse_weights_proj), ("threads", threads)),
        ptr_bindings=(("q_i8", "in_edge", "0"), ("q_sc", "in_edge", "1"), ("k_i8", "in_edge", "2"), ("k_sc", "in_edge", "3"), ("topk_idxs_out", "out_edge", "0")),
    )


def emit_sm120_gumbel_max_i32_cuda(
    *,
    kernel_name: str | None = None,
) -> Sm120JitKernelSource:
    """Emit SM 120 int32-logits argmax / mantissa-form FFMA Gumbel-Max sampler -> int32 token ID (0 I2F/F2I/BF16)."""
    n_warps = 8
    threads = n_warps * _SM120_WARP_SIZE
    kname = _sanitize_ident(kernel_name or "sm120_gumbel_max_i32")
    params = [
        ("const int32_t* __restrict__ logits_i32", "logits_i32", "ptr"),
        ("const float* __restrict__ logit_scale", "logit_scale", "ptr"),
        ("int32_t* __restrict__ out_token_id", "out_token_id", "ptr"),
        ("int32_t rows", "rows", "i32"),
        ("int32_t vocab_size", "vocab_size", "i32"),
        ("float temperature", "temperature", "f32"),
        ("uint32_t prng_seed", "prng_seed", "u32"),
    ]
    body = [
        f"    __shared__ int32_t sm_ival[{n_warps}];",
        f"    __shared__ float sm_fval[{n_warps}];",
        f"    __shared__ int32_t sm_id[{n_warps}];",
        "    const int32_t row = static_cast<int32_t>(blockIdx.x);",
        "    if (row >= rows || vocab_size <= 0) return;",
        "    const int32_t tid = static_cast<int32_t>(threadIdx.x), warp = tid >> 5, lane = tid & 31;",
        "    const int64_t row_off = static_cast<int64_t>(row) * vocab_size;",
        "    const uint32_t t_bits = __float_as_uint(temperature);",
        "    const bool is_greedy = ((t_bits & 0x80000000u) != 0u) || ((t_bits & 0x7FFFFFFFu) == 0u);",
        "    const float sc_row = (logit_scale != nullptr) ? logit_scale[row] : 1.0f;",
        "    if (is_greedy) {",
        "        const bool neg_sc = (__float_as_uint(sc_row) & 0x80000000u) != 0u;",
        "        int32_t best_v = -2147483647 - 1;",
        "        int32_t best_id = 0;",
        "        bool has_any = false;",
        f"        for (int32_t v = tid; v < vocab_size; v += {threads}) {{",
        "            const int32_t raw = logits_i32[row_off + v];",
        "            const int32_t val = neg_sc ? -raw : raw;",
        "            if (!has_any || val > best_v || (val == best_v && v < best_id)) {",
        "                best_v = val; best_id = v; has_any = true;",
        "            }",
        "        }",
        "        if (!has_any) { best_v = -2147483647 - 1; best_id = 2147483647; }",
        "        #pragma unroll",
        "        for (int off = 16; off > 0; off >>= 1) {",
        "            const int32_t pv = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);",
        "            const int32_t pi = __shfl_xor_sync(0xFFFFFFFFu, best_id, off);",
        "            if (pv > best_v || (pv == best_v && pi < best_id)) { best_v = pv; best_id = pi; }",
        "        }",
        "        if (lane == 0) { sm_ival[warp] = best_v; sm_id[warp] = best_id; }",
        "        __syncthreads();",
        "        if (warp == 0) {",
        f"            int32_t wv = (lane < {n_warps}) ? sm_ival[lane] : (-2147483647 - 1);",
        f"            int32_t wi = (lane < {n_warps}) ? sm_id[lane] : 2147483647;",
        "            #pragma unroll",
        "            for (int off = 16; off > 0; off >>= 1) {",
        "                const int32_t pv = __shfl_xor_sync(0xFFFFFFFFu, wv, off);",
        "                const int32_t pi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);",
        "                if (pv > wv || (pv == wv && pi < wi)) { wv = pv; wi = pi; }",
        "            }",
        "            if (lane == 0) out_token_id[row] = wi;",
        "        }",
        "        return;",
        "    }",
        "    const float inv_temp_sc = sc_row / temperature;",
        "    const uint32_t row_seed = sm120_swar_hash32(prng_seed ^ (static_cast<uint32_t>(row) * 0x9E3779B9u));",
        "    float best_k = -__uint_as_float(0x7F800000u);",
        "    unsigned int best_id = 0xFFFFFFFFu;",
        f"    for (int32_t v = tid; v < vocab_size; v += {threads}) {{",
        "        const float lf = sm120_i32_to_f32_no_i2f(logits_i32[row_off + v]);",
        "        const uint32_t h = sm120_swar_hash32(row_seed ^ (static_cast<uint32_t>(v) * 0x85EBCA6Bu));",
        "        const float u = fmaxf(1.0e-7f, fminf(1.0f - 1.0e-7f, __uint_as_float(0x3F800000u | (h & 0x007FFFFFu)) - 1.0f));",
        "        const float g = -sm120_swar_logf_no_cvt(-sm120_swar_logf_no_cvt(u));",
        "        const float key = fmaf(lf, inv_temp_sc, g);",
        "        if (key > best_k || (key == best_k && static_cast<unsigned int>(v) < best_id)) {",
        "            best_k = key; best_id = static_cast<unsigned int>(v);",
        "        }",
        "    }",
        "    sm120_warp_argmax_pair(best_k, best_id);",
        "    if (lane == 0) { sm_fval[warp] = best_k; sm_id[warp] = static_cast<int32_t>(best_id); }",
        "    __syncthreads();",
        "    if (warp == 0) {",
        f"        float wk = (lane < {n_warps}) ? sm_fval[lane] : -__uint_as_float(0x7F800000u);",
        f"        unsigned int wi = (lane < {n_warps}) ? static_cast<unsigned int>(sm_id[lane]) : 0xFFFFFFFFu;",
        "        sm120_warp_argmax_pair(wk, wi);",
        "        if (lane == 0) out_token_id[row] = static_cast<int32_t>(wi);",
        "    }",
    ]
    return _emit_kernel(
        kernel_name=kname, params=params, body_stmts=body, program_kind="sm120_gumbel_max_i32",
        monoid_kind=MonoidKind.GUMBEL_MAX, epilogue_ops=(), default_block=(threads, 1, 1), smem_bytes=0,
        features=("sm120_gumbel_max_i32", "i32_logits", "mantissa_ffma", "zero_i2f", "zero_f2i"),
        stage_role=StageRole.MONOID_FOLD, output_param_names=("out_token_id",),
        extra_helpers=(_SM120_SWAR_I8_HELPERS,), bf16=False,
        tile_config=(("num_warps", n_warps), ("threads", threads)),
        ptr_bindings=(("logits_i32", "in_edge", "0"), ("logit_scale", "in_edge", "1"), ("out_token_id", "out_edge", "0")),
    )


def _resolve_sm120_stream_and_dev(tensor: Any, stream: int | None) -> tuple[int, int]:
    import torch

    if not tensor.is_cuda:
        raise ValueError(f"Expected CUDA tensor, got device={tensor.device}")
    dev_idx = 0 if tensor.device.index is None else int(tensor.device.index)
    st = int(torch.cuda.current_stream(tensor.device).cuda_stream) if stream is None else int(stream)
    return dev_idx, st


def quantize_per_channel_i8(weight: Any) -> tuple[Any, Any]:
    """Load-time symmetric per-row INT8 quantization ``[N, K] -> (w_i8 [N, K] int8, w_sc [N] float32)``."""
    import torch

    wf = weight.to(torch.float32)
    amax = wf.abs().amax(dim=-1)
    w_sc = torch.where(amax > 1e-12, amax / 127.0, torch.zeros_like(amax)).to(torch.float32).contiguous()
    inv = torch.where(amax > 1e-12, 127.0 / amax.clamp_min(1e-12), torch.zeros_like(amax))
    w_i8 = torch.round(wf * inv.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8).contiguous()
    return w_i8, w_sc


def run_sm120_kv_norm_rope_nvfp4(
    kv_i8: Any,
    kv_sc: Any,
    kv_norm_w: Any | None,
    cos_i16: Any | None = None,
    sin_i16: Any | None = None,
    *,
    eps: float = 1e-6,
    kv_norm_w_sc: float | None = None,
    act_mode: Literal["i8", "blk64_i8"] | None = None,
    rope_dim: int = 0,
    dst_slots: Any | None = None,
    out_fp4: Any | None = None,
    out_sf: Any | None = None,
    out_gscale: Any | None = None,
    compiled: Sm120CompiledKernel | None = None,
    stream: int | None = None,
) -> tuple[Any, Any, Any]:
    """Launch fused SM 120 INT8-wire KV RMSNorm + Q1.14 RoPE -> NVFP4 KV cache (0 I2F/F2I/BF16)."""
    import torch

    kv_c = kv_i8.contiguous()
    sc_c = kv_sc.contiguous()
    lead = kv_c.shape[:-1]
    d = int(kv_c.shape[-1])
    rows = int(math.prod(lead))
    seqlen = int(lead[-1]) if len(lead) >= 2 else rows
    dev_idx, st = _resolve_sm120_stream_and_dev(kv_c, stream)
    w_mode: Literal["bf16", "i8"] = "i8" if (kv_norm_w is not None and kv_norm_w.dtype == torch.int8) else "bf16"
    a_mode: Literal["i8", "blk64_i8"] = (
        act_mode if act_mode is not None else ("blk64_i8" if sc_c.dtype == torch.uint8 else "i8")
    )
    if w_mode == "i8" and kv_norm_w_sc is None:
        raise ValueError("kv_norm_w_sc is required when kv_norm_w is int8")
    ker = compiled or get_default_sm120_jit_cache().get_or_compile(
        emit_sm120_kv_norm_rope_nvfp4_cuda(head_dim=d, eps=eps, weight_mode=w_mode, act_mode=a_mode), device=dev_idx
    )
    if out_fp4 is None:
        out_fp4 = torch.empty((*lead, d // 2), dtype=torch.uint8, device=kv_c.device)
    if out_sf is None:
        out_sf = torch.empty((*lead, d // 16), dtype=torch.uint8, device=kv_c.device)
    if out_gscale is None:
        out_gscale = torch.empty(lead, dtype=torch.float32, device=kv_c.device)
    eff_rd = int(rope_dim) if rope_dim > 0 else (int(cos_i16.shape[-1]) * 2 if cos_i16 is not None else 0)
    w_ptr = 0 if kv_norm_w is None else int(kv_norm_w.contiguous().data_ptr())
    c_ptr = 0 if cos_i16 is None else int(cos_i16.contiguous().data_ptr())
    s_ptr = 0 if sin_i16 is None else int(sin_i16.contiguous().data_ptr())
    slot_ptr = 0 if dst_slots is None else int(dst_slots.contiguous().data_ptr())
    args: list[Any] = [kv_c.data_ptr(), sc_c.data_ptr(), w_ptr]
    if w_mode == "i8":
        args.append(float(kv_norm_w_sc))
    args.extend([c_ptr, s_ptr, out_fp4.data_ptr(), out_sf.data_ptr(), out_gscale.data_ptr(), slot_ptr, rows, seqlen, eff_rd])
    with torch.cuda.device(kv_c.device):
        ker.launch((rows, 1, 1), args, stream=st)
    return out_fp4, out_sf, out_gscale


def run_sm120_q_rope_i8(
    q_i8: Any,
    q_sc: Any,
    cos_i16: Any | None,
    sin_i16: Any | None,
    *,
    rope_dim: int = 0,
    inverse: bool = False,
    act_mode: Literal["i8", "blk64_i8"] | None = None,
    prng_seed: int = 0,
    out_i8: Any | None = None,
    out_sc: Any | None = None,
    compiled: Sm120CompiledKernel | None = None,
    stream: int | None = None,
) -> tuple[Any, Any]:
    """Launch SM 120 Q1.14 mantissa-form FFMA RoPE on INT8-wire / blk64_i8 Q ``[B, S, H, D]`` -> per-head INT8 wire."""
    import torch

    q_c = q_i8.contiguous()
    if q_c.ndim != 4:
        raise ValueError(f"Expected 4D q_i8 [B, S, H, D], got shape {tuple(q_c.shape)}")
    bsz, seqlen, heads, d = (int(q_c.size(0)), int(q_c.size(1)), int(q_c.size(2)), int(q_c.size(3)))
    sc_c = q_sc.contiguous()
    a_mode: Literal["i8", "blk64_i8"] = (
        act_mode if act_mode is not None else ("blk64_i8" if sc_c.dtype == torch.uint8 else "i8")
    )
    if a_mode == "blk64_i8":
        need = bsz * seqlen * heads * (d // 64)
        if int(sc_c.numel()) != need:
            raise ValueError(f"blk64_i8 q_sc numel {sc_c.numel()} != expected B*S*H*(D/64)={need}")
        q_sc_per_head = 1
    else:
        q_sc_per_head = 1 if int(sc_c.numel()) == bsz * seqlen * heads else 0
        if q_sc_per_head == 0 and int(sc_c.numel()) != bsz * seqlen:
            raise ValueError(f"q_sc numel {sc_c.numel()} matches neither B*S={bsz * seqlen} nor B*S*H={bsz * seqlen * heads}")
    dev_idx, st = _resolve_sm120_stream_and_dev(q_c, stream)
    ker = compiled or get_default_sm120_jit_cache().get_or_compile(
        emit_sm120_q_rope_i8_cuda(head_dim=d, inverse=inverse, act_mode=a_mode), device=dev_idx
    )
    if out_i8 is None:
        out_i8 = torch.empty_like(q_c)
    if out_sc is None:
        out_sc = torch.empty((bsz, seqlen, heads), dtype=torch.float32, device=q_c.device)
    eff_rd = int(rope_dim) if rope_dim > 0 else (int(cos_i16.shape[-1]) * 2 if cos_i16 is not None else 0)
    c_ptr = 0 if cos_i16 is None else int(cos_i16.contiguous().data_ptr())
    s_ptr = 0 if sin_i16 is None else int(sin_i16.contiguous().data_ptr())
    with torch.cuda.device(q_c.device):
        ker.launch(
            (heads, seqlen, bsz),
            [q_c.data_ptr(), sc_c.data_ptr(), c_ptr, s_ptr, out_i8.data_ptr(), out_sc.data_ptr(), bsz, seqlen, heads, eff_rd, q_sc_per_head, int(prng_seed) & 0xFFFFFFFF],
            stream=st,
        )
    return out_i8, out_sc


_SM120_MQA_SPLITKV_LOCK = threading.Lock()
_SM120_MQA_SPLITKV_SCRATCH: dict[int, tuple[Any, Any]] = {}
_SM120_MQA_TC_KERNEL_MEMO: dict[tuple[int, int, int, bool, int], Sm120CompiledKernel] = {}
_SM120_MQA_COMBINE_KERNEL_MEMO: dict[tuple[int, int, int, str, bool, int], Sm120CompiledKernel] = {}
_SM120_MQA_SPLITKV_PLAN_MEMO: dict[tuple[int, int, int, int, int, int, int, int], int] = {}


def _get_sm120_mqa_tc_kernel(dev_idx: int, head_dim: int, q_sc_per_head: bool, tile_bn: int = 32) -> Sm120CompiledKernel:
    cache = get_default_sm120_jit_cache()
    key = (id(cache), dev_idx, head_dim, q_sc_per_head, tile_bn)
    if cache._mem_cache:
        hit = _SM120_MQA_TC_KERNEL_MEMO.get(key)
        if hit is not None:
            return hit
    with _SM120_MQA_SPLITKV_LOCK:
        if not cache._mem_cache:
            _SM120_MQA_TC_KERNEL_MEMO.clear()
            _SM120_MQA_COMBINE_KERNEL_MEMO.clear()
        hit = _SM120_MQA_TC_KERNEL_MEMO.get(key)
        if hit is not None:
            return hit
        ker = cache.get_or_compile(
            emit_sm120_nvfp4_mqa_tc_sparse_attn_cuda(head_dim=head_dim, q_sc_per_head=q_sc_per_head, tile_bn=tile_bn),
            device=dev_idx,
        )
        _SM120_MQA_TC_KERNEL_MEMO[key] = ker
        return ker


def _get_sm120_mqa_combine_kernel(
    dev_idx: int, head_dim: int, out_mode: Literal["i8", "bf16"] = "i8", rope_is_q14: bool = True, max_splits: int = 64
) -> Sm120CompiledKernel:
    cache = get_default_sm120_jit_cache()
    key = (id(cache), dev_idx, head_dim, out_mode, rope_is_q14, max_splits)
    if cache._mem_cache:
        hit = _SM120_MQA_COMBINE_KERNEL_MEMO.get(key)
        if hit is not None:
            return hit
    with _SM120_MQA_SPLITKV_LOCK:
        if not cache._mem_cache:
            _SM120_MQA_TC_KERNEL_MEMO.clear()
            _SM120_MQA_COMBINE_KERNEL_MEMO.clear()
        hit = _SM120_MQA_COMBINE_KERNEL_MEMO.get(key)
        if hit is not None:
            return hit
        ker = cache.get_or_compile(
            emit_sm120_nvfp4_mqa_splitkv_combine_cuda(
                head_dim=head_dim, out_mode=out_mode, rope_is_q14=rope_is_q14, max_splits=max_splits
            ),
            device=dev_idx,
        )
        _SM120_MQA_COMBINE_KERNEL_MEMO[key] = ker
        return ker


def _get_sm120_mqa_splitkv_scratch(device: Any, dev_idx: int, o_need: int, lse_need: int) -> tuple[Any, Any]:
    cur = _SM120_MQA_SPLITKV_SCRATCH.get(dev_idx)
    if cur is not None and int(cur[0].numel()) >= o_need and int(cur[1].numel()) >= lse_need:
        return cur
    import torch

    with _SM120_MQA_SPLITKV_LOCK:
        cur = _SM120_MQA_SPLITKV_SCRATCH.get(dev_idx)
        o_buf = cur[0] if cur is not None else None
        lse_buf = cur[1] if cur is not None else None
        if o_buf is None or int(o_buf.numel()) < o_need:
            o_buf = torch.empty((max(1, int(o_need)),), dtype=torch.float32, device=device)
        if lse_buf is None or int(lse_buf.numel()) < lse_need:
            lse_buf = torch.empty((max(1, int(lse_need)),), dtype=torch.float32, device=device)
        _SM120_MQA_SPLITKV_SCRATCH[dev_idx] = (o_buf, lse_buf)
        return o_buf, lse_buf


def run_sm120_nvfp4_sparse_attn_i8(
    q_i8: Any,
    q_sc: Any,
    kv_fp4: Any,
    kv_sf: Any,
    kv_gscale: Any,
    attn_sink: Any,
    topk_idxs: Any,
    *,
    cos_i16: Any | None = None,
    sin_i16: Any | None = None,
    rope_dim: int = 0,
    softmax_scale: float | None = None,
    prng_seed: int = 0x12345678,
    out_i8: Any | None = None,
    out_sc: Any | None = None,
    tmp_f32: Any | None = None,
    tmp_amax_u32: Any | None = None,
    tmp_done: Any | None = None,
    compiled: Sm120CompiledKernel | None = None,
    combine_compiled: Sm120CompiledKernel | None = None,
    n_kv_heads: int | None = None,
    split_kv: int | None = None,
    sm_count: int = 170,
    use_mqa_tc: bool | None = None,
    o_partial: Any | None = None,
    lse_partial: Any | None = None,
    stream: int | None = None,
) -> tuple[Any, Any]:
    """Launch SM 120 NVFP4-KV sparse attention taking INT8-wire Q + Q1.14 inverse RoPE -> INT8-wire O (0 I2F/F2I/BF16).

    Automatically lowers to MQA/GQA Blackwell Tensor Cores (``IMMA`` s8x8 QK + ``QMMA.SF`` e4m3xe2m1 PV) + Split-KV
    whenever ``n_heads // n_kv_heads >= 16`` and ``head_dim % 64 == 0`` (unless ``use_mqa_tc=False``).
    """
    import torch

    qc = q_i8.contiguous()
    if qc.ndim != 4:
        raise ValueError(f"Expected 4D q_i8 [B, M, H, D], got shape {tuple(qc.shape)}")
    bsz, m, heads, d = (int(qc.size(0)), int(qc.size(1)), int(qc.size(2)), int(qc.size(3)))
    rows = bsz * m
    sc_c = q_sc.contiguous()
    q_sc_per_head = int(sc_c.numel()) == rows * heads
    if (not q_sc_per_head) and int(sc_c.numel()) != rows:
        raise ValueError(f"q_sc numel {sc_c.numel()} matches neither B*M={rows} nor B*M*H={rows * heads}")
    idx_c = topk_idxs if (topk_idxs.dtype == torch.int32 and topk_idxs.is_contiguous()) else topk_idxs.to(torch.int32).contiguous()
    topk = int(idx_c.size(-1))
    if out_i8 is None:
        out_i8 = torch.empty((rows, heads * d), dtype=torch.int8, device=qc.device)
    if out_sc is None:
        out_sc = torch.empty((rows,), dtype=torch.float32, device=qc.device)
    if topk == 0:
        out_i8.zero_()
        out_sc.zero_()
        return out_i8, out_sc
    if tmp_f32 is None:
        tmp_f32 = torch.empty((rows, heads * d), dtype=torch.float32, device=qc.device)
    if tmp_amax_u32 is None:
        tmp_amax_u32 = torch.zeros((rows,), dtype=torch.int32, device=qc.device)
    if tmp_done is None:
        tmp_done = torch.zeros((rows,), dtype=torch.int32, device=qc.device)
    dev_idx, st = _resolve_sm120_stream_and_dev(qc, stream)
    eff_rd = int(rope_dim) if rope_dim > 0 else (int(cos_i16.shape[-1]) * 2 if cos_i16 is not None else 0)
    eff_scale = float(d ** -0.5) if softmax_scale is None else float(softmax_scale)
    fp4_c = kv_fp4.contiguous()
    sf_c = kv_sf.contiguous()
    gs_c = kv_gscale.contiguous()
    if fp4_c.ndim == 4:
        n_kv = int(fp4_c.size(1))
        eff_kv_heads = int(fp4_c.size(2)) if n_kv_heads is None else int(n_kv_heads)
    elif fp4_c.ndim == 3:
        n_kv = int(fp4_c.size(1))
        eff_kv_heads = 1 if n_kv_heads is None else int(n_kv_heads)
    else:
        raise ValueError(f"Expected 3D or 4D kv_fp4, got shape {tuple(fp4_c.shape)}")
    if eff_kv_heads <= 0 or (heads % eff_kv_heads) != 0:
        raise ValueError(f"n_heads={heads} must be a positive multiple of n_kv_heads={eff_kv_heads}")
    q_group = heads // eff_kv_heads
    tc_eligible = (q_group >= 16) and (d >= 64) and ((d % 64) == 0)
    if use_mqa_tc is True and not tc_eligible:
        raise ValueError(
            f"MQA Tensor Core lowering requires (n_heads % n_kv_heads == 0), n_heads // n_kv_heads >= 16, "
            f"and head_dim % 64 == 0; got n_heads={heads}, n_kv_heads={eff_kv_heads}, head_dim={d}"
        )
    dispatch_tc = tc_eligible if use_mqa_tc is None else bool(use_mqa_tc)

    if dispatch_tc:
        if split_kv is None:
            sp_key = (bsz, m, heads, eff_kv_heads, topk, int(sm_count), 32, 64)
            eff_split = _SM120_MQA_SPLITKV_PLAN_MEMO.get(sp_key)
            if eff_split is None:
                eff_split = select_sm120_mqa_split_kv(
                    bsz=bsz, seqlen=m, n_heads=heads, n_kv_heads=eff_kv_heads,
                    topk_len=topk, sm_count=int(sm_count), tile_bn=32, max_splits=64,
                )
                _SM120_MQA_SPLITKV_PLAN_MEMO[sp_key] = eff_split
        else:
            eff_split = max(1, min(64, int(split_kv)))
        if compiled is not None and compiled.source.program_kind == "sm120_nvfp4_mqa_tc_sparse_attn":
            tc_ker = compiled
        else:
            tc_ker = _get_sm120_mqa_tc_kernel(dev_idx, d, q_sc_per_head, 32)
        comb_ker = combine_compiled if combine_compiled is not None else _get_sm120_mqa_combine_kernel(dev_idx, d, "i8", True, 64)
        o_need = rows * eff_split * heads * d
        lse_need = rows * eff_split * heads
        if o_partial is None or lse_partial is None:
            sc_o, sc_lse = _get_sm120_mqa_splitkv_scratch(qc.device, dev_idx, o_need, lse_need)
            o_part_buf = sc_o if o_partial is None else o_partial
            lse_part_buf = sc_lse if lse_partial is None else lse_partial
        else:
            o_part_buf, lse_part_buf = o_partial, lse_partial
        q_tiles_total = eff_kv_heads * ((q_group + 15) // 16)
        idx_has_kv_head = 1 if (idx_c.ndim == 4 and int(idx_c.size(2)) == eff_kv_heads) else 0
        sink_ptr = 0 if attn_sink is None else int(attn_sink.contiguous().data_ptr())
        cos_ptr = 0 if cos_i16 is None else int(cos_i16.contiguous().data_ptr())
        sin_ptr = 0 if sin_i16 is None else int(sin_i16.contiguous().data_ptr())
        with torch.cuda.device(qc.device):
            tc_ker.launch(
                (q_tiles_total, eff_split, rows),
                [
                    qc.data_ptr(), sc_c.data_ptr(),
                    fp4_c.data_ptr(), sf_c.data_ptr(), gs_c.data_ptr(),
                    idx_c.data_ptr(), o_part_buf.data_ptr(), lse_part_buf.data_ptr(),
                    bsz, m, heads, eff_kv_heads, n_kv, topk, eff_split, idx_has_kv_head, eff_scale,
                ],
                stream=st,
            )
            comb_ker.launch(
                (heads, m, bsz),
                [
                    o_part_buf.data_ptr(), lse_part_buf.data_ptr(), sink_ptr,
                    cos_ptr, sin_ptr,
                    out_i8.data_ptr(), out_sc.data_ptr(),
                    tmp_f32.data_ptr(), tmp_amax_u32.data_ptr(), tmp_done.data_ptr(),
                    bsz, m, heads, eff_split, eff_rd, int(prng_seed) & 0xFFFFFFFF,
                ],
                stream=st,
            )
        return out_i8, out_sc

    ker = (
        compiled
        if (compiled is not None and compiled.source.program_kind == "sm120_nvfp4_sparse_attn")
        else get_default_sm120_jit_cache().get_or_compile(
            emit_sm120_nvfp4_sparse_attn_cuda(
                head_dim=d, out_mode="i8", q_is_i8=True, q_sc_per_head=q_sc_per_head, rope_is_q14=True
            ),
            device=dev_idx,
        )
    )
    with torch.cuda.device(qc.device):
        ker.launch(
            (heads, m, bsz),
            [
                qc.data_ptr(), sc_c.data_ptr(),
                fp4_c.data_ptr(), sf_c.data_ptr(), gs_c.data_ptr(),
                attn_sink.contiguous().data_ptr(), idx_c.data_ptr(),
                0 if cos_i16 is None else int(cos_i16.contiguous().data_ptr()),
                0 if sin_i16 is None else int(sin_i16.contiguous().data_ptr()),
                out_i8.data_ptr(), out_sc.data_ptr(),
                tmp_f32.data_ptr(), tmp_amax_u32.data_ptr(), tmp_done.data_ptr(),
                bsz, m, heads, n_kv, topk, eff_rd, eff_scale, int(prng_seed) & 0xFFFFFFFF,
            ],
            stream=st,
        )
    return out_i8, out_sc


def run_sm120_quant_blk64_i8(
    x: Any,
    *,
    prng_seed: int = 0,
    out_q: Any | None = None,
    out_s: Any | None = None,
    compiled: Sm120CompiledKernel | None = None,
    stream: int | None = None,
) -> tuple[Any, Any]:
    """Pack BF16/FP32 tensor ``[..., D]`` (D % 64 == 0) into block-64 INT8 + UE8M0 ``(out_q, out_s)``."""
    import torch

    xc = x.contiguous()
    lead = xc.shape[:-1]
    dim = int(xc.shape[-1])
    if dim <= 0 or (dim % 64) != 0:
        raise ValueError(f"dim must be a positive multiple of 64, got {dim}")
    rows = int(math.prod(lead))
    in_dt: Literal["bf16", "f32"] = "bf16" if xc.dtype == torch.bfloat16 else "f32"
    if xc.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"Expected bfloat16 or float32 input, got {xc.dtype}")
    dev_idx, st = _resolve_sm120_stream_and_dev(xc, stream)
    ker = compiled or get_default_sm120_jit_cache().get_or_compile(
        emit_sm120_quant_blk64_i8_cuda(in_dtype=in_dt), device=dev_idx
    )
    if out_q is None:
        out_q = torch.empty((*lead, dim), dtype=torch.int8, device=xc.device)
    if out_s is None:
        out_s = torch.empty((*lead, dim // 64), dtype=torch.uint8, device=xc.device)
    total_blks = rows * (dim // 64)
    with torch.cuda.device(xc.device):
        ker.launch(
            ((total_blks + 3) // 4, 1, 1),
            [xc.data_ptr(), out_q.data_ptr(), out_s.data_ptr(), rows, dim, int(prng_seed) & 0xFFFFFFFF],
            stream=st,
        )
    return out_q, out_s


def run_sm120_swar_rmsnorm_blk64(
    x_i8: Any,
    x_sc: Any,
    weight: Any | None = None,
    *,
    eps: float = 1e-6,
    act_mode: Literal["i8", "blk64_i8"] | None = None,
    out_mode: Literal["i8", "blk64_i8"] = "blk64_i8",
    weight_sc: float | None = None,
    prng_seed: int = 0,
    out_i8: Any | None = None,
    out_sc: Any | None = None,
    compiled: Sm120CompiledKernel | None = None,
    stream: int | None = None,
) -> tuple[Any, Any]:
    """Launch SM 120 SWAR RMSNorm with ``blk64_i8`` UE8M0 input and/or output wires (0 I2F/F2I/BF16)."""
    import torch

    xc = x_i8.contiguous()
    sc_c = x_sc.contiguous()
    lead = xc.shape[:-1]
    dim = int(xc.shape[-1])
    rows = int(math.prod(lead))
    dev_idx, st = _resolve_sm120_stream_and_dev(xc, stream)
    a_mode: Literal["i8", "blk64_i8"] = (
        act_mode if act_mode is not None else ("blk64_i8" if sc_c.dtype == torch.uint8 else "i8")
    )
    w_mode: Literal["bf16", "i8"] = "i8" if (weight is not None and weight.dtype == torch.int8) else "bf16"
    if w_mode == "i8" and weight_sc is None:
        raise ValueError("weight_sc is required when weight is int8")
    ker = compiled or get_default_sm120_jit_cache().get_or_compile(
        emit_sm120_swar_rmsnorm_blk64_cuda(
            dim=dim, eps=eps, act_mode=a_mode, out_mode=out_mode, weight_mode=w_mode
        ),
        device=dev_idx,
    )
    if out_i8 is None:
        out_i8 = torch.empty((*lead, dim), dtype=torch.int8, device=xc.device)
    if out_sc is None:
        out_sc = (
            torch.empty((*lead, dim // 64), dtype=torch.uint8, device=xc.device)
            if out_mode == "blk64_i8"
            else torch.empty(lead, dtype=torch.float32, device=xc.device)
        )
    w_ptr = 0 if weight is None else int(weight.contiguous().data_ptr())
    args: list[Any] = [xc.data_ptr(), sc_c.data_ptr(), w_ptr]
    if w_mode == "i8":
        args.append(float(weight_sc))
    args.extend([out_i8.data_ptr(), out_sc.data_ptr(), rows, int(prng_seed) & 0xFFFFFFFF])
    with torch.cuda.device(xc.device):
        ker.launch((rows, 1, 1), args, stream=st)
    return out_i8, out_sc


def run_sm120_swar_i8_swiglu_wire(
    gate_q: Any,
    gate_sc: Any,
    up_q: Any,
    up_sc: Any,
    *,
    swiglu_limit: float = 10.0,
    act_mode: Literal["i8", "blk64_i8"] | None = None,
    out_mode: Literal["i8", "blk64_i8"] = "blk64_i8",
    prng_seed: int = 0,
    out_q: Any | None = None,
    out_sc: Any | None = None,
    compiled: Sm120CompiledKernel | None = None,
    stream: int | None = None,
) -> tuple[Any, Any]:
    """Launch SM 120 SWAR SwiGLU wire kernel supporting ``i8`` and ``blk64_i8`` UE8M0 wires (0 I2F/F2I/BF16)."""
    import torch

    gq_c = gate_q.contiguous()
    gsc_c = gate_sc.contiguous()
    uq_c = up_q.contiguous()
    usc_c = up_sc.contiguous()
    lead = gq_c.shape[:-1]
    dim = int(gq_c.shape[-1])
    rows = int(math.prod(lead))
    dev_idx, st = _resolve_sm120_stream_and_dev(gq_c, stream)
    a_mode: Literal["i8", "blk64_i8"] = (
        act_mode if act_mode is not None else ("blk64_i8" if gsc_c.dtype == torch.uint8 else "i8")
    )
    ker = compiled or get_default_sm120_jit_cache().get_or_compile(
        emit_sm120_swar_i8_swiglu_wire_cuda(
            swiglu_limit=swiglu_limit, act_mode=a_mode, out_mode=out_mode
        ),
        device=dev_idx,
    )
    if out_q is None:
        out_q = torch.empty((*lead, dim), dtype=torch.int8, device=gq_c.device)
    if out_sc is None:
        out_sc = (
            torch.empty((*lead, dim // 64), dtype=torch.uint8, device=gq_c.device)
            if out_mode == "blk64_i8"
            else torch.empty(lead, dtype=torch.float32, device=gq_c.device)
        )
    grid = (((rows * (dim // 64)) + 3) // 4, 1, 1) if out_mode == "blk64_i8" else (rows, 1, 1)
    with torch.cuda.device(gq_c.device):
        ker.launch(
            grid,
            [gq_c.data_ptr(), gsc_c.data_ptr(), uq_c.data_ptr(), usc_c.data_ptr(), out_q.data_ptr(), out_sc.data_ptr(), rows, dim, int(prng_seed) & 0xFFFFFFFF],
            stream=st,
        )
    return out_q, out_sc


def run_sm120_swar_weighted_sum_k_blk64_i8(
    x_q: Any,
    x_sc: Any,
    *,
    weights: Any | None = None,
    act_mode: Literal["i8", "blk64_i8"] | None = None,
    out_mode: Literal["i8", "blk64_i8"] = "blk64_i8",
    prng_seed: int = 0,
    max_k: int = 8,
    out_q: Any | None = None,
    out_sc: Any | None = None,
    compiled: Sm120CompiledKernel | None = None,
    stream: int | None = None,
) -> tuple[Any, Any]:
    """Launch SM 120 SWAR K-way weighted sum with ``blk64_i8`` UE8M0 input and/or output wires."""
    import torch

    xq_c = x_q.contiguous()
    xsc_c = x_sc.contiguous()
    if xq_c.ndim != 3:
        raise ValueError(f"Expected 3D x_q [rows, k_active, dim], got shape {tuple(xq_c.shape)}")
    rows, k_active, dim = (int(xq_c.size(0)), int(xq_c.size(1)), int(xq_c.size(2)))
    if (dim % 64) != 0:
        raise ValueError(f"dim must be a multiple of 64 for blk64 weighted sum, got {dim}")
    dev_idx, st = _resolve_sm120_stream_and_dev(xq_c, stream)
    a_mode: Literal["i8", "blk64_i8"] = (
        act_mode if act_mode is not None else ("blk64_i8" if xsc_c.dtype == torch.uint8 else "i8")
    )
    eff_mk = max(int(max_k), k_active)
    ker = compiled or get_default_sm120_jit_cache().get_or_compile(
        emit_sm120_swar_weighted_sum_k_blk64_i8_cuda(max_k=eff_mk, act_mode=a_mode, out_mode=out_mode),
        device=dev_idx,
    )
    if out_q is None:
        out_q = torch.empty((rows, dim), dtype=torch.int8, device=xq_c.device)
    if out_sc is None:
        out_sc = (
            torch.empty((rows, dim // 64), dtype=torch.uint8, device=xq_c.device)
            if out_mode == "blk64_i8"
            else torch.empty((rows,), dtype=torch.float32, device=xq_c.device)
        )
    w_ptr = 0 if weights is None else int(weights.contiguous().data_ptr())
    grid = (((rows * (dim // 64)) + 3) // 4, 1, 1) if out_mode == "blk64_i8" else (rows, 1, 1)
    with torch.cuda.device(xq_c.device):
        ker.launch(
            grid,
            [xq_c.data_ptr(), xsc_c.data_ptr(), w_ptr, out_q.data_ptr(), out_sc.data_ptr(), rows, k_active, dim, int(prng_seed) & 0xFFFFFFFF],
            stream=st,
        )
    return out_q, out_sc


def run_sm120_hc_mix_pre_norm(
    h_q: Any,
    h_s: Any,
    hc_fn_q: Any,
    hc_fn_sc: Any,
    hc_scale: Any,
    hc_base: Any,
    norm_w: Any | None,
    *,
    pre_in: Any | None = None,
    norm_w_sc: float | None = None,
    sinkhorn_iters: int = 20,
    norm_eps: float = 1e-20,
    hc_eps: float = 1e-6,
    out_mode: Literal["i8", "blk64_i8"] = "i8",
    prng_seed: int = 0,
    x_i8: Any | None = None,
    x_sc: Any | None = None,
    pre_out: Any | None = None,
    post_out: Any | None = None,
    comb_out: Any | None = None,
    compiled: Sm120CompiledKernel | None = None,
    stream: int | None = None,
) -> tuple[Any, Any, Any, Any, Any]:
    """Launch fused SM 120 block-64 INT8 hc_mixes + Sinkhorn + hc_pre + RMSNorm -> ``(x_i8, x_sc, pre_out, post_out, comb_out)``."""
    import torch

    hq_c = h_q.contiguous()
    hs_c = h_s.contiguous()
    lead = hq_c.shape[:-2]
    hc = int(hq_c.shape[-2])
    dim = int(hq_c.shape[-1])
    rows = int(math.prod(lead))
    dev_idx, st = _resolve_sm120_stream_and_dev(hq_c, stream)
    w_mode: Literal["bf16", "i8"] = "i8" if (norm_w is not None and norm_w.dtype == torch.int8) else "bf16"
    if w_mode == "i8" and norm_w_sc is None:
        raise ValueError("norm_w_sc is required when norm_w is int8")
    ker = compiled or get_default_sm120_jit_cache().get_or_compile(
        emit_sm120_hc_mix_pre_norm_cuda(
            dim=dim, hc_mult=hc, sinkhorn_iters=sinkhorn_iters, norm_eps=norm_eps, hc_eps=hc_eps, weight_mode=w_mode, out_mode=out_mode
        ),
        device=dev_idx,
    )
    if x_i8 is None:
        x_i8 = torch.empty((*lead, dim), dtype=torch.int8, device=hq_c.device)
    if x_sc is None:
        x_sc = (
            torch.empty((*lead, dim // 64), dtype=torch.uint8, device=hq_c.device)
            if out_mode == "blk64_i8"
            else torch.empty(lead, dtype=torch.float32, device=hq_c.device)
        )
    if pre_out is None:
        pre_out = torch.empty((*lead, hc), dtype=torch.float32, device=hq_c.device)
    if post_out is None:
        post_out = torch.empty((*lead, hc), dtype=torch.float32, device=hq_c.device)
    if comb_out is None:
        comb_out = torch.empty((*lead, hc, hc), dtype=torch.float32, device=hq_c.device)
    pre_in_ptr = 0 if pre_in is None else int(pre_in.contiguous().data_ptr())
    nw_ptr = 0 if norm_w is None else int(norm_w.contiguous().data_ptr())
    args: list[Any] = [
        hq_c.data_ptr(), hs_c.data_ptr(), hc_fn_q.contiguous().data_ptr(), hc_fn_sc.contiguous().data_ptr(),
        hc_scale.contiguous().data_ptr(), hc_base.contiguous().data_ptr(), pre_in_ptr, nw_ptr,
    ]
    if w_mode == "i8":
        args.append(float(norm_w_sc))
    args.extend([x_i8.data_ptr(), x_sc.data_ptr(), pre_out.data_ptr(), post_out.data_ptr(), comb_out.data_ptr(), rows, int(prng_seed) & 0xFFFFFFFF])
    with torch.cuda.device(hq_c.device):
        ker.launch((rows, 1, 1), args, stream=st)
    return x_i8, x_sc, pre_out, post_out, comb_out


def run_sm120_hc_post_blk64_i8(
    y_i8: Any,
    y_sc: Any,
    h_q: Any,
    h_s: Any,
    post: Any,
    comb: Any,
    *,
    act_mode: Literal["i8", "blk64_i8"] | None = None,
    inplace: bool = False,
    prng_seed: int = 0,
    h_q_out: Any | None = None,
    h_s_out: Any | None = None,
    compiled: Sm120CompiledKernel | None = None,
    stream: int | None = None,
) -> tuple[Any, Any]:
    """Launch SM 120 block-64 INT8 + UE8M0 Hyper-Connections post-merge ``post * y + comb @ h``."""
    import torch

    hq_c = h_q.contiguous()
    hs_c = h_s.contiguous()
    ysc_c = y_sc.contiguous()
    lead = hq_c.shape[:-2]
    hc = int(hq_c.shape[-2])
    dim = int(hq_c.shape[-1])
    rows = int(math.prod(lead))
    dev_idx, st = _resolve_sm120_stream_and_dev(hq_c, stream)
    a_mode: Literal["i8", "blk64_i8"] = (
        act_mode if act_mode is not None else ("blk64_i8" if ysc_c.dtype == torch.uint8 else "i8")
    )
    ker = compiled or get_default_sm120_jit_cache().get_or_compile(
        emit_sm120_hc_post_blk64_i8_cuda(hc_mult=hc, act_mode=a_mode), device=dev_idx
    )
    if h_q_out is None:
        h_q_out = hq_c if inplace else torch.empty_like(hq_c)
    if h_s_out is None:
        h_s_out = hs_c if inplace else torch.empty_like(hs_c)
    total_blks = rows * (dim // 64)
    with torch.cuda.device(hq_c.device):
        ker.launch(
            ((total_blks + 3) // 4, 1, 1),
            [
                y_i8.contiguous().data_ptr(), ysc_c.data_ptr(),
                hq_c.data_ptr(), hs_c.data_ptr(), post.contiguous().data_ptr(), comb.contiguous().data_ptr(),
                h_q_out.data_ptr(), h_s_out.data_ptr(), rows, dim, int(prng_seed) & 0xFFFFFFFF,
            ],
            stream=st,
        )
    return h_q_out, h_s_out


def run_sm120_swar_weighted_sum_k_i8(
    x_q: Any,
    x_sc: Any,
    *,
    weights: Any | None = None,
    act_mode: Literal["i8", "blk64_i8"] | None = None,
    out_mode: Literal["i8", "blk64_i8"] = "i8",
    prng_seed: int = 0x12345678,
    max_k: int = 8,
    out_q: Any | None = None,
    out_sc: Any | None = None,
    compiled: Sm120CompiledKernel | None = None,
    stream: int | None = None,
) -> tuple[Any, Any]:
    """Launch SM 120 Tier-2 4xi8 SWAR K-way weighted sum directly to INT8 / blk64_i8 wire ``(out_q, out_sc)``."""
    import torch

    xsc_c = x_sc.contiguous()
    a_mode: Literal["i8", "blk64_i8"] = (
        act_mode if act_mode is not None else ("blk64_i8" if xsc_c.dtype == torch.uint8 else "i8")
    )
    if a_mode == "blk64_i8" or out_mode == "blk64_i8":
        return run_sm120_swar_weighted_sum_k_blk64_i8(
            x_q,
            xsc_c,
            weights=weights,
            act_mode=a_mode,
            out_mode=out_mode,
            prng_seed=prng_seed,
            max_k=max_k,
            out_q=out_q,
            out_sc=out_sc,
            compiled=compiled,
            stream=stream,
        )
    xq_c = x_q.contiguous()
    if xq_c.ndim != 3:
        raise ValueError(f"Expected 3D x_q [rows, k_active, dim], got shape {tuple(xq_c.shape)}")
    rows, k_active, dim = (int(xq_c.size(0)), int(xq_c.size(1)), int(xq_c.size(2)))
    dev_idx, st = _resolve_sm120_stream_and_dev(xq_c, stream)
    eff_mk = max(int(max_k), k_active)
    ker = compiled or get_default_sm120_jit_cache().get_or_compile(
        emit_sm120_swar_weighted_sum_k_i8_cuda(max_k=eff_mk), device=dev_idx
    )
    if out_q is None:
        out_q = torch.empty((rows, dim), dtype=torch.int8, device=xq_c.device)
    if out_sc is None:
        out_sc = torch.empty((rows,), dtype=torch.float32, device=xq_c.device)
    w_ptr = 0 if weights is None else int(weights.contiguous().data_ptr())
    with torch.cuda.device(xq_c.device):
        ker.launch(
            (rows, 1, 1),
            [xq_c.data_ptr(), xsc_c.data_ptr(), w_ptr, out_q.data_ptr(), out_sc.data_ptr(), rows, k_active, dim, int(prng_seed) & 0xFFFFFFFF],
            stream=st,
        )
    return out_q, out_sc


def run_sm120_moe_router_i8(
    x_i8: Any,
    x_sc: Any,
    w_i8: Any,
    w_sc: Any,
    *,
    bias: Any | None = None,
    topk: int = 6,
    score_func: Literal["sqrtsoftplus", "sigmoid", "softmax"] = "sqrtsoftplus",
    norm_topk_prob: bool = True,
    route_scale: float = 1.5,
    act_mode: Literal["i8", "blk64_i8"] | None = None,
    topk_indices: Any | None = None,
    topk_weights: Any | None = None,
    compiled: Sm120CompiledKernel | None = None,
    stream: int | None = None,
) -> tuple[Any, Any]:
    """Launch SM 120 INT8-wire / blk64_i8 MoE router -> ``(topk_indices [..., topk] int32, topk_weights [..., topk] float32)``."""
    import torch

    xc = x_i8.contiguous()
    xsc_c = x_sc.contiguous()
    lead = xc.shape[:-1]
    dim = int(xc.shape[-1])
    rows = int(math.prod(lead))
    n_experts = int(w_i8.shape[0])
    dev_idx, st = _resolve_sm120_stream_and_dev(xc, stream)
    a_mode: Literal["i8", "blk64_i8"] = (
        act_mode if act_mode is not None else ("blk64_i8" if xsc_c.dtype == torch.uint8 else "i8")
    )
    ker = compiled or get_default_sm120_jit_cache().get_or_compile(
        emit_sm120_moe_router_i8_cuda(
            dim=dim, n_experts=n_experts, topk=topk, score_func=score_func, norm_topk_prob=norm_topk_prob, route_scale=route_scale, act_mode=a_mode
        ),
        device=dev_idx,
    )
    if topk_indices is None:
        topk_indices = torch.empty((*lead, int(topk)), dtype=torch.int32, device=xc.device)
    if topk_weights is None:
        topk_weights = torch.empty((*lead, int(topk)), dtype=torch.float32, device=xc.device)
    b_ptr = 0 if bias is None else int(bias.contiguous().data_ptr())
    with torch.cuda.device(xc.device):
        ker.launch(
            (rows, 1, 1),
            [
                xc.data_ptr(), xsc_c.data_ptr(), w_i8.contiguous().data_ptr(), w_sc.contiguous().data_ptr(),
                b_ptr, topk_indices.data_ptr(), topk_weights.data_ptr(), rows,
            ],
            stream=st,
        )
    return topk_indices, topk_weights


def run_sm120_engram_qk_gate_blk64_i8(
    kv_i8: Any,
    kv_sc: Any,
    h_q: Any,
    h_s: Any,
    qk_weight: Any,
    *,
    eps: float = 1e-20,
    kv_mode: Literal["i8", "blk64_i8"] | None = None,
    inplace: bool = False,
    prng_seed: int = 0,
    h_q_out: Any | None = None,
    h_s_out: Any | None = None,
    compiled: Sm120CompiledKernel | None = None,
    stream: int | None = None,
) -> tuple[Any, Any]:
    """Launch SM 120 Engram QK-gate directly updating block-64 INT8 residual stream ``(h_q, h_s)``."""
    import torch

    kv_i8_c = kv_i8.contiguous()
    kv_sc_c = kv_sc.contiguous()
    hq_c = h_q.contiguous()
    hs_c = h_s.contiguous()
    lead = hq_c.shape[:-2]
    hc = int(hq_c.shape[-2])
    dim = int(hq_c.shape[-1])
    rows = int(math.prod(lead))
    if dim <= 0 or (dim % 64) != 0:
        raise ValueError(f"dim must be a positive multiple of 64, got {dim}")
    if kv_mode is None:
        eff_kv_mode: Literal["i8", "blk64_i8"] = "blk64_i8" if kv_sc_c.dtype == torch.uint8 else "i8"
    elif kv_mode in ("i8", "blk64_i8"):
        eff_kv_mode = kv_mode
    else:
        raise ValueError(f"Unsupported kv_mode={kv_mode!r}; expected 'i8' or 'blk64_i8'")
    expected_kv_cols = (hc + 1) * dim
    if kv_i8_c.dtype != torch.int8:
        raise ValueError(f"Expected int8 kv_i8, got {kv_i8_c.dtype}")
    if tuple(kv_i8_c.shape) not in ((rows, expected_kv_cols), (*lead, expected_kv_cols)):
        raise ValueError(
            f"Expected kv_i8 shape {(rows, expected_kv_cols)} or {(*lead, expected_kv_cols)}, got {tuple(kv_i8_c.shape)}"
        )
    if eff_kv_mode == "blk64_i8":
        expected_kv_blks = (hc + 1) * (dim // 64)
        if kv_sc_c.dtype != torch.uint8:
            raise ValueError(f"kv_mode='blk64_i8' requires uint8 kv_sc, got {kv_sc_c.dtype}")
        if tuple(kv_sc_c.shape) not in ((rows, expected_kv_blks), (*lead, expected_kv_blks)):
            raise ValueError(
                f"kv_mode='blk64_i8' expects kv_sc shape {(rows, expected_kv_blks)} or {(*lead, expected_kv_blks)}, "
                f"got {tuple(kv_sc_c.shape)}"
            )
    else:
        if kv_sc_c.dtype != torch.float32:
            raise ValueError(f"kv_mode='i8' requires float32 kv_sc, got {kv_sc_c.dtype}")
        if tuple(kv_sc_c.shape) not in ((rows,), tuple(lead)):
            raise ValueError(
                f"kv_mode='i8' expects kv_sc shape {(rows,)} or {tuple(lead)}, got {tuple(kv_sc_c.shape)}"
            )
    if compiled is not None:
        compiled_kv_mode = dict(compiled.source.tile_config).get("kv_mode")
        if compiled_kv_mode is not None and compiled_kv_mode != eff_kv_mode:
            raise ValueError(
                f"Compiled kernel kv_mode={compiled_kv_mode!r} does not match resolved kv_mode={eff_kv_mode!r}"
            )
    dev_idx, st = _resolve_sm120_stream_and_dev(hq_c, stream)
    w_mode: Literal["f32", "bf16"] = "bf16" if qk_weight.dtype == torch.bfloat16 else "f32"
    ker = compiled or get_default_sm120_jit_cache().get_or_compile(
        emit_sm120_engram_qk_gate_blk64_i8_cuda(
            dim=dim, hc_mult=hc, eps=eps, qk_weight_mode=w_mode, kv_mode=eff_kv_mode
        ),
        device=dev_idx,
    )
    if h_q_out is None:
        h_q_out = hq_c if inplace else torch.empty_like(hq_c)
    if h_s_out is None:
        h_s_out = hs_c if inplace else torch.empty_like(hs_c)
    with torch.cuda.device(hq_c.device):
        ker.launch(
            (hc, rows, 1),
            [
                kv_i8_c.data_ptr(), kv_sc_c.data_ptr(),
                hq_c.data_ptr(), hs_c.data_ptr(), qk_weight.contiguous().data_ptr(),
                h_q_out.data_ptr(), h_s_out.data_ptr(), rows, int(prng_seed) & 0xFFFFFFFF,
            ],
            stream=st,
        )
    return h_q_out, h_s_out


def run_sm120_compressor_i8(
    x_i8: Any,
    x_sc: Any,
    wkv_i8: Any,
    wkv_sc: Any,
    norm_w: Any | None,
    *,
    wgate_i8: Any | None = None,
    wgate_sc: Any | None = None,
    norm_w_sc: float | None = None,
    act_mode: Literal["i8", "blk64_i8"] | None = None,
    cos_i16: Any | None = None,
    sin_i16: Any | None = None,
    rope_dim: int = 0,
    eps: float = 1e-20,
    prng_seed: int = 0,
    dst_slots: Any | None = None,
    out_fp4: Any | None = None,
    out_sf: Any | None = None,
    out_gscale: Any | None = None,
    out_latent_i8: Any | None = None,
    out_latent_sc: Any | None = None,
    return_latent: bool = False,
    compiled: Sm120CompiledKernel | None = None,
    stream: int | None = None,
) -> tuple[Any, ...]:
    """Launch SM 120 INT8-wire KV compressor emitting NVFP4 compressed KV (plus optional pre-RoPE INT8 latent)."""
    import torch

    xc = x_i8.contiguous()
    xsc_c = x_sc.contiguous()
    if wgate_i8 is not None:
        if xc.ndim < 3:
            raise ValueError(f"Expected x_i8 [..., ratio, dim] when wgate_i8 is provided, got shape {tuple(xc.shape)}")
        lead = xc.shape[:-2]
        ratio = int(xc.shape[-2])
        d_in = int(xc.shape[-1])
    else:
        lead = xc.shape[:-1]
        ratio = 1
        d_in = int(xc.shape[-1])
    n_blocks = int(math.prod(lead))
    seq_blocks = int(lead[-1]) if len(lead) >= 2 else n_blocks
    d_out = int(wkv_i8.shape[0])
    dev_idx, st = _resolve_sm120_stream_and_dev(xc, stream)
    w_mode: Literal["bf16", "i8"] = "i8" if (norm_w is not None and norm_w.dtype == torch.int8) else "bf16"
    a_mode: Literal["i8", "blk64_i8"] = (
        act_mode if act_mode is not None else ("blk64_i8" if xsc_c.dtype == torch.uint8 else "i8")
    )
    if w_mode == "i8" and norm_w_sc is None:
        raise ValueError("norm_w_sc is required when norm_w is int8")
    ker = compiled or get_default_sm120_jit_cache().get_or_compile(
        emit_sm120_compressor_i8_cuda(dim=d_in, head_dim=d_out, compress_ratio=ratio, eps=eps, weight_mode=w_mode, act_mode=a_mode),
        device=dev_idx,
    )
    if out_fp4 is None:
        out_fp4 = torch.empty((*lead, d_out // 2), dtype=torch.uint8, device=xc.device)
    if out_sf is None:
        out_sf = torch.empty((*lead, d_out // 16), dtype=torch.uint8, device=xc.device)
    if out_gscale is None:
        out_gscale = torch.empty(lead, dtype=torch.float32, device=xc.device)
    if return_latent:
        if out_latent_i8 is None:
            out_latent_i8 = torch.empty((*lead, d_out), dtype=torch.int8, device=xc.device)
        if out_latent_sc is None:
            out_latent_sc = torch.empty(lead, dtype=torch.float32, device=xc.device)
    eff_rd = int(rope_dim) if rope_dim > 0 else (int(cos_i16.shape[-1]) * 2 if cos_i16 is not None else 0)
    args: list[Any] = [xc.data_ptr(), xsc_c.data_ptr(), wkv_i8.contiguous().data_ptr(), wkv_sc.contiguous().data_ptr()]
    if ratio > 1:
        assert wgate_i8 is not None and wgate_sc is not None
        args.extend([wgate_i8.contiguous().data_ptr(), wgate_sc.contiguous().data_ptr()])
    args.append(0 if norm_w is None else int(norm_w.contiguous().data_ptr()))
    if w_mode == "i8":
        args.append(float(norm_w_sc))
    args.extend([
        0 if cos_i16 is None else int(cos_i16.contiguous().data_ptr()),
        0 if sin_i16 is None else int(sin_i16.contiguous().data_ptr()),
        out_fp4.data_ptr(), out_sf.data_ptr(), out_gscale.data_ptr(),
        0 if out_latent_i8 is None else int(out_latent_i8.data_ptr()),
        0 if out_latent_sc is None else int(out_latent_sc.data_ptr()),
        0 if dst_slots is None else int(dst_slots.contiguous().data_ptr()),
        n_blocks, seq_blocks, eff_rd, int(prng_seed) & 0xFFFFFFFF,
    ])
    with torch.cuda.device(xc.device):
        ker.launch((n_blocks, 1, 1), args, stream=st)
    if return_latent:
        return out_fp4, out_sf, out_gscale, out_latent_i8, out_latent_sc
    return out_fp4, out_sf, out_gscale


def run_sm120_indexer_i8(
    q_i8: Any,
    q_sc: Any,
    k_i8: Any,
    k_sc: Any,
    *,
    weights_f32: Any | None = None,
    x_i8: Any | None = None,
    x_sc: Any | None = None,
    x_act_mode: Literal["i8", "blk64_i8"] | None = None,
    wp_i8: Any | None = None,
    wp_sc: Any | None = None,
    weight_scale: float = 1.0,
    cand_mask: Any | None = None,
    compress_lens: Any | None = None,
    topk: int = 512,
    idx_offset: int = 0,
    cand_topk_blocks: int = 0,
    cand_block_size: int = 0,
    scores_ws: Any | None = None,
    topk_idxs_out: Any | None = None,
    cand_out: Any | None = None,
    return_cand: bool = False,
    compiled: Sm120CompiledKernel | None = None,
    stream: int | None = None,
) -> Any:
    """Launch SM 120 INT8 sparse indexer -> ``topk_idxs [B, S, topk] int32`` (or ``(topk_idxs, cand_out)``)."""
    import torch

    qc = q_i8.contiguous()
    kc = k_i8.contiguous()
    if qc.ndim != 4 or kc.ndim != 3:
        raise ValueError(f"Expected q_i8 [B, S, H, D] and k_i8 [B, N_k, D], got {tuple(qc.shape)} and {tuple(kc.shape)}")
    bsz, seqlen, nh, hd = (int(qc.size(0)), int(qc.size(1)), int(qc.size(2)), int(qc.size(3)))
    n_k = int(kc.size(1))
    fuse_wp = wp_i8 is not None
    x_dim = int(x_i8.shape[-1]) if (fuse_wp and x_i8 is not None) else 5120
    xa_mode: Literal["i8", "blk64_i8"] = (
        x_act_mode if x_act_mode is not None else ("blk64_i8" if (x_sc is not None and x_sc.dtype == torch.uint8) else "i8")
    )
    dev_idx, st = _resolve_sm120_stream_and_dev(qc, stream)
    ker = compiled or get_default_sm120_jit_cache().get_or_compile(
        emit_sm120_indexer_i8_cuda(n_heads=nh, head_dim=hd, fuse_weights_proj=fuse_wp, x_dim=x_dim, x_act_mode=xa_mode),
        device=dev_idx,
    )
    if scores_ws is None:
        scores_ws = torch.empty((bsz, seqlen, max(1, n_k)), dtype=torch.float32, device=qc.device)
    if topk_idxs_out is None:
        topk_idxs_out = torch.empty((bsz, seqlen, int(topk)), dtype=torch.int32, device=qc.device)
    if return_cand and cand_out is None:
        cand_out = torch.empty((bsz, seqlen, max(1, n_k)), dtype=torch.uint8, device=qc.device)
    args: list[Any] = [qc.data_ptr(), q_sc.contiguous().data_ptr(), kc.data_ptr(), k_sc.contiguous().data_ptr()]
    if fuse_wp:
        assert x_i8 is not None and x_sc is not None and wp_i8 is not None and wp_sc is not None
        args.extend([x_i8.contiguous().data_ptr(), x_sc.contiguous().data_ptr(), wp_i8.contiguous().data_ptr(), wp_sc.contiguous().data_ptr(), float(weight_scale)])
    else:
        assert weights_f32 is not None
        args.append(weights_f32.contiguous().data_ptr())
    args.extend([
        0 if cand_mask is None else int(cand_mask.contiguous().data_ptr()),
        0 if compress_lens is None else int(compress_lens.to(torch.int32).contiguous().data_ptr()),
        scores_ws.data_ptr(),
        topk_idxs_out.data_ptr(),
        0 if cand_out is None else int(cand_out.data_ptr()),
        bsz, seqlen, n_k, int(topk), int(idx_offset), int(cand_topk_blocks), int(cand_block_size),
    ])
    with torch.cuda.device(qc.device):
        ker.launch((seqlen, bsz, 1), args, stream=st)
    return (topk_idxs_out, cand_out) if return_cand else topk_idxs_out


def run_sm120_gumbel_max_i32(
    logits_i32: Any,
    *,
    logit_scale: Any | None = None,
    temperature: float = 0.0,
    prng_seed: int = 0x12345678,
    out_token_id: Any | None = None,
    compiled: Sm120CompiledKernel | None = None,
    stream: int | None = None,
) -> Any:
    """Launch SM 120 int32-logits argmax / mantissa-form FFMA Gumbel-Max sampler -> ``int32`` token IDs."""
    import torch

    lc = logits_i32.contiguous()
    lead = lc.shape[:-1]
    vocab = int(lc.shape[-1])
    rows = int(math.prod(lead))
    dev_idx, st = _resolve_sm120_stream_and_dev(lc, stream)
    ker = compiled or get_default_sm120_jit_cache().get_or_compile(
        emit_sm120_gumbel_max_i32_cuda(), device=dev_idx
    )
    if out_token_id is None:
        out_token_id = torch.empty(lead, dtype=torch.int32, device=lc.device)
    sc_ptr = 0 if logit_scale is None else int(logit_scale.contiguous().data_ptr())
    with torch.cuda.device(lc.device):
        ker.launch(
            (rows, 1, 1),
            [lc.data_ptr(), sc_ptr, out_token_id.data_ptr(), rows, vocab, float(temperature), int(prng_seed) & 0xFFFFFFFF],
            stream=st,
        )
    return out_token_id


__all__ = [
    "EpilogueOp", "Sm120CompiledKernel", "Sm120JitCache", "Sm120JitKernelSource",
    "emit_sm120_compressor_i8_cuda", "emit_sm120_engram_qk_gate_blk64_i8_cuda",
    "emit_sm120_gumbel_max_i32_cuda", "emit_sm120_hc_mix_pre_norm_cuda",
    "emit_sm120_hc_post_blk64_i8_cuda", "emit_sm120_hc_sinkhorn_cuda",
    "emit_sm120_i8_transfer_fold_cuda", "emit_sm120_indexer_i8_cuda",
    "emit_sm120_kv_norm_rope_nvfp4_cuda", "emit_sm120_kv_quant_nvfp4_cuda",
    "emit_sm120_moe_router_i8_cuda", "emit_sm120_monoid_fold_cuda",
    "emit_sm120_nvfp4_mqa_splitkv_combine_cuda", "emit_sm120_nvfp4_mqa_tc_sparse_attn_cuda",
    "emit_sm120_nvfp4_sparse_attn_cuda", "emit_sm120_q_rope_i8_cuda",
    "emit_sm120_quant_blk64_i8_cuda", "emit_sm120_sparse_attn_cuda",
    "emit_sm120_swar_i8_gumbel_max_wire_cuda", "emit_sm120_swar_i8_residual_add_wire_cuda",
    "emit_sm120_swar_i8_rmsnorm_wire_cuda", "emit_sm120_swar_i8_swiglu_wire_cuda",
    "emit_sm120_swar_i8_weighted_sum_k_cuda", "emit_sm120_swar_rmsnorm_blk64_cuda",
    "emit_sm120_swar_weighted_sum_k_blk64_i8_cuda", "emit_sm120_swar_weighted_sum_k_i8_cuda",
    "emit_sm120_wire_codec_kernels", "get_default_sm120_jit_cache",
    "lower_chunked_c2_affine_scan_to_sm120_cuda", "lower_tile_monoid_to_sm120_cuda",
    "normalize_epilogue_ops", "precompute_rope_q14_tables", "quantize_per_channel_i8",
    "run_sm120_compressor_i8", "run_sm120_engram_qk_gate_blk64_i8",
    "run_sm120_gumbel_max_i32", "run_sm120_hc_mix_pre_norm",
    "run_sm120_hc_post_blk64_i8", "run_sm120_indexer_i8",
    "run_sm120_kv_norm_rope_nvfp4", "run_sm120_moe_router_i8",
    "run_sm120_nvfp4_sparse_attn_i8", "run_sm120_q_rope_i8",
    "run_sm120_quant_blk64_i8", "run_sm120_swar_i8_swiglu_wire",
    "run_sm120_swar_rmsnorm_blk64", "run_sm120_swar_weighted_sum_k_blk64_i8",
    "run_sm120_swar_weighted_sum_k_i8",
    "select_sm120_mqa_split_kv",
]
