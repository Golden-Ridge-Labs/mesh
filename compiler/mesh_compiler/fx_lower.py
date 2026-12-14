# SPDX-License-Identifier: Apache-2.0
"""Backend-Agnostic Table-Driven PyTorch FX / Einsum -> Factored MeshIRGraph Lifter."""

from __future__ import annotations

from .node_annotations import NodeAnnotations

from .operation_types import IndexMapKind, PointwiseKind, CollectiveAlgebra, TransportKind, MonoidKind, PureMonoid

from .codec_types import ScaleGranularity, ExecCodomain

import math
import operator
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, cast

import torch
import torch.fx as fx
import torch.nn as nn
from torch.export.graph_signature import InputKind

from . import abi_schema as _a
from .abi_schema import (
    AtomId, CodecDescriptor, MG_OP_AIR_KERNEL, MG_OP_DRAFT_GATHER_GQA_BWD,
    MG_OP_DRAFT_GATHER_GQA_BWD_CTX, MG_OP_DRAFT_GATHER_GQA_FWD,
    MG_OP_LM_HEAD_TOPK_CE_BWD, MG_OP_OPT_ADAMW, MG_OP_OPT_MUON_NS, ScaleFmt,
)
from .algebra import (
    MAX_COMBINE_IR, MIN_COMBINE_IR, ONLINE_LSE_COMBINE_IR, builtin_combine_ir,
    SUM_COMBINE_IR, ContractOp, FrameCastOp, IndexMapOp, MonoidCombineIR, PointwiseOp, RowFoldOp,
    scalar_expr_from_op, ScalarBinary, ScalarConst, ScalarVar, ScanOp, Stream2COp, TileOp, TransferOp, tile_op_label,
)
from .basis_gauge_types import IDENTITY_BASIS, RAD_FWHT64_BASIS, OrthoBasis
from .codec_algebra import (
    ATOM_FP16, ATOM_FP32, ATOM_FP8_E4M3, ATOM_INT8, ATOM_WIRE_BF16, AtomKind,
    BlockSplitSum, CodecAtom, CodecExpr, DataDomain, KVCacheCodec, ResidualCode,
    SparseOutlierSplit, SubspaceSplitSum, lower_expr_to_descriptor,
    parse_codec_expr, project_codec_expr,
)
from .contract_ir import (
    DENSE_ATOM, codec_carrier,
    EpilogueSpec, IndexGatherSpec, MixedTensorDomain, StreamingSoftmaxContract, TensorAtom,
    TensorContract, row_major_strides,
)
from .fabric_flow_ir import ClusterCollectiveSpec
from .hardware_model import NodeArch, get_node_arch
from .numerics_ir import (
    COLLECTIVE_ALIASES as _COLLECTIVE_ALIASES,
    EW_SUB_TO_OP as _EW_SUB_TO_OP,
    IRNode, IRValue, MeshIRGraph, PhaseDomain, SOURCE_DTYPE, SourceCall, run_numerics_ir_pipeline,
)
from .tile_monoid_ir import (
    AffineGuard, DualViewPayloadMorphism, EpilogueNode, IndirectTileDomain,
    LayoutMorphism, MapCoordNode, MonoidFoldNode, MonoidSpec, TensorType,
    TileMonoidProgram, lift_affine_scan_to_tile_ir, lift_contract_to_tile_ir,
    lift_matrix_scan_to_tile_ir, lift_paged_attention_to_tile_ir,
    lift_pointwise_to_tile_ir, lift_recurrent_carry_to_tile_ir,
    lift_repr_convert_to_tile_ir, lift_rms_norm_to_tile_ir, lift_rope_to_tile_ir,
    lift_streaming_fold_to_tile_ir, lift_streaming_softmax_to_tile_ir, lift_transfer_to_tile_ir,
    lift_welford_to_tile_ir, sum_monoid,
)

FX_OP_OPAQUE_USE: int = 1004
_ARENA_ALIGN_BYTES: int = 256
_BF16_DESC = CodecDescriptor(AtomId.BF16, ScaleFmt.NONE)
_FP32_DESC = CodecDescriptor(AtomId.FP32, ScaleFmt.NONE)
_FP16_DESC = CodecDescriptor(AtomId.FP16, ScaleFmt.NONE)
_FP8_DESC = CodecDescriptor(AtomId.FP8_E4M3, ScaleFmt.NONE)
_INT8_DESC = CodecDescriptor(AtomId.INT8_SYM, ScaleFmt.NONE)

def _op_set(prefixes: tuple[str, ...], stem: str) -> frozenset[str]:
    return frozenset(f"{p}::{stem}{suf}" for p in prefixes for suf in ("", ".default"))

FUNCTIONAL_ADD_TARGETS = frozenset({"aten::add.Tensor", "aten::add.Scalar", "aten::add", "torch.add", "operator.add"})
FUNCTIONAL_MUL_TARGETS = frozenset({"aten::mul.Tensor", "aten::mul.Scalar", "aten::mul", "torch.mul", "operator.mul"})
FUNCTIONAL_SUB_TARGETS = frozenset({"aten::sub.Tensor", "aten::sub.Scalar", "aten::sub", "torch.sub", "operator.sub", "aten::rsub.Tensor", "aten::rsub.Scalar", "aten::rsub"})
FUNCTIONAL_RMS_NORM_TARGETS = _op_set(("vllm_ir", "mesh"), "rms_norm")
FUNCTIONAL_LINEAR_TARGETS = frozenset({"aten::linear.default", "aten::linear", "torch._C._nn.linear", "linear"})
FUNCTIONAL_MM_TARGETS = _op_set(("aten",), "mm") | _op_set(("aten",), "matmul") | frozenset({"torch.matmul", "torch.mm", "operator.matmul", "matmul", "mm"})
FUNCTIONAL_BMM_TARGETS = _op_set(("aten",), "bmm") | frozenset({"torch.bmm", "bmm"})
FUNCTIONAL_ADDMM_TARGETS = _op_set(("aten",), "addmm") | frozenset({"torch.addmm", "addmm"})
DRAFT_GATHER_GQA_FWD_TARGETS = _op_set(("mesh", "vllm_sasser"), "draft_gather_gqa_fwd")
DRAFT_GATHER_GQA_BWD_TARGETS = _op_set(("mesh", "vllm_sasser"), "draft_gather_gqa_bwd")
DRAFT_GATHER_GQA_BWD_CTX_TARGETS = _op_set(("mesh", "vllm_sasser"), "draft_gather_gqa_bwd_ctx")
LM_HEAD_TOPK_CE_BWD_TARGETS = _op_set(("mesh", "vllm_sasser"), "lm_head_topk_ce_bwd")
OPT_ADAMW_TARGETS = _op_set(("mesh", "vllm_sasser"), "opt_adamw_step")
OPT_MUON_NS_TARGETS = _op_set(("mesh", "vllm_sasser"), "opt_muon_ns_step")
_DRAFT_MASK_MODE_MAP = {"parallel": 0, "causal": 1, "block_recurrent": 2}
_SourceType = tuple[int, CodecExpr | None, CodecDescriptor | None]
_SOURCE_TYPES: dict[str, _SourceType] = {
    "bfloat16": (_a.MG_DTYPE_BF16, ATOM_WIRE_BF16, _BF16_DESC),
    "float16": (_a.MG_DTYPE_F16, ATOM_FP16, _FP16_DESC),
    "float32": (_a.MG_DTYPE_F32, ATOM_FP32, _FP32_DESC),
    "float8_e4m3fn": (SOURCE_DTYPE, ATOM_FP8_E4M3, _FP8_DESC),
    "int8": (_a.MG_DTYPE_U32, ATOM_INT8, _INT8_DESC),
    "int32": (_a.MG_DTYPE_I32, None, None),
    "int64": (_a.MG_DTYPE_I32, None, None),
    "uint8": (_a.MG_DTYPE_U32, None, None),
    "bool": (_a.MG_DTYPE_U32, None, None),
}
_CANON_TARGETS: dict[Any, str] = {
    operator.add: "operator.add", operator.mul: "operator.mul", operator.sub: "operator.sub",
    operator.matmul: "operator.matmul", operator.getitem: "operator.getitem",
    torch.add: "torch.add", torch.mul: "torch.mul", torch.sub: "torch.sub",
    torch.matmul: "torch.matmul", torch.mm: "torch.mm", torch.bmm: "torch.bmm", torch.addmm: "torch.addmm",
    torch.nn.functional.linear: "aten::linear.default", torch.nn.functional.silu: "aten::silu.default",
    torch.nn.functional.gelu: "aten::gelu.default", torch.nn.functional.relu: "aten::relu.default",
    torch.tanh: "aten::tanh.default", torch.sigmoid: "aten::sigmoid.default",
    torch.nn.functional.embedding: "aten::embedding.default",
    torch.nn.functional.scaled_dot_product_attention: "aten::scaled_dot_product_attention.default",
    torch.reshape: "aten::reshape.default", torch.broadcast_to: "aten::broadcast_to.default",
    torch.copysign: "aten::copysign.Tensor", torch.flatten: "aten::flatten.using_ints",
    torch.squeeze: "aten::squeeze.default", torch.unsqueeze: "aten::unsqueeze.default",
    torch.square: "aten::square.default", torch.abs: "aten::abs.default", torch.clamp_min: "aten::clamp_min.default",
    torch.cat: "aten::cat.default", torch.transpose: "aten::transpose.int", torch.permute: "aten::permute.default",
    torch.zeros: "aten::zeros.default", torch.zeros_like: "aten::zeros_like.default",
    torch.sum: "aten::sum.dim_IntList", torch.mean: "aten::mean.dim",
    torch.amax: "aten::amax.default", torch.amin: "aten::amin.default",
    torch.logsumexp: "aten::logsumexp.default",
}
if hasattr(torch.nn.functional, "rms_norm"):
    _CANON_TARGETS[torch.nn.functional.rms_norm] = "aten::rms_norm.default"

# 1. Dtype, Shape, Target & Pattern Helpers
def _align_up(value: int, align: int = _ARENA_ALIGN_BYTES) -> int:
    return 0 if value <= 0 else ((value + align - 1) // align) * align
def _arg_int(val: Any) -> int: return int(val)
def _arg_float(val: Any) -> float: return float(val)
def torch_nbytes(shape: tuple[int, ...], dt: torch.dtype) -> int: return math.prod(shape) * dt.itemsize
def shape_nbytes(shape: tuple[int, ...] | None, dt: torch.dtype | None) -> int:
    return 0 if dt is None or shape is None or any(s < 0 for s in shape) else torch_nbytes(shape, dt)
def extract_const_float(val: Any) -> float | None: return float(val) if (isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))) else None
def leading_m_from_dims(dims: tuple[int | None, ...]) -> int: return 1 if len(dims) <= 1 else (-1 if any(d is None for d in dims[:-1]) else math.prod(int(d) for d in dims[:-1] if d is not None))
def shapes_structurally_equal(raw_a: tuple[Any, ...] | None, raw_b: tuple[Any, ...] | None) -> bool: return raw_a is not None and raw_b is not None and len(raw_a) == len(raw_b) and all((a is b) or (a == b if isinstance(a, int) and isinstance(b, int) else str(a) == str(b)) for a, b in zip(raw_a, raw_b))

def _source_type(dt: torch.dtype | None) -> _SourceType:
    return _SOURCE_TYPES.get(str(dt).removeprefix("torch."), (SOURCE_DTYPE, None, None))

def torch_to_mg_dtype(dt: torch.dtype | None) -> int:
    return _source_type(dt)[0]

def target_name(target: Any) -> str:
    if target in _CANON_TARGETS: return _CANON_TARGETS[target]
    if isinstance(target, str): return target
    if hasattr(target, "name"):
        try: return str(target.name())
        except TypeError: pass
    return str(getattr(target, "_qualified_op_name", getattr(target, "__qualname__", target)))

def is_op(node: fx.Node, *suffixes: str) -> bool:
    if node.op != "call_function": return False
    tn = target_name(node.target)
    return any(tn == s or tn.startswith(s + ".") for s in suffixes)

def is_exact_target(node: fx.Node, allowed: frozenset[str]) -> bool:
    return node.op == "call_function" and target_name(node.target) in allowed

def node_meta_info_sym(node: fx.Node) -> tuple[tuple[int | None, ...] | None, torch.dtype | None, torch.device | None, tuple[Any, ...] | None]:
    src = node.meta.get("val") if isinstance(node.meta.get("val"), torch.Tensor) else node.meta.get("tensor_meta")
    if src is not None and hasattr(src, "shape"):
        raw = tuple(src.shape)
        return tuple(int(s) if (isinstance(s, int) and not isinstance(s, bool)) else None for s in raw), node.meta.get("mesh_operand_dtype", getattr(src, "dtype", None)), getattr(src, "device", None), raw
    return None, None, None, None

def node_meta_info(node: fx.Node) -> tuple[tuple[int, ...] | None, torch.dtype | None, torch.device | None]:
    dims, dt, dev, _ = node_meta_info_sym(node)
    return (None, dt, dev) if (dims is None or any(d is None for d in dims)) else (tuple(int(d) for d in dims if d is not None), dt, dev)

def extract_2d_transpose_source(node: fx.Node) -> fx.Node | None:
    if node.op not in ("call_function", "call_method") or not node.args or not isinstance(node.args[0], fx.Node): return None
    src, tn = node.args[0], (f"aten::{node.target}" if node.op == "call_method" else target_name(node.target))
    sh, _, _ = node_meta_info(src)
    if sh is None or len(sh) != 2: return None
    if tn in ("aten::t.default", "aten::t") and len(node.args) == 1: return src
    if tn in ("aten::transpose.int", "aten::transpose") and len(node.args) >= 3 and isinstance(node.args[1], int) and isinstance(node.args[2], int):
        d0, d1 = node.args[1], node.args[2]
        return src if {d0 if d0 >= 0 else d0 + 2, d1 if d1 >= 0 else d1 + 2} == {0, 1} else None
    if tn in ("aten::permute.default", "aten::permute") and len(node.args) >= 2 and isinstance(node.args[1], (list, tuple)) and len(node.args[1]) == 2:
        da, db = node.args[1]
        if isinstance(da, int) and isinstance(db, int) and (da if da >= 0 else da + 2, db if db >= 0 else db + 2) == (1, 0): return src
    return None

def collect_fx_node_inputs(obj: Any, out: list[str] | list[str | None]) -> None:
    if isinstance(obj, fx.Node): out.append(obj.name)
    elif isinstance(obj, (tuple, list)):
        for x in obj: collect_fx_node_inputs(x, out)
    elif isinstance(obj, dict):
        for x in obj.values(): collect_fx_node_inputs(x, out)

def is_einsum_op(node: fx.Node) -> bool: return node.op == "call_function" and (node.target is torch.einsum or is_op(node, "aten::einsum"))
def unwrap_cast(node: Any) -> Any:
    while isinstance(node, fx.Node) and is_op(node, "aten::_to_copy", "aten::to", "prims::convert_element_type"): node = node.args[0]
    return node

def is_linear_op(node: fx.Node) -> bool:
    if is_op(node, "aten::linear"): return True
    if is_op(node, "aten::mm", "aten::matmul") and len(node.args) >= 2 and isinstance(node.args[1], fx.Node) and is_op(node.args[1], "aten::t", "aten::transpose"):
        w_val = node.args[1].args[0].meta.get("val") if isinstance(node.args[1].args[0], fx.Node) else None
        return not (w_val is not None and len(w_val.shape) > 2)
    return False

def linear_args(node: fx.Node) -> tuple[fx.Node, fx.Node]:
    x_a, w_r = node.args[0], node.args[1]
    w_a = w_r if is_op(node, "aten::linear") else (w_r.args[0] if isinstance(w_r, fx.Node) else None)
    if not (isinstance(x_a, fx.Node) and isinstance(w_a, fx.Node)): raise TypeError(f"Expected fx.Node linear args in {node.name}")
    return x_a, w_a

def linear_bias(node: fx.Node) -> fx.Node | None:
    if not is_op(node, "aten::linear"): return None
    b = node.args[2] if len(node.args) > 2 else node.kwargs.get("bias")
    return b if isinstance(b, fx.Node) else None

def resolve_rms_norm_weight(node: fx.Node) -> tuple[fx.Node, fx.Node | None, float] | None:
    if is_op(node, "mesh::rms_norm", "vllm_ir::rms_norm") and len(node.args) >= 2:
        x, w, eps = node.args[0], node.args[1], extract_const_float(node.args[2] if len(node.args) >= 3 else node.kwargs.get("epsilon", node.kwargs.get("eps", 1e-6)))
        return (x, w, eps) if (isinstance(x, fx.Node) and (w is None or isinstance(w, fx.Node)) and eps is not None) else None
    if is_op(node, "aten::rms_norm") and node.args:
        x, w = node.args[0], node.args[2] if len(node.args) > 2 else node.kwargs.get("weight")
        er = node.args[3] if len(node.args) > 3 else node.kwargs.get("eps", 1e-6)
        eps = 1e-6 if er is None else extract_const_float(er)
        return (x, w, eps) if (isinstance(x, fx.Node) and (w is None or isinstance(w, fx.Node)) and eps is not None) else None
    return None

def match_gated_ffn_pattern(node: fx.Node) -> tuple[fx.Node, fx.Node, fx.Node, int, fx.Node, fx.Node, fx.Node] | None:
    if not is_exact_target(node, FUNCTIONAL_MUL_TARGETS) or len(node.args) != 2 or not all(isinstance(a, fx.Node) for a in node.args): return None
    for act_c, up_c in ((unwrap_cast(node.args[0]), unwrap_cast(node.args[1])), (unwrap_cast(node.args[1]), unwrap_cast(node.args[0]))):
        if isinstance(act_c, fx.Node) and isinstance(up_c, fx.Node) and is_op(act_c, "aten::silu", "aten::gelu"):
            gc = unwrap_cast(act_c.args[0]) if act_c.args else None
            if isinstance(gc, fx.Node) and is_linear_op(gc) and linear_bias(gc) is None and is_linear_op(up_c) and linear_bias(up_c) is None:
                gx, gw = linear_args(gc); ux, uw = linear_args(up_c)
                if gx is ux: return gx, gw, uw, int(is_op(act_c, "aten::silu")), gc, act_c, up_c
    return None

def match_attention_pattern(node: fx.Node) -> dict[str, Any] | None:
    if is_op(node, "aten::scaled_dot_product_attention"):
        return {"kind": "sdpa", "node": node, "q": node.args[0] if len(node.args) > 0 else None, "k": node.args[1] if len(node.args) > 1 else None, "v": node.args[2] if len(node.args) > 2 else None, "is_causal": bool(node.args[5] if len(node.args) > 5 else node.kwargs.get("is_causal", False)), "scale": node.args[6] if len(node.args) > 6 else node.kwargs.get("scale")}
    for kind, op_s in (("kv_sdpa_decode", "mesh::kv_sdpa_decode"), ("paged_mixed_attention", "mesh::paged_mixed_attention"), ("inkling2_dense_attn_fwd", "mesh::inkling2_dense_attn_fwd")):
        if is_op(node, op_s): return {"kind": kind, "node": node}
    return {"kind": "draft_gather_gqa_fwd", "node": node} if is_exact_target(node, DRAFT_GATHER_GQA_FWD_TARGETS) else None

def parse_draft_mask_mode(mask_mode: int | str | None = None, *, causal_draft: bool = False) -> int:
    if mask_mode is None: return 1 if causal_draft else 0
    if isinstance(mask_mode, int) and not isinstance(mask_mode, bool):
        if mask_mode not in (0, 1, 2): raise ValueError(f"Unsupported draft mask_mode int: {mask_mode}")
        return 1 if (mask_mode == 0 and causal_draft) else mask_mode
    if (key := str(mask_mode).strip().lower()) not in _DRAFT_MASK_MODE_MAP: raise ValueError(f"Unsupported draft mask_mode={mask_mode!r}")
    return 1 if (_DRAFT_MASK_MODE_MAP[key] == 0 and causal_draft) else _DRAFT_MASK_MODE_MAP[key]

# 2. Inlined Einsum Desugaring
def normalize_einsum_equation(equation: str, shapes: Sequence[tuple[int, ...]]) -> tuple[list[str], str]:
    eq = equation.replace(" ", "")
    if "->" in eq:
        lhs, rhs = eq.split("->", 1); explicit = True
    else:
        lhs, rhs, explicit = eq, "", False
    in_subs = lhs.split(",")
    if len(in_subs) != len(shapes): raise ValueError(f"Einsum {equation!r} expects {len(in_subs)} operands, got {len(shapes)}")
    avail = [c for c in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ" if c not in set(eq)]
    max_ell = max((len(sh) - len(s.split("...", 1)[0]) - len(s.split("...", 1)[1]) for s, sh in zip(in_subs, shapes) if "..." in s), default=0)
    ell, norm_in = avail[:max_ell], []
    for s, sh in zip(in_subs, shapes):
        if "..." in s:
            bef, aft = s.split("...", 1); n_ell = len(sh) - len(bef) - len(aft)
            if n_ell < 0: raise ValueError(f"Einsum subscript {s!r} exceeds rank {len(sh)}")
            norm_in.append(bef + "".join(ell[max_ell - n_ell :]) + aft)
        elif len(s) != len(sh): raise ValueError(f"Einsum subscript {s!r} rank mismatch vs {sh}")
        else: norm_in.append(s)
    if explicit: return norm_in, rhs.replace("...", "".join(ell)) if "..." in rhs else rhs
    counts: dict[str, int] = {}
    for s in norm_in:
        for ch in s: counts[ch] = counts.get(ch, 0) + 1
    return norm_in, "".join(ell) + "".join(sorted(c for c, n in counts.items() if n == 1 and c not in set(ell)))

def _contiguous_group_stride(axes: str, sub: str, shape: tuple[int, ...], strides: tuple[int, ...]) -> tuple[int, int] | None:
    if not axes: return (1, 0)
    pos = [sub.index(c) for c in axes]
    dims, sts = [int(shape[p]) for p in pos], [int(strides[p]) for p in pos]
    if len(pos) == 1: return (dims[0], sts[0])
    expected = sts[-1]
    for d, st in zip(reversed(dims), reversed(sts)):
        if d > 1 and st != expected: return None
        expected *= d
    return (math.prod(dims), sts[-1])

def desugar_unary_einsum_permute(equation: str, a_shape: tuple[int, ...]) -> tuple[int, ...] | None:
    (a_sub,), out_sub = normalize_einsum_equation(equation, [a_shape])
    return tuple(a_sub.index(c) for c in out_sub) if (len(a_sub) == len(out_sub) and set(a_sub) == set(out_sub) and len(set(a_sub)) == len(a_sub)) else None

def desugar_binary_einsum(
    equation: str, a_shape: tuple[int, ...], b_shape: tuple[int, ...], *,
    a_strides: tuple[int, ...] | None = None, b_strides: tuple[int, ...] | None = None, epilogue: EpilogueSpec | None = None,
) -> TensorContract | None:
    (a_sub, b_sub), out_sub = normalize_einsum_equation(equation, [a_shape, b_shape])
    if any(len(set(s)) != len(s) for s in (a_sub, b_sub, out_sub)): return None
    a_st, b_st = a_strides or row_major_strides(a_shape), b_strides or row_major_strides(b_shape)
    dm: dict[str, int] = {c: int(d) for c, d in zip(a_sub, a_shape)}
    for c, d in zip(b_sub, b_shape):
        di = int(d)
        if c in dm and dm[c] != di:
            if dm[c] == 1: dm[c] = di
            elif di != 1: return None
        else: dm[c] = di
    out_sh = tuple(dm[c] for c in out_sub)
    out_st, sa, sb, so = row_major_strides(out_sh), set(a_sub), set(b_sub), set(out_sub)
    ks = (sa & sb) - so
    if not ks or (sa - sb - so) or (sb - sa - so): return None
    b_ax, m_ax, n_ax, k_ax = [c for c in out_sub if c in sa and c in sb], [c for c in out_sub if c in sa and c not in sb], [c for c in out_sub if c in sb and c not in sa], [c for c in a_sub if c in ks]

    def _try(ba: list[str], ma: list[str], na: list[str], ka: list[str]) -> TensorContract | None:
        ms, ns, kstr = "".join(ma), "".join(na), "".join(ka)
        gs = (_contiguous_group_stride(ms, a_sub, a_shape, a_st), _contiguous_group_stride(kstr, a_sub, a_shape, a_st), _contiguous_group_stride(kstr, b_sub, b_shape, b_st), _contiguous_group_stride(ns, b_sub, b_shape, b_st), _contiguous_group_stride(ms, out_sub, out_sh, out_st), _contiguous_group_stride(ns, out_sub, out_sh, out_st))
        if any(g is None for g in gs): return None
        (M, sam), (Ka, sak), (Kb, sbk), (N, sbn), (Mo, som), (No, son) = (g for g in gs if g is not None)
        if Ka != Kb or M != Mo or N != No or (son != 1 and N > 1): return None
        ep = epilogue or EpilogueSpec()
        return TensorContract(
            tuple(int(x) for x in a_shape), tuple(int(x) for x in b_shape), out_sh, tuple(dm[c] for c in ba),
            tuple(a_st[a_sub.index(c)] if (c in a_sub and a_shape[a_sub.index(c)] > 1) else 0 for c in ba),
            tuple(b_st[b_sub.index(c)] if (c in b_sub and b_shape[b_sub.index(c)] > 1) else 0 for c in ba),
            tuple(out_st[out_sub.index(c)] for c in ba), M, N, Ka, sam if M > 1 else Ka, sak if Ka > 1 else 1,
            sbk if Kb > 1 else 1, sbn if N > 1 else Kb, som if M > 1 else N, son if N > 1 else 1,
            (sam == 1 and sak != 1) if (M > 1 and Ka > 1) else False, (sbk == 1 and sbn != 1) if (N > 1 and Kb > 1) else (sbk <= sbn),
            m_dims=tuple(dm[c] for c in ma) if ma else (1,), m_strides_a=tuple(a_st[a_sub.index(c)] for c in ma) if ma else (Ka,),
            m_strides_o=tuple(out_st[out_sub.index(c)] for c in ma) if ma else (N,), epilogue=ep,
        )

    cands = [(b_ax, m_ax, n_ax, k_ax)] + [(b_ax + m_ax[:s], m_ax[s:], n_ax, k_ax) for s in range(1, len(m_ax))] + [(b_ax + n_ax[:s], m_ax, n_ax[s:], k_ax) for s in range(1, len(n_ax))]
    return next((r for args in cands if (r := _try(*args)) is not None), None)

def decompose_multi_einsum(equation: str, shapes: Sequence[tuple[int, ...]]) -> list[tuple[str, int, int]]:
    norm_in, out_sub = normalize_einsum_equation(equation, shapes)
    if len(norm_in) == 2: return [(f"{norm_in[0]},{norm_in[1]}->{out_sub}", 0, 1)]
    dm: dict[str, int] = {}
    for sub, sh in zip(norm_in, shapes):
        for c, d in zip(sub, sh): dm[c] = max(dm.get(c, 1), int(d))
    active, steps, next_id = list(enumerate(norm_in)), [], len(norm_in)
    while len(active) > 2:
        _, i, j, inter = min(((math.prod(dm[c] for c in all_ij), i, j, "".join(c for c in all_ij if c in (set(out_sub) | {x for k in range(len(active)) if k not in (i, j) for x in active[k][1]}))) for i in range(len(active)) for j in range(i + 1, len(active)) for all_ij in (list(dict.fromkeys(active[i][1] + active[j][1])),)), key=lambda t: t[0])
        (ia, sa), (ib, sb) = active[i], active[j]
        if inter and inter[-1] in sa and inter[-1] not in sb: ia, sa, ib, sb = ib, sb, ia, sa
        steps.append((f"{sa},{sb}->{inter}", ia, ib)); active.pop(j); active.pop(i); active.append((next_id, inter)); next_id += 1
    (ia, sa), (ib, sb) = active
    if out_sub and out_sub[-1] in sa and out_sub[-1] not in sb: ia, sa, ib, sb = ib, sb, ia, sa
    steps.append((f"{sa},{sb}->{out_sub}", ia, ib))
    return steps

# 3. Table-Driven FX Graph -> Factored MeshIRGraph Lifter
def _phase_domain(dt):
    return PhaseDomain(2, torch.finfo(dt).eps.as_integer_ratio()[1].bit_length()) if getattr(dt, "is_complex", False) else None


def _source_codec(dt: torch.dtype | None) -> tuple[CodecExpr | None, CodecDescriptor | None]:
    return _source_type(dt)[1:]


def _sync_weight_value_codec(wv: Any, cexpr: CodecExpr, *, desc: CodecDescriptor | None = None, mixed_dom: MixedTensorDomain | None = None) -> None:
    wv.codec_expr = cexpr
    if (eff_desc := desc if desc is not None else lower_expr_to_descriptor(cexpr)) is not None: wv.codec_descriptor = eff_desc
    unw = cexpr.unwrap_transforms()
    bases, core = list(unw.ortho_bases), unw.core
    if isinstance(core, BlockSplitSum): bases.extend(b for st in core.strata for b in st.codec.unwrap_transforms().ortho_bases)
    elif isinstance(core, ResidualCode): bases.extend(core.base.unwrap_transforms().ortho_bases)
    elif isinstance(core, SubspaceSplitSum): bases.extend(core.complement.unwrap_transforms().ortho_bases)
    elif isinstance(core, SparseOutlierSplit): bases.extend(core.bulk.unwrap_transforms().ortho_bases)
    elif isinstance(core, KVCacheCodec): bases.extend((*core.hot.unwrap_transforms().ortho_bases, *core.cold.unwrap_transforms().ortho_bases))
    wv.basis = basis = next((b for b in bases if b == RAD_FWHT64_BASIS or b.is_hadamard), IDENTITY_BASIS)
    wv.in_hadamard_basis = bool(basis.is_hadamard)
    if mixed_dom is not None: wv.mixed_domain = mixed_dom

@dataclass
class _LiftCtx:
    mg_dt: int; dt: torch.dtype | None; dev: torch.device | None; shape: tuple[int, ...] | None; numel: int
    region: int; branch: int; strided_views: dict[str, tuple[str, tuple[int, ...], tuple[int, ...] | None]]
    values: dict[str, IRValue]; nodes: list[IRNode]; root_gm: fx.GraphModule | None = None

def _attach_pw_tp(
    c: _LiftCtx, out_nm: str, op_name: str, in0_nm: str | None, dt: torch.dtype | None,
    *, alpha: float = 1.0, beta: float = 0.0, sh: tuple[int | None, ...] | None = None, y_mod: int | None = None,
) -> tuple[TileMonoidProgram | None, PointwiseOp]:
    if c.values[out_nm].mg_dtype not in DENSE_ATOM or (in0_nm in c.values and c.values[in0_nm].mg_dtype not in DENSE_ATOM):
        expr = scalar_expr_from_op(PointwiseKind(op_name), alpha=alpha, beta=beta)
        return None, PointwiseOp(expr, broadcast_mod=y_mod or 0)
    mg_dt = torch_to_mg_dtype(dt) if dt is not None else c.mg_dt
    out_a = DENSE_ATOM[c.values[out_nm].mg_dtype]
    raw_sh = sh or c.shape or _vsh(out_nm, c.values) or _vsh(in0_nm, c.values)
    conc_sh = tuple(int(d) for d in raw_sh if d is not None and int(d) > 0) if raw_sh else ()
    numel = c.numel or (math.prod(conc_sh) if conc_sh else 1)
    rows, cols = (max(1, math.prod(conc_sh[:-1])), max(1, conc_sh[-1])) if len(conc_sh) >= 2 else (1, max(1, numel))
    prog = lift_pointwise_to_tile_ir(numel, op_name, rows=rows, cols=cols, in_atom=_vatom(in0_nm, c.values, mg_dt), out_atom=out_a, alpha=alpha, beta=beta, broadcast_mod=int(y_mod) if (y_mod is not None and y_mod > 0) else 0, name=out_nm)
    return prog, prog.op

def _emit_const_ew(c: _LiftCtx, x_nm: str, out_nm: str, sub_op: int, const_val: float, dt: torch.dtype | None, dev: torch.device | None, sh: tuple[int | None, ...] | None = None) -> None:
    op_k = "rsub_const" if sub_op == _a.MG_EW_RSUB_CONST else "add_const"
    prog, op = _attach_pw_tp(c, out_nm, op_k, x_nm, dt, alpha=const_val, sh=sh)
    c.nodes.append(IRNode(_a.MG_OP_ELEMENTWISE, torch_to_mg_dtype(dt) if dt is not None else c.mg_dt, [x_nm], [out_nm], [c.numel, sub_op, 0, 0, 0, 0, 0, 0], [const_val, 0.0, 0.0, 0.0], region_id=c.region, branch_id=c.branch, op=op, attrs=NodeAnnotations(fx_node=out_nm, op_kind=op_k, const_val=const_val, alpha=const_val, torch_dtype=dt or c.dt, device=dev or c.dev, tile_program=prog, shape=sh)))

def _emit_bias_add(c: _LiftCtx, x_nm: str, bias_nm: str, out_nm: str, dt: torch.dtype | None, dev: torch.device | None, *, alpha: float = 1.0, beta: float = 1.0) -> None:
    is_sc = (alpha != 1.0 or beta != 1.0)
    y_mod = int(c.shape[-1]) if (c.shape and c.shape[-1] is not None) else None
    prog, op = _attach_pw_tp(c, out_nm, "add_scale" if is_sc else "add", x_nm, dt, alpha=float(alpha), beta=float(beta), y_mod=y_mod)
    c.nodes.append(IRNode(_a.MG_OP_ELEMENTWISE, torch_to_mg_dtype(dt) if dt is not None else c.mg_dt, [x_nm, bias_nm], [out_nm], [c.numel, _a.MG_EW_ADD_SCALE if is_sc else _a.MG_EW_ADD, 0, 0, 0, 0, 0, 0], [float(alpha), float(beta), 0.0, 0.0] if is_sc else [0.0, 0.0, 0.0, 0.0], region_id=c.region, branch_id=c.branch, op=op, attrs=NodeAnnotations(fx_node=out_nm, op_kind="add_scale" if is_sc else "bias_add", is_bias_add=True, torch_dtype=dt or c.dt, device=dev or c.dev, shape=c.shape, tile_program=prog)))

def _register_transient(c: _LiftCtx, name: str, shape: tuple[int, ...], dt: torch.dtype | None) -> None:
    expr, desc = _source_codec(dt or c.dt)
    mg_dt = torch_to_mg_dtype(dt) if dt is not None else c.mg_dt
    c.values[name] = IRValue(name, shape, mg_dt, shape_nbytes(shape, dt or c.dt), buf_kind=_a.MG_BUF_TRANSIENT, domain=DataDomain.RESIDUAL_ACT, codec_expr=expr, codec_descriptor=desc, source_dtype=dt or c.dt, phase_domain=_phase_domain(dt or c.dt))

def _register_param_value(c: _LiftCtx, name: str, t: torch.Tensor) -> None:
    if name not in c.values:
        sh = tuple(int(d) for d in t.shape); expr, desc = _source_codec(t.dtype)
        c.values[name] = IRValue(name, sh, torch_to_mg_dtype(t.dtype), torch_nbytes(sh, t.dtype), buf_kind=_a.MG_BUF_WEIGHT, is_persistent=True, domain=DataDomain.WEIGHT, codec_expr=expr, codec_descriptor=desc, source_dtype=t.dtype, phase_domain=_phase_domain(t.dtype))

def _emit_index_map(c: _LiftCtx, src: str, dst: str, kind: IndexMapKind, **attrs: Any) -> None:
    out = c.values[dst]
    c.nodes.append(IRNode(MG_OP_AIR_KERNEL, out.mg_dtype, [src], [dst], [math.prod(out.shape)] + [0] * 7,
                         region_id=c.region, branch_id=c.branch, op=IndexMapOp(kind=kind),
                         attrs=NodeAnnotations(fx_node=dst, shape=out.shape, torch_dtype=out.source_dtype,
                                               device=c.dev, **attrs)))

def _lift_index_map(kind: IndexMapKind) -> Callable[[fx.Node, _LiftCtx], bool]:
    def lift(n: fx.Node, c: _LiftCtx) -> bool:
        src = cast(fx.Node, n.args[0]).name
        attrs = {}
        if kind == IndexMapKind.SLICE:
            def arg(i: int, key: str, default: int | None = None) -> Any:
                return n.args[i] if len(n.args) > i else n.kwargs.get(key, default)
            shape = c.values[src].shape
            dim = int(arg(1, "dim", 0)) % len(shape)
            start, _, step = slice(arg(2, "start"), arg(3, "end"), arg(4, "step", 1)).indices(shape[dim])
            attrs = dict(slice_dim=dim, slice_start=start, slice_step=step)
        _emit_index_map(c, src, n.name, kind, **attrs)
        return True
    return lift

def _lift_broadcast_in_dim(n: fx.Node, c: _LiftCtx) -> bool:
    src = cast(fx.Node, n.args[0]).name
    dims = cast(Sequence[int], n.args[2] if len(n.args) > 2 else n.kwargs["broadcast_dimensions"])
    shape = [1] * len(c.values[n.name].shape)
    for axis, extent in zip(dims, c.values[src].shape):
        shape[axis] = extent
    if tuple(shape) != c.values[src].shape:
        view = f"{n.name}__view"
        _register_transient(c, view, tuple(shape), c.values[src].source_dtype)
        _emit_index_map(c, src, view, IndexMapKind.VIEW)
        src = view
    _emit_index_map(c, src, n.name, IndexMapKind.BROADCAST)
    return True

def _broadcast_inputs(n: fx.Node, c: _LiftCtx, *args: fx.Node) -> list[str | None]:
    dst = c.values[n.name].shape
    inputs: list[str | None] = []
    for i, arg in enumerate(args):
        name = arg.name
        src = c.values[name]
        if src.shape != dst:
            name = f"{n.name}__broadcast_{i}"
            _register_transient(c, name, dst, src.source_dtype)
            _emit_index_map(c, arg.name, name, IndexMapKind.BROADCAST)
        inputs.append(name)
    return inputs

def _lift_binary_ew(n: fx.Node, c: _LiftCtx, a: fx.Node, b: fx.Node, kind: str, code: int) -> bool:
    inputs = _broadcast_inputs(n, c, a, b)
    prog, op = _attach_pw_tp(c, n.name, kind, inputs[0], c.dt)
    c.nodes.append(IRNode(_a.MG_OP_ELEMENTWISE, c.mg_dt, inputs, [n.name], [c.numel, code] + [0] * 6,
                          region_id=c.region, branch_id=c.branch, op=op,
                          attrs=NodeAnnotations(fx_node=n.name, op_kind=kind, torch_dtype=c.dt, device=c.dev,
                                                shape=c.shape, tile_program=prog)))
    return True

def _lift_add(n: fx.Node, c: _LiftCtx) -> bool:
    if n.kwargs.get("alpha", 1) != 1 or len(n.args) != 2: return False
    a0, a1 = n.args
    if isinstance(a0, fx.Node) and isinstance(a1, fx.Node):
        return _lift_binary_ew(n, c, a0, a1, "add", _a.MG_EW_ADD)
    if isinstance(a0, fx.Node) and (cf := extract_const_float(a1)) is not None:
        s0, dt0, dev0, _ = node_meta_info_sym(a0); _emit_const_ew(c, a0.name, n.name, _a.MG_EW_ADD_CONST, cf, dt0, dev0, s0); return True
    if isinstance(a1, fx.Node) and (cf := extract_const_float(a0)) is not None:
        s1, dt1, dev1, _ = node_meta_info_sym(a1); _emit_const_ew(c, a1.name, n.name, _a.MG_EW_ADD_CONST, cf, dt1, dev1, s1); return True
    return False

def _lift_mul(n: fx.Node, c: _LiftCtx) -> bool:
    if len(n.args) != 2 or n.kwargs: return False
    r0, r1 = n.args; c0, c1 = extract_const_float(r0), extract_const_float(r1)
    if isinstance(r0, fx.Node) and isinstance(r1, fx.Node):
        return _lift_binary_ew(n, c, r0, r1, "mul", _a.MG_EW_MUL)
    tn, cf = (r0, c1) if (isinstance(r0, fx.Node) and c1 is not None) else ((r1, c0) if (isinstance(r1, fx.Node) and c0 is not None) else (None, None))
    if tn is not None and cf is not None and (st := node_meta_info_sym(tn))[0] is not None:
        prog, op = _attach_pw_tp(c, n.name, "scale", tn.name, c.dt or st[1], alpha=cf, sh=st[0])
        c.nodes.append(IRNode(_a.MG_OP_ELEMENTWISE, torch_to_mg_dtype(c.dt or st[1]), [tn.name], [n.name], [0, _a.MG_EW_SCALE, 0, 0, 0, 0, 0, 0], [cf, 0.0, 0.0, 0.0], region_id=c.region, branch_id=c.branch, op=op, attrs=NodeAnnotations(fx_node=n.name, torch_dtype=c.dt or st[1], device=st[2], shape=st[0], tile_program=prog)))
        return True
    return False

def _lift_sub_or_rsub(n: fx.Node, c: _LiftCtx) -> bool:
    if len(n.args) < 2: return False
    a, b = n.args[0], n.args[1]
    t_str = str(n.target) if n.op == "call_method" else target_name(n.target)
    is_rsub = t_str.startswith("aten::rsub") or t_str == "rsub"
    if isinstance(a, fx.Node) and isinstance(b, fx.Node):
        return _lift_binary_ew(n, c, b if is_rsub else a, a if is_rsub else b, "sub", _a.MG_EW_SUB)
    if isinstance(a, fx.Node) and (cf := extract_const_float(b)) is not None:
        s0, dt0, dev0, _ = node_meta_info_sym(a)
        _emit_const_ew(c, a.name, n.name, _a.MG_EW_RSUB_CONST if is_rsub else _a.MG_EW_ADD_CONST, cf if is_rsub else -cf, dt0, dev0, s0); return True
    if isinstance(b, fx.Node) and (cf := extract_const_float(a)) is not None:
        s1, dt1, dev1, _ = node_meta_info_sym(b)
        _emit_const_ew(c, b.name, n.name, _a.MG_EW_ADD_CONST if is_rsub else _a.MG_EW_RSUB_CONST, -cf if is_rsub else cf, dt1, dev1, s1); return True
    return False

def _lift_unary_ew(ew_code: int) -> Callable[[fx.Node, _LiftCtx], bool]:
    op_nm = _EW_SUB_TO_OP[ew_code]
    def _fn(n: fx.Node, c: _LiftCtx) -> bool:
        if not n.args or not isinstance(n.args[0], fx.Node): return False
        prog, op = _attach_pw_tp(c, n.name, op_nm, n.args[0].name, c.dt)
        c.nodes.append(IRNode(_a.MG_OP_ELEMENTWISE, c.mg_dt, [n.args[0].name], [n.name], [c.numel, ew_code, 0, 0, 0, 0, 0, 0], region_id=c.region, branch_id=c.branch, op=op, attrs=NodeAnnotations(fx_node=n.name, torch_dtype=c.dt, device=c.dev, tile_program=prog)))
        return True
    return _fn

def _lift_rms_norm(n: fx.Node, c: _LiftCtx) -> bool:
    if n.kwargs.get("variance_size") is not None or (is_exact_target(n, FUNCTIONAL_RMS_NORM_TARGETS) and len(n.args) >= 4 and n.args[3] is not None): return False
    if (parts := resolve_rms_norm_weight(n)) is None: return False
    x_a, w_a, eps = parts
    if w_a is None: return False
    x_sh, x_dt, x_dev, _ = node_meta_info_sym(x_a); w_sh, w_dt, w_dev = node_meta_info(w_a)
    if x_sh is None or w_sh is None or not x_sh or x_sh[-1] is None or len(w_sh) != 1 or w_sh[0] != x_sh[-1] or x_dt != w_dt or x_dev != w_dev: return False
    mg_dt = torch_to_mg_dtype(x_dt)
    rows, dim = leading_m_from_dims(x_sh), int(x_sh[-1])
    if mg_dt not in DENSE_ATOM: return False
    ia = _vatom(x_a.name, c.values, mg_dt)
    prog = lift_rms_norm_to_tile_ir(max(1, rows), max(1, dim), eps=eps, in_atom=ia, out_atom=DENSE_ATOM[mg_dt], name=n.name)
    c.nodes.append(IRNode(_a.MG_OP_RMS_NORM, mg_dt, [x_a.name, None, w_a.name], [n.name], [rows, dim, 0, 0, 0, 0, 0, 0], [eps, 0.0, 0.0, 0.0], region_id=c.region, branch_id=c.branch, attrs=NodeAnnotations(fx_node=n.name, torch_dtype=x_dt, device=x_dev, shape=x_sh, tile_program=prog)))
    return True

def _emit_matmul_contract(c: _LiftCtx, fx_name: str, a_node: fx.Node, b_node: fx.Node, out_nm: str, *, op_label: str = "matmul", force_bmm: bool = False) -> bool:
    a_nm, sh_a, st_a = c.strided_views[a_node.name] if a_node.name in c.strided_views else (a_node.name, node_meta_info(a_node)[0], None)
    b_nm, sh_b, st_b = c.strided_views[b_node.name] if b_node.name in c.strided_views else (b_node.name, node_meta_info(b_node)[0], None)
    if sh_a is None or sh_b is None: return False
    ra, rb = len(sh_a), len(sh_b)
    if force_bmm:
        if ra != 3 or rb != 3: return False
        eq = "bmk,bkn->bmn"
    else:
        eq = {(2, 2): "mk,kn->mn", (1, 2): "k,kn->n", (2, 1): "mk,k->m"}.get((ra, rb), "...mk,kn->...mn" if (ra >= 3 and rb == 2) else ("mk,...kn->...mn" if (ra == 2 and rb >= 3) else ("...mk,...kn->...mn" if (ra >= 3 and rb >= 3) else "")))
        if not eq: return False
    try: cs = desugar_binary_einsum(eq, sh_a, sh_b, a_strides=st_a, b_strides=st_b)
    except ValueError: return False
    if cs is None: return False
    _, dt_a, dev_a = node_meta_info(a_node)
    dt_eff, mg_dt = dt_a or c.dt, torch_to_mg_dtype(dt_a) if dt_a is not None else c.mg_dt
    if mg_dt not in DENSE_ATOM: return False
    out_a = DENSE_ATOM[mg_dt]
    cs = replace(cs, a_domain=cs.a_domain or _vdomain(a_nm, c.values, max(1, int(cs.K)), _vatom(a_nm, c.values, mg_dt)), b_domain=cs.b_domain or _vdomain(b_nm, c.values, max(1, int(cs.K)), _vatom(b_nm, c.values, mg_dt)))
    prog = lift_contract_to_tile_ir(cs, out_domain=_resolve_out_domain(NodeAnnotations(), out_nm, c.values, int(cs.N), out_a))
    if b_nm in c.values and getattr(c.values[b_nm], "mixed_domain", None) is None and cs.b_domain is not None: c.values[b_nm].mixed_domain = cs.b_domain
    c.nodes.append(IRNode(MG_OP_AIR_KERNEL, mg_dt, [a_nm, b_nm], [out_nm], [cs.M, cs.N, cs.K, 0, 0, 0, 0, 0], region_id=c.region, branch_id=c.branch, attrs=NodeAnnotations(fx_node=fx_name, node_id=out_nm, op_kind=op_label, torch_dtype=dt_eff, device=dev_a or c.dev, contract=cs, b_domain=cs.b_domain, tile_program=prog)))
    return True

def _emit_linear_with_optional_bias(
    c: _LiftCtx, fx_name: str, x_nm: str, w_nm: str, bias_nm: str | None, out_nm: str,
    x_sh: tuple[int | None, ...], w_sh: tuple[int, ...], x_dt: torch.dtype | None, w_dt: torch.dtype | None,
    x_dev: torch.device | None, *, via_mm: bool = False, alpha: float = 1.0, beta: float = 1.0,
) -> bool:
    if not x_sh or x_sh[-1] is None or len(w_sh) != 2 or x_sh[-1] != w_sh[1]: return False
    lin_out = f"{out_nm}__lin" if bias_nm is not None else out_nm
    if bias_nm is not None:
        _register_transient(c, lin_out, c.shape or tuple(int(d) for d in x_sh[:-1] if d is not None) + (int(w_sh[0]),), x_dt)
    mg_dt, M, N, K = torch_to_mg_dtype(x_dt), leading_m_from_dims(x_sh), int(w_sh[0]), int(w_sh[1])
    w_desc = c.values[w_nm].codec_descriptor
    if w_desc is None or mg_dt not in DENSE_ATOM:
        c.nodes.append(IRNode(_a.MG_OP_LINEAR, mg_dt, [x_nm, w_nm], [lin_out], [M, N, K, 0, 0, 0, 0, 0],
                            region_id=c.region, branch_id=c.branch, op=ContractOp(),
                            attrs=NodeAnnotations(fx_node=fx_name, node_id=lin_out, device=x_dev, via_mm_t=via_mm)))
        if bias_nm is not None: _emit_bias_add(c, lin_out, bias_nm, out_nm, x_dt, x_dev, alpha=alpha, beta=beta)
        return True
    ia, out_a = _vatom(x_nm, c.values, mg_dt), DENSE_ATOM[mg_dt]
    wc = _resolve_weight_codec(NodeAnnotations(), w_nm, c.values)
    b_dom = _resolve_b_domain(NodeAnnotations(), w_nm, c.values, K, wc)
    ec = _mk_contract(M, N, K, in_a=ia, a_domain=_vdomain(x_nm, c.values, K, ia), b_domain=b_dom)
    prog = lift_contract_to_tile_ir(ec, out_domain=_resolve_out_domain(NodeAnnotations(), lin_out, c.values, N, out_a))
    if wc is not None and prog.weight_codec is None: prog = replace(prog, weight_codec=wc)
    if w_nm in c.values and getattr(c.values[w_nm], "mixed_domain", None) is None: c.values[w_nm].mixed_domain = b_dom
    c.nodes.append(IRNode(_a.MG_OP_LINEAR, mg_dt, [x_nm, w_nm], [lin_out], [M, N, K, w_desc.pack_u32(), 0, 0, 0, 0], region_id=c.region, branch_id=c.branch, attrs=NodeAnnotations(fx_node=fx_name, node_id=lin_out, torch_dtype=x_dt, weight_dtype=w_dt, device=x_dev, via_mm_t=via_mm, contract=ec, b_domain=b_dom, tile_program=prog, weight_codec=wc)))
    if bias_nm is not None: _emit_bias_add(c, lin_out, bias_nm, out_nm, x_dt, x_dev, alpha=alpha, beta=beta)
    return True

def _lift_linear_or_matmul(n: fx.Node, c: _LiftCtx) -> bool:
    if len(n.args) < 2 or not (isinstance(a0 := n.args[0], fx.Node) and isinstance(a1 := n.args[1], fx.Node)): return False
    t_str = str(n.target) if n.op == "call_method" else target_name(n.target)
    is_lin, is_bmm = (t_str in FUNCTIONAL_LINEAR_TARGETS), (t_str in FUNCTIONAL_BMM_TARGETS or t_str == "bmm")
    raw_bias = (n.args[2] if len(n.args) >= 3 else n.kwargs.get("bias")) if is_lin else None
    if raw_bias is not None and not isinstance(raw_bias, fx.Node): return False
    bias_nm = raw_bias.name if isinstance(raw_bias, fx.Node) else None
    w_a: fx.Node | None = a1 if is_lin else (None if is_bmm else extract_2d_transpose_source(a1))
    if w_a is not None and a0.name not in c.strided_views:
        x_sh, x_dt, x_dev, _ = node_meta_info_sym(a0); w_sh, w_dt, w_dev = node_meta_info(w_a)
        if x_sh is not None and w_sh is not None and x_dt == w_dt and x_dev == w_dev and _emit_linear_with_optional_bias(c, n.name, a0.name, w_a.name, bias_nm, n.name, x_sh, w_sh, x_dt, w_dt, x_dev, via_mm=not is_lin):
            return True
        if is_lin: return False
    return _emit_matmul_contract(c, n.name, a0, a1, n.name, op_label="bmm" if is_bmm else "matmul", force_bmm=is_bmm)

def _lift_addmm(n: fx.Node, c: _LiftCtx) -> bool:
    if len(n.args) < 3 or not (isinstance(bias_n := n.args[0], fx.Node) and isinstance(a_n := n.args[1], fx.Node) and isinstance(b_n := n.args[2], fx.Node)): return False
    beta, alpha = extract_const_float(n.kwargs.get("beta", 1.0)), extract_const_float(n.kwargs.get("alpha", 1.0))
    if beta is None or alpha is None: return False
    if (w_a := extract_2d_transpose_source(b_n)) is not None:
        x_sh, x_dt, x_dev, _ = node_meta_info_sym(a_n); w_sh, w_dt, w_dev = node_meta_info(w_a)
        if x_sh is not None and w_sh is not None and x_dt == w_dt and x_dev == w_dev and _emit_linear_with_optional_bias(c, n.name, a_n.name, w_a.name, bias_n.name, n.name, x_sh, w_sh, x_dt, w_dt, x_dev, via_mm=True, alpha=alpha, beta=beta):
            return True
    mm_nm = f"{n.name}__mm"
    if not _emit_matmul_contract(c, n.name, a_n, b_n, mm_nm, op_label="matmul"): return False
    _register_transient(c, mm_nm, c.shape or (), c.dt); _emit_bias_add(c, mm_nm, bias_n.name, n.name, c.dt, c.dev, alpha=alpha, beta=beta)
    return True

def _lift_einsum(n: fx.Node, c: _LiftCtx) -> bool:
    if len(n.args) < 2 or not isinstance(n.args[0], str): return False
    eq, raw = n.args[0], n.args[1]
    raw_ops = list(raw) if isinstance(raw, (list, tuple)) else list(n.args[1:])
    op_nodes = [x for x in raw_ops if isinstance(x, fx.Node)]
    if not op_nodes or len(op_nodes) != len(raw_ops): return False
    res: list[tuple[str, tuple[int, ...], tuple[int, ...] | None]] = []
    for on in op_nodes:
        if on.name in c.strided_views: res.append(c.strided_views[on.name])
        elif (sh := node_meta_info(on)[0]) is not None: res.append((on.name, sh, None))
        else: return False
    try:
        if len(res) == 1:
            b0, sh0, st0 = res[0]
            if (perm := desugar_unary_einsum_permute(eq, sh0)) is None: return False
            bst = st0 or row_major_strides(sh0)
            c.strided_views[n.name] = (b0, tuple(sh0[p] for p in perm), pst := tuple(bst[p] for p in perm))
            if n.users and all(is_einsum_op(u) for u in n.users): return True
            c.nodes.append(IRNode(_a.MG_OP_TRANSPOSE, c.mg_dt, [b0], [n.name], region_id=c.region, branch_id=c.branch, attrs=NodeAnnotations(fx_node=n.name, torch_dtype=c.dt, device=c.dev, permute=perm, strided_view_strides=pst), op=IndexMapOp(kind="transpose", perm=perm)))
            return True
        steps = [(eq, 0, 1)] if len(res) == 2 else decompose_multi_einsum(eq, [x[1] for x in res])
    except ValueError: return False
    if c.mg_dt not in DENSE_ATOM: return False
    pool = list(res)
    new_vals: dict[str, IRValue] = {}
    new_nds: list[IRNode] = []
    def_expr, def_desc = _source_codec(c.dt)
    for si, (beq, ia, ib) in enumerate(steps):
        try: cs = desugar_binary_einsum(beq, pool[ia][1], pool[ib][1], a_strides=pool[ia][2], b_strides=pool[ib][2])
        except ValueError: return False
        if cs is None: return False
        in_a_nm, in_b_nm, all_vals = pool[ia][0], pool[ib][0], {**c.values, **new_vals}
        cs = replace(cs, a_domain=cs.a_domain or _vdomain(in_a_nm, all_vals, max(1, int(cs.K)), _vatom(in_a_nm, all_vals, c.mg_dt)), b_domain=cs.b_domain or _vdomain(in_b_nm, all_vals, max(1, int(cs.K)), _vatom(in_b_nm, all_vals, c.mg_dt)))
        out_nm = n.name if si == len(steps) - 1 else f"{n.name}__ein{si}"
        if si < len(steps) - 1: new_vals[out_nm] = IRValue(out_nm, cs.out_shape, c.mg_dt, shape_nbytes(cs.out_shape, c.dt), buf_kind=_a.MG_BUF_TRANSIENT, domain=DataDomain.RESIDUAL_ACT, codec_expr=def_expr, codec_descriptor=def_desc)
        out_a = DENSE_ATOM[c.mg_dt]
        prog = lift_contract_to_tile_ir(cs, out_domain=_resolve_out_domain(NodeAnnotations(), out_nm, all_vals, int(cs.N), out_a))
        new_nds.append(IRNode(MG_OP_AIR_KERNEL, c.mg_dt, [in_a_nm, in_b_nm], [out_nm], [cs.M, cs.N, cs.K, 0, 0, 0, 0, 0], region_id=c.region, branch_id=c.branch, attrs=NodeAnnotations(fx_node=n.name, torch_dtype=c.dt, device=c.dev, contract=cs, b_domain=cs.b_domain, tile_program=prog)))
        pool.append((out_nm, cs.out_shape, None))
    c.values.update(new_vals); c.nodes.extend(new_nds)
    return True

def _lift_sdpa(n: fx.Node, c: _LiftCtx) -> bool:
    m = match_attention_pattern(n)
    if not (m and isinstance(m["q"], fx.Node) and isinstance(m["k"], fx.Node) and isinstance(m["v"], fx.Node)): return False
    q, k, v = (m[key].name for key in ("q", "k", "v"))
    q_sh, k_sh, v_sh, out = (c.values[name].shape for name in (q, k, v, n.name))
    sq, dk = q_sh[-2:]
    sk, dv = k_sh[-2], v_sh[-1]
    axes = out[:-2] or (1,)
    hq, hkv = axes[-1], k_sh[-3] if len(k_sh) >= 3 else 1
    group = hq // hkv
    # Expose the shared-head axis as a zero stride on K and V.
    batch_dims = (*axes[:-1], hkv, group) if group > 1 else axes
    def strides(shape: tuple[int, ...]) -> tuple[int, ...]:
        padded = (1,) * (len(axes) + 2 - len(shape)) + shape
        leading = tuple(st if size != 1 else 0 for size, st in zip(padded[:-2], row_major_strides(padded)))
        if group == 1:
            return leading
        step = leading[-1]
        return (*leading[:-1], step * group, step) if padded[-3] == hq else (*leading, 0)

    scale = extract_const_float(m["scale"])
    scale = dk ** -0.5 if scale is None else scale
    attrs = NodeAnnotations(fx_node=n.name, device=c.dev, attention_kind="sdpa", is_causal=m["is_causal"], scale=scale)
    qd, kd, vd = _resolve_qkv_domains(attrs, q, k, v, c.values, dk, dv, c.mg_dt)
    sc = StreamingSoftmaxContract(batch_dims, strides(q_sh), strides(k_sh), strides(v_sh), strides(out),
                                  sq, sk, dk, dv, dk, 1, dk, 1, dv, 1, dv, 1, scale=scale,
                                  causal=m["is_causal"], q_domain=qd, k_domain=kd, v_domain=vd)
    prog = _attach_attention_codecs(lift_streaming_softmax_to_tile_ir(sc), attrs, k, v, c.values)
    c.nodes.append(IRNode(MG_OP_AIR_KERNEL, c.mg_dt, [q, k, v], [n.name], [hq, hkv, sq, sk, dk, int(sc.causal), 0, 0],
                          [scale, 0.0, 0.0, 0.0], region_id=c.region, branch_id=c.branch,
                          attrs=attrs.updated(streaming_softmax=sc, tile_program=prog)))
    return True

_MEAN_COMBINE_IR = MonoidCombineIR(
    SUM_COMBINE_IR.alg_class, ("acc",), (0.0,), (ScalarVar("x"),),
    (ScalarBinary("add", ScalarVar("a_acc"), ScalarVar("b_acc")),),
    (ScalarBinary("div", ScalarVar("acc"), ScalarBinary("max", ScalarVar("count_n"), ScalarConst(1.0))),),
)


def _lift_row_reduction(cir: MonoidCombineIR, tag: str) -> Callable[[fx.Node, _LiftCtx], bool]:
    def _fn(n: fx.Node, c: _LiftCtx) -> bool:
        if not n.args or not isinstance(x_a := n.args[0], fx.Node): return False
        x_sh, x_dt, x_dev = node_meta_info(x_a)
        if not x_sh or len(x_sh) < 2: return False
        dim_raw = n.args[1] if len(n.args) > 1 else n.kwargs.get("dim", -1)
        if isinstance(dim_raw, (list, tuple)):
            if len(dim_raw) != 1: return False
            dim_raw = dim_raw[0]
        if not isinstance(dim_raw, int): return False
        dim = dim_raw if dim_raw >= 0 else dim_raw + len(x_sh)
        if dim != len(x_sh) - 1: return False
        B = math.prod(x_sh[:-2]) if len(x_sh) >= 3 else 1
        M, K = int(x_sh[-2]), int(x_sh[-1])
        if c.mg_dt not in DENSE_ATOM or torch_to_mg_dtype(x_dt) not in DENSE_ATOM: return False
        ia = DENSE_ATOM[torch_to_mg_dtype(x_dt)]
        oa = DENSE_ATOM[c.mg_dt]
        prog = lift_streaming_fold_to_tile_ir(cir, batch=B, m=M, k=K, atom=ia, out_atom=oa, name=f"{tag}_{n.name}")
        c.nodes.append(IRNode(MG_OP_AIR_KERNEL, c.mg_dt, [x_a.name], [n.name], [B, M, K, 0, 0, 0, 0, 0], region_id=c.region, branch_id=c.branch, attrs=NodeAnnotations(fx_node=n.name, torch_dtype=c.dt, device=x_dev or c.dev, tile_program=prog, op_kind="streaming_row_fold")))
        return True
    return _fn


def _lift_paged_mixed_attention(n: fx.Node, c: _LiftCtx) -> bool:
    if len(n.args) < 5 or not all(isinstance(a, fx.Node) for a in n.args[:5]):
        return False
    inps: list[str | None] = []
    collect_fx_node_inputs(n.args, inps)
    collect_fx_node_inputs(n.kwargs, inps)
    q_n, k_n, v_n, bt_n, sl_n = n.args[:5]
    q_sh, q_dt, q_dev = node_meta_info(q_n)
    out_sh, _, _ = node_meta_info(n)
    kw = n.kwargs
    B = int(kw.get("batch", q_sh[0] if (q_sh and len(q_sh) >= 4) else 1))
    Hq = int(kw.get("num_q_heads", q_sh[-3] if (q_sh and len(q_sh) >= 3) else 1))
    Hkv = int(kw.get("num_kv_heads", Hq))
    Q_len = int(kw.get("q_len", q_sh[-2] if (q_sh and len(q_sh) >= 2) else 1))
    D_k = int(kw.get("head_dim", kw.get("d_k", q_sh[-1] if q_sh else 128)))
    D_v = int(kw.get("d_v", kw.get("D_v", out_sh[-1] if out_sh else D_k)))
    max_seq_len = int(kw.get("max_seq_len", kw.get("kv_len", 128)))
    page_size = int(kw.get("page_size", 16))
    causal = bool(kw.get("causal", True))
    softcap = float(kw.get("softcap", 0.0))
    window_size = int(kw.get("window_size", 0))
    save_lse = bool(kw.get("save_lse", False))
    sc_raw = extract_const_float(kw.get("scale"))
    scale = sc_raw if (sc_raw is not None and sc_raw > 0.0) else (D_k ** -0.5)
    kv_codec = kw.get("kv_codec")
    if isinstance(kv_codec, str):
        kv_codec = parse_codec_expr(kv_codec)
    ig = kw.get("index_gather")
    if ig is None and ("ctx_idx" in kw or kw.get("topology") is not None):
        ctx_n = kw.get("ctx_idx")
        valid_n = kw.get("ctx_valid")
        ig = IndexGatherSpec(
            ctx_idx_name=ctx_n.name if isinstance(ctx_n, fx.Node) else str(kw.get("ctx_idx_name", "ctx_idx")),
            ctx_valid_name=valid_n.name if isinstance(valid_n, fx.Node) else str(kw.get("ctx_valid_name", "ctx_valid")),
            ctx_len=int(kw.get("ctx_len", max_seq_len)),
            kv_head_stride=int(kw.get("kv_head_stride", page_size)),
            topology=str(kw.get("topology", "causal")),
            block_size=int(kw.get("block_size", 1)),
            sub_block_size=int(kw.get("sub_block_size", 1)),
            has_self_kv=bool(kw.get("has_self_kv", True)),
            k_base=int(kw.get("k_base", 0)),
        )
    mg_dt = torch_to_mg_dtype(q_dt) if q_dt is not None else c.mg_dt
    attrs = NodeAnnotations(
        fx_node=n.name, device=q_dev or c.dev, attention_kind="paged_mixed_attention",
        batch=B, num_q_heads=Hq, num_kv_heads=Hkv, head_dim=D_k, D_k=D_k, D_v=D_v,
        max_seq_len=max_seq_len, max_pages=(max_seq_len + max(1, page_size) - 1) // max(1, page_size),
        q_len=Q_len, page_size=page_size, causal=causal,
        softcap=softcap, window_size=window_size, save_lse=save_lse, scale=scale,
        kv_codec=kv_codec if isinstance(kv_codec, CodecExpr) else None,
        index_gather=ig if isinstance(ig, IndexGatherSpec) else (bool(ig) if ig is not None else None),
        page_table_buf=bt_n.name, counts_buf=sl_n.name,
        offsets_buf=str(kw.get("offsets_buf", "kv_cu_seqlens")),
    )
    nd = IRNode(
        _a.MG_OP_PAGED_MIXED_ATTENTION, mg_dt, inps, [n.name],
        [B, Hq, Hkv, D_k, max_seq_len, page_size, window_size, D_v],
        [scale, softcap, 0.0, 0.0], region_id=c.region, branch_id=c.branch,
        attrs=attrs, op=Stream2COp(has_index_gather=True),
    )
    _, prog = lift_ir_node_to_tile_program(nd, c.values)
    if prog is not None:
        nd.attrs = nd.attrs.updated(tile_program=prog)
        nd.op = prog.op
    c.nodes.append(nd)
    return True


def _lift_structural(kind: int, op_spec: TileOp | Callable[[fx.Node], TileOp], extra: Callable[[fx.Node], dict[str, Any]] | None = None) -> Callable[[fx.Node, _LiftCtx], bool]:
    def _fn(n: fx.Node, c: _LiftCtx) -> bool:
        inps: list[str | None] = []
        collect_fx_node_inputs(n.args, inps); collect_fx_node_inputs(n.kwargs, inps)
        attrs = NodeAnnotations(fx_node=n.name, torch_dtype=c.dt, device=c.dev, **(extra(n) if extra else {}))
        op_val = op_spec(n) if callable(op_spec) else op_spec
        nd = IRNode(kind, c.mg_dt, inps, [n.name], [c.numel, 0, 0, 0, 0, 0, 0, 0], region_id=c.region, branch_id=c.branch, attrs=attrs, op=op_val)
        if kind in (_a.MG_OP_ALLREDUCE, _a.MG_OP_HEAD_NORM_ROPE, _a.MG_OP_KV_SDPA_DECODE, _a.MG_OP_ZERO_F32):
            _, prog = lift_ir_node_to_tile_program(nd, c.values)
            if prog is not None:
                nd.attrs = nd.attrs.updated(tile_program=prog)
                nd.op = prog.op
        c.nodes.append(nd)
        return True
    return _fn

def _lift_wcodec_linear(n: fx.Node, c: _LiftCtx, *, residual: bool = False) -> bool:
    if residual:
        x_a, wp, ws, wm, ur, vr = n.args[:6]
        cid, no, ki = _arg_int(n.args[6]), _arg_int(n.args[7]), _arg_int(n.args[8])
        softcap, dep = (_arg_float(n.args[9]) if len(n.args) > 9 else 0.0), (_arg_int(n.args[10]) if len(n.args) > 10 else _arg_int(n.kwargs.get("depth_idx", 0)))
        if not (isinstance(x_a, fx.Node) and isinstance(wp, fx.Node) and isinstance(vr, fx.Node)): return False
        x_sh, x_dt, x_dev, _ = node_meta_info_sym(x_a); vr_sh, vr_dt, _ = node_meta_info(vr)
        cd, rank = CodecDescriptor.from_u32(cid, depth_idx=dep & 63), (int(vr_sh[0]) if vr_sh else 0)
        res_expr = c.values[vr.name].codec_expr
        if rank and res_expr is None: return False
        be = cd.to_codec_expr(); ce: CodecExpr = ResidualCode(be, res_expr, rank, no, ki, True) if rank > 0 else be
        inps = [x_a.name, wp.name, ws.name if isinstance(ws, fx.Node) else None, wm.name if isinstance(wm, fx.Node) else None, None, None, ur.name if isinstance(ur, fx.Node) else None, vr.name]
        b_dom = MixedTensorDomain.from_codec_expr(ce, max(1, ki))
        M_eff = leading_m_from_dims(x_sh) if x_sh else 1
        u, extra = [M_eff, no, ki, cd.pack_u32(), 0, 0, 0, 0], NodeAnnotations(codec_expr=ce, weight_codec=ce, b_domain=b_dom, residual_rank=rank)
    else:
        x_a, wp, ws, wm = n.args[:4]
        cid, ecd, no, ki = _arg_int(n.args[4]), _arg_int(n.args[5]), _arg_int(n.args[6]), _arg_int(n.args[7])
        acc, softcap, dep = (n.args[8] if len(n.args) > 8 else None), (_arg_float(n.args[9]) if len(n.args) > 9 else 0.0), (_arg_int(n.args[10]) if len(n.args) > 10 else _arg_int(n.kwargs.get("depth_idx", 0)))
        if not (isinstance(x_a, fx.Node) and isinstance(wp, fx.Node)): return False
        x_sh, x_dt, x_dev, _ = node_meta_info_sym(x_a); cd = CodecDescriptor.from_u32(cid, depth_idx=dep & 63)
        ce = cd.to_codec_expr(); b_dom = MixedTensorDomain.from_codec_expr(ce, max(1, ki))
        inps = [x_a.name, wp.name, ws.name if isinstance(ws, fx.Node) else None, wm.name if isinstance(wm, fx.Node) else None, acc.name if isinstance(acc, fx.Node) else None]
        M_eff = leading_m_from_dims(x_sh) if x_sh else 1
        u, extra = [M_eff, no, ki, cd.pack_u32(), ecd, int(isinstance(acc, fx.Node)), 0, 0], NodeAnnotations(codec_expr=ce, weight_codec=ce, b_domain=b_dom)
    if wp.name in c.values: _sync_weight_value_codec(c.values[wp.name], ce, desc=cd, mixed_dom=b_dom)
    mg_dt = torch_to_mg_dtype(x_dt)
    if mg_dt not in DENSE_ATOM: return False
    ia, out_a = _vatom(x_a.name, c.values, mg_dt), DENSE_ATOM[mg_dt]
    ec = _mk_contract(M_eff, no, ki, in_a=ia, softcap=softcap, a_domain=_vdomain(x_a.name, c.values, ki, ia), b_domain=b_dom)
    prog = replace(lift_contract_to_tile_ir(ec, out_domain=_resolve_out_domain(NodeAnnotations(), n.name, c.values, no, out_a), attrs=extra), weight_codec=ce)
    c.nodes.append(IRNode(_a.MG_OP_WCODEC_LINEAR, mg_dt, inps, [n.name], u, [softcap, 0.0, 0.0, 0.0], region_id=c.region, branch_id=c.branch, attrs=extra.updated(fx_node=n.name, codec_desc=cd, codec_descriptor=cd, antithetic_depth_idx=dep & 63, device=x_dev, contract=ec, tile_program=prog)))
    return True

def _lift_recurrent_carry(n: fx.Node, c: _LiftCtx) -> bool:
    hb, u_a = n.args[0], n.args[3]
    if not (isinstance(hb, fx.Node) and isinstance(u_a, fx.Node)): return False
    dec, omd = (n.args[4] if len(n.args) > 4 else n.kwargs.get("decay")), (bool(n.args[5]) if len(n.args) > 5 else bool(n.kwargs.get("one_minus_decay", False)))
    hb_sh, _, hb_dev, _ = node_meta_info_sym(hb)
    inps = [hb.name, n.args[1].name if len(n.args) > 1 and isinstance(n.args[1], fx.Node) else None, n.args[2].name if len(n.args) > 2 and isinstance(n.args[2], fx.Node) else None, u_a.name, dec.name if isinstance(dec, fx.Node) else None]
    B = int(hb_sh[0]) if (hb_sh and len(hb_sh) >= 3 and hb_sh[0] is not None) else 1
    M_c, D_c = max(1, leading_m_from_dims(hb_sh) if hb_sh else 1), max(1, int(hb_sh[-1]) if (hb_sh and hb_sh[-1] is not None) else 64)
    prog = lift_recurrent_carry_to_tile_ir(B, M_c, D_c, decay_aware=isinstance(dec, fx.Node), one_minus_decay=omd, atom=TensorAtom.BF16, name=n.name)
    c.nodes.append(IRNode(_a.MG_OP_RECURRENT_CARRY_STEP, _a.MG_DTYPE_BF16, inps, [n.name], [leading_m_from_dims(hb_sh) if hb_sh else 1, int(hb_sh[-1]) if (hb_sh and hb_sh[-1] is not None) else 0, 4 if omd else 0, 0, 0, 0, 0, 0], region_id=c.region, branch_id=c.branch, attrs=NodeAnnotations(fx_node=n.name, device=hb_dev, one_minus_decay=omd, tile_program=prog)))
    return True

def _lift_draft_gqa(kind: int) -> Callable[[fx.Node, _LiftCtx], bool]:
    qi, ki, cii, sci, blki, mmi, sbi = {MG_OP_DRAFT_GATHER_GQA_FWD: (0, 3, 5, 8, 9, 10, 11), MG_OP_DRAFT_GATHER_GQA_BWD: (1, 6, 8, 11, 12, 13, 14), MG_OP_DRAFT_GATHER_GQA_BWD_CTX: (1, 4, 6, 9, 10, 11, 12)}[kind]
    def _fn(n: fx.Node, c: _LiftCtx) -> bool:
        inps: list[str | None] = []; collect_fx_node_inputs(n.args, inps); collect_fx_node_inputs(n.kwargs, inps)
        def _an(i: int) -> fx.Node | None: return a if (len(n.args) > i and isinstance(a := n.args[i], fx.Node)) else None
        q_sh, q_dt, q_dev = node_meta_info(qn) if (qn := _an(qi)) is not None else (None, None, None)
        k_sh, ci_sh = (node_meta_info(kn)[0] if (kn := _an(ki)) is not None else None), (node_meta_info(cin)[0] if (cin := _an(cii)) is not None else None)
        nb, kctx = (int(ci_sh[0]), int(ci_sh[1])) if (ci_sh and len(ci_sh) >= 2) else (1, 0)
        hq, d = (int(q_sh[1]), int(q_sh[2])) if (q_sh and len(q_sh) >= 3) else (0, 0)
        hkv = int(k_sh[1]) if (k_sh and len(k_sh) >= 3) else hq
        sc = extract_const_float(n.args[sci] if len(n.args) > sci else n.kwargs.get("scale")) or ((d ** -0.5) if d > 0 else 1.0)
        blk = int(br) if isinstance(br := (n.args[blki] if len(n.args) > blki else n.kwargs.get("block_size")), int) and br > 0 else ((int(q_sh[0]) // nb) if (q_sh and len(q_sh) >= 3 and nb > 0) else 1)
        mm_r = n.args[mmi] if len(n.args) > mmi else n.kwargs.get("mask_mode", 0)
        mm = parse_draft_mask_mode(mm_r if isinstance(mm_r, (int, str)) or mm_r is None else str(mm_r))
        sb = int(sb_r) if isinstance(sb_r := (n.args[sbi] if len(n.args) > sbi else n.kwargs.get("sub_block_size", 1)), int) else 1
        qr = nb * hkv * ((hq // hkv) if (hq > 0 and hkv > 0) else 1) * blk
        scr = ((_align_up(qr * min(max(1, kctx + blk), 128) * 4) + _align_up(qr * 8) + _align_up(qr * d * 2) + 256) if kind == MG_OP_DRAFT_GATHER_GQA_FWD else (2 * _align_up(nb * hkv * blk * d * 4) + _align_up(qr * 4) + (_align_up(nb * hkv * kctx * 4) if kctx > 0 else 0) + 256)) if (d > 0 and hkv > 0) else 256
        c.nodes.append(IRNode(kind, torch_to_mg_dtype(q_dt) if q_dt is not None else c.mg_dt, inps, [n.name], [nb, blk, hq, hkv, d, kctx, mm, sb], [sc, 0.0, float(kind == MG_OP_DRAFT_GATHER_GQA_BWD_CTX), 0.0], region_id=c.region, branch_id=c.branch, attrs=NodeAnnotations(fx_node=n.name, device=q_dev or c.dev, scratch_bytes=scr, mask_mode=mm, sub_block_size=sb, **({"index_gather": True} if kind == MG_OP_DRAFT_GATHER_GQA_FWD else {"need_ctx_grad": kind == MG_OP_DRAFT_GATHER_GQA_BWD_CTX})), op=Stream2COp(has_index_gather=(kind == MG_OP_DRAFT_GATHER_GQA_FWD))))
        return True
    return _fn

def _lift_opt_or_ce(kind: int) -> Callable[[fx.Node, _LiftCtx], bool]:
    def _fn(n: fx.Node, c: _LiftCtx) -> bool:
        inps: list[str | None] = []; collect_fx_node_inputs(n.args, inps); collect_fx_node_inputs(n.kwargs, inps)
        p_sh, p_dt, p_dev = node_meta_info(n.args[0]) if (n.args and isinstance(n.args[0], fx.Node)) else (None, None, None)
        dtm = torch_to_mg_dtype(p_dt) if p_dt is not None else c.mg_dt
        if kind == MG_OP_LM_HEAD_TOPK_CE_BWD:
            w_sh = node_meta_info(n.args[1])[0] if len(n.args) > 1 and isinstance(n.args[1], fx.Node) else None
            t_sh = node_meta_info(n.args[2])[0] if len(n.args) > 2 and isinstance(n.args[2], fx.Node) else None
            ni, di = ((math.prod(p_sh[:-1]) if len(p_sh) > 1 else 1), int(p_sh[-1])) if p_sh else (0, 0)
            vi, ki = (int(w_sh[0]) if w_sh and len(w_sh) >= 2 else 0), (int(t_sh[-1]) if t_sh else 0)
            sc = extract_const_float(n.args[5] if len(n.args) > 5 else n.kwargs.get("softcap", 30.0)) or 30.0
            vc = max(64, min(2048 if ni > 1024 else (4096 if ni > 512 else (8192 if ni > 256 else 16384)), ((vi + 63) // 64) * 64)) if min(ni, di, vi) > 0 else 0
            u, fv, ex = [ni, di, vi, ki, 0, 0, 0, 0], [sc, 0.0, 0.0, 0.0], NodeAnnotations(scratch_bytes=(_align_up(ni * vc * 2) + _align_up(ni * di * 4) + 2 * _align_up(ni * ((vc + 63) // 64) * 4) + _align_up(ni * 12)) if vc > 0 else 256, softcap=sc)
        elif kind == MG_OP_OPT_ADAMW:
            lr = extract_const_float(n.args[6] if len(n.args) > 6 else n.kwargs.get("lr", 1e-4)) or 1e-4
            u, fv, ex = [int(math.prod(p_sh)) if p_sh else 0, 0, 0, 0, 0, 0, 0, 0], [lr, 0.0, 0.0, 0.0], NodeAnnotations(scratch_bytes=0, lr=lr)
        else:
            r, cl = (int(p_sh[0]), int(p_sh[1])) if p_sh and len(p_sh) >= 2 else (0, 0)
            lr, st = (extract_const_float(n.args[4] if len(n.args) > 4 else n.kwargs.get("lr", 0.02)) or 0.02), (int(n.args[7]) if len(n.args) > 7 and isinstance(n.args[7], int) else _arg_int(n.kwargs.get("steps", 3)))
            mp, np_ = ((min(r, cl) + 63) // 64) * 64, ((max(r, cl) + 63) // 64) * 64
            u, fv, ex = [r, cl, st, 0, 0, 0, 0, 0], [lr, 0.0, 0.0, 0.0], NodeAnnotations(scratch_bytes=(2 * _align_up(mp * np_ * 2) + 2 * _align_up(mp * mp * 2) + _align_up(mp * np_) + _align_up(mp * mp) + 256) if min(r, cl) > 0 else 0, lr=lr, steps=st)
        opt_kind = "lm_head_topk_ce_bwd" if kind == MG_OP_LM_HEAD_TOPK_CE_BWD else ("opt_adamw" if kind == MG_OP_OPT_ADAMW else "opt_muon_ns")
        c.nodes.append(IRNode(kind, dtm, inps, [n.name], u, fv, region_id=c.region, branch_id=c.branch, attrs=ex.updated(fx_node=n.name, device=p_dev or c.dev), op=IndexMapOp(kind=opt_kind)))
        return True
    return _fn

def _is_strided_view_consumer(u: fx.Node) -> bool:
    if is_einsum_op(u): return True
    if u.op == "call_function":
        return target_name(u.target) in (FUNCTIONAL_MM_TARGETS | FUNCTIONAL_BMM_TARGETS | FUNCTIONAL_ADDMM_TARGETS)
    return u.op == "call_method" and str(u.target) in ("matmul", "mm", "bmm", "addmm")

def _lift_transpose_view(n: fx.Node, c: _LiftCtx) -> bool:
    if not n.args or not isinstance(x_n := n.args[0], fx.Node): return False
    b0, sh0, st0 = c.strided_views[x_n.name] if x_n.name in c.strided_views else (x_n.name, node_meta_info(x_n)[0], None)
    if sh0 is None: return False
    nd = len(sh0)
    if len(n.args) >= 3 and isinstance(n.args[1], int) and isinstance(n.args[2], int):
        d0, d1 = int(n.args[1]) % nd, int(n.args[2]) % nd
        p = list(range(nd)); p[d0], p[d1] = p[d1], p[d0]; perm = tuple(p)
    elif nd == 2:
        perm = (1, 0)
    elif nd < 2:
        perm = tuple(range(nd))
    else:
        return False
    bst = st0 or row_major_strides(sh0)
    c.strided_views[n.name] = (b0, tuple(sh0[i] for i in perm), pst := tuple(bst[i] for i in perm))
    if n.users and all(_is_strided_view_consumer(u) for u in n.users): return True
    c.nodes.append(IRNode(_a.MG_OP_TRANSPOSE, c.mg_dt, [b0], [n.name], region_id=c.region, branch_id=c.branch, attrs=NodeAnnotations(fx_node=n.name, torch_dtype=c.dt, device=c.dev, perm=perm, permute=perm, strided_view_strides=pst), op=IndexMapOp(kind="transpose", perm=perm)))
    return True

def _lift_call_module(n: fx.Node, c: _LiftCtx) -> bool:
    if c.root_gm is None or not n.args or not isinstance(x_a := n.args[0], fx.Node): return False
    try: mod = c.root_gm.get_submodule(str(n.target))
    except AttributeError: return False
    if isinstance(mod, nn.Linear):
        w_nm = f"{n.target}.weight"; _register_param_value(c, w_nm, mod.weight)
        b_nm = f"{n.target}.bias" if mod.bias is not None else None
        if mod.bias is not None and b_nm is not None: _register_param_value(c, b_nm, mod.bias)
        x_sh, x_dt, x_dev, _ = node_meta_info_sym(x_a)
        if x_sh is None: return False
        return _emit_linear_with_optional_bias(c, n.name, x_a.name, w_nm, b_nm, n.name, x_sh, tuple(int(d) for d in mod.weight.shape), x_dt or mod.weight.dtype, mod.weight.dtype, x_dev or mod.weight.device)
    if isinstance(mod, nn.Embedding):
        w_nm = f"{n.target}.weight"; _register_param_value(c, w_nm, mod.weight)
        c.nodes.append(IRNode(_a.MG_OP_EMBEDDING, c.mg_dt, [w_nm, x_a.name], [n.name], [c.numel, 0, 0, 0, 0, 0, 0, 0], region_id=c.region, branch_id=c.branch, attrs=NodeAnnotations(fx_node=n.name, torch_dtype=c.dt, device=c.dev), op=IndexMapOp(kind="embedding")))
        return True
    if hasattr(nn, "RMSNorm") and isinstance(mod, nn.RMSNorm) and mod.weight is not None:
        w_nm = f"{n.target}.weight"; _register_param_value(c, w_nm, mod.weight)
        x_sh, x_dt, x_dev, _ = node_meta_info_sym(x_a)
        if x_sh is None or not x_sh or x_sh[-1] is None: return False
        dt_eff = x_dt or mod.weight.dtype
        mg_dt = torch_to_mg_dtype(dt_eff)
        rows, dim, eps = leading_m_from_dims(x_sh), int(x_sh[-1]), float(mod.eps or 1e-6)
        if mg_dt not in DENSE_ATOM: return False
        ia = _vatom(x_a.name, c.values, mg_dt)
        prog = lift_rms_norm_to_tile_ir(max(1, rows), max(1, dim), eps=eps, in_atom=ia, out_atom=DENSE_ATOM[mg_dt], name=n.name)
        c.nodes.append(IRNode(_a.MG_OP_RMS_NORM, mg_dt, [x_a.name, None, w_nm], [n.name], [rows, dim, 0, 0, 0, 0, 0, 0], [eps, 0.0, 0.0, 0.0], region_id=c.region, branch_id=c.branch, attrs=NodeAnnotations(fx_node=n.name, torch_dtype=dt_eff, device=x_dev or c.dev, shape=x_sh, tile_program=prog)))
        return True
    for m_cls, ew_code in ((nn.SiLU, _a.MG_EW_SILU), (nn.GELU, _a.MG_EW_GELU), (nn.ReLU, _a.MG_EW_RELU), (nn.Tanh, _a.MG_EW_TANH), (nn.Sigmoid, _a.MG_EW_SIGMOID)):
        if isinstance(mod, m_cls): return _lift_unary_ew(ew_code)(n, c)
    return False

_EXACT_LIFTERS: dict[str, Callable[[fx.Node, _LiftCtx], bool]] = {
    **{k: _lift_add for k in FUNCTIONAL_ADD_TARGETS}, **{k: _lift_mul for k in FUNCTIONAL_MUL_TARGETS},
    **{k: _lift_sub_or_rsub for k in FUNCTIONAL_SUB_TARGETS}, **{k: _lift_rms_norm for k in FUNCTIONAL_RMS_NORM_TARGETS},
    **{k: _lift_linear_or_matmul for k in (FUNCTIONAL_LINEAR_TARGETS | FUNCTIONAL_MM_TARGETS | FUNCTIONAL_BMM_TARGETS)},
    **{k: _lift_addmm for k in FUNCTIONAL_ADDMM_TARGETS},
    **{k: _lift_draft_gqa(MG_OP_DRAFT_GATHER_GQA_FWD) for k in DRAFT_GATHER_GQA_FWD_TARGETS},
    **{k: _lift_draft_gqa(MG_OP_DRAFT_GATHER_GQA_BWD) for k in DRAFT_GATHER_GQA_BWD_TARGETS},
    **{k: _lift_draft_gqa(MG_OP_DRAFT_GATHER_GQA_BWD_CTX) for k in DRAFT_GATHER_GQA_BWD_CTX_TARGETS},
    **{k: _lift_opt_or_ce(MG_OP_LM_HEAD_TOPK_CE_BWD) for k in LM_HEAD_TOPK_CE_BWD_TARGETS},
    **{k: _lift_opt_or_ce(MG_OP_OPT_ADAMW) for k in OPT_ADAMW_TARGETS},
    **{k: _lift_opt_or_ce(MG_OP_OPT_MUON_NS) for k in OPT_MUON_NS_TARGETS},
    "mesh::recurrent_carry_step": _lift_recurrent_carry, "mesh::recurrent_carry_step.default": _lift_recurrent_carry,
    "mesh::residual_codec_linear": lambda n, c: _lift_wcodec_linear(n, c, residual=True),
    "mesh::residual_codec_linear.default": lambda n, c: _lift_wcodec_linear(n, c, residual=True),
    "mesh::wcodec_linear": _lift_wcodec_linear, "mesh::wcodec_linear.default": _lift_wcodec_linear,
}
_METHOD_LIFTERS: dict[str, Callable[[fx.Node, _LiftCtx], bool]] = {
    "add": _lift_add, "mul": _lift_mul, "sub": _lift_sub_or_rsub, "rsub": _lift_sub_or_rsub,
    "matmul": _lift_linear_or_matmul, "mm": _lift_linear_or_matmul, "bmm": _lift_linear_or_matmul, "addmm": _lift_addmm,
    "silu": _lift_unary_ew(_a.MG_EW_SILU), "gelu": _lift_unary_ew(_a.MG_EW_GELU), "relu": _lift_unary_ew(_a.MG_EW_RELU),
    "tanh": _lift_unary_ew(_a.MG_EW_TANH), "sigmoid": _lift_unary_ew(_a.MG_EW_SIGMOID),
    "t": _lift_transpose_view,
    "transpose": _lift_transpose_view,
    "permute": _lift_structural(_a.MG_OP_TRANSPOSE, lambda n: IndexMapOp(kind="transpose", perm=tuple(int(d) for d in n.args[1:] if isinstance(d, int))), lambda n: {"permute": tuple(n.args[1:]) if len(n.args) > 1 else ()}),
    "sum": _lift_row_reduction(SUM_COMBINE_IR, "sum"),
    "mean": _lift_row_reduction(_MEAN_COMBINE_IR, "mean"),
    "amax": _lift_row_reduction(MAX_COMBINE_IR, "amax"),
    "amin": _lift_row_reduction(MIN_COMBINE_IR, "amin"),
    "logsumexp": _lift_row_reduction(ONLINE_LSE_COMBINE_IR, "lse"),
}
def _lift_scalar(kind: PointwiseKind, *, rhs_index: int = 1, rhs_name: str = "other") -> Callable[[fx.Node, _LiftCtx], bool]:
    def lift(n: fx.Node, c: _LiftCtx) -> bool:
        if not n.args or not isinstance(n.args[0], fx.Node) or set(n.kwargs) - {rhs_name}:
            return False
        inputs: list[str | None] = [n.args[0].name]
        expr = scalar_expr_from_op(kind)
        if isinstance(expr, ScalarBinary):
            rhs = n.args[rhs_index] if len(n.args) > rhs_index else n.kwargs.get(rhs_name)
            if rhs is n.args[0]:
                expr = replace(expr, b=expr.a)
            elif isinstance(rhs, fx.Node):
                inputs = _broadcast_inputs(n, c, n.args[0], rhs)
            elif isinstance(rhs, (int, float)):
                expr = replace(expr, b=ScalarConst(float(rhs)))
            else:
                return False
        c.nodes.append(IRNode(MG_OP_AIR_KERNEL, c.mg_dt, inputs, [n.name], [c.numel]+[0]*7,
                            region_id=c.region, branch_id=c.branch, op=PointwiseOp(expr),
                            attrs=NodeAnnotations(fx_node=n.name, shape=c.shape, torch_dtype=c.dt, device=c.dev)))
        return True
    return lift


_MAP_LIFTERS = {
    **dict.fromkeys(("slice", "slice_copy"), _lift_index_map(IndexMapKind.SLICE)),
    **dict.fromkeys(("view", "view_as", "view_copy", "_unsafe_view", "unsqueeze", "squeeze"), _lift_index_map(IndexMapKind.VIEW)),
    **dict.fromkeys(("reshape", "reshape_as", "flatten", "unflatten"), _lift_index_map(IndexMapKind.RESHAPE)),
    **dict.fromkeys(("expand", "expand_as", "expand_copy", "broadcast", "broadcast_to"), _lift_index_map(IndexMapKind.BROADCAST)),
    "abs": _lift_scalar(PointwiseKind.ABS),
    "square": _lift_scalar(PointwiseKind.MUL, rhs_index=0),
    "clamp_min": _lift_scalar(PointwiseKind.MAX, rhs_name="min"),
    "copysign": _lift_scalar(PointwiseKind.COPYSIGN),
}
_METHOD_LIFTERS.update(_MAP_LIFTERS)

_PREFIX_LIFTERS: tuple[tuple[str, Callable[[fx.Node, _LiftCtx], bool]], ...] = (
    *((f"aten::{target}", lift) for target, lift in _MAP_LIFTERS.items()),
    ("prims::broadcast_in_dim", _lift_broadcast_in_dim),
    ("prims::reshape", _MAP_LIFTERS["reshape"]),
    ("prims::copysign", _MAP_LIFTERS["copysign"]),
    *((f"aten::{kind.value}", _lift_scalar(kind)) for kind in (
        PointwiseKind.EXP, PointwiseKind.EXP2, PointwiseKind.LOG, PointwiseKind.LOG2,
        PointwiseKind.SQRT, PointwiseKind.RSQRT, PointwiseKind.NEG, PointwiseKind.DIV, PointwiseKind.POW)),
    ("aten::reciprocal", _lift_scalar(PointwiseKind.RECIP)),
    ("aten::rms_norm", _lift_rms_norm), ("aten::sub", _lift_sub_or_rsub), ("aten::rsub", _lift_sub_or_rsub),
    ("aten::sum", _lift_row_reduction(SUM_COMBINE_IR, "sum")),
    ("aten::mean", _lift_row_reduction(_MEAN_COMBINE_IR, "mean")),
    ("aten::amax", _lift_row_reduction(MAX_COMBINE_IR, "amax")),
    ("aten::amin", _lift_row_reduction(MIN_COMBINE_IR, "amin")),
    ("aten::logsumexp", _lift_row_reduction(ONLINE_LSE_COMBINE_IR, "lse")),
    ("aten::silu", _lift_unary_ew(_a.MG_EW_SILU)), ("aten::gelu", _lift_unary_ew(_a.MG_EW_GELU)),
    ("aten::relu", _lift_unary_ew(_a.MG_EW_RELU)), ("aten::tanh", _lift_unary_ew(_a.MG_EW_TANH)),
    ("aten::sigmoid", _lift_unary_ew(_a.MG_EW_SIGMOID)), ("aten::scaled_dot_product_attention", _lift_sdpa),
    ("mesh::head_norm_rope_kv", _lift_structural(_a.MG_OP_HEAD_NORM_ROPE, FrameCastOp(is_rope=True))), ("mesh::kv_sdpa_decode", _lift_structural(_a.MG_OP_KV_SDPA_DECODE, Stream2COp())), ("mesh::paged_mixed_attention", _lift_paged_mixed_attention),
    ("mesh::allreduce", _lift_structural(_a.MG_OP_ALLREDUCE, TransferOp(collective_kind="all_reduce"), lambda _: {"collective": True})),
    ("aten::embedding", _lift_structural(_a.MG_OP_EMBEDDING, IndexMapOp(kind="embedding"))), ("aten::index_select", _lift_structural(_a.MG_OP_GATHER_ROWS, IndexMapOp(kind="gather_rows"))),
    ("aten::cat", _lift_structural(_a.MG_OP_CONCAT, lambda n: IndexMapOp(kind="concat", concat_dim=int(n.args[1]) if len(n.args) > 1 and isinstance(n.args[1], int) else 0), lambda n: {"dim": int(n.args[1]) if len(n.args) > 1 and isinstance(n.args[1], int) else 0})),
    ("aten::t", _lift_transpose_view),
    ("aten::transpose", _lift_transpose_view),
    ("aten::permute", _lift_structural(_a.MG_OP_TRANSPOSE, lambda n: IndexMapOp(kind="transpose", perm=tuple(int(d) for d in n.args[1] if isinstance(d, int)) if len(n.args) > 1 and isinstance(n.args[1], (list, tuple)) else ()), lambda n: {"permute": tuple(n.args[1]) if len(n.args) > 1 and isinstance(n.args[1], (list, tuple)) else ()})),
    ("aten::zeros", _lift_structural(_a.MG_OP_ZERO_F32, PointwiseOp(expr=ScalarConst(0.0)))), ("aten::zeros_like", _lift_structural(_a.MG_OP_ZERO_F32, PointwiseOp(expr=ScalarConst(0.0)))),
)

@dataclass(frozen=True)
class FXProgram:
    """Source dialect. Preserve graph identity, symbolic metadata, pytrees and state."""
    source: Any
    graph: fx.Graph
    root: fx.GraphModule | None
    weights: frozenset[str]

    def decompose(self, rules: Mapping[Any, Callable[..., Any]]) -> FXProgram:
        """Expand registered ATen calls on a new export while retaining this source."""
        return capture_fx_program(self.source.run_decompositions(dict(rules)))

    def parameters(self) -> dict[str, torch.Tensor]:
        if isinstance(self.source, torch.export.ExportedProgram):
            state = {**self.source.state_dict, **self.source.constants}
            return {spec.arg.name: state[spec.target] for spec in self.source.graph_signature.input_specs
                    if spec.target in state and isinstance(state[spec.target], torch.Tensor)}
        if self.root is None:
            return {}
        state = dict(self.root.state_dict())
        for fn in self.graph.nodes:
            if fn.op == "get_attr" and fn.target in state:
                state[fn.name] = state[fn.target]
        return state

    def module(self) -> fx.GraphModule:
        if isinstance(self.source, torch.export.ExportedProgram):
            return self.source.module()
        if self.root is not None:
            return self.root
        return fx.GraphModule({}, self.graph)


def capture_fx_program(source: Any) -> FXProgram:
    if isinstance(source, FXProgram):
        return source
    if isinstance(source, fx.Graph):
        graph, root = source, source.owning_module
    else:
        root = getattr(source, "graph_module", source)
        graph = root.graph
    sig = getattr(source, "graph_signature", None)
    weights = {s.arg.name for s in getattr(sig, "input_specs", ())
               if s.kind in (InputKind.PARAMETER, InputKind.CONSTANT_TENSOR, InputKind.BUFFER)}
    if isinstance(root, fx.GraphModule):
        weights.update(dict(root.named_parameters()))
    return FXProgram(source, graph, root, frozenset(weights))


_CAST_METHODS = frozenset((
    "to", "type", "type_as", "float", "double", "half", "bfloat16", "bool",
    "byte", "char", "short", "int", "long", "cfloat", "cdouble",
))


def _dtype_alias(fn: fx.Node) -> bool:
    if not fn.args or not isinstance(fn.args[0], fx.Node):
        return False
    if fn.op == "call_method":
        return fn.target in _CAST_METHODS
    return is_op(fn, "aten::_to_copy", "aten::to", "aten::type_as", "prims::convert_element_type",
                 "aten::_cast_Byte", "aten::_cast_Char", "aten::_cast_Short", "aten::_cast_Int",
                 "aten::_cast_Long", "aten::_cast_Half", "aten::_cast_Float", "aten::_cast_Double")


def _numerical_projection(graph: fx.Graph) -> tuple[fx.Graph, dict[str, str]]:
    """Quotient source casts, keeping the captured FX graph intact for provenance."""
    if not any(_dtype_alias(n) for n in graph.nodes):
        return graph, {}
    projected = fx.Graph()
    env = {}
    aliases = {}
    affected = set()
    for original in graph.nodes:
        if _dtype_alias(original):
            operand = env[original.args[0]]
            env[original] = operand
            aliases[original.name] = operand.name
            affected.add(original)
            continue
        if is_op(original, "aten::_assert_tensor_metadata") and not original.users and "dtype" in original.kwargs:
            continue
        n = projected.node_copy(original, lambda arg: env[arg])
        env[original] = n
        if any(x in affected for x in original.all_input_nodes):
            affected.add(original)
            # Export propagated the erased cast through FakeTensor metadata.
            # Reconstruct the operand domain without materializing a tensor.
            dt = node_meta_info_sym(original)[1]
            if dt is not None and (dt.is_floating_point or dt.is_complex or any(
                    node_meta_info_sym(a)[1] == dt for a in original.all_input_nodes if a in affected)):
                operands = [node_meta_info_sym(a)[1] for a in n.all_input_nodes]
                numeric = [t for t in operands if t is not None and (t.is_floating_point or t.is_complex)]
                if numeric:
                    n.meta["mesh_operand_dtype"] = next((t for t in numeric if t.is_complex), numeric[0])
    return projected, aliases


def lift_fx_to_mesh_ir(
    graph: fx.Graph | fx.GraphModule | Any, *, opaque_op_kind: int = FX_OP_OPAQUE_USE,
) -> tuple[MeshIRGraph, dict[str, fx.Node]]:
    """Annotate captured source calls without inventing semantics for unexpanded calls."""
    source = capture_fx_program(graph)
    fx_graph, aliases = _numerical_projection(source.graph)
    sig_weights, root_gm = source.weights, source.root
    values: dict[str, IRValue] = {}; nodes: list[IRNode] = []; fx_map: dict[str, fx.Node] = {}
    strided_views: dict[str, tuple[str, tuple[int, ...], tuple[int, ...] | None]] = {}
    for fn in fx_graph.nodes:
        fx_map[fn.name] = fn
        shape, dt, dev = node_meta_info(fn)
        mg_dt, nbytes, reg, br = torch_to_mg_dtype(dt), shape_nbytes(shape, dt), int(fn.meta.get("region_id", 0)), int(fn.meta.get("branch_id", 0))
        def_expr, def_desc = _source_codec(dt)
        if fn.op in ("placeholder", "get_attr"):
            is_w = fn.op == "get_attr" or fn.name in sig_weights or "weight" in fn.name
            values[fn.name] = IRValue(fn.name, shape or (), mg_dt, nbytes, buf_kind=_a.MG_BUF_WEIGHT if is_w else _a.MG_BUF_ARENA, is_persistent=True, domain=DataDomain.WEIGHT if is_w else DataDomain.RESIDUAL_ACT, codec_expr=def_expr, codec_descriptor=def_desc, source_dtype=dt, phase_domain=_phase_domain(dt))
            continue
        if fn.op == "output":
            esc: list[str | None] = []; collect_fx_node_inputs(fn.args, esc)
            for nm in esc:
                if nm is not None and nm in values: values[nm].is_persistent = True
            nodes.append(IRNode(opaque_op_kind, _a.MG_DTYPE_U32, esc, [], region_id=reg, branch_id=br, attrs=NodeAnnotations(fx_node=fn.name, is_graph_output=True), op=IndexMapOp(kind="graph_output")))
            continue
        values[fn.name] = IRValue(fn.name, shape or (), mg_dt, nbytes, buf_kind=_a.MG_BUF_TRANSIENT, domain=DataDomain.RESIDUAL_ACT, codec_expr=def_expr, codec_descriptor=def_desc, source_dtype=dt, phase_domain=_phase_domain(dt))
        ctx = _LiftCtx(mg_dt, dt, dev, shape, math.prod(shape) if shape is not None else 0, reg, br, strided_views, values, nodes, root_gm)
        tname, matched = (target_name(fn.target) if fn.op == "call_function" else str(fn.target)), False
        if fn.op == "call_function":
            if is_einsum_op(fn): matched = _lift_einsum(fn, ctx)
            elif (handler := _EXACT_LIFTERS.get(tname)) is not None: matched = handler(fn, ctx)
            else:
                for pfx, ph in _PREFIX_LIFTERS:
                    if tname == pfx or tname.startswith(pfx + "."): matched = ph(fn, ctx); break
        elif fn.op == "call_method" and (mh := _METHOD_LIFTERS.get(tname)) is not None: matched = mh(fn, ctx)
        elif fn.op == "call_module": matched = _lift_call_module(fn, ctx)
        if not matched:
            names = [arg.name for arg in fn.all_input_nodes]
            nodes.append(IRNode(opaque_op_kind, mg_dt, names, [fn.name], region_id=reg, branch_id=br,
                                attrs=NodeAnnotations(fx_node=fn.name), op=SourceCall(fn.name, fn.op, tname)))
    if aliases:
        fx_map = {n.name: n for n in source.graph.nodes}
    metadata = {"source_aliases": aliases} if aliases else {}
    return MeshIRGraph(nodes=nodes, values=values, source_program=source, metadata=metadata), fx_map

def lower_fx_to_mesh_ir(
    program_or_graph: fx.Graph | fx.GraphModule | Any, *, world_size: int = 1, rank: int = 0,
    hardware: str | None = None, node_arch: NodeArch | None = None,
    min_snr_db: float = 28.0, opaque_op_kind: int = FX_OP_OPAQUE_USE,
) -> MeshIRGraph:
    ir_graph, _ = lift_fx_to_mesh_ir(program_or_graph, opaque_op_kind=opaque_op_kind)
    if node_arch is not None:
        ir_graph.metadata["node_arch"] = node_arch
    elif hardware is not None:
        ir_graph.metadata["node_arch"] = get_node_arch(hardware)
    return run_numerics_ir_pipeline(ir_graph, tp_size=max(1, int(world_size)), tp_rank=int(rank), min_snr_db=min_snr_db)

# 4. Concatenative MeshIRGraph -> TileMonoidProgram Annotation Pass

_TRANSFER_ALIASES = {k: v[0] for k, v in _COLLECTIVE_ALIASES.items()}
_MG_WIRE_NAMES = {_a.MG_WIRE_BF16: "bf16", _a.MG_WIRE_F32: "fp32", _a.MG_WIRE_GATHER: "bf16", _a.MG_WIRE_HAD8: "had8", _a.MG_WIRE_HAD8_GATHER: "had8", _a.MG_WIRE_AUTO: "had6_pk", _a.MG_WIRE_HAD6_PK: "had6_pk"}
_WIRE_ALIASES = {"had6_pk": "had6_pk", "had_int6_pk": "had6_pk", "had6": "had6_pk", "had_int6_wire_v1": "had6_pk", "had_int8": "had8", "had8": "had8", "had8_gather": "had8", "had_int8_wire_v1": "had8", "nvfp4_pk": "nvfp4_pk", "nvfp4": "nvfp4_pk", "fp4": "nvfp4_pk", "bf16": "bf16", "fp16": "bf16", "f16": "bf16"}
_INDIRECT_KEYS = ("indirect_grid_edge", "indirect_offset_bytes", "indirect_max_grid", "predicate_edge", "ragged_offsets_edge")
def _ingest_codomain(value: str | ExecCodomain) -> ExecCodomain:
    if isinstance(value, ExecCodomain):
        return value
    aliases = {"fp32": "f32", "fp16": "f16", "fp8_e4m3": "fp8", "nvfp4": "fp4",
               "int4": "i4", "int6": "i6", "int8": "i8", "mpp_i8": "i8"}
    key = value.strip().lower()
    return ExecCodomain(aliases.get(key, key))


_CODEC_SOLVER_TAG_KEYS = ("weight_codec", "kv_codec", "wire_codec_expr", "wire_codec", "codec_expr", "b_domain", "direct_ring_publish", "skip_fwht", "act_codomain", "solver_plan", "selected_plan")
_PRESERVED_TILE_META_KEYS = ("tile_plan", "coded_in_rep", "coded_weight_rep", "coded_out_rep", "unfolded_diag", "residual_rank", "egraph_shared_gauge_group", "kv_view_mode", "crossing_plan", "comm_cut_left", "comm_cut_right")

def _nu(node: Any, i: int, d: int = 0) -> int:
    u = getattr(node, "u", ()); return int(u[i]) if i < len(u) else d
def _nf(node: Any, i: int, d: float = 0.0) -> float:
    f = getattr(node, "f", ()); return float(f[i]) if i < len(f) else d
def _vsh(nm: str | None, vals: Mapping[str, Any]) -> tuple[int, ...]:
    sh = getattr(vals.get(nm), "shape", ()) if nm else ()
    return tuple(int(x) for x in sh) if sh else ()
def _is_non_trivial_codec_expr(expr: Any) -> bool:
    return isinstance(expr, CodecExpr) and not (isinstance(expr, CodecAtom) and expr.kind in (AtomKind.BF16, AtomKind.FP32))

def _vatom(nm: str | None, vals: Mapping[str, Any], dt: int) -> TensorAtom:
    if nm and nm in vals:
        if isinstance(pa := getattr(getattr(vals[nm], "mixed_domain", None), "primary_atom", None), TensorAtom): return pa
        if isinstance(ce := vals[nm].codec_expr, CodecAtom): return codec_carrier(ce)[0]
        dt = vals[nm].mg_dtype
    return DENSE_ATOM[int(dt)]

def _vdomain(nm: str | None, vals: Mapping[str, Any], k_extent: int, fallback_atom: TensorAtom) -> MixedTensorDomain:
    k_eff = max(1, int(k_extent))
    if nm and nm in vals:
        v = vals[nm]
        if isinstance(md := getattr(v, "mixed_domain", None), MixedTensorDomain): return md
        if _is_non_trivial_codec_expr(ce := getattr(v, "codec_expr", None)): return MixedTensorDomain.from_codec_expr(ce, k_eff)
        return MixedTensorDomain.uniform(k_eff, fallback_atom, basis="fwht64" if bool(getattr(v, "in_hadamard_basis", False)) else "id")
    return MixedTensorDomain.uniform(k_eff, fallback_atom)

def _resolve_weight_codec(attrs: NodeAnnotations, in1: str | None, vals: Mapping[str, Any]) -> Any:
    if (wc := (attrs.weight_codec if attrs.weight_codec is not None else attrs.codec_expr)) is not None: return wc
    return ce if (in1 and in1 in vals and _is_non_trivial_codec_expr(ce := getattr(vals[in1], "codec_expr", None))) else None

def _resolve_kv_codec(attrs: NodeAnnotations, in1: str | None, in2: str | None, vals: Mapping[str, Any]) -> Any:
    if (kvc := attrs.kv_codec) is not None: return kvc
    return next((ce for nm in (in1, in2) if nm and nm in vals and _is_non_trivial_codec_expr(ce := getattr(vals[nm], "codec_expr", None))), None)

def _resolve_b_domain(attrs: NodeAnnotations, in1: str | None, vals: Mapping[str, Any], k_extent: int, weight_codec: Any) -> MixedTensorDomain:
    if isinstance(bd := attrs.b_domain, MixedTensorDomain): return bd
    if in1 and in1 in vals and isinstance(md := getattr(vals[in1], "mixed_domain", None), MixedTensorDomain): return md
    if isinstance(weight_codec, CodecExpr): return MixedTensorDomain.from_codec_expr(weight_codec, max(1, int(k_extent)))
    return _vdomain(in1, vals, k_extent, TensorAtom.BF16)

def _resolve_out_domain(attrs: NodeAnnotations, out0: str | None, vals: Mapping[str, Any], width: int, out_a: TensorAtom) -> MixedTensorDomain:
    if isinstance(od := attrs.out_domain, MixedTensorDomain): return od
    if out0 and out0 in vals and isinstance(md := getattr(vals[out0], "mixed_domain", None), MixedTensorDomain): return md
    return MixedTensorDomain.uniform(max(1, int(width)), out_a)

def _resolve_qkv_domains(attrs: NodeAnnotations, in0: str | None, in1: str | None, in2: str | None, vals: Mapping[str, Any], dk: int, dv: int, dt: int) -> tuple[MixedTensorDomain | None, MixedTensorDomain | None, MixedTensorDomain | None]:
    def _one(dom: MixedTensorDomain | None, nm: str | None, d: int) -> MixedTensorDomain | None:
        if isinstance(dom, MixedTensorDomain): return dom
        return _vdomain(nm, vals, max(1, d), _vatom(nm, vals, dt)) if (nm and nm in vals) else None
    return _one(attrs.q_domain, in0, dk), _one(attrs.k_domain, in1, dk), _one(attrs.v_domain, in2, dv)

def _mk_contract(m: int, n: int, k: int, *, batch: int = 1, in_a: TensorAtom = TensorAtom.BF16, act: str = "", softcap: float = 0.0, a_domain: MixedTensorDomain | None = None, b_domain: MixedTensorDomain | None = None) -> TensorContract:
    B, M, N, K = max(1, int(batch)), max(1, int(m)), max(1, int(n)), max(1, int(k))
    return TensorContract(
        (B, M, K) if B > 1 else (M, K), (B, N, K) if B > 1 else (N, K), (B, M, N) if B > 1 else (M, N),
        (B,) if B > 1 else (), (M * K,) if B > 1 else (), (N * K,) if B > 1 else (), (M * N,) if B > 1 else (),
        M, N, K, K, 1, 1, K, N, 1, False, True, epilogue=EpilogueSpec(act=act, softcap=float(softcap)),
        a_domain=a_domain or MixedTensorDomain.uniform(K, in_a), b_domain=b_domain or MixedTensorDomain.uniform(K, TensorAtom.BF16),
        compute_atom=TensorAtom.BF16 if in_a == TensorAtom.FP32 else in_a,
    )

def _mk_softmax(tb: int, ql: int, kvl: int, dk: int, dv: int, *, scale: float = 0.0, causal: bool = True, softcap: float = 0.0, win: int = 0, save_lse: bool = False, q_domain: MixedTensorDomain | None = None, k_domain: MixedTensorDomain | None = None, v_domain: MixedTensorDomain | None = None) -> StreamingSoftmaxContract:
    B, Q, KV, Dk, Dv = max(1, int(tb)), max(1, int(ql)), max(1, int(kvl)), max(1, int(dk)), max(1, int(dv))
    return StreamingSoftmaxContract((B,), (Q * Dk,), (KV * Dk,), (KV * Dv,), (Q * Dv,), Q, KV, Dk, Dv, Dk, 1, Dk, 1, Dv, 1, Dv, 1, scale=float(scale) if float(scale) > 0.0 else (1.0 / math.sqrt(float(Dk))), softcap=float(softcap), causal=bool(causal), window_size=max(0, int(win)), save_lse=bool(save_lse), q_domain=q_domain, k_domain=k_domain, v_domain=v_domain)

def _preserve_node_annotations(prog: TileMonoidProgram, attrs: NodeAnnotations) -> TileMonoidProgram:
    upd: dict[str, Any] = {}
    if prog.indirect_domain is None and isinstance(ind := attrs.indirect_domain, IndirectTileDomain): upd["indirect_domain"] = ind
    if prog.collective_spec is None and isinstance(cspec := attrs.collective_spec, ClusterCollectiveSpec): upd["collective_spec"] = cspec
    if prog.dual_view_kv is None and isinstance(dv := (attrs.dual_view_kv if attrs.dual_view_kv is not None else attrs.dual_view_morphism), DualViewPayloadMorphism): upd["dual_view_kv"] = dv
    ex_keys = {k for k, _ in prog.metadata}
    if extra := tuple((k, v) for k, v in attrs.present_fields() if k in _PRESERVED_TILE_META_KEYS and k not in ex_keys): upd["metadata"] = prog.metadata + extra
    return replace(prog, **upd) if upd else prog

def _ingest_wire_codec(attrs: NodeAnnotations) -> CodecExpr | None:
    raw = attrs.wire_codec_expr
    if raw is None:
        raw = (attrs.wire_codec if attrs.wire_codec is not None else attrs.wire_mode)
    if isinstance(raw, CodecExpr):
        return raw
    if isinstance(raw, int) and not isinstance(raw, bool):
        raw = _MG_WIRE_NAMES[raw]
    if isinstance(raw, str) and (key := raw.strip().lower()):
        return parse_codec_expr(_WIRE_ALIASES.get(key, key))
    return None


def _lift_transfer_tile(node: Any, attrs: NodeAnnotations, vals: Mapping[str, Any], op: TransferOp, dt: int, in0: str | None, out0: str | None) -> TileMonoidProgram:
    ck = _TRANSFER_ALIASES.get(op.collective_kind, op.collective_kind)
    explicit = attrs.wire_codec_expr
    wce = explicit or ATOM_WIRE_BF16
    _, bt, _, _ = project_codec_expr(wce)
    ws = max(1, int((attrs.world_size if attrs.world_size is not None else attrs.tp_size if attrs.tp_size is not None else 2 if ck in (CollectiveAlgebra.ALL_REDUCE, CollectiveAlgebra.ALL_TO_ALL, CollectiveAlgebra.REDUCE_SCATTER) else 1) or 1))
    is_red, sh = ck in (CollectiveAlgebra.ALL_REDUCE, CollectiveAlgebra.REDUCE_SCATTER), _vsh(in0, vals) or _vsh(out0, vals)
    R, C = max(1, (math.prod(sh[:-1]) if len(sh) >= 2 else (_nu(node, 1) or _nu(node, 0) or 1))), max(1, (sh[-1] if sh else (_nu(node, 2) or _nu(node, 1) or 1)))
    ia, oa = _vatom(in0, vals, dt), (DENSE_ATOM[int(dt)])
    eff_coll, cspec_node = getattr(getattr(node, "effects", None), "collective", None), getattr(node, "crossing_spec", None)
    extra_meta = (*((("crossing_spec", cspec_node),) if cspec_node is not None else ()), *((("collective_effect", eff_coll),) if eff_coll is not None else ()))
    mk = op.reduction((attrs.monoid_kind if attrs.monoid_kind is not None else attrs.monoid))
    combine = op.combine or attrs.combine_ir or builtin_combine_ir(mk)
    is_lin = not is_red or mk is MonoidKind.SUM
    if isinstance(raw_cs := attrs.collective_spec, ClusterCollectiveSpec): coll_spec = raw_cs
    else:
        monoid = PureMonoid(mk, combine.alg_class, combine.identities)
        coll_spec = ClusterCollectiveSpec(ws, int((attrs.rank if attrs.rank is not None else attrs.tp_rank if attrs.tp_rank is not None else 0) or 0), str(attrs.group_name or (getattr(eff_coll, "group_name", "") if eff_coll is not None else "") or ck), TransportKind(attrs.transport or TransportKind.TB5_RDMA), monoid, wce)
    prog = lift_transfer_to_tile_ir(
        ck, R, C, ws,
        in_atom=ia, out_atom=oa, in_basis=bt, out_basis=bt,
        wire_codec=explicit,
        wire_codec_expr=explicit,
        is_linear_homomorphic=is_lin, monoid_kind=mk, combine_ir=combine,
        collective_spec=coll_spec,
        extra_meta=extra_meta,
    )
    return _preserve_node_annotations(prog, attrs)

def _attach_attention_codecs(prog: TileMonoidProgram, attrs: NodeAnnotations, in1: str | None, in2: str | None, values: Mapping[str, Any]) -> TileMonoidProgram:
    upd: dict[str, Any] = {}
    if prog.kv_codec is None and (kvc := _resolve_kv_codec(attrs, in1, in2, values)) is not None: upd["kv_codec"] = kvc
    if prog.dual_view_kv is None and isinstance(dv := (attrs.dual_view_kv if attrs.dual_view_kv is not None else attrs.dual_view_morphism), DualViewPayloadMorphism): upd["dual_view_kv"] = dv
    return _preserve_node_annotations(replace(prog, **upd) if upd else prog, attrs)

def lift_ir_node_to_tile_program(node: Any, values: Mapping[str, Any]) -> tuple[str, TileMonoidProgram | None]:
    attrs = NodeAnnotations.ingest(node.attrs)
    if (wire := _ingest_wire_codec(attrs)) is not None:
        attrs = attrs.updated(wire_codec=wire, wire_codec_expr=wire)
    for key, value in (("scale_mode", attrs.scale_mode), ("src_scale_mode", attrs.src_scale_mode)):
        if isinstance(value, str):
            attrs = attrs.updated(**{key: ScaleGranularity(value.strip().lower() or "none")})
    if attrs.act_codomain:
        attrs = attrs.updated(act_codomain=_ingest_codomain(attrs.act_codomain))
    node.attrs = attrs
    inps, outs = tuple(getattr(node, "inputs", ()) or ()), tuple(getattr(node, "outputs", ()) or ())
    in0, in1, in2, out0 = (inps[0] if len(inps) > 0 else None), (inps[1] if len(inps) > 1 else None), (inps[2] if len(inps) > 2 else None), (outs[0] if outs else None)
    if isinstance(ex := attrs.tile_program, TileMonoidProgram):
        upd: dict[str, Any] = {}
        if ex.weight_codec is None and (wc := _resolve_weight_codec(attrs, in1, values)) is not None: upd["weight_codec"] = wc
        if ex.kv_codec is None and (kvc := _resolve_kv_codec(attrs, in1, in2, values)) is not None: upd["kv_codec"] = kvc
        ex_eff = _preserve_node_annotations(replace(ex, **upd) if upd else ex, attrs)
        return str(attrs.tile_op_family or dict(ex_eff.metadata).get("op_family") or ex_eff.kind or "tile_program"), ex_eff
    kind, dt = int(getattr(node, "kind", -1)), int(getattr(node, "mg_dtype", _a.MG_DTYPE_BF16))
    out_a = DENSE_ATOM.get(dt)
    op: TileOp = node.op

    if isinstance(op, ContractOp):
        if isinstance(ec := attrs.contract, TensorContract):
            wc = _resolve_weight_codec(attrs, in1, values); ec_upd: dict[str, Any] = {}
            if ec.a_domain is None: ec_upd["a_domain"] = attrs.a_domain if isinstance(attrs.a_domain, MixedTensorDomain) else _vdomain(in0, values, int(ec.K), _vatom(in0, values, dt))
            if ec.b_domain is None: ec_upd["b_domain"] = _resolve_b_domain(attrs, in1, values, int(ec.K), wc)
            if ec_upd: ec = replace(ec, **ec_upd)
            prog = _preserve_node_annotations(lift_contract_to_tile_ir(ec, out_domain=_resolve_out_domain(attrs, out0, values, int(ec.N), out_a), attrs=attrs), attrs)
            return ("gemm", replace(prog, weight_codec=wc) if (wc is not None and prog.weight_codec is None) else prog)
        if op.is_dual or attrs.dual_contract_act is not None or kind == _a.MG_OP_GATE_UP_ACT:
            du, xs, ws = attrs.dual_contract_act, _vsh(in0, values), _vsh(in1, values)
            M, N, K, ac = (int(du.M), int(du.N), int(du.K), int(du.act_kind)) if du is not None else (_nu(node, 0) or (math.prod(xs[:-1]) if len(xs) >= 2 else 1), _nu(node, 1) or (ws[0] if len(ws) >= 2 else 1), _nu(node, 2) or (xs[-1] if xs else (ws[1] if len(ws) >= 2 else 1)), _nu(node, 3, 1))
            an = {"silu": "swiglu", "swiglu": "swiglu", "gelu": "geglu", "geglu": "geglu"}.get(str((attrs.act_kind if attrs.act_kind is not None else 'swiglu' if ac == 1 else 'geglu')).strip().lower(), "swiglu")
            wc = _resolve_weight_codec(attrs, in1, values)
            a_dom = attrs.a_domain if isinstance(attrs.a_domain, MixedTensorDomain) else _vdomain(in0, values, K, _vatom(in0, values, dt))
            prog = _preserve_node_annotations(lift_contract_to_tile_ir(_mk_contract(M, max(1, 2 * N), K, in_a=_vatom(in0, values, dt), act=an, a_domain=a_dom, b_domain=_resolve_b_domain(attrs, in1, values, K, wc)), out_domain=_resolve_out_domain(attrs, out0, values, N, out_a), attrs=attrs.updated(dual_contract_act=True)), attrs)
            extra_meta: tuple[tuple[str, Any], ...] = (("dual_contract_act", True), ("gate_up_n", N), ("act_kind", an))
            prog_inputs = prog.inputs
            if in2 is not None:
                u_dom = _resolve_b_domain(NodeAnnotations(), in2, values, K, _resolve_weight_codec(NodeAnnotations(), in2, values))
                prog_inputs = (*prog.inputs, TensorType("U", (max(1, N), max(1, K)), u_dom, LayoutMorphism((max(1, N), max(1, K)), (max(1, K), 1), 4 if u_dom.primary_atom == TensorAtom.FP32 else 2)))
                extra_meta += (("up_weight_edge", in2),)
            if wc is not None and prog.weight_codec is None: prog = replace(prog, weight_codec=wc)
            return ("gate_up_act", replace(prog, name=f"gate_up_{an}_m{M}_n{N}_k{K}", inputs=prog_inputs, metadata=prog.metadata + extra_meta))
        if op.trans_b and not op.is_grouped:
            xs, ws, os_ = _vsh(in0, values), _vsh(in1, values), _vsh(out0, values)
            M, N, K = _nu(node, 0) or (math.prod(xs[:-1]) if len(xs) >= 2 else 1), _nu(node, 1) or (ws[0] if len(ws) >= 2 else (os_[-1] if os_ else 1)), _nu(node, 2) or (xs[-1] if xs else (ws[1] if len(ws) >= 2 else 1))
            wc = _resolve_weight_codec(attrs, in1, values)
            a_dom = attrs.a_domain if isinstance(attrs.a_domain, MixedTensorDomain) else _vdomain(in0, values, K, _vatom(in0, values, dt))
            prog = _preserve_node_annotations(lift_contract_to_tile_ir(_mk_contract(M, N, K, batch=max(1, int((attrs.batch if attrs.batch is not None else attrs.B if attrs.B is not None else 1))), in_a=_vatom(in0, values, dt), act=str((attrs.act if attrs.act is not None else attrs.act_kind if attrs.act_kind is not None else '')).strip().lower(), softcap=float((attrs.softcap if attrs.softcap is not None else _nf(node, 0))), a_domain=a_dom, b_domain=_resolve_b_domain(attrs, in1, values, K, wc)), out_domain=_resolve_out_domain(attrs, out0, values, N, out_a), attrs=attrs), attrs)
            if wc is not None and prog.weight_codec is None: prog = replace(prog, weight_codec=wc)
            return ("gemm", replace(prog, metadata=prog.metadata + (("publish", True),)) if op.is_publish else prog)
    if isinstance(op, TransferOp):
        if op.is_fused_norm and not (int((attrs.world_size if attrs.world_size is not None else attrs.tp_size if attrs.tp_size is not None else 1) or 1) > 1 or getattr(node, "crossing_spec", None) is not None):
            xs = _vsh(in0, values)
            ep_ops = tuple(e for e in (attrs.epilogue_ops if attrs.epilogue_ops is not None else ()) if isinstance(e, EpilogueNode)) if isinstance(attrs.epilogue_ops, (tuple, list)) else ()
            return ("rms_norm", _preserve_node_annotations(lift_rms_norm_to_tile_ir(_nu(node, 1) or (math.prod(xs[:-1]) if len(xs) >= 2 else 1), _nu(node, 2) or (xs[-1] if xs else 1), eps=_nf(node, 0) or float((attrs.eps if attrs.eps is not None else 1e-06)), gemma_offset=bool((attrs.gemma_offset if attrs.gemma_offset is not None else False)), in_atom=_vatom(in0, values, dt), out_atom=out_a, epilogue_ops=ep_ops), attrs))
        return ("transfer", _lift_transfer_tile(node, attrs, values, op, dt, in0, out0))
    if isinstance(op, RowFoldOp) and op.is_norm:
        xs = _vsh(in0, values)
        rows = _nu(node, 0) or (math.prod(xs[:-1]) if len(xs) >= 2 else 1)
        dim = _nu(node, 1) or (xs[-1] if xs else 1)
        if op.is_welford:
            return ("welford", _preserve_node_annotations(lift_welford_to_tile_ir(1, rows, dim, eps=_nf(node, 0) or float((attrs.eps if attrs.eps is not None else 1e-05)), atom=_vatom(in0, values, dt)), attrs))
        ep_ops = tuple(e for e in (attrs.epilogue_ops if attrs.epilogue_ops is not None else ()) if isinstance(e, EpilogueNode)) if isinstance(attrs.epilogue_ops, (tuple, list)) else ()
        return ("rms_norm", _preserve_node_annotations(lift_rms_norm_to_tile_ir(rows, dim, eps=_nf(node, 0) or float((attrs.eps if attrs.eps is not None else 1e-06)), gemma_offset=bool((attrs.gemma_offset if attrs.gemma_offset is not None else False)), in_atom=_vatom(in0, values, dt), out_atom=out_a, epilogue_ops=ep_ops), attrs))
    if isinstance(op, Stream2COp) or (kind == MG_OP_AIR_KERNEL and str((attrs.attention_kind if attrs.attention_kind is not None else '')).lower() == "sdpa"):
        if isinstance(sc := attrs.streaming_softmax, StreamingSoftmaxContract):
            qd, kd, vd = _resolve_qkv_domains(attrs, in0, in1, in2, values, int(sc.D_k), int(sc.D_v), dt)
            return ("attention", _attach_attention_codecs(lift_streaming_softmax_to_tile_ir(replace(sc, q_domain=sc.q_domain or qd, k_domain=sc.k_domain or kd, v_domain=sc.v_domain or vd)), attrs, in1, in2, values))
        if kind == _a.MG_OP_PAGED_MIXED_ATTENTION or attrs.page_size is not None:
            qs = _vsh(in0, values)
            B, Hq, scv = max(1, int((attrs.batch if attrs.batch is not None else _nu(node, 0) or (qs[0] if len(qs) >= 4 else 1)))), max(1, int((attrs.num_q_heads if attrs.num_q_heads is not None else _nu(node, 1) or (qs[-3] if len(qs) >= 3 else 1)))), float((attrs.scale if attrs.scale is not None else _nf(node, 0)))
            kv_atom = attrs.kv_atom
            if not isinstance(kv_atom, TensorAtom):
                kv_atom = TensorAtom.BF16 if _resolve_kv_codec(attrs, in1, in2, values) is not None else _vatom(in1, values, dt)
            prog = lift_paged_attention_to_tile_ir(
                B, Hq, max(1, int((attrs.num_kv_heads if attrs.num_kv_heads is not None else _nu(node, 2) or Hq))),
                max(1, int((attrs.head_dim if attrs.head_dim is not None else _nu(node, 3) or (qs[-1] if qs else 128)))),
                max(1, int((attrs.max_seq_len if attrs.max_seq_len is not None else attrs.kv_len if attrs.kv_len is not None else _nu(node, 4) or 128))),
                d_v=attrs.D_v or attrs.d_v or (_vsh(out0, values) or (None,))[-1],
                page_size=max(1, int((attrs.page_size if attrs.page_size is not None else _nu(node, 5) or 16))),
                causal=bool((attrs.causal if attrs.causal is not None else attrs.is_causal if attrs.is_causal is not None else True)), softcap=float((attrs.softcap if attrs.softcap is not None else _nf(node, 1))),
                q_len=max(1, int((attrs.q_len if attrs.q_len is not None else qs[-2] if len(qs) >= 2 else 1))),
                window_size=max(0, int((attrs.window_size if attrs.window_size is not None else attrs.sliding_window if attrs.sliding_window is not None else _nu(node, 6) or 0) or 0)),
                save_lse=bool((attrs.save_lse if attrs.save_lse is not None else False)), scale=scv if scv > 0.0 else None,
                atom=attrs.atom if isinstance(attrs.atom, TensorAtom) else _vatom(in0, values, dt), kv_atom=kv_atom,
                offsets_buf=str((attrs.offsets_buf if attrs.offsets_buf is not None else 'kv_cu_seqlens') or "kv_cu_seqlens"),
                counts_buf=str((attrs.counts_buf if attrs.counts_buf is not None else 'kv_seq_lens') or "kv_seq_lens"),
                page_table_buf=str((attrs.page_table_buf if attrs.page_table_buf is not None else 'block_tables') or "block_tables"),
                index_gather=attrs.index_gather if isinstance(attrs.index_gather, IndexGatherSpec) else None)
            doms: list[MixedTensorDomain | None] = [dom if isinstance(dom, MixedTensorDomain) else (values[nm].mixed_domain if (nm and nm in values and isinstance(getattr(values[nm], "mixed_domain", None), MixedTensorDomain)) else None) for dom, nm in ((attrs.q_domain, in0), (attrs.k_domain, in1), (attrs.v_domain, in2))]
            if len(prog.inputs) >= 3 and any(d is not None for d in doms):
                new_in = tuple(replace(prog.inputs[i], domain=dm_i) if (dm_i := doms[i]) is not None else prog.inputs[i] for i in range(3)) + prog.inputs[3:]
                prog = replace(prog, inputs=new_in)
            return ("attention", _attach_attention_codecs(prog, attrs, in1, in2, values))
        if not (isinstance(op, Stream2COp) and op.has_index_gather) and kind != MG_OP_DRAFT_GATHER_GQA_FWD and not attrs.index_gather:
            qs, ks, vs = _vsh(in0, values), _vsh(in1, values), _vsh(in2, values)
            aw, slse = max(0, int((attrs.window_size if attrs.window_size is not None else attrs.sliding_window if attrs.sliding_window is not None else 0) or 0)), bool((attrs.save_lse if attrs.save_lse is not None else False))
            if kind == _a.MG_OP_INKLING2_DENSE_ATTN_FWD:
                T, Hq, D = _nu(node, 0) or (qs[0] if qs else 1), _nu(node, 1) or (qs[1] if len(qs) >= 2 else 1), _nu(node, 3) or (qs[-1] if qs else 64)
                tb, ql, kvl, dk, dv, sc_v, cau, cap, win = Hq, T, T, D, D, _nf(node, 0), True, 0.0, (_nu(node, 5) if _nu(node, 6) else aw)
            elif kind == _a.MG_OP_INKLING2_SPLIT_ATTN_FWD:
                P, S, Hq, D, u6 = _nu(node, 0) or (ks[0] if ks else 0), _nu(node, 1) or (qs[0] if qs else 1), _nu(node, 2) or (qs[1] if len(qs) >= 2 else 1), _nu(node, 4) or (qs[-1] if qs else 64), _nu(node, 6)
                tb, ql, kvl, dk, dv, sc_v, cau, cap, win = Hq, S, max(1, P + S), D, D, _nf(node, 0), True, 0.0, ((u6 & 0xFFFF) if (u6 >> 16) else aw)
            elif kind == MG_OP_AIR_KERNEL:
                Hq, B, dk = _nu(node, 0) or (qs[-3] if len(qs) >= 3 else 1), max(1, qs[0]) if len(qs) >= 4 else 1, _nu(node, 4) or (qs[-1] if qs else 64)
                tb, ql, kvl, dv, sc_v, cau, cap, win = B * Hq, _nu(node, 2) or (qs[-2] if len(qs) >= 2 else 1), _nu(node, 3) or (ks[-2] if len(ks) >= 2 else 1), (vs[-1] if vs else dk), float((attrs.scale if attrs.scale is not None else _nf(node, 0))), bool((attrs.is_causal if attrs.is_causal is not None else _nu(node, 5) != 0)), float((attrs.softcap if attrs.softcap is not None else _nf(node, 1))), aw
            else:
                B, Hq, D = _nu(node, 0) or (qs[0] if len(qs) >= 4 else 1), _nu(node, 1) or (qs[-3] if len(qs) >= 3 else 1), _nu(node, 3) or (qs[-1] if qs else 128)
                tb, ql, kvl, dk, dv, sc_v, cau, cap, win = B * Hq, int((attrs.q_len if attrs.q_len is not None else qs[-2] if len(qs) >= 2 else 1)), _nu(node, 4) or (ks[-2] if len(ks) >= 2 else 128), D, D, float((attrs.scale if attrs.scale is not None else _nf(node, 0))), bool((attrs.causal if attrs.causal is not None else True)), float((attrs.softcap if attrs.softcap is not None else _nf(node, 1))), aw
            qd, kd, vd = _resolve_qkv_domains(attrs, in0, in1, in2, values, dk, dv, dt)
            return ("attention", _attach_attention_codecs(lift_streaming_softmax_to_tile_ir(_mk_softmax(tb, ql, kvl, dk, dv, scale=sc_v, causal=cau, softcap=cap, win=win, save_lse=slse, q_domain=qd, k_domain=kd, v_domain=vd)), attrs, in1, in2, values))
    if isinstance(op, ScanOp):
        xs = _vsh(in0, values)
        if op.is_matrix_scan:
            Dk = max(1, int((attrs.d_k if attrs.d_k is not None else attrs.D_k if attrs.D_k is not None else _nu(node, 1) or 64)))
            return ("matrix_scan", _preserve_node_annotations(lift_matrix_scan_to_tile_ir(max(1, int((attrs.batch if attrs.batch is not None else attrs.B if attrs.B is not None else xs[0] if len(xs) >= 3 else 1))), max(1, int((attrs.seq_len if attrs.seq_len is not None else attrs.L if attrs.L is not None else _nu(node, 0) or 64))), Dk, max(1, int((attrs.d_v if attrs.d_v is not None else attrs.D_v if attrs.D_v is not None else Dk))), wy_rank=int(attrs.wy_rank) if attrs.wy_rank is not None else None, direction=str((attrs.scan_direction if attrs.scan_direction is not None else attrs.direction if attrs.direction is not None else op.direction)), atom=_vatom(in0, values, dt)), attrs))
        if op.is_single_step:
            return ("recurrent_carry", _preserve_node_annotations(lift_recurrent_carry_to_tile_ir(max(1, int((attrs.batch if attrs.batch is not None else attrs.B if attrs.B is not None else xs[0] if len(xs) >= 3 else 1))), max(1, int((attrs.m if attrs.m is not None else attrs.M if attrs.M is not None else _nu(node, 0) or (xs[-2] if len(xs) >= 2 else 1)))), max(1, int((attrs.d if attrs.d is not None else attrs.D if attrs.D is not None else attrs.d_state if attrs.d_state is not None else _nu(node, 1) or (xs[-1] if xs else 64)))), decay_aware=bool((attrs.decay_aware if attrs.decay_aware is not None else len(inps) >= 5 and inps[4] is not None)), one_minus_decay=bool((attrs.one_minus_decay if attrs.one_minus_decay is not None else bool(_nu(node, 2) & 4))), atom=_vatom(in0, values, dt), block_size=max(1, int((attrs.block_size if attrs.block_size is not None else 64)))), attrs))
        gm_def = "scalar" if op.gain_rank == 0 else "diag"
        gm = str((attrs.scan_gain_mode if attrs.scan_gain_mode is not None else attrs.gain_mode if attrs.gain_mode is not None else gm_def)).strip().lower()
        return ("affine_scan", _preserve_node_annotations(lift_affine_scan_to_tile_ir(max(1, int((attrs.batch if attrs.batch is not None else attrs.B if attrs.B is not None else xs[0] if len(xs) >= 3 else 1))), max(1, int((attrs.seq_len if attrs.seq_len is not None else attrs.L if attrs.L is not None else _nu(node, 0) or (xs[-2] if len(xs) >= 2 else 1)))), max(1, int((attrs.d_state if attrs.d_state is not None else attrs.D if attrs.D is not None else _nu(node, 1) or (xs[-1] if xs else 64)))), is_block_scalar_gain=bool((attrs.is_block_scalar_gain if attrs.is_block_scalar_gain is not None else gm not in ('diag', 'diagonal', 'vector', 'per_channel'))), direction=str((attrs.scan_direction if attrs.scan_direction is not None else attrs.direction if attrs.direction is not None else op.direction)), atom=_vatom(in0, values, dt)), attrs))
    if isinstance(op, FrameCastOp):
        xs = _vsh(in0, values)
        if op.is_rope:
            rows = int((attrs.rows if attrs.rows is not None else 0)) or (math.prod(xs[:-2]) if len(xs) >= 3 else (xs[0] if len(xs) == 2 else (_nu(node, 0) or 1)))
            hd = int((attrs.head_dim if attrs.head_dim is not None else 0)) or (xs[-1] if len(xs) >= 3 else (_nu(node, 2) or 64))
            nh = int((attrs.num_heads if attrs.num_heads is not None else attrs.num_q_heads if attrs.num_q_heads is not None else 0)) or (xs[-2] if len(xs) >= 3 else (max(1, xs[1] // max(1, hd)) if len(xs) == 2 else (_nu(node, 1) or 1)))
            return ("rope", _preserve_node_annotations(lift_rope_to_tile_ir(rows, nh, hd, inverse=bool((attrs.inverse if attrs.inverse is not None else attrs.rope_inverse if attrs.rope_inverse is not None else op.rope_inverse)), atom=_vatom(in0, values, dt)), attrs))
        return ("repr_convert", _preserve_node_annotations(lift_repr_convert_to_tile_ir(int((attrs.rows if attrs.rows is not None else _nu(node, 0) or (math.prod(xs[:-1]) if len(xs) >= 2 else 1))), int((attrs.cols if attrs.cols is not None else _nu(node, 1) or (xs[-1] if xs else 1))), src_basis=str((attrs.src_basis if attrs.src_basis is not None else op.src_basis)), dst_basis=str((attrs.dst_basis if attrs.dst_basis is not None else op.dst_basis)), src_codomain=_ingest_codomain((attrs.src_codomain if attrs.src_codomain is not None else op.src_codomain)), dst_codomain=_ingest_codomain((attrs.dst_codomain if attrs.dst_codomain is not None else op.dst_codomain)), src_gauge=str((attrs.src_gauge if attrs.src_gauge is not None else op.src_gauge)), dst_gauge=str((attrs.dst_gauge if attrs.dst_gauge is not None else op.dst_gauge))), attrs))
    if isinstance(op, PointwiseOp):
        xs = _vsh(in0, values)
        raw_ok = str((attrs.op_kind if attrs.op_kind is not None else '')).strip().lower()
        if raw_ok not in ("elementwise", "elementwise_nonlin") or kind == _a.MG_OP_ELEMENTWISE:
            sh = _vsh(out0, values) or xs; numel = _nu(node, 0) or (math.prod(sh) if sh else 1)
            pw_lbl = tile_op_label(op)
            pw_op = "add" if (op.broadcast_mod > 0 or bool(attrs.is_bias_add) or pw_lbl in ("bias_add", "elementwise", "elementwise_nonlin")) else pw_lbl
            rows, cols = (max(1, math.prod(sh[:-1])), max(1, sh[-1])) if len(sh) >= 2 else (1, max(1, numel))
            alpha = float((attrs.alpha if attrs.alpha is not None else attrs.const_val if attrs.const_val is not None else _nf(node, 0, 1.0)))
            eff_alpha = alpha if (alpha != 0.0 or pw_op in ("scale", "add_scale", "res_scale", "add_const", "rsub_const")) else 1.0
            return ("pointwise", _preserve_node_annotations(lift_pointwise_to_tile_ir(numel, pw_op, rows=rows, cols=cols, in_atom=_vatom(in0, values, dt), out_atom=out_a, alpha=eff_alpha, beta=_nf(node, 1, 0.0), expr=op.expr, broadcast_mod=cols if (op.broadcast_mod > 0 or bool(attrs.is_bias_add)) else 0, is_bwd=op.is_bwd, bwd_of=op.bwd_of), attrs))
    return (f"op_{kind}", None)

def _propagate_indirect_grid_attrs(na: NodeAnnotations, prog: TileMonoidProgram | None) -> NodeAnnotations:
    from .solver_dispatch import extract_indirect_grid_spec
    spec = extract_indirect_grid_spec(na, prog)
    if spec is None:
        return na
    return na.updated(indirect_grid_spec=spec, indirect_grid_edge=spec.indirect_edge,
                      ragged_offsets_edge=spec.ragged_offsets_edge, predicate_edge=spec.predicate_edge,
                      indirect_offset_bytes=spec.offset_bytes, indirect_max_grid=spec.max_grid)


def annotate_mesh_ir_with_tile_programs(ir_graph: Any) -> Any:
    """Concatenatively attach ``TileMonoidProgram`` annotations onto ``MeshIRGraph`` nodes."""
    raw_vals: Mapping[str, Any] = getattr(ir_graph, "values", {}) or {}
    for idx, nd in enumerate(getattr(ir_graph, "nodes", ()) or ()):
        attrs = nd.attrs
        inps, outs = tuple(x for x in (getattr(nd, "inputs", ()) or ()) if x is not None), tuple(x for x in (getattr(nd, "outputs", ()) or ()) if x is not None)
        if attrs.is_graph_output and not outs:
            continue
        fam, prog = lift_ir_node_to_tile_program(nd, raw_vals)
        nid = str(attrs.node_id or attrs.fx_node or attrs.name or f"n{idx}_{fam}")
        attrs = nd.attrs
        na = attrs.updated(tile_op_family=attrs.tile_op_family or fam)
        if prog is not None:
            na = na.updated(tile_program=prog, weight_codec=attrs.weight_codec or prog.weight_codec, kv_codec=attrs.kv_codec or prog.kv_codec)
            if fam in ("gemm", "gate_up_act") and len(prog.inputs) >= 2:
                na = na.updated(b_domain=attrs.b_domain or prog.inputs[1].domain)
                for wi in (1, 2) if (fam == "gate_up_act" and len(prog.inputs) >= 3) else (1,):
                    if len(inps) > wi and (wv := raw_vals.get(inps[wi])) is not None:
                        if getattr(wv, "mixed_domain", None) is None: wv.mixed_domain = prog.inputs[wi].domain
                        if wi == 1 and prog.weight_codec is not None and not _is_non_trivial_codec_expr(getattr(wv, "codec_expr", None)) and isinstance(prog.weight_codec, CodecExpr):
                            _sync_weight_value_codec(wv, prog.weight_codec)
            if fam == "transfer":
                tm = dict(prog.metadata)
                na = na.updated(collective_kind=prog.op.collective_kind, wire_codec=tm.get("wire_codec", na.wire_codec),
                                wire_codec_expr=tm.get("wire_codec_expr", na.wire_codec_expr), world_size=tm.get("world_size", na.world_size),
                                is_linear_homomorphic=tm.get("is_linear_homomorphic", na.is_linear_homomorphic))
            if hasattr(nd, "op"):
                nd.op = prog.op
        else:
            tagged = tuple(k for k, v in attrs.present_fields() if k in _CODEC_SOLVER_TAG_KEYS and (not isinstance(v, bool) or v) and (not isinstance(v, str) or bool(v.strip())))
            if tagged:
                raise ValueError(f"Fail-closed: IRNode {nid!r} (kind={getattr(nd, 'kind', -1)}, op_family={fam!r}) carries codec/wire/solver annotations {tagged} but could not be lifted to a TileMonoidProgram")
        nd.attrs = _propagate_indirect_grid_attrs(na, prog)
    return ir_graph

__all__ = [
    "DRAFT_GATHER_GQA_BWD_CTX_TARGETS", "DRAFT_GATHER_GQA_BWD_TARGETS", "DRAFT_GATHER_GQA_FWD_TARGETS",
    "FUNCTIONAL_ADDMM_TARGETS", "FUNCTIONAL_ADD_TARGETS", "FUNCTIONAL_BMM_TARGETS", "FUNCTIONAL_LINEAR_TARGETS",
    "FUNCTIONAL_MM_TARGETS", "FUNCTIONAL_MUL_TARGETS", "FUNCTIONAL_RMS_NORM_TARGETS", "FUNCTIONAL_SUB_TARGETS",
    "FXProgram", "capture_fx_program", "FX_OP_OPAQUE_USE", "LM_HEAD_TOPK_CE_BWD_TARGETS", "MG_OP_AIR_KERNEL", "MG_OP_DRAFT_GATHER_GQA_BWD",
    "MG_OP_DRAFT_GATHER_GQA_BWD_CTX", "MG_OP_DRAFT_GATHER_GQA_FWD", "MG_OP_LM_HEAD_TOPK_CE_BWD",
    "MG_OP_OPT_ADAMW", "MG_OP_OPT_MUON_NS", "OPT_ADAMW_TARGETS", "OPT_MUON_NS_TARGETS",
    "annotate_mesh_ir_with_tile_programs", "collect_fx_node_inputs", "decompose_multi_einsum", "desugar_binary_einsum",
    "desugar_unary_einsum_permute", "extract_2d_transpose_source", "extract_const_float",
    "is_einsum_op", "is_exact_target", "is_linear_op", "is_op", "leading_m_from_dims", "lift_fx_to_mesh_ir",
    "lift_ir_node_to_tile_program", "linear_args", "linear_bias",
    "lower_fx_to_mesh_ir", "match_attention_pattern", "match_gated_ffn_pattern", "node_meta_info",
    "node_meta_info_sym", "normalize_einsum_equation", "parse_draft_mask_mode", "resolve_rms_norm_weight",
    "shape_nbytes", "shapes_structurally_equal", "target_name", "torch_nbytes", "torch_to_mg_dtype", "unwrap_cast",
]
