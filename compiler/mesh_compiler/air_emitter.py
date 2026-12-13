# SPDX-License-Identifier: Apache-2.0
"""Direct Apple AIR 2.8.0 LLVM/AIR64 Bitcode Writer & NAX Cooperative-Tensor Leaf."""

from __future__ import annotations

from .physical_types import StreamBinding, KernelEffects

from .operation_types import ActivationKind, ScalarBinaryOp, ScalarCmpOp, ScalarUnaryOp

from .codec_types import BufferDtype, ExecCodomain, ScaleEncoding, StreamRole

from .codec_algebra import CodecExpr, ATOM_WIRE_BF16

from dataclasses import dataclass, replace
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .abi_schema import RAD_SIGN_MASK64 as _RAD_SIGN64_BASE
from .tile_monoid_ir import layout_strides_2d as _extract_air_layout_2d
from .hardware_model import AirCapability, AirToolchain, find_air_toolchain
from .artifact_cache import ArtifactCache, ArtifactKey, sha256_hex

if TYPE_CHECKING:
    from .codec_algebra import OzakiLayout, RadixSpec

_BK_FULL = 2147483647
_AIR_CACHE = ArtifactCache(namespace="air")
_DESC_TY = '%"struct.mpp::tensor_ops::matmul2d_descriptor"'

_NAX_OP_RUN: Dict[Tuple[str, str], str] = {
    ("f16", "f16"): "@__tensorops_impl_matmul2d_op_run_cooperative_dv_f16_dv_f16_f32_v2",
    ("bf16", "bf16"): "@__tensorops_impl_matmul2d_op_run_cooperative_dv_b16_dv_b16_f32_v2",
    ("i8", "i8"): "@__tensorops_impl_matmul2d_op_run_cooperative_dv_i8_dv_i8_i32_v2",
    ("i8", "i4"): "@__tensorops_impl_matmul2d_op_run_cooperative_dv_i8_dv_i4_i32_v2",
}
_NAX_TG_DV_RUN: Dict[Tuple[str, str], str] = {
    ("bf16", "bf16"): "@__tensorops_impl_matmul2d_op_run_cooperative_tg_b16_dv_b16_f32_v2",
    ("i8", "i8"): "@__tensorops_impl_matmul2d_op_run_cooperative_tg_i8_dv_i8_i32_v2",
    ("i8", "i4"): "@__tensorops_impl_matmul2d_op_run_cooperative_tg_i8_dv_i4_i32_v2",
}
_NAX_TG_RUN_BF16 = "@__tensorops_impl_matmul2d_op_run_cooperative_dv_b16_tg_b16_f32_v2"
_NAX_TG_RUN_I8 = "@__tensorops_impl_matmul2d_op_run_cooperative_dv_i8_tg_i8_i32_v2"
_NAX_TGTG_RUN_BF16 = "@__tensorops_impl_matmul2d_op_run_cooperative_tg_b16_tg_b16_f32_v2"
_NAX_TGTG_RUN_I8 = "@__tensorops_impl_matmul2d_op_run_cooperative_tg_i8_tg_i8_i32_v2"


def _f32_llvm_hex(val: float) -> str:
    f32 = struct.unpack("<f", struct.pack("<f", float(val)))[0]
    bits = struct.unpack(">Q", struct.pack(">d", float(f32)))[0]
    return f"0x{bits:016X}"


def _log2_exact(n: int) -> int:
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"Expected power of two, got {n}")
    return n.bit_length() - 1


def _effective_rad_walsh_mask(walsh_row: int) -> int:
    """Fold Rademacher-64 base sign mask with canonical bent-twisted antithetic row into one i64 constant."""
    from .abi_schema import walsh_row_mask64
    return (_RAD_SIGN64_BASE ^ walsh_row_mask64(walsh_row)) & ((1 << 64) - 1)


_TY_META: Dict[str, Tuple[int, str]] = {
    "bfloat": (2, "bfloat"), "half": (2, "half"), "float": (4, "float"),
    "i32": (4, "int"), "i64": (8, "ulong"), "i8": (1, "char"), "u8": (1, "uchar"), "i16": (2, "short"),
}
_SYS_META: Dict[str, Tuple[str, str, str]] = {
    "lane": ("i32", "air.thread_index_in_simdgroup", "uint"),
    "sg": ("i32", "air.simdgroup_index_in_threadgroup", "uint"),
    "tid": ("i32", "air.thread_index_in_threadgroup", "uint"),
    "group_u1": ("i32", "air.threadgroup_position_in_grid", "uint"),
    "group_u2": ("<2 x i32>", "air.threadgroup_position_in_grid", "uint2"),
    "group_u3": ("<3 x i32>", "air.threadgroup_position_in_grid", "uint3"),
    "gid_u1": ("i32", "air.thread_position_in_grid", "uint"),
    "gid_u2": ("<2 x i32>", "air.thread_position_in_grid", "uint2"),
}


def _format_air_sig(
    args_schema: Sequence[Tuple[str, str, str]],
    *,
    buf_contracts: Optional[Mapping[str, Tuple[int, int, bool]]] = None,
    proven_noalias: bool = False,
) -> str:
    """Format an LLVM/AIR64 function parameter list directly from a canonical ``dyn_args`` schema."""
    bc_map = buf_contracts or {}
    na_pfx = "noalias " if proven_noalias else ""
    na_attr = ' "air-buffer-no-alias"' if proven_noalias else ""
    parts: List[str] = []
    for ak, aty, anm in args_schema:
        if ak in ("buf_r", "buf_w", "buf_rw"):
            ir_ty = "i8" if aty == "u8" else aty
            if anm in ("pub_ring", "pub_done", "pub_cfg"):
                q = "noundef readonly" if ak == "buf_r" else "noundef"
            else:
                acc = " readonly" if ak == "buf_r" else (" writeonly" if ak == "buf_w" else "")
                extra = ""
                if anm in bc_map:
                    sz_b, al_b, _imm = bc_map[anm]
                    if sz_b > 0:
                        extra += f" nonnull dereferenceable({int(sz_b)})"
                    if al_b > 1:
                        extra += f" align {int(al_b)}"
                q = f"{na_pfx}nocapture noundef{acc}{extra}{na_attr}"
            parts.append(f"{ir_ty} addrspace(1)* {q} %{anm}")
        elif ak == "const_buf":
            ir_ty = "i8" if aty == "u8" else aty
            extra = ""
            if anm in bc_map:
                sz_b, al_b, _imm = bc_map[anm]
                if sz_b > 0:
                    extra += f" nonnull dereferenceable({int(sz_b)})"
                if al_b > 1:
                    extra += f" align {int(al_b)}"
            parts.append(f"{ir_ty} addrspace(2)* {na_pfx}nocapture noundef readonly{extra}{na_attr} %{anm}")
        elif ak == "const_f32":
            parts.append(f"float addrspace(2)* {na_pfx}nocapture noundef readonly align 4 dereferenceable(4){na_attr} %{anm}")
        else:
            parts.append(f"{_SYS_META[ak][0]} noundef %{anm}")
    return ", ".join(parts)


@dataclass(frozen=True)
class AirKernelSpec:
    name: str
    kind: str
    max_wg_size: int
    dyn_args: Tuple[Tuple[str, str, str], ...] = ()
    air_ir: str = ""
    strict_ieee: bool = False
    is_persistent: bool = False
    buf_contracts: Tuple[Tuple[str, int, int, bool], ...] = ()
    workgroup_barrier: bool = False
    cooperative_store: bool = False
    embedded_traversal: bool = False
    packed_weight_streams: tuple[str, ...] = ()
    stream_bindings: tuple[StreamBinding | None, ...] = ()
    high_stratum: bool = False

    @property
    def effects(self) -> KernelEffects:
        return KernelEffects(self.workgroup_barrier, self.cooperative_store, self.strict_ieee)


# ---------------------------------------------------------------------------
# 1. Shared AIR64 SSA Fragment Builders (used by tile_air_lowering & NAX kernels)
# ---------------------------------------------------------------------------


def _emit_fwht64_ssa(a_in: str, b_in: str, lane_var: str, pfx: str, apply_sign: bool = True) -> Tuple[str, str, str]:
    lines: List[str] = []
    if apply_sign:
        lines += [f"  %{pfx}_as = fmul fast float {a_in}, %rs0", f"  %{pfx}_bs = fmul fast float {b_in}, %rs1"]
        a0, b0 = f"%{pfx}_as", f"%{pfx}_bs"
    else:
        a0, b0 = a_in, b_in
    lines += [f"  %{pfx}_s0a = fadd fast float {a0}, {b0}", f"  %{pfx}_s0b = fsub fast float {a0}, {b0}"]
    ca, cb = f"%{pfx}_s0a", f"%{pfx}_s0b"
    for st, mask in enumerate((1, 2, 4, 8, 16), start=1):
        lines.append(
            f"  %{pfx}_oa{st} = call fast float @air.simd_shuffle_xor.f32(float {ca}, i16 {mask}) #15\n"
            f"  %{pfx}_ob{st} = call fast float @air.simd_shuffle_xor.f32(float {cb}, i16 {mask}) #15\n"
            f"  %{pfx}_bm{st} = and i32 {lane_var}, {mask}\n  %{pfx}_ng{st} = icmp ne i32 %{pfx}_bm{st}, 0\n"
            f"  %{pfx}_pa{st} = fadd fast float {ca}, %{pfx}_oa{st}\n  %{pfx}_ma{st} = fsub fast float %{pfx}_oa{st}, {ca}\n"
            f"  %{pfx}_na{st} = select i1 %{pfx}_ng{st}, float %{pfx}_ma{st}, float %{pfx}_pa{st}\n"
            f"  %{pfx}_pb{st} = fadd fast float {cb}, %{pfx}_ob{st}\n  %{pfx}_mb{st} = fsub fast float %{pfx}_ob{st}, {cb}\n"
            f"  %{pfx}_nb{st} = select i1 %{pfx}_ng{st}, float %{pfx}_mb{st}, float %{pfx}_pb{st}"
        )
        ca, cb = f"%{pfx}_na{st}", f"%{pfx}_nb{st}"
    lines += [f"  %{pfx}_za = fmul fast float {ca}, 1.250000e-01", f"  %{pfx}_zb = fmul fast float {cb}, 1.250000e-01"]
    return "\n".join(lines), f"%{pfx}_za", f"%{pfx}_zb"


def _emit_rad_sign_hoist(eff_mask: int) -> str:
    return (
        f"  %j0_64 = zext i32 %lane2 to i64\n  %j1_64 = or i64 %j0_64, 1\n"
        f"  %rb0 = lshr i64 {eff_mask}, %j0_64\n  %rp0 = and i64 %rb0, 1\n  %rc0 = icmp ne i64 %rp0, 0\n"
        f"  %rs0 = select i1 %rc0, float 1.000000e+00, float -1.000000e+00\n"
        f"  %rb1 = lshr i64 {eff_mask}, %j1_64\n  %rp1 = and i64 %rb1, 1\n  %rc1 = icmp ne i64 %rp1, 0\n"
        f"  %rs1 = select i1 %rc1, float 1.000000e+00, float -1.000000e+00"
    )


def _emit_batch_decode(
    flat_b_var: str, batch_dims: Tuple[int, ...],
    stride_tuples: Sequence[Tuple[str, Tuple[int, ...]]], pfx: str = "bd",
) -> Tuple[str, Dict[str, str]]:
    if not batch_dims or math.prod(batch_dims) <= 1:
        return "", {name: "0" for name, _ in stride_tuples}
    lines: List[str] = []
    rem, coords = flat_b_var, []
    for i in range(len(batch_dims) - 1, -1, -1):
        d = int(batch_dims[i])
        if d <= 1:
            coords.append("0")
        elif i == 0:
            coords.append(rem)
        else:
            cv, nxt = f"%{pfx}_c{i}", f"%{pfx}_r{i}"
            lines += [f"  {cv} = urem i32 {rem}, {d}", f"  {nxt} = udiv i32 {rem}, {d}"]
            coords.append(cv)
            rem = nxt
    coords.reverse()
    out: Dict[str, str] = {}
    for name, strides in stride_tuples:
        acc: Optional[str] = None
        for i, (cv, st) in enumerate(zip(coords, strides)):
            if st == 0 or cv == "0":
                continue
            c64, prod = f"%{pfx}_{name}_c64_{i}", f"%{pfx}_{name}_p_{i}"
            lines += [f"  {c64} = zext i32 {cv} to i64", f"  {prod} = mul nuw i64 {c64}, {st}"]
            if acc is None:
                acc = prod
            else:
                na = f"%{pfx}_{name}_a_{i}"
                lines.append(f"  {na} = add nuw i64 {acc}, {prod}")
                acc = na
        out[name] = acc if acc is not None else "0"
    return "\n".join(lines), out


def _emit_copysign_f32(dst: str, magnitude: str, sign: str) -> str:
    return f"""  {dst}_x = bitcast float {magnitude} to i32
  {dst}_y = bitcast float {sign} to i32
  {dst}_mag = and i32 {dst}_x, 2147483647
  {dst}_sgn = and i32 {dst}_y, -2147483648
  {dst}_bits = or i32 {dst}_mag, {dst}_sgn
  {dst} = bitcast i32 {dst}_bits to float"""


def emit_scalar_expr_air_ssa(
    expr: Any, val_var: Any, pfx: str = "se", *, strict_ieee: bool = False,
) -> Tuple[str, str]:
    """Lower any ``ScalarExpr`` directly to FP32 AIR SSA instructions."""
    from .algebra import ScalarBinary, ScalarConst, ScalarSelect, ScalarUnary, ScalarVar

    env: Optional[Dict[str, str]] = dict(val_var) if isinstance(val_var, dict) else None
    lines: List[str] = []
    ctr = [0]
    fmf = "" if strict_ieee else "fast "

    def _tmp(tag: str) -> str:
        ctr[0] += 1
        return f"%{pfx}_{tag}_{ctr[0]}"

    def _emit(e: Any) -> str:
        if isinstance(e, ScalarConst):
            return _f32_llvm_hex(float(e.value))
        if isinstance(e, ScalarVar):
            return env[e.name] if env is not None else str(val_var)
        if isinstance(e, ScalarUnary):
            from .algebra import SCALAR_EXP2_CLAMP, SCALAR_EXP_CLAMP, SCALAR_POS_EPS
            v, op = _emit(e.x), e.op
            if op == ScalarUnaryOp.EXP:
                lo, hi, o = _tmp("el"), _tmp("eh"), _tmp("exp")
                lines.extend([
                    f"  {lo} = call {fmf}float @air.fast_fmax.f32(float {v}, float {_f32_llvm_hex(-SCALAR_EXP_CLAMP)}) #11",
                    f"  {hi} = call {fmf}float @air.fast_fmin.f32(float {lo}, float {_f32_llvm_hex(SCALAR_EXP_CLAMP)}) #11",
                    f"  {o} = call {fmf}float @air.fast_exp.f32(float {hi}) #11",
                ])
                return o
            if op == ScalarUnaryOp.EXP2:
                lo, hi, o = _tmp("e2l"), _tmp("e2h"), _tmp("e2")
                lines.extend([
                    f"  {lo} = call {fmf}float @air.fast_fmax.f32(float {v}, float {_f32_llvm_hex(-SCALAR_EXP2_CLAMP)}) #11",
                    f"  {hi} = call {fmf}float @air.fast_fmin.f32(float {lo}, float {_f32_llvm_hex(SCALAR_EXP2_CLAMP)}) #11",
                    f"  {o} = call {fmf}float @air.fast_exp2.f32(float {hi}) #11",
                ])
                return o
            if op == ScalarUnaryOp.LOG:
                m, o = _tmp("lm"), _tmp("log")
                lines.extend([f"  {m} = call {fmf}float @air.fast_fmax.f32(float {v}, float {_f32_llvm_hex(SCALAR_POS_EPS)}) #11", f"  {o} = call {fmf}float @air.fast_log.f32(float {m}) #11"])
                return o
            if op == ScalarUnaryOp.LOG2:
                m, lg, o = _tmp("l2m"), _tmp("l2l"), _tmp("l2")
                lines.extend([
                    f"  {m} = call {fmf}float @air.fast_fmax.f32(float {v}, float {_f32_llvm_hex(SCALAR_POS_EPS)}) #11",
                    f"  {lg} = call {fmf}float @air.fast_log.f32(float {m}) #11",
                    f"  {o} = fmul {fmf}float {lg}, {_f32_llvm_hex(1.4426950408889634)}",
                ])
                return o
            if op == ScalarUnaryOp.RSQRT:
                m, o = _tmp("rsm"), _tmp("rsq")
                lines.extend([f"  {m} = call {fmf}float @air.fast_fmax.f32(float {v}, float {_f32_llvm_hex(SCALAR_POS_EPS)}) #11", f"  {o} = call {fmf}float @air.fast_rsqrt.f32(float {m}) #11"])
                return o
            if op == ScalarUnaryOp.SQRT:
                cl, o = _tmp("sqm"), _tmp("sq")
                lines.extend([
                    f"  {cl} = call {fmf}float @air.fast_fmax.f32(float {v}, float 0.000000e+00) #11",
                    f"  {o} = call {fmf}float @air.fast_sqrt.f32(float {cl}) #11",
                ])
                return o
            if op == ScalarUnaryOp.ABS:
                o = _tmp("abs"); lines.append(f"  {o} = call {fmf}float @air.fast_fabs.f32(float {v}) #11"); return o
            if op == ScalarUnaryOp.NEG:
                o = _tmp("neg"); lines.append(f"  {o} = fneg {fmf}float {v}"); return o
            if op == ScalarUnaryOp.TANH:
                # Apple Silicon @air.fast_tanh.f32 overflows to NaN for |v| >= ~44;
                # tanh(±20) == ±1.0 to full host scalar precision.
                tl, th, o = _tmp("thl"), _tmp("thh"), _tmp("th")
                lines.extend([
                    f"  {tl} = call {fmf}float @air.fast_fmax.f32(float {v}, float {_f32_llvm_hex(-20.0)}) #11",
                    f"  {th} = call {fmf}float @air.fast_fmin.f32(float {tl}, float {_f32_llvm_hex(20.0)}) #11",
                    f"  {o} = call {fmf}float @air.fast_tanh.f32(float {th}) #11",
                ])
                return o
            if op == ScalarUnaryOp.RELU:
                o = _tmp("rl"); lines.append(f"  {o} = call {fmf}float @air.fast_fmax.f32(float {v}, float 0.000000e+00) #11"); return o
            if op == ScalarUnaryOp.SIGMOID:
                cl0, cl1, nv, ev, dv, o = _tmp("scl"), _tmp("sch"), _tmp("sn"), _tmp("se"), _tmp("sd"), _tmp("sg")
                lines.extend([
                    f"  {cl0} = call {fmf}float @air.fast_fmax.f32(float {v}, float {_f32_llvm_hex(-SCALAR_EXP_CLAMP)}) #11",
                    f"  {cl1} = call {fmf}float @air.fast_fmin.f32(float {cl0}, float {_f32_llvm_hex(SCALAR_EXP_CLAMP)}) #11",
                    f"  {nv} = fneg {fmf}float {cl1}",
                    f"  {ev} = call {fmf}float @air.fast_exp.f32(float {nv}) #11",
                    f"  {dv} = fadd {fmf}float 1.000000e+00, {ev}",
                    f"  {o} = fdiv {fmf}float 1.000000e+00, {dv}",
                ])
                return o
            if op == ScalarUnaryOp.SILU:
                cl0, cl1, nv, ev, dv, o = _tmp("sll"), _tmp("slh"), _tmp("sln"), _tmp("sle"), _tmp("sld"), _tmp("sl")
                lines.extend([
                    f"  {cl0} = call {fmf}float @air.fast_fmax.f32(float {v}, float {_f32_llvm_hex(-SCALAR_EXP_CLAMP)}) #11",
                    f"  {cl1} = call {fmf}float @air.fast_fmin.f32(float {cl0}, float {_f32_llvm_hex(SCALAR_EXP_CLAMP)}) #11",
                    f"  {nv} = fneg {fmf}float {cl1}",
                    f"  {ev} = call {fmf}float @air.fast_exp.f32(float {nv}) #11",
                    f"  {dv} = fadd {fmf}float 1.000000e+00, {ev}",
                    f"  {o} = fdiv {fmf}float {v}, {dv}",
                ])
                return o
            if op == ScalarUnaryOp.GELU:
                x2, x3, cx3, gs0, gin, gcl0, gcl1, gth, gp1, ghx, o = (_tmp(k) for k in ("g2", "g3", "gc", "ga", "gi", "gl0", "gl1", "gt", "gp", "gh", "gl"))
                lines.extend([
                    f"  {x2} = fmul {fmf}float {v}, {v}", f"  {x3} = fmul {fmf}float {x2}, {v}",
                    f"  {cx3} = fmul {fmf}float {x3}, {_f32_llvm_hex(0.044715)}", f"  {gs0} = fadd {fmf}float {v}, {cx3}",
                    f"  {gin} = fmul {fmf}float {gs0}, {_f32_llvm_hex(0.7978845608028654)}",
                    f"  {gcl0} = call {fmf}float @air.fast_fmax.f32(float {gin}, float {_f32_llvm_hex(-20.0)}) #11",
                    f"  {gcl1} = call {fmf}float @air.fast_fmin.f32(float {gcl0}, float {_f32_llvm_hex(20.0)}) #11",
                    f"  {gth} = call {fmf}float @air.fast_tanh.f32(float {gcl1}) #11",
                    f"  {gp1} = fadd {fmf}float {gth}, 1.000000e+00", f"  {ghx} = fmul {fmf}float {v}, 5.000000e-01",
                    f"  {o} = fmul {fmf}float {ghx}, {gp1}",
                ])
                return o
            if op == ScalarUnaryOp.RECIP:
                av, nz, sv, qv, o = _tmp("rav"), _tmp("rnz"), _tmp("rsv"), _tmp("rqv"), _tmp("rcp")
                lines.extend([
                    f"  {av} = call {fmf}float @air.fast_fabs.f32(float {v}) #11",
                    f"  {nz} = fcmp oge float {av}, {_f32_llvm_hex(SCALAR_POS_EPS)}",
                    f"  {sv} = select i1 {nz}, float {v}, float 1.000000e+00",
                    f"  {qv} = fdiv {fmf}float 1.000000e+00, {sv}",
                    f"  {o} = select i1 {nz}, float {qv}, float 0.000000e+00",
                ])
                return o
            raise ValueError(f"Unsupported AIR ScalarUnary op={op!r}")
        if isinstance(e, ScalarBinary):
            from .algebra import SCALAR_EXP_CLAMP, SCALAR_POS_EPS
            a, b, bop = _emit(e.a), _emit(e.b), e.op
            if bop in (ScalarBinaryOp.ADD, ScalarBinaryOp.SUB, ScalarBinaryOp.MUL):
                o = _tmp(bop); lines.append(f"  {o} = f{bop} {fmf}float {a}, {b}"); return o
            if bop == ScalarBinaryOp.DIV:
                ab, nz, sb, qv, o = _tmp("dab"), _tmp("dnz"), _tmp("dsb"), _tmp("dqv"), _tmp("div")
                lines.extend([
                    f"  {ab} = call {fmf}float @air.fast_fabs.f32(float {b}) #11",
                    f"  {nz} = fcmp oge float {ab}, {_f32_llvm_hex(SCALAR_POS_EPS)}",
                    f"  {sb} = select i1 {nz}, float {b}, float 1.000000e+00",
                    f"  {qv} = fdiv {fmf}float {a}, {sb}",
                    f"  {o} = select i1 {nz}, float {qv}, float 0.000000e+00",
                ])
                return o
            if bop == ScalarBinaryOp.MAX:
                o = _tmp("max"); lines.append(f"  {o} = call {fmf}float @air.fast_fmax.f32(float {a}, float {b}) #11"); return o
            if bop == ScalarBinaryOp.MIN:
                c, o = _tmp("mnc"), _tmp("min")
                lines.extend([f"  {c} = fcmp olt float {a}, {b}", f"  {o} = select i1 {c}, float {a}, float {b}"])
                return o
            if bop == ScalarBinaryOp.COPYSIGN:
                o = _tmp("copysign")
                lines.append(_emit_copysign_f32(o, a, b))
                return o
            if bop == ScalarBinaryOp.POW:
                m, lg, ex, el, eh, pw, pos, p1, bz, o = (_tmp(k) for k in ("pwm", "pwl", "pwe", "pwc0", "pwc1", "pwx", "pwp", "pw1", "pwbz", "pow"))
                eps_h = _f32_llvm_hex(SCALAR_POS_EPS)
                lines.extend([
                    f"  {m} = call {fmf}float @air.fast_fmax.f32(float {a}, float {eps_h}) #11",
                    f"  {lg} = call {fmf}float @air.fast_log.f32(float {m}) #11",
                    f"  {ex} = fmul {fmf}float {b}, {lg}",
                    f"  {el} = call {fmf}float @air.fast_fmax.f32(float {ex}, float {_f32_llvm_hex(-SCALAR_EXP_CLAMP)}) #11",
                    f"  {eh} = call {fmf}float @air.fast_fmin.f32(float {el}, float {_f32_llvm_hex(SCALAR_EXP_CLAMP)}) #11",
                    f"  {pw} = call {fmf}float @air.fast_exp.f32(float {eh}) #11",
                    f"  {pos} = fcmp ogt float {a}, {eps_h}",
                    f"  {p1} = select i1 {pos}, float {pw}, float 0.000000e+00",
                    f"  {bz} = fcmp oeq float {b}, 0.000000e+00",
                    f"  {o} = select i1 {bz}, float 1.000000e+00, float {p1}",
                ])
                return o
            raise ValueError(f"Unsupported AIR ScalarBinary op={bop!r}")
        if isinstance(e, ScalarSelect):
            l, r, tv, fv = _emit(e.lhs), _emit(e.rhs), _emit(e.t_val), _emit(e.f_val)
            pred = {ScalarCmpOp.GT: "ogt", ScalarCmpOp.GE: "oge", ScalarCmpOp.LT: "olt", ScalarCmpOp.LE: "ole", ScalarCmpOp.EQ: "oeq", ScalarCmpOp.NE: "one"}[e.cmp_op]
            c, o = _tmp("sc"), _tmp("sel")
            lines.extend([f"  {c} = fcmp {pred} float {l}, {r}", f"  {o} = select i1 {c}, float {tv}, float {fv}"])
            return o
        raise TypeError(f"Unsupported AIR ScalarExpr: {type(e)!r}")

    out_v = _emit(expr)
    return "\n".join(lines), out_v


def _emit_scalar_epilogue_f32(val_var: str, ep: Any, pfx: str = "ep") -> Tuple[str, str]:
    """Emit composable FP32 epilogue DAG (general ``ScalarExpr`` or scale -> softcap -> act) in SSA IR."""
    ep_expr = getattr(ep, "expr", None)
    if ep_expr is not None:
        return emit_scalar_expr_air_ssa(ep_expr, val_var, pfx=f"{pfx}_se")
    lines: List[str] = []
    cur, epx = val_var, f"{pfx}_ep"
    if getattr(ep, "scale", 1.0) != 1.0:
        nxt = f"%{epx}_sc"
        lines.append(f"  {nxt} = fmul fast float {cur}, {_f32_llvm_hex(ep.scale)}")
        cur = nxt
    sc = float(getattr(ep, "softcap", 0.0))
    if sc != 0.0:
        lines += [
            f"  %{epx}_capd = fdiv fast float {cur}, {_f32_llvm_hex(sc)}",
            f"  %{epx}_capt = call fast float @air.fast_tanh.f32(float %{epx}_capd) #11",
            f"  %{epx}_cap = fmul fast float %{epx}_capt, {_f32_llvm_hex(sc)}",
        ]
        cur = f"%{epx}_cap"
    act = ActivationKind(getattr(ep, "act", "") or "")
    if act == ActivationKind.SILU:
        lines += [
            f"  %{epx}_nx = fneg fast float {cur}",
            f"  %{epx}_ex = call fast float @air.fast_exp.f32(float %{epx}_nx) #11",
            f"  %{epx}_dn = fadd fast float %{epx}_ex, 1.000000e+00",
            f"  %{epx}_silu = fdiv fast float {cur}, %{epx}_dn",
        ]
        cur = f"%{epx}_silu"
    elif act == ActivationKind.GELU:
        lines += [
            f"  %{epx}_x2 = fmul fast float {cur}, {cur}",
            f"  %{epx}_x3 = fmul fast float %{epx}_x2, {cur}",
            f"  %{epx}_cx3 = fmul fast float %{epx}_x3, {_f32_llvm_hex(0.044715)}",
            f"  %{epx}_gs0 = fadd fast float {cur}, %{epx}_cx3",
            f"  %{epx}_gin = fmul fast float %{epx}_gs0, {_f32_llvm_hex(0.7978845608028654)}",
            f"  %{epx}_gth = call fast float @air.fast_tanh.f32(float %{epx}_gin) #11",
            f"  %{epx}_gp1 = fadd fast float %{epx}_gth, 1.000000e+00",
            f"  %{epx}_ghx = fmul fast float {cur}, 5.000000e-01",
            f"  %{epx}_gelu = fmul fast float %{epx}_ghx, %{epx}_gp1",
        ]
        cur = f"%{epx}_gelu"
    elif act == ActivationKind.RELU:
        lines.append(f"  %{epx}_relu = call fast float @air.fast_fmax.f32(float {cur}, float 0.000000e+00) #11")
        cur = f"%{epx}_relu"
    elif act == ActivationKind.TANH:
        lines.append(f"  %{epx}_tanh = call fast float @air.fast_tanh.f32(float {cur}) #11")
        cur = f"%{epx}_tanh"
    return "\n".join(lines), cur


def _epilogue_is_active(ep: Any) -> bool:
    return ep is not None and (
        getattr(ep, "expr", None) is not None
        or float(getattr(ep, "scale", 1.0)) != 1.0
        or float(getattr(ep, "softcap", 0.0)) != 0.0
        or bool(getattr(ep, "act", ""))
    )


def _emit_nax_epilogue_f32(val_var: str, has_softcap: bool, epilogue_spec: Any, pfx: str, dst_var: str) -> str:
    lines: List[str] = []
    cur = val_var
    if has_softcap:
        lines += [
            f"  %{pfx}_scd = fdiv fast float {cur}, %sc_val",
            f"  %{pfx}_sct = call fast float @air.fast_tanh.f32(float %{pfx}_scd) #11",
            f"  %{pfx}_scf = fmul fast float %{pfx}_sct, %sc_val",
        ]
        cur = f"%{pfx}_scf"
    if _epilogue_is_active(epilogue_spec):
        e_ir, cur = _emit_scalar_epilogue_f32(cur, epilogue_spec, pfx=pfx)
        if e_ir:
            lines.append(e_ir)
    lines.append(f"  {dst_var} = fadd fast float {cur}, 0.000000e+00")
    return "\n".join(lines) + "\n"


def _emit_air_pub_epilogue_ir(row_tg_var: str, pfx: str = "pub", *, sync_contract: Any = None, indirect_exp_var: str | None = None, qgrp_var: str | None = None) -> str:
    """Quotient/strip-aware AIR64 one-sided /mesh0 DIRECT_RING publish epilogue with per-group atomic counter."""
    ao = int(getattr(sync_contract, "pub_atomic_order", 0))
    asc = int(getattr(sync_contract, "pub_atomic_scope", 2))
    all_w = bool(getattr(sync_contract, "pub_fence_all_warps", False))
    pre_fence = f"  call void @air.atomic.fence(i32 1, i32 5, i32 {asc}) #9\n" if all_w else ""
    acq_fence = f"  call void @air.atomic.fence(i32 1, i32 5, i32 {asc}) #9\n" if all_w else ""
    exp_base_ir = (
        f"  %{pfx}_exp_r = load i32, i32 addrspace(1)* %{pfx}_c1p, align 4\n"
        f"  %{pfx}_use_ind = icmp eq i32 %{pfx}_exp_r, 0\n"
        f"  %{pfx}_exp0 = select i1 %{pfx}_use_ind, i32 {indirect_exp_var}, i32 %{pfx}_exp_r\n"
        if indirect_exp_var is not None else
        f"  %{pfx}_exp0 = load i32, i32 addrspace(1)* %{pfx}_c1p, align 4\n"
    )
    grp_sel_ir = (
        f"  %{pfx}_s = add nuw i32 0, {qgrp_var}\n"
        if qgrp_var is not None else
        (
            f"  %{pfx}_ms = icmp ugt i32 %{pfx}_ns, 1\n  br i1 %{pfx}_ms, label %{pfx}_gscan_h, label %{pfx}_s0\n"
            f"{pfx}_gscan_h:\n"
            f"  %{pfx}_gi = phi i32 [ 0, %{pfx}_act ], [ %{pfx}_gin, %{pfx}_gscan_n ]\n"
            f"  %{pfx}_gi64 = zext i32 %{pfx}_gi to i64\n"
            f"  %{pfx}_gi4 = shl nuw i64 %{pfx}_gi64, 2\n"
            f"  %{pfx}_rei = add nuw i64 %{pfx}_gi4, 7\n"
            f"  %{pfx}_rep = getelementptr inbounds i32, i32 addrspace(1)* %pub_cfg, i64 %{pfx}_rei\n"
            f"  %{pfx}_re = load i32, i32 addrspace(1)* %{pfx}_rep, align 4\n"
            f"  %{pfx}_re_ok = icmp ne i32 %{pfx}_re, 0\n"
            f"  br i1 %{pfx}_re_ok, label %{pfx}_gscan_cmp, label %{pfx}_div\n"
            f"{pfx}_gscan_cmp:\n"
            f"  %{pfx}_in_g = icmp ult i32 {row_tg_var}, %{pfx}_re\n"
            f"  %{pfx}_gin = add nuw i32 %{pfx}_gi, 1\n"
            f"  %{pfx}_is_last = icmp uge i32 %{pfx}_gin, %{pfx}_ns\n"
            f"  %{pfx}_gfound = or i1 %{pfx}_in_g, %{pfx}_is_last\n"
            f"  br i1 %{pfx}_gfound, label %{pfx}_s0, label %{pfx}_gscan_n\n"
            f"{pfx}_gscan_n:\n"
            f"  br label %{pfx}_gscan_h\n"
            f"{pfx}_div:\n"
            f"  %{pfx}_c2p = getelementptr inbounds i32, i32 addrspace(1)* %pub_cfg, i64 2\n"
            f"  %{pfx}_rps = load i32, i32 addrspace(1)* %{pfx}_c2p, align 4\n"
            f"  %{pfx}_sd = udiv i32 {row_tg_var}, %{pfx}_rps\n  br label %{pfx}_s0\n{pfx}_s0:\n"
            f"  %{pfx}_s = phi i32 [ 0, %{pfx}_act ], [ %{pfx}_gi, %{pfx}_gscan_cmp ], [ %{pfx}_sd, %{pfx}_div ]\n"
        )
    )
    return (
        f"{pre_fence}  call void @air.wg.barrier(i32 1, i32 1) #15\n"
        f"  %{pfx}_is0 = icmp eq i32 %tid, 0\n  br i1 %{pfx}_is0, label %{pfx}_t0, label %{pfx}_done\n{pfx}_t0:\n"
        f"  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9\n"
        f"  %{pfx}_c0p = getelementptr inbounds i32, i32 addrspace(1)* %pub_cfg, i64 0\n"
        f"  %{pfx}_ns = load i32, i32 addrspace(1)* %{pfx}_c0p, align 4\n"
        f"  %{pfx}_on = icmp ne i32 %{pfx}_ns, 0\n  br i1 %{pfx}_on, label %{pfx}_act, label %{pfx}_done\n{pfx}_act:\n"
        f"{grp_sel_ir}"
        f"  %{pfx}_s64 = zext i32 %{pfx}_s to i64\n  %{pfx}_s4 = shl nuw i64 %{pfx}_s64, 2\n"
        f"  %{pfx}_gei = add nuw i64 %{pfx}_s4, 6\n"
        f"  %{pfx}_gep = getelementptr inbounds i32, i32 addrspace(1)* %pub_cfg, i64 %{pfx}_gei\n"
        f"  %{pfx}_gexp = load i32, i32 addrspace(1)* %{pfx}_gep, align 4\n"
        f"  %{pfx}_has_ge = icmp ne i32 %{pfx}_gexp, 0\n"
        f"  %{pfx}_c1p = getelementptr inbounds i32, i32 addrspace(1)* %pub_cfg, i64 1\n"
        f"{exp_base_ir}"
        f"  %{pfx}_exp = select i1 %{pfx}_has_ge, i32 %{pfx}_gexp, i32 %{pfx}_exp0\n"
        f"  %{pfx}_doff = shl nuw i64 %{pfx}_s64, 4\n"
        f"  %{pfx}_dp = getelementptr inbounds i32, i32 addrspace(1)* %pub_done, i64 %{pfx}_doff\n"
        f"  %{pfx}_old = call i32 @air.atomic.global.add.u.i32(i32 addrspace(1)* nocapture %{pfx}_dp, i32 1, i32 {ao}, i32 {asc}, i1 true) #9\n"
        f"  %{pfx}_em1 = sub i32 %{pfx}_exp, 1\n  %{pfx}_last = icmp eq i32 %{pfx}_old, %{pfx}_em1\n"
        f"  br i1 %{pfx}_last, label %{pfx}_fire, label %{pfx}_done\n{pfx}_fire:\n"
        f"{acq_fence}  call void @air.atomic.global.store.i32(i32 addrspace(1)* nocapture %{pfx}_dp, i32 0, i32 {ao}, i32 {asc}, i1 true) #9\n"
        f"  %{pfx}_woi = add nuw i64 %{pfx}_s4, 4\n"
        f"  %{pfx}_wop = getelementptr inbounds i32, i32 addrspace(1)* %pub_cfg, i64 %{pfx}_woi\n"
        f"  %{pfx}_wo = load i32, i32 addrspace(1)* %{pfx}_wop, align 4\n  %{pfx}_cti = add nuw i64 %{pfx}_s4, 5\n"
        f"  %{pfx}_ctp = getelementptr inbounds i32, i32 addrspace(1)* %pub_cfg, i64 %{pfx}_cti\n"
        f"  %{pfx}_cnt = load i32, i32 addrspace(1)* %{pfx}_ctp, align 4\n  br label %{pfx}_lp\n{pfx}_lp:\n"
        f"  %{pfx}_k = phi i32 [ 0, %{pfx}_fire ], [ %{pfx}_kn, %{pfx}_lpb ]\n"
        f"  %{pfx}_km = icmp ult i32 %{pfx}_k, %{pfx}_cnt\n  br i1 %{pfx}_km, label %{pfx}_lpb, label %{pfx}_lpe\n{pfx}_lpb:\n"
        f"  %{pfx}_k3 = mul nuw i32 %{pfx}_k, 3\n  %{pfx}_b0 = add nuw i32 %{pfx}_wo, %{pfx}_k3\n"
        f"  %{pfx}_b0_64 = zext i32 %{pfx}_b0 to i64\n  %{pfx}_b1_64 = add nuw i64 %{pfx}_b0_64, 1\n  %{pfx}_b2_64 = add nuw i64 %{pfx}_b0_64, 2\n"
        f"  %{pfx}_p0 = getelementptr inbounds i32, i32 addrspace(1)* %pub_cfg, i64 %{pfx}_b0_64\n"
        f"  %{pfx}_p1 = getelementptr inbounds i32, i32 addrspace(1)* %pub_cfg, i64 %{pfx}_b1_64\n"
        f"  %{pfx}_p2 = getelementptr inbounds i32, i32 addrspace(1)* %pub_cfg, i64 %{pfx}_b2_64\n"
        f"  %{pfx}_roff = load i32, i32 addrspace(1)* %{pfx}_p0, align 4\n"
        f"  %{pfx}_tlo = load i32, i32 addrspace(1)* %{pfx}_p1, align 4\n"
        f"  %{pfx}_thi = load i32, i32 addrspace(1)* %{pfx}_p2, align 4\n"
        f"  %{pfx}_tlo64 = zext i32 %{pfx}_tlo to i64\n  %{pfx}_thi64 = zext i32 %{pfx}_thi to i64\n"
        f"  %{pfx}_this = shl i64 %{pfx}_thi64, 32\n  %{pfx}_tok = or i64 %{pfx}_tlo64, %{pfx}_this\n"
        f"  %{pfx}_roff64 = zext i32 %{pfx}_roff to i64\n"
        f"  %{pfx}_rp = getelementptr inbounds i64, i64 addrspace(1)* %pub_ring, i64 %{pfx}_roff64\n"
        f"  call void @air.store.system_coherent.volatile.i64.p1i64(i64 %{pfx}_tok, i64 addrspace(1)* noundef align 8 %{pfx}_rp) #9\n"
        f"  %{pfx}_kn = add nuw i32 %{pfx}_k, 1\n  br label %{pfx}_lp\n{pfx}_lpe:\n"
        f"  %{pfx}_lgoff = add nuw i64 %{pfx}_doff, 2\n"
        f"  %{pfx}_lgp = getelementptr inbounds i32, i32 addrspace(1)* %pub_done, i64 %{pfx}_lgoff\n"
        f"  %{pfx}_lgold = call i32 @air.atomic.global.add.u.i32(i32 addrspace(1)* nocapture %{pfx}_lgp, i32 1, i32 {ao}, i32 {asc}, i1 true) #9\n"
        f"  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9\n  br label %{pfx}_done\n{pfx}_done:\n"
    )


# ---------------------------------------------------------------------------
# 2. Cooperative-Tensor & NAX Parametric Helpers (Shared Across All NAX Kernels)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _CtCfg:
    """Immutable Metal 4 NAX cooperative-tensor geometry & descriptor tuple."""

    bm: int
    bn: int
    bk: int
    dta: int
    dtb: int
    dtd: int
    ta: int = 0
    tb: int = 1
    rel: int = 0
    mode: int = 0

    def __post_init__(self) -> None:
        if int(self.bm) <= 0 or int(self.bn) <= 0 or int(self.bk) <= 0:
            raise ValueError(
                f"Invalid Metal NAX descriptor dimensions bm={self.bm}, bn={self.bn}, bk={self.bk}: "
                f"all must be > 0 (use _BK_FULL={_BK_FULL} for full-K)"
            )

    def with_dtd(self, dtd: int) -> _CtCfg:
        return _CtCfg(self.bm, self.bn, self.bk, self.dta, self.dtb, dtd, self.ta, self.tb, self.rel, self.mode)

    @property
    def desc(self) -> str:
        return f"i32 noundef 2, i32 {self.bm}, i32 {self.bn}, i32 {self.bk}, i8 {self.ta}, i8 {self.tb}, i8 {self.rel}, i32 {self.mode}"

    def desc_const(self, sym: str) -> str:
        return f"{sym} = internal unnamed_addr constant {_DESC_TY} {{ i32 {self.bm}, i32 {self.bn}, i32 {self.bk}, i8 {self.ta}, i8 {self.tb}, i8 {self.rel}, i32 {self.mode} }}"

    def sz_fn(self, sym: str, sg_shift: Optional[int] = None) -> str:
        nt_ir = f"  %nt = shl i32 %sg, {sg_shift}\n" if sg_shift is not None else ""
        nt_v = "%nt" if sg_shift is not None else "%sg"
        return (
            f"define internal i64 {sym}() local_unnamed_addr #2 {{\n"
            f"  %sg = tail call i32 @air.get_simdgroup_size.i32() #11\n{nt_ir}"
            f"  %r = tail call i64 @__tensorops_impl_matmul2d_op_cooperative_tensor_data_size({self.desc}, i32 noundef {self.dta}, i32 noundef {self.dtb}, i32 noundef {self.dtd}, i32 noundef {nt_v}) #12\n"
            f"  ret i64 %r\n}}"
        )

    def init(self, raw: str, nt: str) -> str:
        return f"  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_init({self.desc}, i8* noundef nonnull {raw}, i32 noundef {self.dta}, i32 noundef {self.dtb}, i32 noundef {self.dtd}, i32 noundef {nt}) #12"

    def ptr(self, dst: str, raw: str, idx: Any) -> str:
        return f"  {dst} = call i8* @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer({self.desc}, i8* noundef nonnull {raw}, i16 noundef zeroext {idx}, i32 noundef {self.dta}, i32 noundef {self.dtb}, i32 noundef {self.dtd}) #12"

    def num(self, dst: str, raw: str, nt: str) -> str:
        return f"  {dst} = call zeroext i16 @__tensorops_impl_matmul2d_op_cooperative_tensor_num_elements({self.desc}, i8* noundef nonnull {raw}, i32 noundef {self.dta}, i32 noundef {self.dtb}, i32 noundef {nt}) #12"

    def valid(self, dst: str, raw: str, idx: Any, nt: str) -> str:
        return f"  {dst} = call zeroext i1 @__tensorops_impl_matmul2d_op_cooperative_tensor_is_valid_element({self.desc}, i8* noundef nonnull {raw}, i16 noundef zeroext {idx}, i32 noundef {self.dta}, i32 noundef {self.dtb}, i32 noundef {self.dtd}, i32 noundef {nt}) #12"

    def coord(self, raw: str, idx: Any, coord_p: str, dt_i32: int, nt: str) -> str:
        return f"  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_get_coordinate({self.desc}, i8* noundef nonnull {raw}, i16 noundef zeroext {idx}, i8* noundef nonnull {coord_p}, i32 noundef {dt_i32}, i32 noundef {nt}, i32 noundef {self.dta}, i32 noundef {self.dtb}, i32 noundef {self.dtd}) #12"

    def load_dv_b16(self, raw: str, t_raw: str, nt: str) -> str:
        return f"  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_load_dv_b16({self.desc}, i8* noundef nonnull {raw}, i8* noundef nonnull {t_raw}, i32 noundef 2, i32 noundef 2, i32 noundef {self.dta}, i32 noundef {self.dtb}, i32 noundef {self.dtd}, i32 noundef {nt}) #12"

    def store_dv_b16(self, raw: str, t_raw: str, nt: str) -> str:
        return f"  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_store_dv_b16({self.desc}, i8* noundef nonnull {raw}, i8* noundef nonnull {t_raw}, i32 noundef 2, i32 noundef {self.dta}, i32 noundef {self.dtb}, i32 noundef {self.dtd}, i32 noundef {nt}) #12"

    def store_tg_f32(self, raw: str, t_raw: str, nt: str) -> str:
        return f"  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_store_tg_f32({self.desc}, i8* noundef nonnull {raw}, i8* noundef nonnull {t_raw}, i32 noundef 2, i32 noundef {self.dta}, i32 noundef {self.dtb}, i32 noundef {self.dtd}, i32 noundef {nt}) #12"

    def zero_loop(self, hdr: str, body: str, pred_lbl: str, done_lbl: str, raw: str, *, is_f32: bool = False, num_var: str = "%num_el") -> str:
        ty, zval, ptr_v = ("float", "0.000000e+00", "%zp_f") if is_f32 else ("i32", "0", "%zp_i")
        return (
            f"{hdr}:\n  %zi = phi i16 [ 0, {pred_lbl} ], [ %zi_n, %{body} ]\n  %zdone = icmp eq i16 %zi, {num_var}\n"
            f"  br i1 %zdone, label %{done_lbl}, label %{body}\n{body}:\n{self.ptr('%zp', raw, '%zi')}\n"
            f"  {ptr_v} = bitcast i8* %zp to {ty}*\n  store {ty} {zval}, {ty}* {ptr_v}, align 4\n"
            f"  %zi_n = add nuw i16 %zi, 1\n  br label %{hdr}, !llvm.loop !99"
        )

    def iter_loop(self, pfx: str, pred_lbl: str, done_lbl: str, raw: str, num_var: str, nt: str, body_ir: str, *, iv: str = "%i", ok_v: str = "%val_ok") -> str:
        return (
            f"{pfx}_hdr:\n  {iv} = phi i16 [ 0, {pred_lbl} ], [ {iv}_n, %{pfx}_latch ]\n"
            f"  %{pfx}_dn = icmp eq i16 {iv}, {num_var}\n  br i1 %{pfx}_dn, label %{done_lbl}, label %{pfx}_body\n"
            f"{pfx}_body:\n{self.valid(ok_v, raw, iv, nt)}\n  br i1 {ok_v}, label %{pfx}_val, label %{pfx}_latch\n"
            f"{pfx}_val:\n{body_ir}  br label %{pfx}_latch\n"
            f"{pfx}_latch:\n  {iv}_n = add nuw i16 {iv}, 1\n  br label %{pfx}_hdr, !llvm.loop !99"
        )

    def scatter_loop(self, mm_lbl: str, done_lbl: str, sm_red: str, acc_ty: str, dt_i32: int, *, raw: str = "%c_raw", pfx: str = "sc", sm_len: int = 4096, use_sg_base: bool = True, nt: str = "%sgsz") -> str:
        idx_ir = f"  %{pfx}_ridx = or i32 %sg_base, %{pfx}_rc\n" if use_sg_base else f"  %{pfx}_ridx = add nuw i32 %{pfx}_rc, 0\n"
        body = (
            f"{self.coord(raw, f'%{pfx}_i', '%coord_i8', dt_i32, nt)}\n"
            f"  %{pfx}_lc = load i32, i32* %coord_0, align 4\n  %{pfx}_lr = load i32, i32* %coord_1, align 4\n"
            f"{self.ptr(f'%{pfx}_cp', raw, f'%{pfx}_i')}\n"
            f"  %{pfx}_cpt = bitcast i8* %{pfx}_cp to {acc_ty}*\n  %{pfx}_cv = load {acc_ty}, {acc_ty}* %{pfx}_cpt, align 4\n"
            f"  %{pfx}_lr5 = shl nuw i32 %{pfx}_lr, 5\n  %{pfx}_rc = or i32 %{pfx}_lr5, %{pfx}_lc\n{idx_ir}"
            f"  %{pfx}_ri64 = zext i32 %{pfx}_ridx to i64\n"
            f"  %{pfx}_rp = getelementptr inbounds [{sm_len} x {acc_ty}], [{sm_len} x {acc_ty}] addrspace(3)* {sm_red}, i64 0, i64 %{pfx}_ri64\n"
            f"  store {acc_ty} %{pfx}_cv, {acc_ty} addrspace(3)* %{pfx}_rp, align 4\n"
        )
        return f"  br label %{pfx}_hdr\n" + self.iter_loop(pfx, mm_lbl, done_lbl, raw, f"%{pfx}_nel", nt, body, iv=f"%{pfx}_i", ok_v=f"%{pfx}_ok")


def _ct_setup(ct: _CtCfg, raw: str, desc_p: str, desc_g: str, nt: str, base_v: str, num_v: Optional[str] = None, desc_pfx: str = "dlo") -> str:
    ls = [ct.init(raw, nt), _ct_desc_copy(desc_p, desc_g, desc_pfx), ct.ptr(base_v, raw, -1)]
    if num_v is not None:
        ls.append(ct.num(num_v, raw, nt))
    return "\n".join(ls)


def _emit_scale_ld(in_tg: bool, sm: str, n_sc: int, buf: str, base64: str, idx64: str, dst: str, pfx: str) -> str:
    if in_tg:
        return f"  %{pfx}_p = getelementptr inbounds [{n_sc} x float], [{n_sc} x float] addrspace(3)* {sm}, i64 0, i64 {idx64}\n  {dst} = load float, float addrspace(3)* %{pfx}_p, align 4\n"
    return f"  %{pfx}_g = add nuw i64 {base64}, {idx64}\n  %{pfx}_p = getelementptr inbounds float, float addrspace(1)* {buf}, i64 %{pfx}_g\n  {dst} = load float, float addrspace(1)* %{pfx}_p, align 4\n"


def _emit_tg_lut_preload(n_el: int, ir_ty: str, eb: int, src_buf: str, sm_l: str, max_wg: int, tag: str) -> str:
    body = (
        f"  %lut_i64_{tag} = zext i32 %lut_idx_{tag} to i64\n  %lut_gp_{tag} = getelementptr inbounds {ir_ty}, {ir_ty} addrspace(1)* {src_buf}, i64 %lut_i64_{tag}\n"
        f"  %lut_v_{tag} = load {ir_ty}, {ir_ty} addrspace(1)* %lut_gp_{tag}, align {eb}\n"
        f"  %lut_sp_{tag} = getelementptr inbounds [{n_el} x {ir_ty}], [{n_el} x {ir_ty}] addrspace(3)* {sm_l}, i64 0, i64 %lut_i64_{tag}\n"
        f"  store {ir_ty} %lut_v_{tag}, {ir_ty} addrspace(3)* %lut_sp_{tag}, align {eb}\n"
    )
    if n_el <= max_wg:
        return f"  %lut_idx_{tag} = add nuw i32 %tid, 0\n  %lut_ok_{tag} = icmp ult i32 %tid, {n_el}\n  br i1 %lut_ok_{tag}, label %lut_ld_{tag}, label %lut_dn_{tag}\nlut_ld_{tag}:\n{body}  br label %lut_dn_{tag}\nlut_dn_{tag}:\n"
    return (
        f"  br label %lut_st_{tag}\nlut_st_{tag}:\n  br label %lut_hdr_{tag}\nlut_hdr_{tag}:\n"
        f"  %lut_idx_{tag} = phi i32 [ %tid, %lut_st_{tag} ], [ %lut_nxt_{tag}, %lut_ld_{tag} ]\n"
        f"  %lut_ok_{tag} = icmp ult i32 %lut_idx_{tag}, {n_el}\n  br i1 %lut_ok_{tag}, label %lut_ld_{tag}, label %lut_dn_{tag}\nlut_ld_{tag}:\n"
        f"{body}  %lut_nxt_{tag} = add nuw i32 %lut_idx_{tag}, {max_wg}\n  br label %lut_hdr_{tag}\nlut_dn_{tag}:\n"
    )


def _ct_run(op_sym: str, desc_p: str, ta_raw: str, tb_raw: str, c_base: str, nt: str) -> str:
    return f"  call void {op_sym}({_DESC_TY}* noundef nonnull align 4 dereferenceable(20) {desc_p}, i8* noundef nonnull {ta_raw}, i32 noundef 2, i32 noundef 0, i32 noundef 0, i32 noundef 0, i32 noundef -1, i32 noundef -1, i8* noundef nonnull {tb_raw}, i32 noundef 2, i32 noundef 0, i32 noundef 0, i32 noundef 0, i32 noundef -1, i32 noundef -1, i8* noundef {c_base}, i32 noundef {nt}) #12"


def _ct_desc_copy(dst_p: str, desc_g: str, pfx: str) -> str:
    return (
        f"  %{pfx}_i8 = bitcast {_DESC_TY}* {dst_p} to i8*\n"
        f"  call void @llvm.memcpy.p0i8.p0i8.i64(i8* noundef nonnull align 4 dereferenceable(20) %{pfx}_i8, i8* noundef nonnull align 4 dereferenceable(20) bitcast ({_DESC_TY}* {desc_g} to i8*), i64 20, i1 false) #9"
    )


def _ct_tensor_init(space: str, t_var: str, ptr_var: str, ep_var: str, sp_var: str, tc: int) -> str:
    as_n = 3 if space == "local" else 1
    return f"  call void @air.init_strided_private_tensor.i32.{space}(%struct._tensor_t* nocapture nonnull writeonly {t_var}, i16 2, i8 addrspace({as_n})* readnone {ptr_var}, i8* nocapture nonnull readonly {ep_var}, i8* nocapture nonnull readonly {sp_var}, i8 {tc}) #10"


def _emit_tensor_meta_setup(tag: str, s0: Any, s1: Any, e0: Any = None, e1: Any = None) -> str:
    lines = [
        f"  %s{tag}0 = getelementptr inbounds [2 x i32], [2 x i32]* %str{tag}, i64 0, i64 0",
        f"  %s{tag}1 = getelementptr inbounds [2 x i32], [2 x i32]* %str{tag}, i64 0, i64 1",
        f"  %e{tag}0 = getelementptr inbounds [2 x i32], [2 x i32]* %ext{tag}, i64 0, i64 0",
        f"  %e{tag}1 = getelementptr inbounds [2 x i32], [2 x i32]* %ext{tag}, i64 0, i64 1",
        f"  %e{tag}_p = bitcast [2 x i32]* %ext{tag} to i8*",
        f"  %s{tag}_p = bitcast [2 x i32]* %str{tag} to i8*",
        f"  %t{tag} = bitcast i8* %t{tag}_raw to %struct._tensor_t*",
    ]
    for ptr, val in ((f"%s{tag}0", s0), (f"%s{tag}1", s1), (f"%e{tag}0", e0), (f"%e{tag}1", e1)):
        if val is not None:
            lines.append(f"  store i32 {val}, i32* {ptr}, align 4")
    return "\n".join(lines)


def _emit_tensor_init_2d(tag: str, ptr_var: str, e0: Any, e1: Any, s0: Any, s1: Any, tc: int, *, space: str = "global") -> str:
    return (
        f"  store i32 {s0}, i32* %s{tag}0, align 4\n  store i32 {s1}, i32* %s{tag}1, align 4\n"
        f"  store i32 {e0}, i32* %e{tag}0, align 4\n  store i32 {e1}, i32* %e{tag}1, align 4\n"
        f"{_ct_tensor_init(space, f'%t{tag}', ptr_var, f'%e{tag}_p', f'%s{tag}_p', tc)}"
    )


def _emit_strided_tensor_2d(tag: str, ptr_var: str, e0: Any, e1: Any, s0: Any, s1: Any, tc: int, *, space: str = "global") -> str:
    return f"{_emit_tensor_meta_setup(tag, s0, s1, e0, e1)}\n{_ct_tensor_init(space, f'%t{tag}', ptr_var, f'%e{tag}_p', f'%s{tag}_p', tc)}"


def _emit_strided_allocas(*tags: str) -> str:
    return "\n".join(f"  %ext{t} = alloca [2 x i32], align 4\n  %str{t} = alloca [2 x i32], align 4" for t in tags)


def _emit_coord_ptrs() -> str:
    return (
        "  %coord_i8 = bitcast [2 x i32]* %coord to i8*\n"
        "  %coord_0 = getelementptr inbounds [2 x i32], [2 x i32]* %coord, i64 0, i64 0\n"
        "  %coord_1 = getelementptr inbounds [2 x i32], [2 x i32]* %coord, i64 0, i64 1"
    )


def _emit_clamp_ext(m_val: int, n_val: int, bm: int, bn: int, *, m_var: str = "%s_rows", n_var: str = "%s_cols", lt_m: str = "%lt_rm", lt_n: str = "%lt_rn", row0: str = "%row0", col0: str = "%col0") -> str:
    return (
        f"  %rem_m = sub i32 {m_val}, {row0}\n  {lt_m} = icmp ult i32 %rem_m, {bm}\n  {m_var} = select i1 {lt_m}, i32 %rem_m, i32 {bm}\n"
        f"  %rem_n = sub i32 {n_val}, {col0}\n  {lt_n} = icmp ult i32 %rem_n, {bn}\n  {n_var} = select i1 {lt_n}, i32 %rem_n, i32 {bn}\n"
    )


def _emit_gptr_i8(buf: str, off: str, out_var: str, *, is_bf16: bool, pfx: str) -> str:
    if is_bf16:
        return f"  %{pfx}_ptr = getelementptr inbounds bfloat, bfloat addrspace(1)* {buf}, i64 {off}\n  {out_var} = bitcast bfloat addrspace(1)* %{pfx}_ptr to i8 addrspace(1)*"
    return f"  {out_var} = getelementptr inbounds i8, i8 addrspace(1)* {buf}, i64 {off}"


def _emit_air_swizzle_offset(layout: Any, byte_off_var: str, *, int_ty: str = "i32", out_var: Optional[str] = None) -> str:
    """Lower a ``LayoutMorphism`` GF(2)^k TG-SRAM XOR swizzle directly to LLVM/AIR64 IR."""
    return str(layout.emit_swizzle_expr(byte_off_var, lang="air", int_ty=int_ty, out_var=out_var))


def _emit_nax_ab_tensors(
    *, K: int, N: int, k_len: Any, ext_m: Any, ext_n: Any, is_bf16: bool, b_is_i4: bool,
    tc_a: int, tc_b: int, trans_a: bool, trans_b: bool, m_stride: Optional[int],
    k_off: Optional[str] = None, buf_a: str = "%X", buf_b: str = "%W",
    a_sr: Optional[int] = None, a_sc: Optional[int] = None, a_off: int = 0,
    b_sr: Optional[int] = None, b_sc: Optional[int] = None, b_off: int = 0,
) -> str:
    """Emit A and B 2D strided tensor descriptors honoring hardware NAX ``trans_a``/``trans_b`` and ``LayoutMorphism``."""
    lines: List[str] = []
    # Operand A: [M, K] when trans_a=False (ta=0); [K, M] when trans_a=True (ta=1)
    if trans_a:
        assert m_stride is not None
        eff_a_sr = 1 if a_sr is None else int(a_sr)
        eff_a_sc = int(m_stride) if a_sc is None else int(a_sc)
        r_term = "%row0_64" if eff_a_sr == 1 else "%x_row"
        if eff_a_sr != 1:
            lines.append(f"  %x_row = mul nuw i64 %row0_64, {eff_a_sr}")
        if k_off is not None:
            lines += [f"  %x_krow = mul nuw i64 {k_off}, {eff_a_sc}", f"  %x_off0 = add nuw i64 %x_krow, {r_term}"]
        else:
            lines.append(f"  %x_off0 = add nuw i64 {r_term}, 0")
        lines.append(f"  %x_off = add nuw i64 %x_off0, {int(a_off)}" if a_off else "  %x_off = add nuw i64 %x_off0, 0")
        a_e0, a_e1, a_s0, a_s1 = ext_m, k_len, eff_a_sr, eff_a_sc
    else:
        eff_a_sr = int(K) if a_sr is None else int(a_sr)
        eff_a_sc = 1 if a_sc is None else int(a_sc)
        lines.append(f"  %x_row = mul nuw i64 %row0_64, {eff_a_sr}")
        if k_off is not None:
            if eff_a_sc != 1:
                lines += [f"  %x_ksc = mul nuw i64 {k_off}, {eff_a_sc}", "  %x_off0 = add nuw i64 %x_row, %x_ksc"]
            else:
                lines.append(f"  %x_off0 = add nuw i64 %x_row, {k_off}")
        else:
            lines.append("  %x_off0 = add nuw i64 %x_row, 0")
        lines.append(f"  %x_off = add nuw i64 %x_off0, {int(a_off)}" if a_off else "  %x_off = add nuw i64 %x_off0, 0")
        a_e0, a_e1, a_s0, a_s1 = k_len, ext_m, eff_a_sc, eff_a_sr
    lines.append(_emit_gptr_i8(buf_a, "%x_off", "%x_i8", is_bf16=is_bf16, pfx="x"))
    lines.append(_emit_strided_tensor_2d("A", "%x_i8", a_e0, a_e1, a_s0, a_s1, tc_a))

    # Operand B: [N, K] when trans_b=True (tb=1); [K, N] when trans_b=False (tb=0)
    if trans_b:
        eff_b_sr = int(K) if b_sr is None else int(b_sr)
        eff_b_sc = 1 if b_sc is None else int(b_sc)
        w_row_elems = (eff_b_sr // 2) if b_is_i4 else eff_b_sr
        lines.append(f"  %w_row = mul nuw i64 %col0_64, {w_row_elems}")
        if k_off is not None:
            wk = "  %wk_off = lshr i64 %k_off, 1" if b_is_i4 else (f"  %wk_off = mul nuw i64 {k_off}, {eff_b_sc}" if eff_b_sc != 1 else f"  %wk_off = add nuw i64 {k_off}, 0")
            lines += [wk, "  %w_off0 = add nuw i64 %w_row, %wk_off"]
        else:
            lines.append("  %w_off0 = add nuw i64 %w_row, 0")
        w_off_el = (int(b_off) // 2) if b_is_i4 else int(b_off)
        lines.append(f"  %w_off = add nuw i64 %w_off0, {w_off_el}" if w_off_el else "  %w_off = add nuw i64 %w_off0, 0")
        b_e0, b_e1, b_s0, b_s1 = k_len, ext_n, eff_b_sc, eff_b_sr
    else:
        eff_b_sr = 1 if b_sr is None else int(b_sr)
        eff_b_sc = int(N) if b_sc is None else int(b_sc)
        w_row_elems = (eff_b_sc // 2) if b_is_i4 else eff_b_sc
        col_el = "%w_col_b" if b_is_i4 else ("%col0_64" if eff_b_sr == 1 else "%w_col_s")
        if b_is_i4:
            lines.append("  %w_col_b = lshr i64 %col0_64, 1")
        elif eff_b_sr != 1:
            lines.append(f"  %w_col_s = mul nuw i64 %col0_64, {eff_b_sr}")
        if k_off is not None:
            lines += [f"  %w_krow = mul nuw i64 {k_off}, {w_row_elems}", f"  %w_off0 = add nuw i64 %w_krow, {col_el}"]
        else:
            lines.append(f"  %w_off0 = add nuw i64 {col_el}, 0")
        w_off_el = (int(b_off) // 2) if b_is_i4 else int(b_off)
        lines.append(f"  %w_off = add nuw i64 %w_off0, {w_off_el}" if w_off_el else "  %w_off = add nuw i64 %w_off0, 0")
        b_e0, b_e1, b_s0, b_s1 = ext_n, k_len, eff_b_sr, eff_b_sc
    lines.append(_emit_gptr_i8(buf_b, "%w_off", "%w_i8", is_bf16=is_bf16, pfx="w"))
    lines.append(_emit_strided_tensor_2d("B", "%w_i8", b_e0, b_e1, b_s0, b_s1, tc_b))
    return "\n".join(lines) + "\n"


def _emit_out_tensor_b16(tag: str, buf: str, N: int, ext_m: Any, ext_n: Any, tc_bf16: int, *, col_off_64: str = "%col0_64", o_sr: Optional[int] = None, o_sc: int = 1, o_off: int = 0) -> str:
    p = tag.lower()
    eff_o_sr = int(N) if o_sr is None else int(o_sr)
    eff_o_sc = int(o_sc)
    col_term = col_off_64 if eff_o_sc == 1 else f"%{p}_col_s"
    col_ir = f"  %{p}_col_s = mul nuw i64 {col_off_64}, {eff_o_sc}\n" if eff_o_sc != 1 else ""
    off_ir = f"  %{p}_off = add nuw i64 %{p}_off0, {int(o_off)}\n" if o_off else f"  %{p}_off = add nuw i64 %{p}_off0, 0\n"
    return (
        f"  %{p}_row = mul nuw i64 %row0_64, {eff_o_sr}\n{col_ir}  %{p}_off0 = add nuw i64 %{p}_row, {col_term}\n{off_ir}"
        f"  %{p}_ptr = getelementptr inbounds bfloat, bfloat addrspace(1)* {buf}, i64 %{p}_off\n"
        f"  %{p}_i8 = bitcast bfloat addrspace(1)* %{p}_ptr to i8 addrspace(1)*\n"
        f"{_emit_strided_tensor_2d(tag, f'%{p}_i8', ext_n, ext_m, eff_o_sc, eff_o_sr, tc_bf16)}\n"
    )


def _emit_bf16_hi_stratum_to_smem(
    ct_hi: _CtCfg, desc_hi: str, sm_c: str, a_stride: int, k_hi: int, b_buf: str,
    tc_bf16: int, tc_f32: int, *,
    a_buf: str = "%A_hi", row_off_64: str = "%row0_64", col_off_64: str = "%col0_64",
    ext_m: str = "%em", ext_n: str = "%en", a_local_ptr: Optional[str] = None,
) -> str:
    """Shared BF16 outlier stratum NAX matmul -> TG FP32 ``sm_c`` store."""
    if a_local_ptr is not None:
        a_init_ir = (
            f"  %ahi_i8 = bitcast bfloat addrspace(3)* {a_local_ptr} to i8 addrspace(3)*\n"
            f"  store i32 {k_hi}, i32* %eA0, align 4\n  store i32 {ext_m}, i32* %eA1, align 4\n"
            f"  store i32 1, i32* %sA0, align 4\n  store i32 {k_hi}, i32* %sA1, align 4\n"
            f"{_ct_tensor_init('local', '%tA', '%ahi_i8', '%eA_p', '%sA_p', tc_bf16)}\n"
        )
    else:
        a_init_ir = (
            f"  %ahi_off = mul nuw i64 {row_off_64}, {a_stride}\n"
            f"  %ahi_p = getelementptr inbounds bfloat, bfloat addrspace(1)* {a_buf}, i64 %ahi_off\n"
            f"  %ahi_i8 = bitcast bfloat addrspace(1)* %ahi_p to i8 addrspace(1)*\n"
            f"  store i32 {k_hi}, i32* %eA0, align 4\n  store i32 {ext_m}, i32* %eA1, align 4\n"
            f"  store i32 1, i32* %sA0, align 4\n  store i32 {a_stride}, i32* %sA1, align 4\n"
            f"{_ct_tensor_init('global', '%tA', '%ahi_i8', '%eA_p', '%sA_p', tc_bf16)}\n"
        )
    return (
        f"{a_init_ir}"
        f"  %bhi_off = mul nuw i64 {col_off_64}, {k_hi}\n"
        f"  %bhi_p = getelementptr inbounds bfloat, bfloat addrspace(1)* {b_buf}, i64 %bhi_off\n"
        f"  %bhi_i8 = bitcast bfloat addrspace(1)* %bhi_p to i8 addrspace(1)*\n"
        f"  store i32 {k_hi}, i32* %eB0, align 4\n  store i32 {ext_n}, i32* %eB1, align 4\n"
        f"  store i32 1, i32* %sB0, align 4\n  store i32 {k_hi}, i32* %sB1, align 4\n"
        f"{_ct_tensor_init('global', '%tB', '%bhi_i8', '%eB_p', '%sB_p', tc_bf16)}\n"
        f"{ct_hi.init('%chi_raw', '%nt')}\n{_ct_desc_copy('%d_hi', desc_hi, 'dhi')}\n"
        f"{ct_hi.ptr('%chi_base', '%chi_raw', -1)}\n"
        f"{_ct_run(_NAX_TG_DV_RUN[('bf16', 'bf16')] if a_local_ptr is not None else _NAX_OP_RUN[('bf16', 'bf16')], '%d_hi', '%tA_raw', '%tB_raw', '%chi_base', '%nt')}\n"
        f"  %smc_base = getelementptr inbounds [{ct_hi.bm * ct_hi.bn} x float], [{ct_hi.bm * ct_hi.bn} x float] addrspace(3)* {sm_c}, i64 0, i64 0\n"
        f"  %smc_i8 = bitcast float addrspace(3)* %smc_base to i8 addrspace(3)*\n"
        f"{_emit_strided_tensor_2d('C', '%smc_i8', ct_hi.bn, ct_hi.bm, 1, ct_hi.bn, tc_f32, space='local')}\n"
        f"{ct_hi.store_tg_f32('%chi_raw', '%tC_raw', '%nt')}"
    )


def _emit_pub_tg_stage(bn_sh: int, bf_var: str, sm_base_ptr: str, *, strided_f32: bool = False) -> str:
    if strided_f32:
        return f"  %pub_sp = bitcast float addrspace(3)* %sm_p to bfloat addrspace(3)*\n  store bfloat {bf_var}, bfloat addrspace(3)* %pub_sp, align 2\n"
    return (
        f"  %pub_lr64 = zext i32 %lr to i64\n  %pub_lc64 = zext i32 %lc to i64\n"
        f"  %pub_ro = shl nuw i64 %pub_lr64, {bn_sh}\n  %pub_si = or i64 %pub_ro, %pub_lc64\n"
        f"  %pub_sp = getelementptr inbounds bfloat, bfloat addrspace(3)* {sm_base_ptr}, i64 %pub_si\n"
        f"  store bfloat {bf_var}, bfloat addrspace(3)* %pub_sp, align 2\n"
    )


def _emit_pub_volatile_store(
    N: int, ext_m: Any, ext_n: Any, pred: bool, *, bf_var: str, out_buf: str,
    row_base: str = "%row0_64", col_base: str = "%col0_64",
) -> str:
    pguard = (
        f"  %pmok = icmp ult i32 %lr, {ext_m}\n  %pnok = icmp ult i32 %lc, {ext_n}\n"
        f"  %pinb = and i1 %pmok, %pnok\n  br i1 %pinb, label %pub_st, label %epi_latch\npub_st:\n"
        if pred else ""
    )
    return (
        f"{pguard}  %pgm_o = add nuw i64 {row_base}, %lr64\n  %pgn_o = add nuw i64 {col_base}, %lc64\n"
        f"  %pom = mul nuw i64 %pgm_o, {N}\n  %poi = add nuw i64 %pom, %pgn_o\n"
        f"  %pop = getelementptr inbounds bfloat, bfloat addrspace(1)* {out_buf}, i64 %poi\n"
        f"  %pop16 = bitcast bfloat addrspace(1)* %pop to i16 addrspace(1)*\n"
        f"  %pbf16 = bitcast bfloat {bf_var} to i16\n"
        f"  call void @air.store.system_coherent.volatile.i16.p1i16(i16 %pbf16, i16 addrspace(1)* noundef align 2 %pop16) #9\n"
    )


def _emit_vec_pub_flush_ir(
    BM: int, BN: int, N: int, max_wg: int, ext_m: Any, ext_n: Any, pred: bool, out_buf: str,
    *, sm_base_ptr: str, strided_f32: bool = False, pfx: str = "vp",
    row_base: str = "%row0", col_base: str = "%col0", strip_axis: str = "row", M_rows: int = 1,
    coh_volatile: bool = True,
) -> str:
    n_v4 = (BM * BN) // 4
    bn_pow2 = BN > 0 and (BN & (BN - 1)) == 0
    lr_lc_ir = (
        f"  %{pfx}_lr = lshr i32 %{pfx}_e0, {_log2_exact(BN)}\n  %{pfx}_lc = and i32 %{pfx}_e0, {BN - 1}\n"
        if bn_pow2 else
        f"  %{pfx}_lr = udiv i32 %{pfx}_e0, {BN}\n  %{pfx}_lc = urem i32 %{pfx}_e0, {BN}\n"
    )
    pguard = (
        f"  %{pfx}_rok = icmp ult i32 %{pfx}_lr, {ext_m}\n  %{pfx}_cok = icmp ult i32 %{pfx}_lc, {ext_n}\n"
        f"  %{pfx}_ok = and i1 %{pfx}_rok, %{pfx}_cok\n  br i1 %{pfx}_ok, label %{pfx}_st, label %{pfx}_latch\n{pfx}_st:\n"
        if pred else ""
    )
    if strided_f32:
        ld_ir = (
            f"  %{pfx}_e64 = zext i32 %{pfx}_e0 to i64\n"
            f"  %{pfx}_fp = getelementptr inbounds float, float addrspace(3)* {sm_base_ptr}, i64 %{pfx}_e64\n"
            f"  %{pfx}_ip4 = bitcast float addrspace(3)* %{pfx}_fp to <4 x i32> addrspace(3)*\n"
            f"  %{pfx}_v32 = load <4 x i32>, <4 x i32> addrspace(3)* %{pfx}_ip4, align 16\n"
            f"  %{pfx}_v16 = trunc <4 x i32> %{pfx}_v32 to <4 x i16>\n"
            f"  %{pfx}_v64 = bitcast <4 x i16> %{pfx}_v16 to i64\n"
        )
    else:
        ld_ir = (
            f"  %{pfx}_e64 = zext i32 %{pfx}_e0 to i64\n"
            f"  %{pfx}_bp = getelementptr inbounds bfloat, bfloat addrspace(3)* {sm_base_ptr}, i64 %{pfx}_e64\n"
            f"  %{pfx}_p64 = bitcast bfloat addrspace(3)* %{pfx}_bp to i64 addrspace(3)*\n"
            f"  %{pfx}_v64 = load i64, i64 addrspace(3)* %{pfx}_p64, align 8\n"
        )
    col_strip_pack = (strip_axis == "col") and (M_rows > 1)
    if col_strip_pack:
        pre_cs = (
            f"  %{pfx}_csp0 = getelementptr inbounds i32, i32 addrspace(1)* %pub_cfg, i64 0\n"
            f"  %{pfx}_cs_ns = load i32, i32 addrspace(1)* %{pfx}_csp0, align 4\n"
            f"  %{pfx}_cs_ok = icmp ugt i32 %{pfx}_cs_ns, 1\n"
            f"  %{pfx}_cs_d = select i1 %{pfx}_cs_ok, i32 %{pfx}_cs_ns, i32 1\n"
            f"  %{pfx}_cs_w = udiv i32 {N}, %{pfx}_cs_d\n"
            f"  %{pfx}_cs_w64 = zext i32 %{pfx}_cs_w to i64\n"
        )
        addr_ir = (
            f"  %{pfx}_gr = add nuw i32 {row_base}, %{pfx}_lr\n  %{pfx}_gc = add nuw i32 {col_base}, %{pfx}_lc\n"
            f"  %{pfx}_cs_s = udiv i32 %{pfx}_gc, %{pfx}_cs_w\n  %{pfx}_cs_ci = urem i32 %{pfx}_gc, %{pfx}_cs_w\n"
            f"  %{pfx}_cs_s64 = zext i32 %{pfx}_cs_s to i64\n  %{pfx}_gr64 = zext i32 %{pfx}_gr to i64\n  %{pfx}_cs_ci64 = zext i32 %{pfx}_cs_ci to i64\n"
            f"  %{pfx}_cs_sr = mul nuw i64 %{pfx}_cs_s64, {int(M_rows)}\n  %{pfx}_cs_rr = add nuw i64 %{pfx}_cs_sr, %{pfx}_gr64\n"
            f"  %{pfx}_yrr = mul nuw i64 %{pfx}_cs_rr, %{pfx}_cs_w64\n  %{pfx}_yidx = add nuw i64 %{pfx}_yrr, %{pfx}_cs_ci64\n"
        )
    else:
        pre_cs = ""
        addr_ir = (
            f"  %{pfx}_gr = add nuw i32 {row_base}, %{pfx}_lr\n  %{pfx}_gc = add nuw i32 {col_base}, %{pfx}_lc\n"
            f"  %{pfx}_gr64 = zext i32 %{pfx}_gr to i64\n  %{pfx}_gc64 = zext i32 %{pfx}_gc to i64\n"
            f"  %{pfx}_yrr = mul nuw i64 %{pfx}_gr64, {N}\n  %{pfx}_yidx = add nuw i64 %{pfx}_yrr, %{pfx}_gc64\n"
        )
    return (
        f"  call void @air.wg.barrier(i32 2, i32 1) #15\n{pre_cs}  br label %{pfx}_hdr\n{pfx}_hdr:\n"
        f"  %{pfx}_vi = phi i32 [ %tid, %do_store ], [ %{pfx}_vn, %{pfx}_latch ]\n"
        f"  %{pfx}_dn = icmp ult i32 %{pfx}_vi, {n_v4}\n  br i1 %{pfx}_dn, label %{pfx}_body, label %{pfx}_done\n{pfx}_body:\n"
        f"  %{pfx}_e0 = shl nuw i32 %{pfx}_vi, 2\n{lr_lc_ir}"
        f"{pguard}{ld_ir}{addr_ir}"
        f"  %{pfx}_yep = getelementptr inbounds bfloat, bfloat addrspace(1)* {out_buf}, i64 %{pfx}_yidx\n"
        f"  %{pfx}_yp64 = bitcast bfloat addrspace(1)* %{pfx}_yep to i64 addrspace(1)*\n"
        f"  call void @air.store.system_coherent{'.volatile' if coh_volatile else ''}.i64.p1i64(i64 %{pfx}_v64, i64 addrspace(1)* noundef align 8 %{pfx}_yp64) {'#9' if coh_volatile else '#14'}\n"
        f"  br label %{pfx}_latch\n{pfx}_latch:\n  %{pfx}_vn = add nuw i32 %{pfx}_vi, {max_wg}\n  br label %{pfx}_hdr\n{pfx}_done:\n"
    )


from .abi_schema import is_compressed_wire_codec as _is_compressed_wire_codec
_AIR_DT_MAP: Dict[str, Tuple[str, str, int]] = {
    "u8": ("u8", "i8", 1), "i8": ("i8", "i8", 1), "f16": ("half", "half", 2),
    "bf16": ("bfloat", "bfloat", 2), "u16": ("i16", "i16", 2), "u32": ("i32", "i32", 4), "f32": ("float", "float", 4),
}


def _emit_tg_scale_load_loop(
    n_sc: int, buf: str, sm: str, base: str, ext: str, pred: bool, max_wg: int, tag: str, *,
    sm_tok: Optional[str] = None,
) -> str:
    """Stage 1 helper: cooperative TG scale preload supporting arbitrary ``n_sc`` vs ``max_wg``."""
    ls: List[str] = []
    for it in range((n_sc + max_wg - 1) // max_wg):
        off = it * max_wg
        idx = f"%{tag}i{it}"
        if sm_tok is not None:
            g_ir = (
                f"  %{tag}tkp{it} = getelementptr inbounds [{n_sc} x i32], [{n_sc} x i32] addrspace(3)* {sm_tok}, i64 0, i64 %{tag}l64_{it}\n"
                f"  %{tag}g{it} = load i32, i32 addrspace(3)* %{tag}tkp{it}, align 4\n"
            )
        else:
            g_ir = f"  %{tag}g{it} = add nuw i32 {base}, {idx}\n"
        body = (
            f"  {idx} = add nuw i32 %tid, {off}\n  %{tag}l64_{it} = zext i32 {idx} to i64\n{g_ir}"
            f"  %{tag}g64_{it} = zext i32 %{tag}g{it} to i64\n  %{tag}p{it} = getelementptr inbounds float, float addrspace(1)* {buf}, i64 %{tag}g64_{it}\n"
            f"  %{tag}v{it} = load float, float addrspace(1)* %{tag}p{it}, align 4\n"
            f"  %{tag}sp{it} = getelementptr inbounds [{n_sc} x float], [{n_sc} x float] addrspace(3)* {sm}, i64 0, i64 %{tag}l64_{it}\n"
            f"  store float %{tag}v{it}, float addrspace(3)* %{tag}sp{it}, align 4\n"
        )
        if not pred and (off + max_wg <= n_sc):
            ls.append(body)
        else:
            cmp_lhs = f"%{tag}ic{it}"
            lim = ext if pred else str(n_sc)
            ls.append(
                f"  {cmp_lhs} = add nuw i32 %tid, {off}\n  %{tag}ok{it} = icmp ult i32 {cmp_lhs}, {lim}\n"
                f"  br i1 %{tag}ok{it}, label %l{tag}_{it}, label %c{tag}_{it}\nl{tag}_{it}:\n{body}  br label %c{tag}_{it}\nc{tag}_{it}:\n"
            )
    return "".join(ls)


def _emit_sparse_tok_preload(n_tok: int, tok_buf: str, sm_tok: str, row0: str, ext_m: str, max_wg: int) -> str:
    ls: List[str] = []
    for it in range((n_tok + max_wg - 1) // max_wg):
        off = it * max_wg
        ls.append(
            f"  %tk_i{it} = add nuw i32 %tid, {off}\n  %tk_lim{it} = icmp ult i32 %tk_i{it}, {n_tok}\n"
            f"  br i1 %tk_lim{it}, label %tk_w{it}, label %tk_dn{it}\ntk_w{it}:\n"
            f"  %tk_ok{it} = icmp ult i32 %tk_i{it}, {ext_m}\n  %tk_slot{it} = add nuw i32 {row0}, %tk_i{it}\n"
            f"  %tk_s64_{it} = zext i32 %tk_slot{it} to i64\n  %tk_l64_{it} = zext i32 %tk_i{it} to i64\n"
            f"  %tk_dp{it} = getelementptr inbounds [{n_tok} x i32], [{n_tok} x i32] addrspace(3)* {sm_tok}, i64 0, i64 %tk_l64_{it}\n"
            f"  br i1 %tk_ok{it}, label %tk_ld{it}, label %tk_zr{it}\ntk_ld{it}:\n"
            f"  %tk_gp{it} = getelementptr inbounds i32, i32 addrspace(1)* {tok_buf}, i64 %tk_s64_{it}\n"
            f"  %tk_v{it} = load i32, i32 addrspace(1)* %tk_gp{it}, align 4\n"
            f"  store i32 %tk_v{it}, i32 addrspace(3)* %tk_dp{it}, align 4\n  br label %tk_dn{it}\ntk_zr{it}:\n"
            f"  store i32 0, i32 addrspace(3)* %tk_dp{it}, align 4\n  br label %tk_dn{it}\ntk_dn{it}:\n"
        )
    return "".join(ls) + "  call void @air.wg.barrier(i32 2, i32 1) #15\n"


def _emit_sparse_a_gather_ir(
    BM: int, a_bk: int, max_wg: int, a_buf: str, a_stride: int, a_k_off: int,
    k0_i64: str, sm_tok: str, n_tok: int, sm_a_ptr: str, ext_m: str, is_bf16: bool, pfx: str,
) -> str:
    """Branchless coalesced TG-SRAM gather of ``BM x a_bk`` tile from ``a_buf[sm_tok[r], k0 + c]``."""
    el_ty, zero_v, al = ("bfloat", "0xR0000", 2) if is_bf16 else ("i8", "0", 1)
    tot = BM * a_bk
    bk_sh = _log2_exact(a_bk) if (a_bk > 0 and (a_bk & (a_bk - 1)) == 0) else -1
    k_base = f"  %{pfx}_kb = add nuw i64 {k0_i64}, {a_k_off}\n" if a_k_off > 0 else f"  %{pfx}_kb = add nuw i64 {k0_i64}, 0\n"
    lines: List[str] = [k_base, f"  br label %{pfx}_hdr\n{pfx}_hdr:\n"]
    lines.append(f"  %{pfx}_idx = phi i32 [ %tid, %{{PREV}} ], [ %{pfx}_nx, %{pfx}_body ]\n")
    lines.append(f"  %{pfx}_dn = icmp uge i32 %{pfx}_idx, {tot}\n  br i1 %{pfx}_dn, label %{pfx}_done, label %{pfx}_body\n{pfx}_body:\n")
    if bk_sh >= 0:
        lines.append(f"  %{pfx}_r = lshr i32 %{pfx}_idx, {bk_sh}\n  %{pfx}_c = and i32 %{pfx}_idx, {a_bk - 1}\n")
    else:
        lines.append(f"  %{pfx}_r = udiv i32 %{pfx}_idx, {a_bk}\n  %{pfx}_c = urem i32 %{pfx}_idx, {a_bk}\n")
    lines.append(
        f"  %{pfx}_r64 = zext i32 %{pfx}_r to i64\n  %{pfx}_c64 = zext i32 %{pfx}_c to i64\n"
        f"  %{pfx}_tkp = getelementptr inbounds [{n_tok} x i32], [{n_tok} x i32] addrspace(3)* {sm_tok}, i64 0, i64 %{pfx}_r64\n"
        f"  %{pfx}_tok = load i32, i32 addrspace(3)* %{pfx}_tkp, align 4\n"
        f"  %{pfx}_t64 = zext i32 %{pfx}_tok to i64\n  %{pfx}_ro = mul nuw i64 %{pfx}_t64, {a_stride}\n"
        f"  %{pfx}_ko = add nuw i64 %{pfx}_kb, %{pfx}_c64\n  %{pfx}_so = add nuw i64 %{pfx}_ro, %{pfx}_ko\n"
        f"  %{pfx}_sp = getelementptr inbounds {el_ty}, {el_ty} addrspace(1)* {a_buf}, i64 %{pfx}_so\n"
        f"  %{pfx}_raw = load {el_ty}, {el_ty} addrspace(1)* %{pfx}_sp, align {al}\n"
        f"  %{pfx}_rok = icmp ult i32 %{pfx}_r, {ext_m}\n"
        f"  %{pfx}_val = select i1 %{pfx}_rok, {el_ty} %{pfx}_raw, {el_ty} {zero_v}\n"
        f"  %{pfx}_d64 = zext i32 %{pfx}_idx to i64\n"
        f"  %{pfx}_dp = getelementptr inbounds {el_ty}, {el_ty} addrspace(3)* {sm_a_ptr}, i64 %{pfx}_d64\n"
        f"  store {el_ty} %{pfx}_val, {el_ty} addrspace(3)* %{pfx}_dp, align {al}\n"
        f"  %{pfx}_nx = add nuw i32 %{pfx}_idx, {max_wg}\n  br label %{pfx}_hdr\n{pfx}_done:\n"
    )
    return "".join(lines)


def _emit_radix_extract_ir(ci_var: str, pack_mode: tuple[int, int], base_a: int, base_w: int, pfx: str) -> str:
    """Stage 4 helper: exact parametric Horner register mixed-radix extraction for arbitrary ``(r_a, r_w, B_a, B_w)``."""
    def _rdiv_rem(src: str, base: int, q_var: str, r_var: str, tag: str) -> str:
        b = int(base)
        half = b // 2
        return (
            f"  %{tag}_q = sdiv i32 {src}, {b}\n"
            f"  %{tag}_rem = srem i32 {src}, {b}\n"
            f"  %{tag}_up = icmp sgt i32 %{tag}_rem, {half}\n"
            f"  %{tag}_down = icmp slt i32 %{tag}_rem, {-half}\n"
            f"  %{tag}_inc = zext i1 %{tag}_up to i32\n"
            f"  %{tag}_dec = sext i1 %{tag}_down to i32\n"
            f"  %{tag}_adj = add i32 %{tag}_inc, %{tag}_dec\n"
            f"  {q_var} = add i32 %{tag}_q, %{tag}_adj\n"
            f"  %{tag}_s = mul i32 %{tag}_adj, {b}\n"
            f"  {r_var} = sub i32 %{tag}_rem, %{tag}_s\n"
        )
    ra, rw = pack_mode
    places = sorted((base_a**u * base_w**v, u, v) for u in range(ra) for v in range(rw))
    lines: List[str] = []
    cur = ci_var
    for place, u, v in reversed(places):
        digit = f"%{pfx}s{u if ra > 1 else ''}{v}"
        if place == 1:
            lines.append(f"  {digit} = add nsw i32 {cur}, 0\n")
        else:
            tag = f"{pfx}radix{u}_{v}"
            rem = f"%{tag}_r"
            lines.append(_rdiv_rem(cur, place, digit, rem, tag))
            cur = rem
    return "".join(lines)


def _emit_nax_pipelined_tg_strata(
    name: str, eff_strata: Sequence[Tuple[int, int, Any, str]], *,
    N: int, BN: int, nsg: int, eff_bk: int, target_atom: ExecCodomain,
    sb0_ptr: str, sb1_ptr: str, a_buf: str, a_stride: int, ext_m: str, tc_a: int, tc_b: int,
    lut_budget: int, done_lbl: str = "bulk_done", ext_n: Optional[str] = None,
    sm_invsw: str = "", a_gather_fn: Optional[Callable[[str, str, str, str], str]] = None,
    split_k: int = 1, a_col_stride: int = 1,
) -> Tuple[List[str], List[str], List[str], int]:
    """Unified software-pipelined ping-pong TG-SRAM ``CodecMicroProgram`` loader + NAX MMA for all codecs (``i8`` and ``bf16``)."""
    from .codec_micro_ir import CombineStrataOp, ScaleApplyOp, _micro_has_cross_lane_ops, _micro_needs_i8_blk_scale, emit_codec_air_ssa

    is_i8 = target_atom == ExecCodomain.I8
    el_ty, vec_ty, el_align, mma_op = (
        ("i8", "<2 x i8>", 2, _NAX_TGTG_RUN_I8 if a_gather_fn is not None else _NAX_TG_RUN_I8)
        if is_i8 else
        ("bfloat", "<2 x bfloat>", 4, _NAX_TGTG_RUN_BF16 if a_gather_fn is not None else _NAX_TG_RUN_BF16)
    )
    bk_sh, sub_blks = _log2_exact(eff_bk), eff_bk // 64
    sub_sh, n_units = _log2_exact(sub_blks), BN * sub_blks
    ext_n_v = ext_n if ext_n is not None else str(BN)
    stratum_blocks: List[str] = []
    tg_lut_globals: List[str] = []
    tg_lut_preload: List[str] = []
    lut_seq = used_lut = 0
    for si, (k_start, k_len, micro, wpfx) in enumerate(eff_strata):
        n_ksteps, nkb = k_len // eff_bk, k_len // 64
        next_lbl = f"s{si + 1}_pre" if si + 1 < len(eff_strata) else done_lbl
        uses_blk_sc = is_i8 and bool(sm_invsw) and _micro_needs_i8_blk_scale(micro)
        tg_lut_map: Dict[str, str] = {}
        stream_specs: List[Tuple[Any, str, str, int]] = []
        for sp in micro.inputs:
            if sp.is_scalar or (is_i8 and (sp.role == StreamRole.ROW_SCALE or (sp.role == StreamRole.SCALE and sp.dtype != BufferDtype.U8 and not uses_blk_sc))):
                continue
            if is_i8 and sp.role == StreamRole.LUT:
                ir_ty, eb = "i8", 1
                n_el = 16 if (sp.dtype == BufferDtype.F32 and int(sp.block_bytes) == 64) else max(1, int(sp.block_bytes))
                bb_eff = n_el
            else:
                _mty, ir_ty, eb = _AIR_DT_MAP.get(sp.dtype, ("u8", "i8", 1))
                n_el, bb_eff = max(1, int(sp.block_bytes) // eb), int(sp.block_bytes)
            anm = f"{wpfx}{sp.name}"
            if sp.role == StreamRole.LUT and ir_ty in ("float", "i8") and 0 < bb_eff and (used_lut + bb_eff) <= lut_budget:
                sm_l, tg_p = f"@{name}_lut_{lut_seq}", f"%tg_lut_p_{lut_seq}"
                tg_lut_globals.append(f"{sm_l} = internal addrspace(3) global [{n_el} x {ir_ty}] undef, align 16")
                tg_lut_preload.append(_emit_tg_lut_preload(n_el, ir_ty, eb, f"%{anm}", sm_l, nsg * 32, str(lut_seq)) + f"  {tg_p} = getelementptr inbounds [{n_el} x {ir_ty}], [{n_el} x {ir_ty}] addrspace(3)* {sm_l}, i64 0, i64 0\n")
                tg_lut_map[sp.name] = tg_p
                used_lut += bb_eff
                lut_seq += 1
                stream_specs.append((sp, anm, ir_ty, eb))
            else:
                stream_specs.append((sp, anm, ir_ty, eb))

        def _emit_unit_body(u_var: str, kb0_var: str, sb_dst: str, utag: str, *, need_inb: bool, done_target: str) -> str:
            gep_lines: List[str] = []
            buf_map: Dict[str, str] = {}
            buf_types: Dict[str, str] = {}
            for sp, anm, ir_ty, eb in stream_specs:
                if sp.name in tg_lut_map:
                    buf_types[sp.name] = ir_ty
                    continue
                if sp.role == StreamRole.ROW_SCALE:
                    gep_lines.append(f"  %{utag}_p_{sp.name} = getelementptr inbounds {ir_ty}, {ir_ty} addrspace(1)* %{anm}, i64 %{utag}_nr64")
                elif sp.role == StreamRole.DIAG:
                    gep_lines.append(
                        f"  %{utag}_{sp.name}_o = shl nuw i64 %{utag}_kb64, 6\n"
                        f"  %{utag}_p_{sp.name} = getelementptr inbounds {ir_ty}, {ir_ty} addrspace(1)* %{anm}, i64 %{utag}_{sp.name}_o"
                    )
                elif sp.role in (StreamRole.LUT, StreamRole.GLOBAL_SCALE):
                    gep_lines.append(f"  %{utag}_p_{sp.name} = getelementptr inbounds {ir_ty}, {ir_ty} addrspace(1)* %{anm}, i64 0")
                elif int(getattr(sp, "row_pack_stride", 1)) > 1:
                    rps = int(sp.row_pack_stride)
                    gep_lines.append(
                        f"  %{utag}_{sp.name}_nrp = udiv i64 %{utag}_nr64, {rps}\n"
                        f"  %{utag}_{sp.name}_rbp = mul nuw i64 %{utag}_{sp.name}_nrp, {nkb}\n"
                        f"  %{utag}_{sp.name}_fbp = add nuw i64 %{utag}_{sp.name}_rbp, %{utag}_kb64\n"
                        f"  %{utag}_{sp.name}_o = mul nuw i64 %{utag}_{sp.name}_fbp, {max(1, int(sp.block_bytes) // eb)}\n"
                        f"  %{utag}_p_{sp.name} = getelementptr inbounds {ir_ty}, {ir_ty} addrspace(1)* %{anm}, i64 %{utag}_{sp.name}_o"
                    )
                else:
                    gep_lines.append(f"  %{utag}_{sp.name}_o = mul nuw i64 %{utag}_fb, {max(1, int(sp.block_bytes) // eb)}\n  %{utag}_p_{sp.name} = getelementptr inbounds {ir_ty}, {ir_ty} addrspace(1)* %{anm}, i64 %{utag}_{sp.name}_o")
                buf_map[sp.name], buf_types[sp.name] = f"%{utag}_p_{sp.name}", ir_ty
            inv_var = f"%{utag}_invr" if uses_blk_sc else None
            inv_ld = (
                f"  %{utag}_rl64 = zext i32 %{utag}_rloc to i64\n"
                f"  %{utag}_invp = getelementptr inbounds [{BN} x float], [{BN} x float] addrspace(3)* {sm_invsw}, i64 0, i64 %{utag}_rl64\n"
                f"  %{utag}_invr = load float, float addrspace(3)* %{utag}_invp, align 4\n"
            ) if uses_blk_sc else ""
            ssa_txt = emit_codec_air_ssa(
                micro, prefix=f"{utag}_d", tg_lut_bufs=tg_lut_map, target_atom=(ExecCodomain.I8 if is_i8 else ExecCodomain.BF16),
                defer_row_scale=is_i8, defer_blk_scale=(is_i8 and not uses_blk_sc), buf_map=buf_map, buf_types=buf_types,
                inv_row_scale_var=inv_var, row_var=f"%{utag}_nrow",
            )
            pack_store = (
                f"  %{utag}_v0 = insertelement <2 x i8> undef, i8 %{utag}_d_out_i8a, i64 0\n  %{utag}_v1 = insertelement <2 x i8> %{utag}_v0, i8 %{utag}_d_out_i8b, i64 1\n"
                f"  store <2 x i8> %{utag}_v1, <2 x i8> addrspace(3)* %{utag}_sbvp, align 2\n"
                if is_i8 else
                f"  %{utag}_bfa = fptrunc float %{utag}_d_out_a to bfloat\n  %{utag}_bfb = fptrunc float %{utag}_d_out_b to bfloat\n"
                f"  %{utag}_v0 = insertelement <2 x bfloat> undef, bfloat %{utag}_bfa, i64 0\n  %{utag}_v1 = insertelement <2 x bfloat> %{utag}_v0, bfloat %{utag}_bfb, i64 1\n"
                f"  store <2 x bfloat> %{utag}_v1, <2 x bfloat> addrspace(3)* %{utag}_sbvp, align 4\n"
            )
            row_sub_ir = (
                f"  %{utag}_rloc = lshr i32 {u_var}, {sub_sh}\n  %{utag}_sub = and i32 {u_var}, {sub_blks - 1}\n  %{utag}_sub64 = shl nuw i32 %{utag}_sub, 6\n  %{utag}_scol = or i32 %{utag}_sub64, %lane2\n"
                if sub_blks > 1 else
                f"  %{utag}_rloc = add nuw i32 {u_var}, 0\n  %{utag}_sub = add nuw i32 0, 0\n  %{utag}_scol = add nuw i32 %lane2, 0\n"
            )
            addr_ir = (
                f"{row_sub_ir}"
                f"  %{utag}_sbr = shl nuw i32 %{utag}_rloc, {bk_sh}\n  %{utag}_sbo32 = or i32 %{utag}_sbr, %{utag}_scol\n"
                f"  %{utag}_sbo = zext i32 %{utag}_sbo32 to i64\n"
                f"  %{utag}_sbp = getelementptr inbounds {el_ty}, {el_ty} addrspace(3)* {sb_dst}, i64 %{utag}_sbo\n"
                f"  %{utag}_sbvp = bitcast {el_ty} addrspace(3)* %{utag}_sbp to {vec_ty} addrspace(3)*\n"
            )
            dec_core = (
                f"  %{utag}_nrow = add nuw i32 %col0, %{utag}_rloc\n  %{utag}_nr64 = zext i32 %{utag}_nrow to i64\n"
                f"  %{utag}_rb = mul nuw i64 %{utag}_nr64, {nkb}\n  %{utag}_kb = add nuw i32 {kb0_var}, %{utag}_sub\n"
                f"  %{utag}_kb64 = zext i32 %{utag}_kb to i64\n  %{utag}_fb = add nuw i64 %{utag}_rb, %{utag}_kb64\n"
                f"{inv_ld}{chr(10).join(gep_lines)}\n{ssa_txt.rstrip()}\n{pack_store}"
            )
            if not need_inb:
                return addr_ir + dec_core + (f"  br label %{done_target}\n" if done_target else "")
            return (
                addr_ir
                + f"  %{utag}_inb = icmp ult i32 %{utag}_rloc, {ext_n_v}\n  br i1 %{utag}_inb, label %{utag}_dec, label %{utag}_zr\n"
                + f"{utag}_dec:\n{dec_core}  br label %{done_target}\n"
                + f"{utag}_zr:\n  store {vec_ty} zeroinitializer, {vec_ty} addrspace(3)* %{utag}_sbvp, align {el_align}\n  br label %{done_target}\n"
            )

        is_exact_n = (ext_n_v == str(BN)) and ((n_units % nsg) == 0)
        n_unroll = (n_units + nsg - 1) // nsg
        do_unroll = is_exact_n and (n_unroll <= 32) and (not uses_blk_sc) and (not _micro_has_cross_lane_ops(micro)) and (not any(isinstance(op, CombineStrataOp) for op in micro.ops))

        def _emit_tile_decode(ks_v: str, sb_dst: str, tag: str, prev_lbl: str, out_lbl: str) -> str:
            kb0_ir = (f"  %{tag}_kb0 = shl nuw i32 {ks_v}, {sub_sh}\n" if sub_blks > 1 else f"  %{tag}_kb0 = add nuw i32 {ks_v}, 0\n") if ks_v != "0" else f"  %{tag}_kb0 = add nuw i32 0, 0\n"
            if do_unroll:
                parts: List[str] = [kb0_ir]
                for it in range(n_unroll):
                    u_v = "%sg" if it == 0 else f"%{tag}_u{it}"
                    if it > 0:
                        parts.append(f"  {u_v} = add nuw i32 %sg, {it * nsg}\n")
                    parts.append(_emit_unit_body(u_v, f"%{tag}_kb0", sb_dst, f"{tag}_i{it}", need_inb=False, done_target=""))
                parts.append(f"  br label %{out_lbl}\n")
                return "".join(parts)
            return (
                f"{kb0_ir}  br label %{tag}_uh\n{tag}_uh:\n"
                f"  %{tag}_u = phi i32 [ %sg, %{prev_lbl} ], [ %{tag}_un, %{tag}_ul ]\n"
                f"  %{tag}_ud = icmp uge i32 %{tag}_u, {n_units}\n  br i1 %{tag}_ud, label %{out_lbl}, label %{tag}_ub\n"
                f"{tag}_ub:\n"
                + _emit_unit_body(f"%{tag}_u", f"%{tag}_kb0", sb_dst, tag, need_inb=(not is_exact_n), done_target=f"{tag}_ul")
                + f"{tag}_ul:\n  %{tag}_un = add nuw i32 %{tag}_u, {nsg}\n  br label %{tag}_uh\n"
            )

        def _emit_a_init(koff_v: str, pfx_a: str, sma_ptr: str = "%sma0_i8") -> str:
            if a_gather_fn is not None:
                return _ct_tensor_init("local", "%tA", sma_ptr, "%eA_p", "%sA_p", tc_a) + "\n"
            k_step_ir = f"  %{pfx_a}_ksc = mul nuw i64 {koff_v}, {int(a_col_stride)}\n" if int(a_col_stride) != 1 else ""
            k_step_v = f"%{pfx_a}_ksc" if int(a_col_stride) != 1 else koff_v
            gep_a = (
                f"{k_step_ir}  %{pfx_a}_xoff = add nuw i64 %alo_row_base, {k_step_v}\n  %{pfx_a}_xi8 = getelementptr inbounds i8, i8 addrspace(1)* {a_buf}, i64 %{pfx_a}_xoff\n"
                if is_i8 else
                f"{k_step_ir}  %{pfx_a}_xoff = add nuw i64 %alo_row_base, {k_step_v}\n  %{pfx_a}_xptr = getelementptr inbounds bfloat, bfloat addrspace(1)* {a_buf}, i64 %{pfx_a}_xoff\n  %{pfx_a}_xi8 = bitcast bfloat addrspace(1)* %{pfx_a}_xptr to i8 addrspace(1)*\n"
            )
            return gep_a + _ct_tensor_init("global", "%tA", f"%{pfx_a}_xi8", "%eA_p", "%sA_p", tc_a) + "\n"

        pre_bar = "  call void @air.wg.barrier(i32 2, i32 1) #15\n" if si > 0 else ""
        sk_i = max(1, int(split_k))
        if sk_i > 1:
            if (n_ksteps % sk_i) != 0 or (n_ksteps // sk_i) < 1:
                raise ValueError(f"_emit_nax_pipelined_tg_strata({name!r}): n_ksteps={n_ksteps} not divisible by split_k={sk_i}")
            s_ksteps = n_ksteps // sk_i
            ks0_ir = f"  %s{si}_ks0 = mul nuw i32 %gz, {s_ksteps}\n  %s{si}_ks_end = add nuw i32 %s{si}_ks0, {s_ksteps}\n"
            ks0_v, ks_end_v = f"%s{si}_ks0", f"%s{si}_ks_end"
            k0_a_ir = (
                f"  %s{si}_ks0_64 = zext i32 %s{si}_ks0 to i64\n"
                f"  %s{si}_k0_col = shl nuw i64 %s{si}_ks0_64, {bk_sh}\n"
                + (f"  %s{si}_k0_off = add nuw i64 %s{si}_k0_col, {k_start}\n" if k_start > 0 else f"  %s{si}_k0_off = add nuw i64 %s{si}_k0_col, 0\n")
            )
            k0_a_v = f"%s{si}_k0_off"
            par_ir = f"  %s{si}_rel = sub nuw i32 %s{si}_ks, %s{si}_ks0\n  %s{si}_par = and i32 %s{si}_rel, 1\n"
        else:
            s_ksteps = n_ksteps
            ks0_ir, ks0_v, ks_end_v, k0_a_ir, k0_a_v = "", "0", str(n_ksteps), "", str(k_start)
            par_ir = f"  %s{si}_par = and i32 %s{si}_ks, 1\n"
        if s_ksteps == 1:
            ag_p = (a_gather_fn(k0_a_v, "%sma0_el", f"s{si}_ag0", f"s{si}_pbar") if a_gather_fn is not None else "")
            stratum_blocks.append(
                f"s{si}_pre:\n{pre_bar}{ks0_ir}"
                + _emit_tile_decode(ks0_v, sb0_ptr, f"s{si}_p", f"s{si}_pre", f"s{si}_pbar")
                + f"s{si}_pbar:\n{k0_a_ir}{ag_p}  call void @air.wg.barrier(i32 2, i32 1) #15\n"
                + _emit_a_init(k0_a_v, f"s{si}_a0", "%sma0_i8")
                + f"{_ct_run(mma_op, '%desc', '%tA_raw', '%tB_raw', '%c_base', '%nt')}\n"
                + f"  br label %{next_lbl}"
            )
        else:
            ag_p = (a_gather_fn(k0_a_v, "%sma0_el", f"s{si}_agp", f"s{si}_pbar") if a_gather_fn is not None else "")
            pbar_exit = f"s{si}_agp_done" if a_gather_fn is not None else f"s{si}_pbar"
            ag_nxt = (
                f"  %s{si}_sma_nxt = select i1 %s{si}_is0, {el_ty} addrspace(3)* %sma1_el, {el_ty} addrspace(3)* %sma0_el\n"
                + a_gather_fn(f"%s{si}_koff_n", f"%s{si}_sma_nxt", f"s{si}_agn", f"s{si}_ag_in")
            ) if a_gather_fn is not None else ""
            ag_tgt = f"s{si}_ag_in" if a_gather_fn is not None else f"s{si}_kl"
            stratum_blocks.append(
                f"s{si}_pre:\n{pre_bar}{ks0_ir}"
                + _emit_tile_decode(ks0_v, sb0_ptr, f"s{si}_p", f"s{si}_pre", f"s{si}_pbar")
                + f"s{si}_pbar:\n{k0_a_ir}{ag_p}  call void @air.wg.barrier(i32 2, i32 1) #15\n  br label %s{si}_kh\n"
                + f"s{si}_kh:\n  %s{si}_ks = phi i32 [ {ks0_v}, %{pbar_exit} ], [ %s{si}_ks_n, %s{si}_kl ]\n"
                + f"{par_ir}  %s{si}_is0 = icmp eq i32 %s{si}_par, 0\n"
                + f"  %s{si}_k64 = zext i32 %s{si}_ks to i64\n  %s{si}_kcol = shl nuw i64 %s{si}_k64, {bk_sh}\n"
                + (f"  %s{si}_koff = add nuw i64 %s{si}_kcol, {k_start}\n" if k_start > 0 else f"  %s{si}_koff = add nuw i64 %s{si}_kcol, 0\n")
                + f"  %s{si}_ks_n = add nuw i32 %s{si}_ks, 1\n  %s{si}_has_n = icmp ult i32 %s{si}_ks_n, {ks_end_v}\n"
                + ("" if a_gather_fn is not None else _emit_a_init(f"%s{si}_koff", f"s{si}_ak"))
                + f"  br i1 %s{si}_is0, label %s{si}_m0, label %s{si}_m1\n"
                + f"s{si}_m0:\n"
                + (_emit_a_init(f"%s{si}_koff", f"s{si}_a0", "%sma0_i8") if a_gather_fn is not None else "")
                + f"{_ct_run(mma_op, '%desc', '%tA_raw', '%tB_raw', '%c_base', '%nt')}\n  br i1 %s{si}_has_n, label %s{si}_d1, label %{next_lbl}\n"
                + f"s{si}_d1:\n"
                + _emit_tile_decode(f"%s{si}_ks_n", sb1_ptr, f"s{si}_l1", f"s{si}_d1", ag_tgt)
                + f"s{si}_m1:\n"
                + (_emit_a_init(f"%s{si}_koff", f"s{si}_a1", "%sma1_i8") if a_gather_fn is not None else "")
                + f"{_ct_run(mma_op, '%desc', '%tA_raw', '%tB1_raw', '%c_base', '%nt')}\n  br i1 %s{si}_has_n, label %s{si}_d0, label %{next_lbl}\n"
                + f"s{si}_d0:\n"
                + _emit_tile_decode(f"%s{si}_ks_n", sb0_ptr, f"s{si}_l0", f"s{si}_d0", ag_tgt)
                + (
                    f"s{si}_ag_in:\n  %s{si}_kn64 = zext i32 %s{si}_ks_n to i64\n  %s{si}_kcn = shl nuw i64 %s{si}_kn64, {bk_sh}\n"
                    + (f"  %s{si}_koff_n = add nuw i64 %s{si}_kcn, {k_start}\n" if k_start > 0 else f"  %s{si}_koff_n = add nuw i64 %s{si}_kcn, 0\n")
                    + ag_nxt + f"  br label %s{si}_kl\n"
                    if a_gather_fn is not None else ""
                )
                + f"s{si}_kl:\n  call void @air.wg.barrier(i32 2, i32 1) #15\n  br label %s{si}_kh"
            )
    return stratum_blocks, tg_lut_globals, tg_lut_preload, used_lut


def _emit_nax_publish_stage(
    *, pub_mode: bool, accum_out: bool, vec_pub: bool, publish_wire_codec: CodecExpr,
    LM: int, LN: int, N: int, nsg: int, ext_m: Any, ext_n: Any, pred: bool,
    out_buf: str, sm_pub_ptr: str, strided_f32: bool, row_base: str, col_base: str,
    use_coop_store: bool, ct_d: _CtCfg, tY_init: str, sync_contract: Any,
    strip_axis: str = "row", M_rows: int = 1, coherent_out: bool = False, coherent_out_volatile: bool = True,
    qgrp_var: str | None = None,
) -> str:
    """Stage 6 helper: ``store_dv_b16`` | TG-coalesced ``i64`` ``system_coherent`` | ``publish_wire_codec`` hook."""
    strip_tg_var = "%gy" if strip_axis == "col" else "%gx"
    if pub_mode and not accum_out:
        if vec_pub and publish_wire_codec != ATOM_WIRE_BF16:
            from .metal_direct_ring import _emit_pub_had_flush_ir
            return _emit_pub_had_flush_ir(
                LM, LN, N, nsg * 32, publish_wire_codec, sm_pub_ptr, out_buf,
                pfx="nc_wc", row_base=row_base, col_base=col_base,
                sync_contract=sync_contract, ext_m=ext_m, ext_n=ext_n, pred=pred,
                strided_f32=strided_f32, row_tg_var=strip_tg_var, out_buf_ty="bfloat",
                emit_pub_epilogue=True, strip_axis=strip_axis, M_rows=M_rows,
                qgrp_var=qgrp_var,
            )
        flush_ir = _emit_vec_pub_flush_ir(LM, LN, N, nsg * 32, ext_m, ext_n, pred, out_buf, sm_base_ptr=sm_pub_ptr, strided_f32=strided_f32, pfx="nc_vp", row_base=row_base, col_base=col_base, strip_axis=strip_axis, M_rows=M_rows) if vec_pub else ""
        return flush_ir + _emit_air_pub_epilogue_ir(strip_tg_var, pfx="ncpub", sync_contract=sync_contract, qgrp_var=qgrp_var)
    if coherent_out and not accum_out:
        return _emit_vec_pub_flush_ir(LM, LN, N, nsg * 32, ext_m, ext_n, pred, out_buf, sm_base_ptr=sm_pub_ptr, strided_f32=strided_f32, pfx="nc_vp", row_base=row_base, col_base=col_base, strip_axis="row", M_rows=M_rows, coh_volatile=coherent_out_volatile) if vec_pub else ""
    return f"{tY_init}{ct_d.store_dv_b16('%d_raw', '%tY_raw', '%nt')}\n" if use_coop_store else ""


def _check_plan_tile(fn: str, plan: Any, BM: int, BN: int, nsg: int, split: Optional[int] = None) -> None:
    if plan is None:
        return
    if int(plan.bm) != BM or int(plan.bn) != BN or int(plan.num_subgroups) != nsg or (split is not None and int(plan.split_factor) != split):
        exp = f"({BM},{BN},nsg={nsg}" + (f",split={split})" if split is not None else ")")
        got = f"({plan.bm},{plan.bn},nsg={plan.num_subgroups}" + (f",split={plan.split_factor})" if split is not None else ")")
        raise ValueError(f"{fn} tile mismatch: explicit={exp} vs plan={got}")


# ---------------------------------------------------------------------------
# 3. AirModuleBuilder: Pure LLVM/AIR64 Writer + NAX/Softmax/Mixed-Stratum Kernels
# ---------------------------------------------------------------------------


class AirModuleBuilder:
    """Builds a standalone Apple AIR LLVM IR module for a specific ``AirCapability``."""

    def __init__(self, cap: AirCapability, module_name: str = "mesh_direct_air"):
        self.cap = cap
        self.module_name = module_name
        self._bodies: List[str] = []
        self._specs: List[AirKernelSpec] = []
        self._seen: set[str] = set()
        self._spec_by_name: Dict[str, AirKernelSpec] = {}
        self._extra_md_defs: List[str] = []

    def add_metadata_defs(self, defs: Sequence[str]) -> None:
        self._extra_md_defs.extend(defs)

    @property
    def specs(self) -> List[AirKernelSpec]:
        return list(self._specs)

    def _register(self, spec: AirKernelSpec, ir: str) -> AirKernelSpec:
        if spec.name not in self._seen:
            spec_ir = replace(spec, air_ir=ir)
            self._seen.add(spec.name)
            self._specs.append(spec_ir)
            self._bodies.append(ir)
            self._spec_by_name[spec.name] = spec_ir
            return spec_ir
        return self._spec_by_name[spec.name]

    def emit_nax_composed_gemm(
        self, name: str, K: int, N: int, BM: int, BN: int, *,
        atom_a: str = "bf16", atom_b: str = "bf16",
        weight_micro: Any = None,
        strata: Optional[Sequence[Tuple[int, int, Any, str]]] = None,
        k_hi: int = 0, nsg: int = 4, bk_step: Optional[int] = None,
        pack_mode: tuple[int, int] = (1, 1), base_a: int = 1, base_w: int = 64, K_win: Optional[int] = None,
        accum_out: bool = False, M_exact: Optional[int] = None, has_softcap: bool = False,
        n_col_offset: int = 0, epilogue_spec: Any = None, scale_const: Optional[float] = None,
        pub_mode: bool = False, publish_wire_codec: CodecExpr = ATOM_WIRE_BF16, sync_contract: Any = None,
        publish_strip_axis: str = "row",
        trans_a: bool = False, trans_b: bool = True,
        a_hi_stride: Optional[int] = None, a_lo_stride: Optional[int] = None, a_lo_k_offset: Optional[int] = None,
        sram_budget_bytes: Optional[int] = None, lut_budget_bytes: Optional[int] = None, alias_sm: Optional[bool] = None,
        plan: Any = None, spec_kind: Optional[str] = None, group_dim: int = 2,
        buf_names: Optional[Dict[str, str]] = None, use_coop_store: Optional[bool] = None,
        skip_mask_block: int = 0,
        sparse_tiles: bool = False, sparse_gather_a: bool = False, sparse_n_stride: Optional[int] = None,
        mr_strata: Optional[Sequence[Tuple[int, int, str, str, int, int, Optional[int], str]]] = None,
        codebook_cfg: Optional[Tuple[int, int]] = None,
        ozaki_cfg: Optional[OzakiLayout] = None,
        transducer_spec: Any = None, simd_width: Optional[int] = None, output_float: bool = False,
        mr_unsigned: bool = False, mr_radix: RadixSpec | None = None,
        mr_stratum_radices: Sequence[RadixSpec] = (),
        out_radix_pack: Tuple[int, int] = (1, 1),
        coherent_out: bool = False,
        coherent_out_volatile: bool = True,
        split_k: int = 1,
        layout_a: Any = None,
        layout_b: Any = None,
        layout_o: Any = None,
        cta_traversal: Any = None,
        fission_epochs: int = 1,
        fission_m_bounds: Sequence[Tuple[int, int]] = (),
        quotient_gm: int = 1,
        quotient_gn: int = 1,
        quotient_m_extents: Sequence[int] = (),
        quotient_n_extents: Sequence[int] = (),
        cacheline_bytes: int = 0,
    ) -> AirKernelSpec:
        """Single parametric NAX GEMM transducer (direct HW MMA, CodecMicroIR TG, MR, codebook-space, & Ozaki CRT)."""
        from .codec_micro_ir import ScaleApplyOp, _micro_needs_i8_blk_scale, compute_apple_nax_sram_layout

        if transducer_spec is not None:
            from .air_stratum_gemm import emit_stratum_gemm
            _check_plan_tile("emit_stratum_gemm", plan, BM, BN, nsg, split=1)
            return emit_stratum_gemm(self, name, transducer_spec, M_exact, N, BM, BN, nsg,
                                     epilogue_spec, sram_budget_bytes, simd_width, accum_out, scale_const,
                                     layout_o, coherent_out, coherent_out_volatile, cta_traversal, output_float,
                                     plan.bk if plan is not None else None, cacheline_bytes)

        sk = max(1, int(split_k))
        is_sk = sk > 1
        if is_sk:
            if M_exact is None:
                raise ValueError(f"emit_nax_composed_gemm({name!r}): split_k={sk} requires M_exact")
            group_dim = 3
            pub_mode = False
            coherent_out = False
            accum_out = False
            use_coop_store = False
            epilogue_spec = None
            has_softcap = False

        if codebook_cfg is not None:
            S, G = int(codebook_cfg[0]), int(codebook_cfg[1])
            if S not in (16, 32, 64, 128, 256) or G not in (4, 8, 16, 32, 64) or (K % G) != 0:
                raise ValueError(f"Unsupported codebook geometry K={K}, S={S}, G={G}")
            if BM not in (16, 32, 64) or BN not in (32, 64, 128, 256, 512) or nsg not in (2, 4):
                raise ValueError(f"Unsupported codebook tile BM={BM}, BN={BN}, nsg={nsg}")
            max_wg = nsg * 32
            if (BM * BN) % max_wg != 0:
                raise ValueError(f"BM*BN={BM * BN} must be divisible by max_wg={max_wg}")
            n_groups, smb = K // G, int(skip_mask_block)
            if smb < 0 or (smb > 0 and ((smb & (smb - 1)) != 0 or (K % smb) != 0)):
                raise ValueError(f"Invalid skip_mask_block={smb} for K={K}")
            sram_need = BM * S * 4
            if sram_budget_bytes is not None and sram_need > int(sram_budget_bytes):
                raise ValueError(f"Codebook TG-SRAM ({sram_need} B for BM={BM}xS={S}) exceeds sram_budget_bytes={sram_budget_bytes}")
            cb_args_l: List[Tuple[str, str, str]] = [("buf_r", "bfloat", "X"), ("buf_r", "bfloat", "C"), ("buf_r", "u8", "P"), ("buf_r", "float", "sW"), ("buf_rw", "bfloat", "Y")]
            if smb > 0:
                cb_args_l.append(("buf_r", "i64", "K_MASK"))
            cb_args_l += [("tid", "", "tid"), ("group_u2", "", "group")]
            cb_args = tuple(cb_args_l)
            if name in self._seen:
                return self._spec_by_name[name]
            use_nax_cb = (G >= 8) and (S in (16, 32, 64, 128))
            sg_sh, bm_sh, bn_sh, s_sh, g_sh = _log2_exact(nsg), _log2_exact(BM), _log2_exact(BN), _log2_exact(S), _log2_exact(G)
            sm_t, sm_t_elems = f"@{name}_smT", BM * S
            dc, tdc = self.cap.dtype_codes, self.cap.tensor_dtype_codes
            dt_bf16, dt_f32, tc_bf16, tc_f32 = dc["bf16"], dc["f32"], tdc["bf16"], tdc["f32"]
            cols_per_t, t_per_col = max(1, BN // max_wg), max(1, max_wg // BN)
            rows_per_t = BM // t_per_col
            row_grp_ir = (f"  %cn_base = and i32 %tid, {BN - 1}\n  %m_grp = lshr i32 %tid, {bn_sh}\n  %m_base = mul nuw i32 %m_grp, {rows_per_t}\n" if t_per_col > 1 else "  %cn_base = add nuw i32 %tid, 0\n  %m_base = add nuw i32 0, 0\n")
            col_coords = [f"  %cn_{c} = add nuw i32 %cn_base, {c * max_wg}\n  %cn64_{c} = zext i32 %cn_{c} to i64\n  %gn_{c} = add nuw i64 %col0_64, %cn64_{c}\n" for c in range(cols_per_t)]
            row_coords = [f"  %cm_{r} = add nuw i32 %m_base, {r}\n  %cm64_{r} = zext i32 %cm_{r} to i64\n  %tm_row_{r} = shl nuw i64 %cm64_{r}, {s_sh}\n" for r in range(rows_per_t)]
            pred = M_exact is not None and ((M_exact % BM) != 0 or (N % BN) != 0)
            clamp_ir = _emit_clamp_ext(int(M_exact), N, BM, BN, m_var="%em", n_var="%en", lt_m="%lt_m", lt_n="%lt_n", row0="%row0", col0="%col0") if (pred and M_exact is not None) else f"  %em = add nuw i32 0, {BM}\n  %en = add nuw i32 0, {BN}\n"
            ext_m = "%em" if pred else str(BM)
            if use_nax_cb:
                ct_cb = _CtCfg(BM, S, _BK_FULL, dt_bf16, dt_bf16, dt_f32, ta=0, tb=1, rel=0, mode=0)
                desc_cb, sz_cb = f"@{name}_dcb", f"@{name}_szcb"
                cb_decls = f"{ct_cb.desc_const(desc_cb)}\n{ct_cb.sz_fn(sz_cb, sg_sh)}\n"
                cb_allocas = f"{_emit_strided_allocas('A', 'B', 'T')}\n  %desc = alloca {_DESC_TY}, align 4\n  %tsz = tail call i64 @mesh_tensor_size() #11\n  %tA_raw = alloca i8, i64 %tsz, align 8\n  %tB_raw = alloca i8, i64 %tsz, align 8\n  %tT_raw = alloca i8, i64 %tsz, align 8\n  %lsz = tail call i64 {sz_cb}() #11\n  %c_raw = alloca i8, i64 %lsz, align 4\n"
                cb_init = (
                    f"  %sgsz = tail call i32 @air.get_simdgroup_size.i32() #11\n  %nt = shl i32 %sgsz, {sg_sh}\n"
                    f"{_emit_tensor_meta_setup('A', None, None)}\n{_emit_tensor_meta_setup('B', None, None)}\n"
                    f"  %smt_base = getelementptr inbounds [{sm_t_elems} x float], [{sm_t_elems} x float] addrspace(3)* {sm_t}, i64 0, i64 0\n"
                    f"  %smt_i8 = bitcast float addrspace(3)* %smt_base to i8 addrspace(3)*\n"
                    f"{_emit_strided_tensor_2d('T', '%smt_i8', S, BM, 1, S, tc_f32, space='local')}\n"
                    f"{_ct_setup(ct_cb, '%c_raw', '%desc', desc_cb, '%nt', '%c_base', '%num_el')}\n"
                )
                stage1_ir = (
                    f"  %kg64 = shl nuw i64 %g64, {g_sh}\n  %x_off = add nuw i64 %x_row0, %kg64\n"
                    f"  %x_bfp = getelementptr inbounds bfloat, bfloat addrspace(1)* %X, i64 %x_off\n  %x_p = bitcast bfloat addrspace(1)* %x_bfp to i8 addrspace(1)*\n"
                    f"{_emit_tensor_init_2d('A', '%x_p', G, ext_m, 1, K, tc_bf16)}\n"
                    f"  %c_off = mul nuw i64 %g64, {S * G}\n  %c_bfp = getelementptr inbounds bfloat, bfloat addrspace(1)* %C, i64 %c_off\n  %c_p = bitcast bfloat addrspace(1)* %c_bfp to i8 addrspace(1)*\n"
                    f"{_emit_tensor_init_2d('B', '%c_p', G, S, 1, G, tc_bf16)}\n"
                    f"{_ct_run(_NAX_OP_RUN[('bf16', 'bf16')], '%desc', '%tA_raw', '%tB_raw', '%c_base', '%nt')}\n"
                    f"{ct_cb.store_tg_f32('%c_raw', '%tT_raw', '%nt')}\n  call void @air.wg.barrier(i32 2, i32 1) #15\n"
                )
            else:
                cb_decls, cb_allocas, cb_init = "", "", ""
                s1_lines = [f"  %kg64 = shl nuw i64 %g64, {g_sh}\n  %c_grp = mul nuw i64 %g64, {S * G}\n"]
                for ti in range((BM * S + max_wg - 1) // max_wg):
                    s1_lines.append(
                        f"  %ti_{ti} = add nuw i32 %tid, {ti * max_wg}\n  %tok_{ti} = icmp ult i32 %ti_{ti}, {BM * S}\n  br i1 %tok_{ti}, label %s1_do_{ti}, label %s1_dn_{ti}\ns1_do_{ti}:\n"
                        f"  %tm_{ti} = lshr i32 %ti_{ti}, {s_sh}\n  %ts_{ti} = and i32 %ti_{ti}, {S - 1}\n  %tm64_{ti} = zext i32 %tm_{ti} to i64\n  %ts64_{ti} = zext i32 %ts_{ti} to i64\n"
                        f"  %gm_{ti} = add nuw i64 %row0_64, %tm64_{ti}\n  %xrb_{ti} = mul nuw i64 %gm_{ti}, {K}\n  %xb_{ti} = add nuw i64 %xrb_{ti}, %kg64\n"
                        f"  %csb_{ti} = shl nuw i64 %ts64_{ti}, {g_sh}\n  %cb_{ti} = add nuw i64 %c_grp, %csb_{ti}\n"
                    )
                    acc_v = "0.000000e+00"
                    for d in range(G):
                        s1_lines.append(
                            f"  %xi_{ti}_{d} = add nuw i64 %xb_{ti}, {d}\n  %xp_{ti}_{d} = getelementptr inbounds bfloat, bfloat addrspace(1)* %X, i64 %xi_{ti}_{d}\n  %xbv_{ti}_{d} = load bfloat, bfloat addrspace(1)* %xp_{ti}_{d}, align 2\n  %xf_{ti}_{d} = fpext bfloat %xbv_{ti}_{d} to float\n"
                            f"  %ci_{ti}_{d} = add nuw i64 %cb_{ti}, {d}\n  %cp_{ti}_{d} = getelementptr inbounds bfloat, bfloat addrspace(1)* %C, i64 %ci_{ti}_{d}\n  %cbv_{ti}_{d} = load bfloat, bfloat addrspace(1)* %cp_{ti}_{d}, align 2\n  %cf_{ti}_{d} = fpext bfloat %cbv_{ti}_{d} to float\n"
                            f"  %da_{ti}_{d} = call fast float @air.fma.f32(float %xf_{ti}_{d}, float %cf_{ti}_{d}, float {acc_v}) #11\n"
                        )
                        acc_v = f"%da_{ti}_{d}"
                    s1_lines.append(f"  %ti64_{ti} = zext i32 %ti_{ti} to i64\n  %tp_{ti} = getelementptr inbounds [{sm_t_elems} x float], [{sm_t_elems} x float] addrspace(3)* {sm_t}, i64 0, i64 %ti64_{ti}\n  store float {acc_v}, float addrspace(3)* %tp_{ti}, align 4\n  br label %s1_dn_{ti}\ns1_dn_{ti}:\n")
                s1_lines.append("  call void @air.wg.barrier(i32 2, i32 1) #15\n")
                stage1_ir = "".join(s1_lines)
            phi_decls = "".join(f"  %acc_{c}_{r} = phi float [ 0.000000e+00, %g_pre ], [ %acc_n_{c}_{r}, %g_latch ]\n" for c in range(cols_per_t) for r in range(rows_per_t))
            stage2_lines, latch_phis = [f"  %pg_row = mul nuw i64 %g64, {N}\n"], []
            for c in range(cols_per_t):
                stage2_lines.append(f"  %pi_{c} = add nuw i64 %pg_row, %gn_{c}\n  %pp_{c} = getelementptr inbounds i8, i8 addrspace(1)* %P, i64 %pi_{c}\n  %pv_{c} = load i8, i8 addrspace(1)* %pp_{c}, align 1\n  %pv64_{c} = zext i8 %pv_{c} to i64\n")
                for r in range(rows_per_t):
                    stage2_lines.append(f"  %tidx_{c}_{r} = add nuw i64 %tm_row_{r}, %pv64_{c}\n  %tptr_{c}_{r} = getelementptr inbounds [{sm_t_elems} x float], [{sm_t_elems} x float] addrspace(3)* {sm_t}, i64 0, i64 %tidx_{c}_{r}\n  %tval_{c}_{r} = load float, float addrspace(3)* %tptr_{c}_{r}, align 4\n  %acc_u_{c}_{r} = fadd fast float %acc_{c}_{r}, %tval_{c}_{r}\n")
                    latch_phis.append(f"  %acc_n_{c}_{r} = phi float [ %acc_{c}_{r}, %g_chk ], [ %acc_u_{c}_{r}, %g_body ]\n" if smb > 0 else f"  %acc_n_{c}_{r} = fadd fast float %acc_u_{c}_{r}, 0.000000e+00\n")
            stage2_lines.append("  call void @air.wg.barrier(i32 2, i32 1) #15\n")
            if smb > 0:
                km_sh, km_words = _log2_exact(smb), max(1, ((K // smb) + 63) // 64)
                g_chk_ir = f"g_chk:\n  %g_kpos = shl nuw i32 %g, {g_sh}\n  %km_blk = lshr i32 %g_kpos, {km_sh}\n  %km_wi = lshr i32 %km_blk, 6\n  %km_bi = and i32 %km_blk, 63\n  %km_gx64 = zext i32 %gx to i64\n  %km_row = mul nuw i64 %km_gx64, {km_words}\n  %km_wi64 = zext i32 %km_wi to i64\n  %km_bi64 = zext i32 %km_bi to i64\n  %km_idx = add nuw i64 %km_row, %km_wi64\n  %km_ptr = getelementptr inbounds i64, i64 addrspace(1)* %K_MASK, i64 %km_idx\n  %km_w = load i64, i64 addrspace(1)* %km_ptr, align 8\n  %km_shv = lshr i64 %km_w, %km_bi64\n  %km_act = trunc i64 %km_shv to i1\n  br i1 %km_act, label %g_body, label %g_latch\n"
                g_hdr_tgt = "g_chk"
            else:
                g_chk_ir, g_hdr_tgt = "", "g_body"
            epi_lines: List[str] = []
            for c in range(cols_per_t):
                epi_lines.append(f"  %swp_{c} = getelementptr inbounds float, float addrspace(1)* %sW, i64 %gn_{c}\n  %swv_{c} = load float, float addrspace(1)* %swp_{c}, align 4\n")
                for r in range(rows_per_t):
                    cb_st = (
                        f"  %yp_{c}_{r} = getelementptr inbounds bfloat, bfloat addrspace(1)* %Y, i64 %yi_{c}_{r}\n"
                        f"  %ybi_{c}_{r} = bitcast bfloat %ybf_{c}_{r} to i16\n"
                        f"  %ypi_{c}_{r} = bitcast bfloat addrspace(1)* %yp_{c}_{r} to i16 addrspace(1)*\n"
                        f"  call void @air.store.system_coherent.volatile.i16.p1i16(i16 %ybi_{c}_{r}, i16 addrspace(1)* noundef align 2 %ypi_{c}_{r}) #9\n"
                        if coherent_out else
                        f"  %yp_{c}_{r} = getelementptr inbounds bfloat, bfloat addrspace(1)* %Y, i64 %yi_{c}_{r}\n  store bfloat %ybf_{c}_{r}, bfloat addrspace(1)* %yp_{c}_{r}, align 2\n"
                    )
                    st_ir = f"  %yv0_{c}_{r} = fmul fast float %acc_{c}_{r}, %swv_{c}\n" + _emit_nax_epilogue_f32(f"%yv0_{c}_{r}", False, epilogue_spec, f"cb{c}_{r}", f"%yv_{c}_{r}") + f"  %ybf_{c}_{r} = fptrunc float %yv_{c}_{r} to bfloat\n  %gm_o_{c}_{r} = add nuw i64 %row0_64, %cm64_{r}\n  %yro_{c}_{r} = mul nuw i64 %gm_o_{c}_{r}, {N}\n  %yi_{c}_{r} = add nuw i64 %yro_{c}_{r}, %gn_{c}\n{cb_st}"
                    epi_lines.append(f"  %okm_{c}_{r} = icmp ult i32 %cm_{r}, %em\n  %okn_{c}_{r} = icmp ult i32 %cn_{c}, %en\n  %ok_{c}_{r} = and i1 %okm_{c}_{r}, %okn_{c}_{r}\n  br i1 %ok_{c}_{r}, label %st_do_{c}_{r}, label %st_dn_{c}_{r}\nst_do_{c}_{r}:\n{st_ir}  br label %st_dn_{c}_{r}\nst_dn_{c}_{r}:\n" if pred else st_ir)
            ir = (
                f"\n{cb_decls}{sm_t} = internal unnamed_addr addrspace(3) global [{sm_t_elems} x float] undef, align 16\n"
                f"define void @{name}({_format_air_sig(cb_args)}) local_unnamed_addr #0 {{\nentry:\n{cb_allocas}"
                f"  %gx = extractelement <2 x i32> %group, i64 0\n  %gy = extractelement <2 x i32> %group, i64 1\n"
                f"  %row0 = shl nuw i32 %gx, {bm_sh}\n  %col0 = shl nuw i32 %gy, {bn_sh}\n  %row0_64 = zext i32 %row0 to i64\n  %col0_64 = zext i32 %col0 to i64\n  %x_row0 = mul nuw i64 %row0_64, {K}\n{clamp_ir}{cb_init}{row_grp_ir}{''.join(col_coords)}{''.join(row_coords)}"
                f"  br label %g_pre\ng_pre:\n  br label %g_hdr\ng_hdr:\n  %g = phi i32 [ 0, %g_pre ], [ %g_n, %g_latch ]\n{phi_decls}  %g_dn = icmp uge i32 %g, {n_groups}\n  br i1 %g_dn, label %g_done, label %{g_hdr_tgt}\n"
                f"{g_chk_ir}g_body:\n  %g64 = zext i32 %g to i64\n{stage1_ir}{''.join(stage2_lines)}  br label %g_latch\ng_latch:\n{''.join(latch_phis)}  %g_n = add nuw i32 %g, 1\n  br label %g_hdr, !llvm.loop !98\ng_done:\n{''.join(epi_lines)}  ret void\n}}\n"
            )
            return self._register(AirKernelSpec(name, "air_dyn", max_wg, dyn_args=cb_args, workgroup_barrier=True), ir)

        if ozaki_cfg is not None:
            from .ozaki_cyclotomic import build_ozaki_modulus_plans
            moduli, c_p, oz_p = ozaki_cfg.moduli, ozaki_cfg.channels, ozaki_cfg.phase_bits
            _check_plan_tile("emit_nax_composed_gemm", plan, BM, BN, nsg, split=sk)
            max_wg = nsg * 32
            sg_sh, bm_sh, bn_sh = _log2_exact(nsg), _log2_exact(BM), _log2_exact(BN)
            oz_out_arg = ("buf_w", "float", "PARTIAL") if is_sk else ("buf_w", "bfloat", "Y")
            oz_grp_k, oz_grp_ty = ("group_u3", "<3 x i32>") if is_sk else ("group_u2", "<2 x i32>")
            oz_args: Tuple[Tuple[str, str, str], ...] = (("buf_r", "i8", "X"), ("buf_r", "i8", "W_data"), ("buf_r", "float", "SX"), ("buf_r", "float", "SW"), oz_out_arg, ("tid", "", "tid"), (oz_grp_k, "", "group"))
            if name in self._seen:
                return self._spec_by_name[name]
            m_stride = int(M_exact) if M_exact is not None else BM
            is_cplx_out = c_p > 1
            k_eff, eff_bk = ozaki_cfg.width, ozaki_cfg.block
            n_blk = k_eff // eff_bk
            if is_sk and (n_blk < sk or (n_blk % sk) != 0):
                raise ValueError(f"Ozaki-III split_k={sk} requires n_blk={n_blk} divisible by split_k")
            eff_unsigned = ozaki_cfg.affine
            slice_a, slice_w = m_stride * k_eff, int(N) * k_eff
            product, mod_plans = build_ozaki_modulus_plans(moduli, phase_bits=oz_p, active_channels=c_p, k_dim=eff_bk)
            dc, tdc = self.cap.dtype_codes, self.cap.tensor_dtype_codes
            dt_i8, dt_i32, tc_i8 = dc["i8"], dc["i32"], tdc["i8"]
            op_run, desc_lo, sz_lo = _NAX_OP_RUN[("i8", "i8")], f"@{name}_dlo", f"@{name}_szlo"
            ct_lo = _CtCfg(BM, BN, _BK_FULL, dt_i8, dt_i8, dt_i32, 0, 1, 0, 0)
            pred = M_exact is not None and ((int(M_exact) % BM) != 0 or (N % BN) != 0)
            clamp_ir = _emit_clamp_ext(int(M_exact), N, BM, BN, m_var="%em", n_var="%en", lt_m="%lt_m", lt_n="%lt_n", row0="%row0", col0="%col0") if (pred and M_exact is not None) else f"  %em = add nuw i32 0, {BM}\n  %en = add nuw i32 0, {BN}\n"
            ext_m, ext_n = ("%em" if pred else str(BM)), ("%en" if pred else str(BN))
            from . import air_garner
            bits, limbs = air_garner.layout(moduli)
            gm = (m_stride + BM - 1) // BM
            gn = (int(N) + BN - 1) // BN
            from .tile_morphism_ir import CtaTraversalSpec
            if not is_sk and isinstance(cta_traversal, CtaTraversalSpec) and (cta_traversal.m_tiles, cta_traversal.n_tiles) == (gm, gn):
                oz_trav = cta_traversal
                swiz_ir = (
                    f"  %gx0 = extractelement <2 x i32> %group, i64 0\n  %gy0 = extractelement <2 x i32> %group, i64 1\n"
                    f"  %sw_l0 = mul nuw i32 %gy0, {gm}\n  %sw_lin = add nuw i32 %sw_l0, %gx0\n"
                    + oz_trav.emit_air_invert_sigma("%sw_lin", tm_out="%gx", tn_out="%gy", pfx="ozsw")
                )
            elif is_sk:
                swiz_ir = (
                    f"  %gx = extractelement <3 x i32> %group, i64 0\n  %gy = extractelement <3 x i32> %group, i64 1\n"
                    f"  %gz = extractelement <3 x i32> %group, i64 2\n  %gz64 = zext i32 %gz to i64\n"
                    f"  %sk_out_base = mul nuw i64 %gz64, {m_stride * int(N) * (c_p if is_cplx_out else 1)}\n"
                )
            else:
                swiz_ir = "  %gx = extractelement <2 x i32> %group, i64 0\n  %gy = extractelement <2 x i32> %group, i64 1\n"

            def _oz_iter(pfx: str, pred_lbl: str, done_lbl: str, body_ir: str, iv: str, ok_v: str) -> str:
                if pred:
                    return ct_lo.iter_loop(pfx, pred_lbl, done_lbl, "%c_raw", "%num_el", "%nt", body_ir, iv=iv, ok_v=ok_v)
                return (
                    f"{pfx}_hdr:\n  {iv} = phi i16 [ 0, {pred_lbl} ], [ {iv}_n, %{pfx}_body ]\n"
                    f"  %{pfx}_dn = icmp eq i16 {iv}, %num_el\n  br i1 %{pfx}_dn, label %{done_lbl}, label %{pfx}_body\n"
                    f"{pfx}_body:\n{body_ir}  {iv}_n = add nuw i16 {iv}, 1\n  br label %{pfx}_hdr, !llvm.loop !99"
                )

            n_planes = 3 if eff_unsigned else 1
            sm_sx, sm_sw = f"@{name}_ozsx", f"@{name}_ozsw"
            sm_oz_decls = (
                f"{sm_sx} = internal unnamed_addr addrspace(3) global [{n_planes * BM} x float] undef, align 16\n"
                f"{sm_sw} = internal unnamed_addr addrspace(3) global [{n_planes * BN} x float] undef, align 16\n"
                if n_blk > 1 else ""
            )
            ntt_names = [f"%ntt{t}_raw" for t in range(c_p)]
            yacc_names = [f"%yacc{t}_raw" for t in range(c_p)]
            ntt_allocas = "".join(f"  {nn} = alloca i8, i64 %csz, align 4\n" for nn in ntt_names) if c_p > 1 else ""
            ntt_inits = "".join(f"{ct_lo.init(nn, '%nt')}\n" for nn in ntt_names) if c_p > 1 else ""
            yacc_allocas = "".join(f"  {yn} = alloca i8, i64 %csz, align 4\n" for yn in yacc_names) if n_blk > 1 else ""
            yacc_inits = "".join(f"{ct_lo.init(yn, '%nt')}\n" for yn in yacc_names) if n_blk > 1 else ""

            fhi_allocas = ""
            fhi_inits = ""
            for t in range(c_p):
                fhi_allocas += f"  %fhi{t}_raw = alloca i8, i64 %csz, align 4\n"
                fhi_inits += f"  %crt_hi{t} = bitcast i8* %fhi{t}_raw to float*\n"
                for limb in range(limbs):
                    fhi_allocas += f"  %crt{t}_{limb} = alloca i{bits}, i64 %csz, align {bits//8}\n"

            def _hi_ptr(tag, index, channel):
                return f"  %{tag} = getelementptr inbounds float, float* %crt_hi{channel}, i16 {index}\n"

            def _garner_step(j, channel, index, residue):
                tag = f"g{j}_{channel}"
                ir = []
                def emit(op):
                    v = f"%{tag}_{len(ir)}"
                    ir.append(f"  {v} = {op}\n")
                    return v
                ty = f"i{bits}"
                ptrs = [emit(f"getelementptr inbounds {ty}, {ty}* %crt{channel}_{i}, i16 {index}")
                        for i in range(limbs)]
                prev = [emit(f"load {ty}, {ty}* {ptr}") if j else "0" for ptr in ptrs]
                words = air_garner.step(emit, moduli, j, residue, prev)
                if j + 1 == len(moduli):
                    scaled = air_garner.fraction(emit, moduli, words, _f32_llvm_hex)
                    ir.append(_hi_ptr(tag, index, channel))
                    ir.append(f"  store float {scaled}, float* %{tag}, align 4\n")
                else:
                    for word, ptr in zip(words, ptrs):
                        ir.append(f"  store {ty} {word}, {ty}* {ptr}\n")
                return "".join(ir)

            slice_blocks: list[str] = []
            s_counter = 0
            after_slices_lbl = "oz_bfold" if n_blk > 1 else "oz_epi"
            for m_idx, pl in enumerate(mod_plans):
                mi, m_bar, u_bias = pl.modulus, pl.barrett_mul, pl.unsigned_bias
                for r_idx in range(c_p):
                    cur_lbl = f"oz_s{s_counter}"
                    is_last_ch = (r_idx == c_p - 1)
                    nxt_lbl = (f"oz_m{m_idx}_fold" if (c_p > 1 and is_last_ch) else (f"oz_s{s_counter + 1}" if (s_counter + 1) < (len(moduli) * c_p) else after_slices_lbl))
                    zpfx, fpfx = f"oz_z{s_counter}", f"oz_f{s_counter}"
                    a_base_v = "%a_blk" if n_blk > 1 else "%a_row0"
                    w_base_v = "%w_blk" if n_blk > 1 else "%w_col0"
                    ab_ir = (
                        f"  %{fpfx}_ao = add nuw i64 {a_base_v}, {s_counter * slice_a}\n  %{fpfx}_ap = getelementptr inbounds i8, i8 addrspace(1)* %X, i64 %{fpfx}_ao\n"
                        f"{_emit_tensor_init_2d('A', f'%{fpfx}_ap', eff_bk, ext_m, 1, k_eff, tc_i8)}\n"
                        f"  %{fpfx}_wo = add nuw i64 {w_base_v}, {s_counter * slice_w}\n  %{fpfx}_wp = getelementptr inbounds i8, i8 addrspace(1)* %W_data, i64 %{fpfx}_wo\n"
                        f"{_emit_tensor_init_2d('B', f'%{fpfx}_wp', eff_bk, ext_n, 1, k_eff, tc_i8)}\n"
                    )
                    if c_p > 1 and r_idx == 0:
                        z_ntt_b = "".join(
                            f"{ct_lo.ptr(f'%{zpfx}_np{t}', ntt_names[t], f'%{zpfx}_i')}\n  %{zpfx}_ni{t} = bitcast i8* %{zpfx}_np{t} to i32*\n  store i32 0, i32* %{zpfx}_ni{t}, align 4\n"
                            for t in range(c_p)
                        )
                        z_c_ir = (
                            f"  br label %{zpfx}_hdr\n{zpfx}_hdr:\n  %{zpfx}_i = phi i16 [ 0, %{cur_lbl} ], [ %{zpfx}_in, %{zpfx}_body ]\n"
                            f"  %{zpfx}_dn = icmp eq i16 %{zpfx}_i, %num_el\n  br i1 %{zpfx}_dn, label %{zpfx}_run, label %{zpfx}_body\n{zpfx}_body:\n{z_ntt_b}"
                            f"  %{zpfx}_in = add nuw i16 %{zpfx}_i, 1\n  br label %{zpfx}_hdr, !llvm.loop !99\n{zpfx}_run:\n"
                            f"{ab_ir}{_ct_run(op_run, '%desc', '%tA_raw', '%tB_raw', '%c_base', '%nt')}\n  br label %{fpfx}_hdr\n"
                        )
                        pred_fold_lbl = f"%{zpfx}_run"
                    else:
                        z_c_ir = f"{ab_ir}{_ct_run(op_run, '%desc', '%tA_raw', '%tB_raw', '%c_base', '%nt')}\n  br label %{fpfx}_hdr\n"
                        pred_fold_lbl = f"%{cur_lbl}"
                    if u_bias is not None:
                        bar_r = (
                            f"  %{fpfx}_up = add i32 %{fpfx}_cv, {u_bias}\n"
                            f"  %{fpfx}_aq = tail call i32 @air.mul_hi.u.i32(i32 %{fpfx}_up, i32 {m_bar}) #11\n"
                            f"  %{fpfx}_aqm = mul i32 %{fpfx}_aq, {mi}\n  %{fpfx}_ps = sub i32 %{fpfx}_up, %{fpfx}_aqm\n"
                        )
                    else:
                        bar_r = (
                            f"  %{fpfx}_ng = icmp slt i32 %{fpfx}_cv, 0\n  %{fpfx}_nv = sub i32 0, %{fpfx}_cv\n  %{fpfx}_ax = select i1 %{fpfx}_ng, i32 %{fpfx}_nv, i32 %{fpfx}_cv\n"
                            f"  %{fpfx}_aq = tail call i32 @air.mul_hi.u.i32(i32 %{fpfx}_ax, i32 {m_bar}) #11\n"
                            f"  %{fpfx}_aqm = mul i32 %{fpfx}_aq, {mi}\n  %{fpfx}_ar0 = sub i32 %{fpfx}_ax, %{fpfx}_aqm\n  %{fpfx}_age = icmp uge i32 %{fpfx}_ar0, {mi}\n  %{fpfx}_ar1 = sub i32 %{fpfx}_ar0, {mi}\n  %{fpfx}_ara = select i1 %{fpfx}_age, i32 %{fpfx}_ar1, i32 %{fpfx}_ar0\n"
                            f"  %{fpfx}_anz = icmp ne i32 %{fpfx}_ara, 0\n  %{fpfx}_amr = sub nuw i32 {mi}, %{fpfx}_ara\n  %{fpfx}_afl = and i1 %{fpfx}_ng, %{fpfx}_anz\n  %{fpfx}_ps = select i1 %{fpfx}_afl, i32 %{fpfx}_amr, i32 %{fpfx}_ara\n"
                        )
                    if c_p == 1:
                        fold_body = (
                            f"{ct_lo.ptr(f'%{fpfx}_cp', '%c_raw', f'%{fpfx}_i')}\n  %{fpfx}_ci = bitcast i8* %{fpfx}_cp to i32*\n  %{fpfx}_cv = load i32, i32* %{fpfx}_ci, align 4\n"
                            + bar_r + _garner_step(m_idx, 0, f"%{fpfx}_i", f"%{fpfx}_ps")
                        )
                    else:
                        ntt_accum = "".join(
                            f"  %{fpfx}_mc{t} = mul nuw i32 %{fpfx}_ps, {int(pl.fused_inv_ntt_garner[t][r_idx])}\n"
                            f"{ct_lo.ptr(f'%{fpfx}_np{t}', ntt_names[t], f'%{fpfx}_i')}\n  %{fpfx}_ni{t} = bitcast i8* %{fpfx}_np{t} to i32*\n  %{fpfx}_nv0_{t} = load i32, i32* %{fpfx}_ni{t}, align 4\n"
                            f"  %{fpfx}_nv1_{t} = add nuw i32 %{fpfx}_nv0_{t}, %{fpfx}_mc{t}\n  store i32 %{fpfx}_nv1_{t}, i32* %{fpfx}_ni{t}, align 4\n"
                            for t in range(c_p)
                        )
                        fold_body = (
                            f"{ct_lo.ptr(f'%{fpfx}_cp', '%c_raw', f'%{fpfx}_i')}\n  %{fpfx}_ci = bitcast i8* %{fpfx}_cp to i32*\n  %{fpfx}_cv = load i32, i32* %{fpfx}_ci, align 4\n"
                            f"{bar_r}{ntt_accum}"
                        )
                    slice_blocks.append(f"{cur_lbl}:\n{z_c_ir}{_oz_iter(fpfx, pred_fold_lbl, nxt_lbl, fold_body, iv=f'%{fpfx}_i', ok_v=f'%{fpfx}_ok')}\n")
                    s_counter += 1
                if c_p > 1:
                    mf_pfx = f"oz_mf{m_idx}"
                    m_nxt = f"oz_s{s_counter}" if s_counter < (len(moduli) * c_p) else after_slices_lbl
                    mfold_body = "".join(
                        f"{ct_lo.ptr(f'%{mf_pfx}_np{t}', ntt_names[t], f'%{mf_pfx}_i')}\n  %{mf_pfx}_ni{t} = bitcast i8* %{mf_pfx}_np{t} to i32*\n  %{mf_pfx}_mu{t} = load i32, i32* %{mf_pfx}_ni{t}, align 4\n"
                        f"  %{mf_pfx}_raw{t} = mul nuw i32 %{mf_pfx}_mu{t}, {(product // mi) % mi}\n"
                        + _garner_step(m_idx, t, f"%{mf_pfx}_i", f"%{mf_pfx}_raw{t}")
                        for t in range(c_p)
                    )
                    slice_blocks.append(f"oz_m{m_idx}_fold:\n  br label %{mf_pfx}_hdr\n" + _oz_iter(mf_pfx, f"%oz_m{m_idx}_fold", m_nxt, mfold_body, iv=f"%{mf_pfx}_i", ok_v=f"%{mf_pfx}_ok") + "\n")

            if n_blk > 1:
                # Preload per-block SX (n_planes * BM) & SW (n_planes * BN) into TG SRAM once per block
                sa_pl_str, sw_pl_str = n_blk * m_stride, n_blk * int(N)
                def _emit_tg_plane_ld(buf_v: str, sm_v: str, dim_tile: int, ext_v: str, row0_64_v: str, b_off_v: str, pl_stride: int, tag: str) -> str:
                    tot_el = n_planes * dim_tile
                    lines_l = [f"  br label %{tag}_hdr\n{tag}_hdr:\n  %{tag}_i = phi i32 [ %tid, %blk_body ], [ %{tag}_in, %{tag}_latch ]\n  %{tag}_dn = icmp uge i32 %{tag}_i, {tot_el}\n  br i1 %{tag}_dn, label %{tag}_done, label %{tag}_do\n{tag}_do:\n"]
                    # plane = i / dim_tile, loc = i % dim_tile
                    dt_sh = _log2_exact(dim_tile)
                    lines_l.append(
                        f"  %{tag}_pl = lshr i32 %{tag}_i, {dt_sh}\n  %{tag}_lc = and i32 %{tag}_i, {dim_tile - 1}\n"
                        f"  %{tag}_ok = icmp ult i32 %{tag}_lc, {ext_v}\n"
                        f"  %{tag}_pl64 = zext i32 %{tag}_pl to i64\n  %{tag}_lc64 = zext i32 %{tag}_lc to i64\n"
                        f"  %{tag}_po = mul nuw i64 %{tag}_pl64, {pl_stride}\n  %{tag}_g0 = add nuw i64 {b_off_v}, %{tag}_po\n"
                        f"  %{tag}_g1 = add nuw i64 %{tag}_g0, {row0_64_v}\n  %{tag}_g2 = add nuw i64 %{tag}_g1, %{tag}_lc64\n"
                        f"  br i1 %{tag}_ok, label %{tag}_ld, label %{tag}_z\n{tag}_ld:\n"
                        f"  %{tag}_gp = getelementptr inbounds float, float addrspace(1)* {buf_v}, i64 %{tag}_g2\n"
                        f"  %{tag}_lv = load float, float addrspace(1)* %{tag}_gp, align 4\n  br label %{tag}_st\n{tag}_z:\n  br label %{tag}_st\n{tag}_st:\n"
                        f"  %{tag}_v = phi float [ %{tag}_lv, %{tag}_ld ], [ 0.000000e+00, %{tag}_z ]\n"
                        f"  %{tag}_i64 = zext i32 %{tag}_i to i64\n"
                        f"  %{tag}_sp = getelementptr inbounds [{tot_el} x float], [{tot_el} x float] addrspace(3)* {sm_v}, i64 0, i64 %{tag}_i64\n"
                        f"  store float %{tag}_v, float addrspace(3)* %{tag}_sp, align 4\n  br label %{tag}_latch\n{tag}_latch:\n"
                        f"  %{tag}_in = add nuw i32 %{tag}_i, {max_wg}\n  br label %{tag}_hdr\n{tag}_done:\n"
                    )
                    return "".join(lines_l)
                sa_ld_ir = _emit_tg_plane_ld("%SX", sm_sx, BM, ext_m, "%row0_64", "%sa_boff", sa_pl_str, "plsa")
                sw_ld_ir = _emit_tg_plane_ld("%SW", sm_sw, BN, ext_n, "%col0_64", "%sw_boff", sw_pl_str, "plsw").replace("[ %tid, %blk_body ]", "[ %tid, %plsa_done ]")
                bf_ch_ir = []
                for t in range(c_p):
                    efr_b = (
                        f"  %bffr{t} = fadd float %bfhi{t}, 0.000000e+00\n"
                    )
                    bias_b = (
                        f"  %bsa1i = add nuw i64 %bfr64, {BM}\n  %bsa1p = getelementptr inbounds [{n_planes * BM} x float], [{n_planes * BM} x float] addrspace(3)* {sm_sx}, i64 0, i64 %bsa1i\n  %bsa1v = load float, float addrspace(3)* %bsa1p, align 4\n"
                        f"  %bsw1i = add nuw i64 %bfc64, {BN}\n  %bsw1p = getelementptr inbounds [{n_planes * BN} x float], [{n_planes * BN} x float] addrspace(3)* {sm_sw}, i64 0, i64 %bsw1i\n  %bsw1v = load float, float addrspace(3)* %bsw1p, align 4\n"
                        f"  %by1_{t} = call float @air.fma.f32(float %bsa1v, float %bsw1v, float %by0_{t}) #11\n"
                        f"  %bsa2i = add nuw i64 %bfr64, {2 * BM}\n  %bsa2p = getelementptr inbounds [{n_planes * BM} x float], [{n_planes * BM} x float] addrspace(3)* {sm_sx}, i64 0, i64 %bsa2i\n  %bsa2v = load float, float addrspace(3)* %bsa2p, align 4\n"
                        f"  %bsw2i = add nuw i64 %bfc64, {2 * BN}\n  %bsw2p = getelementptr inbounds [{n_planes * BN} x float], [{n_planes * BN} x float] addrspace(3)* {sm_sw}, i64 0, i64 %bsw2i\n  %bsw2v = load float, float addrspace(3)* %bsw2p, align 4\n"
                        f"  %byf{t} = call float @air.fma.f32(float %bsa2v, float %bsw2v, float %by1_{t}) #11\n"
                        if (eff_unsigned and t == 0) else f"  %byf{t} = fadd fast float %by0_{t}, 0.000000e+00\n"
                    )
                    accumulate = (
                        f"  %bfya{t} = fadd float %bfyo{t}, %byf{t}\n"
                        if eff_unsigned else
                        f"  %bfya{t} = call float @air.fma.f32(float %bffr{t}, float %bsc0, float %bfyo{t}) #11\n"
                    )
                    bf_ch_ir.append(
                        f"{_hi_ptr(f'bfhf{t}', '%bfi', t)}  %bfhi{t} = load float, float* %bfhf{t}, align 4\n"
                        f"{efr_b}  %by0_{t} = fmul float %bffr{t}, %bsc0\n{bias_b}"
                        f"{ct_lo.ptr(f'%bfyp{t}', yacc_names[t], '%bfi')}\n  %bfyf{t} = bitcast i8* %bfyp{t} to float*\n  %bfyo{t} = load float, float* %bfyf{t}, align 4\n"
                        f"{accumulate}  %bfyn{t} = select i1 %b_is0, float %byf{t}, float %bfya{t}\n"
                        f"  store float %bfyn{t}, float* %bfyf{t}, align 4\n"
                    )
                bf_body = (
                    f"{ct_lo.coord('%c_raw', '%bfi', '%coord_i8', dt_i32, '%nt')}\n  %bfc = load i32, i32* %coord_0, align 4\n  %bfr = load i32, i32* %coord_1, align 4\n"
                    f"  %bfr64 = zext i32 %bfr to i64\n  %bfc64 = zext i32 %bfc to i64\n"
                    f"  %bsa0p = getelementptr inbounds [{n_planes * BM} x float], [{n_planes * BM} x float] addrspace(3)* {sm_sx}, i64 0, i64 %bfr64\n  %bsa0v = load float, float addrspace(3)* %bsa0p, align 4\n"
                    f"  %bsw0p = getelementptr inbounds [{n_planes * BN} x float], [{n_planes * BN} x float] addrspace(3)* {sm_sw}, i64 0, i64 %bfc64\n  %bsw0v = load float, float addrspace(3)* %bsw0p, align 4\n"
                    f"  %bsc0 = fmul float %bsa0v, %bsw0v\n{''.join(bf_ch_ir)}"
                )
                epi_stores = []
                for t in range(c_p):
                    ep_v = _emit_nax_epilogue_f32(f"%eyv0_{t}", False, epilogue_spec, f"oz{t}", f"%eyv_{t}") if (not is_cplx_out and not is_sk) else f"  %eyv_{t} = fadd fast float %eyv0_{t}, 0.000000e+00\n"
                    if is_cplx_out:
                        idx_st = f"  %yro_{t} = mul nuw i64 %egr, {N * c_p}\n  %ygc_{t} = mul nuw i64 %egc, {c_p}\n  %yi0_{t} = add nuw i64 %yro_{t}, %ygc_{t}\n  %yi_{t} = add nuw i64 %yi0_{t}, {t}\n"
                    else:
                        idx_st = f"  %yro_{t} = mul nuw i64 %egr, {N}\n  %yi_{t} = add nuw i64 %yro_{t}, %egc\n"
                    if is_sk:
                        epi_stores.append(
                            f"{ct_lo.ptr(f'%eyp{t}', yacc_names[t], '%ei')}\n  %eyf{t} = bitcast i8* %eyp{t} to float*\n  %eyv0_{t} = load float, float* %eyf{t}, align 4\n"
                            f"{idx_st}  %pi_{t} = add nuw i64 %sk_out_base, %yi_{t}\n"
                            f"  %pp_{t} = getelementptr inbounds float, float addrspace(1)* %PARTIAL, i64 %pi_{t}\n  store float %eyv0_{t}, float addrspace(1)* %pp_{t}, align 4\n"
                        )
                    else:
                        oz_st_ir = (
                            f"  %yp_{t} = getelementptr inbounds bfloat, bfloat addrspace(1)* %Y, i64 %yi_{t}\n"
                            f"  %ybi_{t} = bitcast bfloat %ybf_{t} to i16\n"
                            f"  %ypi_{t} = bitcast bfloat addrspace(1)* %yp_{t} to i16 addrspace(1)*\n"
                            f"  call void @air.store.system_coherent.volatile.i16.p1i16(i16 %ybi_{t}, i16 addrspace(1)* noundef align 2 %ypi_{t}) #9\n"
                            if coherent_out else
                            f"  %yp_{t} = getelementptr inbounds bfloat, bfloat addrspace(1)* %Y, i64 %yi_{t}\n  store bfloat %ybf_{t}, bfloat addrspace(1)* %yp_{t}, align 2\n"
                        )
                        epi_stores.append(
                            f"{ct_lo.ptr(f'%eyp{t}', yacc_names[t], '%ei')}\n  %eyf{t} = bitcast i8* %eyp{t} to float*\n  %eyv0_{t} = load float, float* %eyf{t}, align 4\n"
                            f"{ep_v}  %ybf_{t} = fptrunc float %eyv_{t} to bfloat\n{idx_st}{oz_st_ir}"
                        )
                epi_body = (
                    f"{ct_lo.coord('%c_raw', '%ei', '%coord_i8', dt_i32, '%nt')}\n  %elc = load i32, i32* %coord_0, align 4\n  %elr = load i32, i32* %coord_1, align 4\n"
                    f"  %elr64 = zext i32 %elr to i64\n  %elc64 = zext i32 %elc to i64\n  %egr = add nuw i64 %row0_64, %elr64\n  %egc = add nuw i64 %col0_64, %elc64\n{''.join(epi_stores)}"
                )
                oz_blk_s = n_blk // sk
                oz_blk_init = (
                    f"  %blk_start = mul nuw i32 %gz, {oz_blk_s}\n  %blk_end = add nuw i32 %blk_start, {oz_blk_s}\n"
                    if is_sk else ""
                )
                oz_b0_v, oz_bend_v = ("%blk_start", "%blk_end") if is_sk else ("0", str(n_blk))
                body_ir = (
                    f"{oz_blk_init}  br label %blk_hdr\n"
                    f"blk_hdr:\n  %bi = phi i32 [ {oz_b0_v}, %entry ], [ %bi_n, %blk_latch ]\n  %bdn = icmp uge i32 %bi, {oz_bend_v}\n  br i1 %bdn, label %oz_epi, label %blk_body\n"
                    f"blk_body:\n  %b_is0 = icmp eq i32 %bi, {oz_b0_v}\n  %bi64 = zext i32 %bi to i64\n  %k0_64 = mul nuw i64 %bi64, {eff_bk}\n"
                    f"  %a_blk = add nuw i64 %a_row0, %k0_64\n  %w_blk = add nuw i64 %w_col0, %k0_64\n"
                    f"  %sa_boff = mul nuw i64 %bi64, {m_stride}\n  %sw_boff = mul nuw i64 %bi64, {N}\n"
                    f"{sa_ld_ir}{sw_ld_ir}  call void @air.wg.barrier(i32 2, i32 1) #15\n"
                    f"  br label %oz_s0\n"
                    f"{''.join(slice_blocks)}"
                    f"oz_bfold:\n  br label %bf_hdr\n{_oz_iter('bf', '%oz_bfold', 'blk_latch', bf_body, iv='%bfi', ok_v='%bfok')}\n"
                    f"blk_latch:\n  call void @air.wg.barrier(i32 2, i32 1) #15\n  %bi_n = add nuw i32 %bi, 1\n  br label %blk_hdr, !llvm.loop !98\n"
                    f"oz_epi:\n  br label %oep_hdr\n{ct_lo.iter_loop('oep', '%oz_epi', 'done', '%c_raw', '%num_el', '%nt', epi_body, iv='%ei', ok_v='%eok')}\n"
                )
            else:
                oz_bias_ir = (
                    f"  %sam_i = add nuw i64 %egr, {m_stride}\n  %sam_p = getelementptr inbounds float, float addrspace(1)* %SX, i64 %sam_i\n  %sam_v = load float, float addrspace(1)* %sam_p, align 4\n"
                    f"  %swm_i = add nuw i64 %egc, {N}\n  %swm_p = getelementptr inbounds float, float addrspace(1)* %SW, i64 %swm_i\n  %swm_v = load float, float addrspace(1)* %swm_p, align 4\n"
                    f"  %yv_01 = call float @air.fma.f32(float %sam_v, float %swm_v, float %yv_c0) #11\n"
                    f"  %sam2_i = add nuw i64 %egr, {2 * m_stride}\n  %sam2_p = getelementptr inbounds float, float addrspace(1)* %SX, i64 %sam2_i\n  %sam2_v = load float, float addrspace(1)* %sam2_p, align 4\n"
                    f"  %swm2_i = add nuw i64 %egc, {2 * N}\n  %swm2_p = getelementptr inbounds float, float addrspace(1)* %SW, i64 %swm2_i\n  %swm2_v = load float, float addrspace(1)* %swm2_p, align 4\n"
                    f"  %yv0_0 = call float @air.fma.f32(float %sam2_v, float %swm2_v, float %yv_01) #11\n"
                    if eff_unsigned else "  %yv0_0 = fadd fast float %yv_c0, 0.000000e+00\n"
                )
                epi_ch = []
                for t in range(c_p):
                    efr_ir = (
                        f"  %efr{t} = fadd float %ehi{t}, 0.000000e+00\n"
                    )
                    b_ir = oz_bias_ir if t == 0 else f"  %yv0_{t} = fadd fast float %yv_c{t}, 0.000000e+00\n"
                    ep_ir_t = _emit_nax_epilogue_f32(f"%yv0_{t}", False, epilogue_spec, f"oz{t}", f"%yv_{t}") if (not is_cplx_out) else f"  %yv_{t} = fadd fast float %yv0_{t}, 0.000000e+00\n"
                    idx_st = (
                        f"  %yro_{t} = mul nuw i64 %egr, {N * c_p}\n  %ygc_{t} = mul nuw i64 %egc, {c_p}\n  %yi0_{t} = add nuw i64 %yro_{t}, %ygc_{t}\n  %yi_{t} = add nuw i64 %yi0_{t}, {t}\n"
                        if is_cplx_out else f"  %yro_{t} = mul nuw i64 %egr, {N}\n  %yi_{t} = add nuw i64 %yro_{t}, %egc\n"
                    )
                    oz_st_ir = (
                        f"  %yp_{t} = getelementptr inbounds bfloat, bfloat addrspace(1)* %Y, i64 %yi_{t}\n"
                        f"  %ybi_{t} = bitcast bfloat %ybf_{t} to i16\n"
                        f"  %ypi_{t} = bitcast bfloat addrspace(1)* %yp_{t} to i16 addrspace(1)*\n"
                        f"  call void @air.store.system_coherent.volatile.i16.p1i16(i16 %ybi_{t}, i16 addrspace(1)* noundef align 2 %ypi_{t}) #9\n"
                        if coherent_out else
                        f"  %yp_{t} = getelementptr inbounds bfloat, bfloat addrspace(1)* %Y, i64 %yi_{t}\n  store bfloat %ybf_{t}, bfloat addrspace(1)* %yp_{t}, align 2\n"
                    )
                    epi_ch.append(
                        f"{_hi_ptr(f'ehf{t}', '%ei', t)}  %ehi{t} = load float, float* %ehf{t}, align 4\n"
                        f"{efr_ir}  %yv_c{t} = fmul float %efr{t}, %sc0\n{b_ir}{ep_ir_t}"
                        f"  %ybf_{t} = fptrunc float %yv_{t} to bfloat\n{idx_st}{oz_st_ir}"
                    )
                epi_body = (
                    f"{ct_lo.coord('%c_raw', '%ei', '%coord_i8', dt_i32, '%nt')}\n  %elc = load i32, i32* %coord_0, align 4\n  %elr = load i32, i32* %coord_1, align 4\n"
                    f"  %elr64 = zext i32 %elr to i64\n  %elc64 = zext i32 %elc to i64\n  %egr = add nuw i64 %row0_64, %elr64\n  %egc = add nuw i64 %col0_64, %elc64\n"
                    f"  %sap = getelementptr inbounds float, float addrspace(1)* %SX, i64 %egr\n  %sav = load float, float addrspace(1)* %sap, align 4\n"
                    f"  %swp = getelementptr inbounds float, float addrspace(1)* %SW, i64 %egc\n  %swv = load float, float addrspace(1)* %swp, align 4\n"
                    f"  %sc0 = fmul float %sav, %swv\n{''.join(epi_ch)}"
                )
                body_ir = (
                    f"  br label %oz_s0\n{''.join(slice_blocks)}"
                    f"oz_epi:\n  br label %oep_hdr\n{ct_lo.iter_loop('oep', '%oz_epi', 'done', '%c_raw', '%num_el', '%nt', epi_body, iv='%ei', ok_v='%eok')}\n"
                )
            ir = (
                f"\n{ct_lo.desc_const(desc_lo)}\n{ct_lo.sz_fn(sz_lo, sg_sh)}\n{sm_oz_decls}"
                f"define void @{name}({_format_air_sig(oz_args)}) local_unnamed_addr #0 {{\nentry:\n"
                f"  %desc = alloca {_DESC_TY}, align 4\n  %coord = alloca [2 x i32], align 4\n  %tsz = tail call i64 @mesh_tensor_size() #11\n"
                f"  %tA_raw = alloca i8, i64 %tsz, align 8\n  %tB_raw = alloca i8, i64 %tsz, align 8\n{_emit_strided_allocas('A', 'B')}\n"
                f"  %sgsz = tail call i32 @air.get_simdgroup_size.i32() #11\n  %nt = shl nuw i32 %sgsz, {sg_sh}\n"
                f"  %csz = tail call i64 {sz_lo}() #11\n  %c_raw = alloca i8, i64 %csz, align 4\n{fhi_allocas}{ntt_allocas}{yacc_allocas}"
                f"{swiz_ir}"
                f"  %row0 = shl nuw i32 %gx, {bm_sh}\n  %col0 = shl nuw i32 %gy, {bn_sh}\n  %row0_64 = zext i32 %row0 to i64\n  %col0_64 = zext i32 %col0 to i64\n"
                f"  %a_row0 = mul nuw i64 %row0_64, {k_eff}\n  %w_col0 = mul nuw i64 %col0_64, {k_eff}\n{clamp_ir}{_emit_coord_ptrs()}\n{_emit_tensor_meta_setup('A', None, None)}\n{_emit_tensor_meta_setup('B', None, None)}\n"
                f"{_ct_setup(ct_lo, '%c_raw', '%desc', desc_lo, '%nt', '%c_base', '%num_el', 'dlo')}\n{fhi_inits}{ntt_inits}{yacc_inits}"
                f"{body_ir}done:\n  ret void\n}}\n"
            )
            return self._register(AirKernelSpec(name, "air_dyn", max_wg, dyn_args=oz_args, strict_ieee=True, workgroup_barrier=True, embedded_traversal=True), ir)

        pwc = publish_wire_codec
        if pwc != ATOM_WIRE_BF16 and not _is_compressed_wire_codec(pwc):
            raise ValueError(f"Unsupported publish_wire_codec={publish_wire_codec!r}; expected 'bf16' or a compressed CodecExpr wire codec")
        row_pack, col_pack = pack_mode
        if row_pack not in (1, 2, 3) or col_pack not in (1, 2, 3):
            raise ValueError(f"Unsupported pack_mode={pack_mode!r}; expected row_pack, col_pack in (1, 2, 3)")
        if BM not in (16, 32, 64, 128) or BN not in (16, 32, 64, 128) or nsg not in (1, 2, 4):
            raise ValueError(f"Unsupported NAX tile BM={BM}, BN={BN}, nsg={nsg}")
        _check_plan_tile("emit_nax_composed_gemm", plan, BM, BN, nsg, split=sk)

        is_bf16 = atom_a == "bf16"
        is_i8 = atom_a == "i8"
        has_tg_micro = (weight_micro is not None) or (strata is not None and len(strata) > 0)
        is_mr = (row_pack > 1) or (col_pack > 1)
        eff_mr_strata: Tuple[Tuple[int, int, str, str, int, int, Optional[int], str], ...] = tuple(mr_strata) if mr_strata else ()
        if is_mr:
            if mr_radix is None or (mr_radix.packing, mr_radix.base_a, mr_radix.base_w) != (pack_mode, base_a, base_w):
                raise ValueError("Mixed-radix AIR needs the operand digit limits for its packing geometry")
            K_win = min(K_win or K, mr_radix.proven_k_window())
            bounded = []
            for (start, length, data, scale, ba, bw, window, gain), rad in zip(
                eff_mr_strata, mr_stratum_radices, strict=True,
            ):
                if (rad.packing, rad.base_a, rad.base_w) != (pack_mode, ba, bw):
                    raise ValueError("Mixed-radix stratum geometry differs from its carry proof")
                bounded.append((start, length, data, scale, ba, bw, min(window or length, rad.proven_k_window()), gain))
            eff_mr_strata = tuple(bounded)
        multi_mr = is_mr and len(eff_mr_strata) > 1
        LM, LN, max_wg = BM * row_pack, BN * col_pack, nsg * 32
        k_hi_i, k_lo = int(k_hi), int(K) - int(k_hi)
        if k_hi_i < 0 or k_lo <= 0 or (k_hi_i > 0 and (k_hi_i % 16) != 0):
            raise ValueError(f"Invalid K-stratum geometry K={K}, k_hi={k_hi_i}, k_lo={k_lo}")
        if is_mr and (has_tg_micro or not is_i8):
            raise ValueError(f"Mixed-radix pack_mode={pack_mode!r} requires direct i8 mode, got atom_a={atom_a!r}, has_tg_micro={has_tg_micro}")
        smb = int(skip_mask_block)
        if smb < 0 or (smb > 0 and ((smb & (smb - 1)) != 0 or smb < 16 or (k_lo % smb) != 0)):
            raise ValueError(f"Invalid skip_mask_block={smb} for k_lo={k_lo} (must be 0 or power-of-two >= 16 dividing k_lo)")
        b_is_i4 = (not has_tg_micro) and is_i8 and (atom_b == "i4")
        if (not has_tg_micro) and is_i8 and atom_b == "i8" and (not is_mr) and k_hi_i == 0:
            raise ValueError(f"emit_nax_composed_gemm({name!r}): forbidden dense uniform INT8@INT8 materialization across all tiles; use MixedRadixPack, k_hi>0 BlockSplitSum, or CodecMicroIR TG decode")
        if b_is_i4 and self.cap.abi_version < 2:
            raise ValueError(f"NAX i8@i4 direct requires TensorOps ABI v2, got abi_version={self.cap.abi_version}")
        if trans_a and M_exact is None:
            raise ValueError("emit_nax_composed_gemm with trans_a=True requires M_exact")
        if b_is_i4 and (not trans_b) and ((N % 2) != 0 or (n_col_offset % 2) != 0):
            raise ValueError(f"NAX i8@i4 with trans_b=False requires even N={N} and n_col_offset={n_col_offset}")

        bnm = {"A_hi": "A_hi", "W_hi": "W_hi", "A_lo": "A_lo", "W_data": "W_data", "sA": "sA", "sW": "sW", "O": "O", **(buf_names or {})}
        def_a_sr = 1 if trans_a else int(K)
        def_a_sc = (int(M_exact) if M_exact is not None else 1) if trans_a else 1
        lay_a_sr, lay_a_sc, lay_a_off = _extract_air_layout_2d(layout_a, def_sr=def_a_sr, def_sc=def_a_sc)
        def_b_sr = int(K) if trans_b else 1
        def_b_sc = 1 if trans_b else int(N)
        lay_b_sr, lay_b_sc, lay_b_off = _extract_air_layout_2d(layout_b, def_sr=def_b_sr, def_sc=def_b_sc) if (not has_tg_micro and not is_mr and not b_is_i4) else (def_b_sr, def_b_sc, 0)
        lay_o_sr, lay_o_sc, lay_o_off = _extract_air_layout_2d(layout_o, def_sr=int(N), def_sc=1)
        eff_ahi_s = int(K) if a_hi_stride is None else int(a_hi_stride)
        eff_alo_s = lay_a_sr if a_lo_stride is None else int(a_lo_stride)
        eff_alo_sc = lay_a_sc
        eff_alo_off = (k_hi_i + lay_a_off) if a_lo_k_offset is None else int(a_lo_k_offset)
        eff_strata: Tuple[Tuple[int, int, Any, str], ...] = ()
        if has_tg_micro:
            if bk_step is not None:
                eff_bk = int(bk_step)
            elif plan is not None and int(getattr(plan, "bk", 0)) > 0:
                eff_bk = int(plan.bk)
            else:
                raise ValueError(f"emit_nax_composed_gemm({name!r}) requires explicit bk_step or plan.bk for TG CodecMicroIR decode")
            eff_strata = tuple(strata) if (strata is not None and len(strata) > 0) else ((eff_alo_off, k_lo, weight_micro, "w_"),)
            if eff_bk < 64 or (eff_bk & (eff_bk - 1)) != 0:
                raise ValueError(f"NAX pipelined TG GEMM requires power-of-two bk_step>=64, got {eff_bk}")
            if not eff_strata or any(kl <= 0 or (kl % 64) != 0 or (kl % eff_bk) != 0 for _, kl, _, _ in eff_strata):
                raise ValueError(f"NAX pipelined TG GEMM infeasible strata/bk_step={eff_bk} for BN={BN}, nsg={nsg}")
        else:
            eff_bk = 0

        if sparse_gather_a and not sparse_tiles:
            raise ValueError("sparse_gather_a=True requires sparse_tiles=True")
        if sparse_tiles and trans_a:
            raise ValueError("sparse_tiles=True does not support trans_a=True")
        n_stride_w = int(N) if sparse_n_stride is None else int(sparse_n_stride)
        if sparse_tiles and (n_stride_w < N or (n_stride_w % col_pack) != 0):
            raise ValueError(f"Invalid sparse_n_stride={n_stride_w} for N={N}, col_pack={col_pack}")
        pred = sparse_tiles or (M_exact is not None and ((M_exact % LM) != 0 or ((N - n_col_offset) % LN) != 0))
        if (not has_tg_micro) and is_i8 and not is_mr and (k_lo % 64 != 0 or (not pred and (N - n_col_offset) % BN != 0)):
            raise ValueError(f"Unsupported shape K={K}, N={N} off={n_col_offset} for BN={BN}")

        uses_e4m3_only = has_tg_micro and is_i8 and any(isinstance(op, ScaleApplyOp) and op.scale_fmt == ScaleEncoding.E4M3 for _, _, mc, _ in eff_strata for op in mc.ops)
        uses_e4m3 = has_tg_micro and is_i8 and any(_micro_needs_i8_blk_scale(mc) for _, _, mc, _ in eff_strata)
        gscale_arg = next((f"{wpfx}{sp.name}" for _, _, mc, wpfx in eff_strata for sp in mc.inputs if sp.role == StreamRole.GLOBAL_SCALE), "") if uses_e4m3_only else ""
        slc_out = pub_mode or bool(coherent_out)
        need_tid = sparse_tiles or (spec_kind is None) or (spec_kind in ("air_dyn", "gemm_i8", "gemm_i8_sc", "air_7b_mixed_tid_u3")) or slc_out or has_tg_micro
        eff_coop_store = (not slc_out) and (not is_mr) if use_coop_store is None else (bool(use_coop_store) and not slc_out and not is_mr)
        sb_elem_b = 1 if is_i8 else 2
        a_elem_b = 2 if is_bf16 else 1
        eff_kwin_pre = k_lo if (K_win is None or int(K_win) <= 0) else int(K_win)
        if is_mr and smb > 0:
            eff_kwin_pre = math.gcd(eff_kwin_pre, smb)
        if sparse_gather_a and is_mr:
            eff_kwin_pre = min(eff_kwin_pre, 64)
        a_bk = eff_bk if has_tg_micro else (eff_kwin_pre if is_mr else (smb if smb > 0 else min(64, k_lo)))
        a_dbuf = sparse_gather_a and has_tg_micro and any((kl // max(1, eff_bk)) > 1 for _, kl, _, _ in eff_strata)
        sm_a_elems = ((2 if a_dbuf else 1) * BM * a_bk) if sparse_gather_a else 0
        sm_a_bytes = (sm_a_elems * a_elem_b + LM * 4 + (LM * k_hi_i * 2 if k_hi_i > 0 else 0)) if sparse_gather_a else 0
        sram_lay = compute_apple_nax_sram_layout(
            is_i8=is_i8, has_tg_micro=has_tg_micro, lm=LM, ln=LN, bn=BN, eff_bk=eff_bk,
            k_hi=k_hi_i, uses_e4m3=uses_e4m3, need_tid=need_tid, sm_a_bytes=sm_a_bytes, alias_sm=alias_sm,
        )
        sb_bytes, eff_alias, scales_in_tg, aux_sram, work_sram = (
            sram_lay.sb_bytes, sram_lay.eff_alias, sram_lay.scales_in_tg, sram_lay.aux_sram, sram_lay.work_sram,
        )
        vec_pub = slc_out and (not accum_out) and ((N % 4) == 0) and ((LN % 4) == 0) and ((n_col_offset % 4) == 0)
        if (not coherent_out) and pwc == ATOM_WIRE_BF16 and plan is not None and hasattr(plan, "vec_pub") and not bool(plan.vec_pub) and k_hi_i == 0 and sb_bytes == 0:
            vec_pub = False
        if _is_compressed_wire_codec(pwc) and pub_mode and (not vec_pub or (LN % 64) != 0 or (N % 64) != 0):
            raise ValueError(f"publish_wire_codec={pwc!r} requires pub_mode with 64-aligned LN={LN} and N={N}")
        if sram_budget_bytes is None and (vec_pub or has_tg_micro):
            raise ValueError(f"emit_nax_composed_gemm({name!r}) requires explicit sram_budget_bytes operand for TG-SRAM budgeting; refusing magic default")
        if vec_pub:
            assert sram_budget_bytes is not None
            extra_pub_sram = 0 if (k_hi_i > 0 or (sb_bytes >= LM * LN * 2)) else (LM * LN * 2 - sb_bytes)
            if (aux_sram + work_sram + extra_pub_sram) > int(sram_budget_bytes):
                if pwc != ATOM_WIRE_BF16:
                    raise ValueError(f"publish_wire_codec={pwc!r} exceeds SRAM budget {sram_budget_bytes} B")
                vec_pub = False
        if sram_budget_bytes is not None and (aux_sram + work_sram) > int(sram_budget_bytes):
            raise ValueError(f"emit_nax_composed_gemm required TG SRAM ({aux_sram + work_sram} B) exceeds sram_budget_bytes={sram_budget_bytes}")

        # Build exact argument schema & LLVM signature from one source of truth
        dyn_args_list: List[Tuple[str, str, str]] = []
        if k_hi_i > 0:
            dyn_args_list += [("buf_r", "bfloat", bnm["A_hi"]), ("buf_r", "bfloat", bnm["W_hi"])]
        dyn_args_list.append(("buf_r", "bfloat" if is_bf16 else "i8", bnm["A_lo"]))
        if not has_tg_micro:
            if multi_mr:
                for _sk0, _skl, w_arg, _sw_arg, _ba, _bw, _kw, _ga in eff_mr_strata:
                    dyn_args_list.append(("buf_r", "i8", w_arg))
            else:
                w_mty = "bfloat" if is_bf16 else ("i8" if is_mr else "u8")
                dyn_args_list.append(("buf_r", w_mty, bnm["W_data"]))
        else:
            for _ks, _kl, micro, wpfx in eff_strata:
                st_blk_sc = is_i8 and _micro_needs_i8_blk_scale(micro)
                for sp in micro.inputs:
                    if sp.is_scalar or (is_i8 and (sp.role == StreamRole.ROW_SCALE or (sp.role == StreamRole.SCALE and sp.dtype != BufferDtype.U8 and not st_blk_sc))):
                        continue
                    mty = "i8" if (is_i8 and sp.role == StreamRole.LUT) else _AIR_DT_MAP.get(sp.dtype, ("u8", "i8", 1))[0]
                    dyn_args_list.append(("buf_r", mty, f"{wpfx}{sp.name}"))
        if is_i8:
            if multi_mr:
                dyn_args_list.append(("buf_r", "float", bnm["sA"]))
                for _sk0, _skl, _w_arg, sw_arg, _ba, _bw, _kw, _ga in eff_mr_strata:
                    dyn_args_list.append(("buf_r", "float", sw_arg))
                for g_arg in dict.fromkeys(ga for *_, ga in eff_mr_strata if ga):
                    dyn_args_list.append(("buf_r", "float", g_arg))
            else:
                dyn_args_list += [("buf_r", "float", bnm["sA"]), ("buf_r", "float", bnm["sW"])]
        out_rp_ra, out_rp_ba = int(out_radix_pack[0]), int(out_radix_pack[1])
        use_mr_out_pack = is_mr and (out_rp_ra > 1) and (out_rp_ra == row_pack) and (not pub_mode) and (not accum_out) and (not is_sk)
        if is_sk:
            dyn_args_list.append(("buf_w", "float", "PARTIAL"))
        elif use_mr_out_pack:
            dyn_args_list += [("buf_w", "i8", bnm["O"]), ("buf_w", "float", "SY")]
        else:
            o_ak = "buf_rw" if (accum_out or pub_mode) else "buf_w"
            dyn_args_list.append((o_ak, "bfloat", bnm["O"]))
        if smb > 0:
            dyn_args_list.append(("buf_r", "i64", "K_MASK"))
        if sparse_tiles:
            dyn_args_list.append(("buf_r", "i32", "TILE_TASKS"))
        if sparse_gather_a:
            dyn_args_list.append(("buf_r", "i32", "TOKEN_INDICES"))
        if has_softcap:
            dyn_args_list.append(("const_f32", "float", "SC"))
        if pub_mode:
            dyn_args_list += [("buf_rw", "i64", "pub_ring"), ("buf_rw", "i32", "pub_done"), ("buf_r", "i32", "pub_cfg")]
        if need_tid:
            dyn_args_list.append(("tid", "", "tid"))
        grp_k, grp_ty = ("group_u3", "<3 x i32>") if group_dim == 3 else ("group_u2", "<2 x i32>")
        dyn_args_list.append((grp_k, "", "group"))
        eff_kind = spec_kind if spec_kind is not None else "air_dyn"
        dyn_args = tuple(dyn_args_list)
        if name in self._seen:
            return AirKernelSpec(name, eff_kind, max_wg, dyn_args=dyn_args)

        # Stage 3: InnerMMA descriptor geometry
        dc, tdc = self.cap.dtype_codes, self.cap.tensor_dtype_codes
        dt_bf16, dt_f32, dt_i8, dt_i32 = dc["bf16"], dc["f32"], dc["i8"], dc["i32"]
        tc_bf16, tc_f32, tc_i8 = tdc["bf16"], tdc["f32"], tdc["i8"]
        dt_a_lo, tc_a_lo = (dt_bf16, tc_bf16) if is_bf16 else (dt_i8, tc_i8)
        dt_b_lo = dt_bf16 if is_bf16 else (dc["i4"] if b_is_i4 else dt_i8)
        tc_b_lo = tc_bf16 if is_bf16 else (tdc["i4"] if b_is_i4 else tc_i8)
        dt_acc = dt_f32 if is_bf16 else dt_i32
        use_direct_tiled = (not has_tg_micro) and (not is_mr) and (smb > 0 or sparse_gather_a)
        k_lo_slice = (k_lo // sk) if is_sk else k_lo
        if is_sk and (not has_tg_micro) and (not multi_mr) and ((k_lo % sk) != 0 or k_lo_slice < 16):
            raise ValueError(f"emit_nax_composed_gemm({name!r}): k_lo={k_lo} not evenly divisible by split_k={sk}")
        if is_sk and smb > 0 and (not has_tg_micro) and (not multi_mr) and ((k_lo_slice % smb) != 0):
            raise ValueError(f"emit_nax_composed_gemm({name!r}): split_k={sk} with skip_mask_block={smb} requires k_lo_slice={k_lo_slice} divisible by skip_mask_block")
        if is_sk and use_direct_tiled and ((k_lo_slice % a_bk) != 0):
            raise ValueError(f"emit_nax_composed_gemm({name!r}): direct tiled split_k={sk} requires k_lo_slice={k_lo_slice} divisible by a_bk={a_bk}")
        use_static_k = is_bf16 and (not has_tg_micro) and (not is_mr) and (not use_direct_tiled) and k_hi_i == 0 and k_lo_slice >= 16 and (k_lo_slice % 8) == 0
        eff_kwin = eff_kwin_pre
        single_shot = (not is_mr) or ((not multi_mr) and eff_kwin >= k_lo_slice and smb == 0 and not sparse_gather_a)
        mmr_kws = (
            tuple(skl if (skw is None or int(skw) <= 0) else min(skl, int(skw)) for _sk0, skl, _wa, _swa, _ba, _bw, skw, _ga in eff_mr_strata)
            if multi_mr else ()
        )
        use_static_mr_k = (
            is_mr and (not has_tg_micro) and (not multi_mr) and (not single_shot)
            and (k_lo_slice % eff_kwin) == 0 and eff_kwin >= 16 and (eff_kwin % 16) == 0
        )
        use_static_mmr_k = (
            multi_mr and (not has_tg_micro) and bool(mmr_kws) and len(set(mmr_kws)) == 1
            and mmr_kws[0] >= 16 and (mmr_kws[0] % 16) == 0
            and all(((skl // sk if is_sk else skl) % mmr_kws[0]) == 0 for _sk0, skl, *_ in eff_mr_strata)
        )
        lo_bk, lo_rel, lo_mode = (
            (a_bk, 1, 1) if use_direct_tiled
            else ((eff_bk, 1, 1) if has_tg_micro
                  else ((k_lo_slice if use_static_k else _BK_FULL), 0, 0))
        )
        ct_lo = _CtCfg(BM, BN, lo_bk, dt_a_lo, dt_b_lo, dt_acc, ta=(1 if trans_a else 0), tb=(1 if trans_b else 0), rel=lo_rel, mode=lo_mode)
        ct_d = ct_lo.with_dtd(dt_bf16)
        ct_hi = _CtCfg(LM, LN, _BK_FULL, dt_bf16, dt_bf16, dt_f32) if k_hi_i > 0 else None
        sg_sh, bm_sh, bn_sh = _log2_exact(nsg), _log2_exact(BM), _log2_exact(BN)
        ln_sh = _log2_exact(LN) if (LN > 0 and (LN & (LN - 1)) == 0) else -1

        desc_lo, desc_hi, sz_lo, sz_d, sz_hi = f"@{name}_dlo", f"@{name}_dhi", f"@{name}_szlo", f"@{name}_szd", f"@{name}_szhi"
        sm_c, sm_sb, sm_pub, sm_sx, sm_sw, sm_invsw, sm_tok, sm_a, sm_ahi = (f"@{name}_{s}" for s in ("smc", "sb", "pub", "sx", "sw", "invsw", "tok", "sma", "smahi"))
        sm_decls: List[str] = []
        if scales_in_tg:
            sm_decls += [f"{sm_sx} = internal unnamed_addr addrspace(3) global [{LM} x float] undef, align 16", f"{sm_sw} = internal unnamed_addr addrspace(3) global [{LN} x float] undef, align 16"]
        if sparse_gather_a:
            sm_decls += [
                f"{sm_tok} = internal unnamed_addr addrspace(3) global [{LM} x i32] undef, align 16",
                f"{sm_a} = internal unnamed_addr addrspace(3) global [{sm_a_elems} x {'bfloat' if is_bf16 else 'i8'}] undef, align 16",
            ]
            if k_hi_i > 0:
                sm_decls.append(f"{sm_ahi} = internal unnamed_addr addrspace(3) global [{LM * k_hi_i} x bfloat] undef, align 16")
        if k_hi_i > 0:
            sm_decls.append(f"{sm_c} = internal unnamed_addr addrspace(3) global [{LM * LN} x float] undef, align 16")
        sb_alloc_elems = 0
        if has_tg_micro and not eff_alias:
            sb_alloc_elems = max(2 * BN * eff_bk, (LM * LN * 2) // sb_elem_b) if (vec_pub and k_hi_i == 0) else (2 * BN * eff_bk)
            sm_decls.append(f"{sm_sb} = internal unnamed_addr addrspace(3) global [{sb_alloc_elems} x {'bfloat' if sb_elem_b == 2 else 'i8'}] undef, align 16")
        elif vec_pub and k_hi_i == 0 and not has_tg_micro:
            sm_decls.append(f"{sm_pub} = internal unnamed_addr addrspace(3) global [{LM * LN} x bfloat] undef, align 16")

        # Stage 1: ActStage coords, clamping, TG scale preload, and fast LUT/NVFP4 init
        lrow_v, lcol_v = ("%lrow0" if row_pack > 1 else "%row0"), ("%lcol0" if col_pack > 1 else "%col0")
        lrow64, lcol64 = ("%lrow0_64" if row_pack > 1 else "%row0_64"), ("%lcol0_64" if col_pack > 1 else "%col0_64")
        out_col_v, out_col64 = ("%out_col0" if sparse_tiles else lcol_v), ("%out_col0_64" if sparse_tiles else lcol64)
        col_off_phys = n_col_offset // col_pack
        use_nax_trav = False
        nax_qgrp_var: str | None = None
        if sparse_tiles:
            n_stride_phys = n_stride_w // col_pack
            col_pack_ir = (
                f"  %out_col_p = udiv i32 %out_col0, {col_pack}\n  %g_w_off = mul nuw i32 %g_id, {n_stride_phys}\n  %col0 = add nuw i32 %g_w_off, %out_col_p\n"
                f"  %g_l_off = mul nuw i32 %g_id, {n_stride_w}\n  %lcol0 = add nuw i32 %g_l_off, %out_col0\n  %lcol0_64 = zext i32 %lcol0 to i64\n"
                if col_pack > 1 else
                f"  %g_w_off = mul nuw i32 %g_id, {n_stride_w}\n  %col0 = add nuw i32 %g_w_off, %out_col0\n"
            )
            row_pack_ir = (
                f"  %lrow0 = add nuw i32 %row0, 0\n  %lrow0_64 = zext i32 %lrow0 to i64\n"
                if row_pack > 1 else ""
            )
            coord_setup = (
                f"  %gx = extractelement {grp_ty} %group, i64 0\n"
                f"  %t_b0 = shl nuw i32 %gx, 2\n  %t_b64 = zext i32 %t_b0 to i64\n"
                f"  %tp0 = getelementptr inbounds i32, i32 addrspace(1)* %TILE_TASKS, i64 %t_b64\n  %g_id = load i32, i32 addrspace(1)* %tp0, align 4\n"
                f"  %t_b1 = add nuw i64 %t_b64, 1\n  %tp1 = getelementptr inbounds i32, i32 addrspace(1)* %TILE_TASKS, i64 %t_b1\n  %row0 = load i32, i32 addrspace(1)* %tp1, align 4\n"
                f"  %t_b2 = add nuw i64 %t_b64, 2\n  %tp2 = getelementptr inbounds i32, i32 addrspace(1)* %TILE_TASKS, i64 %t_b2\n  %em = load i32, i32 addrspace(1)* %tp2, align 4\n"
                f"  %t_b3 = add nuw i64 %t_b64, 3\n  %tp3 = getelementptr inbounds i32, i32 addrspace(1)* %TILE_TASKS, i64 %t_b3\n  %out_col0 = load i32, i32 addrspace(1)* %tp3, align 4\n"
                + row_pack_ir + col_pack_ir
                + f"  %rem_n = sub nuw i32 {N}, %out_col0\n  %lt_n = icmp ult i32 %rem_n, {LN}\n  %en = select i1 %lt_n, i32 %rem_n, i32 {LN}\n"
                + "  %row0_64 = zext i32 %row0 to i64\n  %col0_64 = zext i32 %col0 to i64\n  %out_col0_64 = zext i32 %out_col0 to i64\n"
            )
            clamp_ir = ""
        else:
            sk_coord_ir = (
                f"  %gz = extractelement {grp_ty} %group, i64 2\n  %gz64 = zext i32 %gz to i64\n"
                f"  %sk_is0 = icmp eq i32 %gz, 0\n"
                f"  %sk_out_base = mul nuw i64 %gz64, {int(M_exact or LM) * int(N)}\n"
                if is_sk else ""
            )
            from .tile_morphism_ir import CtaTraversalSpec, solve_cta_swizzle_traversal
            use_nax_trav = (
                (not is_sk)
                and (M_exact is not None)
                and (
                    isinstance(cta_traversal, CtaTraversalSpec)
                    or int(fission_epochs) > 1
                    or bool(fission_m_bounds)
                    or int(quotient_gm) > 1
                    or int(quotient_gn) > 1
                    or bool(quotient_m_extents)
                    or bool(quotient_n_extents)
                )
            )
            if use_nax_trav and M_exact is not None:
                gm_nax = max(1, (int(M_exact) + LM - 1) // LM)
                gn_nax = max(1, (int(N) - int(n_col_offset) + LN - 1) // LN)
                if isinstance(cta_traversal, CtaTraversalSpec) and cta_traversal.m_tiles == gm_nax and cta_traversal.n_tiles == gn_nax:
                    nax_trav = cta_traversal
                else:
                    nax_trav = solve_cta_swizzle_traversal(
                        gm_nax, gn_nax, bm=LM, bn=LN, k_dim=max(1, int(K)), l2_bytes=self.cap.slc_bytes,
                        quotient_gm=max(1, int(quotient_gm)), quotient_gn=max(1, int(quotient_gn)),
                        fission_epochs=max(1, int(fission_epochs)),
                        fission_m_bounds=tuple((int(a), int(b)) for a, b in fission_m_bounds) if fission_m_bounds else (),
                        quotient_m_extents=tuple(int(e) for e in quotient_m_extents) if quotient_m_extents else (),
                        quotient_n_extents=tuple(int(e) for e in quotient_n_extents) if quotient_n_extents else (),
                    )
                if pub_mode and nax_trav.total_groups > 1:
                    nax_qgrp_var = "%sigma_qgrp"
                gx_gy_ir = (
                    f"  %gx0 = extractelement {grp_ty} %group, i64 0\n  %gy0 = extractelement {grp_ty} %group, i64 1\n"
                    f"  %sw_l0 = mul nuw i32 %gy0, {gm_nax}\n  %sw_lin = add nuw i32 %sw_l0, %gx0\n"
                    + nax_trav.emit_air_invert_sigma("%sw_lin", tm_out="%gx", tn_out="%gy", qgrp_out=nax_qgrp_var, pfx="naxsw")
                )
            else:
                gx_gy_ir = f"  %gx = extractelement {grp_ty} %group, i64 0\n  %gy = extractelement {grp_ty} %group, i64 1\n"
            coord_setup = (
                gx_gy_ir
                + sk_coord_ir
                + f"  %row0 = shl nuw i32 %gx, {bm_sh}\n"
                + (f"  %lrow0 = mul nuw i32 %row0, {row_pack}\n  %lrow0_64 = zext i32 %lrow0 to i64\n" if row_pack > 1 else "")
                + f"  %col0_base = shl nuw i32 %gy, {bn_sh}\n  %col0 = add nuw i32 %col0_base, {col_off_phys}\n"
                + (f"  %lcol0 = mul nuw i32 %col0, {col_pack}\n  %lcol0_64 = zext i32 %lcol0 to i64\n" if col_pack > 1 else "")
                + "  %row0_64 = zext i32 %row0 to i64\n  %col0_64 = zext i32 %col0 to i64\n"
            )
            clamp_ir = _emit_clamp_ext(int(M_exact), N, LM, LN, m_var="%em", n_var="%en", lt_m="%lt_m", lt_n="%lt_n", row0=lrow_v, col0=lcol_v) if (pred and M_exact is not None) else f"  %em = add nuw i32 0, {LM}\n  %en = add nuw i32 0, {LN}\n"
        pred_n = sparse_tiles or (((N - n_col_offset) % LN) != 0)
        if pred_n and col_pack > 1 and not sparse_tiles:
            n_phys_tot = (int(N) + col_pack - 1) // col_pack
            clamp_ir += (
                f"  %rem_np = sub nuw i32 {n_phys_tot}, %col0\n"
                f"  %lt_np = icmp ult i32 %rem_np, {BN}\n"
                f"  %en_p = select i1 %lt_np, i32 %rem_np, i32 {BN}\n"
            )
            ext_n_lo = "%en_p"
        else:
            ext_n_lo = "%en" if (pred_n and col_pack == 1) else str(BN)
        if pred and row_pack > 1 and M_exact is not None and not sparse_tiles:
            m_phys_tot = (int(M_exact) + row_pack - 1) // row_pack
            clamp_ir += (
                f"  %rem_mp = sub nuw i32 {m_phys_tot}, %row0\n"
                f"  %lt_mp = icmp ult i32 %rem_mp, {BM}\n"
                f"  %em_p = select i1 %lt_mp, i32 %rem_mp, i32 {BM}\n"
            )
            ext_m_lo = "%em_p"
        else:
            ext_m_lo = "%em" if (pred and row_pack == 1) else str(BM)
        ext_m_hi, ext_n_hi = ("%em" if pred else str(LM)), ("%en" if pred_n else str(LN))
        tok_init_ir = _emit_sparse_tok_preload(LM, "%TOKEN_INDICES", sm_tok, lrow_v, ext_m_hi, max_wg) if sparse_gather_a else ""
        scale_init_ir = (
            _emit_tg_scale_load_loop(LM, f"%{bnm['sA']}", sm_sx, lrow_v, ext_m_hi, pred, max_wg, "sa", sm_tok=(sm_tok if sparse_gather_a else None))
            + ("" if multi_mr else _emit_tg_scale_load_loop(LN, f"%{bnm['sW']}", sm_sw, lcol_v, ext_n_hi, pred, max_wg, "sw"))
            + "  call void @air.wg.barrier(i32 2, i32 1) #15\n"
        ) if scales_in_tg else ""

        extra_init_ir = ""
        if uses_e4m3:
            sm_decls.append(f"{sm_invsw} = internal addrspace(3) global [{BN} x float] undef, align 16")
            inv_sw_ld = _emit_scale_ld(scales_in_tg, sm_sw, LN, f"%{bnm['sW']}", "%col0_64", "%inv_tz", "%inv_swv", "invsw")
            inv_num_ir = (
                f"  %gs_v = load float, float addrspace(1)* %{gscale_arg}, align 4\n  %gs_128 = fmul fast float %gs_v, {_f32_llvm_hex(128.0)}\n"
                if gscale_arg else
                f"  %gs_128 = fadd fast float {_f32_llvm_hex(256.0)}, 0.000000e+00\n"
            )
            extra_init_ir = (
                f"{inv_num_ir}"
                f"  br label %ld_inv_pre\nld_inv_pre:\n  br label %ld_inv_hdr\nld_inv_hdr:\n"
                f"  %inv_i = phi i32 [ %tid, %ld_inv_pre ], [ %inv_in, %ld_inv ]\n"
                f"  %inv_ok = icmp ult i32 %inv_i, {ext_n_lo}\n  br i1 %inv_ok, label %ld_inv, label %ld_inv_dn\nld_inv:\n"
                f"  %inv_tz = zext i32 %inv_i to i64\n{inv_sw_ld}"
                f"  %inv_rat = fdiv fast float %gs_128, %inv_swv\n"
                f"  %inv_dp = getelementptr inbounds [{BN} x float], [{BN} x float] addrspace(3)* {sm_invsw}, i64 0, i64 %inv_tz\n  store float %inv_rat, float addrspace(3)* %inv_dp, align 4\n"
                f"  %inv_in = add nuw i32 %inv_i, {max_wg}\n  br label %ld_inv_hdr\n"
                f"ld_inv_dn:\n  call void @air.wg.barrier(i32 2, i32 1) #15\n"
            )

        # Stage 2 + 3 + 4: WeightStage ⊗ InnerMMA ⊗ WindowExtract
        mr_lanes = (tuple(f"{v}" for v in range(col_pack)) if row_pack == 1 else tuple(f"{u}{v}" for v in range(col_pack) for u in range(row_pack))) if is_mr else ()
        need_int_acc = (is_mr and not single_shot and not multi_mr)
        acc_allocas = (
            ("".join(f"  %acc{t}_raw = alloca i8, i64 %lsz, align 4\n" for t in mr_lanes) if need_int_acc else "")
            + ("".join(f"  %facc{t}_raw = alloca i8, i64 %lsz, align 4\n" for t in mr_lanes) if multi_mr else "")
        )
        tb1_al = "  %tB1_raw = alloca i8, i64 %tsz, align 8\n" if has_tg_micro else ""
        tg_lut_globals: List[str] = []
        tg_lut_preload: List[str] = []
        a_el_ty = "bfloat" if is_bf16 else "i8"
        sma_init_ir = (
            f"  %sma0_el = getelementptr inbounds [{sm_a_elems} x {a_el_ty}], [{sm_a_elems} x {a_el_ty}] addrspace(3)* {sm_a}, i64 0, i64 0\n"
            + (f"  %sma0_i8 = bitcast bfloat addrspace(3)* %sma0_el to i8 addrspace(3)*\n" if is_bf16 else "  %sma0_i8 = getelementptr inbounds i8, i8 addrspace(3)* %sma0_el, i64 0\n")
            + (
                f"  %sma1_el = getelementptr inbounds {a_el_ty}, {a_el_ty} addrspace(3)* %sma0_el, i64 {BM * a_bk}\n"
                + ("  %sma1_i8 = bitcast bfloat addrspace(3)* %sma1_el to i8 addrspace(3)*\n" if is_bf16 else "  %sma1_i8 = getelementptr inbounds i8, i8 addrspace(3)* %sma1_el, i64 0\n")
                if a_dbuf else ""
            )
        ) if sparse_gather_a else ""

        def _km_guard_ir(k0_v: str, on_act: str, on_skip: str, pfx: str = "km") -> str:
            km_sh = _log2_exact(smb)
            km_words = max(1, ((k_lo // smb) + 63) // 64)
            return (
                f"  %{pfx}_blk = lshr i32 {k0_v}, {km_sh}\n"
                f"  %{pfx}_wi = lshr i32 %{pfx}_blk, 6\n  %{pfx}_bi = and i32 %{pfx}_blk, 63\n"
                f"  %{pfx}_gx64 = zext i32 %gx to i64\n  %{pfx}_row = mul nuw i64 %{pfx}_gx64, {km_words}\n"
                f"  %{pfx}_wi64 = zext i32 %{pfx}_wi to i64\n  %{pfx}_bi64 = zext i32 %{pfx}_bi to i64\n"
                f"  %{pfx}_idx = add nuw i64 %{pfx}_row, %{pfx}_wi64\n"
                f"  %{pfx}_ptr = getelementptr inbounds i64, i64 addrspace(1)* %K_MASK, i64 %{pfx}_idx\n"
                f"  %{pfx}_w = load i64, i64 addrspace(1)* %{pfx}_ptr, align 8\n"
                f"  %{pfx}_shv = lshr i64 %{pfx}_w, %{pfx}_bi64\n  %{pfx}_act = trunc i64 %{pfx}_shv to i1\n"
                f"  br i1 %{pfx}_act, label %{on_act}, label %{on_skip}\n"
            )

        lo_ct_init = _ct_setup(ct_lo, "%c_raw", "%desc", desc_lo, "%nt", "%c_base", "%num_el")
        if not has_tg_micro:
            op_run = _NAX_TG_DV_RUN[(atom_a, atom_b)] if sparse_gather_a else _NAX_OP_RUN[(atom_a, atom_b)]
            if multi_mr:
                fz_body = "".join(f"{ct_lo.ptr(f'%fz{t}p', f'%facc{t}_raw', '%fzi')}\n  %fz{t}f = bitcast i8* %fz{t}p to float*\n  store float 0.000000e+00, float* %fz{t}f, align 4\n" for t in mr_lanes)
                parts_mmr: List[str] = [
                    f"{sma_init_ir}  %x_row0 = mul nuw i64 %row0_64, {eff_alo_s}\n"
                    f"  %ms_coord_i8 = bitcast [2 x i32]* %coord to i8*\n"
                    f"  %ms_coord_0 = getelementptr inbounds [2 x i32], [2 x i32]* %coord, i64 0, i64 0\n"
                    f"{lo_ct_init}\n"
                    + "".join(f"{ct_lo.init(f'%facc{t}_raw', '%nt')}\n" for t in mr_lanes)
                    + "  br label %fz_hdr\n"
                    f"fz_hdr:\n  %fzi = phi i16 [ 0, %bulk_start ], [ %fzi_n, %fz_body ]\n  %fz_dn = icmp eq i16 %fzi, %num_el\n  br i1 %fz_dn, label %mrs0_ent, label %fz_body\nfz_body:\n{fz_body}  %fzi_n = add nuw i16 %fzi, 1\n  br label %fz_hdr, !llvm.loop !99\n"
                ]
                for si, (sk0, skl, w_arg, sw_arg, s_ba, s_bw, s_kw, s_ga) in enumerate(eff_mr_strata):
                    nxt_lbl = f"mrs{si + 1}_ent" if si + 1 < len(eff_mr_strata) else "bulk_done"
                    skl_s = (skl // sk) if is_sk else skl
                    if is_sk and ((skl % sk) != 0 or skl_s < 16):
                        raise ValueError(f"multi_mr split_k={sk} requires stratum skl={skl} divisible by split_k")
                    s_eff_kw = skl_s if (s_kw is None or int(s_kw) <= 0) else min(skl_s, int(s_kw))
                    if smb > 0:
                        if (sk0 % smb) != 0 or (skl_s % smb) != 0:
                            raise ValueError(f"multi_mr skip_mask_block={smb} requires sk0={sk0} and skl_s={skl_s} divisible by skip_mask_block")
                        if s_eff_kw > smb or (smb % s_eff_kw) != 0:
                            s_eff_kw = math.gcd(s_eff_kw, smb)
                    s_single = (s_eff_kw >= skl_s and smb == 0 and not sparse_gather_a)
                    s_pfx = f"ms{si}"
                    g_ld = f"  %{s_pfx}_g = load float, float addrspace(1)* %{s_ga}, align 4\n" if s_ga else ""
                    if scales_in_tg:
                        sw_pre_bar = "  call void @air.wg.barrier(i32 2, i32 1) #15\n" if si > 0 else ""
                        sw_tg_pre = (
                            f"{sw_pre_bar}"
                            f"  br label %{s_pfx}_swp_pre\n{s_pfx}_swp_pre:\n  br label %{s_pfx}_swp_hdr\n{s_pfx}_swp_hdr:\n"
                            f"  %{s_pfx}_swi = phi i32 [ %tid, %{s_pfx}_swp_pre ], [ %{s_pfx}_swin, %{s_pfx}_swp_b ]\n"
                            f"  %{s_pfx}_swok = icmp ult i32 %{s_pfx}_swi, {ext_n_hi}\n  br i1 %{s_pfx}_swok, label %{s_pfx}_swp_b, label %{s_pfx}_swp_dn\n{s_pfx}_swp_b:\n"
                            f"  %{s_pfx}_swg = add nuw i32 {lcol_v}, %{s_pfx}_swi\n  %{s_pfx}_swg64 = zext i32 %{s_pfx}_swg to i64\n"
                            f"  %{s_pfx}_swgp = getelementptr inbounds float, float addrspace(1)* %{sw_arg}, i64 %{s_pfx}_swg64\n"
                            f"  %{s_pfx}_swv0 = load float, float addrspace(1)* %{s_pfx}_swgp, align 4\n"
                            + (f"  %{s_pfx}_swv = fmul fast float %{s_pfx}_swv0, %{s_pfx}_g\n" if s_ga else f"  %{s_pfx}_swv = fadd fast float %{s_pfx}_swv0, 0.000000e+00\n")
                            + f"  %{s_pfx}_swi64 = zext i32 %{s_pfx}_swi to i64\n"
                            f"  %{s_pfx}_swdp = getelementptr inbounds [{LN} x float], [{LN} x float] addrspace(3)* {sm_sw}, i64 0, i64 %{s_pfx}_swi64\n"
                            f"  store float %{s_pfx}_swv, float addrspace(3)* %{s_pfx}_swdp, align 4\n"
                            f"  %{s_pfx}_swin = add nuw i32 %{s_pfx}_swi, {max_wg}\n  br label %{s_pfx}_swp_hdr\n"
                            f"{s_pfx}_swp_dn:\n  call void @air.wg.barrier(i32 2, i32 1) #15\n"
                        )
                        ent_prev = f"{s_pfx}_swp_dn"
                    else:
                        sw_tg_pre = ""
                        ent_prev = f"mrs{si}_ent"

                    def _mmr_sw_and_facc(idx_v: str, dig_pfx: str, tag_s: str) -> str:
                        lines_f: List[str] = [
                            f"{ct_lo.coord('%c_raw', idx_v, '%ms_coord_i8', dt_i32, '%nt')}\n  %{tag_s}_lc = load i32, i32* %ms_coord_0, align 4\n"
                            + (f"  %{tag_s}_lcb = add nuw i32 %{tag_s}_lc, 0\n" if col_pack == 1 else f"  %{tag_s}_lcb = mul nuw i32 %{tag_s}_lc, {col_pack}\n")
                        ]
                        for v in range(col_pack):
                            lines_f.append(
                                f"  %{tag_s}_lcv{v} = add nuw i32 %{tag_s}_lcb, {v}\n  %{tag_s}_lc64_{v} = zext i32 %{tag_s}_lcv{v} to i64\n"
                                + _emit_scale_ld(scales_in_tg, sm_sw, LN, f"%{sw_arg}", lcol64, f"%{tag_s}_lc64_{v}", f"%{tag_s}_sw0_{v}", f"{tag_s}w{v}")
                                + (
                                    f"  %{tag_s}_sw{v} = fmul fast float %{tag_s}_sw0_{v}, %{s_pfx}_g\n"
                                    if (s_ga and not scales_in_tg) else
                                    f"  %{tag_s}_sw{v} = fadd fast float %{tag_s}_sw0_{v}, 0.000000e+00\n"
                                )
                            )
                        for u in range(row_pack):
                            for v in range(col_pack):
                                t = f"{v}" if row_pack == 1 else f"{u}{v}"
                                lines_f.append(
                                    f"  %{tag_s}_ff{t} = call fast float @air.convert.f.f32.s.i32(i32 %{dig_pfx}s{t}) #11\n"
                                    f"  %{tag_s}_fm{t} = fmul fast float %{tag_s}_ff{t}, %{tag_s}_sw{v}\n"
                                    f"{ct_lo.ptr(f'%{tag_s}_fp{t}', f'%facc{t}_raw', idx_v)}\n"
                                    f"  %{tag_s}_fpf{t} = bitcast i8* %{tag_s}_fp{t} to float*\n"
                                    f"  %{tag_s}_fo{t} = load float, float* %{tag_s}_fpf{t}, align 4\n"
                                    f"  %{tag_s}_fn{t} = fadd fast float %{tag_s}_fo{t}, %{tag_s}_fm{t}\n"
                                    f"  store float %{tag_s}_fn{t}, float* %{tag_s}_fpf{t}, align 4\n"
                                )
                        return "".join(lines_f)

                    if s_single:
                        fold_ir = (
                            f"{ct_lo.ptr(f'%{s_pfx}_fcp', '%c_raw', f'%{s_pfx}_fi')}\n  %{s_pfx}_fcpi = bitcast i8* %{s_pfx}_fcp to i32*\n  %{s_pfx}_fci = load i32, i32* %{s_pfx}_fcpi, align 4\n"
                            f"{_emit_radix_extract_ir(f'%{s_pfx}_fci', pack_mode, s_ba, s_bw, f'{s_pfx}_f')}"
                            f"{_mmr_sw_and_facc(f'%{s_pfx}_fi', f'{s_pfx}_f', f'{s_pfx}_fl')}"
                        )
                        s_sk_ir = f"  %{s_pfx}_skoff = mul nuw i64 %gz64, {skl_s}\n" if is_sk else ""
                        s_xr_ir = (
                            f"  %{s_pfx}_xr0 = add nuw i64 %x_row0, {sk0}\n  %{s_pfx}_xr = add nuw i64 %{s_pfx}_xr0, %{s_pfx}_skoff\n"
                            if is_sk else f"  %{s_pfx}_xr = add nuw i64 %x_row0, {sk0}\n"
                        )
                        s_wr_ir = (
                            f"  %{s_pfx}_wr0 = mul nuw i64 %col0_64, {skl}\n  %{s_pfx}_wr = add nuw i64 %{s_pfx}_wr0, %{s_pfx}_skoff\n"
                            if is_sk else f"  %{s_pfx}_wr = mul nuw i64 %col0_64, {skl}\n"
                        )
                        parts_mmr.append(
                            f"mrs{si}_ent:\n{g_ld}{sw_tg_pre}{s_sk_ir}"
                            f"{s_xr_ir}"
                            f"  %{s_pfx}_xp = getelementptr inbounds i8, i8 addrspace(1)* %{bnm['A_lo']}, i64 %{s_pfx}_xr\n"
                            f"{_emit_tensor_init_2d('A', f'%{s_pfx}_xp', skl_s, ext_m_lo, 1, eff_alo_s, tc_i8)}\n"
                            f"{s_wr_ir}"
                            f"  %{s_pfx}_wp = getelementptr inbounds i8, i8 addrspace(1)* %{w_arg}, i64 %{s_pfx}_wr\n"
                            f"{_emit_tensor_init_2d('B', f'%{s_pfx}_wp', skl_s, ext_n_lo, 1, skl, tc_i8)}\n"
                            f"{_ct_run(op_run, '%desc', '%tA_raw', '%tB_raw', '%c_base', '%nt')}\n"
                            f"  br label %{s_pfx}_fold_hdr\n"
                            f"{s_pfx}_fold_hdr:\n  %{s_pfx}_fi = phi i16 [ 0, %{ent_prev} ], [ %{s_pfx}_fi_n, %{s_pfx}_fold_body ]\n  %{s_pfx}_fdn = icmp eq i16 %{s_pfx}_fi, %num_el\n  br i1 %{s_pfx}_fdn, label %{nxt_lbl}, label %{s_pfx}_fold_body\n"
                            f"{s_pfx}_fold_body:\n{fold_ir}  %{s_pfx}_fi_n = add nuw i16 %{s_pfx}_fi, 1\n  br label %{s_pfx}_fold_hdr, !llvm.loop !99\n"
                        )
                    else:
                        k_cur_arg: Any = s_eff_kw if use_static_mmr_k else f"%{s_pfx}_k_cur"
                        mmr_k_init = (
                            f"  %{s_pfx}_sk0 = mul nuw i32 %gz, {skl_s}\n  %{s_pfx}_sk1 = add nuw i32 %{s_pfx}_sk0, {skl_s}\n"
                            if is_sk else ""
                        )
                        mmr_k0_v, mmr_k1_v = (f"%{s_pfx}_sk0", f"%{s_pfx}_sk1") if is_sk else ("0", str(skl))
                        k_cur_ir = (
                            ""
                            if use_static_mmr_k else
                            f"  %{s_pfx}_k_rem = sub nuw i32 {mmr_k1_v}, %{s_pfx}_k0\n  %{s_pfx}_k_lt = icmp ult i32 %{s_pfx}_k_rem, {s_eff_kw}\n  %{s_pfx}_k_cur = select i1 %{s_pfx}_k_lt, i32 %{s_pfx}_k_rem, i32 {s_eff_kw}\n"
                        )
                        ext_fold_ir = (
                            f"{ct_lo.ptr(f'%{s_pfx}_cp', '%c_raw', f'%{s_pfx}_ei')}\n  %{s_pfx}_cpi = bitcast i8* %{s_pfx}_cp to i32*\n  %{s_pfx}_ci = load i32, i32* %{s_pfx}_cpi, align 4\n"
                            f"{_emit_radix_extract_ir(f'%{s_pfx}_ci', pack_mode, s_ba, s_bw, f'{s_pfx}_e')}"
                            f"{_mmr_sw_and_facc(f'%{s_pfx}_ei', f'{s_pfx}_e', f'{s_pfx}_ef')}"
                        )
                        mmr_km_chk = (
                            f"{s_pfx}_k_chk:\n  %{s_pfx}_kabs = add nuw i32 %{s_pfx}_k0, {sk0}\n"
                            + _km_guard_ir(f"%{s_pfx}_kabs", f"{s_pfx}_k_body", f"{s_pfx}_k_latch", pfx=f"{s_pfx}_km")
                        ) if smb > 0 else ""
                        mmr_k_tgt = f"{s_pfx}_k_chk" if smb > 0 else f"{s_pfx}_k_body"
                        parts_mmr.append(
                            f"mrs{si}_ent:\n{g_ld}{sw_tg_pre}{mmr_k_init}"
                            f"  %{s_pfx}_xr = add nuw i64 %x_row0, {sk0}\n"
                            f"  %{s_pfx}_wr = mul nuw i64 %col0_64, {skl}\n"
                            f"  br label %{s_pfx}_k_hdr\n"
                            f"{s_pfx}_k_hdr:\n  %{s_pfx}_k0 = phi i32 [ {mmr_k0_v}, %{ent_prev} ], [ %{s_pfx}_k0_n, %{s_pfx}_k_latch ]\n  %{s_pfx}_k_dn = icmp uge i32 %{s_pfx}_k0, {mmr_k1_v}\n  br i1 %{s_pfx}_k_dn, label %{nxt_lbl}, label %{mmr_k_tgt}\n"
                            f"{mmr_km_chk}{s_pfx}_k_body:\n{k_cur_ir}  %{s_pfx}_k0_64 = zext i32 %{s_pfx}_k0 to i64\n"
                            f"  %{s_pfx}_xo = add nuw i64 %{s_pfx}_xr, %{s_pfx}_k0_64\n  %{s_pfx}_xp = getelementptr inbounds i8, i8 addrspace(1)* %{bnm['A_lo']}, i64 %{s_pfx}_xo\n{_emit_tensor_init_2d('A', f'%{s_pfx}_xp', k_cur_arg, ext_m_lo, 1, eff_alo_s, tc_i8)}\n"
                            f"  %{s_pfx}_wo = add nuw i64 %{s_pfx}_wr, %{s_pfx}_k0_64\n  %{s_pfx}_wp = getelementptr inbounds i8, i8 addrspace(1)* %{w_arg}, i64 %{s_pfx}_wo\n{_emit_tensor_init_2d('B', f'%{s_pfx}_wp', k_cur_arg, ext_n_lo, 1, skl, tc_i8)}\n"
                            f"{_ct_run(op_run, '%desc', '%tA_raw', '%tB_raw', '%c_base', '%nt')}\n  br label %{s_pfx}_ext_hdr\n"
                            f"{s_pfx}_ext_hdr:\n  %{s_pfx}_ei = phi i16 [ 0, %{s_pfx}_k_body ], [ %{s_pfx}_ei_n, %{s_pfx}_ext_body ]\n  %{s_pfx}_ext_dn = icmp eq i16 %{s_pfx}_ei, %num_el\n  br i1 %{s_pfx}_ext_dn, label %{s_pfx}_k_latch, label %{s_pfx}_ext_body\n"
                            f"{s_pfx}_ext_body:\n{ext_fold_ir}  %{s_pfx}_ei_n = add nuw i16 %{s_pfx}_ei, 1\n  br label %{s_pfx}_ext_hdr, !llvm.loop !99\n"
                            f"{s_pfx}_k_latch:\n  %{s_pfx}_k0_n = add nuw i32 %{s_pfx}_k0, {s_eff_kw}\n  br label %{s_pfx}_k_hdr, !llvm.loop !98\n"
                        )
                bulk_ir = "".join(parts_mmr)
            elif is_mr and not single_shot:
                zero_body = "".join(f"{ct_lo.ptr(f'%z{t}p', f'%acc{t}_raw', '%zi')}\n  %z{t}i = bitcast i8* %z{t}p to i32*\n  store i32 0, i32* %z{t}i, align 4\n" for t in mr_lanes)
                acc_add = "".join(f"{ct_lo.ptr(f'%a{t}p', f'%acc{t}_raw', '%ei')}\n  %a{t}i = bitcast i8* %a{t}p to i32*\n  %a{t}o = load i32, i32* %a{t}i, align 4\n  %a{t}n = add nsw i32 %a{t}o, %e_s{t}\n  store i32 %a{t}n, i32* %a{t}i, align 4\n" for t in mr_lanes)
                km_chk_mr = (f"k_chk:\n{_km_guard_ir('%k0', 'k_body', 'k_latch')}") if smb > 0 else ""
                k_hdr_tgt = "k_chk" if smb > 0 else "k_body"
                mr_k_cur_arg: Any = eff_kwin if use_static_mr_k else "%k_cur"
                mr_sk_init = f"  %sk_k0 = mul nuw i32 %gz, {k_lo_slice}\n  %sk_k1 = add nuw i32 %sk_k0, {k_lo_slice}\n" if is_sk else ""
                mr_k0_v, mr_k1_v = ("%sk_k0", "%sk_k1") if is_sk else ("0", str(k_lo))
                mr_k_cur_ir = (
                    ""
                    if use_static_mr_k else
                    f"  %k_rem = sub nuw i32 {mr_k1_v}, %k0\n  %k_lt = icmp ult i32 %k_rem, {eff_kwin}\n  %k_cur = select i1 %k_lt, i32 %k_rem, i32 {eff_kwin}\n"
                )
                if sparse_gather_a:
                    mr_a_ir = (
                        _emit_sparse_a_gather_ir(BM, eff_kwin, max_wg, f"%{bnm['A_lo']}", eff_alo_s, eff_alo_off, "%k0_64", sm_tok, LM, "%sma0_el", ext_m_lo, False, "mrag").replace("{PREV}", "k_body")
                        + "  call void @air.wg.barrier(i32 2, i32 1) #15\n"
                        + f"{_emit_tensor_init_2d('A', '%sma0_i8', mr_k_cur_arg, ext_m_lo, 1, eff_kwin, tc_i8, space='local')}\n"
                    )
                    mr_k_end_bar = "  call void @air.wg.barrier(i32 2, i32 1) #15\n"
                    mr_ext_prev = "mrag_done"
                else:
                    mr_a_ir = f"  %x_off = add nuw i64 %x_row, %k0_64\n  %x_p = getelementptr inbounds i8, i8 addrspace(1)* %{bnm['A_lo']}, i64 %x_off\n{_emit_tensor_init_2d('A', '%x_p', mr_k_cur_arg, ext_m_lo, 1, eff_alo_s, tc_i8)}\n"
                    mr_k_end_bar = ""
                    mr_ext_prev = "k_body"
                bulk_ir = (
                    f"{sma_init_ir}{mr_sk_init}  %x_row0 = mul nuw i64 %row0_64, {eff_alo_s}\n  %x_row = add nuw i64 %x_row0, {eff_alo_off}\n  %w_row = mul nuw i64 %col0_64, {k_lo}\n"
                    f"{lo_ct_init}\n" + "".join(f"{ct_lo.init(f'%acc{t}_raw', '%nt')}\n" for t in mr_lanes)
                    + "  br label %z0_hdr\n"
                    f"z0_hdr:\n  %zi = phi i16 [ 0, %bulk_start ], [ %zi_n, %z0_body ]\n  %z0_dn = icmp eq i16 %zi, %num_el\n  br i1 %z0_dn, label %k_hdr, label %z0_body\nz0_body:\n{zero_body}  %zi_n = add nuw i16 %zi, 1\n  br label %z0_hdr, !llvm.loop !99\n"
                    f"k_hdr:\n  %k0 = phi i32 [ {mr_k0_v}, %z0_hdr ], [ %k0_n, %k_latch ]\n  %k_dn = icmp uge i32 %k0, {mr_k1_v}\n  br i1 %k_dn, label %bulk_done, label %{k_hdr_tgt}\n{km_chk_mr}k_body:\n"
                    f"{mr_k_cur_ir}  %k0_64 = zext i32 %k0 to i64\n"
                    f"{mr_a_ir}"
                    f"  %w_off = add nuw i64 %w_row, %k0_64\n  %w_p = getelementptr inbounds i8, i8 addrspace(1)* %{bnm['W_data']}, i64 %w_off\n{_emit_tensor_init_2d('B', '%w_p', mr_k_cur_arg, ext_n_lo, 1, k_lo, tc_i8)}\n"
                    f"{_ct_run(op_run, '%desc', '%tA_raw', '%tB_raw', '%c_base', '%nt')}\n{mr_k_end_bar}  br label %ext_hdr\next_hdr:\n"
                    f"  %ei = phi i16 [ 0, %{mr_ext_prev} ], [ %ei_n, %ext_body ]\n  %ext_dn = icmp eq i16 %ei, %num_el\n  br i1 %ext_dn, label %k_latch, label %ext_body\next_body:\n"
                    f"{ct_lo.ptr('%cp', '%c_raw', '%ei')}\n  %cp_i = bitcast i8* %cp to i32*\n  %ci = load i32, i32* %cp_i, align 4\n{_emit_radix_extract_ir('%ci', pack_mode, base_a, base_w, 'e_')}{acc_add}  %ei_n = add nuw i16 %ei, 1\n  br label %ext_hdr, !llvm.loop !99\n"
                    f"k_latch:\n  %k0_n = add nuw i32 %k0, {eff_kwin}\n  br label %k_hdr, !llvm.loop !98\n"
                )
            elif use_direct_tiled:
                blo_rb = (k_lo // 2) if b_is_i4 else k_lo
                if sparse_gather_a:
                    a_tile_ir = (
                        _emit_sparse_a_gather_ir(BM, a_bk, max_wg, f"%{bnm['A_lo']}", eff_alo_s, eff_alo_off, "%k0_64", sm_tok, LM, "%sma0_el", ext_m_lo, is_bf16, "dag").replace("{PREV}", "k_body")
                        + "  call void @air.wg.barrier(i32 2, i32 1) #15\n"
                        + f"{_emit_tensor_init_2d('A', '%sma0_i8', a_bk, ext_m_lo, 1, a_bk, tc_a_lo, space='local')}\n"
                    )
                    end_bar = "  call void @air.wg.barrier(i32 2, i32 1) #15\n"
                else:
                    a_gep_ir = (
                        f"  %x_off = add nuw i64 %x_row, %k0_64\n  %x_bfp = getelementptr inbounds bfloat, bfloat addrspace(1)* %{bnm['A_lo']}, i64 %x_off\n  %x_p = bitcast bfloat addrspace(1)* %x_bfp to i8 addrspace(1)*\n"
                        if is_bf16 else
                        f"  %x_off = add nuw i64 %x_row, %k0_64\n  %x_p = getelementptr inbounds i8, i8 addrspace(1)* %{bnm['A_lo']}, i64 %x_off\n"
                    )
                    a_tile_ir = f"{a_gep_ir}{_emit_tensor_init_2d('A', '%x_p', a_bk, ext_m_lo, 1, eff_alo_s, tc_a_lo)}\n"
                    end_bar = ""
                w_k_off = "  %wk0 = lshr i64 %k0_64, 1\n  %w_off = add nuw i64 %w_row, %wk0\n" if b_is_i4 else "  %w_off = add nuw i64 %w_row, %k0_64\n"
                b_gep_ir = (
                    f"{w_k_off}  %w_bfp = getelementptr inbounds bfloat, bfloat addrspace(1)* %{bnm['W_data']}, i64 %w_off\n  %w_p = bitcast bfloat addrspace(1)* %w_bfp to i8 addrspace(1)*\n"
                    if is_bf16 else
                    f"{w_k_off}  %w_p = getelementptr inbounds i8, i8 addrspace(1)* %{bnm['W_data']}, i64 %w_off\n"
                )
                km_chk_dt = f"k_chk:\n{_km_guard_ir('%k0', 'k_body', 'k_latch')}" if smb > 0 else ""
                dt_tgt = "k_chk" if smb > 0 else "k_body"
                dt_sk_init = f"  %dt_k0 = mul nuw i32 %gz, {k_lo_slice}\n  %dt_k1 = add nuw i32 %dt_k0, {k_lo_slice}\n" if is_sk else ""
                dt_k0_v, dt_k1_v = ("%dt_k0", "%dt_k1") if is_sk else ("0", str(k_lo))
                bulk_ir = (
                    f"{sma_init_ir}{dt_sk_init}  %x_row0 = mul nuw i64 %row0_64, {eff_alo_s}\n  %x_row = add nuw i64 %x_row0, {eff_alo_off}\n  %w_row = mul nuw i64 %col0_64, {blo_rb}\n"
                    f"{lo_ct_init}\n  br label %z_sm_hdr\n"
                    f"{ct_lo.zero_loop('z_sm_hdr', 'z_sm_body', '%bulk_start', 'k_hdr', '%c_raw', is_f32=is_bf16)}\n"
                    f"k_hdr:\n  %k0 = phi i32 [ {dt_k0_v}, %z_sm_hdr ], [ %k0_n, %k_latch ]\n  %k_dn = icmp uge i32 %k0, {dt_k1_v}\n  br i1 %k_dn, label %bulk_done, label %{dt_tgt}\n"
                    f"{km_chk_dt}"
                    f"k_body:\n  %k0_64 = zext i32 %k0 to i64\n"
                    f"{a_tile_ir}"
                    f"{b_gep_ir}{_emit_tensor_init_2d('B', '%w_p', a_bk, ext_n_lo, 1, k_lo, tc_b_lo)}\n"
                    f"{_ct_run(op_run, '%desc', '%tA_raw', '%tB_raw', '%c_base', '%nt')}\n{end_bar}  br label %k_latch\n"
                    f"k_latch:\n  %k0_n = add nuw i32 %k0, {a_bk}\n  br label %k_hdr, !llvm.loop !98\n"
                )
            else:
                if is_sk:
                    if trans_a or (not trans_b):
                        raise ValueError(f"emit_nax_composed_gemm({name!r}): direct split_k={sk} requires trans_a=False, trans_b=True")
                    blo_rb = (k_lo // 2) if b_is_i4 else k_lo
                    blo_sk_s = (k_lo_slice // 2) if b_is_i4 else k_lo_slice
                    if is_bf16:
                        a_ptr_ir = (
                            f"  %sk_ka = mul nuw i64 %gz64, {k_lo_slice}\n"
                            f"  %alo_r0 = mul nuw i64 %row0_64, {eff_alo_s}\n  %alo_off0 = add nuw i64 %alo_r0, {eff_alo_off}\n  %alo_off = add nuw i64 %alo_off0, %sk_ka\n"
                            f"  %alo_bfp = getelementptr inbounds bfloat, bfloat addrspace(1)* %{bnm['A_lo']}, i64 %alo_off\n  %alo_p = bitcast bfloat addrspace(1)* %alo_bfp to i8 addrspace(1)*\n"
                        )
                        b_ptr_ir = (
                            f"  %blo_r0 = mul nuw i64 %col0_64, {blo_rb}\n  %blo_off = add nuw i64 %blo_r0, %sk_ka\n"
                            f"  %blo_bfp = getelementptr inbounds bfloat, bfloat addrspace(1)* %{bnm['W_data']}, i64 %blo_off\n  %blo_p = bitcast bfloat addrspace(1)* %blo_bfp to i8 addrspace(1)*\n"
                        )
                    else:
                        a_ptr_ir = (
                            f"  %sk_ka = mul nuw i64 %gz64, {k_lo_slice}\n"
                            f"  %alo_r0 = mul nuw i64 %row0_64, {eff_alo_s}\n  %alo_off0 = add nuw i64 %alo_r0, {eff_alo_off}\n  %alo_off = add nuw i64 %alo_off0, %sk_ka\n"
                            f"  %alo_p = getelementptr inbounds i8, i8 addrspace(1)* %{bnm['A_lo']}, i64 %alo_off\n"
                        )
                        b_ptr_ir = (
                            f"  %sk_kb = mul nuw i64 %gz64, {blo_sk_s}\n"
                            f"  %blo_r0 = mul nuw i64 %col0_64, {blo_rb}\n  %blo_off = add nuw i64 %blo_r0, %sk_kb\n"
                            f"  %blo_p = getelementptr inbounds i8, i8 addrspace(1)* %{bnm['W_data']}, i64 %blo_off\n"
                        )
                    ab_ir = (
                        f"{a_ptr_ir}{_emit_tensor_init_2d('A', '%alo_p', k_lo_slice, ext_m_lo, 1, eff_alo_s, tc_a_lo)}\n"
                        f"{b_ptr_ir}{_emit_tensor_init_2d('B', '%blo_p', k_lo_slice, ext_n_lo, 1, k_lo, tc_b_lo)}\n"
                    )
                elif k_hi_i == 0 and not is_mr:
                    ab_ir = _emit_nax_ab_tensors(
                        K=K, N=N, k_len=K, ext_m=ext_m_lo, ext_n=ext_n_lo, is_bf16=is_bf16, b_is_i4=b_is_i4,
                        tc_a=tc_a_lo, tc_b=tc_b_lo, trans_a=trans_a, trans_b=trans_b, m_stride=M_exact,
                        buf_a=f"%{bnm['A_lo']}", buf_b=f"%{bnm['W_data']}",
                        a_sr=eff_alo_s, a_sc=eff_alo_sc, a_off=eff_alo_off,
                        b_sr=lay_b_sr, b_sc=lay_b_sc, b_off=lay_b_off,
                    )
                else:
                    blo_rb = (k_lo // 2) if b_is_i4 else k_lo
                    ab_ir = (
                        f"  %alo_r0 = mul nuw i64 %row0_64, {eff_alo_s}\n  %alo_off = add nuw i64 %alo_r0, {eff_alo_off}\n"
                        f"  %alo_p = getelementptr inbounds i8, i8 addrspace(1)* %{bnm['A_lo']}, i64 %alo_off\n{_emit_tensor_init_2d('A', '%alo_p', k_lo, ext_m_lo, eff_alo_sc, eff_alo_s, tc_i8)}\n"
                        f"  %blo_off = mul nuw i64 %col0_64, {blo_rb}\n  %blo_p = getelementptr inbounds i8, i8 addrspace(1)* %{bnm['W_data']}, i64 %blo_off\n{_emit_tensor_init_2d('B', '%blo_p', k_lo, ext_n_lo, 1, k_lo, tc_b_lo)}\n"
                    )
                bulk_ir = f"{ab_ir}{lo_ct_init}\n{_ct_run(op_run, '%desc', '%tA_raw', '%tB_raw', '%c_base', '%nt')}\n  br label %bulk_done\n"
        else:
            assert sram_budget_bytes is not None
            lut_budget = max(0, int(lut_budget_bytes)) if lut_budget_bytes is not None else (int(plan.lut_sram_bytes) if (plan is not None and int(getattr(plan, "lut_sram_bytes", 0)) > 0) else max(0, int(sram_budget_bytes) - aux_sram - work_sram))
            sb_el_ty = "i8" if is_i8 else "bfloat"
            sb_base_init = (
                f"  %smc_alias_sb = getelementptr inbounds [{LM * LN} x float], [{LM * LN} x float] addrspace(3)* {sm_c}, i64 0, i64 0\n"
                f"  %sb0_el = bitcast float addrspace(3)* %smc_alias_sb to i8 addrspace(3)*\n"
                f"  call void @llvm.lifetime.start.p3i8(i64 {LM * LN * 4}, i8 addrspace(3)* %sb0_el)\n"
                f"  %sb1_el = getelementptr inbounds i8, i8 addrspace(3)* %sb0_el, i64 {BN * eff_bk}\n"
                f"  %sb0_i8 = getelementptr inbounds i8, i8 addrspace(3)* %sb0_el, i64 0\n"
                f"  %sb1_i8 = getelementptr inbounds i8, i8 addrspace(3)* %sb1_el, i64 0\n"
                if eff_alias else
                f"  %sb0_el = getelementptr inbounds [{sb_alloc_elems} x {sb_el_ty}], [{sb_alloc_elems} x {sb_el_ty}] addrspace(3)* {sm_sb}, i64 0, i64 0\n"
                f"  %sb1_el = getelementptr inbounds {sb_el_ty}, {sb_el_ty} addrspace(3)* %sb0_el, i64 {BN * eff_bk}\n"
                + (
                    "  %sb0_i8 = getelementptr inbounds i8, i8 addrspace(3)* %sb0_el, i64 0\n  %sb1_i8 = getelementptr inbounds i8, i8 addrspace(3)* %sb1_el, i64 0\n"
                    if is_i8 else
                    "  %sb0_i8 = bitcast bfloat addrspace(3)* %sb0_el to i8 addrspace(3)*\n  %sb1_i8 = bitcast bfloat addrspace(3)* %sb1_el to i8 addrspace(3)*\n"
                )
            )
            _ptg_ag = (lambda kv, dst_p, pf, prev_b: _emit_sparse_a_gather_ir(BM, eff_bk, max_wg, f"%{bnm['A_lo']}", eff_alo_s, 0, kv, sm_tok, LM, dst_p, ext_m_lo, (not is_i8), pf).replace("{PREV}", prev_b)) if sparse_gather_a else None
            st_blocks, tg_lut_globals, tg_lut_preload, used_lut = _emit_nax_pipelined_tg_strata(
                name, eff_strata, N=N, BN=BN, nsg=nsg, eff_bk=eff_bk, target_atom=(ExecCodomain.I8 if is_i8 else ExecCodomain.BF16),
                sb0_ptr="%sb0_el", sb1_ptr="%sb1_el", a_buf=f"%{bnm['A_lo']}", a_stride=eff_alo_s, ext_m=ext_m_lo,
                tc_a=tc_a_lo, tc_b=tc_b_lo, lut_budget=lut_budget, done_lbl="bulk_done", ext_n=ext_n_lo,
                sm_invsw=(sm_invsw if uses_e4m3 else ""), a_gather_fn=_ptg_ag, split_k=sk,
                a_col_stride=eff_alo_sc,
            )
            if sram_budget_bytes is not None and (aux_sram + work_sram + used_lut) > int(sram_budget_bytes):
                raise ValueError(f"NAX pipelined TG GEMM SRAM ({aux_sram + work_sram + used_lut} B) exceeds sram_budget_bytes={sram_budget_bytes}")
            tg_a_e0, tg_a_e1, tg_a_s0, tg_a_s1 = (ext_m_lo, eff_bk, eff_alo_s, eff_alo_sc) if (trans_a and not sparse_gather_a) else (eff_bk, ext_m_lo, eff_alo_sc if not sparse_gather_a else 1, eff_bk if sparse_gather_a else eff_alo_s)
            alo_base_ir = (
                f"  %alo_row_base0 = mul nuw i64 %row0_64, {eff_alo_s}\n  %alo_row_base = add nuw i64 %alo_row_base0, {eff_alo_off}\n"
                if eff_alo_off else
                f"  %alo_row_base = mul nuw i64 %row0_64, {eff_alo_s}\n"
            )
            bulk_ir = (
                f"{sma_init_ir}  %sg = lshr i32 %tid, 5\n  %lane = and i32 %tid, 31\n  %lane2 = shl nuw i32 %lane, 1\n"
                f"{alo_base_ir}{sb_base_init}"
                f"  store i32 {tg_a_e0}, i32* %eA0, align 4\n  store i32 {tg_a_e1}, i32* %eA1, align 4\n  store i32 {tg_a_s0}, i32* %sA0, align 4\n  store i32 {tg_a_s1}, i32* %sA1, align 4\n"
                f"  store i32 {eff_bk}, i32* %eB0, align 4\n  store i32 {BN}, i32* %eB1, align 4\n  store i32 1, i32* %sB0, align 4\n  store i32 {eff_bk}, i32* %sB1, align 4\n"
                f"{_ct_tensor_init('local', '%tB', '%sb0_i8', '%eB_p', '%sB_p', tc_b_lo)}\n  %tB1 = bitcast i8* %tB1_raw to %struct._tensor_t*\n{_ct_tensor_init('local', '%tB1', '%sb1_i8', '%eB_p', '%sB_p', tc_b_lo)}\n"
                f"{lo_ct_init}\n  br label %z_lo_hdr\n{ct_lo.zero_loop('z_lo_hdr', 'z_lo_body', '%bulk_start', 's0_pre', '%c_raw', is_f32=(not is_i8))}\n"
                f"{chr(10).join(st_blocks)}\n"
            )

        ab_meta_setup = "" if ((not is_sk) and (not has_tg_micro) and k_hi_i == 0 and not is_mr and not use_direct_tiled) else f"{_emit_tensor_meta_setup('A', None, None)}\n{_emit_tensor_meta_setup('B', None, None)}\n"
        hi_decls = f"{ct_hi.desc_const(desc_hi)}\n{ct_hi.sz_fn(sz_hi, sg_sh)}\n" if ct_hi is not None else ""
        hi_allocas = f"  %d_hi = alloca {_DESC_TY}, align 4\n  %tC_raw = alloca i8, i64 %tsz, align 8\n  %hsz = tail call i64 {sz_hi}() #11\n  %chi_raw = alloca i8, i64 %hsz, align 4\n{_emit_strided_allocas('C')}\n" if ct_hi is not None else ""
        w_hi_v, a_hi_v = f"%{bnm['W_hi']}", f"%{bnm['A_hi']}"
        if ct_hi is not None and sparse_gather_a:
            hi_prev_blk = "bulk_done" if eff_alias else "hi_pre_entry"
            hi_ag_ir = (
                ("" if eff_alias else "  br label %hi_pre_entry\nhi_pre_entry:\n")
                + f"  %smahi_base = getelementptr inbounds [{LM * k_hi_i} x bfloat], [{LM * k_hi_i} x bfloat] addrspace(3)* {sm_ahi}, i64 0, i64 0\n"
                + _emit_sparse_a_gather_ir(LM, k_hi_i, max_wg, a_hi_v, eff_ahi_s, 0, "0", sm_tok, LM, "%smahi_base", ext_m_hi, True, "hiag").replace("{PREV}", hi_prev_blk)
                + "  call void @air.wg.barrier(i32 2, i32 1) #15\n"
            )
            hi_run_ir = (
                f"{hi_ag_ir}{_emit_bf16_hi_stratum_to_smem(ct_hi, desc_hi, sm_c, eff_ahi_s, k_hi_i, w_hi_v, tc_bf16, tc_f32, a_buf=a_hi_v, row_off_64=lrow64, col_off_64=lcol64, ext_m=ext_m_hi, ext_n=ext_n_hi, a_local_ptr='%smahi_base')}\n"
                f"  call void @air.wg.barrier(i32 2, i32 1) #15\n"
            )
        else:
            hi_run_ir = (
                f"{_emit_bf16_hi_stratum_to_smem(ct_hi, desc_hi, sm_c, eff_ahi_s, k_hi_i, w_hi_v, tc_bf16, tc_f32, a_buf=a_hi_v, row_off_64=lrow64, col_off_64=lcol64, ext_m=ext_m_hi, ext_n=ext_n_hi)}\n"
                f"  call void @air.wg.barrier(i32 2, i32 1) #15\n"
            ) if ct_hi is not None else ""
        pre_bulk_hi = hi_run_ir if (ct_hi is not None and not eff_alias) else ""
        post_bulk_hi = (
            f"  call void @air.wg.barrier(i32 2, i32 1) #15\n"
            f"  call void @llvm.lifetime.end.p3i8(i64 {LM * LN * 4}, i8 addrspace(3)* %sb0_el)\n"
            f"  call void @llvm.lifetime.start.p3i8(i64 {LM * LN * 4}, i8 addrspace(3)* %sb0_el)\n"
            f"{hi_run_ir}"
        ) if (ct_hi is not None and eff_alias) else ""

        # Stage 5 + 6: Epilogue ⊗ Publish
        need_coord = is_i8 or pub_mode or (not eff_coop_store) or (k_hi_i > 0)
        coord_al = "  %coord = alloca [2 x i32], align 4\n" if need_coord else ""
        d_al = f"  %dsz = tail call i64 {sz_d}() #11\n  %d_raw = alloca i8, i64 %dsz, align 2\n" if (eff_coop_store or accum_out) else ""
        d_sz_def = f"{ct_d.sz_fn(sz_d, sg_sh)}\n" if (eff_coop_store or accum_out) else ""
        tY_ext_al = f"{_emit_strided_allocas('Y')}\n" if (eff_coop_store or accum_out) else ""
        tY_raw_al = "  %tY_raw = alloca i8, i64 %tsz, align 8\n" if (eff_coop_store or accum_out) else ""
        tY_init = _emit_out_tensor_b16("Y", f"%{bnm['O']}", N, ext_m_hi, ext_n_hi, tc_bf16, col_off_64=out_col64, o_sr=lay_o_sr, o_sc=lay_o_sc, o_off=lay_o_off) if (eff_coop_store or accum_out) else ""

        pub_base_ir, sm_pub_ptr, strided_f32 = "", "%sm_pub_base", (k_hi_i > 0)
        if vec_pub:
            if k_hi_i > 0:
                sm_pub_ptr = "%sm_pub_f32"
                pub_base_ir = f"  %sm_pub_f32 = getelementptr inbounds [{LM * LN} x float], [{LM * LN} x float] addrspace(3)* {sm_c}, i64 0, i64 0\n"
            elif has_tg_micro:
                if sb_elem_b == 2:
                    pub_base_ir = f"  %sm_pub_base = getelementptr inbounds [{sb_alloc_elems} x bfloat], [{sb_alloc_elems} x bfloat] addrspace(3)* {sm_sb}, i64 0, i64 0\n"
                else:
                    pub_base_ir = f"  %sm_pub_i8 = getelementptr inbounds [{sb_alloc_elems} x i8], [{sb_alloc_elems} x i8] addrspace(3)* {sm_sb}, i64 0, i64 0\n  %sm_pub_base = bitcast i8 addrspace(3)* %sm_pub_i8 to bfloat addrspace(3)*\n"
            else:
                pub_base_ir = f"  %sm_pub_base = getelementptr inbounds [{LM * LN} x bfloat], [{LM * LN} x bfloat] addrspace(3)* {sm_pub}, i64 0, i64 0\n"
            if is_mr and (col_pack % 2) == 0 and (LN & (LN - 1)) == 0 and not strided_f32:
                pub_base_ir += "  %sm_pub_i32 = bitcast bfloat addrspace(3)* %sm_pub_base to i32 addrspace(3)*\n"

        scale_const_hex = _f32_llvm_hex(float(scale_const)) if (scale_const is not None and abs(float(scale_const) - 1.0) > 1e-12) else None
        def _epi_fin(src_f: str, tag: str) -> Tuple[str, str]:
            ir_s = f"  %{tag}_sc = fmul fast float {src_f}, {scale_const_hex}\n" if scale_const_hex else f"  %{tag}_sc = fadd fast float {src_f}, 0.000000e+00\n"
            return ir_s + _emit_nax_epilogue_f32(f"%{tag}_sc", has_softcap, epilogue_spec, tag, f"%{tag}_fin"), f"%{tag}_fin"

        coord_ld = (f"{ct_lo.coord('%c_raw', '%i', '%coord_i8', dt_i32, '%nt')}\n  %lc = load i32, i32* %coord_0, align 4\n  %lr = load i32, i32* %coord_1, align 4\n") if need_coord else ""
        if not is_mr:
            if is_bf16:
                bf_coord64 = "  %lr64 = zext i32 %lr to i64\n  %lc64 = zext i32 %lc to i64\n" if need_coord else ""
                val_ir = f"{coord_ld}{bf_coord64}{ct_lo.ptr('%cp', '%c_raw', '%i')}\n  %cp_f = bitcast i8* %cp to float*\n  %val_f = load float, float* %cp_f, align 4\n"
            else:
                sc_ld_epi = (
                    _emit_scale_ld(scales_in_tg, sm_sx, LM, f"%{bnm['sA']}", "%row0_64", "%lr64", "%sx", "sx1")
                    + _emit_scale_ld(scales_in_tg, sm_sw, LN, f"%{bnm['sW']}", "%col0_64", "%lc64", "%sw", "sw1")
                )
                hi_add = (
                    f"  %sm_row = shl nuw i64 %lr64, {ln_sh}\n  %sm_idx = or i64 %sm_row, %lc64\n"
                    f"  %sm_p = getelementptr inbounds [{LM * LN} x float], [{LM * LN} x float] addrspace(3)* {sm_c}, i64 0, i64 %sm_idx\n"
                    f"  %hi_v0 = load float, float addrspace(3)* %sm_p, align 4\n"
                    + ("  %hi_v = select i1 %sk_is0, float %hi_v0, float 0.000000e+00\n" if is_sk else "  %hi_v = fadd fast float %hi_v0, 0.000000e+00\n")
                    + "  %val_f = fadd fast float %hi_v, %lo_sc\n"
                    if k_hi_i > 0 else "  %val_f = fadd fast float %lo_sc, 0.000000e+00\n"
                )
                val_ir = (
                    f"{coord_ld}  %lr64 = zext i32 %lr to i64\n  %lc64 = zext i32 %lc to i64\n"
                    f"{ct_lo.ptr('%cp', '%c_raw', '%i')}\n  %cp_i = bitcast i8* %cp to i32*\n  %ci = load i32, i32* %cp_i, align 4\n"
                    f"  %cf = call fast float @air.convert.f.f32.s.i32(i32 %ci) #11\n{sc_ld_epi}  %m0 = fmul fast float %cf, %sx\n  %lo_sc = fmul fast float %m0, %sw\n{hi_add}"
                )
            if is_sk:
                pguard_sk = f"  %mok = icmp ult i32 %lr, {ext_m_hi}\n  %nok = icmp ult i32 %lc, {ext_n_hi}\n  %inb = and i1 %mok, %nok\n  br i1 %inb, label %epi_st, label %epi_latch\nepi_st:\n" if pred else ""
                epi_body = (
                    f"{val_ir}{pguard_sk}  %gm_o = add nuw i64 %row0_64, %lr64\n  %gn_o = add nuw i64 {out_col64}, %lc64\n"
                    f"  %om = mul nuw i64 %gm_o, {N}\n  %oi0 = add nuw i64 %om, %gn_o\n  %oi = add nuw i64 %sk_out_base, %oi0\n"
                    f"  %op = getelementptr inbounds float, float addrspace(1)* %PARTIAL, i64 %oi\n  store float %val_f, float addrspace(1)* %op, align 4\n"
                )
            else:
                epi_fin_ir, fin_v = _epi_fin("%pre_f", "nfx")
                acc_pre = "  %pre_f = fadd fast float %val_f, 0.000000e+00\n"
                if accum_out and not pub_mode:
                    acc_pre = f"{ct_d.ptr('%dp', '%d_raw', '%i')}\n  %dp_b = bitcast i8* %dp to bfloat*\n  %old_bf = load bfloat, bfloat* %dp_b, align 2\n  %old_f = fpext bfloat %old_bf to float\n  %pre_f = fadd fast float %old_f, %val_f\n"
                    st_ir = "  store bfloat %bf, bfloat* %dp_b, align 2\n"
                elif slc_out and not accum_out:
                    st_ir = _emit_pub_tg_stage(ln_sh, "%bf", "%sm_pub_base", strided_f32=strided_f32) if vec_pub else _emit_pub_volatile_store(N, ext_m_hi, ext_n_hi, pred, bf_var="%bf", out_buf=f"%{bnm['O']}", col_base=out_col64)
                elif eff_coop_store:
                    st_ir = f"{ct_d.ptr('%dp', '%d_raw', '%i')}\n  %dp_b = bitcast i8* %dp to bfloat*\n  store bfloat %bf, bfloat* %dp_b, align 2\n"
                else:
                    pguard_d = f"  %mok = icmp ult i32 %lr, {ext_m_hi}\n  %nok = icmp ult i32 %lc, {ext_n_hi}\n  %inb = and i1 %mok, %nok\n  br i1 %inb, label %epi_st, label %epi_latch\nepi_st:\n" if pred else ""
                    st_ir = (
                        f"{pguard_d}  %gm_o = add nuw i64 %row0_64, %lr64\n  %gn_o = add nuw i64 {out_col64}, %lc64\n"
                        f"  %om = mul nuw i64 %gm_o, {N}\n  %oi = add nuw i64 %om, %gn_o\n"
                        f"  %op = getelementptr inbounds bfloat, bfloat addrspace(1)* %{bnm['O']}, i64 %oi\n  store bfloat %bf, bfloat addrspace(1)* %op, align 2\n"
                    )
                epi_body = f"{val_ir}{acc_pre}{epi_fin_ir}  %bf = fptrunc float {fin_v} to bfloat\n{st_ir}"
        else:
            # Mixed-radix r_a x r_w epilogue (supports 1x2, 2x2, 1x3, 2x3, 3x2, 3x3 + multi_mr + k_hi, epilogue_spec, softcap, vec_pub, pred)
            use_pair_i32 = ((col_pack % 2) == 0) and (LN & (LN - 1)) == 0
            mr_ir: List[str] = [coord_ld]
            if multi_mr:
                mr_ir.append("".join(f"{ct_lo.ptr(f'%ep_fa{t}p', f'%facc{t}_raw', '%i')}\n  %ep_fa{t}f = bitcast i8* %ep_fa{t}p to float*\n  %f{t} = load float, float* %ep_fa{t}f, align 4\n" for t in mr_lanes))
            else:
                load_lanes = (
                    f"{ct_lo.ptr('%cp', '%c_raw', '%i')}\n  %cp_i = bitcast i8* %cp to i32*\n  %ci = load i32, i32* %cp_i, align 4\n{_emit_radix_extract_ir('%ci', pack_mode, base_a, base_w, '')}"
                    if single_shot else
                    "".join(f"{ct_lo.ptr(f'%ep_a{t}p', f'%acc{t}_raw', '%i')}\n  %ep_a{t}i = bitcast i8* %ep_a{t}p to i32*\n  %s{t} = load i32, i32* %ep_a{t}i, align 4\n" for t in mr_lanes)
                )
                mr_ir.append(load_lanes)
                mr_ir += [f"  %f{t} = call fast float @air.convert.f.f32.s.i32(i32 %s{t}) #11\n" for t in mr_lanes]
            mr_ir.append("  %lc_b = add nuw i32 %lc, 0\n" if col_pack == 1 else f"  %lc_b = mul nuw i32 %lc, {col_pack}\n")
            for v in range(col_pack):
                mr_ir.append(f"  %lc_v{v} = add nuw i32 %lc_b, {v}\n  %lc64_{v} = zext i32 %lc_v{v} to i64\n")
                if not multi_mr:
                    mr_ir.append(_emit_scale_ld(scales_in_tg, sm_sw, LN, f"%{bnm['sW']}", lcol64, f"%lc64_{v}", f"%sw{v}", f"mrw{v}"))
            mr_ir.append("  %lr_b = add nuw i32 %lr, 0\n" if row_pack == 1 else f"  %lr_b = mul nuw i32 %lr, {row_pack}\n")
            for u in range(row_pack):
                mr_ir += [f"  %lr_u{u} = add nuw i32 %lr_b, {u}\n  %lr64_{u} = zext i32 %lr_u{u} to i64\n", _emit_scale_ld(scales_in_tg, sm_sx, LM, f"%{bnm['sA']}", lrow64, f"%lr64_{u}", f"%sx{u}", f"mrx{u}")]
            lane_specs = [(f"{v}" if row_pack == 1 else f"{u}{v}", u, v, f"%lr64_{u}", f"%lc64_{v}", f"%sx{u}", f"%sw{v}") for u in range(row_pack) for v in range(col_pack)]
            for lt_s, u, v, r64, c64, sxv, swv in lane_specs:
                if multi_mr:
                    mr_ir.append(f"  %lo{lt_s}_0 = fmul fast float %f{lt_s}, {sxv}\n")
                else:
                    mr_ir.append(f"  %m{lt_s}a = fmul fast float %f{lt_s}, {sxv}\n  %lo{lt_s}_0 = fmul fast float %m{lt_s}a, {swv}\n")
                if mr_unsigned and not multi_mr:
                    m_rows_mr = int(M_exact) if M_exact is not None else LM
                    gr_clamp_ir = (
                        f"  %mrb_grok{lt_s} = icmp ult i64 %mrb_gr0_{lt_s}, {m_rows_mr}\n"
                        f"  %mrb_gr{lt_s} = select i1 %mrb_grok{lt_s}, i64 %mrb_gr0_{lt_s}, i64 {max(0, m_rows_mr - 1)}\n"
                        if pred else f"  %mrb_gr{lt_s} = add nuw i64 %mrb_gr0_{lt_s}, 0\n"
                    )
                    gc_clamp_ir = (
                        f"  %mrb_gcok{lt_s} = icmp ult i64 %mrb_gc0_{lt_s}, {N}\n"
                        f"  %mrb_gc{lt_s} = select i1 %mrb_gcok{lt_s}, i64 %mrb_gc0_{lt_s}, i64 {max(0, int(N) - 1)}\n"
                        if pred_n else f"  %mrb_gc{lt_s} = add nuw i64 %mrb_gc0_{lt_s}, 0\n"
                    )
                    mr_ir.append(
                        f"  %mrb_gr0_{lt_s} = add nuw i64 {lrow64}, {r64}\n{gr_clamp_ir}  %mrb_ri{lt_s} = add nuw i64 %mrb_gr{lt_s}, {m_rows_mr}\n"
                        f"  %mrb_rp{lt_s} = getelementptr inbounds float, float addrspace(1)* %{bnm['sA']}, i64 %mrb_ri{lt_s}\n  %mrb_sa{lt_s} = load float, float addrspace(1)* %mrb_rp{lt_s}, align 4\n"
                        f"  %mrb_gc0_{lt_s} = add nuw i64 {lcol64}, {c64}\n{gc_clamp_ir}  %mrb_ci{lt_s} = add nuw i64 %mrb_gc{lt_s}, {N}\n"
                        f"  %mrb_cp{lt_s} = getelementptr inbounds float, float addrspace(1)* %{bnm['sW']}, i64 %mrb_ci{lt_s}\n  %mrb_bw{lt_s} = load float, float addrspace(1)* %mrb_cp{lt_s}, align 4\n"
                        f"  %mrb_bv0_{lt_s} = fmul fast float %mrb_sa{lt_s}, %mrb_bw{lt_s}\n"
                        + (f"  %mrb_bv{lt_s} = select i1 %sk_is0, float %mrb_bv0_{lt_s}, float 0.000000e+00\n" if is_sk else f"  %mrb_bv{lt_s} = fadd fast float %mrb_bv0_{lt_s}, 0.000000e+00\n")
                        + f"  %lo{lt_s} = fadd fast float %lo{lt_s}_0, %mrb_bv{lt_s}\n"
                    )
                else:
                    mr_ir.append(f"  %lo{lt_s} = fadd fast float %lo{lt_s}_0, 0.000000e+00\n")
                if k_hi_i > 0:
                    smr_op = f"shl nuw i64 {r64}, {ln_sh}" if ln_sh >= 0 else f"mul nuw i64 {r64}, {LN}"
                    mr_ir.append(
                        f"  %smr_{lt_s} = {smr_op}\n  %smi_{lt_s} = add nuw i64 %smr_{lt_s}, {c64}\n  %smp_{lt_s} = getelementptr inbounds [{LM * LN} x float], [{LM * LN} x float] addrspace(3)* {sm_c}, i64 0, i64 %smi_{lt_s}\n  %hiv0_{lt_s} = load float, float addrspace(3)* %smp_{lt_s}, align 4\n"
                        + (f"  %hiv_{lt_s} = select i1 %sk_is0, float %hiv0_{lt_s}, float 0.000000e+00\n" if is_sk else f"  %hiv_{lt_s} = fadd fast float %hiv0_{lt_s}, 0.000000e+00\n")
                        + f"  %pre_{lt_s} = fadd fast float %hiv_{lt_s}, %lo{lt_s}\n"
                    )
                else:
                    mr_ir.append(f"  %pre_{lt_s} = fadd fast float %lo{lt_s}, 0.000000e+00\n")
                if not is_sk:
                    ef_ir, ef_v = _epi_fin(f"%pre_{lt_s}", f"mr{lt_s}")
                    if use_mr_out_pack:
                        mr_ir.append(ef_ir)
                    else:
                        mr_ir.append(f"{ef_ir}  %bf{lt_s} = fptrunc float {ef_v} to bfloat\n")
            if is_sk:
                pguard_mr = f"  %mr_ok = icmp ult i32 %lr, {ext_m_lo}\n  br i1 %mr_ok, label %epi_st, label %epi_latch\nepi_st:\n" if pred else ""
                mr_ir.append(pguard_mr)
                need_rchk_sk = bool(pred and row_pack > 1 and M_exact is not None)
                m_ex_sk = int(M_exact) if M_exact is not None else LM
                for lt_s, u, v, r64, c64, *_ in lane_specs:
                    mr_ir.append(f"  %gr_{lt_s} = add nuw i64 {lrow64}, {r64}\n  %gc_{lt_s} = add nuw i64 {out_col64}, {c64}\n")
                    if need_rchk_sk and pred_n:
                        mr_ir.append(f"  %grn_{lt_s} = icmp ult i64 %gr_{lt_s}, {m_ex_sk}\n  %gcn_{lt_s} = icmp ult i64 %gc_{lt_s}, {N}\n  %gb_{lt_s} = and i1 %grn_{lt_s}, %gcn_{lt_s}\n  br i1 %gb_{lt_s}, label %ms_do_{lt_s}, label %ms_dn_{lt_s}\nms_do_{lt_s}:\n")
                    elif need_rchk_sk:
                        mr_ir.append(f"  %grn_{lt_s} = icmp ult i64 %gr_{lt_s}, {m_ex_sk}\n  br i1 %grn_{lt_s}, label %ms_do_{lt_s}, label %ms_dn_{lt_s}\nms_do_{lt_s}:\n")
                    elif pred_n:
                        mr_ir.append(f"  %gcn_{lt_s} = icmp ult i64 %gc_{lt_s}, {N}\n  br i1 %gcn_{lt_s}, label %ms_do_{lt_s}, label %ms_dn_{lt_s}\nms_do_{lt_s}:\n")
                    mr_ir.append(
                        f"  %yr_{lt_s} = mul nuw i64 %gr_{lt_s}, {N}\n  %yi0_{lt_s} = add nuw i64 %yr_{lt_s}, %gc_{lt_s}\n  %yi_{lt_s} = add nuw i64 %sk_out_base, %yi0_{lt_s}\n"
                        f"  %yp_{lt_s} = getelementptr inbounds float, float addrspace(1)* %PARTIAL, i64 %yi_{lt_s}\n  store float %pre_{lt_s}, float addrspace(1)* %yp_{lt_s}, align 4\n"
                    )
                    if need_rchk_sk or pred_n:
                        mr_ir.append(f"  br label %ms_dn_{lt_s}\nms_dn_{lt_s}:\n")
            elif use_mr_out_pack:
                # Homomorphic chained mixed-radix epilogue: quantize row_pack paired rows in registers
                # directly to radix-packed i8 + row-scale SY with ZERO BF16 DRAM round-trip and ZERO seams!
                rms_k_hex = _f32_llvm_hex(0.7 * math.sqrt(max(1.0, float(K) * 0.33)))
                sc_mul_hex = _f32_llvm_hex(1.743)
                eps_hex = _f32_llvm_hex(1e-6)
                sw_ref_buf = eff_mr_strata[0][3] if multi_mr else bnm["sW"]
                mr_ir.append(
                    f"  %orp_sw0 = load float, float addrspace(1)* %{sw_ref_buf}, align 4\n"
                    f"  %orp_swa = call fast float @air.fast_fabs.f32(float %orp_sw0) #11\n"
                    f"  %orp_ksc = fmul fast float %orp_swa, {rms_k_hex}\n"
                )
                for u in range(row_pack):
                    mr_ir.append(
                        f"  %orp_t0_{u} = fmul fast float %sx{u}, %orp_ksc\n"
                        f"  %orp_tg_{u} = fcmp ogt float %orp_t0_{u}, {eps_hex}\n"
                        f"  %orp_t_{u} = select i1 %orp_tg_{u}, float %orp_t0_{u}, float {eps_hex}\n"
                        f"  %orp_nt_{u} = fneg fast float %orp_t_{u}\n"
                    )
                if pred:
                    mr_ir.append(f"  %mr_ok = icmp ult i32 %lr, {ext_m_lo}\n  br i1 %mr_ok, label %epi_st, label %epi_latch\nepi_st:\n")
                mr_ir.append(
                    f"  %orp_pr = add nuw i32 %row0, %lr\n  %orp_pr64 = zext i32 %orp_pr to i64\n"
                    f"  %orp_ro = mul nuw i64 %orp_pr64, {N}\n"
                    f"  %orp_gc0 = add nuw i32 {out_col_v}, %lc_b\n"
                )
                for v in range(col_pack):
                    pk_acc = None
                    w_pow = 1
                    for u in range(row_pack):
                        lt = f"{u}{v}"
                        mr_ir.append(
                            f"  %orp_gt_{lt} = fcmp ogt float %mr{lt}_fin, %orp_t_{u}\n"
                            f"  %orp_lt_{lt} = fcmp olt float %mr{lt}_fin, %orp_nt_{u}\n"
                            f"  %orp_qm_{lt} = select i1 %orp_lt_{lt}, i32 -1, i32 0\n"
                            f"  %orp_q_{lt} = select i1 %orp_gt_{lt}, i32 1, i32 %orp_qm_{lt}\n"
                        )
                        if w_pow == 1:
                            term_v = f"%orp_q_{lt}"
                        else:
                            mr_ir.append(f"  %orp_qt_{lt} = mul nsw i32 %orp_q_{lt}, {w_pow}\n")
                            term_v = f"%orp_qt_{lt}"
                        if pk_acc is None:
                            pk_acc = term_v
                        else:
                            mr_ir.append(f"  %orp_pk_{u}_{v} = add nsw i32 {pk_acc}, {term_v}\n")
                            pk_acc = f"%orp_pk_{u}_{v}"
                        w_pow *= out_rp_ba
                    assert pk_acc is not None
                    mr_ir.append(
                        f"  %orp_b_{v} = trunc i32 {pk_acc} to i8\n"
                        f"  %orp_gc_{v} = add nuw i32 %orp_gc0, {v}\n"
                    )
                    if pred_n:
                        mr_ir.append(f"  %orp_cok_{v} = icmp ult i32 %orp_gc_{v}, {N}\n  br i1 %orp_cok_{v}, label %orp_st_{v}, label %orp_dn_{v}\norp_st_{v}:\n")
                    mr_ir.append(
                        f"  %orp_gc64_{v} = zext i32 %orp_gc_{v} to i64\n"
                        f"  %orp_idx_{v} = add nuw i64 %orp_ro, %orp_gc64_{v}\n"
                        f"  %orp_ep_{v} = getelementptr inbounds i8, i8 addrspace(1)* %{bnm['O']}, i64 %orp_idx_{v}\n"
                        f"  store i8 %orp_b_{v}, i8 addrspace(1)* %orp_ep_{v}, align 1\n"
                    )
                    if pred_n:
                        mr_ir.append(f"  br label %orp_dn_{v}\norp_dn_{v}:\n")
                # Emit row-scale SY once per physical row (gc0 == 0)
                mr_ir.append("  %orp_wsc = icmp eq i32 %orp_gc0, 0\n  br i1 %orp_wsc, label %orp_sc_st, label %orp_sc_dn\norp_sc_st:\n")
                for u in range(row_pack):
                    mr_ir.append(
                        f"  %orp_sy_{u} = fmul fast float %orp_t_{u}, {sc_mul_hex}\n"
                        f"  %orp_lr_{u} = add nuw i64 {lrow64}, %lr64_{u}\n"
                        f"  %orp_syp_{u} = getelementptr inbounds float, float addrspace(1)* %SY, i64 %orp_lr_{u}\n"
                        f"  store float %orp_sy_{u}, float addrspace(1)* %orp_syp_{u}, align 4\n"
                    )
                mr_ir.append("  br label %orp_sc_dn\norp_sc_dn:\n")
            elif vec_pub and strided_f32:
                for lt_s, *_ in lane_specs:
                    mr_ir.append(f"  %pub_sp_{lt_s} = bitcast float addrspace(3)* %smp_{lt_s} to bfloat addrspace(3)*\n  store bfloat %bf{lt_s}, bfloat addrspace(3)* %pub_sp_{lt_s}, align 2\n")
            elif use_pair_i32:
                ln_i32_sh = _log2_exact(LN // 2)
                def _mr_stage_i32(pk: str, lr_v: str, lc_v: str, tag: str) -> str:
                    return f"  %{tag}_sr = zext i32 {lr_v} to i64\n  %{tag}_sc = zext i32 {lc_v} to i64\n  %{tag}_sro = shl nuw i64 %{tag}_sr, {ln_i32_sh}\n  %{tag}_si = or i64 %{tag}_sro, %{tag}_sc\n  %{tag}_sp = getelementptr inbounds i32, i32 addrspace(3)* %sm_pub_i32, i64 %{tag}_si\n  store i32 {pk}, i32 addrspace(3)* %{tag}_sp, align 4\n"
                slc_csfx = ".volatile" if (pub_mode or coherent_out_volatile) else ""
                def _mr_st32(pk: str, ep: str, tag: str) -> str:
                    return f"  %{tag}_p32 = bitcast bfloat addrspace(1)* {ep} to i32 addrspace(1)*\n" + (f"  call void @air.store.system_coherent{slc_csfx}.i32.p1i32(i32 {pk}, i32 addrspace(1)* noundef align 4 %{tag}_p32) {'#9' if slc_csfx else '#14'}\n" if slc_out else f"  store i32 {pk}, i32 addrspace(1)* %{tag}_p32, align 4\n")
                pairs = [
                    (
                        (f"{2 * vp}" if row_pack == 1 else f"{u}{2 * vp}"),
                        (f"{2 * vp + 1}" if row_pack == 1 else f"{u}{2 * vp + 1}"),
                        f"pk{u}_{vp}", f"%lr_u{u}", u, vp,
                    )
                    for u in range(row_pack) for vp in range(col_pack // 2)
                ]
                for a_t, b_t, pkv, _rloc_v, _u, _vp in pairs:
                    mr_ir.append(f"  %u{a_t} = bitcast bfloat %bf{a_t} to i16\n  %u{b_t} = bitcast bfloat %bf{b_t} to i16\n  %u{a_t}_32 = zext i16 %u{a_t} to i32\n  %u{b_t}_32 = zext i16 %u{b_t} to i32\n  %u{b_t}_hi = shl nuw i32 %u{b_t}_32, 16\n  %{pkv} = or i32 %u{a_t}_32, %u{b_t}_hi\n")
                if vec_pub:
                    for _, _, pkv, rloc_v, _u, vp in pairs:
                        if col_pack == 2:
                            lc_p_v = "%lc"
                        else:
                            lc_p_v = f"%lc_p_{pkv}"
                            mr_ir.append(f"  %lc_m_{pkv} = mul nuw i32 %lc, {col_pack // 2}\n  {lc_p_v} = add nuw i32 %lc_m_{pkv}, {vp}\n")
                        mr_ir.append(_mr_stage_i32(f"%{pkv}", rloc_v, lc_p_v, f"st_{pkv}"))
                else:
                    mr_ir.append(f"  %mr_ok = icmp ult i32 %lr, {ext_m_lo}\n  br i1 %mr_ok, label %epi_st, label %epi_latch\nepi_st:\n" if pred else "")
                    mr_ir.append(f"  %gr0 = add nuw i32 {lrow_v}, %lr_b\n  %gc = add nuw i32 {out_col_v}, %lc_b\n  %gr0_64 = zext i32 %gr0 to i64\n  %gc_64 = zext i32 %gc to i64\n  %y0_rr = mul nuw i64 %gr0_64, {N}\n  %y0_idx = add nuw i64 %y0_rr, %gc_64\n")
                    for pi, (_, _, pkv, _, u, vp) in enumerate(pairs):
                        off_el = u * N + 2 * vp
                        idx_v = "%y0_idx" if off_el == 0 else f"%y{pi}_idx"
                        if off_el > 0:
                            mr_ir.append(f"  {idx_v} = add nuw i64 %y0_idx, {off_el}\n")
                        if pred_n:
                            mr_ir.append(
                                f"  %yc_{pi} = add nuw i32 %gc, {2 * vp + 1}\n  %ycok_{pi} = icmp ult i32 %yc_{pi}, {N}\n"
                                f"  br i1 %ycok_{pi}, label %yp_st_{pi}, label %yp_dn_{pi}\nyp_st_{pi}:\n"
                                f"  %y{pi}_ep = getelementptr inbounds bfloat, bfloat addrspace(1)* %{bnm['O']}, i64 {idx_v}\n{_mr_st32(f'%{pkv}', f'%y{pi}_ep', f'y{pi}')}"
                                f"  br label %yp_dn_{pi}\nyp_dn_{pi}:\n"
                            )
                        else:
                            mr_ir.append(f"  %y{pi}_ep = getelementptr inbounds bfloat, bfloat addrspace(1)* %{bnm['O']}, i64 {idx_v}\n{_mr_st32(f'%{pkv}', f'%y{pi}_ep', f'y{pi}')}")
            elif vec_pub:
                for lt_s, u, v, r64, c64, *_ in lane_specs:
                    mr_ir.append(f"  %ps_ro_{lt_s} = mul nuw i64 {r64}, {LN}\n  %ps_si_{lt_s} = add nuw i64 %ps_ro_{lt_s}, {c64}\n  %ps_sp_{lt_s} = getelementptr inbounds bfloat, bfloat addrspace(3)* %sm_pub_base, i64 %ps_si_{lt_s}\n  store bfloat %bf{lt_s}, bfloat addrspace(3)* %ps_sp_{lt_s}, align 2\n")
            else:
                pguard_mr = f"  %mr_ok = icmp ult i32 %lr, {ext_m_lo}\n  br i1 %mr_ok, label %epi_st, label %epi_latch\nepi_st:\n" if pred else ""
                mr_ir.append(pguard_mr)
                for lt_s, u, v, r64, c64, *_ in lane_specs:
                    mr_ir.append(f"  %gr_{lt_s} = add nuw i64 {lrow64}, {r64}\n  %gc_{lt_s} = add nuw i64 {out_col64}, {c64}\n")
                    if pred_n:
                        mr_ir.append(f"  %gcn_{lt_s} = icmp ult i64 %gc_{lt_s}, {N}\n  br i1 %gcn_{lt_s}, label %ms_do_{lt_s}, label %ms_dn_{lt_s}\nms_do_{lt_s}:\n")
                    mr_ir.append(f"  %yr_{lt_s} = mul nuw i64 %gr_{lt_s}, {N}\n  %yi_{lt_s} = add nuw i64 %yr_{lt_s}, %gc_{lt_s}\n  %yp_{lt_s} = getelementptr inbounds bfloat, bfloat addrspace(1)* %{bnm['O']}, i64 %yi_{lt_s}\n")
                    if slc_out:
                        slc_csfx_16 = ".volatile" if (pub_mode or coherent_out_volatile) else ""
                        mr_ir.append(f"  %bi_{lt_s} = bitcast bfloat %bf{lt_s} to i16\n  %ypi_{lt_s} = bitcast bfloat addrspace(1)* %yp_{lt_s} to i16 addrspace(1)*\n  call void @air.store.system_coherent{slc_csfx_16}.i16.p1i16(i16 %bi_{lt_s}, i16 addrspace(1)* noundef align 2 %ypi_{lt_s}) {'#9' if slc_csfx_16 else '#14'}\n")
                    else:
                        mr_ir.append(f"  store bfloat %bf{lt_s}, bfloat addrspace(1)* %yp_{lt_s}, align 2\n")
                    if pred_n:
                        mr_ir.append(f"  br label %ms_dn_{lt_s}\nms_dn_{lt_s}:\n")
            epi_body = "".join(mr_ir)

        eff_sc = sync_contract if sync_contract is not None else getattr(plan, "sync_contract", None)
        do_store_ir = _emit_nax_publish_stage(
            pub_mode=pub_mode, accum_out=accum_out, vec_pub=vec_pub, publish_wire_codec=pwc,
            LM=LM, LN=LN, N=N, nsg=nsg, ext_m=ext_m_hi, ext_n=ext_n_hi, pred=pred,
            out_buf=f"%{bnm['O']}", sm_pub_ptr=sm_pub_ptr, strided_f32=strided_f32,
            row_base=lrow_v, col_base=out_col_v, use_coop_store=eff_coop_store, ct_d=ct_d, tY_init=tY_init, sync_contract=eff_sc,
            strip_axis=str(publish_strip_axis or "row"), M_rows=max(1, int(M_exact or LM)), coherent_out=bool(coherent_out), coherent_out_volatile=bool(coherent_out_volatile),
            qgrp_var=nax_qgrp_var,
        )
        lut_glob_ir = ("\n".join(tg_lut_globals) + "\n") if tg_lut_globals else ""
        lut_init_ir = ("".join(tg_lut_preload) + "  call void @air.wg.barrier(i32 2, i32 1) #15\n") if tg_lut_preload else ""
        sc_load = "  %sc_val = load float, float addrspace(2)* %SC, align 4, !invariant.load !10\n" if has_softcap else ""
        d_init_ir = f"{ct_d.init('%d_raw', '%nt')}\n" if (eff_coop_store or accum_out) else ""
        accum_ld_ir = f"{tY_init}{ct_d.load_dv_b16('%d_raw', '%tY_raw', '%nt')}\n" if (accum_out and not pub_mode) else ""
        coord_init_ir = (_emit_coord_ptrs() + "\n") if need_coord else ""
        ir = (
            f"\n{hi_decls}{ct_lo.desc_const(desc_lo)}\n" + ("\n".join(sm_decls) + "\n" if sm_decls else "")
            + f"{lut_glob_ir}{ct_lo.sz_fn(sz_lo, sg_sh)}\n{d_sz_def}"
            f"define void @{name}({_format_air_sig(dyn_args)}) local_unnamed_addr #0 {{\nentry:\n{coord_al}{_emit_strided_allocas('A', 'B')}\n{tY_ext_al}"
            f"  %desc = alloca {_DESC_TY}, align 4\n  %tsz = tail call i64 @mesh_tensor_size() #11\n"
            f"  %tA_raw = alloca i8, i64 %tsz, align 8\n  %tB_raw = alloca i8, i64 %tsz, align 8\n{tb1_al}{tY_raw_al}"
            f"  %lsz = tail call i64 {sz_lo}() #11\n  %c_raw = alloca i8, i64 %lsz, align 4\n{d_al}{hi_allocas}{acc_allocas}"
            f"{sc_load}{coord_setup}{clamp_ir}  %sgsz = tail call i32 @air.get_simdgroup_size.i32() #11\n  %nt = shl i32 %sgsz, {sg_sh}\n"
            f"{ab_meta_setup}{tok_init_ir}{scale_init_ir}{extra_init_ir}{lut_init_ir}{pre_bulk_hi}  br label %bulk_start\nbulk_start:\n{bulk_ir}"
            f"bulk_done:\n{post_bulk_hi}  br label %epi_start\nepi_start:\n{pub_base_ir}{coord_init_ir}{d_init_ir}{accum_ld_ir}  br label %epi_hdr\n"
            f"{ct_lo.iter_loop('epi', '%epi_start', 'do_store', '%c_raw', '%num_el', '%nt', epi_body, ok_v='%ok')}\n"
            f"do_store:\n{do_store_ir}  ret void\n}}\n"
        )
        return self._register(AirKernelSpec(
            name, eff_kind, max_wg, dyn_args=dyn_args, cooperative_store=eff_coop_store,
            embedded_traversal=use_nax_trav, high_stratum=k_hi_i > 0, workgroup_barrier=bool(
                tg_lut_preload or sparse_tiles or is_mr or has_tg_micro or slc_out or smb or uses_e4m3
            ),
        ), ir)

    def emit_splitk_reduce_f32_to_bf16(
        self, name: str, *, M: int, N: int, split_k: int,
        epilogue_spec: Any = None, scale_const: Optional[float] = None,
        coherent_out: bool = False,
    ) -> AirKernelSpec:
        """Stage-2 Split-K FP32 partial-sum monoid combine -> epilogue -> BF16 (with optional system_coherent store)."""
        sk = max(2, int(split_k))
        tot_el = max(1, int(M) * int(N))
        dyn_args: Tuple[Tuple[str, str, str], ...] = (
            ("buf_r", "float", "PARTIAL"), ("buf_rw", "bfloat", "Y"), ("gid_u1", "", "gid"),
        )
        if name in self._seen:
            return self._spec_by_name[name]
        sum_lines: List[str] = [
            "  %g64 = zext i32 %gid to i64\n",
            "  %p0 = getelementptr inbounds float, float addrspace(1)* %PARTIAL, i64 %g64\n",
            "  %a0 = load float, float addrspace(1)* %p0, align 4\n",
        ]
        prev = "%a0"
        for s in range(1, sk):
            off = s * tot_el
            sum_lines.append(
                f"  %i{s} = add nuw i64 %g64, {off}\n"
                f"  %p{s} = getelementptr inbounds float, float addrspace(1)* %PARTIAL, i64 %i{s}\n"
                f"  %v{s} = load float, float addrspace(1)* %p{s}, align 4\n"
                f"  %a{s} = fadd fast float {prev}, %v{s}\n"
            )
            prev = f"%a{s}"
        sc_hex = _f32_llvm_hex(float(scale_const)) if (scale_const is not None and abs(float(scale_const) - 1.0) > 1e-12) else None
        if sc_hex is not None:
            sum_lines.append(f"  %sc_v = fmul fast float {prev}, {sc_hex}\n")
            prev = "%sc_v"
        ep_ir = _emit_nax_epilogue_f32(prev, False, epilogue_spec, "skr", "%fin_v")
        st_ir = (
            "  %yp = getelementptr inbounds bfloat, bfloat addrspace(1)* %Y, i64 %g64\n"
            "  %ybi = bitcast bfloat %ybf to i16\n"
            "  %ypi = bitcast bfloat addrspace(1)* %yp to i16 addrspace(1)*\n"
            "  call void @air.store.system_coherent.volatile.i16.p1i16(i16 %ybi, i16 addrspace(1)* noundef align 2 %ypi) #9\n"
            if coherent_out else
            "  %yp = getelementptr inbounds bfloat, bfloat addrspace(1)* %Y, i64 %g64\n"
            "  store bfloat %ybf, bfloat addrspace(1)* %yp, align 2\n"
        )
        ir = (
            f"\ndefine void @{name}({_format_air_sig(dyn_args)}) local_unnamed_addr #0 {{\nentry:\n"
            f"  %inb = icmp ult i32 %gid, {tot_el}\n  br i1 %inb, label %do_red, label %exit\n"
            f"do_red:\n{''.join(sum_lines)}{ep_ir}  %ybf = fptrunc float %fin_v to bfloat\n{st_ir}  br label %exit\n"
            f"exit:\n  ret void\n}}\n"
        )
        return self._register(AirKernelSpec(name, "air_dyn", 256, dyn_args=dyn_args), ir)

    def emit_sparse_tile_compact(
        self, name: str, *, num_groups: int, N: int, LM: int, LN: int, max_tasks: int,
    ) -> AirKernelSpec:
        """1-TG GPU active 2D tile-worklist compactor: EXPERT_OFFSETS[0..E] -> TILE_TASKS[4*t] + INDIRECT_ARGS[3]."""
        E = int(num_groups)
        n_ntiles = (int(N) + int(LN) - 1) // int(LN)
        n_rounds = (E + 31) // 32
        dyn_args: Tuple[Tuple[str, str, str], ...] = (
            ("buf_r", "i32", "EXPERT_OFFSETS"), ("buf_w", "i32", "TILE_TASKS"), ("buf_w", "i32", "INDIRECT_ARGS"), ("tid", "", "tid"),
        )
        if name in self._seen:
            return AirKernelSpec(name, "air_dyn", 32, dyn_args=dyn_args)
        scan_steps: List[str] = []
        cur_v = "%t_cnt"
        for st, delta in enumerate((1, 2, 4, 8, 16)):
            scan_steps.append(
                f"  %sc_src_{st} = sub i32 %tid, {delta}\n  %sc_s16_{st} = trunc i32 %sc_src_{st} to i16\n"
                f"  %sc_sh_{st} = call i32 @air.simd_shuffle.i32(i32 {cur_v}, i16 %sc_s16_{st}) #15\n"
                f"  %sc_ok_{st} = icmp uge i32 %tid, {delta}\n  %sc_add_{st} = add nuw i32 {cur_v}, %sc_sh_{st}\n"
                f"  %sc_v_{st} = select i1 %sc_ok_{st}, i32 %sc_add_{st}, i32 {cur_v}\n"
            )
            cur_v = f"%sc_v_{st}"
        ir = (
            f"\ndefine void @{name}({_format_air_sig(dyn_args)}) local_unnamed_addr #0 {{\nentry:\n  br label %rd_hdr\n"
            f"rd_hdr:\n  %rd = phi i32 [ 0, %entry ], [ %rd_n, %rd_latch ]\n  %tot = phi i32 [ 0, %entry ], [ %tot_n, %rd_latch ]\n"
            f"  %rd_dn = icmp uge i32 %rd, {n_rounds}\n  br i1 %rd_dn, label %fin, label %rd_body\n"
            f"rd_body:\n  %rd_base = shl nuw i32 %rd, 5\n  %g = add nuw i32 %rd_base, %tid\n  %g_inb = icmp ult i32 %g, {E}\n"
            f"  br i1 %g_inb, label %ld_g, label %zero_g\n"
            f"ld_g:\n  %g64 = zext i32 %g to i64\n  %gp0 = getelementptr inbounds i32, i32 addrspace(1)* %EXPERT_OFFSETS, i64 %g64\n"
            f"  %r0 = load i32, i32 addrspace(1)* %gp0, align 4\n  %gp1_i = add nuw i64 %g64, 1\n"
            f"  %gp1 = getelementptr inbounds i32, i32 addrspace(1)* %EXPERT_OFFSETS, i64 %gp1_i\n"
            f"  %r1 = load i32, i32 addrspace(1)* %gp1, align 4\n  %mg = sub nuw i32 %r1, %r0\n"
            f"  %mg_nz = icmp ugt i32 %mg, 0\n  %mg_p = add nuw i32 %mg, {int(LM) - 1}\n  %nmt_raw = udiv i32 %mg_p, {int(LM)}\n"
            f"  %nmt_v = select i1 %mg_nz, i32 %nmt_raw, i32 0\n  %tc_v = mul nuw i32 %nmt_v, {n_ntiles}\n  br label %scan_in\n"
            f"zero_g:\n  br label %scan_in\n"
            f"scan_in:\n  %r_start = phi i32 [ %r0, %ld_g ], [ 0, %zero_g ]\n  %m_cnt = phi i32 [ %mg, %ld_g ], [ 0, %zero_g ]\n"
            f"  %n_mt = phi i32 [ %nmt_v, %ld_g ], [ 0, %zero_g ]\n  %t_cnt = phi i32 [ %tc_v, %ld_g ], [ 0, %zero_g ]\n"
            + "".join(scan_steps)
            + f"  %exc = sub nuw i32 {cur_v}, %t_cnt\n  %my_base = add nuw i32 %tot, %exc\n"
            f"  %rd_sum = call i32 @air.simd_shuffle.i32(i32 {cur_v}, i16 31) #15\n  %tot_n = add nuw i32 %tot, %rd_sum\n"
            f"  br label %mt_hdr\n"
            f"mt_hdr:\n  %mi = phi i32 [ 0, %scan_in ], [ %mi_n, %mt_latch ]\n  %mi_dn = icmp uge i32 %mi, %n_mt\n"
            f"  br i1 %mi_dn, label %rd_latch, label %mt_body\n"
            f"mt_body:\n  %m_off = mul nuw i32 %mi, {int(LM)}\n  %m_st = add nuw i32 %r_start, %m_off\n"
            f"  %m_rem = sub nuw i32 %m_cnt, %m_off\n  %m_lt = icmp ult i32 %m_rem, {int(LM)}\n  %m_len = select i1 %m_lt, i32 %m_rem, i32 {int(LM)}\n"
            f"  %mt_base_t = mul nuw i32 %mi, {n_ntiles}\n  %mt_t0 = add nuw i32 %my_base, %mt_base_t\n  br label %nt_hdr\n"
            f"nt_hdr:\n  %ni = phi i32 [ 0, %mt_body ], [ %ni_n, %nt_latch ]\n  %ni_dn = icmp uge i32 %ni, {n_ntiles}\n"
            f"  br i1 %ni_dn, label %mt_latch, label %nt_body\n"
            f"nt_body:\n  %tid_out = add nuw i32 %mt_t0, %ni\n  %ok_cap = icmp ult i32 %tid_out, {int(max_tasks)}\n"
            f"  br i1 %ok_cap, label %nt_st, label %nt_latch\n"
            f"nt_st:\n  %n_col = mul nuw i32 %ni, {int(LN)}\n  %o0 = shl nuw i32 %tid_out, 2\n  %o0_64 = zext i32 %o0 to i64\n"
            f"  %p0 = getelementptr inbounds i32, i32 addrspace(1)* %TILE_TASKS, i64 %o0_64\n  store i32 %g, i32 addrspace(1)* %p0, align 4\n"
            f"  %o1_64 = add nuw i64 %o0_64, 1\n  %p1 = getelementptr inbounds i32, i32 addrspace(1)* %TILE_TASKS, i64 %o1_64\n  store i32 %m_st, i32 addrspace(1)* %p1, align 4\n"
            f"  %o2_64 = add nuw i64 %o0_64, 2\n  %p2 = getelementptr inbounds i32, i32 addrspace(1)* %TILE_TASKS, i64 %o2_64\n  store i32 %m_len, i32 addrspace(1)* %p2, align 4\n"
            f"  %o3_64 = add nuw i64 %o0_64, 3\n  %p3 = getelementptr inbounds i32, i32 addrspace(1)* %TILE_TASKS, i64 %o3_64\n  store i32 %n_col, i32 addrspace(1)* %p3, align 4\n"
            f"  br label %nt_latch\n"
            f"nt_latch:\n  %ni_n = add nuw i32 %ni, 1\n  br label %nt_hdr\n"
            f"mt_latch:\n  %mi_n = add nuw i32 %mi, 1\n  br label %mt_hdr\n"
            f"rd_latch:\n  %rd_n = add nuw i32 %rd, 1\n  br label %rd_hdr\n"
            f"fin:\n  %is_t0 = icmp eq i32 %tid, 0\n  br i1 %is_t0, label %st_ind, label %done\n"
            f"st_ind:\n  %cap_lt = icmp ult i32 %tot, {int(max_tasks)}\n  %tot_cl = select i1 %cap_lt, i32 %tot, i32 {int(max_tasks)}\n"
            f"  %ip0 = getelementptr inbounds i32, i32 addrspace(1)* %INDIRECT_ARGS, i64 0\n  store i32 %tot_cl, i32 addrspace(1)* %ip0, align 4\n"
            f"  %ip1 = getelementptr inbounds i32, i32 addrspace(1)* %INDIRECT_ARGS, i64 1\n  store i32 1, i32 addrspace(1)* %ip1, align 4\n"
            f"  %ip2 = getelementptr inbounds i32, i32 addrspace(1)* %INDIRECT_ARGS, i64 2\n  store i32 1, i32 addrspace(1)* %ip2, align 4\n"
            f"  br label %done\ndone:\n  ret void\n}}\n"
        )
        return self._register(AirKernelSpec(name, "air_dyn", 32, dyn_args=dyn_args), ir)

    def emit_sparse_gather_rows(
        self, name: str, *, tot_r: int, K: int, is_bf16: bool, has_scales: bool = False,
    ) -> AirKernelSpec:
        """Coalesced 16-byte vectorized GPU row gather: X[TOKEN_INDICES[slot]] -> X_PERM[slot] (+ optional sA)."""
        elem_b = 2 if is_bf16 else 1
        row_bytes = int(K) * elem_b
        if (row_bytes % 16) != 0:
            raise ValueError(f"emit_sparse_gather_rows requires 16-byte aligned row_bytes={row_bytes}")
        n_v4 = row_bytes // 16
        x_mty = "bfloat" if is_bf16 else "i8"
        x_ir = "bfloat" if is_bf16 else "i8"
        dyn_l: List[Tuple[str, str, str]] = [
            ("buf_r", x_mty, "X"), ("buf_r", "i32", "TOKEN_INDICES"), ("buf_w", x_mty, "X_PERM"),
        ]
        if has_scales:
            dyn_l += [("buf_r", "float", "SX"), ("buf_w", "float", "SX_PERM")]
        dyn_args = tuple(dyn_l + [("tid", "", "tid"), ("group_u2", "", "group")])
        if name in self._seen:
            return AirKernelSpec(name, "air_dyn", 128, dyn_args=dyn_args)
        sc_ir = (
            "  %is_t0 = icmp eq i32 %tid, 0\n  br i1 %is_t0, label %cp_sc, label %sc_dn\ncp_sc:\n"
            "  %sap = getelementptr inbounds float, float addrspace(1)* %SX, i64 %tok64\n"
            "  %sav = load float, float addrspace(1)* %sap, align 4\n"
            "  %sdp = getelementptr inbounds float, float addrspace(1)* %SX_PERM, i64 %gx64\n"
            "  store float %sav, float addrspace(1)* %sdp, align 4\n  br label %sc_dn\nsc_dn:\n"
        ) if has_scales else ""
        ir = (
            f"\ndefine void @{name}({_format_air_sig(dyn_args)}) local_unnamed_addr #0 {{\nentry:\n"
            f"  %gx = extractelement <2 x i32> %group, i64 0\n  %ok_r = icmp ult i32 %gx, {int(tot_r)}\n"
            f"  br i1 %ok_r, label %do_row, label %done\ndo_row:\n"
            f"  %gx64 = zext i32 %gx to i64\n"
            f"  %tkp = getelementptr inbounds i32, i32 addrspace(1)* %TOKEN_INDICES, i64 %gx64\n"
            f"  %tok = load i32, i32 addrspace(1)* %tkp, align 4\n  %tok64 = zext i32 %tok to i64\n"
            f"{sc_ir}"
            f"  %x_v4 = bitcast {x_ir} addrspace(1)* %X to <4 x i32> addrspace(1)*\n"
            f"  %o_v4 = bitcast {x_ir} addrspace(1)* %X_PERM to <4 x i32> addrspace(1)*\n"
            f"  %s_base = mul nuw i64 %tok64, {n_v4}\n  %d_base = mul nuw i64 %gx64, {n_v4}\n"
            f"  br label %lp_hdr\nlp_hdr:\n"
            f"  %ci = phi i32 [ %tid, %{'sc_dn' if has_scales else 'do_row'} ], [ %ci_n, %lp_body ]\n"
            f"  %dn = icmp uge i32 %ci, {n_v4}\n  br i1 %dn, label %done, label %lp_body\nlp_body:\n"
            f"  %ci64 = zext i32 %ci to i64\n  %si = add nuw i64 %s_base, %ci64\n  %di = add nuw i64 %d_base, %ci64\n"
            f"  %sp = getelementptr inbounds <4 x i32>, <4 x i32> addrspace(1)* %x_v4, i64 %si\n"
            f"  %val = load <4 x i32>, <4 x i32> addrspace(1)* %sp, align 16\n"
            f"  %dp = getelementptr inbounds <4 x i32>, <4 x i32> addrspace(1)* %o_v4, i64 %di\n"
            f"  store <4 x i32> %val, <4 x i32> addrspace(1)* %dp, align 16\n"
            f"  %ci_n = add nuw i32 %ci, 128\n  br label %lp_hdr\ndone:\n  ret void\n}}\n"
        )
        return self._register(AirKernelSpec(name, "air_dyn", 128, dyn_args=dyn_args), ir)

    def emit_streaming_softmax(
        self, name: str, sc: Any, *, num_splits: int = 1, bv_tile: Optional[int] = None,
        sram_budget_bytes: Optional[int] = None, plan: Any = None,
    ) -> AirKernelSpec:
        """FA4-scheduled pure-AIR streaming online-softmax (BF16, causal/window/softcap/Split-KV)."""
        from .contract_ir import TensorAtom

        sched = sc.schedule
        if sched is None:
            raise ValueError(f"emit_streaming_softmax({name!r}) requires sc.schedule (solved StreamingSoftmaxSchedule)")
        from .tile_air_lowering import _AirFuncEmitter, _atom_llvm_ty, _codec_air_dyn_args, _gather_token, _out_atom, emit_attention_cache_tile
        from .codec_micro_ir import lower_codec_expr
        from .codec_types import Direction
        from .basis_gauge_types import IndirectMode
        prog = sched.tile_program
        ind = getattr(prog, "indirect_domain", None)
        paged = ind is not None and ind.mode == IndirectMode.PAGED_KV
        meta = dict(prog.metadata) if paged else {}
        codec = getattr(prog, "kv_codec", None)
        micro = lower_codec_expr(codec, direction=Direction.DECODE, skip_fwht=bool(dict(prog.metadata).get("skip_fwht"))) if codec else None
        dual = getattr(prog, "dual_view_kv", None) if micro is None else None
        staged = paged or micro is not None or dual is not None
        gather = getattr(sc, "index_gather", None) or meta.get("index_gather")
        if not paged and gather is not None:
            raise ValueError(f"emit_streaming_softmax({name!r}) does not support index_gather; refusing to silently drop it")
        if bool(getattr(sc, "adjoint_scatter", False)):
            raise ValueError(f"emit_streaming_softmax({name!r}) does not support adjoint_scatter; refusing to silently drop it")

        q_dom, k_dom, v_dom = sc.q_domain or sched.q_domain, sc.k_domain or sched.k_domain, sc.v_domain or sched.v_domain
        q_atom = q_dom.primary_atom if q_dom is not None else TensorAtom.BF16
        fp32_q = q_atom == TensorAtom.FP32
        if q_dom is not None and (len(q_dom.strata) != 1 or q_atom not in (TensorAtom.BF16, TensorAtom.FP32)):
            raise ValueError(f"emit_streaming_softmax({name!r}) unsupported q_domain={q_dom!r}; dense INT8_SYM materialization is forbidden")
        is_skv = int(num_splits) > 1
        if not micro and k_dom is not None and (len(k_dom.strata) != 1 or k_dom.primary_atom != TensorAtom.BF16):
            raise ValueError(f"emit_streaming_softmax({name!r}) unsupported k_domain={k_dom!r}; expected single-stratum {TensorAtom.BF16!r}")
        if not dual and not micro and v_dom is not None and (len(v_dom.strata) != 1 or v_dom.primary_atom != TensorAtom.BF16):
            raise ValueError(f"emit_streaming_softmax({name!r}) unsupported v_domain={v_dom!r}; PV cooperative matmul requires single-stratum BF16")
        if getattr(sched, "p_quant_atom", TensorAtom.BF16) != TensorAtom.BF16:
            raise ValueError(f"emit_streaming_softmax({name!r}) unsupported p_quant_atom={getattr(sched, 'p_quant_atom', None)!r}; PV cooperative matmul requires BF16")

        eff_plan = plan if plan is not None else getattr(getattr(sched, "tile_program", None), "selected_plan", None)
        sched_warps = int(getattr(sched, "num_warps", max(self.cap.general_simdgroups)))
        plan_warps = int(getattr(eff_plan, "num_subgroups", 0)) if eff_plan is not None else 0
        if plan_warps > 0 and sched_warps > 0 and plan_warps != sched_warps:
            raise ValueError(f"emit_streaming_softmax({name!r}) subgroup count mismatch: plan.num_subgroups={plan_warps} vs sched.num_warps={sched_warps}")
        num_warps = plan_warps if plan_warps > 0 else sched_warps
        sg_shift = _log2_exact(num_warps)
        eff_wg = num_warps * 32

        kind = "air_5b_skv_tid_u3" if is_skv else ("air_5b_lse_tid_u3" if sc.save_lse else "air_4b_tid_u3")
        has_lse = is_skv or bool(sc.save_lse)
        cache_args = ((*_codec_air_dyn_args(micro, "K_"), *_codec_air_dyn_args(micro, "V_")) if micro else
                      (("buf_r", "bfloat", "K"), ("buf_r", "bfloat", "V")))
        if dual:
            cache_args = (("buf_r", "bfloat", "U"),)
            if dual.apply_k_norm:
                cache_args += (("buf_r", _atom_llvm_ty(prog.inputs[2].primary_atom)[1], "W_K"),)
        if paged:
            cache_args += (("buf_r", "i32", "BLOCK_TABLES"), ("buf_r", "i32", "SEQ_LENS"))
        if gather:
            cache_args += (("buf_r", "i32", gather.ctx_idx_name),)
            if gather.ctx_valid_name:
                cache_args += (("buf_r", "i8", gather.ctx_valid_name),)
        output_atom = TensorAtom.FP32 if is_skv else (_out_atom(prog) if prog is not None else TensorAtom.BF16)
        fa_args: Tuple[Tuple[str, str, str], ...] = (
            (("buf_r", _atom_llvm_ty(q_atom)[1], "Q"), *cache_args)
            + (("buf_w", _atom_llvm_ty(output_atom)[1], "O"),)
            + ((("buf_w", "float", "LSE"),) if has_lse else ())
            + (("tid", "", "tid"), ("group_u3", "", "group"))
        )
        if name in self._seen:
            return AirKernelSpec(name, kind, eff_wg, dyn_args=fa_args)

        BQ, BKV = int(sched.bq), int(sched.bkv)
        Q_len, KV_len, D_k, D_v = int(sc.Q_len), int(sc.KV_len), int(sc.D_k), int(sc.D_v)
        if bv_tile is not None:
            BV = int(bv_tile)
        elif eff_plan is not None and int(getattr(eff_plan, "bn", 0)) > 0:
            BV = int(eff_plan.bn)
        else:
            raise ValueError(f"emit_streaming_softmax({name!r}) requires explicit bv_tile or plan.bn; refusing heuristic BV fallback")
        extents = self.cap.nax_matrix_extents
        if any(e not in extents for e in (BQ, BKV, BV)):
            raise ValueError(f"NAX attention tile {(BQ, BKV, BV)} outside {self.cap.key} extents {extents}")
        bq_sh, bkv_sh, bv_sh = _log2_exact(BQ), _log2_exact(BKV), _log2_exact(BV)
        rows_per_sg, cols_per_lane, tile_elems, grid_q = BQ // num_warps, math.ceil(BKV / 32), BQ * BKV, (Q_len + BQ - 1) // BQ
        from .scheduled_tile_ir import StreamingSoftmaxWorkspace
        if sram_budget_bytes is None:
            sram_budget_bytes = getattr(eff_plan, "sram_bytes", None)
        workspace = StreamingSoftmaxWorkspace.schedule(BQ, BKV, BV, D_k, staged, extents, sram_budget_bytes, num_warps)
        cache_size = workspace.cache_elements
        chunk = workspace.dk_chunk
        if fp32_q:
            chunk = min(chunk or max(extents), BKV if dual else 2 * BKV)
        chunked = (staged or fp32_q) and chunk < D_k
        if sram_budget_bytes is not None:
            req_sram = workspace.sram_bytes
            if req_sram > int(sram_budget_bytes):
                raise ValueError(f"emit_streaming_softmax required TG SRAM ({req_sram} B) exceeds sram_budget_bytes={sram_budget_bytes}")
        rescale_thr = max(0.0, float(sched.rescale_threshold)) if bool(sched.conditional_rescale) else 0.0

        dc, tdc = self.cap.dtype_codes, self.cap.tensor_dtype_codes
        dt_i32, dt_f32, dt_bf16 = dc["i32"], dc["f32"], dc["bf16"]
        tc_bf16, tc_f32 = tdc["bf16"], 0
        LOG2E, LN2 = 1.4426950408889634, 0.6931471805599453
        scale_l2_hex = _f32_llvm_hex(float(sc.scale) * LOG2E)
        qk_op = _NAX_OP_RUN[("bf16", "bf16")]
        ct_qk = _CtCfg(BQ, BKV, chunk if chunked else _BK_FULL, dt_bf16, dt_bf16, dt_f32, 0, 1, int(chunked), int(chunked))
        ct_pv = _CtCfg(BV, BQ, BKV, dt_bf16, dt_bf16, dt_f32, 1, 1, 1, 1)

        desc_qk, desc_pv, sz_s, sz_o = f"@_fa_dqk_{name}", f"@_fa_dpv_{name}", f"@_fa_szs_{name}", f"@_fa_szo_{name}"
        sm_s, sm_rows = f"@_fa_sms_{name}", f"@_fa_rows_{name}"
        sm_m, sm_l, sm_a, sm_rc = "%sm_m", "%sm_l", "%sm_a", "%sm_rc"
        row_ty = f"[{workspace.row_words} x float]"
        rc_ty = f"[{workspace.rescale_slots} x i32]"
        row_views = [f"  {sm_rc} = bitcast {row_ty} addrspace(3)* {sm_rows} to {rc_ty} addrspace(3)*"]
        for i, ptr in enumerate((sm_a, sm_m, sm_l)):
            offset = workspace.rescale_slots + i * BQ
            row_views += [
                f"  {ptr}_base = getelementptr inbounds {row_ty}, {row_ty} addrspace(3)* {sm_rows}, i64 0, i64 {offset}",
                f"  {ptr} = bitcast float addrspace(3)* {ptr}_base to [{BQ} x float] addrspace(3)*"]
        rc_loads = []
        flag = "0"
        for group in range(num_warps):
            rc_loads += [
                f"  %rcp{group} = getelementptr inbounds {rc_ty}, {rc_ty} addrspace(3)* {sm_rc}, i64 0, i64 {group}",
                f"  %rc{group} = load i32, i32 addrspace(3)* %rcp{group}, align 4",
                f"  %flag{group} = or i32 {flag}, %rc{group}"]
            flag = f"%flag{group}"
        q_blk_ir = f"  %q_blk = sub nuw i32 {grid_q - 1}, %gx_raw" if (sc.causal and sched.reverse_causal_grid and grid_q > 1) else "  %q_blk = add nuw i32 %gx_raw, 0"

        bdec_ir, boffs = _emit_batch_decode("%bh", tuple(sc.batch_dims), [
            ("q", tuple(sc.batch_strides_q)), ("k", tuple(sc.batch_strides_k)),
            ("v", tuple(sc.batch_strides_v)), ("o", tuple(sc.batch_strides_o))], pfx="fa")
        bdec_ir = f"""  %bh = udiv i32 %gz_raw, {num_splits}
  %sp_idx = urem i32 %gz_raw, {num_splits}
  %gz64 = zext i32 %gz_raw to i64
{bdec_ir}"""
        if is_skv:
            bdec_ir += f"\n  %b_o = mul nuw i64 %gz64, {Q_len * D_v}"
            boffs["o"] = "%b_o"

        cache_global = ""
        cache_space = "global"
        pv_op = _NAX_TG_RUN_BF16
        kv_limit = str(KV_len)
        if staged:
            cache_space = "local"
            cache_global = f"@_fa_cache_{name} = internal unnamed_addr addrspace(3) global [{cache_size} x bfloat] undef, align 16"
            qk_op, pv_op = _NAX_TG_RUN_BF16, _NAX_TGTG_RUN_BF16
        if paged:
            hq = meta["num_q_heads"]
            bdec_ir += f"""
  %seq = udiv i32 %bh, {hq}
  %head = urem i32 %bh, {hq}
  %kv_head = udiv i32 %head, {meta["gqa_ratio"]}
  %seq64 = zext i32 %seq to i64
  %table_base = mul nuw i64 %seq64, {meta["max_pages_per_seq"]}
  %lens = getelementptr inbounds i32, i32 addrspace(1)* %SEQ_LENS, i64 %seq64
  %len_raw = load i32, i32 addrspace(1)* %lens, align 4
  %positive = icmp sgt i32 %len_raw, 0
  %len_pos = select i1 %positive, i32 %len_raw, i32 0
  %short = icmp ult i32 %len_pos, {KV_len}
  %len = select i1 %short, i32 %len_pos, i32 {KV_len}
  %prefix = sub i32 %len, {Q_len}
  %pref_ok = icmp sgt i32 %prefix, 0
  %q_base = select i1 %pref_ok, i32 %prefix, i32 0"""
            kv_limit = "%len"
            if gather:
                ctx_len, slots = gather.paged_extents(KV_len, Q_len)
                bdec_ir += f"""
  %ctx_len = add i32 0, {ctx_len}
  %ctx_base = mul nuw i64 %seq64, {ctx_len}
  %slots = select i1 %positive, i32 {slots}, i32 0"""
                kv_limit = "%slots"
        k_lim_ir = f"  %k_start = add i32 0, 0\n  %stop = add i32 0, {kv_limit}"
        if is_skv:
            k_lim_ir = f"""
  %tiles_up = add i32 {kv_limit}, {BKV - 1}
  %tiles = lshr i32 %tiles_up, {bkv_sh}
  %first_num = mul i32 %tiles, %sp_idx
  %last_num = add i32 %first_num, %tiles
  %first = udiv i32 %first_num, {num_splits}
  %last = udiv i32 %last_num, {num_splits}
  %k_start = shl i32 %first, {bkv_sh}
  %stop = shl i32 %last, {bkv_sh}"""
        k_lim_ir += f"""
  %tail = icmp ult i32 {kv_limit}, %stop
  %valid_end = select i1 %tail, i32 {kv_limit}, i32 %stop"""
        if sc.causal and not gather:
            diag = "%q_base" if paged else str(int(sc.causal_diag) - 1)
            k_lim_ir += f"""
  %anchor = add i32 %q0, {diag}
  %left = add i32 %anchor, 1
  %right = add i32 %anchor, {BQ}
  %has_full = icmp sgt i32 %left, 0
  %full_limit = select i1 %has_full, i32 %left, i32 0
  %has_rows = icmp sgt i32 %right, 0
  %row_limit = select i1 %has_rows, i32 %right, i32 0
  %row_tail = icmp ult i32 %row_limit, %valid_end
  %k_end = select i1 %row_tail, i32 %row_limit, i32 %valid_end
  %all_rows = icmp ult i32 %full_limit, %k_end
  %inner_limit = select i1 %all_rows, i32 %full_limit, i32 %k_end"""
        else:
            k_lim_ir += "\n  %k_end = add i32 %valid_end, 0\n  %inner_limit = add i32 %valid_end, 0"
        full_mask = -BKV if sched.split_causal_loops and not sc.window_size and not gather else 0
        k_full_ir = f"  %k_full_end = and i32 %inner_limit, {full_mask}"

        sq_m, sq_d, sk_l, sk_d, sv_l, sv_d, so_m, so_d = (int(sc.stride_q_m), int(sc.stride_q_d), int(sc.stride_k_l), int(sc.stride_k_d), int(sc.stride_v_l), int(sc.stride_v_d), int(sc.stride_o_m), int(sc.stride_o_d))
        if is_skv:
            so_m, so_d = D_v, 1

        def _logit_xform(src: str, dst: str, tag: str) -> str:
            if sc.softcap != 0.0:
                return f"  %{tag}_cd = fmul fast float {src}, {_f32_llvm_hex(float(sc.scale) / float(sc.softcap))}\n  %{tag}_ct = call fast float @air.fast_tanh.f32(float %{tag}_cd) #11\n  {dst} = fmul fast float %{tag}_ct, {_f32_llvm_hex(float(sc.softcap) * LOG2E)}"
            return f"  {dst} = fmul fast float {src}, {scale_l2_hex}"

        def _bound_mask(vin: str, vout: str, slot: str, qg: str, tag: str) -> str:
            ls, mv = [f"  %{tag}_oob = icmp uge i32 {slot}, {kv_limit}"], f"%{tag}_oob"
            kg = slot
            if gather:
                lookup = _AirFuncEmitter(name)
                kg = _gather_token(lookup, gather, slot, tag, query=qg)
                ls += [*lookup.lines, f"  %{tag}_invalid = icmp uge i32 {kg}, %len",
                       f"  %{tag}_skip = or i1 {mv}, %{tag}_invalid"]
                mv = f"%{tag}_skip"
            if paged:
                ls.append(f"  %{tag}_abs = add i32 {qg}, %q_base")
                qg = f"%{tag}_abs"
            if sc.causal:
                ls += [f"  %{tag}_qlim = add i32 {qg}, {1 if paged else int(sc.causal_diag)}", f"  %{tag}_cau = icmp sge i32 {kg}, %{tag}_qlim"]
                causal_mask = f"%{tag}_cau"
                if gather and gather.has_self_kv:
                    ls += [f"  %{tag}_is_ctx = icmp ult i32 {slot}, %ctx_len", f"  %{tag}_ctx_cau = and i1 %{tag}_is_ctx, {causal_mask}"]
                    causal_mask = f"%{tag}_ctx_cau"
                ls.append(f"  %{tag}_m1 = or i1 {mv}, {causal_mask}")
                mv = f"%{tag}_m1"
            if sc.window_size > 0:
                win_pred = "sgt" if paged else "sge"
                ls += [f"  %{tag}_qdif = sub i32 {qg}, {kg}", f"  %{tag}_win = icmp {win_pred} i32 %{tag}_qdif, {int(sc.window_size)}", f"  %{tag}_m2 = or i1 {mv}, %{tag}_win"]
                mv = f"%{tag}_m2"
                if paged and not sc.causal:
                    ls += [f"  %{tag}_right = icmp slt i32 %{tag}_qdif, {-int(sc.window_size)}", f"  %{tag}_m3 = or i1 {mv}, %{tag}_right"]
                    mv = f"%{tag}_m3"
            return "\n".join(ls + [f"  {vout} = select i1 {mv}, float {_f32_llvm_hex(-1.0e30)}, float {vin}"])

        def _sm_row_body(is_inner: bool) -> str:
            t = "in" if is_inner else "bd"
            loads, svs, exps, sts = [], [], [], []
            mx: str
            total: str
            if not is_inner:
                svs += [f"  %qg_{t} = add nuw i32 %q0, %r_{t}", f"  %kg0_{t} = add nuw i32 %k0, %lane"]
            for sl in range(cols_per_lane):
                idx = f"%ri{sl}_{t}"
                loads.append(f"  {idx} = or i64 %rs_{t}, %lane64" if not sl else
                             f"  {idx} = or i64 %ri0_{t}, {sl * 32}")
                loads += [f"  %sp{sl}_{t} = getelementptr inbounds [{tile_elems} x float], [{tile_elems} x float] addrspace(3)* {sm_s}, i64 0, i64 {idx}",
                          f"  %raw{sl}_{t} = load float, float addrspace(3)* %sp{sl}_{t}, align 4",
                          _logit_xform(f"%raw{sl}_{t}", f"%sc{sl}_{t}", f"x{sl}_{t}")]
                val = f"%sc{sl}_{t}"
                if not is_inner:
                    if sl:
                        svs.append(f"  %kg{sl}_{t} = add nuw i32 %kg0_{t}, {sl * 32}")
                    svs.append(_bound_mask(val, f"%masked{sl}_{t}", f"%kg{sl}_{t}", f"%qg_{t}", f"m{sl}_{t}"))
                    val = f"%masked{sl}_{t}"
                if BKV < 32:
                    svs.append(f"  %sv{sl}_{t} = select i1 %lane_ok, float {val}, float {_f32_llvm_hex(-1.0e30)}")
                    val = f"%sv{sl}_{t}"
                if sl:
                    svs.append(f"  %max{sl}_{t} = call fast float @air.fast_fmax.f32(float {mx}, float {val}) #11")
                    mx = f"%max{sl}_{t}"
                else:
                    mx = val
                exps += [f"  %dv{sl}_{t} = fsub fast float {val}, %mn_{t}",
                         f"  %pr{sl}_{t} = call fast float @air.fast_exp2.f32(float %dv{sl}_{t}) #11"]
                prob = f"%pr{sl}_{t}"
                if not is_inner:
                    exps += [f"  %mask{sl}_{t} = fcmp ole float {val}, {_f32_llvm_hex(-1.0e20)}",
                             f"  %pf{sl}_{t} = select i1 %mask{sl}_{t}, float 0.000000e+00, float {prob}"]
                    prob = f"%pf{sl}_{t}"
                if sl:
                    exps.append(f"  %sum{sl}_{t} = fadd fast float {total}, {prob}")
                    total = f"%sum{sl}_{t}"
                else:
                    total = prob
                sts += [f"  %pb{sl}_{t} = fptrunc float {prob} to bfloat",
                        f"  %phi{sl}_{t} = fpext bfloat %pb{sl}_{t} to float",
                        f"  %rem{sl}_{t} = fsub float {prob}, %phi{sl}_{t}",
                        f"  %plo{sl}_{t} = fptrunc float %rem{sl}_{t} to bfloat"]
                # Each SIMD group owns complete rows. Reclaim the score row after its last read.
                sts.append(f"  %pi{sl}_{t} = add nuw i64 %rs_{t}, {idx}")
                for plane, value in (("%p_base", "pb"), ("%err_base", "plo")):
                    ptr = f"%ptr_{value}{sl}_{t}"
                    sts += [f"  {ptr} = getelementptr inbounds bfloat, bfloat addrspace(3)* {plane}, i64 %pi{sl}_{t}",
                            f"  store bfloat %{value}{sl}_{t}, bfloat addrspace(3)* {ptr}, align 2"]
            if BKV < 32:
                sts = [f"  br i1 %lane_ok, label %st_p_{t}, label %sm_latch_{t}", f"st_p_{t}:", *sts]
            max_ir = f"  %mt_{t} = call fast float @air.simd_max.f32(float {mx}) #15"
            sum_ir = f"  %lt_{t} = call fast float @air.simd_sum.f32(float {total}) #15"
            jmp_cmp = (f"  %mo_thr_{t} = fadd fast float %mo_{t}, {_f32_llvm_hex(rescale_thr)}\n  %do_jmp_{t} = fcmp ogt float %mt_{t}, %mo_thr_{t}") if rescale_thr > 0.0 else f"  %do_jmp_{t} = fcmp ogt float %mt_{t}, %mo_{t}"
            return (
                f"sm_hdr_{t}:\n  %rr_{t} = phi i32 [ 0, %sm_pre_{t} ], [ %rr_n_{t}, %sm_latch_{t} ]\n"
                f"  %rc_prev_{t} = phi i1 [ false, %sm_pre_{t} ], [ %rc_any_{t}, %sm_latch_{t} ]\n"
                f"  %rr_sh_{t} = shl nuw i32 %rr_{t}, {sg_shift}\n  %r_{t} = or i32 %rr_sh_{t}, %sg\n  %r64_{t} = zext i32 %r_{t} to i64\n  %rs_{t} = shl nuw i64 %r64_{t}, {bkv_sh}\n"
                f"{chr(10).join(loads)}\n{chr(10).join(svs)}\n{max_ir}\n"
                f"  %mp_{t} = getelementptr inbounds [{BQ} x float], [{BQ} x float] addrspace(3)* {sm_m}, i64 0, i64 %r64_{t}\n  %mo_{t} = load float, float addrspace(3)* %mp_{t}, align 4\n{jmp_cmp}\n"
                f"  %is_k0_{t} = icmp eq i32 %k0, %k_start\n  %use_new_{t} = or i1 %is_k0_{t}, %do_jmp_{t}\n  %mn_{t} = select i1 %use_new_{t}, float %mt_{t}, float %mo_{t}\n"
                f"  %mo_msk_{t} = fcmp ole float %mo_{t}, {_f32_llvm_hex(-1.0e20)}\n  %dm_{t} = fsub fast float %mo_{t}, %mn_{t}\n"
                f"  %al_raw_{t} = call fast float @air.fast_exp2.f32(float %dm_{t}) #11\n  %al_upd_{t} = select i1 %mo_msk_{t}, float 0.000000e+00, float %al_raw_{t}\n"
                f"  %al_{t} = select i1 %use_new_{t}, float %al_upd_{t}, float 1.000000e+00\n{chr(10).join(exps)}\n{sum_ir}\n  call void @air.simdgroup.barrier(i32 2, i32 4) #15\n{chr(10).join(sts)}\n"
                f"  %lp_{t} = getelementptr inbounds [{BQ} x float], [{BQ} x float] addrspace(3)* {sm_l}, i64 0, i64 %r64_{t}\n  %lo_{t} = load float, float addrspace(3)* %lp_{t}, align 4\n"
                f"  %ls_{t} = fmul fast float %lo_{t}, %al_{t}\n  %ln_{t} = fadd fast float %ls_{t}, %lt_{t}\n  br i1 %is_l0, label %st_ml_{t}, label %sm_latch_{t}\nst_ml_{t}:\n"
                f"  store float %mn_{t}, float addrspace(3)* %mp_{t}, align 4\n  store float %ln_{t}, float addrspace(3)* %lp_{t}, align 4\n"
                f"  %ap_{t} = getelementptr inbounds [{BQ} x float], [{BQ} x float] addrspace(3)* {sm_a}, i64 0, i64 %r64_{t}\n  store float %al_{t}, float addrspace(3)* %ap_{t}, align 4\n"
                f"  br label %sm_latch_{t}\nsm_latch_{t}:\n  %rc_any_{t} = or i1 %rc_prev_{t}, %do_jmp_{t}\n"
                f"  %rr_n_{t} = add nuw i32 %rr_{t}, 1\n  %rr_more_{t} = icmp ult i32 %rr_n_{t}, {rows_per_sg}\n  br i1 %rr_more_{t}, label %sm_hdr_{t}, label %after_sm, !llvm.loop !98"
            )

        store = _AirFuncEmitter(name)
        store.store_elem_f32("%O", "%o_off", "%no_fin", output_atom, "norm_out")
        o_store_ir = "\n".join(store.lines)
        lse_done = "do_lse_chk" if has_lse else "exit"
        lse_val_ir = f"""
  %lmv = fmul fast float %lmv_l2, {_f32_llvm_hex(LN2)}
  %lse_finite = fadd fast float %lmv, %llog
  %nonempty = fcmp ogt float %llv, 0.000000e+00
  %lse_out = select i1 %nonempty, float %lse_finite, float 0xFFF0000000000000"""
        lse_store_ir = (
            f"do_lse_chk:\n  %gy0 = icmp eq i32 %gy_raw, 0\n  %t_ok = icmp ult i32 %tid, %s_rows\n  %wr_lse = and i1 %gy0, %t_ok\n  br i1 %wr_lse, label %do_lse, label %exit\ndo_lse:\n"
            f"  %tz64 = zext i32 %tid to i64\n  %lmp = getelementptr inbounds [{BQ} x float], [{BQ} x float] addrspace(3)* {sm_m}, i64 0, i64 %tz64\n"
            f"  %llp = getelementptr inbounds [{BQ} x float], [{BQ} x float] addrspace(3)* {sm_l}, i64 0, i64 %tz64\n"
            f"  %lmv_l2 = load float, float addrspace(3)* %lmp, align 4\n  %llv = load float, float addrspace(3)* %llp, align 4\n"
            f"  %llv_s = call fast float @air.fast_fmax.f32(float %llv, float {_f32_llvm_hex(1e-12)}) #11\n  %llog = call fast float @air.fast_log.f32(float %llv_s) #11\n{lse_val_ir}\n"
            f"  %b_lse = mul nuw i64 %gz64, {Q_len}\n  %lse_q = add nuw i64 %b_lse, %q0_64\n  %lse_i = add nuw i64 %lse_q, %tz64\n"
            f"  %lsep = getelementptr inbounds float, float addrspace(1)* %LSE, i64 %lse_i\n  store float %lse_out, float addrspace(1)* %lsep, align 4\n  br label %exit"
        ) if has_lse else ""

        ts_alloc = _emit_strided_allocas("S") + "\n  %tS_raw = alloca i8, i64 %tsz, align 8"
        ts_init = f"  %s_tg_base = getelementptr inbounds [{tile_elems} x float], [{tile_elems} x float] addrspace(3)* {sm_s}, i64 0, i64 0\n  %s_tg_i8 = bitcast float addrspace(3)* %s_tg_base to i8 addrspace(3)*\n{_emit_strided_tensor_2d('S', '%s_tg_i8', BKV, BQ, 1, BKV, tc_f32, space='local')}"
        q_cast, k_cast = _emit_gptr_i8("%Q", "%q_off", "%q_i8", is_bf16=True, pfx="q"), _emit_gptr_i8("%K", "%k_off", "%k_i8", is_bf16=True, pfx="k")
        v_cast = "  %v_ptr = getelementptr inbounds bfloat, bfloat addrspace(1)* %V, i64 %v_off\n  %v_i8 = bitcast bfloat addrspace(1)* %v_ptr to i8 addrspace(1)*"
        if staged:
            k_cast = emit_attention_cache_tile(name, "K", D_k, chunk, "%dk0", workspace, prog, micro, eff_wg, boffs["k"], gather)
            v_cast = emit_attention_cache_tile(name, "V", D_v, BV, "%v0", workspace, prog, micro, eff_wg, boffs["k" if dual else "v"], gather)
            sk_d, sk_l, sv_d, sv_l = 1, chunk, 1, BV
        elif chunked:
            k_cast = f"""  %k_d = mul nuw i64 %dk64, {sk_d}
  %k_slice = add nuw i64 %k_off, %k_d
{_emit_gptr_i8("%K", "%k_slice", "%k_i8", is_bf16=True, pfx="k")}"""
        q_init = _emit_tensor_meta_setup("Q", 1 if fp32_q else sq_d, chunk if fp32_q else sq_m, e1="%s_rows")
        q_tensor = _ct_tensor_init("local" if fp32_q else "global", "%tQ", "%q_i8", "%eQ_p", "%sQ_p", tc_bf16)
        qk_header = "load_q" if fp32_q else "do_qk"
        qk_start = f"""qk_pre:
  %dk0 = add i32 0, 0
  %dk_len = add i32 0, {D_k}
  br label %{qk_header}
{qk_header}:"""
        qk_next = ""
        if chunked:
            zero_score = f"""{ct_qk.ptr('%score_el', '%s_raw', '%si')}
  %score_ptr = bitcast i8* %score_el to float*
  store float 0.000000e+00, float* %score_ptr, align 4
"""
            qk_start = f"""qk_pre:
{ct_qk.num('%num_el_s', '%s_raw', '%nt')}
  br label %clear_s_hdr
{ct_qk.iter_loop('clear_s', '%qk_pre', qk_header, '%s_raw', '%num_el_s', '%nt', zero_score, iv='%si', ok_v='%sok')}
{qk_header}:
  %dk0 = phi i32 [ 0, %clear_s_hdr ], [ %dk_next, %dk_latch ]
  %dk_left = sub nuw i32 {D_k}, %dk0
  %dk_tail = icmp ult i32 %dk_left, {chunk}
  %dk_len = select i1 %dk_tail, i32 %dk_left, i32 {chunk}
  %dk64 = zext i32 %dk0 to i64
  store i32 %dk_len, i32* %eK0, align 4"""
            qk_next = f"""  %dk_next = add nuw i32 %dk0, {chunk}
  %more_dk = icmp ult i32 %dk_next, {D_k}
  br i1 %more_dk, label %dk_latch, label %qk_done
dk_latch:
  call void @air.wg.barrier(i32 2, i32 1) #15
  br label %{qk_header}, !llvm.loop !98
qk_done:"""
        if fp32_q:
            qk_op = _NAX_TGTG_RUN_BF16 if staged else _NAX_TG_DV_RUN[("bf16", "bf16")]
            em = _AirFuncEmitter(name)
            em.cur_block = qk_header
            base = em.op("qbuf", f"getelementptr inbounds bfloat, bfloat addrspace(3)* %p_base, i64 {2 * BKV if dual else 0}")
            def copy_q(i: str, _: tuple[str, ...]) -> None:
                row = em.op("qr", f"udiv i32 {i}, %dk_len")
                col = em.op("qc", f"urem i32 {i}, %dk_len")
                src = em.i64_offset(em.i64_offset("%q_off", row, sq_m, "qrow"), em.i32_add("%dk0", col, "qd"), sq_d, "qsrc")
                val = em.load_elem_f32("%Q", src, q_atom, "qval")
                bf = em.op("qbf", f"fptrunc float {val} to bfloat")
                off = em.linear_offset_i64([(row, chunk), (col, 1)], "qdst")
                ptr = em.op("qp", f"getelementptr inbounds bfloat, bfloat addrspace(3)* {base}, i64 {off}")
                em.emit(f"  store bfloat {bf}, bfloat addrspace(3)* {ptr}, align 2")
            em.emit_for_loop("%tid", em.i32_mul("%s_rows", "%dk_len", "qcount"), eff_wg, copy_q, pfx="qcopy", done_lbl="do_qk")
            em.label("do_qk")
            if not staged:
                em.barrier()
            em.emit(f"  %q_i8 = bitcast bfloat addrspace(3)* {base} to i8 addrspace(3)*")
            qk_start += "\n" + "\n".join(em.lines)
        elif chunked:
            qk_start += f"""
  %q_d = mul nuw i64 %dk64, {sq_d}
  %q_slice = add nuw i64 %q_off, %q_d
{_emit_gptr_i8("%Q", "%q_slice", "%q_i8", is_bf16=True, pfx="q")}"""
        else:
            q_init += f"\n{q_cast}\n  store i32 {D_k}, i32* %eQ0, align 4\n{q_tensor}"
        if fp32_q or chunked:
            qk_start += f"\n  store i32 %dk_len, i32* %eQ0, align 4\n{q_tensor}"
        store_s_ir = f"{ct_qk.store_tg_f32('%s_raw', '%tS_raw', '%nt')}\n  call void @air.wg.barrier(i32 2, i32 1) #15"
        if fp32_q:
            store_s_ir = "  call void @air.wg.barrier(i32 2, i32 1) #15\n" + store_s_ir

        resc_body = (
            f"{ct_pv.coord('%o_raw', '%ri', '%coord_i8', dt_i32, '%nt')}\n  %olc = load i32, i32* %coord_0, align 4\n  %olc64 = zext i32 %olc to i64\n"
            f"  %rap = getelementptr inbounds [{BQ} x float], [{BQ} x float] addrspace(3)* {sm_a}, i64 0, i64 %olc64\n  %rav = load float, float addrspace(3)* %rap, align 4\n"
            f"{ct_pv.ptr('%op_el', '%o_raw', '%ri')}\n  %op_f = bitcast i8* %op_el to float*\n  %ov_old = load float, float* %op_f, align 4\n"
            f"  %ov_new = fmul fast float %ov_old, %rav\n  store float %ov_new, float* %op_f, align 4\n"
        )
        norm_body = (
            f"{ct_pv.coord('%o_raw', '%ni', '%coord_i8', dt_i32, '%nt')}\n  %nlc = load i32, i32* %coord_0, align 4\n  %nlr = load i32, i32* %coord_1, align 4\n"
            f"  %n_qok = icmp ult i32 %nlc, %s_rows\n  %n_vok = icmp ult i32 %nlr, %s_cols\n  %n_inb = and i1 %n_qok, %n_vok\n  br i1 %n_inb, label %norm_st, label %norm_latch\nnorm_st:\n"
            f"  %nlc64 = zext i32 %nlc to i64\n  %nlr64 = zext i32 %nlr to i64\n"
            f"  %nlp = getelementptr inbounds [{BQ} x float], [{BQ} x float] addrspace(3)* {sm_l}, i64 0, i64 %nlc64\n  %nlv = load float, float addrspace(3)* %nlp, align 4\n"
            f"  %nl_safe = call fast float @air.fast_fmax.f32(float %nlv, float {_f32_llvm_hex(1e-12)}) #11\n"
            f"{ct_pv.ptr('%nop', '%o_raw', '%ni')}\n  %nop_f = bitcast i8* %nop to float*\n  %nov = load float, float* %nop_f, align 4\n  %no_fin = fdiv fast float %nov, %nl_safe\n"
            f"  %qg_64 = add nuw i64 %q0_64, %nlc64\n  %vg_64 = add nuw i64 %v0_64, %nlr64\n"
            f"  %o_m = mul nuw i64 %qg_64, {so_m}\n  %o_d = mul nuw i64 %vg_64, {so_d}\n  %o_md = add nuw i64 %o_m, %o_d\n  %o_off = add nuw i64 {boffs['o']}, %o_md\n{o_store_ir}\n"
        )

        ir = (
            f"\n{cache_global}\n{ct_qk.desc_const(desc_qk)}\n{ct_pv.desc_const(desc_pv)}\n"
            f"{sm_s} = internal unnamed_addr addrspace(3) global [{tile_elems} x float] undef, align 16\n"
            f"{sm_rows} = internal unnamed_addr addrspace(3) global {row_ty} undef, align 16\n"
            f"{ct_qk.sz_fn(sz_s, sg_shift)}\n{ct_pv.sz_fn(sz_o, sg_shift)}\n"
            f"define void @{name}({_format_air_sig(fa_args)}) local_unnamed_addr #0 {{\nentry:\n"
            f"{chr(10).join(row_views)}\n  %coord = alloca [2 x i32], align 4\n{_emit_strided_allocas('Q', 'K', 'V', 'P')}\n"
            f"  %dqk = alloca {_DESC_TY}, align 4\n  %dpv = alloca {_DESC_TY}, align 4\n  %tsz = tail call i64 @mesh_tensor_size() #11\n"
            f"  %tQ_raw = alloca i8, i64 %tsz, align 8\n  %tK_raw = alloca i8, i64 %tsz, align 8\n  %tV_raw = alloca i8, i64 %tsz, align 8\n  %tP_raw = alloca i8, i64 %tsz, align 8\n{ts_alloc}\n"
            f"  %ssz = tail call i64 {sz_s}() #11\n  %s_raw = alloca i8, i64 %ssz, align 4\n  %osz = tail call i64 {sz_o}() #11\n  %o_raw = alloca i8, i64 %osz, align 4\n"
            f"  %gx_raw = extractelement <3 x i32> %group, i64 0\n  %gy_raw = extractelement <3 x i32> %group, i64 1\n  %gz_raw = extractelement <3 x i32> %group, i64 2\n"
            f"{bdec_ir}\n{q_blk_ir}\n  %q0 = shl nuw i32 %q_blk, {bq_sh}\n  %v0 = shl nuw i32 %gy_raw, {bv_sh}\n  %q0_64 = zext i32 %q0 to i64\n  %v0_64 = zext i32 %v0 to i64\n"
            f"{_emit_clamp_ext(Q_len, D_v, BQ, BV, row0='%q0', col0='%v0', lt_m='%lt_q', lt_n='%lt_v')}{k_lim_ir}\n{k_full_ir}\n"
            f"  %sg = lshr i32 %tid, 5\n  %lane = and i32 %tid, 31\n  %lane_ok = icmp ult i32 %lane, {BKV}\n  %lane_k = and i32 %lane, {BKV - 1}\n  %lane64 = zext i32 %lane_k to i64\n  %is_l0 = icmp eq i32 %lane, 0\n"
            f"  %lt_bq = icmp ult i32 %tid, {BQ}\n  br i1 %lt_bq, label %init_ml, label %init_tensors\ninit_ml:\n"
            f"  %tbq_64 = zext i32 %tid to i64\n  %im_p = getelementptr inbounds [{BQ} x float], [{BQ} x float] addrspace(3)* {sm_m}, i64 0, i64 %tbq_64\n"
            f"  %il_p = getelementptr inbounds [{BQ} x float], [{BQ} x float] addrspace(3)* {sm_l}, i64 0, i64 %tbq_64\n"
            f"  store float {_f32_llvm_hex(-1.0e30)}, float addrspace(3)* %im_p, align 4\n  store float 0.000000e+00, float addrspace(3)* %il_p, align 4\n"
            f"  br label %init_tensors\ninit_tensors:\n"
            f"  %sg64 = zext i32 %sg to i64\n  %rc_ptr = getelementptr inbounds {rc_ty}, {rc_ty} addrspace(3)* {sm_rc}, i64 0, i64 %sg64\n"
            f"  %q_m = mul nuw i64 %q0_64, {sq_m}\n  %q_off = add nuw i64 {boffs['q']}, %q_m\n{q_init}\n"
            f"{ts_init}\n{_emit_tensor_meta_setup('K', sk_d, sk_l, e0=D_k)}\n{_emit_tensor_meta_setup('V', sv_d, sv_l, e0='%s_cols')}\n"
            f"  %p_base = bitcast float addrspace(3)* %s_tg_base to bfloat addrspace(3)*\n  %p_i8 = bitcast bfloat addrspace(3)* %p_base to i8 addrspace(3)*\n"
            f"  %err_base = getelementptr inbounds bfloat, bfloat addrspace(3)* %p_base, i64 {BKV}\n  %err_i8 = bitcast bfloat addrspace(3)* %err_base to i8 addrspace(3)*\n"
            f"{_emit_tensor_meta_setup('P', 1, 2 * BKV, e1=BQ)}\n  %sgsz = tail call i32 @air.get_simdgroup_size.i32() #11\n  %nt = shl i32 %sgsz, {sg_shift}\n"
            f"{_ct_desc_copy('%dqk', desc_qk, 'dqk')}\n{_ct_desc_copy('%dpv', desc_pv, 'dpv')}\n"
            f"{ct_qk.init('%s_raw', '%nt')}\n{ct_qk.ptr('%s_base', '%s_raw', -1)}\n"
            f"{ct_pv.init('%o_raw', '%nt')}\n{ct_pv.ptr('%o_base', '%o_raw', -1)}\n{ct_pv.num('%num_el_o', '%o_raw', '%nt')}\n{_emit_coord_ptrs()}\n  br label %zero_o_hdr\n"
            f"{ct_pv.zero_loop('zero_o_hdr', 'zero_o_body', '%init_tensors', 'kv_pre', '%o_raw', is_f32=True, num_var='%num_el_o')}\n"
            f"kv_pre:\n  call void @air.wg.barrier(i32 2, i32 1) #15\n  %v_col_off = mul nuw i64 %v0_64, {sv_d}\n  %v_base_b = add nuw i64 {boffs['v']}, %v_col_off\n"
            f"  %has_kv = icmp ult i32 %k_start, %k_end\n  br i1 %has_kv, label %kv_loop, label %finalize\nkv_loop:\n"
            f"  %k0 = phi i32 [ %k_start, %kv_pre ], [ %k0_next, %kv_latch ]\n  %k0_64 = zext i32 %k0 to i64\n  %rem_k = sub nuw i32 %k_end, %k0\n  %lt_k = icmp ult i32 %rem_k, {BKV}\n  %k_len = select i1 %lt_k, i32 %rem_k, i32 {BKV}\n"
            f"  %not_k0 = icmp ne i32 %k0, %k_start\n  br label %qk_pre\n"
            f"{qk_start}\n  %k_l_off = mul nuw i64 %k0_64, {sk_l}\n  %k_off = add nuw i64 {boffs['k']}, %k_l_off\n{k_cast}\n  store i32 %k_len, i32* %eK1, align 4\n"
            f"{_ct_tensor_init(cache_space, '%tK', '%k_i8', '%eK_p', '%sK_p', tc_bf16)}\n{_ct_run(qk_op, '%dqk', '%tQ_raw', '%tK_raw', '%s_base', '%nt')}\n{qk_next}\n{store_s_ir}\n"
            f"  %is_inner = icmp ult i32 %k0, %k_full_end\n  br i1 %is_inner, label %sm_pre_in, label %sm_pre_bd\nsm_pre_in:\n  br label %sm_hdr_in\n{_sm_row_body(True)}\nsm_pre_bd:\n  br label %sm_hdr_bd\n{_sm_row_body(False)}\n"
            f"after_sm:\n  %any_rc = phi i1 [ %rc_any_in, %sm_latch_in ], [ %rc_any_bd, %sm_latch_bd ]\n"
            f"  br i1 %is_l0, label %mark_rc, label %sync_rc\nmark_rc:\n  %rc = zext i1 %any_rc to i32\n"
            f"  store i32 %rc, i32 addrspace(3)* %rc_ptr, align 4\n  br label %sync_rc\nsync_rc:\n"
            f"  %v_l_off = mul nuw i64 %k0_64, {sv_l}\n  %v_off = add nuw i64 %v_base_b, %v_l_off\n{v_cast}\n"
            f"  call void @air.wg.barrier(i32 2, i32 1) #15\n{chr(10).join(rc_loads)}\n  %jump = icmp ne i32 {flag}, 0\n"
            f"  %do_rc = and i1 %not_k0, %jump\n  br i1 %do_rc, label %resc_pre, label %do_pv\n"
            f"resc_pre:\n  br label %resc_hdr\n{ct_pv.iter_loop('resc', '%resc_pre', 'do_pv', '%o_raw', '%num_el_o', '%nt', resc_body, iv='%ri', ok_v='%rok')}\n"
            f"do_pv:\n"
            f"  store i32 %k_len, i32* %eV1, align 4\n{_ct_tensor_init(cache_space, '%tV', '%v_i8', '%eV_p', '%sV_p', tc_bf16)}\n"
            f"  store i32 %k_len, i32* %eP0, align 4\n{_ct_tensor_init('local', '%tP', '%p_i8', '%eP_p', '%sP_p', tc_bf16)}\n"
            f"{_ct_run(pv_op, '%dpv', '%tV_raw', '%tP_raw', '%o_base', '%nt')}\n"
            f"{_ct_tensor_init('local', '%tP', '%err_i8', '%eP_p', '%sP_p', tc_bf16)}\n"
            f"{_ct_run(pv_op, '%dpv', '%tV_raw', '%tP_raw', '%o_base', '%nt')}\n  call void @air.wg.barrier(i32 2, i32 1) #15\n  br label %kv_latch\n"
            f"kv_latch:\n  %k0_next = add nuw i32 %k0, {BKV}\n  %more_kv = icmp ult i32 %k0_next, %k_end\n  br i1 %more_kv, label %kv_loop, label %finalize, !llvm.loop !98\n"
            f"finalize:\n  br label %norm_hdr\n{ct_pv.iter_loop('norm', '%finalize', lse_done, '%o_raw', '%num_el_o', '%nt', norm_body, iv='%ni', ok_v='%nok')}\n"
            f"{lse_store_ir}\nexit:\n  ret void\n}}\n"
        )
        return self._register(AirKernelSpec(name, kind, eff_wg, dyn_args=fa_args, workgroup_barrier=True), ir)

    def emit_monoid_split_combine(
        self, name: str, total_batch: int, Q_len: int, D_v: int, num_splits: int, *,
        bv_tile: int | None = None, sc: Any = None,
    ) -> AirKernelSpec:
        """Combine normalized partial rows and natural-log LSEs over the same value grid."""
        from .contract_ir import TensorAtom
        from .tile_air_lowering import (
            _AirFuncEmitter, _F32_ZERO, _NEG_SENTINEL_F32, _atom_llvm_ty, _out_atom,
            _emit_lse_valid_i1, _emit_lse_value_f32, _emit_online_softmax_inv_l, _emit_online_softmax_step,
        )
        prog = sc.schedule.tile_program if sc and sc.schedule else None
        atom = _out_atom(prog) if prog is not None else TensorAtom.BF16
        batch_dims = sc.batch_dims if sc else (total_batch,)
        batch_strides = sc.batch_strides_o if sc else (Q_len * D_v,)
        row_stride, col_stride = (sc.stride_o_m, sc.stride_o_d) if sc else (D_v, 1)
        save_lse = sc and sc.save_lse
        axes: tuple[tuple[str, int | None], ...] = (("q", Q_len), ("b", total_batch))
        if bv_tile is not None:
            axes += (("v", None),)
        partial, stats = ("PARTIAL_O", "PARTIAL_LSE") if sc else ("O_part", "LSE")
        args: tuple[tuple[str, str, str], ...] = (
            ("buf_r", "float", partial), ("buf_r", "float", stats), ("buf_w", _atom_llvm_ty(atom)[1], "O"))
        if save_lse:
            args += (("buf_w", "float", "LSE"),)
        args += (("tid", "", "tid"), (f"group_u{len(axes)}", "", "group"))
        em = _AirFuncEmitter(name)
        ret = em.extract_group_and_guard(len(axes), axes)
        d = em.i32_add(em.i32_mul("%v", bv_tile), "%tid") if bv_tile is not None else "%tid"
        em.cbr(em.i32_cmp("ult", d, D_v), "combine", ret)
        em.label("combine")
        bdec, offsets = _emit_batch_decode("%b", batch_dims, [("o", batch_strides)])
        em.emit_block(bdec)
        base = em.linear_offset_i64([("%b", num_splits * Q_len), ("%q", 1)])

        def combine(s: str, state: tuple[str, ...]) -> tuple[str, ...]:
            m, l, o = state
            row = em.i64_offset(base, s, Q_len)
            lse = em.load_elem_f32(f"%{stats}", row, TensorAtom.FP32)
            def merge() -> tuple[str, str, str]:
                mn, ln, alpha, weight = _emit_online_softmax_step(em, m, l, lse)
                idx = em.i64_offset(em.i64_mul(row, D_v), d)
                value = em.load_elem_f32(f"%{partial}", idx, TensorAtom.FP32)
                return mn, ln, em.f32_fma(em.f32_mul(o, alpha), value, weight)
            return em.emit_if_vals(_emit_lse_valid_i1(em, lse), merge, tuple(("float", x) for x in state))

        m, l, o = em.emit_for_loop(0, num_splits, 1, combine, carried=(
            ("m", "float", _NEG_SENTINEL_F32), ("l", "float", _F32_ZERO), ("o", "float", _F32_ZERO)))
        ok, safe, inv = _emit_online_softmax_inv_l(em, l)
        col = em.linear_offset_i64([("%q", row_stride), (d, col_stride)])
        em.store_elem_f32("%O", em.i64_add(offsets["o"], col), em.f32_mul(o, inv), atom)
        if save_lse:
            em.cbr(em.i32_cmp("eq", d, 0), "save_lse", ret)
            em.label("save_lse")
            idx = em.linear_offset_i64([("%b", Q_len), ("%q", 1)])
            em.store_elem_f32("%LSE", idx, _emit_lse_value_f32(em, m, safe, ok), TensorAtom.FP32)
        em.br(ret)
        return self._register(*em.finish_kernel(args, ret, max_wg=bv_tile or D_v))

    @staticmethod
    def _lower_tensorops_abi_v2_to_v1(body: str) -> str:
        """Exact mechanical IR lowering pass from macOS 27.0 TensorOps ABI v2 to macOS 26.5 ABI v1."""
        body = re.sub(
            r"@__tensorops_impl_matmul2d_op_cooperative_tensor_(load_dv_b16|store_dv_b16|store_tg_f32)\(i32 noundef 2, ([^)]+?), i32 noundef -?\d+, (i32 noundef %[A-Za-z0-9_]+)\)",
            r"@__tensorops_impl_matmul2d_op_cooperative_destination_tensor_\1(\2, \3)", body,
        )
        body = body.replace(
            "@__tensorops_impl_matmul2d_op_cooperative_tensor_data_size(i32 noundef 2, ",
            "@__tensorops_impl_matmul2d_op_cooperative_destination_data_size(",
        )
        body = re.sub(
            r"@__tensorops_impl_matmul2d_op_cooperative_tensor_(init|num_elements|get_element_pointer|is_valid_element|get_coordinate)\(i32 noundef 2, ",
            r"@__tensorops_impl_matmul2d_op_cooperative_destination_tensor_\1(", body,
        )
        return re.sub(
            r"@__tensorops_impl_matmul2d_op_run_cooperative_([a-z0-9_]+)_v2\(([^,]+), ([^,]+), i32 noundef 2, i32 noundef 0, i32 noundef 0, i32 noundef 0, i32 noundef -?\d+, i32 noundef -?\d+, ([^,]+), i32 noundef 2, i32 noundef 0, i32 noundef 0, i32 noundef 0, i32 noundef -?\d+, i32 noundef -?\d+, ([^,]+), ([^)]+)\)",
            r"@__tensorops_impl_matmul2d_op_run_cooperative_\1(\2, \3, i32 noundef 2, \4, i32 noundef 2, \5, \6)", body,
        )

    def build_ir(self) -> str:
        c = self.cap
        sdk_maj, sdk_min = c.sdk_version
        air_maj, air_min, air_pat = c.air_version
        mtl_maj, mtl_min, mtl_pat = c.metal_language_version

        v1 = c.abi_version == 1
        pfx, p0 = ("cooperative_destination_tensor_", "") if v1 else ("cooperative_tensor_", "i32 noundef, ")
        d7, sfx = f"{p0}i32, i32, i32, i8, i8, i8, i32", ' local_unnamed_addr #7 section "air.externally_defined"'
        run_sig = f"({_DESC_TY}* noundef nonnull align 4 dereferenceable(20), i8* noundef, i32 noundef, " + (
            "i8* noundef, i32 noundef, i8* noundef, i32 noundef)" if v1 else ", ".join(["i32 noundef"] * 5) + ", i8* noundef, " + ", ".join(["i32 noundef"] * 6) + ", i8* noundef, i32 noundef)"
        )
        run_ops = ("dv_f16_dv_f16_f32", "dv_i8_dv_i8_i32", "dv_i8_tg_i8_i32", "tg_i8_dv_i8_i32", "tg_i8_tg_i8_i32", "dv_b16_dv_b16_f32", "dv_b16_tg_b16_f32", "tg_b16_dv_b16_f32", "tg_b16_tg_b16_f32") + (() if v1 else ("dv_i8_dv_i4_i32", "tg_i8_dv_i4_i32"))
        tensorops_decls = "\n".join([
            f"declare i64 @__tensorops_impl_matmul2d_op_{'cooperative_destination_data_size' if v1 else 'cooperative_tensor_data_size'}({d7}, i32 noundef, i32 noundef, i32 noundef, i32 noundef){sfx}",
            f"declare void @__tensorops_impl_matmul2d_op_{pfx}init({d7}, i8* noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef){sfx}",
            f"declare i8* @__tensorops_impl_matmul2d_op_{pfx}get_element_pointer({d7}, i8* noundef, i16 noundef zeroext, i32 noundef, i32 noundef, i32 noundef){sfx}",
            f"declare zeroext i16 @__tensorops_impl_matmul2d_op_{pfx}num_elements({d7}, i8* noundef, i32 noundef, i32 noundef, i32 noundef){sfx}",
            f"declare zeroext i1 @__tensorops_impl_matmul2d_op_{pfx}is_valid_element({d7}, i8* noundef, i16 noundef zeroext, i32 noundef, i32 noundef, i32 noundef, i32 noundef){sfx}",
            f"declare void @__tensorops_impl_matmul2d_op_{pfx}get_coordinate({d7}, i8* noundef, i16 noundef zeroext, i8* noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef){sfx}",
            f"declare void @__tensorops_impl_matmul2d_op_{pfx}load_dv_b16({d7}, i8* noundef, i8* noundef, {', '.join(['i32 noundef'] * (5 if v1 else 6))}){sfx}",
            f"declare void @__tensorops_impl_matmul2d_op_{pfx}store_dv_b16({d7}, i8* noundef, i8* noundef, {', '.join(['i32 noundef'] * (4 if v1 else 5))}){sfx}",
            f"declare void @__tensorops_impl_matmul2d_op_{pfx}store_tg_f32({d7}, i8* noundef, i8* noundef, {', '.join(['i32 noundef'] * (4 if v1 else 5))}){sfx}",
            *(f"declare void @__tensorops_impl_matmul2d_op_run_cooperative_{op}{'' if v1 else '_v2'}{run_sig}{sfx}" for op in run_ops),
        ])

        std_decls = "\n".join([
            "declare void @llvm.memcpy.p0i8.p0i8.i64(i8* noalias nocapture writeonly, i8* noalias nocapture readonly, i64, i1 immarg) #8",
            "declare void @llvm.assume(i1)",
            "declare void @llvm.experimental.noalias.scope.decl(metadata)",
            "declare void @llvm.lifetime.start.p3i8(i64 immarg, i8 addrspace(3)* nocapture)",
            "declare void @llvm.lifetime.end.p3i8(i64 immarg, i8 addrspace(3)* nocapture)",
            "declare i16 @air.get_descriptor_size_tensor(i16, i16) local_unnamed_addr #4",
            "declare i32 @air.get_simdgroup_size.i32() local_unnamed_addr #4",
            "declare float @air.convert.f.f32.s.i32(i32) local_unnamed_addr #4",
            "declare <4 x float> @air.convert.f.v4f32.s.v4i8(<4 x i8>) local_unnamed_addr #4",
            "declare <4 x float> @air.convert.f.v4f32.s.v4i32(<4 x i32>) local_unnamed_addr #4",
            "declare float @air.fma.f32(float, float, float) local_unnamed_addr #4",
            "declare i32 @air.mul_hi.u.i32(i32, i32) local_unnamed_addr #4",
            "declare <4 x float> @air.fma.v4f32(<4 x float>, <4 x float>, <4 x float>) local_unnamed_addr #4",
            "declare <4 x half> @air.fma.v4f16(<4 x half>, <4 x half>, <4 x half>) local_unnamed_addr #4",
            "declare i8 @air.convert.s.i8.f.f32(float) local_unnamed_addr #4",
            *(f"declare float @air.{fn}.f32(float) local_unnamed_addr #4" for fn in ("fast_sqrt", "fast_rsqrt", "fast_exp", "fast_exp2", "fast_log", "fast_tanh", "fast_fabs", "fast_rint")),
            "declare float @air.fast_atan2.f32(float, float) local_unnamed_addr #4",
            "declare float @air.fast_fmax.f32(float, float) local_unnamed_addr #4",
            "declare float @air.fast_fmin.f32(float, float) local_unnamed_addr #4",
            "declare float @air.fast_clamp.f32(float, float, float) local_unnamed_addr #4",
            "declare float @air.simd_sum.f32(float) local_unnamed_addr #15",
            "declare float @air.simd_max.f32(float) local_unnamed_addr #15",
            "declare float @air.simd_min.f32(float) local_unnamed_addr #15",
            "declare i32 @air.simd_or.u.i32(i32) local_unnamed_addr #15",
            "declare float @air.simd_shuffle.f32(float, i16) local_unnamed_addr #15",
            "declare i32 @air.simd_shuffle.i32(i32, i16) local_unnamed_addr #15",
            "declare float @air.simd_shuffle_xor.f32(float, i16) local_unnamed_addr #15",
            "declare void @air.wg.barrier(i32, i32) local_unnamed_addr #15",
            "declare void @air.simdgroup.barrier(i32, i32) local_unnamed_addr #15",
            *(f"declare i{w} @air.load.system_coherent.volatile.i{w}.p1i{w}(i{w} addrspace(1)* noundef) local_unnamed_addr #9" for w in (8, 16, 32, 64)),
            *(f"declare void @air.store.system_coherent.volatile.i{w}.p1i{w}(i{w}, i{w} addrspace(1)* noundef) local_unnamed_addr #9" for w in (8, 16, 32, 64)),
            *(f"declare i{w} @air.load.system_coherent.i{w}.p1i{w}(i{w} addrspace(1)* noundef) local_unnamed_addr #13" for w in (8, 16, 32, 64)),
            *(f"declare void @air.store.system_coherent.i{w}.p1i{w}(i{w}, i{w} addrspace(1)* noundef) local_unnamed_addr #14" for w in (8, 16, 32, 64)),
            "declare void @air.atomic.fence(i32, i32, i32) local_unnamed_addr #9",
            "declare i32 @air.atomic.global.load.i32(i32 addrspace(1)* nocapture, i32, i32, i1) local_unnamed_addr #10",
            "declare i32 @air.atomic.global.add.u.i32(i32 addrspace(1)* nocapture, i32, i32, i32, i1) local_unnamed_addr #10",
            "declare i32 @air.atomic.global.or.u.i32(i32 addrspace(1)* nocapture, i32, i32, i32, i1) local_unnamed_addr #10",
            "declare void @air.atomic.global.store.i32(i32 addrspace(1)* nocapture, i32, i32, i32, i1) local_unnamed_addr #10",
            "declare void @air.init_strided_private_tensor.i32.global(%struct._tensor_t* nocapture writeonly, i16, i8 addrspace(1)* readnone, i8* nocapture readonly, i8* nocapture readonly, i8) local_unnamed_addr #6",
            "declare void @air.init_strided_private_tensor.i32.local(%struct._tensor_t* nocapture writeonly, i16, i8 addrspace(3)* readnone, i8* nocapture readonly, i8* nocapture readonly, i8) local_unnamed_addr #6",
            "declare void @air.slice_private_tensor_private_tensor.s.i32(%struct._tensor_t* nocapture writeonly, %struct._tensor_t* nocapture readonly, i16, i8* nocapture readonly, i8* nocapture readonly) local_unnamed_addr #6",
        ])
        header = (
            f'source_filename = "{self.module_name}"\ntarget datalayout = "{c.datalayout}"\ntarget triple = "{c.target_triple}"\n\n'
            f"{_DESC_TY} = type {{ i32, i32, i32, i8, i8, i8, i32 }}\n%struct._tensor_t = type opaque\n\n"
            f"{std_decls}\n{tensorops_decls}\n\n"
            "define linkonce_odr hidden i64 @mesh_tensor_size() local_unnamed_addr #2 {\n"
            "  %s = tail call i16 @air.get_descriptor_size_tensor(i16 2, i16 4) #11\n  %z = zext i16 %s to i64\n  ret i64 %z\n}\n"
        )
        fp_attrs = '"approx-func-fp-math"="true" "frame-pointer"="all" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true"'
        ieee_attrs = '"frame-pointer"="all" "no-builtins" "no-trapping-math"="true" "stack-protector-buffer-size"="8"'
        fn_attr_ids: Dict[Tuple[int, bool, bool], int] = {}
        fn_attr_defs: List[str] = []
        next_fn_attr = 20

        bodies = "".join(self._bodies)
        any_strict_ieee = any(bool(sp.strict_ieee) for sp in self._specs)
        for sp in self._specs:
            wg_val = max(1, int(sp.max_wg_size))
            akey = (wg_val, bool(sp.strict_ieee), bool(sp.is_persistent))
            aid_fn = fn_attr_ids.get(akey)
            if aid_fn is None:
                aid_fn = next_fn_attr
                next_fn_attr += 1
                fn_attr_ids[akey] = aid_fn
                eff_fp = ieee_attrs if sp.strict_ieee else fp_attrs
                term_attrs = "" if sp.is_persistent else "mustprogress "
                ret_attrs = "" if sp.is_persistent else " willreturn"
                fn_attr_defs.append(
                    f'attributes #{aid_fn} = {{ convergent {term_attrs}nounwind{ret_attrs} "max-work-group-size"="{wg_val}" "min-legal-vector-width"="0" {eff_fp} }}'
                )
            bodies = re.sub(
                rf"(define\s+void\s+@{re.escape(sp.name)}\([^\n]*\)\s*local_unnamed_addr\s+)#\d+(\s*\{{)",
                rf"\g<1>#{aid_fn}\g<2>",
                bodies,
                count=1,
            )
            assumes: List[str] = []
            if any(ak == "tid" and anm == "tid" for ak, _, anm in sp.dyn_args):
                assumes.append(f"  %__wg_tid_ok = icmp ult i32 %tid, {wg_val}\n  call void @llvm.assume(i1 %__wg_tid_ok)\n")
            if any(ak == "lane" and anm == "lane" for ak, _, anm in sp.dyn_args):
                assumes.append("  %__wg_lane_ok = icmp ult i32 %lane, 32\n  call void @llvm.assume(i1 %__wg_lane_ok)\n")
            if assumes:
                k_hdr_m = re.search(rf"define\s+void\s+@{re.escape(sp.name)}\([^\n]*\)\s*local_unnamed_addr\s+#\d+\s*\{{\s*\nentry:\s*\n", bodies)
                if k_hdr_m and "%__wg_tid_ok" not in bodies[k_hdr_m.end():k_hdr_m.end() + 120] and "%__wg_lane_ok" not in bodies[k_hdr_m.end():k_hdr_m.end() + 120]:
                    bodies = bodies[:k_hdr_m.end()] + "".join(assumes) + bodies[k_hdr_m.end():]

        if v1:
            bodies = self._lower_tensorops_abi_v2_to_v1(bodies)

        max_ref_md = 399
        for m_md in re.finditer(r"!(\d+)", bodies + "\n" + "\n".join(self._extra_md_defs)):
            v_md = int(m_md.group(1))
            if v_md > max_ref_md:
                max_ref_md = v_md
        mid = max_ref_md + 1
        fresh_loop_defs: List[str] = []

        def _freshen_loop_md(m: re.Match[str]) -> str:
            nonlocal mid
            tag_id = int(m.group(1))
            lid = mid
            mid += 1
            if tag_id == 97:
                fresh_loop_defs.append(f"!{lid} = distinct !{{!{lid}, !102}}")
            elif tag_id == 98:
                fresh_loop_defs.append(f"!{lid} = distinct !{{!{lid}, !100}}")
            else:
                fresh_loop_defs.append(f"!{lid} = distinct !{{!{lid}, !100, !101}}")
            return f"!llvm.loop !{lid}"

        bodies = re.sub(r"!llvm\.loop\s+!(97|98|99)\b", _freshen_loop_md, bodies)

        k_meta_ids: List[str] = []
        k_meta_defs: List[str] = []
        schema_cache: Dict[Tuple[Tuple[Tuple[str, str, str], ...], Tuple[Tuple[str, int, int, bool], ...]], Tuple[str, str]] = {}
        for sp in self._specs:
            args_schema = tuple(sp.dyn_args)
            if not args_schema:
                raise ValueError(f"AirKernelSpec({sp.name!r}) missing explicit dyn_args schema; refusing hardcoded fallback")
            bc_tuple = tuple(sp.buf_contracts)
            bc_by_name = {nm: (int(sz), int(al), bool(imm)) for nm, sz, al, imm in bc_tuple}
            ckey = (args_schema, bc_tuple)
            cached = schema_cache.get(ckey)
            if cached is None:
                sig_parts, arg_ids, buf_loc = [], [], 0
                for a_idx, (ak, aty, anm) in enumerate(args_schema):
                    aid, mid = mid, mid + 1
                    arg_ids.append(f"!{aid}")
                    if ak in ("buf_r", "buf_w", "buf_rw"):
                        sz, mty = _TY_META[aty]
                        ir_ty = "i8" if aty == "u8" else aty
                        acc = "air.read" if ak == "buf_r" else ("air.read_write" if ak == "buf_rw" else "air.write")
                        sig_parts.append(f"{ir_ty} addrspace(1)*")
                        bsz_md = f'!"air.buffer_size", i32 {bc_by_name[anm][0]}, ' if (anm in bc_by_name and bc_by_name[anm][0] > 0) else ""
                        k_meta_defs.append(f'!{aid} = !{{i32 {a_idx}, !"air.buffer", {bsz_md}!"air.location_index", i32 {buf_loc}, i32 1, !"{acc}", !"air.address_space", i32 1, !"air.arg_type_size", i32 {sz}, !"air.arg_type_align_size", i32 {sz}, !"air.arg_type_name", !"{mty}", !"air.arg_name", !"{anm}"}}')
                        buf_loc += 1
                    elif ak == "const_buf":
                        sz, mty = _TY_META[aty]
                        ir_ty = "i8" if aty == "u8" else aty
                        sig_parts.append(f"{ir_ty} addrspace(2)*")
                        bsz_md = f'!"air.buffer_size", i32 {bc_by_name[anm][0]}, ' if (anm in bc_by_name and bc_by_name[anm][0] > 0) else ""
                        k_meta_defs.append(f'!{aid} = !{{i32 {a_idx}, !"air.buffer", {bsz_md}!"air.location_index", i32 {buf_loc}, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 {sz}, !"air.arg_type_align_size", i32 {sz}, !"air.arg_type_name", !"{mty}", !"air.arg_name", !"{anm}"}}')
                        buf_loc += 1
                    elif ak == "const_f32":
                        sig_parts.append("float addrspace(2)*")
                        k_meta_defs.append(f'!{aid} = !{{i32 {a_idx}, !"air.buffer", !"air.buffer_size", i32 4, !"air.location_index", i32 {buf_loc}, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"{anm}"}}')
                        buf_loc += 1
                    else:
                        ir_ty, air_attr, mty = _SYS_META[ak]
                        sig_parts.append(ir_ty)
                        k_meta_defs.append(f'!{aid} = !{{i32 {a_idx}, !"{air_attr}", !"air.arg_type_name", !"{mty}", !"air.arg_name", !"{anm}"}}')
                al_id, mid = mid, mid + 1
                k_meta_defs.append(f'!{al_id} = !{{{", ".join(arg_ids)}}}')
                cached = (f"void ({', '.join(sig_parts)})*", f"!{al_id}")
                schema_cache[ckey] = cached
            sig, arg_md = cached
            k_meta_ids.append(f"!{mid}")
            k_meta_defs += [f"!{mid} = !{{{sig} @{sp.name}, !10, {arg_md}, !{mid + 1}}}", f'!{mid + 1} = !{{!"air.max_work_group_size", i32 {sp.max_wg_size}}}']
            mid += 2

        fm_opt = "air.compile.fast_math_disable" if any_strict_ieee else "air.compile.fast_math_enable"
        extra_md_block = ("\n".join(self._extra_md_defs) + "\n") if self._extra_md_defs else ""
        fresh_loop_block = ("\n".join(fresh_loop_defs) + "\n") if fresh_loop_defs else ""
        fn_attr_block = ("\n".join(fn_attr_defs) + "\n") if fn_attr_defs else ""
        footer = (
            f'\nattributes #0 = {{ convergent nounwind "min-legal-vector-width"="0" {fp_attrs} }}\n'
            'attributes #2 = { mustprogress nofree nosync readnone speculatable willreturn "deferred-static-alloca-size" }\n'
            "attributes #4 = { mustprogress nofree nosync nounwind readnone speculatable willreturn }\n"
            "attributes #6 = { argmemonly mustprogress nofree nosync nounwind willreturn }\n"
            f"attributes #7 = {{ convergent {fp_attrs} }}\n"
            "attributes #8 = { argmemonly mustprogress nofree nounwind willreturn }\n"
            "attributes #9 = { nounwind }\n"
            "attributes #10 = { argmemonly nofree nounwind willreturn }\n"
            "attributes #11 = { nounwind readnone willreturn }\n"
            'attributes #12 = { convergent nobuiltin nounwind "no-builtins" }\n'
            "attributes #13 = { argmemonly nofree nounwind readonly willreturn }\n"
            "attributes #14 = { argmemonly nofree nounwind writeonly willreturn }\n"
            "attributes #15 = { convergent mustprogress nounwind willreturn }\n"
            f"{fn_attr_block}\n"
            f"!llvm.module.flags = !{{!0, !1, !2, !3, !4, !5, !6, !7, !8}}\n!air.kernel = !{{{', '.join(k_meta_ids)}}}\n"
            "!air.compile_options = !{!18, !19, !20}\n!llvm.ident = !{!21}\n!air.version = !{!22}\n!air.language_version = !{!23}\n\n"
            f'!0 = !{{i32 2, !"SDK Version", [2 x i32] [i32 {sdk_maj}, i32 {sdk_min}]}}\n!1 = !{{i32 1, !"wchar_size", i32 4}}\n'
            '!2 = !{i32 7, !"frame-pointer", i32 2}\n!3 = !{i32 7, !"air.max_device_buffers", i32 31}\n!4 = !{i32 7, !"air.max_constant_buffers", i32 31}\n'
            '!5 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}\n!6 = !{i32 7, !"air.max_textures", i32 128}\n'
            '!7 = !{i32 7, !"air.max_read_write_textures", i32 8}\n!8 = !{i32 7, !"air.max_samplers", i32 16}\n!10 = !{}\n'
            f'!18 = !{{!"air.compile.denorms_disable"}}\n!19 = !{{!"{fm_opt}"}}\n!20 = !{{!"air.compile.framebuffer_fetch_enable"}}\n'
            f'!21 = !{{!"mesh-direct-air-emitter 2.0 ({c.key})"}}\n!22 = !{{i32 {air_maj}, i32 {air_min}, i32 {air_pat}}}\n'
            f'!23 = !{{!"Metal", i32 {mtl_maj}, i32 {mtl_min}, i32 {mtl_pat}}}\n'
            '!100 = !{!"llvm.loop.mustprogress"}\n!101 = !{!"llvm.loop.unroll.full"}\n!102 = !{!"llvm.loop.unroll.disable"}\n'
            + extra_md_block + fresh_loop_block + "\n".join(k_meta_defs) + "\n"
        )
        return header + bodies + footer


_AIR_NAX_DESC_CONST_RE = re.compile(
    r"%struct\._desc_t\s*\{\s*i32\s+(-?\d+)\s*,\s*i32\s+(-?\d+)\s*,\s*i32\s+(-?\d+)\s*,"
)
_AIR_NAX_DESC_CALL_RE = re.compile(
    r"@__tensorops_impl_matmul2d_op_[A-Za-z0-9_]+\(\s*i32\s+noundef\s+2\s*,\s*i32\s+(-?\d+)\s*,\s*i32\s+(-?\d+)\s*,\s*i32\s+(-?\d+)\s*,"
)


def _validate_air_nax_descriptors(ll_source: str) -> None:
    """Fail closed before assembling if any Metal NAX descriptor has non-positive (bm, bn, bk)."""
    for rx in (_AIR_NAX_DESC_CONST_RE, _AIR_NAX_DESC_CALL_RE):
        for m in rx.finditer(ll_source):
            bm_i, bn_i, bk_i = int(m.group(1)), int(m.group(2)), int(m.group(3))
            if bm_i <= 0 or bn_i <= 0 or bk_i <= 0:
                raise ValueError(
                    f"Refusing to assemble non-terminating Metal NAX descriptor with bm={bm_i}, bn={bn_i}, bk={bk_i} "
                    f"(all dimensions must be > 0; use _BK_FULL={_BK_FULL} for full-K)"
                )


def compile_air_metallib(
    ll_source: str, cap: AirCapability, *, toolchain: Optional[AirToolchain] = None,
    cache_dir: Optional[Path] = None,
) -> bytes:
    """Assemble and optimize AIR LLVM IR into a validated Metal 4 .metallib via ``ArtifactCache``."""
    _validate_air_nax_descriptors(ll_source)
    cache = _AIR_CACHE if cache_dir is None else ArtifactCache(namespace="air", cache_dir=cache_dir)
    tc = toolchain or find_air_toolchain()
    opt_flag = "-O3" if cap.features.get("air_opt_o3", True) else "none"
    tc_fp = tc.toolchain_hash if tc is not None else "none"
    key = ArtifactKey(
        target_arch=cap.key,
        ir_hash=sha256_hex(ll_source),
        toolchain_hash=sha256_hex(f"{tc_fp}:{opt_flag}:L1L8v1"),
        artifact_kind="air_metallib",
        ext=".metallib",
    )

    def _build() -> bytes:
        if tc is None:
            raise RuntimeError("Apple AIR toolchain (air-as / air-opt / metallib) not found; install Xcode Metal Toolchain.")
        env = os.environ.copy()
        if tc.developer_dir:
            env["DEVELOPER_DIR"] = tc.developer_dir
        with tempfile.TemporaryDirectory(prefix="mesh_air_") as td:
            ll_p, bc_p, opt_p, lib_p = (os.path.join(td, fn) for fn in ("mod.ll", "mod.bc", "mod_opt.bc", "mod.metallib"))
            Path(ll_p).write_text(ll_source, encoding="utf-8")
            subprocess.check_call([tc.air_as, ll_p, "-o", bc_p], env=env)
            in_bc = opt_p if cap.features.get("air_opt_o3", True) else bc_p
            if cap.features.get("air_opt_o3", True):
                subprocess.check_call([tc.air_opt, "-O3", bc_p, "-o", opt_p], env=env)
            subprocess.check_call([tc.metallib, in_bc, "-o", lib_p], env=env)
            if tc.air_validate:
                subprocess.check_call([tc.air_validate, lib_p], env=env)
            return Path(lib_p).read_bytes()

    return cache.get_or_build(key, _build)


def compile_air_icb_control_metallib(cap: AirCapability) -> bytes:
    mod = AirModuleBuilder(cap, module_name="mesh_icb_control")
    mod._specs.extend((
        AirKernelSpec(name="air_icb_wait_step", kind="icb_sync", max_wg_size=1, dyn_args=(("buf_rw", "i32", "go"), ("buf_rw", "i32", "ctr"), ("buf_rw", "i32", "ctrl"), ("buf_r", "i32", "rng_in"), ("buf_w", "i32", "rng_gpu")), is_persistent=True),
        AirKernelSpec(name="air_icb_sig_step", kind="icb_sync", max_wg_size=1, dyn_args=(("buf_rw", "i32", "ctr"), ("buf_rw", "i32", "done"), ("buf_rw", "i32", "ctrl"))),
        AirKernelSpec(name="air_icb_cb_finished", kind="icb_sync", max_wg_size=1, dyn_args=(("buf_rw", "i32", "cb_done"), ("buf_r", "i32", "cb_id"))),
        AirKernelSpec(name="air_icb_copy_u32", kind="icb_copy", max_wg_size=256, dyn_args=(("buf_r", "i32", "src"), ("buf_w", "i32", "dst"), ("buf_r", "i32", "cfg"), ("gid_u1", "", "gid"))),
        AirKernelSpec(name="air_icb_ingest_u32", kind="icb_copy", max_wg_size=256, dyn_args=(("buf_r", "i64", "va_buf"), ("buf_w", "i32", "dst"), ("buf_r", "i32", "cfg"), ("gid_u1", "", "gid"))),
        AirKernelSpec(name="air_icb_publish_u32", kind="icb_copy", max_wg_size=256, dyn_args=(("buf_r", "i32", "src"), ("buf_w", "i32", "dst"), ("buf_r", "i32", "cfg"), ("gid_u1", "", "gid"))),
    ))
    mod._bodies.append(r'''
define void @air_icb_wait_step(i32 addrspace(1)* noalias nocapture noundef %go, i32 addrspace(1)* noalias nocapture noundef %ctr, i32 addrspace(1)* noalias nocapture noundef %ctrl, i32 addrspace(1)* noalias nocapture noundef readonly %rng_in, i32 addrspace(1)* noalias nocapture noundef writeonly %rng_gpu) local_unnamed_addr #0 {
entry:
  %gloc_p = getelementptr inbounds i32, i32 addrspace(1)* %rng_gpu, i64 0
  %glen_p = getelementptr inbounds i32, i32 addrspace(1)* %rng_gpu, i64 1
  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9
  %pk0 = call i32 @air.load.system_coherent.volatile.i32.p1i32(i32 addrspace(1)* noundef align 4 %ctrl) #9
  %already_pk = icmp ne i32 %pk0, 0
  br i1 %already_pk, label %zero_len, label %arm

arm:
  %cur = call i32 @air.load.system_coherent.volatile.i32.p1i32(i32 addrspace(1)* noundef align 4 %ctr) #9
  %want = add i32 %cur, 1
  br label %poll

poll:
  %sp = phi i32 [ 0, %arm ], [ %sp_n, %poll_next ]
  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9
  %v = call i32 @air.load.system_coherent.volatile.i32.p1i32(i32 addrspace(1)* noundef align 4 %go) #9
  %is_quit = icmp eq i32 %v, -1
  br i1 %is_quit, label %park, label %chk_go

chk_go:
  %ok = icmp uge i32 %v, %want
  br i1 %ok, label %ready, label %poll_next

poll_next:
  %sp_n = add nuw i32 %sp, 1
  %timed_out = icmp uge i32 %sp_n, 400000
  br i1 %timed_out, label %park, label %poll, !llvm.loop !97

park:
  call void @air.store.system_coherent.volatile.i32.p1i32(i32 1, i32 addrspace(1)* noundef align 4 %ctrl) #9
  br label %zero_len

zero_len:
  store i32 0, i32 addrspace(1)* %gloc_p, align 4
  store i32 0, i32 addrspace(1)* %glen_p, align 4
  br label %exit

ready:
  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9
  %iloc_p = getelementptr inbounds i32, i32 addrspace(1)* %rng_in, i64 0
  %ilen_p = getelementptr inbounds i32, i32 addrspace(1)* %rng_in, i64 1
  %loc = call i32 @air.load.system_coherent.volatile.i32.p1i32(i32 addrspace(1)* noundef align 4 %iloc_p) #9
  %len = call i32 @air.load.system_coherent.volatile.i32.p1i32(i32 addrspace(1)* noundef align 4 %ilen_p) #9
  store i32 %loc, i32 addrspace(1)* %gloc_p, align 4
  store i32 %len, i32 addrspace(1)* %glen_p, align 4
  br label %exit

exit:
  ret void
}

define void @air_icb_sig_step(i32 addrspace(1)* noalias nocapture noundef %ctr, i32 addrspace(1)* noalias nocapture noundef %done, i32 addrspace(1)* noalias nocapture noundef %ctrl) local_unnamed_addr #0 {
entry:
  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9
  %pk = call i32 @air.load.system_coherent.volatile.i32.p1i32(i32 addrspace(1)* noundef align 4 %ctrl) #9
  %skip = icmp ne i32 %pk, 0
  br i1 %skip, label %exit, label %commit

commit:
  %cur = call i32 @air.load.system_coherent.volatile.i32.p1i32(i32 addrspace(1)* noundef align 4 %ctr) #9
  %nxt = add i32 %cur, 1
  call void @air.store.system_coherent.volatile.i32.p1i32(i32 %nxt, i32 addrspace(1)* noundef align 4 %ctr) #9
  call void @air.store.system_coherent.volatile.i32.p1i32(i32 %nxt, i32 addrspace(1)* noundef align 4 %done) #9
  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9
  br label %exit

exit:
  ret void
}

define void @air_icb_cb_finished(i32 addrspace(1)* noalias nocapture noundef %cb_done, i32 addrspace(1)* noalias nocapture noundef readonly %cb_id) local_unnamed_addr #0 {
entry:
  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9
  %id = load i32, i32 addrspace(1)* %cb_id, align 4
  call void @air.store.system_coherent.volatile.i32.p1i32(i32 %id, i32 addrspace(1)* noundef align 4 %cb_done) #9
  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9
  ret void
}

define void @air_icb_copy_u32(i32 addrspace(1)* noalias nocapture noundef readonly %src, i32 addrspace(1)* noalias nocapture noundef writeonly %dst, i32 addrspace(1)* noalias nocapture noundef readonly %cfg, i32 noundef %gid) local_unnamed_addr #0 {
entry:
  %n = load i32, i32 addrspace(1)* %cfg, align 4
  %base = shl i32 %gid, 2
  %inb = icmp ult i32 %base, %n
  br i1 %inb, label %chk4, label %exit

chk4:
  %end4 = add nuw i32 %base, 4
  %full4 = icmp ule i32 %end4, %n
  br i1 %full4, label %vec4, label %tail

vec4:
  %b64 = zext i32 %base to i64
  %s0 = getelementptr inbounds i32, i32 addrspace(1)* %src, i64 %b64
  %d0 = getelementptr inbounds i32, i32 addrspace(1)* %dst, i64 %b64
  %v0 = load i32, i32 addrspace(1)* %s0, align 4
  store i32 %v0, i32 addrspace(1)* %d0, align 4
  %s1 = getelementptr inbounds i32, i32 addrspace(1)* %s0, i64 1
  %d1 = getelementptr inbounds i32, i32 addrspace(1)* %d0, i64 1
  %v1 = load i32, i32 addrspace(1)* %s1, align 4
  store i32 %v1, i32 addrspace(1)* %d1, align 4
  %s2 = getelementptr inbounds i32, i32 addrspace(1)* %s0, i64 2
  %d2 = getelementptr inbounds i32, i32 addrspace(1)* %d0, i64 2
  %v2 = load i32, i32 addrspace(1)* %s2, align 4
  store i32 %v2, i32 addrspace(1)* %d2, align 4
  %s3 = getelementptr inbounds i32, i32 addrspace(1)* %s0, i64 3
  %d3 = getelementptr inbounds i32, i32 addrspace(1)* %d0, i64 3
  %v3 = load i32, i32 addrspace(1)* %s3, align 4
  store i32 %v3, i32 addrspace(1)* %d3, align 4
  br label %exit

tail:
  %ti = phi i32 [ %base, %chk4 ], [ %ti_n, %tail ]
  %ti64 = zext i32 %ti to i64
  %tsp = getelementptr inbounds i32, i32 addrspace(1)* %src, i64 %ti64
  %tdp = getelementptr inbounds i32, i32 addrspace(1)* %dst, i64 %ti64
  %tv = load i32, i32 addrspace(1)* %tsp, align 4
  store i32 %tv, i32 addrspace(1)* %tdp, align 4
  %ti_n = add nuw i32 %ti, 1
  %tmore = icmp ult i32 %ti_n, %n
  br i1 %tmore, label %tail, label %exit, !llvm.loop !98

exit:
  ret void
}

define void @air_icb_ingest_u32(i64 addrspace(1)* noalias nocapture noundef readonly %va_buf, i32 addrspace(1)* noalias nocapture noundef writeonly %dst, i32 addrspace(1)* noalias nocapture noundef readonly %cfg, i32 noundef %gid) local_unnamed_addr #0 {
entry:
  %n = load i32, i32 addrspace(1)* %cfg, align 4
  %base = shl i32 %gid, 2
  %inb = icmp ult i32 %base, %n
  br i1 %inb, label %load_va, label %exit

load_va:
  %va_i32p = bitcast i64 addrspace(1)* %va_buf to i32 addrspace(1)*
  %va_lo = call i32 @air.load.system_coherent.volatile.i32.p1i32(i32 addrspace(1)* noundef align 4 %va_i32p) #9
  %va_hip = getelementptr inbounds i32, i32 addrspace(1)* %va_i32p, i64 1
  %va_hi = call i32 @air.load.system_coherent.volatile.i32.p1i32(i32 addrspace(1)* noundef align 4 %va_hip) #9
  %lo64 = zext i32 %va_lo to i64
  %hi64 = zext i32 %va_hi to i64
  %hi_sh = shl nuw i64 %hi64, 32
  %va = or i64 %lo64, %hi_sh
  %src = inttoptr i64 %va to i32 addrspace(1)*
  %end4 = add nuw i32 %base, 4
  %full4 = icmp ule i32 %end4, %n
  br i1 %full4, label %vec4, label %tail

vec4:
  %b64 = zext i32 %base to i64
  %s0 = getelementptr inbounds i32, i32 addrspace(1)* %src, i64 %b64
  %d0 = getelementptr inbounds i32, i32 addrspace(1)* %dst, i64 %b64
  %v0 = call i32 @air.load.system_coherent.volatile.i32.p1i32(i32 addrspace(1)* noundef align 4 %s0) #9
  store i32 %v0, i32 addrspace(1)* %d0, align 4
  %s1 = getelementptr inbounds i32, i32 addrspace(1)* %s0, i64 1
  %d1 = getelementptr inbounds i32, i32 addrspace(1)* %d0, i64 1
  %v1 = call i32 @air.load.system_coherent.volatile.i32.p1i32(i32 addrspace(1)* noundef align 4 %s1) #9
  store i32 %v1, i32 addrspace(1)* %d1, align 4
  %s2 = getelementptr inbounds i32, i32 addrspace(1)* %s0, i64 2
  %d2 = getelementptr inbounds i32, i32 addrspace(1)* %d0, i64 2
  %v2 = call i32 @air.load.system_coherent.volatile.i32.p1i32(i32 addrspace(1)* noundef align 4 %s2) #9
  store i32 %v2, i32 addrspace(1)* %d2, align 4
  %s3 = getelementptr inbounds i32, i32 addrspace(1)* %s0, i64 3
  %d3 = getelementptr inbounds i32, i32 addrspace(1)* %d0, i64 3
  %v3 = call i32 @air.load.system_coherent.volatile.i32.p1i32(i32 addrspace(1)* noundef align 4 %s3) #9
  store i32 %v3, i32 addrspace(1)* %d3, align 4
  br label %exit

tail:
  %ti = phi i32 [ %base, %load_va ], [ %ti_n, %tail ]
  %ti64 = zext i32 %ti to i64
  %tsp = getelementptr inbounds i32, i32 addrspace(1)* %src, i64 %ti64
  %tdp = getelementptr inbounds i32, i32 addrspace(1)* %dst, i64 %ti64
  %tv = call i32 @air.load.system_coherent.volatile.i32.p1i32(i32 addrspace(1)* noundef align 4 %tsp) #9
  store i32 %tv, i32 addrspace(1)* %tdp, align 4
  %ti_n = add nuw i32 %ti, 1
  %tmore = icmp ult i32 %ti_n, %n
  br i1 %tmore, label %tail, label %exit, !llvm.loop !98

exit:
  ret void
}

define void @air_icb_publish_u32(i32 addrspace(1)* noalias nocapture noundef readonly %src, i32 addrspace(1)* noalias nocapture noundef writeonly %dst, i32 addrspace(1)* noalias nocapture noundef readonly %cfg, i32 noundef %gid) local_unnamed_addr #0 {
entry:
  %n = load i32, i32 addrspace(1)* %cfg, align 4
  %base = shl i32 %gid, 2
  %inb = icmp ult i32 %base, %n
  br i1 %inb, label %chk4, label %exit

chk4:
  %end4 = add nuw i32 %base, 4
  %full4 = icmp ule i32 %end4, %n
  br i1 %full4, label %vec4, label %tail

vec4:
  %b64 = zext i32 %base to i64
  %s0 = getelementptr inbounds i32, i32 addrspace(1)* %src, i64 %b64
  %d0 = getelementptr inbounds i32, i32 addrspace(1)* %dst, i64 %b64
  %v0 = load i32, i32 addrspace(1)* %s0, align 4
  call void @air.store.system_coherent.volatile.i32.p1i32(i32 %v0, i32 addrspace(1)* noundef align 4 %d0) #9
  %s1 = getelementptr inbounds i32, i32 addrspace(1)* %s0, i64 1
  %d1 = getelementptr inbounds i32, i32 addrspace(1)* %d0, i64 1
  %v1 = load i32, i32 addrspace(1)* %s1, align 4
  call void @air.store.system_coherent.volatile.i32.p1i32(i32 %v1, i32 addrspace(1)* noundef align 4 %d1) #9
  %s2 = getelementptr inbounds i32, i32 addrspace(1)* %s0, i64 2
  %d2 = getelementptr inbounds i32, i32 addrspace(1)* %d0, i64 2
  %v2 = load i32, i32 addrspace(1)* %s2, align 4
  call void @air.store.system_coherent.volatile.i32.p1i32(i32 %v2, i32 addrspace(1)* noundef align 4 %d2) #9
  %s3 = getelementptr inbounds i32, i32 addrspace(1)* %s0, i64 3
  %d3 = getelementptr inbounds i32, i32 addrspace(1)* %d0, i64 3
  %v3 = load i32, i32 addrspace(1)* %s3, align 4
  call void @air.store.system_coherent.volatile.i32.p1i32(i32 %v3, i32 addrspace(1)* noundef align 4 %d3) #9
  br label %exit

tail:
  %ti = phi i32 [ %base, %chk4 ], [ %ti_n, %tail ]
  %ti64 = zext i32 %ti to i64
  %tsp = getelementptr inbounds i32, i32 addrspace(1)* %src, i64 %ti64
  %tdp = getelementptr inbounds i32, i32 addrspace(1)* %dst, i64 %ti64
  %tv = load i32, i32 addrspace(1)* %tsp, align 4
  call void @air.store.system_coherent.volatile.i32.p1i32(i32 %tv, i32 addrspace(1)* noundef align 4 %tdp) #9
  %ti_n = add nuw i32 %ti, 1
  %tmore = icmp ult i32 %ti_n, %n
  br i1 %tmore, label %tail, label %exit, !llvm.loop !98

exit:
  ret void
}
''')
    return compile_air_metallib(mod.build_ir(), cap)
