# SPDX-License-Identifier: Apache-2.0
"""Unified IR-driven ``TileMonoidProgram x TileOpExpr -> Apple M5 Max AIR -> .metallib`` compiler.

Recursively lowers the 4 orthogonal TileMonoidIR primitives:
  1. ``ContractNode``: polymorphic BF16/FP32 bilinear contraction with FP32 accumulation
  2. ``MapCoordNode``: symbolic ``AffineGuard`` (causal/window/bounds) & coordinate maps
  3. ``MonoidFoldNode``: parameterized associative folds across ``ALG_C0_COMM``,
     ``ALG_C1_LIFTED``, and ``ALG_C2_INTERVAL``
  4. Transfer / Epilogue: composable fused epilogues, FWHT64, ``SKIP_FWHT``, and ``rms_norm_bwd``.
"""

from __future__ import annotations

from .node_annotations import ADPhase, SplitStage

from .operation_types import IndirectDirection

from .operation_types import MonoidKind, PointwiseKind

from .operation_types import GuardKind, IndexMapKind, ScanDirection

from .codec_types import BUFFER_ABI, ScaleGranularity, Direction, StreamRole

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
import math
import re
from typing import Any

from .air_emitter import (
    AirKernelSpec,
    AirModuleBuilder,
    _effective_rad_walsh_mask,
    _emit_air_pub_epilogue_ir,
    _emit_batch_decode,
    _emit_fwht64_ssa,
    _emit_rad_sign_hoist,
    _emit_scalar_epilogue_f32,
    _f32_llvm_hex,
    _format_air_sig,
    compile_air_metallib,
    emit_scalar_expr_air_ssa,
)
from .hardware_model import AirCapability, air_capability_for_node
from .algebra import (
    ALG_C0_COMM, ALG_C1_LIFTED, ALG_C2_INTERVAL, ONLINE_LSE_COMBINE_IR, WELFORD_COMBINE_IR,
    FrameCastOp, IndexMapOp, MonoidCombineIR, PointwiseOp, RowFoldOp,
    ScalarBinary, ScalarConst, ScalarExpr, ScalarSelect, ScalarUnary, ScalarVar, ScanOp,
    classify_monoid_algebra,
)
from .codec_algebra import OzakiLayout
from .basis_gauge_types import IndirectMode, type_check_program
from .scheduled_tile_ir import StreamingSoftmaxWorkspace
from .codec_algebra import CodecExpr
from .codec_micro_ir import BufferSpec, CodecMicroProgram, emit_codec_air_ssa, emit_codec_block_air, lower_codec_expr
from .contract_ir import ATOM_STORAGE, EpilogueSpec, IndexGatherSpec, TensorAtom
from .hardware_model import NodeArch
from .tile_monoid_ir import (
    AffineGuard,
    CanonicalEpiloguePlan,
    ContractNode,
    DualViewPayloadMorphism,
    FpContract,
    IndirectTileDomain,
    LayoutMorphism,
    MapCoordNode,
    MonoidFoldNode,
    MonoidSpec,
    ParetoTilePlan,
    SplitReductionPlan,
    TileMonoidProgram,
    TileOpExpr,
    TileRegion,
    derive_row_reduce_xor_masks_from_morphism,
    resolve_canonical_epilogue,
)
from .vreg_verifier import KernelLaunchContract

_NEG_SENTINEL_F32 = _f32_llvm_hex(-1.0e30)
_NEG_EMPTY_THRESH_F32 = _f32_llvm_hex(-1.0e29)
_EPS_SAFE_F32 = _f32_llvm_hex(1.0e-30)
_NEG_INF_I32_BITS = -8388608
_F32_ZERO = "0.000000e+00"
_F32_ONE = "1.000000e+00"

_AIR_TG_LUT_BUDGET_BYTES = 1024
_AIR_CODEC_UNOFFSET_ROLES = frozenset({StreamRole.GLOBAL_SCALE, StreamRole.LUT, StreamRole.CODEBOOK, StreamRole.RANS_LUT})
_AIR_CODEC_LUT_PRELOAD_ROLES = frozenset({StreamRole.LUT, StreamRole.CODEBOOK})
_RMS_NORM_ALLOWED_OP_KINDS = frozenset({"fwht64", "ifwht64", "quant_i8"})
_ACTIVE_STRICT_IEEE: bool = False
_ACTIVE_UNIFORM_VALUES: frozenset[str] = frozenset()


def _prog_requires_strict_ieee(prog: TileMonoidProgram) -> bool:
    for node in prog.fold.body:
        if getattr(node, "fp_contract", FpContract.FMA_FUSED) == FpContract.IEEE_RN:
            return True
    return False


def _prog_interior_unmasked(prog: TileMonoidProgram) -> bool:
    dps = prog.fold.domain_partitions
    return bool(dps) and all(
        dp.region == TileRegion.INTERIOR and (not dp.needs_mask) for dp in dps
    )


# ---------------------------------------------------------------------------
# 1. Public Report Dataclass & Epilogue / Basis Plan Extraction
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TileAirLoweringReport:
    """Structured lowering & compilation report for one lowered ``TileMonoidProgram``."""

    kernel_name: str
    monoid_kind: MonoidKind
    alg_class: int
    has_contract: bool
    has_fwht64: bool
    skip_fwht: bool
    ir_lines: int
    metallib_bytes: int
    max_wg_size: int = 32
    arg_schema: tuple[tuple[str, str, str], ...] = ()
    weight_codec_bpe: float | None = None
    kv_codec_bpe: float | None = None
    tile_m: int = 0
    tile_n: int = 0
    indirect_mode: str = ""
    is_dual_view_kv: bool = False
    num_strata: int = 1
    launch_contract: KernelLaunchContract | None = None
    split_stage: int = 0
    row_reduce_xor_masks: tuple[int, ...] = ()
    sram_swizzle_bits: int = 0
    air_ir: str = ""

    def __post_init__(self) -> None:
        if self.launch_contract is None:
            wg = max(1, int(self.max_wg_size))
            object.__setattr__(
                self, "launch_contract",
                KernelLaunchContract(kernel_name=self.kernel_name, required_block_dim=(wg, 1, 1), min_smem_bytes=0, min_ptr_align_bytes=16),
            )


def _sanitize_ident(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", name.strip()) or "tile_kernel"
    return ("k_" + cleaned) if cleaned[0].isdigit() else cleaned


def _atom_llvm_ty(atom: TensorAtom) -> tuple[str, str, int]:
    """Return ``(llvm_ty, air_dyn_ty, align_bytes)`` for a ``TensorAtom``."""
    abi = BUFFER_ABI[ATOM_STORAGE[atom].buffer]
    return abi.llvm, abi.air, abi.width


def _air_codec_buf_info(spec: BufferSpec) -> tuple[str, str, int, str | None]:
    return BUFFER_ABI[spec.dtype].air_binding


def _codec_air_dyn_args(micro: CodecMicroProgram, arg_prefix: str) -> list[tuple[str, str, str]]:
    return [("buf_r", _air_codec_buf_info(s)[0], f"{arg_prefix}{s.name}") for s in micro.inputs]


def _out_atom(prog: TileMonoidProgram, default: TensorAtom = TensorAtom.BF16) -> TensorAtom:
    return prog.epilogue.out_type.primary_atom if prog.epilogue.out_type is not None else default


def _save_lse_flag(prog: TileMonoidProgram) -> bool:
    return bool(dict(prog.epilogue.params).get("save_lse", dict(prog.metadata).get("save_lse", False)))


def _find_nodes(fold: MonoidFoldNode) -> tuple[list[ContractNode], list[MapCoordNode]]:
    return [n for n in fold.body if isinstance(n, ContractNode)], [n for n in fold.body if isinstance(n, MapCoordNode)]


def _log2_pow2(val: int) -> int:
    if val <= 0 or (val & (val - 1)) != 0:
        raise ValueError(f"Expected positive power of 2, got {val}")
    return val.bit_length() - 1


# ---------------------------------------------------------------------------
# 2. Composable AIR SSA Function & Structured Control-Flow Builder
# ---------------------------------------------------------------------------


class _AirFuncEmitter:
    """Composable AIR SSA IR builder with automatic naming, structured loops/ifs, and SG8x8 ops."""

    def __init__(
        self,
        kernel_name: str,
        *,
        strict_ieee: bool | None = None,
        uniform_values: Sequence[str] | frozenset[str] | None = None,
    ) -> None:
        self.kernel_name = kernel_name
        self.workgroup_barrier = False
        self._id = 0
        self.globals: list[str] = []
        self.lines: list[str] = []
        self.cur_block: str = "entry"
        self.strict_ieee: bool = _ACTIVE_STRICT_IEEE if strict_ieee is None else bool(strict_ieee)
        self.uniform_values: frozenset[str] = _ACTIVE_UNIFORM_VALUES if uniform_values is None else frozenset(uniform_values)

    def ssa(self, pfx: str = "v") -> str:
        self._id += 1
        return f"%{pfx}_{self._id}"

    def lbl(self, pfx: str = "bb") -> str:
        self._id += 1
        return f"{pfx}_{self._id}"

    def emit(self, line: str) -> None:
        self.lines.append(line)

    def emit_block(self, raw_ir: str) -> None:
        self.lines.extend(ln for ln in raw_ir.splitlines() if ln.strip())

    def label(self, name: str) -> None:
        self.lines.append(f"{name}:")
        self.cur_block = name

    def br(self, target: str) -> None:
        self.emit(f"  br label %{target}")

    def cbr(self, cond: str, t_lbl: str, f_lbl: str) -> None:
        self.emit(f"  br i1 {cond}, label %{t_lbl}, label %{f_lbl}")

    def barrier(self) -> None:
        self.workgroup_barrier = True
        self.emit("  call void @air.wg.barrier(i32 2, i32 1) #15")

    def op(self, pfx: str, expr: str) -> str:
        v = self.ssa(pfx)
        self.emit(f"  {v} = {expr}")
        return v

    # Integer / 64-bit / FP32 / AIR intrinsics
    def i32_add(self, a: str | int, b: str | int, pfx: str = "ia", flags: str = "nuw ") -> str: return self.op(pfx, f"add {flags}i32 {a}, {b}")
    def i32_sub(self, a: str | int, b: str | int, pfx: str = "is", flags: str = "nuw ") -> str: return self.op(pfx, f"sub {flags}i32 {a}, {b}")
    def i32_mul(self, a: str | int, b: str | int, pfx: str = "im", flags: str = "nuw ") -> str: return self.op(pfx, f"mul {flags}i32 {a}, {b}")
    def i32_shl(self, a: str, sh: int | str, pfx: str = "sh", flags: str = "nuw ") -> str: return self.op(pfx, f"shl {flags}i32 {a}, {sh}")
    def i32_lshr(self, a: str, sh: int | str, pfx: str = "sr", *, exact: bool = False) -> str: return self.op(pfx, f"lshr {'exact ' if exact else ''}i32 {a}, {sh}")
    def i32_and(self, a: str, b: str | int, pfx: str = "an") -> str: return self.op(pfx, f"and i32 {a}, {b}")
    def i32_or(self, a: str, b: str | int, pfx: str = "or") -> str: return self.op(pfx, f"or i32 {a}, {b}")
    def i32_cmp(self, pred: str, a: str, b: str | int, pfx: str = "ic") -> str: return self.op(pfx, f"icmp {pred} i32 {a}, {b}")
    def i32_sel(self, cond: str, t_val: str | int, f_val: str | int, pfx: str = "isl") -> str: return self.op(pfx, f"select i1 {cond}, i32 {t_val}, i32 {f_val}")
    def zext32(self, v: str, pfx: str = "z64") -> str: return self.op(pfx, f"zext i32 {v} to i64")
    def i64_add(self, a: str, b: str | int, pfx: str = "a64") -> str: return self.op(pfx, f"add nuw i64 {a}, {b}")
    def i64_mul(self, a: str, b: str | int, pfx: str = "m64") -> str: return self.op(pfx, f"mul nuw i64 {a}, {b}")
    def f32_add(self, a: str, b: str, pfx: str = "fa", fast: bool = True) -> str: return self.op(pfx, f"fadd {'fast ' if (fast and not self.strict_ieee) else ''}float {a}, {b}")
    def f32_sub(self, a: str, b: str, pfx: str = "fs", fast: bool = True) -> str: return self.op(pfx, f"fsub {'fast ' if (fast and not self.strict_ieee) else ''}float {a}, {b}")
    def f32_mul(self, a: str, b: str, pfx: str = "fm", fast: bool = True) -> str: return self.op(pfx, f"fmul {'fast ' if (fast and not self.strict_ieee) else ''}float {a}, {b}")
    def f32_div(self, a: str, b: str, pfx: str = "fd") -> str: return self.op(pfx, f"fdiv {'' if self.strict_ieee else 'fast '}float {a}, {b}")
    def f32_neg(self, a: str, pfx: str = "fn") -> str: return self.op(pfx, f"fneg {'' if self.strict_ieee else 'fast '}float {a}")
    def f32_cmp(self, pred: str, a: str, b: str, pfx: str = "fc") -> str: return self.op(pfx, f"fcmp {pred} float {a}, {b}")
    def f32_sel(self, cond: str, t_val: str, f_val: str, pfx: str = "fsl") -> str: return self.op(pfx, f"select i1 {cond}, float {t_val}, float {f_val}")
    def f32_fma(self, acc: str, a: str, b: str, pfx: str = "fma") -> str:
        if self.strict_ieee:
            return self.f32_add(acc, self.f32_mul(a, b, f"{pfx}_p", fast=False), f"{pfx}_s", fast=False)
        return self.op(pfx, f"call contract float @air.fma.f32(float {a}, float {b}, float {acc}) #11")
    def air_f32(self, fn: str, arg: str, *, attr: str = "#11", pfx: str = "af") -> str:
        fmf = "" if self.strict_ieee else "fast "
        return self.op(pfx, f"call {fmf}float @air.{fn}.f32(float {arg}) {attr}")

    def air_fmax(self, a: str, b: str, pfx: str = "fmx") -> str:
        fmf = "" if self.strict_ieee else "fast "
        return self.op(pfx, f"call {fmf}float @air.fast_fmax.f32(float {a}, float {b}) #11")

    def air_fclamp(self, val: str, lo: str, hi: str, pfx: str = "cl") -> str:
        fmf = "" if self.strict_ieee else "fast "
        return self.op(pfx, f"call {fmf}float @air.fast_clamp.f32(float {val}, float {lo}, float {hi}) #11")

    def air_shfl_xor(self, val: str, mask: int, pfx: str = "sx") -> str:
        fmf = "" if self.strict_ieee else "fast "
        return self.op(pfx, f"call {fmf}float @air.simd_shuffle_xor.f32(float {val}, i16 {mask}) #15")

    def scalar_expr(self, expr: ScalarExpr, env: Mapping[str, str], pfx: str = "se") -> str:
        ir_s, out_v = emit_scalar_expr_air_ssa(expr, env, pfx=self.ssa(pfx)[1:], strict_ieee=self.strict_ieee)
        if ir_s:
            self.emit_block(ir_s)
        return out_v

    def i1_and(self, a: str, b: str, pfx: str = "ba") -> str:
        return b if a == "true" else (a if b == "true" else self.op(pfx, f"and i1 {a}, {b}"))

    def i64_offset(self, base64: str, idx_i32: str, stride: int = 1, pfx: str = "io") -> str:
        v64 = self.zext32(idx_i32, f"{pfx}_z")
        off = v64 if stride == 1 else self.i64_mul(v64, int(stride), f"{pfx}_m")
        return off if base64 == "0" else self.i64_add(base64, off, f"{pfx}_a")

    def i64_add_const(self, base64: str, offset: int, pfx: str = "oc") -> str:
        return base64 if offset == 0 else (str(int(offset)) if base64 == "0" else self.i64_add(base64, int(offset), pfx))

    # Memory helpers (global, alloca, TG)
    def add_tg_array(self, suffix: str, count: int, ty: str = "float") -> str:
        sym = f"@tg_{self.kernel_name}_{suffix}"
        self.globals.append(f"{sym} = internal unnamed_addr addrspace(3) global [{count} x {ty}] undef, align 16")
        return sym

    def tg_gep(self, sym: str, count: int, ty: str, idx64: str | int, pfx: str = "tgp") -> str:
        return self.op(pfx, f"getelementptr inbounds [{count} x {ty}], [{count} x {ty}] addrspace(3)* {sym}, i64 0, i64 {idx64}")

    def tg_load_f32(self, sym: str, count: int, idx64: str | int, pfx: str = "tgl") -> str:
        return self.op(pfx, f"load float, float addrspace(3)* {self.tg_gep(sym, count, 'float', idx64, f'{pfx}_p')}, align 4")

    def tg_store_f32(self, sym: str, count: int, idx64: str | int, val: str, pfx: str = "tgs") -> None:
        self.emit(f"  store float {val}, float addrspace(3)* {self.tg_gep(sym, count, 'float', idx64, f'{pfx}_p')}, align 4")

    def alloca_f32(self, init: str = _F32_ZERO, pfx: str = "slot") -> str:
        al = self.op(pfx, "alloca float, align 4")
        self.emit(f"  store float {init}, float* {al}, align 4")
        return al

    def alloc_f32_slots(self, count: int, pfx: str = "o_reg") -> list[str]:
        return [self.alloca_f32(_F32_ZERO, f"{pfx}_{i}") for i in range(count)]

    def load_slot(self, slot: str, pfx: str = "sl") -> str: return self.op(pfx, f"load float, float* {slot}, align 4")
    def store_slot(self, slot: str, val: str) -> None: self.emit(f"  store float {val}, float* {slot}, align 4")

    def load_g_i32(self, buf: str, idx64: str, pfx: str = "li", *, invariant: bool = False) -> str:
        inv = ", !invariant.load !10" if invariant else ""
        return self.op(pfx, f"load i32, i32 addrspace(1)* {self.op(f'{pfx}_p', f'getelementptr inbounds i32, i32 addrspace(1)* {buf}, i64 {idx64}')}, align 4{inv}")

    def load_uniform_g_i32(self, buf: str, idx64: str, sym_name: str, pfx: str = "uli") -> str:
        if sym_name and sym_name in self.uniform_values:
            raw_l0 = self.emit_if_val(
                self.i32_cmp("eq", "%lane", 0, f"{pfx}_l0"),
                lambda: self.load_g_i32(buf, idx64, f"{pfx}_ld", invariant=True),
                default_val="0",
                ty="i32",
                pfx=f"{pfx}_u",
            )
            return self.op(f"{pfx}_bc", f"call i32 @air.simd_shuffle.i32(i32 {raw_l0}, i16 0) #15")
        return self.load_g_i32(buf, idx64, pfx)

    def load_g_u8(self, buf: str, idx64: str, pfx: str = "lb") -> str:
        return self.op(pfx, f"load i8, i8 addrspace(1)* {self.op(f'{pfx}_p', f'getelementptr inbounds i8, i8 addrspace(1)* {buf}, i64 {idx64}')}, align 1")

    def load_elem_f32(self, buf: str, idx64: str, atom: TensorAtom, pfx: str = "ld") -> str:
        lty, _, al = _atom_llvm_ty(atom)
        raw = self.op(f"{pfx}_r", f"load {lty}, {lty} addrspace(1)* {self.op(f'{pfx}_p', f'getelementptr inbounds {lty}, {lty} addrspace(1)* {buf}, i64 {idx64}')}, align {al}")
        if atom == TensorAtom.FP32:
            return raw
        if atom == TensorAtom.FP8_E4M3:
            return _emit_e4m3_decode_f32(self, self.op(f"{pfx}_z", f"zext i8 {raw} to i32"), f"{pfx}_e4")
        return self.op(f"{pfx}_f", f"{'sitofp i8' if lty == 'i8' else 'fpext ' + lty} {raw} to float")

    def store_elem_f32(self, buf: str, idx64: str, val_f32: str, atom: TensorAtom, pfx: str = "st") -> None:
        lty, _, al = _atom_llvm_ty(atom)
        ptr = self.op(f"{pfx}_p", f"getelementptr inbounds {lty}, {lty} addrspace(1)* {buf}, i64 {idx64}")
        if atom == TensorAtom.FP32:
            self.emit(f"  store float {val_f32}, float addrspace(1)* {ptr}, align 4")
        elif atom == TensorAtom.FP8_E4M3:
            b = self.op(f"{pfx}_b", f"bitcast float {self.air_fclamp(val_f32, _f32_llvm_hex(-448.0), _f32_llvm_hex(448.0), f'{pfx}_cl')} to i32")
            sgn, er, mn = self.i32_and(self.i32_lshr(b, 24, f"{pfx}_sr"), 128, f"{pfx}_sg"), self.i32_and(self.i32_lshr(b, 23, f"{pfx}_er0"), 255, f"{pfx}_er"), self.i32_and(self.i32_lshr(b, 20, f"{pfx}_mn0"), 7, f"{pfx}_mn")
            ea = self.i32_sub(er, 120, f"{pfx}_ea", flags="")
            ec = self.i32_sel(self.i32_cmp("ugt", ea, 15, f"{pfx}_ug"), 15, ea, f"{pfx}_ec")
            nb = self.i32_sel(self.i32_cmp("ult", er, 121, f"{pfx}_ul"), 0, self.i32_or(self.i32_shl(ec, 3, f"{pfx}_es", flags=""), mn, f"{pfx}_nb"), f"{pfx}_bd")
            o8 = self.i32_or(sgn, nb, f"{pfx}_o")
            self.emit(f"  store i8 {self.op(f'{pfx}_t', f'trunc i32 {o8} to i8')}, i8 addrspace(1)* {ptr}, align 1")
        elif lty == "i8":
            rn = self.air_f32("fast_rint", self.air_fclamp(val_f32, "-1.270000e+02", "1.270000e+02", f"{pfx}_cl"), pfx=f"{pfx}_rn")
            self.emit(f"  store i8 {self.op(f'{pfx}_q', f'call i8 @air.convert.s.i8.f.f32(float {rn}) #11')}, i8 addrspace(1)* {ptr}, align 1")
        else:
            bf = self.op(f"{pfx}_bf", f"fptrunc float {val_f32} to {lty}")
            self.emit(f"  store {lty} {bf}, {lty} addrspace(1)* {ptr}, align {al}")

    def linear_offset_i64(self, terms: Sequence[tuple[str, int]], pfx: str = "off") -> str:
        acc: str | None = None
        for idx_i, (var, stride) in enumerate(terms):
            if stride == 0 or var == "0":
                continue
            v64 = var if var.endswith("_i64_val") else self.zext32(var, f"{pfx}_z{idx_i}")
            term = v64 if stride == 1 else self.i64_mul(v64, int(stride), f"{pfx}_m{idx_i}")
            acc = term if acc is None else self.i64_add(acc, term, f"{pfx}_a{idx_i}")
        return acc if acc is not None else "0"

    def extract_group_and_guard(self, dim: int, specs: Sequence[tuple[str, int | None]], *, do_pfx: str = "do_work") -> str:
        cond = "true"
        for lane_i, (name, limit) in enumerate(specs):
            self.emit(f"  %{name} = extractelement <{dim} x i32> %group, i64 {lane_i}")
            if limit is not None:
                cond = self.i1_and(cond, self.i32_cmp("ult", f"%{name}", int(limit), f"{name}_ok"), "g_ok")
        do_lbl, ret_blk = self.lbl(do_pfx), self.lbl("ret")
        self.br(do_lbl) if cond == "true" else self.cbr(cond, do_lbl, ret_blk)
        self.label(do_lbl)
        return ret_blk

    def emit_if(self, cond: str, then_fn: Callable[[], None], else_fn: Callable[[], None] | None = None, *, pfx: str = "if", done_lbl: str | None = None) -> None:
        if cond == "true":
            then_fn()
            if done_lbl is not None:
                self.br(done_lbl)
            return
        t_b, dn_b = self.lbl(f"{pfx}_t"), done_lbl or self.lbl(f"{pfx}_dn")
        if else_fn is None:
            self.cbr(cond, t_b, dn_b); self.label(t_b); then_fn(); self.br(dn_b)
        else:
            f_b = self.lbl(f"{pfx}_f")
            self.cbr(cond, t_b, f_b); self.label(t_b); then_fn(); self.br(dn_b); self.label(f_b); else_fn(); self.br(dn_b)
        if done_lbl is None:
            self.label(dn_b)

    def emit_if_vals(self, cond: str, then_fn: Callable[[], Sequence[str]], defaults: Sequence[tuple[str, str]], *, pfx: str = "ifv") -> tuple[str, ...]:
        if cond == "true":
            return tuple(then_fn())
        do_b, mg_b, skip_pred = self.lbl(f"{pfx}_do"), self.lbl(f"{pfx}_mg"), self.cur_block
        self.cbr(cond, do_b, mg_b); self.label(do_b)
        vals = tuple(then_fn())
        then_pred = self.cur_block
        self.br(mg_b); self.label(mg_b)
        return tuple(self.op(f"{pfx}_p{i}", f"phi {ty} [ {dv}, %{skip_pred} ], [ {v}, %{then_pred} ]") for i, ((ty, dv), v) in enumerate(zip(defaults, vals)))

    def emit_if_val(self, cond: str, then_fn: Callable[[], str], default_val: str = _F32_ZERO, ty: str = "float", *, pfx: str = "ifv") -> str:
        return self.emit_if_vals(cond, lambda: (then_fn(),), ((ty, default_val),), pfx=pfx)[0]

    def emit_for_loop(
        self, start: str | int, end: str | int, step: int,
        body_fn: Callable[[str, tuple[str, ...]], Sequence[str] | None],
        *, carried: Sequence[tuple[str, str, str]] = (), pfx: str = "lp", done_lbl: str | None = None,
    ) -> tuple[str, ...]:
        hdr, body, done, pred = self.lbl(f"{pfx}_hdr"), self.lbl(f"{pfx}_body"), done_lbl or self.lbl(f"{pfx}_done"), self.cur_block
        self.br(hdr); self.label(hdr)
        i_phi, i_nxt, i_lidx = self.ssa(f"{pfx}_i"), self.ssa(f"{pfx}_in"), len(self.lines)
        self.emit("")
        c_phis, c_lidxs = [], []
        for cpfx, _, _ in carried:
            c_phis.append(self.ssa(f"{pfx}_{cpfx}")); c_lidxs.append(len(self.lines)); self.emit("")
        self.cbr(self.i32_cmp("ult", i_phi, end, f"{pfx}_ok"), body, done)
        self.label(body)
        nxt_vals = body_fn(i_phi, tuple(c_phis))
        if carried:
            assert nxt_vals is not None and len(nxt_vals) == len(carried)
        self.emit(f"  {i_nxt} = add nuw i32 {i_phi}, {int(step)}")
        latch_blk = self.cur_block
        self.emit(f"  br label %{hdr}, !llvm.loop !98")
        self.lines[i_lidx] = f"  {i_phi} = phi i32 [ {start}, %{pred} ], [ {i_nxt}, %{latch_blk} ]"
        for idx_k, ((_, cty, cinit), cp, lidx) in enumerate(zip(carried, c_phis, c_lidxs)):
            assert nxt_vals is not None
            self.lines[lidx] = f"  {cp} = phi {cty} [ {cinit}, %{pred} ], [ {nxt_vals[idx_k]}, %{latch_blk} ]"
        if done_lbl is None:
            self.label(done)
        return tuple(c_phis)

    def finalize_function(self, dyn_args: Sequence[tuple[str, str, str]], *, fn_attr: str = "#0") -> str:
        g_hdr = ("\n".join(self.globals) + "\n") if self.globals else ""
        return f"\n{g_hdr}define void @{self.kernel_name}({_format_air_sig(dyn_args)}) local_unnamed_addr {fn_attr} {{\nentry:\n" + "\n".join(self.lines) + "\n}\n"

    def finish_kernel(self, dyn_args: tuple[tuple[str, str, str], ...], ret_blk: str, *, max_wg: int = 32, fn_attr: str = "#0") -> tuple[AirKernelSpec, str]:
        self.label(ret_blk); self.emit("  ret void")
        return AirKernelSpec(self.kernel_name, "air_dyn", max_wg, dyn_args, strict_ieee=self.strict_ieee, workgroup_barrier=self.workgroup_barrier), self.finalize_function(dyn_args, fn_attr=fn_attr)


# ---------------------------------------------------------------------------
# 3. Shared Primitive, Codec, Epilogue, FWHT64, & Monoid SSA Block Builders
# ---------------------------------------------------------------------------


def _preload_codec_lut_to_tg(
    em: _AirFuncEmitter, micro: CodecMicroProgram, arg_prefix: str, *, max_bytes: int = _AIR_TG_LUT_BUDGET_BYTES, pfx: str = "lutpl",
) -> dict[str, tuple[str, str, int]]:
    tg_lut_ptrs: dict[str, tuple[str, str, int]] = {}
    used_bytes, budget = 0, max(0, int(max_bytes))
    for spec in micro.inputs:
        if spec.is_scalar or spec.role not in _AIR_CODEC_LUT_PRELOAD_ROLES or spec.block_bytes <= 0:
            continue
        raw_bytes = int(spec.block_bytes)
        if used_bytes + raw_bytes > budget:
            continue
        _, llvm_ty, elem_bytes, cast_ty = _air_codec_buf_info(spec)
        n_elems = max(1, raw_bytes // elem_bytes)
        tg_sym = em.add_tg_array(f"lut_{_sanitize_ident(arg_prefix + spec.name)}", n_elems, llvm_ty)
        g_buf, spfx = f"%{arg_prefix}{spec.name}", f"{pfx}_{_sanitize_ident(spec.name)}"

        def _copy_one(idx_i32: str, *, _lty: str = llvm_ty, _eb: int = elem_bytes, _gb: str = g_buf, _ts: str = tg_sym, _ne: int = n_elems, _sp: str = spfx) -> None:
            idx64 = em.zext32(idx_i32, f"{_sp}_i64")
            gp = em.op(f"{_sp}_gp", f"getelementptr inbounds {_lty}, {_lty} addrspace(1)* {_gb}, i64 {idx64}")
            val = em.op(f"{_sp}_lv", f"load {_lty}, {_lty} addrspace(1)* {gp}, align {_eb}")
            em.emit(f"  store {_lty} {val}, {_lty} addrspace(3)* {em.tg_gep(_ts, _ne, _lty, idx64, f'{_sp}_tp')}, align {_eb}")

        if n_elems <= 32:
            em.emit_if(em.i32_cmp("ult", "%lane", n_elems, f"{spfx}_ok"), lambda: _copy_one("%lane"), pfx=spfx)
        else:
            em.emit_for_loop("%lane", n_elems, 32, lambda i, _: _copy_one(i), pfx=spfx)
        tg_base = em.tg_gep(tg_sym, n_elems, llvm_ty, 0, f"{spfx}_base")
        if cast_ty is not None:
            tg_base = em.op(f"{spfx}_bc", f"bitcast {llvm_ty} addrspace(3)* {tg_base} to {cast_ty} addrspace(3)*")
        tg_lut_ptrs[spec.name] = (tg_base, cast_ty or llvm_ty, elem_bytes)
        used_bytes += raw_bytes
    if tg_lut_ptrs:
        em.barrier()
    return tg_lut_ptrs


def _splice_codec_air_decode_block(
    em: _AirFuncEmitter, micro: CodecMicroProgram, arg_prefix: str, blk_idx64: str, k_blk64: str, pfx: str,
    *, tg_lut_ptrs: dict[str, tuple[str, str, int]] | None = None,
) -> tuple[str, str]:
    tg_map, ptr_map, ptr_types = tg_lut_ptrs or {}, {}, {}
    for spec in micro.inputs:
        if spec.name in tg_map:
            continue
        arg_var = f"%{arg_prefix}{spec.name}"
        if spec.is_scalar:
            ptr_map[spec.name] = em.op(f"{pfx}_sc_{spec.name}", f"load i32, i32 addrspace(1)* {arg_var}, align 4")
            continue
        _, llvm_ty, elem_bytes, cast_ty = _air_codec_buf_info(spec)
        elems_per_blk = max(1, spec.block_bytes // elem_bytes)
        if spec.role in _AIR_CODEC_UNOFFSET_ROLES:
            blk_ptr = arg_var
        else:
            idx64 = k_blk64 if spec.role == StreamRole.DIAG else blk_idx64
            if idx64 == "0":
                blk_ptr = arg_var
            else:
                off64 = idx64 if elems_per_blk == 1 else em.i64_mul(idx64, elems_per_blk, f"{pfx}_off_{spec.name}")
                blk_ptr = em.op(f"{pfx}_bp_{spec.name}", f"getelementptr inbounds {llvm_ty}, {llvm_ty} addrspace(1)* {arg_var}, i64 {off64}")
        if cast_ty is not None:
            blk_ptr = em.op(f"{pfx}_bc_{spec.name}", f"bitcast {llvm_ty} addrspace(1)* {blk_ptr} to {cast_ty} addrspace(1)*")
        ptr_map[spec.name] = blk_ptr
        ptr_types[spec.name] = cast_ty or llvm_ty

    em.emit_block(emit_codec_air_ssa(
        micro, prefix=pfx,
        tg_lut_bufs={k: v[0] for k, v in tg_map.items()},
        buf_map=ptr_map,
        buf_types=ptr_types,
    ))
    return f"%{pfx}_out_a", f"%{pfx}_out_b"


def _emit_udiv_urem_const(em: _AirFuncEmitter, val_var: str, denom: int, pfx: str) -> tuple[str, str]:
    d = int(denom)
    if d <= 1:
        return val_var, "0"
    if (d & (d - 1)) == 0:
        return em.i32_lshr(val_var, _log2_pow2(d), f"{pfx}_q"), em.i32_and(val_var, d - 1, f"{pfx}_r")
    return em.op(f"{pfx}_q", f"udiv i32 {val_var}, {d}"), em.op(f"{pfx}_r", f"urem i32 {val_var}, {d}")


def _emit_split_chunk_bounds(em: _AirFuncEmitter, s_idx: str, chunk: int, limit: int, pfx: str) -> tuple[str, str]:
    start = em.i32_mul(s_idx, chunk, f"{pfx}_s")
    eraw = em.i32_add(start, chunk, f"{pfx}_er")
    end = em.i32_sel(em.i32_cmp("ult", eraw, limit, f"{pfx}_lt"), eraw, limit, f"{pfx}_e")
    return start, end


def _emit_affine_guard_i1(
    em: _AirFuncEmitter, guard: AffineGuard, q_var: str, k_var: str, pfx: str = "grd",
    *, interior_unmasked: bool = False, k_bound_known: int | None = None,
) -> str:
    if guard.kind == GuardKind.ALWAYS_TRUE:
        return "true"
    if guard.kind == GuardKind.BOUNDS:
        if k_bound_known is not None and int(k_bound_known) <= int(guard.k_limit):
            return "true"
        return em.i32_cmp("slt", k_var, int(guard.k_limit), f"{pfx}_bnd")
    if guard.kind == GuardKind.CAUSAL:
        return em.i32_cmp("slt", k_var, em.i32_add(q_var, int(guard.diag), f"{pfx}_clim", flags="nsw "), f"{pfx}_csl")
    if guard.kind == GuardKind.WINDOW:
        w = int(guard.window_size)
        return em.i1_and(
            em.i32_cmp("sge", k_var, em.i32_sub(q_var, w, f"{pfx}_wlo", flags="nsw "), f"{pfx}_oklo"),
            em.i32_cmp("sle", k_var, em.i32_add(q_var, w, f"{pfx}_whi", flags="nsw "), f"{pfx}_okhi"),
            f"{pfx}_win",
        )
    if guard.kind == GuardKind.AND:
        cur = "true"
        for idx, ch in enumerate(guard.children):
            cur = em.i1_and(cur, _emit_affine_guard_i1(em, ch, q_var, k_var, f"{pfx}_a{idx}", interior_unmasked=interior_unmasked, k_bound_known=k_bound_known), f"{pfx}_and{idx}")
        return cur
    return "true"


def _emit_map_coord_value_f32(em: _AirFuncEmitter, node: MapCoordNode, val_var: str, pfx: str = "mc") -> str:
    pd = dict(node.params)
    ir_txt, out_var = _emit_scalar_epilogue_f32(val_var, EpilogueSpec(scale=float(pd.get("scale", 1.0)), softcap=float(pd.get("softcap", 0.0)), act=str(pd.get("act", "") or "")), pfx=em.ssa(pfx)[1:])
    em.emit_block(ir_txt)
    return out_var


def _emit_contract_dot_f32(
    em: _AirFuncEmitter, lhs_buf: str, lhs_base64: str, lhs_stride_k: int, lhs_atom: TensorAtom,
    rhs_buf: str, rhs_base64: str, rhs_stride_k: int, rhs_atom: TensorAtom, k_extent: int | str,
    *, k_start: int | str = 0, cooperative_simd: bool = False, lane_var: str = "%lane", pfx: str = "dot",
) -> str:
    init_k: str | int = lane_var if cooperative_simd else k_start
    def _step(k_phi: str, carried: tuple[str, ...]) -> tuple[str]:
        av = em.load_elem_f32(lhs_buf, em.i64_offset(lhs_base64, k_phi, lhs_stride_k, f"{pfx}_a"), lhs_atom, f"{pfx}_al")
        bv = em.load_elem_f32(rhs_buf, em.i64_offset(rhs_base64, k_phi, rhs_stride_k, f"{pfx}_b"), rhs_atom, f"{pfx}_bl")
        return (em.f32_fma(carried[0], av, bv, f"{pfx}_f"),)
    if cooperative_simd and isinstance(k_extent, int) and k_extent % 32 == 0:
        acc = _F32_ZERO
        for offset in range(0, k_extent, 32):
            acc, = _step(em.i32_add(lane_var, offset), (acc,))
        return em.air_f32("simd_sum", acc, attr="#15", pfx=f"{pfx}_sum")
    (acc,) = em.emit_for_loop(init_k, k_extent, 32 if cooperative_simd else 1, _step, carried=(("acc", "float", _F32_ZERO),), pfx=pfx)
    return em.air_f32("simd_sum", acc, attr="#15", pfx=f"{pfx}_sum") if cooperative_simd else acc


def _emit_codec_qk_dot(
    em: _AirFuncEmitter, q_base64: str, q_atom: TensorAtom, kv_micro: CodecMicroProgram,
    k_blk_base64: str, dk_blocks: int, lane2: str, lane2_1: str, pfx: str = "cqk",
    *, tg_lut_ptrs: dict[str, tuple[str, str, int]] | None = None,
) -> str:
    dot_acc = _F32_ZERO
    for kb in range(dk_blocks):
        k_a, k_b = _splice_codec_air_decode_block(em, kv_micro, "K_", em.i64_add_const(k_blk_base64, kb, f"{pfx}_kb_{kb}"), str(kb), em.ssa(f"{pfx}_kd{kb}")[1:], tg_lut_ptrs=tg_lut_ptrs)
        d0 = lane2 if kb == 0 else em.i32_add(lane2, kb * 64, f"{pfx}_d0_{kb}")
        d1 = lane2_1 if kb == 0 else em.i32_add(lane2_1, kb * 64, f"{pfx}_d1_{kb}")
        q_a = em.load_elem_f32("%Q", em.i64_offset(q_base64, d0, 1, f"{pfx}_q0_{kb}"), q_atom, f"{pfx}_qa{kb}")
        q_b = em.load_elem_f32("%Q", em.i64_offset(q_base64, d1, 1, f"{pfx}_q1_{kb}"), q_atom, f"{pfx}_qb{kb}")
        dot_acc = em.f32_fma(em.f32_fma(dot_acc, q_a, k_a, f"{pfx}_ma{kb}"), q_b, k_b, f"{pfx}_mb{kb}")
    return em.air_f32("simd_sum", dot_acc, attr="#15", pfx=f"{pfx}_sum")


def _emit_slot_rescale_fma(em: _AirFuncEmitter, slot: str, alpha: str, weight: str, val: str, pfx: str = "sr") -> None:
    em.store_slot(slot, em.f32_fma(em.f32_mul(em.load_slot(slot, f"{pfx}_o"), alpha, f"{pfx}_sc"), weight, val, f"{pfx}_u"))


def _emit_pv_strided_accum(
    em: _AirFuncEmitter, v_buf: str, v_row: str, v_atom: TensorAtom, d_v: int,
    o_slots: Sequence[str], alpha: str, weight: str, pfx: str = "pv",
) -> None:
    """Shared 32-lane strided PV online-softmax rescale+FMA across streaming, paged_kv, and split-KV stage2."""
    for di, slot in enumerate(o_slots):
        d_var = "%lane" if di == 0 else em.i32_add("%lane", di * 32, f"{pfx}_d{di}")
        def _upd(s: str = slot, dv: str = d_var, i: int = di) -> None:
            vv = em.load_elem_f32(v_buf, em.i64_offset(v_row, dv, 1, f"{pfx}_vi{i}"), v_atom, f"{pfx}_v{i}")
            _emit_slot_rescale_fma(em, s, alpha, weight, vv, f"{pfx}_u{i}")
        em.emit_if(em.i32_cmp("ult", d_var, d_v, f"{pfx}_ok{di}"), _upd, pfx=f"{pfx}_{di}")


def _emit_codec_pv_accum(
    em: _AirFuncEmitter, kv_micro: CodecMicroProgram, v_blk_base64: str, dv_blocks: int,
    o_slots_a: Sequence[str], o_slots_b: Sequence[str], alpha: str, p_val: str, pfx: str = "cpv",
    *, tg_lut_ptrs: dict[str, tuple[str, str, int]] | None = None,
) -> None:
    for vb in range(dv_blocks):
        v_a, v_b = _splice_codec_air_decode_block(em, kv_micro, "V_", em.i64_add_const(v_blk_base64, vb, f"{pfx}_vb_{vb}"), str(vb), em.ssa(f"{pfx}_vd{vb}")[1:], tg_lut_ptrs=tg_lut_ptrs)
        _emit_slot_rescale_fma(em, o_slots_a[vb], alpha, p_val, v_a, f"{pfx}_a{vb}")
        _emit_slot_rescale_fma(em, o_slots_b[vb], alpha, p_val, v_b, f"{pfx}_b{vb}")


def _emit_fused_epilogue_f32(
    em: _AirFuncEmitter, val_var: str, plan: CanonicalEpiloguePlan, *,
    bias_buf: str | None = None, bias_idx64: str | None = None, bias_atom: TensorAtom = TensorAtom.FP32,
    res_buf: str | None = None, res_idx64: str | None = None, res_atom: TensorAtom = TensorAtom.BF16, pfx: str = "ep",
) -> str:
    cur = em.f32_mul(val_var, _f32_llvm_hex(plan.scale), f"{pfx}_sc") if plan.scale != 1.0 else val_var
    if plan.has_bias and bias_buf is not None and bias_idx64 is not None:
        cur = em.f32_add(cur, em.load_elem_f32(bias_buf, bias_idx64, bias_atom, f"{pfx}_b"), f"{pfx}_ba")
    if plan.has_residual and res_buf is not None and res_idx64 is not None:
        rv = em.load_elem_f32(res_buf, res_idx64, res_atom, f"{pfx}_r")
        if plan.beta != 1.0:
            rv = em.f32_mul(rv, _f32_llvm_hex(plan.beta), f"{pfx}_rb")
        cur = em.f32_add(cur, rv, f"{pfx}_ra")
    if plan.scalar_expr is not None:
        ir_txt, cur = _emit_scalar_epilogue_f32(cur, EpilogueSpec(expr=plan.scalar_expr), pfx=em.ssa(pfx)[1:])
        em.emit_block(ir_txt)
    elif plan.softcap != 0.0 or plan.act:
        ir_txt, cur = _emit_scalar_epilogue_f32(cur, EpilogueSpec(scale=1.0, softcap=plan.softcap, act=plan.act or ""), pfx=em.ssa(pfx)[1:])
        em.emit_block(ir_txt)
    return cur


# 4. Parameterized MonoidCombineIR Combiners & Numeric Primitives
# ---------------------------------------------------------------------------


def _emit_monoid_combine_step(em: _AirFuncEmitter, cir: MonoidCombineIR, a_vals: Sequence[str], b_vals: Sequence[str], pfx: str = "mc") -> tuple[str, ...]:
    env: dict[str, str] = {}
    for ci, cn in enumerate(cir.scalar_carriers):
        env[f"a_{cn}"] = a_vals[ci]
        env[f"b_{cn}"] = b_vals[ci]
    return tuple(em.scalar_expr(ce, env, f"{pfx}_r{i}") for i, ce in enumerate(cir.combine_exprs))


def _emit_lse_valid_i1(em: _AirFuncEmitter, elem: str, guard_ok: str = "true", pfx: str = "ev") -> str:
    is_dead = em.op(f"{pfx}_dd", f"or i1 {em.i32_cmp('eq', em.op(f'{pfx}_b', f'bitcast float {elem} to i32'), _NEG_INF_I32_BITS, f'{pfx}_ni')}, {em.f32_cmp('ole', elem, _NEG_EMPTY_THRESH_F32, f'{pfx}_tn')}")
    return em.i1_and(em.op(f"{pfx}_nd", f"xor i1 {is_dead}, true"), guard_ok, f"{pfx}_ok")


def _emit_online_softmax_step(em: _AirFuncEmitter, m_old: str, l_old: str, score: str, pfx: str = "sm") -> tuple[str, str, str, str]:
    has_prev = em.f32_cmp("ogt", l_old, _F32_ZERO, f"{pfx}_hp")
    m_new = em.f32_sel(has_prev, em.air_fmax(m_old, score, f"{pfx}_mc"), score, f"{pfx}_mn")
    alpha = em.f32_sel(has_prev, em.air_f32("fast_exp", em.f32_sub(m_old, m_new, f"{pfx}_dmo"), pfx=f"{pfx}_ar"), _F32_ZERO, f"{pfx}_al")
    p_val = em.f32_sel(has_prev, em.air_f32("fast_exp", em.f32_sub(score, m_new, f"{pfx}_dmn"), pfx=f"{pfx}_pr"), _F32_ONE, f"{pfx}_pv")
    return m_new, em.f32_add(em.f32_mul(l_old, alpha, f"{pfx}_ls"), p_val, f"{pfx}_ln"), alpha, p_val


def _emit_online_softmax_inv_l(em: _AirFuncEmitter, l_val: str, pfx: str = "inv") -> tuple[str, str, str]:
    row_ok = em.f32_cmp("ogt", l_val, _F32_ZERO, f"{pfx}_rok")
    l_safe = em.air_fmax(l_val, _EPS_SAFE_F32, f"{pfx}_lsf")
    return row_ok, l_safe, em.f32_sel(row_ok, em.f32_div(_F32_ONE, l_safe, f"{pfx}_raw"), _F32_ZERO, f"{pfx}_l")


def _emit_lse_value_f32(em: _AirFuncEmitter, m_val: str, l_safe: str, row_ok: str, pfx: str = "lse") -> str:
    lse_v = em.f32_add(m_val, em.air_f32("fast_log", l_safe, pfx=f"{pfx}_lg"), f"{pfx}_v")
    return em.f32_sel(row_ok, lse_v, "0xFFF0000000000000", f"{pfx}_out")


def _emit_lse_lane0_store(
    em: _AirFuncEmitter, buf: str, idx64_fn: Callable[[], str], m_val: str, l_val: str, ret_blk: str,
    *, row_ok: str | None = None, l_safe: str | None = None, pfx: str = "stlse",
) -> None:
    def _do_store() -> None:
        rok = row_ok if row_ok is not None else em.f32_cmp("ogt", l_val, _F32_ZERO, f"{pfx}_ha")
        lsf = l_safe if l_safe is not None else em.air_fmax(l_val, _EPS_SAFE_F32, f"{pfx}_ls")
        em.store_elem_f32(buf, idx64_fn(), _emit_lse_value_f32(em, m_val, lsf, rok, pfx), TensorAtom.FP32, f"{pfx}_st")
    em.emit_if(em.i32_cmp("eq", "%lane", 0, f"{pfx}_l0"), _do_store, pfx=pfx, done_lbl=ret_blk)


def _emit_o_slots_store(
    em: _AirFuncEmitter, o_slots: Sequence[str], o_base64: str, o_buf: str, o_atom: TensorAtom,
    inv_l: str, d_v: int, plan: CanonicalEpiloguePlan | None, pfx: str = "ost",
) -> None:
    for di, slot in enumerate(o_slots):
        d_var = "%lane" if di == 0 else em.i32_add("%lane", di * 32, f"{pfx}_d{di}")
        def _store(s: str = slot, dv: str = d_var, i: int = di) -> None:
            on = em.f32_mul(em.load_slot(s, f"{pfx}_ov{i}"), inv_l, f"{pfx}_on{i}")
            if plan is not None:
                on = _emit_fused_epilogue_f32(em, on, plan, pfx=f"{pfx}_ep{i}")
            em.store_elem_f32(o_buf, em.i64_offset(o_base64, dv, 1, f"{pfx}_i{i}"), on, o_atom, f"{pfx}_s{i}")
        em.emit_if(em.i32_cmp("ult", d_var, d_v, f"{pfx}_ok{di}"), _store, pfx=f"{pfx}_b{di}")


def _emit_codec_o_slots_store(
    em: _AirFuncEmitter, o_slots_a: Sequence[str], o_slots_b: Sequence[str], o_base64: str, o_atom: TensorAtom,
    inv_l: str, dv_blocks: int, lane2: str, lane2_1: str, plan: CanonicalEpiloguePlan | None, pfx: str = "cost", *, o_buf: str = "%O",
) -> None:
    for vb in range(dv_blocks):
        for slot, lvar, tag in ((o_slots_a[vb], lane2, f"a{vb}"), (o_slots_b[vb], lane2_1, f"b{vb}")):
            d_var = lvar if vb == 0 else em.i32_add(lvar, vb * 64, f"{pfx}_d_{tag}")
            on = em.f32_mul(em.load_slot(slot, f"{pfx}_ov_{tag}"), inv_l, f"{pfx}_on_{tag}")
            if plan is not None:
                on = _emit_fused_epilogue_f32(em, on, plan, pfx=f"{pfx}_ep_{tag}")
            em.store_elem_f32(o_buf, em.i64_offset(o_base64, d_var, 1, f"{pfx}_i_{tag}"), on, o_atom, f"{pfx}_s_{tag}")


def _resolve_row_reduce_xor_masks(warp_size: int = 32, *, mma_morphism_fn: Callable[[int], tuple[tuple[int, int], ...]] | None = None) -> tuple[int, ...]:
    return tuple(reversed(derive_row_reduce_xor_masks_from_morphism(warp_size, mma_morphism_fn or (lambda lane: ((0, lane),)))))


def _emit_layout_swizzle_elem_offset(em: _AirFuncEmitter, layout: LayoutMorphism, elem_off_i32: str, pfx: str = "swz") -> str:
    if layout.swizzle_bits <= 0:
        return elem_off_i32
    eb = max(1, int(layout.elem_bytes))
    is_p2 = (eb & (eb - 1)) == 0
    eb_sh = eb.bit_length() - 1
    byte_v = elem_off_i32 if eb == 1 else (em.i32_shl(elem_off_i32, eb_sh, f"{pfx}_b") if is_p2 else em.i32_mul(elem_off_i32, eb, f"{pfx}_b"))
    swz_b = em.ssa(f"{pfx}_sb")
    em.emit_block(layout.emit_swizzle_expr(byte_v, lang="air", int_ty="i32", out_var=swz_b))
    swz_exact = is_p2 and (int(layout.swizzle_base) >= eb_sh)
    return swz_b if eb == 1 else (em.i32_lshr(swz_b, eb_sh, f"{pfx}_e", exact=swz_exact) if is_p2 else em.op(f"{pfx}_e", f"udiv i32 {swz_b}, {eb}"))


def _emit_fast_sincos_f32(em: _AirFuncEmitter, angle_f32: str, pfx: str = "sc") -> tuple[str, str]:
    em.strict_ieee = True
    pi2_mid = 16232.0 / float(1 << 25)
    q_flt = em.air_f32("fast_rint", em.f32_mul(angle_f32, _f32_llvm_hex(2.0 / math.pi), f"{pfx}_qr"), pfx=f"{pfx}_qf")
    q_i32 = em.op(f"{pfx}_qi", f"fptosi float {q_flt} to i32")
    r = angle_f32
    for ci, coeff in enumerate((1.5703125, pi2_mid, math.pi / 2.0 - 1.5703125 - pi2_mid)):
        r = em.f32_sub(r, em.f32_mul(q_flt, _f32_llvm_hex(coeff), f"{pfx}_t{ci}", fast=False), f"{pfx}_r{ci}", fast=False)
    r2 = em.f32_mul(r, r, f"{pfx}_r2")

    def _horner(coeffs: Sequence[float], tag: str) -> str:
        acc = _f32_llvm_hex(coeffs[0])
        for ci, c in enumerate(coeffs[1:]):
            acc = em.f32_add(em.f32_mul(r2, acc, f"{pfx}_{tag}m{ci}"), _f32_llvm_hex(c), f"{pfx}_{tag}a{ci}")
        return acc

    s_poly = em.f32_fma(r, em.f32_mul(r, r2, f"{pfx}_r3"), _horner((1.0 / 362880.0, -1.0 / 5040.0, 1.0 / 120.0, -1.0 / 6.0), "s"), f"{pfx}_s")
    c_poly = em.f32_fma(_F32_ONE, r2, _horner((1.0 / 40320.0, -1.0 / 720.0, 1.0 / 24.0, -0.5), "c"), f"{pfx}_c")
    quad = em.i32_and(q_i32, 3, f"{pfx}_qd")
    swap = em.i32_cmp("ne", em.i32_and(quad, 1, f"{pfx}_qb0"), 0, f"{pfx}_swp")
    c_abs, s_abs = em.f32_sel(swap, s_poly, c_poly, f"{pfx}_ca"), em.f32_sel(swap, c_poly, s_poly, f"{pfx}_sa")
    neg_c = em.i32_cmp("ne", em.i32_and(em.i32_add(quad, 1, f"{pfx}_qp1", flags="nuw "), 2, f"{pfx}_ncb"), 0, f"{pfx}_nc")
    neg_s = em.i32_cmp("ne", em.i32_and(quad, 2, f"{pfx}_nsb"), 0, f"{pfx}_ns")
    return em.f32_sel(neg_c, em.f32_neg(c_abs, f"{pfx}_cn"), c_abs, f"{pfx}_cos"), em.f32_sel(neg_s, em.f32_neg(s_abs, f"{pfx}_sn"), s_abs, f"{pfx}_sin")


def _emit_e4m3_decode_f32(em: _AirFuncEmitter, u32_val: str, pfx: str = "e4m3") -> str:
    sb = em.i32_and(u32_val, 128, f"{pfx}_sb")
    s31 = em.i32_shl(sb, 24, f"{pfx}_s31", flags="")
    e, m = em.i32_and(em.i32_lshr(u32_val, 3, f"{pfx}_e0"), 15, f"{pfx}_e"), em.i32_and(u32_val, 7, f"{pfx}_m")
    issub, isnan = em.i32_cmp("eq", e, 0, f"{pfx}_sub"), em.i1_and(em.i32_cmp("eq", e, 15, f"{pfx}_e15"), em.i32_cmp("eq", m, 7, f"{pfx}_m7"), f"{pfx}_nan")
    smag = em.f32_mul(em.op(f"{pfx}_mf", f"uitofp i32 {m} to float"), _f32_llvm_hex(1.0 / 512.0), f"{pfx}_smag")
    subv = em.f32_sel(em.i32_cmp("ne", sb, 0, f"{pfx}_hs"), em.f32_neg(smag, f"{pfx}_sneg"), smag, f"{pfx}_subv")
    nv = em.op(f"{pfx}_nv", f"bitcast i32 {em.i32_or(em.i32_or(s31, em.i32_shl(em.i32_add(e, 120, f'{pfx}_ep'), 23, f'{pfx}_es', flags=''), f'{pfx}_nb0'), em.i32_shl(m, 20, f'{pfx}_ms', flags=''), f'{pfx}_nb')} to float")
    return em.f32_sel(isnan, _F32_ZERO, em.f32_sel(issub, subv, nv, f"{pfx}_v0"), f"{pfx}_v")


def _emit_c1_simd_butterfly_reduce(em: _AirFuncEmitter, cir: MonoidCombineIR, carriers: tuple[str, ...], pfx: str = "bfly", *, xor_masks: Sequence[int] | None = None) -> tuple[str, ...]:
    masks = tuple(int(m) for m in xor_masks) if xor_masks is not None else _resolve_row_reduce_xor_masks(32)
    cur = carriers
    for st, mask in enumerate(masks):
        peers = [em.air_shfl_xor(cvar, mask, f"{pfx}_s{st}_c{ci}") for ci, cvar in enumerate(cur)]
        cur = _emit_monoid_combine_step(em, cir, cur, peers, f"{pfx}_s{st}")
    return cur


def _emit_wg_reduce_f32(em: _AirFuncEmitter, acc: str, nsg: int, sm_sym: str, op: str, pfx: str) -> str:
    """Reduce an FP32 accumulator (``simd_sum`` or ``simd_max``) across 1 or ``nsg`` SIMD groups."""
    sg_v = em.air_f32(op, acc, attr="#15", pfx=f"{pfx}_sg")
    if nsg <= 1:
        return sg_v
    em.emit_if(em.i32_cmp("eq", "%lane", 0, f"{pfx}_l0"), lambda: em.tg_store_f32(sm_sym, nsg, em.zext32("%sg", f"{pfx}_sg64"), sg_v, f"{pfx}_st"), pfx=f"{pfx}_s")
    em.barrier()
    lt = em.i32_cmp("ult", "%lane", nsg, f"{pfx}_lt")
    raw = em.tg_load_f32(sm_sym, nsg, em.zext32(em.i32_sel(lt, "%lane", 0, f"{pfx}_li"), f"{pfx}_l64"), f"{pfx}_ld")
    return em.air_f32(op, em.f32_sel(lt, raw, _F32_ZERO, f"{pfx}_mv"), attr="#15", pfx=f"{pfx}_tot")


def _emit_wg_sum_f32(em: _AirFuncEmitter, acc: str, nsg: int, sm_sym: str, pfx: str = "wgs") -> str:
    return _emit_wg_reduce_f32(em, acc, nsg, sm_sym, "simd_sum", pfx)


def _emit_wg_max_f32(em: _AirFuncEmitter, acc: str, nsg: int, sm_sym: str, pfx: str = "wgm") -> str:
    return _emit_wg_reduce_f32(em, acc, nsg, sm_sym, "simd_max", pfx)


# ---------------------------------------------------------------------------
# 5. Recursive Program Lowerers by Algebraic Class (C0, C1, C2)
# ---------------------------------------------------------------------------


def _lut_preload_budget(tile_plan: ParetoTilePlan | None) -> int:
    return int(tile_plan.lut_sram_bytes) if (tile_plan is not None and int(tile_plan.lut_sram_bytes) > 0) else _AIR_TG_LUT_BUDGET_BYTES


def _resolve_air_cap_for_lowering(cap: AirCapability | None, node: NodeArch | None) -> AirCapability:
    if cap is not None:
        return cap
    if node is not None:
        return air_capability_for_node(node)
    raise ValueError("AIR lowering requires an explicit AirCapability (cap=) or NodeArch (node=) operand; refusing host probing")


def _extract_attn_contracts(prog: TileMonoidProgram, label: str) -> tuple[ContractNode, ContractNode, MapCoordNode | None]:
    contracts, maps = _find_nodes(prog.fold)
    if len(contracts) < 2:
        raise ValueError(f"{label} program {prog.name!r} requires QK and PV ContractNodes")
    return contracts[0], contracts[1], (maps[0] if maps else None)


def _emit_c1_lse_fold_and_store(
    em: _AirFuncEmitter, j_start: str, j_end: str | int, elem_fn: Callable[[str], tuple[str, str]], out_buf: str, out_idx64: str, ret_blk: str, pfx: str = "lse",
) -> None:
    def _step(j_phi: str, c: tuple[str, ...]) -> tuple[str, ...]:
        elem, guard_ok = elem_fn(j_phi)
        valid = _emit_lse_valid_i1(em, elem, guard_ok, f"{pfx}_ev")
        lm = em.f32_sel(valid, elem, _NEG_SENTINEL_F32, f"{pfx}_lm")
        ll = em.f32_sel(valid, _F32_ONE, _F32_ZERO, f"{pfx}_ll")
        return _emit_monoid_combine_step(em, ONLINE_LSE_COMBINE_IR, c, (lm, ll), f"{pfx}_st")
    m_acc, l_acc = em.emit_for_loop(j_start, j_end, 32, _step, carried=(("m", "float", _NEG_SENTINEL_F32), ("l", "float", _F32_ZERO)), pfx=pfx)
    fin_m, fin_l = _emit_c1_simd_butterfly_reduce(em, ONLINE_LSE_COMBINE_IR, (m_acc, l_acc), f"{pfx}_bf")
    _emit_lse_lane0_store(em, out_buf, lambda: out_idx64, fin_m, fin_l, ret_blk, pfx=f"{pfx}_out")


def _emit_lse_leaf_from_fold(em: _AirFuncEmitter, j_phi: str, contracts: Sequence[ContractNode], maps: Sequence[MapCoordNode], base: str, x_atom: TensorAtom, pfx: str) -> tuple[str, str]:
    if contracts:
        cn = contracts[0]
        elem = _emit_contract_dot_f32(em, "%H", base, 1, cn.lhs.primary_atom, "%W", em.linear_offset_i64([(j_phi, int(cn.k))], f"{pfx}_wb"), 1, cn.rhs.primary_atom, int(cn.k), pfx=f"{pfx}_dot")
    else:
        elem = em.load_elem_f32("%X", em.i64_offset(base, j_phi, 1, f"{pfx}_x"), x_atom, f"{pfx}_xl")
    guard_ok = "true"
    for mi, mnode in enumerate(maps):
        guard_ok = em.i1_and(guard_ok, _emit_affine_guard_i1(em, mnode.guard, "%m_idx", j_phi, f"{pfx}_mg{mi}"), f"{pfx}_ga{mi}")
        pd = dict(mnode.params)
        if float(pd.get("scale", 1.0)) != 1.0 or float(pd.get("softcap", 0.0)) != 0.0 or str(pd.get("act", "") or ""):
            elem = _emit_map_coord_value_f32(em, mnode, elem, f"{pfx}_mc{mi}")
    return elem, guard_ok


def _lse_args_and_base(
    em: _AirFuncEmitter, prog: TileMonoidProgram, contracts: Sequence[ContractNode], M: int, dom_n: int, out_name: str, gdim: int,
) -> tuple[tuple[tuple[str, str, str], ...], TensorAtom, str]:
    if contracts:
        cn = contracts[0]
        dyn_c: tuple[tuple[str, str, str], ...] = (("buf_r", _atom_llvm_ty(cn.lhs.primary_atom)[1], "H"), ("buf_r", _atom_llvm_ty(cn.rhs.primary_atom)[1], "W"), ("buf_w", "float", out_name), ("lane", "", "lane"), (f"group_u{gdim}", "", "group"))
        return dyn_c, TensorAtom.FP32, em.linear_offset_i64([("%b_idx", M * int(cn.k)), ("%m_idx", int(cn.k))], "hb")
    x_atom = prog.inputs[0].primary_atom if prog.inputs else TensorAtom.FP32
    dyn_x: tuple[tuple[str, str, str], ...] = (("buf_r", _atom_llvm_ty(x_atom)[1], "X"), ("buf_w", "float", out_name), ("lane", "", "lane"), (f"group_u{gdim}", "", "group"))
    return dyn_x, x_atom, em.linear_offset_i64([("%b_idx", M * dom_n), ("%m_idx", dom_n)], "xb")


def _lower_c1_row_reduce_kernel(prog: TileMonoidProgram, kernel_name: str, plan: CanonicalEpiloguePlan) -> tuple[AirKernelSpec, str]:
    cir = prog.monoid.resolved_combine_ir
    contracts, maps = _find_nodes(prog.fold)
    B, M, dom_n = int(prog.batch), int(prog.m), int(prog.fold.domain_extent)
    em = _AirFuncEmitter(kernel_name)

    if cir == ONLINE_LSE_COMBINE_IR:
        ret_blk = em.extract_group_and_guard(2, (("m_idx", M), ("b_idx", B)), do_pfx="do_row")
        dyn_args, x_atom, base = _lse_args_and_base(em, prog, contracts, M, dom_n, "LSE", 2)
        row_flat = em.linear_offset_i64([("%b_idx", M), ("%m_idx", 1)], "rflat")
        _emit_c1_lse_fold_and_store(em, "%lane", dom_n, lambda j: _emit_lse_leaf_from_fold(em, j, contracts, maps, base, x_atom, "lse"), "%LSE", row_flat, ret_blk, "lse")
        return em.finish_kernel(dyn_args, ret_blk)

    if cir != WELFORD_COMBINE_IR:
        raise ValueError(f"Unsupported C1 row-reduce combine_ir: {cir!r}")
    x_atom = prog.inputs[0].primary_atom if prog.inputs else TensorAtom.BF16
    o_atom = _out_atom(prog, x_atom)
    dyn_args = (("buf_r", _atom_llvm_ty(x_atom)[1], "X"), ("buf_w", _atom_llvm_ty(o_atom)[1], "Y"), ("buf_w", "float", "MEAN"), ("buf_w", "float", "VAR"), ("lane", "", "lane"), ("group_u2", "", "group"))
    ret_blk = em.extract_group_and_guard(2, (("m_idx", M), ("b_idx", B)), do_pfx="do_row")
    row_flat = em.linear_offset_i64([("%b_idx", M), ("%m_idx", 1)], "rflat")
    x_base = em.linear_offset_i64([("%b_idx", M * dom_n), ("%m_idx", dom_n)], "xb")

    def _wlf_step(j: str, c: tuple[str, ...]) -> tuple[str, ...]:
        elem, guard_ok = _emit_lse_leaf_from_fold(em, j, (), maps, x_base, x_atom, "wlf")
        lc = _F32_ONE if guard_ok == "true" else em.f32_sel(guard_ok, _F32_ONE, _F32_ZERO, "lc")
        lmu = elem if guard_ok == "true" else em.f32_sel(guard_ok, elem, _F32_ZERO, "lmu")
        return _emit_monoid_combine_step(em, WELFORD_COMBINE_IR, c, (lc, lmu, _F32_ZERO), "wlf_s")

    c_acc, mu_acc, m2_acc = em.emit_for_loop("%lane", dom_n, 32, _wlf_step, carried=(("c", "float", _F32_ZERO), ("mu", "float", _F32_ZERO), ("m2", "float", _F32_ZERO)), pfx="wlf")
    fin_c, fin_mu, fin_m2 = _emit_c1_simd_butterfly_reduce(em, cir, (c_acc, mu_acc, m2_acc), "wlf_bf")
    var_f = em.f32_div(fin_m2, em.air_fmax(fin_c, _F32_ONE, "csafe"), "var")
    raw_eps = dict(prog.metadata).get("eps", dict(prog.epilogue.params).get("eps", 1e-5))
    eps = float(1e-5 if raw_eps is None else raw_eps)
    inv_std = em.air_f32("fast_rsqrt", em.f32_add(var_f, _f32_llvm_hex(eps), "veps"), pfx="istd")

    def _store_mv() -> None:
        em.store_elem_f32("%MEAN", row_flat, fin_mu, TensorAtom.FP32, "stmu")
        em.store_elem_f32("%VAR", row_flat, var_f, TensorAtom.FP32, "stvr")
    em.emit_if(em.i32_cmp("eq", "%lane", 0, "isl0"), _store_mv, pfx="stmv")

    def _norm_step(k2: str, _: tuple[str, ...]) -> None:
        xi2 = em.i64_offset(x_base, k2, 1, "xi2")
        normv = em.f32_mul(em.f32_sub(em.load_elem_f32("%X", xi2, x_atom, "x2"), fin_mu, "cent"), inv_std, "nv")
        em.store_elem_f32("%Y", xi2, _emit_fused_epilogue_f32(em, normv, plan, pfx="wep"), o_atom, "sty")
    em.emit_for_loop("%lane", dom_n, 32, _norm_step, pfx="p2", done_lbl=ret_blk)
    return em.finish_kernel(dyn_args, ret_blk)


def _emit_softmax_finalize(
    em: _AirFuncEmitter, m_fin: str, l_fin: str, o_buf: str, o_base: str, o_atom: TensorAtom, d_v: int,
    save_lse: bool, lse_buf: str, lse_idx_fn: Callable[[], str], ret_blk: str, plan: CanonicalEpiloguePlan | None,
    *, o_slots: Sequence[str] | None = None, o_slots_ab: tuple[Sequence[str], Sequence[str], int, str, str] | None = None, pfx: str = "ost",
) -> None:
    row_ok, l_safe, inv_l = _emit_online_softmax_inv_l(em, l_fin, f"{pfx}_inv")
    if o_slots_ab is not None:
        sa, sb, dvb, l2, l21 = o_slots_ab
        _emit_codec_o_slots_store(em, sa, sb, o_base, o_atom, inv_l, dvb, l2, l21, plan, pfx, o_buf=o_buf)
    elif o_slots is not None:
        _emit_o_slots_store(em, o_slots, o_base, o_buf, o_atom, inv_l, d_v, plan, pfx)
    if save_lse:
        _emit_lse_lane0_store(em, lse_buf, lse_idx_fn, m_fin, l_fin, ret_blk, row_ok=row_ok, l_safe=l_safe, pfx=f"{pfx}_lse")
    else:
        em.br(ret_blk)


def _init_kv_attn_state(
    em: _AirFuncEmitter, kv_micro: CodecMicroProgram | None, d_k: int, d_v: int, tile_plan: ParetoTilePlan | None, pfx: str,
) -> tuple[int, int, str, str, list[str], list[str], list[str], dict[str, tuple[str, str, int]] | None, dict[str, tuple[str, str, int]] | None]:
    if kv_micro is None:
        return 0, 0, "", "", em.alloc_f32_slots((d_v + 31) // 32, f"{pfx}_o"), [], [], None, None
    if d_k <= 0 or (d_k % 64) != 0 or d_v <= 0 or (d_v % 64) != 0:
        raise ValueError(f"Codec-fused attention requires D_k and D_v multiples of 64, got D_k={d_k}, D_v={d_v}")
    dk_b, dv_b = d_k // 64, d_v // 64
    l2 = em.i32_shl("%lane", 1, f"{pfx}_l2")
    l21 = em.i32_or(l2, 1, f"{pfx}_l21")
    lut_b = _lut_preload_budget(tile_plan)
    return (
        dk_b, dv_b, l2, l21, [], em.alloc_f32_slots(dv_b, f"{pfx}_oa"), em.alloc_f32_slots(dv_b, f"{pfx}_ob"),
        _preload_codec_lut_to_tg(em, kv_micro, "K_", max_bytes=lut_b, pfx=f"{pfx}_klut"),
        _preload_codec_lut_to_tg(em, kv_micro, "V_", max_bytes=lut_b, pfx=f"{pfx}_vlut"),
    )


def _emit_kv_attn_token_step(
    em: _AirFuncEmitter, *, m_cur: str, l_cur: str, q_base: str, q_atom: TensorAtom, k_buf: str, v_buf: str,
    k_row: str, v_row: str, k_atom: TensorAtom, v_atom: TensorAtom, d_k: int, d_v: int, score_map: MapCoordNode | None,
    kv_micro: CodecMicroProgram | None, dk_blocks: int, dv_blocks: int, lane2: str, lane2_1: str,
    o_slots: Sequence[str], o_slots_a: Sequence[str], o_slots_b: Sequence[str],
    k_tg_lut: dict[str, tuple[str, str, int]] | None, v_tg_lut: dict[str, tuple[str, str, int]] | None, pfx: str,
) -> tuple[str, str]:
    if kv_micro is not None:
        score = _emit_codec_qk_dot(em, q_base, q_atom, kv_micro, k_row, dk_blocks, lane2, lane2_1, f"{pfx}_cqk", tg_lut_ptrs=k_tg_lut)
    else:
        score = _emit_contract_dot_f32(em, "%Q", q_base, 1, q_atom, k_buf, k_row, 1, k_atom, d_k, cooperative_simd=True, pfx=f"{pfx}_qk")
    if score_map is not None:
        score = _emit_map_coord_value_f32(em, score_map, score, f"{pfx}_sm")
    m_new, l_new, alpha, p_val = _emit_online_softmax_step(em, m_cur, l_cur, score, f"{pfx}_os")
    if kv_micro is not None:
        _emit_codec_pv_accum(em, kv_micro, v_row, dv_blocks, o_slots_a, o_slots_b, alpha, p_val, f"{pfx}_cpv", tg_lut_ptrs=v_tg_lut)
    else:
        _emit_pv_strided_accum(em, v_buf, v_row, v_atom, d_v, o_slots, alpha, p_val, f"{pfx}_pv")
    return m_new, l_new


def _emit_c1_online_softmax_streaming(
    prog: TileMonoidProgram, kernel_name: str, plan: CanonicalEpiloguePlan | None, *,
    kv_micro: CodecMicroProgram | None = None, is_split_stage1: bool = False, tile_plan: ParetoTilePlan | None = None,
) -> tuple[AirKernelSpec, str]:
    """Unified streaming ``C1_ONLINE_SOFTMAX`` lowerer (raw or ``CodecMicroIR`` KV, full or Split-KV Stage 1)."""
    qk_node, pv_node, score_map = _extract_attn_contracts(prog, "online_softmax")
    meta = dict(prog.metadata)
    B, Q_len, KV_len, D_k, D_v = int(prog.batch), int(qk_node.m), int(qk_node.n), int(qk_node.k), int(pv_node.n)
    q_atom, k_atom, v_atom = qk_node.lhs.primary_atom, qk_node.rhs.primary_atom, pv_node.rhs.primary_atom
    o_atom, save_lse = (TensorAtom.FP32, True) if is_split_stage1 else (_out_atom(prog), _save_lse_flag(prog))
    em = _AirFuncEmitter(kernel_name)
    kv_args = ([*_codec_air_dyn_args(kv_micro, "K_"), *_codec_air_dyn_args(kv_micro, "V_")] if kv_micro is not None
               else [("buf_r", _atom_llvm_ty(k_atom)[1], "K"), ("buf_r", _atom_llvm_ty(v_atom)[1], "V")])
    if is_split_stage1:
        splits = max(1, int(meta.get("split_factor", prog.selected_plan.split_factor if prog.selected_plan is not None else prog.fold.split_factor)))
        chunk = max(1, int(meta.get("split_chunk", math.ceil(KV_len / splits))))
        dyn_args: tuple[tuple[str, str, str], ...] = (("buf_r", _atom_llvm_ty(q_atom)[1], "Q"), *kv_args, ("buf_w", "float", "PARTIAL_O"), ("buf_w", "float", "PARTIAL_LSE"), ("lane", "", "lane"), ("group_u3", "", "group"))
        ret_blk = em.extract_group_and_guard(3, (("q_idx", Q_len), ("s_idx", splits), ("b_idx", B)), do_pfx="do_q")
        k_start: str | int
        k_end: str | int
        k_start, k_end = _emit_split_chunk_bounds(em, "%s_idx", chunk, KV_len, "k")
        o_buf, lse_buf = "%PARTIAL_O", "%PARTIAL_LSE"
        o_base = em.linear_offset_i64([("%b_idx", splits * Q_len * D_v), ("%s_idx", Q_len * D_v), ("%q_idx", D_v)], "pob")
        lse_idx_fn: Callable[[], str] = lambda: em.linear_offset_i64([("%b_idx", splits * Q_len), ("%s_idx", Q_len), ("%q_idx", 1)], "pli")
    else:
        dyn_args = (("buf_r", _atom_llvm_ty(q_atom)[1], "Q"), *kv_args, ("buf_w", _atom_llvm_ty(o_atom)[1], "O"), *((("buf_w", "float", "LSE"),) if save_lse else ()), ("lane", "", "lane"), ("group_u2", "", "group"))
        ret_blk = em.extract_group_and_guard(2, (("q_idx", Q_len), ("b_idx", B)), do_pfx="do_q")
        k_start, k_end, o_buf, lse_buf = 0, KV_len, "%O", "%LSE"
        o_base = em.linear_offset_i64([("%b_idx", Q_len * D_v), ("%q_idx", D_v)], "ob")
        lse_idx_fn = lambda: em.linear_offset_i64([("%b_idx", Q_len), ("%q_idx", 1)], "lsei")

    dk_b, dv_b, l2, l21, o_slots, oa, ob, klut, vlut = _init_kv_attn_state(em, kv_micro, D_k, D_v, tile_plan, "st")
    k_str, v_str = (dk_b, dv_b) if kv_micro is not None else (D_k, D_v)
    def batch_strides(key: str, rows: int, width: int, pitch: int) -> tuple[int, ...]:
        strides = meta.get(key, (rows * width,))
        return tuple(s * pitch // width for s in strides)
    batch_ir, bases = _emit_batch_decode("%b_idx", meta.get("batch_dims", (B,)), [
        ("q", batch_strides("batch_strides_q", Q_len, D_k, D_k)),
        ("k", batch_strides("batch_strides_k", KV_len, D_k, k_str)),
        ("v", batch_strides("batch_strides_v", KV_len, D_v, v_str))])
    em.emit_block(batch_ir)
    q_base = em.i64_offset(bases["q"], "%q_idx", D_k, "qb")
    k_b_base, v_b_base = bases["k"], bases["v"]

    def _kv_step(k_phi: str, carried: tuple[str, ...]) -> tuple[str, str]:
        m_cur, l_cur = carried
        guard_ok = _emit_affine_guard_i1(em, score_map.guard, "%q_idx", k_phi, "attn_g", interior_unmasked=_prog_interior_unmasked(prog), k_bound_known=KV_len) if score_map else "true"
        res = em.emit_if_vals(guard_ok, lambda: _emit_kv_attn_token_step(
            em, m_cur=m_cur, l_cur=l_cur, q_base=q_base, q_atom=q_atom, k_buf="%K", v_buf="%V",
            k_row=em.i64_offset(k_b_base, k_phi, k_str, "kr"), v_row=em.i64_offset(v_b_base, k_phi, v_str, "vr"),
            k_atom=k_atom, v_atom=v_atom, d_k=D_k, d_v=D_v, score_map=score_map, kv_micro=kv_micro,
            dk_blocks=dk_b, dv_blocks=dv_b, lane2=l2, lane2_1=l21, o_slots=o_slots, o_slots_a=oa, o_slots_b=ob,
            k_tg_lut=klut, v_tg_lut=vlut, pfx="st",
        ), (("float", m_cur), ("float", l_cur)), pfx="kvg")
        return res[0], res[1]

    m_fin, l_fin = em.emit_for_loop(k_start, k_end, 1, _kv_step, carried=(("m", "float", _NEG_SENTINEL_F32), ("l", "float", _F32_ZERO)), pfx="kv")
    _emit_softmax_finalize(em, m_fin, l_fin, o_buf, o_base, o_atom, D_v, save_lse, lse_buf, lse_idx_fn, ret_blk, None if is_split_stage1 else plan, o_slots=None if kv_micro is not None else o_slots, o_slots_ab=(oa, ob, dv_b, l2, l21) if kv_micro is not None else None, pfx="ost")
    return em.finish_kernel(dyn_args, ret_blk)


def _dual_key_pair(em, dv, wk_atom, d0_64, d1_64, k0, k1, inv_rms, k_pos_f, pv, neg_log2_theta_over_d, i):
    if dv.apply_k_norm and inv_rms is not None:
        k0 = em.f32_mul(em.f32_mul(k0, inv_rms, f"kn0_{i}"), em.load_elem_f32("%W_K", d0_64, wk_atom, f"wk0_{i}"), f"kw0_{i}")
        k1 = em.f32_mul(em.f32_mul(k1, inv_rms, f"kn1_{i}"), em.load_elem_f32("%W_K", d1_64, wk_atom, f"wk1_{i}"), f"kw1_{i}")
    if dv.apply_k_rope and k_pos_f is not None:
        ang = em.f32_mul(k_pos_f, em.air_f32("fast_exp2", em.f32_mul(em.op(f"pf_{i}", f"uitofp i32 {pv} to float"), neg_log2_theta_over_d, f"ea_{i}"), pfx=f"if_{i}"), f"ang_{i}")
        cos_a, sin_a = _emit_fast_sincos_f32(em, em.f32_neg(ang, f"nang_{i}") if dv.rope_inverse else ang, f"rp{i}")
        k0, k1 = em.f32_sub(em.f32_mul(k0, cos_a, f"k0c_{i}"), em.f32_mul(k1, sin_a, f"k1s_{i}"), f"rk0_{i}"), em.f32_add(em.f32_mul(k0, sin_a, f"k0s_{i}"), em.f32_mul(k1, cos_a, f"k1c_{i}"), f"rk1_{i}")
    return k0, k1


def _paged_gather_args(gather: IndexGatherSpec | None) -> tuple[tuple[str, str, str], ...]:
    if gather is None:
        return ()
    args = (("buf_r", "i32", gather.ctx_idx_name),)
    return args + (("buf_r", "i8", gather.ctx_valid_name),) if gather.ctx_valid_name else args


def _paged_query_bounds(em: _AirFuncEmitter, prog: TileMonoidProgram, bh: str, gather: IndexGatherSpec | None = None) -> tuple[str, str, str, str, int]:
    ind = prog.indirect_domain
    meta = dict(prog.metadata)
    B = int(meta.get("batch_seqs", ind.group_count))
    Hq = int(meta.get("num_q_heads", max(1, int(prog.batch) // max(1, B))))
    Hkv = int(meta.get("num_kv_heads", Hq))
    gqa_ratio = max(1, Hq // Hkv)
    Q_len, S_max, P = int(prog.m), int(meta.get("max_seq_len", prog.k)), int(ind.page_size)
    max_pages = int(meta.get("max_pages_per_seq", (S_max + P - 1) // P))
    causal, window_size = bool(meta.get("causal", True)), int(meta.get("window_size", 0))
    b_seq, hq_idx = _emit_udiv_urem_const(em, bh, Hq, "bh")
    hkv_idx = _emit_udiv_urem_const(em, hq_idx, gqa_ratio, "gqa")[0] if gqa_ratio > 1 else hq_idx
    pt_b_base = em.linear_offset_i64([(b_seq, max_pages)], "ptb")

    sl_raw = em.load_uniform_g_i32("%SEQ_LENS", em.zext32(b_seq, "b64"), ind.ragged_extent.counts_buf, "slraw")
    sl_p0 = em.i32_sel(em.i32_cmp("sgt", sl_raw, 0, "slpos"), sl_raw, 0, "slp0")
    seq_len = em.i32_sel(em.i32_cmp("ule", sl_p0, S_max, "slle"), sl_p0, S_max, "seqlen")
    prefix = em.i32_sel(em.i32_cmp("uge", seq_len, Q_len, "geq"), em.i32_sub(seq_len, Q_len, "slsq", flags=""), 0, "bpos")
    if gather:
        context, _ = gather.paged_extents(S_max, Q_len)
        em.emit(f"  %ctx_len = add i32 0, {context}")
        em.emit(f"  %ctx_base = mul nuw i64 {em.zext32(b_seq)}, {context}")
        em.emit(f"  %q_base = add i32 0, {prefix}")
        em.emit(f"  %len = add i32 0, {seq_len}")
    q_abs = em.i32_add("%q_idx", prefix, "qabs")
    k_end = em.i32_sel(em.i32_cmp("ult", (qa_p1 := em.i32_add(q_abs, 1, "qap1")), seq_len, "ltsl"), qa_p1, seq_len, "kend") if causal else seq_len
    if window_size > 0:
        k_start = em.i32_sel(em.i32_cmp("ugt", q_abs, window_size, "gtw"), em.i32_sub(q_abs, window_size, "qamw", flags=""), 0, "kstart")
        if not causal:
            qa_pw = em.i32_add(q_abs, window_size + 1, "qapw")
            k_end = em.i32_sel(em.i32_cmp("ult", qa_pw, k_end, "ltw"), qa_pw, k_end, "kendw")
    else:
        k_start = "0"

    return k_start, k_end, pt_b_base, hkv_idx, Hkv


def _paged_gather_range(em: _AirFuncEmitter, gather: IndexGatherSpec, kv_len: int, q_len: int,
                        splits: int, split_idx: str) -> tuple[str | int, str | int]:
    """Partition logical slots before lookup so repeated and out-of-order keys retain their multiplicity."""
    _, slots = gather.paged_extents(kv_len, q_len)
    start, stop = _emit_split_chunk_bounds(em, split_idx, math.ceil(slots / splits), slots, "ctx") if splits > 1 else (0, slots)
    return start, em.i32_sel(em.i32_cmp("ugt", "%len", 0), stop, 0)


def _paged_gather_position(em: _AirFuncEmitter, gather: IndexGatherSpec, slot: str, lo: str, hi: str,
                           causal: bool) -> tuple[str, str]:
    """Apply physical bounds to context keys and let the gather topology govern self causality."""
    pos = _gather_token(em, gather, slot, "pg", query="%q_idx")
    if causal and gather.has_self_kv:
        hi = em.i32_sel(em.i32_cmp("ult", slot, "%ctx_len"), hi, "%len")
    valid = em.i32_cmp("ult", pos, hi)
    if lo != "0":
        valid = em.i1_and(valid, em.i32_cmp("uge", pos, lo))
    return pos, valid


def _paged_simt_slot(em: _AirFuncEmitter, ind: IndirectTileDomain, pos: str, table: str, head: str,
                     heads: int, gather: IndexGatherSpec | None) -> str:
    page, off = _emit_udiv_urem_const(em, pos, ind.page_size, "pg")
    phys = em.load_uniform_g_i32("%BLOCK_TABLES", em.i64_offset(table, page), ind.page_table_buf or "", "phys")
    stride = (gather.kv_head_stride if gather else 0) or ind.page_size
    return em.linear_offset_i64([(phys, heads * stride), (head, stride), (off, 1)], "slot")


def _lower_c1_online_softmax_dual_view_kernel(
    prog: TileMonoidProgram, kernel_name: str, plan: CanonicalEpiloguePlan | None, *, tile_plan: ParetoTilePlan | None = None,
) -> tuple[AirKernelSpec, str]:
    """Lower Gemma-4 ``DualViewPayloadMorphism`` FlashAttention over ONE shared pool ``U``."""
    dv = prog.dual_view_kv
    if dv is None:
        raise ValueError(f"Dual-view lowerer requires prog.dual_view_kv, got None on {prog.name!r}")
    qk_node, pv_node, score_map = _extract_attn_contracts(prog, "Dual-view online_softmax")
    B, Q_len, KV_len, D = int(prog.batch), int(qk_node.m), int(qk_node.n), int(qk_node.k)
    if D != int(pv_node.n) or (D % 2) != 0:
        raise ValueError(f"Dual-view attention requires even D_k == D_v, got D_k={D}, D_v={pv_node.n}")
    half_d, save_lse, n_pair_iters = D // 2, _save_lse_flag(prog), (D // 2 + 31) // 32

    q_atom, u_atom, o_atom = qk_node.lhs.primary_atom, qk_node.rhs.primary_atom, _out_atom(prog)
    wk_atom = prog.inputs[2].primary_atom if (dv.apply_k_norm and len(prog.inputs) >= 3) else TensorAtom.FP32
    dyn_l: list[tuple[str, str, str]] = [("buf_r", _atom_llvm_ty(q_atom)[1], "Q"), ("buf_r", _atom_llvm_ty(u_atom)[1], "U")]
    if dv.apply_k_norm:
        dyn_l.append(("buf_r", _atom_llvm_ty(wk_atom)[1], "W_K"))
    ind = prog.indirect_domain
    meta = dict(prog.metadata)
    gather = None
    if ind is not None:
        gather = getattr(prog.source_contract, "index_gather", None) or meta.get("index_gather")
        dyn_l.extend((("buf_r", "i32", "BLOCK_TABLES"), ("buf_r", "i32", "SEQ_LENS"), *_paged_gather_args(gather)))
    partial = prog.split_stage == SplitStage.PARTIAL
    splits = prog.fold.split_factor if partial else 1
    axes = [("q_idx", Q_len)]
    rows = [("%b_idx", splits * Q_len), ("%q_idx", 1)]
    if partial:
        axes.append(("s_idx", splits))
        rows.append(("%s_idx", Q_len))
        save_lse, o_atom = True, TensorAtom.FP32
    axes.append(("b_idx", B))
    out_name, lse_name = ("PARTIAL_O", "PARTIAL_LSE") if partial else ("O", "LSE")
    dyn_l.append(("buf_w", _atom_llvm_ty(o_atom)[1], out_name))
    if save_lse:
        dyn_l.append(("buf_w", "float", lse_name))
    dyn_args = tuple(dyn_l + [("lane", "", "lane"), (f"group_u{len(axes)}", "", "group")])

    sram_u_layout: LayoutMorphism | None = None
    for sname, lm in prog.sram_layouts:
        if sname in (f"s_{dv.shared_pool_name}", "s_U", "s_K", "s_V"):
            span = 1 << (lm.swizzle_base + lm.swizzle_bits)
            if lm.swizzle_bits > 0 and lm.swizzle_base >= 2 and lm.swizzle_shift >= (lm.swizzle_base + lm.swizzle_bits) and ((D * 4) % span) == 0:
                sram_u_layout = replace(lm, elem_bytes=4)
                break
    if sram_u_layout is None and tile_plan is not None and int(tile_plan.swizzle_bits) > 0:
        sb, base, shift = int(tile_plan.swizzle_bits), int(tile_plan.swizzle_base), int(tile_plan.swizzle_shift)
        if base >= 2 and shift >= (base + sb) and ((D * 4) % (1 << (base + sb))) == 0:
            sram_u_layout = LayoutMorphism((D,), (1,), 4, swizzle_bits=sb, swizzle_base=base, swizzle_shift=shift)

    em = _AirFuncEmitter(kernel_name)
    tg_u_sym = em.add_tg_array("dv_u", D, "float") if sram_u_layout is not None else None
    ret_blk = em.extract_group_and_guard(len(axes), tuple(axes), do_pfx="do_q")
    q_base, u_b_base, o_base = em.linear_offset_i64([("%b_idx", Q_len * D), ("%q_idx", D)], "qb"), em.linear_offset_i64([("%b_idx", KV_len * D)], "ub"), em.linear_offset_i64([(idx, stride * D) for idx, stride in rows], "ob")
    o_slots_0, o_slots_1 = em.alloc_f32_slots(n_pair_iters, "o0_reg"), em.alloc_f32_slots(n_pair_iters, "o1_reg")
    neg_log2_theta_over_d = _f32_llvm_hex(-2.0 * math.log2(float(dv.rope_theta)) / float(D))

    def _pair_dims(p_var: str, pfx: str) -> tuple[str, str]:
        if dv.rope_layout == "half":
            return p_var, em.i32_add(p_var, half_d, f"{pfx}_d1")
        d0 = em.i32_shl(p_var, 1, f"{pfx}_d0")
        return d0, em.i32_or(d0, 1, f"{pfx}_d1")

    if ind is not None:
        lo, hi, table, head, heads = _paged_query_bounds(em, prog, "%b_idx", gather)
    if gather:
        start, end = _paged_gather_range(em, gather, KV_len, Q_len, splits, "%s_idx")
    else:
        start, end = _emit_split_chunk_bounds(em, "%s_idx", math.ceil(KV_len / splits), KV_len, "kv") if partial else (0, KV_len)
        if ind is not None:
            start = em.i32_sel(em.i32_cmp("ugt", lo, start), lo, start)
            end = em.i32_sel(em.i32_cmp("ult", hi, end), hi, end)

    def _kv_step(k_phi: str, carried: tuple[str, ...]) -> tuple[str, str]:
        m_cur, l_cur = carried
        guard_ok = _emit_affine_guard_i1(em, score_map.guard, "%q_idx", k_phi, "dv_g", interior_unmasked=_prog_interior_unmasked(prog), k_bound_known=KV_len) if score_map and ind is None else "true"
        if gather:
            k_phi, guard_ok = _paged_gather_position(em, gather, k_phi, lo, hi, meta.get("causal", True))
        def _do_kv() -> tuple[str, str]:
            if ind is not None:
                u_row = em.i64_mul(_paged_simt_slot(em, ind, k_phi, table, head, heads, gather), D, "ur")
            else:
                u_row = em.i64_offset(u_b_base, k_phi, D, "ur")
            pairs: list[tuple[str, str, str, str, str, str]] = []
            sq_acc = _F32_ZERO
            for pi in range(n_pair_iters):
                p_var = "%lane" if pi == 0 else em.i32_add("%lane", pi * 32, f"p_{pi}")
                p_ok = em.i32_cmp("ult", p_var, half_d, f"pok_{pi}")
                d0_v, d1_v = _pair_dims(p_var, f"pd{pi}")
                def _ld_u(d0: str = d0_v, d1: str = d1_v, i: int = pi) -> tuple[str, str]:
                    u0, u1 = em.load_elem_f32("%U", em.i64_offset(u_row, d0, 1, f"ui0_{i}"), u_atom, f"u0_{i}"), em.load_elem_f32("%U", em.i64_offset(u_row, d1, 1, f"ui1_{i}"), u_atom, f"u1_{i}")
                    if tg_u_sym is not None and sram_u_layout is not None:
                        s0, s1 = em.zext32(_emit_layout_swizzle_elem_offset(em, sram_u_layout, d0, f"swu0_{i}"), f"sw0_{i}"), em.zext32(_emit_layout_swizzle_elem_offset(em, sram_u_layout, d1, f"swu1_{i}"), f"sw1_{i}")
                        em.tg_store_f32(tg_u_sym, D, s0, u0, f"tus0_{i}"); em.tg_store_f32(tg_u_sym, D, s1, u1, f"tus1_{i}")
                        u0, u1 = em.tg_load_f32(tg_u_sym, D, s0, f"tul0_{i}"), em.tg_load_f32(tg_u_sym, D, s1, f"tul1_{i}")
                    return u0, u1
                u0_v, u1_v = em.emit_if_vals(p_ok, _ld_u, (("float", _F32_ZERO), ("float", _F32_ZERO)), pfx=f"lu{pi}")
                pairs.append((p_var, p_ok, d0_v, d1_v, u0_v, u1_v))
                if dv.apply_k_norm:
                    sqp = em.f32_add(em.f32_mul(u0_v, u0_v, f"sq0_{pi}"), em.f32_mul(u1_v, u1_v, f"sq1_{pi}"), f"sqp_{pi}")
                    sq_acc = sqp if sq_acc == _F32_ZERO else em.f32_add(sq_acc, sqp, f"sqn_{pi}")

            inv_rms = em.air_f32("fast_rsqrt", em.f32_add(em.f32_mul(em.air_f32("simd_sum", sq_acc, attr="#15", pfx="rsq"), _f32_llvm_hex(1.0 / float(D)), "msq"), _f32_llvm_hex(float(dv.norm_eps)), "meps"), pfx="irms") if dv.apply_k_norm else None
            k_pos_f = em.op("kpos_f", f"uitofp i32 {k_phi} to float") if dv.apply_k_rope else None
            dot_acc = _F32_ZERO
            for pi, (p_var, p_ok, d0_v, d1_v, u0_v, u1_v) in enumerate(pairs):
                def _dot_pair(pv: str = p_var, d0: str = d0_v, d1: str = d1_v, u0: str = u0_v, u1: str = u1_v, i: int = pi) -> str:
                    d0_64, d1_64, k0, k1 = em.zext32(d0, f"kd0_{i}"), em.zext32(d1, f"kd1_{i}"), u0, u1
                    k0, k1 = _dual_key_pair(em, dv, wk_atom, d0_64, d1_64, k0, k1, inv_rms, k_pos_f, pv, neg_log2_theta_over_d, i)
                    q0, q1 = em.load_elem_f32("%Q", em.i64_add(q_base, d0_64, f"qi0_{i}"), q_atom, f"q0_{i}"), em.load_elem_f32("%Q", em.i64_add(q_base, d1_64, f"qi1_{i}"), q_atom, f"q1_{i}")
                    return em.f32_add(em.f32_mul(q0, k0, f"dp0_{i}"), em.f32_mul(q1, k1, f"dp1_{i}"), f"dpp_{i}")
                dp_v = em.emit_if_val(p_ok, _dot_pair, _F32_ZERO, pfx=f"dvp{pi}")
                dot_acc = dp_v if dot_acc == _F32_ZERO else em.f32_add(dot_acc, dp_v, f"dn_{pi}")

            score = em.air_f32("simd_sum", dot_acc, attr="#15", pfx="qk_sc")
            if score_map is not None:
                score = _emit_map_coord_value_f32(em, score_map, score, "smod")
            m_new, l_new, alpha, p_val = _emit_online_softmax_step(em, m_cur, l_cur, score, "sm")
            for pi, (_, _, _, _, u0_v, u1_v) in enumerate(pairs):
                _emit_slot_rescale_fma(em, o_slots_0[pi], alpha, p_val, u0_v, f"pv0_{pi}")
                _emit_slot_rescale_fma(em, o_slots_1[pi], alpha, p_val, u1_v, f"pv1_{pi}")
            return m_new, l_new
        res = em.emit_if_vals(guard_ok, _do_kv, (("float", m_cur), ("float", l_cur)), pfx="kvg")
        return res[0], res[1]

    m_fin, l_fin = em.emit_for_loop(start, end, 1, _kv_step, carried=(("m", "float", _NEG_SENTINEL_F32), ("l", "float", _F32_ZERO)), pfx="kv")
    row_ok, l_safe, inv_l = _emit_online_softmax_inv_l(em, l_fin, "inv")
    for pi in range(n_pair_iters):
        p_var = "%lane" if pi == 0 else em.i32_add("%lane", pi * 32, f"op_{pi}")
        def _store_pair(pv: str = p_var, i: int = pi) -> None:
            sd0, sd1 = _pair_dims(pv, f"osd{i}")
            for slot, dv_var, tag in ((o_slots_0[i], sd0, f"0_{i}"), (o_slots_1[i], sd1, f"1_{i}")):
                on = em.f32_mul(em.load_slot(slot, f"ov_{tag}"), inv_l, f"on_{tag}")
                if not partial:
                    on = _emit_fused_epilogue_f32(em, on, plan, pfx=f"oep{tag}")
                em.store_elem_f32(f"%{out_name}", em.i64_offset(o_base, dv_var, 1, f"oi_{tag}"), on, o_atom, f"sto{tag}")
        em.emit_if(em.i32_cmp("ult", p_var, half_d, f"opok_{pi}"), _store_pair, pfx=f"stop{pi}")
    if save_lse:
        _emit_lse_lane0_store(em, f"%{lse_name}", lambda: em.linear_offset_i64(rows, "lsei"), m_fin, l_fin, ret_blk, row_ok=row_ok, l_safe=l_safe, pfx="stlse")
    else:
        em.br(ret_blk)
    return em.finish_kernel(dyn_args, ret_blk)


def _lower_c1_online_softmax_kernel(
    prog: TileMonoidProgram, kernel_name: str, plan: CanonicalEpiloguePlan, *, kv_micro: CodecMicroProgram | None = None, tile_plan: ParetoTilePlan | None = None,
) -> tuple[AirKernelSpec, str]:
    if prog.dual_view_kv is not None and kv_micro is None:
        return _lower_c1_online_softmax_dual_view_kernel(prog, kernel_name, plan, tile_plan=tile_plan)
    return _emit_c1_online_softmax_streaming(prog, kernel_name, plan, kv_micro=kv_micro, is_split_stage1=False, tile_plan=tile_plan)


def _parse_affine_scan_spec(prog: TileMonoidProgram) -> tuple[int, int, int, bool, bool, bool, TensorAtom, TensorAtom, TensorAtom]:
    meta, ep_params = dict(prog.metadata), dict(prog.epilogue.params)
    B, L, D = int(prog.batch), int(prog.fold.domain_extent), int(prog.n)
    is_scalar = bool(prog.monoid.is_block_scalar_gain)
    is_rev = prog.op.direction is ScanDirection.REVERSE
    inclusive = bool(meta.get("inclusive", ep_params.get("inclusive", True)))
    a_atom = prog.inputs[0].primary_atom if len(prog.inputs) >= 1 else TensorAtom.FP32
    b_atom = prog.inputs[1].primary_atom if len(prog.inputs) >= 2 else TensorAtom.BF16
    return B, L, D, is_scalar, is_rev, inclusive, a_atom, b_atom, _out_atom(prog, b_atom)


def _emit_affine_scan_load_a(
    em: _AirFuncEmitter, a_b_base: str, a_atom: TensorAtom, is_scalar: bool, is_rev: bool, L: int, D: int,
    t_v: str, d64_list: Sequence[str], pfx: str, *, zero_at_fwd_t0: bool = False,
) -> tuple[str, list[str]]:
    t64 = em.zext32(t_v, f"{pfx}_t64")
    if is_rev:
        is_last = em.i32_cmp("eq", t_v, L - 1, f"{pfx}_isf")
        is_zero: str | None = is_last
        a_t64 = em.zext32(em.i32_sel(is_last, L - 1, em.i32_add(t_v, 1, f"{pfx}_tp1"), f"{pfx}_at"), f"{pfx}_at64")
    else:
        is_zero = em.i32_cmp("eq", t_v, 0, f"{pfx}_isf") if zero_at_fwd_t0 else None
        a_t64 = t64
    if is_scalar:
        av = em.load_elem_f32("%A", em.i64_add(a_b_base, a_t64, f"{pfx}_ai"), a_atom, f"{pfx}_a")
        if is_zero is not None:
            av = em.f32_sel(is_zero, _F32_ZERO, av, f"{pfx}_av")
        return t64, [av] * len(d64_list)
    a_row = em.i64_add(a_b_base, em.i64_mul(a_t64, D, f"{pfx}_ao"), f"{pfx}_arb")
    avs = []
    for ci, d64 in enumerate(d64_list):
        av = em.load_elem_f32("%A", em.i64_add(a_row, d64, f"{pfx}_ai{ci}"), a_atom, f"{pfx}_a{ci}")
        avs.append(em.f32_sel(is_zero, _F32_ZERO, av, f"{pfx}_av{ci}") if is_zero is not None else av)
    return t64, avs


def _lower_c2_affine_scan_kernel(prog: TileMonoidProgram, kernel_name: str, plan: CanonicalEpiloguePlan) -> tuple[AirKernelSpec, str]:
    B, L, D, is_scalar, is_rev, inclusive, a_atom, b_atom, y_atom = _parse_affine_scan_spec(prog)
    dyn_args = (("buf_r", _atom_llvm_ty(a_atom)[1], "A"), ("buf_r", _atom_llvm_ty(b_atom)[1], "B"), ("buf_w", _atom_llvm_ty(y_atom)[1], "Y"), ("lane", "", "lane"), ("group_u2", "", "group"))
    em = _AirFuncEmitter(kernel_name)
    ret_blk = em.extract_group_and_guard(2, (("d_blk", None), ("b_idx", B)), do_pfx="do_b")
    a_b_base = em.linear_offset_i64([("%b_idx", L * (1 if is_scalar else D))], "ab")
    b_b_base = em.linear_offset_i64([("%b_idx", L * D)], "bb")

    if plan.emit_fwht64:
        em.emit("  %lane2 = shl nuw i32 %lane, 1")
        em.emit_block(_emit_rad_sign_hoist(_effective_rad_walsh_mask(plan.walsh_row)))
        em.emit("  %d_base = shl nuw i32 %d_blk, 6\n  %d0 = add nuw i32 %d_base, %lane2\n  %d1 = or i32 %d0, 1")
        ok0, ok1 = em.i32_cmp("ult", "%d0", D, "ok0"), em.i32_cmp("ult", "%d1", D, "ok1")
        d0_64, d1_64 = em.zext32(em.i32_sel(ok0, "%d0", 0, "d0c"), "d0_64"), em.zext32(em.i32_sel(ok1, "%d1", 0, "d1c"), "d1_64")

        def _fw_step(st_phi: str, c: tuple[str, ...]) -> tuple[str, str]:
            t_v = em.i32_sub(L - 1, st_phi, "fw_t") if is_rev else st_phi
            t64, (av0, av1) = _emit_affine_scan_load_a(em, a_b_base, a_atom, is_scalar, is_rev, L, D, t_v, (d0_64, d1_64), "fw")
            b_rb = em.i64_add(b_b_base, em.i64_mul(t64, D, "brow"), "brb")
            bi0, bi1 = em.i64_add(b_rb, d0_64, "bi0"), em.i64_add(b_rb, d1_64, "bi1")
            h0_n = em.f32_add(em.f32_mul(av0, c[0], "ah0"), em.f32_sel(ok0, em.load_elem_f32("%B", bi0, b_atom, "fb0"), _F32_ZERO, "b0m"), "h0n")
            h1_n = em.f32_add(em.f32_mul(av1, c[1], "ah1"), em.f32_sel(ok1, em.load_elem_f32("%B", bi1, b_atom, "fb1"), _F32_ZERO, "b1m"), "h1n")
            fw_ir, z0, z1 = _emit_fwht64_ssa(h0_n, h1_n, "%lane", "scan_fw", apply_sign=True)
            em.emit_block(fw_ir)
            em.emit_if(ok0, lambda: em.store_elem_f32("%Y", bi0, z0, y_atom, "fs0"), pfx="fst0")
            em.emit_if(ok1, lambda: em.store_elem_f32("%Y", bi1, z1, y_atom, "fs1"), pfx="fst1")
            return h0_n, h1_n
        em.emit_for_loop(0, L, 1, _fw_step, carried=(("h0", "float", _F32_ZERO), ("h1", "float", _F32_ZERO)), pfx="fw", done_lbl=ret_blk)
    else:
        em.emit("  %d_base = shl nuw i32 %d_blk, 5\n  %d_idx = add nuw i32 %d_base, %lane")
        def _do_lane() -> None:
            d64 = em.zext32("%d_idx", "sc_d64")
            def _sc_step(step_phi: str, c: tuple[str, ...]) -> tuple[str]:
                t_v = em.i32_sub(L - 1, step_phi, "sc_t") if is_rev else step_phi
                t64, (av,) = _emit_affine_scan_load_a(em, a_b_base, a_atom, is_scalar, is_rev, L, D, t_v, (d64,), "sc")
                bd_idx = em.i64_add(em.i64_add(b_b_base, em.i64_mul(t64, D, "bdo"), "bdb"), d64, "bdi")
                ah = em.f32_mul(av, c[0], "sc_ah")
                h_nxt = em.f32_add(ah, em.load_elem_f32("%B", bd_idx, b_atom, "sc_b"), "sc_hn")
                em.store_elem_f32("%Y", bd_idx, _emit_fused_epilogue_f32(em, h_nxt if inclusive else (ah if is_rev else c[0]), plan, pfx="sc_ep"), y_atom, "sc_st")
                return (h_nxt,)
            em.emit_for_loop(0, L, 1, _sc_step, carried=(("h", "float", _F32_ZERO),), pfx="sc")
        em.emit_if(em.i32_cmp("ult", "%d_idx", D, "sc_dok"), _do_lane, pfx="scl", done_lbl=ret_blk)
    return em.finish_kernel(dyn_args, ret_blk)


def _lower_c2_matrix_scan_kernel(prog: TileMonoidProgram, kernel_name: str, plan: CanonicalEpiloguePlan) -> tuple[AirKernelSpec, str]:
    meta = dict(prog.metadata)
    B, L, Dk, Dv = int(prog.batch), int(meta.get("seq_len", prog.fold.domain_extent)), int(meta.get("D_k", prog.m)), int(meta.get("D_v", prog.n))
    wy_rank, is_rev = prog.wy_rank, prog.op.direction is ScanDirection.REVERSE
    in_atom = prog.inputs[0].primary_atom if prog.inputs else TensorAtom.BF16
    o_atom = _out_atom(prog, in_atom)
    in_dty, o_dty = _atom_llvm_ty(in_atom)[1], _atom_llvm_ty(o_atom)[1]

    em = _AirFuncEmitter(kernel_name)
    sm_s, sm_n = em.add_tg_array("ms_s", Dk, "float"), em.add_tg_array("ms_n", Dk, "float")
    sm_u = em.add_tg_array("ms_u", max(1, wy_rank), "float") if wy_rank > 0 else ""
    dyn_args = ((("buf_r", in_dty, "WY_W"), ("buf_r", in_dty, "WY_Y")) if wy_rank > 0 else (("buf_r", in_dty, "A_MAT"),)) + (("buf_r", in_dty, "B_IN"), ("buf_w", o_dty, "S_OUT"), ("lane", "", "lane"), ("group_u2", "", "group"))

    ret_blk = em.extract_group_and_guard(2, (("dv_idx", Dv), ("b_idx", B)), do_pfx="do_col")
    dv64 = em.zext32("%dv_idx", "dv64")
    s_b_base, t_mat_base = em.linear_offset_i64([("%b_idx", L * Dk * Dv)], "sb"), em.linear_offset_i64([("%b_idx", L * Dk * (wy_rank if wy_rank > 0 else Dk))], "tmb")
    em.emit_for_loop("%lane", Dk, 32, lambda zr, _: em.tg_store_f32(sm_s, Dk, em.zext32(zr, "zr64"), _F32_ZERO, "z"), pfx="z")
    em.barrier()

    def _row_finish(rr64: str, trans_v: str, s_t_base: str, pfx: str) -> None:
        b_ri = em.i64_add(em.i64_add(s_t_base, em.i64_mul(rr64, Dv, f"{pfx}_ro"), f"{pfx}_rb"), dv64, f"{pfx}_ri")
        s_new = em.f32_add(trans_v, em.load_elem_f32("%B_IN", b_ri, in_atom, f"{pfx}_bi"), f"{pfx}_sn")
        em.store_elem_f32("%S_OUT", b_ri, _emit_fused_epilogue_f32(em, s_new, plan, pfx=f"{pfx}_ep"), o_atom, f"{pfx}_so")
        em.tg_store_f32(sm_n, Dk, rr64, s_new, f"{pfx}_np")

    def _time_step(step: str, _: tuple[str, ...]) -> None:
        is_first = em.i32_cmp("eq", step, 0, "isfirst")
        t_cur = em.i32_sub(L - 1, step, "tcur") if is_rev else step
        a_t = em.i32_sel(is_first, L - 1, em.i32_add(t_cur, 1, "tp1"), "at") if is_rev else step
        s_t_base, a_t64 = em.i64_offset(s_b_base, t_cur, Dk * Dv, "st"), em.zext32(a_t, "at64")
        if wy_rank > 0:
            wy_t_base = em.i64_add(t_mat_base, em.i64_mul(a_t64, Dk * wy_rank, "wyto"), "wytb")
            right_buf, left_buf = ("%WY_W", "%WY_Y") if is_rev else ("%WY_Y", "%WY_W")
            def _s1_u(uk: str, _: tuple[str, ...]) -> None:
                uk64 = em.zext32(uk, "uk64")
                (u_acc,) = em.emit_for_loop(0, Dk, 1, lambda ur, c: (em.f32_fma(c[0], em.load_elem_f32(right_buf, em.i64_add(em.i64_add(wy_t_base, em.i64_mul((ur64 := em.zext32(ur, "ur64")), wy_rank, "ryr"), "ryb"), uk64, "ryi"), in_atom, "ry"), em.tg_load_f32(sm_s, Dk, ur64, "usv"), "uf"),), carried=(("acc", "float", _F32_ZERO),), pfx="ur")
                em.tg_store_f32(sm_u, wy_rank, uk64, u_acc, "us")
            em.emit_for_loop("%lane", wy_rank, 32, _s1_u, pfx="u"); em.barrier()
            def _s2_wy(rr: str, _: tuple[str, ...]) -> None:
                rr64 = em.zext32(rr, "rr64")
                lw_row = em.i64_add(wy_t_base, em.i64_mul(rr64, wy_rank, "lwr"), "lwb")
                (w_acc,) = em.emit_for_loop(0, wy_rank, 1, lambda wk, c: (em.f32_fma(c[0], em.load_elem_f32(left_buf, em.i64_add(lw_row, (wk64 := em.zext32(wk, "wk64")), "lwi"), in_atom, "lw"), em.tg_load_f32(sm_u, wy_rank, wk64, "uv"), "wf"),), carried=(("acc", "float", _F32_ZERO),), pfx="wk")
                _row_finish(rr64, em.f32_sel(is_first, _F32_ZERO, em.f32_sub(em.tg_load_f32(sm_s, Dk, rr64, "sv2"), w_acc, "traw"), "tv"), s_t_base, "mw")
            em.emit_for_loop("%lane", Dk, 32, _s2_wy, pfx="r")
        else:
            a_t_base = em.i64_add(t_mat_base, em.i64_mul(a_t64, Dk * Dk, "ato"), "atb")
            def _s_dense(rr: str, _: tuple[str, ...]) -> None:
                rr64 = em.zext32(rr, "drr64")
                def _dc(cc: str, c: tuple[str, ...]) -> tuple[str]:
                    cc64 = em.zext32(cc, "dcc64")
                    r64, c64 = (cc64, rr64) if is_rev else (rr64, cc64)
                    return (em.f32_fma(c[0], em.load_elem_f32("%A_MAT", em.i64_add(em.i64_add(a_t_base, em.i64_mul(r64, Dk, "aro"), "arb"), c64, "ari"), in_atom, "da"), em.tg_load_f32(sm_s, Dk, cc64, "dsv"), "df"),)
                (c_acc,) = em.emit_for_loop(0, Dk, 1, _dc, carried=(("acc", "float", _F32_ZERO),), pfx="dc")
                _row_finish(rr64, em.f32_sel(is_first, _F32_ZERO, c_acc, "dtv"), s_t_base, "md")
            em.emit_for_loop("%lane", Dk, 32, _s_dense, pfx="dr")
        em.barrier()
        em.emit_for_loop("%lane", Dk, 32, lambda cr, _: em.tg_store_f32(sm_s, Dk, (cr64 := em.zext32(cr, "cr64")), em.tg_load_f32(sm_n, Dk, cr64, "cnv"), "csp"), pfx="cp")
        em.barrier()

    em.emit_for_loop(0, L, 1, _time_step, pfx="t", done_lbl=ret_blk)
    return em.finish_kernel(dyn_args, ret_blk)


# ---------------------------------------------------------------------------
def _gather_token(em: _AirFuncEmitter, spec: IndexGatherSpec, token: str, tag: str, *, query: str | None = None) -> str:
    """Resolve a logical position for staging, applying self visibility only at score time."""
    ctx = em.i32_cmp("ult", token, "%ctx_len", tag + "ctx")
    slot = em.i32_sel(ctx, token, 0, tag + "slot")
    idx = em.i64_offset("%ctx_base", slot, 1, tag + "offset")
    pos = em.load_g_i32("%" + spec.ctx_idx_name, idx, tag + "pos")
    if spec.k_base:
        pos = em.i32_add(pos, spec.k_base, tag + "base", flags="")
    if spec.ctx_valid_name:
        valid = em.load_g_u8("%" + spec.ctx_valid_name, idx, tag + "valid")
        ok = em.op(tag + "ok", f"icmp ne i8 {valid}, 0")
        pos = em.i32_sel(ok, pos, -1, tag + "masked")
    if spec.has_self_kv:
        local = em.i32_sub(token, "%ctx_len", tag + "local", flags="")
        self_pos = em.i32_add("%q_base", local, tag + "self", flags="")
        if query is not None:
            q_block, q_slot = _emit_udiv_urem_const(em, query, spec.block_size, tag + "qb")
            k_block, k_slot = _emit_udiv_urem_const(em, local, spec.block_size, tag + "kb")
            visible = em.i32_cmp("eq", k_block, q_block, tag + "same")
            mode = spec.topology_id
            if mode:
                if mode == 2:
                    q_slot = _emit_udiv_urem_const(em, q_slot, spec.sub_block_size, tag + "qr")[0]
                    k_slot = _emit_udiv_urem_const(em, k_slot, spec.sub_block_size, tag + "kr")[0]
                visible = em.i1_and(visible, em.i32_cmp("ule", k_slot, q_slot, tag + "past"), tag + "visible")
            self_pos = em.i32_sel(visible, self_pos, -1, tag + "masked_self")
        return em.i32_sel(ctx, pos, self_pos, tag + "token")
    return pos


def emit_attention_cache_tile(
    name: str, operand: str, width: int, tile: int, start: str, workspace: StreamingSoftmaxWorkspace,
    prog: TileMonoidProgram, micro: CodecMicroProgram | None, threads: int, batch_offset: str,
    gather: IndexGatherSpec | None = None,
) -> str:
    """Stage the current columns. Paged head strides count full token rows, including padding."""
    em = _AirFuncEmitter(name)
    tag = operand.lower()
    em.cur_block = "do_qk" if operand == "K" else "sync_rc"
    ind, meta = prog.indirect_domain, dict(prog.metadata)
    dual = prog.dual_view_kv if micro is None else None
    pitch = max(prog.attention_dims) if dual else width
    cache = f"@_fa_cache_{name}"
    capacity = workspace.cache_elements

    def source_token(row: str) -> str:
        token = em.i32_add("%k0", row, tag + "tok")
        if gather is None:
            return token
        pos = _gather_token(em, gather, token, tag)
        return em.i32_sel(em.i32_cmp("ult", pos, "%len", tag + "in"), pos, 0, tag + "safe")

    def source_row(token: str) -> str:
        if ind is None or ind.mode != IndirectMode.PAGED_KV:
            logical_width = prog.attention_dims[0] if dual else width
            base = em.op(tag + "base", f"udiv i64 {batch_offset}, {logical_width}")
            return em.i64_offset(base, token, 1, tag + "slot")
        page, off = _emit_udiv_urem_const(em, token, ind.page_size, tag + "pg")
        idx = em.i64_offset("%table_base", page, 1, tag + "idx")
        ptr = em.op(tag + "ptr", f"getelementptr inbounds i32, i32 addrspace(1)* %BLOCK_TABLES, i64 {idx}")
        physical = em.op(tag + "phys", f"load i32, i32 addrspace(1)* {ptr}, align 4")
        head_stride = (gather.kv_head_stride if gather else 0) or ind.page_size
        return em.linear_offset_i64([(physical, meta["num_kv_heads"] * head_stride),
                                     ("%kv_head", head_stride), (off, 1)], tag + "slot")

    def store(dst: str, value: str, ty: str = "bfloat", align: int = 2) -> None:
        dp = em.tg_gep(cache, capacity, "bfloat", em.zext32(dst, tag + "dst64"), tag + "dp")
        if ty != "bfloat":
            dp = em.op(tag + "dv", f"bitcast bfloat addrspace(3)* {dp} to {ty} addrspace(3)*")
        em.emit(f"  store {ty} {value}, {ty} addrspace(3)* {dp}, align {align}")

    def key_row(row: str, dual: DualViewPayloadMorphism) -> None:
        token = source_token(row)
        base = em.i64_mul(source_row(token), pitch, "ubase")
        def load(d: str) -> str:
            return em.load_elem_f32("%U", em.i64_offset(base, d), prog.inputs[1].primary_atom, "u")
        inv = None
        if dual.apply_k_norm:
            def square(d: str, acc: tuple[str, ...]) -> tuple[str]:
                x = load(d)
                return (em.f32_fma(acc[0], x, x),)
            def inverse_rms() -> str:
                sq, = em.emit_for_loop("%lane", width, 32, square, carried=(("sq", "float", _F32_ZERO),), pfx="norm")
                total = em.air_f32("simd_sum", sq, attr="#15", pfx="rsq")
                ms = em.f32_mul(total, _f32_llvm_hex(1.0 / width))
                return em.air_f32("fast_rsqrt", em.f32_add(ms, _f32_llvm_hex(dual.norm_eps)), pfx="irms")
            if tile < width:
                # QK accumulates in registers, leaving the score buffer free until the last slice.
                scores = f"@_fa_sms_{name}", workspace.bq * workspace.bkv, em.zext32(row)
                def save_rms() -> None:
                    scale = inverse_rms()
                    em.emit_if("%is_l0", lambda: em.tg_store_f32(*scores, scale), pfx="save_rms")
                em.emit_if(em.i32_cmp("eq", start, 0), save_rms, pfx="first_chunk")
                em.emit("  call void @air.simdgroup.barrier(i32 2, i32 4) #15")
                inv = em.tg_load_f32(*scores)
            else:
                inv = inverse_rms()
        pos = em.op("pos", f"uitofp i32 {token} to float")
        theta = _f32_llvm_hex(-2.0 * math.log2(dual.rope_theta) / width)
        def column(col: str, _: tuple[str, ...]) -> None:
            d = em.i32_add(start, col)
            def unrotated() -> str:
                x = load(d)
                if inv is not None:
                    weight = em.load_elem_f32("%W_K", em.zext32(d), prog.inputs[2].primary_atom, "wk")
                    x = em.f32_mul(em.f32_mul(x, inv), weight)
                return x
            def rotate() -> str:
                if dual.rope_layout == "half":
                    _, pi = _emit_udiv_urem_const(em, d, width // 2, "kp")
                    d0, d1 = pi, em.i32_add(pi, width // 2)
                else:
                    pi = em.i32_lshr(d, 1)
                    d0 = em.i32_shl(pi, 1)
                    d1 = em.i32_add(d0, 1)
                pair = _dual_key_pair(em, dual, prog.inputs[2].primary_atom, em.zext32(d0), em.zext32(d1),
                                      load(d0), load(d1), inv, pos, pi, theta, 0)
                return em.f32_sel(em.i32_cmp("eq", d, d0), *pair)
            if not dual.apply_k_rope or width < 2:
                key = unrotated()
            elif width % 2:
                key = em.emit_if_val(em.i32_cmp("ult", d, width - 1), rotate, unrotated(), pfx="paired")
            else:
                key = rotate()
            store(em.i32_add(em.i32_mul(row, tile), col), em.op("key", f"fptrunc float {key} to bfloat"))
        em.emit_for_loop("%lane", "%dk_len", 32, column, pfx="kcol")

    def decode(i: str, codec: CodecMicroProgram) -> None:
        row, local_block = _emit_udiv_urem_const(em, i, blocks, tag + "rc")
        slot = source_row(source_token(row))
        block = em.i32_add(em.i32_lshr(start, 6, tag + "start"), local_block, tag + "block")
        row_blocks = math.ceil(width / 64)
        def unpack() -> None:
            block64 = em.zext32(block, tag + "block64")
            addr = em.i64_add(em.i64_mul(slot, row_blocks, tag + "base"), block64, tag + "addr")
            pair = _splice_codec_air_decode_block(em, codec, operand + "_", addr, block64, tag + "decode")
            col = em.i32_add(em.i32_mul(local_block, 64, tag + "blk"), em.i32_mul("%lane", 2, tag + "pair"), tag + "off")
            if tile < 64:
                col = em.i32_sub(col, em.i32_and(start, 63, tag + "skip"), tag + "local", flags="")
            def publish() -> None:
                value = "undef"
                for j, x in enumerate(pair):
                    bf = em.op(tag + "bf", f"fptrunc float {x} to bfloat")
                    value = em.op(tag + "pair", f"insertelement <2 x bfloat> {value}, bfloat {bf}, i32 {j}")
                store(em.i32_add(em.i32_mul(row, tile, tag + "row"), col, tag + "dst"), value, "<2 x bfloat>", 4)
            em.emit_if(em.i32_cmp("ult", col, tile, tag + "active"), publish, pfx=tag + "publish")
        live = em.i32_cmp("ult", block, row_blocks, tag + "live") if row_blocks % blocks else "true"
        em.emit_if(live, unpack, pfx=tag + "unpack")

    def copy(i: str, _: tuple[str, ...]) -> None:
        row, local = _emit_udiv_urem_const(em, i, tile // vec, tag + "rc")
        col = em.i32_add(start, em.i32_mul(local, vec, tag + "local"), tag + "col")
        def publish() -> None:
            slot = source_row(source_token(row))
            src = em.i64_offset(em.i64_mul(slot, pitch, tag + "base"), col, 1, tag + "src")
            buf = "U" if dual else operand
            ptr = em.op(tag + "srcp", f"getelementptr inbounds bfloat, bfloat addrspace(1)* %{buf}, i64 {src}")
            ty = "bfloat" if vec == 1 else f"<{vec} x bfloat>"
            if vec > 1:
                ptr = em.op(tag + "vecp", f"bitcast bfloat addrspace(1)* {ptr} to {ty} addrspace(1)*")
            val = em.op(tag + "vec", f"load {ty}, {ty} addrspace(1)* {ptr}, align {2 * vec}")
            store(em.i32_mul(i, vec, tag + "dst"), val, ty, 2 * vec)
        em.emit_if(em.i32_cmp("ult", col, width, tag + "valid") if width % tile else "true", publish, pfx=tag + "active")

    if dual and operand == "K":
        em.emit_for_loop("%sg", "%k_len", threads // 32, lambda row, _: key_row(row, dual), pfx="krow")
    elif micro:
        blocks = math.ceil(tile / 64)
        em.emit_for_loop("%sg", em.i32_mul("%k_len", blocks, tag + "count"), threads // 32,
                         lambda i, _: decode(i, micro), pfx=tag + "decode")
    else:
        vec = math.gcd(8, pitch, width, tile)
        em.emit_for_loop("%tid", em.i32_mul("%k_len", tile // vec, tag + "count"), threads, copy, pfx=tag + "copy")
    # V shares the row-state publication barrier in the caller.
    if operand == "K":
        em.barrier()
    em.emit(f"  %{tag}_i8 = bitcast [{capacity} x bfloat] addrspace(3)* {cache} to i8 addrspace(3)*")
    return "\n".join(em.lines)


def _lower_indirect_paged_kv_kernel(
    prog: TileMonoidProgram, kernel_name: str, plan: CanonicalEpiloguePlan | None, *, kv_micro: CodecMicroProgram | None = None, tile_plan: ParetoTilePlan | None = None,
    is_split_stage1: bool = False,
) -> tuple[AirKernelSpec, str]:
    ind = prog.indirect_domain
    if ind is None or ind.mode != IndirectMode.PAGED_KV:
        raise ValueError(f"Expected IndirectTileDomain(mode='paged_kv'), got {ind!r}")
    qk_node, pv_node, score_map = _extract_attn_contracts(prog, "paged_kv")
    meta = dict(prog.metadata)
    if prog.dual_view_kv is not None and kv_micro is None:
        return _lower_c1_online_softmax_dual_view_kernel(prog, kernel_name, plan, tile_plan=tile_plan)
    gather = getattr(prog.source_contract, "index_gather", None) or meta.get("index_gather")
    Q_len, P = prog.m, ind.page_size
    D_k, D_v = int(meta.get("D_k", qk_node.k)), int(meta.get("D_v", pv_node.n))
    save_lse = _save_lse_flag(prog)

    q_atom, k_atom, v_atom, o_atom = qk_node.lhs.primary_atom, qk_node.rhs.primary_atom, pv_node.rhs.primary_atom, _out_atom(prog)
    splits = prog.fold.split_factor if is_split_stage1 else 1
    axes = [("q_idx", Q_len)]
    rows = [("%bh_idx", splits * Q_len)]
    o_name, lse_name = "O", "LSE"
    if is_split_stage1:
        axes.append(("split_idx", splits))
        rows.append(("%split_idx", Q_len))
        o_name, lse_name = "PARTIAL_O", "PARTIAL_LSE"
        o_atom, save_lse = TensorAtom.FP32, True
    axes.append(("bh_idx", prog.batch))
    rows.append(("%q_idx", 1))
    kv_args = ([*_codec_air_dyn_args(kv_micro, "K_"), *_codec_air_dyn_args(kv_micro, "V_")] if kv_micro is not None
               else [("buf_r", _atom_llvm_ty(k_atom)[1], "K_CACHE"), ("buf_r", _atom_llvm_ty(v_atom)[1], "V_CACHE")])
    dyn_l: list[tuple[str, str, str]] = [("buf_r", _atom_llvm_ty(q_atom)[1], "Q"), *kv_args, ("buf_r", "i32", "BLOCK_TABLES"), ("buf_r", "i32", "SEQ_LENS"), *_paged_gather_args(gather), ("buf_w", _atom_llvm_ty(o_atom)[1], o_name)]
    if save_lse:
        dyn_l.append(("buf_w", "float", lse_name))
    dyn_args = tuple(dyn_l + [("lane", "", "lane"), (f"group_u{len(axes)}", "", "group")])

    em = _AirFuncEmitter(kernel_name)
    ret_blk = em.extract_group_and_guard(len(axes), tuple(axes), do_pfx="do_q")
    k_start, k_end, pt_b_base, hkv_idx, Hkv = _paged_query_bounds(em, prog, "%bh_idx", gather)
    q_base = em.linear_offset_i64([("%bh_idx", Q_len * D_k), ("%q_idx", D_k)], "qb")
    o_base = em.linear_offset_i64([(idx, stride * D_v) for idx, stride in rows], "ob")
    m_slot, l_slot = em.alloca_f32(_NEG_SENTINEL_F32, "m_slot"), em.alloca_f32(_F32_ZERO, "l_slot")
    dk_b, dv_b, l2, l21, o_slots, oa, ob, klut, vlut = _init_kv_attn_state(em, kv_micro, D_k, D_v, tile_plan, "pg")
    k_str, v_str = (dk_b, dv_b) if kv_micro is not None else (D_k, D_v)

    def _accumulate(slot64: str) -> None:
        m_new, l_new = _emit_kv_attn_token_step(
            em, m_cur=em.load_slot(m_slot, "pmo"), l_cur=em.load_slot(l_slot, "plo"),
            q_base=q_base, q_atom=q_atom, k_buf="%K_CACHE", v_buf="%V_CACHE",
            k_row=em.i64_mul(slot64, k_str, "pkr"), v_row=em.i64_mul(slot64, v_str, "pvr"),
            k_atom=k_atom, v_atom=v_atom, d_k=D_k, d_v=D_v, score_map=score_map, kv_micro=kv_micro,
            dk_blocks=dk_b, dv_blocks=dv_b, lane2=l2, lane2_1=l21, o_slots=o_slots, o_slots_a=oa, o_slots_b=ob,
            k_tg_lut=klut, v_tg_lut=vlut, pfx="pg",
        )
        em.store_slot(m_slot, m_new); em.store_slot(l_slot, l_new)

    if gather:
        start, stop = _paged_gather_range(em, gather, int(meta.get("max_seq_len", prog.k)), Q_len, splits, "%split_idx")

        def _gather_step(slot: str, _: tuple[str, ...]) -> None:
            pos, valid = _paged_gather_position(em, gather, slot, k_start, k_end, meta.get("causal", True))
            def _load() -> None:
                _accumulate(_paged_simt_slot(em, ind, pos, pt_b_base, hkv_idx, Hkv, gather))
            em.emit_if(valid, _load, pfx="visible")

        em.emit_for_loop(start, stop, 1, _gather_step, pfx="gather")
    else:
        pg_start = "0" if k_start == "0" else _emit_udiv_urem_const(em, k_start, P, "pgs")[0]
        pg_has = em.i32_cmp("ugt", k_end, k_start, "pghas")
        pg_last, _ = _emit_udiv_urem_const(em, em.i32_sel(pg_has, em.i32_sub(k_end, 1, "kem1", flags=""), 0, "kes"), P, "pgl")
        pg_end = em.i32_sel(pg_has, em.i32_add(pg_last, 1, "pgp1"), pg_start, "pgend")

        if is_split_stage1:
            pages = em.i32_sub(pg_end, pg_start, "pages")
            def boundary(idx: str) -> str:
                count = _emit_udiv_urem_const(em, em.i32_mul(pages, idx, "pgmul"), splits, "pgdiv")[0]
                return em.i32_add(pg_start, count, "pgbound")
            pg_start, pg_end = boundary("%split_idx"), boundary(em.i32_add("%split_idx", 1, "nextsplit"))

        def _page_step(pg_phi: str, _: tuple[str, ...]) -> None:
            phys_pg = em.load_uniform_g_i32("%BLOCK_TABLES", em.i64_offset(pt_b_base, pg_phi, 1, "pti"), ind.page_table_buf or "", "physpg")
            pg_kbase, slot_pg_base = em.i32_mul(pg_phi, P, "pgkb"), em.linear_offset_i64([(phys_pg, Hkv * P), (hkv_idx, P)], "spgb")
            def _slot_step(po_phi: str, __: tuple[str, ...]) -> None:
                k_pos = em.i32_add(pg_kbase, po_phi, "kpos")
                k_valid = em.i32_cmp("ult", k_pos, k_end, "klt")
                if k_start != "0":
                    k_valid = em.i1_and(em.i32_cmp("uge", k_pos, k_start, "kge"), k_valid, "kval")
                def _do_slot() -> None:
                    slot64 = em.i64_add(slot_pg_base, em.zext32(po_phi, "po64"), "slot64")
                    _accumulate(slot64)
                em.emit_if(k_valid, _do_slot, pfx="po")
            em.emit_for_loop(0, P, 1, _slot_step, pfx="po")

        em.emit_for_loop(pg_start, pg_end, 1, _page_step, pfx="pg")
    _emit_softmax_finalize(em, em.load_slot(m_slot, "mfin"), em.load_slot(l_slot, "lfin"), f"%{o_name}", o_base, o_atom, D_v, save_lse, f"%{lse_name}", lambda: em.linear_offset_i64(rows, "plsei"), ret_blk, plan, o_slots=None if kv_micro is not None else o_slots, o_slots_ab=(oa, ob, dv_b, l2, l21) if kv_micro is not None else None, pfx="post")
    return em.finish_kernel(dyn_args, ret_blk)


def _lower_indirect_ragged_ep_kernel(prog: TileMonoidProgram, kernel_name: str, plan: CanonicalEpiloguePlan) -> tuple[AirKernelSpec, str]:
    ind = prog.indirect_domain
    if ind is None or ind.mode != IndirectMode.RAGGED_EP:
        raise ValueError(f"Expected IndirectTileDomain(mode='ragged_ep'), got {ind!r}")
    meta = dict(prog.metadata)
    T, H = int(meta.get("max_tokens", prog.m)), int(meta.get("hidden_dim", prog.n))
    R, K_top = int(meta.get("num_ranks", ind.group_count)), int(meta.get("top_k", 1))
    total_routed = int(meta.get("total_routed", T * K_top))
    x_atom = prog.inputs[0].primary_atom if prog.inputs else TensorAtom.BF16
    o_atom = _out_atom(prog, x_atom)
    x_dty, o_dty = _atom_llvm_ty(x_atom)[1], _atom_llvm_ty(o_atom)[1]
    is_disp = ind.direction is IndirectDirection.DISPATCH

    em = _AirFuncEmitter(kernel_name)
    dyn_args = ((("buf_r", x_dty, "X"), ("buf_r", "i32", "RANK_OFFSETS"), ("buf_r", "i32", "DISPATCH_IDX")) if is_disp
                else (("buf_r", x_dty, "X_ROUTED"), ("buf_r", "i32", "COMBINE_IDX"), ("buf_r", "float", "WEIGHTS"))) + (("buf_w", o_dty, "Y"), ("lane", "", "lane"), ("group_u2", "", "group"))
    g1_nm, g1_lim = ("r_idx", R) if is_disp else ("t_idx", T)
    em.emit(f"  %h_blk = extractelement <2 x i32> %group, i64 0\n  %{g1_nm} = extractelement <2 x i32> %group, i64 1\n  %h_idx = add nuw i32 {em.i32_shl('%h_blk', 5, 'hb')}, %lane")
    do_blk, ret_blk = em.lbl("do_ep"), em.lbl("ret")
    em.cbr(em.i1_and(em.i32_cmp("ult", "%h_idx", H, "hok"), em.i32_cmp("ult", f"%{g1_nm}", g1_lim, "g1ok"), "epok"), do_blk, ret_blk)
    em.label(do_blk)
    h64 = em.zext32("%h_idx", "h64")

    if is_disp:
        r64 = em.zext32("%r_idx", "r64")
        s_start = em.load_uniform_g_i32("%RANK_OFFSETS", r64, ind.ragged_extent.offsets_buf, "sstart")
        s_end = em.load_uniform_g_i32("%RANK_OFFSETS", em.i64_add(r64, 1, "rp1"), ind.ragged_extent.offsets_buf, "send")
        def _disp_step(s_phi: str, _: tuple[str, ...]) -> None:
            s64 = em.zext32(s_phi, "s64")
            src_tok = em.load_g_i32("%DISPATCH_IDX", s64, "srctok")
            def _copy() -> None:
                xv = _emit_fused_epilogue_f32(em, em.load_elem_f32("%X", em.i64_add(em.i64_mul(em.zext32(src_tok, "src64"), H, "xro"), h64, "xi"), x_atom, "dx"), plan, pfx="dep")
                em.store_elem_f32("%Y", em.i64_add(em.i64_mul(s64, H, "yro"), h64, "yi"), xv, o_atom, "dy")
            em.emit_if(em.i32_cmp("ult", src_tok, T, "tokok"), _copy, pfx="cp")
        em.emit_for_loop(s_start, s_end, 1, _disp_step, pfx="s", done_lbl=ret_blk)
        return em.finish_kernel(dyn_args, ret_blk)

    tk_base, acc_slot = em.linear_offset_i64([("%t_idx", K_top)], "tkb"), em.alloca_f32(_F32_ZERO, "acc_slot")
    def _comb_step(k_phi: str, _: tuple[str, ...]) -> None:
        ci = em.i64_add(tk_base, em.zext32(k_phi, "k64"), "ci")
        slot = em.load_g_i32("%COMBINE_IDX", ci, "slot")
        def _add() -> None:
            wv, xv = em.load_elem_f32("%WEIGHTS", ci, TensorAtom.FP32, "wv"), em.load_elem_f32("%X_ROUTED", em.i64_add(em.i64_mul(em.zext32(slot, "sl64"), H, "xro"), h64, "xi"), x_atom, "cx")
            em.store_slot(acc_slot, em.f32_fma(em.load_slot(acc_slot, "ac"), wv, xv, "acn"))
        em.emit_if(em.i32_cmp("ult", slot, total_routed, "slok"), _add, pfx="ka")
    em.emit_for_loop(0, K_top, 1, _comb_step, pfx="k")
    em.store_elem_f32("%Y", em.linear_offset_i64([("%t_idx", H), ("%h_idx", 1)], "yi"), _emit_fused_epilogue_f32(em, em.load_slot(acc_slot, "finv"), plan, pfx="cep"), o_atom, "cy")
    em.br(ret_blk)
    return em.finish_kernel(dyn_args, ret_blk)


# ---------------------------------------------------------------------------
# 5d. 2-Stage Split-Reduction Lowerers (Split-K GEMM, Split-KV FlashDecoding, Split-Vocab LSE)
# ---------------------------------------------------------------------------


def _lower_split_c1_softmax_stage2_kernel(prog: TileMonoidProgram, kernel_name: str, plan: CanonicalEpiloguePlan) -> tuple[AirKernelSpec, str]:
    meta = dict(prog.metadata)
    B, Q_len, D_v = int(prog.batch), int(prog.m), int(meta.get("D_v", prog.n))
    splits = max(1, int(meta.get("split_factor", prog.fold.domain_extent)))
    save_lse, o_atom = _save_lse_flag(prog), _out_atom(prog)
    dyn_l: list[tuple[str, str, str]] = [("buf_r", "float", "PARTIAL_O"), ("buf_r", "float", "PARTIAL_LSE"), ("buf_w", _atom_llvm_ty(o_atom)[1], "O")]
    if save_lse:
        dyn_l.append(("buf_w", "float", "LSE"))
    dyn_args = tuple(dyn_l + [("lane", "", "lane"), ("group_u2", "", "group")])

    em = _AirFuncEmitter(kernel_name)
    ret_blk = em.extract_group_and_guard(2, (("q_idx", Q_len), ("b_idx", B)), do_pfx="do_q")
    po_b_base, pl_b_base, o_base = em.linear_offset_i64([("%b_idx", splits * Q_len * D_v), ("%q_idx", D_v)], "pob"), em.linear_offset_i64([("%b_idx", splits * Q_len), ("%q_idx", 1)], "plb"), em.linear_offset_i64([("%b_idx", Q_len * D_v), ("%q_idx", D_v)], "ob")
    o_slots = em.alloc_f32_slots((D_v + 31) // 32, "o_reg")

    def _s_step(s_phi: str, carried: tuple[str, ...]) -> tuple[str, str]:
        m_cur, l_cur = carried
        s64 = em.zext32(s_phi, "s64")
        lse_s = em.load_elem_f32("%PARTIAL_LSE", em.i64_add(pl_b_base, em.i64_mul(s64, Q_len, "plo"), "pli"), TensorAtom.FP32, "lses")
        def _combine() -> tuple[str, str]:
            m_new, l_new, alpha, w_s = _emit_online_softmax_step(em, m_cur, l_cur, lse_s, "cb")
            _emit_pv_strided_accum(em, "%PARTIAL_O", em.i64_add(po_b_base, em.i64_mul(s64, Q_len * D_v, "poso"), "porow"), TensorAtom.FP32, D_v, o_slots, alpha, w_s, "cb")
            return m_new, l_new
        res = em.emit_if_vals(_emit_lse_valid_i1(em, lse_s, "true", "sv"), _combine, (("float", m_cur), ("float", l_cur)), pfx="sg")
        return res[0], res[1]

    m_fin, l_fin = em.emit_for_loop(0, splits, 1, _s_step, carried=(("m", "float", _NEG_SENTINEL_F32), ("l", "float", _F32_ZERO)), pfx="s")
    _emit_softmax_finalize(em, m_fin, l_fin, "%O", o_base, o_atom, D_v, save_lse, "%LSE", lambda: em.linear_offset_i64([("%b_idx", Q_len), ("%q_idx", 1)], "lsei"), ret_blk, plan, o_slots=o_slots, pfx="ost")
    return em.finish_kernel(dyn_args, ret_blk)


def _lower_split_c1_lse_stage1_kernel(prog: TileMonoidProgram, kernel_name: str) -> tuple[AirKernelSpec, str]:
    contracts, maps = _find_nodes(prog.fold)
    meta = dict(prog.metadata)
    B, M, dom_n = int(prog.batch), int(prog.m), int(prog.fold.domain_extent)
    splits = max(1, int(meta.get("split_factor", prog.selected_plan.split_factor if prog.selected_plan is not None else prog.fold.split_factor)))
    em = _AirFuncEmitter(kernel_name)
    ret_blk = em.extract_group_and_guard(3, (("m_idx", M), ("s_idx", splits), ("b_idx", B)), do_pfx="do_row")
    dyn_args, x_atom, base = _lse_args_and_base(em, prog, contracts, M, dom_n, "PARTIAL_LSE", 3)
    v_start, v_end = _emit_split_chunk_bounds(em, "%s_idx", max(1, int(meta.get("split_chunk", math.ceil(dom_n / splits)))), dom_n, "v")
    pl_idx = em.linear_offset_i64([("%b_idx", splits * M), ("%s_idx", M), ("%m_idx", 1)], "pli")
    _emit_c1_lse_fold_and_store(em, em.i32_add(v_start, "%lane", "j_init"), v_end, lambda j: _emit_lse_leaf_from_fold(em, j, contracts, maps, base, x_atom, "slse"), "%PARTIAL_LSE", pl_idx, ret_blk, "slse")
    return em.finish_kernel(dyn_args, ret_blk)


def _lower_split_c1_lse_stage2_kernel(prog: TileMonoidProgram, kernel_name: str) -> tuple[AirKernelSpec, str]:
    B, M = int(prog.batch), int(prog.m)
    splits = max(1, int(dict(prog.metadata).get("split_factor", prog.fold.domain_extent)))
    dyn_args = (("buf_r", "float", "PARTIAL_LSE"), ("buf_w", "float", "LSE"), ("lane", "", "lane"), ("group_u2", "", "group"))
    em = _AirFuncEmitter(kernel_name)
    ret_blk = em.extract_group_and_guard(2, (("m_idx", M), ("b_idx", B)), do_pfx="do_row")
    pl_base, row_flat = em.linear_offset_i64([("%b_idx", splits * M), ("%m_idx", 1)], "plb"), em.linear_offset_i64([("%b_idx", M), ("%m_idx", 1)], "rflat")
    _emit_c1_lse_fold_and_store(em, "%lane", splits, lambda s: (em.load_elem_f32("%PARTIAL_LSE", em.i64_offset(pl_base, s, M, "pidx"), TensorAtom.FP32, "pe"), "true"), "%LSE", row_flat, ret_blk, "s2lse")
    return em.finish_kernel(dyn_args, ret_blk)


# ---------------------------------------------------------------------------
# 6. SIMT Primitives (RMSNorm fwd/bwd, Pointwise, RoPE, ReprConvert, RecurrentCarry)
# ---------------------------------------------------------------------------


def _emit_block_quant_pair(em: _AirFuncEmitter, v0: str, v1: str, qmax: float, s_buf: str, s_idx64: str, pfx: str = "bq") -> tuple[str, str]:
    ml = em.air_fmax(em.air_f32("fast_fabs", v0, pfx=f"{pfx}_a0"), em.air_f32("fast_fabs", v1, pfx=f"{pfx}_a1"), f"{pfx}_ml")
    sc = em.f32_mul(em.air_fmax(em.air_f32("simd_max", ml, attr="#15", pfx=f"{pfx}_mb"), _EPS_SAFE_F32, f"{pfx}_ms"), _f32_llvm_hex(1.0 / qmax), f"{pfx}_sc")
    inv_s = em.f32_div(_F32_ONE, sc, f"{pfx}_is")
    em.emit_if(em.i32_cmp("eq", "%lane", 0, f"{pfx}_l0"), lambda: em.store_elem_f32(s_buf, s_idx64, sc, TensorAtom.FP32, f"{pfx}_st"), pfx=f"{pfx}_s")
    return em.f32_mul(v0, inv_s, f"{pfx}_q0"), em.f32_mul(v1, inv_s, f"{pfx}_q1")


def _rms_norm_common_meta(prog: TileMonoidProgram, tile_plan: ParetoTilePlan | None, label: str) -> tuple[int, int, int, int, int, float, bool]:
    if tile_plan is None or int(tile_plan.num_subgroups) <= 0:
        raise ValueError(f"{label} kernel ({prog.name!r}) requires a solved ParetoTilePlan with num_subgroups > 0")
    nsg = int(tile_plan.num_subgroups)
    B, R, D = max(1, int(prog.batch)), max(1, int(prog.m)), max(1, int(prog.n))
    meta, ep_p = dict(prog.metadata), dict(prog.epilogue.params)
    raw_eps = meta.get("eps", ep_p.get("eps", 1e-6))
    return nsg, nsg * 32, B, R, D, float(1e-6 if raw_eps is None else raw_eps), bool(meta.get("gemma_offset", ep_p.get("gemma_offset", False)))


def _parse_streaming_ext_meta(meta: Mapping[str, Any], dim: int, label: str) -> tuple[tuple[int, int], int]:
    del dim, label
    raw_rp = meta.get("radix_pack", (1, 1))
    rp = (int(raw_rp[0]), int(raw_rp[1])) if isinstance(raw_rp, (tuple, list)) and len(raw_rp) == 2 else (1, 1)
    k_hi = max(0, int(meta.get("outlier_split_k", 0) or 0))
    return rp, k_hi


def _parse_skip_deadzone_meta(meta: Mapping[str, Any], cols: int) -> tuple[float, int, int]:
    dz_thr = max(0.0, float(meta.get("deadzone_thresh", 0.0) or 0.0))
    smb = max(0, int(meta.get("skip_mask_block", 0) or 0))
    if smb > 0 and ((smb & (smb - 1)) != 0 or smb < 16 or (cols % smb) != 0):
        raise ValueError(f"skip_mask_block={smb} must be a power of 2 >= 16 dividing cols={cols}")
    bm = max(1, int(meta.get("skip_mask_bm", 32) or 32))
    if (bm & (bm - 1)) != 0:
        raise ValueError(f"skip_mask_bm={bm} must be a power of 2")
    return dz_thr, smb, bm


def _emit_deadzone_f32(em: _AirFuncEmitter, v: str, deadzone_thresh: float, pfx: str) -> str:
    if deadzone_thresh <= 0.0:
        return v
    av = em.air_f32("fast_fabs", v, pfx=f"{pfx}_a")
    keep = em.f32_cmp("ogt", av, _f32_llvm_hex(deadzone_thresh), f"{pfx}_k")
    return em.f32_sel(keep, v, _F32_ZERO, f"{pfx}_z")


def _emit_km_row_offset(em: _AirFuncEmitter, flat_row: str, k_span: int, skip_mask_block: int, skip_mask_bm: int, pfx: str) -> str:
    if skip_mask_block <= 0:
        return ""
    n_u32 = max(1, ((k_span // skip_mask_block) + 63) // 64) * 2
    m_tile = em.i32_lshr(flat_row, skip_mask_bm.bit_length() - 1, f"{pfx}_mt") if skip_mask_bm > 1 else flat_row
    return em.linear_offset_i64([(m_tile, n_u32)], f"{pfx}_mr")


def _emit_warp_skip_mask_or(
    em: _AirFuncEmitter, *, col: str, active_i1: str, km_row64: str, k_span: int, skip_mask_block: int, pfx: str,
) -> None:
    if skip_mask_block <= 0:
        return
    sh_blk = skip_mask_block.bit_length() - 1
    n_u32_used = max(1, ((k_span // skip_mask_block) + 31) // 32)
    k_blk = em.i32_lshr(col, sh_blk, f"{pfx}_kb")
    b_idx = em.op(f"{pfx}_bi", f"and i32 {k_blk}, 31")
    my_bit = em.op(f"{pfx}_mb", f"select i1 {active_i1}, i32 {em.op(f'{pfx}_bt', f'shl i32 1, {b_idx}')}, i32 0")
    is_l0 = em.i32_cmp("eq", "%lane", 0, f"{pfx}_l0")
    if n_u32_used == 1:
        m0 = em.op(f"{pfx}_m0", f"call i32 @air.simd_or.u.i32(i32 {my_bit}) #15")
        do0 = em.op(f"{pfx}_d0", f"and i1 {is_l0}, {em.i32_cmp('ne', m0, 0, f'{pfx}_nz0')}")
        def _or_single() -> None:
            p0 = em.op(f"{pfx}_p0", f"getelementptr inbounds i32, i32 addrspace(1)* %K_MASK, i64 {km_row64}")
            em.op(f"{pfx}_r0", f"call i32 @air.atomic.global.or.u.i32(i32 addrspace(1)* nocapture {p0}, i32 {m0}, i32 0, i32 2, i1 true) #9")
        em.emit_if(do0, _or_single, pfx=f"{pfx}_a0")
        return
    w_idx = em.i32_lshr(k_blk, 5, f"{pfx}_wi")
    w0 = em.op(f"{pfx}_w0", f"call i32 @air.simd_shuffle.i32(i32 {w_idx}, i16 0) #15")
    same_w = em.i32_cmp("eq", w_idx, w0, f"{pfx}_sw")
    m0 = em.op(f"{pfx}_m0", f"call i32 @air.simd_or.u.i32(i32 {em.op(f'{pfx}_b0i', f'select i1 {same_w}, i32 {my_bit}, i32 0')}) #15")
    m1 = em.op(f"{pfx}_m1", f"call i32 @air.simd_or.u.i32(i32 {em.op(f'{pfx}_b1i', f'select i1 {same_w}, i32 0, i32 {my_bit}')}) #15")
    do0 = em.op(f"{pfx}_d0", f"and i1 {is_l0}, {em.i32_cmp('ne', m0, 0, f'{pfx}_nz0')}")
    def _or0() -> None:
        p0 = em.op(f"{pfx}_p0", f"getelementptr inbounds i32, i32 addrspace(1)* %K_MASK, i64 {em.i64_offset(km_row64, w0, 1, f'{pfx}_o0')}")
        em.op(f"{pfx}_r0", f"call i32 @air.atomic.global.or.u.i32(i32 addrspace(1)* nocapture {p0}, i32 {m0}, i32 0, i32 2, i1 true) #9")
    em.emit_if(do0, _or0, pfx=f"{pfx}_a0")
    do1 = em.op(f"{pfx}_d1", f"and i1 {is_l0}, {em.i32_cmp('ne', m1, 0, f'{pfx}_nz1')}")
    def _or1() -> None:
        w1 = em.i32_add(w0, 1, f"{pfx}_w1")
        p1 = em.op(f"{pfx}_p1", f"getelementptr inbounds i32, i32 addrspace(1)* %K_MASK, i64 {em.i64_offset(km_row64, w1, 1, f'{pfx}_o1')}")
        em.op(f"{pfx}_r1", f"call i32 @air.atomic.global.or.u.i32(i32 addrspace(1)* nocapture {p1}, i32 {m1}, i32 0, i32 2, i1 true) #9")
    em.emit_if(do1, _or1, pfx=f"{pfx}_a1")


def _load_bf16_pair_f32(em: _AirFuncEmitter, buf: str, idx64: str, pfx: str, *, coherent: bool = False) -> tuple[str, str]:
    xp = em.op(f"{pfx}_p", f"getelementptr inbounds bfloat, bfloat addrspace(1)* {buf}, i64 {idx64}")
    if coherent:
        p32 = em.op(f"{pfx}_p32", f"bitcast bfloat addrspace(1)* {xp} to i32 addrspace(1)*")
        v32 = em.op(f"{pfx}_v32", f"call i32 @air.load.system_coherent.volatile.i32.p1i32(i32 addrspace(1)* noundef align 4 {p32}) #9")
        xv = em.op(f"{pfx}_v", f"bitcast i32 {v32} to <2 x bfloat>")
    else:
        xv = em.op(f"{pfx}_v", f"load <2 x bfloat>, <2 x bfloat> addrspace(1)* {em.op(f'{pfx}_vp', f'bitcast bfloat addrspace(1)* {xp} to <2 x bfloat> addrspace(1)*')}, align 4")
    return (
        em.op(f"{pfx}_f0", f"fpext bfloat {em.op(f'{pfx}_b0', f'extractelement <2 x bfloat> {xv}, i64 0')} to float"),
        em.op(f"{pfx}_f1", f"fpext bfloat {em.op(f'{pfx}_b1', f'extractelement <2 x bfloat> {xv}, i64 1')} to float"),
    )


def _load_bf16_elem_f32_coh(em: _AirFuncEmitter, buf: str, idx64: str, pfx: str) -> str:
    xp = em.op(f"{pfx}_p", f"getelementptr inbounds bfloat, bfloat addrspace(1)* {buf}, i64 {idx64}")
    p16 = em.op(f"{pfx}_p16", f"bitcast bfloat addrspace(1)* {xp} to i16 addrspace(1)*")
    v16 = em.op(f"{pfx}_v16", f"call i16 @air.load.system_coherent.volatile.i16.p1i16(i16 addrspace(1)* noundef align 2 {p16}) #9")
    bf = em.op(f"{pfx}_bf", f"bitcast i16 {v16} to bfloat")
    return em.op(f"{pfx}_f", f"fpext bfloat {bf} to float")


def _emit_va_deref_bf16(em: _AirFuncEmitter, va_buf: str = "%X", out_ptr: str = "%X_raw") -> None:
    em.emit(
        f"  %xva_p32 = bitcast i64 addrspace(1)* {va_buf} to i32 addrspace(1)*\n"
        f"  %xva_lo = call i32 @air.load.system_coherent.volatile.i32.p1i32(i32 addrspace(1)* noundef align 4 %xva_p32) #9\n"
        f"  %xva_hip = getelementptr inbounds i32, i32 addrspace(1)* %xva_p32, i64 1\n"
        f"  %xva_hi = call i32 @air.load.system_coherent.volatile.i32.p1i32(i32 addrspace(1)* noundef align 4 %xva_hip) #9\n"
        f"  %xva_lo64 = zext i32 %xva_lo to i64\n"
        f"  %xva_hi64 = zext i32 %xva_hi to i64\n"
        f"  %xva_hish = shl nuw i64 %xva_hi64, 32\n"
        f"  %xva_u64 = or i64 %xva_lo64, %xva_hish\n"
        f"  {out_ptr} = inttoptr i64 %xva_u64 to bfloat addrspace(1)*"
    )


def _emit_store_pair_opt(
    em: _AirFuncEmitter, c0: str, c1: str, z0: str, z1: str, ok0: str | None, ok1: str | None,
    store_fn: Callable[[str, str, str], None], pfx: str,
) -> None:
    if ok0 is None:
        store_fn(c0, z0, f"{pfx}0")
        store_fn(c1, z1, f"{pfx}1")
    else:
        assert ok1 is not None
        em.emit_if(ok0, lambda: store_fn(c0, z0, f"{pfx}0"), pfx=f"{pfx}_g0")
        em.emit_if(ok1, lambda: store_fn(c1, z1, f"{pfx}1"), pfx=f"{pfx}_g1")


def _row_fwht(em, a, b, signed, inverse):
    ir, a, b = _emit_fwht64_ssa(a, b, "%lane", em.ssa("rowfw")[1:], apply_sign=signed and not inverse)
    em.emit_block(ir)
    if inverse and signed:
        return em.f32_mul(a, "%rs0", "ir0"), em.f32_mul(b, "%rs1", "ir1")
    return a, b


def _emit_row_quant_or_fwht_tail(
    em: _AirFuncEmitter, *, cols: int, nsg: int, rbase: str, out_buf: str, scale_buf: str, scale_idx: str,
    sbase: str | None, out_atom: TensorAtom, do_fwht: bool, do_qi8: bool, scale_mode: ScaleGranularity, q_a_max: int,
    outlier_split_k: int, rad_hoist_mask: int | None, use_tg_cache: bool, eval_col: Callable[[str, str], str],
    eval_pair_vec: Callable[[str, str], tuple[str, str]] | None, ret_blk: str, tg_pfx: str,
    deadzone_thresh: float = 0.0, skip_mask_block: int = 0, km_row64: str = "",
    ozaki_cfg: OzakiLayout | None = None,
    rows_tot: int = 0, is_inv_fwht: bool = False,
) -> None:
    """Single composable per-row transform tail (FWHT64, outlier-split, per-row i8/ternary, block64, Ozaki CRT)."""
    t_init, t_step = ("%tid", nsg * 32) if nsg > 1 else ("%lane", 32)
    if outlier_split_k > 0:
        em.emit_for_loop(t_init, outlier_split_k, t_step, lambda k, _: em.store_elem_f32("%O_hi", em.i64_offset(rbase, k, 1, "ohi"), eval_col(k, "oh"), TensorAtom.BF16, "stoh"), pfx="os_hi")
    if ozaki_cfg is not None:
        from .ozaki_cyclotomic import build_ozaki_modulus_plans
        c_p, cols_eff, eff_bk = ozaki_cfg.channels, ozaki_cfg.width, ozaki_cfg.block
        is_cplx_ntt = c_p > 1
        n_blk, oz_rows_tot = cols_eff // eff_bk, rows_tot
        m_prod, mod_plans = build_ozaki_modulus_plans(
            ozaki_cfg.moduli, phase_bits=ozaki_cfg.phase_bits, active_channels=c_p, k_dim=eff_bk)
        q_max_i, eff_unsigned = ozaki_cfg.peak, ozaki_cfg.affine
        q_max_f = float(q_max_i)
        slice_elems = int(oz_rows_tot) * int(cols_eff)
        sm_mx = em.add_tg_array(f"{tg_pfx}_ozmx", nsg, "float") if nsg > 1 else ""
        sm_mn = em.add_tg_array(f"{tg_pfx}_ozmn", nsg, "float") if (nsg > 1 and eff_unsigned) else ""
        sm_sm = em.add_tg_array(f"{tg_pfx}_ozsm", nsg, "float") if (nsg > 1 and eff_unsigned) else ""
        neg_big = _f32_llvm_hex(-1.0e30)
        vec2_ok = (not is_cplx_ntt) and (eval_pair_vec is not None) and ((eff_bk % 2) == 0)
        vec4_ok = (not is_cplx_ntt) and (eval_pair_vec is not None) and ((eff_bk % 4) == 0) and ((slice_elems % 4) == 0)
        def _oz_mod_i8(qi: str, mi: int, m_bar: int, q_bias: int, tag: str) -> str:
            up = em.op(f"{tag}_up", f"add i32 {qi}, {q_bias}")
            bq = em.op(f"{tag}_bq", f"tail call i32 @air.mul_hi.u.i32(i32 {up}, i32 {m_bar}) #11")
            r0 = em.op(f"{tag}_r0", f"sub i32 {up}, {em.op(f'{tag}_qm', f'mul i32 {bq}, {mi}')}")
            rm = em.op(f"{tag}_rm", f"select i1 {em.op(f'{tag}_ge', f'icmp uge i32 {r0}, {mi}')}, i32 {em.op(f'{tag}_r1', f'sub i32 {r0}, {mi}')}, i32 {r0}")
            rc = em.op(f"{tag}_rc", f"select i1 {em.op(f'{tag}_gt', f'icmp ugt i32 {rm}, {mi // 2}')}, i32 {em.op(f'{tag}_sub', f'sub i32 {rm}, {mi}')}, i32 {rm}")
            return em.op(f"{tag}_b8", f"trunc i32 {rc} to i8")
        def _emit_oz_block(b_idx_v: str | None, done_lbl_b: str | None) -> None:
            k0_v = em.op("ozb_k0", f"mul nuw i32 {b_idx_v}, {eff_bk}") if b_idx_v is not None else ""
            sc_idx_b = (
                em.op("ozb_sci", f"add nuw i64 {em.op('ozb_sbm', f'mul nuw i64 {em.zext32(b_idx_v, chr(111)+chr(98)+chr(54)+chr(52))}, {oz_rows_tot}')}, {scale_idx}")
                if b_idx_v is not None else scale_idx
            )
            plane_stride = n_blk * int(oz_rows_tot)
            def _col_g(loc: str, pfx_c: str) -> str:
                return em.i32_add(k0_v, loc, pfx_c) if b_idx_v is not None else loc
            if is_cplx_ntt:
                k0_raw = em.op("ozc_k0", f"mul nuw i32 {b_idx_v}, {eff_bk * c_p}") if b_idx_v is not None else ""
                def read_coordinate(index: str, tag: str) -> str:
                    if cols_eff * c_p == cols:
                        return eval_col(index, tag)
                    return em.emit_if_val(em.i32_cmp("ult", index, cols), lambda: eval_col(index, tag), _F32_ZERO)

                def _oz_p1c(col: str, c: tuple[str, ...]) -> tuple[str, ...]:
                    gc = em.i32_add(k0_raw, col, "ozc_g") if b_idx_v is not None else col
                    v = read_coordinate(gc, "oz1c")
                    return (em.air_fmax(c[0], em.air_f32("fast_fabs", v, pfx="ozac"), "ozmc"),)
                p1_res = em.emit_for_loop(t_init, eff_bk * c_p, t_step, _oz_p1c, carried=(("mx", "float", _F32_ZERO),), pfx="ozp1")
                safe_mx = em.air_fmax(_emit_wg_max_f32(em, p1_res[0], nsg, sm_mx, "ozrmx"), _f32_llvm_hex(1e-12), "oz_smx2")
                inv_sc = em.f32_div(_f32_llvm_hex(q_max_f), safe_mx, "oz_inv")
                rsc_eff = em.f32_mul(em.f32_mul(safe_mx, _f32_llvm_hex(1.0 / q_max_f), "oz_rsc"), _f32_llvm_hex(math.sqrt(float(m_prod))), "oz_rsce")
                em.emit_if(em.i32_cmp("eq", "%tid" if nsg > 1 else "%lane", 0, "oz_t0"), lambda: em.store_elem_f32(scale_buf, sc_idx_b, rsc_eff, TensorAtom.FP32, "oz_stsc"), pfx="oz_ssc")
                rbase_eff = em.linear_offset_i64([("%row_idx", cols_eff)], "rbe")
                def _oz_p2c(kloc: str, _: tuple[str, ...]) -> None:
                    kg = _col_g(kloc, "p2c_kg")
                    off64 = em.i64_offset(rbase_eff, kg, 1, "p2c_i")
                    k_in0 = em.op("p2c_k0", f"mul nuw i32 {kg}, {c_p}")
                    q_coords: list[str] = []
                    for t_i in range(c_p):
                        kc_t = em.i32_add(k_in0, t_i, f"p2c_kt{t_i}") if t_i > 0 else k_in0
                        vt = read_coordinate(kc_t, f"oz2c{t_i}")
                        q_coords.append(em.op(f"p2c_q{t_i}", f"fptosi float {em.air_f32('fast_rint', em.f32_mul(vt, inv_sc, f'p2c_s{t_i}'), pfx=f'p2c_r{t_i}')} to i32"))
                    s_idx = 0
                    for pl in mod_plans:
                        mi, m_bar = pl.modulus, pl.barrett_mul
                        # Max magnitude of sum_t q_t * omega_{r,t}: c_p * q_max_i * (mi - 1)
                        ntt_bias = ((c_p * (q_max_i + 2) * mi + mi - 1) // mi) * mi
                        for r_i in range(c_p):
                            acc_ntt = em.op(f"ntt_m_{mi}_{r_i}_0", f"mul i32 {q_coords[0]}, {int(pl.fwd_ntt_roots[r_i][0])}")
                            for t_i in range(1, c_p):
                                term = em.op(f"ntt_m_{mi}_{r_i}_{t_i}", f"mul i32 {q_coords[t_i]}, {int(pl.fwd_ntt_roots[r_i][t_i])}")
                                acc_ntt = em.op(f"ntt_a_{mi}_{r_i}_{t_i}", f"add i32 {acc_ntt}, {term}")
                            b8 = _oz_mod_i8(acc_ntt, mi, m_bar, ntt_bias, f"p2c_{mi}_{r_i}")
                            dst_off = em.i64_add_const(off64, s_idx * slice_elems, f"p2c_do_{s_idx}") if s_idx > 0 else off64
                            em.emit(f"  store i8 {b8}, i8 addrspace(1)* {em.op(f'p2c_yp_{s_idx}', f'getelementptr inbounds i8, i8 addrspace(1)* {out_buf}, i64 {dst_off}')}, align 1")
                            s_idx += 1
                em.emit_for_loop(t_init, eff_bk, t_step, _oz_p2c, pfx="ozp2c", done_lbl=done_lbl_b)
                return
            if eff_unsigned:
                if vec2_ok:
                    assert eval_pair_vec is not None
                    def _oz_p1uv(col: str, c: tuple[str, ...]) -> tuple[str, ...]:
                        v0, v1 = eval_pair_vec(_col_g(col, "oz1g"), "oz1v")
                        nv0 = em.f32_sub(_F32_ZERO, v0, "oznv0")
                        nv1 = em.f32_sub(_F32_ZERO, v1, "oznv1")
                        return (
                            em.air_fmax(em.air_fmax(c[0], v0, "ozm0"), v1, "ozm1"),
                            em.air_fmax(em.air_fmax(c[1], nv0, "ozn0"), nv1, "ozn1"),
                            em.f32_add(em.f32_add(c[2], v0, "ozs0"), v1, "ozs1"),
                        )
                    p1_res = em.emit_for_loop(em.i32_shl(t_init, 1, "oz1t2"), eff_bk, t_step * 2, _oz_p1uv, carried=(("mx", "float", neg_big), ("nmn", "float", neg_big), ("sm", "float", _F32_ZERO)), pfx="ozp1")
                else:
                    def _oz_p1u(col: str, c: tuple[str, ...]) -> tuple[str, ...]:
                        v = eval_col(_col_g(col, "oz1g"), "oz1")
                        nv = em.f32_sub(_F32_ZERO, v, "oznv")
                        return (em.air_fmax(c[0], v, "ozm"), em.air_fmax(c[1], nv, "ozn"), em.f32_add(c[2], v, "ozs"))
                    p1_res = em.emit_for_loop(t_init, eff_bk, t_step, _oz_p1u, carried=(("mx", "float", neg_big), ("nmn", "float", neg_big), ("sm", "float", _F32_ZERO)), pfx="ozp1")
                rmx = _emit_wg_max_f32(em, p1_res[0], nsg, sm_mx, "ozrmx")
                rnmn = _emit_wg_max_f32(em, p1_res[1], nsg, sm_mn, "ozrmn")
                tot_sm = _emit_wg_sum_f32(em, p1_res[2], nsg, sm_sm, "ozrsm")
                rmn = em.f32_sub(_F32_ZERO, rnmn, "oz_amn")
                mid_a = em.f32_mul(tot_sm, _f32_llvm_hex(1.0 / float(max(1, eff_bk))), "oz_mida")
                sp_hi = em.f32_sub(rmx, mid_a, "oz_sphi")
                sp_lo = em.f32_sub(mid_a, rmn, "oz_splo")
                safe_mx = em.air_fmax(em.air_fmax(sp_hi, sp_lo, "oz_hsp0"), _f32_llvm_hex(1e-12), "oz_hsp")
            else:
                if vec2_ok:
                    assert eval_pair_vec is not None
                    def _oz_p1sv(col: str, c: tuple[str, ...]) -> tuple[str, ...]:
                        v0, v1 = eval_pair_vec(_col_g(col, "oz1g"), "oz1v")
                        return (em.air_fmax(em.air_fmax(c[0], em.air_f32("fast_fabs", v0, pfx="oza0"), "ozm0"), em.air_f32("fast_fabs", v1, pfx="oza1"), "ozm1"),)
                    p1_res = em.emit_for_loop(em.i32_shl(t_init, 1, "oz1t2"), eff_bk, t_step * 2, _oz_p1sv, carried=(("mx", "float", _F32_ZERO),), pfx="ozp1")
                else:
                    def _oz_p1s(col: str, c: tuple[str, ...]) -> tuple[str, ...]:
                        v = eval_col(_col_g(col, "oz1g"), "oz1")
                        return (em.air_fmax(c[0], em.air_f32("fast_fabs", v, pfx="oza"), "ozm"),)
                    p1_res = em.emit_for_loop(t_init, eff_bk, t_step, _oz_p1s, carried=(("mx", "float", _F32_ZERO),), pfx="ozp1")
                safe_mx = em.air_fmax(_emit_wg_max_f32(em, p1_res[0], nsg, sm_mx, "ozrmx"), _f32_llvm_hex(1e-12), "oz_smx2")
                tot_sm, mid_a = "", ""
            inv_sc = em.f32_div(_f32_llvm_hex(q_max_f), safe_mx, "oz_inv")
            rsc_eff = em.f32_mul(em.f32_mul(safe_mx, _f32_llvm_hex(1.0 / q_max_f), "oz_rsc"), _f32_llvm_hex(math.sqrt(float(m_prod))), "oz_rsce")
            def _oz_st_sc() -> None:
                em.store_elem_f32(scale_buf, sc_idx_b, rsc_eff, TensorAtom.FP32, "oz_stsc")
                if eff_unsigned:
                    em.store_elem_f32(scale_buf, em.i64_add_const(sc_idx_b, plane_stride, "oz_sm_i"), tot_sm, TensorAtom.FP32, "oz_stsm")
                    em.store_elem_f32(scale_buf, em.i64_add_const(sc_idx_b, 2 * plane_stride, "oz_md_i"), mid_a, TensorAtom.FP32, "oz_stmd")
            em.emit_if(em.i32_cmp("eq", "%tid" if nsg > 1 else "%lane", 0, "oz_t0"), _oz_st_sc, pfx="oz_ssc")
            if vec4_ok:
                assert eval_pair_vec is not None
                def _oz_p2v4(col: str, _: tuple[str, ...]) -> None:
                    gc = _col_g(col, "oz2g")
                    off64 = em.i64_offset(rbase, gc, 1, "p2_i")
                    v0, v1 = eval_pair_vec(gc, "oz2a")
                    v2, v3 = eval_pair_vec(em.i32_add(gc, 2, "oz2c2"), "oz2b")
                    qis: list[str] = []
                    for li, vv in enumerate((v0, v1, v2, v3)):
                        vc = em.f32_sub(vv, mid_a, f"p2_vc{li}") if eff_unsigned else vv
                        qis.append(em.op(f"p2_qi{li}", f"fptosi float {em.air_f32('fast_rint', em.f32_mul(vc, inv_sc, f'p2_s{li}'), pfx=f'p2_r{li}')} to i32"))
                    s_idx = 0
                    for pl in mod_plans:
                        mi, m_bar = pl.modulus, pl.barrett_mul
                        qb = ((q_max_i + 2 + mi - 1) // mi) * mi
                        bs = [_oz_mod_i8(qis[li], mi, m_bar, qb, f"p2_{mi}_{li}") for li in range(4)]
                        w0 = em.op(f"p2_z0_{mi}", f"zext i8 {bs[0]} to i32")
                        w1 = em.op(f"p2_s1_{mi}", f"shl nuw i32 {em.op(f'p2_z1_{mi}', f'zext i8 {bs[1]} to i32')}, 8")
                        w2 = em.op(f"p2_s2_{mi}", f"shl nuw i32 {em.op(f'p2_z2_{mi}', f'zext i8 {bs[2]} to i32')}, 16")
                        w3 = em.op(f"p2_s3_{mi}", f"shl i32 {em.op(f'p2_z3_{mi}', f'zext i8 {bs[3]} to i32')}, 24")
                        pk32 = em.op(f"p2_pk_{mi}", f"or i32 {em.op(f'p2_o01_{mi}', f'or i32 {w0}, {w1}')}, {em.op(f'p2_o23_{mi}', f'or i32 {w2}, {w3}')}")
                        for _r in range(c_p):
                            dst_off = em.i64_add_const(off64, s_idx * slice_elems, f"p2_do_{s_idx}") if s_idx > 0 else off64
                            yp = em.op(f"p2_yp_{s_idx}", f"getelementptr inbounds i8, i8 addrspace(1)* {out_buf}, i64 {dst_off}")
                            em.emit(f"  store i32 {pk32}, i32 addrspace(1)* {em.op(f'p2_yp32_{s_idx}', f'bitcast i8 addrspace(1)* {yp} to i32 addrspace(1)*')}, align 4")
                            s_idx += 1
                em.emit_for_loop(em.i32_shl(t_init, 2, "oz2t4"), eff_bk, t_step * 4, _oz_p2v4, pfx="ozp2", done_lbl=done_lbl_b)
                return
            def _oz_p2(col: str, _: tuple[str, ...]) -> None:
                gc = _col_g(col, "oz2g")
                off64 = em.i64_offset(rbase, gc, 1, "p2_i")
                v2 = eval_col(gc, "oz2")
                vc = em.f32_sub(v2, mid_a, "p2_vc") if eff_unsigned else v2
                qi = em.op("p2_qi", f"fptosi float {em.air_f32('fast_rint', em.f32_mul(vc, inv_sc, 'p2_s'), pfx='p2_r')} to i32")
                s_idx = 0
                for pl in mod_plans:
                    mi, m_bar = pl.modulus, pl.barrett_mul
                    qb = ((q_max_i + 2 + mi - 1) // mi) * mi
                    b8 = _oz_mod_i8(qi, mi, m_bar, qb, f"p2_{mi}")
                    for _r in range(c_p):
                        dst_off = em.i64_add_const(off64, s_idx * slice_elems, f"p2_do_{s_idx}") if s_idx > 0 else off64
                        em.emit(f"  store i8 {b8}, i8 addrspace(1)* {em.op(f'p2_yp_{s_idx}', f'getelementptr inbounds i8, i8 addrspace(1)* {out_buf}, i64 {dst_off}')}, align 1")
                        s_idx += 1
            em.emit_for_loop(t_init, eff_bk, t_step, _oz_p2, pfx="ozp2", done_lbl=done_lbl_b)
        if n_blk == 1:
            _emit_oz_block(None, ret_blk)
        else:
            def _oz_blk_iter(b_i: str, _: tuple[str, ...]) -> None:
                _emit_oz_block(b_i, None)
                if nsg > 1:
                    em.barrier()
            em.emit_for_loop(0, n_blk, 1, _oz_blk_iter, pfx="ozblk", done_lbl=ret_blk)
        return
    em.emit("  %lane2 = shl nuw i32 %lane, 1")
    if do_fwht and rad_hoist_mask is not None:
        em.emit_block(_emit_rad_sign_hoist(rad_hoist_mask))

    def _eval_pair(blk: str, pfx: str, *, unguarded: bool = False) -> tuple[str, str, str, str, str | None, str | None]:
        c0 = em.i32_add(blk, "%lane2", f"{pfx}_c0")
        c1 = em.i32_or(c0, 1, f"{pfx}_c1")
        ok0: str | None = None
        ok1: str | None = None
        if eval_pair_vec is not None:
            z0, z1 = eval_pair_vec(c0, pfx)
        elif unguarded:
            z0, z1 = eval_col(c0, f"{pfx}_0"), eval_col(c1, f"{pfx}_1")
        else:
            ok0, ok1 = em.i32_cmp("ult", c0, cols, f"{pfx}_ok0"), em.i32_cmp("ult", c1, cols, f"{pfx}_ok1")
            z0 = em.emit_if_val(ok0, lambda: eval_col(c0, f"{pfx}_0"), _F32_ZERO, pfx=f"{pfx}_v0")
            z1 = em.emit_if_val(ok1, lambda: eval_col(c1, f"{pfx}_1"), _F32_ZERO, pfx=f"{pfx}_v1")
        if do_fwht:
            z0, z1 = _row_fwht(em, z0, z1, rad_hoist_mask is not None, is_inv_fwht)
        if deadzone_thresh > 0.0:
            z0 = _emit_deadzone_f32(em, z0, deadzone_thresh, f"{pfx}_dz0")
            z1 = _emit_deadzone_f32(em, z1, deadzone_thresh, f"{pfx}_dz1")
        return c0, c1, z0, z1, ok0, ok1

    if outlier_split_k > 0 or (do_qi8 and scale_mode == ScaleGranularity.PER_ROW):
        col_off = outlier_split_k
        k_span = max(1, cols - col_off)
        ep_fn = (lambda blk, p: _eval_pair(blk, p, unguarded=True)) if col_off > 0 else _eval_pair
        sfx_tg = f"{tg_pfx}_o" if col_off > 0 else tg_pfx
        sm_mx = em.add_tg_array(f"{sfx_tg}_mx", nsg, "float") if nsg > 1 else ""
        sm_sm = em.add_tg_array(f"{sfx_tg}_sm", nsg, "float") if (nsg > 1 and rows_tot > 0) else ""
        sm_buf = em.add_tg_array(f"{sfx_tg}_buf", k_span, "float") if use_tg_cache else ""
        blk_init: str | int = em.i32_shl("%sg", 6, "sgb0") if nsg > 1 else 0
        if col_off > 0:
            blk_init = em.i32_add(blk_init, col_off, "osb0") if nsg > 1 else col_off
        def _pr1(blk: str, c: tuple[str, ...]) -> tuple[str, ...]:
            c0, c1, z0, z1, ok0, ok1 = ep_fn(blk, "p1")
            if use_tg_cache:
                _emit_store_pair_opt(em, c0, c1, z0, z1, ok0, ok1, lambda col, v, p: em.tg_store_f32(sm_buf, k_span, em.zext32(em.i32_sub(col, col_off, f"{p}_l") if col_off > 0 else col, f"{p}_bi"), v, f"{p}_sb"), "st")
            if skip_mask_block > 0:
                m0_sk = em.air_fmax(em.air_f32("fast_fabs", z0, pfx="a0s"), em.air_f32("fast_fabs", z1, pfx="a1s"), "m0s")
                _emit_warp_skip_mask_or(em, col=em.i32_sub(c0, col_off, "kmc") if col_off > 0 else c0, active_i1=em.f32_cmp("ogt", m0_sk, _F32_ZERO, "kma"), km_row64=km_row64, k_span=k_span, skip_mask_block=skip_mask_block, pfx="qkm")
            m0 = em.air_fmax(em.air_f32("fast_fabs", z0, pfx="a0"), em.air_f32("fast_fabs", z1, pfx="a1"), "m0")
            st_n = em.air_fmax(c[0], m0, "mx")
            return (st_n, em.f32_add(em.f32_add(c[1], z0, "s0"), z1, "s1")) if rows_tot > 0 else (st_n,)
        pr1_car = (("rmx", "float", _F32_ZERO), ("rsm", "float", _F32_ZERO)) if rows_tot > 0 else (("rmx", "float", _F32_ZERO),)
        pr1_res = em.emit_for_loop(blk_init, cols, nsg * 64, _pr1, carried=pr1_car, pfx="pr1")
        tot_mx = _emit_wg_max_f32(em, pr1_res[0], nsg, sm_mx, "pmx")
        row_sc = em.f32_div(tot_mx, _f32_llvm_hex(q_a_max), "rsc")
        divisor = em.f32_sel(em.f32_cmp("oeq", row_sc, _F32_ZERO, "rsc0"), _F32_ONE, row_sc, "rscd")
        tot_rsm = _emit_wg_sum_f32(em, pr1_res[1], nsg, sm_sm, "prsm") if rows_tot > 0 else ""
        if nsg == 1 and use_tg_cache:
            em.barrier()
        def _pr_st_sc() -> None:
            em.store_elem_f32(scale_buf, scale_idx, row_sc, TensorAtom.FP32, "strsc")
            if rows_tot > 0:
                em.store_elem_f32(scale_buf, em.i64_add_const(scale_idx, rows_tot, "prsm_i"), tot_rsm, TensorAtom.FP32, "stprsm")
        em.emit_if(em.i32_cmp("eq", "%tid" if nsg > 1 else "%lane", 0, "is_t0"), _pr_st_sc, pfx="sr")
        qa_lo_h, qa_hi_h = _f32_llvm_hex(-float(q_a_max)), _f32_llvm_hex(float(q_a_max))
        def _q_clamp(v: str, p: str) -> str:
            return em.air_fclamp(em.f32_div(v, divisor, f"{p}_qs"), qa_lo_h, qa_hi_h, f"{p}_qc")
        if use_tg_cache:
            em.emit_for_loop(t_init, k_span, t_step, lambda j, _: em.store_elem_f32(out_buf, em.i64_offset(rbase, em.i32_add(j, col_off, "colj") if col_off > 0 else j, 1, "y2i"), _q_clamp(em.tg_load_f32(sm_buf, k_span, em.zext32(j, "j64"), "lb"), "tg"), out_atom, "stq"), pfx="pr2", done_lbl=ret_blk)
        else:
            def _pr2(blk: str, _: tuple[str, ...]) -> None:
                c0, c1, z0, z1, ok0, ok1 = ep_fn(blk, "p2")
                _emit_store_pair_opt(em, c0, c1, z0, z1, ok0, ok1, lambda col, v, p: em.store_elem_f32(out_buf, em.i64_offset(rbase, col, 1, f"{p}_yq"), _q_clamp(v, p), out_atom, f"{p}_sq"), "sqy")
            em.emit_for_loop(blk_init, cols, nsg * 64, _pr2, pfx="pr2b", done_lbl=ret_blk)
    else:
        assert sbase is not None or not do_qi8
        def _blk_step(blk: str, _: tuple[str, ...]) -> None:
            c0, c1, z0, z1, ok0, ok1 = _eval_pair(blk, "bl")
            if skip_mask_block > 0:
                a0 = em.f32_cmp("ogt", em.air_f32("fast_fabs", z0, pfx="bfa0"), _F32_ZERO, "bka0")
                a1 = em.f32_cmp("ogt", em.air_f32("fast_fabs", z1, pfx="bfa1"), _F32_ZERO, "bka1")
                _emit_warp_skip_mask_or(em, col=c0, active_i1=em.op("bka", f"or i1 {a0}, {a1}"), km_row64=km_row64, k_span=cols, skip_mask_block=skip_mask_block, pfx="bkm")
            if do_qi8 and sbase is not None:
                z0, z1 = _emit_block_quant_pair(em, z0, z1, 127.0, scale_buf, em.i64_offset(sbase, em.i32_lshr(blk, 6, "bi"), 1, "si"), "bq")
            _emit_store_pair_opt(em, c0, c1, z0, z1, ok0, ok1, lambda col, v, p: em.store_elem_f32(out_buf, em.i64_offset(rbase, col, 1, f"{p}_i"), v, out_atom, f"{p}_s"), "st")
        em.emit_for_loop(em.i32_shl("%sg", 6, "sgb0") if nsg > 1 else 0, cols, nsg * 64, _blk_step, pfx="bf", done_lbl=ret_blk)


def _emit_row_transform_kernel(
    kernel_name: str, *, batch: int = 1, rows: int, cols: int, nsg: int, args: tuple[tuple[str, str, str], ...],
    out_buf: str, scale_buf: str, tg_pfx: str, out_atom: TensorAtom = TensorAtom.INT8_SYM,
    do_fwht: bool = False, do_qi8: bool = True, scale_mode: ScaleGranularity = ScaleGranularity.PER_ROW, q_a_max: int = 127,
    outlier_split_k: int = 0, rad_hoist_mask: int | None = None, use_tg_cache: bool = False,
    eval_col_fn: Callable[[_AirFuncEmitter, str, str, str], str] | None = None,
    eval_pair_fn: Callable[[_AirFuncEmitter, str, str, str], tuple[str, str]] | None = None,
    radix_pack_gen_cfg: tuple[int, int, int, tuple[float, bool, TensorAtom, TensorAtom] | None] | None = None,
    ozaki_cfg: OzakiLayout | None = None,
    deadzone_thresh: float = 0.0, skip_mask_block: int = 0, skip_mask_bm: int = 32,
    coherent_in_va: bool = False, is_inv_fwht: bool = False,
) -> tuple[AirKernelSpec, str]:
    """Single unified Apple AIR row-transform transducer (per-row i8, radix packing, block64, Ozaki CRT)."""
    nsg = max(1, min(8, int(nsg)))
    max_wg = nsg * 32
    em = _AirFuncEmitter(kernel_name)
    if coherent_in_va:
        _emit_va_deref_bf16(em, "%X", "%X_raw")
    if radix_pack_gen_cfg is not None:
        ra, ba, qa, rms_cfg_g = radix_pack_gen_cfg
        ra, ba, qa = max(2, int(ra)), max(2, int(ba)), max(1, min(127, int(qa)))
        R_pk_g = (rows + ra - 1) // ra
        t_init, t_step = ("%tid", max_wg) if nsg > 1 else ("%lane", 32)
        sm_g0 = em.add_tg_array(f"{tg_pfx}_rpg0", nsg, "float") if nsg > 1 else ""
        sm_g1 = em.add_tg_array(f"{tg_pfx}_rpg1", nsg, "float") if nsg > 1 else ""
        ret_blk = em.extract_group_and_guard(2, (("grp_idx", R_pk_g), ("b_idx", batch) if rms_cfg_g is not None else ("dummy_y", 1)), do_pfx=f"do_{tg_pfx}rpg")
        if nsg > 1:
            em.emit("  %sg = lshr i32 %tid, 5\n  %lane = and i32 %tid, 31")
        b_tg = [("%b_idx", rows * cols)] if rms_cfg_g is not None else []
        pbase_g = em.linear_offset_i64(([("%b_idx", R_pk_g * cols)] if rms_cfg_g is not None else []) + [("%grp_idx", cols)], "pbg")
        flat_grp = "%grp_idx" if (rms_cfg_g is None or batch <= 1) else em.i32_add(em.op("bgp_m", f"mul i32 %b_idx, {R_pk_g}"), "%grp_idx", "fgrp")
        km_row64_g = _emit_km_row_offset(em, flat_grp, cols, skip_mask_block, skip_mask_bm, f"{tg_pfx}rpg")
        grp_base_row = em.op("g_r0", f"mul nuw i32 %grp_idx, {ra}")
        has_vars: list[str] = []
        rbase_vars: list[str] = []
        inv_rms_vars: list[str] = []
        divisors: list[str] = []
        inv_d_hex = _f32_llvm_hex(1.0 / float(cols))
        qa_lo_h, qa_hi_h = _f32_llvm_hex(-float(qa)), _f32_llvm_hex(float(qa))
        is_t0 = em.i32_cmp("eq", "%tid" if nsg > 1 else "%lane", 0, "rpg_t0")
        if do_fwht and rad_hoist_mask is not None:
            em.emit("  %lane2 = shl nuw i32 %lane, 1")
            em.emit_block(_emit_rad_sign_hoist(rad_hoist_mask))
        span = cols // 2 if do_fwht else cols

        def columns(k):
            if not do_fwht:
                return (k,)
            lo = em.i32_shl(k, 1, "lo")
            return lo, em.i32_or(lo, 1, "hi")

        def values(u, indices, tag):
            raw, weighted = [], []
            for col in indices:
                idx = em.i64_offset(rbase_vars[u], col, 1, tag)
                if rms_cfg_g is None:
                    assert eval_col_fn is not None
                    load = lambda: eval_col_fn(em, rbase_vars[u], col, tag)
                else:
                    load = lambda: em.load_elem_f32("%X", idx, rms_cfg_g[2], tag)
                x = em.emit_if_val(has_vars[u], load, _F32_ZERO, pfx=tag)
                raw.append(x)
                if rms_cfg_g is not None:
                    w = em.load_elem_f32("%W", em.zext32(col, tag), rms_cfg_g[3], tag)
                    x = em.f32_mul(x, em.f32_add(w, _F32_ONE, tag) if rms_cfg_g[1] else w, tag)
                weighted.append(x)
            if do_fwht:
                weighted = _row_fwht(em, *weighted, rad_hoist_mask is not None, is_inv_fwht)
            return raw, weighted

        for u in range(ra):
            ru = grp_base_row if u == 0 else em.i32_add(grp_base_row, u, f"ru{u}")
            hu = em.i32_cmp("ult", ru, rows, f"hu{u}")
            rbu = em.linear_offset_i64([*b_tg, (ru, cols)], f"rbu{u}")
            sbu = em.linear_offset_i64([("%b_idx", rows), (ru, 1)], f"sbu{u}") if rms_cfg_g is not None else em.zext32(ru, f"sbu{u}")
            has_vars.append(hu); rbase_vars.append(rbu)
            def peak_step(k, acc):
                raw, ys = values(u, columns(k), f"p1_{u}")
                peak = acc[0]
                for y in ys:
                    peak = em.air_fmax(peak, em.air_f32("fast_fabs", y, pfx="abs"), "peak")
                if rms_cfg_g is None:
                    return (peak,)
                sq = acc[1]
                for x in raw:
                    sq = em.f32_fma(sq, x, x, "sq")
                return peak, sq

            carried = (("peak", "float", _F32_ZERO),)
            if rms_cfg_g is not None:
                carried += (("sq", "float", _F32_ZERO),)
            sums = em.emit_for_loop(t_init, span, t_step, peak_step, carried=carried, pfx=f"rpg1_{u}")
            peak = _emit_wg_max_f32(em, sums[0], nsg, sm_g0, f"gmx{u}")
            inv = _F32_ONE
            if rms_cfg_g is not None:
                sq = _emit_wg_sum_f32(em, sums[1], nsg, sm_g1, f"gsq{u}")
                mean = em.f32_mul(sq, inv_d_hex, "mean")
                inv = em.air_f32("fast_rsqrt", em.f32_add(mean, _f32_llvm_hex(rms_cfg_g[0]), "me"), pfx="inv")
                peak = em.f32_mul(peak, inv, "rpeak")
            inv_rms_vars.append(inv)
            if nsg > 1:
                em.barrier()
            peak = _emit_deadzone_f32(em, peak, deadzone_thresh, f"gdz{u}")
            scale = em.f32_div(peak, _f32_llvm_hex(qa), f"rsc{u}")

            def _st_sc_u() -> None:
                em.store_elem_f32(scale_buf, sbu, scale, TensorAtom.FP32, f"stsc{u}")

            em.emit_if(em.op(f"wst_{u}", f"and i1 {is_t0}, {hu}"), _st_sc_u, pfx=f"ws{u}")
            divisors.append(em.f32_sel(em.f32_cmp("oeq", scale, _F32_ZERO, f"zsc{u}"), _F32_ONE, scale, f"dsc{u}"))

        def _store_digit(k, ys):
            pk32 = "0"
            rad = 1
            for u in range(ra):
                yv = em.f32_mul(ys[u], inv_rms_vars[u], "norm") if rms_cfg_g is not None else ys[u]
                yv = _emit_deadzone_f32(em, yv, deadzone_thresh, f"dz2_{u}")
                qf_r = em.air_fclamp(em.air_f32("fast_rint", em.f32_div(yv, divisors[u], f"qs{u}"), pfx=f"qr{u}"), qa_lo_h, qa_hi_h, f"qfr{u}")
                qf = em.f32_sel(has_vars[u], qf_r, _F32_ZERO, f"qf{u}")
                qi8 = em.op(f"qi8_{u}", f"call i8 @air.convert.s.i8.f.f32(float {qf}) #11")
                qi32 = em.op(f"qi32_{u}", f"sext i8 {qi8} to i32")
                term = qi32 if rad == 1 else em.op(f"qtm_{u}", f"mul i32 {qi32}, {rad}")
                pk32 = term if u == 0 else em.op(f"pka_{u}", f"add i32 {pk32}, {term}")
                rad *= ba
            cl_lo = em.op("pkl", f"select i1 {em.op('pklt', f'icmp slt i32 {pk32}, -128')}, i32 -128, i32 {pk32}")
            cl_hi = em.op("pkh", f"select i1 {em.op('pkgt', f'icmp sgt i32 {cl_lo}, 127')}, i32 127, i32 {cl_lo}")
            pk8 = em.op("pk8", f"trunc i32 {cl_hi} to i8")
            yp = em.op("ypg", f"getelementptr inbounds i8, i8 addrspace(1)* {out_buf}, i64 {em.i64_offset(pbase_g, k, 1, 'pig')}")
            em.emit(f"  store i8 {pk8}, i8 addrspace(1)* {yp}, align 1")
            if skip_mask_block > 0:
                _emit_warp_skip_mask_or(em, col=k, active_i1=em.op("rpg_a", f"icmp ne i8 {pk8}, 0"), km_row64=km_row64_g, k_span=cols, skip_mask_block=skip_mask_block, pfx="rpgk")
        def _p2_gen(k, _):
            indices = columns(k)
            packed = [values(u, indices, f"p2_{u}")[1] for u in range(ra)]
            for col, ys in zip(indices, zip(*packed)):
                _store_digit(col, ys)
        em.emit_for_loop(t_init, span, t_step, _p2_gen, pfx="rpg2", done_lbl=ret_blk)
        return em.finish_kernel(args, ret_blk, max_wg=max_wg)

    assert eval_col_fn is not None
    ret_blk = em.extract_group_and_guard(2, (("row_idx", rows), ("dummy_y", 1)), do_pfx=f"do_{tg_pfx}pr")
    if nsg > 1:
        em.emit("  %sg = lshr i32 %tid, 5\n  %lane = and i32 %tid, 31")
    rbase = em.linear_offset_i64([("%row_idx", cols)], "rb")
    km_row64 = _emit_km_row_offset(em, "%row_idx", cols - outlier_split_k, skip_mask_block, skip_mask_bm, tg_pfx)
    _emit_row_quant_or_fwht_tail(
        em, cols=cols, nsg=nsg, rbase=rbase, out_buf=out_buf, scale_buf=scale_buf, scale_idx=em.zext32("%row_idx", "r64"),
        sbase=em.linear_offset_i64([("%row_idx", (cols + 63) // 64)], "sb") if do_qi8 else None, out_atom=out_atom,
        do_fwht=do_fwht, do_qi8=do_qi8, scale_mode=scale_mode, q_a_max=q_a_max, outlier_split_k=outlier_split_k,
        rad_hoist_mask=rad_hoist_mask, use_tg_cache=use_tg_cache,
        eval_col=lambda k, p: eval_col_fn(em, rbase, k, p),
        eval_pair_vec=(lambda col, p: eval_pair_fn(em, rbase, col, p)) if eval_pair_fn is not None else None,
        ret_blk=ret_blk, tg_pfx=tg_pfx, deadzone_thresh=deadzone_thresh,
        skip_mask_block=skip_mask_block, km_row64=km_row64,
        ozaki_cfg=ozaki_cfg,
        rows_tot=rows, is_inv_fwht=is_inv_fwht,
    )
    return em.finish_kernel(args, ret_blk, max_wg=max_wg)


def _lower_rms_norm_kernel(prog: TileMonoidProgram, kernel_name: str, plan: CanonicalEpiloguePlan, *, tile_plan: ParetoTilePlan | None = None) -> tuple[AirKernelSpec, str]:
    cep = plan
    nsg, max_wg, B, R, D, eps, gemma = _rms_norm_common_meta(prog, tile_plan, "rms_norm")
    meta = dict(prog.metadata)
    radix_pack, outlier_split_k = _parse_streaming_ext_meta(meta, D, f"rms_norm ({prog.name!r})")
    dz_thr, smb, sm_bm = _parse_skip_deadzone_meta(meta, D)
    q_a_max = max(1, min(127, int(meta.get("q_a_max", 127) or 127)))
    x_atom = prog.inputs[0].primary_atom if prog.inputs else TensorAtom.BF16
    w_atom = prog.inputs[1].primary_atom if len(prog.inputs) > 1 else x_atom
    do_fwht, do_qi8 = bool(plan.emit_fwht64), bool(_out_atom(prog, x_atom) == TensorAtom.INT8_SYM or plan.quantizes_i8 or radix_pack[0] > 1 or outlier_split_k > 0)
    o_atom = TensorAtom.INT8_SYM if do_qi8 else _out_atom(prog, x_atom)
    t_init, t_step = ("%tid", max_wg) if nsg > 1 else ("%lane", 32)
    inv_d_hex = _f32_llvm_hex(1.0 / float(D))

    if radix_pack[0] >= 2:
        args_rp = tuple([("buf_r", _atom_llvm_ty(x_atom)[1], "X"), ("buf_r", _atom_llvm_ty(w_atom)[1], "W"), ("buf_w", "i8", "Y"), ("buf_w", "float", "SX")] + ([("buf_rw", "i32", "K_MASK")] if smb > 0 else []) + ([("tid", "", "tid"), ("group_u2", "", "group")] if nsg > 1 else [("lane", "", "lane"), ("group_u2", "", "group")]))
        return _emit_row_transform_kernel(
            kernel_name, batch=B, rows=R, cols=D, nsg=nsg, args=args_rp, out_buf="%Y", scale_buf="%SX",
            tg_pfx="rms", do_fwht=do_fwht,
            rad_hoist_mask=((~_effective_rad_walsh_mask(plan.walsh_row)) & ((1 << 64) - 1)) if do_fwht else None,
            radix_pack_gen_cfg=(radix_pack[0], radix_pack[1], q_a_max, (eps, gemma, x_atom, w_atom)),
            deadzone_thresh=dz_thr, skip_mask_block=smb, skip_mask_bm=sm_bm,
        )

    args = [("buf_r", _atom_llvm_ty(x_atom)[1], "X"), ("buf_r", _atom_llvm_ty(w_atom)[1], "W"), ("buf_w", _atom_llvm_ty(o_atom)[1], "Y")]
    args += ([("buf_w", "float", "SX")] if do_qi8 else []) + ([("buf_w", "bfloat", "O_hi")] if outlier_split_k > 0 else []) + ([("buf_rw", "i32", "K_MASK")] if smb > 0 else [])
    args += [("tid", "", "tid"), ("group_u2", "", "group")] if nsg > 1 else [("lane", "", "lane"), ("group_u2", "", "group")]
    em = _AirFuncEmitter(kernel_name)
    sm_sq = em.add_tg_array("rms_sq", nsg, "float") if nsg > 1 else ""
    ret_blk = em.extract_group_and_guard(2, (("row_idx", R), ("b_idx", B)), do_pfx="do_rms")
    if nsg > 1:
        em.emit("  %sg = lshr i32 %tid, 5\n  %lane = and i32 %tid, 31")
    rbase = em.linear_offset_i64([("%b_idx", R * D), ("%row_idx", D)], "rb")
    (sq_acc,) = em.emit_for_loop(t_init, D, t_step, lambda k, c: (em.f32_fma(c[0], (xv := em.load_elem_f32("%X", em.i64_offset(rbase, k, 1, "xi"), x_atom, "x")), xv, "sq"),), carried=(("sq", "float", _F32_ZERO),), pfx="ss")
    inv_rms = em.air_f32("fast_rsqrt", em.f32_add(em.f32_mul(_emit_wg_sum_f32(em, sq_acc, nsg, sm_sq, "ssq"), inv_d_hex, "msq"), _f32_llvm_hex(eps), "meps"), pfx="irms")

    def _norm_at(col: str, pfx: str) -> str:
        xv, wv = em.load_elem_f32("%X", em.i64_offset(rbase, col, 1, f"{pfx}_xi"), x_atom, f"{pfx}_x"), em.load_elem_f32("%W", em.zext32(col, f"{pfx}_wi"), w_atom, f"{pfx}_w")
        nv = em.f32_mul(em.f32_mul(xv, inv_rms, f"{pfx}_xn"), em.f32_add(wv, _F32_ONE, f"{pfx}_wg") if gemma else wv, f"{pfx}_y")
        return _emit_fused_epilogue_f32(em, nv, plan, pfx=f"{pfx}_ep")

    if outlier_split_k > 0 or do_fwht or do_qi8 or smb > 0:
        assert tile_plan is not None
        scale_mode = meta.get("scale_mode", ScaleGranularity.PER_ROW if (do_qi8 and q_a_max < 127) else ScaleGranularity.BLOCK64)
        if do_qi8 and q_a_max < 127 and scale_mode == ScaleGranularity.BLOCK64:
            scale_mode = ScaleGranularity.PER_ROW
        n_blks = (D + 63) // 64
        flat_row = "%row_idx" if B <= 1 else em.i32_add(em.op("br_m", f"mul i32 %b_idx, {R}"), "%row_idx", "frow")
        km_row64 = _emit_km_row_offset(em, flat_row, D - outlier_split_k, smb, sm_bm, "rms")
        _emit_row_quant_or_fwht_tail(
            em, cols=D, nsg=nsg, rbase=rbase, out_buf="%Y", scale_buf="%SX",
            scale_idx=em.linear_offset_i64([("%b_idx", R), ("%row_idx", 1)], "sri"),
            sbase=em.linear_offset_i64([("%b_idx", R * n_blks), ("%row_idx", n_blks)], "sb"),
            out_atom=o_atom, do_fwht=do_fwht, do_qi8=do_qi8, scale_mode=scale_mode,
            q_a_max=q_a_max, outlier_split_k=outlier_split_k,
            rad_hoist_mask=((~_effective_rad_walsh_mask(plan.walsh_row)) & ((1 << 64) - 1)) if do_fwht else None,
            use_tg_cache=bool(tile_plan.use_tg_cache), eval_col=_norm_at, eval_pair_vec=None, ret_blk=ret_blk, tg_pfx="rms",
            deadzone_thresh=dz_thr, skip_mask_block=smb, km_row64=km_row64,
            rows_tot=B * R,
        )
    else:
        em.emit_for_loop(t_init, D, t_step, lambda k, _: em.store_elem_f32("%Y", em.i64_offset(rbase, k, 1, "yi"), _emit_deadzone_f32(em, _norm_at(k, "n"), dz_thr, "ndz"), o_atom, "sty"), pfx="rn", done_lbl=ret_blk)
    return em.finish_kernel(tuple(args), ret_blk, max_wg=max_wg)


def _lower_rms_norm_bwd_kernel(prog: TileMonoidProgram, kernel_name: str, plan: CanonicalEpiloguePlan, *, tile_plan: ParetoTilePlan | None = None) -> tuple[AirKernelSpec, str]:
    """Lower ``rms_norm_bwd``: ``dx = inv_rms * (dy*w - x * mean(dy*w*x) * inv_rms^2)``."""
    nsg, max_wg, B, R, D, eps, gemma = _rms_norm_common_meta(prog, tile_plan, "rms_norm_bwd")
    if len(prog.inputs) >= 3:
        dy_atom, x_atom, w_atom = prog.inputs[0].primary_atom, prog.inputs[1].primary_atom, prog.inputs[2].primary_atom
    else:
        dy_atom = x_atom = prog.inputs[0].primary_atom if prog.inputs else TensorAtom.BF16
        w_atom = prog.inputs[1].primary_atom if len(prog.inputs) > 1 else x_atom
    dx_atom = _out_atom(prog, x_atom)
    args = [("buf_r", _atom_llvm_ty(dy_atom)[1], "DY"), ("buf_r", _atom_llvm_ty(x_atom)[1], "X"), ("buf_r", _atom_llvm_ty(w_atom)[1], "W"), ("buf_w", _atom_llvm_ty(dx_atom)[1], "DX")] + ([("tid", "", "tid"), ("group_u2", "", "group")] if nsg > 1 else [("lane", "", "lane"), ("group_u2", "", "group")])
    em = _AirFuncEmitter(kernel_name)
    sm_sq, sm_dot = (em.add_tg_array("rmsb_sq", nsg, "float"), em.add_tg_array("rmsb_dot", nsg, "float")) if nsg > 1 else ("", "")
    ret_blk = em.extract_group_and_guard(2, (("row_idx", R), ("b_idx", B)), do_pfx="do_rmsb")
    if nsg > 1:
        em.emit("  %sg = lshr i32 %tid, 5\n  %lane = and i32 %tid, 31")
    rbase, (t_init, t_step), inv_d_hex = em.linear_offset_i64([("%b_idx", R * D), ("%row_idx", D)], "rb"), (("%tid", max_wg) if nsg > 1 else ("%lane", 32)), _f32_llvm_hex(1.0 / float(D))

    def _p1_step(k: str, c: tuple[str, ...]) -> tuple[str, str]:
        ri = em.i64_offset(rbase, k, 1, "ri")
        dyv, xv, wv = em.load_elem_f32("%DY", ri, dy_atom, "dy"), em.load_elem_f32("%X", ri, x_atom, "x"), em.load_elem_f32("%W", em.zext32(k, "wi"), w_atom, "w")
        gv = em.f32_mul(dyv, em.f32_add(wv, _F32_ONE, "wg") if gemma else wv, "g")
        return em.f32_fma(c[0], xv, xv, "sq"), em.f32_fma(c[1], gv, xv, "dt")

    sq_acc, dot_acc = em.emit_for_loop(t_init, D, t_step, _p1_step, carried=(("sq", "float", _F32_ZERO), ("dt", "float", _F32_ZERO)), pfx="p1")
    inv_rms = em.air_f32("fast_rsqrt", em.f32_add(em.f32_mul(_emit_wg_sum_f32(em, sq_acc, nsg, sm_sq, "bsq"), inv_d_hex, "msq"), _f32_llvm_hex(eps), "meps"), pfx="irms")
    coeff = em.f32_mul(em.f32_mul(_emit_wg_sum_f32(em, dot_acc, nsg, sm_dot, "bdt"), inv_d_hex, "mdot"), em.f32_mul(inv_rms, inv_rms, "ir2"), "cf")

    def _p2_step(k: str, _: tuple[str, ...]) -> None:
        ri = em.i64_offset(rbase, k, 1, "ri2")
        dyv, xv, wv = em.load_elem_f32("%DY", ri, dy_atom, "dy2"), em.load_elem_f32("%X", ri, x_atom, "x2"), em.load_elem_f32("%W", em.zext32(k, "wi2"), w_atom, "w2")
        we = em.f32_add(wv, _F32_ONE, "wg2") if gemma else wv
        dx_v = _emit_fused_epilogue_f32(em, em.f32_mul(inv_rms, em.f32_sub(em.f32_mul(dyv, we, "g2"), em.f32_mul(xv, coeff, "xc"), "df"), "dx"), plan, pfx="dxep")
        em.store_elem_f32("%DX", ri, dx_v, dx_atom, "stdx")

    em.emit_for_loop(t_init, D, t_step, _p2_step, pfx="p2", done_lbl=ret_blk)
    return em.finish_kernel(tuple(args), ret_blk, max_wg=max_wg)


def emit_pointwise_nax_activation(
    name: str, transducer: Any, rows: int, producer: TileMonoidProgram, source_dtype: str,
    input_dtypes: Sequence[str], *, simd_width: int, subgroups: int = 1, row_groups: int = 1, cache_values: int | None = None, cacheline_bytes: int = 0, source_layout: tuple[int, int, int] | None = None,
) -> tuple[AirKernelSpec, str]:
    from .nax_activation import activation_source_index, emit_activation_seam

    op = producer.op
    names = tuple("X" if i == 0 else f"X{i}" for i in range(len(input_dtypes)))
    atoms = tuple(TensorAtom.FP32 if dtype == "float" else TensorAtom.BF16 for dtype in input_dtypes)

    def eval_col(em, row, col):
        idx = activation_source_index(em, row, col, source_layout or (transducer.k_dim, 1, 0))
        values = [em.load_elem_f32(f"%{arg}", idx, atom, "src") for arg, atom in zip(names, atoms)]
        value = em.scalar_expr(op.expr, dict(zip(op.input_vars, values)), "producer")
        if source_dtype == "bfloat":
            stored = em.op("bf", f"fptrunc float {value} to bfloat")
            value = em.op("f32", f"fpext bfloat {stored} to float")
        return value

    return emit_activation_seam(name, transducer, rows, simd_width=simd_width, subgroups=subgroups, row_groups=row_groups, cache_values=cache_values, eval_col=eval_col, cacheline_bytes=cacheline_bytes,
                                source_args=tuple(("buf_r", dtype, arg) for dtype, arg in zip(input_dtypes, names)))


def _page_pair(em, numel):
    em.emit("  %block = extractelement <2 x i32> %group, i64 0")
    base = em.i32_add(em.i32_shl("%block", 6), em.i32_shl("%lane", 1))
    for i in (base, em.i32_add(base, 1)):
        valid = em.i32_cmp("ult", i, numel) if numel % 64 else "true"
        yield i, valid


def _lower_page_map(prog, name):
    """One SIMD group applies the same bound page codecs to a map or an identity seam."""
    em = _AirFuncEmitter(name)
    spec = prog.page_map
    expr = spec.op
    indices = tuple(_page_pair(em, spec.lanes))
    args, pairs = [], []
    for k, (_, atom, page) in enumerate(spec.inputs):
        buf = ("X","Y","U","V")[k] if k < 4 else f"IN{k}"
        if page is not None:
            args.append(("buf_r", "i8", buf))
            em.emit_block(emit_codec_block_air(page, Direction.DECODE, "%"+buf, "%block", f"dec{k}"))
            pairs.append((f"%dec{k}_out_a", f"%dec{k}_out_b"))
        else:
            args.append(("buf_r", _atom_llvm_ty(atom)[1], buf))
            values = []
            for i, valid in indices:
                at = em.i32_sel(valid, i, 0)
                if k == 1 and expr.broadcast_mod:
                    at = em.op("yi", f"urem i32 {at}, {expr.broadcast_mod}")
                values.append(em.load_elem_f32("%"+buf, em.zext32(at), atom))
            pairs.append(values)
    if expr.phase:
        def gather(v, index, group):
            if group == 1: return v
            word = em.op("word", f"bitcast float {v} to i32")
            lane = em.i32_or(em.i32_and("%lane", 32-group), index)
            src = em.op("src", f"trunc i32 {lane} to i16")
            val = em.op("g", f"call i32 @air.simd_shuffle.i32(i32 {word}, i16 {src}) #15")
            return em.op("f", f"bitcast i32 {val} to float")
        def choose(values):
            v = values[0]
            for k, item in enumerate(values[1:], 1):
                v = em.f32_sel(em.i32_cmp("eq", em.i32_and("%lane",len(values)-1),k), item,v)
            return v
        result = expr.phase.emit(dict(zip(expr.input_vars,pairs,strict=True)), em.scalar_expr,
                                 lambda a: _emit_fast_sincos_f32(em, a),
                                 lambda y,x: em.op("arg", f"call float @air.fast_atan2.f32(float {y}, float {x}) #11"),
                                 gather, choose)
    else:
        result = [em.scalar_expr(expr.expr, dict(zip(expr.input_vars, values, strict=True))) for values in zip(*pairs)]
    dst = "Z" if isinstance(prog.op, PointwiseOp) else "Y"
    if spec.output is not None:
        args.append(("buf_w", "i8", dst))
        pair = tuple(em.op("pad", f"select i1 {valid}, float {v}, float 0.000000e+00")
                     for (_,valid),v in zip(indices,result,strict=True))
        em.emit_block(emit_codec_block_air(spec.output, Direction.ENCODE, "%"+dst, "%block", "enc", in_pair=pair))
    else:
        atom = spec.atom
        args.append(("buf_w", _atom_llvm_ty(atom)[1], dst))
        for (i, valid), v in zip(indices,result,strict=True):
            em.emit_if(valid, lambda: em.store_elem_f32("%"+dst, em.zext32(i), v, atom))
    ret = em.lbl("ret")
    em.br(ret)
    return em.finish_kernel((*args, ("lane", "", "lane"), ("group_u2", "", "group")), ret)


def _lower_pointwise_kernel(prog: TileMonoidProgram, kernel_name: str, plan: CanonicalEpiloguePlan, *, tile_plan: ParetoTilePlan | None = None) -> tuple[AirKernelSpec, str]:
    view = prog.inputs[0].layout if isinstance(prog.op, IndexMapOp) else None
    pw_op = PointwiseOp() if view is not None else prog.op
    if not isinstance(pw_op, PointwiseOp):
        raise TypeError(f"Expected PointwiseOp for AIR pointwise kernel, got {type(prog.op).__name__}")
    meta = dict(prog.metadata)
    numel = int(meta.get("numel", prog.batch * prog.m * prog.n))
    in_vars = pw_op.input_vars
    n_in = len(in_vars)
    _buf_pool = ("X", "Y", "U", "V")
    in_bufs = tuple(_buf_pool[i] if i < len(_buf_pool) else f"IN{i}" for i in range(n_in))
    x_atom = prog.inputs[0].primary_atom if prog.inputs else TensorAtom.BF16
    in_atoms = tuple(prog.inputs[i].primary_atom if i < len(prog.inputs) else x_atom for i in range(n_in))
    R_pw, C_pw = max(1, int(prog.batch) * max(1, int(prog.m))), max(1, int(prog.n))
    radix_pack, outlier_split_k = _parse_streaming_ext_meta(meta, C_pw, f"pointwise ({prog.name!r})")
    dz_thr, smb, sm_bm = _parse_skip_deadzone_meta(meta, C_pw)
    q_a_max = max(1, min(127, int(meta.get("q_a_max", 127) or 127)))
    do_fwht = bool(plan.emit_fwht64)
    do_qi8 = bool(_out_atom(prog, x_atom) == TensorAtom.INT8_SYM or plan.quantizes_i8 or radix_pack[0] > 1 or outlier_split_k > 0)
    o_atom = TensorAtom.INT8_SYM if do_qi8 else _out_atom(prog, x_atom)
    y_mod = max(0, int(pw_op.broadcast_mod or meta.get("y_mod", 0)))
    in_args = [("buf_r", _atom_llvm_ty(in_atoms[i])[1], in_bufs[i]) for i in range(n_in)]
    all_bf16 = all(a == TensorAtom.BF16 for a in in_atoms)

    def _eval_pw(em: _AirFuncEmitter, vals: Sequence[str], pfx: str = "pw") -> str:
        return em.scalar_expr(pw_op.expr, {in_vars[i]: vals[i] for i in range(n_in)}, pfx)

    def _pw_one(em: _AirFuncEmitter, rb: str, col: str, pfx: str) -> str:
        ci = em.i64_offset(rb, col, 1, f"{pfx}_i")
        yi = em.zext32(col, f"{pfx}_yi") if (n_in >= 2 and y_mod == C_pw and y_mod > 0) else ci
        vals = [em.load_elem_f32(f"%{in_bufs[i]}", yi if i == 1 else ci, in_atoms[i], f"{pfx}_v{i}") for i in range(n_in)]
        return _eval_pw(em, vals, pfx)

    def _pw_pair_bf16(em: _AirFuncEmitter, rb: str, col: str, pfx: str) -> tuple[str, str]:
        ci = em.i64_offset(rb, col, 1, f"{pfx}_i")
        yi = em.zext32(col, f"{pfx}_yi") if (n_in >= 2 and y_mod == C_pw and y_mod > 0) else ci
        pairs = [_load_bf16_pair_f32(em, f"%{in_bufs[i]}", yi if i == 1 else ci, f"{pfx}_v{i}") for i in range(n_in)]
        return _eval_pw(em, [p[0] for p in pairs], f"{pfx}a"), _eval_pw(em, [p[1] for p in pairs], f"{pfx}b")

    pw_nsg = max(1, min(8, int(tile_plan.num_subgroups))) if (tile_plan is not None and int(tile_plan.num_subgroups) > 0) else 4
    if do_fwht or do_qi8 or outlier_split_k > 0 or smb > 0 or radix_pack[0] >= 2:
        scale_mode = meta.get("scale_mode", ScaleGranularity.PER_ROW if do_qi8 else ScaleGranularity.BLOCK64)
        args_rw = tuple(in_args + [("buf_w", _atom_llvm_ty(o_atom)[1], "Z")] + ([("buf_w", "float", "SX")] if do_qi8 else []) + ([("buf_w", "bfloat", "O_hi")] if outlier_split_k > 0 else []) + ([("buf_rw", "i32", "K_MASK")] if smb > 0 else []) + ([("tid", "", "tid"), ("group_u2", "", "group")] if pw_nsg > 1 else [("lane", "", "lane"), ("group_u2", "", "group")]))
        rad_m = int(plan.rad_sign_mask) & ((1 << 64) - 1)
        is_inv_fwht_pw = any(op == PointwiseKind.IFWHT64 for op in (prog.epilogue_op_kinds or ())) or any(
            getattr(ep, "expr_kind", "") == "ifwht64" for ep in (meta.get("epilogue_ops") or ())
        )
        vec_in = all_bf16 and ((C_pw % 64) == 0) and ((outlier_split_k % 2) == 0)
        return _emit_row_transform_kernel(
            kernel_name, rows=R_pw, cols=C_pw, nsg=pw_nsg, args=args_rw, out_buf="%Z", scale_buf="%SX", out_atom=o_atom,
            do_fwht=do_fwht, do_qi8=do_qi8, scale_mode=scale_mode, q_a_max=q_a_max, outlier_split_k=outlier_split_k,
            rad_hoist_mask=((~rad_m) & ((1 << 64) - 1)) if (do_fwht and rad_m != 0) else None,
            use_tg_cache=((C_pw - outlier_split_k) <= 4096) if outlier_split_k > 0 else (bool(tile_plan.use_tg_cache) if tile_plan is not None else (C_pw <= 4096)),
            eval_col_fn=_pw_one, eval_pair_fn=_pw_pair_bf16 if vec_in else None, tg_pfx="pw",
            deadzone_thresh=dz_thr, skip_mask_block=smb, skip_mask_bm=sm_bm,
            is_inv_fwht=is_inv_fwht_pw,
            radix_pack_gen_cfg=(*radix_pack, q_a_max, None) if radix_pack[0] >= 2 else None,
        )

    args = in_args + [("buf_w", _atom_llvm_ty(o_atom)[1], "Z"), ("gid_u1", "", "gid")]
    em = _AirFuncEmitter(kernel_name)
    do_lbl, ret_blk = em.lbl("do_pw"), em.lbl("ret")
    em.cbr(em.i32_cmp("ult", "%gid", numel, "ok"), do_lbl, ret_blk)
    em.label(do_lbl)
    idx = em.zext32("%gid", "idx")
    y_idx = em.zext32(em.op("ygid", f"urem i32 %gid, {y_mod}"), "yidx") if (n_in >= 2 and y_mod > 0) else idx
    def index_expr(op: str, lhs: str, rhs: str) -> str:
        return em.op("src", f"{op} i64 {lhs}, {rhs}")
    vals = [em.load_elem_f32(f"%{in_bufs[i]}", prog.input_element_index(i, y_idx if i == 1 else idx, index_expr),
                             in_atoms[i], f"v{i}") for i in range(n_in)]
    res = _eval_pw(em, vals, "pw")
    em.store_elem_f32("%Z", idx, _emit_deadzone_f32(em, _emit_fused_epilogue_f32(em, res, plan, pfx="pwep"), dz_thr, "pwdz"), o_atom, "stz")
    em.br(ret_blk)
    return em.finish_kernel(tuple(args), ret_blk, max_wg=(int(tile_plan.num_subgroups) * 32) if (tile_plan is not None and int(tile_plan.num_subgroups) > 0) else 256)


def _lower_shift_prev_kernel(prog: TileMonoidProgram, kernel_name: str, plan: CanonicalEpiloguePlan, *, tile_plan: ParetoTilePlan | None = None) -> tuple[AirKernelSpec, str]:
    """Lower ``IndexMapOp(kind='shift_prev' | 'shift_next')`` along sequence axis."""
    meta = dict(prog.metadata)
    b_dim = max(1, int(meta.get("batch", prog.batch)))
    l_dim = max(1, int(meta.get("seq_len", prog.m)))
    d_dim = max(1, int(meta.get("d_state", prog.n)))
    numel = max(1, int(meta.get("numel", b_dim * l_dim * d_dim)))
    is_next = isinstance(prog.op, IndexMapOp) and prog.op.kind == IndexMapKind.SHIFT_NEXT
    x_atom = prog.inputs[0].primary_atom if prog.inputs else TensorAtom.BF16
    o_atom = _out_atom(prog, x_atom)
    args = (("buf_r", _atom_llvm_ty(x_atom)[1], "X"), ("buf_w", _atom_llvm_ty(o_atom)[1], "Z"), ("gid_u1", "", "gid"))
    em = _AirFuncEmitter(kernel_name)
    do_lbl, zero_lbl, nz_lbl, st_lbl, ret_blk = em.lbl("do_sp"), em.lbl("sp_z"), em.lbl("sp_nz"), em.lbl("sp_st"), em.lbl("ret")
    em.cbr(em.i32_cmp("ult", "%gid", numel, "ok"), do_lbl, ret_blk)
    em.label(do_lbl)
    idx = em.zext32("%gid", "idx")
    row_i = em.op("row", f"udiv i32 %gid, {d_dim}")
    t_i = em.op("t", f"urem i32 {row_i}, {l_dim}")
    em.cbr(em.i32_cmp("eq", t_i, (l_dim - 1) if is_next else 0, "is_edge"), zero_lbl, nz_lbl)
    em.label(zero_lbl)
    em.br(st_lbl)
    em.label(nz_lbl)
    src_g = em.op("sg", f"{'add' if is_next else 'sub'} i32 %gid, {d_dim}")
    pidx = em.zext32(src_g, "pidx")
    pval = em.load_elem_f32("%X", pidx, x_atom, "pv")
    em.br(st_lbl)
    em.label(st_lbl)
    res = em.op("sv", f"phi float [ 0.000000e+00, %{zero_lbl} ], [ {pval}, %{nz_lbl} ]")
    em.store_elem_f32("%Z", idx, _emit_fused_epilogue_f32(em, res, plan, pfx="spep"), o_atom, "stz")
    em.br(ret_blk)
    return em.finish_kernel(args, ret_blk, max_wg=(int(tile_plan.num_subgroups) * 32) if (tile_plan is not None and int(tile_plan.num_subgroups) > 0) else 256)


def _lower_rope_kernel(prog: TileMonoidProgram, kernel_name: str, plan: CanonicalEpiloguePlan, *, tile_plan: ParetoTilePlan | None = None) -> tuple[AirKernelSpec, str]:
    meta = dict(prog.metadata)
    rows, head_dim, total_rows = max(1, int(meta.get("rows", 1))), max(2, int(meta.get("head_dim", int(prog.n)))), max(1, int(prog.m))
    num_heads, half_d = max(1, int(meta.get("num_heads", max(1, total_rows // rows)))), max(1, head_dim // 2)
    sign = float(meta.get("rope_sign", -1.0 if meta.get("inverse", False) else 1.0))
    inline_tables = prog.rope is not None
    x_atom = prog.inputs[0].primary_atom if prog.inputs else TensorAtom.BF16
    o_atom = _out_atom(prog, x_atom)
    dyn_args: tuple[tuple[str, str, str], ...] = (
        (("buf_r", _atom_llvm_ty(x_atom)[1], "X"), ("buf_w", _atom_llvm_ty(o_atom)[1], "Y"), ("gid_u2", "", "group"))
        if inline_tables
        else (("buf_r", _atom_llvm_ty(x_atom)[1], "X"), ("buf_r", "float", "COS"), ("buf_r", "float", "SIN"), ("buf_w", _atom_llvm_ty(o_atom)[1], "Y"), ("gid_u2", "", "group"))
    )
    em = _AirFuncEmitter(kernel_name)
    ret_blk = em.extract_group_and_guard(2, (("pair_idx", half_d), ("rh_idx", total_rows)), do_pfx="do_rope")
    if inline_tables:
        if prog.rope.angle_rad is not None:
            theta_v = _f32_llvm_hex(float(prog.rope.angle_rad))
        else:
            r_pos = float(prog.rope.position)
            r_base = max(1.0001, float(prog.rope.base))
            ln_b_coeff = -2.0 * math.log(r_base) / float(max(2, head_dim))
            pj_f = em.op("pjf", "uitofp i32 %pair_idx to float")
            inv_f = em.air_f32("fast_exp", em.f32_mul(pj_f, _f32_llvm_hex(ln_b_coeff), "rlb"), pfx="rif")
            theta_v = em.f32_mul(_f32_llvm_hex(r_pos), inv_f, "rth")
        c, s_raw = _emit_fast_sincos_f32(em, theta_v, pfx="rinc")
    else:
        cs_idx = em.linear_offset_i64([("%rh_idx" if num_heads <= 1 else _emit_udiv_urem_const(em, "%rh_idx", num_heads, "rh")[0], half_d), ("%pair_idx", 1)], "csi")
        c, s_raw = em.load_elem_f32("%COS", cs_idx, TensorAtom.FP32, "cv"), em.load_elem_f32("%SIN", cs_idx, TensorAtom.FP32, "sv")
    s = em.f32_neg(s_raw, "sn") if sign < 0.0 else s_raw
    i0 = em.linear_offset_i64([("%rh_idx", head_dim), ("%pair_idx", 1)], "i0")
    i1 = em.i64_add_const(i0, half_d, "i1")
    x0, x1 = em.load_elem_f32("%X", i0, x_atom, "x0"), em.load_elem_f32("%X", i1, x_atom, "x1")
    em.store_elem_f32("%Y", i0, _emit_fused_epilogue_f32(em, em.f32_sub(em.f32_mul(x0, c, "x0c"), em.f32_mul(x1, s, "x1s"), "y0"), plan, pfx="ep0"), o_atom, "sy0")
    em.store_elem_f32("%Y", i1, _emit_fused_epilogue_f32(em, em.f32_add(em.f32_mul(x1, c, "x1c"), em.f32_mul(x0, s, "x0s"), "y1"), plan, pfx="ep1"), o_atom, "sy1")
    em.br(ret_blk)
    return em.finish_kernel(dyn_args, ret_blk, max_wg=(int(tile_plan.num_subgroups) * 32) if (tile_plan is not None and int(tile_plan.num_subgroups) > 0) else 64)


def _lower_repr_convert_kernel(prog: TileMonoidProgram, kernel_name: str, plan: CanonicalEpiloguePlan, *, tile_plan: ParetoTilePlan | None = None) -> tuple[AirKernelSpec, str]:
    R, C = max(1, int(prog.batch) * max(1, int(prog.m))), max(1, int(prog.n))
    n_blks, meta = (C + 63) // 64, dict(prog.metadata)
    src_a = prog.inputs[0].primary_atom if prog.inputs else TensorAtom.BF16
    dst_a = _out_atom(prog, src_a)
    needs_fwht, needs_gauge = bool(meta.get("needs_fwht", False) or plan.emit_fwht64), bool(meta.get("needs_gauge", False))
    inv_g = str(meta.get("src_gauge", "unit")).lower() != "unit" and str(meta.get("dst_gauge", "unit")).lower() == "unit"
    q_atoms = (TensorAtom.INT8_SYM, TensorAtom.INT4_SYM, TensorAtom.FP8_E4M3)
    src_b_rc = str(meta.get("src_basis", "identity")).strip().lower()
    dst_b_rc = str(meta.get("dst_basis", "identity")).strip().lower()
    is_inv_fwht = ("fwht" in src_b_rc and "fwht" not in dst_b_rc) or any(op == PointwiseKind.IFWHT64 for op in (prog.epilogue_op_kinds or ()))
    src_q, dst_q = src_a in q_atoms, dst_a in q_atoms
    rad_m = int(meta.get("rad_sign_mask", plan.rad_sign_mask)) & ((1 << 64) - 1)
    dz_thr, smb, sm_bm = _parse_skip_deadzone_meta(meta, C)

    vec_feasible = src_a == TensorAtom.BF16 and dst_a == TensorAtom.BF16 and not needs_gauge and (C % 64) == 0 and dz_thr <= 0.0 and smb == 0
    use_vec_4sg = bool(tile_plan.use_vec_4sg) and vec_feasible if tile_plan is not None else vec_feasible

    def _apply_fwht(em: _AirFuncEmitter, v0: str, v1: str, *, hoist: bool = True) -> tuple[str, str]:
        if not needs_fwht:
            return v0, v1
        if hoist and rad_m != 0:
            em.emit_block(_emit_rad_sign_hoist((~rad_m) & ((1 << 64) - 1)))
        return _row_fwht(em, v0, v1, rad_m != 0, is_inv_fwht)

    coh_in_va = bool(meta.get("coherent_in_va", False)) and (src_a == TensorAtom.BF16) and (not src_q) and (not needs_gauge)
    x_in_ty = "i64" if coh_in_va else _atom_llvm_ty(src_a)[1]
    x_buf_v = "%X_raw" if coh_in_va else "%X"
    if use_vec_4sg:
        args_v = (("buf_r", x_in_ty, "X"), ("buf_w", "bfloat", "Y"), ("tid", "", "tid"), ("group_u2", "", "group"))
        em = _AirFuncEmitter(kernel_name)
        if coh_in_va:
            _emit_va_deref_bf16(em, "%X", "%X_raw")
        ret_blk = em.extract_group_and_guard(2, (("blk_tg", max(1, (n_blks + 3) // 4)), ("row_idx", R)), do_pfx="do_rcv")
        em.emit("  %sg = lshr i32 %tid, 5\n  %lane = and i32 %tid, 31\n  %lane2 = shl nuw i32 %lane, 1")
        n_blk = em.i32_add(em.i32_shl("%blk_tg", 2, "btg4"), "%sg", "nblk")
        def _vec_body() -> None:
            idx64 = em.i64_offset(em.linear_offset_i64([("%row_idx", C)], "rb"), em.i32_add(em.i32_shl(n_blk, 6, "nb6"), "%lane2", "c0"), 1, "x0i")
            v0, v1 = _apply_fwht(em, *_load_bf16_pair_f32(em, x_buf_v, idx64, "rcx", coherent=coh_in_va))
            ov0 = em.op("ov0", f"insertelement <2 x bfloat> undef, bfloat {em.op('ob0', f'fptrunc float {v0} to bfloat')}, i64 0")
            ov = em.op("ov1", f"insertelement <2 x bfloat> {ov0}, bfloat {em.op('ob1', f'fptrunc float {v1} to bfloat')}, i64 1")
            yvp = em.op("yvp", f"bitcast bfloat addrspace(1)* {em.op('yp', f'getelementptr inbounds bfloat, bfloat addrspace(1)* %Y, i64 {idx64}')} to <2 x bfloat> addrspace(1)*")
            em.emit(f"  store <2 x bfloat> {ov}, <2 x bfloat> addrspace(1)* {yvp}, align 4")
        em.emit_if(em.i32_cmp("ult", n_blk, n_blks, "nbok"), _vec_body, pfx="vrc", done_lbl=ret_blk)
        return em.finish_kernel(args_v, ret_blk, max_wg=128)

    scale_mode = meta.get("scale_mode", ScaleGranularity.BLOCK64)
    rc_nsg = max(1, min(8, int(tile_plan.num_subgroups))) if (tile_plan is not None and int(tile_plan.num_subgroups) > 0) else 4
    rc_sys = [("tid", "", "tid"), ("group_u2", "", "group")] if rc_nsg > 1 else [("lane", "", "lane"), ("group_u2", "", "group")]
    rc_eval_one = (
        (lambda e, rb, k, p: _load_bf16_elem_f32_coh(e, x_buf_v, e.i64_offset(rb, k, 1, f"{p}_i"), p))
        if coh_in_va else
        (lambda e, rb, k, p: e.load_elem_f32("%X", e.i64_offset(rb, k, 1, f"{p}_i"), src_a, p))
    )
    oz_layout = meta.get("ozaki_layout")
    if dst_a == TensorAtom.INT8_SYM and isinstance(oz_layout, OzakiLayout):
        vec_oz = (src_a == TensorAtom.BF16) and ((C % 2) == 0)
        args_oz = tuple([("buf_r", x_in_ty, "X"), ("buf_w", "i8", "Y"), ("buf_w", "float", "SY_OUT")] + rc_sys)
        return _emit_row_transform_kernel(
            kernel_name, rows=R, cols=C, nsg=rc_nsg, args=args_oz, out_buf="%Y", scale_buf="%SY_OUT", tg_pfx="oz",
            eval_col_fn=rc_eval_one,
            eval_pair_fn=(lambda e, rb, col, p: _load_bf16_pair_f32(e, x_buf_v, e.i64_offset(rb, col, 1, f"{p}_i"), f"{p}_ozx", coherent=coh_in_va)) if vec_oz else None,
            ozaki_cfg=oz_layout,
            coherent_in_va=coh_in_va,
        )
    radix_pack, _ = _parse_streaming_ext_meta(meta, C, f"repr_convert ({prog.name!r})")
    q_a_max = max(1, min(127, int(meta.get("q_a_max", 127) or 127)))
    if dst_a == TensorAtom.INT8_SYM and q_a_max < 127 and scale_mode == ScaleGranularity.BLOCK64:
        scale_mode = ScaleGranularity.PER_ROW
    if not src_q and not needs_gauge and (
            dst_a == TensorAtom.INT8_SYM and (scale_mode == ScaleGranularity.PER_ROW or radix_pack[0] >= 2) or smb > 0):
        do_rc_qi8 = dst_a == TensorAtom.INT8_SYM
        args_pr = tuple([("buf_r", x_in_ty, "X"), ("buf_w", _atom_llvm_ty(dst_a)[1], "Y")] + ([("buf_w", "float", "SY_OUT")] if do_rc_qi8 else []) + ([("buf_rw", "i32", "K_MASK")] if smb > 0 else []) + rc_sys)
        vec_rc = (src_a == TensorAtom.BF16) and ((C % 64) == 0)
        return _emit_row_transform_kernel(
            kernel_name, rows=R, cols=C, nsg=rc_nsg, args=args_pr, out_buf="%Y", scale_buf="%SY_OUT", out_atom=dst_a,
            do_fwht=needs_fwht, do_qi8=do_rc_qi8, scale_mode=scale_mode, q_a_max=q_a_max, outlier_split_k=0,
            rad_hoist_mask=((~rad_m) & ((1 << 64) - 1)) if (needs_fwht and rad_m != 0) else None,
            use_tg_cache=bool(tile_plan.use_tg_cache) if tile_plan is not None else (C <= 4096),
            eval_col_fn=rc_eval_one,
            eval_pair_fn=(lambda e, rb, col, p: _load_bf16_pair_f32(e, x_buf_v, e.i64_offset(rb, col, 1, f"{p}_i"), f"{p}_rcx", coherent=coh_in_va)) if vec_rc else None,
            tg_pfx="rc", deadzone_thresh=dz_thr, skip_mask_block=smb, skip_mask_bm=sm_bm,
            coherent_in_va=coh_in_va, is_inv_fwht=is_inv_fwht,
            radix_pack_gen_cfg=(*radix_pack, q_a_max, None) if do_rc_qi8 and radix_pack[0] >= 2 else None,
        )

    args = [("buf_r", _atom_llvm_ty(src_a)[1], "X")] + ([("buf_r", "float", "SX_IN")] if src_q else []) + ([("buf_r", "float", "GAUGE")] if needs_gauge else []) + [("buf_w", _atom_llvm_ty(dst_a)[1], "Y")] + ([("buf_w", "float", "SY_OUT")] if dst_q else []) + [("lane", "", "lane"), ("group_u2", "", "group")]
    em = _AirFuncEmitter(kernel_name)
    ret_blk = em.extract_group_and_guard(2, (("n_blk", n_blks), ("row_idx", R)), do_pfx="do_rc")
    rbase, bflat = em.linear_offset_i64([("%row_idx", C)], "rb"), em.linear_offset_i64([("%row_idx", n_blks), ("%n_blk", 1)], "bf")
    em.emit("  %lane2 = shl nuw i32 %lane, 1")
    c0 = em.i32_add(em.i32_shl("%n_blk", 6, "nb6"), "%lane2", "c0")
    c1 = em.i32_or(c0, 1, "c1")
    ok0, ok1 = em.i32_cmp("ult", c0, C, "ok0"), em.i32_cmp("ult", c1, C, "ok1")
    v0 = em.emit_if_val(ok0, lambda: em.load_elem_f32("%X", em.i64_offset(rbase, c0, 1, "x0i"), src_a, "x0"), _F32_ZERO, pfx="v0")
    v1 = em.emit_if_val(ok1, lambda: em.load_elem_f32("%X", em.i64_offset(rbase, c1, 1, "x1i"), src_a, "x1"), _F32_ZERO, pfx="v1")
    if src_q:
        s_idx = em.zext32("%row_idx", "sr64") if meta.get("src_scale_mode", ScaleGranularity.NONE) == ScaleGranularity.PER_ROW else bflat
        sxi = em.load_elem_f32("%SX_IN", s_idx, TensorAtom.FP32, "sxi")
        v0, v1 = em.f32_mul(v0, sxi, "d0"), em.f32_mul(v1, sxi, "d1")
    if needs_gauge:
        gfn = em.f32_div if inv_g else em.f32_mul
        v0 = gfn(v0, em.emit_if_val(ok0, lambda: em.load_elem_f32("%GAUGE", em.zext32(c0, "g0i"), TensorAtom.FP32, "g0"), _F32_ONE, pfx="gv0"), "g0r")
        v1 = gfn(v1, em.emit_if_val(ok1, lambda: em.load_elem_f32("%GAUGE", em.zext32(c1, "g1i"), TensorAtom.FP32, "g1"), _F32_ONE, pfx="gv1"), "g1r")
    v0, v1 = _apply_fwht(em, v0, v1)
    if dz_thr > 0.0:
        v0, v1 = _emit_deadzone_f32(em, v0, dz_thr, "rcdz0"), _emit_deadzone_f32(em, v1, dz_thr, "rcdz1")
    if dst_q:
        v0, v1 = _emit_block_quant_pair(em, v0, v1, 448.0 if dst_a == TensorAtom.FP8_E4M3 else 127.0, "%SY_OUT", bflat, "rcq")
    em.emit_if(ok0, lambda: em.store_elem_f32("%Y", em.i64_offset(rbase, c0, 1, "y0i"), v0, dst_a, "s0"), pfx="st0")
    em.emit_if(ok1, lambda: em.store_elem_f32("%Y", em.i64_offset(rbase, c1, 1, "y1i"), v1, dst_a, "s1"), pfx="st1", done_lbl=ret_blk)
    return em.finish_kernel(tuple(args), ret_blk)


def _lower_recurrent_carry(prog: TileMonoidProgram, kname: str, plan: CanonicalEpiloguePlan, *, tile_plan: ParetoTilePlan | None = None) -> tuple[AirKernelSpec, str]:
    del tile_plan
    meta = dict(prog.metadata)
    R, D = max(1, int(prog.batch) * max(1, int(prog.m))), max(1, int(prog.n))
    n_blks, has_decay = max(1, (D + 63) // 64), len(prog.inputs) >= 5
    one_minus_decay, zero_carry_in = bool(meta.get("one_minus_decay", False)), bool(meta.get("zero_carry_in", False))
    hb_atom = prog.inputs[0].primary_atom if len(prog.inputs) >= 1 else TensorAtom.BF16
    u_atom = prog.inputs[3].primary_atom if len(prog.inputs) >= 4 else TensorAtom.BF16
    a_atom = prog.inputs[4].primary_atom if has_decay else TensorAtom.BF16
    sc_hint = str(meta.get("scale_dtype", "")).strip().lower()
    sc_ty, sc_al = ("half", 2) if sc_hint in ("f16", "fp16", "half") else (("bfloat", 2) if (len(prog.inputs) >= 3 and prog.inputs[2].primary_atom == TensorAtom.BF16 and sc_hint not in ("f32", "fp32", "float")) else ("float", 4))

    em = _AirFuncEmitter(kname)
    args = [("buf_r", _atom_llvm_ty(hb_atom)[1], "H_base_in"), ("buf_r", "i8", "H_carry_in"), ("buf_r", sc_ty, "H_scale_in"), ("buf_r", _atom_llvm_ty(u_atom)[1], "U_in")] + ([("buf_r", _atom_llvm_ty(a_atom)[1], "A_in")] if has_decay else []) + [("buf_w", "bfloat", "H_base_out"), ("buf_w", "i8", "H_carry_out"), ("buf_w", sc_ty, "H_scale_out"), ("lane", "", "lane"), ("group_u2", "", "group")]
    ret = em.extract_group_and_guard(2, (("blk", n_blks), ("row_idx", R)), do_pfx="rc")
    rb, bf = em.linear_offset_i64([("%row_idx", D)], "rb"), em.linear_offset_i64([("%row_idx", n_blks), ("%blk", 1)], "bf")
    em.emit("  %lane2 = shl nuw i32 %lane, 1")
    c0 = em.i32_add(em.i32_shl("%blk", 6, "b6"), "%lane2", "c0")
    c1 = em.i32_or(c0, 1, "c1")
    ok0, ok1 = em.i32_cmp("ult", c0, D, "ok0"), em.i32_cmp("ult", c1, D, "ok1")
    sc_raw = em.op("scr", f"load {sc_ty}, {sc_ty} addrspace(1)* {em.op('scp', f'getelementptr inbounds {sc_ty}, {sc_ty} addrspace(1)* %H_scale_in, i64 {bf}')}, align {sc_al}")
    hs = sc_raw if sc_ty == "float" else em.op("hs", f"fpext {sc_ty} {sc_raw} to float")

    def _step_elem(col: str, ok: str, t: str) -> tuple[str, str]:
        eidx = em.i64_offset(rb, col, 1, f"ei{t}")
        def _compute() -> str:
            hb = em.load_elem_f32("%H_base_in", eidx, hb_atom, f"hb{t}")
            h_full = hb if zero_carry_in else em.f32_fma(hb, em.load_elem_f32("%H_carry_in", eidx, TensorAtom.INT8_SYM, f"hc{t}"), hs, f"hf{t}")
            u = em.load_elem_f32("%U_in", eidx, u_atom, f"u{t}")
            if has_decay:
                dv = em.load_elem_f32("%A_in", eidx, a_atom, f"d{t}")
                s = em.f32_fma(u, em.f32_sub(_F32_ONE, dv, f"omd{t}") if one_minus_decay else dv, h_full, f"s{t}")
            else:
                s = em.f32_add(h_full, u, f"s{t}")
            s = _emit_fused_epilogue_f32(em, s, plan, pfx=f"rcep{t}")
            ob_bf = em.op(f"ob{t}", f"fptrunc float {s} to bfloat")
            em.emit(f"  store bfloat {ob_bf}, bfloat addrspace(1)* {em.op(f'obp{t}', f'getelementptr inbounds bfloat, bfloat addrspace(1)* %H_base_out, i64 {eidx}')}, align 2")
            return em.f32_sub(s, em.op(f"obf{t}", f"fpext bfloat {ob_bf} to float"), f"rem{t}", fast=False)
        return eidx, em.emit_if_val(ok, _compute, _F32_ZERO, pfx=f"el{t}")

    eidx0, rem0 = _step_elem(c0, ok0, "0")
    eidx1, rem1 = _step_elem(c1, ok1, "1")
    amax = em.air_f32("simd_max", em.air_fmax(em.air_f32("fast_fabs", rem0, pfx="ar0"), em.air_f32("fast_fabs", rem1, pfx="ar1"), "lmx"), attr="#15", pfx="amax")
    new_sc = em.air_fmax(em.f32_div(amax, _f32_llvm_hex(127.0), "scd"), _f32_llvm_hex(1.0e-12), "nsc")
    def _st_sc() -> None:
        os_v = new_sc if sc_ty == "float" else em.op("osc", f"fptrunc float {new_sc} to {sc_ty}")
        em.emit(f"  store {sc_ty} {os_v}, {sc_ty} addrspace(1)* {em.op('osp', f'getelementptr inbounds {sc_ty}, {sc_ty} addrspace(1)* %H_scale_out, i64 {bf}')}, align {sc_al}")
    em.emit_if(em.i32_cmp("eq", "%lane", 0, "l0"), _st_sc, pfx="ws")
    inv_sc, lo_c, hi_c = em.f32_div(_F32_ONE, new_sc, "isc"), _f32_llvm_hex(-127.0), _f32_llvm_hex(127.0)
    for ok, eidx, rem, tg in ((ok0, eidx0, rem0, "0"), (ok1, eidx1, rem1, "1")):
        def _st_q(ei: str = eidx, rv: str = rem, t: str = tg) -> None:
            qc = em.air_fclamp(em.air_f32("fast_rint", em.f32_mul(rv, inv_sc, f"qf{t}"), pfx=f"qr{t}"), lo_c, hi_c, f"qc{t}")
            em.emit(f"  store i8 {em.op(f'qi{t}', f'call i8 @air.convert.s.i8.f.f32(float {qc}) #11')}, i8 addrspace(1)* {em.op(f'cp{t}', f'getelementptr inbounds i8, i8 addrspace(1)* %H_carry_out, i64 {ei}')}, align 1")
        em.emit_if(ok, _st_q, pfx=f"wq{tg}")
    em.br(ret)
    return em.finish_kernel(tuple(args), ret)


# ---------------------------------------------------------------------------
# 7. Executable ScalarExpr / MonoidCombineIR Lowerers & Structural Dispatcher
# ---------------------------------------------------------------------------

def _lower_generic_row_fold_air(
    prog: TileMonoidProgram, kernel_name: str, plan: CanonicalEpiloguePlan,
) -> tuple[AirKernelSpec, str]:
    """Generic AIR compiler for ANY 0-contract ``MonoidCombineIR`` row reduction."""
    cir: MonoidCombineIR = prog.monoid.resolved_combine_ir
    B, M, K = max(1, int(prog.batch)), max(1, int(prog.m)), max(1, int(prog.k))
    n_out = max(1, len(cir.finalize_exprs))
    x_atom = prog.inputs[0].primary_atom if prog.inputs else TensorAtom.BF16
    o_atom = _out_atom(prog, TensorAtom.FP32)
    em = _AirFuncEmitter(kernel_name)
    dyn_args = (("buf_r", _atom_llvm_ty(x_atom)[1], "X"), ("buf_w", _atom_llvm_ty(o_atom)[1], "O"), ("lane", "", "lane"), ("group_u2", "", "group"))
    ret = em.extract_group_and_guard(2, (("row_idx", M), ("b_idx", B)), do_pfx="do_rf")
    x_base = em.linear_offset_i64([("%b_idx", M * K), ("%row_idx", K)], "rfxb")
    o_base = em.linear_offset_i64([("%b_idx", M * n_out), ("%row_idx", n_out)], "rfob")
    init_carried = tuple((f"c{i}", "float", _f32_llvm_hex(float(idv))) for i, idv in enumerate(cir.identities))
    scale_v = float(dict(prog.metadata).get("scale", 1.0))

    def _step(k_phi: str, carried: tuple[str, ...]) -> tuple[str, ...]:
        xv = em.load_elem_f32("%X", em.i64_offset(x_base, k_phi, 1, "rfxi"), x_atom, "rfx")
        if scale_v != 1.0:
            xv = em.f32_mul(xv, _f32_llvm_hex(scale_v), "rfxs")
        lifted = [em.scalar_expr(le, {"x": xv}, f"rfl{i}") for i, le in enumerate(cir.lift_exprs)]
        env: dict[str, str] = {"x": xv}
        for ci, cn in enumerate(cir.scalar_carriers):
            env[f"a_{cn}"] = carried[ci]
            env[f"b_{cn}"] = lifted[ci]
        return tuple(em.scalar_expr(ce, env, f"rfc{i}") for i, ce in enumerate(cir.combine_exprs))

    state = _emit_c1_simd_butterfly_reduce(em, cir, em.emit_for_loop("%lane", K, 32, _step, carried=init_carried, pfx="rflp"), "rfbf", xor_masks=(16, 8, 4, 2, 1))

    fenv = {cn: state[ci] for ci, cn in enumerate(cir.scalar_carriers)}
    fenv["count_n"] = _f32_llvm_hex(float(K))

    def _store_out() -> None:
        for oi, fe in enumerate(cir.finalize_exprs):
            ov = _emit_fused_epilogue_f32(em, em.scalar_expr(fe, fenv, f"rff{oi}"), plan, pfx=f"rfep{oi}")
            em.store_elem_f32("%O", em.i64_add_const(o_base, oi, f"rfoi{oi}"), ov, o_atom, f"rfst{oi}")

    em.emit_if(em.i32_cmp("eq", "%lane", 0, "rfl0"), _store_out, pfx="rfw", done_lbl=ret)
    return em.finish_kernel(dyn_args, ret)


def _lower_generic_streaming_2c_air(
    prog: TileMonoidProgram, kernel_name: str, plan: CanonicalEpiloguePlan | None,
) -> tuple[AirKernelSpec, str]:
    """Generic AIR compiler for ANY 2-contract streaming ``MonoidCombineIR`` fold (not just softmax)."""
    cir: MonoidCombineIR = prog.monoid.resolved_combine_ir
    assert cir.vector_update is not None and cir.vector_finalize is not None
    qk_node, pv_node, score_map = _extract_attn_contracts(prog, prog.monoid.combine_kind)
    B, Q_len, KV_len, D_k, D_v = int(prog.batch), int(qk_node.m), int(qk_node.n), int(qk_node.k), int(pv_node.n)
    q_atom, k_atom, v_atom, o_atom = qk_node.lhs.primary_atom, qk_node.rhs.primary_atom, pv_node.rhs.primary_atom, _out_atom(prog)
    em = _AirFuncEmitter(kernel_name)
    dyn_args = (
        ("buf_r", _atom_llvm_ty(q_atom)[1], "Q"), ("buf_r", _atom_llvm_ty(k_atom)[1], "K"),
        ("buf_r", _atom_llvm_ty(v_atom)[1], "V"), ("buf_w", _atom_llvm_ty(o_atom)[1], "O"),
        ("lane", "", "lane"), ("group_u2", "", "group"),
    )
    ret_blk = em.extract_group_and_guard(2, (("q_idx", Q_len), ("b_idx", B)), do_pfx="do_s2c")
    q_base = em.linear_offset_i64([("%b_idx", Q_len * D_k), ("%q_idx", D_k)], "s2qb")
    k_b_base = em.linear_offset_i64([("%b_idx", KV_len * D_k)], "s2kb")
    v_b_base = em.linear_offset_i64([("%b_idx", KV_len * D_v)], "s2vb")
    o_base = em.linear_offset_i64([("%b_idx", Q_len * D_v), ("%q_idx", D_v)], "s2ob")
    o_slots = em.alloc_f32_slots((D_v + 31) // 32, "s2o")
    init_carried = tuple((f"c{i}", "float", _f32_llvm_hex(float(idv))) for i, idv in enumerate(cir.identities))

    def _kv_step(k_phi: str, carried: tuple[str, ...]) -> tuple[str, ...]:
        guard_ok = _emit_affine_guard_i1(em, score_map.guard, "%q_idx", k_phi, "s2g", interior_unmasked=_prog_interior_unmasked(prog), k_bound_known=KV_len) if score_map else "true"

        def _do_tok() -> tuple[str, ...]:
            score = _emit_contract_dot_f32(em, "%Q", q_base, 1, q_atom, "%K", em.i64_offset(k_b_base, k_phi, D_k, "s2kr"), 1, k_atom, D_k, cooperative_simd=True, pfx="s2qk")
            if score_map is not None:
                score = _emit_map_coord_value_f32(em, score_map, score, "s2sm")
            lifted = [em.scalar_expr(le, {"x": score}, f"s2l{i}") for i, le in enumerate(cir.lift_exprs)]
            env: dict[str, str] = {"x": score}
            for ci, cn in enumerate(cir.scalar_carriers):
                env[f"a_{cn}"] = carried[ci]
                env[f"b_{cn}"] = lifted[ci]
            new_state = tuple(em.scalar_expr(ce, env, f"s2c{i}") for i, ce in enumerate(cir.combine_exprs))
            for ci, cn in enumerate(cir.scalar_carriers):
                env[f"new_{cn}"] = new_state[ci]
            assert cir.vector_update is not None
            alpha = em.scalar_expr(cir.vector_update[0], env, "s2al")
            beta = em.scalar_expr(cir.vector_update[1], env, "s2bt")
            _emit_pv_strided_accum(em, "%V", em.i64_offset(v_b_base, k_phi, D_v, "s2vr"), v_atom, D_v, o_slots, alpha, beta, "s2pv")
            return new_state

        return em.emit_if_vals(guard_ok, _do_tok, tuple(("float", cv) for cv in carried), pfx="s2ig")

    fin_state = em.emit_for_loop(0, KV_len, 1, _kv_step, carried=init_carried, pfx="s2kv")
    fenv = {cn: fin_state[ci] for ci, cn in enumerate(cir.scalar_carriers)}
    fenv["count_n"] = _f32_llvm_hex(float(KV_len))
    for sl_i, sl in enumerate(o_slots):
        d_idx = "%lane" if sl_i == 0 else em.i32_add("%lane", sl_i * 32, f"s2d{sl_i}")

        def _store_d(sl_v: str = sl, di: str = d_idx, idx_i: int = sl_i) -> None:
            raw_o = em.load_slot(sl_v, f"s2ov{idx_i}")
            assert cir.vector_finalize is not None
            fin_o = em.scalar_expr(cir.vector_finalize, {**fenv, cir.vector_carrier_name: raw_o}, f"s2f{idx_i}")
            out_v = _emit_fused_epilogue_f32(em, fin_o, plan, pfx=f"s2ep{idx_i}") if plan is not None else fin_o
            em.store_elem_f32("%O", em.i64_offset(o_base, di, 1, f"s2oi{idx_i}"), out_v, o_atom, f"s2st{idx_i}")

        em.emit_if(em.i32_cmp("ult", d_idx, D_v, f"s2dok{sl_i}"), _store_d, pfx=f"s2dw{sl_i}")
    em.br(ret_blk)
    return em.finish_kernel(dyn_args, ret_blk)


def _compute_tile_air_launch_contract(
    spec: AirKernelSpec, prog: TileMonoidProgram, eff_plan: ParetoTilePlan | None, *,
    split_stage: int, min_smem: int,
) -> KernelLaunchContract:
    wg = max(1, int(spec.max_wg_size))
    b, m, n = max(1, int(prog.batch)), max(1, int(prog.m)), max(1, int(prog.n))
    p_meta = dict(prog.metadata)
    splits = max(1, int(p_meta.get("split_factor", eff_plan.split_factor if eff_plan is not None else prog.fold.split_factor)))
    raw_rp = p_meta.get("radix_pack", (1, 1))
    rp_rows = max(1, int(raw_rp[0])) if isinstance(raw_rp, (tuple, list)) and len(raw_rp) == 2 else 1
    cdiv = lambda a, d: (int(a) + int(d) - 1) // max(1, int(d))
    arg_schema = tuple(spec.dyn_args)
    scratch_ov: list[tuple[str, str, int]] = []
    if (page_map := prog.page_map) is not None:
        grid = (page_map.blocks, 1, 1)
    elif split_stage == SplitStage.PARTIAL:
        if prog.monoid.resolved_combine_ir.has_vector_carrier:
            dv = max(1, int(p_meta.get("D_v", n)))
            scratch_ov = [("PARTIAL_O", "splitkv_partial", b * splits * m * dv * 4), ("PARTIAL_LSE", "splitkv_lse", b * splits * m * 4)]
        else:
            scratch_ov = [("PARTIAL_LSE", "splitkv_lse", b * splits * m * 4)]
        grid = (m, splits, b)
    elif split_stage == SplitStage.FINAL:
        if prog.monoid.resolved_combine_ir.has_vector_carrier:
            dv = max(1, int(p_meta.get("D_v", n)))
            scratch_ov = [("PARTIAL_O", "splitkv_partial", b * splits * m * dv * 4), ("PARTIAL_LSE", "splitkv_lse", b * splits * m * 4)]
        else:
            scratch_ov = [("PARTIAL_LSE", "splitkv_lse", b * splits * m * 4)]
        grid = (m, b, 1)
    elif prog.indirect_domain is not None and prog.indirect_domain.mode == IndirectMode.RAGGED_EP:
        grid = (cdiv(n, 32), max(1, int(p_meta.get("num_ranks", prog.indirect_domain.group_count)) if prog.indirect_domain.direction is IndirectDirection.DISPATCH else m), 1)
    elif isinstance(prog.op, IndexMapOp) and prog.op.kind in (IndexMapKind.SHIFT_PREV, IndexMapKind.SHIFT_NEXT):
        sp_nel = max(1, int(p_meta.get("numel", b * m * n)))
        grid = (cdiv(sp_nel, wg), 1, 1)
    elif isinstance(prog.op, RowFoldOp) and prog.op.is_euclidean_norm:
        grid = (cdiv(m, rp_rows), b, 1)
    elif prog.is_two_contract_stream or prog.is_c1_row_fold or (not prog.has_contraction and not prog.is_elementwise_map and not prog.is_interval_scan):
        grid = (m, b, 1)
    elif isinstance(prog.op, ScanOp) and not prog.op.is_single_step:
        grid = (cdiv(n, 32), b, 1) if not prog.op.is_matrix_scan else (n, b, 1)
    elif isinstance(prog.op, FrameCastOp) and prog.op.is_rope:
        grid = (cdiv(max(1, n // 2), wg), b * m, 1)
    elif isinstance(prog.op, FrameCastOp) and not prog.op.is_rope:
        is_v4 = bool(eff_plan.use_vec_4sg) if eff_plan is not None else (wg == 128)
        has_km = any(anm == "K_MASK" for _, _, anm in arg_schema)
        qa_m = max(1, min(127, int(p_meta.get("q_a_max", 127) or 127)))
        grid = (cdiv(b * m, rp_rows), 1, 1) if (rp_rows > 1 or has_km or qa_m < 127 or p_meta.get("scale_mode", ScaleGranularity.NONE) == ScaleGranularity.PER_ROW) else (cdiv(cdiv(n, 64), 4) if is_v4 else cdiv(n, 64), b * m, 1)
    elif any(ak == "gid_u1" for ak, _, _ in arg_schema):
        grid = (cdiv(b * m * n, wg), 1, 1)
    elif any(ak == "group_u2" for ak, _, _ in arg_schema) and any(ak == "tid" for ak, _, _ in arg_schema):
        grid = (cdiv(b * m, rp_rows), 1, 1)
    else:
        grid = (cdiv(n, 64), b * m, 1)
    return KernelLaunchContract(
        kernel_name=spec.name, effects=spec.effects,
        required_block_dim=(wg, 1, 1),
        min_smem_bytes=min_smem,
        min_ptr_align_bytes=16,
        launch_grid=(max(1, int(grid[0])), max(1, int(grid[1])), max(1, int(grid[2]))),
        arg_schema=arg_schema,
        scratch_overrides=tuple(scratch_ov),
    )


def _make_report(
    spec: AirKernelSpec, fn_ir: str, mk: MonoidKind, alg_cls: int, *, has_contract: bool = False,
    has_fwht64: bool = False, skip_fwht: bool = False, metallib_bytes: int = 0,
    weight_bpe: float | None = None, kv_bpe: float | None = None,
    tile_m: int = 0, tile_n: int = 0, indirect_mode: str = "", is_dual_view_kv: bool = False,
    num_strata: int = 1, split_stage: int = 0, min_smem: int = 0, xor_masks: tuple[int, ...] = (), swz_bits: int = 0,
    launch_contract: KernelLaunchContract | None = None,
) -> TileAirLoweringReport:
    lc = launch_contract if launch_contract is not None else KernelLaunchContract(
        kernel_name=spec.name, required_block_dim=(max(1, int(spec.max_wg_size)), 1, 1),
        min_smem_bytes=min_smem, min_ptr_align_bytes=16, arg_schema=tuple(spec.dyn_args),
    )
    return TileAirLoweringReport(
        kernel_name=spec.name, monoid_kind=mk, alg_class=alg_cls, has_contract=has_contract, has_fwht64=has_fwht64,
        skip_fwht=skip_fwht, ir_lines=len(fn_ir.splitlines()), metallib_bytes=metallib_bytes, max_wg_size=spec.max_wg_size,
        arg_schema=spec.dyn_args, weight_codec_bpe=weight_bpe, kv_codec_bpe=kv_bpe,
        tile_m=tile_m, tile_n=tile_n, indirect_mode=indirect_mode, is_dual_view_kv=is_dual_view_kv, num_strata=num_strata,
        launch_contract=lc, split_stage=split_stage, row_reduce_xor_masks=xor_masks, sram_swizzle_bits=swz_bits, air_ir=fn_ir,
    )


def _lower_program_into_builder(
    mb: AirModuleBuilder, prog: TileMonoidProgram, *, kernel_name: str | None = None, epilogue_expr: TileOpExpr | None = None,
    weight_codec: CodecExpr | None = None, kv_codec: CodecExpr | None = None, skip_fwht: bool = False,
    plan: ParetoTilePlan | None = None, node: NodeArch | None = None,
) -> TileAirLoweringReport:
    del node
    eff_plan = plan if plan is not None else prog.selected_plan
    meta = dict(prog.metadata)
    coh_sfx = "_cohva" if bool(meta.get("coherent_in_va", False)) else ""
    kname, ep_plan = _sanitize_ident(kernel_name or f"air_tm_{prog.name}{coh_sfx}"), resolve_canonical_epilogue(prog, epilogue_expr)
    contracts, _ = _find_nodes(prog.fold)
    cir = prog.monoid.resolved_combine_ir
    mp = classify_monoid_algebra(cir)
    alg_cls, mk = int(prog.monoid.alg_class), prog.monoid.combine_kind
    split_stage = int(prog.split_stage or 0)
    op = prog.op

    eff_skip_fwht = bool(skip_fwht or ep_plan.skip_fwht or meta.get("skip_fwht", False))
    eff_wc, eff_kc = (weight_codec if weight_codec is not None else prog.weight_codec), (kv_codec if kv_codec is not None else prog.kv_codec)
    weight_micro = lower_codec_expr(eff_wc, direction=Direction.DECODE, skip_fwht=eff_skip_fwht) if eff_wc is not None else None
    kv_micro = lower_codec_expr(eff_kc, direction=Direction.DECODE, skip_fwht=eff_skip_fwht) if eff_kc is not None else None

    from .tile_monoid_ir import reject_dense_int8_materialization
    reject_dense_int8_materialization(prog)
    global _ACTIVE_STRICT_IEEE, _ACTIVE_UNIFORM_VALUES
    prev_strict = _ACTIVE_STRICT_IEEE
    prev_uniform = _ACTIVE_UNIFORM_VALUES
    _ACTIVE_STRICT_IEEE = _prog_requires_strict_ieee(prog)
    _ACTIVE_UNIFORM_VALUES = frozenset(prog.uniform_values)
    try:
        ind = prog.indirect_domain
        if split_stage == SplitStage.PARTIAL:
            if cir.is_standard_online_softmax():
                if ind is not None and ind.mode == IndirectMode.PAGED_KV:
                    spec, fn_ir = _lower_indirect_paged_kv_kernel(prog, kname, None, kv_micro=kv_micro, tile_plan=eff_plan, is_split_stage1=True)
                elif prog.dual_view_kv is not None and kv_micro is None:
                    spec, fn_ir = _lower_c1_online_softmax_dual_view_kernel(prog, kname, ep_plan, tile_plan=eff_plan)
                else:
                    spec, fn_ir = _emit_c1_online_softmax_streaming(prog, kname, None, kv_micro=kv_micro, is_split_stage1=True, tile_plan=eff_plan)
            elif cir == ONLINE_LSE_COMBINE_IR:
                spec, fn_ir = _lower_split_c1_lse_stage1_kernel(prog, kname)
            else:
                raise ValueError(f"Unsupported SplitReduction Stage 1 monoid: alg_class={alg_cls}, combine_ir={cir!r}")
        elif split_stage == SplitStage.FINAL:
            if cir.is_standard_online_softmax():
                spec, fn_ir = _lower_split_c1_softmax_stage2_kernel(prog, kname, ep_plan)
            elif cir == ONLINE_LSE_COMBINE_IR:
                spec, fn_ir = _lower_split_c1_lse_stage2_kernel(prog, kname)
            else:
                raise ValueError(f"Unsupported SplitReduction Stage 2 monoid: alg_class={alg_cls}, combine_ir={cir!r}")
        elif ind is not None:
            if ind.mode == IndirectMode.PAGED_KV:
                spec, fn_ir = _lower_indirect_paged_kv_kernel(prog, kname, ep_plan, kv_micro=kv_micro, tile_plan=eff_plan)
            elif ind.mode == IndirectMode.RAGGED_EP:
                spec, fn_ir = _lower_indirect_ragged_ep_kernel(prog, kname, ep_plan)
            else:
                raise ValueError(f"Unsupported SIMT IndirectTileDomain mode {ind.mode!r}; grouped_moe lowers exclusively via APPLE_NAX")
        elif isinstance(op, ScanOp) and op.is_single_step:
            spec, fn_ir = _lower_recurrent_carry(prog, kname, ep_plan, tile_plan=eff_plan)
        elif not contracts and isinstance(op, RowFoldOp) and (op.is_euclidean_norm or op.is_bwd):
            is_bwd = op.is_bwd or (prog is not None and prog.ad_phase == ADPhase.BACKWARD)
            spec, fn_ir = (_lower_rms_norm_bwd_kernel if is_bwd else _lower_rms_norm_kernel)(prog, kname, ep_plan, tile_plan=eff_plan)
        elif prog.page_map is not None:
            spec, fn_ir = _lower_page_map(prog, kname)
        elif not contracts and isinstance(op, FrameCastOp) and op.is_rope:
            spec, fn_ir = _lower_rope_kernel(prog, kname, ep_plan, tile_plan=eff_plan)
        elif not contracts and isinstance(op, FrameCastOp) and not op.is_rope:
            spec, fn_ir = _lower_repr_convert_kernel(prog, kname, ep_plan, tile_plan=eff_plan)
        elif not contracts and isinstance(op, IndexMapOp) and op.kind in (IndexMapKind.SHIFT_PREV, IndexMapKind.SHIFT_NEXT):
            spec, fn_ir = _lower_shift_prev_kernel(prog, kname, ep_plan, tile_plan=eff_plan)
        elif not contracts and prog.is_elementwise_map:
            spec, fn_ir = _lower_pointwise_kernel(prog, kname, ep_plan, tile_plan=eff_plan)
        elif len(contracts) >= 2 and cir.has_vector_carrier:
            if cir.is_standard_online_softmax():
                spec, fn_ir = _lower_c1_online_softmax_kernel(prog, kname, ep_plan, kv_micro=kv_micro, tile_plan=eff_plan)
            else:
                spec, fn_ir = _lower_generic_streaming_2c_air(prog, kname, ep_plan)
        elif contracts and alg_cls == ALG_C0_COMM:
            raise ValueError(f"Apple C0 contractions ({prog.name!r}) lower exclusively via canonical APPLE_NAX in air_emitter.py")
        elif cir in (ONLINE_LSE_COMBINE_IR, WELFORD_COMBINE_IR):
            spec, fn_ir = _lower_c1_row_reduce_kernel(prog, kname, ep_plan)
        elif alg_cls in (ALG_C0_COMM, ALG_C1_LIFTED) and not contracts:
            spec, fn_ir = _lower_generic_row_fold_air(prog, kname, ep_plan)
        elif mp.is_affine_scan:
            spec, fn_ir = _lower_c2_affine_scan_kernel(prog, kname, ep_plan)
        elif mp.is_matrix_scan:
            spec, fn_ir = _lower_c2_matrix_scan_kernel(prog, kname, ep_plan)
        else:
            raise ValueError(f"Unsupported TileMonoidProgram monoid: alg_class={alg_cls}, combine_ir={cir!r}")
    finally:
        _ACTIVE_STRICT_IEEE = prev_strict
        _ACTIVE_UNIFORM_VALUES = prev_uniform

    xor_masks = _resolve_row_reduce_xor_masks(32)
    spec = mb._register(spec, fn_ir)
    fn_ir = spec.air_ir
    min_smem = max(0, int(eff_plan.sram_bytes)) if eff_plan is not None else 0
    lc = _compute_tile_air_launch_contract(spec, prog, eff_plan, split_stage=split_stage, min_smem=min_smem)
    return _make_report(
        spec, fn_ir, mk, alg_cls, has_contract=bool(contracts), has_fwht64=ep_plan.has_fwht64, skip_fwht=eff_skip_fwht,
        weight_bpe=weight_micro.effective_bpe if weight_micro is not None else None,
        kv_bpe=kv_micro.effective_bpe if kv_micro is not None else None,
        indirect_mode=ind.mode if ind is not None else "", is_dual_view_kv=(prog.dual_view_kv is not None),
        num_strata=max((len(c.rhs.domain.strata) for c in contracts if c.rhs.domain.strata), default=1),
        split_stage=split_stage, min_smem=min_smem, launch_contract=lc,
        xor_masks=xor_masks, swz_bits=max(int(eff_plan.swizzle_bits) if eff_plan is not None else 0, max((lm.swizzle_bits for _, lm in prog.sram_layouts), default=0)),
    )


def lower_tile_monoid_to_air(
    prog: TileMonoidProgram, *, kernel_name: str | None = None, epilogue_expr: TileOpExpr | None = None,
    cap: AirCapability | None = None, weight_codec: CodecExpr | None = None, kv_codec: CodecExpr | None = None,
    skip_fwht: bool = False, plan: ParetoTilePlan | None = None, node: NodeArch | None = None,
) -> tuple[str, TileAirLoweringReport]:
    """Lower a single ``TileMonoidProgram`` + optional ``TileOpExpr`` & ``CodecExpr`` into AIR LLVM IR."""
    type_check_program(prog, skip_fwht=skip_fwht, weight_codec=weight_codec, kv_codec=kv_codec)
    resolved = _resolve_air_cap_for_lowering(cap, node)
    mb = AirModuleBuilder(resolved, module_name=f"tile_monoid_{_sanitize_ident(prog.name)}")
    report = _lower_program_into_builder(mb, prog, kernel_name=kernel_name, epilogue_expr=epilogue_expr, weight_codec=weight_codec, kv_codec=kv_codec, skip_fwht=skip_fwht, plan=plan, node=node)
    ir_text = mb.build_ir()
    return ir_text, replace(report, ir_lines=len(ir_text.splitlines()))


def _resolve_per_program_arg(arg: Any, n_progs: int, arg_name: str, *, allow_none_seq: bool = False) -> list[Any]:
    if allow_none_seq and arg is None:
        return [None] * n_progs
    if isinstance(arg, Sequence) and not isinstance(arg, (str, bytes)):
        if len(arg) != n_progs:
            raise ValueError(f"{arg_name} length ({len(arg)}) != programs length ({n_progs})")
        return list(arg)
    return [arg] * n_progs


def compile_tile_monoid_air_metallib(
    programs: Sequence[TileMonoidProgram], *, kernel_names: Sequence[str | None] | None = None,
    epilogues: Sequence[TileOpExpr | None] | None = None, cap: AirCapability | None = None,
    weight_codec: CodecExpr | Sequence[CodecExpr | None] | None = None, kv_codec: CodecExpr | Sequence[CodecExpr | None] | None = None,
    skip_fwht: bool = False, plan: ParetoTilePlan | Sequence[ParetoTilePlan | None] | None = None, node: NodeArch | None = None,
) -> tuple[bytes, list[TileAirLoweringReport]]:
    """Lower and compile ALL ``programs`` into ONE validated Apple Metal 4 ``.metallib``."""
    if not programs:
        raise ValueError("compile_tile_monoid_air_metallib requires at least one program")
    resolved = _resolve_air_cap_for_lowering(cap, node)
    n_p = len(programs)
    if kernel_names is not None and len(kernel_names) != n_p:
        raise ValueError(f"kernel_names length ({len(kernel_names)}) != programs length ({n_p})")
    if epilogues is not None and len(epilogues) != n_p:
        raise ValueError(f"epilogues length ({len(epilogues)}) != programs length ({n_p})")

    w_codecs = _resolve_per_program_arg(weight_codec, n_p, "weight_codec", allow_none_seq=True)
    k_codecs = _resolve_per_program_arg(kv_codec, n_p, "kv_codec", allow_none_seq=True)
    plans_list = _resolve_per_program_arg(plan, n_p, "plan")

    mb, used_names, raw_reports = AirModuleBuilder(resolved, module_name="mesh_tile_monoid_unified_air"), set(), []
    for idx, prog in enumerate(programs):
        type_check_program(prog, skip_fwht=skip_fwht, weight_codec=w_codecs[idx], kv_codec=k_codecs[idx])
        base_name = _sanitize_ident((kernel_names[idx] if kernel_names is not None else None) or f"air_tm_{prog.name}")
        kname, suffix = base_name, 1
        while kname in used_names:
            kname, suffix = f"{base_name}_{suffix}", suffix + 1
        used_names.add(kname)
        raw_reports.append(_lower_program_into_builder(mb, prog, kernel_name=kname, epilogue_expr=(epilogues[idx] if epilogues is not None else None), weight_codec=w_codecs[idx], kv_codec=k_codecs[idx], skip_fwht=skip_fwht, plan=plans_list[idx], node=node))

    blob = compile_air_metallib(mb.build_ir(), resolved)
    return blob, [replace(r, metallib_bytes=len(blob)) for r in raw_reports]


def _lower_chunked_c2_affine_scan_air_pair(
    prog: TileMonoidProgram, splits: int, base_kernel_name: str, plan: CanonicalEpiloguePlan,
) -> tuple[tuple[AirKernelSpec, str], tuple[AirKernelSpec, str]]:
    """Zero-scratch 2-stage chunked associative C2 affine scan in Metal 4 AIR."""
    B, L, D, is_scalar, is_rev, _, a_atom, b_atom, y_atom = _parse_affine_scan_spec(prog)
    S, chunk = int(splits), (L + int(splits) - 1) // int(splits)
    first_sp = (S - 1) if is_rev else 0

    def _build_stage(stage: int) -> tuple[AirKernelSpec, str]:
        p = f"s{stage}"
        ca_k = "buf_w" if stage == 1 else "buf_r"
        dyn_args = (("buf_r", _atom_llvm_ty(a_atom)[1], "A"), ("buf_r", _atom_llvm_ty(b_atom)[1], "B"), (ca_k, "float", "CA"), (ca_k, "float", "CB"), ("buf_w", _atom_llvm_ty(y_atom)[1], "Y"), ("lane", "", "lane"), ("group_u3", "", "group"))
        em = _AirFuncEmitter(_sanitize_ident(f"{base_kernel_name}_{'z1_summary' if stage == 1 else 'z2_apply'}"))
        ret = em.extract_group_and_guard(3, (("d_blk", None), ("sp_idx", S), ("b_idx", B)), do_pfx=p)
        em.emit("  %d_base = shl nuw i32 %d_blk, 5\n  %d_idx = add nuw i32 %d_base, %lane")
        d_ok = em.i32_cmp("ult", "%d_idx", D, f"{p}_dok")
        run_ok = d_ok if stage == 1 else em.i1_and(d_ok, em.i32_cmp("ne", "%sp_idx", first_sp, f"{p}_nf"), f"{p}_ok")

        def _body() -> None:
            d64 = em.zext32("%d_idx", f"{p}_d64")
            t_start, t_end = _emit_split_chunk_bounds(em, "%sp_idx", chunk, L, f"{p}_t")
            def _run() -> None:
                n_steps = em.i32_sub(t_end, t_start, f"{p}_ns")
                a_b_base, b_b_base = em.linear_offset_i64([("%b_idx", L * (1 if is_scalar else D))], f"{p}_ab"), em.linear_offset_i64([("%b_idx", L * D)], f"{p}_bb")
                def _load_ab(step_phi: str) -> tuple[str, str, str]:
                    t_v = em.i32_sub(em.i32_sub(t_end, 1, f"{p}_tm1"), step_phi, f"{p}_tv") if is_rev else em.i32_add(t_start, step_phi, f"{p}_tv")
                    t64, (av,) = _emit_affine_scan_load_a(em, a_b_base, a_atom, is_scalar, is_rev, L, D, t_v, (d64,), p, zero_at_fwd_t0=True)
                    bd_idx = em.i64_add(em.i64_add(b_b_base, em.i64_mul(t64, D, f"{p}_bo"), f"{p}_brb"), d64, f"{p}_bi")
                    return av, em.load_elem_f32("%B", bd_idx, b_atom, f"{p}_bv"), bd_idx

                if stage == 1:
                    is_fc = em.i32_cmp("eq", "%sp_idx", first_sp, "s1_ifc")
                    def _s1_step(step_phi: str, c: tuple[str, ...]) -> tuple[str, str]:
                        av, bv, bd_idx = _load_ab(step_phi)
                        ls_n = em.f32_add(em.f32_mul(av, c[1], "s1_ah"), bv, "s1_lsn")
                        em.emit_if(is_fc, lambda: em.store_elem_f32("%Y", bd_idx, _emit_fused_epilogue_f32(em, ls_n, plan, pfx="s1_ep"), y_atom, "s1_st"), pfx="s1_wy")
                        return em.f32_mul(c[0], av, "s1_pan"), ls_n
                    pa_fin, ls_fin = em.emit_for_loop(0, n_steps, 1, _s1_step, carried=(("pa", "float", _F32_ONE), ("ls", "float", _F32_ZERO)), pfx="s1_lp")
                    c_idx = em.i64_add(em.linear_offset_i64([("%b_idx", S * D), ("%sp_idx", D)], "s1_cb"), d64, "s1_ci")
                    em.store_elem_f32("%CA", c_idx, pa_fin, TensorAtom.FP32, "s1_sca")
                    em.store_elem_f32("%CB", c_idx, ls_fin, TensorAtom.FP32, "s1_scb")
                else:
                    c_b_base = em.linear_offset_i64([("%b_idx", S * D)], "s2_cb")
                    n_carry = em.i32_sub(S - 1, "%sp_idx", "s2_nc") if is_rev else "%sp_idx"
                    def _cy_step(k_phi: str, c: tuple[str, ...]) -> tuple[str]:
                        k_sp = em.i32_sub(S - 1, k_phi, "s2_ksp") if is_rev else k_phi
                        ck = em.i64_add(em.i64_add(c_b_base, em.i64_mul(em.zext32(k_sp, "s2_k64"), D, "s2_ko"), "s2_kr"), d64, "s2_ci")
                        return (em.f32_add(em.f32_mul(em.load_elem_f32("%CA", ck, TensorAtom.FP32, "s2_ca"), c[0], "s2_cam"), em.load_elem_f32("%CB", ck, TensorAtom.FP32, "s2_cbv"), "s2_cn"),)
                    (carry_val,) = em.emit_for_loop(0, n_carry, 1, _cy_step, carried=(("cy", "float", _F32_ZERO),), pfx="s2_cy")
                    def _s2_step(step_phi: str, c: tuple[str, ...]) -> tuple[str]:
                        av, bv, bd_idx = _load_ab(step_phi)
                        st_n = em.f32_add(em.f32_mul(av, c[0], "s2_ah"), bv, "s2_stn")
                        em.store_elem_f32("%Y", bd_idx, _emit_fused_epilogue_f32(em, st_n, plan, pfx="s2_ep"), y_atom, "s2_st")
                        return (st_n,)
                    em.emit_for_loop(0, n_steps, 1, _s2_step, carried=(("st", "float", carry_val),), pfx="s2_lp")
            em.emit_if(em.i32_cmp("ult", t_start, L, f"{p}_tsok"), _run, pfx=f"{p}_tsg")

        em.emit_if(run_ok, _body, pfx=f"{p}_dg", done_lbl=ret)
        return em.finish_kernel(dyn_args, ret)

    return _build_stage(1), _build_stage(2)


def compile_chunked_c2_affine_scan_air_metallib(
    prog: TileMonoidProgram, *, splits: int | None = None, kernel_prefix: str | None = None,
    epilogue_expr: TileOpExpr | None = None, cap: AirCapability | None = None,
    plan: ParetoTilePlan | None = None, node: NodeArch | None = None,
) -> tuple[bytes, list[TileAirLoweringReport]]:
    """Compile a zero-scratch 2-stage chunked associative C2 affine scan into ONE validated ``.metallib``."""
    type_check_program(prog)
    eff_plan = plan if plan is not None else prog.selected_plan
    if splits is None:
        if eff_plan is None:
            raise ValueError(f"compile_chunked_c2_affine_scan_air_metallib({prog.name!r}) requires an explicit splits or solved ParetoTilePlan operand")
        eff_splits = max(2, int(eff_plan.split_factor))
    else:
        eff_splits = max(2, int(splits))
    if not classify_monoid_algebra(prog.monoid.resolved_combine_ir).is_affine_scan:
        raise ValueError(f"Expected affine_scan monoid, got {prog.monoid.resolved_combine_ir!r}")
    c = _resolve_air_cap_for_lowering(cap, node)
    pfx, ep_plan = _sanitize_ident(kernel_prefix or f"air_tm_c2_chunked_{prog.name}_sp{eff_splits}"), resolve_canonical_epilogue(prog, epilogue_expr)
    (sp1, ir1), (sp2, ir2) = _lower_chunked_c2_affine_scan_air_pair(prog, eff_splits, pfx, ep_plan)
    mb = AirModuleBuilder(c, module_name="mesh_tile_monoid_c2_chunked_air")
    sp1, sp2 = mb._register(sp1, ir1), mb._register(sp2, ir2)
    ir1, ir2 = sp1.air_ir, sp2.air_ir
    mlib = compile_air_metallib(mb.build_ir(), c)
    swz_bits, min_smem, xor_masks = (int(eff_plan.swizzle_bits) if eff_plan is not None else 0), (max(0, int(eff_plan.sram_bytes)) if eff_plan is not None else 0), _resolve_row_reduce_xor_masks(32)
    b_c2, n_c2 = max(1, int(prog.batch)), max(1, int(prog.n))
    c2_grid = ((n_c2 + 31) // 32, eff_splits, b_c2)
    c2_sc = (("CA", "c2_chunk_a", b_c2 * eff_splits * n_c2 * 4), ("CB", "c2_chunk_b", b_c2 * eff_splits * n_c2 * 4))
    return mlib, [
        _make_report(
            sp, ir_t, "affine_scan", prog.monoid.alg_class, has_fwht64=ep_plan.has_fwht64, skip_fwht=ep_plan.skip_fwht,
            metallib_bytes=len(mlib), split_stage=si, min_smem=min_smem, xor_masks=xor_masks, swz_bits=swz_bits,
            launch_contract=KernelLaunchContract(
                kernel_name=sp.name, effects=sp.effects, required_block_dim=(32, 1, 1), min_smem_bytes=min_smem, min_ptr_align_bytes=16,
                launch_grid=c2_grid, arg_schema=tuple(sp.dyn_args), scratch_overrides=c2_sc,
            ),
        )
        for si, (sp, ir_t) in enumerate(((sp1, ir1), (sp2, ir2)), start=1)
    ]


def compile_split_reduction_air_metallib(
    split_plan: SplitReductionPlan, *, kernel_prefix: str | None = None, epilogue_expr: TileOpExpr | None = None,
    cap: AirCapability | None = None, weight_codec: CodecExpr | None = None,
    kv_codec: CodecExpr | None = None, skip_fwht: bool = False, plan: ParetoTilePlan | None = None, node: NodeArch | None = None,
) -> tuple[bytes, list[TileAirLoweringReport]]:
    """Lower and compile BOTH stages of a ``SplitReductionPlan`` into ONE validated ``.metallib``."""
    if not isinstance(split_plan, SplitReductionPlan):
        raise TypeError(f"Expected SplitReductionPlan, got {type(split_plan)}")
    eff_plan = plan if plan is not None else split_plan.original_prog.selected_plan
    pfx = _sanitize_ident(kernel_prefix or f"air_tm_{split_plan.original_prog.name}_split{split_plan.splits}")
    return compile_tile_monoid_air_metallib(
        (split_plan.stage1_partial_prog, split_plan.stage2_combine_prog), kernel_names=(f"{pfx}_stage1", f"{pfx}_stage2"),
        epilogues=(None, epilogue_expr), cap=cap, weight_codec=(weight_codec, None), kv_codec=(kv_codec, None),
        skip_fwht=skip_fwht, plan=(eff_plan, eff_plan), node=node,
    )


__all__ = [
    "TileAirLoweringReport",
    "compile_chunked_c2_affine_scan_air_metallib",
    "compile_split_reduction_air_metallib",
    "compile_tile_monoid_air_metallib",
    "lower_tile_monoid_to_air",
]
