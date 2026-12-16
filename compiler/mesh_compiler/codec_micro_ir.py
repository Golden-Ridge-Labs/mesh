# SPDX-License-Identifier: Apache-2.0
"""Factored Compositional Micro-IR & Table-Driven Backend Emitters for ``CodecExpr``.

All ``CodecExpr`` constructors lower recursively into ONE pure-functional SSA
``CodecMicroProgram`` AST, visited by ``CodecMicroEmitter`` over thin ISA backends:
  - ``AirSsaBackend`` -> ``emit_codec_air_ssa``
  - ``CudaBackend``   -> ``emit_codec_cuda``
"""

from __future__ import annotations

from .codec_types import BUFFER_ABI, BufferDtype, CombineKind, MicroOpKind, SparseValDtype, MicroAtom, Direction, ExecCodomain, ExecutionMode, GlobalScaleMode, Packing, ScaleEncoding, StratumKind, StreamRole

import math
import struct
from enum import StrEnum
from functools import lru_cache
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from .hardware_model import air_cache, air_capability_fingerprint
from .abi_schema import (
    ATOM_SPEC_BY_NAME, FP4_E2M1_MAG as _E2M1_MAG, FP4_E2M1_MID as _E2M1_MID,
    FP4_E2M1_PACKED_2X_U32 as _FP4_PACKED_2X_U32,
    STREAM_I8_LEVELS as _STREAM_I8_LEVELS,
    SYM_UNIFORM_16_MAG as _SYM_UNIFORM_16_MAG, SYM_UNIFORM_16_MID as _SYM_UNIFORM_16_MID,
    SYM_UNIFORM_4_MAG as _SYM_UNIFORM_4_MAG, SYM_UNIFORM_4_MID as _SYM_UNIFORM_4_MID,
)
from .codec_algebra import (
    IDENTITY_BASIS, INT8_SCALE_LAYOUTS, RAD_FWHT64_BASIS, AtomKind, BilinearTermExpr, BlockSplitSum, CodecAtom, CodecExpr,
    DiagonalGauge, KVCacheCodec, LogRangeCode, MixedRadixPack, OrthoKind, OrthoWrap, OzakiCrtCode, RecurrentCarryCodec, ResidualCode,
    OutputRowSupport, IntervalSupport, RadixSpec, ScaleFmt, SparseOutlierSplit, StreamLutCode, SubspaceSplitSum, effective_bpe,
)

_MASK64 = (1 << 64) - 1
_RAD_BASE_MASK64 = int(RAD_FWHT64_BASIS.rad_sign_mask) & _MASK64
_BITS_TO_PACKING: dict[int, Packing] = {1: Packing.PACKED_B1, 2: Packing.PACKED_B2, 3: Packing.PACKED_B3, 4: Packing.NIBBLE, 6: Packing.PACKED6_3W8L}

# 1. Immutable Typed Micro-IR AST
_RANS_M = 32
_RANS_L = 256
_RANS_FREQS_0: tuple[int, ...] = (1, 1, 1, 1, 2, 2, 4, 8, 4, 2, 2, 1, 1, 1, 1)
_RANS_FREQS_1: tuple[int, ...] = (1, 1, 1, 2, 2, 4, 8, 4, 2, 2, 1, 1, 1, 1, 1)


def _build_duda_rans_table(freqs: tuple[int, ...]) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], int, int, int]:
    fsh = tuple(f.bit_length() - 1 for f in freqs)
    cums_l: list[int] = []
    acc = 0
    for f in freqs:
        cums_l.append(acc)
        acc += f
    cums = tuple(cums_l)
    lut = [0] * _RANS_M
    for s in range(len(freqs)):
        q = s - 7
        for off in range(freqs[s]):
            lut[cums[s] + off] = (q & 0xFF) | (fsh[s] << 8) | (cums[s] << 16)
    fsh_pack = sum(fsh[s] << (2 * s) for s in range(len(freqs)))
    cum_lo = sum(cums[s] << (5 * s) for s in range(8))
    cum_hi = sum(cums[s] << (5 * (s - 8)) for s in range(8, len(freqs)))
    return fsh, cums, tuple(lut), fsh_pack, cum_lo, cum_hi


_RANS_FSH_0, _RANS_CUM_0, _RANS_LUT_0, _RANS_FPACK_0, _RANS_CLO_0, _RANS_CHI_0 = _build_duda_rans_table(_RANS_FREQS_0)
_RANS_FSH_1, _RANS_CUM_1, _RANS_LUT_1, _RANS_FPACK_1, _RANS_CLO_1, _RANS_CHI_1 = _build_duda_rans_table(_RANS_FREQS_1)
_RANS_LUT0_IR = ", ".join(f"i32 {v}" for v in _RANS_LUT_0)
_RANS_LUT1_IR = ", ".join(f"i32 {v}" for v in _RANS_LUT_1)


@dataclass(frozen=True)
class BufferSpec:
    name: str; dtype: BufferDtype; role: StreamRole; block_bytes: int; is_scalar: bool = False; read_only: bool = True; row_pack_stride: int = 1

    def __post_init__(self):
        object.__setattr__(self, "dtype", BufferDtype(self.dtype))


@dataclass(frozen=True)
class LoadBitsOp:
    out: str; buf_name: str; bitwidth: int; packing: Packing; block_size: int = 64; byte_offset: int = 0; signed: bool = False; stratum: str = ""; group_dim: int = 1
    lane_offset: int = 0; stratum_width: int = 64

@dataclass(frozen=True)
class DequantAtomOp:
    out: str; src: str; atom_kind: MicroAtom; lut_buf: str | None = None; bias: int = 0; lut_entries: int = 16
    output_codomain: ExecCodomain = ExecCodomain.F32; rvq_stages: int = 1; lattice_coset: str | None = None
    coset_buf: str | None = None; entropy_wrap: str | None = None; rans_words_buf: str | None = None
    rans_lut_buf: str | None = None; rans_state_buf: str | None = None; rans_count_buf: str | None = None; mealy_alpha_idx: int = 4
    group_dim: int = 1; mr_col_pack: int = 1; mr_base_w: int = 1; mr_radices: tuple[int, ...] = (); mr_unsigned_dense: bool = False
    ozaki: OzakiCrtCode | None = None
    swar_storage_packing: str = "direct"

@dataclass(frozen=True)
class ScaleApplyOp:
    out: str; src: str; scale_buf: str | None; scale_fmt: ScaleEncoding; block_size: int = 64; row_scale_buf: str | None = None; global_scale_mode: GlobalScaleMode = GlobalScaleMode.NONE
    lane_offset: int = 0; stratum_width: int = 64

@dataclass(frozen=True)
class DiagonalGaugeOp:
    out: str; src: str; diag_buf: str; inverse: bool = True; alpha: float = 0.5; folded_into_norm: bool = True

@dataclass(frozen=True)
class OrthoTransformOp:
    out: str; src: str; kind: str; block_size: int = 64; rad_sign_mask: int = 0; walsh_row: int = 0
    uses_trait_walsh: bool = False; negate_sign_parity: bool = False; apply_pre_sign: bool = False
    apply_post_sign: bool = False; is_transposed: bool = False; is_self_adjoint: bool = True
    lane_offset: int = 0; stratum_width: int = 64

@dataclass(frozen=True)
class CombineStrataOp:
    out: str; sources: tuple[str, ...]; op: MicroOpKind = MicroOpKind.ADD; stratum_ranges: tuple[tuple[int, int], ...] = ()
    selector: str | None = None; kind: CombineKind = CombineKind.GENERIC; sparse_k: int = 0; sparse_idx_buf: str | None = None
    sparse_val_buf: str | None = None; sparse_val_dtype: SparseValDtype = SparseValDtype.BF16; sparse_i8_codomain: bool = False
    saturate_i8: bool = False; residual_rank: int = 0; residual_scale_buf: str | None = None

    def __post_init__(self):
        object.__setattr__(self, "op", MicroOpKind(self.op))
        object.__setattr__(self, "kind", CombineKind(self.kind))
        object.__setattr__(self, "sparse_val_dtype", SparseValDtype(self.sparse_val_dtype))


@dataclass(frozen=True)
class QuantEncodeOp:
    out: str; src: str; out_buf: str; scale_buf: str | None; atom_kind: MicroAtom; scale_fmt: ScaleEncoding
    bitwidth: int; packing: Packing; block_size: int = 64; row_scale_buf: str | None = None; global_scale_mode: GlobalScaleMode = GlobalScaleMode.NONE
    lut_entries: int = 16; bias: int = 0
    ozaki: OzakiCrtCode | None = None
    lane_offset: int = 0; stratum_width: int = 64; qmax_override: float = 0.0
    coset_buf: str | None = None; lattice_coset: str | None = None
    rans_states_buf: str | None = None; rans_counts_buf: str | None = None; rans_lut_buf: str | None = None

@dataclass(frozen=True)
class SparseSelectOp:
    out: str; src: str; sparse_k: int; idx_buf: str; val_buf: str; val_dtype: SparseValDtype = SparseValDtype.BF16

    def __post_init__(self):
        object.__setattr__(self, "val_dtype", SparseValDtype(self.val_dtype))


@dataclass(frozen=True)
class ResidualSubOp:
    dst: str; lhs: str; rhs: str
    @property
    def out(self) -> str: return self.dst

@dataclass(frozen=True)
class SliceStratumOp:
    dst: str; src: str; col_start: int; col_width: int
    @property
    def out(self) -> str: return self.dst

@dataclass(frozen=True)
class RadixPackOp:
    out: str; src: str; out_buf: str; scale_buf: str | None
    row_pack: int = 1; col_pack: int = 2; base_a: int = 1; base_w: int = 64
    q_a_max: int = 1; q_w_max: int = 1; k_window: int = 64
    scale_fmt: ScaleEncoding = ScaleEncoding.F32; hw_w_bits: int = 8
    mr_unsigned_dense: bool = False; mr_radices: tuple[int, ...] = ()
    base_scale_buf: str | None = None
    scale_block_k: int = 0
    swar_storage_packing: str = "direct"

@dataclass(frozen=True)
class RadixUnpackOp:
    out: str; src: str; row_pack: int = 1; col_pack: int = 2; base_a: int = 1; base_w: int = 64
    slot_u: int = 0; slot_v: int = 0

@dataclass(frozen=True)
class MmseGainOp:
    out: str; orig_src: str; recon_src: str; gain_buf: str; fixed_unit: bool = False

CodecMicroOp = (
    LoadBitsOp | DequantAtomOp | ScaleApplyOp | DiagonalGaugeOp | OrthoTransformOp
    | CombineStrataOp | QuantEncodeOp | SparseSelectOp | ResidualSubOp | SliceStratumOp
    | RadixPackOp | RadixUnpackOp | MmseGainOp
)

@dataclass(frozen=True)
class CodecPageLayout:
    blocks_per_page: int
    block_bytes: int
    page_bytes: int
    effective_bpe: float
    stream_specs: tuple[tuple[str, str, int, int, int], ...]  # (name, dtype, blk_bytes, page_byte_off, align_bytes)
    scale_offset: int = 0

    def extent(self, lanes):
        pages, tail = divmod((lanes+63)//64, self.blocks_per_page)
        end = max(off + tail*stride for _,_,stride,off,_ in self.stream_specs) if tail else 0
        return pages*self.page_bytes + end

    def stream_map(self) -> dict[str, tuple[str, int, int, int]]:
        return {nm: (dt, bb, off, al) for nm, dt, bb, off, al in self.stream_specs}

@dataclass(frozen=True)
class CodecMicroProgram:
    ops: tuple[CodecMicroOp, ...]; inputs: tuple[BufferSpec, ...]; outputs: tuple[BufferSpec, ...]
    result_ssa: str; direction: Direction; source_expr: CodecExpr
    effective_bpe: float; is_adjoint: bool; skip_fwht: bool = False; block_size: int = 64
    metal4_kernel: str = ""; metal4_helpers: tuple[str, ...] = (); fc_lut_bits: int | None = None; fc_sparse_outlier: int = 0

# 2. Leaf Atom Physical Table (derived from abi_schema.ATOM_SPECS) & Recursive CodecExpr -> CodecMicroProgram
_ATOM_SPEC: dict[AtomKind, tuple[Any, ...]] = {
    ak: ATOM_SPEC_BY_NAME[ak.value].micro_tuple() for ak in AtomKind
}


def _match_trait_walsh_row(rad_sign_mask: int) -> tuple[bool, int, bool]:
    from .codec_algebra import recover_walsh_row64
    r = recover_walsh_row64((int(rad_sign_mask) & _MASK64) ^ _RAD_BASE_MASK64)
    return (True, r, False) if r is not None else (False, 0, False)


def _expr_is_adjoint(expr: CodecExpr) -> bool:
    return bool(expr.is_adjoint_tree)


def _contains_stream_lut(expr: CodecExpr) -> bool:
    core = expr.unwrap_transforms().core
    return isinstance(core, StreamLutCode) or (isinstance(core, MixedRadixPack) and _contains_stream_lut(core.inner))


def _has_inner_ortho(expr: CodecExpr) -> bool:
    """Return True if ``expr`` contains an active non-identity ``OrthoWrap``."""
    if isinstance(expr, OrthoWrap):
        if expr.basis != IDENTITY_BASIS and expr.basis.kind != OrthoKind.NONE:
            return True
        return _has_inner_ortho(expr.inner)
    if isinstance(expr, DiagonalGauge):
        return _has_inner_ortho(expr.inner)
    if isinstance(expr, BlockSplitSum):
        return any(_has_inner_ortho(s.codec) for s in expr.strata if int(s.width) > 0)
    if isinstance(expr, ResidualCode):
        return _has_inner_ortho(expr.base) or _has_inner_ortho(expr.residual)
    if isinstance(expr, SubspaceSplitSum):
        return _has_inner_ortho(expr.subspace) or _has_inner_ortho(expr.complement)
    if isinstance(expr, SparseOutlierSplit):
        return _has_inner_ortho(expr.bulk) or _has_inner_ortho(expr.outlier)
    if isinstance(expr, RecurrentCarryCodec):
        return _has_inner_ortho(expr.base) or _has_inner_ortho(expr.carry)
    if isinstance(expr, KVCacheCodec):
        return _has_inner_ortho(expr.hot) or _has_inner_ortho(expr.cold)
    return False


class _LowerBuilder:
    def __init__(self, *, direction: Direction, skip_fwht: bool, wire_page_mode: bool = False) -> None:
        self.direction, self.skip_fwht, self.wire_page_mode = direction, bool(skip_fwht), bool(wire_page_mode)
        self.ops: list[CodecMicroOp] = []
        self.inputs: list[BufferSpec] = []
        self.outputs: list[BufferSpec] = []
        self._in_names: set[str] = set()
        self._out_names: set[str] = set()
        self._idx = self.fc_sparse_outlier = 0
        self.metal4_kernel: str = ""
        self.metal4_helpers: list[str] = []
        self.fc_lut_bits: int | None = None

    def next_ssa(self, tag: str) -> str:
        name = f"v{self._idx}_{tag}"; self._idx += 1; return name

    def add_input(self, spec: BufferSpec) -> None:
        if not (self.direction == Direction.ENCODE and spec.name in self._out_names) and spec.name not in self._in_names:
            self._in_names.add(spec.name); self.inputs.append(spec)

    def add_output(self, spec: BufferSpec) -> None:
        if spec.name not in self._out_names:
            self._out_names.add(spec.name); self.outputs.append(spec)

    def _compact_stratum_specs(self, spec_list: list[BufferSpec], spec_start: int, op_start: int, lo: int, w_s: int) -> None:
        """Compact per-block BufferSpec byte counts and tag LoadBitsOp/ScaleApplyOp/QuantEncodeOp/OrthoTransformOp for a w_s-lane BlockSplitSum stratum."""
        oz_scale_bb, oz_data_bb = {}, {}
        ops = self.ops[op_start:]
        loads = {op.out: op.buf_name for op in ops if isinstance(op, LoadBitsOp)}
        scales = {op.src: op.row_scale_buf for op in ops if isinstance(op, ScaleApplyOp)}
        for op in ops:
            if isinstance(op, (QuantEncodeOp, DequantAtomOp)) and op.ozaki is not None:
                layout = op.ozaki.layout(w_s)
                data, scale = ((op.out_buf, op.scale_buf) if isinstance(op, QuantEncodeOp)
                               else (loads[op.src], scales[op.out]))
                oz_scale_bb[scale] = 4*layout.scale_elements
                oz_data_bb[data] = layout.payload_bytes
        for idx in range(spec_start, len(spec_list)):
            sp = spec_list[idx]
            if sp.is_scalar or sp.block_bytes <= 0:
                continue
            if sp.name in oz_scale_bb:
                spec_list[idx] = replace(sp, block_bytes=oz_scale_bb[sp.name])
            elif sp.name in oz_data_bb:
                spec_list[idx] = replace(sp, block_bytes=oz_data_bb[sp.name])
            elif sp.role in (StreamRole.PAYLOAD, StreamRole.OUTPUT):
                new_bb = max(1, (int(sp.block_bytes) * w_s + 63) // 64)
                spec_list[idx] = replace(sp, block_bytes=new_bb)
            elif sp.role == StreamRole.SCALE and sp.dtype == BufferDtype.U8 and sp.block_bytes in (2, 4):
                sub_blk = 16 if sp.block_bytes == 4 else 32
                new_bb = max(1, (w_s + sub_blk - 1) // sub_blk)
                spec_list[idx] = replace(sp, block_bytes=new_bb)
        for idx in range(op_start, len(self.ops)):
            op = self.ops[idx]
            if isinstance(op, (LoadBitsOp, ScaleApplyOp, QuantEncodeOp)):
                self.ops[idx] = replace(op, lane_offset=int(lo), stratum_width=int(w_s))
            elif isinstance(op, OrthoTransformOp):
                if op.kind in ("fwht64", "ifwht64", "rad_fwht64", "rad_ifwht64") and 0 < int(w_s) < 64 and ((int(w_s) & (int(w_s) - 1)) != 0 or int(w_s) < 2):
                    raise ValueError(f"BlockSplitSum inner Hadamard OrthoWrap requires power-of-two stratum width >= 2, got width={w_s}")
                self.ops[idx] = replace(op, lane_offset=int(lo), stratum_width=int(w_s))

    def _emit_ortho(self, expr: OrthoWrap, src: str, *, is_encode: bool) -> str:
        basis = expr.basis
        if basis == IDENTITY_BASIS or basis.kind == OrthoKind.NONE or (self.skip_fwht and basis.is_hadamard): return src
        out = self.next_ssa("ortho")
        if basis.kind == OrthoKind.PLAIN_FWHT:
            self.ops.append(OrthoTransformOp(out, src, "fwht64" if is_encode else "ifwht64", basis.block_size, is_transposed=False, is_self_adjoint=True))
        elif basis.kind == OrthoKind.RADEMACHER_FWHT:
            mask = int(basis.rad_sign_mask) & _MASK64
            matched, wrow, neg = _match_trait_walsh_row(mask)
            use_pre = bool(is_encode) ^ bool(expr.is_transposed)
            self.ops.append(OrthoTransformOp(out, src, "rad_fwht64" if use_pre else "rad_ifwht64", basis.block_size, mask, wrow, matched, neg, use_pre, not use_pre, bool(expr.is_transposed), basis.is_self_adjoint))
        else:
            self.ops.append(OrthoTransformOp(out, src, basis.kind.value, basis.block_size, is_transposed=bool(expr.is_transposed) if is_encode else (not bool(expr.is_transposed)), is_self_adjoint=False))
        return out

    def _emit_stream_lut_scale(self, expr: StreamLutCode, src: str, pfx: str) -> str:
        if expr.scale_fmt == ScaleFmt.PER_ROW_FP32:
            rb, out = f"{pfx}rscale", self.next_ssa("sc")
            self.add_input(BufferSpec(rb, BufferDtype.F32, StreamRole.ROW_SCALE, 4))
            self.ops.append(ScaleApplyOp(out, src, None, ScaleEncoding.NONE, expr.block_size, rb, GlobalScaleMode.ROW_F32))
            return out
        if expr.scale_fmt == ScaleFmt.BLK64_FP16:
            sb, out = f"{pfx}scale", self.next_ssa("sc")
            self.add_input(BufferSpec(sb, BufferDtype.F16, StreamRole.SCALE, 2))
            self.ops.append(ScaleApplyOp(out, src, sb, ScaleEncoding.FP16, expr.block_size))
            return out
        return src

    def _lower_stream_lut_decode(self, expr: StreamLutCode, pfx: str, *, apply_scale: bool = True) -> str:
        b, gd = int(expr.bits_per_index), int(expr.group_dim)
        pk = _BITS_TO_PACKING[b]
        dt = "u32" if (b == 6 and gd == 1) else "u8"
        bb = max(1, ((64 // gd) * b + 7) // 8)
        is_i8 = expr.codebook_codomain == ExecCodomain.I8
        cd: ExecCodomain = ExecCodomain.I8 if is_i8 else ExecCodomain.F32
        self.metal4_kernel, self.fc_lut_bits = getattr(expr, "metal4_kernel_name", f"stream_lut_{b}b"), b
        for h in getattr(expr, "metal4_helper_names", ()):
            if h and h not in self.metal4_helpers: self.metal4_helpers.append(h)
        if expr.entropy_wrap in ("mealy_rans", "rans"):
            ent = expr.entropy_wrap
            n_st = max(1, int(expr.stages))
            svals_r: list[str] = []
            for st in range(n_st):
                spfx = f"{pfx}s{st}_" if n_st > 1 else pfx
                wb, sb, cb, lb = f"{spfx}rans_words", f"{spfx}rans_states", f"{spfx}rans_counts", f"{spfx}rans_lut"
                for sp in (BufferSpec(wb, BufferDtype.U16, StreamRole.PAYLOAD, 64), BufferSpec(sb, BufferDtype.U32, StreamRole.RANS_STATE, 128), BufferSpec(cb, BufferDtype.U16, StreamRole.RANS_COUNT, 64), BufferSpec(lb, BufferDtype.U32, StreamRole.RANS_LUT, 8192 if ent == "mealy_rans" else 4096)):
                    self.add_input(sp)
                rv = self.next_ssa(f"rans_bits_s{st}" if n_st > 1 else "rans_bits")
                dv = self.next_ssa(f"rans_s{st}" if n_st > 1 else "rans")
                self.ops.extend([LoadBitsOp(rv, wb, 16, Packing(ent), expr.block_size, signed=False, stratum=spfx.rstrip("_")), DequantAtomOp(dv, rv, MicroAtom.MEALY_RANS_I8 if ent == "mealy_rans" else MicroAtom.RANS_I8, lb, 0, 1024, cd, n_st, entropy_wrap=ent, rans_words_buf=wb, rans_lut_buf=lb, rans_state_buf=sb, rans_count_buf=cb)])
                if expr.lattice_coset in ("e8", "d8", "d4") and st == n_st - 1:
                    lat, cbuf, lv = expr.lattice_coset, f"{pfx}coset", self.next_ssa(f"lat_{expr.lattice_coset}")
                    self.add_input(BufferSpec(cbuf, BufferDtype.U8, StreamRole.COSET, 8 if lat in ("e8", "d8") else 16))
                    self.ops.append(DequantAtomOp(lv, dv, MicroAtom.LATTICE_E8_I8 if lat in ("e8", "d8") else MicroAtom.LATTICE_D4_I8, None, 0, 0, cd, lattice_coset=lat, coset_buf=cbuf))
                    dv = lv
                if self.wire_page_mode:
                    sb_w, sv_w = f"{spfx}scale", self.next_ssa(f"sc_s{st}" if n_st > 1 else "sc")
                    self.add_input(BufferSpec(sb_w, BufferDtype.F32, StreamRole.SCALE, 4))
                    self.ops.append(ScaleApplyOp(sv_w, dv, sb_w, ScaleEncoding.F32, expr.block_size))
                    svals_r.append(sv_w)
                elif apply_scale:
                    svals_r.append(self._emit_stream_lut_scale(expr, dv, spfx))
                else:
                    svals_r.append(dv)
            if n_st > 1:
                cur_r = self.next_ssa("rans_rvq")
                self.ops.append(CombineStrataOp(cur_r, tuple(svals_r), MicroOpKind.ADD, kind=CombineKind.DUAL_RVQ if n_st == 2 else CombineKind.RVQ, saturate_i8=False))
                return cur_r
            return svals_r[0]
        else:
            svals: list[str] = []
            use_static_lut = self.wire_page_mode and bool(expr.dyadic_default) and gd == 1 and expr.entropy_wrap is None
            for st in range(expr.stages):
                spfx = f"{pfx}s{st}_" if expr.stages > 1 else pfx
                dn, ln = f"{spfx}data", (None if use_static_lut else f"{spfx}lut")
                self.add_input(BufferSpec(dn, dt, StreamRole.PAYLOAD, bb))
                if ln is not None:
                    self.add_input(BufferSpec(ln, BufferDtype.I8 if is_i8 else BufferDtype.F32, StreamRole.LUT, expr.lut_entries * gd * (1 if is_i8 else 4)))
                rv, dv = self.next_ssa(f"bits_s{st}" if expr.stages > 1 else "bits"), self.next_ssa(f"deq_s{st}" if expr.stages > 1 else "deq")
                self.ops.extend([LoadBitsOp(rv, dn, b, pk, expr.block_size, signed=False, stratum=spfx.rstrip("_"), group_dim=gd), DequantAtomOp(dv, rv, MicroAtom.LUT_I8 if is_i8 else MicroAtom.LUT16, ln, 0, expr.lut_entries, cd, expr.stages, group_dim=gd)])
                if (use_static_lut or (expr.native_i8_lookup and apply_scale)) and expr.stages > 1:
                    sb_st, sv_st = f"{spfx}scale", self.next_ssa(f"sc_s{st}")
                    self.add_input(BufferSpec(sb_st, BufferDtype.F16, StreamRole.SCALE, 2))
                    self.ops.append(ScaleApplyOp(sv_st, dv, sb_st, ScaleEncoding.FP16, expr.block_size))
                    svals.append(sv_st)
                else:
                    svals.append(dv)
            cur = self.next_ssa("rvq") if expr.stages > 1 else svals[0]
            if expr.stages > 1:
                self.ops.append(CombineStrataOp(cur, tuple(svals), MicroOpKind.ADD, kind=CombineKind.DUAL_RVQ if expr.stages == 2 else CombineKind.RVQ, saturate_i8=(is_i8 and not use_static_lut and not expr.native_i8_lookup)))
                if expr.native_i8_lookup and apply_scale:
                    return cur
        if expr.lattice_coset in ("e8", "d8", "d4"):
            lat, cb, lv = expr.lattice_coset, f"{pfx}coset", self.next_ssa(f"lat_{expr.lattice_coset}")
            self.add_input(BufferSpec(cb, BufferDtype.U8, StreamRole.COSET, 8 if lat in ("e8", "d8") else 16))
            self.ops.append(DequantAtomOp(lv, cur, MicroAtom.LATTICE_E8_I8 if lat in ("e8", "d8") else MicroAtom.LATTICE_D4_I8, None, 0, 0, cd, lattice_coset=lat, coset_buf=cb))
            cur = lv
        if self.wire_page_mode and bool(expr.dyadic_default) and gd == 1:
            if expr.stages > 1 and expr.entropy_wrap not in ("mealy_rans", "rans"):
                return cur
            sb_w, sv_w = f"{pfx}scale", self.next_ssa("sc")
            self.add_input(BufferSpec(sb_w, BufferDtype.F32, StreamRole.SCALE, 4))
            self.ops.append(ScaleApplyOp(sv_w, cur, sb_w, ScaleEncoding.F32, expr.block_size))
            return sv_w
        return self._emit_stream_lut_scale(expr, cur, pfx) if apply_scale else cur

    def lower_decode(self, expr: CodecExpr, pfx: str = "", *, residual_block_k: int = 0) -> str:
        if isinstance(expr, StreamLutCode): return self._lower_stream_lut_decode(expr, pfx, apply_scale=True)
        if isinstance(expr, LogRangeCode):
            bw = int(expr.bits)
            dt_lr, pk_lr, bb_lr = ("u8", Packing.BYTE, 64) if bw <= 8 else ("u16", Packing.U16, 128)
            dn_lr, sb_lr = f"{pfx}data", f"{pfx}scale"
            rv_lr, dv_lr, sv_lr = self.next_ssa("lr_bits"), self.next_ssa("lr_deq"), self.next_ssa("lr_sc")
            self.add_input(BufferSpec(dn_lr, dt_lr, StreamRole.PAYLOAD, bb_lr))
            self.add_input(BufferSpec(sb_lr, BufferDtype.F16, StreamRole.SCALE, 4))
            self.ops.extend([
                LoadBitsOp(rv_lr, dn_lr, bw, pk_lr, max(1, int(expr.block_size) or 64), signed=bool(expr.signed), stratum=pfx.rstrip("_")),
                DequantAtomOp(dv_lr, rv_lr, MicroAtom.LOG_RANGE, None, 0, 0, ExecCodomain.F32),
                ScaleApplyOp(sv_lr, dv_lr, sb_lr, ScaleEncoding.FP16_ZP, max(1, int(expr.block_size) or 64)),
            ])
            return sv_lr
        if isinstance(expr, OzakiCrtCode):
            dn, rb, rv, dv, sv = f"{pfx}data", f"{pfx}rscale", self.next_ssa("oz_bits"), self.next_ssa("oz_deq"), self.next_ssa("oz_sc")
            layout = expr.layout(64)
            self.add_input(BufferSpec(dn, BufferDtype.I8, StreamRole.PAYLOAD, layout.payload_bytes))
            self.add_input(BufferSpec(rb, BufferDtype.F32, StreamRole.ROW_SCALE, 4 * layout.scale_elements))
            self.ops.extend([
                LoadBitsOp(rv, dn, 8, Packing.BYTE, 64, signed=True, stratum=pfx.rstrip("_")),
                DequantAtomOp(
                    dv, rv, MicroAtom.OZAKI_CRT_I8, None, 0, 0, ExecCodomain.I8,
                    ozaki=expr,
                ),
                ScaleApplyOp(sv, dv, None, ScaleEncoding.NONE, 64, rb, GlobalScaleMode.ROW_F32),
            ])
            return sv
        if isinstance(expr, MixedRadixPack):
            cp, bw = max(1, int(expr.col_pack)), max(1, int(expr.base_w))
            if not expr.carry_free_mma:
                rads = tuple(int(r) for r in expr.effective_radices)
                cb = int(expr.hw_w_bits)
                dt, pk, bb = ("u8", Packing.BYTE, 64) if cb <= 8 else (("u16", Packing.U16, 128) if cb <= 16 else ("u32", Packing.U32, 256))
                dn, sb, rv, dv, sv = f"{pfx}data", f"{pfx}scale", self.next_ssa("mr_bits"), self.next_ssa("mr_deq"), self.next_ssa("mr_sc")
                self.add_input(BufferSpec(dn, dt, StreamRole.PAYLOAD, bb, row_pack_stride=cp))
                self.add_input(BufferSpec(sb, BufferDtype.F16, StreamRole.SCALE, 2))
                self.ops.extend([
                    LoadBitsOp(rv, dn, cb, pk, 64, signed=False, stratum=pfx.rstrip("_")),
                    DequantAtomOp(dv, rv, MicroAtom.MIXED_RADIX_I8, None, 0, 0, ExecCodomain.F32, mr_col_pack=cp, mr_base_w=bw, mr_radices=rads, mr_unsigned_dense=True),
                    ScaleApplyOp(sv, dv, sb, ScaleEncoding.FP16, 64),
                ])
                return sv
            dn = f"{pfx}data"
            scale_k = residual_block_k or (INT8_SCALE_LAYOUTS[expr.scale_fmt][0] if expr.scale_fmt == ScaleFmt.BLK64_FP32 else 0)
            rb = f"{pfx}{'scale' if scale_k else 'rscale'}"
            rv, dv, sv = self.next_ssa("mr_bits"), self.next_ssa("mr_deq"), self.next_ssa("mr_sc")
            sp_mode = expr.storage_packing
            if sp_mode == "trit5":
                self.add_input(BufferSpec(dn, BufferDtype.U8, StreamRole.PAYLOAD, 13 * cp, row_pack_stride=cp))
                self.add_input(BufferSpec(rb, BufferDtype.F32, StreamRole.SCALE if scale_k else StreamRole.ROW_SCALE, 4 * (1 + int(expr.unsigned_intra_block and not residual_block_k))))
                scale = ScaleApplyOp(sv, dv, rb, ScaleEncoding.F32, scale_k) if scale_k else ScaleApplyOp(sv, dv, None, ScaleEncoding.NONE, 64, rb, GlobalScaleMode.ROW_F32)
                self.ops.extend([
                    LoadBitsOp(rv, dn, 8, Packing.ZERO, 64, signed=False, stratum=pfx.rstrip("_")),
                    DequantAtomOp(dv, rv, MicroAtom.MIXED_RADIX_I8, None, 0, 243, ExecCodomain.I8, rans_words_buf=dn, mr_col_pack=cp, mr_base_w=bw, swar_storage_packing="trit5"),
                    scale,
                ])
                return sv
            if sp_mode == "tq1_0":
                self.add_input(BufferSpec(dn, BufferDtype.U8, StreamRole.PAYLOAD, 13 * cp, row_pack_stride=cp))
                self.add_input(BufferSpec(rb, BufferDtype.F32, StreamRole.SCALE if scale_k else StreamRole.ROW_SCALE, 4 * (1 + int(expr.unsigned_intra_block and not residual_block_k))))
                scale = ScaleApplyOp(sv, dv, rb, ScaleEncoding.F32, scale_k) if scale_k else ScaleApplyOp(sv, dv, None, ScaleEncoding.NONE, 64, rb, GlobalScaleMode.ROW_F32)
                self.ops.extend([
                    LoadBitsOp(rv, dn, 8, Packing.ZERO, 64, signed=False, stratum=pfx.rstrip("_")),
                    DequantAtomOp(dv, rv, MicroAtom.MIXED_RADIX_I8, None, 0, 0, ExecCodomain.I8, rans_words_buf=dn, mr_col_pack=cp, mr_base_w=bw, swar_storage_packing="tq1_0"),
                    scale,
                ])
                return sv
            if sp_mode == "bitplane2":
                self.add_input(BufferSpec(dn, BufferDtype.U8, StreamRole.PAYLOAD, 16 * cp, row_pack_stride=cp))
                self.add_input(BufferSpec(rb, BufferDtype.F32, StreamRole.SCALE if scale_k else StreamRole.ROW_SCALE, 4 * (1 + int(expr.unsigned_intra_block and not residual_block_k))))
                scale = ScaleApplyOp(sv, dv, rb, ScaleEncoding.F32, scale_k) if scale_k else ScaleApplyOp(sv, dv, None, ScaleEncoding.NONE, 64, rb, GlobalScaleMode.ROW_F32)
                self.ops.extend([
                    LoadBitsOp(rv, dn, 8, Packing.ZERO, 64, signed=False, stratum=pfx.rstrip("_")),
                    DequantAtomOp(dv, rv, MicroAtom.MIXED_RADIX_I8, None, 0, 0, ExecCodomain.I8, rans_words_buf=dn, mr_col_pack=cp, mr_base_w=bw, swar_storage_packing="bitplane2"),
                    scale,
                ])
                return sv
            if sp_mode == "swar_tans":
                stb, lutb = f"{pfx}tans_states", f"{pfx}tans_lut"
                self.add_input(BufferSpec(dn, BufferDtype.U32, StreamRole.PAYLOAD, 16 * cp, row_pack_stride=cp))
                self.add_input(BufferSpec(stb, BufferDtype.U32, StreamRole.RANS_STATE, 4 * cp, row_pack_stride=cp))
                self.add_input(BufferSpec(lutb, BufferDtype.U32, StreamRole.RANS_LUT, 128))
                self.add_input(BufferSpec(rb, BufferDtype.F32, StreamRole.SCALE if scale_k else StreamRole.ROW_SCALE, 4 * (1 + int(expr.unsigned_intra_block and not residual_block_k))))
                scale = ScaleApplyOp(sv, dv, rb, ScaleEncoding.F32, scale_k) if scale_k else ScaleApplyOp(sv, dv, None, ScaleEncoding.NONE, 64, rb, GlobalScaleMode.ROW_F32)
                self.ops.extend([
                    LoadBitsOp(rv, dn, 32, Packing.ZERO, 64, signed=False, stratum=pfx.rstrip("_")),
                    DequantAtomOp(dv, rv, MicroAtom.MIXED_RADIX_I8, None, 0, 32, ExecCodomain.I8, rans_words_buf=dn, rans_lut_buf=lutb, rans_state_buf=stb, mr_col_pack=cp, mr_base_w=bw, swar_storage_packing="swar_tans"),
                    scale,
                ])
                return sv
            self.add_input(BufferSpec(dn, BufferDtype.I8, StreamRole.PAYLOAD, 64, row_pack_stride=cp))
            self.add_input(BufferSpec(rb, BufferDtype.F32, StreamRole.SCALE if scale_k else StreamRole.ROW_SCALE, 4 * (1 + int(expr.unsigned_intra_block and not residual_block_k))))
            scale = ScaleApplyOp(sv, dv, rb, ScaleEncoding.F32, scale_k) if scale_k else ScaleApplyOp(sv, dv, None, ScaleEncoding.NONE, 64, rb, GlobalScaleMode.ROW_F32)
            self.ops.extend([
                LoadBitsOp(rv, dn, 8, Packing.BYTE, 64, signed=True, stratum=pfx.rstrip("_")),
                DequantAtomOp(dv, rv, MicroAtom.MIXED_RADIX_I8, None, 0, 0, ExecCodomain.I8, mr_col_pack=cp, mr_base_w=bw),
                scale,
            ])
            return sv
        if isinstance(expr, OrthoWrap): return self._emit_ortho(expr, self.lower_decode(expr.inner, pfx), is_encode=False)
        if isinstance(expr, DiagonalGauge):
            if expr.folded_into_norm:
                return self.lower_decode(expr.inner, pfx)
            inner, db, ov = self.lower_decode(expr.inner, f"{pfx}dg_"), f"{pfx}diag", self.next_ssa("diag")
            self.add_input(BufferSpec(db, BufferDtype.F32, StreamRole.DIAG, 256))
            self.ops.append(DiagonalGaugeOp(ov, inner, db, True, float(expr.alpha), False))
            return ov
        if isinstance(expr, CodecAtom):
            if expr.kind == AtomKind.ZERO:
                self.metal4_kernel = self.metal4_kernel or "mg_wcodec_stream_lut_i8_nax_64"
                self.fc_lut_bits = 0 if self.fc_lut_bits is None else self.fc_lut_bits
                rv, dv = self.next_ssa("zero_bits"), self.next_ssa("zero")
                self.ops.extend([LoadBitsOp(rv, "", 0, Packing.ZERO, 64, signed=False, stratum=pfx.rstrip("_")), DequantAtomOp(dv, rv, MicroAtom.ZERO, None, 0, 0, ExecCodomain.I8)])
                return dv
            ak, bw, pk, dt, bb, sg, bias, sf, sdt, sbs, sbb, gm, nlut = _ATOM_SPEC[expr.kind]
            if self.wire_page_mode and sf == ScaleEncoding.FP16:
                sf, sdt, sbb = ScaleEncoding.F32, "f32", 4
            use_static_lut = self.wire_page_mode and nlut and expr.kind in (AtomKind.LUT4_16, AtomKind.STREAM_LUT_I8)
            dn, rv, dv, lb = f"{pfx}data", self.next_ssa("bits"), self.next_ssa("deq"), (None if use_static_lut else (f"{pfx}lut" if nlut else None))
            self.add_input(BufferSpec(dn, dt, StreamRole.PAYLOAD, bb))
            if lb: self.add_input(BufferSpec(lb, BufferDtype.F32, StreamRole.LUT, 64))
            self.ops.extend([LoadBitsOp(rv, dn, bw, pk, 64, signed=sg, stratum=pfx.rstrip("_")), DequantAtomOp(dv, rv, ak, lb, bias, 16 if expr.kind != AtomKind.STREAM_LUT_I8 else 4)])
            if expr.scale_fmt is not None:
                block, dtype, nbytes = INT8_SCALE_LAYOUTS[expr.scale_fmt]
                name = f"{pfx}scale" if block else f"{pfx}rscale"
                sv = self.next_ssa("sc")
                self.add_input(BufferSpec(name, dtype.value, StreamRole.SCALE if block else StreamRole.ROW_SCALE, nbytes))
                op = ScaleApplyOp(sv, dv, name, ScaleEncoding.FP16 if dtype is ExecCodomain.F16 else ScaleEncoding.F32, block) if block else ScaleApplyOp(sv, dv, None, ScaleEncoding.NONE, 64, name, GlobalScaleMode.ROW_F32)
                self.ops.append(op)
                return sv
            if sf != ScaleEncoding.NONE or gm != GlobalScaleMode.NONE:
                sc_buf: str | None = f"{pfx}scale" if sf != ScaleEncoding.NONE else None
                gb: str | None = f"{pfx}gscale" if gm != GlobalScaleMode.NONE else None
                sv = self.next_ssa("sc")
                if sc_buf: self.add_input(BufferSpec(sc_buf, sdt, StreamRole.SCALE, sbb))
                if gb: self.add_input(BufferSpec(gb, BufferDtype.F32, StreamRole.GLOBAL_SCALE, 4))
                self.ops.append(ScaleApplyOp(sv, dv, sc_buf, sf, sbs, gb, gm))
                return sv
            return dv
        if isinstance(expr, BlockSplitSum):
            active = [s for s in expr.strata if s.width > 0]
            if not active: raise ValueError("BlockSplitSum has no active strata with width > 0")
            if len(active) == 1: return self.lower_decode(active[0].codec, pfx)
            vals_list: list[str] = []
            ranges: list[tuple[int, int]] = []
            pos = 0
            for i, s in enumerate(active):
                w_s = int(s.width)
                in_start, op_start = len(self.inputs), len(self.ops)
                vals_list.append(self.lower_decode(s.codec, f"{pfx}s{i}_"))
                if 0 < w_s < 64:
                    self._compact_stratum_specs(self.inputs, in_start, op_start, pos, w_s)
                ranges.append((pos, pos + w_s))
                pos += w_s
            ov = self.next_ssa("bsplit")
            self.ops.append(CombineStrataOp(ov, tuple(vals_list), MicroOpKind.ADD, tuple(ranges), kind=CombineKind.BLOCK_SPLIT))
            return ov
        if isinstance(expr, ResidualCode):
            block = INT8_SCALE_LAYOUTS[expr.base.scale_fmt][0] if expr.is_bilinear_i8_mr else 0
            vb = self.lower_decode(expr.base, f"{pfx}base_")
            vr = self.lower_decode(expr.bilinear_residual_codec, f"{pfx}res_", residual_block_k=block)
            sv = self.next_ssa("resadd")
            rsb = f"{pfx}res_scale" if expr.rank_r > 0 else None
            if rsb: self.add_input(BufferSpec(rsb, BufferDtype.F32, StreamRole.GLOBAL_SCALE, 4))
            self.ops.append(CombineStrataOp(sv, (vb, vr), MicroOpKind.FMA if rsb else MicroOpKind.ADD, kind=CombineKind.RESIDUAL, residual_rank=int(expr.rank_r), residual_scale_buf=rsb))
            if expr.mmse_gauge:
                gb, ov = f"{pfx}mmse_gain", self.next_ssa("mmse")
                self.add_input(BufferSpec(gb, BufferDtype.F32, StreamRole.GLOBAL_SCALE, 4))
                self.ops.append(ScaleApplyOp(ov, sv, None, ScaleEncoding.NONE, 64, gb, GlobalScaleMode.GLOBAL_F32))
                return ov
            return sv
        if isinstance(expr, SparseOutlierSplit):
            k_out = int(expr.k_outliers)
            if k_out > 0:
                ib, valb, sv = f"{pfx}sp_idx", f"{pfx}sp_val", self.next_ssa("sparse")
                if isinstance(expr.outlier, CodecAtom) and expr.outlier.kind == AtomKind.INT8 and (isinstance(expr.bulk, StreamLutCode) or _contains_stream_lut(expr.bulk)):
                    vb = self._lower_stream_lut_decode(expr.bulk, f"{pfx}bulk_", apply_scale=False) if isinstance(expr.bulk, StreamLutCode) else self.lower_decode(expr.bulk, f"{pfx}bulk_")
                    self.add_input(BufferSpec(ib, BufferDtype.U8, StreamRole.SPARSE_IDX, k_out)); self.add_input(BufferSpec(valb, BufferDtype.I8, StreamRole.SPARSE_VAL, k_out))
                    self.fc_sparse_outlier = k_out
                    if "mg_wcodec_sparse_outlier_dot_i8" not in self.metal4_helpers: self.metal4_helpers.append("mg_wcodec_sparse_outlier_dot_i8")
                    self.ops.append(CombineStrataOp(sv, (vb,), MicroOpKind.ADD, kind=CombineKind.SPARSE_OUTLIER, sparse_k=k_out, sparse_idx_buf=ib, sparse_val_buf=valb, sparse_val_dtype=SparseValDtype.I8, sparse_i8_codomain=True, saturate_i8=True))
                    return self._emit_stream_lut_scale(expr.bulk, sv, f"{pfx}bulk_") if isinstance(expr.bulk, StreamLutCode) else sv
                vb = self.lower_decode(expr.bulk, f"{pfx}bulk_")
                out_atom = expr.outlier.kind if isinstance(expr.outlier, CodecAtom) else AtomKind.BF16
                sv_dt, sv_eb = (SparseValDtype.F32, 4) if out_atom == AtomKind.FP32 else ((BufferDtype.U8, 1) if out_atom == AtomKind.FP8_E4M3 else ((SparseValDtype.I8, 1) if out_atom == AtomKind.INT8 else (SparseValDtype.BF16, 2)))
                self.add_input(BufferSpec(ib, BufferDtype.U8, StreamRole.SPARSE_IDX, k_out)); self.add_input(BufferSpec(valb, sv_dt, StreamRole.SPARSE_VAL, k_out * sv_eb))
                self.fc_sparse_outlier = max(self.fc_sparse_outlier, k_out)
                self.ops.append(CombineStrataOp(sv, (vb,), MicroOpKind.ADD, kind=CombineKind.SPARSE_OUTLIER, sparse_k=k_out, sparse_idx_buf=ib, sparse_val_buf=valb, sparse_val_dtype=SparseValDtype.FP8 if out_atom == AtomKind.FP8_E4M3 else sv_dt, sparse_i8_codomain=(out_atom == AtomKind.INT8), saturate_i8=(out_atom == AtomKind.INT8)))
                return sv
            ov = self.next_ssa("sparse")
            self.ops.append(CombineStrataOp(ov, (self.lower_decode(expr.bulk, f"{pfx}bulk_"), self.lower_decode(expr.outlier, f"{pfx}out_")), MicroOpKind.ADD, kind=CombineKind.SPARSE_OUTLIER, sparse_k=0))
            return ov
        if isinstance(expr, KVCacheCodec):
            vh, vc, sn, ov = self.lower_decode(expr.hot, f"{pfx}hot_"), self.lower_decode(expr.cold, f"{pfx}cold_"), f"{pfx}is_hot", self.next_ssa("kv")
            self.add_input(BufferSpec(sn, BufferDtype.U32_SCALAR, StreamRole.SELECTOR, 0, is_scalar=True))
            self.ops.append(CombineStrataOp(ov, (vh, vc), MicroOpKind.SELECT, selector=sn, kind=CombineKind.KV_CACHE))
            return ov
        for cls, fa, fb, pa, pb, tag, kind in ((SubspaceSplitSum, "subspace", "complement", "sub_", "comp_", "subspace", "subspace_split"), (RecurrentCarryCodec, "base", "carry", "base_", "carry_", "carry", "recurrent_carry")):
            if isinstance(expr, cls):
                ov = self.next_ssa(tag)
                self.ops.append(CombineStrataOp(ov, (self.lower_decode(getattr(expr, fa), f"{pfx}{pa}"), self.lower_decode(getattr(expr, fb), f"{pfx}{pb}")), MicroOpKind.ADD, kind=kind))
                return ov
        raise TypeError(f"Unsupported CodecExpr: {type(expr)}")

    def lower_encode(self, expr: CodecExpr, src: str, pfx: str = "", *, need_recon: bool = False, base_scale_buf: str | None = None, residual_block_k: int = 0) -> str:
        if isinstance(expr, LogRangeCode):
            bw = int(expr.bits)
            dt_lr, pk_lr, bb_lr = ("u8", Packing.BYTE, 64) if bw <= 8 else ("u16", Packing.U16, 128)
            ob_lr, sb_lr, qo_lr = f"{pfx}data", f"{pfx}scale", self.next_ssa("lr_enc")
            self.add_output(BufferSpec(ob_lr, dt_lr, StreamRole.OUTPUT, bb_lr, read_only=False))
            self.add_output(BufferSpec(sb_lr, BufferDtype.F16, StreamRole.SCALE, 4, read_only=False))
            self.ops.append(QuantEncodeOp(qo_lr, src, ob_lr, sb_lr, MicroAtom.LOG_RANGE, ScaleEncoding.FP16_ZP, bw, pk_lr, max(1, int(expr.block_size) or 64)))
            return qo_lr
        if isinstance(expr, OzakiCrtCode):
            ob, rsb, qo = f"{pfx}data", f"{pfx}rscale", self.next_ssa("oz_enc")
            layout = expr.layout(64)
            self.add_output(BufferSpec(ob, BufferDtype.I8, StreamRole.OUTPUT, layout.payload_bytes, read_only=False))
            self.add_output(BufferSpec(rsb, BufferDtype.F32, StreamRole.ROW_SCALE, 4 * layout.scale_elements, read_only=False))
            self.ops.append(QuantEncodeOp(
                qo, src, ob, rsb, MicroAtom.OZAKI_CRT_I8, ScaleEncoding.ROW_F32, 8, Packing.BYTE, layout.block,
                ozaki=expr,
            ))
            return qo
        if isinstance(expr, MixedRadixPack):
            if expr.storage_packing != "direct":
                raise NotImplementedError(f"TODO: GPU RadixPackOp encode for storage_packing={expr.storage_packing!r}; use AOT pack_trit5_bytes / pack_tq1_0_bytes / pack_bitplane2_bytes / pack_swar_tans_block")
            ob, ro = f"{pfx}data", self.next_ssa("rpack")
            if not expr.carry_free_mma:
                cb = int(expr.hw_w_bits)
                dt, bb = ("u8", 64) if cb <= 8 else (("u16", 128) if cb <= 16 else ("u32", 256))
                mr_sb = f"{pfx}scale"
                rads = tuple(max(2, int(r)) for r in expr.effective_radices)
                self.add_output(BufferSpec(ob, dt, StreamRole.OUTPUT, bb, read_only=False))
                self.add_output(BufferSpec(mr_sb, BufferDtype.F16, StreamRole.SCALE, 2, read_only=False))
                self.ops.append(RadixPackOp(ro, src, ob, mr_sb, int(expr.row_pack), int(expr.col_pack), int(expr.base_a), int(expr.base_w), int(expr.q_a_max), int(expr.q_w_max), int(expr.k_window), scale_fmt=ScaleEncoding.FP16, hw_w_bits=cb, mr_unsigned_dense=True, mr_radices=rads))
                return ro
            scale_k = residual_block_k or (INT8_SCALE_LAYOUTS[expr.scale_fmt][0] if expr.scale_fmt == ScaleFmt.BLK64_FP32 else 0)
            rsb = f"{pfx}{'scale' if scale_k else 'rscale'}"
            self.add_output(BufferSpec(ob, BufferDtype.I8, StreamRole.OUTPUT, 64, read_only=False))
            self.add_output(BufferSpec(rsb, BufferDtype.F32, StreamRole.SCALE if scale_k else StreamRole.ROW_SCALE, 4 * (1 + int(expr.unsigned_intra_block and not residual_block_k)), read_only=False))
            self.ops.append(RadixPackOp(ro, src, ob, rsb, int(expr.row_pack), int(expr.col_pack), int(expr.base_a), int(expr.base_w), int(expr.q_a_max), int(expr.q_w_max), int(expr.k_window), scale_fmt=ScaleEncoding.F32, hw_w_bits=8, base_scale_buf=base_scale_buf, scale_block_k=scale_k))
            return ro
        if isinstance(expr, OrthoWrap):
            rec = self.lower_encode(expr.inner, self._emit_ortho(expr, src, is_encode=True), pfx, need_recon=need_recon)
            return self._emit_ortho(expr, rec, is_encode=False) if need_recon else rec
        if isinstance(expr, DiagonalGauge):
            db, gv = f"{pfx}diag", self.next_ssa("diag")
            self.add_input(BufferSpec(db, BufferDtype.F32, StreamRole.DIAG, 256))
            self.ops.append(DiagonalGaugeOp(gv, src, db, False, float(expr.alpha), bool(expr.folded_into_norm)))
            return self.lower_encode(expr.inner, gv, f"{pfx}dg_" if not expr.folded_into_norm else pfx, need_recon=need_recon)
        if isinstance(expr, StreamLutCode):
            b, gd = int(expr.bits_per_index), int(expr.group_dim)
            lat = expr.lattice_coset if expr.lattice_coset in ("e8", "d8", "d4") else None
            cb_lat = f"{pfx}coset" if lat is not None else None
            if expr.entropy_wrap in ("mealy_rans", "rans"):
                ent = expr.entropy_wrap
                n_st = max(1, int(expr.stages))
                pfxs_r = [f"{pfx}s{st}_" for st in range(n_st)] if n_st > 1 else [pfx]
                if cb_lat is not None:
                    self.add_output(BufferSpec(cb_lat, BufferDtype.U8, StreamRole.COSET, 8 if lat in ("e8", "d8") else 16, read_only=False))
                cur_src_r, recs_r = src, []
                for st_i, spfx in enumerate(pfxs_r):
                    wb, sb_r, cb_r, lb_r = f"{spfx}rans_words", f"{spfx}rans_states", f"{spfx}rans_counts", f"{spfx}rans_lut"
                    for sp in (
                        BufferSpec(wb, BufferDtype.U16, StreamRole.OUTPUT, 64, read_only=False),
                        BufferSpec(sb_r, BufferDtype.U32, StreamRole.RANS_STATE, 128, read_only=False),
                        BufferSpec(cb_r, BufferDtype.U16, StreamRole.RANS_COUNT, 64, read_only=False),
                        BufferSpec(lb_r, BufferDtype.U32, StreamRole.RANS_LUT, 8192 if ent == "mealy_rans" else 4096, read_only=False),
                    ):
                        self.add_output(sp)
                    sc_r: str | None = None
                    if self.wire_page_mode:
                        sc_r, sfmt_r, sdt_r, sbb_r = f"{spfx}scale", ScaleEncoding.F32, "f32", 4
                    elif expr.scale_fmt == ScaleFmt.PER_ROW_FP32:
                        sc_r, sfmt_r, sdt_r, sbb_r = f"{spfx}rscale", ScaleEncoding.F32, "f32", 4
                    elif expr.scale_fmt == ScaleFmt.BLK64_FP16:
                        sc_r, sfmt_r, sdt_r, sbb_r = f"{spfx}scale", ScaleEncoding.FP16, "f16", 2
                    else:
                        sfmt_r, sdt_r, sbb_r = ScaleEncoding.NONE, "f32", 0
                    if sc_r:
                        self.add_output(BufferSpec(sc_r, sdt_r, StreamRole.SCALE if self.wire_page_mode or expr.scale_fmt != ScaleFmt.PER_ROW_FP32 else StreamRole.ROW_SCALE, sbb_r, read_only=False))
                    qo = self.next_ssa(f"qenc_rans_s{st_i}" if n_st > 1 else "qenc_rans")
                    use_cb_r = cb_lat if st_i == len(pfxs_r) - 1 else None
                    self.ops.append(QuantEncodeOp(
                        qo, cur_src_r, wb, sc_r, MicroAtom.MEALY_RANS_I8 if ent == "mealy_rans" else MicroAtom.RANS_I8, sfmt_r, 16, Packing(ent), expr.block_size,
                        lut_entries=1024, coset_buf=use_cb_r, lattice_coset=lat if use_cb_r else None, rans_states_buf=sb_r, rans_counts_buf=cb_r, rans_lut_buf=lb_r,
                    ))
                    recs_r.append(qo)
                    if st_i + 1 < len(pfxs_r):
                        rem_r = self.next_ssa(f"rans_rem{st_i}")
                        self.ops.append(ResidualSubOp(rem_r, cur_src_r, qo))
                        cur_src_r = rem_r
                if need_recon and len(recs_r) > 1:
                    acc_r = self.next_ssa("rans_rvq_rec")
                    self.ops.append(CombineStrataOp(acc_r, tuple(recs_r), MicroOpKind.ADD, kind=CombineKind.DUAL_RVQ if len(recs_r) == 2 else CombineKind.RVQ, saturate_i8=False))
                    return acc_r
                return recs_r[-1]
            pk, dt, bb = _BITS_TO_PACKING[b], ("u32" if (b == 6 and gd == 1) else "u8"), max(1, ((64 // gd) * b + 7) // 8)
            pfxs = [f"{pfx}s{st}_" for st in range(expr.stages)] if expr.stages > 1 else [pfx]
            if cb_lat is not None:
                self.add_output(BufferSpec(cb_lat, BufferDtype.U8, StreamRole.COSET, 8 if lat in ("e8", "d8") else 16, read_only=False))
            cur_src, recs_lut = src, []
            for st_i, spfx in enumerate(pfxs):
                ob = f"{spfx}data"; self.add_output(BufferSpec(ob, dt, StreamRole.OUTPUT, bb, read_only=False))
                sb: str | None = None
                if (self.wire_page_mode or expr.native_i8_lookup) and expr.stages > 1:
                    sb, sfmt, sdt_o, sbb_o = f"{spfx}scale", ScaleEncoding.FP16, "f16", 2
                elif self.wire_page_mode:
                    sb, sfmt, sdt_o, sbb_o = f"{pfx}scale", ScaleEncoding.F32, "f32", 4
                elif expr.scale_fmt == ScaleFmt.BLK64_FP16 and st_i == len(pfxs) - 1:
                    sb, sfmt, sdt_o, sbb_o = f"{pfx}scale", ScaleEncoding.FP16, "f16", 2
                else:
                    sfmt, sdt_o, sbb_o = ScaleEncoding.NONE, "f32", 0
                if sb: self.add_output(BufferSpec(sb, sdt_o, StreamRole.SCALE, sbb_o, read_only=False))
                qo = self.next_ssa(f"qenc_s{st_i}" if expr.stages > 1 else "qenc")
                use_cb = cb_lat if st_i == len(pfxs) - 1 else None
                self.ops.append(QuantEncodeOp(
                    qo, cur_src, ob, sb, MicroAtom.LUT_I8 if expr.codebook_codomain == ExecCodomain.I8 else MicroAtom.LUT16, sfmt, b, pk, expr.block_size,
                    lut_entries=expr.lut_entries, coset_buf=use_cb, lattice_coset=lat if use_cb else None,
                ))
                recs_lut.append(qo)
                if st_i + 1 < len(pfxs):
                    rem = self.next_ssa(f"rvq_rem{st_i}")
                    self.ops.append(ResidualSubOp(rem, cur_src, qo))
                    cur_src = rem
            if need_recon and len(recs_lut) > 1:
                acc_l = self.next_ssa("rvq_rec")
                self.ops.append(CombineStrataOp(acc_l, tuple(recs_lut), MicroOpKind.ADD, kind=CombineKind.DUAL_RVQ if len(recs_lut) == 2 else CombineKind.RVQ, saturate_i8=False))
                return acc_l
            return recs_lut[-1]
        if isinstance(expr, CodecAtom):
            if expr.kind == AtomKind.ZERO: return src
            ak, bw, pk, dt, bb, _sg, bias, sf, sdt, sbs, sbb, gm, _nlut = _ATOM_SPEC[expr.kind]
            if expr.scale_fmt is not None:
                block, dtype, nbytes = INT8_SCALE_LAYOUTS[expr.scale_fmt]
                ob = f"{pfx}data"
                sc = f"{pfx}scale" if block else f"{pfx}rscale"
                qo = self.next_ssa("qenc")
                self.add_output(BufferSpec(ob, dt, StreamRole.OUTPUT, bb, read_only=False))
                self.add_output(BufferSpec(sc, dtype.value, StreamRole.SCALE if block else StreamRole.ROW_SCALE, nbytes, read_only=False))
                fmt = (ScaleEncoding.FP16 if dtype is ExecCodomain.F16 else ScaleEncoding.F32) if block else ScaleEncoding.ROW_F32
                self.ops.append(QuantEncodeOp(qo, src, ob, sc, ak, fmt, bw, pk, block))
                return qo
            if self.wire_page_mode and sf == ScaleEncoding.FP16:
                sf, sdt, sbb = ScaleEncoding.F32, "f32", 4
            ob, sb_c, gb, qo = f"{pfx}data", (f"{pfx}scale" if sf != ScaleEncoding.NONE else None), (f"{pfx}gscale" if gm != GlobalScaleMode.NONE else None), self.next_ssa("qenc")
            self.add_output(BufferSpec(ob, dt, StreamRole.OUTPUT, bb, read_only=False))
            if sb_c: self.add_output(BufferSpec(sb_c, sdt, StreamRole.SCALE, sbb, read_only=False))
            if gb: self.add_output(BufferSpec(gb, BufferDtype.F32, StreamRole.GLOBAL_SCALE, 4, read_only=False))
            self.ops.append(QuantEncodeOp(qo, src, ob, sb_c, ak, sf, bw, pk, sbs, gb, gm, lut_entries=(4 if expr.kind == AtomKind.STREAM_LUT_I8 else 16), bias=bias))
            return qo
        if isinstance(expr, SparseOutlierSplit):
            k_out = int(expr.k_outliers)
            if k_out > 0:
                ib, valb, sp_rem = f"{pfx}sp_idx", f"{pfx}sp_val", self.next_ssa("sp_rem")
                out_atom = expr.outlier.kind if isinstance(expr.outlier, CodecAtom) else AtomKind.BF16
                sv_dt, sv_eb = (SparseValDtype.F32, 4) if out_atom == AtomKind.FP32 else ((SparseValDtype.FP8, 1) if out_atom == AtomKind.FP8_E4M3 else ((SparseValDtype.I8, 1) if out_atom == AtomKind.INT8 else (SparseValDtype.BF16, 2)))
                self.add_output(BufferSpec(ib, BufferDtype.U8, StreamRole.SPARSE_IDX, k_out, read_only=False))
                self.add_output(BufferSpec(valb, BufferDtype.U8 if sv_dt == SparseValDtype.FP8 else sv_dt, StreamRole.SPARSE_VAL, k_out * sv_eb, read_only=False))
                self.fc_sparse_outlier = max(self.fc_sparse_outlier, k_out)
                self.ops.append(SparseSelectOp(sp_rem, src, k_out, ib, valb, sv_dt))
                return self.lower_encode(expr.bulk, sp_rem, f"{pfx}bulk_")
            b_rec = self.lower_encode(expr.bulk, src, f"{pfx}bulk_", need_recon=True)
            rem = self.next_ssa("sp0_rem")
            self.ops.append(ResidualSubOp(rem, src, b_rec))
            return self.lower_encode(expr.outlier, rem, f"{pfx}out_", need_recon=need_recon)
        if isinstance(expr, BlockSplitSum):
            active = [s for s in expr.strata if s.width > 0]
            if not active: raise ValueError("BlockSplitSum has no active strata with width > 0")
            if len(active) == 1: return self.lower_encode(active[0].codec, src, pfx, need_recon=need_recon)
            pos = 0
            recs: list[str] = []
            ranges: list[tuple[int, int]] = []
            for i, s in enumerate(active):
                w_s = int(s.width)
                sl = self.next_ssa(f"slice_s{i}")
                self.ops.append(SliceStratumOp(sl, src, pos, w_s))
                out_start, op_start = len(self.outputs), len(self.ops)
                recs.append(self.lower_encode(s.codec, sl, f"{pfx}s{i}_", need_recon=need_recon))
                if 0 < w_s < 64:
                    self._compact_stratum_specs(self.outputs, out_start, op_start, pos, w_s)
                ranges.append((pos, pos + w_s))
                pos += w_s
            ov = self.next_ssa("bsplit_enc")
            self.ops.append(CombineStrataOp(ov, tuple(recs), MicroOpKind.ADD, tuple(ranges), kind=CombineKind.BLOCK_SPLIT))
            return ov
        if isinstance(expr, ResidualCode):
            b_rec = self.lower_encode(expr.base, src, f"{pfx}base_", need_recon=True)
            rem = self.next_ssa("rem")
            self.ops.append(ResidualSubOp(rem, src, b_rec))
            need_sum = bool(need_recon or expr.mmse_gauge)
            block = INT8_SCALE_LAYOUTS[expr.base.scale_fmt][0] if expr.is_bilinear_i8 else 0
            base_scale = f"{pfx}base_{'scale' if block else 'rscale'}" if expr.is_bilinear_i8 else None
            r_rec = self.lower_encode(expr.bilinear_residual_codec, rem, f"{pfx}res_", need_recon=need_sum, base_scale_buf=base_scale, residual_block_k=block)
            if expr.rank_r > 0:
                rsb = f"{pfx}res_scale"
                self.add_output(BufferSpec(rsb, BufferDtype.F32, StreamRole.GLOBAL_SCALE, 4, read_only=False))
                rs_out = self.next_ssa("res_scale_st")
                self.ops.append(MmseGainOp(rs_out, r_rec, r_rec, rsb, fixed_unit=True))
                r_rec = rs_out
            if not need_sum:
                return r_rec
            sum_rec = self.next_ssa("res_rec")
            self.ops.append(CombineStrataOp(sum_rec, (b_rec, r_rec), MicroOpKind.ADD, kind=CombineKind.RESIDUAL))
            if expr.mmse_gauge:
                gb, ov = f"{pfx}mmse_gain", self.next_ssa("mmse_enc")
                self.add_output(BufferSpec(gb, BufferDtype.F32, StreamRole.GLOBAL_SCALE, 4, read_only=False))
                self.ops.append(MmseGainOp(ov, src, sum_rec, gb))
                return ov
            return sum_rec
        if isinstance(expr, RecurrentCarryCodec):
            b_rec = self.lower_encode(expr.base, src, f"{pfx}base_", need_recon=True)
            rem = self.next_ssa("carry_err")
            self.ops.append(ResidualSubOp(rem, src, b_rec))
            c_rec = self.lower_encode(expr.carry, rem, f"{pfx}carry_", need_recon=need_recon)
            if not need_recon:
                return c_rec
            ov = self.next_ssa("carry_rec")
            self.ops.append(CombineStrataOp(ov, (b_rec, c_rec), MicroOpKind.ADD, kind=CombineKind.RECURRENT_CARRY))
            return ov
        for cls2, fa, fb, pa, pb in ((SubspaceSplitSum, "subspace", "complement", "sub_", "comp_"), (KVCacheCodec, "hot", "cold", "hot_", "cold_")):
            if isinstance(expr, cls2):
                self.lower_encode(getattr(expr, fa), src, f"{pfx}{pa}")
                return self.lower_encode(getattr(expr, fb), src, f"{pfx}{pb}")
        raise TypeError(f"Unsupported CodecExpr: {type(expr)}")


def lower_codec_expr(expr: CodecExpr, *, direction: Direction = Direction.DECODE, skip_fwht: bool = False, wire_page_mode: bool = False, residual_block_k: int = 0) -> CodecMicroProgram:
    b = _LowerBuilder(direction=direction, skip_fwht=skip_fwht, wire_page_mode=wire_page_mode)
    res = b.lower_decode(expr, residual_block_k=residual_block_k) if direction == Direction.DECODE else b.lower_encode(expr, "in_pair")
    outputs = (BufferSpec("out_pair", BufferDtype.F32, StreamRole.OUTPUT, 256, read_only=False),) if direction == Direction.DECODE else tuple(b.outputs)
    return CodecMicroProgram(tuple(b.ops), tuple(b.inputs), outputs, res, direction, expr, effective_bpe(expr), _expr_is_adjoint(expr), bool(skip_fwht), 64, b.metal4_kernel, tuple(b.metal4_helpers), b.fc_lut_bits, b.fc_sparse_outlier)


def codec_page_layout(expr_or_micro: CodecExpr | CodecMicroProgram, page_bytes: int = 4096) -> CodecPageLayout:
    """Derive exact 4KB RDMA page framing purely from ``CodecMicroProgram.outputs`` (zero whitelists)."""
    micro = expr_or_micro if isinstance(expr_or_micro, CodecMicroProgram) else lower_codec_expr(expr_or_micro, direction=Direction.ENCODE, skip_fwht=True, wire_page_mode=True)
    # Order primary payload streams before scale/sparse metadata so legacy had8/had6_pk match bit-for-bit.
    role_ord = {StreamRole.OUTPUT: 0, StreamRole.PAYLOAD: 0, StreamRole.SCALE: 1, StreamRole.GLOBAL_SCALE: 2, StreamRole.SPARSE_IDX: 3, StreamRole.SPARSE_VAL: 4}
    raw_streams = sorted(micro.outputs, key=lambda s: (role_ord.get(s.role, 5), 0))
    if not raw_streams:
        return CodecPageLayout(max(1, page_bytes // 128), 128, page_bytes, 16.0, ())
    specs_meta: list[tuple[str, str, int, int]] = []
    for sp in raw_streams:
        raw_bb = max(1, int(sp.block_bytes))
        blk_bb = ((raw_bb + 1) // 2) * 2
        al = 4 if (sp.dtype in (BufferDtype.F32, BufferDtype.U32, BufferDtype.I32) or (blk_bb >= 4 and (blk_bb % 4) == 0)) else 2
        specs_meta.append((sp.name, sp.dtype, blk_bb, al))
    raw_blk_bytes = sum(bb for _, _, bb, _ in specs_meta)
    bpp = max(1, int(page_bytes) // max(1, raw_blk_bytes))
    while bpp > 1:
        off = 0
        for _, _, bb, al in specs_meta:
            off = ((off + al - 1) // al) * al + bpp * bb
        if off <= page_bytes:
            break
        bpp -= 1
    out_specs: list[tuple[str, str, int, int, int]] = []
    off = 0
    for nm, dt, bb, al in specs_meta:
        off = ((off + al - 1) // al) * al
        out_specs.append((nm, dt, bb, off, al))
        off += bpp * bb
    eff_bpe = round((float(page_bytes) * 8.0) / float(bpp * 64), 4)
    scale_offset = next((spec[3] for stream, spec in zip(raw_streams, out_specs)
                         if stream.role in (StreamRole.SCALE, StreamRole.GLOBAL_SCALE, StreamRole.ROW_SCALE, StreamRole.BLK64_SCALE)), 0)
    return CodecPageLayout(bpp, raw_blk_bytes, int(page_bytes), eff_bpe, tuple(out_specs), scale_offset)


@dataclass(frozen=True)
class CodecPage:
    encoder: CodecMicroProgram
    decoder: CodecMicroProgram
    layout: CodecPageLayout

    @classmethod
    @lru_cache(maxsize=256)
    def bind(cls, expr, *, skip_fwht, page_bytes=4096):
        enc, dec = (lower_codec_expr(expr, direction=d, skip_fwht=skip_fwht, wire_page_mode=True)
                    for d in (Direction.ENCODE, Direction.DECODE))
        return cls(enc, dec, codec_page_layout(enc, page_bytes))

    def program(self, direction):
        return self.encoder if direction == Direction.ENCODE else self.decoder


# 3. Backend Visitor A: Apple AIR64 LLVM SSA (f32 + i8 unified, encode + decode + coherent)


def _air_f32_hex(val: float) -> str:
    f32 = struct.unpack("<f", struct.pack("<f", float(val)))[0]
    bits = struct.unpack(">Q", struct.pack(">d", float(f32)))[0]
    return f"0x{bits:016X}"


def _air_simd_xor_u16(val_i32: str, mask: int, tag: str, out: list[str]) -> str:
    out.append(
        f"  %{tag}_n = or i32 {val_i32}, 1065353216\n  %{tag}_f = bitcast i32 %{tag}_n to float\n"
        f"  %{tag}_xf = call fast float @air.simd_shuffle_xor.f32(float %{tag}_f, i16 {mask}) #15\n"
        f"  %{tag}_xi = bitcast float %{tag}_xf to i32\n  %{tag}_x = and i32 %{tag}_xi, 65535"
    )
    return f"%{tag}_x"


def _air_sym_lut16_decode(idx_i32: str, mags: tuple[float, ...], tag: str, out: list[str], *, sign_mag: bool = False) -> str:
    """Branchless 4-level register decode for 16-entry anti-symmetric or sign-magnitude LUT."""
    if sign_mag:
        out.append(f"  %{tag}_neg = icmp uge i32 {idx_i32}, 8\n  %{tag}_m = and i32 {idx_i32}, 7")
    else:
        out.append(f"  %{tag}_neg = icmp ult i32 {idx_i32}, 8\n  %{tag}_m0 = sub i32 7, {idx_i32}\n  %{tag}_m1 = sub i32 {idx_i32}, 8\n  %{tag}_m = select i1 %{tag}_neg, i32 %{tag}_m0, i32 %{tag}_m1")
    out.append(f"  %{tag}_b0 = and i32 %{tag}_m, 1\n  %{tag}_i0 = icmp ne i32 %{tag}_b0, 0\n  %{tag}_b1 = and i32 %{tag}_m, 2\n  %{tag}_i1 = icmp ne i32 %{tag}_b1, 0\n  %{tag}_b2 = and i32 %{tag}_m, 4\n  %{tag}_i2 = icmp ne i32 %{tag}_b2, 0")
    h = [_air_f32_hex(v) for v in mags]
    out.append(
        f"  %{tag}_l0 = select i1 %{tag}_i0, float {h[1]}, float {h[0]}\n  %{tag}_l1 = select i1 %{tag}_i0, float {h[3]}, float {h[2]}\n"
        f"  %{tag}_l2 = select i1 %{tag}_i0, float {h[5]}, float {h[4]}\n  %{tag}_l3 = select i1 %{tag}_i0, float {h[7]}, float {h[6]}\n"
        f"  %{tag}_m01 = select i1 %{tag}_i1, float %{tag}_l1, float %{tag}_l0\n  %{tag}_m23 = select i1 %{tag}_i1, float %{tag}_l3, float %{tag}_l2\n"
        f"  %{tag}_v = select i1 %{tag}_i2, float %{tag}_m23, float %{tag}_m01\n  %{tag}_nv = fneg float %{tag}_v\n"
        f"  %{tag}_out = select i1 %{tag}_neg, float %{tag}_nv, float %{tag}_v"
    )
    return f"%{tag}_out"


def _air_sym_lut16_encode(u_var: str, mags: tuple[float, ...], mids: tuple[float, ...], tag: str, out: list[str], *, sign_mag: bool = False) -> tuple[str, str]:
    """Branchless 3-step binary search returning ``(idx_i32 in 0..15, recon_f32)``."""
    out.append(f"  %{tag}_neg = fcmp fast olt float {u_var}, 0.000000e+00\n  %{tag}_au = call fast float @air.fast_fabs.f32(float {u_var}) #11")
    mh = [_air_f32_hex(v) for v in mids]
    vh = [_air_f32_hex(v) for v in mags]
    out.append(
        f"  %{tag}_gt3 = fcmp fast ogt float %{tag}_au, {mh[3]}\n"
        f"  %{tag}_gt1 = fcmp fast ogt float %{tag}_au, {mh[1]}\n  %{tag}_gt5 = fcmp fast ogt float %{tag}_au, {mh[5]}\n"
        f"  %{tag}_gt0 = fcmp fast ogt float %{tag}_au, {mh[0]}\n  %{tag}_gt2 = fcmp fast ogt float %{tag}_au, {mh[2]}\n"
        f"  %{tag}_gt4 = fcmp fast ogt float %{tag}_au, {mh[4]}\n  %{tag}_gt6 = fcmp fast ogt float %{tag}_au, {mh[6]}\n"
        f"  %{tag}_i01 = select i1 %{tag}_gt0, i32 1, i32 0\n  %{tag}_i23 = select i1 %{tag}_gt2, i32 3, i32 2\n"
        f"  %{tag}_i45 = select i1 %{tag}_gt4, i32 5, i32 4\n  %{tag}_i67 = select i1 %{tag}_gt6, i32 7, i32 6\n"
        f"  %{tag}_il = select i1 %{tag}_gt1, i32 %{tag}_i23, i32 %{tag}_i01\n  %{tag}_ih = select i1 %{tag}_gt5, i32 %{tag}_i67, i32 %{tag}_i45\n"
        f"  %{tag}_mi = select i1 %{tag}_gt3, i32 %{tag}_ih, i32 %{tag}_il\n"
        f"  %{tag}_v01 = select i1 %{tag}_gt0, float {vh[1]}, float {vh[0]}\n  %{tag}_v23 = select i1 %{tag}_gt2, float {vh[3]}, float {vh[2]}\n"
        f"  %{tag}_v45 = select i1 %{tag}_gt4, float {vh[5]}, float {vh[4]}\n  %{tag}_v67 = select i1 %{tag}_gt6, float {vh[7]}, float {vh[6]}\n"
        f"  %{tag}_vl = select i1 %{tag}_gt1, float %{tag}_v23, float %{tag}_v01\n  %{tag}_vh = select i1 %{tag}_gt5, float %{tag}_v67, float %{tag}_v45\n"
        f"  %{tag}_rv = select i1 %{tag}_gt3, float %{tag}_vh, float %{tag}_vl\n  %{tag}_nrv = fneg float %{tag}_rv\n"
        f"  %{tag}_rec = select i1 %{tag}_neg, float %{tag}_nrv, float %{tag}_rv"
    )
    if sign_mag:
        out.append(f"  %{tag}_ni = or i32 %{tag}_mi, 8\n  %{tag}_idx = select i1 %{tag}_neg, i32 %{tag}_ni, i32 %{tag}_mi")
    else:
        out.append(f"  %{tag}_ni = sub i32 7, %{tag}_mi\n  %{tag}_pi = add nuw i32 %{tag}_mi, 8\n  %{tag}_idx = select i1 %{tag}_neg, i32 %{tag}_ni, i32 %{tag}_pi")
    return (f"%{tag}_idx", f"%{tag}_rec")


def _air_f32_to_e4m3(val_f: str, tag: str, out: list[str]) -> tuple[str, str]:
    """Branchless IEEE FP8 E4M3fn encode returning ``(u8_in_i32, recon_f32)``."""
    out.append(
        f"  %{tag}_cl = call fast float @air.fast_clamp.f32(float {val_f}, float {_air_f32_hex(-448.0)}, float {_air_f32_hex(448.0)}) #11\n"
        f"  %{tag}_neg = fcmp fast olt float %{tag}_cl, 0.000000e+00\n  %{tag}_ax = call fast float @air.fast_fabs.f32(float %{tag}_cl) #11\n"
        f"  %{tag}_bi = bitcast float %{tag}_ax to i32\n  %{tag}_e32s = lshr i32 %{tag}_bi, 23\n  %{tag}_e32 = and i32 %{tag}_e32s, 255\n"
        f"  %{tag}_m32 = and i32 %{tag}_bi, 8388607\n  %{tag}_sub_c = icmp ult i32 %{tag}_e32, 121\n"
        f"  %{tag}_sf = fmul fast float %{tag}_ax, {_air_f32_hex(512.0)}\n  %{tag}_sr = call fast float @air.fast_rint.f32(float %{tag}_sf) #11\n"
        f"  %{tag}_si0 = fptosi float %{tag}_sr to i32\n  %{tag}_si1 = icmp sgt i32 %{tag}_si0, 7\n  %{tag}_sub_m = select i1 %{tag}_si1, i32 7, i32 %{tag}_si0\n"
        f"  %{tag}_e8_0 = sub i32 %{tag}_e32, 120\n  %{tag}_mr = add i32 %{tag}_m32, 524288\n  %{tag}_m8_0 = lshr i32 %{tag}_mr, 20\n"
        f"  %{tag}_ov = icmp uge i32 %{tag}_m8_0, 8\n  %{tag}_e8_1 = add i32 %{tag}_e8_0, 1\n"
        f"  %{tag}_e8 = select i1 %{tag}_ov, i32 %{tag}_e8_1, i32 %{tag}_e8_0\n  %{tag}_m8 = select i1 %{tag}_ov, i32 0, i32 %{tag}_m8_0\n"
        f"  %{tag}_e8s = shl i32 %{tag}_e8, 3\n  %{tag}_nmag0 = or i32 %{tag}_e8s, %{tag}_m8\n  %{tag}_cap = icmp ugt i32 %{tag}_nmag0, 126\n"
        f"  %{tag}_nmag = select i1 %{tag}_cap, i32 126, i32 %{tag}_nmag0\n  %{tag}_mag = select i1 %{tag}_sub_c, i32 %{tag}_sub_m, i32 %{tag}_nmag\n"
        f"  %{tag}_sb = select i1 %{tag}_neg, i32 128, i32 0\n  %{tag}_u8 = or i32 %{tag}_sb, %{tag}_mag"
    )
    out.append(_air_e4m3(f"%{tag}_u8", f"%{tag}_rec", f"{tag}_d"))
    return (f"%{tag}_u8", f"%{tag}_rec")


def _air_e4m3(u: str, out: str, p: str) -> str:
    return (
        f"  %{p}_s = shl i32 {u}, 24\n  %{p}_sgn = and i32 %{p}_s, -2147483648\n  %{p}_e0 = lshr i32 {u}, 3\n  %{p}_e = and i32 %{p}_e0, 15\n  %{p}_m = and i32 {u}, 7\n"
        f"  %{p}_ez = icmp eq i32 %{p}_e, 0\n  %{p}_en = add i32 %{p}_e, 120\n  %{p}_ns = shl i32 %{p}_en, 23\n  %{p}_ms = shl i32 %{p}_m, 20\n  %{p}_nb = or i32 %{p}_ns, %{p}_ms\n"
        f"  %{p}_mf = sitofp i32 %{p}_m to float\n  %{p}_sub = fmul fast float %{p}_mf, 0x3F60000000000000\n  %{p}_si = bitcast float %{p}_sub to i32\n"
        f"  %{p}_mag = select i1 %{p}_ez, i32 %{p}_si, i32 %{p}_nb\n  %{p}_all = or i32 %{p}_sgn, %{p}_mag\n  {out} = bitcast i32 %{p}_all to float"
    )


def _air_f32_to_bf16_rn(val: str, tag: str, out: list[str]) -> tuple[str, str]:
    out.append(
        f"  %{tag}_bc = bitcast float {val} to i32\n  %{tag}_lo = lshr i32 %{tag}_bc, 16\n  %{tag}_lsb = and i32 %{tag}_lo, 1\n"
        f"  %{tag}_r0 = add i32 %{tag}_bc, 32767\n  %{tag}_r1 = add i32 %{tag}_r0, %{tag}_lsb\n"
        f"  %{tag}_u = lshr i32 %{tag}_r1, 16\n  %{tag}_rs = shl i32 %{tag}_u, 16\n  %{tag}_rec = bitcast i32 %{tag}_rs to float"
    )
    return (f"%{tag}_u", f"%{tag}_rec")


def _air_e2m1(u: str, out: str, p: str) -> str:
    return (
        f"  %{p}_mag = and i32 {u}, 7\n  %{p}_neg = and i32 {u}, 8\n  %{p}_in = icmp ne i32 %{p}_neg, 0\n  %{p}_sh = shl i32 %{p}_mag, 2\n"
        f"  %{p}_enc = lshr i32 {_FP4_PACKED_2X_U32}, %{p}_sh\n  %{p}_h = and i32 %{p}_enc, 15\n  %{p}_hf = sitofp i32 %{p}_h to float\n"
        f"  %{p}_v = fmul fast float %{p}_hf, 5.000000e-01\n  %{p}_nv = fneg float %{p}_v\n  {out} = select i1 %{p}_in, float %{p}_nv, float %{p}_v"
    )


def _air_scale_u8_decode(fmt: ScaleEncoding, su: str, dst: str, p: str) -> str:
    if fmt == ScaleEncoding.E4M3:
        return _air_e4m3(su, dst, p)
    return f"  %{p}_sl = shl i32 {su}, 23\n  {dst} = bitcast i32 %{p}_sl to float"


def _air_gep_load(ty: str, ptr: str, idx: str, dst_p: str, dst_v: str, align: int, addrspace: str = "addrspace(1)", *, coherent: bool = False) -> str:
    if coherent and addrspace == "addrspace(1)" and ty in ("i16", "i32", "i64"):
        return f"  {dst_p} = getelementptr inbounds {ty}, {ty} addrspace(1)* {ptr}, i64 {idx}\n  {dst_v} = call {ty} @air.load.system_coherent.volatile.{ty}.p1{ty}({ty} addrspace(1)* noundef align {align} {dst_p}) #9"
    return f"  {dst_p} = getelementptr inbounds {ty}, {ty} {addrspace}* {ptr}, i64 {idx}\n  {dst_v} = load {ty}, {ty} {addrspace}* {dst_p}, align {align}"


def _air_gep_store(ty: str, val: str, ptr: str, idx: str, dst_p: str, align: int, addrspace: str = "addrspace(1)", *, coherent: bool = False) -> str:
    if coherent and addrspace == "addrspace(1)" and ty in ("i16", "i32", "i64"):
        return f"  {dst_p} = getelementptr inbounds {ty}, {ty} addrspace(1)* {ptr}, i64 {idx}\n  call void @air.store.system_coherent.volatile.{ty}.p1{ty}({ty} {val}, {ty} addrspace(1)* noundef align {align} {dst_p}) #9"
    return f"  {dst_p} = getelementptr inbounds {ty}, {ty} {addrspace}* {ptr}, i64 {idx}\n  store {ty} {val}, {ty} {addrspace}* {dst_p}, align {align}"


def _sym_int_quant_params(ak: MicroAtom, bias: int) -> tuple[float, int, int]:
    """Canonical (qmax, mask_bits, bias_add) shared by AIR and CUDA backends."""
    if ak in (MicroAtom.INT8, MicroAtom.MIXED_RADIX_I8):
        return (127.0, 255, 0)
    if ak == MicroAtom.INT6:
        return (31.0, 63, -int(bias))
    return (7.0, 15, 0)


class CodecMicroEmitter:
    """Single target-agnostic micro-IR op dispatcher over a thin ISA backend."""

    def __init__(self, backend: Any) -> None:
        self.backend = backend

    def emit(self, prog: CodecMicroProgram, target_name: str) -> str:
        be = self.backend
        out: list[str] = []
        vmap = be.begin(prog, target_name, out)
        for op in prog.ops:
            q = f"{target_name}_{op.out}" if be.qualify_tags else op.out
            if isinstance(op, LoadBitsOp): vmap[op.out] = be.load_bits(op, target_name, q, out)
            elif isinstance(op, DequantAtomOp): vmap[op.out] = be.dequant_atom(op, vmap[op.src], target_name, q, out)
            elif isinstance(op, ScaleApplyOp): vmap[op.out] = be.apply_scale(op, vmap[op.src], q, out)
            elif isinstance(op, DiagonalGaugeOp): vmap[op.out] = be.apply_diag(op, vmap[op.src], target_name, q, out)
            elif isinstance(op, OrthoTransformOp): vmap[op.out] = be.apply_ortho(op, vmap[op.src], target_name, q, out)
            elif isinstance(op, CombineStrataOp): vmap[op.out] = be.combine_strata(op, [vmap[s] for s in op.sources], target_name, q, out)
            elif isinstance(op, SparseSelectOp): vmap[op.out] = be.sparse_select(op, vmap[op.src], target_name, q, out)
            elif isinstance(op, QuantEncodeOp):
                if op.atom_kind == MicroAtom.INT8 and (op.block_size == 0 or op.block_size > prog.block_size):
                    raise NotImplementedError("INT8 scale reduction spans more than one codec micro-tile")
                vmap[op.out] = be.quant_encode(op, vmap[op.src], target_name, q, out)
            elif isinstance(op, ResidualSubOp): vmap[op.dst] = be.residual_sub(op, vmap[op.lhs], vmap[op.rhs], q, out)
            elif isinstance(op, SliceStratumOp): vmap[op.dst] = be.slice_stratum(op, vmap[op.src], target_name, q, out)
            elif isinstance(op, RadixPackOp):
                if op.base_scale_buf is not None:
                    raise NotImplementedError("Residual radix encoding requires the per-stratum base scale")
                vmap[op.out] = be.radix_pack(op, vmap[op.src], target_name, q, out)
            elif isinstance(op, RadixUnpackOp): vmap[op.out] = be.radix_unpack(op, vmap[op.src], q, out)
            elif isinstance(op, MmseGainOp): vmap[op.out] = be.mmse_gain(op, vmap[op.orig_src], vmap[op.recon_src], q, out)
            else: raise NotImplementedError(f"Unsupported CodecMicroOp {type(op).__name__} in {type(be).__name__}")
        return be.finish(prog, target_name, vmap, out)


class AirSsaBackend:
    """Thin Apple AIR64 LLVM SSA backend driven by ``CodecMicroEmitter``."""

    qualify_tags: bool = True

    def __init__(
        self, codomain: ExecCodomain = ExecCodomain.F32, tg_lut_bufs: Mapping[str, str] | None = None, *,
        defer_row_scale: bool = False, defer_blk_scale: bool = False, coherent: bool = False,
        lane_var: str = "%lane", in_pair: tuple[str, str] = ("%in_pair_a", "%in_pair_b"),
        buf_map: Mapping[str, str] | None = None, buf_types: Mapping[str, str] | None = None,
        inv_row_scale_var: str | None = None, row_var: str | None = None,
    ) -> None:
        self.codomain, self.tg_lut_bufs = codomain, (dict(tg_lut_bufs) if tg_lut_bufs else {})
        self.defer_row_scale, self.defer_blk_scale = bool(defer_row_scale), bool(defer_blk_scale)
        self.coherent, self.lane_var, self.in_pair = bool(coherent), lane_var, in_pair
        self.buf_map: dict[str, str] = dict(buf_map) if buf_map else {}
        self.buf_types: dict[str, str] = dict(buf_types) if buf_types else {}
        self.inv_row_scale_var: str | None = inv_row_scale_var
        self.row_var: str | None = row_var
        self._spec_ty: dict[str, str] = {}

    def _ptr_as(self, buf_name: str, target_ty: str, tag: str, out: list[str]) -> str:
        raw = self.buf_map.get(buf_name, f"%{buf_name}")
        cur_ty = self.buf_types.get(buf_name, self._spec_ty.get(buf_name, target_ty))
        if cur_ty == target_ty:
            return raw
        out.append(f"  %{tag}_bc = bitcast {cur_ty} addrspace(1)* {raw} to {target_ty} addrspace(1)*")
        return f"%{tag}_bc"

    @staticmethod
    def _add_i8(lhs: str, rhs: str, dst: str, tag: str, *, saturate: bool) -> str:
        if not saturate: return f"  {dst} = add i8 {lhs}, {rhs}"
        return (
            f"  %{tag}_x = sext i8 {lhs} to i32\n  %{tag}_y = sext i8 {rhs} to i32\n  %{tag}_s = add nsw i32 %{tag}_x, %{tag}_y\n"
            f"  %{tag}_lo = icmp slt i32 %{tag}_s, -128\n  %{tag}_c0 = select i1 %{tag}_lo, i32 -128, i32 %{tag}_s\n"
            f"  %{tag}_hi = icmp sgt i32 %{tag}_c0, 127\n  %{tag}_c1 = select i1 %{tag}_hi, i32 127, i32 %{tag}_c0\n  {dst} = trunc i32 %{tag}_c1 to i8"
        )

    def begin(self, prog: CodecMicroProgram, p: str, out: list[str]) -> dict[str, tuple[str, str]]:
        if self.codomain == ExecCodomain.I8 and prog.direction != Direction.DECODE: raise ValueError("emit_codec_air_ssa_i8 requires direction='decode'")
        self._spec_ty = {sp.name: BUFFER_ABI[sp.dtype].llvm for sp in (*prog.inputs, *prog.outputs)}
        lv = self.lane_var
        out.extend([
            f"  ; CodecMicroProgram ({prog.direction}, codomain={self.codomain}, bpe={prog.effective_bpe:.3f}, kernel={prog.metal4_kernel or 'generic'})",
            f"  %{p}_lane64 = zext i32 {lv} to i64\n  %{p}_lane2 = shl nuw i32 {lv}, 1\n  %{p}_lane2_1 = or i32 %{p}_lane2, 1\n  %{p}_lane2_64 = zext i32 %{p}_lane2 to i64\n  %{p}_lane2_1_64 = zext i32 %{p}_lane2_1 to i64",
        ])
        return {"in_pair": self.in_pair} if prog.direction == Direction.ENCODE else {}

    def finish(self, prog: CodecMicroProgram, p: str, ssa: dict[str, tuple[str, str]], out: list[str]) -> str:
        if self.codomain == ExecCodomain.I8:
            ra, rb = ssa.get(prog.result_ssa, ("0", "0"))
            out.append(f"  %{p}_out_i8a = add i8 {ra}, 0\n  %{p}_out_i8b = add i8 {rb}, 0")
        elif prog.direction == Direction.DECODE:
            ra, rb = ssa.get(prog.result_ssa, ("0.000000e+00", "0.000000e+00"))
            out.append(f"  %{p}_out_a = fadd fast float {ra}, 0.000000e+00\n  %{p}_out_b = fadd fast float {rb}, 0.000000e+00")
        return "\n".join(out) + "\n"

    def _wrap_i8_f32(self, fn: Any, op: Any, src: tuple[str, str], p: str, q: str, out: list[str]) -> tuple[str, str]:
        if self.codomain != ExecCodomain.I8:
            return fn(op, src, p, q, out)
        sa, sb = src
        out.append(f"  %{q}_fa = sitofp i8 {sa} to float\n  %{q}_fb = sitofp i8 {sb} to float")
        ra, rb = fn(op, (f"%{q}_fa", f"%{q}_fb"), p, q, out)
        out.append(f"  %{q}_ia = fptosi float {ra} to i8\n  %{q}_ib = fptosi float {rb} to i8")
        return (f"%{q}_ia", f"%{q}_ib")

    def sparse_select(self, op: SparseSelectOp, src: tuple[str, str], p: str, q: str, out: list[str]) -> tuple[str, str]:
        return self._wrap_i8_f32(self._sp_select, op, src, p, q, out)

    def quant_encode(self, op: QuantEncodeOp, src: tuple[str, str], p: str, q: str, out: list[str]) -> tuple[str, str]:
        return self._wrap_i8_f32(self._qenc, op, src, p, q, out)

    def residual_sub(self, op: ResidualSubOp, lhs: tuple[str, str], rhs: tuple[str, str], q: str, out: list[str]) -> tuple[str, str]:
        _ = op
        (la, lb), (ra, rb) = lhs, rhs
        out.append(f"  %{q}_a = sub i8 {la}, {ra}\n  %{q}_b = sub i8 {lb}, {rb}" if self.codomain == ExecCodomain.I8 else f"  %{q}_a = fsub fast float {la}, {ra}\n  %{q}_b = fsub fast float {lb}, {rb}")
        return (f"%{q}_a", f"%{q}_b")

    def slice_stratum(self, op: SliceStratumOp, src: tuple[str, str], p: str, q: str, out: list[str]) -> tuple[str, str]:
        (sa, sb), lo, hi = src, int(op.col_start), int(op.col_start) + int(op.col_width)
        ty_s, z_s = ("i8", "0") if self.codomain == ExecCodomain.I8 else ("float", "0.000000e+00")
        out.append(
            f"  %{q}_age = icmp uge i32 %{p}_lane2, {lo}\n  %{q}_alt = icmp ult i32 %{p}_lane2, {hi}\n  %{q}_ain = and i1 %{q}_age, %{q}_alt\n  %{q}_a = select i1 %{q}_ain, {ty_s} {sa}, {ty_s} {z_s}\n"
            f"  %{q}_bge = icmp uge i32 %{p}_lane2_1, {lo}\n  %{q}_blt = icmp ult i32 %{p}_lane2_1, {hi}\n  %{q}_bin = and i1 %{q}_bge, %{q}_blt\n  %{q}_b = select i1 %{q}_bin, {ty_s} {sb}, {ty_s} {z_s}"
        )
        return (f"%{q}_a", f"%{q}_b")

    def radix_pack(self, op: RadixPackOp, src: tuple[str, str], p: str, q: str, out: list[str]) -> tuple[str, str]:
        sfmt = (op.scale_fmt if op.scale_buf else ScaleEncoding.NONE)
        pk = Packing.U16 if int(op.hw_w_bits) == 16 else (Packing.U32 if int(op.hw_w_bits) > 16 else Packing.BYTE)
        if op.mr_unsigned_dense and op.mr_radices:
            # Canonical unsigned mixed-radix ABI (matches codec_optimizer._quantize_mixed_radix_lane_2d & DequantAtomOp).
            rads = tuple(max(2, int(r)) for r in op.mr_radices)
            strides: list[int] = []
            st_c = 1
            for rv_i in rads:
                strides.append(st_c); st_c *= rv_i
            sa, sb = src
            if self.row_var is not None and len(rads) > 1:
                out.append(f"  %{q}_mrl = urem i32 {self.row_var}, {len(rads)}")
                r_v, st_v, h_v, inv_h_v = str(rads[0]), str(strides[0]), _air_f32_hex(0.5 * float(rads[0] - 1)), _air_f32_hex(1.0 / max(0.5, 0.5 * float(rads[0] - 1)))
                seed_v = _air_f32_hex(1.8 / max(0.5, 0.5 * float(rads[0] - 1)))
                for li in range(1, len(rads)):
                    out.append(
                        f"  %{q}_eq{li} = icmp eq i32 %{q}_mrl, {li}\n"
                        f"  %{q}_rv{li} = select i1 %{q}_eq{li}, i32 {rads[li]}, i32 {r_v}\n"
                        f"  %{q}_sv{li} = select i1 %{q}_eq{li}, i32 {strides[li]}, i32 {st_v}\n"
                        f"  %{q}_hv{li} = select i1 %{q}_eq{li}, float {_air_f32_hex(0.5 * float(rads[li] - 1))}, float {h_v}\n"
                        f"  %{q}_ihv{li} = select i1 %{q}_eq{li}, float {_air_f32_hex(1.0 / max(0.5, 0.5 * float(rads[li] - 1)))}, float {inv_h_v}\n"
                        f"  %{q}_sdv{li} = select i1 %{q}_eq{li}, float {_air_f32_hex(1.8 / max(0.5, 0.5 * float(rads[li] - 1)))}, float {seed_v}"
                    )
                    r_v, st_v, h_v, inv_h_v, seed_v = f"%{q}_rv{li}", f"%{q}_sv{li}", f"%{q}_hv{li}", f"%{q}_ihv{li}", f"%{q}_sdv{li}"
                out.append(f"  %{q}_rm1i = sub nuw i32 {r_v}, 1\n  %{q}_rm1 = uitofp i32 %{q}_rm1i to float")
                rm1_v = f"%{q}_rm1"
            else:
                r0 = rads[0]
                r_v, st_v = str(r0), "1"
                h_v, inv_h_v = _air_f32_hex(0.5 * float(r0 - 1)), _air_f32_hex(1.0 / max(0.5, 0.5 * float(r0 - 1)))
                seed_v, rm1_v = _air_f32_hex(1.8 / max(0.5, 0.5 * float(r0 - 1))), _air_f32_hex(float(r0 - 1))
            bm, _ = self._emit_pair_absmax(sa, sb, q, out, simd_max=True)
            need_ls = (self.row_var is not None and any(r <= 5 for r in rads)) or (self.row_var is None and rads[0] <= 5)
            need_abs = (self.row_var is not None and any(r > 5 for r in rads)) or (self.row_var is None and rads[0] > 5)
            if need_ls:
                # Canonical least-squares scale fit for bv <= 5 (matches codec_optimizer._quantize_mixed_radix_lane_2d).
                out.append(
                    f"  %{q}_sq0 = fmul fast float {sa}, {sa}\n  %{q}_sq1 = fmul fast float {sb}, {sb}\n"
                    f"  %{q}_sql = fadd fast float %{q}_sq0, %{q}_sq1\n  %{q}_sqs = call fast float @air.simd_sum.f32(float %{q}_sql) #15\n"
                    f"  %{q}_msq = fmul fast float %{q}_sqs, {_air_f32_hex(1.0 / 64.0)}\n"
                    f"  %{q}_msqc = call fast float @air.fast_fmax.f32(float %{q}_msq, float {_air_f32_hex(1e-20)}) #11\n"
                    f"  %{q}_irms = call fast float @air.fast_rsqrt.f32(float %{q}_msqc) #11\n"
                    f"  %{q}_rms = fmul fast float %{q}_msq, %{q}_irms\n"
                    f"  %{q}_sc0r = fmul fast float %{q}_rms, {seed_v}\n"
                    f"  %{q}_sc0 = call fast float @air.fast_fmax.f32(float %{q}_sc0r, float {_air_f32_hex(1e-7)}) #11\n"
                    f"  %{q}_i0s = fdiv fast float 1.000000e+00, %{q}_sc0\n"
                    f"  %{q}_m0a = fmul fast float {sa}, %{q}_i0s\n  %{q}_s0a = fadd fast float %{q}_m0a, {h_v}\n"
                    f"  %{q}_r0a = call fast float @air.fast_rint.f32(float %{q}_s0a) #11\n"
                    f"  %{q}_c0a = call fast float @air.fast_clamp.f32(float %{q}_r0a, float 0.000000e+00, float {rm1_v}) #11\n"
                    f"  %{q}_q0a = fsub fast float %{q}_c0a, {h_v}\n"
                    f"  %{q}_m0b = fmul fast float {sb}, %{q}_i0s\n  %{q}_s0b = fadd fast float %{q}_m0b, {h_v}\n"
                    f"  %{q}_r0b = call fast float @air.fast_rint.f32(float %{q}_s0b) #11\n"
                    f"  %{q}_c0b = call fast float @air.fast_clamp.f32(float %{q}_r0b, float 0.000000e+00, float {rm1_v}) #11\n"
                    f"  %{q}_q0b = fsub fast float %{q}_c0b, {h_v}\n"
                    f"  %{q}_n0 = fmul fast float {sa}, %{q}_q0a\n  %{q}_n1 = fmul fast float {sb}, %{q}_q0b\n"
                    f"  %{q}_nl = fadd fast float %{q}_n0, %{q}_n1\n  %{q}_num = call fast float @air.simd_sum.f32(float %{q}_nl) #15\n"
                    f"  %{q}_d0l = fmul fast float %{q}_q0a, %{q}_q0a\n  %{q}_d1l = fmul fast float %{q}_q0b, %{q}_q0b\n"
                    f"  %{q}_dl = fadd fast float %{q}_d0l, %{q}_d1l\n  %{q}_den0 = call fast float @air.simd_sum.f32(float %{q}_dl) #15\n"
                    f"  %{q}_den = call fast float @air.fast_fmax.f32(float %{q}_den0, float 1.000000e+00) #11\n"
                    f"  %{q}_ls = fdiv fast float %{q}_num, %{q}_den\n"
                    f"  %{q}_scls = call fast float @air.fast_fmax.f32(float %{q}_ls, float {_air_f32_hex(1e-7)}) #11"
                )
            if need_abs:
                out.append(
                    f"  %{q}_scab0 = fmul fast float {bm}, {inv_h_v}\n"
                    f"  %{q}_scabs = call fast float @air.fast_fmax.f32(float %{q}_scab0, float {_air_f32_hex(1e-7)}) #11"
                )
            if need_ls and need_abs:
                out.append(f"  %{q}_isls = icmp ule i32 {r_v}, 5\n  %{q}_sc = select i1 %{q}_isls, float %{q}_scls, float %{q}_scabs")
            elif need_ls:
                out.append(f"  %{q}_sc = fadd fast float %{q}_scls, 0.000000e+00")
            else:
                out.append(f"  %{q}_sc = fadd fast float %{q}_scabs, 0.000000e+00")
            sc_rec = self._emit_store_scale_blk64(f"%{q}_sc", op.scale_buf, sfmt, q, out)
            out.append(f"  %{q}_inv = fdiv fast float 1.000000e+00, {sc_rec}")
            mask_bits = 0xFFFFFFFF if pk == Packing.U32 else (0xFFFF if pk == Packing.U16 else 0xFF)
            us, recs = [], []
            for i, s in ((0, sa), (1, sb)):
                out.append(
                    f"  %{q}_d{i} = fmul fast float {s}, %{q}_inv\n  %{q}_sh{i} = fadd fast float %{q}_d{i}, {h_v}\n"
                    f"  %{q}_r{i} = call fast float @air.fast_rint.f32(float %{q}_sh{i}) #11\n"
                    f"  %{q}_c{i} = call fast float @air.fast_clamp.f32(float %{q}_r{i}, float 0.000000e+00, float {rm1_v}) #11\n"
                    f"  %{q}_ui{i} = fptoui float %{q}_c{i} to i32\n  %{q}_pk{i} = mul nuw i32 %{q}_ui{i}, {st_v}\n"
                    f"  %{q}_u{i} = and i32 %{q}_pk{i}, {mask_bits}\n"
                    f"  %{q}_dc{i} = fsub fast float %{q}_c{i}, {h_v}\n  %{q}_rec{i} = fmul fast float %{q}_dc{i}, {sc_rec}"
                )
                us.append(f"%{q}_u{i}"); recs.append(f"%{q}_rec{i}")
            self._emit_pack_store(us[0], us[1], op.out_buf, pk, p, q, out)
            return (recs[0], recs[1])
        qmax_ov = float(max(1, int(op.q_w_max)))
        return self._qenc(QuantEncodeOp(op.out, op.src, op.out_buf, op.scale_buf, MicroAtom.INT8, sfmt, int(op.hw_w_bits), pk, 64, qmax_override=qmax_ov), src, p, q, out)

    def mmse_gain(self, op: MmseGainOp, orig: tuple[str, str], recon: tuple[str, str], q: str, out: list[str]) -> tuple[str, str]:
        (oa, ob), (ra, rb) = orig, recon
        if op.fixed_unit:
            self._emit_store_scale_blk64("1.000000e+00", op.gain_buf, "f32", q, out)
            return recon
        out.append(
            f"  %{q}_n0 = fmul fast float {oa}, {ra}\n  %{q}_n1 = fmul fast float {ob}, {rb}\n"
            f"  %{q}_nl = fadd fast float %{q}_n0, %{q}_n1\n  %{q}_num = call fast float @air.simd_sum.f32(float %{q}_nl) #15\n"
            f"  %{q}_d0 = fmul fast float {ra}, {ra}\n  %{q}_d1 = fmul fast float {rb}, {rb}\n"
            f"  %{q}_dl = fadd fast float %{q}_d0, %{q}_d1\n  %{q}_den = call fast float @air.simd_sum.f32(float %{q}_dl) #15\n"
            f"  %{q}_ok = fcmp fast ogt float %{q}_den, {_air_f32_hex(1e-12)}\n"
            f"  %{q}_ds = select i1 %{q}_ok, float %{q}_den, float 1.000000e+00\n"
            f"  %{q}_g0 = fdiv fast float %{q}_num, %{q}_ds\n  %{q}_g = select i1 %{q}_ok, float %{q}_g0, float 1.000000e+00"
        )
        self._emit_store_scale_blk64(f"%{q}_g", op.gain_buf, "f32", q, out)
        out.append(f"  %{q}_a = fmul fast float {ra}, %{q}_g\n  %{q}_b = fmul fast float {rb}, %{q}_g")
        return (f"%{q}_a", f"%{q}_b")

    def radix_unpack(self, op: RadixUnpackOp, src: tuple[str, str], q: str, out: list[str]) -> tuple[str, str]:
        sa, sb = src
        wt = float(int(op.base_a) ** int(op.slot_u) * int(op.base_w) ** int(op.slot_v))
        inv_w = _air_f32_hex(1.0 / max(1.0, wt))
        out.append(f"  %{q}_ra = fmul fast float {sa}, {inv_w}\n  %{q}_rb = fmul fast float {sb}, {inv_w}")
        return (f"%{q}_ra", f"%{q}_rb")

    def _load_packed6(self, buf_name: str, va: str, vb: str, q: str, out: list[str], *, coherent: bool) -> None:
        p16, lv = self._ptr_as(buf_name, "i16", f"{q}_b16", out), self.lane_var
        out.append(
            f"  %{q}_q = and i32 {lv}, 3\n  %{q}_g = lshr i32 {lv}, 2\n  %{q}_rd = icmp ult i32 %{q}_q, 3\n  br i1 %{q}_rd, label %{q}_rdo, label %{q}_rdz\n"
            f"{q}_rdo:\n  %{q}_g3 = mul nuw i32 %{q}_g, 3\n  %{q}_o16 = add nuw i32 %{q}_g3, %{q}_q\n  %{q}_o64 = zext i32 %{q}_o16 to i64\n"
            + _air_gep_load("i16", p16, f"%{q}_o64", f"%{q}_sp16", f"%{q}_h16", 2, coherent=coherent)
            + f"\n  %{q}_h32 = zext i16 %{q}_h16 to i32\n  br label %{q}_rdm\n{q}_rdz:\n  br label %{q}_rdm\n{q}_rdm:\n  %{q}_hv = phi i32 [ %{q}_h32, %{q}_rdo ], [ 0, %{q}_rdz ]"
        )
        hx1 = _air_simd_xor_u16(f"%{q}_hv", 1, f"{q}_x1", out)
        hx3 = _air_simd_xor_u16(hx1, 2, f"{q}_x3", out)
        out.append(
            f"  %{q}_p0 = and i32 %{q}_hv, 4095\n  %{q}_p1a = lshr i32 {hx1}, 12\n  %{q}_p1b = and i32 %{q}_hv, 255\n"
            f"  %{q}_p1bs = shl nuw i32 %{q}_p1b, 4\n  %{q}_p1 = or i32 %{q}_p1a, %{q}_p1bs\n"
            f"  %{q}_p2a = lshr i32 {hx3}, 8\n  %{q}_p2b = and i32 %{q}_hv, 15\n  %{q}_p2bs = shl nuw i32 %{q}_p2b, 8\n"
            f"  %{q}_p2 = or i32 %{q}_p2a, %{q}_p2bs\n  %{q}_p3 = lshr i32 {hx1}, 4\n"
            f"  %{q}_is0 = icmp eq i32 %{q}_q, 0\n  %{q}_is1 = icmp eq i32 %{q}_q, 1\n  %{q}_is2 = icmp eq i32 %{q}_q, 2\n"
            f"  %{q}_p23 = select i1 %{q}_is2, i32 %{q}_p2, i32 %{q}_p3\n  %{q}_p123 = select i1 %{q}_is1, i32 %{q}_p1, i32 %{q}_p23\n"
            f"  %{q}_pv = select i1 %{q}_is0, i32 %{q}_p0, i32 %{q}_p123\n  {va} = and i32 %{q}_pv, 63\n  %{q}_u1s = lshr i32 %{q}_pv, 6\n  {vb} = and i32 %{q}_u1s, 63"
        )

    def _lane0_coh_f32(self, buf_name: str, is_f16: bool, tag: str, out: list[str]) -> str:
        ty, al = ("i16", 2) if is_f16 else ("i32", 4)
        ptr = self._ptr_as(buf_name, ty, f"{tag}_p", out)
        cvt = f"  %{tag}_h = bitcast i16 %{tag}_u to half\n  %{tag}_f0 = fpext half %{tag}_h to float" if is_f16 else f"  %{tag}_f0 = bitcast i32 %{tag}_u to float"
        out.append(
            f"  %{tag}_l0 = icmp eq i32 {self.lane_var}, 0\n  br i1 %{tag}_l0, label %{tag}_ld, label %{tag}_lz\n{tag}_ld:\n"
            + _air_gep_load(ty, ptr, "0", f"%{tag}_gp", f"%{tag}_u", al, coherent=True)
            + f"\n{cvt}\n  br label %{tag}_lm\n{tag}_lz:\n  br label %{tag}_lm\n{tag}_lm:\n"
            f"  %{tag}_pv = phi float [ %{tag}_f0, %{tag}_ld ], [ 0.000000e+00, %{tag}_lz ]\n  %{tag}_f = call fast float @air.simd_sum.f32(float %{tag}_pv) #15"
        )
        return f"%{tag}_f"

    def _load_coh_u8_arr(self, buf_name: str, k: int, tag: str, out: list[str]) -> list[str]:
        if k <= 4:
            ty, al = ("i16", 2) if k <= 2 else ("i32", 4)
            p = self._ptr_as(buf_name, ty, f"{tag}_p", out)
            ld = _air_gep_load(ty, p, "0", f"%{tag}_wp", f"%{tag}_wr", al, coherent=True)
            out.append(ld + (f"\n  %{tag}_w = zext i16 %{tag}_wr to i32" if k <= 2 else f"\n  %{tag}_w = add i32 %{tag}_wr, 0"))
            out.extend(f"  %{tag}_s{i} = lshr i32 %{tag}_w, {i * 8}\n  %{tag}_u{i} = and i32 %{tag}_s{i}, 255" for i in range(k))
        else:
            p16 = self._ptr_as(buf_name, "i16", f"{tag}_p", out)
            for i in range(k):
                out.append(_air_gep_load("i16", p16, str(i // 2), f"%{tag}_gp{i}", f"%{tag}_h{i}", 2, coherent=True) + f"\n  %{tag}_z{i} = zext i16 %{tag}_h{i} to i32\n  %{tag}_s{i} = lshr i32 %{tag}_z{i}, {(i & 1) * 8}\n  %{tag}_u{i} = and i32 %{tag}_s{i}, 255")
        return [f"%{tag}_u{i}" for i in range(k)]

    def _store_coh_u8_arr(self, buf_name: str, vals: list[str], tag: str, out: list[str]) -> None:
        k = len(vals)
        if k <= 2:
            p16 = self._ptr_as(buf_name, "i16", f"{tag}_p16", out)
            out.append(f"  %{tag}_w16 = trunc i32 {vals[0]} to i16" if k == 1 else f"  %{tag}_h = shl i32 {vals[1]}, 8\n  %{tag}_w32 = or i32 {vals[0]}, %{tag}_h\n  %{tag}_w16 = trunc i32 %{tag}_w32 to i16")
            out.append(_air_gep_store("i16", f"%{tag}_w16", p16, "0", f"%{tag}_sp", 2, coherent=self.coherent))
        elif k <= 4:
            p32, acc = self._ptr_as(buf_name, "i32", f"{tag}_p32", out), vals[0]
            for i in range(1, k):
                out.append(f"  %{tag}_sh{i} = shl i32 {vals[i]}, {i * 8}\n  %{tag}_ac{i} = or i32 {acc}, %{tag}_sh{i}"); acc = f"%{tag}_ac{i}"
            out.append(_air_gep_store("i32", acc, p32, "0", f"%{tag}_sp", 4, coherent=self.coherent))
        else:
            p16 = self._ptr_as(buf_name, "i16", f"{tag}_p16", out)
            for wi in range((k + 1) // 2):
                lo = vals[2 * wi]
                out.append(f"  %{tag}_h{wi} = shl i32 {vals[2 * wi + 1]}, 8\n  %{tag}_w{wi} = or i32 {lo}, %{tag}_h{wi}\n  %{tag}_16_{wi} = trunc i32 %{tag}_w{wi} to i16" if 2 * wi + 1 < k else f"  %{tag}_16_{wi} = trunc i32 {lo} to i16")
                out.append(_air_gep_store("i16", f"%{tag}_16_{wi}", p16, str(wi), f"%{tag}_sp{wi}", 2, coherent=self.coherent))

    def _load_u8(self, buf_name: str, byte_idx_i32: str, tag: str, out: list[str]) -> str:
        """Load one unsigned byte as i32, using aligned i16 system_coherent.volatile when coherent=True."""
        if self.coherent:
            p16 = self._ptr_as(buf_name, "i16", f"{tag}_p16", out)
            out.append(
                f"  %{tag}_w = lshr i32 {byte_idx_i32}, 1\n  %{tag}_w64 = zext i32 %{tag}_w to i64\n"
                + _air_gep_load("i16", p16, f"%{tag}_w64", f"%{tag}_gp", f"%{tag}_v16", 2, coherent=True)
                + f"\n  %{tag}_z32 = zext i16 %{tag}_v16 to i32\n  %{tag}_odd = and i32 {byte_idx_i32}, 1\n"
                f"  %{tag}_sh = shl nuw i32 %{tag}_odd, 3\n  %{tag}_sr = lshr i32 %{tag}_z32, %{tag}_sh\n"
                f"  %{tag}_u8 = and i32 %{tag}_sr, 255"
            )
            return f"%{tag}_u8"
        p8 = self._ptr_as(buf_name, "i8", f"{tag}_p8", out)
        out.append(
            f"  %{tag}_i64 = zext i32 {byte_idx_i32} to i64\n"
            + _air_gep_load("i8", p8, f"%{tag}_i64", f"%{tag}_gp", f"%{tag}_b8", 1, coherent=False)
            + f"\n  %{tag}_u8 = zext i8 %{tag}_b8 to i32"
        )
        return f"%{tag}_u8"

    def _gather_warp_elem(self, ua: str, ub: str, g_idx_i32: str, hi: int, tag: str, out: list[str]) -> str:
        """Gather quantized element at global index g_idx_i32 in [0, hi) from warp pair (ua, ub), else 0."""
        out.append(
            f"  %{tag}_ok = icmp ult i32 {g_idx_i32}, {hi}\n  %{tag}_gc = select i1 %{tag}_ok, i32 {g_idx_i32}, i32 0\n"
            f"  %{tag}_sl = lshr i32 %{tag}_gc, 1\n  %{tag}_s16 = trunc i32 %{tag}_sl to i16\n"
            f"  %{tag}_va = call i32 @air.simd_shuffle.i32(i32 {ua}, i16 %{tag}_s16) #15\n"
            f"  %{tag}_vb = call i32 @air.simd_shuffle.i32(i32 {ub}, i16 %{tag}_s16) #15\n"
            f"  %{tag}_od = and i32 %{tag}_gc, 1\n  %{tag}_is1 = icmp ne i32 %{tag}_od, 0\n"
            f"  %{tag}_vv = select i1 %{tag}_is1, i32 %{tag}_vb, i32 %{tag}_va\n"
            f"  %{tag}_out = select i1 %{tag}_ok, i32 %{tag}_vv, i32 0"
        )
        return f"%{tag}_out"

    def _emit_compact_byte_val(self, ua: str, ub: str, bi_i32: str, lo: int, hi: int, bw: int, tag: str, out: list[str]) -> str:
        out.append(f"  %{tag}_bp = shl nuw i32 {bi_i32}, 3\n  %{tag}_d0 = udiv i32 %{tag}_bp, {bw}\n  %{tag}_sh = urem i32 %{tag}_bp, {bw}")
        acc = "0"
        for k in range(math.ceil((8 + bw - math.gcd(8, bw)) / bw)):
            out.append(f"  %{tag}_g{k} = add nuw i32 %{tag}_d0, {lo + k}")
            vk = self._gather_warp_elem(ua, ub, f"%{tag}_g{k}", hi, f"{tag}_e{k}", out)
            out.append(f"  %{tag}_m{k} = and i32 {vk}, {(1 << bw) - 1}\n  %{tag}_s{k} = shl nuw i32 %{tag}_m{k}, {bw * k}\n  %{tag}_a{k} = or i32 {acc}, %{tag}_s{k}")
            acc = f"%{tag}_a{k}"
        out.append(f"  %{tag}_sr = lshr i32 {acc}, %{tag}_sh\n  %{tag}_by = and i32 %{tag}_sr, 255")
        return f"%{tag}_by"

    def _store_u8_arr_exact(self, buf_name: str, vals: list[str], tag: str, out: list[str]) -> None:
        """Store k bytes from lane 0: coherent i16 pairs when coherent=True, exact i8 bytes otherwise."""
        k = len(vals)
        if not k:
            return
        if self.coherent:
            p16 = self._ptr_as(buf_name, "i16", f"{tag}_p16", out)
            for wi in range((k + 1) // 2):
                lo_v = vals[2 * wi]
                if 2 * wi + 1 < k:
                    out.append(f"  %{tag}_h{wi} = shl i32 {vals[2 * wi + 1]}, 8\n  %{tag}_w{wi} = or i32 {lo_v}, %{tag}_h{wi}\n  %{tag}_16_{wi} = trunc i32 %{tag}_w{wi} to i16")
                else:
                    out.append(f"  %{tag}_16_{wi} = trunc i32 {lo_v} to i16")
                out.append(_air_gep_store("i16", f"%{tag}_16_{wi}", p16, str(wi), f"%{tag}_sp{wi}", 2, coherent=True))
            return
        p8 = self._ptr_as(buf_name, "i8", f"{tag}_p8", out)
        for bi, v in enumerate(vals):
            out.append(f"  %{tag}_b8_{bi} = trunc i32 {v} to i8\n" + _air_gep_store("i8", f"%{tag}_b8_{bi}", p8, str(bi), f"%{tag}_sp{bi}", 1, coherent=False))

    def load_bits(self, op: LoadBitsOp, p: str, q: str, out: list[str]) -> tuple[str, str]:
        va, vb, pk, gd, lv = f"%{q}_a", f"%{q}_b", op.packing, max(1, int(op.group_dim)), self.lane_var
        if pk in (Packing.ZERO, Packing.RANS, Packing.MEALY_RANS):
            out.append(f"  {va} = add i32 0, 0\n  {vb} = add i32 0, 0")
            return (va, vb)
        if 0 < int(op.stratum_width) < 64:
            lo, w_s, bw = int(op.lane_offset), int(op.stratum_width), max(1, int(op.bitwidth))
            hi = lo + w_s
            vm = (1 << bw) - 1 if bw < 32 else -1
            is_u16, is_u32 = (pk == Packing.U16), (pk == Packing.U32)
            max_by = max(0, ((w_s + gd - 1) // gd * bw + 7) // 8 - 1)
            bp_w = self._ptr_as(op.buf_name, "i16" if is_u16 else "i32", f"{q}_csb", out) if (is_u16 or is_u32) else ""
            for idx_k, (elem_v, dst_v) in enumerate(((f"%{p}_lane2", va), (f"%{p}_lane2_1", vb))):
                out.append(
                    f"  %{q}_ge{idx_k} = icmp uge i32 {elem_v}, {lo}\n  %{q}_lt{idx_k} = icmp ult i32 {elem_v}, {hi}\n"
                    f"  %{q}_in{idx_k} = and i1 %{q}_ge{idx_k}, %{q}_lt{idx_k}\n"
                    f"  %{q}_d{idx_k} = sub i32 {elem_v}, {lo}\n  %{q}_loc{idx_k} = select i1 %{q}_in{idx_k}, i32 %{q}_d{idx_k}, i32 0"
                )
                gi_v = f"%{q}_loc{idx_k}"
                if gd > 1:
                    gsh = gd.bit_length() - 1
                    out.append(f"  %{q}_gi{idx_k} = lshr i32 {gi_v}, {gsh}")
                    gi_v = f"%{q}_gi{idx_k}"
                if is_u16 or is_u32:
                    ty, al = ("i16", 2) if is_u16 else ("i32", 4)
                    out.append(
                        f"  %{q}_l64_{idx_k} = zext i32 {gi_v} to i64\n"
                        + _air_gep_load(ty, bp_w, f"%{q}_l64_{idx_k}", f"%{q}_cp{idx_k}", f"%{q}_cr{idx_k}", al, coherent=self.coherent)
                        + (f"\n  %{q}_cu{idx_k} = add i32 %{q}_cr{idx_k}, 0" if ty == "i32" else f"\n  %{q}_cu{idx_k} = zext {ty} %{q}_cr{idx_k} to i32")
                        + f"\n  {dst_v} = select i1 %{q}_in{idx_k}, i32 %{q}_cu{idx_k}, i32 0"
                    )
                elif pk == Packing.BYTE:
                    bu = self._load_u8(op.buf_name, gi_v, f"{q}_cb{idx_k}", out)
                    out.append(f"  {dst_v} = select i1 %{q}_in{idx_k}, i32 {bu}, i32 0")
                elif bw in (1, 2, 4):
                    by_sh, lm, sm = {1: (3, 7, 0), 2: (2, 3, 1), 4: (1, 1, 2)}[bw]
                    sh_ir = f"  %{q}_cs{idx_k} = and i32 {gi_v}, {lm}" if sm == 0 else f"  %{q}_cm{idx_k} = and i32 {gi_v}, {lm}\n  %{q}_cs{idx_k} = shl i32 %{q}_cm{idx_k}, {sm}"
                    out.append(f"  %{q}_cby{idx_k} = lshr i32 {gi_v}, {by_sh}")
                    bu = self._load_u8(op.buf_name, f"%{q}_cby{idx_k}", f"{q}_cb{idx_k}", out)
                    out.append(
                        f"{sh_ir}\n  %{q}_cx{idx_k} = lshr i32 {bu}, %{q}_cs{idx_k}\n  %{q}_cv{idx_k} = and i32 %{q}_cx{idx_k}, {vm}\n"
                        f"  {dst_v} = select i1 %{q}_in{idx_k}, i32 %{q}_cv{idx_k}, i32 0"
                    )
                else:
                    out.append(
                        f"  %{q}_bt{idx_k} = mul nuw i32 {gi_v}, {bw}\n  %{q}_cby{idx_k} = lshr i32 %{q}_bt{idx_k}, 3\n  %{q}_cs{idx_k} = and i32 %{q}_bt{idx_k}, 7\n"
                        f"  %{q}_b1r{idx_k} = add nuw i32 %{q}_cby{idx_k}, 1\n  %{q}_b1ok{idx_k} = icmp ule i32 %{q}_b1r{idx_k}, {max_by}\n"
                        f"  %{q}_b1c{idx_k} = select i1 %{q}_b1ok{idx_k}, i32 %{q}_b1r{idx_k}, i32 %{q}_cby{idx_k}"
                    )
                    b0 = self._load_u8(op.buf_name, f"%{q}_cby{idx_k}", f"{q}_cb0_{idx_k}", out)
                    b1 = self._load_u8(op.buf_name, f"%{q}_b1c{idx_k}", f"{q}_cb1_{idx_k}", out)
                    out.append(
                        f"  %{q}_z1s_{idx_k} = shl i32 {b1}, 8\n  %{q}_cw_{idx_k} = or i32 {b0}, %{q}_z1s_{idx_k}\n"
                        f"  %{q}_cx_{idx_k} = lshr i32 %{q}_cw_{idx_k}, %{q}_cs{idx_k}\n  %{q}_cv_{idx_k} = and i32 %{q}_cx_{idx_k}, {vm}\n"
                        f"  {dst_v} = select i1 %{q}_in{idx_k}, i32 %{q}_cv_{idx_k}, i32 0"
                    )
            return (va, vb)
        if self.coherent and gd == 1 and pk in (Packing.BYTE, Packing.NIBBLE, Packing.PACKED_B2, Packing.PACKED6_3W8L, Packing.U16, Packing.U32):
            if pk in (Packing.BYTE, Packing.NIBBLE):
                ty, al, sh_h, m_lo, sh_e, m_e = ("i32", 4, 16, 65535, 8, 255) if pk == Packing.BYTE else ("i16", 2, 8, 255, 4, 15)
                pt = self._ptr_as(op.buf_name, ty, f"{q}_bt", out)
                w32_ir = f"  %{q}_w32 = zext i16 %{q}_wr to i32\n" if ty == "i16" else f"  %{q}_w32 = add i32 %{q}_wr, 0\n"
                out.append(
                    f"  %{q}_evn = and i32 {lv}, 1\n  %{q}_do = icmp eq i32 %{q}_evn, 0\n  br i1 %{q}_do, label %{q}_ld, label %{q}_ldz\n"
                    f"{q}_ld:\n  %{q}_l2 = lshr i32 {lv}, 1\n  %{q}_o64 = zext i32 %{q}_l2 to i64\n"
                    + _air_gep_load(ty, pt, f"%{q}_o64", f"%{q}_p", f"%{q}_wr", al, coherent=True)
                    + f"\n{w32_ir}  %{q}_wlo = and i32 %{q}_w32, {m_lo}\n  %{q}_whi = lshr i32 %{q}_w32, {sh_h}\n  br label %{q}_ldm\n"
                    f"{q}_ldz:\n  br label %{q}_ldm\n{q}_ldm:\n  %{q}_lo = phi i32 [ %{q}_wlo, %{q}_ld ], [ 0, %{q}_ldz ]\n  %{q}_hi = phi i32 [ %{q}_whi, %{q}_ld ], [ 0, %{q}_ldz ]"
                )
                hx = _air_simd_xor_u16(f"%{q}_hi", 1, f"{q}_hx", out)
                out.append(f"  %{q}_pk = select i1 %{q}_do, i32 %{q}_lo, i32 {hx}\n  {va} = and i32 %{q}_pk, {m_e}\n  %{q}_b1 = lshr i32 %{q}_pk, {sh_e}\n  {vb} = and i32 %{q}_b1, {m_e}")
            elif pk == Packing.PACKED_B2:
                p16 = self._ptr_as(op.buf_name, "i16", f"{q}_b16", out)
                out.append(
                    f"  %{q}_q = and i32 {lv}, 3\n  %{q}_do = icmp eq i32 %{q}_q, 0\n  br i1 %{q}_do, label %{q}_ld, label %{q}_ldz\n"
                    f"{q}_ld:\n  %{q}_g = lshr i32 {lv}, 2\n  %{q}_o64 = zext i32 %{q}_g to i64\n"
                    + _air_gep_load("i16", p16, f"%{q}_o64", f"%{q}_p16", f"%{q}_w16", 2, coherent=True)
                    + f"\n  %{q}_w32 = zext i16 %{q}_w16 to i32\n  br label %{q}_ldm\n{q}_ldz:\n  br label %{q}_ldm\n{q}_ldm:\n  %{q}_v0 = phi i32 [ %{q}_w32, %{q}_ld ], [ 0, %{q}_ldz ]"
                )
                v1 = _air_simd_xor_u16(f"%{q}_v0", 1, f"{q}_x1", out)
                out.append(f"  %{q}_v01 = or i32 %{q}_v0, {v1}")
                v2 = _air_simd_xor_u16(f"%{q}_v01", 2, f"{q}_x2", out)
                out.append(f"  %{q}_all = or i32 %{q}_v01, {v2}\n  %{q}_sh = shl nuw i32 %{q}_q, 2\n  %{q}_nib = lshr i32 %{q}_all, %{q}_sh\n  {va} = and i32 %{q}_nib, 3\n  %{q}_b1 = lshr i32 %{q}_nib, 2\n  {vb} = and i32 %{q}_b1, 3")
            elif pk == Packing.PACKED6_3W8L:
                self._load_packed6(op.buf_name, va, vb, q, out, coherent=True)
            else:
                ty, al = ("i16", 2) if pk == Packing.U16 else ("i32", 4)
                bp = self._ptr_as(op.buf_name, ty, f"{q}_bt", out)
                for i, v, ls in ((0, va, f"%{p}_lane2_64"), (1, vb, f"%{p}_lane2_1_64")):
                    out.append(_air_gep_load(ty, bp, ls, f"%{q}_p{i}", f"%{q}_r{i}", al, coherent=True) + f"\n  {v} = {'add i32' if ty == 'i32' else f'zext {ty}'} %{q}_r{i} {', 0' if ty == 'i32' else 'to i32'}")
        elif gd > 1:
            g_sh, bw, bp8 = (gd // 2).bit_length() - 1, int(op.bitwidth), self._ptr_as(op.buf_name, "i8", f"{q}_b8", out)
            gi, pre = (lv, "") if g_sh == 0 else (f"%{q}_gi", f"  %{q}_gi = lshr i32 {lv}, {g_sh}\n")
            if bw in (1, 2, 4):
                by_sh, lm, sm, vm = {1: (3, 7, 0, 1), 2: (2, 3, 1, 3), 4: (1, 1, 2, 15)}[bw]
                sh_ir = f"  %{q}_s0 = and i32 {gi}, {lm}" if sm == 0 else f"  %{q}_m = and i32 {gi}, {lm}\n  %{q}_s0 = shl i32 %{q}_m, {sm}"
                out.append(f"{pre}  %{q}_by = lshr i32 {gi}, {by_sh}\n  %{q}_by64 = zext i32 %{q}_by to i64\n" + _air_gep_load("i8", bp8, f"%{q}_by64", f"%{q}_p", f"%{q}_byte", 1) + f"\n  %{q}_u = zext i8 %{q}_byte to i32\n{sh_ir}\n  %{q}_r0 = lshr i32 %{q}_u, %{q}_s0\n  {va} = and i32 %{q}_r0, {vm}\n  {vb} = add i32 {va}, 0")
            else:
                max_by, vm = max(0, ((64 // gd) * bw + 7) // 8 - 1), (1 << bw) - 1
                out.append(f"{pre}  %{q}_bt = mul nuw i32 {gi}, {bw}\n  %{q}_by = lshr i32 %{q}_bt, 3\n  %{q}_s0 = and i32 %{q}_bt, 7\n  %{q}_b1r = add nuw i32 %{q}_by, 1\n  %{q}_b1ok = icmp ule i32 %{q}_b1r, {max_by}\n  %{q}_b1c = select i1 %{q}_b1ok, i32 %{q}_b1r, i32 %{q}_by\n  %{q}_b64 = zext i32 %{q}_by to i64\n  %{q}_b1 = zext i32 %{q}_b1c to i64\n" + _air_gep_load("i8", bp8, f"%{q}_b64", f"%{q}_p0", f"%{q}_r0", 1) + "\n" + _air_gep_load("i8", bp8, f"%{q}_b1", f"%{q}_p1", f"%{q}_r1", 1) + f"\n  %{q}_z0 = zext i8 %{q}_r0 to i32\n  %{q}_z1 = zext i8 %{q}_r1 to i32\n  %{q}_z1s = shl i32 %{q}_z1, 8\n  %{q}_w = or i32 %{q}_z0, %{q}_z1s\n  %{q}_x0 = lshr i32 %{q}_w, %{q}_s0\n  {va} = and i32 %{q}_x0, {vm}\n  {vb} = add i32 {va}, 0")
        elif pk in (Packing.PACKED_B1, Packing.PACKED_B2):
            bp8, (sb, lm, sm, bw, vm) = self._ptr_as(op.buf_name, "i8", f"{q}_b8", out), ((2, 3, 1, 1, 1) if pk == Packing.PACKED_B1 else (1, 1, 2, 2, 3))
            out.append(f"  %{q}_by = lshr i32 {lv}, {sb}\n  %{q}_by64 = zext i32 %{q}_by to i64\n" + _air_gep_load("i8", bp8, f"%{q}_by64", f"%{q}_p", f"%{q}_byte", 1) + f"\n  %{q}_u = zext i8 %{q}_byte to i32\n  %{q}_m = and i32 {lv}, {lm}\n  %{q}_s0 = shl i32 %{q}_m, {sm}\n  %{q}_s1 = add nuw i32 %{q}_s0, {bw}\n  %{q}_r0 = lshr i32 %{q}_u, %{q}_s0\n  %{q}_r1 = lshr i32 %{q}_u, %{q}_s1\n  {va} = and i32 %{q}_r0, {vm}\n  {vb} = and i32 %{q}_r1, {vm}")
        elif pk == Packing.PACKED_B3:
            out.append(f"  %{q}_bt = mul nuw i32 {lv}, 6\n  %{q}_by = lshr i32 %{q}_bt, 3\n  %{q}_sh = and i32 %{q}_bt, 7\n"
                       f"  %{q}_cross = icmp ugt i32 %{q}_sh, 2\n  %{q}_step = zext i1 %{q}_cross to i32\n  %{q}_next = add nuw i32 %{q}_by, %{q}_step")
            lo = self._load_u8(op.buf_name, f"%{q}_by", f"{q}_lo", out)
            hi = self._load_u8(op.buf_name, f"%{q}_next", f"{q}_hi", out)
            out.append(f"  %{q}_hs = shl i32 {hi}, 8\n  %{q}_w = or i32 {lo}, %{q}_hs\n  %{q}_pair = lshr i32 %{q}_w, %{q}_sh\n"
                       f"  {va} = and i32 %{q}_pair, 7\n  %{q}_odd = lshr i32 %{q}_pair, 3\n  {vb} = and i32 %{q}_odd, 7")
        elif pk == Packing.NIBBLE:
            bp8 = self._ptr_as(op.buf_name, "i8", f"{q}_b8", out)
            out.append(_air_gep_load("i8", bp8, f"%{p}_lane64", f"%{q}_p", f"%{q}_byte", 1) + f"\n  %{q}_u = zext i8 %{q}_byte to i32\n  {va} = and i32 %{q}_u, 15\n  %{q}_h = lshr i32 %{q}_u, 4\n  {vb} = and i32 %{q}_h, 15")
        elif pk == Packing.PACKED6_3W8L:
            self._load_packed6(op.buf_name, va, vb, q, out, coherent=False)
        else:
            ty, al = ("i8", 1) if pk == Packing.BYTE else (("i16", 2) if pk == Packing.U16 else ("i32", 4))
            bp = self._ptr_as(op.buf_name, ty, f"{q}_bt", out)
            for i, v, ls in ((0, va, f"%{p}_lane2_64"), (1, vb, f"%{p}_lane2_1_64")):
                out.append(_air_gep_load(ty, bp, ls, f"%{q}_p{i}", f"%{q}_r{i}", al) + f"\n  {v} = {'add i32' if ty == 'i32' else f'zext {ty}'} %{q}_r{i} {', 0' if ty == 'i32' else 'to i32'}")
        return (va, vb)

    def _lut_indices(self, sa: str, sb: str, gd: int, q: str, out: list[str]) -> tuple[str, str]:
        if gd <= 1:
            out.append(f"  %{q}_i0 = zext i32 {sa} to i64\n  %{q}_i1 = zext i32 {sb} to i64")
            return (f"%{q}_i0", f"%{q}_i1")
        gd_sh = gd.bit_length() - 1
        if gd == 2:
            out.append(f"  %{q}_gb = shl nuw i32 {sa}, 1\n  %{q}_i0 = zext i32 %{q}_gb to i64\n  %{q}_i1 = or i64 %{q}_i0, 1")
        else:
            out.append(f"  %{q}_gb = shl nuw i32 {sa}, {gd_sh}\n  %{q}_sg = and i32 {self.lane_var}, {(gd // 2) - 1}\n  %{q}_se = shl nuw i32 %{q}_sg, 1\n  %{q}_e0 = or i32 %{q}_gb, %{q}_se\n  %{q}_i0 = zext i32 %{q}_e0 to i64\n  %{q}_i1 = or i64 %{q}_i0, 1")
        return (f"%{q}_i0", f"%{q}_i1")

    def _lut_ptr_and_idx(self, lut_buf: str, ty: str, sa: str, sb: str, gd: int, q: str, tag: str, out: list[str]) -> tuple[str, str, str, str]:
        tg_ptr = self.tg_lut_bufs.get(lut_buf)
        as_s, ps = ("addrspace(3)", tg_ptr) if tg_ptr else ("addrspace(1)", self._ptr_as(lut_buf, ty, f"{q}_{tag}", out))
        i0, i1 = self._lut_indices(sa, sb, gd, q, out)
        return (as_s, ps, i0, i1)

    def dequant_atom(self, op: DequantAtomOp, src: tuple[str, str], p: str, q: str, out: list[str]) -> tuple[str, str]:
        if op.swar_storage_packing != "direct":
            raise NotImplementedError(f"TODO: AirSsaBackend does not implement SM 120 SWAR storage_packing={op.swar_storage_packing!r}")
        sa, sb, va, vb, ak, gd = src[0], src[1], f"%{q}_a", f"%{q}_b", op.atom_kind, max(1, int(op.group_dim))
        if self.codomain == ExecCodomain.I8:
            if ak == MicroAtom.ZERO: out.append(f"  {va} = add i8 0, 0\n  {vb} = add i8 0, 0")
            elif ak in (MicroAtom.LUT_I8, MicroAtom.LUT16) and op.lut_buf:
                is_i8 = (ak == MicroAtom.LUT_I8) or (self.defer_row_scale and self.buf_types.get(op.lut_buf) == "i8")
                as_s, ps, i0, i1 = self._lut_ptr_and_idx(op.lut_buf, "i8" if is_i8 else "float", sa, sb, gd, q, "l8" if is_i8 else "lf", out)
                for i, ix, v in ((0, i0, va), (1, i1, vb)):
                    if is_i8:
                        out.append(_air_gep_load("i8", ps, ix, f"%{q}_lp{i}", v, 1, as_s))
                    else:
                        out.append(_air_gep_load("float", ps, ix, f"%{q}_lp{i}", f"%{q}_lf{i}", 4, as_s) + f"\n  %{q}_li{i} = fptosi float %{q}_lf{i} to i32\n  %{q}_lo{i} = icmp slt i32 %{q}_li{i}, -128\n  %{q}_c0{i} = select i1 %{q}_lo{i}, i32 -128, i32 %{q}_li{i}\n  %{q}_hi{i} = icmp sgt i32 %{q}_c0{i}, 127\n  %{q}_c1{i} = select i1 %{q}_hi{i}, i32 127, i32 %{q}_c0{i}\n  {v} = trunc i32 %{q}_c1{i} to i8")
            elif ak in (MicroAtom.LATTICE_E8_I8, MicroAtom.LATTICE_D4_I8) and op.coset_buf:
                cp = self._ptr_as(op.coset_buf, "i8", f"{q}_cs", out)
                out.append(f"  %{q}_ci = lshr i32 {self.lane_var}, {2 if ak == MicroAtom.LATTICE_E8_I8 else 1}\n  %{q}_ci64 = zext i32 %{q}_ci to i64\n" + _air_gep_load("i8", cp, f"%{q}_ci64", f"%{q}_cp", f"%{q}_cb", 1) + f"\n  %{q}_m = and i8 %{q}_cb, 1\n  {va} = xor i8 {sa}, %{q}_m\n  {vb} = xor i8 {sb}, %{q}_m")
            elif ak in (MicroAtom.RANS_I8, MicroAtom.MEALY_RANS_I8) and op.rans_lut_buf and op.rans_state_buf and op.rans_words_buf and op.rans_count_buf:
                is_m = ak == MicroAtom.MEALY_RANS_I8
                rsp = self._ptr_as(op.rans_state_buf, "i32", f"{q}_rs", out)
                rwp = self._ptr_as(op.rans_words_buf, "i16", f"{q}_rw", out)
                rcp = self._ptr_as(op.rans_count_buf, "i16", f"{q}_rc", out)
                rlp = self._ptr_as(op.rans_lut_buf, "i32", f"{q}_rl", out)
                ctx1_ir = (
                    f"  %{q}_ng0 = icmp slt i8 {va}, 0\n  %{q}_cx1 = select i1 %{q}_ng0, i32 32, i32 0\n  %{q}_i1 = or i32 %{q}_sl1, %{q}_cx1\n"
                    if is_m else f"  %{q}_i1 = add i32 %{q}_sl1, 0\n"
                )
                out.append(
                    _air_gep_load("i32", rsp, f"%{p}_lane64", f"%{q}_sp", f"%{q}_st", 4) + "\n"
                    + _air_gep_load("i16", rwp, f"%{p}_lane64", f"%{q}_wp", f"%{q}_w16", 2) + "\n"
                    + _air_gep_load("i16", rcp, f"%{p}_lane64", f"%{q}_cp", f"%{q}_c16", 2) + "\n"
                    + f"  %{q}_sl0 = and i32 %{q}_st, 31\n  %{q}_i064 = zext i32 %{q}_sl0 to i64\n"
                    + _air_gep_load("i32", rlp, f"%{q}_i064", f"%{q}_lp0", f"%{q}_en0", 4) + "\n"
                    + f"  {va} = trunc i32 %{q}_en0 to i8\n"
                    + f"  %{q}_fs0a = lshr i32 %{q}_en0, 8\n  %{q}_fs0 = and i32 %{q}_fs0a, 255\n"
                    + f"  %{q}_cm0a = lshr i32 %{q}_en0, 16\n  %{q}_cm0 = and i32 %{q}_cm0a, 255\n"
                    + f"  %{q}_xq0 = lshr i32 %{q}_st, 5\n  %{q}_xm0 = shl i32 %{q}_xq0, %{q}_fs0\n"
                    + f"  %{q}_rm0 = sub i32 %{q}_sl0, %{q}_cm0\n  %{q}_st1 = add i32 %{q}_xm0, %{q}_rm0\n"
                    + f"  %{q}_needr = icmp ult i32 %{q}_st1, {_RANS_L}\n  %{q}_hasc = icmp ne i16 %{q}_c16, 0\n  %{q}_doref = and i1 %{q}_needr, %{q}_hasc\n"
                    + f"  %{q}_w32 = zext i16 %{q}_w16 to i32\n  %{q}_w8 = and i32 %{q}_w32, 255\n"
                    + f"  %{q}_st1s = shl i32 %{q}_st1, 8\n  %{q}_st1r = or i32 %{q}_st1s, %{q}_w8\n"
                    + f"  %{q}_st2 = select i1 %{q}_doref, i32 %{q}_st1r, i32 %{q}_st1\n"
                    + f"  %{q}_sl1 = and i32 %{q}_st2, 31\n"
                    + ctx1_ir
                    + f"  %{q}_i164 = zext i32 %{q}_i1 to i64\n"
                    + _air_gep_load("i32", rlp, f"%{q}_i164", f"%{q}_lp1", f"%{q}_en1", 4) + f"\n  {vb} = trunc i32 %{q}_en1 to i8"
                )
            elif ak in (MicroAtom.INT8, MicroAtom.MIXED_RADIX_I8): out.append(f"  {va} = trunc i32 {sa} to i8\n  {vb} = trunc i32 {sb} to i8")
            elif ak == MicroAtom.INT4:
                for i, s, v in ((0, sa, va), (1, sb, vb)): out.append(f"  %{q}_s{i} = shl i32 {s}, 28\n  %{q}_x{i} = ashr i32 %{q}_s{i}, 28\n  {v} = trunc i32 %{q}_x{i} to i8")
            elif ak == MicroAtom.INT6: out.append(f"  %{q}_c0 = add i32 {sa}, {op.bias}\n  {va} = trunc i32 %{q}_c0 to i8\n  %{q}_c1 = add i32 {sb}, {op.bias}\n  {vb} = trunc i32 %{q}_c1 to i8")
            elif ak == MicroAtom.NVFP4:
                for i, s, v in ((0, sa, va), (1, sb, vb)):
                    out.append(f"  %{q}_mg{i} = and i32 {s}, 7\n  %{q}_ng{i} = and i32 {s}, 8\n  %{q}_in{i} = icmp ne i32 %{q}_ng{i}, 0\n  %{q}_sh{i} = shl i32 %{q}_mg{i}, 2\n  %{q}_en{i} = lshr i32 {_FP4_PACKED_2X_U32}, %{q}_sh{i}\n  %{q}_h{i} = and i32 %{q}_en{i}, 15\n  %{q}_nh{i} = sub nsw i32 0, %{q}_h{i}\n  %{q}_sv{i} = select i1 %{q}_in{i}, i32 %{q}_nh{i}, i32 %{q}_h{i}\n  {v} = trunc i32 %{q}_sv{i} to i8")
            else: raise NotImplementedError(f"DequantAtomOp(atom_kind={ak!r}) cannot be lowered in CodecAirVisitor(codomain='i8')")
            return (va, vb)
        if ak == MicroAtom.ZERO: out.append(f"  {va} = fadd fast float 0.000000e+00, 0.000000e+00\n  {vb} = fadd fast float 0.000000e+00, 0.000000e+00")
        elif ak == MicroAtom.NVFP4: out.append(_air_e2m1(sa, va, f"{q}_a") + "\n" + _air_e2m1(sb, vb, f"{q}_b"))
        elif ak == MicroAtom.MXFP8: out.append(_air_e4m3(sa, va, f"{q}_a") + "\n" + _air_e4m3(sb, vb, f"{q}_b"))
        elif ak == MicroAtom.MIXED_RADIX_I8 and op.mr_unsigned_dense and op.mr_radices:
            rads = tuple(max(2, int(r)) for r in op.mr_radices)
            mr_cp = len(rads)
            # Branchless exact unsigned mixed-radix lane extraction: d_v = (u // stride_v) % rad_v - 0.5*(rad_v - 1)
            def _udiv_const(src_v: str, d_val: int, dst_v: str, ttag: str) -> None:
                if d_val <= 1:
                    out.append(f"  {dst_v} = add i32 {src_v}, 0")
                elif (d_val & (d_val - 1)) == 0:
                    out.append(f"  {dst_v} = lshr i32 {src_v}, {d_val.bit_length() - 1}")
                else:
                    out.append(f"  {dst_v} = udiv i32 {src_v}, {d_val}")
            if self.row_var is None:
                rv0 = rads[0]
                half_h0 = _air_f32_hex(0.5 * float(rv0 - 1))
                for i, s, v in ((0, sa, va), (1, sb, vb)):
                    if (rv0 & (rv0 - 1)) == 0:
                        out.append(f"  %{q}_dg{i}_0 = and i32 {s}, {rv0 - 1}")
                    else:
                        _udiv_const(s, rv0, f"%{q}_dq{i}_0", f"{q}_dq{i}_0")
                        out.append(f"  %{q}_dm{i}_0 = mul nuw i32 %{q}_dq{i}_0, {rv0}\n  %{q}_dg{i}_0 = sub nuw i32 {s}, %{q}_dm{i}_0")
                    out.append(f"  %{q}_df{i}_0 = uitofp i32 %{q}_dg{i}_0 to float\n  {v} = fsub fast float %{q}_df{i}_0, {half_h0}")
                return (va, vb)
            if (mr_cp & (mr_cp - 1)) == 0:
                out.append(f"  %{q}_mrl = and i32 {self.row_var}, {mr_cp - 1}")
            else:
                _udiv_const(self.row_var, mr_cp, f"%{q}_mrq", f"{q}_mrq")
                out.append(f"  %{q}_mrm = mul nuw i32 %{q}_mrq, {mr_cp}\n  %{q}_mrl = sub nuw i32 {self.row_var}, %{q}_mrm")
            strides: list[int] = []
            st_cur = 1
            for rv_i in rads:
                strides.append(st_cur)
                st_cur *= rv_i
            for i, s, v in ((0, sa, va), (1, sb, vb)):
                acc_v = "0.000000e+00"
                for lane, (rv_i, sv_i) in enumerate(zip(rads, strides)):
                    _udiv_const(s, sv_i, f"%{q}_sh{i}_{lane}", f"{q}_sh{i}_{lane}")
                    if lane == mr_cp - 1:
                        dig_v = f"%{q}_sh{i}_{lane}"
                    elif (rv_i & (rv_i - 1)) == 0:
                        out.append(f"  %{q}_dg{i}_{lane} = and i32 %{q}_sh{i}_{lane}, {rv_i - 1}")
                        dig_v = f"%{q}_dg{i}_{lane}"
                    else:
                        _udiv_const(f"%{q}_sh{i}_{lane}", rv_i, f"%{q}_dq{i}_{lane}", f"{q}_dq{i}_{lane}")
                        out.append(f"  %{q}_dm{i}_{lane} = mul nuw i32 %{q}_dq{i}_{lane}, {rv_i}\n  %{q}_dg{i}_{lane} = sub nuw i32 %{q}_sh{i}_{lane}, %{q}_dm{i}_{lane}")
                        dig_v = f"%{q}_dg{i}_{lane}"
                    half_h = _air_f32_hex(0.5 * float(rv_i - 1))
                    out.append(f"  %{q}_df{i}_{lane} = uitofp i32 {dig_v} to float\n  %{q}_dc{i}_{lane} = fsub fast float %{q}_df{i}_{lane}, {half_h}")
                    if lane == 0:
                        acc_v = f"%{q}_dc{i}_{lane}"
                    else:
                        dst_l = v if lane == mr_cp - 1 else f"%{q}_sel{i}_{lane}"
                        out.append(f"  %{q}_eq{i}_{lane} = icmp eq i32 %{q}_mrl, {lane}\n  {dst_l} = select i1 %{q}_eq{i}_{lane}, float %{q}_dc{i}_{lane}, float {acc_v}")
                        acc_v = dst_l
                if mr_cp == 1:
                    out.append(f"  {v} = fadd fast float {acc_v}, 0.000000e+00")
        elif ak == MicroAtom.MIXED_RADIX_I8 and int(op.mr_col_pack) > 1 and int(op.mr_base_w) > 1 and self.row_var is not None:
            mr_cp, mr_bw = int(op.mr_col_pack), int(op.mr_base_w)
            h_bw, h_inv = _air_f32_hex(float(mr_bw)), _air_f32_hex(1.0 / float(mr_bw))
            out.append(f"  %{q}_mrl = urem i32 {self.row_var}, {mr_cp}")
            for i, s, v in ((0, sa, va), (1, sb, vb)):
                out.append(
                    f"  %{q}_s{i} = shl i32 {s}, 24\n  %{q}_x{i} = ashr i32 %{q}_s{i}, 24\n"
                    f"  %{q}_r{i}_0 = sitofp i32 %{q}_x{i} to float"
                )
                acc_v = "0.000000e+00"
                for lane in range(mr_cp):
                    rem_v = f"%{q}_r{i}_{lane}"
                    if lane < mr_cp - 1:
                        out.append(
                            f"  %{q}_sc{i}_{lane} = fmul fast float {rem_v}, {h_inv}\n"
                            f"  %{q}_r{i}_{lane + 1} = call fast float @air.fast_rint.f32(float %{q}_sc{i}_{lane}) #11\n"
                            f"  %{q}_p{i}_{lane} = fmul fast float %{q}_r{i}_{lane + 1}, {h_bw}\n"
                            f"  %{q}_d{i}_{lane} = fsub fast float {rem_v}, %{q}_p{i}_{lane}"
                        )
                        dv_l = f"%{q}_d{i}_{lane}"
                    else:
                        dv_l = rem_v
                    if lane == 0:
                        acc_v = dv_l
                    else:
                        dst_l = v if lane == mr_cp - 1 else f"%{q}_sel{i}_{lane}"
                        out.append(
                            f"  %{q}_eq{i}_{lane} = icmp eq i32 %{q}_mrl, {lane}\n"
                            f"  {dst_l} = select i1 %{q}_eq{i}_{lane}, float {dv_l}, float {acc_v}"
                        )
                        acc_v = dst_l
        elif ak in (MicroAtom.INT8, MicroAtom.MIXED_RADIX_I8, MicroAtom.INT4):
            sh = 28 if ak == MicroAtom.INT4 else 24
            for i, s, v in ((0, sa, va), (1, sb, vb)): out.append(f"  %{q}_s{i} = shl i32 {s}, {sh}\n  %{q}_x{i} = ashr i32 %{q}_s{i}, {sh}\n  {v} = sitofp i32 %{q}_x{i} to float")
        elif ak == MicroAtom.INT6: out.append(f"  %{q}_c0 = add i32 {sa}, {op.bias}\n  {va} = sitofp i32 %{q}_c0 to float\n  %{q}_c1 = add i32 {sb}, {op.bias}\n  {vb} = sitofp i32 %{q}_c1 to float")
        elif ak == MicroAtom.BF16: out.append(f"  %{q}_s0 = shl i32 {sa}, 16\n  {va} = bitcast i32 %{q}_s0 to float\n  %{q}_s1 = shl i32 {sb}, 16\n  {vb} = bitcast i32 %{q}_s1 to float")
        elif ak == MicroAtom.FP32: out.append(f"  {va} = bitcast i32 {sa} to float\n  {vb} = bitcast i32 {sb} to float")
        elif ak in (MicroAtom.LUT16, MicroAtom.LUT_I8) and op.lut_buf:
            as_s, ps, i0, i1 = self._lut_ptr_and_idx(op.lut_buf, "i8" if ak == MicroAtom.LUT_I8 else "float", sa, sb, gd, q, "lb", out)
            for i, ix, v in ((0, i0, va), (1, i1, vb)):
                if ak == MicroAtom.LUT_I8: out.append(_air_gep_load("i8", ps, ix, f"%{q}_lp{i}", f"%{q}_lv{i}", 1, as_s) + f"\n  {v} = sitofp i8 %{q}_lv{i} to float")
                else: out.append(_air_gep_load("float", ps, ix, f"%{q}_lp{i}", v, 4, as_s))
        elif ak in (MicroAtom.LUT16, MicroAtom.LUT_I8) and not op.lut_buf:
            if op.lut_entries in (2, 8, 64):
                for i, src, dst in ((0, sa, va), (1, sb, vb)):
                    out.append(f"  %{q}_ix{i} = uitofp i32 {src} to float\n  %{q}_norm{i} = fmul fast float %{q}_ix{i}, {_air_f32_hex(2 / (op.lut_entries - 1))}\n  {dst} = fsub fast float %{q}_norm{i}, 1.000000e+00")
            elif int(op.lut_entries) == 4:
                h0, h1 = _air_f32_hex(_SYM_UNIFORM_4_MAG[0]), _air_f32_hex(_SYM_UNIFORM_4_MAG[1])
                for i, s, v in ((0, sa, va), (1, sb, vb)):
                    out.append(
                        f"  %{q}_g4n{i} = icmp ult i32 {s}, 2\n  %{q}_g4m0{i} = sub i32 1, {s}\n  %{q}_g4m1{i} = sub i32 {s}, 2\n"
                        f"  %{q}_g4m{i} = select i1 %{q}_g4n{i}, i32 %{q}_g4m0{i}, i32 %{q}_g4m1{i}\n  %{q}_g4hi{i} = icmp ne i32 %{q}_g4m{i}, 0\n"
                        f"  %{q}_g4v{i} = select i1 %{q}_g4hi{i}, float {h1}, float {h0}\n  %{q}_g4nv{i} = fneg float %{q}_g4v{i}\n"
                        f"  {v} = select i1 %{q}_g4n{i}, float %{q}_g4nv{i}, float %{q}_g4v{i}"
                    )
            else:
                da = _air_sym_lut16_decode(sa, _SYM_UNIFORM_16_MAG, f"{q}_da", out, sign_mag=False)
                db = _air_sym_lut16_decode(sb, _SYM_UNIFORM_16_MAG, f"{q}_db", out, sign_mag=False)
                return (da, db)
        elif ak in (MicroAtom.RANS_I8, MicroAtom.MEALY_RANS_I8) and op.rans_lut_buf and op.rans_state_buf and op.rans_words_buf and op.rans_count_buf:
            is_m = ak == MicroAtom.MEALY_RANS_I8
            rsp = self._ptr_as(op.rans_state_buf, "i32", f"{q}_rs", out)
            rwp = self._ptr_as(op.rans_words_buf, "i16", f"{q}_rw", out)
            rcp = self._ptr_as(op.rans_count_buf, "i16", f"{q}_rc", out)
            rlp = self._ptr_as(op.rans_lut_buf, "i32", f"{q}_rl", out)
            ctx1_ir = (
                f"  %{q}_ng0 = icmp slt i8 %{q}_b0, 0\n  %{q}_cx1 = select i1 %{q}_ng0, i32 32, i32 0\n  %{q}_i1 = or i32 %{q}_sl1, %{q}_cx1\n"
                if is_m else f"  %{q}_i1 = add i32 %{q}_sl1, 0\n"
            )
            out.append(
                _air_gep_load("i32", rsp, f"%{p}_lane64", f"%{q}_sp", f"%{q}_st", 4, coherent=self.coherent) + "\n"
                + _air_gep_load("i16", rwp, f"%{p}_lane64", f"%{q}_wp", f"%{q}_w16", 2, coherent=self.coherent) + "\n"
                + _air_gep_load("i16", rcp, f"%{p}_lane64", f"%{q}_cp", f"%{q}_c16", 2, coherent=self.coherent) + "\n"
                + f"  %{q}_sl0 = and i32 %{q}_st, 31\n  %{q}_i064 = zext i32 %{q}_sl0 to i64\n"
                + _air_gep_load("i32", rlp, f"%{q}_i064", f"%{q}_lp0", f"%{q}_en0", 4, coherent=self.coherent) + "\n"
                + f"  %{q}_b0 = trunc i32 %{q}_en0 to i8\n"
                + f"  %{q}_fs0a = lshr i32 %{q}_en0, 8\n  %{q}_fs0 = and i32 %{q}_fs0a, 255\n"
                + f"  %{q}_cm0a = lshr i32 %{q}_en0, 16\n  %{q}_cm0 = and i32 %{q}_cm0a, 255\n"
                + f"  %{q}_xq0 = lshr i32 %{q}_st, 5\n  %{q}_xm0 = shl i32 %{q}_xq0, %{q}_fs0\n"
                + f"  %{q}_rm0 = sub i32 %{q}_sl0, %{q}_cm0\n  %{q}_st1 = add i32 %{q}_xm0, %{q}_rm0\n"
                + f"  %{q}_needr = icmp ult i32 %{q}_st1, {_RANS_L}\n  %{q}_hasc = icmp ne i16 %{q}_c16, 0\n  %{q}_doref = and i1 %{q}_needr, %{q}_hasc\n"
                + f"  %{q}_w32 = zext i16 %{q}_w16 to i32\n  %{q}_w8 = and i32 %{q}_w32, 255\n"
                + f"  %{q}_st1s = shl i32 %{q}_st1, 8\n  %{q}_st1r = or i32 %{q}_st1s, %{q}_w8\n"
                + f"  %{q}_st2 = select i1 %{q}_doref, i32 %{q}_st1r, i32 %{q}_st1\n"
                + f"  %{q}_sl1 = and i32 %{q}_st2, 31\n"
                + ctx1_ir
                + f"  %{q}_i164 = zext i32 %{q}_i1 to i64\n"
                + _air_gep_load("i32", rlp, f"%{q}_i164", f"%{q}_lp1", f"%{q}_en1", 4, coherent=self.coherent) + "\n"
                + f"  %{q}_b1 = trunc i32 %{q}_en1 to i8\n  {va} = sitofp i8 %{q}_b0 to float\n  {vb} = sitofp i8 %{q}_b1 to float"
            )
        elif ak in (MicroAtom.LATTICE_E8_I8, MicroAtom.LATTICE_D4_I8) and op.coset_buf:
            cp = self._ptr_as(op.coset_buf, "i8", f"{q}_cs", out)
            out.append(
                f"  %{q}_ci = lshr i32 {self.lane_var}, {2 if ak == MicroAtom.LATTICE_E8_I8 else 1}\n  %{q}_ci64 = zext i32 %{q}_ci to i64\n"
                + _air_gep_load("i8", cp, f"%{q}_ci64", f"%{q}_cp", f"%{q}_cb", 1, coherent=self.coherent)
                + f"\n  %{q}_m = and i8 %{q}_cb, 1\n  %{q}_m1 = icmp ne i8 %{q}_m, 0\n"
                f"  %{q}_off = select i1 %{q}_m1, float {_air_f32_hex(0.0625)}, float 0.000000e+00\n"
                f"  {va} = fadd fast float {sa}, %{q}_off\n  {vb} = fadd fast float {sb}, %{q}_off"
            )
        elif ak in (MicroAtom.INT4_ASYM, MicroAtom.LOG_RANGE):
            out.append(f"  {va} = uitofp i32 {sa} to float\n  {vb} = uitofp i32 {sb} to float")
        else: out.append(f"  {va} = sitofp i32 {sa} to float\n  {vb} = sitofp i32 {sb} to float")
        return (va, vb)

    def apply_scale(self, op: ScaleApplyOp, src: tuple[str, str], q: str, out: list[str]) -> tuple[str, str]:
        if self.codomain == ExecCodomain.I8:
            has_blk, has_glob = bool(op.scale_buf and op.scale_fmt != ScaleEncoding.NONE), bool(op.row_scale_buf and op.global_scale_mode != GlobalScaleMode.NONE)
            if not has_blk and not has_glob: return src
            if self.defer_row_scale and not has_blk and op.global_scale_mode in (GlobalScaleMode.ROW_F32, GlobalScaleMode.GLOBAL_F32):
                out.append(f"  ; deferred epilogue {op.global_scale_mode} scale %{op.row_scale_buf}"); return src
            if self.defer_blk_scale and op.scale_fmt in (ScaleEncoding.F32, ScaleEncoding.FP16, ScaleEncoding.NONE):
                out.append(f"  ; deferred row-folded scale ({op.scale_fmt})"); return src
            if op.scale_fmt in (ScaleEncoding.E4M3, ScaleEncoding.FP16) and op.scale_buf and self.inv_row_scale_var is not None:
                if op.scale_fmt == ScaleEncoding.E4M3 and op.block_size in (16, 32) and 0 < int(op.stratum_width) < 64:
                    sh_s = 4 if op.block_size == 16 else 5
                    n_sub = max(1, (int(op.stratum_width) + op.block_size - 1) // op.block_size)
                    lo_s = int(op.lane_offset)
                    sb_ptr = self._ptr_as(op.scale_buf, "i8", f"{q}_sb", out)
                    out.append(f"  %{q}_el0 = shl nuw i32 {self.lane_var}, 1\n  %{q}_el1 = or i32 %{q}_el0, 1")
                    for i, s, el_v, dst in ((0, src[0], f"%{q}_el0", f"%{q}_a"), (1, src[1], f"%{q}_el1", f"%{q}_b")):
                        out.append(
                            f"  %{q}_ge{i} = icmp uge i32 {el_v}, {lo_s}\n  %{q}_dl{i} = sub i32 {el_v}, {lo_s}\n"
                            f"  %{q}_cl{i} = select i1 %{q}_ge{i}, i32 %{q}_dl{i}, i32 0\n"
                            f"  %{q}_si0_{i} = lshr i32 %{q}_cl{i}, {sh_s}\n  %{q}_sok{i} = icmp ult i32 %{q}_si0_{i}, {n_sub}\n"
                            f"  %{q}_si{i} = select i1 %{q}_sok{i}, i32 %{q}_si0_{i}, i32 {n_sub - 1}\n  %{q}_si64_{i} = zext i32 %{q}_si{i} to i64\n"
                            + _air_gep_load("i8", sb_ptr, f"%{q}_si64_{i}", f"%{q}_sp{i}", f"%{q}_sbv{i}", 1)
                            + f"\n  %{q}_su{i} = zext i8 %{q}_sbv{i} to i32\n"
                            + _air_scale_u8_decode(ScaleEncoding.E4M3, f"%{q}_su{i}", f"%{q}_sf{i}", f"{q}_sc{i}")
                            + f"\n  %{q}_rb{i} = fmul fast float %{q}_sf{i}, {self.inv_row_scale_var}\n"
                            f"  %{q}_rbr{i} = call fast float @air.fast_rint.f32(float %{q}_rb{i}) #11\n"
                            f"  %{q}_qb{i} = fptosi float %{q}_rbr{i} to i32\n"
                            f"  %{q}_sx{i} = sext i8 {s} to i32\n  %{q}_pr{i} = mul nsw i32 %{q}_sx{i}, %{q}_qb{i}\n"
                            f"  %{q}_pa{i} = add nsw i32 %{q}_pr{i}, 128\n  %{q}_sh{i} = ashr i32 %{q}_pa{i}, 8\n  {dst} = trunc i32 %{q}_sh{i} to i8"
                        )
                    return (f"%{q}_a", f"%{q}_b")
                if op.scale_fmt == ScaleEncoding.E4M3:
                    idx = "0"
                    if op.block_size in (16, 32):
                        out.append(f"  %{q}_si = lshr i32 {self.lane_var}, {3 if op.block_size == 16 else 4}\n  %{q}_si64 = zext i32 %{q}_si to i64"); idx = f"%{q}_si64"
                    out.append(
                        _air_gep_load("i8", self._ptr_as(op.scale_buf, "i8", f"{q}_sb", out), idx, f"%{q}_sp", f"%{q}_sbv", 1)
                        + f"\n  %{q}_su = zext i8 %{q}_sbv to i32\n"
                        + _air_scale_u8_decode(ScaleEncoding.E4M3, f"%{q}_su", f"%{q}_sf", f"{q}_sc")
                    )
                else:
                    out.append(
                        _air_gep_load("half", self._ptr_as(op.scale_buf, "half", f"{q}_sh", out), "0", f"%{q}_sp", f"%{q}_shv", 2)
                        + f"\n  %{q}_sf = fpext half %{q}_shv to float"
                    )
                out.append(
                    f"  %{q}_rb = fmul fast float %{q}_sf, {self.inv_row_scale_var}\n"
                    f"  %{q}_rbr = call fast float @air.fast_rint.f32(float %{q}_rb) #11\n"
                    f"  %{q}_qb = fptosi float %{q}_rbr to i32"
                )
                for i, s, dst in ((0, src[0], f"%{q}_a"), (1, src[1], f"%{q}_b")):
                    out.append(
                        f"  %{q}_sx{i} = sext i8 {s} to i32\n  %{q}_pr{i} = mul nsw i32 %{q}_sx{i}, %{q}_qb\n"
                        f"  %{q}_pa{i} = add nsw i32 %{q}_pr{i}, 128\n  %{q}_sh{i} = ashr i32 %{q}_pa{i}, 8\n  {dst} = trunc i32 %{q}_sh{i} to i8"
                    )
                return (f"%{q}_a", f"%{q}_b")
            raise NotImplementedError(f"ScaleApplyOp(scale_fmt={op.scale_fmt!r}, global_scale_mode={op.global_scale_mode!r}) cannot be lowered in CodecAirVisitor(codomain='i8')")
        sc_a, sc_b, zp, lv = "1.000000e+00", "1.000000e+00", None, self.lane_var
        if op.scale_buf and op.scale_fmt != ScaleEncoding.NONE:
            if op.scale_fmt == ScaleEncoding.FP16_ZP:
                if self.coherent:
                    sp32 = self._ptr_as(op.scale_buf, "i32", f"{q}_zpp", out)
                    out.append(
                        f"  %{q}_l0 = icmp eq i32 {lv}, 0\n  br i1 %{q}_l0, label %{q}_zpl, label %{q}_zpz\n{q}_zpl:\n"
                        + _air_gep_load("i32", sp32, "0", f"%{q}_gp", f"%{q}_w32", 4, coherent=True)
                        + f"\n  %{q}_lo16 = trunc i32 %{q}_w32 to i16\n  %{q}_hi32 = lshr i32 %{q}_w32, 16\n  %{q}_hi16 = trunc i32 %{q}_hi32 to i16\n"
                        f"  %{q}_sch = bitcast i16 %{q}_lo16 to half\n  %{q}_zph = bitcast i16 %{q}_hi16 to half\n"
                        f"  %{q}_sc0 = fpext half %{q}_sch to float\n  %{q}_zp0 = fpext half %{q}_zph to float\n  br label %{q}_zpm\n{q}_zpz:\n  br label %{q}_zpm\n{q}_zpm:\n"
                        f"  %{q}_scp = phi float [ %{q}_sc0, %{q}_zpl ], [ 0.000000e+00, %{q}_zpz ]\n  %{q}_zppv = phi float [ %{q}_zp0, %{q}_zpl ], [ 0.000000e+00, %{q}_zpz ]\n"
                        f"  %{q}_sf = call fast float @air.simd_sum.f32(float %{q}_scp) #15\n  %{q}_zpf = call fast float @air.simd_sum.f32(float %{q}_zppv) #15"
                    )
                else:
                    hp = self._ptr_as(op.scale_buf, "half", f"{q}_zph", out)
                    out.append(
                        _air_gep_load("half", hp, "0", f"%{q}_sp0", f"%{q}_sh0", 2) + f"\n  %{q}_sf = fpext half %{q}_sh0 to float\n"
                        + _air_gep_load("half", hp, "1", f"%{q}_sp1", f"%{q}_sh1", 2) + f"\n  %{q}_zpf = fpext half %{q}_sh1 to float"
                    )
                sc_a = sc_b = f"%{q}_sf"
                zp = f"%{q}_zpf"
            elif op.block_size in (16, 32) and 0 < int(op.stratum_width) < 64:
                # Per-element sub-block scale lookup handles odd lane_offset where lane*2 and lane*2+1 straddle a sub-block boundary.
                sh_s = 4 if op.block_size == 16 else 5
                n_sub = max(1, (int(op.stratum_width) + op.block_size - 1) // op.block_size)
                lo_s = int(op.lane_offset)
                out.append(f"  %{q}_el0 = shl nuw i32 {lv}, 1\n  %{q}_el1 = or i32 %{q}_el0, 1")
                sc_pair: list[str] = []
                for ei_s, el_v in ((0, f"%{q}_el0"), (1, f"%{q}_el1")):
                    out.append(
                        f"  %{q}_ge{ei_s} = icmp uge i32 {el_v}, {lo_s}\n  %{q}_dl{ei_s} = sub i32 {el_v}, {lo_s}\n"
                        f"  %{q}_cl{ei_s} = select i1 %{q}_ge{ei_s}, i32 %{q}_dl{ei_s}, i32 0\n"
                        f"  %{q}_si0_{ei_s} = lshr i32 %{q}_cl{ei_s}, {sh_s}\n  %{q}_sok{ei_s} = icmp ult i32 %{q}_si0_{ei_s}, {n_sub}\n"
                        f"  %{q}_si{ei_s} = select i1 %{q}_sok{ei_s}, i32 %{q}_si0_{ei_s}, i32 {n_sub - 1}\n  %{q}_si64_{ei_s} = zext i32 %{q}_si{ei_s} to i64"
                    )
                    if op.scale_fmt == ScaleEncoding.FP16:
                        out.append(_air_gep_load("half", self._ptr_as(op.scale_buf, "half", f"{q}_sh{ei_s}", out), f"%{q}_si64_{ei_s}", f"%{q}_sp{ei_s}", f"%{q}_shv{ei_s}", 2) + f"\n  %{q}_sf{ei_s} = fpext half %{q}_shv{ei_s} to float")
                    elif op.scale_fmt in (ScaleEncoding.E4M3, ScaleEncoding.E8M0):
                        su_v = self._load_u8(op.scale_buf, f"%{q}_si{ei_s}", f"{q}_sb{ei_s}", out)
                        out.append(_air_scale_u8_decode(op.scale_fmt, su_v, f"%{q}_sf{ei_s}", f"{q}_sc{ei_s}"))
                    else:
                        out.append(_air_gep_load("float", self._ptr_as(op.scale_buf, "float", f"{q}_sfp{ei_s}", out), f"%{q}_si64_{ei_s}", f"%{q}_sp{ei_s}", f"%{q}_sf{ei_s}", 4))
                    sc_pair.append(f"%{q}_sf{ei_s}")
                sc_a, sc_b = sc_pair[0], sc_pair[1]
            elif self.coherent:
                if op.scale_fmt in (ScaleEncoding.E4M3, ScaleEncoding.E8M0):
                    ty, al, sh = ("i32", 4, 3) if op.scale_fmt == ScaleEncoding.E4M3 else ("i16", 2, 4)
                    sp_c = self._ptr_as(op.scale_buf, ty, f"{q}_scc", out)
                    ext = f"\n  %{q}_sw = zext i16 %{q}_swr to i32" if ty == "i16" else f"\n  %{q}_sw = add i32 %{q}_swr, 0"
                    out.append(_air_gep_load(ty, sp_c, "0", f"%{q}_sp", f"%{q}_swr", al, coherent=True) + f"{ext}\n  %{q}_si = lshr i32 {lv}, {sh}\n  %{q}_ss = shl nuw i32 %{q}_si, 3\n  %{q}_sr = lshr i32 %{q}_sw, %{q}_ss\n  %{q}_su = and i32 %{q}_sr, 255\n" + _air_scale_u8_decode(op.scale_fmt, f"%{q}_su", f"%{q}_sf", f"{q}_sc"))
                    sc_a = sc_b = f"%{q}_sf"
                else:
                    sc_a = sc_b = self._lane0_coh_f32(op.scale_buf, op.scale_fmt == ScaleEncoding.FP16, f"{q}_sc", out)
            else:
                idx = "0"
                if op.block_size in (16, 32):
                    out.append(f"  %{q}_si = lshr i32 {lv}, {3 if op.block_size == 16 else 4}\n  %{q}_si64 = zext i32 %{q}_si to i64"); idx = f"%{q}_si64"
                if op.scale_fmt == ScaleEncoding.FP16:
                    out.append(_air_gep_load("half", self._ptr_as(op.scale_buf, "half", f"{q}_sh", out), idx, f"%{q}_sp", f"%{q}_shv", 2) + f"\n  %{q}_sf = fpext half %{q}_shv to float")
                elif op.scale_fmt in (ScaleEncoding.E4M3, ScaleEncoding.E8M0):
                    su_v = self._load_u8(op.scale_buf, f"%{q}_si" if op.block_size in (16, 32) else "0", f"{q}_sb", out)
                    out.append(_air_scale_u8_decode(op.scale_fmt, su_v, f"%{q}_sf", f"{q}_sc"))
                else:
                    out.append(_air_gep_load("float", self._ptr_as(op.scale_buf, "float", f"{q}_sfp", out), idx, f"%{q}_sp", f"%{q}_sf", 4))
                sc_a = sc_b = f"%{q}_sf"
        if op.row_scale_buf and op.global_scale_mode != GlobalScaleMode.NONE:
            if self.coherent:
                gs = self._lane0_coh_f32(op.row_scale_buf, False, f"{q}_gs", out)
            else:
                out.append(f"  %{q}_gs = load float, float addrspace(1)* {self._ptr_as(op.row_scale_buf, 'float', f'{q}_gf', out)}, align 4")
                gs = f"%{q}_gs"
            if sc_a == sc_b:
                if sc_a != "1.000000e+00":
                    out.append(f"  %{q}_tot = fmul fast float {sc_a}, {gs}")
                    sc_a = sc_b = f"%{q}_tot"
                else:
                    sc_a = sc_b = gs
            else:
                out.append(f"  %{q}_tota = fmul fast float {sc_a}, {gs}\n  %{q}_totb = fmul fast float {sc_b}, {gs}")
                sc_a, sc_b = f"%{q}_tota", f"%{q}_totb"
        if sc_a == "1.000000e+00" and sc_b == "1.000000e+00" and zp is None: return src
        if zp is not None:
            out.append(f"  %{q}_ma = fmul fast float {src[0]}, {sc_a}\n  %{q}_mb = fmul fast float {src[1]}, {sc_b}\n  %{q}_a = fadd fast float %{q}_ma, {zp}\n  %{q}_b = fadd fast float %{q}_mb, {zp}")
        else:
            out.append(f"  %{q}_a = fmul fast float {src[0]}, {sc_a}\n  %{q}_b = fmul fast float {src[1]}, {sc_b}")
        return (f"%{q}_a", f"%{q}_b")

    def apply_diag(self, op: DiagonalGaugeOp, src: tuple[str, str], p: str, q: str, out: list[str]) -> tuple[str, str]:
        if op.folded_into_norm: return src
        op_s, dp = ("fdiv fast" if op.inverse else "fmul fast"), self._ptr_as(op.diag_buf, "float", f"{q}_dg", out)
        if self.codomain == ExecCodomain.I8:
            for i, s, v, ls in ((0, src[0], f"%{q}_a", f"%{p}_lane2_64"), (1, src[1], f"%{q}_b", f"%{p}_lane2_1_64")):
                out.append(
                    f"  %{q}_sf{i} = sitofp i8 {s} to float\n"
                    + _air_gep_load("float", dp, ls, f"%{q}_dp{i}", f"%{q}_dv{i}", 4)
                    + f"\n  %{q}_df{i} = {op_s} float %{q}_sf{i}, %{q}_dv{i}\n"
                    + f"  %{q}_r{i} = call fast float @air.fast_rint.f32(float %{q}_df{i}) #11\n"
                    + f"  %{q}_lo{i} = fcmp ogt float %{q}_r{i}, -1.270000e+02\n  %{q}_c0{i} = select i1 %{q}_lo{i}, float %{q}_r{i}, float -1.270000e+02\n"
                    + f"  %{q}_hi{i} = fcmp olt float %{q}_c0{i}, 1.270000e+02\n  %{q}_c1{i} = select i1 %{q}_hi{i}, float %{q}_c0{i}, float 1.270000e+02\n"
                    + f"  {v} = fptosi float %{q}_c1{i} to i8"
                )
            return (f"%{q}_a", f"%{q}_b")
        for i, s, v, ls in ((0, src[0], f"%{q}_a", f"%{p}_lane2_64"), (1, src[1], f"%{q}_b", f"%{p}_lane2_1_64")):
            out.append(_air_gep_load("float", dp, ls, f"%{q}_dp{i}", f"%{q}_dv{i}", 4) + f"\n  {v} = {op_s} float {s}, %{q}_dv{i}")
        return (f"%{q}_a", f"%{q}_b")

    def apply_ortho(self, op: OrthoTransformOp, src: tuple[str, str], p: str, q: str, out: list[str]) -> tuple[str, str]:
        if self.codomain == ExecCodomain.I8: raise NotImplementedError(f"OrthoTransformOp(kind={op.kind!r}) cannot be lowered in CodecAirVisitor(codomain='i8')")
        if op.kind not in ("fwht64", "ifwht64", "rad_fwht64", "rad_ifwht64"): raise NotImplementedError(f"Unsupported OrthoTransformOp(kind={op.kind!r}) in CodecAirVisitor")
        a, b = src
        w_s, lo_s = int(op.stratum_width), int(op.lane_offset)
        if 0 < w_s < 64:
            if (w_s & (w_s - 1)) != 0 or w_s < 2:
                raise ValueError(f"OrthoTransformOp compact stratum width must be a power of two in [2, 32], got {w_s}")
            hi_s, lv, m = lo_s + w_s, self.lane_var, op.rad_sign_mask & _MASK64
            out.append(
                f"  %{q}_cok = icmp ult i32 {lv}, {w_s}\n  %{q}_g0 = add nuw i32 {lv}, {lo_s}\n"
                f"  %{q}_gc = select i1 %{q}_cok, i32 %{q}_g0, i32 0\n  %{q}_sl = lshr i32 %{q}_gc, 1\n  %{q}_s16 = trunc i32 %{q}_sl to i16\n"
                f"  %{q}_va = call float @air.simd_shuffle.f32(float {a}, i16 %{q}_s16) #15\n"
                f"  %{q}_vb = call float @air.simd_shuffle.f32(float {b}, i16 %{q}_s16) #15\n"
                f"  %{q}_od = and i32 %{q}_gc, 1\n  %{q}_is1 = icmp ne i32 %{q}_od, 0\n"
                f"  %{q}_vv = select i1 %{q}_is1, float %{q}_vb, float %{q}_va\n"
                f"  %{q}_v0 = select i1 %{q}_cok, float %{q}_vv, float 0.000000e+00"
            )
            cv = f"%{q}_v0"
            if op.apply_pre_sign and m:
                out.append(
                    f"  %{q}_prb = lshr i64 {m}, %{p}_lane64\n  %{q}_prn = trunc i64 %{q}_prb to i1\n"
                    f"  %{q}_prf = fneg float {cv}\n  %{q}_prs = select i1 %{q}_prn, float %{q}_prf, float {cv}"
                )
                cv = f"%{q}_prs"
            mask, st_i = 1, 0
            while mask < w_s:
                st_i += 1
                out.append(
                    f"  %{q}_cp{st_i} = call float @air.simd_shuffle_xor.f32(float {cv}, i16 {mask}) #15\n"
                    f"  %{q}_cb{st_i} = and i32 {lv}, {mask}\n  %{q}_ch{st_i} = icmp ne i32 %{q}_cb{st_i}, 0\n"
                    f"  %{q}_cd{st_i} = fsub fast float %{q}_cp{st_i}, {cv}\n  %{q}_cs{st_i} = fadd fast float {cv}, %{q}_cp{st_i}\n"
                    f"  %{q}_cn{st_i} = select i1 %{q}_ch{st_i}, float %{q}_cd{st_i}, float %{q}_cs{st_i}"
                )
                cv = f"%{q}_cn{st_i}"
                mask <<= 1
            out.append(f"  %{q}_csc = fmul fast float {cv}, {_air_f32_hex(1.0 / math.sqrt(float(w_s)))}")
            cv = f"%{q}_csc"
            if op.apply_post_sign and m:
                out.append(
                    f"  %{q}_pob = lshr i64 {m}, %{p}_lane64\n  %{q}_pon = trunc i64 %{q}_pob to i1\n"
                    f"  %{q}_pof = fneg float {cv}\n  %{q}_pos = select i1 %{q}_pon, float %{q}_pof, float {cv}"
                )
                cv = f"%{q}_pos"
            for i_sc, gl_v, orig_v, dst_v in ((0, f"%{p}_lane2", a, f"%{q}_oa"), (1, f"%{p}_lane2_1", b, f"%{q}_ob")):
                out.append(
                    f"  %{q}_ge{i_sc} = icmp uge i32 {gl_v}, {lo_s}\n  %{q}_lt{i_sc} = icmp ult i32 {gl_v}, {hi_s}\n"
                    f"  %{q}_in{i_sc} = and i1 %{q}_ge{i_sc}, %{q}_lt{i_sc}\n"
                    f"  %{q}_loc{i_sc} = sub i32 {gl_v}, {lo_s}\n  %{q}_lc{i_sc} = select i1 %{q}_in{i_sc}, i32 %{q}_loc{i_sc}, i32 0\n"
                    f"  %{q}_l16_{i_sc} = trunc i32 %{q}_lc{i_sc} to i16\n"
                    f"  %{q}_sh{i_sc} = call float @air.simd_shuffle.f32(float {cv}, i16 %{q}_l16_{i_sc}) #15\n"
                    f"  {dst_v} = select i1 %{q}_in{i_sc}, float %{q}_sh{i_sc}, float {orig_v}"
                )
            return (f"%{q}_oa", f"%{q}_ob")
        def _rad(x: str, y: str, sp: str) -> tuple[str, str]:
            m = op.rad_sign_mask & _MASK64
            out.append(f"  %{sp}_ba = lshr i64 {m}, %{p}_lane2_64\n  %{sp}_na = trunc i64 %{sp}_ba to i1\n  %{sp}_fa = fneg float {x}\n  %{sp}_oa = select i1 %{sp}_na, float %{sp}_fa, float {x}\n  %{sp}_bb = lshr i64 {m}, %{p}_lane2_1_64\n  %{sp}_nb = trunc i64 %{sp}_bb to i1\n  %{sp}_fb = fneg float {y}\n  %{sp}_ob = select i1 %{sp}_nb, float %{sp}_fb, float {y}")
            return (f"%{sp}_oa", f"%{sp}_ob")
        if op.apply_pre_sign and op.rad_sign_mask: a, b = _rad(a, b, f"{q}_pre")
        out.append(f"  %{q}_s0a = fadd fast float {a}, {b}\n  %{q}_s0b = fsub fast float {a}, {b}")
        ca, cb = f"%{q}_s0a", f"%{q}_s0b"
        for i, mask in enumerate((1, 2, 4, 8, 16), start=1):
            out.append(f"  %{q}_pa{i} = call float @air.simd_shuffle_xor.f32(float {ca}, i16 {mask}) #15\n  %{q}_pb{i} = call float @air.simd_shuffle_xor.f32(float {cb}, i16 {mask}) #15\n  %{q}_bt{i} = and i32 {self.lane_var}, {mask}\n  %{q}_hi{i} = icmp ne i32 %{q}_bt{i}, 0\n  %{q}_da{i} = fsub fast float %{q}_pa{i}, {ca}\n  %{q}_sa{i} = fadd fast float {ca}, %{q}_pa{i}\n  %{q}_db{i} = fsub fast float %{q}_pb{i}, {cb}\n  %{q}_sb{i} = fadd fast float {cb}, %{q}_pb{i}\n  %{q}_na{i} = select i1 %{q}_hi{i}, float %{q}_da{i}, float %{q}_sa{i}\n  %{q}_nb{i} = select i1 %{q}_hi{i}, float %{q}_db{i}, float %{q}_sb{i}")
            ca, cb = f"%{q}_na{i}", f"%{q}_nb{i}"
        out.append(f"  %{q}_oa = fmul fast float {ca}, 1.250000e-01\n  %{q}_ob = fmul fast float {cb}, 1.250000e-01")
        return _rad(f"%{q}_oa", f"%{q}_ob", f"{q}_post") if (op.apply_post_sign and op.rad_sign_mask) else (f"%{q}_oa", f"%{q}_ob")

    def combine_strata(self, op: CombineStrataOp, srcs: list[tuple[str, str]], p: str, q: str, out: list[str]) -> tuple[str, str]:
        if not srcs: return ("0", "0") if self.codomain == ExecCodomain.I8 else ("0.000000e+00", "0.000000e+00")
        ty, z = ("i8", "0") if self.codomain == ExecCodomain.I8 else ("float", "0.000000e+00")
        if op.op == MicroOpKind.SELECT and len(srcs) >= 2 and op.selector:
            sel_v = self.buf_map.get(op.selector, f"%{op.selector}")
            out.append(f"  %{q}_sel = icmp ne i32 {sel_v}, 0\n  %{q}_a = select i1 %{q}_sel, {ty} {srcs[0][0]}, {ty} {srcs[1][0]}\n  %{q}_b = select i1 %{q}_sel, {ty} {srcs[0][1]}, {ty} {srcs[1][1]}")
            return (f"%{q}_a", f"%{q}_b")
        if op.kind == CombineKind.BLOCK_SPLIT and op.stratum_ranges and len(op.stratum_ranges) == len(srcs):
            ca, cb = z, z
            for i, ((xa, xb), (lo, hi)) in enumerate(zip(srcs, op.stratum_ranges)):
                out.append(
                    f"  %{q}_r{i}_age = icmp uge i32 %{p}_lane2, {lo}\n  %{q}_r{i}_alt = icmp ult i32 %{p}_lane2, {hi}\n  %{q}_r{i}_ain = and i1 %{q}_r{i}_age, %{q}_r{i}_alt\n  %{q}_r{i}_a = select i1 %{q}_r{i}_ain, {ty} {xa}, {ty} {ca}\n"
                    f"  %{q}_r{i}_bge = icmp uge i32 %{p}_lane2_1, {lo}\n  %{q}_r{i}_blt = icmp ult i32 %{p}_lane2_1, {hi}\n  %{q}_r{i}_bin = and i1 %{q}_r{i}_bge, %{q}_r{i}_blt\n  %{q}_r{i}_b = select i1 %{q}_r{i}_bin, {ty} {xb}, {ty} {cb}"
                )
                ca, cb = f"%{q}_r{i}_a", f"%{q}_r{i}_b"
            return (ca, cb)
        if op.kind == CombineKind.SPARSE_OUTLIER and op.sparse_k > 0 and op.sparse_idx_buf and op.sparse_val_buf:
            ca, cb, svdt, k, coh_f32 = srcs[0][0], srcs[0][1], op.sparse_val_dtype, int(op.sparse_k), (self.coherent and self.codomain == ExecCodomain.F32)
            if coh_f32:
                iu_vars = self._load_coh_u8_arr(op.sparse_idx_buf, k, f"{q}_ix", out)
                vu_vars = self._load_coh_u8_arr(op.sparse_val_buf, k, f"{q}_vl", out) if svdt in (SparseValDtype.FP8, SparseValDtype.I8) else []
                vp_c = self._ptr_as(op.sparse_val_buf, "i32" if svdt == SparseValDtype.F32 else "i16", f"{q}_svw", out) if svdt not in (SparseValDtype.FP8, SparseValDtype.I8) else ""
            else:
                ip8 = self._ptr_as(op.sparse_idx_buf, "i8", f"{q}_si8", out)
                iu_vars, vu_vars, vp_c = [f"%{q}_iu{si}" for si in range(k)], [], ""
                vp_c = self._ptr_as(op.sparse_val_buf, "i8" if (self.codomain == ExecCodomain.I8 or svdt in (SparseValDtype.I8, SparseValDtype.FP8)) else ("float" if svdt == SparseValDtype.F32 else "i16"), f"{q}_sv", out)
            for si in range(k):
                if not coh_f32:
                    out.append(_air_gep_load("i8", ip8, str(si), f"%{q}_ip{si}", f"%{q}_ib{si}", 1) + f"\n  %{q}_iu{si} = zext i8 %{q}_ib{si} to i32")
                if self.codomain == ExecCodomain.I8:
                    out.append(_air_gep_load("i8", vp_c, str(si), f"%{q}_vp{si}", f"%{q}_vv{si}", 1))
                    vv = f"%{q}_vv{si}"
                else:
                    vv = f"%{q}_vf{si}"
                    if svdt == SparseValDtype.F32:
                        out.append((_air_gep_load("i32", vp_c, str(si), f"%{q}_vp{si}", f"%{q}_vu{si}", 4, coherent=True) + f"\n  {vv} = bitcast i32 %{q}_vu{si} to float") if coh_f32 else _air_gep_load("float", vp_c, str(si), f"%{q}_vp{si}", vv, 4))
                    elif svdt == SparseValDtype.FP8:
                        out.append(_air_e4m3(vu_vars[si], vv, f"{q}_fp8_{si}") if coh_f32 else (_air_gep_load("i8", vp_c, str(si), f"%{q}_vp{si}", f"%{q}_vb{si}", 1) + f"\n  %{q}_vu{si} = zext i8 %{q}_vb{si} to i32\n" + _air_e4m3(f"%{q}_vu{si}", vv, f"{q}_fp8_{si}")))
                    elif svdt == SparseValDtype.I8:
                        out.append(f"  %{q}_vsh{si} = shl i32 {vu_vars[si]}, 24\n  %{q}_vsx{si} = ashr i32 %{q}_vsh{si}, 24\n  {vv} = sitofp i32 %{q}_vsx{si} to float" if coh_f32 else (_air_gep_load("i8", vp_c, str(si), f"%{q}_vp{si}", f"%{q}_vb{si}", 1) + f"\n  {vv} = sitofp i8 %{q}_vb{si} to float"))
                    else:
                        out.append(_air_gep_load("i16", vp_c, str(si), f"%{q}_vp{si}", f"%{q}_vh{si}", 2, coherent=coh_f32) + f"\n  %{q}_vz{si} = zext i16 %{q}_vh{si} to i32\n  %{q}_vs{si} = shl i32 %{q}_vz{si}, 16\n  {vv} = bitcast i32 %{q}_vs{si} to float")
                out.append(f"  %{q}_ma{si} = icmp eq i32 {iu_vars[si]}, %{p}_lane2\n  %{q}_mb{si} = icmp eq i32 {iu_vars[si]}, %{p}_lane2_1\n  %{q}_da{si} = select i1 %{q}_ma{si}, {ty} {vv}, {ty} {z}\n  %{q}_db{si} = select i1 %{q}_mb{si}, {ty} {vv}, {ty} {z}")
                if self.codomain == ExecCodomain.I8:
                    out.append(self._add_i8(ca, f"%{q}_da{si}", f"%{q}_na{si}", f"{q}_sa{si}", saturate=bool(op.saturate_i8)) + "\n" + self._add_i8(cb, f"%{q}_db{si}", f"%{q}_nb{si}", f"{q}_sb{si}", saturate=bool(op.saturate_i8)))
                else:
                    out.append(f"  %{q}_na{si} = fadd fast float {ca}, %{q}_da{si}\n  %{q}_nb{si} = fadd fast float {cb}, %{q}_db{si}")
                ca, cb = f"%{q}_na{si}", f"%{q}_nb{si}"
            return (ca, cb)
        if op.op == MicroOpKind.FMA:
            if not op.residual_scale_buf or len(srcs) < 2: raise ValueError("CombineStrataOp(op='fma') requires residual_scale_buf and >=2 sources")
            rsp = self._ptr_as(op.residual_scale_buf, "float", f"{q}_rsf", out)
            if self.codomain == ExecCodomain.I8:
                out.append(f"  %{q}_rs = load float, float addrspace(1)* {rsp}, align 4\n  %{q}_s0af = sitofp i8 {srcs[0][0]} to float\n  %{q}_s0bf = sitofp i8 {srcs[0][1]} to float\n  %{q}_s1af = sitofp i8 {srcs[1][0]} to float\n  %{q}_s1bf = sitofp i8 {srcs[1][1]} to float\n  %{q}_fa = fmul fast float %{q}_s1af, %{q}_rs\n  %{q}_fb = fmul fast float %{q}_s1bf, %{q}_rs\n  %{q}_s1a = fadd fast float %{q}_s0af, %{q}_fa\n  %{q}_s1b = fadd fast float %{q}_s0bf, %{q}_fb\n  %{q}_i1a = fptosi float %{q}_s1a to i8\n  %{q}_i1b = fptosi float %{q}_s1b to i8")
                return (f"%{q}_i1a", f"%{q}_i1b")
            out.append(f"  %{q}_rs = load float, float addrspace(1)* {rsp}, align 4\n  %{q}_fa = fmul fast float {srcs[1][0]}, %{q}_rs\n  %{q}_fb = fmul fast float {srcs[1][1]}, %{q}_rs\n  %{q}_s1a = fadd fast float {srcs[0][0]}, %{q}_fa\n  %{q}_s1b = fadd fast float {srcs[0][1]}, %{q}_fb")
            ca, cb = f"%{q}_s1a", f"%{q}_s1b"
            for i, (xa, xb) in enumerate(srcs[2:], start=2):
                out.append(f"  %{q}_s{i}a = fadd fast float {ca}, {xa}\n  %{q}_s{i}b = fadd fast float {cb}, {xb}"); ca, cb = f"%{q}_s{i}a", f"%{q}_s{i}b"
            return (ca, cb)
        if op.op != MicroOpKind.ADD: raise NotImplementedError(f"Unsupported CombineStrataOp(op={op.op!r}) in CodecAirVisitor")
        ca, cb = srcs[0]
        for i, (xa, xb) in enumerate(srcs[1:], start=1):
            if self.codomain == ExecCodomain.I8: out.append(self._add_i8(ca, xa, f"%{q}_s{i}a", f"{q}_s{i}a", saturate=bool(op.saturate_i8)) + "\n" + self._add_i8(cb, xb, f"%{q}_s{i}b", f"{q}_s{i}b", saturate=bool(op.saturate_i8)))
            else: out.append(f"  %{q}_s{i}a = fadd fast float {ca}, {xa}\n  %{q}_s{i}b = fadd fast float {cb}, {xb}")
            ca, cb = f"%{q}_s{i}a", f"%{q}_s{i}b"
        return (ca, cb)

    def _sp_select(self, op: SparseSelectOp, src: tuple[str, str], p: str, q: str, out: list[str]) -> tuple[str, str]:
        k, svdt, lv = int(op.sparse_k), op.val_dtype, self.lane_var
        if k <= 0:
            return src
        ca, cb = src
        idxs: list[str] = []
        vals: list[str] = []
        for si in range(k):
            t = f"{q}_s{si}"
            out.append(
                f"  %{t}_aa = call fast float @air.fast_fabs.f32(float {ca}) #11\n"
                f"  %{t}_ab = call fast float @air.fast_fabs.f32(float {cb}) #11\n"
                f"  %{t}_isb = fcmp fast ogt float %{t}_ab, %{t}_aa\n"
                f"  %{t}_mm = select i1 %{t}_isb, float %{t}_ab, float %{t}_aa\n"
                f"  %{t}_mi = select i1 %{t}_isb, i32 %{p}_lane2_1, i32 %{p}_lane2\n"
                f"  %{t}_mv = select i1 %{t}_isb, float {cb}, float {ca}\n"
                f"  %{t}_wm = call fast float @air.simd_max.f32(float %{t}_mm) #15\n"
                f"  %{t}_eqm = fcmp fast oge float %{t}_mm, %{t}_wm\n"
                f"  %{t}_tki = sub nuw i32 64, %{t}_mi\n"
                f"  %{t}_tkf = sitofp i32 %{t}_tki to float\n"
                f"  %{t}_ts = select i1 %{t}_eqm, float %{t}_tkf, float 0.000000e+00\n"
                f"  %{t}_wt = call fast float @air.simd_max.f32(float %{t}_ts) #15\n"
                f"  %{t}_teq = fcmp fast oeq float %{t}_ts, %{t}_wt\n"
                f"  %{t}_win = and i1 %{t}_eqm, %{t}_teq\n"
                f"  %{t}_mif = sitofp i32 %{t}_mi to float\n"
                f"  %{t}_wi0 = select i1 %{t}_win, float %{t}_mif, float 0.000000e+00\n"
                f"  %{t}_wif = call fast float @air.simd_sum.f32(float %{t}_wi0) #15\n"
                f"  %{t}_wir = call fast float @air.fast_rint.f32(float %{t}_wif) #11\n"
                f"  %{t}_wi = fptosi float %{t}_wir to i32\n"
                f"  %{t}_wv0 = select i1 %{t}_win, float %{t}_mv, float 0.000000e+00\n"
                f"  %{t}_wv = call fast float @air.simd_sum.f32(float %{t}_wv0) #15"
            )
            if svdt == SparseValDtype.F32:
                out.append(f"  %{t}_enc = bitcast float %{t}_wv to i32")
                enc_v, rec_v = f"%{t}_enc", f"%{t}_wv"
            elif svdt == SparseValDtype.FP8:
                enc_v, rec_v = _air_f32_to_e4m3(f"%{t}_wv", f"{t}_f8", out)
            elif svdt == SparseValDtype.I8:
                out.append(
                    f"  %{t}_cl = call fast float @air.fast_clamp.f32(float %{t}_wv, float {_air_f32_hex(-128.0)}, float {_air_f32_hex(127.0)}) #11\n"
                    f"  %{t}_rn = call fast float @air.fast_rint.f32(float %{t}_cl) #11\n"
                    f"  %{t}_qi = fptosi float %{t}_rn to i32\n  %{t}_enc = and i32 %{t}_qi, 255\n  %{t}_rec = sitofp i32 %{t}_qi to float"
                )
                enc_v, rec_v = f"%{t}_enc", f"%{t}_rec"
            else:
                enc_v, rec_v = _air_f32_to_bf16_rn(f"%{t}_wv", f"{t}_bf", out)
            out.append(
                f"  %{t}_nb = xor i1 %{t}_isb, true\n  %{t}_ha = and i1 %{t}_win, %{t}_nb\n  %{t}_hb = and i1 %{t}_win, %{t}_isb\n"
                f"  %{t}_sa = fsub fast float {ca}, {rec_v}\n  %{t}_sb = fsub fast float {cb}, {rec_v}\n"
                f"  %{t}_na = select i1 %{t}_ha, float %{t}_sa, float {ca}\n  %{t}_nbv = select i1 %{t}_hb, float %{t}_sb, float {cb}"
            )
            ca, cb = f"%{t}_na", f"%{t}_nbv"
            idxs.append(f"%{t}_wi")
            vals.append(enc_v)
        out.append(f"  %{q}_l0 = icmp eq i32 {lv}, 0\n  br i1 %{q}_l0, label %{q}_st, label %{q}_dn\n{q}_st:")
        self._store_coh_u8_arr(op.idx_buf, idxs, f"{q}_ix", out)
        if svdt == SparseValDtype.F32:
            vp32 = self._ptr_as(op.val_buf, "i32", f"{q}_vp32", out)
            out.extend(_air_gep_store("i32", ev, vp32, str(si), f"%{q}_vsp{si}", 4, coherent=self.coherent) for si, ev in enumerate(vals))
        elif svdt in (SparseValDtype.FP8, SparseValDtype.I8):
            self._store_coh_u8_arr(op.val_buf, vals, f"{q}_vl", out)
        else:
            vp16 = self._ptr_as(op.val_buf, "i16", f"{q}_vp16", out)
            out.extend(f"  %{q}_v16_{si} = trunc i32 {ev} to i16\n" + _air_gep_store("i16", f"%{q}_v16_{si}", vp16, str(si), f"%{q}_vsp{si}", 2, coherent=self.coherent) for si, ev in enumerate(vals))
        out.append(f"  br label %{q}_dn\n{q}_dn:")
        return (ca, cb)

    def _emit_guarded_store(self, pred_var: str, out_buf: str, ty: str, align: int, pre_ir: str, val_var: str, idx_var: str, tag: str, out: list[str]) -> None:
        out.append(f"  br i1 {pred_var}, label %{tag}_st, label %{tag}_dn\n{tag}_st:")
        ptr = self._ptr_as(out_buf, ty, f"{tag}_op", out)
        out.append((f"{pre_ir}\n" if pre_ir else "") + _air_gep_store(ty, val_var, ptr, idx_var, f"%{tag}_wp", align, coherent=self.coherent) + f"\n  br label %{tag}_dn\n{tag}_dn:")

    def _emit_store_scale_blk64(self, sc_var: str, buf_name: str | None, scale_fmt: ScaleEncoding, q: str, out: list[str]) -> str:
        if not buf_name or scale_fmt == ScaleEncoding.NONE:
            return sc_var
        is_f16 = scale_fmt == ScaleEncoding.FP16
        ty, al = ("i16", 2) if is_f16 else ("i32", 4)
        out.append((f"  %{q}_sch = fptrunc float {sc_var} to half\n  %{q}_scu = bitcast half %{q}_sch to i16\n  %{q}_screc = fpext half %{q}_sch to float\n" if is_f16 else f"  %{q}_scu = bitcast float {sc_var} to i32\n") + f"  %{q}_sl0 = icmp eq i32 {self.lane_var}, 0")
        self._emit_guarded_store(f"%{q}_sl0", buf_name, ty, al, "", f"%{q}_scu", "0", f"{q}_s", out)
        return f"%{q}_screc" if is_f16 else sc_var

    def _emit_pack_store(self, ua: str, ub: str, out_buf: str, pk: Packing, p: str, q: str, out: list[str], *, lane_offset: int = 0, stratum_width: int = 64) -> None:
        lv = self.lane_var
        if 0 < int(stratum_width) < 64 or pk in (Packing.PACKED_B1, Packing.PACKED_B3):
            lo_c, w_s = int(lane_offset), int(stratum_width)
            hi_c = lo_c + w_s
            if pk in (Packing.U16, Packing.U32):
                ty, al = ("i16", 2) if pk == Packing.U16 else ("i32", 4)
                for idx_k, (uv_k, ev_k) in enumerate(((ua, f"%{p}_lane2"), (ub, f"%{p}_lane2_1"))):
                    out.append(
                        f"  %{q}_cge{idx_k} = icmp uge i32 {ev_k}, {lo_c}\n  %{q}_clt{idx_k} = icmp ult i32 {ev_k}, {hi_c}\n"
                        f"  %{q}_cin{idx_k} = and i1 %{q}_cge{idx_k}, %{q}_clt{idx_k}"
                    )
                    tr_ir = f"  %{q}_cv{idx_k} = trunc i32 {uv_k} to {ty}\n" if ty != "i32" else ""
                    pre = f"{tr_ir}  %{q}_cd{idx_k} = sub nuw i32 {ev_k}, {lo_c}\n  %{q}_ci{idx_k} = zext i32 %{q}_cd{idx_k} to i64"
                    self._emit_guarded_store(f"%{q}_cin{idx_k}", out_buf, ty, al, pre, f"%{q}_cv{idx_k}" if ty != "i32" else uv_k, f"%{q}_ci{idx_k}", f"{q}_cw{idx_k}", out)
                return
            bw_pk = next((bits for bits, packing in _BITS_TO_PACKING.items() if packing == pk), 8)
            bb_ws = max(1, (w_s * bw_pk + 7) // 8)
            if self.coherent:
                # Coherent i16 pair stores: n_words <= 32, every lane t < n_words writes exact 2-byte aligned word.
                n_words = (bb_ws + 1) // 2
                out.append(
                    f"  %{q}_ps_bi0 = shl nuw i32 {lv}, 1\n  %{q}_ps_bi1 = or i32 %{q}_ps_bi0, 1\n"
                    f"  %{q}_ps_in0 = icmp ult i32 %{q}_ps_bi0, {bb_ws}\n  %{q}_ps_in1 = icmp ult i32 %{q}_ps_bi1, {bb_ws}\n"
                    f"  %{q}_ps_c0 = select i1 %{q}_ps_in0, i32 %{q}_ps_bi0, i32 0\n  %{q}_ps_c1 = select i1 %{q}_ps_in1, i32 %{q}_ps_bi1, i32 0"
                )
                b0 = self._emit_compact_byte_val(ua, ub, f"%{q}_ps_c0", lo_c, hi_c, bw_pk, f"{q}_ps0", out)
                b1 = self._emit_compact_byte_val(ua, ub, f"%{q}_ps_c1", lo_c, hi_c, bw_pk, f"{q}_ps1", out)
                out.append(
                    f"  %{q}_ps_b0m = select i1 %{q}_ps_in0, i32 {b0}, i32 0\n  %{q}_ps_b1m = select i1 %{q}_ps_in1, i32 {b1}, i32 0\n"
                    f"  %{q}_ps_b1s = shl nuw i32 %{q}_ps_b1m, 8\n  %{q}_ps_w32 = or i32 %{q}_ps_b0m, %{q}_ps_b1s\n"
                    f"  %{q}_ps_w16 = trunc i32 %{q}_ps_w32 to i16\n  %{q}_ps_wr = icmp ult i32 {lv}, {n_words}"
                )
                pre = f"  %{q}_ps_w64 = zext i32 {lv} to i64"
                self._emit_guarded_store(f"%{q}_ps_wr", out_buf, "i16", 2, pre, f"%{q}_ps_w16", f"%{q}_ps_w64", f"{q}_cwc", out)
                return
            # Non-coherent exact byte stores: handles arbitrary (lo_c, w_s) with zero OOB writes (even w_s=1).
            passes = (0,) if bb_ws <= 32 else (0, 32)
            for p_off in passes:
                pt = f"{q}_ps_{p_off}"
                bi_v = lv if p_off == 0 else f"%{pt}_bi"
                if p_off > 0:
                    out.append(f"  {bi_v} = add nuw i32 {lv}, {p_off}")
                out.append(f"  %{pt}_ok = icmp ult i32 {bi_v}, {bb_ws}\n  %{pt}_bc = select i1 %{pt}_ok, i32 {bi_v}, i32 0")
                bv = self._emit_compact_byte_val(ua, ub, f"%{pt}_bc", lo_c, hi_c, bw_pk, pt, out)
                pre = f"  %{pt}_b8 = trunc i32 {bv} to i8\n  %{pt}_i64 = zext i32 {bi_v} to i64"
                self._emit_guarded_store(f"%{pt}_ok", out_buf, "i8", 1, pre, f"%{pt}_b8", f"%{pt}_i64", f"{pt}_st", out)
            return
        if pk in (Packing.BYTE, Packing.NIBBLE, Packing.PACKED_B2):
            if pk == Packing.BYTE:
                out.append(f"  %{q}_b1s = shl nuw i32 {ub}, 8\n  %{q}_lo = or i32 {ua}, %{q}_b1s")
                hi = _air_simd_xor_u16(f"%{q}_lo", 1, f"{q}_bx", out)
                mask_l, lsh, hi_sh, ty, al = 1, 1, 16, "i32", 4
            elif pk == Packing.NIBBLE:
                out.append(f"  %{q}_n1s = shl nuw i32 {ub}, 4\n  %{q}_lo = or i32 {ua}, %{q}_n1s")
                hi = _air_simd_xor_u16(f"%{q}_lo", 1, f"{q}_nx", out)
                mask_l, lsh, hi_sh, ty, al = 1, 1, 8, "i16", 2
            else:
                out.append(f"  %{q}_t1s = shl nuw i32 {ub}, 2\n  %{q}_nib = or i32 {ua}, %{q}_t1s")
                n1 = _air_simd_xor_u16(f"%{q}_nib", 1, f"{q}_x1", out)
                out.append(f"  %{q}_n1s = shl nuw i32 {n1}, 4\n  %{q}_lo = or i32 %{q}_nib, %{q}_n1s")
                hi = _air_simd_xor_u16(f"%{q}_lo", 2, f"{q}_x2", out)
                mask_l, lsh, hi_sh, ty, al = 3, 2, 8, "i16", 2
            out.append(f"  %{q}_ev = and i32 {lv}, {mask_l}\n  %{q}_wr = icmp eq i32 %{q}_ev, 0")
            tr = f"\n  %{q}_wv = trunc i32 %{q}_w32 to i16" if ty == "i16" else ""
            pre = f"  %{q}_hi = shl i32 {hi}, {hi_sh}\n  %{q}_w32 = or i32 %{q}_lo, %{q}_hi{tr}\n  %{q}_wi = lshr i32 {lv}, {lsh}\n  %{q}_w64 = zext i32 %{q}_wi to i64"
            self._emit_guarded_store(f"%{q}_wr", out_buf, ty, al, pre, f"%{q}_wv" if ty == "i16" else f"%{q}_w32", f"%{q}_w64", f"{q}_w", out)
        elif pk == Packing.PACKED6_3W8L:
            out.append(f"  %{q}_u1s = shl nuw i32 {ub}, 6\n  %{q}_pk = or i32 {ua}, %{q}_u1s")
            x1 = _air_simd_xor_u16(f"%{q}_pk", 1, f"{q}_x1", out)
            x3 = _air_simd_xor_u16(x1, 2, f"{q}_x3", out)
            out.append(
                f"  %{q}_q4 = and i32 {lv}, 3\n  %{q}_g4 = lshr i32 {lv}, 2\n"
                f"  %{q}_x1lo4 = and i32 {x1}, 15\n  %{q}_x1sh12 = shl nuw i32 %{q}_x1lo4, 12\n  %{q}_w0 = or i32 %{q}_pk, %{q}_x1sh12\n"
                f"  %{q}_pkhi8 = lshr i32 %{q}_pk, 4\n  %{q}_x3lo8 = and i32 {x3}, 255\n  %{q}_x3sh8 = shl nuw i32 %{q}_x3lo8, 8\n  %{q}_w1 = or i32 %{q}_pkhi8, %{q}_x3sh8\n"
                f"  %{q}_pkhi4 = lshr i32 %{q}_pk, 8\n  %{q}_x1sh4 = shl nuw i32 {x1}, 4\n  %{q}_w2 = or i32 %{q}_pkhi4, %{q}_x1sh4\n"
                f"  %{q}_is0 = icmp eq i32 %{q}_q4, 0\n  %{q}_is1 = icmp eq i32 %{q}_q4, 1\n"
                f"  %{q}_w12 = select i1 %{q}_is1, i32 %{q}_w1, i32 %{q}_w2\n  %{q}_w = select i1 %{q}_is0, i32 %{q}_w0, i32 %{q}_w12\n"
                f"  %{q}_wr = icmp ult i32 %{q}_q4, 3"
            )
            pre = f"  %{q}_w16 = trunc i32 %{q}_w to i16\n  %{q}_g3 = mul nuw i32 %{q}_g4, 3\n  %{q}_o16 = add nuw i32 %{q}_g3, %{q}_q4\n  %{q}_o64 = zext i32 %{q}_o16 to i64"
            self._emit_guarded_store(f"%{q}_wr", out_buf, "i16", 2, pre, f"%{q}_w16", f"%{q}_o64", f"{q}_w", out)
        else:
            is_u16 = pk == Packing.U16
            ty, al = ("i16", 2) if is_u16 else ("i32", 4)
            pt = self._ptr_as(out_buf, ty, f"{q}_op", out)
            for i, u, ls in ((0, ua, f"%{p}_lane2_64"), (1, ub, f"%{p}_lane2_1_64")):
                out.append((f"  %{q}_t{i} = trunc i32 {u} to i16\n" if is_u16 else "") + _air_gep_store(ty, f"%{q}_t{i}" if is_u16 else u, pt, ls, f"%{q}_wp{i}", al, coherent=self.coherent))

    @staticmethod
    def _emit_pair_absmax(sa: str, sb: str, q: str, out: list[str], *, simd_max: bool = False, xor_masks: tuple[int, ...] = ()) -> tuple[str, str]:
        out.append(f"  %{q}_aa = call fast float @air.fast_fabs.f32(float {sa}) #11\n  %{q}_ab = call fast float @air.fast_fabs.f32(float {sb}) #11\n  %{q}_lm = call fast float @air.fast_fmax.f32(float %{q}_aa, float %{q}_ab) #11")
        bm = ""
        if simd_max:
            out.append(f"  %{q}_bm = call fast float @air.simd_max.f32(float %{q}_lm) #15"); bm = f"%{q}_bm"
        cur = f"%{q}_lm"
        for m in xor_masks:
            out.append(f"  %{q}_x{m} = call fast float @air.simd_shuffle_xor.f32(float {cur}, i16 {m}) #15\n  %{q}_xm{m} = call fast float @air.fast_fmax.f32(float {cur}, float %{q}_x{m}) #11")
            cur = f"%{q}_xm{m}"
        return (bm or cur, cur)

    def _qenc(self, op: QuantEncodeOp, src: tuple[str, str], p: str, q: str, out: list[str]) -> tuple[str, str]:
        sa, sb, ak, pk, lv = src[0], src[1], op.atom_kind, op.packing, self.lane_var
        lo_s, w_s = int(op.lane_offset), int(op.stratum_width)
        is_compact = 0 < w_s < 64
        hi_s = lo_s + w_s
        if ak == MicroAtom.OZAKI_CRT_I8:
            layout = op.ozaki.layout(w_s)
            active_cp, k_eff, eff_bk = layout.channels, layout.width, layout.block
            is_cplx, is_unsigned = active_cp > 1, layout.affine
            n_oz_blks = k_eff // eff_bk
            m_prod, mod_plans = layout.modulus_plans
            sqrt_m, q_max = math.sqrt(m_prod), float(layout.peak)
            hqm, hmqm, hinv_qm, hsqrtm = _air_f32_hex(q_max), _air_f32_hex(-q_max), _air_f32_hex(1.0 / q_max), _air_f32_hex(sqrt_m)
            hinv_bk = _air_f32_hex(1.0 / float(max(1, eff_bk)))
            cur_qi0, cur_qi1, cur_rec0, cur_rec1 = "0", "0", "0.000000e+00", "0.000000e+00"
            rsce_list: list[str] = []
            mid_list: list[str] = []
            sumc_list: list[str] = []
            real_stride = eff_bk * active_cp
            for bi in range(n_oz_blks):
                qb = f"{q}_b{bi}"
                b_lo = lo_s + bi * real_stride
                b_hi = min(hi_s, b_lo + real_stride)
                need_mask = is_compact or (n_oz_blks > 1)
                if need_mask:
                    out.append(
                        f"  %{qb}_ige0 = icmp uge i32 %{p}_lane2, {b_lo}\n  %{qb}_ilt0 = icmp ult i32 %{p}_lane2, {b_hi}\n  %{qb}_in0 = and i1 %{qb}_ige0, %{qb}_ilt0\n"
                        f"  %{qb}_ige1 = icmp uge i32 %{p}_lane2_1, {b_lo}\n  %{qb}_ilt1 = icmp ult i32 %{p}_lane2_1, {b_hi}\n  %{qb}_in1 = and i1 %{qb}_ige1, %{qb}_ilt1"
                    )
                if is_unsigned:
                    if need_mask:
                        out.append(
                            f"  %{qb}_s0m = select i1 %{qb}_in0, float {sa}, float 0.000000e+00\n  %{qb}_s1m = select i1 %{qb}_in1, float {sb}, float 0.000000e+00\n"
                            f"  %{qb}_lsum = fadd fast float %{qb}_s0m, %{qb}_s1m\n  %{qb}_bsum = call fast float @air.simd_sum.f32(float %{qb}_lsum) #15\n"
                            f"  %{qb}_mid = fmul fast float %{qb}_bsum, {hinv_bk}\n"
                            f"  %{qb}_ca0 = fsub fast float {sa}, %{qb}_mid\n  %{qb}_cb0 = fsub fast float {sb}, %{qb}_mid\n"
                            f"  %{qb}_ca = select i1 %{qb}_in0, float %{qb}_ca0, float 0.000000e+00\n  %{qb}_cb = select i1 %{qb}_in1, float %{qb}_cb0, float 0.000000e+00"
                        )
                    else:
                        out.append(
                            f"  %{qb}_lsum = fadd fast float {sa}, {sb}\n  %{qb}_bsum = call fast float @air.simd_sum.f32(float %{qb}_lsum) #15\n"
                            f"  %{qb}_mid = fmul fast float %{qb}_bsum, {hinv_bk}\n"
                            f"  %{qb}_ca = fsub fast float {sa}, %{qb}_mid\n  %{qb}_cb = fsub fast float {sb}, %{qb}_mid"
                        )
                    ca_v, cb_v, mid_v = f"%{qb}_ca", f"%{qb}_cb", f"%{qb}_mid"
                elif need_mask:
                    out.append(
                        f"  %{qb}_ca = select i1 %{qb}_in0, float {sa}, float 0.000000e+00\n"
                        f"  %{qb}_cb = select i1 %{qb}_in1, float {sb}, float 0.000000e+00"
                    )
                    ca_v, cb_v, mid_v = f"%{qb}_ca", f"%{qb}_cb", "0.000000e+00"
                else:
                    ca_v, cb_v, mid_v = sa, sb, "0.000000e+00"
                bm, _ = self._emit_pair_absmax(ca_v, cb_v, qb, out, simd_max=True)
                out.append(
                    f"  %{qb}_bms = call fast float @air.fast_fmax.f32(float {bm}, float {_air_f32_hex(1e-12)}) #11\n"
                    f"  %{qb}_rsc = fmul fast float %{qb}_bms, {hinv_qm}\n"
                    f"  %{qb}_inv = fdiv fast float {hqm}, %{qb}_bms\n"
                    f"  %{qb}_rsce = fmul fast float %{qb}_rsc, {hsqrtm}"
                )
                b_qis, b_recs = [], []
                for i, cv in ((0, ca_v), (1, cb_v)):
                    out.append(
                        f"  %{qb}_m{i} = fmul fast float {cv}, %{qb}_inv\n"
                        f"  %{qb}_c{i} = call fast float @air.fast_clamp.f32(float %{qb}_m{i}, float {hmqm}, float {hqm}) #11\n"
                        f"  %{qb}_r{i} = call fast float @air.fast_rint.f32(float %{qb}_c{i}) #11\n"
                        f"  %{qb}_qi{i} = fptosi float %{qb}_r{i} to i32\n"
                        f"  %{qb}_rc0_{i} = fmul fast float %{qb}_r{i}, %{qb}_rsc\n"
                        + (f"  %{qb}_rec{i} = fadd fast float %{qb}_rc0_{i}, {mid_v}" if is_unsigned else f"  %{qb}_rec{i} = fadd fast float %{qb}_rc0_{i}, 0.000000e+00")
                    )
                    b_qis.append(f"%{qb}_qi{i}"); b_recs.append(f"%{qb}_rec{i}")
                if is_unsigned:
                    out.append(
                        f"  %{qb}_ps = fadd fast float %{qb}_rc0_0, %{qb}_rc0_1\n"
                        f"  %{qb}_sumc = call fast float @air.simd_sum.f32(float %{qb}_ps) #15"
                    )
                    mid_list.append(mid_v)
                    sumc_list.append(f"%{qb}_sumc")
                rsce_list.append(f"%{qb}_rsce")
                if n_oz_blks == 1:
                    cur_qi0, cur_qi1, cur_rec0, cur_rec1 = b_qis[0], b_qis[1], b_recs[0], b_recs[1]
                else:
                    out.append(
                        f"  %{qb}_mq0 = select i1 %{qb}_in0, i32 {b_qis[0]}, i32 {cur_qi0}\n"
                        f"  %{qb}_mq1 = select i1 %{qb}_in1, i32 {b_qis[1]}, i32 {cur_qi1}\n"
                        f"  %{qb}_mr0 = select i1 %{qb}_in0, float {b_recs[0]}, float {cur_rec0}\n"
                        f"  %{qb}_mr1 = select i1 %{qb}_in1, float {b_recs[1]}, float {cur_rec1}"
                    )
                    cur_qi0, cur_qi1, cur_rec0, cur_rec1 = f"%{qb}_mq0", f"%{qb}_mq1", f"%{qb}_mr0", f"%{qb}_mr1"
            qis, recs = [cur_qi0, cur_qi1], [cur_rec0, cur_rec1]
            if op.scale_buf:
                sc_vals = [*rsce_list, *mid_list, *sumc_list] if is_unsigned else rsce_list
                if len(sc_vals) == 1:
                    self._emit_store_scale_blk64(sc_vals[0], op.scale_buf, "f32", f"{q}_ozs", out)
                else:
                    out.append(f"  %{q}_l0 = icmp eq i32 {lv}, 0\n  br i1 %{q}_l0, label %{q}_ozst, label %{q}_ozdn\n{q}_ozst:")
                    sp_p = self._ptr_as(op.scale_buf, "i32", f"{q}_ozsp", out)
                    for si_u, fv_u in enumerate(sc_vals):
                        out.append(f"  %{q}_su{si_u} = bitcast float {fv_u} to i32\n" + _air_gep_store("i32", f"%{q}_su{si_u}", sp_p, str(si_u), f"%{q}_sp{si_u}", 4, coherent=self.coherent))
                    out.append(f"  br label %{q}_ozdn\n{q}_ozdn:")
            if is_cplx:
                # Complex cyclotomic NTT residue encoding across all len(moduli) * active_cp slices.
                out.append(f"  %{q}_cok = icmp ult i32 {lv}, {k_eff}\n  %{q}_ckc = select i1 %{q}_cok, i32 {lv}, i32 0\n  %{q}_cbase = mul nuw i32 %{q}_ckc, {active_cp}")
                coords_q: list[str] = []
                for t_c in range(active_cp):
                    out.append(f"  %{q}_cg{t_c} = add nuw i32 %{q}_cbase, {lo_s + t_c}")
                    coords_q.append(self._gather_warp_elem(qis[0], qis[1], f"%{q}_cg{t_c}", hi_s, f"{q}_cq{t_c}", out))
                op_p8 = self._ptr_as(op.out_buf, "i8", f"{q}_ozcp8", out) if not self.coherent else ""
                op_p16 = self._ptr_as(op.out_buf, "i16", f"{q}_ozcp16", out) if self.coherent else ""
                carry_u8: str | None = None
                n_cplx_slices = len(mod_plans) * active_cp
                for mi_idx, pl in enumerate(mod_plans):
                    mi, half_m = int(pl.modulus), int(pl.half)
                    for r_idx in range(active_cp):
                        s_idx = mi_idx * active_cp + r_idx
                        s_base = s_idx * k_eff
                        tag_mr = f"{q}_c_{mi_idx}_{r_idx}"
                        acc_c = "0"
                        for t_c in range(active_cp):
                            rt_val = int(pl.fwd_ntt_roots[r_idx][t_c])
                            out.append(f"  %{tag_mr}_p{t_c} = mul nsw i32 {coords_q[t_c]}, {rt_val}\n  %{tag_mr}_a{t_c} = add nsw i32 {acc_c}, %{tag_mr}_p{t_c}")
                            acc_c = f"%{tag_mr}_a{t_c}"
                        out.append(
                            f"  %{tag_mr}_rm = srem i32 {acc_c}, {mi}\n  %{tag_mr}_sh = add nsw i32 %{tag_mr}_rm, {mi + half_m}\n"
                            f"  %{tag_mr}_md = srem i32 %{tag_mr}_sh, {mi}\n  %{tag_mr}_ct = sub nsw i32 %{tag_mr}_md, {half_m}\n"
                            f"  %{tag_mr}_u8 = and i32 %{tag_mr}_ct, 255"
                        )
                        if self.coherent and (k_eff & 1) == 0:
                            # Even k_eff: s_base is always even; pack adjacent lane pair (2k, 2k+1) into coherent i16 store.
                            out.append(f"  %{tag_mr}_u8m = select i1 %{q}_cok, i32 %{tag_mr}_u8, i32 0\n  %{tag_mr}_nx_i = or i32 {lv}, 1\n  %{tag_mr}_nx16 = trunc i32 %{tag_mr}_nx_i to i16\n  %{tag_mr}_hi = call i32 @air.simd_shuffle.i32(i32 %{tag_mr}_u8m, i16 %{tag_mr}_nx16) #15")
                            out.append(f"  %{tag_mr}_ev = and i32 {lv}, 1\n  %{tag_mr}_is0 = icmp eq i32 %{tag_mr}_ev, 0\n  %{tag_mr}_wr = and i1 %{q}_cok, %{tag_mr}_is0")
                            pre_c = f"  %{tag_mr}_his = shl nuw i32 %{tag_mr}_hi, 8\n  %{tag_mr}_w32 = or i32 %{tag_mr}_u8m, %{tag_mr}_his\n  %{tag_mr}_w16 = trunc i32 %{tag_mr}_w32 to i16\n  %{tag_mr}_wi = lshr i32 {lv}, 1\n  %{tag_mr}_wi64 = zext i32 %{tag_mr}_wi to i64\n  %{tag_mr}_wo = add nuw i64 %{tag_mr}_wi64, {s_base // 2}"
                            out.append(f"  br i1 %{tag_mr}_wr, label %{tag_mr}_st, label %{tag_mr}_dn\n{tag_mr}_st:\n{pre_c}\n" + _air_gep_store("i16", f"%{tag_mr}_w16", op_p16, f"%{tag_mr}_wo", f"%{tag_mr}_wp", 2, coherent=True) + f"\n  br label %{tag_mr}_dn\n{tag_mr}_dn:")
                        elif self.coherent:
                            # Odd k_eff: carry boundary byte across adjacent slices so coherent i16 stores never overlap or truncate s_base // 2.
                            out.append(f"  %{tag_mr}_u8m = select i1 %{q}_cok, i32 %{tag_mr}_u8, i32 0")
                            if (s_base & 1) == 0:
                                if k_eff >= 3:
                                    out.append(
                                        f"  %{tag_mr}_nx_i = add nuw i32 {lv}, 1\n  %{tag_mr}_nx16 = trunc i32 %{tag_mr}_nx_i to i16\n"
                                        f"  %{tag_mr}_hi = call i32 @air.simd_shuffle.i32(i32 %{tag_mr}_u8m, i16 %{tag_mr}_nx16) #15\n"
                                        f"  %{tag_mr}_ev = and i32 {lv}, 1\n  %{tag_mr}_is0 = icmp eq i32 %{tag_mr}_ev, 0\n"
                                        f"  %{tag_mr}_lt = icmp ult i32 {lv}, {k_eff - 1}\n  %{tag_mr}_wr = and i1 %{tag_mr}_lt, %{tag_mr}_is0"
                                    )
                                    pre_c = f"  %{tag_mr}_his = shl nuw i32 %{tag_mr}_hi, 8\n  %{tag_mr}_w32 = or i32 %{tag_mr}_u8m, %{tag_mr}_his\n  %{tag_mr}_w16 = trunc i32 %{tag_mr}_w32 to i16\n  %{tag_mr}_wi = lshr i32 {lv}, 1\n  %{tag_mr}_wi64 = zext i32 %{tag_mr}_wi to i64\n  %{tag_mr}_wo = add nuw i64 %{tag_mr}_wi64, {s_base // 2}"
                                    out.append(f"  br i1 %{tag_mr}_wr, label %{tag_mr}_st, label %{tag_mr}_dn\n{tag_mr}_st:\n{pre_c}\n" + _air_gep_store("i16", f"%{tag_mr}_w16", op_p16, f"%{tag_mr}_wo", f"%{tag_mr}_wp", 2, coherent=True) + f"\n  br label %{tag_mr}_dn\n{tag_mr}_dn:")
                                out.append(f"  %{tag_mr}_car = call i32 @air.simd_shuffle.i32(i32 %{tag_mr}_u8m, i16 {k_eff - 1}) #15")
                                carry_u8 = f"%{tag_mr}_car"
                            else:
                                assert carry_u8 is not None
                                out.append(
                                    f"  %{tag_mr}_b0 = call i32 @air.simd_shuffle.i32(i32 %{tag_mr}_u8m, i16 0) #15\n"
                                    f"  %{tag_mr}_l0 = icmp eq i32 {lv}, 0\n  br i1 %{tag_mr}_l0, label %{tag_mr}_bst, label %{tag_mr}_bdn\n{tag_mr}_bst:\n"
                                    f"  %{tag_mr}_b0s = shl nuw i32 %{tag_mr}_b0, 8\n  %{tag_mr}_bw32 = or i32 {carry_u8}, %{tag_mr}_b0s\n  %{tag_mr}_bw16 = trunc i32 %{tag_mr}_bw32 to i16\n"
                                    + _air_gep_store("i16", f"%{tag_mr}_bw16", op_p16, str((s_base - 1) // 2), f"%{tag_mr}_bwp", 2, coherent=True)
                                    + f"\n  br label %{tag_mr}_bdn\n{tag_mr}_bdn:"
                                )
                                carry_u8 = None
                                if k_eff >= 3:
                                    out.append(
                                        f"  %{tag_mr}_nx_i = add nuw i32 {lv}, 1\n  %{tag_mr}_nx16 = trunc i32 %{tag_mr}_nx_i to i16\n"
                                        f"  %{tag_mr}_hi = call i32 @air.simd_shuffle.i32(i32 %{tag_mr}_u8m, i16 %{tag_mr}_nx16) #15\n"
                                        f"  %{tag_mr}_od = and i32 {lv}, 1\n  %{tag_mr}_is1 = icmp ne i32 %{tag_mr}_od, 0\n"
                                        f"  %{tag_mr}_lt = icmp ult i32 {lv}, {k_eff - 1}\n  %{tag_mr}_wr = and i1 %{tag_mr}_lt, %{tag_mr}_is1"
                                    )
                                    pre_c = f"  %{tag_mr}_his = shl nuw i32 %{tag_mr}_hi, 8\n  %{tag_mr}_w32 = or i32 %{tag_mr}_u8m, %{tag_mr}_his\n  %{tag_mr}_w16 = trunc i32 %{tag_mr}_w32 to i16\n  %{tag_mr}_wi = lshr i32 {lv}, 1\n  %{tag_mr}_wi64 = zext i32 %{tag_mr}_wi to i64\n  %{tag_mr}_wo = add nuw i64 %{tag_mr}_wi64, {(s_base + 1) // 2}"
                                    out.append(f"  br i1 %{tag_mr}_wr, label %{tag_mr}_st, label %{tag_mr}_dn\n{tag_mr}_st:\n{pre_c}\n" + _air_gep_store("i16", f"%{tag_mr}_w16", op_p16, f"%{tag_mr}_wo", f"%{tag_mr}_wp", 2, coherent=True) + f"\n  br label %{tag_mr}_dn\n{tag_mr}_dn:")
                        else:
                            pre_c = f"  %{tag_mr}_b8 = trunc i32 %{tag_mr}_ct to i8\n  %{tag_mr}_o64 = add nuw i64 %{p}_lane64, {s_base}"
                            out.append(f"  br i1 %{q}_cok, label %{tag_mr}_st, label %{tag_mr}_dn\n{tag_mr}_st:\n{pre_c}\n" + _air_gep_store("i8", f"%{tag_mr}_b8", op_p8, f"%{tag_mr}_o64", f"%{tag_mr}_wp", 1, coherent=False) + f"\n  br label %{tag_mr}_dn\n{tag_mr}_dn:")
                if self.coherent and carry_u8 is not None:
                    out.append(
                        f"  %{q}_cl0 = icmp eq i32 {lv}, 0\n  br i1 %{q}_cl0, label %{q}_cfst, label %{q}_cfdn\n{q}_cfst:\n"
                        f"  %{q}_cf16 = trunc i32 {carry_u8} to i16\n"
                        + _air_gep_store("i16", f"%{q}_cf16", op_p16, str((n_cplx_slices * k_eff) // 2), f"%{q}_cfwp", 2, coherent=True)
                        + f"\n  br label %{q}_cfdn\n{q}_cfdn:"
                    )
                return (recs[0], recs[1])
            op_p8 = self._ptr_as(op.out_buf, "i8", f"{q}_ozop", out) if not self.coherent else ""
            op_p16 = self._ptr_as(op.out_buf, "i16", f"{q}_ozop16", out) if self.coherent else ""
            slice_stride = w_s if is_compact else 64
            carry_real: str | None = None
            for mi_idx, pl in enumerate(mod_plans):
                mi, half_m = int(pl.modulus), int(pl.half)
                s_base = mi_idx * slice_stride
                ct_vars: list[str] = []
                for ei_k, qv_k in enumerate((qis[0], qis[1])):
                    out.append(
                        f"  %{q}_rm_{mi_idx}_{ei_k} = srem i32 {qv_k}, {mi}\n"
                        f"  %{q}_sh_{mi_idx}_{ei_k} = add nsw i32 %{q}_rm_{mi_idx}_{ei_k}, {mi + half_m}\n"
                        f"  %{q}_md_{mi_idx}_{ei_k} = srem i32 %{q}_sh_{mi_idx}_{ei_k}, {mi}\n"
                        f"  %{q}_ct_{mi_idx}_{ei_k} = sub nsw i32 %{q}_md_{mi_idx}_{ei_k}, {half_m}"
                    )
                    ct_vars.append(f"%{q}_ct_{mi_idx}_{ei_k}")
                if self.coherent and not is_compact:
                    # 64-byte slice -> 32 coherent i16 stores (one per lane!)
                    out.append(
                        f"  %{q}_u0_{mi_idx} = and i32 {ct_vars[0]}, 255\n  %{q}_u1_{mi_idx} = and i32 {ct_vars[1]}, 255\n"
                        f"  %{q}_u1s_{mi_idx} = shl nuw i32 %{q}_u1_{mi_idx}, 8\n  %{q}_w32_{mi_idx} = or i32 %{q}_u0_{mi_idx}, %{q}_u1s_{mi_idx}\n"
                        f"  %{q}_w16_{mi_idx} = trunc i32 %{q}_w32_{mi_idx} to i16\n  %{q}_wi_{mi_idx} = add nuw i64 %{p}_lane64, {s_base // 2}\n"
                        + _air_gep_store("i16", f"%{q}_w16_{mi_idx}", op_p16, f"%{q}_wi_{mi_idx}", f"%{q}_wp_{mi_idx}", 2, coherent=True)
                    )
                elif self.coherent and is_compact and (w_s & 1) == 0:
                    n_words_oz = w_s // 2
                    out.append(
                        f"  %{q}_ozc0_{mi_idx} = shl nuw i32 {lv}, 1\n  %{q}_ozc1_{mi_idx} = or i32 %{q}_ozc0_{mi_idx}, 1\n"
                        f"  %{q}_ozg0_{mi_idx} = add nuw i32 %{q}_ozc0_{mi_idx}, {lo_s}\n  %{q}_ozg1_{mi_idx} = add nuw i32 %{q}_ozc1_{mi_idx}, {lo_s}"
                    )
                    v0_oz = self._gather_warp_elem(ct_vars[0], ct_vars[1], f"%{q}_ozg0_{mi_idx}", hi_s, f"{q}_ozv0_{mi_idx}", out)
                    v1_oz = self._gather_warp_elem(ct_vars[0], ct_vars[1], f"%{q}_ozg1_{mi_idx}", hi_s, f"{q}_ozv1_{mi_idx}", out)
                    out.append(
                        f"  %{q}_ozu0_{mi_idx} = and i32 {v0_oz}, 255\n  %{q}_ozu1_{mi_idx} = and i32 {v1_oz}, 255\n"
                        f"  %{q}_ozu1s_{mi_idx} = shl nuw i32 %{q}_ozu1_{mi_idx}, 8\n  %{q}_ozw32_{mi_idx} = or i32 %{q}_ozu0_{mi_idx}, %{q}_ozu1s_{mi_idx}\n"
                        f"  %{q}_ozw16_{mi_idx} = trunc i32 %{q}_ozw32_{mi_idx} to i16\n  %{q}_ozwr_{mi_idx} = icmp ult i32 {lv}, {n_words_oz}\n"
                        f"  br i1 %{q}_ozwr_{mi_idx}, label %{q}_ozst_{mi_idx}, label %{q}_ozdn_{mi_idx}\n{q}_ozst_{mi_idx}:\n"
                        f"  %{q}_ozwo_{mi_idx} = add nuw i64 %{p}_lane64, {s_base // 2}\n"
                        + _air_gep_store("i16", f"%{q}_ozw16_{mi_idx}", op_p16, f"%{q}_ozwo_{mi_idx}", f"%{q}_ozwp_{mi_idx}", 2, coherent=True)
                        + f"\n  br label %{q}_ozdn_{mi_idx}\n{q}_ozdn_{mi_idx}:"
                    )
                elif self.coherent and is_compact:
                    # Odd w_s: carry boundary byte across adjacent modulus slices so coherent i16 stores are contiguous and non-overlapping.
                    n_full_pairs = (w_s - 1) // 2
                    if (s_base & 1) == 0:
                        if n_full_pairs > 0:
                            out.append(
                                f"  %{q}_ozc0_{mi_idx} = shl nuw i32 {lv}, 1\n  %{q}_ozc1_{mi_idx} = or i32 %{q}_ozc0_{mi_idx}, 1\n"
                                f"  %{q}_ozg0_{mi_idx} = add nuw i32 %{q}_ozc0_{mi_idx}, {lo_s}\n  %{q}_ozg1_{mi_idx} = add nuw i32 %{q}_ozc1_{mi_idx}, {lo_s}"
                            )
                            v0_oz = self._gather_warp_elem(ct_vars[0], ct_vars[1], f"%{q}_ozg0_{mi_idx}", hi_s, f"{q}_ozv0_{mi_idx}", out)
                            v1_oz = self._gather_warp_elem(ct_vars[0], ct_vars[1], f"%{q}_ozg1_{mi_idx}", hi_s, f"{q}_ozv1_{mi_idx}", out)
                            out.append(
                                f"  %{q}_ozu0_{mi_idx} = and i32 {v0_oz}, 255\n  %{q}_ozu1_{mi_idx} = and i32 {v1_oz}, 255\n"
                                f"  %{q}_ozu1s_{mi_idx} = shl nuw i32 %{q}_ozu1_{mi_idx}, 8\n  %{q}_ozw32_{mi_idx} = or i32 %{q}_ozu0_{mi_idx}, %{q}_ozu1s_{mi_idx}\n"
                                f"  %{q}_ozw16_{mi_idx} = trunc i32 %{q}_ozw32_{mi_idx} to i16\n  %{q}_ozwr_{mi_idx} = icmp ult i32 {lv}, {n_full_pairs}\n"
                                f"  br i1 %{q}_ozwr_{mi_idx}, label %{q}_ozst_{mi_idx}, label %{q}_ozdn_{mi_idx}\n{q}_ozst_{mi_idx}:\n"
                                f"  %{q}_ozwo_{mi_idx} = add nuw i64 %{p}_lane64, {s_base // 2}\n"
                                + _air_gep_store("i16", f"%{q}_ozw16_{mi_idx}", op_p16, f"%{q}_ozwo_{mi_idx}", f"%{q}_ozwp_{mi_idx}", 2, coherent=True)
                                + f"\n  br label %{q}_ozdn_{mi_idx}\n{q}_ozdn_{mi_idx}:"
                            )
                        v_last = self._gather_warp_elem(ct_vars[0], ct_vars[1], str(hi_s - 1), hi_s, f"{q}_ozlast_{mi_idx}", out)
                        out.append(f"  %{q}_ozcar_{mi_idx} = and i32 {v_last}, 255")
                        carry_real = f"%{q}_ozcar_{mi_idx}"
                    else:
                        assert carry_real is not None
                        v_first = self._gather_warp_elem(ct_vars[0], ct_vars[1], str(lo_s), hi_s, f"{q}_ozfst_{mi_idx}", out)
                        out.append(
                            f"  %{q}_ozfu_{mi_idx} = and i32 {v_first}, 255\n  %{q}_ozl0_{mi_idx} = icmp eq i32 {lv}, 0\n"
                            f"  br i1 %{q}_ozl0_{mi_idx}, label %{q}_ozbst_{mi_idx}, label %{q}_ozbdn_{mi_idx}\n{q}_ozbst_{mi_idx}:\n"
                            f"  %{q}_ozfs_{mi_idx} = shl nuw i32 %{q}_ozfu_{mi_idx}, 8\n  %{q}_ozbw32_{mi_idx} = or i32 {carry_real}, %{q}_ozfs_{mi_idx}\n"
                            f"  %{q}_ozbw16_{mi_idx} = trunc i32 %{q}_ozbw32_{mi_idx} to i16\n"
                            + _air_gep_store("i16", f"%{q}_ozbw16_{mi_idx}", op_p16, str((s_base - 1) // 2), f"%{q}_ozbwp_{mi_idx}", 2, coherent=True)
                            + f"\n  br label %{q}_ozbdn_{mi_idx}\n{q}_ozbdn_{mi_idx}:"
                        )
                        carry_real = None
                        if n_full_pairs > 0:
                            out.append(
                                f"  %{q}_ozc0_{mi_idx} = shl nuw i32 {lv}, 1\n"
                                f"  %{q}_ozg0_{mi_idx} = add nuw i32 %{q}_ozc0_{mi_idx}, {lo_s + 1}\n  %{q}_ozg1_{mi_idx} = add nuw i32 %{q}_ozc0_{mi_idx}, {lo_s + 2}"
                            )
                            v0_oz = self._gather_warp_elem(ct_vars[0], ct_vars[1], f"%{q}_ozg0_{mi_idx}", hi_s, f"{q}_ozv0_{mi_idx}", out)
                            v1_oz = self._gather_warp_elem(ct_vars[0], ct_vars[1], f"%{q}_ozg1_{mi_idx}", hi_s, f"{q}_ozv1_{mi_idx}", out)
                            out.append(
                                f"  %{q}_ozu0_{mi_idx} = and i32 {v0_oz}, 255\n  %{q}_ozu1_{mi_idx} = and i32 {v1_oz}, 255\n"
                                f"  %{q}_ozu1s_{mi_idx} = shl nuw i32 %{q}_ozu1_{mi_idx}, 8\n  %{q}_ozw32_{mi_idx} = or i32 %{q}_ozu0_{mi_idx}, %{q}_ozu1s_{mi_idx}\n"
                                f"  %{q}_ozw16_{mi_idx} = trunc i32 %{q}_ozw32_{mi_idx} to i16\n  %{q}_ozwr_{mi_idx} = icmp ult i32 {lv}, {n_full_pairs}\n"
                                f"  br i1 %{q}_ozwr_{mi_idx}, label %{q}_ozst_{mi_idx}, label %{q}_ozdn_{mi_idx}\n{q}_ozst_{mi_idx}:\n"
                                f"  %{q}_ozwo_{mi_idx} = add nuw i64 %{p}_lane64, {(s_base + 1) // 2}\n"
                                + _air_gep_store("i16", f"%{q}_ozw16_{mi_idx}", op_p16, f"%{q}_ozwo_{mi_idx}", f"%{q}_ozwp_{mi_idx}", 2, coherent=True)
                                + f"\n  br label %{q}_ozdn_{mi_idx}\n{q}_ozdn_{mi_idx}:"
                            )
                else:
                    for ei_k, (ct_v, ev_k, l64_k) in enumerate(((ct_vars[0], f"%{p}_lane2", f"%{p}_lane2_64"), (ct_vars[1], f"%{p}_lane2_1", f"%{p}_lane2_1_64"))):
                        out.append(f"  %{q}_b8_{mi_idx}_{ei_k} = trunc i32 {ct_v} to i8")
                        if is_compact:
                            out.append(
                                f"  %{q}_ozge_{mi_idx}_{ei_k} = icmp uge i32 {ev_k}, {lo_s}\n  %{q}_ozlt_{mi_idx}_{ei_k} = icmp ult i32 {ev_k}, {hi_s}\n"
                                f"  %{q}_ozin_{mi_idx}_{ei_k} = and i1 %{q}_ozge_{mi_idx}_{ei_k}, %{q}_ozlt_{mi_idx}_{ei_k}"
                            )
                            pre_oz = f"  %{q}_ozd_{mi_idx}_{ei_k} = sub nuw i32 {ev_k}, {lo_s}\n  %{q}_ozd64_{mi_idx}_{ei_k} = zext i32 %{q}_ozd_{mi_idx}_{ei_k} to i64\n  %{q}_oi_{mi_idx}_{ei_k} = add nuw i64 %{q}_ozd64_{mi_idx}_{ei_k}, {s_base}"
                            self._emit_guarded_store(f"%{q}_ozin_{mi_idx}_{ei_k}", op.out_buf, "i8", 1, pre_oz, f"%{q}_b8_{mi_idx}_{ei_k}", f"%{q}_oi_{mi_idx}_{ei_k}", f"{q}_ozw_{mi_idx}_{ei_k}", out)
                        else:
                            out.append(
                                f"  %{q}_oi_{mi_idx}_{ei_k} = add nuw i64 {l64_k}, {s_base}\n"
                                + _air_gep_store("i8", f"%{q}_b8_{mi_idx}_{ei_k}", op_p8, f"%{q}_oi_{mi_idx}_{ei_k}", f"%{q}_wp_{mi_idx}_{ei_k}", 1, coherent=False)
                            )
            if self.coherent and is_compact and carry_real is not None:
                out.append(
                    f"  %{q}_rl0 = icmp eq i32 {lv}, 0\n  br i1 %{q}_rl0, label %{q}_rfst, label %{q}_rfdn\n{q}_rfst:\n"
                    f"  %{q}_rf16 = trunc i32 {carry_real} to i16\n"
                    + _air_gep_store("i16", f"%{q}_rf16", op_p16, str((len(mod_plans) * w_s) // 2), f"%{q}_rfwp", 2, coherent=True)
                    + f"\n  br label %{q}_rfdn\n{q}_rfdn:"
                )
            return (recs[0], recs[1])
        if ak in (MicroAtom.INT8, MicroAtom.INT6, MicroAtom.INT4, MicroAtom.MIXED_RADIX_I8):
            qmax, mask_bits, bias_add = _sym_int_quant_params(ak, int(op.bias))
            if float(op.qmax_override) > 0.0:
                qmax = float(op.qmax_override)
                mask_bits = 0xFFFFFFFF if pk == Packing.U32 else (0xFFFF if pk == Packing.U16 else 0xFF)
                bias_add = 0
            hqm, hmqm, hinv_qm = _air_f32_hex(qmax), _air_f32_hex(-qmax), _air_f32_hex(1.0 / qmax)
            bm, _ = self._emit_pair_absmax(sa, sb, q, out, simd_max=True)
            out.append(
                f"  %{q}_nz = fcmp fast ogt float {bm}, {_air_f32_hex(1e-12)}\n  %{q}_bms = select i1 %{q}_nz, float {bm}, float 1.000000e+00\n"
                f"  %{q}_sc = fmul fast float {bm}, {hinv_qm}\n  %{q}_inv0 = fdiv fast float {hqm}, %{q}_bms\n  %{q}_inv = select i1 %{q}_nz, float %{q}_inv0, float 0.000000e+00"
            )
            sc_rec = self._emit_store_scale_blk64(f"%{q}_sc", op.scale_buf, op.scale_fmt, q, out)
            us, recs = [], []
            for i, s in ((0, sa), (1, sb)):
                out.append(
                    f"  %{q}_m{i} = fmul fast float {s}, %{q}_inv\n  %{q}_c{i} = call fast float @air.fast_clamp.f32(float %{q}_m{i}, float {hmqm}, float {hqm}) #11\n"
                    f"  %{q}_r{i} = call fast float @air.fast_rint.f32(float %{q}_c{i}) #11\n  %{q}_qi{i} = fptosi float %{q}_r{i} to i32\n"
                    f"  %{q}_qb{i} = add i32 %{q}_qi{i}, {bias_add}\n  %{q}_u{i} = and i32 %{q}_qb{i}, {mask_bits}\n  %{q}_rec{i} = fmul fast float %{q}_r{i}, {sc_rec}"
                )
                us.append(f"%{q}_u{i}"); recs.append(f"%{q}_rec{i}")
            self._emit_pack_store(us[0], us[1], op.out_buf, pk, p, q, out, lane_offset=lo_s, stratum_width=w_s)
            return (recs[0], recs[1])
        if ak in (MicroAtom.INT4_ASYM, MicroAtom.LOG_RANGE):
            bw = max(1, min(16, int(op.bitwidth)))
            qmax_i = (1 << bw) - 1
            hqm, hinv_qm = _air_f32_hex(float(qmax_i)), _air_f32_hex(1.0 / float(qmax_i))
            if is_compact:
                hpos, hneg = _air_f32_hex(1e30), _air_f32_hex(-1e30)
                out.append(
                    f"  %{q}_age0 = icmp uge i32 %{p}_lane2, {lo_s}\n  %{q}_alt0 = icmp ult i32 %{p}_lane2, {hi_s}\n  %{q}_ain0 = and i1 %{q}_age0, %{q}_alt0\n"
                    f"  %{q}_age1 = icmp uge i32 %{p}_lane2_1, {lo_s}\n  %{q}_alt1 = icmp ult i32 %{p}_lane2_1, {hi_s}\n  %{q}_ain1 = and i1 %{q}_age1, %{q}_alt1\n"
                    f"  %{q}_mn0 = select i1 %{q}_ain0, float {sa}, float {hpos}\n  %{q}_mn1 = select i1 %{q}_ain1, float {sb}, float {hpos}\n"
                    f"  %{q}_mx0 = select i1 %{q}_ain0, float {sa}, float {hneg}\n  %{q}_mx1 = select i1 %{q}_ain1, float {sb}, float {hneg}\n"
                    f"  %{q}_lmn = call fast float @air.fast_fmin.f32(float %{q}_mn0, float %{q}_mn1) #11\n  %{q}_lmx = call fast float @air.fast_fmax.f32(float %{q}_mx0, float %{q}_mx1) #11"
                )
            else:
                out.append(f"  %{q}_lmn = call fast float @air.fast_fmin.f32(float {sa}, float {sb}) #11\n  %{q}_lmx = call fast float @air.fast_fmax.f32(float {sa}, float {sb}) #11")
            out.append(
                f"  %{q}_bmn = call fast float @air.simd_min.f32(float %{q}_lmn) #15\n  %{q}_bmx = call fast float @air.simd_max.f32(float %{q}_lmx) #15\n"
                f"  %{q}_rng = fsub fast float %{q}_bmx, %{q}_bmn\n  %{q}_nz = fcmp fast ogt float %{q}_rng, {_air_f32_hex(1e-12)}\n"
                f"  %{q}_rngs = select i1 %{q}_nz, float %{q}_rng, float 1.000000e+00\n  %{q}_sc = fmul fast float %{q}_rng, {hinv_qm}\n"
                f"  %{q}_inv0 = fdiv fast float {hqm}, %{q}_rngs\n  %{q}_inv = select i1 %{q}_nz, float %{q}_inv0, float 0.000000e+00"
            )
            sc_rec, zp_rec = f"%{q}_sc", f"%{q}_bmn"
            if op.scale_buf and op.scale_fmt != ScaleEncoding.NONE:
                out.append(
                    f"  %{q}_sch = fptrunc float %{q}_sc to half\n  %{q}_zph = fptrunc float %{q}_bmn to half\n"
                    f"  %{q}_sc16 = bitcast half %{q}_sch to i16\n  %{q}_zp16 = bitcast half %{q}_zph to i16\n"
                    f"  %{q}_scz = zext i16 %{q}_sc16 to i32\n  %{q}_zpz = zext i16 %{q}_zp16 to i32\n"
                    f"  %{q}_zpsh = shl nuw i32 %{q}_zpz, 16\n  %{q}_pk32 = or i32 %{q}_scz, %{q}_zpsh\n"
                    f"  %{q}_screc = fpext half %{q}_sch to float\n  %{q}_zprec = fpext half %{q}_zph to float\n"
                    f"  %{q}_sl0 = icmp eq i32 {lv}, 0"
                )
                self._emit_guarded_store(f"%{q}_sl0", op.scale_buf, "i32", 4, "", f"%{q}_pk32", "0", f"{q}_zp", out)
                sc_rec, zp_rec = f"%{q}_screc", f"%{q}_zprec"
            us, recs = [], []
            for i, s in ((0, sa), (1, sb)):
                out.append(
                    f"  %{q}_d{i} = fsub fast float {s}, %{q}_bmn\n  %{q}_m{i} = fmul fast float %{q}_d{i}, %{q}_inv\n"
                    f"  %{q}_c{i} = call fast float @air.fast_clamp.f32(float %{q}_m{i}, float 0.000000e+00, float {hqm}) #11\n"
                    f"  %{q}_r{i} = call fast float @air.fast_rint.f32(float %{q}_c{i}) #11\n  %{q}_qi{i} = fptoui float %{q}_r{i} to i32\n"
                    f"  %{q}_u{i} = and i32 %{q}_qi{i}, {qmax_i}\n  %{q}_rm{i} = fmul fast float %{q}_r{i}, {sc_rec}\n  %{q}_rec{i} = fadd fast float %{q}_rm{i}, {zp_rec}"
                )
                us.append(f"%{q}_u{i}"); recs.append(f"%{q}_rec{i}")
            self._emit_pack_store(us[0], us[1], op.out_buf, pk, p, q, out, lane_offset=lo_s, stratum_width=w_s)
            return (recs[0], recs[1])
        if ak in (MicroAtom.RANS_I8, MicroAtom.MEALY_RANS_I8) and op.rans_states_buf and op.rans_counts_buf and op.rans_lut_buf:
            bm, _ = self._emit_pair_absmax(sa, sb, q, out, simd_max=True)
            hqm, hmqm, hinv_qm = _air_f32_hex(7.0), _air_f32_hex(-7.0), _air_f32_hex(1.0 / 7.0)
            out.append(
                f"  %{q}_nz = fcmp fast ogt float {bm}, {_air_f32_hex(1e-12)}\n  %{q}_bms = select i1 %{q}_nz, float {bm}, float 1.000000e+00\n"
                f"  %{q}_sc = fmul fast float {bm}, {hinv_qm}\n  %{q}_inv0 = fdiv fast float {hqm}, %{q}_bms\n  %{q}_inv = select i1 %{q}_nz, float %{q}_inv0, float 0.000000e+00"
            )
            sc_rec = self._emit_store_scale_blk64(f"%{q}_sc", op.scale_buf, op.scale_fmt, q, out)
            q_sa, q_sb, lat_off_v = sa, sb, "0.000000e+00"
            if op.coset_buf and op.lattice_coset in ("e8", "d8", "d4"):
                c_sh = 2 if op.lattice_coset in ("e8", "d8") else 1
                c_msk = 3 if op.lattice_coset in ("e8", "d8") else 1
                h_c = _air_f32_hex(0.0625)
                out.append(
                    f"  %{q}_ca0 = fmul fast float {sa}, %{q}_inv\n  %{q}_cb0 = fmul fast float {sb}, %{q}_inv\n"
                    f"  %{q}_r0a = call fast float @air.fast_rint.f32(float %{q}_ca0) #11\n  %{q}_r0b = call fast float @air.fast_rint.f32(float %{q}_cb0) #11\n"
                    f"  %{q}_d0a = fsub fast float %{q}_ca0, %{q}_r0a\n  %{q}_d0b = fsub fast float %{q}_cb0, %{q}_r0b\n"
                    f"  %{q}_e0l = fadd fast float %{q}_d0a, 0.000000e+00\n"
                    f"  %{q}_e0 = fadd fast float {f'%{q}_e0l'}, 0.000000e+00"
                )
                # Compute exact group L2 error for coset 0 vs coset 1 (+0.0625 shift).
                out.append(
                    f"  %{q}_s0a = fmul fast float %{q}_d0a, %{q}_d0a\n  %{q}_s0b = fmul fast float %{q}_d0b, %{q}_d0b\n  %{q}_er0 = fadd fast float %{q}_s0a, %{q}_s0b\n"
                    f"  %{q}_ca1 = fsub fast float %{q}_ca0, {h_c}\n  %{q}_cb1 = fsub fast float %{q}_cb0, {h_c}\n"
                    f"  %{q}_r1a = call fast float @air.fast_rint.f32(float %{q}_ca1) #11\n  %{q}_r1b = call fast float @air.fast_rint.f32(float %{q}_cb1) #11\n"
                    f"  %{q}_d1a = fsub fast float %{q}_ca1, %{q}_r1a\n  %{q}_d1b = fsub fast float %{q}_cb1, %{q}_r1b\n"
                    f"  %{q}_s1a = fmul fast float %{q}_d1a, %{q}_d1a\n  %{q}_s1b = fmul fast float %{q}_d1b, %{q}_d1b\n  %{q}_er1 = fadd fast float %{q}_s1a, %{q}_s1b"
                )
                er0_v, er1_v = f"%{q}_er0", f"%{q}_er1"
                for xm in ((1, 2) if c_sh == 2 else (1,)):
                    out.append(
                        f"  %{q}_x0_{xm} = call fast float @air.simd_shuffle_xor.f32(float {er0_v}, i16 {xm}) #15\n  %{q}_a0_{xm} = fadd fast float {er0_v}, %{q}_x0_{xm}\n"
                        f"  %{q}_x1_{xm} = call fast float @air.simd_shuffle_xor.f32(float {er1_v}, i16 {xm}) #15\n  %{q}_a1_{xm} = fadd fast float {er1_v}, %{q}_x1_{xm}"
                    )
                    er0_v, er1_v = f"%{q}_a0_{xm}", f"%{q}_a1_{xm}"
                out.append(
                    f"  %{q}_cwin = fcmp fast olt float {er1_v}, {er0_v}\n  %{q}_cbit = select i1 %{q}_cwin, i8 1, i8 0\n"
                    f"  %{q}_coff = select i1 %{q}_cwin, float {h_c}, float 0.000000e+00\n"
                    f"  %{q}_cl = and i32 {lv}, {c_msk}\n  %{q}_cwr = icmp eq i32 %{q}_cl, 0"
                )
                pre_c = f"  %{q}_ci = lshr i32 {lv}, {c_sh}\n  %{q}_ci64 = zext i32 %{q}_ci to i64"
                self._emit_guarded_store(f"%{q}_cwr", op.coset_buf, "i8", 1, pre_c, f"%{q}_cbit", f"%{q}_ci64", f"{q}_cst", out)
                lat_off_v = f"%{q}_coff"
            qis_r, recs_r = [], []
            for i, s in ((0, q_sa), (1, q_sb)):
                out.append(
                    f"  %{q}_m0_{i} = fmul fast float {s}, %{q}_inv\n  %{q}_m{i} = fsub fast float %{q}_m0_{i}, {lat_off_v}\n"
                    f"  %{q}_c{i} = call fast float @air.fast_clamp.f32(float %{q}_m{i}, float {hmqm}, float {hqm}) #11\n"
                    f"  %{q}_r{i} = call fast float @air.fast_rint.f32(float %{q}_c{i}) #11\n  %{q}_qi{i} = fptosi float %{q}_r{i} to i32\n"
                    f"  %{q}_rs{i} = fadd fast float %{q}_r{i}, {lat_off_v}\n  %{q}_rec{i} = fmul fast float %{q}_rs{i}, {sc_rec}"
                )
                qis_r.append(f"%{q}_qi{i}"); recs_r.append(f"%{q}_rec{i}")
            is_mealy = ak == MicroAtom.MEALY_RANS_I8
            out.append(
                f"  %{q}_s0 = add i32 {qis_r[0]}, 7\n  %{q}_s1 = add i32 {qis_r[1]}, 7\n"
                f"  %{q}_s0_2 = shl nuw i32 %{q}_s0, 1\n  %{q}_f0a = lshr i32 {_RANS_FPACK_0}, %{q}_s0_2\n  %{q}_f0sh = and i32 %{q}_f0a, 3\n  %{q}_f0 = shl nuw i32 1, %{q}_f0sh\n"
                f"  %{q}_s0_lt8 = icmp ult i32 %{q}_s0, 8\n  %{q}_s0_lo = zext i32 %{q}_s0 to i64\n  %{q}_s0_hi = sub i32 %{q}_s0, 8\n  %{q}_s0_hi64 = zext i32 %{q}_s0_hi to i64\n"
                f"  %{q}_s0_lo5 = mul nuw i64 %{q}_s0_lo, 5\n  %{q}_s0_hi5 = mul nuw i64 %{q}_s0_hi64, 5\n"
                f"  %{q}_c0_lo = lshr i64 {_RANS_CLO_0}, %{q}_s0_lo5\n  %{q}_c0_hi = lshr i64 {_RANS_CHI_0}, %{q}_s0_hi5\n"
                f"  %{q}_c0_64 = select i1 %{q}_s0_lt8, i64 %{q}_c0_lo, i64 %{q}_c0_hi\n  %{q}_c0_32 = trunc i64 %{q}_c0_64 to i32\n  %{q}_rc0 = and i32 %{q}_c0_32, 31"
            )
            if is_mealy:
                out.append(
                    f"  %{q}_neg0 = icmp slt i32 {qis_r[0]}, 0\n"
                    f"  %{q}_fp1 = select i1 %{q}_neg0, i32 {_RANS_FPACK_1}, i32 {_RANS_FPACK_0}\n"
                    f"  %{q}_cl1 = select i1 %{q}_neg0, i64 {_RANS_CLO_1}, i64 {_RANS_CLO_0}\n"
                    f"  %{q}_ch1 = select i1 %{q}_neg0, i64 {_RANS_CHI_1}, i64 {_RANS_CHI_0}"
                )
                fp1_v, cl1_v, ch1_v = f"%{q}_fp1", f"%{q}_cl1", f"%{q}_ch1"
            else:
                fp1_v, cl1_v, ch1_v = str(_RANS_FPACK_0), str(_RANS_CLO_0), str(_RANS_CHI_0)
            out.append(
                f"  %{q}_s1_2 = shl nuw i32 %{q}_s1, 1\n  %{q}_f1a = lshr i32 {fp1_v}, %{q}_s1_2\n  %{q}_f1sh = and i32 %{q}_f1a, 3\n  %{q}_f1 = shl nuw i32 1, %{q}_f1sh\n"
                f"  %{q}_s1_lt8 = icmp ult i32 %{q}_s1, 8\n  %{q}_s1_lo = zext i32 %{q}_s1 to i64\n  %{q}_s1_hi = sub i32 %{q}_s1, 8\n  %{q}_s1_hi64 = zext i32 %{q}_s1_hi to i64\n"
                f"  %{q}_s1_lo5 = mul nuw i64 %{q}_s1_lo, 5\n  %{q}_s1_hi5 = mul nuw i64 %{q}_s1_hi64, 5\n"
                f"  %{q}_c1_lo = lshr i64 {cl1_v}, %{q}_s1_lo5\n  %{q}_c1_hi = lshr i64 {ch1_v}, %{q}_s1_hi5\n"
                f"  %{q}_c1_64 = select i1 %{q}_s1_lt8, i64 %{q}_c1_lo, i64 %{q}_c1_hi\n  %{q}_c1_32 = trunc i64 %{q}_c1_64 to i32\n  %{q}_rc1 = and i32 %{q}_c1_32, 31\n"
                f"  %{q}_f1m = sub i32 %{q}_f1, 1\n  %{q}_x1q = lshr i32 {_RANS_L}, %{q}_f1sh\n  %{q}_x1s = shl nuw i32 %{q}_x1q, 5\n"
                f"  %{q}_x1r = and i32 {_RANS_L}, %{q}_f1m\n  %{q}_x1a = add i32 %{q}_x1s, %{q}_rc1\n  %{q}_x1 = add i32 %{q}_x1a, %{q}_x1r\n"
                f"  %{q}_xmax = shl nuw i32 %{q}_f0, 11\n  %{q}_nrn = icmp uge i32 %{q}_x1, %{q}_xmax\n"
                f"  %{q}_w8 = and i32 %{q}_x1, 255\n  %{q}_w32 = select i1 %{q}_nrn, i32 %{q}_w8, i32 0\n  %{q}_w16 = trunc i32 %{q}_w32 to i16\n"
                f"  %{q}_c16 = select i1 %{q}_nrn, i16 1, i16 0\n  %{q}_x1sh = lshr i32 %{q}_x1, 8\n  %{q}_x1p = select i1 %{q}_nrn, i32 %{q}_x1sh, i32 %{q}_x1\n"
                f"  %{q}_f0m = sub i32 %{q}_f0, 1\n  %{q}_x2q = lshr i32 %{q}_x1p, %{q}_f0sh\n  %{q}_x2s = shl nuw i32 %{q}_x2q, 5\n"
                f"  %{q}_x2r = and i32 %{q}_x1p, %{q}_f0m\n  %{q}_x2a = add i32 %{q}_x2s, %{q}_rc0\n  %{q}_stf = add i32 %{q}_x2a, %{q}_x2r\n"
                f"  %{q}_lv0 = extractelement <32 x i32> <{_RANS_LUT0_IR}>, i32 {lv}"
            )
            p_st = self._ptr_as(op.rans_states_buf, "i32", f"{q}_pst", out)
            p_wd = self._ptr_as(op.out_buf, "i16", f"{q}_pwd", out)
            p_ct = self._ptr_as(op.rans_counts_buf, "i16", f"{q}_pct", out)
            p_lt = self._ptr_as(op.rans_lut_buf, "i32", f"{q}_plt", out)
            out.append(_air_gep_store("i32", f"%{q}_stf", p_st, f"%{p}_lane64", f"%{q}_wst", 4, coherent=self.coherent))
            out.append(_air_gep_store("i16", f"%{q}_w16", p_wd, f"%{p}_lane64", f"%{q}_wwd", 2, coherent=self.coherent))
            out.append(_air_gep_store("i16", f"%{q}_c16", p_ct, f"%{p}_lane64", f"%{q}_wct", 2, coherent=self.coherent))
            out.append(_air_gep_store("i32", f"%{q}_lv0", p_lt, f"%{p}_lane64", f"%{q}_wlt0", 4, coherent=self.coherent))
            if is_mealy:
                out.append(f"  %{q}_lv1 = extractelement <32 x i32> <{_RANS_LUT1_IR}>, i32 {lv}\n  %{q}_l32 = add nuw i64 %{p}_lane64, 32")
                out.append(_air_gep_store("i32", f"%{q}_lv1", p_lt, f"%{q}_l32", f"%{q}_wlt1", 4, coherent=self.coherent))
            return (recs_r[0], recs_r[1])
        if ak in (MicroAtom.LUT16, MicroAtom.LUT_I8):
            bm, _ = self._emit_pair_absmax(sa, sb, q, out, simd_max=True)
            out.append(
                f"  %{q}_nz = fcmp fast ogt float {bm}, {_air_f32_hex(1e-12)}\n  %{q}_bms = select i1 %{q}_nz, float {bm}, float 1.000000e+00\n"
                f"  %{q}_ir0 = fdiv fast float 1.000000e+00, %{q}_bms\n  %{q}_ir = select i1 %{q}_nz, float %{q}_ir0, float 0.000000e+00\n"
                f"  %{q}_sg = select i1 %{q}_nz, float {bm}, float 0.000000e+00\n"
                f"  %{q}_na0 = fmul fast float {sa}, %{q}_ir\n  %{q}_nb0 = fmul fast float {sb}, %{q}_ir"
            )
            sc_rec = self._emit_store_scale_blk64(f"%{q}_sg", op.scale_buf, op.scale_fmt, q, out)
            na_v, nb_v, lat_off_l = f"%{q}_na0", f"%{q}_nb0", "0.000000e+00"
            if op.coset_buf and op.lattice_coset in ("e8", "d8", "d4"):
                c_sh = 2 if op.lattice_coset in ("e8", "d8") else 1
                c_msk = 3 if op.lattice_coset in ("e8", "d8") else 1
                h_c = _air_f32_hex(0.0625)
                # Compare group quantization error at coset 0 vs shifted coset +0.0625.
                mags_l = _SYM_UNIFORM_4_MAG if int(op.lut_entries) == 4 else _SYM_UNIFORM_16_MAG
                mids_l = (_SYM_UNIFORM_4_MID,) if int(op.lut_entries) == 4 else _SYM_UNIFORM_16_MID
                if int(op.lut_entries) != 4:
                    _, r0a_l = _air_sym_lut16_encode(na_v, mags_l, mids_l, f"{q}_c0a", out, sign_mag=False)
                    _, r0b_l = _air_sym_lut16_encode(nb_v, mags_l, mids_l, f"{q}_c0b", out, sign_mag=False)
                    out.append(f"  %{q}_s1a = fsub fast float {na_v}, {h_c}\n  %{q}_s1b = fsub fast float {nb_v}, {h_c}")
                    _, r1a_l = _air_sym_lut16_encode(f"%{q}_s1a", mags_l, mids_l, f"{q}_c1a", out, sign_mag=False)
                    _, r1b_l = _air_sym_lut16_encode(f"%{q}_s1b", mags_l, mids_l, f"{q}_c1b", out, sign_mag=False)
                    out.append(
                        f"  %{q}_d0a = fsub fast float {na_v}, {r0a_l}\n  %{q}_d0b = fsub fast float {nb_v}, {r0b_l}\n"
                        f"  %{q}_e0a = fmul fast float %{q}_d0a, %{q}_d0a\n  %{q}_e0b = fmul fast float %{q}_d0b, %{q}_d0b\n  %{q}_er0 = fadd fast float %{q}_e0a, %{q}_e0b\n"
                        f"  %{q}_d1a = fsub fast float %{q}_s1a, {r1a_l}\n  %{q}_d1b = fsub fast float %{q}_s1b, {r1b_l}\n"
                        f"  %{q}_e1a = fmul fast float %{q}_d1a, %{q}_d1a\n  %{q}_e1b = fmul fast float %{q}_d1b, %{q}_d1b\n  %{q}_er1 = fadd fast float %{q}_e1a, %{q}_e1b"
                    )
                else:
                    out.append(
                        f"  %{q}_s1a = fsub fast float {na_v}, {h_c}\n  %{q}_s1b = fsub fast float {nb_v}, {h_c}\n"
                        f"  %{q}_er0 = fadd fast float 0.000000e+00, 0.000000e+00\n  %{q}_er1 = fadd fast float 1.000000e+00, 0.000000e+00"
                    )
                er0_v, er1_v = f"%{q}_er0", f"%{q}_er1"
                for xm in ((1, 2) if c_sh == 2 else (1,)):
                    out.append(
                        f"  %{q}_x0_{xm} = call fast float @air.simd_shuffle_xor.f32(float {er0_v}, i16 {xm}) #15\n  %{q}_a0_{xm} = fadd fast float {er0_v}, %{q}_x0_{xm}\n"
                        f"  %{q}_x1_{xm} = call fast float @air.simd_shuffle_xor.f32(float {er1_v}, i16 {xm}) #15\n  %{q}_a1_{xm} = fadd fast float {er1_v}, %{q}_x1_{xm}"
                    )
                    er0_v, er1_v = f"%{q}_a0_{xm}", f"%{q}_a1_{xm}"
                out.append(
                    f"  %{q}_cwin = fcmp fast olt float {er1_v}, {er0_v}\n  %{q}_cbit = select i1 %{q}_cwin, i8 1, i8 0\n"
                    f"  %{q}_coff = select i1 %{q}_cwin, float {h_c}, float 0.000000e+00\n"
                    f"  %{q}_na = fsub fast float {na_v}, %{q}_coff\n  %{q}_nb = fsub fast float {nb_v}, %{q}_coff\n"
                    f"  %{q}_cl = and i32 {lv}, {c_msk}\n  %{q}_cwr = icmp eq i32 %{q}_cl, 0"
                )
                pre_c = f"  %{q}_ci = lshr i32 {lv}, {c_sh}\n  %{q}_ci64 = zext i32 %{q}_ci to i64"
                self._emit_guarded_store(f"%{q}_cwr", op.coset_buf, "i8", 1, pre_c, f"%{q}_cbit", f"%{q}_ci64", f"{q}_cst", out)
                na_v, nb_v, lat_off_l = f"%{q}_na", f"%{q}_nb", f"%{q}_coff"
            else:
                out.append(f"  %{q}_na = fadd fast float {na_v}, 0.000000e+00\n  %{q}_nb = fadd fast float {nb_v}, 0.000000e+00")
                na_v, nb_v = f"%{q}_na", f"%{q}_nb"
            if op.lut_entries in (2, 8, 64):
                us, lrs = [], []
                for i, nv in enumerate((na_v, nb_v)):
                    out.append(f"  %{q}_pos{i} = fadd fast float {nv}, 1.000000e+00\n"
                               f"  %{q}_ix{i} = fmul fast float %{q}_pos{i}, {_air_f32_hex((op.lut_entries - 1) / 2)}\n"
                               f"  %{q}_rn{i} = call fast float @air.fast_rint.f32(float %{q}_ix{i}) #11\n"
                               f"  %{q}_u{i} = fptoui float %{q}_rn{i} to i32\n"
                               f"  %{q}_norm{i} = fmul fast float %{q}_rn{i}, {_air_f32_hex(2 / (op.lut_entries - 1))}\n"
                               f"  %{q}_lr{i} = fsub fast float %{q}_norm{i}, 1.000000e+00")
                    us.append(f"%{q}_u{i}"); lrs.append(f"%{q}_lr{i}")
            elif int(op.lut_entries) == 4:
                hmid, h0, h1 = _air_f32_hex(_SYM_UNIFORM_4_MID), _air_f32_hex(_SYM_UNIFORM_4_MAG[0]), _air_f32_hex(_SYM_UNIFORM_4_MAG[1])
                us, lrs = [], []
                for i, nv in ((0, na_v), (1, nb_v)):
                    out.append(
                        f"  %{q}_g4n{i} = fcmp fast olt float {nv}, 0.000000e+00\n  %{q}_g4a{i} = call fast float @air.fast_fabs.f32(float {nv}) #11\n"
                        f"  %{q}_g4h{i} = fcmp fast ogt float %{q}_g4a{i}, {hmid}\n  %{q}_g4in{i} = select i1 %{q}_g4h{i}, i32 0, i32 1\n"
                        f"  %{q}_g4ip{i} = select i1 %{q}_g4h{i}, i32 3, i32 2\n  %{q}_u{i} = select i1 %{q}_g4n{i}, i32 %{q}_g4in{i}, i32 %{q}_g4ip{i}\n"
                        f"  %{q}_g4v{i} = select i1 %{q}_g4h{i}, float {h1}, float {h0}\n  %{q}_g4nv{i} = fneg float %{q}_g4v{i}\n"
                        f"  %{q}_lr{i} = select i1 %{q}_g4n{i}, float %{q}_g4nv{i}, float %{q}_g4v{i}"
                    )
                    us.append(f"%{q}_u{i}"); lrs.append(f"%{q}_lr{i}")
            else:
                ua, lra = _air_sym_lut16_encode(na_v, _SYM_UNIFORM_16_MAG, _SYM_UNIFORM_16_MID, f"{q}_l0", out, sign_mag=False)
                ub, lrb = _air_sym_lut16_encode(nb_v, _SYM_UNIFORM_16_MAG, _SYM_UNIFORM_16_MID, f"{q}_l1", out, sign_mag=False)
                us, lrs = [ua, ub], [lra, lrb]
            self._emit_pack_store(us[0], us[1], op.out_buf, pk, p, q, out, lane_offset=lo_s, stratum_width=w_s)
            out.append(
                f"  %{q}_ls0 = fadd fast float {lrs[0]}, {lat_off_l}\n  %{q}_ls1 = fadd fast float {lrs[1]}, {lat_off_l}\n"
                f"  %{q}_rec0 = fmul fast float %{q}_ls0, {sc_rec}\n  %{q}_rec1 = fmul fast float %{q}_ls1, {sc_rec}"
            )
            return (f"%{q}_rec0", f"%{q}_rec1")
        if ak == MicroAtom.NVFP4:
            if is_compact:
                # Exact arbitrary-(lo_s, w_s) sub-block absmax & scale encoding (supports odd lo_s and coherent=True).
                bm, _ = self._emit_pair_absmax(sa, sb, q, out, simd_max=True)
                out.append(
                    f"  %{q}_gnz = fcmp fast ogt float {bm}, {_air_f32_hex(1e-12)}\n  %{q}_bms = select i1 %{q}_gnz, float {bm}, float 1.000000e+00\n"
                    f"  %{q}_gsc = fmul fast float {bm}, {_air_f32_hex(1.0 / (6.0 * 448.0))}\n"
                    f"  %{q}_inv6g0 = fdiv fast float {_air_f32_hex(448.0)}, %{q}_bms\n  %{q}_inv6g = select i1 %{q}_gnz, float %{q}_inv6g0, float 0.000000e+00"
                )
                n_sub = max(1, (w_s + 15) // 16)
                sb_u8s: list[str] = []
                eff_a, eff_b = "0.000000e+00", "0.000000e+00"
                for si in range(n_sub):
                    s_lo, s_hi = lo_s + si * 16, min(hi_s, lo_s + (si + 1) * 16)
                    out.append(
                        f"  %{q}_nv_ge0_{si} = icmp uge i32 %{p}_lane2, {s_lo}\n  %{q}_nv_lt0_{si} = icmp ult i32 %{p}_lane2, {s_hi}\n  %{q}_nv_in0_{si} = and i1 %{q}_nv_ge0_{si}, %{q}_nv_lt0_{si}\n"
                        f"  %{q}_nv_ge1_{si} = icmp uge i32 %{p}_lane2_1, {s_lo}\n  %{q}_nv_lt1_{si} = icmp ult i32 %{p}_lane2_1, {s_hi}\n  %{q}_nv_in1_{si} = and i1 %{q}_nv_ge1_{si}, %{q}_nv_lt1_{si}\n"
                        f"  %{q}_nv_aa_{si} = select i1 %{q}_nv_in0_{si}, float %{q}_aa, float 0.000000e+00\n"
                        f"  %{q}_nv_ab_{si} = select i1 %{q}_nv_in1_{si}, float %{q}_ab, float 0.000000e+00\n"
                        f"  %{q}_nv_lm_{si} = call fast float @air.fast_fmax.f32(float %{q}_nv_aa_{si}, float %{q}_nv_ab_{si}) #11\n"
                        f"  %{q}_nv_sm_{si} = call fast float @air.simd_max.f32(float %{q}_nv_lm_{si}) #15\n"
                        f"  %{q}_nv_st_{si} = fmul fast float %{q}_nv_sm_{si}, %{q}_inv6g"
                    )
                    u8_s, rec_s = _air_f32_to_e4m3(f"%{q}_nv_st_{si}", f"{q}_sbe_{si}", out)
                    sb_u8s.append(u8_s)
                    out.append(
                        f"  %{q}_nv_ef_{si} = fmul fast float {rec_s}, %{q}_gsc\n"
                        f"  %{q}_nv_ea_{si} = select i1 %{q}_nv_in0_{si}, float %{q}_nv_ef_{si}, float {eff_a}\n"
                        f"  %{q}_nv_eb_{si} = select i1 %{q}_nv_in1_{si}, float %{q}_nv_ef_{si}, float {eff_b}"
                    )
                    eff_a, eff_b = f"%{q}_nv_ea_{si}", f"%{q}_nv_eb_{si}"
                if op.scale_buf or op.row_scale_buf:
                    out.append(f"  %{q}_l0 = icmp eq i32 {lv}, 0\n  br i1 %{q}_l0, label %{q}_nvst, label %{q}_nvdn\n{q}_nvst:")
                    if op.scale_buf:
                        self._store_u8_arr_exact(op.scale_buf, sb_u8s, f"{q}_nvs", out)
                    if op.row_scale_buf:
                        out.append(f"  %{q}_gscu = bitcast float %{q}_gsc to i32\n" + _air_gep_store("i32", f"%{q}_gscu", self._ptr_as(op.row_scale_buf, "i32", f"{q}_nvgp", out), "0", f"%{q}_nvg_p", 4, coherent=self.coherent))
                    out.append(f"  br label %{q}_nvdn\n{q}_nvdn:")
                out.append(
                    f"  %{q}_enza = fcmp fast ogt float {eff_a}, {_air_f32_hex(1e-20)}\n  %{q}_effsa = select i1 %{q}_enza, float {eff_a}, float 1.000000e+00\n"
                    f"  %{q}_iea0 = fdiv fast float 1.000000e+00, %{q}_effsa\n  %{q}_iea = select i1 %{q}_enza, float %{q}_iea0, float 0.000000e+00\n"
                    f"  %{q}_enzb = fcmp fast ogt float {eff_b}, {_air_f32_hex(1e-20)}\n  %{q}_effsb = select i1 %{q}_enzb, float {eff_b}, float 1.000000e+00\n"
                    f"  %{q}_ieb0 = fdiv fast float 1.000000e+00, %{q}_effsb\n  %{q}_ieb = select i1 %{q}_enzb, float %{q}_ieb0, float 0.000000e+00\n"
                    f"  %{q}_na = fmul fast float {sa}, %{q}_iea\n  %{q}_nb = fmul fast float {sb}, %{q}_ieb"
                )
                ua, lra = _air_sym_lut16_encode(f"%{q}_na", _E2M1_MAG, _E2M1_MID, f"{q}_e0", out, sign_mag=True)
                ub, lrb = _air_sym_lut16_encode(f"%{q}_nb", _E2M1_MAG, _E2M1_MID, f"{q}_e1", out, sign_mag=True)
                self._emit_pack_store(ua, ub, op.out_buf, pk, p, q, out, lane_offset=lo_s, stratum_width=w_s)
                out.append(f"  %{q}_rec0 = fmul fast float {lra}, {eff_a}\n  %{q}_rec1 = fmul fast float {lrb}, {eff_b}")
                return (f"%{q}_rec0", f"%{q}_rec1")
            bm, sbm = self._emit_pair_absmax(sa, sb, q, out, simd_max=True, xor_masks=(1, 2, 4))
            out.append(
                f"  %{q}_gnz = fcmp fast ogt float {bm}, {_air_f32_hex(1e-12)}\n  %{q}_bms = select i1 %{q}_gnz, float {bm}, float 1.000000e+00\n"
                f"  %{q}_gsc = fmul fast float {bm}, {_air_f32_hex(1.0 / (6.0 * 448.0))}\n"
                f"  %{q}_inv6g0 = fdiv fast float {_air_f32_hex(448.0)}, %{q}_bms\n  %{q}_inv6g = select i1 %{q}_gnz, float %{q}_inv6g0, float 0.000000e+00\n"
                f"  %{q}_sbt = fmul fast float {sbm}, %{q}_inv6g"
            )
            sb_u8, sb_rec = _air_f32_to_e4m3(f"%{q}_sbt", f"{q}_sbe", out)
            s8 = _air_simd_xor_u16(sb_u8, 8, f"{q}_sb8", out)
            out.append(f"  %{q}_s8s = shl nuw i32 {s8}, 8\n  %{q}_slo16 = or i32 {sb_u8}, %{q}_s8s")
            shi16 = _air_simd_xor_u16(f"%{q}_slo16", 16, f"{q}_sb16", out)
            out.append(
                f"  %{q}_shi32 = shl i32 {shi16}, 16\n  %{q}_sbw32 = or i32 %{q}_slo16, %{q}_shi32\n"
                f"  %{q}_gscu = bitcast float %{q}_gsc to i32\n  %{q}_l0 = icmp eq i32 {lv}, 0\n  br i1 %{q}_l0, label %{q}_nvst, label %{q}_nvdn\n{q}_nvst:"
            )
            for sbuf, sv, stg in ((op.scale_buf, f"%{q}_sbw32", "s"), (op.row_scale_buf, f"%{q}_gscu", "g")):
                if sbuf:
                    out.append(_air_gep_store("i32", sv, self._ptr_as(sbuf, "i32", f"{q}_nv{stg}p", out), "0", f"%{q}_nv{stg}_p", 4, coherent=self.coherent))
            out.append(
                f"  br label %{q}_nvdn\n{q}_nvdn:\n"
                f"  %{q}_eff = fmul fast float {sb_rec}, %{q}_gsc\n  %{q}_enz = fcmp fast ogt float %{q}_eff, {_air_f32_hex(1e-20)}\n"
                f"  %{q}_effs = select i1 %{q}_enz, float %{q}_eff, float 1.000000e+00\n  %{q}_ie0 = fdiv fast float 1.000000e+00, %{q}_effs\n"
                f"  %{q}_ie = select i1 %{q}_enz, float %{q}_ie0, float 0.000000e+00\n"
                f"  %{q}_na = fmul fast float {sa}, %{q}_ie\n  %{q}_nb = fmul fast float {sb}, %{q}_ie"
            )
            ua, lra = _air_sym_lut16_encode(f"%{q}_na", _E2M1_MAG, _E2M1_MID, f"{q}_e0", out, sign_mag=True)
            ub, lrb = _air_sym_lut16_encode(f"%{q}_nb", _E2M1_MAG, _E2M1_MID, f"{q}_e1", out, sign_mag=True)
            self._emit_pack_store(ua, ub, op.out_buf, pk, p, q, out, lane_offset=lo_s, stratum_width=w_s)
            out.append(f"  %{q}_rec0 = fmul fast float {lra}, %{q}_eff\n  %{q}_rec1 = fmul fast float {lrb}, %{q}_eff")
            return (f"%{q}_rec0", f"%{q}_rec1")
        if ak == MicroAtom.MXFP8:
            if is_compact:
                self._emit_pair_absmax(sa, sb, q, out)
                n_sub = max(1, (w_s + 31) // 32)
                e8_vals: list[str] = []
                scf_a, scf_b = "1.000000e+00", "1.000000e+00"
                for si in range(n_sub):
                    s_lo, s_hi = lo_s + si * 32, min(hi_s, lo_s + (si + 1) * 32)
                    out.append(
                        f"  %{q}_mx_ge0_{si} = icmp uge i32 %{p}_lane2, {s_lo}\n  %{q}_mx_lt0_{si} = icmp ult i32 %{p}_lane2, {s_hi}\n  %{q}_mx_in0_{si} = and i1 %{q}_mx_ge0_{si}, %{q}_mx_lt0_{si}\n"
                        f"  %{q}_mx_ge1_{si} = icmp uge i32 %{p}_lane2_1, {s_lo}\n  %{q}_mx_lt1_{si} = icmp ult i32 %{p}_lane2_1, {s_hi}\n  %{q}_mx_in1_{si} = and i1 %{q}_mx_ge1_{si}, %{q}_mx_lt1_{si}\n"
                        f"  %{q}_mx_aa_{si} = select i1 %{q}_mx_in0_{si}, float %{q}_aa, float 0.000000e+00\n"
                        f"  %{q}_mx_ab_{si} = select i1 %{q}_mx_in1_{si}, float %{q}_ab, float 0.000000e+00\n"
                        f"  %{q}_mx_lm_{si} = call fast float @air.fast_fmax.f32(float %{q}_mx_aa_{si}, float %{q}_mx_ab_{si}) #11\n"
                        f"  %{q}_mx_sm_{si} = call fast float @air.simd_max.f32(float %{q}_mx_lm_{si}) #15\n"
                        f"  %{q}_mx_nz_{si} = fcmp fast ogt float %{q}_mx_sm_{si}, {_air_f32_hex(1e-20)}\n"
                        f"  %{q}_mx_tg_{si} = fmul fast float %{q}_mx_sm_{si}, {_air_f32_hex(1.0 / 448.0)}\n"
                        f"  %{q}_mx_tb_{si} = bitcast float %{q}_mx_tg_{si} to i32\n  %{q}_mx_tr_{si} = add i32 %{q}_mx_tb_{si}, 8388607\n"
                        f"  %{q}_mx_e0_{si} = lshr i32 %{q}_mx_tr_{si}, 23\n  %{q}_mx_e1_{si} = and i32 %{q}_mx_e0_{si}, 255\n"
                        f"  %{q}_mx_e2_{si} = icmp ult i32 %{q}_mx_e1_{si}, 1\n  %{q}_mx_e3_{si} = select i1 %{q}_mx_e2_{si}, i32 1, i32 %{q}_mx_e1_{si}\n"
                        f"  %{q}_mx_e4_{si} = icmp ugt i32 %{q}_mx_e3_{si}, 254\n  %{q}_mx_e5_{si} = select i1 %{q}_mx_e4_{si}, i32 254, i32 %{q}_mx_e3_{si}\n"
                        f"  %{q}_mx_e8_{si} = select i1 %{q}_mx_nz_{si}, i32 %{q}_mx_e5_{si}, i32 127\n"
                        f"  %{q}_mx_sl_{si} = shl i32 %{q}_mx_e8_{si}, 23\n  %{q}_mx_sf_{si} = bitcast i32 %{q}_mx_sl_{si} to float\n"
                        f"  %{q}_mx_sa_{si} = select i1 %{q}_mx_in0_{si}, float %{q}_mx_sf_{si}, float {scf_a}\n"
                        f"  %{q}_mx_sb_{si} = select i1 %{q}_mx_in1_{si}, float %{q}_mx_sf_{si}, float {scf_b}"
                    )
                    e8_vals.append(f"%{q}_mx_e8_{si}")
                    scf_a, scf_b = f"%{q}_mx_sa_{si}", f"%{q}_mx_sb_{si}"
                if op.scale_buf:
                    out.append(f"  %{q}_l0 = icmp eq i32 {lv}, 0\n  br i1 %{q}_l0, label %{q}_mxst, label %{q}_mxdn\n{q}_mxst:")
                    self._store_u8_arr_exact(op.scale_buf, e8_vals, f"{q}_mxs", out)
                    out.append(f"  br label %{q}_mxdn\n{q}_mxdn:")
                out.append(
                    f"  %{q}_iea = fdiv fast float 1.000000e+00, {scf_a}\n  %{q}_ieb = fdiv fast float 1.000000e+00, {scf_b}\n"
                    f"  %{q}_na = fmul fast float {sa}, %{q}_iea\n  %{q}_nb = fmul fast float {sb}, %{q}_ieb"
                )
                ua, lra = _air_f32_to_e4m3(f"%{q}_na", f"{q}_m0", out)
                ub, lrb = _air_f32_to_e4m3(f"%{q}_nb", f"{q}_m1", out)
                self._emit_pack_store(ua, ub, op.out_buf, pk, p, q, out, lane_offset=lo_s, stratum_width=w_s)
                out.append(f"  %{q}_rec0 = fmul fast float {lra}, {scf_a}\n  %{q}_rec1 = fmul fast float {lrb}, {scf_b}")
                return (f"%{q}_rec0", f"%{q}_rec1")
            _, sbm = self._emit_pair_absmax(sa, sb, q, out, xor_masks=(1, 2, 4, 8))
            out.append(
                f"  %{q}_nz = fcmp fast ogt float {sbm}, {_air_f32_hex(1e-20)}\n  %{q}_tgt = fmul fast float {sbm}, {_air_f32_hex(1.0 / 448.0)}\n"
                f"  %{q}_tb = bitcast float %{q}_tgt to i32\n  %{q}_tr = add i32 %{q}_tb, 8388607\n  %{q}_e0 = lshr i32 %{q}_tr, 23\n  %{q}_e1 = and i32 %{q}_e0, 255\n"
                f"  %{q}_e2 = icmp ult i32 %{q}_e1, 1\n  %{q}_e3 = select i1 %{q}_e2, i32 1, i32 %{q}_e1\n  %{q}_e4 = icmp ugt i32 %{q}_e3, 254\n"
                f"  %{q}_e5 = select i1 %{q}_e4, i32 254, i32 %{q}_e3\n  %{q}_e8m0 = select i1 %{q}_nz, i32 %{q}_e5, i32 127\n"
                f"  %{q}_esl = shl i32 %{q}_e8m0, 23\n  %{q}_scf = bitcast i32 %{q}_esl to float\n  %{q}_ie = fdiv fast float 1.000000e+00, %{q}_scf\n"
                f"  %{q}_na = fmul fast float {sa}, %{q}_ie\n  %{q}_nb = fmul fast float {sb}, %{q}_ie"
            )
            if op.scale_buf:
                e16 = _air_simd_xor_u16(f"%{q}_e8m0", 16, f"{q}_mx16", out)
                out.append(f"  %{q}_l0 = icmp eq i32 {lv}, 0")
                pre = f"  %{q}_eh = shl nuw i32 {e16}, 8\n  %{q}_ew = or i32 %{q}_e8m0, %{q}_eh\n  %{q}_ew16 = trunc i32 %{q}_ew to i16"
                self._emit_guarded_store(f"%{q}_l0", op.scale_buf, "i16", 2, pre, f"%{q}_ew16", "0", f"{q}_mx", out)
            ua, lra = _air_f32_to_e4m3(f"%{q}_na", f"{q}_m0", out)
            ub, lrb = _air_f32_to_e4m3(f"%{q}_nb", f"{q}_m1", out)
            self._emit_pack_store(ua, ub, op.out_buf, pk, p, q, out, lane_offset=lo_s, stratum_width=w_s)
            out.append(f"  %{q}_rec0 = fmul fast float {lra}, %{q}_scf\n  %{q}_rec1 = fmul fast float {lrb}, %{q}_scf")
            return (f"%{q}_rec0", f"%{q}_rec1")
        if ak == MicroAtom.BF16 or pk == Packing.U16:
            u0, r0 = _air_f32_to_bf16_rn(sa, f"{q}_b0", out)
            u1, r1 = _air_f32_to_bf16_rn(sb, f"{q}_b1", out)
            self._emit_pack_store(u0, u1, op.out_buf, "u16", p, q, out, lane_offset=lo_s, stratum_width=w_s)
            return (r0, r1)
        out.append(f"  %{q}_bc0 = bitcast float {sa} to i32\n  %{q}_bc1 = bitcast float {sb} to i32")
        self._emit_pack_store(f"%{q}_bc0", f"%{q}_bc1", op.out_buf, "u32", p, q, out, lane_offset=lo_s, stratum_width=w_s)
        return src


# 4. SM120 FFMA-vs-IMAD Cost Model, SWAR <2.25bpw->mr2x2 Bridge & Thin SM120 CUDA Backend
SM120_FP32_ONLY_LANES: float = 64.0
SM120_SHARED_FP32_INT_LANES: float = 64.0
SM120_TOTAL_ALU_LANES: float = SM120_FP32_ONLY_LANES + SM120_SHARED_FP32_INT_LANES


class CudaAluMode(StrEnum):
    """SM 120 narrow-integer arithmetic pipe lowering mode."""
    FFMA_MANTISSA = "ffma_mantissa"
    IMAD_NATIVE = "imad_native"
    INTERLEAVED = "interleaved"


@dataclass(frozen=True)
class CudaAluChainProfile:
    """Analytical profile of a narrow-integer dependency chain for SM 120 ALU pipe selection."""
    chain_len: int
    num_independent_streams: int = 1
    max_operand_bits: int = 16
    boundary_bitops: int = 0
    splice_strip_ops: int = 2
    has_exact_mantissa_const: bool = True
    needs_signed: bool = False
    existing_fp32_ops: int = 0
    existing_int_ops: int = 0


@dataclass(frozen=True)
class CudaAluCostDecision:
    """Result of SM 120 dual-pipe (64 FP32-only + 64 shared FP32/IMAD) ALU cost model."""
    mode: CudaAluMode
    cycles_ffma: float
    cycles_imad: float
    cycles_interleaved: float
    ffma_streams: int
    imad_streams: int
    reason: str


def _sm120_dual_pipe_cycles(n_fp32: float, n_int32: float) -> float:
    return max(n_int32 / SM120_SHARED_FP32_INT_LANES, (n_fp32 + n_int32) / SM120_TOTAL_ALU_LANES)


def select_cuda_alu_mode(
    profile: CudaAluChainProfile,
    *,
    policy: CudaAluMode | str = "auto",
) -> CudaAluCostDecision:
    """Select SM 120 ALU lowering mode: pure mantissa-form FFMA, native IMAD, or interleaved FFMA+IMAD.

    SM 120 exposes 128 ALU lanes/SM: 64 FP32-only + 64 shared FP32/IMAD.
    Mantissa-form FFMA (`0x4B000000 | x` unsigned, `0x4B400000 + x` signed) moves chained
    narrow (`<= 24-bit` unsigned / `<= 23-bit` signed) integer ops onto the 128-wide FP32 pool
    while paying `splice_strip_ops` INT32 ops only at chain boundaries.
    """
    streams = max(1, int(profile.num_independent_streams))
    chain = max(0, int(profile.chain_len))
    bnd = max(0, int(profile.boundary_bitops))
    c_ss = max(0, int(profile.splice_strip_ops))
    f0 = float(max(0, int(profile.existing_fp32_ops)))
    i0 = float(max(0, int(profile.existing_int_ops)))
    max_bits = 23 if profile.needs_signed else 24
    ffma_legal = bool(profile.has_exact_mantissa_const) and (int(profile.max_operand_bits) <= max_bits) and (chain > 0)

    ni_imad = i0 + float(streams * (bnd + chain))
    nf_imad = f0
    cyc_imad = _sm120_dual_pipe_cycles(nf_imad, ni_imad)
    ops_imad = nf_imad + ni_imad

    if ffma_legal:
        ni_ffma = i0 + float(streams * (bnd + c_ss))
        nf_ffma = f0 + float(streams * chain)
        cyc_ffma = _sm120_dual_pipe_cycles(nf_ffma, ni_ffma)
        ops_ffma = nf_ffma + ni_ffma
    else:
        cyc_ffma = math.inf
        ops_ffma = math.inf

    cyc_inter = math.inf
    ops_inter = math.inf
    best_k = 0
    if ffma_legal and streams >= 2:
        for k_f in range(1, streams):
            k_i = streams - k_f
            ni_k = i0 + float(streams * bnd + k_f * c_ss + k_i * chain)
            nf_k = f0 + float(k_f * chain)
            ck = _sm120_dual_pipe_cycles(nf_k, ni_k)
            ok = nf_k + ni_k
            if (ck < cyc_inter - 1e-12) or (abs(ck - cyc_inter) <= 1e-12 and ok < ops_inter):
                cyc_inter, ops_inter, best_k = ck, ok, k_f

    pol = str(policy).strip().lower()
    if pol != "auto":
        req = CudaAluMode(pol)
        if req == CudaAluMode.IMAD_NATIVE:
            return CudaAluCostDecision(req, cyc_ffma, cyc_imad, cyc_inter, 0, streams, "explicit_policy:imad_native")
        if req == CudaAluMode.FFMA_MANTISSA:
            if not ffma_legal:
                raise ValueError(f"Requested FFMA_MANTISSA is illegal for profile={profile!r} (max_bits={max_bits})")
            return CudaAluCostDecision(req, cyc_ffma, cyc_imad, cyc_inter, streams, 0, "explicit_policy:ffma_mantissa")
        if req == CudaAluMode.INTERLEAVED:
            if not ffma_legal or streams < 2:
                raise ValueError(f"Requested INTERLEAVED requires ffma_legal and num_independent_streams >= 2, got profile={profile!r}")
            kf = best_k if best_k > 0 else max(1, streams // 2)
            return CudaAluCostDecision(req, cyc_ffma, cyc_imad, cyc_inter, kf, streams - kf, "explicit_policy:interleaved")
        raise NotImplementedError(f"TODO: unsupported CudaAluMode policy={policy!r}")

    if not ffma_legal:
        return CudaAluCostDecision(CudaAluMode.IMAD_NATIVE, cyc_ffma, cyc_imad, cyc_inter, 0, streams, "imad_required_wide_or_non_exact")

    candidates: list[tuple[float, float, int, CudaAluMode, int, int, str]] = [
        (cyc_imad, ops_imad, 0, CudaAluMode.IMAD_NATIVE, 0, streams, f"imad_wins(L={chain},B={bnd},S={streams})"),
        (cyc_ffma, ops_ffma, 2, CudaAluMode.FFMA_MANTISSA, streams, 0, f"ffma_mantissa_wins(L={chain},B={bnd},S={streams})"),
    ]
    if best_k > 0:
        candidates.append((cyc_inter, ops_inter, 1, CudaAluMode.INTERLEAVED, best_k, streams - best_k, f"interleaved_saturates_128(k_ffma={best_k},k_imad={streams - best_k})"))
    # Primary: minimum SM 120 dual-pipe cycles; secondary (exact tie within 1e-9): minimum total dynamic ops.
    best = min(candidates, key=lambda c: (round(c[0], 9), c[1], c[2]))
    return CudaAluCostDecision(best[3], cyc_ffma, cyc_imad, cyc_inter, best[4], best[5], best[6])


def _f32_hex_u32(val: float) -> str:
    bits = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    return f"__uint_as_float(0x{bits:08X}u)"


@lru_cache(maxsize=512)
def _barrett_div_params(divisor: int, max_val: int) -> tuple[int, int, str, str, bool]:
    """Return exact Barrett floor-division constants ``(mul, shift, a_hex, c_hex, ffma_exact)`` for ``0 <= x <= max_val``."""
    d = int(divisor)
    mv = max(1, int(max_val))
    if d < 2:
        raise ValueError(f"Barrett divisor must be >= 2, got {d}")
    max_q = mv // d
    for sh in range(1, 32):
        pow2 = 1 << sh
        m = (pow2 + d - 1) // d
        rem = m * d - pow2
        if (max_q + 1) * rem < m and (m * mv) < (1 << 32):
            ffma_ok = (mv < (1 << 23)) and (sh <= 23) and (m < (1 << 23)) and ((pow2 - m) < (1 << 23))
            if ffma_ok:
                a_val = math.ldexp(float(m), -sh)
                c_val = math.ldexp(float(pow2 - m), 23 - sh)
                # Verify IEEE-754 exact representability of both compile-time constants.
                a_f32 = struct.unpack("<f", struct.pack("<f", a_val))[0]
                c_f32 = struct.unpack("<f", struct.pack("<f", c_val))[0]
                ffma_ok = (a_f32 == a_val) and (c_f32 == c_val)
                return (m, sh, _f32_hex_u32(a_val), _f32_hex_u32(c_val), ffma_ok)
            return (m, sh, "0.0f", "0.0f", False)
    raise ValueError(f"No 32-bit exact Barrett reciprocal for divisor={d}, max_val={mv}")


def _build_trit5_lut_u32() -> tuple[int, ...]:
    """243-entry LUT mapping 5-trit byte ``b in [0, 242]`` to ``t0 | (t1<<8) | (t2<<16) | (t3<<24) | (t4<<28)`` (``t_i = w_i + 1 in {0,1,2}``)."""
    tbl: list[int] = []
    for b in range(243):
        v = b
        t0 = v % 3; v //= 3
        t1 = v % 3; v //= 3
        t2 = v % 3; v //= 3
        t3 = v % 3; v //= 3
        t4 = v % 3
        tbl.append(t0 | (t1 << 8) | (t2 << 16) | (t3 << 24) | (t4 << 28))
    return tuple(tbl)


TRIT5_LUT_U32: tuple[int, ...] = _build_trit5_lut_u32()


def _build_trit5_i8x5_mul16_lut_u32() -> tuple[int, ...]:
    """243-entry SM120 shared-memory LUT packing 5 signed ``{-16, 0, +16}`` trits into one ``u32`` (`972 B`).

    Low 4 bytes hold ``(w0, w1, w2, w3)`` with bits ``0..3`` zero; bits ``0..3`` hold ``(w4 >> 4) & 0xF``.
    Unpack: ``lo = e & 0xFFFFFFF0u`` (4 signed ``int8_t``), ``hi = (e << 4) & 0xF0u`` (5th signed ``int8_t``).
    """
    tbl: list[int] = []
    for b in range(243):
        v = b
        ws = []
        for _ in range(5):
            t = (v % 3) - 1
            v //= 3
            ws.append((t * 16) & 0xFF)
        tbl.append(ws[0] | (ws[1] << 8) | (ws[2] << 16) | (ws[3] << 24) | ((ws[4] >> 4) & 0x0F))
    return tuple(tbl)


TRIT5_I8X5_MUL16_LUT_U32: tuple[int, ...] = _build_trit5_i8x5_mul16_lut_u32()


def pack_trit5_bytes(trits: Sequence[int]) -> bytes:
    """Pack signed ternary weights ``w_i in {-1, 0, +1}`` at 5 trits/byte (1.60 bpw asymptotic, 13 B per 64 elems)."""
    out = bytearray()
    n = len(trits)
    for i in range(0, n, 5):
        acc = 0
        mul = 1
        for j in range(5):
            w = int(trits[i + j]) if (i + j) < n else 0
            if w not in (-1, 0, 1):
                raise ValueError(f"pack_trit5_bytes expects ternary values in {{-1, 0, +1}}, got {w}")
            acc += (w + 1) * mul
            mul *= 3
        out.append(acc)
    return bytes(out)


def unpack_trit5_bytes(data: bytes | bytearray, n_elems: int) -> tuple[int, ...]:
    """Unpack 5-trit-per-byte payload back to signed ternary weights ``{-1, 0, +1}``."""
    res: list[int] = []
    for b in data:
        if len(res) >= n_elems:
            break
        if b >= 243:
            raise ValueError(f"Invalid 5-trit byte {b} >= 243")
        v = int(b)
        for _ in range(5):
            if len(res) >= n_elems:
                break
            res.append((v % 3) - 1)
            v //= 3
    if len(res) < n_elems:
        raise ValueError(f"Truncated 5-trit buffer: decoded {len(res)} < {n_elems}")
    return tuple(res)


def make_bitplane_ternary_codec(
    *,
    scale_fmt: ScaleFmt = ScaleFmt.BLK64_FP16,
    sparse_k: int = 0,
    use_fwht64: bool = False,
    rad_sign_mask: int | None = None,
    base_w: int = 16,
) -> CodecExpr:
    """Build a canonical model-agnostic zero-LUT bitplane-ternary ``CodecExpr`` (``storage_packing='bitplane2'``)."""
    k_sp = int(sparse_k)
    if k_sp < 0 or k_sp > 8:
        raise ValueError(f"make_bitplane_ternary_codec requires 0 <= sparse_k <= 8, got {sparse_k}")
    from .basis_gauge_types import OrthoBasis
    from .codec_algebra import ATOM_INT2, ATOM_INT8

    bulk: CodecExpr = MixedRadixPack(
        ATOM_INT2,
        row_pack=1,
        col_pack=2,
        base_a=1,
        base_w=int(base_w),
        k_window=64,
        q_a_max=1,
        q_w_max=1,
        carry_free_mma=True,
        scale_fmt=scale_fmt,
        storage_packing="bitplane2",
    )
    core: CodecExpr = (
        SparseOutlierSplit(k_outliers=k_sp, block_size=64, outlier=ATOM_INT8, bulk=bulk)
        if k_sp > 0
        else bulk
    )
    if use_fwht64:
        basis = (
            RAD_FWHT64_BASIS
            if rad_sign_mask is None
            else OrthoBasis(
                kind=OrthoKind.RADEMACHER_FWHT,
                axis=-1,
                block_size=64,
                block_origin=0,
                rad_sign_mask=int(rad_sign_mask) & _MASK64,
                norm_factor=RAD_FWHT64_BASIS.norm_factor,
            )
        )
        return OrthoWrap(basis, core)
    return core


def pack_bitplane2_bytes(trits: Sequence[int]) -> bytes:
    """Pack 64-weight blocks of signed ternary values ``w_i in {-1, 0, +1}`` into interleaved ``[pos_u64, neg_u64]`` (16 B/block)."""
    n = len(trits)
    if n <= 0 or (n % 64) != 0:
        raise ValueError(f"pack_bitplane2_bytes requires non-empty multiple-of-64 length, got {n}")
    out = bytearray()
    for blk in range(0, n, 64):
        pos_mask = 0
        neg_mask = 0
        for j in range(64):
            w = int(trits[blk + j])
            if w == 1:
                pos_mask |= (1 << j)
            elif w == -1:
                neg_mask |= (1 << j)
            elif w != 0:
                raise ValueError(f"pack_bitplane2_bytes expects ternary values in {{-1, 0, +1}}, got {w}")
        out.extend(struct.pack("<QQ", pos_mask, neg_mask))
    return bytes(out)


def unpack_bitplane2_bytes(data: bytes | bytearray, n_elems: int) -> tuple[int, ...]:
    """Unpack interleaved ``[pos_u64, neg_u64]`` (16 B per 64 weights) back to signed ternary ``{-1, 0, +1}``."""
    n = int(n_elems)
    if n <= 0 or (n % 64) != 0:
        raise ValueError(f"unpack_bitplane2_bytes requires positive multiple-of-64 n_elems, got {n_elems}")
    nb = n // 64
    if len(data) < nb * 16:
        raise ValueError(f"Truncated bitplane2 buffer: got {len(data)} bytes < required {nb * 16}")
    res: list[int] = []
    for b in range(nb):
        pos_mask, neg_mask = struct.unpack_from("<QQ", data, b * 16)
        if (pos_mask & neg_mask) != 0:
            raise ValueError(f"Invalid bitplane2 block {b}: pos_mask & neg_mask != 0 (0x{pos_mask & neg_mask:016X})")
        for j in range(64):
            p = (pos_mask >> j) & 1
            m = (neg_mask >> j) & 1
            res.append(1 if p else (-1 if m else 0))
    return tuple(res)


def make_tq1_0_codec(
    *,
    scale_fmt: ScaleFmt = ScaleFmt.BLK64_FP16,
    sparse_k: int = 0,
    use_fwht64: bool = False,
    rad_sign_mask: int | None = None,
    base_w: int = 16,
) -> CodecExpr:
    """Build a canonical model-agnostic zero-LUT ``TQ1_0`` packed 5-trit/byte ``CodecExpr`` (``storage_packing='tq1_0'``)."""
    k_sp = int(sparse_k)
    if k_sp < 0 or k_sp > 8:
        raise ValueError(f"make_tq1_0_codec requires 0 <= sparse_k <= 8, got {sparse_k}")
    from .basis_gauge_types import OrthoBasis
    from .codec_algebra import ATOM_INT2, ATOM_INT8

    bulk: CodecExpr = MixedRadixPack(
        ATOM_INT2,
        row_pack=1,
        col_pack=2,
        base_a=1,
        base_w=int(base_w),
        k_window=64,
        q_a_max=1,
        q_w_max=1,
        carry_free_mma=True,
        scale_fmt=scale_fmt,
        storage_packing="tq1_0",
    )
    core: CodecExpr = (
        SparseOutlierSplit(k_outliers=k_sp, block_size=64, outlier=ATOM_INT8, bulk=bulk)
        if k_sp > 0
        else bulk
    )
    if use_fwht64:
        basis = (
            RAD_FWHT64_BASIS
            if rad_sign_mask is None
            else OrthoBasis(
                kind=OrthoKind.RADEMACHER_FWHT,
                axis=-1,
                block_size=64,
                block_origin=0,
                rad_sign_mask=int(rad_sign_mask) & _MASK64,
                norm_factor=RAD_FWHT64_BASIS.norm_factor,
            )
        )
        return OrthoWrap(basis, core)
    return core


def pack_tq1_0_bytes(trits: Sequence[int]) -> bytes:
    """Pack signed ternary weights ``w_i in {-1, 0, +1}`` at 5 trits/byte via ``TQ1_0`` bijection ``(q*256+242)//243``."""
    out = bytearray()
    n = len(trits)
    for i in range(0, n, 5):
        q = 0
        for j in range(5):
            w = int(trits[i + j]) if (i + j) < n else 0
            if w not in (-1, 0, 1):
                raise ValueError(f"pack_tq1_0_bytes expects ternary values in {{-1, 0, +1}}, got {w}")
            q = q * 3 + (w + 1)
        out.append((q * 256 + 242) // 243)
    return bytes(out)


def unpack_tq1_0_bytes(data: bytes | bytearray, n_elems: int) -> tuple[int, ...]:
    """Unpack ``TQ1_0`` packed 5-trit/byte payload back to signed ternary ``{-1, 0, +1}`` via ``(x * 3) >> 8``."""
    res: list[int] = []
    for b in data:
        if len(res) >= n_elems:
            break
        x = int(b) & 0xFF
        for _ in range(5):
            if len(res) >= n_elems:
                break
            x *= 3
            res.append((x >> 8) - 1)
            x &= 0xFF
    if len(res) < n_elems:
        raise ValueError(f"Truncated tq1_0 buffer: decoded {len(res)} < {n_elems}")
    return tuple(res)


@lru_cache(maxsize=64)
def build_swar_tans_table(
    freqs: tuple[int, int, int] = (8, 16, 8),
    state_bits: int = 5,
) -> tuple[tuple[int, ...], tuple[tuple[int, ...], ...]]:
    """Build exact Duda tANS decode LUT (``sym | (nbits<<8) | (next_base<<16)``) and encode slot table for ternary ``{-1,0,+1}``."""
    r_bits = int(state_bits)
    if r_bits < 4 or r_bits > 6:
        raise ValueError(f"SWAR-tANS state_bits must be in [4, 6], got {r_bits}")
    L = 1 << r_bits
    if len(freqs) != 3 or any(int(f) <= 0 for f in freqs) or sum(int(f) for f in freqs) != L:
        raise ValueError(f"SWAR-tANS ternary freqs must be 3 positive ints summing to {L}, got {freqs}")
    step = (L >> 1) + (L >> 3) + 3
    mask = L - 1
    slot_sym = [-1] * L
    pos = 0
    for s, f in enumerate(freqs):
        for _ in range(int(f)):
            while slot_sym[pos] != -1:
                pos = (pos + 1) & mask
            slot_sym[pos] = s
            pos = (pos + step) & mask
    occ = [0, 0, 0]
    lut = [0] * L
    slots_by_sym: list[list[int]] = [[0] * int(f) for f in freqs]
    for y in range(L):
        s = slot_sym[y]
        k = occ[s]
        occ[s] = k + 1
        slots_by_sym[s][k] = y
        z = int(freqs[s]) + k
        nbits = max(0, (r_bits + 1) - z.bit_length())
        next_base = z << nbits
        if not (L <= next_base < 2 * L):
            raise AssertionError(f"tANS next_base={next_base} out of [{L}, {2 * L - 1}]")
        lut[y] = (s & 0xFF) | ((nbits & 0xFF) << 8) | ((next_base & 0xFF) << 16)
    return tuple(lut), tuple(tuple(v) for v in slots_by_sym)


def pack_swar_tans_block(
    trits: Sequence[int],
    *,
    freqs: tuple[int, int, int] = (8, 16, 8),
    state_bits: int = 5,
    words_per_stream: int = 1,
) -> tuple[int, tuple[int, ...], tuple[int, ...]]:
    """Encode 64 signed ternary weights into 4-way interleaved SWAR-tANS ``(init_state4_u32, stream_words, tans_lut)``."""
    n = len(trits)
    if n <= 0 or (n % 4) != 0:
        raise ValueError(f"pack_swar_tans_block requires non-empty multiple-of-4 length, got {n}")
    L = 1 << int(state_bits)
    lut, slots_by_sym = build_swar_tans_table(freqs, state_bits)
    wps = max(1, int(words_per_stream))
    max_bits = 32 * wps
    init_states: list[int] = []
    words_out: list[int] = []
    for lane4 in range(4):
        syms = []
        for idx in range(lane4, n, 4):
            w = int(trits[idx])
            if w not in (-1, 0, 1):
                raise ValueError(f"pack_swar_tans_block expects ternary values in {{-1, 0, +1}}, got {w}")
            syms.append(w + 1)
        x = L
        emitted: list[tuple[int, int]] = []
        for s in reversed(syms):
            f_s = int(freqs[s])
            nb = 0
            while (x >> nb) >= 2 * f_s:
                nb += 1
            z = x >> nb
            if not (f_s <= z < 2 * f_s):
                raise AssertionError(f"tANS encode z={z} out of [{f_s}, {2 * f_s - 1}]")
            emitted.append((x & ((1 << nb) - 1), nb))
            x = L + slots_by_sym[s][z - f_s]
        init_states.append(x)
        bitbuf = 0
        bitpos = 0
        for bits_val, nb in reversed(emitted):
            if bitpos + nb > max_bits:
                raise ValueError(f"SWAR-tANS stream {lane4} needs {bitpos + nb} bits > words_per_stream*32={max_bits}; increase words_per_stream")
            bitbuf |= (bits_val << bitpos)
            bitpos += nb
        for wi in range(wps):
            words_out.append((bitbuf >> (32 * wi)) & 0xFFFFFFFF)
    state4 = (init_states[0] & 0xFF) | ((init_states[1] & 0xFF) << 8) | ((init_states[2] & 0xFF) << 16) | ((init_states[3] & 0xFF) << 24)
    return state4, tuple(words_out), lut


def unpack_swar_tans_block(
    state4: int,
    stream_words: Sequence[int],
    tans_lut: Sequence[int],
    n_elems: int,
    *,
    state_bits: int = 5,
    words_per_stream: int = 1,
) -> tuple[int, ...]:
    """Exact Python reference inverse of ``pack_swar_tans_block`` matching GPU barrel-shift SWAR-tANS bit-for-bit."""
    mask = (1 << int(state_bits)) - 1
    wps = max(1, int(words_per_stream))
    sts = [(int(state4) >> (8 * j)) & 0xFF for j in range(4)]
    bpos = [0, 0, 0, 0]
    res = [0] * n_elems
    for step in range(n_elems // 4):
        for j in range(4):
            e = int(tans_lut[sts[j] & mask])
            sym = e & 0xFF
            nb = (e >> 8) & 0xFF
            base = (e >> 16) & 0xFF
            bp = bpos[j]
            w_idx = bp >> 5
            b_off = bp & 31
            w_lo = int(stream_words[j * wps + w_idx]) if w_idx < wps else 0
            w_hi = int(stream_words[j * wps + w_idx + 1]) if (w_idx + 1) < wps else 0
            raw = ((w_lo >> b_off) | (w_hi << (32 - b_off))) if b_off else w_lo
            refill = raw & ((1 << nb) - 1)
            sts[j] = base + refill
            bpos[j] = bp + nb
            res[step * 4 + j] = sym - 1
    return tuple(res)


def _emit_swar_mr2x2_pack_stmts(u0_expr: str, u1_expr: str, dst_var: str, base_w: int, q: str, indent: str = "    ") -> list[str]:
    """Emit carry-free 4x int8 SWAR mr2x2 packing: ``dst[j] = (u0[j]-1) + base_w * (u1[j]-1)`` in 4 ALU ops, zero cross-byte carry."""
    bw = int(base_w)
    if bw < 3 or bw > 64:
        raise ValueError(f"Carry-free SWAR mr2x2 requires 3 <= base_w <= 64, got {bw}")
    bias = 1 + bw
    neg_bias = (256 - bias) & 0xFF
    b_lo = (neg_bias & 0x7F) * 0x01010101
    if (bw & (bw - 1)) == 0:
        sh = bw.bit_length() - 1
        comb = f"({u0_expr}) + (({u1_expr}) << {sh}u)"
    else:
        comb = f"({u0_expr}) + ({u1_expr}) * {bw}u"
    return [
        f"{indent}const uint32_t {q}_a = {comb};",
        f"{indent}const uint32_t {q}_slo = ({q}_a & 0x7F7F7F7Fu) + 0x{b_lo:08X}u;",
        f"{indent}const uint32_t {dst_var} = {q}_slo ^ ((~{q}_a) & 0x80808080u);",
    ]


def _emit_trit5_byte_arith_stmts(byte_expr: str, lo_var: str, t4_var: str, q: str, mode: CudaAluMode, indent: str = "    ") -> list[str]:
    """Emit zero-LUT 5-trit-per-byte unpack via exact Barrett /3 in either mantissa-form FFMA or native IMAD."""
    m3, sh3, a3_hex, c3_hex, _ = _barrett_div_params(3, 242)
    if mode == CudaAluMode.FFMA_MANTISSA:
        return [
            f"{indent}const float {q}_q0 = __uint_as_float(0x4B000000u | (({byte_expr}) & 0xFFu));",
            f"{indent}const float {q}_q1 = __fmaf_rd({q}_q0, {a3_hex}, {c3_hex});",
            f"{indent}const float {q}_q2 = __fmaf_rd({q}_q1, {a3_hex}, {c3_hex});",
            f"{indent}const float {q}_q3 = __fmaf_rd({q}_q2, {a3_hex}, {c3_hex});",
            f"{indent}const float {q}_q4 = __fmaf_rd({q}_q3, {a3_hex}, {c3_hex});",
            f"{indent}const uint32_t {q}_u01 = __byte_perm(__float_as_uint({q}_q0), __float_as_uint({q}_q1), 0x0040u);",
            f"{indent}const uint32_t {q}_u23 = __byte_perm(__float_as_uint({q}_q2), __float_as_uint({q}_q3), 0x0040u);",
            f"{indent}const uint32_t {q}_q0123 = __byte_perm({q}_u01, {q}_u23, 0x5410u);",
            f"{indent}const uint32_t {t4_var} = __float_as_uint({q}_q4) & 3u;",
            f"{indent}const uint32_t {q}_q1234 = __byte_perm({q}_q0123, {t4_var}, 0x4321u);",
            f"{indent}const uint32_t {lo_var} = {q}_q0123 - 3u * {q}_q1234;",
        ]
    return [
        f"{indent}const uint32_t {q}_q0 = ({byte_expr}) & 0xFFu;",
        f"{indent}const uint32_t {q}_q1 = ({q}_q0 * {m3}u) >> {sh3}u;",
        f"{indent}const uint32_t {q}_q2 = ({q}_q1 * {m3}u) >> {sh3}u;",
        f"{indent}const uint32_t {q}_q3 = ({q}_q2 * {m3}u) >> {sh3}u;",
        f"{indent}const uint32_t {t4_var} = ({q}_q3 * {m3}u) >> {sh3}u;",
        f"{indent}const uint32_t {lo_var} = ({q}_q0 - 3u * {q}_q1) | (({q}_q1 - 3u * {q}_q2) << 8u) | (({q}_q2 - 3u * {q}_q3) << 16u) | (({q}_q3 - 3u * {t4_var}) << 24u);",
    ]


def _emit_trit5_lut_constexpr(arr_name: str, indent: str = "    ") -> str:
    entries = ", ".join(f"0x{v:08X}u" for v in TRIT5_LUT_U32)
    return f"{indent}constexpr uint32_t {arr_name}[243] = {{{entries}}};"


def emit_swar_trit5_to_mr2x2_cuda(
    fn_name: str,
    *,
    base_w: int = 16,
    use_lut: bool = True,
    alu_policy: CudaAluMode | str = "auto",
) -> str:
    """Emit SM 120 5-trit-per-byte (<1.625 bpw) -> pre-packed mr2x2 INT8x4 SWAR register decoder.

    Emits:
      - ``uint32_t {fn_name}(const uint8_t* __restrict__ r0_trit5, const uint8_t* __restrict__ r1_trit5, uint32_t k4_idx)``
        returning 4 consecutive pre-packed ``mr2x2`` ``int8_t`` bytes in one ``uint32_t`` via 4-way barrel-shift (`SHF.R`).
      - ``void {fn_name}_x5(uint32_t r0_b4, uint32_t r1_b4, uint32_t out_mr[5])``
        expanding 4 packed bytes (20 ternary weights/row) directly into 5 ``uint32_t`` pre-packed ``mr2x2`` words.
    """
    bw = int(base_w)
    if bw < 3 or bw > 64:
        raise ValueError(f"emit_swar_trit5_to_mr2x2_cuda requires 3 <= base_w <= 64, got {bw}")
    prof = CudaAluChainProfile(
        chain_len=4,
        num_independent_streams=2,
        max_operand_bits=8,
        boundary_bitops=0,
        splice_strip_ops=1,
        has_exact_mantissa_const=True,
        needs_signed=False,
    )
    dec = select_cuda_alu_mode(prof, policy=alu_policy)
    r0_mode = CudaAluMode.IMAD_NATIVE if dec.mode == CudaAluMode.IMAD_NATIVE else CudaAluMode.FFMA_MANTISSA
    r1_mode = CudaAluMode.FFMA_MANTISSA if dec.mode == CudaAluMode.FFMA_MANTISSA else CudaAluMode.IMAD_NATIVE
    m5, sh5, _, _, _ = _barrett_div_params(5, 65535)
    lut_decl = _emit_trit5_lut_constexpr("k_t5lut") if use_lut else ""

    lines_k4: list[str] = [
        f"// SM120 SWAR trit5->mr2x2 (base_w={bw}, use_lut={use_lut}, alu_mode={dec.mode.value}, reason={dec.reason})",
        f"__device__ __forceinline__ uint32_t {fn_name}(",
        "    const uint8_t* __restrict__ r0_trit5,",
        "    const uint8_t* __restrict__ r1_trit5,",
        "    uint32_t k4_idx) {",
        *([lut_decl] if use_lut else []),
        "    const uint32_t k0 = k4_idx << 2u;",
        f"    const uint32_t g = (k0 * {m5}u) >> {sh5}u;",
        "    const uint32_t r = k0 - g * 5u;",
        "    const uint32_t b0_0 = (uint32_t)r0_trit5[g], b0_1 = (r >= 2u) ? (uint32_t)r0_trit5[g + 1u] : 0u;",
        "    const uint32_t b1_0 = (uint32_t)r1_trit5[g], b1_1 = (r >= 2u) ? (uint32_t)r1_trit5[g + 1u] : 0u;",
    ]
    if use_lut:
        lines_k4.extend([
            "    const uint32_t e0_0 = k_t5lut[b0_0], e0_1 = k_t5lut[b0_1];",
            "    const uint32_t e1_0 = k_t5lut[b1_0], e1_1 = k_t5lut[b1_1];",
            "    const uint32_t lo0 = e0_0 & 0x03030303u, hi0 = (e0_0 >> 28u) | ((e0_1 & 0x03030303u) << 8u);",
            "    const uint32_t lo1 = e1_0 & 0x03030303u, hi1 = (e1_0 >> 28u) | ((e1_1 & 0x03030303u) << 8u);",
        ])
    else:
        lines_k4.extend(_emit_trit5_byte_arith_stmts("b0_0", "lo0", "t4_0_0", "r0a", r0_mode))
        lines_k4.extend(_emit_trit5_byte_arith_stmts("b0_1", "lo0_n", "t4_0_1", "r0b", r0_mode))
        lines_k4.append("    (void)t4_0_1; const uint32_t hi0 = t4_0_0 | (lo0_n << 8u);")
        lines_k4.extend(_emit_trit5_byte_arith_stmts("b1_0", "lo1", "t4_1_0", "r1a", r1_mode))
        lines_k4.extend(_emit_trit5_byte_arith_stmts("b1_1", "lo1_n", "t4_1_1", "r1b", r1_mode))
        lines_k4.append("    (void)t4_1_1; const uint32_t hi1 = t4_1_0 | (lo1_n << 8u);")
    lines_k4.extend([
        "    const uint32_t sh = r << 3u;",
        "    const uint32_t u0_4x = (r == 4u) ? hi0 : __funnelshift_r(lo0, hi0, sh);",
        "    const uint32_t u1_4x = (r == 4u) ? hi1 : __funnelshift_r(lo1, hi1, sh);",
        *_emit_swar_mr2x2_pack_stmts("u0_4x", "u1_4x", "mr4", bw, "pk"),
        "    return mr4;",
        "}",
    ])

    lines_x5: list[str] = [
        f"__device__ __forceinline__ void {fn_name}_x5(uint32_t r0_b4, uint32_t r1_b4, uint32_t out_mr[5]) {{",
        *([lut_decl] if use_lut else []),
    ]
    for ri, (b4_sym, r_mode) in enumerate((("r0_b4", r0_mode), ("r1_b4", r1_mode))):
        for bi in range(4):
            bx = f"(({b4_sym} >> {bi * 8}u) & 0xFFu)"
            if use_lut:
                lines_x5.append(
                    f"    const uint32_t e{ri}_{bi} = k_t5lut[{bx}];"
                    f" const uint32_t l{ri}_{bi} = e{ri}_{bi} & 0x03030303u, h{ri}_{bi} = e{ri}_{bi} >> 28u;"
                )
            else:
                lines_x5.extend(_emit_trit5_byte_arith_stmts(bx, f"l{ri}_{bi}", f"h{ri}_{bi}", f"x{ri}_{bi}", r_mode))
        lines_x5.extend([
            f"    const uint32_t w{ri}_0 = l{ri}_0;",
            f"    const uint32_t w{ri}_1 = h{ri}_0 | ((l{ri}_1 & 0x00FFFFFFu) << 8u);",
            f"    const uint32_t w{ri}_2 = (l{ri}_1 >> 24u) | (h{ri}_1 << 8u) | ((l{ri}_2 & 0x0000FFFFu) << 16u);",
            f"    const uint32_t w{ri}_3 = (l{ri}_2 >> 16u) | (h{ri}_2 << 16u) | ((l{ri}_3 & 0x000000FFu) << 24u);",
            f"    const uint32_t w{ri}_4 = (l{ri}_3 >> 8u) | (h{ri}_3 << 24u);",
        ])
    for wi in range(5):
        lines_x5.extend(_emit_swar_mr2x2_pack_stmts(f"w0_{wi}", f"w1_{wi}", f"mr_{wi}", bw, f"p{wi}"))
        lines_x5.append(f"    out_mr[{wi}] = mr_{wi};")
    lines_x5.append("}")
    return "\n".join(lines_k4 + [""] + lines_x5) + "\n"


def emit_swar_bitplane2_to_mr2x2_cuda(
    fn_name: str,
    *,
    base_w: int = 16,
) -> str:
    """Emit zero-LUT SM 120 bitplane2 (``uint4(pos_lo, pos_hi, neg_lo, neg_hi)``) -> pre-packed mr2x2 INT8x4 SWAR register decoder."""
    bw = int(base_w)
    if bw < 3 or bw > 64:
        raise ValueError(f"emit_swar_bitplane2_to_mr2x2_cuda requires 3 <= base_w <= 64, got {bw}")
    lines = [
        f"// SM120 zero-LUT SWAR bitplane2->mr2x2 (base_w={bw}, 0B SMEM LUT, 0 divmod)",
        f"__device__ __forceinline__ uint32_t {fn_name}(",
        "    const uint8_t* __restrict__ r0_bp2,",
        "    const uint8_t* __restrict__ r1_bp2,",
        "    uint32_t k4_idx) {",
        "    const uint32_t word_sel = (k4_idx >> 3u) & 1u;",
        "    const uint32_t sh = (k4_idx & 7u) << 2u;",
        "    const uint32_t* r0_u32 = reinterpret_cast<const uint32_t*>(r0_bp2);",
        "    const uint32_t* r1_u32 = reinterpret_cast<const uint32_t*>(r1_bp2);",
        "    const uint32_t p0 = (r0_u32[word_sel] >> sh) & 0xFu;",
        "    const uint32_t n0 = (r0_u32[2u + word_sel] >> sh) & 0xFu;",
        "    const uint32_t p1 = (r1_u32[word_sel] >> sh) & 0xFu;",
        "    const uint32_t n1 = (r1_u32[2u + word_sel] >> sh) & 0xFu;",
        "    const uint32_t u0_4x = 0x01010101u + ((p0 * 0x00204081u) & 0x01010101u) - ((n0 * 0x00204081u) & 0x01010101u);",
        "    const uint32_t u1_4x = 0x01010101u + ((p1 * 0x00204081u) & 0x01010101u) - ((n1 * 0x00204081u) & 0x01010101u);",
        *_emit_swar_mr2x2_pack_stmts("u0_4x", "u1_4x", "mr4", bw, "pk"),
        "    return mr4;",
        "}",
    ]
    return "\n".join(lines) + "\n"


def emit_swar_tq1_0_to_mr2x2_cuda(
    fn_name: str,
    *,
    base_w: int = 16,
) -> str:
    """Emit zero-LUT SM 120 ``TQ1_0`` (``13 B/row``, ``(x * 3) >> 8`` SWAR) -> pre-packed mr2x2 INT8x4 register decoder."""
    bw = int(base_w)
    if bw < 3 or bw > 64:
        raise ValueError(f"emit_swar_tq1_0_to_mr2x2_cuda requires 3 <= base_w <= 64, got {bw}")
    m5, sh5, _, _, _ = _barrett_div_params(5, 63)

    def _pair_stmts(tag: str, b0_e: str, b1_e: str, lo0_v: str, hi0_v: str) -> list[str]:
        return [
            f"    uint32_t {tag}_u = ({b0_e}) | (({b1_e}) << 16u);",
            f"    {tag}_u = {tag}_u + ({tag}_u << 1u); const uint32_t {tag}_r0 = {tag}_u;",
            f"    {tag}_u &= 0x00FF00FFu; {tag}_u = {tag}_u + ({tag}_u << 1u); const uint32_t {tag}_r1 = {tag}_u;",
            f"    {tag}_u &= 0x00FF00FFu; {tag}_u = {tag}_u + ({tag}_u << 1u); const uint32_t {tag}_r2 = {tag}_u;",
            f"    {tag}_u &= 0x00FF00FFu; {tag}_u = {tag}_u + ({tag}_u << 1u); const uint32_t {tag}_r3 = {tag}_u;",
            f"    {tag}_u &= 0x00FF00FFu; {tag}_u = {tag}_u + ({tag}_u << 1u); const uint32_t {tag}_r4 = {tag}_u;",
            f"    const uint32_t {tag}_p01 = __byte_perm({tag}_r0, {tag}_r1, 0x7351u);",
            f"    const uint32_t {tag}_p23 = __byte_perm({tag}_r2, {tag}_r3, 0x7351u);",
            f"    const uint32_t {lo0_v} = __byte_perm({tag}_p01, {tag}_p23, 0x5410u);",
            f"    const uint32_t {tag}_lob = __byte_perm({tag}_p01, {tag}_p23, 0x7632u);",
            f"    const uint32_t {hi0_v} = (({tag}_r4 >> 8u) & 0xFFu) | ({tag}_lob << 8u);",
        ]

    lines = [
        f"// SM120 zero-LUT SWAR tq1_0->mr2x2 (base_w={bw}, 0B SMEM LUT, 0 divmod)",
        f"__device__ __forceinline__ uint32_t {fn_name}(",
        "    const uint8_t* __restrict__ r0_tq1,",
        "    const uint8_t* __restrict__ r1_tq1,",
        "    uint32_t k4_idx) {",
        "    const uint32_t k0 = k4_idx << 2u;",
        f"    const uint32_t g = (k0 * {m5}u) >> {sh5}u, rem = k0 - g * 5u;",
        "    const uint32_t b00 = static_cast<uint32_t>(r0_tq1[g]);",
        "    const uint32_t b01 = (rem >= 2u) ? static_cast<uint32_t>(r0_tq1[g + 1u]) : 128u;",
        "    const uint32_t b10 = static_cast<uint32_t>(r1_tq1[g]);",
        "    const uint32_t b11 = (rem >= 2u) ? static_cast<uint32_t>(r1_tq1[g + 1u]) : 128u;",
        *_pair_stmts("t0", "b00", "b01", "lo0", "hi0"),
        *_pair_stmts("t1", "b10", "b11", "lo1", "hi1"),
        "    const uint32_t u0_4x = (rem == 4u) ? hi0 : __funnelshift_r(lo0, hi0, rem << 3u);",
        "    const uint32_t u1_4x = (rem == 4u) ? hi1 : __funnelshift_r(lo1, hi1, rem << 3u);",
        *_emit_swar_mr2x2_pack_stmts("u0_4x", "u1_4x", "mr4", bw, "pk"),
        "    return mr4;",
        "}",
    ]
    return "\n".join(lines) + "\n"


def emit_swar_tans_to_mr2x2_cuda(
    fn_name: str,
    *,
    base_w: int = 16,
    state_bits: int = 5,
    words_per_stream: int = 1,
    alu_policy: CudaAluMode | str = "auto",
) -> str:
    """Emit SM 120 4-way barrel-shift SWAR-tANS -> pre-packed mr2x2 INT8x4 register decoder.

    Each call advances 4 interleaved tANS streams for ``(row0, row1)`` in lockstep using SM 120
    funnel-shift (``__funnelshift_r`` / ``SHF.R``) bit refills and returns 4 consecutive pre-packed
    ``mr2x2`` ``int8_t`` bytes in one ``uint32_t`` register.
    """
    bw = int(base_w)
    rb = int(state_bits)
    wps = max(1, int(words_per_stream))
    if bw < 3 or bw > 64:
        raise ValueError(f"emit_swar_tans_to_mr2x2_cuda requires 3 <= base_w <= 64, got {bw}")
    if rb < 4 or rb > 6:
        raise ValueError(f"emit_swar_tans_to_mr2x2_cuda requires 4 <= state_bits <= 6, got {rb}")
    mask = (1 << rb) - 1
    # Validate alu_policy early (no silent ignore).
    _ = select_cuda_alu_mode(CudaAluChainProfile(chain_len=1, num_independent_streams=2, max_operand_bits=8, boundary_bitops=4), policy=alu_policy)

    def _row_step(r_tag: str, st_v: str, bits_p: str, bp_v: str) -> list[str]:
        stmts = [f"    uint32_t {r_tag}_u4 = 0u, {r_tag}_nst4 = 0u, {r_tag}_nbp4 = 0u;"]
        for j in range(4):
            sh = j * 8
            if wps == 1:
                ref_e = f"__funnelshift_r({bits_p}[{j}], 0u, _bp & 31u)"
            else:
                ref_e = f"__funnelshift_r({bits_p}[{j * wps}u + (_bp >> 5u)], ((_bp >> 5u) + 1u < {wps}u) ? {bits_p}[{j * wps}u + (_bp >> 5u) + 1u] : 0u, _bp & 31u)"
            stmts.append(
                f"    {{ const uint32_t _sl = (({st_v} >> {sh}u) & {mask}u), _e = tans_lut[_sl];\n"
                f"      const uint32_t _sym = _e & 0xFFu, _nb = (_e >> 8u) & 0xFFu, _bs = (_e >> 16u) & 0xFFu;\n"
                f"      const uint32_t _bp = ({bp_v} >> {sh}u) & 0xFFu;\n"
                f"      const uint32_t _rf = ({ref_e}) & ((1u << _nb) - 1u);\n"
                f"      {r_tag}_u4 |= (_sym << {sh}u); {r_tag}_nst4 |= ((_bs + _rf) << {sh}u); {r_tag}_nbp4 |= ((_bp + _nb) << {sh}u); }}"
            )
        stmts.append(f"    {st_v} = {r_tag}_nst4; {bp_v} = {r_tag}_nbp4;")
        return stmts

    lines = [
        f"// SM120 4-way barrel-shift SWAR-tANS->mr2x2 (base_w={bw}, state_bits={rb}, wps={wps})",
        f"__device__ __forceinline__ uint32_t {fn_name}(",
        "    uint32_t& st4_r0,",
        "    uint32_t& st4_r1,",
        "    const uint32_t* __restrict__ bits_r0,",
        "    const uint32_t* __restrict__ bits_r1,",
        "    uint32_t& bpos4_r0,",
        "    uint32_t& bpos4_r1,",
        "    const uint32_t* __restrict__ tans_lut) {",
        *_row_step("r0", "st4_r0", "bits_r0", "bpos4_r0"),
        *_row_step("r1", "st4_r1", "bits_r1", "bpos4_r1"),
        *_emit_swar_mr2x2_pack_stmts("r0_u4", "r1_u4", "mr4", bw, "pk"),
        "    return mr4;",
        "}",
    ]
    return "\n".join(lines) + "\n"


def emit_dyadic_rescale_cuda(
    fn_name: str,
    *,
    num_streams: int = 1,
    chain_len: int = 1,
    max_operand_bits: int = 22,
    alu_policy: CudaAluMode | str = "auto",
) -> str:
    """Emit SM 120 dyadic rescale ``clamp_i8((acc * M + dither) >> shift)`` guided by the FFMA-vs-IMAD cost model."""
    ns = int(num_streams)
    if ns not in (1, 2, 4):
        raise ValueError(f"emit_dyadic_rescale_cuda requires num_streams in {{1, 2, 4}}, got {ns}")
    prof = CudaAluChainProfile(
        chain_len=max(1, int(chain_len)),
        num_independent_streams=ns,
        max_operand_bits=int(max_operand_bits),
        boundary_bitops=1,
        splice_strip_ops=2,
        has_exact_mantissa_const=True,
        needs_signed=True,
    )
    dec = select_cuda_alu_mode(prof, policy=alu_policy)
    in_params = ", ".join(f"int32_t acc{i}" for i in range(ns))
    dith_params = ", ".join(f"int32_t dither{i}" for i in range(ns))
    ret_ty = "int8_t" if ns == 1 else ("uint16_t" if ns == 2 else "uint32_t")
    lines = [
        f"// SM120 dyadic rescale (streams={ns}, max_bits={max_operand_bits}, alu_mode={dec.mode.value}, reason={dec.reason})",
        f"__device__ __forceinline__ {ret_ty} {fn_name}({in_params}, int32_t M, int32_t shift, {dith_params}) {{",
    ]
    if dec.ffma_streams > 0:
        lines.append("    const float _inv_sh = __uint_as_float((uint32_t)(127 - shift) << 23u);")
        lines.append("    const float _m_f = (__uint_as_float(0x4B400000u + (uint32_t)M) - 12582912.0f) * _inv_sh;")
    for i in range(ns):
        use_ffma = i < dec.ffma_streams
        if use_ffma:
            lines.extend([
                f"    const float _x{i} = __uint_as_float(0x4B400000u + (uint32_t)acc{i}) - 12582912.0f;",
                f"    const float _d{i} = (__uint_as_float(0x4B400000u + (uint32_t)dither{i}) - 12582912.0f) * _inv_sh;",
                f"    const float _c{i} = fmaxf(-127.0f, fminf(127.0f, __fmaf_rd(_x{i}, _m_f, _d{i})));",
                f"    const float _y{i} = __fadd_rd(_c{i}, 12582912.0f);",
                f"    const int32_t _q{i} = (int32_t)(__float_as_uint(_y{i}) - 0x4B400000u);",
            ])
        else:
            lines.append(
                f"    const int32_t _q{i} = max(-127, min(127, (int32_t)(((int64_t)acc{i} * (int64_t)M + (int64_t)dither{i}) >> shift)));"
            )
    if ns == 1:
        lines.append("    return (int8_t)_q0;")
    elif ns == 2:
        lines.append("    return (uint16_t)(((uint32_t)(uint8_t)(int8_t)_q0) | (((uint32_t)(uint8_t)(int8_t)_q1) << 8u));")
    else:
        lines.append(
            "    return ((uint32_t)(uint8_t)(int8_t)_q0) | (((uint32_t)(uint8_t)(int8_t)_q1) << 8u)"
            " | (((uint32_t)(uint8_t)(int8_t)_q2) << 16u) | (((uint32_t)(uint8_t)(int8_t)_q3) << 24u);"
        )
    lines.append("}")
    return "\n".join(lines) + "\n"


class CudaBackend:
    """Thin CUDA (``sm_120``) backend driven by ``CodecMicroEmitter`` over ``sm120_monoid_common.cuh``."""

    qualify_tags: bool = False

    def __init__(
        self,
        codomain: ExecCodomain = ExecCodomain.F32,
        *,
        row_var: str | None = None,
        defer_row_scale: bool = True,
        defer_blk_scale: bool = True,
        alu_policy: CudaAluMode | str = "auto",
    ) -> None:
        if codomain not in (ExecCodomain.I8, ExecCodomain.F32):
            raise NotImplementedError(f"TODO: CudaBackend unsupported codomain={codomain!r}; expected ExecCodomain.I8 or ExecCodomain.F32")
        self.codomain = codomain
        self.is_i8 = codomain == ExecCodomain.I8
        self.out_ty = "int8_t" if self.is_i8 else "float"
        self.row_var: str | None = row_var
        self.defer_row_scale = bool(defer_row_scale)
        self.defer_blk_scale = bool(defer_blk_scale)
        self.alu_policy: CudaAluMode | str = alu_policy
        self.alu_decisions: list[CudaAluCostDecision] = []

    def select_alu_mode(self, profile: CudaAluChainProfile) -> CudaAluCostDecision:
        dec = select_cuda_alu_mode(profile, policy=self.alu_policy)
        self.alu_decisions.append(dec)
        return dec

    @staticmethod
    def _param(s: BufferSpec) -> str:
        return f"uint32_t {s.name}" if s.is_scalar else f"{'const ' if s.read_only else ''}{BUFFER_ABI[s.dtype].cuda}* __restrict__ {s.name}"

    @staticmethod
    def _shfl(v: str, m: int) -> str:
        return f"__shfl_xor_sync(0xFFFFFFFFu, {v}, {m})"

    @staticmethod
    def _f16_ld(buf: str, ix: str) -> str:
        return f"__half2float(*reinterpret_cast<const __half*>(&{buf}[{ix}]))"

    @staticmethod
    def _sc_st(buf: str, fmt: str, val: str) -> str:
        return f"*reinterpret_cast<__half*>(&{buf}[0]) = f32_to_f16_rn({val});" if fmt == "fp16" else f"{buf}[0] = {val};"

    def _sym_quant(self, sa: str, sb: str, va: str, vb: str, q: str, qm: float, sbuf: str | None, sfmt: str, out: list[str]) -> None:
        out.append(
            f"    float {q}_mx = warp_reduce_max(fmaxf(fabsf({sa}), fabsf({sb})));\n"
            f"    float {q}_sc = fmaxf({q}_mx / {qm}f, 1e-7f), {q}_inv = 1.0f / {q}_sc;"
        )
        if sbuf and sfmt != ScaleEncoding.NONE:
            out.append(f"    if (lane == 0u) {{ {self._sc_st(sbuf, sfmt, f'{q}_sc')} }}")
        out.append(
            f"    int32_t {q}_i0 = max(-{int(qm)}, min({int(qm)}, (int32_t)rintf({sa} * {q}_inv))), {q}_i1 = max(-{int(qm)}, min({int(qm)}, (int32_t)rintf({sb} * {q}_inv)));\n"
            f"    float {va} = float({q}_i0) * {q}_sc, {vb} = float({q}_i1) * {q}_sc;"
        )

    def begin(self, prog: CodecMicroProgram, fn_name: str, out: list[str]) -> dict[str, tuple[str, str]]:
        in_ty = self.out_ty
        params = (
            ([f"{in_ty} in_pair_a", f"{in_ty} in_pair_b"] if prog.direction == Direction.ENCODE else [])
            + [self._param(s) for s in prog.inputs]
            + ([self._param(s) for s in prog.outputs] if prog.direction == Direction.ENCODE else [])
            + ([f"uint32_t {self.row_var}"] if self.row_var else [])
            + ["uint32_t lane"]
            + ([f"{self.out_ty}& out_a", f"{self.out_ty}& out_b"] if prog.direction == Direction.DECODE else [])
        )
        out.append(f"__device__ __forceinline__ void {fn_name}(\n    " + ",\n    ".join(params) + ") {")
        if prog.direction == Direction.ENCODE:
            out.append(f"    {in_ty} in_pair_a_v = in_pair_a, in_pair_b_v = in_pair_b;")
            return {"in_pair": ("in_pair_a_v", "in_pair_b_v")}
        return {}

    def finish(self, prog: CodecMicroProgram, fn_name: str, vmap: dict[str, tuple[str, str]], out: list[str]) -> str:
        _ = fn_name
        if prog.direction == Direction.DECODE:
            ra, rb = vmap.get(prog.result_ssa, ("0", "0"))
            out.append(f"    out_a = {ra}; out_b = {rb};")
        out.append("}")
        return "\n".join(out) + "\n"

    def load_bits(self, op: LoadBitsOp, p: str, q: str, out: list[str]) -> tuple[str, str]:
        _ = p
        va, vb, pk, gd = f"{q}_a", f"{q}_b", op.packing, max(1, int(op.group_dim))
        if pk in (Packing.ZERO, Packing.RANS, Packing.MEALY_RANS):
            out.append(f"    uint32_t {va} = 0u, {vb} = 0u;")
            return (va, vb)
        if 0 < int(op.stratum_width) < 64:
            lo, w_s, bw = int(op.lane_offset), int(op.stratum_width), max(1, int(op.bitwidth))
            hi, vm = lo + w_s, (1 << bw) - 1 if bw < 32 else 0xFFFFFFFF
            max_by = max(0, ((w_s + gd - 1) // gd * bw + 7) // 8 - 1)
            out.append(f"    uint32_t {va} = 0u, {vb} = 0u;")
            if pk not in (Packing.U16, Packing.U32):
                out.append(f"    const uint8_t* {q}_b8 = reinterpret_cast<const uint8_t*>({op.buf_name});")
            for idx_k, (e_expr, dst_v) in enumerate((("lane * 2u", va), ("lane * 2u + 1u", vb))):
                g_expr = f"(_loc / {gd}u)" if gd > 1 else "_loc"
                if pk in (Packing.U16, Packing.U32):
                    ld_e = f"(uint32_t){op.buf_name}[{g_expr}]"
                elif pk == Packing.BYTE:
                    ld_e = f"(uint32_t){q}_b8[{g_expr}]"
                elif bw in (1, 2, 4):
                    by_sh, lm, sm = {1: (3, 7, 1), 2: (2, 3, 2), 4: (1, 1, 4)}[bw]
                    ld_e = f"(((uint32_t){q}_b8[({g_expr}) >> {by_sh}u] >> ((({g_expr}) & {lm}u) * {sm}u)) & {vm}u)"
                else:
                    ld_e = f"((((uint32_t){q}_b8[(({g_expr}) * {bw}u) >> 3u] | ((uint32_t){q}_b8[min((uint32_t){max_by}u, ((({g_expr}) * {bw}u) >> 3u) + 1u)] << 8u)) >> ((({g_expr}) * {bw}u) & 7u)) & {vm}u)"
                out.append(f"    if ({e_expr} >= {lo}u && {e_expr} < {hi}u) {{ uint32_t _loc = ({e_expr}) - {lo}u; {dst_v} = {ld_e}; }}")
            return (va, vb)
        if gd > 1:
            g_sh, bw = (gd // 2).bit_length() - 1, int(op.bitwidth)
            gi = f"(lane >> {g_sh}u)" if g_sh > 0 else "lane"
            if bw in (1, 2, 4):
                by_sh, lm, sm, vm = {1: (3, 7, 1, 1), 2: (2, 3, 2, 3), 4: (1, 1, 4, 15)}[bw]
                out.append(f"    uint32_t {q}_gi = {gi}, {va} = ((uint32_t){op.buf_name}[{q}_gi >> {by_sh}u] >> (({q}_gi & {lm}u) * {sm}u)) & {vm}u, {vb} = {va};")
            else:
                max_by, vm = max(0, ((64 // gd) * bw + 7) // 8 - 1), (1 << bw) - 1
                out.append(f"    uint32_t {q}_bt = ({gi}) * {bw}u, {q}_by = {q}_bt >> 3u, {q}_b1 = ({q}_by + 1u <= {max_by}u) ? ({q}_by + 1u) : {q}_by;\n    uint32_t {q}_w = (uint32_t){op.buf_name}[{q}_by] | ((uint32_t){op.buf_name}[{q}_b1] << 8u);\n    uint32_t {va} = ({q}_w >> ({q}_bt & 7u)) & {vm}u, {vb} = {va};")
        elif pk in (Packing.PACKED_B1, Packing.PACKED_B2):
            sh_b, lm, sm, bw, vm = (2, 3, 2, 1, 1) if pk == Packing.PACKED_B1 else (1, 1, 4, 2, 3)
            out.append(f"    uint32_t {q}_r = {op.buf_name}[lane >> {sh_b}u], {q}_s = (lane & {lm}u) * {sm}u;\n    uint32_t {va} = ({q}_r >> {q}_s) & {vm}u, {vb} = ({q}_r >> ({q}_s + {bw}u)) & {vm}u;")
        elif pk == Packing.PACKED_B3:
            out.append(f"    uint32_t {q}_bit = lane * 6u, {q}_by = {q}_bit >> 3u, {q}_s = {q}_bit & 7u;\n    uint32_t {q}_w = (uint32_t){op.buf_name}[{q}_by] | ((uint32_t){op.buf_name}[{q}_by + ({q}_s > 2u)] << 8u);\n    uint32_t {va} = ({q}_w >> {q}_s) & 7u, {vb} = ({q}_w >> ({q}_s + 3u)) & 7u;")
        elif pk == Packing.NIBBLE:
            out.append(f"    uint32_t {q}_r = {op.buf_name}[lane];\n    uint32_t {va} = {q}_r & 0xFu, {vb} = ({q}_r >> 4u) & 0xFu;")
        elif pk == Packing.PACKED6_3W8L:
            out.append(f"    uint32_t {q}_bit = lane * 12u, {q}_w = {q}_bit >> 5u, {q}_s = {q}_bit & 31u;\n    uint32_t {q}_u = (({op.buf_name}[{q}_w] >> {q}_s) | ({q}_s > 20u ? ({op.buf_name}[{q}_w + 1u] << (32u - {q}_s)) : 0u)) & 0xFFFu;\n    uint32_t {va} = {q}_u & 63u, {vb} = ({q}_u >> 6u) & 63u;")
        else:
            out.append(f"    uint32_t {va} = (uint32_t){op.buf_name}[lane * 2u], {vb} = (uint32_t){op.buf_name}[lane * 2u + 1u];")
        return (va, vb)

    def _emit_mr_unsigned_digits(
        self,
        op: DequantAtomOp,
        sa: str,
        sb: str,
        q: str,
        out: list[str],
    ) -> tuple[str, str, str, tuple[int, ...]]:
        """Emit SM 120 Barrett mixed-radix digit extraction using the FFMA-vs-IMAD cost model (zero runtime IDIV)."""
        rads = tuple(max(2, int(r)) for r in op.mr_radices)
        strides: list[int] = []
        st_c = 1
        for rv_i in rads:
            strides.append(st_c); st_c *= rv_i
        max_v = max(1, st_c - 1)
        m_st_l, sh_st_l, a_st_l, c_st_l = [], [], [], []
        m_rd_l, sh_rd_l, a_rd_l, c_rd_l = [], [], [], []
        ffma_ok = max_v < (1 << 23)
        for sv, rv in zip(strides, rads):
            if sv == 1:
                m_st_l.append(1); sh_st_l.append(0)
                a_st_l.append(0x3F800000); c_st_l.append(0x00000000)
            else:
                ms, shs, ah, ch, ok_s = _barrett_div_params(sv, max_v)
                ffma_ok = ffma_ok and ok_s
                m_st_l.append(ms); sh_st_l.append(shs)
                a_st_l.append(struct.unpack("<I", struct.pack("<f", math.ldexp(float(ms), -shs)))[0] if ok_s else 0)
                c_st_l.append(struct.unpack("<I", struct.pack("<f", math.ldexp(float((1 << shs) - ms), 23 - shs)))[0] if ok_s else 0)
            q1_max = max(1, max_v // sv)
            mr, shr, _, _, ok_r = _barrett_div_params(rv, q1_max)
            ffma_ok = ffma_ok and ok_r
            m_rd_l.append(mr); sh_rd_l.append(shr)
            a_rd_l.append(struct.unpack("<I", struct.pack("<f", math.ldexp(float(mr), -shr)))[0] if ok_r else 0)
            c_rd_l.append(struct.unpack("<I", struct.pack("<f", math.ldexp(float((1 << shr) - mr), 23 - shr)))[0] if ok_r else 0)

        prof = CudaAluChainProfile(
            chain_len=2,
            num_independent_streams=2,
            max_operand_bits=max_v.bit_length(),
            boundary_bitops=1,
            splice_strip_ops=2,
            has_exact_mantissa_const=ffma_ok,
            needs_signed=False,
            existing_fp32_ops=0 if self.is_i8 else 2,
        )
        dec = self.select_alu_mode(prof)
        rv_expr = getattr(self, "row_var", None) or "0u"
        n_r = len(rads)
        out.append(
            f"    // MR Barrett digit unpack (alu_mode={dec.mode.value}, reason={dec.reason})\n"
            f"    uint32_t {q}_mrl = ((uint32_t)({rv_expr})) % {n_r}u;\n"
            f"    constexpr uint32_t {q}_rd[{n_r}] = {{{', '.join(f'{v}u' for v in rads)}}};"
        )
        if dec.ffma_streams > 0:
            out.append(
                f"    constexpr uint32_t {q}_ast[{n_r}] = {{{', '.join(f'0x{v:08X}u' for v in a_st_l)}}}, {q}_cst[{n_r}] = {{{', '.join(f'0x{v:08X}u' for v in c_st_l)}}};\n"
                f"    constexpr uint32_t {q}_ard[{n_r}] = {{{', '.join(f'0x{v:08X}u' for v in a_rd_l)}}}, {q}_crd[{n_r}] = {{{', '.join(f'0x{v:08X}u' for v in c_rd_l)}}};"
            )
        if dec.imad_streams > 0:
            out.append(
                f"    constexpr uint32_t {q}_mst[{n_r}] = {{{', '.join(f'{v}u' for v in m_st_l)}}}, {q}_shst[{n_r}] = {{{', '.join(f'{v}u' for v in sh_st_l)}}};\n"
                f"    constexpr uint32_t {q}_mrd[{n_r}] = {{{', '.join(f'{v}u' for v in m_rd_l)}}}, {q}_shrd[{n_r}] = {{{', '.join(f'{v}u' for v in sh_rd_l)}}};"
            )
        for idx_s, s_src in ((0, sa), (1, sb)):
            use_ffma = idx_s < dec.ffma_streams
            if use_ffma:
                out.append(
                    f"    float {q}_fx{idx_s} = __uint_as_float(0x4B000000u | ((uint32_t){s_src} & 0x007FFFFFu));\n"
                    f"    float {q}_fq1_{idx_s} = __fmaf_rd({q}_fx{idx_s}, __uint_as_float({q}_ast[{q}_mrl]), __uint_as_float({q}_cst[{q}_mrl]));\n"
                    f"    float {q}_fq2_{idx_s} = __fmaf_rd({q}_fq1_{idx_s}, __uint_as_float({q}_ard[{q}_mrl]), __uint_as_float({q}_crd[{q}_mrl]));\n"
                    f"    uint32_t {q}_u1_{idx_s} = __float_as_uint({q}_fq1_{idx_s}) & 0x007FFFFFu, {q}_u2_{idx_s} = __float_as_uint({q}_fq2_{idx_s}) & 0x007FFFFFu;\n"
                    f"    uint32_t {q}_d{idx_s} = {q}_u1_{idx_s} - {q}_u2_{idx_s} * {q}_rd[{q}_mrl];"
                )
            else:
                out.append(
                    f"    uint32_t {q}_u1_{idx_s} = ((uint32_t){s_src} * {q}_mst[{q}_mrl]) >> {q}_shst[{q}_mrl];\n"
                    f"    uint32_t {q}_u2_{idx_s} = ({q}_u1_{idx_s} * {q}_mrd[{q}_mrl]) >> {q}_shrd[{q}_mrl];\n"
                    f"    uint32_t {q}_d{idx_s} = {q}_u1_{idx_s} - {q}_u2_{idx_s} * {q}_rd[{q}_mrl];"
                )
        return (f"{q}_d0", f"{q}_d1", f"{q}_mrl", rads)

    def dequant_atom(self, op: DequantAtomOp, src: tuple[str, str], p: str, q: str, out: list[str]) -> tuple[str, str]:
        _ = p
        (sa, sb), va, vb, ak, gd = src, f"{q}_a", f"{q}_b", op.atom_kind, max(1, int(op.group_dim))
        i0_c, i1_c = (f"(({sa}) * {gd}u + ((lane & {(gd // 2) - 1}u) << 1u))", f"(({sa}) * {gd}u + ((lane & {(gd // 2) - 1}u) << 1u) + 1u)") if gd > 2 else ((f"(({sa}) << 1u)", f"((({sa}) << 1u) | 1u)") if gd == 2 else (sa, sb))
        if self.is_i8:
            if ak == MicroAtom.ZERO:
                out.append(f"    int8_t {va} = 0, {vb} = 0;")
            elif ak == MicroAtom.INT8:
                out.append(f"    int8_t {va} = static_cast<int8_t>({sa}), {vb} = static_cast<int8_t>({sb});")
            elif ak == MicroAtom.INT4:
                out.append(f"    int8_t {va} = static_cast<int8_t>((static_cast<int32_t>({sa} << 28u)) >> 28), {vb} = static_cast<int8_t>((static_cast<int32_t>({sb} << 28u)) >> 28);")
            elif ak == MicroAtom.INT2:
                out.append(f"    int8_t {va} = static_cast<int8_t>((static_cast<int32_t>({sa} << 30u)) >> 30), {vb} = static_cast<int8_t>((static_cast<int32_t>({sb} << 30u)) >> 30);")
            elif ak == MicroAtom.INT6:
                out.append(f"    int8_t {va} = static_cast<int8_t>(static_cast<int32_t>({sa}) + ({op.bias})), {vb} = static_cast<int8_t>(static_cast<int32_t>({sb}) + ({op.bias}));")
            elif ak == MicroAtom.NVFP4:
                out.append(
                    f"    uint32_t {q}_pk4 = (({sa}) & 0xFu) | ((({sb}) & 0xFu) << 4u);\n"
                    f"    int32_t {q}_i8x4 = sm120_e2m1x4_to_i8x4({q}_pk4);\n"
                    f"    int8_t {va} = static_cast<int8_t>({q}_i8x4 & 0xFF), {vb} = static_cast<int8_t>(({q}_i8x4 >> 8) & 0xFF);"
                )
            elif ak == MicroAtom.LUT_I8 and op.lut_buf:
                out.append(f"    int8_t {va} = static_cast<int8_t>({op.lut_buf}[{i0_c}]), {vb} = static_cast<int8_t>({op.lut_buf}[{i1_c}]);")
            elif ak == MicroAtom.LUT_I8 and not op.lut_buf:
                n_ent = int(op.lut_entries)
                bits_l = max(1, (n_ent - 1).bit_length())
                if bits_l not in _STREAM_I8_LEVELS:
                    raise NotImplementedError(f"TODO: static LUT_I8 table for lut_entries={n_ent} in CudaBackend(ExecCodomain.I8)")
                lvls = _STREAM_I8_LEVELS[bits_l]
                if len(lvls) == 4:
                    pk4 = sum((int(lvls[k]) & 0xFF) << (8 * k) for k in range(4))
                    out.append(
                        f"    uint32_t {q}_l0 = __byte_perm(0x{pk4:08X}u, 0u, ({sa}) & 3u), {q}_l1 = __byte_perm(0x{pk4:08X}u, 0u, ({sb}) & 3u);\n"
                        f"    int8_t {va} = static_cast<int8_t>({q}_l0 & 0xFFu), {vb} = static_cast<int8_t>({q}_l1 & 0xFFu);"
                    )
                else:
                    l_arr = ", ".join(str(int(v)) for v in lvls)
                    msk = len(lvls) - 1
                    out.append(
                        f"    constexpr int8_t {q}_sl[{len(lvls)}] = {{{l_arr}}};\n"
                        f"    int8_t {va} = {q}_sl[({sa}) & {msk}u], {vb} = {q}_sl[({sb}) & {msk}u];"
                    )
            elif ak in (MicroAtom.LATTICE_E8_I8, MicroAtom.LATTICE_D4_I8) and op.coset_buf:
                out.append(
                    f"    int8_t {q}_m = static_cast<int8_t>({op.coset_buf}[lane >> {2 if ak == MicroAtom.LATTICE_E8_I8 else 1}u] & 1u);\n"
                    f"    int8_t {va} = static_cast<int8_t>({sa} ^ {q}_m), {vb} = static_cast<int8_t>({sb} ^ {q}_m);"
                )
            elif ak in (MicroAtom.RANS_I8, MicroAtom.MEALY_RANS_I8) and op.rans_lut_buf and op.rans_state_buf and op.rans_words_buf and op.rans_count_buf:
                is_m = ak == MicroAtom.MEALY_RANS_I8
                ctx_e = f"(({va} < 0) ? 32u : 0u)" if is_m else "0u"
                out.append(
                    f"    uint32_t {q}_st = {op.rans_state_buf}[lane], {q}_w = (uint32_t){op.rans_words_buf}[lane], {q}_c = (uint32_t){op.rans_count_buf}[lane];\n"
                    f"    uint32_t {q}_sl0 = {q}_st & 31u, {q}_e0 = {op.rans_lut_buf}[{q}_sl0];\n"
                    f"    int8_t {va} = (int8_t)({q}_e0 & 0xFFu);\n"
                    f"    {q}_st = (({q}_st >> 5u) << (({q}_e0 >> 8u) & 0xFFu)) + ({q}_sl0 - (({q}_e0 >> 16u) & 0xFFu));\n"
                    f"    if ({q}_st < {_RANS_L}u && {q}_c != 0u) {{ {q}_st = ({q}_st << 8u) | ({q}_w & 0xFFu); }}\n"
                    f"    int8_t {vb} = (int8_t)({op.rans_lut_buf}[({q}_st & 31u) | {ctx_e}] & 0xFFu);"
                )
            elif ak == MicroAtom.OZAKI_CRT_I8:
                out.append(f"    int8_t {va} = static_cast<int8_t>({sa}), {vb} = static_cast<int8_t>({sb});")
            elif ak == MicroAtom.MIXED_RADIX_I8 and op.swar_storage_packing == "trit5" and op.rans_words_buf:
                bw = int(op.mr_base_w)
                m5, sh5, _, _, _ = _barrett_div_params(5, 63)
                out.append(f"    (void){sa}; (void){sb};")
                out.append(_emit_trit5_lut_constexpr(f"{q}_t5lut"))
                out.append(
                    f"    const uint8_t* {q}_r0 = {op.rans_words_buf};\n"
                    f"    const uint8_t* {q}_r1 = {op.rans_words_buf} + 13u;\n"
                    f"    const uint32_t {q}_k0 = (lane & ~1u) << 1u;\n"
                    f"    const uint32_t {q}_g = ({q}_k0 * {m5}u) >> {sh5}u, {q}_r = {q}_k0 - {q}_g * 5u;\n"
                    f"    const uint32_t {q}_e00 = {q}_t5lut[{q}_r0[{q}_g]], {q}_e01 = ({q}_r >= 2u) ? {q}_t5lut[{q}_r0[{q}_g + 1u]] : 0u;\n"
                    f"    const uint32_t {q}_e10 = {q}_t5lut[{q}_r1[{q}_g]], {q}_e11 = ({q}_r >= 2u) ? {q}_t5lut[{q}_r1[{q}_g + 1u]] : 0u;\n"
                    f"    const uint32_t {q}_lo0 = {q}_e00 & 0x03030303u, {q}_hi0 = ({q}_e00 >> 28u) | (({q}_e01 & 0x03030303u) << 8u);\n"
                    f"    const uint32_t {q}_lo1 = {q}_e10 & 0x03030303u, {q}_hi1 = ({q}_e10 >> 28u) | (({q}_e11 & 0x03030303u) << 8u);\n"
                    f"    const uint32_t {q}_u0 = ({q}_r == 4u) ? {q}_hi0 : __funnelshift_r({q}_lo0, {q}_hi0, {q}_r << 3u);\n"
                    f"    const uint32_t {q}_u1 = ({q}_r == 4u) ? {q}_hi1 : __funnelshift_r({q}_lo1, {q}_hi1, {q}_r << 3u);"
                )
                out.extend(_emit_swar_mr2x2_pack_stmts(f"{q}_u0", f"{q}_u1", f"{q}_mr4", bw, f"{q}_pk"))
                out.append(
                    f"    const uint32_t {q}_sh = (lane & 1u) << 4u;\n"
                    f"    int8_t {va} = static_cast<int8_t>(({q}_mr4 >> {q}_sh) & 0xFFu), {vb} = static_cast<int8_t>(({q}_mr4 >> ({q}_sh + 8u)) & 0xFFu);"
                )
            elif ak == MicroAtom.MIXED_RADIX_I8 and op.swar_storage_packing == "tq1_0" and op.rans_words_buf:
                bw = int(op.mr_base_w)
                m5, sh5, _, _, _ = _barrett_div_params(5, 63)
                out.append(f"    (void){sa}; (void){sb};")
                out.append(
                    f"    const uint8_t* {q}_r0 = {op.rans_words_buf};\n"
                    f"    const uint8_t* {q}_r1 = {op.rans_words_buf} + 13u;\n"
                    f"    const uint32_t {q}_k0 = (lane & ~1u) << 1u;\n"
                    f"    const uint32_t {q}_g = ({q}_k0 * {m5}u) >> {sh5}u, {q}_r = {q}_k0 - {q}_g * 5u;\n"
                    f"    uint32_t {q}_w0 = static_cast<uint32_t>({q}_r0[{q}_g]) | ((({q}_r >= 2u) ? static_cast<uint32_t>({q}_r0[{q}_g + 1u]) : 128u) << 16u);\n"
                    f"    {q}_w0 = {q}_w0 + ({q}_w0 << 1u); const uint32_t {q}_a0 = {q}_w0;\n"
                    f"    {q}_w0 &= 0x00FF00FFu; {q}_w0 = {q}_w0 + ({q}_w0 << 1u); const uint32_t {q}_a1 = {q}_w0;\n"
                    f"    {q}_w0 &= 0x00FF00FFu; {q}_w0 = {q}_w0 + ({q}_w0 << 1u); const uint32_t {q}_a2 = {q}_w0;\n"
                    f"    {q}_w0 &= 0x00FF00FFu; {q}_w0 = {q}_w0 + ({q}_w0 << 1u); const uint32_t {q}_a3 = {q}_w0;\n"
                    f"    {q}_w0 &= 0x00FF00FFu; {q}_w0 = {q}_w0 + ({q}_w0 << 1u); const uint32_t {q}_a4 = {q}_w0;\n"
                    f"    const uint32_t {q}_ap01 = __byte_perm({q}_a0, {q}_a1, 0x7351u), {q}_ap23 = __byte_perm({q}_a2, {q}_a3, 0x7351u);\n"
                    f"    const uint32_t {q}_lo0 = __byte_perm({q}_ap01, {q}_ap23, 0x5410u), {q}_hi0 = (({q}_a4 >> 8u) & 0xFFu) | (__byte_perm({q}_ap01, {q}_ap23, 0x7632u) << 8u);\n"
                    f"    uint32_t {q}_w1 = static_cast<uint32_t>({q}_r1[{q}_g]) | ((({q}_r >= 2u) ? static_cast<uint32_t>({q}_r1[{q}_g + 1u]) : 128u) << 16u);\n"
                    f"    {q}_w1 = {q}_w1 + ({q}_w1 << 1u); const uint32_t {q}_b0 = {q}_w1;\n"
                    f"    {q}_w1 &= 0x00FF00FFu; {q}_w1 = {q}_w1 + ({q}_w1 << 1u); const uint32_t {q}_b1 = {q}_w1;\n"
                    f"    {q}_w1 &= 0x00FF00FFu; {q}_w1 = {q}_w1 + ({q}_w1 << 1u); const uint32_t {q}_b2 = {q}_w1;\n"
                    f"    {q}_w1 &= 0x00FF00FFu; {q}_w1 = {q}_w1 + ({q}_w1 << 1u); const uint32_t {q}_b3 = {q}_w1;\n"
                    f"    {q}_w1 &= 0x00FF00FFu; {q}_w1 = {q}_w1 + ({q}_w1 << 1u); const uint32_t {q}_b4 = {q}_w1;\n"
                    f"    const uint32_t {q}_bp01 = __byte_perm({q}_b0, {q}_b1, 0x7351u), {q}_bp23 = __byte_perm({q}_b2, {q}_b3, 0x7351u);\n"
                    f"    const uint32_t {q}_lo1 = __byte_perm({q}_bp01, {q}_bp23, 0x5410u), {q}_hi1 = (({q}_b4 >> 8u) & 0xFFu) | (__byte_perm({q}_bp01, {q}_bp23, 0x7632u) << 8u);\n"
                    f"    const uint32_t {q}_u0 = ({q}_r == 4u) ? {q}_hi0 : __funnelshift_r({q}_lo0, {q}_hi0, {q}_r << 3u);\n"
                    f"    const uint32_t {q}_u1 = ({q}_r == 4u) ? {q}_hi1 : __funnelshift_r({q}_lo1, {q}_hi1, {q}_r << 3u);"
                )
                out.extend(_emit_swar_mr2x2_pack_stmts(f"{q}_u0", f"{q}_u1", f"{q}_mr4", bw, f"{q}_pk"))
                out.append(
                    f"    const uint32_t {q}_sh = (lane & 1u) << 4u;\n"
                    f"    int8_t {va} = static_cast<int8_t>(({q}_mr4 >> {q}_sh) & 0xFFu), {vb} = static_cast<int8_t>(({q}_mr4 >> ({q}_sh + 8u)) & 0xFFu);"
                )
            elif ak == MicroAtom.MIXED_RADIX_I8 and op.swar_storage_packing == "bitplane2" and op.rans_words_buf:
                bw = int(op.mr_base_w)
                out.append(f"    (void){sa}; (void){sb};")
                out.append(
                    f"    const uint32_t* {q}_r0 = reinterpret_cast<const uint32_t*>({op.rans_words_buf});\n"
                    f"    const uint32_t* {q}_r1 = reinterpret_cast<const uint32_t*>({op.rans_words_buf} + 16u);\n"
                    f"    const uint32_t {q}_k4 = lane >> 1u;\n"
                    f"    const uint32_t {q}_ws = ({q}_k4 >> 3u) & 1u, {q}_bs = ({q}_k4 & 7u) << 2u;\n"
                    f"    const uint32_t {q}_p0 = ({q}_r0[{q}_ws] >> {q}_bs) & 0xFu, {q}_n0 = ({q}_r0[2u + {q}_ws] >> {q}_bs) & 0xFu;\n"
                    f"    const uint32_t {q}_p1 = ({q}_r1[{q}_ws] >> {q}_bs) & 0xFu, {q}_n1 = ({q}_r1[2u + {q}_ws] >> {q}_bs) & 0xFu;\n"
                    f"    const uint32_t {q}_u0 = 0x01010101u + (({q}_p0 * 0x00204081u) & 0x01010101u) - (({q}_n0 * 0x00204081u) & 0x01010101u);\n"
                    f"    const uint32_t {q}_u1 = 0x01010101u + (({q}_p1 * 0x00204081u) & 0x01010101u) - (({q}_n1 * 0x00204081u) & 0x01010101u);"
                )
                out.extend(_emit_swar_mr2x2_pack_stmts(f"{q}_u0", f"{q}_u1", f"{q}_mr4", bw, f"{q}_pk"))
                out.append(
                    f"    const uint32_t {q}_sh = (lane & 1u) << 4u;\n"
                    f"    int8_t {va} = static_cast<int8_t>(({q}_mr4 >> {q}_sh) & 0xFFu), {vb} = static_cast<int8_t>(({q}_mr4 >> ({q}_sh + 8u)) & 0xFFu);"
                )
            elif ak == MicroAtom.MIXED_RADIX_I8 and op.swar_storage_packing == "swar_tans" and op.rans_words_buf and op.rans_state_buf and op.rans_lut_buf:
                bw = int(op.mr_base_w)
                step_lines = [
                    f"    (void){sa}; (void){sb};",
                    f"    uint32_t {q}_st0 = {op.rans_state_buf}[0], {q}_st1 = {op.rans_state_buf}[1], {q}_bp0 = 0u, {q}_bp1 = 0u, {q}_cap = 0u;",
                    f"    const uint32_t* {q}_b0 = {op.rans_words_buf}; const uint32_t* {q}_b1 = {op.rans_words_buf} + 4u;",
                    f"    const uint32_t {q}_tgt = lane >> 1u;",
                    "    #pragma unroll",
                    "    for (uint32_t _s = 0u; _s < 16u; ++_s) {",
                    f"        uint32_t {q}_u0 = 0u, {q}_u1 = 0u, {q}_ns0 = 0u, {q}_ns1 = 0u, {q}_nb0 = 0u, {q}_nb1 = 0u;",
                ]
                for j in range(4):
                    sh = j * 8
                    step_lines.append(
                        f"        {{ uint32_t _e0 = {op.rans_lut_buf}[({q}_st0 >> {sh}u) & 31u], _e1 = {op.rans_lut_buf}[({q}_st1 >> {sh}u) & 31u];\n"
                        f"          uint32_t _nb0 = (_e0 >> 8u) & 0xFFu, _nb1 = (_e1 >> 8u) & 0xFFu, _p0 = ({q}_bp0 >> {sh}u) & 0xFFu, _p1 = ({q}_bp1 >> {sh}u) & 0xFFu;\n"
                        f"          uint32_t _r0 = __funnelshift_r({q}_b0[{j}], 0u, _p0 & 31u) & ((1u << _nb0) - 1u), _r1 = __funnelshift_r({q}_b1[{j}], 0u, _p1 & 31u) & ((1u << _nb1) - 1u);\n"
                        f"          {q}_u0 |= ((_e0 & 0xFFu) << {sh}u); {q}_u1 |= ((_e1 & 0xFFu) << {sh}u);\n"
                        f"          {q}_ns0 |= ((((_e0 >> 16u) & 0xFFu) + _r0) << {sh}u); {q}_ns1 |= ((((_e1 >> 16u) & 0xFFu) + _r1) << {sh}u);\n"
                        f"          {q}_nb0 |= ((_p0 + _nb0) << {sh}u); {q}_nb1 |= ((_p1 + _nb1) << {sh}u); }}"
                    )
                step_lines.append(f"        {q}_st0 = {q}_ns0; {q}_st1 = {q}_ns1; {q}_bp0 = {q}_nb0; {q}_bp1 = {q}_nb1;")
                step_lines.extend(_emit_swar_mr2x2_pack_stmts(f"{q}_u0", f"{q}_u1", f"{q}_mr4", bw, f"{q}_pk", indent="        "))
                step_lines.append(f"        if (_s == {q}_tgt) {q}_cap = {q}_mr4;")
                step_lines.append("    }")
                step_lines.append(
                    f"    const uint32_t {q}_sh = (lane & 1u) << 4u;\n"
                    f"    int8_t {va} = static_cast<int8_t>(({q}_cap >> {q}_sh) & 0xFFu), {vb} = static_cast<int8_t>(({q}_cap >> ({q}_sh + 8u)) & 0xFFu);"
                )
                out.append("\n".join(step_lines))
            elif ak == MicroAtom.MIXED_RADIX_I8 and op.mr_unsigned_dense and op.mr_radices:
                if any((int(r) & 1) == 0 for r in op.mr_radices):
                    raise NotImplementedError(f"TODO: even-radix half-integer centering for mr_radices={op.mr_radices!r} in CudaBackend(ExecCodomain.I8)")
                d0, d1, mrl, rads = self._emit_mr_unsigned_digits(op, sa, sb, q, out)
                hf_i = ", ".join(str((int(r) - 1) // 2) for r in rads)
                out.append(
                    f"    constexpr int32_t {q}_hfi[{len(rads)}] = {{{hf_i}}};\n"
                    f"    int8_t {va} = static_cast<int8_t>(static_cast<int32_t>({d0}) - {q}_hfi[{mrl}]), {vb} = static_cast<int8_t>(static_cast<int32_t>({d1}) - {q}_hfi[{mrl}]);"
                )
            elif ak == MicroAtom.MIXED_RADIX_I8:
                out.append(f"    int8_t {va} = static_cast<int8_t>({sa}), {vb} = static_cast<int8_t>({sb});")
            else:
                raise NotImplementedError(f"TODO: CudaBackend(ExecCodomain.I8) dequant_atom unsupported atom_kind={ak!r} (lut_buf={op.lut_buf!r})")
            return (va, vb)
        if op.swar_storage_packing != "direct":
            raise NotImplementedError(f"TODO: CudaBackend(ExecCodomain.F32) does not support SWAR mr2x2 storage_packing={op.swar_storage_packing!r}; use ExecCodomain.I8")
        if ak == MicroAtom.ZERO: out.append(f"    float {va} = 0.0f, {vb} = 0.0f;")
        elif ak in (MicroAtom.RANS_I8, MicroAtom.MEALY_RANS_I8) and op.rans_lut_buf and op.rans_state_buf and op.rans_words_buf and op.rans_count_buf:
            is_m = ak == MicroAtom.MEALY_RANS_I8
            ctx_e = f"(({q}_q0 < 0) ? 32u : 0u)" if is_m else "0u"
            out.append(
                f"    uint32_t {q}_st = {op.rans_state_buf}[lane], {q}_w = (uint32_t){op.rans_words_buf}[lane], {q}_c = (uint32_t){op.rans_count_buf}[lane];\n"
                f"    uint32_t {q}_sl0 = {q}_st & 31u, {q}_e0 = {op.rans_lut_buf}[{q}_sl0];\n"
                f"    int8_t {q}_q0 = (int8_t)({q}_e0 & 0xFFu);\n"
                f"    {q}_st = (({q}_st >> 5u) << (({q}_e0 >> 8u) & 0xFFu)) + ({q}_sl0 - (({q}_e0 >> 16u) & 0xFFu));\n"
                f"    if ({q}_st < {_RANS_L}u && {q}_c != 0u) {{ {q}_st = ({q}_st << 8u) | ({q}_w & 0xFFu); }}\n"
                f"    float {va} = float({q}_q0), {vb} = float((int8_t)({op.rans_lut_buf}[({q}_st & 31u) | {ctx_e}] & 0xFFu));"
            )
        elif ak in (MicroAtom.LATTICE_E8_I8, MicroAtom.LATTICE_D4_I8) and op.coset_buf:
            out.append(f"    float {q}_off = (({op.coset_buf}[lane >> {2 if ak == MicroAtom.LATTICE_E8_I8 else 1}u] & 1u) != 0u) ? 0.0625f : 0.0f;\n    float {va} = {sa} + {q}_off, {vb} = {sb} + {q}_off;")
        elif ak == MicroAtom.NVFP4: out.append(f"    float {va} = fp4_e2m1_to_f32((uint8_t){sa}), {vb} = fp4_e2m1_to_f32((uint8_t){sb});")
        elif ak == MicroAtom.MXFP8: out.append(f"    float {va} = fp8_e4m3_to_f32((uint8_t){sa}), {vb} = fp8_e4m3_to_f32((uint8_t){sb});")
        elif ak == MicroAtom.MIXED_RADIX_I8 and op.mr_unsigned_dense and op.mr_radices:
            d0, d1, mrl, rads = self._emit_mr_unsigned_digits(op, sa, sb, q, out)
            hf_arr = ", ".join(f"{0.5 * float(rv - 1):.1f}f" for rv in rads)
            out.append(
                f"    constexpr float {q}_hf[{len(rads)}] = {{{hf_arr}}};\n"
                f"    float {va} = float({d0}) - {q}_hf[{mrl}], {vb} = float({d1}) - {q}_hf[{mrl}];"
            )
        elif ak in (MicroAtom.INT8, MicroAtom.MIXED_RADIX_I8): out.append(f"    float {va} = float((int8_t){sa}), {vb} = float((int8_t){sb});")
        elif ak == MicroAtom.INT4: out.append(f"    float {va} = float(((int32_t)({sa} << 28u)) >> 28), {vb} = float(((int32_t)({sb} << 28u)) >> 28);")
        elif ak == MicroAtom.INT2: out.append(f"    float {va} = float(((int32_t)({sa} << 30u)) >> 30), {vb} = float(((int32_t)({sb} << 30u)) >> 30);")
        elif ak in (MicroAtom.INT4_ASYM, MicroAtom.LOG_RANGE): out.append(f"    float {va} = float({sa}), {vb} = float({sb});")
        elif ak == MicroAtom.INT6: out.append(f"    float {va} = float((int32_t){sa} + ({op.bias})), {vb} = float((int32_t){sb} + ({op.bias}));")
        elif ak == MicroAtom.BF16: out.append(f"    float {va} = bf16_to_f32((uint16_t){sa}), {vb} = bf16_to_f32((uint16_t){sb});")
        elif ak == MicroAtom.FP32: out.append(f"    float {va} = __uint_as_float({sa}), {vb} = __uint_as_float({sb});")
        elif ak in (MicroAtom.LUT16, MicroAtom.LUT_I8) and op.lut_buf: out.append(f"    float {va} = float({op.lut_buf}[{i0_c}]), {vb} = float({op.lut_buf}[{i1_c}]);")
        elif ak in (MicroAtom.LUT16, MicroAtom.LUT_I8) and not op.lut_buf:
            fn = "sm120_lut4_decode" if int(op.lut_entries) <= 4 else "sm120_lut16_decode"
            out.append(f"    float {va} = {fn}({sa}), {vb} = {fn}({sb});")
        else: out.append(f"    float {va} = float((int32_t){sa}), {vb} = float((int32_t){sb});")
        return (va, vb)

    def apply_scale(self, op: ScaleApplyOp, src: tuple[str, str], q: str, out: list[str]) -> tuple[str, str]:
        sa, sb, va, vb = src[0], src[1], f"{q}_a", f"{q}_b"
        if self.is_i8:
            if op.scale_fmt == ScaleEncoding.FP16_ZP:
                raise NotImplementedError("TODO: asymmetric FP16_ZP scale cannot be deferred in CudaBackend(ExecCodomain.I8)")
            has_blk = bool(op.scale_buf and op.scale_fmt != ScaleEncoding.NONE)
            has_row = bool(op.row_scale_buf and op.global_scale_mode != GlobalScaleMode.NONE)
            if has_blk and not self.defer_blk_scale:
                raise NotImplementedError(f"TODO: inline block scale ({op.scale_fmt!r}) in CudaBackend(ExecCodomain.I8) without I2F; pass defer_blk_scale=True")
            if has_row and not self.defer_row_scale:
                raise NotImplementedError(f"TODO: inline row/global scale ({op.global_scale_mode!r}) in CudaBackend(ExecCodomain.I8) without I2F; pass defer_row_scale=True")
            if op.scale_buf:
                out.append(f"    (void){op.scale_buf};")
            if op.row_scale_buf:
                out.append(f"    (void){op.row_scale_buf};")
            return (sa, sb)
        is_compact_sub = op.block_size in (16, 32) and 0 < int(op.stratum_width) < 64
        if is_compact_sub:
            n_sub = max(1, (int(op.stratum_width) + op.block_size - 1) // op.block_size)
            sh_s = 4 if op.block_size == 16 else 5
            idx0 = f"min({n_sub - 1}u, ((lane * 2u >= {int(op.lane_offset)}u) ? ((lane * 2u - {int(op.lane_offset)}u) >> {sh_s}u) : 0u))"
            idx1 = f"min({n_sub - 1}u, ((lane * 2u + 1u >= {int(op.lane_offset)}u) ? ((lane * 2u + 1u - {int(op.lane_offset)}u) >> {sh_s}u) : 0u))"
        else:
            idx0 = idx1 = "lane >> 3u" if op.block_size == 16 else ("lane >> 4u" if op.block_size == 32 else "0u")
        sc0, sc1, zp = "1.0f", "1.0f", None
        if op.scale_buf and op.scale_fmt != ScaleEncoding.NONE:
            if op.scale_fmt == ScaleEncoding.FP16_ZP:
                out.append(f"    float {q}_sc = {self._f16_ld(op.scale_buf, '0')}, {q}_zp = {self._f16_ld(op.scale_buf, '1')};")
                sc0 = sc1 = f"{q}_sc"; zp = f"{q}_zp"
            elif is_compact_sub:
                def _ld_sc(ix: str) -> str:
                    if op.scale_fmt == ScaleEncoding.FP16: return self._f16_ld(op.scale_buf or "", ix)
                    if op.scale_fmt == ScaleEncoding.E8M0: return f"__uint_as_float(((uint32_t){op.scale_buf}[{ix}]) << 23u)"
                    if op.scale_fmt == ScaleEncoding.E4M3: return f"fp8_e4m3_to_f32((uint8_t){op.scale_buf}[{ix}])"
                    return f"{op.scale_buf}[{ix}]"
                out.append(f"    float {q}_sc0 = {_ld_sc(idx0)}, {q}_sc1 = {_ld_sc(idx1)};")
                sc0, sc1 = f"{q}_sc0", f"{q}_sc1"
            elif op.scale_fmt == ScaleEncoding.FP16: out.append(f"    float {q}_sc = {self._f16_ld(op.scale_buf, idx0)};"); sc0 = sc1 = f"{q}_sc"
            elif op.scale_fmt == ScaleEncoding.E8M0: out.append(f"    float {q}_sc = __uint_as_float(((uint32_t){op.scale_buf}[{idx0}]) << 23u);"); sc0 = sc1 = f"{q}_sc"
            elif op.scale_fmt == ScaleEncoding.E4M3: out.append(f"    float {q}_sc = fp8_e4m3_to_f32((uint8_t){op.scale_buf}[{idx0}]);"); sc0 = sc1 = f"{q}_sc"
            else: out.append(f"    float {q}_sc = {op.scale_buf}[{idx0}];"); sc0 = sc1 = f"{q}_sc"
        if op.row_scale_buf and op.global_scale_mode != GlobalScaleMode.NONE:
            sc0 = f"({sc0} * {op.row_scale_buf}[0])" if sc0 != "1.0f" else f"{op.row_scale_buf}[0]"
            sc1 = f"({sc1} * {op.row_scale_buf}[0])" if sc1 != "1.0f" else f"{op.row_scale_buf}[0]"
        if zp is not None:
            out.append(f"    float {va} = fmaf({sa}, {sc0}, {zp}), {vb} = fmaf({sb}, {sc1}, {zp});")
        else:
            out.append(f"    float {va} = {sa} * {sc0}, {vb} = {sb} * {sc1};")
        return (va, vb)

    def apply_diag(self, op: DiagonalGaugeOp, src: tuple[str, str], p: str, q: str, out: list[str]) -> tuple[str, str]:
        _ = p
        if op.folded_into_norm: return src
        if self.is_i8:
            raise NotImplementedError("TODO: unfolded DiagonalGaugeOp in CudaBackend(ExecCodomain.I8) without I2F; fold gauge into norm")
        va, vb, s = f"{q}_a", f"{q}_b", ("/" if op.inverse else "*")
        out.append(f"    float {va} = {src[0]} {s} {op.diag_buf}[lane * 2u], {vb} = {src[1]} {s} {op.diag_buf}[lane * 2u + 1u];")
        return (va, vb)

    def apply_ortho(self, op: OrthoTransformOp, src: tuple[str, str], p: str, q: str, out: list[str]) -> tuple[str, str]:
        _ = p
        if self.is_i8:
            raise NotImplementedError(f"TODO: OrthoTransformOp(kind={op.kind!r}) in CudaBackend(ExecCodomain.I8) without I2F; hoist basis with skip_fwht=True")
        (sa, sb), va, vb, m = src, f"{q}_a", f"{q}_b", op.rad_sign_mask & _MASK64
        if op.kind not in ("fwht64", "ifwht64", "rad_fwht64", "rad_ifwht64"):
            raise NotImplementedError(f"TODO: unsupported OrthoTransformOp(kind={op.kind!r}) in CudaBackend")
        fa, fb = va, vb
        out.append(f"    float {fa} = {sa}, {fb} = {sb};")
        w_s, lo_s = int(op.stratum_width), int(op.lane_offset)
        if 0 < w_s < 64:
            if (w_s & (w_s - 1)) != 0 or w_s < 2:
                raise ValueError(f"OrthoTransformOp compact stratum width must be a power of two in [2, 32], got {w_s}")
            hi_s = lo_s + w_s
            inv_sq = 1.0 / math.sqrt(float(w_s))
            lines = [
                f"    {{ uint32_t _g = (lane < {w_s}u) ? ({lo_s}u + lane) : 0u;",
                f"      float _ga = __shfl_sync(0xFFFFFFFFu, {fa}, (int)(_g >> 1u));",
                f"      float _gb = __shfl_sync(0xFFFFFFFFu, {fb}, (int)(_g >> 1u));",
                f"      float _v = (lane < {w_s}u) ? ((_g & 1u) ? _gb : _ga) : 0.0f;",
            ]
            if op.apply_pre_sign and m:
                lines.append(f"      if (({m}ULL >> lane) & 1ULL) _v = -_v;")
            mask = 1
            while mask < w_s:
                lines.append(f"      {{ float _p = {self._shfl('_v', mask)}; _v = (lane & {mask}u) ? (_p - _v) : (_v + _p); }}")
                mask <<= 1
            lines.append(f"      _v *= {inv_sq:.9e}f;")
            if op.apply_post_sign and m:
                lines.append(f"      if (({m}ULL >> lane) & 1ULL) _v = -_v;")
            lines.append(
                f"      bool _in0 = (lane * 2u >= {lo_s}u && lane * 2u < {hi_s}u), _in1 = (lane * 2u + 1u >= {lo_s}u && lane * 2u + 1u < {hi_s}u);\n"
                f"      float _o0 = __shfl_sync(0xFFFFFFFFu, _v, (int)(_in0 ? (lane * 2u - {lo_s}u) : 0u));\n"
                f"      float _o1 = __shfl_sync(0xFFFFFFFFu, _v, (int)(_in1 ? (lane * 2u + 1u - {lo_s}u) : 0u));\n"
                f"      if (_in0) {fa} = _o0; if (_in1) {fb} = _o1; }}"
            )
            out.append("\n".join(lines))
        else:
            if op.apply_pre_sign and m: out.append(f"    sm120_rad_sign_flip_pair({fa}, {fb}, {m}ULL, lane);")
            out.append(f"    fwht64_warp_pair({fa}, {fb}, lane);")
            if op.apply_post_sign and m: out.append(f"    sm120_rad_sign_flip_pair({fa}, {fb}, {m}ULL, lane);")
        return (va, vb)

    def combine_strata(self, op: CombineStrataOp, srcs: list[tuple[str, str]], p: str, q: str, out: list[str]) -> tuple[str, str]:
        _ = p
        va, vb, ot = f"{q}_a", f"{q}_b", self.out_ty
        if op.op == MicroOpKind.SELECT and len(srcs) >= 2 and op.selector:
            out.append(f"    {ot} {va} = {op.selector} ? {srcs[0][0]} : {srcs[1][0]}, {vb} = {op.selector} ? {srcs[0][1]} : {srcs[1][1]};")
        elif op.kind == CombineKind.BLOCK_SPLIT and op.stratum_ranges and len(op.stratum_ranges) == len(srcs):
            z = "0" if self.is_i8 else "0.0f"
            out.append(f"    {ot} {va} = {z}, {vb} = {z};")
            for (sa, sb), (lo, hi) in zip(srcs, op.stratum_ranges):
                out.append(f"    if (lane * 2u >= {lo}u && lane * 2u < {hi}u) {va} = {sa}; if (lane * 2u + 1u >= {lo}u && lane * 2u + 1u < {hi}u) {vb} = {sb};")
        elif op.kind == CombineKind.SPARSE_OUTLIER and op.sparse_k > 0 and op.sparse_idx_buf and op.sparse_val_buf:
            out.append(f"    {ot} {va} = {srcs[0][0]}, {vb} = {srcs[0][1]};")
            svdt = op.sparse_val_dtype
            if self.is_i8 and svdt != SparseValDtype.I8:
                raise NotImplementedError(f"TODO: SPARSE_OUTLIER with sparse_val_dtype={svdt!r} in CudaBackend(ExecCodomain.I8); requires SparseValDtype.I8")
            for si in range(int(op.sparse_k)):
                if self.is_i8:
                    sat_a = f"static_cast<int8_t>(max(-127, min(127, static_cast<int32_t>({va}) + static_cast<int32_t>(_sv))))" if op.saturate_i8 else f"static_cast<int8_t>({va} + _sv)"
                    sat_b = f"static_cast<int8_t>(max(-127, min(127, static_cast<int32_t>({vb}) + static_cast<int32_t>(_sv))))" if op.saturate_i8 else f"static_cast<int8_t>({vb} + _sv)"
                    out.append(f"    {{ uint32_t _si = (uint32_t){op.sparse_idx_buf}[{si}]; int8_t _sv = (int8_t){op.sparse_val_buf}[{si}]; if (_si == lane * 2u) {va} = {sat_a}; if (_si == lane * 2u + 1u) {vb} = {sat_b}; }}")
                else:
                    vexpr = f"{op.sparse_val_buf}[{si}]" if svdt == SparseValDtype.F32 else (f"float((int8_t){op.sparse_val_buf}[{si}])" if svdt == SparseValDtype.I8 else (f"fp8_e4m3_to_f32((uint8_t){op.sparse_val_buf}[{si}])" if svdt == SparseValDtype.FP8 else f"bf16_to_f32({op.sparse_val_buf}[{si}])"))
                    out.append(f"    {{ uint32_t _si = (uint32_t){op.sparse_idx_buf}[{si}]; float _sv = {vexpr}; if (_si == lane * 2u) {va} += _sv; if (_si == lane * 2u + 1u) {vb} += _sv; }}")
        elif op.op == MicroOpKind.FMA and len(srcs) >= 2 and op.residual_scale_buf:
            if self.is_i8:
                raise NotImplementedError("TODO: float residual FMA in CudaBackend(ExecCodomain.I8) without I2F; use integer dyadic rescale")
            out.append(f"    float {va} = fmaf({srcs[1][0]}, {op.residual_scale_buf}[0], {srcs[0][0]}), {vb} = fmaf({srcs[1][1]}, {op.residual_scale_buf}[0], {srcs[0][1]});")
        elif self.is_i8 and op.saturate_i8:
            sa_s, sb_s = " + ".join(f"(int32_t){s[0]}" for s in srcs) or "0", " + ".join(f"(int32_t){s[1]}" for s in srcs) or "0"
            out.append(f"    int8_t {va} = (int8_t)max(-127, min(127, {sa_s})), {vb} = (int8_t)max(-127, min(127, {sb_s}));")
        else:
            out.append(f"    {ot} {va} = ({ot})({' + '.join(s[0] for s in srcs) or '0'}), {vb} = ({ot})({' + '.join(s[1] for s in srcs) or '0'});")
        return (va, vb)

    def sparse_select(self, op: SparseSelectOp, src: tuple[str, str], p: str, q: str, out: list[str]) -> tuple[str, str]:
        _ = p
        if self.is_i8:
            if op.val_dtype != SparseValDtype.I8:
                raise NotImplementedError(f"TODO: SparseSelectOp(val_dtype={op.val_dtype!r}) in CudaBackend(ExecCodomain.I8); requires SparseValDtype.I8")
            sa, sb, va, vb = src[0], src[1], f"{q}_a", f"{q}_b"
            out.append(f"    int8_t {va} = {sa}, {vb} = {sb};")
            for ki in range(int(op.sparse_k)):
                out.append(
                    f"    {{ int32_t _aa = abs((int32_t){va}), _ab = abs((int32_t){vb}); int32_t _bm = (_ab > _aa) ? _ab : _aa; uint32_t _bi = (_ab > _aa) ? (lane * 2u + 1u) : (lane * 2u); int32_t _bv = (_ab > _aa) ? (int32_t){vb} : (int32_t){va};\n"
                    + "".join(f"      {{ int32_t _om = {self._shfl('_bm', m)}; uint32_t _oi = {self._shfl('_bi', m)}; int32_t _ov = {self._shfl('_bv', m)}; if (_om > _bm || (_om == _bm && _oi < _bi)) {{ _bm = _om; _bi = _oi; _bv = _ov; }} }}\n" for m in (16, 8, 4, 2, 1))
                    + f"      if (lane == 0u) {{ {op.idx_buf}[{ki}] = (uint8_t)_bi; {op.val_buf}[{ki}] = (int8_t)_bv; }}\n"
                    + f"      if (_bi == lane * 2u) {va} = 0; if (_bi == lane * 2u + 1u) {vb} = 0; }}"
                )
            return (va, vb)
        sa, sb, va, vb, svdt = src[0], src[1], f"{q}_a", f"{q}_b", op.val_dtype
        out.append(f"    float {va} = {sa}, {vb} = {sb};")
        for ki in range(int(op.sparse_k)):
            if svdt == SparseValDtype.F32:
                enc_st, rec_e = f"{op.val_buf}[{ki}] = _bv;", "_bv"
            elif svdt == SparseValDtype.FP8:
                enc_st, rec_e = f"float _rec = 0.0f; {op.val_buf}[{ki}] = f32_to_fp8_e4m3_rn(_bv, &_rec);", "_rec"
            elif svdt == SparseValDtype.I8:
                enc_st, rec_e = f"int32_t _qi = max(-128, min(127, (int32_t)rintf(_bv))); {op.val_buf}[{ki}] = (int8_t)_qi;", "float(_qi)"
            else:
                enc_st, rec_e = f"uint16_t _hb = f32_to_bf16_rn(_bv); {op.val_buf}[{ki}] = _hb;", "bf16_to_f32(_hb)"
            out.append(
                f"    {{ float _aa = fabsf({va}), _ab = fabsf({vb}); float _bm = (_ab > _aa) ? _ab : _aa; uint32_t _bi = (_ab > _aa) ? (lane * 2u + 1u) : (lane * 2u); float _bv = (_ab > _aa) ? {vb} : {va};\n"
                + "".join(f"      {{ float _om = {self._shfl('_bm', m)}; uint32_t _oi = {self._shfl('_bi', m)}; float _ov = {self._shfl('_bv', m)}; if (_om > _bm || (_om == _bm && _oi < _bi)) {{ _bm = _om; _bi = _oi; _bv = _ov; }} }}\n" for m in (16, 8, 4, 2, 1))
                + f"      float _sub = _bv; if (lane == 0u) {{ {op.idx_buf}[{ki}] = (uint8_t)_bi; {enc_st} _sub = {rec_e}; }}\n"
                + f"      _sub = __shfl_sync(0xFFFFFFFFu, _sub, 0); if (_bi == lane * 2u) {va} -= _sub; if (_bi == lane * 2u + 1u) {vb} -= _sub; }}"
            )
        return (va, vb)

    def quant_encode(self, op: QuantEncodeOp, src: tuple[str, str], p: str, q: str, out: list[str]) -> tuple[str, str]:
        _ = p
        sa, sb, va, vb, ak, pk = src[0], src[1], f"{q}_a", f"{q}_b", op.atom_kind, op.packing
        lo_s, w_s = int(op.lane_offset), int(op.stratum_width)
        is_compact = 0 < w_s < 64
        hi_s = lo_s + w_s

        def _c_store_elem(val0: str, val1: str, cast_ty: str) -> str:
            if not is_compact:
                return f"    {op.out_buf}[lane * 2u] = ({cast_ty}){val0}; {op.out_buf}[lane * 2u + 1u] = ({cast_ty}){val1};"
            return (
                f"    if (lane * 2u >= {lo_s}u && lane * 2u < {hi_s}u) {op.out_buf}[lane * 2u - {lo_s}u] = ({cast_ty}){val0};\n"
                f"    if (lane * 2u + 1u >= {lo_s}u && lane * 2u + 1u < {hi_s}u) {op.out_buf}[lane * 2u + 1u - {lo_s}u] = ({cast_ty}){val1};"
            )

        def _c_store_compact_bits(u0: str, u1: str, bw: int, tag: str) -> str:
            """Arbitrary (lo_s, w_s) warp-shuffle compact packer into exact bb_ws bytes (zero OOB, odd-offset safe)."""
            bb_ws = max(1, (w_s * bw + 7) // 8)
            vm = (1 << bw) - 1
            lines = [
                f"    {{ uint8_t* _{tag}_o8 = reinterpret_cast<uint8_t*>({op.out_buf});",
                f"      uint32_t _{tag}_u0 = (uint32_t)({u0}) & {vm}u, _{tag}_u1 = (uint32_t)({u1}) & {vm}u;",
                f"      auto _{tag}_get = [&](uint32_t _g) -> uint32_t {{",
                f"        uint32_t _gc = (_g < {hi_s}u) ? _g : 0u;",
                f"        uint32_t _a = __shfl_sync(0xFFFFFFFFu, _{tag}_u0, (int)(_gc >> 1u));",
                f"        uint32_t _b = __shfl_sync(0xFFFFFFFFu, _{tag}_u1, (int)(_gc >> 1u));",
                f"        return (_g < {hi_s}u) ? ((_gc & 1u) ? _b : _a) : 0u;",
                "      };",
            ]
            for p_off in ((0,) if bb_ws <= 32 else (0, 32)):
                lines.append(f"      {{ uint32_t _bi = lane + {p_off}u; uint32_t _bc = (_bi < {bb_ws}u) ? _bi : 0u;")
                if bw == 8:
                    lines.append(f"        uint32_t _by = _{tag}_get({lo_s}u + _bc) & 0xFFu;")
                elif bw == 4:
                    lines.append(f"        uint32_t _by = (_{tag}_get({lo_s}u + (_bc << 1u)) & 0xFu) | ((_{tag}_get({lo_s}u + (_bc << 1u) + 1u) & 0xFu) << 4u);")
                elif bw == 2:
                    lines.append(
                        f"        uint32_t _by = (_{tag}_get({lo_s}u + (_bc << 2u)) & 3u) | ((_{tag}_get({lo_s}u + (_bc << 2u) + 1u) & 3u) << 2u)"
                        f" | ((_{tag}_get({lo_s}u + (_bc << 2u) + 2u) & 3u) << 4u) | ((_{tag}_get({lo_s}u + (_bc << 2u) + 3u) & 3u) << 6u);"
                    )
                else:
                    lines.append(
                        f"        uint32_t _bp = _bc << 3u, _d0 = _bp / 6u, _sh = _bp - _d0 * 6u;"
                        f"        uint32_t _v0 = _{tag}_get({lo_s}u + _d0) & 63u, _v1 = _{tag}_get({lo_s}u + _d0 + 1u) & 63u;"
                        f"        uint32_t _by = ((_v0 >> _sh) | (_v1 << (6u - _sh))) & 0xFFu;"
                    )
                lines.append(f"        if (_bi < {bb_ws}u) _{tag}_o8[_bi] = (uint8_t)_by; }}")
            lines.append("    }")
            return "\n".join(lines)

        def _c_store_nib(val0: str, val1: str) -> str:
            if not is_compact:
                return f"    {op.out_buf}[lane] = (uint8_t)((({val0}) & 0xFu) | ((({val1}) & 0xFu) << 4u));"
            return _c_store_compact_bits(val0, val1, 4, f"{q}_n")

        if self.is_i8:
            if op.scale_buf:
                out.append(f"    (void){op.scale_buf};")
            if op.row_scale_buf:
                out.append(f"    (void){op.row_scale_buf};")
            if ak in (MicroAtom.INT8, MicroAtom.MIXED_RADIX_I8):
                out.append(_c_store_elem(f"(uint8_t){sa}", f"(uint8_t){sb}", "uint8_t") + f"\n    int8_t {va} = {sa}, {vb} = {sb};")
                return (va, vb)
            if ak == MicroAtom.INT4:
                out.append(
                    f"    int32_t {q}_i0 = max(-7, min(7, (int32_t){sa})), {q}_i1 = max(-7, min(7, (int32_t){sb}));\n"
                    + _c_store_nib(f"(uint32_t){q}_i0", f"(uint32_t){q}_i1") + "\n"
                    f"    int8_t {va} = (int8_t){q}_i0, {vb} = (int8_t){q}_i1;"
                )
                return (va, vb)
            if ak == MicroAtom.INT2:
                out.append(
                    f"    int32_t {q}_i0 = max(-1, min(1, (int32_t){sa})), {q}_i1 = max(-1, min(1, (int32_t){sb}));\n"
                    + (
                        _c_store_compact_bits(f"(uint32_t){q}_i0", f"(uint32_t){q}_i1", 2, f"{q}_i2")
                        if is_compact else
                        f"    uint32_t {q}_p4 = ((uint32_t){q}_i0 & 3u) | (((uint32_t){q}_i1 & 3u) << 2u), {q}_pn = {self._shfl(f'{q}_p4', 1)};\n"
                        f"    if ((lane & 1u) == 0u) {op.out_buf}[lane >> 1u] = (uint8_t)({q}_p4 | ({q}_pn << 4u));"
                    )
                    + f"\n    int8_t {va} = (int8_t){q}_i0, {vb} = (int8_t){q}_i1;"
                )
                return (va, vb)
            if ak == MicroAtom.INT6:
                out.append(
                    f"    int32_t {q}_i0 = max(-31, min(31, (int32_t){sa})), {q}_i1 = max(-31, min(31, (int32_t){sb}));\n"
                    + (
                        _c_store_compact_bits(f"(uint32_t)({q}_i0 + 31)", f"(uint32_t)({q}_i1 + 31)", 6, f"{q}_i6")
                        if is_compact else
                        f"    uint32_t {q}_p12 = (((uint32_t)({q}_i0 + 31)) & 63u) | ((((uint32_t)({q}_i1 + 31)) & 63u) << 6u), {q}_gl = lane & 7u, {q}_gb = (lane >> 3u) * 3u;\n"
                        f"    uint32_t {q}_x1 = {self._shfl(f'{q}_p12', 1)}, {q}_x2 = {self._shfl(f'{q}_p12', 2)}, {q}_x3 = {self._shfl(f'{q}_p12', 3)};\n"
                        f"    if ({q}_gl == 0u) {{ {op.out_buf}[{q}_gb] = {q}_p12 | ({q}_x1 << 12u) | (({q}_x2 & 0xFFu) << 24u); }}\n"
                        f"    if ({q}_gl == 3u) {{ uint32_t _p4 = {self._shfl(f'{q}_p12', 7)}, _p5 = {self._shfl(f'{q}_p12', 6)}; {op.out_buf}[{q}_gb + 1u] = ({q}_x1 >> 8u) | ({q}_p12 << 4u) | (_p4 << 16u) | ((_p5 & 0xFu) << 28u); }}\n"
                        f"    if ({q}_gl == 6u) {{ {op.out_buf}[{q}_gb + 2u] = ({q}_x3 >> 4u) | ({q}_p12 << 8u) | ({q}_x1 << 20u); }}"
                    )
                    + f"\n    int8_t {va} = (int8_t){q}_i0, {vb} = (int8_t){q}_i1;"
                )
                return (va, vb)
            raise NotImplementedError(f"TODO: QuantEncodeOp(atom_kind={ak!r}) in CudaBackend(ExecCodomain.I8) without I2F")

        if ak == MicroAtom.BF16 or (pk == Packing.U16 and ak != MicroAtom.LOG_RANGE):
            out.append(
                f"    uint16_t {q}_ra = f32_to_bf16_rn({sa}), {q}_rb = f32_to_bf16_rn({sb});\n"
                + _c_store_elem(f"{q}_ra", f"{q}_rb", "uint16_t") + "\n"
                f"    float {va} = bf16_to_f32({q}_ra), {vb} = bf16_to_f32({q}_rb);"
            )
        elif ak == MicroAtom.FP32 or pk == Packing.U32:
            out.append(
                _c_store_elem(f"__float_as_uint({sa})", f"__float_as_uint({sb})", "uint32_t") + "\n"
                f"    float {va} = {sa}, {vb} = {sb};"
            )
        elif ak in (MicroAtom.LUT16, MicroAtom.LUT_I8):
            out.append(
                f"    float {q}_am = warp_reduce_max(fmaxf(fabsf({sa}), fabsf({sb})));\n"
                f"    float {q}_sc = fmaxf({q}_am, 1e-7f), {q}_inv = 1.0f / {q}_sc;"
            )
            if op.scale_buf and op.scale_fmt != ScaleEncoding.NONE:
                out.append(f"    if (lane == 0u) {{ {self._sc_st(op.scale_buf, op.scale_fmt, f'{q}_sc')} }}")
            out.append(f"    float {q}_na = {sa} * {q}_inv, {q}_nb = {sb} * {q}_inv, {q}_coff = 0.0f;")
            enc_lut_fn = "sm120_lut4_encode" if int(op.lut_entries) <= 4 else "sm120_lut16_encode"
            if op.coset_buf and op.lattice_coset in ("e8", "d8", "d4"):
                c_sh = 2 if op.lattice_coset in ("e8", "d8") else 1
                c_msk = 3 if op.lattice_coset in ("e8", "d8") else 1
                sh_lines = " ".join(f"{q}_e0 += {self._shfl(f'{q}_e0', xm)}; {q}_e1 += {self._shfl(f'{q}_e1', xm)};" for xm in ((1, 2) if c_sh == 2 else (1,)))
                out.append(
                    f"    float {q}_r0a = 0.0f, {q}_r0b = 0.0f, {q}_r1a = 0.0f, {q}_r1b = 0.0f;\n"
                    f"    (void){enc_lut_fn}({q}_na, &{q}_r0a); (void){enc_lut_fn}({q}_nb, &{q}_r0b);\n"
                    f"    (void){enc_lut_fn}({q}_na - 0.0625f, &{q}_r1a); (void){enc_lut_fn}({q}_nb - 0.0625f, &{q}_r1b);\n"
                    f"    float {q}_d0a = {q}_na - {q}_r0a, {q}_d0b = {q}_nb - {q}_r0b, {q}_d1a = ({q}_na - 0.0625f) - {q}_r1a, {q}_d1b = ({q}_nb - 0.0625f) - {q}_r1b;\n"
                    f"    float {q}_e0 = {q}_d0a * {q}_d0a + {q}_d0b * {q}_d0b, {q}_e1 = {q}_d1a * {q}_d1a + {q}_d1b * {q}_d1b;\n"
                    f"    {sh_lines}\n"
                    f"    uint8_t {q}_cb = ({q}_e1 < {q}_e0) ? 1u : 0u; {q}_coff = {q}_cb ? 0.0625f : 0.0f;\n"
                    f"    if ((lane & {c_msk}u) == 0u) {{ {op.coset_buf}[lane >> {c_sh}u] = {q}_cb; }}\n"
                    f"    {q}_na -= {q}_coff; {q}_nb -= {q}_coff;"
                )
            out.append(
                f"    float {q}_r0 = 0.0f, {q}_r1 = 0.0f;\n"
                f"    uint32_t {q}_c0 = {enc_lut_fn}({q}_na, &{q}_r0), {q}_c1 = {enc_lut_fn}({q}_nb, &{q}_r1);\n"
                f"    float {va} = ({q}_r0 + {q}_coff) * {q}_sc, {vb} = ({q}_r1 + {q}_coff) * {q}_sc;"
            )
            if int(op.lut_entries) <= 4:
                if is_compact:
                    out.append(_c_store_compact_bits(f"{q}_c0", f"{q}_c1", 2, f"{q}_l4"))
                else:
                    out.append(
                        f"    uint32_t {q}_p4 = ({q}_c0 & 3u) | (({q}_c1 & 3u) << 2u), {q}_pn = {self._shfl(f'{q}_p4', 1)};\n"
                        f"    if ((lane & 1u) == 0u) {op.out_buf}[lane >> 1u] = (uint8_t)({q}_p4 | ({q}_pn << 4u));"
                    )
            else:
                out.append(_c_store_nib(f"{q}_c0", f"{q}_c1"))
        elif ak == MicroAtom.OZAKI_CRT_I8:
            layout = op.ozaki.layout(w_s)
            active_cp, k_eff, eff_bk = layout.channels, layout.width, layout.block
            is_cplx, is_unsigned = active_cp > 1, layout.affine
            n_oz_blks = k_eff // eff_bk
            m_prod, mod_plans = layout.modulus_plans
            sqrt_m, q_max = math.sqrt(m_prod), float(layout.peak)
            inv_bk = 1.0 / float(max(1, eff_bk))
            real_stride = eff_bk * active_cp
            out.append(f"    int32_t {q}_qi0 = 0, {q}_qi1 = 0; float {va} = 0.0f, {vb} = 0.0f;")
            for bi in range(n_oz_blks):
                b_lo = lo_s + bi * real_stride
                b_hi = min(hi_s, b_lo + real_stride)
                need_mask = is_compact or (n_oz_blks > 1)
                blk_lines = [f"    {{ bool _in0 = {'(lane * 2u >= ' + str(b_lo) + 'u && lane * 2u < ' + str(b_hi) + 'u)' if need_mask else 'true'}, _in1 = {'(lane * 2u + 1u >= ' + str(b_lo) + 'u && lane * 2u + 1u < ' + str(b_hi) + 'u)' if need_mask else 'true'};"]
                if is_unsigned:
                    blk_lines.append(
                        f"      float _ms = (_in0 ? {sa} : 0.0f) + (_in1 ? {sb} : 0.0f);\n"
                        + "".join(f"      _ms += {self._shfl('_ms', m)};\n" for m in (16, 8, 4, 2, 1))
                        + f"      float _mid = _ms * ({inv_bk:.9e}f), _ca = _in0 ? ({sa} - _mid) : 0.0f, _cb = _in1 ? ({sb} - _mid) : 0.0f;"
                    )
                else:
                    blk_lines.append(f"      float _mid = 0.0f, _ca = _in0 ? {sa} : 0.0f, _cb = _in1 ? {sb} : 0.0f;")
                blk_lines.append(
                    f"      float _bm = fmaxf(warp_reduce_max(fmaxf(fabsf(_ca), fabsf(_cb))), 1e-12f);\n"
                    f"      float _rsc = _bm * ({1.0 / q_max:.9e}f), _inv = {q_max:.9e}f / _bm, _rsce = _rsc * {sqrt_m:.9e}f;\n"
                    f"      float _r0 = rintf(fminf({q_max:.9e}f, fmaxf({-q_max:.9e}f, _ca * _inv)));\n"
                    f"      float _r1 = rintf(fminf({q_max:.9e}f, fmaxf({-q_max:.9e}f, _cb * _inv)));\n"
                    f"      float _rc0 = _r0 * _rsc, _rc1 = _r1 * _rsc;\n"
                    f"      if (_in0) {{ {q}_qi0 = (int32_t)_r0; {va} = _rc0 + _mid; }}\n"
                    f"      if (_in1) {{ {q}_qi1 = (int32_t)_r1; {vb} = _rc1 + _mid; }}"
                )
                if op.scale_buf:
                    if is_unsigned:
                        blk_lines.append(
                            "      float _sumc = _rc0 + _rc1;\n"
                            + "".join(f"      _sumc += {self._shfl('_sumc', m)};\n" for m in (16, 8, 4, 2, 1))
                            + f"      if (lane == 0u) {{ {op.scale_buf}[{bi}] = _rsce; {op.scale_buf}[{n_oz_blks + bi}] = _mid; {op.scale_buf}[{2 * n_oz_blks + bi}] = _sumc; }}"
                        )
                    else:
                        blk_lines.append(f"      if (lane == 0u) {{ {op.scale_buf}[{bi}] = _rsce; }}")
                blk_lines.append("    }")
                out.append("\n".join(blk_lines))
            if is_cplx:
                out.append(
                    f"    {{ auto _{q}_cq = [&](uint32_t _g) -> int32_t {{\n"
                    f"        uint32_t _gc = (_g < {hi_s}u) ? _g : 0u;\n"
                    f"        int32_t _a = __shfl_sync(0xFFFFFFFFu, {q}_qi0, (int)(_gc >> 1u));\n"
                    f"        int32_t _b = __shfl_sync(0xFFFFFFFFu, {q}_qi1, (int)(_gc >> 1u));\n"
                    f"        return (_g < {hi_s}u) ? ((_gc & 1u) ? _b : _a) : 0;\n"
                    f"      }};\n"
                    f"      uint32_t _{q}_kc = (lane < {k_eff}u) ? lane : 0u;\n"
                    + "\n".join(f"      int32_t _{q}_q{t_c} = _{q}_cq({lo_s}u + _{q}_kc * {active_cp}u + {t_c}u);" for t_c in range(active_cp))
                )
                for mi_idx, pl in enumerate(mod_plans):
                    mi, half_m = int(pl.modulus), int(pl.half)
                    for r_idx in range(active_cp):
                        s_base = (mi_idx * active_cp + r_idx) * k_eff
                        lin_e = " + ".join(f"(_{q}_q{t_c} * {int(pl.fwd_ntt_roots[r_idx][t_c])})" for t_c in range(active_cp))
                        out.append(f"      if (lane < {k_eff}u) {op.out_buf}[{s_base}u + lane] = (int8_t)((({lin_e}) % {mi} + {mi + half_m}) % {mi} - {half_m});")
                out.append("    }")
            else:
                slice_stride = w_s if is_compact else 64
                for mi_idx, pl in enumerate(mod_plans):
                    mi, half_m = int(pl.modulus), int(pl.half)
                    s_base = mi_idx * slice_stride
                    if is_compact:
                        out.append(
                            f"    if (lane * 2u >= {lo_s}u && lane * 2u < {hi_s}u) {op.out_buf}[{s_base}u + lane * 2u - {lo_s}u] = (int8_t)((({q}_qi0 % {mi}) + {mi + half_m}) % {mi} - {half_m});\n"
                            f"    if (lane * 2u + 1u >= {lo_s}u && lane * 2u + 1u < {hi_s}u) {op.out_buf}[{s_base}u + lane * 2u + 1u - {lo_s}u] = (int8_t)((({q}_qi1 % {mi}) + {mi + half_m}) % {mi} - {half_m});"
                        )
                    else:
                        out.append(
                            f"    {op.out_buf}[{s_base}u + lane * 2u] = (int8_t)((({q}_qi0 % {mi}) + {mi + half_m}) % {mi} - {half_m});\n"
                            f"    {op.out_buf}[{s_base}u + lane * 2u + 1u] = (int8_t)((({q}_qi1 % {mi}) + {mi + half_m}) % {mi} - {half_m});"
                        )
        elif ak in (MicroAtom.INT8, MicroAtom.INT6, MicroAtom.INT4, MicroAtom.MIXED_RADIX_I8):
            qm, _, _ = _sym_int_quant_params(ak, int(op.bias))
            self._sym_quant(sa, sb, va, vb, q, qm, op.scale_buf, op.scale_fmt, out)
            if ak in (MicroAtom.INT8, MicroAtom.MIXED_RADIX_I8):
                out.append(_c_store_elem(f"(int8_t){q}_i0", f"(int8_t){q}_i1", "uint8_t"))
            elif ak == MicroAtom.INT4:
                out.append(_c_store_nib(f"(uint32_t){q}_i0", f"(uint32_t){q}_i1"))
            else:
                if is_compact:
                    out.append(_c_store_compact_bits(f"(uint32_t)({q}_i0 + 31)", f"(uint32_t)({q}_i1 + 31)", 6, f"{q}_i6"))
                else:
                    out.append(
                        f"    uint32_t {q}_p12 = (((uint32_t)({q}_i0 + 31)) & 63u) | ((((uint32_t)({q}_i1 + 31)) & 63u) << 6u), {q}_gl = lane & 7u, {q}_gb = (lane >> 3u) * 3u;\n"
                        f"    uint32_t {q}_x1 = {self._shfl(f'{q}_p12', 1)}, {q}_x2 = {self._shfl(f'{q}_p12', 2)}, {q}_x3 = {self._shfl(f'{q}_p12', 3)};\n"
                        f"    if ({q}_gl == 0u) {{ {op.out_buf}[{q}_gb] = {q}_p12 | ({q}_x1 << 12u) | (({q}_x2 & 0xFFu) << 24u); }}\n"
                        f"    if ({q}_gl == 3u) {{ uint32_t _p4 = {self._shfl(f'{q}_p12', 7)}, _p5 = {self._shfl(f'{q}_p12', 6)}; {op.out_buf}[{q}_gb + 1u] = ({q}_x1 >> 8u) | ({q}_p12 << 4u) | (_p4 << 16u) | ((_p5 & 0xFu) << 28u); }}\n"
                        f"    if ({q}_gl == 6u) {{ {op.out_buf}[{q}_gb + 2u] = ({q}_x3 >> 4u) | ({q}_p12 << 8u) | ({q}_x1 << 20u); }}"
                    )
        elif ak in (MicroAtom.INT4_ASYM, MicroAtom.LOG_RANGE):
            bw = max(1, min(16, int(op.bitwidth)))
            qmax_i = (1 << bw) - 1
            if is_compact:
                out.append(
                    f"    bool {q}_in0 = (lane * 2u >= {lo_s}u && lane * 2u < {hi_s}u), {q}_in1 = (lane * 2u + 1u >= {lo_s}u && lane * 2u + 1u < {hi_s}u);\n"
                    f"    float {q}_mn = warp_reduce_min(fminf({q}_in0 ? {sa} : 1e30f, {q}_in1 ? {sb} : 1e30f));\n"
                    f"    float {q}_mx = warp_reduce_max(fmaxf({q}_in0 ? {sa} : -1e30f, {q}_in1 ? {sb} : -1e30f));"
                )
            else:
                out.append(f"    float {q}_mn = warp_reduce_min(fminf({sa}, {sb})), {q}_mx = warp_reduce_max(fmaxf({sa}, {sb}));")
            out.append(
                f"    float {q}_rng = {q}_mx - {q}_mn, {q}_sc = ({q}_rng > 1e-12f) ? ({q}_rng / {float(qmax_i)}f) : 0.0f;\n"
                f"    float {q}_inv = ({q}_rng > 1e-12f) ? ({float(qmax_i)}f / {q}_rng) : 0.0f;\n"
                f"    float {q}_sc_r = {q}_sc, {q}_zp_r = {q}_mn;"
            )
            if op.scale_buf and op.scale_fmt != ScaleEncoding.NONE:
                out.append(
                    f"    __half {q}_sch = f32_to_f16_rn({q}_sc), {q}_zph = f32_to_f16_rn({q}_mn);\n"
                    f"    {q}_sc_r = __half2float({q}_sch); {q}_zp_r = __half2float({q}_zph);\n"
                    f"    if (lane == 0u) {{ *reinterpret_cast<__half*>(&{op.scale_buf}[0]) = {q}_sch; *reinterpret_cast<__half*>(&{op.scale_buf}[1]) = {q}_zph; }}"
                )
            out.append(
                f"    uint32_t {q}_q0 = (uint32_t)max(0, min({qmax_i}, (int32_t)rintf(({sa} - {q}_mn) * {q}_inv))), {q}_q1 = (uint32_t)max(0, min({qmax_i}, (int32_t)rintf(({sb} - {q}_mn) * {q}_inv)));\n"
                f"    float {va} = fmaf(float({q}_q0), {q}_sc_r, {q}_zp_r), {vb} = fmaf(float({q}_q1), {q}_sc_r, {q}_zp_r);"
            )
            if pk == Packing.NIBBLE:
                out.append(_c_store_nib(f"{q}_q0", f"{q}_q1"))
            elif pk == Packing.U16:
                out.append(_c_store_elem(f"{q}_q0", f"{q}_q1", "uint16_t"))
            else:
                out.append(_c_store_elem(f"{q}_q0", f"{q}_q1", "uint8_t"))
        elif ak == MicroAtom.NVFP4:
            if is_compact:
                n_sub = max(1, (w_s + 15) // 16)
                out.append(f"    float {q}_bm = warp_reduce_max(fmaxf(fabsf({sa}), fabsf({sb})));")
                if op.row_scale_buf and op.global_scale_mode != GlobalScaleMode.NONE:
                    out.append(
                        f"    float {q}_gsc = {q}_bm * (1.0f / (6.0f * 448.0f));\n"
                        f"    float {q}_inv6g = ({q}_bm > 1e-12f) ? (448.0f / {q}_bm) : 0.0f;\n"
                        f"    if (lane == 0u) {op.row_scale_buf}[0] = {q}_gsc;"
                    )
                else:
                    out.append(f"    float {q}_gsc = 1.0f, {q}_inv6g = (1.0f / 6.0f);")
                out.append(f"    float {q}_eff0 = 0.0f, {q}_eff1 = 0.0f;")
                for si in range(n_sub):
                    s_lo, s_hi = lo_s + si * 16, min(hi_s, lo_s + (si + 1) * 16)
                    out.append(
                        f"    {{ bool _i0 = (lane * 2u >= {s_lo}u && lane * 2u < {s_hi}u), _i1 = (lane * 2u + 1u >= {s_lo}u && lane * 2u + 1u < {s_hi}u);\n"
                        f"      float _sm = warp_reduce_max(fmaxf(_i0 ? fabsf({sa}) : 0.0f, _i1 ? fabsf({sb}) : 0.0f));\n"
                        f"      float _srec = 0.0f; uint8_t _su8 = f32_to_fp8_e4m3_rn(_sm * {q}_inv6g, &_srec);\n"
                        + (f"      if (lane == 0u) {op.scale_buf}[{si}u] = _su8;\n" if op.scale_buf else "")
                        + f"      float _ef = _srec * {q}_gsc; if (_i0) {q}_eff0 = _ef; if (_i1) {q}_eff1 = _ef; }}"
                    )
                out.append(
                    f"    float {q}_ie0 = ({q}_eff0 > 1e-20f) ? (1.0f / {q}_eff0) : 0.0f, {q}_ie1 = ({q}_eff1 > 1e-20f) ? (1.0f / {q}_eff1) : 0.0f;\n"
                    f"    float {q}_r0 = 0.0f, {q}_r1 = 0.0f;\n"
                    f"    uint32_t {q}_n0 = f32_to_fp4_e2m1({sa} * {q}_ie0, &{q}_r0), {q}_n1 = f32_to_fp4_e2m1({sb} * {q}_ie1, &{q}_r1);\n"
                    f"    float {va} = {q}_r0 * {q}_eff0, {vb} = {q}_r1 * {q}_eff1;\n"
                    + _c_store_nib(f"{q}_n0", f"{q}_n1")
                )
            else:
                out.append(
                    f"    float {q}_sbm = fmaxf(fabsf({sa}), fabsf({sb})); "
                    + " ".join(f"{q}_sbm = fmaxf({q}_sbm, {self._shfl(f'{q}_sbm', m)});" for m in (4, 2, 1))
                )
                if op.row_scale_buf and op.global_scale_mode != GlobalScaleMode.NONE:
                    out.append(
                        f"    float {q}_bm = warp_reduce_max({q}_sbm);\n"
                        f"    float {q}_gsc = {q}_bm * (1.0f / (6.0f * 448.0f));\n"
                        f"    float {q}_sbt = ({q}_bm > 1e-12f) ? ({q}_sbm * (448.0f / {q}_bm)) : 0.0f;\n"
                        f"    float {q}_sb_rec = 0.0f; uint8_t {q}_sb_u8 = f32_to_fp8_e4m3_rn({q}_sbt, &{q}_sb_rec);\n"
                        f"    float {q}_eff = {q}_sb_rec * {q}_gsc, {q}_ie = ({q}_eff > 1e-20f) ? (1.0f / {q}_eff) : 0.0f;\n"
                        f"    if (lane == 0u) {op.row_scale_buf}[0] = {q}_gsc;"
                    )
                else:
                    out.append(
                        f"    float {q}_eff = 0.0f; uint8_t {q}_sb_u8 = f32_to_fp8_e4m3_rn({q}_sbm * (1.0f / 6.0f), &{q}_eff);\n"
                        f"    float {q}_ie = ({q}_eff > 1e-20f) ? (1.0f / {q}_eff) : 0.0f;"
                    )
                if op.scale_buf:
                    out.append(f"    if ((lane & 7u) == 0u) {op.scale_buf}[lane >> 3u] = {q}_sb_u8;")
                out.append(
                    f"    float {q}_r0 = 0.0f, {q}_r1 = 0.0f;\n"
                    f"    uint32_t {q}_n0 = f32_to_fp4_e2m1({sa} * {q}_ie, &{q}_r0), {q}_n1 = f32_to_fp4_e2m1({sb} * {q}_ie, &{q}_r1);\n"
                    f"    float {va} = {q}_r0 * {q}_eff, {vb} = {q}_r1 * {q}_eff;\n"
                    + _c_store_nib(f"{q}_n0", f"{q}_n1")
                )
        elif ak == MicroAtom.MXFP8:
            if is_compact:
                n_sub = max(1, (w_s + 31) // 32)
                out.append(f"    float {q}_sc0 = 1.0f, {q}_sc1 = 1.0f;")
                for si in range(n_sub):
                    s_lo, s_hi = lo_s + si * 32, min(hi_s, lo_s + (si + 1) * 32)
                    out.append(
                        f"    {{ bool _i0 = (lane * 2u >= {s_lo}u && lane * 2u < {s_hi}u), _i1 = (lane * 2u + 1u >= {s_lo}u && lane * 2u + 1u < {s_hi}u);\n"
                        f"      float _sm = warp_reduce_max(fmaxf(_i0 ? fabsf({sa}) : 0.0f, _i1 ? fabsf({sb}) : 0.0f));\n"
                        f"      uint32_t _e8 = (_sm > 1e-20f) ? max(1u, min(254u, ((__float_as_uint(_sm * (1.0f / 448.0f)) + 8388607u) >> 23u) & 255u)) : 127u;\n"
                        + (f"      if (lane == 0u) {op.scale_buf}[{si}u] = (uint8_t)_e8;\n" if op.scale_buf else "")
                        + f"      float _sf = __uint_as_float(_e8 << 23u); if (_i0) {q}_sc0 = _sf; if (_i1) {q}_sc1 = _sf; }}"
                    )
                out.append(
                    f"    float {q}_r0 = 0.0f, {q}_r1 = 0.0f;\n"
                    f"    uint8_t {q}_e0 = f32_to_fp8_e4m3_rn({sa} / {q}_sc0, &{q}_r0), {q}_e1 = f32_to_fp8_e4m3_rn({sb} / {q}_sc1, &{q}_r1);\n"
                    + _c_store_elem(f"{q}_e0", f"{q}_e1", "uint8_t") + "\n"
                    f"    float {va} = {q}_r0 * {q}_sc0, {vb} = {q}_r1 * {q}_sc1;"
                )
            else:
                out.append(
                    f"    float {q}_sbm = fmaxf(fabsf({sa}), fabsf({sb})); "
                    + " ".join(f"{q}_sbm = fmaxf({q}_sbm, {self._shfl(f'{q}_sbm', m)});" for m in (8, 4, 2, 1)) + "\n"
                    f"    uint32_t {q}_e8 = ({q}_sbm > 1e-20f) ? max(1u, min(254u, ((__float_as_uint({q}_sbm * (1.0f / 448.0f)) + 8388607u) >> 23u) & 255u)) : 127u;\n"
                    f"    float {q}_sc = __uint_as_float({q}_e8 << 23u), {q}_inv = 1.0f / {q}_sc;\n"
                    f"    float {q}_r0 = 0.0f, {q}_r1 = 0.0f;\n"
                    f"    uint8_t {q}_e0 = f32_to_fp8_e4m3_rn({sa} * {q}_inv, &{q}_r0), {q}_e1 = f32_to_fp8_e4m3_rn({sb} * {q}_inv, &{q}_r1);\n"
                    + _c_store_elem(f"{q}_e0", f"{q}_e1", "uint8_t") + "\n"
                    f"    float {va} = {q}_r0 * {q}_sc, {vb} = {q}_r1 * {q}_sc;"
                )
                if op.scale_buf:
                    out.append(f"    if ((lane & 15u) == 0u) {op.scale_buf}[lane >> 4u] = (uint8_t){q}_e8;")
        elif ak in (MicroAtom.RANS_I8, MicroAtom.MEALY_RANS_I8) and op.rans_states_buf and op.rans_counts_buf and op.rans_lut_buf:
            is_mealy = ak == MicroAtom.MEALY_RANS_I8
            out.append(
                f"    float {q}_mx = warp_reduce_max(fmaxf(fabsf({sa}), fabsf({sb})));\n"
                f"    float {q}_sc = ({q}_mx > 1e-12f) ? ({q}_mx / 7.0f) : 0.0f, {q}_inv = ({q}_mx > 1e-12f) ? (7.0f / {q}_mx) : 0.0f, {q}_sc_r = {q}_sc;"
            )
            if op.scale_buf and op.scale_fmt != ScaleEncoding.NONE:
                if op.scale_fmt == ScaleEncoding.FP16:
                    out.append(f"    __half {q}_sch = f32_to_f16_rn({q}_sc); {q}_sc_r = __half2float({q}_sch); if (lane == 0u) {{ *reinterpret_cast<__half*>(&{op.scale_buf}[0]) = {q}_sch; }}")
                else:
                    out.append(f"    if (lane == 0u) {{ {op.scale_buf}[0] = {q}_sc; }}")
            lat_off_c = "0.0f"
            if op.coset_buf and op.lattice_coset in ("e8", "d8", "d4"):
                c_sh = 2 if op.lattice_coset in ("e8", "d8") else 1
                c_msk = 3 if op.lattice_coset in ("e8", "d8") else 1
                sh_lines = " ".join(f"{q}_e0 += {self._shfl(f'{q}_e0', xm)}; {q}_e1 += {self._shfl(f'{q}_e1', xm)};" for xm in ((1, 2) if c_sh == 2 else (1,)))
                out.append(
                    f"    float {q}_ca0 = {sa} * {q}_inv, {q}_cb0 = {sb} * {q}_inv;\n"
                    f"    float {q}_d0a = {q}_ca0 - rintf({q}_ca0), {q}_d0b = {q}_cb0 - rintf({q}_cb0);\n"
                    f"    float {q}_d1a = ({q}_ca0 - 0.0625f) - rintf({q}_ca0 - 0.0625f), {q}_d1b = ({q}_cb0 - 0.0625f) - rintf({q}_cb0 - 0.0625f);\n"
                    f"    float {q}_e0 = {q}_d0a * {q}_d0a + {q}_d0b * {q}_d0b, {q}_e1 = {q}_d1a * {q}_d1a + {q}_d1b * {q}_d1b;\n"
                    f"    {sh_lines}\n"
                    f"    uint8_t {q}_cb = ({q}_e1 < {q}_e0) ? 1u : 0u; float {q}_coff = {q}_cb ? 0.0625f : 0.0f;\n"
                    f"    if ((lane & {c_msk}u) == 0u) {{ {op.coset_buf}[lane >> {c_sh}u] = {q}_cb; }}"
                )
                lat_off_c = f"{q}_coff"
            lut0_c = ", ".join(f"{v}u" for v in _RANS_LUT_0)
            lut1_c = ", ".join(f"{v}u" for v in _RANS_LUT_1)
            fsh0_c = ", ".join(f"{v}u" for v in _RANS_FSH_0)
            cum0_c = ", ".join(f"{v}u" for v in _RANS_CUM_0)
            fsh1_c = ", ".join(f"{v}u" for v in _RANS_FSH_1)
            cum1_c = ", ".join(f"{v}u" for v in _RANS_CUM_1)
            out.append(
                f"    constexpr uint32_t {q}_fsh0[15] = {{{fsh0_c}}}, {q}_cum0[15] = {{{cum0_c}}}, {q}_lut0[32] = {{{lut0_c}}};\n"
                + (f"    constexpr uint32_t {q}_fsh1[15] = {{{fsh1_c}}}, {q}_cum1[15] = {{{cum1_c}}}, {q}_lut1[32] = {{{lut1_c}}};\n" if is_mealy else "")
                + f"    int32_t {q}_q0 = max(-7, min(7, (int32_t)rintf({sa} * {q}_inv - {lat_off_c}))), {q}_q1 = max(-7, min(7, (int32_t)rintf({sb} * {q}_inv - {lat_off_c})));\n"
                f"    uint32_t {q}_s0 = (uint32_t)({q}_q0 + 7), {q}_s1 = (uint32_t)({q}_q1 + 7);\n"
                + (
                    f"    uint32_t {q}_f1sh = ({q}_q0 < 0) ? {q}_fsh1[{q}_s1] : {q}_fsh0[{q}_s1], {q}_c1 = ({q}_q0 < 0) ? {q}_cum1[{q}_s1] : {q}_cum0[{q}_s1];\n"
                    if is_mealy else f"    uint32_t {q}_f1sh = {q}_fsh0[{q}_s1], {q}_c1 = {q}_cum0[{q}_s1];\n"
                )
                + f"    uint32_t {q}_f1 = 1u << {q}_f1sh, {q}_f0sh = {q}_fsh0[{q}_s0], {q}_f0 = 1u << {q}_f0sh, {q}_c0 = {q}_cum0[{q}_s0];\n"
                f"    uint32_t {q}_x = (({_RANS_L}u >> {q}_f1sh) << 5u) + {q}_c1 + ({_RANS_L}u & ({q}_f1 - 1u));\n"
                f"    uint16_t {q}_w16 = 0u, {q}_c16 = 0u;\n"
                f"    if ({q}_x >= ({q}_f0 << 11u)) {{ {q}_w16 = (uint16_t)({q}_x & 0xFFu); {q}_x >>= 8u; {q}_c16 = 1u; }}\n"
                f"    {q}_x = (({q}_x >> {q}_f0sh) << 5u) + {q}_c0 + ({q}_x & ({q}_f0 - 1u));\n"
                f"    {op.rans_states_buf}[lane] = {q}_x; {op.out_buf}[lane] = {q}_w16; {op.rans_counts_buf}[lane] = {q}_c16;\n"
                f"    {op.rans_lut_buf}[lane] = {q}_lut0[lane];"
                + (f" {op.rans_lut_buf}[32u + lane] = {q}_lut1[lane];" if is_mealy else "") + "\n"
                f"    float {va} = (float({q}_q0) + {lat_off_c}) * {q}_sc_r, {vb} = (float({q}_q1) + {lat_off_c}) * {q}_sc_r;"
            )
        else:
            out.append(_c_store_elem(f"(int8_t){sa}", f"(int8_t){sb}", "uint8_t") + f"\n    float {va} = {sa}, {vb} = {sb};")
        return (va, vb)

    def radix_pack(self, op: RadixPackOp, src: tuple[str, str], p: str, q: str, out: list[str]) -> tuple[str, str]:
        _ = p
        va, vb = f"{q}_a", f"{q}_b"
        sfmt = op.scale_fmt if op.scale_buf else ScaleEncoding.NONE
        cty = "uint32_t" if int(op.hw_w_bits) > 16 else ("uint16_t" if int(op.hw_w_bits) == 16 else "uint8_t")
        if op.mr_unsigned_dense and op.mr_radices:
            rads = tuple(max(2, int(r)) for r in op.mr_radices)
            strides: list[int] = []
            st_c = 1
            for rv_i in rads:
                strides.append(st_c); st_c *= rv_i
            rv_expr = getattr(self, "row_var", None) or "0u"
            st_arr = ", ".join(f"{sv}u" for sv in strides)
            rd_arr = ", ".join(f"{rv}u" for rv in rads)
            hf_arr = ", ".join(f"{0.5 * float(rv - 1):.1f}f" for rv in rads)
            out.append(
                f"    constexpr uint32_t {q}_st[{len(rads)}] = {{{st_arr}}}, {q}_rd[{len(rads)}] = {{{rd_arr}}};\n"
                f"    constexpr float {q}_hf[{len(rads)}] = {{{hf_arr}}};\n"
                f"    uint32_t {q}_mrl = ((uint32_t)({rv_expr})) % {len(rads)}u;\n"
                f"    uint32_t {q}_bv = {q}_rd[{q}_mrl];\n"
                f"    float {q}_hv = {q}_hf[{q}_mrl], {q}_rm1 = float({q}_bv - 1u), {q}_sc = 1e-7f;\n"
                f"    if ({q}_bv <= 5u) {{\n"
                f"        float {q}_sq = {src[0]} * {src[0]} + {src[1]} * {src[1]};\n"
                f"        for (int _off = 16; _off > 0; _off >>= 1) {q}_sq += __shfl_xor_sync(0xFFFFFFFFu, {q}_sq, _off);\n"
                f"        float {q}_sc0 = fmaxf(sqrtf({q}_sq * (1.0f / 64.0f)) * (1.8f / fmaxf({q}_hv, 0.5f)), 1e-7f);\n"
                f"        float {q}_q0a = fminf({q}_rm1, fmaxf(0.0f, rintf({src[0]} / {q}_sc0 + {q}_hv))) - {q}_hv;\n"
                f"        float {q}_q0b = fminf({q}_rm1, fmaxf(0.0f, rintf({src[1]} / {q}_sc0 + {q}_hv))) - {q}_hv;\n"
                f"        float {q}_nm = {src[0]} * {q}_q0a + {src[1]} * {q}_q0b, {q}_dn = {q}_q0a * {q}_q0a + {q}_q0b * {q}_q0b;\n"
                f"        for (int _off = 16; _off > 0; _off >>= 1) {{ {q}_nm += __shfl_xor_sync(0xFFFFFFFFu, {q}_nm, _off); {q}_dn += __shfl_xor_sync(0xFFFFFFFFu, {q}_dn, _off); }}\n"
                f"        {q}_sc = fmaxf({q}_nm / fmaxf({q}_dn, 1.0f), 1e-7f);\n"
                f"    }} else {{\n"
                f"        float {q}_mx = warp_reduce_max(fmaxf(fabsf({src[0]}), fabsf({src[1]})));\n"
                f"        {q}_sc = fmaxf({q}_mx / fmaxf({q}_hv, 0.5f), 1e-7f);\n"
                f"    }}\n"
                f"    float {q}_sc_r = {q}_sc;"
            )
            if op.scale_buf and sfmt != ScaleEncoding.NONE:
                if sfmt == ScaleEncoding.FP16:
                    out.append(
                        f"    __half {q}_sch = f32_to_f16_rn({q}_sc); {q}_sc_r = __half2float({q}_sch);\n"
                        f"    if (lane == 0u) {{ *reinterpret_cast<__half*>(&{op.scale_buf}[0]) = {q}_sch; }}"
                    )
                else:
                    out.append(f"    if (lane == 0u) {{ {op.scale_buf}[0] = {q}_sc; }}")
            out.append(
                f"    float {q}_inv = 1.0f / {q}_sc_r;\n"
                f"    float {q}_u0f = fminf({q}_rm1, fmaxf(0.0f, rintf({src[0]} * {q}_inv + {q}_hv))),\n"
                f"          {q}_u1f = fminf({q}_rm1, fmaxf(0.0f, rintf({src[1]} * {q}_inv + {q}_hv)));\n"
                f"    uint32_t {q}_pk0 = ((uint32_t){q}_u0f) * {q}_st[{q}_mrl], {q}_pk1 = ((uint32_t){q}_u1f) * {q}_st[{q}_mrl];\n"
                f"    {op.out_buf}[lane * 2u] = ({cty}){q}_pk0; {op.out_buf}[lane * 2u + 1u] = ({cty}){q}_pk1;\n"
                f"    float {va} = ({q}_u0f - {q}_hv) * {q}_sc_r, {vb} = ({q}_u1f - {q}_hv) * {q}_sc_r;"
            )
            return (va, vb)
        self._sym_quant(src[0], src[1], va, vb, q, float(max(1, int(op.q_w_max))), op.scale_buf, sfmt, out)
        s_cty = "uint32_t" if int(op.hw_w_bits) > 16 else ("uint16_t" if int(op.hw_w_bits) == 16 else "int8_t")
        out.append(f"    {op.out_buf}[lane * 2u] = ({s_cty}){q}_i0; {op.out_buf}[lane * 2u + 1u] = ({s_cty}){q}_i1;")
        return (va, vb)

    def mmse_gain(self, op: MmseGainOp, orig: tuple[str, str], recon: tuple[str, str], q: str, out: list[str]) -> tuple[str, str]:
        (oa, ob), (ra, rb) = orig, recon
        va, vb = f"{q}_a", f"{q}_b"
        if op.fixed_unit:
            out.append(f"    if (lane == 0u) {{ {op.gain_buf}[0] = 1.0f; }}")
            return recon
        out.append(
            f"    float {q}_num = {oa} * {ra} + {ob} * {rb}, {q}_den = {ra} * {ra} + {rb} * {rb};\n"
            f"    for (int _off = 16; _off > 0; _off >>= 1) {{ {q}_num += __shfl_xor_sync(0xFFFFFFFFu, {q}_num, _off); {q}_den += __shfl_xor_sync(0xFFFFFFFFu, {q}_den, _off); }}\n"
            f"    float {q}_g = ({q}_den > 1e-12f) ? ({q}_num / {q}_den) : 1.0f;\n"
            f"    if (lane == 0u) {{ {op.gain_buf}[0] = {q}_g; }}\n"
            f"    float {va} = {ra} * {q}_g, {vb} = {rb} * {q}_g;"
        )
        return (va, vb)

    def radix_unpack(self, op: RadixUnpackOp, src: tuple[str, str], q: str, out: list[str]) -> tuple[str, str]:
        va, vb = f"{q}_a", f"{q}_b"
        wt = float(int(op.base_a) ** int(op.slot_u) * int(op.base_w) ** int(op.slot_v))
        out.append(f"    float {va} = {src[0]} * {1.0 / max(1.0, wt)}f, {vb} = {src[1]} * {1.0 / max(1.0, wt)}f;")
        return (va, vb)

    def residual_sub(self, op: ResidualSubOp, lhs: tuple[str, str], rhs: tuple[str, str], q: str, out: list[str]) -> tuple[str, str]:
        _ = op
        va, vb = f"{q}_a", f"{q}_b"
        if self.is_i8:
            out.append(f"    int8_t {va} = static_cast<int8_t>(max(-127, min(127, (int32_t){lhs[0]} - (int32_t){rhs[0]}))), {vb} = static_cast<int8_t>(max(-127, min(127, (int32_t){lhs[1]} - (int32_t){rhs[1]})));")
            return (va, vb)
        out.append(f"    float {va} = {lhs[0]} - {rhs[0]}, {vb} = {lhs[1]} - {rhs[1]};")
        return (va, vb)

    def slice_stratum(self, op: SliceStratumOp, src: tuple[str, str], p: str, q: str, out: list[str]) -> tuple[str, str]:
        _ = p
        va, vb, lo, hi = f"{q}_a", f"{q}_b", int(op.col_start), int(op.col_start) + int(op.col_width)
        ot, z = (self.out_ty, "0" if self.is_i8 else "0.0f")
        out.append(f"    {ot} {va} = (lane * 2u >= {lo}u && lane * 2u < {hi}u) ? {src[0]} : {z}, {vb} = (lane * 2u + 1u >= {lo}u && lane * 2u + 1u < {hi}u) ? {src[1]} : {z};")
        return (va, vb)


# 5. Public Emitters
def _emit_codec_page_stream_ptrs(stream_specs: tuple[tuple[str, str, int, int, int], ...], page_i8: str, b_var: str, pfx: str) -> tuple[str, dict[str, str], dict[str, str]]:
    p, ptrs, bmap, bty = f"%{pfx}", [f"  %{pfx}_b64 = zext i32 {b_var} to i64"], {}, {}
    for nm, _dt, bb, off, _al in stream_specs:
        ptrs.append(f"  {p}_mo_{nm} = mul nuw i64 {p}_b64, {bb}\n  {p}_bo_{nm} = add nuw i64 {p}_mo_{nm}, {off}\n  {p}_sp_{nm} = getelementptr inbounds i8, i8 addrspace(1)* {page_i8}, i64 {p}_bo_{nm}")
        bmap[nm], bty[nm] = f"{p}_sp_{nm}", "i8"
    return "\n".join(ptrs) + "\n", bmap, bty


def emit_codec_page_air(page: CodecPage, direction: Direction, page_i8: str, b_var: str, pfx: str, *,
                        in_pair=None, lane_var="%lane", coherent: bool) -> str:
    lay, prog = page.layout, page.program(direction)
    ptr_ir, bmap, bty = _emit_codec_page_stream_ptrs(lay.stream_specs, page_i8, b_var, pfx)
    return ptr_ir + emit_codec_air_ssa(prog, pfx, coherent=coherent, lane_var=lane_var, in_pair=in_pair or ("", ""), buf_map=bmap, buf_types=bty)



def emit_codec_block_air(page, direction, base, block, prefix, *, in_pair=None):
    lay = page.layout
    p = "%" + prefix
    address = f"""  {p}_page = udiv i32 {block}, {lay.blocks_per_page}
  {p}_slot = urem i32 {block}, {lay.blocks_per_page}
  {p}_page64 = zext i32 {p}_page to i64
  {p}_offset = mul nuw i64 {p}_page64, {lay.page_bytes}
  {p}_base = getelementptr inbounds i8, i8 addrspace(1)* {base}, i64 {p}_offset
"""
    return address + emit_codec_page_air(page, direction, p+"_base", p+"_slot", prefix, coherent=False, in_pair=in_pair)


def emit_codec_air_ssa(
    prog: CodecMicroProgram,
    prefix: str = "c",
    *,
    tg_lut_bufs: Mapping[str, str] | None = None,
    target_atom: ExecCodomain = ExecCodomain.BF16,
    defer_row_scale: bool = False,
    defer_blk_scale: bool = False,
    coherent: bool = False,
    lane_var: str = "%lane",
    in_pair: tuple[str, str] = ("%in_pair_a", "%in_pair_b"),
    buf_map: Mapping[str, str] | None = None,
    buf_types: Mapping[str, str] | None = None,
    inv_row_scale_var: str | None = None,
    row_var: str | None = None,
) -> str:
    if target_atom == ExecCodomain.I8:
        return CodecMicroEmitter(AirSsaBackend(ExecCodomain.I8, tg_lut_bufs=tg_lut_bufs, defer_row_scale=defer_row_scale, defer_blk_scale=defer_blk_scale, coherent=coherent, lane_var=lane_var, in_pair=in_pair, buf_map=buf_map, buf_types=buf_types, inv_row_scale_var=inv_row_scale_var, row_var=row_var)).emit(prog, prefix)
    if target_atom in (ExecCodomain.BF16, ExecCodomain.F32):
        return CodecMicroEmitter(AirSsaBackend(ExecCodomain.F32, tg_lut_bufs=tg_lut_bufs, coherent=coherent, lane_var=lane_var, in_pair=in_pair, buf_map=buf_map, buf_types=buf_types, row_var=row_var)).emit(prog, prefix)
    raise ValueError(f"Unsupported target_atom={target_atom!r}; expected 'bf16', 'f32', or 'i8'")


# ---------------------------------------------------------------------------
# 6. Single Authoritative Codec Transducer Spec & Structural Footprint
# ---------------------------------------------------------------------------

_I8_DECODABLE_ATOMS = frozenset({
    MicroAtom.INT8, MicroAtom.INT6, MicroAtom.INT4, MicroAtom.INT2, MicroAtom.LUT_I8, MicroAtom.LUT16, MicroAtom.NVFP4,
    MicroAtom.LATTICE_E8_I8, MicroAtom.LATTICE_D4_I8, MicroAtom.MEALY_RANS_I8, MicroAtom.RANS_I8, MicroAtom.MIXED_RADIX_I8,
    MicroAtom.OZAKI_CRT_I8, MicroAtom.ZERO,
})


@dataclass(frozen=True)
class TransducerPermutation:
    k_start: int
    indices: tuple[int, ...]
    stream: str


@dataclass(frozen=True)
class TransducerProduct:
    a_stratum: int
    w_stratum: int
    radix_spec: RadixSpec | None = None
    a_coarse: bool = False
    w_coarse: bool = False




@dataclass(frozen=True)
class TransducerStratum:
    @property
    def residual_bits(self):
        if self.residual_of is not None and self.stratum_kind == StratumKind.DIRECT_I8:
            return ATOM_SPEC_BY_NAME[self.codec.kind.value].bitwidth
        return 8

    @property
    def weight_bits(self) -> int:
        if self.stratum_kind == StratumKind.DIRECT_I8:
            if isinstance(self.codec, StreamLutCode):
                return self.codec.bits_per_index
            if isinstance(self.codec, CodecAtom):
                return ATOM_SPEC_BY_NAME[self.codec.kind.value].bitwidth
        return 8

    def single_scale(self, width: int) -> bool:
        return (self.stratum_kind in (StratumKind.FP16, StratumKind.DIRECT_I8)
                and self.scale_fmt is not None and self.residual_of is None and not self.sparse_count
                and (not self.scale_block_k or self.scale_block_k >= width))

    def activation_scale_type(self, spec: CodecTransducerSpec) -> ExecCodomain:
        compact = self.stratum_kind == StratumKind.FP16 or self.residual_bits < 8 or any(
            s.residual_bits < 8 and spec.strata[s.residual_of] is self for s in spec.strata)
        return ExecCodomain.F16 if compact and self.scale_fmt and INT8_SCALE_LAYOUTS[self.scale_fmt][1] is ExecCodomain.F16 else ExecCodomain.F32

    k_start: int
    k_len: int
    codec: CodecExpr
    micro: CodecMicroProgram
    legal_codomains: tuple[ExecCodomain, ...]
    direct_hw_atoms: tuple[ExecCodomain, ...] = ()
    radix_spec: RadixSpec | None = None
    is_hadamard: bool = False
    stratum_name: str = ""
    uses_e4m3_scale: bool = False
    has_cross_lane_ops: bool = False
    stream_path: str = ""
    is_pure_nvfp4: bool = False
    is_pure_bf16: bool = False
    is_pure_fp8: bool = False
    sparse_nvfp4: tuple[int, SparseValDtype] | None = None
    stage_idx: int = 0
    gain_path: str = ""
    ozaki_spec: OzakiCrtCode | None = None
    stratum_kind: StratumKind = StratumKind.PIPE_BF16
    scale_block_k: int = 0
    scale_fmt: ScaleFmt | None = None
    permutations: tuple[TransducerPermutation, ...] = ()
    residual_of: int | None = None
    sparse_count: int = 0
    sparse_path: str = ""
    shared_activation: int | None = None

    @property
    def stream_prefix(self) -> str:
        return f"w_{self.stream_path}"

    @property
    def gain_stream(self) -> str:
        return f"w_{self.gain_path}" if self.gain_path else ""

    @property
    def activation_radix_spec(self) -> RadixSpec | None:
        radix = self.radix_spec
        return radix.transpose() if radix is not None and self.residual_of is not None else radix


@dataclass(frozen=True)
class CodecTransducerSpec:
    codec: CodecExpr
    k_dim: int
    strata: tuple[TransducerStratum, ...]
    legal_codomains: tuple[ExecCodomain, ...]
    k_hi: int
    hi_strata: tuple[TransducerStratum, ...]
    lo_strata: tuple[TransducerStratum, ...]
    bpe_bytes: float
    lut_sram_bytes: int
    decode_alu_ops: float
    output_row_support: OutputRowSupport | None = None
    macs_per_hw_op: float = 1.0
    active_fraction: float = 1.0
    acc_guard_k: int = 0
    bulk_macs_per_hw_op: float = 1.0
    bulk_active_fraction: float = 1.0
    radix_spec: RadixSpec | None = None
    mr_strata: tuple[TransducerStratum, ...] = ()
    ozaki_spec: OzakiCrtCode | None = None
    ozaki_strata: tuple[TransducerStratum, ...] = ()
    bilinear_terms: BilinearTermExpr | None = None
    codebook_space_s: int = 0
    codebook_group_dim: int = 1
    is_hadamard: bool = False
    unfolded_diag: bool = False
    device_i4: bool = False
    direct_hw_i4: bool = False
    direct_hw_i8: bool = False
    uses_e4m3_scale: bool = False
    is_direct_bf16: bool = False
    is_direct_f32: bool = False
    peak_live_vregs: int = 0
    num_input_streams: int = 1
    final_gain_path: str = ""
    perm_indices: tuple[int, ...] = ()
    products: tuple[TransducerProduct, ...] = ()

    @property
    def is_heterogeneous_i8_nax(self) -> bool:
        end = 0
        for st in sorted(self.strata, key=lambda s: s.k_start):
            if st.k_start > end:
                return False
            end = max(end, st.k_start + st.k_len)
        return (
            ExecCodomain.I8 in self.legal_codomains
            and len(self.strata) > 1
            and (self.k_dim == 0 or end == self.k_dim)
            and all(s.stratum_kind in (StratumKind.ZERO, StratumKind.BF16, StratumKind.FP16, StratumKind.DIRECT_I8, StratumKind.MR, StratumKind.OZAKI) for s in self.strata)
        )

    def needs_stratum_encoder(self, output_float: bool) -> bool:
        return not self.products or self.requires_per_stratum_nax or (output_float and all(
            st.stratum_kind in (StratumKind.ZERO, StratumKind.BF16, StratumKind.FP16, StratumKind.DIRECT_I8, StratumKind.MR, StratumKind.OZAKI) and
            (st.ozaki_spec is None or st.ozaki_spec.active_phase_channels == 1)
            for st in self.strata
        ))

    @property
    def requires_per_stratum_nax(self) -> bool:
        return (
            any(s.permutations or s.scale_fmt is not None or s.stratum_kind == StratumKind.FP16 for s in self.strata)
            or (bool(self.perm_indices) and self.perm_indices != tuple(range(len(self.perm_indices))))
            or (bool(self.ozaki_strata) and self.ozaki_spec is None)
            or (bool(self.mr_strata) and self.radix_spec is None)
            or (not self.direct_hw_i8 and any(s.stratum_kind == StratumKind.DIRECT_I8 for s in self.strata))
            or (bool(self.hi_strata) and all(s.stratum_kind in (StratumKind.ZERO, StratumKind.BF16, StratumKind.FP16, StratumKind.DIRECT_I8, StratumKind.MR, StratumKind.OZAKI) for s in self.strata))
        )


@dataclass(frozen=True)
class TransducerFootprint:
    sram_bytes: int
    est_regs: int
    decode_alu_ops: float
    weight_bpe_bytes: float
    lut_sram_bytes: int
    vec_pub: bool
    uses_tg_decode: bool
    k_hi: int
    radix_spec: Any = None
    codebook_space_s: int = 0
    codebook_group_dim: int = 1


@dataclass(frozen=True)
class AppleNaxSramLayout:
    sb_bytes: int
    eff_alias: bool
    scales_in_tg: bool
    aux_sram: int
    work_sram: int


def compute_apple_nax_sram_layout(
    *, is_i8: bool, has_tg_micro: bool, lm: int, ln: int, bn: int, eff_bk: int,
    k_hi: int, uses_e4m3: bool, need_tid: bool = True, sm_a_bytes: int = 0,
    alias_sm: bool | None = None,
) -> AppleNaxSramLayout:
    """Single source of truth for Apple NAX TG-SRAM layout shared by tile solver and AIR emitter."""
    sb_elem_b = 1 if is_i8 else 2
    sb_bytes = (2 * bn * eff_bk * sb_elem_b) if has_tg_micro else 0
    eff_alias = False
    if k_hi > 0 and has_tg_micro and is_i8:
        eff_alias = bool(alias_sm) if alias_sm is not None else (lm * ln * 4 >= sb_bytes)
        if eff_alias and lm * ln * 4 < sb_bytes:
            raise ValueError(f"Aliased TG scratch ({lm * ln * 4} B) too small for 2*BN*bk={sb_bytes} B")
    scales_in_tg = is_i8 and need_tid and not (k_hi > 0 and (lm * ln * 4) >= 16384)
    aux_sram = ((lm + ln) * 4 if scales_in_tg else 0) + sm_a_bytes + (bn * 4 if uses_e4m3 else 0)
    work_sram = (lm * ln * 4 if k_hi > 0 else 0) + (0 if eff_alias else sb_bytes)
    return AppleNaxSramLayout(sb_bytes, eff_alias, scales_in_tg, aux_sram, work_sram)


def _micro_peak_live_vregs(micro: CodecMicroProgram) -> int:
    """Count exact peak simultaneously live 32-bit virtual registers via backward SSA liveness."""
    def _op_uses(op: CodecMicroOp) -> tuple[str, ...]:
        if isinstance(op, CombineStrataOp): return op.sources
        if isinstance(op, ResidualSubOp): return (op.lhs, op.rhs)
        s = getattr(op, "src", None)
        return (s,) if isinstance(s, str) and s else ()
    live: set[str] = set()
    peak_vals = 0
    for op in reversed(micro.ops):
        out = getattr(op, "out", None)
        if isinstance(out, str) and out:
            live.add(out)
        if len(live) > peak_vals:
            peak_vals = len(live)
        if isinstance(out, str) and out:
            live.discard(out)
        for u in _op_uses(op):
            live.add(u)
        if len(live) > peak_vals:
            peak_vals = len(live)
    ptr_regs = 2 * len(micro.inputs)
    return ptr_regs + 2 * max(1, peak_vals)


def _micro_decode_alu_ops(micro: CodecMicroProgram) -> float:
    ops_c = 0.0
    i8_blk_sc = _micro_needs_i8_blk_scale(micro)
    for op in micro.ops:
        if isinstance(op, OrthoTransformOp): ops_c += 6.0
        elif isinstance(op, DequantAtomOp) and op.atom_kind != MicroAtom.ZERO:
            if op.atom_kind == MicroAtom.MIXED_RADIX_I8 and op.swar_storage_packing == "bitplane2":
                ops_c += 0.35
            elif op.atom_kind == MicroAtom.MIXED_RADIX_I8 and op.swar_storage_packing == "tq1_0":
                ops_c += 0.55
            elif op.atom_kind == MicroAtom.MIXED_RADIX_I8 and op.swar_storage_packing == "trit5":
                ops_c += 0.6
            elif op.atom_kind == MicroAtom.MIXED_RADIX_I8 and op.swar_storage_packing == "swar_tans":
                ops_c += 1.4
            elif op.atom_kind == MicroAtom.LUT_I8 and op.lut_entries in (4, 8):
                ops_c += 0.4
            else:
                ops_c += 2.0
        elif isinstance(op, ScaleApplyOp) and (op.scale_fmt != ScaleEncoding.NONE or (op.row_scale_buf is not None and op.global_scale_mode != GlobalScaleMode.NONE)):
            ops_c += 10.0 if (i8_blk_sc and op.scale_fmt in (ScaleEncoding.FP16, ScaleEncoding.E4M3)) else 1.0
        elif isinstance(op, CombineStrataOp) or (isinstance(op, DiagonalGaugeOp) and not op.folded_into_norm): ops_c += 1.0
        elif isinstance(op, LoadBitsOp):
            if op.packing == Packing.PACKED6_3W8L: ops_c += 14.0
            elif op.packing == Packing.PACKED_B3: ops_c += 1.0
            elif op.packing in (Packing.PACKED_B1, Packing.PACKED_B2): ops_c += 0.5
            elif op.bitwidth not in (0, 8, 16, 32): ops_c += 1.0
    return ops_c


def _micro_is_i8_targetable(micro: CodecMicroProgram) -> bool:
    deqs = [op for op in micro.ops if isinstance(op, DequantAtomOp)]
    if not deqs: return False
    if any(isinstance(op, OrthoTransformOp) for op in micro.ops): return False
    if any(isinstance(op, CombineStrataOp) and (op.op == MicroOpKind.FMA or (op.kind == CombineKind.SPARSE_OUTLIER and op.sparse_val_dtype != SparseValDtype.I8)) for op in micro.ops): return False
    return all((op.output_codomain == ExecCodomain.I8) or (op.atom_kind in _I8_DECODABLE_ATOMS) for op in deqs)


def _micro_needs_i8_blk_scale(micro: CodecMicroProgram) -> bool:
    if any(isinstance(op, ScaleApplyOp) and op.scale_fmt == ScaleEncoding.E4M3 for op in micro.ops):
        return True
    return any(isinstance(op, CombineStrataOp) for op in micro.ops) and any(
        isinstance(op, ScaleApplyOp) and op.scale_fmt == ScaleEncoding.FP16 for op in micro.ops
    )


def _micro_has_cross_lane_ops(micro: CodecMicroProgram) -> bool:
    return any(isinstance(op, (OrthoTransformOp, SparseSelectOp)) or (isinstance(op, LoadBitsOp) and op.packing == Packing.PACKED6_3W8L) for op in micro.ops)


def _micro_is_pure_nvfp4(micro: CodecMicroProgram) -> bool:
    return (
        tuple(sp.name for sp in micro.inputs) == ("data", "scale", "gscale")
        and any(isinstance(op, DequantAtomOp) and op.atom_kind == MicroAtom.NVFP4 for op in micro.ops)
        and not any(isinstance(op, (OrthoTransformOp, CombineStrataOp)) or (isinstance(op, DiagonalGaugeOp) and not op.folded_into_norm) for op in micro.ops)
    )


def _micro_is_pure_bf16(micro: CodecMicroProgram) -> bool:
    return (
        len(micro.inputs) == 1 and micro.inputs[0].role == StreamRole.PAYLOAD and micro.inputs[0].dtype in (BufferDtype.U16, BufferDtype.BF16)
        and any(isinstance(op, DequantAtomOp) and op.atom_kind == MicroAtom.BF16 for op in micro.ops)
        and not any(isinstance(op, (OrthoTransformOp, ScaleApplyOp, CombineStrataOp)) or (isinstance(op, DiagonalGaugeOp) and not op.folded_into_norm) for op in micro.ops)
    )


def _micro_is_pure_fp8(micro: CodecMicroProgram) -> bool:
    deqs = [op for op in micro.ops if isinstance(op, DequantAtomOp)]
    has_non_trivial = any(
        isinstance(op, (OrthoTransformOp, CombineStrataOp))
        or (isinstance(op, DiagonalGaugeOp) and not op.folded_into_norm)
        for op in micro.ops
    )
    return len(deqs) == 1 and deqs[0].atom_kind == MicroAtom.MXFP8 and not has_non_trivial


def _micro_structural_codomains(micro: CodecMicroProgram, *, hw_i4_ok: bool, mr_spec: Any, ozaki_spec: Any = None, supports_i8_micro: bool = True, supports_fp8_micro: bool = False) -> tuple[tuple[ExecCodomain, ...], tuple[ExecCodomain, ...]]:
    """Derive ``(legal_codomains, direct_hw_atoms)`` strictly from ``CodecMicroProgram`` ops."""
    deqs = [op for op in micro.ops if isinstance(op, DequantAtomOp)]
    has_non_trivial = any(
        isinstance(op, (OrthoTransformOp, CombineStrataOp))
        or (isinstance(op, DiagonalGaugeOp) and not op.folded_into_norm)
        for op in micro.ops
    )
    has_scale = any(isinstance(op, ScaleApplyOp) for op in micro.ops)
    single_ak = deqs[0].atom_kind if len(deqs) == 1 else None
    cds: list[ExecCodomain] = []
    direct: list[ExecCodomain] = []
    if mr_spec is not None or ozaki_spec is not None:
        return (ExecCodomain.I8,), (ExecCodomain.I8,)
    if single_ak == MicroAtom.FP32 and not has_non_trivial and not has_scale:
        return (ExecCodomain.F32, ExecCodomain.BF16), (ExecCodomain.F32,)
    if _micro_is_pure_bf16(micro):
        return (ExecCodomain.BF16,), (ExecCodomain.BF16,)
    if _micro_is_pure_nvfp4(micro):
        return (ExecCodomain.FP4, ExecCodomain.I8, ExecCodomain.BF16) if supports_i8_micro else (ExecCodomain.FP4, ExecCodomain.BF16), ()
    if _micro_is_pure_fp8(micro):
        return (ExecCodomain.FP8, ExecCodomain.BF16), ()
    if supports_i8_micro and _micro_is_i8_targetable(micro):
        cds.append(ExecCodomain.I8)
        if single_ak == MicroAtom.INT4 and not has_non_trivial and hw_i4_ok:
            direct.append(ExecCodomain.I4)
        elif single_ak == MicroAtom.INT8 and not has_non_trivial:
            direct.append(ExecCodomain.I8)
    if supports_fp8_micro:
        cds.append(ExecCodomain.FP8)
    cds.append(ExecCodomain.BF16)
    return tuple(dict.fromkeys(cds)), tuple(dict.fromkeys(direct))


def lift_domain_to_codec_expr(domain: Any) -> CodecExpr | None:
    """Lift any single- or multi-stratum ``MixedTensorDomain`` into a canonical ``CodecExpr``."""
    from .codec_algebra import BlockSplitSum, BlockStratum
    from .contract_ir import MixedTensorDomain, TensorAtom
    if not isinstance(domain, MixedTensorDomain) or not domain.strata:
        return None
    if domain.has_perm:
        return domain.to_codec_expr()
    strata: list[BlockStratum] = []
    tot_k = 0
    for i, s in enumerate(domain.strata):
        ext = int(s.col_extent)
        if ext <= 0:
            continue
        ce = s.codec_expr if s.codec_expr is not None else MixedTensorDomain.uniform(ext, s.atom, basis=s.basis).to_codec_expr()
        strata.append(BlockStratum(f"s{i}", ext, ce))
        tot_k += ext
    if not strata or tot_k <= 0:
        return None
    if len(strata) == 1:
        return strata[0].codec
    return BlockSplitSum(tuple(strata), k_total=tot_k)


@air_cache(4096, 2)
def lower_codec_to_transducer(
    codec: CodecExpr,
    k_dim: int = 0,
    node: Any = None,
    *,
    skip_fwht: bool = False,
) -> CodecTransducerSpec:
    """Single canonical structural lowering of ``CodecExpr`` -> ``CodecTransducerSpec`` (sole AST consumer)."""
    def _has_hw_i4(nd: Any) -> bool:
        if nd is None or "metal" not in str(getattr(nd, "backend", "")).lower():
            return False
        from .hardware_model import air_capability_for_node
        try:
            cap = air_capability_for_node(nd)
            return cap.abi_version >= 2 and bool(cap.features.get("nax_i8_i4_hw_fullk", False))
        except ValueError:
            return False

    from .hardware_model import HwOperand as _HwOp
    hw_i4_ok = _has_hw_i4(node)
    is_apple_nax = hasattr(node, "supports_isa") and bool(node.supports_isa("apple_nax"))
    sm120_tc = hasattr(node, "supports_isa") and bool(node.supports_isa("sm120_tc"))
    supports_i8_micro = True if node is None else (is_apple_nax or sm120_tc)
    supports_fp8_micro = bool(node is not None and not is_apple_nax and hasattr(node, "supports_mma") and node.supports_mma(_HwOp.FP8))
    return _transducer(air_capability_fingerprint(node), codec, k_dim, skip_fwht, hw_i4_ok,
                       supports_i8_micro, supports_fp8_micro, sm120_tc)


@lru_cache(maxsize=2048)
def _transducer(fingerprint, codec, k_dim, skip_fwht, hw_i4_ok, supports_i8_micro, supports_fp8_micro, sm120_tc):
    from .codec_algebra import (
        IDENTITY_BASIS, BlockSplitSum, BlockStratum, DiagonalGauge,
        MixedRadixPack, OrthoKind, OrthoWrap, RecurrentCarryCodec, ResidualCode, SparseOutlierSplit,
        StreamLutCode, SubspaceSplitSum, codec_roofline_factors, effective_bpe,
        BilinearTerm, enumerate_bilinear_products, resolve_k_axis_block_split_strata, to_bilinear_terms,
    )

    def _unwrap(ex: CodecExpr) -> CodecExpr:
        cur = ex
        while (isinstance(cur, DiagonalGauge) and cur.folded_into_norm) or (isinstance(cur, OrthoWrap) and (skip_fwht or cur.basis == IDENTITY_BASIS or cur.basis.kind == OrthoKind.NONE)):
            cur = cur.inner
        return cur

    unw_top = codec.unwrap_transforms()
    is_had_top = any(b.is_hadamard for b in unw_top.ortho_bases)
    unfolded_diag = any(not g.folded_into_norm for g in unw_top.gauges)
    micro_top = lower_codec_expr(codec, direction=Direction.DECODE, skip_fwht=bool(skip_fwht))
    explicit_rate = isinstance(unw_top.core, BlockSplitSum) or any(
        isinstance(part, CodecAtom) and part.scale_fmt is not None for part in codec.walk()
    )
    bpw = effective_bpe(codec, k_dim=(int(k_dim) or None) if explicit_rate else None)
    lut_b = sum(int(sp.block_bytes) for sp in micro_top.inputs if sp.role in (StreamRole.LUT, StreamRole.CODEBOOK, StreamRole.RANS_LUT))
    macs_op, act_frac, guard_k = codec_roofline_factors(codec)
    dec_ops = _micro_decode_alu_ops(micro_top)
    core = _unwrap(codec)

    def _build_stratum(
        k0: int, kl: int, sc: CodecExpr, s_nm: str, pfx: str, stage: int, gain_s: str,
        perms: tuple[TransducerPermutation, ...], *, residual_of: int | None = None, residual_block_k: int = 0,
    ) -> TransducerStratum:
        sc_u = _unwrap(sc)
        sc_had = any(b.is_hadamard for b in sc.unwrap_transforms().ortho_bases)
        sm = lower_codec_expr(sc, direction=Direction.DECODE, skip_fwht=bool(skip_fwht), residual_block_k=residual_block_k)
        mr_s = sc_u.radix_spec if (isinstance(sc_u, MixedRadixPack) and sc_u.carry_free_mma) else None
        oz_s = sc_u if isinstance(sc_u, OzakiCrtCode) else None
        uses_e4m3 = _micro_needs_i8_blk_scale(sm)
        cds, direct_atoms = _micro_structural_codomains(sm, hw_i4_ok=hw_i4_ok, mr_spec=mr_s, ozaki_spec=oz_s, supports_i8_micro=supports_i8_micro, supports_fp8_micro=supports_fp8_micro)
        pure_bf16, pure_fp8, pure_fp4 = _micro_is_pure_bf16(sm), _micro_is_pure_fp8(sm), _micro_is_pure_nvfp4(sm)
        scale_fmt = sc_u.scale_fmt if isinstance(sc_u, CodecAtom) or (
            mr_s is not None and sc_u.scale_fmt == ScaleFmt.BLK64_FP32
        ) else None
        scale_block_k = INT8_SCALE_LAYOUTS[scale_fmt][0] if scale_fmt is not None else residual_block_k
        kind: StratumKind
        if isinstance(sc_u, CodecAtom) and sc_u.kind == AtomKind.ZERO:
            kind, cds, direct_atoms = StratumKind.ZERO, (ExecCodomain.BF16, ExecCodomain.F16, ExecCodomain.I8), ()
        elif mr_s is not None:
            kind = StratumKind.MR
        elif oz_s is not None:
            kind = StratumKind.OZAKI
            scale_block_k = oz_s.layout(kl).block if kl else oz_s.block_size
        elif isinstance(sc_u, CodecAtom) and sc_u.kind == AtomKind.FP16:
            kind, cds, direct_atoms = StratumKind.FP16, (ExecCodomain.F16,), (ExecCodomain.F16,)
        elif isinstance(sc_u, CodecAtom) and sc_u.kind in (AtomKind.INT4, AtomKind.INT2) and sc_u.scale_fmt is not None:
            kind, cds, direct_atoms = StratumKind.DIRECT_I8, (ExecCodomain.I8,), ()
        elif isinstance(sc_u, StreamLutCode) and sc_u.native_i8_lookup and not sc_had:
            kind, cds, direct_atoms = StratumKind.DIRECT_I8, (ExecCodomain.I8,), ()
            scale_fmt, scale_block_k = sc_u.scale_fmt, sc_u.block_size
        elif pure_bf16:
            kind = StratumKind.BF16
        elif ExecCodomain.I8 in direct_atoms:
            kind = StratumKind.DIRECT_I8
        elif pure_fp8:
            kind = StratumKind.FP8
        elif pure_fp4:
            kind = StratumKind.FP4
        else:
            kind = StratumKind.PIPE_I8 if ExecCodomain.I8 in cds else StratumKind.PIPE_BF16
        sp_nv4: tuple[int, SparseValDtype] | None = None
        if isinstance(sc_u, SparseOutlierSplit) and int(sc_u.block_size) == 64 and int(sc_u.k_outliers) > 0:
            if _micro_is_pure_nvfp4(lower_codec_expr(sc_u.bulk, direction=Direction.DECODE, skip_fwht=bool(skip_fwht))):
                sp_v = next((sp for sp in sm.inputs if sp.role == StreamRole.SPARSE_VAL), None)
                if sp_v is not None:
                    dtype = {BufferDtype.BF16: SparseValDtype.BF16, BufferDtype.U16: SparseValDtype.BF16,
                             BufferDtype.U8: SparseValDtype.FP8, BufferDtype.FP8: SparseValDtype.FP8,
                             BufferDtype.F32: SparseValDtype.F32}.get(sp_v.dtype)
                    if dtype is not None:
                        sp_nv4 = int(sc_u.k_outliers), dtype
        return TransducerStratum(
            k0, kl, sc, sm, cds, direct_atoms, mr_s, sc_had, s_nm, uses_e4m3,
            _micro_has_cross_lane_ops(sm), pfx, pure_fp4, pure_bf16, pure_fp8, sp_nv4, stage, gain_s, oz_s,
            kind, scale_block_k, scale_fmt, perms, residual_of,
        )

    strata_list: list[TransducerStratum] = []
    final_gain_path = ""

    def _flatten(k0: int, kl: int, ex: CodecExpr, s_nm: str, pfx: str, stage: int, gain_s: str, perms: tuple[TransducerPermutation, ...] = ()) -> None:
        nonlocal is_had_top, final_gain_path
        unw_e = ex.unwrap_transforms()
        had = any(b.is_hadamard for b in unw_e.ortho_bases)
        if had:
            is_had_top = True
        ex_u = _unwrap(ex)
        if isinstance(ex_u, BlockSplitSum):
            split_k = kl or ex_u.k_total or sum(s.width for s in ex_u.strata if s.width > 0)
            perm = ex_u.k_permutation(split_k)
            if perm and perm != tuple(range(split_k)):
                perms = (*perms, TransducerPermutation(k0, perm, f"w_{pfx}perm_indices"))
            ks_res = resolve_k_axis_block_split_strata(ex_u if skip_fwht else ex, split_k)
            raw_st: list[tuple[int, int, CodecExpr]] = list(ks_res) if ks_res is not None else []
            active = tuple(s for s in ex_u.strata if s.width > 0)
            if not raw_st:
                pos = 0
                for s in active:
                    raw_st.append((pos, int(s.width), s.codec))
                    pos += int(s.width)
                if len(active) == 1:
                    raw_st = [(0, split_k, active[0].codec)]
            for si, ((sk0, skl, sc), source) in enumerate(zip(raw_st, active)):
                sn = source.name
                spfx = f"{pfx}s{si}_" if len(active) > 1 or ks_res is not None else pfx
                _flatten(k0 + sk0, skl, sc, f"{s_nm}:{sn}" if s_nm else sn, spfx, stage, gain_s, perms)
            return
        if isinstance(ex_u, StreamLutCode) and ex_u.native_i8_lookup and ex_u.stages > 1:
            first = len(strata_list)
            for i in range(ex_u.stages):
                part = _build_stratum(k0, kl, replace(ex_u, stages=1), f"{s_nm}:rvq{i}", f"{pfx}s{i}_",
                                      stage+i, gain_s, perms)
                strata_list.append(replace(part, is_hadamard=had, shared_activation=first if i else None))
            return
        if isinstance(ex_u, SparseOutlierSplit) and ex_u.native_i8_bulk:
            part = _build_stratum(k0, kl, ex_u.bulk, s_nm, f"{pfx}bulk_", stage, gain_s, perms)
            strata_list.append(replace(part, is_hadamard=had or part.is_hadamard, sparse_count=ex_u.k_outliers, sparse_path=pfx))
            return
        if isinstance(ex_u, ResidualCode) and ex_u.is_bilinear_i8:
            sub_gain = f"{pfx}mmse_gain" if ex_u.mmse_gauge else gain_s
            base_idx = len(strata_list)
            base = _build_stratum(k0, kl, ex_u.base, f"{s_nm}:base" if s_nm else "base", f"{pfx}base_", stage, sub_gain, perms)
            residual = _build_stratum(
                k0, kl, ex_u.bilinear_residual_codec, f"{s_nm}:res" if s_nm else "res", f"{pfx}res_", stage + 1,
                sub_gain, perms, residual_of=base_idx, residual_block_k=base.scale_block_k,
            )
            strata_list.extend((base, residual))
            return
        if isinstance(ex_u, ResidualCode) and int(ex_u.rank_r) <= 0 and int(kl) > 0 and (int(kl) % 64) == 0:
            sub_gain = (f"{pfx}mmse_gain" if ex_u.mmse_gauge else gain_s)
            before_n = len(strata_list)
            _flatten(k0, kl, ex_u.base, f"{s_nm}:base" if s_nm else "base", f"{pfx}base_", stage, sub_gain, perms)
            _flatten(k0, kl, ex_u.residual, f"{s_nm}:res" if s_nm else "res", f"{pfx}res_", stage + 1, sub_gain, perms)
            added = strata_list[before_n:]
            if added and (all(st.radix_spec is not None for st in added) or all(st.is_pure_nvfp4 for st in added)):
                if ex_u.mmse_gauge and not final_gain_path:
                    final_gain_path = f"{pfx}mmse_gain"
                return
            del strata_list[before_n:]
        if isinstance(ex_u, RecurrentCarryCodec) and int(kl) > 0 and (int(kl) % 64) == 0:
            before_n = len(strata_list)
            _flatten(k0, kl, ex_u.base, f"{s_nm}:base" if s_nm else "base", f"{pfx}base_", stage, gain_s, perms)
            _flatten(k0, kl, ex_u.carry, f"{s_nm}:carry" if s_nm else "carry", f"{pfx}carry_", stage + 1, gain_s, perms)
            added = strata_list[before_n:]
            if added and (all(st.radix_spec is not None for st in added) or all(st.is_pure_nvfp4 for st in added)):
                return
            del strata_list[before_n:]
        st_obj = _build_stratum(k0, kl, ex, s_nm or "main", pfx, stage, gain_s, perms)
        is_had_top = is_had_top or st_obj.is_hadamard
        strata_list.append(st_obj)

    _flatten(0, max(0, int(k_dim)), codec, "", "", 0, "")
    sum_k_total = sum(int(st.k_len) for st in strata_list)
    if int(k_dim) > 0 and sum_k_total > int(k_dim):
        macs_op *= float(k_dim) / float(sum_k_total)

    # The leading K interval owns all of its stages, including residuals.
    split = unw_top.core if isinstance(unw_top.core, BlockSplitSum) else None
    starts = sorted({s.k_start for s in strata_list})
    k_hi_cand = starts[1] if split and len(starts) > 1 else 0
    hi_strata = tuple(s for s in strata_list if s.k_start < k_hi_cand)
    lo_strata = tuple(s for s in strata_list if s.k_start >= k_hi_cand)
    i8_ok = any(ExecCodomain.I8 in s.legal_codomains for s in strata_list) and all(
        ExecCodomain.I8 in s.legal_codomains or s.is_pure_bf16 or ExecCodomain.F16 in s.legal_codomains for s in strata_list
    )
    if sm120_tc and any(s.radix_spec for s in strata_list):
        i8_ok = i8_ok or all(s.radix_spec or s.is_pure_bf16 or s.stratum_kind == StratumKind.ZERO
                             or sm120_stratum_mma(s) == ExecCodomain.FP4 for s in strata_list)
    fp4_ok = all(ExecCodomain.FP4 in s.legal_codomains or s.sparse_nvfp4 is not None for s in strata_list)
    fp8_ok = all(ExecCodomain.FP8 in s.legal_codomains for s in strata_list)
    mr_strata = tuple(s for s in lo_strata if s.radix_spec is not None)
    all_lo_mr = bool(mr_strata) and len(mr_strata) == len(lo_strata) and all(
        (int(s.radix_spec.row_pack), int(s.radix_spec.col_pack)) == (int(mr_strata[0].radix_spec.row_pack), int(mr_strata[0].radix_spec.col_pack))
        for s in mr_strata
    )
    mr_spec = mr_strata[0].radix_spec if all_lo_mr else None
    oz_strata = tuple(s for s in lo_strata if s.ozaki_spec is not None)
    oz_spec = core if isinstance(core, OzakiCrtCode) else None
    dir_i8 = len(lo_strata) == 1 and lo_strata[0].stratum_kind == StratumKind.DIRECT_I8 and lo_strata[0].scale_fmt is None
    dir_i4 = len(lo_strata) == 1 and (ExecCodomain.I4 in lo_strata[0].direct_hw_atoms)
    uses_e4m3_any = any(s.uses_e4m3_scale for s in lo_strata)
    is_direct_bf16 = (len(strata_list) == 1) and (ExecCodomain.BF16 in strata_list[0].direct_hw_atoms) and (not unfolded_diag) and (not strata_list[0].has_cross_lane_ops)
    is_direct_f32 = (len(strata_list) == 1) and (ExecCodomain.F32 in strata_list[0].direct_hw_atoms) and (not unfolded_diag) and (not strata_list[0].has_cross_lane_ops)
    peak_vregs = max([_micro_peak_live_vregs(micro_top), *(_micro_peak_live_vregs(s.micro) for s in strata_list)])
    legal_cds: list[ExecCodomain] = []
    if fp4_ok: legal_cds.append(ExecCodomain.FP4)
    if fp8_ok: legal_cds.append(ExecCodomain.FP8)
    if i8_ok: legal_cds.append(ExecCodomain.I8)
    if any(s.stratum_kind == StratumKind.FP16 for s in strata_list) and all(s.stratum_kind in (StratumKind.BF16, StratumKind.FP16) for s in strata_list):
        legal_cds.append(ExecCodomain.F16)
    if all(ExecCodomain.F32 in s.legal_codomains for s in strata_list):
        legal_cds.append(ExecCodomain.F32)
    if all(ExecCodomain.BF16 in s.legal_codomains for s in strata_list):
        legal_cds.append(ExecCodomain.BF16)

    if len(lo_strata) == 1:
        bulk_m, bulk_af, _ = codec_roofline_factors(lo_strata[0].codec)
    elif lo_strata:
        bulk_m = min(codec_roofline_factors(s.codec)[0] for s in lo_strata) / float(max(1, len({s.stage_idx for s in lo_strata})))
        bulk_af = max(codec_roofline_factors(s.codec)[1] for s in lo_strata)
    else:
        bulk_m, bulk_af = macs_op, act_frac

    cb_s, cb_g = 0, 1
    if isinstance(core, StreamLutCode) and int(core.group_dim) > 1:
        cb_s, cb_g = int(core.lut_entries), int(core.group_dim)
    elif isinstance(core, (SubspaceSplitSum, ResidualCode)) and int(core.rank_r) > 0:
        cb_s, cb_g = int(core.rank_r), 1

    def product_term(st: TransducerStratum) -> BilinearTerm:
        width = st.k_len or (1 if k_dim == 0 else 0)
        support = range(max(1, int(k_dim))) if st.permutations else ()
        for perm in st.permutations:
            start = perm.k_start
            if isinstance(support, range) and start == 0 and len(perm.indices) == len(support):
                support = perm.indices
            else:
                support = list(support)
                support[start:start + len(perm.indices)] = [support[start + i] for i in perm.indices]
        return BilinearTerm(
            st.stratum_name, IntervalSupport(), width, int(k_dim), st.codec,
            radix_spec=st.radix_spec, stage_idx=st.stage_idx, k_start=st.k_start,
            source_indices=tuple(support[st.k_start:st.k_start + width]),
        )

    terms = tuple(map(product_term, strata_list))
    residuals = tuple((st.residual_of, i) for i, st in enumerate(strata_list) if st.residual_of is not None)
    products = tuple(
        TransducerProduct(p.a_idx if strata_list[p.a_idx].shared_activation is None else strata_list[p.a_idx].shared_activation,
                          p.w_idx, p.radix_spec, p.a_coarse, p.w_coarse)
        for p in enumerate_bilinear_products(terms, terms, a_residuals=residuals,
                                            w_residuals=residuals, matched_stages=True)
        if strata_list[p.a_idx].stratum_kind != StratumKind.ZERO and strata_list[p.w_idx].stratum_kind != StratumKind.ZERO
    )
    return CodecTransducerSpec(
        codec=codec, k_dim=int(k_dim), strata=tuple(strata_list),
        legal_codomains=tuple(dict.fromkeys(legal_cds)),
        k_hi=k_hi_cand, hi_strata=hi_strata, lo_strata=lo_strata,
        bpe_bytes=max(0.0, bpw / 8.0), lut_sram_bytes=lut_b, decode_alu_ops=dec_ops,
        macs_per_hw_op=macs_op, active_fraction=act_frac, acc_guard_k=guard_k,
        bulk_macs_per_hw_op=bulk_m, bulk_active_fraction=bulk_af,
        radix_spec=mr_spec, mr_strata=mr_strata,
        ozaki_spec=oz_spec, ozaki_strata=oz_strata,
        bilinear_terms=to_bilinear_terms(codec, total_width=int(k_dim) or None),
        codebook_space_s=cb_s, codebook_group_dim=cb_g,
        is_hadamard=is_had_top, unfolded_diag=unfolded_diag,
        device_i4=hw_i4_ok, direct_hw_i4=dir_i4, direct_hw_i8=dir_i8, uses_e4m3_scale=uses_e4m3_any,
        is_direct_bf16=is_direct_bf16, is_direct_f32=is_direct_f32,
        peak_live_vregs=peak_vregs, num_input_streams=len(micro_top.inputs),
        final_gain_path=final_gain_path,
        perm_indices=split.perm_indices if split is not None else (),
        products=tuple(products),
    )


def sm120_raw_payload(micro: CodecMicroProgram):
    return next((sp for sp in micro.inputs if not sp.is_scalar and sp.role == StreamRole.PAYLOAD
                 and sp.block_bytes > 0 and sp.block_bytes % 16 == 0), None)


def sm120_stratum_mma(st: TransducerStratum) -> ExecCodomain:
    if st.radix_spec is not None and isinstance(st.codec.unwrap_transforms().core, MixedRadixPack):
        return ExecCodomain.I8
    if st.ozaki_spec is not None:
        return ExecCodomain.I8
    if st.is_pure_nvfp4 and st.k_len % 64 == 0:
        return ExecCodomain.FP4
    if st.is_pure_fp8:
        return ExecCodomain.FP8
    if st.is_pure_bf16:
        return ExecCodomain.BF16
    if ExecCodomain.I8 in st.legal_codomains and st.stratum_kind in (StratumKind.DIRECT_I8, StratumKind.PIPE_I8):
        return ExecCodomain.I8
    return ExecCodomain.BF16


def describe_transducer_footprint(
    spec: CodecTransducerSpec,
    *,
    exec_codomain: ExecCodomain,
    exec_mode: ExecutionMode,
    bm: int,
    bn: int,
    bk: int,
    stages: int,
    nsg: int,
    m: int,
    n: int,
    k: int,
    node: Any,
    direct_ring_publish: bool = False,
    is_apple_nax: bool = False,
    ab_bpe: float = 2.0,
    bb_bpe: float = 2.0,
) -> TransducerFootprint | None:
    """Single structural SRAM / register / ALU / bandwidth footprint derived from ``CodecTransducerSpec`` + ``NodeArch``."""
    from .hardware_model import HwOperand
    cu = node.primary_cu
    threads = nsg * cu.warp_size
    if threads <= 0 or threads > cu.max_threads_per_tg:
        return None
    ec = exec_codomain
    frame_regs = 2 * (2 + max(1, int(spec.num_input_streams))) + 8
    if exec_mode == ExecutionMode.CODEBOOK_SPACE:
        if spec.codebook_space_s <= 0 or spec.codebook_space_s >= n or (n % bn) != 0:
            return None
        cells_per_t = (bm * bn + threads - 1) // threads
        if cells_per_t > 64:
            return None
        sram_b = bm * spec.codebook_space_s * 4
        est_regs = min(cu.max_regs_per_thread + 64, cells_per_t * 2 + frame_regs)
        if sram_b > cu.usable_sram_bytes or est_regs > cu.max_regs_per_thread:
            return None
        return TransducerFootprint(sram_b, est_regs, 3.0, spec.bpe_bytes, 0, False, True, 0, None, spec.codebook_space_s, spec.codebook_group_dim)

    lut_b = spec.lut_sram_bytes
    wb_bpe = spec.bpe_bytes
    k_hi = spec.k_hi if (ec == ExecCodomain.I8 and 0 < spec.k_hi < k) else 0
    k_lo = max(1, k - k_hi)
    mr = spec.radix_spec if ec in (ExecCodomain.I8, ExecCodomain.FP4) else None
    oz = spec.ozaki_spec if ec == ExecCodomain.I8 else None
    is_direct_fp8 = (ec == ExecCodomain.FP8) and node.supports_mma(HwOperand.FP8) and bool(spec.strata) and all(st.is_pure_fp8 for st in spec.strata)
    is_codec_fp8 = (ec == ExecCodomain.FP8) and node.supports_mma(HwOperand.FP8) and (ExecCodomain.FP8 in spec.legal_codomains) and not is_direct_fp8
    is_hw_fp4 = (ec == ExecCodomain.FP4) and node.supports_mma(HwOperand.FP4) and (ExecCodomain.FP4 in spec.legal_codomains)
    is_direct = (ec == ExecCodomain.BF16 and spec.is_direct_bf16) or (ec == ExecCodomain.F32 and spec.is_direct_f32) or (ec == ExecCodomain.I8 and (spec.direct_hw_i8 or spec.direct_hw_i4)) or (mr is not None) or (oz is not None) or is_direct_fp8 or is_hw_fp4
    fp8_requant_ops = (16.0 if (is_codec_fp8 and spec.lut_sram_bytes <= 0) else (8.0 if is_codec_fp8 else 0.0))
    dec_ops = 0.0 if is_direct else (spec.decode_alu_ops + fp8_requant_ops)
    uses_tg = not is_direct
    if uses_tg and is_apple_nax:
        if bk < 64 or (bk & (bk - 1)) != 0 or (k_lo % bk) != 0:
            return None
        if any((st.k_len % bk) != 0 for st in (spec.lo_strata if ec == ExecCodomain.I8 else spec.strata)):
            return None

    lm, ln = (bm * mr.row_pack, bn * mr.col_pack) if mr is not None else (bm, bn)
    vec_pub = False
    decode_vregs = (spec.peak_live_vregs if uses_tg else 4)
    if (not cu.explicit_smem_staging) or exec_mode == ExecutionMode.VECTOR:
        if is_apple_nax:
            lay = compute_apple_nax_sram_layout(
                is_i8=(ec == ExecCodomain.I8), has_tg_micro=uses_tg, lm=lm, ln=ln, bn=bn, eff_bk=bk,
                k_hi=k_hi, uses_e4m3=bool(uses_tg and ec == ExecCodomain.I8 and spec.uses_e4m3_scale),
                need_tid=True,
            )
            sram_b = lay.aux_sram + lay.work_sram + lut_b + (256 if (uses_tg and ec != ExecCodomain.I8) else 0)
            if direct_ring_publish and (n % 4) == 0 and (ln % 4) == 0:
                extra_vp = 0 if (k_hi > 0 or lay.sb_bytes >= lm * ln * 2) else (lm * ln * 2 - lay.sb_bytes)
                if (sram_b + extra_vp) <= cu.usable_sram_bytes:
                    vec_pub = True
                    sram_b += extra_vp
            c_regs = (bm * bn + threads - 1) // threads
            d_regs = (bm * bn + 2 * threads - 1) // (2 * threads)
            if oz is not None:
                layout = oz.layout(k)
                oz_cp, oz_nb = layout.channels, layout.width // layout.block
                acc_mult = (3 if oz_nb > 1 else 2) if (len(oz.moduli) <= 4 and oz_cp == 1) else (1 + (2 if oz_nb > 1 else 1) * oz_cp + oz_cp)
                if oz_nb > 1:
                    sram_b += (3 if (oz.unsigned_intra_block and oz_cp == 1) else 1) * (bm + bn) * 4
            else:
                acc_mult = (1 + mr.row_pack * mr.col_pack) if (mr is not None and (len(spec.mr_strata) > 1 or 0 < spec.acc_guard_k < k_lo)) else 1
            mr_epi_extra = (4 * mr.row_pack * mr.col_pack) if mr is not None else 0
            if mr is not None and (bm * bn) > 8192:
                return None
            if acc_mult >= 5 and (c_regs * acc_mult) > 64:
                return None
            if acc_mult >= 3 and (c_regs * acc_mult) > 128 and (bm > 64 or bn > 64):
                return None
            est_regs = min(cu.max_regs_per_thread + 64, max(c_regs * acc_mult + mr_epi_extra + frame_regs + decode_vregs, c_regs + d_regs + frame_regs))
        else:
            sram_b = int(stages * bn * min(bk, 64) * max(1.0, min(2.0, wb_bpe)) + (bm + bn) * 4) + lut_b
            est_regs = min(cu.max_regs_per_thread + 64, (bm * bn + threads - 1) // threads + frame_regs + decode_vregs)
    else:
        from .scheduled_tile_ir import sm120_radix, sm120_staging, sm120_warp_grid
        mr = sm120_radix(spec)
        sram_b = sm120_staging(spec, bm, bn, bk, stages, ec).sram_bytes(lut_b)
        from .hardware_model import CODOMAIN_TO_HW_OPERAND
        mma = cu.mma_for(CODOMAIN_TO_HW_OPERAND.get(ec, HwOperand.BF16)) or cu.mma_for(HwOperand.BF16)
        grid = sm120_warp_grid(bm, bn, nsg, mma.tile_m, mma.tile_n)
        if grid is None:
            return None
        wm_r, wn_r = grid
        k_frag = min(bk, mma.tile_k)
        radix = mr is not None
        replicated = (wn_r * bm + wm_r * bn if radix else
                      wn_r * bm * ab_bpe + wm_r * bn * wb_bpe)
        fragment_words = math.ceil(replicated * k_frag / (threads * cu.reg_word_bytes))
        tiles = mr.row_pack * mr.col_pack + 1 if radix else 1
        accum_words = math.ceil(bm * bn * mma.acc_bits / (threads * cu.reg_word_bytes * 8))
        est_regs = tiles * accum_words + fragment_words + frame_regs + decode_vregs

    if sram_b > cu.usable_sram_bytes or est_regs > cu.max_regs_per_thread:
        return None
    return TransducerFootprint(
        sram_bytes=sram_b, est_regs=est_regs, decode_alu_ops=dec_ops,
        weight_bpe_bytes=wb_bpe, lut_sram_bytes=lut_b, vec_pub=vec_pub,
        uses_tg_decode=uses_tg, k_hi=k_hi, radix_spec=mr,
        codebook_space_s=0, codebook_group_dim=1,
    )

def resolve_cuda_codomain(prog: CodecMicroProgram) -> ExecCodomain:
    """Resolve canonical SM 120 CUDA execution codomain for a ``CodecMicroProgram``.

    Codecs whose ``DequantAtomOp``s declare ``output_codomain == ExecCodomain.I8``
    (e.g. ``StreamLutCode(codebook_codomain=ExecCodomain.I8)``, ``E8``, ``D4``, ``rANS``,
    ``mealy_rans``, carry-free ``MixedRadixPack``, ``OzakiCrtCode``, ``ZERO``) lower to
    ``ExecCodomain.I8`` when I8-targetable (no un-hoisted ``OrthoTransformOp`` or float FMA);
    all other decode/encode programs lower to ``ExecCodomain.F32`` unless overridden explicitly.
    """
    if prog.direction == Direction.ENCODE:
        return ExecCodomain.F32
    deqs = [op for op in prog.ops if isinstance(op, DequantAtomOp)]
    if deqs and all(op.output_codomain == ExecCodomain.I8 for op in deqs) and _micro_is_i8_targetable(prog):
        return ExecCodomain.I8
    return ExecCodomain.F32


def emit_codec_cuda(
    prog: CodecMicroProgram,
    fn_name: str,
    *,
    codomain: ExecCodomain | None = None,
    row_var: str | None = None,
    defer_row_scale: bool = True,
    defer_blk_scale: bool = True,
    alu_policy: CudaAluMode | str = "auto",
) -> str:
    eff_cd = resolve_cuda_codomain(prog) if codomain is None else codomain
    return CodecMicroEmitter(
        CudaBackend(
            eff_cd,
            row_var=row_var,
            defer_row_scale=defer_row_scale,
            defer_blk_scale=defer_blk_scale,
            alu_policy=alu_policy,
        )
    ).emit(prog, fn_name)


def emit_page_cuda(
    page: CodecPage,
    fn_name: str,
    direction: Direction,
    *,
    codomain: ExecCodomain | None = None,
    with_scale: bool = False,
    alu_policy: CudaAluMode | str = "auto",
) -> str:
    is_enc = direction == Direction.ENCODE
    prog = page.program(direction)
    eff_cd = resolve_cuda_codomain(prog) if codomain is None else codomain
    if eff_cd not in (ExecCodomain.I8, ExecCodomain.F32):
        raise NotImplementedError(f"TODO: emit_page_cuda unsupported codomain={eff_cd!r}")
    is_i8 = eff_cd == ExecCodomain.I8
    io_ty = "int8_t" if is_i8 else "float"
    smap, inner_fn = page.layout.stream_map(), f"{fn_name}_core"
    core_src = CodecMicroEmitter(CudaBackend(eff_cd, alu_policy=alu_policy)).emit(prog, inner_fn)
    ptr_lines: list[str] = []
    extra_params: list[str] = []
    call_args: list[str] = []
    scale_roles = (StreamRole.SCALE, StreamRole.ROW_SCALE, StreamRole.GLOBAL_SCALE, StreamRole.BLK64_SCALE)
    scale_spec: BufferSpec | None = None
    if is_enc:
        call_args.extend(["in_a", "in_b"])
        for sp in prog.inputs:
            if sp.is_scalar:
                call_args.append("0u")
            else:
                cty = BUFFER_ABI[sp.dtype].cuda
                extra_params.append(f"const {cty}* __restrict__ p_{sp.name}")
                call_args.append(f"p_{sp.name}")
        for sp in prog.outputs:
            dt, bb, off, _ = smap[sp.name]; cty = BUFFER_ABI[dt].cuda
            ptr_lines.append(f"    {cty}* p_{sp.name} = reinterpret_cast<{cty}*>(page_base + {off}u + blk_idx * {bb}u);")
            call_args.append(f"p_{sp.name}")
            if scale_spec is None and sp.role in scale_roles:
                scale_spec = sp
    else:
        for sp in prog.inputs:
            if sp.is_scalar:
                call_args.append("0u")
            elif sp.name in smap:
                dt, bb, off, _ = smap[sp.name]; cty = BUFFER_ABI[dt].cuda
                ptr_lines.append(f"    const {cty}* p_{sp.name} = reinterpret_cast<const {cty}*>(page_base + {off}u + blk_idx * {bb}u);")
                call_args.append(f"p_{sp.name}")
                if scale_spec is None and sp.role in scale_roles:
                    scale_spec = sp
            else:
                cty = BUFFER_ABI[sp.dtype].cuda
                extra_params.append(f"const {cty}* __restrict__ p_{sp.name}")
                call_args.append(f"p_{sp.name}")
    scale_lines: list[str] = []
    if with_scale:
        if is_enc:
            if scale_spec is None:
                scale_lines.append("    (void)in_scale;")
            elif scale_spec.dtype == BufferDtype.F32:
                scale_lines.append(f"    if (lane == 0u) {{ p_{scale_spec.name}[0] = in_scale; }}")
            elif scale_spec.dtype == BufferDtype.F16:
                scale_lines.append(f"    if (lane == 0u) {{ *reinterpret_cast<__half*>(&p_{scale_spec.name}[0]) = f32_to_f16_rn(in_scale); }}")
            else:
                raise NotImplementedError(f"TODO: emit_page_cuda(ENCODE, with_scale=True) unsupported scale dtype={scale_spec.dtype!r}")
        else:
            if scale_spec is None:
                scale_lines.append("    out_scale = 1.0f;")
            elif scale_spec.dtype == BufferDtype.F32:
                scale_lines.append(f"    out_scale = p_{scale_spec.name}[0];")
            elif scale_spec.dtype == BufferDtype.F16:
                scale_lines.append(f"    out_scale = __half2float(*reinterpret_cast<const __half*>(&p_{scale_spec.name}[0]));")
            elif scale_spec.dtype == BufferDtype.U8:
                sc_op = next((o for o in prog.ops if isinstance(o, ScaleApplyOp) and o.scale_buf == scale_spec.name), None)
                if sc_op is not None and sc_op.scale_fmt == ScaleEncoding.E4M3:
                    scale_lines.append(f"    out_scale = fp8_e4m3_to_f32(p_{scale_spec.name}[lane >> 3u]);")
                elif sc_op is not None and sc_op.scale_fmt == ScaleEncoding.E8M0:
                    scale_lines.append(f"    out_scale = __uint_as_float(static_cast<uint32_t>(p_{scale_spec.name}[lane >> 4u]) << 23u);")
                else:
                    raise NotImplementedError(f"TODO: emit_page_cuda(DECODE, with_scale=True) unsupported u8 scale_fmt for {scale_spec.name!r}")
            else:
                raise NotImplementedError(f"TODO: emit_page_cuda(DECODE, with_scale=True) unsupported scale dtype={scale_spec.dtype!r}")
    if is_enc:
        base_sig = (
            f"{io_ty} in_a, {io_ty} in_b, float in_scale, uint8_t* __restrict__ page_base, uint32_t blk_idx, uint32_t lane"
            if with_scale else
            f"{io_ty} in_a, {io_ty} in_b, uint8_t* __restrict__ page_base, uint32_t blk_idx, uint32_t lane"
        )
    else:
        base_sig = (
            f"const uint8_t* __restrict__ page_base, uint32_t blk_idx, uint32_t lane, {io_ty}& out_a, {io_ty}& out_b, float& out_scale"
            if with_scale else
            f"const uint8_t* __restrict__ page_base, uint32_t blk_idx, uint32_t lane, {io_ty}& out_a, {io_ty}& out_b"
        )
    sig = base_sig + ((", " + ", ".join(extra_params)) if extra_params else "")
    tail = ["lane"] if is_enc else ["lane", "out_a", "out_b"]
    body_lines = [*ptr_lines, f"    {inner_fn}(" + ", ".join(call_args + tail) + ");", *scale_lines]
    return core_src + f"\n__device__ __forceinline__ void {fn_name}({sig}) {{\n" + "\n".join(body_lines) + "\n}\n"


def emit_codec_page_pack_cuda(
    expr: CodecExpr,
    fn_name: str,
    *,
    page_bytes: int = 4096,
    skip_fwht: bool = True,
    codomain: ExecCodomain | None = None,
    with_scale: bool = False,
    alu_policy: CudaAluMode | str = "auto",
) -> str:
    return emit_page_cuda(
        CodecPage.bind(expr, skip_fwht=skip_fwht, page_bytes=page_bytes),
        fn_name,
        Direction.ENCODE,
        codomain=codomain,
        with_scale=with_scale,
        alu_policy=alu_policy,
    )


def emit_codec_page_unpack_cuda(
    expr: CodecExpr,
    fn_name: str,
    *,
    page_bytes: int = 4096,
    skip_fwht: bool = True,
    codomain: ExecCodomain | None = None,
    with_scale: bool = False,
    alu_policy: CudaAluMode | str = "auto",
) -> str:
    return emit_page_cuda(
        CodecPage.bind(expr, skip_fwht=skip_fwht, page_bytes=page_bytes),
        fn_name,
        Direction.DECODE,
        codomain=codomain,
        with_scale=with_scale,
        alu_policy=alu_policy,
    )


def pack_waterfilling_breakpoint_table(table: Any) -> bytes:
    """Pack a ``WaterfillingBreakpointTable`` into little-endian POD bytes for runtime GPU waterfilling dispatch.

    Layout:
      - Header (16 B): ``(num_breakpoints: u32, block_size: u32, target_kl: f32, temperature: f32)``
      - ``lam_hi[num_breakpoints]: f32`` (with ``+inf`` encoded as ``3.4028235e38`` for fast-math comparison)
      - ``codec_ids[num_breakpoints]: i32``
      - ``unit_distortions[num_breakpoints]: f32``
    """
    bps = tuple(getattr(table, "breakpoints", ()) or ())
    nb = len(bps)
    if nb == 0:
        raise ValueError("Cannot pack empty WaterfillingBreakpointTable")
    hdr = struct.pack("<IIff", nb, int(table.block_size), float(table.target_kl), float(table.temperature))
    lam_hi = struct.pack(f"<{nb}f", *(3.4028234663852886e38 if not math.isfinite(float(b.lam_hi)) else float(b.lam_hi) for b in bps))
    cids = struct.pack(f"<{nb}i", *(int(b.codec_idx) for b in bps))
    dists = struct.pack(f"<{nb}f", *(float(b.unit_distortion) for b in bps))
    return hdr + lam_hi + cids + dists


def emit_waterfilling_dispatch_air_ssa(
    table: Any,
    fn_name: str = "mesh_waterfill_dispatch",
    *,
    page_bytes: int = 4096,
) -> tuple[str, tuple[tuple[str, str, str], ...]]:
    """Emit fused AIR64 LLVM IR kernel executing online ``WaterfillingBreakpointTable`` selection AND activation encoding.

    Each 32-lane SIMD threadgroup handles one 64-element activation block:
      1. Computes live block L2 energy ``e_b = sum_{j=0}^{63} x_j^2`` via ``@air.simd_sum.f32``.
      2. Evaluates ``eff_lam = max(0, lam_scale * e_b)`` and selects ``sel_cid`` from ``bp_lam_hi/bp_codec_ids``.
      3. Writes ``(out_codec_ids[blk], out_energy[blk])`` and broadcasts ``sel_cid`` across all 32 SIMD lanes.
      4. Switches on ``sel_cid`` into the compiled ``emit_codec_air_ssa`` encoder for that breakpoint's ``CodecExpr``,
         writing the quantized payload & scale streams directly into ``out_pages + blk * page_bytes``.
    """
    bps = tuple(getattr(table, "breakpoints", ()) or ())
    nb = len(bps)
    if nb == 0:
        raise ValueError("Cannot emit AIR waterfilling dispatch for empty WaterfillingBreakpointTable")
    dyn_args: tuple[tuple[str, str, str], ...] = (
        ("buf_r", "float", "X"),
        ("buf_r", "float", "bp_lam_hi"),
        ("buf_r", "i32", "bp_codec_ids"),
        ("buf_w", "i32", "out_codec_ids"),
        ("buf_w", "float", "out_energy"),
        ("buf_r", "float", "lam_scale_buf"),
        ("buf_rw", "u8", "out_pages"),
        ("group_u1", "", "blk"),
        ("lane", "", "lane"),
    )
    lines: list[str] = [
        f"define void @{fn_name}("
        "float addrspace(1)* %X, float addrspace(1)* %bp_lam_hi, i32 addrspace(1)* %bp_codec_ids, "
        "i32 addrspace(1)* %out_codec_ids, float addrspace(1)* %out_energy, float addrspace(1)* %lam_scale_buf, "
        "i8 addrspace(1)* %out_pages, i32 %blk, i32 %lane) #0 {",
        "entry:",
        "  %blk64 = zext i32 %blk to i64",
        "  %base = shl nuw i64 %blk64, 6",
        f"  %page_off = mul nuw i64 %blk64, {int(page_bytes)}",
        "  %page_ptr = getelementptr inbounds i8, i8 addrspace(1)* %out_pages, i64 %page_off",
        "  %l2 = shl nuw i32 %lane, 1",
        "  %l2_1 = or i32 %l2, 1",
        "  %l2_64 = zext i32 %l2 to i64",
        "  %l2_1_64 = zext i32 %l2_1 to i64",
        "  %o0 = add nuw i64 %base, %l2_64",
        "  %o1 = add nuw i64 %base, %l2_1_64",
        "  %p0 = getelementptr inbounds float, float addrspace(1)* %X, i64 %o0",
        "  %p1 = getelementptr inbounds float, float addrspace(1)* %X, i64 %o1",
        "  %x0 = load float, float addrspace(1)* %p0, align 4",
        "  %x1 = load float, float addrspace(1)* %p1, align 4",
        "  %sq0 = fmul fast float %x0, %x0",
        "  %sq1 = fmul fast float %x1, %x1",
        "  %psq = fadd fast float %sq0, %sq1",
        "  %eb = call fast float @air.simd_sum.f32(float %psq) #15",
        "  %lam = load float, float addrspace(1)* %lam_scale_buf, align 4",
        "  %eff0 = fmul fast float %lam, %eb",
        "  %pos = fcmp fast ogt float %eff0, 0.000000e+00",
        "  %eff = select i1 %pos, float %eff0, float 0.000000e+00",
        f"  %c_last_p = getelementptr inbounds i32, i32 addrspace(1)* %bp_codec_ids, i64 {nb - 1}",
        "  %c_last = load i32, i32 addrspace(1)* %c_last_p, align 4",
    ]
    cur_cid = "%c_last"
    for bi in range(nb - 2, -1, -1):
        lines.extend([
            f"  %lh_p{bi} = getelementptr inbounds float, float addrspace(1)* %bp_lam_hi, i64 {bi}",
            f"  %lh{bi} = load float, float addrspace(1)* %lh_p{bi}, align 4",
            f"  %cid_p{bi} = getelementptr inbounds i32, i32 addrspace(1)* %bp_codec_ids, i64 {bi}",
            f"  %cid{bi} = load i32, i32 addrspace(1)* %cid_p{bi}, align 4",
            f"  %lt{bi} = fcmp olt float %eff, %lh{bi}",
            f"  %sel{bi} = select i1 %lt{bi}, i32 %cid{bi}, i32 {cur_cid}",
        ])
        cur_cid = f"%sel{bi}"
    lines.extend([
        f"  %sel_bc = call i32 @air.simd_shuffle.i32(i32 {cur_cid}, i16 0) #15",
        "  %is_l0 = icmp eq i32 %lane, 0",
        "  br i1 %is_l0, label %write_meta, label %dispatch_enc",
        "write_meta:",
        "  %oc_p = getelementptr inbounds i32, i32 addrspace(1)* %out_codec_ids, i64 %blk64",
        "  store i32 %sel_bc, i32 addrspace(1)* %oc_p, align 4",
        "  %oe_p = getelementptr inbounds float, float addrspace(1)* %out_energy, i64 %blk64",
        "  store float %eb, float addrspace(1)* %oe_p, align 4",
        "  br label %dispatch_enc",
        "dispatch_enc:",
    ])
    # Deduplicate breakpoints by codec_idx and emit a switch over every selected codec's encode micro-program.
    seen_cids: list[tuple[int, Any]] = []
    seen_set: set[int] = set()
    for bp in bps:
        cid_i = int(bp.codec_idx)
        if cid_i not in seen_set:
            seen_set.add(cid_i)
            seen_cids.append((cid_i, bp.codec))
    sw_arms = " ".join(f"i32 {cid_i}, label %enc_c{cid_i}" for cid_i, _ in seen_cids)
    lines.append(f"  switch i32 %sel_bc, label %done [ {sw_arms} ]")
    for cid_i, c_expr in seen_cids:
        lines.append(f"enc_c{cid_i}:")
        enc_prog = lower_codec_expr(c_expr, direction=Direction.ENCODE, skip_fwht=True, wire_page_mode=True)
        lay = codec_page_layout(enc_prog, page_bytes=page_bytes)
        bmap: dict[str, str] = {}
        bty: dict[str, str] = {}
        for nm, _dt, _bb, off, _al in lay.stream_specs:
            p_nm = f"%wf_p{cid_i}_{nm}"
            lines.append(f"  {p_nm} = getelementptr inbounds i8, i8 addrspace(1)* %page_ptr, i64 {off}")
            bmap[nm], bty[nm] = p_nm, "i8"
        lines.append(emit_codec_air_ssa(enc_prog, f"wf_c{cid_i}", lane_var="%lane", in_pair=("%x0", "%x1"), buf_map=bmap, buf_types=bty))
        lines.append("  br label %done")
    lines.extend(["done:", "  ret void", "}"])
    return "\n".join(lines) + "\n", dyn_args


def emit_waterfilling_dispatch_cuda(
    table: Any,
    fn_name: str = "sm120_waterfill_dispatch",
    *,
    page_bytes: int = 4096,
) -> str:
    """Emit fused CUDA kernel executing online ``WaterfillingBreakpointTable`` selection AND activation encoding on SM120."""
    bps = tuple(getattr(table, "breakpoints", ()) or ())
    nb = len(bps)
    if nb == 0:
        raise ValueError("Cannot emit CUDA waterfilling dispatch for empty WaterfillingBreakpointTable")
    seen_cids: list[tuple[int, Any]] = []
    seen_set: set[int] = set()
    for bp in bps:
        cid_i = int(bp.codec_idx)
        if cid_i not in seen_set:
            seen_set.add(cid_i)
            seen_cids.append((cid_i, bp.codec))
    helpers: list[str] = []
    cases: list[str] = []
    for cid_i, c_expr in seen_cids:
        h_fn = f"{fn_name}_enc_c{cid_i}"
        helpers.append(emit_codec_page_pack_cuda(c_expr, h_fn, page_bytes=page_bytes, skip_fwht=True, codomain=ExecCodomain.F32))
        cases.append(f"        case {cid_i}: {h_fn}(x0, x1, page_ptr, 0u, lane); break;")
    return "\n".join(helpers) + f"""
extern "C" __global__ void {fn_name}(
    const float* __restrict__ X,
    const float* __restrict__ bp_lam_hi,
    const int32_t* __restrict__ bp_codec_ids,
    int32_t* __restrict__ out_codec_ids,
    float* __restrict__ out_energy,
    uint8_t* __restrict__ out_pages,
    float lam_scale,
    int32_t n_blocks
) {{
    const int32_t blk = (int32_t)blockIdx.x;
    const uint32_t lane = threadIdx.x & 31u;
    if (blk >= n_blocks) return;
    const int64_t base = ((int64_t)blk) << 6;
    const float x0 = X[base + (int64_t)(lane * 2u)];
    const float x1 = X[base + (int64_t)(lane * 2u + 1u)];
    float eb = x0 * x0 + x1 * x1;
    for (int off = 16; off > 0; off >>= 1) eb += __shfl_xor_sync(0xFFFFFFFFu, eb, off);
    int32_t sel = bp_codec_ids[{nb - 1}];
    const float eff = fmaxf(0.0f, lam_scale * eb);
    #pragma unroll
    for (int i = {nb - 2}; i >= 0; --i) {{
        if (eff < bp_lam_hi[i]) sel = bp_codec_ids[i];
    }}
    sel = __shfl_sync(0xFFFFFFFFu, sel, 0);
    if (lane == 0u) {{
        out_codec_ids[blk] = sel;
        out_energy[blk] = eb;
    }}
    uint8_t* page_ptr = out_pages + (int64_t)blk * {int(page_bytes)}LL;
    switch (sel) {{
""" + "\n".join(cases) + """
        default: break;
    }
}
"""


# ============================================================================
# SM 120 Co-Packed 64x64 Tile Layout, CTA Shared-LUT Preload & Decode Cost Model
# ============================================================================

SM120_COPACKED_LAYOUT_ID: str = "copacked_64x64_v1"
SM120_TRIT5_LUT_BYTES: int = 243 * 4  # 972 B
SM120_TRIT5_LUT_SMEM_BYTES: int = ((SM120_TRIT5_LUT_BYTES + 15) // 16) * 16  # 976 B (16B aligned)


@dataclass(frozen=True)
class Sm120CopackedTileSpec:
    """Exact byte-offset contract for ``copacked_64x64_v1`` SM 120 sub-4 weight tiles.

    For weight ``(N, K)`` (``N % 64 == 0``, ``K % 64 == 0``), ``num_k_blks = K // 64``,
    tile index ``t = n_tile * num_k_blks + k_blk`` (contiguous across K-blocks for sequential
    GDDR7 prefetch). Every section inside the ``64x64`` tile is 64-byte aligned (exact multiple
    of 16 bytes, zero padding):
      1. ``bulk``: ``64 * bulk_bytes_per_row`` bytes, row-major ``row 0..63``.
      2. ``sp_idx`` (if ``sparse_k > 0``): ``64 * sparse_k`` bytes (``uint8_t[64][sparse_k]``).
      3. ``sp_val`` (if ``sparse_k > 0``): ``64 * sparse_k`` bytes (``int8_t[64][sparse_k]``).
      4. ``blk_scale``: ``64 * scale_bytes_per_row`` bytes (FP16=2B, UE8M0=1B/2B, FP32=4B).
    """

    layout_id: str
    tile_n: int
    tile_k: int
    n_dim: int
    k_dim: int
    num_n_tiles: int
    num_k_blks: int
    total_tiles: int
    bulk_kind: str
    bulk_bytes_per_row: int
    sparse_k: int
    scale_fmt: ScaleFmt
    scale_bytes_per_row: int
    bulk_off: int
    bulk_bytes: int
    sp_idx_off: int
    sp_idx_bytes: int
    sp_val_off: int
    sp_val_bytes: int
    scale_off: int
    scale_bytes: int
    tile_bytes: int
    tile_v4: int
    total_bytes: int
    effective_bpw: float
    w_mul: int
    lut_stream_name: str | None
    lut_entries: int
    has_fwht64: bool
    rad_sign_mask: int

    @property
    def stream_keys(self) -> tuple[str, ...]:
        return ("copack", self.lut_stream_name) if self.lut_stream_name else ("copack",)

    @property
    def lut_smem_bytes(self) -> int:
        if self.bulk_kind == "trit5":
            return SM120_TRIT5_LUT_SMEM_BYTES
        if self.bulk_kind == "swar_tans":
            return 128
        return 0


def describe_sm120_copacked_tile(
    weight_codec: CodecExpr,
    n_dim: int,
    k_dim: int,
    *,
    scale_bytes_per_row_override: int | None = None,
) -> Sm120CopackedTileSpec:
    """Derive the exact pinned ``copacked_64x64_v1`` byte layout for a sub-4 ``CodecExpr``."""
    n_i, k_i = int(n_dim), int(k_dim)
    if n_i <= 0 or (n_i % 64) != 0 or k_i <= 0 or (k_i % 64) != 0:
        raise ValueError(
            f"copacked_64x64_v1 requires positive N, K divisible by 64, got n_dim={n_dim}, k_dim={k_dim}"
        )

    has_fwht64 = False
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
                        f"TODO: describe_sm120_copacked_tile requires FWHT block_size=64, got {b.block_size}"
                    )
                if cur.is_transposed:
                    raise NotImplementedError(
                        "TODO: describe_sm120_copacked_tile does not support transposed OrthoWrap"
                    )
                has_fwht64 = True
                m_val = 0 if b.kind == OrthoKind.PLAIN_FWHT else (int(b.rad_sign_mask) & _MASK64)
                if ortho_mask is None:
                    ortho_mask = m_val
                cur = cur.inner
            else:
                raise NotImplementedError(
                    f"TODO: describe_sm120_copacked_tile unsupported OrthoBasis {b!r}"
                )
        else:
            if not cur.folded_into_norm:
                raise NotImplementedError(
                    "TODO: describe_sm120_copacked_tile requires DiagonalGauge(folded_into_norm=True)"
                )
            cur = cur.inner

    rad_sign_mask = ortho_mask if ortho_mask is not None else ((int(RAD_FWHT64_BASIS.rad_sign_mask) & _MASK64) if has_fwht64 else 0)

    sparse_k = 0
    if isinstance(cur, SparseOutlierSplit):
        if int(cur.block_size) != 64:
            raise NotImplementedError(
                f"TODO: describe_sm120_copacked_tile requires SparseOutlierSplit block_size=64, got {cur.block_size}"
            )
        sparse_k = int(cur.k_outliers)
        if sparse_k < 0 or sparse_k > 8:
            raise ValueError(f"copacked_64x64_v1 requires 0 <= sparse_k <= 8, got {sparse_k}")
        if sparse_k > 0 and not (isinstance(cur.outlier, CodecAtom) and cur.outlier.kind == AtomKind.INT8):
            raise NotImplementedError(
                f"TODO: describe_sm120_copacked_tile SparseOutlierSplit requires ATOM_INT8 outlier, got {cur.outlier!r}"
            )
        cur = cur.bulk
        while isinstance(cur, DiagonalGauge):
            if not cur.folded_into_norm:
                raise NotImplementedError(
                    "TODO: describe_sm120_copacked_tile requires DiagonalGauge(folded_into_norm=True)"
                )
            cur = cur.inner

    lut_stream_name: str | None = None
    if isinstance(cur, MixedRadixPack) and cur.storage_packing == "trit5":
        bulk_kind = "trit5"
        bulk_bpr = 13
        scale_fmt = cur.scale_fmt
        w_mul = 16 if sparse_k > 0 else 1
        lut_entries = 243
    elif isinstance(cur, MixedRadixPack) and cur.storage_packing == "tq1_0":
        bulk_kind = "tq1_0"
        bulk_bpr = 13
        scale_fmt = cur.scale_fmt
        w_mul = 16 if sparse_k > 0 else 1
        lut_stream_name = None
        lut_entries = 0
    elif isinstance(cur, MixedRadixPack) and cur.storage_packing == "bitplane2":
        bulk_kind = "bitplane2"
        bulk_bpr = 16
        scale_fmt = cur.scale_fmt
        w_mul = 16 if sparse_k > 0 else 1
        lut_stream_name = None
        lut_entries = 0
    elif isinstance(cur, MixedRadixPack) and cur.storage_packing == "swar_tans":
        bulk_kind = "swar_tans"
        bulk_bpr = 20  # 16 B uint32_t[4] stream words + 4 B uint32_t init state4 per 64-elem row
        scale_fmt = cur.scale_fmt
        w_mul = 16 if sparse_k > 0 else 1
        lut_stream_name = "bulk_tans_lut" if sparse_k > 0 else "tans_lut"
        lut_entries = 32
    elif (
        isinstance(cur, StreamLutCode)
        and int(cur.bits_per_index) in (2, 3)
        and int(cur.group_dim) == 1
        and int(cur.stages) == 1
        and cur.codebook_codomain == ExecCodomain.I8
        and cur.entropy_wrap is None
    ):
        bits = int(cur.bits_per_index)
        bulk_kind = "lut2b" if bits == 2 else "lut3b"
        bulk_bpr = 16 if bits == 2 else 24
        scale_fmt = cur.scale_fmt
        w_mul = 1
        lut_stream_name = "bulk_lut" if sparse_k > 0 else "lut"
        lut_entries = 1 << bits
    else:
        raise NotImplementedError(
            f"TODO: describe_sm120_copacked_tile unsupported sub-4 weight_codec={weight_codec!r}"
        )

    if scale_bytes_per_row_override is not None:
        scale_bpr = int(scale_bytes_per_row_override)
        if scale_bpr not in (0, 1, 2, 4):
            raise ValueError(f"Unsupported scale_bytes_per_row_override={scale_bpr}; expected 0, 1, 2, or 4")
    elif scale_fmt == ScaleFmt.BLK64_FP16:
        scale_bpr = 2
    elif scale_fmt == ScaleFmt.BLK64_FP32:
        scale_bpr = 4
    elif scale_fmt == ScaleFmt.BLK32_E8M0:
        scale_bpr = 2
    elif scale_fmt in (ScaleFmt.NONE, ScaleFmt.PER_ROW_FP32):
        scale_bpr = 0
    else:
        raise NotImplementedError(
            f"TODO: describe_sm120_copacked_tile unsupported scale_fmt={scale_fmt!r}"
        )

    bulk_off = 0
    bulk_bytes = 64 * bulk_bpr
    sp_idx_off = bulk_off + bulk_bytes
    sp_idx_bytes = 64 * sparse_k
    sp_val_off = sp_idx_off + sp_idx_bytes
    sp_val_bytes = 64 * sparse_k
    scale_off = sp_val_off + sp_val_bytes
    scale_bytes = 64 * scale_bpr
    tile_bytes = scale_off + scale_bytes
    if (tile_bytes % 16) != 0:
        raise AssertionError(f"copacked_64x64_v1 tile_bytes={tile_bytes} not a multiple of 16")

    num_n_tiles = n_i // 64
    num_k_blks = k_i // 64
    total_tiles = num_n_tiles * num_k_blks
    return Sm120CopackedTileSpec(
        layout_id=SM120_COPACKED_LAYOUT_ID,
        tile_n=64,
        tile_k=64,
        n_dim=n_i,
        k_dim=k_i,
        num_n_tiles=num_n_tiles,
        num_k_blks=num_k_blks,
        total_tiles=total_tiles,
        bulk_kind=bulk_kind,
        bulk_bytes_per_row=bulk_bpr,
        sparse_k=sparse_k,
        scale_fmt=scale_fmt,
        scale_bytes_per_row=scale_bpr,
        bulk_off=bulk_off,
        bulk_bytes=bulk_bytes,
        sp_idx_off=sp_idx_off,
        sp_idx_bytes=sp_idx_bytes,
        sp_val_off=sp_val_off,
        sp_val_bytes=sp_val_bytes,
        scale_off=scale_off,
        scale_bytes=scale_bytes,
        tile_bytes=tile_bytes,
        tile_v4=tile_bytes // 16,
        total_bytes=total_tiles * tile_bytes,
        effective_bpw=(tile_bytes * 8.0) / 4096.0,
        w_mul=w_mul,
        lut_stream_name=lut_stream_name,
        lut_entries=lut_entries,
        has_fwht64=has_fwht64,
        rad_sign_mask=rad_sign_mask,
    )


@dataclass(frozen=True)
class Sm120Sub4DecodePlan:
    """SM 120 decode strategy selected by the sub-4 ALU + shared-LUT cost model."""

    bulk_kind: str
    strategy: str  # "bitplane_lop3_dp4a" | "smem_lut243" | "swar_ffma" | "reg_prmt_lut4" | "reg_prmt_lut8" | "smem_tans_lut32"
    lut_smem_bytes: int
    alu_cycles_per_32w: float
    lds_ops_per_32w: int
    reason: str

    @property
    def decode_strategy(self) -> str:
        return self.strategy


def plan_sm120_sub4_decode_cost(
    codec_or_micro: CodecExpr | CodecMicroProgram,
    *,
    lut_budget_bytes: int = 2048,
    alu_policy: CudaAluMode | str = "auto",
) -> Sm120Sub4DecodePlan:
    """Analytical SM 120 sub-4 decode cost model selecting zero-LUT bitplane vs shared-memory LUT vs SWAR-FFMA / register PRMT."""
    micro = (
        lower_codec_expr(codec_or_micro, direction=Direction.DECODE, skip_fwht=True)
        if isinstance(codec_or_micro, CodecExpr)
        else codec_or_micro
    )
    budget = max(0, int(lut_budget_bytes))
    deqs = [op for op in micro.ops if isinstance(op, DequantAtomOp)]
    for op in deqs:
        if op.atom_kind == MicroAtom.MIXED_RADIX_I8 and op.swar_storage_packing == "bitplane2":
            # 32 weights = 8 B (pos_u32 + neg_u32), pure register LOP3/IMAD bit-scatter -> DP4A:
            # 0 B SMEM LUT, 0 LUT LDS ops, 0 constant-cache/bank-conflict cost.
            bp_cyc = _sm120_dual_pipe_cycles(0.0, 8.0)
            return Sm120Sub4DecodePlan(
                bulk_kind="bitplane2",
                strategy="bitplane_lop3_dp4a",
                lut_smem_bytes=0,
                alu_cycles_per_32w=bp_cyc,
                lds_ops_per_32w=0,
                reason="zero_lut_bitplane2_lop3_dp4a(0B_smem,0_bank_conflicts)",
            )
        if op.atom_kind == MicroAtom.MIXED_RADIX_I8 and op.swar_storage_packing == "tq1_0":
            # 32 weights = 7 packed TQ1_0 bytes (13 B/64w = exact trit5 footprint), pure uint16x2 SWAR (x*3)>>8:
            # 0 B SMEM LUT, 0 LUT LDS ops, 0 bank conflicts.
            tq1_cyc = _sm120_dual_pipe_cycles(0.0, 12.0)
            return Sm120Sub4DecodePlan(
                bulk_kind="tq1_0",
                strategy="tq1_0_swar_mul3_dp4a",
                lut_smem_bytes=0,
                alu_cycles_per_32w=tq1_cyc,
                lds_ops_per_32w=0,
                reason="zero_lut_tq1_0_swar_mul3_dp4a(0B_smem,0_bank_conflicts,13B_row)",
            )
        if op.atom_kind == MicroAtom.MIXED_RADIX_I8 and op.swar_storage_packing == "trit5":
            # 32 weights = 7 packed trit5 bytes:
            # - Shared-memory LUT (972 B = 976 B aligned): 7 LDS.32 + 9 PRMT + 7 LOP3 = ~16 INT ops (~0.25 cyc/warp-slot)
            # - Zero-LUT SWAR-FFMA Barrett /3: 7 * (4 FFMA + 4 PRMT + 1 IMAD) = ~63 ops (~0.62 cyc/warp-slot)
            smem_cyc = _sm120_dual_pipe_cycles(0.0, 16.0)
            ffma_dec = select_cuda_alu_mode(
                CudaAluChainProfile(
                    chain_len=4, num_independent_streams=2, max_operand_bits=8,
                    boundary_bitops=1, splice_strip_ops=2, has_exact_mantissa_const=True,
                ),
                policy=alu_policy,
            )
            ffma_cyc = min(ffma_dec.cycles_ffma, ffma_dec.cycles_imad, ffma_dec.cycles_interleaved) * 3.5
            if SM120_TRIT5_LUT_SMEM_BYTES <= budget and smem_cyc <= ffma_cyc:
                return Sm120Sub4DecodePlan(
                    bulk_kind="trit5",
                    strategy="smem_lut243",
                    lut_smem_bytes=SM120_TRIT5_LUT_SMEM_BYTES,
                    alu_cycles_per_32w=smem_cyc,
                    lds_ops_per_32w=14,
                    reason=f"smem_lut243_wins(972B<={budget}B,cyc={smem_cyc:.3f}<=ffma={ffma_cyc:.3f})",
                )
            return Sm120Sub4DecodePlan(
                bulk_kind="trit5",
                strategy="swar_ffma",
                lut_smem_bytes=0,
                alu_cycles_per_32w=ffma_cyc,
                lds_ops_per_32w=7,
                reason=f"swar_ffma_selected(budget={budget}B,mode={ffma_dec.mode.value})",
            )
        if op.atom_kind == MicroAtom.MIXED_RADIX_I8 and op.swar_storage_packing == "swar_tans":
            return Sm120Sub4DecodePlan(
                bulk_kind="swar_tans",
                strategy="smem_tans_lut32",
                lut_smem_bytes=128,
                alu_cycles_per_32w=_sm120_dual_pipe_cycles(0.0, 48.0),
                lds_ops_per_32w=32,
                reason="smem_tans_lut32(128B)",
            )
        if op.atom_kind == MicroAtom.LUT_I8 and int(op.lut_entries) == 4:
            return Sm120Sub4DecodePlan(
                bulk_kind="lut2b",
                strategy="reg_prmt_lut4",
                lut_smem_bytes=16,
                alu_cycles_per_32w=_sm120_dual_pipe_cycles(0.0, 16.0),
                lds_ops_per_32w=2,
                reason="reg_prmt_lut4(4B_broadcast)",
            )
        if op.atom_kind == MicroAtom.LUT_I8 and int(op.lut_entries) == 8:
            return Sm120Sub4DecodePlan(
                bulk_kind="lut3b",
                strategy="reg_prmt_lut8",
                lut_smem_bytes=16,
                alu_cycles_per_32w=_sm120_dual_pipe_cycles(0.0, 24.0),
                lds_ops_per_32w=3,
                reason="reg_prmt_lut8(8B_broadcast)",
            )
    return Sm120Sub4DecodePlan(
        bulk_kind="generic",
        strategy="smem_generic_lut",
        lut_smem_bytes=0,
        alu_cycles_per_32w=_micro_decode_alu_ops(micro),
        lds_ops_per_32w=16,
        reason="generic_micro_ir",
    )


def plan_sm120_cta_lut_preload(
    micro_or_expr: CodecMicroProgram | CodecExpr,
    arg_prefix: str,
    *,
    smem_base_expr: str,
    threads: int,
    lut_budget_bytes: int | None = None,
    budget_bytes: int | None = None,
    indent: str = "    ",
    trit5_lut_sym: str = "s_t5lut",
) -> tuple[list[str], dict[str, str], int, list[str]]:
    """SM 120 CTA shared-memory LUT preload planner covering ``trit5`` (`972 B`), ``lut2b``/``lut3b``, ``swar_tans``, and generic LUT streams."""
    from .sm120_nvrtc_runtime import (
        SM120_CTA_LUT_SMEM_BUDGET_BYTES,
        cuda_codec_spec_type,
        sanitize_ident,
    )

    micro = (
        lower_codec_expr(micro_or_expr, direction=Direction.DECODE, skip_fwht=True)
        if isinstance(micro_or_expr, CodecExpr)
        else micro_or_expr
    )
    raw_b = lut_budget_bytes if lut_budget_bytes is not None else (
        budget_bytes if budget_bytes is not None else SM120_CTA_LUT_SMEM_BUDGET_BYTES
    )
    budget = max(0, int(raw_b))
    preload_roles = (StreamRole.LUT, StreamRole.RANS_LUT, StreamRole.COSET)
    lines: list[str] = []
    overrides: dict[str, str] = {}
    features: list[str] = []
    used = 0

    for spec in micro.inputs:
        if spec.is_scalar or spec.role not in preload_roles or spec.block_bytes <= 0:
            continue
        cty, eb = cuda_codec_spec_type(spec)
        aligned = ((int(spec.block_bytes) + 15) // 16) * 16
        if used + aligned > budget:
            features.append(f"lut_ldg_fallback:{spec.name}")
            continue
        n_elems, pname = max(1, int(spec.block_bytes) // eb), f"{arg_prefix}{spec.name}"
        svar = f"s_lut_{sanitize_ident(pname)}"
        src = f"{pname}[_li]" if cty == "__half" else f"__ldg({pname} + _li)"
        lines.append(f"{indent}{cty}* {svar} = reinterpret_cast<{cty}*>(({smem_base_expr}) + {used // 16});")
        lines.append(f"{indent}for (int _li = tid; _li < {n_elems}; _li += {int(threads)}) {svar}[_li] = {src};")
        overrides[spec.name] = svar
        used += aligned
        if spec.role == StreamRole.LUT and int(spec.block_bytes) in (4, 8):
            features.append(f"reg_prmt_lut{int(spec.block_bytes)}")

    has_bitplane2 = any(
        isinstance(op, DequantAtomOp)
        and op.atom_kind == MicroAtom.MIXED_RADIX_I8
        and op.swar_storage_packing == "bitplane2"
        for op in micro.ops
    )
    if has_bitplane2:
        features.append("zero_lut_bitplane2")

    has_tq1_0 = any(
        isinstance(op, DequantAtomOp)
        and op.atom_kind == MicroAtom.MIXED_RADIX_I8
        and op.swar_storage_packing == "tq1_0"
        for op in micro.ops
    )
    if has_tq1_0:
        features.append("zero_lut_tq1_0")

    has_trit5 = any(
        isinstance(op, DequantAtomOp)
        and op.atom_kind == MicroAtom.MIXED_RADIX_I8
        and op.swar_storage_packing == "trit5"
        for op in micro.ops
    )
    if has_trit5:
        if used + SM120_TRIT5_LUT_SMEM_BYTES <= budget:
            lines.append(
                f"{indent}uint32_t* {trit5_lut_sym} = reinterpret_cast<uint32_t*>(({smem_base_expr}) + {used // 16});"
            )
            lines.append(f"{indent}sm120_preload_trit5_lut_mul16_smem({trit5_lut_sym}, tid, {int(threads)});")
            overrides["__trit5_lut__"] = trit5_lut_sym
            used += SM120_TRIT5_LUT_SMEM_BYTES
            features.append(f"sram_trit5_lut243:{SM120_TRIT5_LUT_BYTES}B")
        else:
            features.append("trit5_swar_ffma_fallback")

    if used > 0:
        lines.append(f"{indent}__syncthreads();")
        features.append(f"sram_lut_preload:{used}B")
    return lines, overrides, used, features


__all__ = [
    "AirSsaBackend", "AppleNaxSramLayout", "BufferSpec", "CodecMicroEmitter", "CodecMicroOp", "CodecMicroProgram",
    "CodecPageLayout", "CodecTransducerSpec", "CombineStrataOp", "CudaAluChainProfile", "CudaAluCostDecision",
    "CudaAluMode", "CudaBackend", "DequantAtomOp", "DiagonalGaugeOp", "LoadBitsOp", "MmseGainOp", "OrthoTransformOp",
    "QuantEncodeOp", "RadixPackOp", "RadixUnpackOp", "ResidualSubOp", "SM120_COPACKED_LAYOUT_ID",
    "SM120_TRIT5_LUT_BYTES", "SM120_TRIT5_LUT_SMEM_BYTES", "ScaleApplyOp", "SliceStratumOp",
    "Sm120CopackedTileSpec", "Sm120Sub4DecodePlan", "SparseSelectOp", "StratumKind",
    "TRIT5_I8X5_MUL16_LUT_U32", "TRIT5_LUT_U32", "TransducerFootprint", "TransducerPermutation",
    "TransducerProduct", "TransducerStratum", "build_swar_tans_table", "codec_page_layout",
    "compute_apple_nax_sram_layout", "describe_sm120_copacked_tile", "describe_transducer_footprint",
    "emit_codec_air_ssa", "emit_codec_cuda", "emit_codec_page_pack_cuda", "emit_codec_page_unpack_cuda",
    "emit_dyadic_rescale_cuda", "emit_page_cuda", "emit_swar_bitplane2_to_mr2x2_cuda", "emit_swar_tans_to_mr2x2_cuda",
    "emit_swar_tq1_0_to_mr2x2_cuda", "emit_swar_trit5_to_mr2x2_cuda", "emit_waterfilling_dispatch_air_ssa", "emit_waterfilling_dispatch_cuda",
    "lift_domain_to_codec_expr", "lower_codec_expr", "lower_codec_to_transducer", "make_bitplane_ternary_codec",
    "make_tq1_0_codec", "pack_bitplane2_bytes", "pack_swar_tans_block", "pack_tq1_0_bytes", "pack_trit5_bytes", "pack_waterfilling_breakpoint_table",
    "plan_sm120_cta_lut_preload", "plan_sm120_sub4_decode_cost", "resolve_cuda_codomain", "select_cuda_alu_mode",
    "unpack_bitplane2_bytes", "unpack_swar_tans_block", "unpack_tq1_0_bytes", "unpack_trit5_bytes",
]
