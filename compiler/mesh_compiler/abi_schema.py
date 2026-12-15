# SPDX-License-Identifier: Apache-2.0
"""Canonical Cross-Language ABI Schema, Opcodes, CodecDescriptor, and POD Layouts."""

from __future__ import annotations

from .operation_types import (ALG_C0_COMM, ALG_C1_LIFTED, ALG_C2_INTERVAL, MonoidKind, PointwiseKind, TransportKind, PureMonoid, PURE_MONOIDS)

from .codec_types import MicroAtom, GlobalScaleMode, Packing, ScaleEncoding

import argparse
import ast
import ctypes
from functools import lru_cache
import re
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import IntEnum, IntFlag
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .codec_algebra import CodecExpr



def _parse_c_uint_defines(path: Path) -> dict[str, int]:
    text = re.sub(r"//[^\n]*", "", re.sub(r"/\*.*?\*/", "", path.read_text(encoding="utf-8"), flags=re.DOTALL))
    return {m.group(1): int(m.group(2), 0) for m in re.finditer(r"^\s*#\s*define\s+([A-Z][A-Z0-9_]*)\s+(0x[0-9a-fA-F]+|\d+)[uUlL]*\b", text, re.MULTILINE)}


_MESH_CODEC_H_PATH = Path(__file__).resolve().parents[2] / "rdma" / "mesh-codec.h"


@lru_cache(maxsize=1)
def ane_convolution_layout() -> tuple[int, float, float]:
    defs = _parse_c_uint_defines(_MESH_CODEC_H_PATH.with_name("mesh-as4-ane.h"))
    return (defs["MESH_ANE_CONV_TILE_K"], 1 / defs["MESH_ANE_SCALE_FLOOR_DENOM"],
            1 / defs["MESH_ANE_SCALE_TARGET_DENOM"])


_MESH_CODEC_DEFS = _parse_c_uint_defines(_MESH_CODEC_H_PATH) if _MESH_CODEC_H_PATH.is_file() else {}
MESH_PAGE_BYTES: int = 4096
MESH_HAD_I8_BLK_ELEMS: int = _MESH_CODEC_DEFS.get("MESH_HAD_I8_BLK_ELEMS", 64)
MESH_HAD_I8_BLK_BYTES: int = _MESH_CODEC_DEFS.get("MESH_HAD_I8_BLK_BYTES", 68)
MESH_HAD_I8_BLKS_PAGE: int = _MESH_CODEC_DEFS.get("MESH_HAD_I8_BLKS_PAGE", 60)
MESH_HAD_I6_BLK_ELEMS: int = _MESH_CODEC_DEFS.get("MESH_HAD_I6_BLK_ELEMS", 64)
MESH_HAD_I6_BLK_BYTES: int = _MESH_CODEC_DEFS.get("MESH_HAD_I6_BLK_BYTES", 52)
MESH_HAD_I6_BLKS_PAGE: int = _MESH_CODEC_DEFS.get("MESH_HAD_I6_BLKS_PAGE", 78)

WIRE_CODEC_PAGE_SPEC: dict[str, tuple[int, int, int, float]] = {
    "bf16": (32, 128, 0, 16.0), "fp32": (16, 256, 0, 32.0),
    "had8": (MESH_HAD_I8_BLKS_PAGE, MESH_HAD_I8_BLK_ELEMS, MESH_HAD_I8_BLKS_PAGE * MESH_HAD_I8_BLK_ELEMS, round((MESH_PAGE_BYTES * 8.0) / float(MESH_HAD_I8_BLKS_PAGE * MESH_HAD_I8_BLK_ELEMS), 4)),
    "had6_pk": (MESH_HAD_I6_BLKS_PAGE, (MESH_HAD_I6_BLK_ELEMS * 6) // 8, MESH_HAD_I6_BLKS_PAGE * ((MESH_HAD_I6_BLK_ELEMS * 6) // 8), round((MESH_PAGE_BYTES * 8.0) / float(MESH_HAD_I6_BLKS_PAGE * MESH_HAD_I6_BLK_ELEMS), 4)),
}

_UNCOMPRESSED_WIRE_NAMES = frozenset({"", "bf16", "bfloat16", "fp32", "f32", "float32", "raw", "auto", "none", "identity"})


@lru_cache(maxsize=256)
def is_compressed_wire_codec(wire_codec: str | CodecExpr) -> bool:
    from .codec_algebra import codec_expr_structure, effective_bpe, parse_codec_expr
    if not isinstance(wire_codec, str):
        return effective_bpe(wire_codec) < 16 and not codec_expr_structure(wire_codec).requires_aot
    wc = str(wire_codec or "").strip().lower()
    if wc in _UNCOMPRESSED_WIRE_NAMES:
        return False
    if wc in WIRE_CODEC_PAGE_SPEC:
        return True
    expr = parse_codec_expr(wc)
    return float(effective_bpe(expr)) < 16.0 and not codec_expr_structure(expr).requires_aot


@lru_cache(maxsize=256)
def resolve_wire_page_spec(wire_codec: str | CodecExpr, page_bytes: int = MESH_PAGE_BYTES) -> tuple[int, int, int, float]:
    from .codec_algebra import ATOM_WIRE_BF16, ATOM_FP32, ATOM_INT8, ATOM_INT6, OrthoWrap, RAD_FWHT64_BASIS
    wc = wire_codec.strip().lower() if isinstance(wire_codec, str) else wire_codec
    if page_bytes == MESH_PAGE_BYTES:
        if wc in ("had8", OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT8)):
            return WIRE_CODEC_PAGE_SPEC["had8"]
        if wc in ("had6_pk", OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT6)):
            return WIRE_CODEC_PAGE_SPEC["had6_pk"]
    if wc in (ATOM_WIRE_BF16, "bf16", "bfloat16"):
        return (max(1, page_bytes // 128), 128, 0, 16.0)
    if wc in (ATOM_FP32, "fp32", "f32", "float32"):
        return (max(1, page_bytes // 256), 256, 0, 32.0)
    from .codec_algebra import parse_codec_expr
    from .codec_micro_ir import codec_page_layout
    lay = codec_page_layout(parse_codec_expr(wc) if isinstance(wc, str) else wc, page_bytes=page_bytes)
    return (lay.blocks_per_page, lay.block_bytes, lay.scale_offset, lay.effective_bpe)

# 1. Canonical MeshIR Buffer / Dtype / Wire / Elementwise / Op ABI Constants
MG_BUF_WEIGHT = 0; MG_BUF_ARENA = 1; MG_BUF_STATE = 2; MG_BUF_VIEW = 3; MG_BUF_TRANSIENT = 4; MG_BUF_PAGETABLE = 5
MG_DTYPE_BF16 = 0; MG_DTYPE_F16 = 1; MG_DTYPE_F32 = 2; MG_DTYPE_I32 = 3; MG_DTYPE_U32 = 4
MG_WIRE_BF16 = 0; MG_WIRE_F32 = 1; MG_WIRE_GATHER = 2; MG_WIRE_HAD8 = 3; MG_WIRE_HAD8_GATHER = 4; MG_WIRE_AUTO = 5; MG_WIRE_HAD6_PK = 6
MG_WIRE_F32_SCALE = 1 << 0; MG_WIRE_WRITE_F16 = 1 << 1; MG_WIRE_USE_PAGE_TABLE = 1 << 2; MG_WIRE_TRAILER_SCALE = 1 << 3
MG_DRAFT_MASK_PARALLEL = 0; MG_DRAFT_MASK_CAUSAL = 1; MG_DRAFT_MASK_BLOCK_RECURRENT = 2
MG_EW_ADD = 0; MG_EW_MUL = 1; MG_EW_SCALE = 2; MG_EW_ADD_SCALE = 3; MG_EW_GELU = 4; MG_EW_SILU = 5; MG_EW_RELU = 6; MG_EW_COPY = 7
MG_EW_MUL_SLICE = 8; MG_EW_RES_SCALE = 9; MG_EW_TANH = 10; MG_EW_SOFTCAP = 11; MG_EW_SIGMOID = 12; MG_EW_SUB = 13; MG_EW_ADD_CONST = 14; MG_EW_RSUB_CONST = 15

MG_OP_EMBEDDING = 1; MG_OP_LINEAR = 2; MG_OP_LINEAR_PUBLISH = 3; MG_OP_CROSSING_SUM_NORM = 4; MG_OP_RMS_NORM = 5
MG_OP_HEAD_NORM_ROPE = 6; MG_OP_KV_SDPA_DECODE = 7; MG_OP_GATE_UP_ACT = 8; MG_OP_PLE_GATE = 9; MG_OP_ELEMENTWISE = 10
MG_OP_VOCAB_ARGMAX = 11; MG_OP_ALLREDUCE = 12; MG_OP_CONCAT = 13; MG_OP_SPEC_VERIFY_COMMIT = 14; MG_OP_WRITE_TOK_SLOT = 15
MG_OP_MP_NORM = 18; MG_OP_LINEAR_DX = 29; MG_OP_LINEAR_DW = 30; MG_OP_ZERO_F32 = 42; MG_OP_WCODEC_LINEAR = 67
MG_OP_WCODEC_LINEAR_PUBLISH = 68; MG_OP_BLOCK_SPLIT_PACK = 69; MG_OP_MOE_GROUPED_WCODEC = 70; MG_OP_ACT_WIRE_CODEC = 71
MG_OP_WIRE_TO_WCODEC_ACT = 72; MG_OP_KV_COMPRESSED_STORE = 73; MG_OP_PAGED_MIXED_ATTENTION = 74; MG_OP_SCONV_UPDATE = 75
MG_OP_ATTN_RES_MIX = 76; MG_OP_ROUTER_SUBSPACE_ALLREDUCE = 77; MG_OP_STOCHASTIC_SAMPLE_VERIFY = 78; MG_OP_INKLING2_QKVR_PREP = 82
MG_OP_LOOP_GATE_NORM = 83; MG_OP_MP_NORM_PAIR_CAT = 84; MG_OP_MOE_GROUPED_WCODEC_PUBLISH = 85; MG_OP_CROSSING_SUM_SCONV = 86
MG_OP_PARALLEL_FORK = 87; MG_OP_PARALLEL_JOIN = 88; MG_OP_DUAL_CROSSING_NORM = 89; MG_OP_ATTN_SPLIT_MERGE = 90
MG_OP_MOE_ROUTE_BUCKET = 91; MG_OP_QUANT_MATERIALIZE = 92; MG_OP_CTRL_PAIR_DOWN = 93; MG_OP_CTRL_UP_GATE_NORM = 94
MG_OP_EP_RDMA_DISPATCH = 95; MG_OP_EP_RDMA_COMBINE = 96; MG_OP_MARKOV_CHAIN = 97; MG_OP_HIER_SOFTMAX_REDUCE = 98
MG_OP_SCONV_COMMIT = 99; MG_OP_TRANSPOSE = 100; MG_OP_GATHER_ROWS = 101; MG_OP_WEIGHT_RING_FETCH = 102
MG_OP_RECURRENT_CARRY_STEP = 103; MG_OP_RMS_NORM_BWD = 104; MG_OP_ATTN_RES_MIX_BWD = 105; MG_OP_LOOP_GATE_NORM_BWD = 106
MG_OP_SCONV_BWD = 107; MG_OP_INKLING2_QKVR_PREP_BWD = 108; MG_OP_INKLING2_DENSE_ATTN_FWD = 109; MG_OP_INKLING2_DENSE_ATTN_BWD_Q = 110
MG_OP_INKLING2_DENSE_ATTN_BWD_KV = 111; MG_OP_MOE_GROUPED_WCODEC_BWD = 112; MG_OP_LM_HEAD_CE_BWD = 113; MG_OP_VOCAB_GRAD_TOP1 = 114
MG_OP_DRAFT_GATHER_GQA_FWD = 115; MG_OP_DRAFT_GATHER_GQA_BWD = 116; MG_OP_LM_HEAD_TOPK_CE_BWD = 117; MG_OP_DRAFT_GATHER_GQA_BWD_CTX = 118
MG_OP_OPT_ADAMW = 119; MG_OP_INKLING2_SPLIT_ATTN_FWD = 120; MG_OP_INKLING2_SPLIT_ATTN_BWD_Q = 121; MG_OP_INKLING2_SPLIT_ATTN_BWD_KV = 122
MG_OP_VOCAB_BOLTZMANN_SAMPLE = 123; MG_OP_LOGITS_STATS_SAMPLE = 124; MG_OP_OPT_MUON_NS = 125; MG_OP_PAGED_TOPP_AGCACHE = 126
MG_OP_GRAPH_SINKHORN_COMPARE = 127; MG_OP_AIR_KERNEL = 128; MG_OP_UNIFORM_PORT_STATS = 129

# 2. Canonical Quantization Constants, Single AtomSpec Registry & Factorized 32-bit CodecDescriptor
CODEC_DESC_MAGIC: int = 1 << 31
RAD_SIGN_MASK64: int = 0x965A3C69A5C3695A


def _gf8_mul(a: int, x: int) -> int:
    """Multiply in GF(2^3) = F_2[t]/(t^3 + t + 1)."""
    p = 0
    for _ in range(3):
        if x & 1:
            p ^= a
        hi = a & 4
        a = (a << 1) & 7
        if hi:
            a ^= 3
        x >>= 1
    return p


def walsh_row_mask64(row_idx: int) -> int:
    """Canonical 6-variable Maiorana-McFarland bent antithetic mask on F_2^6 (r=0 -> 0).

    For ``r in 1..63`` with ``c = r & 7``, ``b = r >> 3``, ``m = c if c else b``:
    ``q_r(x, y) = <m *_{GF(8)} x, y> ^ <b, x> ^ <c, y>`` over ``i = (y << 3) | x``.
    Every ``r in 1..63`` is provably bent (all 64 Walsh coefficients have exact
    magnitude 8, zero zeros), all 64 masks are distinct, and every pairwise XOR
    within ``0..7`` is also provably bent (exact flat magnitude 8 everywhere).
    """
    wr = int(row_idx) & 63
    if wr == 0:
        return 0
    c, b = wr & 7, (wr >> 3) & 7
    m_gf = c if c else b
    out = 0
    for j in range(64):
        x, y = j & 7, (j >> 3) & 7
        bit = (
            (_gf8_mul(m_gf, x) & y).bit_count()
            ^ (b & x).bit_count()
            ^ (c & y).bit_count()
        ) & 1
        if bit:
            out |= 1 << j
    return out


_WALSH_ROW_MASKS64: tuple[int, ...] = tuple(walsh_row_mask64(r) for r in range(64))
_WALSH_ROW_BY_MASK64: dict[int, int] = {m: r for r, m in enumerate(_WALSH_ROW_MASKS64)}


def recover_walsh_row64(xor_mask: int) -> int | None:
    return _WALSH_ROW_BY_MASK64.get(int(xor_mask) & ((1 << 64) - 1))

SYM_UNIFORM_16_MAG: tuple[float, ...] = tuple(round((2 * i + 1) / 15.0, 4) for i in range(8))
SYM_UNIFORM_16_MID: tuple[float, ...] = tuple(round(0.5 * (a + b), 4) for a, b in zip(SYM_UNIFORM_16_MAG[:-1], SYM_UNIFORM_16_MAG[1:]))
SYM_UNIFORM_16: tuple[float, ...] = tuple(-x for x in reversed(SYM_UNIFORM_16_MAG)) + SYM_UNIFORM_16_MAG
SYM_UNIFORM_4_MAG: tuple[float, ...] = (0.3333, 1.0)
SYM_UNIFORM_4_MID: float = 0.6667
SYM_UNIFORM_4: tuple[float, ...] = (-1.0, -0.3333, 0.3333, 1.0)
FP4_E2M1_MAG: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
FP4_E2M1_MID: tuple[float, ...] = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
FP4_E2M1_LUT: tuple[float, ...] = FP4_E2M1_MAG + tuple(-x for x in FP4_E2M1_MAG)
FP4_E2M1_PACKED_2X_U32: int = 0xC8643210
STREAM_F32_LEVELS = {1: (-1.0, 1.0), 2: SYM_UNIFORM_4, 4: SYM_UNIFORM_16,
                     **{b: tuple(2 * i / ((1 << b) - 1) - 1 for i in range(1 << b)) for b in (3, 6)}}
STREAM_I8_LEVELS = {b: tuple(round(x * 127) for x in levels) for b, levels in STREAM_F32_LEVELS.items()}
STREAM_LUT2_I8_DEFAULT = STREAM_I8_LEVELS[2]
DYADIC_LUT2_I8: tuple[int, int, int, int] = (-64, 0, 32, 64)


class AtomId(IntEnum):
    BF16 = 0; INT4_SYM = 1; INT6_SYM = 2; INT8_SYM = 3; LUT4_16 = 4; FP4_E2M1 = 5; FP8_E4M3 = 6
    INT4_ASYM_ZP = 7; RVQ_27B = 8; QJL_1B = 9; FP16 = 10; FP32 = 11; ZERO = 12; STREAM_LUT_I8 = 13; INT2_SYM = 14


class ScaleFmt(IntEnum):
    NONE = 0; BLK64_FP16 = 1; BLK16_FP8_E4M3 = 2; BLK32_E8M0 = 3; BLK64_FP16_ZP = 4; PER_ROW_FP32 = 5
    BLK128_FP16 = 6; BLK64_FP32 = 7; BLK128_FP32 = 8; BLK512_FP16 = 9; BLK512_FP32 = 10


class BasisKind(IntEnum):
    IDENTITY = 0; FWHT64 = 1; RHT64 = 2


class SparseDtype(IntEnum):
    BF16 = 0; FP16 = 1; FP32 = 2; INT8 = 3


class LutKind(IntEnum):
    NONE = 0; LUT16_F32 = 1; NVFP4_GSCALE = 2; LUT_I8_SRAM = 3


# Canonical SparseDtype physical layout: (micro_dtype, elem_bytes, tag)
SPARSE_DTYPE_SPECS: dict[SparseDtype, tuple[str, int, str]] = {
    SparseDtype.BF16: ("bf16", 2, ""),
    SparseDtype.FP16: ("f16", 2, "f16"),
    SparseDtype.FP32: ("f32", 4, "f32"),
    SparseDtype.INT8: ("i8", 1, "i8"),
}


@dataclass(frozen=True)
class AtomSpec:
    """Single source of truth for every physical, ABI, micro-IR, wire, and analytical property of an atom."""

    atom_id: AtomId
    kind_name: str
    micro_tag: MicroAtom
    bitwidth: int
    packing: Packing
    storage_dtype: str
    block64_data_bytes: int
    signed: bool = False
    bias: int = 0
    default_scale_fmt: ScaleFmt = ScaleFmt.NONE
    scale_micro_tag: ScaleEncoding = ScaleEncoding.NONE
    scale_dtype: str = ""
    scale_block_elems: int = 64
    scale_block64_bytes: int = 0
    global_scale_mode: GlobalScaleMode = GlobalScaleMode.NONE
    needs_lut: bool = False
    default_lut_kind: LutKind = LutKind.NONE
    wire_name_raw: str = ""
    wire_name_had: str = ""
    nominal_bpe: float = 16.0
    is_orthogonal_friendly: bool = True
    scale_group: int = 0  # 0=unscaled, -1=per-row f32, 16/32/64=block-scaled
    mantissa_bits: int = 0
    quant_max_level: float = 0.0

    def micro_tuple(self) -> tuple[Any, ...]:
        return (
            self.micro_tag, self.bitwidth, self.packing, self.storage_dtype, self.block64_data_bytes,
            self.signed, self.bias, self.scale_micro_tag, self.scale_dtype, self.scale_block_elems,
            self.scale_block64_bytes, self.global_scale_mode, self.needs_lut,
        )


ATOM_SPECS: dict[AtomId, AtomSpec] = {
    AtomId.BF16: AtomSpec(AtomId.BF16, "bf16", MicroAtom.BF16, 16, Packing.U16, "u16", 128, False, 0, ScaleFmt.NONE, ScaleEncoding.NONE, "", 64, 0, GlobalScaleMode.NONE, False, LutKind.NONE, "bf16", "bf16", 16.00, False, 0, 7, 0.0),
    AtomId.FP16: AtomSpec(AtomId.FP16, "fp16", MicroAtom.FP16, 16, Packing.U16, "u16", 128, False, 0, ScaleFmt.NONE, ScaleEncoding.NONE, "", 64, 0, GlobalScaleMode.NONE, False, LutKind.NONE, "fp16", "fp16", 16.00, False, 0, 10, 0.0),
    AtomId.FP32: AtomSpec(AtomId.FP32, "fp32", MicroAtom.FP32, 32, Packing.U32, "u32", 256, False, 0, ScaleFmt.NONE, ScaleEncoding.NONE, "", 64, 0, GlobalScaleMode.NONE, False, LutKind.NONE, "fp32", "fp32", 32.00, False, 0, 23, 0.0),
    AtomId.INT2_SYM: AtomSpec(AtomId.INT2_SYM, "int2", MicroAtom.INT2, 2, Packing.PACKED_B2, "u8", 16, True, 0, ScaleFmt.BLK64_FP16, ScaleEncoding.FP16, "f16", 64, 2, GlobalScaleMode.NONE, False, LutKind.NONE, "int2", "int2", 2.25, False, 64, 0, 1.0),
    AtomId.INT4_SYM: AtomSpec(AtomId.INT4_SYM, "int4", MicroAtom.INT4, 4, Packing.NIBBLE, "u8", 32, True, 0, ScaleFmt.BLK64_FP16, ScaleEncoding.FP16, "f16", 64, 2, GlobalScaleMode.NONE, False, LutKind.NONE, "int4", "had4", 4.25, True, 64, 0, 7.0),
    AtomId.INT4_ASYM_ZP: AtomSpec(AtomId.INT4_ASYM_ZP, "int4_asym", MicroAtom.INT4_ASYM, 4, Packing.NIBBLE, "u8", 32, False, 0, ScaleFmt.BLK64_FP16_ZP, ScaleEncoding.FP16_ZP, "f16", 64, 4, GlobalScaleMode.NONE, False, LutKind.NONE, "asym4", "had_asym4", 4.50, True, 64, 0, 7.5),
    AtomId.INT6_SYM: AtomSpec(AtomId.INT6_SYM, "int6", MicroAtom.INT6, 6, Packing.PACKED6_3W8L, "u32", 48, False, -31, ScaleFmt.BLK64_FP16, ScaleEncoding.FP16, "f16", 64, 2, GlobalScaleMode.NONE, False, LutKind.NONE, "int6", "had6_pk", 6.25, True, 64, 0, 31.0),
    AtomId.INT8_SYM: AtomSpec(AtomId.INT8_SYM, "int8", MicroAtom.INT8, 8, Packing.BYTE, "u8", 64, True, 0, ScaleFmt.BLK64_FP16, ScaleEncoding.FP16, "f16", 64, 2, GlobalScaleMode.NONE, False, LutKind.NONE, "int8", "had8", 8.25, True, 64, 0, 127.0),
    AtomId.LUT4_16: AtomSpec(AtomId.LUT4_16, "lut4_16", MicroAtom.LUT16, 4, Packing.NIBBLE, "u8", 32, False, 0, ScaleFmt.BLK64_FP16, ScaleEncoding.FP16, "f16", 64, 2, GlobalScaleMode.NONE, True, LutKind.LUT16_F32, "lut4", "had_lut4", 4.25, True, 64, 0, 7.5),
    AtomId.FP4_E2M1: AtomSpec(AtomId.FP4_E2M1, "fp4_e2m1", MicroAtom.NVFP4, 4, Packing.NIBBLE, "u8", 32, False, 0, ScaleFmt.BLK16_FP8_E4M3, ScaleEncoding.E4M3, "u8", 16, 4, GlobalScaleMode.GLOBAL_F32, False, LutKind.NVFP4_GSCALE, "nvfp4_pk", "nvfp4_pk", 4.50, False, 16, 1, 0.0),
    AtomId.FP8_E4M3: AtomSpec(AtomId.FP8_E4M3, "fp8_e4m3", MicroAtom.MXFP8, 8, Packing.BYTE, "u8", 64, False, 0, ScaleFmt.BLK32_E8M0, ScaleEncoding.E8M0, "u8", 32, 2, GlobalScaleMode.NONE, False, LutKind.NONE, "fp8", "fp8", 8.25, False, 32, 3, 0.0),
    AtomId.RVQ_27B: AtomSpec(AtomId.RVQ_27B, "rvq_27b", MicroAtom.LUT16, 4, Packing.NIBBLE, "u8", 27, False, 0, ScaleFmt.BLK64_FP16, ScaleEncoding.FP16, "f16", 64, 2, GlobalScaleMode.NONE, True, LutKind.NONE, "rvq_27b", "rvq_27b", 3.75, False, 64, 0, 7.5),
    AtomId.QJL_1B: AtomSpec(AtomId.QJL_1B, "qjl_1b", MicroAtom.QJL1, 1, Packing.PACKED_B1, "u8", 8, False, 0, ScaleFmt.BLK64_FP16, ScaleEncoding.FP16, "f16", 64, 2, GlobalScaleMode.NONE, False, LutKind.NONE, "qjl1", "had_qjl1", 1.25, True, 64, 0, 1.0),
    AtomId.ZERO: AtomSpec(AtomId.ZERO, "zero", MicroAtom.ZERO, 0, Packing.ZERO, "u8", 0, False, 0, ScaleFmt.NONE, ScaleEncoding.NONE, "", 64, 0, GlobalScaleMode.NONE, False, LutKind.NONE, "zero", "zero", 0.0, True, 0, 0, 0.0),
    AtomId.STREAM_LUT_I8: AtomSpec(AtomId.STREAM_LUT_I8, "stream_lut_i8", MicroAtom.LUT_I8, 2, Packing.PACKED_B2, "u8", 16, False, 0, ScaleFmt.PER_ROW_FP32, ScaleEncoding.NONE, "", 64, 0, GlobalScaleMode.ROW_F32, True, LutKind.LUT_I8_SRAM, "slut2b", "had_slut2b", 2.0, True, -1, 0, 1.5),
}
ATOM_SPEC_BY_NAME: dict[str, AtomSpec] = {sp.kind_name: sp for sp in ATOM_SPECS.values()}
_ATOM_BLOCK64_DATA_BYTES: dict[AtomId, int] = {aid: sp.block64_data_bytes for aid, sp in ATOM_SPECS.items()}
_SCALE_BLOCK64_BYTES: dict[ScaleFmt, int] = {
    ScaleFmt.NONE: 0, ScaleFmt.BLK64_FP16: 2, ScaleFmt.BLK16_FP8_E4M3: 4, ScaleFmt.BLK32_E8M0: 2, ScaleFmt.BLK64_FP16_ZP: 4, ScaleFmt.PER_ROW_FP32: 0,
}
_LUT_HEADER_BYTES: dict[LutKind, int] = {LutKind.NONE: 0, LutKind.LUT16_F32: 64, LutKind.NVFP4_GSCALE: 16, LutKind.LUT_I8_SRAM: 64}


@dataclass(frozen=True)
class CodecDescriptor:
    """Factorized 32-bit ABI descriptor: ``Atom x ScaleFmt x Basis(walsh) x SparseK(dt) x Lut``."""

    atom: AtomId
    scale_fmt: ScaleFmt = ScaleFmt.BLK64_FP16
    basis: BasisKind = BasisKind.IDENTITY
    walsh_row: int = 0
    sparse_k: int = 0
    sparse_dt: SparseDtype = SparseDtype.BF16
    lut_kind: LutKind = LutKind.NONE

    def pack_u32(self) -> int:
        return CODEC_DESC_LAYOUT.pack(
            atom=int(self.atom), scale_fmt=int(self.scale_fmt), basis=int(self.basis),
            walsh_row=int(self.walsh_row) & 0x3F, sparse_k=int(self.sparse_k),
            sparse_dt=int(self.sparse_dt), lut_kind=int(self.lut_kind), magic=1,
        )

    @classmethod
    def from_u32(cls, val: CodecDescriptor | int, *, depth_idx: int = 0) -> CodecDescriptor:
        if isinstance(val, CodecDescriptor):
            return val
        w = int(val)
        if not (w & CODEC_DESC_MAGIC):
            raise ValueError(f"Expected packed CodecDescriptor u32 with CODEC_DESC_MAGIC set, got {w:#x}")
        u = CODEC_DESC_LAYOUT.unpack(w)
        return cls(AtomId(u["atom"]), ScaleFmt(u["scale_fmt"]), BasisKind(u["basis"]), u["walsh_row"], u["sparse_k"], SparseDtype(u["sparse_dt"]), LutKind(u["lut_kind"]))

    @classmethod
    def unpack_u32(cls, word: int) -> CodecDescriptor:
        return cls.from_u32(word)

    def to_codec_expr(self) -> Any:
        from .codec_algebra import descriptor_to_codec_expr
        return descriptor_to_codec_expr(self)

    @property
    def is_rotated(self) -> bool: return self.basis != BasisKind.IDENTITY
    @property
    def sparse_val_bytes(self) -> int: return SPARSE_DTYPE_SPECS[self.sparse_dt][1]
    def block64_data_bytes(self) -> int: return ATOM_SPECS[self.atom].block64_data_bytes
    def block64_scale_bytes(self) -> int: return _SCALE_BLOCK64_BYTES[self.scale_fmt]
    def meta_header_bytes(self) -> int: return _LUT_HEADER_BYTES[self.lut_kind]
    def block64_sparse_bytes(self) -> int: return int(self.sparse_k) * (1 + self.sparse_val_bytes) if self.sparse_k > 0 else 0
    def meta_total_bytes(self, n_out: int, k_in: int) -> int:
        total = self.meta_header_bytes() + max(1, (int(n_out) * int(k_in)) // 64) * self.block64_sparse_bytes()
        return max(64, total) if total > 0 else 64
    def bpe(self) -> float: return (self.block64_data_bytes() + self.block64_scale_bytes() + self.block64_sparse_bytes()) / 8.0
    def label(self) -> str:
        parts: list[str] = []
        if self.sparse_k > 0: parts.append(f"sel{self.sparse_k}({self.sparse_dt.name.lower()})")
        if self.basis != BasisKind.IDENTITY: parts.append(f"{self.basis.name.lower()}{f'w{self.walsh_row}' if self.walsh_row else ''}")
        if self.scale_fmt == ScaleFmt.PER_ROW_FP32: parts.append("rowf32")
        parts.append(self.atom.name.lower())
        return "+".join(parts)


# 3. Canonical Cross-Silicon Tile-Transport & SM120 Graph Enums
class TileWireCodec(IntEnum):
    RAW_U8 = 0; BF16 = 1; HAD8 = 2; HAD6_PK = 3; CODEC_EXPR = 4


class TileIndexMode(IntEnum):
    CONTIG = 0; GATHER = 1; SCATTER = 2


EW_SUB_TO_OP: dict[int, PointwiseKind] = {
    MG_EW_ADD: PointwiseKind.ADD, MG_EW_MUL: PointwiseKind.MUL, MG_EW_SCALE: PointwiseKind.SCALE, MG_EW_ADD_SCALE: PointwiseKind.ADD_SCALE,
    MG_EW_GELU: PointwiseKind.GELU, MG_EW_SILU: PointwiseKind.SILU, MG_EW_RELU: PointwiseKind.RELU, MG_EW_COPY: PointwiseKind.COPY,
    MG_EW_MUL_SLICE: PointwiseKind.MUL, MG_EW_RES_SCALE: PointwiseKind.RES_SCALE, MG_EW_TANH: PointwiseKind.TANH, MG_EW_SOFTCAP: PointwiseKind.SOFTCAP,
    MG_EW_SIGMOID: PointwiseKind.SIGMOID, MG_EW_SUB: PointwiseKind.SUB, MG_EW_ADD_CONST: PointwiseKind.ADD_CONST, MG_EW_RSUB_CONST: PointwiseKind.RSUB_CONST,
    16: PointwiseKind.CAST, 17: PointwiseKind.CAST,
}

def red_op(alg: int, op_id: int) -> int:
    return ((alg & 0x3) << 6) | (op_id & 0x3F)


def red_alg(op: int) -> int:
    return (op >> 6) & 0x3


def tag_weight(w: int) -> int:
    return int(w) & 0xFFFF


def tag_interval(lo: int, hi: int) -> int:
    return (int(lo) & 0xFF) | ((int(hi) & 0xFF) << 8)


RED_NONE = 0
RED_SUM_F32 = red_op(ALG_C0_COMM, 1)
RED_MAX_F32 = red_op(ALG_C0_COMM, 2)
RED_MIN_F32 = red_op(ALG_C0_COMM, 3)
RED_SUM_I32 = red_op(ALG_C0_COMM, 4)
RED_SUM_I64 = red_op(ALG_C0_COMM, 5)
RED_SUM_F16 = red_op(ALG_C0_COMM, 6)
RED_MAX_F16 = red_op(ALG_C0_COMM, 7)
RED_MIN_F16 = red_op(ALG_C0_COMM, 8)
RED_SUM_BF16 = red_op(ALG_C0_COMM, 9)
RED_MAX_BF16 = red_op(ALG_C0_COMM, 10)
RED_MIN_BF16 = red_op(ALG_C0_COMM, 11)
RED_SUM_HAD_I8 = red_op(ALG_C0_COMM, 12)
RED_SUM_HAD_I6 = red_op(ALG_C0_COMM, 13)
RED_ONLINE_SOFTMAX_F32 = red_op(ALG_C1_LIFTED, 1)
RED_WELFORD_F32 = red_op(ALG_C1_LIFTED, 2)
RED_ONLINE_LSE_F32 = red_op(ALG_C1_LIFTED, 3)
RED_GUMBEL_MAX_F32 = red_op(ALG_C1_LIFTED, 4)
RED_AFFINE_SCAN_F32 = red_op(ALG_C2_INTERVAL, 1)
RED_MATRIX_SCAN_F32 = red_op(ALG_C2_INTERVAL, 2)

LINEAR_SUM_OPS = frozenset({
    RED_SUM_F32, RED_SUM_F16, RED_SUM_BF16, RED_SUM_I32, RED_SUM_I64, RED_SUM_HAD_I8, RED_SUM_HAD_I6,
})


def is_linear_coalescable_sum(op: int) -> bool:
    return red_alg(op) == ALG_C0_COMM and op in LINEAR_SUM_OPS


_OP_TO_MONOID_KIND: dict[int, MonoidKind] = {
    RED_NONE: MonoidKind.NONE,
    RED_SUM_F32: MonoidKind.SUM, RED_SUM_F16: MonoidKind.SUM, RED_SUM_BF16: MonoidKind.SUM,
    RED_SUM_I32: MonoidKind.SUM, RED_SUM_I64: MonoidKind.SUM,
    RED_SUM_HAD_I8: MonoidKind.SUM, RED_SUM_HAD_I6: MonoidKind.SUM,
    RED_MAX_F32: MonoidKind.MAX, RED_MAX_F16: MonoidKind.MAX, RED_MAX_BF16: MonoidKind.MAX,
    RED_MIN_F32: MonoidKind.MIN, RED_MIN_F16: MonoidKind.MIN, RED_MIN_BF16: MonoidKind.MIN,
    RED_ONLINE_SOFTMAX_F32: MonoidKind.ONLINE_SOFTMAX, RED_WELFORD_F32: MonoidKind.WELFORD,
    RED_ONLINE_LSE_F32: MonoidKind.ONLINE_LSE, RED_GUMBEL_MAX_F32: MonoidKind.GUMBEL_MAX,
    RED_AFFINE_SCAN_F32: MonoidKind.AFFINE_SCAN, RED_MATRIX_SCAN_F32: MonoidKind.MATRIX_SCAN,
}

_FIXED_MONOID_WIRE_OP: dict[MonoidKind, int] = {
    MonoidKind.ONLINE_SOFTMAX: RED_ONLINE_SOFTMAX_F32,
    MonoidKind.WELFORD: RED_WELFORD_F32,
    MonoidKind.ONLINE_LSE: RED_ONLINE_LSE_F32,
    MonoidKind.GUMBEL_MAX: RED_GUMBEL_MAX_F32,
    MonoidKind.AFFINE_SCAN: RED_AFFINE_SCAN_F32,
    MonoidKind.MATRIX_SCAN: RED_MATRIX_SCAN_F32,
}


def monoid_of_op(op: int) -> PureMonoid:
    return PURE_MONOIDS.get(_OP_TO_MONOID_KIND.get(int(op), MonoidKind.SUM), PURE_MONOIDS[MonoidKind.SUM])


def resolve_wire_op(monoid: PureMonoid | MonoidKind, codec_expr: object) -> int:
    from .codec_algebra import lower_expr_to_descriptor

    kind = monoid.kind if isinstance(monoid, PureMonoid) else monoid
    if kind in _FIXED_MONOID_WIRE_OP:
        return _FIXED_MONOID_WIRE_OP[kind]
    desc = lower_expr_to_descriptor(codec_expr)  # type: ignore[arg-type]
    atom = desc.atom if desc is not None else AtomId.STREAM_LUT_I8
    if kind == MonoidKind.SUM:
        return {
            AtomId.INT6_SYM: RED_SUM_HAD_I6,
            AtomId.INT8_SYM: RED_SUM_HAD_I8,
            AtomId.INT4_SYM: RED_SUM_HAD_I8,
            AtomId.STREAM_LUT_I8: RED_SUM_HAD_I8,
            AtomId.ZERO: RED_SUM_HAD_I8,
            AtomId.BF16: RED_SUM_BF16,
        }.get(atom, RED_SUM_F32)
    if kind == MonoidKind.MAX:
        return RED_MAX_BF16 if atom == AtomId.BF16 else RED_MAX_F32
    if kind == MonoidKind.MIN:
        return RED_MIN_BF16 if atom == AtomId.BF16 else RED_MIN_F32
    return RED_NONE


@dataclass(frozen=True)
class AlgebraicOp:
    name: str
    op: int
    alg_class: int
    identity: tuple[float | int, ...]
    wire_amp_ideal: float

    @property
    def pure_monoid(self) -> PureMonoid:
        return monoid_of_op(self.op)


_INT_IDENT_OPS = frozenset({RED_SUM_I32, RED_SUM_I64, RED_SUM_HAD_I8, RED_SUM_HAD_I6})

REGISTRY: dict[int, AlgebraicOp] = {
    op: AlgebraicOp(
        name,
        op,
        PURE_MONOIDS[_OP_TO_MONOID_KIND[op]].alg_class,
        (0,) if op in _INT_IDENT_OPS else PURE_MONOIDS[_OP_TO_MONOID_KIND[op]].identity,
        amp,
    )
    for name, op, amp in (
        ("sum_f32", RED_SUM_F32, 1.0), ("max_f32", RED_MAX_F32, 1.0), ("min_f32", RED_MIN_F32, 1.0),
        ("sum_i32", RED_SUM_I32, 1.0), ("sum_i64", RED_SUM_I64, 1.0),
        ("sum_f16", RED_SUM_F16, 1.0), ("max_f16", RED_MAX_F16, 1.0), ("min_f16", RED_MIN_F16, 1.0),
        ("sum_bf16", RED_SUM_BF16, 1.0), ("max_bf16", RED_MAX_BF16, 1.0), ("min_bf16", RED_MIN_BF16, 1.0),
        ("sum_had_i8", RED_SUM_HAD_I8, 8.5 / 16.0), ("sum_had_i6", RED_SUM_HAD_I6, 6.5 / 16.0),
        ("online_softmax_f32", RED_ONLINE_SOFTMAX_F32, 1.0), ("welford_f32", RED_WELFORD_F32, 1.0),
        ("online_lse_f32", RED_ONLINE_LSE_F32, 1.0), ("gumbel_max_f32", RED_GUMBEL_MAX_F32, 1.0),
        ("affine_scan_f32", RED_AFFINE_SCAN_F32, 1.0), ("matrix_scan_f32", RED_MATRIX_SCAN_F32, 1.0),
    )
}


def leaf_tag(op: int, rank_index: int) -> int:
    return tag_interval(rank_index, rank_index + 1) if red_alg(op) == ALG_C2_INTERVAL else tag_weight(1)


def complete_tag(op: int, count: int) -> int:
    return tag_interval(0, count) if red_alg(op) == ALG_C2_INTERVAL else tag_weight(count)


METAL_TRANSPORT_OPCODE = {TransportKind.PERSISTENT_ICB: 0, TransportKind.DIRECT_CB: 1}
METAL_TRANSPORT_KIND = {opcode: kind for kind, opcode in METAL_TRANSPORT_OPCODE.items()}


class TileMonoidOp(IntEnum):
    OVERWRITE = 0; C0_ADD = 1; C1_ONLINE_SOFTMAX = 2; C2_AFFINE_SCAN = 3; C0_MAX = 4; C0_MIN = 5; C1_WELFORD = 6; C1_ONLINE_LSE = 7


class TileFlags(IntFlag):
    NONE = 0; LSE_BASE_E = 1 << 0; SKIP_FWHT = 1 << 1; C2_LOCAL_LEFT = 1 << 2; C2_DIAG_GAIN = 1 << 3; AUX_WELFORD3 = 1 << 4; SPIN_WAIT = 1 << 16


SM120_TILE_FLAGS_MASK: int = 0xF
NON_FWHT_MONOID_OPS: frozenset[int] = frozenset({int(TileMonoidOp.C0_MAX), int(TileMonoidOp.C0_MIN)})


class Sm120GraphOpKind(IntEnum):
    TILE_PUBLISH = 22; TILE_AWAIT_FOLD = 23; STREAM_JOIN = 24
    NIC_PUBLISH = 25; NIC_AWAIT_FOLD = 26; CU_FUNCTION = 27


SM120_GRAPH_NON_TILE_JOIN_BIT: int = 30
SM120_GRAPH_MAX_AUX_STREAMS: int = 7
SM120_CU_FUNC_FLAG_BIND_SLOTS: int = 1 << 0
SM120_CU_FUNC_FLAG_INDIRECT_GRID: int = 1 << 1
SM120_CU_FUNC_MAX_PARAMS: int = 64

_EXPORTED_FLAT_NAMES: list[str] = []
for _prefix, _enum in (
    ("SM120_TILE_CODEC_", TileWireCodec), ("SM120_TILE_IDX_", TileIndexMode), ("SM120_TILE_MONOID_", TileMonoidOp),
    ("SM120_GRAPH_OP_", Sm120GraphOpKind), ("MG_TILE_IDX_", TileIndexMode), ("MG_TILE_MONOID_", TileMonoidOp),
):
    for _m in _enum:
        _name = f"{_prefix}{_m.name}"; globals()[_name] = int(_m); _EXPORTED_FLAT_NAMES.append(_name)
for _m in (TileWireCodec.BF16, TileWireCodec.HAD8, TileWireCodec.HAD6_PK):
    _name = f"MG_TILE_CODEC_{_m.name}"; globals()[_name] = int(_m); _EXPORTED_FLAT_NAMES.append(_name)
for _fn in ("LSE_BASE_E", "SKIP_FWHT", "C2_LOCAL_LEFT", "C2_DIAG_GAIN"):
    _v = int(TileFlags[_fn]); globals()[f"SM120_TILE_FLAG_{_fn}"] = globals()[f"MG_TILE_FLAG_{_fn}"] = _v
    _EXPORTED_FLAT_NAMES.extend((f"SM120_TILE_FLAG_{_fn}", f"MG_TILE_FLAG_{_fn}"))
MG_TILE_FLAG_AUX_WELFORD3 = int(TileFlags.AUX_WELFORD3)
MG_TILE_FLAG_SPIN_WAIT = int(TileFlags.SPIN_WAIT)

_WIRE_CODEC_STR_MAP: dict[str, TileWireCodec] = {
    "raw_u8": TileWireCodec.RAW_U8, "fp32": TileWireCodec.RAW_U8, "f32": TileWireCodec.RAW_U8, "bf16": TileWireCodec.BF16,
    "had8": TileWireCodec.HAD8, "had8_gather": TileWireCodec.HAD8, "had_int8": TileWireCodec.HAD8, "had_int8_wire_v1": TileWireCodec.HAD8,
    "had6_pk": TileWireCodec.HAD6_PK, "had_int6_pk": TileWireCodec.HAD6_PK, "had_int6_wire_v1": TileWireCodec.HAD6_PK,
}
_INDEX_MODE_STR_MAP: dict[str, TileIndexMode] = {"contig": TileIndexMode.CONTIG, "contiguous": TileIndexMode.CONTIG, "gather": TileIndexMode.GATHER, "scatter": TileIndexMode.SCATTER}
_MONOID_OPS = {
    MonoidKind.OVERWRITE: TileMonoidOp.OVERWRITE,
    MonoidKind.SUM: TileMonoidOp.C0_ADD,
    MonoidKind.ONLINE_SOFTMAX: TileMonoidOp.C1_ONLINE_SOFTMAX,
    MonoidKind.AFFINE_SCAN: TileMonoidOp.C2_AFFINE_SCAN,
    MonoidKind.MATRIX_SCAN: TileMonoidOp.C2_AFFINE_SCAN,
    MonoidKind.MAX: TileMonoidOp.C0_MAX,
    MonoidKind.MIN: TileMonoidOp.C0_MIN,
    MonoidKind.WELFORD: TileMonoidOp.C1_WELFORD,
    MonoidKind.ONLINE_LSE: TileMonoidOp.C1_ONLINE_LSE,
}


def resolve_tile_wire_codec(codec: str | int | CodecExpr, *, allow_raw_u8: bool = True) -> TileWireCodec:
    if isinstance(codec, int) and not isinstance(codec, bool):
        val = TileWireCodec(int(codec))
    elif not isinstance(codec, str):
        from .codec_algebra import ATOM_WIRE_BF16, ATOM_FP32, ATOM_INT8, ATOM_INT6, OrthoWrap, RAD_FWHT64_BASIS
        if codec == ATOM_FP32: val = TileWireCodec.RAW_U8
        elif codec == ATOM_WIRE_BF16: val = TileWireCodec.BF16
        elif codec == OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT8): val = TileWireCodec.HAD8
        elif codec == OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT6): val = TileWireCodec.HAD6_PK
        elif is_compressed_wire_codec(codec): val = TileWireCodec.CODEC_EXPR
        else: raise ValueError(f"Unsupported wire_codec={codec!r}")
    elif (k := codec.strip().lower()) in _WIRE_CODEC_STR_MAP:
        val = _WIRE_CODEC_STR_MAP[k]
    elif is_compressed_wire_codec(k):
        val = TileWireCodec.CODEC_EXPR
    else:
        raise ValueError(f"Unsupported wire_codec={codec!r}")
    if not allow_raw_u8 and val == TileWireCodec.RAW_U8:
        raise ValueError("RAW_U8 wire codec is not valid for Metal 4 tile transfer")
    return val


def resolve_wire_codec_abi(codec: str | int | CodecExpr, *, page_bytes: int = MESH_PAGE_BYTES) -> tuple[TileWireCodec, int, int, int, int]:
    """Resolve wire codec string/int to ``(TileWireCodec, blocks_per_page, payload_bytes, scale_off, scale_stride)``."""
    enum_v = resolve_tile_wire_codec(codec, allow_raw_u8=True)
    from .codec_algebra import ATOM_FP32
    name = enum_v.name.lower() if isinstance(codec, int) else codec.strip().lower() if isinstance(codec, str) else codec
    if is_compressed_wire_codec(name):
        bpp, pay_b, sc_off, sc_str = resolve_wire_page_spec(name, page_bytes=page_bytes)
        return (enum_v, int(bpp), int(pay_b), int(sc_off), int(sc_str))
    eb = 4 if name in (ATOM_FP32, "fp32", "f32", "i32", "u32") else (1 if enum_v == TileWireCodec.RAW_U8 else 2)
    return (enum_v, max(1, int(page_bytes) // (64 * eb)), 64 * eb, 0, 0)


def resolve_tile_index_mode(mode: str | int) -> TileIndexMode:
    if isinstance(mode, int) and not isinstance(mode, bool): return TileIndexMode(int(mode))
    if (k := str(mode).strip().lower()) in _INDEX_MODE_STR_MAP: return _INDEX_MODE_STR_MAP[k]
    raise ValueError(f"Unsupported index_mode={mode!r}")


def resolve_tile_monoid_op(monoid: str | int) -> TileMonoidOp:
    if isinstance(monoid, int) and not isinstance(monoid, bool): return TileMonoidOp(int(monoid))
    if (kind := MonoidKind(monoid)) in _MONOID_OPS: return _MONOID_OPS[kind]
    raise ValueError(f"Unsupported monoid_op={monoid!r}")


# 4. Non-Overlapping Bitfield Schema & Range-Checked Packers/Unpackers
@dataclass(frozen=True)
class BitFieldSpec:
    name: str
    lsb: int
    width: int
    description: str = ""

    def __post_init__(self) -> None:
        if not self.name or self.lsb < 0 or self.width < 1 or (self.lsb + self.width) > 32:
            raise ValueError(f"Invalid BitFieldSpec({self.name!r}, lsb={self.lsb}, width={self.width})")

    @property
    def msb(self) -> int: return self.lsb + self.width - 1
    @property
    def mask(self) -> int: return (1 << self.width) - 1
    @property
    def shifted_mask(self) -> int: return self.mask << self.lsb
    @property
    def max_value(self) -> int: return self.mask


@dataclass(frozen=True)
class BitFieldLayout:
    name: str
    fields: tuple[BitFieldSpec, ...]
    total_bits: int = 32

    def __post_init__(self) -> None:
        if not (0 < self.total_bits <= 32):
            raise ValueError(f"Invalid total_bits={self.total_bits}")
        used, seen = 0, set()
        for f in self.fields:
            if f.name in seen or f.msb >= self.total_bits or (used & f.shifted_mask) != 0:
                raise ValueError(f"Invalid/overlapping field {f.name!r} in BitFieldLayout {self.name!r}")
            used |= f.shifted_mask; seen.add(f.name)

    @property
    def used_mask(self) -> int:
        m = 0
        for f in self.fields: m |= f.shifted_mask
        return m

    def field(self, name: str) -> BitFieldSpec:
        for f in self.fields:
            if f.name == name: return f
        raise KeyError(f"Unknown field {name!r} in BitFieldLayout {self.name!r}")

    def pack(self, **values: int | bool) -> int:
        by_name = {f.name: f for f in self.fields}
        if unknown := (set(values) - set(by_name)):
            raise KeyError(f"Unknown fields {sorted(unknown)} for {self.name!r}")
        word = 0
        for name, raw in values.items():
            spec = by_name[name]
            if isinstance(raw, bool):
                if spec.width != 1: raise TypeError(f"{self.name}.{name} has width={spec.width}, cannot pass bool")
                val = int(raw)
            else:
                val = int(raw)
            if not (0 <= val <= spec.max_value):
                raise ValueError(f"{self.name}.{name} value {val} out of range [0, {spec.max_value}]")
            word |= (val & spec.mask) << spec.lsb
        return word

    def unpack(self, word: int) -> dict[str, int]:
        u = int(word) & 0xFFFFFFFF
        return {f.name: (u >> f.lsb) & f.mask for f in self.fields}


def _bf(name: str, specs: Sequence[tuple[str, int, int]]) -> BitFieldLayout:
    return BitFieldLayout(name=name, fields=tuple(BitFieldSpec(*s) for s in specs))


CODEC_DESC_LAYOUT = _bf("CodecDescriptorU32", (("atom", 0, 4), ("scale_fmt", 4, 3), ("basis", 7, 3), ("walsh_row", 10, 6), ("sparse_k", 16, 3), ("sparse_dt", 19, 2), ("lut_kind", 21, 2), ("magic", 31, 1)))
SM120_TILE_PUBLISH_FLAGS_LAYOUT = _bf("Sm120TilePublishOpFlags", (("wire_codec", 0, 4), ("index_mode", 4, 4), ("vc_id", 8, 8), ("tile_flags", 16, 4), ("stream_lane", 24, 3), ("explicit_join", 27, 1)))
SM120_TILE_FOLD_FLAGS_LAYOUT = _bf("Sm120TileFoldOpFlags", (("wire_codec", 0, 4), ("index_mode", 4, 4), ("monoid_op", 8, 4), ("vc_id", 12, 8), ("tile_flags", 20, 4), ("stream_lane", 24, 3), ("explicit_join", 27, 1)))


def sanitize_sm120_tile_flags(tile_flags: int, *, monoid_op: int = int(TileMonoidOp.OVERWRITE)) -> int:
    raw = int(tile_flags)
    if raw < 0 or (raw & ~SM120_TILE_FLAGS_MASK) != 0:
        raise ValueError(f"SM120 tile_flags=0x{raw:X} exceeds 4-bit mask")
    if (raw & int(TileFlags.C2_DIAG_GAIN)) or int(monoid_op) in NON_FWHT_MONOID_OPS:
        raw &= ~int(TileFlags.SKIP_FWHT)
    return raw


def pack_sm120_tile_flags(*, lse_base_e: bool = False, skip_fwht: bool = False, c2_local_left: bool = False, c2_diag_gain: bool = False, monoid_op: int = int(TileMonoidOp.OVERWRITE)) -> int:
    flags = (int(TileFlags.LSE_BASE_E) if lse_base_e else 0) | (int(TileFlags.C2_LOCAL_LEFT) if c2_local_left else 0) | (int(TileFlags.C2_DIAG_GAIN) if c2_diag_gain else 0) | (int(TileFlags.SKIP_FWHT) if skip_fwht else 0)
    return sanitize_sm120_tile_flags(flags, monoid_op=monoid_op)


def pack_sm120_tile_publish_op_flags(*, wire_codec: int = int(TileWireCodec.BF16), index_mode: int = int(TileIndexMode.CONTIG), vc_id: int = 0, tile_flags: int = 0, stream_lane: int = 0, explicit_join: bool = False) -> int:
    return SM120_TILE_PUBLISH_FLAGS_LAYOUT.pack(wire_codec=int(wire_codec), index_mode=int(index_mode), vc_id=int(vc_id), tile_flags=sanitize_sm120_tile_flags(tile_flags), stream_lane=int(stream_lane), explicit_join=bool(explicit_join))


def pack_sm120_tile_fold_op_flags(*, wire_codec: int = int(TileWireCodec.BF16), index_mode: int = int(TileIndexMode.CONTIG), monoid_op: int = int(TileMonoidOp.OVERWRITE), vc_id: int = 0, tile_flags: int = 0, stream_lane: int = 0, explicit_join: bool = False) -> int:
    return SM120_TILE_FOLD_FLAGS_LAYOUT.pack(wire_codec=int(wire_codec), index_mode=int(index_mode), monoid_op=int(monoid_op), vc_id=int(vc_id), tile_flags=sanitize_sm120_tile_flags(tile_flags, monoid_op=int(monoid_op)), stream_lane=int(stream_lane), explicit_join=bool(explicit_join))


def unpack_sm120_tile_publish_op_flags(word: int) -> dict[str, int]: return SM120_TILE_PUBLISH_FLAGS_LAYOUT.unpack(word)
def unpack_sm120_tile_fold_op_flags(word: int) -> dict[str, int]: return SM120_TILE_FOLD_FLAGS_LAYOUT.unpack(word)


# 5. Canonical Byte-Layout, Tail-Scale, RoPE & KV-Slot Contracts
EDGE_BUFFER_ALIGN_BYTES: int = 256
TAIL_SCALE_ALIGN_BYTES: int = 4
TAIL_SCALE_BLOCK_ELEMS: int = 64
MESH_TILE_QUANTUM: int = 64
_SUPPORTED_KV_BITS: tuple[int, ...] = (4, 6, 8, 16)

ROPE_LAYOUT_PROPORTIONAL_NEOX: str = "proportional_neox"
ROPE_LAYOUT_CONTIGUOUS_NEOX: str = "contiguous_neox"
ROPE_LAYOUT_INTERLEAVED: str = "interleaved"
ROPE_LAYOUT_TO_CODE: dict[str, int] = {ROPE_LAYOUT_PROPORTIONAL_NEOX: 0, ROPE_LAYOUT_CONTIGUOUS_NEOX: 1, ROPE_LAYOUT_INTERLEAVED: 2}
ROPE_CODE_TO_LAYOUT: dict[int, str] = {v: k for k, v in ROPE_LAYOUT_TO_CODE.items()}
_ROPE_LAYOUT_ALIASES: dict[str, str] = {"proportional_neox": ROPE_LAYOUT_PROPORTIONAL_NEOX, "proportional": ROPE_LAYOUT_PROPORTIONAL_NEOX, "gemma4_neox": ROPE_LAYOUT_PROPORTIONAL_NEOX, "contiguous_neox": ROPE_LAYOUT_CONTIGUOUS_NEOX, "neox": ROPE_LAYOUT_CONTIGUOUS_NEOX, "interleaved": ROPE_LAYOUT_INTERLEAVED, "gptj": ROPE_LAYOUT_INTERLEAVED, "gpt_j": ROPE_LAYOUT_INTERLEAVED}
_WIRE_ROW_BLOCK_SPECS: dict[TileWireCodec, tuple[int, int]] = {TileWireCodec.RAW_U8: (1, 1), TileWireCodec.BF16: (1, 2), TileWireCodec.HAD8: (64, 68), TileWireCodec.HAD6_PK: (64, 52)}
_NVFP4_WIRE_ALIASES: frozenset[str] = frozenset({"nvfp4_wire_v1", "nvfp4_pk", "nvfp4"})


def validate_positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def _require_nonneg_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return int(value)


def align_up_bytes(nbytes: int, align: int = EDGE_BUFFER_ALIGN_BYTES) -> int:
    validate_positive_int(align, "align"); _require_nonneg_int(nbytes, "nbytes")
    return 0 if nbytes == 0 else ((nbytes + align - 1) // align) * align


def tail_scale_offset_bytes(total_elems: int, elem_bytes: int = 1, align: int = TAIL_SCALE_ALIGN_BYTES) -> int:
    _require_nonneg_int(total_elems, "total_elems"); validate_positive_int(elem_bytes, "elem_bytes")
    return align_up_bytes(total_elems * elem_bytes, align)


def tail_scaled_buffer_nbytes(rows: int, cols: int, elem_bytes: int = 1, edge_align: int = EDGE_BUFFER_ALIGN_BYTES) -> int:
    _require_nonneg_int(rows, "rows"); _require_nonneg_int(cols, "cols")
    return align_up_bytes(tail_scale_offset_bytes(rows * cols, elem_bytes) + rows * 4, edge_align)


def emit_tail_scale_offset_c_expr(total_elems_expr: str, *, elem_bytes: int = 1, align: int = TAIL_SCALE_ALIGN_BYTES) -> str:
    tail_scale_offset_bytes(1, elem_bytes=elem_bytes, align=align)
    nbytes = str(total_elems_expr) if elem_bytes == 1 else f"(({total_elems_expr}) * {elem_bytes}LL)"
    return f"(({nbytes} + {align - 1}LL) & ~{align - 1}LL)" if (align & (align - 1)) == 0 else f"((({nbytes} + {align - 1}LL) / {align}LL) * {align}LL)"


def wire_row_bytes(cols: int, wire_codec: str | int) -> int:
    _require_nonneg_int(cols, "cols")
    if isinstance(wire_codec, bool):
        raise ValueError(f"Unsupported wire_codec={wire_codec!r}")
    blk_e, blk_b = (16, 9) if (isinstance(wire_codec, str) and wire_codec.strip().lower() in _NVFP4_WIRE_ALIASES) else _WIRE_ROW_BLOCK_SPECS[resolve_tile_wire_codec(wire_codec, allow_raw_u8=True)]
    return 0 if cols == 0 else (cols * blk_b if blk_e == 1 else ((cols + blk_e - 1) // blk_e) * blk_b)


def normalize_rope_layout(layout: str | int | None) -> str:
    if layout is None: return ROPE_LAYOUT_PROPORTIONAL_NEOX
    if isinstance(layout, bool): raise ValueError(f"Unsupported rope_layout={layout!r}")
    if isinstance(layout, int):
        if layout not in ROPE_CODE_TO_LAYOUT: raise ValueError(f"Unsupported rope_layout code={layout!r}")
        return ROPE_CODE_TO_LAYOUT[layout]
    if (key := layout.strip().lower().replace("-", "_")) in _ROPE_LAYOUT_ALIASES: return _ROPE_LAYOUT_ALIASES[key]
    raise ValueError(f"Unsupported rope_layout={layout!r}")


def is_tile_multiple(dim: int, quantum: int = MESH_TILE_QUANTUM) -> bool:
    return not (isinstance(dim, bool) or not isinstance(dim, int) or isinstance(quantum, bool) or not isinstance(quantum, int)) and quantum > 0 and dim > 0 and (dim % quantum) == 0


def require_tile_multiple(dim: int, quantum: int = MESH_TILE_QUANTUM, *, name: str = "head_dim") -> int:
    q = validate_positive_int(quantum, "quantum")
    if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0 or (dim % q) != 0:
        raise ValueError(f"{name}={dim!r} must be a positive multiple of {q}")
    return dim // q


def kv_half_data_bytes(head_dim: int, bits: int, *, quantum: int = MESH_TILE_QUANTUM) -> int:
    n_blks = require_tile_multiple(head_dim, quantum, name="head_dim")
    if isinstance(bits, bool) or bits not in _SUPPORTED_KV_BITS or (quantum * bits) % 8 != 0:
        raise ValueError(f"Unsupported KV bits={bits!r} for quantum={quantum}")
    return ((quantum * bits) // 8) * n_blks


def kv_half_scale_bytes(head_dim: int, *, quantum: int = MESH_TILE_QUANTUM) -> int: return 2 * require_tile_multiple(head_dim, quantum, name="head_dim")
def kv_half_bytes(head_dim: int, bits: int, *, quantum: int = MESH_TILE_QUANTUM) -> int: return kv_half_data_bytes(head_dim, bits, quantum=quantum) + kv_half_scale_bytes(head_dim, quantum=quantum)
def sw_had_slot_bytes(head_dim: int, k_bits: int, v_bits: int, *, quantum: int = MESH_TILE_QUANTUM) -> int: return kv_half_bytes(head_dim, k_bits, quantum=quantum) + kv_half_bytes(head_dim, v_bits, quantum=quantum)
def keqv_had6_slot_bytes(head_dim: int, *, quantum: int = MESH_TILE_QUANTUM) -> int: return kv_half_bytes(head_dim, 6, quantum=quantum)


@dataclass(frozen=True)
class FractionalRoPEGeometry:
    head_dim: int; rotary_dim: int; rope_layout: str; rope_layout_code: int; quantum: int; n_blocks: int
    rotary_block_mask: int; n_rotary_blocks: int; n_nope_blocks: int
    rotary_block_indices: tuple[int, ...]; nope_block_indices: tuple[int, ...]
    keqv_bs46_bytes: int; keqv_had6_bytes: int

    def is_rotary_dim(self, d: int) -> bool:
        if d < 0 or d >= self.head_dim or self.rotary_dim <= 0: return False
        if self.rope_layout == ROPE_LAYOUT_PROPORTIONAL_NEOX:
            hr, hh = self.rotary_dim // 2, self.head_dim // 2
            return d < hr or (hh <= d < hh + hr)
        return d < self.rotary_dim


def fractional_rope_geometry(head_dim: int, rotary_dim: int, rope_layout: str | int = ROPE_LAYOUT_PROPORTIONAL_NEOX, *, quantum: int = MESH_TILE_QUANTUM) -> FractionalRoPEGeometry:
    n_blocks = require_tile_multiple(head_dim, quantum, name="head_dim")
    if isinstance(rotary_dim, bool) or not isinstance(rotary_dim, int) or rotary_dim < 0 or rotary_dim > head_dim or (rotary_dim % 2) != 0:
        raise ValueError(f"rotary_dim={rotary_dim!r} must be an even integer in [0, {head_dim}]")
    layout, mask = normalize_rope_layout(rope_layout), 0
    if rotary_dim > 0:
        if layout == ROPE_LAYOUT_PROPORTIONAL_NEOX:
            hr, hh = rotary_dim // 2, head_dim // 2
            for b in (*range(0, (hr - 1) // quantum + 1), *range(hh // quantum, (hh + hr - 1) // quantum + 1)): mask |= 1 << b
        else:
            for b in range(0, (rotary_dim - 1) // quantum + 1): mask |= 1 << b
    rot_idx = tuple(b for b in range(n_blocks) if (mask >> b) & 1)
    nope_idx = tuple(b for b in range(n_blocks) if not ((mask >> b) & 1))
    b6, b4 = kv_half_bytes(quantum, 6, quantum=quantum), kv_half_bytes(quantum, 4, quantum=quantum)
    return FractionalRoPEGeometry(head_dim, rotary_dim, layout, ROPE_LAYOUT_TO_CODE[layout], quantum, n_blocks, mask, len(rot_idx), len(nope_idx), rot_idx, nope_idx, b6 * len(rot_idx) + b4 * len(nope_idx), b6 * n_blocks)


def keqv_bs46_slot_bytes(head_dim: int, rotary_dim: int, *, rope_layout: str | int = ROPE_LAYOUT_PROPORTIONAL_NEOX, quantum: int = MESH_TILE_QUANTUM) -> int:
    return fractional_rope_geometry(head_dim, rotary_dim, rope_layout, quantum=quantum).keqv_bs46_bytes


def kv_slot_bytes(codec_id: str, head_dim: int, *, rotary_dim: int | None = None, rope_layout: str | int = ROPE_LAYOUT_PROPORTIONAL_NEOX, quantum: int = MESH_TILE_QUANTUM) -> int:
    n_blks = require_tile_multiple(head_dim, quantum, name="head_dim")
    _sw = {"sw_had4": (4, 4), "sw_had4_v1": (4, 4), "sw_had6": (6, 6), "sw_had6_v1": (6, 6), "sw_k6v4": (6, 4), "sw_k6v4_v1": (6, 4)}
    if codec_id in _sw: return sw_had_slot_bytes(head_dim, *_sw[codec_id], quantum=quantum)
    if codec_id in ("keqv_had6", "keqv_had6_v1"): return keqv_had6_slot_bytes(head_dim, quantum=quantum)
    if codec_id in ("keqv_bs46", "keqv_bs46_v1"):
        quarter = head_dim // 4
        return keqv_bs46_slot_bytes(head_dim, rotary_dim if rotary_dim is not None else (quarter if (quarter > 0 and (quarter % quantum) == 0) else quantum), rope_layout=rope_layout, quantum=quantum)
    if codec_id in ("keqv_kalomaze", "keqv_kalomaze_v1"): return kv_half_data_bytes(head_dim, 4, quantum=quantum) + n_blks
    if (d := {"keqv_fp8": 1, "keqv_bf16": 2, "fp8": 2, "bf16": 4}.get(codec_id)) is not None: return d * head_dim
    raise ValueError(f"Unsupported KV codec_id={codec_id!r}")


@dataclass(frozen=True)
class MatmulTileFactorization:
    target: str; op_family: str; m_valid: int | str; n_valid: int | str; k_valid: int | str
    tile_m: int; tile_n: int; tile_k: int; n_aligned: int | str; k_aligned: int | str
    n_tiles_n: int | None; n_tiles_k: int | None; pad_n: int; pad_k: int; is_exact_multiple: bool; zero_pad_bisim_eps_kl: float = 0.0

    def to_dict(self) -> dict[str, Any]: return {k: getattr(self, k) for k in self.__dataclass_fields__}


# 6. LP64 POD Struct Layout Schema + Verified ctypes.Structure Builders
_LP64_TYPE_TABLE: dict[str, tuple[int, int, Any]] = {
    "const void*": (8, 8, ctypes.c_void_p), "void*": (8, 8, ctypes.c_void_p),
    "int32_t": (4, 4, ctypes.c_int32), "uint32_t": (4, 4, ctypes.c_uint32),
    "int64_t": (8, 8, ctypes.c_int64), "uint64_t": (8, 8, ctypes.c_uint64), "float": (4, 4, ctypes.c_float),
}


@dataclass(frozen=True)
class PodFieldSpec:
    name: str; c_type: str; count: int = 1; comment: str = ""

    def __post_init__(self) -> None:
        if self.c_type not in _LP64_TYPE_TABLE or self.count < 1:
            raise ValueError(f"Invalid PodFieldSpec({self.name!r}, {self.c_type!r}, count={self.count})")

    @property
    def elem_size(self) -> int: return _LP64_TYPE_TABLE[self.c_type][0]
    @property
    def align(self) -> int: return _LP64_TYPE_TABLE[self.c_type][1]
    @property
    def size_bytes(self) -> int: return self.elem_size * self.count
    @property
    def ctype(self) -> Any:
        base = _LP64_TYPE_TABLE[self.c_type][2]
        return base if self.count == 1 else (base * self.count)
    def render_c_decl(self) -> str:
        return f"    {self.c_type} {self.name}{f'[{self.count}]' if self.count > 1 else ''};{f'  // {self.comment}' if self.comment else ''}"


@dataclass(frozen=True)
class PodStructSpec:
    name: str; fields: tuple[PodFieldSpec, ...]; doc: str = ""; c_typedef: bool = False

    def layout(self) -> tuple[tuple[tuple[PodFieldSpec, int], ...], int, int]:
        cursor, max_align, out = 0, 1, []
        for f in self.fields:
            cursor = align_up_bytes(cursor, f.align); out.append((f, cursor)); cursor += f.size_bytes; max_align = max(max_align, f.align)
        return tuple(out), align_up_bytes(cursor, max_align), max_align

    @property
    def field_offsets(self) -> dict[str, int]: return {f.name: off for f, off in self.layout()[0]}
    @property
    def size_bytes(self) -> int: return self.layout()[1]
    @property
    def align_bytes(self) -> int: return self.layout()[2]


def build_ctypes_structure(spec: PodStructSpec) -> type[ctypes.Structure]:
    cls = type(spec.name, (ctypes.Structure,), {"__doc__": spec.doc or f"Canonical POD ctypes mirror of struct {spec.name}.", "__module__": __name__, "_fields_": [(f.name, f.ctype) for f in spec.fields], "_abi_spec_": spec})
    if ctypes.sizeof(cls) != spec.size_bytes:
        raise AssertionError(f"ABI sizeof mismatch for {spec.name}: {ctypes.sizeof(cls)} != {spec.size_bytes}")
    for f, expected_off in spec.layout()[0]:
        if getattr(cls, f.name).offset != expected_off:
            raise AssertionError(f"ABI offsetof mismatch for {spec.name}.{f.name}")
    return cls


def _pod(name: str, fields: Sequence[tuple[str, str] | tuple[str, str, int]], *, c_typedef: bool = False) -> PodStructSpec:
    return PodStructSpec(name=name, c_typedef=c_typedef, fields=tuple(PodFieldSpec(*f) for f in fields))


SM120_TILE_PUBLISH_DESC_SPEC = _pod("Sm120TilePublishDesc", (("src", "const void*"), ("local_dst", "void*"), ("peer_dst", "void*"), ("num_rows", "int64_t"), ("row_elems", "int64_t"), ("wire_codec", "int32_t"), ("index_mode", "int32_t"), ("row_indices", "const void*"), ("dev_row_count", "const void*"), ("peer_count_dst", "void*"), ("src_row_limit", "int64_t"), ("num_aux", "int32_t"), ("aux_src", "const void*", 3), ("aux_local_dst", "void*", 3), ("aux_peer_dst", "void*", 3), ("aux_row_bytes", "int64_t", 3), ("vc_id", "int32_t"), ("flags", "int32_t"), ("dev_seq", "const void*"), ("dev_done", "void*"), ("peer_flag", "void*")))
SM120_TILE_AWAIT_FOLD_DESC_SPEC = _pod("Sm120TileAwaitFoldDesc", (("out", "void*"), ("local_src", "const void*"), ("peer_src", "const void*"), ("local_aux", "const void*"), ("peer_aux", "const void*"), ("out_aux", "void*"), ("row_indices", "const void*"), ("num_rows", "int64_t"), ("row_elems", "int64_t"), ("wire_codec", "int32_t"), ("index_mode", "int32_t"), ("monoid_op", "int32_t"), ("flags", "int32_t"), ("vc_id", "int32_t"), ("local_flag", "const void*"), ("dev_seq", "void*")))
SM120_NIC_RAIL_GRAPH_OP_DESC_SPEC = _pod("Sm120NicRailGraphOpDesc", (("nic_handle", "void*"), ("out", "void*"), ("local_src", "const void*"), ("local_aux", "const void*"), ("out_aux", "void*"), ("row_indices", "const void*"), ("num_rows", "int64_t"), ("row_elems", "int64_t"), ("aux_row_bytes", "int64_t"), ("wire_codec", "int32_t"), ("index_mode", "int32_t"), ("monoid_op", "int32_t"), ("flags", "int32_t"), ("vc_id", "int32_t"), ("rail_idx", "int32_t")))
SM120_NIC_RAIL_VC_PTRS_SPEC = _pod("Sm120NicRailVcPtrs", (("tx_buf", "void*"), ("rx_buf", "void*"), ("tx_doorbell_base", "void*"), ("rx_doorbell_base", "void*"), ("tx_seq_dev", "void*"), ("tx_done_dev", "void*"), ("rx_seq_dev", "void*"), ("slot_bytes", "uint64_t")))
SM120_OP_DESC_SPEC = _pod("Sm120OpDesc", (("op_kind", "int32_t"), ("flags", "int32_t"), ("in_slots", "int32_t", 8), ("out_slots", "int32_t", 4), ("u", "int64_t", 8), ("f", "float", 4)))
SM120_CU_FUNC_LAUNCH_DESC_SPEC = _pod("Sm120CuFuncLaunchDesc", (("cu_func", "uint64_t"), ("kernel_params", "uint64_t"), ("grid_x", "uint32_t"), ("grid_y", "uint32_t"), ("grid_z", "uint32_t"), ("block_x", "uint32_t"), ("block_y", "uint32_t"), ("block_z", "uint32_t"), ("smem_bytes", "uint32_t"), ("num_slot_bindings", "uint32_t"), ("slot_bind_slots", "uint64_t"), ("slot_bind_params", "uint64_t")))
SM120_FA4_FN_TABLE_SPEC = _pod("Sm120Fa4FnTable", (("fa4_bf16", "void*"), ("fa4_fp8", "void*"), ("fa4_fp8_full", "void*"), ("fa4_i8", "void*"), ("fa4_mixed_nvfp4", "void*"), ("contract_mixed_nvfp4", "void*"), ("tile_publish", "void*"), ("tile_await_fold", "void*")))
MG_TILE_PUBLISH_DESC_SPEC = _pod("MgTilePublishDesc", (("src", "const void*"), ("peer_wire", "void*"), ("aux_src", "const void*"), ("aux_peer", "void*"), ("row_indices", "const void*"), ("num_rows", "uint32_t"), ("row_elems", "uint32_t"), ("wire_codec", "uint32_t"), ("index_mode", "uint32_t"), ("vc_id", "uint32_t"), ("ring_slot", "uint32_t"), ("seq_val", "uint32_t"), ("flags", "uint32_t")), c_typedef=True)
MG_TILE_AWAIT_FOLD_DESC_SPEC = _pod("MgTileAwaitFoldDesc", (("out", "void*"), ("local_src", "const void*"), ("peer_wire", "const void*"), ("local_aux", "const void*"), ("peer_aux", "const void*"), ("out_aux", "void*"), ("row_indices", "const void*"), ("num_rows", "uint32_t"), ("row_elems", "uint32_t"), ("wire_codec", "uint32_t"), ("index_mode", "uint32_t"), ("monoid_op", "uint32_t"), ("vc_id", "uint32_t"), ("ring_slot", "uint32_t"), ("seq_val", "uint32_t"), ("flags", "uint32_t")), c_typedef=True)

ALL_POD_STRUCT_SPECS: tuple[PodStructSpec, ...] = (
    SM120_TILE_PUBLISH_DESC_SPEC, SM120_TILE_AWAIT_FOLD_DESC_SPEC, SM120_NIC_RAIL_GRAPH_OP_DESC_SPEC,
    SM120_NIC_RAIL_VC_PTRS_SPEC, SM120_OP_DESC_SPEC, SM120_CU_FUNC_LAUNCH_DESC_SPEC, SM120_FA4_FN_TABLE_SPEC,
    MG_TILE_PUBLISH_DESC_SPEC, MG_TILE_AWAIT_FOLD_DESC_SPEC,
)
SM120_HEADER_STRUCT_SPECS: tuple[PodStructSpec, ...] = ALL_POD_STRUCT_SPECS[:6]
METAL_HEADER_STRUCT_SPECS: tuple[PodStructSpec, ...] = ALL_POD_STRUCT_SPECS[7:]

Sm120TilePublishDesc = build_ctypes_structure(SM120_TILE_PUBLISH_DESC_SPEC)
Sm120TileAwaitFoldDesc = build_ctypes_structure(SM120_TILE_AWAIT_FOLD_DESC_SPEC)
Sm120NicRailGraphOpDesc = build_ctypes_structure(SM120_NIC_RAIL_GRAPH_OP_DESC_SPEC)
Sm120NicRailVcPtrs = build_ctypes_structure(SM120_NIC_RAIL_VC_PTRS_SPEC)
Sm120OpDesc = build_ctypes_structure(SM120_OP_DESC_SPEC)
Sm120CuFuncLaunchDesc = build_ctypes_structure(SM120_CU_FUNC_LAUNCH_DESC_SPEC)
Sm120Fa4FnTable = build_ctypes_structure(SM120_FA4_FN_TABLE_SPEC)
MgTilePublishDesc = build_ctypes_structure(MG_TILE_PUBLISH_DESC_SPEC)
MgTileAwaitFoldDesc = build_ctypes_structure(MG_TILE_AWAIT_FOLD_DESC_SPEC)
CANONICAL_CTYPES_MAP: dict[str, type[ctypes.Structure]] = {s.name: globals()[s.name] for s in ALL_POD_STRUCT_SPECS}

# 7. C/C++ Header Renderers & Cross-Language ABI Verifier
_GENERATED_BANNER = "// SPDX-License-Identifier: Apache-2.0\n// AUTO-GENERATED FILE — DO NOT EDIT BY HAND.\n// Canonical source of truth: compiler/mesh_compiler/abi_schema.py\n"


def _render_enum_cpp(enum_name: str, prefix: str, members: Sequence[tuple[str, int]], *, underlying: str = "int32_t", as_hex_shifts: bool = False) -> list[str]:
    return [
        f"enum {enum_name} : {underlying} {{",
        *(f"    {prefix}{mn} = {f'1 << {v.bit_length() - 1}' if (as_hex_shifts and v > 0 and (v & (v - 1)) == 0) else str(v)}," for mn, v in members),
        "};",
    ]


def _render_struct_cpp(spec: PodStructSpec) -> list[str]:
    items, total, _ = spec.layout()
    return [
        f"struct {spec.name} {{", *(f.render_c_decl() for f in spec.fields), "};",
        f'static_assert(sizeof({spec.name}) == {total}, "{spec.name} ABI sizeof mismatch");',
        *(f'static_assert(offsetof({spec.name}, {f.name}) == {off}, "{spec.name}.{f.name} ABI offsetof mismatch");' for f, off in items),
    ]


def render_sm120_tile_abi_h() -> str:
    lines = [_GENERATED_BANNER.rstrip("\n"), "#pragma once", "", "#include <stddef.h>", "#include <stdint.h>", ""]
    for ename, pfx, members, shifts in (
        ("Sm120TileWireCodec", "SM120_TILE_CODEC_", [(m.name, int(m)) for m in TileWireCodec], False),
        ("Sm120TileIndexMode", "SM120_TILE_IDX_", [(m.name, int(m)) for m in TileIndexMode], False),
        ("Sm120TileMonoidOp", "SM120_TILE_MONOID_", [(m.name, int(m)) for m in TileMonoidOp], False),
        ("Sm120TileFlags", "SM120_TILE_FLAG_", [(k, int(TileFlags[k])) for k in ("LSE_BASE_E", "SKIP_FWHT", "C2_LOCAL_LEFT", "C2_DIAG_GAIN")], True),
        ("Sm120GraphOpKind", "SM120_GRAPH_OP_", [(m.name, int(m)) for m in Sm120GraphOpKind], False),
    ):
        lines.extend((*_render_enum_cpp(ename, pfx, members, as_hex_shifts=shifts), ""))
    for pfx, lay in (("SM120_TILE_PUB_FLAG_", SM120_TILE_PUBLISH_FLAGS_LAYOUT), ("SM120_TILE_FOLD_FLAG_", SM120_TILE_FOLD_FLAGS_LAYOUT)):
        for f in lay.fields:
            u = f.name.upper()
            lines.extend((f"constexpr int32_t {pfx}{u}_SHIFT = {f.lsb};", f"constexpr int32_t {pfx}{u}_MASK = 0x{f.mask:X};"))
        lines.append("")
    lines.extend((
        f"constexpr int32_t SM120_GRAPH_NON_TILE_JOIN_BIT = {SM120_GRAPH_NON_TILE_JOIN_BIT};",
        f"constexpr int32_t SM120_GRAPH_MAX_AUX_STREAMS = {SM120_GRAPH_MAX_AUX_STREAMS};",
        f"constexpr int32_t SM120_CU_FUNC_FLAG_BIND_SLOTS = {SM120_CU_FUNC_FLAG_BIND_SLOTS};",
        f"constexpr int32_t SM120_CU_FUNC_FLAG_INDIRECT_GRID = {SM120_CU_FUNC_FLAG_INDIRECT_GRID};",
        f"constexpr int32_t SM120_CU_FUNC_MAX_PARAMS = {SM120_CU_FUNC_MAX_PARAMS};", "",
        "struct Sm120UnpackedTilePubFlags {",
        "    int32_t wire_codec;", "    int32_t index_mode;", "    int32_t vc_id;",
        "    int32_t tile_flags;", "    int32_t stream_lane;", "    bool explicit_join;",
        "};", "",
        "struct Sm120UnpackedTileFoldFlags {",
        "    int32_t wire_codec;", "    int32_t index_mode;", "    int32_t monoid_op;",
        "    int32_t vc_id;", "    int32_t tile_flags;", "    int32_t stream_lane;", "    bool explicit_join;",
        "};", "",
        "static inline int32_t sm120_unpack_tile_stream_lane(int32_t flags) {",
        "    return (flags >> SM120_TILE_PUB_FLAG_STREAM_LANE_SHIFT) & SM120_TILE_PUB_FLAG_STREAM_LANE_MASK;",
        "}", "",
        "static inline bool sm120_unpack_tile_explicit_join(int32_t flags) {",
        "    return ((flags >> SM120_TILE_PUB_FLAG_EXPLICIT_JOIN_SHIFT) & SM120_TILE_PUB_FLAG_EXPLICIT_JOIN_MASK) != 0;",
        "}", "",
        "static inline Sm120UnpackedTilePubFlags sm120_unpack_tile_pub_flags(int32_t flags) {",
        "    Sm120UnpackedTilePubFlags out{};",
        "    out.wire_codec = (flags >> SM120_TILE_PUB_FLAG_WIRE_CODEC_SHIFT) & SM120_TILE_PUB_FLAG_WIRE_CODEC_MASK;",
        "    out.index_mode = (flags >> SM120_TILE_PUB_FLAG_INDEX_MODE_SHIFT) & SM120_TILE_PUB_FLAG_INDEX_MODE_MASK;",
        "    out.vc_id = (flags >> SM120_TILE_PUB_FLAG_VC_ID_SHIFT) & SM120_TILE_PUB_FLAG_VC_ID_MASK;",
        "    out.tile_flags = (flags >> SM120_TILE_PUB_FLAG_TILE_FLAGS_SHIFT) & SM120_TILE_PUB_FLAG_TILE_FLAGS_MASK;",
        "    out.stream_lane = sm120_unpack_tile_stream_lane(flags);",
        "    out.explicit_join = sm120_unpack_tile_explicit_join(flags);",
        "    return out;",
        "}", "",
        "static inline Sm120UnpackedTileFoldFlags sm120_unpack_tile_fold_flags(int32_t flags) {",
        "    Sm120UnpackedTileFoldFlags out{};",
        "    out.wire_codec = (flags >> SM120_TILE_FOLD_FLAG_WIRE_CODEC_SHIFT) & SM120_TILE_FOLD_FLAG_WIRE_CODEC_MASK;",
        "    out.index_mode = (flags >> SM120_TILE_FOLD_FLAG_INDEX_MODE_SHIFT) & SM120_TILE_FOLD_FLAG_INDEX_MODE_MASK;",
        "    out.monoid_op = (flags >> SM120_TILE_FOLD_FLAG_MONOID_OP_SHIFT) & SM120_TILE_FOLD_FLAG_MONOID_OP_MASK;",
        "    out.vc_id = (flags >> SM120_TILE_FOLD_FLAG_VC_ID_SHIFT) & SM120_TILE_FOLD_FLAG_VC_ID_MASK;",
        "    out.tile_flags = (flags >> SM120_TILE_FOLD_FLAG_TILE_FLAGS_SHIFT) & SM120_TILE_FOLD_FLAG_TILE_FLAGS_MASK;",
        "    out.stream_lane = sm120_unpack_tile_stream_lane(flags);",
        "    out.explicit_join = sm120_unpack_tile_explicit_join(flags);",
        "    return out;",
        "}", "",
    ))
    for spec in SM120_HEADER_STRUCT_SPECS:
        lines.extend((*_render_struct_cpp(spec), ""))
    return "\n".join(lines).rstrip("\n") + "\n"


def render_metal_tile_abi_check_h() -> str:
    lines = [
        _GENERATED_BANNER.rstrip("\n"), "#pragma once", "", "#include <stddef.h>", "#include <stdint.h>", "",
        "#if defined(__cplusplus)", "#define MG_ABI_STATIC_ASSERT(cond, msg) static_assert((cond), msg)",
        "#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)", "#define MG_ABI_STATIC_ASSERT(cond, msg) _Static_assert((cond), msg)",
        "#else", "#define MG_ABI_STATIC_ASSERT(cond, msg)", "#endif", "",
        *(f'MG_ABI_STATIC_ASSERT(MG_TILE_CODEC_{wc.name} == {int(wc)}u, "MG_TILE_CODEC_{wc.name} drift");' for wc in (TileWireCodec.BF16, TileWireCodec.HAD8, TileWireCodec.HAD6_PK)),
        *(f'MG_ABI_STATIC_ASSERT(MG_TILE_IDX_{im.name} == {int(im)}u, "MG_TILE_IDX_{im.name} drift");' for im in TileIndexMode),
        *(f'MG_ABI_STATIC_ASSERT(MG_TILE_MONOID_{mo.name} == {int(mo)}u, "MG_TILE_MONOID_{mo.name} drift");' for mo in TileMonoidOp),
        *(f'MG_ABI_STATIC_ASSERT(MG_TILE_FLAG_{fn} == (1u << {int(TileFlags[fn]).bit_length() - 1}), "MG_TILE_FLAG_{fn} drift");' for fn in ("LSE_BASE_E", "SKIP_FWHT", "C2_LOCAL_LEFT", "C2_DIAG_GAIN", "AUX_WELFORD3", "SPIN_WAIT")),
        "",
    ]
    for spec in METAL_HEADER_STRUCT_SPECS:
        items, total, _ = spec.layout()
        lines.extend((
            f'MG_ABI_STATIC_ASSERT(sizeof({spec.name}) == {total}, "{spec.name} sizeof mismatch");',
            *(f'MG_ABI_STATIC_ASSERT(offsetof({spec.name}, {f.name}) == {off}, "{spec.name}.{f.name} offsetof mismatch");' for f, off in items), "",
        ))
    return "\n".join(lines).rstrip("\n") + "\n"


def _default_repo_root() -> Path: return Path(__file__).resolve().parents[2]


def generate_abi_headers(*, repo_root: str | Path | None = None) -> dict[str, Path]:
    root = Path(repo_root) if repo_root is not None else _default_repo_root()
    sm120_h, metal_h = root / "compiler" / "mesh_compiler" / "csrc" / "sm120_tile_abi.h", root / "rdma" / "mesh-tile-abi-check.h"
    sm120_h.write_text(render_sm120_tile_abi_h(), encoding="utf-8")
    metal_h.write_text(render_metal_tile_abi_check_h(), encoding="utf-8")
    return {"sm120_tile_abi.h": sm120_h, "mesh-tile-abi-check.h": metal_h}


MG_OP_MACRO_DOMAINS: tuple[str, ...] = ("cgt", "flow_jet", "dpp", "mhc", "mp", "nav", "plan", "simdt", "opt", "codec")
_MG_OP_IDENT_RE = re.compile(r"^MG_OP_[A-Z0-9_]+$")
_MG_OP_C_ENUM_RE = re.compile(r"\b(MG_OP_[A-Z0-9_]+)\s*=\s*(\d+)\b")
_MG_OP_C_DEFINE_RE = re.compile(r"^\s*#\s*define\s+(MG_OP_[A-Z0-9_]+)\s+(\d+)[uUlL]*\b", re.MULTILINE)


def _parse_c_mg_ops(header_text: str) -> dict[str, int]:
    cleaned = re.sub(r"//[^\n]*", "", re.sub(r"/\*.*?\*/", "", header_text, flags=re.DOTALL))
    ops: dict[str, int] = {}
    for pat in (_MG_OP_C_ENUM_RE, _MG_OP_C_DEFINE_RE):
        for m in pat.finditer(cleaned):
            name, val = m.group(1), int(m.group(2))
            if name in ops and ops[name] != val:
                raise ValueError(f"Conflicting C definitions for {name}: {ops[name]} vs {val}")
            ops[name] = val
    return ops


def _parse_py_mg_ops(py_text: str) -> dict[str, int]:
    ops: dict[str, int] = {}
    for stmt in ast.parse(py_text).body:
        target = stmt.targets[0].id if (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name)) else (stmt.target.id if (isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name)) else None)
        val = getattr(stmt, "value", None)
        if target and target.startswith("MG_OP_") and isinstance(val, ast.Constant) and isinstance(val.value, int) and not isinstance(val.value, bool):
            ops[target] = int(val.value)
    return ops


@dataclass(frozen=True)
class MgOpParityReport:
    c_op_count: int; py_op_count: int; shared_ops: dict[str, int]; value_mismatches: dict[str, tuple[int, int]]
    c_only_macro_ops: dict[str, tuple[tuple[str, int], ...]]; py_only_ops: dict[str, int]
    @property
    def is_value_consistent(self) -> bool: return not self.value_mismatches


def audit_mg_op_c_python_parity(repo_root: str | Path | None = None) -> MgOpParityReport:
    root = Path(repo_root) if repo_root is not None else _default_repo_root()
    c_ops = _parse_c_mg_ops((root / "rdma" / "mesh-graph.h").read_text(encoding="utf-8"))
    py_ops = _parse_py_mg_ops((root / "compiler" / "mesh_compiler" / "abi_schema.py").read_text(encoding="utf-8"))
    shared = {k: c_ops[k] for k in sorted(set(c_ops) & set(py_ops)) if c_ops[k] == py_ops[k]}
    mismatches = {k: (c_ops[k], py_ops[k]) for k in sorted(set(c_ops) & set(py_ops)) if c_ops[k] != py_ops[k]}
    c_only = tuple((k, c_ops[k]) for k in sorted(set(c_ops) - set(py_ops), key=lambda x: (c_ops[x], x)))
    py_only = {k: py_ops[k] for k in sorted(set(py_ops) - set(c_ops), key=lambda x: (py_ops[x], x))}
    return MgOpParityReport(len(c_ops), len(py_ops), shared, mismatches, {"other": c_only} if c_only else {}, py_only)


def emit_mg_op_enum_c_header(ops: Mapping[str, int], *, enum_name: str = "mesh_graph_op_kind") -> str:
    ordered = sorted(((str(k), int(v)) for k, v in ops.items()), key=lambda x: (x[1], x[0]))
    pad = max((len(n) for n, _ in ordered), default=0)
    body = [f"    {n.ljust(pad)} = {v}{',' if i + 1 < len(ordered) else ''}" for i, (n, v) in enumerate(ordered)]
    return "\n".join([_GENERATED_BANNER.rstrip("\n"), "#pragma once", "", "#include <stdint.h>", "", f"enum {enum_name} {{", *body, "};"]) + "\n"


@dataclass(frozen=True)
class AbiVerificationReport:
    ok: bool; checked_items: tuple[str, ...]; errors: tuple[str, ...]; elapsed_ms: float
    def raise_if_failed(self) -> None:
        if not self.ok: raise AssertionError("Cross-language ABI verification failed:\n  - " + "\n  - ".join(self.errors))


def verify_cross_language_abi(*, repo_root: str | Path | None = None) -> AbiVerificationReport:
    t0, root, checked, errors = time.perf_counter(), Path(repo_root) if repo_root is not None else _default_repo_root(), [], []
    if pack_sm120_tile_flags(skip_fwht=True, monoid_op=TileMonoidOp.C0_MAX) & int(TileFlags.SKIP_FWHT):
        errors.append("pack_sm120_tile_flags failed to strip SKIP_FWHT on C0_MAX")
    errors.extend(f"{s.name} sizeof mismatch" for s in ALL_POD_STRUCT_SPECS if ctypes.sizeof(CANONICAL_CTYPES_MAP[s.name]) != s.size_bytes)
    checked.append(f"POD structs ({len(ALL_POD_STRUCT_SPECS)}) & bitfield soundness")
    try:
        c_codec = _parse_c_uint_defines(root / "rdma" / "mesh-codec.h")
        for cname, pyv in (("MESH_HAD_I8_BLKS_PAGE", MESH_HAD_I8_BLKS_PAGE), ("MESH_HAD_I8_BLK_BYTES", MESH_HAD_I8_BLK_BYTES), ("MESH_HAD_I6_BLKS_PAGE", MESH_HAD_I6_BLKS_PAGE), ("MESH_HAD_I6_BLK_BYTES", MESH_HAD_I6_BLK_BYTES)):
            if c_codec.get(cname) != pyv: errors.append(f"mesh-codec.h mismatch {cname}: C={c_codec.get(cname)} != Py={pyv}")
        for cname, (bpp, pay_b, sc_off, _) in WIRE_CODEC_PAGE_SPEC.items():
            if cname in ("had8", "had6_pk") and (sc_off + bpp * 4 > MESH_PAGE_BYTES or sc_off != bpp * pay_b):
                errors.append(f"WIRE_CODEC_PAGE_SPEC[{cname!r}] overflows 4096B page: sc_off={sc_off}, bpp={bpp}")
        checked.append(f"mesh-codec.h wire page specs (had8={MESH_HAD_I8_BLKS_PAGE}, had6_pk={MESH_HAD_I6_BLKS_PAGE})")
    except (FileNotFoundError, ValueError) as exc:
        errors.append(str(exc))
    try:
        rep = audit_mg_op_c_python_parity(root)
        errors.extend(f"MG_OP mismatch {op}: C={cv} != Py={pv}" for op, (cv, pv) in rep.value_mismatches.items())
        checked.append(f"MG_OP parity ({len(rep.shared_ops)} shared)")
    except (FileNotFoundError, ValueError) as exc:
        errors.append(str(exc))
    try:
        cuh = (root / "compiler" / "mesh_compiler" / "csrc" / "sm120_monoid_common.cuh").read_text(encoding="utf-8")
        m_rad = re.search(r"kSm120RadSignMask64\s*=\s*(0x[0-9a-fA-F]+)", cuh)
        if not m_rad or int(m_rad.group(1), 16) != RAD_SIGN_MASK64:
            errors.append(f"sm120_monoid_common.cuh kSm120RadSignMask64 drift: {m_rad.group(1) if m_rad else None} != {RAD_SIGN_MASK64:#X}")
        m_fp4 = re.search(r"kSm120Fp4Packed2xU32\s*=\s*(0x[0-9a-fA-F]+)", cuh)
        if not m_fp4 or int(m_fp4.group(1), 16) != FP4_E2M1_PACKED_2X_U32:
            errors.append(f"sm120_monoid_common.cuh kSm120Fp4Packed2xU32 drift")
        m_u16 = re.search(r"kSm120UniformLut16Mag\[8\]\s*=\s*\{([^}]+)\}", cuh)
        cuh_u16 = tuple(round(float(x.strip().rstrip("fF")), 4) for x in m_u16.group(1).split(",")) if m_u16 else ()
        if cuh_u16 != SYM_UNIFORM_16_MAG:
            errors.append(f"sm120_monoid_common.cuh kSm120UniformLut16Mag drift: {cuh_u16} != {SYM_UNIFORM_16_MAG}")
        checked.append("sm120_monoid_common.cuh codec/Rademacher header parity")
    except (FileNotFoundError, ValueError) as exc:
        errors.append(str(exc))
    return AbiVerificationReport(not errors, tuple(checked), tuple(errors), (time.perf_counter() - t0) * 1000.0)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Canonical Cross-Language ABI Schema generator & verifier.")
    parser.add_argument("--generate", action="store_true"); parser.add_argument("--verify", action="store_true"); parser.add_argument("--repo-root", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.generate: generate_abi_headers(repo_root=args.repo_root)
    if args.verify or not args.generate:
        rep = verify_cross_language_abi(repo_root=args.repo_root)
        if not rep.ok:
            print("\n".join(rep.errors), file=sys.stderr); return 1
        print(f"ABI verification PASSED ({rep.elapsed_ms:.1f} ms): " + "; ".join(rep.checked_items))
    return 0


__all__ = sorted({
    *_EXPORTED_FLAT_NAMES,
    *[k for k in globals() if k.startswith(("MG_OP_", "MG_BUF_", "MG_DTYPE_", "MG_WIRE_", "MG_EW_", "MG_DRAFT_MASK_"))],
    "ALL_POD_STRUCT_SPECS", "ATOM_SPECS", "ATOM_SPEC_BY_NAME", "AbiVerificationReport", "AtomId", "AtomSpec", "BasisKind", "BitFieldLayout", "BitFieldSpec",
    "CANONICAL_CTYPES_MAP", "CODEC_DESC_LAYOUT", "CODEC_DESC_MAGIC", "CodecDescriptor", "DYADIC_LUT2_I8", "EDGE_BUFFER_ALIGN_BYTES", "FP4_E2M1_LUT", "FP4_E2M1_MAG", "FP4_E2M1_MID", "FP4_E2M1_PACKED_2X_U32", "FractionalRoPEGeometry",
    "SYM_UNIFORM_16", "SYM_UNIFORM_16_MAG", "SYM_UNIFORM_16_MID", "SYM_UNIFORM_4", "SYM_UNIFORM_4_MAG", "SYM_UNIFORM_4_MID", "LutKind", "MESH_HAD_I6_BLK_BYTES", "MESH_HAD_I6_BLK_ELEMS", "MESH_HAD_I6_BLKS_PAGE", "MESH_HAD_I8_BLK_BYTES",
    "RAD_SIGN_MASK64", "SPARSE_DTYPE_SPECS", "STREAM_LUT2_I8_DEFAULT", "walsh_row_mask64", "recover_walsh_row64",
    "MESH_HAD_I8_BLK_ELEMS", "MESH_HAD_I8_BLKS_PAGE", "MESH_PAGE_BYTES", "MESH_TILE_QUANTUM", "METAL_HEADER_STRUCT_SPECS",
    "WIRE_CODEC_PAGE_SPEC", "is_compressed_wire_codec", "resolve_wire_page_spec", "MG_OP_MACRO_DOMAINS", "MG_TILE_AWAIT_FOLD_DESC_SPEC", "MG_TILE_FLAG_AUX_WELFORD3",
    "MG_TILE_FLAG_SPIN_WAIT", "MG_TILE_PUBLISH_DESC_SPEC", "MatmulTileFactorization", "MgOpParityReport",
    "MgTileAwaitFoldDesc", "MgTilePublishDesc", "NON_FWHT_MONOID_OPS", "PodFieldSpec", "PodStructSpec",
    "ROPE_CODE_TO_LAYOUT", "ROPE_LAYOUT_CONTIGUOUS_NEOX", "ROPE_LAYOUT_INTERLEAVED", "ROPE_LAYOUT_PROPORTIONAL_NEOX",
    "ROPE_LAYOUT_TO_CODE", "SM120_CU_FUNC_FLAG_BIND_SLOTS", "SM120_CU_FUNC_FLAG_INDIRECT_GRID", "SM120_CU_FUNC_LAUNCH_DESC_SPEC", "SM120_CU_FUNC_MAX_PARAMS",
    "SM120_FA4_FN_TABLE_SPEC", "SM120_GRAPH_MAX_AUX_STREAMS", "SM120_GRAPH_NON_TILE_JOIN_BIT", "SM120_HEADER_STRUCT_SPECS",
    "SM120_NIC_RAIL_GRAPH_OP_DESC_SPEC", "SM120_NIC_RAIL_VC_PTRS_SPEC", "SM120_OP_DESC_SPEC",
    "SM120_TILE_AWAIT_FOLD_DESC_SPEC", "SM120_TILE_FLAGS_MASK", "SM120_TILE_FOLD_FLAGS_LAYOUT",
    "SM120_TILE_PUBLISH_DESC_SPEC", "SM120_TILE_PUBLISH_FLAGS_LAYOUT", "ScaleFmt", "Sm120CuFuncLaunchDesc",
    "Sm120Fa4FnTable", "Sm120GraphOpKind", "Sm120NicRailGraphOpDesc", "Sm120NicRailVcPtrs",
    "Sm120OpDesc", "Sm120TileAwaitFoldDesc", "Sm120TilePublishDesc", "SparseDtype", "TAIL_SCALE_ALIGN_BYTES",
    "TAIL_SCALE_BLOCK_ELEMS", "TileFlags", "TileIndexMode", "TileMonoidOp", "TileWireCodec", "align_up_bytes",
    "audit_mg_op_c_python_parity", "build_ctypes_structure", "emit_mg_op_enum_c_header", "emit_tail_scale_offset_c_expr",
    "fractional_rope_geometry", "generate_abi_headers", "is_tile_multiple", "keqv_bs46_slot_bytes", "keqv_had6_slot_bytes",
    "kv_half_bytes", "kv_half_data_bytes", "kv_half_scale_bytes", "kv_slot_bytes", "main", "normalize_rope_layout",
    "pack_sm120_tile_flags", "pack_sm120_tile_fold_op_flags", "pack_sm120_tile_publish_op_flags",
    "render_metal_tile_abi_check_h", "render_sm120_tile_abi_h", "require_tile_multiple", "resolve_tile_index_mode",
    "resolve_tile_monoid_op", "resolve_tile_wire_codec", "resolve_wire_codec_abi", "sanitize_sm120_tile_flags", "sw_had_slot_bytes",
    "tail_scale_offset_bytes", "tail_scaled_buffer_nbytes", "unpack_sm120_tile_fold_op_flags",
    "unpack_sm120_tile_publish_op_flags", "validate_positive_int", "verify_cross_language_abi", "wire_row_bytes",
})

if __name__ == "__main__":
    raise SystemExit(main())
