# SPDX-License-Identifier: Apache-2.0
"""Canonical Typed Contraction, Domain, & Online-Monoid Descriptors for MeshIR."""

from __future__ import annotations

from .operation_types import ActivationKind, DebiasScheme

from .codec_types import BufferDtype, ExecCodomain
from .abi_schema import AtomId, ATOM_SPEC_BY_NAME, MG_DTYPE_BF16, MG_DTYPE_F16, MG_DTYPE_F32

from dataclasses import dataclass, field, replace as _dc_replace
from enum import IntEnum
import math
from typing import Any, Optional, Sequence


class TensorAtom(IntEnum):
    """Canonical storage / literal-MMA atom within a uniform or mixed-stratum tensor."""

    BF16 = 0
    FP16 = 1
    FP8_E4M3 = 2
    INT8_SYM = 3
    INT4_SYM = 4
    NVFP4_E2M1 = 5
    FP32 = 6
    ZERO = 7
    STREAM_LUT_I8 = 8


@dataclass(frozen=True)
class AtomStorage:
    codomain: ExecCodomain
    buffer: BufferDtype
    bits: int
    mg_dtype: int | None = None


ATOM_STORAGE = {
    TensorAtom.BF16: AtomStorage(ExecCodomain.BF16, BufferDtype.BF16, 16, MG_DTYPE_BF16),
    TensorAtom.FP16: AtomStorage(ExecCodomain.F16, BufferDtype.F16, 16, MG_DTYPE_F16),
    TensorAtom.FP32: AtomStorage(ExecCodomain.F32, BufferDtype.F32, 32, MG_DTYPE_F32),
    TensorAtom.INT8_SYM: AtomStorage(ExecCodomain.I8, BufferDtype.I8, 8),
    TensorAtom.INT4_SYM: AtomStorage(ExecCodomain.I4, BufferDtype.U8, 4),
    TensorAtom.NVFP4_E2M1: AtomStorage(ExecCodomain.FP4, BufferDtype.U8, 4),
    TensorAtom.FP8_E4M3: AtomStorage(ExecCodomain.FP8, BufferDtype.FP8, 8),
    TensorAtom.STREAM_LUT_I8: AtomStorage(ExecCodomain.I8, BufferDtype.I8, 8),
    TensorAtom.ZERO: AtomStorage(ExecCodomain.ZERO, BufferDtype.U8, 0),
}
DENSE_ATOM = {s.mg_dtype: a for a, s in ATOM_STORAGE.items() if s.mg_dtype is not None}
CODOMAIN_TO_ATOM = {s.codomain: a for a, s in ATOM_STORAGE.items() if a != TensorAtom.STREAM_LUT_I8}
CODOMAIN_TO_ATOM[ExecCodomain.I6] = TensorAtom.INT8_SYM
_CODEC_CARRIER = {
    AtomId.FP16: TensorAtom.FP16, AtomId.BF16: TensorAtom.BF16, AtomId.FP32: TensorAtom.FP32,
    AtomId.INT2_SYM: TensorAtom.INT8_SYM, AtomId.INT6_SYM: TensorAtom.INT8_SYM,
    AtomId.INT8_SYM: TensorAtom.INT8_SYM, AtomId.INT4_SYM: TensorAtom.INT4_SYM,
    AtomId.INT4_ASYM_ZP: TensorAtom.INT4_SYM, AtomId.FP4_E2M1: TensorAtom.NVFP4_E2M1,
    AtomId.LUT4_16: TensorAtom.INT4_SYM, AtomId.RVQ_27B: TensorAtom.INT4_SYM,
    AtomId.FP8_E4M3: TensorAtom.FP8_E4M3, AtomId.ZERO: TensorAtom.ZERO,
    AtomId.STREAM_LUT_I8: TensorAtom.STREAM_LUT_I8,
}


def codec_carrier(leaf) -> tuple[TensorAtom, int]:
    """Execution carrier and scale group of a physical leaf. The codec owns the payload."""
    from .codec_algebra import CodecAtom, INT8_SCALE_LAYOUTS, MixedRadixPack, OzakiCrtCode, StreamLutCode

    if isinstance(leaf, CodecAtom):
        spec = ATOM_SPEC_BY_NAME[leaf.kind.value]
        group = spec.scale_group if leaf.scale_fmt is None else INT8_SCALE_LAYOUTS[leaf.scale_fmt][0]
        return _CODEC_CARRIER[spec.atom_id], group
    if isinstance(leaf, StreamLutCode):
        if leaf.codebook_codomain == ExecCodomain.I8:
            return TensorAtom.STREAM_LUT_I8, ATOM_SPEC_BY_NAME["stream_lut_i8"].scale_group
        return CODOMAIN_TO_ATOM[leaf.codebook_codomain], 0
    if isinstance(leaf, (MixedRadixPack, OzakiCrtCode)):
        return TensorAtom.INT8_SYM, -1
    raise TypeError(f"No tensor carrier for {leaf!r}")


_MMA_FLAVOR_TABLE: dict[tuple[TensorAtom, TensorAtom], str] = {
    (TensorAtom.FP16, TensorAtom.FP16): "16@16_f16",
    (TensorAtom.BF16, TensorAtom.BF16): "16@16_bf16",
    (TensorAtom.FP8_E4M3, TensorAtom.FP8_E4M3): "8@8_fp8",
    (TensorAtom.INT8_SYM, TensorAtom.INT8_SYM): "8@8_i8",
    (TensorAtom.INT8_SYM, TensorAtom.INT4_SYM): "8@4_i8i4",
    (TensorAtom.INT4_SYM, TensorAtom.INT4_SYM): "4@4_i4",
    (TensorAtom.NVFP4_E2M1, TensorAtom.NVFP4_E2M1): "4@4_nvfp4",
}


def validate_library_compute_atom(atom: Any) -> TensorAtom:
    """Resolve a canonical library compute atom."""
    if isinstance(atom, TensorAtom):
        return atom
    if (isinstance(atom, str) and atom.strip().lower() in ("fp16", "float16", "half", "f16")) or (isinstance(atom, int) and atom == 1):
        return TensorAtom.FP16
    return TensorAtom(atom)


def row_major_strides(shape: Sequence[int]) -> tuple[int, ...]:
    if not shape:
        return ()
    strides, acc = [1] * len(shape), 1
    for i in range(len(shape) - 1, -1, -1):
        strides[i] = acc
        acc *= int(shape[i])
    return tuple(strides)


@dataclass(frozen=True)
class StratumSpec:
    """One codec/scale stratum inside a logical tensor (BlockSplit / mixed-stratum)."""

    col_start: int
    col_extent: int
    atom: TensorAtom = TensorAtom.STREAM_LUT_I8
    scale_group: int = -1  # 0=unscaled, -1=per-row f32, 16=nvfp4 blk16, 32=blk32, 64=blk64
    basis: str = "fwht64"  # "id" or "fwht64"
    buf_slot: int = 0
    scale_slot: int = -1
    codec_expr: Any = None


@dataclass(frozen=True)
class MixedTensorDomain:
    """Universal tensor domain covering uniform BF16/FP8/INT8/INT4/NVFP4 and mixed strata."""

    strata: tuple[StratumSpec, ...] = field(default_factory=tuple)
    perm_indices: tuple[int, ...] = ()
    k_raw: int = 0

    @staticmethod
    def uniform(
        extent: int, atom: TensorAtom = TensorAtom.STREAM_LUT_I8, *,
        scale_group: int = 0, basis: str = "id", buf_slot: int = 0, scale_slot: int = -1,
        perm_indices: tuple[int, ...] = (), k_raw: int = 0, codec_expr: Any = None,
    ) -> MixedTensorDomain:
        ext = int(extent)
        return MixedTensorDomain(
            strata=(StratumSpec(0, ext, atom, int(scale_group), basis, int(buf_slot), int(scale_slot), codec_expr),),
            perm_indices=tuple(int(i) for i in perm_indices), k_raw=int(k_raw) if k_raw > 0 else ext,
        )

    @property
    def k_pad(self) -> int: return sum(int(s.col_extent) for s in self.strata)
    @property
    def effective_k_raw(self) -> int: return int(self.k_raw) if self.k_raw > 0 else self.k_pad
    @property
    def has_perm(self) -> bool: return bool(self.perm_indices)
    @property
    def is_uniform(self) -> bool: return len(self.strata) <= 1
    @property
    def is_uniform_bf16(self) -> bool: return len(self.strata) == 1 and self.strata[0].atom == TensorAtom.BF16
    @property
    def primary_atom(self) -> TensorAtom: return self.strata[0].atom if self.strata else TensorAtom.STREAM_LUT_I8

    def mma_flavor(self, other: MixedTensorDomain) -> str:
        if not self.is_uniform or not other.is_uniform:
            return "mixed_strata"
        a, b = self.primary_atom, other.primary_atom
        if a == TensorAtom.ZERO or b == TensorAtom.ZERO:
            return "zero_elided"
        if a == TensorAtom.STREAM_LUT_I8 or b == TensorAtom.STREAM_LUT_I8:
            return "2@4_lut_i8_nax"
        return _MMA_FLAVOR_TABLE.get((a, b), f"mixed_{a.name.lower()}_{b.name.lower()}")

    def to_codec_expr(self) -> Any:
        """Convert this domain losslessly into a canonical ``CodecExpr``."""
        from .codec_algebra import (
            ATOM_FP4_E2M1, ATOM_FP8_E4M3, ATOM_FP32, ATOM_FP16, ATOM_INT4, ATOM_INT8,
            ATOM_WIRE_BF16, ATOM_ZERO, RAD_FWHT64_BASIS,
            BlockSplitSum, BlockStratum, CodecExpr, OrthoWrap, StreamLutCode,
        )

        atom_map: dict[TensorAtom, CodecExpr] = {
            TensorAtom.FP16: ATOM_FP16, TensorAtom.BF16: ATOM_WIRE_BF16, TensorAtom.FP8_E4M3: ATOM_FP8_E4M3,
            TensorAtom.INT8_SYM: ATOM_INT8, TensorAtom.INT4_SYM: ATOM_INT4,
            TensorAtom.NVFP4_E2M1: ATOM_FP4_E2M1, TensorAtom.FP32: ATOM_FP32,
            TensorAtom.ZERO: ATOM_ZERO, TensorAtom.STREAM_LUT_I8: StreamLutCode(bits_per_index=2, codebook_codomain=ExecCodomain.I8),
        }
        def s_expr(s: StratumSpec) -> CodecExpr:
            if s.codec_expr is not None: return s.codec_expr
            if s.atom not in atom_map:
                raise ValueError(f"MixedTensorDomain.to_codec_expr: unmapped TensorAtom {s.atom!r}")
            base = atom_map[s.atom]
            return OrthoWrap(RAD_FWHT64_BASIS, base) if s.basis == "fwht64" else base
        if not self.strata:
            raise ValueError("MixedTensorDomain.to_codec_expr requires at least one stratum")
        if len(self.strata) == 1 and not self.perm_indices:
            return s_expr(self.strata[0])
        return BlockSplitSum(
            strata=tuple(BlockStratum(f"s{i}", int(s.col_extent), s_expr(s)) for i, s in enumerate(self.strata)),
            perm_indices=self.perm_indices, k_total=self.k_pad,
        )

    @classmethod
    def from_codec_expr(cls, expr: Any, k_total: int) -> MixedTensorDomain:
        """Project any ``CodecExpr`` losslessly into ``MixedTensorDomain``."""
        from .codec_algebra import BlockSplitSum, primary_codec_leaf, resolve_k_axis_block_split_strata

        def _unwrap(e: Any) -> tuple[TensorAtom, int, str]:
            return (*codec_carrier(primary_codec_leaf(e)), "fwht64" if e.has_hadamard_basis else "id")

        if isinstance(expr, BlockSplitSum):
            specs, col = [], 0
            intervals = resolve_k_axis_block_split_strata(expr, k_total)
            widths = ((length, codec) for _, length, codec in intervals) if intervals is not None else ((s.width, s.codec) for s in expr.strata if s.width > 0)
            for idx, (width, codec) in enumerate(widths):
                at, sg, bas = _unwrap(codec)
                specs.append(StratumSpec(col, width, at, sg, bas, buf_slot=idx, scale_slot=2 if idx > 0 else -1, codec_expr=codec))
                col += width
            return cls(tuple(specs), perm_indices=tuple(int(i) for i in expr.perm_indices), k_raw=int(k_total))
        at, sg, bas = _unwrap(expr)
        return cls.uniform(int(k_total), at, scale_group=sg, basis=bas, codec_expr=expr)


@dataclass(frozen=True)
class EpilogueSpec:
    """Composable elementwise epilogue fused directly into cooperative-tensor store."""
    def __post_init__(self) -> None:
        object.__setattr__(self, "act", ActivationKind(self.act))
        object.__setattr__(self, "debias_scheme", DebiasScheme(self.debias_scheme))


    scale: float = 1.0
    accum_out: bool = False
    softcap: float = 0.0
    act: ActivationKind = ActivationKind.NONE  # "", "silu", "gelu", "relu", "tanh"
    sym_upper_mirror: bool = False
    accum_src: Optional[str] = None
    scale_a: float = 1.0
    scale_b: float = 0.0
    debias_scheme: DebiasScheme = DebiasScheme.NONE
    expr: Any = None

    @property
    def is_identity(self) -> bool:
        return (
            self.scale == 1.0 and not self.accum_out and self.softcap == 0.0 and self.act == ActivationKind.NONE
            and not self.sym_upper_mirror and self.accum_src is None
            and self.scale_a == 1.0 and self.scale_b == 0.0 and self.debias_scheme == DebiasScheme.NONE
            and self.expr is None
        )

    def tag(self) -> str:
        parts = [p for cond, p in (
            (self.accum_out, "acc"),
            (self.sym_upper_mirror, "sym"),
            (self.scale != 1.0, f"sc{abs(hash(round(self.scale, 6))) % 100000}"),
            (self.scale_a != 1.0 or self.scale_b != 0.0, f"ab{abs(hash((round(self.scale_a, 6), round(self.scale_b, 6)))) % 100000}"),
            (self.softcap != 0.0, f"cap{abs(hash(round(self.softcap, 6))) % 100000}"),
            (bool(self.act), self.act),
            (self.expr is not None, f"se{abs(hash(repr(self.expr))) % 100000}"),
            (self.debias_scheme != DebiasScheme.NONE, self.debias_scheme),
        ) if cond]
        return "_".join(parts) if parts else "id"


@dataclass(frozen=True)
class TensorContract:
    """Strided batched 2D contraction ``O[b, m, n] = scale_a * A[b, m, k] @ B[b, k, n] + scale_b * C``."""

    a_shape: tuple[int, ...]
    b_shape: tuple[int, ...]
    out_shape: tuple[int, ...]
    batch_dims: tuple[int, ...]
    batch_strides_a: tuple[int, ...]
    batch_strides_b: tuple[int, ...]
    batch_strides_o: tuple[int, ...]
    M: int
    N: int
    K: int
    stride_a_m: int
    stride_a_k: int
    stride_b_k: int
    stride_b_n: int
    stride_o_m: int
    stride_o_n: int
    trans_a: bool
    trans_b: bool
    m_dims: tuple[int, ...] = ()
    m_strides_a: tuple[int, ...] = ()
    m_strides_o: tuple[int, ...] = ()
    epilogue: EpilogueSpec = field(default_factory=EpilogueSpec)
    a_domain: Optional[MixedTensorDomain] = None
    b_domain: Optional[MixedTensorDomain] = None
    compute_atom: TensorAtom = TensorAtom.BF16

    @property
    def sym_upper_mirror(self) -> bool: return self.epilogue.sym_upper_mirror
    @property
    def accum_src(self) -> Optional[str]: return self.epilogue.accum_src
    @property
    def scale_a(self) -> float: return self.epilogue.scale_a
    @property
    def scale_b(self) -> float: return self.epilogue.scale_b
    @property
    def debias_scheme(self) -> str: return self.epilogue.debias_scheme

    @property
    def total_batch(self) -> int: return math.prod(self.batch_dims) if self.batch_dims else 1
    @property
    def flops(self) -> int:
        base = 2 * self.total_batch * self.M * self.N * self.K
        return base // 2 if self.sym_upper_mirror else base

    @classmethod
    def from_matmul(
        cls, a_shape: Sequence[int], b_shape: Sequence[int], *,
        a_strides: Optional[Sequence[int]] = None, b_strides: Optional[Sequence[int]] = None,
        trans_a: bool = False, trans_b: bool = False, epilogue: Optional[EpilogueSpec] = None,
        a_domain: Optional[MixedTensorDomain] = None, b_domain: Optional[MixedTensorDomain] = None,
    ) -> TensorContract:
        sh_a, sh_b = tuple(int(x) for x in a_shape), tuple(int(x) for x in b_shape)
        if len(sh_a) < 2 or len(sh_b) < 2:
            raise ValueError(f"TensorContract.from_matmul requires rank >= 2, got {sh_a} x {sh_b}")
        st_a = tuple(int(x) for x in a_strides) if a_strides is not None else row_major_strides(sh_a)
        st_b = tuple(int(x) for x in b_strides) if b_strides is not None else row_major_strides(sh_b)
        k_a, m_dim, s_ak, s_am = (sh_a[-2], sh_a[-1], st_a[-2], st_a[-1]) if trans_a else (sh_a[-1], sh_a[-2], st_a[-1], st_a[-2])
        n_dim, k_b, s_bn, s_bk = (sh_b[-2], sh_b[-1], st_b[-2], st_b[-1]) if trans_b else (sh_b[-1], sh_b[-2], st_b[-1], st_b[-2])
        if k_a != k_b:
            raise ValueError(f"Matmul K mismatch: A={sh_a} (K={k_a}) vs B={sh_b} (K={k_b})")

        ba_sh, ba_st, bb_sh, bb_st = sh_a[:-2], st_a[:-2], sh_b[:-2], st_b[:-2]
        nb = max(len(ba_sh), len(bb_sh))
        pa_sh, pa_st = (1,) * (nb - len(ba_sh)) + ba_sh, (0,) * (nb - len(ba_st)) + ba_st
        pb_sh, pb_st = (1,) * (nb - len(bb_sh)) + bb_sh, (0,) * (nb - len(bb_st)) + bb_st
        b_dims, b_st_a, b_st_b = [], [], []
        for da, sa_i, db, sb_i in zip(pa_sh, pa_st, pb_sh, pb_st):
            if da != db and da != 1 and db != 1:
                raise ValueError(f"Incompatible batch dims {ba_sh} vs {bb_sh}")
            b_dims.append(max(da, db))
            b_st_a.append(sa_i if da > 1 else 0)
            b_st_b.append(sb_i if db > 1 else 0)

        out_shape = tuple(b_dims) + (m_dim, n_dim)
        out_st = row_major_strides(out_shape)
        eff_ta = (s_am == 1 and s_ak != 1) if (m_dim > 1 and k_a > 1) else False
        eff_tb = (s_bk == 1 and s_bn != 1) if (n_dim > 1 and k_b > 1) else (s_bk <= s_bn)
        ep = epilogue or EpilogueSpec()
        sam, som = (s_am if m_dim > 1 else k_a), (out_st[-2] if m_dim > 1 else n_dim)
        return cls(
            sh_a, sh_b, out_shape, tuple(b_dims), tuple(b_st_a), tuple(b_st_b), out_st[:-2],
            m_dim, n_dim, k_a, sam, s_ak if k_a > 1 else 1, s_bk if k_b > 1 else 1, s_bn if n_dim > 1 else k_b,
            som, out_st[-1] if n_dim > 1 else 1, eff_ta, eff_tb, (m_dim,), (sam,), (som,),
            ep, a_domain, b_domain,
        )


@dataclass(frozen=True)
class StreamingSoftmaxSchedule:
    """Unified FlashAttention IR schedule lowered to Apple AIR and SM120 SASS."""

    bq: int = 64
    bkv: int = 64
    full_dv_resident: bool = True
    use_exp2: bool = True
    split_causal_loops: bool = True
    conditional_rescale: bool = True
    rescale_threshold: float = 0.0
    reverse_causal_grid: bool = True
    pipeline_stages: int = 2
    num_warps: int = 4
    q_domain: Optional[MixedTensorDomain] = None
    k_domain: Optional[MixedTensorDomain] = None
    v_domain: Optional[MixedTensorDomain] = None
    p_quant_atom: TensorAtom = TensorAtom.BF16
    split_kv: int = 1
    swizzle_bits: int = 3
    tile_program: Any = None

    @property
    def log2e(self) -> float:
        return 1.4426950408889634


@dataclass(frozen=True)
class IndexGatherSpec:
    """Indexed KV-pool gather + local self-KV topology for StreamingSoftmaxContract."""

    ctx_idx_name: str = "ctx_idx"
    ctx_valid_name: str = "ctx_valid"
    ctx_len: int = 0
    kv_head_stride: int = 0
    topology: str = "parallel"
    block_size: int = 1
    sub_block_size: int = 1
    has_self_kv: bool = True
    far_bias_mode: int = 0
    k_base: int = 0

    def paged_extents(self, kv_len: int, q_len: int) -> tuple[int, int]:
        context = self.ctx_len or kv_len
        return context, context + (min(q_len, max(0, kv_len - context)) if self.has_self_kv else 0)

    @property
    def topology_id(self) -> int:
        tbl = {"parallel": 0, "causal": 1, "block_recurrent": 2}
        t = self.topology.strip().lower()
        if t not in tbl:
            raise ValueError(f"Unsupported IndexGatherSpec topology: {self.topology!r}")
        return tbl[t]


@dataclass(frozen=True)
class StreamingSoftmaxContract:
    """Fused online-monoid streaming contraction chain ``C1(Q, K) -> softmax -> C2(P, V)``."""

    batch_dims: tuple[int, ...]
    batch_strides_q: tuple[int, ...]
    batch_strides_k: tuple[int, ...]
    batch_strides_v: tuple[int, ...]
    batch_strides_o: tuple[int, ...]
    Q_len: int
    KV_len: int
    D_k: int
    D_v: int
    stride_q_m: int
    stride_q_d: int
    stride_k_l: int
    stride_k_d: int
    stride_v_l: int
    stride_v_d: int
    stride_o_m: int
    stride_o_d: int
    scale: float = 1.0
    softcap: float = 0.0
    causal: bool = False
    causal_diag: int = 1
    window_size: int = 0
    save_lse: bool = False
    q_domain: Optional[MixedTensorDomain] = None
    k_domain: Optional[MixedTensorDomain] = None
    v_domain: Optional[MixedTensorDomain] = None
    schedule: Optional[StreamingSoftmaxSchedule] = None
    index_gather: Optional[IndexGatherSpec] = None
    adjoint_scatter: bool = False

    @property
    def total_batch(self) -> int: return math.prod(self.batch_dims) if self.batch_dims else 1
    @property
    def flops(self) -> int:
        base = 2 * self.total_batch * self.Q_len * self.KV_len * (self.D_k + self.D_v)
        return base // 2 if (self.causal and self.Q_len == self.KV_len) else base
