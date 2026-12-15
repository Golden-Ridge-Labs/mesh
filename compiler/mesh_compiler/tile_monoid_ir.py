# SPDX-License-Identifier: Apache-2.0
"""Unified Typed Tile-Monoid IR: Algebra, Multi-Stratum Elaboration, & Multi-ISA Pareto Solver."""

from __future__ import annotations

from .node_annotations import ADPhase, NodeAnnotations, RopeSpec, SplitStage
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from .scheduled_tile_ir import StreamingSoftmaxWorkspace
    from .tile_morphism_ir import CtaTraversalSpec

from .operation_types import GainMode, IndirectDirection, TokenOp, GuardKind, PointwiseKind

from .operation_types import CollectiveAlgebra, ActivationKind, ScalarUnaryOp

from .codec_types import ScaleGranularity, ExecCodomain, ExecutionMode, StratumKind

from dataclasses import dataclass, field, replace
from enum import Enum
from functools import lru_cache
import math
from typing import Any, Callable, Mapping, Protocol, Sequence

from .abi_schema import align_up_bytes
from .algebra import (
    AFFINE_SCAN_COMBINE_IR, ALG_C0_COMM, ALG_C1_LIFTED, ALG_C2_INTERVAL,
    GUMBEL_MAX_COMBINE_IR, MATRIX_SCAN_COMBINE_IR, ONLINE_LSE_COMBINE_IR,
    ONLINE_SOFTMAX_COMBINE_IR, OVERWRITE_COMBINE_IR, PURE_MONOIDS,
    RMS_SQ_SUM_COMBINE_IR, SUM_COMBINE_IR, WELFORD_COMBINE_IR,
    PureMonoid, monoid_of_combine, ContractOp, FrameCastOp, IndexMapOp, MonoidCombineIR, PointwiseOp,
    RowFoldOp, ScalarExpr, ScanOp, Stream2COp, TileOp, TransferOp, builtin_combine_ir,
    classify_monoid_algebra, scalar_expr_from_op, scalar_expr_op_counts, scalar_expr_unary_activation,
)
from .basis_gauge_types import (
    IndirectMode, MonoidKind, ScanDirection, parse_indirect_mode,
    parse_monoid_kind, parse_scan_direction, parse_tile_monoid_metadata,
)
from .contract_ir import (
    ATOM_STORAGE, CODOMAIN_TO_ATOM,
    IndexGatherSpec, MixedTensorDomain, StratumSpec, StreamingSoftmaxContract, TensorAtom,
    TensorContract, row_major_strides, validate_library_compute_atom,
)
from .fabric_flow_ir import (
    AliasSlice, AsyncOp, ClusterCollectiveSpec, CollectiveOp, CollectiveStageToken,
    InterconnectFabric, InterconnectLink, LinearTypestateError, OrthoTransformKind, Placement,
    RowOpKind, StratumPackKind, SyncDomain, TB5_MESH0_RDMA_LINK, TileOpExpr, TileStageToken,
    TileTransferEdge, TransferMechanism, adjoint_tile_transfer_edge,
    ir_ortho, ir_pack, ir_row_op, ir_source,
    verify_disjoint_aliases, verify_linear_collective_tokens, verify_linear_tokens,
)
from .hardware_model import (
    CODOMAIN_TO_HW_OPERAND as _CODOMAIN_TO_HW_OPERAND,
    air_cache, derive_active_die_bw, grid_wave_utilization,
    ComputeUnitArch, HwOperand, InterDieSyncContract, M5_MAX_NODE, M5_ULTRA_NODE, MmaUnitSpec,
    NODE_REGISTRY, NodeArch, RTX_5090_NODE, air_capability_for_node, get_node_arch, isa_engine_id, solve_inter_die_overlap,
)

# 1. Core Types: Uniformity, LayoutMorphism, Tile Algebra, TensorType, Monoid

class Uniformity(str, Enum): UNIFORM = "uniform"; LANE = "lane"
class FpContract(str, Enum): FMA_FUSED = "fma_fused"; IEEE_RN = "ieee_rn"
class TileRegion(str, Enum): EMPTY = "empty"; INTERIOR = "interior"; BOUNDARY = "boundary"

def _cancel_adjacent_swizzles(stages: Sequence[tuple[int, int, int]]) -> tuple[tuple[int, int, int], ...]:
    """Cancel adjacent identical disjoint-bitfield GF(2)^k XOR involutions."""
    stack: list[tuple[int, int, int]] = []
    for sb, sbase, sshift in stages:
        if sb <= 0:
            continue
        cur = (int(sb), int(sbase), int(sshift))
        disjoint = (cur[1] + cur[0] <= cur[2]) or (cur[2] + cur[0] <= cur[1])
        if stack and disjoint and stack[-1] == cur:
            stack.pop()
        else:
            stack.append(cur)
    return tuple(stack)


def layout_strides_2d(
    layout: Any,
    *,
    def_sr: int,
    def_sc: int = 1,
) -> tuple[int, int, int]:
    """Extract ``(row_stride, col_stride, offset_elems)`` from a ``LayoutMorphism`` (or defaults)."""
    if layout is None or not hasattr(layout, "strides") or len(layout.strides) < 2:
        return (int(def_sr), int(def_sc), 0)
    eb = max(1, int(getattr(layout, "elem_bytes", 2)))
    off_el = int(getattr(layout, "offset_bytes", 0)) // eb
    return (int(layout.strides[-2]), int(layout.strides[-1]), off_el)


@dataclass(frozen=True)
class LayoutMorphism:
    """Affine + composable bijective GF(2)^k SRAM XOR-swizzle morphism: Coord -> byte offset."""
    shape: tuple[int, ...]; strides: tuple[int, ...]; elem_bytes: int = 2
    swizzle_bits: int = 0; swizzle_base: int = 4; swizzle_shift: int = 7; offset_bytes: int = 0
    swizzle_stages: tuple[tuple[int, int, int], ...] = ()
    composed_pair: tuple[LayoutMorphism, LayoutMorphism] | None = None

    @property
    def effective_swizzle_stages(self) -> tuple[tuple[int, int, int], ...]:
        if self.swizzle_stages:
            return self.swizzle_stages
        return ((int(self.swizzle_bits), int(self.swizzle_base), int(self.swizzle_shift)),) if int(self.swizzle_bits) > 0 else ()

    def linear_byte_offset(self, coord: Sequence[int]) -> int:
        return int(self.offset_bytes) + sum(int(c) * int(s) for c, s in zip(coord, self.strides)) * int(self.elem_bytes)

    @property
    def footprint_elements(self) -> int:
        """Upper bound on elements read after composing broadcasts and slices."""
        if self.composed_pair is not None:
            return min(lm.footprint_elements for lm in self.composed_pair)
        return math.prod(d if stride else min(1, d) for d, stride in zip(self.shape, self.strides))

    def affine_element_index(self, flat: str, emit: Callable[[str, str, str], str]) -> str:
        """Pull a flat logical index back to an element in this view."""
        if 0 in self.shape:
            return "0"
        if self.composed_pair is not None:
            inner, outer = self.composed_pair
            return inner.affine_element_index(outer.affine_element_index(flat, emit), emit)
        if self.is_linearly_contiguous():
            base = self.offset_bytes // self.elem_bytes
            return emit("add", flat, str(base)) if base else flat
        idx = str(self.offset_bytes // self.elem_bytes)
        for extent, divisor, stride in zip(self.shape, row_major_strides(self.shape), self.strides):
            if not stride or extent == 1:
                continue
            quotient = emit("udiv", flat, str(divisor)) if divisor != 1 else flat
            coord = emit("urem", quotient, str(extent))
            term = emit("mul", coord, str(stride)) if stride != 1 else coord
            idx = emit("add", idx, term) if idx != "0" else term
        return idx

    def swizzle_byte_offset(self, byte_offset: int) -> int:
        val = int(byte_offset)
        for sb, sbase, sshift in self.effective_swizzle_stages:
            if sb > 0:
                val = val ^ (((val >> sshift) & ((1 << sb) - 1)) << sbase)
        return val

    def physical_byte_offset(self, coord: Sequence[int]) -> int:
        if self.composed_pair is not None:
            inner, outer = self.composed_pair
            o_bytes = outer.physical_byte_offset(coord)
            oeb = max(1, int(outer.elem_bytes))
            if o_bytes % oeb != 0:
                raise ValueError(f"Non-aligned composed byte offset {o_bytes} for elem_bytes={oeb}")
            flat = o_bytes // oeb
            inner_sh = tuple(max(1, int(d)) for d in inner.shape)
            rem, ic = int(flat), [0] * len(inner_sh)
            for i in range(len(inner_sh) - 1, 0, -1):
                ic[i], rem = rem % inner_sh[i], rem // inner_sh[i]
            if inner_sh:
                ic[0] = rem
            return inner.physical_byte_offset(tuple(ic))
        return self.swizzle_byte_offset(self.linear_byte_offset(coord))

    def transpose(self, perm: Sequence[int] | None = None) -> LayoutMorphism:
        r = len(self.shape); p = tuple(range(r - 1, -1, -1)) if perm is None else tuple(int(i) for i in perm)
        if len(p) != r or sorted(p) != list(range(r)): raise ValueError(f"Invalid transpose permutation {perm!r} for rank {r}")
        return replace(self, shape=tuple(self.shape[i] for i in p), strides=tuple(self.strides[i] for i in p))

    def subtile(self, starts: Sequence[int], shape: Sequence[int]) -> LayoutMorphism:
        if len(starts) != len(self.shape) or len(shape) != len(self.shape): raise ValueError(f"subtile rank mismatch for rank {len(self.shape)}")
        delta, ns = 0, []
        for dim, st, sr, ext in zip(self.shape, starts, self.strides, shape):
            si, ei = int(st), int(ext)
            if si < 0 or ei < 0 or (dim > 0 and si + ei > dim): raise ValueError(f"subtile [{si}, {si + ei}) invalid for dim {dim}")
            delta += si * int(sr); ns.append(ei)
        return replace(self, shape=tuple(ns), offset_bytes=int(self.offset_bytes) + delta * int(self.elem_bytes))

    def broadcast(self, axis: int, size: int) -> LayoutMorphism:
        sz, r, ax = int(size), len(self.shape), int(axis)
        ax = ax + r + 1 if ax < 0 else ax
        if sz < 1 or ax < 0 or ax > r: raise ValueError(f"Invalid broadcast(axis={axis}, size={size}) for rank {r}")
        ns, nst = list(self.shape), list(self.strides)
        if ax < r and int(ns[ax]) == 1: ns[ax], nst[ax] = sz, 0
        else: ns.insert(ax, sz); nst.insert(ax, 0)
        return replace(self, shape=tuple(ns), strides=tuple(nst))

    def with_swizzle(self, swizzle_bits: int, swizzle_base: int = 4, swizzle_shift: int = 7) -> LayoutMorphism:
        sb, sbase, sshift = int(swizzle_bits), int(swizzle_base), int(swizzle_shift)
        if sb < 0 or sbase < 0 or sshift < 0: raise ValueError(f"Swizzle parameters must be non-negative: {(sb, sbase, sshift)}")
        return replace(self, swizzle_bits=sb, swizzle_base=sbase, swizzle_shift=sshift, swizzle_stages=())

    def compose(self, outer: LayoutMorphism) -> LayoutMorphism:
        eb, oeb = max(1, int(self.elem_bytes)), max(1, int(outer.elem_bytes))
        if int(outer.offset_bytes) % oeb != 0: raise ValueError(f"outer.offset_bytes ({outer.offset_bytes}) not divisible by {oeb}")
        inner_commutes = (
            self.composed_pair is None
            and outer.composed_pair is None
            and (
                not outer.effective_swizzle_stages
                or (int(self.offset_bytes) == 0 and eb == oeb and self.is_linearly_contiguous())
            )
        )
        if not inner_commutes:
            return LayoutMorphism(tuple(int(d) for d in outer.shape), tuple(int(s) for s in outer.strides), eb, 0, 4, 7, 0, (), (self, outer))
        off0, inner_sh = int(outer.offset_bytes) // oeb, tuple(max(1, int(d)) for d in self.shape)
        def _unravel(flat: int) -> tuple[int, ...]:
            rem, c = int(flat), [0] * len(inner_sh)
            for i in range(len(inner_sh) - 1, 0, -1): c[i], rem = rem % inner_sh[i], rem // inner_sh[i]
            if inner_sh: c[0] = rem
            return tuple(c)
        base_b, nst = self.linear_byte_offset(_unravel(off0)), []
        for ext_i, st_i in zip(outer.shape, outer.strides):
            ext, st = int(ext_i), int(st_i)
            if ext <= 1 or st == 0: nst.append(0); continue
            delta = self.linear_byte_offset(_unravel(off0 + st)) - base_b
            if delta % eb != 0 or (ext > 2 and any(self.linear_byte_offset(_unravel(off0 + p * st)) != base_b + p * delta for p in (ext - 1, ext // 2))):
                return LayoutMorphism(tuple(int(d) for d in outer.shape), tuple(int(s) for s in outer.strides), eb, 0, 4, 7, 0, (), (self, outer))
            nst.append(delta // eb)
        # For non-contiguous inner strides, verify exactness across all coordinates (<= 4096)
        # or fall back to composed_pair so interior unravel carries are never mispredicted.
        if not self.is_linearly_contiguous():
            n_pts = int(math.prod(max(1, int(d)) for d in outer.shape)) if outer.shape else 1
            if n_pts > 4096:
                return LayoutMorphism(tuple(int(d) for d in outer.shape), tuple(int(s) for s in outer.strides), eb, 0, 4, 7, 0, (), (self, outer))
            pts: list[tuple[int, ...]] = [()]
            for d in outer.shape:
                pts = [(*p, i) for p in pts for i in range(max(1, int(d)))]
            for c in pts:
                o_flat = off0 + sum(ci * int(si) for ci, si in zip(c, outer.strides))
                aff_b = base_b + sum(ci * int(ns) * eb for ci, ns in zip(c, nst))
                if self.linear_byte_offset(_unravel(o_flat)) != aff_b:
                    return LayoutMorphism(tuple(int(d) for d in outer.shape), tuple(int(s) for s in outer.strides), eb, 0, 4, 7, 0, (), (self, outer))
        comb_stages = _cancel_adjacent_swizzles((*outer.effective_swizzle_stages, *self.effective_swizzle_stages))
        if not comb_stages:
            return LayoutMorphism(tuple(int(d) for d in outer.shape), tuple(nst), eb, 0, 4, 7, base_b, ())
        if len(comb_stages) == 1:
            sb0, sbase0, sshift0 = comb_stages[0]
            return LayoutMorphism(tuple(int(d) for d in outer.shape), tuple(nst), eb, sb0, sbase0, sshift0, base_b, ())
        sb0, sbase0, sshift0 = comb_stages[0]
        return LayoutMorphism(tuple(int(d) for d in outer.shape), tuple(nst), eb, sb0, sbase0, sshift0, base_b, comb_stages)

    def is_linearly_contiguous(self) -> bool:
        exp = 1
        for dim, st in zip(reversed(self.shape), reversed(self.strides)):
            if int(dim) > 1:
                if int(st) != exp: return False
                exp *= int(dim)
        return True

    def is_zero_copy_contiguous(self) -> bool:
        if self.composed_pair is not None or self.effective_swizzle_stages: return False
        return self.is_linearly_contiguous()

    def emit_swizzle_expr(self, byte_off_var: str, lang: str = "cuda", *, int_ty: str = "i32", out_var: str | None = None) -> str:
        t = lang.strip().lower()
        if t not in ("cuda", "msl", "air"): raise ValueError(f"Unsupported swizzle lang {lang!r}")
        stages = self.effective_swizzle_stages
        if t in ("cuda", "msl"):
            expr = str(byte_off_var)
            for sb, sbase, sshift in stages:
                mask = (1 << sb) - 1
                expr = f"(({expr}) ^ (((({expr}) >> {sshift}) & {mask}) << {sbase}))"
            return expr
        var = byte_off_var if byte_off_var.startswith("%") else f"%{byte_off_var}"; stem = var.lstrip("%")
        dst = out_var if (out_var and out_var.startswith("%")) else (f"%{out_var}" if out_var else f"%{stem}_swz")
        if not stages: return f"  {dst} = add {int_ty} {var}, 0"
        lines: list[str] = []
        cur = var
        for idx, (sb, sbase, sshift) in enumerate(stages):
            mask = (1 << sb) - 1
            nxt = dst if idx == len(stages) - 1 else f"%{stem}_swz_{idx}"
            lines.append(
                f"  %{stem}_swz_{idx}_shr = lshr {int_ty} {cur}, {sshift}\n"
                f"  %{stem}_swz_{idx}_msk = and {int_ty} %{stem}_swz_{idx}_shr, {mask}\n"
                f"  %{stem}_swz_{idx}_shl = shl {int_ty} %{stem}_swz_{idx}_msk, {sbase}\n"
                f"  {nxt} = xor {int_ty} {cur}, %{stem}_swz_{idx}_shl"
            )
            cur = nxt
        return "\n".join(lines)

    def bank_conflict_degree(self, sram_banks: int, bank_width_bytes: int, group_coords: Sequence[Sequence[int]]) -> int:
        if sram_banks <= 0 or bank_width_bytes <= 0 or not group_coords: return 1
        bw: dict[int, set[int]] = {}
        for c in group_coords: w = self.physical_byte_offset(c) // bank_width_bytes; bw.setdefault(w % sram_banks, set()).add(w)
        return max((len(ws) for ws in bw.values()), default=1)

@dataclass(frozen=True)
class HardwareTileAlgebra:
    target: str; mma_m: int; mma_n: int; mma_k_bf16: int; mma_k_fp8: int; mma_k_nvfp4: int
    warp_size: int; fwht_quantum: int; cacheline_bytes: int; max_grid_y: int

    @classmethod
    def from_node_arch(cls, target: str | NodeArch) -> HardwareTileAlgebra:
        node = get_node_arch(target); cu = node.primary_cu
        m_bf = cu.mma_for(HwOperand.BF16) or cu.mma_for(HwOperand.F16)
        m_fp8 = cu.mma_for(HwOperand.FP8) or cu.mma_for(HwOperand.I8) or m_bf
        m_fp4 = cu.mma_for(HwOperand.FP4) or m_fp8 or m_bf
        return cls(node.sku_id, m_bf.tile_m if m_bf else 8, m_bf.tile_n if m_bf else 8, m_bf.tile_k if m_bf else 8, m_fp8.tile_k if m_fp8 else 8, m_fp4.tile_k if m_fp4 else 8, cu.warp_size, node.fwht_quantum, cu.cacheline_bytes, node.max_grid_dims[1])

SM120_TILE_ALGEBRA: HardwareTileAlgebra = HardwareTileAlgebra.from_node_arch(RTX_5090_NODE)
AS5_METAL4_TILE_ALGEBRA: HardwareTileAlgebra = HardwareTileAlgebra("as5_metal4", 8, 8, 8, 8, 8, M5_ULTRA_NODE.primary_cu.warp_size, M5_ULTRA_NODE.fwht_quantum, M5_ULTRA_NODE.primary_cu.cacheline_bytes, M5_ULTRA_NODE.max_grid_dims[1])

def tile_algebra_for_target(target_hint: Any) -> HardwareTileAlgebra:
    if isinstance(target_hint, HardwareTileAlgebra): return target_hint
    if isinstance(target_hint, NodeArch): return HardwareTileAlgebra.from_node_arch(target_hint)
    if isinstance(target_hint, str):
        key = target_hint.strip().lower().replace("-", "_")
        if key in NODE_REGISTRY: return HardwareTileAlgebra.from_node_arch(NODE_REGISTRY[key])
        if key in ("as5_metal4", "metal"): return AS5_METAL4_TILE_ALGEBRA
        if key in ("cuda_sm120", "cuda_sm103", "sm120", "cuda"): return SM120_TILE_ALGEBRA
    raise ValueError(f"Unknown tile algebra target {target_hint!r}; pass an explicit NodeArch, HardwareTileAlgebra, or capabilities-file SKU/backend key")

@dataclass(frozen=True)
class TensorType:
    name: str; shape: tuple[int, ...]; domain: MixedTensorDomain; layout: LayoutMorphism; uniformity: Uniformity = Uniformity.LANE
    def __post_init__(self) -> None:
        for st in self.domain.strata: validate_library_compute_atom(st.atom)
    is_multi_stratum = property(lambda self: len(self.domain.strata) > 1)
    primary_atom = property(lambda self: self.domain.primary_atom)

@dataclass(frozen=True)
class MonoidSpec:
    def __post_init__(self) -> None:
        kind = monoid_of_combine(self.combine_ir) if self.combine_ir is not None else MonoidKind(self.combine_kind)
        object.__setattr__(self, "combine_kind", kind)

    alg_op: PureMonoid; combine_kind: MonoidKind; carrier_names: tuple[str, ...]; carrier_shapes: tuple[tuple[int, ...], ...]
    aux_bytes_per_row: int = 0; is_block_scalar_gain: bool = True; requires_rescaling: bool = False
    combine_ir: MonoidCombineIR | None = None
    alg_class = property(lambda self: int(self.combine_ir.alg_class) if self.combine_ir is not None else int(self.alg_op.alg_class))
    identity = property(lambda self: tuple(self.combine_ir.identities) if self.combine_ir is not None else tuple(self.alg_op.identity))
    is_associative = property(lambda self: bool(self.combine_ir.is_associative) if self.combine_ir is not None else (self.alg_class in (ALG_C0_COMM, ALG_C1_LIFTED, ALG_C2_INTERVAL)))
    is_commutative = property(lambda self: bool(self.combine_ir.is_commutative) if self.combine_ir is not None else (self.alg_class in (ALG_C0_COMM, ALG_C1_LIFTED)))
    requires_contiguous_intervals = property(lambda self: self.alg_class == ALG_C2_INTERVAL)
    resolved_combine_ir = property(lambda self: self.combine_ir if self.combine_ir is not None else builtin_combine_ir(self.combine_kind))

sum_monoid = lambda m, n: MonoidSpec(PURE_MONOIDS[MonoidKind.SUM], MonoidKind.SUM, ("acc",), ((m, n),), 0, True, False, SUM_COMBINE_IR)
online_softmax_monoid = lambda m, dv: MonoidSpec(PURE_MONOIDS[MonoidKind.ONLINE_SOFTMAX], MonoidKind.ONLINE_SOFTMAX, ("row_max", "row_sum", "acc_o"), ((m,), (m,), (m, dv)), 8, True, True, ONLINE_SOFTMAX_COMBINE_IR)
online_lse_monoid = lambda m: MonoidSpec(PURE_MONOIDS[MonoidKind.ONLINE_LSE], MonoidKind.ONLINE_LSE, ("row_max", "row_sum"), ((m,), (m,)), 8, True, True, ONLINE_LSE_COMBINE_IR)
welford_monoid = lambda m: MonoidSpec(PURE_MONOIDS[MonoidKind.WELFORD], MonoidKind.WELFORD, ("count", "mean", "m2"), ((m,), (m,), (m,)), 12, True, False, WELFORD_COMBINE_IR)
gumbel_max_monoid = lambda m: MonoidSpec(PURE_MONOIDS[MonoidKind.GUMBEL_MAX], MonoidKind.GUMBEL_MAX, ("key_max", "win_id", "lse"), ((m,), (m,), (m,)), 12, True, False, GUMBEL_MAX_COMBINE_IR)
def affine_scan_monoid(d: int, *, is_block_scalar_gain: bool = True) -> MonoidSpec:
    sc = bool(is_block_scalar_gain)
    return MonoidSpec(PURE_MONOIDS[MonoidKind.AFFINE_SCAN], MonoidKind.AFFINE_SCAN, ("decay", "state"), ((1,) if sc else (d,), (d,)), 4 if sc else int(d) * 4, sc, False, AFFINE_SCAN_COMBINE_IR)
def matrix_scan_monoid(d_k: int, d_v: int, wy_rank: int | None = None) -> MonoidSpec:
    dk, dv = int(d_k), int(d_v)
    if wy_rank is not None and int(wy_rank) > 0:
        rk = int(wy_rank); return MonoidSpec(PURE_MONOIDS[MonoidKind.MATRIX_SCAN], MonoidKind.MATRIX_SCAN, ("wy_w", "wy_y", "state"), ((dk, rk), (dk, rk), (dk, dv)), 2 * rk * dk * 4, False, False, MATRIX_SCAN_COMBINE_IR)
    return MonoidSpec(PURE_MONOIDS[MonoidKind.MATRIX_SCAN], MonoidKind.MATRIX_SCAN, ("transition", "state"), ((dk, dk), (dk, dv)), dk * dk * 4, False, False, MATRIX_SCAN_COMBINE_IR)
def custom_monoid(
    combine_ir: MonoidCombineIR,
    m: int,
    *,
    dv: int = 0,
    name: str = "custom_stream",
    carrier_shapes: tuple[tuple[int, ...], ...] | None = None,
) -> MonoidSpec:
    kind = monoid_of_combine(combine_ir)
    base_op = PureMonoid(kind, combine_ir.alg_class, combine_ir.identities)
    cnames = (*combine_ir.scalar_carriers, *((combine_ir.vector_carrier_name,) if combine_ir.has_vector_carrier else ()))
    if carrier_shapes is not None and len(carrier_shapes) == len(cnames):
        cshapes = tuple(tuple(int(d) for d in sh) for sh in carrier_shapes)
    else:
        cshapes = (*(((m,),) * len(combine_ir.scalar_carriers)), *((((m, max(1, int(dv))),) if combine_ir.has_vector_carrier else ())))
    return MonoidSpec(base_op, kind, cnames, cshapes, combine_ir.scalar_carrier_bytes, True, combine_ir.requires_rescaling, combine_ir)

# 2. Affine Guard, IR Nodes, LoweringISA (19 Backends), & Program Container

@dataclass(frozen=True)
class AffineGuard:
    def __post_init__(self) -> None:
        object.__setattr__(self, "kind", GuardKind(self.kind))

    kind: GuardKind; diag: int = 1; window_size: int = 0; k_limit: int = 0; children: tuple[AffineGuard, ...] = ()
    always_true = staticmethod(lambda: AffineGuard(GuardKind.ALWAYS_TRUE))
    causal = staticmethod(lambda diag=1: AffineGuard(GuardKind.CAUSAL, diag=int(diag)))
    window = staticmethod(lambda window_size: AffineGuard(GuardKind.WINDOW, window_size=int(window_size)))
    bounds = staticmethod(lambda k_limit: AffineGuard(GuardKind.BOUNDS, k_limit=int(k_limit)))
    @staticmethod
    def combine(*guards: AffineGuard) -> AffineGuard:
        flat = [c for g in guards for c in (g.children if g.kind == GuardKind.AND else (() if g.kind == GuardKind.ALWAYS_TRUE else (g,)))]
        return AffineGuard.always_true() if not flat else (flat[0] if len(flat) == 1 else AffineGuard(GuardKind.AND, children=tuple(flat)))
    def evaluate_tile(self, q_lo: int, q_hi: int, k_lo: int, k_hi: int) -> TileRegion:
        if q_hi <= q_lo or k_hi <= k_lo: return TileRegion.EMPTY
        if self.kind == GuardKind.ALWAYS_TRUE: return TileRegion.INTERIOR
        if self.kind == GuardKind.BOUNDS: return TileRegion.EMPTY if k_lo >= self.k_limit else (TileRegion.INTERIOR if k_hi <= self.k_limit else TileRegion.BOUNDARY)
        if self.kind == GuardKind.CAUSAL: return TileRegion.EMPTY if k_lo > (q_hi - 1) + self.diag - 1 else (TileRegion.INTERIOR if (k_hi - 1) <= q_lo + self.diag - 1 else TileRegion.BOUNDARY)
        if self.kind == GuardKind.WINDOW:
            w = self.window_size
            return TileRegion.EMPTY if (k_hi - 1 < q_lo - w or k_lo > (q_hi - 1) + w) else (TileRegion.INTERIOR if (k_lo >= (q_hi - 1) - w and (k_hi - 1) <= q_lo + w) else TileRegion.BOUNDARY)
        if self.kind == GuardKind.AND:
            regs = [c.evaluate_tile(q_lo, q_hi, k_lo, k_hi) for c in self.children]
            return TileRegion.EMPTY if any(r == TileRegion.EMPTY for r in regs) else (TileRegion.INTERIOR if all(r == TileRegion.INTERIOR for r in regs) else TileRegion.BOUNDARY)
        return TileRegion.BOUNDARY

@dataclass(frozen=True)
class StratumMmaOp:
    stratum_idx: int; col_start: int; col_extent: int; lhs_atom: TensorAtom; rhs_atom: TensorAtom
    hw_operand: HwOperand; mma_spec: MmaUnitSpec | None; scale_group: int = 0; basis: str = "id"
@dataclass(frozen=True)
class ContractNode:
    name: str; lhs: TensorType; rhs: TensorType; m: int; n: int; k: int
    accum_atom: TensorAtom = TensorAtom.FP32; fp_contract: FpContract = FpContract.FMA_FUSED; stratum_ops: tuple[StratumMmaOp, ...] = ()
@dataclass(frozen=True)
class MapCoordNode:
    name: str; src_name: str; coord_vars: tuple[str, ...]; expr_kind: str
    params: tuple[tuple[str, Any], ...] = (); guard: AffineGuard = field(default_factory=AffineGuard.always_true); fp_contract: FpContract = FpContract.FMA_FUSED
@dataclass(frozen=True)
class DomainPartition:
    region: TileRegion; tile_start: int; tile_end: int; needs_mask: bool; uses_hw_oob_zero: bool = False
@dataclass(frozen=True)
class MonoidFoldNode:
    name: str; axis: str; domain_extent: int; tile_size: int; monoid: MonoidSpec
    body: tuple[ContractNode | MapCoordNode, ...]; split_factor: int = 1
    domain_partitions: tuple[DomainPartition, ...] = (); requires_combine: bool = False
@dataclass(frozen=True)
class EpilogueNode:
    name: str; inputs: tuple[str, ...]; expr_kind: str; params: tuple[tuple[str, Any], ...] = (); out_type: TensorType | None = None
    out_types: tuple[TensorType, ...] = ()
    ortho_transform = property(lambda self: dict(self.params).get("ortho_transform", None))
    all_out_types = property(lambda self: self.out_types if self.out_types else ((self.out_type,) if self.out_type is not None else ()))

class LoweringISA(str, Enum):
    """Pure hardware/reference execution target sum type (zero algorithm/template cross-products)."""
    APPLE_NAX = "apple_nax"
    APPLE_SIMT = "apple_simt"
    APPLE_ANE = "apple_ane"
    APPLE_SME2 = "apple_sme2"
    SM120_TC = "sm120_tc"
    SM120_SIMT = "sm120_simt"
    PYTHON_REF = "python_ref"

@dataclass(frozen=True)
class ParetoTilePlan:
    way_tag: str; bm: int; bn: int; bk: int; stages: int; num_subgroups: int; split_factor: int
    q_in_regs: bool; swizzle_bits: int; swizzle_base: int; swizzle_shift: int; sram_bytes: int
    est_regs_per_thread: int; active_tgs_per_cu: int; total_tgs: int; arithmetic_intensity: float
    est_us: float; uses_hw_oob_zero: bool; bank_conflict_degree: int = 1; exec_mode: ExecutionMode = ExecutionMode.MMA
    lowering_isa: LoweringISA = LoweringISA.SM120_TC; exec_codomain: ExecCodomain = ExecCodomain.BF16; lut_sram_bytes: int = 0
    warp_grid: tuple[int, int] = (0, 0); vector_lanes: int = 0; use_vec_4sg: bool = False
    sync_contract: InterDieSyncContract = InterDieSyncContract()
    use_tg_cache: bool = False; vec_pub: bool = False; full_dv_resident: bool = True
    skip_mask_block: int = 0; codebook_space_s: int = 0; codebook_group_dim: int = 1
    mma_layout: tuple[int, int, int] = (0, 0, 0)

    def workspace_demands(
        self, op_step: int, op_id: str, *, batch: int = 1, m: int = 0, n: int = 0,
        d_state: int = 0, head_dim: int = 0, q_len: int = 0,
        prog: TileMonoidProgram | None = None,
        needs_gate_up_scratch: bool = False, needs_fa4_lse_scratch: bool = False,
        is_attention: bool = False, sparse_max_tasks: int = 0,
        sparse_x_perm_bytes: int = 0, sparse_sa_perm_bytes: int = 0, align_bytes: int = 256,
    ) -> tuple[Any, ...]:
        """Declare exact symbolic page-table workspace demands from structural fold/carrier algebra."""
        from .page_table_ir import OpScratchSpec
        from .physical_types import BufferPurpose
        isa, b, sf = self.lowering_isa, max(1, int(batch)), max(1, int(self.split_factor))
        eff_q, eff_hd = (q_len if q_len > 0 else m), (head_dim if head_dim > 0 else n)
        has_two_c = prog.is_two_contract_stream if prog is not None else is_attention
        is_c2 = prog.is_interval_scan if prog is not None else (d_state > 0 and isa in (LoweringISA.APPLE_SIMT, LoweringISA.SM120_SIMT))
        is_single_c = (prog.has_contraction and not has_two_c) if prog is not None else (not is_attention and not is_c2 and isa in (LoweringISA.APPLE_NAX, LoweringISA.SM120_TC))
        is_c1_row = (prog is not None and not prog.has_contraction and prog.monoid.alg_class == ALG_C1_LIFTED)
        rules = (
            (is_single_c and sf > 1 and m > 0 and n > 0, BufferPurpose.SPLITK_PARTIAL, b * sf * m * n * 4),
            (is_c2 and sf > 1 and d_state > 0, BufferPurpose.C2_CHUNK_A, b * sf * d_state * 4),
            (is_c2 and sf > 1 and d_state > 0, BufferPurpose.C2_CHUNK_B, b * sf * d_state * 4),
            (has_two_c and sf > 1 and eff_q > 0 and eff_hd > 0, BufferPurpose.SPLITKV_PARTIAL, b * sf * eff_q * eff_hd * 4),
            ((has_two_c or is_c1_row) and sf > 1 and eff_q > 0, BufferPurpose.SPLITKV_LSE, b * sf * eff_q * max(4, prog.monoid.resolved_combine_ir.scalar_carrier_bytes if prog is not None else 4)),
            (needs_gate_up_scratch and m > 0 and n > 0, BufferPurpose.GATE_UP_SCRATCH, b * m * n * 2),
            (needs_fa4_lse_scratch and eff_q > 0, BufferPurpose.FA4_LSE, b * eff_q * 4),
            (sparse_max_tasks > 0, BufferPurpose.SPARSE_TILE_TASKS, max(1, int(sparse_max_tasks)) * 16),
            (sparse_max_tasks > 0, BufferPurpose.SPARSE_INDIRECT_ARGS, 16),
            (sparse_x_perm_bytes > 0, BufferPurpose.SPARSE_X_PERM, max(16, int(sparse_x_perm_bytes))),
            (sparse_sa_perm_bytes > 0, BufferPurpose.SPARSE_SA_PERM, max(16, int(sparse_sa_perm_bytes))),
        )
        return tuple(OpScratchSpec(f"__scratch_{op_id}_{p}", int(op_step), int(sz), p, int(align_bytes)) for ok, p, sz in rules if ok)


def sparse_tile_max_tasks(prog: TileMonoidProgram, lm: int, ln: int) -> int:
    ind = prog.indirect_domain
    if ind is None or str(ind.mode) != "grouped_moe":
        return 0
    e_cnt = max(1, int(ind.group_count))
    tot_m = max(1, int(ind.ragged_extent.total_extent) or int(prog.m))
    max_m_tiles = min(e_cnt, tot_m) + (tot_m // max(1, int(lm)))
    n_tiles = max(1, math.ceil(max(1, int(prog.n)) / max(1, int(ln))))
    return max(1, max_m_tiles * n_tiles)

@dataclass(frozen=True)
class RaggedExtent:
    offsets_buf: str; counts_buf: str; max_extent: int; total_extent: int
    def __post_init__(self) -> None:
        if int(self.max_extent) < 0 or int(self.total_extent) < 0: raise ValueError(f"RaggedExtent extents must be >= 0, got {(self.max_extent, self.total_extent)}")


@dataclass(frozen=True)
class IndirectTileDomain:
    mode: IndirectMode; group_count: int; ragged_extent: RaggedExtent
    page_table_buf: str = ""; page_size: int = 0; gather_indices_buf: str = ""; scatter_indices_buf: str = ""; direction: IndirectDirection = IndirectDirection.FORWARD
    def __post_init__(self) -> None:
        object.__setattr__(self, "mode", parse_indirect_mode(self.mode))
        object.__setattr__(self, "direction", IndirectDirection(self.direction))
        if int(self.group_count) < 1 or (self.mode == IndirectMode.PAGED_KV and int(self.page_size) < 1):
            raise ValueError(f"Invalid IndirectTileDomain: {self!r}")

@dataclass(frozen=True)
class DualViewPayloadMorphism:
    shared_pool_name: str = "U"; apply_k_norm: bool = True; apply_k_rope: bool = True
    norm_eps: float = 1e-6; rope_theta: float = 10000.0; rope_inverse: bool = False; rope_layout: str = "half"
    def __post_init__(self) -> None:
        if not self.shared_pool_name or float(self.norm_eps) <= 0.0 or float(self.rope_theta) <= 0.0 or self.rope_layout not in ("half", "interleaved"):
            raise ValueError(f"Invalid DualViewPayloadMorphism: {self!r}")
    storage_compression_ratio = property(lambda self: 2.0)
    rope_sign = property(lambda self: -1.0 if self.rope_inverse else 1.0)

def _codec_page_is_int8(page: CodecPage) -> bool:
    from .codec_algebra import AtomKind, SparseOutlierSplit, primary_codec_leaf
    expr = getattr(getattr(page, "encoder", None), "source_expr", None)
    if expr is None:
        return False
    core = expr.unwrap_transforms().core
    if isinstance(core, SparseOutlierSplit):
        core = core.bulk.unwrap_transforms().core
    leaf = primary_codec_leaf(core)
    return getattr(leaf, "kind", None) == AtomKind.INT8


_PAGE_MAP_OPS = (PointwiseOp, FrameCastOp, RowFoldOp, ContractOp, Stream2COp, TransferOp)


@dataclass(frozen=True)
class PageMap:
    op: TileOp
    inputs: tuple[tuple[str, TensorAtom, CodecPage | None], ...]
    output: CodecPage | None
    atom: TensorAtom
    lanes: int
    in_lanes: int = 0

    @property
    def blocks(self) -> int:
        return (self.lanes + 63) // 64

    @property
    def input_lanes(self) -> int:
        return self.in_lanes if self.in_lanes > 0 else self.lanes

    @property
    def is_elementwise(self) -> bool:
        return isinstance(self.op, (PointwiseOp, FrameCastOp))

    @property
    def has_int8_page(self) -> bool:
        if self.atom == TensorAtom.INT8_SYM:
            return True
        if self.output is not None and _codec_page_is_int8(self.output):
            return True
        return any(
            atom == TensorAtom.INT8_SYM or (pg is not None and _codec_page_is_int8(pg))
            for _, atom, pg in self.inputs
        )


@dataclass(frozen=True)
class TileMonoidProgram:
    name: str; kind: str; batch: int; m: int; n: int; k: int
    inputs: tuple[TensorType, ...]; fold: MonoidFoldNode; epilogue: EpilogueNode
    op: TileOp
    uniform_values: tuple[str, ...] = (); lane_values: tuple[str, ...] = ()
    async_schedule: tuple[AsyncOp, ...] = (); alias_slices: tuple[AliasSlice, ...] = ()
    sram_layouts: tuple[tuple[str, LayoutMorphism], ...] = ()
    pareto_frontier: tuple[ParetoTilePlan, ...] = (); selected_plan: ParetoTilePlan | None = None
    collective_spec: ClusterCollectiveSpec | None = None; collective_schedule: tuple[CollectiveOp, ...] = ()
    fabric_schedule: Any = None; est_exposed_comm_us: float = 0.0; arch_name: str = ""; metadata: tuple[tuple[str, Any], ...] = ()
    indirect_domain: IndirectTileDomain | None = None; dual_view_kv: DualViewPayloadMorphism | None = None
    weight_codec: Any = None; kv_codec: Any = None
    source_contract: Any = None
    rope: RopeSpec | None = None
    wy_rank: int = 0
    split_stage: SplitStage | None = None
    split_original_prog: TileMonoidProgram | None = None
    ad_phase: ADPhase | None = None
    cta_traversal: CtaTraversalSpec | None = None
    epilogue_op_kinds: tuple[PointwiseKind, ...] = ()
    rhs_is_parameter: bool = False
    input_pages: tuple[CodecPage | None, ...] = ()
    output_page: CodecPage | None = None

    @property
    def attention_dims(self) -> tuple[int, int]:
        meta = dict(self.metadata)
        dk = meta.get("D_k")
        return int(dk if dk is not None else self.contracts[0].k), int(meta.get("D_v", self.n))

    def input_element_index(self, slot: int, flat: str, emit: Callable[[str, str, str], str]) -> str:
        layout = self.inputs[slot].layout if slot < len(self.inputs) else None
        return layout.affine_element_index(flat, emit) if layout is not None else flat

    @property
    def page_map(self) -> PageMap | None:
        if not isinstance(self.op, _PAGE_MAP_OPS):
            return None
        has_in_pages = any(p is not None for p in self.input_pages)
        has_phase = isinstance(self.op, PointwiseOp) and bool(self.op.phase)
        if not (has_in_pages or self.output_page is not None or has_phase):
            return None
        if isinstance(self.op, (PointwiseOp, FrameCastOp)):
            op: TileOp = self.op if isinstance(self.op, PointwiseOp) else PointwiseOp()
            names = op.input_vars
            in_lanes = self.batch * self.m * self.n
        else:
            op = self.op
            names = tuple(t.name for t in self.inputs)
            in_lanes = self.batch * self.m * max(1, self.k)
        args = tuple(
            (name, self.inputs[i].primary_atom, self.input_pages[i] if i < len(self.input_pages) else None)
            for i, name in enumerate(names)
            if i < len(self.inputs)
        )
        out_atom = self.epilogue.out_type.primary_atom if self.epilogue.out_type is not None else (self.inputs[0].primary_atom if self.inputs else TensorAtom.BF16)
        return PageMap(op, args, self.output_page, out_atom, self.batch * self.m * self.n, in_lanes)

    monoid = property(lambda self: self.fold.monoid)
    outputs = property(lambda self: (self.epilogue.out_type,) if self.epilogue.out_type is not None else ())
    contracts = property(lambda self: tuple(n for n in self.fold.body if isinstance(n, ContractNode)))
    maps = property(lambda self: tuple(n for n in self.fold.body if isinstance(n, MapCoordNode)))
    map_kind = property(lambda self: self.maps[0].expr_kind if self.maps else "")
    has_contraction = property(lambda self: any(isinstance(n, ContractNode) for n in self.fold.body))
    is_two_contract_stream = property(lambda self: isinstance(self.op, Stream2COp))
    is_interval_scan = property(lambda self: isinstance(self.op, ScanOp) and not self.op.is_single_step)
    is_elementwise_map = property(lambda self: (not self.has_contraction) and classify_monoid_algebra(self.fold.monoid.resolved_combine_ir).is_overwrite)
    is_c1_row_fold = property(lambda self: (not self.has_contraction) and self.fold.monoid.alg_class == ALG_C1_LIFTED)


# 3. Direct Lifters into TileMonoidProgram

_INTERNAL_LIFT_ATTR_KEYS = frozenset({"contract", "tile_program", "streaming_softmax", "streaming_softmax_splitkv", "indirect_domain", "dual_view_kv", "dual_view_morphism", "collective_spec", "weight_codec", "kv_codec", "codec_expr", "selected_plan", "solver_plan", "pareto_frontier", "ops", "epilogue_ops", "epilogue_op_kinds"})

def _row_major_layout(shape: tuple[int, ...], atom: TensorAtom) -> LayoutMorphism:
    strides, acc = [1] * len(shape), 1
    for i in range(len(shape) - 1, -1, -1): strides[i] = acc; acc *= max(1, int(shape[i]))
    return LayoutMorphism(shape, tuple(strides), ATOM_STORAGE[atom].buffer.byte_width)

def _domain_avg_bpe(dom: MixedTensorDomain) -> float:
    return 0.0 if not dom.strata else sum(max(1, int(s.col_extent)) * (ATOM_STORAGE[s.atom].bits / 8) for s in dom.strata) / max(1, sum(max(1, int(s.col_extent)) for s in dom.strata))

def _stratum_pair_hw_operand(a: TensorAtom, b: TensorAtom) -> HwOperand:
    if a == TensorAtom.NVFP4_E2M1 and b == TensorAtom.NVFP4_E2M1: return HwOperand.FP4
    if a == TensorAtom.FP8_E4M3 and b == TensorAtom.FP8_E4M3: return HwOperand.FP8
    if a in (TensorAtom.INT8_SYM, TensorAtom.INT4_SYM) and b in (TensorAtom.INT8_SYM, TensorAtom.INT4_SYM): return HwOperand.I8
    return HwOperand.F32 if (a == TensorAtom.FP32 or b == TensorAtom.FP32) else HwOperand.BF16

_overwrite_monoid = lambda m, n: MonoidSpec(PURE_MONOIDS[MonoidKind.OVERWRITE], MonoidKind.OVERWRITE, ("out",), ((m, n),), 0, True, False, OVERWRITE_COMBINE_IR)
_uniform_tensor = lambda name, shape, atom, basis="id": TensorType(name, shape, MixedTensorDomain.uniform(shape[-1], atom, basis=basis), _row_major_layout(shape, atom))

def lift_streaming_fold_to_tile_ir(
    combine_ir: MonoidCombineIR, *, batch: int, m: int, k: int,
    d_k: int = 0, d_v: int = 0, atom: TensorAtom = TensorAtom.BF16,
    out_atom: TensorAtom | None = None, scale: float = 1.0, softcap: float = 0.0,
    causal: bool = False, causal_diag: int = 1, window_size: int = 0,
    fp_contract: FpContract = FpContract.FMA_FUSED, name: str | None = None,
) -> TileMonoidProgram:
    """General lifter for ANY streaming C0/C1/C2 fold (0-contract row fold or 2-contract streaming fold)."""
    B, M, K = max(1, int(batch)), max(1, int(m)), max(1, int(k))
    ia, oa = validate_library_compute_atom(atom), validate_library_compute_atom(out_atom or atom)
    if combine_ir.has_vector_carrier:
        Dk, Dv = max(1, int(d_k)), max(1, int(d_v))
        tQ, tK, tV = _uniform_tensor("Q", (B, M, Dk), ia), _uniform_tensor("K", (B, K, Dk), ia), _uniform_tensor("V", (B, K, Dv), ia)
        tP, tO = _uniform_tensor("P", (B, M, K), ia), _uniform_tensor("O", (B, M, Dv), oa)
        g = AffineGuard.combine(AffineGuard.bounds(K), *([AffineGuard.causal(int(causal_diag))] if causal else ()), *([AffineGuard.window(int(window_size))] if int(window_size) > 0 else ()))
        smod = MapCoordNode("S_mod", "S_qk", ("q_idx", "k_idx"), "score_mod", (("scale", float(scale)), ("softcap", float(softcap)), ("causal", bool(causal)), ("causal_diag", int(causal_diag)), ("window_size", int(window_size))), g, fp_contract)
        mon = custom_monoid(combine_ir, M, dv=Dv, name="custom_stream_2c")
        fold = MonoidFoldNode("stream_fold", "k_blk", K, 64, mon, (ContractNode("S_qk", tQ, tK, M, K, Dk, fp_contract=fp_contract), smod, ContractNode("O_pv", tP, tV, M, Dv, K, fp_contract=fp_contract)))
        ep = EpilogueNode("stream_finalize", mon.carrier_names, "stream_finalize", (), tO)
        meta = (("D_k", Dk), ("D_v", Dv), ("causal", bool(causal)), ("causal_diag", int(causal_diag)), ("window_size", int(window_size)), ("softcap", float(softcap)), ("scale", float(scale)))
        return TileMonoidProgram(name or f"stream2c_b{B}_m{M}_k{K}_d{Dk}x{Dv}", "streaming_fold", B, M, Dv, K, (tQ, tK, tV), fold, ep, Stream2COp(combine=combine_ir), metadata=meta)
    tX = _uniform_tensor("X", (B, M, K), ia)
    n_out = max(1, len(combine_ir.finalize_exprs))
    tO = _uniform_tensor("O", (B, M) if n_out == 1 else (B, M, n_out), oa)
    mon = custom_monoid(combine_ir, M, name="custom_row_fold")
    fold = MonoidFoldNode("row_fold", "k_blk", K, min(64, K), mon, (MapCoordNode("row_step", "X", ("row_idx", "k_idx"), "row_fold_step", (("scale", float(scale)),), AffineGuard.bounds(K), fp_contract),))
    ep = EpilogueNode("row_finalize", mon.carrier_names, "row_finalize", (), tO)
    return TileMonoidProgram(name or f"rowfold_b{B}_m{M}_k{K}", "streaming_row_fold", B, M, n_out, K, (tX,), fold, ep, RowFoldOp(combine=combine_ir), metadata=(("K", K), ("num_outputs", n_out), ("scale", float(scale))))


def lift_streaming_softmax_to_tile_ir(sc: StreamingSoftmaxContract, *, fp_contract: FpContract = FpContract.FMA_FUSED) -> TileMonoidProgram:
    B, Q, KV, Dk, Dv = max(1, int(sc.total_batch)), int(sc.Q_len), int(sc.KV_len), int(sc.D_k), int(sc.D_v)
    qd = sc.q_domain or MixedTensorDomain.uniform(Dk, TensorAtom.BF16)
    kd = sc.k_domain or sc.q_domain or MixedTensorDomain.uniform(Dk, TensorAtom.BF16)
    vd = sc.v_domain or MixedTensorDomain.uniform(Dv, TensorAtom.BF16)
    tQ = TensorType("Q", (B, Q, Dk), qd, LayoutMorphism((B, Q, Dk), (int(sc.batch_strides_q[-1]) if sc.batch_strides_q else Q * Dk, int(sc.stride_q_m), int(sc.stride_q_d)), ATOM_STORAGE[qd.primary_atom].buffer.byte_width))
    tK = TensorType("K", (B, KV, Dk), kd, LayoutMorphism((B, KV, Dk), (int(sc.batch_strides_k[-1]) if sc.batch_strides_k else KV * Dk, int(sc.stride_k_l), int(sc.stride_k_d)), ATOM_STORAGE[kd.primary_atom].buffer.byte_width))
    tV = TensorType("V", (B, KV, Dv), vd, LayoutMorphism((B, KV, Dv), (int(sc.batch_strides_v[-1]) if sc.batch_strides_v else KV * Dv, int(sc.stride_v_l), int(sc.stride_v_d)), ATOM_STORAGE[vd.primary_atom].buffer.byte_width))
    p_atom = vd.primary_atom if (vd.is_uniform and vd.primary_atom in (TensorAtom.FP8_E4M3, TensorAtom.INT8_SYM, TensorAtom.NVFP4_E2M1, TensorAtom.INT4_SYM)) else TensorAtom.BF16
    tP = _uniform_tensor("P", (B, Q, KV), p_atom)
    tO = TensorType("O", (B, Q, Dv), MixedTensorDomain.uniform(Dv, TensorAtom.BF16), LayoutMorphism((B, Q, Dv), (int(sc.batch_strides_o[-1]) if sc.batch_strides_o else Q * Dv, int(sc.stride_o_m), int(sc.stride_o_d)), 2))
    g = AffineGuard.combine(AffineGuard.bounds(KV), *([AffineGuard.causal(int(sc.causal_diag))] if sc.causal else ()), *([AffineGuard.window(int(sc.window_size))] if int(sc.window_size) > 0 else ()))
    smod = MapCoordNode("S_mod", "S_qk", ("q_idx", "k_idx"), "score_mod", (("scale", float(sc.scale)), ("softcap", float(sc.softcap)), ("causal", bool(sc.causal)), ("causal_diag", int(sc.causal_diag)), ("window_size", int(sc.window_size))), g, fp_contract)
    fold = MonoidFoldNode("kv_fold", "k_blk", KV, 64, online_softmax_monoid(Q, Dv), (ContractNode("S_qk", tQ, tK, Q, KV, Dk, fp_contract=fp_contract), smod, ContractNode("O_pv", tP, tV, Q, Dv, KV, fp_contract=fp_contract)))
    ep = EpilogueNode("norm_lse", ("acc_o", "row_max", "row_sum"), "normalize_lse", (("save_lse", bool(sc.save_lse)),), tO)
    meta: list[tuple[str, Any]] = [
        ("D_k", Dk), ("D_v", Dv), ("causal", bool(sc.causal)), ("causal_diag", int(sc.causal_diag)), ("window_size", int(sc.window_size)),
        ("softcap", float(sc.softcap)), ("scale", float(sc.scale)), ("save_lse", bool(sc.save_lse)), ("p_atom", int(p_atom)),
        ("batch_dims", tuple(int(d) for d in sc.batch_dims)), ("batch_strides_q", tuple(int(s) for s in sc.batch_strides_q)),
        ("batch_strides_k", tuple(int(s) for s in sc.batch_strides_k)), ("batch_strides_v", tuple(int(s) for s in sc.batch_strides_v)),
        ("batch_strides_o", tuple(int(s) for s in sc.batch_strides_o)), ("stride_q_m", int(sc.stride_q_m)), ("stride_q_d", int(sc.stride_q_d)),
        ("stride_k_l", int(sc.stride_k_l)), ("stride_k_d", int(sc.stride_k_d)), ("stride_v_l", int(sc.stride_v_l)), ("stride_v_d", int(sc.stride_v_d)),
        ("stride_o_m", int(sc.stride_o_m)), ("stride_o_d", int(sc.stride_o_d)), ("adjoint_scatter", bool(sc.adjoint_scatter)),
    ] + ([("index_gather", sc.index_gather)] if sc.index_gather is not None else []) + ([("schedule", sc.schedule)] if sc.schedule is not None else [])
    return TileMonoidProgram(f"attn_b{B}_q{Q}_kv{KV}_d{Dk}x{Dv}", "streaming_softmax", B, Q, Dv, KV, (tQ, tK, tV), fold, ep, Stream2COp(combine=ONLINE_SOFTMAX_COMBINE_IR, has_index_gather=sc.index_gather is not None), metadata=tuple(meta), source_contract=sc)

def lift_contract_to_tile_ir(
    ec: TensorContract, *, fp_contract: FpContract = FpContract.FMA_FUSED, out_domain: MixedTensorDomain | None = None,
    epilogue_ops: Sequence[PointwiseKind] = (), act: ActivationKind = ActivationKind.NONE, attrs: NodeAnnotations | None = None,
) -> TileMonoidProgram:
    B, M, N, K = max(1, int(ec.total_batch)), int(ec.M), int(ec.N), int(ec.K)
    da = validate_library_compute_atom(ec.compute_atom)
    ad, bd, od = ec.a_domain or MixedTensorDomain.uniform(K, da), ec.b_domain or MixedTensorDomain.uniform(K, da), out_domain or MixedTensorDomain.uniform(N, TensorAtom.BF16)
    b_dims = tuple(int(d) for d in ec.batch_dims) if ec.batch_dims else (B,)
    bs_a = tuple(int(s) for s in ec.batch_strides_a) if ec.batch_strides_a else (M * K,)
    bs_b = tuple(int(s) for s in ec.batch_strides_b) if ec.batch_strides_b else (N * K,)
    bs_o = tuple(int(s) for s in ec.batch_strides_o) if ec.batch_strides_o else (M * N,)
    def _mk_t(nm: str, d0: int, d1: int, dom: MixedTensorDomain, bs: tuple[int, ...], s0: int, s1: int) -> TensorType:
        sh, st = ((*b_dims, d0, d1), (*bs, int(s0), int(s1))) if len(bs) == len(b_dims) else ((B, d0, d1), (int(bs[-1]), int(s0), int(s1)))
        return TensorType(nm, sh, dom, LayoutMorphism(sh, st, ATOM_STORAGE[dom.primary_atom].buffer.byte_width))
    tA = _mk_t("A", M, K, ad, bs_a, ec.stride_a_m, ec.stride_a_k)
    tB = _mk_t("B", N, K, bd, bs_b, ec.stride_b_n, ec.stride_b_k)
    tO = _mk_t("O", M, N, od, bs_o, ec.stride_o_m, ec.stride_o_n)
    fold = MonoidFoldNode("k_fold", "k_blk", K, 64, sum_monoid(M, N), (ContractNode("gemm_k", tA, tB, M, N, K, fp_contract=fp_contract),))
    ad_m = NodeAnnotations.ingest(attrs)
    raw_eps = (*epilogue_ops, *(ad_m.epilogue_ops or ()), *(ad_m.epilogue_op_kinds or ()), *(ad_m.ops or ()))
    ep_names = tuple(dict.fromkeys(PointwiseKind(getattr(e, "expr_kind", e)) for e in raw_eps))
    eff_act = ActivationKind(act or ad_m.resolve_activation(ec.epilogue.act) or
                             next((e for e in ep_names if _is_hw_unary_act(e)), ActivationKind.NONE))
    eff_softcap = float(ec.epilogue.softcap) if float(ec.epilogue.softcap) != 0.0 else float(ad_m.softcap or 0.0)
    base_alpha = float(ec.scale_a) * float(ec.epilogue.scale)
    eff_alpha = base_alpha if base_alpha != 1.0 else float(ad_m.alpha if ad_m.alpha is not None else ad_m.scale if ad_m.scale is not None else 1.0)
    eff_expr = ec.epilogue.expr if ec.epilogue.expr is not None else ad_m.epilogue_expr
    ep_params: list[tuple[str, Any]] = [("alpha", eff_alpha), ("beta", float(ec.scale_b)), ("softcap", eff_softcap), ("act", eff_act), ("sym_upper_mirror", bool(ec.sym_upper_mirror)), ("debias_scheme", str(ec.debias_scheme))]
    if eff_expr is not None: ep_params.append(("epilogue_expr", eff_expr))
    if bool(ad_m.has_bias): ep_params.append(("has_bias", True))
    if ep_names: ep_params.append(("epilogue_ops", ep_names))
    if ad_m.walsh_row is not None: ep_params.append(("walsh_row", int(ad_m.walsh_row) & 63))
    if ad_m.rad_sign_mask is not None: ep_params.append(("rad_sign_mask", int(ad_m.rad_sign_mask) & ((1 << 64) - 1)))
    if ad_m.emit_fwht64 is not None: ep_params.append(("emit_fwht64", bool(ad_m.emit_fwht64)))
    if ad_m.ortho_transform is not None: ep_params.append(("ortho_transform", ad_m.ortho_transform))
    ep = EpilogueNode("gemm_ep", ("acc",), "linear_epilogue", tuple(ep_params), tO)
    meta_d: dict[str, Any] = {
        "sym_upper_mirror": bool(ec.sym_upper_mirror), "has_accum": bool(ec.accum_src is not None and (float(ec.scale_b) != 0.0 or ec.epilogue.accum_out)),
        "trans_a": bool(ec.trans_a), "trans_b": bool(ec.trans_b), "k_raw": int(ad.effective_k_raw), "has_perm": bool(ad.has_perm),
        "debias_scheme": str(ec.debias_scheme), "m_dims": tuple(int(d) for d in ec.m_dims), "m_strides_a": tuple(int(s) for s in ec.m_strides_a),
        "m_strides_o": tuple(int(s) for s in ec.m_strides_o), "batch_dims": b_dims, "batch_strides_a": bs_a, "batch_strides_b": bs_b,
        "batch_strides_o": bs_o, "batch_stride_a": int(bs_a[-1]), "batch_stride_b": int(bs_b[-1]), "batch_stride_o": int(bs_o[-1]),
    }
    if ec.accum_src is not None: meta_d["accum_src"] = ec.accum_src
    if bool(ad_m.has_bias): meta_d["has_bias"] = True
    if ad_m.walsh_row is not None: meta_d["walsh_row"] = int(ad_m.walsh_row) & 63
    if ad_m.transfer_mode is not None and str(ad_m.transfer_mode).strip(): meta_d["transfer_mode"] = str(ad_m.transfer_mode).strip()
    if ad_m.direct_ring_publish is not None: meta_d["direct_ring_publish"] = bool(ad_m.direct_ring_publish)
    elif str(ad_m.publish_mode or "").strip().upper() == "DIRECT_RING": meta_d["direct_ring_publish"] = True
    if ad_m.publish_mode is not None and str(ad_m.publish_mode).strip(): meta_d["publish_mode"] = str(ad_m.publish_mode).strip()
    if ad_m.skip_fwht is not None: meta_d["skip_fwht"] = bool(ad_m.skip_fwht)
    if ad_m.act_codomain: meta_d["act_codomain"] = ad_m.act_codomain
    for mk, mv in ad_m.present_fields():
        ks = str(mk)
        if ks not in meta_d and ks not in _INTERNAL_LIFT_ATTR_KEYS and not ks.startswith("_") and mv is not None and not (isinstance(mv, str) and not mv.strip()):
            meta_d[ks] = mv
    raw_ind, raw_dv, raw_coll = ad_m.indirect_domain, ad_m.dual_view_kv or ad_m.dual_view_morphism, ad_m.collective_spec
    is_pub = bool(meta_d.get("direct_ring_publish", False))
    is_grp = isinstance(raw_ind, IndirectTileDomain) and str(raw_ind.mode) == "grouped_moe"
    ct_op = ContractOp(
        trans_a=bool(ec.trans_a), trans_b=bool(ec.trans_b),
        is_dual=bool(ad_m.dual_contract_act), is_grouped=is_grp,
        is_publish=is_pub, collective_kind=CollectiveAlgebra.ALL_REDUCE if is_pub else CollectiveAlgebra.NONE,
    )
    return TileMonoidProgram(
        f"gemm_b{B}_m{M}_n{N}_k{K}", "gemm", B, M, N, K, (tA, tB), fold, ep, ct_op,
        collective_spec=raw_coll if isinstance(raw_coll, ClusterCollectiveSpec) else None, metadata=tuple(meta_d.items()),
        indirect_domain=raw_ind if isinstance(raw_ind, IndirectTileDomain) else None,
        dual_view_kv=raw_dv if isinstance(raw_dv, DualViewPayloadMorphism) else None,
        weight_codec=ad_m.weight_codec or ad_m.codec_expr, kv_codec=ad_m.kv_codec,
        source_contract=ec, ad_phase=ad_m.ad_phase, cta_traversal=ad_m.cta_traversal, epilogue_op_kinds=ep_names,
    )

def lift_recurrent_carry_to_tile_ir(batch: int, m: int, d: int, *, decay_aware: bool = True, one_minus_decay: bool = False, atom: TensorAtom = TensorAtom.BF16, block_size: int = 64, name: str = "recurrent_carry") -> TileMonoidProgram:
    B, M, D, blk = max(1, int(batch)), max(1, int(m)), max(1, int(d)), max(1, int(block_size))
    n_blk, ia = max(1, (D + blk - 1) // blk), validate_library_compute_atom(atom)
    base_in = (_uniform_tensor("H_base", (B, M, D), ia), _uniform_tensor("H_carry", (B, M, D), TensorAtom.INT8_SYM), _uniform_tensor("H_scale", (B, M, n_blk), TensorAtom.FP32), _uniform_tensor("U", (B, M, D), ia))
    inputs = (*base_in, _uniform_tensor("A", (B, M, D), ia)) if decay_aware else base_in
    params = (("decay_aware", bool(decay_aware)), ("one_minus_decay", bool(one_minus_decay)), ("block_size", blk))
    fold = MonoidFoldNode("recurrent_carry_fold", "col_blk", D, min(blk, D), _overwrite_monoid(M, D), (MapCoordNode("recurrent_carry_step", "H_base", ("row_idx", "col_idx"), "recurrent_carry", params, AffineGuard.bounds(D)),))
    return TileMonoidProgram(name or f"recurrent_carry_b{B}_m{M}_d{D}", "recurrent_carry", B, M, D, D, inputs, fold, EpilogueNode("recurrent_carry_ep", ("out",), "recurrent_carry_epilogue", params, _uniform_tensor("H_out", (B, M, D), ia)), ScanOp(combine=AFFINE_SCAN_COMBINE_IR, gain_rank=1 if decay_aware else 0, direction="forward", is_single_step=True), metadata=(("op_family", "recurrent_carry"), *params, ("D_state", D)))

def lift_affine_scan_to_tile_ir(batch: int, seq_len: int, d_state: int, *, is_block_scalar_gain: bool = True, direction: ScanDirection = ScanDirection.FORWARD, atom: TensorAtom = TensorAtom.BF16, fp_contract: FpContract = FpContract.FMA_FUSED, name: str | None = None) -> TileMonoidProgram:
    direction = ScanDirection(direction)
    B, L, D, gm = max(1, int(batch)), max(1, int(seq_len)), max(1, int(d_state)), (GainMode.SCALAR if is_block_scalar_gain else GainMode.DIAG)
    tA, tB, tY = _uniform_tensor("A_decay", (B, L, 1 if is_block_scalar_gain else D), TensorAtom.FP32), _uniform_tensor("B_input", (B, L, D), atom), _uniform_tensor("Y_state", (B, L, D), atom)
    fold = MonoidFoldNode("seq_scan_fold", "t_blk", L, min(64, L), affine_scan_monoid(D, is_block_scalar_gain=is_block_scalar_gain), (MapCoordNode("affine_step", "B_input", ("t_idx", "d_idx"), "affine_step", (("direction", direction), ("is_block_scalar_gain", bool(is_block_scalar_gain)), ("gain_mode", gm)), AffineGuard.bounds(L), fp_contract),))
    return TileMonoidProgram(name or f"affine_scan_b{B}_l{L}_d{D}_{gm}", "affine_scan", B, L, D, L, (tA, tB), fold, EpilogueNode("scan_readout", ("decay", "state"), "scan_readout", (("direction", direction), ("is_block_scalar_gain", bool(is_block_scalar_gain))), tY), ScanOp(combine=AFFINE_SCAN_COMBINE_IR, gain_rank=0 if is_block_scalar_gain else 1, direction=direction), metadata=(("D_state", D), ("is_block_scalar_gain", bool(is_block_scalar_gain)), ("scan_gain_mode", gm), ("scan_direction", direction)))

def lift_matrix_scan_to_tile_ir(batch: int, seq_len: int, d_k: int, d_v: int, *, wy_rank: int | None = None, direction: ScanDirection = ScanDirection.FORWARD, atom: TensorAtom = TensorAtom.BF16, fp_contract: FpContract = FpContract.FMA_FUSED, name: str | None = None) -> TileMonoidProgram:
    direction = ScanDirection(direction)
    B, L, Dk, Dv = max(1, int(batch)), max(1, int(seq_len)), max(1, int(d_k)), max(1, int(d_v))
    rk = int(wy_rank) if (wy_rank is not None and int(wy_rank) > 0) else None
    k_in, tOut = (rk or Dk), _uniform_tensor("S_out", (B, Dk, Dv), atom)
    inputs: tuple[TensorType, ...]
    if rk is not None:
        tW, tY, tS = _uniform_tensor("WY_W", (B, Dk, rk), atom), _uniform_tensor("WY_Y", (B, Dk, rk), atom), _uniform_tensor("S_state", (B, rk, Dv), atom)
        inputs, c_node = (tW, tS, tY), ContractNode("wy_state_contract", tW, tS, Dk, Dv, rk, fp_contract=fp_contract)
    else:
        tA, tS = _uniform_tensor("A_transition", (B, Dk, Dk), atom), _uniform_tensor("S_state", (B, Dk, Dv), atom)
        inputs, c_node = (tA, tS), ContractNode("matrix_state_contract", tA, tS, Dk, Dv, Dk, fp_contract=fp_contract)
    step = MapCoordNode("matrix_scan_step", c_node.name, ("t_idx", "dk_idx", "dv_idx"), "matrix_scan_step", (("direction", direction), ("is_block_scalar_gain", False), ("gain_mode", "matrix_wy"), ("wy_rank", rk or 0), ("transition_transpose", direction == ScanDirection.REVERSE)), AffineGuard.bounds(L), fp_contract)
    mon = matrix_scan_monoid(Dk, Dv, wy_rank=rk)
    fold = MonoidFoldNode("matrix_scan_fold", "t_blk", L, min(64, max(1, rk or L)), mon, (c_node, step))
    ep = EpilogueNode("matrix_scan_readout", mon.carrier_names, "scan_readout", (("direction", direction), ("is_block_scalar_gain", False), ("wy_rank", rk or 0), ("transition_transpose", direction == ScanDirection.REVERSE)), tOut)
    return TileMonoidProgram(name or f"matrix_scan_b{B}_l{L}_dk{Dk}_dv{Dv}_{f'wy{rk}' if rk else 'full'}", "matrix_scan", B, Dk, Dv, k_in, inputs, fold, ep, ScanOp(combine=MATRIX_SCAN_COMBINE_IR, gain_rank=2, direction=direction), wy_rank=rk or 0, metadata=(("D_k", Dk), ("D_v", Dv), ("seq_len", L), ("wy_rank", rk or 0), ("is_block_scalar_gain", False), ("scan_gain_mode", "matrix_wy"), ("scan_direction", direction), ("transition_transpose", direction == ScanDirection.REVERSE)))

def lift_welford_to_tile_ir(batch: int, m: int, k: int, *, eps: float = 1e-5, atom: TensorAtom = TensorAtom.BF16, fp_contract: FpContract = FpContract.FMA_FUSED, name: str | None = None) -> TileMonoidProgram:
    B, M, K = max(1, int(batch)), max(1, int(m)), max(1, int(k))
    tX, tOut = _uniform_tensor("X", (B, M, K), atom), _uniform_tensor("Y_norm", (B, M, K), atom)
    fold = MonoidFoldNode("welford_k_fold", "k_blk", K, min(64, K), welford_monoid(M), (MapCoordNode("welford_chunk_stats", "X", ("row_idx", "k_idx"), "welford_stats", (("eps", float(eps)),), AffineGuard.bounds(K), fp_contract),))
    return TileMonoidProgram(name or f"welford_b{B}_m{M}_k{K}", "welford", B, M, K, K, (tX,), fold, EpilogueNode("welford_ep", ("count", "mean", "m2"), "welford_norm", (("eps", float(eps)),), tOut), RowFoldOp(combine=WELFORD_COMBINE_IR, has_affine_weight=True), metadata=(("eps", float(eps)), ("K", K)))

def lift_rms_norm_to_tile_ir(rows: int, dim: int, eps: float = 1e-6, *, gemma_offset: bool = False, in_atom: TensorAtom = TensorAtom.BF16, out_atom: TensorAtom = TensorAtom.BF16, epilogue_ops: tuple[EpilogueNode, ...] = (), is_bwd: bool = False, name: str | None = None) -> TileMonoidProgram:
    R, D, ia, oa, eops = max(1, int(rows)), max(1, int(dim)), validate_library_compute_atom(in_atom), validate_library_compute_atom(out_atom), tuple(epilogue_ops)
    ek = tuple(e.expr_kind for e in eops)
    fold = MonoidFoldNode("rms_sum_sq_fold", "k_blk", D, min(64, D), sum_monoid(R, 1), (MapCoordNode("rms_norm_sq", "X", ("row_idx", "k_idx"), "rms_norm", (("eps", float(eps)), ("gemma_offset", bool(gemma_offset))), AffineGuard.bounds(D)),))
    ep = EpilogueNode("rms_norm_ep", ("acc", "X", "W"), "rms_norm_scale", (("eps", float(eps)), ("gemma_offset", bool(gemma_offset)), ("epilogue_ops", eops), ("epilogue_op_kinds", ek)), _uniform_tensor("Y", (1, R, D), oa))
    meta = (("map_kind", "rms_norm"), ("eps", float(eps)), ("gemma_offset", bool(gemma_offset)), ("dim", D), ("epilogue_ops", eops), ("epilogue_op_kinds", ek)) + ((("ad_phase", "bwd"),) if is_bwd else ())
    kind = "rms_norm_bwd" if is_bwd else "rms_norm"
    return TileMonoidProgram(name or f"{kind}_r{R}_d{D}", kind, 1, R, D, D, (_uniform_tensor("X", (1, R, D), ia), _uniform_tensor("W", (D,), ia)), fold, ep, RowFoldOp(combine=RMS_SQ_SUM_COMBINE_IR, has_affine_weight=True, is_bwd=bool(is_bwd)), metadata=meta, ad_phase=ADPhase.BACKWARD if is_bwd else None, epilogue_op_kinds=tuple(map(PointwiseKind, ek)))

def lift_pointwise_to_tile_ir(numel: int, op_kind: PointwiseKind = PointwiseKind.ADD, *, rows: int = 1, cols: int | None = None, in_atom: TensorAtom = TensorAtom.BF16, out_atom: TensorAtom = TensorAtom.BF16, alpha: float = 1.0, beta: float = 0.0, epilogue_ops: tuple[EpilogueNode, ...] = (), expr: ScalarExpr | None = None, broadcast_mod: int = 0, is_bwd: bool = False, bwd_of: PointwiseKind | None = None, name: str | None = None) -> TileMonoidProgram:
    R, C = max(1, int(rows)), max(1, int(cols) if cols is not None else int(numel))
    ia, oa, eops = validate_library_compute_atom(in_atom), validate_library_compute_atom(out_atom), tuple(epilogue_ops)
    op = PointwiseKind(op_kind)
    eff_bwd = is_bwd or op in (PointwiseKind.POINTWISE_BWD, PointwiseKind.BIAS_BWD)
    forward = PointwiseKind.BIAS if op is PointwiseKind.BIAS_BWD else op
    eff_bwd_of = (bwd_of or forward) if eff_bwd else None
    if expr is not None:
        pw_expr = expr
    elif eff_bwd_of is PointwiseKind.BIAS:
        pw_expr = scalar_expr_from_op(PointwiseKind.COPY)
    else:
        pw_expr = scalar_expr_from_op(eff_bwd_of or op, is_bwd=eff_bwd, alpha=float(alpha), beta=float(beta))
    if eff_bwd:
        op = PointwiseKind.POINTWISE_BWD
    eff_bmod = int(broadcast_mod) if int(broadcast_mod) > 0 else (C if op == PointwiseKind.BIAS_ADD else 0)
    pw_op = PointwiseOp(expr=pw_expr, broadcast_mod=eff_bmod, is_bwd=eff_bwd, bwd_of=eff_bwd_of)
    in_names = ("X", "Y", "U", "V")
    inputs: tuple[TensorType, ...] = tuple(
        _uniform_tensor(in_names[i] if i < len(in_names) else f"IN{i}", (1, R, C), ia)
        for i in range(max(1, len(pw_op.input_vars)))
    )
    tOut = _uniform_tensor("Z", (1, R, C), oa)
    fold = MonoidFoldNode("pointwise_map", "elem_blk", 1, 1, _overwrite_monoid(R, C), (MapCoordNode(f"pointwise_{op}", "X", ("row_idx", "col_idx"), op, (("op_kind", op), ("alpha", float(alpha)), ("beta", float(beta))), AffineGuard.bounds(C)),))
    ep = EpilogueNode("pointwise_ep", ("out",), "pointwise_epilogue", (("op_kind", op), ("alpha", float(alpha)), ("beta", float(beta)), ("epilogue_ops", eops), ("epilogue_op_kinds", tuple(e.expr_kind for e in eops))), tOut)
    meta = (("op_kind", op), ("numel", int(numel)), ("alpha", float(alpha)), ("beta", float(beta)), ("epilogue_ops", eops)) + ((("y_mod", eff_bmod),) if eff_bmod > 0 else ())
    return TileMonoidProgram(name or f"pointwise_{op}_r{R}_c{C}", "pointwise", 1, R, C, 1, inputs, fold, ep, pw_op, metadata=meta)

def lift_rope_to_tile_ir(
    rows: int, num_heads: int, head_dim: int, *, inverse: bool = False, atom: TensorAtom = TensorAtom.BF16,
    name: str | None = None, rope_pos: int | None = None, rope_angle_rad: float | None = None,
    rope_base: float = 10000.0, has_table_inputs: bool = True,
) -> TileMonoidProgram:
    R, H, D, a, sign = max(1, int(rows)), max(1, int(num_heads)), max(1, int(head_dim)), validate_library_compute_atom(atom), (-1.0 if inverse else 1.0)
    M, hd = R * H, max(1, D // 2)
    inline_tables = not has_table_inputs and (rope_pos is not None or rope_angle_rad is not None)
    inputs: tuple[TensorType, ...] = (
        (_uniform_tensor("X", (1, M, D), a),)
        if inline_tables
        else (_uniform_tensor("X", (1, M, D), a), _uniform_tensor("cos", (R, hd), TensorAtom.FP32), _uniform_tensor("sin", (R, hd), TensorAtom.FP32))
    )
    meta: list[tuple[str, Any]] = [("rows", R), ("num_heads", H), ("head_dim", D), ("inverse", bool(inverse)), ("rope_sign", sign)]
    rope = RopeSpec(int(rope_pos or 0), rope_angle_rad, float(rope_base)) if inline_tables else None
    fold = MonoidFoldNode("rope_map", "pair_blk", 1, 1, _overwrite_monoid(M, D), (MapCoordNode("rope_so2", "X", ("row_head_idx", "pair_idx"), "rope", (("rows", R), ("num_heads", H), ("head_dim", D), ("inverse", bool(inverse)), ("sign", sign)), AffineGuard.bounds(D)),))
    return TileMonoidProgram(name or f"rope_{'inv_' if inverse else ''}r{R}_h{H}_d{D}", "rope", 1, M, D, 1, inputs, fold, EpilogueNode("rope_ep", ("out",), "rope_epilogue", (("inverse", bool(inverse)), ("head_dim", D)), _uniform_tensor("Y", (1, M, D), a)), FrameCastOp(is_rope=True, rope_inverse=bool(inverse)), rope=rope, metadata=tuple(meta))

def lift_repr_convert_to_tile_ir(rows: int, cols: int, *, src_basis: str = "identity", dst_basis: str = "identity", src_codomain: ExecCodomain = ExecCodomain.BF16, dst_codomain: ExecCodomain = ExecCodomain.BF16, src_gauge: str = "unit", dst_gauge: str = "unit", name: str | None = None) -> TileMonoidProgram:
    R, C = max(1, int(rows)), max(1, int(cols))
    sb, db, sg, dg = (s.strip().lower() for s in (src_basis, dst_basis, src_gauge, dst_gauge))
    sc, dc = src_codomain, dst_codomain
    sa, da = CODOMAIN_TO_ATOM[sc], CODOMAIN_TO_ATOM[dc]
    meta = (("src_basis", sb), ("dst_basis", db), ("src_codomain", sc), ("dst_codomain", dc), ("src_gauge", sg), ("dst_gauge", dg), ("needs_fwht", (sb != db) and ("fwht" in sb or "fwht" in db)), ("needs_gauge", sg != dg), ("needs_quant", sa != da))
    fold = MonoidFoldNode("repr_convert_fold", "tile_blk", 1, 1, _overwrite_monoid(R, C), (MapCoordNode("repr_convert_map", "X", ("row_idx", "col_idx"), "repr_convert", meta, AffineGuard.bounds(C)),))
    return TileMonoidProgram(name or f"repr_convert_{sb}_{sc}_to_{db}_{dc}_r{R}_c{C}", "repr_convert", 1, R, C, 1, (_uniform_tensor("X", (1, R, C), sa, sb),), fold, EpilogueNode("repr_convert_ep", ("out",), "repr_convert_epilogue", (("dst_basis", db), ("dst_codomain", dc), ("dst_gauge", dg)), _uniform_tensor("Y", (1, R, C), da, db)), FrameCastOp(src_basis=sb, dst_basis=db, src_codomain=sc, dst_codomain=dc, src_gauge=sg, dst_gauge=dg), metadata=meta)

def _resolve_transfer_monoid_spec(
    ck: str,
    rows: int,
    cols: int,
    *,
    monoid_kind: MonoidKind | None = None,
    combine_ir: MonoidCombineIR | None = None,
    is_block_scalar_gain: bool = True,
    wy_rank: int | None = None,
    carrier_shapes: tuple[tuple[int, ...], ...] | None = None,
) -> tuple[MonoidSpec, MonoidCombineIR | None]:
    """Resolve full ``(MonoidSpec, MonoidCombineIR)`` for a transfer op without collapsing C1/C2/custom carriers."""
    mon: MonoidSpec
    resolved_cir: MonoidCombineIR | None
    from .algebra import OVERWRITE_COMBINE_IR
    if combine_ir is None:
        kind = MonoidKind(monoid_kind) if monoid_kind else CollectiveAlgebra(ck).default_monoid
        combine_ir = builtin_combine_ir(MonoidKind.OVERWRITE if kind is MonoidKind.NONE else kind)
    if combine_ir == OVERWRITE_COMBINE_IR:
        mon, resolved_cir = _overwrite_monoid(rows, cols), None
    else:
        resolved_cir = combine_ir
        if combine_ir == SUM_COMBINE_IR:
            mon = sum_monoid(rows, cols)
        elif combine_ir == ONLINE_SOFTMAX_COMBINE_IR:
            mon = online_softmax_monoid(rows, cols)
        elif combine_ir == ONLINE_LSE_COMBINE_IR:
            mon = online_lse_monoid(rows)
        elif combine_ir == WELFORD_COMBINE_IR:
            mon = welford_monoid(rows)
        elif combine_ir == GUMBEL_MAX_COMBINE_IR:
            mon = gumbel_max_monoid(rows)
        elif combine_ir == AFFINE_SCAN_COMBINE_IR:
            mon = affine_scan_monoid(cols, is_block_scalar_gain=is_block_scalar_gain)
        elif combine_ir == MATRIX_SCAN_COMBINE_IR:
            mon = matrix_scan_monoid(rows, cols, wy_rank=wy_rank)
        else:
            mon = custom_monoid(
                combine_ir, rows, dv=cols,
                name="_".join(combine_ir.scalar_carriers) or "custom_stream",
                carrier_shapes=carrier_shapes,
            )
    if carrier_shapes:
        mon = replace(mon, carrier_shapes=carrier_shapes)
    return mon, resolved_cir


def lift_transfer_to_tile_ir(
    collective_kind: CollectiveAlgebra,
    rows: int,
    cols: int,
    world_size: int = 1,
    *,
    in_atom: TensorAtom = TensorAtom.BF16,
    out_atom: TensorAtom | None = None,
    in_basis: str = "id",
    out_basis: str | None = None,
    wire_codec: CodecExpr | None = None,
    wire_codec_expr: CodecExpr | None = None,
    is_linear_homomorphic: bool = True,
    collective_spec: ClusterCollectiveSpec | None = None,
    extra_meta: tuple[tuple[str, Any], ...] = (),
    monoid_kind: MonoidKind | None = None,
    combine_ir: MonoidCombineIR | None = None,
    is_block_scalar_gain: bool = True,
    wy_rank: int | None = None,
    carrier_shapes: tuple[tuple[int, ...], ...] | None = None,
    name: str | None = None,
) -> TileMonoidProgram:
    R, C, ws = max(1, int(rows)), max(1, int(cols)), max(1, int(world_size))
    ck = CollectiveAlgebra(collective_kind or CollectiveAlgebra.ALL_REDUCE)
    oa, ob = (out_atom if out_atom is not None else in_atom), (out_basis if out_basis is not None else in_basis)
    em_d = dict(extra_meta)
    eff_cir = combine_ir if combine_ir is not None else (em_d.get("combine_ir") if isinstance(em_d.get("combine_ir"), MonoidCombineIR) else None)
    raw_em_mk = em_d.get("monoid_kind", em_d.get("monoid"))
    eff_mk = monoid_kind if monoid_kind is not None else (MonoidKind(raw_em_mk) if raw_em_mk is not None else None)
    eff_bsg = bool(em_d.get("is_block_scalar_gain", is_block_scalar_gain))
    raw_cs = carrier_shapes if carrier_shapes is not None else em_d.get("carrier_shapes")
    eff_cs: tuple[tuple[int, ...], ...] | None = (
        tuple(tuple(int(d) for d in sh) for sh in raw_cs) if isinstance(raw_cs, (tuple, list)) and raw_cs else None
    )
    mon, resolved_cir = _resolve_transfer_monoid_spec(
        ck, R, C, monoid_kind=eff_mk, combine_ir=eff_cir, is_block_scalar_gain=eff_bsg, wy_rank=wy_rank, carrier_shapes=eff_cs,
    )
    is_red = mon.combine_kind != MonoidKind.OVERWRITE
    prog_name = name or f"transfer_{ck}_w{ws}_r{R}_c{C}"
    meta_list: list[tuple[str, Any]] = [
        ("op_family", "transfer"),
        ("collective_kind", ck),
        ("monoid_kind", mon.combine_kind),
        ("world_size", ws),
        ("is_linear_homomorphic", bool(is_linear_homomorphic)),
    ]
    if resolved_cir is not None:
        meta_list.append(("combine_ir", resolved_cir))
    if wire_codec is not None:
        meta_list.append(("wire_codec", wire_codec_expr or wire_codec))
    if wire_codec_expr is not None:
        meta_list.append(("wire_codec_expr", wire_codec_expr))
    if extra_meta:
        meta_list.extend(extra_meta)
    meta = tuple(meta_list)
    k_red = ws if is_red else 1
    fold = MonoidFoldNode(f"{prog_name}_fold", "rank_blk", k_red, 1, mon, (MapCoordNode(f"{prog_name}_map", "X", ("row_idx", "col_idx"), "transfer", meta, AffineGuard.bounds(C)),))
    ep = EpilogueNode(f"{prog_name}_ep", mon.carrier_names if mon.carrier_names else ("out",), "transfer_epilogue", meta, _uniform_tensor("Y", (1, R, C), oa, ob))
    return TileMonoidProgram(prog_name, "transfer", 1, R, C, k_red, (_uniform_tensor("X", (1, R, C), in_atom, in_basis),), fold, ep, TransferOp(collective_kind=ck, combine=resolved_cir), collective_spec=collective_spec, metadata=meta)

def lift_paged_attention_to_tile_ir(
    batch: int, num_q_heads: int, num_kv_heads: int, head_dim: int, max_seq_len: int, page_size: int = 16, *,
    causal: bool = True, softcap: float = 0.0, q_len: int = 1, window_size: int = 0, save_lse: bool = False,
    d_v: int | None = None, scale: float | None = None, atom: TensorAtom = TensorAtom.BF16, kv_atom: TensorAtom | None = None,
    fp_contract: FpContract = FpContract.FMA_FUSED, offsets_buf: str = "kv_cu_seqlens",
    counts_buf: str = "kv_seq_lens", page_table_buf: str = "block_tables", name: str | None = None,
    index_gather: IndexGatherSpec | None = None,
) -> TileMonoidProgram:
    B, Hq, Hkv, D, S, P, Q = max(1, int(batch)), max(1, int(num_q_heads)), max(1, int(num_kv_heads)), max(1, int(head_dim)), max(1, int(max_seq_len)), max(1, int(page_size)), max(1, int(q_len))
    V = int(d_v or D)
    tb, kva, sc = B * Hq, (kv_atom if kv_atom is not None else atom), (float(scale) if scale is not None else 1.0 / math.sqrt(float(D)))
    pa = kva if kva in (TensorAtom.FP8_E4M3, TensorAtom.INT8_SYM, TensorAtom.NVFP4_E2M1, TensorAtom.INT4_SYM) else TensorAtom.BF16
    tQ, tK, tV, tP, tO = _uniform_tensor("Q", (tb, Q, D), atom), _uniform_tensor("K_paged", (tb, S, D), kva), _uniform_tensor("V_paged", (tb, S, V), kva), _uniform_tensor("P", (tb, Q, S), pa), _uniform_tensor("O", (tb, Q, V), TensorAtom.BF16)
    cd = (S - Q + 1) if Q < S else 1
    g = AffineGuard.combine(AffineGuard.bounds(S), *([AffineGuard.causal(cd)] if causal else ()), *([AffineGuard.window(int(window_size))] if int(window_size) > 0 else ()))
    smod = MapCoordNode("S_mod_paged", "S_qk_paged", ("q_idx", "kv_page_idx", "page_off"), "score_mod", (("scale", sc), ("softcap", float(softcap)), ("causal", bool(causal)), ("causal_diag", int(cd)), ("window_size", int(window_size)), ("page_size", P)), g, fp_contract)
    fold = MonoidFoldNode("paged_kv_fold", "kv_page_blk", S, max(P, 64), online_softmax_monoid(Q, V), (ContractNode("S_qk_paged", tQ, tK, Q, S, D, fp_contract=fp_contract), smod, ContractNode("O_pv_paged", tP, tV, Q, V, S, fp_contract=fp_contract)))
    ep = EpilogueNode("paged_norm_lse", ("acc_o", "row_max", "row_sum"), "normalize_lse", (("save_lse", bool(save_lse)), ("paged_kv", True), ("page_size", P)), tO)
    ind = IndirectTileDomain("paged_kv", B, RaggedExtent(offsets_buf, counts_buf, S, B * S), page_table_buf, P, page_table_buf, "", "forward")
    meta = (("batch_seqs", B), ("num_q_heads", Hq), ("num_kv_heads", Hkv), ("gqa_ratio", max(1, Hq // Hkv)), ("D_k", D), ("D_v", V), ("max_seq_len", S), ("page_size", P), ("max_pages_per_seq", math.ceil(S / P)), ("causal", bool(causal)), ("window_size", int(window_size)), ("softcap", float(softcap)), ("save_lse", bool(save_lse)), ("p_atom", int(pa)))
    if index_gather is not None:
        meta += (("index_gather", index_gather),)
    return TileMonoidProgram(name or f"paged_attn_b{B}_hq{Hq}_hkv{Hkv}_d{D}_s{S}_p{P}", "paged_attention", tb, Q, V, S, (tQ, tK, tV), fold, ep, Stream2COp(combine=ONLINE_SOFTMAX_COMBINE_IR, has_index_gather=True), metadata=meta, indirect_domain=ind)

# 4. IR -> IR Elaboration Passes (Strata, Split-Reduce, Affine, Swizzle, Tokens)

def _cu_supports_hw_oob_zero(cu: ComputeUnitArch) -> bool: return bool(cu.supports_hw_oob_zero)

def pass_elaborate_multi_stratum_domains(prog: TileMonoidProgram, node: NodeArch) -> TileMonoidProgram:
    cu = node.primary_cu
    nb: list[ContractNode | MapCoordNode] = []
    for item in prog.fold.body:
        if not isinstance(item, ContractNode): nb.append(item); continue
        ls_s = sorted((s for s in (item.lhs.domain.strata or (StratumSpec(0, item.k, TensorAtom.BF16),)) if int(s.col_extent) > 0), key=lambda s: (int(s.col_start), int(s.col_extent)))
        rs_s = sorted((s for s in (item.rhs.domain.strata or (StratumSpec(0, item.k, TensorAtom.BF16),)) if int(s.col_extent) > 0), key=lambda s: (int(s.col_start), int(s.col_extent)))
        max_k = max(int(item.k), max((int(s.col_start) + int(s.col_extent) for s in ls_s), default=0), max((int(s.col_start) + int(s.col_extent) for s in rs_s), default=0))
        if len(ls_s) == 1 and int(ls_s[0].col_start) == 0 and int(ls_s[0].col_extent) != max_k and max_k > 0: ls_s = [replace(ls_s[0], col_extent=max_k)]
        if len(rs_s) == 1 and int(rs_s[0].col_start) == 0 and int(rs_s[0].col_extent) != max_k and max_k > 0: rs_s = [replace(rs_s[0], col_extent=max_k)]
        ops: list[StratumMmaOp] = []
        i, j = 0, 0
        while i < len(ls_s) and j < len(rs_s):
            ls, rs = ls_s[i], rs_s[j]
            l_lo, l_hi, r_lo, r_hi = int(ls.col_start), int(ls.col_start) + int(ls.col_extent), int(rs.col_start), int(rs.col_start) + int(rs.col_extent)
            if (ov_hi := min(l_hi, r_hi)) > (ov_lo := max(l_lo, r_lo)):
                validate_library_compute_atom(ls.atom); validate_library_compute_atom(rs.atom)
                hw_op = _stratum_pair_hw_operand(ls.atom, rs.atom)
                ops.append(StratumMmaOp(len(ops), ov_lo, ov_hi - ov_lo, ls.atom, rs.atom, hw_op, cu.mma_for(hw_op), int(rs.scale_group or ls.scale_group), ls.basis if ls.basis != "id" else rs.basis))
            if l_hi <= r_hi: i += 1
            if r_hi <= l_hi: j += 1
        nb.append(replace(item, stratum_ops=tuple(ops)))
    return replace(prog, fold=replace(prog.fold, body=tuple(nb)), arch_name=node.sku_id)

def _solve_monoid_split_factor(prog: TileMonoidProgram, node: NodeArch, bm: int, bn: int, bk: int) -> int:
    mon, meta = prog.monoid, dict(prog.metadata)
    if not mon.is_associative or meta.get("sym_upper_mirror", False) or meta.get("save_lse", False): return 1
    ncus, tgt = max(1, int(node.total_cus)), max(1, int(node.total_cus)) * max(1, min(2, int(node.primary_cu.max_resident_tgs_per_cu)))
    dlen, mchk = prog.fold.domain_extent, max(256, bk * 4)
    if prog.is_two_contract_stream:
        btgs = prog.batch * math.ceil(prog.m / max(1, bm))
        if int(meta.get("window_size", 0)) > 0: dlen = min(dlen, int(meta["window_size"]))
    elif mon.alg_class == ALG_C0_COMM and prog.has_contraction: btgs = prog.batch * math.ceil(prog.m / max(1, bm)) * math.ceil(prog.n / max(1, bn))
    elif mon.alg_class in (ALG_C1_LIFTED, ALG_C2_INTERVAL): btgs = prog.batch * math.ceil(prog.m / max(1, bm))
    else: return 1
    max_s = min(16, max(1, dlen // mchk))
    if btgs >= tgt or max_s <= 1: return 1
    des, best, cand = math.ceil(tgt / max(1, btgs)), 1, 2
    while cand <= max_s and cand <= des * 2:
        if (dlen // cand) >= mchk and (btgs * cand) <= ncus * 4: best = cand
        cand *= 2
    return best

@dataclass(frozen=True)
class SplitReductionPlan:
    original_prog: TileMonoidProgram; splits: int; axis: str; partition_ranges: tuple[tuple[int, int], ...]
    stage1_partial_prog: TileMonoidProgram; stage2_combine_prog: TileMonoidProgram; monoid: MonoidSpec; is_ordered_interval: bool = False

def pass_split_reduction_axis(prog: TileMonoidProgram, splits: int, *, axis: str | None = None) -> SplitReductionPlan:
    ns, mon = int(splits), prog.monoid
    if ns < 1 or not mon.is_associative: raise ValueError(f"Cannot split monoid {mon.combine_kind!r} with splits={splits}")
    ax, dext = str(axis or prog.fold.axis), max(0, int(prog.fold.domain_extent))
    chk = max(1, math.ceil(dext / ns)) if dext > 0 else 0
    rngs = tuple((min(s * chk, dext), min((s + 1) * chk, dext)) for s in range(ns))
    B, M, N, mk, is_ord, om = int(prog.batch), int(prog.m), int(prog.n), mon.combine_kind, bool(mon.requires_contiguous_intervals), dict(prog.metadata)
    fp32 = lambda nm, sh: _uniform_tensor(nm, sh, TensorAtom.FP32)
    cir = mon.resolved_combine_ir
    from .algebra import ONLINE_LSE_COMBINE_IR, classify_monoid_algebra
    mp = classify_monoid_algebra(cir if cir is not None else mk)
    s2_in: tuple[TensorType, ...]
    if mp.is_sum_like and len(mon.carrier_names) <= 1:
        sum_sh = tuple(int(d) for d in mon.carrier_shapes[0]) if (mon.carrier_shapes and len(mon.carrier_shapes) == 1) else (M, N)
        s2_in, s1_out = (t := fp32("PARTIAL", (B, ns, *sum_sh)),), t
    elif mp.is_online_softmax:
        s1_out = fp32("PARTIAL_O", (B, ns, M, int(om.get("D_v", N)))); s2_in = (s1_out, fp32("PARTIAL_LSE", (B, ns, M)))
    elif cir is not None and cir == ONLINE_LSE_COMBINE_IR:
        s1_out = fp32("PARTIAL_LSE", (B, ns, M)); s2_in = (s1_out,)
    elif mon.carrier_names and mon.carrier_shapes and len(mon.carrier_names) == len(mon.carrier_shapes):
        # Structural carrier synthesis directly from MonoidSpec / MonoidCombineIR carriers
        c_tensors = tuple(
            fp32(f"PARTIAL_{str(cname).upper()}", (B, ns, *(int(d) for d in csh)))
            for cname, csh in zip(mon.carrier_names, mon.carrier_shapes)
        )
        s2_in = c_tensors
        s1_out = c_tensors[-1] if (cir is not None and cir.has_vector_carrier) else c_tensors[0]
    else:
        sc_names = tuple(cir.scalar_carriers) if cir is not None else ()
        c_list = [fp32(f"PARTIAL_{sn.upper()}", (B, ns, M)) for sn in sc_names]
        if cir is not None and cir.has_vector_carrier:
            c_list.append(fp32(f"PARTIAL_{str(cir.vector_carrier_name).upper()}", (B, ns, M, max(1, N))))
        s2_in = tuple(c_list) if c_list else (fp32("PARTIAL_CARRIER", (B, ns, M, max(1, N))),)
        s1_out = s2_in[-1]
    sh_m = {"split_factor": ns, "split_axis": ax, "split_chunk": chk, "split_domain_extent": dext, "split_partition_ranges": rngs, "is_ordered_interval": is_ord}
    s1_m = {**om, **sh_m, "split_stage": 1, "deferred_epilogue": True}
    for kd in ("has_bias", "has_accum", "act", "activation", "act_kind", "epilogue", "epilogue_ops", "epilogue_op_kinds", "direct_ring_publish", "publish_mode", "publish") + (("softcap", "alpha", "scale") if mp.is_sum_like else ()):
        s1_m.pop(kd, None)
    s1 = replace(prog, split_stage=SplitStage.PARTIAL, epilogue_op_kinds=(), name=f"{prog.name}_split{ns}_stage1", fold=replace(prog.fold, name=f"{prog.fold.name}_split{ns}_s1", axis=ax, split_factor=ns, requires_combine=True), epilogue=EpilogueNode(f"{prog.epilogue.name}_partial_carrier", mon.carrier_names, "store_partial_carrier", (("splits", ns), ("deferred_epilogue", True), ("original_epilogue_kind", prog.epilogue.expr_kind)), s1_out, out_types=s2_in), metadata=tuple(s1_m.items()), uniform_values=(), lane_values=(), async_schedule=(), alias_slices=(), sram_layouts=(), pareto_frontier=(), selected_plan=None)
    s2 = replace(prog, split_stage=SplitStage.FINAL, name=f"{prog.name}_split{ns}_stage2", k=ns, inputs=s2_in, fold=MonoidFoldNode(f"{prog.fold.name}_split{ns}_combine", "split_idx", ns, ns, mon, (), 1, (), False), epilogue=prog.epilogue, metadata=tuple({**om, **sh_m, "split_stage": 2}.items()), indirect_domain=None, dual_view_kv=None, weight_codec=None, kv_codec=None, uniform_values=(), lane_values=(), async_schedule=(), alias_slices=(), sram_layouts=(), pareto_frontier=(), selected_plan=None)
    return SplitReductionPlan(prog, ns, ax, rngs, s1, s2, mon, is_ord)

def pass_split_affine_domains(prog: TileMonoidProgram, node: NodeArch) -> TileMonoidProgram:
    hw_oob, tsz = _cu_supports_hw_oob_zero(node.primary_cu), (prog.selected_plan.bk if prog.selected_plan else max(1, prog.fold.tile_size))
    gs = [it.guard for it in prog.fold.body if isinstance(it, MapCoordNode)]
    comb = AffineGuard.combine(*gs) if gs else AffineGuard.bounds(prog.fold.domain_extent)
    q_hi, only_b = min(prog.m, prog.selected_plan.bm if prog.selected_plan else 64), (comb.kind == GuardKind.BOUNDS) and (prog.indirect_domain is None)
    runs: list[DomainPartition] = []
    for t in range(max(1, math.ceil(prog.fold.domain_extent / tsz))):
        reg = comb.evaluate_tile(0, q_hi, t * tsz, (t + 1) * tsz)
        msk = (reg == TileRegion.BOUNDARY) and not (only_b and hw_oob)
        if runs and runs[-1].region == reg and runs[-1].needs_mask == msk: runs[-1] = replace(runs[-1], tile_end=t + 1)
        else: runs.append(DomainPartition(reg, t, t + 1, msk, hw_oob and (reg == TileRegion.BOUNDARY)))
    return replace(prog, fold=replace(prog.fold, domain_partitions=tuple(runs)))

@lru_cache(maxsize=512)
def solve_zero_conflict_swizzle(row_bytes: int, sram_banks: int, bank_width_bytes: int, access_bytes: int = 16) -> tuple[int, int, int, int]:
    base = max(2, int(round(math.log2(max(4, access_bytes)))))
    shift = max(base + 1, int(round(math.log2(max(access_bytes * 2, row_bytes)))))
    max_b = min(3, max(0, int(round(math.log2(max(1, sram_banks * bank_width_bytes)))) - base))
    nr, epr = min(8, max(2, (sram_banks * bank_width_bytes) // max(access_bytes, 1))), max(1, row_bytes // 2)
    coords, best = [(r, 0) for r in range(nr)], (0, base, shift, nr)
    for bits in range(max_b + 1):
        deg = LayoutMorphism((nr, epr), (epr, 1), 2, bits, base, shift).bank_conflict_degree(sram_banks, bank_width_bytes, coords)
        if deg < best[3]: best = (bits, base, shift, deg)
        if deg == 1: return best
    return best

def pass_solve_sram_swizzle(prog: TileMonoidProgram, node: NodeArch) -> TileMonoidProgram:
    cu, p = node.primary_cu, prog.selected_plan
    bm, bn, bk = (p.bm, p.bn, p.bk) if p else (64, 64, 64)
    is_2c = prog.is_two_contract_stream
    if is_2c:
        dk_m, dv_m = prog.attention_dims
    workspace = _attention_workspace(prog, node, bm, bn, bk, dk_m, p.num_subgroups) if is_2c and p and p.lowering_isa == LoweringISA.APPLE_NAX else None
    cnodes, existing, out = [n for n in prog.fold.body if isinstance(n, ContractNode)], dict(prog.sram_layouts), []
    for idx, inp in enumerate(prog.inputs):
        bpe = max(1, int(math.ceil(_domain_avg_bpe(inp.domain))))
        if workspace and idx in (1, 2):
            rows, cols, bpe = bk, (workspace.dk_chunk or dk_m) if idx == 1 else bn, 2
        elif is_2c: rows, cols = (bm, int(inp.shape[-1]) if inp.shape else dk_m) if idx == 0 else (bk, int(inp.shape[-1]) if inp.shape else (dk_m if idx == 1 else dv_m))
        elif cnodes:
            c0 = cnodes[0]
            if inp == c0.lhs or (idx == 0 and inp != c0.rhs): rows, cols = bm, bk
            elif inp == c0.rhs or idx == 1: rows, cols = bn, bk
            else: rows, cols = (min(bm, max(1, int(inp.shape[-2]))) if len(inp.shape) >= 2 else 1), (min(bk, max(1, int(inp.shape[-1]))) if inp.shape else bk)
        else:
            rows, cols = ((min(bm, max(1, int(inp.shape[-2]))), min(bk, max(1, int(inp.shape[-1])))) if len(inp.shape) >= 2 else ((1, min(bk, max(1, int(inp.shape[0])))) if len(inp.shape) == 1 else (bm, bk)))
        bits, base, shift = (int(p.swizzle_bits), int(p.swizzle_base), int(p.swizzle_shift)) if p is not None else solve_zero_conflict_swizzle(max(32, cols * bpe), cu.sram_banks, cu.sram_bank_width_bytes, 16)[:3]
        skey = f"s_{inp.name}"; prev_lm = existing.get(skey)
        out.append((skey, LayoutMorphism((rows, cols), (cols, 1), bpe, bits, base, shift, int(prev_lm.offset_bytes) if prev_lm is not None else 0)))
    return replace(prog, sram_layouts=tuple(out))

def pass_elaborate_uniformity_and_lifetimes(prog: TileMonoidProgram, node: NodeArch) -> TileMonoidProgram:
    cu, hw_oob, p = node.primary_cu, _cu_supports_hw_oob_zero(node.primary_cu), prog.selected_plan
    st, bm, bn, bk = (p.stages, p.bm, p.bn, p.bk) if p else (2, 64, 64, 64)
    u_v = ["batch_idx", "tile_m_idx", "tile_n_idx", "split_idx", "k_tile_iter", "phase_bit"]
    l_v = list(prog.fold.monoid.carrier_names) + [it.name for it in prog.fold.body] + [prog.epilogue.name]
    if (ind := prog.indirect_domain) is not None:
        u_v.extend(["group_idx", ind.ragged_extent.offsets_buf, ind.ragged_extent.counts_buf] + ([ind.page_table_buf] if ind.page_table_buf else []))
        l_v.extend(b for b in (ind.gather_indices_buf, ind.scatter_indices_buf) if b and b != ind.page_table_buf)
    bs = max(1024, (bm + bn) * bk)
    toks = [TileStageToken(f"tok_stage{s}_p0", s, 0, f"sram_ring_{s}", s * bs, bs) for s in range(st)]
    a_ops = [AsyncOp(TokenOp.ASYNC_LOAD, t, uses_hw_oob_zero=hw_oob) for t in toks] + [AsyncOp(TokenOp.AWAIT_TOKEN, t, uses_hw_oob_zero=hw_oob) for t in toks]
    verify_linear_tokens(a_ops)
    mon = prog.monoid
    if prog.is_two_contract_stream:
        sb = max(256, (bm * bk * 4) // max(1, cu.warp_size))
        al = [AliasSlice("reg", "acc_s_f32", 0, sb, 0, 2), AliasSlice("reg", "rP_packed", 0, sb // 2, 2, 4), AliasSlice("reg", "acc_o_f32", sb, sb * 2, 0, 5)]
        if p and p.q_in_regs:
            qb = bm * prog.attention_dims[0] * 2
            al.extend([AliasSlice("sram", "sQ_prologue", 0, qb, 0, 1), AliasSlice("sram", "sK_ring0", 0, qb, 1, 5)])
    elif mon.alg_class == ALG_C2_INTERVAL:
        sb = max(256, (bm * max(4, mon.aux_bytes_per_row) + bm * bn * 4) // max(1, cu.warp_size))
        al = [AliasSlice("reg", "scan_carrier_f32", 0, sb, 0, 3), AliasSlice("reg", "scan_readout", 0, max(128, sb // 2), 3, 4)]
    elif mon.alg_class == ALG_C1_LIFTED:
        ab = max(256, bm * max(8, mon.aux_bytes_per_row))
        al = [AliasSlice("reg", f"{mon.combine_kind}_stats_f32", 0, ab, 0, 3), AliasSlice("reg", "epilogue_out", 0, max(128, ab // 2), 3, 4)]
    else:
        ab = max(256, (bm * bn * 4) // max(1, cu.warp_size * (p.num_subgroups if p else 4)))
        al = [AliasSlice("reg", "acc_f32", 0, ab, 0, 3), AliasSlice("reg", "epilogue_out", 0, ab // 2, 3, 4)]
    verify_disjoint_aliases(al)
    return replace(prog, uniform_values=tuple(u_v), lane_values=tuple(l_v), async_schedule=tuple(a_ops), alias_slices=tuple(al))

# 5. Reflective Multi-ISA Pareto Tile Plan Selector


from .codec_algebra import CodecExpr, RadixSpec as MixedRadixSpec
from .codec_micro_ir import (
    CodecPage, CodecTransducerSpec, TransducerProduct, describe_transducer_footprint,
    lift_domain_to_codec_expr, lower_codec_to_transducer, sm120_stratum_mma,
)

def _effective_contraction_codec(prog: TileMonoidProgram, is_2c: bool) -> Any:
    if is_2c:
        return prog.kv_codec
    if prog.weight_codec is not None:
        return prog.weight_codec
    return lift_domain_to_codec_expr(prog.inputs[1].domain) if len(prog.inputs) >= 2 else None

_apple_ane_tflops = lambda n: max(0.0, float(es.peak_fp16_tflops)) if (es := n.engine_spec("ane")) is not None else (max(0.0, float(ex)) if (ex := getattr(n, "ane_tflops", None)) is not None else 0.0)
_apple_sme2_tflops = lambda n: max(0.0, float(es.peak_fp16_tflops)) if (es := n.engine_spec("sme2")) is not None else (max(0.0, float(ex)) if (ex := getattr(n, "cpu_sme2_tflops", None)) is not None else 0.0)

@dataclass(frozen=True)
class CanonicalEpiloguePlan:
    """Single canonical elaborated epilogue representation shared across IR, dispatch, and emitters."""
    act: ActivationKind | None; alpha: float; beta: float; softcap: float; has_bias: bool; has_residual: bool
    ortho_transform: Any; emit_fwht64: bool; walsh_row: int; skip_fwht: bool
    direct_ring_publish: bool; is_identity: bool; is_scalar_only: bool; has_non_trivial_ops: bool
    rad_sign_mask: int = 0; has_fwht64: bool = False; scalar_expr: Any = None
    quantizes_i8: bool = False; quantizes_fp8: bool = False

    @property
    def scale(self) -> float: return self.alpha

def _monoid_is_had64_homomorphic(monoid: MonoidSpec) -> bool:
    mp = classify_monoid_algebra(monoid.resolved_combine_ir)
    return (mp.is_linear_scalar and not mp.is_welford) or (mp.is_affine_scan and bool(monoid.is_block_scalar_gain))

def _is_hw_unary_act(name: str) -> bool:
    return name in (ScalarUnaryOp.SILU, ScalarUnaryOp.GELU, ScalarUnaryOp.RELU, ScalarUnaryOp.TANH)

def resolve_canonical_epilogue(prog: TileMonoidProgram, epilogue_expr: Any = None) -> CanonicalEpiloguePlan:
    """Resolve all epilogue parameters, activations, FWHT64 flags, and eligibility predicates once."""
    ep, meta, expr_k = dict(prog.epilogue.params), dict(prog.metadata), prog.epilogue.expr_kind
    raw_ops = [x for src in (ep.get("ops"), ep.get("epilogue_ops"), ep.get("epilogue_op_kinds"), meta.get("epilogue_ops"), prog.epilogue_op_kinds) if src for x in (src if isinstance(src, (tuple, list)) else (src,))]
    op_kinds = tuple(dict.fromkeys(PointwiseKind(k) for item in raw_ops if (k := getattr(item, "expr_kind", item))))
    _al = lambda d: float(d["alpha"]) if d.get("alpha") is not None else (float(d["scale"]) if d.get("scale") is not None else 1.0)
    if prog.is_two_contract_stream or prog.is_c1_row_fold or (not prog.has_contraction and not prog.is_elementwise_map and not prog.is_interval_scan):
        alpha, softcap = _al(ep), float(ep.get("softcap", 0.0) or 0.0)
    elif prog.is_elementwise_map:
        alpha, softcap = 1.0, 0.0
    else:
        alpha = ep_a if (ep_a := _al(ep)) != 1.0 else _al(meta)
        softcap = ep_sc if (ep_sc := float(ep.get("softcap", 0.0) or 0.0)) != 0.0 else float(meta.get("softcap", 0.0) or 0.0)
    beta = float(ep.get("beta", meta.get("beta", 0.0)) or 0.0)
    has_bias = bool(ep.get("has_bias", False)) or bool(meta.get("has_bias", False))
    has_residual = bool(ep.get("has_residual", False)) or bool(meta.get("has_residual", False)) or bool(ep.get("has_accum", False)) or bool(meta.get("has_accum", False)) or (beta != 0.0)
    ortho_transform = ep.get("ortho_transform", meta.get("ortho_transform", None))
    eff_act = next((ActivationKind(src[key] or ActivationKind.NONE) for src in (ep, meta)
                    for key in ("act", "activation", "act_kind") if key in src), ActivationKind.NONE)
    if prog.indirect_domain is not None and prog.indirect_domain.mode is IndirectMode.GROUPED_MOE:
        step = next((dict(n.params) for n in prog.fold.body if isinstance(n, MapCoordNode)), {})
        eff_act = next((ActivationKind(src["activation"] or ActivationKind.NONE)
                        for src in (ep, step, meta) if "activation" in src), eff_act)
    act_conflict = False
    if _is_hw_unary_act(expr_k):
        if not eff_act: eff_act = ActivationKind(expr_k)
        elif eff_act != expr_k: act_conflict = True
    if not eff_act and len(op_kinds) == 1 and _is_hw_unary_act(op_kinds[0]): eff_act = ActivationKind(op_kinds[0])
    walsh_row = int(ep.get("walsh_row", meta.get("walsh_row", 0)) or 0) & 63
    raw_rm = ep.get("rad_sign_mask", meta.get("rad_sign_mask", None))
    has_fwht64 = (
        bool(ep.get("emit_fwht64", meta.get("emit_fwht64", False))) or bool(meta.get("needs_fwht", False))
        or any(op in (PointwiseKind.FWHT64, PointwiseKind.IFWHT64) for op in op_kinds)
        or (ortho_transform == OrthoTransformKind.FWHT64)
        or any(st.basis == "fwht64" for t in (*prog.inputs, *((prog.epilogue.out_type,) if prog.epilogue.out_type is not None else ())) for st in t.domain.strata)
    )
    if raw_rm is not None:
        rad_sign_mask = int(raw_rm) & ((1 << 64) - 1)
    elif has_fwht64:
        from .codec_algebra import RAD_FWHT64_BASIS
        rad_sign_mask = int(RAD_FWHT64_BASIS.rad_sign_mask) & ((1 << 64) - 1)
    else:
        rad_sign_mask = 0
    skip_fwht = bool(ep.get("skip_fwht", meta.get("skip_fwht", False)))
    if prog.fabric_schedule is not None:
        from .codec_algebra import unwrap_codec_transforms
        for edge in getattr(prog.fabric_schedule, "edges", ()):
            if any(b.is_hadamard for b in unwrap_codec_transforms(edge.codec).ortho_bases): has_fwht64 = True
            if edge.skip_encode_fwht or edge.skip_decode_fwht: skip_fwht = True
    if epilogue_expr is not None:
        for st in epilogue_expr.stages():
            pd, op = st.param_dict(), st.op
            if op == PointwiseKind.ORTHO:
                if str(pd.get("kind", "")).lower() == OrthoTransformKind.FWHT64.value:
                    has_fwht64, walsh_row = True, int(pd.get("walsh_row", walsh_row)) & 63
                skip_fwht = skip_fwht or bool(pd.get("skip_fwht", False))
            elif op in (PointwiseKind.WIRE_ENCODE, PointwiseKind.WIRE_DECODE):
                codec = pd.get("codec_expr") or pd.get("wire_codec") or pd.get("codec")
                if isinstance(codec, CodecExpr):
                    has_fwht64 |= any(b.is_hadamard for b in codec.unwrap_transforms().ortho_bases)
                skip_fwht = skip_fwht or bool(pd.get("skip_fwht", False))
            elif op == PointwiseKind.SKIP_FWHT: has_fwht64, skip_fwht = True, bool(pd.get("skip_fwht", True))
            elif op == PointwiseKind.SCALE: alpha *= float(pd.get("scale", pd.get("alpha", pd.get("value", 1.0))))
            elif op == PointwiseKind.SOFTCAP: softcap = float(pd.get("softcap", pd.get("cap", pd.get("value", softcap))))
            elif op in (PointwiseKind.ACT, PointwiseKind.ACTIVATION): eff_act = ActivationKind(pd.get("act", pd.get("kind", eff_act)) or ActivationKind.NONE)
            elif _is_hw_unary_act(op): eff_act = ActivationKind(op)
            elif op in (PointwiseKind.BIAS, PointwiseKind.ADD_BIAS): has_bias = True
            elif op in (PointwiseKind.RESIDUAL, PointwiseKind.ADD_RESIDUAL, PointwiseKind.RESIDUAL_ADD):
                has_residual = True
                if "beta" in pd: beta = float(pd["beta"])
            elif op == PointwiseKind.ROW_OP and bool(pd.get("has_residual", False)): has_residual = True
            elif op == PointwiseKind.MONOID_FOLD and str(pd.get("basis", "")).lower() == "had64": has_fwht64 = skip_fwht = True
            if "softcap" in pd and op != PointwiseKind.SOFTCAP: softcap = float(pd["softcap"])
            if "act" in pd and op not in (PointwiseKind.ACT, PointwiseKind.ACTIVATION): eff_act = ActivationKind(pd["act"] or ActivationKind.NONE)
            if bool(pd.get("skip_fwht", False)): has_fwht64 = skip_fwht = True
    act = ActivationKind(eff_act) if eff_act else None
    if has_residual and beta == 0.0: beta = 1.0
    if skip_fwht and not _monoid_is_had64_homomorphic(prog.monoid): skip_fwht = False
    direct_ring_publish = bool(ep.get("direct_ring_publish", meta.get("direct_ring_publish", False))) or (str(ep.get("publish_mode", meta.get("publish_mode", ""))).strip().upper() == "DIRECT_RING")
    scalar_expr = ep.get("epilogue_expr", meta.get("epilogue_expr", None))
    quantizes_i8 = PointwiseKind.QUANT_I8 in op_kinds
    quantizes_fp8 = PointwiseKind.QUANT_FP8 in op_kinds
    explicit_ifwht = PointwiseKind.IFWHT64 in op_kinds
    emit_fwht64 = bool(has_fwht64 and (explicit_ifwht or not skip_fwht))
    has_non_scalar_stage = has_bias or has_residual or (ortho_transform is not None) or emit_fwht64 or quantizes_i8 or quantizes_fp8
    if scalar_expr is not None:
        is_scalar_only = not has_non_scalar_stage
        is_identity = False
    else:
        is_scalar_only = (not has_non_scalar_stage and not act_conflict and (act is None or _is_hw_unary_act(act)) and all(_is_hw_unary_act(op) for op in op_kinds) and len(op_kinds) <= 1 and (act is None or all(op == act for op in op_kinds)))
        is_identity = is_scalar_only and act is None and not op_kinds and alpha == 1.0 and beta == 0.0 and softcap == 0.0
    return CanonicalEpiloguePlan(act, alpha, beta, softcap, has_bias, has_residual, ortho_transform, emit_fwht64, walsh_row, skip_fwht, direct_ring_publish, is_identity, is_scalar_only, not is_identity, rad_sign_mask, has_fwht64, scalar_expr, quantizes_i8, quantizes_fp8)

def reject_dense_int8_materialization(prog: TileMonoidProgram) -> None:
    """Fail-closed invariant: no contraction or attention may materialize a uniform dense INT8 tensor across all tiles."""
    from .codec_algebra import is_forbidden_dense_int8_codec
    has_c = any(isinstance(n, ContractNode) for n in prog.fold.body)
    wc = prog.weight_codec
    if wc is not None and is_forbidden_dense_int8_codec(wc):
        raise ValueError(f"Forbidden dense INT8 weight_codec materialization on {prog.name!r}: {wc.label()} (compose via MixedRadixPack, BlockSplitSum, SparseOutlierSplit, StreamLutCode, or ResidualCode)")
    kc = prog.kv_codec
    if kc is not None and not prog.is_two_contract_stream and is_forbidden_dense_int8_codec(kc):
        raise ValueError(f"Forbidden dense INT8 kv_codec materialization on {prog.name!r}: {kc.label()}")
    if has_c and wc is None and kc is None:
        for idx_i, inp in enumerate(prog.inputs):
            pg_i = prog.input_pages[idx_i] if idx_i < len(prog.input_pages) else None
            if pg_i is not None and not is_forbidden_dense_int8_codec(pg_i.encoder.source_expr):
                continue
            if len(inp.domain.strata) == 1 and inp.domain.strata[0].atom is TensorAtom.INT8_SYM:
                raise ValueError(f"Forbidden uniform dense INT8_SYM tensor {inp.name!r} across all tiles in {prog.name!r}; compose via MixedRadixPack, BlockSplitSum, SparseOutlierSplit, StreamLutCode, or ResidualCode")


def _resolve_default_exec_codomain(prog: TileMonoidProgram, node: NodeArch, sops: tuple[StratumMmaOp, ...], exec_mode: ExecutionMode, has_c: bool) -> ExecCodomain:
    if not has_c or exec_mode == ExecutionMode.VECTOR: return ExecCodomain.F32
    best = max(((s.col_extent, s.hw_operand) for s in sops if s.mma_spec is not None), default=None, key=lambda x: x[0])
    op = best[1] if best is not None else (_stratum_pair_hw_operand(prog.inputs[0].primary_atom, prog.inputs[1].primary_atom) if (len(prog.inputs) >= 2 and node.supports_mma(_stratum_pair_hw_operand(prog.inputs[0].primary_atom, prog.inputs[1].primary_atom))) else None)
    return (ExecCodomain.BF16 if node.supports_mma(HwOperand.BF16) else ExecCodomain.F32) if op is None else (ExecCodomain.BF16 if op is HwOperand.F16 else ExecCodomain(op.value))

def _pow2_range(lo: int, hi: int) -> tuple[int, ...]:
    vals: list[int] = []
    v = max(1, int(lo))
    while v <= int(hi):
        vals.append(v)
        v <<= 1
    return tuple(vals)

def _program_elem_op_counts(prog: TileMonoidProgram, node: NodeArch) -> tuple[float, float]:
    """Count exact ``(alu_ops, sfu_ops)`` per element structurally from ``prog.op`` / monoid / epilogue."""
    alu_c, sfu_c = 0.0, 0.0
    if isinstance(prog.op, PointwiseOp):
        a, s = prog.op.phase.op_counts() if prog.op.phase else scalar_expr_op_counts(prog.op.expr)
        alu_c += a; sfu_c += s
    elif isinstance(prog.op, FrameCastOp):
        alu_c += 4.0 if prog.op.is_rope else 1.0
    elif isinstance(prog.op, RowFoldOp):
        cir = prog.monoid.resolved_combine_ir
        for ex in (*cir.lift_exprs, *cir.combine_exprs, *cir.finalize_exprs):
            a, s = scalar_expr_op_counts(ex)
            alu_c += a; sfu_c += s
    elif isinstance(prog.op, IndexMapOp):
        alu_c += 2.0
    else:
        alu_c += 1.0
    ep_expr = dict(prog.epilogue.params).get("epilogue_expr", dict(prog.metadata).get("epilogue_expr"))
    if isinstance(ep_expr, ScalarExpr):
        a, s = scalar_expr_op_counts(ep_expr)
        alu_c += a; sfu_c += s
    if bool(dict(prog.metadata).get("needs_fwht", False)):
        alu_c += float(max(1, int(round(math.log2(max(2, int(node.fwht_quantum)))))))
    return (max(1.0, alu_c), sfu_c)


def _op_is_megakernel_lowerable(op: Any, edges: Mapping[str, Any]) -> bool:
    del edges
    isa = getattr(op, "lowering_isa", None)
    if isa not in (LoweringISA.APPLE_NAX, LoweringISA.APPLE_SIMT):
        return False
    prog: TileMonoidProgram | None = getattr(op, "tile_program", None)
    if prog is not None:
        return True
    return bool(str(getattr(op, "op_kind", "")).strip())


def is_megakernel_eligible(
    live_ops: Sequence[Any],
    edges: Mapping[str, Any],
    node: NodeArch,
    *,
    input_names: Sequence[str] = (),
    output_names: Sequence[str] = (),
    writeback_pairs: Sequence[tuple[str, str, int]] = (),
) -> bool:
    del input_names, output_names, writeback_pairs
    if not live_ops or not (node.supports_isa("apple_nax") and node.supports_isa("apple_simt")):
        return False
    for op in live_ops:
        prog = op.tile_program
        if prog is not None and ("nax_activation_transducer" in dict(prog.metadata)
                                 or getattr(op.plan, "exec_mode", "") == ExecutionMode.PER_STRATUM_NAX):
            return False
        if not _op_is_megakernel_lowerable(op, edges):
            return False
    return True


def _nax_frame_words(prog, node, transducer):
    from .nax_activation import activation_streams
    buffers = len(activation_streams(transducer, prog.m)) + transducer.num_input_streams + len(prog.outputs)
    # Device arguments, tid, uint2 group and the cooperative thread count.
    abi_bytes = buffers * air_capability_for_node(node).pointer_bytes + 4 * (1 + 2 + 1)
    return math.ceil(abi_bytes / node.primary_cu.reg_word_bytes)


def _attention_workspace(
    prog: TileMonoidProgram, node: NodeArch, bq: int, bv: int, bkv: int, dk: int, nsg: int,
    extents: tuple[int, ...] | None = None,
) -> StreamingSoftmaxWorkspace:
    from .scheduled_tile_ir import StreamingSoftmaxWorkspace
    ind = prog.indirect_domain
    staged = (ind is not None and ind.mode == IndirectMode.PAGED_KV) or prog.kv_codec is not None or prog.dual_view_kv is not None
    return StreamingSoftmaxWorkspace.schedule(bq, bkv, bv, dk, staged,
                                              extents or air_capability_for_node(node).nax_matrix_extents,
                                              node.primary_cu.usable_sram_bytes, nsg)


def _evaluate_candidate_plan(
    prog: TileMonoidProgram, node: NodeArch, bm: int, bn: int, bk: int, stages: int, num_subgroups: int, q_in_regs: bool, *,
    split_override: int | None = None, exec_mode: ExecutionMode = ExecutionMode.MMA, lowering_isa: LoweringISA,
    transducer: CodecTransducerSpec | None = None, exec_codomain_override: ExecCodomain | None = None,
    use_tg_cache: bool = False, extra_regs: int = 0, max_occ_per_cu: int | None = None,
    stage_budget: int | None = None, nax_frame: int | None = None,
    attention_workspace: StreamingSoftmaxWorkspace | None = None,
) -> ParetoTilePlan | None:
    cu = node.primary_cu
    mon, cnodes = prog.monoid, prog.contracts
    has_c, is_2c = bool(cnodes), prog.is_two_contract_stream
    is_c2, is_elem_map = prog.is_interval_scan, prog.is_elementwise_map
    if lowering_isa is LoweringISA.PYTHON_REF:
        if is_2c:
            dk_p, dv_p = prog.attention_dims
            n_ops = 2.0 * float(prog.batch * prog.m * prog.k * (dk_p + dv_p))
            n_syncs = float(max(1, prog.batch * prog.m * max(1, prog.k)))
        elif is_c2:
            L_p, D_p = max(1, int(prog.fold.domain_extent)), max(1, int(prog.n))
            n_ops = 4.0 * float(prog.batch * L_p * D_p)
            n_syncs = float(max(1, prog.batch * L_p))
        elif not has_c:
            ea_p, es_p = _program_elem_op_counts(prog, node)
            n_ops = (ea_p + es_p) * float(max(1, prog.batch * prog.m * max(prog.n, prog.k)))
            n_syncs = float(max(1, prog.batch * prog.m))
        else:
            n_ops = 2.0 * float(prog.batch * prog.m * prog.n * prog.k)
            n_syncs = float(max(1, prog.batch * prog.m * prog.n))
        py_est_us = n_ops / (node.primary_die.cpu_clock_ghz * 1e3) + n_syncs * node.primary_die.dram_latency_ns * 1e-3
        return ParetoTilePlan(
            f"python_ref_f32_{bm}x{bn}x{bk}_s1_sg1_sk1", bm, bn, bk, 1, 1, 1, False, 0, 0, 0, 0, 0, 1, 1, 0.0,
            round(py_est_us, 3), False, 1, "python_ref", LoweringISA.PYTHON_REF, "f32", 0, (1, 1), 0, False,
            InterDieSyncContract(), False, False, True, 0, 0, 1,
        )
    is_ane, is_sme2 = lowering_isa is LoweringISA.APPLE_ANE, lowering_isa is LoweringISA.APPLE_SME2
    is_offload, threads = (is_ane or is_sme2), num_subgroups * cu.warp_size
    if threads > cu.max_threads_per_tg or threads <= 0: return None
    sops = cnodes[0].stratum_ops if (cnodes and cnodes[0].stratum_ops) else ()
    ac, skip_fwht = _effective_contraction_codec(prog, is_2c), bool(dict(prog.metadata).get("skip_fwht", False))
    if transducer is None and ac is not None:
        transducer = lower_codec_to_transducer(ac, int(prog.k), node, skip_fwht=skip_fwht)
    exec_cd = exec_codomain_override if exec_codomain_override else (
        (transducer.legal_codomains[0] if transducer.legal_codomains else ExecCodomain.BF16) if transducer is not None else _resolve_default_exec_codomain(prog, node, sops, exec_mode, has_c)
    )
    per_stratum = exec_mode == ExecutionMode.PER_STRATUM_NAX
    is_mma_exec = exec_mode in (ExecutionMode.MMA, ExecutionMode.OZAKI_CRT, ExecutionMode.PER_STRATUM_NAX)
    ref: MmaUnitSpec | None = None
    if is_mma_exec and has_c and not is_offload:
        chw_ref = _CODOMAIN_TO_HW_OPERAND[exec_cd]
        ref = cu.mma_for(chw_ref) or next((s.mma_spec for s in sops if s.mma_spec is not None), None) or cu.mma_for(HwOperand.BF16)
        if ref is None or bm < ref.tile_m or bn < ref.tile_n: return None
        if cu.explicit_smem_staging and (not is_2c) and (bk < ref.tile_k or (bk % ref.tile_k) != 0): return None
    warp_grid: tuple[int, int] = (0, 0)
    if cu.explicit_smem_staging and ref is not None:
        from .scheduled_tile_ir import sm120_warp_grid
        if (wg_sm := sm120_warp_grid(bm, bn, num_subgroups, ref.tile_m, ref.tile_n)) is None:
            if lowering_isa is LoweringISA.SM120_TC and not is_2c: return None
            warp_grid = (num_subgroups, 1)
        else: warp_grid = wg_sm
    use_vec_4sg, vector_lanes = False, 0
    if isinstance(prog.op, FrameCastOp) and not prog.op.is_rope:
        src_a = prog.inputs[0].primary_atom if prog.inputs else TensorAtom.BF16
        dst_a = prog.epilogue.out_type.primary_atom if prog.epilogue.out_type is not None else src_a
        use_vec_4sg = src_a == TensorAtom.BF16 and dst_a == TensorAtom.BF16 and not bool(dict(prog.metadata).get("needs_gauge", False)) and (int(prog.n) % 64) == 0 and int(num_subgroups) >= 4
        vector_lanes = 2 if use_vec_4sg else 1
    c_bpe = transducer.bpe_bytes if transducer is not None else 0.0
    lut_b = transducer.lut_sram_bytes if transducer is not None else 0
    c_dec_ops = transducer.decode_alu_ops if transducer is not None else 0.0
    fp_contract = None
    vec_pub, full_dv_resident = False, True
    abi_frame_regs = 2 * (len(prog.inputs) + max(1, len(prog.outputs))) + 8
    carrier_regs = max(1, mon.resolved_combine_ir.scalar_carrier_bytes // 4)
    if is_2c:
        dk, dv = prog.attention_dims
        qb, kb, vb = _domain_avg_bpe(prog.inputs[0].domain), (c_bpe if transducer else _domain_avg_bpe(prog.inputs[1].domain)), (c_bpe if transducer else _domain_avg_bpe(prog.inputs[2].domain))
        ar = max(16, mon.resolved_combine_ir.scalar_carrier_bytes * 2)
        sram_b = (bm * bk * 6 + bm * ar + 256 + lut_b) if (not cu.explicit_smem_staging) else ((0 if q_in_regs else int(math.ceil(bm * dk * qb))) + int(math.ceil(stages * bk * (dk * kb + dv * vb))) + bm * ar + stages * 8 + lut_b)
        value_cols = bn if lowering_isa == LoweringISA.APPLE_NAX else dv
        est_regs = min(cu.max_regs_per_thread + 64, math.ceil((bm * value_cols) / threads) + math.ceil((bm * bk) / threads) + (math.ceil((bm * dk * qb / 4.0) / threads) if q_in_regs else 0) + abi_frame_regs + 2 * carrier_regs + 8)
        swz_row = max(32, int(math.ceil(dk * max(0.25, kb))))
        if lowering_isa == LoweringISA.APPLE_SIMT:
            sram_b = lut_b + (dk * 4 if prog.dual_view_kv else 0)
        elif lowering_isa == LoweringISA.APPLE_NAX:
            workspace = attention_workspace or _attention_workspace(prog, node, bm, bn, bk, dk, num_subgroups)
            sram_b = workspace.sram_bytes
            swz_row = 2 * (workspace.cache_width or bk)
        full_dv_resident = bn >= dv and sram_b <= cu.usable_sram_bytes
    elif is_c2:
        sram_b, est_regs, swz_row = lut_b, abi_frame_regs + 2 * carrier_regs, 64
    elif not has_c:
        nf = bool(dict(prog.metadata).get("needs_fwht", False))
        has_row_red = (not is_elem_map)
        tg_cache_b = (int(prog.k if has_row_red else prog.n) * 4) if use_tg_cache else 0
        aux_b = (bm * max(16, mon.resolved_combine_ir.scalar_carrier_bytes)) if prog.is_c1_row_fold else (num_subgroups * 16 if has_row_red else (threads * 4 if nf else 0))
        sram_b = aux_b + tg_cache_b + lut_b
        est_regs = abi_frame_regs + (2 * carrier_regs if has_row_red else 2) + (6 if nf else 0)
        swz_row = 64
    elif is_offload: sram_b, est_regs, swz_row = 0, 0, 64
    elif per_stratum:
        from .scheduled_tile_ir import schedule_stratum_contraction
        schedule = schedule_stratum_contraction(
            transducer, node=node, m=prog.m, n=prog.n, bm=bm, bn=bn,
            sram_bytes=stage_budget or cu.usable_sram_bytes, mma_k=bk)
        sram_b = (schedule.sram_bytes if stage_budget is not None else
                  max((p.stage.minimum_bytes for p in schedule.products), default=0))
        products = _nax_products_work(transducer, node, prog.m, prog.n, math.ceil(prog.m / bm),
                                      math.ceil(prog.n / bn))
        frame = nax_frame if nax_frame is not None else _nax_frame_words(prog, node, transducer)
        est_regs = frame + schedule.accumulator_words(threads) + transducer.peak_live_vregs
        swz_row = bm * 4
    else:
        if transducer is None:
            return None
        ab = _domain_avg_bpe(prog.inputs[0].domain)
        bb = transducer.bpe_bytes
        fp_contract = describe_transducer_footprint(
            transducer, exec_codomain=exec_cd, exec_mode=exec_mode, bm=bm, bn=bn, bk=bk, stages=stages, nsg=num_subgroups,
            m=int(prog.m), n=int(prog.n), k=int(prog.k), node=node,
            direct_ring_publish=bool(dict(prog.metadata).get("direct_ring_publish", False)),
            is_apple_nax=(lowering_isa is LoweringISA.APPLE_NAX), ab_bpe=ab, bb_bpe=bb,
        )
        if fp_contract is None: return None
        sram_b, est_regs, c_dec_ops, lut_b, vec_pub = fp_contract.sram_bytes, fp_contract.est_regs, fp_contract.decode_alu_ops, fp_contract.lut_sram_bytes, fp_contract.vec_pub
        smem_elem_b = 0.5 if exec_cd == ExecCodomain.FP4 else (1.0 if exec_cd in (ExecCodomain.FP8, ExecCodomain.I8) else (4.0 if exec_cd == ExecCodomain.F32 else 2.0))
        swz_row = max(32, fp_contract.codebook_space_s * 4) if exec_mode == ExecutionMode.CODEBOOK_SPACE else max(32, int(round(bk * smem_elem_b)))
        if cu.explicit_smem_staging and exec_mode == ExecutionMode.MMA and exec_cd == ExecCodomain.FP8 and prog.inputs and prog.inputs[0].primary_atom is TensorAtom.BF16:
            est_regs += math.ceil(ref.tile_k * 4 / cu.reg_word_bytes)
    est_regs += int(extra_regs)
    active_tgs = cu.resident_tgs(num_subgroups, est_regs, sram_b)
    if max_occ_per_cu is not None:
        active_tgs = min(active_tgs, max_occ_per_cu)
    if active_tgs == 0:
        return None
    if per_stratum and stage_budget is None:
        # Grow scale batches within the SRAM share left by register, warp,
        # and minimum-workspace residency for this tile.
        schedule = schedule_stratum_contraction(
            transducer, node=node, m=prog.m, n=prog.n, bm=bm, bn=bn,
            sram_bytes=cu.usable_sram_bytes // active_tgs, mma_k=bk)
        sram_b = schedule.sram_bytes
    sp = int(split_override) if split_override is not None else _solve_monoid_split_factor(prog, node, bm, bn, bk)
    alu_tf = max(0.1, node.alu_f32_tflops)
    sfu_tf = max(0.1, sum(d.cus_per_die * d.cu.sfu_ops_per_cycle * d.clock_ghz * 1e-3 for d in node.dies))
    apple_nax = lowering_isa is LoweringISA.APPLE_NAX
    gv = math.ceil(dv / bn) if apple_nax and is_2c else 1
    if is_c2: total_tgs = prog.batch * math.ceil(max(1, prog.n) / threads) * sp
    elif is_2c or (not has_c and not is_elem_map): total_tgs = prog.batch * math.ceil(prog.m / max(1, bm)) * gv * sp
    elif is_elem_map:
        te = prog.batch * prog.m * prog.n
        total_tgs = math.ceil(te / max(1, threads))
    else:
        mr_t = fp_contract.radix_spec if fp_contract is not None else None
        lm_t, ln_t = (bm * mr_t.row_pack, bn * mr_t.col_pack) if mr_t is not None else (bm, bn)
        if prog.indirect_domain is not None and str(prog.indirect_domain.mode) == "grouped_moe":
            e_cnt_t = max(1, int(prog.indirect_domain.group_count))
            tot_r_t = max(1, int(prog.indirect_domain.ragged_extent.total_extent) or int(prog.m))
            act_g_t = max(1, min(e_cnt_t, int(dict(prog.metadata).get("expected_active_groups", min(e_cnt_t, tot_r_t)))))
            avg_mg_t = max(1.0, float(tot_r_t) / float(act_g_t))
            total_tgs = prog.batch * act_g_t * math.ceil(avg_mg_t / lm_t) * math.ceil(prog.n / ln_t) * sp
        else:
            total_tgs = prog.batch * math.ceil(prog.m / lm_t) * math.ceil(prog.n / ln_t) * sp
    wave_eff = grid_wave_utilization(node, total_tgs)
    chip_bw_frac = min(1.0, float(total_tgs) / max(1.0, float(node.total_cus)))
    active_tgs_eff = min(float(active_tgs), max(1.0, float(total_tgs) / max(1.0, float(node.total_cus))))
    actual_warps, pdie = active_tgs_eff * float(num_subgroups), node.primary_die
    cu_waves = max(1.0, float(total_tgs) / max(1.0, float(node.total_cus) * active_tgs_eff))
    mem_req_warps = (float(pdie.memory_ceiling_gbs) / max(1.0, float(pdie.cus_per_die))) * float(pdie.dram_latency_ns) / max(1.0, float(cu.cacheline_bytes) * float(max(1, stages)))
    if is_mma_exec and has_c and not is_offload and ref is not None:
        cu_issue_cyc = (2.0 * float(ref.tile_m * ref.tile_n * ref.tile_k)) / max(1.0, float(ref.ops_per_cycle))
        comp_req_warps = max(float(cu.warp_schedulers), float(cu.mma_latency_cycles + cu.sram_latency_cycles) / max(1.0, cu_issue_cyc))
        atom_area = max(1.0, float(ref.tile_m * ref.tile_n))
        mma_atoms_tg = float(bm * bn) / atom_area
        eff_mma_warps = active_tgs_eff * min(float(num_subgroups), mma_atoms_tg)
        if cu.explicit_smem_staging or (apple_nax and is_2c and workspace.cache_elements):
            eff_mma_streams = active_tgs_eff * mma_atoms_tg
            occ_eff = min(1.0, eff_mma_warps / max(1.0, float(cu.warp_schedulers))) * min(1.0, eff_mma_streams / max(1.0, comp_req_warps))
        else:
            occ_eff = min(1.0, eff_mma_warps / max(1.0, comp_req_warps))
    else:
        comp_req_warps = float(max(1, cu.warp_schedulers))
        eff_mma_warps = actual_warps
        occ_eff = 1.0 if is_offload else min(1.0, eff_mma_warps / max(1.0, comp_req_warps))
    mem_occ_eff = 1.0 if is_offload else min(1.0, actual_warps / max(1.0, mem_req_warps))
    t_dep_us = 0.0
    ab_eff = _domain_avg_bpe(prog.inputs[0].domain) if prog.inputs else 2.0
    if is_2c:
        m = dict(prog.metadata)
        cm = 0.5 * (1.0 + float(bk) / max(1.0, float(prog.k))) if bool(m.get("causal", False) and prog.m == prog.k) else 1.0
        t_qk = sum((2.0 * prog.batch * prog.m * prog.k * s.col_extent * cm) / (max(0.1, node.mma_tflops(s.hw_operand) if (s.mma_spec and lowering_isa in (LoweringISA.APPLE_NAX, LoweringISA.SM120_TC)) else alu_tf) * occ_eff * wave_eff * 1e6) for s in (sops or (StratumMmaOp(0, 0, dk, TensorAtom.BF16, TensorAtom.BF16, HwOperand.BF16, cu.mma_for(HwOperand.BF16)),)))
        pvs = cnodes[1].stratum_ops if (len(cnodes) > 1 and cnodes[1].stratum_ops) else ()
        pv_op, pv_mma = (pvs[0].hw_operand, pvs[0].mma_spec is not None and lowering_isa in (LoweringISA.APPLE_NAX, LoweringISA.SM120_TC)) if pvs else (HwOperand.BF16, lowering_isa in (LoweringISA.APPLE_NAX, LoweringISA.SM120_TC) and cu.mma_for(HwOperand.BF16) is not None)
        t_pv = (2.0 * prog.batch * prog.m * prog.k * dv * cm) / (max(0.1, node.mma_tflops(pv_op) if pv_mma else alu_tf) * occ_eff * wave_eff * 1e6)
        t_smax = (prog.batch * prog.m * prog.k * cm) / (sfu_tf * occ_eff * wave_eff * 1e6)
        if apple_nax:
            # Each value block repeats QK and softmax, then contracts both BF16 planes of P.
            qk_atoms = bm * bk / atom_area
            qk_warps = active_tgs_eff * min(num_subgroups, qk_atoms)
            qk_occ = min(1.0, qk_warps / cu.warp_schedulers) * min(1.0, active_tgs_eff * qk_atoms / comp_req_warps)
            t_qk *= occ_eff / qk_occ
            # Rows issue complete SIMD waves, including two tree reductions per row.
            issued_cols = math.ceil(bk / cu.warp_size) * cu.warp_size
            row_ops = 3 * issued_cols + 2 * cu.warp_size * math.log2(cu.warp_size)
            t_smax *= issued_cols / bk
            t_smax += prog.batch * prog.m * prog.k * cm * row_ops / (bk * alu_tf * occ_eff * wave_eff * 1e6)
            t_pv *= 2 * bn / dv
            t_comp = (t_qk + t_smax + t_pv) * gv * (math.ceil(prog.m / bm) * bm) / prog.m
        else:
            t_comp = t_qk + t_smax + t_pv
        if transducer and c_dec_ops > 0.0:
            decoded_rows = prog.batch * math.ceil(prog.m / bm) * prog.k
            t_comp = max(t_comp, decoded_rows * (dk * gv + dv) * c_dec_ops / (alu_tf * 1e6))
        qb, kb, vb = _domain_avg_bpe(prog.inputs[0].domain), (c_bpe if transducer else _domain_avg_bpe(prog.inputs[1].domain)), (c_bpe if transducer else _domain_avg_bpe(prog.inputs[2].domain))
        ab_eff = qb
        kv_bytes = float(prog.k) * (dk * kb + dv * vb)
        kv_reuse = 1.0 + max(0, max(1, math.ceil(prog.m / bm)) - 1) * (1.0 - min(1.0, float(max(1, node.total_l2_bytes)) / max(1.0, float(prog.batch) * kv_bytes)))
        t_dep_us = cu_waves * float(max(1, math.ceil(prog.k / max(1, sp * bk)))) * float(cu.barrier_latency_cycles) / (max(0.5, float(cu.clock_ghz)) * 1e3)
        if prog.indirect_domain is not None and prog.indirect_domain.mode == IndirectMode.PAGED_KV and (apple_nax or lowering_isa == LoweringISA.APPLE_SIMT):
            q_tiles = math.ceil(prog.m / bm)
            kv_groups = int(m["batch_seqs"]) * int(m["num_kv_heads"])
            # Sibling query heads walk the same page in parallel. Only the
            # concurrently live page tiles compete for that reuse in L2.
            page_tokens = max(bk, prog.indirect_domain.page_size)
            working_set = kv_groups * sp * page_tokens * (dk * kb + dv * vb)
            hit = min(1.0, node.total_l2_bytes / max(1.0, working_set))
            kv_reuse = hit * kv_groups / prog.batch + (1.0 - hit) * q_tiles
            l2_bytes = prog.batch * prog.k * (dk * kb * gv + dv * vb) * q_tiles
            serial_steps = math.ceil(prog.k / (sp * bk))
            if apple_nax:
                # Q is read by every K tile. Charge only rereads that do not fit in L1.
                live = active_tgs_eff * (bm * dk * qb + bk * (dk * kb + bn * vb))
                q_miss = 1.0 - min(1.0, cu.l1_bytes / live)
                l2_bytes += prog.batch * prog.m * dk * qb * gv * sp * (1 + (serial_steps - 1) * q_miss)
                chunks = math.ceil(dk / workspace.dk_chunk)
                # K is written and read once, V is read twice, and both the score and
                # its two probability planes make a round trip through the same SRAM.
                stage_bytes = 2 * bk * (2 * dk + 3 * bn) + 4 * bm * bk * 4
                # Resident groups can hide dependency latency but share the same SRAM ports.
                stage_us = (total_tgs * serial_steps * stage_bytes /
                            (node.total_cus * cu.sram_bw_bytes_per_cycle * cu.clock_ghz * 1e3))
                cycles = (2 + 2 * chunks) * cu.barrier_latency_cycles + (chunks + 2) * cu.mma_latency_cycles
            else:
                cycles = cu.l1_latency_ns * cu.clock_ghz + cu.barrier_latency_cycles
            l2_us = l2_bytes / (sum(d.l2_bw_gbs for d in node.dies) * chip_bw_frac * 1e3)
            serial_us = cu_waves * serial_steps * cycles / (cu.clock_ghz * 1e3)
            t_dep_us = max(l2_us, t_comp + stage_us) + serial_us if apple_nax else max(l2_us, serial_us)
        ai = (2.0 * bm * bk * (dk + value_cols)) / max(1.0, bm * dk * qb + bk * dk * kb + bk * value_cols * vb)
        tot_b = prog.batch * (prog.m * dk * qb + kv_bytes * kv_reuse + prog.m * dv * 2.0)
    elif is_c2:
        L_ext, D_ext = max(1, int(prog.fold.domain_extent)), max(1, int(prog.n))
        ab, bb = (_domain_avg_bpe(prog.inputs[0].domain) if prog.inputs else 4.0), (_domain_avg_bpe(prog.inputs[1].domain) if len(prog.inputs) > 1 else 2.0)
        ab_eff = ab
        ob, in_eff = (_domain_avg_bpe(prog.epilogue.out_type.domain) if prog.epilogue.out_type else bb), ((ab / max(1, D_ext) if mon.is_block_scalar_gain else ab) + bb)
        in_p, sum_b = (2.0 - 1.0 / sp, float(prog.batch * sp * D_ext) * 16.0) if sp > 1 else (1.0, 0.0)
        tot_b, fl = float(prog.batch * L_ext * D_ext) * (in_p * in_eff + ob) + sum_b, 4.0 * float(prog.batch * L_ext * D_ext) * (2.0 if sp > 1 else 1.0)
        t_comp, t_dep_us = fl / (alu_tf * occ_eff * wave_eff * 1e6), (float(math.ceil(L_ext / max(1, sp))) * float(max(1, cu.warp_schedulers))) / (max(0.5, float(cu.clock_ghz)) * 1e3)
        ai = fl / max(1.0, tot_b)
    elif not has_c:
        m = dict(prog.metadata)
        elem_alu, elem_sfu = _program_elem_op_counts(prog, node)
        n_work = max(1, prog.batch * prog.m * max(prog.n, prog.k))
        fl = (elem_alu + elem_sfu) * n_work
        t_comp = ((elem_alu * n_work) / (alu_tf * occ_eff * wave_eff * 1e6)) + ((elem_sfu * n_work) / (sfu_tf * occ_eff * wave_eff * 1e6))
        ot = prog.epilogue.out_type
        def read_elements(operand: TensorType) -> int:
            count = math.prod(max(1, int(d)) for d in operand.shape)
            if isinstance(prog.op, PointwiseOp) and operand.layout is not None:
                count = min(count, operand.layout.footprint_elements)
            return count
        in_read_b = float(sum(read_elements(i) * _domain_avg_bpe(i.domain) for i in prog.inputs))
        is_2pass_pr = m.get("scale_mode", ScaleGranularity.NONE) == ScaleGranularity.PER_ROW
        tot_b = (in_read_b * (1.0 if (not is_2pass_pr or use_tg_cache) else 2.0)) + (math.prod(max(1, int(d)) for d in ot.shape) * _domain_avg_bpe(ot.domain) if ot else float(prog.batch * prog.m * prog.n) * 2.0)
        ai = fl / max(1.0, tot_b)
    else:
        m_eff, n_eff = math.ceil(prog.m / bm) * bm, math.ceil(prog.n / bn) * bn
        in0_bpe = ab_eff
        tm_c, tn_c, l2_b = math.ceil(prog.m / bm), math.ceil(prog.n / bn), float(max(1, node.total_l2_bytes))
        ab_eff = (1.0 if exec_cd == ExecCodomain.I8 else (0.5 if exec_cd == ExecCodomain.FP4 else (1.0 if exec_cd == ExecCodomain.FP8 else in0_bpe)))
        t_comp, ab_tot, l2_tot, t_smem_us = 0.0, 0.0, 0.0, 0.0
        l2p = lambda wb, ab_: (1.0 + max(0, tm_c - 1) * (1.0 - min(1.0, l2_b / max(1.0, wb))), 1.0 + max(0, tn_c - 1) * (1.0 - min(1.0, l2_b / max(1.0, ab_))))
        wm_c, wn_c = warp_grid
        smem_bw_gbs = max(1.0, float(node.total_cus) * float(cu.clock_ghz) * float(cu.sram_bw_bytes_per_cycle))
        _staged_smem_us = lambda ab_s, bb_s, ks: (float(prog.batch * tm_c * tn_c * ks) * (float(1 + wn_c) * bm * ab_s + float(1 + wm_c) * bn * bb_s) / (smem_bw_gbs * chip_bw_frac * occ_eff * 1e9)) * 1e6 if (is_mma_exec and cu.explicit_smem_staging) else 0.0
        t_sync_us = 0.0
        if cu.explicit_smem_staging and is_mma_exec and not is_offload and ref is not None:
            n_kt = max(1, math.ceil(prog.k / max(1, sp * bk)))
            if stages > 2 and n_kt < stages:
                return None
            oz_sync_passes = max(1, int(round(1.0 / max(1e-6, float(transducer.macs_per_hw_op))))) if (exec_mode == ExecutionMode.OZAKI_CRT and transducer is not None and transducer.ozaki_spec is not None) else 1
            kt_mma_cyc = (2.0 * float(bm * bn * bk)) / max(1.0, float(ref.ops_per_cycle))
            dram_lat_cyc = float(pdie.dram_latency_ns) * float(cu.clock_ghz)
            ctas_per_cu = float(total_tgs) / max(1.0, float(node.total_cus))
            bar_cyc_kt = float(2 * cu.barrier_latency_cycles) * (float(num_subgroups) / max(1.0, float(cu.warp_schedulers)))
            eff_preload = max(0, min(stages, n_kt) - 1)
            stall_cyc_kt = max(0.0, dram_lat_cyc - float(eff_preload) * kt_mma_cyc) / max(1.0, active_tgs_eff)
            t_sync_us = (float(n_kt * oz_sync_passes) * (ctas_per_cu * bar_cyc_kt / max(1.0, active_tgs_eff) + cu_waves * stall_cyc_kt)) / (max(0.5, float(cu.clock_ghz)) * 1e3)
        if per_stratum:
            aw = sum(p.activation_bytes for p in schedule.products)
            bw = schedule.dram_bytes() - aw
            bb_eff, ab_eff = bw / (prog.n * prog.k), aw / (prog.m * prog.k)
            ew, ea = l2p(bw, aw)
            ab_tot = prog.batch * (aw * ea + bw * ew)
            l2_tot = prog.batch * sum(p.activation_bytes * tn_c + p.weight_bytes * tm_c for p in products)
            t_mma = 0.0
            for work, scheduled in zip(products, schedule.products):
                mm = cu.mma_for(work.operand)
                m_atoms = math.ceil(bm / (work.row_pack * mm.tile_m))
                n_atoms = math.ceil(bn / (work.col_pack * mm.tile_n))
                tile_issues = m_atoms * n_atoms
                flops = 2 * prog.batch * scheduled.physical_mma_macs()
                issue_cyc = 2 * mm.tile_m * mm.tile_n * mm.tile_k / mm.ops_per_cycle
                req_warps = max(cu.warp_schedulers, (cu.mma_latency_cycles + cu.sram_latency_cycles) / issue_cyc)
                mma_occ = min(1.0, active_tgs_eff * min(num_subgroups, tile_issues) / req_warps)
                t_mma += flops / (node.mma_tflops(work.operand) * mma_occ * wave_eff * 1e6)
            alu_ops_us = (sum(w.int_ops for w in products) + schedule.unpack_ops()) / node.alu_int_tops
            alu_ops_us += sum(w.float_ops for w in products) / alu_tf
            t_alu = prog.batch * alu_ops_us / (occ_eff * wave_eff * 1e6)
            barriers = schedule.barrier_count()
            t_sync_us = cu_waves * barriers * cu.barrier_latency_cycles / (cu.clock_ghz * 1e3)
            scratch_bytes = sum(w.scratch_bytes for w in products) + schedule.unpack_sram_bytes()
            sram_bw = _nax_sram_bytes_per_us(node) * chip_bw_frac * occ_eff
            t_smem_us = prog.batch * scratch_bytes / sram_bw
            can_overlap = all(cu.mma_for(w.operand).concurrent_with_alu for w in products) and not any(
                p.stage.stages_unpack for p in schedule.products)
            # A scale fold depends on the completed dot and precedes reuse of
            # its tensor. Charge that portion outside concurrent MMA issue.
            fold_us = prog.batch * schedule.fold_ops() / (alu_tf * occ_eff * wave_eff * 1e6)
            fold_io_us = prog.batch * schedule.fold_sram_bytes() / sram_bw
            issue_us = max(t_mma, t_alu) if can_overlap else t_mma + t_alu
            t_comp = max(issue_us + fold_us, t_mma + fold_io_us) + t_sync_us
        elif is_offload:
            if transducer is None:
                return None
            is_iq = (exec_cd == ExecCodomain.I8) or transducer.direct_hw_i4 or transducer.direct_hw_i8
            es_off = node.engine_spec("ane" if is_ane else "sme2")
            if es_off is None: return None
            btf = float(es_off.peak_i8_tops if is_iq else es_off.peak_fp16_tflops)
            if btf <= 0.0: return None
            bb_eff = transducer.bpe_bytes
            ab_tot, t_comp, exec_cd = float(prog.batch) * (prog.m * prog.k * ab_eff + prog.n * prog.k * bb_eff), (2.0 * prog.batch * m_eff * n_eff * prog.k) / (max(0.1, btf) * 1e6), (ExecCodomain.I8 if is_iq else ExecCodomain.BF16)
        elif exec_mode == ExecutionMode.CODEBOOK_SPACE:
            if transducer is None or fp_contract is None or fp_contract.codebook_space_s <= 0:
                return None
            cb_s, cb_g = fp_contract.codebook_space_s, max(1, fp_contract.codebook_group_dim)
            n_subg = max(1, prog.k // cb_g)
            cb_tf = node.mma_tflops(HwOperand.BF16) or alu_tf
            t_cb_mma = (2.0 * prog.batch * m_eff * float(tn_c) * float(cb_s) * float(prog.k)) / (max(0.1, cb_tf) * occ_eff * wave_eff * 1e6)
            t_cb_gather = (prog.batch * m_eff * n_eff * float(n_subg) * float(fp_contract.decode_alu_ops)) / (alu_tf * occ_eff * wave_eff * 1e6)
            t_comp = t_cb_mma + t_cb_gather
            idx_bpe = 1.0 if cb_s <= 256 else 2.0
            wb_c = float(cb_s * prog.k) * 2.0 + float(prog.n * n_subg) * idx_bpe
            ab_c = float(prog.m * prog.k) * ab_eff
            ew, ea = l2p(wb_c, ab_c)
            ab_tot, l2_tot = prog.batch * (ab_c * ea + wb_c * ew), prog.batch * (ab_c * tn_c + wb_c * tm_c)
            bb_eff = wb_c / max(1.0, float(prog.n * prog.k))
        else:
            if transducer is None or fp_contract is None:
                return None
            mr = fp_contract.radix_spec
            rp, cp_col = (mr.row_pack, mr.col_pack) if mr is not None else (1, 1)
            if mr is not None:
                tm_c, tn_c = math.ceil(prog.m / (bm * rp)), math.ceil(prog.n / (bn * cp_col))
                m_eff, n_eff = tm_c * bm * rp, tn_c * bn * cp_col
            bb_eff = fp_contract.weight_bpe_bytes
            chw = _CODOMAIN_TO_HW_OPERAND[exec_cd]
            if not node.supports_mma(chw):
                return None
            ms_q = cu.mma_for(chw)
            online_q_a = bool(exec_mode == ExecutionMode.MMA and ms_q is not None and ms_q.supports_online_input_quant and prog.inputs and prog.inputs[0].primary_atom is TensorAtom.BF16)
            from .scheduled_tile_ir import schedule_stratum_contraction, sm120_product_passes
            activation_f32 = bool(prog.inputs and prog.inputs[0].primary_atom == TensorAtom.FP32)
            oz_slices = transducer.ozaki_spec.total_slices if transducer.ozaki_spec and exec_cd == ExecCodomain.I8 else 0
            k_passes = max(1.0, float(sum(int(s.k_len) for s in transducer.strata)) / float(max(1, prog.k)))
            wide_products = 1
            if lowering_isa == LoweringISA.SM120_TC and not transducer.ozaki_spec:
                wide_products = sm120_product_passes(transducer, activation_f32)
                k_passes *= wide_products
                t_sync_us *= wide_products
            eff_ab = float(oz_slices) if oz_slices > 0 else (in0_bpe if online_q_a else (ab_eff / float(rp)))
            wb_c, ab_c = float(prog.n * prog.k) * bb_eff, float(prog.m * prog.k) * eff_ab * k_passes; ew, ea = l2p(wb_c, ab_c)
            ab_tot, l2_tot = prog.batch * (ab_c * ea + wb_c * ew), prog.batch * (ab_c * tn_c + wb_c * tm_c)
            if cu.explicit_smem_staging and exec_cd in (ExecCodomain.FP4, ExecCodomain.FP8):
                sf_rows = (0 if online_q_a else bm) + (0 if fp_contract.uses_tg_decode else bn)
                if sf_rows > 0:
                    sf_sector_b = float(max(32, cu.cacheline_bytes // 4))
                    l2_tot += float(prog.batch * tm_c * tn_c * max(1, math.ceil(prog.k / max(1, sp * bk))) * sf_rows) * sf_sector_b
            raw_tf = node.mma_tflops(chw)
            k_hi_c = fp_contract.k_hi
            k_lo_c = max(0, prog.k - k_hi_c)
            if lowering_isa == LoweringISA.SM120_TC:
                schedule = schedule_stratum_contraction(
                    transducer, m=prog.m, n=prog.n, bm=bm, bn=bn, bk=bk, split_k=sp,
                    node=node, is_sm120=True, codomain=exec_cd, mma_k=ms_q.tile_k, sram_bytes=sram_b, stages=stages,
                    activation_f32=activation_f32, lut_bytes=lut_b)
                t_mma = sum(2 * prog.batch * p.physical_mma_macs() /
                            (node.mma_tflops(p.operand) * occ_eff * wave_eff * 1e6)
                            for p in schedule.products)
            elif k_hi_c > 0:
                bulk_scale = max(1e-6, float(transducer.bulk_macs_per_hw_op)) / max(1e-6, float(transducer.bulk_active_fraction))
                hi_tf = node.mma_tflops(HwOperand.BF16) or alu_tf
                t_mma = ((2.0 * prog.batch * m_eff * n_eff * k_hi_c) / (max(0.1, hi_tf) * occ_eff * wave_eff * 1e6)) + ((2.0 * prog.batch * m_eff * n_eff * k_lo_c) / (max(0.1, raw_tf * bulk_scale) * occ_eff * wave_eff * 1e6))
            else:
                compute_scale = max(1e-6, float(transducer.macs_per_hw_op)) / max(1e-6, float(transducer.active_fraction))
                t_mma = (2.0 * prog.batch * m_eff * n_eff * prog.k) / (max(0.1, raw_tf * compute_scale) * occ_eff * wave_eff * 1e6)
            if wide_products > 1:
                l2_tot += prog.batch * wb_c * tm_c * (wide_products - 1)
            t_dec = (prog.batch * tm_c * n_eff * k_lo_c * (2.0 * c_dec_ops)) / (max(1e-3, alu_tf) * occ_eff * wave_eff * 1e6)
            t_online_q = 0.0
            if online_q_a and ms_q is not None and ms_q.online_input_quant_ops > 0.0:
                t_online_q = (prog.batch * tn_c * m_eff * k_lo_c * k_passes * ms_q.online_input_quant_ops) / (max(1e-3, alu_tf) * occ_eff * wave_eff * 1e6)
                if cu.explicit_smem_staging:
                    n_kt_oq = max(1, math.ceil(prog.k / max(1, sp * bk)))
                    dram_lat_oq = float(pdie.dram_latency_ns) * float(cu.clock_ghz)
                    t_online_q += (cu_waves * float(n_kt_oq) * dram_lat_oq) / (max(1.0, active_tgs_eff) * max(0.5, float(cu.clock_ghz)) * 1e3)
            if cu.explicit_smem_staging and is_mma_exec:
                t_smem_us = max(t_smem_us, _staged_smem_us(ab_eff / float(rp), min(2.0, max(0.5, bb_eff)), int(round(float(prog.k) * k_passes * (float(oz_slices) if oz_slices > 0 else 1.0)))))
            if fp_contract.uses_tg_decode and apple_nax:
                n_ksteps_tg = max(1, k_lo_c // max(64, bk))
                n_dec_units = max(1, bn * max(1, bk // 64))
                tg_dec_waves = math.ceil(float(n_dec_units) / max(1.0, float(num_subgroups)))
                tg_elem_b = 1.0 if exec_cd == ExecCodomain.I8 else 2.0
                t_smem_us = max(t_smem_us, (2.0 * float(prog.batch * tm_c * n_eff * k_lo_c) * tg_elem_b / (smem_bw_gbs * chip_bw_frac * occ_eff * 1e9)) * 1e6)
                t_dec = t_dec * max(1.0, tg_dec_waves * float(cu.warp_schedulers) / float(n_dec_units)) + cu_waves * float(n_ksteps_tg) * (float(cu.barrier_latency_cycles) / (max(0.5, float(cu.clock_ghz)) * 1e3))
            elif fp_contract.uses_tg_decode and cu.explicit_smem_staging:
                n_ksteps_sm = max(1, math.ceil(k_lo_c / max(1, sp * bk)))
                t_dec = t_dec + (cu_waves * float(n_ksteps_sm) * float(cu.barrier_latency_cycles)) / (max(1.0, active_tgs_eff) * max(0.5, float(cu.clock_ghz)) * 1e3)
            gk, eff_macs = int(transducer.acc_guard_k), float(transducer.bulk_macs_per_hw_op if k_hi_c > 0 else transducer.macs_per_hw_op)
            if gk > 0 and gk < k_lo_c and eff_macs > 1.0:
                t_radix = (prog.batch * (float(k_lo_c) / float(gk)) * (float(m_eff * n_eff) / eff_macs) * (4.0 * max(1.0, eff_macs - 1.0) + eff_macs)) / (alu_tf * occ_eff * wave_eff * 1e6)
            else: t_radix = 0.0
            conc_alu = bool(ms_q is not None and ms_q.concurrent_with_alu and not (fp_contract.uses_tg_decode and cu.explicit_smem_staging))
            t_comp = (max(t_mma, t_dec + t_radix) + (1.0 / max(1.0, active_tgs_eff)) * min(t_mma, t_dec + t_radix) if conc_alu else (t_mma + t_dec + t_radix)) + t_online_q + t_sync_us
            ab_eff = eff_ab
        pm_md = dict(prog.metadata)
        if prog.indirect_domain is not None and str(prog.indirect_domain.mode) == "grouped_moe":
            e_cnt_c = max(1, int(prog.indirect_domain.group_count))
            tot_r_c = max(1, int(prog.indirect_domain.ragged_extent.total_extent) or int(prog.m))
            act_g_c = max(1, min(e_cnt_c, int(pm_md.get("expected_active_groups", min(e_cnt_c, tot_r_c)))))
            w_tile_b = float(prog.batch * act_g_c * prog.n * prog.k) * bb_eff
            a_tile_b = float(prog.batch * tot_r_c * prog.k) * ab_eff
            ab_tot = a_tile_b + w_tile_b
            l2_tot = a_tile_b * float(tn_c) + w_tile_b * max(1.0, float(tot_r_c) / float(act_g_c * max(1, bm)))
        skip_blk = int(pm_md.get("skip_mask_block", 0))
        act_blk_f = max(1e-3, min(1.0, float(pm_md.get("active_block_frac", 1.0))))
        if skip_blk > 0 and (prog.k % skip_blk) == 0 and act_blk_f < 1.0 and not is_offload:
            mask_b = float(prog.batch * tm_c) * max(8.0, float(math.ceil((prog.k // skip_blk) / 64)) * 8.0)
            t_comp *= act_blk_f
            ab_tot = ab_tot * act_blk_f + mask_b
            l2_tot = l2_tot * act_blk_f
        out_bpe = _domain_avg_bpe(prog.epilogue.out_type.domain) if per_stratum and prog.epilogue.out_type else 2.0
        ai = (2.0 * min(prog.m, bm) * bn * bk) / max(1.0, min(prog.m, bm) * bk * ab_eff + bn * bk * bb_eff)
        tot_b = ab_tot + prog.batch * prog.m * prog.n * out_bpe
        if l2_tot > 0.0 and not is_offload:
            t_l2_us = (l2_tot / (max(1.0, sum(float(d.l2_bw_gbs) for d in node.dies) * chip_bw_frac * occ_eff) * 1e9)) * 1e6
            t_dep_us = max(t_dep_us, t_l2_us, t_smem_us)
    if is_offload:
        es_off = node.engine_spec("ane" if is_ane else "sme2")
        if es_off is None: return None
        eff_bw, l_us = max(1.0, node.total_dram_bw_gbs), node.control_us(es_off.dispatch_cycles)
    else: eff_bw, l_us = max(1.0, derive_active_die_bw(node, total_tgs)[0] * mem_occ_eff), node.launch_alpha_us
    t_mem = (tot_b / (eff_bw * 1e9)) * 1e6
    if is_ane:
        # mesh_as4_ane_exec_* serializes IOSurface pack, evaluate and unpack.
        # Each NEON 8x8 transpose has three shuffle stages plus a load and store.
        pack_workers = 4 if prog.k // 8 >= 8 else 1
        unpack_workers = 4 if prog.m // 8 >= 4 else 1
        for cols, workers, src_bytes in ((prog.k, pack_workers, ab_eff), (prog.n, unpack_workers, 2.0)):
            cells = prog.batch * prog.m * cols
            vector_ops = ((cells + 7) // 8) * (2 + 3)
            copy_us = cells * (src_bytes + 2.0) / (eff_bw * 1e3)
            issue_us = vector_ops / (workers * pdie.cpu_clock_ghz * 1e3)
            l_us += max(copy_us, issue_us)
    t_tg_setup_us = 0.0 if is_offload else ((float(total_tgs) / max(1.0, float(node.total_cus))) * float(cu.barrier_latency_cycles) / (max(0.5, float(cu.clock_ghz)) * 1e3))
    t_l2_ov = (min(t_comp, t_dep_us) / max(1.0, float(cu.warp_schedulers))) if ((not pdie.l2_compute_overlap) and is_mma_exec and has_c and not is_2c and not is_offload) else 0.0
    if sp > 1:
        if is_c2:
            t_comb = node.launch_alpha_us
        else:
            part_b = float(prog.batch * prog.m * prog.n) * (4.0 * float(sp) + 2.0)
            l2_frac_c = min(1.0, float(max(1, node.total_l2_bytes)) / max(1.0, float(prog.batch * prog.m * prog.n * 4 * sp)))
            l2_bw_c = max(eff_bw, sum(float(d.l2_bw_gbs) for d in node.dies) * 0.5)
            comb_bw = l2_frac_c * l2_bw_c + (1.0 - l2_frac_c) * eff_bw
            t_comb = node.launch_alpha_us + (part_b / (max(1.0, comb_bw) * 1e9)) * 1e6
    else:
        t_comb = 0.0
    x_die_b = (float(prog.batch) * float(prog.m) * float(prog.k) * ab_eff) if (has_c and not is_offload and node.die_fabric.coherence_domains > 1) else 0.0
    sync_c = solve_inter_die_overlap(node, t_comp_us=max(t_comp, t_mem), cross_die_bytes=x_die_b, grid_tgs=total_tgs, sram_bytes=sram_b, reg_pressure=float(est_regs) / max(1.0, float(cu.max_regs_per_thread)), spans_domains=(not is_offload))
    bits, base, shift, deg = solve_zero_conflict_swizzle(swz_row, cu.sram_banks, cu.sram_bank_width_bytes)
    pm_md_out = dict(prog.metadata)
    skip_blk_out = int(pm_md_out.get("skip_mask_block", 0)) if (has_c and not is_2c and not is_offload and int(pm_md_out.get("skip_mask_block", 0)) > 0 and (prog.k % max(1, int(pm_md_out.get("skip_mask_block", 0)))) == 0) else 0
    cb_s_out = fp_contract.codebook_space_s if (fp_contract is not None and exec_mode == ExecutionMode.CODEBOOK_SPACE) else 0
    cb_g_out = fp_contract.codebook_group_dim if (fp_contract is not None and exec_mode == ExecutionMode.CODEBOOK_SPACE) else 1
    tag = f"{lowering_isa.value}_{exec_cd}_{bm}x{bn}x{bk}_s{stages}_sg{num_subgroups}_sk{sp}{'_qreg' if q_in_regs else ''}{'_tgc' if use_tg_cache else ''}{f'_cb{cb_s_out}g{cb_g_out}' if cb_s_out > 0 else ''}{f'_sm{skip_blk_out}' if skip_blk_out > 0 else ''}"
    return ParetoTilePlan(tag, bm, bn, bk, stages, num_subgroups, sp, q_in_regs, bits, base, shift, sram_b, est_regs, active_tgs, total_tgs, round(ai, 2), round(l_us + max(t_comp, t_mem, t_dep_us) + t_l2_ov + t_tg_setup_us + t_comb + sync_c.t_inter_die_us, 3), _cu_supports_hw_oob_zero(cu), deg, exec_mode, lowering_isa, exec_cd, lut_b, warp_grid, vector_lanes, use_vec_4sg, sync_c, use_tg_cache, vec_pub, full_dv_resident, skip_blk_out, cb_s_out, cb_g_out, (ref.tile_m, ref.tile_n, cu.warp_size) if ref else (0, 0, 0))

def price_pointwise_layout(prog: TileMonoidProgram, node: NodeArch, tile: ParetoTilePlan) -> ParetoTilePlan:
    """Price the selected launch geometry with its actual operand layouts."""
    plan = _evaluate_candidate_plan(
        prog, node, tile.bm, tile.bn, tile.bk, tile.stages, tile.num_subgroups, tile.q_in_regs,
        split_override=tile.split_factor, exec_mode=tile.exec_mode, lowering_isa=tile.lowering_isa,
        exec_codomain_override=tile.exec_codomain, use_tg_cache=tile.use_tg_cache)
    return plan if plan is not None else tile


_AddPlanFn = Callable[..., None]


def _isa_2c_context(prog: TileMonoidProgram, node: NodeArch) -> tuple[int, int, bool, bool]:
    dk, dv = prog.attention_dims
    std_sm = prog.monoid.resolved_combine_ir.is_standard_online_softmax()
    ep_2c = resolve_canonical_epilogue(prog)
    mma_2c_ok = (
        std_sm and len(prog.inputs) >= 3
        and prog.inputs[0].primary_atom == TensorAtom.BF16
        and (prog.kv_codec is not None or (prog.inputs[1].primary_atom == TensorAtom.BF16 and (prog.dual_view_kv is not None or prog.inputs[2].primary_atom == TensorAtom.BF16)))
        and ep_2c.is_identity
        and node.supports_mma(_stratum_pair_hw_operand(prog.inputs[0].primary_atom, prog.inputs[1].primary_atom)) and node.supports_mma(HwOperand.BF16)
    )
    return dk, dv, std_sm, mma_2c_ok


def stream_gpu_floor_us(prog: TileMonoidProgram, node: NodeArch) -> float:
    """PV alone at full occupancy bounds every vector attention tile from below."""
    if not prog.is_two_contract_stream or any(
        isa_engine_id(isa) == "gpu" and isa not in ("apple_nax", "apple_simt")
        for isa in node.supported_isas
    ):
        return 0.0
    _, dv, _, mma = _isa_2c_context(prog, node)
    if mma and node.supports_isa(LoweringISA.APPLE_NAX):
        return 0.0
    fraction = 0.5 if dict(prog.metadata).get("causal") and prog.m == prog.k else 1.0
    pv = 2.0 * prog.batch * prog.m * prog.k * dv * fraction
    return node.launch_alpha_us + pv / (max(0.1, node.alu_f32_tflops) * 1e6)


def _isa_contract_codomains(prog: TileMonoidProgram, node: NodeArch, tspec: CodecTransducerSpec | None, exec_codomain: ExecCodomain | None) -> tuple[ExecCodomain, ...]:
    if tspec is None:
        return ()
    hw_legal = tuple(cd for cd in tspec.legal_codomains if cd in _CODOMAIN_TO_HW_OPERAND and node.supports_mma(_CODOMAIN_TO_HW_OPERAND[cd]))
    if exec_codomain is not None:
        req = exec_codomain
        return (req,) if req in hw_legal else ()
    return hw_legal


def _isa_offload_ok(prog: TileMonoidProgram, tspec: CodecTransducerSpec | None, meta: Mapping[str, Any]) -> bool:
    if tspec is None or prog.indirect_domain is not None:
        return False
    ep_c = resolve_canonical_epilogue(prog)
    c0_ok = (
        prog.batch == 1 and isinstance(prog.op, ContractOp)
        and prog.rhs_is_parameter and not prog.op.trans_a and prog.op.trans_b
        and classify_monoid_algebra(prog.monoid.resolved_combine_ir).is_sum_like
        and len(prog.contracts) == 1 and len(prog.inputs) >= 2
    )
    return (
        c0_ok and ep_c.is_identity
        and prog.epilogue.out_type is not None and prog.epilogue.out_type.primary_atom == TensorAtom.BF16
        and (
            (len(prog.inputs[0].domain.strata) == 1 and prog.inputs[0].primary_atom in (TensorAtom.BF16, TensorAtom.FP32)
             and (tspec.is_direct_bf16 or (len(tspec.strata) == 1
                  and tspec.strata[0].stratum_kind == StratumKind.DIRECT_I8 and not tspec.strata[0].scale_block_k)))
            or (int(tspec.k_hi) == 0 and tspec.radix_spec is None and tspec.direct_hw_i4 and bool(meta.get("skip_fwht", False)))
        )
    )


@dataclass(frozen=True)
class _NaxProductWork:
    operand: HwOperand
    exchange: bool
    row_pack: int
    col_pack: int
    physical_k: int
    passes: int
    windows: int
    int_ops: int
    float_ops: int
    scratch_bytes: int
    activation_bytes: int
    weight_bytes: int


@air_cache(4096, 1)
def _nax_products_work(ts: CodecTransducerSpec, node: NodeArch, m: int, n: int,
                       m_tiles: int = 1, n_tiles: int = 1) -> tuple[_NaxProductWork, ...]:
    from .scheduled_tile_ir import residual_product_basis, stratum_accumulator_layout

    _, exchanges = stratum_accumulator_layout(ts)
    results = tuple(_nax_product_work(ts, p, node, m, n, exchange, m_tiles, n_tiles, 1)
                    for p, exchange in zip(ts.products, exchanges))
    if residual_product_basis(ts):
        # Both base operand scales are reused in the three-product fold.
        # The four unique scale streams have identical row/block geometry.
        base, right, left = results
        st = ts.strata[ts.products[0].a_stratum]
        blocks = math.ceil(st.k_len / (st.scale_block_k or st.k_len))
        cells = base.windows * m * n
        results = (base,
                   replace(right, scratch_bytes=right.scratch_bytes - 4 * (blocks * m * n_tiles + cells)),
                   replace(left, scratch_bytes=left.scratch_bytes - 4 * (blocks * n * m_tiles + cells)))
    return results


@air_cache(4096, 2)
def _nax_product_work(
    ts: CodecTransducerSpec, product: TransducerProduct, node: NodeArch, m: int, n: int, exchange: bool,
    m_tiles: int, n_tiles: int, batch: int, length: int | None = None,
) -> _NaxProductWork:
    from .scheduled_tile_ir import residual_product_basis, scale_planes, weight_scale_bytes
    a, w = ts.strata[product.a_stratum], ts.strata[product.w_stratum]
    operand = {StratumKind.BF16: HwOperand.BF16, StratumKind.FP16: HwOperand.F16}.get(a.stratum_kind, HwOperand.I8)
    k = a.k_len if length is None else length
    work = _product_cost(operand, node.primary_cu.mma_for(operand).tile_k, k,
                         a.scale_block_k or w.scale_block_k or k, product.radix_spec,
                         a.ozaki_spec.moduli if a.ozaki_spec else (), bool(a.ozaki_spec),
                         bool(w.gain_stream), scale_planes(a, product.a_stratum != product.w_stratum),
                         weight_scale_bytes(w, product.w_coarse), m, n, exchange, m_tiles, n_tiles,
                         a.residual_bits, w.weight_bits,
                         a.single_scale(k) and w.single_scale(k) and not residual_product_basis(ts),
                         2 if a.activation_scale_type(ts) is ExecCodomain.F16 else 4)
    from .codec_algebra import StreamLutCode
    if isinstance(w.codec, StreamLutCode):
        work = replace(work, weight_bytes=work.weight_bytes + w.codec.lut_entries)
    if w.sparse_count:
        cells = m*n*work.windows
        work = replace(work, weight_bytes=work.weight_bytes + n*work.windows*w.sparse_count*5,
                       int_ops=work.int_ops + cells*(7 + 3*w.sparse_count),
                       float_ops=work.float_ops + cells*4*w.sparse_count)
    return work


@lru_cache(maxsize=8192)
def _product_cost(operand, tile_k, k, block_k, radix, moduli, ozaki, gain, planes, scale_bytes,
                  m, n, exchange, m_tiles, n_tiles, a_bits, w_bits, direct, a_scale_bytes) -> _NaxProductWork:
    from .air_stratum_gemm import reconstruction_op_counts
    from .scheduled_tile_ir import segment_counts, stratum_radix_window

    rp, cp = (radix.row_pack, radix.col_pack) if radix else (1, 1)
    step = min(block_k, stratum_radix_window(radix)) if radix else block_k
    windows, _, issues = segment_counts(k, block_k, step, block_k, tile_k)
    physical_k = tile_k * issues
    passes = len(moduli) if moduli else 1
    data_bytes = 2 if operand in (HwOperand.BF16, HwOperand.F16) else 1
    a_bytes = math.ceil(m / rp) * math.ceil(k*a_bits/8) * passes * data_bytes
    w_bytes = math.ceil(n / cp) * math.ceil(k*w_bits/8) * passes * data_bytes
    if operand in (HwOperand.BF16, HwOperand.F16) and not planes:
        cells = m * n * windows
        fold_ops = cells * (bool(gain) + bool(exchange or gain))
        return _NaxProductWork(operand, exchange, rp, cp, physical_k, passes, windows,
                               0, fold_ops, 8 * cells * exchange, a_bytes, w_bytes)

    scale_values = math.ceil(k / block_k) * planes
    a_bytes += m * scale_values * a_scale_bytes
    w_bytes += n * scale_values * scale_bytes
    int_fold, float_fold = reconstruction_op_counts(radix, moduli)
    packed_cells = math.ceil(m / rp) * math.ceil(n / cp) * windows
    cells = m * n * windows
    float_ops = packed_cells * float_fold + cells * (2 * planes + 1 + (not ozaki and operand == HwOperand.I8) + bool(gain))
    scratch_bytes = 4 * (scale_values * (m * n_tiles + n * m_tiles) + (2 * planes + 2 * exchange) * cells)
    if direct:
        scratch_bytes = 8 * cells * exchange
    return _NaxProductWork(operand, exchange, rp, cp, physical_k, passes, windows,
                           packed_cells * int_fold, float_ops, scratch_bytes, a_bytes, w_bytes)


def _nax_sram_bytes_per_us(node: NodeArch) -> float:
    return sum(d.cus_per_die * d.cu.sram_bw_bytes_per_cycle * d.clock_ghz * 1e3 for d in node.dies)


def _nax_matrix_geometry(
    ts: CodecTransducerSpec, node: NodeArch,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    cap = air_capability_for_node(node)
    radices = {p.radix_spec for p in ts.products if p.radix_spec is not None}
    a_packs = {1, *(rad.row_pack for rad in radices)}
    w_packs = {1, *(rad.col_pack for rad in radices)}
    dims = cap.nax_matrix_extents
    bms = tuple(m for m in dims if all(m % p == 0 and m // p in dims for p in a_packs))
    bns = tuple(n for n in dims if all(n % p == 0 and n // p in dims for p in w_packs))
    cu = node.primary_cu
    groups = tuple(sg for sg in cap.general_simdgroups if sg * cu.warp_size <= cu.max_threads_per_tg)
    return bms, bns, groups


def scheduled_nax_macs(codec, node, prog, plan):
    from .scheduled_tile_ir import physical_mma_macs
    return physical_mma_macs(codec, node, prog, plan)


def _nax_mac_counts(ts, node, m, n, products):
    bms, bns, _ = _nax_matrix_geometry(ts, node)
    physical_cells = min(math.ceil(m / bm) * bm for bm in bms) * min(math.ceil(n / bn) * bn for bn in bns)
    return tuple((w.operand, (physical_cells // (w.row_pack*w.col_pack)) * w.physical_k * w.passes)
                 for w in products)


@air_cache(4096, 1)
def nax_mac_counts(codec: CodecExpr, *, node: NodeArch, m: int, n: int, k: int):
    """Roofline matrix work by product including padding, packing and correction passes."""
    ts = lower_codec_to_transducer(codec, k, node)
    return _nax_mac_counts(ts, node, m, n, _nax_products_work(ts, node, m, n))


@air_cache(4096, 1)
def nax_codec_roofline_us(
    codec: CodecExpr, *, node: NodeArch, m: int, n: int, k: int,
    source_bytes_per_elem: float = 2.0, output_bytes_per_elem: float = 2.0,
    include_launch: bool = True, include_output: bool = True,
    include_activation_encoding: bool = True,
) -> float:
    ts = lower_codec_to_transducer(codec, k, node)
    cu = node.primary_cu
    dram_bytes_per_us = node.total_dram_bw_gbs * 1e3
    out_bytes = m * n * output_bytes_per_elem if include_output else 0
    launch = node.launch_alpha_us if include_launch else 0.0
    if not ts.products:
        return launch + out_bytes / dram_bytes_per_us
    if any(st.stratum_kind not in (StratumKind.ZERO, StratumKind.BF16, StratumKind.FP16, StratumKind.DIRECT_I8, StratumKind.MR, StratumKind.OZAKI) for st in ts.strata):
        modes = tuple(_CODOMAIN_TO_HW_OPERAND[cd] for cd in ts.legal_codomains
                      if cd in _CODOMAIN_TO_HW_OPERAND and node.supports_mma(_CODOMAIN_TO_HW_OPERAND[cd]))
        def mma_decode_us(op: HwOperand) -> float:
            mma = cu.mma_for(op)
            lattice_m = math.ceil(m / mma.tile_m) * mma.tile_m
            lattice_n = math.ceil(n / mma.tile_n) * mma.tile_n
            lattice_k = math.ceil(k / mma.tile_k) * mma.tile_k
            mac = 2 * lattice_m * lattice_n * lattice_k / (node.mma_tflops(op) * 1e6)
            decode = n * k * ts.decode_alu_ops / (node.alu_f32_tflops * 1e6)
            return max(mac, decode) if mma.concurrent_with_alu else mac + decode

        encoded_bytes = m * k * source_bytes_per_elem + n * k * ts.bpe_bytes + out_bytes
        return launch + max(min(map(mma_decode_us, modes)), encoded_bytes / dram_bytes_per_us)

    from .scheduled_tile_ir import schedule_stratum_contraction

    bms, bns, _ = _nax_matrix_geometry(ts, node)
    mt, nt = math.ceil(m/max(bms)), math.ceil(n/max(bns))
    parallel = min(node.total_cus, math.ceil(m/min(bms))*math.ceil(n/min(bns)))
    schedule = schedule_stratum_contraction(
        ts, node=node, m=m, n=n, bm=max(bms), bn=max(bns),
        mma_k=cu.mma_units[0].tile_k, sram_bytes=cu.usable_sram_bytes)
    products = _nax_products_work(ts, node, m, n, mt, nt)
    mma_us = sum(2 * macs / (node.mma_tflops(operand) * 1e6)
                 for operand, macs in _nax_mac_counts(ts, node, m, n, products))
    alu_us = (sum(w.int_ops for w in products) + schedule.unpack_ops()) / (node.alu_int_tops * 1e6)
    alu_us += sum(w.float_ops for w in products) / (node.alu_f32_tflops * 1e6)
    overlap = all(cu.mma_for(w.operand).concurrent_with_alu for w in products) and not any(
        p.stage.stages_unpack for p in schedule.products)
    compute = max(mma_us, alu_us) if overlap else mma_us + alu_us
    compute += schedule.fold_ops() / (node.alu_f32_tflops * 1e6)
    sync_us = schedule.barrier_count() * cu.barrier_latency_cycles / (cu.clock_ghz * 1e3)
    l2_bytes = sum(w.activation_bytes*nt + w.weight_bytes*mt for w in products)
    contraction_us = max(compute * node.total_cus / parallel + sync_us,
                         (schedule.dram_bytes() + out_bytes) / dram_bytes_per_us,
                         l2_bytes / (sum(d.l2_bw_gbs for d in node.dies)*1e3),
                         (sum(w.scratch_bytes for w in products) + schedule.unpack_sram_bytes()) / _nax_sram_bytes_per_us(node))
    needs_seam = ts.needs_stratum_encoder(output_bytes_per_elem == 4) or ts.ozaki_spec is not None or ts.radix_spec is not None
    if not needs_seam or not include_activation_encoding:
        return launch + contraction_us
    return launch + contraction_us + nax_activation_seam_cost_us(
        ts, m, node, source_bytes_per_elem, include_launch=include_launch,
    )


def nax_activation_seam_cost_us(
    ts: CodecTransducerSpec, rows: int, node: NodeArch, source_bytes_per_elem: float, *,
    producer_alu_ops: int = 0, producer_sfu_ops: int = 0, include_launch: bool = True,
) -> float:
    from .nax_activation import STREAM_BYTES, activation_encode_work, activation_streams, permutation_streams

    reads, index_reads, scalar_ops = activation_encode_work(ts, rows, node.primary_cu)
    packed_bytes = sum(math.prod(shape) * STREAM_BYTES[dtype]
                       for _, dtype, shape in activation_streams(ts, rows))
    index_bytes = sum(math.prod(shape) * STREAM_BYTES[dtype]
                      for _, dtype, shape in permutation_streams(ts))
    if not reads:
        return 0.0
    live = sum(st.k_len for st in ts.strata if st.stratum_kind != StratumKind.ZERO and st.residual_of is None)
    compulsory = rows * live * source_bytes_per_elem + min(index_bytes, live * STREAM_BYTES[ExecCodomain.I32]) + packed_bytes
    total_io = reads * source_bytes_per_elem + index_reads * STREAM_BYTES[ExecCodomain.I32] + packed_bytes
    dram_io = compulsory if compulsory <= min(d.l2_bytes for d in node.dies) else total_io
    dram_us = dram_io / (node.total_dram_bw_gbs * 1e3)
    l2_us = total_io / (sum(d.l2_bw_gbs for d in node.dies) * 1e3)
    compute_us = (scalar_ops + reads * producer_alu_ops) / (node.alu_f32_tflops * 1e6)
    if producer_sfu_ops:
        sfu_tops = sum(d.cus_per_die * d.cu.sfu_ops_per_cycle * d.clock_ghz * 1e-3 for d in node.dies)
        compute_us += reads * producer_sfu_ops / (sfu_tops * 1e6)
    return (node.launch_alpha_us if include_launch else 0.0) + max(dram_us, l2_us, compute_us)


NAX_DIRECT_ATOMS = {TensorAtom.BF16: "bf16", TensorAtom.INT8_SYM: "i8", TensorAtom.INT4_SYM: "i4"}


def _gen_apple_nax_cands(prog: TileMonoidProgram, node: NodeArch, tspec: CodecTransducerSpec | None, exec_codomain: ExecCodomain | None, add: _AddPlanFn) -> None:
    if prog.is_two_contract_stream:
        dk, dv, _, mma_2c_ok = _isa_2c_context(prog, node)
        if mma_2c_ok:
            cap = air_capability_for_node(node)
            extents = cap.nax_matrix_extents
            nsg = max(cap.general_simdgroups)
            def tiles(length: int) -> tuple[int, ...]:
                limit = min((e for e in extents if e >= length), default=max(extents))
                return tuple(e for e in extents if e <= limit)
            cover = max(tiles(dv))
            values = tuple(e for e in extents if dv % e == 0 or e == cover)
            for bq in tiles(prog.m):
                for bkv in tiles(prog.k):
                    for bv in values:
                        workspace = _attention_workspace(prog, node, bq, bv, bkv, dk, nsg, extents)
                        if workspace.sram_bytes > node.primary_cu.usable_sram_bytes:
                            continue
                        for sp in (1, 2, 4, 8, 16):
                            if sp == 1 or prog.k >= sp * bkv:
                                add(bq, bv, bkv, 2, nsg, False, sp, ExecutionMode.MMA, LoweringISA.APPLE_NAX,
                                    cd=ExecCodomain.BF16, attention_workspace=workspace)
        return
    if not prog.has_contraction or prog.is_interval_scan or tspec is None:
        return
    ep_c = resolve_canonical_epilogue(prog)
    cand_cds = _isa_contract_codomains(prog, node, tspec, exec_codomain)
    if not (ep_c.is_scalar_only and cand_cds):
        return
    cu = node.primary_cu
    max_sg_hw = max(1, cu.max_threads_per_tg // max(1, cu.warp_size))
    if "activation_gather" not in dict(prog.metadata) and tspec.needs_stratum_encoder(
            prog.epilogue.out_type is not None and prog.epilogue.out_type.domain.strata[0].atom is TensorAtom.FP32):
        if prog.batch != 1 or prog.indirect_domain is not None or not isinstance(prog.op, ContractOp):
            return
        if not all(st.stratum_kind in (StratumKind.ZERO, StratumKind.BF16, StratumKind.FP16, StratumKind.DIRECT_I8, StratumKind.MR, StratumKind.OZAKI) and
                   (not st.ozaki_spec or st.ozaki_spec.active_phase_channels == 1) for st in tspec.strata):
            return
        cd = ExecCodomain.I8 if ExecCodomain.I8 in tspec.legal_codomains else ExecCodomain.F16 if ExecCodomain.F16 in tspec.legal_codomains else ExecCodomain.BF16
        if cd not in cand_cds:
            return
        bms, bns, groups = _nax_matrix_geometry(tspec, node)
        bk = cu.mma_for(_CODOMAIN_TO_HW_OPERAND[cd]).tile_k
        for bm in bms:
            for bn in bns:
                for nsg in groups:
                    add(bm, bn, bk, 1, nsg, False, 1, ExecutionMode.PER_STRATUM_NAX, LoweringISA.APPLE_NAX, cd=cd)
        if len(tspec.products) == 1:
            term = tspec.products[0]
            if all(tspec.strata[i].single_scale(tspec.strata[i].k_len) for i in (term.a_stratum, term.w_stratum)):
                for sg, bm, bn in air_capability_for_node(node).direct_tiles:
                    add(bm, bn, bk, 1, sg, False, 1, ExecutionMode.PER_STRATUM_NAX, LoweringISA.APPLE_NAX, cd=cd)
        return
    if (tspec.is_direct_bf16 or tspec.is_direct_f32) and any(t.primary_atom not in NAX_DIRECT_ATOMS for t in prog.inputs[:2]):
        return
    is_sp_moe = prog.indirect_domain is not None and str(prog.indirect_domain.mode) == "grouped_moe"
    ref_mma = cu.mma_for(HwOperand.BF16) or cu.mma_units[0]
    min_tile = max(16, ref_mma.tile_m, ref_mma.tile_n)
    max_bm = min(128, max(min_tile, 1 << (max(1, int(prog.m)) - 1).bit_length()))
    max_bn = min(128, max(min_tile, 1 << (max(1, int(prog.n)) - 1).bit_length()))
    bm_grid, bn_grid, sg_grid = _pow2_range(min_tile, max_bm), _pow2_range(min_tile, max_bn), _pow2_range(1, min(4, max_sg_hw))
    if tspec.ozaki_spec is not None:
        cap = air_capability_for_node(node)
        bm_grid = tuple(m for m in cap.nax_matrix_extents if m <= max_bm)
        bn_grid = tuple(n for n in cap.nax_matrix_extents if n <= max_bn)
        sg_grid = tuple(sg for sg in cap.general_simdgroups if sg <= max_sg_hw)
    if (not is_sp_moe) and tspec.codebook_space_s > 0 and tspec.codebook_space_s < prog.n and (exec_codomain is None or exec_codomain is ExecCodomain.BF16):
        for bm in _pow2_range(min_tile, min(32, max_bm)):
            for bn in _pow2_range(64, min(512, max(64, prog.n))):
                if bn <= prog.n and (prog.n % bn) == 0:
                    add(bm, bn, 64, 2, min(4, max_sg_hw), False, 1, ExecutionMode.CODEBOOK_SPACE, LoweringISA.APPLE_NAX, cd=ExecCodomain.BF16)
    meta = dict(prog.metadata)
    ta_nax = prog.op.trans_a if isinstance(prog.op, ContractOp) else bool(meta.get("trans_a", False))
    tb_nax = prog.op.trans_b if isinstance(prog.op, ContractOp) else bool(meta.get("trans_b", True))
    raw_orp_nax = meta.get("out_radix_pack", (1, 1))
    has_orp_nax = isinstance(raw_orp_nax, (tuple, list)) and len(raw_orp_nax) == 2 and int(raw_orp_nax[0]) > 1
    sk_base_ok = (
        (not is_sp_moe)
        and int(prog.batch) == 1
        and (not ta_nax) and tb_nax
        and (not has_orp_nax)
        and (not bool(meta.get("direct_ring_publish", False)))
        and (not bool(meta.get("accum_out", False)))
        and (not bool(meta.get("has_accum", False)))
        and (not bool(meta.get("has_bias", False)))
        and (not bool(meta.get("softcap", 0.0)))
    )
    for cd in cand_cds:
        is_oz_cd = (cd == ExecCodomain.I8 and tspec.ozaki_spec is not None)
        is_direct_cd = (cd == ExecCodomain.BF16 and tspec.is_direct_bf16) or (cd == ExecCodomain.F32 and tspec.is_direct_f32) or (cd == ExecCodomain.I8 and (tspec.direct_hw_i8 or tspec.direct_hw_i4 or tspec.radix_spec is not None or is_oz_cd))
        bks = (64,) if is_direct_cd else _pow2_range(node.fwht_quantum, 128)
        if is_oz_cd:
            bks = (cu.mma_for(HwOperand.I8).tile_k,)
        em_cd = ExecutionMode.OZAKI_CRT if is_oz_cd else ExecutionMode.MMA
        k_lo_nax = int(prog.k) - int(tspec.k_hi)
        for bm in bm_grid:
            for bn in bn_grid:
                for bk in bks:
                    sk_cands: tuple[int, ...] = (1,)
                    n_base_tiles = ((int(prog.m) + bm - 1) // bm) * ((int(prog.n) + bn - 1) // bn)
                    if sk_base_ok and n_base_tiles < max(1, int(node.total_cus)) * 4:
                        legal_sp = [1]
                        for sp in (2, 4, 8):
                            if is_oz_cd:
                                oz = tspec.ozaki_spec
                                assert oz is not None
                                layout = oz.layout(prog.k)
                                n_blk_oz = layout.width // layout.block
                                if layout.channels == 1 and n_blk_oz % sp == 0:
                                    legal_sp.append(sp)
                            elif not is_direct_cd:
                                st_list = tspec.lo_strata if (cd == ExecCodomain.I8 and len(tspec.strata) >= 2) else (tspec.strata if cd != ExecCodomain.I8 else ((tspec.lo_strata[0],) if tspec.lo_strata else ()))
                                if st_list and all((int(s.k_len) // bk) >= sp and ((int(s.k_len) // bk) % sp) == 0 for s in st_list):
                                    legal_sp.append(sp)
                            elif tspec.radix_spec is not None:
                                if len(tspec.mr_strata) > 1:
                                    if all((int(s.k_len) % sp) == 0 and (int(s.k_len) // sp) >= 16 for s in tspec.mr_strata):
                                        legal_sp.append(sp)
                                elif (k_lo_nax % sp) == 0 and (k_lo_nax // sp) >= 16:
                                    legal_sp.append(sp)
                            else:
                                k_al = 64 if cd == ExecCodomain.I8 else 16
                                k_split_dim = int(prog.k) if (cd in (ExecCodomain.BF16, ExecCodomain.F32) and is_direct_cd) else k_lo_nax
                                if (k_split_dim % sp) == 0 and (k_split_dim // sp) >= k_al and ((k_split_dim // sp) % k_al) == 0:
                                    legal_sp.append(sp)
                        sk_cands = tuple(legal_sp)
                    for nsg in sg_grid:
                        for sp in sk_cands:
                            add(bm, bn, bk, 2, nsg, False, sp, em_cd, LoweringISA.APPLE_NAX, cd=cd)


def _gen_apple_simt_cands(prog: TileMonoidProgram, node: NodeArch, tspec: CodecTransducerSpec | None, exec_codomain: ExecCodomain | None, add: _AddPlanFn) -> None:
    _ = (tspec, exec_codomain)
    meta = dict(prog.metadata)
    if prog.is_two_contract_stream:
        _, dv, std_sm, _ = _isa_2c_context(prog, node)
        for sp in ((1, 2, 4, 8, 16, 32, 64, 128) if std_sm else (1,)):
            if sp <= math.ceil(prog.k / (prog.indirect_domain.page_size if prog.indirect_domain else 1)):
                add(1, dv, 1, 1, 1, False, sp, ExecutionMode.VECTOR, LoweringISA.APPLE_SIMT, cd=ExecCodomain.F32)
    elif prog.is_interval_scan:
        L_ext = max(1, int(prog.fold.domain_extent))
        for sp in (1, 2, 4, 8, 16, 32):
            if sp == 1 or (L_ext // sp) >= 32:
                add(32, min(64, max(1, prog.n)), 64, 1, 1, False, sp, ExecutionMode.VECTOR, LoweringISA.APPLE_SIMT)
    elif not prog.has_contraction:
        is_elem = prog.is_elementwise_map
        tgc_opts = (False, True) if meta.get("scale_mode", ScaleGranularity.NONE) == ScaleGranularity.PER_ROW else (False,)
        for bm in ((1, 4, 16) if not is_elem else (16, 32, 64)):
            for bk in ((min(64, max(1, prog.k)),) if is_elem else (32, 64, 128)):
                if is_elem or bk <= max(64, prog.k):
                    for st in ((1,) if is_elem else (1, 2)):
                        for nsg in (2, 4, 8):
                            for tgc in tgc_opts:
                                add(bm, min(64, max(1, prog.n)), bk, st, nsg, False, 1 if is_elem else None, ExecutionMode.VECTOR, LoweringISA.APPLE_SIMT, tgc)


def _gen_apple_ane_cands(prog: TileMonoidProgram, node: NodeArch, tspec: CodecTransducerSpec | None, exec_codomain: ExecCodomain | None, add: _AddPlanFn) -> None:
    if (not prog.has_contraction) or prog.is_two_contract_stream or prog.is_interval_scan or tspec is None:
        return
    if not _isa_offload_ok(prog, tspec, dict(prog.metadata)):
        return
    ane_fits = int(math.ceil(float(prog.k) * float(prog.n) * float(tspec.bpe_bytes))) <= int(node.primary_die.ane_sram_bytes)
    if ane_fits and _apple_ane_tflops(node) > 0.0:
        cds = _isa_contract_codomains(prog, node, tspec, exec_codomain)
        add(prog.m, prog.n, prog.k, 1, 1, False, 1, ExecutionMode.MMA, LoweringISA.APPLE_ANE, cd=cds[0] if cds else None)


def _gen_apple_sme2_cands(prog: TileMonoidProgram, node: NodeArch, tspec: CodecTransducerSpec | None, exec_codomain: ExecCodomain | None, add: _AddPlanFn) -> None:
    if (not prog.has_contraction) or prog.is_two_contract_stream or prog.is_interval_scan or tspec is None:
        return
    if not _isa_offload_ok(prog, tspec, dict(prog.metadata)):
        return
    if _apple_sme2_tflops(node) > 0.0:
        cds = _isa_contract_codomains(prog, node, tspec, exec_codomain)
        add(prog.m, prog.n, prog.k, 1, 1, False, 1, ExecutionMode.MMA, LoweringISA.APPLE_SME2, cd=cds[0] if cds else None)


def _gen_sm120_tc_cands(prog: TileMonoidProgram, node: NodeArch, tspec: CodecTransducerSpec | None, exec_codomain: ExecCodomain | None, add: _AddPlanFn) -> None:
    if prog.is_two_contract_stream:
        _, dv, std_sm, _ = _isa_2c_context(prog, node)
        if not std_sm:
            return
        is_bwd = prog.ad_phase == ADPhase.BACKWARD
        meta = dict(prog.metadata)
        eff_kvc_raw = getattr(prog, "kv_codec", None)
        eff_ig = meta.get("index_gather") if isinstance(meta.get("index_gather"), IndexGatherSpec) else None
        is_paged = bool((prog.indirect_domain is not None or eff_ig is not None) and prog.dual_view_kv is None and not is_bwd)
        need_bkv64 = is_bwd
        if is_paged:
            from .codec_algebra import AtomKind, KVCacheCodec
            kv_atom_nvfp4 = bool(len(prog.inputs) >= 2 and prog.inputs[1].primary_atom == TensorAtom.NVFP4_E2M1)
            eff_shared_pool = bool(
                meta.get("shared_kv_pool", False)
                or (isinstance(eff_kvc_raw, KVCacheCodec) and (eff_kvc_raw.key_value_tied or eff_kvc_raw.kv_mode in ("tied_kv", "mla_latent")))
            )
            kvc_nvfp4 = bool(eff_kvc_raw is not None and any(getattr(n, "kind", None) == AtomKind.FP4_E2M1 for n in eff_kvc_raw.walk()))
            need_bkv64 = bool(meta.get("nvfp4_kv", False) or eff_shared_pool or kv_atom_nvfp4 or kvc_nvfp4 or eff_ig is not None)
        bkvs: tuple[int, ...] = (64,) if need_bkv64 else (32, 64)
        if not need_bkv64 and prog.indirect_domain is not None and prog.indirect_domain.mode is IndirectMode.PAGED_KV:
            ps = max(1, int(prog.indirect_domain.page_size))
            bkvs = tuple(b for b in bkvs if (b % ps) == 0 or (ps % b) == 0) or ((ps, ps * 2) if ps >= 16 else bkvs)
        sp_cands = (1,) if (is_bwd or is_paged or prog.dual_view_kv is not None) else (1, 2, 4, 8)
        for bkv in (b for b in bkvs if b <= max(64, prog.k)):
            for st in (1, 2, 3):
                for nsg in (4, 8):
                    for qr in (False, True):
                        for sp in sp_cands:
                            if sp == 1 or prog.k >= sp * bkv:
                                add(64, dv, bkv, st, nsg, qr, sp, ExecutionMode.MMA, LoweringISA.SM120_TC)
        return
    if not prog.has_contraction or prog.is_interval_scan or tspec is None:
        return
    if prog.indirect_domain is not None and prog.indirect_domain.mode is IndirectMode.GROUPED_MOE:
        return
    from .scheduled_tile_ir import sm120_radix
    mr_p_sm = sm120_radix(tspec)
    cand_cds = _isa_contract_codomains(prog, node, tspec, exec_codomain)
    if not cand_cds:
        return
    cu = node.primary_cu
    max_sg_hw = max(1, cu.max_threads_per_tg // max(1, cu.warp_size))
    max_bm_sm = min(256, max(64, 1 << (max(1, int(prog.m)) - 1).bit_length()))
    bm_tiles, bn_tiles, sm_sgs = _pow2_range(64, max_bm_sm), _pow2_range(64, 128), _pow2_range(4, min(8, max_sg_hw))
    # Multi-stratum codec staging executes a block of 64 BF16 values
    # regardless of the width of the incoming activation stream.
    bf16_strata = (len(tspec.strata) > 1 and tspec.ozaki_spec is None
                   and all(sm120_stratum_mma(st) == ExecCodomain.BF16 for st in tspec.strata))
    if bf16_strata:
        cand_cds = (ExecCodomain.BF16,)
    for cd in cand_cds:
        is_oz_sm = (cd == ExecCodomain.I8 and tspec.ozaki_spec is not None)
        min_bk = 32 if (tspec.is_direct_bf16 or tspec.is_direct_f32 or mr_p_sm is not None or is_oz_sm) else node.fwht_quantum
        max_bk_sm = 128
        if is_oz_sm and tspec.ozaki_spec is not None:
            layout = tspec.ozaki_spec.layout(prog.k)
            max_bk_sm = min(max_bk_sm, max(min_bk, layout.block))
        bks_sm = (64,) if bf16_strata else _pow2_range(min_bk, max_bk_sm)
        em_sm = ExecutionMode.OZAKI_CRT if is_oz_sm else ExecutionMode.MMA
        for bm in bm_tiles:
            for bn in bn_tiles:
                for bk in bks_sm:
                    for st in (2, 3):
                        for nsg in sm_sgs:
                            min_sk_k = max(bk, int(mr_p_sm.k_window)) if mr_p_sm is not None else bk
                            for sp in _pow2_range(1, 8):
                                if sp == 1 or ((not is_oz_sm) and prog.k >= sp * min_sk_k):
                                    add(bm, bn, bk, st, nsg, False, sp, em_sm, LoweringISA.SM120_TC, cd=cd)


def _gen_sm120_simt_cands(prog: TileMonoidProgram, node: NodeArch, tspec: CodecTransducerSpec | None, exec_codomain: ExecCodomain | None, add: _AddPlanFn) -> None:
    _ = (tspec, exec_codomain)
    if prog.is_two_contract_stream:
        _, dv, std_sm, _ = _isa_2c_context(prog, node)
        if std_sm and node.supports_isa(LoweringISA.SM120_TC):
            return
        is_bwd = prog.ad_phase == ADPhase.BACKWARD
        bkvs: tuple[int, ...] = (64,) if is_bwd else (32, 64)
        if prog.indirect_domain is not None and prog.indirect_domain.mode is IndirectMode.PAGED_KV:
            ps = max(1, int(prog.indirect_domain.page_size))
            bkvs = tuple(b for b in bkvs if (b % ps) == 0 or (ps % b) == 0) or ((ps, ps * 2) if ps >= 16 else bkvs)
        for bkv in (b for b in bkvs if b <= max(64, prog.k)):
            for st in (1, 2, 3):
                for nsg in (4, 8):
                    for qr in (False, True):
                        add(64, dv, bkv, st, nsg, qr, 1, ExecutionMode.VECTOR, LoweringISA.SM120_SIMT)
    elif prog.is_interval_scan:
        L_ext = max(1, int(prog.fold.domain_extent))
        for sp in (1, 2, 4, 8, 16, 32):
            if sp == 1 or (L_ext // sp) >= 32:
                add(32, min(64, max(1, prog.n)), 64, 1, 4, False, sp, ExecutionMode.VECTOR, LoweringISA.SM120_SIMT)
    elif prog.indirect_domain is not None and prog.indirect_domain.mode is IndirectMode.GROUPED_MOE:
        x_atom = prog.inputs[0].primary_atom if prog.inputs else TensorAtom.BF16
        if exec_codomain not in (None, ExecCodomain.BF16, ExecCodomain.F32) or x_atom not in (TensorAtom.BF16, TensorAtom.FP32):
            return
        cd_gm = exec_codomain if exec_codomain is not None else (ExecCodomain.F32 if x_atom == TensorAtom.FP32 else ExecCodomain.BF16)
        for nsg in (4, 8):
            add(4, nsg, 64, 1, nsg, False, 1, ExecutionMode.VECTOR, LoweringISA.SM120_SIMT, False, cd=cd_gm)
    elif not prog.has_contraction:
        is_elem = prog.is_elementwise_map
        for bm in ((1, 4, 16) if not is_elem else (16, 32, 64)):
            for bk in ((min(64, max(1, prog.k)),) if is_elem else (32, 64, 128)):
                if is_elem or bk <= max(64, prog.k):
                    for st in ((1,) if is_elem else (1, 2)):
                        for nsg in (2, 4, 8):
                            add(bm, min(64, max(1, prog.n)), bk, st, nsg, False, 1 if is_elem else None, ExecutionMode.VECTOR, LoweringISA.SM120_SIMT, False)


def _gen_python_ref_cands(prog: TileMonoidProgram, node: NodeArch, tspec: CodecTransducerSpec | None, exec_codomain: ExecCodomain | None, add: _AddPlanFn) -> None:
    _ = (prog, node, tspec, exec_codomain)
    add(1, 1, 1, 1, 1, False, 1, ExecutionMode.PYTHON_REF, LoweringISA.PYTHON_REF, cd=ExecCodomain.F32)


_ISA_CANDIDATE_GENERATORS: dict[LoweringISA, Callable[[TileMonoidProgram, NodeArch, CodecTransducerSpec | None, str | None, _AddPlanFn], None]] = {
    LoweringISA.APPLE_NAX: _gen_apple_nax_cands,
    LoweringISA.APPLE_SIMT: _gen_apple_simt_cands,
    LoweringISA.APPLE_ANE: _gen_apple_ane_cands,
    LoweringISA.APPLE_SME2: _gen_apple_sme2_cands,
    LoweringISA.SM120_TC: _gen_sm120_tc_cands,
    LoweringISA.SM120_SIMT: _gen_sm120_simt_cands,
    LoweringISA.PYTHON_REF: _gen_python_ref_cands,
}
assert set(_ISA_CANDIDATE_GENERATORS.keys()) == set(LoweringISA), "Incomplete _ISA_CANDIDATE_GENERATORS registry"


def pass_select_pareto_tile_plans(
    prog: TileMonoidProgram, node: NodeArch, *, max_frontier: int = 8,
    engine_id: str | None = None, exec_codomain: ExecCodomain | None = None,
) -> TileMonoidProgram:
    priced = pass_price_tile_plans(prog, node, max_frontier=max_frontier,
                                   engine_id=engine_id, exec_codomain=exec_codomain)
    return replace(priced, selected_plan=priced.pareto_frontier[0] if priced.pareto_frontier else None)


def pass_price_tile_plans(
    prog: TileMonoidProgram, node: NodeArch, *, max_frontier: int | None = None,
    engine_id: str | None = None, exec_codomain: ExecCodomain | None = None,
) -> TileMonoidProgram:
    """Single hardware-polytope tile & target solver driven by ``node.supported_isas`` + ``prog.fold``."""
    args = prog, node, max_frontier, engine_id, exec_codomain
    try:
        hash(args)
    except TypeError:
        return _price_tile_candidates(*args)
    return replace(prog, pareto_frontier=_cached_tile_frontier(*args), selected_plan=None)


@air_cache(512, 1)
def _cached_tile_frontier(*args):
    return _price_tile_candidates(*args).pareto_frontier


def _price_tile_candidates(prog, node, max_frontier, engine_id, exec_codomain):
    reject_dense_int8_materialization(prog)
    meta = dict(prog.metadata)
    ac, skip_fwht = _effective_contraction_codec(prog, prog.is_two_contract_stream), bool(meta.get("skip_fwht", False))
    tspec = lower_codec_to_transducer(ac, int(prog.k), node, skip_fwht=skip_fwht) if ac is not None else None
    req_eng = str(engine_id).strip().lower() if engine_id is not None else None
    cands: list[ParetoTilePlan] = []
    nax_frame = None
    def add(bm: int, bn: int, bk: int, st: int, nsg: int, qr: bool, sp: int | None,
            mode: ExecutionMode, isa: LoweringISA, tgc: bool = False, cd: ExecCodomain | None = None,
            attention_workspace: StreamingSoftmaxWorkspace | None = None) -> None:
        if req_eng is not None and isa_engine_id(isa) != req_eng: return
        from .scheduled_tile_ir import staging_budgets
        nonlocal nax_frame
        if mode == ExecutionMode.PER_STRATUM_NAX and nax_frame is None:
            nax_frame = _nax_frame_words(prog, node, tspec)
        budgets = staging_budgets(tspec, node.primary_cu, nsg) if mode == ExecutionMode.PER_STRATUM_NAX else (None,)
        seen = set()
        for budget in budgets:
            p = _evaluate_candidate_plan(
                prog, node, bm, bn, bk, st, nsg, qr, split_override=sp, exec_mode=mode,
                lowering_isa=isa, transducer=tspec, exec_codomain_override=cd, use_tg_cache=tgc,
                stage_budget=budget, nax_frame=nax_frame, attention_workspace=attention_workspace)
            if p is not None and p.sram_bytes not in seen:
                seen.add(p.sram_bytes)
                cands.append(p)
    for isa_name in node.supported_isas:
        isa = LoweringISA(isa_name)
        if req_eng is not None and isa_engine_id(isa) != req_eng:
            continue
        _ISA_CANDIDATE_GENERATORS[isa](prog, node, tspec, exec_codomain, add)
    if not cands: raise ValueError(f"No feasible ParetoTilePlan for {prog.name!r} ({prog.kind}, {prog.m}x{prog.n}x{prog.k}, engine={req_eng!r}, codomain={exec_codomain!r}) on {node.sku_id!r}")
    def _plan_key(c: ParetoTilePlan) -> tuple[float, int, int, int, float]:
        return (
            c.est_us,
            -(c.active_tgs_per_cu * c.num_subgroups),
            -c.active_tgs_per_cu,
            c.est_regs_per_thread,
            -c.arithmetic_intensity,
        )
    cands.sort(key=_plan_key)
    frontier: list[ParetoTilePlan] = []
    for c in cands:
        if max_frontier is not None and len(frontier) >= max_frontier: break
        c_warps = c.active_tgs_per_cu * c.num_subgroups
        if not any((f.exec_codomain == c.exec_codomain and f.exec_mode == c.exec_mode and f.est_us <= c.est_us and f.active_tgs_per_cu >= c.active_tgs_per_cu and (f.active_tgs_per_cu * f.num_subgroups) >= c_warps and f.arithmetic_intensity >= c.arithmetic_intensity and f.split_factor <= c.split_factor) and (f.est_us < c.est_us or f.active_tgs_per_cu > c.active_tgs_per_cu or (f.active_tgs_per_cu * f.num_subgroups) > c_warps or f.arithmetic_intensity > c.arithmetic_intensity or f.split_factor < c.split_factor) for f in frontier):
            frontier.append(c)
    return replace(prog, pareto_frontier=tuple(frontier), selected_plan=None)

# 6. Collectives, Pipeline Driver, Adjoint Functor, & Machine Backends

def compile_tile_monoid_program(prog: TileMonoidProgram, node: NodeArch, *, collective: ClusterCollectiveSpec | None = None, fabric: InterconnectFabric | None = None, participants: Sequence[Placement] | None = None, engine_id: str | None = None, exec_codomain: ExecCodomain | None = None) -> TileMonoidProgram:
    p = pass_elaborate_uniformity_and_lifetimes(pass_solve_sram_swizzle(pass_split_affine_domains(pass_select_pareto_tile_plans(pass_elaborate_multi_stratum_domains(prog, node), node, engine_id=engine_id, exec_codomain=exec_codomain), node), node), node)
    return replace(p, arch_name=p.arch_name or node.sku_id, collective_spec=collective or p.collective_spec)

def _flip_params(params: tuple[tuple[str, Any], ...], flips: dict[str, dict[Any, Any]]) -> tuple[tuple[str, Any], ...]:
    return tuple((k, flips[k][v] if (k in flips and v in flips[k]) else (not v if (k == "transition_transpose" and isinstance(v, bool) and k in flips) else v)) for k, v in params)

def _transpose_last_two(layout: LayoutMorphism, fallback_shape: tuple[int, ...], atom: TensorAtom) -> LayoutMorphism:
    return layout.transpose(tuple(range(len(layout.shape) - 2)) + (len(layout.shape) - 1, len(layout.shape) - 2)) if len(layout.shape) >= 2 else _row_major_layout(fallback_shape, atom)

def adjoint_tile_monoid_program(prog: TileMonoidProgram) -> TileMonoidProgram:
    ind, mon = prog.indirect_domain, prog.monoid
    fl = {"direction": {"dispatch": "combine", "combine": "dispatch", "forward": "backward", "backward": "forward"}, "ep_direction": {"dispatch": "combine", "combine": "dispatch"}, "index_map_kind": {"gather": "scatter", "scatter": "gather"}, "gather_scatter_mode": {"gather_gemm_scatter": "scatter_gemm_gather_bwd", "scatter_gemm_gather_bwd": "gather_gemm_scatter"}}
    clear_sched: dict[str, Any] = dict(uniform_values=(), lane_values=(), async_schedule=(), alias_slices=(), sram_layouts=(), pareto_frontier=(), selected_plan=None, collective_schedule=(), fabric_schedule=None, est_exposed_comm_us=0.0)
    if ind is not None and ind.mode is IndirectMode.RAGGED_EP:
        is_d, n_in, n_out = (ind.direction is IndirectDirection.DISPATCH), (prog.epilogue.out_type or prog.inputs[0]), (prog.inputs[0] if prog.inputs else prog.epilogue.out_type)
        nm = int(n_out.shape[0]) if (n_out and n_out.shape) else prog.m
        nb = tuple(replace(n, src_name=n_in.name, expr_kind="ep_combine" if is_d else "ep_dispatch", params=_flip_params(n.params, fl)) if isinstance(n, MapCoordNode) else n for n in prog.fold.body)
        return replace(prog, kind="ragged_ep_combine" if is_d else "ragged_ep_dispatch", m=nm, inputs=(n_in,), fold=replace(prog.fold, monoid=sum_monoid(nm, prog.n), body=nb), epilogue=replace(prog.epilogue, expr_kind="ep_combine_reduce" if is_d else "ep_dispatch_pack", params=_flip_params(prog.epilogue.params, fl), out_type=n_out), metadata=_flip_params(prog.metadata, fl), indirect_domain=replace(ind, gather_indices_buf=ind.scatter_indices_buf, scatter_indices_buf=ind.gather_indices_buf, direction="combine" if is_d else "dispatch"), **clear_sched)
    if ind is not None and ind.mode is IndirectMode.GROUPED_MOE:
        is_f, nn, nk = (ind.direction is IndirectDirection.FORWARD), int(prog.k), int(prog.n)
        t_in, t_out, wo = (prog.epilogue.out_type or prog.inputs[0]), prog.inputs[0], (prog.inputs[1] if len(prog.inputs) > 1 else prog.inputs[0])
        t_w = TensorType(wo.name, (prog.batch, nn, nk), wo.domain, _transpose_last_two(wo.layout, (prog.batch, nn, nk), wo.primary_atom), wo.uniformity)
        nb = tuple(replace(n, lhs=t_in, rhs=t_w, m=prog.m, n=nn, k=nk, stratum_ops=()) if isinstance(n, ContractNode) else replace(n, params=_flip_params(n.params, fl), guard=AffineGuard.bounds(nk)) for n in prog.fold.body)
        md = dict(_flip_params(prog.metadata, fl))
        md.update({"adjoint_of": "grouped_moe", "grad_roles": ("dX_scatter_add", "dW_grouped")}) if is_f else (md.pop("adjoint_of", None), md.pop("grad_roles", None))
        return replace(prog, kind="grouped_moe_bwd" if is_f else "grouped_moe", n=nn, k=nk, inputs=(t_in, t_w), fold=replace(prog.fold, domain_extent=nk, monoid=sum_monoid(prog.m, nn), body=nb), epilogue=replace(prog.epilogue, expr_kind="grouped_moe_bwd_scatter_add" if is_f else "grouped_moe_epilogue", params=_flip_params(prog.epilogue.params, fl), out_type=t_out), metadata=tuple(md.items()), indirect_domain=replace(ind, gather_indices_buf=ind.scatter_indices_buf, scatter_indices_buf=ind.gather_indices_buf, direction="backward" if is_f else "forward"), **clear_sched)
    mp_adj = classify_monoid_algebra(mon.resolved_combine_ir)
    if isinstance(prog.op, ScanOp) or mp_adj.is_affine_scan or mp_adj.is_matrix_scan:
        df = {"direction": {ScanDirection.FORWARD: ScanDirection.REVERSE, ScanDirection.REVERSE: ScanDirection.FORWARD}, "scan_direction": {ScanDirection.FORWARD: ScanDirection.REVERSE, ScanDirection.REVERSE: ScanDirection.FORWARD}, "transition_transpose": {}}
        nb = tuple(replace(n, params=_flip_params(n.params, df)) if isinstance(n, MapCoordNode) else n for n in prog.fold.body)
        ml = list(_flip_params(prog.metadata, df)) + ([] if any(k == "scan_direction" for k, _ in prog.metadata) else [("scan_direction", ScanDirection.REVERSE)])
        new_op = replace(prog.op, direction=(ScanDirection.FORWARD if prog.op.direction is ScanDirection.REVERSE else ScanDirection.REVERSE)) if isinstance(prog.op, ScanOp) else prog.op
        return replace(prog, op=new_op, fold=replace(prog.fold, body=nb), epilogue=replace(prog.epilogue, params=_flip_params(prog.epilogue.params, df)), metadata=tuple(ml), **clear_sched)
    if mp_adj.is_online_softmax:
        nf, nc, md = replace(prog.fold, monoid=sum_monoid(prog.m, prog.n)), (replace(prog.collective_spec, alg_op=PURE_MONOIDS[MonoidKind.SUM]) if prog.collective_spec else None), dict(prog.metadata)
        if ind is not None and ind.mode is IndirectMode.PAGED_KV:
            md.update({"adjoint_of": "paged_kv_online_softmax", "grad_roles": ("dQ_c0_add", "dK_dV_indirect_scatter_add"), "indirect_scatter_buf": ind.page_table_buf})
            ep_p = {**dict(prog.epilogue.params), "page_table_buf": ind.page_table_buf, "page_size": int(ind.page_size), "scatter_add_dkv": True}
            return replace(prog, kind="paged_attention_bwd_c0", fold=nf, epilogue=replace(prog.epilogue, inputs=("acc_dq", "acc_dk_scatter", "acc_dv_scatter"), expr_kind="paged_softmax_bwd_dq_dkv_scatter_add", params=tuple(ep_p.items())), collective_spec=nc, metadata=tuple(md.items()), indirect_domain=replace(ind, scatter_indices_buf=ind.page_table_buf, direction="backward"), **clear_sched)
        md.update({"adjoint_of": "c1_online_softmax", "grad_roles": ("dQ", "dK_dV")})
        return replace(prog, kind="softmax_bwd_c0", fold=nf, epilogue=replace(prog.epilogue, inputs=("acc_dq", "acc_dk", "acc_dv"), expr_kind="softmax_bwd_dq_dkv"), collective_spec=nc, metadata=tuple(md.items()), **clear_sched)
    has_stale = bool(prog.selected_plan is not None or prog.pareto_frontier or prog.sram_layouts or prog.uniform_values or prog.lane_values or prog.async_schedule or prog.alias_slices or prog.collective_schedule or prog.fabric_schedule is not None or prog.est_exposed_comm_us != 0.0)
    return replace(prog, **clear_sched) if has_stale else prog

def derive_row_reduce_xor_masks_from_morphism(warp_size: int, mma_morphism_fn: Callable[[int], tuple[tuple[int, int], ...]]) -> tuple[int, ...]:
    r2l: dict[int, set[int]] = {}
    for lane in range(warp_size):
        for r, _ in mma_morphism_fn(lane): r2l.setdefault(r, set()).add(lane)
    if not r2l: return ()
    sample, masks, bit = next(iter(r2l.values())), [], 1
    while bit < warp_size:
        if all((l ^ bit) in sample for l in sample): masks.append(bit)
        bit <<= 1
    return tuple(masks)

def _dominant_mma_spec(prog: TileMonoidProgram, node: NodeArch) -> MmaUnitSpec:
    best = max(((s.col_extent, s.mma_spec) for it in prog.fold.body if isinstance(it, ContractNode) for s in it.stratum_ops if s.mma_spec is not None), default=None, key=lambda x: x[0])
    return best[1] if best is not None else node.primary_cu.mma_units[0]

def _lower_plan_desc(backend: Any, prog: TileMonoidProgram, bname: str, sg_key: str, tma_oob: bool) -> dict[str, Any]:
    if (plan := prog.selected_plan) is None: raise ValueError("TileMonoidProgram must be elaborated before lowering")
    from .codec_algebra import codec_expr_tag
    return {
        "backend": bname, "exec_mode": plan.exec_mode.value, "way_tag": plan.way_tag, "bm": plan.bm, "bn": plan.bn, "bk": plan.bk, "stages": plan.stages, sg_key: plan.num_subgroups,
        "threads": plan.num_subgroups * backend.node.primary_cu.warp_size, "split_factor": plan.split_factor, "requires_combine": plan.split_factor > 1,
        "swizzle_bits": plan.swizzle_bits, "uses_tma_oob_zero": tma_oob and plan.uses_hw_oob_zero, "row_reduce_xor_masks": backend.derive_row_reduce_xor_masks(_dominant_mma_spec(prog, backend.node)),
        "domain_partitions": prog.fold.domain_partitions, "sram_bytes": plan.sram_bytes, "collective_ops": len(prog.collective_schedule),
        "collective_wire_codec": codec_expr_tag(prog.collective_spec.codec) if prog.collective_spec else "none", "est_exposed_comm_us": prog.est_exposed_comm_us,
        "indirect_mode": prog.indirect_domain.mode if prog.indirect_domain is not None else "dense",
    }

@dataclass(frozen=True)
class SM120TileBackend:
    node: NodeArch = RTX_5090_NODE
    def mma_morphism(self, spec: MmaUnitSpec, lane_id: int) -> tuple[tuple[int, int], ...]:
        g, t, rh, cs = lane_id // 4, lane_id % 4, max(1, int(spec.tile_m) // 2), max(1, int(spec.tile_n) // 4)
        return tuple((r, t * cs + c) for r in (g, g + rh) for c in range(cs))
    def derive_row_reduce_xor_masks(self, spec: MmaUnitSpec) -> tuple[int, ...]: return derive_row_reduce_xor_masks_from_morphism(self.node.primary_cu.warp_size, lambda l: self.mma_morphism(spec, l))
    def lower_plan_descriptor(self, prog: TileMonoidProgram) -> dict[str, Any]: return _lower_plan_desc(self, prog, "cuda_sm120", "num_warps", True)

@dataclass(frozen=True)
class AppleAirTileBackend:
    node: NodeArch = M5_MAX_NODE
    def mma_morphism(self, spec: MmaUnitSpec, lane_id: int) -> tuple[tuple[int, int], ...]:
        r, c, rs = lane_id // 8, lane_id % 8, max(1, int(spec.tile_m) // 2)
        return ((r, c), (r + rs, c))
    def derive_row_reduce_xor_masks(self, spec: MmaUnitSpec) -> tuple[int, ...]: return derive_row_reduce_xor_masks_from_morphism(self.node.primary_cu.warp_size, lambda l: self.mma_morphism(spec, l))
    def lower_plan_descriptor(self, prog: TileMonoidProgram) -> dict[str, Any]: return _lower_plan_desc(self, prog, "metal_air", "nsg", False)

__all__ = [
    "AS5_METAL4_TILE_ALGEBRA", "AffineGuard", "AliasSlice", "AppleAirTileBackend", "AsyncOp", "CanonicalEpiloguePlan",
    "ClusterCollectiveSpec", "CodecTransducerSpec", "CollectiveOp", "CollectiveStageToken", "ContractNode", "DomainPartition", "DualViewPayloadMorphism",
    "EpilogueNode", "FpContract", "HardwareTileAlgebra", "IndirectTileDomain", "InterconnectFabric", "InterconnectLink",
    "LayoutMorphism", "LinearTypestateError", "LoweringISA", "MapCoordNode", "MixedRadixSpec", "MonoidFoldNode", "MonoidSpec",
    "OrthoTransformKind", "ParetoTilePlan", "Placement", "RaggedExtent", "RowOpKind", "SM120TileBackend", "SM120_TILE_ALGEBRA",
    "SplitReductionPlan", "StratumMmaOp", "StratumPackKind", "SyncDomain", "TB5_MESH0_RDMA_LINK", "TensorType",
    "TileMonoidProgram", "TileOpExpr", "TileRegion", "TileStageToken", "TileTransferEdge",
    "TransferMechanism", "Uniformity",
    "adjoint_tile_monoid_program", "adjoint_tile_transfer_edge",
    "affine_scan_monoid", "compile_tile_monoid_program", "custom_monoid", "derive_row_reduce_xor_masks_from_morphism",
    "gumbel_max_monoid", "ir_ortho", "ir_pack", "ir_row_op", "ir_source", "lift_affine_scan_to_tile_ir",
    "lift_contract_to_tile_ir", "lift_matrix_scan_to_tile_ir", "lift_paged_attention_to_tile_ir", "lift_pointwise_to_tile_ir",
    "lift_recurrent_carry_to_tile_ir", "lift_repr_convert_to_tile_ir", "lift_rms_norm_to_tile_ir", "lift_rope_to_tile_ir",
    "lift_streaming_fold_to_tile_ir", "lift_streaming_softmax_to_tile_ir", "lift_welford_to_tile_ir", "matrix_scan_monoid", "online_lse_monoid",
    "online_softmax_monoid", "pass_elaborate_multi_stratum_domains", "pass_elaborate_uniformity_and_lifetimes",
    "pass_price_tile_plans", "pass_select_pareto_tile_plans", "pass_solve_sram_swizzle", "pass_split_affine_domains",
    "pass_split_reduction_axis", "reject_dense_int8_materialization", "resolve_canonical_epilogue", "solve_zero_conflict_swizzle", "sparse_tile_max_tasks", "sum_monoid",
    "tile_algebra_for_target", "verify_disjoint_aliases", "verify_linear_collective_tokens",
    "verify_linear_tokens", "welford_monoid",
]
