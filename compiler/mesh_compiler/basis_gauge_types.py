# SPDX-License-Identifier: Apache-2.0
"""Phantom Basis x Gauge Type System, Orthogonal Bases, ErrorBudget, and Sync Topology (stdlib only)."""

from __future__ import annotations

from .operation_types import MONOID_ALIASES, FrameKind, RewriteOp

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
import math
import sys
from typing import TYPE_CHECKING, Any, Literal, TypedDict, TypeVar, assert_never

if TYPE_CHECKING:
    from .codec_algebra import CodecExpr


from .abi_schema import RAD_SIGN_MASK64, recover_walsh_row64 as _recover_walsh_row_from_mask, walsh_row_mask64 as _walsh_row_mask64_local

_E = TypeVar("_E", bound=Enum)


class BasisGaugeTypeError(TypeError):
    """Raised statically when an IR op violates Basis x Gauge algebraic soundness."""
    def __init__(self, message: str, *, op: str = "", expected: str = "", actual: str = "") -> None:
        super().__init__(message)
        self.op, self.expected, self.actual = op, expected, actual


from .operation_types import GainMode as ScanGainMode, MonoidKind, ScanDirection

MonoidAlgebraClass = MonoidKind


class IndirectMode(str, Enum):
    GROUPED_MOE = "grouped_moe"; PAGED_KV = "paged_kv"; RAGGED_EP = "ragged_ep"

class OrthoKind(str, Enum):
    NONE = "none"; RADEMACHER_FWHT = "rademacher_fwht"; PLAIN_FWHT = "plain_fwht"
    PERM = "perm"; ROPE = "rope"; ROUTER_PROJ = "router_proj"; ROTATION = "rotation"


@dataclass(frozen=True)
class OrthoBasis:
    """Exact orthogonal transform descriptor (cancellation requires equality)."""
    kind: OrthoKind = OrthoKind.NONE; axis: int = -1; block_size: int = 1; block_origin: int = 0
    perm_id: str | None = None; rad_sign_mask: int = 0; norm_factor: float = 1.0

    @property
    def is_hadamard(self) -> bool: return self.kind in (OrthoKind.RADEMACHER_FWHT, OrthoKind.PLAIN_FWHT)
    @property
    def is_self_adjoint(self) -> bool:
        if self.kind in (OrthoKind.NONE, OrthoKind.PLAIN_FWHT):
            return True
        if self.kind == OrthoKind.RADEMACHER_FWHT:
            m = int(self.rad_sign_mask) & ((1 << 64) - 1)
            return m == 0 or m == ((1 << 64) - 1)
        return False
    @property
    def commutes_with_scalar_norm(self) -> bool:
        return self.kind in (OrthoKind.NONE, OrthoKind.RADEMACHER_FWHT, OrthoKind.PLAIN_FWHT, OrthoKind.PERM, OrthoKind.ROTATION)

    def to_basis_type(
        self, *, is_transposed: bool = False, theta_id: str = "default", rope_sign: Literal[1, -1] = 1
    ) -> BasisType:
        """Lossless projection into the phantom ``BasisType`` ADT inside ``AlgebraicFrame``."""
        if self.kind == OrthoKind.NONE:
            return IDENTITY_BASIS_TYPE
        if self.kind == OrthoKind.ROPE:
            eff_sign: Literal[1, -1] = (-1 if rope_sign == 1 else 1) if is_transposed else rope_sign
            return RopeBasis(self.perm_id or theta_id, eff_sign, block_size=max(1, int(self.block_size) or 2))
        if self.kind in (OrthoKind.PLAIN_FWHT, OrthoKind.RADEMACHER_FWHT):
            bs = int(self.block_size) or 64
            rm = int(self.rad_sign_mask) & ((1 << 64) - 1)
            eff_tr = bool(is_transposed) and (not self.is_self_adjoint)
            if self.kind == OrthoKind.PLAIN_FWHT and rm == 0:
                return Fwht64Basis(0, 0, block_size=bs, is_transposed=False)
            if rm == int(RAD_SIGN_MASK64) and bs == 64 and not eff_tr:
                return FWHT64_BASIS_TYPE
            w_row = _recover_walsh_row_from_mask(rm ^ int(RAD_SIGN_MASK64))
            return Fwht64Basis(w_row if w_row is not None else 0, rm, block_size=bs, is_transposed=eff_tr)
        return GeneralOrthoBasis(
            self.kind, int(self.block_size), int(self.axis), int(self.block_origin),
            self.perm_id, int(self.rad_sign_mask), float(self.norm_factor), bool(is_transposed),
        )


IDENTITY_BASIS = OrthoBasis()
RAD_FWHT64_BASIS = OrthoBasis(OrthoKind.RADEMACHER_FWHT, -1, 64, 0, None, RAD_SIGN_MASK64, 0.125)
BENT_SIGN_MASK64: int = 0x8777788878887888
BENT_FWHT64_BASIS = OrthoBasis(OrthoKind.RADEMACHER_FWHT, -1, 64, 0, None, BENT_SIGN_MASK64, 0.125)

_MONOID_ALIASES = {**MONOID_ALIASES, **{kind.value: kind for kind in MonoidKind}}
_GAIN_MODE_ALIASES: dict[str, ScanGainMode] = {
    "": ScanGainMode.SCALAR, "scalar": ScanGainMode.SCALAR, "block_scalar": ScanGainMode.SCALAR,
    "diag": ScanGainMode.DIAG, "diagonal": ScanGainMode.DIAG, "per_channel": ScanGainMode.DIAG, "vector": ScanGainMode.DIAG,
    "matrix": ScanGainMode.MATRIX_WY, "matrix_wy": ScanGainMode.MATRIX_WY, "compact_wy": ScanGainMode.MATRIX_WY,
}
_DIRECTION_ALIASES: dict[str, ScanDirection] = {
    "": ScanDirection.FORWARD, "forward": ScanDirection.FORWARD, "fwd": ScanDirection.FORWARD, "prefix": ScanDirection.FORWARD,
    "reverse": ScanDirection.REVERSE, "rev": ScanDirection.REVERSE, "backward": ScanDirection.REVERSE, "suffix": ScanDirection.REVERSE,
}
_INDIRECT_MODE_ALIASES: dict[str, IndirectMode] = {
    "grouped_moe": IndirectMode.GROUPED_MOE, "paged_kv": IndirectMode.PAGED_KV, "ragged_ep": IndirectMode.RAGGED_EP,
}

def _parse_enum(raw: str | _E, cls: type[_E], aliases: Mapping[str, _E], op: str, label: str) -> _E:
    if isinstance(raw, cls): return raw
    key = str(raw).strip().lower()
    if key in aliases: return aliases[key]
    raise BasisGaugeTypeError(f"Unknown {label} {raw!r}", op=op, expected=cls.__name__, actual=repr(raw))

def parse_monoid_kind(raw: str | MonoidAlgebraClass) -> MonoidAlgebraClass:
    return _parse_enum(raw, MonoidAlgebraClass, _MONOID_ALIASES, "parse_monoid_kind", "monoid kind")
def parse_scan_gain_mode(raw: str | ScanGainMode) -> ScanGainMode:
    return _parse_enum(raw, ScanGainMode, _GAIN_MODE_ALIASES, "parse_scan_gain_mode", "scan gain mode")
def parse_scan_direction(raw: str | ScanDirection) -> ScanDirection:
    return _parse_enum(raw, ScanDirection, _DIRECTION_ALIASES, "parse_scan_direction", "scan direction")
def parse_indirect_mode(raw: str | IndirectMode) -> IndirectMode:
    return _parse_enum(raw, IndirectMode, _INDIRECT_MODE_ALIASES, "parse_indirect_mode", "indirect mode")


# 2. Phantom Basis x Gauge Algebraic Frame ADT

@dataclass(frozen=True)
class IdentityBasis:
    kind: FrameKind = FrameKind.IDENTITY
    def pretty(self) -> str: return "Identity"

@dataclass(frozen=True)
class Fwht64Basis:
    walsh_row: int = 0; rad_sign_mask: int | None = None
    block_size: int = 64; is_transposed: bool = False; kind: FrameKind = FrameKind.FWHT64

    @property
    def effective_rad_sign_mask(self) -> int:
        if self.rad_sign_mask is not None:
            return int(self.rad_sign_mask) & ((1 << 64) - 1)
        return (int(RAD_SIGN_MASK64) ^ _walsh_row_mask64_local(self.walsh_row)) & ((1 << 64) - 1)

    @property
    def is_self_adjoint(self) -> bool:
        m = self.effective_rad_sign_mask
        return m == 0 or m == ((1 << 64) - 1)

    def to_ortho_basis(self, *, axis: int = -1) -> tuple[OrthoBasis, bool]:
        bs = max(1, int(self.block_size) or 64)
        nf = 1.0 / math.sqrt(float(bs))
        if self.rad_sign_mask == 0:
            return OrthoBasis(OrthoKind.PLAIN_FWHT, axis, bs, 0, None, 0, nf), False
        m = self.effective_rad_sign_mask
        return OrthoBasis(OrthoKind.RADEMACHER_FWHT, axis, bs, 0, None, m, nf), bool(self.is_transposed) and (not self.is_self_adjoint)

    def pretty(self) -> str:
        tr = "^T" if self.is_transposed else ""
        bs_s = f",bs={self.block_size}" if self.block_size != 64 else ""
        if self.rad_sign_mask is not None and (self.walsh_row or self.rad_sign_mask != int(RAD_SIGN_MASK64)):
            return f"FWHT64(row={self.walsh_row},mask={self.rad_sign_mask:#x}{bs_s}){tr}"
        return f"FWHT64(row={self.walsh_row}{bs_s}){tr}" if (self.walsh_row or bs_s) else f"FWHT64{tr}"

@dataclass(frozen=True)
class RopeBasis:
    theta_id: str = "default"; sign: Literal[1, -1] = 1; block_size: int = 2; kind: FrameKind = FrameKind.ROPE
    def __post_init__(self) -> None:
        if self.sign not in (1, -1): raise ValueError(f"RopeBasis.sign must be +1 or -1, got {self.sign!r}")
    def adjoint(self) -> RopeBasis:
        inv: Literal[1, -1] = -1 if self.sign == 1 else 1
        return RopeBasis(self.theta_id, inv, block_size=self.block_size)
    def pretty(self) -> str:
        bs_s = f",bs={self.block_size}" if self.block_size != 2 else ""
        return f"RoPE({self.theta_id}, {'+' if self.sign == 1 else '-'}1{bs_s})"

@dataclass(frozen=True)
class GeneralOrthoBasis:
    """Lossless phantom basis node for general orthogonal transforms (``PERM``, ``ROTATION``, ``ROUTER_PROJ``)."""
    ortho_kind: OrthoKind
    block_size: int = 64
    axis: int = -1
    block_origin: int = 0
    perm_id: str | None = None
    rad_sign_mask: int = 0
    norm_factor: float = 1.0
    is_transposed: bool = False
    kind: FrameKind = FrameKind.GENERAL_ORTHO

    def adjoint(self) -> GeneralOrthoBasis:
        return GeneralOrthoBasis(
            self.ortho_kind, self.block_size, self.axis, self.block_origin,
            self.perm_id, self.rad_sign_mask, self.norm_factor, not self.is_transposed,
        )

    def to_ortho_basis(self, *, axis: int | None = None) -> tuple[OrthoBasis, bool]:
        eff_ax = self.axis if axis is None else int(axis)
        return OrthoBasis(self.ortho_kind, eff_ax, self.block_size, self.block_origin, self.perm_id, self.rad_sign_mask, self.norm_factor), bool(self.is_transposed)

    def pretty(self) -> str:
        tr = "^T" if self.is_transposed else ""
        pid = f",{self.perm_id}" if self.perm_id else ""
        return f"Ortho({self.ortho_kind.value},bs={self.block_size}{pid}){tr}"


BasisType = IdentityBasis | Fwht64Basis | RopeBasis | GeneralOrthoBasis
IDENTITY_BASIS_TYPE = IdentityBasis()
FWHT64_BASIS_TYPE = Fwht64Basis()


def basis_type_to_ortho_basis(basis: BasisType, *, axis: int = -1) -> tuple[OrthoBasis, bool]:
    """Lossless lift from ``BasisType`` back to ``(OrthoBasis, is_transposed)``."""
    if isinstance(basis, IdentityBasis):
        return IDENTITY_BASIS, False
    if isinstance(basis, Fwht64Basis):
        return basis.to_ortho_basis(axis=axis)
    if isinstance(basis, RopeBasis):
        return OrthoBasis(OrthoKind.ROPE, axis, int(basis.block_size), 0, basis.theta_id, 0, 1.0), (basis.sign == -1)
    if isinstance(basis, GeneralOrthoBasis):
        return basis.to_ortho_basis(axis=None)
    assert_never(basis)


@dataclass(frozen=True)
class UnitGauge:
    kind: FrameKind = FrameKind.UNIT
    def pretty(self) -> str: return "Unit"

@dataclass(frozen=True)
class DiagGauge:
    scale_id: str = "default"; positive: bool = True; alpha: float | None = None; kind: FrameKind = FrameKind.DIAG
    def invert(self) -> DiagInvGauge: return DiagInvGauge(self.scale_id, self.positive, self.alpha)
    def pretty(self) -> str: return f"Diag({self.scale_id},{'+' if self.positive else '±'})"

@dataclass(frozen=True)
class DiagInvGauge:
    scale_id: str = "default"; positive: bool = True; alpha: float | None = None; kind: FrameKind = FrameKind.DIAG_INV
    def invert(self) -> DiagGauge: return DiagGauge(self.scale_id, self.positive, self.alpha)
    def pretty(self) -> str: return f"DiagInv({self.scale_id},{'+' if self.positive else '±'})"

GaugeType = UnitGauge | DiagGauge | DiagInvGauge
UNIT_GAUGE_TYPE = UnitGauge()

def invert_gauge(gauge: GaugeType) -> GaugeType:
    if isinstance(gauge, UnitGauge): return UNIT_GAUGE_TYPE
    if isinstance(gauge, (DiagGauge, DiagInvGauge)): return gauge.invert()
    assert_never(gauge)

def adjoint_basis(basis: BasisType) -> BasisType:
    if isinstance(basis, IdentityBasis): return IDENTITY_BASIS_TYPE
    if isinstance(basis, Fwht64Basis):
        if basis.is_self_adjoint:
            return basis
        return Fwht64Basis(basis.walsh_row, basis.rad_sign_mask, basis.block_size, not basis.is_transposed)
    if isinstance(basis, RopeBasis): return basis.adjoint()
    if isinstance(basis, GeneralOrthoBasis): return basis.adjoint()
    assert_never(basis)

@dataclass(frozen=True)
class AlgebraicFrame:
    basis: BasisType = IDENTITY_BASIS_TYPE; gauge: GaugeType = UNIT_GAUGE_TYPE
    @property
    def is_identity_basis(self) -> bool: return isinstance(self.basis, IdentityBasis)
    @property
    def is_fwht64(self) -> bool: return isinstance(self.basis, Fwht64Basis)
    @property
    def is_rope(self) -> bool: return isinstance(self.basis, RopeBasis)
    @property
    def is_unit_gauge(self) -> bool: return isinstance(self.gauge, UnitGauge)
    @property
    def is_positive_gauge(self) -> bool: return True if isinstance(self.gauge, UnitGauge) else bool(self.gauge.positive)
    def invert_gauge(self) -> GaugeType: return invert_gauge(self.gauge)
    def adjoint(self) -> AlgebraicFrame: return AlgebraicFrame(adjoint_basis(self.basis), self.gauge)
    def to_ortho_basis(self, *, axis: int = -1) -> tuple[OrthoBasis, bool]: return basis_type_to_ortho_basis(self.basis, axis=axis)
    @classmethod
    def from_ortho_and_gauge(
        cls, ortho: OrthoBasis, *, is_transposed: bool = False,
        scale_id: str = "", positive: bool = True, inverted: bool = False, alpha: float | None = None,
    ) -> AlgebraicFrame:
        b = ortho.to_basis_type(is_transposed=is_transposed)
        if not scale_id:
            g: GaugeType = UNIT_GAUGE_TYPE
        elif inverted:
            g = DiagInvGauge(scale_id, positive=positive, alpha=alpha)
        else:
            g = DiagGauge(scale_id, positive=positive, alpha=alpha)
        return cls(b, g)
    def pretty(self) -> str: return f"({self.basis.pretty()}, {self.gauge.pretty()})"

IDENTITY_FRAME = AlgebraicFrame(IDENTITY_BASIS_TYPE, UNIT_GAUGE_TYPE)
FWHT64_FRAME = AlgebraicFrame(FWHT64_BASIS_TYPE, UNIT_GAUGE_TYPE)

def parse_frame(
    raw: str | AlgebraicFrame | None,
    *, scale_id: str = "default", positive: bool = True, theta_id: str = "default",
) -> AlgebraicFrame:
    if raw is None: return IDENTITY_FRAME
    if isinstance(raw, AlgebraicFrame): return raw
    key = str(raw).strip().lower()
    if key in ("", "identity", "std", "standard", "none"): return IDENTITY_FRAME
    if key in ("had64", "fwht64", "rademacher_fwht64", "hadamard"): return FWHT64_FRAME
    if key in ("diag_gauge", "diag", "smoothquant"): return AlgebraicFrame(IDENTITY_BASIS_TYPE, DiagGauge(scale_id, positive))
    if key in ("diag_gauge_inv", "diag_inv"): return AlgebraicFrame(IDENTITY_BASIS_TYPE, DiagInvGauge(scale_id, positive))
    if key in ("rope", "rope_fwd", "rope_pos"): return AlgebraicFrame(RopeBasis(theta_id, 1), UNIT_GAUGE_TYPE)
    if key in ("rope_inv", "rope_bwd", "rope_neg"): return AlgebraicFrame(RopeBasis(theta_id, -1), UNIT_GAUGE_TYPE)
    if key in ("had64_diag", "fwht64_diag"): return AlgebraicFrame(FWHT64_BASIS_TYPE, DiagGauge(scale_id, positive))
    raise BasisGaugeTypeError(
        f"Unrecognized Basis x Gauge frame {raw!r}", op="parse_frame",
        expected="identity | had64 | diag_gauge | diag_inv | rope | rope_inv", actual=repr(raw),
    )

@dataclass(frozen=True)
class TypedLinearWeight:
    name: str; in_frame: AlgebraicFrame = IDENTITY_FRAME; out_frame: AlgebraicFrame = IDENTITY_FRAME; shape: tuple[int, ...] = ()


# 3. Checked Algebraic Typing Judgments

def _fail(msg: str, op: str, expected: str, actual: str) -> BasisGaugeTypeError:
    return BasisGaugeTypeError(msg, op=op, expected=expected, actual=actual)

def check_add(x: AlgebraicFrame, y: AlgebraicFrame, *, op_name: str = "C0_ADD") -> AlgebraicFrame:
    if x != y: raise _fail(f"{op_name} frame mismatch: {x.pretty()} vs {y.pretty()}", op_name, x.pretty(), y.pretty())
    return x

def check_c1_monoid(x: AlgebraicFrame, monoid: MonoidAlgebraClass) -> AlgebraicFrame:
    if isinstance(x.basis, RopeBasis):
        raise _fail(f"{monoid.value} rejects {x.basis.pretty()}", monoid.value, "Identity|FWHT64", x.pretty())
    if monoid == MonoidAlgebraClass.C1_WELFORD and not x.is_unit_gauge:
        raise _fail(f"C1_WELFORD requires Unit gauge, got {x.pretty()}", monoid.value, "(Identity|FWHT64, Unit)", x.pretty())
    return x

def check_c2_matrix_scan(b: AlgebraicFrame) -> AlgebraicFrame:
    if not b.is_identity_basis or not b.is_unit_gauge:
        raise _fail(f"C2_MATRIX_SCAN requires (Identity, Unit), got {b.pretty()}", MonoidAlgebraClass.C2_MATRIX_SCAN.value, "(Identity, Unit)", b.pretty())
    return IDENTITY_FRAME

def check_c2_affine_scan(b: AlgebraicFrame, *, gain_mode: ScanGainMode = ScanGainMode.SCALAR) -> AlgebraicFrame:
    if gain_mode == ScanGainMode.MATRIX_WY: return check_c2_matrix_scan(b)
    if gain_mode == ScanGainMode.SCALAR:
        if isinstance(b.basis, RopeBasis):
            raise _fail(f"C2_AFFINE_SCAN(scalar) rejects {b.basis.pretty()}", "c2_affine_scan[scalar]", "Identity|FWHT64", b.pretty())
        return b
    if gain_mode == ScanGainMode.DIAG:
        if not b.is_identity_basis:
            raise _fail(f"C2_AFFINE_SCAN(diag) requires Identity basis, got {b.pretty()}", "c2_affine_scan[diag]", "(Identity, AnyGauge)", b.pretty())
        return b
    assert_never(gain_mode)

def check_c0_order_monoid(x: AlgebraicFrame, monoid: MonoidAlgebraClass) -> AlgebraicFrame:
    if not x.is_identity_basis or not x.is_positive_gauge:
        raise _fail(f"{monoid.value} requires (Identity, Unit | PositiveDiag), got {x.pretty()}", monoid.value, "(Identity, Unit | PositiveDiag)", x.pretty())
    return x

def check_rms_norm(x: AlgebraicFrame) -> AlgebraicFrame:
    if not x.is_unit_gauge:
        raise _fail(f"RMSNorm requires Unit gauge, got {x.pretty()}", "rms_norm", "(Identity|FWHT64|RoPE, Unit)", x.pretty())
    return x

def check_dot(q: AlgebraicFrame, k: AlgebraicFrame) -> AlgebraicFrame:
    if q.basis != k.basis:
        raise _fail(f"Dot(q, k) basis mismatch: {q.pretty()} vs {k.pretty()}", "dot", q.basis.pretty(), k.basis.pretty())
    expected_g = q.invert_gauge()
    if k.gauge != expected_g:
        raise _fail(f"Dot(q, k) gauge mismatch: {q.pretty()} vs {k.pretty()}", "dot", expected_g.pretty(), k.gauge.pretty())
    return IDENTITY_FRAME

def check_linear(w: TypedLinearWeight, x: AlgebraicFrame) -> AlgebraicFrame:
    if w.in_frame.basis != x.basis:
        raise _fail(f"Linear({w.name}) basis mismatch", f"linear:{w.name}", w.in_frame.basis.pretty(), x.basis.pretty())
    expected_g = x.invert_gauge()
    if w.in_frame.gauge != expected_g:
        raise _fail(f"Linear({w.name}) gauge mismatch", f"linear:{w.name}", expected_g.pretty(), w.in_frame.gauge.pretty())
    return w.out_frame

def check_monoid_fold(
    x: AlgebraicFrame, monoid: MonoidAlgebraClass, *, gain_mode: ScanGainMode = ScanGainMode.SCALAR
) -> AlgebraicFrame:
    if monoid in (MonoidKind.OVERWRITE, MonoidKind.NONE): return x
    if monoid in (MonoidKind.PROD, MonoidKind.CUSTOM, MonoidKind.RMS_SQ_SUM):
        if not x.is_identity_basis or not x.is_unit_gauge:
            raise _fail(f"{monoid} requires a canonical frame", monoid.value, "(Identity, Unit)", x.pretty())
        return x
    if monoid is MonoidAlgebraClass.C0_ADD: return check_add(x, x, op_name=monoid.value)
    if monoid is MonoidAlgebraClass.C0_MAX or monoid is MonoidAlgebraClass.C0_MIN: return check_c0_order_monoid(x, monoid)
    if (
        monoid is MonoidAlgebraClass.C1_ONLINE_SOFTMAX or monoid is MonoidAlgebraClass.C1_WELFORD
        or monoid is MonoidAlgebraClass.C1_ONLINE_LSE or monoid is MonoidAlgebraClass.C1_GUMBEL_MAX
        or monoid is MonoidAlgebraClass.GUMBEL_MAX
    ):
        return check_c1_monoid(x, monoid)
    if monoid is MonoidAlgebraClass.C2_AFFINE_SCAN: return check_c2_affine_scan(x, gain_mode=gain_mode)
    if monoid is MonoidAlgebraClass.C2_MATRIX_SCAN: return check_c2_matrix_scan(x)
    assert_never(monoid)


# 4. Typed Metadata, ENodePayload ADT, and Program Verifiers

class TileMonoidMetadataDict(TypedDict, total=False):
    scan_direction: str; direction: str; scan_gain_mode: str; gain_mode: str
    is_block_scalar_gain: bool; basis: str; gauge: str; gauge_positive: bool
    input_frame: AlgebraicFrame; weight_frame: TypedLinearWeight
    q_frame: AlgebraicFrame; k_frame: AlgebraicFrame; norm_frame: AlgebraicFrame
    split_axis: str; split_parts: int; wy_rank: int

def parse_tile_monoid_metadata(raw: Sequence[tuple[str, Any]] | Mapping[str, Any] | None) -> TileMonoidMetadataDict:
    if raw is None: return {}
    d: dict[str, Any] = dict(raw) if isinstance(raw, Mapping) else {str(k): v for k, v in raw}
    out: TileMonoidMetadataDict = {}
    for ks in ("scan_direction", "direction", "scan_gain_mode", "gain_mode", "basis", "gauge", "split_axis"):
        if ks in d: out[ks] = str(d[ks])
    for kb in ("is_block_scalar_gain", "gauge_positive"):
        if kb in d: out[kb] = bool(d[kb])
    for ki in ("split_parts", "wy_rank"):
        if ki in d: out[ki] = int(d[ki])
    for kf in ("input_frame", "q_frame", "k_frame", "norm_frame"):
        if isinstance(d.get(kf), AlgebraicFrame): out[kf] = d[kf]
    if isinstance(d.get("weight_frame"), TypedLinearWeight): out["weight_frame"] = d["weight_frame"]
    return out

@dataclass(frozen=True)
class FoldMonoidPayload:
    monoid_kind: MonoidAlgebraClass = MonoidAlgebraClass.C0_ADD; scan_gain_mode: ScanGainMode = ScanGainMode.SCALAR
    block_scalar_gain: bool = True; codec_expr: Any = None; positive: bool = True

@dataclass(frozen=True)
class OrthoBasisPayload:
    basis: BasisType = FWHT64_BASIS_TYPE; group_size: int = 64

@dataclass(frozen=True)
class DiagonalGaugePayload:
    scale_id: str = "default"; positive: bool = True; folded_into_norm: bool = False

@dataclass(frozen=True)
class CollectiveAxisPayload:
    axis: str = ""; group_name: str = ""; wire_codec: CodecExpr | None = None

@dataclass(frozen=True)
class GenericENodePayload:
    items: tuple[tuple[str, object], ...] = ()

ENodePayload = FoldMonoidPayload | OrthoBasisPayload | DiagonalGaugePayload | CollectiveAxisPayload | GenericENodePayload

def _raw_payload_to_dict(raw: Any) -> dict[str, Any]:
    if raw is None: return {}
    if isinstance(raw, Mapping): return {str(k): v for k, v in raw.items()}
    if isinstance(raw, str): return {"value": raw}
    if isinstance(raw, (tuple, list)): return {str(it[0]): it[1] for it in raw if isinstance(it, (tuple, list)) and len(it) == 2}
    return {}

def parse_enode_payload(op: str, raw: Any) -> ENodePayload:
    if isinstance(raw, (FoldMonoidPayload, OrthoBasisPayload, DiagonalGaugePayload, CollectiveAxisPayload, GenericENodePayload)):
        return raw
    d, op_l = _raw_payload_to_dict(raw), RewriteOp(op) if op in RewriteOp else RewriteOp.OPAQUE
    if op_l in (RewriteOp.FOLD_MONOID, RewriteOp.TILE_FOLD, RewriteOp.MONOID_FOLD):
        mk = _MONOID_ALIASES.get(str(d.get("monoid_kind", d.get("monoid", d.get("kind", "c0_add")))).strip().lower(), MonoidAlgebraClass.C0_ADD)
        gm = _GAIN_MODE_ALIASES.get(str(d.get("gain_kind", d.get("scan_gain_mode", ""))).strip().lower(), ScanGainMode.SCALAR)
        bsg = bool(d["block_scalar_gain"]) if "block_scalar_gain" in d else (bool(d["scalar_gain"]) if "scalar_gain" in d else gm == ScanGainMode.SCALAR)
        if not bsg and gm == ScanGainMode.SCALAR and mk == MonoidAlgebraClass.C2_AFFINE_SCAN: gm = ScanGainMode.DIAG
        return FoldMonoidPayload(mk, gm, bsg, d.get("codec_expr"), bool(d.get("positive", True)))
    if op_l in (RewriteOp.DIAG_GAUGE, RewriteOp.DIAG_GAUGE_INV, RewriteOp.DIAGONAL_GAUGE):
        return DiagonalGaugePayload(str(d.get("scale_id", d.get("gauge_id", "default"))), bool(d.get("positive", True)), bool(d.get("folded_into_norm", False)))
    if op_l in (RewriteOp.FWHT64, RewriteOp.ORTHO_FWHT64, RewriteOp.ROPE, RewriteOp.ROPE_INV):
        if op_l in (RewriteOp.ROPE, RewriteOp.ROPE_INV):
            sgn: Literal[1, -1] = -1 if op_l is RewriteOp.ROPE_INV else 1
            return OrthoBasisPayload(RopeBasis(str(d.get("theta_id", "default")), sgn), int(d.get("group_size", 2)))
        return OrthoBasisPayload(Fwht64Basis(int(d.get("walsh_row", 0))), int(d.get("group_size", 64)))
    if op_l in (RewriteOp.ALLREDUCE, RewriteOp.REDUCE_SCATTER, RewriteOp.ALLGATHER, RewriteOp.ALLTOALL, RewriteOp.P2P_SEND, RewriteOp.P2P_RECV):
        return CollectiveAxisPayload(str(d.get("axis", "")), str(d.get("group", d.get("group_name", ""))), d.get("wire_codec_expr") or d.get("wire_codec"))
    return GenericENodePayload(tuple((str(k), v) for k, v in d.items()))

@dataclass(frozen=True)
class BasisGaugeCheckReport:
    program_name: str; fold_monoid: MonoidAlgebraClass; gain_mode: ScanGainMode
    checked_frame: AlgebraicFrame; checked_edges: int = 0; checked_contracts: int = 0

def check_tile_transfer_edge(edge: Any, *, gauge_positive: bool = True) -> AlgebraicFrame:
    raw_mk = getattr(edge, "monoid_kind", MonoidKind.OVERWRITE)
    if raw_mk not in _MONOID_ALIASES:
        dst_b = str(getattr(edge, "dst_basis", "identity")).strip().lower()
        if bool(getattr(edge, "skip_decode_fwht", False)) or dst_b not in ("", "identity"):
            raise _fail(f"Unknown monoid {raw_mk!r} with non-identity frame", "check_tile_transfer_edge", "identity", dst_b)
        return IDENTITY_FRAME
    monoid, gm = parse_monoid_kind(raw_mk), parse_scan_gain_mode(getattr(edge, "scan_gain_mode", ScanGainMode.SCALAR))
    if monoid == MonoidAlgebraClass.C2_AFFINE_SCAN and gm == ScanGainMode.SCALAR and not bool(getattr(edge, "is_block_scalar_gain", True)):
        gm = ScanGainMode.DIAG
    frame = parse_frame(str(getattr(edge, "dst_basis", "identity")), positive=gauge_positive)
    if bool(getattr(edge, "skip_decode_fwht", False)) and not frame.is_fwht64:
        frame = AlgebraicFrame(FWHT64_BASIS_TYPE, frame.gauge)
    return check_monoid_fold(frame, monoid, gain_mode=gm)

def type_check_program(
    prog: Any, *, skip_fwht: bool = False, weight_codec: Any = None, kv_codec: Any = None
) -> BasisGaugeCheckReport:
    meta, fold = parse_tile_monoid_metadata(getattr(prog, "metadata", ())), getattr(prog, "fold", None)
    fold_mon = getattr(fold, "monoid", None)
    raw_mk = getattr(fold_mon, "combine_kind", MonoidKind.SUM)
    is_custom_prod = False
    cir = getattr(fold_mon, "combine_ir", None)
    if cir is not None:
        from .algebra import classify_monoid_algebra
        mp = classify_monoid_algebra(cir)
        if mp.is_product:
            is_custom_prod = True
            monoid = MonoidAlgebraClass.C0_MAX
        elif mp.is_overwrite:
            monoid = MonoidAlgebraClass.OVERWRITE
        elif mp.is_nonlinear_coord:
            monoid = MonoidAlgebraClass.C0_MAX
        elif mp.is_matrix_scan:
            monoid = MonoidAlgebraClass.C2_MATRIX_SCAN
        elif mp.is_affine_scan:
            monoid = MonoidAlgebraClass.C2_AFFINE_SCAN
        elif mp.is_online_softmax:
            monoid = MonoidAlgebraClass.C1_ONLINE_SOFTMAX
        elif mp.is_welford:
            monoid = MonoidAlgebraClass.C1_WELFORD
        elif int(getattr(cir, "alg_class", 1)) == 2:
            monoid = MonoidAlgebraClass.C1_ONLINE_SOFTMAX if bool(getattr(cir, "has_vector_carrier", False)) else MonoidAlgebraClass.C1_ONLINE_LSE
        elif mp.is_sum_like:
            monoid = MonoidAlgebraClass.C0_ADD
        else:
            monoid = parse_monoid_kind(raw_mk)
    else:
        try:
            monoid = parse_monoid_kind(raw_mk)
        except BasisGaugeTypeError:
            from .algebra import classify_monoid_algebra
            ac = int(getattr(fold_mon, "alg_class", 1))
            mp = classify_monoid_algebra(raw_mk)
            if mp.is_product:
                is_custom_prod = True
                monoid = MonoidAlgebraClass.C0_MAX
            elif mp.is_overwrite:
                monoid = MonoidAlgebraClass.OVERWRITE
            elif mp.is_nonlinear_coord:
                monoid = MonoidAlgebraClass.C0_MAX
            elif ac == 3 or mp.is_affine_scan or mp.is_matrix_scan:
                monoid = MonoidAlgebraClass.C2_MATRIX_SCAN if mp.is_matrix_scan else MonoidAlgebraClass.C2_AFFINE_SCAN
            elif ac == 2:
                monoid = MonoidAlgebraClass.C1_ONLINE_LSE
            elif mp.is_sum_like:
                monoid = MonoidAlgebraClass.C0_ADD
            else:
                raise _fail(f"Unrecognized non-sum monoid {raw_mk!r}", "type_check_program", "known or structurally classified MonoidCombineIR", raw_mk)
    raw_gm, is_block_scalar = meta.get("scan_gain_mode", meta.get("gain_mode", "")), meta.get("is_block_scalar_gain", True)
    for node in (getattr(fold, "body", ()) if fold is not None else ()):
        pdict = _raw_payload_to_dict(getattr(node, "params", None))
        if not raw_gm:
            raw_gm = pdict.get("scan_gain_mode", pdict.get("gain_mode", ""))
        if "is_block_scalar_gain" in pdict: is_block_scalar = bool(pdict["is_block_scalar_gain"])
    gm = parse_scan_gain_mode(raw_gm)
    if monoid == MonoidAlgebraClass.C2_AFFINE_SCAN and gm == ScanGainMode.SCALAR and not is_block_scalar: gm = ScanGainMode.DIAG
    if "input_frame" in meta:
        active = meta["input_frame"]
    else:
        b_s, g_s, g_pos = meta.get("basis", "identity"), meta.get("gauge", ""), bool(meta.get("gauge_positive", True))
        active = parse_frame(b_s, positive=g_pos) if (b_s and b_s.lower() != "identity") else IDENTITY_FRAME
        if g_s and g_s.lower() not in ("", "unit"): active = AlgebraicFrame(active.basis, parse_frame(g_s, positive=g_pos).gauge)
    if skip_fwht and not active.is_fwht64: active = AlgebraicFrame(FWHT64_BASIS_TYPE, active.gauge)
    if is_custom_prod and (not active.is_identity_basis or not active.is_unit_gauge):
        raise _fail(
            f"Product monoid {raw_mk!r} requires (Identity, Unit), got {active.pretty()}",
            "c0_prod", "(Identity, Unit)", active.pretty(),
        )
    checked_frame, checked_contracts = check_monoid_fold(active, monoid, gain_mode=gm), 1
    if "weight_frame" in meta: check_linear(meta["weight_frame"], active); checked_contracts += 1
    if "q_frame" in meta and "k_frame" in meta: check_dot(meta["q_frame"], meta["k_frame"]); checked_contracts += 1
    if "norm_frame" in meta: check_rms_norm(meta["norm_frame"]); checked_contracts += 1
    eff_weight_codec = weight_codec if weight_codec is not None else getattr(prog, "weight_codec", None)
    eff_kv_codec = kv_codec if kv_codec is not None else getattr(prog, "kv_codec", None)
    for codec_label, c_obj, operand_frame, explicit_k in (
        ("weight_codec", eff_weight_codec, active, False),
        ("kv_codec", eff_kv_codec, meta.get("k_frame", active), "k_frame" in meta),
    ):
        if c_obj is None or not hasattr(c_obj, "unwrap_transforms"):
            continue
        unw = c_obj.unwrap_transforms()
        c_has_had = any(getattr(b, "is_hadamard", False) for b in getattr(unw, "ortho_bases", ()))
        if skip_fwht and not c_has_had:
            raise _fail(
                f"{codec_label} missing Hadamard OrthoWrap when skip_fwht=True",
                f"type_check_program:{codec_label}",
                "OrthoWrap(FWHT64, ...)",
                getattr(c_obj, "label", lambda: repr(c_obj))(),
            )
        gauges = tuple(getattr(unw, "gauges", ()))
        if gauges:
            # Verify codec DiagonalGauge polarity against active/operand frame:
            # weight/KV codec scales parameter by D; compensating activation/Q must carry D^{-1}
            # (unless folded_into_norm=False with fused_inline=True handles both inline).
            has_explicit_frame = (
                explicit_k
                or ("input_frame" in meta)
                or bool(meta.get("gauge"))
                or (not operand_frame.is_unit_gauge)
            )
            for dg in gauges:
                folded = bool(getattr(dg, "folded_into_norm", True))
                fused = bool(getattr(dg, "fused_inline", True))
                if (not folded) and (not fused):
                    if not isinstance(operand_frame.gauge, DiagInvGauge):
                        raise _fail(
                            f"{codec_label} carries unfolded non-inline DiagonalGauge requiring DiagInvGauge on operand, got {operand_frame.gauge.pretty()}",
                            f"type_check_program:{codec_label}",
                            "DiagInvGauge",
                            operand_frame.gauge.pretty(),
                        )
                elif has_explicit_frame and isinstance(operand_frame.gauge, DiagGauge):
                    raise _fail(
                        f"{codec_label} DiagonalGauge polarity conflict: both codec and operand carry DiagGauge ({operand_frame.gauge.pretty()}) instead of compensating DiagInvGauge",
                        f"type_check_program:{codec_label}",
                        "DiagInvGauge or UnitGauge",
                        operand_frame.gauge.pretty(),
                    )
        checked_contracts += 1
    checked_edges, fsched = 0, getattr(prog, "fabric_schedule", None)
    if fsched is not None:
        seen_eids: set[str] = set()
        for fop in getattr(fsched, "ops", ()):
            edge = getattr(fop, "edge", None)
            if edge is None: continue
            eid = str(getattr(edge, "edge_id", ""))
            if eid and eid in seen_eids: continue
            seen_eids.add(eid); check_tile_transfer_edge(edge); checked_edges += 1
    dual_kv = getattr(prog, "dual_view_kv", None)
    if dual_kv is not None and bool(getattr(dual_kv, "apply_k_rope", False)):
        k_rope = RopeBasis("dual_view_kv", -1 if bool(getattr(dual_kv, "rope_inverse", False)) else 1)
        if "k_frame" in meta and meta["k_frame"].basis != k_rope:
            raise _fail(
                f"dual_view_kv apply_k_rope=True basis mismatch: k_frame has {meta['k_frame'].basis.pretty()}, expected {k_rope.pretty()}",
                "dual_view_kv", k_rope.pretty(), meta["k_frame"].basis.pretty(),
            )
        if "q_frame" in meta:
            k_gauge = meta["k_frame"].gauge if "k_frame" in meta else UNIT_GAUGE_TYPE
            check_dot(meta["q_frame"], AlgebraicFrame(k_rope, k_gauge))
        checked_contracts += 1
    return BasisGaugeCheckReport(str(getattr(prog, "name", "<anon>")), monoid, gm, checked_frame, checked_edges, checked_contracts)


# 5. Composable Numeric-Soundness ErrorBudget & ErrorCertificate Monoid

class WitnessTier(str, Enum):
    EXACT = "exact"; WEAK_BISIM = "weak_bisim"; RATE_DISTORTION = "rate_distortion"; EMPIRICAL = "empirical"

_TIER_RANK: dict[WitnessTier, int] = {
    WitnessTier.EMPIRICAL: 0, WitnessTier.RATE_DISTORTION: 1, WitnessTier.WEAK_BISIM: 2, WitnessTier.EXACT: 3,
}

def worst_tier(a: WitnessTier, b: WitnessTier) -> WitnessTier: return a if _TIER_RANK[a] <= _TIER_RANK[b] else b

def _validate_err_fields(kl: float, rmse: float, tier: WitnessTier, bits: int, names: tuple[str, str, str]) -> None:
    if not math.isfinite(kl) or kl < 0.0: raise ValueError(f"Invalid {names[0]}={kl!r}")
    if not math.isfinite(rmse) or rmse < 0.0: raise ValueError(f"Invalid {names[1]}={rmse!r}")
    if type(tier) is not WitnessTier: raise ValueError(f"Invalid {names[2]}={tier!r}")
    if type(bits) is bool or bits < 1: raise ValueError(f"Invalid min_acc_bits={bits!r}")

@dataclass(frozen=True)
class ErrorBudget:
    max_total_kl: float = 0.05; max_rel_rmse: float = 0.02
    min_witness_tier: WitnessTier = WitnessTier.RATE_DISTORTION; min_acc_bits: int = 32
    temperature: float = 0.7
    def __post_init__(self) -> None:
        _validate_err_fields(self.max_total_kl, self.max_rel_rmse, self.min_witness_tier, self.min_acc_bits, ("max_total_kl", "max_rel_rmse", "min_witness_tier"))
        if not math.isfinite(self.temperature) or self.temperature <= 0.0:
            raise ValueError(f"Invalid temperature={self.temperature!r}")

@dataclass(frozen=True)
class ErrorCertificate:
    kl_divergence: float = 0.0; rel_rmse_bound: float = 0.0
    witness_tier: WitnessTier = WitnessTier.EXACT; min_acc_bits: int = 32; sources: tuple[str | tuple[str, CodecExpr], ...] = ()
    walsh_rows: tuple[int, ...] = ()
    correlated_rmse: float | None = None
    row_rmse_buckets: tuple[tuple[int, float], ...] = ()
    _kl_terms: tuple[float, ...] = ()
    _corr_terms: tuple[float, ...] = ()
    _row_terms: tuple[tuple[int, tuple[float, ...]], ...] = ()
    _indep_sq_terms: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        _validate_err_fields(self.kl_divergence, self.rel_rmse_bound, self.witness_tier, self.min_acc_bits, ("kl_divergence", "rel_rmse_bound", "witness_tier"))
        if self.correlated_rmse is None:
            if len(self.walsh_rows) == 1 and not self.row_rmse_buckets:
                object.__setattr__(self, "correlated_rmse", 0.0)
                object.__setattr__(self, "row_rmse_buckets", ((int(self.walsh_rows[0]), float(self.rel_rmse_bound)),))
            elif self.row_rmse_buckets:
                l2 = math.sqrt(math.fsum(float(v) * float(v) for _, v in self.row_rmse_buckets))
                object.__setattr__(self, "correlated_rmse", max(0.0, float(self.rel_rmse_bound) - l2))
            else:
                object.__setattr__(self, "correlated_rmse", float(self.rel_rmse_bound))
        elif float(self.correlated_rmse) < 0.0 or not math.isfinite(float(self.correlated_rmse)):
            raise ValueError(f"Invalid correlated_rmse={self.correlated_rmse!r}")
        if not self._kl_terms and float(self.kl_divergence) > 0.0:
            object.__setattr__(self, "_kl_terms", (float(self.kl_divergence),))
        if not self._corr_terms and float(self.correlated_rmse or 0.0) > 0.0:
            object.__setattr__(self, "_corr_terms", (float(self.correlated_rmse or 0.0),))
        if not self._row_terms and self.row_rmse_buckets:
            object.__setattr__(
                self,
                "_row_terms",
                tuple((int(r), (float(v),)) for r, v in sorted(self.row_rmse_buckets) if float(v) > 0.0),
            )

    @classmethod
    def identity(cls) -> ErrorCertificate: return cls(0.0, 0.0, WitnessTier.EXACT, sys.maxsize, (), (), 0.0, (), (), (), (), ())

    def compose(self, other: ErrorCertificate, *, independent: bool | None = None) -> ErrorCertificate:
        """Bit-exact associative, commutative monoid composition of error bounds.

        Maintains exact decomposition ``rel_rmse_bound = correlated_rmse + sqrt(sum_r bucket[r]^2)``
        using canonical sorted ``math.fsum`` term bags so both IEEE-754 summation and Walsh/Rademacher
        quadrature are strictly invariant under parenthesization and operand order.
        """
        kl_t = tuple(sorted((*self._kl_terms, *other._kl_terms)))
        kl = math.fsum(kl_t) if kl_t else 0.0
        tier = worst_tier(self.witness_tier, other.witness_tier)
        bits = min(self.min_acc_bits, other.min_acc_bits)
        srcs = tuple(sorted((*self.sources, *other.sources), key=repr))
        if independent is False:
            def _flat_l1(c: ErrorCertificate) -> tuple[float, ...]:
                if c._corr_terms or c._row_terms:
                    return (*c._corr_terms, *(v for _, vs in c._row_terms for v in vs))
                return (float(c.rel_rmse_bound),) if float(c.rel_rmse_bound) > 0.0 else ()
            corr_f = tuple(sorted((*_flat_l1(self), *_flat_l1(other))))
            tot = math.fsum(corr_f) if corr_f else 0.0
            return ErrorCertificate(kl, tot, tier, bits, srcs, (), tot, (), kl_t, corr_f, (), ())
        if independent is True:
            # Explicit independent override: combine bounds in exact canonical sorted-square quadrature.
            def _sq_terms(c: ErrorCertificate) -> tuple[float, ...]:
                if c._indep_sq_terms:
                    return c._indep_sq_terms
                return (float(c.rel_rmse_bound) * float(c.rel_rmse_bound),) if float(c.rel_rmse_bound) > 0.0 else ()
            sq_t = tuple(sorted((*_sq_terms(self), *_sq_terms(other))))
            tot = math.sqrt(math.fsum(sq_t)) if sq_t else 0.0
            return ErrorCertificate(kl, tot, tier, bits, srcs, (), tot, (), kl_t, (tot,) if tot > 0.0 else (), (), sq_t)
        # Canonical associative/commutative monoid composition:
        # correlated_rmse sums in l1; same Walsh-row buckets sum in l1; distinct Walsh-row buckets combine in l2.
        corr_t = tuple(sorted((*self._corr_terms, *other._corr_terms)))
        corr = math.fsum(corr_t) if corr_t else 0.0
        rt_map: dict[int, list[float]] = {}
        for r, terms in (*self._row_terms, *other._row_terms):
            rt_map.setdefault(int(r), []).extend(float(x) for x in terms if float(x) > 0.0)
        r_terms_sorted = tuple((r, tuple(sorted(vs))) for r, vs in sorted(rt_map.items()) if vs)
        b_sorted = tuple((r, math.fsum(vs)) for r, vs in r_terms_sorted)
        indep_l2 = math.sqrt(math.fsum(v * v for _, v in b_sorted)) if b_sorted else 0.0
        tot = corr + indep_l2
        w_rows = tuple(sorted(set(self.walsh_rows) | set(other.walsh_rows)))
        return ErrorCertificate(kl, tot, tier, bits, srcs, w_rows, corr, b_sorted, kl_t, corr_t, r_terms_sorted, ())

    def _budget_breaches(self, b: ErrorBudget) -> list[str]:
        out: list[str] = []
        if self.kl_divergence > b.max_total_kl: out.append(f"kl={self.kl_divergence:.6g} > {b.max_total_kl:.6g}")
        if self.rel_rmse_bound > b.max_rel_rmse: out.append(f"rel_rmse={self.rel_rmse_bound:.6g} > {b.max_rel_rmse:.6g}")
        if _TIER_RANK[self.witness_tier] < _TIER_RANK[b.min_witness_tier]: out.append(f"tier={self.witness_tier.value!r} < {b.min_witness_tier.value!r}")
        if self.min_acc_bits < b.min_acc_bits: out.append(f"acc_bits={self.min_acc_bits} < {b.min_acc_bits}")
        return out

    def is_within_budget(self, budget: ErrorBudget) -> bool: return not self._budget_breaches(budget)

    def verify_within_budget(self, budget: ErrorBudget, *, context: str = "") -> None:
        if breaches := self._budget_breaches(budget):
            raise ValueError(f"{f'{context}: ' if context else ''}ErrorCertificate breached ErrorBudget: {'; '.join(breaches)}")


# 6. Typed Inter-Op Synchronization Edges (SolvedTileGraph Sync Topology)

class SyncDomainKind(str, Enum):
    COMPUTE_BARRIER = "compute_barrier"; CUDA_IPC_EVENT = "cuda_ipc_event"; METAL_SHARED_EVENT = "metal_shared_event"
    RDMA_DMA_COMPLETION = "rdma_dma_completion"; HOST_ENGINE_FENCE = "host_engine_fence"

@dataclass(frozen=True)
class SyncEdge:
    src_op_id: str; dst_op_id: str; sync_domain: SyncDomainKind; edge_name: str
    is_cross_engine: bool = False; is_cross_rank: bool = False

class SyncTypestateError(ValueError):
    """Raised when ``SolvedTileGraph.sync_edges`` violates causal or linear typestate."""


def _sync_engine(isa):
    from .hardware_model import isa_engine_id
    from .tile_monoid_ir import LoweringISA
    if isa in (None, LoweringISA.PYTHON_REF):
        return None
    return isa_engine_id(isa), isa in (LoweringISA.SM120_TC, LoweringISA.SM120_SIMT)


def _is_cross_rank_op(op: Any) -> bool:
    from .algebra import ContractOp, TransferOp
    tp = getattr(op, "tile_program", None)
    if tp is None:
        raise TypeError(f"SolvedTileOp {getattr(op, 'op_id', '?')!r} missing required tile_program")
    top = tp.op
    if isinstance(top, TransferOp) or (isinstance(top, ContractOp) and top.is_publish): return True
    for source in (op, getattr(op, "orig_ir_node", None)):
        if source is not None and (source.attrs.collective or source.attrs.transfer_edge):
            return True
    return False


def _is_multi_stage_op(op: Any) -> bool:
    from .algebra import ScanOp
    tp = getattr(op, "tile_program", None)
    if tp is None:
        raise TypeError(f"SolvedTileOp {getattr(op, 'op_id', '?')!r} missing required tile_program")
    if int(getattr(getattr(op, "plan", None), "split_factor", 1) or 1) > 1: return True
    return isinstance(tp.op, ScanOp) and not tp.op.is_single_step

def derive_sync_edges_from_ops(ops: Sequence[Any], *, unified_memory_fabric: bool = False) -> tuple[SyncEdge, ...]:
    producer_by_edge: dict[str, tuple[int, Any]] = {}
    for idx, op in enumerate(ops):
        for e in (getattr(op, "out_edges", ()) or ()):
            if str(e) and str(e) not in producer_by_edge: producer_by_edge[str(e)] = (idx, op)
    sync_edges: list[SyncEdge] = []
    seen: set[tuple[str, str, str, SyncDomainKind]] = set()
    for dst_idx, dst_op in enumerate(ops):
        dst_id, dst_isa = str(getattr(dst_op, "op_id", "")), dst_op.lowering_isa
        dst_eng, dst_xr, dst_ms = _sync_engine(dst_isa), _is_cross_rank_op(dst_op), _is_multi_stage_op(dst_op)
        for raw_e in (getattr(dst_op, "in_edges", ()) or ()):
            prod = producer_by_edge.get(str(raw_e))
            if prod is None: continue
            src_idx, src_op = prod
            src_id = str(getattr(src_op, "op_id", ""))
            if src_idx >= dst_idx or not src_id or not dst_id or src_id == dst_id: continue
            src_isa = src_op.lowering_isa
            src_eng, src_xr, src_ms = _sync_engine(src_isa), _is_cross_rank_op(src_op), _is_multi_stage_op(src_op)
            use_unified_sync = bool(unified_memory_fabric) or any(e is not None and not e[1] for e in (src_eng, dst_eng))
            xeng, xrank = bool(src_eng and dst_eng and src_eng != dst_eng), src_xr or dst_xr
            dom: SyncDomainKind | None = (
                SyncDomainKind.HOST_ENGINE_FENCE if xeng
                else (SyncDomainKind.RDMA_DMA_COMPLETION if use_unified_sync else SyncDomainKind.CUDA_IPC_EVENT) if src_xr
                else (SyncDomainKind.METAL_SHARED_EVENT if use_unified_sync else SyncDomainKind.COMPUTE_BARRIER) if (dst_xr or src_ms or dst_ms)
                else None
            )
            if dom is None: continue
            key = (src_id, dst_id, str(raw_e), dom)
            if key not in seen: seen.add(key); sync_edges.append(SyncEdge(src_id, dst_id, dom, str(raw_e), xeng, xrank))
    return tuple(sync_edges)

def verify_solved_sync_edges(sync_edges: Sequence[SyncEdge], op_ids: Sequence[str]) -> None:
    op_index: dict[str, int] = {}
    for idx, oid in enumerate(op_ids):
        if oid in op_index: raise SyncTypestateError(f"Duplicate op_id in solved op sequence: {oid!r}")
        op_index[oid] = idx
    seen: set[tuple[str, str, str, str]] = set()
    for e in sync_edges:
        if e.src_op_id not in op_index or e.dst_op_id not in op_index:
            raise SyncTypestateError(f"SyncEdge references unknown op ({e.src_op_id!r} -> {e.dst_op_id!r})")
        if op_index[e.src_op_id] >= op_index[e.dst_op_id]:
            raise SyncTypestateError(f"SyncEdge violates causal order: {e.src_op_id!r} -> {e.dst_op_id!r}")
        key = (e.src_op_id, e.dst_op_id, e.edge_name, e.sync_domain.value)
        if key in seen: raise SyncTypestateError(f"Duplicate SyncEdge double-consume hazard: {key!r}")
        seen.add(key)

__all__ = [
    "AlgebraicFrame", "BENT_FWHT64_BASIS", "BENT_SIGN_MASK64", "BasisGaugeCheckReport", "BasisGaugeTypeError", "BasisType",
    "CollectiveAxisPayload", "DiagGauge", "DiagInvGauge", "DiagonalGaugePayload",
    "ENodePayload", "ErrorBudget", "ErrorCertificate", "FWHT64_BASIS_TYPE", "FWHT64_FRAME",
    "FoldMonoidPayload", "Fwht64Basis", "GaugeType", "GenericENodePayload",
    "IDENTITY_BASIS", "IDENTITY_BASIS_TYPE", "IDENTITY_FRAME", "IdentityBasis", "IndirectMode",
    "MonoidAlgebraClass", "MonoidKind", "OrthoBasis", "OrthoBasisPayload", "OrthoKind",
    "RAD_FWHT64_BASIS", "RopeBasis", "ScanDirection", "ScanGainMode", "SyncDomainKind",
    "SyncEdge", "SyncTypestateError", "TileMonoidMetadataDict", "TypedLinearWeight",
    "UNIT_GAUGE_TYPE", "UnitGauge", "WitnessTier", "adjoint_basis",
    "check_add", "check_c0_order_monoid", "check_c1_monoid", "check_c2_affine_scan",
    "check_c2_matrix_scan", "check_dot", "check_linear", "check_monoid_fold",
    "check_rms_norm", "check_tile_transfer_edge", "derive_sync_edges_from_ops",
    "invert_gauge", "parse_enode_payload", "parse_frame", "parse_indirect_mode",
    "parse_monoid_kind", "parse_scan_direction", "parse_scan_gain_mode",
    "parse_tile_monoid_metadata", "type_check_program",
    "verify_solved_sync_edges", "worst_tier",
]
