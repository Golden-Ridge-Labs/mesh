# SPDX-License-Identifier: Apache-2.0
"""Switch-side algebraic reduction monoids and wire-op bindings.

Pure Python stdlib only.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from .phase_algebra import PhaseProgram

from .codec_types import ExecCodomain

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
import math
from .operation_types import (ActivationKind, MonoidKind, MonoidOp, ScalarUnaryOp, ScalarBinaryOp, ScalarCmpOp, PointwiseKind, IndexMapKind, ScanDirection, CollectiveAlgebra)

from .operation_types import ALG_C0_COMM, ALG_C1_LIFTED, ALG_C2_INTERVAL, ALG_NONE, PureMonoid, PURE_MONOIDS
from .abi_schema import (
    AlgebraicOp, LINEAR_SUM_OPS, REGISTRY, complete_tag, is_linear_coalescable_sum,
    leaf_tag, monoid_of_op, red_alg, red_op, resolve_wire_op, tag_interval, tag_weight,
    RED_NONE, RED_SUM_F32, RED_MAX_F32, RED_MIN_F32,
    RED_SUM_I32, RED_SUM_I64, RED_SUM_F16, RED_MAX_F16,
    RED_MIN_F16, RED_SUM_BF16, RED_MAX_BF16, RED_MIN_BF16,
    RED_SUM_HAD_I8, RED_SUM_HAD_I6, RED_ONLINE_SOFTMAX_F32, RED_WELFORD_F32,
    RED_ONLINE_LSE_F32, RED_GUMBEL_MAX_F32, RED_AFFINE_SCAN_F32, RED_MATRIX_SCAN_F32,
)


# ---------------------------------------------------------------------------
# Executable Scalar Expression & Composable Monoid Combine IR
# ---------------------------------------------------------------------------

SCALAR_BINARY_OPS = frozenset(ScalarBinaryOp)
_HW_UNARY_ACTIVATIONS: frozenset[ScalarUnaryOp] = frozenset({ScalarUnaryOp.SILU, ScalarUnaryOp.GELU, ScalarUnaryOp.RELU, ScalarUnaryOp.TANH})


@dataclass(frozen=True)
class MonoidAlgebraProps:
    """Structural algebraic properties of any monoid derived from ``MonoidCombineIR``."""

    canonical_name: str
    alg_class: int
    is_known: bool = True
    is_overwrite: bool = False
    is_sum_like: bool = False
    is_linear_scalar: bool = False
    is_nonlinear_coord: bool = False
    is_affine_scan: bool = False
    is_matrix_scan: bool = False
    is_welford: bool = False
    is_product: bool = False
    is_online_softmax: bool = False


def _expr_uses_binop(expr: ScalarExpr, ops: frozenset[ScalarBinaryOp]) -> bool:
    if isinstance(expr, ScalarBinary):
        return expr.op in ops or _expr_uses_binop(expr.a, ops) or _expr_uses_binop(expr.b, ops)
    if isinstance(expr, ScalarUnary):
        return _expr_uses_binop(expr.x, ops)
    if isinstance(expr, ScalarSelect):
        return (
            _expr_uses_binop(expr.lhs, ops) or _expr_uses_binop(expr.rhs, ops)
            or _expr_uses_binop(expr.t_val, ops) or _expr_uses_binop(expr.f_val, ops)
        )
    return False


def _expr_has_nonzero_const(expr: ScalarExpr) -> bool:
    if isinstance(expr, ScalarConst):
        return float(expr.value) != 0.0
    if isinstance(expr, ScalarBinary):
        return _expr_has_nonzero_const(expr.a) or _expr_has_nonzero_const(expr.b)
    if isinstance(expr, ScalarUnary):
        return _expr_has_nonzero_const(expr.x)
    if isinstance(expr, ScalarSelect):
        return (
            _expr_has_nonzero_const(expr.lhs) or _expr_has_nonzero_const(expr.rhs)
            or _expr_has_nonzero_const(expr.t_val) or _expr_has_nonzero_const(expr.f_val)
        )
    return False


def _is_pure_linear_add(expr: ScalarExpr) -> bool:
    """True iff expr is a homogeneous linear combination using only add/sub of variables (or 0)."""
    if isinstance(expr, ScalarVar):
        return True
    if isinstance(expr, ScalarConst):
        return float(expr.value) == 0.0
    if isinstance(expr, ScalarBinary):
        return expr.op in (ScalarBinaryOp.ADD, ScalarBinaryOp.SUB) and _is_pure_linear_add(expr.a) and _is_pure_linear_add(expr.b)
    return False


def _is_pure_order_expr(expr: ScalarExpr) -> bool:
    """True iff expr uses only max/min of variables (positive-scale equivariant, zero shifts/selects)."""
    if isinstance(expr, ScalarVar):
        return True
    if isinstance(expr, ScalarBinary):
        return expr.op in (ScalarBinaryOp.MAX, ScalarBinaryOp.MIN) and _is_pure_order_expr(expr.a) and _is_pure_order_expr(expr.b)
    return False


def classify_monoid_algebra(monoid: MonoidKind | PureMonoid | MonoidCombineIR) -> MonoidAlgebraProps:
    """Derive homomorphism/scan properties structurally from ``MonoidCombineIR`` or canonical name."""
    if isinstance(monoid, MonoidCombineIR):
        if monoid.alg_class == ALG_C2_INTERVAL:
            is_mat = monoid == MATRIX_SCAN_COMBINE_IR or (bool(monoid.scalar_carriers) and monoid.scalar_carriers[0] == "transition")
            return MonoidAlgebraProps(
                "c2_matrix_scan" if is_mat else "c2_affine_scan", ALG_C2_INTERVAL,
                is_affine_scan=not is_mat, is_matrix_scan=is_mat,
            )
        if monoid.alg_class == ALG_C0_COMM:
            if len(monoid.combine_exprs) == 1 and isinstance(monoid.combine_exprs[0], ScalarVar) and monoid.scalar_carriers and monoid.combine_exprs[0].name == f"b_{monoid.scalar_carriers[0]}":
                return MonoidAlgebraProps("overwrite", ALG_C0_COMM, is_overwrite=True, is_linear_scalar=True)
            if all(_is_pure_linear_add(e) for e in monoid.combine_exprs) and all(float(v) == 0.0 for v in monoid.identities):
                return MonoidAlgebraProps("c0_sum", ALG_C0_COMM, is_sum_like=True, is_linear_scalar=True)
            if all(_is_pure_order_expr(e) for e in monoid.combine_exprs) and any(_expr_uses_binop(e, frozenset({ScalarBinaryOp.MAX, ScalarBinaryOp.MIN})) for e in monoid.combine_exprs):
                return MonoidAlgebraProps("c0_order", ALG_C0_COMM, is_nonlinear_coord=True, is_product=False)
            is_prod = any(_expr_uses_binop(e, frozenset({ScalarBinaryOp.MUL})) for e in monoid.combine_exprs)
            return MonoidAlgebraProps(
                "c0_prod" if is_prod else "c0_nonlinear", ALG_C0_COMM,
                is_nonlinear_coord=True, is_product=True,
            )
        is_sm = monoid.is_standard_online_softmax()
        is_welf = monoid == WELFORD_COMBINE_IR
        return MonoidAlgebraProps(
            "c1_online_softmax" if is_sm else ("c1_welford" if is_welf else "c1_lifted"),
            ALG_C1_LIFTED, is_linear_scalar=True, is_welford=is_welf, is_online_softmax=is_sm,
        )
    if isinstance(monoid, PureMonoid):
        monoid = monoid.kind
    try:
        kind = MonoidKind(monoid)
    except ValueError:
        return MonoidAlgebraProps(str(monoid), ALG_NONE, is_known=False)
    if (cir := BUILTIN_COMBINE_IRS.get(kind)) is not None:
        return classify_monoid_algebra(cir)
    return MonoidAlgebraProps(kind, ALG_NONE, is_known=False)



@dataclass(frozen=True)
class ScalarConst:
    value: float


@dataclass(frozen=True)
class ScalarVar:
    name: str


@dataclass(frozen=True)
class ScalarUnary:
    def __post_init__(self) -> None:
        object.__setattr__(self, "op", ScalarUnaryOp(self.op))

    op: ScalarUnaryOp
    x: ScalarExpr


@dataclass(frozen=True)
class ScalarBinary:
    def __post_init__(self) -> None:
        object.__setattr__(self, "op", ScalarBinaryOp(self.op))

    op: ScalarBinaryOp
    a: ScalarExpr
    b: ScalarExpr


@dataclass(frozen=True)
class ScalarSelect:
    def __post_init__(self) -> None:
        object.__setattr__(self, "cmp_op", ScalarCmpOp(self.cmp_op))

    cmp_op: ScalarCmpOp
    lhs: ScalarExpr
    rhs: ScalarExpr
    t_val: ScalarExpr
    f_val: ScalarExpr


ScalarExpr = ScalarConst | ScalarVar | ScalarUnary | ScalarBinary | ScalarSelect


import struct as _struct

# Exact IEEE-754 float32 value of 1e-30f (1.0000000031710769e-30) so Python scalar eval/AD,
# Apple AIR float32, and SM120 CUDA float32 share the bit-identical clamping boundary.
SCALAR_POS_EPS: float = float(_struct.unpack("<f", _struct.pack("<f", 1.0e-30))[0])
SCALAR_EXP_CLAMP: float = 88.0
SCALAR_EXP2_CLAMP: float = 126.0


def eval_scalar_expr(expr: ScalarExpr, env: Mapping[str, float]) -> float:
    if isinstance(expr, ScalarConst):
        return float(expr.value)
    if isinstance(expr, ScalarVar):
        return float(env[expr.name])
    if isinstance(expr, ScalarUnary):
        v = eval_scalar_expr(expr.x, env)
        uop = expr.op
        if uop == ScalarUnaryOp.EXP: return math.exp(min(SCALAR_EXP_CLAMP, max(-SCALAR_EXP_CLAMP, v)))
        if uop == ScalarUnaryOp.EXP2: return math.pow(2.0, min(SCALAR_EXP2_CLAMP, max(-SCALAR_EXP2_CLAMP, v)))
        if uop == ScalarUnaryOp.LOG: return math.log(max(SCALAR_POS_EPS, v))
        if uop == ScalarUnaryOp.LOG2: return math.log2(max(SCALAR_POS_EPS, v))
        if uop == ScalarUnaryOp.SQRT: return math.sqrt(max(0.0, v))
        if uop == ScalarUnaryOp.RSQRT: return 1.0 / math.sqrt(max(SCALAR_POS_EPS, v))
        if uop == ScalarUnaryOp.ABS: return abs(v)
        if uop == ScalarUnaryOp.NEG: return -v
        if uop == ScalarUnaryOp.TANH: return math.tanh(v)
        if uop == ScalarUnaryOp.RELU: return v if v > 0.0 else 0.0
        if uop == ScalarUnaryOp.SIGMOID: return 1.0 / (1.0 + math.exp(-min(SCALAR_EXP_CLAMP, max(-SCALAR_EXP_CLAMP, v))))
        if uop == ScalarUnaryOp.SILU: return v / (1.0 + math.exp(-min(SCALAR_EXP_CLAMP, max(-SCALAR_EXP_CLAMP, v))))
        if uop == ScalarUnaryOp.GELU: return 0.5 * v * (1.0 + math.tanh(0.7978845608028654 * (v + 0.044715 * v * v * v)))
        if uop == ScalarUnaryOp.RECIP: return 1.0 / v if abs(v) >= SCALAR_POS_EPS else 0.0
        raise ValueError(f"Unsupported ScalarUnary op={uop!r}")
    if isinstance(expr, ScalarBinary):
        a, b = eval_scalar_expr(expr.a, env), eval_scalar_expr(expr.b, env)
        bop = expr.op
        if bop == ScalarBinaryOp.ADD: return a + b
        if bop == ScalarBinaryOp.SUB: return a - b
        if bop == ScalarBinaryOp.MUL: return a * b
        if bop == ScalarBinaryOp.DIV: return a / b if abs(b) >= SCALAR_POS_EPS else 0.0
        if bop == ScalarBinaryOp.MAX: return a if a >= b else b
        if bop == ScalarBinaryOp.MIN: return a if a <= b else b
        if bop == ScalarBinaryOp.COPYSIGN: return math.copysign(a, b)
        if bop == ScalarBinaryOp.POW:
            if b == 0.0:
                return 1.0
            if a <= SCALAR_POS_EPS:
                return 0.0
            return math.exp(min(SCALAR_EXP_CLAMP, max(-SCALAR_EXP_CLAMP, b * math.log(a))))
        raise ValueError(f"Unsupported ScalarBinary op={bop!r}")
    if isinstance(expr, ScalarSelect):
        l, r = eval_scalar_expr(expr.lhs, env), eval_scalar_expr(expr.rhs, env)
        cmp_ok = {
            ScalarCmpOp.GT: l > r, ScalarCmpOp.GE: l >= r, ScalarCmpOp.LT: l < r, ScalarCmpOp.LE: l <= r, ScalarCmpOp.EQ: l == r, ScalarCmpOp.NE: l != r,
        }[expr.cmp_op]
        return eval_scalar_expr(expr.t_val if cmp_ok else expr.f_val, env)
    raise TypeError(f"Unsupported ScalarExpr: {type(expr)!r}")


@dataclass(frozen=True)
class MonoidCombineIR:
    """Executable algebraic combine semantics for any C0 / C1 / C2 streaming reduction or scan.

    Scalar carriers live in ``scalar_carriers`` (``len == K_s``).
    An optional rank-1 vector accumulator (for 2-contract streaming folds such as online softmax,
    Boltzmann/polynomial kernel attention, or custom streaming weighted averages) is governed by
    ``vector_update = (alpha_prev_scale, beta_new_weight)`` evaluated over
    ``{a_<c>, b_<c>, new_<c>, x}`` and finalized by ``vector_finalize`` over
    ``{<c>, acc_o}``.
    """

    alg_class: int
    scalar_carriers: tuple[str, ...]
    identities: tuple[float, ...]
    lift_exprs: tuple[ScalarExpr, ...]
    combine_exprs: tuple[ScalarExpr, ...]
    finalize_exprs: tuple[ScalarExpr, ...]
    vector_carrier_name: str = ""
    vector_update: tuple[ScalarExpr, ScalarExpr] | None = None
    vector_finalize: ScalarExpr | None = None
    is_associative: bool = True
    is_commutative: bool = True

    def __post_init__(self) -> None:
        k = len(self.scalar_carriers)
        if len(self.identities) != k or len(self.lift_exprs) != k or len(self.combine_exprs) != k:
            raise ValueError(
                f"MonoidCombineIR arity mismatch: carriers={k}, id={len(self.identities)}, "
                f"lift={len(self.lift_exprs)}, combine={len(self.combine_exprs)}"
            )
        if (self.vector_update is None) != (not self.vector_carrier_name):
            raise ValueError("MonoidCombineIR vector_carrier_name and vector_update must be set together")

    @property
    def has_vector_carrier(self) -> bool:
        return self.vector_update is not None

    @property
    def requires_rescaling(self) -> bool:
        if self.vector_update is None:
            return self.alg_class == ALG_C1_LIFTED and len(self.scalar_carriers) >= 2 and self.scalar_carriers[0] == "m"
        alpha = self.vector_update[0]
        return not (isinstance(alpha, ScalarConst) and alpha.value == 1.0)

    @property
    def scalar_carrier_bytes(self) -> int:
        return len(self.scalar_carriers) * 4

    def is_standard_online_softmax(self) -> bool:
        return self == ONLINE_SOFTMAX_COMBINE_IR

    def combine_partials(
        self,
        a_state: Sequence[float],
        b_state: Sequence[float],
        a_vec: Sequence[float] | None = None,
        b_vec: Sequence[float] | None = None,
    ) -> tuple[tuple[float, ...], tuple[float, ...] | None]:
        """Combine two partial monoid carriers ``(a_state, a_vec) (+) (b_state, b_vec)``."""
        env: dict[str, float] = {}
        for ci, cn in enumerate(self.scalar_carriers):
            env[f"a_{cn}"] = float(a_state[ci])
            env[f"b_{cn}"] = float(b_state[ci])
        new_state = tuple(eval_scalar_expr(e, env) for e in self.combine_exprs)
        for ci, cn in enumerate(self.scalar_carriers):
            env[f"new_{cn}"] = new_state[ci]
        new_vec: tuple[float, ...] | None = None
        if self.vector_update is not None and a_vec is not None and b_vec is not None:
            alpha = eval_scalar_expr(self.vector_update[0], env)
            if self.is_commutative:
                swapped: dict[str, float] = {}
                for ci, cn in enumerate(self.scalar_carriers):
                    swapped[f"a_{cn}"] = float(b_state[ci])
                    swapped[f"b_{cn}"] = float(a_state[ci])
                    swapped[f"new_{cn}"] = new_state[ci]
                beta = eval_scalar_expr(self.vector_update[0], swapped)
            else:
                beta = eval_scalar_expr(self.vector_update[1], env)
            new_vec = tuple(alpha * float(a_vec[d]) + beta * float(b_vec[d]) for d in range(len(a_vec)))
        return new_state, new_vec

    def eval_partial(
        self,
        xs: Sequence[float],
        vs: Sequence[Sequence[float]] | None = None,
        *,
        aux_as: Sequence[float] | None = None,
    ) -> tuple[tuple[float, ...], tuple[float, ...] | None]:
        """Fold a sequence into an unfinalized monoid carrier ``(scalar_state, vec_acc)``."""
        state = list(self.identities)
        vec_acc: list[float] | None = [0.0] * len(vs[0]) if (self.has_vector_carrier and vs) else None
        for idx, xv in enumerate(xs):
            lift_env: dict[str, float] = {"x": float(xv)}
            if aux_as is not None:
                lift_env["a"] = float(aux_as[idx])
            lifted = [eval_scalar_expr(e, lift_env) for e in self.lift_exprs]
            env: dict[str, float] = dict(lift_env)
            for ci, cn in enumerate(self.scalar_carriers):
                env[f"a_{cn}"] = state[ci]
                env[f"b_{cn}"] = lifted[ci]
            new_state = [eval_scalar_expr(e, env) for e in self.combine_exprs]
            for ci, cn in enumerate(self.scalar_carriers):
                env[f"new_{cn}"] = new_state[ci]
            if self.vector_update is not None and vec_acc is not None and vs is not None:
                alpha = eval_scalar_expr(self.vector_update[0], env)
                beta = eval_scalar_expr(self.vector_update[1], env)
                vrow = vs[idx]
                vec_acc = [alpha * vec_acc[d] + beta * float(vrow[d]) for d in range(len(vec_acc))]
            state = new_state
        return tuple(state), (tuple(vec_acc) if vec_acc is not None else None)

    def finalize_state(
        self,
        state: Sequence[float],
        vec_acc: Sequence[float] | None = None,
        *,
        count_n: float = 0.0,
    ) -> tuple[tuple[float, ...], tuple[float, ...] | None]:
        """Finalize a monoid carrier into observable scalar and vector outputs."""
        fenv = {cn: float(state[ci]) for ci, cn in enumerate(self.scalar_carriers)}
        fenv["count_n"] = float(count_n)
        scal_out = tuple(eval_scalar_expr(e, fenv) for e in self.finalize_exprs)
        vec_out: tuple[float, ...] | None = None
        if vec_acc is not None and self.vector_finalize is not None:
            vec_out = tuple(eval_scalar_expr(self.vector_finalize, {**fenv, self.vector_carrier_name: float(val)}) for val in vec_acc)
        return scal_out, vec_out

    def eval_stream(self, xs: tuple[float, ...], vs: tuple[tuple[float, ...], ...] | None = None, *, aux_as: tuple[float, ...] | None = None) -> tuple[tuple[float, ...], tuple[float, ...] | None]:
        state, vec_acc = self.eval_partial(xs, vs, aux_as=aux_as)
        return self.finalize_state(state, vec_acc, count_n=float(len(xs)))


_C = ScalarConst
_V = ScalarVar
_U = ScalarUnary
_B = ScalarBinary
_S = ScalarSelect

SUM_COMBINE_IR = MonoidCombineIR(
    ALG_C0_COMM, ("acc",), (0.0,), (_V("x"),), (_B(ScalarBinaryOp.ADD, _V("a_acc"), _V("b_acc")),), (_V("acc"),),
)
OVERWRITE_COMBINE_IR = MonoidCombineIR(
    ALG_C0_COMM, ("out",), (0.0,), (_V("x"),), (_V("b_out"),), (_V("out"),),
    is_associative=True, is_commutative=False,
)
MAX_COMBINE_IR = MonoidCombineIR(
    ALG_C0_COMM, ("acc",), (-1e30,), (_V("x"),), (_B(ScalarBinaryOp.MAX, _V("a_acc"), _V("b_acc")),), (_V("acc"),),
)
MIN_COMBINE_IR = MonoidCombineIR(
    ALG_C0_COMM, ("acc",), (1e30,), (_V("x"),), (_B(ScalarBinaryOp.MIN, _V("a_acc"), _V("b_acc")),), (_V("acc"),),
)
PROD_COMBINE_IR = MonoidCombineIR(
    ALG_C0_COMM, ("acc",), (1.0,), (_V("x"),), (_B(ScalarBinaryOp.MUL, _V("a_acc"), _V("b_acc")),), (_V("acc"),),
)
_M_NEW = _B(ScalarBinaryOp.MAX, _V("a_m"), _V("b_m"))
_L_COMB = _B(
    ScalarBinaryOp.ADD,
    _B(ScalarBinaryOp.MUL, _V("a_l"), _U(ScalarUnaryOp.EXP, _B(ScalarBinaryOp.SUB, _V("a_m"), _M_NEW))),
    _B(ScalarBinaryOp.MUL, _V("b_l"), _U(ScalarUnaryOp.EXP, _B(ScalarBinaryOp.SUB, _V("b_m"), _M_NEW))),
)
ONLINE_LSE_COMBINE_IR = MonoidCombineIR(
    ALG_C1_LIFTED,
    ("m", "l"),
    (-1e30, 0.0),
    (_V("x"), _C(1.0)),
    (_M_NEW, _L_COMB),
    (_B(ScalarBinaryOp.ADD, _V("m"), _U(ScalarUnaryOp.LOG, _B(ScalarBinaryOp.MAX, _V("l"), _C(1e-30)))),),
)
ONLINE_SOFTMAX_COMBINE_IR = MonoidCombineIR(
    ALG_C1_LIFTED,
    ("m", "l"),
    (-1e30, 0.0),
    (_V("x"), _C(1.0)),
    (_M_NEW, _L_COMB),
    (_B(ScalarBinaryOp.ADD, _V("m"), _U(ScalarUnaryOp.LOG, _B(ScalarBinaryOp.MAX, _V("l"), _C(1e-30)))),),
    vector_carrier_name="acc_o",
    vector_update=(
        _U(ScalarUnaryOp.EXP, _B(ScalarBinaryOp.SUB, _V("a_m"), _V("new_m"))),
        _B(ScalarBinaryOp.MUL, _V("b_l"), _U(ScalarUnaryOp.EXP, _B(ScalarBinaryOp.SUB, _V("b_m"), _V("new_m")))),
    ),
    vector_finalize=_B(ScalarBinaryOp.DIV, _V("acc_o"), _B(ScalarBinaryOp.MAX, _V("l"), _C(1e-30))),
)
_WN_NEW = _B(ScalarBinaryOp.ADD, _V("a_n"), _V("b_n"))
_WN_SAFE = _B(ScalarBinaryOp.MAX, _WN_NEW, _C(1.0))
_WDELTA = _B(ScalarBinaryOp.SUB, _V("b_mean"), _V("a_mean"))
WELFORD_COMBINE_IR = MonoidCombineIR(
    ALG_C1_LIFTED,
    ("n", "mean", "m2"),
    (0.0, 0.0, 0.0),
    (_C(1.0), _V("x"), _C(0.0)),
    (
        _WN_NEW,
        _B(ScalarBinaryOp.DIV, _B(ScalarBinaryOp.ADD, _B(ScalarBinaryOp.MUL, _V("a_n"), _V("a_mean")), _B(ScalarBinaryOp.MUL, _V("b_n"), _V("b_mean"))), _WN_SAFE),
        _B(
            ScalarBinaryOp.ADD,
            _B(ScalarBinaryOp.ADD, _V("a_m2"), _V("b_m2")),
            _B(ScalarBinaryOp.DIV, _B(ScalarBinaryOp.MUL, _B(ScalarBinaryOp.MUL, _WDELTA, _WDELTA), _B(ScalarBinaryOp.MUL, _V("a_n"), _V("b_n"))), _WN_SAFE),
        ),
    ),
    (_V("mean"), _B(ScalarBinaryOp.DIV, _V("m2"), _B(ScalarBinaryOp.MAX, _V("n"), _C(1.0)))),
)
GUMBEL_MAX_COMBINE_IR = MonoidCombineIR(
    ALG_C1_LIFTED,
    ("key_max", "win_id", "lse"),
    (-1e30, -1.0, -1e30),
    (_V("x"), _C(0.0), _V("x")),
    (
        _B(ScalarBinaryOp.MAX, _V("a_key_max"), _V("b_key_max")),
        _S(ScalarCmpOp.GE, _V("a_key_max"), _V("b_key_max"), _V("a_win_id"), _V("b_win_id")),
        _B(
            ScalarBinaryOp.ADD,
            _B(ScalarBinaryOp.MAX, _V("a_lse"), _V("b_lse")),
            _U(ScalarUnaryOp.LOG, _B(ScalarBinaryOp.ADD, _C(1.0), _U(ScalarUnaryOp.EXP, _U(ScalarUnaryOp.NEG, _U(ScalarUnaryOp.ABS, _B(ScalarBinaryOp.SUB, _V("a_lse"), _V("b_lse"))))))),
        ),
    ),
    (_V("key_max"), _V("win_id"), _V("lse")),
)
AFFINE_SCAN_COMBINE_IR = MonoidCombineIR(
    ALG_C2_INTERVAL,
    ("decay", "state"),
    (1.0, 0.0),
    (_V("a"), _V("x")),
    (_B(ScalarBinaryOp.MUL, _V("a_decay"), _V("b_decay")), _B(ScalarBinaryOp.ADD, _B(ScalarBinaryOp.MUL, _V("b_decay"), _V("a_state")), _V("b_state"))),
    (_V("state"),),
    is_associative=True,
    is_commutative=False,
)
MATRIX_SCAN_COMBINE_IR = MonoidCombineIR(
    ALG_C2_INTERVAL,
    ("transition", "state"),
    (1.0, 0.0),
    (_V("a"), _V("x")),
    (_B(ScalarBinaryOp.MUL, _V("b_transition"), _V("a_transition")), _B(ScalarBinaryOp.ADD, _B(ScalarBinaryOp.MUL, _V("b_transition"), _V("a_state")), _V("b_state"))),
    (_V("state"),),
    is_associative=True,
    is_commutative=False,
)


def combine_matrix_scan_partials(
    left_a: Sequence[float],
    left_h: Sequence[float],
    right_a: Sequence[float],
    right_h: Sequence[float],
    dk: int,
    dv: int,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Compose left interval ``(A_L, H_L)`` followed by right interval ``(A_R, H_R)``: ``(A_R @ A_L, A_R @ H_L + H_R)``."""
    k, v = max(1, int(dk)), max(1, int(dv))
    new_a = [0.0] * (k * k)
    for i in range(k):
        for j in range(k):
            acc = 0.0
            for m in range(k):
                acc += float(right_a[i * k + m]) * float(left_a[m * k + j])
            new_a[i * k + j] = acc
    new_h = [0.0] * (k * v)
    for i in range(k):
        for j in range(v):
            acc = float(right_h[i * v + j])
            for m in range(k):
                acc += float(right_a[i * k + m]) * float(left_h[m * v + j])
            new_h[i * v + j] = acc
    return tuple(new_a), tuple(new_h)


def eval_matrix_scan_partial(
    transitions: Sequence[Sequence[float]],
    inputs: Sequence[Sequence[float]],
    dk: int,
    dv: int,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Evaluate exact sequential non-commuting matrix scan over a slice ``(A_t, B_t)`` -> ``(A_total, H_total)``."""
    k, v = max(1, int(dk)), max(1, int(dv))
    cur_a: tuple[float, ...] = tuple(1.0 if i == j else 0.0 for i in range(k) for j in range(k))
    cur_h: tuple[float, ...] = tuple(0.0 for _ in range(k * v))
    for a_t, b_t in zip(transitions, inputs):
        cur_a, cur_h = combine_matrix_scan_partials(cur_a, cur_h, a_t, b_t, k, v)
    return cur_a, cur_h

RMS_SQ_SUM_COMBINE_IR: MonoidCombineIR = MonoidCombineIR(
    ALG_C0_COMM, ("ss",), (0.0,),
    (_B(ScalarBinaryOp.MUL, _V("x"), _V("x")),),
    (_B(ScalarBinaryOp.ADD, _V("a_ss"), _V("b_ss")),),
    (_V("ss"),),
    is_associative=True, is_commutative=True,
)
BUILTIN_COMBINE_IRS: dict[MonoidKind, MonoidCombineIR] = {
    MonoidKind.OVERWRITE: OVERWRITE_COMBINE_IR,
    MonoidKind.SUM: SUM_COMBINE_IR,
    MonoidKind.PROD: PROD_COMBINE_IR,
    MonoidKind.MAX: MAX_COMBINE_IR,
    MonoidKind.MIN: MIN_COMBINE_IR,
    MonoidKind.ONLINE_SOFTMAX: ONLINE_SOFTMAX_COMBINE_IR,
    MonoidKind.ONLINE_LSE: ONLINE_LSE_COMBINE_IR,
    MonoidKind.WELFORD: WELFORD_COMBINE_IR,
    MonoidKind.GUMBEL_MAX: GUMBEL_MAX_COMBINE_IR,
    MonoidKind.AFFINE_SCAN: AFFINE_SCAN_COMBINE_IR,
    MonoidKind.MATRIX_SCAN: MATRIX_SCAN_COMBINE_IR,
    MonoidKind.RMS_SQ_SUM: RMS_SQ_SUM_COMBINE_IR,
}


def builtin_combine_ir(kind: MonoidKind) -> MonoidCombineIR:
    return BUILTIN_COMBINE_IRS[MonoidKind(kind)]


def monoid_of_combine(combine: MonoidCombineIR) -> MonoidKind:
    return next((k for k, ir in BUILTIN_COMBINE_IRS.items() if ir == combine), MonoidKind.CUSTOM)


# ---------------------------------------------------------------------------
# ScalarExpr Structural Calculus & Closed TileOp Sum Type
# ---------------------------------------------------------------------------

def scalar_expr_vars(expr: ScalarExpr) -> frozenset[str]:
    if isinstance(expr, ScalarConst): return frozenset()
    if isinstance(expr, ScalarVar): return frozenset({expr.name})
    if isinstance(expr, ScalarUnary): return scalar_expr_vars(expr.x)
    if isinstance(expr, ScalarBinary): return scalar_expr_vars(expr.a) | scalar_expr_vars(expr.b)
    return scalar_expr_vars(expr.lhs) | scalar_expr_vars(expr.rhs) | scalar_expr_vars(expr.t_val) | scalar_expr_vars(expr.f_val)


def scalar_expr_is_linear(expr: ScalarExpr, wrt: frozenset[str] | None = None) -> bool:
    if isinstance(expr, ScalarConst): return expr.value == 0.0
    if isinstance(expr, ScalarVar): return True
    if isinstance(expr, ScalarUnary): return expr.op == ScalarUnaryOp.NEG and scalar_expr_is_linear(expr.x, wrt)
    if isinstance(expr, ScalarBinary):
        if expr.op in (ScalarBinaryOp.ADD, ScalarBinaryOp.SUB): return scalar_expr_is_linear(expr.a, wrt) and scalar_expr_is_linear(expr.b, wrt)
        va, vb = scalar_expr_vars(expr.a), scalar_expr_vars(expr.b)
        if wrt is not None: va, vb = va & wrt, vb & wrt
        if expr.op == ScalarBinaryOp.MUL:
            return (not va and scalar_expr_is_linear(expr.b, wrt)) or (not vb and scalar_expr_is_linear(expr.a, wrt))
        if expr.op == ScalarBinaryOp.DIV:
            return (not vb) and scalar_expr_is_linear(expr.a, wrt)
    return False


def scalar_expr_is_additive(expr: ScalarExpr) -> bool:
    if isinstance(expr, ScalarConst): return expr.value == 0.0
    if isinstance(expr, ScalarVar): return True
    if isinstance(expr, ScalarUnary): return expr.op == ScalarUnaryOp.NEG and scalar_expr_is_additive(expr.x)
    if isinstance(expr, ScalarBinary): return expr.op in (ScalarBinaryOp.ADD, ScalarBinaryOp.SUB) and scalar_expr_is_additive(expr.a) and scalar_expr_is_additive(expr.b)
    return False


def scalar_expr_unary_activation(expr: ScalarExpr) -> ActivationKind | None:
    if isinstance(expr, ScalarUnary) and expr.x == ScalarVar("x") and expr.op in _HW_UNARY_ACTIVATIONS:
        return ActivationKind(expr.op)
    return None


def scalar_expr_subst(expr: ScalarExpr, var: str, repl: ScalarExpr) -> ScalarExpr:
    if isinstance(expr, ScalarConst): return expr
    if isinstance(expr, ScalarVar): return repl if expr.name == var else expr
    if isinstance(expr, ScalarUnary): return ScalarUnary(expr.op, scalar_expr_subst(expr.x, var, repl))
    if isinstance(expr, ScalarBinary): return ScalarBinary(expr.op, scalar_expr_subst(expr.a, var, repl), scalar_expr_subst(expr.b, var, repl))
    if isinstance(expr, ScalarSelect):
        return ScalarSelect(
            expr.cmp_op,
            scalar_expr_subst(expr.lhs, var, repl),
            scalar_expr_subst(expr.rhs, var, repl),
            scalar_expr_subst(expr.t_val, var, repl),
            scalar_expr_subst(expr.f_val, var, repl),
        )
    raise TypeError(f"Unsupported ScalarExpr: {type(expr)!r}")


def scalar_expr_is_fusible_unary(expr: ScalarExpr) -> bool:
    return len(scalar_expr_vars(expr)) <= 1


def _s_add(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr:
    if isinstance(a, ScalarConst) and a.value == 0.0: return b
    if isinstance(b, ScalarConst) and b.value == 0.0: return a
    if isinstance(a, ScalarConst) and isinstance(b, ScalarConst): return ScalarConst(a.value + b.value)
    return ScalarBinary(ScalarBinaryOp.ADD, a, b)


def _s_sub(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr:
    if isinstance(b, ScalarConst) and b.value == 0.0: return a
    if isinstance(a, ScalarConst) and a.value == 0.0: return _s_neg(b)
    if isinstance(a, ScalarConst) and isinstance(b, ScalarConst): return ScalarConst(a.value - b.value)
    return ScalarBinary(ScalarBinaryOp.SUB, a, b)


def _s_neg(a: ScalarExpr) -> ScalarExpr:
    if isinstance(a, ScalarConst): return ScalarConst(-a.value)
    if isinstance(a, ScalarUnary) and a.op == ScalarUnaryOp.NEG: return a.x
    return ScalarUnary(ScalarUnaryOp.NEG, a)


def _s_mul(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr:
    if (isinstance(a, ScalarConst) and a.value == 0.0) or (isinstance(b, ScalarConst) and b.value == 0.0): return ScalarConst(0.0)
    if isinstance(a, ScalarConst) and a.value == 1.0: return b
    if isinstance(b, ScalarConst) and b.value == 1.0: return a
    if isinstance(a, ScalarConst) and a.value == -1.0: return _s_neg(b)
    if isinstance(b, ScalarConst) and b.value == -1.0: return _s_neg(a)
    if isinstance(a, ScalarConst) and isinstance(b, ScalarConst): return ScalarConst(a.value * b.value)
    return ScalarBinary(ScalarBinaryOp.MUL, a, b)


def _s_div(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr:
    if isinstance(a, ScalarConst) and a.value == 0.0: return ScalarConst(0.0)
    if isinstance(b, ScalarConst) and b.value == 1.0: return a
    if isinstance(a, ScalarConst) and isinstance(b, ScalarConst) and b.value != 0.0: return ScalarConst(a.value / b.value)
    return ScalarBinary(ScalarBinaryOp.DIV, a, b)


def scalar_expr_diff(expr: ScalarExpr, var: str) -> ScalarExpr:
    """Symbolic partial derivative ``d(expr)/d(var)`` over ``ScalarExpr``."""
    if isinstance(expr, ScalarConst): return ScalarConst(0.0)
    if isinstance(expr, ScalarVar): return ScalarConst(1.0 if expr.name == var else 0.0)
    if isinstance(expr, ScalarSelect):
        return ScalarSelect(expr.cmp_op, expr.lhs, expr.rhs, scalar_expr_diff(expr.t_val, var), scalar_expr_diff(expr.f_val, var))
    if isinstance(expr, ScalarBinary):
        da, db = scalar_expr_diff(expr.a, var), scalar_expr_diff(expr.b, var)
        op = expr.op
        if op == ScalarBinaryOp.ADD: return _s_add(da, db)
        if op == ScalarBinaryOp.SUB: return _s_sub(da, db)
        if op == ScalarBinaryOp.MUL: return _s_add(_s_mul(da, expr.b), _s_mul(expr.a, db))
        if op == ScalarBinaryOp.DIV:
            return ScalarSelect(
                ScalarCmpOp.GE, ScalarUnary(ScalarUnaryOp.ABS, expr.b), ScalarConst(SCALAR_POS_EPS),
                _s_sub(_s_div(da, expr.b), _s_mul(_s_div(expr.a, expr.b), _s_div(db, expr.b))),
                ScalarConst(0.0),
            )
        if op == ScalarBinaryOp.MAX: return ScalarSelect(ScalarCmpOp.GE, expr.a, expr.b, da, db)
        if op == ScalarBinaryOp.MIN: return ScalarSelect(ScalarCmpOp.LE, expr.a, expr.b, da, db)
        if op == ScalarBinaryOp.COPYSIGN:
            signed = ScalarBinary(op, ScalarConst(1.0), expr.b)
            slope = ScalarSelect(ScalarCmpOp.LT, expr.a, ScalarConst(0.0), ScalarUnary(ScalarUnaryOp.NEG, signed), signed)
            return ScalarSelect(ScalarCmpOp.EQ, expr.a, ScalarConst(0.0), ScalarConst(0.0), _s_mul(da, slope))
        if op == ScalarBinaryOp.POW:
            if isinstance(expr.b, ScalarConst) and expr.b.value == 0.0:
                return ScalarConst(0.0)
            u_pow = _s_mul(expr.b, ScalarUnary(ScalarUnaryOp.LOG, expr.a))
            # Base derivative term b * a^(b-1) * da is 0 when b == 0; exponent term a^b * ln(a) * db is smooth at b == 0 for a > 0.
            da_zero = isinstance(da, ScalarConst) and da.value == 0.0
            db_zero = isinstance(db, ScalarConst) and db.value == 0.0
            if da_zero:
                term_a: ScalarExpr = ScalarConst(0.0)
            else:
                bm1 = ScalarConst(expr.b.value - 1.0) if isinstance(expr.b, ScalarConst) else _s_sub(expr.b, ScalarConst(1.0))
                raw_a = _s_mul(_s_mul(expr.b, ScalarBinary(ScalarBinaryOp.POW, expr.a, bm1)), da)
                term_a = raw_a if isinstance(expr.b, ScalarConst) else ScalarSelect(ScalarCmpOp.NE, expr.b, ScalarConst(0.0), raw_a, ScalarConst(0.0))
            if db_zero:
                term_b: ScalarExpr = ScalarConst(0.0)
            else:
                term_b = _s_mul(_s_mul(ScalarBinary(ScalarBinaryOp.POW, expr.a, expr.b), ScalarUnary(ScalarUnaryOp.LOG, expr.a)), db)
            raw_dp = _s_add(term_a, term_b)
            clamped_dp = ScalarSelect(
                ScalarCmpOp.GT, u_pow, ScalarConst(-SCALAR_EXP_CLAMP),
                ScalarSelect(ScalarCmpOp.LT, u_pow, ScalarConst(SCALAR_EXP_CLAMP), raw_dp, ScalarConst(0.0)),
                ScalarConst(0.0),
            )
            return ScalarSelect(ScalarCmpOp.GT, expr.a, ScalarConst(SCALAR_POS_EPS), clamped_dp, ScalarConst(0.0))
        raise ValueError(f"Unsupported symbolic derivative for binary op={op!r}")
    dx = scalar_expr_diff(expr.x, var)
    if isinstance(dx, ScalarConst) and dx.value == 0.0: return ScalarConst(0.0)
    uop, x = expr.op, expr.x
    if uop == ScalarUnaryOp.NEG: return _s_neg(dx)
    if uop == ScalarUnaryOp.EXP:
        return ScalarSelect(
            ScalarCmpOp.GT, x, ScalarConst(-SCALAR_EXP_CLAMP),
            ScalarSelect(ScalarCmpOp.LT, x, ScalarConst(SCALAR_EXP_CLAMP), _s_mul(ScalarUnary(ScalarUnaryOp.EXP, x), dx), ScalarConst(0.0)),
            ScalarConst(0.0),
        )
    if uop == ScalarUnaryOp.EXP2:
        return ScalarSelect(
            ScalarCmpOp.GT, x, ScalarConst(-SCALAR_EXP2_CLAMP),
            ScalarSelect(ScalarCmpOp.LT, x, ScalarConst(SCALAR_EXP2_CLAMP), _s_mul(_s_mul(ScalarConst(math.log(2.0)), ScalarUnary(ScalarUnaryOp.EXP2, x)), dx), ScalarConst(0.0)),
            ScalarConst(0.0),
        )
    if uop == ScalarUnaryOp.LOG: return ScalarSelect(ScalarCmpOp.GT, x, ScalarConst(SCALAR_POS_EPS), _s_div(dx, x), ScalarConst(0.0))
    if uop == ScalarUnaryOp.LOG2: return ScalarSelect(ScalarCmpOp.GT, x, ScalarConst(SCALAR_POS_EPS), _s_div(dx, _s_mul(ScalarConst(math.log(2.0)), x)), ScalarConst(0.0))
    if uop == ScalarUnaryOp.SQRT: return ScalarSelect(ScalarCmpOp.GT, x, ScalarConst(0.0), _s_div(_s_mul(ScalarConst(0.5), dx), ScalarUnary(ScalarUnaryOp.SQRT, x)), ScalarConst(0.0))
    if uop == ScalarUnaryOp.RSQRT:
        r = ScalarUnary(ScalarUnaryOp.RSQRT, x)
        return ScalarSelect(ScalarCmpOp.GT, x, ScalarConst(SCALAR_POS_EPS), _s_mul(_s_mul(ScalarConst(-0.5), _s_mul(r, _s_mul(r, r))), dx), ScalarConst(0.0))
    if uop == ScalarUnaryOp.RECIP: return ScalarSelect(ScalarCmpOp.GE, ScalarUnary(ScalarUnaryOp.ABS, x), ScalarConst(SCALAR_POS_EPS), _s_div(_s_neg(_s_div(dx, x)), x), ScalarConst(0.0))
    if uop == ScalarUnaryOp.ABS: return ScalarSelect(ScalarCmpOp.GE, x, ScalarConst(0.0), dx, _s_neg(dx))
    if uop == ScalarUnaryOp.RELU: return ScalarSelect(ScalarCmpOp.GT, x, ScalarConst(0.0), dx, ScalarConst(0.0))
    if uop == ScalarUnaryOp.TANH:
        t = ScalarUnary(ScalarUnaryOp.TANH, x)
        return _s_mul(_s_sub(ScalarConst(1.0), _s_mul(t, t)), dx)
    if uop == ScalarUnaryOp.SIGMOID:
        s = ScalarUnary(ScalarUnaryOp.SIGMOID, x)
        return ScalarSelect(
            ScalarCmpOp.GT, x, ScalarConst(-SCALAR_EXP_CLAMP),
            ScalarSelect(ScalarCmpOp.LT, x, ScalarConst(SCALAR_EXP_CLAMP), _s_mul(_s_mul(s, _s_sub(ScalarConst(1.0), s)), dx), ScalarConst(0.0)),
            ScalarConst(0.0),
        )
    if uop == ScalarUnaryOp.SILU:
        s = ScalarUnary(ScalarUnaryOp.SIGMOID, x)
        ds_term = ScalarSelect(
            ScalarCmpOp.GT, x, ScalarConst(-SCALAR_EXP_CLAMP),
            ScalarSelect(ScalarCmpOp.LT, x, ScalarConst(SCALAR_EXP_CLAMP), _s_mul(_s_mul(x, _s_mul(s, _s_sub(ScalarConst(1.0), s))), dx), ScalarConst(0.0)),
            ScalarConst(0.0),
        )
        return _s_add(_s_mul(s, dx), ds_term)
    if uop == ScalarUnaryOp.GELU:
        k0, k1 = ScalarConst(0.7978845608028654), ScalarConst(0.044715)
        x2 = _s_mul(x, x)
        inner = _s_mul(k0, _s_add(x, _s_mul(k1, _s_mul(x2, x))))
        th = ScalarUnary(ScalarUnaryOp.TANH, inner)
        sech2 = _s_sub(ScalarConst(1.0), _s_mul(th, th))
        d_inner = _s_mul(k0, _s_add(ScalarConst(1.0), _s_mul(ScalarConst(3.0 * 0.044715), x2)))
        return _s_mul(_s_mul(ScalarConst(0.5), _s_add(_s_add(ScalarConst(1.0), th), _s_mul(x, _s_mul(sech2, d_inner)))), dx)
    raise ValueError(f"Unsupported symbolic derivative for unary op={uop!r}")


def scalar_expr_from_op(op_name: PointwiseKind, *, is_bwd: bool = False, alpha: float = 1.0, beta: float = 0.0) -> ScalarExpr:
    """Construct the literal ``ScalarExpr`` AST for a standard pointwise operator."""
    if is_bwd:
        return ScalarBinary(ScalarBinaryOp.MUL, ScalarVar("dy"), scalar_expr_diff(scalar_expr_from_op(op_name, alpha=alpha, beta=beta), "x"))
    k = PointwiseKind(op_name)
    x, y = ScalarVar("x"), ScalarVar("y")
    if k in (PointwiseKind.ADD, PointwiseKind.C0_ADD, PointwiseKind.RESIDUAL_ADD, PointwiseKind.ELEMWISE_ADD, PointwiseKind.BIAS_ADD):
        return ScalarBinary(ScalarBinaryOp.ADD, x, y)
    if k in (PointwiseKind.SUB, PointwiseKind.MUL, PointwiseKind.DIV, PointwiseKind.MAX, PointwiseKind.MIN, PointwiseKind.POW, PointwiseKind.COPYSIGN):
        return ScalarBinary(ScalarBinaryOp(k), x, y)
    if k == PointwiseKind.MUL_SLICE:
        return ScalarBinary(ScalarBinaryOp.MUL, x, y)
    if k in (PointwiseKind.COPY, PointwiseKind.CAST, PointwiseKind.ELEMENTWISE, PointwiseKind.POINTWISE, PointwiseKind.BIAS_BWD): return x
    if k in (PointwiseKind.ZERO, PointwiseKind.ZERO_F32): return ScalarConst(0.0)
    if k == PointwiseKind.SCALE:
        sc = ScalarBinary(ScalarBinaryOp.MUL, ScalarConst(float(alpha)), x)
        return ScalarBinary(ScalarBinaryOp.ADD, sc, ScalarConst(float(beta))) if float(beta) != 0.0 else sc
    if k == PointwiseKind.ADD_SCALE:
        b = float(beta) if float(beta) != 0.0 else 1.0
        return ScalarBinary(ScalarBinaryOp.ADD, ScalarBinary(ScalarBinaryOp.MUL, ScalarConst(float(alpha)), x), ScalarBinary(ScalarBinaryOp.MUL, ScalarConst(b), y))
    if k == PointwiseKind.RES_SCALE: return ScalarBinary(ScalarBinaryOp.ADD, x, ScalarBinary(ScalarBinaryOp.MUL, ScalarConst(float(alpha)), y))
    if k == PointwiseKind.ADD_CONST: return ScalarBinary(ScalarBinaryOp.ADD, x, ScalarConst(float(alpha)))
    if k == PointwiseKind.RSUB_CONST: return ScalarBinary(ScalarBinaryOp.SUB, ScalarConst(float(alpha)), x)
    if k == PointwiseKind.SOFTCAP:
        c = float(alpha) if float(alpha) > 0.0 else 30.0
        return ScalarBinary(ScalarBinaryOp.MUL, ScalarConst(c), ScalarUnary(ScalarUnaryOp.TANH, ScalarBinary(ScalarBinaryOp.DIV, x, ScalarConst(c))))
    if k == PointwiseKind.SWIGLU: return ScalarBinary(ScalarBinaryOp.MUL, ScalarUnary(ScalarUnaryOp.SILU, x), y)
    if k == PointwiseKind.GEGLU: return ScalarBinary(ScalarBinaryOp.MUL, ScalarUnary(ScalarUnaryOp.GELU, x), y)
    if k in (PointwiseKind.EXP, PointwiseKind.EXP2, PointwiseKind.LOG, PointwiseKind.LOG2, PointwiseKind.SQRT, PointwiseKind.RSQRT, PointwiseKind.ABS, PointwiseKind.NEG, PointwiseKind.TANH, PointwiseKind.SILU, PointwiseKind.GELU, PointwiseKind.RELU, PointwiseKind.SIGMOID, PointwiseKind.RECIP):
        return ScalarUnary(ScalarUnaryOp(k), x)
    if k == PointwiseKind.ELEMENTWISE_NONLIN:
        return ScalarUnary(ScalarUnaryOp.RELU, x)
    return x


def scalar_expr_op_counts(expr: ScalarExpr) -> tuple[float, float]:
    """Return exact ``(alu_ops, sfu_ops)`` counted structurally from a ``ScalarExpr`` AST."""
    if isinstance(expr, (ScalarConst, ScalarVar)):
        return (0.0, 0.0)
    if isinstance(expr, ScalarUnary):
        a, s = scalar_expr_op_counts(expr.x)
        if expr.op in (ScalarUnaryOp.ABS, ScalarUnaryOp.NEG, ScalarUnaryOp.RELU):
            return (a + 1.0, s)
        if expr.op == ScalarUnaryOp.SILU:
            return (a + 3.0, s + 1.0)
        if expr.op == ScalarUnaryOp.GELU:
            return (a + 6.0, s + 1.0)
        return (a, s + 1.0)
    if isinstance(expr, ScalarBinary):
        a1, s1 = scalar_expr_op_counts(expr.a)
        a2, s2 = scalar_expr_op_counts(expr.b)
        if expr.op == ScalarBinaryOp.DIV:
            return (a1 + a2 + 1.0, s1 + s2 + 1.0)
        if expr.op == ScalarBinaryOp.COPYSIGN:
            return (a1 + a2 + 3.0, s1 + s2)
        if expr.op == ScalarBinaryOp.POW:
            return (a1 + a2 + 1.0, s1 + s2 + 2.0)
        return (a1 + a2 + 1.0, s1 + s2)
    if isinstance(expr, ScalarSelect):
        al, sl = scalar_expr_op_counts(expr.lhs)
        ar, sr = scalar_expr_op_counts(expr.rhs)
        at, st = scalar_expr_op_counts(expr.t_val)
        af, sf = scalar_expr_op_counts(expr.f_val)
        return (al + ar + max(at, af) + 2.0, sl + sr + max(st, sf))
    return (0.0, 0.0)  # type: ignore[unreachable]


def monoid_is_euclidean_norm(combine: MonoidCombineIR) -> bool:
    if combine.alg_class != ALG_C0_COMM or len(combine.scalar_carriers) != 1: return False
    cname = combine.scalar_carriers[0]
    l0, c0 = combine.lift_exprs[0], combine.combine_exprs[0]
    sq = (isinstance(l0, ScalarBinary) and l0.op == ScalarBinaryOp.MUL and l0.a == ScalarVar("x") and l0.b == ScalarVar("x")) or (
        isinstance(l0, ScalarBinary) and l0.op == ScalarBinaryOp.POW and l0.a == ScalarVar("x") and isinstance(l0.b, ScalarConst) and l0.b.value == 2.0
    )
    if not (
        sq
        and isinstance(c0, ScalarBinary)
        and c0.op == ScalarBinaryOp.ADD
        and {c0.a, c0.b} == {ScalarVar(f"a_{cname}"), ScalarVar(f"b_{cname}")}
    ):
        return False
    if not combine.finalize_exprs:
        return True
    if len(combine.finalize_exprs) != 1:
        return False
    return combine.finalize_exprs[0] == ScalarVar(cname)


def monoid_order_kind(combine: MonoidCombineIR) -> MonoidKind | None:
    if combine.alg_class != ALG_C0_COMM: return None
    if any(_expr_uses_binop(e, frozenset({ScalarBinaryOp.MIN})) for e in combine.combine_exprs): return MonoidKind.MIN
    if any(_expr_uses_binop(e, frozenset({ScalarBinaryOp.MAX})) for e in combine.combine_exprs): return MonoidKind.MAX
    return None


@dataclass(frozen=True)
class ContractOp:
    def __post_init__(self) -> None:
        object.__setattr__(self, "collective_kind", CollectiveAlgebra(self.collective_kind))

    trans_a: bool = False
    trans_b: bool = True
    is_dual: bool = False
    is_grouped: bool = False
    is_publish: bool = False
    collective_kind: CollectiveAlgebra = CollectiveAlgebra.NONE


@dataclass(frozen=True)
class Stream2COp:
    combine: MonoidCombineIR = ONLINE_SOFTMAX_COMBINE_IR
    has_index_gather: bool = False

    @property
    def is_standard_softmax(self) -> bool:
        return self.combine.is_standard_online_softmax()


@dataclass(frozen=True)
class RowFoldOp:
    combine: MonoidCombineIR = SUM_COMBINE_IR
    post_expr: ScalarExpr | None = None
    has_affine_weight: bool = False
    is_bwd: bool = False

    @property
    def is_euclidean_norm(self) -> bool:
        return monoid_is_euclidean_norm(self.combine)

    @property
    def is_welford(self) -> bool:
        return self.combine == WELFORD_COMBINE_IR

    @property
    def is_norm(self) -> bool:
        return (not self.is_bwd) and (self.is_welford or self.is_euclidean_norm)

    @property
    def order_kind(self) -> MonoidKind | None:
        return monoid_order_kind(self.combine)

    @property
    def is_custom_fold(self) -> bool:
        return (not self.is_norm) and (not self.is_bwd)


@dataclass(frozen=True)
class ScanOp:
    def __post_init__(self) -> None:
        object.__setattr__(self, "direction", ScanDirection(self.direction))

    combine: MonoidCombineIR = AFFINE_SCAN_COMBINE_IR
    gain_rank: int = 0
    direction: ScanDirection = ScanDirection.FORWARD
    is_single_step: bool = False

    @property
    def is_matrix_scan(self) -> bool:
        return self.gain_rank >= 2 or self.combine == MATRIX_SCAN_COMBINE_IR

    @property
    def is_linear_in_basis(self) -> bool:
        return self.is_single_step or (not self.is_matrix_scan and self.gain_rank == 0)


@dataclass(frozen=True)
class PointwiseOp:
    expr: ScalarExpr = ScalarVar("x")
    broadcast_mod: int = 0
    is_bwd: bool = False
    bwd_of: PointwiseKind | None = None
    phase: PhaseProgram | None = None

    @property
    def kind(self) -> PointwiseKind:
        if self.is_bwd:
            return PointwiseKind.POINTWISE_BWD
        if self.broadcast_mod > 0: return PointwiseKind.BIAS_ADD
        e = self.expr
        if isinstance(e, ScalarUnary): return PointwiseKind(e.op)
        if isinstance(e, ScalarBinary):
            if e.op == ScalarBinaryOp.MUL and isinstance(e.a, ScalarUnary) and e.a.op in (ScalarUnaryOp.SILU, ScalarUnaryOp.GELU):
                return PointwiseKind.SWIGLU if e.a.op == ScalarUnaryOp.SILU else PointwiseKind.GEGLU
            if e.op == ScalarBinaryOp.MUL and isinstance(e.a, ScalarConst):
                return PointwiseKind.SOFTCAP if (isinstance(e.b, ScalarUnary) and e.b.op == ScalarUnaryOp.TANH) else PointwiseKind.SCALE
            if e.op == ScalarBinaryOp.ADD and isinstance(e.b, ScalarConst): return PointwiseKind.ADD_CONST
            if e.op == ScalarBinaryOp.SUB and isinstance(e.a, ScalarConst): return PointwiseKind.RSUB_CONST
            return PointwiseKind(e.op)
        if isinstance(e, ScalarVar): return PointwiseKind.COPY
        if isinstance(e, ScalarConst) and e.value == 0: return PointwiseKind.ZERO_F32
        return PointwiseKind.SCALAR_EXPR

    @property
    def free_vars(self) -> frozenset[str]:
        return scalar_expr_vars(self.expr)

    @property
    def input_vars(self) -> tuple[str, ...]:
        vs = self.free_vars
        order = ("dy", "x", "y", "z")
        res = tuple(v for v in order if v in vs) + tuple(sorted(vs - set(order)))
        if res:
            return res
        return ("x", "y") if self.broadcast_mod > 0 else ()

    @property
    def is_binary(self) -> bool:
        return len(self.input_vars) >= 2

    @property
    def is_linear_in_basis(self) -> bool:
        return (not self.is_bwd) and self.broadcast_mod == 0 and scalar_expr_is_linear(self.expr)

    @property
    def is_additive(self) -> bool:
        return (not self.is_bwd) and self.broadcast_mod == 0 and scalar_expr_is_additive(self.expr)

    @property
    def is_pure_add(self) -> bool:
        return (
            (not self.is_bwd) and self.broadcast_mod == 0
            and isinstance(self.expr, ScalarBinary) and self.expr.op == ScalarBinaryOp.ADD
            and isinstance(self.expr.a, ScalarVar) and isinstance(self.expr.b, ScalarVar)
        )

    @property
    def unary_activation(self) -> str | None:
        return None if self.is_bwd else scalar_expr_unary_activation(self.expr)

    @property
    def is_fusible_unary_epilogue(self) -> bool:
        return (not self.is_bwd) and self.broadcast_mod == 0 and scalar_expr_is_fusible_unary(self.expr)

    @property
    def is_epilogue_fusible(self) -> bool:
        return (not self.is_bwd) and not (isinstance(self.expr, ScalarConst) and self.expr.value == 0.0)


@dataclass(frozen=True)
class FrameCastOp:
    src_basis: str = "identity"
    dst_basis: str = "identity"
    src_codomain: ExecCodomain = ExecCodomain.BF16
    dst_codomain: ExecCodomain = ExecCodomain.BF16
    src_gauge: str = "unit"
    dst_gauge: str = "unit"
    is_rope: bool = False
    rope_inverse: bool = False

    def adjoint(self) -> FrameCastOp:
        return FrameCastOp(
            src_basis=self.dst_basis, dst_basis=self.src_basis,
            src_codomain=self.dst_codomain, dst_codomain=self.src_codomain,
            src_gauge=self.dst_gauge, dst_gauge=self.src_gauge,
            is_rope=self.is_rope, rope_inverse=(not self.rope_inverse) if self.is_rope else False,
        )


@dataclass(frozen=True)
class IndexMapOp:
    def __post_init__(self) -> None:
        object.__setattr__(self, "kind", IndexMapKind(self.kind))

    kind: IndexMapKind = IndexMapKind.TRANSPOSE
    perm: tuple[int, ...] = ()
    concat_dim: int = -1

    @property
    def is_rematerializable(self) -> bool:
        return self.kind in (IndexMapKind.TRANSPOSE, IndexMapKind.CONCAT, IndexMapKind.SLICE)


@dataclass(frozen=True)
class TransferOp:
    def __post_init__(self) -> None:
        object.__setattr__(self, "collective_kind", CollectiveAlgebra(self.collective_kind))

    def reduction(self, declared: MonoidKind | None = None) -> MonoidKind:
        if self.combine is not None:
            return monoid_of_combine(self.combine)
        return MonoidKind(declared) if declared else self.collective_kind.default_monoid

    collective_kind: CollectiveAlgebra = CollectiveAlgebra.P2P
    is_fused_norm: bool = False
    combine: MonoidCombineIR | None = None


TileOp = ContractOp | Stream2COp | RowFoldOp | ScanOp | PointwiseOp | FrameCastOp | IndexMapOp | TransferOp


def tile_op_is_rematerializable(op: TileOp) -> bool:
    if isinstance(op, (PointwiseOp, FrameCastOp)): return True
    if isinstance(op, RowFoldOp): return op.is_euclidean_norm and not op.is_bwd
    if isinstance(op, IndexMapOp): return op.is_rematerializable
    if isinstance(op, ContractOp): return (not op.is_grouped) and (not op.collective_kind)
    return False


def tile_op_label(op: TileOp) -> str:
    """Human-readable label for node IDs/summaries only (never for control flow)."""
    if isinstance(op, ContractOp):
        if op.is_dual: return "gate_up_act"
        if op.is_grouped: return "moe"
        if op.trans_a and not op.trans_b: return "linear_dw"
        if not op.trans_a and not op.trans_b: return "linear_dx"
        return "linear"
    if isinstance(op, Stream2COp): return "attention" if op.is_standard_softmax else "streaming_fold"
    if isinstance(op, RowFoldOp):
        if op.is_bwd: return "rms_norm_bwd"
        if op.is_welford: return "welford"
        if op.is_euclidean_norm: return "rms_norm"
        if ok := op.order_kind: return ok.value
        return "streaming_row_fold"
    if isinstance(op, ScanOp):
        if op.is_single_step: return "recurrent_carry"
        return "c2_matrix_scan" if op.is_matrix_scan else ("c2_scalar" if op.gain_rank == 0 else "c2_diag")
    if isinstance(op, FrameCastOp): return "rope" if op.is_rope else "repr_convert"
    if isinstance(op, IndexMapOp): return op.kind
    if isinstance(op, TransferOp): return "transfer"
    return op.kind.value


__all__ = [
    "AFFINE_SCAN_COMBINE_IR", "ALG_C0_COMM", "ALG_C1_LIFTED", "ALG_C2_INTERVAL", "ALG_NONE",
    "AlgebraicOp", "BUILTIN_COMBINE_IRS", "ContractOp", "FrameCastOp", "GUMBEL_MAX_COMBINE_IR",
    "IndexMapOp", "LINEAR_SUM_OPS", "MATRIX_SCAN_COMBINE_IR", "MAX_COMBINE_IR", "MIN_COMBINE_IR",
    "monoid_of_combine", "MonoidAlgebraProps", "MonoidOp", "MonoidCombineIR", "MonoidKind", "ONLINE_LSE_COMBINE_IR",
    "ONLINE_SOFTMAX_COMBINE_IR", "OVERWRITE_COMBINE_IR", "PURE_MONOIDS", "PointwiseOp", "PureMonoid", "REGISTRY",
    "RED_AFFINE_SCAN_F32", "RED_GUMBEL_MAX_F32", "RED_MATRIX_SCAN_F32", "RED_MAX_BF16",
    "RED_MAX_F16", "RED_MAX_F32", "RED_MIN_BF16", "RED_MIN_F16", "RED_MIN_F32", "RED_NONE",
    "RED_ONLINE_LSE_F32", "RED_ONLINE_SOFTMAX_F32", "RED_SUM_BF16", "RED_SUM_F16", "RED_SUM_F32",
    "RED_SUM_HAD_I6", "RED_SUM_HAD_I8", "RED_SUM_I32", "RED_SUM_I64", "RED_WELFORD_F32",
    "RMS_SQ_SUM_COMBINE_IR", "RowFoldOp", "SCALAR_BINARY_OPS", "SUM_COMBINE_IR", "ScalarBinary",
    "ScalarBinaryOp", "ScalarCmpOp", "ScalarConst", "ScalarExpr", "ScalarSelect", "ScalarUnary",
    "ScalarUnaryOp", "ScalarVar", "ScanOp", "Stream2COp", "TileOp", "TransferOp",
    "WELFORD_COMBINE_IR", "builtin_combine_ir", "classify_monoid_algebra", "complete_tag",
    "eval_scalar_expr", "is_linear_coalescable_sum", "leaf_tag", "monoid_is_euclidean_norm",
    "monoid_of_op", "monoid_order_kind", "red_alg", "red_op", "resolve_wire_op",
    "scalar_expr_diff", "scalar_expr_from_op", "scalar_expr_is_additive",
    "scalar_expr_is_fusible_unary", "scalar_expr_is_linear", "scalar_expr_subst", "scalar_expr_unary_activation",
    "scalar_expr_vars", "tag_interval", "tag_weight", "tile_op_is_rematerializable", "tile_op_label",
]
