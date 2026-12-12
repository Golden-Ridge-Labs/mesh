"""Functional calculus on R[X]/(X**n+1) in conjugate pairs of odd roots."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math

from .algebra import (
    ScalarBinary,
    ScalarConst,
    ScalarExpr,
    ScalarSelect,
    ScalarUnary,
    ScalarVar,
    scalar_expr_op_counts,
)
from .operation_types import ScalarBinaryOp as B, ScalarUnaryOp as U


def multidegree(expr, env):
    """Degree in each input of a multihomogeneous polynomial, or None."""
    if isinstance(expr, ScalarVar):
        return env[expr.name]
    if isinstance(expr, ScalarConst):
        return (0,) * len(next(iter(env.values())))
    if isinstance(expr, ScalarUnary) and expr.op == U.NEG:
        return multidegree(expr.x, env)
    if isinstance(expr, ScalarBinary):
        a, b = multidegree(expr.a, env), multidegree(expr.b, env)
        if a is None or b is None:
            return None
        if expr.op in (B.ADD, B.SUB) and a == b:
            return a
        if expr.op == B.MUL:
            return tuple(i + j for i, j in zip(a, b))
        if (
            expr.op == B.POW
            and isinstance(expr.b, ScalarConst)
            and expr.b.value >= 0
            and int(expr.b.value) == expr.b.value
        ):
            return tuple(i * int(expr.b.value) for i in a)
    return None


@dataclass(frozen=True)
class SinCos:
    angle: ScalarExpr


@dataclass(frozen=True)
class Arg:
    real: ScalarExpr
    imag: ScalarExpr


@dataclass(frozen=True)
class PhaseProgram:
    width: int
    instructions: tuple[tuple[str, ScalarExpr | SinCos | Arg], ...]
    outputs: tuple[ScalarExpr, ...]
    preserves_real: bool

    def op_counts(self):
        costs = [
            (0, 2) if isinstance(e, SinCos) else (0, 1) if isinstance(e, Arg) else scalar_expr_op_counts(e)
            for _, e in self.instructions
        ]
        return tuple(sum(axis) / min(2, self.width) for axis in zip(*costs)) or (0, 0)

    def emit(self, inputs, scalar, sincos, angle, gather, choose):
        if self.width == 1:
            return tuple(
                self._evaluate({f"{name}_0": pair[lane] for name, pair in inputs.items()}, scalar, sincos, angle)[
                    0
                ]
                for lane in range(2)
            )
        env = {}
        for name, pair in inputs.items():
            for j in range(self.width):
                env[f"{name}_{j}"] = gather(pair[j % 2], j // 2, self.width // 2)
        values = self._evaluate(env, scalar, sincos, angle)
        return tuple(choose(values[j::2]) for j in range(2))

    def _evaluate(self, env, scalar, sincos, angle):
        for name, expr in self.instructions:
            if isinstance(expr, SinCos):
                env[name + "c"], env[name + "s"] = sincos(scalar(expr.angle, env))
            elif isinstance(expr, Arg):
                env[name] = angle(scalar(expr.imag, env), scalar(expr.real, env))
            else:
                env[name] = scalar(expr, env)
        return tuple(scalar(e, env) for e in self.outputs)


@lru_cache(maxsize=512)
def phase_program(expr: ScalarExpr, width: int) -> PhaseProgram:
    """Evaluate in each conjugate factor and interpolate the real coefficients."""
    steps = []
    preserves_real = True
    zero, one = ScalarConst(0), ScalarConst(1)

    def bind(e):
        name = f"p{len(steps)}"
        steps.append((name, e))
        return ScalarVar(name)

    def binary(op, a, b):
        return bind(ScalarBinary(op, a, b))

    def add(a, b):
        return binary(B.ADD, a, b)

    def sub(a, b):
        return binary(B.SUB, a, b)

    def mul(a, b):
        return binary(B.MUL, a, b)

    def div(a, b):
        return binary(B.DIV, a, b)

    def neg(a):
        return bind(ScalarUnary(U.NEG, a))

    def scale(a, k):
        if k == 0:
            return zero
        if k == 1:
            return a
        return neg(a) if k == -1 else mul(a, ScalarConst(k))

    def dot(terms):
        live = [scale(x, k) for x, k in terms if k]
        while len(live) > 1:
            live = [add(x, y) for x, y in zip(live[::2], live[1::2])] + (live[-1:] if len(live) % 2 else [])
        return live[0] if live else zero

    def unit_root(k):
        k %= 2 * width
        quadrant, rem = divmod(2 * k, width)
        if not rem:
            return ((1, 0), (0, 1), (-1, 0), (0, -1))[quadrant]
        theta = k * math.pi / width
        return math.cos(theta), math.sin(theta)

    def product(a, b, c, d):
        return sub(mul(a, c), mul(b, d)), add(mul(a, d), mul(b, c))

    def quotient(a, b, c, d):
        ac, ad = bind(ScalarUnary(U.ABS, c)), bind(ScalarUnary(U.ABS, d))
        select = lambda x, y: bind(ScalarSelect("ge", ac, ad, x, y))
        h, l = select(c, d), select(d, c)
        ratio = div(l, h)
        den = add(h, mul(l, ratio))
        re = add(select(a, b), mul(select(b, a), ratio))
        im = sub(select(b, neg(a)), mul(select(a, neg(b)), ratio))
        return div(re, den), div(im, den)

    def exp(a, b):
        radius = bind(ScalarUnary(U.EXP, a))
        tag = bind(SinCos(b)).name
        return mul(radius, ScalarVar(tag + "c")), mul(radius, ScalarVar(tag + "s"))

    def log(a, b):
        nonlocal preserves_real
        preserves_real = False
        x, y = bind(ScalarUnary(U.ABS, a)), bind(ScalarUnary(U.ABS, b))
        peak = binary(B.MAX, x, y)
        t = div(binary(B.MIN, x, y), bind(ScalarSelect("eq", peak, zero, one, peak)))
        norm = add(bind(ScalarUnary(U.LOG, peak)), scale(bind(ScalarUnary(U.LOG, add(one, mul(t, t)))), 0.5))
        return norm, bind(Arg(a, b))

    def sigmoid(a, b):
        # Keep the exponential in the closed unit disk.
        pos = lambda x, y: bind(ScalarSelect("ge", a, zero, x, y))
        c, d = exp(neg(bind(ScalarUnary(U.ABS, a))), pos(neg(b), b))
        return quotient(pos(one, c), pos(zero, d), add(one, c), d)

    @lru_cache(None)
    def evaluate(e, k):
        nonlocal preserves_real
        if isinstance(e, ScalarConst):
            return e, zero
        if isinstance(e, ScalarVar):
            return tuple(
                dot((ScalarVar(f"{e.name}_{j}"), unit_root(k * j)[i]) for j in range(width)) for i in (0, 1)
            )
        if isinstance(e, ScalarBinary):
            a, b = evaluate(e.a, k)
            c, d = evaluate(e.b, k)
            if e.op in (B.ADD, B.SUB):
                return binary(e.op, a, c), binary(e.op, b, d)
            if e.op == B.MUL:
                return product(a, b, c, d)
            if e.op == B.DIV:
                return quotient(a, b, c, d)
            if e.op == B.POW:
                if isinstance(e.b, ScalarConst) and int(e.b.value) == e.b.value:
                    n, p, z = abs(int(e.b.value)), (one, zero), (a, b)
                    while n:
                        if n & 1:
                            p = product(*p, *z)
                        n >>= 1
                        if n:
                            z = product(*z, *z)
                    return quotient(one, zero, *p) if e.b.value < 0 else p
                return exp(*product(*log(a, b), c, d))
        if isinstance(e, ScalarUnary):
            a, b = evaluate(e.x, k)
            if e.op == U.NEG:
                return neg(a), neg(b)
            if e.op == U.RECIP:
                return quotient(one, zero, a, b)
            if e.op in (U.LOG, U.LOG2):
                r, t = log(a, b)
                return (r, t) if e.op == U.LOG else (scale(r, 1 / math.log(2)), scale(t, 1 / math.log(2)))
            if e.op in (U.SQRT, U.RSQRT):
                preserves_real = False
                x, y = bind(ScalarUnary(U.ABS, a)), bind(ScalarUnary(U.ABS, b))
                peak = binary(B.MAX, x, y)
                safe = bind(ScalarSelect("eq", peak, zero, one, peak))
                r = div(binary(B.MIN, x, y), safe)
                norm = bind(ScalarUnary(U.SQRT, add(one, mul(r, r))))
                root = mul(
                    bind(ScalarUnary(U.SQRT, peak)), bind(ScalarUnary(U.SQRT, scale(add(norm, div(x, safe)), 0.5)))
                )
                part = div(scale(b, 0.5), bind(ScalarSelect("eq", peak, zero, one, root)))
                re = bind(ScalarSelect("ge", a, zero, root, bind(ScalarUnary(U.ABS, part))))
                im = bind(ScalarSelect("ge", a, zero, part, bind(ScalarSelect("lt", b, zero, neg(root), root))))
                return (re, im) if e.op == U.SQRT else quotient(one, zero, re, im)
            if e.op == U.EXP:
                return exp(a, b)
            if e.op == U.EXP2:
                return exp(scale(a, math.log(2)), scale(b, math.log(2)))
            if e.op == U.SIGMOID:
                return sigmoid(a, b)
            if e.op == U.SILU:
                return product(a, b, *sigmoid(a, b))
            if e.op == U.TANH:
                c, d = sigmoid(scale(a, 2), scale(b, 2))
                return sub(scale(c, 2), one), scale(d, 2)
        raise ValueError(f"Phase expression needs an explicit complex law for {e!r}")

    if width == 1:
        value = evaluate(expr, 0)[0]
        outputs = (value,)
    else:
        roots = range(1, width, 2)
        images = [evaluate(expr, k) for k in roots]
        outputs = tuple(
            dot((pair[i], unit_root(k * j)[i] * 2 / width) for k, pair in zip(roots, images) for i in (0, 1))
            for j in range(width)
        )
    return PhaseProgram(width, tuple(steps), outputs, preserves_real)
