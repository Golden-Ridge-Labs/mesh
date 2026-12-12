# docs/checklists/09-purge-fp64-reference-dtype-and-autobisect.md#r3-dyadic-refinement
from __future__ import annotations

from .operation_types import IndexMapKind, ScalarBinaryOp, ScalarCmpOp, ScalarUnaryOp

import ctypes
import math
import os
import operator
import random
import subprocess
import tempfile
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import torch

U = 1 << 50


@cache
def _kernels():
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / "dyadic.so"
        src = Path(__file__).parent / "csrc/dyadic.cpp"
        subprocess.run([os.getenv("CXX", "c++"), "-std=c++17", "-O3", "-shared", "-fPIC",
                        str(src), "-o", str(lib)], check=True)
        kernels = ctypes.CDLL(str(lib))
        for name, pointers, sizes in (("contract", 3, 3), ("multiply", 3, 1), ("sigmoid", 2, 1)):
            fn = getattr(kernels, name)
            fn.argtypes = [ctypes.c_void_p] * pointers + [ctypes.c_size_t] * sizes
            fn.restype = ctypes.c_int
        return kernels


def _run(name, shape, *args, dims=()):
    if any(a.dtype != torch.int64 or a.device.type != "cpu" for a in args):
        raise TypeError("native dyadic kernels require CPU integer carriers")
    inputs = [a.contiguous() for a in args]
    out = torch.empty(shape, dtype=torch.int64, device="cpu")
    rc = getattr(_kernels(), name)(*(ctypes.c_void_p(a.data_ptr()) for a in (*inputs, out)),
                                   *(dims or (out.numel(),)))
    if rc == 1:
        raise OverflowError(name)
    return out, int(rc == 2)


def _max(a):
    return max(-int(a.min()), int(a.max()))


def _check(n):
    if n >= 1 << 63:
        raise OverflowError("dyadic carrier")


def digits(t, bits=50):
    if t.dtype == torch.float32:
        scaled = t.detach().cpu() * (1 << bits)
        if not torch.all(scaled.abs() < 2**63):
            raise OverflowError("wire exponent")
        return scaled.round().to(torch.int64)
    if t.dtype != torch.bfloat16:
        raise TypeError(f"expected FP32 or BF16 wire, got {t.dtype}")
    raw = t.detach().cpu().contiguous().view(torch.int16).to(torch.int64)
    exp = (raw >> 7) & 255
    if torch.any(exp == 255):
        raise ArithmeticError("nonfinite wire value")
    sig = (raw & 127) + 128 * (exp != 0)
    shift = exp.clamp_min(1) - 134 + bits
    if torch.any(shift > 54):
        raise OverflowError("wire exponent")
    q = (sig << shift.clamp_min(0)) >> (-shift).clamp_min(0)
    if torch.any((q << (-shift).clamp_min(0)) != (sig << shift.clamp_min(0))):
        raise ArithmeticError("inexact wire conversion")
    return torch.where(raw < 0, -q, q)


def _energy(a):
    # Gram trace of signed radix limbs, including all cross terms. Each
    # partial inner product is bounded by 2^20 elements times 2^40.
    total = 0
    flat = a.ravel()
    for start in range(0, flat.numel(), 1 << 20):
        v = torch.abs(flat[start:start + (1 << 20)])
        limbs = [(v >> j) & 1048575 for j in range(0, _max(v).bit_length(), 20)]
        for i, limb in enumerate(limbs):
            for j in range(i + 1):
                total += int((limb * limbs[j]).sum()) << (20 * (i + j) + int(i != j))
    return total


def measure(actual, target, radius=0):
    if actual.shape != target.shape:
        raise ValueError((actual.shape, target.shape))
    _check(_max(actual) + _max(target))
    signal, residual = _energy(target), _energy(actual - target)
    if not signal and (residual or radius):
        raise ArithmeticError("relative error undefined for zero signal")
    mse = residual / signal if signal else 0.0
    # Directed integer rounding at 96 fractional bits. B bounds the norm
    # in witness units; reverse triangle gives the true-signal denominator.
    def upper(energy):
        if not energy:
            return 0
        return math.isqrt((energy << 192) // signal) + 1

    d, b = upper(residual), upper(target.numel() * radius**2)
    if b >= 1 << 96:
        raise ArithmeticError("refinement cannot separate signal from zero")
    bound = math.nextafter((d + b) / ((1 << 96) - b), math.inf) if d + b else 0.0
    return dict(distortion_mse=mse, snr_db=-10 * math.log10(mse) if mse else None,
                delta=math.sqrt(mse), refinement_rel_bound=math.nextafter(b / (1 << 96), math.inf) if b else 0.0,
                certified_rel_rmse_bound=bound, coordinates=target.numel())


@dataclass
class Ball:
    q: torch.Tensor
    r: int = 0

    def __add__(self, other):
        _check(_max(self.q) + _max(other.q))
        return Ball(self.q + other.q, self.r + other.r)

    def __sub__(self, other):
        return self + Ball(-other.q, other.r)

    def product_radius(self, other, k):
        cross = self.r * _max(other.q) + other.r * (_max(self.q) + self.r)
        return (k * cross + U - 1) // U

    def __mul__(self, other):
        a, b = torch.broadcast_tensors(self.q, other.q)
        return Ball(_run("multiply", a.shape, a, b)[0], 1 + self.product_radius(other, 1))

    def contract(self, other, op):
        a = self.q.T if op.trans_a else self.q
        b = other.q if op.trans_b else other.q.T
        m, k = a.shape
        n, kb = b.shape
        if k != kb or k * _max(a) * _max(b) >= 1 << 127:
            raise ArithmeticError("invalid contraction extent or accumulator range")
        if (not self.r and not _max(a)) or (not other.r and not _max(b)):
            return Ball(a.new_zeros((m, n)))
        q, lost = _run("contract", (m, n), a, b, dims=(m, n, k))
        return Ball(q, lost + self.product_radius(other, k))

    def sigmoid(self):
        # Taylor tail <= (5/8)^17/17! < 1 ulp, Horner error < 3 ulps.
        # Six squarings on [0,1] amplify by <=64 and add <=63 ulps.
        return Ball(_run("sigmoid", self.q.shape, self.q)[0], 320 + (self.r + 3)//4)

    def rms(self, eps):
        p, d = eps.as_integer_ratio()
        k = self.q.shape[1]

        def scale(energy):
            return math.isqrt((k*d*U**4) // (d*energy + k*p*U**2))

        scales, radius = [], 1
        for row in self.q:
            energy = _energy(row)
            center = scale(energy)
            scales.append(center)
            if self.r:
                # |<q, error>| <= r sqrt(k E). The inverse scale decreases
                # with energy. Include one lattice unit for the floor at each end.
                cross = 2 * self.r * (math.isqrt(k * energy) + 1)
                low = max(0, energy - cross)
                high = energy + cross + k * self.r**2
                radius = max(radius, scale(low) + 1 - center, center - scale(high))
        return self * Ball(torch.tensor(scales, dtype=torch.int64)[:, None], radius)

    def hadamard(self):
        from .codec_algebra import RAD_FWHT64_BASIS
        mask = int(RAD_FWHT64_BASIS.rad_sign_mask)
        _check(64 * _max(self.q))
        v = self.q.reshape(-1, 64) * torch.tensor([1-2*((mask >> i)&1) for i in range(64)])
        for h in (1, 2, 4, 8, 16, 32):
            a, b = v.reshape(-1, 2, h).transpose(1, 0)
            v = torch.stack((a+b, a-b), dim=1)
        return Ball(v.reshape(self.q.shape) >> 3, 8*self.r + 1)


def _const(v):
    return Ball(torch.asarray(round(v*U), dtype=torch.int64), int(v*U != round(v*U)))


def _scalar(e, env):
    from . import algebra as alg
    if isinstance(e, alg.ScalarVar):
        return env[e.name]
    if isinstance(e, alg.ScalarConst):
        return _const(e.value)
    if isinstance(e, alg.ScalarSelect):
        a, b = _scalar(e.lhs, env), _scalar(e.rhs, env)
        _check(_max(a.q) + _max(b.q))
        if torch.any(torch.abs(a.q-b.q) <= a.r+b.r):
            raise ArithmeticError("unresolved scalar predicate")
        t, f = _scalar(e.t_val, env), _scalar(e.f_val, env)
        cmp = {ScalarCmpOp.GT: torch.greater, ScalarCmpOp.LT: torch.less}[e.cmp_op]
        return Ball(torch.where(cmp(a.q, b.q), t.q, f.q), max(t.r, f.r))
    if isinstance(e, alg.ScalarBinary):
        fn = {ScalarBinaryOp.MUL: operator.mul, ScalarBinaryOp.ADD: operator.add, ScalarBinaryOp.SUB: operator.sub}[e.op]
        return fn(_scalar(e.a, env), _scalar(e.b, env))
    x = _scalar(e.x, env)
    if e.op == ScalarUnaryOp.SILU:
        return x * x.sigmoid()
    if e.op == ScalarUnaryOp.SIGMOID:
        return x.sigmoid()
    if e.op == ScalarUnaryOp.RELU:
        return Ball(x.q.clamp_min(0), x.r)
    if e.op == ScalarUnaryOp.GELU:
        return x * (_const(1.5957691216057308) * (x + _const(0.044715)*x*x*x)).sigmoid()
    raise ValueError(e)


def coordinates(m, n):
    if m*n <= 65536:
        return slice(None), slice(None)
    rng = random.Random(0xC0FFEE)
    return tuple(sorted(rng.sample(range(k), min(128, k))) for k in (m, n))


def refine(solved, x, params, names, native_had=False):
    from . import algebra as alg
    graph, _ = solved.recover_source()
    tensors = {"x": x, **params}
    rows = cols = slice(None)
    if len(graph.nodes) == 1 and isinstance(graph.nodes[0].op, alg.ContractOp):
        a, b = graph.nodes[0].inputs
        rows, cols = coordinates(x.shape[0], params[b].shape[0])
        tensors[a], tensors[b] = x[rows], params[b][cols]
    values = execute_dyadic(graph, tensors)
    return {name: (values[name].hadamard() if native_had and i else values[name], rows, cols)
            for i, name in enumerate(names)}


def execute_dyadic(graph, tensors):
    from . import algebra as alg
    values = {k: Ball(digits(v), int(v.dtype == torch.float32 and bool(v.any()))) for k, v in tensors.items()}
    for node in graph.nodes:
        op = node.op
        args = [values[k] for k in node.inputs if k is not None]
        a = args[0]
        if isinstance(op, alg.ContractOp):
            y = a.contract(args[1], op)
        elif isinstance(op, alg.PointwiseOp):
            y = _scalar(op.expr, dict(zip(("dy", "x", "y") if op.is_bwd else ("x", "y"), args)))
        elif isinstance(op, alg.RowFoldOp):
            y = a.rms(node.f[0]) * args[1]
        elif isinstance(op, alg.IndexMapOp) and op.kind == IndexMapKind.TRANSPOSE:
            y = Ball(a.q.T, a.r)
        elif isinstance(op, alg.IndexMapOp) and op.kind == IndexMapKind.SLICE:
            start = node.attrs.slice_offset
            width = graph.values[node.outputs[0]].shape[1]
            y = Ball(a.q[:, start:start+width], a.r)
        elif isinstance(op, alg.FrameCastOp):
            # docs/checklists/09-purge-fp64-reference-dtype-and-autobisect.md#r3-dyadic-refinement
            y = a
        else:
            raise ValueError(op)
        out, = node.outputs
        values[out] = y
    return values


def compare(t, witness):
    target, rows, cols = witness
    score = measure(digits(t.detach().cpu()[rows][:, cols]), target.q, target.r + int(t.dtype == torch.float32 and bool(t.any())))
    return dict(score, scope="full" if isinstance(rows, slice) else "sampled_cartesian",
                output_elements=t.numel())
