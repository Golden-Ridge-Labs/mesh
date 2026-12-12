"""Coefficient layouts and linear maps over independently scaled digit planes."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import prod
from typing import Any

import torch

from .contract_ir import ATOM_STORAGE
from .codec_algebra import lower_expr_to_descriptor


def coefficients(value, channels):
    """Embed i as X**(channels/2) modulo X**channels + 1."""
    real = value.real if value.is_complex() else value
    if channels == 1:
        return (real,)
    zero = torch.zeros_like(real)
    parts = [real] + [zero] * (channels - 1)
    if value.is_complex():
        parts[channels // 2] = value.imag
    return tuple(parts)


def _precision(dtype):
    return torch.finfo(dtype).eps.as_integer_ratio()[1].bit_length()


@dataclass(frozen=True)
class ProductLayout:
    """Kronecker substitution. Each input occupies a different radix position."""

    strides: tuple[tuple[str, int], ...]
    degrees: tuple[tuple[str, tuple[int, ...]], ...]
    width: int

    @classmethod
    def build(cls, graph, nodes, inputs, channels):
        from .algebra import PointwiseOp
        from .phase_algebra import multidegree

        if not inputs or any(graph.values[e].is_weight or not graph.values[e].phase_domain for e in inputs):
            return None
        degrees = {e: tuple(int(e == v) for v in inputs) for e in inputs}
        for nd in nodes:
            if not isinstance(nd.op, PointwiseOp) or nd.op.broadcast_mod or len(nd.outputs) != 1:
                return None
            args = [degrees[e] for e in nd.inputs if e]
            if not args or len(args) != len(nd.op.input_vars):
                return None
            d = multidegree(nd.op.expr, dict(zip(nd.op.input_vars, args)))
            if d is None:
                return None
            degrees[nd.outputs[0]] = d
        strides, span = [], 1
        for e, degree in zip(inputs, map(max, zip(*degrees.values()))):
            strides.append((e, span))
            span *= degree + 1
        # A packed page map can exchange one SIMD group's 64 coefficients.
        if channels > 1 and span > 64:
            return None
        width = max(channels, 1 << (span - 1).bit_length()) if channels > 1 else 1
        return cls(tuple(strides), tuple(degrees.items()), width)

    def encode(self, name, t, dtype):
        parts = (t.real, t.imag) if self.width > 1 and t.is_complex() else (t.real,)
        frac, exp = torch.frexp(torch.stack(parts, -1))
        data = frac.new_zeros((*(t.shape or (1,)), self.width), dtype=dtype)
        data[..., 0] = frac[..., 0]
        if len(parts) > 1:
            data[..., dict(self.strides)[name]] = frac[..., 1]
        return data.flatten(-2), exp

    def decode(self, name, coords, scales, out):
        from itertools import product

        degrees = dict(self.degrees)[name]
        out.zero_()
        for powers in product(*(range(d + 1 if self.width > 1 else 1) for d in degrees)):
            index, exp = 0, 0
            for (source, stride), d, p in zip(self.strides, degrees, powers):
                index += stride * p
                shifts = scales[source]
                exp = exp + (d - p) * shifts[..., 0]
                if p:
                    exp = exp + p * shifts[..., 1]
            v = coords[..., index].reshape(out.shape).to(out.real.dtype)
            phase = sum(powers) % 4
            term = rescale(v, exp)
            (out.imag if phase % 2 else out.real).add_(term, alpha=-1 if phase >= 2 else 1)
        return out


def rescale(value, scale):
    upper = scale.clamp_min(0) // 2
    return torch.ldexp(torch.ldexp(value, upper), scale - upper)


@dataclass(frozen=True)
class PhasePort:
    state: Any
    channels: int
    sources: tuple[str, ...]
    digits: int
    contracted: bool
    broadcasts: tuple[tuple[str, tuple[int, ...]], ...]
    product_layout: ProductLayout | None = None

    @property
    def mg_dtype(self):
        return ATOM_STORAGE[self.state.tensor_atom].mg_dtype

    @property
    def dtype(self):
        from .solved_graph_executor import edge_torch_dtype

        return edge_torch_dtype(self.state)

    @property
    def rows(self):
        return len(self.sources) * self.digits * (2 if self.contracted and self.channels > 1 else 1) or 1

    def physical(self, value):
        shape = dict(self.broadcasts).get(value.name, value.shape) or (1,)
        shape = (*shape[:-1], shape[-1] * self.channels)
        if self.rows > 1 and (not value.is_weight or value.name in self.sources):
            shape = (self.rows, *shape)
        atom = self.state.codec
        return replace(
            value,
            shape=shape,
            nbytes=prod(shape) * self.dtype.itemsize,
            mg_dtype=self.mg_dtype,
            source_dtype=None,
            mixed_domain=None,
            codec_expr=atom,
            codec_descriptor=lower_expr_to_descriptor(atom),
        )

    def weight(self, value):
        return torch.stack(coefficients(value, self.channels), -1).reshape(*value.shape[:-1], -1)

    def encode(self, value):
        return self.weight(value).to(self.dtype)

    def bind(self, ports, fixed_scales):
        if self.product_layout:
            data, scales = [], []
            for v, t in ports:
                payload, shift = self.product_layout.encode(v.name, t, self.dtype)
                data.append(payload)
                scales.append((v.name, shift))
            return tuple(data), PhaseReadout(self, tuple(scales))
        if not self.sources:
            return tuple(self.encode(t) if v.phase_domain else t for v, t in ports), PhaseReadout(self, ())
        args, scales = [], dict(fixed_scales)
        for v, t in ports:
            data, scales[v.name] = self.digits_for(v.name, t)
            args.append(data)
        return tuple(args), PhaseReadout(self, tuple(scales[n] for n in self.sources))

    def digits_for(self, name, t):
        planes = self.rows // len(self.sources)
        if self.broadcasts:
            t = t.expand(dict(self.broadcasts).get(name, t.shape))
        slot = self.sources.index(name)
        coords = torch.stack(coefficients(t, self.channels), -1)
        if t.ndim == 0:
            coords = coords.unsqueeze(0)
        frac, exp = torch.frexp(coords)
        if self.contracted:
            # A K reduction commutes with a row scale, never a different scale per K.
            shifts = exp
            peak = coords.abs().amax(dim=-2, keepdim=True)
            exp = torch.frexp(peak)[1]
            frac = torch.ldexp(frac, (shifts - exp).clamp_max(0))
        packed = coords.new_zeros((self.rows, *coords.shape), dtype=self.dtype)
        for j in range(self.digits):
            digit = frac.to(self.dtype)
            row = slot * planes + j
            if self.contracted and self.channels > 1:
                packed[row, ..., 0] = digit[..., 0]
                packed[row + self.digits, ..., self.channels // 2] = digit[..., self.channels // 2]
            else:
                packed[row] = digit
            if j + 1 < self.digits:
                frac = (frac - digit.to(frac.dtype)) * (1 << _precision(self.dtype))
        flat = packed.flatten(-2)
        return (flat[0] if self.rows == 1 else flat), exp


@dataclass(frozen=True)
class PhaseReadout:
    port: PhasePort
    scales: tuple

    def decode(self, storage, logical):
        port = self.port
        out = storage.new_empty(logical.shape, dtype=logical.source_dtype)
        coords = storage.reshape(port.rows, *(logical.shape or (1,)), port.channels)
        if port.product_layout:
            return port.product_layout.decode(logical.name, coords[0], dict(self.scales), out)
        if self.scales:
            digits = port.digits
            terms = coords.to(out.real.dtype).unflatten(0, (-1, digits))
            value = terms[:, -1]
            for j in reversed(range(digits - 1)):
                value = terms[:, j] + value * (2 ** -_precision(port.dtype))
            scale = torch.stack(self.scales)
            if port.contracted and port.channels > 1:
                scale = scale[..., (0, port.channels // 2)].movedim(-1, 1).flatten(0, 1).unsqueeze(-1)
            # Avoid materializing 2**emax when the scaled result is finite.
            coords = rescale(value, scale).sum(0)
        else:
            coords = coords[0]
        out.real.copy_(coords[..., 0].reshape(logical.shape))
        if port.channels == 1:
            out.imag.zero_()
        else:
            out.imag.copy_(coords[..., port.channels // 2].reshape(logical.shape))
        return out


def phase_ports(graph, channels, states):
    from .algebra import ContractOp, PointwiseOp, scalar_expr_is_linear

    nodes = tuple(n for n in graph.nodes if not n.attrs.is_graph_output)
    produced = {e for n in nodes for e in n.outputs}
    factors = {n.inputs[1] for n in nodes if isinstance(n.op, ContractOp)}
    inputs = tuple(
        dict.fromkeys(e for n in nodes for e in n.inputs if e and e not in produced and e not in factors)
    )
    broadcasts = {
        n.inputs[1]: graph.values[n.outputs[0]].shape
        for n in nodes
        if isinstance(n.op, PointwiseOp) and n.op.broadcast_mod
    }
    contracted = bool(factors)
    separable = all(
        (
            isinstance(n.op, PointwiseOp)
            and scalar_expr_is_linear(n.op.expr)
            and (not n.op.broadcast_mod or n.inputs[1] in inputs)
        )
        or (isinstance(n.op, ContractOp) and graph.values[n.inputs[1]].is_weight)
        for n in nodes
    ) and all(graph.values[e].phase_domain for e in inputs)
    layout = None if separable else ProductLayout.build(graph, nodes, inputs, channels)
    for state in states:
        port = PhasePort(state, layout.width if layout else channels, (), 1, contracted, (), layout)
        if separable and inputs:
            bits = max(graph.values[e].phase_domain.precision for e in inputs)
            p = _precision(port.dtype)
            port = replace(port, sources=inputs, digits=(bits + p - 1) // p, broadcasts=tuple(broadcasts.items()))
        yield port
