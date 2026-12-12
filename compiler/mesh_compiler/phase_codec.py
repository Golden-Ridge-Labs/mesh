"""Dense coefficient port shared by the legacy graph ABI and its executors."""
from dataclasses import dataclass, replace
from math import prod

from .abi_schema import MG_DTYPE_F32
from .codec_algebra import ATOM_FP32, CodecAtom, lower_expr_to_descriptor
from .codec_types import ExecCodomain


@dataclass(frozen=True)
class CoordinateABI:
    codec: CodecAtom
    storage: ExecCodomain
    mg_dtype: int


DENSE_GRAPH_COORDINATE = CoordinateABI(ATOM_FP32, ExecCodomain.F32, MG_DTYPE_F32)


@dataclass(frozen=True)
class PhasePort:
    coordinate: CoordinateABI
    channels: int

    def physical(self, value):
        shape = (*value.shape[:-1], value.shape[-1]*self.channels)
        atom = self.coordinate.codec
        return replace(value, shape=shape, nbytes=prod(shape)*int(atom.bpe)//8,
                       mg_dtype=self.coordinate.mg_dtype, source_dtype=None, mixed_domain=None,
                       codec_expr=atom, codec_descriptor=lower_expr_to_descriptor(atom))

    def encode(self, value):
        from .solved_graph_executor import codomain_to_torch_dtype
        dtype = codomain_to_torch_dtype(self.coordinate.storage)
        real = value.real if value.is_complex() else value
        if self.channels == 1:
            return real.to(dtype).contiguous()
        coords = real.new_zeros((*value.shape, self.channels), dtype=dtype)
        coords[..., 0].copy_(real)
        if value.is_complex():
            coords[..., self.channels//2].copy_(value.imag)
        return coords.flatten(-2)

    def decode(self, storage, logical):
        out = storage.new_empty(logical.shape, dtype=logical.phase_dtype)
        coords = storage.reshape(*logical.shape, self.channels)
        out.real.copy_(coords[..., 0])
        if self.channels == 1:
            out.imag.zero_()
        else:
            out.imag.copy_(coords[..., self.channels//2])
        return out
