"""Block floating point on exact integer lanes in units of 2**unit.

A lane contains a phase index (one bit for a real sign), an unsigned exponent delta from the block scale
and an explicit magnitude. No special values or implicit leading bit.
"""
from __future__ import annotations

import ctypes as ct
import math
from fractions import Fraction
from functools import lru_cache
from operator import index
from dataclasses import dataclass
from decimal import Decimal, localcontext
from struct import Struct

import torch

from .native_frontier import allocate_costs, binary_source, _kernel

from .tile_codec import (
    BinaryFormat, BlockChoice, PhaseBlock, PhaseRadix, ProductChoice, ProductStats, TileFormat, TileHeader, TileStats,
    pack_command, product_command, unpack_binary, unpack_phases,
)


def _cap(energy, snr_db):
    if snr_db == math.inf or not energy or snr_db > 4 * energy.bit_length():
        return 0
    db = Decimal(str(snr_db))
    if db == int(db) and db >= 0 and int(db) % 10 == 0:
        return energy // 10**(int(db) // 10)
    with localcontext() as ctx:
        ctx.prec = max(40, int(energy.bit_length() * .302) + 32)
        return int(Decimal(energy) * (Decimal(10) ** (-db / 10)))


@dataclass(frozen=True)
class PageProgram:
    """Bound codec commands. Only headers participate in further exact composition."""
    headers: tuple[TileHeader, ...]
    commands: tuple

    def product(self, rhs):
        outputs = tuple(a.fmt.product(b.fmt) for a,b in zip(self.headers,rhs.headers,strict=True))
        return self._product(rhs, outputs)

    def _product(self, rhs, outputs):
        headers = tuple(a.product(b,fmt) for a,b,fmt in zip(self.headers,rhs.headers,outputs,strict=True))
        op = product_command(self.headers, rhs.headers, headers,
                             self.commands[-1][1][-1], rhs.commands[-1][1][-1])
        commands = {id(cmd): cmd for cmd in (*self.commands, *rhs.commands, op)}
        return PageProgram(headers, tuple(commands.values()))

    def lower(self, *, device):
        return _dispatch(self.commands, device)


@dataclass(frozen=True)
class BinaryPlan:
    choices: tuple[BlockChoice, ...]
    unit: int
    minimum_rate_proven: bool
    blocks: tuple[PhaseBlock, ...]

    @property
    def nbytes(self):
        return sum(c.nbytes for c in self.choices)

    @property
    def sse_bound(self):
        return sum(c.sse_bound for c in self.choices)

    def rate_report(self, *, source_bits):
        """Squared error in input lattice units. Source bits include source metadata."""
        saved = index(source_bits) - 8*self.nbytes
        mean = sum(c.uniform_odd_sse for c in self.choices)
        count = sum(map(len, self.blocks))
        return dict(bits_saved=saved, sse_bound=self.sse_bound, uniform_odd_sse=mean,
                    uniform_odd_mse=Fraction(mean, count), squared_unit_exponent=2*self.unit,
                    uniform_odd_sse_per_saved_bit=Fraction(mean, saved) if saved > 0 else None)

    def lower(self, *, device):
        return self.bind().lower(device=device)

    @property
    def headers(self):
        return tuple(TileHeader(c.fmt, b.phase_bits, self.unit+c.scale, len(b))
                     for c,b in zip(self.choices, self.blocks, strict=True))

    def bind(self):
        headers = self.headers
        return PageProgram(headers, (pack_command(headers, self.blocks, self.choices),))


def _allocate(fronts, limit, byte_cap):
    # Outward/inward integer grids bracket the exact optimum. All DP
    # distortion sums stay exact in the native binary64 carrier.
    shift = max(0, limit.bit_length() - 51)
    mask = (1 << shift) - 1
    def solve(bias):
        path = allocate_costs(fronts, lambda c: (c.nbytes, (c.sse_bound + bias) >> shift, c.nbytes),
                              byte_cap, limit >> shift)
        return None if path is None else tuple(f[i] for f, i in zip(fronts, path))
    lo = solve(0)
    if lo is None:
        raise ValueError("No representation certified within the supplied rate and error budgets")
    if sum(c.sse_bound for c in lo) <= limit:
        chosen = lo
    else:
        chosen = solve(mask)
        if chosen is None:
            raise ArithmeticError("Unresolved allocation at the distortion boundary")
    size = sum(c.nbytes for c in chosen)
    if size > byte_cap:
        raise ArithmeticError("Native rate axis exceeded exact integer precision")
    return chosen, size <= 2**53 and size == sum(c.nbytes for c in lo)


@dataclass(frozen=True)
class BinaryProduct:
    operands: tuple[BinaryPlan, ...]
    stages: tuple[tuple[TileFormat, ...], ...]
    nbytes: int
    sse_bound: int
    minimum_rate_proven: bool

    lhs = property(lambda self: self.operands[0])
    rhs = property(lambda self: self.operands[1])
    outputs = property(lambda self: self.stages[-1])

    @property
    def headers(self):
        headers = self.lhs.headers
        for rhs, outputs in zip(self.operands[1:], self.stages, strict=True):
            headers = tuple(a.product(b, fmt) for a,b,fmt in zip(headers, rhs.headers, outputs, strict=True))
        return headers

    def bind(self):
        program = self.lhs.bind()
        for rhs, outputs in zip(self.operands[1:], self.stages, strict=True):
            program = program._product(rhs.bind(), outputs)
        return program

    def lower(self, *, device):
        return self.bind().lower(device=device)


def _dispatch(commands, device):
    enc = None if device == "cpu" else device.new_command_encoder()
    pages = {}
    for step, (name, buffers, count) in enumerate(commands):
        ptrs = [ct.addressof(ct.c_ubyte.from_buffer(b)) for b in buffers]
        if enc is None:
            getattr(_kernel(), "mesh_"+name)(*ptrs, count)
            continue
        enc.set_pipeline(_pipeline(device, name))
        for slot, (ptr, buf) in enumerate(zip(ptrs,buffers)):
            if ptr not in pages:
                size = memoryview(buf).nbytes
                pages[ptr] = device.alloc_buffer(size)
                ct.memmove(pages[ptr].ptr, ptr, size)
            enc.set_buffer(pages[ptr], 0, slot)
        enc.set_bytes(count.to_bytes(4, "little"), 4)
        enc.dispatch(((count+255)//256,1,1), (256,1,1))
        if step+1 < len(commands):
            enc.memory_barrier_buffers()
    dst = commands[-1][1][-1]
    if enc is not None:
        enc.commit_and_wait()
        ct.memmove(ptrs[-1], pages[ptrs[-1]].ptr, len(dst))
    return torch.frombuffer(dst, dtype=torch.uint8)


@lru_cache(maxsize=4)
def _pipeline(device, name):
    from .metal_solved_exec import MetalPipeline
    with device._rt.autorelease_pool():
        handle = _kernel().mesh_binary_pipeline(device.device_handle, binary_source(), name.encode())
        if not handle:
            raise RuntimeError("Metal binary encoder compilation failed")
        return MetalPipeline(handle, name, device._rt.u(handle, b"maxTotalThreadsPerThreadgroup"),
                             device._rt.u(handle, b"threadExecutionWidth"))


@dataclass(frozen=True)
class BinaryTable:
    formats: tuple[TileFormat, ...]
    snr_db: int | float

    @classmethod
    def compile(cls, formats, *, snr_db):
        if math.isnan(snr_db) or snr_db < 0:
            raise ValueError("Expected a nonnegative SNR")
        return cls(tuple(sorted(set(formats), key=lambda f: f.order)), snr_db)

    def product_frontier(self, stats, byte_cap):
        first, *rest = stats.operands
        ambient = first.phase_bits
        front = tuple(ProductChoice.start(c) for c in first.candidates(self.formats) if c.nbytes <= byte_cap)
        for i, (peak, operand) in enumerate(zip(stats.peaks, rest, strict=True)):
            terminal = i+1 == len(rest)
            ambient = max(ambient, operand.phase_bits)
            rights = tuple(operand.candidates(self.formats))
            best = {}
            for left in front:
                for right in rights:
                    if left.nbytes + right.nbytes > byte_cap:
                        break
                    c = left.extend(right, peak, operand, ambient)
                    if c.nbytes > byte_cap:
                        continue
                    key = (None if terminal else c.output, c.nbytes)
                    if key not in best or c.sse_bound < best[key].sse_bound:
                        best[key] = c
                    if terminal and not c.sse_bound:
                        byte_cap = c.nbytes
            front = tuple(best.values())
        return front

    def solve_product(self, lhs, rhs, *, lhs_unit, rhs_unit, byte_cap):
        return self.solve_chain((lhs, rhs), units=(lhs_unit, rhs_unit), byte_cap=byte_cap)

    def solve_chain(self, operands, *, units, byte_cap):
        """Left-associated products. Charge each input and intermediate once."""
        pages = tuple(map(tuple, operands))
        if len(pages) < 2 or not pages[0]:
            raise ValueError("Expected at least two nonempty operands")
        stats = tuple(map(ProductStats.collect, zip(*pages, strict=True)))
        limit = _cap(sum(t.energy for t in stats), self.snr_db)
        fronts = [tuple(c for c in self.product_frontier(t,byte_cap) if c.sse_bound <= limit)
                  for t in stats]
        chosen, proven = _allocate(fronts, limit, byte_cap)
        plans = tuple(BinaryPlan(cs, unit, False, blocks) for cs,unit,blocks in zip(
            zip(*(c.operands for c in chosen), strict=True), units, pages, strict=True))
        stages = tuple(zip(*(c.outputs for c in chosen), strict=True))
        return BinaryProduct(plans, stages, sum(c.nbytes for c in chosen),
                             sum(c.sse_bound for c in chosen), proven)

    def frontier(self, stats):
        last = None
        for c in stats.candidates(self.formats):
            if last is None or c.sse_bound < last:
                yield c
                last = c.sse_bound
                if not last:
                    return

    def compile_activation(self, *, block_size):
        return ActivationTable.build(self, block_size)

    def solve(self, blocks, *, unit, byte_cap):
        """A single tensor-wide SNR constraint lets blocks exchange error."""
        return self.solve_phases(tuple(map(PhaseBlock.real, blocks)), unit=unit, byte_cap=byte_cap)

    def solve_phases(self, blocks, *, unit, byte_cap):
        blocks = tuple(blocks)
        if not blocks or not all(blocks):
            raise ValueError("Expected nonempty blocks")
        stats = tuple(map(TileStats.collect, blocks))
        limit = _cap(sum(t.energy for t in stats), self.snr_db)
        fronts = [tuple(c for c in self.frontier(t) if c.sse_bound <= limit) for t in stats]
        chosen, proven = _allocate(fronts, limit, byte_cap)
        return BinaryPlan(chosen, unit, proven, blocks)


@dataclass(frozen=True)
class ActivationTable:
    """Rate-minimal lookup for the exact-span or bounded-roundoff certificate."""
    block_size: int
    table: bytes
    maximum: int

    @classmethod
    def build(cls, policy, n):
        # h lanes in the highest occupied bin give SSE/signal <= (n/h)*4**(1-p).
        if not 0 < n < 1 << 32:
            raise ValueError("Invalid activation tile length")
        db = policy.snr_db
        formats = tuple(f for f in policy.formats if isinstance(f, BinaryFormat) and f.phase_bits == 1)
        entries = bytearray()
        maximum = 0
        for bucket in range(33):
            bound = math.inf if db == math.inf else 1 + math.ceil((bucket + db/(10*math.log10(2))) / 2)
            fmt = next((f for f in formats if f.precision >= bound), None)
            if bucket <= (n-1).bit_length() and fmt:
                maximum = max(maximum, fmt.width)
            entries.extend((fmt.log_width, fmt.exponent_bits) if fmt else (255, 0))
        def covers(fmt, lane, span):
            p = fmt.precision
            return p >= lane and p + (1 << fmt.exponent_bits) - 1 >= span
        worst = entries[2*(n-1).bit_length()]
        for lane in range(25):
            for span in range(278):
                fmt = next((f for f in formats if covers(f, lane, span)), None)
                if fmt is None and worst == 255:
                    raise ValueError("Format domain lacks coverage for finite binary32")
                if fmt and fmt.log_width <= worst:
                    maximum = max(maximum, fmt.width)
                entries.extend((fmt.log_width, fmt.exponent_bits) if fmt else (255, 0))
        return cls(n, bytes(entries), maximum)

    def encode(self, x, *, device):
        if x.device.type != "cpu" or x.dtype != torch.float32 or not x.numel():
            raise ValueError("Expected nonempty binary32 host input")
        cols = x.shape[-1]
        n, bs = x.numel(), self.block_size
        rows = n // cols
        blocks = rows * ((cols+bs-1)//bs)
        capacity = blocks * (TileHeader.base_size+1) + (n*self.maximum+7)//8
        if max(capacity, 7*n, bs, self.maximum) >= 1 << 32:
            raise OverflowError("Activation page exceeds 32-bit dispatch offsets")
        raw = x.contiguous()
        if device == "cpu":
            dst = torch.empty(capacity, dtype=torch.uint8)
            size = _kernel().mesh_binary_bind(raw.data_ptr(), rows, cols, bs, self.table, dst.data_ptr())
        else:
            src, table, tiles, length, out = (device.alloc_buffer(k)
                for k in (4*n, len(self.table), 24*blocks, 4, capacity))
            ct.memmove(src.ptr, raw.data_ptr(), 4*n)
            ct.memmove(table.ptr, self.table, len(self.table))
            enc = device.new_command_encoder()
            def dispatch(name, buffers, count, args):
                enc.set_pipeline(_pipeline(device, name))
                for slot, buf in enumerate(buffers):
                    enc.set_buffer(buf, 0, slot)
                if args:
                    enc.set_bytes(args, len(buffers))
                enc.dispatch((count, 1, 1), (32, 1, 1))
            dispatch("binary_stats", (src, table, tiles), blocks, Struct("<4I").pack(cols, bs, blocks//rows, 0))
            enc.memory_barrier_buffers()
            dispatch("binary_prefix", (tiles, length), 1, blocks.to_bytes(4, "little"))
            enc.memory_barrier_buffers()
            dispatch("binary_emit", (src, tiles, out), blocks, None)
            enc.commit_and_wait()
            size = ct.c_uint.from_address(length.ptr).value
            dst = torch.empty(size, dtype=torch.uint8)
            if size:
                ct.memmove(dst.data_ptr(), out.ptr, size)
        if not size:
            raise ArithmeticError("Nonfinite binary32 activation")
        return dst[:size]
