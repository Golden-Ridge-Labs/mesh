"""Block floating point on exact integer lanes in units of 2**unit.

A lane contains a sign, an unsigned exponent delta from the block scale
and an explicit magnitude. No special values or implicit leading bit.
"""
from __future__ import annotations

import ctypes as ct
import math
from array import array
from fractions import Fraction
from functools import lru_cache
from operator import index
from dataclasses import dataclass
from decimal import Decimal, localcontext
from struct import Struct

import torch

from .native_frontier import allocate_costs, binary_source, _kernel

_HEADER = Struct("<BBqQ")


@dataclass(frozen=True, order=True)
class BinaryFormat:
    log_width: int
    exponent_bits: int

    def __post_init__(self):
        if not 1 <= self.log_width <= 64 or not 0 <= self.exponent_bits <= min(255, self.width - 2):
            raise ValueError((self.log_width, self.exponent_bits))

    @property
    def width(self):
        return 1 << self.log_width

    @property
    def precision(self):
        return self.width - 1 - self.exponent_bits

    def nbytes(self, count):
        return _HEADER.size + (count * self.width + 7) // 8

    def layout(self, peak):
        p = self.precision
        scale = max(0, peak.bit_length() - p)
        if _round(peak, scale).bit_length() > p:
            scale += 1
        floor = max(0, scale - ((1 << self.exponent_bits) - 1))
        return scale, floor


def _round(x, shift):
    if not shift:
        return x
    q = x >> shift
    half = 1 << (shift - 1)
    r = x - (q << shift)
    return q + (r > half or (r == half and q & 1))


@dataclass(frozen=True)
class TileStats:
    count: int
    peak: int
    energy: int
    bins: tuple[tuple[int, ...], ...]

    @classmethod
    def collect(cls, block):
        bins, peak, energy = {}, 0, 0
        for x in block:
            if not x:
                continue
            m = abs(x)
            peak = max(peak, m)
            energy += m*m
            key = m.bit_length(), (m & -m).bit_length()-1
            n, a, b = bins.get(key, (0, 0, 0))
            bins[key] = n+1, a+m, b+m*m
        return cls(len(block), peak, energy, tuple(k+v for k,v in bins.items()))

    def price(self, fmt):
        scale, floor = fmt.layout(self.peak)
        bound = mean = 0
        for h, t, n, a, b in self.bins:
            s = max(floor, h-fmt.precision)
            if s <= t:
                continue
            if s >= h:
                e = b if s > h else b + (n << (2*h)) - (a << (h+1))
                mean += e
                bound += e
            else:
                # Odd residues modulo 2**(s-t). Only the midpoint remains at s-t=1.
                d = 1 << (s-t-1)
                bound += (n*max(1, d-1)**2) << (2*t)
                mean += (n*max(1, (d*d-1)//3)) << (2*t)
        return BlockChoice(fmt, scale, floor, fmt.nbytes(self.count), bound, mean)


@dataclass(frozen=True)
class BlockChoice:
    fmt: BinaryFormat
    scale: int
    floor: int
    nbytes: int
    sse_bound: int
    uniform_odd_sse: int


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
class BinaryPlan:
    choices: tuple[BlockChoice, ...]
    unit: int
    minimum_rate_proven: bool
    blocks: tuple[tuple[int, ...], ...]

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
        groups, lanes, src = array("I"), array("I"), bytearray()
        if self.nbytes >= 1 << 32 or any(c.fmt.width >= 1 << 32 for c in self.choices):
            raise OverflowError("Symbolic layout exceeds native page addressing")
        dst = bytearray(self.nbytes)
        pos = 0
        for c, block in zip(self.choices, self.blocks, strict=True):
            w, eb = c.fmt.width, c.fmt.exponent_bits
            _HEADER.pack_into(dst, pos, c.fmt.log_width, eb, self.unit+c.scale, len(block))
            step = max(1, 8//w)
            for i, x in enumerate(block):
                if i % step == 0:
                    groups.extend((pos+_HEADER.size+i*w//8, len(lanes)//5, w, eb, c.scale,
                                   c.floor, min(step, len(block)-i)))
                mag = abs(x)
                bits = mag.bit_length()
                n = max(1, (bits+7)//8)
                lanes.extend((len(src), n, bits, int(x < 0), max(0, (mag & -mag).bit_length()-1)))
                src.extend(mag.to_bytes(n, "little"))
            pos += c.nbytes
        return _pack(groups, lanes, src, dst, device)


def _pack(groups, lanes, src, dst, device):
    buffers = [memoryview(x).cast("B") for x in (groups, lanes, src, dst)]
    count = len(groups)//7
    ptrs = [ct.addressof(ct.c_ubyte.from_buffer(b)) for b in buffers]
    if device == "cpu":
        _kernel().mesh_binary_pack(*ptrs, count)
    else:
        pipeline = _pipeline(device, "binary_pack")
        enc = device.new_command_encoder()
        enc.set_pipeline(pipeline)
        pages = [device.alloc_buffer(len(b)) for b in buffers]
        for i, page in enumerate(pages):
            ct.memmove(page.ptr, ptrs[i], len(buffers[i]))
            enc.set_buffer(page, 0, i)
        enc.set_bytes(count.to_bytes(4, "little"), 4)
        enc.dispatch(((count+255)//256,1,1), (256,1,1))
        enc.commit_and_wait()
        ct.memmove(ptrs[-1], pages[-1].ptr, len(dst))
    return torch.frombuffer(dst, dtype=torch.uint8)


@lru_cache(maxsize=4)
def _pipeline(device, name):
    from .metal_solved_exec import MetalPipeline
    with device._rt.autorelease_pool():
        handle = _kernel().mesh_binary_pipeline(device.device_handle, binary_source().read_bytes(), name.encode())
        if not handle:
            raise RuntimeError("Metal binary encoder compilation failed")
        return MetalPipeline(handle, name, device._rt.u(handle, b"maxTotalThreadsPerThreadgroup"),
                             device._rt.u(handle, b"threadExecutionWidth"))


@dataclass(frozen=True)
class BinaryTable:
    formats: tuple[BinaryFormat, ...]
    snr_db: int | float

    @classmethod
    def compile(cls, formats, *, snr_db):
        if math.isnan(snr_db) or snr_db < 0:
            raise ValueError("Expected a nonnegative SNR")
        return cls(tuple(sorted(set(formats))), snr_db)

    def frontier(self, stats):
        last = None
        for fmt in self.formats:
            c = stats.price(fmt)
            if last is None or c.sse_bound < last:
                yield c
                last = c.sse_bound
                if not last:
                    return

    def compile_activation(self, *, block_size):
        return ActivationTable.build(self, block_size)

    def solve(self, blocks, *, unit, byte_cap):
        """A single tensor-wide SNR constraint lets blocks exchange error."""
        blocks = tuple(tuple(map(index, b)) for b in blocks)
        if not blocks or not all(blocks):
            raise ValueError("Expected nonempty blocks")
        stats = tuple(map(TileStats.collect, blocks))
        limit = _cap(sum(t.energy for t in stats), self.snr_db)
        fronts = [tuple(c for c in self.frontier(t) if c.sse_bound <= limit) for t in stats]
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
        return BinaryPlan(chosen, unit, size <= 2**53 and size == sum(c.nbytes for c in lo), blocks)


def unpack_binary(payload, *, unit):
    raw = memoryview(payload.detach().cpu().contiguous().numpy()).cast("B")
    pos = 0
    while pos < len(raw):
        log_width, eb, scale, count = _HEADER.unpack_from(raw, pos)
        fmt = BinaryFormat(log_width, eb)
        end = pos + fmt.nbytes(count)
        if end > len(raw):
            raise ValueError("Truncated binary tile")
        pos += _HEADER.size
        block = []
        for i in range(count):
            bit = i * fmt.width
            word = int.from_bytes(raw[pos + bit//8:pos + (bit + fmt.width + 7)//8], "little")
            word = (word >> (bit % 8)) & ((1 << fmt.width) - 1)
            delta = (word >> fmt.precision) & ((1 << eb) - 1)
            mag = word & ((1 << fmt.precision) - 1)
            x = mag << (scale - unit - delta)
            block.append(-x if word >> (fmt.width - 1) else x)
        yield tuple(block)
        pos = end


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
        entries = bytearray()
        maximum = 0
        for bucket in range(33):
            bound = math.inf if db == math.inf else 1 + math.ceil((bucket + db/(10*math.log10(2))) / 2)
            fmt = next((f for f in policy.formats if f.precision >= bound), None)
            if bucket <= (n-1).bit_length() and fmt:
                maximum = max(maximum, fmt.width)
            entries.extend((fmt.log_width, fmt.exponent_bits) if fmt else (255, 0))
        def covers(fmt, lane, span):
            p = fmt.precision
            return p >= lane and p + (1 << fmt.exponent_bits) - 1 >= span
        worst = entries[2*(n-1).bit_length()]
        for lane in range(25):
            for span in range(278):
                fmt = next((f for f in policy.formats if covers(f, lane, span)), None)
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
        capacity = blocks * (_HEADER.size+1) + (n*self.maximum+7)//8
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
