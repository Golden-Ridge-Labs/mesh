"""Block floating point on exact integer lanes in units of 2**unit.

A lane contains a phase index (one bit for a real sign), an unsigned exponent delta from the block scale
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


@dataclass(frozen=True)
class PhaseBlock:
    """Each lane is an integer magnitude times X**power, X**(2**(p-1)) = -1."""
    phase_bits: int
    magnitudes: tuple[int, ...]
    powers: tuple[int, ...]

    def __post_init__(self):
        if not 1 <= self.phase_bits <= 255 or len(self.magnitudes) != len(self.powers):
            raise ValueError("Invalid phase domain or lane count")
        if any(index(m)<0 for m in self.magnitudes) or any(not 0<=index(k)<1<<self.phase_bits for k in self.powers):
            raise ValueError("Phase lane outside its declared domain")

    @classmethod
    def real(cls, values):
        x = tuple(map(index, values))
        return cls(1, tuple(map(abs, x)), tuple(int(v<0) for v in x))

    def __len__(self):
        return len(self.magnitudes)

    def sum(self):
        """Reduce monomials in Z[X]/(X**C+1) without materializing C coefficients."""
        c = 1 << (self.phase_bits-1)
        out = {}
        for mag, power in zip(self.magnitudes, self.powers, strict=True):
            t = power % c
            out[t] = out.get(t,0) + (-mag if power & c else mag)
        return {k:v for k,v in out.items() if v}


@dataclass(frozen=True, order=True)
class BinaryFormat:
    log_width: int
    exponent_bits: int
    phase_bits: int

    def __post_init__(self):
        if not (1 <= self.log_width <= 64 and 1 <= self.phase_bits <= 255 and
                0 <= self.exponent_bits <= min(255, self.width - self.phase_bits - 1)):
            raise ValueError((self.log_width, self.exponent_bits, self.phase_bits))

    @property
    def width(self):
        return 1 << self.log_width

    @property
    def precision(self):
        return self.width - self.phase_bits - self.exponent_bits

    def nbytes(self, count):
        return _HEADER.size + (count * self.width + 7) // 8

    def product(self, other):
        phase = max(self.phase_bits, other.phase_bits)
        delta = (1<<self.exponent_bits) + (1<<other.exponent_bits) - 2
        eb = delta.bit_length()
        needed = phase + eb + self.precision + other.precision
        return BinaryFormat(max(3, (needed-1).bit_length()), eb, phase)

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
    phase_bits: int
    required_phase_bits: int

    @classmethod
    def collect(cls, block):
        bins, peak, energy = {}, 0, 0
        support = 0
        for x, power in zip(block.magnitudes, block.powers, strict=True):
            support |= power
            if not x:
                continue
            m = abs(x)
            peak = max(peak, m)
            energy += m*m
            key = m.bit_length(), (m & -m).bit_length()-1
            n, a, b = bins.get(key, (0, 0, 0))
            bins[key] = n+1, a+m, b+m*m
        zeros = (support & -support).bit_length()-1 if support else block.phase_bits
        return cls(len(block), peak, energy, tuple(k+v for k,v in bins.items()),
                   block.phase_bits, max(1, block.phase_bits-zeros))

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
        return BlockChoice(fmt, scale, floor, fmt.nbytes(self.count) + 2*(self.phase_bits>1), bound, mean)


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
        return _dispatch((self._pack(),), device)

    def _pack(self):
        groups, lanes, src = array("I"), array("I"), bytearray()
        if self.nbytes >= 1 << 32 or any(c.fmt.width >= 1 << 32 for c in self.choices):
            raise OverflowError("Symbolic layout exceeds native page addressing")
        dst = bytearray(self.nbytes)
        pos = 0
        for c, block in zip(self.choices, self.blocks, strict=True):
            w, eb = c.fmt.width, c.fmt.exponent_bits
            pb = c.fmt.phase_bits
            ext = block.phase_bits > 1
            _HEADER.pack_into(dst, pos, c.fmt.log_width | (int(ext)<<7), eb, self.unit+c.scale, len(block))
            start = pos + _HEADER.size
            if ext:
                dst[start:start+2] = bytes((block.phase_bits, pb))
                start += 2
            step = max(1, 8//w)
            for i, (mag, phase) in enumerate(zip(block.magnitudes,block.powers,strict=True)):
                if i % step == 0:
                    groups.extend((start+i*w//8, len(lanes)//5, w, eb, c.scale,
                                   c.floor, min(step, len(block)-i), pb))
                phase >>= block.phase_bits-pb
                bits = mag.bit_length()
                n = max(1, (bits+7)//8)
                lanes.extend((len(src), n, bits, phase if pb == 1 else 0, max(0, (mag & -mag).bit_length()-1)))
                src.extend(mag.to_bytes(n, "little"))
                if pb > 1:
                    src.extend(phase.to_bytes((pb+7)//8, "little"))
            pos += c.nbytes
        return "binary_pack", (groups, lanes, src, dst), len(groups)//8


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
class ProductChoice:
    lhs: BlockChoice
    rhs: BlockChoice
    output: BinaryFormat
    nbytes: int
    sse_bound: int


@dataclass(frozen=True)
class BinaryProduct:
    lhs: BinaryPlan
    rhs: BinaryPlan
    outputs: tuple[BinaryFormat, ...]
    nbytes: int
    sse_bound: int
    minimum_rate_proven: bool

    def lower(self, *, device):
        if self.nbytes >= 1 << 32 or any(f.width >= 1 << 29 for f in self.outputs):
            raise OverflowError("Symbolic product exceeds native page addressing")
        left, right = self.lhs._pack(), self.rhs._pack()
        groups, dst = array("I"), bytearray()
        a_pos = b_pos = 0
        for a,b,x,y,fmt in zip(self.lhs.choices,self.rhs.choices,self.lhs.blocks,self.rhs.blocks,self.outputs,strict=True):
            ambient = max(x.phase_bits,y.phase_bits)
            scale = self.lhs.unit + self.rhs.unit + a.scale + b.scale
            dst.extend(_HEADER.pack(fmt.log_width | (128 if ambient>1 else 0), fmt.exponent_bits, scale, len(x)))
            if ambient>1:
                dst.extend((ambient,fmt.phase_bits))
            start = len(dst)
            dst.extend(bytes(len(x)*(fmt.width//8)))
            aa, bb = a.fmt, b.fmt
            desc = (a_pos+_HEADER.size+2*(x.phase_bits>1), b_pos+_HEADER.size+2*(y.phase_bits>1),
                    start, aa.width, bb.width, fmt.width, aa.phase_bits, bb.phase_bits,
                    aa.exponent_bits, bb.exponent_bits, fmt.exponent_bits)
            for i in range(len(x)):
                groups.extend((*desc,i))
            a_pos += a.nbytes
            b_pos += b.nbytes
        product = "binary_product", (groups, left[1][-1], right[1][-1], dst), len(groups)//12
        return _dispatch((left, right, product), device)


def _dispatch(commands, device):
    enc = None if device == "cpu" else device.new_command_encoder()
    pages = {}
    for name, buffers, count in commands:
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
        if buffers is not commands[-1][1]:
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

    def candidates(self, stats):
        return (stats.price(fmt) for fmt in self.formats
                if stats.required_phase_bits <= fmt.phase_bits <= stats.phase_bits)

    def product_frontier(self, x, y, byte_cap):
        if len(x) != len(y) or not len(x):
            raise ValueError("Product requires nonempty aligned blocks")
        a, b = TileStats.collect(x), TileStats.collect(y)
        best = {}
        rights = tuple(self.candidates(b))
        for l in self.candidates(a):
            if l.nbytes > byte_cap:
                break
            for r in rights:
                if l.nbytes+r.nbytes > byte_cap:
                    break
                out = l.fmt.product(r.fmt)
                size = l.nbytes+r.nbytes+out.nbytes(len(x))+2*(max(x.phase_bits,y.phase_bits)>1)
                if size > byte_cap:
                    continue
                # ||a dv + b du + du dv||_2 <= A||dv||_2 + B||du||_2 + ||du||_2 ||dv||_2
                u, v = l.sse_bound, r.sse_bound
                du, dv = (math.isqrt(e-1)+1 if e else 0 for e in (u,v))
                err = (a.peak*dv + b.peak*du + du*dv)**2
                if size not in best or err < best[size].sse_bound:
                    best[size] = ProductChoice(l, r, out, size, err)
                if not err:
                    byte_cap = min(byte_cap, size)
        return tuple(best.values())

    def solve_product(self, lhs, rhs, *, lhs_unit, rhs_unit, byte_cap):
        """Budget the vector of products before any reduction."""
        lhs, rhs = tuple(lhs), tuple(rhs)
        if not lhs:
            raise ValueError("Expected nonempty product")
        energy = sum((a*b)**2 for x,y in zip(lhs,rhs,strict=True)
                     for a,b in zip(x.magnitudes,y.magnitudes,strict=True))
        limit = _cap(energy, self.snr_db)
        fronts = [tuple(c for c in self.product_frontier(x,y,byte_cap) if c.sse_bound <= limit)
                  for x,y in zip(lhs,rhs,strict=True)]
        chosen, proven = _allocate(fronts, limit, byte_cap)
        return BinaryProduct(BinaryPlan(tuple(c.lhs for c in chosen), lhs_unit, False, lhs),
                             BinaryPlan(tuple(c.rhs for c in chosen), rhs_unit, False, rhs),
                             tuple(c.output for c in chosen), sum(c.nbytes for c in chosen),
                             sum(c.sse_bound for c in chosen), proven)

    def frontier(self, stats):
        last = None
        for c in self.candidates(stats):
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


def unpack_phases(payload, *, unit):
    raw = memoryview(payload.detach().cpu().contiguous().numpy()).cast("B")
    pos = 0
    while pos < len(raw):
        log_width, eb, scale, count = _HEADER.unpack_from(raw, pos)
        ext = log_width >> 7
        ambient, pb = raw[pos+_HEADER.size:pos+_HEADER.size+2] if ext else (1,1)
        fmt = BinaryFormat(log_width & 127, eb, pb)
        end = pos + fmt.nbytes(count) + 2*ext
        if end > len(raw):
            raise ValueError("Truncated binary tile")
        pos += _HEADER.size + 2*ext
        mags, phases = [], []
        for i in range(count):
            bit = i * fmt.width
            word = int.from_bytes(raw[pos + bit//8:pos + (bit + fmt.width + 7)//8], "little")
            word = (word >> (bit % 8)) & ((1 << fmt.width) - 1)
            delta = (word >> fmt.precision) & ((1 << eb) - 1)
            mag = word & ((1 << fmt.precision) - 1)
            x = mag << (scale - unit - delta)
            mags.append(x)
            phases.append((word >> (fmt.width-pb)) << (ambient-pb))
        yield PhaseBlock(ambient, tuple(mags), tuple(phases))
        pos = end


def unpack_binary(payload, *, unit):
    for block in unpack_phases(payload, unit=unit):
        if block.phase_bits != 1:
            raise ValueError("Use unpack_phases for cyclotomic coordinates")
        yield tuple(-m if k else m for m,k in zip(block.magnitudes,block.powers,strict=True))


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
        formats = tuple(f for f in policy.formats if f.phase_bits == 1)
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
