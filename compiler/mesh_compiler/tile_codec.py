"""Exact phase coordinates, tile wire headers and codec-specific argument binding."""
from __future__ import annotations

from array import array
from ctypes import c_ubyte
from math import isqrt
from dataclasses import dataclass
from operator import index
from struct import Struct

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

    @property
    def order(self):
        return self.width*2, 1, self.exponent_bits, self.phase_bits

    def extent(self, count, ambient):
        return self.nbytes(count) + 2*(ambient>1)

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


@dataclass(frozen=True)
class PhaseRadix:
    """Alternating cyclic groups of orders 2**even and 2**odd, with a shared dyadic unit."""
    even: int
    odd: int

    def __post_init__(self):
        if not 1 <= min(self.even,self.odd) <= max(self.even,self.odd) <= 8:
            raise ValueError("Phase radix fields require one through eight bits")

    @property
    def order(self):
        return self.even+self.odd, 0, self.even, self.odd

    @property
    def phase_bits(self):
        return max(self.even,self.odd)

    precision = 1
    exponent_bits = 0

    def extent(self, count, ambient):
        return _HEADER.size+2+((count+1)//2*self.even + count//2*self.odd + 7)//8

    def product(self, other):
        if isinstance(other, PhaseRadix):
            return PhaseRadix(max(self.even,other.even), max(self.odd,other.odd))
        return other.product(self)


TileFormat = BinaryFormat | PhaseRadix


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
    support: tuple[int,int]

    @classmethod
    def collect(cls, block):
        bins, peak, energy = {}, 0, 0
        support = [0,0]
        for i,(x, power) in enumerate(zip(block.magnitudes, block.powers, strict=True)):
            support[i%2] |= power
            if not x:
                continue
            m = abs(x)
            peak = max(peak, m)
            energy += m*m
            key = m.bit_length(), (m & -m).bit_length()-1
            n, a, b = bins.get(key, (0, 0, 0))
            bins[key] = n+1, a+m, b+m*m
        need = tuple(max(1,block.phase_bits-((v & -v).bit_length()-1)) if v else 1 for v in support)
        return cls(len(block), peak, energy, tuple(k+v for k,v in bins.items()), block.phase_bits, need)

    def candidates(self, formats):
        uniform = self.peak and not (self.peak & (self.peak-1)) and self.energy == self.count*self.peak**2
        for fmt in sorted(formats, key=lambda f: f.extent(self.count, self.phase_bits)):
            if fmt.phase_bits > self.phase_bits:
                continue
            if isinstance(fmt, PhaseRadix):
                if uniform and self.support[0]<=fmt.even and self.support[1]<=fmt.odd:
                    yield BlockChoice(fmt, self.peak.bit_length()-1, 0, fmt.extent(self.count, self.phase_bits), 0, 0)
            elif max(self.support)<=fmt.phase_bits:
                yield self.price(fmt)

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
        return BlockChoice(fmt, scale, floor, fmt.extent(self.count,self.phase_bits), bound, mean)


@dataclass(frozen=True)
class BlockChoice:
    fmt: TileFormat
    scale: int
    floor: int
    nbytes: int
    sse_bound: int
    uniform_odd_sse: int


@dataclass(frozen=True)
class ProductChoice:
    operands: tuple[BlockChoice, ...]
    outputs: tuple[TileFormat, ...]
    nbytes: int
    sse_bound: int

    @property
    def output(self):
        return self.outputs[-1] if self.outputs else self.operands[0].fmt

    @classmethod
    def start(cls, c):
        return cls((c,), (), c.nbytes, c.sse_bound)

    def extend(self, right, peak, stats, ambient):
        out = self.output.product(right.fmt)
        size = self.nbytes + right.nbytes + out.extent(stats.count, ambient)
        # ||a dv + b du + du dv||_2 <= A||dv||_2 + B||du||_2 + ||du||_2 ||dv||_2
        du, dv = (isqrt(e-1)+1 if e else 0 for e in (self.sse_bound, right.sse_bound))
        err = (peak*dv + stats.peak*du + du*dv)**2
        return ProductChoice((*self.operands, right), (*self.outputs, out), size, err)


@dataclass(frozen=True)
class ProductStats:
    operands: tuple[TileStats, ...]
    peaks: tuple[int, ...]
    energy: int

    @classmethod
    def collect(cls, blocks):
        if not blocks[0]:
            raise ValueError("Expected nonempty aligned blocks")
        lanes = tuple(blocks[0].magnitudes)
        peaks = []
        for block in blocks[1:]:
            peaks.append(max(lanes))
            lanes = tuple(x*y for x,y in zip(lanes, block.magnitudes, strict=True))
        return cls(tuple(map(TileStats.collect, blocks)), tuple(peaks), sum(x*x for x in lanes))


@dataclass(frozen=True)
class TileHeader:
    fmt: TileFormat
    ambient: int
    scale: int
    count: int

    base_size = _HEADER.size

    def __post_init__(self):
        if not (self.fmt.phase_bits <= self.ambient <= 255 and self.count > 0):
            raise ValueError("Inconsistent phase support or tile extent")

    @property
    def nbytes(self):
        return self.fmt.extent(self.count,self.ambient)

    @property
    def offset(self):
        return self.base_size + 2*(self.ambient>1 or isinstance(self.fmt,PhaseRadix))

    @property
    def stride(self):
        return 16 if isinstance(self.fmt,PhaseRadix) else max(1,8//self.fmt.width)

    def product(self, other, fmt):
        if self.count != other.count:
            raise ValueError("Unaligned product extents")
        return TileHeader(fmt,max(self.ambient,other.ambient),self.scale+other.scale,self.count)

    def write(self, buf, pos):
        f = self.fmt
        if isinstance(f,PhaseRadix):
            tag, arg, tail = 128, f.even, f.odd
        else:
            tag, arg, tail = f.log_width | (128 if self.ambient>1 else 0), f.exponent_bits, f.phase_bits
        _HEADER.pack_into(buf,pos,tag,arg,self.scale,self.count)
        if tag & 128:
            start = pos+self.base_size
            buf[start:start+2] = bytes((self.ambient,tail))

    @classmethod
    def read(cls, buf, pos):
        tag, arg, scale, count = _HEADER.unpack_from(buf,pos)
        start = pos+cls.base_size
        ambient, tail = buf[start:start+2] if tag & 128 else (1,1)
        fmt = PhaseRadix(arg,tail) if tag == 128 else BinaryFormat(tag & 127,arg,tail)
        h = cls(fmt,ambient,scale,count)
        if pos+h.nbytes > len(buf):
            raise ValueError("Truncated tile")
        return h

    def decode(self, src, *, unit):
        f = self.fmt
        mags, phases = [], []
        bit = 0
        for i in range(self.count):
            if isinstance(f,PhaseRadix):
                width = pb = f.odd if i%2 else f.even
                precision = 0
            else:
                width, pb, precision = f.width, f.phase_bits, f.precision
            word = int.from_bytes(src[bit//8:(bit+width+7)//8],"little") >> (bit%8)
            word &= (1<<width)-1
            delta = (word >> precision) & ((1<<f.exponent_bits)-1)
            mag = word & ((1<<precision)-1) if precision else 1
            mags.append(mag << (self.scale-unit-delta))
            phases.append((word >> (width-pb)) << (self.ambient-pb))
            bit += width
        return PhaseBlock(self.ambient,tuple(mags),tuple(phases))


def tensor_byte_view(payload) -> memoryview:
    host = payload.detach().cpu().contiguous()
    buf = (c_ubyte * host.nbytes).from_address(host.data_ptr())
    buf._owner = host
    return memoryview(buf).cast("B")


def unpack_phases(payload, *, unit):
    buf = tensor_byte_view(payload)
    pos = 0
    while pos < len(buf):
        h = TileHeader.read(buf,pos)
        yield h.decode(buf[pos+h.offset:pos+h.nbytes],unit=unit)
        pos += h.nbytes


def unpack_binary(payload, *, unit):
    for block in unpack_phases(payload,unit=unit):
        if block.phase_bits != 1:
            raise ValueError("Use unpack_phases for cyclotomic coordinates")
        yield tuple(-m if k else m for m,k in zip(block.magnitudes,block.powers,strict=True))


def _page(headers):
    size = sum(h.nbytes for h in headers)
    if size >= 1<<32 or any(isinstance(h.fmt,BinaryFormat) and h.fmt.width >= 1<<29 for h in headers):
        raise OverflowError("Symbolic layout exceeds native page addressing")
    dst = bytearray(size)
    pos = 0
    for h in headers:
        h.write(dst,pos)
        pos += h.nbytes
    return dst


def pack_command(headers, blocks, choices):
    groups, lanes, src = array("I"), array("I"), bytearray()
    dst = _page(headers)
    pos = 0
    for h, block, c in zip(headers,blocks,choices,strict=True):
        f = h.fmt
        step = h.stride
        for i,(mag,phase) in enumerate(zip(block.magnitudes,block.powers,strict=True)):
            if not i%step:
                groups.extend((pos,i,len(lanes)//5,c.scale,c.floor,min(step,h.count-i)))
            if isinstance(f,PhaseRadix):
                width = f.odd if i%2 else f.even
                lanes.extend((0,0,0,phase >> (h.ambient-width),0))
            else:
                phase >>= h.ambient-f.phase_bits
                bits = mag.bit_length()
                n = max(1,(bits+7)//8)
                lanes.extend((len(src),n,bits,phase if f.phase_bits==1 else 0,max(0,(mag & -mag).bit_length()-1)))
                src.extend(mag.to_bytes(n,"little"))
                if f.phase_bits>1:
                    src.extend(phase.to_bytes((f.phase_bits+7)//8,"little"))
        pos += h.nbytes
    return "binary_pack",(groups,lanes,src or bytearray(1),dst),len(groups)//6


def product_command(lhs, rhs, outputs, left, right):
    groups, dst = array("I"), _page(outputs)
    a_pos = b_pos = pos = 0
    for a,b,h in zip(lhs,rhs,outputs,strict=True):
        for i in range(0,h.count,h.stride):
            groups.extend((a_pos,b_pos,pos,i,min(h.stride,h.count-i)))
        a_pos += a.nbytes
        b_pos += b.nbytes
        pos += h.nbytes
    return "binary_product",(groups,left,right,dst),len(groups)//5
