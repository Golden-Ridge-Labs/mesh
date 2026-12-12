# SPDX-License-Identifier: Apache-2.0
"""Canonical OZAKI-III / OZAKI-IIIC Cyclotomic Superfield CRT & Barrett Algebra.

Single source of truth for:
  1. Pairwise-coprime prime-power CRT modulus selection ``m_j == 1 (mod 2^p)``
     over the cyclotomic superfield ``R_p = Z[X] / (X^{2^{p-1}} + 1)`` for
     ``p in {1, 2, 3, 4}`` (``R_1 = Z``, ``R_2 = Z[i]``, ``R_3 = Z[zeta_8]``,
     ``R_4 = Z[zeta_16]``).
  2. Exact compile-time Barrett reduction constants ``m_bar = floor(2^32 / m_j)``
     and branchless non-negative accumulator bias ``bias_mult_mj`` (smallest
     multiple of ``m_j`` strictly >= ``K * floor(m_j / 2)^2``), eliminating all
     signed divisions and sign branches from inner CRT loops on Apple NAX & SM120.
  3. Exact forward cyclotomic NTT roots ``omega_{r,t} = zeta_j^{t(2r+1)} mod m_j``
     and fused modular inverse-NTT + Garner constants:
         ``C_{t,r} = (c_p^{-1} * zeta_j^{-t(2r+1)} * M_j^{-1}) mod m_j``
     enabling 2x-faster exact complex matmul (2 scalar INT8 GEMMs per modulus
     instead of 4) and 2^{p-1}x-faster supercomplex contractions.
  4. Bilateral mean-centered sign-stripping (``unsigned_intra_block=True``):
     centers BOTH ``A`` and ``W`` around ``mid = sum(x) / K``. Only centered
     digits enter the CRT dot. Recover offsets outside the ring via two FMAs:
         ``A @ W^T = (A^c @ W^c^T) + mu_W * sum(A) + mu_A * sum(W^c)``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from fractions import Fraction
from operator import index
import math
from typing import Any


def _is_prime_small(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


def select_ozaki_moduli(
    *,
    mantissa_bits: int,
    k_dim: int = 4096,
    phase_bits: int = 1,
    hw_max_mod: int = 255,
    num_moduli: int = 0,
) -> tuple[int, ...]:
    """Select maximal pairwise-coprime prime-power CRT moduli <= hw_max_mod with m_j == 1 (mod 2^p) for p >= 2."""
    p = int(phase_bits)
    if p not in (1, 2, 3, 4):
        raise ValueError(f"Grassmann phase_bits must be in {{1,2,3,4}}, got {p}")
    hi = max(5, int(hw_max_mod))
    step = 1 << p
    pp_cands: list[int] = []
    for q in range(2, hi + 1):
        if not _is_prime_small(q):
            continue
        if p >= 2 and (q % step) != 1:
            continue
        if p == 1 and q == 2 and hi < 256:
            # Keep odd moduli <= 255 centered symmetrically in [-127, 127] when hw_max_mod <= 255
            continue
        v = q
        while v * q <= hi:
            v *= q
        pp_cands.append(v)
    pp_cands.sort(reverse=True)
    channels = 1 << (p - 1)
    chosen: list[int] = []
    product = 1
    for m in pp_cands:
        chosen.append(m)
        product *= m
        if num_moduli > 0:
            if len(chosen) >= num_moduli:
                break
        elif ozaki_safe_mantissa_qmax(product, k_dim, active_channels=channels) >= (1 << mantissa_bits) - 1:
            break
    if not chosen:
        raise ValueError(f"No legal CRT moduli <= {hi} for phase_bits={p}")
    return tuple(chosen)


def primitive_phase_root(m: int, phase_bits: int) -> int:
    """Primitive 2^p-th root of unity zeta in (Z/mZ)* satisfying zeta^(2^(p-1)) == -1 (mod m)."""
    p, mi = int(phase_bits), int(m)
    if p <= 1:
        return 1
    half, order = 1 << (p - 1), 1 << p
    for g in range(2, mi):
        if math.gcd(g, mi) == 1 and pow(g, half, mi) == mi - 1 and pow(g, order, mi) == 1:
            return g
    raise ValueError(f"No primitive {order}-th root of unity mod {mi}")


def crt_garner_constants(moduli: Sequence[int]) -> tuple[int, tuple[int, ...], tuple[int, ...]]:
    """Return ``(M_prod, M_j = M/m_j, inv_Mj = (M_j)^(-1) mod m_j)`` for exact CRT reconstruction."""
    ms = tuple(int(m) for m in moduli)
    m_prod = 1
    for m in ms:
        m_prod *= m
    m_js = tuple(m_prod // m for m in ms)
    inv_mjs = tuple(pow(mj % m, -1, m) for mj, m in zip(m_js, ms))
    return m_prod, m_js, inv_mjs


def ozaki_scale_stride(unsigned_intra_block: bool) -> int:
    """Per-(block, row) FP32 metadata planes for Ozaki CRT: 3 for bilateral affine centering, 1 for plain signed.

    Layout when ``unsigned_intra_block=True`` (shape ``[3, n_blocks, rows]`` flattened):
      - Plane 0: ``S[(0 * n_blocks + b) * rows + r] = rscale[b, r] * sqrt(M_prod)``
      - Plane 1: ``SA[(1 * n_blocks + b) * M + m] = sum_{k in b} A[m, k]``,
                 ``SW[(1 * n_blocks + b) * N + n] = mid_W[b, n]``
      - Plane 2: ``SA[(2 * n_blocks + b) * M + m] = mid_A[b, m]``,
                 ``SW[(2 * n_blocks + b) * N + n] = sum_{k in b} W^c[n, k]``
    Exact per-block epilogue:
      ``Y_b[m, n] = frac_b * (SA0[b,m] * SW0[b,n]) + SA1[b,m] * SW1[b,n] + SA2[b,m] * SW2[b,n]``.
    """
    return 3 if bool(unsigned_intra_block) else 1


def ozaki_effective_block_size(k_dim: int, block_size: int) -> int:
    """Resolve effective K-axis phase-absorbing block size dividing ``k_dim``."""
    k_i = max(1, int(k_dim))
    b_i = int(block_size)
    if b_i <= 0 or b_i >= k_i:
        return k_i
    if (k_i % b_i) == 0 and b_i >= 32:
        return b_i
    # Largest power-of-2 divisor <= b_i that is >= 32
    cand = 1 << (b_i.bit_length() - 1)
    while cand >= 32:
        if (k_i % cand) == 0:
            return cand
        cand >>= 1
    return k_i


def ozaki_scale_elements(rows: int, k_dim: int, block_size: int, unsigned_intra_block: bool) -> int:
    """Total FP32 scale/metadata elements for Ozaki-IIIC: ``planes * (K // eff_bk) * rows``."""
    eff_bk = ozaki_effective_block_size(k_dim, block_size)
    n_blk = max(1, int(k_dim) // max(1, eff_bk))
    return ozaki_scale_stride(unsigned_intra_block) * n_blk * max(1, int(rows))


def ozaki_safe_mantissa_qmax(
    m_prod: int,
    eff_block_size: int,
    requested_bits: int | None = None,
    active_channels: int = 1,
) -> int:
    """Each negacyclic coefficient sums K * cp signed products, even after centering."""
    terms = max(1, int(eff_block_size)) * max(1, int(active_channels))
    limit = math.isqrt((int(m_prod) - 1) // (2 * terms))
    if requested_bits is None or requested_bits >= limit.bit_length():
        return limit
    return (1 << max(0, int(requested_bits))) - 1


def ozaki_unsigned_acc_bias(modulus: int, k_dim: int) -> int | None:
    """Return smallest multiple of ``modulus`` >= ``k_dim * (modulus // 2)^2`` if shift stays in u32.

    Adding this compile-time constant to a signed ``i32`` dot-product accumulator
    guarantees ``u_pos = (uint32_t)(i_acc + bias) >= 0`` and ``u_pos == i_acc (mod m)``,
    eliminating all sign branches from Barrett reduction. Returns ``None`` if
    ``2 * k_dim * half^2`` could overflow ``u32`` (``K > ~120_000``).
    """
    mi = int(modulus)
    half = mi // 2
    max_abs = max(1, int(k_dim)) * half * half
    bias = ((max_abs + mi - 1) // mi) * mi
    # Need i_acc + bias in [0, 2^32 - 1] for all i_acc in [-max_abs, +max_abs]
    if bias + max_abs >= (1 << 31) - mi:
        return None
    return bias


@dataclass(frozen=True)
class OzakiModulusPlan:
    """Precomputed Barrett-CRT & cyclotomic NTT constants for one modulus ``m_j``."""

    modulus: int
    half: int
    inv_mj: int
    barrett_mul: int
    unsigned_bias: int | None
    phase_bits: int
    active_channels: int
    zeta: int
    fwd_ntt_roots: tuple[tuple[int, ...], ...]
    fused_inv_ntt_garner: tuple[tuple[int, ...], ...]


def build_ozaki_modulus_plans(
    moduli: Sequence[int],
    *,
    phase_bits: int = 1,
    active_channels: int = 1,
    k_dim: int = 4096,
) -> tuple[int, tuple[OzakiModulusPlan, ...]]:
    """Build canonical per-modulus Barrett-CRT + cyclotomic NTT plans."""
    ms = tuple(int(m) for m in moduli)
    p = int(phase_bits)
    c_p = max(1, int(active_channels))
    m_prod, _, inv_mjs = crt_garner_constants(ms)
    plans: list[OzakiModulusPlan] = []
    for mi, imj in zip(ms, inv_mjs):
        zeta = primitive_phase_root(mi, p) if (p >= 2 and c_p > 1) else 1
        inv_cp = pow(c_p % mi, -1, mi) if c_p > 1 else 1
        fwd_rows: list[tuple[int, ...]] = []
        for r in range(c_p):
            exp_r = 2 * r + 1
            fwd_rows.append(tuple(pow(zeta, t * exp_r, mi) for t in range(c_p)))
        inv_rows: list[tuple[int, ...]] = []
        for t in range(c_p):
            row_t: list[int] = []
            for r in range(c_p):
                exp_r = 2 * r + 1
                inv_omega = pow(pow(zeta, t * exp_r, mi), -1, mi) if (c_p > 1 and t > 0) else 1
                row_t.append((inv_cp * inv_omega * imj) % mi)
            inv_rows.append(tuple(row_t))
        plans.append(
            OzakiModulusPlan(
                modulus=mi,
                half=mi // 2,
                inv_mj=imj,
                barrett_mul=(1 << 32) // mi,
                unsigned_bias=ozaki_unsigned_acc_bias(mi, k_dim),
                phase_bits=p,
                active_channels=c_p,
                zeta=zeta,
                fwd_ntt_roots=tuple(fwd_rows),
                fused_inv_ntt_garner=tuple(inv_rows),
            )
        )
    return m_prod, tuple(plans)


def barrett_mod_u32_py(x: int, modulus: int, barrett_mul: int) -> int:
    """Exact bit-identical reference for the GPU 32-bit unsigned Barrett reduction."""
    q = (x * barrett_mul) >> 32
    r = x - q * modulus
    return r - modulus if r >= modulus else r


def cyclotomic_inv_ntt_garner_py(
    channel_acc_i32: Sequence[int],
    plan: OzakiModulusPlan,
) -> tuple[int, ...]:
    """Reference fused modular inverse-NTT + Garner residues ``u_j^{(t)} in [0, m_j)`` for all coordinates ``t``."""
    mi, mb, bias = plan.modulus, plan.barrett_mul, plan.unsigned_bias
    rs: list[int] = []
    for iv in channel_acc_i32:
        if bias is not None:
            r = barrett_mod_u32_py(iv + bias, mi, mb)
        else:
            ax = -iv if iv < 0 else iv
            r0 = barrett_mod_u32_py(ax, mi, mb)
            r = (mi - r0) if (iv < 0 and r0 != 0) else r0
        rs.append(r)
    out: list[int] = []
    for t in range(plan.active_channels):
        acc = 0
        for r_idx, c_tr in enumerate(plan.fused_inv_ntt_garner[t]):
            acc += rs[r_idx] * c_tr
        out.append(barrett_mod_u32_py(acc, mi, mb))
    return tuple(out)


def _round_integer_ratio(numerator, divisor):
    quotient = numerator // divisor
    twice = 2 * (numerator - quotient * divisor)
    return quotient + ((twice > divisor) | ((twice == divisor) & (quotient % 2 != 0)))


def _centered_digits(x, limit, affine):
    den, offset = (len(x), sum(x)) if affine else (1, 0)
    centered = [v*den-offset for v in x] if affine else x
    peak = max(map(abs, centered))
    digits = [_round_integer_ratio(v*limit, peak or 1) for v in centered]
    return digits, peak, offset, den


@dataclass(frozen=True)
class LatticeImage:
    """Channel-major coefficients with original = (coded + remainder) / denominator."""
    coded: tuple[int, ...]
    remainder: tuple[int, ...]
    denominator: int
    channels: int

    @classmethod
    def quantize(cls, lanes, layout):
        x = tuple(map(index, lanes))
        if len(x) != layout.channels*layout.block or layout.peak <= 0:
            raise ValueError("Expected one complete representable Ozaki block")
        q, peak, offset, den = _centered_digits(x, layout.peak, layout.affine)
        d = den*layout.peak
        coded = tuple(v*peak + offset*layout.peak for v in q)
        return cls(coded, tuple(a*d-b for a,b in zip(x,coded)), d, layout.channels)

    @property
    def sse(self):
        return Fraction(sum(r*r for r in self.remainder), self.denominator**2)

    def contract(self, other):
        """Bilinear dot in Z[X]/(X^C+1), with no conjugation or new rounding."""
        c = self.channels
        if c != other.channels or len(self.coded) != len(other.coded):
            raise ValueError("Incompatible coefficient modules")
        k = len(self.coded)//c
        y, e = [0]*c, [0]*c
        for i in range(c):
            for j in range(c):
                t, sign = (i+j)%c, 1 if i+j < c else -1
                for h in range(k):
                    a, u = self.coded[i*k+h], self.remainder[i*k+h]
                    b, v = other.coded[j*k+h], other.remainder[j*k+h]
                    y[t] += sign*a*b
                    e[t] += sign*(a*v+u*b+u*v)
        return LatticeImage(tuple(y), tuple(e), self.denominator*other.denominator, c)


@cache
def _metal_lattice():
    import torch

    return torch.mps.compile_shader(r"""
#include <metal_stdlib>
using namespace metal;

inline ulong nearest_even(ulong n, ulong d) {
    ulong q = n / d, r = n - q * d;
    return q + ulong(r > d-r || (r == d-r && (q & 1)));
}

inline long lattice(uint bits, int unit) {
    uint e = (bits >> 23) & 255;
    uint m = (bits & 0x7fffff) | (e ? 0x800000 : 0);
    int shift = int(max(e,1u)) - 150 - unit;
    long x = m ? long(ulong(m >> max(0,-shift)) << max(0,shift)) : 0;
    return bits >> 31 ? -x : x;
}

kernel void restore(device uint *out, device const uint *src, device atomic_uint *overflow,
                    constant int &width, constant int &limit, constant int &scale,
                    uint tid [[thread_position_in_grid]]) {
    uint lane = tid % 32, start = tid / 32 * width;
    int lo = 128, hi = -150;
    for (uint j=lane; j<uint(width); j+=32) {
        uint x = src[start+j], e = (x >> 23) & 255;
        uint m = (x & 0x7fffff) | (e ? 0x800000 : 0);
        int u = int(max(e,1u))-150;
        if (m) {
            lo = min(lo, u + int(ctz(m)));
            hi = max(hi, u + 31 - int(clz(m)));
        }
        if (e == 255) hi = 1024;
    }
    lo = simd_min(lo);
    hi = simd_max(hi);
    if (hi > 127 || hi-lo+1+32-int(clz(uint(limit)))+
            (scale == 1 ? 0 : 33-int(clz(uint(width)))) > 61) {
        for (uint j=lane; j<uint(width); j+=32) out[start+j] = 0x7fc00000u;
        if (!lane) atomic_store_explicit(overflow,1u,memory_order_relaxed);
        return;
    }
    long sum = 0;
    if (scale != 1) {
        for (uint j=lane; j<uint(width); j+=32) sum += lattice(src[start+j],lo);
        sum = long(simd_sum(int(sum >> 42))) * (1L << 42)
            + (long(simd_sum(uint(sum >> 21)&0x1fffff)) << 21)
            + simd_sum(uint(sum)&0x1fffff);
    }
    ulong peak = 0;
    for (uint j=lane; j<uint(width); j+=32) {
        long v = lattice(src[start+j],lo)*scale-sum;
        peak = max(peak,ulong(abs(v)));
    }
    uint top = simd_max(uint(peak >> 32));
    peak = (ulong(top)<<32) | simd_max(uint(peak>>32)==top ? uint(peak) : 0u);
    for (uint j=lane; j<uint(width); j+=32) {
        long v = lattice(src[start+j],lo)*scale-sum;
        long dq = peak ? long(nearest_even(abs(v)*limit,peak)*peak) : 0;
        long num = (v<0 ? -dq : dq) + sum*limit;
        ulong n = abs(num), d = ulong(scale)*limit;
        uint bits = 0;
        if (n) {
            int e = int(clz(d))-int(clz(n));
            e -= int((n << max(-e,0)) < (d << max(e,0)));
            int shift = min(23-e,149+lo);
            uint sig = uint(nearest_even(n << max(shift,0),d << max(-shift,0)));
            bits = (uint(lo-shift+149)<<23) + sig;
            bits = min(bits,0x7f800000u) | (num<0 ? 0x80000000u : 0u);
        }
        out[start+j] = bits;
    }
}
""")


def _ozaki_lattice_reconstruction(data, block, limit, affine, overflow_flag=None):
    import torch

    if data.dtype != torch.float32 or limit.bit_length() > 23:
        return None
    if data.device.type == "mps":
        if affine and block == 1:
            return data if data.shape[1] == 1 else None
        if block * limit >= 1 << 32:
            return None
        result = torch.empty_like(data, memory_format=torch.contiguous_format)
        overflow = overflow_flag
        if overflow is None:
            overflow = torch.zeros(1, dtype=torch.int32, device=data.device)
        _metal_lattice().restore(result, data.contiguous(), overflow, data.shape[1], limit,
                                 block if affine else 1, threads=data.shape[0] * 32)
        if overflow_flag is None and overflow.item():
            host = result.cpu()
            wide = host[:, 0].isnan()
            fixed = _ozaki_lattice_reconstruction(data.cpu()[wide], block, limit, affine)
            if fixed is None:
                return None
            host[wide] = fixed
            return host.to(data.device)
        return result
    if not bool(data.isfinite().all()):
        return None
    if not affine:
        return _symmetric_lattice(data, limit)[0]
    significand, exponent = torch.frexp(data)
    bf16_digits = significand * 256
    precision = 8 if bool((bf16_digits == bf16_digits.trunc()).all()) else 24
    nonzero = data != 0
    smallest = torch.where(nonzero, exponent, 128).amin(dim=-1, keepdim=True)
    largest = torch.where(nonzero, exponent, -149).amax(dim=-1, keepdim=True)
    growth = block.bit_length() + 1
    wide = (largest - smallest + precision + growth + limit.bit_length() > 61).flatten()
    if bool(wide.any()):
        restored = torch.empty_like(data)
        if not bool(wide.all()):
            restored[~wide] = _ozaki_lattice_reconstruction(data[~wide], block, limit, affine)
        for idx in wide.nonzero().flatten().tolist():
            pairs = [v.as_integer_ratio() for v in data[idx].tolist()]
            denom = max(d for _, d in pairs)
            values = [n * (denom // d) for n, d in pairs]
            offset = sum(values)
            centered = [x * block - offset for x in values]
            peak = max(map(abs, centered)) or 1
            restored[idx] = torch.tensor([
                (_round_integer_ratio(x*limit, peak)*peak + offset*limit) / (denom*block*limit)
                for x in centered], dtype=data.dtype)
        return restored
    unit = torch.minimum(smallest, largest) - precision
    lattice = torch.ldexp(significand, torch.where(nonzero, exponent - unit, 0)).to(torch.int64)
    offset = lattice.sum(dim=-1, keepdim=True)
    centered = lattice * block - offset
    peak = centered.abs().amax(dim=-1, keepdim=True)
    digits = _round_integer_ratio(centered * limit, peak.clamp_min(1))
    numerator = digits * peak + offset * limit
    return _restore_lattice(numerator, unit, limit * block)


def _symmetric_lattice(data, limit):
    import torch

    peak = data.abs().amax(dim=-1, keepdim=True)
    m, e = torch.frexp(data)
    p, top = torch.frexp(peak)
    lane = (m * (1 << 24)).to(torch.int64)
    base = (p * (1 << 24)).to(torch.int64)
    # |m/p| < 2. At this gap and beyond the digit is strictly below half a unit.
    # With at most 23 digit bits the shifted denominator fits in 49 bits.
    gap = (top - e).clamp(0, limit.bit_length() + 2)
    digits = _round_integer_ratio(lane * limit, base.clamp_min(1) << gap)
    return _restore_lattice(digits * base, top - 24, limit), digits, peak


def _restore_lattice(numerator, unit, divisor):
    import torch

    mag = numerator.abs()
    # 2^e <= |n|/d < 2^(e+1); then round to the FP32 normal or subnormal lattice.
    _, e = torch.frexp(mag.float() / divisor)
    e = e.to(torch.int64) - 1
    e -= ((mag << (-e).clamp_min(0)) < (divisor << e.clamp_min(0))).to(e.dtype)
    upper = e + 1
    e += ((mag << (-upper).clamp_min(0)) >= (divisor << upper.clamp_min(0))).to(e.dtype)
    shift = torch.minimum(23 - e, 149 + unit)
    rounded = _round_integer_ratio(mag << shift.clamp_min(0), divisor << (-shift).clamp_min(0))
    return torch.ldexp(torch.copysign(rounded.float(), numerator.float()), unit - shift)


def pack_ozaki_blocks(
    coords: Sequence[Any], moduli: Sequence[int], phase_bits: int, mantissa_bits: int,
    block: int, affine: bool, *, emit_streams: bool = True, overflow_flag=None,
) -> tuple[Any, Any, Any]:
    """Quantize dyadic inputs on a common integer lattice per row and block."""
    import torch

    cp = len(coords)
    rows, k = coords[0].shape
    device = coords[0].device
    product, plans = build_ozaki_modulus_plans(moduli, phase_bits=phase_bits, active_channels=cp, k_dim=block)
    limit = ozaki_safe_mantissa_qmax(product, block, mantissa_bits, cp)
    if not limit:
        raise ValueError("CRT range cannot hold a nonzero digit for this block and channel count")
    blocks = (coords[0].detach().reshape(rows, -1, 1, block) if cp == 1 else
              torch.stack([c.detach().reshape(rows, -1, block) for c in coords], dim=2))
    data = blocks.reshape(-1, cp * block)
    if not emit_streams:
        reconstructed = _ozaki_lattice_reconstruction(data, block, limit, affine, overflow_flag)
        if reconstructed is not None:
            hat = reconstructed.reshape(blocks.shape).transpose(1, 2).reshape(rows, cp, k)
            return hat.to(device), None, None
    data = data.to("cpu")
    wide: list[list[int]] = []
    # Match the folded FP32 scale constants in the single-word Metal epilogue.
    # For wide products form the ratio before conversion to avoid overflowing sqrt(P).
    if product < 1 << 32:
        scale_factor = torch.tensor(1 / limit, dtype=torch.float32) * math.sqrt(product)
    else:
        scale_factor = torch.tensor(math.isqrt(product << 64) / (limit << 32), dtype=torch.float32)
    if (not affine and limit.bit_length() <= 23
            and data.dtype in (torch.float32, torch.float16, torch.bfloat16)
            and bool(data.isfinite().all())):
        restored, narrow, peaks = _symmetric_lattice(data.float(), limit)
        planes = peaks.reshape(rows, -1).T.unsqueeze(0)
    else:
        narrow = torch.empty(data.shape, dtype=torch.int64) if emit_streams and limit.bit_length() <= 63 else None
        restored = torch.empty(data.shape, dtype=torch.float32)
        metadata = []
        for i, row in enumerate(data):
            pairs = [x.as_integer_ratio() for x in row.tolist()]
            denom = max(d for _, d in pairs)
            values = [n * (denom // d) for n, d in pairs]
            q, peak, offset, den = _centered_digits(values, limit, affine)
            denom *= den
            if emit_streams and narrow is None:
                wide.append(q)
            elif emit_streams:
                narrow[i] = torch.tensor(q, dtype=torch.int64)
            scale_den = denom * limit
            restored[i] = torch.tensor([(v * peak + offset * limit) / scale_den for v in q], dtype=torch.float32)
            if emit_streams:
                metadata.append((peak / denom, offset / denom, (sum(q) * peak) / scale_den))
        if emit_streams:
            planes = torch.tensor(metadata, dtype=torch.float32).reshape(rows, -1, 3).permute(2, 1, 0)
    hat = restored.reshape(blocks.shape).transpose(1, 2).reshape(rows, cp, k)
    if not emit_streams:
        return hat.to(device), None, None
    planes[0] *= scale_factor
    slices = []
    for plan in plans:
        mi, half = plan.modulus, plan.half
        reduced = narrow % mi if narrow is not None else torch.tensor(
            [[x % mi for x in row] for row in wide], dtype=torch.int64,
        )
        channels = reduced.reshape(-1, cp, block).unbind(1)
        val = torch.stack([sum(x * root for x, root in zip(channels, roots, strict=True))
                           for roots in plan.fwd_ntt_roots], dim=1)
        slices.append(((val + half) % mi - half).to(torch.int8).transpose(0, 1).reshape(cp, rows, k))
    packed = torch.cat(slices).to(device)
    return hat.to(device), packed, planes[:3 if affine else 1].reshape(-1).contiguous().to(device)


def pack_supercomplex_ozaki_iiic_torch(
    coords: Sequence[Any], moduli: Sequence[int], *, phase_bits: int, mantissa_bits: int,
) -> tuple[Any, Any]:
    """Return modulus-major NTT slices and effective row scales."""
    cp = 1 << (phase_bits - 1)
    if len(coords) != cp:
        raise ValueError(f"Expected {cp} coordinates, got {len(coords)}")
    _, packed, scales = pack_ozaki_blocks(coords, moduli, phase_bits, mantissa_bits, coords[0].shape[-1], False)
    return packed, scales


def ozaki_integer_contraction(
    a_slices_i8: Any, w_slices_i8: Any, moduli: Sequence[int], *, phase_bits: int,
) -> tuple[list[list[int]], ...]:
    """Centered integer coefficients [cp, M, N], with unbounded mixed-radix Garner digits."""
    import torch

    from .eager_guard import allow_compiler_frontend

    cp = 1 << (phase_bits - 1)
    a = a_slices_i8.to(device="cpu", dtype=torch.int64)
    w = w_slices_i8.to(device="cpu", dtype=torch.int64)
    product, plans = build_ozaki_modulus_plans(moduli, phase_bits=phase_bits, active_channels=cp, k_dim=a.shape[-1])
    c_int = [0] * (cp * a.shape[1] * w.shape[1])
    prefix = 1
    for j, plan in enumerate(plans):
        mi = plan.modulus
        sl = slice(j * cp, (j + 1) * cp)
        with allow_compiler_frontend("ozaki_integer_contraction"):
            dots = (a[sl] @ w[sl].transpose(1, 2)) % mi
            # The fused inverse includes (P / mi)^-1. Cancel it before the prefix update.
            inv = torch.tensor(plan.fused_inv_ntt_garner, dtype=torch.int64) * ((product // mi) % mi) % mi
            residues = (inv @ dots.flatten(1) % mi).flatten().tolist()
        inverse = pow(prefix, -1, mi)
        c_int = [x + prefix * (((r - x) * inverse) % mi) for x, r in zip(c_int, residues, strict=True)]
        prefix *= mi
    centered = [x - product if x > product // 2 else x for x in c_int]
    n = w.shape[1]
    rows = [centered[i:i+n] for i in range(0, len(centered), n)]
    return tuple(rows[i:i+a.shape[1]] for i in range(0, len(rows), a.shape[1]))


def reconstruct_supercomplex_ozaki_iiic_torch(
    a_slices_i8: Any, w_slices_i8: Any, sa_eff: Any, sw_eff: Any, moduli: Sequence[int], *, phase_bits: int,
) -> tuple[Any, ...]:
    """Scale the exact centered integer coefficients at the FP32 output boundary."""
    import torch

    c_int = ozaki_integer_contraction(a_slices_i8, w_slices_i8, moduli, phase_bits=phase_bits)
    product = math.prod(moduli)
    a_scales = [x.as_integer_ratio() for x in sa_eff.tolist()]
    w_scales = [x.as_integer_ratio() for x in sw_eff.tolist()]
    return tuple(torch.tensor([
        [(x * an * wn) / (product * ad * wd) for x, (wn, wd) in zip(row, w_scales, strict=True)]
        for row, (an, ad) in zip(c, a_scales, strict=True)
    ], dtype=torch.float32, device=sa_eff.device) for c in c_int)


__all__ = [
    "OzakiModulusPlan",
    "barrett_mod_u32_py",
    "build_ozaki_modulus_plans",
    "crt_garner_constants",
    "cyclotomic_inv_ntt_garner_py",
    "ozaki_integer_contraction",
    "pack_ozaki_blocks",
    "ozaki_effective_block_size",
    "ozaki_safe_mantissa_qmax",
    "ozaki_scale_elements",
    "ozaki_scale_stride",
    "ozaki_unsigned_acc_bias",
    "pack_supercomplex_ozaki_iiic_torch",
    "primitive_phase_root",
    "reconstruct_supercomplex_ozaki_iiic_torch",
    "select_ozaki_moduli",
]
