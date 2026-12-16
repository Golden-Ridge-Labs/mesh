// SPDX-License-Identifier: Apache-2.0
// Canonical SM120 CUDA device primitives for associative reductions,
// ALG_C1_LIFTED / ALG_C2_INTERVAL monoids (online LSE, online softmax,
// unnormalized (m, l), Chan parallel Welford, affine scan), FWHT-64, and
// BF16 / FP8 / NVFP4 pack/conversion helpers.

#pragma once

#if defined(__CUDACC_RTC__)
typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef short int16_t;
typedef unsigned short uint16_t;
typedef int int32_t;
typedef unsigned int uint32_t;
typedef long long int64_t;
typedef unsigned long long uint64_t;
typedef unsigned long long uintptr_t;
struct __half { uint16_t __x; };
__device__ __forceinline__ __half __ushort_as_half(uint16_t b) { __half h; h.__x = b; return h; }
__device__ __forceinline__ uint16_t __half_as_ushort(__half h) { return h.__x; }
__device__ __forceinline__ float __half2float(__half h) { float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h.__x)); return f; }
__device__ __forceinline__ __half __float2half(float f) { __half h; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h.__x) : "f"(f)); return h; }
#else
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>
#endif

static constexpr float kSm120Ln2 = 0.69314718055994530942f;
static constexpr float kSm120Log2E = 1.44269504088896340736f;

__device__ __forceinline__ bool sm120_is_finite_f32(float x) {
    return (__float_as_uint(x) & 0x7F800000U) != 0x7F800000U;
}

__device__ __forceinline__ float sm120_neg_inf_f32() {
    return __uint_as_float(0xFF800000U);
}

// ============================================================================
// Sub-warp, Warp, and CTA Block Reductions
// ============================================================================

__device__ __forceinline__ float sm120_quad_reduce_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    return v;
}

__device__ __forceinline__ float sm120_quad_reduce_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    return v;
}

__device__ __forceinline__ float sm120_warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float sm120_warp_reduce_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    }
    return v;
}

__device__ __forceinline__ float sm120_warp_reduce_min(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fminf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) { return sm120_warp_reduce_sum(v); }
__device__ __forceinline__ float warp_reduce_max(float v) { return sm120_warp_reduce_max(v); }
__device__ __forceinline__ float warp_reduce_min(float v) { return sm120_warp_reduce_min(v); }

__device__ __forceinline__ void sm120_warp_argmax_pair(float& mv, unsigned int& mi) {
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, mv, mask);
        const unsigned int oi = __shfl_xor_sync(0xffffffffu, mi, mask);
        if (ov > mv || (ov == mv && oi < mi)) {
            mv = ov;
            mi = oi;
        }
    }
}

// CTA-wide sum reduction broadcast to all threads. Caller provides smem with
// at least (THREADS / 32) floats. Safe for back-to-back reuse of smem.
template <int THREADS>
__device__ __forceinline__ float sm120_block_reduce_sum(float v, float* smem) {
    static_assert(THREADS >= 32 && THREADS <= 1024 && (THREADS % 32) == 0,
                  "THREADS must be a warp multiple in [32, 1024]");
    constexpr int kWarps = THREADS / 32;
    v = sm120_warp_reduce_sum(v);
    if constexpr (kWarps == 1) {
        (void)smem;
        return v;
    } else {
        const int lane = threadIdx.x & 31;
        const int warp = threadIdx.x >> 5;
        if (lane == 0) smem[warp] = v;
        __syncthreads();
        float wv = (lane < kWarps) ? smem[lane] : 0.0f;
        wv = sm120_warp_reduce_sum(wv);
        __syncthreads();
        return wv;
    }
}

// CTA-wide max reduction broadcast to all threads. Caller provides smem with
// at least (THREADS / 32) floats. Safe for back-to-back reuse of smem.
template <int THREADS>
__device__ __forceinline__ float sm120_block_reduce_max(float v, float* smem) {
    static_assert(THREADS >= 32 && THREADS <= 1024 && (THREADS % 32) == 0,
                  "THREADS must be a warp multiple in [32, 1024]");
    constexpr int kWarps = THREADS / 32;
    v = sm120_warp_reduce_max(v);
    if constexpr (kWarps == 1) {
        (void)smem;
        return v;
    } else {
        const int lane = threadIdx.x & 31;
        const int warp = threadIdx.x >> 5;
        if (lane == 0) smem[warp] = v;
        __syncthreads();
        float wv = (lane < kWarps) ? smem[lane] : sm120_neg_inf_f32();
        wv = sm120_warp_reduce_max(wv);
        __syncthreads();
        return wv;
    }
}

// ============================================================================
// ALG_C1_LIFTED Online-LSE, Online-Softmax, and Unnormalized (m, l) Monoids
// ============================================================================

// Empty-partition-safe (-inf identity) associative log-sum-exp combine.
__device__ __forceinline__ float sm120_online_lse_combine(
    float la, float lb, bool base_e) {
    const bool valid_a = sm120_is_finite_f32(la);
    const bool valid_b = sm120_is_finite_f32(lb);
    if (!valid_a && !valid_b) return sm120_neg_inf_f32();
    if (valid_a && !valid_b) return la;
    if (!valid_a && valid_b) return lb;

    const float a_e = base_e ? la : (la * kSm120Ln2);
    const float b_e = base_e ? lb : (lb * kSm120Ln2);
    const float m = fmaxf(a_e, b_e);
    const float diff = fabsf(a_e - b_e);
    const float lse_e = m + log1pf(expf(-diff));
    return base_e ? lse_e : (lse_e * kSm120Log2E);
}

// Empty-partition-safe (-inf identity) online-softmax normalized merge weights
// and combined LSE: O_merged = wa * O_a + wb * O_b.
__device__ __forceinline__ void sm120_online_softmax_weights(
    float la,
    float lb,
    bool base_e,
    float& wa,
    float& wb,
    float& merged_lse) {
    const bool valid_a = sm120_is_finite_f32(la);
    const bool valid_b = sm120_is_finite_f32(lb);
    if (!valid_a && !valid_b) {
        wa = 0.0f;
        wb = 0.0f;
        merged_lse = sm120_neg_inf_f32();
        return;
    }
    if (valid_a && !valid_b) {
        wa = 1.0f;
        wb = 0.0f;
        merged_lse = la;
        return;
    }
    if (!valid_a && valid_b) {
        wa = 0.0f;
        wb = 1.0f;
        merged_lse = lb;
        return;
    }

    const float a_e = base_e ? la : (la * kSm120Ln2);
    const float b_e = base_e ? lb : (lb * kSm120Ln2);
    const float m = fmaxf(a_e, b_e);
    const float ea = expf(a_e - m);
    const float eb = expf(b_e - m);
    const float denom = ea + eb;
    if (denom > 0.0f) {
        const float inv_d = 1.0f / denom;
        wa = ea * inv_d;
        wb = eb * inv_d;
        const float lse_e = m + logf(denom);
        merged_lse = base_e ? lse_e : (lse_e * kSm120Log2E);
    } else {
        wa = 0.0f;
        wb = 0.0f;
        merged_lse = sm120_neg_inf_f32();
    }
}

// Unnormalized (m, l) online-softmax monoid combine returning rescaling
// factors alpha = exp(ma - m_out), beta = exp(mb - m_out) with empty-partition
// safety (m <= -1e20 or !finite or l <= 0 treated as identity).
__device__ __forceinline__ void sm120_online_ml_combine(
    float ma, float la,
    float mb, float lb,
    float& m_out, float& l_out,
    float& alpha_out, float& beta_out) {
    const bool valid_a = sm120_is_finite_f32(ma) && (ma > -1.0e20f) && (la > 0.0f);
    const bool valid_b = sm120_is_finite_f32(mb) && (mb > -1.0e20f) && (lb > 0.0f);
    if (!valid_a && !valid_b) {
        m_out = -1.0e30f;
        l_out = 0.0f;
        alpha_out = 0.0f;
        beta_out = 0.0f;
        return;
    }
    if (valid_a && !valid_b) {
        m_out = ma;
        l_out = la;
        alpha_out = 1.0f;
        beta_out = 0.0f;
        return;
    }
    if (!valid_a && valid_b) {
        m_out = mb;
        l_out = lb;
        alpha_out = 0.0f;
        beta_out = 1.0f;
        return;
    }
    const float mn = fmaxf(ma, mb);
    const float al = expf(ma - mn);
    const float bt = expf(mb - mn);
    m_out = mn;
    l_out = fmaf(la, al, lb * bt);
    alpha_out = al;
    beta_out = bt;
}

__device__ __forceinline__ float sm120_ml_to_lse(float m, float l) {
    return m + logf(fmaxf(l, 1e-12f));
}

__device__ __forceinline__ float sm120_online_lse_base2_to_ln(float m_log2, float l) {
    return m_log2 * kSm120Ln2 + logf(fmaxf(l, 1.0e-12f));
}

__device__ __forceinline__ void online_lse_pair(float& m_a, float& s_a, float m_b, float s_b) {
    if (s_b <= 0.0f) return;
    if (s_a <= 0.0f) { m_a = m_b; s_a = s_b; return; }
    const float m = fmaxf(m_a, m_b);
    s_a = s_a * expf(m_a - m) + s_b * expf(m_b - m);
    m_a = m;
}

// Online-LSE combine that also returns whether operand b strictly wins argmax.
__device__ __forceinline__ void sm120_online_lse_combine_with_pick(
    float la, float lb, bool base_e, float& merged_lse, bool& pick_b) {
    const bool valid_a = sm120_is_finite_f32(la);
    const bool valid_b = sm120_is_finite_f32(lb);
    merged_lse = sm120_online_lse_combine(la, lb, base_e);
    if (!valid_a && !valid_b) {
        pick_b = false;
    } else if (valid_a && !valid_b) {
        pick_b = false;
    } else if (!valid_a && valid_b) {
        pick_b = true;
    } else {
        pick_b = (lb > la);
    }
}

// ============================================================================
// Chan Parallel Welford Monoid (n, mean, M2) & ALG_C2_INTERVAL Affine Scan
// ============================================================================

__device__ __forceinline__ void sm120_welford_combine(
    float na, float ma, float m2a,
    float nb, float mb, float m2b,
    float& n_out, float& m_out, float& m2_out) {
    const float n = na + nb;
    if (n <= 0.0f) {
        n_out = 0.0f;
        m_out = 0.0f;
        m2_out = 0.0f;
        return;
    }
    if (na <= 0.0f) {
        n_out = nb;
        m_out = mb;
        m2_out = m2b;
        return;
    }
    if (nb <= 0.0f) {
        n_out = na;
        m_out = ma;
        m2_out = m2a;
        return;
    }
    const float inv_n = 1.0f / n;
    const float delta = mb - ma;
    n_out = n;
    m_out = fmaf(delta, nb * inv_n, ma);
    m2_out = fmaf(delta * delta, (na * inv_n) * nb, m2a + m2b);
}

__device__ __forceinline__ void sm120_welford_combine_weights(
    float na, float ma, float m2a,
    float nb, float mb, float m2b,
    float& n_out, float& m_out, float& m2_out,
    float& wa_out, float& wb_out) {
    sm120_welford_combine(na, ma, m2a, nb, mb, m2b, n_out, m_out, m2_out);
    if (n_out <= 0.0f) {
        wa_out = 0.0f;
        wb_out = 0.0f;
    } else if (na <= 0.0f) {
        wa_out = 0.0f;
        wb_out = 1.0f;
    } else if (nb <= 0.0f) {
        wa_out = 1.0f;
        wb_out = 0.0f;
    } else {
        const float inv_n = 1.0f / n_out;
        wa_out = na * inv_n;
        wb_out = nb * inv_n;
    }
}

// Associative non-commutative C2 affine scan combine:
//   local_left == false: peer (+) local = (a_peer * a_loc, a_peer * b_loc + b_peer)
//   local_left == true:  local (+) peer = (a_loc * a_peer, a_loc * b_peer + b_loc)
__device__ __forceinline__ void sm120_affine_scan_combine(
    float a_loc, float b_loc,
    float a_peer, float b_peer,
    bool local_left,
    float& a_out, float& b_out) {
    a_out = local_left ? (a_loc * a_peer) : (a_peer * a_loc);
    b_out = local_left ? fmaf(a_loc, b_peer, b_loc) : fmaf(a_peer, b_loc, b_peer);
}

// ============================================================================
// Orthonormal Block-64 Walsh-Hadamard Transform (FWHT-64) + Rademacher-Walsh
// ============================================================================

// Canonical Rademacher-64 base sign mask (must match abi_schema.RAD_SIGN_MASK64).
static constexpr uint64_t kSm120RadSignMask64 = 0x965A3C69A5C3695AULL;
static constexpr uint32_t kSm120Fp4Packed2xU32 = 0xC8643210U;
static constexpr float kSm120UniformLut16Mag[8] = {
    0.0667f, 0.2000f, 0.3333f, 0.4667f, 0.6000f, 0.7333f, 0.8667f, 1.0000f
};
static constexpr float kSm120UniformLut16Mid[7] = {
    0.1333f, 0.2667f, 0.4000f, 0.5333f, 0.6667f, 0.8000f, 0.9333f
};
static constexpr float kSm120UniformLut4Mag[2] = { 0.3333f, 1.0000f };
static constexpr float kSm120UniformLut4Mid = 0.6667f;

__device__ __forceinline__ unsigned int sm120_gf8_mul(unsigned int a, unsigned int x) {
    unsigned int p = 0U;
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        if (x & 1U) p ^= a;
        const unsigned int hi = a & 4U;
        a = (a << 1U) & 7U;
        if (hi) a ^= 3U;
        x >>= 1U;
    }
    return p;
}

__device__ __forceinline__ float sm120_rad_walsh_sign64(
    unsigned int j, uint32_t walsh_row) {
    const unsigned int idx = j & 63U;
    const unsigned int wr = walsh_row & 63U;
    const unsigned int base_bit =
        static_cast<unsigned int>((kSm120RadSignMask64 >> idx) & 1ULL);
    unsigned int bent_bit = 0U;
    if (wr != 0U) {
        const unsigned int x = idx & 7U;
        const unsigned int y = (idx >> 3U) & 7U;
        const unsigned int c = wr & 7U;
        const unsigned int b = (wr >> 3U) & 7U;
        const unsigned int m_gf = (c != 0U) ? c : b;
        const unsigned int q = static_cast<unsigned int>(__popc(sm120_gf8_mul(m_gf, x) & y));
        const unsigned int lx = static_cast<unsigned int>(__popc(b & x));
        const unsigned int ly = static_cast<unsigned int>(__popc(c & y));
        bent_bit = (q ^ lx ^ ly) & 1U;
    }
    return ((base_bit ^ bent_bit) != 0U) ? -1.0f : 1.0f;
}

__device__ __forceinline__ void sm120_rad_sign_flip_pair(
    float& a, float& b, uint64_t mask, unsigned int lane) {
    if ((mask >> (lane * 2U)) & 1ULL) a = -a;
    if ((mask >> (lane * 2U + 1U)) & 1ULL) b = -b;
}

__device__ __forceinline__ void sm120_fwht64_warp_pair(
    float& a, float& b, unsigned int lane) {
    const float s = a + b;
    const float d = a - b;
    a = s;
    b = d;
    #pragma unroll
    for (unsigned int mask = 1U; mask <= 16U; mask <<= 1U) {
        const float oa = __shfl_xor_sync(0xFFFFFFFFU, a, static_cast<int>(mask));
        const float ob = __shfl_xor_sync(0xFFFFFFFFU, b, static_cast<int>(mask));
        const bool hi = (lane & mask) != 0U;
        a = hi ? (oa - a) : (a + oa);
        b = hi ? (ob - b) : (b + ob);
    }
    a *= 0.125f;
    b *= 0.125f;
}

__device__ __forceinline__ void fwht64_warp_pair(float& a, float& b, unsigned int lane) {
    sm120_fwht64_warp_pair(a, b, lane);
}

// ============================================================================
// BF16 / FP8 E4M3 / NVFP4 E2M1 / Uniform LUT Pack & Conversion Primitives
// ============================================================================

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16U);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rn(float x) {
    const uint32_t u = __float_as_uint(x);
    if ((u & 0x7F800000U) == 0x7F800000U) {
        return static_cast<uint16_t>((u >> 16U) | ((u & 0x007FFFFFU) ? 0x0040U : 0U));
    }
    return static_cast<uint16_t>((u + 0x00007FFFU + ((u >> 16U) & 1U)) >> 16U);
}

__device__ __forceinline__ void atomicAdd_bf16(uint16_t* addr, float val) {
    const uintptr_t ba = reinterpret_cast<uintptr_t>(addr);
    uint32_t* base = reinterpret_cast<uint32_t*>(ba & ~3ULL);
    const bool hi = (ba & 2ULL) != 0ULL;
    uint32_t old_u = *base, assumed;
    do {
        assumed = old_u;
        const uint16_t nb = f32_to_bf16_rn(
            bf16_to_f32(static_cast<uint16_t>(hi ? (assumed >> 16U) : (assumed & 0xFFFFU))) + val);
        const uint32_t nu = hi
            ? ((assumed & 0x0000FFFFU) | (static_cast<uint32_t>(nb) << 16U))
            : ((assumed & 0xFFFF0000U) | nb);
        old_u = atomicCAS(base, assumed, nu);
    } while (assumed != old_u);
}

__device__ __forceinline__ uint32_t sm120_pack_bf16x2(float a, float b) {
    uint32_t out;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;\n" : "=r"(out) : "f"(a), "f"(b));
    return out;
}

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
    return sm120_pack_bf16x2(a, b);
}

__device__ __forceinline__ uint16_t sm120_pack_e4m3x2(float a, float b) {
    uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(out) : "f"(a), "f"(b));
    return out;
}

__device__ __forceinline__ uint16_t pack_e4m3x2_rn(float a, float b) {
    return sm120_pack_e4m3x2(a, b);
}

__device__ __forceinline__ __half f32_to_f16_rn(float x) {
    uint16_t h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(x));
    return __ushort_as_half(h);
}

__device__ __forceinline__ uint8_t f32_to_ue4m3_rn(float x) {
    if (x <= 0.0f) return 0U;
    return static_cast<uint8_t>(sm120_pack_e4m3x2(x, 0.0f) & 0x7FU);
}

__device__ __forceinline__ uint32_t sm120_fp4_e2m1_f32_bits(uint32_t mag) {
    switch (mag & 7U) {
        case 1U: return 0x3F000000U;
        case 2U: return 0x3F800000U;
        case 3U: return 0x3FC00000U;
        case 4U: return 0x40000000U;
        case 5U: return 0x40400000U;
        case 6U: return 0x40800000U;
        case 7U: return 0x40C00000U;
        default: return 0x00000000U;
    }
}

__device__ __forceinline__ uint32_t sm120_ue4m3_subnorm_f32_bits(uint32_t m) {
    switch (m & 7U) {
        case 1U: return 0x3B000000U;
        case 2U: return 0x3B800000U;
        case 3U: return 0x3BC00000U;
        case 4U: return 0x3C000000U;
        case 5U: return 0x3C200000U;
        case 6U: return 0x3C400000U;
        case 7U: return 0x3C600000U;
        default: return 0x00000000U;
    }
}

__device__ __forceinline__ float ue4m3_to_f32_u(uint8_t u) {
    const uint32_t e = (static_cast<uint32_t>(u) >> 3U) & 0xFU, m = static_cast<uint32_t>(u) & 7U;
    return __uint_as_float((e == 0U) ? sm120_ue4m3_subnorm_f32_bits(m) : (((e + 120U) << 23U) | (m << 20U)));
}

__device__ __forceinline__ float fp4_e2m1_to_f32(uint8_t nib) {
    const uint32_t s = (static_cast<uint32_t>(nib) & 8U) << 28U;
    return __uint_as_float(s | sm120_fp4_e2m1_f32_bits(nib & 7U));
}

__device__ __forceinline__ uint32_t f32_to_fp4_e2m1(float z, float* recon = nullptr) {
    const float az = fabsf(z);
    const uint32_t mag = static_cast<uint32_t>((az > 0.25f) + (az >= 0.75f) + (az > 1.25f) + (az >= 1.75f) + (az > 2.5f) + (az >= 3.5f) + (az > 5.0f));
    const uint32_t nib = ((z < 0.0f) ? 8U : 0U) | mag;
    if (recon) *recon = fp4_e2m1_to_f32(static_cast<uint8_t>(nib));
    return nib;
}

__device__ __forceinline__ uint8_t pack_e2m1x2_rn(float a, float b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    uint32_t out;
    asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u32.u8 %0, t; }\n" : "=r"(out) : "f"(a), "f"(b));
    return static_cast<uint8_t>(out & 0xFFU);
#else
    return static_cast<uint8_t>((f32_to_fp4_e2m1(a) & 0xFU) | ((f32_to_fp4_e2m1(b) & 0xFU) << 4U));
#endif
}

__device__ __forceinline__ uint32_t pack_e2m1x8_f32(
    float v0, float v1, float v2, float v3, float v4, float v5, float v6, float v7) {
    return static_cast<uint32_t>(pack_e2m1x2_rn(v0, v1))
         | (static_cast<uint32_t>(pack_e2m1x2_rn(v2, v3)) << 8U)
         | (static_cast<uint32_t>(pack_e2m1x2_rn(v4, v5)) << 16U)
         | (static_cast<uint32_t>(pack_e2m1x2_rn(v6, v7)) << 24U);
}

__device__ __forceinline__ void chan_welford_combine(
    float& c_a, float& m_a, float& m2_a, float c_b, float m_b, float m2_b) {
    float cn, mn, m2n;
    sm120_welford_combine(c_a, m_a, m2_a, c_b, m_b, m2_b, cn, mn, m2n);
    c_a = cn; m_a = mn; m2_a = m2n;
}

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t b) {
    const uint32_t s = (static_cast<uint32_t>(b) & 0x80U) << 24U;
    const uint32_t e = (static_cast<uint32_t>(b) >> 3U) & 0x0FU;
    const uint32_t m = static_cast<uint32_t>(b) & 0x07U;
    if (e == 0U) return __uint_as_float(s | sm120_ue4m3_subnorm_f32_bits(m));
    if (e == 15U && m == 7U) return __uint_as_float(0x7FC00000U);
    return __uint_as_float(s | ((e + 120U) << 23U) | (m << 20U));
}

// Branchless IEEE FP8 E4M3fn encode with exact subnormal rounding (matches AIR & PyTorch).
__device__ __forceinline__ uint8_t f32_to_fp8_e4m3_rn(float x, float* recon = nullptr) {
    const float cl = fmaxf(-448.0f, fminf(448.0f, x));
    const uint32_t sb = (cl < 0.0f) ? 0x80U : 0U;
    const float ax = fabsf(cl);
    const uint32_t bi = __float_as_uint(ax);
    const uint32_t e32 = (bi >> 23U) & 0xFFU;
    const uint32_t m32 = bi & 0x7FFFFFU;
    uint32_t mag;
    if (e32 < 121U) {
        const int32_t si = static_cast<int32_t>(rintf(ax * 512.0f));
        mag = static_cast<uint32_t>(si < 0 ? 0 : (si > 7 ? 7 : si));
    } else {
        uint32_t e8 = e32 - 120U;
        uint32_t m8 = (m32 + 0x80000U) >> 20U;
        if (m8 >= 8U) { e8 += 1U; m8 = 0U; }
        mag = (e8 << 3U) | m8;
        if (mag > 126U) mag = 126U;
    }
    const uint8_t u8 = static_cast<uint8_t>(sb | mag);
    if (recon) *recon = fp8_e4m3_to_f32(u8);
    return u8;
}

__device__ __forceinline__ float sm120_lut16_decode(uint32_t c) {
    const uint32_t idx = (c < 8U) ? (7U - c) : (c - 8U);
    const float v = kSm120UniformLut16Mag[idx & 7U];
    return (c < 8U) ? -v : v;
}

__device__ __forceinline__ uint32_t sm120_lut16_encode(float z, float* recon = nullptr) {
    const float az = fabsf(z);
    uint32_t idx = 0U;
    #pragma unroll
    for (uint32_t i = 0U; i < 7U; ++i) idx += (az >= kSm120UniformLut16Mid[i]) ? 1U : 0U;
    if (recon) *recon = (z < 0.0f) ? -kSm120UniformLut16Mag[idx] : kSm120UniformLut16Mag[idx];
    return (z < 0.0f) ? (7U - idx) : (8U + idx);
}

__device__ __forceinline__ float sm120_lut4_decode(uint32_t c) {
    const float v = ((c & 1U) == 0U || c == 3U) ? kSm120UniformLut4Mag[1] : kSm120UniformLut4Mag[0];
    return (c < 2U) ? -v : v;
}

__device__ __forceinline__ uint32_t sm120_lut4_encode(float z, float* recon = nullptr) {
    const bool hi = fabsf(z) >= kSm120UniformLut4Mid;
    const float rv = hi ? kSm120UniformLut4Mag[1] : kSm120UniformLut4Mag[0];
    if (recon) *recon = (z < 0.0f) ? -rv : rv;
    return (z < 0.0f) ? (hi ? 0U : 1U) : (hi ? 3U : 2U);
}

__device__ __forceinline__ int32_t sm120_e2m1x4_to_i8x4(uint32_t u) {
    const uint32_t sel = u & 0x7777u;
    const uint32_t pos = __byte_perm(0x03020100u, 0x0C080604u, sel);
    const uint32_t neg = __byte_perm(0xFDFEFF00u, 0xF4F8FAFCu, sel);
    const uint32_t s =
        ((u & 0x0008u) >> 3) | ((u & 0x0080u) << 1) |
        ((u & 0x0800u) << 5) | ((u & 0x8000u) << 9);
    const uint32_t mask = s * 0xFFu;
    return static_cast<int32_t>((pos & ~mask) | (neg & mask));
}

// ============================================================================
// Pure-Integer PRMT/LUT INT8 -> FP4 E2M1 + UE4M3 & Dyadic SR Epilogue Primitives
// (Zero I2F / Zero f32_to_bf16_rn)
// ============================================================================

__device__ __forceinline__ uint8_t sm120_i8_to_e2m1_nib_shifted(int8_t w, uint32_t s_shift) {
    const int32_t wi = static_cast<int32_t>(w);
    const uint32_t sign = (wi < 0) ? 8U : 0U;
    const uint32_t aw = static_cast<uint32_t>(wi < 0 ? -wi : wi);
    uint32_t q2 = (s_shift == 0U) ? (aw << 1U) : ((aw << 1U) + (1U << (s_shift - 1U))) >> s_shift;
    if (q2 > 15U) q2 = 15U;
    const uint32_t mag = static_cast<uint32_t>((0x7777766665443210ULL >> (q2 << 2U)) & 7ULL);
    return static_cast<uint8_t>(sign | mag);
}

__device__ __forceinline__ uint8_t sm120_i8x2_to_e2m1x2_shifted(int8_t w0, int8_t w1, uint32_t s_shift) {
    return static_cast<uint8_t>(
        sm120_i8_to_e2m1_nib_shifted(w0, s_shift) |
        (static_cast<uint32_t>(sm120_i8_to_e2m1_nib_shifted(w1, s_shift)) << 4U));
}

__device__ __forceinline__ uint16_t sm120_i8x4_small_to_e2m1x4_prmt(uint32_t w4) {
    const uint32_t s0 = (w4 & 0x00000080U) ? 8U : 0U;
    const uint32_t s1 = (w4 & 0x00008000U) ? 8U : 0U;
    const uint32_t s2 = (w4 & 0x00800000U) ? 8U : 0U;
    const uint32_t s3 = (w4 & 0x80000000U) ? 8U : 0U;
    const int32_t a0 = static_cast<int8_t>(w4 & 0xFFU);
    const int32_t a1 = static_cast<int8_t>((w4 >> 8U) & 0xFFU);
    const int32_t a2 = static_cast<int8_t>((w4 >> 16U) & 0xFFU);
    const int32_t a3 = static_cast<int8_t>((w4 >> 24U) & 0xFFU);
    const uint32_t m0 = min(7U, static_cast<uint32_t>(a0 < 0 ? -a0 : a0));
    const uint32_t m1 = min(7U, static_cast<uint32_t>(a1 < 0 ? -a1 : a1));
    const uint32_t m2 = min(7U, static_cast<uint32_t>(a2 < 0 ? -a2 : a2));
    const uint32_t m3 = min(7U, static_cast<uint32_t>(a3 < 0 ? -a3 : a3));
    const uint32_t sel = m0 | (m1 << 4U) | (m2 << 8U) | (m3 << 12U);
    const uint32_t mapped = __byte_perm(0x05040200U, 0x07070706U, sel);
    const uint32_t n0 = (mapped & 7U) | s0;
    const uint32_t n1 = ((mapped >> 8U) & 7U) | s1;
    const uint32_t n2 = ((mapped >> 16U) & 7U) | s2;
    const uint32_t n3 = ((mapped >> 24U) & 7U) | s3;
    return static_cast<uint16_t>(n0 | (n1 << 4U) | (n2 << 8U) | (n3 << 12U));
}

__device__ __forceinline__ uint32_t sm120_i8_amax_to_e2m1_shift(uint32_t amax_i) {
    return (amax_i <= 6U) ? 0U : (amax_i <= 12U) ? 1U : (amax_i <= 24U) ? 2U : (amax_i <= 48U) ? 3U : (amax_i <= 96U) ? 4U : 5U;
}

__device__ __forceinline__ uint8_t sm120_f32_bits_to_ue4m3_signed(uint32_t u, uint32_t s_shift, uint8_t& sign_xor) {
    sign_xor = (u & 0x80000000U) ? 0x88U : 0U;
    const uint32_t e8 = (u >> 23U) & 0xFFU;
    const uint32_t m23 = u & 0x7FFFFFU;
    if (e8 == 0U) return 0U;
    int32_t e4 = static_cast<int32_t>(e8) - 120 + static_cast<int32_t>(s_shift);
    if (e4 >= 15) return 0x7EU;
    if (e4 >= 1) {
        uint32_t m3 = (m23 + 0x80000U) >> 20U;
        if (m3 >= 8U) { e4 += 1; m3 = 0U; }
        const uint32_t mag = (static_cast<uint32_t>(e4) << 3U) | m3;
        return static_cast<uint8_t>(mag > 0x7EU ? 0x7EU : mag);
    }
    const int32_t sub_sh = 21 - e4;
    if (sub_sh >= 25) return 0U;
    const uint32_t mant24 = 0x800000U | m23;
    const uint32_t m_sub = (mant24 + (1U << (sub_sh - 1))) >> sub_sh;
    return static_cast<uint8_t>(m_sub > 8U ? 8U : m_sub);
}

__device__ __forceinline__ uint8_t sm120_f16_bits_to_ue4m3_signed(uint16_t h, uint32_t s_shift, uint8_t& sign_xor) {
    const uint32_t e5 = (static_cast<uint32_t>(h) >> 10U) & 0x1FU;
    if (e5 == 0U) { sign_xor = 0U; return 0U; }
    const uint32_t u = ((static_cast<uint32_t>(h) & 0x8000U) << 16U)
                     | ((e5 + 112U) << 23U)
                     | ((static_cast<uint32_t>(h) & 0x3FFU) << 13U);
    return sm120_f32_bits_to_ue4m3_signed(u, s_shift, sign_xor);
}

__device__ __forceinline__ uint8_t sm120_e8m0_to_ue4m3(uint8_t e8, uint32_t s_shift) {
    if (e8 == 0U) return 0U;
    const int32_t e4 = static_cast<int32_t>(e8) - 120 + static_cast<int32_t>(s_shift);
    if (e4 >= 15) return 0x7EU;
    if (e4 >= 1) return static_cast<uint8_t>(static_cast<uint32_t>(e4) << 3U);
    if (e4 == 0) return 4U;
    if (e4 == -1) return 2U;
    if (e4 == -2) return 1U;
    return 0U;
}

__device__ __forceinline__ uint32_t sm120_sr_hash_u32(uint32_t seed, uint32_t idx) {
    uint32_t x = seed ^ (idx * 0x9E3779B9U);
    x ^= x >> 16U;
    x *= 0x85EBCA6BU;
    x ^= x >> 13U;
    x *= 0xC2B2AE35U;
    x ^= x >> 16U;
    return x;
}

__device__ __forceinline__ int8_t sm120_dyadic_sr_i32_to_i8(
    int32_t acc, int32_t dyadic_m, int32_t dyadic_shift, uint32_t rand_lo, uint32_t rand_hi = 0U) {
    const int64_t prod = static_cast<int64_t>(acc) * static_cast<int64_t>(dyadic_m);
    const int32_t sh = (dyadic_shift < 1) ? 1 : (dyadic_shift > 62 ? 62 : dyadic_shift);
    int64_t dither;
    if (sh <= 32) {
        const uint32_t mask = (sh == 32) ? 0xFFFFFFFFU : ((1U << sh) - 1U);
        dither = static_cast<int64_t>(rand_lo & mask);
    } else {
        const uint64_t r64 = (static_cast<uint64_t>(rand_hi) << 32U) | static_cast<uint64_t>(rand_lo);
        const uint64_t mask64 = (1ULL << sh) - 1ULL;
        dither = static_cast<int64_t>(r64 & mask64);
    }
    const int64_t q = (prod + dither) >> sh;
    return static_cast<int8_t>(q < -127LL ? -127LL : (q > 127LL ? 127LL : q));
}

__device__ __forceinline__ uint32_t sm120_dyadic_sr_i32x4_to_i8x4(
    int32_t a0, int32_t a1, int32_t a2, int32_t a3,
    int32_t dyadic_m, int32_t dyadic_shift, uint32_t prng_seed, uint32_t base_idx) {
    const uint32_t h0 = sm120_sr_hash_u32(prng_seed, base_idx);
    const uint32_t h1 = sm120_sr_hash_u32(prng_seed, base_idx + 1U);
    const uint32_t h2 = sm120_sr_hash_u32(prng_seed, base_idx + 2U);
    const uint32_t h3 = sm120_sr_hash_u32(prng_seed, base_idx + 3U);
    const uint32_t q0 = static_cast<uint8_t>(sm120_dyadic_sr_i32_to_i8(a0, dyadic_m, dyadic_shift, h0, h1));
    const uint32_t q1 = static_cast<uint8_t>(sm120_dyadic_sr_i32_to_i8(a1, dyadic_m, dyadic_shift, h1, h2));
    const uint32_t q2 = static_cast<uint8_t>(sm120_dyadic_sr_i32_to_i8(a2, dyadic_m, dyadic_shift, h2, h3));
    const uint32_t q3 = static_cast<uint8_t>(sm120_dyadic_sr_i32_to_i8(a3, dyadic_m, dyadic_shift, h3, h0));
    return q0 | (q1 << 8U) | (q2 << 16U) | (q3 << 24U);
}

__device__ __forceinline__ int32_t sm120_f32_to_fixed_i32(float x, int32_t frac_bits) {
    const uint32_t u = __float_as_uint(x);
    const int32_t exp = static_cast<int32_t>((u >> 23U) & 0xFFU) - 127;
    const uint32_t mant = (u & 0x7FFFFFU) | 0x800000U;
    const int32_t sh = 23 - frac_bits - exp;
    int32_t mag = 0;
    if (exp > -127) {
        if (sh >= 31) mag = 0;
        else if (sh >= 0) mag = static_cast<int32_t>(mant >> sh);
        else if (sh > -8) {
            const uint32_t shifted = mant << static_cast<uint32_t>(-sh);
            mag = (shifted > 0x7FFFFFFFU) ? 0x7FFFFFFF : static_cast<int32_t>(shifted);
        } else {
            mag = 0x7FFFFFFF;
        }
    }
    return (u & 0x80000000U) ? -mag : mag;
}

__device__ __forceinline__ float sm120_u32_to_f32_no_i2f(uint32_t m) {
    if (m == 0U) return 0.0f;
    const int lz = __clz(m);
    uint32_t exp = static_cast<uint32_t>(158 - lz);
    const uint32_t norm = m << lz;
    uint32_t mant_r = (norm >> 8U) + ((norm >> 7U) & 1U);
    if (mant_r >= 0x01000000U) { exp += 1U; mant_r >>= 1U; }
    return __uint_as_float((exp << 23U) | (mant_r & 0x7FFFFFU));
}

__device__ __forceinline__ float sm120_i22_to_f32_no_i2f(int32_t v) {
    return __uint_as_float(0x4B400000U + static_cast<uint32_t>(v)) - 12582912.0f;
}

__device__ __forceinline__ float sm120_i32_to_f32_no_i2f(int32_t v) {
    const float hi_f = __uint_as_float(0x53000000U | static_cast<uint32_t>((v >> 16) + 32768)) - 551903297536.0f;
    const float lo_f = __uint_as_float(0x4B000000U | (static_cast<uint32_t>(v) & 0xFFFFU)) - 8388608.0f;
    return hi_f + lo_f;
}

__device__ __forceinline__ float sm120_dyadic_inv_scale_f32(int32_t dyadic_m, int32_t dyadic_shift) {
    if (dyadic_m <= 0) return 0.0f;
    const int32_t sh_cl = (dyadic_shift < -126) ? -126 : (dyadic_shift > 127 ? 127 : dyadic_shift);
    const float pow2_f = __uint_as_float(static_cast<uint32_t>(127 + sh_cl) << 23U);
    return pow2_f / sm120_u32_to_f32_no_i2f(static_cast<uint32_t>(dyadic_m));
}

// ============================================================================
// Zero-I2F / Zero-F2I Blackwell SM 120 MXFP8 / MXFP4 & Wire SR Primitives
// ============================================================================

__device__ __forceinline__ uint8_t sm120_i8_to_e4m3_no_i2f(int8_t v) {
    const int32_t vi = static_cast<int32_t>(v);
    const uint32_t sign = (vi < 0) ? 0x80U : 0U;
    const uint32_t av = static_cast<uint32_t>(vi < 0 ? -vi : vi);
    if (av == 0U) return 0U;
    const uint32_t b = 31U - static_cast<uint32_t>(__clz(av));
    uint32_t e4 = b + 7U;
    uint32_t m3;
    if (b <= 3U) {
        m3 = (av << (3U - b)) & 7U;
    } else {
        const uint32_t sh = b - 3U;
        const uint32_t q = av >> sh;
        const uint32_t rem = av & ((1U << sh) - 1U);
        const uint32_t half = 1U << (sh - 1U);
        const uint32_t inc = (rem > half || (rem == half && (q & 1U) != 0U)) ? 1U : 0U;
        const uint32_t qr = q + inc;
        if (qr >= 16U) { e4 += 1U; m3 = 0U; }
        else { m3 = qr & 7U; }
    }
    return static_cast<uint8_t>(sign | (e4 << 3U) | m3);
}

__device__ __forceinline__ uint32_t sm120_i8x4_to_e4m3x4_no_i2f(uint32_t w4) {
    const uint32_t b0 = sm120_i8_to_e4m3_no_i2f(static_cast<int8_t>(w4 & 0xFFU));
    const uint32_t b1 = sm120_i8_to_e4m3_no_i2f(static_cast<int8_t>((w4 >> 8U) & 0xFFU));
    const uint32_t b2 = sm120_i8_to_e4m3_no_i2f(static_cast<int8_t>((w4 >> 16U) & 0xFFU));
    const uint32_t b3 = sm120_i8_to_e4m3_no_i2f(static_cast<int8_t>((w4 >> 24U) & 0xFFU));
    return b0 | (b1 << 8U) | (b2 << 16U) | (b3 << 24U);
}

__device__ __forceinline__ uint32_t sm120_e2m1x4_packed16_to_mxf8f6f4_b32(uint32_t pk16) {
    return ((pk16 & 0x000FU) << 2U)
         | ((pk16 & 0x00F0U) << 6U)
         | ((pk16 & 0x0F00U) << 10U)
         | ((pk16 & 0xF000U) << 14U);
}

__device__ __forceinline__ int8_t sm120_f32_sr_to_i8_no_f2i(float val_scaled, uint32_t rand_u32) {
    const float cl = fmaxf(-127.0f, fminf(127.0f, val_scaled));
    const float dither = __uint_as_float(0x3F800000U | (rand_u32 & 0x007FFFFFU)) - 1.5f;
    const float z = __fadd_rn(cl, dither);
    const uint32_t bits = __float_as_uint(__fadd_rn(z, 12582912.0f));
    const int32_t qi = static_cast<int32_t>(bits - 0x4B400000U);
    return static_cast<int8_t>(qi < -127 ? -127 : (qi > 127 ? 127 : qi));
}

__device__ __forceinline__ uint32_t sm120_f32x4_sr_to_i8x4_no_f2i(
    float v0, float v1, float v2, float v3, uint32_t seed, uint32_t base_idx) {
    const uint32_t q0 = static_cast<uint8_t>(sm120_f32_sr_to_i8_no_f2i(v0, sm120_sr_hash_u32(seed, base_idx)));
    const uint32_t q1 = static_cast<uint8_t>(sm120_f32_sr_to_i8_no_f2i(v1, sm120_sr_hash_u32(seed, base_idx + 1U)));
    const uint32_t q2 = static_cast<uint8_t>(sm120_f32_sr_to_i8_no_f2i(v2, sm120_sr_hash_u32(seed, base_idx + 2U)));
    const uint32_t q3 = static_cast<uint8_t>(sm120_f32_sr_to_i8_no_f2i(v3, sm120_sr_hash_u32(seed, base_idx + 3U)));
    return q0 | (q1 << 8U) | (q2 << 16U) | (q3 << 24U);
}

__device__ __forceinline__ void sm120_ue8m0_dyadic_scale_from_amax_u32(
    uint32_t amax_u32, float& o_sc, float& inv_sc) {
    if (amax_u32 <= 0x2B800000U) {
        o_sc = 1.0f;
        inv_sc = 0.0f;
        return;
    }
    const uint32_t e_unb = (amax_u32 >> 23U) & 0xFFU;
    const uint32_t m2 = (amax_u32 >> 21U) & 3U;
    const uint32_t exp_sc = (e_unb > 7U) ? (e_unb - 6U) : 1U;
    const uint32_t exp_inv = (exp_sc < 253U) ? (254U - exp_sc) : 1U;
    static constexpr float kInvM[4] = { 1.5625f, 1.3125f, 1.125f, 0.984375f };
    static constexpr float kScM[4]  = { 0.64f, 0.7619047619047619f, 0.8888888888888888f, 1.0158730158730158f };
    o_sc = __uint_as_float(exp_sc << 23U) * kScM[m2];
    inv_sc = __uint_as_float(exp_inv << 23U) * kInvM[m2];
}

__device__ __forceinline__ uint32_t sm120_i32_dyadic_shift_from_amax_u32(uint32_t amax_u32) {
    return (amax_u32 <= 127U) ? 0U : (25U - static_cast<uint32_t>(__clz(amax_u32)));
}

__device__ __forceinline__ uint32_t sm120_warp_reduce_max_u32(uint32_t v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = max(v, __shfl_xor_sync(0xFFFFFFFFU, v, offset));
    }
    return v;
}

__device__ __forceinline__ float sm120_f32_swiglu_clamped(float gate, float up, float limit) {
    const float g = (limit > 0.0f) ? fminf(gate, limit) : gate;
    const float u = (limit > 0.0f) ? fmaxf(-limit, fminf(limit, up)) : up;
    if (g < -80.0f) return 0.0f;
    return (g * __frcp_rn(1.0f + __expf(-g))) * u;
}

__device__ __forceinline__ uint32_t sm120_atom_add_acq_rel_gpu_u32(uint32_t* ptr, uint32_t val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint32_t old_v = 0U;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
                 : "=r"(old_v) : "l"(static_cast<unsigned long long>(__cvta_generic_to_global(ptr))), "r"(val) : "memory");
    return old_v;
#else
    __threadfence();
    const uint32_t old_v = atomicAdd(ptr, val);
    __threadfence();
    return old_v;
#endif
}

__device__ __forceinline__ void sm120_fwht64_i8_pair_to_i8_blk_no_i2f(
    int8_t a0, int8_t a1, uint64_t rad_mask, unsigned int lane,
    int8_t& q0_out, int8_t& q1_out, float& blk_scale_out) {
    int32_t x0 = static_cast<int32_t>(a0);
    int32_t x1 = static_cast<int32_t>(a1);
    if (rad_mask != 0ULL) {
        if ((rad_mask >> (lane * 2U)) & 1ULL) x0 = -x0;
        if ((rad_mask >> (lane * 2U + 1U)) & 1ULL) x1 = -x1;
    }
    const int32_t s = x0 + x1;
    const int32_t d = x0 - x1;
    x0 = s;
    x1 = d;
    #pragma unroll
    for (unsigned int mask = 1U; mask <= 16U; mask <<= 1U) {
        const int32_t ox0 = __shfl_xor_sync(0xFFFFFFFFU, x0, static_cast<int>(mask));
        const int32_t ox1 = __shfl_xor_sync(0xFFFFFFFFU, x1, static_cast<int>(mask));
        const bool hi = (lane & mask) != 0U;
        x0 = hi ? (ox0 - x0) : (x0 + ox0);
        x1 = hi ? (ox1 - x1) : (x1 + ox1);
    }
    const uint32_t ax0 = static_cast<uint32_t>(x0 < 0 ? -x0 : x0);
    const uint32_t ax1 = static_cast<uint32_t>(x1 < 0 ? -x1 : x1);
    uint32_t am = (ax0 > ax1) ? ax0 : ax1;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        am = max(am, __shfl_xor_sync(0xFFFFFFFFU, am, off));
    }
    const uint32_t sh = (am <= 127U) ? 0U : (25U - static_cast<uint32_t>(__clz(am)));
    int32_t q0, q1;
    if (sh == 0U) {
        q0 = x0;
        q1 = x1;
    } else {
        const int32_t rnd = 1 << (sh - 1U);
        q0 = (x0 >= 0) ? ((x0 + rnd) >> sh) : -(((-x0) + rnd) >> sh);
        q1 = (x1 >= 0) ? ((x1 + rnd) >> sh) : -(((-x1) + rnd) >> sh);
    }
    q0_out = static_cast<int8_t>(q0 < -127 ? -127 : (q0 > 127 ? 127 : q0));
    q1_out = static_cast<int8_t>(q1 < -127 ? -127 : (q1 > 127 ? 127 : q1));
    blk_scale_out = __uint_as_float((124U + sh) << 23U);
}

// ============================================================================
// System-Scope Memory Ordering & Virtual-Channel Completion Signaling
// ============================================================================

__device__ __forceinline__ unsigned long long to_global_addr(const void* ptr) {
#if defined(__CUDA_ARCH__)
    return static_cast<unsigned long long>(__cvta_generic_to_global(ptr));
#else
    return static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(ptr));
#endif
}

__device__ __forceinline__ void st_release_sys_u32(uint32_t* ptr, uint32_t val) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(to_global_addr(ptr)), "r"(val) : "memory");
}

__device__ __forceinline__ uint32_t ld_acquire_sys_u32(const uint32_t* ptr) {
    uint32_t val = 0U;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(to_global_addr(ptr)) : "memory");
    return val;
}

__device__ __forceinline__ void signal_vc_last_cta(
    const uint32_t* __restrict__ dev_seq, uint32_t* __restrict__ dev_done, uint32_t* __restrict__ peer_flag,
    int32_t vc_id, int64_t* __restrict__ peer_count_dst = nullptr, int64_t peer_count_val = 0) {
    __syncthreads();
    if (threadIdx.x != 0 || threadIdx.y != 0) return;
    __threadfence_system();
    if (!peer_flag || !dev_seq || !dev_done) return;
    const uint32_t total = gridDim.x * gridDim.y * gridDim.z;
    const uint32_t target = dev_seq[vc_id] + 1U;
    if (atomicAdd(&dev_done[vc_id], 1U) == total - 1U) {
        dev_done[vc_id] = 0U;
        if (peer_count_dst) *peer_count_dst = peer_count_val;
        __threadfence_system();
        st_release_sys_u32(&peer_flag[vc_id], target);
    }
}

// ============================================================================
// SM 120 Zero-I2F Sub-4 Register-Direct Decode & DP4A Primitives
// ============================================================================

__device__ __forceinline__ int32_t sm120_dp4a_s32(uint32_t a, uint32_t b, int32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
    int32_t d;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
#else
    int32_t d = c;
    d += static_cast<int32_t>(static_cast<int8_t>(a & 0xFFU)) * static_cast<int32_t>(static_cast<int8_t>(b & 0xFFU));
    d += static_cast<int32_t>(static_cast<int8_t>((a >> 8U) & 0xFFU)) * static_cast<int32_t>(static_cast<int8_t>((b >> 8U) & 0xFFU));
    d += static_cast<int32_t>(static_cast<int8_t>((a >> 16U) & 0xFFU)) * static_cast<int32_t>(static_cast<int8_t>((b >> 16U) & 0xFFU));
    d += static_cast<int32_t>(static_cast<int8_t>((a >> 24U) & 0xFFU)) * static_cast<int32_t>(static_cast<int8_t>((b >> 24U) & 0xFFU));
    return d;
#endif
}

__device__ __forceinline__ void sm120_preload_trit5_lut_mul16_smem(
    uint32_t* s_t5lut, int32_t tid, int32_t threads) {
    for (int32_t b = tid; b < 243; b += threads) {
        const uint32_t v = static_cast<uint32_t>(b);
        const uint32_t q1 = (v * 171U) >> 9U;
        const uint32_t t0 = v - q1 * 3U;
        const uint32_t q2 = (q1 * 171U) >> 9U;
        const uint32_t t1 = q1 - q2 * 3U;
        const uint32_t q3 = (q2 * 171U) >> 9U;
        const uint32_t t2 = q2 - q3 * 3U;
        const uint32_t t4 = (q3 * 171U) >> 9U;
        const uint32_t t3 = q3 - t4 * 3U;
        const uint32_t w0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>((static_cast<int32_t>(t0) - 1) * 16)));
        const uint32_t w1 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>((static_cast<int32_t>(t1) - 1) * 16)));
        const uint32_t w2 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>((static_cast<int32_t>(t2) - 1) * 16)));
        const uint32_t w3 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>((static_cast<int32_t>(t3) - 1) * 16)));
        const uint32_t w4 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>((static_cast<int32_t>(t4) - 1) * 16)));
        s_t5lut[b] = w0 | (w1 << 8U) | (w2 << 16U) | (w3 << 24U) | ((w4 >> 4U) & 0x0FU);
    }
}

__device__ __forceinline__ void sm120_trit5_decode_half0_mul16(
    const uint8_t* row13, const uint32_t* s_t5lut, uint32_t w[8]) {
    const uint32_t e0 = s_t5lut[min(242U, static_cast<uint32_t>(row13[0]))];
    const uint32_t e1 = s_t5lut[min(242U, static_cast<uint32_t>(row13[1]))];
    const uint32_t e2 = s_t5lut[min(242U, static_cast<uint32_t>(row13[2]))];
    const uint32_t e3 = s_t5lut[min(242U, static_cast<uint32_t>(row13[3]))];
    const uint32_t e4 = s_t5lut[min(242U, static_cast<uint32_t>(row13[4]))];
    const uint32_t e5 = s_t5lut[min(242U, static_cast<uint32_t>(row13[5]))];
    const uint32_t e6 = s_t5lut[min(242U, static_cast<uint32_t>(row13[6]))];
    const uint32_t l0 = e0 & 0xFFFFFFF0U, h0 = (e0 << 4U) & 0xF0U;
    const uint32_t l1 = e1 & 0xFFFFFFF0U, h1 = (e1 << 4U) & 0xF0U;
    const uint32_t l2 = e2 & 0xFFFFFFF0U, h2 = (e2 << 4U) & 0xF0U;
    const uint32_t l3 = e3 & 0xFFFFFFF0U, h3 = (e3 << 4U) & 0xF0U;
    const uint32_t l4 = e4 & 0xFFFFFFF0U, h4 = (e4 << 4U) & 0xF0U;
    const uint32_t l5 = e5 & 0xFFFFFFF0U, h5 = (e5 << 4U) & 0xF0U;
    const uint32_t l6 = e6 & 0xFFFFFFF0U;
    w[0] = l0;
    w[1] = __byte_perm(h0, l1, 0x6540U);
    w[2] = __byte_perm(__byte_perm(l1, h1, 0x0043U), l2, 0x5410U);
    w[3] = __byte_perm(__byte_perm(l2, h2, 0x0432U), l3, 0x4210U);
    w[4] = __byte_perm(l3, h3, 0x4321U);
    w[5] = l4;
    w[6] = __byte_perm(h4, l5, 0x6540U);
    w[7] = __byte_perm(__byte_perm(l5, h5, 0x0043U), l6, 0x5410U);
}

__device__ __forceinline__ void sm120_trit5_decode_half1_mul16(
    const uint8_t* row13, const uint32_t* s_t5lut, uint32_t w[8]) {
    const uint32_t e6  = s_t5lut[min(242U, static_cast<uint32_t>(row13[6]))];
    const uint32_t e7  = s_t5lut[min(242U, static_cast<uint32_t>(row13[7]))];
    const uint32_t e8  = s_t5lut[min(242U, static_cast<uint32_t>(row13[8]))];
    const uint32_t e9  = s_t5lut[min(242U, static_cast<uint32_t>(row13[9]))];
    const uint32_t e10 = s_t5lut[min(242U, static_cast<uint32_t>(row13[10]))];
    const uint32_t e11 = s_t5lut[min(242U, static_cast<uint32_t>(row13[11]))];
    const uint32_t e12 = s_t5lut[min(242U, static_cast<uint32_t>(row13[12]))];
    const uint32_t l6  = e6  & 0xFFFFFFF0U, h6  = (e6  << 4U) & 0xF0U;
    const uint32_t l7  = e7  & 0xFFFFFFF0U, h7  = (e7  << 4U) & 0xF0U;
    const uint32_t l8  = e8  & 0xFFFFFFF0U, h8  = (e8  << 4U) & 0xF0U;
    const uint32_t l9  = e9  & 0xFFFFFFF0U, h9  = (e9  << 4U) & 0xF0U;
    const uint32_t l10 = e10 & 0xFFFFFFF0U, h10 = (e10 << 4U) & 0xF0U;
    const uint32_t l11 = e11 & 0xFFFFFFF0U, h11 = (e11 << 4U) & 0xF0U;
    const uint32_t l12 = e12 & 0xFFFFFFF0U;
    w[0] = __byte_perm(__byte_perm(l6, h6, 0x0432U), l7, 0x4210U);
    w[1] = __byte_perm(l7, h7, 0x4321U);
    w[2] = l8;
    w[3] = __byte_perm(h8, l9, 0x6540U);
    w[4] = __byte_perm(__byte_perm(l9, h9, 0x0043U), l10, 0x5410U);
    w[5] = __byte_perm(__byte_perm(l10, h10, 0x0432U), l11, 0x4210U);
    w[6] = __byte_perm(l11, h11, 0x4321U);
    w[7] = l12;
}

__device__ __forceinline__ uint32_t sm120_trit5_decode_k4_mul16(
    const uint8_t* row13, const uint32_t* s_t5lut, uint32_t k0) {
    const uint32_t g = (k0 * 205U) >> 10U;
    const uint32_t rem = k0 - g * 5U;
    const uint32_t ea = s_t5lut[min(242U, static_cast<uint32_t>(row13[g]))];
    const uint32_t eb = (rem >= 2U) ? s_t5lut[min(242U, static_cast<uint32_t>(row13[g + 1U]))] : 0U;
    const uint32_t lo_a = ea & 0xFFFFFFF0U;
    const uint32_t hi_a = ((ea << 4U) & 0xF0U) | ((eb & 0xFFFFFFF0U) << 8U);
    return (rem == 4U) ? hi_a : __funnelshift_r(lo_a, hi_a, rem << 3U);
}

__device__ __forceinline__ int8_t sm120_trit5_elem_mul16(
    const uint8_t* row13, const uint32_t* s_t5lut, uint32_t k) {
    const uint32_t g = (k * 205U) >> 10U;
    const uint32_t p = k - g * 5U;
    const uint32_t e = s_t5lut[min(242U, static_cast<uint32_t>(row13[g]))];
    if (p == 4U) return static_cast<int8_t>((e << 4U) & 0xF0U);
    return static_cast<int8_t>((e >> (p << 3U)) & 0xF0U);
}

__device__ __forceinline__ uint32_t sm120_lut2b_byte_to_i8x4(uint32_t b, uint32_t lut4_u32) {
    const uint32_t sel = (b & 3U) | (((b >> 2U) & 3U) << 4U) | (((b >> 4U) & 3U) << 8U) | (((b >> 6U) & 3U) << 12U);
    return __byte_perm(lut4_u32, 0U, sel);
}

__device__ __forceinline__ void sm120_lut2b_decode_half(
    const uint8_t* row16, uint32_t lut4_u32, int half, uint32_t w[8]) {
    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(row16) + (half << 1);
    const uint32_t u0 = p32[0], u1 = p32[1];
    w[0] = sm120_lut2b_byte_to_i8x4(u0 & 0xFFU, lut4_u32);
    w[1] = sm120_lut2b_byte_to_i8x4((u0 >> 8U) & 0xFFU, lut4_u32);
    w[2] = sm120_lut2b_byte_to_i8x4((u0 >> 16U) & 0xFFU, lut4_u32);
    w[3] = sm120_lut2b_byte_to_i8x4((u0 >> 24U) & 0xFFU, lut4_u32);
    w[4] = sm120_lut2b_byte_to_i8x4(u1 & 0xFFU, lut4_u32);
    w[5] = sm120_lut2b_byte_to_i8x4((u1 >> 8U) & 0xFFU, lut4_u32);
    w[6] = sm120_lut2b_byte_to_i8x4((u1 >> 16U) & 0xFFU, lut4_u32);
    w[7] = sm120_lut2b_byte_to_i8x4((u1 >> 24U) & 0xFFU, lut4_u32);
}

__device__ __forceinline__ uint32_t sm120_lut2b_decode_k4(
    const uint8_t* row16, uint32_t lut4_u32, uint32_t k0) {
    return sm120_lut2b_byte_to_i8x4(static_cast<uint32_t>(row16[k0 >> 2U]), lut4_u32);
}

__device__ __forceinline__ int8_t sm120_lut2b_elem(
    const uint8_t* row16, uint32_t lut4_u32, uint32_t k) {
    const uint32_t idx = (static_cast<uint32_t>(row16[k >> 2U]) >> ((k & 3U) << 1U)) & 3U;
    return static_cast<int8_t>((lut4_u32 >> (idx << 3U)) & 0xFFU);
}

__device__ __forceinline__ uint32_t sm120_lut3b_12b_to_i8x4(
    uint32_t w12, uint32_t lut8_lo, uint32_t lut8_hi) {
    const uint32_t sel = (w12 & 7U) | (((w12 >> 3U) & 7U) << 4U) | (((w12 >> 6U) & 7U) << 8U) | (((w12 >> 9U) & 7U) << 12U);
    return __byte_perm(lut8_lo, lut8_hi, sel);
}

__device__ __forceinline__ void sm120_lut3b_decode_half(
    const uint8_t* row24, uint32_t lut8_lo, uint32_t lut8_hi, int half, uint32_t w[8]) {
    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(row24) + (half ? 3 : 0);
    const uint32_t u0 = p32[0], u1 = p32[1], u2 = p32[2];
    w[0] = sm120_lut3b_12b_to_i8x4(u0 & 0xFFFU, lut8_lo, lut8_hi);
    w[1] = sm120_lut3b_12b_to_i8x4((u0 >> 12U) & 0xFFFU, lut8_lo, lut8_hi);
    w[2] = sm120_lut3b_12b_to_i8x4((u0 >> 24U) | ((u1 & 0x0FU) << 8U), lut8_lo, lut8_hi);
    w[3] = sm120_lut3b_12b_to_i8x4((u1 >> 4U) & 0xFFFU, lut8_lo, lut8_hi);
    w[4] = sm120_lut3b_12b_to_i8x4((u1 >> 16U) & 0xFFFU, lut8_lo, lut8_hi);
    w[5] = sm120_lut3b_12b_to_i8x4((u1 >> 28U) | ((u2 & 0xFFU) << 4U), lut8_lo, lut8_hi);
    w[6] = sm120_lut3b_12b_to_i8x4((u2 >> 8U) & 0xFFFU, lut8_lo, lut8_hi);
    w[7] = sm120_lut3b_12b_to_i8x4((u2 >> 20U) & 0xFFFU, lut8_lo, lut8_hi);
}

__device__ __forceinline__ uint32_t sm120_lut3b_decode_k4(
    const uint8_t* row24, uint32_t lut8_lo, uint32_t lut8_hi, uint32_t k0) {
    const uint32_t g8 = k0 >> 3U;
    const uint8_t* p = row24 + g8 * 3U;
    const uint32_t b0 = static_cast<uint32_t>(p[0]);
    const uint32_t b1 = static_cast<uint32_t>(p[1]);
    const uint32_t b2 = static_cast<uint32_t>(p[2]);
    const uint32_t w12 = ((k0 & 4U) == 0U) ? (b0 | ((b1 & 0x0FU) << 8U)) : ((b1 >> 4U) | (b2 << 4U));
    return sm120_lut3b_12b_to_i8x4(w12, lut8_lo, lut8_hi);
}

__device__ __forceinline__ int8_t sm120_lut3b_elem(
    const uint8_t* row24, uint32_t lut8_lo, uint32_t lut8_hi, uint32_t k) {
    const uint32_t g8 = k >> 3U;
    const uint32_t p = k & 7U;
    const uint8_t* ptr = row24 + g8 * 3U;
    const uint32_t w24 = static_cast<uint32_t>(ptr[0]) | (static_cast<uint32_t>(ptr[1]) << 8U) | (static_cast<uint32_t>(ptr[2]) << 16U);
    const uint32_t idx = (w24 >> (p * 3U)) & 7U;
    return static_cast<int8_t>(__byte_perm(lut8_lo, lut8_hi, idx) & 0xFFU);
}

__device__ __forceinline__ uint32_t sm120_sparse_override_k4(
    uint32_t w4, uint32_t k0, uint32_t j_s, int8_t v_s) {
    const uint32_t d = j_s - k0;
    const uint32_t sh = (d & 3U) << 3U;
    const uint32_t mask = (d < 4U) ? (0xFFU << sh) : 0U;
    const uint32_t val = static_cast<uint32_t>(static_cast<uint8_t>(v_s)) << sh;
    return (w4 & ~mask) | (val & mask);
}

__device__ __forceinline__ void sm120_swar_tans_decode_row64_mul(
    const uint32_t* words4, uint32_t state4, const uint32_t* s_tans_lut, int32_t w_mul, uint32_t w[16]) {
    uint32_t st0 = state4 & 0xFFU, st1 = (state4 >> 8U) & 0xFFU, st2 = (state4 >> 16U) & 0xFFU, st3 = (state4 >> 24U) & 0xFFU;
    uint32_t bp0 = 0U, bp1 = 0U, bp2 = 0U, bp3 = 0U;
    const uint32_t b0 = words4[0], b1 = words4[1], b2 = words4[2], b3 = words4[3];
    #pragma unroll
    for (int step = 0; step < 16; ++step) {
        const uint32_t e0 = s_tans_lut[st0 & 31U];
        const uint32_t e1 = s_tans_lut[st1 & 31U];
        const uint32_t e2 = s_tans_lut[st2 & 31U];
        const uint32_t e3 = s_tans_lut[st3 & 31U];
        const uint32_t nb0 = (e0 >> 8U) & 0xFFU, nb1 = (e1 >> 8U) & 0xFFU, nb2 = (e2 >> 8U) & 0xFFU, nb3 = (e3 >> 8U) & 0xFFU;
        st0 = ((e0 >> 16U) & 0xFFU) + (__funnelshift_r(b0, 0U, bp0 & 31U) & ((1U << nb0) - 1U)); bp0 += nb0;
        st1 = ((e1 >> 16U) & 0xFFU) + (__funnelshift_r(b1, 0U, bp1 & 31U) & ((1U << nb1) - 1U)); bp1 += nb1;
        st2 = ((e2 >> 16U) & 0xFFU) + (__funnelshift_r(b2, 0U, bp2 & 31U) & ((1U << nb2) - 1U)); bp2 += nb2;
        st3 = ((e3 >> 16U) & 0xFFU) + (__funnelshift_r(b3, 0U, bp3 & 31U) & ((1U << nb3) - 1U)); bp3 += nb3;
        const uint32_t q0 = static_cast<uint8_t>(static_cast<int8_t>((static_cast<int32_t>(e0 & 0xFFU) - 1) * w_mul));
        const uint32_t q1 = static_cast<uint8_t>(static_cast<int8_t>((static_cast<int32_t>(e1 & 0xFFU) - 1) * w_mul));
        const uint32_t q2 = static_cast<uint8_t>(static_cast<int8_t>((static_cast<int32_t>(e2 & 0xFFU) - 1) * w_mul));
        const uint32_t q3 = static_cast<uint8_t>(static_cast<int8_t>((static_cast<int32_t>(e3 & 0xFFU) - 1) * w_mul));
        w[step] = q0 | (q1 << 8U) | (q2 << 16U) | (q3 << 24U);
    }
}

// ============================================================================
// Block-64 UE8M0, Q1.14 RoPE, Zero-F2I Opt-SR & Fast RSQRT Primitives
// ============================================================================

__device__ __forceinline__ float sm120_ue8m0_to_f32(uint8_t e8) {
    return (e8 == 0U) ? 0.0f : __uint_as_float(static_cast<uint32_t>(e8) << 23U);
}

__device__ __forceinline__ void sm120_amax_to_ue8m0_inv(
    float amax, uint8_t& exp_u8, float& inv_s) {
    if (!(amax > 1e-30f)) {
        exp_u8 = 0U;
        inv_s = 0.0f;
        return;
    }
    const uint32_t sc_u = __float_as_uint(fmaxf(amax * (1.0f / 127.0f), 1.17549435e-38f));
    const uint32_t raw_e = ((sc_u + 0x007FFFFFU) >> 23U) & 0xFFU;
    const uint32_t exp_u = (raw_e < 1U) ? 1U : ((raw_e > 253U) ? 253U : raw_e);
    exp_u8 = static_cast<uint8_t>(exp_u);
    inv_s = __uint_as_float((254U - exp_u) << 23U);
}

__device__ __forceinline__ int8_t sm120_f32_rn_to_i8_no_f2i(float val_scaled) {
    const float cl = fmaxf(-127.0f, fminf(127.0f, val_scaled));
    const uint32_t bits = __float_as_uint(__fadd_rn(cl, 12582912.0f));
    const int32_t qi = static_cast<int32_t>(bits - 0x4B400000U);
    return static_cast<int8_t>(qi < -127 ? -127 : (qi > 127 ? 127 : qi));
}

__device__ __forceinline__ int8_t sm120_f32_opt_sr_to_i8_no_f2i(
    float val_scaled, uint32_t prng_seed, uint32_t rand_u32) {
    return (prng_seed == 0U)
        ? sm120_f32_rn_to_i8_no_f2i(val_scaled)
        : sm120_f32_sr_to_i8_no_f2i(val_scaled, rand_u32);
}

__device__ __forceinline__ float sm120_q14_to_f32(int16_t v) {
    return fmaf(__uint_as_float(0x4B400000U + static_cast<uint32_t>(static_cast<int32_t>(v))), 6.103515625e-5f, -768.0f);
}

__device__ __forceinline__ float sm120_rsqrtf_approx(float x) {
    float y;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(fmaxf(x, 1.17549435e-38f)));
    return y;
}

// ============================================================================
// Pass #5: Bitplane-Ternary (bitplane2) Zero-LUT LOP3 Register Decode
// Row layout (16B = 1 uint4): [pos_u64 (lo, hi), neg_u64 (lo, hi)], (pos & neg) == 0.
// ============================================================================

__device__ __forceinline__ uint32_t sm120_bitplane2_nibble_to_i8x4(
    uint32_t p4, uint32_t n4, int32_t w_mul) {
    const uint32_t nm = (n4 * 0x00204081U) & 0x01010101U;
    if (w_mul == 16) {
        const uint32_t p_raw = p4 * 0x02040810U;
        const uint32_t n_val = nm * 0xF0U;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 500)
        uint32_t out;
        asm("lop3.b32 %0, %1, %2, %3, 0xEA;\n" : "=r"(out) : "r"(p_raw), "r"(0x10101010U), "r"(n_val));
        return out;
#else
        return (p_raw & 0x10101010U) | n_val;
#endif
    }
    const uint32_t p_raw = p4 * 0x00204081U;
    const uint32_t n_val = nm * 0xFFU;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 500)
    uint32_t out;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;\n" : "=r"(out) : "r"(p_raw), "r"(0x01010101U), "r"(n_val));
    return out;
#else
    return (p_raw & 0x01010101U) | n_val;
#endif
}

__device__ __forceinline__ void sm120_bitplane2_decode_half(
    const uint8_t* row16, int half, int32_t w_mul, uint32_t w[8]) {
    const uint4 u = *reinterpret_cast<const uint4*>(row16);
    const uint32_t pos = (half == 0) ? u.x : u.y;
    const uint32_t neg = (half == 0) ? u.z : u.w;
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        w[g] = sm120_bitplane2_nibble_to_i8x4((pos >> (g << 2)) & 0xFU, (neg >> (g << 2)) & 0xFU, w_mul);
    }
}

__device__ __forceinline__ uint32_t sm120_bitplane2_decode_k4(
    const uint8_t* row16, uint32_t k0, int32_t w_mul) {
    const uint32_t* u32 = reinterpret_cast<const uint32_t*>(row16);
    const uint32_t hi = (k0 >> 5U) & 1U;
    const uint32_t sh = k0 & 31U;
    return sm120_bitplane2_nibble_to_i8x4((u32[hi] >> sh) & 0xFU, (u32[2U + hi] >> sh) & 0xFU, w_mul);
}

__device__ __forceinline__ int8_t sm120_bitplane2_elem(
    const uint8_t* row16, uint32_t k, int32_t w_mul) {
    const uint32_t* u32 = reinterpret_cast<const uint32_t*>(row16);
    const uint32_t hi = (k >> 5U) & 1U;
    const uint32_t bit = k & 31U;
    const int32_t p = static_cast<int32_t>((u32[hi] >> bit) & 1U);
    const int32_t n = static_cast<int32_t>((u32[2U + hi] >> bit) & 1U);
    return static_cast<int8_t>((p - n) * w_mul);
}

// ============================================================================
// TQ1_0 Zero-LUT Packed 5-Trit/Byte ((x * 3) >> 8) SWAR Register Decode
// Row layout (13 B per 64 weights, exact trit5 footprint):
//   q = t0*81 + t1*27 + t2*9 + t3*3 + t4 in [0, 242], b = (q*256 + 242) / 243.
// Zero shared-memory LUT, zero ld.shared, zero I2F / F2I.
// ============================================================================

__device__ __forceinline__ uint32_t sm120_tq1_0_trits4_to_i8x4(
    uint32_t q4, int32_t w_mul) {
    if (w_mul == 16) {
        return ((q4 << 4U) + 0x70707070U) ^ 0x80808080U;
    }
    return (q4 + 0x7F7F7F7FU) ^ 0x80808080U;
}

__device__ __forceinline__ void sm120_tq1_0_decode_pair_trits(
    uint32_t b0, uint32_t b1,
    uint32_t& lo0, uint32_t& h0,
    uint32_t& lo1, uint32_t& h1) {
    uint32_t u = (b0 & 0xFFU) | ((b1 & 0xFFU) << 16U);
    u = u + (u << 1U);
    const uint32_t r0 = u;
    u &= 0x00FF00FFU; u = u + (u << 1U);
    const uint32_t r1 = u;
    u &= 0x00FF00FFU; u = u + (u << 1U);
    const uint32_t r2 = u;
    u &= 0x00FF00FFU; u = u + (u << 1U);
    const uint32_t r3 = u;
    u &= 0x00FF00FFU; u = u + (u << 1U);
    const uint32_t r4 = u;
    const uint32_t p01 = __byte_perm(r0, r1, 0x7351U);
    const uint32_t p23 = __byte_perm(r2, r3, 0x7351U);
    lo0 = __byte_perm(p01, p23, 0x5410U);
    lo1 = __byte_perm(p01, p23, 0x7632U);
    h0 = (r4 >> 8U) & 0xFFU;
    h1 = r4 >> 24U;
}

__device__ __forceinline__ void sm120_tq1_0_decode_half0(
    const uint8_t* row13, int32_t w_mul, uint32_t w[8]) {
    uint32_t l0, h0, l1, h1, l2, h2, l3, h3, l4, h4, l5, h5;
    sm120_tq1_0_decode_pair_trits(
        static_cast<uint32_t>(row13[0]), static_cast<uint32_t>(row13[1]), l0, h0, l1, h1);
    sm120_tq1_0_decode_pair_trits(
        static_cast<uint32_t>(row13[2]), static_cast<uint32_t>(row13[3]), l2, h2, l3, h3);
    sm120_tq1_0_decode_pair_trits(
        static_cast<uint32_t>(row13[4]), static_cast<uint32_t>(row13[5]), l4, h4, l5, h5);
    uint32_t x6 = static_cast<uint32_t>(row13[6]);
    x6 = x6 + (x6 << 1U);
    const uint32_t t60 = x6 >> 8U;
    x6 &= 0xFFU;
    x6 = x6 + (x6 << 1U);
    const uint32_t l6 = t60 | ((x6 >> 8U) << 8U);
    w[0] = sm120_tq1_0_trits4_to_i8x4(l0, w_mul);
    w[1] = sm120_tq1_0_trits4_to_i8x4(__byte_perm(h0, l1, 0x6540U), w_mul);
    w[2] = sm120_tq1_0_trits4_to_i8x4(__byte_perm(__byte_perm(l1, h1, 0x0043U), l2, 0x5410U), w_mul);
    w[3] = sm120_tq1_0_trits4_to_i8x4(__byte_perm(__byte_perm(l2, h2, 0x0432U), l3, 0x4210U), w_mul);
    w[4] = sm120_tq1_0_trits4_to_i8x4(__byte_perm(l3, h3, 0x4321U), w_mul);
    w[5] = sm120_tq1_0_trits4_to_i8x4(l4, w_mul);
    w[6] = sm120_tq1_0_trits4_to_i8x4(__byte_perm(h4, l5, 0x6540U), w_mul);
    w[7] = sm120_tq1_0_trits4_to_i8x4(__byte_perm(__byte_perm(l5, h5, 0x0043U), l6, 0x5410U), w_mul);
}

__device__ __forceinline__ void sm120_tq1_0_decode_half1(
    const uint8_t* row13, int32_t w_mul, uint32_t w[8]) {
    uint32_t l6, h6, l7, h7, l8, h8, l9, h9, l10, h10, l11, h11;
    sm120_tq1_0_decode_pair_trits(
        static_cast<uint32_t>(row13[6]), static_cast<uint32_t>(row13[7]), l6, h6, l7, h7);
    sm120_tq1_0_decode_pair_trits(
        static_cast<uint32_t>(row13[8]), static_cast<uint32_t>(row13[9]), l8, h8, l9, h9);
    sm120_tq1_0_decode_pair_trits(
        static_cast<uint32_t>(row13[10]), static_cast<uint32_t>(row13[11]), l10, h10, l11, h11);
    uint32_t x12 = static_cast<uint32_t>(row13[12]);
    x12 = x12 + (x12 << 1U); const uint32_t s0 = x12 >> 8U; x12 &= 0xFFU;
    x12 = x12 + (x12 << 1U); const uint32_t s1 = x12 >> 8U; x12 &= 0xFFU;
    x12 = x12 + (x12 << 1U); const uint32_t s2 = x12 >> 8U; x12 &= 0xFFU;
    x12 = x12 + (x12 << 1U); const uint32_t s3 = x12 >> 8U;
    const uint32_t l12 = s0 | (s1 << 8U) | (s2 << 16U) | (s3 << 24U);
    w[0] = sm120_tq1_0_trits4_to_i8x4(__byte_perm(__byte_perm(l6, h6, 0x0432U), l7, 0x4210U), w_mul);
    w[1] = sm120_tq1_0_trits4_to_i8x4(__byte_perm(l7, h7, 0x4321U), w_mul);
    w[2] = sm120_tq1_0_trits4_to_i8x4(l8, w_mul);
    w[3] = sm120_tq1_0_trits4_to_i8x4(__byte_perm(h8, l9, 0x6540U), w_mul);
    w[4] = sm120_tq1_0_trits4_to_i8x4(__byte_perm(__byte_perm(l9, h9, 0x0043U), l10, 0x5410U), w_mul);
    w[5] = sm120_tq1_0_trits4_to_i8x4(__byte_perm(__byte_perm(l10, h10, 0x0432U), l11, 0x4210U), w_mul);
    w[6] = sm120_tq1_0_trits4_to_i8x4(__byte_perm(l11, h11, 0x4321U), w_mul);
    w[7] = sm120_tq1_0_trits4_to_i8x4(l12, w_mul);
}

__device__ __forceinline__ void sm120_tq1_0_decode_half(
    const uint8_t* row13, int half, int32_t w_mul, uint32_t w[8]) {
    if (half == 0) {
        sm120_tq1_0_decode_half0(row13, w_mul, w);
    } else {
        sm120_tq1_0_decode_half1(row13, w_mul, w);
    }
}

__device__ __forceinline__ uint32_t sm120_tq1_0_decode_k4(
    const uint8_t* row13, uint32_t k0, int32_t w_mul) {
    const uint32_t g = (k0 * 205U) >> 10U;
    const uint32_t rem = k0 - g * 5U;
    const uint32_t b0 = static_cast<uint32_t>(row13[g]);
    const uint32_t b1 = (rem >= 2U) ? static_cast<uint32_t>(row13[g + 1U]) : 128U;
    uint32_t lo_a, h_a, lo_b, h_b;
    sm120_tq1_0_decode_pair_trits(b0, b1, lo_a, h_a, lo_b, h_b);
    (void)h_b;
    const uint32_t hi_a = h_a | (lo_b << 8U);
    const uint32_t q4 = (rem == 4U) ? hi_a : __funnelshift_r(lo_a, hi_a, rem << 3U);
    return sm120_tq1_0_trits4_to_i8x4(q4, w_mul);
}

__device__ __forceinline__ int8_t sm120_tq1_0_elem(
    const uint8_t* row13, uint32_t k, int32_t w_mul) {
    const uint32_t g = (k * 205U) >> 10U;
    const uint32_t p = k - g * 5U;
    const uint32_t b = static_cast<uint32_t>(row13[g]);
    const uint32_t p3 = (p == 4U) ? 81U : (__byte_perm(0x1B090301U, 0U, p) & 0xFFU);
    const uint32_t xp = (b * p3) & 0xFFU;
    const int32_t t = static_cast<int32_t>((xp * 3U) >> 8U) - 1;
    return static_cast<int8_t>(t * w_mul);
}

// ============================================================================
// Pass #4: Blackwell SM 120a TMA (cp.async.bulk) + mbarrier + Warp Specialization
// ============================================================================

__device__ __forceinline__ void sm120_mbarrier_init(uint64_t* mbar, uint32_t arrive_count) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(smem_addr), "r"(arrive_count) : "memory");
#else
    (void)mbar; (void)arrive_count;
#endif
}

__device__ __forceinline__ void sm120_mbarrier_arrive_expect_tx(uint64_t* mbar, uint32_t tx_bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(smem_addr), "r"(tx_bytes) : "memory");
#else
    (void)mbar; (void)tx_bytes;
#endif
}

__device__ __forceinline__ void sm120_mbarrier_arrive(uint64_t* mbar) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(smem_addr) : "memory");
#else
    (void)mbar;
#endif
}

__device__ __forceinline__ void sm120_mbarrier_wait_parity(uint64_t* mbar, uint32_t parity) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    uint32_t complete = 0U;
    do {
        asm volatile(
            "{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n"
            : "=r"(complete) : "r"(smem_addr), "r"(parity) : "memory");
    } while (complete == 0U);
#else
    (void)mbar; (void)parity;
#endif
}

__device__ __forceinline__ void sm120_cp_async_bulk_g2s(
    void* smem_dst, const void* gmem_src, uint32_t num_bytes, uint64_t* mbar) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t dst_u32 = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    const uint32_t mbar_u32 = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    const uint64_t src_u64 = static_cast<uint64_t>(__cvta_generic_to_global(gmem_src));
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
        :: "r"(dst_u32), "l"(src_u64), "r"(num_bytes), "r"(mbar_u32) : "memory");
#else
    (void)smem_dst; (void)gmem_src; (void)num_bytes; (void)mbar;
#endif
}

template <int REGS>
__device__ __forceinline__ void sm120_setmaxnreg_dec() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(REGS) : "memory");
#endif
}

template <int REGS>
__device__ __forceinline__ void sm120_setmaxnreg_inc() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(REGS) : "memory");
#endif
}

template <int BAR_ID, int THREAD_COUNT>
__device__ __forceinline__ void sm120_bar_sync() {
    asm volatile("bar.sync %0, %1;\n" :: "n"(BAR_ID), "n"(THREAD_COUNT) : "memory");
}

__device__ __forceinline__ bool sm120_elect_one_sync() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t pred = 0U;
    asm volatile("{ .reg .pred p; elect.sync _|p, 0xFFFFFFFF; selp.u32 %0, 1, 0, p; }\n" : "=r"(pred));
    return pred != 0U;
#else
    return (threadIdx.x & 31) == 0;
#endif
}
