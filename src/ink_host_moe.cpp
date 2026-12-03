// Copyright (c) 2026 ITERFORM, Michiel Breur (mwbreur). SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// src/ink_host_moe.cpp — Inkling-2's routed experts on the CPU (include/limbo/ink_host_moe.hpp).
//
// The work is three passes over what the router picked, each split into tasks a small persistent pool runs:
//   1. the gate/up rows of every selected expert against the tokens that chose it (an expert's rows are read once);
//   2. SiTU on every (token, expert) pair, with the expert's scale on both products;
//   3. the down rows against each pair's h, then the pairs summed per token in selection order, with the expert's down
//      scale and the route weight (src/cuda/ink_moe.cu's accum_kernel: (down . h * scale) * w, one term per selected expert).
// Pairs are grouped by expert so the same rows are never read twice; the sum is taken in the order the router chose them,
// so the result does not depend on how the work was split.

#include "limbo/ink_host_moe.hpp"

#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#include "limbo/quants.hpp"
#include "limbo/types.hpp"

namespace limbo::inkhost {
namespace {

#define LIMBO_AVX2 __attribute__((target("avx2,fma")))

bool have_avx2() {
    static const bool v = (__builtin_cpu_init(), __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"));
    return v;
}

LIMBO_AVX2 inline float hsum(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v), hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
    lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1));
    return _mm_cvtss_f32(lo);
}

float dot_f32_scalar(const float* a, const float* b, int n) {
    float s = 0.0f;
    for (int i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

LIMBO_AVX2 float dot_f32_avx2(const float* a, const float* b, int n) {
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), a1);
    }
    float s = hsum(_mm256_add_ps(a0, a1));
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}

float bf16_to_f32(uint16_t h) {
    const uint32_t bits = uint32_t(h) << 16;
    float f;
    std::memcpy(&f, &bits, sizeof f);
    return f;
}

float dot_bf16_scalar(const uint16_t* w, const float* x, int n) {
    float s = 0.0f;
    for (int i = 0; i < n; ++i) s += bf16_to_f32(w[i]) * x[i];
    return s;
}

// bf16 is the high half of an f32: widen to 32 bits, shift up 16, and it is the float.
LIMBO_AVX2 float dot_bf16_avx2(const uint16_t* w, const float* x, int n) {
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m256 w0 = _mm256_castsi256_ps(
            _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i))), 16));
        const __m256 w1 = _mm256_castsi256_ps(
            _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i + 8))), 16));
        a0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x + i), a0);
        a1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x + i + 8), a1);
    }
    float s = hsum(_mm256_add_ps(a0, a1));
    for (; i < n; ++i) s += bf16_to_f32(w[i]) * x[i];
    return s;
}

inline float dot_f32(const float* a, const float* b, int n) { return have_avx2() ? dot_f32_avx2(a, b, n) : dot_f32_scalar(a, b, n); }
inline float dot_bf16(const uint8_t* w, const float* x, int n) {
    const uint16_t* p = reinterpret_cast<const uint16_t*>(w);
    return have_avx2() ? dot_bf16_avx2(p, x, n) : dot_bf16_scalar(p, x, n);
}

// NVFP4 (quants.cpp deq_nvfp4): 64 elements in 36 bytes, four UE4M3 scales (one per 16 elements, stored halved) and 32 bytes of
// packed E2M1 nibbles through the DOUBLED codebook {0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12}. A sub-block's 8 bytes hold its
// first 8 elements in the low nibbles and its next 8 in the high nibbles. The decode is a table lookup and one multiply, so the
// AVX2 form below is bit-identical to the scalar one (the unit test asserts it), and a layer that cannot be BF16 costs a few
// times less than going through quants::dequant_row a row at a time.
float ue4m3(uint8_t x) {   // quants.cpp's ue4m3_to_f32, copied: 0x00 and 0x7F decode to zero, the result is halved
    if (x == 0 || x == 0x7f) return 0.0f;
    const int exp = (x >> 3) & 0xf, man = x & 0x7;
    const float raw = exp == 0 ? std::ldexp(float(man), -9) : std::ldexp(1.0f + float(man) / 8.0f, exp - 7);
    return raw * 0.5f;
}

const float* ue4m3_table() {
    static const std::vector<float> t = [] {
        std::vector<float> v(256);
        for (int i = 0; i < 256; ++i) v[size_t(i)] = ue4m3(uint8_t(i));
        return v;
    }();
    return t.data();
}

LIMBO_AVX2 void deq_nvfp4_avx2(const uint8_t* src, float* dst, uint64_t n) {
    const float* scale = ue4m3_table();
    const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i m0f = _mm_set1_epi8(0x0f);
    for (uint64_t b = 0; b < n; b += 64, src += 36) {
        for (int s = 0; s < 4; ++s) {
            const __m128i q = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + 4 + 8 * s));
            const __m128i lo = _mm_and_si128(q, m0f);
            const __m128i hi = _mm_and_si128(_mm_srli_epi16(q, 4), m0f);
            const __m128i v = _mm_unpacklo_epi64(_mm_shuffle_epi8(lut, lo), _mm_shuffle_epi8(lut, hi));   // 16 int8, in element order
            const __m256 d = _mm256_set1_ps(scale[src[s]]);
            _mm256_storeu_ps(dst + b + 16 * s, _mm256_mul_ps(d, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v))));
            _mm256_storeu_ps(dst + b + 16 * s + 8, _mm256_mul_ps(d, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v, 8)))));
        }
    }
}

// An NVFP4 row dotted with x, the decode folded into the dot. The weights are the floats deq_nvfp4_avx2 writes (a lookup and one multiply,
// exact), met by the two accumulators dot_f32_avx2 keeps: one 16-element sub-block is one of its iterations (the low nibbles are the
// first 8 lanes, the high nibbles the next 8), so this is dot_f32(decoded row, x) bit for bit, without the row going out to memory
// as 4 bytes an element and coming back. Used where one token reads the row: decode and verify; where several share it, decoding once
// and dotting each is cheaper. n a multiple of 64.
LIMBO_AVX2 float dot_nvfp4_avx2(const uint8_t* src, const float* x, int n) {
    const float* scale = ue4m3_table();
    const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i m0f = _mm_set1_epi8(0x0f);
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    for (int b = 0; b < n; b += 64, src += 36) {
        for (int s = 0; s < 4; ++s) {
            const __m128i q = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + 4 + 8 * s));
            const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(q, m0f));
            const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(q, 4), m0f));
            const __m256 d = _mm256_set1_ps(scale[src[s]]);
            const __m256 w0 = _mm256_mul_ps(d, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)));
            const __m256 w1 = _mm256_mul_ps(d, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)));
            a0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x + b + 16 * s), a0);
            a1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x + b + 16 * s + 8), a1);
        }
    }
    return hsum(_mm256_add_ps(a0, a1));
}


inline float fp16_at(const uint8_t* p) {
    uint16_t h = 0;
    std::memcpy(&h, p, 2);
    return limbo::quants::f16_to_f32(h);
}

// Fused AVX2 dot for Q8_0 (32 elems in 34 bytes: fp16 d + int8[32]). Bit-identical to dot_f32(deq_q8_0_avx2, x).
LIMBO_AVX2 float dot_q8_0_avx2(const uint8_t* src, const float* x, int n) {
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    for (int i = 0; i < n; i += 32, src += 34) {
        const __m256 d = _mm256_set1_ps(fp16_at(src));
        const __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 2));
        const __m128i q1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 18));
        a0 = _mm256_fmadd_ps(_mm256_mul_ps(d, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0))), _mm256_loadu_ps(x + i), a0);
        a1 = _mm256_fmadd_ps(_mm256_mul_ps(d, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8)))), _mm256_loadu_ps(x + i + 8), a1);
        a0 = _mm256_fmadd_ps(_mm256_mul_ps(d, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1))), _mm256_loadu_ps(x + i + 16), a0);
        a1 = _mm256_fmadd_ps(_mm256_mul_ps(d, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8)))), _mm256_loadu_ps(x + i + 24), a1);
    }
    return hsum(_mm256_add_ps(a0, a1));
}

// Fused AVX2 dot for IQ4_XS (256 elems in 136 bytes). Bit-identical to dot_f32(deq_iq4_xs_avx2, x).
LIMBO_AVX2 float dot_iq4_xs_avx2(const uint8_t* src, const float* x, int n) {
    const __m128i lut = _mm_setr_epi8(-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113);
    const __m128i m0f = _mm_set1_epi8(0x0f);
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    for (int b = 0; b < n; b += 256, src += 136) {
        const float d = fp16_at(src);
        uint16_t scales_h = 0;
        std::memcpy(&scales_h, src + 2, 2);
        const uint8_t* scales_l = src + 4;
        const uint8_t* qs = src + 8;
        const float* xp = x + b;
        for (int ib = 0; ib < 8; ++ib, qs += 16, xp += 32) {
            const int ls = int((scales_l[ib / 2] >> (4 * (ib % 2))) & 0xf) | (int((scales_h >> (2 * ib)) & 3) << 4);
            const __m256 dl = _mm256_set1_ps(d * float(ls - 32));
            const __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs));
            const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(q, m0f));
            const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(q, 4), m0f));
            a0 = _mm256_fmadd_ps(_mm256_mul_ps(dl, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo))), _mm256_loadu_ps(xp + 0), a0);
            a1 = _mm256_fmadd_ps(_mm256_mul_ps(dl, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8)))), _mm256_loadu_ps(xp + 8), a1);
            a0 = _mm256_fmadd_ps(_mm256_mul_ps(dl, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi))), _mm256_loadu_ps(xp + 16), a0);
            a1 = _mm256_fmadd_ps(_mm256_mul_ps(dl, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8)))), _mm256_loadu_ps(xp + 24), a1);
        }
    }
    return hsum(_mm256_add_ps(a0, a1));
}

// Fused AVX2 dot for Q4_K (256 elems in 144 bytes). Bit-identical to dot_f32(deq_q4_k_avx2, x).
LIMBO_AVX2 float dot_q4_k_avx2(const uint8_t* src, const float* x, int n) {
    const __m128i m0f = _mm_set1_epi8(0x0f);
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    for (int b = 0; b < n; b += 256, src += 144) {
        const float d = fp16_at(src);
        const float dmin = fp16_at(src + 2);
        const uint8_t* sc = src + 4;
        const uint8_t* q = src + 16;
        const float* xp = x + b;
        int is = 0;
        for (int j = 0; j < 256; j += 64, q += 32, xp += 64, is += 2) {
            auto sm = [&](int idx, float& dl, float& ml) {
                uint8_t s_val, m_val;
                if (idx < 4) { s_val = sc[idx] & 63; m_val = sc[idx + 4] & 63; }
                else { s_val = (sc[idx + 4] & 0xF) | ((sc[idx - 4] >> 6) << 4); m_val = (sc[idx + 4] >> 4) | ((sc[idx] >> 6) << 4); }
                dl = d * float(s_val); ml = dmin * float(m_val);
            };
            float d1, m1, d2, m2;
            sm(is, d1, m1); sm(is + 1, d2, m2);
            // multiply then subtract, as store_dm16 does (one fused rounding would differ in the last bit), and the 64 elements in
            // order, 0-15 and 16-31 (low nibbles) then 32-47 and 48-63 (high), so each accumulator takes its 8-wide chunks in the
            // order dot_f32 does
            const __m256 vd1 = _mm256_set1_ps(d1), vm1 = _mm256_set1_ps(m1);
            const __m256 vd2 = _mm256_set1_ps(d2), vm2 = _mm256_set1_ps(m2);
            const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q));
            const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q + 16));
            const __m128i l0 = _mm_and_si128(b0, m0f), l1 = _mm_and_si128(b1, m0f);
            const __m128i h0 = _mm_and_si128(_mm_srli_epi16(b0, 4), m0f), h1 = _mm_and_si128(_mm_srli_epi16(b1, 4), m0f);
#define LIMBO_Q4K_STEP(NIB, VD, VM, OFF, ACC) \
    ACC = _mm256_fmadd_ps(_mm256_sub_ps(_mm256_mul_ps(VD, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(NIB))), VM), _mm256_loadu_ps(xp + (OFF)), ACC)
            LIMBO_Q4K_STEP(l0, vd1, vm1, 0, a0);
            LIMBO_Q4K_STEP(_mm_srli_si128(l0, 8), vd1, vm1, 8, a1);
            LIMBO_Q4K_STEP(l1, vd1, vm1, 16, a0);
            LIMBO_Q4K_STEP(_mm_srli_si128(l1, 8), vd1, vm1, 24, a1);
            LIMBO_Q4K_STEP(h0, vd2, vm2, 32, a0);
            LIMBO_Q4K_STEP(_mm_srli_si128(h0, 8), vd2, vm2, 40, a1);
            LIMBO_Q4K_STEP(h1, vd2, vm2, 48, a0);
            LIMBO_Q4K_STEP(_mm_srli_si128(h1, 8), vd2, vm2, 56, a1);
#undef LIMBO_Q4K_STEP
        }
    }
    return hsum(_mm256_add_ps(a0, a1));
}

inline float ue8m0_to_f32_half_moe(uint8_t e) {
    if (e < 2) return e == 0 ? std::ldexp(1.0f, -128) : std::ldexp(1.0f, -127);
    const uint32_t bits = uint32_t(e - 1) << 23;
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

LIMBO_AVX2 float dot_mxfp4_avx2(const uint8_t* src, const float* x, int n) {
    const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i m0f = _mm_set1_epi8(0x0f);
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    for (int b = 0; b < n; b += 32, src += 17) {
        const __m256 vd = _mm256_set1_ps(ue8m0_to_f32_half_moe(src[0]));
        const __m128i qs = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 1));
        const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(qs, m0f));
        const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(qs, 4), m0f));
        const float* xp = x + b;
        a0 = _mm256_fmadd_ps(_mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo))), _mm256_loadu_ps(xp + 0), a0);
        a1 = _mm256_fmadd_ps(_mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8)))), _mm256_loadu_ps(xp + 8), a1);
        a0 = _mm256_fmadd_ps(_mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi))), _mm256_loadu_ps(xp + 16), a0);
        a1 = _mm256_fmadd_ps(_mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8)))), _mm256_loadu_ps(xp + 24), a1);
    }
    return hsum(_mm256_add_ps(a0, a1));
}

// Q5_0 (quants.cpp deq_q5_0): 32 elements in 22 bytes (fp16 scale + 4-byte qh + 16 nibble bytes).
LIMBO_AVX2 float dot_q5_0_avx2(const uint8_t* src, const float* x, int n) {
    const __m128i m0f = _mm_set1_epi8(0x0f);
    const __m128i v16 = _mm_set1_epi8(16);
    const __m128i bit_mask = _mm_setr_epi8(1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128);
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    for (int b = 0; b < n; b += 32, src += 22) {
        uint16_t raw_d;
        uint32_t qh;
        std::memcpy(&raw_d, src, 2);
        std::memcpy(&qh, src + 2, 4);
        const __m256 vd = _mm256_set1_ps(f16_to_f32_moe(raw_d));
        const __m128i qs = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 6));
        const __m128i qh_lo_bytes = _mm_setr_epi8(
            char(qh), char(qh), char(qh), char(qh), char(qh), char(qh), char(qh), char(qh),
            char(qh >> 8), char(qh >> 8), char(qh >> 8), char(qh >> 8), char(qh >> 8), char(qh >> 8), char(qh >> 8), char(qh >> 8));
        const __m128i qh_hi_bytes = _mm_setr_epi8(
            char(qh >> 16), char(qh >> 16), char(qh >> 16), char(qh >> 16), char(qh >> 16), char(qh >> 16), char(qh >> 16), char(qh >> 16),
            char(qh >> 24), char(qh >> 24), char(qh >> 24), char(qh >> 24), char(qh >> 24), char(qh >> 24), char(qh >> 24), char(qh >> 24));
        const __m128i h_lo = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qh_lo_bytes, bit_mask), bit_mask), v16);
        const __m128i h_hi = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qh_hi_bytes, bit_mask), bit_mask), v16);
        const __m128i lo = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(qs, m0f), h_lo), v16);
        const __m128i hi = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(_mm_srli_epi16(qs, 4), m0f), h_hi), v16);
        const float* xp = x + b;
        a0 = _mm256_fmadd_ps(_mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo))), _mm256_loadu_ps(xp + 0), a0);
        a1 = _mm256_fmadd_ps(_mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8)))), _mm256_loadu_ps(xp + 8), a1);
        a0 = _mm256_fmadd_ps(_mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi))), _mm256_loadu_ps(xp + 16), a0);
        a1 = _mm256_fmadd_ps(_mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8)))), _mm256_loadu_ps(xp + 24), a1);
    }
    return hsum(_mm256_add_ps(a0, a1));
}

inline bool can_fuse_avx2(uint32_t type, int k) {
    if (!have_avx2()) return false;
    switch (static_cast<Type>(type)) {
        case Type::NVFP4: return k % 64 == 0;
        case Type::Q5_0:
        case Type::Q8_0:
        case Type::MXFP4: return k % 32 == 0;
        case Type::IQ4_XS:
        case Type::Q4_K: return k % 256 == 0;
        default: return false;
    }
}

inline float dot_fused_avx2(uint32_t type, const uint8_t* row, const float* x, int k) {
    switch (static_cast<Type>(type)) {
        case Type::NVFP4: return dot_nvfp4_avx2(row, x, k);
        case Type::Q5_0: return dot_q5_0_avx2(row, x, k);
        case Type::Q8_0: return dot_q8_0_avx2(row, x, k);
        case Type::MXFP4: return dot_mxfp4_avx2(row, x, k);
        case Type::IQ4_XS: return dot_iq4_xs_avx2(row, x, k);
        case Type::Q4_K: return dot_q4_k_avx2(row, x, k);
        default: return 0.0f;
    }
}

inline float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

constexpr int kRowBlock = 64;   // rows per task: ~300 KB of bf16 weights, long enough to amortise the hand-off

struct Task {
    int ex, r0, r1;
};

}  // namespace

bool decode_row(uint32_t type, const uint8_t* row, float* dst, uint64_t n) {
    if (type == static_cast<uint32_t>(Type::NVFP4) && have_avx2() && n % 64 == 0) {
        deq_nvfp4_avx2(row, dst, n);
        return true;
    }
    return quants::dequant_row(type, row, dst, n);
}

struct HostMoe::Impl {
    int nthreads = 1;

    // ---- the pool -----------------------------------------------------------------------------------------------
    std::vector<std::thread> th;
    std::mutex m;
    std::condition_variable cv_work, cv_done;
    const std::function<void(int, int)>* job = nullptr;
    std::atomic<int> next{0};
    int n_tasks = 0, done = 0;
    uint64_t gen = 0;
    bool stop = false;

    void drain(int worker) {
        for (;;) {
            const int i = next.fetch_add(1, std::memory_order_relaxed);
            if (i >= n_tasks) break;
            (*job)(i, worker);
        }
    }

    void worker_main(int worker) {
        uint64_t seen = 0;
        std::unique_lock<std::mutex> lk(m);
        for (;;) {
            cv_work.wait(lk, [&] { return stop || gen != seen; });
            if (stop) return;
            seen = gen;
            lk.unlock();
            drain(worker);
            lk.lock();
            if (++done == nthreads - 1) cv_done.notify_one();
        }
    }

    // fn(task, worker) for task in [0, n): the caller is worker 0, and returns when every task has finished.
    void run_tasks(int n, const std::function<void(int, int)>& fn) {
        if (n <= 0) return;
        if (nthreads == 1 || n == 1) {
            for (int i = 0; i < n; ++i) fn(i, 0);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(m);
            job = &fn;
            n_tasks = n;
            next.store(0, std::memory_order_relaxed);
            done = 0;
            ++gen;
        }
        cv_work.notify_all();
        drain(0);
        std::unique_lock<std::mutex> lk(m);
        cv_done.wait(lk, [&] { return done == nthreads - 1; });
        job = nullptr;
    }

    // ---- scratch, reused across calls -----------------------------------------------------------------------------
    std::vector<float> raw, h, dn;                 // [slot][2*n_ff], [slot][n_ff], [slot][n_embd]
    std::vector<int32_t> count, start, order, slot_of;
    std::vector<std::vector<float>> rowbuf;        // per worker: one decoded weight row
    std::vector<Task> tasks;
};

HostMoe::HostMoe(int threads) : p_(new Impl()) {
    int n = threads;
    if (n <= 0) {
        if (const char* e = std::getenv("LIMBO_INK_HOST_THREADS")) n = std::atoi(e);
        if (n <= 0) n = std::max(1, int(std::thread::hardware_concurrency()) / 2);
    }
    p_->nthreads = std::min(n, 64);
    p_->rowbuf.resize(size_t(p_->nthreads));
    for (int w = 1; w < p_->nthreads; ++w) p_->th.emplace_back([this, w] { p_->worker_main(w); });
}

HostMoe::~HostMoe() {
    {
        std::lock_guard<std::mutex> lk(p_->m);
        p_->stop = true;
    }
    p_->cv_work.notify_all();
    for (std::thread& t : p_->th) t.join();
}

int HostMoe::threads() const { return p_->nthreads; }

uint64_t HostMoe::expert_bytes(const Shape& s, uint32_t gu_type, uint32_t dn_type) {
    return type_bytes(gu_type, uint64_t(s.n_embd)) * uint64_t(2 * s.n_ff) + type_bytes(dn_type, uint64_t(s.n_ff)) * uint64_t(s.n_embd);
}

int HostMoe::host_pairs(const int32_t* ids, int n_pairs, const uint8_t* on_card, int n_expert) {
    if (!on_card) return n_pairs;
    int n = 0;
    for (int p = 0; p < n_pairs; ++p)
        if (ids[p] < 0 || ids[p] >= n_expert || !on_card[ids[p]]) ++n;   // a bad id is run() 's to refuse, so it counts
    return n;
}

bool HostMoe::run(const Shape& s, const LayerExperts& L, const float* x, int x_stride, const int32_t* ids, const float* w, int T,
                  float* out, std::string* err, const uint8_t* on_card) {
    const auto fail = [&](const std::string& msg) {
        if (err) *err = "HostMoe: " + msg;
        return false;
    };
    Impl& P = *p_;
    const int ne = s.n_embd, nf = s.n_ff, nx = s.n_expert, nu = s.n_used;
    if (T < 1 || ne < 16 || nf < 16 || nx < 1 || nu < 1 || nu > nx || x_stride < ne) return fail("bad shape");
    if (!L.gate_up || !L.down || !x || !ids || !w || !out) return fail("null pointer");
    const bool gu_bf = L.gu_type == static_cast<uint32_t>(Type::BF16), dn_bf = L.dn_type == static_cast<uint32_t>(Type::BF16);
    if (!gu_bf && !quants::supported(L.gu_type)) return fail("no decoder for the gate/up type " + std::to_string(L.gu_type));
    if (!dn_bf && !quants::supported(L.dn_type)) return fail("no decoder for the down type " + std::to_string(L.dn_type));
    const uint64_t gu_row = type_bytes(L.gu_type, uint64_t(ne)), dn_row = type_bytes(L.dn_type, uint64_t(nf));
    if (gu_row == 0 || dn_row == 0) return fail("a row is not a whole number of blocks");
    const uint64_t gu_exp = uint64_t(2 * nf) * gu_row, dn_exp = uint64_t(ne) * dn_row;

    // Group the (token, slot) pairs by expert, stably: slot_of[pair] is the pair's place in the grouped order, -1 for a pair
    // the card computes (on_card). `pairs` counts the host's own, so the scratch and the passes below see only those.
    const int all_pairs = T * nu;
    const auto mine = [&](int p) { return !on_card || !on_card[ids[p]]; };
    P.count.assign(size_t(nx), 0);
    int pairs = 0;
    for (int p = 0; p < all_pairs; ++p) {
        if (ids[p] < 0 || ids[p] >= nx) return fail("expert id " + std::to_string(ids[p]) + " outside [0, " + std::to_string(nx) + ")");
        if (!mine(p)) continue;
        ++P.count[size_t(ids[p])];
        ++pairs;
    }
    P.start.assign(size_t(nx) + 1, 0);
    for (int e = 0; e < nx; ++e) P.start[size_t(e) + 1] = P.start[size_t(e)] + P.count[size_t(e)];
    P.order.assign(size_t(pairs), 0);
    P.slot_of.assign(size_t(all_pairs), -1);
    {
        std::vector<int32_t> fill(P.start.begin(), P.start.end() - 1);
        for (int p = 0; p < all_pairs; ++p) {
            if (!mine(p)) continue;
            const int slot = fill[size_t(ids[p])]++;
            P.order[size_t(slot)] = p;
            P.slot_of[size_t(p)] = slot;
        }
    }
    if (pairs == 0) {   // every expert this batch chose is on the card: nothing here, and the sum is zero
        std::fill(out, out + size_t(T) * size_t(ne), 0.0f);
        return true;
    }
    P.raw.resize(size_t(pairs) * size_t(2 * nf));
    P.h.resize(size_t(pairs) * size_t(nf));
    P.dn.resize(size_t(pairs) * size_t(ne));
    const size_t widest = size_t(std::max(ne, nf));
    for (auto& rb : P.rowbuf)
        if (rb.size() < widest) rb.resize(widest);

    // The rows of one expert against every token that chose it. `rows` rows starting at r0 of an expert's matrix.
    const auto rows_against = [&](const uint8_t* base, uint64_t row_bytes, uint32_t type, bool bf, int k, int r0, int r1, int ex,
                                  const float* in, size_t in_stride_of_slot, bool in_is_x, float* o, size_t o_stride, int worker) {
        float* buf = P.rowbuf[size_t(worker)].data();
        const int s0 = P.start[size_t(ex)], s1 = P.start[size_t(ex) + 1];
        const bool fuse = !bf && s1 - s0 == 1 && can_fuse_avx2(type, k);
        for (int r = r0; r < r1; ++r) {
            const uint8_t* row = base + uint64_t(r) * row_bytes;
            if (fuse) {
                const float* v = in_is_x ? in + size_t(P.order[size_t(s0)] / nu) * size_t(x_stride) : in + size_t(s0) * in_stride_of_slot;
                o[size_t(s0) * o_stride + size_t(r)] = dot_fused_avx2(type, row, v, k);
                continue;
            }
            const float* dec = nullptr;
            if (!bf) {
                decode_row(type, row, buf, uint64_t(k));
                dec = buf;
            }
            for (int slot = s0; slot < s1; ++slot) {
                const float* v = in_is_x ? in + size_t(P.order[size_t(slot)] / nu) * size_t(x_stride) : in + size_t(slot) * in_stride_of_slot;
                o[size_t(slot) * o_stride + size_t(r)] = bf ? dot_bf16(row, v, k) : dot_f32(dec, v, k);
            }
        }
    };

    const auto row_tasks = [&](int rows) {
        P.tasks.clear();
        for (int ex = 0; ex < nx; ++ex) {
            if (P.count[size_t(ex)] == 0) continue;
            for (int r0 = 0; r0 < rows; r0 += kRowBlock) P.tasks.push_back({ex, r0, std::min(rows, r0 + kRowBlock)});
        }
    };

    // 1. gate and up rows (the fused matrix: 2 * n_ff rows of n_embd) against the activations.
    row_tasks(2 * nf);
    {
        const std::vector<Task> tasks = P.tasks;
        P.run_tasks(int(tasks.size()), [&](int i, int worker) {
            const Task& t = tasks[size_t(i)];
            rows_against(L.gate_up + uint64_t(t.ex) * gu_exp, gu_row, L.gu_type, gu_bf, ne, t.r0, t.r1, t.ex, x, 0, true,
                         P.raw.data(), size_t(2 * nf), worker);
        });
    }

    // 2. SiTU on every pair, with the expert's scale on both products.
    {
        const int chunk = 32;
        P.run_tasks((pairs + chunk - 1) / chunk, [&](int i, int) {
            for (int slot = i * chunk; slot < std::min(pairs, (i + 1) * chunk); ++slot) {
                const int ex = ids[P.order[size_t(slot)]];
                const float sc = L.gu_scale ? L.gu_scale[ex] : 1.0f;
                const float* r = P.raw.data() + size_t(slot) * size_t(2 * nf);
                float* hh = P.h.data() + size_t(slot) * size_t(nf);
                for (int j = 0; j < nf; ++j) {
                    const float g = r[j] * sc, u = r[nf + j] * sc;
                    hh[j] = (s.beta * std::tanh(g / s.beta) * sigmoid(g)) * (s.lin_beta * std::tanh(u / s.lin_beta));
                }
            }
        });
    }

    // 3. the down rows against each pair's h, then the pairs of a token summed in selection order.
    row_tasks(ne);
    {
        const std::vector<Task> tasks = P.tasks;
        P.run_tasks(int(tasks.size()), [&](int i, int worker) {
            const Task& t = tasks[size_t(i)];
            rows_against(L.down + uint64_t(t.ex) * dn_exp, dn_row, L.dn_type, dn_bf, nf, t.r0, t.r1, t.ex, P.h.data(), size_t(nf),
                         false, P.dn.data(), size_t(ne), worker);
        });
    }
    {
        const int jb = 256, jblocks = (ne + jb - 1) / jb;
        P.run_tasks(T * jblocks, [&](int i, int) {
            const int t = i / jblocks, j0 = (i % jblocks) * jb, j1 = std::min(ne, j0 + jb);
            for (int j = j0; j < j1; ++j) {
                float acc = 0.0f;
                for (int k = 0; k < nu; ++k) {
                    const int p = t * nu + k;
                    if (P.slot_of[size_t(p)] < 0) continue;   // the card's pair
                    const float sc = L.dn_scale ? L.dn_scale[ids[p]] : 1.0f;
                    acc += (P.dn[size_t(P.slot_of[size_t(p)]) * size_t(ne) + size_t(j)] * sc) * w[p];
                }
                out[size_t(t) * size_t(ne) + size_t(j)] = acc;
            }
        });
    }
    return true;
}

}  // namespace limbo::inkhost
