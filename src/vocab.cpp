// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
#include "limbo/vocab.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cmath>

#define LIMBO_AVX2 __attribute__((target("avx2,fma")))

namespace limbo::vocab {
namespace {

bool avx2() {
    static const bool has = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    return has;
}

// exp(x) for x <= 0, about 1 part in 10^7.
LIMBO_AVX2 inline __m256 exp8(__m256 x) {
    x = _mm256_max_ps(x, _mm256_set1_ps(-87.0f));
    const __m256 k = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(k, _mm256_set1_ps(0.693359375f), x);
    r = _mm256_fnmadd_ps(k, _mm256_set1_ps(-2.12194440e-4f), r);
    __m256 y = _mm256_set1_ps(1.0f / 720);
    for (float c : {1.0f / 120, 1.0f / 24, 1.0f / 6, 0.5f, 1.0f, 1.0f}) y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(c));
    const __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(k), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(y, _mm256_castsi256_ps(e));
}

LIMBO_AVX2 float max_avx2(const float* lg, int n) {
    __m256 m = _mm256_set1_ps(-INFINITY);
    int i = 0;
    for (; i + 8 <= n; i += 8) m = _mm256_max_ps(_mm256_loadu_ps(lg + i), m);  // a NaN lane keeps m
    float lane[8], best = -INFINITY;
    _mm256_storeu_ps(lane, m);
    for (float v : lane) best = std::max(best, v);
    for (; i < n; ++i)
        if (lg[i] > best) best = lg[i];
    return best;
}

LIMBO_AVX2 int first_avx2(const float* lg, int n, float v) {
    const __m256 want = _mm256_set1_ps(v);
    int i = 0;
    for (; i + 8 <= n; i += 8)
        if (const int m = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(lg + i), want, _CMP_EQ_OQ))) return i + __builtin_ctz(unsigned(m));
    for (; i < n; ++i)
        if (lg[i] == v) return i;
    return 0;
}

LIMBO_AVX2 double block_avx2(const float* lg, float lmax, float inv_t) {  // one whole block
    const __m256 top = _mm256_set1_ps(lmax), t = _mm256_set1_ps(inv_t);
    __m256 sum = _mm256_setzero_ps();
    for (int i = 0; i < kBlock; i += 8) sum = _mm256_add_ps(sum, exp8(_mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(lg + i), top), t)));
    float lane[8];
    _mm256_storeu_ps(lane, sum);
    double s = 0;
    for (float v : lane) s += double(v);
    return s;
}

LIMBO_AVX2 void at_least_avx2(const float* lg, int n, float floor, std::vector<int32_t>* out) {
    const __m256 f = _mm256_set1_ps(floor);
    int i = 0;
    for (; i + 8 <= n; i += 8)
        for (unsigned m = unsigned(_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(lg + i), f, _CMP_GE_OQ))); m; m &= m - 1)
            out->push_back(i + __builtin_ctz(m));
    for (; i < n; ++i)
        if (lg[i] >= floor) out->push_back(i);
}

}  // namespace

int argmax(const float* lg, int n) {
    if (avx2()) {
        const float best = max_avx2(lg, n);
        return best > -INFINITY ? first_avx2(lg, n, best) : 0;
    }
    int best = 0;
    float lmax = -INFINITY;
    for (int i = 0; i < n; ++i)
        if (lg[i] > lmax) lmax = lg[i], best = i;
    return best;
}

double mass(const float* lg, int n, float lmax, float inv_t, std::vector<double>* part) {
    part->resize(size_t((n + kBlock - 1) / kBlock));
    double z = 0;
    for (int at = 0, b = 0; at < n; at += kBlock, ++b) {
        double s = 0;
        if (at + kBlock <= n && avx2()) {
            s = block_avx2(lg + at, lmax, inv_t);
        } else {
            for (int i = at; i < std::min(n, at + kBlock); ++i) s += std::exp((double(lg[i]) - double(lmax)) * double(inv_t));
        }
        (*part)[size_t(b)] = s;
        z += s;
    }
    return z;
}

void at_least(const float* lg, int n, float floor, std::vector<int32_t>* out) {
    out->clear();
    if (avx2()) return at_least_avx2(lg, n, floor, out);
    for (int i = 0; i < n; ++i)
        if (lg[i] >= floor) out->push_back(i);
}

}  // namespace limbo::vocab
