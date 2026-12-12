// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// tests/cuda_nvfp4_test.cu — NVFP4 (64 elements in 36 bytes) on the GPU, against the format definition.
// Exercises the host decoder, GEMV and batched int8 MMQ GEMM without requiring a model file.
// Runs on the full supported CUDA range: Pascal uses the software fragment stand-ins; Turing and newer
// use their architecture-specific implementations. SKIP (exit 0) without a CUDA device.
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "limbo/check.hpp"
#include "limbo/cuda/gemm.hpp"
#include "limbo/cuda/gemv.hpp"
#include "limbo/quants.hpp"
#include "limbo/types.hpp"

namespace cu = limbo::cuda;

namespace {

constexpr double kFp4[8] = {0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0};

uint32_t g_seed = 20261212u;
uint32_t rnd() {
    g_seed = g_seed * 1664525u + 1013904223u;
    return g_seed >> 8;
}
float frand() { return float(rnd() & 0xffffu) / 32768.0f - 1.0f; }

double scale_value(uint8_t x) {
    if (x == 0 || x == 0x7f) return 0.0;
    const int exp = (x >> 3) & 0xf;
    const int man = x & 7;
    const double raw = exp == 0 ? std::ldexp(double(man), -9)
                                : std::ldexp(1.0 + double(man) / 8.0, exp - 7);
    return raw * 0.5;
}

// NVFP4 stores four UE4M3 scales followed by four groups of eight bytes.
// Each byte stores two E2M1 values: low nibbles are the first eight values,
// high nibbles are the next eight values in that 16-element sub-block.
double spec_value(const uint8_t* block, int j) {
    const int sub = j / 16;
    const int within = j % 16;
    const uint8_t packed = block[4 + sub * 8 + (within & 7)];
    const uint8_t nibble = within < 8 ? packed & 15u : packed >> 4;
    return scale_value(block[sub]) * kFp4[nibble & 7u] * ((nibble & 8u) ? -1.0 : 1.0);
}

bool cuda_ok(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return true;
    std::printf("  %s: %s\\n", what, cudaGetErrorString(e));
    return false;
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) {
        std::printf("SKIP: no CUDA device\\n");
        return 0;
    }

    constexpr uint32_t type = static_cast<uint32_t>(limbo::Type::NVFP4);
    constexpr int n_in = 1024, n_out = 256, T = 16, nt = 3;
    constexpr size_t row_bytes = size_t(n_in / 64) * 36;

    std::vector<uint8_t> w(size_t(n_out) * row_bytes);
    for (size_t r = 0; r < size_t(n_out); ++r) {
        for (int b = 0; b < n_in / 64; ++b) {
            uint8_t* block = w.data() + r * row_bytes + size_t(b) * 36;
            for (int s = 0; s < 4; ++s) {
                // Cover zero sentinels, subnormals, the smallest normal and several normal scales.
                constexpr uint8_t scales[] = {0x00, 0x7f, 0x01, 0x07, 0x08, 0x38, 0x40, 0x4f};
                block[s] = scales[(r + size_t(b) + size_t(s)) % (sizeof(scales) / sizeof(scales[0]))];
                for (int j = 0; j < 8; ++j) block[4 + s * 8 + j] = uint8_t(rnd());
            }
        }
    }

    std::vector<float> x(size_t(T) * n_in);
    for (float& v : x) v = frand();

    std::vector<double> ref(size_t(T) * n_out, 0.0);
    double ref_max = 0.0;
    for (int r = 0; r < n_out; ++r) {
        const uint8_t* row = w.data() + size_t(r) * row_bytes;
        for (int t = 0; t < T; ++t) {
            double acc = 0.0;
            for (int k = 0; k < n_in; ++k)
                acc += spec_value(row + size_t(k / 64) * 36, k % 64) * double(x[size_t(t) * n_in + k]);
            ref[size_t(t) * n_out + r] = acc;
            ref_max = std::max(ref_max, std::fabs(acc));
        }
    }

    // The host decoder is checked independently of its own implementation.
    {
        size_t bad = 0;
        std::vector<float> decoded(n_in);
        for (int r = 0; r < n_out; ++r) {
            const uint8_t* row = w.data() + size_t(r) * row_bytes;
            if (!limbo::quants::dequant_row(type, row, decoded.data(), n_in)) {
                ++bad;
                continue;
            }
            for (int k = 0; k < n_in; ++k) {
                const double want = spec_value(row + size_t(k / 64) * 36, k % 64);
                if (std::fabs(double(decoded[size_t(k)]) - want) > 1e-6 * std::max(1.0, std::fabs(want))) ++bad;
            }
        }
        CHECK(bad == 0, "NVFP4 host decoder matches UE4M3/E2M1 definition and nibble order");
    }

    CHECK(cu::gemv_supported(type), "GEMV supports NVFP4");
    CHECK(cu::gemm_supported(type), "MMQ GEMM supports NVFP4");
    std::string err;
    CHECK(cu::gemm_init(&err), "MMQ tables initialise for NVFP4");

    uint8_t* dw = nullptr;
    float *dx = nullptr, *dy = nullptr, *dsc = nullptr;
    int8_t* dq = nullptr;
    bool ok = cuda_ok(cudaMalloc(&dw, w.size()), "allocate weights") &&
              cuda_ok(cudaMalloc(&dx, x.size() * sizeof(float)), "allocate activations") &&
              cuda_ok(cudaMalloc(&dy, size_t(T) * n_out * sizeof(float)), "allocate output") &&
              cuda_ok(cudaMalloc(&dq, size_t(nt) * T * n_in), "allocate activation planes") &&
              cuda_ok(cudaMalloc(&dsc, size_t(T) * (n_in / 32) * sizeof(float)), "allocate activation scales") &&
              cuda_ok(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice), "upload weights") &&
              cuda_ok(cudaMemcpy(dx, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "upload activations");
    CHECK(ok, "device buffers allocated and populated");
    if (!ok) return limbo::test::finish("cuda_nvfp4");

    std::vector<float> y(size_t(T) * n_out);
    auto worst = [&]() {
        double m = 0.0;
        for (size_t i = 0; i < y.size(); ++i) m = std::max(m, std::fabs(double(y[i]) - ref[i]));
        return m / std::max(ref_max, 1e-30);
    };

    // GEMV, one activation row at a time.
    {
        for (int t = 0; t < T; ++t)
            CHECK(cu::gemv(type, dw, dx + size_t(t) * n_in, dy + size_t(t) * n_out,
                           n_out, n_in, false, nullptr), "NVFP4 GEMV launches");
        CHECK(cuda_ok(cudaDeviceSynchronize(), "synchronise GEMV"), "NVFP4 GEMV completes");
        CHECK(cuda_ok(cudaMemcpy(y.data(), dy, y.size() * sizeof(float), cudaMemcpyDeviceToHost), "read GEMV output"),
              "NVFP4 GEMV output is readable");
        const double rel = worst();
        std::printf("     GEMV: worst relative error %.3e\\n", rel);
        CHECK(rel < 1e-5, "NVFP4 GEMV matches independent reference");
    }

    // Batched int8 MMQ GEMM, including the three-plane activation path.
    {
        cudaMemset(dy, 0, y.size() * sizeof(float));
        CHECK(cu::act_quant(dx, T, n_in, nt, dq, dsc, nullptr), "quantise activations for MMQ");
        CHECK(cu::gemm(type, dw, dq, dsc, nt, T, dy, n_out, n_in, false, nullptr), "NVFP4 MMQ GEMM launches");
        CHECK(cuda_ok(cudaDeviceSynchronize(), "synchronise GEMM"), "NVFP4 GEMM completes");
        CHECK(cuda_ok(cudaMemcpy(y.data(), dy, y.size() * sizeof(float), cudaMemcpyDeviceToHost), "read GEMM output"),
              "NVFP4 GEMM output is readable");
        const double rel = worst();
        std::printf("     GEMM, %d planes, %d rows: worst relative error %.3e\\n", nt, T, rel);
        CHECK(rel < 1e-4, "NVFP4 MMQ GEMM matches independent reference");
    }

    cudaFree(dw);
    cudaFree(dx);
    cudaFree(dy);
    cudaFree(dq);
    cudaFree(dsc);
    return limbo::test::finish("cuda_nvfp4");
}
