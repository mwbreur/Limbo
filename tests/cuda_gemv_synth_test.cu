// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// tests/cuda_gemv_synth_test.cu — gemv.cu's edge shapes, with no model file. Every weight here is a synthetic block
// written in this file, so this suite runs wherever a GPU does; tests/cuda_gemv_test.cu is the same kernels held to
// real rows of a real GGUF, and it skips (exit 0) when that file is not on the box.
//
// What is under test, in the order the fixes went in:
//
//  1. The staged copy's final partial word. Every super-block size is even, so a row of an ODD number of super-blocks
//     is 2 modulo 4 bytes long: the copy moves whole words and then absorbs the leftover bytes one at a time, and the
//     last word it moves must not reach past the row's last super-block. A row of 3 Q3_K super-blocks is 330 bytes;
//     rounding the count up to words (the form this replaced) reads 332, and for the last row of a matrix that is past
//     the end of the allocation. The weight buffers here are allocated to the byte, and the parity check below runs
//     against the direct kernel, which cannot overread (it decodes straight out of the row).
//  2. Operand validation before every fast path. The fragment window derives a slice count from n_in / 256 and divides
//     by it, so n_in == 0 reached it with fragment scratch reserved; gemv / gemv_cols / gemv_dual / gemv_swiglu and the
//     expert forms now refuse a non-positive n_in, a non-positive n_out and an n_in the format cannot store, before the
//     fragment kernel, the staged copy or the Q6_K specialisation is asked. The checks below call them with fragment
//     scratch RESERVED, which is the configuration the engine actually runs in for non-Q4E models.
//  3. An x that is not 16-byte aligned. The float4 kernels need a naturally aligned base; an unaligned one now takes a
//     scalar-load kernel with the same eight products in the same order, so the result is bit-identical rather than a
//     fault. gemv_cols with a misaligned column takes one launch per column instead of refusing.
//
// Run under compute-sanitizer for the bounds half of (1):
//   compute-sanitizer --tool memcheck build/bin/tests/cuda_gemv_synth_test
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "limbo/check.hpp"
#include "limbo/cuda/gemm.hpp"
#include "limbo/cuda/gemv.hpp"
#include "limbo/quants.hpp"
#include "limbo/types.hpp"

namespace {

using limbo::Type;
namespace cu = limbo::cuda;

#define CUDA_OK(call)                                                                                  \
    do {                                                                                               \
        cudaError_t e_ = (call);                                                                       \
        if (e_ != cudaSuccess) {                                                                       \
            std::printf("FAIL %s: %s (%s:%d)\n", #call, cudaGetErrorString(e_), __FILE__, __LINE__);    \
            ++limbo::test::failures();                                                                 \
            return;                                                                                    \
        }                                                                                              \
    } while (0)

struct Case {
    uint32_t type;
    const char* name;
};

// Every format the staged path takes (staged_type() excludes F32/BF16/F16/Q6_K, which have their own kernels).
const Case kStaged[] = {
    {static_cast<uint32_t>(Type::Q8_0), "Q8_0"},     {static_cast<uint32_t>(Type::Q2_K), "Q2_K"},
    {static_cast<uint32_t>(Type::Q3_K), "Q3_K"},     {static_cast<uint32_t>(Type::Q4_K), "Q4_K"},
    {static_cast<uint32_t>(Type::Q5_K), "Q5_K"},     {static_cast<uint32_t>(Type::IQ2_S), "IQ2_S"},
    {static_cast<uint32_t>(Type::IQ3_S), "IQ3_S"},   {static_cast<uint32_t>(Type::IQ4_XS), "IQ4_XS"},
    {static_cast<uint32_t>(Type::IQ2_XXS), "IQ2_XXS"}, {static_cast<uint32_t>(Type::IQ2_XS), "IQ2_XS"},
    {static_cast<uint32_t>(Type::IQ3_XXS), "IQ3_XXS"}, {static_cast<uint32_t>(Type::IQ1_S), "IQ1_S"},
    {static_cast<uint32_t>(Type::IQ1_M), "IQ1_M"},   {static_cast<uint32_t>(Type::Q2_0), "Q2_0"},
    {static_cast<uint32_t>(Type::IQ4_NL), "IQ4_NL"}, {static_cast<uint32_t>(Type::MXFP4), "MXFP4"},
    {static_cast<uint32_t>(Type::NVFP4), "NVFP4"},
};

// A deterministic x with a realistic spread, the same shape cuda_gemv_test.cu uses.
std::vector<float> make_x(int n, uint32_t seed) {
    std::vector<float> x(static_cast<size_t>(n));
    uint32_t s = seed * 2654435761u + 12345u;
    for (int i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        const float u = static_cast<float>(s >> 8) / 16777216.0f;
        s = s * 1664525u + 1013904223u;
        const float v = static_cast<float>(s >> 8) / 16777216.0f;
        float g = (u + v - 1.0f) * 2.4f;
        if (i % 97 == 0) g *= 8.0f;
        x[static_cast<size_t>(i)] = g;
    }
    return x;
}

// Synthetic weights of one format, n_out rows of n_in elements: random bytes with the block's own scale fields pinned
// to finite values (the sub-block scales are small integers and the codebook entries are table indices, so the rest
// decodes). The CPU decoder below is the check that they are finite, not this function's promise.
std::vector<uint8_t> synth_weights(uint32_t type, int n_in, int n_out) {
    const uint64_t rb = limbo::type_bytes(type, static_cast<uint64_t>(n_in));
    std::vector<uint8_t> host(static_cast<size_t>(n_out) * rb);
    uint32_t st = 0x9e3779b9u ^ type;
    for (uint8_t& b : host) {
        st = st * 1664525u + 1013904223u;
        b = static_cast<uint8_t>(st >> 24);
    }
    const uint64_t sbb = limbo::type_bytes(type, 256);
    for (size_t b = 0; b + sbb <= host.size(); b += sbb) {
        uint8_t* p = host.data() + b;
        switch (type) {
            case static_cast<uint32_t>(Type::Q2_K):   // scales[16], qs[64], d, dmin
                p[80] = 0x00; p[81] = 0x30; p[82] = 0x00; p[83] = 0x28;
                break;
            case static_cast<uint32_t>(Type::Q3_K):   // hmask[32], qs[64], scales[12], d
                p[108] = 0x00; p[109] = 0x30;
                break;
            case static_cast<uint32_t>(Type::Q4_K):   // d, dmin, scales[12], qs[128]
            case static_cast<uint32_t>(Type::Q5_K):
                p[0] = 0x00; p[1] = 0x30; p[2] = 0x00; p[3] = 0x28;
                break;
            case static_cast<uint32_t>(Type::Q8_0):   // one fp16 d per 34-byte block, eight of them in a 256-group
                for (size_t o = 0; o + 34 <= sbb; o += 34) { p[o] = 0x00; p[o + 1] = 0x30; }
                break;
            case static_cast<uint32_t>(Type::Q2_0):   // one fp16 d per 18-byte block (64 elements)
            case static_cast<uint32_t>(Type::IQ4_NL):
                for (size_t o = 0; o + 18 <= sbb; o += 18) { p[o] = 0x00; p[o + 1] = 0x30; }
                break;
            case static_cast<uint32_t>(Type::MXFP4):   // one UE8M0 exponent byte per 17-byte block: 2^-4, or a random
                for (size_t o = 0; o + 17 <= sbb; o += 17) p[o] = 0x7c;   // byte near 255 would overflow the product
                break;
            case static_cast<uint32_t>(Type::NVFP4):   // four UE4M3 scale bytes per 36-byte block: 0.5
                for (size_t o = 0; o + 36 <= sbb; o += 36) { p[o] = 0x38; p[o + 1] = 0x38; p[o + 2] = 0x38; p[o + 3] = 0x38; }
                break;
            default:   // one fp16 d per super-block: the i-quants and the K-quants that are not above
                p[0] = 0x00; p[1] = 0x30;
                break;
        }
    }
    return host;
}

double cpu_row_dot(uint32_t type, const uint8_t* row, const float* x, int n, double* l1, bool* finite) {
    std::vector<float> w(static_cast<size_t>(n));
    if (!limbo::quants::dequant_row(type, row, w.data(), static_cast<uint64_t>(n))) {   // a type the CPU decoder lacks
        *finite = false;
        return 0;
    }
    double dot = 0, a = 0;
    bool fin = true;
    for (int i = 0; i < n; ++i) {
        const double wi = double(w[static_cast<size_t>(i)]);
        const double p = wi * double(x[i]);
        fin = fin && std::isfinite(wi);
        dot += p;
        a += std::fabs(p);
    }
    *l1 = a;
    *finite = fin;
    return dot;
}

// ---- 1. the staged copy's final partial word ----------------------------------------------------------------------
void test_staged_partial_word() {
    std::printf("-- staged copy: a row that ends inside a word (odd super-block counts)\n");
    for (const Case& c : kStaged) {
        const uint64_t sbb = limbo::type_bytes(c.type, 256);
        // every super-block size is even, so an odd count makes the row 2 modulo 4 bytes long: the case the whole-word
        // copy had to be taught about. 1, 3 and 5 super-blocks; the last row of the matrix is the one that overreads.
        for (const int nsb : {1, 3, 5}) {
            const int n_in = 256 * nsb, n_out = 9;
            const uint64_t rb = static_cast<uint64_t>(nsb) * sbb;
            const std::vector<uint8_t> host = synth_weights(c.type, n_in, n_out);
            const std::vector<float> x = make_x(n_in, 0x51ed0000u + static_cast<uint32_t>(nsb));
            void* dW = nullptr;
            float *dx = nullptr, *dy0 = nullptr, *dy1 = nullptr;
            // exactly n_out * rb bytes: the copy's last word is the last 4 bytes of the allocation for the last row
            CUDA_OK(cudaMalloc(&dW, static_cast<size_t>(n_out) * rb));
            CUDA_OK(cudaMalloc(&dx, sizeof(float) * static_cast<size_t>(n_in)));
            CUDA_OK(cudaMalloc(&dy0, sizeof(float) * static_cast<size_t>(n_out)));
            CUDA_OK(cudaMalloc(&dy1, sizeof(float) * static_cast<size_t>(n_out)));
            CUDA_OK(cudaMemcpy(dW, host.data(), host.size(), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(dx, x.data(), sizeof(float) * x.size(), cudaMemcpyHostToDevice));
            cu::gemv_set_staged(true);
            const bool ok_staged = cu::gemv(c.type, dW, dx, dy0, n_out, n_in, false, nullptr);
            cu::gemv_set_staged(false);
            const bool ok_direct = cu::gemv(c.type, dW, dx, dy1, n_out, n_in, false, nullptr);
            CUDA_OK(cudaDeviceSynchronize());
            std::vector<float> y0(static_cast<size_t>(n_out)), y1(static_cast<size_t>(n_out));
            CUDA_OK(cudaMemcpy(y0.data(), dy0, sizeof(float) * y0.size(), cudaMemcpyDeviceToHost));
            CUDA_OK(cudaMemcpy(y1.data(), dy1, sizeof(float) * y1.size(), cudaMemcpyDeviceToHost));
            cudaFree(dW);
            cudaFree(dx);
            cudaFree(dy0);
            cudaFree(dy1);

            char what[192];
            std::snprintf(what, sizeof what, "%s %d super-blocks (%llu bytes a row): staged and direct both launch", c.name, nsb,
                          static_cast<unsigned long long>(rb));
            CHECK(ok_staged && ok_direct, what);
            // bit for bit: the same bytes, the same eight products, the same order (NaN bits included, hence memcmp)
            std::snprintf(what, sizeof what, "%s %d super-blocks: the staged copy's rows are the direct kernel's, bit for bit", c.name, nsb);
            CHECK(std::memcmp(y0.data(), y1.data(), sizeof(float) * y0.size()) == 0, what);

            int finite_rows = 0;
            double worst = 0;
            for (int r = 0; r < n_out; ++r) {
                double l1 = 0;
                bool fin = false;
                const double cpu = cpu_row_dot(c.type, host.data() + static_cast<size_t>(r) * rb, x.data(), n_in, &l1, &fin);
                if (!fin) continue;
                ++finite_rows;
                worst = std::max(worst, std::fabs(double(y1[static_cast<size_t>(r)]) - cpu) / std::max(l1, 1.0));
            }
            std::snprintf(what, sizeof what, "%s %d super-blocks: %d of %d rows within 2e-5 of the CPU decoder (sum|w*x|)", c.name, nsb,
                          finite_rows, n_out);
            CHECK(finite_rows > 0 && worst <= 2e-5, what);
        }
    }
}

// ---- 2. operand validation, with fragment scratch reserved --------------------------------------------------------
void test_validation() {
    std::printf("-- operand validation (fragment scratch reserved, as the engine reserves it)\n");
    std::string err;
    CHECK(cu::gemm_init(&err), "the int8 tables reach the device");
    CHECK(cu::frag_reserve(nullptr, &err), "the default stream gets window scratch");
    const uint32_t q3k = static_cast<uint32_t>(Type::Q3_K), f32 = static_cast<uint32_t>(Type::F32);
    const int n_in = 512, n_out = 8;
    void* dW = nullptr;
    float *dx = nullptr, *dy = nullptr, *dy2 = nullptr;
    CUDA_OK(cudaMalloc(&dW, static_cast<size_t>(limbo::type_bytes(q3k, static_cast<uint64_t>(n_in))) * static_cast<size_t>(n_out)));
    // two columns at x_stride = n_in for the gemv_cols call below, plus the misalignment room the other tests use
    CUDA_OK(cudaMalloc(&dx, sizeof(float) * static_cast<size_t>(2 * n_in + 8)));
    CUDA_OK(cudaMalloc(&dy, sizeof(float) * static_cast<size_t>(2 * n_out)));   // two columns at y_stride = n_out
    CUDA_OK(cudaMalloc(&dy2, sizeof(float) * static_cast<size_t>(n_out)));
    const float* x = dx;

    // n_in == 0 is the one that reached the fragment window's slice count (a division) with scratch reserved
    CHECK(!cu::gemv(q3k, dW, x, dy, n_out, 0, false, nullptr), "gemv: n_in 0 is refused");
    CHECK(!cu::gemv(q3k, dW, x, dy, n_out, -256, false, nullptr), "gemv: a negative n_in is refused");
    CHECK(!cu::gemv(q3k, dW, x, dy, 0, n_in, false, nullptr), "gemv: n_out 0 is refused");
    CHECK(!cu::gemv(q3k, dW, x, dy, n_out, 264, false, nullptr), "gemv: 264 is not a Q3_K row (the format's block is 256)");
    CHECK(!cu::gemv(q3k, dW, x, dy, n_out, 8, false, nullptr), "gemv: 8 is not a Q3_K row");
    CHECK(!cu::gemv(0xFFFFu, dW, x, dy, n_out, n_in, false, nullptr), "gemv: an unknown type is refused");

    CHECK(!cu::gemv_cols(q3k, dW, x, n_in, dy, n_out, n_out, 0, 2, false, nullptr), "gemv_cols: n_in 0 is refused");
    CHECK(!cu::gemv_cols(q3k, dW, x, n_in, dy, n_out, n_out, -256, 2, false, nullptr), "gemv_cols: a negative n_in is refused");
    CHECK(!cu::gemv_cols(q3k, dW, x, n_in, dy, n_out, 0, n_in, 2, false, nullptr), "gemv_cols: n_out 0 is refused");

    CHECK(!cu::gemv_dual(q3k, dW, dW, x, dy, dy2, n_out, 0, nullptr), "gemv_dual: n_in 0 is refused");
    CHECK(!cu::gemv_dual(q3k, dW, dW, x, dy, dy2, n_out, -256, nullptr), "gemv_dual: a negative n_in is refused");
    CHECK(!cu::gemv_dual(q3k, dW, dW, x, dy, dy2, 0, n_in, nullptr), "gemv_dual: n_out 0 is refused");
    CHECK(!cu::gemv_dual(q3k, dW, dW, x, dy, dy2, n_out, 264, nullptr), "gemv_dual: 264 is not a Q3_K row");

    CHECK(!cu::gemv_swiglu(q3k, dW, x, x, dy, n_out, 0, false, nullptr), "gemv_swiglu: n_in 0 is refused");
    CHECK(!cu::gemv_swiglu(q3k, dW, x, x, dy, 0, n_in, false, nullptr), "gemv_swiglu: n_out 0 is refused");

    const int32_t* ids = nullptr;
    CHECK(!cu::gemv_experts(q3k, dW, 0, ids, 4, x, 0, dy, n_out, 0, nullptr), "gemv_experts: n_in 0 is refused");
    CHECK(!cu::gemv_experts(q3k, dW, 0, ids, 0, x, 0, dy, n_out, n_in, nullptr), "gemv_experts: n_sel 0 is refused");
    CHECK(!cu::gemv_experts_dual(q3k, dW, dW, 0, ids, 4, x, dy, dy2, n_out, 0, nullptr), "gemv_experts_dual: n_in 0 is refused");
    CHECK(!cu::gemv_narrow(f32, dW, x, n_in, dy, n_out, n_out, 0, 1, false, nullptr), "gemv_narrow: n_in 0 is refused");
    CHECK(!cu::embed_row(q3k, dW, ids, dy, 0, nullptr), "embed_row: n_in 0 is refused");
    CHECK(!cu::embed_rows(q3k, dW, ids, 0, dy, n_in, nullptr), "embed_rows: T 0 is refused");

    // the same calls one length over are accepted: the refusals above are the guard, not a broken kernel
    // These two are also the fragment window's bounds case, and the reason to run this file under
    // `compute-sanitizer --tool memcheck`: with scratch reserved, gemv and gemv_dual take frag_cols, whose weight
    // window is a whole number of 16-byte chunks around a row that ends inside it. dW is allocated to the byte here
    // and n_out (8) is under the window's 128-row block, so the last row's window is the end of the allocation: an
    // unbounded copy there reads up to 18 bytes past it (found exactly this way on 2026-12-06).
    CHECK(cu::gemv(q3k, dW, x, dy, n_out, n_in, false, nullptr), "gemv: 512 is a Q3_K row");
    CHECK(cu::gemv_dual(q3k, dW, dW, x, dy, dy2, n_out, n_in, nullptr), "gemv_dual: 512 is a Q3_K row");
    CHECK(cu::gemv_cols(q3k, dW, x, n_in, dy, n_out, n_out, n_in, 2, false, nullptr), "gemv_cols: 512 is a Q3_K row");
    CUDA_OK(cudaDeviceSynchronize());
    cu::frag_release(nullptr);
    cudaFree(dW);
    cudaFree(dx);
    cudaFree(dy);
    cudaFree(dy2);
}

// ---- 3. an x that is not 16-byte aligned --------------------------------------------------------------------------
void test_unaligned_x() {
    std::printf("-- x not 16-byte aligned (scalar-load kernel) and a misaligned column\n");
    const uint32_t type = static_cast<uint32_t>(Type::Q3_K);
    const int n_in = 256 * 3, n_out = 16;
    const uint64_t rb = limbo::type_bytes(type, static_cast<uint64_t>(n_in));
    const std::vector<uint8_t> host = synth_weights(type, n_in, n_out);
    const std::vector<float> xv = make_x(n_in + 8, 0xa5a5u);
    void* dW = nullptr;
    float* dx = nullptr;
    CUDA_OK(cudaMalloc(&dW, static_cast<size_t>(n_out) * rb));
    CUDA_OK(cudaMalloc(&dx, sizeof(float) * static_cast<size_t>(n_in + 8)));
    CUDA_OK(cudaMemcpy(dW, host.data(), host.size(), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(dx, xv.data(), sizeof(float) * xv.size(), cudaMemcpyHostToDevice));

    std::vector<float> y_ref;
    for (int off : {0, 1, 2, 3}) {   // 0 is 16-byte aligned, 1..3 are not (4- and 8-byte aligned)
        // the SAME values at a different address: only the alignment of the base changes, so a difference in the
        // result can only come from the kernel that was chosen
        CUDA_OK(cudaMemcpy(dx + off, xv.data(), sizeof(float) * static_cast<size_t>(n_in), cudaMemcpyHostToDevice));
        std::vector<float> y(static_cast<size_t>(n_out));
        float* dy = nullptr;
        CUDA_OK(cudaMalloc(&dy, sizeof(float) * static_cast<size_t>(n_out)));
        CHECK(cu::gemv(type, dW, dx + off, dy, n_out, n_in, false, nullptr), "gemv takes an x at any alignment");
        CUDA_OK(cudaDeviceSynchronize());
        CUDA_OK(cudaMemcpy(y.data(), dy, sizeof(float) * y.size(), cudaMemcpyDeviceToHost));
        cudaFree(dy);
        if (off == 0) {
            y_ref = y;
            continue;
        }
        // The scalar-x kernel is a different instruction mix (eight scalar loads instead of two vector ones); the eight
        // products and their order are the same, so the bits are expected to be too.
        double worst = 0, scale = 0;
        for (size_t i = 0; i < y.size(); ++i) {
            worst = std::max(worst, std::fabs(double(y[i]) - double(y_ref[i])));
            scale = std::max(scale, std::fabs(double(y_ref[i])));
        }
        char what[192];
        std::snprintf(what, sizeof what, "gemv with x + %d float: the same bits as the aligned base (worst |d| %.3e of %.3e)", off, worst, scale);
        CHECK(std::memcmp(y.data(), y_ref.data(), sizeof(float) * y.size()) == 0, what);
    }

    // gemv_cols with a column that is not 16-byte aligned: one launch per column, and each column's bits are gemv()'s
    const int C = 2;
    const std::vector<float> xc = make_x(n_in * C, 0x777u);
    float* dxc = nullptr;
    float* dyc = nullptr;
    CUDA_OK(cudaMalloc(&dxc, sizeof(float) * static_cast<size_t>(n_in * C)));
    CUDA_OK(cudaMalloc(&dyc, sizeof(float) * static_cast<size_t>(n_out * C)));
    CUDA_OK(cudaMemcpy(dxc, xc.data(), sizeof(float) * xc.size(), cudaMemcpyHostToDevice));
    // x_stride 1 float: column 1 starts 4 bytes in, which no column kernel can read
    CHECK(cu::gemv_cols(type, dW, dxc, 1, dyc, n_out, n_out, n_in, C, false, nullptr), "gemv_cols takes a misaligned column");
    CUDA_OK(cudaDeviceSynchronize());
    std::vector<float> ycols(static_cast<size_t>(C) * static_cast<size_t>(n_out));
    CUDA_OK(cudaMemcpy(ycols.data(), dyc, sizeof(float) * ycols.size(), cudaMemcpyDeviceToHost));
    for (int c = 0; c < C; ++c) {
        float* dy = nullptr;
        CUDA_OK(cudaMalloc(&dy, sizeof(float) * static_cast<size_t>(n_out)));
        CHECK(cu::gemv(type, dW, dxc + static_cast<size_t>(c) * 1, dy, n_out, n_in, false, nullptr), "the column's own gemv launches");
        CUDA_OK(cudaDeviceSynchronize());
        std::vector<float> y(static_cast<size_t>(n_out));
        CUDA_OK(cudaMemcpy(y.data(), dy, sizeof(float) * y.size(), cudaMemcpyDeviceToHost));
        cudaFree(dy);
        char what[160];
        std::snprintf(what, sizeof what, "gemv_cols column %d (stride 1 float): the column's bits are gemv()'s", c);
        CHECK(std::memcmp(y.data(), ycols.data() + static_cast<size_t>(c) * static_cast<size_t>(n_out), sizeof(float) * y.size()) == 0,
              what);
    }
    cudaFree(dW);
    cudaFree(dx);
    cudaFree(dxc);
    cudaFree(dyc);
}

// ---- 4. the fragment-backed fused forms, on the two streams the engine reserves -------------------------------------------------
// gpu.cu reserves window scratch on two explicit streams for a non-Q4E model, and gemv_dual / gemv_swiglu take the
// fragment route there (an integer-quantised activation), not the fused FP32 kernel. The fused checks in
// cuda_gemv_test.cu run on the default stream *before* that scratch exists, so they exercise the other route: this is
// the arrangement the engine actually has, and both routes are held to the same bar.
void test_frag_fused_two_streams() {
    std::printf("-- the fragment-backed fused forms on two reserved streams (the engine's own arrangement)\n");
    std::string err;
    CHECK(cu::gemm_init(&err), "the int8 tables reach the device");
    cudaStream_t s1 = nullptr, s2 = nullptr, plain = nullptr;
    CUDA_OK(cudaStreamCreate(&s1));
    CUDA_OK(cudaStreamCreate(&s2));
    CUDA_OK(cudaStreamCreate(&plain));   // no scratch: the FP32 fused kernels
    CHECK(cu::frag_reserve(s1, &err) && cu::frag_reserve(s2, &err), "both streams get window scratch");

    const uint32_t type = static_cast<uint32_t>(Type::IQ3_S);   // a format the fragment window takes
    const int n_in = 512, n_out = 512;
    const uint64_t rb = limbo::type_bytes(type, static_cast<uint64_t>(n_in));
    const std::vector<uint8_t> h0 = synth_weights(type, n_in, n_out), h1 = synth_weights(type, n_in, n_out);
    const std::vector<float> x = make_x(n_in, 0xf00du), u = make_x(n_in, 0xbeefu);
    void* dW0 = nullptr;
    void* dW1 = nullptr;
    float *dx = nullptr, *du = nullptr, *dy0 = nullptr, *dy1 = nullptr;
    CUDA_OK(cudaMalloc(&dW0, static_cast<size_t>(n_out) * rb));
    CUDA_OK(cudaMalloc(&dW1, static_cast<size_t>(n_out) * rb));
    CUDA_OK(cudaMalloc(&dx, sizeof(float) * static_cast<size_t>(n_in)));
    CUDA_OK(cudaMalloc(&du, sizeof(float) * static_cast<size_t>(n_in)));
    CUDA_OK(cudaMalloc(&dy0, sizeof(float) * static_cast<size_t>(n_out)));
    CUDA_OK(cudaMalloc(&dy1, sizeof(float) * static_cast<size_t>(n_out)));
    CUDA_OK(cudaMemcpy(dW0, h0.data(), h0.size(), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(dW1, h1.data(), h1.size(), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(dx, x.data(), sizeof(float) * x.size(), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(du, u.data(), sizeof(float) * u.size(), cudaMemcpyHostToDevice));
    CHECK(cu::frag_takes(type, n_in, n_out, s1), "the stream with scratch takes the fragment route for this type");

    // the dual form: y0 = W0 x and y1 = W1 x, fragment-backed on s1, FP32-fused on a stream without scratch
    std::vector<float> frag0(static_cast<size_t>(n_out)), frag1(static_cast<size_t>(n_out));
    float* dy0b = nullptr;
    float* dy1b = nullptr;
    CUDA_OK(cudaMalloc(&dy0b, sizeof(float) * static_cast<size_t>(n_out)));
    CUDA_OK(cudaMalloc(&dy1b, sizeof(float) * static_cast<size_t>(n_out)));
    CHECK(cu::gemv_dual(type, dW0, dW1, dx, dy0, dy1, n_out, n_in, s1), "gemv_dual launches on the reserved stream");
    CUDA_OK(cudaStreamSynchronize(s1));
    CUDA_OK(cudaMemcpy(frag0.data(), dy0, sizeof(float) * frag0.size(), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(frag1.data(), dy1, sizeof(float) * frag1.size(), cudaMemcpyDeviceToHost));
    CHECK(cu::gemv_dual(type, dW0, dW1, dx, dy0b, dy1b, n_out, n_in, plain), "gemv_dual launches without scratch");
    CUDA_OK(cudaStreamSynchronize(plain));
    std::vector<float> fp0(static_cast<size_t>(n_out)), fp1(static_cast<size_t>(n_out));
    CUDA_OK(cudaMemcpy(fp0.data(), dy0b, sizeof(float) * fp0.size(), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(fp1.data(), dy1b, sizeof(float) * fp1.size(), cudaMemcpyDeviceToHost));
    for (int which = 0; which < 2; ++which) {
        const std::vector<float>& fr = which ? frag1 : frag0;
        const std::vector<float>& fp = which ? fp1 : fp0;
        const std::vector<uint8_t>& hw = which ? h1 : h0;
        double worst = 0;
        for (int r = 0; r < n_out; ++r) {
            double l1 = 0;
            bool fin = false;
            const double cpu = cpu_row_dot(type, hw.data() + static_cast<size_t>(r) * rb, x.data(), n_in, &l1, &fin);
            if (!fin) continue;
            worst = std::max(worst, std::fabs(double(fr[static_cast<size_t>(r)]) - cpu) / std::max(l1, 1.0));
            worst = std::max(worst, std::fabs(double(fp[static_cast<size_t>(r)]) - cpu) / std::max(l1, 1.0));
        }
        char what[192];
        std::snprintf(what, sizeof what, "gemv_dual matrix %d: both routes within 2e-4 of the CPU decoder (worst %.2e)", which, worst);
        CHECK(worst <= 2e-4, what);
    }

    // the swiglu form: y = W (silu(g) * u), fragment-backed on s2
    std::vector<float> hh(static_cast<size_t>(n_in));
    for (int i = 0; i < n_in; ++i)
        hh[static_cast<size_t>(i)] = x[static_cast<size_t>(i)] / (1.0f + std::exp(-x[static_cast<size_t>(i)])) *
                                     u[static_cast<size_t>(i)];
    float* dy2 = nullptr;
    CUDA_OK(cudaMalloc(&dy2, sizeof(float) * static_cast<size_t>(n_out)));
    CHECK(cu::gemv_swiglu(type, dW0, dx, du, dy2, n_out, n_in, false, s2), "gemv_swiglu launches on the reserved stream");
    CUDA_OK(cudaStreamSynchronize(s2));
    std::vector<float> sw(static_cast<size_t>(n_out));
    CUDA_OK(cudaMemcpy(sw.data(), dy2, sizeof(float) * sw.size(), cudaMemcpyDeviceToHost));
    double worst = 0;
    for (int r = 0; r < n_out; ++r) {
        double l1 = 0;
        bool fin = false;
        const double cpu = cpu_row_dot(type, h0.data() + static_cast<size_t>(r) * rb, hh.data(), n_in, &l1, &fin);
        if (!fin) continue;
        worst = std::max(worst, std::fabs(double(sw[static_cast<size_t>(r)]) - cpu) / std::max(l1, 1.0));
    }
    CHECK(worst <= 2e-4, "gemv_swiglu (fragment-backed): within 2e-4 of the CPU decoder's silu(g)*u product");

    cudaFree(dW0);
    cudaFree(dW1);
    cudaFree(dx);
    cudaFree(du);
    cudaFree(dy0);
    cudaFree(dy1);
    cudaFree(dy0b);
    cudaFree(dy1b);
    cudaFree(dy2);
    cu::frag_release(s1);
    cu::frag_release(s2);
    cudaStreamDestroy(s1);
    cudaStreamDestroy(s2);
    cudaStreamDestroy(plain);
}

// ---- 5. the R4 and shared-x column forms, forced by shape ----------------------------------------------------------------
void test_cols_forms() {
    std::printf("-- multi-column forms (R4 rows-per-warp and the shared-x kernel), forced by shape\n");
    const uint32_t type = static_cast<uint32_t>(Type::Q3_K);
    const int n_in = 256 * 32, n_out = 2048, C = 2;   // n_sb 32 and even, n_out >= LIMBO_GEMV_R4_ROWS (2048)
    const uint64_t rb = limbo::type_bytes(type, static_cast<uint64_t>(n_in));
    const std::vector<uint8_t> host = synth_weights(type, n_in, n_out);
    const std::vector<float> x = make_x(n_in * C, 0x1234u);
    void* dW = nullptr;
    float *dx = nullptr, *dy = nullptr;
    CUDA_OK(cudaMalloc(&dW, static_cast<size_t>(n_out) * rb));
    CUDA_OK(cudaMalloc(&dx, sizeof(float) * static_cast<size_t>(n_in * C)));
    CUDA_OK(cudaMalloc(&dy, sizeof(float) * static_cast<size_t>(n_out * C)));
    CUDA_OK(cudaMemcpy(dW, host.data(), host.size(), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(dx, x.data(), sizeof(float) * x.size(), cudaMemcpyHostToDevice));
    CHECK(cu::gemv_cols(type, dW, dx, n_in, dy, n_out, n_out, n_in, C, false, nullptr), "gemv_cols launches the column form");
    CUDA_OK(cudaDeviceSynchronize());
    std::vector<float> yc(static_cast<size_t>(C) * static_cast<size_t>(n_out));
    CUDA_OK(cudaMemcpy(yc.data(), dy, sizeof(float) * yc.size(), cudaMemcpyDeviceToHost));
    for (int c = 0; c < C; ++c) {
        float* dy1 = nullptr;
        CUDA_OK(cudaMalloc(&dy1, sizeof(float) * static_cast<size_t>(n_out)));
        CHECK(cu::gemv(type, dW, dx + static_cast<size_t>(c) * static_cast<size_t>(n_in), dy1, n_out, n_in, false, nullptr),
              "the single-column gemv launches");
        CUDA_OK(cudaDeviceSynchronize());
        std::vector<float> y(static_cast<size_t>(n_out));
        CUDA_OK(cudaMemcpy(y.data(), dy1, sizeof(float) * y.size(), cudaMemcpyDeviceToHost));
        cudaFree(dy1);
        char what[160];
        std::snprintf(what, sizeof what, "column %d of %d (32 super-blocks, 2048 rows): the column's bits are gemv()'s", c, C);
        CHECK(std::memcmp(y.data(), yc.data() + static_cast<size_t>(c) * static_cast<size_t>(n_out), sizeof(float) * y.size()) == 0,
              what);
    }
    cudaFree(dW);
    cudaFree(dx);
    cudaFree(dy);
}

}  // namespace

int main() {
    int devs = 0;
    if (cudaGetDeviceCount(&devs) != cudaSuccess || devs < 1) {
        std::printf("SKIP cuda_gemv_synth_test: no CUDA device\n");
        return 0;
    }
    std::string err;
    if (!cu::init_tables(&err)) {
        std::printf("FAIL cuda_gemv_synth_test: init_tables: %s\n", err.c_str());
        return limbo::test::finish("cuda_gemv_synth_test");
    }
    test_staged_partial_word();
    test_validation();
    test_unaligned_x();
    test_frag_fused_two_streams();
    test_cols_forms();
    return limbo::test::finish("cuda_gemv_synth_test");
}
