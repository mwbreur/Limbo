// Copyright (c) 2026 ITERFORM, Michiel Breur (mwbreur). SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// tests/ink_host_moe_test.cpp — Inkling-2's routed experts on the CPU (src/ink_host_moe.cpp), against a double-precision
// reference built from independently decoded weights.
//
// The reference decodes every weight through quants::dequant_row (not the kernel's own bf16 shift) and takes the dots in
// double, so a wrong stride, a wrong scale, a wrong summation order or a wrong SiTU shows up as a difference; the kernel's
// result must also be BIT-identical whatever the thread count, because the work is split by rows and the per-token sum is
// taken in the router's selection order.
#include "limbo/check.hpp"
#include "limbo/ink_host_moe.hpp"
#include "limbo/quants.hpp"
#include "limbo/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using limbo::Type;
using limbo::inkhost::HostMoe;
using limbo::inkhost::LayerExperts;
using limbo::inkhost::Shape;

namespace {

uint16_t to_bf16(float f) {
    uint32_t b;
    std::memcpy(&b, &f, 4);
    b += 0x7FFFu + ((b >> 16) & 1u);   // round to nearest even
    return uint16_t(b >> 16);
}

// Random weights in the given type, as the bytes a GGUF would hold, [rows][cols] per expert.
std::vector<uint8_t> make_weights(uint32_t type, size_t n_elems, std::mt19937& rng) {
    std::uniform_real_distribution<float> d(-0.2f, 0.2f);
    std::vector<uint8_t> out;
    if (type == static_cast<uint32_t>(Type::BF16)) {
        out.resize(n_elems * 2);
        for (size_t i = 0; i < n_elems; ++i) {
            const uint16_t h = to_bf16(d(rng));
            std::memcpy(&out[i * 2], &h, 2);
        }
    } else if (type == static_cast<uint32_t>(Type::F16)) {
        out.resize(n_elems * 2);
        for (size_t i = 0; i < n_elems; ++i) {
            const uint16_t h = limbo::quants::f32_to_f16(d(rng));
            std::memcpy(&out[i * 2], &h, 2);
        }
    } else if (type == static_cast<uint32_t>(Type::NVFP4)) {
        // 64 elements in 36 bytes: any byte pattern is a valid block (the nibbles index a 16-entry table, a scale byte is a
        // UE4M3), including the 0x00 and 0x7F scales ggml decodes to zero, so the bytes are simply random, with the quirk
        // scales over-represented to be sure they are exercised.
        out.resize(n_elems / 64 * 36);
        std::uniform_int_distribution<int> byte(0, 255), quirk(0, 15);
        for (size_t i = 0; i < out.size(); ++i) out[i] = uint8_t(byte(rng));
        for (size_t b = 0; b < out.size(); b += 36)
            for (int s = 0; s < 4; ++s) {
                const int q = quirk(rng);
                if (q == 0) out[b + size_t(s)] = 0x00;
                else if (q == 1) out[b + size_t(s)] = 0x7f;
                else out[b + size_t(s)] = uint8_t(0x30 + (out[b + size_t(s)] & 0x1f));   // scales around 2^-1..2^1: sane magnitudes
            }
    } else {   // F32
        out.resize(n_elems * 4);
        for (size_t i = 0; i < n_elems; ++i) {
            const float f = d(rng);
            std::memcpy(&out[i * 4], &f, 4);
        }
    }
    return out;
}

double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }

// The device's arithmetic (src/cuda/ink_moe.cu) in double, from independently decoded weights.
std::vector<float> reference(const Shape& s, const LayerExperts& L, const std::vector<float>& x, int x_stride,
                             const std::vector<int32_t>& ids, const std::vector<float>& w, int T) {
    const int ne = s.n_embd, nf = s.n_ff;
    const size_t gu_elems = size_t(2 * nf) * size_t(ne), dn_elems = size_t(ne) * size_t(nf);
    const size_t gu_bytes = limbo::type_bytes(L.gu_type, gu_elems), dn_bytes = limbo::type_bytes(L.dn_type, dn_elems);
    std::vector<float> out(size_t(T) * size_t(ne));
    std::vector<float> gu(gu_elems), dn(dn_elems);
    for (int t = 0; t < T; ++t) {
        std::vector<double> acc(size_t(ne), 0.0);
        const float* xt = x.data() + size_t(t) * size_t(x_stride);
        for (int i = 0; i < s.n_used; ++i) {
            const int p = t * s.n_used + i, e = ids[size_t(p)];
            limbo::quants::dequant_row(L.gu_type, L.gate_up + size_t(e) * gu_bytes, gu.data(), gu_elems);
            limbo::quants::dequant_row(L.dn_type, L.down + size_t(e) * dn_bytes, dn.data(), dn_elems);
            const double gs = L.gu_scale ? L.gu_scale[e] : 1.0, ds = L.dn_scale ? L.dn_scale[e] : 1.0;
            std::vector<double> h(static_cast<size_t>(nf));
            for (int j = 0; j < nf; ++j) {
                double g = 0, u = 0;
                for (int k = 0; k < ne; ++k) {
                    g += double(gu[size_t(j) * size_t(ne) + size_t(k)]) * double(xt[k]);
                    u += double(gu[size_t(nf + j) * size_t(ne) + size_t(k)]) * double(xt[k]);
                }
                g *= gs;
                u *= gs;
                h[size_t(j)] = (double(s.beta) * std::tanh(g / s.beta) * sigmoid(g)) * (double(s.lin_beta) * std::tanh(u / s.lin_beta));
            }
            for (int r = 0; r < ne; ++r) {
                double d = 0;
                for (int j = 0; j < nf; ++j) d += double(dn[size_t(r) * size_t(nf) + size_t(j)]) * h[size_t(j)];
                acc[size_t(r)] += (d * ds) * double(w[size_t(p)]);
            }
        }
        for (int r = 0; r < ne; ++r) out[size_t(t) * size_t(ne) + size_t(r)] = float(acc[size_t(r)]);
    }
    return out;
}

double max_rel(const std::vector<float>& a, const std::vector<float>& b) {
    double worst = 0, rms = 0;
    for (float v : b) rms += double(v) * double(v);
    rms = std::sqrt(rms / double(b.size())) + 1e-30;
    for (size_t i = 0; i < a.size(); ++i) worst = std::max(worst, std::fabs(double(a[i]) - double(b[i])) / rms);
    return worst;
}

struct Case {
    const char* name;
    Shape s;
    uint32_t gu_type, dn_type;
    int T, x_stride;
    bool scales;
    double tol;
};

void run_case(const Case& c) {
    std::mt19937 rng(1234);
    const Shape& s = c.s;
    const size_t gu_per = size_t(2 * s.n_ff) * size_t(s.n_embd), dn_per = size_t(s.n_embd) * size_t(s.n_ff);
    const std::vector<uint8_t> gu = make_weights(c.gu_type, gu_per * size_t(s.n_expert), rng);
    const std::vector<uint8_t> dn = make_weights(c.dn_type, dn_per * size_t(s.n_expert), rng);
    std::uniform_real_distribution<float> sc(0.5f, 1.5f), xd(-1.0f, 1.0f), wd(0.05f, 0.4f);
    std::vector<float> gus(size_t(s.n_expert)), dns(size_t(s.n_expert));
    for (auto& v : gus) v = sc(rng);
    for (auto& v : dns) v = sc(rng);
    LayerExperts L;
    L.gate_up = gu.data();
    L.down = dn.data();
    L.gu_type = c.gu_type;
    L.dn_type = c.dn_type;
    if (c.scales) {
        L.gu_scale = gus.data();
        L.dn_scale = dns.data();
    }
    std::vector<float> x(size_t(c.T) * size_t(c.x_stride));
    for (auto& v : x) v = xd(rng);
    // Selections like a router's: n_used distinct experts per token, some experts chosen by several tokens.
    std::vector<int32_t> ids(size_t(c.T) * size_t(s.n_used));
    std::vector<float> w(ids.size());
    for (int t = 0; t < c.T; ++t) {
        std::vector<int> pool(size_t(s.n_expert));
        for (int e = 0; e < s.n_expert; ++e) pool[size_t(e)] = e;
        std::shuffle(pool.begin(), pool.end(), rng);
        for (int i = 0; i < s.n_used; ++i) {
            ids[size_t(t * s.n_used + i)] = pool[size_t(i)];
            w[size_t(t * s.n_used + i)] = wd(rng);
        }
    }
    const std::vector<float> want = reference(s, L, x, c.x_stride, ids, w, c.T);

    std::vector<float> got1(want.size(), -1.0f), got4(want.size(), -2.0f);
    std::string err;
    HostMoe one(1), four(4);
    const bool ok1 = one.run(s, L, x.data(), c.x_stride, ids.data(), w.data(), c.T, got1.data(), &err);
    const bool ok4 = four.run(s, L, x.data(), c.x_stride, ids.data(), w.data(), c.T, got4.data(), &err);
    const std::string n = c.name;
    CHECK(ok1 && ok4, (n + ": runs").c_str());
    const double e1 = max_rel(got1, want);
    std::printf("     %s: max |diff| / rms = %.2e (1 thread), tolerance %.0e\n", c.name, e1, c.tol);
    CHECK(e1 < c.tol, (n + ": matches the double-precision reference").c_str());
    CHECK(std::memcmp(got1.data(), got4.data(), got1.size() * sizeof(float)) == 0, (n + ": bit-identical at 1 and 4 threads").c_str());
}

// A layer split between the card and the host. The host's run under on_card must equal the reference over ITS pairs alone
// (the card's pairs given weight 0), whatever the thread count; the host's run under the complement mask must cover the
// rest; and the two must add up to the unsplit run. A batch whose experts are all on the card makes exact zeros.
void run_mask_case(const char* name, const Shape& s, uint32_t gu_type, uint32_t dn_type, int T, double tol) {
    std::mt19937 rng(4321);
    const size_t gu_per = size_t(2 * s.n_ff) * size_t(s.n_embd), dn_per = size_t(s.n_embd) * size_t(s.n_ff);
    const std::vector<uint8_t> gu = make_weights(gu_type, gu_per * size_t(s.n_expert), rng);
    const std::vector<uint8_t> dn = make_weights(dn_type, dn_per * size_t(s.n_expert), rng);
    std::uniform_real_distribution<float> sc(0.5f, 1.5f), xd(-1.0f, 1.0f), wd(0.05f, 0.4f);
    std::vector<float> gus(size_t(s.n_expert)), dns(size_t(s.n_expert));
    for (auto& v : gus) v = sc(rng);
    for (auto& v : dns) v = sc(rng);
    LayerExperts L;
    L.gate_up = gu.data();
    L.down = dn.data();
    L.gu_type = gu_type;
    L.dn_type = dn_type;
    L.gu_scale = gus.data();
    L.dn_scale = dns.data();
    const int stride = s.n_embd;
    std::vector<float> x(size_t(T) * size_t(stride));
    for (auto& v : x) v = xd(rng);
    std::vector<int32_t> ids(size_t(T) * size_t(s.n_used));
    std::vector<float> w(ids.size());
    for (int t = 0; t < T; ++t) {
        std::vector<int> pool(size_t(s.n_expert));
        for (int e = 0; e < s.n_expert; ++e) pool[size_t(e)] = e;
        std::shuffle(pool.begin(), pool.end(), rng);
        for (int i = 0; i < s.n_used; ++i) {
            ids[size_t(t * s.n_used + i)] = pool[size_t(i)];
            w[size_t(t * s.n_used + i)] = wd(rng);
        }
    }
    // Half the experts on the card, picked at random.
    std::vector<uint8_t> card(size_t(s.n_expert), 0), host(size_t(s.n_expert), 0);
    for (int e = 0; e < s.n_expert; ++e) card[size_t(e)] = (rng() & 1u) ? 1 : 0;
    for (int e = 0; e < s.n_expert; ++e) host[size_t(e)] = card[size_t(e)] ? 0 : 1;
    const auto only = [&](const std::vector<uint8_t>& keep_off) {   // w with the pairs of experts flagged in keep_off zeroed
        std::vector<float> ww = w;
        for (size_t p = 0; p < ww.size(); ++p)
            if (keep_off[size_t(ids[p])]) ww[p] = 0.0f;
        return ww;
    };
    const std::string n = name;
    const size_t n_out = size_t(T) * size_t(s.n_embd);
    std::vector<float> full(n_out, -1.0f), a1(n_out, -1.0f), a4(n_out, -2.0f), b1(n_out, -3.0f), none_out(n_out, -4.0f), zero_out(n_out, -5.0f);
    std::string err;
    HostMoe one(1), four(4);
    CHECK(one.run(s, L, x.data(), stride, ids.data(), w.data(), T, full.data(), &err), (n + ": the unsplit run").c_str());
    CHECK(one.run(s, L, x.data(), stride, ids.data(), w.data(), T, a1.data(), &err, card.data()) &&
              four.run(s, L, x.data(), stride, ids.data(), w.data(), T, a4.data(), &err, card.data()),
          (n + ": the host's share runs").c_str());
    CHECK(one.run(s, L, x.data(), stride, ids.data(), w.data(), T, b1.data(), &err, host.data()), (n + ": the complement runs").c_str());
    // the host's share against the reference over its pairs alone (the card's pairs weigh 0 there)
    const std::vector<float> want_host = reference(s, L, x, stride, ids, only(card), T);
    const double e1 = max_rel(a1, want_host);
    std::printf("     %s: host share max |diff| / rms = %.2e against the reference over its own pairs\n", name, e1);
    CHECK(e1 < tol, (n + ": the host's share matches the reference over its own pairs").c_str());
    CHECK(std::memcmp(a1.data(), a4.data(), a1.size() * sizeof(float)) == 0, (n + ": the host's share is bit-identical at 1 and 4 threads").c_str());
    // the two shares add up to the unsplit run: only the order of the adds differs
    std::vector<float> sum(n_out);
    for (size_t i = 0; i < n_out; ++i) sum[i] = a1[i] + b1[i];
    const double es = max_rel(sum, full);
    std::printf("     %s: card-share + host-share vs the unsplit run: max |diff| / rms = %.2e\n", name, es);
    CHECK(es < tol, (n + ": the two shares add up to the unsplit run").c_str());
    // the count a caller uses to skip a call
    int want_n = 0;
    for (size_t p = 0; p < ids.size(); ++p) want_n += card[size_t(ids[p])] ? 0 : 1;
    CHECK(HostMoe::host_pairs(ids.data(), int(ids.size()), card.data(), s.n_expert) == want_n, (n + ": host_pairs counts the host's pairs").c_str());
    CHECK(HostMoe::host_pairs(ids.data(), int(ids.size()), nullptr, s.n_expert) == int(ids.size()), (n + ": no mask: every pair is the host's").c_str());
    // no mask == a mask that puts nothing on the card
    const std::vector<uint8_t> nothing(size_t(s.n_expert), 0);
    CHECK(one.run(s, L, x.data(), stride, ids.data(), w.data(), T, none_out.data(), &err, nothing.data()) &&
              std::memcmp(none_out.data(), full.data(), n_out * sizeof(float)) == 0,
          (n + ": an empty mask is the unsplit run, bit for bit").c_str());
    // everything on the card: nothing to do, exact zeros, and the call still succeeds
    const std::vector<uint8_t> all(size_t(s.n_expert), 1);
    CHECK(one.run(s, L, x.data(), stride, ids.data(), w.data(), T, zero_out.data(), &err, all.data()) &&
              std::all_of(zero_out.begin(), zero_out.end(), [](float v) { return v == 0.0f; }),
          (n + ": every expert on the card: exact zeros").c_str());
}

}  // namespace


// Full-range weight bytes (negative int8 codes, every nibble), with each block's fp16 scale fields kept finite: a NaN or an infinity
// would compare equal to itself bit for bit and prove nothing.
static void fill_blocks(std::vector<uint8_t>& v, uint32_t ty, uint64_t& rng) {
    for (uint8_t& b : v) { rng = rng * 6364136223846793005ull + 1442695040888963407ull; b = uint8_t(rng >> 40); }
    const size_t bs = ty == uint32_t(limbo::Type::Q8_0) ? 34 : ty == uint32_t(limbo::Type::Q5_0) ? 22 : ty == uint32_t(limbo::Type::MXFP4) ? 17 : ty == uint32_t(limbo::Type::IQ4_XS) ? 136 : 144;
    for (size_t o = 0; o + bs <= v.size(); o += bs) {
        if (ty == uint32_t(limbo::Type::MXFP4)) v[o] = uint8_t(118 + (v[o] & 15)); else v[o + 1] &= 0x3f;
        if (ty == uint32_t(limbo::Type::Q4_K)) v[o + 3] &= 0x3f;
    }
}

void test_fused_quant_dots() {
    using namespace limbo::inkhost;
    const uint32_t types[] = {
        static_cast<uint32_t>(limbo::Type::Q8_0),
        static_cast<uint32_t>(limbo::Type::IQ4_XS),
        static_cast<uint32_t>(limbo::Type::Q4_K),
        static_cast<uint32_t>(limbo::Type::Q5_0),
        static_cast<uint32_t>(limbo::Type::MXFP4),
    };
    const char* names[] = {"Q8_0", "IQ4_XS", "Q4_K", "Q5_0", "MXFP4"};
    const Shape sh{256, 32, 4, 2, 6.0f, 2.5f};   // the last two are the SwiGLU clamp and the routed scale: left 0 every output is 0
    std::vector<float> x(2 * 256);
    uint64_t rng = 0x123456789abcdef0ull;
    auto next_u32 = [&]() { rng = rng * 6364136223846793005ull + 1442695040888963407ull; return uint32_t(rng >> 32); };
    for (float& v : x) v = (float(int(next_u32() & 255) - 128) / 128.0f);
    for (int i = 0; i < 256; ++i) x[256 + i] = x[i];
    const int32_t ids1[2] = {1, 3}, ids2[4] = {1, 3, 1, 3};
    const float w1[2] = {0.6f, 0.4f}, w2[4] = {0.6f, 0.4f, 0.6f, 0.4f};
    HostMoe moe(2);
    for (int ti = 0; ti < 5; ++ti) {
        const uint32_t ty = types[ti];
        const uint64_t rb_gu = limbo::type_bytes(ty, uint64_t(sh.n_embd));
        const uint64_t rb_dn = limbo::type_bytes(ty, uint64_t(sh.n_ff));
        if (rb_dn == 0 || sh.n_ff % limbo::type_info(ty)->block_elems != 0) {
            std::vector<uint8_t> gu(size_t(sh.n_expert) * size_t(2 * sh.n_ff) * size_t(rb_gu));
            fill_blocks(gu, ty, rng);
            std::vector<uint16_t> dn(size_t(sh.n_expert) * size_t(sh.n_embd) * size_t(sh.n_ff), 0x3c00);
            LayerExperts L{};
            L.gate_up = gu.data(); L.down = reinterpret_cast<const uint8_t*>(dn.data());
            L.gu_type = ty; L.dn_type = static_cast<uint32_t>(limbo::Type::BF16);
            std::vector<float> out1(256, 0.0f), out2(2 * 256, 0.0f);
            std::string err;
            CHECK(moe.run(sh, L, x.data(), 256, ids1, w1, 1, out1.data(), &err), names[ti]);
            CHECK(moe.run(sh, L, x.data(), 256, ids2, w2, 2, out2.data(), &err), names[ti]);
            bool eq = std::memcmp(out1.data(), out2.data(), 256 * sizeof(float)) == 0, live = false;
            for (int i = 0; i < 256; ++i) live = live || out1[size_t(i)] != 0.0f;
            const std::string lbl = std::string(names[ti]) + ": fused 1-token dot bit-identical to 2-token decode+dot";
            CHECK(live, (std::string(names[ti]) + ": the outputs compared are not all zero").c_str());
            CHECK(eq, lbl.c_str());
        } else {
            std::vector<uint8_t> gu(size_t(sh.n_expert) * size_t(2 * sh.n_ff) * size_t(rb_gu));
            std::vector<uint8_t> dn(size_t(sh.n_expert) * size_t(sh.n_embd) * size_t(rb_dn));
            fill_blocks(gu, ty, rng);
            fill_blocks(dn, ty, rng);
            LayerExperts L{};
            L.gate_up = gu.data(); L.down = dn.data(); L.gu_type = ty; L.dn_type = ty;
            std::vector<float> out1(256, 0.0f), out2(2 * 256, 0.0f);
            std::string err;
            CHECK(moe.run(sh, L, x.data(), 256, ids1, w1, 1, out1.data(), &err), names[ti]);
            CHECK(moe.run(sh, L, x.data(), 256, ids2, w2, 2, out2.data(), &err), names[ti]);
            bool eq = std::memcmp(out1.data(), out2.data(), 256 * sizeof(float)) == 0, live = false;
            for (int i = 0; i < 256; ++i) live = live || out1[size_t(i)] != 0.0f;
            const std::string lbl = std::string(names[ti]) + ": fused 1-token dot bit-identical to 2-token decode+dot";
            CHECK(live, (std::string(names[ti]) + ": the outputs compared are not all zero").c_str());
            CHECK(eq, lbl.c_str());
        }
    }
}

int main() {
    const uint32_t BF = static_cast<uint32_t>(Type::BF16), F16 = static_cast<uint32_t>(Type::F16), F32 = static_cast<uint32_t>(Type::F32);
    Shape small{256, 96, 16, 4, 6.0f, 2.5f};
    run_case({"bf16 decode (T=1)", small, BF, BF, 1, 256, true, 2e-5});
    run_case({"bf16 piece (T=37, experts shared by tokens)", small, BF, BF, 37, 256, true, 2e-5});
    run_case({"bf16 without scales", small, BF, BF, 5, 256, false, 2e-5});
    run_case({"bf16 activations with a row stride", small, BF, BF, 7, 288, true, 2e-5});
    run_case({"generic path: f32 gate_up, f16 down", small, F32, F16, 9, 256, true, 2e-5});
    run_case({"mixed: bf16 gate_up, f32 down", small, BF, F32, 4, 256, true, 2e-5});
    // The shape of the real layers: n_embd 2304, n_ff 1152 (multiples of 16, so the AVX loop has no tail), 8 experts used.
    Shape real{2304, 1152, 8, 4, 6.0f, 2.5f};
    run_case({"bf16 at the Inkling-2-Mini shape", real, BF, BF, 3, 2304, true, 3e-5});

    // A layer split between the card and the host (the per-expert placement): the host runs only the pairs whose expert it holds.
    run_mask_case("split layer, bf16 decode", small, BF, BF, 1, 3e-5);
    run_mask_case("split layer, bf16 piece (T=23)", small, BF, BF, 23, 3e-5);
    run_mask_case("split layer, generic path (f32 gate_up, f16 down)", small, F32, F16, 6, 3e-5);
    run_mask_case("split layer at the Inkling-2-Mini shape", real, BF, BF, 3, 4e-5);

    // NVFP4, the type of 20 of the Q8_K_XL file's 24 layers. n_ff is a multiple of 64 here: a row is whole blocks.
    const uint32_t NV = static_cast<uint32_t>(Type::NVFP4);
    {
        // The AVX2 row decoder is the scalar one, bit for bit: a decode is a lookup and one multiply, so there is no rounding
        // to differ by. Random blocks, the 0x00 and 0x7F scale quirks included, over a row of the real width.
        std::mt19937 rng(99);
        const size_t n = 2304 * 6;
        const std::vector<uint8_t> blocks = make_weights(NV, n, rng);
        std::vector<float> fast(n, -1.0f), ref(n, -2.0f);
        CHECK(limbo::inkhost::decode_row(NV, blocks.data(), fast.data(), n) && limbo::quants::dequant_row(NV, blocks.data(), ref.data(), n),
              "nvfp4: both decoders run");
        CHECK(std::memcmp(fast.data(), ref.data(), n * sizeof(float)) == 0, "nvfp4: the AVX2 decoder is bit-identical to quants::dequant_row");
        std::vector<float> one(64), one_ref(64);
        CHECK(limbo::inkhost::decode_row(NV, blocks.data(), one.data(), 64) && limbo::quants::dequant_row(NV, blocks.data(), one_ref.data(), 64) &&
                  std::memcmp(one.data(), one_ref.data(), 64 * sizeof(float)) == 0,
              "nvfp4: a single block decodes the same");
    }
    Shape small64{256, 128, 16, 4, 6.0f, 2.5f};
    {
        // One token reading an expert takes the fused row dot, two tokens sharing it decode the row once and dot each. The same token in
        // both must come out with the same bits: the fused kernel is the decode followed by the dot, not an approximation of it.
        std::mt19937 rng(4242);
        const Shape& s = small64;
        const std::vector<uint8_t> gu = make_weights(NV, size_t(2 * s.n_ff) * size_t(s.n_embd) * size_t(s.n_expert), rng);
        const std::vector<uint8_t> dn = make_weights(NV, size_t(s.n_embd) * size_t(s.n_ff) * size_t(s.n_expert), rng);
        LayerExperts L;
        L.gate_up = gu.data();
        L.down = dn.data();
        L.gu_type = L.dn_type = NV;
        std::uniform_real_distribution<float> xd(-1.0f, 1.0f), wd(0.05f, 0.4f);
        std::vector<float> x(size_t(2) * size_t(s.n_embd));
        for (int j = 0; j < s.n_embd; ++j) x[size_t(j)] = x[size_t(s.n_embd) + size_t(j)] = xd(rng);
        std::vector<int32_t> ids(size_t(2) * size_t(s.n_used));
        std::vector<float> w(ids.size());
        for (int i = 0; i < s.n_used; ++i) {
            ids[size_t(i)] = ids[size_t(s.n_used) + size_t(i)] = (i * 5 + 3) % s.n_expert;
            w[size_t(i)] = w[size_t(s.n_used) + size_t(i)] = wd(rng);
        }
        std::vector<float> alone(size_t(s.n_embd)), twin(size_t(2) * size_t(s.n_embd));
        std::string err;
        HostMoe m(4);
        CHECK(m.run(s, L, x.data(), s.n_embd, ids.data(), w.data(), 1, alone.data(), &err) &&
                  m.run(s, L, x.data(), s.n_embd, ids.data(), w.data(), 2, twin.data(), &err),
              "nvfp4: one token alone and two tokens sharing every expert both run");
        CHECK(std::memcmp(alone.data(), twin.data(), alone.size() * sizeof(float)) == 0 &&
                  std::memcmp(alone.data(), twin.data() + s.n_embd, alone.size() * sizeof(float)) == 0,
              "nvfp4: the fused row dot (one token per expert) gives the bits of decode-once-then-dot (two tokens per expert)");
    }
    run_case({"nvfp4 decode (T=1)", small64, NV, NV, 1, 256, true, 2e-5});
    run_case({"nvfp4 piece (T=29, experts shared by tokens)", small64, NV, NV, 29, 256, true, 2e-5});
    run_case({"mixed: nvfp4 gate_up, bf16 down", small64, NV, BF, 6, 256, true, 2e-5});
    run_case({"nvfp4 at the Inkling-2-Mini shape", real, NV, NV, 3, 2304, true, 3e-5});

    {   // refusals
        std::vector<uint8_t> buf(2 * size_t(2 * 96) * 256 * 2 * 16, 0), dbuf(size_t(256) * 96 * 2 * 16, 0);
        LayerExperts L;
        L.gate_up = buf.data();
        L.down = dbuf.data();
        L.gu_type = L.dn_type = BF;
        std::vector<float> x(256, 0.5f), out(256);
        std::vector<int32_t> ids(4, 0);
        std::vector<float> w(4, 0.25f);
        HostMoe m(2);
        std::string err;
        ids[2] = 99;
        CHECK(!m.run(small, L, x.data(), 256, ids.data(), w.data(), 1, out.data(), &err) && err.find("outside") != std::string::npos,
              "an expert id outside [0, n_expert) is refused, and named");
        ids[2] = -1;
        CHECK(!m.run(small, L, x.data(), 256, ids.data(), w.data(), 1, out.data(), &err), "a negative expert id is refused");
        ids[2] = 1;
        CHECK(!m.run(small, L, x.data(), 128, ids.data(), w.data(), 1, out.data(), &err), "a row stride narrower than n_embd is refused");
        Shape bad = small;
        bad.n_used = 99;
        CHECK(!m.run(bad, L, x.data(), 256, ids.data(), w.data(), 1, out.data(), &err), "more experts used than exist is refused");
        LayerExperts none;
        CHECK(!m.run(small, none, x.data(), 256, ids.data(), w.data(), 1, out.data(), &err), "null expert pointers are refused");
        LayerExperts odd = L;
        odd.gu_type = 9999;
        CHECK(!m.run(small, odd, x.data(), 256, ids.data(), w.data(), 1, out.data(), &err) && err.find("no decoder") != std::string::npos,
              "a type nothing can decode is refused, and named");
        CHECK(HostMoe::expert_bytes(real, BF, BF) == uint64_t(2304) * 2304 * 2 + uint64_t(2304) * 1152 * 2,
              "expert_bytes: the BF16 expert of the real layers is 15.19 MiB");
    }
    test_fused_quant_dots();
    return limbo::test::finish("ink_host_moe");
}
