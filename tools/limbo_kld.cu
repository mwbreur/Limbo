// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// tools/limbo_kld.cu — how far a K/V format moves the model's next-token distribution.
//
//   limbo_kld -m model.gguf -f wiki.test.raw --kv f16 --save ref.bin     the reference run
//   limbo_kld -m model.gguf -f wiki.test.raw --kv q8  --ref ref.bin      a format against it
//             [--ctx 8192] [--chunks 20] [--slots 10] [--top 4096] [--pool-positions N] [--min-free-gb 8] [--json out.json]
//
// The text is cut into chunks of --ctx tokens; every chunk is one slot's conversation and the slots step together, one token
// each, in one batched pass. The second half of a chunk is scored, as llama-perplexity does: the logits after token j are held
// against token j+1 for j from ctx/2 to ctx-2 (4095 positions of 8192). A reference run keeps, per scored position, the --top
// largest log-probabilities with their ids and the mass left outside them; a run against it reports
//   KLD  = sum_i p_i (log p_i - log q_i) over the reference's top ids, plus the tail mass's own term, p the reference, q this run
//   same = how often both rank the same token first      PPL = exp(mean -log q(next token))
// --pool-positions N sizes the K/V pool for N positions whatever the format: how many experts stay on the card depends on what the
// pool leaves, so a q8 run asks for the f16 run's bytes (about 1.88 times its positions) to leave the same experts on the card.
// The log-sum inequality makes the tail term a lower bound, and the tail is below 1e-4 of the mass at --top 4096, so the sum is
// the full-vocabulary KLD to well under the digits printed.
#include <fcntl.h>
#include <omp.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#include "limbo/cuda/backend.hpp"
#include "limbo/gguf.hpp"
#include "limbo/tok.hpp"

namespace {

using limbo::serve::Backend;

constexpr uint32_t kMagic = 0x444c4b31;  // "1KLD"

struct Header {
    uint32_t magic;
    int32_t top, vocab, ctx, chunks;
};

[[noreturn]] void die(const std::string& m) {
    std::fprintf(stderr, "limbo_kld: %s\n", m.c_str());
    std::exit(1);
}

double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct Opts {
    std::string model, text, kv = "f16", save, ref, json;
    int ctx = 8192, chunks = 20, slots = 10, top = 4096, pool = 0;
    double min_free_gb = 8;
};

// what one scored position leaves behind
struct Scored {
    std::vector<float> kld;
    std::vector<double> nll;
    std::vector<uint8_t> same;
};

// log-sum-exp and the argmax of one row of logits
void row_stats(const float* z, int V, double* lse, int* amax) {
    float m = z[0];
    int am = 0;
    for (int i = 1; i < V; ++i)
        if (z[i] > m) m = z[i], am = i;
    double s = 0;
    for (int i = 0; i < V; ++i) s += std::exp(double(z[i]) - double(m));
    *lse = double(m) + std::log(s);
    *amax = am;
}

}  // namespace

int main(int argc, char** argv) {
    Opts o;
    for (int i = 1; i < argc; ++i) {
        auto is = [&](const char* a) { return std::strcmp(argv[i], a) == 0; };
        auto val = [&]() -> const char* { return i + 1 < argc ? argv[++i] : nullptr; };
        const char* v = nullptr;
        if ((is("-m") || is("--model")) && (v = val())) o.model = v;
        else if ((is("-f") || is("--file")) && (v = val())) o.text = v;
        else if (is("--kv") && (v = val())) o.kv = v;
        else if (is("--save") && (v = val())) o.save = v;
        else if (is("--ref") && (v = val())) o.ref = v;
        else if (is("--json") && (v = val())) o.json = v;
        else if (is("--ctx") && (v = val())) o.ctx = std::atoi(v);
        else if (is("--chunks") && (v = val())) o.chunks = std::atoi(v);
        else if (is("--slots") && (v = val())) o.slots = std::atoi(v);
        else if (is("--top") && (v = val())) o.top = std::atoi(v);
        else if (is("--pool-positions") && (v = val())) o.pool = std::atoi(v);
        else if (is("--min-free-gb") && (v = val())) o.min_free_gb = std::atof(v);
        else die(std::string("unknown or incomplete argument: ") + argv[i]);
    }
    if (o.model.empty() || o.text.empty() || (o.save.empty() == o.ref.empty())) {
        std::fprintf(stderr,
                     "usage: limbo_kld -m model.gguf -f text --kv f16|q8|q4 (--save ref.bin | --ref ref.bin)\n"
                     "                 [--ctx 8192] [--chunks 20] [--slots 10] [--top 4096] [--pool-positions N] [--min-free-gb 8] [--json out.json]\n");
        return 2;
    }
    if (o.ctx < 4 || o.chunks < 1 || o.slots < 1 || o.top < 1) die("--ctx, --chunks, --slots and --top must be positive");

    // ---- the text, as the server would tokenize it ----
    std::string err;
    auto gg = limbo::gguf::File::open(o.model, &err);
    if (!gg) die(err);
    limbo::tok::Vocab vocab;
    if (!limbo::tok::Vocab::load(*gg, vocab, &err)) die(err);
    const limbo::tok::Tokenizer tok(vocab);
    std::string text;
    {
        std::ifstream f(o.text, std::ios::binary);
        if (!f) die("cannot read " + o.text);
        std::ostringstream ss;
        ss << f.rdbuf();
        text = ss.str();
    }
    std::vector<int32_t> toks;
    tok.encode(text, toks, {});
    const int nchunks = std::min<int>(o.chunks, int(toks.size() / size_t(o.ctx)));
    if (nchunks < 1) die("the text is shorter than one chunk");
    const int first = o.ctx / 2, nscore = o.ctx - 1 - first;
    std::fprintf(stderr, "limbo_kld: %zu tokens, %d chunks of %d, %d scored positions each\n", toks.size(), nchunks, o.ctx, nscore);

    // ---- the engine ----
    const int S = std::min(o.slots, nchunks);
    limbo::cuda::GpuOptions plan;
    plan.want = o.kv;
    plan.slots = S;
    plan.spec = "off";
    std::unique_ptr<limbo::cuda::GpuBackend> be =
        limbo::cuda::GpuBackend::open({o.model}, std::max(S * o.ctx, o.pool), uint64_t(o.min_free_gb * 1e9), &err, plan);
    if (!be) die("the engine did not load: " + err);
    if (be->set_slots(S) < S) die("the card holds " + std::to_string(be->slots()) + " slots, " + std::to_string(S) + " asked for (--slots)");
    const int V = be->n_vocab();
    std::fprintf(stderr, "limbo_kld: %s; vocabulary %d; %d slots; batch pass %d rows\n", be->describe().c_str(), V, S, be->batch_max());
    for (const auto& l : be->startup_report()) std::fprintf(stderr, "  %s\n", l.c_str());

    // ---- the reference file ----
    const size_t K = size_t(std::min(o.top, V));
    const size_t rec = 2 * sizeof(float) + K * (sizeof(int32_t) + sizeof(float));
    const size_t npos = size_t(nchunks) * size_t(nscore);
    const bool saving = !o.save.empty();
    int fd = -1;
    if (saving) {
        fd = ::open(o.save.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0644);
        if (fd < 0) die("cannot create " + o.save);
        const Header h{kMagic, int32_t(K), V, o.ctx, nchunks};
        if (::pwrite(fd, &h, sizeof h, 0) != ssize_t(sizeof h)) die("write failed");
    } else {
        fd = ::open(o.ref.c_str(), O_RDONLY);
        if (fd < 0) die("cannot open " + o.ref);
        Header h{};
        if (::pread(fd, &h, sizeof h, 0) != ssize_t(sizeof h) || h.magic != kMagic) die(o.ref + " is not a reference file");
        if (h.top != int32_t(K) || h.vocab != V || h.ctx != o.ctx || h.chunks < nchunks)
            die(o.ref + " was made with other settings (top " + std::to_string(h.top) + ", vocabulary " + std::to_string(h.vocab) + ", ctx " +
                std::to_string(h.ctx) + ", chunks " + std::to_string(h.chunks) + ")");
    }
    auto at = [&](size_t idx) { return off_t(sizeof(Header) + idx * rec); };

    Scored sc;
    sc.kld.assign(npos, 0.f);
    sc.nll.assign(npos, 0.0);
    sc.same.assign(npos, 0);
    const int nthr = std::max(1, omp_get_max_threads());
    std::vector<std::vector<char>> rbuf(static_cast<size_t>(nthr), std::vector<char>(rec, 0));
    std::vector<std::vector<int32_t>> ibuf(static_cast<size_t>(nthr), std::vector<int32_t>(static_cast<size_t>(V), 0));

    std::vector<Backend::Row> rows(static_cast<size_t>(S));
    const double t0 = now_s();
    for (int g0 = 0; g0 < nchunks; g0 += S) {
        const int gs = std::min(S, nchunks - g0);
        for (int s = 0; s < gs; ++s) {
            be->select_slot(s);
            be->reset();
            if (!be->reserve(o.ctx)) die("the pool has no room for slot " + std::to_string(s));
        }
        for (int t = 0; t < o.ctx; ++t) {
            const bool scored = t >= first && t <= o.ctx - 2;
            for (int s = 0; s < gs; ++s) {
                Backend::Row& r = rows[size_t(s)];
                r = Backend::Row{};
                r.slot = s;
                r.token = toks[size_t(g0 + s) * size_t(o.ctx) + size_t(t)];
                r.pos = t;
                r.want_logits = scored;
            }
            if (!be->forward_batch(rows.data(), gs)) die("a batched pass failed at position " + std::to_string(t));
            if (scored) {
                const size_t j = size_t(t - first);
#pragma omp parallel for schedule(static)
                for (int s = 0; s < gs; ++s) {
                    const float* z = rows[size_t(s)].logits;
                    const int32_t next = toks[size_t(g0 + s) * size_t(o.ctx) + size_t(t) + 1];
                    const size_t idx = size_t(g0 + s) * size_t(nscore) + j;
                    double lse;
                    int amax;
                    row_stats(z, V, &lse, &amax);
                    sc.nll[idx] = lse - double(z[next]);
                    char* rb = rbuf[size_t(omp_get_thread_num())].data();
                    float* head = reinterpret_cast<float*>(rb);
                    int32_t* ids = reinterpret_cast<int32_t*>(rb + 2 * sizeof(float));
                    float* lp = reinterpret_cast<float*>(rb + 2 * sizeof(float) + K * sizeof(int32_t));
                    if (saving) {
                        std::vector<int32_t>& ord = ibuf[size_t(omp_get_thread_num())];
                        std::iota(ord.begin(), ord.end(), 0);
                        auto by_z = [&](int32_t a, int32_t b) { return z[a] > z[b] || (z[a] == z[b] && a < b); };
                        std::nth_element(ord.begin(), ord.begin() + long(K) - 1, ord.end(), by_z);
                        std::sort(ord.begin(), ord.begin() + long(K), by_z);
                        double ptop = 0;
                        for (size_t i = 0; i < K; ++i) {
                            ids[i] = ord[i];
                            lp[i] = float(double(z[ord[i]]) - lse);
                            ptop += std::exp(double(lp[i]));
                        }
                        head[0] = float(std::max(0.0, 1.0 - ptop));
                        head[1] = float(double(z[next]) - lse);
                        if (::pwrite(fd, rb, rec, at(idx)) != ssize_t(rec)) die("write failed");
                    } else {
                        if (::pread(fd, rb, rec, at(idx)) != ssize_t(rec)) die("short read of the reference");
                        double kl = 0, qtop = 0;
                        for (size_t i = 0; i < K; ++i) {
                            const double lq = double(z[ids[i]]) - lse;
                            kl += std::exp(double(lp[i])) * (double(lp[i]) - lq);
                            qtop += std::exp(lq);
                        }
                        const double ptail = head[0], qtail = std::max(1e-30, 1.0 - qtop);
                        if (ptail > 1e-12) kl += ptail * std::log(ptail / qtail);
                        sc.kld[idx] = float(kl);
                        sc.same[idx] = amax == ids[0];
                    }
                }
            }
            if ((t & 1023) == 1023 || t == o.ctx - 1)
                std::fprintf(stderr, "  chunks %d..%d  position %d/%d  %.0f s\n", g0, g0 + gs - 1, t + 1, o.ctx, now_s() - t0);
        }
    }
    ::close(fd);
    const double secs = now_s() - t0;

    // ---- the report ----
    double nll = 0;
    for (double v : sc.nll) nll += v;
    const double ppl = std::exp(nll / double(npos));
    double sd = 0;
    {
        const double m = nll / double(npos);
        for (double v : sc.nll) sd += (v - m) * (v - m);
        sd = std::sqrt(sd / double(npos - 1) / double(npos)) * ppl;  // delta method, as llama-perplexity's
    }
    std::string json = "{\"kv\":\"" + o.kv + "\",\"ctx\":" + std::to_string(o.ctx) + ",\"chunks\":" + std::to_string(nchunks) +
                       ",\"positions\":" + std::to_string(npos) + ",\"seconds\":" + std::to_string(int(secs));
    char b[256];
    std::snprintf(b, sizeof b, ",\"ppl\":%.6f,\"ppl_se\":%.6f", ppl, sd);
    json += b;
    std::printf("K/V %s  ctx %d  %d chunks  %zu scored positions  (%.0f s)\n", o.kv.c_str(), o.ctx, nchunks, npos, secs);
    std::printf("PPL            %.6f +/- %.6f\n", ppl, sd);
    if (!saving) {
        std::vector<float> sorted = sc.kld;
        std::sort(sorted.begin(), sorted.end());
        double mean = 0, var = 0;
        for (float v : sc.kld) mean += v;
        mean /= double(npos);
        for (float v : sc.kld) var += (v - mean) * (v - mean);
        const double se = std::sqrt(var / double(npos - 1) / double(npos));
        auto q = [&](double p) { return sorted[std::min(npos - 1, size_t(p * double(npos)))]; };
        size_t same = 0;
        for (uint8_t v : sc.same) same += v;
        std::printf("Mean KLD       %.6f +/- %.6f\n", mean, se);
        std::printf("Median KLD     %.6f\n", q(0.5));
        std::printf("KLD 99.0%%      %.6f\n", q(0.99));
        std::printf("KLD 99.9%%      %.6f\n", q(0.999));
        std::printf("KLD maximum    %.6f\n", double(sorted.back()));
        std::printf("Same top p     %.3f %%\n", 100.0 * double(same) / double(npos));
        std::snprintf(b, sizeof b, ",\"mean_kld\":%.8f,\"mean_kld_se\":%.8f,\"median_kld\":%.8f,\"p99_kld\":%.8f,\"p999_kld\":%.8f,\"max_kld\":%.6f,\"same_top\":%.5f",
                      mean, se, double(q(0.5)), double(q(0.99)), double(q(0.999)), double(sorted.back()), double(same) / double(npos));
        json += b;
    }
    json += "}\n";
    if (!o.json.empty()) {
        std::ofstream f(o.json, std::ios::binary);
        f << json;
    }
    return 0;
}
