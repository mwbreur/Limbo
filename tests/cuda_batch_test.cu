// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// tests/cuda_batch_test.cu — Gpu::step_batch (one token of each of several slots) against each slot stepped alone.
//
//   1. every row's logits and greedy token are the ones its slot gets alone, with the rows in a different order each step;
//   2. the state a batch leaves behind is the slot's own: a plain step afterwards agrees;
//   3. a checkpoint restored and replayed gives the same logits, and so does a slot that shares another's prefix
//      (slot 1's prompt is past qwen4exp's sparse indexer threshold, so a slot reading another slot's index would show);
//   4. runs of several rows a slot with wrong guesses in them: the kept rows are exact and so is the state after commit_runs.
//
// LIMBO_TEST_GGUF: a model with a batched pass (':'-separated shards). LIMBO_TEST_SLOTS: rows (default 12, or the pass's
// width when that is less; over 16 takes qwen4exp's split path). SKIP (exit 0) without a GPU, the file or 14.6 GB free.
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include "limbo/check.hpp"
#include "limbo/cuda/gpu.hpp"
#include "limbo/home_path.hpp"
#include "limbo/model.hpp"

namespace {

int top1(const float* l, size_t n) { return int(std::max_element(l, l + n) - l); }
double max_diff(const float* a, const float* b, size_t n) {
    double m = 0;
    for (size_t i = 0; i < n; ++i) m = std::max(m, std::fabs(double(a[i]) - double(b[i])));
    return m;
}
double ms_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

std::vector<std::string> split(const char* s) {
    std::vector<std::string> out;
    std::string cur;
    for (const char* p = s;; ++p) {
        if (*p == ':' || *p == '\0') {
            if (!cur.empty()) out.push_back(limbo::home_path(cur));
            cur.clear();
            if (*p == '\0') break;
        } else {
            cur.push_back(*p);
        }
    }
    return out;
}

}  // namespace

int main() {
    // Identity between runs needs every expert computed the same way every time. With a VRAM expert cache, what runs where
    // moves with promotions, the PCIe share and the borrowing prompt pass, and one slot alone already differs between two
    // runs. So: no VRAM cache, no PCIe share, three activation planes on the CPU lane.
    setenv("LIMBO_Q4E_PLANES", "3", 0);
    setenv("LIMBO_Q4E_CACHE_GB", "0", 0);
    setenv("LIMBO_Q4E_DMA_MIN", "0", 0);
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    const char* name = "cuda_batch_test";
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) {
        std::printf("SKIP %s: no CUDA device\n", name);
        return 0;
    }
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    if (free_b < static_cast<size_t>(14.6e9)) {
        std::printf("SKIP %s: %.2f GB free of %.2f GB\n", name, double(free_b) / 1e9, double(total_b) / 1e9);
        return 0;
    }
    const char* env = std::getenv("LIMBO_TEST_GGUF");
    if (!env || !*env) {
        std::printf("SKIP %s: LIMBO_TEST_GGUF is not set\n", name);
        return 0;
    }
    std::string err;
    auto model = limbo::model::Model::open(split(env), &err);
    if (!model) {
        std::printf("SKIP %s: cannot open the model: %s\n", name, err.c_str());
        return 0;
    }
    const char* es = std::getenv("LIMBO_TEST_SLOTS");
    const bool q4e = model->geometry().arch == "qwen4exp";
    const int N = es ? std::atoi(es) : (q4e ? 12 : 8);
    constexpr int kCtx = 16384, M = 10;
    const char* ek = std::getenv("LIMBO_TEST_KV");  // q4 or q8; q4 is what a full card runs qwen35moe with
    const bool q8 = ek ? std::string(ek) == "q8" : q4e;
    auto gpu = limbo::cuda::Gpu::open(*model, kCtx, static_cast<uint64_t>(14.6e9), &err, q8 ? limbo::cuda::KvFormat::Q8 : limbo::cuda::KvFormat::Q4,
                                      0, false, N);
    CHECK(gpu != nullptr, "the engine opens");
    if (!gpu) {
        std::printf("     %s\n", err.c_str());
        return limbo::test::finish(name);
    }
    CHECK(gpu->set_slots(N) == N, "the slots exist");
    if (gpu->batch_max() < 2 && !gpu->is_q4e()) {  // the workspace comes with the slots
        std::printf("SKIP %s: no batched pass for this model\n", name);
        return 0;
    }
    CHECK(gpu->set_snapshot_slots(2) >= 1, "a checkpoint exists");
    CHECK(gpu->batch_max() >= std::min(N, 32), "the batch takes every slot");
    if (limbo::test::failures()) return limbo::test::finish(name);
    const size_t nv = static_cast<size_t>(gpu->n_vocab());

    // slot k's prompt: mixed lengths; slot 1's is past the indexer's first sparse position (2048)
    const int lens[] = {7, 2300, 33, 210, 1, 120, 257, 64, 500, 15, 90, 130};
    std::vector<std::vector<int32_t>> prompt(static_cast<size_t>(N));
    uint32_t s = 4242;
    auto rnd = [&]() {
        s = s * 1664525u + 1013904223u;
        return 1000 + static_cast<int32_t>((s >> 8) % 200000u);
    };
    for (int k = 0; k < N; ++k) {
        const int len = k < 12 ? lens[k] : 40 + 7 * k;
        for (int i = 0; i < len; ++i) prompt[size_t(k)].push_back(rnd());
    }
    auto prime = [&](int k) {
        if (!gpu->select_slot(k)) return false;
        gpu->reset();
        const int len = int(prompt[size_t(k)].size());
        return gpu->slot_reserve(len + M + 2) && gpu->prefill(prompt[size_t(k)].data(), len, 0, false);
    };

    // the reference: each slot alone, greedy on its own output; in[k][i] is the token step i read
    std::vector<std::vector<int32_t>> in(static_cast<size_t>(N));
    std::vector<std::vector<float>> ref(static_cast<size_t>(N));  // M + 1 steps of logits a slot
    double seq_ms = 0;
    for (int k = 0; k < N; ++k) {
        if (!prime(k)) {
            CHECK(false, "a prompt is read");
            return limbo::test::finish(name);
        }
        const int len = int(prompt[size_t(k)].size());
        ref[size_t(k)].resize(size_t(M + 1) * nv);
        int32_t tok = rnd();
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i <= M; ++i) {
            float* out = ref[size_t(k)].data() + size_t(i) * nv;
            in[size_t(k)].push_back(tok);
            if (!gpu->step(tok, len + i, true) || !gpu->read_logits(out)) {
                CHECK(false, "a step launches");
                return limbo::test::finish(name);
            }
            tok = top1(out, nv);
        }
        seq_ms += ms_since(t0);
    }

    // The controls, each a per-slot max|dlogit| against the reference: a slot alone a second time (the engine's own noise),
    // every slot primed first and then stepped alone (state isolation), and the batched pass one row at a time.
    std::vector<float> got(nv);
    auto control = [&](const char* label, bool together, bool batched) {
        if (together)
            for (int k = 0; k < N; ++k)
                if (!prime(k)) CHECK(false, "a prompt is read");
        double hi = 0;
        std::string per;
        for (int k = 0; k < N; ++k) {
            if (!together && !prime(k)) CHECK(false, "a prompt is read");
            if (together && !gpu->select_slot(k)) CHECK(false, "a slot");
            double d = 0;
            for (int i = 0; i <= M; ++i) {
                const int at = int(prompt[size_t(k)].size()) + i;
                const int32_t tok = in[size_t(k)][size_t(i)];
                const bool ok = batched ? gpu->step_batch(&k, &tok, &at, 1) && gpu->batch_logits(0, got.data())
                                        : gpu->step(tok, at, true) && gpu->read_logits(got.data());
                if (!ok) CHECK(false, "a control step");
                d = std::max(d, max_diff(got.data(), ref[size_t(k)].data() + size_t(i) * nv, nv));
            }
            hi = std::max(hi, d);
            char one[32];
            std::snprintf(one, sizeof one, " %.1e", d);
            per += one;
        }
        std::printf("     %s, per slot:%s\n", label, per.c_str());
        char what[160];
        std::snprintf(what, sizeof what, "%s: max|dlogit| %.2e", label, hi);
        CHECK(hi <= 0.05, what);
    };
    control("each slot alone again", false, false);
    control("all slots primed, then stepped alone", true, false);
    control("the batched pass with one row", false, true);

    // 1. the same steps, all slots at once, the rows rotated every step
    for (int k = 0; k < N; ++k)
        if (!prime(k)) CHECK(false, "a prompt is read again");
    std::vector<int> seq(static_cast<size_t>(N)), pos(static_cast<size_t>(N));
    std::vector<int32_t> tk(static_cast<size_t>(N)), am(static_cast<size_t>(N));
    std::vector<float> row(nv);
    double worst = 0, batch_ms = 0;
    int bad_top = 0;
    for (int i = 0; i < M; ++i) {
        for (int r = 0; r < N; ++r) {
            const int k = (r + i) % N;
            seq[size_t(r)] = k;
            tk[size_t(r)] = in[size_t(k)][size_t(i)];
            pos[size_t(r)] = int(prompt[size_t(k)].size()) + i;
        }
        const auto t0 = std::chrono::steady_clock::now();
        if (!gpu->step_batch(seq.data(), tk.data(), pos.data(), N) || !gpu->batch_argmax(am.data(), N)) {
            CHECK(false, "step_batch launches");
            return limbo::test::finish(name);
        }
        batch_ms += ms_since(t0);
        for (int r = 0; r < N; ++r) {
            const int k = seq[size_t(r)];
            const float* want = ref[size_t(k)].data() + size_t(i) * nv;
            if (!gpu->batch_logits(r, row.data())) CHECK(false, "a row's logits copy");
            const double d = max_diff(row.data(), want, nv);
            worst = std::max(worst, d);
            if (am[size_t(r)] != top1(want, nv)) ++bad_top;
            if (d > 0.05 && limbo::test::failures() == 0)
                std::printf("     step %d slot %d (prompt %zu): max|dlogit| %.3e\n", i, k, prompt[size_t(k)].size(), d);
        }
    }
    char what[240];
    std::snprintf(what, sizeof what, "%d slots x %d batched steps: max|dlogit| %.2e against each slot alone", N, M, worst);
    CHECK(worst <= 0.05, what);
    std::snprintf(what, sizeof what, "the greedy token of every row is the slot's own (%d differ)", bad_top);
    CHECK(bad_top == 0, what);
    std::printf("     one step a row alone %.1f ms; a batch of %d rows %.1f ms (%.2f ms a row)\n", seq_ms / double(N * (M + 1)), N,
                batch_ms / M, batch_ms / double(M * N));

    // 2. the state the batches left
    double after = 0;
    for (int k = 0; k < N; ++k) {
        if (!gpu->select_slot(k) || !gpu->step(in[size_t(k)][size_t(M)], int(prompt[size_t(k)].size()) + M, true) ||
            !gpu->read_logits(row.data()))
            CHECK(false, "a plain step after the batches");
        after = std::max(after, max_diff(row.data(), ref[size_t(k)].data() + size_t(M) * nv, nv));
    }
    std::snprintf(what, sizeof what, "the next plain step of every slot agrees (%.2e)", after);
    CHECK(after <= 0.05, what);

    // 4. guesses: runs of 1..4 rows a slot, the reference's own tokens up to a point and wrong ones after it
    if (gpu->runs_ok()) {
        for (int k = 0; k < N; ++k)
            if (!prime(k)) CHECK(false, "a prompt is read for the runs");
        std::vector<int> done(static_cast<size_t>(N), 0);  // how far each slot is along its reference
        double hi = 0;
        int passes = 0, kept_rows = 0, dropped = 0, next_slot = 0;
        uint32_t pick = 7;
        auto roll = [&](int n) { return int((pick = pick * 1103515245u + 12345u) >> 16) % n; };
        while (std::any_of(done.begin(), done.end(), [&](int d) { return d < M - 3; }) && passes < 200) {
            std::vector<int> r_seq, r_pos, r_len, r_keep;
            std::vector<int32_t> r_tok;
            for (int tried = 0; tried < N && int(r_tok.size()) < gpu->batch_max(); ++tried) {
                const int k = next_slot++ % N;
                if (done[size_t(k)] >= M - 3) continue;
                const int len = std::min(1 + roll(4), gpu->batch_max() - int(r_tok.size()));
                const int keep = 1 + roll(len);
                r_seq.push_back(k), r_pos.push_back(int(prompt[size_t(k)].size()) + done[size_t(k)]), r_len.push_back(len), r_keep.push_back(keep);
                for (int j = 0; j < len; ++j) r_tok.push_back(j < keep ? in[size_t(k)][size_t(done[size_t(k)] + j)] : 1000 + roll(30000));
                dropped += len - keep;
            }
            if (!gpu->step_runs(r_seq.data(), r_tok.data(), r_pos.data(), r_len.data(), int(r_seq.size()))) {
                CHECK(false, "step_runs launches");
                break;
            }
            for (size_t u = 0, row0 = 0; u < r_seq.size(); row0 += size_t(r_len[u]), ++u) {
                const size_t k = size_t(r_seq[u]);
                for (int j = 0; j < r_keep[u]; ++j, ++kept_rows) {
                    if (!gpu->batch_logits(int(row0) + j, row.data())) CHECK(false, "a run row's logits copy");
                    hi = std::max(hi, max_diff(row.data(), ref[k].data() + size_t(done[k] + j) * nv, nv));
                }
                done[k] += r_keep[u];
            }
            if (!gpu->commit_runs(r_keep.data())) CHECK(false, "commit_runs");
            ++passes;
        }
        std::snprintf(what, sizeof what, "runs: %d passes, %d rows kept, %d wrong ones dropped: max|dlogit| %.2e", passes, kept_rows, dropped, hi);
        CHECK(hi <= 0.05 && dropped > 0, what);
        double then = 0;
        for (int k = 0; k < N; ++k) {
            const int d = done[size_t(k)];
            if (!gpu->select_slot(k) || !gpu->step(in[size_t(k)][size_t(d)], int(prompt[size_t(k)].size()) + d, true) || !gpu->read_logits(row.data()))
                CHECK(false, "a plain step after the runs");
            then = std::max(then, max_diff(row.data(), ref[size_t(k)].data() + size_t(d) * nv, nv));
        }
        std::snprintf(what, sizeof what, "the next plain step after the runs agrees (%.2e)", then);
        CHECK(then <= 0.05, what);
    }

    // 3. checkpoint and share, on the long prompts: slot 1 reads to a cut that is no block boundary, checkpoints, goes on
    const std::vector<int32_t>& p = prompt[1];
    const int len = int(p.size()), cut = 2177;
    auto run = [&](std::vector<float>& out) {
        out.resize(size_t(M) * nv);
        for (int i = 0; i < M; ++i)
            if (!gpu->step(in[1][size_t(i)], len + i, true) || !gpu->read_logits(out.data() + size_t(i) * nv)) return false;
        return true;
    };
    std::vector<float> a, b, c;
    CHECK(gpu->select_slot(1), "slot 1");
    gpu->reset();
    CHECK(gpu->slot_reserve(len + M + 2) && gpu->prefill(p.data(), cut, 0, false) && gpu->snapshot(0) &&
              gpu->prefill(p.data() + cut, len - cut, cut, false) && run(a),
          "read, checkpoint, read on");
    // another slot dirties its own index in between
    CHECK(prime(3), "another prompt in another slot");
    CHECK(gpu->select_slot(1) && gpu->restore(0) && gpu->prefill(p.data() + cut, len - cut, cut, false) && run(b), "restore, replay");
    double d = max_diff(a.data(), b.data(), a.size());
    std::snprintf(what, sizeof what, "a restored checkpoint replays the same logits (%.2e)", d);
    CHECK(d <= 0.05, what);
    CHECK(gpu->select_slot(2), "slot 2");
    gpu->reset();
    CHECK(gpu->slot_share(1, cut) && gpu->restore(0) && gpu->slot_reserve(len + M + 2) &&
              gpu->prefill(p.data() + cut, len - cut, cut, false) && run(c),
          "share the prefix, read on");
    d = max_diff(a.data(), c.data(), a.size());
    std::snprintf(what, sizeof what, "a slot that shares the prefix computes the same logits (%.2e)", d);
    CHECK(d <= 0.05, what);
    return limbo::test::finish(name);
}
