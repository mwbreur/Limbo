// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// src/cuda/gpu_state.cu — the conversation's device state: recurrent-state snapshots, rewind and slots.
// Owner: the tape agent. See the state API in include/limbo/cuda/gpu.hpp and the state section of gpu_impl.hpp.
//
// A snapshot is every delta-net layer's S (32 heads x 128 x 128 fp32) and conv history (3 rows of the qkv
// width), packed layer after layer into one VRAM block per checkpoint slot. The full-attention layers' K/V is positional
// and never copied: a rewind to position p restores the snapshot taken at p and reads on from p, and the rows
// past p are overwritten as the next pass writes them (nothing attends past the position it is at). A snapshot belongs to no
// slot: restore() writes it into whichever slot is live, which is how a slot adopts another's prefix (gpu_pages.cu shares the pages).
//
// A slot is one conversation's state (page table + recurrent state); the live one is the members of Gpu::Impl the
// kernels read, the others are stashed in st.slots, and select_slot() swaps pointers (no copy). A captured
// decode graph bakes the state pointers and the page table in, so the graphs travel with their slot.
#include <algorithm>
#include <cstdint>
#include <utility>

#include "gpu_impl.hpp"
#include "limbo/cuda/kv.hpp"

namespace limbo::cuda {

namespace {

constexpr uint64_t kAlign = 256;
uint64_t up(uint64_t v) { return (v + kAlign - 1) / kAlign * kAlign; }

struct Sizes {
    uint64_t S = 0, hist = 0;  // bytes of one layer's S and conv history
    uint64_t phist = 0;        // bytes of the qwen4exp PLE chain's conv history (one buffer, not per layer)
    // qwen4exp's sparse indexer, per full-attention layer: the ring of raw keys (the block being filled: checkpointed and a
    // slot's own) and the pooled block keys (positional like K/V: a slot's own, copied when a prefix is shared)
    uint64_t qring = 0, qpool = 0;
    int n_gdn = 0, n_full = 0;
};

// A template only because Gpu::Impl is private: the type is deduced, never named here.
template <class I_>
Sizes sizes_of(const I_& I) {
    const Cfg& c = I.c;
    Sizes z;
    z.S = uint64_t(c.n_v_head) * uint64_t(c.gdn_head) * uint64_t(c.gdn_head) * sizeof(float);
    z.hist = uint64_t(c.conv_k - 1) * uint64_t(c.qkv_w) * sizeof(float);
    // The PLE conv history is recurrent state too: the next token's window reads it, so a restore that leaves it on the
    // diverged branch is not a restore. Counted from the geometry, not from I.q.phist: state_ready() runs before the
    // q4e carve that sets that pointer (gpu.cu), and this size is what that carve allocates.
    if (I.q4e)
        z.phist = uint64_t(I.q.kern > 0 ? I.q.kern - 1 : 0) * uint64_t(I.q.ngram) * uint64_t(I.q.hc) * uint64_t(c.n_embd) *
                  sizeof(float);
    for (const Layer& y : I.L) (y.full ? z.n_full : z.n_gdn)++;
    if (I.q4e && I.q.idx_kpool > 0) {
        z.qring = 16 * 128 * sizeof(__half);
        z.qpool = (uint64_t(I.n_ctx) / uint64_t(I.q.idx_kpool) + 1) * 128 * sizeof(__half);
    }
    return z;
}

}  // namespace

// ---- teardown and sizes ----------------------------------------------------------------------------

Gpu::Impl::State::~State() {
    for (void* p : snap)
        if (p) cudaFree(p);
    for (Slot& h : slots) {
        for (cudaGraphExec_t& g : h.gexec)
            if (g) cudaGraphExecDestroy(g);  // only a stashed slot holds graphs here; the live one's are Impl's
        for (cudaGraphExec_t& g : h.rgx)
            if (g) cudaGraphExecDestroy(g);
        if (h.d_pt) cudaFree(h.d_pt);
        if (h.blob) cudaFree(h.blob);
    }
}

bool Gpu::Impl::state_ready() {
    if (!st.slots.empty()) return true;
    if (S.empty()) return false;
    state_sizes();
    st.slots.resize(1);
    st.cur = 0;
    if (cudaMalloc(reinterpret_cast<void**>(&st.slots[0].d_pt), size_t(n_chunks() + 1) * sizeof(int32_t)) != cudaSuccess) {
        cudaGetLastError();
        st.slots.clear();
        return false;
    }
    cudaMemsetAsync(st.slots[0].d_pt, 0xff, size_t(n_chunks() + 1) * sizeof(int32_t), stream);  // -1 = no page
    return true;
}

void Gpu::Impl::state_sizes() {
    const Sizes z = sizes_of(*this);
    st.snap_bytes = uint64_t(z.n_gdn) * (up(z.S) + up(z.hist)) + up(z.phist) + uint64_t(z.n_full) * up(z.qring);
    // the recurrent state, the indexer's pooled keys and the page table
    st.slot_bytes = st.snap_bytes + uint64_t(z.n_full) * up(z.qpool) + uint64_t(n_chunks() + 1) * sizeof(int32_t);
}

// ---- snapshots ----------------------------------------------------------------------------------------

uint64_t Gpu::snapshot_bytes() const {
    p_->state_ready();
    return p_->st.snap_bytes;
}

int Gpu::snapshot_slots() const { return int(p_->st.snap.size()); }

uint64_t Gpu::slot_bytes() const {
    p_->state_ready();
    return p_->st.slot_bytes;
}

uint64_t Gpu::state_vram_bytes() const {
    const Impl& I = *p_;
    uint64_t n = uint64_t(I.st.snap.size()) * I.st.snap_bytes;
    for (size_t h = 1; h < I.st.slots.size(); ++h) n += I.st.slot_bytes;
    return n;
}

namespace {

// True when `bytes` more can be taken and keep_free_bytes are still free afterwards.
bool room_for(uint64_t bytes, uint64_t keep_free_bytes) {
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return uint64_t(free_b) >= bytes + keep_free_bytes;
}

}  // namespace

int Gpu::set_snapshot_slots(int want, uint64_t keep_free_bytes) {
    Impl& I = *p_;
    if (!I.state_ready()) return 0;
    want = std::max(0, want);
    while (int(I.st.snap.size()) > want) {
        cudaFree(I.st.snap.back());  // implicitly waits for a copy still queued on the stream
        I.st.snap.pop_back();
        I.st.filled.pop_back();
        I.st.snap_tok.pop_back();
    }
    while (int(I.st.snap.size()) < want) {
        if (!room_for(I.st.snap_bytes, keep_free_bytes)) break;
        void* p = nullptr;
        if (cudaMalloc(&p, I.st.snap_bytes) != cudaSuccess) {
            cudaGetLastError();
            break;
        }
        I.st.snap.push_back(p);
        I.st.filled.push_back(0);
        I.st.snap_tok.emplace_back(I.q4e ? size_t(I.n_ctx) : 0, int32_t(-1));   // -1: no predecessor, as reset() leaves it
    }
    return int(I.st.snap.size());
}

bool Gpu::snapshot(int slot) {
    Impl& I = *p_;
    if (!I.state_ready() || slot < 0 || slot >= int(I.st.snap.size())) return false;
    const Sizes z = sizes_of(I);
    uint8_t* at = static_cast<uint8_t*>(I.st.snap[size_t(slot)]);
    bool ok = true;
    for (size_t l = 0; l < I.S.size(); ++l) {
        if (!I.S[l]) continue;
        ok &= cudaMemcpyAsync(at, I.S[l], z.S, cudaMemcpyDeviceToDevice, I.stream) == cudaSuccess;
        at += up(z.S);
        ok &= cudaMemcpyAsync(at, I.hist[l], z.hist, cudaMemcpyDeviceToDevice, I.stream) == cudaSuccess;
        at += up(z.hist);
    }
    if (z.phist) {   // the PLE conv history, the last section of the block
        ok &= cudaMemcpyAsync(at, I.q.phist, z.phist, cudaMemcpyDeviceToDevice, I.stream) == cudaSuccess;
        at += up(z.phist);
    }
    if (z.qring && I.ensure_qsa()) {
        for (__half* r : I.qsa.ring) {
            if (!r) continue;
            ok &= cudaMemcpyAsync(at, r, z.qring, cudaMemcpyDeviceToDevice, I.stream) == cudaSuccess;
            at += up(z.qring);
        }
    }
    if (size_t(slot) < I.st.snap_tok.size() && !I.q.tok_hist.empty()) I.st.snap_tok[size_t(slot)] = I.q.tok_hist;
    I.st.filled[size_t(slot)] = ok ? 1 : 0;
    return ok;
}

bool Gpu::restore(int slot) {
    Impl& I = *p_;
    if (!I.state_ready() || slot < 0 || slot >= int(I.st.snap.size()) || !I.st.filled[size_t(slot)]) return false;
    const Sizes z = sizes_of(I);
    const uint8_t* at = static_cast<const uint8_t*>(I.st.snap[size_t(slot)]);
    bool ok = true;
    for (size_t l = 0; l < I.S.size(); ++l) {
        if (!I.S[l]) continue;
        ok &= cudaMemcpyAsync(I.S[l], at, z.S, cudaMemcpyDeviceToDevice, I.stream) == cudaSuccess;
        at += up(z.S);
        ok &= cudaMemcpyAsync(I.hist[l], at, z.hist, cudaMemcpyDeviceToDevice, I.stream) == cudaSuccess;
        at += up(z.hist);
    }
    if (z.phist) {
        ok &= cudaMemcpyAsync(I.q.phist, at, z.phist, cudaMemcpyDeviceToDevice, I.stream) == cudaSuccess;
        at += up(z.phist);
    }
    if (z.qring && I.ensure_qsa()) {
        for (__half* r : I.qsa.ring) {
            if (!r) continue;
            ok &= cudaMemcpyAsync(r, at, z.qring, cudaMemcpyDeviceToDevice, I.stream) == cudaSuccess;
            at += up(z.qring);
        }
    }
    if (size_t(slot) < I.st.snap_tok.size() && !I.q.tok_hist.empty()) I.q.tok_hist = I.st.snap_tok[size_t(slot)];
    return ok;
}

// ---- slots --------------------------------------------------------------------------------------------

int Gpu::slots() const {
    p_->state_ready();
    return int(p_->st.slots.size());
}

int Gpu::slot() const { return p_->st.cur; }

int Gpu::set_slots(int want, uint64_t keep_free_bytes) {
    Impl& I = *p_;
    if (!I.state_ready()) return 0;
    want = std::max(1, std::min(want, Impl::kMaxSlots));
    while (int(I.st.slots.size()) > want && int(I.st.slots.size()) - 1 > I.st.cur) {  // never the live slot
        Impl::Slot& h = I.st.slots.back();
        const int idx = int(I.st.slots.size()) - 1;
        cudaStreamSynchronize(I.stream);
        for (cudaGraphExec_t& g : h.gexec)
            if (g) cudaGraphExecDestroy(g);
        for (cudaGraphExec_t& g : h.rgx)
            if (g) cudaGraphExecDestroy(g);
        if (I.pool) I.pool->cut(idx, 0);
        if (I.df) I.df->free_slot(idx);
        if (h.d_pt) cudaFree(h.d_pt);
        if (h.blob) cudaFree(h.blob);
        I.st.slots.pop_back();
    }
    const Sizes z = sizes_of(I);
    const size_t n_pt = size_t(I.n_chunks() + 1) * sizeof(int32_t);
    const uint64_t blob_b = I.st.slot_bytes - n_pt;  // recurrent state, then the indexer's pooled keys
    if (z.qring && !I.ensure_qsa()) return int(I.st.slots.size());  // slot 0's keys are made while it is the only one
    if (want > 1 && !I.q4e && !I.ensure_rows()) cudaGetLastError();  // the batched pass's workspace; without it rows take turns
    while (int(I.st.slots.size()) < want) {
        if (!room_for(I.st.slot_bytes + (I.df ? I.df->ring_bytes() : 0) + (I.mtp.ready ? 16ull << 20 : 0), keep_free_bytes)) break;
        Impl::Slot h;
        if (cudaMalloc(&h.blob, blob_b) != cudaSuccess) {
            cudaGetLastError();
            break;
        }
        if (cudaMalloc(reinterpret_cast<void**>(&h.d_pt), n_pt) != cudaSuccess) {
            cudaGetLastError();
            cudaFree(h.blob);
            break;
        }
        h.bytes = blob_b;
        cudaMemsetAsync(h.blob, 0, h.bytes, I.stream);  // a new slot starts as after reset()
        cudaMemsetAsync(h.d_pt, 0xff, n_pt, I.stream);
        uint8_t* at = static_cast<uint8_t*>(h.blob);
        const size_t n = I.L.size();
        h.S.assign(n, nullptr);
        h.hist.assign(n, nullptr);
        for (size_t l = 0; l < n; ++l) {
            if (I.L[l].full) continue;
            h.S[l] = reinterpret_cast<float*>(at);
            at += up(z.S);
            h.hist[l] = reinterpret_cast<float*>(at);
            at += up(z.hist);
        }
        if (z.phist) {
            h.phist = reinterpret_cast<float*>(at);   // zeroed with the rest of the blob: a new slot starts as reset()
            at += up(z.phist);
        }
        if (z.qring) {
            h.qring.assign(I.qsa.ring.size(), nullptr);
            h.qpool.assign(I.qsa.pool.size(), nullptr);
            for (size_t l = 0; l < I.qsa.ring.size(); ++l) {
                if (!I.qsa.ring[l]) continue;
                h.qring[l] = reinterpret_cast<__half*>(at);
                at += up(z.qring);
                h.qpool[l] = reinterpret_cast<__half*>(at);
                at += up(z.qpool);
            }
        }
        if (I.q4e) h.tok_hist.assign(size_t(I.n_ctx), int32_t(-1));
        if (I.df && !I.df->ensure_slot(int(I.st.slots.size()))) {  // the slot's context cache beside its state
            cudaGetLastError();
            cudaFree(h.blob);
            cudaFree(h.d_pt);
            break;
        }
        I.st.slots.push_back(std::move(h));
        I.mtp_slot_kv();
    }
    return int(I.st.slots.size());
}

bool Gpu::select_slot(int h) { return p_->select(h); }

bool Gpu::Impl::select(int h) {
    Impl& I = *this;
    if (!I.state_ready() || h < 0 || h >= int(I.st.slots.size())) return false;
    if (h == I.st.cur) return true;
    if (!I.mtp.per.empty()) {
        const auto& kv = I.mtp.per[size_t(h) < I.mtp.per.size() ? size_t(h) : 0];
        I.mtp.kc = kv.first, I.mtp.vc = kv.second;
    }
    Impl::Slot& a = I.st.slots[size_t(I.st.cur)];
    Impl::Slot& b = I.st.slots[size_t(h)];
    a.qring.swap(I.qsa.ring), I.qsa.ring.swap(b.qring);
    a.qpool.swap(I.qsa.pool), I.qsa.pool.swap(b.qpool);
    // The live members go into the leaving slot, the arriving slot's into the live members.
    a.S.swap(I.S), I.S.swap(b.S);
    a.hist.swap(I.hist), I.hist.swap(b.hist);
    // the PLE chain's state travels with the slot like S and hist do (a model without a PLE has neither)
    std::swap(a.phist, I.q.phist);
    std::swap(I.q.phist, b.phist);
    a.df_from = I.df_from;  // where each conversation's drafter context begins, not the last prompt's
    I.df_from = b.df_from;
    a.tok_hist.swap(I.q.tok_hist);
    I.q.tok_hist.swap(b.tok_hist);
    for (int v = 0; v < 2; ++v) {
        a.gexec[v] = I.gexec[v];
        a.warm[v] = I.warm[v];
        I.gexec[v] = b.gexec[v];
        I.warm[v] = b.warm[v];
        b.gexec[v] = nullptr;
        b.warm[v] = 0;
    }
    for (int g = 0; g < 40; ++g) {
        a.rgx[g] = I.rw.gx[g];
        a.rwarm[g] = I.rw.warm[g];
        I.rw.gx[g] = b.rgx[g];
        I.rw.warm[g] = b.rwarm[g];
        b.rgx[g] = nullptr;
        b.rwarm[g] = 0;
    }
    I.st.cur = h;
    return true;
}

uint64_t Gpu::state_hash() {
    Impl& I = *p_;
    if (!I.state_ready()) return 0;
    const Sizes z = sizes_of(I);
    const size_t biggest = size_t(std::max({z.S, z.hist, z.phist, uint64_t(1)}));
    std::vector<uint8_t> buf(biggest);
    uint64_t h = 1469598103934665603ull;   // FNV-1a 64
    const auto mix = [&h](const uint8_t* p, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            h ^= p[i];
            h *= 1099511628211ull;
        }
    };
    bool ok = true;
    const auto take = [&](const void* dev, uint64_t n) {
        if (!n) return;
        ok &= cudaMemcpyAsync(buf.data(), dev, size_t(n), cudaMemcpyDeviceToHost, I.stream) == cudaSuccess;
        if (cudaStreamSynchronize(I.stream) != cudaSuccess) ok = false;
        if (ok) mix(buf.data(), size_t(n));
    };
    for (size_t l = 0; l < I.S.size(); ++l) {
        if (!I.S[l]) continue;
        take(I.S[l], z.S);
        take(I.hist[l], z.hist);
    }
    if (z.phist && I.q.phist) take(I.q.phist, z.phist);
    if (!I.q.tok_hist.empty())   // host memory: the PLE rows are looked up with it
        mix(reinterpret_cast<const uint8_t*>(I.q.tok_hist.data()), I.q.tok_hist.size() * sizeof(int32_t));
    if (!ok) cudaGetLastError();
    return ok ? h : 0;
}

}  // namespace limbo::cuda
