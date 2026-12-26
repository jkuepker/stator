// tests/property/prop_qwen4_cuda_graph.cu -- randomized property suite for the Phase 2 (v0.2.0) CUDA-graph decode /
// verify path and the FP8 HeadScreen (SplitMix64 seeding via prop_runner.hpp; replay with STATOR_PROP_SEED).
//
// Properties:
//   1. Graph-captured pipeline == eager Qwen4Kernels, 0-bit diff on EVERY output buffer (RoPE q / k / indexer q, paged
//      KV cache, QSA landmarks, QSA tail ring, QSA scores, top-k selection + counts, attention output, PLE n-gram ids)
//      for random pos0 in [0, 2056] (dense, the dense -> sparse transition around pos0 + R = 2052, sparse, page and
//      landmark boundaries) and R = 1..8, with ZERO recapture: graph_captures() == number of distinct R per fixture.
//      A second fixture with budget_groups = 8 forces cg >> K (radix-select path) from pos0 ~ 36 onwards.
//   2. HeadScreen greedy top-1 == exact FP32 (eager-order) argmax on 100% of trials over random (V, D), scales,
//      outliers, signs, planted peaks, near-ties, exact ties, subnormal / zero / huge activations; the returned logit
//      is bit-identical to the eager-order exact logit.
//   3. PLE context derived on the device from token_history (kQw4CtrlFlagPleFromHistory) == host-written ctx0 / ctx1
//      for pos0 = 0..kPleMaxN and beyond.
//   6. v0.9 2-tier HeadScreen with kMaxHeadScreenCandidates == 4096, single-row AND batched (B = 1, 4, 8): plateau
//      constructions with 600..3500 Tier-1 candidates (used_tier2 == 0, used_fallback == 0) and > 4096 Tier-1
//      candidates (used_tier2 == 1); token AND logit bits 0-bit identical to the eager BF16 GEMV (out_f32) argmax.
//   7. v0.9 NVFP4 draft shortlist: qw4_head_screen_draft_nvfp4(..., N) returns the NVFP4 argmax over
//      [0, N) U [V - 512, V) (planted tail peaks found, peaks in [N, V - 512) ignored, in-shortlist / tail ties -> lowest
//      id); N == 0 (default argument) and N + 512 >= V scan the full vocabulary.
//   8. Host-only: draft_shortlist_enabled() / draft_shortlist_size() env parsing edge cases (runs without a GPU).
//   9. v0.15 L2 persistence reset property: configure_l2_persistence sets limit <= max_persist, and
//      reset_l2_persistence() unconditionally restores cudaLimitPersistingL2CacheSize == 0 across randomized sizes.
//
// Exit code: 0 = all pass, 1 = failure, 77 = no CUDA device.

#include "prop_runner.hpp"

#include "models/qwen4/qwen4_batch_decode.hpp"
#include "models/qwen4/qwen4_cuda_graph.hpp"
#include "models/qwen4/kernels/qwen4_kernels.hpp"

#include "stator/cuda_ctx.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <set>
#include <string>
#include <vector>

using namespace stator;
using namespace stator::qwen4;

namespace {

#define TRY_ST(expr)                        \
    do {                                    \
        const ::stator::Status _s = (expr); \
        if (!_s.ok()) return _s;            \
    } while (0)

struct Rng {
    stator::prop::Rng r;
    explicit Rng(uint64_t seed) : r(seed) {}
    uint32_t below(uint32_t n) { return static_cast<uint32_t>(r.below(n)); }
    float    uni() { return static_cast<float>(r.next_u64() >> 40) * (1.0f / 16777216.0f) * 2.0f - 1.0f; } // [-1, 1)
};

float bf2f(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float          f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint16_t f2bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

void fill_bf16(uint16_t* p, size_t n, Rng& rng, float scale) {
    for (size_t i = 0; i < n; ++i) p[i] = f2bf(rng.uni() * scale);
}

struct Buf {
    CudaBuffer cb;
    uint64_t   bytes = 0;
    uint8_t*   host() const { return static_cast<uint8_t*>(cb.host_ptr); }
    template <class T>
    T* as() const {
        return reinterpret_cast<T*>(cb.host_ptr);
    }
    BufferView view(uint64_t off = 0, uint64_t len = UINT64_MAX) const { return cb.view(off, len); }
};

Buf alloc(CudaDevice& dev, uint64_t bytes) {
    Buf b;
    b.bytes         = bytes;
    const Status st = dev.alloc_managed(bytes, 256, &b.cb);
    if (!st.ok() || b.cb.host_ptr == nullptr) {
        std::fprintf(stderr, "alloc_managed(%llu) failed: %s\n", static_cast<unsigned long long>(bytes), st.message.c_str());
        std::exit(1);
    }
    std::memset(b.cb.host_ptr, 0, static_cast<size_t>(bytes));
    return b;
}

bool same_bytes(const Buf& a, const Buf& b) { return a.bytes == b.bytes && std::memcmp(a.host(), b.host(), static_cast<size_t>(a.bytes)) == 0; }

// ---------------------------------------------------------------------------------------------------------------------
// Pipe: decode / verify attention-side pipeline on two copies of the state (E = eager, G = graph).
// ---------------------------------------------------------------------------------------------------------------------
constexpr uint32_t kHq = 4, kHk = 2, kHd = 64, kPT = 64, kIH = 4, kQD = 128, kMaxR = 8;

struct State {
    Buf q, gate, kn, v, krow, qi, kpool, vpool, pt, pool, tail, scores, sel, selc, out, ids, rowids;
};

struct Pipe {
    CudaDevice&                 dev;
    std::unique_ptr<CudaStream> stream;
    Qwen4Kernels                k;
    Qwen4CudaGraphRunner        runner;
    uint32_t                    budget = 512;
    uint32_t                    max_tokens = 0, pages = 0, gcap = 0;
    State                       E, G;
    Buf                         wnorm, invf, consts, posbuf;
    std::vector<uint8_t>        m_kpool, m_vpool, m_pool, m_tail;
    std::set<uint32_t>          graph_rows;

    Pipe(CudaDevice& d, uint32_t budget_groups, uint32_t max_tok, uint64_t seed) : dev(d), budget(budget_groups), max_tokens(max_tok) {
        pages = (max_tokens + kPT - 1) / kPT;
        gcap  = max_tokens / 4 + 2;
        Status st = CudaStream::create(dev, &stream);
        if (!st.ok()) { std::fprintf(stderr, "stream: %s\n", st.message.c_str()); std::exit(1); }
        st = k.init(dev);
        if (!st.ok()) { std::fprintf(stderr, "kernels: %s\n", st.message.c_str()); std::exit(1); }
        st = runner.init(dev);
        if (!st.ok()) { std::fprintf(stderr, "runner: %s\n", st.message.c_str()); std::exit(1); }
        for (State* S : {&E, &G}) alloc_state(*S);
        wnorm  = alloc(dev, kQD * 2);
        invf   = alloc(dev, 32 * 4);
        consts = alloc(dev, sizeof(Qw4PleHashConsts));
        posbuf = alloc(dev, 3 * kMaxR * 4);
        Rng rng(seed);
        fill_bf16(wnorm.as<uint16_t>(), kQD, rng, 0.5f);
        rope_inv_freq_fp32(kRopeTheta, invf.as<float>());
        std::memcpy(consts.host(), &kPleHash, sizeof(Qw4PleHashConsts));
        const size_t kv_elems = static_cast<size_t>(pages) * kPT * kHk * kHd;
        m_kpool.resize(kv_elems * 2);
        m_vpool.resize(kv_elems * 2);
        fill_bf16(reinterpret_cast<uint16_t*>(m_kpool.data()), kv_elems, rng, 1.0f);
        fill_bf16(reinterpret_cast<uint16_t*>(m_vpool.data()), kv_elems, rng, 1.0f);
        m_pool.resize(static_cast<size_t>(gcap) * kQD * 2);
        fill_bf16(reinterpret_cast<uint16_t*>(m_pool.data()), static_cast<size_t>(gcap) * kQD, rng, 1.0f);
        m_tail.resize(4 * kQD * 2);
        fill_bf16(reinterpret_cast<uint16_t*>(m_tail.data()), 4 * kQD, rng, 1.0f);
        std::vector<int32_t> perm(pages);
        for (uint32_t i = 0; i < pages; ++i) perm[i] = static_cast<int32_t>(i);
        for (uint32_t i = pages; i > 1; --i) std::swap(perm[i - 1], perm[rng.below(i)]);
        for (State* S : {&E, &G}) std::memcpy(S->pt.host(), perm.data(), perm.size() * 4);
    }

    void alloc_state(State& S) {
        const uint64_t kv_bytes = static_cast<uint64_t>(pages) * kPT * kHk * kHd * 2;
        S.q      = alloc(dev, kMaxR * kHq * kHd * 2);
        S.gate   = alloc(dev, kMaxR * kHq * kHd * 2);
        S.kn     = alloc(dev, kMaxR * kHk * kHd * 2);
        S.v      = alloc(dev, kMaxR * kHk * kHd * 2);
        S.krow   = alloc(dev, kMaxR * kQD * 2);
        S.qi     = alloc(dev, kMaxR * kIH * kQD * 2);
        S.kpool  = alloc(dev, kv_bytes);
        S.vpool  = alloc(dev, kv_bytes);
        S.pt     = alloc(dev, static_cast<uint64_t>(pages) * 4);
        S.pool   = alloc(dev, static_cast<uint64_t>(gcap) * kQD * 2);
        S.tail   = alloc(dev, 4 * kQD * 2);
        S.scores = alloc(dev, static_cast<uint64_t>(kMaxR) * gcap * 4);
        S.sel    = alloc(dev, static_cast<uint64_t>(kMaxR) * budget * 4);
        S.selc   = alloc(dev, kMaxR * 4);
        S.out    = alloc(dev, kMaxR * kHq * kHd * 2);
        S.ids    = alloc(dev, kMaxR * 4);
        S.rowids = alloc(dev, kMaxR * QW4_PLE_HEADS * 4);
    }

    QsaCompressArgs a_compress(const State& S, uint32_t pos0, uint32_t R) const {
        QsaCompressArgs a{};
        a.k_rows = S.krow.view(); a.tail = S.tail.view(); a.w_norm = wnorm.view(); a.inv_freq = invf.view();
        a.pool = S.pool.view(); a.pos0 = pos0; a.rows = R; a.k_stride = kQD; a.eps = kRmsEps;
        return a;
    }
    RopeArgs a_rope(const BufferView& x, uint32_t heads, uint32_t hd, uint32_t R) const {
        RopeArgs a{};
        a.x = x; a.y = x; a.positions = posbuf.view(); a.inv_freq = invf.view(); a.rows = R; a.heads = heads;
        a.head_dim = hd; a.pos_stride = kMaxR;
        return a;
    }
    QsaTailCommitArgs a_tail(const State& S, uint32_t pos0, uint32_t R) const {
        QsaTailCommitArgs a{};
        a.k_rows = S.krow.view(); a.tail = S.tail.view(); a.pos0 = pos0; a.accepted = R; a.k_stride = kQD;
        return a;
    }
    KvAppendArgs a_kv(const State& S, uint32_t pos0, uint32_t R) const {
        KvAppendArgs a{};
        a.k = S.kn.view(); a.v = S.v.view(); a.page_table = S.pt.view(); a.k_pool = S.kpool.view();
        a.v_pool = S.vpool.view(); a.rows = R; a.pos0 = pos0; a.hk = kHk; a.head_dim = kHd; a.page_tokens = kPT;
        return a;
    }
    QsaScoreArgs a_score(const State& S, uint32_t pos0, uint32_t R) const {
        QsaScoreArgs a{};
        a.q = S.qi.view(); a.pool = S.pool.view(); a.scores = S.scores.view(); a.rows = R; a.pos0 = pos0;
        a.n_heads = kIH; a.q_row_stride = kIH * kQD; a.q_head_stride = kQD; a.score_stride = gcap;
        return a;
    }
    QsaTopkArgs a_topk(const State& S, uint32_t pos0, uint32_t R) const {
        QsaTopkArgs a{};
        a.scores = S.scores.view(); a.sel = S.sel.view(); a.sel_count = S.selc.view(); a.rows = R; a.pos0 = pos0;
        a.budget_groups = budget; a.score_stride = gcap; a.sel_stride = budget;
        return a;
    }
    AttnArgs a_attn(const State& S, uint32_t pos0, uint32_t R, bool sparse) const {
        AttnArgs a{};
        a.q = S.q.view(); a.gate = S.gate.view(); a.k_pool = S.kpool.view(); a.v_pool = S.vpool.view();
        a.page_table = S.pt.view(); a.sel = S.sel.view(); a.sel_count = S.selc.view(); a.out = S.out.view();
        a.rows = R; a.pos0 = pos0; a.heads = kHq; a.hk = kHk; a.head_dim = kHd; a.page_tokens = kPT;
        a.q_row_stride = kHq * kHd; a.q_head_stride = kHd; a.g_row_stride = kHq * kHd; a.g_head_stride = kHd;
        a.o_row_stride = kHq * kHd; a.o_head_stride = kHd; a.sparse = sparse; a.sel_stride = budget;
        return a;
    }
    PleIdsArgs a_ple(const State& S, uint32_t R, int32_t c0, int32_t c1) const {
        PleIdsArgs a{};
        a.ids = S.ids.view(); a.consts = consts.view(); a.row_ids = S.rowids.view(); a.rows = R; a.eos = kPleEosId;
        a.ctx0 = c0; a.ctx1 = c1;
        return a;
    }

    Status eager_step(State& S, uint32_t pos0, uint32_t R, int32_t c0, int32_t c1) {
        CudaStream& s = *stream;
        TRY_ST(k.qsa_compress(s, a_compress(S, pos0, R)));
        TRY_ST(k.rope64(s, a_rope(S.q.view(), kHq, kHd, R)));
        TRY_ST(k.rope64(s, a_rope(S.kn.view(), kHk, kHd, R)));
        TRY_ST(k.rope64(s, a_rope(S.qi.view(), kIH, kQD, R)));
        TRY_ST(k.qsa_tail_commit(s, a_tail(S, pos0, R)));
        TRY_ST(k.kv_append(s, a_kv(S, pos0, R)));
        const bool sparse = qw4_step_is_sparse(pos0, R, budget);
        if (sparse) {
            TRY_ST(k.qsa_score(s, a_score(S, pos0, R)));
            TRY_ST(k.qsa_topk(s, a_topk(S, pos0, R)));
        }
        TRY_ST(k.attn_decode(s, a_attn(S, pos0, R, sparse)));
        TRY_ST(k.ple_ngram_ids(s, a_ple(S, R, c0, c1)));
        return Status::Ok();
    }

    Status record_graph(State& S, const Qw4StepCtrl* dc, uint32_t R) {
        CudaStream& s = *stream;
        TRY_ST(qw4_qsa_compress_ctrl(s, dc, a_compress(S, 0, R)));
        TRY_ST(qw4_rope64_ctrl(s, dc, a_rope(S.q.view(), kHq, kHd, R)));
        TRY_ST(qw4_rope64_ctrl(s, dc, a_rope(S.kn.view(), kHk, kHd, R)));
        TRY_ST(qw4_rope64_ctrl(s, dc, a_rope(S.qi.view(), kIH, kQD, R)));
        TRY_ST(qw4_qsa_tail_commit_ctrl(s, dc, a_tail(S, 0, R)));
        TRY_ST(qw4_kv_append_ctrl(s, dc, a_kv(S, 0, R)));
        TRY_ST(qw4_qsa_score_ctrl(s, dc, a_score(S, 0, R)));
        TRY_ST(qw4_qsa_topk_ctrl(s, dc, a_topk(S, 0, R)));
        TRY_ST(qw4_attn_decode_ctrl(s, dc, a_attn(S, 0, R, false)));
        TRY_ST(qw4_ple_ids_ctrl(s, dc, a_ple(S, R, 0, 0)));
        return Status::Ok();
    }

    void load_master(State& S) {
        std::memcpy(S.kpool.host(), m_kpool.data(), m_kpool.size());
        std::memcpy(S.vpool.host(), m_vpool.data(), m_vpool.size());
        std::memcpy(S.pool.host(), m_pool.data(), m_pool.size());
        std::memcpy(S.tail.host(), m_tail.data(), m_tail.size());
        for (Buf* b : {&S.scores, &S.sel, &S.selc, &S.out, &S.rowids}) std::memset(b->host(), 0, static_cast<size_t>(b->bytes));
    }

    // Returns the list of mismatching kernels (empty == 0-bit diff everywhere); *err set on harness failure.
    std::string trial(Rng& rng, uint32_t pos0, uint32_t R, bool* harness_ok) {
        *harness_ok = false;
        load_master(E);
        load_master(G);
        std::vector<uint16_t> t;
        auto both = [&](Buf State::*m, size_t n_elems, float scale) {
            t.assign(std::max<size_t>(n_elems, 1), 0);
            fill_bf16(t.data(), n_elems, rng, scale);
            std::memcpy((E.*m).host(), t.data(), n_elems * 2);
            std::memcpy((G.*m).host(), t.data(), n_elems * 2);
        };
        both(&State::q, static_cast<size_t>(R) * kHq * kHd, 1.0f);
        both(&State::gate, static_cast<size_t>(R) * kHq * kHd, 2.0f);
        both(&State::kn, static_cast<size_t>(R) * kHk * kHd, 1.0f);
        both(&State::v, static_cast<size_t>(R) * kHk * kHd, 1.0f);
        both(&State::krow, static_cast<size_t>(R) * kQD, 1.0f);
        both(&State::qi, static_cast<size_t>(R) * kIH * kQD, 1.0f);
        int32_t ids[kMaxR];
        for (uint32_t r = 0; r < kMaxR; ++r) ids[r] = (rng.below(5) == 0) ? kPleEosId : static_cast<int32_t>(rng.below(248320));
        std::memcpy(E.ids.host(), ids, sizeof(ids));
        std::memcpy(G.ids.host(), ids, sizeof(ids));
        const int32_t c0 = (rng.below(4) == 0) ? kPleEosId : static_cast<int32_t>(rng.below(248320));
        const int32_t c1 = (rng.below(4) == 0) ? kPleEosId : static_cast<int32_t>(rng.below(248320));
        int32_t* pos = posbuf.as<int32_t>();
        for (uint32_t ax = 0; ax < 3; ++ax)
            for (uint32_t r = 0; r < kMaxR; ++r) pos[ax * kMaxR + r] = static_cast<int32_t>(pos0 + r);

        Status st = eager_step(E, pos0, R, c0, c1);
        if (st.ok()) st = stream->synchronize();
        if (!st.ok()) return "harness: eager: " + st.message;

        Qw4StepCtrl ctrl = qw4_make_step_ctrl(pos0, R, budget);
        ctrl.page_table  = reinterpret_cast<const int32_t*>(static_cast<uintptr_t>(G.pt.cb.dev_addr));
        ctrl.token_ids   = reinterpret_cast<const int32_t*>(static_cast<uintptr_t>(G.ids.cb.dev_addr));
        ctrl.ple_ctx0    = c0;
        ctrl.ple_ctx1    = c1;
        ctrl.page_tokens = kPT;
        ctrl.max_pages   = pages;
        const GraphKey key = Qwen4CudaGraphRunner::make_decode_key(static_cast<uint16_t>(R));
        graph_rows.insert(R);
        st = runner.run_step(*stream, key, ctrl, [this, R]() { return record_graph(G, runner.device_ctrl(), R); });
        if (st.ok()) st = stream->synchronize();
        if (!st.ok()) return "harness: graph: " + st.message;
        *harness_ok = true;

        std::string bad;
        auto        cmp = [&](const char* name, bool ok) { if (!ok) bad += std::string(name) + " "; };
        cmp("rope64_ctrl", same_bytes(E.q, G.q) && same_bytes(E.kn, G.kn) && same_bytes(E.qi, G.qi));
        cmp("kv_append_ctrl", same_bytes(E.kpool, G.kpool) && same_bytes(E.vpool, G.vpool));
        cmp("qsa_compress_ctrl", same_bytes(E.pool, G.pool));
        cmp("qsa_tail_commit_ctrl", same_bytes(E.tail, G.tail));
        cmp("qsa_score_ctrl", same_bytes(E.scores, G.scores));
        cmp("qsa_topk_ctrl", same_bytes(E.sel, G.sel) && same_bytes(E.selc, G.selc));
        cmp("attn_decode_ctrl", same_bytes(E.out, G.out));
        cmp("ple_ids_ctrl", same_bytes(E.rowids, G.rowids));
        return bad;
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// Property 1
// ---------------------------------------------------------------------------------------------------------------------
struct StepIn {
    uint32_t pipe = 0, pos0 = 0, R = 1;
    uint64_t seed = 0;
};

bool prop_graph_vs_eager(CudaDevice& dev, const stator::prop::Config& cfg) {
    Pipe P512(dev, 512, 2112, 0x1111);
    Pipe P8(dev, 8, 1600, 0x2222);
    Pipe* pipes[2] = {&P512, &P8};
    uint32_t sparse_seen[2] = {0, 0}, dense_seen[2] = {0, 0}, total[2] = {0, 0};

    auto gen = [&](stator::prop::Rng& rr) {
        StepIn in;
        Rng    g(rr.next_u64());
        in.pipe = g.below(2);
        in.R    = 1 + g.below(8);
        in.seed = rr.next_u64();
        const uint32_t thr = (in.pipe == 0) ? 2052u : 4u * 8u + 4u; // pos0 + R at which the regime turns sparse
        const uint32_t hi  = (in.pipe == 0) ? 2056u : 1500u;
        switch (g.below(4)) {
            case 0: in.pos0 = g.below(hi + 1); break;
            case 1: { const uint32_t base = (thr > in.R + 3) ? thr - in.R - 3 : 0; in.pos0 = base + g.below(8); break; }
            case 2: { const uint32_t pg = 64u * g.below(hi / 64 + 1); in.pos0 = std::min(hi, pg + g.below(3)); if (pg >= 2 && g.below(2) == 0) in.pos0 = std::min(hi, pg - g.below(3)); break; }
            default: in.pos0 = std::min(hi, 4u * g.below(hi / 4 + 1) + g.below(4)); break;
        }
        return in;
    };
    auto prop = [&](const StepIn& in, std::string* why) {
        Pipe& P = *pipes[in.pipe];
        Rng   rng(in.seed);
        bool  harness_ok = false;
        const std::string bad = P.trial(rng, in.pos0, in.R, &harness_ok);
        ++total[in.pipe];
        if (qw4_step_is_sparse(in.pos0, in.R, P.budget)) ++sparse_seen[in.pipe]; else ++dense_seen[in.pipe];
        if (!harness_ok || !bad.empty()) {
            *why = bad.empty() ? "harness failure" : "bit mismatch in: " + bad;
            return false;
        }
        return true;
    };
    auto show = [](const StepIn& in) {
        return "pipe=" + std::to_string(in.pipe) + " pos0=" + std::to_string(in.pos0) + " R=" + std::to_string(in.R) + " seed=" + stator::prop::hex64(in.seed);
    };
    bool ok = stator::prop::check<StepIn>("graph-captured pipeline == eager (0-bit diff, all buffers)", cfg, gen, prop, show);
    for (int i = 0; i < 2; ++i) {
        const Pipe& P = *pipes[i];
        const bool  caps_ok = P.runner.graph_captures() == P.graph_rows.size() && P.graph_rows.size() <= 8 &&
                              P.runner.graph_captures() + P.runner.graph_replays() == total[i];
        std::printf("[prop] pipe %d (budget %u): %u trials (%u dense, %u sparse), %llu captures for %zu distinct R, %llu replays -> %s\n", i, P.budget,
                    total[i], dense_seen[i], sparse_seen[i], static_cast<unsigned long long>(P.runner.graph_captures()), P.graph_rows.size(),
                    static_cast<unsigned long long>(P.runner.graph_replays()), caps_ok ? "0 recapture" : "RECAPTURE DETECTED");
        ok = ok && caps_ok;
        if (cfg.trials >= 100) ok = ok && (sparse_seen[i] > 0 && dense_seen[i] > 0);
    }
    return ok;
}

// ---------------------------------------------------------------------------------------------------------------------
// Property 2: HeadScreen
// ---------------------------------------------------------------------------------------------------------------------
float ref_logit(const uint16_t* w, const uint16_t* x, uint32_t D) {
    float          lane[32];
    const uint32_t kv = D / 8;
    for (uint32_t l = 0; l < 32; ++l) {
        float a = 0.0f;
        for (uint32_t c = l; c < kv; c += 32)
            for (uint32_t j = 0; j < 8; ++j) a = std::fmaf(bf2f(w[c * 8 + j]), bf2f(x[c * 8 + j]), a);
        lane[l] = a;
    }
    for (uint32_t off = 16; off > 0; off >>= 1) {
        float n[32];
        for (uint32_t l = 0; l < 32; ++l) n[l] = lane[l] + lane[l ^ off];
        std::memcpy(lane, n, sizeof(n));
    }
    return lane[0];
}

struct HsIn {
    uint32_t V = 1, D = 16, wkind = 0, xkind = 0, plant = 0;
    int32_t  wexp = 0, xexp = 0;
    uint64_t seed = 0;
};

uint16_t scaled_bf16(Rng& rng, float scale_exp2, uint32_t kind) {
    float u = rng.uni();
    if (kind == 1) u = std::fabs(u);                         // all positive
    if (kind == 2) u = -std::fabs(u);                        // all negative
    if (kind == 3) u = (u + rng.uni() + rng.uni() + rng.uni()) * 0.5f; // bell-ish
    return f2bf(std::ldexp(u, static_cast<int>(scale_exp2)));
}

bool prop_head_screen(CudaDevice& dev, const stator::prop::Config& cfg) {
    std::unique_ptr<CudaStream> sp;
    if (!CudaStream::create(dev, &sp).ok()) return false;
    CudaStream& s = *sp;
    unsetenv("STATOR_NO_V02_HEAD_SCREEN");
    uint32_t cand_le_64 = 0, fallbacks = 0, trials = 0;

    auto gen = [&](stator::prop::Rng& rr) {
        HsIn in;
        Rng  g(rr.next_u64());
        static const uint32_t kD[] = {16, 32, 48, 64, 96, 128, 256, 512, 1024, 2048};
        static const uint32_t kV[] = {1, 2, 3, 63, 64, 65, 100, 255, 256, 257, 1000, 3000};
        in.D     = kD[g.below(10)];
        in.V     = (g.below(3) == 0) ? 1 + g.below(3000) : kV[g.below(12)];
        while (static_cast<uint64_t>(in.V) * in.D > 2500000u) in.V /= 2;
        in.V     = std::max(in.V, 1u);
        in.wkind = g.below(6);   // 0 uniform, 1 positive, 2 negative, 3 bell, 4 outliers, 5 duplicated rows (exact ties / near ties)
        in.xkind = g.below(7);   // 0 normal, 1 tiny, 2 subnormal bits, 3 one-hot, 4 zero, 5 huge, 6 mixed sign tiny/normal
        in.plant = g.below(3);   // 0 none, 1 planted peak (w_p == x), 2 planted peak + exact duplicate
        in.wexp  = static_cast<int32_t>(g.below(25)) - 20;
        in.xexp  = static_cast<int32_t>(g.below(37)) - 30;
        in.seed  = rr.next_u64();
        return in;
    };
    auto prop = [&](const HsIn& in, std::string* why) {
        Rng                   rng(in.seed);
        const uint32_t        V = in.V, D = in.D;
        std::vector<uint16_t> w(static_cast<size_t>(V) * D), x(D);
        const uint32_t        wk = in.wkind > 3 ? 0 : in.wkind;
        for (auto& e : w) e = scaled_bf16(rng, static_cast<float>(in.wexp), wk);
        if (in.wkind == 4) {
            for (uint32_t v = 0; v < V; ++v)
                if (rng.below(50) == 0)
                    for (uint32_t d = 0; d < D; ++d) w[static_cast<size_t>(v) * D + d] = scaled_bf16(rng, static_cast<float>(in.wexp + 10), 0);
        }
        if (in.wkind == 5 && V > 2) { // duplicated rows, one with a single-ulp perturbation (near tie)
            const uint32_t a = rng.below(V), b = rng.below(V), c = rng.below(V);
            std::memcpy(w.data() + static_cast<size_t>(b) * D, w.data() + static_cast<size_t>(a) * D, D * 2);
            std::memcpy(w.data() + static_cast<size_t>(c) * D, w.data() + static_cast<size_t>(a) * D, D * 2);
            w[static_cast<size_t>(c) * D + rng.below(D)] += 1;
        }
        for (uint32_t d = 0; d < D; ++d) {
            switch (in.xkind) {
                case 0: x[d] = scaled_bf16(rng, 0.0f, 0); break;
                case 1: x[d] = scaled_bf16(rng, static_cast<float>(in.xexp), 0); break;
                case 2: x[d] = static_cast<uint16_t>(((rng.below(2) != 0u) ? 0x8000u : 0u) | (1u + rng.below(0x7F))); break;
                case 3: x[d] = 0; break;
                case 4: x[d] = 0; break;
                case 5: x[d] = scaled_bf16(rng, 6.0f, 0); break;
                default: x[d] = (rng.below(2) != 0u) ? scaled_bf16(rng, static_cast<float>(in.xexp), 0) : scaled_bf16(rng, 0.0f, 0); break;
            }
        }
        if (in.xkind == 3) x[rng.below(D)] = f2bf(1.0f + rng.uni());
        if (in.plant != 0) {
            const uint32_t p = rng.below(V);
            std::memcpy(w.data() + static_cast<size_t>(p) * D, x.data(), D * 2);
            if (in.plant == 2) std::memcpy(w.data() + static_cast<size_t>(rng.below(V)) * D, x.data(), D * 2);
        }
        // reference: exact FP32 (eager reduction order) argmax, lowest id on ties
        uint32_t ref_t = 0;
        float    ref_l = ref_logit(w.data(), x.data(), D);
        for (uint32_t v = 1; v < V; ++v) {
            const float l = ref_logit(w.data() + static_cast<size_t>(v) * D, x.data(), D);
            if (l > ref_l) { ref_l = l; ref_t = v; }
        }
        Buf bw = alloc(dev, static_cast<uint64_t>(V) * D * 2);
        Buf bx = alloc(dev, static_cast<uint64_t>(D) * 2);
        Buf ot = alloc(dev, 4);
        Buf ol = alloc(dev, 4);
        std::memcpy(bw.host(), w.data(), w.size() * 2);
        std::memcpy(bx.host(), x.data(), x.size() * 2);
        HeadScreenState st;
        Status r = head_screen_build(dev, s, bw.view(), V, D, &st);
        if (r.ok()) r = head_screen_greedy(s, st, bw.view(), bx.view(), ot.view(), ol.view());
        if (r.ok()) r = s.synchronize();
        Qw4HeadScreenWork work{};
        if (r.ok()) r = head_screen_read_work(s, st, &work);
        if (!r.ok()) { *why = "harness: " + r.message; return false; }
        ++trials;
        if (work.num_cand <= kMaxHeadScreenCandidates && work.used_fallback == 0) ++cand_le_64; else ++fallbacks;
        uint32_t a = 0, b = 0;
        const float got_l = *ol.as<float>();
        std::memcpy(&a, &got_l, 4);
        std::memcpy(&b, &ref_l, 4);
        if (static_cast<uint32_t>(*ot.as<int32_t>()) != ref_t) {
            *why = "top-1 mismatch: screen " + std::to_string(*ot.as<int32_t>()) + " vs exact " + std::to_string(ref_t) + " (num_cand " + std::to_string(work.num_cand) + ")";
            return false;
        }
        if (a != b) { *why = "returned logit bits differ from the eager-order exact logit"; return false; }
        return true;
    };
    auto show = [](const HsIn& in) {
        return "V=" + std::to_string(in.V) + " D=" + std::to_string(in.D) + " wkind=" + std::to_string(in.wkind) + " xkind=" + std::to_string(in.xkind) +
               " plant=" + std::to_string(in.plant) + " wexp=" + std::to_string(in.wexp) + " xexp=" + std::to_string(in.xexp) + " seed=" + stator::prop::hex64(in.seed);
    };
    stator::prop::Config c2 = cfg;
    c2.trials               = std::max<uint32_t>(cfg.trials, 200);
    const bool ok = stator::prop::check<HsIn>("HeadScreen greedy top-1 == exact FP32 argmax (0 disagreements)", c2, gen, prop, show);
    std::printf("[prop] HeadScreen: %u trials, %u resolved on the candidate path, %u via exact fallback\n", trials, cand_le_64, fallbacks);
    return ok;
}

// ---------------------------------------------------------------------------------------------------------------------
// Property 3: PLE context from the device-side token history
// ---------------------------------------------------------------------------------------------------------------------
bool prop_ple_history(CudaDevice& dev, const stator::prop::Config& cfg) {
    Pipe  P(dev, 512, 256, 0x3333);
    Buf   hist = alloc(dev, 256 * 4);
    struct In { uint32_t pos0 = 0, R = 1; uint64_t seed = 0; };
    auto gen = [&](stator::prop::Rng& rr) {
        In in;
        Rng g(rr.next_u64());
        in.pos0 = (g.below(3) == 0) ? g.below(4) : g.below(200);
        in.R    = 1 + g.below(8);
        in.seed = rr.next_u64();
        return in;
    };
    auto prop = [&](const In& in, std::string* why) {
        Rng rng(in.seed);
        int32_t* h = hist.as<int32_t>();
        for (uint32_t i = 0; i < 256; ++i) h[i] = (rng.below(4) == 0) ? kPleEosId : static_cast<int32_t>(rng.below(248320));
        int32_t ids[kMaxR];
        for (uint32_t r = 0; r < kMaxR; ++r) ids[r] = (rng.below(4) == 0) ? kPleEosId : static_cast<int32_t>(rng.below(248320));
        std::memcpy(P.E.ids.host(), ids, sizeof(ids));
        std::memcpy(P.G.ids.host(), ids, sizeof(ids));
        std::memset(P.E.rowids.host(), 0, static_cast<size_t>(P.E.rowids.bytes));
        std::memset(P.G.rowids.host(), 0, static_cast<size_t>(P.G.rowids.bytes));
        const int32_t c0 = (in.pos0 >= 2) ? h[in.pos0 - 2] : kPleEosId;
        const int32_t c1 = (in.pos0 >= 1) ? h[in.pos0 - 1] : kPleEosId;
        Status st = P.k.ple_ngram_ids(*P.stream, P.a_ple(P.E, in.R, c0, c1));
        Qw4StepCtrl c   = qw4_make_step_ctrl(in.pos0, in.R);
        c.flags         = kQw4CtrlFlagPleFromHistory;
        c.token_history = reinterpret_cast<const int32_t*>(static_cast<uintptr_t>(hist.cb.dev_addr));
        c.ple_ctx0      = 12345; // must be ignored
        c.ple_ctx1      = 54321;
        if (st.ok()) st = P.runner.update_ctrl_async(*P.stream, c);
        if (st.ok()) st = qw4_ple_ids_ctrl(*P.stream, P.runner.device_ctrl(), P.a_ple(P.G, in.R, 0, 0));
        if (st.ok()) st = P.stream->synchronize();
        if (!st.ok()) { *why = st.message; return false; }
        if (!same_bytes(P.E.rowids, P.G.rowids)) { *why = "row ids differ"; return false; }
        return true;
    };
    auto show = [](const In& in) { return "pos0=" + std::to_string(in.pos0) + " R=" + std::to_string(in.R) + " seed=" + stator::prop::hex64(in.seed); };
    return stator::prop::check<In>("PLE ctx from device token_history == host ctx0 / ctx1", cfg, gen, prop, show);
}

// ---------------------------------------------------------------------------------------------------------------------
// Property 4 (regression): tiny weights (2^-45 .. 2^-35, mixed-sign 4-code words) x huge activations (2^110 .. 2^125).
// pass1 sums the UNSCALED e4m3 codes times x, which overflows to +-inf / NaN while the exact FP32 logit stays finite;
// such rows must be treated as candidates (never pruned), keeping greedy top-1 exact.
// ---------------------------------------------------------------------------------------------------------------------
struct OvIn {
    uint32_t V = 2, D = 16;
    uint64_t seed = 0;
};

bool prop_head_screen_overflow(CudaDevice& dev, const stator::prop::Config& cfg) {
    std::unique_ptr<CudaStream> sp;
    if (!CudaStream::create(dev, &sp).ok()) return false;
    CudaStream& s = *sp;
    unsetenv("STATOR_NO_V02_HEAD_SCREEN");
    auto gen = [](stator::prop::Rng& rr) {
        OvIn in;
        Rng  g(rr.next_u64());
        static const uint32_t kD[] = {16, 32, 64, 128, 256, 512};
        in.D    = kD[g.below(6)];
        in.V    = 2 + g.below(300);
        in.seed = rr.next_u64();
        return in;
    };
    auto prop = [&](const OvIn& in, std::string* why) {
        Rng                   rng(in.seed);
        const uint32_t        V = in.V, D = in.D;
        std::vector<uint16_t> w(static_cast<size_t>(V) * D, 0), x(D);
        for (uint32_t v = 0; v < V; ++v) {
            if (rng.below(8) == 0) continue; // all-zero row
            for (uint32_t d = 0; d < D; d += 4) {
                const int  e   = -45 + static_cast<int>(rng.below(11));
                const bool neg = rng.below(3) == 0; // mostly negative-vs-positive word mix
                const bool big = rng.below(2) == 0;
                for (uint32_t j = 0; j < 4; ++j) {
                    float m = std::ldexp(1.0f + 0.5f * std::fabs(rng.uni()), big ? e + 3 : e);
                    w[static_cast<size_t>(v) * D + d + j] = f2bf(neg ? -m : m);
                }
            }
        }
        for (uint32_t d = 0; d < D; ++d) x[d] = f2bf(std::ldexp(1.0f + std::fabs(rng.uni()) * 0.9f, 110 + static_cast<int>(rng.below(16))));
        uint32_t ref_t = 0;
        float    ref_l = ref_logit(w.data(), x.data(), D);
        for (uint32_t v = 1; v < V; ++v) {
            const float l = ref_logit(w.data() + static_cast<size_t>(v) * D, x.data(), D);
            if (l > ref_l) { ref_l = l; ref_t = v; }
        }
        Buf bw = alloc(dev, static_cast<uint64_t>(V) * D * 2);
        Buf bx = alloc(dev, static_cast<uint64_t>(D) * 2);
        Buf ot = alloc(dev, 4);
        Buf ol = alloc(dev, 4);
        std::memcpy(bw.host(), w.data(), w.size() * 2);
        std::memcpy(bx.host(), x.data(), x.size() * 2);
        HeadScreenState st;
        Status r = head_screen_build(dev, s, bw.view(), V, D, &st);
        if (r.ok()) r = qw4_head_screen_candidates(s, st, bw.view(), bx.view(), ot.view(), ol.view());
        if (r.ok()) r = s.synchronize();
        if (!r.ok()) { *why = "harness: " + r.message; return false; }
        uint32_t a = 0, b = 0;
        const float got_l = *ol.as<float>();
        std::memcpy(&a, &got_l, 4);
        std::memcpy(&b, &ref_l, 4);
        if (static_cast<uint32_t>(*ot.as<int32_t>()) != ref_t || a != b) {
            *why = "top-1 / logit mismatch: screen " + std::to_string(*ot.as<int32_t>()) + " vs exact " + std::to_string(ref_t);
            return false;
        }
        return true;
    };
    auto show = [](const OvIn& in) { return "V=" + std::to_string(in.V) + " D=" + std::to_string(in.D) + " seed=" + stator::prop::hex64(in.seed); };
    return stator::prop::check<OvIn>("HeadScreen top-1 exact under pass1 overflow (tiny w x huge x)", cfg, gen, prop, show);
}

// ---------------------------------------------------------------------------------------------------------------------
// Property 5: head_dim = 256 vectorized uint4 + 16-warp qw4_attn_decode_ctrl (dense + sparse QSA, FP64 oracle +
// R = 1..8 rows-exact bitwise parity, 0 recapture across replays).
// ---------------------------------------------------------------------------------------------------------------------
struct Vec256In {
    uint32_t heads      = 16;
    uint32_t hk         = 2;
    uint32_t budget_idx = 0;
    uint32_t budget     = 8;
    uint32_t pos0       = 0;
    uint32_t R          = 1;
    bool     sparse     = false;
    uint64_t seed       = 0;
};

bool prop_attn_vec256(CudaDevice& dev, const stator::prop::Config& cfg) {
    constexpr uint32_t kVecHd = 256u;
    constexpr uint32_t kVecPT = 64u;
    constexpr uint32_t kMaxT  = 1024u;
    constexpr uint32_t kPages = kMaxT / kVecPT;
    constexpr uint32_t kMaxH  = 16u;
    constexpr uint32_t kMaxHk = 2u;
    constexpr uint32_t kMaxB  = 512u;

    std::unique_ptr<CudaStream> sp;
    if (!CudaStream::create(dev, &sp).ok()) return false;
    CudaStream&          s = *sp;
    Qwen4CudaGraphRunner runner;
    if (!runner.init(dev).ok()) return false;

    const uint64_t kv_elems = uint64_t(kPages) * kVecPT * kMaxHk * kVecHd;
    Buf            q        = alloc(dev, uint64_t(kMaxR) * kMaxH * kVecHd * 2u);
    Buf            gate     = alloc(dev, uint64_t(kMaxR) * kMaxH * kVecHd * 2u);
    Buf            kpool    = alloc(dev, kv_elems * 2u);
    Buf            vpool    = alloc(dev, kv_elems * 2u);
    Buf            pt       = alloc(dev, uint64_t(kPages) * 4u);
    Buf            sel      = alloc(dev, uint64_t(kMaxR) * kMaxB * 4u);
    Buf            selc     = alloc(dev, uint64_t(kMaxR) * 4u);
    Buf            outR     = alloc(dev, uint64_t(kMaxR) * kMaxH * kVecHd * 2u);
    Buf            out1     = alloc(dev, uint64_t(kMaxR) * kMaxH * kVecHd * 2u);
    Buf            ctrl_buf = alloc(dev, sizeof(Qw4StepCtrl));

    std::set<uint32_t> distinct_keys;
    uint32_t           total_trials = 0;

    auto gen = [](stator::prop::Rng& rr) {
        Vec256In in;
        Rng      g(rr.next_u64());
        static const uint32_t kHeads[]  = {4u, 8u, 16u};
        static const uint32_t kHks[]    = {1u, 2u};
        static const uint32_t kBudget[] = {8u, 64u, 512u};
        in.heads                        = kHeads[g.below(3)];
        in.hk                           = kHks[g.below(2)];
        in.budget_idx                   = g.below(3);
        in.budget                       = kBudget[in.budget_idx];
        in.R                            = 1u + g.below(8);
        in.sparse                       = g.below(2) != 0u;
        const uint32_t max_pos          = kMaxT - in.R;
        if (in.sparse && g.below(3) != 0u) {
            const uint32_t thr = std::min(max_pos, in.budget * 4u + 16u);
            in.pos0            = thr + g.below(max_pos - thr + 1u);
        } else {
            in.pos0 = g.below(max_pos + 1u);
        }
        in.seed = rr.next_u64();
        return in;
    };

    auto prop = [&](const Vec256In& in, std::string* why) {
        Rng rng(in.seed);
        fill_bf16(q.as<uint16_t>(), uint64_t(in.R) * in.heads * kVecHd, rng, 0.8f);
        fill_bf16(gate.as<uint16_t>(), uint64_t(in.R) * in.heads * kVecHd, rng, 2.0f);
        const size_t used_kv = size_t(kPages) * kVecPT * in.hk * kVecHd;
        fill_bf16(kpool.as<uint16_t>(), used_kv, rng, 0.5f);
        fill_bf16(vpool.as<uint16_t>(), used_kv, rng, 0.8f);

        std::vector<int32_t> perm(kPages);
        for (uint32_t i = 0; i < kPages; ++i) perm[i] = static_cast<int32_t>(i);
        for (uint32_t i = kPages; i > 1; --i) std::swap(perm[i - 1], perm[rng.below(i)]);
        std::memcpy(pt.host(), perm.data(), perm.size() * 4u);

        int32_t*  selp  = sel.as<int32_t>();
        uint32_t* selcp = selc.as<uint32_t>();
        for (uint32_t r = 0; r < in.R; ++r) {
            const uint32_t t  = in.pos0 + r;
            const uint32_t cg = (t + 1u) / QW4_QSA_RATIO;
            const uint32_t ns = std::min(cg, in.budget);
            selcp[r]          = ns;
            std::vector<int32_t> grps(cg);
            for (uint32_t g = 0; g < cg; ++g) grps[g] = static_cast<int32_t>(g);
            for (uint32_t g = cg; g > 1; --g) std::swap(grps[g - 1], grps[rng.below(g)]);
            std::sort(grps.begin(), grps.begin() + ns);
            for (uint32_t i = 0; i < ns; ++i) selp[size_t(r) * in.budget + i] = grps[i];
        }
        std::memset(outR.host(), 0, static_cast<size_t>(outR.bytes));
        std::memset(out1.host(), 0, static_cast<size_t>(out1.bytes));

        auto make_args = [&](uint32_t r0, uint32_t rows, const BufferView& outv) {
            AttnArgs a{};
            const uint64_t row_elems = uint64_t(in.heads) * kVecHd;
            a.q             = q.view(uint64_t(r0) * row_elems * 2u, uint64_t(rows) * row_elems * 2u);
            a.gate          = gate.view(uint64_t(r0) * row_elems * 2u, uint64_t(rows) * row_elems * 2u);
            a.k_pool        = kpool.view();
            a.v_pool        = vpool.view();
            a.page_table    = pt.view();
            a.sel           = sel.view(uint64_t(r0) * in.budget * 4u, uint64_t(rows) * in.budget * 4u);
            a.sel_count     = selc.view(uint64_t(r0) * 4u, uint64_t(rows) * 4u);
            a.out           = outv;
            a.rows          = rows;
            a.pos0          = 0u;
            a.heads         = in.heads;
            a.hk            = in.hk;
            a.head_dim      = kVecHd;
            a.page_tokens   = kVecPT;
            a.q_row_stride  = static_cast<uint32_t>(row_elems);
            a.q_head_stride = kVecHd;
            a.g_row_stride  = static_cast<uint32_t>(row_elems);
            a.g_head_stride = kVecHd;
            a.o_row_stride  = static_cast<uint32_t>(row_elems);
            a.o_head_stride = kVecHd;
            a.sel_stride    = in.budget;
            return a;
        };

        Qw4StepCtrl ctrl = qw4_make_step_ctrl(in.pos0, in.R, in.budget);
        ctrl.sparse      = in.sparse ? 1u : 0u;
        ctrl.page_table  = reinterpret_cast<const int32_t*>(static_cast<uintptr_t>(pt.cb.dev_addr));
        ctrl.page_tokens = kVecPT;
        ctrl.max_pages   = kPages;
        // Encode capture-invariant geometry (R, heads, hk, budget_idx); sparse toggles via ctrl->sparse without recapture.
        const uint16_t geom_tag = static_cast<uint16_t>((in.heads << 4) | (in.hk << 2) | in.budget_idx);
        const GraphKey gkey     = Qwen4CudaGraphRunner::make_decode_key(static_cast<uint16_t>(in.R), geom_tag, 0u, 0u);
        distinct_keys.insert((uint32_t(in.R) << 16) | geom_tag);
        Status st = runner.run_step(s, gkey, ctrl, [&]() {
            return qw4_attn_decode_ctrl(s, runner.device_ctrl(), make_args(0u, in.R, outR.view()));
        });
        if (st.ok()) st = s.synchronize();
        if (!st.ok()) {
            *why = "graph step failed: " + st.message;
            return false;
        }
        ++total_trials;

        // 1-row calls for G0 R=1..8 rows-exact parity (bypassing graph cache to test every row directly).
        const auto* d_ctrl1 = reinterpret_cast<const Qw4StepCtrl*>(static_cast<uintptr_t>(ctrl_buf.cb.dev_addr));
        for (uint32_t r = 0; r < in.R; ++r) {
            Qw4StepCtrl c1 = ctrl;
            c1.pos0        = in.pos0 + r;
            c1.rows        = 1u;
            std::memcpy(ctrl_buf.host(), &c1, sizeof(c1));
            const uint64_t row_bytes = uint64_t(in.heads) * kVecHd * 2u;
            st = qw4_attn_decode_ctrl(s, d_ctrl1, make_args(r, 1u, out1.view(uint64_t(r) * row_bytes, row_bytes)));
            if (st.ok()) st = s.synchronize();
            if (!st.ok()) {
                *why = "1-row ctrl failed: " + st.message;
                return false;
            }
        }
        const size_t out_bytes = size_t(in.R) * in.heads * kVecHd * 2u;
        if (std::memcmp(outR.host(), out1.host(), out_bytes) != 0) {
            *why = "R-row vs 1-row bitwise mismatch in head_dim=256 qw4_attn_decode_ctrl";
            return false;
        }

        // Independent FP64 attention oracle.
        const uint16_t* qp   = q.as<const uint16_t>();
        const uint16_t* gp   = gate.as<const uint16_t>();
        const uint16_t* kp   = kpool.as<const uint16_t>();
        const uint16_t* vp   = vpool.as<const uint16_t>();
        const uint16_t* gotp = outR.as<const uint16_t>();
        const double    sc   = 1.0 / std::sqrt(double(kVecHd));
        double          max_abs = 0.0, num = 0.0, den = 0.0;
        const uint32_t  gqa = in.heads / in.hk;
        for (uint32_t r = 0; r < in.R; ++r) {
            const uint32_t t   = in.pos0 + r;
            const uint32_t cg  = (t + 1u) / QW4_QSA_RATIO;
            const uint32_t ns  = in.sparse ? selcp[r] : 0u;
            const uint32_t n4  = ns * QW4_QSA_RATIO;
            const uint32_t t0  = cg * QW4_QSA_RATIO;
            const uint32_t nvs = in.sparse ? (n4 + (t + 1u - t0)) : (t + 1u);
            for (uint32_t h = 0; h < in.heads; ++h) {
                const uint32_t kvh = h / gqa;
                std::vector<double> scores(nvs);
                double              mx = -1e300;
                for (uint32_t i = 0; i < nvs; ++i) {
                    const uint32_t pos = in.sparse
                                             ? ((i < n4) ? (uint32_t(selp[size_t(r) * in.budget + i / 4u]) * 4u + (i % 4u))
                                                         : (t0 + (i - n4)))
                                             : i;
                    const uint64_t pg  = uint64_t(uint32_t(perm[pos / kVecPT]));
                    const uint64_t sl  = uint64_t(pos % kVecPT);
                    const uint64_t ka  = ((pg * kVecPT + sl) * in.hk + kvh) * kVecHd;
                    double         dot = 0.0;
                    for (uint32_t d = 0; d < kVecHd; ++d) {
                        const uint64_t qi = (uint64_t(r) * in.heads + h) * kVecHd + d;
                        dot += double(bf2f(qp[qi])) * double(bf2f(kp[ka + d]));
                    }
                    scores[i] = dot * sc;
                    mx        = std::max(mx, scores[i]);
                }
                double sum_e = 0.0;
                std::vector<double> probs(nvs);
                for (uint32_t i = 0; i < nvs; ++i) {
                    probs[i] = std::exp(scores[i] - mx);
                    sum_e += probs[i];
                }
                for (uint32_t d = 0; d < kVecHd; ++d) {
                    double acc = 0.0;
                    for (uint32_t i = 0; i < nvs; ++i) {
                        const uint32_t pos = in.sparse
                                                 ? ((i < n4) ? (uint32_t(selp[size_t(r) * in.budget + i / 4u]) * 4u + (i % 4u))
                                                             : (t0 + (i - n4)))
                                                 : i;
                        const uint64_t pg = uint64_t(uint32_t(perm[pos / kVecPT]));
                        const uint64_t sl = uint64_t(pos % kVecPT);
                        const uint64_t va = ((pg * kVecPT + sl) * in.hk + kvh) * kVecHd;
                        acc += (probs[i] / sum_e) * double(bf2f(vp[va + d]));
                    }
                    const uint64_t oi  = (uint64_t(r) * in.heads + h) * kVecHd + d;
                    const double   gv  = 1.0 / (1.0 + std::exp(-double(bf2f(gp[oi]))));
                    const double   ref = acc * gv;
                    const double   got = double(bf2f(gotp[oi]));
                    max_abs            = std::max(max_abs, std::fabs(got - ref));
                    num += (got - ref) * (got - ref);
                    den += ref * ref;
                }
            }
        }
        const double rel_l2 = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
        if (max_abs > 1.5e-2 || rel_l2 > 6e-3) {
            *why = "head_dim=256 FP64 mismatch: max_abs=" + std::to_string(max_abs) +
                   " rel_l2=" + std::to_string(rel_l2);
            return false;
        }
        return true;
    };

    auto show = [](const Vec256In& in) {
        return "H=" + std::to_string(in.heads) + " Hk=" + std::to_string(in.hk) +
               " budget=" + std::to_string(in.budget) + " sparse=" + std::to_string(int(in.sparse)) +
               " pos0=" + std::to_string(in.pos0) + " R=" + std::to_string(in.R) +
               " seed=" + stator::prop::hex64(in.seed);
    };

    stator::prop::Config c5 = cfg;
    c5.trials               = std::min<uint32_t>(std::max<uint32_t>(cfg.trials / 2u, 16u), 64u);
    const bool ok           = stator::prop::check<Vec256In>(
        "head_dim=256 qw4_attn_decode_ctrl (16-warp uint4, dense+sparse QSA, R=1..8 parity)", c5, gen, prop, show);
    const bool caps_ok = (runner.graph_captures() == distinct_keys.size()) &&
                         (runner.graph_captures() + runner.graph_replays() == total_trials);
    std::printf("[prop] head_dim=256 attn_decode_ctrl: %u trials, %llu captures (%zu distinct keys), %llu replays -> %s\n",
                total_trials, static_cast<unsigned long long>(runner.graph_captures()), distinct_keys.size(),
                static_cast<unsigned long long>(runner.graph_replays()), caps_ok ? "0 recapture" : "RECAPTURE DETECTED");
    return ok && caps_ok;
}

// ---------------------------------------------------------------------------------------------------------------------
// Property 6: v0.9 Tier-1 capacity 4096 (single-row + batched B = 1, 4, 8), 0-bit exact vs the eager BF16 GEMV.
//
// Construction (all guarantees are exact, independent of quantisation details):
//   * p1 is non-zero only on EVEN d, p2 only on ODD d (|p| in [0.25, 1)), so p1 . p2 == 0 exactly;
//   * K1 rows == p1 and K2 rows == p2 (exact duplicates: identical approx, identical exact logit);
//   * nd1 / nd2 rows are p1 / p2 with ONE support element shrunk in magnitude => w_d x_d strictly smaller for
//     x = 2^s p (same sign), and FP32 fma / add rounding is monotone, so their exact logit is <= the plateau logit;
//   * bg rows are uniform in [-0.25, 0.25) (logits ~ ||p||^2 / 4 below the plateau even after the error bound).
// For x = 2^s p1: the approx argmax row r* is a P1 / D1 row with T = exact(r*) <= plateau logit <= ub(P1 row), so all
// K1 plateau rows are candidates: K1 <= tier1_cand_count <= K1 + nd1 <= 3464 (Tier 1 resolves, no fallback). For
// x = 2^s p2: tier1_cand_count >= K2 > 4096 => Tier 2 runs (FP8 cannot prune exact duplicates either, so the full
// exact fallback may resolve it; only the result's exactness is asserted there).
// ---------------------------------------------------------------------------------------------------------------------
static_assert(kMaxHeadScreenCandidates == 4096u, "v0.9 HeadScreen Tier-1 capacity");

struct T4In {
    uint32_t D = 128, K1 = 600, K2 = 4200, nd1 = 0, nd2 = 0, bg = 64;
    uint64_t seed = 0;
};

uint16_t mag_bf16(Rng& rng) { // +-[0.25, 1)
    const float m = 0.25f + 0.375f * (rng.uni() + 1.0f);
    return f2bf(rng.below(2) != 0u ? -m : m);
}

uint16_t shrink_bf16(uint16_t p, float delta) { // |result| < |p|, same sign (|p| >= 0.25 > delta)
    const float v = bf2f(p);
    return f2bf(v > 0.0f ? v - delta : v + delta);
}

void host_top1(const float* l, uint32_t V, uint32_t* tok, float* lg) {
    uint32_t t = 0;
    float    b = l[0];
    for (uint32_t v = 1; v < V; ++v) {
        if (l[v] > b) {
            b = l[v];
            t = v;
        }
    }
    *tok = t;
    *lg  = b;
}

bool same_f32_bits(float a, float b) {
    uint32_t ua = 0, ub = 0;
    std::memcpy(&ua, &a, 4);
    std::memcpy(&ub, &b, 4);
    return ua == ub;
}

bool prop_head_screen_tier1_4096(CudaDevice& dev, const stator::prop::Config& cfg) {
    std::unique_ptr<CudaStream> sp;
    if (!CudaStream::create(dev, &sp).ok()) return false;
    CudaStream&  s = *sp;
    Qwen4Kernels k;
    if (!k.init(dev).ok()) {
        std::printf("[prop] Qwen4Kernels::init failed\n");
        return false;
    }
    unsetenv("STATOR_NO_V02_HEAD_SCREEN");
    unsetenv("STATOR_NO_V08_NVFP4_HEAD_SCREEN");
    constexpr uint32_t kMaxB = 8u;
    uint32_t           n_tier1 = 0, n_tier2 = 0, min_c1 = UINT32_MAX, max_c1 = 0;

    auto gen = [](stator::prop::Rng& rr) {
        T4In in;
        Rng  g(rr.next_u64());
        static const uint32_t kD[] = {64, 96, 128, 256};
        in.D    = kD[g.below(4)];
        in.K1   = 600u + g.below(2801);  // 600 .. 3400
        in.K2   = 4200u + g.below(901);  // 4200 .. 5100 (> 4096)
        in.nd1  = g.below(65);           // 0 .. 64
        in.nd2  = g.below(65);
        in.bg   = 64u + g.below(513);
        in.seed = rr.next_u64();
        return in;
    };
    auto prop = [&](const T4In& in, std::string* why) {
        Rng            rng(in.seed);
        const uint32_t D = in.D;
        const uint32_t V = in.K1 + in.nd1 + in.K2 + in.nd2 + in.bg;
        std::vector<uint16_t> p1(D, 0), p2(D, 0);
        for (uint32_t d = 0; d < D; ++d) ((d & 1u) == 0u ? p1 : p2)[d] = mag_bf16(rng);

        // Row types: 0 = P1, 1 = D1, 2 = P2, 3 = D2, 4 = background; shuffled over the vocabulary.
        std::vector<uint8_t> type;
        type.reserve(V);
        type.insert(type.end(), in.K1, uint8_t(0));
        type.insert(type.end(), in.nd1, uint8_t(1));
        type.insert(type.end(), in.K2, uint8_t(2));
        type.insert(type.end(), in.nd2, uint8_t(3));
        type.insert(type.end(), in.bg, uint8_t(4));
        for (uint32_t i = V - 1u; i > 0u; --i) std::swap(type[i], type[rng.below(i + 1u)]);

        std::vector<uint16_t> w(static_cast<size_t>(V) * D);
        for (uint32_t v = 0; v < V; ++v) {
            uint16_t* row = w.data() + static_cast<size_t>(v) * D;
            switch (type[v]) {
                case 0: std::memcpy(row, p1.data(), D * 2u); break;
                case 2: std::memcpy(row, p2.data(), D * 2u); break;
                case 1:
                case 3: {
                    std::memcpy(row, (type[v] == 1 ? p1 : p2).data(), D * 2u);
                    const uint32_t d = 2u * rng.below(D / 2u) + (type[v] == 1 ? 0u : 1u); // on the support
                    row[d]           = shrink_bf16(row[d], 0.01f + 0.09f * std::fabs(rng.uni()));
                    break;
                }
                default:
                    for (uint32_t d = 0; d < D; ++d) row[d] = f2bf(0.25f * rng.uni());
                    break;
            }
        }

        Buf bw     = alloc(dev, static_cast<uint64_t>(V) * D * 2u);
        Buf bx     = alloc(dev, static_cast<uint64_t>(kMaxB) * D * 2u);
        Buf ot     = alloc(dev, 4);
        Buf ol     = alloc(dev, 4);
        Buf obt    = alloc(dev, static_cast<uint64_t>(kMaxB) * 4u);
        Buf logits = alloc(dev, static_cast<uint64_t>(kMaxB) * V * 4u);
        Buf ctrl   = alloc(dev, sizeof(Qw4BatchCtrl));
        std::memcpy(bw.host(), w.data(), w.size() * 2u);

        HeadScreenState st;
        Status          r = head_screen_build(dev, s, bw.view(), V, D, &st);
        if (r.ok()) r = head_screen_build_draft_nvfp4(dev, s, bw.view(), V, D, &st);
        if (!r.ok()) { *why = "harness build: " + r.message; return false; }

        // x for kind 1 (Tier-1 plateau p1) or kind 2 (> 4096 plateau p2), exact power-of-two scale 2^s.
        auto make_x = [&](uint32_t kind, uint16_t* dst) {
            const int                    sc = static_cast<int>(rng.below(7)) - 3;
            const std::vector<uint16_t>& p  = kind == 1u ? p1 : p2;
            for (uint32_t d = 0; d < D; ++d) dst[d] = f2bf(std::ldexp(bf2f(p[d]), sc));
        };
        auto eager = [&](uint32_t rows) -> Status {
            Bf16GemvArgs ga{};
            ga.x       = bx.view();
            ga.w       = bw.view();
            ga.y       = logits.view();
            ga.rows    = rows;
            ga.n       = V;
            ga.k       = D;
            ga.out_f32 = true;
            TRY_ST(k.bf16_gemv(s, ga));
            return s.synchronize();
        };
        auto check_slot = [&](const char* tag, uint32_t kind, uint32_t tok, float lg, const float* ref_logits,
                              const Qw4HeadScreenWork& wk) -> bool {
            uint32_t ref_t = 0;
            float    ref_l = 0.0f;
            host_top1(ref_logits, V, &ref_t, &ref_l);
            const std::string ctx = std::string(tag) + " kind=" + std::to_string(kind) + " tier1_cand=" +
                                    std::to_string(wk.tier1_cand_count) + " used_tier2=" +
                                    std::to_string(wk.used_tier2) + " used_fallback=" + std::to_string(wk.used_fallback);
            if (tok != ref_t || !same_f32_bits(lg, ref_l)) {
                *why = ctx + ": top-1 " + std::to_string(tok) + " vs eager " + std::to_string(ref_t) + " (logit bits " +
                       (same_f32_bits(lg, ref_l) ? "equal" : "differ") + ")";
                return false;
            }
            if (kind == 1u) {
                if (wk.used_tier2 != 0u || wk.used_fallback != 0u || wk.tier1_cand_count < in.K1 ||
                    wk.tier1_cand_count > 3500u || wk.tier1_cand_count > in.K1 + in.nd1) {
                    *why = ctx + ": expected Tier-1 resolution with K1=" + std::to_string(in.K1) + " .. K1+nd1=" +
                           std::to_string(in.K1 + in.nd1) + " candidates";
                    return false;
                }
                ++n_tier1;
                min_c1 = std::min(min_c1, wk.tier1_cand_count);
                max_c1 = std::max(max_c1, wk.tier1_cand_count);
            } else {
                if (wk.used_tier2 != 1u || wk.tier1_cand_count < in.K2 || wk.tier1_cand_count <= kMaxHeadScreenCandidates) {
                    *why = ctx + ": expected Tier-2 trigger with >= K2=" + std::to_string(in.K2) + " candidates";
                    return false;
                }
                ++n_tier2;
            }
            return true;
        };

        // Single-row pipeline: both kinds.
        for (uint32_t kind = 1u; kind <= 2u; ++kind) {
            make_x(kind, bx.as<uint16_t>());
            r = qw4_head_screen_candidates(s, st, bw.view(), bx.view(), ot.view(), ol.view());
            if (r.ok()) r = s.synchronize();
            Qw4HeadScreenWork wk{};
            if (r.ok()) r = head_screen_read_work(s, st, &wk);
            if (r.ok()) r = eager(1u);
            if (!r.ok()) { *why = "harness R=1: " + r.message; return false; }
            if (!check_slot("R=1", kind, static_cast<uint32_t>(*ot.as<int32_t>()), *ol.as<float>(),
                            logits.as<float>(), wk)) {
                return false;
            }
        }

        // Batched pipeline: (B = 1, kind 1), (B = 1, kind 2), B = 4, B = 8 (slot 0 kind 1, slot 1 kind 2, rest random).
        struct BCase { uint32_t B, kind0; };
        static const BCase kCases[] = {{1u, 1u}, {1u, 2u}, {4u, 1u}, {8u, 1u}};
        for (const BCase& bc : kCases) {
            uint32_t kinds[kMaxB] = {};
            for (uint32_t b = 0; b < bc.B; ++b) {
                kinds[b] = (b == 0u) ? bc.kind0 : (b == 1u ? 2u : 1u + rng.below(2));
                make_x(kinds[b], bx.as<uint16_t>() + static_cast<size_t>(b) * D);
            }
            std::memset(ctrl.host(), 0, sizeof(Qw4BatchCtrl));
            ctrl.as<Qw4BatchCtrl>()->active_count = bc.B;
            const Qw4BatchCtrl* d_ctrl = ctrl.view().dev_ptr<const Qw4BatchCtrl>();
            r = qw4_head_screen_batch(s, st, d_ctrl, bw.view(), bx.view(), bc.B, obt.view(0, uint64_t(bc.B) * 4u));
            if (r.ok()) r = s.synchronize();
            std::vector<Qw4HeadScreenWork> bwk(bc.B);
            const uint64_t                 wbytes = uint64_t(bc.B) * sizeof(Qw4HeadScreenWork);
            if (r.ok()) r = s.copy_d2h_async(bwk.data(), st.batch_work.view(0, wbytes), wbytes);
            if (r.ok()) r = s.synchronize();
            if (r.ok()) r = eager(bc.B);
            if (!r.ok()) { *why = "harness B=" + std::to_string(bc.B) + ": " + r.message; return false; }
            for (uint32_t b = 0; b < bc.B; ++b) {
                const std::string tag = "B=" + std::to_string(bc.B) + " slot " + std::to_string(b);
                if (!check_slot(tag.c_str(), kinds[b], static_cast<uint32_t>(obt.as<int32_t>()[b]),
                                bwk[b].out_logit, logits.as<float>() + static_cast<size_t>(b) * V, bwk[b])) {
                    return false;
                }
            }
        }
        return true;
    };
    auto show = [](const T4In& in) {
        return "D=" + std::to_string(in.D) + " K1=" + std::to_string(in.K1) + " K2=" + std::to_string(in.K2) +
               " nd1=" + std::to_string(in.nd1) + " nd2=" + std::to_string(in.nd2) + " bg=" + std::to_string(in.bg) +
               " seed=" + stator::prop::hex64(in.seed);
    };
    stator::prop::Config c6 = cfg;
    c6.trials               = std::min<uint32_t>(std::max<uint32_t>(cfg.trials / 25u, 4u), 12u);
    const bool ok           = stator::prop::check<T4In>(
        "HeadScreen Tier-1 4096: 600..3500 (Tier 1) / > 4096 (Tier 2) candidates, R=1 + B=1/4/8 == eager GEMV", c6,
        gen, prop, show);
    std::printf("[prop] HeadScreen Tier-1 4096: %u Tier-1 slots (candidates %u .. %u), %u Tier-2 slots\n", n_tier1,
                n_tier1 != 0u ? min_c1 : 0u, max_c1, n_tier2);
    return ok;
}

// ---------------------------------------------------------------------------------------------------------------------
// Property 7: v0.9 NVFP4 draft shortlist [0, N) U [V - 512, V).
// x = +-1; planted peak rows w = alpha * sign(x) (constant magnitude per row => NVFP4-exact up to the FP32 row scale,
// approx logit ~= alpha * D); background rows uniform in [-0.25, 0.25) (|logit| << 2 D). Peaks:
//   out  (alpha 4)  in [N, V - 512)  -- the global max, OUTSIDE the shortlist;
//   in   (alpha a)  in [0, N);  tail (alpha b) in [V - 512, V).
// ---------------------------------------------------------------------------------------------------------------------
static_assert(kDraftShortlistTailRows == 512u && kDraftShortlistDefault == 32768u, "v0.9 draft shortlist constants");
static_assert(248320u - kDraftShortlistTailRows <= 248044u, "shortlist tail covers Qwen4 special tokens [248044, 248320)");

struct SlIn {
    uint32_t V = 1100, D = 64, N = 1, mode = 0, a_in = 0, a_tail = 0;
    uint64_t seed = 0;
};

bool prop_draft_shortlist(CudaDevice& dev, const stator::prop::Config& cfg) {
    std::unique_ptr<CudaStream> sp;
    if (!CudaStream::create(dev, &sp).ok()) return false;
    CudaStream& s = *sp;
    static const float kAlpha[] = {2.0f, 2.5f, 3.0f, 3.5f};

    auto gen = [](stator::prop::Rng& rr) {
        SlIn in;
        Rng  g(rr.next_u64());
        static const uint32_t kD[] = {32, 64, 128, 256};
        in.D    = kD[g.below(4)];
        in.V    = 1100u + g.below(4000);
        in.mode = g.below(4); // 0 distinct peaks, 1 in/tail exact tie, 2 N + 512 >= V (full vocab), 3 tail peak only
        if (in.mode == 2u) {
            in.N = in.V - kDraftShortlistTailRows + g.below(600); // >= V - 512: degrades to the full vocabulary
        } else {
            const uint32_t span = in.V - kDraftShortlistTailRows - 1u; // N in [1, V - 513]
            in.N = (g.below(4) == 0u) ? 1u + g.below(4) : 1u + g.below(span);
        }
        in.a_in   = g.below(4);
        in.a_tail = (in.mode == 1u) ? in.a_in : (in.a_in + 1u + g.below(3)) % 4u;
        in.seed   = rr.next_u64();
        return in;
    };
    auto prop = [&](const SlIn& in, std::string* why) {
        Rng                   rng(in.seed);
        const uint32_t        V = in.V, D = in.D, N = in.N;
        std::vector<uint16_t> x(D), w(static_cast<size_t>(V) * D);
        std::vector<uint8_t>  neg(D);
        for (uint32_t d = 0; d < D; ++d) {
            neg[d] = static_cast<uint8_t>(rng.below(2));
            x[d]   = neg[d] != 0u ? uint16_t(0xBF80u) : uint16_t(0x3F80u); // -1.0 / +1.0
        }
        for (auto& e : w) e = f2bf(0.25f * rng.uni());
        auto plant = [&](uint32_t row, float a) {
            for (uint32_t d = 0; d < D; ++d) w[static_cast<size_t>(row) * D + d] = f2bf(neg[d] != 0u ? -a : a);
        };
        const uint32_t tail0 = V - kDraftShortlistTailRows;
        uint32_t       want_sl = 0, want_full = 0;
        if (in.mode == 2u) {
            const uint32_t g_row = rng.below(V);
            plant(g_row, 4.0f);
            want_sl = want_full = g_row;
        } else {
            const uint32_t in_row   = (rng.below(4) == 0u) ? N - 1u : rng.below(N);
            const uint32_t out_sel  = rng.below(4);
            const uint32_t out_row  = out_sel == 0u ? N : (out_sel == 1u ? tail0 - 1u : N + rng.below(tail0 - N));
            const uint32_t tail_sel = rng.below(4);
            const uint32_t tail_row = tail_sel == 0u ? tail0 : (tail_sel == 1u ? V - 1u : tail0 + rng.below(512));
            plant(out_row, 4.0f);
            plant(tail_row, kAlpha[in.a_tail]);
            if (in.mode == 3u) {
                want_sl = tail_row;
            } else {
                plant(in_row, kAlpha[in.a_in]);
                // Exact tie (mode 1): identical rows => identical approx logits => lowest REAL id (in_row < tail0).
                want_sl = (kAlpha[in.a_in] >= kAlpha[in.a_tail]) ? in_row : tail_row;
            }
            want_full = out_row;
        }

        Buf bw = alloc(dev, static_cast<uint64_t>(V) * D * 2u);
        Buf bx = alloc(dev, static_cast<uint64_t>(D) * 2u);
        Buf ot = alloc(dev, 4);
        std::memcpy(bw.host(), w.data(), w.size() * 2u);
        std::memcpy(bx.host(), x.data(), x.size() * 2u);
        HeadScreenState st;
        Status          r = head_screen_build_draft_nvfp4(dev, s, bw.view(), V, D, &st);
        if (!r.ok()) { *why = "harness build: " + r.message; return false; }

        *ot.as<int32_t>() = -7;
        r = qw4_head_screen_draft_nvfp4(s, st, bx.view(), ot.view(), N);
        if (r.ok()) r = s.synchronize();
        if (!r.ok()) { *why = "harness shortlist: " + r.message; return false; }
        const int32_t got_sl = *ot.as<int32_t>();

        *ot.as<int32_t>() = -7;
        r = qw4_head_screen_draft_nvfp4(s, st, bx.view(), ot.view()); // default shortlist_n = 0: full vocabulary
        if (r.ok()) r = s.synchronize();
        if (!r.ok()) { *why = "harness full: " + r.message; return false; }
        const int32_t got_full = *ot.as<int32_t>();

        if (got_sl != static_cast<int32_t>(want_sl)) {
            *why = "shortlist N=" + std::to_string(N) + ": got " + std::to_string(got_sl) + " want " + std::to_string(want_sl);
            return false;
        }
        if (got_full != static_cast<int32_t>(want_full)) {
            *why = "full vocab (N=0): got " + std::to_string(got_full) + " want " + std::to_string(want_full);
            return false;
        }
        return true;
    };
    auto show = [](const SlIn& in) {
        return "V=" + std::to_string(in.V) + " D=" + std::to_string(in.D) + " N=" + std::to_string(in.N) + " mode=" +
               std::to_string(in.mode) + " a_in=" + std::to_string(in.a_in) + " a_tail=" + std::to_string(in.a_tail) +
               " seed=" + stator::prop::hex64(in.seed);
    };
    stator::prop::Config c7 = cfg;
    c7.trials               = std::min<uint32_t>(std::max<uint32_t>(cfg.trials / 4u, 16u), 48u);
    return stator::prop::check<SlIn>("NVFP4 draft shortlist argmax over [0, N) U [V - 512, V) (N = 0: full vocab)", c7,
                                     gen, prop, show);
}

// ---------------------------------------------------------------------------------------------------------------------
// Property 8 (host only): draft_shortlist_enabled() / draft_shortlist_size() env parsing (re-read on every call).
// ---------------------------------------------------------------------------------------------------------------------
bool prop_draft_shortlist_env() {
    struct Case {
        const char* no_flag; // STATOR_NO_V09_DRAFT_SHORTLIST (nullptr = unset)
        const char* n;       // STATOR_QWEN4_DRAFT_SHORTLIST_N (nullptr = unset)
        bool        enabled;
        uint32_t    want;
    };
    static const Case kCases[] = {
        {nullptr, nullptr, true, kDraftShortlistDefault},
        {nullptr, "", true, kDraftShortlistDefault},
        {nullptr, "0", true, 0u},
        {nullptr, "1", true, 1u},
        {nullptr, "1024", true, 1024u},
        {nullptr, "00042", true, 42u},
        {nullptr, "248320", true, 248320u},
        {nullptr, "-5", true, kDraftShortlistDefault},
        {nullptr, "+5", true, kDraftShortlistDefault},
        {nullptr, " 5", true, kDraftShortlistDefault},
        {nullptr, "5 ", true, kDraftShortlistDefault},
        {nullptr, "12abc", true, kDraftShortlistDefault},
        {nullptr, "0x10", true, kDraftShortlistDefault},
        {nullptr, "16777216", true, kDraftShortlistMaxN},
        {nullptr, "16777217", true, kDraftShortlistMaxN},
        {nullptr, "99999999999999999999999999999", true, kDraftShortlistMaxN},
        {"0", "4096", true, 4096u},     // "0" == unset for STATOR_NO_* flags
        {"", "4096", true, 4096u},      // empty == unset
        {"1", "4096", false, 0u},       // rollback wins: full vocabulary
        {"1", nullptr, false, 0u},
        {"yes", "0", false, 0u},
    };
    bool ok = true;
    for (const Case& c : kCases) {
        if (c.no_flag != nullptr) setenv("STATOR_NO_V09_DRAFT_SHORTLIST", c.no_flag, 1);
        else unsetenv("STATOR_NO_V09_DRAFT_SHORTLIST");
        if (c.n != nullptr) setenv("STATOR_QWEN4_DRAFT_SHORTLIST_N", c.n, 1);
        else unsetenv("STATOR_QWEN4_DRAFT_SHORTLIST_N");
        const bool     en = draft_shortlist_enabled();
        const uint32_t n  = draft_shortlist_size();
        if (en != c.enabled || n != c.want) {
            std::printf("  FAIL draft shortlist env: NO=%s N=%s -> enabled=%d size=%u (want enabled=%d size=%u)\n",
                        c.no_flag != nullptr ? c.no_flag : "(unset)", c.n != nullptr ? c.n : "(unset)", en ? 1 : 0, n,
                        c.enabled ? 1 : 0, c.want);
            ok = false;
        }
    }
    unsetenv("STATOR_NO_V09_DRAFT_SHORTLIST");
    unsetenv("STATOR_QWEN4_DRAFT_SHORTLIST_N");
    std::printf("[prop] draft_shortlist_enabled() / draft_shortlist_size() env parsing: %zu cases -> %s\n",
                sizeof(kCases) / sizeof(kCases[0]), ok ? "PASS" : "FAIL");
    return ok;
}

bool prop_l2_persistence_reset(CudaDevice& dev, const stator::prop::Config& cfg) {
    std::unique_ptr<CudaStream> stream;
    if (!CudaStream::create(dev, &stream).ok() || stream == nullptr) {
        std::printf("[prop] L2 persistence reset: FAIL (CudaStream::create)\n");
        return false;
    }
    int max_persist = 0;
    (void)cudaDeviceGetAttribute(&max_persist, cudaDevAttrMaxPersistingL2CacheSize, dev.caps().device_id);
    if (max_persist <= 0) {
        (void)cudaGetLastError();
        std::printf("[prop] L2 persistence reset: SKIP (no persisting L2 support)\n");
        return true;
    }
    CudaBuffer buf;
    if (!dev.alloc_device(4ULL * 1024 * 1024, 256, &buf).ok()) {
        std::printf("[prop] L2 persistence reset: FAIL (alloc_device)\n");
        return false;
    }
    static const uint64_t kSizes[] = {0ULL, 65536ULL, 1ULL << 20, 18ULL << 20, 64ULL << 20, 1ULL << 40};
    Rng rng(cfg.seed ^ 0x4C325245534554ULL);
    const uint32_t trials = std::max<uint32_t>(16u, std::min<uint32_t>(cfg.trials, 64u));
    bool ok = true;
    for (uint32_t t = 0; t < trials && ok; ++t) {
        const uint64_t req_bytes = (t < 6u) ? kSizes[t] : ((1ULL + rng.below(256u)) << 16);
        uint64_t       applied   = 999u;
        const Status   cs        = configure_l2_persistence(dev, *stream, buf.view().dev_ptr<void>(), req_bytes, &applied);
        const Status   rs        = reset_l2_persistence(*stream);
        size_t         lim       = 12345u;
        const cudaError_t ge     = cudaDeviceGetLimit(&lim, cudaLimitPersistingL2CacheSize);
        if (!cs.ok() || !rs.ok() || ge != cudaSuccess || lim != 0u) {
            std::printf("  FAIL L2 reset trial=%u req=%llu cs=%d rs=%d ge=%d lim=%zu\n", t,
                        static_cast<unsigned long long>(req_bytes), cs.ok() ? 1 : 0, rs.ok() ? 1 : 0,
                        static_cast<int>(ge), lim);
            (void)cudaGetLastError();
            ok = false;
        }
    }
    std::printf("[prop] L2 persistence reset (cudaLimitPersistingL2CacheSize == 0 after reset): %u trials -> %s\n",
                trials, ok ? "PASS" : "FAIL");
    return ok;
}

bool prop_batch_allow_graphs_flag(CudaDevice& dev, const stator::prop::Config& cfg) {
    std::unique_ptr<CudaStream> stream;
    if (!CudaStream::create(dev, &stream).ok() || !stream) {
        std::printf("[prop] batch allow_graphs flag: FAIL (CudaStream::create)\n");
        return false;
    }
    Qwen4BatchDecodeRunner runner;
    if (!runner.init(dev).ok()) {
        std::printf("[prop] batch allow_graphs flag: FAIL (runner.init)\n");
        return false;
    }
    CudaBuffer scratch;
    if (!dev.alloc_device(256, 256, &scratch).ok()) {
        std::printf("[prop] batch allow_graphs flag: FAIL (alloc_device)\n");
        return false;
    }
    Rng            rng(cfg.seed ^ 0x4E4F4752415048ULL);
    const uint32_t trials = std::max<uint32_t>(24u, std::min<uint32_t>(cfg.trials, 64u));
    const uint32_t buckets[] = {1u, 2u, 4u, 8u, 16u};
    bool           ok = true;
    unsetenv("STATOR_NO_V03_BATCH_DECODE");
    unsetenv("STATOR_NO_V02_GRAPHS");

    uint64_t expected_captures = 0;
    uint64_t expected_replays  = 0;
    uint64_t expected_eager    = 0;
    uint32_t seen_mask         = 0; // bit per bucket index that has been captured

    for (uint32_t t = 0; t < trials && ok; ++t) {
        const uint32_t bi           = static_cast<uint32_t>(rng.below(5u));
        const uint32_t bucket       = buckets[bi];
        const bool     allow_graphs = (t == 0u) ? false : ((t == 1u) ? true : (rng.below(2u) != 0u));
        const bool     env_off      = (t < 2u) ? false : (rng.below(4u) == 0u);
        if (env_off) {
            setenv("STATOR_NO_V02_GRAPHS", "1", 1);
        } else {
            unsetenv("STATOR_NO_V02_GRAPHS");
        }
        Qw4BatchCtrl c{};
        c.active_count    = 1u + static_cast<uint32_t>(rng.below(bucket));
        c.num_full_layers = 1u;
        const GraphKey key = Qwen4BatchDecodeRunner::make_key(c.active_count, 0u, 0u);
        uint32_t       rec = 0;
        const Status   st  = runner.run_step(
            *stream, key, c,
            [&]() {
                ++rec;
                return stream->memset_async(scratch.view(0, 16), 0, 16);
            },
            {}, allow_graphs);
        if (!st.ok()) {
            std::printf("  FAIL batch allow_graphs trial=%u st=%s\n", t, st.message.c_str());
            ok = false;
            break;
        }
        const uint32_t bbit = 1u << static_cast<uint32_t>(key.batch_bucket);
        if (!allow_graphs || env_off) {
            ++expected_eager;
            if (rec != 1u) ok = false;
        } else if ((seen_mask & bbit) != 0u) {
            ++expected_replays;
            if (rec != 0u) ok = false;
        } else {
            seen_mask |= bbit;
            ++expected_captures;
            if (rec != 1u) ok = false;
        }
        if (runner.graph_captures() != expected_captures || runner.graph_replays() != expected_replays ||
            runner.eager_steps() != expected_eager) {
            std::printf("  FAIL batch allow_graphs trial=%u allow=%d env_off=%d cap=%llu/%llu rep=%llu/%llu eag=%llu/%llu\n",
                        t, int(allow_graphs), int(env_off),
                        static_cast<unsigned long long>(runner.graph_captures()),
                        static_cast<unsigned long long>(expected_captures),
                        static_cast<unsigned long long>(runner.graph_replays()),
                        static_cast<unsigned long long>(expected_replays),
                        static_cast<unsigned long long>(runner.eager_steps()),
                        static_cast<unsigned long long>(expected_eager));
            ok = false;
        }
    }
    unsetenv("STATOR_NO_V02_GRAPHS");
    (void)stream->synchronize();
    std::printf("[prop] batch allow_graphs (--no-cuda-graphs) property: %u trials -> %s\n", trials, ok ? "PASS" : "FAIL");
    return ok;
}

} // namespace

int main(int argc, char** argv) {
    const stator::prop::Config cfg = stator::prop::config_from_args(argc, argv, 200);
    stator::prop::print_banner("prop_qwen4_cuda_graph", cfg);

    // Host-only property first: runs (and can fail) even without a GPU.
    const bool env_ok = prop_draft_shortlist_env();

    int               n_dev = 0;
    const cudaError_t pe    = cudaGetDeviceCount(&n_dev);
    if (pe != cudaSuccess || n_dev == 0) {
        std::printf("\nSKIP: no CUDA device (%s, %d devices)\n", pe != cudaSuccess ? cudaGetErrorString(pe) : "cudaSuccess", n_dev);
        (void)cudaGetLastError();
        return env_ok ? 77 : 1;
    }
    std::unique_ptr<CudaDevice> dev;
    const Status                st = CudaDevice::create(&dev, 0);
    if (!st.ok() || dev == nullptr) {
        std::printf("\nSKIP: CudaDevice::create failed (%s)\n", st.message.c_str());
        (void)cudaGetLastError();
        return env_ok ? 77 : 1;
    }
    bool ok = env_ok;
    ok = prop_graph_vs_eager(*dev, cfg) && ok;
    ok = prop_head_screen(*dev, cfg) && ok;
    ok = prop_head_screen_overflow(*dev, cfg) && ok;
    ok = prop_ple_history(*dev, cfg) && ok;
    ok = prop_attn_vec256(*dev, cfg) && ok;
    ok = prop_head_screen_tier1_4096(*dev, cfg) && ok;
    ok = prop_draft_shortlist(*dev, cfg) && ok;
    ok = prop_l2_persistence_reset(*dev, cfg) && ok;
    ok = prop_batch_allow_graphs_flag(*dev, cfg) && ok;
    std::printf("\n%s\n", ok ? "ALL PROPERTIES PASS" : "PROPERTY FAILURES");
    return ok ? 0 : 1;
}
