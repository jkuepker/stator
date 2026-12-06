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
//
// Exit code: 0 = all pass, 1 = failure, 77 = no CUDA device.

#include "prop_runner.hpp"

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

} // namespace

int main(int argc, char** argv) {
    const stator::prop::Config cfg = stator::prop::config_from_args(argc, argv, 200);
    stator::prop::print_banner("prop_qwen4_cuda_graph", cfg);

    int               n_dev = 0;
    const cudaError_t pe    = cudaGetDeviceCount(&n_dev);
    if (pe != cudaSuccess || n_dev == 0) {
        std::printf("\nSKIP: no CUDA device (%s, %d devices)\n", pe != cudaSuccess ? cudaGetErrorString(pe) : "cudaSuccess", n_dev);
        (void)cudaGetLastError();
        return 77;
    }
    std::unique_ptr<CudaDevice> dev;
    const Status                st = CudaDevice::create(&dev, 0);
    if (!st.ok() || dev == nullptr) {
        std::printf("\nSKIP: CudaDevice::create failed (%s)\n", st.message.c_str());
        (void)cudaGetLastError();
        return 77;
    }
    bool ok = true;
    ok = prop_graph_vs_eager(*dev, cfg) && ok;
    ok = prop_head_screen(*dev, cfg) && ok;
    ok = prop_head_screen_overflow(*dev, cfg) && ok;
    ok = prop_ple_history(*dev, cfg) && ok;
    std::printf("\n%s\n", ok ? "ALL PROPERTIES PASS" : "PROPERTY FAILURES");
    return ok ? 0 : 1;
}
