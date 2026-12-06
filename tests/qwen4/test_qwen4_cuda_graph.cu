// tests/qwen4/test_qwen4_cuda_graph.cu -- Phase 2 (v0.2.0) unit tests: Qw4StepCtrl, Qwen4CudaGraphRunner,
// L2 persistence, the `_ctrl` kernels (graph-captured, replayed across pos0 / sparse regimes, 0-bit diff against the
// eager Qwen4Kernels launches) and the FP8 HeadScreen (exact greedy parity, candidate bound, graph capture).
//
// Harness: every buffer is cudaMallocManaged (host_ptr coherent) and the stream is synchronised before the host
// touches a buffer. Each Pipe fixture owns its own CudaStream, so cached graphs never outlive the buffers they captured.
//
// Usage: test_qwen4_cuda_graph        Exit code: 0 = all pass, 1 = failure, 77 = no CUDA device.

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
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

using namespace stator;
using namespace stator::qwen4;

namespace {

int g_checks   = 0;
int g_failures = 0;

bool check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) ++g_failures;
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    return ok;
}

bool check_ok(const Status& st, const std::string& what) {
    return check(st.ok(), st.ok() ? what : what + " -> " + st.message);
}

#define TRY_ST(expr)                        \
    do {                                    \
        const ::stator::Status _s = (expr); \
        if (!_s.ok()) return _s;            \
    } while (0)

// ---------------------------------------------------------------------------------------------------------------------
// Host helpers
// ---------------------------------------------------------------------------------------------------------------------
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z          = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z          = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    uint32_t below(uint32_t n) { return n == 0 ? 0u : static_cast<uint32_t>(next() % n); }
    float    uni() { return static_cast<float>(next() >> 40) * (1.0f / 16777216.0f) * 2.0f - 1.0f; } // [-1, 1)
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
// Pipe: one full decode / verify attention-side pipeline on two copies of the state (E = eager, G = graph).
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
        // permuted page table (shared by both states)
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

    // ---- Args builders shared by the eager and the ctrl paths (identical configuration) ----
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

    // Graph-side recording: reads ONLY ctrl fields on the device (pos0 / sparse / rows / accepted passed as 0).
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

    // One trial: identical master + inputs in both states; eager vs graph; per-kernel bitwise comparison.
    // `fails` accumulates failing kernel names. Returns false on harness (non-parity) errors.
    bool trial(Rng& rng, uint32_t pos0, uint32_t R, uint8_t key_flags, std::set<std::string>* fails, std::string* err) {
        load_master(E);
        load_master(G);
        std::vector<uint16_t> t(kMaxR * kHq * kHd);
        auto both = [&](Buf State::*m, size_t n_elems, float scale) {
            t.assign(std::max<size_t>(n_elems, 1), 0);
            fill_bf16(t.data(), n_elems, rng, scale);
            std::memcpy((E.*m).host(), t.data(), n_elems * 2);
            std::memcpy((G.*m).host(), t.data(), n_elems * 2);
        };
        t.resize(kMaxR * kIH * kQD);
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
        if (!st.ok()) { *err = "eager: " + st.message; return false; }

        Qw4StepCtrl ctrl = qw4_make_step_ctrl(pos0, R, budget);
        ctrl.page_table  = G.pt.cb.dev_addr ? reinterpret_cast<const int32_t*>(static_cast<uintptr_t>(G.pt.cb.dev_addr)) : nullptr;
        ctrl.token_ids   = reinterpret_cast<const int32_t*>(static_cast<uintptr_t>(G.ids.cb.dev_addr));
        ctrl.ple_ctx0    = c0;
        ctrl.ple_ctx1    = c1;
        ctrl.page_tokens = kPT;
        ctrl.max_pages   = pages;
        const GraphKey key = Qwen4CudaGraphRunner::make_decode_key(static_cast<uint16_t>(R), 1, 0, key_flags);
        graph_rows.insert(R);
        st = runner.run_step(*stream, key, ctrl, [this, R]() { return record_graph(G, runner.device_ctrl(), R); });
        if (st.ok()) st = stream->synchronize();
        if (!st.ok()) { *err = "graph: " + st.message; return false; }

        auto cmp = [&](const char* name, bool ok) { if (!ok) fails->insert(name); };
        cmp("rope64_ctrl", same_bytes(E.q, G.q) && same_bytes(E.kn, G.kn) && same_bytes(E.qi, G.qi));
        cmp("kv_append_ctrl", same_bytes(E.kpool, G.kpool) && same_bytes(E.vpool, G.vpool));
        cmp("qsa_compress_ctrl", same_bytes(E.pool, G.pool));
        cmp("qsa_tail_commit_ctrl", same_bytes(E.tail, G.tail));
        cmp("qsa_score_ctrl", same_bytes(E.scores, G.scores));
        cmp("qsa_topk_ctrl", same_bytes(E.sel, G.sel) && same_bytes(E.selc, G.selc));
        cmp("attn_decode_ctrl", same_bytes(E.out, G.out));
        cmp("ple_ids_ctrl", same_bytes(E.rowids, G.rowids));
        return true;
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// 1. Ctrl layout + runner lifecycle + env rollback
// ---------------------------------------------------------------------------------------------------------------------
void test_ctrl_and_runner(CudaDevice& dev) {
    std::printf("\n[ctrl + runner]\n");
    check(sizeof(Qw4StepCtrl) == 128 && alignof(Qw4StepCtrl) == 64, "Qw4StepCtrl is 128 B, 64 B aligned");
    check(offsetof(Qw4StepCtrl, pos0) == 0 && offsetof(Qw4StepCtrl, rows) == 4 && offsetof(Qw4StepCtrl, sparse) == 8,
          "Qw4StepCtrl leading field offsets");
    check(!qw4_step_is_sparse(2047, 1) && !qw4_step_is_sparse(2043, 8) && qw4_step_is_sparse(2044, 8) && qw4_step_is_sparse(2051, 1),
          "sparse regime flips at (pos0 + rows) / 4 > 512 (pos0 + rows >= 2052)");

    unsetenv("STATOR_NO_V02_GRAPHS");
    unsetenv("STATOR_NO_V02_HEAD_SCREEN");
    check(Qwen4CudaGraphRunner::graphs_enabled() && Qwen4CudaGraphRunner::head_screen_enabled(), "env unset => graphs and head screen enabled");
    setenv("STATOR_NO_V02_GRAPHS", "0", 1);
    check(Qwen4CudaGraphRunner::graphs_enabled(), "STATOR_NO_V02_GRAPHS=0 => still enabled");
    setenv("STATOR_NO_V02_GRAPHS", "1", 1);
    check(!Qwen4CudaGraphRunner::graphs_enabled(), "STATOR_NO_V02_GRAPHS=1 => disabled");
    setenv("STATOR_NO_V02_HEAD_SCREEN", "1", 1);
    check(!Qwen4CudaGraphRunner::head_screen_enabled() && !head_screen_enabled(), "STATOR_NO_V02_HEAD_SCREEN=1 => disabled");
    setenv("STATOR_NO_V02_HEAD_SCREEN", "", 1);
    check(Qwen4CudaGraphRunner::head_screen_enabled(), "STATOR_NO_V02_HEAD_SCREEN='' => enabled");
    unsetenv("STATOR_NO_V02_HEAD_SCREEN");

    std::unique_ptr<CudaStream> stream;
    check_ok(CudaStream::create(dev, &stream), "CudaStream::create");
    Qwen4CudaGraphRunner runner;
    check(!runner.update_ctrl_async(*stream, Qw4StepCtrl{}).ok(), "update_ctrl_async before init is rejected");
    check_ok(runner.init(dev), "runner.init");
    check(runner.device_ctrl() != nullptr && (reinterpret_cast<uintptr_t>(runner.device_ctrl()) % 64) == 0 && runner.ctrl_view().valid(),
          "device ctrl block is valid and 64 B aligned");
    Qw4StepCtrl bad = qw4_make_step_ctrl(0, 1);
    bad.rows        = 9;
    check(!runner.update_ctrl_async(*stream, bad).ok(), "ctrl.rows > 8 is rejected");

    // Eager rollback: STATOR_NO_V02_GRAPHS=1 -> eager_steps counts, no capture.
    const GraphKey ekey = Qwen4CudaGraphRunner::make_decode_key(1, 1, 0, 11);
    int            calls = 0;
    setenv("STATOR_NO_V02_GRAPHS", "1", 1);
    for (uint32_t i = 0; i < 5; ++i) {
        check_ok(runner.run_step(*stream, ekey, qw4_make_step_ctrl(i, 1), [&]() { ++calls; return Status::Ok(); }), "run_step (graphs disabled)");
    }
    unsetenv("STATOR_NO_V02_GRAPHS");
    check(runner.eager_steps() == 5 && runner.graph_captures() == 0 && runner.graph_replays() == 0 && calls == 5,
          "STATOR_NO_V02_GRAPHS=1: 5 eager steps, 0 captures, 0 replays");
    check_ok(stream->synchronize(), "sync");

    // Ctrl H2D readback: device ctrl matches what update_ctrl_async wrote.
    Qw4StepCtrl probe = qw4_make_step_ctrl(1234, 5);
    probe.step_idx    = 77;
    check_ok(runner.update_ctrl_async(*stream, probe), "update_ctrl_async");
    Qw4StepCtrl back{};
    check_ok(stream->copy_d2h_async(&back, runner.ctrl_view(), sizeof(Qw4StepCtrl)), "copy ctrl back");
    check_ok(stream->synchronize(), "sync");
    check(std::memcmp(&back, &probe, sizeof(Qw4StepCtrl)) == 0, "device ctrl == host ctrl (bitwise)");
}

// ---------------------------------------------------------------------------------------------------------------------
// 2. L2 persistence
// ---------------------------------------------------------------------------------------------------------------------
void test_l2(CudaDevice& dev) {
    std::printf("\n[L2 persistence]\n");
    std::unique_ptr<CudaStream> stream;
    check_ok(CudaStream::create(dev, &stream), "CudaStream::create");
    uint64_t applied = 123;
    check_ok(configure_l2_persistence(dev, *stream, nullptr, 0, &applied), "nullptr / 0 bytes is a no-op");
    check(applied == 0, "no-op applies 0 bytes");
    CudaBuffer buf;
    check_ok(dev.alloc_device(1u << 20, 256, &buf), "alloc 1 MiB");
    check_ok(configure_l2_persistence(*stream, buf.view().dev_ptr<void>(), 0, &applied), "zero bytes (stream overload)");
    check(applied == 0, "zero bytes applies 0");
    check_ok(configure_l2_persistence(dev, *stream, buf.view().dev_ptr<void>(), 1u << 20, &applied), "1 MiB window");
    check(applied <= (1u << 20), "applied bytes <= requested");
    check_ok(configure_l2_persistence(*stream, buf.view().dev_ptr<void>(), 1ULL << 40, &applied), "oversized (1 TiB) request clamps gracefully");
    check(applied <= (1ULL << 40), "oversized: applied is clamped to the device window");
    check_ok(stream->synchronize(), "stream usable with a window set");
    check_ok(reset_l2_persistence(*stream), "reset_l2_persistence");
    check_ok(stream->synchronize(), "stream usable after reset");
}

// ---------------------------------------------------------------------------------------------------------------------
// 3. _ctrl kernel parity (graph-captured, replayed across pos0, 0-bit diff vs eager)
// ---------------------------------------------------------------------------------------------------------------------
void run_parity(CudaDevice& dev, const char* label, uint32_t budget, uint32_t max_tokens, const std::vector<uint32_t>& pos_list,
                const std::vector<uint32_t>& row_list, uint8_t key_flags, uint64_t seed) {
    std::printf("\n[%s] budget_groups=%u max_tokens=%u\n", label, budget, max_tokens);
    Pipe                  P(dev, budget, max_tokens, seed);
    Rng                   rng(seed ^ 0xABCDEFULL);
    std::set<std::string> fails;
    std::string           err;
    uint32_t              trials = 0, sparse_trials = 0;
    bool                  harness_ok = true;
    for (uint32_t R : row_list) {
        for (uint32_t pos0 : pos_list) {
            if (pos0 + R > max_tokens) continue;
            if (!P.trial(rng, pos0, R, key_flags, &fails, &err)) { harness_ok = false; break; }
            ++trials;
            if (qw4_step_is_sparse(pos0, R, budget)) ++sparse_trials;
        }
        if (!harness_ok) break;
    }
    check(harness_ok, std::string(label) + ": all trials ran" + (harness_ok ? "" : " (" + err + ")"));
    for (const char* name : {"rope64_ctrl", "kv_append_ctrl", "qsa_compress_ctrl", "qsa_tail_commit_ctrl", "qsa_score_ctrl",
                              "qsa_topk_ctrl", "attn_decode_ctrl", "ple_ids_ctrl"}) {
        check(fails.count(name) == 0, std::string(label) + ": " + name + " == eager, 0-bit diff (" + std::to_string(trials) + " trials)");
    }
    check(sparse_trials > 0 && sparse_trials < trials, std::string(label) + ": trials cover both dense and sparse regimes (" + std::to_string(sparse_trials) + "/" + std::to_string(trials) + " sparse)");
    check(P.runner.graph_captures() == P.graph_rows.size() && P.runner.graph_captures() + P.runner.graph_replays() == trials,
          std::string(label) + ": captures == distinct R (" + std::to_string(P.runner.graph_captures()) + "), replays = " + std::to_string(P.runner.graph_replays()) + " (0 recapture)");
}

// ---------------------------------------------------------------------------------------------------------------------
// 4. No-sync loop: ctrl H2D staging ring must never be overwritten before its copy ran.
// ---------------------------------------------------------------------------------------------------------------------
void test_nosync_loop(CudaDevice& dev) {
    std::printf("\n[no-sync kv_append_ctrl loop]\n");
    constexpr uint32_t kSteps = 200;
    const uint32_t     max_tokens = 256;
    Pipe               P(dev, 512, max_tokens, 0x5151);
    Rng                rng(99);
    const uint64_t     kb = static_cast<uint64_t>(kHk) * kHd * 2;
    Buf                ksrc = alloc(dev, kb * kSteps);
    Buf                vsrc = alloc(dev, kb * kSteps);
    fill_bf16(ksrc.as<uint16_t>(), static_cast<size_t>(kHk) * kHd * kSteps, rng, 1.0f);
    fill_bf16(vsrc.as<uint16_t>(), static_cast<size_t>(kHk) * kHd * kSteps, rng, 1.0f);
    P.load_master(P.E);
    P.load_master(P.G);
    Status st;
    // eager reference (synchronised at the end only)
    for (uint32_t i = 0; i < kSteps && st.ok(); ++i) {
        const uint32_t pos = i % max_tokens;
        st = P.stream->copy_d2d_async(P.E.kn.view(0, kb), ksrc.view(i * kb, kb), kb);
        if (st.ok()) st = P.stream->copy_d2d_async(P.E.v.view(0, kb), vsrc.view(i * kb, kb), kb);
        if (st.ok()) st = P.k.kv_append(*P.stream, P.a_kv(P.E, pos, 1));
    }
    if (st.ok()) st = P.stream->synchronize();
    check_ok(st, "eager reference loop");
    // graph loop: NO host sync between steps
    const GraphKey key = Qwen4CudaGraphRunner::make_decode_key(1, 1, 0, 31);
    for (uint32_t i = 0; i < kSteps && st.ok(); ++i) {
        const uint32_t pos = i % max_tokens;
        Qw4StepCtrl    c   = qw4_make_step_ctrl(pos, 1);
        c.page_table       = reinterpret_cast<const int32_t*>(static_cast<uintptr_t>(P.G.pt.cb.dev_addr));
        st = P.stream->copy_d2d_async(P.G.kn.view(0, kb), ksrc.view(i * kb, kb), kb);
        if (st.ok()) st = P.stream->copy_d2d_async(P.G.v.view(0, kb), vsrc.view(i * kb, kb), kb);
        if (st.ok()) st = P.runner.run_step(*P.stream, key, c, [&P]() { return qw4_kv_append_ctrl(*P.stream, P.runner.device_ctrl(), P.a_kv(P.G, 0, 1)); });
    }
    if (st.ok()) st = P.stream->synchronize();
    check_ok(st, "graph loop (no per-step sync)");
    check(same_bytes(P.E.kpool, P.G.kpool) && same_bytes(P.E.vpool, P.G.vpool), "KV pool after 200 unsynchronised steps == eager");
    check(P.runner.graph_captures() == 1 && P.runner.graph_replays() == kSteps - 1, "1 capture, " + std::to_string(kSteps - 1) + " replays");
}

// ---------------------------------------------------------------------------------------------------------------------
// 5. HeadScreen
// ---------------------------------------------------------------------------------------------------------------------
// CPU twin of the eager qw4_bf16_gemv (out_f32) reduction order: lane l accumulates 8-wide chunks l, l + 32, ... with a
// fmaf chain, then the xor butterfly 16, 8, 4, 2, 1.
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

uint32_t ref_top1(const std::vector<uint16_t>& w, const std::vector<uint16_t>& x, uint32_t V, uint32_t D, float* best_logit) {
    uint32_t best = 0;
    float    bl   = ref_logit(w.data(), x.data(), D);
    for (uint32_t v = 1; v < V; ++v) {
        const float l = ref_logit(w.data() + static_cast<size_t>(v) * D, x.data(), D);
        if (l > bl) { bl = l; best = v; }
    }
    *best_logit = bl;
    return best;
}

struct HsRun {
    int32_t             token = -1;
    float               logit = 0.0f;
    Qw4HeadScreenWork   work{};
};

// Builds the screen for `w`, runs ONE greedy step eagerly. Returns !ok on a harness failure.
Status hs_run(CudaDevice& dev, CudaStream& s, const std::vector<uint16_t>& w, const std::vector<uint16_t>& x, uint32_t V, uint32_t D, HsRun* out) {
    Buf bw = alloc(dev, static_cast<uint64_t>(V) * D * 2);
    Buf bx = alloc(dev, static_cast<uint64_t>(D) * 2);
    Buf ot = alloc(dev, 4);
    Buf ol = alloc(dev, 4);
    std::memcpy(bw.host(), w.data(), w.size() * 2);
    std::memcpy(bx.host(), x.data(), x.size() * 2);
    HeadScreenState st;
    TRY_ST(head_screen_build(dev, s, bw.view(), V, D, &st));
    TRY_ST(qw4_head_screen_candidates(s, st, bw.view(), bx.view(), ot.view(), ol.view()));
    TRY_ST(s.synchronize());
    out->token = *ot.as<int32_t>();
    out->logit = *ol.as<float>();
    return head_screen_read_work(s, st, &out->work);
}

void expect_hs(const std::string& name, CudaDevice& dev, CudaStream& s, const std::vector<uint16_t>& w, const std::vector<uint16_t>& x, uint32_t V, uint32_t D,
               int max_candidates /* -1: no assertion */, int expect_fallback /* -1 / 0 / 1 */) {
    HsRun r;
    const Status st = hs_run(dev, s, w, x, V, D, &r);
    if (!check_ok(st, name + ": pipeline ran")) return;
    float          ref_l = 0.0f;
    const uint32_t ref_t = ref_top1(w, x, V, D, &ref_l);
    check(static_cast<uint32_t>(r.token) == ref_t, name + ": top-1 == exact FP32 argmax (token " + std::to_string(r.token) + ")");
    uint32_t a = 0, b = 0;
    std::memcpy(&a, &r.logit, 4);
    std::memcpy(&b, &ref_l, 4);
    check(a == b, name + ": returned logit bits == eager-order exact logit");
    if (max_candidates >= 0) check(r.work.num_cand <= static_cast<uint32_t>(max_candidates), name + ": num_candidates = " + std::to_string(r.work.num_cand) + " <= " + std::to_string(max_candidates));
    if (expect_fallback >= 0) check(static_cast<int>(r.work.used_fallback) == expect_fallback, name + ": used_fallback == " + std::to_string(expect_fallback));
}

void test_head_screen(CudaDevice& dev) {
    std::printf("\n[HeadScreen]\n");
    std::unique_ptr<CudaStream> sp;
    check_ok(CudaStream::create(dev, &sp), "CudaStream::create");
    CudaStream& s = *sp;
    unsetenv("STATOR_NO_V02_HEAD_SCREEN");
    Rng            rng(0xFEED);
    const uint32_t V = 2048, D = 512;
    std::vector<uint16_t> w(static_cast<size_t>(V) * D), x(D);
    fill_bf16(w.data(), w.size(), rng, 1.0f);
    fill_bf16(x.data(), x.size(), rng, 1.0f);

    // Peaked: row 777 == x (cosine ~ 1) => a single candidate.
    std::vector<uint16_t> wp = w;
    std::memcpy(wp.data() + static_cast<size_t>(777) * D, x.data(), D * 2);
    expect_hs("peaked", dev, s, wp, x, V, D, 64, 0);

    // Exact tie among 3 planted rows (lowest id must win; candidate path).
    std::vector<uint16_t> wt = wp;
    for (uint32_t r : {7u, 1500u}) std::memcpy(wt.data() + static_cast<size_t>(r) * D, x.data(), D * 2);
    {
        HsRun r;
        const bool ran = check_ok(hs_run(dev, s, wt, x, V, D, &r), "tie: pipeline ran");
        if (ran) {
            check(r.token == 7, "tie: lowest token id (7) wins, got " + std::to_string(r.token));
            check(r.work.num_cand <= 64 && r.work.used_fallback == 0, "tie: resolved on the candidate path");
        }
    }

    // Flat: every row identical => exact ties everywhere, > 64 candidates => full exact fallback, token 0.
    std::vector<uint16_t> wf(static_cast<size_t>(V) * D);
    for (uint32_t v = 0; v < V; ++v) std::memcpy(wf.data() + static_cast<size_t>(v) * D, w.data(), D * 2);
    {
        HsRun r;
        if (check_ok(hs_run(dev, s, wf, x, V, D, &r), "flat: pipeline ran")) {
            check(r.token == 0 && r.work.num_cand > 64 && r.work.used_fallback == 1, "flat: > 64 candidates -> exact fallback, lowest id 0 (cand=" + std::to_string(r.work.num_cand) + ")");
        }
    }
    // Random (typical) + adversarial all-zero x.
    expect_hs("random", dev, s, w, x, V, D, -1, -1);
    expect_hs("zero-x", dev, s, w, std::vector<uint16_t>(D, 0), V, D, -1, 1);

    // Subnormal activations (bf16 bits < 0x0080) and subnormal / mixed weights.
    std::vector<uint16_t> xs(D);
    for (uint32_t i = 0; i < D; ++i) xs[i] = static_cast<uint16_t>((rng.below(2) ? 0x8000u : 0u) | (1u + rng.below(0x7F)));
    expect_hs("subnormal-x", dev, s, w, xs, V, D, -1, -1);
    std::vector<uint16_t> ws = w;
    for (size_t i = 0; i < ws.size(); i += 3) ws[i] = static_cast<uint16_t>(1u + rng.below(0x7F));
    expect_hs("subnormal-w", dev, s, ws, x, V, D, -1, -1);

    // Regression: pass1 sums UNSCALED e4m3 codes * x. Tiny weights x huge x overflow lane 0 to -inf while the exact
    // logit of row 1 is finite and positive (> row 0 == 0): the row must not be pruned.
    {
        const uint32_t        Do = 64;
        std::vector<uint16_t> wo(2 * Do, 0), xo(Do, f2bf(std::ldexp(0.7f, 118)));
        for (uint32_t d = 0; d < Do; ++d) wo[Do + d] = (d < 4) ? f2bf(-std::ldexp(1.0f, -39)) : f2bf(std::ldexp(1.0f, -42));
        HsRun r;
        if (check_ok(hs_run(dev, s, wo, xo, 2, Do, &r), "pass1-overflow: pipeline ran")) {
            float ref_l = 0.0f;
            check(r.token == 1 && ref_top1(wo, xo, 2, Do, &ref_l) == 1 && ref_l > 0.0f,
                  "pass1-overflow: row 1 (exact logit > 0) wins, got token " + std::to_string(r.token));
        }
    }

    // Env rollback: only the exact fallback is recorded.
    setenv("STATOR_NO_V02_HEAD_SCREEN", "1", 1);
    expect_hs("env-off", dev, s, wp, x, V, D, -1, 1);
    unsetenv("STATOR_NO_V02_HEAD_SCREEN");

    // CUDA Graph: capture once (rows == 1), replay with different hidden states.
    {
        Buf bw = alloc(dev, static_cast<uint64_t>(V) * D * 2);
        Buf bx = alloc(dev, static_cast<uint64_t>(D) * 2);
        Buf ot = alloc(dev, 4);
        std::memcpy(bw.host(), wp.data(), wp.size() * 2);
        HeadScreenState st;
        check_ok(head_screen_build(dev, s, bw.view(), V, D, &st), "graph: head_screen_build");
        const GraphKey key = Qwen4CudaGraphRunner::make_decode_key(1, 1, 0, 41);
        int            ok_replays = 0, total = 0;
        for (uint32_t it = 0; it < 6; ++it) {
            std::vector<uint16_t> xi(D);
            if (it % 2 == 0) {
                std::memcpy(xi.data(), wp.data() + static_cast<size_t>(100 + it) * D, D * 2); // peak at a different row each time
            } else {
                fill_bf16(xi.data(), D, rng, 1.0f);
            }
            std::memcpy(bx.host(), xi.data(), D * 2);
            Status gs = s.has_graph(key) ? s.launch_graph(key)
                                         : s.capture_and_launch(key, [&]() { return head_screen_greedy(s, st, bw.view(), bx.view(), ot.view()); });
            if (gs.ok()) gs = s.synchronize();
            if (!gs.ok()) { check_ok(gs, "graph: step"); break; }
            float          rl = 0.0f;
            const uint32_t rt = ref_top1(wp, xi, V, D, &rl);
            ++total;
            if (static_cast<uint32_t>(*ot.as<int32_t>()) == rt) ++ok_replays;
        }
        check(total == 6 && ok_replays == total, "graph-captured HeadScreen == exact argmax on all " + std::to_string(total) + " replays (different x)");
    }
}

} // namespace

int main() {
    std::printf("=== stator Qwen4 CUDA-graph / L2 / HeadScreen unit suite (tests/qwen4/test_qwen4_cuda_graph) ===\n");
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
    std::printf("Device: %s (sm_%d%d)\n", dev->caps().name.c_str(), dev->caps().sm_major, dev->caps().sm_minor);

    test_ctrl_and_runner(*dev);
    test_l2(*dev);
    // Small budget (8 groups): dense -> sparse at pos0 + R >= 36, cg >> K exercises the radix-select path.
    run_parity(*dev, "parity budget=8", 8, 1600, {0, 1, 15, 28, 31, 35, 63, 64, 511, 512, 513, 1024, 1500}, {1, 2, 3, 5, 8}, 1, 0xA11CE);
    // Real budget (512 groups): dense below 2052 tokens, sparse above; pool ~2.1k tokens.
    run_parity(*dev, "parity budget=512", 512, 2112, {0, 1, 63, 64, 1500, 2040, 2043, 2044, 2047, 2048, 2051, 2052, 2056}, {1, 4, 8}, 2, 0xB0B);
    test_nosync_loop(*dev);
    test_head_screen(*dev);

    std::printf("\n%d checks, %d failures\n%s\n", g_checks, g_failures, g_failures == 0 ? "ALL PASS" : "FAILED");
    return g_failures == 0 ? 0 : 1;
}
