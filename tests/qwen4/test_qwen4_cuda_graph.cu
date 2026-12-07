// tests/qwen4/test_qwen4_cuda_graph.cu -- Phase 2 (v0.2.0) unit tests: Qw4StepCtrl, Qwen4CudaGraphRunner,
// L2 persistence, the `_ctrl` kernels (graph-captured, replayed across pos0 / sparse regimes, 0-bit diff against the
// eager Qwen4Kernels launches) and the FP8 HeadScreen (exact greedy parity, candidate bound, graph capture).
// v0.7: batched verify HeadScreen (R = 2..8, engine per-R ctrl) == rows-exact BF16 GEMV + greedy sampler == per-row
// HeadScreen (0 token mismatches, no out-of-range writes) + fused device verdict (eager and graph-captured), and the
// NVFP4 draft head (packing invariants, -0 scrub, dequant-consistent argmax, planted peaks / ties, graph replay).
//
// Harness: every buffer is cudaMallocManaged (host_ptr coherent) and the stream is synchronised before the host
// touches a buffer. Each Pipe fixture owns its own CudaStream, so cached graphs never outlive the buffers they captured.
//
// Usage: test_qwen4_cuda_graph        Exit code: 0 = all pass, 1 = failure, 77 = no CUDA device.

#include "models/qwen4/qwen4_batch_decode.hpp"
#include "models/qwen4/qwen4_cuda_graph.hpp"
#include "models/qwen4/qwen4_mtp_opt.hpp"
#include "models/qwen4/kernels/qwen4_kernels.hpp"

#include "stator/cuda_ctx.hpp"
#include "stator/kernels.hpp"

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

    // Flat at V=2048 (<= kMaxHeadScreenCandidates): exact ties everywhere, verified directly without fallback.
    std::vector<uint16_t> wf(static_cast<size_t>(V) * D);
    for (uint32_t v = 0; v < V; ++v) std::memcpy(wf.data() + static_cast<size_t>(v) * D, w.data(), D * 2);
    {
        HsRun r;
        if (check_ok(hs_run(dev, s, wf, x, V, D, &r), "flat: pipeline ran")) {
            check(r.token == 0 && r.work.num_cand == V && r.work.used_fallback == 0, "flat: <= 4096 candidates -> direct verify, lowest id 0 (cand=" + std::to_string(r.work.num_cand) + ")");
        }
    }
    // Random (typical) + adversarial all-zero x at V=2048 (direct verify, used_fallback == 0).
    expect_hs("random", dev, s, w, x, V, D, -1, -1);
    expect_hs("zero-x", dev, s, w, std::vector<uint16_t>(D, 0), V, D, -1, 0);

    // Full exact fallback when V > kMaxHeadScreenCandidates (Vf = 4232): both flat and all-zero x exceed 4096 candidates.
    const uint32_t        Vf = kMaxHeadScreenCandidates + 136u;
    std::vector<uint16_t> w_big(static_cast<size_t>(Vf) * D), wf_big(static_cast<size_t>(Vf) * D);
    fill_bf16(w_big.data(), w_big.size(), rng, 1.0f);
    for (uint32_t v = 0; v < Vf; ++v) std::memcpy(wf_big.data() + static_cast<size_t>(v) * D, w_big.data(), D * 2);
    {
        HsRun r;
        if (check_ok(hs_run(dev, s, wf_big, x, Vf, D, &r), "flat-fallback: pipeline ran")) {
            check(r.token == 0 && r.work.num_cand > kMaxHeadScreenCandidates && r.work.used_fallback == 1, "flat-fallback: > 4096 candidates -> exact fallback, lowest id 0 (cand=" + std::to_string(r.work.num_cand) + ")");
        }
    }
    expect_hs("zero-x-fallback", dev, s, w_big, std::vector<uint16_t>(D, 0), Vf, D, -1, 1);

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

// ---------------------------------------------------------------------------------------------------------------------
// v0.7 env rollbacks (read on every call, never cached)
// ---------------------------------------------------------------------------------------------------------------------
void test_v07_env() {
    std::printf("\n[v0.7 rollback flags]\n");
    struct Flag {
        const char* name;
        bool (*fn)();
    };
    const Flag flags[] = {{"STATOR_NO_V07_VERIFY_HEADSCREEN", +[]() { return verify_head_screen_enabled(); }},
                          {"STATOR_NO_V07_NVFP4_DRAFT_HEAD", +[]() { return nvfp4_draft_head_enabled(); }},
                          {"STATOR_NO_V07_MTP_DEFER_TAIL", +[]() { return mtp_defer_tail_row_enabled(); }},
                          {"STATOR_NO_V08_NVFP4_HEAD_SCREEN", +[]() { return nvfp4_head_screen_enabled(); }}};
    for (const Flag& f : flags) {
        unsetenv(f.name);
        const bool on_unset = f.fn();
        setenv(f.name, "1", 1);
        const bool on_one = f.fn();
        setenv(f.name, "0", 1);
        const bool on_zero = f.fn();
        unsetenv(f.name);
        check(on_unset && !on_one && on_zero, std::string(f.name) + ": unset/'0' => enabled, '1' => disabled");
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// v0.7 (A): batched lossless verify HeadScreen (R = 2..8) + fused device verdict
// ---------------------------------------------------------------------------------------------------------------------
constexpr int32_t  kTokCanary = static_cast<int32_t>(0x7EADBEEF);
constexpr uint32_t kTokGuard  = 4;

void test_verify_head_screen(CudaDevice& dev) {
    std::printf("\n[v0.7 verify HeadScreen (R = 2..8) + fused verdict]\n");
    std::unique_ptr<CudaStream> sp;
    if (!check_ok(CudaStream::create(dev, &sp), "CudaStream::create")) return;
    CudaStream&  s = *sp;
    Qwen4Kernels k;
    if (!check_ok(k.init(dev), "Qwen4Kernels::init")) return;
    unsetenv("STATOR_NO_V02_HEAD_SCREEN");
    Rng            rng(0x7E41F1ULL);
    const uint32_t V = 1003, D = 256; // V not a multiple of 8 (partial warps / blocks)
    std::vector<uint16_t> w(static_cast<size_t>(V) * D);
    fill_bf16(w.data(), w.size(), rng, 1.0f);
    // Exact duplicate rows 11 / 500 / 900 == row 42: x == row 42 makes a 4-way exact tie (lowest id 11 must win).
    for (uint32_t r : {11u, 500u, 900u}) std::memcpy(w.data() + static_cast<size_t>(r) * D, w.data() + static_cast<size_t>(42) * D, D * 2);
    Buf bw = alloc(dev, static_cast<uint64_t>(V) * D * 2);
    std::memcpy(bw.host(), w.data(), w.size() * 2);
    HeadScreenState hs;
    if (!check_ok(head_screen_build(dev, s, bw.view(), V, D, &hs), "head_screen_build(V=1003, D=256)")) return;
    check(hs.valid() && !hs.draft_valid(), "FP8 HeadScreen is valid() without the optional NVFP4 draft head");

    // Engine layout: one immutable Qw4BatchCtrl per verify row count r, active_count = r.
    Buf ctrl = alloc(dev, static_cast<uint64_t>(kRowsPerStepMax + 1u) * sizeof(Qw4BatchCtrl));
    for (uint32_t r = 0; r <= kRowsPerStepMax; ++r) ctrl.as<Qw4BatchCtrl>()[r].active_count = r;
    auto ctrl_of = [&](uint32_t r) {
        return ctrl.view(static_cast<uint64_t>(r) * sizeof(Qw4BatchCtrl), sizeof(Qw4BatchCtrl)).dev_ptr<const Qw4BatchCtrl>();
    };

    Buf bx      = alloc(dev, static_cast<uint64_t>(kRowsPerStepMax) * D * 2);
    Buf logits  = alloc(dev, static_cast<uint64_t>(kRowsPerStepMax) * V * 4);
    Buf tok_g   = alloc(dev, static_cast<uint64_t>(kRowsPerStepMax) * 4);
    Buf tok_1   = alloc(dev, 4);
    Buf tok_b   = alloc(dev, static_cast<uint64_t>(kRowsPerStepMax + 2u * kTokGuard) * 4);
    Buf dtok    = alloc(dev, static_cast<uint64_t>(kMaxMtpK + 1u) * 4);
    Buf verdict = alloc(dev, static_cast<uint64_t>(kMaxMtpK + 2u + kTokGuard) * 4);

    auto fill_x = [&](uint32_t R) {
        std::vector<uint16_t> x(static_cast<size_t>(R) * D);
        fill_bf16(x.data(), x.size(), rng, 1.0f);
        for (uint32_t r = 0; r < R; ++r) {
            const uint32_t mode = rng.below(4);
            if (mode == 0) { // 4-way exact tie
                std::memcpy(x.data() + static_cast<size_t>(r) * D, w.data() + static_cast<size_t>(42) * D, D * 2);
            } else if (mode == 1) { // peaked at a random row
                std::memcpy(x.data() + static_cast<size_t>(r) * D, w.data() + static_cast<size_t>(rng.below(V)) * D, D * 2);
            } else if (mode == 2) { // all-zero row: every logit is +0 => token 0
                std::memset(x.data() + static_cast<size_t>(r) * D, 0, D * 2);
            }
        }
        std::memcpy(bx.host(), x.data(), x.size() * 2);
    };
    auto reset_tok_b = [&]() {
        int32_t* p = tok_b.as<int32_t>();
        for (uint32_t i = 0; i < kRowsPerStepMax + 2u * kTokGuard; ++i) p[i] = kTokCanary;
    };
    auto guards_ok = [&](uint32_t R) {
        const int32_t* p = tok_b.as<int32_t>();
        for (uint32_t i = 0; i < kTokGuard; ++i) {
            if (p[i] != kTokCanary) return false;
        }
        for (uint32_t i = kTokGuard + R; i < kRowsPerStepMax + 2u * kTokGuard; ++i) {
            if (p[i] != kTokCanary) return false;
        }
        return true;
    };
    // Drafts with exactly m accepted (m == K => full accept): d_{j+1} = target_j for j < m, then a forced mismatch.
    auto plant_drafts = [&](const int32_t* tgt, uint32_t K, uint32_t m) {
        int32_t* d = dtok.as<int32_t>();
        d[0]       = 4321;
        for (uint32_t j = 0; j < K; ++j) {
            if (j < m) {
                d[j + 1] = tgt[j];
            } else if (j == m) {
                d[j + 1] = static_cast<int32_t>((static_cast<uint32_t>(tgt[j]) + 1u + rng.below(V - 1u)) % V);
            } else {
                d[j + 1] = static_cast<int32_t>(rng.below(V));
            }
        }
    };
    auto verdict_ok = [&](const int32_t* tgt, uint32_t K, uint32_t m) {
        MtpVerdict mv{};
        if (!Qwen4MtpOptimizer::decode_verdict(verdict.as<int32_t>(), K, &mv).ok()) return false;
        if (mv.accepted_drafts != m || mv.emitted_count != m + 1u) return false;
        for (uint32_t t = 0; t <= m; ++t) {
            if (mv.tokens[t] != tgt[t]) return false;
        }
        const int32_t* v = verdict.as<int32_t>();
        for (uint32_t i = K + 2u; i < kMaxMtpK + 2u + kTokGuard; ++i) {
            if (v[i] != kTokCanary) return false; // nothing past verdict[K + 1]
        }
        return true;
    };

    uint32_t runs = 0, mism_gemv = 0, mism_single = 0, guard_bad = 0, verdict_bad = 0;
    for (uint32_t trial = 0; trial < 6; ++trial) {
        for (uint32_t R = 2; R <= kRowsPerStepMax; ++R) {
            fill_x(R);
            reset_tok_b();
            const BufferView out_b = tok_b.view(static_cast<uint64_t>(kTokGuard) * 4u, static_cast<uint64_t>(R) * 4u);
            Status st = qw4_head_screen_batch(s, hs, ctrl_of(R), bw.view(), bx.view(), R, out_b);
            Bf16GemvArgs g{};
            g.x = bx.view(); g.w = bw.view(); g.y = logits.view(); g.rows = R; g.n = V; g.k = D; g.out_f32 = true;
            if (st.ok()) st = k.bf16_gemv(s, g);
            SamplerDispatchParams q{};
            q.logits_f32 = logits.view(); q.out_tokens_i32 = tok_g.view(); q.rows = R; q.vocab_real = V; q.vocab_stride = V;
            q.temperature = 0.0f;
            if (st.ok()) st = st_dispatch_sample_greedy(s, q);
            if (st.ok()) st = s.synchronize();
            if (!check_ok(st, "R=" + std::to_string(R) + ": batch HeadScreen / GEMV + greedy ran")) return;
            const int32_t* tb = tok_b.as<int32_t>() + kTokGuard;
            const int32_t* tg = tok_g.as<int32_t>();
            for (uint32_t r = 0; r < R; ++r) {
                if (tb[r] != tg[r]) ++mism_gemv;
                st = qw4_head_screen_candidates(s, hs, bw.view(), bx.view(static_cast<uint64_t>(r) * D * 2u, static_cast<uint64_t>(D) * 2u), tok_1.view());
                if (st.ok()) st = s.synchronize();
                if (!check_ok(st, "per-row HeadScreen ran")) return;
                if (tb[r] != *tok_1.as<int32_t>()) ++mism_single;
            }
            if (!guards_ok(R)) ++guard_bad;
            // Fused verdict on the batch-HeadScreen targets (every m = 0..K is hit across the trials).
            const uint32_t K = R - 1u;
            const uint32_t m = (trial + R) % (K + 1u);
            plant_drafts(tb, K, m);
            int32_t* v = verdict.as<int32_t>();
            for (uint32_t i = 0; i < kMaxMtpK + 2u + kTokGuard; ++i) v[i] = kTokCanary;
            st = dispatch_mtp_verdict_greedy(s, out_b, dtok.view(), verdict.view(0, static_cast<uint64_t>(K + 2u) * 4u), K);
            if (st.ok()) st = s.synchronize();
            if (!check_ok(st, "dispatch_mtp_verdict_greedy ran")) return;
            if (!verdict_ok(tb, K, m)) ++verdict_bad;
            ++runs;
        }
    }
    check(mism_gemv == 0, "batch HeadScreen targets == rows-exact BF16 GEMV [R, V] + greedy sampler (pre-v0.7 verify), " + std::to_string(runs) + " passes, R = 2..8 (" + std::to_string(mism_gemv) + " mismatches)");
    check(mism_single == 0, "batch HeadScreen row r == single-row HeadScreen (spec-off decode path) (" + std::to_string(mism_single) + " mismatches)");
    check(guard_bad == 0, "batch HeadScreen with batch_bucket == R writes out[0..R-1] only (canaries intact)");
    check(verdict_bad == 0, "fused device verdict on HeadScreen targets: m accepted + bonus decode, nothing past verdict[K+1] (" + std::to_string(verdict_bad) + " bad)");

    // Graph: HeadScreen(R = 5) + verdict captured ONCE (as inside the verify graph), replayed with new x / drafts.
    {
        const uint32_t R = 5, K = R - 1u;
        GraphKey       key{};
        key.step_kind    = 1u;
        key.rows         = static_cast<uint16_t>(R);
        key.batch_bucket = 1u;
        key.spec_mode    = 0xA7u;
        key.flags        = 192u;
        const BufferView out_b = tok_b.view(static_cast<uint64_t>(kTokGuard) * 4u, static_cast<uint64_t>(R) * 4u);
        uint32_t ok_replays = 0, total = 0;
        for (uint32_t it = 0; it < 6; ++it) {
            fill_x(R);
            // Reference targets first (eager GEMV + greedy), then drafts derived from them.
            Bf16GemvArgs g{};
            g.x = bx.view(); g.w = bw.view(); g.y = logits.view(); g.rows = R; g.n = V; g.k = D; g.out_f32 = true;
            Status st = k.bf16_gemv(s, g);
            SamplerDispatchParams q{};
            q.logits_f32 = logits.view(); q.out_tokens_i32 = tok_g.view(); q.rows = R; q.vocab_real = V; q.vocab_stride = V;
            if (st.ok()) st = st_dispatch_sample_greedy(s, q);
            if (st.ok()) st = s.synchronize();
            if (!check_ok(st, "graph: reference targets")) break;
            const uint32_t m = it % (K + 1u);
            plant_drafts(tok_g.as<int32_t>(), K, m);
            reset_tok_b();
            int32_t* v = verdict.as<int32_t>();
            for (uint32_t i = 0; i < kMaxMtpK + 2u + kTokGuard; ++i) v[i] = kTokCanary;
            auto record = [&]() -> Status {
                TRY_ST(qw4_head_screen_batch(s, hs, ctrl_of(R), bw.view(), bx.view(), R, out_b));
                return dispatch_mtp_verdict_greedy(s, out_b, dtok.view(), verdict.view(0, static_cast<uint64_t>(K + 2u) * 4u), K);
            };
            st = s.has_graph(key) ? s.launch_graph(key) : s.capture_and_launch(key, record);
            if (st.ok()) st = s.synchronize();
            if (!check_ok(st, "graph: HeadScreen + verdict step")) break;
            ++total;
            if (verdict_ok(tok_g.as<int32_t>(), K, m) && guards_ok(R)) ++ok_replays;
        }
        check(total == 6 && ok_replays == total, "graph-captured verify HeadScreen + fused verdict == eager GEMV-greedy verdict on all " + std::to_string(total) + " replays");
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// v0.7 (B): NVFP4 draft head
// ---------------------------------------------------------------------------------------------------------------------
float e4m3_host(uint8_t c8) {
    const uint32_t c = c8;
    const uint32_t sgn = c >> 7, e = (c >> 3) & 15u, m = c & 7u;
    float          v;
    if (e == 15u && m == 7u) {
        v = std::nanf("");
    } else if (e == 0u) {
        v = std::ldexp(static_cast<float>(m) / 8.0f, -6);
    } else {
        v = std::ldexp(1.0f + static_cast<float>(m) / 8.0f, static_cast<int>(e) - 7);
    }
    return sgn != 0u ? -v : v;
}

float e2m1_host(uint32_t n) {
    static const float t[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float        v    = t[n & 7u];
    return (n & 8u) != 0u ? -v : v;
}

struct DraftHost {
    uint32_t             V = 0, D = 0;
    std::vector<uint8_t> q, sb;
    std::vector<float>   srow;
    // Dequantised weight (element d at nibble d: low nibble first).
    double w(uint32_t v, uint32_t d) const {
        const uint32_t byte = q[static_cast<size_t>(v) * (D / 2u) + d / 2u];
        const uint32_t nib  = (d & 1u) != 0u ? (byte >> 4) : (byte & 15u);
        return double(e2m1_host(nib)) * double(e4m3_host(sb[static_cast<size_t>(v) * (D / 16u) + d / 16u])) * double(srow[v]);
    }
};

Status draft_download(CudaStream& s, const HeadScreenState& st, DraftHost* h) {
    h->V = st.draft_vocab;
    h->D = st.draft_dim;
    h->q.assign(static_cast<size_t>(h->V) * h->D / 2u, 0);
    h->sb.assign(static_cast<size_t>(h->V) * h->D / 16u, 0);
    h->srow.assign(h->V, 0.0f);
    TRY_ST(s.copy_d2h_async(h->q.data(), st.draft_w_q.view(), h->q.size()));
    TRY_ST(s.copy_d2h_async(h->sb.data(), st.draft_sb.view(), h->sb.size()));
    TRY_ST(s.copy_d2h_async(h->srow.data(), st.draft_s_row.view(), static_cast<uint64_t>(h->V) * 4u));
    return s.synchronize();
}

void draft_case(CudaDevice& dev, uint32_t V, uint32_t D, uint64_t seed) {
    const std::string tag = "NVFP4 draft V=" + std::to_string(V) + " D=" + std::to_string(D) + ": ";
    // Own stream per case: cached graphs never outlive the buffers they captured.
    std::unique_ptr<CudaStream> sp;
    if (!check_ok(CudaStream::create(dev, &sp), tag + "CudaStream::create")) return;
    CudaStream& s = *sp;
    Rng               rng(seed);
    std::vector<uint16_t> w(static_cast<size_t>(V) * D);
    fill_bf16(w.data(), w.size(), rng, 1.0f);
    const uint32_t zrow = 3u % V, trow = 5u % V;
    for (uint32_t d = 0; d < D; ++d) {
        // Row zrow: -0, +0 and tiny negatives (must quantise to +0 codes, never the -0 nibble 0x8).
        w[static_cast<size_t>(zrow) * D + d] =
            static_cast<uint16_t>((d % 3u == 0u) ? 0x8000u : (d % 3u == 1u ? 0x0000u : 0x8001u));
    }
    // Row trow: one 2.0 per 16-block next to tiny negatives in the same block (those round to +0 codes).
    for (uint32_t d = 0; d < D; ++d) w[static_cast<size_t>(trow) * D + d] = (d % 16u == 0u) ? f2bf(2.0f) : f2bf(-1.0e-6f);
    // Exact duplicate rows for the tie check (lowest id wins): rows t0 < t1 < t2 identical (V > 20 only).
    const uint32_t t0 = 7u % V, t1 = (V > 20u ? 13u : t0), t2 = (V > 20u ? V - 2u : t0);
    if (V > 20u) {
        std::memcpy(w.data() + static_cast<size_t>(t1) * D, w.data() + static_cast<size_t>(t0) * D, D * 2);
        std::memcpy(w.data() + static_cast<size_t>(t2) * D, w.data() + static_cast<size_t>(t0) * D, D * 2);
    }

    Buf bw = alloc(dev, static_cast<uint64_t>(V) * D * 2);
    std::memcpy(bw.host(), w.data(), w.size() * 2);
    HeadScreenState st;
    if (!check_ok(head_screen_build_draft_nvfp4(dev, s, bw.view(), V, D, &st), tag + "build")) return;
    check(st.draft_valid() && !st.valid(), tag + "draft_valid() without the FP8 screen (independent)");
    DraftHost h;
    if (!check_ok(draft_download(s, st, &h), tag + "download packed weights")) return;

    size_t neg_zero = 0;
    for (uint8_t b8 : h.q) {
        const uint32_t b = b8;
        if ((b & 15u) == 8u || (b >> 4) == 8u) ++neg_zero;
    }
    check(neg_zero == 0, tag + "no -0 E2M1 nibble (0x8) anywhere (" + std::to_string(neg_zero) + " bytes)");
    bool srow_ok = true;
    for (float f : h.srow) srow_ok = srow_ok && std::isfinite(f) && f > 0.0f;
    check(srow_ok, tag + "per-row scales finite and > 0 (zero / -0 rows included)");
    double err2 = 0.0, sig2 = 0.0;
    for (uint32_t v = 0; v < V; ++v) {
        if (v == zrow || v == trow) continue;
        for (uint32_t d = 0; d < D; ++d) {
            const double ref = bf2f(w[static_cast<size_t>(v) * D + d]);
            const double e   = h.w(v, d) - ref;
            err2 += e * e;
            sig2 += ref * ref;
        }
    }
    const double rel = std::sqrt(err2 / std::max(sig2, 1e-30));
    check(rel < 0.2, tag + "dequant relative RMS error " + std::to_string(rel) + " < 0.2");
    bool zrow_zero = true;
    for (uint32_t d = 0; d < D; ++d) zrow_zero = zrow_zero && h.w(zrow, d) == 0.0;
    check(zrow_zero, tag + "-0 / +0 / tiny-negative row dequantises to exact zeros");
    check(std::fabs(h.w(trow, 0) - 2.0) <= 1e-5 && h.w(trow, 1) == 0.0,
          tag + "block max 2.0 survives (code 6 x E4M3 448 x s_row) and its tiny neighbours are +0 (" + std::to_string(h.w(trow, 0)) + ")");

    Buf bx  = alloc(dev, static_cast<uint64_t>(D) * 2);
    Buf out = alloc(dev, static_cast<uint64_t>(1u + 2u * kTokGuard) * 4);
    auto run = [&](const std::vector<uint16_t>& x, int32_t* tok, bool* guards) -> Status {
        std::memcpy(bx.host(), x.data(), x.size() * 2);
        int32_t* o = out.as<int32_t>();
        for (uint32_t i = 0; i < 1u + 2u * kTokGuard; ++i) o[i] = kTokCanary;
        TRY_ST(qw4_head_screen_draft_nvfp4(s, st, bx.view(), out.view(static_cast<uint64_t>(kTokGuard) * 4u, 4u)));
        TRY_ST(s.synchronize());
        *tok    = o[kTokGuard];
        *guards = true;
        for (uint32_t i = 0; i < 1u + 2u * kTokGuard; ++i) {
            if (i != kTokGuard && o[i] != kTokCanary) *guards = false;
        }
        return Status::Ok();
    };
    // Dequant-consistent argmax on random x: the token's CPU-dequant logit is the maximum up to FP32 summation slack.
    uint32_t cons_bad = 0, peak_bad = 0, guard_bad = 0;
    for (uint32_t it = 0; it < 8; ++it) {
        std::vector<uint16_t> x(D);
        fill_bf16(x.data(), D, rng, 1.0f);
        int32_t tok = -1;
        bool    gok = false;
        if (!check_ok(run(x, &tok, &gok), tag + "random x run")) return;
        if (!gok) ++guard_bad;
        double best = -1e300, at_tok = -1e300, mag = 0.0;
        for (uint32_t v = 0; v < V; ++v) {
            double l = 0.0;
            for (uint32_t d = 0; d < D; ++d) {
                const double t = h.w(v, d) * double(bf2f(x[d]));
                l += t;
                mag = std::max(mag, std::fabs(t));
            }
            best = std::max(best, l);
            if (static_cast<int32_t>(v) == tok) at_tok = l;
        }
        if (tok < 0 || static_cast<uint32_t>(tok) >= V || at_tok < best - 1e-4 * (1.0 + std::fabs(best) + mag * D)) ++cons_bad;
    }
    check(cons_bad == 0, tag + "argmax consistent with the CPU-dequantised logits on random x (" + std::to_string(cons_bad) + " bad)");
    // Planted peaks: x == W[p] => p (rows outside the tie group / special rows).
    for (uint32_t it = 0; it < 8; ++it) {
        uint32_t p = rng.below(V);
        if (p == zrow || p == trow || p == t0 || p == t1 || p == t2) p = (V > 20u) ? 17u : p;
        if (V <= 20u && (p == zrow || p == trow || p == t0)) continue;
        std::vector<uint16_t> x(w.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(p) * D),
                                w.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(p + 1u) * D));
        int32_t tok = -1;
        bool    gok = false;
        if (!check_ok(run(x, &tok, &gok), tag + "peaked x run")) return;
        if (!gok) ++guard_bad;
        if (tok != static_cast<int32_t>(p)) ++peak_bad;
    }
    check(peak_bad == 0, tag + "x == W[p] selects p on every planted peak (" + std::to_string(peak_bad) + " bad)");
    if (V > 20u) {
        std::vector<uint16_t> x(w.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(t0) * D),
                                w.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(t0 + 1u) * D));
        int32_t tok = -1;
        bool    gok = false;
        if (check_ok(run(x, &tok, &gok), tag + "tie run")) {
            check(tok == static_cast<int32_t>(t0) && gok, tag + "3-way exact tie resolves to the lowest id " + std::to_string(t0) + " (got " + std::to_string(tok) + ")");
        }
    }
    check(guard_bad == 0, tag + "writes out_token[0] only (canaries intact)");

    // Graph capture once, replay with different peaked x.
    {
        GraphKey key{};
        key.step_kind    = 2u;
        key.rows         = 1u;
        key.batch_bucket = 1u;
        key.spec_mode    = 0xD7u;
        key.flags        = 2u;
        int32_t* o = out.as<int32_t>();
        uint32_t ok_replays = 0, total = 0;
        for (uint32_t it = 0; it < 5; ++it) {
            const uint32_t p = (V > 20u) ? 20u + it : (it % 2u == 0u ? 0u : 1u);
            if (p == zrow || p == trow || p == t0 || p == t1 || p == t2) continue;
            std::memcpy(bx.host(), w.data() + static_cast<size_t>(p) * D, D * 2);
            o[kTokGuard] = kTokCanary;
            Status gs = s.has_graph(key) ? s.launch_graph(key) : s.capture_and_launch(key, [&]() {
                return qw4_head_screen_draft_nvfp4(s, st, bx.view(), out.view(static_cast<uint64_t>(kTokGuard) * 4u, 4u));
            });
            if (gs.ok()) gs = s.synchronize();
            if (!check_ok(gs, tag + "graph step")) break;
            ++total;
            if (o[kTokGuard] == static_cast<int32_t>(p)) ++ok_replays;
        }
        check(total > 0 && ok_replays == total, tag + "graph-captured draft argmax == planted peak on all " + std::to_string(total) + " replays");
    }
}

void test_draft_nvfp4(CudaDevice& dev) {
    std::printf("\n[v0.7 NVFP4 draft head]\n");
    draft_case(dev, 1003, 256, 0xD1AF7ULL);   // 8 chunks per row (< 32 lanes), V % 8 != 0
    draft_case(dev, 4096, 2048, 0xD2AF7ULL);  // Qwen4 hidden size: 2 chunks per lane
    draft_case(dev, 13, 64, 0xD3AF7ULL);      // 2 chunks, tiny vocab (2 blocks, 1 partial warp set)
    std::unique_ptr<CudaStream> sp;
    if (!check_ok(CudaStream::create(dev, &sp), "CudaStream::create")) return;
    CudaStream& s = *sp;
    {
        Buf             bw = alloc(dev, static_cast<uint64_t>(64) * 48 * 2);
        HeadScreenState st;
        check(!head_screen_build_draft_nvfp4(dev, s, bw.view(), 64, 48, &st).ok() && !st.draft_valid(), "NVFP4 draft: D % 32 != 0 rejected");
        check(!head_screen_build_draft_nvfp4(dev, s, bw.view(), 0, 32, &st).ok(), "NVFP4 draft: V == 0 rejected");
        Buf x = alloc(dev, 64), o = alloc(dev, 4);
        check(!qw4_head_screen_draft_nvfp4(s, st, x.view(), o.view()).ok(), "NVFP4 draft: launch without a built head rejected");
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// v0.8: 2-tier lossless NVFP4-first HeadScreen (R=1 and batched B=1..16)
// ---------------------------------------------------------------------------------------------------------------------
uint8_t host_f32_to_e4m3(float v) {
    // Round-to-nearest-even onto finite positive E4M3 codes (bmax >= 0, max = 448.0).
    const float a = std::fabs(v);
    uint8_t best_c = 0u;
    float   best_d = 1e30f;
    for (uint32_t c = 0u; c <= 126u; ++c) {
        const float ev = e4m3_host(static_cast<uint8_t>(c));
        const float d  = std::fabs(a - ev);
        if (d < best_d || (d == best_d && (c & 1u) == 0u)) {
            best_d = d;
            best_c = static_cast<uint8_t>(c);
        }
    }
    return best_c;
}

uint32_t host_f32_to_e2m1(float r) {
    const float a = std::fabs(r);
    uint32_t    m = 0u;
    if (!(a > 0.25f)) m = 0u;
    else if (a < 0.75f) m = 1u;
    else if (a <= 1.25f) m = 2u;
    else if (a < 1.75f) m = 3u;
    else if (a <= 2.5f) m = 4u;
    else if (a < 3.5f) m = 5u;
    else if (a <= 5.0f) m = 6u;
    else m = 7u;
    return (m != 0u && r < 0.0f) ? (m | 8u) : m;
}

Status build_2tier_hs(CudaDevice& dev, CudaStream& s, const BufferView& lm_head, uint32_t V, uint32_t D,
                      HeadScreenState* st) {
    TRY_ST(head_screen_build(dev, s, lm_head, V, D, st));
    return head_screen_build_draft_nvfp4(dev, s, lm_head, V, D, st);
}

void test_head_screen_2tier_nvfp4(CudaDevice& dev) {
    std::printf("\n[v0.8 2-tier NVFP4-first HeadScreen (R=1 & B=1..16)]\n");
    check(kMaxHeadScreenCandidates == 4096u, "kMaxHeadScreenCandidates == 4096");
    check(sizeof(Qw4HeadScreenWork) % 16u == 0u && offsetof(Qw4HeadScreenWork, used_tier2) == 64u &&
              offsetof(Qw4HeadScreenWork, tier1_cand_count) == 68u,
          "Qw4HeadScreenWork v0.8 layout");

    unsetenv("STATOR_NO_V02_HEAD_SCREEN");
    unsetenv("STATOR_NO_V08_NVFP4_HEAD_SCREEN");

    std::unique_ptr<CudaStream> sp;
    if (!check_ok(CudaStream::create(dev, &sp), "CudaStream::create")) return;
    CudaStream&  s = *sp;
    Qwen4Kernels k;
    if (!check_ok(k.init(dev), "Qwen4Kernels::init")) return;

    // 1. Refined bmax/6 vs bmax/4 L1 error <= RTN bmax/6 L1 error + finite positive draft_row_coeff4.
    {
        const uint32_t V = 128, D = 256;
        Rng rng(0xB6B4ULL);
        std::vector<uint16_t> w(static_cast<size_t>(V) * D);
        fill_bf16(w.data(), w.size(), rng, 1.0f);
        Buf bw = alloc(dev, static_cast<uint64_t>(V) * D * 2u);
        std::memcpy(bw.host(), w.data(), w.size() * 2u);
        HeadScreenState st;
        if (!check_ok(head_screen_build_draft_nvfp4(dev, s, bw.view(), V, D, &st), "refined quant build")) return;
        DraftHost h;
        if (!check_ok(draft_download(s, st, &h), "refined quant download")) return;
        std::vector<float> coeff4(static_cast<size_t>(V) * 4u, 0.0f);
        check_ok(s.copy_d2h_async(coeff4.data(), st.draft_row_coeff4.view(), static_cast<uint64_t>(V) * 16u),
                 "download draft_row_coeff4");
        check_ok(s.synchronize(), "sync coeff4");
        bool coeff_ok = true;
        for (float c : coeff4) {
            if (!std::isfinite(c) || c <= 0.0f) coeff_ok = false;
        }
        check(coeff_ok, "draft_row_coeff4 entries all finite and > 0");

        double l1_refined = 0.0, l1_rtn6 = 0.0;
        for (uint32_t v = 0; v < V; ++v) {
            const float srow = h.srow[v];
            for (uint32_t b = 0; b < D / 16u; ++b) {
                float bmax = 0.0f;
                for (uint32_t e = 0; e < 16u; ++e) {
                    bmax = std::max(bmax, std::fabs(bf2f(w[static_cast<size_t>(v) * D + b * 16u + e])));
                }
                const uint8_t c6 = host_f32_to_e4m3(bmax / (6.0f * srow));
                const double  d6 = double(e4m3_host(c6)) * double(srow);
                for (uint32_t e = 0; e < 16u; ++e) {
                    const float wv = bf2f(w[static_cast<size_t>(v) * D + b * 16u + e]);
                    l1_refined += std::fabs(double(wv) - h.w(v, b * 16u + e));
                    const uint32_t q6 = (d6 > 0.0) ? host_f32_to_e2m1(static_cast<float>(double(wv) / d6)) : 0u;
                    l1_rtn6 += std::fabs(double(wv) - double(e2m1_host(q6)) * d6);
                }
            }
        }
        check(l1_refined <= l1_rtn6 + 1e-6, "refined bmax/6 vs bmax/4 L1 error (" + std::to_string(l1_refined) +
                                                  ") <= RTN bmax/6 (" + std::to_string(l1_rtn6) + ")");
    }

    // 2. R=1 0-bit-diff exactness across shapes (including D % 64 != 0: D=32, D=96, and D=256, D=2048).
    for (auto [V, D] : std::vector<std::pair<uint32_t, uint32_t>>{{259u, 32u}, {317u, 96u}, {1501u, 256u}, {777u, 2048u}}) {
        Rng rng(0x271E2ULL + D);
        std::vector<uint16_t> w(static_cast<size_t>(V) * D);
        fill_bf16(w.data(), w.size(), rng, 1.0f);
        // Near-ties & exact tie: rows 5 and 100 identical, row 19 near-tied.
        if (V > 120u) {
            std::memcpy(w.data() + static_cast<size_t>(100) * D, w.data() + static_cast<size_t>(5) * D, D * 2u);
            std::memcpy(w.data() + static_cast<size_t>(19) * D, w.data() + static_cast<size_t>(5) * D, D * 2u);
            w[static_cast<size_t>(19) * D] = f2bf(bf2f(w[static_cast<size_t>(19) * D]) - 0.02f);
        }
        Buf bw = alloc(dev, static_cast<uint64_t>(V) * D * 2u);
        std::memcpy(bw.host(), w.data(), w.size() * 2u);
        HeadScreenState st;
        if (!check_ok(build_2tier_hs(dev, s, bw.view(), V, D, &st), "build 2-tier D=" + std::to_string(D))) return;

        uint32_t mism = 0u, tier1_hits = 0u;
        Buf bx = alloc(dev, static_cast<uint64_t>(D) * 2u);
        Buf ot = alloc(dev, 4u);
        Buf ol = alloc(dev, 4u);
        for (uint32_t mode = 0u; mode < 5u; ++mode) {
            std::vector<uint16_t> x(D);
            if (mode == 0u) { // Peaked at row 5 (exact tie with 100, near tie with 19)
                std::memcpy(x.data(), w.data() + static_cast<size_t>(5) * D, D * 2u);
            } else if (mode == 1u) { // Random
                fill_bf16(x.data(), D, rng, 1.0f);
            } else if (mode == 2u) { // Subnormals
                for (uint32_t d = 0; d < D; ++d) {
                    x[d] = static_cast<uint16_t>((rng.below(2) ? 0x8000u : 0u) | (1u + rng.below(0x7F)));
                }
            } else if (mode == 3u) { // Sparse single-chunk activation
                std::fill(x.begin(), x.end(), uint16_t(0));
                for (uint32_t d = 0; d < D / 4u; ++d) x[d] = f2bf(rng.uni() * 2.0f);
            } else { // All zeros -> full fallback
                std::fill(x.begin(), x.end(), uint16_t(0));
            }
            std::memcpy(bx.host(), x.data(), D * 2u);
            check_ok(qw4_head_screen_candidates(s, st, bw.view(), bx.view(), ot.view(), ol.view()),
                     "2-tier R=1 run");
            Qw4HeadScreenWork wk{};
            check_ok(head_screen_read_work(s, st, &wk), "read work");
            float          ref_l = 0.0f;
            const uint32_t ref_t = ref_top1(w, x, V, D, &ref_l);
            uint32_t       ga = 0, gb = 0;
            const float    got_l = *ol.as<float>();
            std::memcpy(&ga, &got_l, 4);
            std::memcpy(&gb, &ref_l, 4);
            if (static_cast<uint32_t>(*ot.as<int32_t>()) != ref_t || ga != gb) ++mism;
            if (mode == 0u && wk.used_tier2 == 0u && wk.used_fallback == 0u) ++tier1_hits;
        }
        check(mism == 0u, "2-tier R=1 (V=" + std::to_string(V) + ", D=" + std::to_string(D) +
                                "): 0-bit-diff token & logit vs ref_top1 across all 5 regimes");
        check(tier1_hits == 1u, "2-tier R=1 (D=" + std::to_string(D) + "): peaked input solved in Tier 1 (used_tier2=0)");
    }

    // 3. Forced Tier-2 FP8 fallback (used_tier2 == 1, used_fallback == 0), forced full fallback (used_fallback == 1),
    //    and STATOR_NO_V08_NVFP4_HEAD_SCREEN=1 rollback for BOTH R=1 and batched B=1..16!
    {
        const uint32_t V = 4800, D = 256;
        std::vector<uint16_t> w(static_cast<size_t>(V) * D);
        // Row 0: exact 0.80 across all D -> dot(w[0], 1) = 204.8, zero quant error in both NVFP4 and FP8.
        for (uint32_t d = 0; d < D; ++d) w[d] = f2bf(0.80f);
        // Rows 1..4300: per 16-block, bmax = 3.5 -> NVFP4 error on 0.73f is ~0.146/elem (coeff4 * 16 > 35),
        // mean per block = (3.5 - 2.1 + 14 * 0.73) / 16 = 0.72625 -> dot = 185.92 (gap = 18.88).
        // NVFP4 flags all 4301 rows (> 4096 -> Tier 2!); FP8 error is ~5 < 18.88 (prunes to <= 4096 -> used_fallback=0!).
        for (uint32_t v = 1; v <= 4300; ++v) {
            for (uint32_t d = 0; d < D; ++d) {
                const uint32_t m = d & 15u;
                const float    val = (m == 0u) ? 3.5f : (m == 1u ? -2.1f : 0.73f);
                w[static_cast<size_t>(v) * D + d] = f2bf(val);
            }
        }
        // Rows 4301..V-1: negative -> never candidates on x = +1.
        for (uint32_t v = 4301; v < V; ++v) {
            for (uint32_t d = 0; d < D; ++d) w[static_cast<size_t>(v) * D + d] = f2bf(-1.0f);
        }
        // Row 4600: [3.0 on d<16, 0 elsewhere] -> wins cleanly on x_t1 = [2.0 on d<16, 0 elsewhere] in Tier 1.
        for (uint32_t d = 0; d < 16u; ++d) w[static_cast<size_t>(4600) * D + d] = f2bf(3.0f);
        for (uint32_t d = 16u; d < D; ++d) w[static_cast<size_t>(4600) * D + d] = f2bf(0.0f);

        Buf bw = alloc(dev, static_cast<uint64_t>(V) * D * 2u);
        std::memcpy(bw.host(), w.data(), w.size() * 2u);
        HeadScreenState st;
        if (!check_ok(build_2tier_hs(dev, s, bw.view(), V, D, &st), "tier2 matrix build")) return;

        std::vector<uint16_t> x_t1(D, f2bf(0.0f));
        for (uint32_t d = 0; d < 16u; ++d) x_t1[d] = f2bf(2.0f); // Tier 1 only (row 1100 wins cleanly)
        std::vector<uint16_t> x_t2(D, f2bf(1.0f));                // Triggers Tier 2 FP8 fallback (row 0 wins)
        std::vector<uint16_t> x_fb(D, f2bf(0.0f));                // Triggers full fallback (all logits 0 -> row 0)

        Buf bx = alloc(dev, static_cast<uint64_t>(kMaxHeadScreenBatch) * D * 2u);
        Buf ot = alloc(dev, 4u);
        Buf ol = alloc(dev, 4u);

        // R=1 Tier 1 hit
        std::memcpy(bx.host(), x_t1.data(), D * 2u);
        check_ok(qw4_head_screen_candidates(s, st, bw.view(), bx.view(), ot.view(), ol.view()), "R=1 Tier1");
        Qw4HeadScreenWork wk{};
        check_ok(head_screen_read_work(s, st, &wk), "read R=1 Tier1");
        float rl = 0.0f;
        check(static_cast<uint32_t>(*ot.as<int32_t>()) == ref_top1(w, x_t1, V, D, &rl) && wk.used_tier2 == 0u &&
                  wk.used_fallback == 0u && wk.tier1_cand_count <= kMaxHeadScreenCandidates,
              "R=1 Tier 1 hit: used_tier2=0, used_fallback=0, tok=" + std::to_string(*ot.as<int32_t>()));

        // R=1 Forced Tier-2 FP8 fallback
        std::memcpy(bx.host(), x_t2.data(), D * 2u);
        check_ok(qw4_head_screen_candidates(s, st, bw.view(), bx.view(), ot.view(), ol.view()), "R=1 Tier2");
        check_ok(head_screen_read_work(s, st, &wk), "read R=1 Tier2");
        check(static_cast<uint32_t>(*ot.as<int32_t>()) == ref_top1(w, x_t2, V, D, &rl) && wk.used_tier2 == 1u &&
                  wk.used_fallback == 0u && wk.tier1_cand_count > kMaxHeadScreenCandidates,
              "R=1 forced Tier-2 FP8 fallback: used_tier2=1, used_fallback=0, tier1_cand=" +
                  std::to_string(wk.tier1_cand_count) + ", tier2_cand=" + std::to_string(wk.num_cand));

        // R=1 Forced full fallback (zero-x)
        std::memcpy(bx.host(), x_fb.data(), D * 2u);
        check_ok(qw4_head_screen_candidates(s, st, bw.view(), bx.view(), ot.view(), ol.view()), "R=1 FullFallback");
        check_ok(head_screen_read_work(s, st, &wk), "read R=1 FullFallback");
        check(*ot.as<int32_t>() == 0 && wk.used_tier2 == 1u && wk.used_fallback == 1u,
              "R=1 forced full fallback: used_tier2=1, used_fallback=1, tok=0");

        // R=1 STATOR_NO_V08_NVFP4_HEAD_SCREEN=1 rollback
        setenv("STATOR_NO_V08_NVFP4_HEAD_SCREEN", "1", 1);
        std::memcpy(bx.host(), x_t2.data(), D * 2u);
        check_ok(qw4_head_screen_candidates(s, st, bw.view(), bx.view(), ot.view(), ol.view()), "R=1 env off");
        check_ok(head_screen_read_work(s, st, &wk), "read R=1 env off");
        unsetenv("STATOR_NO_V08_NVFP4_HEAD_SCREEN");
        check(static_cast<uint32_t>(*ot.as<int32_t>()) == ref_top1(w, x_t2, V, D, &rl) && wk.used_tier2 == 0u &&
                  wk.tier1_cand_count == 0u && wk.used_fallback == 0u,
              "STATOR_NO_V08_NVFP4_HEAD_SCREEN=1: skips Tier 1, FP8 screen resolves exact");

        // Batched B=1..16: mixed slots (Tier 1 + Tier 2 + Full Fallback), all-Tier-1 batch, env rollback, & CUDA Graph replay!
        Buf ctrl = alloc(dev, sizeof(Qw4BatchCtrl));
        Buf logits = alloc(dev, static_cast<uint64_t>(kMaxHeadScreenBatch) * V * 4u);
        Buf tok_ref = alloc(dev, static_cast<uint64_t>(kMaxHeadScreenBatch) * 4u);
        Buf tok_hs = alloc(dev, static_cast<uint64_t>(kMaxHeadScreenBatch + 2u * kTokGuard) * 4u);
        const Qw4BatchCtrl* d_ctrl = ctrl.view().dev_ptr<const Qw4BatchCtrl>();

        // 3a. Mixed batch B=5 in bucket=8: slot 0=Tier1, slot 1=Tier2, slot 2=FullFallback, slot 3=Tier1, slot 4=Tier2.
        {
            const uint32_t B = 5, bucket = 8;
            ctrl.as<Qw4BatchCtrl>()->active_count = B;
            const std::vector<uint16_t>* xs[5]    = {&x_t1, &x_t2, &x_fb, &x_t1, &x_t2};
            for (uint32_t b = 0; b < B; ++b) {
                std::memcpy(bx.as<uint16_t>() + static_cast<size_t>(b) * D, xs[b]->data(), D * 2u);
            }
            for (uint32_t b = B; b < bucket; ++b) {
                std::memcpy(bx.as<uint16_t>() + static_cast<size_t>(b) * D, x_fb.data(), D * 2u);
            }
            int32_t* th = tok_hs.as<int32_t>();
            for (uint32_t i = 0; i < kMaxHeadScreenBatch + 2u * kTokGuard; ++i) th[i] = kTokCanary;

            const BufferView out_b = tok_hs.view(static_cast<uint64_t>(kTokGuard) * 4u, static_cast<uint64_t>(bucket) * 4u);
            check_ok(qw4_head_screen_batch(s, st, d_ctrl, bw.view(), bx.view(), bucket, out_b), "batch mixed B=5");
            Bf16GemvArgs ga{};
            ga.x = bx.view(); ga.w = bw.view(); ga.y = logits.view(); ga.rows = B; ga.n = V; ga.k = D; ga.out_f32 = true;
            check_ok(k.bf16_gemv(s, ga), "batch ref bf16_gemv");
            SamplerDispatchParams sp_p{};
            sp_p.logits_f32 = logits.view(); sp_p.out_tokens_i32 = tok_ref.view();
            sp_p.rows = B; sp_p.vocab_real = V; sp_p.vocab_stride = V;
            check_ok(st_dispatch_sample_greedy(s, sp_p), "batch ref greedy");
            std::vector<Qw4HeadScreenWork> bwk(B);
            check_ok(s.copy_d2h_async(bwk.data(), st.batch_work.view(0, static_cast<uint64_t>(B) * sizeof(Qw4HeadScreenWork)),
                                      static_cast<uint64_t>(B) * sizeof(Qw4HeadScreenWork)),
                     "copy batch_work");
            check_ok(s.synchronize(), "sync mixed batch");

            bool tok_ok = true, guard_ok = true;
            for (uint32_t b = 0; b < B; ++b) {
                if (th[kTokGuard + b] != tok_ref.as<int32_t>()[b]) tok_ok = false;
            }
            for (uint32_t i = 0; i < kTokGuard; ++i) {
                if (th[i] != kTokCanary) guard_ok = false;
            }
            for (uint32_t i = kTokGuard + B; i < kMaxHeadScreenBatch + 2u * kTokGuard; ++i) {
                if (th[i] != kTokCanary) guard_ok = false;
            }
            check(tok_ok && guard_ok, "batch mixed B=5 (bucket=8): 0 token mismatches vs eager GEMV, guards/inactive untouched");
            check(bwk[0].used_tier2 == 0u && bwk[0].used_fallback == 0u && bwk[1].used_tier2 == 1u &&
                      bwk[1].used_fallback == 0u && bwk[2].used_tier2 == 1u && bwk[2].used_fallback == 1u &&
                      bwk[3].used_tier2 == 0u && bwk[3].used_fallback == 0u && bwk[4].used_tier2 == 1u &&
                      bwk[4].used_fallback == 0u,
                  "batch mixed B=5: per-slot Tier-1 / Tier-2 / Full-Fallback flags exact");
        }

        // 3b. CUDA Graph capture ONCE (bucket=16) and replay across: all-Tier-1 (B=16), Tier-2 subset (B=3, slot 1 = Tier2),
        //     active-slot Tier-2 -> Tier-1 transition (B=3, slot 1 = Tier1), and full-fallback (B=1), plus exact logit bits!
        {
            const uint32_t bucket = 16;
            GraphKey key{};
            key.step_kind = 4u; key.rows = 1u; key.batch_bucket = bucket; key.spec_mode = 0xE8u; key.flags = 8u;
            const BufferView out_b = tok_hs.view(static_cast<uint64_t>(kTokGuard) * 4u, static_cast<uint64_t>(bucket) * 4u);
            uint32_t graph_mism = 0u, logit_mism = 0u, tier_flags_ok = 0u;
            const uint32_t kBs[4] = {16u, 3u, 3u, 1u};
            for (uint32_t step = 0; step < 4u; ++step) {
                const uint32_t B = kBs[step];
                ctrl.as<Qw4BatchCtrl>()->active_count = B;
                for (uint32_t b = 0; b < B; ++b) {
                    const std::vector<uint16_t>& src =
                        (step == 0u) ? x_t1 :
                        (step == 1u) ? ((b == 1u) ? x_t2 : x_t1) :
                        (step == 2u) ? x_t1 : // slot 1 transitions Tier 2 -> Tier 1 while active!
                        x_fb;
                    std::memcpy(bx.as<uint16_t>() + static_cast<size_t>(b) * D, src.data(), D * 2u);
                }
                int32_t* th = tok_hs.as<int32_t>();
                for (uint32_t i = 0; i < kMaxHeadScreenBatch + 2u * kTokGuard; ++i) th[i] = kTokCanary;
                Status gs = s.has_graph(key) ? s.launch_graph(key)
                                             : s.capture_and_launch(key, [&]() {
                                                   return qw4_head_screen_batch(s, st, d_ctrl, bw.view(), bx.view(), bucket, out_b);
                                               });
                if (!check_ok(gs, "graph batch step " + std::to_string(step))) return;
                Bf16GemvArgs ga{};
                ga.x = bx.view(); ga.w = bw.view(); ga.y = logits.view(); ga.rows = B; ga.n = V; ga.k = D; ga.out_f32 = true;
                check_ok(k.bf16_gemv(s, ga), "graph batch ref gemv");
                SamplerDispatchParams sp_p{};
                sp_p.logits_f32 = logits.view(); sp_p.out_tokens_i32 = tok_ref.view();
                sp_p.rows = B; sp_p.vocab_real = V; sp_p.vocab_stride = V;
                check_ok(st_dispatch_sample_greedy(s, sp_p), "graph batch ref greedy");
                std::vector<Qw4HeadScreenWork> bwk(B);
                check_ok(s.copy_d2h_async(bwk.data(), st.batch_work.view(0, static_cast<uint64_t>(B) * sizeof(Qw4HeadScreenWork)),
                                          static_cast<uint64_t>(B) * sizeof(Qw4HeadScreenWork)),
                         "copy graph batch_work");
                check_ok(s.synchronize(), "sync graph batch");

                for (uint32_t b = 0; b < B; ++b) {
                    const int32_t rtok = tok_ref.as<int32_t>()[b];
                    if (th[kTokGuard + b] != rtok) ++graph_mism;
                    uint32_t a_bits = 0, b_bits = 0;
                    const float ref_l_b = logits.as<float>()[static_cast<size_t>(b) * V + static_cast<size_t>(rtok)];
                    std::memcpy(&a_bits, &bwk[b].out_logit, 4);
                    std::memcpy(&b_bits, &ref_l_b, 4);
                    if (a_bits != b_bits) ++logit_mism;
                }
                if (step == 0u) {
                    bool all_t1 = true;
                    for (uint32_t b = 0; b < B; ++b) if (bwk[b].used_tier2 != 0u || bwk[b].used_fallback != 0u) all_t1 = false;
                    if (all_t1) ++tier_flags_ok;
                } else if (step == 1u) {
                    if (bwk[0].used_tier2 == 0u && bwk[1].used_tier2 == 1u && bwk[1].used_fallback == 0u && bwk[2].used_tier2 == 0u) ++tier_flags_ok;
                } else if (step == 2u) {
                    if (bwk[0].used_tier2 == 0u && bwk[1].used_tier2 == 0u && bwk[1].used_fallback == 0u && bwk[2].used_tier2 == 0u) ++tier_flags_ok;
                } else {
                    if (bwk[0].used_tier2 == 1u && bwk[0].used_fallback == 1u) ++tier_flags_ok;
                }
            }
            check(graph_mism == 0u && logit_mism == 0u && tier_flags_ok == 4u,
                  "graph-captured 2-tier batch (bucket=16): 0 token & logit-bit mismatches + Tier-2->Tier-1 active-slot transition");

            // 3c. Exercise buckets 2 and 4 (pass1_nvfp4_batch<2>/<4> and pass1_batch<2,true>/<4,true>)
            for (const uint32_t bkt : {2u, 4u}) {
                const uint32_t B = bkt;
                ctrl.as<Qw4BatchCtrl>()->active_count = B;
                for (uint32_t b = 0; b < B; ++b) {
                    const std::vector<uint16_t>& src = (b == B - 1u) ? x_t2 : x_t1;
                    std::memcpy(bx.as<uint16_t>() + static_cast<size_t>(b) * D, src.data(), D * 2u);
                }
                int32_t* th = tok_hs.as<int32_t>();
                for (uint32_t i = 0; i < kMaxHeadScreenBatch + 2u * kTokGuard; ++i) th[i] = kTokCanary;
                check_ok(qw4_head_screen_batch(s, st, d_ctrl, bw.view(), bx.view(), bkt, out_b),
                         "batch bucket=" + std::to_string(bkt));
                std::vector<Qw4HeadScreenWork> bwk(B);
                check_ok(s.copy_d2h_async(bwk.data(), st.batch_work.view(0, static_cast<uint64_t>(B) * sizeof(Qw4HeadScreenWork)),
                                          static_cast<uint64_t>(B) * sizeof(Qw4HeadScreenWork)),
                         "copy bkt batch_work");
                check_ok(s.synchronize(), "sync bkt batch");
                bool ok = true;
                for (uint32_t b = 0; b < B; ++b) {
                    const std::vector<uint16_t>& src = (b == B - 1u) ? x_t2 : x_t1;
                    float rl_b = 0.0f;
                    const uint32_t rt_b = ref_top1(w, src, V, D, &rl_b);
                    uint32_t a_bits = 0, b_bits = 0;
                    std::memcpy(&a_bits, &bwk[b].out_logit, 4);
                    std::memcpy(&b_bits, &rl_b, 4);
                    if (static_cast<uint32_t>(th[kTokGuard + b]) != rt_b || a_bits != b_bits) ok = false;
                    const uint32_t exp_t2 = (b == B - 1u) ? 1u : 0u;
                    if (bwk[b].used_tier2 != exp_t2 || bwk[b].used_fallback != 0u) ok = false;
                }
                check(ok, "2-tier batch bucket=" + std::to_string(bkt) + ": 0-bit-diff token/logit + selective Tier-2");
            }

            // 3d. R=1 2-tier CUDA Graph capture & multi-replay across Tier 1 -> Tier 2 -> Full Fallback -> Tier 1
            {
                GraphKey k1{};
                k1.step_kind = 4u; k1.rows = 1u; k1.batch_bucket = 1u; k1.spec_mode = 0xE9u; k1.flags = 9u;
                const std::vector<uint16_t>* seq_x[4] = {&x_t1, &x_t2, &x_fb, &x_t1};
                const uint32_t exp_t2[4] = {0u, 1u, 1u, 0u};
                const uint32_t exp_fb[4] = {0u, 0u, 1u, 0u};
                uint32_t ok_steps = 0u;
                for (uint32_t step = 0; step < 4u; ++step) {
                    std::memcpy(bx.host(), seq_x[step]->data(), D * 2u);
                    Status gs = s.has_graph(k1) ? s.launch_graph(k1)
                                                : s.capture_and_launch(k1, [&]() {
                                                      return qw4_head_screen_candidates(s, st, bw.view(), bx.view(), ot.view(), ol.view());
                                                  });
                    if (!check_ok(gs, "R=1 graph step")) break;
                    Qw4HeadScreenWork wk1{};
                    check_ok(head_screen_read_work(s, st, &wk1), "R=1 graph read work");
                    float rl1 = 0.0f;
                    const uint32_t rt1 = ref_top1(w, *seq_x[step], V, D, &rl1);
                    uint32_t a_bits = 0, b_bits = 0;
                    const float got_l1 = *ol.as<float>();
                    std::memcpy(&a_bits, &got_l1, 4);
                    std::memcpy(&b_bits, &rl1, 4);
                    if (static_cast<uint32_t>(*ot.as<int32_t>()) == rt1 && a_bits == b_bits &&
                        wk1.used_tier2 == exp_t2[step] && wk1.used_fallback == exp_fb[step]) {
                        ++ok_steps;
                    }
                }
                check(ok_steps == 4u, "graph-captured R=1 2-tier HeadScreen: 0-bit-diff & Tier-1/Tier-2/Full states across 4 replays");
            }

            // STATOR_NO_V08_NVFP4_HEAD_SCREEN=1 on batch
            setenv("STATOR_NO_V08_NVFP4_HEAD_SCREEN", "1", 1);
            ctrl.as<Qw4BatchCtrl>()->active_count = 2u;
            std::memcpy(bx.as<uint16_t>(), x_t2.data(), D * 2u);
            std::memcpy(bx.as<uint16_t>() + D, x_t1.data(), D * 2u);
            check_ok(qw4_head_screen_batch(s, st, d_ctrl, bw.view(), bx.view(), 2u, out_b), "batch env off");
            std::vector<Qw4HeadScreenWork> bwk(2u);
            check_ok(s.copy_d2h_async(bwk.data(), st.batch_work.view(0, 2u * sizeof(Qw4HeadScreenWork)),
                                      2u * sizeof(Qw4HeadScreenWork)),
                     "copy env-off batch_work");
            check_ok(s.synchronize(), "sync env-off batch");
            unsetenv("STATOR_NO_V08_NVFP4_HEAD_SCREEN");
            const int32_t* th = tok_hs.as<int32_t>() + kTokGuard;
            check(static_cast<uint32_t>(th[0]) == ref_top1(w, x_t2, V, D, &rl) &&
                      static_cast<uint32_t>(th[1]) == ref_top1(w, x_t1, V, D, &rl) &&
                      bwk[0].used_tier2 == 0u && bwk[1].used_tier2 == 0u,
                  "STATOR_NO_V08_NVFP4_HEAD_SCREEN=1 on batch: FP8 path exact");
        }
    }

    // 4. F1 Counterexample property tests: subnormal BF16 weights + large x, and subnormal x + large weights
    //    (must NEVER flush subnormal bounds to zero under --use_fast_math / -ftz=true).
    {
        const uint32_t V = 2, D = 2048;
        // 4a. Subnormal BF16 weights 0x0040 (2^-127) with x = all 1e10 (exact logit ~ 1.20e-25 > row 0 ~ 5e-26)
        {
            std::vector<uint16_t> w(static_cast<size_t>(V) * D, 0);
            w[0] = f2bf(5.0e-36f);
            for (uint32_t d = 0; d < D; ++d) w[D + d] = 0x0040u; // 2^-127 BF16 subnormal
            std::vector<uint16_t> x(D, f2bf(1.0e10f));
            Buf bw = alloc(dev, static_cast<uint64_t>(V) * D * 2u);
            Buf bx = alloc(dev, static_cast<uint64_t>(D) * 2u);
            Buf ot = alloc(dev, 4u);
            Buf ol = alloc(dev, 4u);
            std::memcpy(bw.host(), w.data(), w.size() * 2u);
            std::memcpy(bx.host(), x.data(), x.size() * 2u);
            HeadScreenState st;
            if (!check_ok(build_2tier_hs(dev, s, bw.view(), V, D, &st), "F1a build")) return;
            check_ok(qw4_head_screen_candidates(s, st, bw.view(), bx.view(), ot.view(), ol.view()), "F1a run");
            Qw4HeadScreenWork wk{};
            check_ok(head_screen_read_work(s, st, &wk), "F1a read");
            float rl = 0.0f;
            const uint32_t rt = ref_top1(w, x, V, D, &rl);
            uint32_t a_bits = 0, b_bits = 0;
            const float gl = *ol.as<float>();
            std::memcpy(&a_bits, &gl, 4);
            std::memcpy(&b_bits, &rl, 4);
            check(rt == 1u && *ot.as<int32_t>() == 1 && a_bits == b_bits && wk.used_fallback == 0u,
                  "F1a subnormal weight (2^-127) + large x (1e10): 0-bit-diff exact winner 1 (cand=" +
                      std::to_string(wk.num_cand) + ")");
        }

        // 4b. Tiny subnormal weight 0x0001 (2^-133) with x = all 1e15 (coeff4 < FLT_MIN)
        {
            std::vector<uint16_t> w(static_cast<size_t>(V) * D, 0);
            w[0] = f2bf(5.0e-39f); // 5e-39 * 1e15 = 5e-24 < 256 * 2^-133 * 1e15 (~2.35e-23)
            for (uint32_t d = 0; d < 256u; ++d) w[D + d] = 0x0001u;
            std::vector<uint16_t> x(D, f2bf(1.0e15f));
            Buf bw = alloc(dev, static_cast<uint64_t>(V) * D * 2u);
            Buf bx = alloc(dev, static_cast<uint64_t>(D) * 2u);
            Buf ot = alloc(dev, 4u);
            Buf ol = alloc(dev, 4u);
            std::memcpy(bw.host(), w.data(), w.size() * 2u);
            std::memcpy(bx.host(), x.data(), x.size() * 2u);
            HeadScreenState st;
            if (!check_ok(build_2tier_hs(dev, s, bw.view(), V, D, &st), "F1b build")) return;
            check_ok(qw4_head_screen_candidates(s, st, bw.view(), bx.view(), ot.view(), ol.view()), "F1b run");
            check_ok(s.synchronize(), "F1b sync");
            float rl = 0.0f;
            const uint32_t rt = ref_top1(w, x, V, D, &rl);
            uint32_t a_bits = 0, b_bits = 0;
            const float gl = *ol.as<float>();
            std::memcpy(&a_bits, &gl, 4);
            std::memcpy(&b_bits, &rl, 4);
            check(rt == 1u && *ot.as<int32_t>() == 1 && a_bits == b_bits,
                  "F1b tiny subnormal weight (2^-133) + x (1e15): 0-bit-diff exact winner 1");
        }

        // 4c. Symmetric: subnormal x (0x0040 = 2^-127) + large weights (row 0 = 1e24 on 1 elem -> 5.9e-15, row 1 = 1e22 on 2048 -> 1.2e-13)
        {
            std::vector<uint16_t> w(static_cast<size_t>(V) * D, 0);
            w[0] = f2bf(1.0e24f);
            for (uint32_t d = 0; d < D; ++d) w[D + d] = f2bf(1.0e22f);
            std::vector<uint16_t> x(D, 0x0040u);
            Buf bw = alloc(dev, static_cast<uint64_t>(V) * D * 2u);
            Buf bx = alloc(dev, static_cast<uint64_t>(D) * 2u);
            Buf ot = alloc(dev, 4u);
            Buf ol = alloc(dev, 4u);
            std::memcpy(bw.host(), w.data(), w.size() * 2u);
            std::memcpy(bx.host(), x.data(), x.size() * 2u);
            HeadScreenState st;
            if (!check_ok(build_2tier_hs(dev, s, bw.view(), V, D, &st), "F1c build")) return;
            check_ok(qw4_head_screen_candidates(s, st, bw.view(), bx.view(), ot.view(), ol.view()), "F1c run");
            check_ok(s.synchronize(), "F1c sync");
            float rl = 0.0f;
            const uint32_t rt = ref_top1(w, x, V, D, &rl);
            uint32_t a_bits = 0, b_bits = 0;
            const float gl = *ol.as<float>();
            std::memcpy(&a_bits, &gl, 4);
            std::memcpy(&b_bits, &rl, 4);
            check(rt == 1u && *ot.as<int32_t>() == 1 && a_bits == b_bits,
                  "F1c subnormal x (2^-127) + large weight: 0-bit-diff exact winner 1");
        }
    }

    // 5. ULP-level near-ties and non-finite (Inf / NaN) inputs
    {
        const uint32_t V = 128, D = 256;
        Rng rng(0x11112222ULL);
        std::vector<uint16_t> w(static_cast<size_t>(V) * D);
        fill_bf16(w.data(), w.size(), rng, 1.0f);
        // Row 10 and Row 77 identical except 1 BF16 ULP in element 0 (row 77 wins by 1 ULP on x > 0)
        std::memcpy(w.data() + static_cast<size_t>(10) * D, w.data() + static_cast<size_t>(77) * D, D * 2u);
        w[static_cast<size_t>(77) * D] = f2bf(1.0f);
        w[static_cast<size_t>(10) * D] = static_cast<uint16_t>(f2bf(1.0f) - 1u); // 1 BF16 ULP lower

        Buf bw = alloc(dev, static_cast<uint64_t>(V) * D * 2u);
        std::memcpy(bw.host(), w.data(), w.size() * 2u);
        HeadScreenState st;
        if (!check_ok(build_2tier_hs(dev, s, bw.view(), V, D, &st), "ULP/Inf build")) return;
        Buf bx = alloc(dev, static_cast<uint64_t>(D) * 2u);
        Buf ot = alloc(dev, 4u);
        Buf ol = alloc(dev, 4u);

        // 5a. ULP near-tie
        std::vector<uint16_t> xu(D);
        std::memcpy(xu.data(), w.data() + static_cast<size_t>(77) * D, D * 2u);
        xu[0] = f2bf(2.0f); // positive -> row 77 beats row 10 by 2 * 1 ULP
        std::memcpy(bx.host(), xu.data(), D * 2u);
        check_ok(qw4_head_screen_candidates(s, st, bw.view(), bx.view(), ot.view(), ol.view()), "ULP tie run");
        check_ok(s.synchronize(), "ULP tie sync");
        float rl = 0.0f;
        const uint32_t rt = ref_top1(w, xu, V, D, &rl);
        uint32_t a_bits = 0, b_bits = 0;
        const float gl = *ol.as<float>();
        std::memcpy(&a_bits, &gl, 4);
        std::memcpy(&b_bits, &rl, 4);
        check(rt == 77u && *ot.as<int32_t>() == 77 && a_bits == b_bits,
              "ULP-level near-tie (1 BF16 ULP difference): exact winner 77 & 0-bit-diff logit");

        // 5b. Non-finite T (+inf): head_exact_best sets force_fallback=1, prep_tier2 keeps used_tier2=0, full fallback exact
        std::vector<uint16_t> xi(D, 0);
        xi[0] = 0x7F80u; // BF16 +inf
        std::memcpy(bx.host(), xi.data(), D * 2u);
        check_ok(qw4_head_screen_candidates(s, st, bw.view(), bx.view(), ot.view(), ol.view()), "Inf input run");
        Qw4HeadScreenWork wk{};
        check_ok(head_screen_read_work(s, st, &wk), "Inf input read");
        Buf logits_1 = alloc(dev, static_cast<uint64_t>(V) * 4u);
        Buf tok_1 = alloc(dev, 4u);
        Bf16GemvArgs ga{};
        ga.x = bx.view(); ga.w = bw.view(); ga.y = logits_1.view(); ga.rows = 1u; ga.n = V; ga.k = D; ga.out_f32 = true;
        check_ok(k.bf16_gemv(s, ga), "Inf ref gemv");
        SamplerDispatchParams sp_p{};
        sp_p.logits_f32 = logits_1.view(); sp_p.out_tokens_i32 = tok_1.view();
        sp_p.rows = 1u; sp_p.vocab_real = V; sp_p.vocab_stride = V;
        check_ok(st_dispatch_sample_greedy(s, sp_p), "Inf ref greedy");
        check_ok(s.synchronize(), "Inf sync");
        check(*ot.as<int32_t>() == *tok_1.as<int32_t>() && wk.force_fallback == 1u && wk.used_tier2 == 0u &&
                  wk.used_fallback == 1u,
              "non-finite input (+inf): force_fallback=1, used_tier2=0, used_fallback=1, matches eager GEMV");

        // 5c. NaN input: all logits become NaN -> key maps NaN to -inf, lowest token id 0 wins, matches eager GEMV
        std::vector<uint16_t> xnan(D, 0);
        xnan[0] = 0x7FC0u; // BF16 quiet NaN
        std::memcpy(bx.host(), xnan.data(), D * 2u);
        check_ok(qw4_head_screen_candidates(s, st, bw.view(), bx.view(), ot.view(), ol.view()), "NaN input run");
        check_ok(head_screen_read_work(s, st, &wk), "NaN input read");
        check_ok(k.bf16_gemv(s, ga), "NaN ref gemv");
        check_ok(st_dispatch_sample_greedy(s, sp_p), "NaN ref greedy");
        check_ok(s.synchronize(), "NaN sync");
        check(*ot.as<int32_t>() == *tok_1.as<int32_t>() && wk.force_fallback == 1u && wk.used_tier2 == 0u &&
                  wk.used_fallback == 1u,
              "non-finite input (NaN): force_fallback=1, used_tier2=0, used_fallback=1, matches eager GEMV");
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
    test_v07_env();
    test_verify_head_screen(*dev);
    test_draft_nvfp4(*dev);
    test_head_screen_2tier_nvfp4(*dev);

    std::printf("\n%d checks, %d failures\n%s\n", g_checks, g_failures, g_failures == 0 ? "ALL PASS" : "FAILED");
    return g_failures == 0 ? 0 : 1;
}
