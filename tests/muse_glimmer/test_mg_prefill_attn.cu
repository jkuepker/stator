// tests/muse_glimmer/test_mg_prefill_attn.cu — GQA-grouped flash prefill attention (mg_prefill_attn.hpp) against the
// legacy one-head-per-CTA prefill kernels (mg_prefill_swa_attn / mg_prefill_full_attn) and an FP64 reference, plus a
// micro-benchmark.
//
// CPU section (always runs): variant selection (4 / 8 warps), SMEM formula (<= 99 KiB per CTA on GB10), 16-byte
//   eligibility predicates, STATOR_NO_MG_GQA_PREFILL_ATTN env helper.
// GPU section:
//   * contract matrix, TP=1 (32 q / 2 kv heads) and TP=2 (16 / 1), T in {128, 512, 2048}, hist_len in
//     {0, 2048, 8192, 16384}: SWA (ring_cap = window = 2048, garbage in never-committed ring slots) and paged full
//     attention (page_tokens 64, shuffled block table). Each case: GQA vs legacy over EVERY output element
//     (atol 1e-2, rtol 2e-2), GQA run twice => bitwise identical, FP64 spot rows (first / middle / last x 3 heads).
//   * edges: T = 1 / 33 / 70, G in {1, 3, 4, 16, 32}, small window with ring_cap > window and ring wrap,
//     page_tokens 1 / 3 / 16 / 64, masked (-1) block, truncated max_blocks (keys beyond => masked), both the 4-warp and
//     the 8-warp variants.
//   * dispatch: misaligned q => *_gqa Unsupported and *_or_gqa(use_gqa = true) == legacy bitwise; aligned
//     *_or_gqa(use_gqa = true) == *_gqa bitwise; use_gqa = false == legacy bitwise.
//   * argument guards (same Status codes as the legacy launchers), kernel resource audit (4 kernels, localSizeBytes 0).
//   * micro-benchmark (printed, never gating): legacy vs GQA ms and speedup for every contract-matrix case.
//
// Exit code: 0 = pass, 1 = failure, 77 = no CUDA device (the CPU section still runs and can fail with 1).

#include "models/muse_glimmer/kernels/mg_prefill_attn.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

using namespace stator;
using namespace stator::muse_glimmer::kernels;

namespace {

// =====================================================================================================================
// Reporting
// =====================================================================================================================
int g_checks   = 0;
int g_failures = 0;

__attribute__((format(printf, 2, 3))) bool report(bool ok, const char* f, ...) {
    ++g_checks;
    if (!ok) ++g_failures;
    std::printf("  [%s] ", ok ? "PASS" : "FAIL");
    va_list ap;
    va_start(ap, f);
    std::vprintf(f, ap);
    va_end(ap);
    std::printf("\n");
    return ok;
}

void section(const char* title) { std::printf("\n== %s ==\n", title); }

void print_summary() {
    std::printf("\n=== test_mg_prefill_attn: %d checks, %d failures ===\n", g_checks, g_failures);
}

// =====================================================================================================================
// RNG + numerics
// =====================================================================================================================
struct Rng {
    uint64_t s = 0;
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z          = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z          = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    uint32_t below(uint32_t n) { return n == 0u ? 0u : uint32_t(next() % n); }
    // Uniform in [-sqrt(3), sqrt(3)) (unit variance), cheap enough for multi-MB K / V fills.
    float unit() { return float(double(next() >> 11) * (3.4641016151377544 / 9007199254740992.0) - 1.7320508075688772); }
};
Rng g_rng{0x6A5E0F1A5E2026ULL};

uint16_t f2bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16) | 0x40u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}
float bf2f(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16;
    float          f;
    std::memcpy(&f, &u, 4);
    return f;
}
void fill_bf16(uint16_t* p, size_t n, float scale) {
    for (size_t i = 0; i < n; ++i) p[i] = f2bf(g_rng.unit() * scale);
}

bool match(double got, double ref, double atol, double rtol) {
    if (!std::isfinite(got) || !std::isfinite(ref)) return false;
    return std::fabs(got - ref) <= atol + rtol * std::fabs(ref);
}
struct Tally {
    uint64_t n = 0, bad = 0;
    double   worst = 0.0;
    void     add(double got, double ref, double atol, double rtol) {
        ++n;
        if (!match(got, ref, atol, rtol)) ++bad;
        const double d = std::fabs(got - ref);
        if (std::isfinite(d)) worst = std::max(worst, d);
        else worst = std::numeric_limits<double>::infinity();
    }
};

// out[d] = softmax(q . k * scale) v over the given key rows (FP64).
void attn_ref(const uint16_t* q, const std::vector<const uint16_t*>& kr, const std::vector<const uint16_t*>& vr,
              double scale, double* out) {
    for (uint32_t d = 0; d < kMgHeadDim; ++d) out[d] = 0.0;
    if (kr.empty()) return;
    std::vector<double> sc(kr.size());
    double              mx = -std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < kr.size(); ++i) {
        double dot = 0.0;
        for (uint32_t d = 0; d < kMgHeadDim; ++d) dot += double(bf2f(q[d])) * double(bf2f(kr[i][d]));
        sc[i] = dot * scale;
        mx    = std::max(mx, sc[i]);
    }
    double l = 0.0;
    for (size_t i = 0; i < kr.size(); ++i) {
        const double e = std::exp(sc[i] - mx);
        l += e;
        for (uint32_t d = 0; d < kMgHeadDim; ++d) out[d] += e * double(bf2f(vr[i][d]));
    }
    for (uint32_t d = 0; d < kMgHeadDim; ++d) out[d] /= l;
}

// =====================================================================================================================
// GPU harness (managed memory, one stream)
// =====================================================================================================================
cudaStream_t g_s = nullptr;

template <typename T>
struct DBuf {
    T*     p = nullptr;
    size_t n = 0;
    explicit DBuf(size_t count) : n(count) {
        const size_t bytes = std::max<size_t>(count, 1u) * sizeof(T);
        if (cudaMallocManaged(reinterpret_cast<void**>(&p), bytes) != cudaSuccess) {
            std::printf("cudaMallocManaged(%zu) failed\n", bytes);
            std::exit(1);
        }
        std::memset(static_cast<void*>(p), 0, bytes);
    }
    ~DBuf() {
        if (p != nullptr) (void)cudaFree(p);
    }
    DBuf(const DBuf&)            = delete;
    DBuf& operator=(const DBuf&) = delete;
    size_t bytes() const { return n * sizeof(T); }
};

bool sync_ok(const char* what) {
    cudaError_t e = cudaStreamSynchronize(g_s);
    if (e == cudaSuccess) e = cudaGetLastError();
    if (e != cudaSuccess) {
        report(false, "%s: CUDA error: %s", what, cudaGetErrorString(e));
        return false;
    }
    return true;
}
bool st_ok(const Status& st, const char* what) {
    if (!st.ok()) report(false, "%s: %s", what, st.message.c_str());
    return st.ok();
}

// Mean ms per launch over `iters` launches after one warm-up (< 0 => failure).
template <class F>
double time_ms(F&& launch, int iters) {
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    float       ms = -1.0f;
    bool        ok = cudaEventCreate(&e0) == cudaSuccess && cudaEventCreate(&e1) == cudaSuccess;
    ok             = ok && launch().ok() && cudaStreamSynchronize(g_s) == cudaSuccess;
    ok             = ok && cudaEventRecord(e0, g_s) == cudaSuccess;
    for (int i = 0; ok && i < iters; ++i) ok = launch().ok();
    ok = ok && cudaEventRecord(e1, g_s) == cudaSuccess && cudaEventSynchronize(e1) == cudaSuccess &&
         cudaEventElapsedTime(&ms, e0, e1) == cudaSuccess;
    if (e0 != nullptr) (void)cudaEventDestroy(e0);
    if (e1 != nullptr) (void)cudaEventDestroy(e1);
    return ok ? double(ms) / iters : -1.0;
}

int bench_iters(uint32_t T, uint32_t keys) { return (uint64_t(T) * keys > (uint64_t(1) << 24)) ? 5 : 20; }

void print_bench(const char* kind, uint32_t qh, uint32_t kvh, uint32_t T, uint32_t hist, double ms_leg, double ms_gqa) {
    std::printf("  [BENCH] %-4s %2u/%u heads (%s) T %5u hist %5u: legacy %8.3f ms  gqa %8.3f ms  speedup x%.2f  "
                "(%u-warp CTAs)\n",
                kind, qh, kvh, kvh == 1u ? "TP=2" : "TP=1", T, hist, ms_leg, ms_gqa,
                ms_gqa > 0.0 ? ms_leg / ms_gqa : 0.0, mg_prefill_gqa_attn_warps(T, qh, kvh));
}

// Compares GQA vs legacy over all elements + GQA vs GQA bitwise; returns the tallies through `t`.
void compare_all(const DBuf<uint16_t>& gqa, const DBuf<uint16_t>& gqa2, const DBuf<uint16_t>& leg, Tally* t,
                 bool* bitwise_repeat) {
    *bitwise_repeat = std::memcmp(gqa.p, gqa2.p, gqa.bytes()) == 0;
    for (size_t i = 0; i < gqa.n; ++i) t->add(bf2f(gqa.p[i]), bf2f(leg.p[i]), 1e-2, 2e-2);
}

// =====================================================================================================================
// SWA case
// =====================================================================================================================
void run_swa(uint32_t qh, uint32_t kvh, uint32_t hist, uint32_t T, uint32_t window, uint32_t cap, bool bench) {
    const uint32_t W = kvh * kMgHeadDim, QW = qh * kMgHeadDim, G = qh / kvh;
    const uint32_t p_min = hist > cap ? hist - cap : 0u;  // oldest committed position still in the ring
    const size_t   n_pos = size_t(hist) + T - p_min;
    std::vector<uint16_t> Kh(n_pos * W), Vh(n_pos * W);  // positions [p_min, hist + T)
    fill_bf16(Kh.data(), Kh.size(), 1.0f);
    fill_bf16(Vh.data(), Vh.size(), 1.0f);
    DBuf<uint16_t> kr(size_t(cap) * W), vr(size_t(cap) * W), kc(size_t(T) * W), vc(size_t(T) * W), q(size_t(T) * QW),
        o_leg(size_t(T) * QW), o_gqa(size_t(T) * QW), o_gqa2(size_t(T) * QW);
    fill_bf16(kr.p, kr.n, 40.0f);  // garbage in never-committed slots: a wrong read dominates the softmax
    fill_bf16(vr.p, vr.n, 1000.0f);
    for (uint32_t p = p_min; p < hist; ++p) {
        std::memcpy(kr.p + size_t(p % cap) * W, &Kh[size_t(p - p_min) * W], W * 2u);
        std::memcpy(vr.p + size_t(p % cap) * W, &Vh[size_t(p - p_min) * W], W * 2u);
    }
    std::memcpy(kc.p, &Kh[size_t(hist - p_min) * W], kc.bytes());
    std::memcpy(vc.p, &Vh[size_t(hist - p_min) * W], vc.bytes());
    fill_bf16(q.p, q.n, 2.0f);
    auto leg = [&]() {
        return mg_prefill_swa_attn(g_s, q.p, kc.p, vc.p, kr.p, vr.p, o_leg.p, T, int32_t(hist), qh, kvh, kMgHeadDim,
                                   cap, window);
    };
    auto gqa = [&](uint16_t* out) {
        return mg_prefill_swa_attn_gqa(g_s, q.p, kc.p, vc.p, kr.p, vr.p, out, T, int32_t(hist), qh, kvh, kMgHeadDim,
                                       cap, window);
    };
    if (!st_ok(leg(), "legacy swa") || !st_ok(gqa(o_gqa.p), "gqa swa") || !st_ok(gqa(o_gqa2.p), "gqa swa (repeat)") ||
        !sync_ok("swa"))
        return;
    Tally t, tf;
    bool  rep = false;
    compare_all(o_gqa, o_gqa2, o_leg, &t, &rep);
    std::vector<double> ref(kMgHeadDim);
    const uint32_t      rows[3]  = {0u, T / 2u, T - 1u};
    const uint32_t      heads[3] = {0u, G - 1u, qh - 1u};
    for (const uint32_t r : rows) {
        const int64_t qp = int64_t(hist) + r;
        int64_t       lo = std::max<int64_t>(int64_t(hist) - int64_t(cap), 0);
        if (window != 0u) lo = std::max<int64_t>(lo, qp + 1 - int64_t(window));
        for (const uint32_t h : heads) {
            const uint32_t               g = h / G;
            std::vector<const uint16_t*> kp, vp;
            for (int64_t p = lo; p <= qp; ++p) {
                kp.push_back(&Kh[size_t(p - p_min) * W + size_t(g) * kMgHeadDim]);
                vp.push_back(&Vh[size_t(p - p_min) * W + size_t(g) * kMgHeadDim]);
            }
            attn_ref(q.p + size_t(r) * QW + size_t(h) * kMgHeadDim, kp, vp, double(kMgSoftmaxScale), ref.data());
            for (uint32_t d = 0; d < kMgHeadDim; ++d)
                tf.add(bf2f(o_gqa.p[size_t(r) * QW + size_t(h) * kMgHeadDim + d]), ref[d], 2e-2, 2e-2);
        }
    }
    report(t.bad == 0u && tf.bad == 0u && rep,
           "swa  %2u/%u heads T %5u hist %5u window %4u ring %4u (%u-warp): vs legacy %" PRIu64 "/%" PRIu64
           " bad (worst %.3g), vs FP64 %" PRIu64 "/%" PRIu64 " bad (worst %.3g), repeat %s",
           qh, kvh, T, hist, window, cap, mg_prefill_gqa_attn_warps(T, qh, kvh), t.bad, t.n, t.worst, tf.bad, tf.n,
           tf.worst, rep ? "bitwise" : "DIFFERS");
    if (bench) {
        const uint32_t keys = std::min<uint32_t>(window == 0u ? hist + T : window, hist + T);
        const int      it   = bench_iters(T, keys);
        const double   ml   = time_ms(leg, it);
        const double   mq   = time_ms([&]() { return gqa(o_gqa.p); }, it);
        print_bench("swa", qh, kvh, T, hist, ml, mq);
    }
}

// =====================================================================================================================
// Paged full case
// =====================================================================================================================
// mask_blk >= 0 => block_table[mask_blk] = -1; trunc => max_blocks = blocks needed - trunc (trailing keys masked).
void run_full(uint32_t qh, uint32_t kvh, uint32_t pt, uint32_t pos0, uint32_t T, int32_t mask_blk, uint32_t trunc,
              bool bench) {
    const uint32_t W = kvh * kMgHeadDim, QW = qh * kMgHeadDim, G = qh / kvh, L = pos0 + T;
    const uint32_t nblk = (L + pt - 1u) / pt, pages = nblk + 2u, max_blocks = nblk > trunc ? nblk - trunc : 1u;
    std::vector<uint16_t> Kh(size_t(L) * W), Vh(size_t(L) * W);
    fill_bf16(Kh.data(), Kh.size(), 1.0f);
    fill_bf16(Vh.data(), Vh.size(), 1.0f);
    DBuf<uint16_t> kp(size_t(pages) * pt * W), vp(size_t(pages) * pt * W), q(size_t(T) * QW), o_leg(size_t(T) * QW),
        o_gqa(size_t(T) * QW), o_gqa2(size_t(T) * QW);
    DBuf<int32_t> table(max_blocks);
    fill_bf16(kp.p, kp.n, 40.0f);
    fill_bf16(vp.p, vp.n, 1000.0f);
    std::vector<int32_t> perm(pages);
    for (uint32_t i = 0; i < pages; ++i) perm[i] = int32_t(i);
    for (uint32_t i = pages; i > 1u; --i) std::swap(perm[i - 1u], perm[g_rng.below(i)]);
    for (uint32_t b = 0; b < max_blocks; ++b) table.p[b] = (int32_t(b) == mask_blk) ? -1 : perm[b];
    auto masked = [&](uint32_t p) { return p / pt >= max_blocks || table.p[p / pt] < 0; };
    for (uint32_t p = 0; p < L; ++p) {
        if (masked(p)) continue;
        const size_t off = (size_t(table.p[p / pt]) * pt + p % pt) * W;
        std::memcpy(kp.p + off, &Kh[size_t(p) * W], W * 2u);
        std::memcpy(vp.p + off, &Vh[size_t(p) * W], W * 2u);
    }
    fill_bf16(q.p, q.n, 2.0f);
    MgPagedKv kv{};
    kv.k_pool      = kp.p;
    kv.v_pool      = vp.p;
    kv.block_table = table.p;
    kv.page_tokens = pt;
    kv.num_pages   = pages;
    kv.max_blocks  = max_blocks;
    kv.kv_dtype    = KVDtype::BF16;
    auto leg       = [&]() { return mg_prefill_full_attn(g_s, q.p, kv, o_leg.p, T, int32_t(pos0), qh, kvh, kMgHeadDim); };
    auto gqa       = [&](uint16_t* out) {
        return mg_prefill_full_attn_gqa(g_s, q.p, kv, out, T, int32_t(pos0), qh, kvh, kMgHeadDim);
    };
    if (!st_ok(leg(), "legacy full") || !st_ok(gqa(o_gqa.p), "gqa full") ||
        !st_ok(gqa(o_gqa2.p), "gqa full (repeat)") || !sync_ok("full"))
        return;
    Tally t, tf;
    bool  rep = false;
    compare_all(o_gqa, o_gqa2, o_leg, &t, &rep);
    std::vector<double> ref(kMgHeadDim);
    const uint32_t      rows[3]  = {0u, T / 2u, T - 1u};
    const uint32_t      heads[3] = {0u, G - 1u, qh - 1u};
    for (const uint32_t r : rows) {
        for (const uint32_t h : heads) {
            const uint32_t               g = h / G;
            std::vector<const uint16_t*> kk, vv;
            for (uint32_t p = 0; p <= pos0 + r; ++p) {
                if (masked(p)) continue;
                kk.push_back(&Kh[size_t(p) * W + size_t(g) * kMgHeadDim]);
                vv.push_back(&Vh[size_t(p) * W + size_t(g) * kMgHeadDim]);
            }
            attn_ref(q.p + size_t(r) * QW + size_t(h) * kMgHeadDim, kk, vv, double(kMgSoftmaxScale), ref.data());
            for (uint32_t d = 0; d < kMgHeadDim; ++d)
                tf.add(bf2f(o_gqa.p[size_t(r) * QW + size_t(h) * kMgHeadDim + d]), ref[d], 2e-2, 2e-2);
        }
    }
    report(t.bad == 0u && tf.bad == 0u && rep,
           "full %2u/%u heads T %5u pos0 %5u page %3u mask %d max_blocks %u/%u (%u-warp): vs legacy %" PRIu64
           "/%" PRIu64 " bad (worst %.3g), vs FP64 %" PRIu64 "/%" PRIu64 " bad (worst %.3g), repeat %s",
           qh, kvh, T, pos0, pt, mask_blk, max_blocks, nblk, mg_prefill_gqa_attn_warps(T, qh, kvh), t.bad, t.n,
           t.worst, tf.bad, tf.n, tf.worst, rep ? "bitwise" : "DIFFERS");
    if (bench) {
        const int    it = bench_iters(T, L);
        const double ml = time_ms(leg, it);
        const double mq = time_ms([&]() { return gqa(o_gqa.p); }, it);
        print_bench("full", qh, kvh, T, pos0, ml, mq);
    }
}

// =====================================================================================================================
// CPU checks
// =====================================================================================================================
void test_cpu_helpers() {
    section("CPU: variant selection, SMEM, eligibility, env");
    report(mg_prefill_gqa_attn_warps(128, 16, 1) == 4u && mg_prefill_gqa_attn_warps(2048, 32, 2) == 8u &&
               mg_prefill_gqa_attn_warps(512, 16, 1) == 4u && mg_prefill_gqa_attn_warps(1024, 16, 1) == 8u &&
               mg_prefill_gqa_attn_warps(1, 32, 2) == 4u,
           "4-warp variant below %u CTAs (T 128 / 512 TP=2 => 4 warps; T 1024 TP=2, T 2048 TP=1 => 8 warps)",
           kMgGqaPrefillSmallGridCtas);
    bool mono = true;
    for (uint32_t T = 1; T <= 4096u; ++T)
        mono = mono && mg_prefill_gqa_attn_warps(T, 16, 1) <= mg_prefill_gqa_attn_warps(T + 1u, 16, 1);
    report(mono, "variant selection monotone in t_rows");
    report(mg_prefill_gqa_attn_smem_bytes(8) == 69760u && mg_prefill_gqa_attn_smem_bytes(4) == 34880u &&
               mg_prefill_gqa_attn_smem_bytes(8) <= 99u * 1024u,
           "dynamic SMEM 69760 B (8 warps) / 34880 B (4 warps) <= 99 KiB");
    alignas(16) static uint16_t buf[64];
    MgPagedKv                    kv{};
    kv.k_pool = buf;
    kv.v_pool = buf + 8;
    report(mg_prefill_swa_attn_gqa_eligible(buf, buf, buf + 8, buf + 16, buf + 24, buf + 32) &&
               !mg_prefill_swa_attn_gqa_eligible(buf + 2, buf, buf, buf, buf, buf) &&
               !mg_prefill_swa_attn_gqa_eligible(buf, buf, buf, buf, buf + 1, buf) &&
               mg_prefill_full_attn_gqa_eligible(buf, kv, buf + 40) && !mg_prefill_full_attn_gqa_eligible(buf, kv, buf + 4),
           "16-byte eligibility predicates");
    const char* prev     = std::getenv(kMgNoGqaPrefillAttnEnv);
    std::string prev_val = prev != nullptr ? prev : "";
    (void)unsetenv(kMgNoGqaPrefillAttnEnv);
    const bool e_unset = mg_gqa_prefill_attn_enabled_from_env();
    (void)setenv(kMgNoGqaPrefillAttnEnv, "", 1);
    const bool e_empty = mg_gqa_prefill_attn_enabled_from_env();
    (void)setenv(kMgNoGqaPrefillAttnEnv, "0", 1);
    const bool e_zero = mg_gqa_prefill_attn_enabled_from_env();
    (void)setenv(kMgNoGqaPrefillAttnEnv, "1", 1);
    const bool e_one = mg_gqa_prefill_attn_enabled_from_env();
    (void)setenv(kMgNoGqaPrefillAttnEnv, "yes", 1);
    const bool e_yes = mg_gqa_prefill_attn_enabled_from_env();
    if (prev != nullptr) (void)setenv(kMgNoGqaPrefillAttnEnv, prev_val.c_str(), 1);
    else (void)unsetenv(kMgNoGqaPrefillAttnEnv);
    report(e_unset && e_empty && e_zero && !e_one && !e_yes && std::strcmp(kMgNoGqaPrefillAttnEnv,
                                                                           "STATOR_NO_MG_GQA_PREFILL_ATTN") == 0,
           "STATOR_NO_MG_GQA_PREFILL_ATTN: unset / \"\" / \"0\" => enabled, \"1\" / \"yes\" => disabled");
}

// =====================================================================================================================
// Dispatch, guards, audit
// =====================================================================================================================
void test_dispatch() {
    section("dispatch (*_or_gqa) + 16-byte fallback");
    const uint32_t qh = 16, kvh = 1, T = 70, hist = 2100, cap = kMgSwaRingCap, W = kvh * kMgHeadDim,
                   QW = qh * kMgHeadDim;
    DBuf<uint16_t> kr(size_t(cap) * W), vr(size_t(cap) * W), kc(size_t(T) * W), vc(size_t(T) * W),
        qbuf(size_t(T) * QW + 8u), o1(size_t(T) * QW), o2(size_t(T) * QW), o3(size_t(T) * QW);
    fill_bf16(kr.p, kr.n, 1.0f);
    fill_bf16(vr.p, vr.n, 1.0f);
    fill_bf16(kc.p, kc.n, 1.0f);
    fill_bf16(vc.p, vc.n, 1.0f);
    fill_bf16(qbuf.p, qbuf.n, 2.0f);
    const uint16_t* qa = qbuf.p;       // 16-byte aligned
    const uint16_t* qm = qbuf.p + 2;   // 4-byte aligned only (legacy OK, GQA ineligible)
    const Status    s_mis = mg_prefill_swa_attn_gqa(g_s, qm, kc.p, vc.p, kr.p, vr.p, o1.p, T, hist, qh, kvh, 128, cap);
    bool            ok    = s_mis.code == ErrorCode::Unsupported;
    ok = ok && st_ok(mg_prefill_swa_attn(g_s, qm, kc.p, vc.p, kr.p, vr.p, o1.p, T, hist, qh, kvh, 128, cap), "legacy") &&
         st_ok(mg_prefill_swa_attn_or_gqa(g_s, qm, kc.p, vc.p, kr.p, vr.p, o2.p, T, hist, qh, kvh, 128, cap, true),
               "or_gqa misaligned") &&
         sync_ok("dispatch misaligned");
    const bool fb = ok && std::memcmp(o1.p, o2.p, o1.bytes()) == 0;
    report(s_mis.code == ErrorCode::Unsupported && fb,
           "misaligned q: *_gqa => Unsupported, *_or_gqa(use_gqa) == legacy bitwise");
    ok = st_ok(mg_prefill_swa_attn_gqa(g_s, qa, kc.p, vc.p, kr.p, vr.p, o1.p, T, hist, qh, kvh, 128, cap), "gqa") &&
         st_ok(mg_prefill_swa_attn_or_gqa(g_s, qa, kc.p, vc.p, kr.p, vr.p, o2.p, T, hist, qh, kvh, 128, cap, true),
               "or_gqa") &&
         st_ok(mg_prefill_swa_attn_or_gqa(g_s, qa, kc.p, vc.p, kr.p, vr.p, o3.p, T, hist, qh, kvh, 128, cap, false),
               "or_gqa off") &&
         sync_ok("dispatch aligned");
    const bool same_gqa = ok && std::memcmp(o1.p, o2.p, o1.bytes()) == 0;
    ok = ok && st_ok(mg_prefill_swa_attn(g_s, qa, kc.p, vc.p, kr.p, vr.p, o1.p, T, hist, qh, kvh, 128, cap), "legacy") &&
         sync_ok("legacy aligned");
    const bool same_leg = ok && std::memcmp(o1.p, o3.p, o1.bytes()) == 0;
    report(same_gqa && same_leg, "aligned: *_or_gqa(true) == *_gqa bitwise, *_or_gqa(false) == legacy bitwise");

    // Full: misaligned pool => Unsupported + fallback.
    const uint32_t pt = 16, L = 300, nblk = (L + pt - 1u) / pt;
    DBuf<uint16_t> kp(size_t(nblk) * pt * W + 8u), vp(size_t(nblk) * pt * W + 8u), qf(size_t(T) * QW);
    DBuf<int32_t>  table(nblk);
    fill_bf16(kp.p, kp.n, 1.0f);
    fill_bf16(vp.p, vp.n, 1.0f);
    fill_bf16(qf.p, qf.n, 2.0f);
    for (uint32_t b = 0; b < nblk; ++b) table.p[b] = int32_t(b);
    MgPagedKv kv{};
    kv.k_pool      = kp.p + 2;
    kv.v_pool      = vp.p;
    kv.block_table = table.p;
    kv.page_tokens = pt;
    kv.num_pages   = nblk;
    kv.max_blocks  = nblk;
    const Status f_mis = mg_prefill_full_attn_gqa(g_s, qf.p, kv, o1.p, T, int32_t(L - T), qh, kvh, 128);
    ok = st_ok(mg_prefill_full_attn(g_s, qf.p, kv, o1.p, T, int32_t(L - T), qh, kvh, 128), "legacy full") &&
         st_ok(mg_prefill_full_attn_or_gqa(g_s, qf.p, kv, o2.p, T, int32_t(L - T), qh, kvh, 128, true),
               "or_gqa full") &&
         sync_ok("full dispatch");
    report(f_mis.code == ErrorCode::Unsupported && ok && std::memcmp(o1.p, o2.p, o1.bytes()) == 0,
           "misaligned k_pool: full *_gqa => Unsupported, *_or_gqa(use_gqa) == legacy bitwise");
}

void test_guards() {
    section("argument guards");
    DBuf<uint16_t> buf(size_t(64) * 1024);
    uint16_t*      b = buf.p;
    const Status   s0 = mg_prefill_swa_attn_gqa(g_s, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, 32, 2,
                                                128, 2048);
    const Status   s1 = mg_prefill_swa_attn_gqa(g_s, b, b, b, b, b, b, kMgMaxPrefillRows + 1u, 0, 32, 2, 128, 2048);
    const Status   s2 = mg_prefill_swa_attn_gqa(g_s, b, b, b, b, b, b, 4, 0, 32, 2, 64, 2048);
    const Status   s3 = mg_prefill_swa_attn_gqa(g_s, b, b, b, b, b, b, 4, 0, 32, 3, 128, 2048);
    const Status   s4 = mg_prefill_swa_attn_gqa(g_s, b, b, b, b, b, b, 4, 0, 32, 2, 128, 1024);
    const Status   s5 = mg_prefill_swa_attn_gqa(g_s, b, b, b, b, b, b, 4, -1, 32, 2, 128, 2048);
    const Status   s6 = mg_prefill_swa_attn_gqa(g_s, b, nullptr, b, b, b, b, 4, 0, 32, 2, 128, 2048);
    const Status   s7 = mg_prefill_swa_attn_gqa(g_s, b, b, b, b, b, b, 4, INT32_MAX - 2, 32, 2, 128, 2048);
    MgPagedKv      kv{};
    kv.k_pool = kv.v_pool = b;
    kv.block_table        = reinterpret_cast<const int32_t*>(b);
    kv.page_tokens = kv.num_pages = kv.max_blocks = 1;
    kv.kv_dtype                                   = KVDtype::FP4_E2M1_G16;
    const Status f0                               = mg_prefill_full_attn_gqa(g_s, b, kv, b, 1, 0, 32, 2, 128);
    kv.kv_dtype                                   = KVDtype::BF16;
    const Status f1                               = mg_prefill_full_attn_gqa(g_s, b, kv, b, 1, -1, 32, 2, 128);
    kv.page_tokens                                = 0;
    const Status f2                               = mg_prefill_full_attn_gqa(g_s, b, kv, b, 1, 0, 32, 2, 128);
    kv.page_tokens                                = 1;
    kv.block_table                                = nullptr;
    const Status f3                               = mg_prefill_full_attn_gqa(g_s, b, kv, b, 1, 0, 32, 2, 128);
    report(s0.ok() && s1.code == ErrorCode::InvalidArgument && s2.code == ErrorCode::Unsupported &&
               s3.code == ErrorCode::InvalidArgument && s4.code == ErrorCode::InvalidArgument &&
               s5.code == ErrorCode::InvalidArgument && s6.code == ErrorCode::InvalidArgument &&
               s7.code == ErrorCode::InvalidArgument && f0.code == ErrorCode::Unsupported &&
               f1.code == ErrorCode::InvalidArgument && f2.code == ErrorCode::InvalidArgument &&
               f3.code == ErrorCode::InvalidArgument && sync_ok("guards"),
           "t_rows 0 no-op, t_rows > max, head_dim 64, 32 %% 3, ring_cap < window, hist < 0, null K, int32 overflow, "
           "FP4 KV, pos0 < 0, page_tokens 0, null table");
}

void test_kv_reuse_selection() {
    bool ok = mg_prefill_gqa_attn_kv_reuse_selected(565u, 32u, 2u) && !mg_prefill_gqa_attn_kv_reuse_selected(564u, 32u, 2u) &&
              mg_prefill_gqa_attn_kv_reuse_selected(1141u, 16u, 1u) && !mg_prefill_gqa_attn_kv_reuse_selected(1140u, 16u, 1u) &&
              !mg_prefill_gqa_attn_kv_reuse_selected(4096u, 32u, 0u) && !mg_prefill_gqa_attn_kv_reuse_selected(4096u, 32u, 3u);
    for (uint32_t T = 1; T <= 4160u; ++T)
        ok = ok && (!mg_prefill_gqa_attn_kv_reuse_selected(T, 32, 2) || mg_prefill_gqa_attn_warps(T, 32, 2) == 8u);
    report(ok && kMgGqaKvReuseSmemBytes == 84032u && kMgGqaKvReuseSmemBytes <= 99u * 1024u,
           "kv_reuse selection thresholds and SMEM (84032 B <= 99 KiB)");
}

void test_attrs() {
    section("kernel resource audit");
    uint32_t     lb = 0, regs = 0, nk = 0;
    const Status st = mg_prefill_attn_gqa_kernel_attrs_for_test(&lb, &regs, &nk);
    report(st.ok() && lb == 0u && nk == 4u && regs <= 255u,
           "mg_prefill_gqa_attn_kernel<{swa,paged} x {4,8} warps>: %u kernels (want 4), max localSizeBytes %u (want 0), "
           "max regs %u%s%s",
           nk, lb, regs, st.ok() ? "" : " -- ", st.ok() ? "" : st.message.c_str());

    uint32_t     mlb = 0, mregs = 0, mnk = 0;
    const Status mst = mg_prefill_attn_gqa_mma_kernel_attrs_for_test(&mlb, &mregs, &mnk);
    report(mst.ok() && mlb == 0u && mnk == 8u && mregs <= 255u,
           "mg_prefill_gqa_attn_mma_kernel<{swa,paged} x {4,8} warps x {ungated,gated}>: %u kernels (want 8), "
           "max localSizeBytes %u (want 0), max regs %u%s%s",
           mnk, mlb, mregs, mst.ok() ? "" : " -- ", mst.ok() ? "" : mst.message.c_str());
}

void run_swa_mma(uint32_t qh, uint32_t kvh, uint32_t hist, uint32_t T, uint32_t window, uint32_t cap, bool bench) {
    const uint32_t W = kvh * kMgHeadDim, QW = qh * kMgHeadDim;
    const uint32_t p_min = hist > cap ? hist - cap : 0u;
    const size_t   n_pos = size_t(hist) + T - p_min;
    std::vector<uint16_t> Kh(n_pos * W), Vh(n_pos * W);
    fill_bf16(Kh.data(), Kh.size(), 1.0f);
    fill_bf16(Vh.data(), Vh.size(), 1.0f);
    DBuf<uint16_t> kr(size_t(cap) * W), vr(size_t(cap) * W), kc(size_t(T) * W), vc(size_t(T) * W), q(size_t(T) * QW),
        g(size_t(T) * QW), o_ref(size_t(T) * QW), o_ref_g(size_t(T) * QW), o_mma(size_t(T) * QW),
        o_mma_g(size_t(T) * QW);
    for (uint32_t p = p_min; p < hist; ++p) {
        std::memcpy(kr.p + size_t(p % cap) * W, &Kh[size_t(p - p_min) * W], W * 2u);
        std::memcpy(vr.p + size_t(p % cap) * W, &Vh[size_t(p - p_min) * W], W * 2u);
    }
    std::memcpy(kc.p, &Kh[size_t(hist - p_min) * W], kc.bytes());
    std::memcpy(vc.p, &Vh[size_t(hist - p_min) * W], vc.bytes());
    fill_bf16(q.p, q.n, 2.0f);
    fill_bf16(g.p, g.n, 1.5f);

    auto ref_fn = [&]() {
        return mg_prefill_swa_attn_gqa(g_s, q.p, kc.p, vc.p, kr.p, vr.p, o_ref.p, T, int32_t(hist), qh, kvh, kMgHeadDim,
                                       cap, window);
    };
    auto mma_fn = [&]() {
        return mg_prefill_swa_attn_gqa_mma(g_s, q.p, kc.p, vc.p, kr.p, vr.p, o_mma.p, T, int32_t(hist), qh, kvh,
                                           kMgHeadDim, cap, window, kMgSoftmaxScale, nullptr);
    };
    auto mma_g_fn = [&]() {
        return mg_prefill_swa_attn_gqa_mma(g_s, q.p, kc.p, vc.p, kr.p, vr.p, o_mma_g.p, T, int32_t(hist), qh, kvh,
                                           kMgHeadDim, cap, window, kMgSoftmaxScale, g.p);
    };
    if (!st_ok(ref_fn(), "swa ref") ||
        !st_ok(mg_attn_gate_exact(g_s, o_ref.p, g.p, o_ref_g.p, T, QW), "swa ref gate") ||
        !st_ok(mma_fn(), "swa mma") || !st_ok(mma_g_fn(), "swa mma gated") || !sync_ok("swa mma"))
        return;

    Tally t_u, t_g;
    for (size_t i = 0; i < o_mma.n; ++i) t_u.add(bf2f(o_mma.p[i]), bf2f(o_ref.p[i]), 1e-2, 2e-2);
    for (size_t i = 0; i < o_mma_g.n; ++i) t_g.add(bf2f(o_mma_g.p[i]), bf2f(o_ref_g.p[i]), 1e-2, 2e-2);
    report(t_u.bad == 0u && t_g.bad == 0u,
           "swa_mma %2u/%u T %4u hist %5u: ungated %" PRIu64 "/%" PRIu64 " bad (worst %.3g), gated %" PRIu64
           "/%" PRIu64 " bad (worst %.3g)",
           qh, kvh, T, hist, t_u.bad, t_u.n, t_u.worst, t_g.bad, t_g.n, t_g.worst);
    if (bench) {
        const uint32_t keys = std::min<uint32_t>(window == 0u ? hist + T : window, hist + T);
        const int      it   = bench_iters(T, keys);
        const double   mr   = time_ms([&]() {
            const Status s1 = ref_fn();
            return s1.ok() ? mg_attn_gate_exact(g_s, o_ref.p, g.p, o_ref_g.p, T, QW) : s1;
        }, it);
        const double   mu   = time_ms(mma_fn, it);
        const double   mg   = time_ms(mma_g_fn, it);
        std::printf("  [BENCH] swa_mma  %2u/%u T %4u hist %5u: gqa+gate %7.3f ms  mma %7.3f ms  mma+gate %7.3f ms  "
                    "speedup x%.2f\n",
                    qh, kvh, T, hist, mr, mu, mg, mg > 0.0 ? mr / mg : 0.0);
    }
}

void run_full_mma(uint32_t qh, uint32_t kvh, uint32_t pt, uint32_t pos0, uint32_t T, bool bench) {
    const uint32_t W = kvh * kMgHeadDim, QW = qh * kMgHeadDim, L = pos0 + T;
    const uint32_t nblk = (L + pt - 1u) / pt, pages = nblk + 2u;
    std::vector<uint16_t> Kh(size_t(L) * W), Vh(size_t(L) * W);
    fill_bf16(Kh.data(), Kh.size(), 1.0f);
    fill_bf16(Vh.data(), Vh.size(), 1.0f);
    DBuf<uint16_t> kp(size_t(pages) * pt * W), vp(size_t(pages) * pt * W), q(size_t(T) * QW), g(size_t(T) * QW),
        o_ref(size_t(T) * QW), o_ref_g(size_t(T) * QW), o_mma(size_t(T) * QW), o_mma_g(size_t(T) * QW);
    DBuf<int32_t> table(nblk);
    for (uint32_t b = 0; b < nblk; ++b) table.p[b] = int32_t(b);
    for (uint32_t p = 0; p < L; ++p) {
        const size_t off = (size_t(table.p[p / pt]) * pt + p % pt) * W;
        std::memcpy(kp.p + off, &Kh[size_t(p) * W], W * 2u);
        std::memcpy(vp.p + off, &Vh[size_t(p) * W], W * 2u);
    }
    fill_bf16(q.p, q.n, 2.0f);
    fill_bf16(g.p, g.n, 1.5f);
    MgPagedKv kv{};
    kv.k_pool      = kp.p;
    kv.v_pool      = vp.p;
    kv.block_table = table.p;
    kv.page_tokens = pt;
    kv.num_pages   = pages;
    kv.max_blocks  = nblk;
    kv.kv_dtype    = KVDtype::BF16;

    auto ref_fn = [&]() {
        return mg_prefill_full_attn_gqa(g_s, q.p, kv, o_ref.p, T, int32_t(pos0), qh, kvh, kMgHeadDim);
    };
    auto mma_fn = [&]() {
        return mg_prefill_full_attn_gqa_mma(g_s, q.p, kv, o_mma.p, T, int32_t(pos0), qh, kvh, kMgHeadDim,
                                            kMgSoftmaxScale, nullptr);
    };
    auto mma_g_fn = [&]() {
        return mg_prefill_full_attn_gqa_mma(g_s, q.p, kv, o_mma_g.p, T, int32_t(pos0), qh, kvh, kMgHeadDim,
                                            kMgSoftmaxScale, g.p);
    };
    if (!st_ok(ref_fn(), "full ref") ||
        !st_ok(mg_attn_gate_exact(g_s, o_ref.p, g.p, o_ref_g.p, T, QW), "full ref gate") ||
        !st_ok(mma_fn(), "full mma") || !st_ok(mma_g_fn(), "full mma gated") || !sync_ok("full mma"))
        return;

    Tally t_u, t_g;
    for (size_t i = 0; i < o_mma.n; ++i) t_u.add(bf2f(o_mma.p[i]), bf2f(o_ref.p[i]), 1e-2, 2e-2);
    for (size_t i = 0; i < o_mma_g.n; ++i) t_g.add(bf2f(o_mma_g.p[i]), bf2f(o_ref_g.p[i]), 1e-2, 2e-2);
    report(t_u.bad == 0u && t_g.bad == 0u,
           "full_mma %2u/%u T %4u pos0 %5u: ungated %" PRIu64 "/%" PRIu64 " bad (worst %.3g), gated %" PRIu64
           "/%" PRIu64 " bad (worst %.3g)",
           qh, kvh, T, pos0, t_u.bad, t_u.n, t_u.worst, t_g.bad, t_g.n, t_g.worst);
    if (bench) {
        const int    it = bench_iters(T, L);
        const double mr = time_ms([&]() {
            const Status s1 = ref_fn();
            return s1.ok() ? mg_attn_gate_exact(g_s, o_ref.p, g.p, o_ref_g.p, T, QW) : s1;
        }, it);
        const double mu = time_ms(mma_fn, it);
        const double mg = time_ms(mma_g_fn, it);
        std::printf("  [BENCH] full_mma %2u/%u T %4u pos0 %5u: gqa+gate %7.3f ms  mma %7.3f ms  mma+gate %7.3f ms  "
                    "speedup x%.2f\n",
                    qh, kvh, T, pos0, mr, mu, mg, mg > 0.0 ? mr / mg : 0.0);
    }
}

// ---- Round 1 KV-reuse kernel (16 warps) vs the 8- / 4-warp fast-math kernels -----------------------------------------
struct RelL2 {
    double   num = 0.0, den = 0.0;
    uint64_t diff_bits = 0, n = 0;
    void     add(const DBuf<uint16_t>& got, const DBuf<uint16_t>& ref) {
        for (size_t i = 0; i < ref.n; ++i) {
            const double g = bf2f(got.p[i]), r = bf2f(ref.p[i]);
            num += (g - r) * (g - r);
            den += r * r;
            diff_bits += got.p[i] != ref.p[i] ? 1u : 0u;
            ++n;
        }
    }
    double value() const { return den > 0.0 ? std::sqrt(num / den) : (num > 0.0 ? 1.0 : 0.0); }
};

// Outputs are bitwise equal when both kernels anchor their 64-key tiles at the same key: full attention, and SWA while the
// window start has not moved (hist + T <= window). A sliding window shifts the 64-key tile boundary across the window
// start, which changes BF16 P rounding by up to ~1 BF16 ULP (measured rel_l2 <= 7.2e-4): held to rel_l2 < 1e-3 while the
// aligned-grid oracle stays 0-bit exact.
void judge_reuse(const char* what, uint32_t T, uint32_t hist, bool want_bitwise, const RelL2& r) {
    report(want_bitwise ? r.diff_bits == 0u : r.value() < 1e-3,
           "%s T %4u hist %5u: %s, %" PRIu64 "/%" PRIu64 " elements differ, rel_l2 %.3g", what, T, hist,
           want_bitwise ? "want bitwise" : "want rel_l2 < 1e-3", r.diff_bits, r.n, r.value());
}

void run_swa_reuse(uint32_t qh, uint32_t kvh, uint32_t hist, uint32_t T) {
    const uint32_t cap = kMgSwaRingCap, window = kMgSlidingWindow, W = kvh * kMgHeadDim, QW = qh * kMgHeadDim;
    DBuf<uint16_t> kr(size_t(cap) * W), vr(size_t(cap) * W), kc(size_t(T) * W), vc(size_t(T) * W), q(size_t(T) * QW),
        g(size_t(T) * QW), o_ref(size_t(T) * QW), o_new(size_t(T) * QW);
    fill_bf16(kr.p, kr.n, 1.0f);
    fill_bf16(vr.p, vr.n, 1.0f);
    fill_bf16(kc.p, kc.n, 1.0f);
    fill_bf16(vc.p, vc.n, 1.0f);
    fill_bf16(q.p, q.n, 2.0f);
    fill_bf16(g.p, g.n, 1.5f);
    for (const bool gated : {false, true}) {
        const auto run = [&](uint16_t* out, bool reuse) {
            return mg_prefill_swa_attn_gqa_mma(g_s, q.p, kc.p, vc.p, kr.p, vr.p, out, T, int32_t(hist), qh, kvh, kMgHeadDim,
                                               cap, window, kMgSoftmaxScale, gated ? g.p : nullptr, reuse);
        };
        if (!st_ok(run(o_ref.p, false), "swa 8-warp") || !st_ok(run(o_new.p, true), "swa kv_reuse") || !sync_ok("swa reuse"))
            return;
        RelL2 r;
        r.add(o_new, o_ref);
        judge_reuse(gated ? "kv_reuse swa  gated  " : "kv_reuse swa  ungated", T, hist, true, r);
        if (gated) {
            const int    it = bench_iters(T, window);
            const double m0 = time_ms([&]() { return run(o_ref.p, false); }, it);
            const double m1 = time_ms([&]() { return run(o_new.p, true); }, it);
            std::printf("  [BENCH] kv_reuse swa  %2u/%u T %4u hist %5u: 8-warp %7.3f ms  16-warp %7.3f ms  x%.2f\n", qh, kvh, T,
                        hist, m0, m1, m1 > 0.0 ? m0 / m1 : 0.0);
        }
    }
}

// mask_blk >= 0: that page is unmapped (its keys are masked).
void run_full_reuse(uint32_t qh, uint32_t kvh, uint32_t pos0, uint32_t T, int32_t mask_blk) {
    const uint32_t pt = 64u, W = kvh * kMgHeadDim, QW = qh * kMgHeadDim, nblk = (pos0 + T + pt - 1u) / pt;
    DBuf<uint16_t> kp(size_t(nblk) * pt * W), vp(size_t(nblk) * pt * W), q(size_t(T) * QW), g(size_t(T) * QW),
        o_ref(size_t(T) * QW), o_new(size_t(T) * QW);
    DBuf<int32_t> table(nblk);
    for (uint32_t b = 0; b < nblk; ++b) table.p[b] = int32_t(b) == mask_blk ? -1 : int32_t(nblk - 1u - b);
    fill_bf16(kp.p, kp.n, 1.0f);
    fill_bf16(vp.p, vp.n, 1.0f);
    fill_bf16(q.p, q.n, 2.0f);
    fill_bf16(g.p, g.n, 1.5f);
    MgPagedKv kv{};
    kv.k_pool      = kp.p;
    kv.v_pool      = vp.p;
    kv.block_table = table.p;
    kv.page_tokens = pt;
    kv.num_pages   = nblk;
    kv.max_blocks  = nblk;
    kv.kv_dtype    = KVDtype::BF16;
    for (const bool gated : {false, true}) {
        const auto run = [&](uint16_t* out, bool reuse) {
            return mg_prefill_full_attn_gqa_mma(g_s, q.p, kv, out, T, int32_t(pos0), qh, kvh, kMgHeadDim, kMgSoftmaxScale,
                                                gated ? g.p : nullptr, reuse);
        };
        if (!st_ok(run(o_ref.p, false), "full 8-warp") || !st_ok(run(o_new.p, true), "full kv_reuse") ||
            !sync_ok("full reuse"))
            return;
        RelL2 r;
        r.add(o_new, o_ref);
        judge_reuse(gated ? "kv_reuse full gated  " : "kv_reuse full ungated", T, pos0, true, r);
        if (gated && mask_blk < 0) {
            const int    it = bench_iters(T, pos0 + T);
            const double m0 = time_ms([&]() { return run(o_ref.p, false); }, it);
            const double m1 = time_ms([&]() { return run(o_new.p, true); }, it);
            std::printf("  [BENCH] kv_reuse full %2u/%u T %4u pos0 %5u: 8-warp %7.3f ms  16-warp %7.3f ms  x%.2f\n", qh, kvh, T,
                        pos0, m0, m1, m1 > 0.0 ? m0 / m1 : 0.0);
        }
    }
}

// ---- Campaign 2 Round 1: SWA kBM = 192 KV reuse (rollback STATOR_NO_MG_C2R1_SWA_BM192=1) ------------------------------
// Bit-exact oracle: the 8-warp kernel on the same absolute 64-key tile grid. Rollback (legacy 8-warp grid): bit-exact
// while the window has not moved, else rel_l2 < 1e-4.
void run_c2r1_swa(uint32_t qh, uint32_t kvh, uint32_t hist, uint32_t T) {
    const uint32_t cap = kMgSwaRingCap, window = kMgSlidingWindow, W = kvh * kMgHeadDim, QW = qh * kMgHeadDim;
    DBuf<uint16_t> kr(size_t(cap) * W), vr(size_t(cap) * W), kc(size_t(T) * W), vc(size_t(T) * W), q(size_t(T) * QW),
        g(size_t(T) * QW), o_old(size_t(T) * QW), o_ref(size_t(T) * QW), o_new(size_t(T) * QW);
    fill_bf16(kr.p, kr.n, 1.0f);
    fill_bf16(vr.p, vr.n, 1.0f);
    fill_bf16(kc.p, kc.n, 1.0f);
    fill_bf16(vc.p, vc.n, 1.0f);
    fill_bf16(q.p, q.n, 2.0f);
    fill_bf16(g.p, g.n, 1.5f);
    // Poison (BF16 NaN) the committed slots below the first row's window: no row may see them, and after a prefix restore
    // they hold nothing meaningful. The aligned tile grid starts below the window, so this checks its zero fill.
    const uint32_t lo_first = hist + 1u > window ? hist + 1u - window : 0u;
    for (uint32_t p = hist > cap ? hist - cap : 0u; p < lo_first; ++p) {
        const size_t off = size_t(p % cap) * W;
        if (cudaMemsetAsync(kr.p + off, 0xFF, size_t(W) * sizeof(uint16_t), g_s) != cudaSuccess ||
            cudaMemsetAsync(vr.p + off, 0xFF, size_t(W) * sizeof(uint16_t), g_s) != cudaSuccess) {
            report(false, "c2r1 swa: NaN fill failed");
            return;
        }
    }
    for (const bool gated : {false, true}) {
        const auto run = [&](uint16_t* out, bool bm192, bool aligned_tiles) {
            return mg_prefill_swa_attn_gqa_mma(g_s, q.p, kc.p, vc.p, kr.p, vr.p, out, T, int32_t(hist), qh, kvh,
                                               kMgHeadDim, cap, window, kMgSoftmaxScale, gated ? g.p : nullptr, true,
                                               bm192, aligned_tiles);
        };
        if (!st_ok(run(o_old.p, false, false), "c2r1 rollback") || !st_ok(run(o_ref.p, false, true), "c2r1 oracle") ||
            !st_ok(run(o_new.p, true, false), "c2r1 bm192") || !sync_ok("c2r1 swa"))
            return;
        RelL2 exact, legacy;
        exact.add(o_new, o_ref);
        legacy.add(o_new, o_old);
        judge_reuse(gated ? "c2r1 swa vs aligned 8-warp gated  " : "c2r1 swa vs aligned 8-warp ungated", T, hist, true,
                    exact);
        judge_reuse(gated ? "c2r1 swa vs rollback gated  " : "c2r1 swa vs rollback ungated", T, hist,
                    uint64_t(hist) + T <= window, legacy);
        if (gated) {
            const int    it = bench_iters(T, window);
            const double m0 = time_ms([&]() { return run(o_old.p, false, false); }, it);
            const double m1 = time_ms([&]() { return run(o_new.p, true, false); }, it);
            std::printf("  [BENCH] c2r1 swa %2u/%u T %4u hist %5u: 8-warp %7.3f ms  12-warp %7.3f ms  x%.2f\n", qh, kvh, T,
                        hist, m0, m1, m1 > 0.0 ? m0 / m1 : 0.0);
        }
    }
}

void test_c2r1_swa() {
    section("Campaign 2 Round 1: SWA 12-warp KV reuse");
    const uint32_t kTp[2][2] = {{32u, 2u}, {16u, 1u}};
    for (const auto& tp : kTp) {
        run_c2r1_swa(tp[0], tp[1], 0u, 2048u);
        run_c2r1_swa(tp[0], tp[1], 37u, 1777u);
        run_c2r1_swa(tp[0], tp[1], 0u, 4096u);
        run_c2r1_swa(tp[0], tp[1], 5000u, 4160u);
    }
    for (uint32_t i = 0; i < 6u; ++i) {  // randomized shapes (fixed seed)
        const uint32_t T = 1521u + uint32_t(g_rng.below(2400u)), h = uint32_t(g_rng.below(9000u));
        run_c2r1_swa(32u, 2u, h, T);
    }
}

void test_kv_reuse() {
    section("Round 1: 16-warp KV-reuse prefill attention vs the 8-warp kernel");
    uint32_t     lb = 1, regs = 0, nk = 0;
    const Status st = mg_prefill_attn_kvreuse_kernel_attrs_for_test(&lb, &regs, &nk);
    report(st.ok() && lb == 0u && nk == 4u && regs <= 168u,
           "%u kernels: max localSizeBytes %u (want 0), max regs %u (want <= 168)%s%s", nk, lb, regs, st.ok() ? "" : " -- ",
           st.ok() ? "" : st.message.c_str());
    const uint32_t kTp[2][2] = {{32u, 2u}, {16u, 1u}};
    for (const auto& tp : kTp) {
        // All above the selection threshold (753 / 1521 rows), unaligned to 16 positions, up to chunk + absorbed tail.
        for (const uint32_t T : {1521u, 1999u, 2048u, 4096u, 4160u}) {
            run_swa_reuse(tp[0], tp[1], 0u, T);
            run_swa_reuse(tp[0], tp[1], 5000u, T);  // wrapped ring, sliding window
            run_full_reuse(tp[0], tp[1], 0u, T, -1);
        }
        run_swa_reuse(tp[0], tp[1], 37u, 1777u);
        run_full_reuse(tp[0], tp[1], 2049u, 1777u, -1);
        run_full_reuse(tp[0], tp[1], 700u, 1601u, 5);  // unmapped page => masked tiles
    }
    for (uint32_t i = 0; i < 6u; ++i) {  // randomized shapes (fixed seed)
        const uint32_t T = 1521u + uint32_t(g_rng.below(2400u)), h = uint32_t(g_rng.below(9000u));
        run_swa_reuse(32u, 2u, h, T);
        run_full_reuse(32u, 2u, h, T, -1);
    }
}

} // namespace

int main() {
    std::printf("=== stator Muse-Glimmer GQA prefill attention (tests/muse_glimmer/test_mg_prefill_attn) ===\n");
    test_cpu_helpers();
    test_kv_reuse_selection();

    int               n_dev = 0;
    const cudaError_t pe    = cudaGetDeviceCount(&n_dev);
    if (pe != cudaSuccess || n_dev == 0) {
        std::printf("\nSKIP: no CUDA device (%s) -- GPU tests not run\n", cudaGetErrorString(pe));
        (void)cudaGetLastError();
        print_summary();
        return g_failures != 0 ? 1 : 77;
    }
    if (cudaStreamCreate(&g_s) != cudaSuccess) {
        report(false, "cudaStreamCreate failed");
        print_summary();
        return 1;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess)
        std::printf("Device: %s (sm_%d%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    test_attrs();
    test_guards();
    test_dispatch();

    section("edges (odd T, G in {1, 3, 4, 16, 32}, ring wrap with ring_cap > window, paged masks)");
    run_swa(16, 1, 0, 1, kMgSlidingWindow, kMgSwaRingCap, false);
    run_swa(16, 1, 0, 70, kMgSlidingWindow, kMgSwaRingCap, false);
    run_swa(32, 2, 2047, 33, kMgSlidingWindow, kMgSwaRingCap, false);
    run_swa(6, 2, 3000, 70, 64, 100, false);     // G = 3, ring wrap, ring_cap > window
    run_swa(8, 2, 5000, 300, 300, 333, false);   // G = 4
    run_swa(2, 2, 100, 130, kMgSlidingWindow, kMgSwaRingCap, false);  // G = 1
    run_swa(32, 1, 4100, 200, kMgSlidingWindow, kMgSwaRingCap, false);  // G = 32
    run_swa(16, 1, 4100, 1500, kMgSlidingWindow, kMgSwaRingCap, false);  // 8-warp variant, ring wrap
    run_full(16, 1, 1, 0, 37, -1, 0, false);
    run_full(6, 2, 3, 50, 100, 5, 0, false);     // G = 3, masked block
    run_full(32, 2, 16, 700, 130, 2, 0, false);
    run_full(8, 2, 64, 500, 300, -1, 1, false);  // truncated max_blocks => trailing keys masked
    run_full(16, 1, 64, 3000, 1500, 7, 0, false);  // 8-warp variant, masked block

    section("contract matrix (TP=1 32/2, TP=2 16/1) x T {128, 512, 2048} x hist {0, 2048, 8192, 16384} + bench");
    const uint32_t kT[3]    = {128u, 512u, 2048u};
    const uint32_t kHist[4] = {0u, 2048u, 8192u, 16384u};
    const uint32_t kTp[2][2] = {{kMgNumQHeads, kMgNumKvHeads}, {kMgNumQHeads / 2u, kMgNumKvHeads / 2u}};
    for (const auto& tp : kTp) {
        for (const uint32_t T : kT) {
            for (const uint32_t hist : kHist) {
                run_swa(tp[0], tp[1], hist, T, kMgSlidingWindow, kMgSwaRingCap, true);
                run_full(tp[0], tp[1], 64, hist, T, -1, 0, true);
            }
        }
    }

    section("Wave G12 Lane P2: fast-math mg_prefill_{swa,full}_attn_gqa_mma + fused gate bench");
    const uint32_t kMmaT[2]    = {1024u, 2048u};
    const uint32_t kMmaHist[3] = {0u, 2048u, 16384u};
    for (const auto& tp : kTp) {
        for (const uint32_t T : kMmaT) {
            for (const uint32_t hist : kMmaHist) {
                run_swa_mma(tp[0], tp[1], hist, T, kMgSlidingWindow, kMgSwaRingCap, true);
                run_full_mma(tp[0], tp[1], 64, hist, T, true);
            }
        }
    }

    test_kv_reuse();

    test_c2r1_swa();

    (void)cudaStreamDestroy(g_s);
    print_summary();
    return g_failures != 0 ? 1 : 0;
}
