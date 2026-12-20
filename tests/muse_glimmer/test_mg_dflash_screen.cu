// tests/muse_glimmer/test_mg_dflash_screen.cu — Wave D lane D3 drafter kernels:
//   (3a) kernels/mg_dflash_screen.{hpp,cu}: 2-stage SVD lm_head screen
//     * rollback / tuning env helpers, invalid arguments, resource audit (localSizeBytes == 0)
//     * build: orthonormal basis (max |P P^T - I| < 1e-6), moved / freed ownership
//     * EXACTNESS: every returned (id, value) == the full mg_nvfp4_gemv_exact F32 logit (bitwise), descending by
//       mg_df_better, distinct ids — on [8192, 6656] and small edge shapes; when vocab_local <= shortlist_M (and every
//       slice holds <= 32 rows) the result == mg_df_top16_exact over the full logits (ids + value bits)
//     * RECALL: top-1 / top-16 >= 99 % on low-rank and spiked-Gaussian synthetic NVFP4 heads
//     * micro-benchmark (skip with --no-bench): screen top-16 vs mg_df_lm_head_top16_mma on [101024, 6656]
//   (3b) kernels/mg_dflash_fused_exact.{hpp,cu}: fused conv / norm == the unfused launch pairs (0-bit diff), guards,
//        resource audit; Wave G10c: randomized conv1 sweep (rows 1..16, H incl. 6656 / 8192 / H % 256 != 0 / H < 256,
//        power-of-two and other conv_g, conv_k 1 / 2, x BF16 / F32, +-0 / +-Inf / NaN / subnormal edge values) and a
//        conv1 micro-benchmark at the live shape (skip with --no-bench).
//
// Exit code: 0 = pass, 1 = failure, 77 = no CUDA device.

#include "models/muse_glimmer/kernels/mg_dflash_fused_exact.hpp"
#include "models/muse_glimmer/kernels/mg_dflash_kernels.hpp"
#include "models/muse_glimmer/kernels/mg_dflash_screen.hpp"
#include "models/muse_glimmer/kernels/mg_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

using namespace stator;
using namespace stator::muse_glimmer::kernels;

namespace {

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

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z          = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z          = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    uint32_t below(uint32_t n) { return n == 0u ? 0u : uint32_t(next() % n); }
    float    gauss() {
        const double u1 = (double(next() >> 11) + 1.0) / 9007199254740993.0;
        const double u2 = double(next() >> 11) / 9007199254740992.0;
        return float(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
    }
};

uint16_t f2bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16) | 0x40u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}
uint32_t fbits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

cudaStream_t g_s = nullptr;

template <typename T>
struct DBuf {
    T*     p = nullptr;
    size_t n = 0;
    explicit DBuf(size_t count) : n(count) {
        const size_t bytes = std::max<size_t>(count, 1u) * sizeof(T);
        if (cudaMallocManaged(reinterpret_cast<void**>(&p), bytes) != cudaSuccess) {
            (void)cudaGetLastError();
            p = nullptr;
            return;
        }
        std::memset(static_cast<void*>(p), 0, bytes);
    }
    ~DBuf() {
        if (p != nullptr) (void)cudaFree(p);
    }
    DBuf(const DBuf&)            = delete;
    DBuf& operator=(const DBuf&) = delete;
    size_t bytes() const { return std::max<size_t>(n, 1u) * sizeof(T); }
    void   fill_byte(uint8_t b) { std::memset(static_cast<void*>(p), b, bytes()); }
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

// =====================================================================================================================
// NVFP4 weights
// =====================================================================================================================
struct HostWeight {
    DBuf<uint8_t> w, sb;
    MgNvfp4Weight W{};
    bool          ok = false;
    HostWeight(uint32_t N, uint32_t K) : w(size_t(N) * K / 2u), sb(size_t(N) * K / 16u) {
        ok = w.p != nullptr && sb.p != nullptr;
        W  = MgNvfp4Weight{w.p, sb.p, 1.0f, N, K};
    }
};

// Random bytes: random nibbles, moderate E4M3 scales (fast; no structure).
void fill_random_weight(HostWeight& hw, Rng& r, float s2) {
    for (size_t i = 0; i < hw.w.n; i += 8u) {
        const uint64_t v = r.next();
        std::memcpy(hw.w.p + i, &v, std::min<size_t>(8u, hw.w.n - i));
    }
    for (size_t i = 0; i < hw.sb.n; ++i) hw.sb.p[i] = uint8_t(0x28u + r.below(0x20));
    hw.W.scalar_scale = s2;
}

// Host NVFP4 quantizer of a float row-major [N, K] matrix (nearest E4M3 block scale for amax / 6, nearest E2M1).
struct E4m3Table {
    std::vector<float> v;  // values of positive codes 1..126 (increasing)
    E4m3Table() {
        for (uint32_t c = 1; c <= 126u; ++c) v.push_back(mg_e4m3_value(uint8_t(c)));
    }
    uint8_t nearest(float t) const {
        const auto it = std::lower_bound(v.begin(), v.end(), t);
        size_t     i  = size_t(it - v.begin());
        if (i >= v.size()) return 126u;
        if (i > 0u && (t - v[i - 1u]) <= (v[i] - t)) --i;
        return uint8_t(i + 1u);
    }
};

uint32_t e2m1_code(float q) {
    static const float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float        a       = std::fabs(q);
    uint32_t           best    = 0;
    for (uint32_t i = 1; i < 8u; ++i)
        if (std::fabs(kMag[i] - a) < std::fabs(kMag[best] - a)) best = i;
    return best | (q < 0.0f && best != 0u ? 8u : 0u);
}

void quantize_weight(HostWeight& hw, const std::vector<float>& m) {
    static const E4m3Table tab;
    const uint32_t         N = hw.W.n, K = hw.W.k;
    for (uint32_t n = 0; n < N; ++n) {
        for (uint32_t b = 0; b < K / 16u; ++b) {
            const float* x    = m.data() + size_t(n) * K + size_t(b) * 16u;
            float        amax = 0.0f;
            for (uint32_t i = 0; i < 16u; ++i) amax = std::max(amax, std::fabs(x[i]));
            const uint8_t code = amax > 0.0f ? tab.nearest(amax / 6.0f) : uint8_t(0x38u);
            const float   s    = mg_e4m3_value(code);
            hw.sb.p[size_t(n) * (K / 16u) + b] = code;
            for (uint32_t j = 0; j < 8u; ++j) {
                const uint32_t lo = e2m1_code(x[2u * j] / s), hi = e2m1_code(x[2u * j + 1u] / s);
                hw.w.p[size_t(n) * (K / 2u) + size_t(b) * 8u + j] = uint8_t(lo | (hi << 4));
            }
        }
    }
    hw.W.scalar_scale = 1.0f;
}

// =====================================================================================================================
// 3a helpers: reference top-16 + checks
// =====================================================================================================================
struct Ref {
    DBuf<float>   logits;
    DBuf<int32_t> ids;
    DBuf<float>   vals;
    DBuf<uint8_t> scr;
    Ref(uint32_t rows, uint32_t V)
        : logits(size_t(rows) * V), ids(size_t(rows) * 16u), vals(size_t(rows) * 16u),
          scr(mg_df_top16_scratch_bytes(rows)) {}
};

bool ref_top16(const uint16_t* h, const MgNvfp4Weight& w, uint32_t rows, int32_t off, Ref& ref) {
    return st_ok(mg_nvfp4_gemv_exact(g_s, h, w, ref.logits.p, DType::F32, rows), "gemv exact") &&
           st_ok(mg_df_top16_exact(g_s, ref.logits.p, rows, w.n, 0u, off, ref.scr.p, ref.scr.bytes(), ref.ids.p,
                                   ref.vals.p),
                 "top16 exact") &&
           sync_ok("reference top16");
}

// Every returned id has the exact logit bits, ids are distinct and in range, order is descending by mg_df_better.
bool check_exact(const int32_t* ids, const float* vals, const Ref& ref, uint32_t rows, uint32_t V, int32_t off) {
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t j = 0; j < 16u; ++j) {
            const int32_t id = ids[r * 16u + j];
            if (id < 0) {
                if (fbits(vals[r * 16u + j]) != 0xFF800000u) return false;
                continue;
            }
            if (id < off || id >= off + int32_t(V)) return false;
            float lv = ref.logits.p[size_t(r) * V + size_t(id - off)];
            if (lv != lv) lv = -INFINITY;
            if (fbits(lv) != fbits(vals[r * 16u + j])) return false;
            for (uint32_t q = 0; q < j; ++q)
                if (ids[r * 16u + q] == id) return false;
            if (j > 0u && ids[r * 16u + j - 1u] >= 0 &&
                mg_df_better(vals[r * 16u + j], id, vals[r * 16u + j - 1u], ids[r * 16u + j - 1u]))
                return false;
        }
    }
    return true;
}

void recall(const int32_t* ids, const Ref& ref, uint32_t rows, double* top1, double* top16) {
    uint32_t hit1 = 0, hit16 = 0;
    for (uint32_t r = 0; r < rows; ++r) {
        hit1 += ids[r * 16u] == ref.ids.p[r * 16u] ? 1u : 0u;
        for (uint32_t j = 0; j < 16u; ++j)
            for (uint32_t q = 0; q < 16u; ++q)
                if (ids[r * 16u + j] >= 0 && ids[r * 16u + j] == ref.ids.p[r * 16u + q]) ++hit16;
    }
    *top1  = double(hit1) / rows;
    *top16 = double(hit16) / (16.0 * rows);
}

// =====================================================================================================================
// 3a tests
// =====================================================================================================================
void test_env() {
    section("rollback / tuning env helpers");
    {
        // Opt-in STATOR_MG_DF_HEAD_SCREEN (default OFF since Wave E-A); STATOR_NO_MG_DF_HEAD_SCREEN still kills it.
        const char*       o_in  = std::getenv(kMgDfHeadScreenEnv);
        const char*       o_no  = std::getenv(kMgNoDfHeadScreenEnv);
        const std::string s_in  = o_in != nullptr ? o_in : "";
        const std::string s_no  = o_no != nullptr ? o_no : "";
        const bool        had_in = o_in != nullptr;
        const bool        had_no = o_no != nullptr;
        ::unsetenv(kMgDfHeadScreenEnv);
        ::unsetenv(kMgNoDfHeadScreenEnv);
        const bool def_off = !mg_df_head_screen_enabled();
        ::setenv(kMgDfHeadScreenEnv, "1", 1);
        const bool in1_on = mg_df_head_screen_enabled();
        ::setenv(kMgDfHeadScreenEnv, "0", 1);
        const bool in0_off = !mg_df_head_screen_enabled();
        ::setenv(kMgDfHeadScreenEnv, "", 1);
        const bool inE_off = !mg_df_head_screen_enabled();
        ::setenv(kMgDfHeadScreenEnv, "yes", 1);
        const bool inY_on = mg_df_head_screen_enabled();
        ::setenv(kMgDfHeadScreenEnv, "1", 1);
        ::setenv(kMgNoDfHeadScreenEnv, "1", 1);
        const bool kill_off = !mg_df_head_screen_enabled();
        ::setenv(kMgNoDfHeadScreenEnv, "0", 1);
        const bool kill0_on = mg_df_head_screen_enabled();
        ::setenv(kMgNoDfHeadScreenEnv, "", 1);
        const bool killE_on = mg_df_head_screen_enabled();
        ::unsetenv(kMgDfHeadScreenEnv);
        ::setenv(kMgNoDfHeadScreenEnv, "1", 1);
        const bool kill_only_off = !mg_df_head_screen_enabled();
        if (had_in) ::setenv(kMgDfHeadScreenEnv, s_in.c_str(), 1);
        else ::unsetenv(kMgDfHeadScreenEnv);
        if (had_no) ::setenv(kMgNoDfHeadScreenEnv, s_no.c_str(), 1);
        else ::unsetenv(kMgNoDfHeadScreenEnv);
        report(def_off && in1_on && in0_off && inE_off && inY_on && kill_off && kill0_on && killE_on && kill_only_off,
               "STATOR_MG_DF_HEAD_SCREEN opt-in: unset / 0 / '' => off, 1 / yes => on; STATOR_NO_MG_DF_HEAD_SCREEN=1 "
               "=> off even with opt-in, 0 / '' => opt-in wins");
    }

    ::setenv(kMgDfScreenRankEnv, "512", 1);
    const uint32_t r512 = mg_df_screen_rank_from_env();
    ::setenv(kMgDfScreenRankEnv, "300", 1);
    const uint32_t rbad = mg_df_screen_rank_from_env();
    ::setenv(kMgDfScreenRankEnv, "12x", 1);
    const uint32_t rtxt = mg_df_screen_rank_from_env();
    ::unsetenv(kMgDfScreenRankEnv);
    const uint32_t rdef = mg_df_screen_rank_from_env();
    report(r512 == 512u && rbad == 256u && rtxt == 256u && rdef == 256u,
           "STATOR_MG_DF_SCREEN_RANK: 512 -> %u, 300 -> %u, 12x -> %u, unset -> %u", r512, rbad, rtxt, rdef);

    ::setenv(kMgDfScreenMEnv, "64", 1);
    const uint32_t m64 = mg_df_screen_m_from_env();
    ::setenv(kMgDfScreenMEnv, "1024", 1);
    const uint32_t m1k = mg_df_screen_m_from_env();
    ::setenv(kMgDfScreenMEnv, "32", 1);
    const uint32_t mlo = mg_df_screen_m_from_env();
    ::setenv(kMgDfScreenMEnv, "2000", 1);
    const uint32_t mhi = mg_df_screen_m_from_env();
    ::unsetenv(kMgDfScreenMEnv);
    report(m64 == 64u && m1k == 1024u && mlo == 256u && mhi == 256u && mg_df_screen_m_from_env() == 256u,
           "STATOR_MG_DF_SCREEN_M: 64 -> %u, 1024 -> %u, 32 -> %u, 2000 -> %u", m64, m1k, mlo, mhi);
}

// Exactness on random weights. full_equal: expect == mg_df_top16_exact over the full logits.
void exact_case(uint32_t V, uint32_t D, uint32_t S, uint32_t M, uint32_t rows, int32_t off, bool full_equal,
                uint64_t seed) {
    Rng        r(seed);
    HostWeight hw(V, D);
    DBuf<uint16_t> h(size_t(16) * D);
    if (!hw.ok || h.p == nullptr) {
        report(false, "exact case alloc");
        return;
    }
    fill_random_weight(hw, r, 0.21f);
    for (size_t i = 0; i < h.n; ++i) h.p[i] = f2bf(r.gauss());
    MgDfHeadScreen scr;
    if (!st_ok(mg_df_head_screen_build(g_s, nullptr, hw.W, S, &scr), "build")) return;
    Ref           ref(rows, V);
    DBuf<uint8_t> scratch(mg_df_head_screen_scratch_bytes(rows, S, M));
    DBuf<int32_t> ids(size_t(rows) * 16u);
    DBuf<float>   vals(size_t(rows) * 16u);
    ids.fill_byte(0xA5u);
    vals.fill_byte(0xA5u);
    const bool ok = ref_top16(h.p, hw.W, rows, off, ref) &&
                    st_ok(mg_df_head_screen_top16(g_s, h.p, scr, hw.W, rows, off, M, scratch.p, scratch.bytes(), ids.p,
                                                  vals.p),
                          "screen top16") &&
                    sync_ok("screen top16");
    if (!ok) return;
    const bool exact = check_exact(ids.p, vals.p, ref, rows, V, off);
    const bool full  = !full_equal || (std::memcmp(ids.p, ref.ids.p, ids.bytes()) == 0 &&
                                      std::memcmp(vals.p, ref.vals.p, vals.bytes()) == 0);
    report(exact && full && scr.ortho_err < 1e-6,
           "exact [V %u, D %u] S %u M %u rows %u: values == gemv logits (bitwise), distinct, mg_df_better order%s; "
           "ortho_err %.2e",
           V, D, S, M, rows, full_equal ? ", == mg_df_top16_exact over all logits" : "", scr.ortho_err);
}

// Synthetic structured head: low-rank (kind 0) or spiked Gaussian (kind 1). h rows live in the signal subspace.
void recall_case(int kind, uint32_t V, uint32_t D, uint32_t S, uint32_t M, uint64_t seed) {
    Rng            r(seed);
    const uint32_t rk   = kind == 0 ? 48u : 8u;
    const uint32_t rows = 16u;
    std::vector<float> B(size_t(rk) * D);
    for (auto& b : B) b = r.gauss();
    std::vector<float> m(size_t(V) * D);
    std::vector<float> a(rk);
    const float        noise = kind == 0 ? 0.1f : 1.0f;
    const float        amp   = kind == 0 ? 1.0f / std::sqrt(float(rk)) : 4.0f;
    for (uint32_t v = 0; v < V; ++v) {
        for (uint32_t i = 0; i < rk; ++i) a[i] = r.gauss() * amp;
        float* row = m.data() + size_t(v) * D;
        for (uint32_t d = 0; d < D; ++d) row[d] = noise * r.gauss();
        for (uint32_t i = 0; i < rk; ++i) {
            const float* b = B.data() + size_t(i) * D;
            for (uint32_t d = 0; d < D; ++d) row[d] += a[i] * b[d];
        }
    }
    HostWeight     hw(V, D);
    DBuf<uint16_t> h(size_t(rows) * D);
    if (!hw.ok || h.p == nullptr) {
        report(false, "recall case alloc");
        return;
    }
    quantize_weight(hw, m);
    for (uint32_t rr = 0; rr < rows; ++rr) {
        std::vector<float> hv(D, 0.0f);
        for (uint32_t i = 0; i < rk; ++i) {
            const float c = r.gauss() / std::sqrt(float(rk));
            for (uint32_t d = 0; d < D; ++d) hv[d] += c * B[size_t(i) * D + d];
        }
        for (uint32_t d = 0; d < D; ++d) h.p[size_t(rr) * D + d] = f2bf(hv[d] + 0.02f * r.gauss());
    }
    MgDfHeadScreen scr;
    if (!st_ok(mg_df_head_screen_build(g_s, nullptr, hw.W, S, &scr), "build")) return;
    Ref           ref(rows, V);
    DBuf<uint8_t> scratch(mg_df_head_screen_scratch_bytes(rows, S, M));
    DBuf<int32_t> ids(size_t(rows) * 16u);
    DBuf<float>   vals(size_t(rows) * 16u);
    const bool    ok = ref_top16(h.p, hw.W, rows, 0, ref) &&
                    st_ok(mg_df_head_screen_top16(g_s, h.p, scr, hw.W, rows, 0, M, scratch.p, scratch.bytes(), ids.p,
                                                  vals.p),
                          "screen top16") &&
                    sync_ok("recall top16");
    if (!ok) return;
    double t1 = 0.0, t16 = 0.0;
    recall(ids.p, ref, rows, &t1, &t16);
    const bool exact = check_exact(ids.p, vals.p, ref, rows, V, 0);
    report(exact && t1 >= 0.99 && t16 >= 0.99,
           "recall %s [V %u, D %u] S %u M %u: top-1 %.1f %%, top-16 %.1f %% (want >= 99 %%), values exact %s",
           kind == 0 ? "low-rank (48) + noise" : "spiked Gaussian (8 spikes)", V, D, S, M, 100.0 * t1, 100.0 * t16,
           exact ? "ok" : "MISMATCH");
}

void test_guards_screen() {
    section("screen argument guards + build ownership + resource audit");
    Rng        r(99);
    HostWeight hw(512u, 256u);
    if (!hw.ok) {
        report(false, "guard alloc");
        return;
    }
    fill_random_weight(hw, r, 1.0f);
    MgDfHeadScreen scr;
    bool           ok = mg_df_head_screen_build(g_s, nullptr, hw.W, 100u, &scr).code == ErrorCode::InvalidArgument;
    ok = ok && mg_df_head_screen_build(g_s, nullptr, hw.W, 512u, &scr).code == ErrorCode::InvalidArgument;  // S > D
    ok = ok && mg_df_head_screen_build(g_s, nullptr, hw.W, 128u, nullptr).code == ErrorCode::InvalidArgument;
    const bool built = st_ok(mg_df_head_screen_build(g_s, nullptr, hw.W, 128u, &scr), "build 512x256") && scr.valid();
    DBuf<uint16_t> h(16u * 256u + 8u);
    DBuf<uint8_t>  scratch(mg_df_head_screen_scratch_bytes(16u, 128u, 1024u));
    DBuf<int32_t>  ids(16u * 16u);
    DBuf<float>    vals(16u * 16u);
    const uint64_t sb = scratch.bytes();
    const auto     call = [&](const uint16_t* hp, uint32_t rows, uint32_t M, uint64_t bytes, int32_t off) {
        return mg_df_head_screen_top16(g_s, hp, scr, hw.W, rows, off, M, scratch.p, bytes, ids.p, vals.p).code;
    };
    ok = ok && built && call(h.p, 0u, 256u, sb, 0) == ErrorCode::Ok;
    ok = ok && call(h.p, 17u, 256u, sb, 0) == ErrorCode::InvalidArgument;
    ok = ok && call(h.p, 4u, 8u, sb, 0) == ErrorCode::InvalidArgument;
    ok = ok && call(h.p, 4u, 2000u, sb, 0) == ErrorCode::InvalidArgument;
    ok = ok && call(h.p, 16u, 1024u, 64u, 0) == ErrorCode::InvalidArgument;
    ok = ok && call(h.p + 1, 4u, 256u, sb, 0) == ErrorCode::InvalidArgument;  // misaligned h
    ok = ok && call(h.p, 4u, 256u, sb, -1) == ErrorCode::InvalidArgument;
    ok = ok && call(h.p, 4u, 256u, sb, INT32_MAX - 10) == ErrorCode::InvalidArgument;
    MgNvfp4Weight other = hw.W;
    other.n             = 511u;
    ok = ok && mg_df_head_screen_top16(g_s, h.p, scr, other, 4u, 0, 256u, scratch.p, sb, ids.p, vals.p).code ==
                   ErrorCode::InvalidArgument;
    // move semantics: moved-from is empty, moved-to valid; free() empties
    MgDfHeadScreen moved(std::move(scr));
    const bool     mv = moved.valid() && !scr.valid() && scr.P_bf16 == nullptr;
    ok = ok && mv && call(h.p, 4u, 256u, sb, 0) == ErrorCode::InvalidArgument;  // scr now empty
    moved.free();
    ok = ok && !moved.valid();
    report(ok, "guards: rank 100 / S > D / null out, rows 0 no-op / 17, M 8 / 2000, short scratch, misaligned h, "
               "vocab_offset < 0 / overflow, shape mismatch, move-only ownership + free()");

    uint32_t     lb = 0, regs = 0, nk = 0;
    const Status st = mg_df_screen_kernel_attrs_for_test(&lb, &regs, &nk);
    report(st.ok() && lb == 0u && nk == kMgDfScreenNumKernels,
           "mg_df_screen_kernel_attrs_for_test: %u kernels (want %u), max localSizeBytes %u (want 0), max regs %u", nk,
           kMgDfScreenNumKernels, lb, regs);
}

// Micro-benchmark on the TP = 2 vocab shard [101024, 6656].
void bench_screen() {
    section("micro-benchmark: screen top-16 vs mg_df_lm_head_top16_mma on [101024, 6656]");
    const uint32_t V = 101024u, D = 6656u;
    Rng            r(2026);
    HostWeight     hw(V, D);
    DBuf<uint16_t> h(size_t(16) * D);
    if (!hw.ok || h.p == nullptr) {
        std::printf("  SKIP: allocation failed\n");
        return;
    }
    fill_random_weight(hw, r, 0.05f);
    for (size_t i = 0; i < h.n; ++i) h.p[i] = f2bf(r.gauss());
    const uint32_t S = kMgDfScreenDefaultRank, M = kMgDfScreenDefaultM;
    MgDfHeadScreen scr;
    const auto     t0 = std::chrono::steady_clock::now();
    if (!st_ok(mg_df_head_screen_build(g_s, nullptr, hw.W, S, &scr), "bench build")) return;
    const double build_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    DBuf<uint8_t> scratch(mg_df_head_screen_scratch_bytes(16u, S, M));
    DBuf<uint8_t> fscr(mg_df_lm_head_top16_scratch_bytes(16u));
    DBuf<int32_t> ids(16u * 16u);
    DBuf<float>   vals(16u * 16u);
    cudaEvent_t   a = nullptr, b = nullptr;
    (void)cudaEventCreate(&a);
    (void)cudaEventCreate(&b);
    const auto timed = [&](bool screen, uint32_t rows) -> double {
        const auto run = [&]() {
            if (screen)
                (void)mg_df_head_screen_top16(g_s, h.p, scr, hw.W, rows, 0, M, scratch.p, scratch.bytes(), ids.p,
                                              vals.p);
            else
                (void)mg_df_lm_head_top16_mma(g_s, h.p, hw.W, rows, 0, fscr.p, fscr.bytes(), ids.p, vals.p);
        };
        for (int i = 0; i < 3; ++i) run();
        (void)cudaEventRecord(a, g_s);
        for (int i = 0; i < 20; ++i) run();
        (void)cudaEventRecord(b, g_s);
        (void)cudaEventSynchronize(b);
        float ms = 0.0f;
        (void)cudaEventElapsedTime(&ms, a, b);
        return double(ms) / 20.0;
    };
    std::printf("  build (S %u): %.1f ms host wall (once per drafter load)\n", S, build_ms);
    bool ran = true;
    for (const uint32_t rows : {1u, 15u, 16u}) {
        const double ms_s = timed(true, rows);
        const double ms_f = timed(false, rows);
        ran               = ran && sync_ok("bench");
        std::printf("  rows %2u: screen (S %u, M %u) %8.4f ms | fused W4A16 head %8.4f ms | speedup %5.2fx\n", rows, S, M,
                    ms_s, ms_f, ms_f / ms_s);
    }
    (void)cudaEventDestroy(a);
    (void)cudaEventDestroy(b);
    report(ran, "screen micro-benchmark ran");
}

// =====================================================================================================================
// 3b tests
// =====================================================================================================================
void fill_bf(uint16_t* p, size_t n, Rng& r, float sc) {
    for (size_t i = 0; i < n; ++i) p[i] = f2bf(r.gauss() * sc);
}

// Wave G10c edge values: +-0, +-Inf, quiet / signalling NaN, BF16 / F32 subnormals (min, max, mid).
uint16_t edge_bf(Rng& r) {
    static const uint16_t v[] = {0x0000u, 0x8000u, 0x7F80u, 0xFF80u, 0x7FC0u, 0xFF81u, 0x0001u, 0x807Fu, 0x0040u};
    return v[r.below(uint32_t(sizeof(v) / sizeof(v[0])))];
}
float edge_f32(Rng& r) {
    static const uint32_t v[] = {0x00000000u, 0x80000000u, 0x7F800000u, 0xFF800000u, 0x7FC00000u,
                                 0x7F800001u, 0x00000001u, 0x807FFFFFu, 0x00400000u};
    const uint32_t        b   = v[r.below(uint32_t(sizeof(v) / sizeof(v[0])))];
    float                 f;
    std::memcpy(&f, &b, 4);
    return f;
}
// Overwrite ~1 / 32 of the elements with edge values (edges == true only).
void sprinkle_bf(uint16_t* p, size_t n, Rng& r, bool edges) {
    if (!edges) return;
    for (size_t i = 0; i < n; ++i)
        if (r.below(32u) == 0u) p[i] = edge_bf(r);
}

void fused_conv1_case(uint32_t rows, uint32_t H, uint32_t ck, uint32_t cg, bool x_f32, uint64_t seed,
                      bool edges = false, bool quiet = false) {
    Rng            r(seed);
    const uint32_t G = H / cg, kpn = 2u * ck * G;
    DBuf<float>    xf(size_t(rows) * H);
    DBuf<uint16_t> xb(size_t(rows) * H), kp(size_t(rows) * kpn), base(size_t(2) * ck * H), res0(size_t(rows) * H),
        res_a(size_t(rows) * H), res_b(size_t(rows) * H), nw(H), no_a(size_t(rows) * H), no_b(size_t(rows) * H);
    if (no_b.p == nullptr || xf.p == nullptr) {
        report(false, "conv1 alloc");
        return;
    }
    for (size_t i = 0; i < xf.n; ++i) xf.p[i] = (edges && r.below(32u) == 0u) ? edge_f32(r) : r.gauss() * 3.0f;
    fill_bf(xb.p, xb.n, r, 3.0f);
    fill_bf(kp.p, kp.n, r, 0.5f);
    fill_bf(base.p, base.n, r, 0.5f);
    fill_bf(res0.p, res0.n, r, 2.0f);
    fill_bf(nw.p, nw.n, r, 1.0f);
    sprinkle_bf(xb.p, xb.n, r, edges);
    sprinkle_bf(kp.p, kp.n, r, edges);
    sprinkle_bf(base.p, base.n, r, edges);
    sprinkle_bf(res0.p, res0.n, r, edges);
    sprinkle_bf(nw.p, nw.n, r, edges);
    std::memcpy(res_a.p, res0.p, res0.bytes());
    std::memcpy(res_b.p, res0.p, res0.bytes());
    no_b.fill_byte(0x5Au);
    const void*  x  = x_f32 ? static_cast<const void*>(xf.p) : static_cast<const void*>(xb.p);
    const DType  dt = x_f32 ? DType::F32 : DType::BF16;
    const bool   ok = st_ok(mg_df_dyn_conv_exact(g_s, x, dt, kp.p, base.p, nullptr, res_a.p, rows, H, ck, cg, 1u),
                            "conv side 1") &&
                    st_ok(mg_rmsnorm_exact(g_s, res_a.p, nw.p, no_a.p, rows, H, kMgRmsEps), "rmsnorm") &&
                    st_ok(mg_df_dyn_conv_side1_rmsnorm_exact(g_s, x, dt, kp.p, base.p, res_b.p, nw.p, no_b.p, rows, H,
                                                             ck, cg, kMgRmsEps),
                          "fused conv1 + rmsnorm") &&
                    sync_ok("conv1");
    if (!ok) return;
    const bool same = std::memcmp(res_a.p, res_b.p, res_a.bytes()) == 0 && std::memcmp(no_a.p, no_b.p, no_a.bytes()) == 0;
    if (quiet && same) {  // randomized sweep: count passes, print failures only
        ++g_checks;
        return;
    }
    report(same, "fused side-1 conv + RMSNorm (rows %u, H %u, conv_k %u, conv_g %u, x %s%s) == conv + mg_rmsnorm_exact "
                 "(res + norm_out bitwise)",
           rows, H, ck, cg, x_f32 ? "F32" : "BF16", edges ? ", edge values" : "");
}

// Wave G10c: randomized bit-exactness sweep of the latency-batched conv1 kernel vs the unfused pair. Shapes cover
// rows 1..16, H = 6656 (live), 8192 (32 slots / thread = 2 full batches), H % 256 != 0 (partial last batch), H < 256
// (idle threads), power-of-two (shift) and non-power-of-two (`/`) conv_g, conv_k 1 / 2, x BF16 / F32, and 1 / 3 of the
// cases with edge values sprinkled into x, kp, base, res and the norm weight.
void fused_conv1_random(uint64_t seed0, int cases) {
    struct Shape {
        uint32_t H, cg;
    };
    static const Shape shapes[] = {{6656u, 16u}, {6656u, 13u},  {6656u, 52u}, {6656u, 104u}, {6656u, 26u},
                                   {8192u, 32u}, {8192u, 8192u}, {1000u, 40u}, {1000u, 8u},   {2000u, 16u},
                                   {8000u, 125u}, {8000u, 32u}, {300u, 3u},   {24u, 8u},     {4352u, 17u}};
    Rng      r(seed0);
    int      fails0 = g_failures, checks0 = g_checks;
    for (int i = 0; i < cases; ++i) {
        const Shape&   s     = shapes[r.below(uint32_t(sizeof(shapes) / sizeof(shapes[0])))];
        const uint32_t rows  = 1u + r.below(16u);
        const uint32_t ck    = 1u + r.below(2u);
        const bool     xf32  = r.below(2u) != 0u;
        const bool     edges = r.below(3u) == 0u;
        fused_conv1_case(rows, s.H, ck, s.cg, xf32, r.next(), edges, /*quiet=*/true);
    }
    // the individual cases already counted themselves; this summary line is one extra check
    report(g_failures == fails0, "fused conv1 randomized sweep: %d cases (rows 1..16, 15 H / conv_g shapes, conv_k 1 / 2, "
                                 "x BF16 / F32, ~1 / 3 with +-0 / +-Inf / NaN / subnormals) bitwise == unfused",
           g_checks - checks0);
}

// Wave G10c: conv1 + RMSNorm micro-benchmark at the live drafter shape (rows 16, H 6656, conv_k 2, conv_g 16).
// nsys_g9c baseline (scalar kernel): 36.3 us / launch.
void bench_conv1() {
    section("micro-benchmark: fused side-1 conv + RMSNorm (rows 16, H 6656, conv_k 2, conv_g 16)");
    constexpr uint32_t rows = 16u, H = 6656u, ck = 2u, cg = 16u, G = H / cg;
    Rng                r(77);
    DBuf<float>        xf(size_t(rows) * H);
    DBuf<uint16_t>     xb(size_t(rows) * H), kp(size_t(rows) * 2u * ck * G), base(size_t(2) * ck * H),
        res(size_t(rows) * H), nw(H), no(size_t(rows) * H);
    if (no.p == nullptr || xf.p == nullptr) {
        report(false, "conv1 bench alloc");
        return;
    }
    for (size_t i = 0; i < xf.n; ++i) xf.p[i] = r.gauss();
    fill_bf(xb.p, xb.n, r, 1.0f);
    fill_bf(kp.p, kp.n, r, 0.05f);
    fill_bf(base.p, base.n, r, 0.05f);
    fill_bf(res.p, res.n, r, 1.0f);
    fill_bf(nw.p, nw.n, r, 1.0f);
    bool ran = true;  // (managed buffers: the 5 warm-up launches per x dtype settle them on the device)
    for (int xi = 0; xi < 2 && ran; ++xi) {
        const bool  x_f32 = xi == 1;
        const void* x     = x_f32 ? static_cast<const void*>(xf.p) : static_cast<const void*>(xb.p);
        const DType dt    = x_f32 ? DType::F32 : DType::BF16;
        auto        one   = [&]() {
            return mg_df_dyn_conv_side1_rmsnorm_exact(g_s, x, dt, kp.p, base.p, res.p, nw.p, no.p, rows, H, ck, cg,
                                                      kMgRmsEps);
        };
        for (int w = 0; w < 5 && ran; ++w) ran = st_ok(one(), "conv1 bench warm-up");
        ran = ran && sync_ok("conv1 bench warm-up");
        if (!ran) break;
        cudaEvent_t a = nullptr, b = nullptr;
        (void)cudaEventCreate(&a);
        (void)cudaEventCreate(&b);
        constexpr int iters = 200;
        (void)cudaEventRecord(a, g_s);
        for (int it = 0; it < iters && ran; ++it) ran = one().ok();
        (void)cudaEventRecord(b, g_s);
        ran = ran && cudaEventSynchronize(b) == cudaSuccess;
        float ms = 0.0f;
        (void)cudaEventElapsedTime(&ms, a, b);
        (void)cudaEventDestroy(a);
        (void)cudaEventDestroy(b);
        const double us = double(ms) * 1e3 / iters;
        // unique bytes: x, res (read + write), norm_out, side-1 base taps, kp, norm weight
        const double bytes = double(rows) * H * ((x_f32 ? 4.0 : 2.0) + 2.0 + 2.0 + 2.0) + double(ck) * H * 2.0 +
                             double(rows) * 2.0 * ck * G * 2.0 + double(H) * 2.0;
        std::printf("  x %s: %.2f us / launch (%.1f GB/s unique bytes; scalar-kernel baseline 36.3 us)\n",
                    x_f32 ? "F32 " : "BF16", us, bytes / (us * 1e3));
    }
    report(ran, "conv1 micro-benchmark ran");
}

void fused_kp_conv0_case(uint32_t rows, uint32_t H, uint32_t ck, uint32_t cg, uint64_t seed) {
    Rng            r(seed);
    const uint32_t G = H / cg, kpn = 2u * ck * G;
    DBuf<uint16_t> nrm(size_t(rows) * H), kw(size_t(kpn) * H), base(size_t(2) * ck * H), kp_a(size_t(rows) * kpn),
        kp_b(size_t(rows) * kpn), co_a(size_t(rows) * H), co_b(size_t(rows) * H);
    if (co_b.p == nullptr || kw.p == nullptr) {
        report(false, "kp conv0 alloc");
        return;
    }
    fill_bf(nrm.p, nrm.n, r, 1.0f);
    fill_bf(kw.p, kw.n, r, 0.02f);
    fill_bf(base.p, base.n, r, 0.5f);
    kp_b.fill_byte(0x5Au);
    co_b.fill_byte(0x5Au);
    const bool ok = st_ok(mg_df_linear_bf16_exact(g_s, nrm.p, kw.p, kp_a.p, DType::BF16, rows, kpn, H), "kp linear") &&
                    st_ok(mg_df_dyn_conv_exact(g_s, nrm.p, DType::BF16, kp_a.p, base.p, co_a.p, nullptr, rows, H, ck, cg,
                                               0u),
                          "conv side 0") &&
                    st_ok(mg_df_kp_dyn_conv_side0_exact(g_s, nrm.p, kw.p, base.p, kp_b.p, co_b.p, rows, H, kpn, ck, cg),
                          "fused kp + conv0") &&
                    sync_ok("kp conv0");
    if (!ok) return;
    const bool same = std::memcmp(kp_a.p, kp_b.p, kp_a.bytes()) == 0 && std::memcmp(co_a.p, co_b.p, co_a.bytes()) == 0;
    report(same, "fused kp linear + side-0 conv (rows %u, H %u, conv_k %u, conv_g %u, kp_n %u) == "
                 "mg_df_linear_bf16_exact + conv (kp_out + conv_out bitwise)",
           rows, H, ck, cg, kpn);
}

void test_fused_guards() {
    DBuf<uint16_t> b(64u * 1024u);
    uint16_t*      p  = b.p;
    bool           ok = mg_df_kp_dyn_conv_side0_exact(g_s, p, p + 8192, p, p + 16384, p + 32768, 2u, 256u, 63u, 2u, 16u)
                       .code == ErrorCode::Unsupported;  // kp_n mismatch
    ok = ok && mg_df_kp_dyn_conv_side0_exact(g_s, p, p + 8192, p, p + 16384, p + 32768, 17u, 256u, 64u, 2u, 16u).code ==
                   ErrorCode::InvalidArgument;  // rows > 16
    ok = ok && mg_df_kp_dyn_conv_side0_exact(g_s, p, p + 8192, p, p + 16384, p + 32768, 2u, 256u, 64u, 3u, 16u).code ==
                   ErrorCode::Unsupported;  // conv_k 3
    ok = ok && mg_df_kp_dyn_conv_side0_exact(g_s, p, p + 8192, p, p + 128, p + 32768, 2u, 256u, 64u, 2u, 16u).code ==
                   ErrorCode::InvalidArgument;  // nrm aliases kp_out
    ok = ok && mg_df_dyn_conv_side1_rmsnorm_exact(g_s, p, DType::BF16, p + 8192, p + 16384, p + 24576, p + 30000,
                                                  p + 24576, 2u, 256u, 2u, 16u)
                       .code == ErrorCode::InvalidArgument;  // norm_out aliases res
    ok = ok && mg_df_dyn_conv_side1_rmsnorm_exact(g_s, p, DType::BF16, p + 8192, p + 16384, p + 24576, p + 30000,
                                                  p + 32768, 2u, 9000u, 2u, 16u)
                       .code != ErrorCode::Ok;  // hidden > 8192 (or bad shape)
    ok = ok && mg_df_dyn_conv_side1_rmsnorm_exact(g_s, p, DType::BF16, p + 8192, p + 16384, p + 24576, p + 30000,
                                                  p + 32768, 0u, 256u, 2u, 16u)
                   .ok();  // rows 0 no-op
    report(ok, "fused conv guards: kp_n mismatch / conv_k 3 => Unsupported, rows 17 / aliasing => InvalidArgument, "
               "hidden > 8192 rejected, rows 0 no-op");
    uint32_t     lb = 0, regs = 0, nk = 0;
    const Status st = mg_df_fused_kernel_attrs_for_test(&lb, &regs, &nk);
    report(st.ok() && lb == 0u && nk == kMgDfFusedNumKernels,
           "mg_df_fused_kernel_attrs_for_test: %u kernels (want %u), max localSizeBytes %u (want 0), max regs %u", nk,
           kMgDfFusedNumKernels, lb, regs);
}

} // namespace

int main(int argc, char** argv) {
    std::printf("test_mg_dflash_screen — drafter SVD lm_head screen (3a) + fused conv / norm (3b)\n");
    bool do_bench = true;
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], "--no-bench") == 0) do_bench = false;
    test_env();
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) {
        (void)cudaGetLastError();
        std::printf("SKIP GPU section: no CUDA device\n");
        std::printf("\n=== test_mg_dflash_screen: %d checks, %d failures ===\n", g_checks, g_failures);
        return g_failures != 0 ? 1 : 77;
    }
    if (cudaStreamCreate(&g_s) != cudaSuccess) {
        std::printf("cudaStreamCreate failed\n");
        return 1;
    }

    section("(3b) fused drafter conv / norm == unfused pairs (0-bit diff)");
    uint64_t seed = 1;
    for (const uint32_t ck : {1u, 2u}) {
        for (const uint32_t rows : {1u, 5u, 16u}) {
            fused_conv1_case(rows, 6656u, ck, 16u, false, seed++);
            fused_conv1_case(rows, 6656u, ck, 16u, true, seed++);
            fused_kp_conv0_case(rows, 6656u, ck, 16u, seed++);
        }
    }
    fused_conv1_case(40u, 2048u, 2u, 8u, true, seed++);  // > 16 rows (row-wise kernel)
    // Wave G10c (latency-batched conv1): 2 full slot batches, partial last batch, `/` group index, edge values.
    fused_conv1_case(16u, 8192u, 2u, 16u, false, seed++);
    fused_conv1_case(16u, 8192u, 2u, 16u, true, seed++, /*edges=*/true);
    fused_conv1_case(16u, 6656u, 2u, 13u, false, seed++);
    fused_conv1_case(9u, 1000u, 2u, 40u, true, seed++);
    fused_conv1_case(16u, 6656u, 2u, 16u, false, seed++, /*edges=*/true);
    fused_conv1_case(16u, 6656u, 1u, 16u, true, seed++, /*edges=*/true);
    fused_conv1_random(0xC0517u, 200);
    fused_kp_conv0_case(7u, 2048u, 2u, 8u, seed++);      // G = 256
    fused_kp_conv0_case(3u, 1000u, 1u, 40u, seed++);     // G = 25 (partial last CTA)
    test_fused_guards();

    section("(3a) screen exactness");
    exact_case(1000u, 256u, 128u, 1024u, 16u, 0, true, seed++);  // every row a candidate => == full top-16
    exact_case(20u, 128u, 128u, 1024u, 7u, 5, true, seed++);
    exact_case(10u, 128u, 128u, 16u, 1u, 3, true, seed++);  // fewer than 16 ids => -1 / -inf padding
    exact_case(8192u, 6656u, 256u, 256u, 16u, 101024, false, seed++);
    exact_case(8192u, 6656u, 512u, 1024u, 15u, 0, false, seed++);

    section("(3a) screen recall on synthetic structured heads");
    recall_case(0, 8192u, 2048u, 128u, 256u, seed++);
    recall_case(0, 8192u, 2048u, 256u, 256u, seed++);
    recall_case(1, 8192u, 2048u, 256u, 256u, seed++);

    test_guards_screen();
    if (do_bench) {
        bench_screen();
        bench_conv1();
    }

    (void)cudaStreamDestroy(g_s);
    std::printf("\n=== test_mg_dflash_screen: %d checks, %d failures ===\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
