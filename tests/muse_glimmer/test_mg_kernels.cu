// tests/muse_glimmer/test_mg_kernels.cu — Muse-Glimmer-1.5 kernels (mg_exact.cu / mg_mma.cu) against FP64 / FP32 CPU
// references of the math documented in src/models/muse_glimmer/kernels/mg_kernels.hpp.
//
// CPU section (always runs): mg_e2m1_value (16 codes), mg_e4m3_value (256 codes, NaN, subnormals), split-KV cover
// property, mg_attn_key_lo, mg_ring_slot, mg_argmax_better, mg_sincosf_bits_exact (<= 1 ulp vs FP64 sin / cos,
// including 1e6-radian RoPE angles and the Payne-Hanek range), mg_rope_inv_freq_host.
// GPU section:
//   * embedding (embed_norm on / off, vocab_offset, out-of-shard / negative tokens -> zero rows, scalar_scale)
//   * centered RMSNorm (eps 1e-5 / 1e-8; zero, huge, tiny, -0 rows; in-place == out-of-place), standard RMSNorm
//   * fused post-norm residual (BF16 x: fused == unfused bitwise with / without the centered / standard next norm;
//     F32 x vs FP64; next_out aliasing guard)
//   * QK norm + RoPE (32/2 and 16/1 heads, positions ~1e6, RoPE on / off, d_meta == host pos0 bitwise, in-place,
//     negative padding position == position 0)
//   * SWA ring: attention vs FP64 at hist 5 / 2500 / 4100 (ring wrap at 2048), split on / off, d_meta == host, R-row ==
//     R sequential 1-row steps with a commit in between (bitwise), clamped / partial commits, > ring_cap commit
//   * paged KV: multi-page writes through a shuffled block table with a masked (-1) entry, untouched unused pages,
//     full attention vs FP64 (page_tokens 16 / 64, split on / off, d_meta, R-row == 1-row bitwise)
//   * attention gate, SwiGLU (incl. +-inf / NaN / saturating gates), residual add (BF16 / F32 b, bitwise)
//   * NVFP4 GEMV (uint4 path K % 32 == 0 and scalar path K % 32 == 16; BF16 / F32 out, ldo > N gap untouched; rows
//     1..16 rows-exact bitwise; vs FP64)
//   * logit softcap (+-inf, huge, -0, NaN, BF16 / F32, in-place F32), argmax (ties -> lowest id, NaN ignored, all-NaN,
//     all -inf, -0 / +0 tie, ld > vocab, vocab_offset)
//   * prefill: NVFP4 GEMM (cuBLASLt, scratch forcing several N tiles, BF16 / F32 out), SWA (hist 0 / ring wrap, window)
//     and paged full attention vs FP64 (loose tolerance: P is rounded to BF16 for the MMA)
//   * W4A16 warp-MMA GEMV (mg_nvfp4_w4a16_r16_mma): every tile config (N 37..12296, K 96..9984 incl. K % 128 tails),
//     vs FP64; R in {1,2,4,7,8,15,16} rows == 1-row bitwise (F32 / BF16, ldo > N gap untouched, NaN ldx padding
//     never read); R = 37 chunking; NaN block scale isolation; guards / eligibility; mg_nvfp4_gemv_or_mma dispatch
//   * argument guards, kernel resource audit (32 kernels incl. the 4 W4A16 MMA instantiations, localSizeBytes == 0)
//   * micro-benchmark: W4A16 MMA vs exact GEMV, N {6656, 19968, 202048} x K 6656 x R {1, 4, 8, 16} (ms, GB/s)
//
// Exit code: 0 = pass, 1 = failure, 77 = no CUDA device (the CPU section still runs and can fail with 1).

#include "models/muse_glimmer/kernels/mg_kernels.hpp"
#include "models/muse_glimmer/kernels/mg_prefill_mxf4.hpp"
#include "models/muse_glimmer/mg_constants.hpp"

#include <cublasLt.h>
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
#include <numeric>
#include <string>
#include <utility>
#include <vector>

using namespace stator;
using namespace stator::muse_glimmer::kernels;

namespace {

// =====================================================================================================================
// Reporting
// =====================================================================================================================
// Wave W10 default prefill chunk and kill-switch parsing.
static_assert(stator::muse_glimmer::mg_w10_default_prefill_chunk(nullptr) == 4096u &&
                  stator::muse_glimmer::mg_w10_default_prefill_chunk("") == 4096u &&
                  stator::muse_glimmer::mg_w10_default_prefill_chunk("0") == 4096u &&
                  stator::muse_glimmer::mg_w10_default_prefill_chunk("1") == 2048u &&
                  stator::muse_glimmer::mg_w10_default_prefill_chunk("00") == 2048u,
              "W10 chunk default: 4096, STATOR_NO_MG_W10_CHUNK4K => 2048");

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

void print_summary() { std::printf("\n=== test_mg_kernels: %d checks, %d failures ===\n", g_checks, g_failures); }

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
    double   normal() {
        const double u1 = (double(next() >> 11) + 1.0) / 9007199254740993.0;
        const double u2 = double(next() >> 11) / 9007199254740992.0;
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
    }
    double uniform(double lo, double hi) { return lo + (hi - lo) * (double(next() >> 11) / 9007199254740992.0); }
};
Rng g_rng{0x3E5E61133E202612ULL};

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
uint32_t fbits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}
float bits2f(uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
// Independent references (NOT the header helpers under test).
float e2m1_ref(uint32_t c) {
    static const float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float        m       = kMag[c & 7u];
    return (c & 8u) != 0u ? -m : m;
}
float e4m3_ref(uint32_t v) {
    const uint32_t s = (v >> 7) & 1u, e = (v >> 3) & 15u, m = v & 7u;
    if (e == 15u && m == 7u) return std::nanf("");
    const float mag = (e == 0u) ? float(m) * 0.001953125f : std::ldexp(float(8u + m), int(e) - 10);
    return s != 0u ? -mag : mag;
}
// Ordered-integer ulp distance between two finite floats (+0 == -0).
int64_t ulp_dist(float a, float b) {
    auto ord = [](float f) {
        const uint32_t u = fbits(f);
        return (u & 0x80000000u) != 0u ? -int64_t(u & 0x7FFFFFFFu) : int64_t(u);
    };
    const int64_t d = ord(a) - ord(b);
    return d < 0 ? -d : d;
}
bool match(double got, double ref, double atol, double rtol) {
    if (std::isnan(ref)) return std::isnan(got);
    if (std::isinf(ref)) return got == ref;
    if (!std::isfinite(got)) return false;
    return std::fabs(got - ref) <= atol + rtol * std::fabs(ref);
}

struct Tally {
    uint64_t n = 0, bad = 0;
    double   worst = 0.0;
    void     add(double got, double ref, double atol, double rtol) {
        ++n;
        const bool ok = match(got, ref, atol, rtol);
        if (!ok) ++bad;
        if (std::isfinite(got) && std::isfinite(ref)) worst = std::max(worst, std::fabs(got - ref));
        else if (!ok) worst = std::numeric_limits<double>::infinity();
    }
};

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

void fill_bf16(uint16_t* p, size_t n, double scale) {
    for (size_t i = 0; i < n; ++i) p[i] = f2bf(float(g_rng.normal() * scale));
}
void fill_vec(std::vector<uint16_t>& v, double scale) { fill_bf16(v.data(), v.size(), scale); }
// Random NVFP4 codes; block scales mostly normal E4M3 in [2^-2, 2^1.9] (0x28..0x47), 1 / 16 subnormal (0x01..0x07).
void fill_fp4(uint8_t* w, uint8_t* sb, uint32_t N, uint32_t K) {
    for (size_t i = 0; i < size_t(N) * K / 2u; ++i) w[i] = uint8_t(g_rng.next() & 0xFFu);
    for (size_t i = 0; i < size_t(N) * K / 16u; ++i) {
        const uint32_t r = g_rng.below(16);
        sb[i]            = r == 0u ? uint8_t(1u + g_rng.below(7)) : uint8_t(0x28u + g_rng.below(0x20));
    }
}
// Exact FP32 weight e2m1 * e4m3 (no scalar scale).
float wval(const uint8_t* w, const uint8_t* sb, uint32_t K, uint32_t n, uint32_t k) {
    const uint8_t  byte = w[size_t(n) * (K / 2u) + k / 2u];
    const uint32_t nib  = (k & 1u) != 0u ? uint32_t(byte >> 4) : uint32_t(byte & 15u);
    return e2m1_ref(nib) * e4m3_ref(sb[size_t(n) * (K / 16u) + k / 16u]);
}
float clamp_w(double v) { return bf2f(f2bf(float(std::min(0.5, std::max(-0.5, v))))); }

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

// mode 0 weightless, 1 standard (x * w), 2 centered (x * (1 + w)); FP64.
std::vector<double> norm_ref(const float* x, const uint16_t* w, uint32_t dim, float eps, int mode) {
    double ss = 0.0;
    for (uint32_t i = 0; i < dim; ++i) ss += double(x[i]) * double(x[i]);
    const double        inv = 1.0 / std::sqrt(ss / double(dim) + double(eps));
    std::vector<double> y(dim);
    for (uint32_t i = 0; i < dim; ++i) {
        double v = double(x[i]) * inv;
        if (mode == 1) v *= double(bf2f(w[i]));
        else if (mode == 2) v *= 1.0 + double(bf2f(w[i]));
        y[i] = v;
    }
    return y;
}

// =====================================================================================================================
// CPU: header helpers
// =====================================================================================================================
void test_cpu_helpers() {
    section("CPU: header helpers");
    bool ok = true;
    for (uint32_t c = 0; c < 16u; ++c) ok = ok && fbits(mg_e2m1_value(c)) == fbits(e2m1_ref(c));
    report(ok && fbits(mg_e2m1_value(8)) == 0x80000000u && mg_e2m1_value(7) == 6.0f && mg_e2m1_value(15) == -6.0f,
           "mg_e2m1_value: 16 codes bitwise (code 8 == -0.0f)");

    ok             = true;
    uint32_t n_nan = 0;
    for (uint32_t b = 0; b < 256u; ++b) {
        const float got = mg_e4m3_value(uint8_t(b)), ref = e4m3_ref(b);
        if (std::isnan(ref)) {
            n_nan += std::isnan(got) ? 1u : 0u;
            continue;
        }
        ok = ok && fbits(got) == fbits(ref);
    }
    report(ok && n_nan == 2u && mg_e4m3_value(0x7E) == 448.0f && mg_e4m3_value(0x01) == 0.001953125f &&
               mg_e4m3_value(0x38) == 1.0f && fbits(mg_e4m3_value(0x80)) == 0x80000000u,
           "mg_e4m3_value: 254 finite codes bitwise (subnormals, -0), 0x7F / 0xFF -> NaN");

    ok                  = true;
    uint64_t empty_tail = 0;
    for (uint32_t n = 1; n <= 200000u; n += (n < 4096u ? 1u : 97u)) {
        const uint32_t s = mg_attn_num_splits(n), len = mg_attn_split_len(n);
        ok = ok && s >= 1u && s <= kMgAttnMaxSplits && len % kMgAttnSplitAlign == 0u && uint64_t(s) * len >= n &&
             (n > kMgAttnMinSplitKeys || s == 1u) && (n <= kMgAttnMinSplitKeys || s > 1u);
        if (s > 1u && uint64_t(s - 1u) * len >= n) ++empty_tail;
    }
    report(ok, "split-KV cover: 1 <= splits <= 32, splits * len >= n_keys, len %% 64 == 0, 1 split iff n <= 256 "
               "(%" PRIu64 " sampled n have an empty trailing split; harmless)",
           empty_tail);

    report(mg_attn_key_lo(100, 2048) == 0 && mg_attn_key_lo(2048, 2048) == 0 && mg_attn_key_lo(2049, 2048) == 1 &&
               mg_attn_key_lo(4100, 2048) == 2052 && mg_attn_key_lo(5000, 0) == 0 && mg_attn_key_lo(-3, 2048) == 0,
           "mg_attn_key_lo window edges");
    report(mg_ring_slot(4100, 2048) == 4u && mg_ring_slot(2047, 2048) == 2047u && mg_ring_slot(2048, 2048) == 0u &&
               mg_ring_slot(7, 0) == 0u,
           "mg_ring_slot");
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    report(mg_argmax_better(2.0f, 5, 1.0f, 0) && mg_argmax_better(1.0f, 3, 1.0f, 7) && !mg_argmax_better(1.0f, 7, 1.0f, 3) &&
               !mg_argmax_better(1.0f, 3, 1.0f, 3) && !mg_argmax_better(qnan, 0, 1.0f, 5) &&
               mg_argmax_better(-0.0f, 1, 0.0f, 2) && !mg_argmax_better(0.0f, 2, -0.0f, 1),
           "mg_argmax_better: value desc, lowest id on ties, NaN never better, -0 == +0");

    // sin / cos
    std::vector<float> angles = {0.0f,     -0.0f,       1e-30f,    1e-5f,     0.5f,      0.7853981f, 1.0f,   2.0f,
                                 3.14159265f, 100.0f,   1000.5f,   65535.9f,  65536.0f,  65537.5f,   1e5f,   105615.0f,
                                 999999.5f, 1e6f,       1048575.0f, 1048576.0f, 3e7f,    1e10f,      3.4e38f, -1e6f,
                                 -12345.678f, 1.5707964f, 2.3561945f};
    for (int i = 0; i < 4000; ++i) angles.push_back(float(g_rng.uniform(-1.1e6, 1.1e6)));
    for (int i = 0; i < 2000; ++i) {
        const uint32_t u = uint32_t(g_rng.next());
        if ((u & 0x7F800000u) != 0x7F800000u) angles.push_back(bits2f(u));
    }
    int64_t worst = 0;
    ok            = true;
    for (const float x : angles) {
        float s = 0.0f, c = 0.0f;
        mg_sincosf_bits_exact(x, fbits(x), &s, &c);
        const float rs = float(std::sin(double(x))), rc = float(std::cos(double(x)));
        worst = std::max(worst, std::max(ulp_dist(s, rs), ulp_dist(c, rc)));
    }
    ok = worst <= 1;
    {
        float s = 0.0f, c = 0.0f;
        mg_sincosf_bits_exact(-0.0f, 0x80000000u, &s, &c);
        ok = ok && fbits(s) == 0x80000000u && c == 1.0f;
        mg_sincosf_bits_exact(std::numeric_limits<float>::infinity(), 0x7F800000u, &s, &c);
        ok = ok && std::isnan(s) && std::isnan(c);
        mg_sincosf_bits_exact(qnan, fbits(qnan), &s, &c);
        ok = ok && std::isnan(s) && std::isnan(c);
    }
    report(ok, "mg_sincosf_bits_exact: %zu angles (to 3.4e38) within %" PRId64 " ulp of FP64 sin / cos; -0, Inf, NaN",
           angles.size(), worst);

    float inv[64];
    mg_rope_inv_freq_host(kMgRopeTheta, kMgHeadDim, inv);
    ok = inv[0] == 1.0f;
    for (uint32_t i = 0; i < 64u; ++i) {
        ok = ok && fbits(inv[i]) == fbits(float(1.0 / std::pow(500000.0, double(2u * i) / 128.0)));
        if (i > 0u) ok = ok && inv[i] < inv[i - 1u];
    }
    report(ok && std::fabs(double(inv[63]) / std::pow(500000.0, -126.0 / 128.0) - 1.0) < 1e-7,
           "mg_rope_inv_freq_host: theta 500000, FP64 rounded once, strictly decreasing");
}

// =====================================================================================================================
// Embedding
// =====================================================================================================================
void test_embed() {
    section("mg_embed_nvfp4_exact");
    const uint32_t V = 40, K = kMgHiddenSize, R = 8;
    const int32_t  off = 100;
    const float    s2  = 0.0371f;
    DBuf<uint8_t>  w(size_t(V) * K / 2u), sb(size_t(V) * K / 16u);
    fill_fp4(w.p, sb.p, V, K);
    DBuf<int32_t>  tok(R);
    const int32_t  toks[R] = {103, 139, 140, 99, -1, 100, 117, 2147483647};
    for (uint32_t r = 0; r < R; ++r) tok.p[r] = toks[r];
    DBuf<uint16_t>      raw(size_t(R) * K), nrm(size_t(R) * K);
    const MgNvfp4Weight ew{w.p, sb.p, s2, V, K};
    if (!st_ok(mg_embed_nvfp4_exact(g_s, tok.p, ew, raw.p, R, off, false), "embed raw") ||
        !st_ok(mg_embed_nvfp4_exact(g_s, tok.p, ew, nrm.p, R, off, true, kMgRmsEps), "embed norm") ||
        !sync_ok("embed"))
        return;
    uint64_t           raw_bad = 0, zero_bad = 0, n_valid = 0;
    Tally              t;
    std::vector<float> e(K);
    for (uint32_t r = 0; r < R; ++r) {
        const int64_t local = int64_t(toks[r]) - off;
        const bool    valid = toks[r] >= 0 && local >= 0 && local < int64_t(V);
        if (!valid) {
            for (uint32_t k = 0; k < K; ++k) zero_bad += (raw.p[size_t(r) * K + k] != 0u || nrm.p[size_t(r) * K + k] != 0u);
            continue;
        }
        ++n_valid;
        for (uint32_t k = 0; k < K; ++k) {
            const float    prod = wval(w.p, sb.p, K, uint32_t(local), k) * s2;
            const uint16_t eb   = f2bf(prod);
            e[k]                = bf2f(eb);
            raw_bad += raw.p[size_t(r) * K + k] != eb;
        }
        const std::vector<double> y = norm_ref(e.data(), nullptr, K, kMgRmsEps, 0);
        for (uint32_t k = 0; k < K; ++k) t.add(bf2f(nrm.p[size_t(r) * K + k]), y[k], 1e-30, 1.0 / 128.0);
    }
    report(n_valid == 4u && raw_bad == 0u, "raw embedding == bf16((e2m1 * e4m3) * scalar_scale) bitwise (%" PRIu64
                                           " mismatches, %" PRIu64 " valid rows)",
           raw_bad, n_valid);
    report(zero_bad == 0u, "out-of-shard / negative / huge tokens -> +0 rows (raw and normed)");
    report(t.bad == 0u, "embed_norm (weightless, eps 1e-5) vs FP64: %" PRIu64 "/%" PRIu64 " bad, worst %.3g", t.bad,
           t.n, t.worst);
}

// =====================================================================================================================
// Norms
// =====================================================================================================================
void test_norms() {
    section("mg_centered_rmsnorm_exact / mg_rmsnorm_exact");
    const uint32_t R = 5, D = kMgHiddenSize;
    DBuf<uint16_t> x(size_t(R) * D), w(D), out(size_t(R) * D), inpl(size_t(R) * D);
    for (uint32_t i = 0; i < D; ++i) {
        x.p[i]                  = f2bf(float(g_rng.normal()));
        x.p[size_t(2) * D + i]  = f2bf(float(g_rng.normal() * 3e16));
        x.p[size_t(3) * D + i]  = (i % 3u == 0u) ? uint16_t(0x8000u) : f2bf(float(g_rng.normal() * 0.5));
        x.p[size_t(4) * D + i]  = f2bf(float(g_rng.normal() * 1e-20));
        w.p[i]                  = f2bf(clamp_w(g_rng.normal() * 0.1));
    }
    std::vector<float> xf(size_t(R) * D);
    for (size_t i = 0; i < xf.size(); ++i) xf[i] = bf2f(x.p[i]);
    for (const float eps : {kMgRmsEps, kMgPostNormEps}) {
        std::memcpy(inpl.p, x.p, x.bytes());
        if (!st_ok(mg_centered_rmsnorm_exact(g_s, x.p, w.p, out.p, R, D, eps), "centered") ||
            !st_ok(mg_centered_rmsnorm_exact(g_s, inpl.p, w.p, inpl.p, R, D, eps), "centered in-place") ||
            !sync_ok("centered"))
            return;
        Tally    t;
        uint64_t zero_bad = 0, sign_bad = 0;
        for (uint32_t r = 0; r < R; ++r) {
            const std::vector<double> y = norm_ref(xf.data() + size_t(r) * D, w.p, D, eps, 2);
            for (uint32_t i = 0; i < D; ++i) t.add(bf2f(out.p[size_t(r) * D + i]), y[i], 1e-30, 1.0 / 128.0);
        }
        for (uint32_t i = 0; i < D; ++i) {
            zero_bad += out.p[size_t(D) + i] != 0u;
            if (i % 3u == 0u) sign_bad += out.p[size_t(3) * D + i] != 0x8000u;
        }
        report(t.bad == 0u && zero_bad == 0u && sign_bad == 0u && std::memcmp(out.p, inpl.p, out.bytes()) == 0,
               "centered eps %.0e: gaussian / zero / 3e16 / -0 / 1e-20 rows vs FP64 (%" PRIu64 " bad, worst %.3g), "
               "zero row -> +0, -0 kept, in-place == out-of-place",
               double(eps), t.bad, t.worst);
    }
    if (!st_ok(mg_rmsnorm_exact(g_s, x.p, w.p, out.p, R, D, kMgRmsEps), "rmsnorm") || !sync_ok("rmsnorm")) return;
    Tally t;
    for (uint32_t r = 0; r < R; ++r) {
        const std::vector<double> y = norm_ref(xf.data() + size_t(r) * D, w.p, D, kMgRmsEps, 1);
        for (uint32_t i = 0; i < D; ++i) t.add(bf2f(out.p[size_t(r) * D + i]), y[i], 1e-30, 1.0 / 128.0);
    }
    report(t.bad == 0u, "standard RMSNorm (x * w) vs FP64: %" PRIu64 "/%" PRIu64 " bad, worst %.3g", t.bad, t.n, t.worst);
}

void test_res_add() {
    section("mg_centered_rmsnorm_res_add_exact");
    const uint32_t R = 4, D = kMgHiddenSize;
    const size_t   n = size_t(R) * D;
    DBuf<uint16_t> x(n), w(D), nw(D), h0(n), h1(n), h2(n), tmp(n), nx1(n), nx2(n);
    DBuf<float>    xf(n);
    fill_bf16(x.p, n, 2.0);
    fill_bf16(h0.p, n, 4.0);
    for (uint32_t i = 0; i < D; ++i) {
        w.p[i]  = f2bf(clamp_w(g_rng.normal() * 0.1));
        nw.p[i] = f2bf(clamp_w(g_rng.normal() * 0.1));
    }
    for (size_t i = 0; i < n; ++i) xf.p[i] = float(g_rng.normal() * 2.0);
    const char* names[3] = {"no next norm", "next centered", "next standard"};
    for (int mode = 0; mode < 3; ++mode) {
        std::memcpy(h1.p, h0.p, h0.bytes());
        std::memcpy(h2.p, h0.p, h0.bytes());
        bool ok = st_ok(mg_centered_rmsnorm_res_add_exact(g_s, x.p, DType::BF16, w.p, h1.p, R, D, kMgPostNormEps,
                                                          mode != 0 ? nw.p : nullptr, mode != 0 ? nx1.p : nullptr,
                                                          kMgRmsEps, mode == 1),
                        "res_add fused");
        ok = ok && st_ok(mg_centered_rmsnorm_exact(g_s, x.p, w.p, tmp.p, R, D, kMgPostNormEps), "unfused norm");
        ok = ok && st_ok(mg_residual_add_exact(g_s, h2.p, tmp.p, DType::BF16, h2.p, R, D), "unfused add");
        if (mode == 1) ok = ok && st_ok(mg_centered_rmsnorm_exact(g_s, h2.p, nw.p, nx2.p, R, D, kMgRmsEps), "next c");
        if (mode == 2) ok = ok && st_ok(mg_rmsnorm_exact(g_s, h2.p, nw.p, nx2.p, R, D, kMgRmsEps), "next s");
        if (!ok || !sync_ok("res_add")) return;
        const bool eq = std::memcmp(h1.p, h2.p, h1.bytes()) == 0 && (mode == 0 || std::memcmp(nx1.p, nx2.p, nx1.bytes()) == 0);
        report(eq, "BF16 x, %s: fused == centered_norm + residual_add (+ next norm) bitwise", names[mode]);
    }
    std::memcpy(h1.p, h0.p, h0.bytes());
    if (!st_ok(mg_centered_rmsnorm_res_add_exact(g_s, xf.p, DType::F32, w.p, h1.p, R, D, kMgPostNormEps), "res_add F32") ||
        !sync_ok("res_add F32"))
        return;
    Tally t;
    for (uint32_t r = 0; r < R; ++r) {
        const std::vector<double> y = norm_ref(xf.p + size_t(r) * D, w.p, D, kMgPostNormEps, 2);
        for (uint32_t i = 0; i < D; ++i) {
            const double nb = bf2f(f2bf(float(y[i])));
            const double hv = bf2f(h0.p[size_t(r) * D + i]);
            t.add(bf2f(h1.p[size_t(r) * D + i]), hv + nb, 1e-30 + (std::fabs(hv) + std::fabs(nb)) / 128.0, 0.0);
        }
    }
    report(t.bad == 0u, "F32 x (no BF16 pre-rounding) vs FP64: %" PRIu64 "/%" PRIu64 " bad, worst %.3g", t.bad, t.n,
           t.worst);
    const Status g = mg_centered_rmsnorm_res_add_exact(g_s, x.p, DType::BF16, w.p, h1.p, R, D, kMgPostNormEps, nw.p, h1.p);
    const Status g2 = mg_centered_rmsnorm_res_add_exact(g_s, x.p, DType::I32, w.p, h1.p, R, D, kMgPostNormEps);
    report(g.code == ErrorCode::InvalidArgument && g2.code == ErrorCode::Unsupported,
           "guards: next_out aliasing h_inout -> InvalidArgument, x_dtype I32 -> Unsupported");
}

// =====================================================================================================================
// QK norm + RoPE
// =====================================================================================================================
void test_qk_rope() {
    section("mg_qk_norm_rope_exact");
    float invh[64];
    mg_rope_inv_freq_host(kMgRopeTheta, kMgHeadDim, invh);
    DBuf<float> invf(64);
    std::memcpy(invf.p, invh, sizeof(invh));
    const uint32_t R    = kMgMaxRows;
    const int32_t  pos0 = 999990;
    const uint32_t cfgs[2][2] = {{32u, 2u}, {16u, 1u}};
    DBuf<MgStepMetaDev> meta(1);
    for (uint32_t r = 0; r < R; ++r) meta.p->pos[r] = pos0 + int32_t(r);
    for (const auto& cfg : cfgs) {
        const uint32_t qh = cfg[0], kvh = cfg[1];
        const size_t   nq = size_t(R) * qh * kMgHeadDim, nk = size_t(R) * kvh * kMgHeadDim;
        for (const bool rope : {true, false}) {
            DBuf<uint16_t> q(nq), k(nk), qo(nq), ko(nk), qm(nq), km(nk);
            fill_bf16(q.p, nq, 1.5);
            fill_bf16(k.p, nk, 0.7);
            std::vector<uint16_t> q0(q.p, q.p + nq), k0(k.p, k.p + nk);
            const float*          iv = rope ? invf.p : nullptr;
            bool ok = st_ok(mg_qk_norm_rope_exact(g_s, q.p, k.p, qo.p, ko.p, iv, R, qh, kvh, kMgHeadDim, nullptr, pos0,
                                                  rope),
                            "qk host pos");
            ok = ok && st_ok(mg_qk_norm_rope_exact(g_s, q.p, k.p, qm.p, km.p, iv, R, qh, kvh, kMgHeadDim, meta.p, 0, rope),
                             "qk d_meta");
            ok = ok && st_ok(mg_qk_norm_rope_exact(g_s, q.p, k.p, q.p, k.p, iv, R, qh, kvh, kMgHeadDim, nullptr, pos0,
                                                   rope),
                             "qk in-place");
            if (!ok || !sync_ok("qk")) return;
            Tally t;
            for (uint32_t r = 0; r < R; ++r) {
                for (uint32_t hh = 0; hh < qh + kvh; ++hh) {
                    const bool      isq = hh < qh;
                    const uint32_t  h   = isq ? hh : hh - qh;
                    const size_t    o   = size_t(r) * (isq ? qh : kvh) * kMgHeadDim + size_t(h) * kMgHeadDim;
                    const uint16_t* src = (isq ? q0.data() : k0.data()) + o;
                    const uint16_t* got = (isq ? qo.p : ko.p) + o;
                    const double    sc  = isq ? double(kMgQScale) : double(kMgKScale);
                    double          ss  = 0.0;
                    for (uint32_t d = 0; d < kMgHeadDim; ++d) ss += double(bf2f(src[d])) * double(bf2f(src[d]));
                    const double inv = 1.0 / std::sqrt(ss / 128.0 + double(kMgRmsEps));
                    for (uint32_t i = 0; i < 64u; ++i) {
                        const double a = double(bf2f(src[i])) * inv * sc, b = double(bf2f(src[i + 64u])) * inv * sc;
                        double       y0 = a, y1 = b;
                        if (rope) {
                            const float ang = float(pos0 + int32_t(r)) * invh[i];
                            const double c = std::cos(double(ang)), s = std::sin(double(ang));
                            y0 = a * c - b * s;
                            y1 = b * c + a * s;
                        }
                        const double tol = (std::fabs(a) + std::fabs(b)) / 128.0 + 1e-6;
                        t.add(bf2f(got[i]), y0, tol, 0.0);
                        t.add(bf2f(got[i + 64u]), y1, tol, 0.0);
                    }
                }
            }
            const bool meta_eq = std::memcmp(qo.p, qm.p, qo.bytes()) == 0 && std::memcmp(ko.p, km.p, ko.bytes()) == 0;
            const bool inpl_eq = std::memcmp(qo.p, q.p, qo.bytes()) == 0 && std::memcmp(ko.p, k.p, ko.bytes()) == 0;
            report(t.bad == 0u && meta_eq && inpl_eq,
                   "%u q / %u kv heads, rope %s, pos ~1e6: vs FP64 (%" PRIu64 "/%" PRIu64 " bad, worst %.3g), d_meta == "
                   "host pos0 bitwise, in-place == out-of-place",
                   qh, kvh, rope ? "on" : "off (NoPE)", t.bad, t.n, t.worst);
        }
    }
    // Padding row: meta pos < 0 is treated as position 0.
    DBuf<uint16_t> q(kMgHeadDim * 2u), k(kMgHeadDim), qa(kMgHeadDim * 2u), ka(kMgHeadDim), qb(kMgHeadDim * 2u),
        kb(kMgHeadDim);
    fill_bf16(q.p, q.n, 1.0);
    fill_bf16(k.p, k.n, 1.0);
    meta.p->pos[0] = -3;
    if (!st_ok(mg_qk_norm_rope_exact(g_s, q.p, k.p, qa.p, ka.p, invf.p, 1, 2, 1, kMgHeadDim, meta.p, 0, true), "pad") ||
        !st_ok(mg_qk_norm_rope_exact(g_s, q.p, k.p, qb.p, kb.p, invf.p, 1, 2, 1, kMgHeadDim, nullptr, 0, true), "pos0") ||
        !sync_ok("qk pad"))
        return;
    report(std::memcmp(qa.p, qb.p, qa.bytes()) == 0 && std::memcmp(ka.p, kb.p, ka.bytes()) == 0,
           "d_meta pos -3 (padding row) == position 0 bitwise");
}

// Wave W10 property (seeded): the one-CTA-per-row prefill kernel is BITWISE == mg_qk_norm_rope_exact over randomized
// head counts (fewer / more than the 8 warps, uneven warp trip counts), row counts past the exact-pass limit, rope
// on / off, host pos0 vs d_meta positions (incl. negative), out of place and in place.
void test_qk_rope_rows_property() {
    section("mg_qk_norm_rope_rows_exact == mg_qk_norm_rope_exact (property)");
    float invh[64];
    mg_rope_inv_freq_host(kMgRopeTheta, kMgHeadDim, invh);
    DBuf<float> invf(64);
    std::memcpy(invf.p, invh, sizeof(invh));
    DBuf<MgStepMetaDev> meta(1);
    const uint32_t      fixed[5][3] = {{32u, 2u, 300u}, {16u, 1u, 4096u}, {1u, 0u, 1u}, {0u, 3u, 7u}, {7u, 2u, 17u}};
    constexpr uint32_t  kTrials     = 24;
    for (uint32_t trial = 0; trial < kTrials; ++trial) {
        const bool     rnd      = trial >= 5u;
        const uint32_t qh       = rnd ? g_rng.below(40u) : fixed[trial][0];
        const uint32_t kvh      = rnd ? 1u + g_rng.below(8u) : fixed[trial][1];
        const bool     use_meta = rnd && (trial % 3u) == 0u;
        const uint32_t R        = rnd ? 1u + g_rng.below(use_meta ? kMgMaxRows : 200u) : fixed[trial][2];
        const bool     rope     = (trial % 4u) != 1u;
        const int32_t  pos0     = int32_t(g_rng.below(2000000u));
        if (use_meta)
            for (uint32_t r = 0; r < R; ++r) meta.p->pos[r] = int32_t(g_rng.below(100000u)) - 5;
        const MgStepMetaDev* dm = use_meta ? meta.p : nullptr;
        const size_t         nq = size_t(R) * qh * kMgHeadDim, nk = size_t(R) * kvh * kMgHeadDim;
        DBuf<uint16_t>       q(nq + 1u), k(nk + 1u), qa(nq + 1u), ka(nk + 1u), qb(nq + 1u), kb(nk + 1u);
        fill_bf16(q.p, q.n, 1.5);
        fill_bf16(k.p, k.n, 0.7);
        if (nk >= kMgHeadDim) std::memset(k.p, 0, kMgHeadDim * sizeof(uint16_t));  // an all-zero head (eps path)
        std::memset(qa.p, 0xA5, qa.bytes());
        std::memset(qb.p, 0xA5, qb.bytes());
        std::memset(ka.p, 0xA5, ka.bytes());
        std::memset(kb.p, 0xA5, kb.bytes());
        const float* iv = rope ? invf.p : nullptr;
        bool ok = st_ok(mg_qk_norm_rope_exact(g_s, q.p, k.p, qa.p, ka.p, iv, R, qh, kvh, kMgHeadDim, dm, pos0, rope),
                        "per head");
        ok = ok && st_ok(mg_qk_norm_rope_rows_exact(g_s, q.p, k.p, qb.p, kb.p, iv, R, qh, kvh, kMgHeadDim, dm, pos0,
                                                    rope),
                         "per row");
        ok = ok && st_ok(mg_qk_norm_rope_rows_exact(g_s, q.p, k.p, q.p, k.p, iv, R, qh, kvh, kMgHeadDim, dm, pos0,
                                                    rope),
                         "per row in place");
        if (!ok || !sync_ok("qk rows")) return;
        const bool out_eq = std::memcmp(qa.p, qb.p, qa.bytes()) == 0 && std::memcmp(ka.p, kb.p, ka.bytes()) == 0;
        const bool inp_eq = std::memcmp(qa.p, q.p, nq * sizeof(uint16_t)) == 0 &&
                            std::memcmp(ka.p, k.p, nk * sizeof(uint16_t)) == 0;
        report(out_eq && inp_eq, "trial %u: %u q / %u kv heads, R %u, rope %d, meta %d: out %s, in place %s", trial, qh,
               kvh, R, int(rope), int(use_meta), out_eq ? "==" : "DIFFERS", inp_eq ? "==" : "DIFFERS");
    }
}

// =====================================================================================================================
// SWA ring + attention
// =====================================================================================================================
void test_swa_case(uint32_t qh, uint32_t kvh, uint32_t hist, uint32_t R) {
    const uint32_t W = kvh * kMgHeadDim, QW = qh * kMgHeadDim, cap = kMgSwaRingCap, win = kMgSlidingWindow, G = qh / kvh;
    const uint32_t P = hist + R;
    std::vector<uint16_t> Kall(size_t(P) * W), Vall(size_t(P) * W);
    fill_vec(Kall, 1.0);
    fill_vec(Vall, 1.0);
    DBuf<uint16_t> kr(size_t(cap) * W), vr(size_t(cap) * W);
    fill_bf16(kr.p, kr.n, 40.0);  // garbage in never-visible slots dominates any wrong read
    fill_bf16(vr.p, vr.n, 1000.0);
    for (uint32_t p = hist > cap ? hist - cap : 0u; p < hist; ++p) {
        std::memcpy(kr.p + size_t(p % cap) * W, &Kall[size_t(p) * W], W * 2u);
        std::memcpy(vr.p + size_t(p % cap) * W, &Vall[size_t(p) * W], W * 2u);
    }
    const std::vector<uint16_t> rk0(kr.p, kr.p + kr.n), rv0(vr.p, vr.p + vr.n);
    DBuf<uint16_t> ks(size_t(R) * W), vs(size_t(R) * W), q(size_t(R) * QW);
    std::memcpy(ks.p, &Kall[size_t(hist) * W], ks.bytes());
    std::memcpy(vs.p, &Vall[size_t(hist) * W], vs.bytes());
    fill_bf16(q.p, q.n, 1.0);
    const uint64_t pbytes = mg_attn_partial_bytes(R, qh, kMgHeadDim);
    DBuf<float>    part(pbytes / 4u);
    DBuf<uint16_t> o_split(q.n), o_one(q.n), o_meta(q.n), o_seq(q.n);
    DBuf<MgStepMetaDev> meta(1);
    meta.p->hist_len = int32_t(hist);
    meta.p->n_commit = int32_t(R);
    for (uint32_t r = 0; r < R; ++r) {
        meta.p->pos[r]    = int32_t(hist + r);
        meta.p->kv_len[r] = int32_t(hist + r + 1u);
    }
    bool ok = st_ok(mg_swa_attn_exact(g_s, q.p, ks.p, vs.p, kr.p, vr.p, o_split.p, part.p, pbytes, R, qh, kvh,
                                      kMgHeadDim, cap, win, nullptr, int32_t(hist)),
                    "swa split");
    ok = ok && st_ok(mg_swa_attn_exact(g_s, q.p, ks.p, vs.p, kr.p, vr.p, o_one.p, nullptr, 0, R, qh, kvh, kMgHeadDim,
                                       cap, win, nullptr, int32_t(hist)),
                     "swa one split");
    ok = ok && st_ok(mg_swa_attn_exact(g_s, q.p, ks.p, vs.p, kr.p, vr.p, o_meta.p, part.p, pbytes, R, qh, kvh,
                                       kMgHeadDim, cap, win, meta.p, 0),
                     "swa d_meta");
    // Sequential: R 1-row decode steps, each committing its row before the next.
    DBuf<uint16_t> kr2(kr.n), vr2(vr.n);
    std::memcpy(kr2.p, kr.p, kr.bytes());
    std::memcpy(vr2.p, vr.p, vr.bytes());
    for (uint32_t t = 0; t < R && ok; ++t) {
        ok = st_ok(mg_swa_attn_exact(g_s, q.p + size_t(t) * QW, ks.p + size_t(t) * W, vs.p + size_t(t) * W, kr2.p,
                                     vr2.p, o_seq.p + size_t(t) * QW, part.p, pbytes, 1, qh, kvh, kMgHeadDim, cap, win,
                                     nullptr, int32_t(hist + t)),
                   "swa seq");
        ok = ok && st_ok(mg_swa_kv_write_exact(g_s, ks.p + size_t(t) * W, vs.p + size_t(t) * W, kr2.p, vr2.p, 1, kvh,
                                               kMgHeadDim, cap, nullptr, int32_t(hist + t)),
                         "swa seq commit");
    }
    if (!ok || !sync_ok("swa")) return;
    Tally               ts, t1;
    std::vector<double> ref(kMgHeadDim);
    for (uint32_t r = 0; r < R; ++r) {
        const int64_t kv_len = int64_t(hist) + r + 1;
        const int64_t lo     = std::max<int64_t>({kv_len - int64_t(win), int64_t(hist) - int64_t(cap), 0});
        for (uint32_t h = 0; h < qh; ++h) {
            const uint32_t                g = h / G;
            std::vector<const uint16_t*> kp, vp;
            for (int64_t p = lo; p < kv_len; ++p) {
                kp.push_back(&Kall[size_t(p) * W + size_t(g) * kMgHeadDim]);
                vp.push_back(&Vall[size_t(p) * W + size_t(g) * kMgHeadDim]);
            }
            attn_ref(q.p + size_t(r) * QW + size_t(h) * kMgHeadDim, kp, vp, double(kMgSoftmaxScale), ref.data());
            for (uint32_t d = 0; d < kMgHeadDim; ++d) {
                const size_t o = size_t(r) * QW + size_t(h) * kMgHeadDim + d;
                ts.add(bf2f(o_split.p[o]), ref[d], 2e-3, 1.0 / 128.0);
                t1.add(bf2f(o_one.p[o]), ref[d], 2e-3, 1.0 / 128.0);
            }
        }
    }
    report(ts.bad == 0u && t1.bad == 0u,
           "swa %u/%u heads hist %u R %u: split-KV / 1-split vs FP64 (%" PRIu64 " / %" PRIu64 " bad of %" PRIu64
           ", worst %.3g / %.3g)",
           qh, kvh, hist, R, ts.bad, t1.bad, ts.n, ts.worst, t1.worst);
    report(std::memcmp(o_meta.p, o_split.p, o_split.bytes()) == 0 && std::memcmp(o_seq.p, o_split.p, o_split.bytes()) == 0,
           "swa hist %u R %u: d_meta == host pos0, R-row == R sequential 1-row steps + commits (bitwise)", hist, R);

    // Commits: n_commit 99 (clamped to R) == the sequential ring; n_commit R / 2 writes exactly those rows.
    meta.p->n_commit = 99;
    if (!st_ok(mg_swa_kv_write_exact(g_s, ks.p, vs.p, kr.p, vr.p, R, kvh, kMgHeadDim, cap, meta.p, 0), "commit") ||
        !sync_ok("commit"))
        return;
    const bool full_eq = std::memcmp(kr.p, kr2.p, kr.bytes()) == 0 && std::memcmp(vr.p, vr2.p, vr.bytes()) == 0;
    std::memcpy(kr.p, rk0.data(), kr.bytes());
    std::memcpy(vr.p, rv0.data(), vr.bytes());
    const uint32_t half = R / 2u;
    meta.p->n_commit    = int32_t(half);
    if (!st_ok(mg_swa_kv_write_exact(g_s, ks.p, vs.p, kr.p, vr.p, R, kvh, kMgHeadDim, cap, meta.p, 0), "commit half") ||
        !sync_ok("commit half"))
        return;
    uint64_t bad = 0;
    for (uint32_t r = 0; r < R; ++r) {
        const size_t    slot = size_t((hist + r) % cap) * W;
        const uint16_t* ek   = r < half ? ks.p + size_t(r) * W : &rk0[slot];
        const uint16_t* ev   = r < half ? vs.p + size_t(r) * W : &rv0[slot];
        bad += std::memcmp(kr.p + slot, ek, W * 2u) != 0 || std::memcmp(vr.p + slot, ev, W * 2u) != 0;
    }
    report(full_eq && bad == 0u, "swa_kv_write: n_commit clamp == sequential ring; n_commit %u of %u commits only "
                                 "those rows",
           half, R);
}

void test_swa_big_commit() {
    // Host-fallback commit of 2100 rows into a 2048 ring: only the last 2048 rows land, each slot written once.
    const uint32_t rows = 2100, cap = kMgSwaRingCap, W = kMgHeadDim;
    const int32_t  base = 777;
    DBuf<uint16_t> ks(size_t(rows) * W), vs(size_t(rows) * W), kr(size_t(cap) * W), vr(size_t(cap) * W);
    fill_bf16(ks.p, ks.n, 1.0);
    fill_bf16(vs.p, vs.n, 1.0);
    if (!st_ok(mg_swa_kv_write_exact(g_s, ks.p, vs.p, kr.p, vr.p, rows, 1, kMgHeadDim, cap, nullptr, base), "big") ||
        !sync_ok("big commit"))
        return;
    uint64_t bad = 0;
    for (uint32_t r = rows - cap; r < rows; ++r) {
        const size_t slot = size_t((uint32_t(base) + r) % cap) * W;
        bad += std::memcmp(kr.p + slot, ks.p + size_t(r) * W, W * 2u) != 0 ||
               std::memcmp(vr.p + slot, vs.p + size_t(r) * W, W * 2u) != 0;
    }
    report(bad == 0u, "swa_kv_write rows 2100 > ring 2048: ring == last 2048 rows (%" PRIu64 " bad slots)", bad);
}

// =====================================================================================================================
// Paged KV + full attention
// =====================================================================================================================
struct Pool {
    uint32_t        pt, max_blocks, num_pages, W;
    DBuf<int32_t>   bt;
    DBuf<uint16_t>  kp, vp;
    Pool(uint32_t pt_, uint32_t L, uint32_t W_, int32_t mask_blk)
        : pt(pt_), max_blocks((L + pt_ - 1u) / pt_ + 2u), num_pages(max_blocks + 3u), W(W_), bt(max_blocks),
          kp(size_t(num_pages) * pt_ * W_), vp(size_t(num_pages) * pt_ * W_) {
        std::vector<int32_t> perm(num_pages);
        std::iota(perm.begin(), perm.end(), 0);
        for (uint32_t i = num_pages - 1u; i > 0u; --i) std::swap(perm[i], perm[g_rng.below(i + 1u)]);
        for (uint32_t i = 0; i < max_blocks; ++i) bt.p[i] = perm[i];
        if (mask_blk >= 0) bt.p[mask_blk] = -1;
    }
    MgPagedKv view() const {
        MgPagedKv kv{};
        kv.k_pool      = kp.p;
        kv.v_pool      = vp.p;
        kv.block_table = bt.p;
        kv.page_tokens = pt;
        kv.num_pages   = num_pages;
        kv.max_blocks  = max_blocks;
        kv.kv_dtype    = KVDtype::BF16;
        return kv;
    }
    bool masked(uint32_t p) const { return bt.p[p / pt] < 0; }
    // Pool contents == kin / vin for every unmasked position < L, unreferenced pages untouched (zero).
    uint64_t verify(const uint16_t* kin, const uint16_t* vin, uint32_t L) const {
        uint64_t          bad = 0;
        std::vector<char> used(num_pages, 0);
        for (uint32_t b = 0; b < max_blocks; ++b)
            if (bt.p[b] >= 0) used[size_t(bt.p[b])] = 1;
        for (uint32_t p = 0; p < L; ++p) {
            const int32_t e = bt.p[p / pt];
            if (e < 0) continue;
            const size_t o = (size_t(e) * pt + p % pt) * W;
            bad += std::memcmp(kp.p + o, kin + size_t(p) * W, W * 2u) != 0 ||
                   std::memcmp(vp.p + o, vin + size_t(p) * W, W * 2u) != 0;
        }
        for (uint32_t pg = 0; pg < num_pages; ++pg) {
            if (used[pg] != 0) continue;
            for (size_t i = 0; i < size_t(pt) * W; ++i) bad += kp.p[size_t(pg) * pt * W + i] != 0u || vp.p[size_t(pg) * pt * W + i] != 0u;
        }
        return bad;
    }
};

void test_paged_case(uint32_t qh, uint32_t kvh, uint32_t pt, uint32_t L, uint32_t R, int32_t mask_blk) {
    const uint32_t W = kvh * kMgHeadDim, QW = qh * kMgHeadDim, G = qh / kvh;
    Pool           pool(pt, L, W, mask_blk);
    DBuf<uint16_t> kin(size_t(L) * W), vin(size_t(L) * W), q(size_t(R) * QW);
    fill_bf16(kin.p, kin.n, 1.0);
    fill_bf16(vin.p, vin.n, 1.0);
    fill_bf16(q.p, q.n, 1.0);
    const MgPagedKv kv     = pool.view();
    const int32_t   pos0   = int32_t(L - R);
    const uint64_t  pbytes = mg_attn_partial_bytes(R, qh, kMgHeadDim);
    DBuf<float>     part(pbytes / 4u);
    DBuf<uint16_t>  o_split(q.n), o_one(q.n), o_meta(q.n), o_seq(q.n);
    DBuf<MgStepMetaDev> meta(1);
    for (uint32_t r = 0; r < R; ++r) {
        meta.p->pos[r]    = pos0 + int32_t(r);
        meta.p->kv_len[r] = pos0 + int32_t(r) + 1;
    }
    bool ok = st_ok(mg_paged_kv_write_exact(g_s, kin.p, vin.p, kv, L, kvh, kMgHeadDim, nullptr, 0), "paged write");
    ok = ok && st_ok(mg_full_attn_exact(g_s, q.p, kv, o_split.p, part.p, pbytes, R, qh, kvh, kMgHeadDim, nullptr, pos0),
                     "full split");
    ok = ok && st_ok(mg_full_attn_exact(g_s, q.p, kv, o_one.p, nullptr, 0, R, qh, kvh, kMgHeadDim, nullptr, pos0),
                     "full one");
    ok = ok && st_ok(mg_full_attn_exact(g_s, q.p, kv, o_meta.p, part.p, pbytes, R, qh, kvh, kMgHeadDim, meta.p, 0),
                     "full meta");
    for (uint32_t t = 0; t < R && ok; ++t)
        ok = st_ok(mg_full_attn_exact(g_s, q.p + size_t(t) * QW, kv, o_seq.p + size_t(t) * QW, part.p, pbytes, 1, qh,
                                      kvh, kMgHeadDim, nullptr, pos0 + int32_t(t)),
                   "full seq");
    if (!ok || !sync_ok("paged")) return;
    const uint64_t pool_bad = pool.verify(kin.p, vin.p, L);
    Tally               ts, t1;
    std::vector<double> ref(kMgHeadDim);
    for (uint32_t r = 0; r < R; ++r) {
        const uint32_t kv_len = uint32_t(pos0) + r + 1u;
        for (uint32_t h = 0; h < qh; ++h) {
            const uint32_t                g = h / G;
            std::vector<const uint16_t*> kp, vp;
            for (uint32_t p = 0; p < kv_len; ++p) {
                if (pool.masked(p)) continue;
                kp.push_back(kin.p + size_t(p) * W + size_t(g) * kMgHeadDim);
                vp.push_back(vin.p + size_t(p) * W + size_t(g) * kMgHeadDim);
            }
            attn_ref(q.p + size_t(r) * QW + size_t(h) * kMgHeadDim, kp, vp, double(kMgSoftmaxScale), ref.data());
            for (uint32_t d = 0; d < kMgHeadDim; ++d) {
                const size_t o = size_t(r) * QW + size_t(h) * kMgHeadDim + d;
                ts.add(bf2f(o_split.p[o]), ref[d], 2e-3, 1.0 / 128.0);
                t1.add(bf2f(o_one.p[o]), ref[d], 2e-3, 1.0 / 128.0);
            }
        }
    }
    report(pool_bad == 0u, "paged write page_tokens %u, %u pages, shuffled table, masked block %d: pool exact, unused "
                           "pages untouched (%" PRIu64 " bad)",
           pt, pool.num_pages, mask_blk, pool_bad);
    report(ts.bad == 0u && t1.bad == 0u,
           "full attn %u/%u heads L %u R %u: split / 1-split vs FP64 (%" PRIu64 " / %" PRIu64 " bad of %" PRIu64
           ", worst %.3g / %.3g)",
           qh, kvh, L, R, ts.bad, t1.bad, ts.n, ts.worst, t1.worst);
    report(std::memcmp(o_meta.p, o_split.p, o_split.bytes()) == 0 && std::memcmp(o_seq.p, o_split.p, o_split.bytes()) == 0,
           "full attn: d_meta == host pos0, R-row == 1-row launches (bitwise)");
}

// =====================================================================================================================
// Elementwise: gate, SwiGLU, residual add, softcap
// =====================================================================================================================
void test_elementwise() {
    section("attn gate / SwiGLU / residual add");
    const uint32_t R = 3, D = 1000;
    const size_t   n = size_t(R) * D;
    DBuf<uint16_t> a(n), g(n), o(n), o2(n);
    DBuf<float>    bf(n);
    fill_bf16(a.p, n, 2.0);
    fill_bf16(g.p, n, 4.0);
    const float edge[] = {std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(), 100.0f,
                          -100.0f, -0.0f, 0.0f, 88.7f, -88.7f, 1e-30f, std::numeric_limits<float>::quiet_NaN()};
    for (size_t i = 0; i < sizeof(edge) / sizeof(edge[0]); ++i) g.p[i] = f2bf(edge[i]);
    if (!st_ok(mg_attn_gate_exact(g_s, a.p, g.p, o.p, R, D), "gate") ||
        !st_ok(mg_swiglu_exact(g_s, g.p, a.p, o2.p, R, D), "swiglu") || !sync_ok("gate/swiglu"))
        return;
    Tally tg, tsw;
    for (size_t i = 0; i < n; ++i) {
        const double gv = bf2f(g.p[i]), av = bf2f(a.p[i]);
        const double sig = 1.0 / (1.0 + std::exp(-gv));
        tg.add(bf2f(o.p[i]), av * sig, 1e-30, 1.0 / 128.0);
        tsw.add(bf2f(o2.p[i]), gv * sig * av, 1e-30, 1.0 / 128.0);
    }
    report(tg.bad == 0u, "attn gate a * sigmoid(g) vs FP64 incl. +-inf / +-100 / NaN gates (%" PRIu64 "/%" PRIu64
                         " bad, worst %.3g)",
           tg.bad, tg.n, tg.worst);
    report(tsw.bad == 0u, "SwiGLU silu(g) * u vs FP64 incl. +-inf / NaN (%" PRIu64 "/%" PRIu64 " bad, worst %.3g)",
           tsw.bad, tsw.n, tsw.worst);

    // Residual add: bitwise vs host FP32 add (inf + finite, overflow to inf, -0 + -0).
    // Reset g.p completely (previous SwiGLU test left quiet NaN at g.p[9], whose payload differs across CPU/GPU).
    for (size_t i = 0; i < n; ++i) {
        g.p[i]  = f2bf(float(g_rng.normal() * 3.0));
        bf.p[i] = float(g_rng.normal() * 3.0);
    }
    a.p[0]  = f2bf(3.0e38f);
    g.p[0]  = f2bf(3.0e38f);
    bf.p[0] = 3.0e38f;
    a.p[1]  = 0x8000u;
    g.p[1]  = 0x8000u;
    bf.p[1] = -0.0f;
    a.p[2]  = 0x7F80u;
    g.p[2]  = f2bf(-5.0f);
    bf.p[2] = -5.0f;
    std::memcpy(o.p, a.p, a.bytes());
    if (!st_ok(mg_residual_add_exact(g_s, a.p, g.p, DType::BF16, o2.p, R, D), "res bf16") ||
        !st_ok(mg_residual_add_exact(g_s, o.p, bf.p, DType::F32, o.p, R, D), "res f32 in-place") || !sync_ok("res"))
        return;
    uint64_t bad = 0;
    for (size_t i = 0; i < n; ++i) {
        bad += o2.p[i] != f2bf(bf2f(a.p[i]) + bf2f(g.p[i]));
        bad += o.p[i] != f2bf(bf2f(a.p[i]) + bf.p[i]);
    }
    report(bad == 0u, "residual add BF16 / F32 b (out aliasing a) bitwise vs host FP32 (%" PRIu64 " bad)", bad);
}

void test_softcap() {
    section("mg_logit_softcap_exact");
    const uint32_t R = 4, V = 5000;
    const size_t   n = size_t(R) * V;
    DBuf<float>    xf(n), of(n), inpl(n), ob(n);
    DBuf<uint16_t> xb(n);
    const float    inf = std::numeric_limits<float>::infinity();
    const float    edge[] = {inf, -inf, 1e30f, -1e30f, 3.4e38f, -0.0f, 0.0f, 1e-40f, 101.98f, -101.98f, 500.0f,
                          std::numeric_limits<float>::quiet_NaN()};
    for (size_t i = 0; i < n; ++i) xf.p[i] = float(g_rng.normal() * 60.0);
    for (size_t i = 0; i < sizeof(edge) / sizeof(edge[0]); ++i) xf.p[i] = edge[i];
    for (size_t i = 0; i < n; ++i) xb.p[i] = f2bf(xf.p[i]);
    std::memcpy(inpl.p, xf.p, xf.bytes());
    if (!st_ok(mg_logit_softcap_exact(g_s, xf.p, DType::F32, of.p, R, V), "softcap f32") ||
        !st_ok(mg_logit_softcap_exact(g_s, inpl.p, DType::F32, inpl.p, R, V), "softcap in-place") ||
        !st_ok(mg_logit_softcap_exact(g_s, xb.p, DType::BF16, ob.p, R, V), "softcap bf16") || !sync_ok("softcap"))
        return;
    Tally tf, tb;
    auto  ref = [](float x) {
        const float t = (x * kMgOutputMult) / kMgLogitSoftcap;
        return double(kMgLogitSoftcap) * std::tanh(double(t));
    };
    for (size_t i = 0; i < n; ++i) {
        tf.add(of.p[i], ref(xf.p[i]), 1e-30, 5e-7);
        tb.add(ob.p[i], ref(bf2f(xb.p[i])), 1e-30, 5e-7);
    }
    const bool ends = of.p[0] == 20.0f && of.p[1] == -20.0f && of.p[2] == 20.0f && of.p[4] == 20.0f &&
                      fbits(of.p[5]) == 0x80000000u && std::isnan(of.p[11]);
    report(tf.bad == 0u && tb.bad == 0u && ends && std::memcmp(inpl.p, of.p, of.bytes()) == 0,
           "20 * tanh((x * 0.196116) / 20) vs FP64 (F32 %" PRIu64 ", BF16 %" PRIu64 " bad of %" PRIu64
           "; worst %.3g), +-inf -> +-20, -0 kept, NaN kept, in-place == out-of-place",
           tf.bad, tb.bad, tf.n, std::max(tf.worst, tb.worst));
}

void test_argmax() {
    section("mg_argmax_exact");
    const uint32_t R = 8, V = 1000, ld = 1003;
    const int32_t  off = 101024;
    const float    ninf = -std::numeric_limits<float>::infinity(), qnan = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> h(size_t(R) * ld);
    for (auto& v : h) v = bf2f(f2bf(float(g_rng.normal() * 2.0)));
    for (uint32_t r = 0; r < R; ++r)
        for (uint32_t v = V; v < ld; ++v) h[size_t(r) * ld + v] = 1e30f;  // gap columns must not be read
    float* row = &h[size_t(1) * ld];
    row[500] = 60.0f;  // exact tie across threads 244 / 37 -> lowest id 37
    row[37]  = 60.0f;
    row      = &h[size_t(2) * ld];
    row[0]   = qnan;
    row[10]  = qnan;
    row[999] = 7.0f;
    row      = &h[size_t(3) * ld];
    for (uint32_t v = 0; v < V; ++v) row[v] = qnan;
    row = &h[size_t(4) * ld];
    for (uint32_t v = 0; v < V; ++v) row[v] = ninf;
    row[3] = -0.0f;
    row[7] = 0.0f;
    row    = &h[size_t(5) * ld];
    for (uint32_t v = 0; v < V; ++v) row[v] = ninf;
    h[size_t(6) * ld + 999] = 50.0f;
    row = &h[size_t(7) * ld];
    for (uint32_t v = 0; v < V; ++v) row[v] = 1.0f;
    DBuf<float>    lf(h.size()), vf(R), vb(R);
    DBuf<uint16_t> lb(h.size());
    DBuf<int32_t>  idf(R), idb(R);
    for (size_t i = 0; i < h.size(); ++i) {
        lf.p[i] = h[i];
        lb.p[i] = f2bf(h[i]);
    }
    if (!st_ok(mg_argmax_exact(g_s, lf.p, DType::F32, idf.p, vf.p, R, V, off, ld), "argmax f32") ||
        !st_ok(mg_argmax_exact(g_s, lb.p, DType::BF16, idb.p, vb.p, R, V, off, ld), "argmax bf16") || !sync_ok("argmax"))
        return;
    uint64_t bad = 0;
    for (uint32_t r = 0; r < R; ++r) {
        int32_t bi = -1;
        float   bv = qnan;
        for (uint32_t v = 0; v < V; ++v) {
            const float x = h[size_t(r) * ld + v];
            if (std::isnan(x)) continue;
            if (bi < 0 || x > bv) {
                bv = x;
                bi = int32_t(v);
            }
        }
        const int32_t eid = off + (bi < 0 ? 0 : bi);
        for (int pass = 0; pass < 2; ++pass) {
            const int32_t gid = pass == 0 ? idf.p[r] : idb.p[r];
            const float   gv  = pass == 0 ? vf.p[r] : vb.p[r];
            const bool    vok = bi < 0 ? std::isnan(gv) : fbits(gv) == fbits(bv);
            if (gid != eid || !vok) {
                ++bad;
                std::printf("    row %u pass %d: id %d (want %d) val %g (want %g)\n", r, pass, gid, eid, double(gv),
                            double(bv));
            }
        }
    }
    report(bad == 0u && idf.p[1] == off + 37 && idf.p[3] == off && idf.p[4] == off + 3 && idf.p[5] == off &&
               idf.p[7] == off,
           "argmax F32 / BF16, ld > vocab, offset 101024: ties -> lowest id, NaN ignored, all-NaN -> (offset, NaN), "
           "-0 / +0 tie -> lowest id with its value, all -inf -> id 0");
}

// =====================================================================================================================
// NVFP4 GEMV
// =====================================================================================================================
void test_gemv_case(uint32_t N, uint32_t K) {
    const uint32_t RM = kMgMaxRows, ldo = N + 5u;
    const float    s2 = 0.0123f;
    DBuf<uint8_t>  w(size_t(N) * K / 2u), sb(size_t(N) * K / 16u);
    fill_fp4(w.p, sb.p, N, K);
    DBuf<uint16_t> x(size_t(RM) * K);
    fill_bf16(x.p, x.n, 1.0);
    const MgNvfp4Weight W{w.p, sb.p, s2, N, K};
    DBuf<float>         o1(size_t(RM) * N), oR(size_t(RM) * ldo);
    DBuf<uint16_t>      oB(size_t(RM) * N);
    bool                ok = true;
    for (uint32_t r = 0; r < RM && ok; ++r)
        ok = st_ok(mg_nvfp4_gemv_exact(g_s, x.p + size_t(r) * K, W, o1.p + size_t(r) * N, DType::F32, 1), "gemv 1-row");
    if (!ok || !sync_ok("gemv 1-row")) return;
    Tally t;
    for (uint32_t r = 0; r < RM; ++r) {
        for (uint32_t n = 0; n < N; ++n) {
            double s = 0.0, sa = 0.0;
            for (uint32_t k = 0; k < K; ++k) {
                const double term = double(bf2f(x.p[size_t(r) * K + k])) * double(wval(w.p, sb.p, K, n, k));
                s += term;
                sa += std::fabs(term);
            }
            t.add(o1.p[size_t(r) * N + n], s * double(s2), 1e-30 + sa * double(s2) * double(K) * 1.2e-7, 1e-7);
        }
    }
    uint64_t       row_bad = 0, gap_bad = 0, bf_bad = 0;
    const uint32_t Rs[]    = {1u, 2u, 3u, 4u, 5u, 8u, 9u, 16u};
    for (const uint32_t R : Rs) {
        std::memset(oR.p, 0xFF, oR.bytes());
        std::memset(oB.p, 0, oB.bytes());
        if (!st_ok(mg_nvfp4_gemv_exact(g_s, x.p, W, oR.p, DType::F32, R, ldo), "gemv F32") ||
            !st_ok(mg_nvfp4_gemv_exact(g_s, x.p, W, oB.p, DType::BF16, R), "gemv BF16") || !sync_ok("gemv R"))
            return;
        for (uint32_t r = 0; r < RM; ++r) {
            for (uint32_t c = 0; c < ldo; ++c) {
                const uint32_t got = fbits(oR.p[size_t(r) * ldo + c]);
                if (r < R && c < N) row_bad += got != fbits(o1.p[size_t(r) * N + c]);
                else gap_bad += got != 0xFFFFFFFFu;
            }
            if (r < R)
                for (uint32_t c = 0; c < N; ++c) bf_bad += oB.p[size_t(r) * N + c] != f2bf(o1.p[size_t(r) * N + c]);
        }
    }
    report(t.bad == 0u, "gemv N %u K %u (%s path) vs FP64: %" PRIu64 "/%" PRIu64 " bad, worst %.3g", N, K,
           K % 32u == 0u ? "uint4" : "scalar", t.bad, t.n, t.worst);
    report(row_bad == 0u && gap_bad == 0u && bf_bad == 0u,
           "gemv N %u K %u: R in {1,2,3,4,5,8,9,16} == 1-row bitwise (F32 ldo %u, BF16 == bf16(F32)), ldo gap and rows "
           ">= R untouched (%" PRIu64 " / %" PRIu64 " / %" PRIu64 " bad)",
           N, K, ldo, row_bad, gap_bad, bf_bad);
}

// =====================================================================================================================
// W4A16 warp-MMA GEMV (mg_mma.cu)
// =====================================================================================================================
// fill_fp4 plus the extreme codes (+-6, +-0) and block scales (448, -448, 2^-9, -2^-9, +-0, 2^-6, 1, negatives).
void fill_fp4_edge(uint8_t* w, uint8_t* sb, uint32_t N, uint32_t K) {
    fill_fp4(w, sb, N, K);
    static const uint8_t kW[] = {0x77u, 0xFFu, 0x88u, 0x00u, 0x7Fu, 0xF7u};
    static const uint8_t kS[] = {0x7Eu, 0xFEu, 0x01u, 0x81u, 0x00u, 0x80u, 0x08u, 0x38u};
    for (size_t i = 0; i < size_t(N) * K / 2u; i += 1u + g_rng.below(61)) w[i] = kW[g_rng.below(6)];
    for (size_t i = 0; i < size_t(N) * K / 16u; ++i) {
        if (g_rng.below(8) == 0u) sb[i] = kS[g_rng.below(8)];
        else if (g_rng.below(4) == 0u) sb[i] = uint8_t(sb[i] | 0x80u);
    }
}

// FP64 reference of one output (no scalar scale): returns sum, *abs_sum = sum of |terms|.
double w4_ref(const uint16_t* xrow, const uint8_t* w, const uint8_t* sb, uint32_t K, uint32_t n, double* abs_sum) {
    double s = 0.0, sa = 0.0;
    for (uint32_t k = 0; k < K; ++k) {
        const double term = double(bf2f(xrow[k])) * double(wval(w, sb, K, n, k));
        s += term;
        sa += std::fabs(term);
    }
    *abs_sum = sa;
    return s;
}

// N / K cover every tile config (BN 8 / 16 / 32 / 64 => N < 768 / < 3072 / < 12288 / >= 12288), K tails
// (K % 128 != 0) and N % 8 != 0. x has ldx = K + 8 with NaN padding columns (must never be read); out has ldo = N + 17.
void test_w4a16_case(uint32_t N, uint32_t K) {
    constexpr uint32_t RM  = kMgMaxRows;
    const uint32_t     ldx = K + 8u, ldo = N + 17u;
    const float        s2  = 0.0123f;
    DBuf<uint8_t>      w(size_t(N) * K / 2u), sb(size_t(N) * K / 16u);
    fill_fp4_edge(w.p, sb.p, N, K);
    DBuf<uint16_t> x(size_t(RM) * ldx);
    fill_bf16(x.p, x.n, 1.0);
    for (uint32_t r = 0; r < RM; ++r)
        for (uint32_t c = K; c < ldx; ++c) x.p[size_t(r) * ldx + c] = 0x7FC0u;
    const MgNvfp4Weight W{w.p, sb.p, s2, N, K};
    DBuf<float>         o1(size_t(RM) * N), oF(size_t(RM) * ldo);
    DBuf<uint16_t>      oB(size_t(RM) * ldo);
    bool                ok = true;
    for (uint32_t r = 0; r < RM && ok; ++r)
        ok = st_ok(mg_nvfp4_w4a16_r16_mma(g_s, x.p + size_t(r) * ldx, W, o1.p + size_t(r) * N, DType::F32, 1),
                   "w4a16 1-row");
    if (!ok || !sync_ok("w4a16 1-row")) return;
    Tally          t;
    const uint32_t cstep = N > 1024u ? 13u : 1u;  // FP64 on a column sample for the big shapes (+ the last 8)
    for (uint32_t r = 0; r < RM; ++r) {
        for (uint32_t n = 0; n < N; ++n) {
            if (n % cstep != 0u && n + 8u < N) continue;
            double       sa  = 0.0;
            const double ref = w4_ref(x.p + size_t(r) * ldx, w.p, sb.p, K, n, &sa);
            t.add(o1.p[size_t(r) * N + n], ref * double(s2), 1e-30 + sa * double(s2) * double(K) * 1.2e-7, 1e-6);
        }
    }
    uint64_t       row_bad = 0, gap_bad = 0, bf_bad = 0;
    const uint32_t Rs[]    = {1u, 2u, 4u, 7u, 8u, 15u, 16u};
    for (const uint32_t R : Rs) {
        std::memset(oF.p, 0xFF, oF.bytes());
        std::memset(oB.p, 0xFF, oB.bytes());
        if (!st_ok(mg_nvfp4_w4a16_r16_mma(g_s, x.p, W, oF.p, DType::F32, R, ldo, ldx), "w4a16 F32") ||
            !st_ok(mg_nvfp4_w4a16_r16_mma(g_s, x.p, W, oB.p, DType::BF16, R, ldo, ldx), "w4a16 BF16") ||
            !sync_ok("w4a16 R"))
            return;
        for (uint32_t r = 0; r < RM; ++r) {
            for (uint32_t c = 0; c < ldo; ++c) {
                const size_t   i  = size_t(r) * ldo + c;
                const uint32_t gf = fbits(oF.p[i]);
                if (r < R && c < N) {
                    row_bad += gf != fbits(o1.p[size_t(r) * N + c]);
                    bf_bad += oB.p[i] != f2bf(o1.p[size_t(r) * N + c]);
                } else {
                    gap_bad += (gf != 0xFFFFFFFFu) + (oB.p[i] != 0xFFFFu);
                }
            }
        }
    }
    const char* cfg = N >= 12288u ? "BN64" : (N >= 3072u ? "BN32/2K" : (N >= 768u ? "BN16/4K" : "BN8/8K"));
    report(t.bad == 0u, "w4a16 N %u K %u (%s) vs FP64: %" PRIu64 "/%" PRIu64 " bad, worst %.3g", N, K, cfg, t.bad, t.n,
           t.worst);
    report(row_bad == 0u && gap_bad == 0u && bf_bad == 0u,
           "w4a16 N %u K %u: R in {1,2,4,7,8,15,16} rows == 1-row bitwise (F32 ldo %u ldx %u, BF16 == bf16(F32)), "
           "NaN ldx padding never read, ldo gap and rows >= R untouched (%" PRIu64 " / %" PRIu64 " / %" PRIu64 " bad)",
           N, K, ldo, ldx, row_bad, gap_bad, bf_bad);
}

// R > 16 is processed in 16-row chunks: rows 16.. of a 37-row call == 1-row calls (and the chunk seams are clean).
void test_w4a16_many_rows() {
    const uint32_t N = 72, K = 320, T = 37;
    DBuf<uint8_t>  w(size_t(N) * K / 2u), sb(size_t(N) * K / 16u);
    fill_fp4_edge(w.p, sb.p, N, K);
    DBuf<uint16_t> x(size_t(T) * K);
    fill_bf16(x.p, x.n, 2.0);
    const MgNvfp4Weight W{w.p, sb.p, 0.5f, N, K};
    DBuf<float>         oT(size_t(T) * N), o1(size_t(T) * N);
    bool                ok = st_ok(mg_nvfp4_w4a16_r16_mma(g_s, x.p, W, oT.p, DType::F32, T), "w4a16 37 rows");
    for (uint32_t r = 0; r < T && ok; ++r)
        ok = st_ok(mg_nvfp4_w4a16_r16_mma(g_s, x.p + size_t(r) * K, W, o1.p + size_t(r) * N, DType::F32, 1), "w4a16 1");
    if (!ok || !sync_ok("w4a16 37 rows")) return;
    report(std::memcmp(oT.p, o1.p, oT.bytes()) == 0, "w4a16 rows 37 (16 + 16 + 5 chunks) == 37 1-row calls bitwise");
}

// A NaN block scale (0x7F) poisons exactly its output column; every other column keeps its bits.
void test_w4a16_nan_scale() {
    const uint32_t N = 24, K = 64, R = 5;
    DBuf<uint8_t>  w(size_t(N) * K / 2u), sb(size_t(N) * K / 16u);
    fill_fp4(w.p, sb.p, N, K);
    DBuf<uint16_t> x(size_t(R) * K);
    fill_bf16(x.p, x.n, 1.0);
    const MgNvfp4Weight W{w.p, sb.p, 1.0f, N, K};
    DBuf<float>         a(size_t(R) * N), b(size_t(R) * N);
    if (!st_ok(mg_nvfp4_w4a16_r16_mma(g_s, x.p, W, a.p, DType::F32, R), "w4a16 nan base") || !sync_ok("nan base"))
        return;
    sb.p[size_t(3) * (K / 16u) + 2u] = 0x7Fu;
    if (!st_ok(mg_nvfp4_w4a16_r16_mma(g_s, x.p, W, b.p, DType::F32, R), "w4a16 nan") || !sync_ok("nan")) return;
    uint64_t bad = 0;
    for (uint32_t r = 0; r < R; ++r) {
        for (uint32_t n = 0; n < N; ++n) {
            const size_t i = size_t(r) * N + n;
            bad += n == 3u ? !std::isnan(b.p[i]) : fbits(a.p[i]) != fbits(b.p[i]);
        }
    }
    report(bad == 0u, "w4a16 NaN E4M3 block scale (0x7F) -> NaN column, other columns bitwise unchanged (%" PRIu64
                      " bad)", bad);
}

void test_w4a16_guards() {
    DBuf<uint16_t>      buf(size_t(64) * 1024);
    DBuf<uint8_t>       wb(8192);
    const MgNvfp4Weight W{wb.p, wb.p, 1.0f, 16, 128};
    const MgNvfp4Weight W272{wb.p, wb.p, 1.0f, 16, 272};
    const Status s0 = mg_nvfp4_w4a16_r16_mma(g_s, nullptr, W, nullptr, DType::F32, 0);
    const Status s1 = mg_nvfp4_w4a16_r16_mma(g_s, buf.p, W272, buf.p + 32768, DType::F32, 1);
    const Status s2 = mg_nvfp4_w4a16_r16_mma(g_s, buf.p + 1, W, buf.p + 32768, DType::F32, 1);
    const Status s3 = mg_nvfp4_w4a16_r16_mma(g_s, buf.p, W, buf.p + 32768, DType::F32, 2, 0, 64);
    const Status s4 = mg_nvfp4_w4a16_r16_mma(g_s, buf.p, W, buf.p + 32768, DType::I32, 1);
    const Status s5 = mg_nvfp4_w4a16_r16_mma(g_s, buf.p, W, buf.p + 32768, DType::F32, 2, 0, 132);
    const Status s6 = mg_nvfp4_w4a16_r16_mma(g_s, buf.p, W, buf.p + 64, DType::F32, 1);
    const Status s7 = mg_nvfp4_w4a16_r16_mma(g_s, nullptr, W, buf.p + 32768, DType::F32, 1);
    const Status s8 = mg_nvfp4_w4a16_r16_mma(g_s, buf.p, W, buf.p + 32768, DType::F32, 2, 8);
    report(s0.ok() && s1.code == ErrorCode::Unsupported && s2.code == ErrorCode::Unsupported &&
               s3.code == ErrorCode::InvalidArgument && s4.code == ErrorCode::Unsupported &&
               s5.code == ErrorCode::Unsupported && s6.code == ErrorCode::InvalidArgument &&
               s7.code == ErrorCode::InvalidArgument && s8.code == ErrorCode::InvalidArgument && sync_ok("w4a16 guards"),
           "w4a16 guards: rows 0 no-op, K %% 32 != 0 / misaligned x / ldx %% 8 != 0 / I32 out -> Unsupported, ldx < K / "
           "out aliasing x / null x / ldo < N -> InvalidArgument");
    report(!mg_nvfp4_w4a16_r16_mma_eligible(buf.p, W272) && !mg_nvfp4_w4a16_r16_mma_eligible(buf.p + 4, W) &&
               mg_nvfp4_w4a16_r16_mma_eligible(buf.p + 8, W) && !mg_nvfp4_w4a16_r16_mma_eligible(buf.p, W, 132) &&
               mg_nvfp4_w4a16_r16_mma_eligible(buf.p, W, 136) && !mg_nvfp4_w4a16_r16_mma_eligible(buf.p, W, 120),
           "mg_nvfp4_w4a16_r16_mma_eligible: K %% 32, 16-byte x, ldx %% 8");

    // Dispatcher: K % 32 == 16 falls back to the exact GEMV (bitwise); use_mma == false is the exact GEMV; use_mma ==
    // true on an eligible shape is the MMA kernel (bitwise).
    const uint32_t N = 40, R = 3;
    for (const uint32_t K : {272u, 256u}) {
        DBuf<uint8_t> w(size_t(N) * K / 2u), sb(size_t(N) * K / 16u);
        fill_fp4(w.p, sb.p, N, K);
        DBuf<uint16_t> x(size_t(R) * K);
        fill_bf16(x.p, x.n, 1.0);
        const MgNvfp4Weight Wk{w.p, sb.p, 0.25f, N, K};
        DBuf<float>         d1(size_t(R) * N), d0(size_t(R) * N), ex(size_t(R) * N), mm(size_t(R) * N);
        if (!st_ok(mg_nvfp4_gemv_or_mma(g_s, x.p, Wk, d1.p, DType::F32, R, true), "dispatch mma") ||
            !st_ok(mg_nvfp4_gemv_or_mma(g_s, x.p, Wk, d0.p, DType::F32, R, false), "dispatch exact") ||
            !st_ok(mg_nvfp4_gemv_exact(g_s, x.p, Wk, ex.p, DType::F32, R), "exact") || !sync_ok("dispatch"))
            return;
        bool mma_ok = true;
        if (K % 32u == 0u) {
            mma_ok = st_ok(mg_nvfp4_w4a16_r16_mma(g_s, x.p, Wk, mm.p, DType::F32, R), "mma") && sync_ok("mma");
        }
        const bool same_exact = std::memcmp(d0.p, ex.p, ex.bytes()) == 0;
        const bool same_on    = std::memcmp(d1.p, K % 32u == 0u ? mm.p : ex.p, ex.bytes()) == 0;
        report(mma_ok && same_exact && same_on, "mg_nvfp4_gemv_or_mma K %u: use_mma -> %s (bitwise), !use_mma -> exact",
               K, K % 32u == 0u ? "W4A16 MMA" : "exact fallback");
    }
}

// Micro-benchmark (informational; never fails unless a launch fails): effective bytes = packed FP4 + E4M3 scales +
// x (R x K BF16) + out (R x N F32). One 202048 x 6656 weight allocation (~760 MB) reused for every N.
void bench_w4a16() {
    section("micro-benchmark: mg_nvfp4_w4a16_r16_mma vs mg_nvfp4_gemv_exact (F32 out)");
    const uint32_t K = kMgHiddenSize, Nmax = kMgVocabSize;
    const size_t   wbytes = size_t(Nmax) * K / 2u, sbytes = size_t(Nmax) * K / 16u;
    uint8_t*       w      = nullptr;
    uint8_t*       sb     = nullptr;
    uint16_t*      x      = nullptr;
    float*         out    = nullptr;
    cudaEvent_t    e0 = nullptr, e1 = nullptr;
    const bool     have = cudaMalloc(reinterpret_cast<void**>(&w), wbytes) == cudaSuccess &&
                      cudaMalloc(reinterpret_cast<void**>(&sb), sbytes) == cudaSuccess &&
                      cudaMalloc(reinterpret_cast<void**>(&x), size_t(kMgMaxRows) * K * 2u) == cudaSuccess &&
                      cudaMalloc(reinterpret_cast<void**>(&out), size_t(kMgMaxRows) * Nmax * 4u) == cudaSuccess &&
                      cudaEventCreate(&e0) == cudaSuccess && cudaEventCreate(&e1) == cudaSuccess;
    bool ok = have;
    if (!have) std::printf("  SKIP: could not allocate the ~770 MB benchmark buffers\n");
    if (ok) {
        std::vector<uint16_t> hx(size_t(kMgMaxRows) * K);
        fill_vec(hx, 1.0);
        ok = cudaMemsetAsync(w, 0x5A, wbytes, g_s) == cudaSuccess && cudaMemsetAsync(sb, 0x38, sbytes, g_s) == cudaSuccess &&
             cudaMemcpyAsync(x, hx.data(), hx.size() * 2u, cudaMemcpyHostToDevice, g_s) == cudaSuccess &&
             cudaStreamSynchronize(g_s) == cudaSuccess;
    }
    const uint32_t Ns[] = {kMgHiddenSize, kMgInterSize, kMgVocabSize};
    const uint32_t Rs[] = {1u, 4u, 8u, 16u};
    for (const uint32_t N : Ns) {
        const MgNvfp4Weight W{w, sb, 1.0f, N, K};
        const int           iters = N >= 100000u ? 10 : 50;
        for (const uint32_t R : Rs) {
            if (!ok) break;
            float ms[2] = {0.0f, 0.0f};
            for (int mode = 0; mode < 2 && ok; ++mode) {
                auto run = [&]() {
                    return mode == 0 ? mg_nvfp4_w4a16_r16_mma(g_s, x, W, out, DType::F32, R)
                                     : mg_nvfp4_gemv_exact(g_s, x, W, out, DType::F32, R);
                };
                for (int i = 0; i < 2 && ok; ++i) ok = run().ok();
                ok = ok && cudaEventRecord(e0, g_s) == cudaSuccess;
                for (int i = 0; i < iters && ok; ++i) ok = run().ok();
                ok = ok && cudaEventRecord(e1, g_s) == cudaSuccess && cudaEventSynchronize(e1) == cudaSuccess &&
                     cudaEventElapsedTime(&ms[mode], e0, e1) == cudaSuccess;
                ms[mode] /= float(iters);
            }
            if (!ok) break;
            const double bytes = double(N) * K / 2.0 + double(N) * K / 16.0 + double(R) * K * 2.0 + double(R) * N * 4.0;
            std::printf("  N %6u K %u R %2u: w4a16 mma %8.4f ms (%6.1f GB/s) | exact gemv %8.4f ms (%6.1f GB/s) | "
                        "speedup %5.2fx\n",
                        N, K, R, double(ms[0]), bytes / (double(ms[0]) * 1e6), double(ms[1]),
                        bytes / (double(ms[1]) * 1e6), double(ms[1]) / double(ms[0]));
        }
    }
    if (e0 != nullptr) (void)cudaEventDestroy(e0);
    if (e1 != nullptr) (void)cudaEventDestroy(e1);
    if (out != nullptr) (void)cudaFree(out);
    if (x != nullptr) (void)cudaFree(x);
    if (sb != nullptr) (void)cudaFree(sb);
    if (w != nullptr) (void)cudaFree(w);
    (void)cudaGetLastError();
    if (have) report(ok, "w4a16 micro-benchmark ran (N {6656, 19968, 202048} x K 6656 x R {1, 4, 8, 16})");
}

// =====================================================================================================================
// Prefill (mg_mma.cu)
// =====================================================================================================================
void test_gemm_prefill(cublasLtHandle_t lt) {
    section("mg_nvfp4_gemm_prefill (dequant + cuBLASLt)");
    const uint32_t N = 100, K = 256, T = 37, ldo = 104, tile_rows = 32;
    const float    s2 = 0.0123f;
    DBuf<uint8_t>  w(size_t(N) * K / 2u), sb(size_t(N) * K / 16u), ws(4u << 20);
    fill_fp4(w.p, sb.p, N, K);
    DBuf<uint16_t> x(size_t(T) * K), scr(size_t(tile_rows) * K), oB(size_t(T) * N);
    DBuf<float>    oF(size_t(T) * ldo);
    fill_bf16(x.p, x.n, 1.0);
    std::memset(oF.p, 0xFF, oF.bytes());
    const MgNvfp4Weight W{w.p, sb.p, s2, N, K};
    const uint64_t      sbytes = mg_nvfp4_gemm_prefill_scratch_bytes(tile_rows, K);
    if (!st_ok(mg_nvfp4_gemm_prefill(g_s, lt, x.p, W, oF.p, DType::F32, T, scr.p, sbytes, ws.p, ws.n, ldo), "gemm F32") ||
        !st_ok(mg_nvfp4_gemm_prefill(g_s, lt, x.p, W, oB.p, DType::BF16, T, scr.p, sbytes, ws.p, ws.n), "gemm BF16") ||
        !sync_ok("gemm"))
        return;
    Tally    tf, tb;
    uint64_t gap_bad = 0;
    for (uint32_t r = 0; r < T; ++r) {
        for (uint32_t n = 0; n < N; ++n) {
            double s = 0.0, sa = 0.0;
            for (uint32_t k = 0; k < K; ++k) {
                const double term = double(bf2f(x.p[size_t(r) * K + k])) * double(wval(w.p, sb.p, K, n, k));
                s += term;
                sa += std::fabs(term);
            }
            const double ref = s * double(s2), tol = 1e-30 + sa * double(s2) * double(K) * 1.2e-7;
            tf.add(oF.p[size_t(r) * ldo + n], ref, tol, 1e-6);
            tb.add(bf2f(oB.p[size_t(r) * N + n]), ref, tol, 1.0 / 128.0);
        }
        for (uint32_t c = N; c < ldo; ++c) gap_bad += fbits(oF.p[size_t(r) * ldo + c]) != 0xFFFFFFFFu;
    }
    report(tf.bad == 0u && tb.bad == 0u && gap_bad == 0u,
           "N %u K %u T %u, scratch %u rows => 4 N tiles: F32 (ldo %u) / BF16 vs FP64 (%" PRIu64 " / %" PRIu64
           " bad, worst %.3g / %.3g), ldo gap untouched",
           N, K, T, tile_rows, ldo, tf.bad, tb.bad, tf.worst, tb.worst);
    const Status g = mg_nvfp4_gemm_prefill(g_s, lt, x.p, W, oF.p, DType::F32, T, scr.p,
                                           mg_nvfp4_gemm_prefill_scratch_bytes(8, K), ws.p, ws.n, ldo);
    report(g.code == ErrorCode::InvalidArgument, "scratch holding 8 < 16 rows -> InvalidArgument");
}

void test_prefill_swa(uint32_t qh, uint32_t kvh, uint32_t hist, uint32_t T, uint32_t win) {
    const uint32_t W = kvh * kMgHeadDim, QW = qh * kMgHeadDim, cap = kMgSwaRingCap, G = qh / kvh;
    std::vector<uint16_t> Kall(size_t(hist + T) * W), Vall(size_t(hist + T) * W);
    fill_vec(Kall, 1.0);
    fill_vec(Vall, 1.0);
    DBuf<uint16_t> kr(size_t(cap) * W), vr(size_t(cap) * W), kc(size_t(T) * W), vc(size_t(T) * W), q(size_t(T) * QW),
        out(size_t(T) * QW);
    fill_bf16(kr.p, kr.n, 40.0);
    fill_bf16(vr.p, vr.n, 1000.0);
    for (uint32_t p = hist > cap ? hist - cap : 0u; p < hist; ++p) {
        std::memcpy(kr.p + size_t(p % cap) * W, &Kall[size_t(p) * W], W * 2u);
        std::memcpy(vr.p + size_t(p % cap) * W, &Vall[size_t(p) * W], W * 2u);
    }
    std::memcpy(kc.p, &Kall[size_t(hist) * W], kc.bytes());
    std::memcpy(vc.p, &Vall[size_t(hist) * W], vc.bytes());
    fill_bf16(q.p, q.n, 1.0);
    if (!st_ok(mg_prefill_swa_attn(g_s, q.p, kc.p, vc.p, kr.p, vr.p, out.p, T, int32_t(hist), qh, kvh, kMgHeadDim, cap,
                                   win),
               "prefill swa") ||
        !sync_ok("prefill swa"))
        return;
    Tally               t;
    std::vector<double> ref(kMgHeadDim);
    const uint32_t      heads[3] = {0u, 1u, qh - 1u};
    for (uint32_t r = 0; r < T; ++r) {
        const int64_t qp = int64_t(hist) + r;
        const int64_t lo = std::max<int64_t>({qp + 1 - int64_t(win), int64_t(hist) - int64_t(cap), 0});
        for (const uint32_t h : heads) {
            const uint32_t                g = h / G;
            std::vector<const uint16_t*> kp, vp;
            for (int64_t p = lo; p <= qp; ++p) {
                kp.push_back(&Kall[size_t(p) * W + size_t(g) * kMgHeadDim]);
                vp.push_back(&Vall[size_t(p) * W + size_t(g) * kMgHeadDim]);
            }
            attn_ref(q.p + size_t(r) * QW + size_t(h) * kMgHeadDim, kp, vp, double(kMgSoftmaxScale), ref.data());
            for (uint32_t d = 0; d < kMgHeadDim; ++d)
                t.add(bf2f(out.p[size_t(r) * QW + size_t(h) * kMgHeadDim + d]), ref[d], 2e-2, 2e-2);
        }
    }
    report(t.bad == 0u, "prefill swa %u/%u heads hist %u T %u window %u vs FP64: %" PRIu64 "/%" PRIu64
                        " bad, worst %.3g",
           qh, kvh, hist, T, win, t.bad, t.n, t.worst);
}

void test_prefill_full(uint32_t qh, uint32_t kvh, uint32_t pt, uint32_t pos0, uint32_t T, int32_t mask_blk) {
    const uint32_t W = kvh * kMgHeadDim, QW = qh * kMgHeadDim, G = qh / kvh, L = pos0 + T;
    Pool           pool(pt, L, W, mask_blk);
    DBuf<uint16_t> kin(size_t(L) * W), vin(size_t(L) * W), q(size_t(T) * QW), out(size_t(T) * QW);
    fill_bf16(kin.p, kin.n, 1.0);
    fill_bf16(vin.p, vin.n, 1.0);
    fill_bf16(q.p, q.n, 1.0);
    const MgPagedKv kv = pool.view();
    if (!st_ok(mg_paged_kv_write_exact(g_s, kin.p, vin.p, kv, L, kvh, kMgHeadDim, nullptr, 0), "prefill paged write") ||
        !st_ok(mg_prefill_full_attn(g_s, q.p, kv, out.p, T, int32_t(pos0), qh, kvh, kMgHeadDim), "prefill full") ||
        !sync_ok("prefill full"))
        return;
    Tally               t;
    std::vector<double> ref(kMgHeadDim);
    const uint32_t      heads[3] = {0u, 1u, qh - 1u};
    for (uint32_t r = 0; r < T; ++r) {
        for (const uint32_t h : heads) {
            const uint32_t                g = h / G;
            std::vector<const uint16_t*> kp, vp;
            for (uint32_t p = 0; p <= pos0 + r; ++p) {
                if (pool.masked(p)) continue;
                kp.push_back(kin.p + size_t(p) * W + size_t(g) * kMgHeadDim);
                vp.push_back(vin.p + size_t(p) * W + size_t(g) * kMgHeadDim);
            }
            attn_ref(q.p + size_t(r) * QW + size_t(h) * kMgHeadDim, kp, vp, double(kMgSoftmaxScale), ref.data());
            for (uint32_t d = 0; d < kMgHeadDim; ++d)
                t.add(bf2f(out.p[size_t(r) * QW + size_t(h) * kMgHeadDim + d]), ref[d], 2e-2, 2e-2);
        }
    }
    report(t.bad == 0u, "prefill full %u/%u heads page_tokens %u pos0 %u T %u masked block %d vs FP64: %" PRIu64
                        "/%" PRIu64 " bad, worst %.3g",
           qh, kvh, pt, pos0, T, mask_blk, t.bad, t.n, t.worst);
}

// =====================================================================================================================
// Guards + resource audit
// =====================================================================================================================
void test_guards() {
    section("argument guards");
    DBuf<uint16_t>      buf(size_t(64) * 1024);
    DBuf<uint8_t>       wb(4096);
    const MgNvfp4Weight W{wb.p, wb.p, 1.0f, 16, 128};
    const Status s0 = mg_nvfp4_gemv_exact(g_s, buf.p, W, buf.p + 32768, DType::F32, 17);
    const Status s1 = mg_nvfp4_gemv_exact(g_s, nullptr, W, nullptr, DType::F32, 0);
    const Status s2 = mg_swa_attn_exact(g_s, buf.p, buf.p, buf.p, buf.p, buf.p, buf.p, nullptr, 0, 1, 32, 2, 64, 2048,
                                        2048, nullptr, 0);
    const Status s3 = mg_swa_attn_exact(g_s, buf.p, buf.p, buf.p, buf.p, buf.p, buf.p, nullptr, 0, 1, 32, 2, 128, 1024,
                                        2048, nullptr, 0);
    MgPagedKv kv{};
    kv.k_pool = kv.v_pool = buf.p;
    kv.block_table        = reinterpret_cast<const int32_t*>(buf.p);
    kv.page_tokens = kv.num_pages = kv.max_blocks = 1;
    kv.kv_dtype                                   = KVDtype::FP4_E2M1_G16;
    const Status s4 = mg_full_attn_exact(g_s, buf.p, kv, buf.p, nullptr, 0, 1, 32, 2, 128, nullptr, 0);
    const Status s5 = mg_paged_kv_write_exact(g_s, buf.p, buf.p, kv, 1, 2, 128, nullptr, 0);
    const Status s6 = mg_prefill_full_attn(g_s, buf.p, kv, buf.p, 1, 0, 32, 2, 128);
    const Status s7 = mg_swa_attn_exact(g_s, buf.p, buf.p, buf.p, buf.p, buf.p, buf.p, nullptr, 0, 17, 32, 2, 128, 2048,
                                        2048, nullptr, 0);
    const Status s8 = mg_nvfp4_gemv_exact(g_s, buf.p, W, buf.p + 32768, DType::I32, 1);
    report(s0.code == ErrorCode::InvalidArgument && s1.ok() && s2.code == ErrorCode::Unsupported &&
               s3.code == ErrorCode::InvalidArgument && s4.code == ErrorCode::Unsupported &&
               s5.code == ErrorCode::Unsupported && s6.code == ErrorCode::Unsupported &&
               s7.code == ErrorCode::InvalidArgument && s8.code == ErrorCode::Unsupported && sync_ok("guards"),
           "gemv rows 17, rows 0 no-op, head_dim 64, ring_cap < window, FP4 KV (attn / write / prefill), swa rows 17, "
           "gemv out I32");
}

void test_attrs() {
    section("kernel resource audit");
    uint32_t     lb = 0, regs = 0, nk = 0;
    const Status st = mg_kernel_attrs_for_test(&lb, &regs, &nk);
    // 26 mg_exact.cu + 3 prefill + 4 mg_nvfp4_w4a16_mma_kernel<kWN, kWK> instantiations (8x1, 4x2, 2x4, 1x8).
    report(st.ok() && lb == 0u && nk == 33u, "mg_kernel_attrs_for_test: %u kernels (want 33), max localSizeBytes %u "
                                             "(want 0), max regs %u%s%s",
           nk, lb, regs, st.ok() ? "" : " -- ", st.ok() ? "" : st.message.c_str());
}

} // namespace

int main() {
    std::printf("=== stator Muse-Glimmer kernels (tests/muse_glimmer/test_mg_kernels) ===\n");
    test_cpu_helpers();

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

    test_embed();
    test_norms();
    test_res_add();
    test_qk_rope();
    test_qk_rope_rows_property();

    section("SWA ring + decode / verify attention");
    test_swa_case(32, 2, 5, 16);
    test_swa_case(32, 2, 2500, 16);
    test_swa_case(32, 2, 4100, 7);
    test_swa_case(16, 1, 4100, 16);
    test_swa_case(16, 1, 2047, 1);
    test_swa_big_commit();

    section("paged KV + full attention");
    test_paged_case(32, 2, 16, 700, 16, 2);
    test_paged_case(16, 1, 64, 700, 9, -1);
    test_paged_case(32, 2, 64, 300, 1, 1);

    test_elementwise();
    test_softcap();
    test_argmax();

    section("mg_nvfp4_gemv_exact");
    test_gemv_case(37, 256);
    test_gemv_case(37, 272);
    test_gemv_case(64, kMgHiddenSize);

    section("mg_nvfp4_w4a16_r16_mma (W4A16 warp MMA)");
    test_w4a16_case(128, 256);
    test_w4a16_case(128, kMgHiddenSize);
    test_w4a16_case(256, 256);
    test_w4a16_case(256, 9984);
    test_w4a16_case(37, 96);   // K % 128 == 96 tail, N % 8 != 0
    test_w4a16_case(100, 160);
    test_w4a16_case(1024, kMgHiddenSize);
    test_w4a16_case(kMgHiddenSize, 256);
    test_w4a16_case(kMgHiddenSize, kMgHiddenSize);
    test_w4a16_case(kMgHiddenSize, 9984);
    test_w4a16_case(12296, 256);  // BN 64, partial last tile
    test_w4a16_many_rows();
    test_w4a16_nan_scale();
    test_w4a16_guards();

    cublasLtHandle_t lt = nullptr;
    if (cublasLtCreate(&lt) == CUBLAS_STATUS_SUCCESS) {
        test_gemm_prefill(lt);
        (void)cublasLtDestroy(lt);
    } else {
        report(false, "cublasLtCreate failed");
    }

    section("prefill attention (warp MMA)");
    test_prefill_swa(16, 1, 0, 1, kMgSlidingWindow);
    test_prefill_swa(16, 1, 0, 70, kMgSlidingWindow);
    test_prefill_swa(32, 2, 0, 300, kMgSlidingWindow);
    test_prefill_swa(16, 1, 0, 300, 64);
    test_prefill_swa(16, 1, 2500, 300, kMgSlidingWindow);
    test_prefill_full(16, 1, 16, 0, 130, -1);
    test_prefill_full(32, 2, 16, 200, 70, 3);

    test_guards();
    test_attrs();
    // Wave 12 BM128 split-col fused gate_up_swiglu GPU numerical oracle vs unfused gate_up + glu_quant (sm_120+).
    if (mg_nvfp4_prefill_mxf4_device_ok()) {
        section("Wave 12: BM128 split-col fused gate_up_swiglu oracle");
        for (uint32_t T : {1u, 2u}) {
            const uint32_t M = 130u, N = 256u, K = 256u;
            DBuf<uint16_t> x(size_t(M) * K);
            for (size_t i = 0; i < x.n; ++i) x.p[i] = f2bf(float(g_rng.normal() * 0.6));
            const uint64_t sb = mg_nvfp4_prefill_mxf4_scratch_bytes(M, K, T);
            const uint64_t qb = mg_nvfp4_prefill_mxf4_scratch_bytes(M, N, T);
            DBuf<uint8_t>  scr(sb), q_bm(qb), q_ref(qb);
            MgMxf4Rows     a{}, r_bm{}, r_ref{};
            DBuf<uint8_t>  wg(size_t(N) * K / 2u), sbg(size_t(N) * K / 16u);
            DBuf<uint8_t>  wu(size_t(N) * K / 2u), sbu(size_t(N) * K / 16u);
            for (size_t i = 0; i < wg.n; ++i) {
                wg.p[i] = static_cast<uint8_t>(g_rng.below(256u));
                wu.p[i] = static_cast<uint8_t>(g_rng.below(256u));
            }
            for (size_t i = 0; i < sbg.n; ++i) {
                sbg.p[i] = static_cast<uint8_t>(0x28u + g_rng.below(24u));
                sbu.p[i] = static_cast<uint8_t>(0x28u + g_rng.below(24u));
            }
            const MgNvfp4Weight Wg{wg.p, sbg.p, 0.5f, N, K};
            const MgNvfp4Weight Wu{wu.p, sbu.p, 0.6f, N, K};
            DBuf<uint16_t>      obm(size_t(M) * N), rg(size_t(M) * N), ru(size_t(M) * N);
            const bool          ok =
                mg_nvfp4_prefill_mxf4_quant_rows(g_s, x.p, M, K, T, scr.p, sb, &a).ok() &&
                mg_nvfp4_prefill_mxf4_gate_up_swiglu_bm128(g_s, a, Wg, Wu, obm.p).ok() &&
                mg_nvfp4_prefill_mxf4_quant_rows(g_s, obm.p, M, N, T, q_bm.p, qb, &r_bm).ok() &&
                mg_nvfp4_prefill_mxf4_gemm(g_s, a, Wg, rg.p, DType::BF16).ok() &&
                mg_nvfp4_prefill_mxf4_gemm(g_s, a, Wu, ru.p, DType::BF16).ok() &&
                mg_swiglu_mxf4_quant_rows(g_s, rg.p, ru.p, M, N, T, q_ref.p, qb, &r_ref).ok() &&
                sync_ok("w12 gate_up_bm128 oracle") && r_bm.layout.total == r_ref.layout.total &&
                std::memcmp(q_bm.p, q_ref.p, static_cast<size_t>(r_ref.layout.total)) == 0;
            report(ok, "bm128 gate_up_swiglu + quant T=%u: 0-bit identical to unfused gate_up + glu_quant", T);
        }
    }
    bench_w4a16();

    (void)cudaStreamDestroy(g_s);
    print_summary();
    return g_failures != 0 ? 1 : 0;
}
