// tests/nemochonk/test_nc_kernels.cu — FP64 CPU reference parity & exactness unit suite for all NemoChonk (`nc_*`)
// CUDA kernels (sm_121a).
//
// Exit codes: 0 = all pass, 1 = failure, 77 = SKIP (no CUDA device).

#include "models/nemochonk/kernels/nc_dsa_moe.hpp"
#include "models/nemochonk/kernels/nc_fp8_trunk_mma.hpp"
#include "models/nemochonk/kernels/nc_gemm_lt.hpp"
#include "models/nemochonk/kernels/nc_linear.hpp"
#include "models/nemochonk/kernels/nc_wide_gdp.hpp"

#include "stator/cuda_ctx.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

using namespace stator;
using namespace stator::nemochonk;

namespace {

int g_checks   = 0;
int g_failures = 0;

__attribute__((format(printf, 2, 3))) bool report(bool ok, const char* fmt, ...) {
    ++g_checks;
    if (!ok) ++g_failures;
    std::printf("  [%s] ", ok ? "PASS" : "FAIL");
    va_list ap;
    va_start(ap, fmt);
    std::vprintf(fmt, ap);
    va_end(ap);
    std::printf("\n");
    return ok;
}

#define REQUIRE_OK(expr)                                                                      \
    do {                                                                                      \
        const ::stator::Status _st = (expr);                                                  \
        if (!_st.ok()) {                                                                      \
            report(false, "%s:%d: %s -> %s", __FILE__, __LINE__, #expr, _st.message.c_str()); \
            return;                                                                           \
        }                                                                                     \
    } while (0)

// =====================================================================================================================
// Deterministic PRNG & scalar numerics (FP64 oracles)
// =====================================================================================================================
struct TestRng {
    uint64_t s = 0x4E434B45524E454CULL;
    explicit TestRng(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z          = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z          = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    uint32_t u32() { return static_cast<uint32_t>(next() >> 32); }
    uint32_t below(uint32_t n) { return static_cast<uint32_t>((uint64_t(u32()) * n) >> 32); }
    double   unit() { return double(next() >> 11) * (1.0 / 9007199254740992.0); }
    double   uni(double lo, double hi) { return lo + (hi - lo) * unit(); }
    float    unif(float lo, float hi) { return static_cast<float>(uni(lo, hi)); }
};

inline float bf2f(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16;
    float          f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f2bf(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

inline uint16_t d2bf(double d) { return f2bf(static_cast<float>(d)); }
inline double   bf2d(uint16_t b) { return static_cast<double>(bf2f(b)); }

inline uint32_t f2u(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return u;
}

inline float u2f(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline int bf16_ulp(uint16_t a, uint16_t b) {
    const bool na = (a & 0x7FFFu) > 0x7F80u;
    const bool nb = (b & 0x7FFFu) > 0x7F80u;
    if (na || nb) return (na && nb) ? 0 : (1 << 20);
    auto ord = [](uint16_t v) -> int { return (v & 0x8000u) ? -int(v & 0x7FFFu) : int(v); };
    return std::abs(ord(a) - ord(b));
}

inline double e4m3fn_to_d(uint8_t b) {
    const int s = (b >> 7) & 1;
    const int e = (b >> 3) & 0xF;
    const int m = b & 7;
    if (e == 15 && m == 7) return std::numeric_limits<double>::quiet_NaN();
    const double mag = (e == 0) ? std::ldexp(double(m), -9) : std::ldexp(1.0 + double(m) / 8.0, e - 7);
    return s ? -mag : mag;
}

inline uint8_t f32_to_e4m3fn_host(float f) {
    const uint32_t u    = f2u(f);
    const uint32_t sign = (u >> 24) & 0x80u;
    const uint32_t mag  = u & 0x7FFFFFFFu;
    if (mag > 0x7F800000u) return static_cast<uint8_t>(sign | 0x7Fu);
    if (mag >= 0x43E00000u) return static_cast<uint8_t>(sign | 0x7Eu);
    if (mag <= 0x3A800000u) return static_cast<uint8_t>(sign);
    if (mag < 0x3C800000u) {
        const uint32_t exp   = mag >> 23;
        const uint32_t mant  = (mag & 0x7FFFFFu) | 0x800000u;
        const uint32_t shift = 141u - exp;
        uint32_t       q     = mant >> shift;
        const uint32_t rem   = mant & ((1u << shift) - 1u);
        const uint32_t half  = 1u << (shift - 1u);
        if (rem > half || (rem == half && (q & 1u) != 0u)) ++q;
        return static_cast<uint8_t>(sign | q);
    }
    const uint32_t lsb     = (mag >> 20) & 1u;
    const uint32_t rounded = (mag - (120u << 23)) + 0x7FFFFu + lsb;
    return static_cast<uint8_t>(sign | (rounded >> 20));
}

inline double e2m1_to_d(uint8_t nib) {
    static constexpr double kLut[16] = {
        0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    };
    return kLut[nib & 15u];
}

// Exact CPU reference matching nc_int4_quantize_g32 (IEEE-754 RNE + 32-lane XOR butterfly MSE sum).
void int4_quantize_g32_ref(const std::vector<uint16_t>& w, uint32_t rows, uint32_t cols,
                           std::vector<uint8_t>* out_q, std::vector<uint32_t>* out_meta) {
    const size_t groups = size_t(rows) * (cols / 32u);
    out_q->assign(size_t(rows) * (cols / 2u), 0u);
    out_meta->assign(groups, 0u);
    static constexpr float kClips[7] = {1.00f, 0.96f, 0.92f, 0.88f, 0.84f, 0.80f, 0.76f};
    for (size_t g = 0; g < groups; ++g) {
        float wf[32];
        bool  any_bad  = false;
        bool  all_zero = true;
        for (uint32_t j = 0; j < 32u; ++j) {
            wf[j] = bf2f(w[g * 32u + j]);
            if (!std::isfinite(wf[j])) any_bad = true;
            if (wf[j] != 0.0f) all_zero = false;
        }
        if (any_bad || all_zero) {
            (*out_meta)[g] = 0u;
            continue;
        }
        float lo = 0.0f, hi = 0.0f;
        for (uint32_t j = 0; j < 32u; ++j) {
            lo = std::fmin(lo, wf[j]);
            hi = std::fmax(hi, wf[j]);
        }
        float    best_err   = std::numeric_limits<float>::infinity();
        uint32_t best_sbf16 = 0u;
        uint32_t best_zp    = 0u;
        uint32_t best_q[32]{};
        for (uint32_t ci = 0u; ci < 7u; ++ci) {
            const float    s          = kClips[ci];
            const float    lo_s       = lo * s;
            const float    hi_s       = hi * s;
            const float    raw_scale  = std::fmax((hi_s - lo_s) / 15.0f, 1e-8f);
            const uint32_t scale_bf16 = f2bf(raw_scale);
            const float    scale      = bf2f(static_cast<uint16_t>(scale_bf16));
            const float    zp_f       = std::fmin(std::fmax(std::rintf(-lo_s / scale), 0.0f), 15.0f);
            const int      zp_i       = static_cast<int>(zp_f);
            uint32_t       q_cur[32];
            float          e[32];
            for (uint32_t j = 0; j < 32u; ++j) {
                const float q_f = std::fmin(std::fmax(std::rintf(wf[j] / scale), -16.0f), 16.0f);
                int         q_i = static_cast<int>(q_f) + zp_i;
                if (q_i < 0) q_i = 0;
                if (q_i > 15) q_i = 15;
                q_cur[j]          = static_cast<uint32_t>(q_i);
                const float w_hat = static_cast<float>(q_i - zp_i) * scale;
                const float diff  = w_hat - wf[j];
                e[j]              = diff * diff;
            }
            for (uint32_t m = 16u; m >= 1u; m >>= 1u) {
                float nxt[32];
                for (uint32_t j = 0; j < 32u; ++j) nxt[j] = e[j] + e[j ^ m];
                for (uint32_t j = 0; j < 32u; ++j) e[j] = nxt[j];
            }
            const float err = e[0];
            if (ci == 0u || err < best_err) {
                best_err   = err;
                best_sbf16 = scale_bf16;
                best_zp    = static_cast<uint32_t>(zp_i);
                for (uint32_t j = 0; j < 32u; ++j) best_q[j] = q_cur[j];
            }
        }
        (*out_meta)[g] = best_sbf16 | (best_zp << 16);
        for (uint32_t b = 0; b < 16u; ++b) {
            (*out_q)[g * 16u + b] = static_cast<uint8_t>(best_q[2u * b] | (best_q[2u * b + 1u] << 4));
        }
    }
}

inline double int4_g32_to_d(const std::vector<uint8_t>& q, const std::vector<uint32_t>& meta, uint64_t row,
                            uint64_t col, uint32_t cols) {
    const uint64_t g    = row * (cols / 32u) + (col / 32u);
    const uint32_t m    = meta[size_t(g)];
    const double   sc   = bf2d(static_cast<uint16_t>(m & 0xFFFFu));
    const double   zp   = static_cast<double>((m >> 16) & 0xFu);
    const uint8_t  byte = q[size_t(row * (cols / 2u) + (col / 2u))];
    const uint32_t nib  = ((col & 1u) == 0u) ? (byte & 0xFu) : ((byte >> 4) & 0xFu);
    return (static_cast<double>(nib) - zp) * sc;
}

// Exact CPU reference matching nc_int2_quantize_rows (per-row symmetric 2-bit levels {-3, -1, +1, +3}).
void int2_quantize_rows_ref(const std::vector<uint16_t>& w, uint32_t rows, uint32_t K, std::vector<uint8_t>* out_q,
                            std::vector<float>* out_scale) {
    out_q->assign(size_t(rows) * (K / 4u), 0u);
    out_scale->assign(rows, 0.0f);
    for (uint32_t r = 0u; r < rows; ++r) {
        float amax = 0.0f;
        bool  bad  = false;
        for (uint32_t c = 0u; c < K; ++c) {
            const float v = bf2f(w[size_t(r) * K + c]);
            if (!std::isfinite(v)) bad = true;
            amax = std::fmax(amax, std::fabs(v));
        }
        const bool  ok0   = !bad && (amax > 0.0f) && std::isfinite(amax);
        const float scale = ok0 ? (amax / 3.0f) : 0.0f;
        const bool  ok    = ok0 && (scale > 0.0f) && std::isfinite(scale);
        (*out_scale)[r]   = ok ? scale : 0.0f;
        if (!ok) continue;
        for (uint32_t b = 0u; b < K / 4u; ++b) {
            uint8_t packed = 0u;
            for (uint32_t j = 0u; j < 4u; ++j) {
                const float    v    = bf2f(w[size_t(r) * K + 4u * b + j]) / scale;
                const uint32_t code = (v < -2.0f) ? 0u : ((v < 0.0f) ? 1u : ((v < 2.0f) ? 2u : 3u));
                packed |= static_cast<uint8_t>(code << (2u * j));
            }
            (*out_q)[size_t(r) * (K / 4u) + b] = packed;
        }
    }
}

inline float ue8m0_to_f(uint8_t u8) { return u2f(uint32_t(u8) << 23); }

inline double sigmoid_d(double x) { return 1.0 / (1.0 + std::exp(-x)); }
inline double silu_d(double x) { return x / (1.0 + std::exp(-x)); }
inline double softplus_d(double x) { return (x < 20.0) ? std::log1p(std::exp(x)) : x; }
inline double crelu2_d(double x, double c) {
    const double y = std::max(0.0, c * std::tanh(x / c));
    return y * y;
}

std::vector<uint16_t> rand_bf16(TestRng& rng, size_t n, float lo = -1.5f, float hi = 1.5f) {
    std::vector<uint16_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = f2bf(rng.unif(lo, hi));
    return v;
}

std::vector<float> rand_f32(TestRng& rng, size_t n, float lo = -1.5f, float hi = 1.5f) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = rng.unif(lo, hi);
    return v;
}

// Random OCP MXFP4 matrix [rows, cols] (cols % 32 == 0) + exact FP64 dequantized table.
void rand_mxfp4(TestRng& rng, uint64_t rows, uint64_t cols, std::vector<uint8_t>* packed,
                std::vector<uint8_t>* scales, std::vector<double>* deq, uint8_t exp_lo = 121, uint8_t exp_hi = 127) {
    const uint64_t pcols = cols / 2u;
    const uint64_t scols = cols / 32u;
    packed->resize(size_t(rows * pcols));
    scales->resize(size_t(rows * scols));
    deq->resize(size_t(rows * cols));
    for (uint64_t r = 0; r < rows; ++r) {
        for (uint64_t b = 0; b < scols; ++b) {
            const uint8_t sb           = static_cast<uint8_t>(exp_lo + rng.below(uint32_t(exp_hi - exp_lo + 1u)));
            (*scales)[r * scols + b]   = sb;
            const double s             = static_cast<double>(ue8m0_to_f(sb));
            for (uint64_t j = 0; j < 16u; ++j) {
                const uint8_t lo                         = static_cast<uint8_t>(rng.below(16u));
                const uint8_t hi                         = static_cast<uint8_t>(rng.below(16u));
                (*packed)[r * pcols + b * 16u + j]       = static_cast<uint8_t>(lo | (hi << 4));
                (*deq)[r * cols + b * 32u + 2u * j]      = e2m1_to_d(lo) * s;
                (*deq)[r * cols + b * 32u + 2u * j + 1u] = e2m1_to_d(hi) * s;
            }
        }
    }
}

struct Metrics {
    int    max_ulp   = 0;
    double max_abs   = 0.0;
    double rel_l2    = 0.0;
    size_t bit_diffs = 0;
    size_t nonfinite = 0;
};

Metrics cmp_bf16_vs_d(const std::vector<uint16_t>& got, const std::vector<double>& ref) {
    Metrics m;
    double  err2 = 0.0, ref2 = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const uint16_t rb = d2bf(ref[i]);
        const double   gd = bf2d(got[i]);
        if (!std::isfinite(gd)) ++m.nonfinite;
        m.max_ulp = std::max(m.max_ulp, bf16_ulp(got[i], rb));
        const double e = std::abs(gd - ref[i]);
        m.max_abs = std::max(m.max_abs, e);
        err2 += e * e;
        ref2 += ref[i] * ref[i];
        if (got[i] != rb) ++m.bit_diffs;
    }
    m.rel_l2 = (ref2 > 0.0) ? std::sqrt(err2 / ref2) : std::sqrt(err2);
    return m;
}

Metrics cmp_f32_vs_d(const std::vector<float>& got, const std::vector<double>& ref) {
    Metrics m;
    double  err2 = 0.0, ref2 = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double gd = static_cast<double>(got[i]);
        if (!std::isfinite(gd)) ++m.nonfinite;
        const double e = std::abs(gd - ref[i]);
        m.max_abs = std::max(m.max_abs, e);
        err2 += e * e;
        ref2 += ref[i] * ref[i];
    }
    m.rel_l2 = (ref2 > 0.0) ? std::sqrt(err2 / ref2) : std::sqrt(err2);
    return m;
}

template <class T>
size_t count_bit_diffs(const std::vector<T>& a, const std::vector<T>& b) {
    if (a.size() != b.size()) return std::max(a.size(), b.size());
    size_t d = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::memcmp(&a[i], &b[i], sizeof(T)) != 0) ++d;
    }
    return d;
}

// =====================================================================================================================
// Device buffer RAII helper (256 B aligned device allocations, explicit H2D / D2H)
// =====================================================================================================================
class DevBuf {
public:
    DevBuf() = default;
    Status alloc(CudaDevice& dev, uint64_t bytes) {
        const uint64_t sz = std::max<uint64_t>(bytes, 16u);
        return dev.alloc_device(sz, 256u, &buf_);
    }
    template <class T>
    Status upload(CudaDevice& dev, CudaStream& st, const std::vector<T>& host) {
        const uint64_t bytes = uint64_t(host.size()) * sizeof(T);
        Status         s     = alloc(dev, bytes);
        if (!s.ok()) return s;
        if (bytes == 0u) return Status::Ok();
        return st.copy_h2d_async(buf_.view(0, bytes), host.data(), bytes);
    }
    Status alloc_sentinel(CudaDevice& dev, CudaStream& st, uint64_t bytes, int byte_val = 0xFF) {
        Status s = alloc(dev, bytes);
        if (!s.ok()) return s;
        return st.memset_async(buf_.view(0, buf_.size), byte_val, buf_.size);
    }
    template <class T>
    Status download(CudaStream& st, std::vector<T>* host, size_t count) const {
        host->resize(count);
        if (count == 0u) return st.synchronize();
        Status s = st.copy_d2h_async(host->data(), buf_.view(0, uint64_t(count) * sizeof(T)),
                                     uint64_t(count) * sizeof(T));
        if (!s.ok()) return s;
        return st.synchronize();
    }
    BufferView view(uint64_t off = 0, uint64_t len = UINT64_MAX) const noexcept { return buf_.view(off, len); }

private:
    CudaBuffer buf_;
};

// =====================================================================================================================
// 1. Wide residual tests
// =====================================================================================================================
void test_wide_residual(CudaDevice& dev, CudaStream& st) {
    std::printf("\n[1] Wide residual (init, read_rmsnorm, write, fused == unfused)\n");
    TestRng rng(1001);

    for (uint32_t D : {256u, 250u}) {
        const uint32_t T = 5u, S = 3u;
        const float    eps        = 1e-5f;
        const float    max_forget = 0.1f;

        const auto embed   = rand_bf16(rng, size_t(T) * D);
        const auto upd     = rand_bf16(rng, size_t(T) * D, -0.5f, 0.5f);
        const auto extra   = rand_bf16(rng, size_t(T) * D, -0.5f, 0.5f);
        const auto wl      = rand_f32(rng, S, -1.0f, 1.0f);
        const auto kl      = rand_f32(rng, S, -1.0f, 1.0f);
        const auto rl0     = rand_f32(rng, S, -1.0f, 1.0f);
        const auto rl1     = rand_f32(rng, S, -1.0f, 1.0f);
        const auto nw0     = rand_bf16(rng, D, 0.5f, 1.5f);
        const auto nw1     = rand_bf16(rng, D, 0.5f, 1.5f);

        DevBuf d_emb, d_streams, d_upd, d_ext, d_wl, d_kl, d_rl0, d_rl1, d_nw0, d_nw1, d_out0, d_out1;
        REQUIRE_OK(d_emb.upload(dev, st, embed));
        REQUIRE_OK(d_streams.alloc_sentinel(dev, st, uint64_t(T) * S * D * 2u));
        REQUIRE_OK(d_upd.upload(dev, st, upd));
        REQUIRE_OK(d_ext.upload(dev, st, extra));
        REQUIRE_OK(d_wl.upload(dev, st, wl));
        REQUIRE_OK(d_kl.upload(dev, st, kl));
        REQUIRE_OK(d_rl0.upload(dev, st, rl0));
        REQUIRE_OK(d_rl1.upload(dev, st, rl1));
        REQUIRE_OK(d_nw0.upload(dev, st, nw0));
        REQUIRE_OK(d_nw1.upload(dev, st, nw1));
        REQUIRE_OK(d_out0.alloc_sentinel(dev, st, uint64_t(T) * D * 2u));
        REQUIRE_OK(d_out1.alloc_sentinel(dev, st, uint64_t(T) * D * 2u));

        // 1a. init
        REQUIRE_OK(launch_wide_residual_init(st, d_emb.view(), d_streams.view(), T, S, D));
        std::vector<uint16_t> got_init;
        REQUIRE_OK(d_streams.download(st, &got_init, size_t(T) * S * D));
        size_t init_diff = 0;
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t s = 0; s < S; ++s) {
                for (uint32_t d = 0; d < D; ++d) {
                    if (got_init[(size_t(t) * S + s) * D + d] != embed[size_t(t) * D + d]) ++init_diff;
                }
            }
        }
        report(init_diff == 0, "wide_residual_init (D=%u) bit-exact (diffs=%zu)", D, init_diff);

        // Give each stream distinct initial values for write/read tests.
        const auto init_s = rand_bf16(rng, size_t(T) * S * D);
        REQUIRE_OK(d_streams.upload(dev, st, init_s));

        // 1b. unfused write (with extra) + 2 reads
        REQUIRE_OK(launch_wide_residual_write(st, d_streams.view(), d_upd.view(), d_ext.view(), d_wl.view(),
                                              d_kl.view(), max_forget, T, S, D));
        REQUIRE_OK(launch_wide_residual_read_rmsnorm(st, d_streams.view(), d_rl0.view(), d_nw0.view(), d_out0.view(),
                                                     T, S, D, eps));
        REQUIRE_OK(launch_wide_residual_read_rmsnorm(st, d_streams.view(), d_rl1.view(), d_nw1.view(), d_out1.view(),
                                                     T, S, D, eps));
        std::vector<uint16_t> un_s, un_o0, un_o1;
        REQUIRE_OK(d_streams.download(st, &un_s, size_t(T) * S * D));
        REQUIRE_OK(d_out0.download(st, &un_o0, size_t(T) * D));
        REQUIRE_OK(d_out1.download(st, &un_o1, size_t(T) * D));

        // FP64 oracle for write + read0
        std::vector<double> ref_s(size_t(T) * S * D);
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t s = 0; s < S; ++s) {
                const double r = 1.0 - double(max_forget) * sigmoid_d(-double(kl[s]));
                const double w = 2.0 * sigmoid_d(double(wl[s]));
                for (uint32_t d = 0; d < D; ++d) {
                    const double u = bf2d(upd[size_t(t) * D + d]) + bf2d(extra[size_t(t) * D + d]);
                    ref_s[(size_t(t) * S + s) * D + d] = bf2d(init_s[(size_t(t) * S + s) * D + d]) * r + u * w;
                }
            }
        }
        const Metrics ms = cmp_bf16_vs_d(un_s, ref_s);
        report(ms.nonfinite == 0 && ms.max_ulp <= 1, "wide_residual_write+extra (D=%u) vs FP64 (max_ulp=%d max_abs=%.3e)",
               D, ms.max_ulp, ms.max_abs);

        std::vector<double> ref_o0(size_t(T) * D);
        for (uint32_t t = 0; t < T; ++t) {
            std::vector<double> mix(D, 0.0);
            double              ss = 0.0;
            for (uint32_t d = 0; d < D; ++d) {
                double acc = 0.0;
                for (uint32_t s = 0; s < S; ++s) {
                    acc += sigmoid_d(double(rl0[s])) * bf2d(d2bf(ref_s[(size_t(t) * S + s) * D + d]));
                }
                mix[d] = acc;
                ss += acc * acc;
            }
            const double inv = 1.0 / std::sqrt(ss / double(D) + double(eps));
            for (uint32_t d = 0; d < D; ++d) ref_o0[size_t(t) * D + d] = mix[d] * inv * bf2d(nw0[d]);
        }
        const Metrics mo0 = cmp_bf16_vs_d(un_o0, ref_o0);
        report(mo0.nonfinite == 0 && mo0.max_ulp <= 1,
               "wide_residual_read_rmsnorm (D=%u) vs FP64 (max_ulp=%d max_abs=%.3e)", D, mo0.max_ulp, mo0.max_abs);

        // 1c. fused write + 2 reads -> 0-bit identical to unfused!
        DevBuf d_fs, d_fo0, d_fo1;
        REQUIRE_OK(d_fs.upload(dev, st, init_s));
        REQUIRE_OK(d_fo0.alloc_sentinel(dev, st, uint64_t(T) * D * 2u));
        REQUIRE_OK(d_fo1.alloc_sentinel(dev, st, uint64_t(T) * D * 2u));
        NcWideWrite wr{d_upd.view(), d_ext.view(), d_wl.view(), d_kl.view(), max_forget};
        NcWideRead  rds[2] = {
            {d_rl0.view(), d_nw0.view(), d_fo0.view(), false},
            {d_rl1.view(), d_nw1.view(), d_fo1.view(), false},
        };
        REQUIRE_OK(launch_wide_residual_fused(st, d_fs.view(), &wr, rds, 2u, T, S, D, eps));
        std::vector<uint16_t> f_s, f_o0, f_o1;
        REQUIRE_OK(d_fs.download(st, &f_s, size_t(T) * S * D));
        REQUIRE_OK(d_fo0.download(st, &f_o0, size_t(T) * D));
        REQUIRE_OK(d_fo1.download(st, &f_o1, size_t(T) * D));
        const size_t bd = count_bit_diffs(un_s, f_s) + count_bit_diffs(un_o0, f_o0) + count_bit_diffs(un_o1, f_o1);
        report(bd == 0, "wide_residual_fused (D=%u) 0-bit == unfused write+2reads (bit_diffs=%zu)", D, bd);

        // 1d. fused write (no extra) + chained read (chain_prev = true)
        REQUIRE_OK(d_fs.upload(dev, st, init_s));
        REQUIRE_OK(d_fo0.alloc_sentinel(dev, st, uint64_t(T) * D * 2u));
        REQUIRE_OK(d_fo1.alloc_sentinel(dev, st, uint64_t(T) * D * 2u));
        NcWideWrite wr_noext{d_upd.view(), {}, d_wl.view(), d_kl.view(), max_forget};
        NcWideRead  rds_chain[2] = {
            {d_rl0.view(), d_nw0.view(), d_fo0.view(), false},
            {{}, d_nw1.view(), d_fo1.view(), true},
        };
        REQUIRE_OK(launch_wide_residual_fused(st, d_fs.view(), &wr_noext, rds_chain, 2u, T, S, D, eps));
        REQUIRE_OK(d_fo0.download(st, &f_o0, size_t(T) * D));
        REQUIRE_OK(d_fo1.download(st, &f_o1, size_t(T) * D));
        std::vector<double> ref_chain(size_t(T) * D);
        for (uint32_t t = 0; t < T; ++t) {
            double ss = 0.0;
            for (uint32_t d = 0; d < D; ++d) {
                const double v = bf2d(f_o0[size_t(t) * D + d]);
                ss += v * v;
            }
            const double inv = 1.0 / std::sqrt(ss / double(D) + double(eps));
            for (uint32_t d = 0; d < D; ++d) {
                ref_chain[size_t(t) * D + d] = bf2d(f_o0[size_t(t) * D + d]) * inv * bf2d(nw1[d]);
            }
        }
        const Metrics mc = cmp_bf16_vs_d(f_o1, ref_chain);
        report(mc.nonfinite == 0 && mc.max_ulp <= 1,
               "wide_residual_fused chain_prev (D=%u) vs FP64 (max_ulp=%d max_abs=%.3e)", D, mc.max_ulp, mc.max_abs);
    }
}

// =====================================================================================================================
// 2. Trunk norms, BF16 add, TP embedding gather
// =====================================================================================================================
void test_norms_add_embed(CudaDevice& dev, CudaStream& st) {
    std::printf("\n[2] RMSNorm, LayerNorm, BF16 Add, TP Embed Gather\n");
    TestRng rng(2002);

    // 2a. RMSNorm (warp path D=128 & block path D=512, including in-place)
    for (uint32_t D : {128u, 512u}) {
        const uint32_t T   = 6u;
        const float    eps = 1e-5f;
        const auto     x   = rand_bf16(rng, size_t(T) * D);
        const auto     w   = rand_bf16(rng, D, 0.5f, 1.5f);
        DevBuf         dx, dw, dy;
        REQUIRE_OK(dx.upload(dev, st, x));
        REQUIRE_OK(dw.upload(dev, st, w));
        REQUIRE_OK(dy.alloc_sentinel(dev, st, uint64_t(T) * D * 2u));
        REQUIRE_OK(launch_rmsnorm_bf16(st, dx.view(), dw.view(), dy.view(), T, D, eps));
        std::vector<uint16_t> got;
        REQUIRE_OK(dy.download(st, &got, size_t(T) * D));

        // In-place check
        REQUIRE_OK(launch_rmsnorm_bf16(st, dx.view(), dw.view(), dx.view(), T, D, eps));
        std::vector<uint16_t> got_ip;
        REQUIRE_OK(dx.download(st, &got_ip, size_t(T) * D));

        std::vector<double> ref(size_t(T) * D);
        for (uint32_t t = 0; t < T; ++t) {
            double ss = 0.0;
            for (uint32_t d = 0; d < D; ++d) {
                const double v = bf2d(x[size_t(t) * D + d]);
                ss += v * v;
            }
            const double inv = 1.0 / std::sqrt(ss / double(D) + double(eps));
            for (uint32_t d = 0; d < D; ++d) ref[size_t(t) * D + d] = bf2d(x[size_t(t) * D + d]) * inv * bf2d(w[d]);
        }
        const Metrics m = cmp_bf16_vs_d(got, ref);
        report(m.nonfinite == 0 && m.max_ulp <= 1 && count_bit_diffs(got, got_ip) == 0,
               "rmsnorm_bf16 (D=%u) vs FP64 & in-place (max_ulp=%d ip_diff=%zu)", D, m.max_ulp,
               count_bit_diffs(got, got_ip));
    }

    // 2b. LayerNorm (warp path D=128 & block path D=512, including in-place)
    for (uint32_t D : {128u, 512u}) {
        const uint32_t T   = 5u;
        const float    eps = 1e-6f;
        const auto     x   = rand_bf16(rng, size_t(T) * D);
        const auto     w   = rand_bf16(rng, D, 0.5f, 1.5f);
        const auto     b   = rand_bf16(rng, D, -0.5f, 0.5f);
        DevBuf         dx, dw, db, dy;
        REQUIRE_OK(dx.upload(dev, st, x));
        REQUIRE_OK(dw.upload(dev, st, w));
        REQUIRE_OK(db.upload(dev, st, b));
        REQUIRE_OK(dy.alloc_sentinel(dev, st, uint64_t(T) * D * 2u));
        REQUIRE_OK(launch_layernorm_bf16(st, dx.view(), dw.view(), db.view(), dy.view(), T, D, eps));
        std::vector<uint16_t> got;
        REQUIRE_OK(dy.download(st, &got, size_t(T) * D));

        REQUIRE_OK(launch_layernorm_bf16(st, dx.view(), dw.view(), db.view(), dx.view(), T, D, eps));
        std::vector<uint16_t> got_ip;
        REQUIRE_OK(dx.download(st, &got_ip, size_t(T) * D));

        std::vector<double> ref(size_t(T) * D);
        for (uint32_t t = 0; t < T; ++t) {
            double sx = 0.0;
            for (uint32_t d = 0; d < D; ++d) sx += bf2d(x[size_t(t) * D + d]);
            const double mu = sx / double(D);
            double       ss = 0.0;
            for (uint32_t d = 0; d < D; ++d) {
                const double c = bf2d(x[size_t(t) * D + d]) - mu;
                ss += c * c;
            }
            const double rstd = 1.0 / std::sqrt(ss / double(D) + double(eps));
            for (uint32_t d = 0; d < D; ++d) {
                ref[size_t(t) * D + d] = (bf2d(x[size_t(t) * D + d]) - mu) * rstd * bf2d(w[d]) + bf2d(b[d]);
            }
        }
        const Metrics m = cmp_bf16_vs_d(got, ref);
        report(m.nonfinite == 0 && m.max_ulp <= 1 && count_bit_diffs(got, got_ip) == 0,
               "layernorm_bf16 (D=%u) vs FP64 & in-place (max_ulp=%d ip_diff=%zu)", D, m.max_ulp,
               count_bit_diffs(got, got_ip));
    }

    // 2c. nc_add_bf16 (2-way & 3-way, vec8 & scalar)
    for (uint64_t n : {uint64_t(1024), uint64_t(1027)}) {
        const auto a = rand_bf16(rng, size_t(n));
        const auto b = rand_bf16(rng, size_t(n));
        const auto c = rand_bf16(rng, size_t(n));
        DevBuf     da, db, dc, dy;
        REQUIRE_OK(da.upload(dev, st, a));
        REQUIRE_OK(db.upload(dev, st, b));
        REQUIRE_OK(dc.upload(dev, st, c));
        REQUIRE_OK(dy.alloc_sentinel(dev, st, n * 2u));

        REQUIRE_OK(launch_nc_add_bf16(st, da.view(), db.view(), {}, dy.view(), n));
        std::vector<uint16_t> got2;
        REQUIRE_OK(dy.download(st, &got2, size_t(n)));
        std::vector<double> ref2(static_cast<size_t>(n));
        for (size_t i = 0; i < size_t(n); ++i) ref2[i] = bf2d(a[i]) + bf2d(b[i]);
        const Metrics m2 = cmp_bf16_vs_d(got2, ref2);

        REQUIRE_OK(launch_nc_add_bf16(st, da.view(), db.view(), dc.view(), dy.view(), n));
        std::vector<uint16_t> got3;
        REQUIRE_OK(dy.download(st, &got3, size_t(n)));
        std::vector<double> ref3(static_cast<size_t>(n));
        for (size_t i = 0; i < size_t(n); ++i) ref3[i] = bf2d(a[i]) + (bf2d(b[i]) + bf2d(c[i]));
        const Metrics m3 = cmp_bf16_vs_d(got3, ref3);
        report(m2.bit_diffs == 0 && m3.max_ulp <= 1, "nc_add_bf16 (n=%llu) 2-way & 3-way (diff2=%zu ulp3=%d)",
               static_cast<unsigned long long>(n), m2.bit_diffs, m3.max_ulp);
    }

    // 2d. embed_gather_tp (vec8 & scalar)
    for (uint32_t D : {256u, 250u}) {
        const uint32_t       vb = 64u, ve = 192u;
        const std::vector<int32_t> toks = {-1, 0, 63, 64, 100, 191, 192, 255};
        const uint32_t       T = static_cast<uint32_t>(toks.size());
        const auto           emb = rand_bf16(rng, size_t(ve - vb) * D);
        DevBuf               dt, de, dy;
        REQUIRE_OK(dt.upload(dev, st, toks));
        REQUIRE_OK(de.upload(dev, st, emb));
        REQUIRE_OK(dy.alloc_sentinel(dev, st, uint64_t(T) * D * 2u));
        REQUIRE_OK(launch_embed_gather_tp(st, dt.view(), de.view(), dy.view(), T, D, vb, ve));
        std::vector<uint16_t> got;
        REQUIRE_OK(dy.download(st, &got, size_t(T) * D));
        size_t diffs = 0;
        for (uint32_t t = 0; t < T; ++t) {
            const bool in_shard = toks[t] >= int32_t(vb) && toks[t] < int32_t(ve);
            for (uint32_t d = 0; d < D; ++d) {
                const uint16_t want = in_shard ? emb[size_t(toks[t] - int32_t(vb)) * D + d] : uint16_t(0);
                if (got[size_t(t) * D + d] != want) ++diffs;
            }
        }
        report(diffs == 0, "embed_gather_tp (D=%u) bit-exact (diffs=%zu)", D, diffs);
    }
}

// =====================================================================================================================
// 3. GDP mixer kernels (pack/split, conv1d serial & chunk-parallel, Householder recurrence, gated RMSNorm)
// =====================================================================================================================
void test_gdp_kernels(CudaDevice& dev, CudaStream& st) {
    std::printf("\n[3] GDP mixer (pack/split QKV, Conv1D serial == parallel, Householder, gated RMSNorm)\n");
    TestRng rng(3003);

    // 3a. pack_qkv / split_qkv (vec8 & scalar)
    for (std::array<uint32_t, 3> dims : {std::array<uint32_t, 3>{128u, 384u, 192u}, {13u, 29u, 19u}}) {
        const uint32_t T = 5u, qd = dims[0], kd = dims[1], vd = dims[2], C = qd + kd + vd;
        const auto     q = rand_bf16(rng, size_t(T) * qd);
        const auto     k = rand_bf16(rng, size_t(T) * kd);
        const auto     v = rand_bf16(rng, size_t(T) * vd);
        DevBuf         dq, dk, dv, dp, dq2, dk2, dv2;
        REQUIRE_OK(dq.upload(dev, st, q));
        REQUIRE_OK(dk.upload(dev, st, k));
        REQUIRE_OK(dv.upload(dev, st, v));
        REQUIRE_OK(dp.alloc_sentinel(dev, st, uint64_t(T) * C * 2u));
        REQUIRE_OK(dq2.alloc_sentinel(dev, st, uint64_t(T) * qd * 2u));
        REQUIRE_OK(dk2.alloc_sentinel(dev, st, uint64_t(T) * kd * 2u));
        REQUIRE_OK(dv2.alloc_sentinel(dev, st, uint64_t(T) * vd * 2u));
        REQUIRE_OK(launch_pack_qkv_bf16(st, dq.view(), dk.view(), dv.view(), dp.view(), T, qd, kd, vd));
        REQUIRE_OK(launch_split_qkv_bf16(st, dp.view(), dq2.view(), dk2.view(), dv2.view(), T, qd, kd, vd));
        std::vector<uint16_t> gq, gk, gv;
        REQUIRE_OK(dq2.download(st, &gq, size_t(T) * qd));
        REQUIRE_OK(dk2.download(st, &gk, size_t(T) * kd));
        REQUIRE_OK(dv2.download(st, &gv, size_t(T) * vd));
        const size_t bd = count_bit_diffs(q, gq) + count_bit_diffs(k, gk) + count_bit_diffs(v, gv);
        report(bd == 0, "pack_qkv + split_qkv (%u/%u/%u) bit-exact roundtrip (diffs=%zu)", qd, kd, vd, bd);
    }

    // 3b. conv1d_silu_split: T < 64 serial vs FP64 oracle AND T >= 64 chunk-parallel == serial 0-bit identical!
    {
        const uint32_t qd = 64u, kd = 192u, vd = 96u, C = qd + kd + vd, K = 4u;
        const uint32_t T = 96u, nseq = 2u; // T >= 64 exercises chunk-parallel path across 2 ragged seqs (50 + 46)
        const std::vector<int32_t> cu = {0, 50, 96};
        const auto                 in = rand_bf16(rng, size_t(T) * C, -1.0f, 1.0f);
        const auto                 wq = rand_bf16(rng, size_t(qd) * K, -0.5f, 0.5f);
        const auto                 wk = rand_bf16(rng, size_t(kd) * K, -0.5f, 0.5f);
        const auto                 wv = rand_bf16(rng, size_t(vd) * K, -0.5f, 0.5f);

        const uint64_t        rec_elems = 3u * C;
        const uint64_t        stride_b  = ((rec_elems * 2u + 15u) & ~uint64_t(15u));
        const uint64_t        stride_e  = stride_b / 2u;
        std::vector<uint16_t> init_st(size_t(2u * stride_e), 0u);
        for (uint64_t i = 0; i < rec_elems; ++i) init_st[size_t(stride_e + i)] = f2bf(rng.unif(-1.0f, 1.0f));
        const std::vector<int32_t> seq_in = {-1, 1};
        std::vector<int32_t>       tok_out(T, -1);
        tok_out[49] = 0;
        tok_out[95] = 1;

        DevBuf din, dwq, dwk, dwv, dcu, dsin, dtot, dst_par, doq_par, dok_par, dov_par;
        REQUIRE_OK(din.upload(dev, st, in));
        REQUIRE_OK(dwq.upload(dev, st, wq));
        REQUIRE_OK(dwk.upload(dev, st, wk));
        REQUIRE_OK(dwv.upload(dev, st, wv));
        REQUIRE_OK(dcu.upload(dev, st, cu));
        REQUIRE_OK(dsin.upload(dev, st, seq_in));
        REQUIRE_OK(dtot.upload(dev, st, tok_out));
        REQUIRE_OK(dst_par.upload(dev, st, init_st));
        REQUIRE_OK(doq_par.alloc_sentinel(dev, st, uint64_t(T) * qd * 2u));
        REQUIRE_OK(dok_par.alloc_sentinel(dev, st, uint64_t(T) * kd * 2u));
        REQUIRE_OK(dov_par.alloc_sentinel(dev, st, uint64_t(T) * vd * 2u));

        SlotStateView sv_par{dst_par.view(), stride_b};
        REQUIRE_OK(launch_gdp_conv1d_silu_split(st, din.view(), dwq.view(), dwk.view(), dwv.view(), doq_par.view(),
                                                dok_par.view(), dov_par.view(), sv_par, dcu.view(), dsin.view(),
                                                dtot.view(), T, nseq, qd, kd, vd, K));
        std::vector<uint16_t> pq, pk, pv, pst;
        REQUIRE_OK(doq_par.download(st, &pq, size_t(T) * qd));
        REQUIRE_OK(dok_par.download(st, &pk, size_t(T) * kd));
        REQUIRE_OK(dov_par.download(st, &pv, size_t(T) * vd));
        REQUIRE_OK(dst_par.download(st, &pst, init_st.size()));

        // Run serial path (T < 64) on each sequence separately (50 and 46 tokens < 64)!
        std::vector<uint16_t> sq(size_t(T) * qd), sk(size_t(T) * kd), sv_o(size_t(T) * vd);
        DevBuf                dst_ser;
        REQUIRE_OK(dst_ser.upload(dev, st, init_st));
        SlotStateView sv_ser{dst_ser.view(), stride_b};
        for (uint32_t s = 0; s < nseq; ++s) {
            const uint32_t             t0 = static_cast<uint32_t>(cu[s]);
            const uint32_t             tl = static_cast<uint32_t>(cu[s + 1] - cu[s]);
            const std::vector<int32_t> cu1 = {0, int32_t(tl)};
            const std::vector<int32_t> si1 = {seq_in[s]};
            std::vector<int32_t>       to1(tl, -1);
            to1[tl - 1u] = int32_t(s);
            DevBuf dcu1, dsi1, dto1, doq1, dok1, dov1;
            REQUIRE_OK(dcu1.upload(dev, st, cu1));
            REQUIRE_OK(dsi1.upload(dev, st, si1));
            REQUIRE_OK(dto1.upload(dev, st, to1));
            REQUIRE_OK(doq1.alloc_sentinel(dev, st, uint64_t(tl) * qd * 2u));
            REQUIRE_OK(dok1.alloc_sentinel(dev, st, uint64_t(tl) * kd * 2u));
            REQUIRE_OK(dov1.alloc_sentinel(dev, st, uint64_t(tl) * vd * 2u));
            REQUIRE_OK(launch_gdp_conv1d_silu_split(st, din.view(uint64_t(t0) * C * 2u, uint64_t(tl) * C * 2u),
                                                    dwq.view(), dwk.view(), dwv.view(), doq1.view(), dok1.view(),
                                                    dov1.view(), sv_ser, dcu1.view(), dsi1.view(), dto1.view(), tl, 1u,
                                                    qd, kd, vd, K));
            std::vector<uint16_t> tq, tk, tv;
            REQUIRE_OK(doq1.download(st, &tq, size_t(tl) * qd));
            REQUIRE_OK(dok1.download(st, &tk, size_t(tl) * kd));
            REQUIRE_OK(dov1.download(st, &tv, size_t(tl) * vd));
            std::copy(tq.begin(), tq.end(), sq.begin() + size_t(t0) * qd);
            std::copy(tk.begin(), tk.end(), sk.begin() + size_t(t0) * kd);
            std::copy(tv.begin(), tv.end(), sv_o.begin() + size_t(t0) * vd);
        }
        std::vector<uint16_t> sst;
        REQUIRE_OK(dst_ser.download(st, &sst, init_st.size()));
        const size_t par_ser_diff = count_bit_diffs(pq, sq) + count_bit_diffs(pk, sk) + count_bit_diffs(pv, sv_o) +
                                    count_bit_diffs(pst, sst);
        report(par_ser_diff == 0, "gdp_conv1d_silu_split parallel(T=96) 0-bit == serial(T<64) (diffs=%zu)",
               par_ser_diff);

        // FP64 CPU oracle check on output & final state
        std::vector<double> ref_q(size_t(T) * qd), ref_k(size_t(T) * kd), ref_v(size_t(T) * vd);
        size_t              st_diff = 0;
        for (uint32_t s = 0; s < nseq; ++s) {
            const uint32_t        t0 = static_cast<uint32_t>(cu[s]);
            const uint32_t        tl = static_cast<uint32_t>(cu[s + 1] - cu[s]);
            std::vector<uint16_t> hist(size_t(3u + tl) * C, 0u);
            if (seq_in[s] >= 0) {
                for (uint64_t i = 0; i < rec_elems; ++i) hist[i] = init_st[size_t(seq_in[s]) * stride_e + i];
            }
            for (uint32_t t = 0; t < tl; ++t) {
                for (uint32_t c = 0; c < C; ++c) hist[size_t(3u + t) * C + c] = in[size_t(t0 + t) * C + c];
            }
            for (uint32_t t = 0; t < tl; ++t) {
                for (uint32_t c = 0; c < C; ++c) {
                    const uint16_t* cw = (c < qd) ? &wq[size_t(c) * K]
                                                  : ((c < qd + kd) ? &wk[size_t(c - qd) * K]
                                                                   : &wv[size_t(c - qd - kd) * K]);
                    double acc = 0.0;
                    for (uint32_t j = 0; j < K; ++j) acc += bf2d(cw[j]) * bf2d(hist[size_t(t + j) * C + c]);
                    const double y = silu_d(acc);
                    if (c < qd) ref_q[size_t(t0 + t) * qd + c] = y;
                    else if (c < qd + kd) ref_k[size_t(t0 + t) * kd + (c - qd)] = y;
                    else ref_v[size_t(t0 + t) * vd + (c - qd - kd)] = y;
                }
            }
            for (uint64_t i = 0; i < rec_elems; ++i) {
                if (pst[size_t(s) * stride_e + i] != hist[size_t(tl) * C + i]) ++st_diff;
            }
        }
        const Metrics mq = cmp_bf16_vs_d(pq, ref_q);
        const Metrics mk = cmp_bf16_vs_d(pk, ref_k);
        const Metrics mv = cmp_bf16_vs_d(pv, ref_v);
        report(mq.max_ulp <= 1 && mk.max_ulp <= 1 && mv.max_ulp <= 1 && st_diff == 0,
               "gdp_conv1d_silu_split vs FP64 oracle (ulp q=%d k=%d v=%d state_diff=%zu)", mq.max_ulp, mk.max_ulp,
               mv.max_ulp, st_diff);
    }

    // 3c. launch_gdp_householder_step (multi-token ragged batch, hr=1,2,3 vs FP64 CPU reference)
    for (uint32_t hr : {1u, 2u, 3u}) {
        const uint32_t nh = 4u, dk = 128u, dv = 64u, T = 7u, nseq = 2u;
        const float    l2_eps = 1e-6f;
        const std::vector<int32_t> cu     = {0, 4, 7};
        const std::vector<int32_t> seq_in = {-1, 1};
        const std::vector<int32_t> tok_out = {-1, 2, -1, 0, -1, -1, 1}; // seq 1 updates record 1 in place

        const auto q     = rand_bf16(rng, size_t(T) * nh * dk, -0.5f, 0.5f);
        const auto k     = rand_bf16(rng, size_t(T) * nh * hr * dk, -0.5f, 0.5f);
        const auto v     = rand_bf16(rng, size_t(T) * nh * hr * dv, -0.5f, 0.5f);
        const auto decay = rand_bf16(rng, size_t(T) * nh, -1.0f, 1.0f);
        const auto beta  = rand_bf16(rng, size_t(T) * nh * hr, -1.0f, 1.0f);
        const auto a_log = rand_f32(rng, nh, -0.5f, 1.0f);
        const auto dt_b  = rand_f32(rng, nh, -2.0f, 0.5f);

        const uint64_t     rec_f    = uint64_t(nh) * dv * dk;
        const uint64_t     stride_b = rec_f * 4u;
        std::vector<float> init_s(size_t(3u * rec_f), 0.0f);
        for (size_t i = 0; i < size_t(rec_f); ++i) init_s[size_t(rec_f) + i] = rng.unif(-0.2f, 0.2f);

        DevBuf dq, dk_b, dv_b, ddec, dbeta, dal, ddt, dcu, dsin, dtot, dst, dout;
        REQUIRE_OK(dq.upload(dev, st, q));
        REQUIRE_OK(dk_b.upload(dev, st, k));
        REQUIRE_OK(dv_b.upload(dev, st, v));
        REQUIRE_OK(ddec.upload(dev, st, decay));
        REQUIRE_OK(dbeta.upload(dev, st, beta));
        REQUIRE_OK(dal.upload(dev, st, a_log));
        REQUIRE_OK(ddt.upload(dev, st, dt_b));
        REQUIRE_OK(dcu.upload(dev, st, cu));
        REQUIRE_OK(dsin.upload(dev, st, seq_in));
        REQUIRE_OK(dtot.upload(dev, st, tok_out));
        REQUIRE_OK(dst.upload(dev, st, init_s));
        REQUIRE_OK(dout.alloc_sentinel(dev, st, uint64_t(T) * nh * dv * 2u));

        SlotStateView sv{dst.view(), stride_b};
        REQUIRE_OK(launch_gdp_householder_step(st, dq.view(), dk_b.view(), dv_b.view(), ddec.view(), dbeta.view(),
                                               dal.view(), ddt.view(), sv, dcu.view(), dsin.view(), dtot.view(),
                                               dout.view(), T, nseq, nh, hr, dk, dv, l2_eps));
        std::vector<uint16_t> got_o;
        std::vector<float>    got_s;
        REQUIRE_OK(dout.download(st, &got_o, size_t(T) * nh * dv));
        REQUIRE_OK(dst.download(st, &got_s, size_t(3u * rec_f)));

        // FP64 CPU reference
        std::vector<double> ref_o(size_t(T) * nh * dv, 0.0);
        std::vector<double> ref_s(init_s.begin(), init_s.end());
        const double        inv_sqrt_dk = 1.0 / std::sqrt(double(dk));
        for (uint32_t s = 0; s < nseq; ++s) {
            for (uint32_t h = 0; h < nh; ++h) {
                std::vector<double> S(size_t(dv) * dk, 0.0);
                if (seq_in[s] >= 0) {
                    const size_t base = size_t(seq_in[s]) * rec_f + size_t(h) * dv * dk;
                    for (size_t i = 0; i < size_t(dv) * dk; ++i) S[i] = double(init_s[base + i]);
                }
                for (int32_t t = cu[s]; t < cu[s + 1]; ++t) {
                    const double log_dec = -std::exp(double(a_log[h])) *
                                           softplus_d(bf2d(decay[size_t(t) * nh + h]) + double(dt_b[h]));
                    const double dec_mul = std::exp(log_dec);
                    for (double& sv_e : S) sv_e *= dec_mul;

                    for (uint32_t r = 0; r < hr; ++r) {
                        const size_t        kb = ((size_t(t) * nh + h) * hr + r) * dk;
                        const size_t        vb = ((size_t(t) * nh + h) * hr + r) * dv;
                        std::vector<double> kn(dk);
                        double              kss = 0.0;
                        for (uint32_t c = 0; c < dk; ++c) {
                            kn[c] = bf2d(k[kb + c]);
                            kss += kn[c] * kn[c];
                        }
                        const double kinv = 1.0 / std::sqrt(kss + double(l2_eps));
                        for (double& kc : kn) kc *= kinv;
                        const double bval = sigmoid_d(bf2d(beta[(size_t(t) * nh + h) * hr + r]));
                        for (uint32_t row = 0; row < dv; ++row) {
                            double vp = 0.0;
                            for (uint32_t c = 0; c < dk; ++c) vp += S[size_t(row) * dk + c] * kn[c];
                            const double err = bval * (bf2d(v[vb + row]) - vp);
                            for (uint32_t c = 0; c < dk; ++c) S[size_t(row) * dk + c] += err * kn[c];
                        }
                    }

                    const size_t        qb = (size_t(t) * nh + h) * dk;
                    std::vector<double> qn(dk);
                    double              qss = 0.0;
                    for (uint32_t c = 0; c < dk; ++c) {
                        qn[c] = bf2d(q[qb + c]);
                        qss += qn[c] * qn[c];
                    }
                    const double qinv = inv_sqrt_dk / std::sqrt(qss + double(l2_eps));
                    for (double& qc : qn) qc *= qinv;
                    for (uint32_t row = 0; row < dv; ++row) {
                        double o = 0.0;
                        for (uint32_t c = 0; c < dk; ++c) o += S[size_t(row) * dk + c] * qn[c];
                        ref_o[(size_t(t) * nh + h) * dv + row] = o;
                    }
                    if (tok_out[size_t(t)] >= 0) {
                        const size_t base = size_t(tok_out[size_t(t)]) * rec_f + size_t(h) * dv * dk;
                        for (size_t i = 0; i < size_t(dv) * dk; ++i) ref_s[base + i] = S[i];
                    }
                }
            }
        }
        const Metrics mo = cmp_bf16_vs_d(got_o, ref_o);
        const Metrics ms = cmp_f32_vs_d(got_s, ref_s);
        report(mo.nonfinite == 0 && mo.rel_l2 < 1e-2 && ms.nonfinite == 0 && ms.rel_l2 < 1e-3,
               "gdp_householder_step (hr=%u) vs FP64 (out rel_l2=%.3e ulp=%d, state rel_l2=%.3e)", hr, mo.rel_l2,
               mo.max_ulp, ms.rel_l2);
    }

    // 3d. launch_gdp_gated_rmsnorm (per-channel & shared weight)
    for (bool per_channel : {true, false}) {
        const uint32_t T = 5u, nh = 4u, hd = 64u;
        const float    eps = 1e-5f;
        const auto     x   = rand_bf16(rng, size_t(T) * nh * hd);
        const auto     g   = rand_bf16(rng, size_t(T) * nh * hd);
        const auto     w   = rand_bf16(rng, per_channel ? size_t(nh * hd) : size_t(hd), 0.5f, 1.5f);
        DevBuf         dx, dg, dw, dy;
        REQUIRE_OK(dx.upload(dev, st, x));
        REQUIRE_OK(dg.upload(dev, st, g));
        REQUIRE_OK(dw.upload(dev, st, w));
        REQUIRE_OK(dy.alloc_sentinel(dev, st, uint64_t(T) * nh * hd * 2u));
        REQUIRE_OK(launch_gdp_gated_rmsnorm(st, dx.view(), dg.view(), dw.view(), dy.view(), T, nh, hd, eps));
        std::vector<uint16_t> got;
        REQUIRE_OK(dy.download(st, &got, size_t(T) * nh * hd));
        std::vector<double> ref(size_t(T) * nh * hd);
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t h = 0; h < nh; ++h) {
                const size_t        base = (size_t(t) * nh + h) * hd;
                std::vector<double> gv(hd);
                double              ss = 0.0;
                for (uint32_t d = 0; d < hd; ++d) {
                    gv[d] = bf2d(x[base + d]) * silu_d(bf2d(g[base + d]));
                    ss += gv[d] * gv[d];
                }
                const double inv = 1.0 / std::sqrt(ss / double(hd) + double(eps));
                for (uint32_t d = 0; d < hd; ++d) {
                    const double wd = bf2d(w[per_channel ? (size_t(h) * hd + d) : size_t(d)]);
                    ref[base + d]   = gv[d] * inv * wd;
                }
            }
        }
        const Metrics m = cmp_bf16_vs_d(got, ref);
        report(m.nonfinite == 0 && m.max_ulp <= 1, "gdp_gated_rmsnorm (%s) vs FP64 (max_ulp=%d max_abs=%.3e)",
               per_channel ? "per-ch" : "shared", m.max_ulp, m.max_abs);
    }
}

// =====================================================================================================================
// 4. FP8 quant/dequant, multi-segment decode GEMV, device argmax
// =====================================================================================================================
void test_fp8_gemv_argmax(CudaDevice& dev, CudaStream& st) {
    std::printf("\n[4] FP8 quantize/dequant, multi-segment decode GEMV (BF16/FP8), Argmax\n");
    TestRng rng(4004);

    // 4a. FP8 quantize + dequant (incl. zero row, non-finite row)
    {
        const uint32_t rows = 6u, cols = 256u;
        auto           w = rand_bf16(rng, size_t(rows) * cols, -2.0f, 2.0f);
        for (uint32_t c = 0; c < cols; ++c) w[size_t(4u) * cols + c] = 0u; // all-zero row
        w[size_t(5u) * cols + 7u] = 0x7FC0u;                               // NaN in row 5 -> scale=0, q=0
        DevBuf dw, dq, dsc, ddeq;
        REQUIRE_OK(dw.upload(dev, st, w));
        REQUIRE_OK(dq.alloc_sentinel(dev, st, uint64_t(rows) * cols));
        REQUIRE_OK(dsc.alloc_sentinel(dev, st, uint64_t(rows) * 4u));
        REQUIRE_OK(ddeq.alloc_sentinel(dev, st, uint64_t(rows) * cols * 2u));

        REQUIRE_OK(launch_nc_fp8_quantize_rows(st, dw.view(), dq.view(), dsc.view(), rows, cols));
        REQUIRE_OK(launch_nc_fp8_dequant_bf16(st, dq.view(), dsc.view(), ddeq.view(), rows, cols));
        std::vector<uint8_t>  gq;
        std::vector<float>    gsc;
        std::vector<uint16_t> gdeq;
        REQUIRE_OK(dq.download(st, &gq, size_t(rows) * cols));
        REQUIRE_OK(dsc.download(st, &gsc, rows));
        REQUIRE_OK(ddeq.download(st, &gdeq, size_t(rows) * cols));

        bool   edge_ok  = (gsc[4] == 0.0f && gsc[5] == 0.0f);
        size_t deq_diff = 0;
        double max_rel  = 0.0;
        for (uint32_t r = 0; r < rows; ++r) {
            if (r >= 4u) {
                for (uint32_t c = 0; c < cols; ++c) edge_ok = edge_ok && (gq[size_t(r) * cols + c] == 0u);
            } else {
                float amax = 0.0f;
                for (uint32_t c = 0; c < cols; ++c) amax = std::max(amax, std::abs(bf2f(w[size_t(r) * cols + c])));
                const float want_sc = amax / 448.0f;
                max_rel             = std::max(max_rel, std::abs(double(gsc[r]) - double(want_sc)) / double(want_sc));
                const float inv_sc  = 448.0f / amax;
                for (uint32_t c = 0; c < cols; ++c) {
                    const uint8_t ref_q = f32_to_e4m3fn_host(bf2f(w[size_t(r) * cols + c]) * inv_sc);
                    const double  dq_e  = std::abs(e4m3fn_to_d(gq[size_t(r) * cols + c]) - e4m3fn_to_d(ref_q));
                    if (dq_e > 1.0) edge_ok = false;
                }
            }
            for (uint32_t c = 0; c < cols; ++c) {
                const uint16_t want = f2bf(static_cast<float>(e4m3fn_to_d(gq[size_t(r) * cols + c])) * gsc[r]);
                if (gdeq[size_t(r) * cols + c] != want) ++deq_diff;
            }
        }
        report(edge_ok && max_rel < 1e-6 && deq_diff == 0,
               "fp8_quantize_rows + dequant_bf16 (edge_ok=%d scale_rel=%.2e deq_diff=%zu)", int(edge_ok), max_rel,
               deq_diff);
    }

    // 4b. launch_nc_gemv: multi-segment (BF16/FP8, BF16/F32 out, ldc > n, mixed K -> L=32/16/8, W4 == legacy 0-bit)
    {
        const uint32_t M = 4u, K0 = 1536u, K2 = 512u, K3 = 256u;
        const uint32_t N0 = 70u, LDC0 = 80u;
        const uint32_t N1 = 64u, LDC1 = 72u;
        const uint32_t N2 = 55u, LDC2 = 64u;
        const uint32_t N3 = 48u, LDC3 = 48u;

        const auto x0  = rand_bf16(rng, size_t(M) * K0, -0.5f, 0.5f);
        const auto x2  = rand_bf16(rng, size_t(M) * K2, -0.5f, 0.5f);
        const auto x3  = rand_bf16(rng, size_t(M) * K3, -0.5f, 0.5f);
        const auto w0  = rand_bf16(rng, size_t(N0) * K0, -0.2f, 0.2f);
        const auto w1  = rand_bf16(rng, size_t(N1) * K0, -0.2f, 0.2f);
        const auto w2b = rand_bf16(rng, size_t(N2) * K2, -0.3f, 0.3f);
        const auto w3b = rand_bf16(rng, size_t(N3) * K3, -0.3f, 0.3f);

        DevBuf dx0, dx2, dx3, dw0, dw1, dw2b, dw2q, ds2, dw3b, dw3q, ds3;
        REQUIRE_OK(dx0.upload(dev, st, x0));
        REQUIRE_OK(dx2.upload(dev, st, x2));
        REQUIRE_OK(dx3.upload(dev, st, x3));
        REQUIRE_OK(dw0.upload(dev, st, w0));
        REQUIRE_OK(dw1.upload(dev, st, w1));
        REQUIRE_OK(dw2b.upload(dev, st, w2b));
        REQUIRE_OK(dw2q.alloc(dev, uint64_t(N2) * K2));
        REQUIRE_OK(ds2.alloc(dev, uint64_t(N2) * 4u));
        REQUIRE_OK(dw3b.upload(dev, st, w3b));
        REQUIRE_OK(dw3q.alloc(dev, uint64_t(N3) * K3));
        REQUIRE_OK(ds3.alloc(dev, uint64_t(N3) * 4u));
        REQUIRE_OK(launch_nc_fp8_quantize_rows(st, dw2b.view(), dw2q.view(), ds2.view(), N2, K2));
        REQUIRE_OK(launch_nc_fp8_quantize_rows(st, dw3b.view(), dw3q.view(), ds3.view(), N3, K3));

        std::vector<uint8_t> q2, q3;
        std::vector<float>   sc2, sc3;
        REQUIRE_OK(dw2q.download(st, &q2, size_t(N2) * K2));
        REQUIRE_OK(ds2.download(st, &sc2, N2));
        REQUIRE_OK(dw3q.download(st, &q3, size_t(N3) * K3));
        REQUIRE_OK(ds3.download(st, &sc3, N3));

        auto run_gemv = [&](int w4_mode, std::vector<uint16_t>* o0, std::vector<float>* o1, std::vector<uint16_t>* o2,
                            std::vector<float>* o3) -> Status {
            nc_set_gemv_w4_override_for_test(w4_mode);
            DevBuf do0, do1, do2, do3;
            Status s = do0.alloc_sentinel(dev, st, uint64_t(M) * LDC0 * 2u, 0xA5);
            if (!s.ok()) return s;
            s = do1.alloc_sentinel(dev, st, uint64_t(M) * LDC1 * 4u, 0xA5);
            if (!s.ok()) return s;
            s = do2.alloc_sentinel(dev, st, uint64_t(M) * LDC2 * 2u, 0xA5);
            if (!s.ok()) return s;
            s = do3.alloc_sentinel(dev, st, uint64_t(M) * LDC3 * 4u, 0xA5);
            if (!s.ok()) return s;
            NcGemvSeg segs[4] = {
                {dw0.view(), {}, do0.view(), N0, LDC0, false, false, false, {}, 0u},
                {dw1.view(), {}, do1.view(), N1, LDC1, false, false, true, {}, 0u},
                {dw2q.view(), ds2.view(), do2.view(), N2, LDC2, true, false, false, dx2.view(), K2},
                {dw3q.view(), ds3.view(), do3.view(), N3, LDC3, true, false, true, dx3.view(), K3},
            };
            s = launch_nc_gemv(st, dx0.view(), M, K0, segs, 4u);
            nc_set_gemv_w4_override_for_test(-1);
            if (!s.ok()) return s;
            s = do0.download(st, o0, size_t(M) * LDC0);
            if (!s.ok()) return s;
            s = do1.download(st, o1, size_t(M) * LDC1);
            if (!s.ok()) return s;
            s = do2.download(st, o2, size_t(M) * LDC2);
            if (!s.ok()) return s;
            return do3.download(st, o3, size_t(M) * LDC3);
        };

        std::vector<uint16_t> w4_o0, w4_o2, leg_o0, leg_o2;
        std::vector<float>    w4_o1, w4_o3, leg_o1, leg_o3;
        REQUIRE_OK(run_gemv(1, &w4_o0, &w4_o1, &w4_o2, &w4_o3));
        REQUIRE_OK(run_gemv(0, &leg_o0, &leg_o1, &leg_o2, &leg_o3));

        const size_t w4_diff = count_bit_diffs(w4_o0, leg_o0) + count_bit_diffs(w4_o1, leg_o1) +
                               count_bit_diffs(w4_o2, leg_o2) + count_bit_diffs(w4_o3, leg_o3);
        report(w4_diff == 0, "nc_gemv W4 pipelined 0-bit == legacy across 4 mixed segments (diffs=%zu)", w4_diff);

        // Verify padding sentinels untouched when ldc > n
        bool pad_ok = true;
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t c = N0; c < LDC0; ++c) pad_ok = pad_ok && (w4_o0[size_t(m) * LDC0 + c] == 0xA5A5u);
            for (uint32_t c = N1; c < LDC1; ++c) pad_ok = pad_ok && (f2u(w4_o1[size_t(m) * LDC1 + c]) == 0xA5A5A5A5u);
            for (uint32_t c = N2; c < LDC2; ++c) pad_ok = pad_ok && (w4_o2[size_t(m) * LDC2 + c] == 0xA5A5u);
        }

        // FP64 oracle for all 4 segments
        std::vector<uint16_t> a0, a2;
        std::vector<float>    a1, a3;
        std::vector<double>   r0, r1, r2, r3;
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t n = 0; n < N0; ++n) {
                double s = 0.0;
                for (uint32_t k = 0; k < K0; ++k) s += bf2d(x0[size_t(m) * K0 + k]) * bf2d(w0[size_t(n) * K0 + k]);
                a0.push_back(w4_o0[size_t(m) * LDC0 + n]);
                r0.push_back(s);
            }
            for (uint32_t n = 0; n < N1; ++n) {
                double s = 0.0;
                for (uint32_t k = 0; k < K0; ++k) s += bf2d(x0[size_t(m) * K0 + k]) * bf2d(w1[size_t(n) * K0 + k]);
                a1.push_back(w4_o1[size_t(m) * LDC1 + n]);
                r1.push_back(s);
            }
            for (uint32_t n = 0; n < N2; ++n) {
                double s = 0.0;
                for (uint32_t k = 0; k < K2; ++k) s += bf2d(x2[size_t(m) * K2 + k]) * e4m3fn_to_d(q2[size_t(n) * K2 + k]);
                a2.push_back(w4_o2[size_t(m) * LDC2 + n]);
                r2.push_back(s * double(sc2[n]));
            }
            for (uint32_t n = 0; n < N3; ++n) {
                double s = 0.0;
                for (uint32_t k = 0; k < K3; ++k) s += bf2d(x3[size_t(m) * K3 + k]) * e4m3fn_to_d(q3[size_t(n) * K3 + k]);
                a3.push_back(w4_o3[size_t(m) * LDC3 + n]);
                r3.push_back(s * double(sc3[n]));
            }
        }
        const Metrics m0 = cmp_bf16_vs_d(a0, r0);
        const Metrics m1 = cmp_f32_vs_d(a1, r1);
        const Metrics m2 = cmp_bf16_vs_d(a2, r2);
        const Metrics m3 = cmp_f32_vs_d(a3, r3);
        report(pad_ok && m0.max_ulp <= 1 && m1.rel_l2 < 1e-5 && m2.max_ulp <= 1 && m3.rel_l2 < 1e-5,
               "nc_gemv vs FP64 (pad=%d bf16_ulp=%d/%d f32_rel=%.2e/%.2e)", int(pad_ok), m0.max_ulp, m2.max_ulp,
               m1.rel_l2, m3.rel_l2);
    }

    // 4c. launch_nc_argmax_f32 (ties -> lowest id, NaN -> -inf, ld > cols, vec4 & scalar)
    for (std::pair<uint32_t, uint32_t> cl : {std::pair<uint32_t, uint32_t>{1024u, 1032u}, {1021u, 1029u}}) {
        const uint32_t     rows = 5u, cols = cl.first, ld = cl.second;
        const float        nan_v = std::numeric_limits<float>::quiet_NaN();
        const float        ninf  = -std::numeric_limits<float>::infinity();
        std::vector<float> lg(size_t(rows) * ld, -5.0f);
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t c = 0; c < cols; ++c) lg[size_t(r) * ld + c] = rng.unif(-3.0f, 3.0f);
            for (uint32_t c = cols; c < ld; ++c) lg[size_t(r) * ld + c] = 1e9f; // padding must be ignored!
        }
        // Row 0: exact tie at cols 17, 513, 900 -> must pick 17
        lg[17]  = 10.0f;
        lg[513] = 10.0f;
        lg[900] = 10.0f;
        // Row 1: NaNs scattered, unique finite max at 333
        lg[size_t(1u) * ld + 0]   = nan_v;
        lg[size_t(1u) * ld + 512] = nan_v;
        lg[size_t(1u) * ld + 333] = 7.5f;
        // Row 2: all NaN -> id=0, val=-inf
        for (uint32_t c = 0; c < cols; ++c) lg[size_t(2u) * ld + c] = nan_v;
        // Row 3: all -inf except one negative finite at 777
        for (uint32_t c = 0; c < cols; ++c) lg[size_t(3u) * ld + c] = ninf;
        lg[size_t(3u) * ld + 777] = -123.5f;
        // Row 4: all -inf -> id=0, val=-inf
        for (uint32_t c = 0; c < cols; ++c) lg[size_t(4u) * ld + c] = ninf;

        DevBuf dlg, dids, dvals;
        REQUIRE_OK(dlg.upload(dev, st, lg));
        REQUIRE_OK(dids.alloc_sentinel(dev, st, uint64_t(rows) * 4u));
        REQUIRE_OK(dvals.alloc_sentinel(dev, st, uint64_t(rows) * 4u));
        REQUIRE_OK(launch_nc_argmax_f32(st, dlg.view(), rows, cols, ld, dids.view(), dvals.view()));
        std::vector<int32_t> gids;
        std::vector<float>   gvals;
        REQUIRE_OK(dids.download(st, &gids, rows));
        REQUIRE_OK(dvals.download(st, &gvals, rows));

        const bool ok = (gids[0] == 17 && gvals[0] == 10.0f) && (gids[1] == 333 && gvals[1] == 7.5f) &&
                        (gids[2] == 0 && gvals[2] == ninf) && (gids[3] == 777 && gvals[3] == -123.5f) &&
                        (gids[4] == 0 && gvals[4] == ninf);
        report(ok, "nc_argmax_f32 (cols=%u ld=%u) ties/NaN/-inf/padding exact", cols, ld);
    }
}

// =====================================================================================================================
// 4b. INT4-g32 MSE-clipped quantize/dequant & rows-exact decode GEMV (W4 == legacy, G0 R=1..16, mixed-quant batch)
// =====================================================================================================================
void test_int4_g32_kernels(CudaDevice& dev, CudaStream& st) {
    std::printf("\n[4b] INT4-g32 quantize/dequant, rows-exact GEMV (R=1..16, W4==legacy, mixed INT4+FP8+BF16)\n");
    TestRng rng(4042);

    // 4b.1 Quantize & dequant across edge shapes K in {32, 768, 2048, 3072, 6144} + NaN/Inf/zero/outlier optimality
    for (uint32_t cols : {32u, 768u, 2048u, 3072u, 6144u}) {
        const uint32_t        rows = 8u;
        std::vector<uint16_t> w    = rand_bf16(rng, size_t(rows) * cols, -1.5f, 1.5f);
        // Row 0 group 0: all +0 / -0
        for (uint32_t j = 0; j < 32u; ++j) w[j] = (j & 1u) ? uint16_t(0x8000u) : uint16_t(0u);
        // Row 1 group 0: qNaN injected
        w[size_t(1u) * cols + 11u] = 0x7FC0u;
        // Row 2 group 0: +Inf injected
        w[size_t(2u) * cols + 5u] = 0x7F80u;
        // Row 3 group 0: -Inf injected
        w[size_t(3u) * cols + 29u] = 0xFF80u;
        // Row 4 group 0: clustered near midpoints of s=1.00 grid -> MSE-clipped quantizer MUST beat naive min-max!
        w[size_t(4u) * cols + 0u] = f2bf(-1.0f);
        for (uint32_t j = 1u; j < 31u; ++j) w[size_t(4u) * cols + j] = f2bf(0.5625f);
        w[size_t(4u) * cols + 31u] = f2bf(1.4f);

        std::vector<uint8_t>  ref_q;
        std::vector<uint32_t> ref_m;
        int4_quantize_g32_ref(w, rows, cols, &ref_q, &ref_m);

        DevBuf dw, dq, dm, ddeq;
        REQUIRE_OK(dw.upload(dev, st, w));
        REQUIRE_OK(dq.alloc_sentinel(dev, st, uint64_t(rows) * (cols / 2u)));
        REQUIRE_OK(dm.alloc_sentinel(dev, st, uint64_t(rows) * (cols / 32u) * 4u));
        REQUIRE_OK(ddeq.alloc_sentinel(dev, st, uint64_t(rows) * cols * 2u));

        REQUIRE_OK(launch_nc_int4_quantize_g32(st, dw.view(), dq.view(), dm.view(), rows, cols));
        REQUIRE_OK(launch_nc_int4_dequant_bf16(st, dq.view(), dm.view(), ddeq.view(), rows, cols));

        std::vector<uint8_t>  got_q;
        std::vector<uint32_t> got_m;
        std::vector<uint16_t> got_deq;
        REQUIRE_OK(dq.download(st, &got_q, size_t(rows) * (cols / 2u)));
        REQUIRE_OK(dm.download(st, &got_m, size_t(rows) * (cols / 32u)));
        REQUIRE_OK(ddeq.download(st, &got_deq, size_t(rows) * cols));

        const size_t q_diff = count_bit_diffs(got_q, ref_q);
        const size_t m_diff = count_bit_diffs(got_m, ref_m);

        // Verify all-zero / NaN / +Inf / -Inf groups produced exact 0 meta & 0 nibbles
        bool special_zero = true;
        for (uint32_t r = 0; r < 4u; ++r) {
            const size_t g0 = size_t(r) * (cols / 32u);
            if (got_m[g0] != 0u) special_zero = false;
            for (uint32_t b = 0; b < 16u; ++b) {
                if (got_q[g0 * 16u + b] != 0u) special_zero = false;
            }
        }

        // Verify MSE optimality vs naive min-max (s=1.00) on row 4 group 0
        double mse_clipped = 0.0, mse_naive = 0.0;
        {
            double lo = 0.0, hi = 0.0;
            for (uint32_t j = 0; j < 32u; ++j) {
                const double v = bf2d(w[size_t(4u) * cols + j]);
                lo             = std::min(lo, v);
                hi             = std::max(hi, v);
            }
            const float sc1 = bf2f(f2bf(std::fmax(static_cast<float>((hi - lo) / 15.0), 1e-8f)));
            const int   zp1 = std::clamp(static_cast<int>(std::rintf(static_cast<float>(-lo) / sc1)), 0, 15);
            for (uint32_t j = 0; j < 32u; ++j) {
                const double v    = bf2d(w[size_t(4u) * cols + j]);
                const double w_c  = int4_g32_to_d(got_q, got_m, 4u, j, cols);
                const int    q1   = std::clamp(static_cast<int>(std::rintf(static_cast<float>(v) / sc1)) + zp1, 0, 15);
                const double w_n  = double(q1 - zp1) * double(sc1);
                mse_clipped += (w_c - v) * (w_c - v);
                mse_naive += (w_n - v) * (w_n - v);
            }
        }

        // Verify dequant 0-bit match vs CPU reference
        size_t deq_diff = 0;
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t c = 0; c < cols; ++c) {
                const uint16_t want = f2bf(static_cast<float>(int4_g32_to_d(got_q, got_m, r, c, cols)));
                if (got_deq[size_t(r) * cols + c] != want) ++deq_diff;
            }
        }
        report(q_diff == 0 && m_diff == 0 && special_zero && mse_clipped < mse_naive && deq_diff == 0,
               "int4_g32 quant/dequant (K=%u) 0-bit & MSE-opt (q=%zu m=%zu deq=%zu mse=%.3e<%.3e)", cols, q_diff,
               m_diff, deq_diff, mse_clipped, mse_naive);
    }

    // 4b.2 INT4-g32 GEMV: FP64 accuracy, 0-bit rows-exact R=1 == R=2,4,8,16, W4 == legacy, out_f32, ldc > N
    for (uint32_t K : {32u, 768u, 3072u, 6144u}) {
        const uint32_t N = 40u, LDC = 48u;
        const auto     x_all = rand_bf16(rng, size_t(16u) * K, -0.4f, 0.4f);
        const auto     w_bf  = rand_bf16(rng, size_t(N) * K, -0.3f, 0.3f);

        DevBuf dw_bf, dq, dm, dx_all;
        REQUIRE_OK(dw_bf.upload(dev, st, w_bf));
        REQUIRE_OK(dq.alloc(dev, uint64_t(N) * (K / 2u)));
        REQUIRE_OK(dm.alloc(dev, uint64_t(N) * (K / 32u) * 4u));
        REQUIRE_OK(launch_nc_int4_quantize_g32(st, dw_bf.view(), dq.view(), dm.view(), N, K));
        REQUIRE_OK(dx_all.upload(dev, st, x_all));

        std::vector<uint8_t>  hq;
        std::vector<uint32_t> hm;
        REQUIRE_OK(dq.download(st, &hq, size_t(N) * (K / 2u)));
        REQUIRE_OK(dm.download(st, &hm, size_t(N) * (K / 32u)));

        // Compute R=1 reference for all 16 rows (both BF16 and F32 outputs)
        std::vector<uint16_t> r1_bf(size_t(16u) * N);
        std::vector<float>    r1_f32(size_t(16u) * N);
        DevBuf                do1_bf, do1_f32;
        REQUIRE_OK(do1_bf.alloc_sentinel(dev, st, uint64_t(LDC) * 2u, 0x5A));
        REQUIRE_OK(do1_f32.alloc_sentinel(dev, st, uint64_t(LDC) * 4u, 0x5A));
        for (uint32_t t = 0; t < 16u; ++t) {
            NcGemvSeg s_bf{};
            s_bf.w        = dq.view();
            s_bf.scale    = dm.view();
            s_bf.out      = do1_bf.view();
            s_bf.n        = N;
            s_bf.ldc      = LDC;
            s_bf.int4_g32 = true;
            NcGemvSeg s_f32 = s_bf;
            s_f32.out       = do1_f32.view();
            s_f32.out_f32   = true;
            NcGemvSeg pair[2] = {s_bf, s_f32};
            REQUIRE_OK(launch_nc_gemv(st, dx_all.view(uint64_t(t) * K * 2u, uint64_t(K) * 2u), 1u, K, pair, 2u));
            std::vector<uint16_t> ob;
            std::vector<float>    of;
            REQUIRE_OK(do1_bf.download(st, &ob, LDC));
            REQUIRE_OK(do1_f32.download(st, &of, LDC));
            std::copy(ob.begin(), ob.begin() + N, r1_bf.begin() + size_t(t) * N);
            std::copy(of.begin(), of.begin() + N, r1_f32.begin() + size_t(t) * N);
        }

        // Check R in {2, 4, 8, 16} for BOTH W4 and legacy -> 0-bit match vs R=1 and padding untouched
        size_t g0_diffs = 0, w4_diffs = 0;
        bool   pad_ok = true;
        for (uint32_t R : {2u, 4u, 8u, 16u}) {
            DevBuf do_w4_bf, do_w4_f32, do_lg_bf, do_lg_f32;
            REQUIRE_OK(do_w4_bf.alloc_sentinel(dev, st, uint64_t(R) * LDC * 2u, 0x5A));
            REQUIRE_OK(do_w4_f32.alloc_sentinel(dev, st, uint64_t(R) * LDC * 4u, 0x5A));
            REQUIRE_OK(do_lg_bf.alloc_sentinel(dev, st, uint64_t(R) * LDC * 2u, 0x5A));
            REQUIRE_OK(do_lg_f32.alloc_sentinel(dev, st, uint64_t(R) * LDC * 4u, 0x5A));

            auto run_mode = [&](int mode, int rw_ov, DevBuf& dbf, DevBuf& df32) -> Status {
                nc_set_gemv_w4_override_for_test(mode);
                nc_set_gemv_w4_rw_override_for_test(rw_ov);
                NcGemvSeg segs[2]{};
                segs[0].w        = dq.view();
                segs[0].scale    = dm.view();
                segs[0].out      = dbf.view();
                segs[0].n        = N;
                segs[0].ldc      = LDC;
                segs[0].int4_g32 = true;
                segs[1]          = segs[0];
                segs[1].out      = df32.view();
                segs[1].out_f32  = true;
                const Status st_g = launch_nc_gemv(st, dx_all.view(0u, uint64_t(R) * K * 2u), R, K, segs, 2u);
                nc_set_gemv_w4_rw_override_for_test(-1);
                nc_set_gemv_w4_override_for_test(-1);
                return st_g;
            };
            const std::vector<int> rws_to_test = (R <= 4u) ? std::vector<int>{-1, 2, 4} : std::vector<int>{-1, 2};
            REQUIRE_OK(run_mode(0, -1, do_lg_bf, do_lg_f32));
            std::vector<uint16_t> lgb;
            std::vector<float>    lgf;
            REQUIRE_OK(do_lg_bf.download(st, &lgb, size_t(R) * LDC));
            REQUIRE_OK(do_lg_f32.download(st, &lgf, size_t(R) * LDC));

            for (int rw_test : rws_to_test) {
                REQUIRE_OK(do_w4_bf.alloc_sentinel(dev, st, uint64_t(R) * LDC * 2u, 0x5A));
                REQUIRE_OK(do_w4_f32.alloc_sentinel(dev, st, uint64_t(R) * LDC * 4u, 0x5A));
                REQUIRE_OK(run_mode(1, rw_test, do_w4_bf, do_w4_f32));

                std::vector<uint16_t> w4b;
                std::vector<float>    w4f;
                REQUIRE_OK(do_w4_bf.download(st, &w4b, size_t(R) * LDC));
                REQUIRE_OK(do_w4_f32.download(st, &w4f, size_t(R) * LDC));
                w4_diffs += count_bit_diffs(w4b, lgb) + count_bit_diffs(w4f, lgf);
                for (uint32_t t = 0; t < R; ++t) {
                    for (uint32_t n = 0; n < N; ++n) {
                        if (w4b[size_t(t) * LDC + n] != r1_bf[size_t(t) * N + n]) ++g0_diffs;
                        if (f2u(w4f[size_t(t) * LDC + n]) != f2u(r1_f32[size_t(t) * N + n])) ++g0_diffs;
                    }
                    for (uint32_t c = N; c < LDC; ++c) {
                        pad_ok = pad_ok && (w4b[size_t(t) * LDC + c] == 0x5A5Au) &&
                                 (f2u(w4f[size_t(t) * LDC + c]) == 0x5A5A5A5Au);
                    }
                }
            }
        }

        // FP64 oracle accuracy check on row 0..3
        std::vector<uint16_t> act_bf;
        std::vector<float>    act_f32;
        std::vector<double>   ref_d;
        for (uint32_t t = 0; t < 4u; ++t) {
            for (uint32_t n = 0; n < N; ++n) {
                double acc = 0.0;
                for (uint32_t k = 0; k < K; ++k) {
                    acc += bf2d(x_all[size_t(t) * K + k]) * int4_g32_to_d(hq, hm, n, k, K);
                }
                act_bf.push_back(r1_bf[size_t(t) * N + n]);
                act_f32.push_back(r1_f32[size_t(t) * N + n]);
                ref_d.push_back(acc);
            }
        }
        const Metrics mb = cmp_bf16_vs_d(act_bf, ref_d);
        const Metrics mf = cmp_f32_vs_d(act_f32, ref_d);
        report(g0_diffs == 0 && w4_diffs == 0 && pad_ok && mb.nonfinite == 0 && mb.max_ulp <= 1 && mf.nonfinite == 0 &&
                   mf.rel_l2 < 1e-5,
               "int4_g32 GEMV (K=%u) G0 R=1..16 & W4==legacy & FP64 (g0=%zu w4=%zu ulp=%d f32_rel=%.2e)", K, g0_diffs,
               w4_diffs, mb.max_ulp, mf.rel_l2);
    }

    // 4b.3 Mixed-quant segment batch (INT4-g32 + FP8 + BF16 in ONE launch == separate calls 0-bit exact)
    {
        const uint32_t M = 4u, K = 1536u, K_alt = 512u;
        const uint32_t Nq = 32u, Nk = 48u, Nv = 40u, C_qkv = Nq + Nk + Nv;
        const uint32_t Nfp8 = 36u, Nbf = 28u, Nlm = 44u;

        const auto x0   = rand_bf16(rng, size_t(M) * K, -0.4f, 0.4f);
        const auto xalt = rand_bf16(rng, size_t(M) * K_alt, -0.4f, 0.4f);
        const auto wq_b = rand_bf16(rng, size_t(Nq) * K, -0.3f, 0.3f);
        const auto wk_b = rand_bf16(rng, size_t(Nk) * K, -0.3f, 0.3f);
        const auto wv_b = rand_bf16(rng, size_t(Nv) * K, -0.3f, 0.3f);
        const auto wf_b = rand_bf16(rng, size_t(Nfp8) * K_alt, -0.3f, 0.3f);
        const auto wb_b = rand_bf16(rng, size_t(Nbf) * K, -0.3f, 0.3f);
        const auto wl_b = rand_bf16(rng, size_t(Nlm) * K_alt, -0.3f, 0.3f);

        DevBuf dx0, dxalt, dwqb, dwkb, dwvb, dwfb, dwbb, dwlb;
        DevBuf dqq, dqm, dkq, dkm, dvq, dvm, dfq, dfs, dlq, dlm;
        REQUIRE_OK(dx0.upload(dev, st, x0));
        REQUIRE_OK(dxalt.upload(dev, st, xalt));
        REQUIRE_OK(dwqb.upload(dev, st, wq_b));
        REQUIRE_OK(dwkb.upload(dev, st, wk_b));
        REQUIRE_OK(dwvb.upload(dev, st, wv_b));
        REQUIRE_OK(dwfb.upload(dev, st, wf_b));
        REQUIRE_OK(dwbb.upload(dev, st, wb_b));
        REQUIRE_OK(dwlb.upload(dev, st, wl_b));

        REQUIRE_OK(dqq.alloc(dev, uint64_t(Nq) * (K / 2u)));
        REQUIRE_OK(dqm.alloc(dev, uint64_t(Nq) * (K / 32u) * 4u));
        REQUIRE_OK(dkq.alloc(dev, uint64_t(Nk) * (K / 2u)));
        REQUIRE_OK(dkm.alloc(dev, uint64_t(Nk) * (K / 32u) * 4u));
        REQUIRE_OK(dvq.alloc(dev, uint64_t(Nv) * (K / 2u)));
        REQUIRE_OK(dvm.alloc(dev, uint64_t(Nv) * (K / 32u) * 4u));
        REQUIRE_OK(dfq.alloc(dev, uint64_t(Nfp8) * K_alt));
        REQUIRE_OK(dfs.alloc(dev, uint64_t(Nfp8) * 4u));
        REQUIRE_OK(dlq.alloc(dev, uint64_t(Nlm) * (K_alt / 2u)));
        REQUIRE_OK(dlm.alloc(dev, uint64_t(Nlm) * (K_alt / 32u) * 4u));

        REQUIRE_OK(launch_nc_int4_quantize_g32(st, dwqb.view(), dqq.view(), dqm.view(), Nq, K));
        REQUIRE_OK(launch_nc_int4_quantize_g32(st, dwkb.view(), dkq.view(), dkm.view(), Nk, K));
        REQUIRE_OK(launch_nc_int4_quantize_g32(st, dwvb.view(), dvq.view(), dvm.view(), Nv, K));
        REQUIRE_OK(launch_nc_fp8_quantize_rows(st, dwfb.view(), dfq.view(), dfs.view(), Nfp8, K_alt));
        REQUIRE_OK(launch_nc_int4_quantize_g32(st, dwlb.view(), dlq.view(), dlm.view(), Nlm, K_alt));

        DevBuf mix_qkv, mix_fp8, mix_bf, mix_lm;
        DevBuf sep_qkv, sep_fp8, sep_bf, sep_lm;
        REQUIRE_OK(mix_qkv.alloc_sentinel(dev, st, uint64_t(M) * C_qkv * 2u, 0xCC));
        REQUIRE_OK(mix_fp8.alloc_sentinel(dev, st, uint64_t(M) * Nfp8 * 2u, 0xCC));
        REQUIRE_OK(mix_bf.alloc_sentinel(dev, st, uint64_t(M) * Nbf * 2u, 0xCC));
        REQUIRE_OK(mix_lm.alloc_sentinel(dev, st, uint64_t(M) * Nlm * 4u, 0xCC));
        REQUIRE_OK(sep_qkv.alloc_sentinel(dev, st, uint64_t(M) * C_qkv * 2u, 0xCC));
        REQUIRE_OK(sep_fp8.alloc_sentinel(dev, st, uint64_t(M) * Nfp8 * 2u, 0xCC));
        REQUIRE_OK(sep_bf.alloc_sentinel(dev, st, uint64_t(M) * Nbf * 2u, 0xCC));
        REQUIRE_OK(sep_lm.alloc_sentinel(dev, st, uint64_t(M) * Nlm * 4u, 0xCC));

        auto build_segs = [&](DevBuf& o_qkv, DevBuf& o_fp8, DevBuf& o_bf, DevBuf& o_lm) {
            std::array<NcGemvSeg, 6> s{};
            s[0].w = dqq.view(); s[0].scale = dqm.view(); s[0].out = o_qkv.view();                         s[0].n = Nq;   s[0].ldc = C_qkv; s[0].int4_g32 = true;
            s[1].w = dfq.view(); s[1].scale = dfs.view(); s[1].out = o_fp8.view();                         s[1].n = Nfp8; s[1].fp8 = true;  s[1].x = dxalt.view(); s[1].k = K_alt;
            s[2].w = dkq.view(); s[2].scale = dkm.view(); s[2].out = o_qkv.view(uint64_t(Nq) * 2u);        s[2].n = Nk;   s[2].ldc = C_qkv; s[2].int4_g32 = true;
            s[3].w = dwbb.view();                         s[3].out = o_bf.view();                          s[3].n = Nbf;
            s[4].w = dvq.view(); s[4].scale = dvm.view(); s[4].out = o_qkv.view(uint64_t(Nq + Nk) * 2u);   s[4].n = Nv;   s[4].ldc = C_qkv; s[4].int4_g32 = true;
            s[5].w = dlq.view(); s[5].scale = dlm.view(); s[5].out = o_lm.view();                          s[5].n = Nlm;  s[5].int4_g32 = true; s[5].out_f32 = true; s[5].x = dxalt.view(); s[5].k = K_alt;
            return s;
        };

        const auto segs_mix = build_segs(mix_qkv, mix_fp8, mix_bf, mix_lm);
        const auto segs_sep = build_segs(sep_qkv, sep_fp8, sep_bf, sep_lm);
        REQUIRE_OK(launch_nc_gemv(st, dx0.view(), M, K, segs_mix.data(), 6u));
        for (uint32_t i = 0; i < 6u; ++i) REQUIRE_OK(launch_nc_gemv(st, dx0.view(), M, K, &segs_sep[i], 1u));

        std::vector<uint16_t> mq, sq, mf, sf, mb, sb;
        std::vector<float>    ml, sl;
        REQUIRE_OK(mix_qkv.download(st, &mq, size_t(M) * C_qkv));
        REQUIRE_OK(sep_qkv.download(st, &sq, size_t(M) * C_qkv));
        REQUIRE_OK(mix_fp8.download(st, &mf, size_t(M) * Nfp8));
        REQUIRE_OK(sep_fp8.download(st, &sf, size_t(M) * Nfp8));
        REQUIRE_OK(mix_bf.download(st, &mb, size_t(M) * Nbf));
        REQUIRE_OK(sep_bf.download(st, &sb, size_t(M) * Nbf));
        REQUIRE_OK(mix_lm.download(st, &ml, size_t(M) * Nlm));
        REQUIRE_OK(sep_lm.download(st, &sl, size_t(M) * Nlm));
        const size_t mix_diff = count_bit_diffs(mq, sq) + count_bit_diffs(mf, sf) + count_bit_diffs(mb, sb) +
                                count_bit_diffs(ml, sl);
        report(mix_diff == 0, "nc_gemv mixed-quant (INT4+FP8+BF16, strided qkv, out_f32) 0-bit == separate (diffs=%zu)",
               mix_diff);

        // Validation guards: fp8 && int4_g32 rejected; K % 32 != 0 rejected; invalid meta size rejected
        NcGemvSeg bad_both = segs_mix[0];
        bad_both.fp8       = true;
        const Status st_both = launch_nc_gemv(st, dx0.view(), M, K, &bad_both, 1u);
        NcGemvSeg bad_k = segs_mix[0];
        bad_k.k         = 48u;
        const Status st_k = launch_nc_gemv(st, dx0.view(), M, K, &bad_k, 1u);
        NcGemvSeg bad_meta = segs_mix[0];
        bad_meta.scale     = dqm.view(0u, 4u);
        const Status st_meta = launch_nc_gemv(st, dx0.view(), M, K, &bad_meta, 1u);
        const Status st_qk   = launch_nc_int4_quantize_g32(st, dwqb.view(), dqq.view(), dqm.view(), Nq, 48u);
        report(!st_both.ok() && !st_k.ok() && !st_meta.ok() && !st_qk.ok(),
               "int4_g32 validation rejects fp8+int4, K%%32!=0, and short meta");
    }
}

// =====================================================================================================================
// 4c. 2-bit symmetric quantization & MTP draft lm_head screener + exact INT4-g32 rescorer
// =====================================================================================================================
void test_int2_screen_kernels(CudaDevice& dev, CudaStream& st) {
    std::printf("\n[4c] 2-bit symmetric quantize & MTP draft lm_head screener + exact INT4-g32 rescorer\n");
    TestRng rng(4096);

    // 4c.1 launch_nc_int2_quantize_rows: exact levels {-3,-1,+1,+3}, NaN/Inf/zero -> 0, exact CPU ref match
    for (uint32_t K : {64u, 768u, 3072u}) {
        const uint32_t        rows = 8u;
        std::vector<uint16_t> w    = rand_bf16(rng, size_t(rows) * K, -1.5f, 1.5f);
        // Row 0: all +0 / -0 -> scale=0, codes=0
        for (uint32_t c = 0u; c < K; ++c) w[c] = (c & 1u) ? uint16_t(0x8000u) : uint16_t(0u);
        // Row 1: qNaN injected -> scale=0, codes=0
        w[size_t(1u) * K + 19u] = 0x7FC0u;
        // Row 2: +Inf injected -> scale=0, codes=0
        w[size_t(2u) * K + 3u] = 0x7F80u;
        // Row 3: -Inf injected -> scale=0, codes=0
        w[size_t(3u) * K + K - 1u] = 0xFF80u;
        // Row 4: exact threshold / boundary values with amax = 3.0 -> scale = 1.0
        for (uint32_t c = 0u; c < K; ++c) w[size_t(4u) * K + c] = f2bf(0.0f);
        w[size_t(4u) * K + 0u] = f2bf(-3.0f);   // v = -3.0 -> code 0
        w[size_t(4u) * K + 1u] = f2bf(-2.0625f);// v < -2   -> code 0
        w[size_t(4u) * K + 2u] = f2bf(-2.0f);   // v == -2  -> code 1
        w[size_t(4u) * K + 3u] = f2bf(-0.0625f);// v < 0    -> code 1
        w[size_t(4u) * K + 4u] = f2bf(0.0f);    // v == 0   -> code 2
        w[size_t(4u) * K + 5u] = f2bf(1.9375f); // v < 2    -> code 2
        w[size_t(4u) * K + 6u] = f2bf(2.0f);    // v == 2   -> code 3
        w[size_t(4u) * K + 7u] = f2bf(3.0f);    // v == 3   -> code 3

        std::vector<uint8_t> ref_q;
        std::vector<float>   ref_s;
        int2_quantize_rows_ref(w, rows, K, &ref_q, &ref_s);

        DevBuf dw, dq, ds;
        REQUIRE_OK(dw.upload(dev, st, w));
        REQUIRE_OK(dq.alloc_sentinel(dev, st, uint64_t(rows) * (K / 4u)));
        REQUIRE_OK(ds.alloc_sentinel(dev, st, uint64_t(rows) * 4u));
        REQUIRE_OK(launch_nc_int2_quantize_rows(st, dw.view(), dq.view(), ds.view(), rows, K));

        std::vector<uint8_t> got_q;
        std::vector<float>   got_s;
        REQUIRE_OK(dq.download(st, &got_q, size_t(rows) * (K / 4u)));
        REQUIRE_OK(ds.download(st, &got_s, rows));

        const size_t q_diff = count_bit_diffs(got_q, ref_q);
        const size_t s_diff = count_bit_diffs(got_s, ref_s);
        bool         special_zero = true;
        for (uint32_t r = 0u; r < 4u; ++r) {
            if (got_s[r] != 0.0f) special_zero = false;
            for (uint32_t b = 0u; b < K / 4u; ++b) {
                if (got_q[size_t(r) * (K / 4u) + b] != 0u) special_zero = false;
            }
        }
        // Row 4 bytes 0 & 1: codes [0,0,1,1] = 0b11'01'00'00 -> wait: c0=0,c1=0,c2=1,c3=1 => (0)|(0<<2)|(1<<4)|(1<<6)=0x50
        // and c4=2,c5=2,c6=3,c7=3 => (2)|(2<<2)|(3<<4)|(3<<6) = 2+8+48+192 = 0xFA.
        const uint8_t r4b0 = got_q[size_t(4u) * (K / 4u) + 0u];
        const uint8_t r4b1 = got_q[size_t(4u) * (K / 4u) + 1u];
        const bool    thresh_ok = (got_s[4] == 1.0f && r4b0 == 0x50u && r4b1 == 0xFAu);
        report(q_diff == 0 && s_diff == 0 && special_zero && thresh_ok,
               "nc_int2_quantize_rows (K=%u) 0-bit exact + NaN/Inf/zero/levels (q=%zu s=%zu thresh=%d)", K, q_diff,
               s_diff, int(thresh_ok));
    }

    // 4c.2 launch_nc_lmhead_screen_int4_draft: top-1 recall >= 99% vs full INT4 GEMV+argmax, exact rescore logit
    struct ScreenCfg {
        uint32_t V;
        uint32_t K;
        uint32_t rows;
        uint32_t iters;
    };
    const ScreenCfg cfgs[] = {
        {4096u, 768u, 1u, 100u},
        {4096u, 768u, 4u, 25u},
        {16384u, 3072u, 1u, 100u},
        {16384u, 3072u, 4u, 25u},
    };
    for (const ScreenCfg& sc : cfgs) {
        const auto w_bf = rand_bf16(rng, size_t(sc.V) * sc.K, -0.3f, 0.3f);
        DevBuf     dw, dq2, ds2, dq4, dm4, dws, dlogits, dref_ids, dref_vals, dscr_ids, dscr_vals;
        REQUIRE_OK(dw.upload(dev, st, w_bf));
        REQUIRE_OK(dq2.alloc(dev, uint64_t(sc.V) * (sc.K / 4u)));
        REQUIRE_OK(ds2.alloc(dev, uint64_t(sc.V) * 4u));
        REQUIRE_OK(dq4.alloc(dev, uint64_t(sc.V) * (sc.K / 2u)));
        REQUIRE_OK(dm4.alloc(dev, uint64_t(sc.V) * (sc.K / 32u) * 4u));
        REQUIRE_OK(launch_nc_int2_quantize_rows(st, dw.view(), dq2.view(), ds2.view(), sc.V, sc.K));
        REQUIRE_OK(launch_nc_int4_quantize_g32(st, dw.view(), dq4.view(), dm4.view(), sc.V, sc.K));

        const uint64_t ws_bytes = nc_lmhead_screen_workspace_bytes(sc.rows, kNcLmHeadScreenMaxCtas);
        REQUIRE_OK(dws.alloc_sentinel(dev, st, ws_bytes));
        REQUIRE_OK(dlogits.alloc(dev, uint64_t(sc.rows) * sc.V * 4u));
        REQUIRE_OK(dref_ids.alloc(dev, uint64_t(sc.rows) * 4u));
        REQUIRE_OK(dref_vals.alloc(dev, uint64_t(sc.rows) * 4u));
        REQUIRE_OK(dscr_ids.alloc(dev, uint64_t(sc.rows) * 4u));
        REQUIRE_OK(dscr_vals.alloc(dev, uint64_t(sc.rows) * 4u));

        uint32_t total_q = 0u, exact_top1 = 0u;
        size_t   rescore_bit_diffs = 0u, oob_ids = 0u;
        for (uint32_t it = 0u; it < sc.iters; ++it) {
            const auto x = rand_bf16(rng, size_t(sc.rows) * sc.K, -0.4f, 0.4f);
            DevBuf     dx;
            REQUIRE_OK(dx.upload(dev, st, x));

            NcGemvSeg seg{};
            seg.w        = dq4.view();
            seg.scale    = dm4.view();
            seg.out      = dlogits.view();
            seg.n        = sc.V;
            seg.int4_g32 = true;
            seg.out_f32  = true;
            REQUIRE_OK(launch_nc_gemv(st, dx.view(), sc.rows, sc.K, &seg, 1u));
            REQUIRE_OK(launch_nc_argmax_f32(st, dlogits.view(), sc.rows, sc.V, sc.V, dref_ids.view(), dref_vals.view()));
            REQUIRE_OK(launch_nc_lmhead_screen_int4_draft(st, dx.view(), dq2.view(), ds2.view(), dq4.view(), dm4.view(),
                                                          dws.view(), dscr_ids.view(), dscr_vals.view(), sc.rows, sc.V,
                                                          sc.K));

            std::vector<int32_t> ref_ids, scr_ids;
            std::vector<float>   ref_vals, scr_vals, logits;
            REQUIRE_OK(dref_ids.download(st, &ref_ids, sc.rows));
            REQUIRE_OK(dref_vals.download(st, &ref_vals, sc.rows));
            REQUIRE_OK(dscr_ids.download(st, &scr_ids, sc.rows));
            REQUIRE_OK(dscr_vals.download(st, &scr_vals, sc.rows));
            REQUIRE_OK(dlogits.download(st, &logits, size_t(sc.rows) * sc.V));

            for (uint32_t m = 0u; m < sc.rows; ++m) {
                ++total_q;
                if (scr_ids[m] < 0 || static_cast<uint32_t>(scr_ids[m]) >= sc.V) {
                    ++oob_ids;
                    continue;
                }
                const float exact_logit = logits[size_t(m) * sc.V + static_cast<size_t>(scr_ids[m])];
                if (f2u(scr_vals[m]) != f2u(exact_logit)) ++rescore_bit_diffs;
                if (scr_ids[m] == ref_ids[m] && f2u(scr_vals[m]) == f2u(ref_vals[m])) ++exact_top1;
            }
        }
        const double recall = double(exact_top1) / double(total_q);
        report(oob_ids == 0u && rescore_bit_diffs == 0u && recall >= 0.99,
               "nc_lmhead_screen_int4_draft (V=%u K=%u rows=%u) recall=%.2f%% (%u/%u) rescore_diffs=%zu oob=%zu",
               sc.V, sc.K, sc.rows, 100.0 * recall, exact_top1, total_q, rescore_bit_diffs, oob_ids);
    }

    // 4c.3 Edge cases: exact tie-breaking (lowest id wins), all-zero weights, NaN x -> (0, -inf), small V, validation
    {
        const uint32_t        V = 300u, K = 64u, rows = 3u;
        std::vector<uint16_t> w(size_t(V) * K, f2bf(0.0f));
        // Rows 17, 130, 290 share identical strong positive weights -> row 17 MUST win exact tie!
        for (uint32_t r : {17u, 130u, 290u}) {
            for (uint32_t c = 0u; c < K; ++c) w[size_t(r) * K + c] = f2bf(1.0f);
        }
        std::vector<uint16_t> x(size_t(rows) * K, f2bf(0.0f));
        // Row 0 of x: +1.0 -> exact 3-way tie at {17, 130, 290} -> id=17
        for (uint32_t c = 0u; c < K; ++c) x[c] = f2bf(1.0f);
        // Row 1 of x: all 0.0 -> all logits 0.0 -> exact tie across 0..V-1 -> id=0, val=0.0f
        // Row 2 of x: NaN injected -> all logits NaN -> id=0, val=-inf
        x[size_t(2u) * K + 5u] = 0x7FC0u;

        DevBuf dw, dq2, ds2, dq4, dm4, dx, dws, dids, dvals;
        REQUIRE_OK(dw.upload(dev, st, w));
        REQUIRE_OK(dq2.alloc(dev, uint64_t(V) * (K / 4u)));
        REQUIRE_OK(ds2.alloc(dev, uint64_t(V) * 4u));
        REQUIRE_OK(dq4.alloc(dev, uint64_t(V) * (K / 2u)));
        REQUIRE_OK(dm4.alloc(dev, uint64_t(V) * (K / 32u) * 4u));
        REQUIRE_OK(launch_nc_int2_quantize_rows(st, dw.view(), dq2.view(), ds2.view(), V, K));
        REQUIRE_OK(launch_nc_int4_quantize_g32(st, dw.view(), dq4.view(), dm4.view(), V, K));
        REQUIRE_OK(dx.upload(dev, st, x));
        REQUIRE_OK(dws.alloc_sentinel(dev, st, nc_lmhead_screen_workspace_bytes(rows, kNcLmHeadScreenMaxCtas)));
        REQUIRE_OK(dids.alloc_sentinel(dev, st, uint64_t(rows) * 4u));
        REQUIRE_OK(dvals.alloc_sentinel(dev, st, uint64_t(rows) * 4u));

        REQUIRE_OK(launch_nc_lmhead_screen_int4_draft(st, dx.view(), dq2.view(), ds2.view(), dq4.view(), dm4.view(),
                                                      dws.view(), dids.view(), dvals.view(), rows, V, K));
        std::vector<int32_t> gids;
        std::vector<float>   gvals;
        REQUIRE_OK(dids.download(st, &gids, rows));
        REQUIRE_OK(dvals.download(st, &gvals, rows));

        const float ninf     = -std::numeric_limits<float>::infinity();
        const bool  ties_ok  = (gids[0] == 17 && gvals[0] > 60.0f) && (gids[1] == 0 && gvals[1] == 0.0f) &&
                               (gids[2] == 0 && f2u(gvals[2]) == f2u(ninf));
        const Status st_r5   = launch_nc_lmhead_screen_int4_draft(st, dx.view(), dq2.view(), ds2.view(), dq4.view(),
                                                                  dm4.view(), dws.view(), dids.view(), dvals.view(),
                                                                  5u, V, K);
        const Status st_k32  = launch_nc_lmhead_screen_int4_draft(st, dx.view(), dq2.view(), ds2.view(), dq4.view(),
                                                                  dm4.view(), dws.view(), dids.view(), dvals.view(),
                                                                  1u, V, 32u);
        const Status st_ws   = launch_nc_lmhead_screen_int4_draft(st, dx.view(), dq2.view(), ds2.view(), dq4.view(),
                                                                  dm4.view(), dws.view(0u, 16u), dids.view(),
                                                                  dvals.view(), rows, V, K);
        const Status st_q64  = launch_nc_int2_quantize_rows(st, dw.view(), dq2.view(), ds2.view(), V, 32u);
        report(ties_ok && !st_r5.ok() && !st_k32.ok() && !st_ws.ok() && !st_q64.ok(),
               "nc_lmhead_screen_int4_draft ties/zero/NaN & validation guards exact (ties=%d)", int(ties_ok));
    }
}

// =====================================================================================================================
// 5. Clamped ReLU^2, Router Top-K, MXFP4 dequant, MoE SIMT / small-dedup / grouped MMA
// =====================================================================================================================
void test_moe_kernels(CudaDevice& dev, CudaStream& st) {
    std::printf("\n[5] Clamped ReLU^2, Router Top-K, MXFP4 Dequant & MoE (SIMT, small-dedup, grouped MMA)\n");
    TestRng rng(5005);

    // 5a. nc_clamped_relu2_bf16
    {
        const uint64_t        n     = 1031u;
        const float           clamp = 16.0f;
        std::vector<uint16_t> in    = rand_bf16(rng, size_t(n), -30.0f, 30.0f);
        in[0]                       = f2bf(0.0f);
        in[1]                       = f2bf(-0.0f);
        in[2]                       = f2bf(-100.0f);
        in[3]                       = f2bf(100.0f);
        DevBuf din, dout;
        REQUIRE_OK(din.upload(dev, st, in));
        REQUIRE_OK(dout.alloc_sentinel(dev, st, n * 2u));
        REQUIRE_OK(nc_clamped_relu2_bf16(st, din.view(), dout.view(), n, clamp));
        std::vector<uint16_t> got;
        REQUIRE_OK(dout.download(st, &got, size_t(n)));
        std::vector<double> ref(static_cast<size_t>(n));
        for (size_t i = 0; i < size_t(n); ++i) ref[i] = crelu2_d(bf2d(in[i]), double(clamp));
        const Metrics m = cmp_bf16_vs_d(got, ref);
        report(m.nonfinite == 0 && m.max_ulp <= 1, "nc_clamped_relu2_bf16 vs FP64 (max_ulp=%d max_abs=%.3e)",
               m.max_ulp, m.max_abs);
    }

    // 5b. nc_moe_router_topk (score & logits bias spaces + exact tie-breaking)
    for (bool bias_on_logits : {false, true}) {
        const uint32_t     T = 4u, E = 512u, topk = 10u;
        const float        rscale = 3.16f;
        std::vector<float> lg     = rand_f32(rng, size_t(T) * E, -2.0f, 2.0f);
        std::vector<float> bias   = rand_f32(rng, E, -0.05f, 0.05f);
        // Row 3: craft exact 4-way tie at experts {100, 5, 300, 12} above all others.
        for (uint32_t e = 0; e < E; ++e) lg[size_t(3u) * E + e] = -5.0f;
        for (uint32_t e : {100u, 5u, 300u, 12u}) {
            lg[size_t(3u) * E + e] = 2.0f;
            bias[e]                = 0.0f;
        }
        DevBuf dlg, db, dids, dwts;
        REQUIRE_OK(dlg.upload(dev, st, lg));
        REQUIRE_OK(db.upload(dev, st, bias));
        REQUIRE_OK(dids.alloc_sentinel(dev, st, uint64_t(T) * topk * 4u));
        REQUIRE_OK(dwts.alloc_sentinel(dev, st, uint64_t(T) * topk * 4u));
        REQUIRE_OK(nc_moe_router_topk(st, dlg.view(), db.view(), dids.view(), dwts.view(), T, E, topk, rscale,
                                      bias_on_logits));
        std::vector<int32_t> gids;
        std::vector<float>   gwts;
        REQUIRE_OK(dids.download(st, &gids, size_t(T) * topk));
        REQUIRE_OK(dwts.download(st, &gwts, size_t(T) * topk));

        bool   ids_ok = true;
        double w_err  = 0.0;
        for (uint32_t t = 0; t < T; ++t) {
            std::vector<uint32_t> idx(E);
            std::iota(idx.begin(), idx.end(), 0u);
            auto key_of = [&](uint32_t e) -> double {
                const double x = double(lg[size_t(t) * E + e]);
                const double b = double(bias[e]);
                return (bias_on_logits ? x : sigmoid_d(x)) + b;
            };
            std::sort(idx.begin(), idx.end(), [&](uint32_t a, uint32_t b) {
                const double ka = key_of(a), kb = key_of(b);
                if (ka != kb) return ka > kb;
                return a < b;
            });
            double sum = 0.0;
            for (uint32_t k = 0; k < topk; ++k) sum += sigmoid_d(double(lg[size_t(t) * E + idx[k]]));
            for (uint32_t k = 0; k < topk; ++k) {
                if (gids[size_t(t) * topk + k] != int32_t(idx[k])) ids_ok = false;
                const double w = sigmoid_d(double(lg[size_t(t) * E + idx[k]])) / sum * double(rscale);
                w_err          = std::max(w_err, std::abs(double(gwts[size_t(t) * topk + k]) - w));
            }
        }
        const bool tie_ok = (gids[size_t(3u) * topk + 0] == 5 && gids[size_t(3u) * topk + 1] == 12 &&
                             gids[size_t(3u) * topk + 2] == 100 && gids[size_t(3u) * topk + 3] == 300);
        report(ids_ok && tie_ok && w_err < 1e-5,
               "nc_moe_router_topk (bias=%s) vs FP64 & tie-break (ids_ok=%d tie_ok=%d w_err=%.2e)",
               bias_on_logits ? "logits" : "score", int(ids_ok), int(tie_ok), w_err);
    }

    // 5c. nc_mxfp4_dequant_to_f32 (all 16 nibbles, u8=0 -> 0.0f, u8=255 -> inf/NaN)
    {
        const uint64_t       rows = 4u, pcols = 32u; // 64 elems/row = 2 blocks/row
        std::vector<uint8_t> packed(size_t(rows * pcols));
        std::vector<uint8_t> scales = {0u, 127u, 1u, 254u, 125u, 130u, 255u, 0u};
        for (size_t i = 0; i < packed.size(); ++i) {
            const uint8_t lo = static_cast<uint8_t>((2u * i) & 15u);
            const uint8_t hi = static_cast<uint8_t>((2u * i + 1u) & 15u);
            packed[i]        = static_cast<uint8_t>(lo | (hi << 4));
        }
        DevBuf dp, dsc, dout;
        REQUIRE_OK(dp.upload(dev, st, packed));
        REQUIRE_OK(dsc.upload(dev, st, scales));
        REQUIRE_OK(dout.alloc_sentinel(dev, st, rows * pcols * 8u));
        REQUIRE_OK(nc_mxfp4_dequant_to_f32(st, dp.view(), dsc.view(), dout.view(), rows, pcols));
        std::vector<float> got;
        REQUIRE_OK(dout.download(st, &got, size_t(rows * pcols * 2u)));

        size_t diffs = 0;
        for (uint64_t r = 0; r < rows; ++r) {
            for (uint64_t b = 0; b < 2u; ++b) {
                const float s = ue8m0_to_f(scales[size_t(r * 2u + b)]);
                for (uint64_t j = 0; j < 16u; ++j) {
                    const uint8_t byte = packed[size_t(r * pcols + b * 16u + j)];
                    const float   w0   = static_cast<float>(e2m1_to_d(byte & 15u)) * s;
                    const float   w1   = static_cast<float>(e2m1_to_d(byte >> 4)) * s;
                    const float   g0   = got[size_t(r * 64u + b * 32u + 2u * j)];
                    const float   g1   = got[size_t(r * 64u + b * 32u + 2u * j + 1u)];
                    auto          eq   = [](float a, float bval) {
                        if (std::isnan(a) && std::isnan(bval)) return true;
                        return f2u(a) == f2u(bval);
                    };
                    if (!eq(g0, w0) || !eq(g1, w1)) ++diffs;
                }
            }
        }
        // Explicitly verify u8=0 scale block yields exact 0.0f
        bool zero_ok = true;
        for (size_t i = 0; i < 32u; ++i) zero_ok = zero_ok && (got[i] == 0.0f);
        report(diffs == 0 && zero_ok, "nc_mxfp4_dequant_to_f32 (incl. u8=0->0 & u8=255) bit-exact (diffs=%zu)", diffs);
    }

    // 5d. nc_mxfp4_moe_forward vs FP64, nc_mxfp4_moe_small_dedup 0-bit == SIMT, nc_mxfp4_moe_forward_grouped parity
    {
        const uint32_t       T_sm = 8u, T_grp = 64u, E = 16u, topk = 4u, k_in = 128u, n_inter = 128u;
        const float          clamp = 16.0f;
        std::vector<uint8_t> w1p, w1s, w2p, w2s;
        std::vector<double>  w1d, w2d;
        rand_mxfp4(rng, uint64_t(E) * n_inter, k_in, &w1p, &w1s, &w1d, 121, 125);
        rand_mxfp4(rng, uint64_t(E) * k_in, n_inter, &w2p, &w2s, &w2d, 121, 125);

        const auto           x_grp = rand_bf16(rng, size_t(T_grp) * k_in, -0.5f, 0.5f);
        std::vector<int32_t> ids_grp(size_t(T_grp) * topk);
        std::vector<float>   wts_grp(size_t(T_grp) * topk);
        for (uint32_t t = 0; t < T_grp; ++t) {
            std::vector<int32_t> used;
            float                sum = 0.0f;
            for (uint32_t k = 0; k < topk; ++k) {
                int32_t e = static_cast<int32_t>(rng.below(E));
                while (std::find(used.begin(), used.end(), e) != used.end()) e = (e + 1) % int32_t(E);
                used.push_back(e);
                ids_grp[size_t(t) * topk + k] = e;
                const float w                 = rng.unif(0.2f, 1.0f);
                wts_grp[size_t(t) * topk + k] = w;
                sum += w;
            }
            for (uint32_t k = 0; k < topk; ++k) wts_grp[size_t(t) * topk + k] *= 3.16f / sum;
        }
        // Inject an out-of-range expert id on token 0 slot 3 to verify skip contract
        ids_grp[3] = -1;

        DevBuf dw1p, dw1s, dw2p, dw2s, dx, dids, dwts, dws_simt, ddedup, dws_grp, dout_simt, dout_dedup, dout_grp;
        REQUIRE_OK(dw1p.upload(dev, st, w1p));
        REQUIRE_OK(dw1s.upload(dev, st, w1s));
        REQUIRE_OK(dw2p.upload(dev, st, w2p));
        REQUIRE_OK(dw2s.upload(dev, st, w2s));
        REQUIRE_OK(dx.upload(dev, st, x_grp));
        REQUIRE_OK(dids.upload(dev, st, ids_grp));
        REQUIRE_OK(dwts.upload(dev, st, wts_grp));
        REQUIRE_OK(dws_simt.alloc(dev, nc_mxfp4_moe_workspace_bytes(T_grp, topk, n_inter, k_in)));
        REQUIRE_OK(ddedup.alloc(dev, nc_mxfp4_moe_small_dedup_scratch_bytes(T_sm, topk)));
        REQUIRE_OK(dws_grp.alloc(dev, nc_mxfp4_moe_grouped_workspace_bytes(T_grp, topk, n_inter, k_in, E)));
        REQUIRE_OK(dout_simt.alloc_sentinel(dev, st, uint64_t(T_grp) * k_in * 2u));
        REQUIRE_OK(dout_dedup.alloc_sentinel(dev, st, uint64_t(T_sm) * k_in * 2u));
        REQUIRE_OK(dout_grp.alloc_sentinel(dev, st, uint64_t(T_grp) * k_in * 2u));

        // SIMT on T_sm = 8 vs FP64 oracle
        REQUIRE_OK(nc_mxfp4_moe_forward(st, dx.view(0, uint64_t(T_sm) * k_in * 2u), dw1p.view(), dw1s.view(),
                                        dw2p.view(), dw2s.view(), dids.view(0, uint64_t(T_sm) * topk * 4u),
                                        dwts.view(0, uint64_t(T_sm) * topk * 4u), dws_simt.view(),
                                        dout_simt.view(0, uint64_t(T_sm) * k_in * 2u), T_sm, E, topk, k_in, n_inter,
                                        clamp));
        std::vector<uint16_t> got_simt_sm;
        REQUIRE_OK(dout_simt.download(st, &got_simt_sm, size_t(T_sm) * k_in));

        // Small-dedup on T_sm = 8 -> 0-bit identical to SIMT!
        nc_set_moe_dedup_override_for_test(1);
        const Status sd = nc_mxfp4_moe_small_dedup(
            st, dx.view(0, uint64_t(T_sm) * k_in * 2u), dw1p.view(), dw1s.view(), dw2p.view(), dw2s.view(),
            dids.view(0, uint64_t(T_sm) * topk * 4u), dwts.view(0, uint64_t(T_sm) * topk * 4u), dws_simt.view(),
            ddedup.view(), dout_dedup.view(), T_sm, E, topk, k_in, n_inter, clamp);
        nc_set_moe_dedup_override_for_test(-1);
        REQUIRE_OK(sd);
        std::vector<uint16_t> got_dedup_sm;
        REQUIRE_OK(dout_dedup.download(st, &got_dedup_sm, size_t(T_sm) * k_in));
        const size_t dedup_diff = count_bit_diffs(got_simt_sm, got_dedup_sm);
        report(dedup_diff == 0, "nc_mxfp4_moe_small_dedup (T=%u) 0-bit == nc_mxfp4_moe_forward (diffs=%zu)", T_sm,
               dedup_diff);

        // FP64 oracle for T_sm
        std::vector<double> ref_sm(size_t(T_sm) * k_in, 0.0);
        for (uint32_t t = 0; t < T_sm; ++t) {
            for (uint32_t k = 0; k < topk; ++k) {
                const int32_t eid = ids_grp[size_t(t) * topk + k];
                if (eid < 0 || eid >= int32_t(E)) continue;
                const double        wt = double(wts_grp[size_t(t) * topk + k]);
                std::vector<double> inter(n_inter, 0.0);
                for (uint32_t i = 0; i < n_inter; ++i) {
                    double s = 0.0;
                    for (uint32_t c = 0; c < k_in; ++c) {
                        s += bf2d(x_grp[size_t(t) * k_in + c]) * w1d[(size_t(eid) * n_inter + i) * k_in + c];
                    }
                    inter[i] = crelu2_d(s, double(clamp));
                }
                for (uint32_t o = 0; o < k_in; ++o) {
                    double s = 0.0;
                    for (uint32_t i = 0; i < n_inter; ++i) s += inter[i] * w2d[(size_t(eid) * k_in + o) * n_inter + i];
                    ref_sm[size_t(t) * k_in + o] += wt * s;
                }
            }
        }
        const Metrics m_simt = cmp_bf16_vs_d(got_simt_sm, ref_sm);
        report(m_simt.nonfinite == 0 && m_simt.rel_l2 < 5e-3,
               "nc_mxfp4_moe_forward vs FP64 (rel_l2=%.3e max_ulp=%d)", m_simt.rel_l2, m_simt.max_ulp);

        // Grouped MMA prefill on T=64, E=16, topk=4, k_in=128, n_inter=128 vs SIMT (both BF16 and sm_121a mxf8f6f4)
        REQUIRE_OK(nc_mxfp4_moe_forward(st, dx.view(), dw1p.view(), dw1s.view(), dw2p.view(), dw2s.view(), dids.view(),
                                        dwts.view(), dws_simt.view(), dout_simt.view(), T_grp, E, topk, k_in, n_inter,
                                        clamp));
        REQUIRE_OK(nc_mxfp4_moe_forward_grouped(st, dx.view(), dw1p.view(), dw1s.view(), dw2p.view(), dw2s.view(),
                                                dids.view(), dwts.view(), dws_grp.view(), dout_grp.view(), T_grp, E,
                                                topk, k_in, n_inter, clamp, /*allow_mxf8f4=*/false));
        std::vector<uint16_t> got_simt_64, got_grp_bf16, got_grp_mxf8;
        REQUIRE_OK(dout_simt.download(st, &got_simt_64, size_t(T_grp) * k_in));
        REQUIRE_OK(dout_grp.download(st, &got_grp_bf16, size_t(T_grp) * k_in));
        std::vector<double> simt_d(got_simt_64.size());
        for (size_t i = 0; i < got_simt_64.size(); ++i) simt_d[i] = bf2d(got_simt_64[i]);
        const Metrics m_grp_bf16 = cmp_bf16_vs_d(got_grp_bf16, simt_d);
        report(m_grp_bf16.nonfinite == 0 && m_grp_bf16.rel_l2 < 1e-2,
               "nc_mxfp4_moe_forward_grouped BF16 (T=64) vs SIMT (rel_l2=%.3e max_abs=%.3e)",
               m_grp_bf16.rel_l2, m_grp_bf16.max_abs);

        REQUIRE_OK(nc_mxfp4_moe_forward_grouped(st, dx.view(), dw1p.view(), dw1s.view(), dw2p.view(), dw2s.view(),
                                                dids.view(), dwts.view(), dws_grp.view(), dout_grp.view(), T_grp, E,
                                                topk, k_in, n_inter, clamp, /*allow_mxf8f4=*/true));
        REQUIRE_OK(dout_grp.download(st, &got_grp_mxf8, size_t(T_grp) * k_in));
        const Metrics m_grp_mxf8 = cmp_bf16_vs_d(got_grp_mxf8, simt_d);
        report(m_grp_mxf8.nonfinite == 0 && m_grp_mxf8.rel_l2 < 6e-2,
               "nc_mxfp4_moe_forward_grouped mxf8f6f4 (T=64) vs SIMT (rel_l2=%.3e max_abs=%.3e)",
               m_grp_mxf8.rel_l2, m_grp_mxf8.max_abs);
    }
}

// =====================================================================================================================
// 6. DSA KV cache write (BF16 & FP8), Lightning Indexer Top-K, Sparse MQA & Split-K MQA
// =====================================================================================================================
void test_dsa_kernels(CudaDevice& dev, CudaStream& st) {
    std::printf("\n[6] DSA KV write (BF16/FP8), Indexer Top-K (dense/sparse), Sparse MQA & Split-K MQA\n");
    TestRng rng(6006);

    for (bool fp8_kv : {false, true}) {
        const uint32_t max_pages = 4u, page_tokens = 16u, num_pages = 6u;
        const uint32_t kv_hd = 256u, idx_hd = 128u, idx_nh = 4u, hq = 8u, topk = 8u;
        const uint32_t L = 36u; // > 2 pages and > topk (8)

        // Non-trivial page mapping for slot 0 and slot 1
        const std::vector<int32_t> pt = {
            3, 1, 5, -1, // slot 0: logical pages 0->3, 1->1, 2->5
            2, 0, 4, -1, // slot 1: logical pages 0->2, 1->0, 2->4
        };
        const auto k_all  = rand_bf16(rng, size_t(L) * kv_hd, -0.8f, 0.8f);
        const auto v_all  = rand_bf16(rng, size_t(L) * kv_hd, -0.8f, 0.8f);
        const auto ik_all = rand_bf16(rng, size_t(L) * idx_hd, -0.8f, 0.8f);

        std::vector<int32_t> write_slot(L, 0), write_pos(L);
        std::iota(write_pos.begin(), write_pos.end(), 0);
        // Append one padding token that must be ignored
        std::vector<uint16_t> k_in = k_all, v_in = v_all, ik_in = ik_all;
        k_in.resize(size_t(L + 1u) * kv_hd, f2bf(99.0f));
        v_in.resize(size_t(L + 1u) * kv_hd, f2bf(99.0f));
        ik_in.resize(size_t(L + 1u) * idx_hd, f2bf(99.0f));
        write_slot.push_back(-1);
        write_pos.push_back(0);

        DevBuf dk_in, dv_in, dik_in, dpt, dwslot, dwpos;
        REQUIRE_OK(dk_in.upload(dev, st, k_in));
        REQUIRE_OK(dv_in.upload(dev, st, v_in));
        REQUIRE_OK(dik_in.upload(dev, st, ik_in));
        REQUIRE_OK(dpt.upload(dev, st, pt));
        REQUIRE_OK(dwslot.upload(dev, st, write_slot));
        REQUIRE_OK(dwpos.upload(dev, st, write_pos));

        const uint64_t kv_rows  = uint64_t(num_pages) * page_tokens;
        const uint64_t elem_sz  = fp8_kv ? 1u : 2u;
        DevBuf         dk_slab, dv_slab, dik_slab, dk_sc, dv_sc, dik_sc;
        REQUIRE_OK(dk_slab.alloc_sentinel(dev, st, kv_rows * kv_hd * elem_sz, 0));
        REQUIRE_OK(dv_slab.alloc_sentinel(dev, st, kv_rows * kv_hd * elem_sz, 0));
        REQUIRE_OK(dik_slab.alloc_sentinel(dev, st, kv_rows * idx_hd * elem_sz, 0));
        if (fp8_kv) {
            REQUIRE_OK(dk_sc.alloc_sentinel(dev, st, kv_rows * 4u, 0));
            REQUIRE_OK(dv_sc.alloc_sentinel(dev, st, kv_rows * 4u, 0));
            REQUIRE_OK(dik_sc.alloc_sentinel(dev, st, kv_rows * 4u, 0));
        }

        REQUIRE_OK(nc_dsa_kv_cache_write(st, dk_in.view(), dv_in.view(), dik_in.view(), dk_slab.view(), dv_slab.view(),
                                         dik_slab.view(), dpt.view(), dwslot.view(), dwpos.view(), L + 1u, max_pages,
                                         page_tokens, kv_hd, idx_hd, fp8_kv ? dk_sc.view() : BufferView{},
                                         fp8_kv ? dv_sc.view() : BufferView{}, fp8_kv ? dik_sc.view() : BufferView{}));

        // Read back the cached KV as exact FP64 values (what attention / indexer see)
        std::vector<double> k_cached(size_t(L) * kv_hd), v_cached(size_t(L) * kv_hd), ik_cached(size_t(L) * idx_hd);
        if (!fp8_kv) {
            std::vector<uint16_t> ks, vs, iks;
            REQUIRE_OK(dk_slab.download(st, &ks, size_t(kv_rows * kv_hd)));
            REQUIRE_OK(dv_slab.download(st, &vs, size_t(kv_rows * kv_hd)));
            REQUIRE_OK(dik_slab.download(st, &iks, size_t(kv_rows * idx_hd)));
            size_t diffs = 0;
            for (uint32_t j = 0; j < L; ++j) {
                const uint32_t pg  = static_cast<uint32_t>(pt[j / page_tokens]);
                const uint64_t row = uint64_t(pg) * page_tokens + (j % page_tokens);
                for (uint32_t d = 0; d < kv_hd; ++d) {
                    if (ks[size_t(row * kv_hd + d)] != k_all[size_t(j) * kv_hd + d]) ++diffs;
                    if (vs[size_t(row * kv_hd + d)] != v_all[size_t(j) * kv_hd + d]) ++diffs;
                    k_cached[size_t(j) * kv_hd + d] = bf2d(ks[size_t(row * kv_hd + d)]);
                    v_cached[size_t(j) * kv_hd + d] = bf2d(vs[size_t(row * kv_hd + d)]);
                }
                for (uint32_t d = 0; d < idx_hd; ++d) {
                    if (iks[size_t(row * idx_hd + d)] != ik_all[size_t(j) * idx_hd + d]) ++diffs;
                    ik_cached[size_t(j) * idx_hd + d] = bf2d(iks[size_t(row * idx_hd + d)]);
                }
            }
            report(diffs == 0, "nc_dsa_kv_cache_write (BF16) bit-exact (diffs=%zu)", diffs);
        } else {
            std::vector<uint8_t> ks, vs, iks;
            std::vector<float>   ksc, vsc, iksc;
            REQUIRE_OK(dk_slab.download(st, &ks, size_t(kv_rows * kv_hd)));
            REQUIRE_OK(dv_slab.download(st, &vs, size_t(kv_rows * kv_hd)));
            REQUIRE_OK(dik_slab.download(st, &iks, size_t(kv_rows * idx_hd)));
            REQUIRE_OK(dk_sc.download(st, &ksc, size_t(kv_rows)));
            REQUIRE_OK(dv_sc.download(st, &vsc, size_t(kv_rows)));
            REQUIRE_OK(dik_sc.download(st, &iksc, size_t(kv_rows)));
            double k_err2 = 0.0, k_ref2 = 0.0;
            for (uint32_t j = 0; j < L; ++j) {
                const uint32_t pg  = static_cast<uint32_t>(pt[j / page_tokens]);
                const uint64_t row = uint64_t(pg) * page_tokens + (j % page_tokens);
                for (uint32_t d = 0; d < kv_hd; ++d) {
                    const double kv = e4m3fn_to_d(ks[size_t(row * kv_hd + d)]) * double(ksc[size_t(row)]);
                    const double vv = e4m3fn_to_d(vs[size_t(row * kv_hd + d)]) * double(vsc[size_t(row)]);
                    k_cached[size_t(j) * kv_hd + d] = kv;
                    v_cached[size_t(j) * kv_hd + d] = vv;
                    const double rk = bf2d(k_all[size_t(j) * kv_hd + d]);
                    k_err2 += (kv - rk) * (kv - rk);
                    k_ref2 += rk * rk;
                }
                for (uint32_t d = 0; d < idx_hd; ++d) {
                    ik_cached[size_t(j) * idx_hd + d] =
                        e4m3fn_to_d(iks[size_t(row * idx_hd + d)]) * double(iksc[size_t(row)]);
                }
            }
            const double rel = std::sqrt(k_err2 / k_ref2);
            report(rel < 5e-2, "nc_dsa_kv_cache_write (FP8) roundtrip error (rel_l2=%.3e)", rel);
        }

        // 6b. Indexer Top-K: token 0 dense (pos=4 -> L=5 <= 8), token 1 sparse (pos=35 -> L=36 > 8), token 2 padding
        const uint32_t             Tq       = 3u;
        const std::vector<int32_t> q_slots  = {0, 0, -1};
        const std::vector<int32_t> q_pos    = {4, int32_t(L - 1u), 10};
        const uint32_t             s_stride = 64u;
        const float                w_scale  = 1.0f / std::sqrt(float(idx_nh * idx_hd));
        const auto                 qi       = rand_bf16(rng, size_t(Tq) * idx_nh * idx_hd, -0.8f, 0.8f);
        const auto                 wi       = rand_bf16(rng, size_t(Tq) * idx_nh, 0.2f, 1.0f);

        DevBuf dqi, dwi, dqsl, dqpos, dsc_scr, dtopk;
        REQUIRE_OK(dqi.upload(dev, st, qi));
        REQUIRE_OK(dwi.upload(dev, st, wi));
        REQUIRE_OK(dqsl.upload(dev, st, q_slots));
        REQUIRE_OK(dqpos.upload(dev, st, q_pos));
        REQUIRE_OK(dsc_scr.alloc_sentinel(dev, st, uint64_t(Tq) * s_stride * 4u));
        REQUIRE_OK(dtopk.alloc_sentinel(dev, st, uint64_t(Tq) * topk * 4u));

        REQUIRE_OK(nc_dsa_indexer_topk(st, dqi.view(), dwi.view(), dik_slab.view(), dpt.view(), dqsl.view(),
                                       dqpos.view(), dsc_scr.view(), s_stride, dtopk.view(), Tq, max_pages, page_tokens,
                                       idx_nh, idx_hd, topk, w_scale, fp8_kv ? dik_sc.view() : BufferView{}));
        std::vector<int32_t> got_tk;
        REQUIRE_OK(dtopk.download(st, &got_tk, size_t(Tq) * topk));

        // Dense token 0: exact [0, 1, 2, 3, 4, -1, -1, -1]
        bool dense_ok = true;
        for (uint32_t i = 0; i < topk; ++i) {
            const int32_t want = (i < 5u) ? int32_t(i) : -1;
            dense_ok           = dense_ok && (got_tk[i] == want);
        }
        // Padding token 2: all -1
        bool pad_ok = true;
        for (uint32_t i = 0; i < topk; ++i) pad_ok = pad_ok && (got_tk[2u * topk + i] == -1);
        // Sparse token 1: ascending order & matches FP64 oracle
        std::vector<double> scores(L, 0.0);
        for (uint32_t j = 0; j < L; ++j) {
            double sc = 0.0;
            for (uint32_t h = 0; h < idx_nh; ++h) {
                double dot = 0.0;
                for (uint32_t d = 0; d < idx_hd; ++d) {
                    dot += bf2d(qi[(size_t(1u) * idx_nh + h) * idx_hd + d]) * ik_cached[size_t(j) * idx_hd + d];
                }
                sc += (bf2d(wi[size_t(1u) * idx_nh + h]) * double(w_scale)) * std::max(0.0, dot);
            }
            scores[j] = sc;
        }
        std::vector<int32_t> order(L);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
            if (scores[size_t(a)] != scores[size_t(b)]) return scores[size_t(a)] > scores[size_t(b)];
            return a < b;
        });
        std::vector<int32_t> ref_tk(order.begin(), order.begin() + topk);
        std::sort(ref_tk.begin(), ref_tk.end());
        bool sparse_asc = true;
        bool sparse_ok  = true;
        for (uint32_t i = 0; i < topk; ++i) {
            const int32_t p = got_tk[topk + i];
            if (i > 0u && !(got_tk[topk + i - 1u] < p)) sparse_asc = false;
            if (p != ref_tk[i]) sparse_ok = false;
        }
        report(dense_ok && pad_ok && sparse_asc && sparse_ok,
               "nc_dsa_indexer_topk (%s) dense/sparse/pad/ascending exact (dense=%d sparse=%d asc=%d pad=%d)",
               fp8_kv ? "FP8" : "BF16", int(dense_ok), int(sparse_ok), int(sparse_asc), int(pad_ok));

        // 6c. nc_dsa_sparse_mqa & nc_dsa_sparse_mqa_splitk vs FP64 oracle
        const auto  q_mqa      = rand_bf16(rng, size_t(Tq) * hq * kv_hd, -0.5f, 0.5f);
        const float attn_scale = 1.0f / std::sqrt(float(kv_hd));
        DevBuf      dq_mqa, dout_single, dout_splitk, dsk_scr;
        REQUIRE_OK(dq_mqa.upload(dev, st, q_mqa));
        REQUIRE_OK(dout_single.alloc_sentinel(dev, st, uint64_t(Tq) * hq * kv_hd * 2u));
        REQUIRE_OK(dout_splitk.alloc_sentinel(dev, st, uint64_t(Tq) * hq * kv_hd * 2u));
        REQUIRE_OK(dsk_scr.alloc(dev, nc_dsa_mqa_splitk_scratch_bytes(Tq, hq, kv_hd)));

        nc_set_mqa_splitk_override_for_test(0);
        const Status sm1 = nc_dsa_sparse_mqa(
            st, dq_mqa.view(), dk_slab.view(), dv_slab.view(), dpt.view(), dqsl.view(), dqpos.view(), dtopk.view(),
            dout_single.view(), Tq, max_pages, page_tokens, hq, kv_hd, topk, attn_scale,
            fp8_kv ? dk_sc.view() : BufferView{}, fp8_kv ? dv_sc.view() : BufferView{});
        nc_set_mqa_splitk_override_for_test(1);
        const Status sm2 = nc_dsa_sparse_mqa_splitk(
            st, dq_mqa.view(), dk_slab.view(), dv_slab.view(), dpt.view(), dqsl.view(), dqpos.view(), dtopk.view(),
            dsk_scr.view(), dout_splitk.view(), Tq, max_pages, page_tokens, hq, kv_hd, topk, attn_scale,
            fp8_kv ? dk_sc.view() : BufferView{}, fp8_kv ? dv_sc.view() : BufferView{});
        nc_set_mqa_splitk_override_for_test(-1);
        REQUIRE_OK(sm1);
        REQUIRE_OK(sm2);

        std::vector<uint16_t> got_s, got_sk;
        REQUIRE_OK(dout_single.download(st, &got_s, size_t(Tq) * hq * kv_hd));
        REQUIRE_OK(dout_splitk.download(st, &got_sk, size_t(Tq) * hq * kv_hd));

        std::vector<double> ref_mqa(size_t(Tq) * hq * kv_hd, 0.0);
        for (uint32_t t = 0; t < Tq; ++t) {
            if (q_slots[t] < 0 || q_pos[t] < 0) continue;
            const uint32_t       Lt = static_cast<uint32_t>(q_pos[t]) + 1u;
            std::vector<int32_t> pos_list;
            if (Lt <= topk) {
                for (uint32_t j = 0; j < Lt; ++j) pos_list.push_back(int32_t(j));
            } else {
                for (uint32_t i = 0; i < topk; ++i) {
                    const int32_t jj = got_tk[size_t(t) * topk + i];
                    if (jj >= 0 && jj <= q_pos[t]) pos_list.push_back(jj);
                }
            }
            for (uint32_t h = 0; h < hq; ++h) {
                std::vector<double> lg(pos_list.size(), 0.0);
                double              mx = -std::numeric_limits<double>::infinity();
                for (size_t i = 0; i < pos_list.size(); ++i) {
                    const uint32_t j   = static_cast<uint32_t>(pos_list[i]);
                    double         dot = 0.0;
                    for (uint32_t d = 0; d < kv_hd; ++d) {
                        dot += bf2d(q_mqa[(size_t(t) * hq + h) * kv_hd + d]) * k_cached[size_t(j) * kv_hd + d];
                    }
                    lg[i] = dot * double(attn_scale);
                    mx    = std::max(mx, lg[i]);
                }
                double sum = 0.0;
                for (double& lv : lg) {
                    lv = std::exp(lv - mx);
                    sum += lv;
                }
                for (uint32_t d = 0; d < kv_hd; ++d) {
                    double acc = 0.0;
                    for (size_t i = 0; i < pos_list.size(); ++i) {
                        acc += (lg[i] / sum) * v_cached[size_t(pos_list[i]) * kv_hd + d];
                    }
                    ref_mqa[(size_t(t) * hq + h) * kv_hd + d] = acc;
                }
            }
        }
        const Metrics ms1 = cmp_bf16_vs_d(got_s, ref_mqa);
        const Metrics ms2 = cmp_bf16_vs_d(got_sk, ref_mqa);
        report(ms1.nonfinite == 0 && ms1.max_ulp <= 1 && ms2.nonfinite == 0 && ms2.max_ulp <= 1,
               "nc_dsa_sparse_mqa & splitk (%s) vs FP64 (single ulp=%d max=%.2e, splitk ulp=%d max=%.2e)",
               fp8_kv ? "FP8" : "BF16", ms1.max_ulp, ms1.max_abs, ms2.max_ulp, ms2.max_abs);
    }
}

// =====================================================================================================================
// 7. MTP helper kernels (gather_h, argmax_pack, chain_advance)
// =====================================================================================================================
void test_mtp_kernels(CudaDevice& dev, CudaStream& st) {
    std::printf("\n[7] MTP device chaining (gather_h, argmax_pack, chain_advance)\n");
    TestRng rng(7007);

    // 7a. launch_nc_mtp_gather_h (vec8 & scalar + out-of-range zero row)
    for (uint32_t dim : {256u, 19u}) {
        const uint32_t             hn_rows = 4u, hx_rows = 3u;
        const auto                 hn   = rand_bf16(rng, size_t(hn_rows) * dim);
        const auto                 hx   = rand_bf16(rng, size_t(hx_rows) * dim);
        const std::vector<int32_t> code = {nc_mtp_src_hn(2), nc_mtp_src_hnext(1), nc_mtp_src_hn(99),
                                           nc_mtp_src_hnext(7), nc_mtp_src_hn(0), nc_mtp_src_hnext(0)};
        const uint32_t             rows = static_cast<uint32_t>(code.size());
        DevBuf                     dhn, dhx, dcode, ddst;
        REQUIRE_OK(dhn.upload(dev, st, hn));
        REQUIRE_OK(dhx.upload(dev, st, hx));
        REQUIRE_OK(dcode.upload(dev, st, code));
        REQUIRE_OK(ddst.alloc_sentinel(dev, st, uint64_t(rows) * dim * 2u));
        REQUIRE_OK(launch_nc_mtp_gather_h(st, dhn.view(), hn_rows, dhx.view(), hx_rows, dcode.view(), ddst.view(), rows,
                                          dim));
        std::vector<uint16_t> got;
        REQUIRE_OK(ddst.download(st, &got, size_t(rows) * dim));
        size_t diffs = 0;
        for (uint32_t r = 0; r < rows; ++r) {
            const int32_t c = code[r];
            for (uint32_t d = 0; d < dim; ++d) {
                uint16_t want = 0u;
                if (c >= 0 && uint32_t(c) < hn_rows) want = hn[size_t(c) * dim + d];
                else if (c < 0 && uint32_t(-(c + 1)) < hx_rows) want = hx[size_t(-(c + 1)) * dim + d];
                if (got[size_t(r) * dim + d] != want) ++diffs;
            }
        }
        report(diffs == 0, "nc_mtp_gather_h (dim=%u) bit-exact incl. OOB->zero (diffs=%zu)", dim, diffs);
    }

    // 7b. launch_nc_mtp_argmax_pack + launch_nc_mtp_chain_advance (single-rank & 2-rank merge w/ tie-break)
    {
        const uint32_t             S = 3u, n_ranks = 2u, dim = 256u, chain_depth = 3u;
        const std::vector<int32_t> ids0  = {10, 20, 30};
        const std::vector<float>   vals0 = {5.0f, 3.0f, 7.0f}; // seq 0 ties rank 1 (rank 0 wins!)
        const std::vector<int32_t> ids1  = {40, 50, 60};
        const std::vector<float>   vals1 = {5.0f, 8.0f, 2.0f}; // seq 1 rank 1 wins; seq 2 rank 0 wins

        DevBuf did0, dval0, did1, dval1, dx0, dx1;
        REQUIRE_OK(did0.upload(dev, st, ids0));
        REQUIRE_OK(dval0.upload(dev, st, vals0));
        REQUIRE_OK(did1.upload(dev, st, ids1));
        REQUIRE_OK(dval1.upload(dev, st, vals1));
        REQUIRE_OK(dx0.alloc_sentinel(dev, st, uint64_t(n_ranks) * S * 8u));
        REQUIRE_OK(dx1.alloc_sentinel(dev, st, uint64_t(n_ranks) * S * 8u));
        REQUIRE_OK(launch_nc_mtp_argmax_pack(st, did0.view(), dval0.view(), S, 0u, n_ranks, 0u, dx0.view()));
        REQUIRE_OK(launch_nc_mtp_argmax_pack(st, did1.view(), dval1.view(), S, 1u, n_ranks, 1000u, dx1.view()));
        std::vector<float> hx0, hx1;
        REQUIRE_OK(dx0.download(st, &hx0, size_t(n_ranks) * S * 2u));
        REQUIRE_OK(dx1.download(st, &hx1, size_t(n_ranks) * S * 2u));

        // Simulate AllReduce(SUM) of x0 + x1
        std::vector<float> merged(hx0.size());
        bool               pack_ok = true;
        for (size_t i = 0; i < S; ++i) {
            pack_ok = pack_ok && (hx0[i * 2u] == vals0[i] && hx0[i * 2u + 1u] == float(ids0[i]));
            pack_ok = pack_ok && (hx0[(S + i) * 2u] == 0.0f && hx0[(S + i) * 2u + 1u] == 0.0f);
            pack_ok = pack_ok && (hx1[i * 2u] == 0.0f && hx1[i * 2u + 1u] == 0.0f);
            pack_ok = pack_ok && (hx1[(S + i) * 2u] == vals1[i] && hx1[(S + i) * 2u + 1u] == float(1000 + ids1[i]));
        }
        for (size_t i = 0; i < merged.size(); ++i) merged[i] = hx0[i] + hx1[i];
        report(pack_ok, "nc_mtp_argmax_pack 2-rank layout bit-exact");

        // Chain advance depth 0 (merge mode, ragged cu_seqlens), depth 1 (single-rank), depth 2 (final)
        const uint32_t             prev_rows = 6u;
        const std::vector<int32_t> cu        = {0, 2, 5, 6}; // last rows: 1, 4, 5
        const std::vector<int32_t> tok_pos   = {10, 11, 20, 21, 22, 30};
        const auto                 hnext0    = rand_bf16(rng, size_t(prev_rows) * dim);
        const auto                 hnext1    = rand_bf16(rng, size_t(S) * dim);

        DevBuf dxchg, dout_d, dtid_n, dpos, dpos_n, dcu, dhnext0, dhnext1, dhin;
        REQUIRE_OK(dxchg.upload(dev, st, merged));
        REQUIRE_OK(dout_d.alloc_sentinel(dev, st, uint64_t(chain_depth) * S * 4u));
        REQUIRE_OK(dtid_n.alloc_sentinel(dev, st, uint64_t(S) * 4u));
        REQUIRE_OK(dpos.upload(dev, st, tok_pos));
        REQUIRE_OK(dpos_n.alloc_sentinel(dev, st, uint64_t(S) * 4u));
        REQUIRE_OK(dcu.upload(dev, st, cu));
        REQUIRE_OK(dhnext0.upload(dev, st, hnext0));
        REQUIRE_OK(dhnext1.upload(dev, st, hnext1));
        REQUIRE_OK(dhin.alloc_sentinel(dev, st, uint64_t(S) * dim * 2u));

        // Depth 0: merge mode
        NcMtpChainArgs a0{};
        a0.xchg         = dxchg.view();
        a0.n_ranks      = n_ranks;
        a0.out_drafts   = dout_d.view();
        a0.tok_ids_next = dtid_n.view();
        a0.tok_pos      = dpos.view();
        a0.tok_pos_next = dpos_n.view();
        a0.cu_seqlens   = dcu.view();
        a0.hnext        = dhnext0.view();
        a0.hin          = dhin.view();
        a0.S            = S;
        a0.dim          = dim;
        a0.prev_rows    = prev_rows;
        a0.depth        = 0u;
        a0.chain_depth  = chain_depth;
        REQUIRE_OK(launch_nc_mtp_chain_advance(st, a0));

        std::vector<int32_t> gtid, gpos;
        std::vector<uint16_t> ghin;
        REQUIRE_OK(dtid_n.download(st, &gtid, S));
        REQUIRE_OK(dpos_n.download(st, &gpos, S));
        REQUIRE_OK(dhin.download(st, &ghin, size_t(S) * dim));
        const bool d0_ids = (gtid == std::vector<int32_t>{10, 1050, 30});
        const bool d0_pos = (gpos == std::vector<int32_t>{12, 23, 31});
        size_t     d0_hd  = 0;
        const int  lasts[3] = {1, 4, 5};
        for (uint32_t i = 0; i < S; ++i) {
            for (uint32_t d = 0; d < dim; ++d) {
                if (ghin[size_t(i) * dim + d] != hnext0[size_t(lasts[i]) * dim + d]) ++d0_hd;
            }
        }

        // Depth 1: single-rank mode with vocab_begin=500
        NcMtpChainArgs a1{};
        a1.am_ids       = did1.view();
        a1.vocab_begin  = 500u;
        a1.out_drafts   = dout_d.view();
        a1.tok_ids_next = dtid_n.view();
        a1.tok_pos_next = dpos_n.view();
        a1.hnext        = dhnext1.view();
        a1.hin          = dhin.view();
        a1.S            = S;
        a1.dim          = dim;
        a1.prev_rows    = S;
        a1.depth        = 1u;
        a1.chain_depth  = chain_depth;
        REQUIRE_OK(launch_nc_mtp_chain_advance(st, a1));

        // Depth 2: final depth (only writes out_drafts[2*S..3*S-1])
        NcMtpChainArgs a2{};
        a2.am_ids      = did0.view();
        a2.vocab_begin = 200u;
        a2.out_drafts  = dout_d.view();
        a2.S           = S;
        a2.depth       = 2u;
        a2.chain_depth = chain_depth;
        REQUIRE_OK(launch_nc_mtp_chain_advance(st, a2));

        std::vector<int32_t> gdrafts;
        REQUIRE_OK(dout_d.download(st, &gdrafts, size_t(chain_depth) * S));
        REQUIRE_OK(dpos_n.download(st, &gpos, S));
        const std::vector<int32_t> want_drafts = {10, 1050, 30, 540, 550, 560, 210, 220, 230};
        const bool                 d1_pos      = (gpos == std::vector<int32_t>{13, 24, 32});
        report(d0_ids && d0_pos && d0_hd == 0 && d1_pos && gdrafts == want_drafts,
               "nc_mtp_chain_advance depth 0/1/2 (merge + single-rank) exact");
    }
}

// =====================================================================================================================
// 8. cuBLASLt BF16 GEMM (BF16 & F32 out, ldc > n, beta_one)
// =====================================================================================================================
void test_gemm_lt(CudaDevice& dev, CudaStream& st) {
    std::printf("\n[8] cuBLASLt BF16 GEMM (BF16 & F32 out, ldc > n, beta_one)\n");
    TestRng        rng(8008);
    const uint32_t M = 32u, N = 48u, K = 256u, LDC = 64u;
    const auto     a = rand_bf16(rng, size_t(M) * K, -0.5f, 0.5f);
    const auto     b = rand_bf16(rng, size_t(N) * K, -0.5f, 0.5f);

    std::vector<double> ref(size_t(M) * N, 0.0);
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t n = 0; n < N; ++n) {
            double s = 0.0;
            for (uint32_t k = 0; k < K; ++k) s += bf2d(a[size_t(m) * K + k]) * bf2d(b[size_t(n) * K + k]);
            ref[size_t(m) * N + n] = s;
        }
    }

    DevBuf da, db, dws, dc_bf, dc_f32;
    REQUIRE_OK(da.upload(dev, st, a));
    REQUIRE_OK(db.upload(dev, st, b));
    REQUIRE_OK(dws.alloc(dev, 4ULL << 20));
    REQUIRE_OK(dc_bf.alloc_sentinel(dev, st, uint64_t(M) * LDC * 2u, 0x5A));
    REQUIRE_OK(dc_f32.alloc_sentinel(dev, st, uint64_t(M) * LDC * 4u, 0x5A));

    NcGemmLtArgs g_bf{da.view(), db.view(), dc_bf.view(), dws.view(), M, N, K, LDC, false, false};
    REQUIRE_OK(nc_bf16_gemm_lt(dev, st, g_bf));
    std::vector<uint16_t> got_bf;
    REQUIRE_OK(dc_bf.download(st, &got_bf, size_t(M) * LDC));

    NcGemmLtArgs g_f32{da.view(), db.view(), dc_f32.view(), dws.view(), M, N, K, LDC, true, false};
    REQUIRE_OK(nc_bf16_gemm_lt(dev, st, g_f32));
    std::vector<float> got_f32;
    REQUIRE_OK(dc_f32.download(st, &got_f32, size_t(M) * LDC));

    std::vector<uint16_t> bf_act;
    std::vector<float>    f32_act;
    bool                  pad_ok = true;
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t n = 0; n < N; ++n) {
            bf_act.push_back(got_bf[size_t(m) * LDC + n]);
            f32_act.push_back(got_f32[size_t(m) * LDC + n]);
        }
        for (uint32_t c = N; c < LDC; ++c) {
            pad_ok = pad_ok && (got_bf[size_t(m) * LDC + c] == 0x5A5Au) &&
                     (f2u(got_f32[size_t(m) * LDC + c]) == 0x5A5A5A5Au);
        }
    }
    const Metrics m_bf  = cmp_bf16_vs_d(bf_act, ref);
    const Metrics m_f32 = cmp_f32_vs_d(f32_act, ref);
    report(pad_ok && m_bf.nonfinite == 0 && m_bf.rel_l2 < 2e-3 && m_f32.nonfinite == 0 && m_f32.rel_l2 < 1e-4,
           "nc_bf16_gemm_lt (ldc>n) vs FP64 (pad=%d bf16_rel=%.2e f32_rel=%.2e)", int(pad_ok), m_bf.rel_l2,
           m_f32.rel_l2);

    // beta_one = true accumulates A @ B^T again -> 2 * ref
    NcGemmLtArgs g_acc = g_f32;
    g_acc.beta_one     = true;
    REQUIRE_OK(nc_bf16_gemm_lt(dev, st, g_acc));
    REQUIRE_OK(dc_f32.download(st, &got_f32, size_t(M) * LDC));
    f32_act.clear();
    std::vector<double> ref2(ref.size());
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t n = 0; n < N; ++n) {
            f32_act.push_back(got_f32[size_t(m) * LDC + n]);
            ref2[size_t(m) * N + n] = 2.0 * ref[size_t(m) * N + n];
        }
    }
    const Metrics m_acc = cmp_f32_vs_d(f32_act, ref2);
    report(m_acc.nonfinite == 0 && m_acc.rel_l2 < 1e-4, "nc_bf16_gemm_lt beta_one=true vs 2*FP64 (rel_l2=%.2e)",
           m_acc.rel_l2);
}

// =====================================================================================================================
// 9. Exact ReLU^2 Activation-Sparse Stage-2 W2 & Speculative Prefix Early-Rejection `lm_head`
// =====================================================================================================================
void test_sparse_w2_and_early_reject(CudaDevice& dev, CudaStream& st) {
    std::printf("\n[9] Exact ReLU^2 Sparse-W2 (0-bit == dense incl. -0.0f / UE8M0=255) & Early-Reject lm_head\n");
    TestRng rng(9009);

    // 9a. Sparse-W2 0-bit identity across T in {1, 4, 33}, ~85% block sparsity + -0.0f + UE8M0=255 NaN blocks
    for (uint32_t T : {1u, 4u, 33u}) {
        const uint32_t       E = 8u, topk = 3u, K = 128u, I = 128u;
        std::vector<uint8_t> w1p, w1s, w2p, w2s;
        std::vector<double>  w1d, w2d;
        rand_mxfp4(rng, uint64_t(E) * I, K, &w1p, &w1s, &w1d);
        rand_mxfp4(rng, uint64_t(E) * K, I, &w2p, &w2s, &w2d);

        std::vector<uint16_t> x(size_t(T) * K);
        for (size_t i = 0; i < x.size(); ++i) x[i] = f2bf(rng.unif(0.2f, 1.0f));

        // Force blocks 1, 2, 3 of W1 negative (75% zero blocks after clamped_relu2), block 0 positive.
        for (uint32_t e = 0u; e < E; ++e) {
            for (uint32_t blk = 1u; blk < I / 32u; ++blk) {
                for (uint32_t r = 0u; r < 32u; ++r) {
                    const size_t off = (size_t(e) * I + blk * 32u + r) * (K / 2u);
                    for (uint32_t c = 0u; c < K / 2u; ++c) w1p[off + c] |= 0x88u;
                }
            }
            for (uint32_t r = 0u; r < K; ++r) {
                const size_t p_off = (size_t(e) * K + r) * (I / 2u);
                const size_t s_off = (size_t(e) * K + r) * (I / 32u);
                if (r == 0u) {
                    // Block 0 produces -0.0f; skipped blocks 1..3 must execute __fadd_rn(-0.0f, 0.0f) -> +0.0f!
                    for (uint32_t j = 0u; j < 16u; ++j) w2p[p_off + j] = 0x88u;
                    w2s[s_off] = 127u;
                } else if (r == 1u) {
                    // Inactive block 2 has UE8M0 = 255 -> 0 * inf = NaN must be preserved bit-for-bit!
                    w2s[s_off + 2u] = 255u;
                } else if (r == 2u) {
                    w2s[s_off + 1u] = 0u;
                }
            }
        }

        std::vector<int32_t> ids(size_t(T) * topk);
        std::vector<float>   wts(size_t(T) * topk);
        for (uint32_t t = 0u; t < T; ++t) {
            for (uint32_t k = 0u; k < topk; ++k) {
                ids[size_t(t) * topk + k] = static_cast<int32_t>((t + k) % 4u);
                wts[size_t(t) * topk + k] = 0.5f + 0.25f * float(k);
            }
        }

        DevBuf dx, dw1p, dw1s, dw2p, dw2s, dids, dwts, dws, dded, do0, do1;
        REQUIRE_OK(dx.upload(dev, st, x));
        REQUIRE_OK(dw1p.upload(dev, st, w1p));
        REQUIRE_OK(dw1s.upload(dev, st, w1s));
        REQUIRE_OK(dw2p.upload(dev, st, w2p));
        REQUIRE_OK(dw2s.upload(dev, st, w2s));
        REQUIRE_OK(dids.upload(dev, st, ids));
        REQUIRE_OK(dwts.upload(dev, st, wts));
        REQUIRE_OK(dws.alloc(dev, nc_mxfp4_moe_workspace_bytes(T, topk, I, K)));
        REQUIRE_OK(do0.alloc_sentinel(dev, st, uint64_t(T) * K * 2u, 0xCC));
        REQUIRE_OK(do1.alloc_sentinel(dev, st, uint64_t(T) * K * 2u, 0x33));

        REQUIRE_OK(nc_mxfp4_moe_forward(st, dx.view(), dw1p.view(), dw1s.view(), dw2p.view(), dw2s.view(), dids.view(),
                                        dwts.view(), dws.view(), do0.view(), T, E, topk, K, I, 16.0f, false));
        nc_set_moe_sparse_w2_override_for_test(1);
        const Status s1 = nc_mxfp4_moe_forward(st, dx.view(), dw1p.view(), dw1s.view(), dw2p.view(), dw2s.view(),
                                               dids.view(), dwts.view(), dws.view(), do1.view(), T, E, topk, K, I,
                                               16.0f, true);
        nc_set_moe_sparse_w2_override_for_test(-1);
        REQUIRE_OK(s1);

        std::vector<uint16_t> h0, h1;
        REQUIRE_OK(do0.download(st, &h0, size_t(T) * K));
        REQUIRE_OK(do1.download(st, &h1, size_t(T) * K));
        size_t diffs = count_bit_diffs(h0, h1);
        // Verify row 0 is +0.0f (0x0000, NOT -0.0f 0x8000!) and row 1 is NaN.
        const bool sign_and_nan_ok = (h1[0] == 0x0000u) && ((h1[1] & 0x7FFFu) > 0x7F80u);
        if (nc_mxfp4_moe_small_dedup_supported(T, E, topk)) {
            REQUIRE_OK(dded.alloc(dev, nc_mxfp4_moe_small_dedup_scratch_bytes(T, topk)));
            DevBuf ddd;
            REQUIRE_OK(ddd.alloc_sentinel(dev, st, uint64_t(T) * K * 2u, 0xAA));
            nc_set_moe_dedup_override_for_test(1);
            nc_set_moe_sparse_w2_override_for_test(1);
            const Status sdd = nc_mxfp4_moe_small_dedup(st, dx.view(), dw1p.view(), dw1s.view(), dw2p.view(),
                                                        dw2s.view(), dids.view(), dwts.view(), dws.view(), dded.view(),
                                                        ddd.view(), T, E, topk, K, I, 16.0f, true);
            nc_set_moe_sparse_w2_override_for_test(-1);
            nc_set_moe_dedup_override_for_test(-1);
            REQUIRE_OK(sdd);
            std::vector<uint16_t> hdd;
            REQUIRE_OK(ddd.download(st, &hdd, size_t(T) * K));
            diffs += count_bit_diffs(h0, hdd);
        }
        report(diffs == 0 && sign_and_nan_ok,
               "sparse_w2 (T=%u) 0-bit == dense incl. -0.0f->+0.0f & UE8M0=255 NaN (diffs=%zu)", T, diffs);
    }

    // 9a'. 4-wide group skip (opt-in default OFF): verify default/override contract & 0-bit == dense on both MoE paths.
    {
        const char* en = std::getenv("STATOR_NC_W7_SPARSE_W2_4W");
        const char* no = std::getenv("STATOR_NO_NC_W7_SPARSE_W2_4W");
        const bool  want_default = (en != nullptr && en[0] != '\0' && std::strcmp(en, "0") != 0) &&
                                   !(no != nullptr && no[0] != '\0' && std::strcmp(no, "0") != 0);
        nc_set_moe_sparse_w2_4w_override_for_test(-1);
        const bool def_ok = (nc_moe_sparse_w2_4w_enabled() == want_default);
        nc_set_moe_sparse_w2_4w_override_for_test(1);
        const bool on_ok = nc_moe_sparse_w2_4w_enabled();
        nc_set_moe_sparse_w2_4w_override_for_test(0);
        const bool off_ok = !nc_moe_sparse_w2_4w_enabled();
        nc_set_moe_sparse_w2_4w_override_for_test(-1);
        report(def_ok && on_ok && off_ok, "sparse_w2 4-wide opt-in default (%s) & test overrides",
               want_default ? "ON via env" : "OFF");
    }
    for (uint32_t trial = 0u; trial < 12u; ++trial) {
        const uint32_t       T = 1u + trial % 5u, E = 6u, topk = 3u, K = 128u, I = (trial % 2u) ? 256u : 1024u;
        std::vector<uint8_t> w1p, w1s, w2p, w2s;
        std::vector<double>  w1d, w2d;
        rand_mxfp4(rng, uint64_t(E) * I, K, &w1p, &w1s, &w1d);
        rand_mxfp4(rng, uint64_t(E) * K, I, &w2p, &w2s, &w2d);
        std::vector<uint16_t> x(size_t(T) * K);
        for (size_t i = 0; i < x.size(); ++i) x[i] = f2bf(rng.unif(0.2f, 1.0f));
        // Each aligned group of 4 W1 rows is forced all-negative (-> ReLU^2 == 0) with p ~ 0.75.
        for (size_t grp = 0u; grp < size_t(E) * I / 4u; ++grp) {
            if (rng.unif(0.0f, 1.0f) < 0.75f) {
                for (size_t c = grp * 4u * (K / 2u); c < (grp + 1u) * 4u * (K / 2u); ++c) w1p[c] |= 0x88u;
            }
        }
        for (uint32_t e = 0u; e < E; ++e) w2s[(size_t(e) * K + 1u) * (I / 32u)] = 255u; // NaN must survive skips
        std::vector<int32_t> ids(size_t(T) * topk);
        std::vector<float>   wts(size_t(T) * topk, 0.5f);
        for (size_t i = 0; i < ids.size(); ++i) ids[i] = static_cast<int32_t>((i % topk + i / topk) % E);

        DevBuf dx, dw1p, dw1s, dw2p, dw2s, dids, dwts, dws, dded;
        REQUIRE_OK(dx.upload(dev, st, x));
        REQUIRE_OK(dw1p.upload(dev, st, w1p));
        REQUIRE_OK(dw1s.upload(dev, st, w1s));
        REQUIRE_OK(dw2p.upload(dev, st, w2p));
        REQUIRE_OK(dw2s.upload(dev, st, w2s));
        REQUIRE_OK(dids.upload(dev, st, ids));
        REQUIRE_OK(dwts.upload(dev, st, wts));
        REQUIRE_OK(dws.alloc(dev, nc_mxfp4_moe_workspace_bytes(T, topk, I, K)));

        const bool dedup = nc_mxfp4_moe_small_dedup_supported(T, E, topk);
        if (dedup) REQUIRE_OK(dded.alloc(dev, nc_mxfp4_moe_small_dedup_scratch_bytes(T, topk)));
        std::vector<uint16_t> ref, got;
        size_t                diffs    = 0u;
        bool                  mode_ok  = true;
        for (uint32_t mode = 0u; mode < 3u; ++mode) { // 0 = dense, 1 = 4-wide grid path, 2 = 4-wide dedup path
            if (mode == 2u && !dedup) break;
            DevBuf out;
            REQUIRE_OK(out.alloc_sentinel(dev, st, uint64_t(T) * K * 2u, 0x5A));
            nc_set_moe_sparse_w2_override_for_test(mode == 0u ? 0 : 1);
            nc_set_moe_sparse_w2_4w_override_for_test(mode == 0u ? 0 : 1);
            nc_set_moe_dedup_override_for_test(mode == 2u ? 1 : 0);
            mode_ok = mode_ok && (nc_moe_sparse_w2_4w_enabled() == (mode != 0u));
            const Status s =
                mode == 2u ? nc_mxfp4_moe_small_dedup(st, dx.view(), dw1p.view(), dw1s.view(), dw2p.view(), dw2s.view(),
                                                      dids.view(), dwts.view(), dws.view(), dded.view(), out.view(), T,
                                                      E, topk, K, I, 16.0f, true)
                           : nc_mxfp4_moe_forward(st, dx.view(), dw1p.view(), dw1s.view(), dw2p.view(), dw2s.view(),
                                                  dids.view(), dwts.view(), dws.view(), out.view(), T, E, topk, K, I,
                                                  16.0f, true);
            nc_set_moe_sparse_w2_override_for_test(-1);
            nc_set_moe_sparse_w2_4w_override_for_test(-1);
            nc_set_moe_dedup_override_for_test(-1);
            REQUIRE_OK(s);
            REQUIRE_OK(out.download(st, mode == 0u ? &ref : &got, size_t(T) * K));
            if (mode != 0u) diffs += count_bit_diffs(ref, got);
        }
        report(diffs == 0u && mode_ok, "sparse_w2 4-wide (T=%u I=%u) 0-bit == dense, scattered zero groups (diffs=%zu)",
               T, I, diffs);
    }

    // 9b. Speculative Prefix Early-Rejection `lm_head` across BF16, FP8, and INT4-g32 (both legacy & W4 GEMV)
    for (uint32_t fmt = 0u; fmt < 3u; ++fmt) {
        const uint32_t        R = 4u, V = 256u, K = 256u;
        std::vector<uint16_t> w_bf = rand_bf16(rng, size_t(V) * K, -0.3f, 0.3f);
        std::vector<uint16_t> x_bf = rand_bf16(rng, size_t(R) * K, -0.4f, 0.4f);
        // Force an exact tie on row 1 between token 10 and token 42 (token 10 must win!).
        for (uint32_t c = 0u; c < K; ++c) {
            x_bf[size_t(1u) * K + c] = f2bf(0.5f);
            w_bf[size_t(10u) * K + c] = f2bf(1.75f);
            w_bf[size_t(42u) * K + c] = f2bf(1.75f);
        }

        DevBuf dw_bf, dw_fp8, dsc_fp8, dw_q4, dm_q4, dx, dlog_ref, dids_ref, dvals_ref;
        REQUIRE_OK(dw_bf.upload(dev, st, w_bf));
        REQUIRE_OK(dx.upload(dev, st, x_bf));
        if (fmt == 1u) {
            REQUIRE_OK(dw_fp8.alloc(dev, uint64_t(V) * K));
            REQUIRE_OK(dsc_fp8.alloc(dev, uint64_t(V) * 4u));
            REQUIRE_OK(launch_nc_fp8_quantize_rows(st, dw_bf.view(), dw_fp8.view(), dsc_fp8.view(), V, K));
        } else if (fmt == 2u) {
            REQUIRE_OK(dw_q4.alloc(dev, uint64_t(V) * (K / 2u)));
            REQUIRE_OK(dm_q4.alloc(dev, uint64_t(V) * (K / 32u) * 4u));
            REQUIRE_OK(launch_nc_int4_quantize_g32(st, dw_bf.view(), dw_q4.view(), dm_q4.view(), V, K));
        }
        REQUIRE_OK(dlog_ref.alloc_sentinel(dev, st, uint64_t(R) * V * 4u));
        REQUIRE_OK(dids_ref.alloc_sentinel(dev, st, uint64_t(R) * 4u));
        REQUIRE_OK(dvals_ref.alloc_sentinel(dev, st, uint64_t(R) * 4u));

        NcGemvSeg seg{};
        seg.n       = V;
        seg.ldc     = V;
        seg.out_f32 = true;
        seg.out     = dlog_ref.view();
        if (fmt == 2u) {
            seg.w        = dw_q4.view();
            seg.scale    = dm_q4.view();
            seg.int4_g32 = true;
        } else if (fmt == 1u) {
            seg.w     = dw_fp8.view();
            seg.scale = dsc_fp8.view();
            seg.fp8   = true;
        } else {
            seg.w = dw_bf.view();
        }
        REQUIRE_OK(launch_nc_gemv(st, dx.view(), R, K, &seg, 1u));
        REQUIRE_OK(launch_nc_argmax_f32(st, dlog_ref.view(), R, V, V, dids_ref.view(), dvals_ref.view()));
        std::vector<int32_t> ref_ids;
        std::vector<float>   ref_vals;
        REQUIRE_OK(dids_ref.download(st, &ref_ids, R));
        REQUIRE_OK(dvals_ref.download(st, &ref_vals, R));

        // Row 0 matches true winner; row 1 drafts 42 while seed has tied lower-ID 10 -> must early-reject at row 1
        // (`active_rows == 2`)!
        const std::vector<int32_t> drafts = {ref_ids[0], 42, ref_ids[2]};
        const std::vector<int32_t> seeds  = {0, 1, 10, 15, 99};
        DevBuf                     ddrafts, dseeds, dact, dlog_er, dids_er, dvals_er;
        REQUIRE_OK(ddrafts.upload(dev, st, drafts));
        REQUIRE_OK(dseeds.upload(dev, st, seeds));
        REQUIRE_OK(dact.alloc_sentinel(dev, st, 16u));
        REQUIRE_OK(dlog_er.alloc_sentinel(dev, st, uint64_t(R) * V * 4u));
        REQUIRE_OK(dids_er.alloc_sentinel(dev, st, uint64_t(R) * 4u));
        REQUIRE_OK(dvals_er.alloc_sentinel(dev, st, uint64_t(R) * 4u));

        for (int w4_mode : {0, 1}) {
            nc_set_gemv_w4_override_for_test(w4_mode);
            NcGemvSeg seg_er = seg;
            seg_er.out       = dlog_er.view();
            const BufferView act_v = dact.view(0u, 4u);
            REQUIRE_OK(launch_nc_lmhead_early_reject_seed(st, dx.view(), seg_er, ddrafts.view(), dseeds.view(),
                                                          static_cast<uint32_t>(seeds.size()), act_v, R, K));
            REQUIRE_OK(launch_nc_gemv(st, dx.view(), R, K, &seg_er, 1u, act_v));
            REQUIRE_OK(launch_nc_argmax_f32(st, dlog_er.view(), R, V, V, dids_er.view(), dvals_er.view(), act_v));
            nc_set_gemv_w4_override_for_test(-1);

            std::vector<uint32_t> h_act;
            std::vector<int32_t>  er_ids;
            std::vector<float>    er_vals;
            REQUIRE_OK(dact.download(st, &h_act, 1u));
            REQUIRE_OK(dids_er.download(st, &er_ids, R));
            REQUIRE_OK(dvals_er.download(st, &er_vals, R));
            const bool ok = (h_act[0] == 2u) && (er_ids[0] == ref_ids[0]) && (er_ids[1] == 10) && (er_ids[2] == -1) &&
                            (er_ids[3] == -1) && (f2u(er_vals[0]) == f2u(ref_vals[0])) &&
                            (f2u(er_vals[1]) == f2u(ref_vals[1]));
            report(ok, "early_reject_lmhead (fmt=%u w4=%d) tie-reject@row1 active=%u ids=[%d,%d,%d,%d]", fmt, w4_mode,
                   h_act[0], er_ids[0], er_ids[1], er_ids[2], er_ids[3]);
        }
    }
}

// =====================================================================================================================
// 10. PDL: rmsnorm -> GEMV with programmatic launch is 0-bit identical to serialized, eager and inside a CUDA Graph
// =====================================================================================================================
void test_gemv_pdl(CudaDevice& dev, CudaStream& st) {
    std::printf("\n[10] PDL rmsnorm -> GEMV 0-bit parity (eager + CUDA Graph)\n");
    TestRng        rng(10010);
    const uint32_t R = 4u, D = 4096u, N = 2048u;
    const auto     w  = rand_bf16(rng, size_t(N) * D, -0.2f, 0.2f);
    const auto     nw = rand_bf16(rng, D, 0.5f, 1.5f);
    DevBuf         dx, dw, dnw, dy, dout;
    REQUIRE_OK(dw.upload(dev, st, w));
    REQUIRE_OK(dnw.upload(dev, st, nw));
    REQUIRE_OK(dx.alloc(dev, uint64_t(R) * D * 2u));
    REQUIRE_OK(dy.alloc_sentinel(dev, st, uint64_t(R) * D * 2u, 0xFF));
    REQUIRE_OK(dout.alloc_sentinel(dev, st, uint64_t(R) * N * 2u, 0xFF));

    NcGemvSeg seg{};
    seg.w   = dw.view();
    seg.n   = N;
    seg.ldc = N;
    seg.out = dout.view();

    const auto run = [&]() {
        Status s = launch_rmsnorm_bf16(st, dx.view(), dnw.view(), dy.view(), R, D, 1e-5f);
        if (s.ok()) s = launch_nc_gemv(st, dy.view(), R, D, &seg, 1u);
        return s;
    };

    const cudaStream_t cs = static_cast<cudaStream_t>(st.raw_stream());
    cudaGraph_t        graph{};
    cudaGraphExec_t    exec{};
    nc_set_gemv_pdl_override_for_test(1);
    const cudaError_t begin = cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal);
    const Status      cap   = run();
    const cudaError_t end   = cudaStreamEndCapture(cs, &graph);
    nc_set_gemv_pdl_override_for_test(-1);
    REQUIRE_OK(cap);
    const bool have_graph = begin == cudaSuccess && end == cudaSuccess &&
                            cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess;
    report(have_graph, "PDL chain captures into a CUDA Graph");
    if (!have_graph) return;

    size_t diffs = 0u;
    for (uint32_t it = 0u; it < 16u; ++it) {
        const auto x = rand_bf16(rng, size_t(R) * D);
        // In-place updates only: the captured graph holds these device addresses.
        REQUIRE_OK(st.copy_h2d_async(dx.view(), x.data(), x.size() * 2u));
        std::vector<uint16_t> out[3];
        for (uint32_t mode = 0u; mode < 3u; ++mode) { // serialized, PDL eager, PDL graph
            REQUIRE_OK(st.memset_async(dy.view(), 0xFF, uint64_t(R) * D * 2u));
            REQUIRE_OK(st.memset_async(dout.view(), 0xFF, uint64_t(R) * N * 2u));
            if (mode < 2u) {
                nc_set_gemv_pdl_override_for_test(mode == 0u ? 0 : 1);
                const Status s = run();
                nc_set_gemv_pdl_override_for_test(-1);
                REQUIRE_OK(s);
            } else {
                const cudaError_t le = cudaGraphLaunch(exec, cs);
                report(le == cudaSuccess, "cudaGraphLaunch (PDL chain)");
            }
            REQUIRE_OK(dout.download(st, &out[mode], size_t(R) * N));
        }
        diffs += count_bit_diffs(out[0], out[1]) + count_bit_diffs(out[0], out[2]);
    }
    (void)cudaGraphExecDestroy(exec);
    (void)cudaGraphDestroy(graph);
    report(diffs == 0u, "PDL eager + graph 0-bit == serialized (diffs=%zu)", diffs);
}

// =====================================================================================================================
// 11. Wave 9: Branchless `__byte_perm` INT4->E4M3 LUT (all 31 deltas [-15..+15]), 128x64 2-stage trunk MMA +
//     `reuse_quant`, fused `clamped_relu2` + 0-bit sparse `w2` GEMV, and multi-input `(x, K)` grouped GEMV
// =====================================================================================================================
void test_wave9_kernels(CudaDevice& dev, CudaStream& st) {
    std::printf("\n[11] Wave 9 INT4->E4M3 LUT, 128x64 Trunk MMA + reuse_quant, Fused ReLU^2 Sparse GEMV & Multi-Input Grouping\n");

    // 11a. Exhaustive GPU check of all 16 x 16 = 256 (nib, zp) pairs (all 31 signed deltas [-15..+15] x 8 nibbles)
    {
        DevBuf dprobe;
        REQUIRE_OK(dprobe.alloc_sentinel(dev, st, 512u * sizeof(uint32_t), 0xEE));
        REQUIRE_OK(nc_int4_e4m3_lut_probe(st, dprobe.view(0u, 512u * sizeof(uint32_t))));
        std::vector<uint32_t> got;
        REQUIRE_OK(dprobe.download(st, &got, 512u));

        uint32_t delta_mask = 0u; // bit (delta + 15) for delta in [-15..+15] -> 31 bits 0x7FFFFFFFu
        size_t   mismatches = 0u;
        for (uint32_t zp = 0u; zp < 16u; ++zp) {
            for (uint32_t nib = 0u; nib < 16u; ++nib) {
                const int     delta = static_cast<int>(nib) - static_cast<int>(zp);
                const uint8_t ref_b = f32_to_e4m3fn_host(static_cast<float>(delta));
                // Verify exact integer decode & +0.0 (0x00, never -0.0 0x80) at delta == 0.
                const bool exact_val = (e4m3fn_to_d(ref_b) == static_cast<double>(delta)) &&
                                       (delta != 0 || ref_b == 0x00u);
                if (!exact_val) ++mismatches;
                delta_mask |= (1u << static_cast<uint32_t>(delta + 15));

                const uint32_t idx  = zp * 16u + nib;
                const uint32_t exp4 = uint32_t(ref_b) * 0x01010101u;
                if (got[2u * idx] != exp4 || got[2u * idx + 1u] != exp4) ++mismatches;
            }
        }
        report(mismatches == 0u && delta_mask == 0x7FFFFFFFu,
               "__byte_perm INT4->E4M3 LUT: all 256 (nib, zp) pairs & 31 deltas [-15..+15] x 8 lanes exact (mism=%zu)",
               mismatches);
    }

    // 11b. 128x64 2-stage `nc_fp8_trunk_mma` (INT4 & FP8, M non-multiple of 128, N non-multiple of 64, ldc > N) + reuse_quant
    if (dev.caps().sm_major >= 9) {
        TestRng rng(90911);
        for (bool int4 : {false, true}) {
            const uint32_t M = 131u, N0 = 66u, N1 = 130u, LDC1 = 144u, K = 96u; // kc = 3 (odd wrap), M%128=3, N%64=2
            const auto     x = rand_bf16(rng, size_t(M) * K, -1.0f, 1.0f);

            auto make_w = [&](uint32_t N, std::vector<uint8_t>* wq, std::vector<uint32_t>* meta,
                              std::vector<float>* fsc, std::vector<double>* wd) {
                wd->resize(size_t(N) * K);
                if (int4) {
                    const auto w_bf = rand_bf16(rng, size_t(N) * K, -0.5f, 0.5f);
                    int4_quantize_g32_ref(w_bf, N, K, wq, meta);
                    for (uint32_t r = 0u; r < N; ++r) {
                        for (uint32_t c = 0u; c < K; ++c) (*wd)[size_t(r) * K + c] = int4_g32_to_d(*wq, *meta, r, c, K);
                    }
                } else {
                    wq->resize(size_t(N) * K);
                    fsc->resize(N);
                    for (uint32_t r = 0u; r < N; ++r) (*fsc)[r] = rng.unif(0.002f, 0.02f);
                    for (size_t i = 0u; i < wq->size(); ++i) {
                        uint8_t c = static_cast<uint8_t>(rng.below(256u));
                        if ((c & 0x7Fu) == 0x7Fu) c = 0u;
                        (*wq)[i] = c;
                        (*wd)[i] = e4m3fn_to_d(c) * static_cast<double>((*fsc)[i / K]);
                    }
                }
            };

            std::vector<uint8_t>  wq0, wq1;
            std::vector<uint32_t> m0, m1;
            std::vector<float>    fs0, fs1;
            std::vector<double>   wd0, wd1;
            make_w(N0, &wq0, &m0, &fs0, &wd0);
            make_w(N1, &wq1, &m1, &fs1, &wd1);

            DevBuf dx, dx_poison, dwq0, daux0, dwq1, daux1, dscr, dscr_fresh, dout0, dout1_reuse, dout1_fresh;
            REQUIRE_OK(dx.upload(dev, st, x));
            // Poisoned x buffer passed on sibling reuse_quant=true call to prove x_bf16 is NOT re-quantized!
            const std::vector<uint16_t> x_zeros(size_t(M) * K, 0u);
            REQUIRE_OK(dx_poison.upload(dev, st, x_zeros));
            REQUIRE_OK(dwq0.upload(dev, st, wq0));
            REQUIRE_OK(dwq1.upload(dev, st, wq1));
            if (int4) {
                REQUIRE_OK(daux0.upload(dev, st, m0));
                REQUIRE_OK(daux1.upload(dev, st, m1));
            } else {
                REQUIRE_OK(daux0.upload(dev, st, fs0));
                REQUIRE_OK(daux1.upload(dev, st, fs1));
            }
            const uint64_t scr_b = nc_fp8_trunk_scratch_bytes(M, K);
            REQUIRE_OK(dscr.alloc_sentinel(dev, st, scr_b, 0xFF));
            REQUIRE_OK(dscr_fresh.alloc_sentinel(dev, st, scr_b, 0xAA));
            REQUIRE_OK(dout0.alloc_sentinel(dev, st, uint64_t(M) * N0 * 4u, 0x55));
            REQUIRE_OK(dout1_reuse.alloc_sentinel(dev, st, uint64_t(M) * LDC1 * 2u, 0x5A));
            REQUIRE_OK(dout1_fresh.alloc_sentinel(dev, st, uint64_t(M) * LDC1 * 2u, 0x5A));

            // Sibling 0 quantizes dx into dscr; Sibling 1 reuses dscr (passing zeroed dx_poison!) with BF16 ldc > N1.
            REQUIRE_OK(nc_fp8_trunk_mma(st, dx.view(), dwq0.view(0, wq0.size()),
                                        daux0.view(0, int4 ? m0.size() * 4u : fs0.size() * 4u), dscr.view(0, scr_b),
                                        dout0.view(), M, N0, K, N0, /*out_f32=*/true, int4, /*reuse_quant=*/false));
            REQUIRE_OK(nc_fp8_trunk_mma(st, dx_poison.view(), dwq1.view(0, wq1.size()),
                                        daux1.view(0, int4 ? m1.size() * 4u : fs1.size() * 4u), dscr.view(0, scr_b),
                                        dout1_reuse.view(), M, N1, K, LDC1, /*out_f32=*/false, int4,
                                        /*reuse_quant=*/true));
            REQUIRE_OK(nc_fp8_trunk_mma(st, dx.view(), dwq1.view(0, wq1.size()),
                                        daux1.view(0, int4 ? m1.size() * 4u : fs1.size() * 4u),
                                        dscr_fresh.view(0, scr_b), dout1_fresh.view(), M, N1, K, LDC1,
                                        /*out_f32=*/false, int4, /*reuse_quant=*/false));

            std::vector<float>    h0;
            std::vector<uint16_t> h1_reuse, h1_fresh;
            REQUIRE_OK(dout0.download(st, &h0, size_t(M) * N0));
            REQUIRE_OK(dout1_reuse.download(st, &h1_reuse, size_t(M) * LDC1));
            REQUIRE_OK(dout1_fresh.download(st, &h1_fresh, size_t(M) * LDC1));

            const size_t reuse_diffs = count_bit_diffs(h1_reuse, h1_fresh);
            bool         pad_ok      = true;
            for (uint32_t r = 0u; r < M && pad_ok; ++r) {
                for (uint32_t c = N1; c < LDC1; ++c) {
                    if (h1_reuse[size_t(r) * LDC1 + c] != 0x5A5Au) pad_ok = false;
                }
            }
            // Check quantized oracle rel_l2 on dout0
            double num = 0.0, den = 0.0;
            for (uint32_t r = 0u; r < M; ++r) {
                float amax = 0.0f;
                for (uint32_t k = 0u; k < K; ++k) amax = std::max(amax, std::fabs(bf2f(x[size_t(r) * K + k])));
                const float inv = amax > 1e-30f ? (448.0f / amax) : 0.0f;
                const float xs  = amax > 1e-30f ? (amax / 448.0f) : 0.0f;
                for (uint32_t n = 0u; n < N0; ++n) {
                    double ref = 0.0;
                    for (uint32_t k = 0u; k < K; ++k) {
                        const uint8_t qc = f32_to_e4m3fn_host(bf2f(x[size_t(r) * K + k]) * inv);
                        ref += (e4m3fn_to_d(qc) * static_cast<double>(xs)) * wd0[size_t(n) * K + k];
                    }
                    const double g = static_cast<double>(h0[size_t(r) * N0 + n]);
                    num += (g - ref) * (g - ref);
                    den += ref * ref;
                }
            }
            const double rel = std::sqrt(num / std::max(den, 1e-30));
            report(rel < 1e-5 && reuse_diffs == 0u && pad_ok,
                   "nc_fp8_trunk_mma 128x64 (%s, M=%u N=%u/%u K=%u) rel_l2=%.3g reuse_diffs=%zu pad_ok=%d",
                   int4 ? "int4" : "fp8", M, N0, N1, K, rel, reuse_diffs, int(pad_ok));
        }
    }

    // 11c. Knob & override contracts for STATOR_NC_W9_SPARSE_FFN (opt-in default OFF) and
    //      STATOR_NO_NC_W9_GROUP_GEMV (default ON)
    {
        auto yes_env = [](const char* name) {
            const char* e = std::getenv(name);
            return e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0;
        };
        {
            const bool want_sparse = yes_env("STATOR_NC_W9_SPARSE_FFN") && !yes_env("STATOR_NO_NC_W9_SPARSE_FFN");
            nc_set_w9_sparse_ffn_override_for_test(-1);
            const bool d_ok = (nc_w9_sparse_ffn_enabled() == want_sparse);
            nc_set_w9_sparse_ffn_override_for_test(0);
            const bool off_ok = !nc_w9_sparse_ffn_enabled();
            nc_set_w9_sparse_ffn_override_for_test(1);
            const bool on_ok = nc_w9_sparse_ffn_enabled();
            nc_set_w9_sparse_ffn_override_for_test(-1);
            report(d_ok && off_ok && on_ok,
                   "STATOR_NC_W9_SPARSE_FFN opt-in default-OFF / override contract");
        }
        {
            const bool want_group = !yes_env("STATOR_NO_NC_W9_GROUP_GEMV");
            nc_set_w9_group_gemv_override_for_test(-1);
            const bool d_ok = (nc_w9_group_gemv_enabled() == want_group);
            nc_set_w9_group_gemv_override_for_test(0);
            const bool off_ok = !nc_w9_group_gemv_enabled();
            nc_set_w9_group_gemv_override_for_test(1);
            const bool on_ok = nc_w9_group_gemv_enabled();
            nc_set_w9_group_gemv_override_for_test(-1);
            report(d_ok && off_ok && on_ok,
                   "STATOR_NO_NC_W9_GROUP_GEMV default-ON / override contract");
        }
    }

    // 11d. Fused `launch_nc_gemv_relu2_sparse` 0-bit == unfused `nc_clamped_relu2_bf16 + launch_nc_gemv`
    //      across INT4-g32, FP8, BF16; R = 1..4 (plus R=1 == R=4 rows-exact); K in {64, 512, 4096, 12288}
    //      (~85% group-sparse + +0.0f / -0.0f / large clamp saturation / 100%-zero all-negative rows + CUDA Graph).
    {
        TestRng        rng(90912);
        const uint32_t ks[4]     = {64u, 512u, 4096u, 12288u}; // exercises L in {8, 16, 32} and 12-word mask @ 12288
        const float    clamps[3] = {16.0f, 4.0f, 64.0f};
        for (uint32_t fmt = 0u; fmt < 3u; ++fmt) {
            size_t total_diffs = 0u;
            size_t g0_diffs    = 0u;
            bool   zero_sign_ok = true;
            for (uint32_t ki = 0u; ki < 4u; ++ki) {
                const uint32_t K     = ks[ki];
                const uint32_t N     = (K == 12288u) ? 96u : 192u;
                const uint32_t LDC   = N + 16u;
                const uint32_t R_max = 4u;
                const float    clamp = clamps[(fmt + ki) % 3u];

                const auto w_bf = rand_bf16(rng, size_t(N) * K, -0.4f, 0.4f);
                // Build ~85% 32-wide group-sparse pre-ReLU^2 input across R_max rows, plus edge values.
                std::vector<uint16_t> x_pre(size_t(R_max) * K);
                const uint32_t        ngrp = K / 32u;
                for (uint32_t g = 0u; g < ngrp; ++g) {
                    const bool all_neg_grp = (rng.unif(0.0f, 1.0f) < 0.85f);
                    for (uint32_t r = 0u; r < R_max; ++r) {
                        for (uint32_t j = 0u; j < 32u; ++j) {
                            float v = all_neg_grp ? rng.unif(-4.0f, -0.001f) : rng.unif(-2.0f, 1.5f);
                            x_pre[size_t(r) * K + g * 32u + j] = f2bf(v);
                        }
                    }
                }
                // Inject exact +0.0f (0x0000), -0.0f (0x8000), huge negative (-500), huge positive (+500 -> clamp^2),
                // and force row 2 completely negative/-0.0f (100% sparse row -> must output +0.0f 0x0000, never -0.0f!).
                x_pre[0]     = 0x0000u; // +0.0f
                x_pre[1]     = 0x8000u; // -0.0f
                x_pre[2]     = f2bf(500.0f);
                x_pre[3]     = f2bf(-500.0f);
                x_pre[K + 5] = 0x8000u;
                for (uint32_t c = 0u; c < K; ++c) {
                    x_pre[2u * K + c] = (c & 1u) ? uint16_t(0x8000u) : f2bf(-1.25f);
                }

                DevBuf dw_bf, dw_fp8, dsc_fp8, dw_q4, dm_q4, dx_pre, dx_act;
                REQUIRE_OK(dw_bf.upload(dev, st, w_bf));
                REQUIRE_OK(dx_pre.upload(dev, st, x_pre));
                REQUIRE_OK(dx_act.alloc(dev, uint64_t(R_max) * K * 2u));
                if (fmt == 1u) {
                    REQUIRE_OK(dw_fp8.alloc(dev, uint64_t(N) * K));
                    REQUIRE_OK(dsc_fp8.alloc(dev, uint64_t(N) * 4u));
                    REQUIRE_OK(launch_nc_fp8_quantize_rows(st, dw_bf.view(), dw_fp8.view(), dsc_fp8.view(), N, K));
                } else if (fmt == 2u) {
                    REQUIRE_OK(dw_q4.alloc(dev, uint64_t(N) * (K / 2u)));
                    REQUIRE_OK(dm_q4.alloc(dev, uint64_t(N) * (K / 32u) * 4u));
                    REQUIRE_OK(launch_nc_int4_quantize_g32(st, dw_bf.view(), dw_q4.view(), dm_q4.view(), N, K));
                }

                NcGemvSeg base_seg{};
                base_seg.n   = N;
                base_seg.ldc = LDC;
                if (fmt == 2u) {
                    base_seg.w        = dw_q4.view();
                    base_seg.scale    = dm_q4.view();
                    base_seg.int4_g32 = true;
                } else if (fmt == 1u) {
                    base_seg.w     = dw_fp8.view();
                    base_seg.scale = dsc_fp8.view();
                    base_seg.fp8   = true;
                } else {
                    base_seg.w = dw_bf.view();
                }

                // Compute R=1 fused outputs for each row 0..3 to check R=1 == R=4 rows-exactness!
                std::vector<uint16_t> r1_rows(size_t(R_max) * LDC);
                for (uint32_t r = 0u; r < R_max; ++r) {
                    DevBuf do1;
                    REQUIRE_OK(do1.alloc_sentinel(dev, st, uint64_t(LDC) * 2u, 0x5A));
                    NcGemvSeg s1 = base_seg;
                    s1.out       = do1.view();
                    REQUIRE_OK(launch_nc_gemv_relu2_sparse(
                        st, dx_pre.view(uint64_t(r) * K * 2u, uint64_t(K) * 2u), 1u, K, clamp, s1));
                    std::vector<uint16_t> h1;
                    REQUIRE_OK(do1.download(st, &h1, LDC));
                    std::copy(h1.begin(), h1.end(), r1_rows.begin() + size_t(r) * LDC);
                }
                for (uint32_t col = 0u; col < N; ++col) {
                    if (r1_rows[2u * LDC + col] != 0x0000u) zero_sign_ok = false; // row 2 is 100% zero -> +0.0f!
                }

                for (uint32_t R = 1u; R <= R_max; ++R) {
                    for (bool out_f32 : {false, true}) {
                        const uint64_t eb = out_f32 ? 4u : 2u;
                        DevBuf         do_ref, do_fused;
                        REQUIRE_OK(do_ref.alloc_sentinel(dev, st, uint64_t(R) * LDC * eb, 0x5A));
                        REQUIRE_OK(do_fused.alloc_sentinel(dev, st, uint64_t(R) * LDC * eb, 0x5A));

                        // Unfused reference: nc_clamped_relu2_bf16 + launch_nc_gemv
                        REQUIRE_OK(nc_clamped_relu2_bf16(st, dx_pre.view(0u, uint64_t(R) * K * 2u),
                                                         dx_act.view(0u, uint64_t(R) * K * 2u), uint64_t(R) * K,
                                                         clamp));
                        NcGemvSeg s_ref = base_seg;
                        s_ref.out_f32   = out_f32;
                        s_ref.out       = do_ref.view();
                        REQUIRE_OK(launch_nc_gemv(st, dx_act.view(0u, uint64_t(R) * K * 2u), R, K, &s_ref, 1u));

                        // Fused sparse kernel
                        NcGemvSeg s_fus = base_seg;
                        s_fus.out_f32   = out_f32;
                        s_fus.out       = do_fused.view();
                        REQUIRE_OK(launch_nc_gemv_relu2_sparse(st, dx_pre.view(0u, uint64_t(R) * K * 2u), R, K, clamp,
                                                               s_fus));

                        if (out_f32) {
                            std::vector<float> href, hfus;
                            REQUIRE_OK(do_ref.download(st, &href, size_t(R) * LDC));
                            REQUIRE_OK(do_fused.download(st, &hfus, size_t(R) * LDC));
                            total_diffs += count_bit_diffs(href, hfus);
                        } else {
                            std::vector<uint16_t> href, hfus;
                            REQUIRE_OK(do_ref.download(st, &href, size_t(R) * LDC));
                            REQUIRE_OK(do_fused.download(st, &hfus, size_t(R) * LDC));
                            total_diffs += count_bit_diffs(href, hfus);
                            if (R == R_max) g0_diffs += count_bit_diffs(r1_rows, hfus);
                        }
                    }
                }
            }
            report(total_diffs == 0u && g0_diffs == 0u && zero_sign_ok,
                   "nc_gemv_exact_w4_relu2_sparse (fmt=%u, K=64..12288, R=1..4) 0-bit == unfused (diffs=%zu g0=%zu +0_ok=%d)",
                   fmt, total_diffs, g0_diffs, int(zero_sign_ok));
        }
    }

    // 11e. Multi-input `(x, K)` grouped `launch_nc_gemv` 0-bit == separate GEMVs across mixed `(x, K, lpr, fmt, out_f32)`
    {
        TestRng        rng(90913);
        const uint32_t R_max = 8u;
        // 4 distinct activation buffers with K in {256 (lpr=8), 768 (lpr=16), 3072 (lpr=32), 3072 (sc_in)}
        const uint32_t K0 = 256u, K1 = 768u, K2 = 3072u, K3 = 3072u;
        const uint32_t N0 = 96u, N1 = 384u, N2a = 256u, N2b = 128u, LDC2 = 512u, N3_gate = 128u, N3_down = 192u;

        const auto x0 = rand_bf16(rng, size_t(R_max) * K0);
        const auto x1 = rand_bf16(rng, size_t(R_max) * K1);
        const auto x2 = rand_bf16(rng, size_t(R_max) * K2);
        const auto x3 = rand_bf16(rng, size_t(R_max) * K3);

        const auto w0_bf     = rand_bf16(rng, size_t(N0) * K0, -0.3f, 0.3f);
        const auto w1_bf     = rand_bf16(rng, size_t(N1) * K1, -0.3f, 0.3f);
        const auto w2a_bf    = rand_bf16(rng, size_t(N2a) * K2, -0.3f, 0.3f);
        const auto w2b_bf    = rand_bf16(rng, size_t(N2b) * K2, -0.3f, 0.3f);
        const auto w3g_bf    = rand_bf16(rng, size_t(N3_gate) * K3, -0.3f, 0.3f);
        const auto w3d_bf    = rand_bf16(rng, size_t(N3_down) * K3, -0.3f, 0.3f);

        DevBuf dx0, dx1, dx2, dx3;
        REQUIRE_OK(dx0.upload(dev, st, x0));
        REQUIRE_OK(dx1.upload(dev, st, x1));
        REQUIRE_OK(dx2.upload(dev, st, x2));
        REQUIRE_OK(dx3.upload(dev, st, x3));

        auto quant_i4 = [&](const std::vector<uint16_t>& wb, uint32_t N, uint32_t K, DevBuf* dq, DevBuf* dm) -> Status {
            DevBuf dbf;
            Status s = dbf.upload(dev, st, wb);
            if (!s.ok()) return s;
            s = dq->alloc(dev, uint64_t(N) * (K / 2u));
            if (!s.ok()) return s;
            s = dm->alloc(dev, uint64_t(N) * (K / 32u) * 4u);
            if (!s.ok()) return s;
            return launch_nc_int4_quantize_g32(st, dbf.view(), dq->view(), dm->view(), N, K);
        };

        DevBuf dw0_q4, dm0_q4, dw1_q4, dm1_q4, dw2a_q4, dm2a_q4, dw2b_fp8, dsc2b_fp8, dw3g_bf, dw3d_q4, dm3d_q4;
        REQUIRE_OK(quant_i4(w0_bf, N0, K0, &dw0_q4, &dm0_q4));
        REQUIRE_OK(quant_i4(w1_bf, N1, K1, &dw1_q4, &dm1_q4));
        REQUIRE_OK(quant_i4(w2a_bf, N2a, K2, &dw2a_q4, &dm2a_q4));
        {
            DevBuf dbf;
            REQUIRE_OK(dbf.upload(dev, st, w2b_bf));
            REQUIRE_OK(dw2b_fp8.alloc(dev, uint64_t(N2b) * K2));
            REQUIRE_OK(dsc2b_fp8.alloc(dev, uint64_t(N2b) * 4u));
            REQUIRE_OK(launch_nc_fp8_quantize_rows(st, dbf.view(), dw2b_fp8.view(), dsc2b_fp8.view(), N2b, K2));
        }
        REQUIRE_OK(dw3g_bf.upload(dev, st, w3g_bf));
        REQUIRE_OK(quant_i4(w3d_bf, N3_down, K3, &dw3d_q4, &dm3d_q4));

        size_t diffs = 0u;
        for (int w4_mode : {0, 1}) {
            nc_set_gemv_w4_override_for_test(w4_mode);
            for (uint32_t R : {1u, 2u, 4u, 8u}) {
                DevBuf go0, go1, go2, go3g, go3d;
                DevBuf so0, so1, so2, so3g, so3d;
                REQUIRE_OK(go0.alloc_sentinel(dev, st, uint64_t(R) * N0 * 2u, 0x3C));
                REQUIRE_OK(go1.alloc_sentinel(dev, st, uint64_t(R) * N1 * 2u, 0x3C));
                REQUIRE_OK(go2.alloc_sentinel(dev, st, uint64_t(R) * LDC2 * 2u, 0x3C));
                REQUIRE_OK(go3g.alloc_sentinel(dev, st, uint64_t(R) * N3_gate * 4u, 0x3C));
                REQUIRE_OK(go3d.alloc_sentinel(dev, st, uint64_t(R) * N3_down * 2u, 0x3C));

                REQUIRE_OK(so0.alloc_sentinel(dev, st, uint64_t(R) * N0 * 2u, 0x3C));
                REQUIRE_OK(so1.alloc_sentinel(dev, st, uint64_t(R) * N1 * 2u, 0x3C));
                REQUIRE_OK(so2.alloc_sentinel(dev, st, uint64_t(R) * LDC2 * 2u, 0x3C));
                REQUIRE_OK(so3g.alloc_sentinel(dev, st, uint64_t(R) * N3_gate * 4u, 0x3C));
                REQUIRE_OK(so3d.alloc_sentinel(dev, st, uint64_t(R) * N3_down * 2u, 0x3C));

                auto build_segs = [&](DevBuf& o0, DevBuf& o1, DevBuf& o2, DevBuf& o3g, DevBuf& o3d,
                                      std::array<NcGemvSeg, 6>* s) {
                    *s                = {};
                    (*s)[0].w         = dw0_q4.view();
                    (*s)[0].scale     = dm0_q4.view();
                    (*s)[0].int4_g32  = true;
                    (*s)[0].n         = N0;
                    (*s)[0].out       = o0.view();
                    (*s)[0].x         = dx0.view(0u, uint64_t(R) * K0 * 2u);
                    (*s)[0].k         = K0;

                    (*s)[1].w         = dw1_q4.view();
                    (*s)[1].scale     = dm1_q4.view();
                    (*s)[1].int4_g32  = true;
                    (*s)[1].n         = N1;
                    (*s)[1].out       = o1.view();
                    (*s)[1].x         = dx1.view(0u, uint64_t(R) * K1 * 2u);
                    (*s)[1].k         = K1;

                    (*s)[2].w         = dw2a_q4.view();
                    (*s)[2].scale     = dm2a_q4.view();
                    (*s)[2].int4_g32  = true;
                    (*s)[2].n         = N2a;
                    (*s)[2].ldc       = LDC2;
                    (*s)[2].out       = o2.view();
                    (*s)[2].x         = dx2.view(0u, uint64_t(R) * K2 * 2u);
                    (*s)[2].k         = K2;

                    (*s)[3].w         = dw2b_fp8.view();
                    (*s)[3].scale     = dsc2b_fp8.view();
                    (*s)[3].fp8       = true;
                    (*s)[3].n         = N2b;
                    (*s)[3].ldc       = LDC2;
                    (*s)[3].out       = o2.view(uint64_t(N2a) * 2u);
                    (*s)[3].x         = dx2.view(0u, uint64_t(R) * K2 * 2u);
                    (*s)[3].k         = K2;

                    (*s)[4].w         = dw3g_bf.view();
                    (*s)[4].n         = N3_gate;
                    (*s)[4].out_f32   = true;
                    (*s)[4].out       = o3g.view();
                    (*s)[4].x         = dx3.view(0u, uint64_t(R) * K3 * 2u);
                    (*s)[4].k         = K3;

                    (*s)[5].w         = dw3d_q4.view();
                    (*s)[5].scale     = dm3d_q4.view();
                    (*s)[5].int4_g32  = true;
                    (*s)[5].n         = N3_down;
                    (*s)[5].out       = o3d.view();
                    (*s)[5].x         = dx3.view(0u, uint64_t(R) * K3 * 2u);
                    (*s)[5].k         = K3;
                };

                std::array<NcGemvSeg, 6> gsegs, ssegs;
                build_segs(go0, go1, go2, go3g, go3d, &gsegs);
                build_segs(so0, so1, so2, so3g, so3d, &ssegs);

                // Grouped single call (invalid launch-level x_bf16 -> every segment uses its own `(x, k)`!)
                const Status sg = launch_nc_gemv(st, BufferView{}, R, 0u, gsegs.data(), 6u);
                if (!sg.ok()) {
                    nc_set_gemv_w4_override_for_test(-1);
                    REQUIRE_OK(sg);
                }
                // Separate single-segment calls
                for (uint32_t i = 0u; i < 6u; ++i) {
                    NcGemvSeg one = ssegs[i];
                    const BufferView xv = one.x;
                    const uint32_t   kv = one.k;
                    one.x               = BufferView{};
                    one.k               = 0u;
                    const Status ss     = launch_nc_gemv(st, xv, R, kv, &one, 1u);
                    if (!ss.ok()) {
                        nc_set_gemv_w4_override_for_test(-1);
                        REQUIRE_OK(ss);
                    }
                }

                std::vector<uint16_t> hgo0, hso0, hgo1, hso1, hgo2, hso2, hgo3d, hso3d;
                std::vector<float>    hgo3g, hso3g;
                REQUIRE_OK(go0.download(st, &hgo0, size_t(R) * N0));
                REQUIRE_OK(so0.download(st, &hso0, size_t(R) * N0));
                REQUIRE_OK(go1.download(st, &hgo1, size_t(R) * N1));
                REQUIRE_OK(so1.download(st, &hso1, size_t(R) * N1));
                REQUIRE_OK(go2.download(st, &hgo2, size_t(R) * LDC2));
                REQUIRE_OK(so2.download(st, &hso2, size_t(R) * LDC2));
                REQUIRE_OK(go3g.download(st, &hgo3g, size_t(R) * N3_gate));
                REQUIRE_OK(so3g.download(st, &hso3g, size_t(R) * N3_gate));
                REQUIRE_OK(go3d.download(st, &hgo3d, size_t(R) * N3_down));
                REQUIRE_OK(so3d.download(st, &hso3d, size_t(R) * N3_down));

                diffs += count_bit_diffs(hgo0, hso0) + count_bit_diffs(hgo1, hso1) + count_bit_diffs(hgo2, hso2) +
                         count_bit_diffs(hgo3g, hso3g) + count_bit_diffs(hgo3d, hso3d);
            }
            nc_set_gemv_w4_override_for_test(-1);
        }
        report(diffs == 0u,
               "Multi-input (x, K in {256,768,3072}, lpr in {8,16,32}) grouped GEMV 0-bit == separate GEMVs (diffs=%zu)",
               diffs);
    }
}

} // namespace

int main() {
    int               dev_count = 0;
    const cudaError_t derr      = cudaGetDeviceCount(&dev_count);
    if (derr != cudaSuccess || dev_count <= 0) {
        std::printf("SKIP: no CUDA device\n");
        return 77;
    }

    std::unique_ptr<CudaDevice> dev;
    if (!CudaDevice::create(&dev).ok() || !dev || dev->caps().sm_major == 0) {
        std::printf("SKIP: no CUDA device\n");
        return 77;
    }
    std::unique_ptr<CudaStream> st;
    if (!CudaStream::create(*dev, &st).ok() || !st) {
        std::fprintf(stderr, "FAIL: CudaStream::create failed\n");
        return 1;
    }

    std::printf("=== test_nc_kernels (%s, sm_%d%d) ===\n", dev->caps().name.c_str(), dev->caps().sm_major,
                dev->caps().sm_minor);
    test_wide_residual(*dev, *st);
    test_norms_add_embed(*dev, *st);
    test_gdp_kernels(*dev, *st);
    test_fp8_gemv_argmax(*dev, *st);
    test_int4_g32_kernels(*dev, *st);
    test_int2_screen_kernels(*dev, *st);
    test_moe_kernels(*dev, *st);
    test_dsa_kernels(*dev, *st);
    test_mtp_kernels(*dev, *st);
    test_gemm_lt(*dev, *st);
    test_sparse_w2_and_early_reject(*dev, *st);
    test_gemv_pdl(*dev, *st);
    test_wave9_kernels(*dev, *st);

    std::printf("\n=== test_nc_kernels: %d checks, %d failures ===\n", g_checks, g_failures);
    return g_failures ? 1 : 0;
}
