// tests/qwen4/test_qwen4_nvfp4.cu — Qwen4 v0.3.0 NVFP4_G16 routed-expert kernels (stator::qwen4::nvfp4):
// exact IEEE-strict GEMV / MoE (qw4_nvfp4_exact.cu), the expert-grouped W4A16 MMA fast path (qw4_nvfp4_mma.cu), the
// STATOR_NO_V03_NVFP4_MMA rollback flag, argument guards and zero-copy `.stator` aux binding.
//
// Pure-CPU section (always runs):
//   * env_value_disables / mma_enabled exhaustive spellings + live setenv / unsetenv re-read (no static caching)
//   * aux byte math (block_scale_bytes, 16-byte aligned tensor_scale_offset for odd / even sizes, total_aux_bytes)
//   * bind_projection / bind_stacked zero-copy slicing + rejection of undersized data / aux
//   * nvfp4_group_ws_bytes monotone and non-zero
//   * CPU two-level quantiser + FP64 dequant oracle self-check: E2M1 LUT, nibble packing, and
//     bf16(e4m3 * e2m1) lossless over all 254 finite E4M3 codes x 16 E2M1 codes
// GPU section (every output / scratch buffer carries 256-byte 0xA5 canaries before and after the payload):
//   * nvfp4_gemv_exact vs the FP64 dequant oracle w = double(s_tensor) * double(s_block) * double(q): BF16 / F32 out,
//     rows 1..8 and 13, strided x / y, fused HcWrite; max_abs <= 1e-2, R-row == 1-row bitwise
//   * nvfp4_moe_exact R = 1..8 vs a CPU contract oracle on the dequantised weights (max_abs <= 1e-3) and vs a
//     pre-quantisation FP64 oracle (max_abs <= 2e-2), hf_bitwise / hc_fuse on and off
//   * G0 rows-exact: R-row == 1-row bitwise on out, hc_x, logits, ids, weights
//   * nvfp4_moe_mma vs nvfp4_moe_exact_chunked: rows {8, 9, 15, 16, 33, 64, 65, 128, 192}, D / I in {128, 256, 512},
//     E in {8, 32, 256}, top_k in {2, 4, 8}: rel_l2 <= 4e-3 and max_abs <= 2e-2 on out / hc_x, router outputs bitwise,
//     fused HcWrite bitwise == qw4_hc_write applied to the MMA path's own out
//   * rollback / guards: disable spellings, rows 1 / 7 => false + OK + outputs untouched; invalid arguments rejected
//     before any launch
//   * zero-copy `.stator` aux binding: one blob (data | E4M3 + pad16 + F32[E] aux per projection), exact + MMA
//   * v0.11.0: STATOR_NO_V11_{B16_GEMV, GROUPED_V16, R1_MOE_TUNING, W4A8_FAST} live re-read + geometry helpers (CPU);
//     LOCAL: 0 of the vec16 / grouped / W4A8 kernels, 9..16-row slices BITWISE == one 16-row launch == 1-row calls,
//     rows == 1 union skip BITWISE == rollback, grouped vec16 / W4A8 rcp vs rollback vs exact_chunked (GPU)
//   * v0.12.0: STATOR_NO_V12_{B16_SINGLE_READ, MOE_GU_L32, BF16_GEMV_FAST} live re-read + geometry (CPU); LOCAL: 0 of
//     the single-read b16 / qw4_bf16_gemv_fast kernels, single-read 9..16-row GEMV (L = 16 / 32 / 64, partial tile,
//     L = 128 fallback) and fused SwiGLU BITWISE == rollback == 1-row calls, routed gate_up L = 32 G0 + tolerance vs
//     L = 64, bf16_gemv [8192, 1024] fast path R = 1..8 BITWISE == rollback == 1-row calls (GPU)
//
// Exit code: 0 = pass, 1 = failure, 77 = no CUDA device (the CPU section still runs and can fail with 1).

#include "models/qwen4/kernels/qw4_nvfp4_dispatch.hpp"
#include "models/qwen4/kernels/qw4_prefill_dispatch.hpp"
#include "models/qwen4/kernels/qwen4_kernels.hpp"

#include "stator/cuda_ctx.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

using namespace stator;
using namespace stator::qwen4;
namespace nv = stator::qwen4::nvfp4;
namespace pf = stator::qwen4::prefill;

namespace {

using NvW = nv::Nvfp4ExpertWeights;

constexpr uint32_t kHc = 4;

// =================================================================================================================
// Reporting
// =================================================================================================================
int g_checks   = 0;
int g_failures = 0;

__attribute__((format(printf, 2, 3))) bool report(bool ok, const char* f, ...) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
    }
    std::printf("  [%s] ", ok ? "PASS" : "FAIL");
    va_list ap;
    va_start(ap, f);
    std::vprintf(f, ap);
    va_end(ap);
    std::printf("\n");
    return ok;
}

__attribute__((format(printf, 1, 2))) std::string fmt(const char* f, ...) {
    char    buf[384];
    va_list ap;
    va_start(ap, f);
    std::vsnprintf(buf, sizeof(buf), f, ap);
    va_end(ap);
    return std::string(buf);
}

void section(const char* title) {
    std::printf("\n== %s ==\n", title);
}

void print_summary() {
    std::printf("\n=== test_qwen4_nvfp4: %d checks, %d failures ===\n", g_checks, g_failures);
}

// =================================================================================================================
// SplitMix64
// =================================================================================================================
struct Rng {
    uint64_t s = 0;
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z          = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z          = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    uint32_t below(uint32_t n) { return n == 0u ? 0u : uint32_t(next() % n); }
    float    unif(float lo, float hi) { return lo + (hi - lo) * float(double(next() >> 11) / 9007199254740992.0); }
    double   normal() {
        const double u1 = (double(next() >> 11) + 1.0) / 9007199254740993.0;
        const double u2 = double(next() >> 11) / 9007199254740992.0;
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
    }
};
Rng g_rng{0x4E5F4F3A51A72026ULL};

// =================================================================================================================
// Scalar helpers (CPU). mul_rn / add_rn go through std::fmaf so the host compiler can never contract them.
// =================================================================================================================
inline uint32_t f_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

inline float bf2f(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16;
    float          f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f2bf(float f) {
    uint32_t u = f_bits(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return uint16_t((u >> 16) | 0x0040u);
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

inline float rA(float f) {
    return bf2f(f2bf(f));
}
inline float mul_rn(float a, float b) {
    return std::fmaf(a, b, -0.0f);
}
inline float add_rn(float a, float b) {
    return std::fmaf(a, 1.0f, b);
}
inline float silu_f(float x) {
    return x / add_rn(1.0f, std::exp(-x));
}
inline float sigmoid_f(float x) {
    return 1.0f / add_rn(1.0f, std::exp(-x));
}

std::vector<uint16_t> rand_bf16(Rng& r, size_t n, float lo, float hi) {
    std::vector<uint16_t> v(n);
    for (auto& x : v) {
        x = f2bf(r.unif(lo, hi));
    }
    return v;
}

// =================================================================================================================
// NVFP4_G16 codec (CPU): E2M1 nibbles, E4M3FN block-16 scales, per-expert F32 tensor scale (amax / 2688).
// =================================================================================================================
constexpr float kE2m1Mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};

inline float e2m1_f(uint32_t c) {
    const float m = kE2m1Mag[c & 7u];
    return ((c & 8u) != 0u && (c & 7u) != 0u) ? -m : m; // code 8 ("-0") decodes to +0
}

inline bool e4m3_is_nan(uint32_t v) {
    return (v & 0x7Fu) == 0x7Fu;
}

inline float e4m3_f(uint32_t v) {
    const uint32_t s = (v >> 7) & 1u, e = (v >> 3) & 15u, m = v & 7u;
    if (e == 15u && m == 7u) {
        return std::nanf("");
    }
    const float mag = (e == 0u) ? float(m) * 0.001953125f : std::ldexp(float(8u + m), int(e) - 10);
    return s != 0u ? -mag : mag;
}

// Smallest non-negative E4M3 code (0..126) whose value is >= v; 126 (= 448) when v >= 448.
uint8_t e4m3_ceil(double v) {
    if (!(v > 0.0)) {
        return 0u;
    }
    if (v >= 448.0) {
        return 126u;
    }
    uint32_t lo = 1u, hi = 126u;
    while (lo < hi) {
        const uint32_t mid = (lo + hi) / 2u;
        if (double(e4m3_f(mid)) >= v) {
            hi = mid;
        } else {
            lo = mid + 1u;
        }
    }
    return uint8_t(lo);
}

// Nearest E2M1 code of v (magnitude clamped to 6, ties to the even magnitude index).
uint32_t e2m1_nearest(double v) {
    const double a    = std::min(std::fabs(v), 6.0);
    uint32_t     best = 0u;
    double       bd   = a;
    for (uint32_t i = 1u; i < 8u; ++i) {
        const double d = std::fabs(a - double(kE2m1Mag[i]));
        if (d < bd || (d == bd && (i & 1u) == 0u)) {
            best = i;
            bd   = d;
        }
    }
    return (v < 0.0 && best != 0u) ? (best | 8u) : best;
}

// One stacked projection [E, N, K] in `.stator` layout.
struct QProj {
    uint32_t             E = 0, N = 0, K = 0;
    std::vector<uint8_t> data; // U8 [E, N, K / 2]
    std::vector<uint8_t> aux;  // E4M3 [E, N, K / 16] | zero pad to 16 B | F32 [E]
    std::vector<float>   orig; // [E, N, K] pre-quantisation weights (empty for random-code projections)

    const uint8_t* row(uint32_t e, uint32_t n) const { return data.data() + (uint64_t(e) * N + n) * (K / 2u); }
    const uint8_t* sb_row(uint32_t e, uint32_t n) const { return aux.data() + (uint64_t(e) * N + n) * (K / 16u); }
    float          st(uint32_t e) const {
        float f;
        std::memcpy(&f, aux.data() + NvW::tensor_scale_offset(E, N, K) + 4u * uint64_t(e), 4);
        return f;
    }
    uint32_t code(uint32_t e, uint32_t n, uint32_t k) const {
        const uint8_t b = row(e, n)[k / 2u];
        return (k & 1u) != 0u ? uint32_t(b >> 4) : uint32_t(b & 0xFu);
    }
    // FP64 dequant oracle: w = double(s_tensor) * double(s_block) * double(q_e2m1).
    double w64(uint32_t e, uint32_t n, uint32_t k) const {
        return double(st(e)) * double(e4m3_f(sb_row(e, n)[k / 16u])) * double(e2m1_f(code(e, n, k)));
    }
};

QProj alloc_qproj(uint32_t E, uint32_t N, uint32_t K) {
    QProj q;
    q.E = E;
    q.N = N;
    q.K = K;
    q.data.assign(size_t(NvW::data_bytes(E, N, K)), 0u);
    q.aux.assign(size_t(NvW::total_aux_bytes(E, N, K)), 0u);
    return q;
}

void set_st(QProj& q, uint32_t e, float v) {
    std::memcpy(q.aux.data() + NvW::tensor_scale_offset(q.E, q.N, q.K) + 4u * uint64_t(e), &v, 4);
}

// Two-level quantiser: s_tensor = amax / 2688 (1 if all-zero), s_block = ceil_e4m3(block_amax / (6 s_tensor)),
// q = nearest E2M1 of w / (s_tensor * s_block). Rounding the block scale UP keeps |w / scale| <= 6 (no clipping).
QProj quantize(const std::vector<float>& w, uint32_t E, uint32_t N, uint32_t K) {
    QProj          q  = alloc_qproj(E, N, K);
    const uint32_t nb = K / 16u;
    q.orig            = w;
    for (uint32_t e = 0; e < E; ++e) {
        double         amax = 0.0;
        const uint64_t base = uint64_t(e) * N * K;
        for (uint64_t i = 0; i < uint64_t(N) * K; ++i) {
            amax = std::max(amax, std::fabs(double(w[size_t(base + i)])));
        }
        float st = amax > 0.0 ? float(amax / 2688.0) : 1.0f;
        if (!(st > 0.0f)) {
            st = 1.0f; // FP32 underflow of a denormal-only expert
        }
        set_st(q, e, st);
        for (uint32_t n = 0; n < N; ++n) {
            for (uint32_t b = 0; b < nb; ++b) {
                const float* blk  = &w[size_t(base + uint64_t(n) * K + uint64_t(b) * 16u)];
                double       bmax = 0.0;
                for (uint32_t j = 0; j < 16u; ++j) {
                    bmax = std::max(bmax, std::fabs(double(blk[j])));
                }
                const uint8_t code                          = e4m3_ceil(bmax / (double(st) * 6.0));
                q.aux[size_t((uint64_t(e) * N + n) * nb + b)] = code;
                const double sbv                            = double(e4m3_f(code));
                for (uint32_t j = 0; j < 16u; ++j) {
                    const uint32_t k = b * 16u + j;
                    const uint32_t c = sbv > 0.0 ? e2m1_nearest(double(blk[j]) / (double(st) * sbv)) : 0u;
                    uint8_t&       by = q.data[size_t((uint64_t(e) * N + n) * (K / 2u) + k / 2u)];
                    by = uint8_t(by | ((k & 1u) != 0u ? (c << 4) : c));
                }
            }
        }
    }
    return q;
}

// Random packed codes (all 16 nibbles, incl. "-0"), mostly normal positive block scales plus ~1/16 zero / subnormal
// block scales, per-expert tensor scales ~ scale.
QProj random_qproj(Rng& r, uint32_t E, uint32_t N, uint32_t K, float scale) {
    QProj q = alloc_qproj(E, N, K);
    for (auto& b : q.data) {
        b = uint8_t(r.next());
    }
    const uint64_t nsb = NvW::block_scale_bytes(E, N, K);
    for (uint64_t i = 0; i < nsb; ++i) {
        q.aux[size_t(i)] = r.below(16u) == 0u ? uint8_t(r.below(8u)) : uint8_t(((4u + r.below(4u)) << 3) | r.below(8u));
    }
    for (uint32_t e = 0; e < E; ++e) {
        set_st(q, e, scale * r.unif(0.75f, 1.25f));
    }
    return q;
}

// CPU replica of the exact kernel's per-lane order (lane l: columns 64 kb + 2 l, 64 kb + 2 l + 1; fmaf chain; xor
// butterfly 16..1). Used as the contract oracle (tolerance-checked; expf may differ by an ulp from the device).
float dot_rep(const QProj& q, uint32_t e, uint32_t n, const uint16_t* x) {
    float          acc[32] = {};
    const uint8_t* w       = q.row(e, n);
    const uint8_t* sb      = q.sb_row(e, n);
    for (uint32_t kb = 0; kb < q.K / 64u; ++kb) {
        for (uint32_t l = 0; l < 32u; ++l) {
            const uint32_t b  = w[kb * 32u + l];
            const float    s  = e4m3_f(sb[kb * 4u + l / 8u]);
            const float    w0 = mul_rn(e2m1_f(b & 0xFu), s);
            const float    w1 = mul_rn(e2m1_f(b >> 4), s);
            acc[l]            = std::fmaf(w0, bf2f(x[kb * 64u + 2u * l]), acc[l]);
            acc[l]            = std::fmaf(w1, bf2f(x[kb * 64u + 2u * l + 1u]), acc[l]);
        }
    }
    for (uint32_t off = 16u; off > 0u; off >>= 1) {
        float t[32];
        for (uint32_t l = 0; l < 32u; ++l) {
            t[l] = add_rn(acc[l], acc[l ^ off]);
        }
        std::memcpy(acc, t, sizeof(acc));
    }
    return acc[0];
}

// =================================================================================================================
// Error measurement
// =================================================================================================================
struct Err {
    double max_abs   = 0.0;
    double rel_l2    = 0.0;
    size_t n         = 0;
    size_t nonfinite = 0;
    size_t differing = 0;
};

template <typename G, typename R> Err measure(size_t n, G got, R ref) {
    Err    e;
    double num = 0.0, den = 0.0;
    e.n = n;
    for (size_t i = 0; i < n; ++i) {
        const double g = got(i), r = ref(i);
        if (!std::isfinite(g)) {
            ++e.nonfinite;
            continue;
        }
        if (g != r) {
            ++e.differing;
        }
        e.max_abs = std::max(e.max_abs, std::fabs(g - r));
        num += (g - r) * (g - r);
        den += r * r;
    }
    e.rel_l2 = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
    return e;
}

// rel_lim < 0: rel_l2 reported for information only.
bool tol(const std::string& what, const Err& e, double max_abs_lim, double rel_lim) {
    const bool ok = e.n > 0 && e.nonfinite == 0 && e.max_abs <= max_abs_lim && (rel_lim < 0.0 || e.rel_l2 <= rel_lim);
    return report(ok, "%s: n=%zu max_abs=%.3e (lim %.1e) rel_l2=%.3e (lim %s) differing=%zu nonfinite=%zu",
                  what.c_str(), e.n, e.max_abs, max_abs_lim, e.rel_l2,
                  rel_lim < 0.0 ? "info" : fmt("%.1e", rel_lim).c_str(), e.differing, e.nonfinite);
}

// =================================================================================================================
// GPU harness
// =================================================================================================================
struct Gpu {
    std::unique_ptr<CudaDevice> dev;
    std::unique_ptr<CudaStream> stream;
    Qwen4Kernels                k;
};
Gpu* g_gpu = nullptr;

[[noreturn]] void fatal_cuda(const char* what, const char* msg) {
    ++g_failures;
    std::printf("  [FAIL] FATAL CUDA error: %s: %s (sticky, aborting)\n", what, msg);
    print_summary();
    std::fflush(stdout);
    std::exit(1);
}

constexpr uint64_t kGuard  = 256;
constexpr uint8_t  kCanary = 0xA5u;

struct Buf {
    CudaBuffer cb;
    uint64_t   bytes = 0;
    uint8_t*   raw() const { return static_cast<uint8_t*>(cb.host_ptr); }
    template <typename T> T* as() const { return reinterpret_cast<T*>(raw() + kGuard); }
    BufferView view() const { return cb.view(kGuard, bytes); }
    BufferView at(uint64_t off, uint64_t len) const { return cb.view(kGuard + off, len); }
};

Buf make_buf(uint64_t bytes) {
    Buf            b;
    const uint64_t payload = std::max<uint64_t>(bytes, 16u);
    const uint64_t total   = ((payload + 255u) / 256u) * 256u + 2u * kGuard;
    const Status   st      = g_gpu->dev->alloc_managed(total, 256, &b.cb);
    if (!st.ok() || b.cb.host_ptr == nullptr) {
        std::printf("alloc_managed(%" PRIu64 ") failed: %s\n", total, st.message.c_str());
        std::exit(1);
    }
    b.bytes = payload;
    std::memset(b.raw(), kCanary, size_t(b.cb.size));
    std::memset(b.raw() + kGuard, 0, size_t(payload));
    return b;
}

template <typename T> Buf upload(const std::vector<T>& v) {
    Buf b = make_buf(v.size() * sizeof(T));
    if (!v.empty()) {
        std::memcpy(b.as<uint8_t>(), v.data(), v.size() * sizeof(T));
    }
    return b;
}

void fill(const Buf& b, uint8_t v) {
    std::memset(b.as<uint8_t>(), v, size_t(b.bytes));
}

bool guards_ok(const Buf& b) {
    const uint8_t* p = b.raw();
    for (uint64_t i = 0; i < kGuard; ++i) {
        if (p[i] != kCanary) {
            return false;
        }
    }
    for (uint64_t i = kGuard + b.bytes; i < b.cb.size; ++i) {
        if (p[i] != kCanary) {
            return false;
        }
    }
    return true;
}

bool all_bytes(const Buf& b, uint8_t v) {
    const uint8_t* p = b.as<uint8_t>();
    for (uint64_t i = 0; i < b.bytes; ++i) {
        if (p[i] != v) {
            return false;
        }
    }
    return true;
}

bool same(const Buf& a, const Buf& b, uint64_t n) {
    return std::memcmp(a.as<uint8_t>(), b.as<uint8_t>(), size_t(n)) == 0;
}

bool same_host(const void* a, const void* b, size_t n) {
    return std::memcmp(a, b, n) == 0;
}

template <typename F> Status run_frame(F&& enc) {
    CudaStream&       s   = *g_gpu->stream;
    const Status      est = enc(s);
    const Status      sst = s.synchronize();
    const cudaError_t ce  = cudaGetLastError();
    if (ce != cudaSuccess) {
        fatal_cuda(cudaGetErrorName(ce), cudaGetErrorString(ce));
    }
    if (!sst.ok()) {
        fatal_cuda("CudaStream::synchronize", sst.message.c_str());
    }
    return est;
}

Qwen4Kernels& K() {
    return g_gpu->k;
}

// =================================================================================================================
// MoE fixtures
// =================================================================================================================
enum class Router { Normal, Zero, Tied };

struct QMoe {
    uint32_t E = 0, topk = 0, D = 0, I = 0, Is = 0;
    QProj    g, u, d;
    Buf      gd, ga, ud, ua, dd, da, router, shg, shu, shd, shs;
    NvW      ew;
};

// from_orig: uniform originals (|w| <= 0.75 / sqrt(K_in)) quantised by the CPU quantiser (pre-quantisation oracle
// available); else random codes with tensor scales ~ 0.17 / sqrt(K_in) (same magnitude).
QMoe make_qmoe(Rng& r, uint32_t E, uint32_t topk, uint32_t D, uint32_t I, uint32_t Is, bool from_orig, Router mode) {
    QMoe m;
    m.E    = E;
    m.topk = topk;
    m.D    = D;
    m.I    = I;
    m.Is   = Is;
    if (from_orig) {
        const float        a_in = 0.75f / std::sqrt(float(D)), a_dn = 0.75f / std::sqrt(float(I));
        std::vector<float> wg(size_t(E) * I * D), wu(size_t(E) * I * D), wd(size_t(E) * D * I);
        for (auto& v : wg) {
            v = r.unif(-a_in, a_in);
        }
        for (auto& v : wu) {
            v = r.unif(-a_in, a_in);
        }
        for (auto& v : wd) {
            v = r.unif(-a_dn, a_dn);
        }
        m.g = quantize(wg, E, I, D);
        m.u = quantize(wu, E, I, D);
        m.d = quantize(wd, E, D, I);
    } else {
        m.g = random_qproj(r, E, I, D, 0.17f / std::sqrt(float(D)));
        m.u = random_qproj(r, E, I, D, 0.17f / std::sqrt(float(D)));
        m.d = random_qproj(r, E, D, I, 0.17f / std::sqrt(float(I)));
    }
    std::vector<uint16_t> rt = rand_bf16(r, size_t(E) * D, -0.1f, 0.1f);
    switch (mode) {
        case Router::Normal: break;
        case Router::Zero: std::fill(rt.begin(), rt.end(), uint16_t(0)); break; // all logits tie: experts 0..k-1
        case Router::Tied:
            for (uint32_t e = 1; e < E; e += 2u) {
                std::copy(rt.begin() + std::ptrdiff_t(size_t(e - 1u) * D), rt.begin() + std::ptrdiff_t(size_t(e) * D),
                          rt.begin() + std::ptrdiff_t(size_t(e) * D));
            }
            break;
    }
    m.router = upload(rt);
    m.gd     = upload(m.g.data);
    m.ga     = upload(m.g.aux);
    m.ud     = upload(m.u.data);
    m.ua     = upload(m.u.aux);
    m.dd     = upload(m.d.data);
    m.da     = upload(m.d.aux);
    m.shg    = upload(rand_bf16(r, size_t(Is) * D, -0.08f, 0.08f));
    m.shu    = upload(rand_bf16(r, size_t(Is) * D, -0.08f, 0.08f));
    m.shd    = upload(rand_bf16(r, size_t(D) * Is, -0.08f, 0.08f));
    m.shs    = upload(rand_bf16(r, D, -0.1f, 0.1f));
    const Status st = NvW::bind_stacked(m.gd.view(), m.ga.view(), m.ud.view(), m.ua.view(), m.dd.view(), m.da.view(),
                                        E, D, I, &m.ew);
    if (!st.ok()) {
        report(false, "fixture bind_stacked(E=%u D=%u I=%u): %s", E, D, I, st.message.c_str());
    }
    return m;
}

struct Scr {
    Buf logits, ids, weights, probs, uids, ucnt, h, ye, shg, shu, shh, sho, shgate;
};

Scr make_scr(const QMoe& m, uint32_t rows) {
    Scr            s;
    const uint64_t P = uint64_t(rows) * m.topk;
    s.logits         = make_buf(uint64_t(rows) * m.E * 2u);
    s.ids            = make_buf(P * 4u);
    s.weights        = make_buf(P * 2u);
    s.probs          = make_buf(uint64_t(rows) * m.E * 4u);
    s.uids           = make_buf(P * 4u);
    s.ucnt           = make_buf(16u);
    s.h              = make_buf(P * m.I * 2u);
    s.ye             = make_buf(P * m.D * 2u);
    s.shg            = make_buf(uint64_t(rows) * m.Is * 2u);
    s.shu            = make_buf(uint64_t(rows) * m.Is * 2u);
    s.shh            = make_buf(uint64_t(rows) * m.Is * 2u);
    s.sho            = make_buf(uint64_t(rows) * m.D * 2u);
    s.shgate         = make_buf(uint64_t(rows) * 2u);
    return s;
}

bool scr_guards_ok(const Scr& s) {
    return guards_ok(s.logits) && guards_ok(s.ids) && guards_ok(s.weights) && guards_ok(s.probs) &&
           guards_ok(s.uids) && guards_ok(s.ucnt) && guards_ok(s.h) && guards_ok(s.ye) && guards_ok(s.shg) &&
           guards_ok(s.shu) && guards_ok(s.shh) && guards_ok(s.sho) && guards_ok(s.shgate);
}

nv::Nvfp4MoeLayerArgs layer_args(const QMoe& m, const Scr& s, const BufferView& x, const BufferView& out,
                                 const BufferView& hcx, const BufferView& inj, uint32_t rows, bool hc, bool hf) {
    nv::Nvfp4MoeLayerArgs a{};
    a.x                = x;
    a.w_router         = m.router.view();
    a.experts          = m.ew;
    a.w_sh_gate        = m.shg.view();
    a.w_sh_up          = m.shu.view();
    a.w_sh_down        = m.shd.view();
    a.w_sh_gate_scalar = m.shs.view();
    a.shared_ff        = m.Is;
    a.logits           = s.logits.view();
    a.ids              = s.ids.view();
    a.weights          = s.weights.view();
    a.probs            = s.probs.view();
    a.union_ids        = s.uids.view();
    a.union_count      = s.ucnt.view();
    a.h                = s.h.view();
    a.y_experts        = s.ye.view();
    a.sh_g             = s.shg.view();
    a.sh_u             = s.shu.view();
    a.sh_h             = s.shh.view();
    a.sh_out           = s.sho.view();
    a.sh_gate          = s.shgate.view();
    a.out              = out;
    if (hc) {
        a.hc_x   = hcx;
        a.hc_inj = inj;
    }
    a.rows       = rows;
    a.top_k      = m.topk;
    a.hf_bitwise = hf;
    a.hc_fuse    = hc;
    a.hc_count   = kHc;
    return a;
}

struct Act {
    std::vector<uint16_t> x, inj, hc0;
    Buf                   xb, injb;
};

Act make_act(Rng& r, uint32_t rows, uint32_t D) {
    Act a;
    a.x    = rand_bf16(r, size_t(rows) * D, -1.0f, 1.0f);
    a.inj  = rand_bf16(r, size_t(rows) * kHc, 0.0f, 2.0f);
    a.hc0  = rand_bf16(r, size_t(rows) * kHc * D, -2.0f, 2.0f);
    a.xb   = upload(a.x);
    a.injb = upload(a.inj);
    return a;
}

Status run_exact(const nv::Nvfp4MoeLayerArgs& a, bool chunked) {
    return run_frame([&](CudaStream& s) {
        return chunked ? nv::nvfp4_moe_exact_chunked(K(), s, a) : nv::nvfp4_moe_exact(K(), s, a);
    });
}

bool run_mma(const nv::Nvfp4MoeLayerArgs& a, const BufferView& ws, Status* e) {
    bool took = false;
    (void)run_frame([&](CudaStream& s) {
        took = nv::nvfp4_moe_mma(K(), s, a, ws, e);
        return Status::Ok();
    });
    return took;
}

// GPU anchor of the fused HcWrite epilogue: qw4_hc_write applied to `out` on a twin of the original hc_x.
bool hc_write_matches(const std::vector<uint16_t>& hc0, const Buf& out, const Buf& inj, const Buf& hc_fused,
                      uint32_t rows, uint32_t D) {
    Buf         twin = upload(hc0);
    HcWriteArgs hw{};
    hw.x            = twin.view();
    hw.y            = out.view();
    hw.inj          = inj.view();
    hw.rows         = rows;
    hw.d_model      = D;
    hw.hc_count     = kHc;
    const Status st = run_frame([&](CudaStream& s) { return K().hc_write(s, hw); });
    return st.ok() && same(twin, hc_fused, uint64_t(rows) * kHc * D * 2u);
}

// CPU contract oracle on the dequantised weights, fed with the device routing (ids / weights) and the device shared
// expert (sh_out / sh_gate) so that only the NVFP4 expert math + combine are re-derived on the host.
struct Contract {
    std::vector<uint16_t> h, ye, out;
};

Contract cpu_contract(const QMoe& m, const uint16_t* x, uint32_t R, const int32_t* ids, const uint16_t* wts,
                      const uint16_t* sh, const uint16_t* gate, bool hf) {
    const uint32_t K = m.topk, D = m.D, I = m.I;
    Contract       c;
    c.h.assign(size_t(R) * K * I, 0u);
    c.ye.assign(size_t(R) * K * D, 0u);
    c.out.assign(size_t(R) * D, 0u);
    for (uint32_t r = 0; r < R; ++r) {
        for (uint32_t s = 0; s < K; ++s) {
            const int32_t e = ids[r * K + s];
            if (e < 0 || uint32_t(e) >= m.E) {
                continue;
            }
            const uint32_t eu = uint32_t(e);
            uint16_t*      hp = &c.h[size_t(r * K + s) * I];
            for (uint32_t n = 0; n < I; ++n) {
                const float g = rA(mul_rn(dot_rep(m.g, eu, n, x + size_t(r) * D), m.g.st(eu)));
                const float u = rA(mul_rn(dot_rep(m.u, eu, n, x + size_t(r) * D), m.u.st(eu)));
                hp[n]         = f2bf(mul_rn(rA(silu_f(g)), u));
            }
            const float wk = bf2f(wts[r * K + s]);
            for (uint32_t n = 0; n < D; ++n) {
                const float dv                  = rA(mul_rn(dot_rep(m.d, eu, n, hp), m.d.st(eu)));
                c.ye[size_t(r * K + s) * D + n] = f2bf(mul_rn(dv, wk));
            }
        }
        uint32_t ord[16] = {};
        int32_t  key[16] = {};
        for (uint32_t s = 0; s < K; ++s) {
            const int32_t e = ids[r * K + s];
            uint32_t      j = s;
            while (j > 0u && key[j - 1u] > e) {
                key[j] = key[j - 1u];
                ord[j] = ord[j - 1u];
                --j;
            }
            key[j] = e;
            ord[j] = s;
        }
        const float sig = rA(sigmoid_f(bf2f(gate[r])));
        for (uint32_t d = 0; d < D; ++d) {
            const float shv = rA(mul_rn(sig, bf2f(sh[size_t(r) * D + d])));
            float       acc = 0.0f;
            for (uint32_t i = 0; i < K; ++i) {
                const float y = bf2f(c.ye[size_t(r * K + ord[i]) * D + d]);
                acc           = hf ? rA(add_rn(acc, y)) : add_rn(acc, y);
            }
            c.out[size_t(r) * D + d] = f2bf(add_rn(acc, shv));
        }
    }
    return c;
}

// FP64 oracle of the MoE output (routing / shared expert taken from the device). pre_quant: original weights, else
// the FP64 dequantised weights.
std::vector<double> fp64_moe(const QMoe& m, bool pre_quant, const uint16_t* x, uint32_t R, const int32_t* ids,
                             const uint16_t* wts, const uint16_t* sh, const uint16_t* gate) {
    const uint32_t K = m.topk, D = m.D, I = m.I;
    auto W = [&](const QProj& q, uint32_t e, uint32_t n, uint32_t k) -> double {
        return pre_quant ? double(q.orig[size_t((uint64_t(e) * q.N + n) * q.K + k)]) : q.w64(e, n, k);
    };
    std::vector<double> out(size_t(R) * D, 0.0), xd(D), h(I);
    for (uint32_t r = 0; r < R; ++r) {
        for (uint32_t k = 0; k < D; ++k) {
            xd[k] = double(bf2f(x[size_t(r) * D + k]));
        }
        for (uint32_t s = 0; s < K; ++s) {
            const int32_t e = ids[r * K + s];
            if (e < 0 || uint32_t(e) >= m.E) {
                continue;
            }
            const uint32_t eu = uint32_t(e);
            for (uint32_t n = 0; n < I; ++n) {
                double g = 0.0, u = 0.0;
                for (uint32_t k = 0; k < D; ++k) {
                    g += W(m.g, eu, n, k) * xd[k];
                    u += W(m.u, eu, n, k) * xd[k];
                }
                h[n] = g / (1.0 + std::exp(-g)) * u;
            }
            const double wk = double(bf2f(wts[r * K + s]));
            for (uint32_t n = 0; n < D; ++n) {
                double y = 0.0;
                for (uint32_t j = 0; j < I; ++j) {
                    y += W(m.d, eu, n, j) * h[j];
                }
                out[size_t(r) * D + n] += y * wk;
            }
        }
        const double sig = 1.0 / (1.0 + std::exp(-double(bf2f(gate[r]))));
        for (uint32_t n = 0; n < D; ++n) {
            out[size_t(r) * D + n] += sig * double(bf2f(sh[size_t(r) * D + n]));
        }
    }
    return out;
}

// =================================================================================================================
// CPU tests
// =================================================================================================================
void test_env_cpu() {
    section("CPU: env_value_disables / mma_enabled (exhaustive spellings, live re-read)");
    struct Case {
        const char* v;
        bool        disables;
    };
    static const Case kCases[] = {
        {"1", true},     {"true", true},  {"TRUE", true},  {"True", true}, {"yes", true},  {"YES", true},
        {"on", true},    {"ON", true},    {"0", false},    {"", false},    {"false", false}, {"off", false},
        {nullptr, false}, {"Yes", true},  {"On", true},    {" 1", false},  {"1 ", false},  {"tru", false},
        {"2", false},    {"no", false},   {"onn", false},  {"FALSE", false},
    };
    bool        ok  = true;
    std::string bad;
    for (const Case& c : kCases) {
        if (nv::env_value_disables(c.v) != c.disables) {
            ok = false;
            bad += fmt(" '%s'", c.v != nullptr ? c.v : "(null)");
        }
    }
    report(ok, "env_value_disables: 1/true/TRUE/True/yes/YES/on/ON (+Yes/On) disable; 0/''/false/off/null/... do not%s",
           bad.c_str());

    // Live re-read: mma_enabled() must follow every setenv / unsetenv (no static caching).
    bool live = true;
    for (int cycle = 0; cycle < 3; ++cycle) {
        unsetenv(nv::kMmaDisableEnv);
        live = live && nv::mma_enabled();
        setenv(nv::kMmaDisableEnv, "1", 1);
        live = live && !nv::mma_enabled();
        setenv(nv::kMmaDisableEnv, "0", 1);
        live = live && nv::mma_enabled();
        setenv(nv::kMmaDisableEnv, "on", 1);
        live = live && !nv::mma_enabled();
        setenv(nv::kMmaDisableEnv, "", 1);
        live = live && nv::mma_enabled();
        setenv(nv::kMmaDisableEnv, "TRUE", 1);
        live = live && !nv::mma_enabled();
    }
    unsetenv(nv::kMmaDisableEnv);
    live = live && nv::mma_enabled();
    report(live, "mma_enabled() re-reads %s on every call (3 toggle cycles)", nv::kMmaDisableEnv);
}

void test_layout_cpu() {
    section("CPU: aux byte math (block scales | pad16 | F32[E])");
    static const uint32_t kE[] = {1, 2, 3, 7, 8, 255, 256};
    static const uint32_t kN[] = {1, 5, 64, 511, 512};
    static const uint32_t kK[] = {16, 48, 64, 2048};
    bool                  ok = true, saw_odd = false, saw_even = false;
    for (uint32_t e : kE) {
        for (uint32_t n : kN) {
            for (uint32_t k : kK) {
                const uint64_t bs  = NvW::block_scale_bytes(e, n, k);
                const uint64_t off = NvW::tensor_scale_offset(e, n, k);
                const uint64_t tot = NvW::total_aux_bytes(e, n, k);
                saw_odd            = saw_odd || (bs % 2u) == 1u;
                saw_even           = saw_even || (bs % 2u) == 0u;
                ok = ok && bs == uint64_t(e) * n * (k / 16u) && (off % 16u) == 0u && off >= bs && off - bs < 16u &&
                     tot == off + 4u * uint64_t(e) && NvW::data_bytes(e, n, k) == uint64_t(e) * n * (k / 2u);
            }
        }
    }
    report(ok && saw_odd && saw_even,
           "block_scale_bytes = E*N*K/16, tensor_scale_offset 16-aligned (< 16 B pad), total = off + 4E "
           "(odd and even scale sizes covered)");
    report(NvW::tensor_scale_offset(3, 5, 16) == 16u && NvW::total_aux_bytes(3, 5, 16) == 28u &&
               NvW::tensor_scale_offset(1, 1, 16) == 16u && NvW::total_aux_bytes(1, 1, 16) == 20u &&
               NvW::tensor_scale_offset(2, 8, 16) == 16u && NvW::total_aux_bytes(2, 8, 16) == 24u &&
               NvW::tensor_scale_offset(1, 3, 32) == 16u && NvW::tensor_scale_offset(1, 9, 32) == 32u,
           "aux spot values: (3,5,16)->28, (1,1,16)->20, (2,8,16)->24, (1,3,32) off 16, (1,9,32) off 32");
}

BufferView host_view(void* host, uint64_t dev, uint64_t size) {
    BufferView v{};
    v.host_ptr = host;
    v.dev_addr = dev;
    v.size     = size;
    return v;
}

void test_bind_cpu() {
    section("CPU: bind_projection / bind_stacked zero-copy slicing + rejection");
    const uint32_t       E = 3, N = 5, Kd = 32;
    const uint64_t       db = NvW::data_bytes(E, N, Kd), ab = NvW::total_aux_bytes(E, N, Kd);
    std::vector<uint8_t> data(static_cast<size_t>(db)), aux(static_cast<size_t>(ab));
    const BufferView     dv = host_view(data.data(), 0x100000u, db), av = host_view(aux.data(), 0x200000u, ab);
    BufferView           w{}, sb{}, st{};
    Status               s = NvW::bind_projection(dv, av, E, N, Kd, &w, &sb, &st);
    report(s.ok() && db == 240u && ab == 44u && w.dev_addr == dv.dev_addr && w.size == db &&
               w.host_ptr == data.data() && sb.dev_addr == av.dev_addr && sb.size == 30u &&
               sb.host_ptr == aux.data() && st.dev_addr == av.dev_addr + 32u && st.size == 12u &&
               st.host_ptr == aux.data() + 32,
           "bind_projection(3,5,32): w = data[0,240), s_block = aux[0,30), s_tensor = aux[32,44) (zero-copy) (%s)",
           s.message.c_str());

    BufferView o1{}, o2{}, o3{};
    const bool r_data  = !NvW::bind_projection(host_view(data.data(), 0x100000u, db - 1u), av, E, N, Kd, &o1, &o2, &o3).ok();
    const bool r_aux   = !NvW::bind_projection(dv, host_view(aux.data(), 0x200000u, ab - 1u), E, N, Kd, &o1, &o2, &o3).ok();
    const bool r_k     = !NvW::bind_projection(dv, av, E, N, 24u, &o1, &o2, &o3).ok();
    const bool r_null  = !NvW::bind_projection(dv, av, E, N, Kd, nullptr, &o2, &o3).ok();
    const bool r_e0    = !NvW::bind_projection(dv, av, 0u, N, Kd, &o1, &o2, &o3).ok();
    const bool r_inval = !NvW::bind_projection(BufferView{}, av, E, N, Kd, &o1, &o2, &o3).ok();
    report(r_data && r_aux && r_k && r_null && r_e0 && r_inval,
           "bind_projection rejects: data 1 B short=%d, aux 1 B short=%d, k%%16!=0=%d, null out=%d, E=0=%d, "
           "invalid view=%d",
           int(r_data), int(r_aux), int(r_k), int(r_null), int(r_e0), int(r_inval));

    // bind_stacked: gate / up [E, I, D], down [E, D, I].
    const uint32_t       SE = 4, SD = 64, SI = 128;
    const uint64_t       gdb = NvW::data_bytes(SE, SI, SD), gab = NvW::total_aux_bytes(SE, SI, SD);
    const uint64_t       ddb = NvW::data_bytes(SE, SD, SI), dab = NvW::total_aux_bytes(SE, SD, SI);
    std::vector<uint8_t> gd(static_cast<size_t>(gdb)), ga(static_cast<size_t>(gab)), ud(static_cast<size_t>(gdb)),
        ua(static_cast<size_t>(gab)), dd(static_cast<size_t>(ddb)), da(static_cast<size_t>(dab));
    NvW        ew{};
    const auto V = [](std::vector<uint8_t>& v, uint64_t dev) { return host_view(v.data(), dev, v.size()); };
    s = NvW::bind_stacked(V(gd, 0x1000000u), V(ga, 0x2000000u), V(ud, 0x3000000u), V(ua, 0x4000000u),
                          V(dd, 0x5000000u), V(da, 0x6000000u), SE, SD, SI, &ew);
    report(s.ok() && ew.n_experts == SE && ew.d_model == SD && ew.d_ff == SI && ew.w_gate.size == gdb &&
               ew.w_down.size == ddb && ew.s_down_block.size == NvW::block_scale_bytes(SE, SD, SI) &&
               ew.s_down_tensor.dev_addr == 0x6000000u + NvW::tensor_scale_offset(SE, SD, SI) &&
               ew.s_up_tensor.dev_addr == 0x4000000u + NvW::tensor_scale_offset(SE, SI, SD) &&
               ew.s_gate_tensor.size == 16u,
           "bind_stacked(E=4, D=64, I=128) binds 3 projections with the right shapes (%s)", s.message.c_str());
    NvW        ew2{};
    const bool r_up = !NvW::bind_stacked(V(gd, 0x1000000u), V(ga, 0x2000000u), V(ud, 0x3000000u),
                                         host_view(ua.data(), 0x4000000u, gab - 1u), V(dd, 0x5000000u),
                                         V(da, 0x6000000u), SE, SD, SI, &ew2)
                           .ok();
    const bool r_dn = !NvW::bind_stacked(V(gd, 0x1000000u), V(ga, 0x2000000u), V(ud, 0x3000000u), V(ua, 0x4000000u),
                                         host_view(dd.data(), 0x5000000u, ddb - 1u), V(da, 0x6000000u), SE, SD, SI,
                                         &ew2)
                           .ok();
    report(r_up && r_dn, "bind_stacked rejects an undersized up aux (%d) and down data (%d)", int(r_up), int(r_dn));
}

void test_ws_cpu() {
    section("CPU: nvfp4_group_ws_bytes non-zero and monotone");
    static const uint32_t kE[] = {1, 8, 256, 1024};
    static const uint32_t kK[] = {1, 2, 8, 16};
    bool                  ok   = true;
    for (uint32_t E : kE) {
        for (uint32_t k : kK) {
            uint64_t prev = 0;
            for (uint32_t rows = 1; rows <= 300u; ++rows) {
                const uint64_t b = nv::nvfp4_group_ws_bytes(rows, k, E);
                ok = ok && b > 0u && (b % 4u) == 0u && b >= prev && nv::nvfp4_group_ws_bytes(rows, k, E + 1u) >= b;
                if (k < 16u) {
                    ok = ok && nv::nvfp4_group_ws_bytes(rows, k + 1u, E) >= b;
                }
                prev = b;
            }
        }
    }
    report(ok, "ws bytes > 0, multiple of 4, non-decreasing in rows (1..300), top_k and n_experts");
}

void test_quant_cpu() {
    section("CPU: quantiser + FP64 dequant oracle self-check");
    // E2M1 LUT (sign bit 3; code 8 = +0).
    static const float kLut[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                                   0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
    bool lut = true;
    for (uint32_t c = 0; c < 16u; ++c) {
        lut = lut && e2m1_f(c) == kLut[c];
    }
    lut = lut && !std::signbit(e2m1_f(8u));
    report(lut, "E2M1 LUT {0,.5,1,1.5,2,3,4,6} x sign, code 8 -> +0");
    report(e4m3_f(0x00u) == 0.0f && e4m3_f(0x01u) == std::ldexp(1.0f, -9) && e4m3_f(0x07u) == 7.0f * std::ldexp(1.0f, -9) &&
               e4m3_f(0x08u) == std::ldexp(1.0f, -6) && e4m3_f(0x38u) == 1.0f && e4m3_f(0x7Eu) == 448.0f &&
               e4m3_f(0xFEu) == -448.0f && std::isnan(e4m3_f(0x7Fu)) && std::isnan(e4m3_f(0xFFu)) &&
               e4m3_ceil(448.0) == 126u && e4m3_ceil(1e-9) == 1u && e4m3_ceil(1.0) == 0x38u && e4m3_ceil(1.01) == 0x39u,
           "E4M3FN decode (subnormal 2^-9 step, max 448, NaN 0x7F/0xFF) and ceil-encode spot values");

    // Nibble packing: one 16-element block on the E2M1 grid, amax 6 => s_block = 448 (code 126), q exact.
    static const float   kVals[16]  = {6, -6, 0.5f, -0.5f, 1, 1.5f, 2, 3, 4, -4, 0, -1, -1.5f, -2, -3, 0};
    static const uint8_t kBytes[8]  = {0xF7, 0x91, 0x32, 0x54, 0xE6, 0xA0, 0xCB, 0x0D};
    const QProj          pk         = quantize(std::vector<float>(kVals, kVals + 16), 1, 1, 16);
    bool                 pack_exact = pk.data.size() == 8u && same_host(pk.data.data(), kBytes, 8) &&
                      pk.aux.size() == 20u && pk.aux[0] == 126u && pk.st(0) == float(6.0 / 2688.0);
    for (uint32_t i = 1; i < 16u; ++i) {
        pack_exact = pack_exact && pk.aux[i] == 0u;
    }
    for (uint32_t k = 0; k < 16u; ++k) {
        pack_exact = pack_exact && std::fabs(pk.w64(0, 0, k) - double(kVals[k])) <= 1e-6 * std::fabs(double(kVals[k]));
    }
    report(pack_exact, "nibble packing low = even k / high = odd k, aux = [126, pad x15, F32 6/2688], exact dequant");

    // bf16(s_block * q) lossless: all 254 finite E4M3 codes x 16 E2M1 codes.
    uint32_t cases = 0, bad = 0;
    for (uint32_t c = 0; c < 256u; ++c) {
        if (e4m3_is_nan(c)) {
            continue;
        }
        for (uint32_t q = 0; q < 16u; ++q) {
            const float p = mul_rn(e4m3_f(c), e2m1_f(q));
            ++cases;
            if (double(p) != double(e4m3_f(c)) * double(e2m1_f(q)) || f_bits(bf2f(f2bf(p))) != f_bits(p)) {
                ++bad;
            }
        }
    }
    report(cases == 254u * 16u && bad == 0u, "e4m3 * e2m1 exact in FP32 and lossless in BF16: %u cases, %u bad", cases,
           bad);

    // Random two-level quantisation: per-element bound |w - w64| <= 1.125 * block_amax / 6 + s_tensor * 2^-9,
    // no NaN scale codes, and the FP32 path s_t * (s_b * q) within one FP32 rounding of the FP64 oracle.
    Rng                r{0x51A70F4ULL};
    const uint32_t     E = 3, N = 7, Kq = 64;
    std::vector<float> w(size_t(E) * N * Kq);
    for (size_t i = 0; i < w.size(); ++i) {
        w[i] = float(r.normal() * (i % 97u == 0u ? 8.0 : 0.5));
    }
    const QProj q        = quantize(w, E, N, Kq);
    bool        bound_ok = true, nan_free = true, f32_ok = true;
    for (uint32_t e = 0; e < E; ++e) {
        for (uint32_t n = 0; n < N; ++n) {
            for (uint32_t b = 0; b < Kq / 16u; ++b) {
                nan_free    = nan_free && !e4m3_is_nan(q.sb_row(e, n)[b]) && q.sb_row(e, n)[b] < 0x80u;
                double bmax = 0.0;
                for (uint32_t j = 0; j < 16u; ++j) {
                    bmax = std::max(bmax, std::fabs(double(w[size_t((uint64_t(e) * N + n) * Kq + b * 16u + j)])));
                }
                const double lim = (1.125 * bmax / 6.0 + double(q.st(e)) / 512.0) * (1.0 + 1e-6);
                for (uint32_t j = 0; j < 16u; ++j) {
                    const uint32_t k  = b * 16u + j;
                    const double   wo = double(w[size_t((uint64_t(e) * N + n) * Kq + k)]);
                    const double   wq = q.w64(e, n, k);
                    bound_ok          = bound_ok && std::fabs(wq - wo) <= lim;
                    const float sbq   = mul_rn(e4m3_f(q.sb_row(e, n)[b]), e2m1_f(q.code(e, n, k)));
                    const float f32   = mul_rn(sbq, q.st(e));
                    f32_ok            = f32_ok && std::fabs(double(f32) - wq) <= std::fabs(wq) * 1.2e-7;
                }
            }
        }
    }
    report(bound_ok && nan_free && f32_ok && q.aux.size() == NvW::total_aux_bytes(E, N, Kq),
           "random quantisation: error bound=%d, no NaN / negative scale codes=%d, FP32 s_t*(s_b*q) ~ FP64 oracle=%d",
           int(bound_ok), int(nan_free), int(f32_ok));
}

// =================================================================================================================
// GPU: nvfp4_gemv_exact
// =================================================================================================================
void test_gemv() {
    section("GPU: nvfp4_gemv_exact vs FP64 dequant oracle (+ strided, F32, fused HcWrite, rows-exact)");
    struct Cfg {
        uint32_t rows, n, k;
        bool     strided, f32, hc, tptr;
    };
    static const Cfg kCfgs[] = {
        {1, 72, 128, false, false, true, true},   {2, 136, 192, true, true, false, true},
        {3, 72, 256, false, false, false, false}, {4, 136, 128, true, false, true, true},
        {5, 72, 192, false, true, false, false},  {6, 136, 256, true, false, false, true},
        {7, 72, 128, true, false, true, false},   {8, 136, 192, false, false, true, true},
        {13, 200, 256, true, false, true, true},  {13, 64, 128, false, true, false, true},
    };
    for (const Cfg& c : kCfgs) {
        const uint32_t xs = c.strided ? c.k + 6u : c.k, ys = c.strided ? c.n + 5u : c.n, yb = c.f32 ? 4u : 2u;
        const std::string nm = fmt("gemv rows=%u n=%u k=%u xs=%u ys=%u %s hc=%d s_tensor=%s", c.rows, c.n, c.k, xs, ys,
                                   c.f32 ? "F32" : "BF16", int(c.hc), c.tptr ? "ptr" : "scalar");
        std::vector<float> wo(size_t(c.n) * c.k);
        const float        amp = 1.0f / std::sqrt(float(c.k));
        for (auto& v : wo) {
            v = g_rng.unif(-amp, amp);
        }
        const QProj q  = quantize(wo, 1, c.n, c.k);
        Buf         wd = upload(q.data), wa = upload(q.aux);
        BufferView  vw{}, vsb{}, vst{};
        if (!report(NvW::bind_projection(wd.view(), wa.view(), 1, c.n, c.k, &vw, &vsb, &vst).ok(), "%s: bind",
                    nm.c_str())) {
            continue;
        }
        const std::vector<uint16_t> xh = rand_bf16(g_rng, size_t(c.rows) * xs, -1.0f, 1.0f);
        const std::vector<uint16_t> hc0 = rand_bf16(g_rng, size_t(c.rows) * kHc * c.n, -2.0f, 2.0f);
        const std::vector<uint16_t> inj = rand_bf16(g_rng, size_t(c.rows) * kHc, 0.0f, 2.0f);
        Buf                         xb = upload(xh), hcx = upload(hc0), injb = upload(inj);
        const uint64_t              ybytes = (uint64_t(c.rows - 1u) * ys + c.n) * yb;
        Buf                         y      = make_buf(ybytes);
        fill(y, 0x5Au);

        nv::Nvfp4GemvArgs a{};
        a.x            = xb.view();
        a.w            = vw;
        a.s_block      = vsb;
        a.s_tensor     = c.tptr ? vst : BufferView{};
        a.tensor_scale = c.tptr ? 1234.0f : q.st(0); // ignored when the pointer is bound
        a.y            = y.view();
        a.rows         = c.rows;
        a.n            = c.n;
        a.k            = c.k;
        a.x_stride     = c.strided ? xs : 0u;
        a.y_stride     = c.strided ? ys : 0u;
        a.out_f32      = c.f32;
        a.hc_fuse      = c.hc;
        a.hc_count     = kHc;
        if (c.hc) {
            a.hc_x   = hcx.view();
            a.hc_inj = injb.view();
        }
        const Status st = run_frame([&](CudaStream& s) { return nv::nvfp4_gemv_exact(s, a); });
        if (!report(st.ok(), "%s: launch (%s)", nm.c_str(), st.message.c_str())) {
            continue;
        }
        std::vector<double> ref(size_t(c.rows) * c.n, 0.0);
        for (uint32_t r = 0; r < c.rows; ++r) {
            for (uint32_t j = 0; j < c.n; ++j) {
                double acc = 0.0;
                for (uint32_t kk = 0; kk < c.k; ++kk) {
                    acc += q.w64(0, j, kk) * double(bf2f(xh[size_t(r) * xs + kk]));
                }
                ref[size_t(r) * c.n + j] = acc;
            }
        }
        const Err e = measure(
            ref.size(),
            [&](size_t i) {
                const size_t idx = (i / c.n) * ys + (i % c.n);
                return c.f32 ? double(y.as<float>()[idx]) : double(bf2f(y.as<uint16_t>()[idx]));
            },
            [&](size_t i) { return ref[i]; });
        tol(nm + " vs FP64 oracle", e, 1e-2, -1.0);

        bool pads = true;
        for (uint32_t r = 0; r + 1u < c.rows; ++r) {
            for (uint32_t j = c.n; j < ys; ++j) {
                for (uint32_t b = 0; b < yb; ++b) {
                    pads = pads && y.as<uint8_t>()[(size_t(r) * ys + j) * yb + b] == 0x5Au;
                }
            }
        }
        bool hc_ok = true;
        if (c.hc) {
            Buf         twin = upload(hc0);
            HcWriteArgs hw{};
            hw.x        = twin.view();
            hw.y        = y.view();
            hw.inj      = injb.view();
            hw.rows     = c.rows;
            hw.d_model  = c.n;
            hw.hc_count = kHc;
            hw.y_stride = ys;
            hc_ok       = run_frame([&](CudaStream& s) { return K().hc_write(s, hw); }).ok() &&
                    same(twin, hcx, uint64_t(c.rows) * kHc * c.n * 2u);
        } else {
            hc_ok = same_host(hcx.as<uint16_t>(), hc0.data(), hc0.size() * 2u);
        }
        report(pads && hc_ok && guards_ok(y) && guards_ok(hcx),
               "%s: stride pads untouched=%d, HcWrite %s=%d, canaries intact", nm.c_str(), int(pads),
               c.hc ? "bitwise == qw4_hc_write(y)" : "untouched", int(hc_ok));

        // Rows-exact: each row alone == the same row of the R-row call (y and fused HcWrite), bitwise.
        Buf          y1  = make_buf(uint64_t(c.rows) * c.n * yb);
        Buf          hc1 = upload(hc0);
        const Status s1  = run_frame([&](CudaStream& s) {
            for (uint32_t r = 0; r < c.rows; ++r) {
                nv::Nvfp4GemvArgs a1 = a;
                a1.rows              = 1;
                a1.x                 = xb.at(uint64_t(r) * xs * 2u, uint64_t(c.k) * 2u);
                a1.x_stride          = 0;
                a1.y                 = y1.at(uint64_t(r) * c.n * yb, uint64_t(c.n) * yb);
                a1.y_stride          = 0;
                if (c.hc) {
                    a1.hc_x   = hc1.at(uint64_t(r) * kHc * c.n * 2u, uint64_t(kHc) * c.n * 2u);
                    a1.hc_inj = injb.at(uint64_t(r) * kHc * 2u, uint64_t(kHc) * 2u);
                }
                const Status sr = nv::nvfp4_gemv_exact(s, a1);
                if (!sr.ok()) {
                    return sr;
                }
            }
            return Status::Ok();
        });
        bool rows_exact = s1.ok();
        for (uint32_t r = 0; r < c.rows && rows_exact; ++r) {
            rows_exact = same_host(y1.as<uint8_t>() + size_t(r) * c.n * yb, y.as<uint8_t>() + size_t(r) * ys * yb,
                                   size_t(c.n) * yb);
        }
        rows_exact = rows_exact && same(hc1, hcx, uint64_t(c.rows) * kHc * c.n * 2u);
        report(rows_exact && guards_ok(y1) && guards_ok(hc1), "%s: R-row == 1-row bitwise (y, hc_x) (%s)", nm.c_str(),
               s1.message.c_str());
    }
}

// =================================================================================================================
// GPU: nvfp4_moe_exact (R = 1..8) vs CPU contract + pre-quantisation FP64 oracles
// =================================================================================================================
void test_moe_exact() {
    section("GPU: nvfp4_moe_exact R=1..8 vs CPU contract oracle (1e-3) and pre-quant FP64 oracle (2e-2)");
    QMoe        fa    = make_qmoe(g_rng, 16, 4, 128, 192, 64, true, Router::Normal);
    QMoe        fb    = make_qmoe(g_rng, 8, 8, 256, 128, 128, true, Router::Normal);
    const QMoe* fx[2] = {&fa, &fb};
    for (uint32_t R = 1; R <= 8u; ++R) {
        for (uint32_t fi = 0; fi < 2u; ++fi) {
            const QMoe&       m  = *fx[fi];
            const bool        hc = (R & 1u) != 0u;
            const bool        hf = (((R >> 1) & 1u) ^ fi) != 0u;
            const std::string nm = fmt("moe_exact E=%u k=%u D=%u I=%u Is=%u R=%u hc=%d hf=%d", m.E, m.topk, m.D, m.I,
                                       m.Is, R, int(hc), int(hf));
            Act act = make_act(g_rng, R, m.D);
            Scr S   = make_scr(m, R);
            Buf out = make_buf(uint64_t(R) * m.D * 2u), hcx = upload(act.hc0);
            const auto a = layer_args(m, S, act.xb.view(), out.view(), hcx.view(), act.injb.view(), R, hc, hf);
            const Status st = run_exact(a, false);
            if (!report(st.ok(), "%s: launch (%s)", nm.c_str(), st.message.c_str())) {
                continue;
            }
            const Contract c = cpu_contract(m, act.x.data(), R, S.ids.as<int32_t>(), S.weights.as<uint16_t>(),
                                            S.sho.as<uint16_t>(), S.shgate.as<uint16_t>(), hf);
            const uint16_t* go = out.as<uint16_t>();
            const uint16_t* gh = S.h.as<uint16_t>();
            const uint16_t* gy = S.ye.as<uint16_t>();
            tol(nm + " out vs CPU contract", measure(c.out.size(), [&](size_t i) { return double(bf2f(go[i])); },
                                                    [&](size_t i) { return double(bf2f(c.out[i])); }),
                1e-3, -1.0);
            tol(nm + " h vs CPU contract", measure(c.h.size(), [&](size_t i) { return double(bf2f(gh[i])); },
                                                  [&](size_t i) { return double(bf2f(c.h[i])); }),
                1e-3, -1.0);
            tol(nm + " y_experts vs CPU contract", measure(c.ye.size(), [&](size_t i) { return double(bf2f(gy[i])); },
                                                          [&](size_t i) { return double(bf2f(c.ye[i])); }),
                1e-3, -1.0);
            const std::vector<double> pq = fp64_moe(m, true, act.x.data(), R, S.ids.as<int32_t>(),
                                                    S.weights.as<uint16_t>(), S.sho.as<uint16_t>(),
                                                    S.shgate.as<uint16_t>());
            tol(nm + " out vs pre-quant FP64", measure(pq.size(), [&](size_t i) { return double(bf2f(go[i])); },
                                                      [&](size_t i) { return pq[i]; }),
                2e-2, -1.0);
            const bool hc_ok = hc ? hc_write_matches(act.hc0, out, act.injb, hcx, R, m.D)
                                  : same_host(hcx.as<uint16_t>(), act.hc0.data(), act.hc0.size() * 2u);
            report(hc_ok && guards_ok(out) && guards_ok(hcx) && scr_guards_ok(S),
                   "%s: hc_x %s, canaries intact (out, hc_x, 13 scratch buffers)", nm.c_str(),
                   hc ? "bitwise == qw4_hc_write(out)" : "untouched");
        }
    }
}

// =================================================================================================================
// GPU: G0 rows-exact (R-row == 1-row, bitwise)
// =================================================================================================================
void test_rows_exact() {
    section("GPU: G0 rows-exact nvfp4_moe_exact (out, hc_x, logits, ids, weights bitwise)");
    QMoe fa = make_qmoe(g_rng, 16, 4, 128, 192, 64, false, Router::Normal);
    QMoe fb = make_qmoe(g_rng, 8, 8, 256, 128, 128, false, Router::Tied);
    struct Cfg {
        const QMoe* m;
        uint32_t    R;
        bool        hc, hf;
    };
    const Cfg cfgs[] = {{&fa, 8, true, false}, {&fa, 5, true, true}, {&fb, 8, false, true}, {&fb, 3, true, false}};
    for (const Cfg& cf : cfgs) {
        const QMoe&       m  = *cf.m;
        const uint32_t    R  = cf.R, D = m.D, E = m.E, K = m.topk;
        const std::string nm = fmt("G0 E=%u k=%u D=%u I=%u R=%u hc=%d hf=%d", E, K, D, m.I, R, int(cf.hc), int(cf.hf));
        Act               act = make_act(g_rng, R, D);
        Scr               S   = make_scr(m, R);
        Buf               out = make_buf(uint64_t(R) * D * 2u), hcx = upload(act.hc0);
        const Status st = run_exact(layer_args(m, S, act.xb.view(), out.view(), hcx.view(), act.injb.view(), R, cf.hc,
                                               cf.hf),
                                    false);
        if (!report(st.ok(), "%s: R-row launch (%s)", nm.c_str(), st.message.c_str())) {
            continue;
        }
        Scr  S1   = make_scr(m, 1);
        Buf  out1 = make_buf(uint64_t(R) * D * 2u), hc1 = upload(act.hc0);
        bool lg = true, ids = true, wt = true, launched = true;
        for (uint32_t r = 0; r < R; ++r) {
            const auto a1 = layer_args(m, S1, act.xb.at(uint64_t(r) * D * 2u, uint64_t(D) * 2u),
                                       out1.at(uint64_t(r) * D * 2u, uint64_t(D) * 2u),
                                       hc1.at(uint64_t(r) * kHc * D * 2u, uint64_t(kHc) * D * 2u),
                                       act.injb.at(uint64_t(r) * kHc * 2u, uint64_t(kHc) * 2u), 1, cf.hc, cf.hf);
            launched = launched && run_exact(a1, false).ok();
            lg  = lg && same_host(S1.logits.as<uint8_t>(), S.logits.as<uint8_t>() + size_t(r) * E * 2u, size_t(E) * 2u);
            ids = ids && same_host(S1.ids.as<uint8_t>(), S.ids.as<uint8_t>() + size_t(r) * K * 4u, size_t(K) * 4u);
            wt  = wt && same_host(S1.weights.as<uint8_t>(), S.weights.as<uint8_t>() + size_t(r) * K * 2u, size_t(K) * 2u);
        }
        const bool o = same(out1, out, uint64_t(R) * D * 2u);
        const bool h = same(hc1, hcx, uint64_t(R) * kHc * D * 2u);
        report(launched && lg && ids && wt && o && h && guards_ok(out1) && guards_ok(hc1) && scr_guards_ok(S1) &&
                   scr_guards_ok(S),
               "%s: 1-row == R-row bitwise: out=%d hc_x=%d logits=%d ids=%d weights=%d", nm.c_str(), int(o), int(h),
               int(lg), int(ids), int(wt));
    }
}

// =================================================================================================================
// GPU: nvfp4_moe_mma vs nvfp4_moe_exact_chunked
// =================================================================================================================
void test_moe_mma() {
    section("GPU: nvfp4_moe_mma vs nvfp4_moe_exact_chunked (rel_l2 <= 4e-3, max_abs <= 2e-2; routing bitwise)");
    // Isolate W4A16 MMA contract from v0.10.0 default W4A8 MoE prefill and v0.15 TC router.
    const char* prev_w4a8 = std::getenv("STATOR_NO_V10_MOE_W4A8");
    const std::string prev_w4a8_str = prev_w4a8 != nullptr ? prev_w4a8 : "";
    const char* prev_rtc = std::getenv("STATOR_NO_V15_ROUTER_TC");
    const std::string prev_rtc_str = prev_rtc != nullptr ? prev_rtc : "";
    setenv("STATOR_NO_V10_MOE_W4A8", "1", 1);
    setenv("STATOR_NO_V15_ROUTER_TC", "1", 1);
    struct EnvRestore {
        bool had;
        std::string val;
        bool had_rtc;
        std::string val_rtc;
        ~EnvRestore() {
            if (had) setenv("STATOR_NO_V10_MOE_W4A8", val.c_str(), 1);
            else unsetenv("STATOR_NO_V10_MOE_W4A8");
            if (had_rtc) setenv("STATOR_NO_V15_ROUTER_TC", val_rtc.c_str(), 1);
            else unsetenv("STATOR_NO_V15_ROUTER_TC");
        }
    } env_restore{prev_w4a8 != nullptr, prev_w4a8_str, prev_rtc != nullptr, prev_rtc_str};
    struct Cfg {
        uint32_t              E, topk, D, I, Is;
        Router                mode;
        std::vector<uint32_t> rows;
    };
    const Cfg cfgs[] = {
        {8, 2, 128, 128, 128, Router::Normal, {8, 9, 15, 16}},
        {32, 4, 256, 512, 256, Router::Normal, {33, 64, 65}},
        {256, 8, 512, 256, 512, Router::Normal, {128, 192}},
        {32, 8, 128, 256, 128, Router::Zero, {8, 65}}, // skewed: every token on experts 0..7
        {256, 2, 256, 128, 256, Router::Normal, {16, 128}},
        {8, 4, 512, 512, 128, Router::Tied, {9, 33}},
    };
    uint32_t run = 0;
    for (const Cfg& cf : cfgs) {
        const QMoe m = make_qmoe(g_rng, cf.E, cf.topk, cf.D, cf.I, cf.Is, false, cf.mode);
        for (uint32_t R : cf.rows) {
            const bool        hc = (run % 2u) == 0u, hf = ((run / 2u) % 2u) == 1u;
            const std::string nm = fmt("mma E=%u k=%u D=%u I=%u Is=%u R=%u hc=%d hf=%d%s", m.E, m.topk, m.D, m.I, m.Is,
                                       R, int(hc), int(hf), cf.mode == Router::Zero ? " skewed" : "");
            ++run;
            Act          act = make_act(g_rng, R, m.D);
            Scr          Sr = make_scr(m, R), St = make_scr(m, R);
            Buf          out_ref = make_buf(uint64_t(R) * m.D * 2u), out_tc = make_buf(uint64_t(R) * m.D * 2u);
            Buf          hc_ref = upload(act.hc0), hc_tc = upload(act.hc0);
            Buf          ws = make_buf(nv::nvfp4_group_ws_bytes(R, m.topk, m.E));
            const Status es = run_exact(
                layer_args(m, Sr, act.xb.view(), out_ref.view(), hc_ref.view(), act.injb.view(), R, hc, hf), true);
            if (!report(es.ok(), "%s: exact_chunked reference (%s)", nm.c_str(), es.message.c_str())) {
                continue;
            }
            Status     e;
            const bool took = run_mma(
                layer_args(m, St, act.xb.view(), out_tc.view(), hc_tc.view(), act.injb.view(), R, hc, hf), ws.view(),
                &e);
            if (!report(took && e.ok(), "%s: taken (%s)", nm.c_str(), e.message.c_str())) {
                continue;
            }
            const uint16_t* a = out_tc.as<uint16_t>();
            const uint16_t* b = out_ref.as<uint16_t>();
            tol(nm + " out", measure(size_t(R) * m.D, [&](size_t i) { return double(bf2f(a[i])); },
                                     [&](size_t i) { return double(bf2f(b[i])); }),
                2e-2, 4e-3);
            if (hc) {
                const uint16_t* ha = hc_tc.as<uint16_t>();
                const uint16_t* hb = hc_ref.as<uint16_t>();
                tol(nm + " hc_x", measure(size_t(R) * kHc * m.D, [&](size_t i) { return double(bf2f(ha[i])); },
                                          [&](size_t i) { return double(bf2f(hb[i])); }),
                    2e-2, 4e-3);
            }
            const bool lg  = same(St.logits, Sr.logits, uint64_t(R) * m.E * 2u);
            const bool ids = same(St.ids, Sr.ids, uint64_t(R) * m.topk * 4u);
            const bool wt  = same(St.weights, Sr.weights, uint64_t(R) * m.topk * 2u);
            const bool hcw = hc ? hc_write_matches(act.hc0, out_tc, act.injb, hc_tc, R, m.D)
                                : same_host(hc_tc.as<uint16_t>(), act.hc0.data(), act.hc0.size() * 2u);
            report(lg && ids && wt && hcw && guards_ok(out_tc) && guards_ok(hc_tc) && guards_ok(ws) &&
                       scr_guards_ok(St) && guards_ok(out_ref) && scr_guards_ok(Sr),
                   "%s: logits=%d ids=%d weights=%d bitwise, HcWrite %s=%d, canaries intact", nm.c_str(), int(lg),
                   int(ids), int(wt), hc ? "bitwise == qw4_hc_write(out_mma)" : "untouched", int(hcw));
        }
    }
}

// =================================================================================================================
// GPU: rollback flag + argument guards
// =================================================================================================================
void test_rollback_guards() {
    section("GPU: rollback flag, rows < 8, invalid arguments (rejected before any launch)");
    const QMoe     m = make_qmoe(g_rng, 8, 2, 128, 128, 64, false, Router::Normal);
    const uint32_t R = 16, D = m.D;
    Act            act = make_act(g_rng, R, D);
    Scr            S   = make_scr(m, R);
    Buf            ws  = make_buf(nv::nvfp4_group_ws_bytes(R, m.topk, m.E));
    Buf            out = make_buf(uint64_t(R) * D * 2u), hcx = upload(act.hc0);
    const auto     base = layer_args(m, S, act.xb.view(), out.view(), hcx.view(), act.injb.view(), R, true, false);

    auto arm = [&]() {
        fill(out, 0xFFu);
        fill(S.logits, 0xEEu);
        fill(S.ye, 0xEEu);
        fill(S.sho, 0xEEu);
        std::memcpy(hcx.as<uint16_t>(), act.hc0.data(), act.hc0.size() * 2u);
    };
    auto untouched = [&]() {
        return all_bytes(out, 0xFFu) && all_bytes(S.logits, 0xEEu) && all_bytes(S.ye, 0xEEu) &&
               all_bytes(S.sho, 0xEEu) && same_host(hcx.as<uint16_t>(), act.hc0.data(), act.hc0.size() * 2u) &&
               guards_ok(out) && guards_ok(hcx) && scr_guards_ok(S) && guards_ok(ws);
    };

    static const char* kOff[] = {"1", "true", "on"};
    for (const char* v : kOff) {
        setenv(nv::kMmaDisableEnv, v, 1);
        arm();
        Status     e;
        const bool took = run_mma(base, ws.view(), &e);
        unsetenv(nv::kMmaDisableEnv);
        report(!took && e.ok() && untouched(), "%s='%s': false, err OK, out / hc_x / scratch untouched",
               nv::kMmaDisableEnv, v);
    }
    {
        arm();
        Status     e;
        const bool took = run_mma(base, ws.view(), &e);
        report(took && e.ok() && !all_bytes(out, 0xFFu), "env unset: MMA re-enabled and taken (%s)", e.message.c_str());
        setenv(nv::kMmaDisableEnv, "0", 1);
        arm();
        Status     e0;
        const bool t0 = run_mma(base, ws.view(), &e0);
        unsetenv(nv::kMmaDisableEnv);
        report(t0 && e0.ok() && !all_bytes(out, 0xFFu), "env='0': MMA taken (%s)", e0.message.c_str());
    }
    for (uint32_t rows : {1u, 7u}) {
        auto a = base;
        a.rows = rows;
        arm();
        Status     e;
        const bool took = run_mma(a, ws.view(), &e);
        report(!took && e.ok() && untouched(), "rows=%u: false, err OK, untouched", rows);
    }

    // MMA invalid / unsupported arguments.
    auto mma_case = [&](const char* what, const nv::Nvfp4MoeLayerArgs& a, const BufferView& wsv, bool want_err) {
        arm();
        Status     e;
        const bool took = run_mma(a, wsv, &e);
        report(!took && (want_err ? !e.ok() : e.ok()) && untouched(), "mma %s: false, %s, untouched (%s)", what,
               want_err ? "error" : "err OK (not handled)", e.message.c_str());
    };
    mma_case("group_ws undersized", base, ws.at(0, 16), true);
    {
        auto a = base;
        a.out  = out.at(0, uint64_t(R) * D * 2u - 2u);
        mma_case("out undersized", a, ws.view(), true);
    }
    {
        auto a = base;
        a.h    = S.h.at(0, S.h.bytes - 2u);
        mma_case("h scratch undersized", a, ws.view(), true);
    }
    {
        auto a  = base;
        a.top_k = 0;
        mma_case("top_k=0", a, ws.view(), true);
    }
    Buf xm = make_buf(uint64_t(R) * D * 2u + 16u);
    std::memcpy(xm.as<uint8_t>() + 2, act.x.data(), act.x.size() * 2u);
    {
        auto a = base;
        a.x    = xm.at(2, uint64_t(R) * D * 2u);
        mma_case("x misaligned (+2 B)", a, ws.view(), false);
    }
    Buf tsm = make_buf(uint64_t(m.E) * 4u + 16u);
    for (uint32_t e = 0; e < m.E; ++e) {
        const float v = m.g.st(e);
        std::memcpy(tsm.as<uint8_t>() + 2 + 4u * e, &v, 4);
    }
    auto mis_ts               = base;
    mis_ts.experts.s_gate_tensor = tsm.at(2, uint64_t(m.E) * 4u);
    mma_case("gate tensor scales misaligned (+2 B)", mis_ts, ws.view(), false);

    // Exact path: invalid arguments => InvalidArgument before the first launch.
    auto exact_case = [&](const char* what, const nv::Nvfp4MoeLayerArgs& a, bool chunked) {
        arm();
        const Status st = run_exact(a, chunked);
        report(!st.ok() && untouched(), "%s %s: rejected, untouched (%s)", chunked ? "exact_chunked" : "exact", what,
               st.message.c_str());
    };
    {
        auto a = base;
        a.rows = 0;
        exact_case("rows=0", a, false);
        exact_case("rows=0", a, true);
        a.rows = 9;
        exact_case("rows=9 (> 8)", a, false);
    }
    {
        auto a      = base;
        a.rows      = 8;
        a.union_ids = S.uids.at(0, 4);
        exact_case("union scratch undersized", a, false);
    }
    {
        auto a = mis_ts;
        a.rows = 8;
        exact_case("gate tensor scales misaligned (+2 B)", a, false);
    }
    {
        auto a = base;
        a.out  = out.at(0, uint64_t(R) * D * 2u - 2u);
        exact_case("out undersized (16 rows)", a, true);
    }

    // Expert stages alone: rows out of range.
    {
        nv::Nvfp4MoeGateUpArgs gu{};
        gu.x           = act.xb.view();
        gu.ids         = S.ids.view();
        gu.union_ids   = S.uids.view();
        gu.union_count = S.ucnt.view();
        gu.h           = S.h.view();
        gu.ew          = m.ew;
        gu.rows        = 9;
        gu.top_k       = m.topk;
        nv::Nvfp4MoeDownArgs dn{};
        dn.h           = S.h.view();
        dn.ids         = S.ids.view();
        dn.weights     = S.weights.view();
        dn.union_ids   = S.uids.view();
        dn.union_count = S.ucnt.view();
        dn.y           = S.ye.view();
        dn.ew          = m.ew;
        dn.rows        = 0;
        dn.top_k       = m.topk;
        arm();
        const Status s1 = run_frame([&](CudaStream& s) { return nv::nvfp4_moe_gate_up_exact(s, gu); });
        const Status s2 = run_frame([&](CudaStream& s) { return nv::nvfp4_moe_down_exact(s, dn); });
        report(!s1.ok() && !s2.ok() && untouched(), "gate_up rows=9 / down rows=0 rejected (%s | %s)",
               s1.message.c_str(), s2.message.c_str());
    }

    // GEMV guards.
    {
        const uint32_t n = 16, k = 64, rows = 2;
        const QProj    q  = random_qproj(g_rng, 1, n, k, 0.1f);
        Buf            wd = upload(q.data), wa = upload(q.aux);
        BufferView     vw{}, vsb{}, vst{};
        (void)NvW::bind_projection(wd.view(), wa.view(), 1, n, k, &vw, &vsb, &vst);
        Buf xg = make_buf(uint64_t(rows) * (k + 2u) * 2u + 16u);
        Buf yg = make_buf(uint64_t(rows) * n * 4u);
        Buf tm = make_buf(16u);
        nv::Nvfp4GemvArgs g{};
        g.x        = xg.at(0, uint64_t(rows) * k * 2u);
        g.w        = vw;
        g.s_block  = vsb;
        g.s_tensor = vst;
        g.y        = yg.view();
        g.rows     = rows;
        g.n        = n;
        g.k        = k;
        auto gemv_case = [&](const char* what, const nv::Nvfp4GemvArgs& ga) {
            fill(yg, 0xEEu);
            const Status st = run_frame([&](CudaStream& s) { return nv::nvfp4_gemv_exact(s, ga); });
            report(!st.ok() && all_bytes(yg, 0xEEu) && guards_ok(yg), "gemv %s: rejected, y untouched (%s)", what,
                   st.message.c_str());
        };
        {
            auto a = g;
            a.rows = 0;
            gemv_case("rows=0", a);
        }
        {
            auto a = g;
            a.k    = 96;
            gemv_case("k=96 (not a multiple of 64)", a);
        }
        {
            auto a = g;
            a.w    = wd.at(0, NvW::data_bytes(1, n, k) - 1u);
            gemv_case("weights undersized", a);
        }
        {
            auto a = g;
            a.y    = yg.at(0, uint64_t(rows) * n * 2u - 2u);
            gemv_case("y undersized", a);
        }
        {
            auto a = g;
            a.x    = xg.at(2, uint64_t(rows) * k * 2u);
            gemv_case("x misaligned (+2 B)", a);
        }
        {
            auto a     = g;
            a.x        = xg.at(0, uint64_t(rows) * (k + 1u) * 2u);
            a.x_stride = k + 1u;
            gemv_case("odd x_stride", a);
        }
        {
            auto a    = g;
            a.out_f32 = true;
            a.hc_fuse = true;
            a.hc_x    = hcx.view();
            a.hc_inj  = act.injb.view();
            gemv_case("hc_fuse with F32 output", a);
        }
        {
            auto a     = g;
            a.s_tensor = tm.at(2, 4);
            gemv_case("s_tensor misaligned (+2 B)", a);
        }
    }
}

// =================================================================================================================
// GPU: zero-copy `.stator` aux binding from one blob
// =================================================================================================================
void test_stator_blob() {
    section("GPU: zero-copy .stator blob (data | E4M3 + pad16 + F32[E]) -> bind_stacked -> exact + MMA");
    QMoe           m = make_qmoe(g_rng, 8, 2, 128, 128, 64, true, Router::Normal);
    const QProj*   proj[3] = {&m.g, &m.u, &m.d};
    uint64_t       off[6]  = {};
    uint64_t       len[6]  = {};
    uint64_t       cur     = 0;
    for (uint32_t p = 0; p < 3u; ++p) {
        off[2u * p]      = cur;
        len[2u * p]      = proj[p]->data.size();
        cur              = (cur + len[2u * p] + 63u) / 64u * 64u;
        off[2u * p + 1u] = cur;
        len[2u * p + 1u] = proj[p]->aux.size();
        cur              = (cur + len[2u * p + 1u] + 63u) / 64u * 64u;
    }
    std::vector<uint8_t> blob(size_t(cur), 0u);
    for (uint32_t p = 0; p < 3u; ++p) {
        std::memcpy(blob.data() + off[2u * p], proj[p]->data.data(), size_t(len[2u * p]));
        std::memcpy(blob.data() + off[2u * p + 1u], proj[p]->aux.data(), size_t(len[2u * p + 1u]));
    }
    Buf          bb = upload(blob);
    NvW          ew{};
    const Status bs = NvW::bind_stacked(bb.at(off[0], len[0]), bb.at(off[1], len[1]), bb.at(off[2], len[2]),
                                        bb.at(off[3], len[3]), bb.at(off[4], len[4]), bb.at(off[5], len[5]), m.E, m.D,
                                        m.I, &ew);
    const uint64_t base = bb.view().dev_addr;
    const bool     zc   = bs.ok() && ew.w_gate.dev_addr == base + off[0] && ew.s_gate_block.dev_addr == base + off[1] &&
                    ew.s_gate_tensor.dev_addr == base + off[1] + NvW::tensor_scale_offset(m.E, m.I, m.D) &&
                    ew.w_down.dev_addr == base + off[4] &&
                    ew.s_down_tensor.dev_addr == base + off[5] + NvW::tensor_scale_offset(m.E, m.D, m.I);
    if (!report(zc, "bind_stacked on blob slices: views alias the blob (zero-copy) (%s)", bs.message.c_str())) {
        return;
    }
    m.ew = ew;

    // Exact (R = 4) vs the CPU contract + pre-quantisation oracle.
    {
        const uint32_t R   = 4;
        Act            act = make_act(g_rng, R, m.D);
        Scr            S   = make_scr(m, R);
        Buf            out = make_buf(uint64_t(R) * m.D * 2u), hcx = upload(act.hc0);
        const Status   st  = run_exact(layer_args(m, S, act.xb.view(), out.view(), hcx.view(), act.injb.view(), R, true,
                                                false),
                                    false);
        if (report(st.ok(), "blob exact R=4 launch (%s)", st.message.c_str())) {
            const Contract c  = cpu_contract(m, act.x.data(), R, S.ids.as<int32_t>(), S.weights.as<uint16_t>(),
                                             S.sho.as<uint16_t>(), S.shgate.as<uint16_t>(), false);
            const uint16_t* go = out.as<uint16_t>();
            tol("blob exact out vs CPU contract", measure(c.out.size(), [&](size_t i) { return double(bf2f(go[i])); },
                                                          [&](size_t i) { return double(bf2f(c.out[i])); }),
                1e-3, -1.0);
            const std::vector<double> pq = fp64_moe(m, true, act.x.data(), R, S.ids.as<int32_t>(),
                                                    S.weights.as<uint16_t>(), S.sho.as<uint16_t>(),
                                                    S.shgate.as<uint16_t>());
            tol("blob exact out vs pre-quant FP64", measure(pq.size(), [&](size_t i) { return double(bf2f(go[i])); },
                                                            [&](size_t i) { return pq[i]; }),
                2e-2, -1.0);
            report(guards_ok(out) && guards_ok(hcx) && scr_guards_ok(S), "blob exact: canaries intact");
        }
    }
    // MMA (R = 24) vs exact_chunked.
    {
        const uint32_t R   = 24;
        Act            act = make_act(g_rng, R, m.D);
        Scr            Sr = make_scr(m, R), St = make_scr(m, R);
        Buf            o_ref = make_buf(uint64_t(R) * m.D * 2u), o_tc = make_buf(uint64_t(R) * m.D * 2u);
        Buf            h_ref = upload(act.hc0), h_tc = upload(act.hc0);
        Buf            ws = make_buf(nv::nvfp4_group_ws_bytes(R, m.topk, m.E));
        const Status   es = run_exact(
            layer_args(m, Sr, act.xb.view(), o_ref.view(), h_ref.view(), act.injb.view(), R, true, true), true);
        Status     e;
        const bool took = run_mma(
            layer_args(m, St, act.xb.view(), o_tc.view(), h_tc.view(), act.injb.view(), R, true, true), ws.view(), &e);
        if (report(es.ok() && took && e.ok(), "blob mma R=24 taken, exact reference ok (%s | %s)", es.message.c_str(),
                   e.message.c_str())) {
            const uint16_t* a = o_tc.as<uint16_t>();
            const uint16_t* b = o_ref.as<uint16_t>();
            tol("blob mma out vs exact_chunked", measure(size_t(R) * m.D, [&](size_t i) { return double(bf2f(a[i])); },
                                                         [&](size_t i) { return double(bf2f(b[i])); }),
                2e-2, 4e-3);
            report(same(St.ids, Sr.ids, uint64_t(R) * m.topk * 4u) &&
                       hc_write_matches(act.hc0, o_tc, act.injb, h_tc, R, m.D) && guards_ok(o_tc) && guards_ok(h_tc) &&
                       guards_ok(ws) && scr_guards_ok(St),
                   "blob mma: ids bitwise, HcWrite bitwise == qw4_hc_write(out_mma), canaries intact");
        }
    }
    report(same_host(bb.as<uint8_t>(), blob.data(), blob.size()) && guards_ok(bb),
           "blob bytes unchanged by exact / MMA runs (read-only weights), blob canaries intact");
}

// =================================================================================================================
// GPU: Deterministic property test — 0-bit G0 parity (R = 1 vs R = 2, 3, 4, 5, 8) for NVFP4 MoE gate_up / down /
// GEMV across SMEM-cached vectorized (K % 256 == 0), 64-col fallback (K % 256 != 0), dynamic SMEM overflow
// (R * kv > 2048), forced expert collisions (n_act = 1..R), and 4B-aligned / strided inputs.
// =================================================================================================================
void test_verify_g0_property() {
    section("GPU: property G0 0-bit parity (R = 1 vs R = 2, 3, 4, 5, 8) on gate_up / down / gemv");
    Rng prng{0x7057A70A2026C0DEULL};
    static constexpr uint32_t kVerifyRs[] = {2u, 3u, 4u, 5u, 8u};

    struct MoeCase {
        const char* label;
        uint32_t    E, topk, D, I;
        uint32_t    x_extra_stride;
        uint32_t    x_byte_off; // 0 or 4 (4B-aligned, non-16B-aligned)
        uint32_t    h_byte_off; // 0 or 4
        bool        force_collision;
    };
    static const MoeCase kCases[] = {
        {"qwen4-35b-vec-smem", 32, 8, 2048, 512, 0, 0, 0, false},
        {"vec-smem-collisions", 16, 4, 512, 256, 0, 0, 0, true},
        {"fallback-64col-smem", 8, 4, 128, 192, 0, 0, 0, true},
        {"smem-cap-overflow-4096", 8, 2, 4096, 256, 0, 0, 0, true},
        {"unaligned4B-strided", 16, 4, 512, 256, 6, 4, 4, true},
    };

    for (const MoeCase& tc : kCases) {
        QMoe m = make_qmoe(prng, tc.E, tc.topk, tc.D, tc.I, 64, false, Router::Normal);
        const uint32_t xs = tc.D + tc.x_extra_stride;
        const uint32_t maxR = 8u;
        const std::vector<uint16_t> xh = rand_bf16(prng, size_t(maxR) * xs, -1.0f, 1.0f);
        const std::vector<uint16_t> wh = rand_bf16(prng, size_t(maxR) * tc.topk, 0.05f, 0.95f);

        // Build deterministic routing ids with guaranteed mix of n_act = 1, 2, ..., R when force_collision is set.
        std::vector<int32_t> idsh(size_t(maxR) * tc.topk);
        for (uint32_t r = 0u; r < maxR; ++r) {
            std::vector<int32_t> picked;
            if (tc.force_collision) {
                picked.push_back(0); // expert 0 hit by ALL R rows (n_act == R, stresses SMEM cap at R=8)
                if (tc.topk >= 2u && r < 2u) {
                    picked.push_back(1); // expert 1 hit by 2 rows (n_act == 2)
                }
            }
            while (picked.size() < tc.topk) {
                const int32_t e = int32_t(prng.below(tc.E));
                if (std::find(picked.begin(), picked.end(), e) == picked.end()) {
                    picked.push_back(e);
                }
            }
            for (uint32_t s = 0u; s < tc.topk; ++s) {
                idsh[size_t(r) * tc.topk + s] = picked[s];
            }
        }

        Buf xb = make_buf(uint64_t(maxR) * xs * 2u + tc.x_byte_off);
        std::memcpy(xb.as<uint8_t>() + tc.x_byte_off, xh.data(), xh.size() * 2u);
        Buf idsb = upload(idsh);
        Buf wtsb = upload(wh);

        // Compute R = 1 ground truth for every row r = 0..7.
        const uint64_t h_row_bytes = uint64_t(tc.topk) * tc.I * 2u;
        const uint64_t y_row_bytes = uint64_t(tc.topk) * tc.D * 2u;
        Buf            h_ref       = make_buf(uint64_t(maxR) * h_row_bytes + tc.h_byte_off);
        Buf            y_ref       = make_buf(uint64_t(maxR) * y_row_bytes);
        Buf            uids1       = make_buf(uint64_t(tc.topk) * 4u);
        Buf            ucnt1       = make_buf(16u);
        bool           r1_ok       = true;
        for (uint32_t r = 0u; r < maxR && r1_ok; ++r) {
            const uint64_t x_off = tc.x_byte_off + uint64_t(r) * xs * 2u;
            const uint64_t h_off = tc.h_byte_off + uint64_t(r) * h_row_bytes;
            const uint64_t y_off = uint64_t(r) * y_row_bytes;
            const Status   st    = run_frame([&](CudaStream& s) {
                const MoeUnionArgs ua{idsb.at(uint64_t(r) * tc.topk * 4u, uint64_t(tc.topk) * 4u), uids1.view(),
                                      ucnt1.view(), 1u, tc.topk, tc.E};
                Status e = K().moe_union(s, ua);
                if (!e.ok()) {
                    return e;
                }
                nv::Nvfp4MoeGateUpArgs gu{};
                gu.x           = xb.at(x_off, uint64_t(tc.D) * 2u);
                gu.ids         = idsb.at(uint64_t(r) * tc.topk * 4u, uint64_t(tc.topk) * 4u);
                gu.union_ids   = uids1.view();
                gu.union_count = ucnt1.view();
                gu.h           = h_ref.at(h_off, h_row_bytes);
                gu.ew          = m.ew;
                gu.rows        = 1u;
                gu.top_k       = tc.topk;
                e              = nv::nvfp4_moe_gate_up_exact(s, gu);
                if (!e.ok()) {
                    return e;
                }
                nv::Nvfp4MoeDownArgs dn{};
                dn.h           = h_ref.at(h_off, h_row_bytes);
                dn.ids         = idsb.at(uint64_t(r) * tc.topk * 4u, uint64_t(tc.topk) * 4u);
                dn.weights     = wtsb.at(uint64_t(r) * tc.topk * 2u, uint64_t(tc.topk) * 2u);
                dn.union_ids   = uids1.view();
                dn.union_count = ucnt1.view();
                dn.y           = y_ref.at(y_off, y_row_bytes);
                dn.ew          = m.ew;
                dn.rows        = 1u;
                dn.top_k       = tc.topk;
                return nv::nvfp4_moe_down_exact(s, dn);
            });
            r1_ok = r1_ok && st.ok();
        }
        if (!report(r1_ok && guards_ok(h_ref) && guards_ok(y_ref), "%s: R=1 baseline gate_up + down", tc.label)) {
            continue;
        }

        // Compare R = 2, 3, 4, 5, 8 against R = 1 (0-bit memcmp == 0 on both h and y).
        Buf h_mr   = make_buf(uint64_t(maxR) * h_row_bytes + tc.h_byte_off);
        Buf y_mr   = make_buf(uint64_t(maxR) * y_row_bytes);
        Buf uids_m = make_buf(uint64_t(maxR) * tc.topk * 4u);
        Buf ucnt_m = make_buf(16u);
        bool all_ok = true;
        std::string fail_detail;
        for (const uint32_t R : kVerifyRs) {
            fill(h_mr, 0x5Au);
            fill(y_mr, 0x5Au);
            const uint64_t x_span = (uint64_t(R - 1u) * xs + tc.D) * 2u;
            const Status   st     = run_frame([&](CudaStream& s) {
                const MoeUnionArgs ua{idsb.at(0, uint64_t(R) * tc.topk * 4u),
                                      uids_m.at(0, uint64_t(R) * tc.topk * 4u), ucnt_m.view(), R, tc.topk, tc.E};
                Status e = K().moe_union(s, ua);
                if (!e.ok()) {
                    return e;
                }
                nv::Nvfp4MoeGateUpArgs gu{};
                gu.x           = xb.at(tc.x_byte_off, x_span);
                gu.ids         = idsb.at(0, uint64_t(R) * tc.topk * 4u);
                gu.union_ids   = uids_m.at(0, uint64_t(R) * tc.topk * 4u);
                gu.union_count = ucnt_m.view();
                gu.h           = h_mr.at(tc.h_byte_off, uint64_t(R) * h_row_bytes);
                gu.ew          = m.ew;
                gu.rows        = R;
                gu.top_k       = tc.topk;
                gu.x_stride    = xs;
                e              = nv::nvfp4_moe_gate_up_exact(s, gu);
                if (!e.ok()) {
                    return e;
                }
                nv::Nvfp4MoeDownArgs dn{};
                dn.h           = h_mr.at(tc.h_byte_off, uint64_t(R) * h_row_bytes);
                dn.ids         = idsb.at(0, uint64_t(R) * tc.topk * 4u);
                dn.weights     = wtsb.at(0, uint64_t(R) * tc.topk * 2u);
                dn.union_ids   = uids_m.at(0, uint64_t(R) * tc.topk * 4u);
                dn.union_count = ucnt_m.view();
                dn.y           = y_mr.at(0, uint64_t(R) * y_row_bytes);
                dn.ew          = m.ew;
                dn.rows        = R;
                dn.top_k       = tc.topk;
                return nv::nvfp4_moe_down_exact(s, dn);
            });
            const bool h_eq = st.ok() && same_host(h_mr.as<uint8_t>() + tc.h_byte_off,
                                                   h_ref.as<uint8_t>() + tc.h_byte_off, size_t(R * h_row_bytes));
            const bool y_eq = st.ok() && same_host(y_mr.as<uint8_t>(), y_ref.as<uint8_t>(), size_t(R * y_row_bytes));
            if (!st.ok() || !h_eq || !y_eq) {
                all_ok = false;
                if (fail_detail.empty()) {
                    fail_detail = fmt(" first fail at R=%u (st=%s h_eq=%d y_eq=%d)", R, st.message.c_str(), int(h_eq),
                                      int(y_eq));
                }
            }
        }
        report(all_ok && guards_ok(h_mr) && guards_ok(y_mr) && guards_ok(uids_m) && guards_ok(ucnt_m),
               "%s (E=%u k=%u D=%u I=%u xs=%u xoff=%u hoff=%u): R={2,3,4,5,8} == R=1 bitwise (memcmp==0)%s", tc.label,
               tc.E, tc.topk, tc.D, tc.I, xs, tc.x_byte_off, tc.h_byte_off, fail_detail.c_str());
    }

    // Also verify standalone nvfp4_gemv_exact across R = 2, 3, 4, 5, 8 vs R = 1 for vec-SMEM (K=2048),
    // SMEM-cap-overflow (K=4096 at R=8), and 4B-aligned strided fallback (K=192, +4B).
    struct GemvCase {
        const char* label;
        uint32_t    n, k, x_extra, x_off;
        bool        f32, hc;
    };
    static const GemvCase kGemvCases[] = {
        {"gemv-vec-smem-2048", 520, 2048, 0, 0, false, true},
        {"gemv-smem-overflow-4096", 136, 4096, 0, 0, true, false},
        {"gemv-fallback-unaligned-192", 73, 192, 6, 4, false, true},
    };
    for (const GemvCase& gc : kGemvCases) {
        const uint32_t maxR = 8u;
        const uint32_t xs   = gc.k + gc.x_extra;
        const uint32_t yb   = gc.f32 ? 4u : 2u;
        const QProj    q    = random_qproj(prng, 1, gc.n, gc.k, 0.1f);
        Buf            wd = upload(q.data), wa = upload(q.aux);
        BufferView     vw{}, vsb{}, vst{};
        (void)NvW::bind_projection(wd.view(), wa.view(), 1, gc.n, gc.k, &vw, &vsb, &vst);
        const std::vector<uint16_t> xh  = rand_bf16(prng, size_t(maxR) * xs, -1.0f, 1.0f);
        const std::vector<uint16_t> hc0 = rand_bf16(prng, size_t(maxR) * kHc * gc.n, -2.0f, 2.0f);
        const std::vector<uint16_t> inj = rand_bf16(prng, size_t(maxR) * kHc, 0.0f, 2.0f);
        Buf                         xb  = make_buf(uint64_t(maxR) * xs * 2u + gc.x_off);
        std::memcpy(xb.as<uint8_t>() + gc.x_off, xh.data(), xh.size() * 2u);
        Buf injb = upload(inj);
        Buf yref = make_buf(uint64_t(maxR) * gc.n * yb);
        Buf href = upload(hc0);
        bool r1_ok = true;
        for (uint32_t r = 0u; r < maxR && r1_ok; ++r) {
            nv::Nvfp4GemvArgs a1{};
            a1.x        = xb.at(gc.x_off + uint64_t(r) * xs * 2u, uint64_t(gc.k) * 2u);
            a1.w        = vw;
            a1.s_block  = vsb;
            a1.s_tensor = vst;
            a1.y        = yref.at(uint64_t(r) * gc.n * yb, uint64_t(gc.n) * yb);
            a1.rows     = 1u;
            a1.n        = gc.n;
            a1.k        = gc.k;
            a1.out_f32  = gc.f32;
            a1.hc_fuse  = gc.hc;
            a1.hc_count = kHc;
            if (gc.hc) {
                a1.hc_x   = href.at(uint64_t(r) * kHc * gc.n * 2u, uint64_t(kHc) * gc.n * 2u);
                a1.hc_inj = injb.at(uint64_t(r) * kHc * 2u, uint64_t(kHc) * 2u);
            }
            r1_ok = run_frame([&](CudaStream& s) { return nv::nvfp4_gemv_exact(s, a1); }).ok();
        }
        Buf         ymr = make_buf(uint64_t(maxR) * gc.n * yb);
        Buf         hmr = make_buf(uint64_t(maxR) * kHc * gc.n * 2u);
        bool        ok  = r1_ok;
        std::string fail_detail;
        for (const uint32_t R : kVerifyRs) {
            fill(ymr, 0x5Au);
            std::memcpy(hmr.as<uint8_t>(), hc0.data(), hc0.size() * 2u);
            nv::Nvfp4GemvArgs am{};
            am.x        = xb.at(gc.x_off, (uint64_t(R - 1u) * xs + gc.k) * 2u);
            am.w        = vw;
            am.s_block  = vsb;
            am.s_tensor = vst;
            am.y        = ymr.at(0, uint64_t(R) * gc.n * yb);
            am.rows     = R;
            am.n        = gc.n;
            am.k        = gc.k;
            am.x_stride = xs;
            am.out_f32  = gc.f32;
            am.hc_fuse  = gc.hc;
            am.hc_count = kHc;
            if (gc.hc) {
                am.hc_x   = hmr.at(0, uint64_t(R) * kHc * gc.n * 2u);
                am.hc_inj = injb.at(0, uint64_t(R) * kHc * 2u);
            }
            const Status st  = run_frame([&](CudaStream& s) { return nv::nvfp4_gemv_exact(s, am); });
            const bool   yeq = st.ok() && same_host(ymr.as<uint8_t>(), yref.as<uint8_t>(), size_t(R) * gc.n * yb);
            const bool   heq = !gc.hc || same_host(hmr.as<uint8_t>(), href.as<uint8_t>(), size_t(R) * kHc * gc.n * 2u);
            if (!st.ok() || !yeq || !heq) {
                ok = false;
                if (fail_detail.empty()) {
                    fail_detail = fmt(" first fail at R=%u (st=%s yeq=%d heq=%d)", R, st.message.c_str(), int(yeq),
                                      int(heq));
                }
            }
        }
        report(ok && guards_ok(ymr) && guards_ok(hmr), "%s (n=%u k=%u): R={2,3,4,5,8} == R=1 bitwise (memcmp==0)%s",
               gc.label, gc.n, gc.k, fail_detail.c_str());
    }
}

// =================================================================================================================
// v0.11.0: STATOR_NO_V11_{B16_GEMV, GROUPED_V16, R1_MOE_TUNING, W4A8_FAST}
// =================================================================================================================
void v11_flag(const char* env, bool disable) {
    if (disable) {
        setenv(env, "1", 1);
    } else {
        unsetenv(env);
    }
}

void test_v11_env_cpu() {
    section("CPU: v0.11.0 rollback flags (live re-read) + geometry helpers");
    struct F {
        const char* env;
        bool (*fn)();
    };
    const F kFlags[] = {{nv::kB16GemvDisableEnv, nv::b16_gemv_enabled},
                        {nv::kGroupedV16DisableEnv, nv::grouped_v16_enabled},
                        {nv::kR1MoeTuningDisableEnv, nv::r1_moe_tuning_enabled},
                        {nv::kW4a8FastDisableEnv, nv::w4a8_fast_enabled}};
    for (const F& f : kFlags) {
        bool live = true;
        for (int cycle = 0; cycle < 3; ++cycle) {
            unsetenv(f.env);
            live = live && f.fn();
            setenv(f.env, "1", 1);
            live = live && !f.fn();
            setenv(f.env, "0", 1);
            live = live && f.fn();
            setenv(f.env, "on", 1);
            live = live && !f.fn();
            setenv(f.env, "", 1);
            live = live && f.fn();
            setenv(f.env, "TRUE", 1);
            live = live && !f.fn();
        }
        unsetenv(f.env);
        live = live && f.fn();
        report(live, "%s re-read on every call (3 toggle cycles, unset => enabled)", f.env);
    }
    namespace d = nv::detail;
    report(d::nvfp4_v16_moe_down_lanes(2048u, 512u, true) == 8u && d::nvfp4_v16_moe_down_lanes(2048u, 512u, false) == 16u &&
               d::nvfp4_v16_moe_down_lanes(512u, 512u, true) == 16u &&
               d::nvfp4_v16_moe_down_lanes(4096u, 2048u, true) == d::nvfp4_v16_lanes(4096u, 2048u) &&
               d::nvfp4_grouped_v16_lanes(2048u) == 32u && d::nvfp4_grouped_v16_lanes(512u) == 16u &&
               d::nvfp4_grouped_v16_lanes(64u) == 2u && d::nvfp4_grouped_v16_smem_bytes(2048u) == 16384u &&
               d::nvfp4_grouped_v16_smem_bytes(4096u) == 0u && nv::kNvfp4V16SliceRows == QW4_MAX_ROWS,
           "v0.11.0 geometry: routed down lanes 8 (tuned, D=2048 I=512) / 16 (rollback or n < 1024), grouped vec16 "
           "lanes 32 / 16 / 2 at K = 2048 / 512 / 64, grouped staging <= 16 KiB, 8-row vec16 slices");
}

void test_v11_gpu() {
    section("GPU: v0.11.0 B16 slicing / grouped vec16 / rows == 1 MoE / W4A8 fast / LOCAL: 0");
    Rng prng{0x0B11C0DE2026F00DULL};

    // LOCAL: 0 (runtime evidence; the SASS check is the build's ptxas -v / cuobjdump gate).
    {
        uint32_t     mx_e = 0xFFFFFFFFu, n_e = 0u, mx_m = 0xFFFFFFFFu, n_m = 0u;
        const Status se = nv::detail::nvfp4_exact_v11_local_bytes_for_test(&mx_e, &n_e);
        const Status sm = nv::detail::nvfp4_mma_v11_local_bytes_for_test(&mx_m, &n_m);
        report(se.ok() && sm.ok() && n_e == 15u && n_m == 8u && mx_e == 0u && mx_m == 0u,
               "localSizeBytes == 0: %u exact vec16 kernels (max %u), %u grouped vec16 / W4A8 kernels (max %u) (%s / %s)",
               n_e, mx_e, n_m, mx_m, se.message.c_str(), sm.message.c_str());
    }

    // B16: rows 9..16 as 8-row <8, true> slices == one <16, false> launch (STATOR_NO_V11_B16_GEMV=1) == 1-row calls.
    struct G {
        uint32_t n, k, R;
        bool     f32;
    };
    static const G kG[] = {{512u, 2048u, 16u, false}, {2048u, 512u, 11u, true}, {72u, 4096u, 9u, false}};
    // v0.12.0: pin STATOR_NO_V12_B16_SINGLE_READ=1 so this keeps testing the v0.11.0 slices (the single-read rollback).
    setenv(nv::kB16SingleReadDisableEnv, "1", 1);
    for (const G& g : kG) {
        const uint32_t yb = g.f32 ? 4u : 2u, xs = g.k + 8u;
        const QProj    q  = random_qproj(prng, 1, g.n, g.k, 0.1f);
        Buf            wd = upload(q.data), wa = upload(q.aux);
        BufferView     vw{}, vsb{}, vst{};
        (void)NvW::bind_projection(wd.view(), wa.view(), 1, g.n, g.k, &vw, &vsb, &vst);
        Buf        xb = upload(rand_bf16(prng, size_t(g.R) * xs, -1.0f, 1.0f));
        const auto run = [&](const Buf& y, uint32_t r0, uint32_t rows, uint32_t stride) {
            nv::Nvfp4GemvArgs a{};
            a.x        = xb.at(uint64_t(r0) * xs * 2u, (uint64_t(rows - 1u) * xs + g.k) * 2u);
            a.w        = vw;
            a.s_block  = vsb;
            a.s_tensor = vst;
            a.y        = y.at(uint64_t(r0) * g.n * yb, uint64_t(rows) * g.n * yb);
            a.rows     = rows;
            a.n        = g.n;
            a.k        = g.k;
            a.x_stride = stride;
            a.out_f32  = g.f32;
            return run_frame([&](CudaStream& s) { return nv::nvfp4_gemv_exact(s, a); });
        };
        const uint64_t bytes = uint64_t(g.R) * g.n * yb;
        Buf            ys = make_buf(bytes), yr = make_buf(bytes), y1 = make_buf(bytes);
        const Status   s1 = run(ys, 0u, g.R, xs);
        v11_flag(nv::kB16GemvDisableEnv, true);
        const Status s2 = run(yr, 0u, g.R, xs);
        v11_flag(nv::kB16GemvDisableEnv, false);
        bool ok1 = true;
        for (uint32_t r = 0u; r < g.R; ++r) {
            ok1 = ok1 && run(y1, r, 1u, 0u).ok();
        }
        report(s1.ok() && s2.ok() && ok1 && same(ys, yr, bytes) && same(ys, y1, bytes) && guards_ok(ys) &&
                   guards_ok(yr) && guards_ok(y1),
               "nvfp4_gemv_exact n=%u k=%u R=%u %s: 8-row slices BITWISE == STATOR_NO_V11_B16_GEMV=1 (%d) == 1-row calls "
               "(%d)",
               g.n, g.k, g.R, g.f32 ? "F32" : "BF16", int(same(ys, yr, bytes)), int(same(ys, y1, bytes)));
    }
    unsetenv(nv::kB16SingleReadDisableEnv);

    // rows == 1 union skip: BITWISE == STATOR_NO_V11_R1_MOE_TUNING=1, union scratch untouched (D = 256: no lane tuning).
    {
        const QMoe m   = make_qmoe(prng, 8u, 4u, 256u, 256u, 128u, false, Router::Normal);
        Act        act = make_act(prng, 1u, m.D);
        Scr        S[2] = {make_scr(m, 1u), make_scr(m, 1u)};
        Buf        o[2] = {make_buf(uint64_t(m.D) * 2u), make_buf(uint64_t(m.D) * 2u)};
        Buf        h[2] = {upload(act.hc0), upload(act.hc0)};
        bool       ok   = true;
        for (uint32_t v = 0u; v < 2u; ++v) {
            fill(S[v].uids, 0x5Cu);
            fill(S[v].ucnt, 0x5Cu);
            v11_flag(nv::kR1MoeTuningDisableEnv, v == 1u);
            ok = ok && run_exact(layer_args(m, S[v], act.xb.view(), o[v].view(), h[v].view(), act.injb.view(), 1u, true,
                                            false),
                                 false)
                           .ok();
            v11_flag(nv::kR1MoeTuningDisableEnv, false);
        }
        const bool eq = same(o[0], o[1], uint64_t(m.D) * 2u) && same(h[0], h[1], uint64_t(kHc) * m.D * 2u) &&
                        same(S[0].h, S[1].h, uint64_t(m.topk) * m.I * 2u) &&
                        same(S[0].ye, S[1].ye, uint64_t(m.topk) * m.D * 2u);
        report(ok && eq && all_bytes(S[0].ucnt, 0x5Cu) && all_bytes(S[0].uids, 0x5Cu) && !all_bytes(S[1].ucnt, 0x5Cu) &&
                   scr_guards_ok(S[0]) && scr_guards_ok(S[1]),
               "nvfp4_moe_exact R=1: moe_union skipped (union scratch untouched), out / hc_x / h / y_experts BITWISE == "
               "STATOR_NO_V11_R1_MOE_TUNING=1 (%d)",
               int(eq));
    }

    // Grouped vec16 (rows <= 32) and W4A8 fast (rows > 32): both variants vs exact_chunked, routing BITWISE.
    struct M {
        uint32_t    R, E, topk, D, I;
        const char* env;
        double      rel; // < 0: info only (W4A8 quantisation error)
    };
    static const M kM[] = {{16u, 16u, 4u, 512u, 256u, nv::kGroupedV16DisableEnv, 4e-3},
                           {32u, 32u, 8u, 2112u, 64u, nv::kGroupedV16DisableEnv, 4e-3},
                           {64u, 16u, 4u, 128u, 128u, nv::kW4a8FastDisableEnv, -1.0}};
    for (const M& c : kM) {
        const QMoe        m  = make_qmoe(prng, c.E, c.topk, c.D, c.I, 64u, false, Router::Normal);
        const std::string nm = fmt("nvfp4_moe_mma rows=%u E=%u k=%u D=%u I=%u [%s]", c.R, c.E, c.topk, c.D, c.I, c.env);
        Act               act = make_act(prng, c.R, c.D);
        Scr               Sr  = make_scr(m, c.R);
        Buf               orf = make_buf(uint64_t(c.R) * c.D * 2u), hrf = upload(act.hc0);
        const Status      es  = run_exact(
            layer_args(m, Sr, act.xb.view(), orf.view(), hrf.view(), act.injb.view(), c.R, false, false), true);
        Scr  S[2] = {make_scr(m, c.R), make_scr(m, c.R)};
        Buf  o[2] = {make_buf(uint64_t(c.R) * c.D * 2u), make_buf(uint64_t(c.R) * c.D * 2u)};
        Buf  h[2] = {upload(act.hc0), upload(act.hc0)};
        bool took = es.ok();
        if (c.R > 32u) setenv("STATOR_NO_V15_ROUTER_TC", "1", 1);
        for (uint32_t v = 0u; v < 2u; ++v) {
            Buf ws = make_buf(nv::nvfp4_group_ws_bytes(c.R, c.topk, c.E));
            v11_flag(c.env, v == 1u);
            Status e;
            took = took && run_mma(layer_args(m, S[v], act.xb.view(), o[v].view(), h[v].view(), act.injb.view(), c.R,
                                              false, false),
                                   ws.view(), &e) &&
                   e.ok() && guards_ok(ws);
            v11_flag(c.env, false);
        }
        if (c.R > 32u) unsetenv("STATOR_NO_V15_ROUTER_TC");
        const bool routing = same(S[0].logits, Sr.logits, uint64_t(c.R) * c.E * 2u) &&
                             same(S[1].logits, Sr.logits, uint64_t(c.R) * c.E * 2u) &&
                             same(S[0].ids, Sr.ids, uint64_t(c.R) * c.topk * 4u) &&
                             same(S[1].ids, Sr.ids, uint64_t(c.R) * c.topk * 4u);
        if (!report(took && routing && guards_ok(o[0]) && guards_ok(o[1]),
                    "%s: exact + both variants taken, logits / ids BITWISE, canaries intact", nm.c_str())) {
            continue;
        }
        const uint16_t* a0 = o[0].as<uint16_t>();
        const uint16_t* a1 = o[1].as<uint16_t>();
        const uint16_t* rf = orf.as<uint16_t>();
        const size_t    nn = size_t(c.R) * c.D;
        tol(nm + " default vs exact_chunked",
            measure(nn, [&](size_t i) { return double(bf2f(a0[i])); }, [&](size_t i) { return double(bf2f(rf[i])); }),
            c.rel < 0.0 ? 1.0 : 2e-2, c.rel);
        tol(nm + " rollback vs exact_chunked",
            measure(nn, [&](size_t i) { return double(bf2f(a1[i])); }, [&](size_t i) { return double(bf2f(rf[i])); }),
            c.rel < 0.0 ? 1.0 : 2e-2, c.rel);
        tol(nm + " default vs rollback",
            measure(nn, [&](size_t i) { return double(bf2f(a0[i])); }, [&](size_t i) { return double(bf2f(a1[i])); }),
            2e-2, c.rel < 0.0 ? 1e-3 : 4e-3);
    }
}

// =================================================================================================================
// v0.12.0: STATOR_NO_V12_{B16_SINGLE_READ, MOE_GU_L32, BF16_GEMV_FAST}
// =================================================================================================================
void test_v12_env_cpu() {
    section("CPU: v0.12.0 rollback flags (live re-read) + geometry helpers");
    struct F {
        const char* env;
        bool (*fn)();
    };
    const F kFlags[] = {{nv::kB16SingleReadDisableEnv, nv::b16_single_read_enabled},
                        {nv::kMoeGuL32DisableEnv, nv::moe_gu_l32_enabled},
                        {nv::kBf16GemvFastDisableEnv, nv::bf16_gemv_fast_enabled}};
    for (const F& f : kFlags) {
        bool live = true;
        for (int cycle = 0; cycle < 3; ++cycle) {
            unsetenv(f.env);
            live = live && f.fn();
            setenv(f.env, "1", 1);
            live = live && !f.fn();
            setenv(f.env, "0", 1);
            live = live && f.fn();
            setenv(f.env, "on", 1);
            live = live && !f.fn();
            setenv(f.env, "", 1);
            live = live && f.fn();
            setenv(f.env, "TRUE", 1);
            live = live && !f.fn();
        }
        unsetenv(f.env);
        live = live && f.fn();
        report(live, "%s re-read on every call (3 toggle cycles, unset => enabled)", f.env);
    }
    namespace d = nv::detail;
    report(d::nvfp4_v16_moe_gate_up_lanes(512u, 2048u, true) == 32u &&
               d::nvfp4_v16_moe_gate_up_lanes(512u, 2048u, false) == 64u &&
               d::nvfp4_v16_moe_gate_up_lanes(256u, 256u, true) == d::nvfp4_v16_lanes(256u, 256u) &&
               d::nvfp4_v16_moe_gate_up_lanes(512u, 4096u, true) == d::nvfp4_v16_lanes(512u, 4096u) &&
               d::nvfp4_b16_single_read_lanes_ok(32u) && d::nvfp4_b16_single_read_lanes_ok(64u) &&
               !d::nvfp4_b16_single_read_lanes_ok(128u) && d::kNvfp4B16SmemBytes == 32768u,
           "v0.12.0 geometry: routed gate_up lanes 32 (tuned, D=2048 I=512) / 64 (rollback), unchanged elsewhere; "
           "single read for L <= 64; 32 KiB b16 staging");
}

void test_v12_gpu() {
    section("GPU: v0.12.0 single-read 9..16 rows / routed gate_up L = 32 / BF16 GEMV fast / LOCAL: 0");
    Rng prng{0x0B12C0DE2026F00DULL};

    {
        uint32_t     mx_e = 0xFFFFFFFFu, n_e = 0u, mx_b = 0xFFFFFFFFu, n_b = 0u;
        const Status se = nv::detail::nvfp4_exact_v12_local_bytes_for_test(&mx_e, &n_e);
        const Status sb = nv::detail::bf16_gemv_v12_local_bytes_for_test(&mx_b, &n_b);
        report(se.ok() && sb.ok() && n_e == 4u && n_b == 4u && mx_e == 0u && mx_b == 0u,
               "localSizeBytes == 0: %u single-read b16 kernels (max %u), %u qw4_bf16_gemv_fast kernels (max %u) (%s / "
               "%s)",
               n_e, mx_e, n_b, mx_b, se.message.c_str(), sb.message.c_str());
    }

    // Single read: rows 9..16 BITWISE == STATOR_NO_V12_B16_SINGLE_READ=1 (v0.11.0 slices) == 1-row calls.
    struct G {
        uint32_t n, k, R;
        bool     f32;
    };
    static const G kG[] = {{4096u, 2048u, 16u, false}, // L = 32, EXACT <16, true>
                           {512u, 2048u, 11u, true},   // L = 64 halves
                           {2048u, 512u, 13u, false},  // L = 16
                           {300u, 1984u, 9u, true},    // L = 32, partial tile
                           {100u, 4096u, 12u, false}}; // L = 128: v0.11.0 fallback
    for (const G& g : kG) {
        const uint32_t yb = g.f32 ? 4u : 2u, xs = g.k + 2u;
        const QProj    q  = random_qproj(prng, 1, g.n, g.k, 0.1f);
        Buf            wd = upload(q.data), wa = upload(q.aux);
        BufferView     vw{}, vsb{}, vst{};
        (void)NvW::bind_projection(wd.view(), wa.view(), 1, g.n, g.k, &vw, &vsb, &vst);
        Buf        xb  = upload(rand_bf16(prng, size_t(g.R) * xs, -1.0f, 1.0f));
        const auto run = [&](const Buf& y, uint32_t r0, uint32_t rows, uint32_t stride) {
            nv::Nvfp4GemvArgs a{};
            a.x        = xb.at(uint64_t(r0) * xs * 2u, (uint64_t(rows - 1u) * xs + g.k) * 2u);
            a.w        = vw;
            a.s_block  = vsb;
            a.s_tensor = vst;
            a.y        = y.at(uint64_t(r0) * g.n * yb, uint64_t(rows) * g.n * yb);
            a.rows     = rows;
            a.n        = g.n;
            a.k        = g.k;
            a.x_stride = stride;
            a.out_f32  = g.f32;
            return run_frame([&](CudaStream& s) { return nv::nvfp4_gemv_exact(s, a); });
        };
        const uint64_t bytes = uint64_t(g.R) * g.n * yb;
        Buf            ys = make_buf(bytes), yr = make_buf(bytes), y1 = make_buf(bytes);
        const Status   s1 = run(ys, 0u, g.R, xs);
        setenv(nv::kB16SingleReadDisableEnv, "1", 1);
        const Status s2 = run(yr, 0u, g.R, xs);
        unsetenv(nv::kB16SingleReadDisableEnv);
        bool ok1 = true;
        for (uint32_t r = 0u; r < g.R; ++r) {
            ok1 = ok1 && run(y1, r, 1u, 0u).ok();
        }
        report(s1.ok() && s2.ok() && ok1 && same(ys, yr, bytes) && same(ys, y1, bytes) && guards_ok(ys) &&
                   guards_ok(yr) && guards_ok(y1),
               "nvfp4_gemv_exact n=%u k=%u L=%u R=%u %s: single read BITWISE == STATOR_NO_V12_B16_SINGLE_READ=1 (%d) == "
               "1-row calls (%d)",
               g.n, g.k, nv::detail::nvfp4_v16_lanes(g.n, g.k), g.R, g.f32 ? "F32" : "BF16", int(same(ys, yr, bytes)),
               int(same(ys, y1, bytes)));
    }

    // Fused shared-expert SwiGLU (L = 64 at I_s = 512 / D = 2048): g / u / h BITWISE == rollback == 1-row calls.
    for (const uint32_t R : {10u, 16u}) {
        const uint32_t n = 512u, k = 2048u;
        const QProj    qg = random_qproj(prng, 1, n, k, 0.1f), qu = random_qproj(prng, 1, n, k, 0.1f);
        Buf            gd = upload(qg.data), ga = upload(qg.aux), ud = upload(qu.data), ua = upload(qu.aux);
        BufferView     gw{}, gsb{}, gst{}, uw{}, usb{}, ust{};
        (void)NvW::bind_projection(gd.view(), ga.view(), 1, n, k, &gw, &gsb, &gst);
        (void)NvW::bind_projection(ud.view(), ua.view(), 1, n, k, &uw, &usb, &ust);
        Buf        xb = upload(rand_bf16(prng, size_t(R) * k, -1.0f, 1.0f));
        const auto sw = [&](const Buf& bg, const Buf& bu, const Buf& bh, uint32_t r0, uint32_t rows) {
            const uint64_t          o = uint64_t(r0) * n * 2u, len = uint64_t(rows) * n * 2u;
            nv::Nvfp4SwigluGemvArgs a{};
            a.x             = xb.at(uint64_t(r0) * k * 2u, uint64_t(rows) * k * 2u);
            a.w_gate        = gw;
            a.s_gate_block  = gsb;
            a.s_gate_tensor = gst;
            a.w_up          = uw;
            a.s_up_block    = usb;
            a.s_up_tensor   = ust;
            a.g             = bg.at(o, len);
            a.u             = bu.at(o, len);
            a.h             = bh.at(o, len);
            a.rows          = rows;
            a.n             = n;
            a.k             = k;
            return run_frame([&](CudaStream& s) { return nv::nvfp4_swiglu_gemv_exact(s, a); });
        };
        const uint64_t bytes = uint64_t(R) * n * 2u;
        Buf            g0 = make_buf(bytes), u0 = make_buf(bytes), h0 = make_buf(bytes);
        Buf            g1 = make_buf(bytes), u1 = make_buf(bytes), h1 = make_buf(bytes);
        Buf            g2 = make_buf(bytes), u2 = make_buf(bytes), h2 = make_buf(bytes);
        bool           ok = sw(g0, u0, h0, 0u, R).ok();
        setenv(nv::kB16SingleReadDisableEnv, "1", 1);
        ok = sw(g1, u1, h1, 0u, R).ok() && ok;
        unsetenv(nv::kB16SingleReadDisableEnv);
        for (uint32_t r = 0u; r < R; ++r) {
            ok = sw(g2, u2, h2, r, 1u).ok() && ok;
        }
        const bool rb = same(g0, g1, bytes) && same(u0, u1, bytes) && same(h0, h1, bytes);
        const bool g0r = same(g0, g2, bytes) && same(u0, u2, bytes) && same(h0, h2, bytes);
        report(ok && rb && g0r && guards_ok(g0) && guards_ok(u0) && guards_ok(h0),
               "nvfp4_swiglu_gemv_exact n=512 k=2048 (L=64) R=%u: single read g / u / h BITWISE == "
               "STATOR_NO_V12_B16_SINGLE_READ=1 (%d) == 1-row calls (%d)",
               R, int(rb), int(g0r));
    }

    // Routed gate_up L = 32 at D = 2048 / I = 512: R = 8 BITWISE == 1-row calls; tolerance vs L = 64 rollback.
    {
        const QMoe     m   = make_qmoe(prng, 16u, 8u, 2048u, 512u, 512u, false, Router::Normal);
        const uint32_t Rm  = QW4_MAX_ROWS;
        Act            act = make_act(prng, Rm, m.D);
        const auto     run = [&](Scr& S, const Buf& o, const Buf& h, uint32_t r0, uint32_t rows) {
            return run_exact(layer_args(m, S, act.xb.at(uint64_t(r0) * m.D * 2u, uint64_t(rows) * m.D * 2u),
                                        o.at(uint64_t(r0) * m.D * 2u, uint64_t(rows) * m.D * 2u),
                                        h.at(uint64_t(r0) * kHc * m.D * 2u, uint64_t(rows) * kHc * m.D * 2u),
                                        act.injb.at(uint64_t(r0) * kHc * 2u, uint64_t(rows) * kHc * 2u), rows, true,
                                        false),
                             false);
        };
        Scr          Sa = make_scr(m, Rm), Sb = make_scr(m, Rm), S1 = make_scr(m, 1u);
        Buf          oa = make_buf(uint64_t(Rm) * m.D * 2u), ob = make_buf(uint64_t(Rm) * m.D * 2u);
        Buf          o1 = make_buf(uint64_t(Rm) * m.D * 2u);
        Buf          ha = upload(act.hc0), hb = upload(act.hc0), h1 = upload(act.hc0);
        const Status sa = run(Sa, oa, ha, 0u, Rm);
        setenv(nv::kMoeGuL32DisableEnv, "1", 1);
        const Status sb = run(Sb, ob, hb, 0u, Rm);
        unsetenv(nv::kMoeGuL32DisableEnv);
        bool ok1 = true;
        for (uint32_t r = 0u; r < Rm; ++r) {
            ok1 = run(S1, o1, h1, r, 1u).ok() && ok1;
        }
        bool g0 = true;
        for (uint32_t R = 2u; R < Rm; ++R) {
            Scr SR = make_scr(m, R);
            Buf oR = make_buf(uint64_t(Rm) * m.D * 2u), hR = upload(act.hc0);
            g0     = g0 && run(SR, oR, hR, 0u, R).ok() && same(oR, o1, uint64_t(R) * m.D * 2u) &&
                 same(hR, h1, uint64_t(R) * kHc * m.D * 2u) && guards_ok(oR) && scr_guards_ok(SR);
        }
        report(sa.ok() && sb.ok() && ok1 && g0 && same(Sa.ids, Sb.ids, uint64_t(Rm) * m.topk * 4u) &&
                   same(o1, oa, uint64_t(Rm) * m.D * 2u) && same(h1, ha, uint64_t(Rm) * kHc * m.D * 2u) &&
                   guards_ok(oa) && guards_ok(o1) && scr_guards_ok(Sa) && scr_guards_ok(S1),
               "nvfp4_moe_exact D=2048 I=512 gate_up L=32: R=2..8 out / hc_x BITWISE == 1-row calls, routing identical "
               "to STATOR_NO_V12_MOE_GU_L32=1 (%s / %s)",
               sa.message.c_str(), sb.message.c_str());
        const uint16_t* pa = oa.as<uint16_t>();
        const uint16_t* pb = ob.as<uint16_t>();
        tol("nvfp4_moe_exact D=2048 I=512 R=8 out: gate_up L=32 vs L=64 (STATOR_NO_V12_MOE_GU_L32=1)",
            measure(size_t(Rm) * m.D, [&](size_t i) { return double(bf2f(pa[i])); },
                    [&](size_t i) { return double(bf2f(pb[i])); }),
            2e-2, 4e-3);
    }

    // BF16 GEMV fast path at the P.key / P.value shape [8192, 1024]: R = 1..8 BITWISE == rollback == 1-row calls.
    {
        const uint32_t n = 8192u, k = 1024u;
        Buf            xb = upload(rand_bf16(prng, size_t(QW4_MAX_ROWS) * k, -1.0f, 1.0f));
        Buf            wb = upload(rand_bf16(prng, size_t(n) * k, -0.06f, 0.06f));
        const auto     run = [&](const Buf& y, uint32_t r0, uint32_t rows) {
            Bf16GemvArgs a{};
            a.x    = xb.at(uint64_t(r0) * k * 2u, uint64_t(rows) * k * 2u);
            a.w    = wb.view();
            a.y    = y.at(uint64_t(r0) * n * 2u, uint64_t(rows) * n * 2u);
            a.rows = rows;
            a.n    = n;
            a.k    = k;
            return run_frame([&](CudaStream& s) { return K().bf16_gemv(s, a); });
        };
        const uint64_t all = uint64_t(QW4_MAX_ROWS) * n * 2u;
        Buf            y1  = make_buf(all);
        bool           ok  = true;
        for (uint32_t r = 0u; r < QW4_MAX_ROWS; ++r) {
            ok = run(y1, r, 1u).ok() && ok;
        }
        uint32_t bad = 0u;
        for (uint32_t R = 1u; R <= QW4_MAX_ROWS; ++R) {
            const uint64_t bytes = uint64_t(R) * n * 2u;
            Buf            ya = make_buf(bytes), yr = make_buf(bytes);
            bool           okR = run(ya, 0u, R).ok();
            setenv(nv::kBf16GemvFastDisableEnv, "1", 1);
            okR = run(yr, 0u, R).ok() && okR;
            unsetenv(nv::kBf16GemvFastDisableEnv);
            okR = okR && same(ya, yr, bytes) && same(ya, y1, bytes) && guards_ok(ya) && guards_ok(yr);
            if (!okR && bad == 0u) {
                bad = R;
            }
            ok = ok && okR;
        }
        report(ok && guards_ok(y1),
               "bf16_gemv [8192, 1024] fast path: R=1..8 BITWISE == STATOR_NO_V12_BF16_GEMV_FAST=1 == 1-row calls "
               "(first failing R=%u)",
               bad);
    }
}

} // namespace

int main() {
    std::printf("=== stator Qwen4 NVFP4_G16 kernels (tests/qwen4/test_qwen4_nvfp4) ===\n");

    // CI may export the rollback flag: clear it for the run and restore it at exit.
    const char*       prev    = std::getenv(nv::kMmaDisableEnv);
    const bool        had_env = prev != nullptr;
    const std::string saved   = had_env ? std::string(prev) : std::string();
    unsetenv(nv::kMmaDisableEnv);
    // v0.11.0 rollback flags: cleared for the run (the v0.11.0 tests toggle them), restored at exit.
    // v0.12.0 flags likewise.
    const char* const                         kV11Envs[] = {nv::kB16GemvDisableEnv,       nv::kGroupedV16DisableEnv,
                                                            nv::kR1MoeTuningDisableEnv,   nv::kW4a8FastDisableEnv,
                                                            nv::kB16SingleReadDisableEnv, nv::kMoeGuL32DisableEnv,
                                                            nv::kBf16GemvFastDisableEnv};
    std::vector<std::pair<bool, std::string>> v11_saved;
    for (const char* name : kV11Envs) {
        const char* pv = std::getenv(name);
        v11_saved.emplace_back(pv != nullptr, pv != nullptr ? std::string(pv) : std::string());
        unsetenv(name);
    }

    test_env_cpu();
    test_v11_env_cpu();
    test_v12_env_cpu();
    test_layout_cpu();
    test_bind_cpu();
    test_ws_cpu();
    test_quant_cpu();

    int               n_dev = 0;
    const cudaError_t pe    = cudaGetDeviceCount(&n_dev);
    int               code  = 0;
    if (pe != cudaSuccess || n_dev == 0) {
        std::printf("\nSKIP: no CUDA device (%s) -- GPU tests not run\n", cudaGetErrorString(pe));
        (void)cudaGetLastError();
        code = g_failures != 0 ? 1 : 77;
    } else {
        Gpu gpu;
        g_gpu     = &gpu;
        Status st = CudaDevice::create(&gpu.dev, 0);
        if (!st.ok() || gpu.dev == nullptr) {
            std::printf("\nSKIP: CudaDevice::create failed (%s)\n", st.message.c_str());
            (void)cudaGetLastError();
            code = g_failures != 0 ? 1 : 77;
        } else {
            st = CudaStream::create(*gpu.dev, &gpu.stream);
            if (st.ok()) {
                st = gpu.k.init(*gpu.dev);
            }
            if (!st.ok()) {
                report(false, "GPU setup: %s", st.message.c_str());
                code = 1;
            } else {
                const DeviceCapabilities& caps = gpu.dev->caps();
                std::printf("Device: %s (sm_%d%d, %u SMs)\n", caps.name.c_str(), caps.sm_major, caps.sm_minor,
                            caps.sm_count);
                test_gemv();
                test_moe_exact();
                test_rows_exact();
                test_verify_g0_property();
                test_moe_mma();
                test_rollback_guards();
                test_stator_blob();
                test_v11_gpu();
                test_v12_gpu();
                pf::release_resources();
                code = g_failures != 0 ? 1 : 0;
            }
            gpu.stream.reset();
        }
        gpu.dev.reset();
        g_gpu = nullptr;
    }
    if (had_env) {
        setenv(nv::kMmaDisableEnv, saved.c_str(), 1);
    } else {
        unsetenv(nv::kMmaDisableEnv);
    }
    for (size_t i = 0; i < v11_saved.size(); ++i) {
        if (v11_saved[i].first) {
            setenv(kV11Envs[i], v11_saved[i].second.c_str(), 1);
        } else {
            unsetenv(kV11Envs[i]);
        }
    }
    print_summary();
    std::printf("%s\n", code == 0 ? "ALL PASS" : (code == 77 ? "SKIP (no CUDA device)" : "FAILED"));
    return code;
}
