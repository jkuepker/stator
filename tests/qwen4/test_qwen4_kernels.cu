// tests/qwen4/test_qwen4_kernels.cu -- Qwen4 G0 per-kernel unit oracle suite (CUDA sm_121a port).
//
// 1:1 port of the Dynamo Metal suite tests/qwen4/test_qwen4_kernels.mm (209 checks): independent CPU FP64 / FP32
// reference oracles written directly from docs/plans/2026-12-04-qwen4-math-contracts.md sections 0-7 and the
// section 10.1 G0 table, plus bitwise rows-exact checks (R = 1..8, contract section 0.4 / AGENTS.md section 4).
// Same shapes, seeds, tolerances, oracles and check wording/order as the .mm (the CUDA kernels are a bit-faithful
// port of the Metal shaders: same reduction trees, a CUDA warp == a 32-lane simdgroup).
//
// Harness rules (guards against vacuous passes):
//   * GPU outputs are pre-filled with a NaN sentinel (0xFF bytes) and checked for surviving sentinels;
//   * every bitwise rows-exact check is paired with an oracle-tolerance check on the same output;
//   * the rows-exact reference for stateful kernels is R sequential 1-row calls with state committed
//     between them (GDN state / conv rings / PLE ring / QSA tail), never R independent calls;
//   * "twin" checks (CPU FP32 re-implementations with the GPU reduction order) report exact-match counts
//     honestly: transcendentals (rsqrt / exp / sin / cos) are only required to agree within 1 BF16 ULP.
//
// CUDA harness: buffers are cudaMallocManaged (host_ptr coherent); every "frame" is enqueued on one stream and
// synchronised before the host touches any buffer; any CUDA error after a frame is fatal (exit 1) because sticky
// context errors would poison every later check. Pure-CPU checks run first, before the device probe.
//
// Usage: test_qwen4_kernels [test-name]      Exit code: 0 = all pass, 1 = failure, 77 = no CUDA device.

#include "models/qwen4/kernels/qwen4_kernels.hpp"
#include "models/qwen4/kernels/qw4_fp8row_dispatch.hpp"
#include "models/qwen4/kernels/qw4_graph_ctrl.cuh"
#include "models/qwen4/kernels/qw4_nvfp4_dispatch.hpp"
#include "models/qwen4/qwen4_batch_decode.hpp"
#include "models/qwen4/qwen4_mtp_opt.hpp" // hc_up_mix_v2 / hc_up_mix_v2_max_local_bytes

#include "stator/cuda_ctx.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cinttypes>
#include <cmath>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

using namespace stator;
using namespace stator::qwen4;

// v0.18 LOCAL: 0 probes. Without -rdc only the defining TU can name a __global__ symbol, so each owned .cu exports a
// tiny host hook that returns cudaFuncAttributes::localSizeBytes of its v0.18 kernels.
namespace stator::qwen4::detail {
cudaError_t qw4_v18_moe_combine_dec8_local_bytes(uint32_t* local_bytes);        // qwen4_kernels.cu
cudaError_t qw4_v18_gdn_recurrent_local_bytes(uint32_t* local_bytes);           // qw4_gdn_exact.cu
cudaError_t qw4_v18_bf16_gemv_local_bytes(uint32_t* max_local, uint32_t* n_kernels); // qw4_bf16_gemv_exact.cu
// The exact dispatch predicates the launchers call (so the tests assert the guards, not only that two launches agree).
bool qw4_v18_moe_combine_dec8_selected(uint32_t rows, uint32_t top_k, uint32_t d_model, uint32_t out_stride,
                                       uint32_t shared_stride, bool has_shared, bool hc_fuse, uint32_t hc_row_stride,
                                       const void* y, const void* sh, const void* out, const void* hc_x); // qwen4_kernels.cu
bool qw4_v18_hc_up_vec_selected(uint32_t rank, uint32_t d_stride, uint32_t a_stride, const void* d,
                                const void* a_out);                                                      // qw4_norm_hc_exact.cu
bool qw4_v18_gdn_rec_v2_selected();                                                                      // qw4_gdn_exact.cu
bool qw4_v18_bf16_gemv_par_selected();                                                                   // qw4_bf16_gemv_exact.cu
} // namespace stator::qwen4::detail

namespace {

// =========================================================================================================
// Reporting
// =========================================================================================================
int g_checks = 0;
int g_failures = 0;
int g_skips = 0;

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

__attribute__((format(printf, 1, 2))) void skip(const char* fmt, ...) {
    ++g_skips;
    std::printf("  [SKIP] ");
    va_list ap;
    va_start(ap, fmt);
    std::vprintf(fmt, ap);
    va_end(ap);
    std::printf("\n");
}

#define REQUIRE_OK(expr)                                                                       \
    do {                                                                                       \
        const ::stator::Status _st = (expr);                                                   \
        if (!_st.ok()) {                                                                       \
            report(false, "%s:%d: %s -> %s", __FILE__, __LINE__, #expr, _st.message.c_str());  \
            return;                                                                            \
        }                                                                                      \
    } while (0)

#define TRY_ST(expr)                        \
    do {                                    \
        const ::stator::Status _s = (expr); \
        if (!_s.ok()) return _s;            \
    } while (0)

// =========================================================================================================
// BF16 / E4M3 / float helpers (CPU twins of qw4_common.cuh)
// =========================================================================================================
inline float bf2f(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f2bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

inline float rA(float f) { return bf2f(f2bf(f)); }
inline double rAd(double d) { return double(rA(float(d))); }

// BF16 ULP distance (sign-magnitude ordered; NaN vs NaN = 0, NaN vs number = huge).
inline int bf16_ulp(uint16_t a, uint16_t b) {
    const bool na = (a & 0x7FFFu) > 0x7F80u, nb = (b & 0x7FFFu) > 0x7F80u;
    if (na || nb) return (na && nb) ? 0 : 1 << 20;
    auto ord = [](uint16_t v) { return (v & 0x8000u) ? -int(v & 0x7FFFu) : int(v); };
    return std::abs(ord(a) - ord(b));
}

double e4m3_to_double(uint8_t v) {
    const int s = (v >> 7) & 1, e = (v >> 3) & 0xF, m = v & 7;
    if (e == 15 && m == 7) return std::nan("");
    double mag = (e == 0) ? std::ldexp(double(m), -9) : std::ldexp(1.0 + m / 8.0, e - 7);
    return s ? -mag : mag;
}

inline double sigmoid_d(double x) { return 1.0 / (1.0 + std::exp(-x)); }
inline double silu_d(double x) { return x / (1.0 + std::exp(-x)); }

// FP32 twins that mirror the GPU op sequence (each op rounded to float).
inline float sigmoid_f(float x) {
    const float e = float(std::exp(-double(x)));
    const float d = 1.0f + e;
    return 1.0f / d;
}

// Emulates qw4_simd_sum (__shfl_xor_sync butterfly 16, 8, 4, 2, 1; lane 0 result).
float tree32(const float* v) {
    float a[32];
    float b[32] = {};
    std::memcpy(a, v, sizeof a);
    for (int off = 16; off > 0; off >>= 1) {
        for (int l = 0; l < 32; ++l) b[l] = a[l] + a[l ^ off];
        std::memcpy(a, b, sizeof a);
    }
    return a[0];
}

// =========================================================================================================
// Tolerance / bitwise checks (contract 10.1: rel_l2 <= tol.rel_l2 AND max_abs <= tol.max_abs * max(1, max|ref|))
// =========================================================================================================
struct Tol {
    double max_abs;
    double rel_l2;
};

struct TolResult {
    double max_err = 0, lim = 0, rel = 0;
    size_t nonfinite = 0;
    bool ok = false;
};

TolResult measure_tol(const std::vector<double>& got, const std::vector<double>& ref, Tol tol) {
    TolResult t;
    double max_ref = 0.0, num = 0.0, den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i])) ++t.nonfinite;
        const double e = got[i] - ref[i];
        max_ref = std::max(max_ref, std::fabs(ref[i]));
        t.max_err = std::max(t.max_err, std::fabs(e));
        num += e * e;
        den += ref[i] * ref[i];
    }
    t.rel = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
    t.lim = tol.max_abs * std::max(1.0, max_ref);
    t.ok = t.nonfinite == 0 && t.max_err <= t.lim && t.rel <= tol.rel_l2;
    return t;
}

bool check_tol(const char* what, const std::vector<double>& got, const std::vector<double>& ref, Tol tol) {
    const TolResult t = measure_tol(got, ref, tol);
    return report(t.ok, "%s: n=%zu max_abs=%.3e (lim %.3e) rel_l2=%.3e (lim %.1e) nonfinite=%zu", what, ref.size(),
                  t.max_err, t.lim, t.rel, tol.rel_l2, t.nonfinite);
}

std::vector<double> bf16_to_d(const uint16_t* p, size_t n) {
    std::vector<double> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = bf2f(p[i]);
    return v;
}

std::vector<double> f32_to_d(const float* p, size_t n) {
    return std::vector<double>(p, p + n);
}

struct BitCmp {
    size_t mism = 0;
    int max_ulp = 0;
};

BitCmp cmp_bf16(const uint16_t* a, const uint16_t* b, size_t n) {
    BitCmp c;
    for (size_t i = 0; i < n; ++i) {
        if (a[i] != b[i]) {
            ++c.mism;
            c.max_ulp = std::max(c.max_ulp, bf16_ulp(a[i], b[i]));
        }
    }
    return c;
}

// Twin check: <= max_ulp everywhere and at least min_exact of the elements bit-exact.
bool check_twin(const char* what, const uint16_t* gpu, const uint16_t* twin, size_t n, int max_ulp,
                double min_exact) {
    const BitCmp c = cmp_bf16(gpu, twin, n);
    const double exact = n ? double(n - c.mism) / double(n) : 1.0;
    return report(c.max_ulp <= max_ulp && exact >= min_exact,
                  "%s: %zu/%zu bit-exact (%.4f%%), max %d BF16 ULP (allowed %d ULP, >= %.2f%% exact)", what,
                  n - c.mism, n, 100.0 * exact, c.max_ulp, max_ulp, 100.0 * min_exact);
}

bool same_bytes(const void* a, const void* b, size_t n) { return std::memcmp(a, b, n) == 0; }

// =========================================================================================================
// GPU context & buffers
// =========================================================================================================
struct Gpu {
    std::unique_ptr<CudaDevice> dev;
    std::unique_ptr<CudaStream> stream;
    Qwen4Kernels k;
};

Gpu* g_gpu = nullptr;

void print_summary() {
    std::printf("\n=== G0 summary: %d checks, %d failures, %d skipped ===\n", g_checks, g_failures, g_skips);
    std::printf("checks=%d failures=%d skips=%d\n", g_checks, g_failures, g_skips);
}

// Any CUDA error after a frame poisons the context (sticky errors): stop instead of cascading failures.
[[noreturn]] void fatal_cuda(const char* what, const char* msg) {
    ++g_failures;
    std::fprintf(stderr, "FATAL: %s: %s -- aborting the suite (CUDA context errors are sticky)\n", what, msg);
    std::printf("  [FAIL] FATAL CUDA error: %s: %s\n", what, msg);
    print_summary();
    std::printf("FAILED\n");
    std::fflush(stdout);
    std::exit(1);
}

struct Buf {
    CudaBuffer cb;
    template <typename T> T* as() const { return static_cast<T*>(cb.host_ptr); }
    BufferView view() const { return cb.view(); }
    BufferView at(uint64_t off, uint64_t len) const { return cb.view(off, len); }
    BufferView from(uint64_t off) const { return cb.view(off); }
    uint64_t bytes() const { return cb.size; }
};

Buf make_buf(uint64_t bytes) {
    Buf b;
    const uint64_t n = std::max<uint64_t>(bytes, 16);
    const Status st = g_gpu->dev->alloc_managed(n, 256, &b.cb);
    if (!st.ok() || b.cb.host_ptr == nullptr) {
        std::fprintf(stderr, "alloc_managed(%" PRIu64 ") failed: %s\n", bytes, st.message.c_str());
        std::exit(1);
    }
    std::memset(b.cb.host_ptr, 0, size_t(b.cb.size));
    return b;
}

template <typename T> Buf make_buf_from(const std::vector<T>& v) {
    Buf b = make_buf(v.size() * sizeof(T));
    std::memcpy(b.cb.host_ptr, v.data(), v.size() * sizeof(T));
    return b;
}

template <typename T> std::vector<T> download(const Buf& b, size_t n) {
    std::vector<T> v(n);
    std::memcpy(v.data(), b.cb.host_ptr, n * sizeof(T));
    return v;
}

void fill_sentinel(const Buf& b) { std::memset(b.cb.host_ptr, 0xFF, size_t(b.cb.size)); }

size_t count_sentinel_u16(const uint16_t* p, size_t n) {
    size_t c = 0;
    for (size_t i = 0; i < n; ++i) c += (p[i] == 0xFFFFu);
    return c;
}

size_t count_sentinel_u32(const uint32_t* p, size_t n) {
    size_t c = 0;
    for (size_t i = 0; i < n; ++i) c += (p[i] == 0xFFFFFFFFu);
    return c;
}

// Enqueue `enc` on the stream and wait for completion (stream order replaces the Metal stage barriers).
template <typename F> Status run_frame(F&& enc) {
    CudaStream& s = *g_gpu->stream;
    const Status est = enc(s);
    const Status sst = s.synchronize();
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) fatal_cuda(cudaGetErrorName(ce), cudaGetErrorString(ce));
    if (!sst.ok()) fatal_cuda("CudaStream::synchronize", sst.message.c_str());
    return est;
}

Qwen4Kernels& K() { return g_gpu->k; }

// =========================================================================================================
// Random data
// =========================================================================================================
std::mt19937_64 g_rng(0x5157454E34ULL);

float urand(float lo, float hi) {
    std::uniform_real_distribution<float> d(lo, hi);
    return d(g_rng);
}

int irand(int lo, int hi) {
    std::uniform_int_distribution<int> d(lo, hi);
    return d(g_rng);
}

std::vector<uint16_t> rand_bf16(size_t n, float lo, float hi) {
    std::vector<uint16_t> v(n);
    for (auto& x : v) x = f2bf(urand(lo, hi));
    return v;
}

std::vector<float> rand_f32(size_t n, float lo, float hi) {
    std::vector<float> v(n);
    for (auto& x : v) x = urand(lo, hi);
    return v;
}

// Finite E4M3 code with exponent field <= emax (emax <= 14 never produces the 0x7F / 0xFF NaN codes).
uint8_t rand_e4m3(int emax) {
    return uint8_t((irand(0, 1) << 7) | (irand(0, emax) << 3) | irand(0, 7));
}

std::vector<float> host_inv_freq() {
    std::vector<float> f(32);
    rope_inv_freq_fp32(kRopeTheta, f.data());
    return f;
}

// =========================================================================================================
// 1. qw4_bf16_gemv
// =========================================================================================================
void test_bf16_gemv() {
    std::printf("\n== qw4_bf16_gemv (dense BF16, R = 1..8) ==\n");
    const uint32_t shapes[][2] = {{1000, 2048}, {256, 8192}, {8, 512}};
    for (auto& sh : shapes) {
        const uint32_t N = sh[0], Kd = sh[1], R = 8;
        const float ws = 1.7f / std::sqrt(float(Kd));
        auto w = rand_bf16(size_t(N) * Kd, -ws, ws);
        auto x = rand_bf16(size_t(R) * Kd, -2.0f, 2.0f);
        Buf bw = make_buf_from(w), bx = make_buf_from(x);
        Buf y8 = make_buf(size_t(R) * N * 2), yf = make_buf(size_t(R) * N * 4);
        fill_sentinel(y8);
        fill_sentinel(yf);
        REQUIRE_OK(run_frame([&](CudaStream& s) {
            Bf16GemvArgs a;
            a.x = bx.view(); a.w = bw.view(); a.y = y8.view(); a.rows = R; a.n = N; a.k = Kd;
            TRY_ST(K().bf16_gemv(s, a));
            a.y = yf.view(); a.out_f32 = true;
            return K().bf16_gemv(s, a);
        }));
        std::vector<double> ref(size_t(R) * N);
        for (uint32_t r = 0; r < R; ++r)
            for (uint32_t n = 0; n < N; ++n) {
                double acc = 0.0;
                for (uint32_t k = 0; k < Kd; ++k) acc += double(bf2f(w[size_t(n) * Kd + k])) * bf2f(x[size_t(r) * Kd + k]);
                ref[size_t(r) * N + n] = acc;
            }
        char name[160];
        const uint16_t* yb = y8.as<uint16_t>();
        report(count_sentinel_u16(yb, size_t(R) * N) == 0 && count_sentinel_u32(yf.as<uint32_t>(), size_t(R) * N) == 0,
               "N=%u K=%u: no surviving sentinel", N, Kd);
        std::snprintf(name, sizeof name, "N=%u K=%u BF16 out vs FP64", N, Kd);
        check_tol(name, bf16_to_d(yb, size_t(R) * N), ref, Tol{8e-3, 4e-3});
        std::snprintf(name, sizeof name, "N=%u K=%u F32 out vs FP64", N, Kd);
        check_tol(name, f32_to_d(yf.as<float>(), size_t(R) * N), ref, Tol{1e-5, 1e-5});
        size_t mism = 0;
        for (size_t i = 0; i < size_t(R) * N; ++i) mism += (yb[i] != f2bf(yf.as<float>()[i]));
        report(mism == 0, "N=%u K=%u: BF16 out == rA(F32 out) bitwise (single rounding; %zu mismatches)", N, Kd, mism);

        std::vector<Buf> one(R);
        for (uint32_t r = 0; r < R; ++r) {
            one[r] = make_buf(size_t(N) * 2);
            fill_sentinel(one[r]);
        }
        REQUIRE_OK(run_frame([&](CudaStream& s) {
            for (uint32_t r = 0; r < R; ++r) {
                Bf16GemvArgs a;
                a.x = bx.at(uint64_t(r) * Kd * 2, uint64_t(Kd) * 2); a.w = bw.view(); a.y = one[r].view();
                a.rows = 1; a.n = N; a.k = Kd;
                TRY_ST(K().bf16_gemv(s, a));
            }
            return Status::Ok();
        }));
        size_t bad_rows = 0;
        for (uint32_t RR = 1; RR <= R; ++RR) {
            Buf yr = make_buf(size_t(RR) * N * 2);
            fill_sentinel(yr);
            REQUIRE_OK(run_frame([&](CudaStream& s) {
                Bf16GemvArgs a;
                a.x = bx.view(); a.w = bw.view(); a.y = yr.view(); a.rows = RR; a.n = N; a.k = Kd;
                return K().bf16_gemv(s, a);
            }));
            for (uint32_t r = 0; r < RR; ++r)
                if (!same_bytes(yr.as<uint16_t>() + size_t(r) * N, one[r].as<uint16_t>(), size_t(N) * 2)) ++bad_rows;
        }
        report(bad_rows == 0, "N=%u K=%u: rows-exact R=1..8 vs 1-row calls (0-bit diff; %zu bad rows)", N, Kd, bad_rows);
    }
}

// =========================================================================================================
// 2. FP8_Block128 + MoE
// =========================================================================================================
void test_e4m3_decode() {
    std::printf("\n== E4M3 exact decode (all 256 codes, via qw4_ple_gather scale = 1) ==\n");
    std::vector<uint8_t> table(256);
    for (int c = 0; c < 256; ++c) table[size_t(c)] = uint8_t(c);
    std::vector<uint32_t> ids = {0, 1};
    Buf bt = make_buf_from(table), bi = make_buf_from(ids), be = make_buf(256 * 2);
    fill_sentinel(be);
    REQUIRE_OK(run_frame([&](CudaStream& s) {
        PleGatherArgs a;
        a.table = bt.view(); a.row_ids = bi.view(); a.e = be.view(); a.rows = 1; a.n_heads = 2; a.head_dim = 128;
        a.scale = 1.0f;
        return K().ple_gather(s, a);
    }));
    const uint16_t* e = be.as<uint16_t>();
    size_t finite = 0, bad = 0, nan_ok = 0;
    for (int c = 0; c < 256; ++c) {
        const double ref = e4m3_to_double(uint8_t(c));
        if (std::isnan(ref)) {
            nan_ok += std::isnan(bf2f(e[c])) ? 1 : 0;
            continue;
        }
        ++finite;
        if (double(bf2f(e[c])) != ref || e[c] != f2bf(float(ref))) ++bad;
    }
    report(finite == 254 && bad == 0, "254 finite codes decode exactly (%zu finite, %zu mismatches)", finite, bad);
    report(nan_ok == 2, "0x7F / 0xFF decode to NaN (%zu/2)", nan_ok);
    report(e[0x00] == 0x0000 && e[0x80] == 0x8000 && bf2f(e[0x01]) == std::ldexp(1.0f, -9) &&
               bf2f(e[0x08]) == std::ldexp(1.0f, -6) && bf2f(e[0x7E]) == 448.0f && bf2f(e[0xFE]) == -448.0f,
           "edge codes: +0, -0, min subnormal 2^-9, min normal 2^-6, max normal +-448");
}

void test_fp8b128_gemv() {
    std::printf("\n== qw4_fp8b128_gemv (128x128 block scales, block-split K loop, R = 1..8) ==\n");
    const uint32_t N = 256, Kd = 384, R = 8; // 2 x 3 scale blocks: crosses the 128 / 256 boundaries
    std::vector<uint8_t> w(size_t(N) * Kd);
    for (auto& c : w) c = rand_e4m3(9);
    std::vector<float> sc((N / 128) * (Kd / 128));
    for (auto& v : sc) v = std::ldexp(urand(0.5f, 1.0f), irand(-9, -3)); // 2^-9 .. 2^-3: very different per block
    auto x = rand_bf16(size_t(R) * Kd, -1.0f, 1.0f);
    Buf bw = make_buf_from(w), bs = make_buf_from(sc), bx = make_buf_from(x);
    Buf y = make_buf(size_t(R) * N * 2), yf = make_buf(size_t(R) * N * 4);
    fill_sentinel(y);
    fill_sentinel(yf);
    REQUIRE_OK(run_frame([&](CudaStream& s) {
        Fp8GemvArgs a;
        a.x = bx.view(); a.w = bw.view(); a.scale = bs.view(); a.y = y.view(); a.rows = R; a.n = N; a.k = Kd;
        TRY_ST(K().fp8b128_gemv(s, a));
        a.y = yf.view(); a.out_f32 = true;
        return K().fp8b128_gemv(s, a);
    }));
    std::vector<double> ref(size_t(R) * N), wrong(size_t(R) * N);
    for (uint32_t r = 0; r < R; ++r)
        for (uint32_t n = 0; n < N; ++n) {
            double acc = 0.0, accw = 0.0;
            for (uint32_t kb = 0; kb < Kd / 128; ++kb) {
                double part = 0.0;
                for (uint32_t k = kb * 128; k < kb * 128 + 128; ++k)
                    part += e4m3_to_double(w[size_t(n) * Kd + k]) * bf2f(x[size_t(r) * Kd + k]);
                acc += part * sc[(n / 128) * (Kd / 128) + kb];
                accw += part * sc[size_t(kb % (N / 128)) * (Kd / 128) + (n / 128) % (Kd / 128)];
            }
            ref[size_t(r) * N + n] = acc;
            wrong[size_t(r) * N + n] = accw;
        }
    report(count_sentinel_u16(y.as<uint16_t>(), size_t(R) * N) == 0, "no surviving sentinel");
    check_tol("W8A16 BF16 out vs FP64 dequant oracle", bf16_to_d(y.as<uint16_t>(), size_t(R) * N), ref, Tol{1.5e-2, 2e-3});
    check_tol("W8A16 F32 out vs FP64 dequant oracle", f32_to_d(yf.as<float>(), size_t(R) * N), ref, Tol{1e-5, 1e-5});
    const TolResult tw = measure_tol(f32_to_d(yf.as<float>(), size_t(R) * N), wrong, Tol{1.5e-2, 2e-3});
    report(!tw.ok, "discriminates a mis-indexed scale block (rel_l2 vs wrong-block oracle = %.3e)", tw.rel);
    size_t bad_rows = 0;
    std::vector<std::vector<uint16_t>> one(R);
    for (uint32_t r = 0; r < R; ++r) {
        Buf y1 = make_buf(size_t(N) * 2);
        fill_sentinel(y1);
        REQUIRE_OK(run_frame([&](CudaStream& s) {
            Fp8GemvArgs a;
            a.x = bx.at(uint64_t(r) * Kd * 2, uint64_t(Kd) * 2); a.w = bw.view(); a.scale = bs.view(); a.y = y1.view();
            a.rows = 1; a.n = N; a.k = Kd;
            return K().fp8b128_gemv(s, a);
        }));
        one[r] = download<uint16_t>(y1, N);
    }
    for (uint32_t RR = 1; RR <= R; ++RR) {
        Buf yr = make_buf(size_t(RR) * N * 2);
        fill_sentinel(yr);
        REQUIRE_OK(run_frame([&](CudaStream& s) {
            Fp8GemvArgs a;
            a.x = bx.view(); a.w = bw.view(); a.scale = bs.view(); a.y = yr.view(); a.rows = RR; a.n = N; a.k = Kd;
            return K().fp8b128_gemv(s, a);
        }));
        for (uint32_t r = 0; r < RR; ++r)
            if (!same_bytes(yr.as<uint16_t>() + size_t(r) * N, one[r].data(), size_t(N) * 2)) ++bad_rows;
    }
    report(bad_rows == 0, "rows-exact R=1..8 vs 1-row calls (0-bit diff; %zu bad rows)", bad_rows);
}

// CPU router oracle on BF16 logits: (ids by (p desc, id asc), FP64 probs, w = v / sum).
struct RouteRef {
    std::vector<int> ids;
    std::vector<double> w;
    std::vector<double> probs;
};

RouteRef route_ref(const uint16_t* logits, uint32_t E, uint32_t k) {
    RouteRef rr;
    std::vector<double> l(E);
    double m = -INFINITY;
    for (uint32_t e = 0; e < E; ++e) {
        double v = bf2f(logits[e]);
        if (std::isnan(v)) v = -INFINITY;
        l[e] = v;
        m = std::max(m, v);
    }
    rr.probs.resize(E);
    double s = 0;
    for (uint32_t e = 0; e < E; ++e) s += (rr.probs[e] = std::exp(l[e] - m));
    for (auto& p : rr.probs) p /= s;
    std::vector<int> ord(E);
    std::iota(ord.begin(), ord.end(), 0);
    std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return rr.probs[size_t(a)] > rr.probs[size_t(b)]; });
    double sv = 0;
    for (uint32_t i = 0; i < k; ++i) {
        rr.ids.push_back(ord[i]);
        sv += rr.probs[size_t(ord[i])];
    }
    for (uint32_t i = 0; i < k; ++i) rr.w.push_back(rr.probs[size_t(ord[i])] / sv);
    return rr;
}

void test_moe_route() {
    std::printf("\n== qw4_moe_route (E = 256, top-8, BF16 logits, FP32 softmax, ties -> lower id) ==\n");
    const uint32_t E = 256, k = 8, R = 8;
    std::vector<uint16_t> lg = rand_bf16(size_t(R) * E, -4.0f, 4.0f);
    // Row 5: all equal -> ids 0..7, w = 1/8.
    for (uint32_t e = 0; e < E; ++e) lg[5 * E + e] = f2bf(0.0f);
    // Row 6: boundary ties: 6 clear winners, then 4 equal logits at ids {200, 150, 77, 3}.
    for (uint32_t e = 0; e < E; ++e) lg[6 * E + e] = f2bf(urand(-3.0f, 1.5f));
    for (uint32_t i = 0; i < 6; ++i) lg[6 * E + 250 - i] = f2bf(5.0f - 0.25f * float(i));
    for (uint32_t id : {200u, 150u, 77u, 3u}) lg[6 * E + id] = f2bf(3.0f);
    // Row 7: NaN logits (some at would-be top positions) and -inf lose to every finite value.
    for (uint32_t id : {0u, 9u, 100u, 255u}) lg[7 * E + id] = 0x7FC0;
    lg[7 * E + 10] = 0xFF80; // -inf
    Buf bl = make_buf_from(lg);
    Buf bid = make_buf(R * k * 4), bw = make_buf(R * k * 2), bp = make_buf(size_t(R) * E * 4);
    fill_sentinel(bid);
    fill_sentinel(bw);
    fill_sentinel(bp);
    REQUIRE_OK(run_frame([&](CudaStream& s) {
        MoeRouteArgs a{bl.view(), bid.view(), bw.view(), bp.view(), R, E, k, 0};
        return K().moe_route(s, a);
    }));
    const int* gid = bid.as<int>();
    const uint16_t* gw = bw.as<uint16_t>();
    size_t id_mism = 0;
    std::vector<double> gwd, rwd, gpd, rpd;
    for (uint32_t r = 0; r < R; ++r) {
        RouteRef rr = route_ref(lg.data() + size_t(r) * E, E, k);
        for (uint32_t i = 0; i < k; ++i) {
            id_mism += (gid[r * k + i] != rr.ids[i]);
            gwd.push_back(bf2f(gw[r * k + i]));
            rwd.push_back(rr.w[i]);
        }
        for (uint32_t e = 0; e < E; ++e) {
            gpd.push_back(bp.as<float>()[size_t(r) * E + e]);
            rpd.push_back(rr.probs[e]);
        }
    }
    report(id_mism == 0, "selected ids == oracle (value desc, id asc) on all rows incl. ties / NaN (%zu mismatches)",
           id_mism);
    bool r5 = true;
    for (uint32_t i = 0; i < k; ++i) r5 = r5 && gid[5 * k + i] == int(i) && gw[5 * k + i] == f2bf(0.125f);
    report(r5, "all-equal logits pick ids 0..7 with w = rA(1/8)");
    report(gid[6 * k + 6] == 3 && gid[6 * k + 7] == 77, "budget-boundary tie {200,150,77,3} -> {3, 77} (got %d, %d)",
           gid[6 * k + 6], gid[6 * k + 7]);
    bool nan_lost = true;
    for (uint32_t i = 0; i < k; ++i)
        for (int bad_id : {0, 9, 100, 255, 10}) nan_lost = nan_lost && gid[7 * k + i] != bad_id;
    report(nan_lost, "NaN / -inf logits never selected");
    // 10.1 router row: w tol 1e-3 / 2e-4 against the reference INCLUDING the final BF16 cast ("renorm then
    // BF16 cast"), i.e. rA(FP64 v / sum v); plus the bitwise view of the same comparison.
    {
        std::vector<double> rwd_bf(rwd.size());
        std::vector<uint16_t> rw16(rwd.size());
        for (size_t i = 0; i < rwd.size(); ++i) {
            rw16[i] = f2bf(float(rwd[i]));
            rwd_bf[i] = bf2f(rw16[i]);
        }
        check_tol("renormalised weights w vs rA(FP64 v / sum v)", gwd, rwd_bf, Tol{1e-3, 2e-4});
        check_twin("renormalised weights == rA(FP64 v / sum v)", gw, rw16.data(), rw16.size(), 0, 1.0);
    }
    check_tol("softmax probs (FP32) vs FP64", gpd, rpd, Tol{1e-6, 1e-6});

    // Rows-exact (ids, weights, probs) R = 1..8.
    size_t bad = 0;
    for (uint32_t RR = 1; RR <= R; ++RR) {
        Buf i2 = make_buf(RR * k * 4), w2 = make_buf(RR * k * 2), p2 = make_buf(size_t(RR) * E * 4);
        REQUIRE_OK(run_frame([&](CudaStream& s) {
            MoeRouteArgs a{bl.view(), i2.view(), w2.view(), p2.view(), RR, E, k, 0};
            return K().moe_route(s, a);
        }));
        bad += !same_bytes(i2.as<int>(), gid, RR * k * 4) || !same_bytes(w2.as<uint16_t>(), gw, RR * k * 2) ||
               !same_bytes(p2.as<float>(), bp.as<float>(), size_t(RR) * E * 4);
    }
    report(bad == 0, "rows-exact R=1..8 (ids, weights, probs bitwise; %zu bad calls)", bad);
}

// MoE expert weights (FP8_Block128) + shared expert (BF16) for the reduced-E layer test.
struct MoeWeights {
    uint32_t E = 0, D = 0, I = 0, Is = 0;
    std::vector<uint16_t> router, sh_gate, sh_up, sh_down, sh_scalar;
    std::vector<uint8_t> wg, wu, wd;
    std::vector<float> sg, su, sd;
    Buf b_router, b_wg, b_sg, b_wu, b_su, b_wd, b_sd, b_shg, b_shu, b_shd, b_shs;
};

MoeWeights make_moe_weights(uint32_t E, uint32_t D, uint32_t I, uint32_t Is) {
    MoeWeights m;
    m.E = E;
    m.D = D;
    m.I = I;
    m.Is = Is;
    m.router = rand_bf16(size_t(E) * D, -0.15f, 0.15f);
    auto codes = [&](size_t n) {
        std::vector<uint8_t> v(n);
        for (auto& c : v) c = rand_e4m3(9);
        return v;
    };
    auto scales = [&](size_t n) {
        std::vector<float> v(n);
        for (auto& s : v) s = std::ldexp(urand(0.5f, 1.0f), irand(-7, -5));
        return v;
    };
    m.wg = codes(size_t(E) * I * D);
    m.wu = codes(size_t(E) * I * D);
    m.wd = codes(size_t(E) * D * I);
    m.sg = scales(size_t(E) * (I / 128) * (D / 128));
    m.su = scales(size_t(E) * (I / 128) * (D / 128));
    m.sd = scales(size_t(E) * (D / 128) * (I / 128));
    const float s1 = 1.7f / std::sqrt(float(D)), s2 = 1.7f / std::sqrt(float(Is));
    m.sh_gate = rand_bf16(size_t(Is) * D, -s1, s1);
    m.sh_up = rand_bf16(size_t(Is) * D, -s1, s1);
    m.sh_down = rand_bf16(size_t(D) * Is, -s2, s2);
    m.sh_scalar = rand_bf16(D, -s1 * 2, s1 * 2);
    m.b_router = make_buf_from(m.router);
    m.b_wg = make_buf_from(m.wg); m.b_sg = make_buf_from(m.sg);
    m.b_wu = make_buf_from(m.wu); m.b_su = make_buf_from(m.su);
    m.b_wd = make_buf_from(m.wd); m.b_sd = make_buf_from(m.sd);
    m.b_shg = make_buf_from(m.sh_gate); m.b_shu = make_buf_from(m.sh_up);
    m.b_shd = make_buf_from(m.sh_down); m.b_shs = make_buf_from(m.sh_scalar);
    return m;
}

struct MoeScratch {
    Buf logits, ids, weights, probs, union_ids, union_count, h, y, shg, shu, shh, sho, shgate, out;
};

MoeScratch make_moe_scratch(const MoeWeights& m, uint32_t R, uint32_t k) {
    MoeScratch s;
    s.logits = make_buf(size_t(R) * m.E * 2);
    s.ids = make_buf(size_t(R) * k * 4);
    s.weights = make_buf(size_t(R) * k * 2);
    s.probs = make_buf(size_t(R) * m.E * 4);
    s.union_ids = make_buf(size_t(R) * k * 4);
    s.union_count = make_buf(4);
    s.h = make_buf(size_t(R) * k * m.I * 2);
    s.y = make_buf(size_t(R) * k * m.D * 2);
    s.shg = make_buf(size_t(R) * m.Is * 2);
    s.shu = make_buf(size_t(R) * m.Is * 2);
    s.shh = make_buf(size_t(R) * m.Is * 2);
    s.sho = make_buf(size_t(R) * m.D * 2);
    s.shgate = make_buf(size_t(R) * 2);
    s.out = make_buf(size_t(R) * m.D * 2);
    for (const Buf* b : {&s.logits, &s.ids, &s.weights, &s.probs, &s.h, &s.y, &s.shg, &s.shu, &s.shh, &s.sho,
                         &s.shgate, &s.out})
        fill_sentinel(*b);
    return s;
}

MoeLayerArgs moe_args(const MoeWeights& m, const MoeScratch& s, const BufferView& x, uint32_t R, uint32_t k) {
    MoeLayerArgs a{};
    a.x = x;
    a.w_router = m.b_router.view();
    a.experts = MoeExpertWeights{m.b_wg.view(), m.b_sg.view(), m.b_wu.view(), m.b_su.view(), m.b_wd.view(),
                                 m.b_sd.view(), m.E, m.D, m.I};
    a.w_sh_gate = m.b_shg.view(); a.w_sh_up = m.b_shu.view(); a.w_sh_down = m.b_shd.view();
    a.w_sh_gate_scalar = m.b_shs.view(); a.shared_ff = m.Is;
    a.logits = s.logits.view(); a.ids = s.ids.view(); a.weights = s.weights.view(); a.probs = s.probs.view();
    a.union_ids = s.union_ids.view(); a.union_count = s.union_count.view(); a.h = s.h.view();
    a.y_experts = s.y.view(); a.sh_g = s.shg.view(); a.sh_u = s.shu.view(); a.sh_h = s.shh.view();
    a.sh_out = s.sho.view(); a.sh_gate = s.shgate.view(); a.out = s.out.view();
    a.rows = R; a.top_k = k;
    return a;
}

void test_moe_layer() {
    std::printf("\n== MoE block: router + union + FP8 experts + shared expert + combine (E = 16, top-8) ==\n");
    const uint32_t E = 16, k = 8, D = 512, I = 256, Is = 256, R = 8;
    MoeWeights m = make_moe_weights(E, D, I, Is);
    auto x = rand_bf16(size_t(R) * D, -1.0f, 1.0f);
    Buf bx = make_buf_from(x);
    MoeScratch sc = make_moe_scratch(m, R, k);
    REQUIRE_OK(run_frame([&](CudaStream& s) { return K().moe_layer(s, moe_args(m, sc, bx.view(), R, k)); }));
    auto logits = download<uint16_t>(sc.logits, size_t(R) * E);
    auto ids = download<int>(sc.ids, size_t(R) * k);
    auto yex = download<uint16_t>(sc.y, size_t(R) * k * D);
    auto sho = download<uint16_t>(sc.sho, size_t(R) * D);
    auto shg = download<uint16_t>(sc.shgate, R);
    auto out = download<uint16_t>(sc.out, size_t(R) * D);
    report(count_sentinel_u16(out.data(), out.size()) == 0 && count_sentinel_u16(yex.data(), yex.size()) == 0,
           "no surviving sentinel in out / y_experts");

    // Union rows.
    std::vector<int> uni(ids.begin(), ids.end());
    std::sort(uni.begin(), uni.end());
    uni.erase(std::unique(uni.begin(), uni.end()), uni.end());
    const uint32_t ucount = sc.union_count.as<uint32_t>()[0];
    report(ucount == uni.size() && same_bytes(sc.union_ids.as<int>(), uni.data(), uni.size() * 4),
           "union expert rows = sorted unique selections (%u experts)", ucount);

    // FP64 oracle following contract 7.4 rounding points (routing from the GPU's BF16 logits).
    std::vector<double> dec(256);
    for (int c = 0; c < 256; ++c) dec[size_t(c)] = e4m3_to_double(uint8_t(c));
    auto fp8dot = [&](const std::vector<uint8_t>& W, const std::vector<float>& S, uint32_t e, uint32_t n, uint32_t Nn,
                      uint32_t Kk, const double* xv) {
        double acc = 0;
        const uint8_t* wr = W.data() + (size_t(e) * Nn + n) * Kk;
        const float* sr = S.data() + (size_t(e) * (Nn / 128) + n / 128) * (Kk / 128);
        for (uint32_t kb = 0; kb < Kk / 128; ++kb) {
            double part = 0;
            for (uint32_t i = kb * 128; i < kb * 128 + 128; ++i) part += dec[wr[i]] * xv[i];
            acc += part * sr[kb];
        }
        return acc;
    };
    std::vector<double> ref(size_t(R) * D);
    size_t id_mism = 0;
    for (uint32_t r = 0; r < R; ++r) {
        std::vector<double> xv(D);
        for (uint32_t i = 0; i < D; ++i) xv[i] = bf2f(x[size_t(r) * D + i]);
        RouteRef rr = route_ref(logits.data() + size_t(r) * E, E, k);
        std::vector<std::pair<int, std::vector<double>>> ys;
        for (uint32_t s = 0; s < k; ++s) {
            const uint32_t e = uint32_t(rr.ids[s]);
            id_mism += ids[r * k + s] != int(e);
            const double wk = rAd(rr.w[s]);
            std::vector<double> h(I);
            for (uint32_t n = 0; n < I; ++n) {
                const double g = rAd(fp8dot(m.wg, m.sg, e, n, I, D, xv.data()));
                const double u = rAd(fp8dot(m.wu, m.su, e, n, I, D, xv.data()));
                h[n] = rAd(rAd(silu_d(g)) * u);
            }
            std::vector<double> y(D);
            for (uint32_t n = 0; n < D; ++n) y[n] = rAd(rAd(fp8dot(m.wd, m.sd, e, n, D, I, h.data())) * wk);
            ys.emplace_back(int(e), std::move(y));
        }
        std::sort(ys.begin(), ys.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        std::vector<double> shh(Is);
        for (uint32_t n = 0; n < Is; ++n) {
            double g = 0, u = 0;
            for (uint32_t i = 0; i < D; ++i) {
                g += double(bf2f(m.sh_gate[size_t(n) * D + i])) * xv[i];
                u += double(bf2f(m.sh_up[size_t(n) * D + i])) * xv[i];
            }
            shh[n] = rAd(rAd(silu_d(rAd(g))) * rAd(u));
        }
        double gl = 0;
        for (uint32_t i = 0; i < D; ++i) gl += double(bf2f(m.sh_scalar[i])) * xv[i];
        const double sig = rAd(sigmoid_d(rAd(gl)));
        for (uint32_t d = 0; d < D; ++d) {
            double s = 0;
            for (uint32_t i = 0; i < Is; ++i) s += double(bf2f(m.sh_down[size_t(d) * Is + i])) * shh[i];
            double acc = 0;
            for (auto& ye : ys) acc += ye.second[d];
            ref[size_t(r) * D + d] = rAd(acc + rAd(sig * rAd(s)));
        }
    }
    report(id_mism == 0, "GPU expert ids == CPU router on GPU logits (%zu mismatches)", id_mism);
    check_tol("MoE out (canonical FP32 ascending-id combine) vs FP64 oracle", bf16_to_d(out.data(), out.size()), ref,
              Tol{1.5e-2, 2e-3});

    // Combine twins from the GPU's own y_e / s / gate (canonical and --hf-bitwise-moe).
    MoeScratch sc_hf = make_moe_scratch(m, R, k);
    REQUIRE_OK(run_frame([&](CudaStream& s) {
        MoeLayerArgs a = moe_args(m, sc_hf, bx.view(), R, k);
        a.hf_bitwise = true;
        return K().moe_layer(s, a);
    }));
    auto out_hf = download<uint16_t>(sc_hf.out, size_t(R) * D);
    std::vector<uint16_t> twin_c(size_t(R) * D), twin_h(size_t(R) * D);
    for (uint32_t r = 0; r < R; ++r) {
        std::vector<std::pair<int, uint32_t>> ord;
        for (uint32_t s = 0; s < k; ++s) ord.emplace_back(ids[r * k + s], s);
        std::sort(ord.begin(), ord.end());
        const float sig = rA(sigmoid_f(bf2f(shg[r])));
        for (uint32_t d = 0; d < D; ++d) {
            const float shv = rA(sig * bf2f(sho[size_t(r) * D + d]));
            float acc = 0.0f, acch = 0.0f;
            for (auto& o : ord) {
                const float yv = bf2f(yex[(size_t(r) * k + o.second) * D + d]);
                acc = acc + yv;
                acch = rA(acch + yv);
            }
            twin_c[size_t(r) * D + d] = f2bf(acc + shv);
            twin_h[size_t(r) * D + d] = f2bf(acch + shv);
        }
    }
    check_twin("canonical combine == FP32 ascending-id twin", out.data(), twin_c.data(), out.size(), 1, 0.999);
    check_twin("--hf-bitwise-moe combine == HF per-add BF16 twin", out_hf.data(), twin_h.data(), out.size(), 0, 1.0);
    const BitCmp hc = cmp_bf16(out.data(), out_hf.data(), out.size());
    std::printf("  [INFO] canonical vs hf-bitwise differ on %zu/%zu elements (max %d ULP)\n", hc.mism, out.size(),
                hc.max_ulp);

    // Slot-order independence: reversed slots (ids + y) combine to the same bits.
    {
        std::vector<int> rid(ids.size());
        std::vector<uint16_t> ry(yex.size());
        for (uint32_t r = 0; r < R; ++r)
            for (uint32_t s = 0; s < k; ++s) {
                rid[r * k + s] = ids[r * k + (k - 1 - s)];
                std::memcpy(&ry[(size_t(r) * k + s) * D], &yex[(size_t(r) * k + (k - 1 - s)) * D], size_t(D) * 2);
            }
        Buf bri = make_buf_from(rid), bry = make_buf_from(ry), bo = make_buf(size_t(R) * D * 2);
        fill_sentinel(bo);
        REQUIRE_OK(run_frame([&](CudaStream& s) {
            MoeCombineArgs c{};
            c.y_experts = bry.view(); c.ids = bri.view(); c.shared = sc.sho.view(); c.shared_gate = sc.shgate.view();
            c.out = bo.view(); c.rows = R; c.top_k = k; c.d_model = D;
            return K().moe_combine(s, c);
        }));
        report(same_bytes(bo.as<uint16_t>(), out.data(), out.size() * 2),
               "combine order = ascending expert id, independent of slot order (reversed slots bitwise equal)");
    }

    // Fused HcWrite in the combine == unfused qw4_hc_write.
    {
        auto X = rand_bf16(size_t(R) * 4 * D, -2.0f, 2.0f);
        std::vector<uint16_t> inj(size_t(R) * 4);
        for (auto& v : inj) v = f2bf(2.0f * rA(urand(0.05f, 0.95f)));
        Buf bxf = make_buf_from(X), bxu = make_buf_from(X), binj = make_buf_from(inj);
        MoeScratch s2 = make_moe_scratch(m, R, k);
        REQUIRE_OK(run_frame([&](CudaStream& s) {
            MoeLayerArgs a = moe_args(m, s2, bx.view(), R, k);
            a.hc_fuse = true; a.hc_x = bxf.view(); a.hc_inj = binj.view();
            TRY_ST(K().moe_layer(s, a));
            HcWriteArgs w{bxu.view(), sc.out.view(), binj.view(), R, D, 4, 0, 0, 0};
            return K().hc_write(s, w);
        }));
        report(same_bytes(bxf.as<uint16_t>(), bxu.as<uint16_t>(), X.size() * 2) &&
                   same_bytes(s2.out.as<uint16_t>(), out.data(), out.size() * 2),
               "fused HcWrite epilogue in MoE combine == unfused qw4_hc_write (bitwise)");
    }

    // Rows-exact: R-row block (union dispatch) vs 1-row blocks.
    std::vector<std::vector<uint16_t>> one(R);
    for (uint32_t r = 0; r < R; ++r) {
        MoeScratch s1 = make_moe_scratch(m, 1, k);
        REQUIRE_OK(run_frame([&](CudaStream& s) {
            return K().moe_layer(s, moe_args(m, s1, bx.at(uint64_t(r) * D * 2, uint64_t(D) * 2), 1, k));
        }));
        one[r] = download<uint16_t>(s1.out, D);
    }
    size_t bad_rows = 0;
    for (uint32_t RR = 1; RR <= R; ++RR) {
        MoeScratch sr = make_moe_scratch(m, RR, k);
        REQUIRE_OK(run_frame([&](CudaStream& s) { return K().moe_layer(s, moe_args(m, sr, bx.view(), RR, k)); }));
        for (uint32_t r = 0; r < RR; ++r)
            if (!same_bytes(sr.out.as<uint16_t>() + size_t(r) * D, one[r].data(), size_t(D) * 2)) ++bad_rows;
    }
    report(bad_rows == 0, "rows-exact R=1..8 through route + union + experts + shared + combine (%zu bad rows)",
           bad_rows);
}

// =========================================================================================================
// 3. Norms, Hyper-Connections, mRoPE
// =========================================================================================================

// CPU twin of the qw4_rmsnorm statistics (256 strided fma chains, xor tree, ascending warps).
float twin_sumsq256(const uint16_t* x, uint32_t L) {
    float part[256] = {};
    for (uint32_t c = 0; c < L; ++c) {
        const float v = bf2f(x[c]);
        part[c % 256] = std::fma(v, v, part[c % 256]);
    }
    float s = tree32(part);
    for (int sg = 1; sg < 8; ++sg) s += tree32(part + 32 * sg);
    return s;
}

struct NormCase {
    const char* name;
    uint32_t rows, n_seg, seg_len, x_seg_stride, w_len;
};

void test_rmsnorm() {
    std::printf("\n== qw4_rmsnorm: Qwen4MoeTextRMSNorm (1.0f + float(w)) in FP32 ==\n");
    const NormCase cases[] = {
        {"hc_norm grouped 4 x 2048", 8, 4, 2048, 2048, 8192},
        {"q_norm per head 16 x 256 (QG stride 512)", 8, 16, 256, 512, 256},
        {"mtp pre_fc_norm_hidden ungrouped 8192", 8, 1, 8192, 8192, 8192},
    };
    for (const NormCase& nc : cases) {
        const uint32_t R = nc.rows, xrs = nc.n_seg * nc.x_seg_stride, yrs = nc.n_seg * nc.seg_len;
        auto x = rand_bf16(size_t(R) * xrs, -3.0f, 3.0f);
        for (uint32_t r = 0; r < R; ++r)
            for (uint32_t j = 0; j < nc.n_seg; ++j)
                for (uint32_t c = 0; c < nc.seg_len; ++c) {
                    uint16_t& v = x[size_t(r) * xrs + size_t(j) * nc.x_seg_stride + c];
                    v = f2bf(bf2f(v) * float(1 + (j % 4)) * (r == 3 ? 0.0f : 1.0f)); // row 3 = zeros
                }
        std::vector<uint16_t> w(nc.w_len);
        for (uint32_t i = 0; i < nc.w_len; ++i)
            w[i] = (i % 97 == 0) ? f2bf(13.0f) : (i % 89 == 0) ? f2bf(-6.5f) : f2bf(urand(-0.4f, 0.4f));
        Buf bx = make_buf_from(x), bw = make_buf_from(w), by = make_buf(size_t(R) * yrs * 2);
        fill_sentinel(by);
        auto args = [&](uint32_t rows, const BufferView& xv, const BufferView& yv) {
            RmsNormArgs a{};
            a.x = xv; a.w = bw.view(); a.y = yv; a.rows = rows; a.n_seg = nc.n_seg; a.seg_len = nc.seg_len;
            a.x_seg_stride = nc.x_seg_stride; a.w_len = nc.w_len;
            return a;
        };
        REQUIRE_OK(run_frame([&](CudaStream& s) { return K().rmsnorm(s, args(R, bx.view(), by.view())); }));
        const uint16_t* y = by.as<uint16_t>();
        std::vector<double> ref(size_t(R) * yrs), glob(size_t(R) * yrs);
        std::vector<uint16_t> twin32(size_t(R) * yrs), twin16(size_t(R) * yrs);
        for (uint32_t r = 0; r < R; ++r) {
            double gss = 0;
            for (uint32_t j = 0; j < nc.n_seg; ++j)
                for (uint32_t c = 0; c < nc.seg_len; ++c) {
                    const double v = bf2f(x[size_t(r) * xrs + size_t(j) * nc.x_seg_stride + c]);
                    gss += v * v;
                }
            const double grs = 1.0 / std::sqrt(gss / (double(nc.seg_len) * nc.n_seg) + 1e-6);
            for (uint32_t j = 0; j < nc.n_seg; ++j) {
                const uint16_t* xs = x.data() + size_t(r) * xrs + size_t(j) * nc.x_seg_stride;
                const uint16_t* ws = w.data() + size_t(j % (nc.w_len / nc.seg_len)) * nc.seg_len;
                double ss = 0;
                for (uint32_t c = 0; c < nc.seg_len; ++c) ss += double(bf2f(xs[c])) * bf2f(xs[c]);
                const double rs = 1.0 / std::sqrt(ss / nc.seg_len + 1e-6);
                const float tot = twin_sumsq256(xs, nc.seg_len);
                const float mean = tot / float(nc.seg_len);
                const float rs32 = float(1.0 / std::sqrt(double(mean + 1e-6f)));
                for (uint32_t c = 0; c < nc.seg_len; ++c) {
                    const size_t o = size_t(r) * yrs + size_t(j) * nc.seg_len + c;
                    const float v = bf2f(xs[c]), wv = bf2f(ws[c]);
                    ref[o] = rAd(double(v) * rs * (1.0 + double(wv)));
                    glob[o] = rAd(double(v) * grs * (1.0 + double(wv)));
                    twin32[o] = f2bf((v * rs32) * (1.0f + wv));
                    twin16[o] = f2bf((v * rs32) * rA(1.0f + wv)); // forbidden BF16-folded (1 + w)
                }
            }
        }
        char nm[200];
        report(count_sentinel_u16(y, ref.size()) == 0, "%s: no surviving sentinel", nc.name);
        std::snprintf(nm, sizeof nm, "%s vs FP64", nc.name);
        check_tol(nm, bf16_to_d(y, ref.size()), ref, Tol{8e-3, 4e-3});
        std::snprintf(nm, sizeof nm, "%s == FP32-(1+w) HF-rounding twin", nc.name);
        check_twin(nm, y, twin32.data(), ref.size(), 0, 1.0); // 10.1: 0 vs HF-rounding twin
        const BitCmp b16 = cmp_bf16(y, twin16.data(), ref.size());
        report(b16.mism > ref.size() / 10, "%s: differs from forbidden BF16-folded (1+w) on %zu/%zu elements", nc.name,
               b16.mism, ref.size());
        bool zero_ok = true;
        for (uint32_t c = 0; c < yrs; ++c) zero_ok = zero_ok && (y[size_t(3) * yrs + c] & 0x7FFFu) == 0;
        report(zero_ok, "%s: zero row -> zeros (r = rsqrt(1e-6) = 1e3, no NaN)", nc.name);
        if (nc.n_seg > 1 && nc.x_seg_stride == nc.seg_len) {
            const TolResult tg = measure_tol(bf16_to_d(y, ref.size()), glob, Tol{8e-3, 4e-3});
            report(!tg.ok, "%s: grouped statistics != global statistics (rel_l2 vs global = %.3e)", nc.name, tg.rel);
        }
        size_t bad = 0;
        for (uint32_t r = 0; r < R; ++r) {
            Buf y1 = make_buf(size_t(yrs) * 2);
            REQUIRE_OK(run_frame([&](CudaStream& s) {
                return K().rmsnorm(s, args(1, bx.at(uint64_t(r) * xrs * 2, uint64_t(xrs) * 2), y1.view()));
            }));
            bad += !same_bytes(y1.as<uint16_t>(), y + size_t(r) * yrs, size_t(yrs) * 2);
        }
        report(bad == 0, "%s: rows-exact (each row of R=8 == 1-row call; %zu bad rows)", nc.name, bad);
    }
}

void test_rmsnorm_gated() {
    std::printf("\n== qw4_rmsnorm_gated: plain w, SIGMOID gate, 3 BF16 roundings ==\n");
    const uint32_t R = 8, H = 32, Dh = 128, W = H * Dh;
    auto x = rand_bf16(size_t(R) * W, -2.0f, 2.0f);
    auto z = rand_bf16(size_t(R) * W, -6.0f, 6.0f);
    auto w = rand_bf16(Dh, 0.86f, 1.04f);
    Buf bx = make_buf_from(x), bz = make_buf_from(z), bw = make_buf_from(w), by = make_buf(size_t(R) * W * 2);
    fill_sentinel(by);
    REQUIRE_OK(run_frame([&](CudaStream& s) {
        GatedNormArgs a{bx.view(), bz.view(), bw.view(), by.view(), R, H, Dh, 0, 0, 0, kRmsEps};
        return K().rmsnorm_gated(s, a);
    }));
    const uint16_t* y = by.as<uint16_t>();
    std::vector<double> ref(size_t(R) * W);
    std::vector<uint16_t> twin(ref.size()), silu_v(ref.size()), onew(ref.size()), single(ref.size());
    for (uint32_t r = 0; r < R; ++r)
        for (uint32_t h = 0; h < H; ++h) {
            const size_t base = size_t(r) * W + size_t(h) * Dh;
            double ss = 0;
            float part[32] = {};
            for (uint32_t c = 0; c < Dh; ++c) {
                const float v = bf2f(x[base + c]);
                ss += double(v) * v;
                part[c % 32] = std::fma(v, v, part[c % 32]);
            }
            const double rs = 1.0 / std::sqrt(ss / Dh + 1e-6);
            const float tot = tree32(part);
            const float rs32 = float(1.0 / std::sqrt(double(tot / float(Dh) + 1e-6f)));
            for (uint32_t c = 0; c < Dh; ++c) {
                const float xv = bf2f(x[base + c]), zv = bf2f(z[base + c]), wv = bf2f(w[c]);
                const double n = rAd(xv * rs), mm = rAd(double(wv) * n);
                ref[base + c] = rAd(mm * sigmoid_d(zv));
                const float n32 = rA(xv * rs32), m32 = rA(wv * n32);
                twin[base + c] = f2bf(m32 * sigmoid_f(zv));
                silu_v[base + c] = f2bf(m32 * (zv * sigmoid_f(zv)));
                onew[base + c] = f2bf(rA((1.0f + wv) * n32) * sigmoid_f(zv));
                single[base + c] = f2bf(((xv * rs32) * wv) * sigmoid_f(zv));
            }
        }
    report(count_sentinel_u16(y, ref.size()) == 0, "no surviving sentinel");
    check_tol("RMSNormGated vs FP64 (3-rounding oracle)", bf16_to_d(y, ref.size()), ref, Tol{8e-3, 4e-3});
    check_twin("RMSNormGated == FP32 3-rounding twin", y, twin.data(), ref.size(), 0, 1.0); // 10.1: 0 vs twin
    const BitCmp cs = cmp_bf16(y, silu_v.data(), ref.size()), co = cmp_bf16(y, onew.data(), ref.size()),
                 c1 = cmp_bf16(y, single.data(), ref.size());
    report(cs.mism > ref.size() / 2, "gate is sigmoid, not SiLU (SiLU variant differs on %zu/%zu)", cs.mism, ref.size());
    report(co.mism > ref.size() / 2, "weight is plain w, not (1 + w) (differs on %zu/%zu)", co.mism, ref.size());
    report(c1.mism > 0, "intermediate roundings #1/#2 are observable (single-rounding variant differs on %zu/%zu)",
           c1.mism, ref.size());
    size_t bad = 0;
    for (uint32_t r = 0; r < R; ++r) {
        Buf y1 = make_buf(size_t(W) * 2);
        REQUIRE_OK(run_frame([&](CudaStream& s) {
            GatedNormArgs a{bx.at(uint64_t(r) * W * 2, uint64_t(W) * 2), bz.at(uint64_t(r) * W * 2, uint64_t(W) * 2),
                            bw.view(), y1.view(), 1, H, Dh, 0, 0, 0, kRmsEps};
            return K().rmsnorm_gated(s, a);
        }));
        bad += !same_bytes(y1.as<uint16_t>(), y + size_t(r) * W, size_t(W) * 2);
    }
    report(bad == 0, "rows-exact (each row of R=8 == 1-row call; %zu bad rows)", bad);
}

// HC weights + FP64 oracle (contract 3.2).
struct HcWeights {
    uint32_t D, hc, rank;
    std::vector<uint16_t> norm, dn, up, inj;
    Buf b_norm, b_dn, b_up, b_inj;
};

HcWeights make_hc(uint32_t D, uint32_t hc, uint32_t rank) {
    HcWeights h{D, hc, rank, {}, {}, {}, {}, {}, {}, {}, {}};
    const uint32_t W = D * hc;
    h.norm = rand_bf16(W, -0.5f, 0.5f);
    h.dn = rand_bf16(size_t(rank) * W, -2.0f / std::sqrt(float(W)), 2.0f / std::sqrt(float(W)));
    h.up = rand_bf16(size_t(W) * rank, -2.5f / std::sqrt(float(rank)), 2.5f / std::sqrt(float(rank)));
    h.inj = rand_bf16(size_t(hc) * W, -4.0f / std::sqrt(float(W)), 4.0f / std::sqrt(float(W)));
    h.b_norm = make_buf_from(h.norm); h.b_dn = make_buf_from(h.dn); h.b_up = make_buf_from(h.up);
    h.b_inj = make_buf_from(h.inj);
    return h;
}

void hc_oracle(const HcWeights& h, const uint16_t* X, double div, std::vector<double>& x_in, std::vector<double>& inj) {
    const uint32_t D = h.D, hc = h.hc, W = D * hc, rank = h.rank;
    std::vector<double> N(W);
    for (uint32_t s = 0; s < hc; ++s) {
        double ss = 0;
        for (uint32_t c = 0; c < D; ++c) ss += double(bf2f(X[s * D + c])) * bf2f(X[s * D + c]);
        const double rs = 1.0 / std::sqrt(ss / D + 1e-6);
        for (uint32_t c = 0; c < D; ++c) N[s * D + c] = rAd(bf2f(X[s * D + c]) * rs * (1.0 + bf2f(h.norm[s * D + c])));
    }
    std::vector<double> a(rank);
    for (uint32_t i = 0; i < rank; ++i) {
        double d = 0;
        for (uint32_t c = 0; c < W; ++c) d += double(bf2f(h.dn[size_t(i) * W + c])) * N[c];
        a[i] = rAd(silu_d(rAd(rAd(d) / div)));
    }
    std::vector<double> M(W);
    for (uint32_t c = 0; c < W; ++c) {
        double u = 0;
        for (uint32_t i = 0; i < rank; ++i) u += double(bf2f(h.up[size_t(c) * rank + i])) * a[i];
        M[c] = rAd(sigmoid_d(rAd(u)));
    }
    x_in.assign(D, 0.0);
    for (uint32_t c = 0; c < D; ++c) {
        double acc = 0;
        for (uint32_t s = 0; s < hc; ++s) acc += rAd(M[s * D + c] * N[s * D + c]);
        x_in[c] = rAd(acc / hc);
    }
    inj.assign(hc, 0.0);
    for (uint32_t s = 0; s < hc; ++s) {
        double v = 0;
        for (uint32_t c = 0; c < W; ++c) v += double(bf2f(h.inj[size_t(s) * W + c])) * N[c];
        inj[s] = 2.0 * rAd(sigmoid_d(rAd(rAd(v) / div)));
    }
}

struct HcScratch {
    Buf normed, d, a, u, inj_raw, x_in, inj;
};

HcScratch make_hc_scratch(uint32_t R, const HcWeights& h) {
    const uint32_t W = h.D * h.hc;
    HcScratch s{make_buf(size_t(R) * W * 2), make_buf(size_t(R) * h.rank * 2), make_buf(size_t(R) * h.rank * 2),
                make_buf(size_t(R) * W * 2), make_buf(size_t(R) * h.hc * 2), make_buf(size_t(R) * h.D * 2),
                make_buf(size_t(R) * h.hc * 2)};
    fill_sentinel(s.x_in);
    fill_sentinel(s.inj);
    return s;
}

HcReadArgs hc_args(const HcWeights& h, const HcScratch& s, const BufferView& x, uint32_t R, bool has_inj) {
    HcReadArgs a{};
    a.x = x; a.w_norm = h.b_norm.view(); a.w_down = h.b_dn.view(); a.w_up = h.b_up.view(); a.w_inj = h.b_inj.view();
    a.normed = s.normed.view(); a.d = s.d.view(); a.a = s.a.view(); a.u = s.u.view(); a.inj_raw = s.inj_raw.view();
    a.x_in = s.x_in.view(); a.inj = s.inj.view(); a.rows = R; a.d_model = h.D; a.hc_count = h.hc; a.rank = h.rank;
    a.has_inj = has_inj;
    return a;
}

void test_hc() {
    std::printf("\n== 4-stream Hyper-Connections: HcRead / HcWrite / hyper_connection_mixer (hc = 4, rank 256) ==\n");
    const uint32_t D = 2048, hc = 4, rank = 256, R = 8, W = D * hc;
    HcWeights h = make_hc(D, hc, rank);
    auto X = rand_bf16(size_t(R) * W, -2.0f, 2.0f);
    for (uint32_t r = 0; r < R; ++r)
        for (uint32_t s = 0; s < hc; ++s)
            for (uint32_t c = 0; c < D; ++c) X[size_t(r) * W + s * D + c] = f2bf(bf2f(X[size_t(r) * W + s * D + c]) * (0.5f + s));
    Buf bX = make_buf_from(X);
    HcScratch sc = make_hc_scratch(R, h), sm = make_hc_scratch(R, h);
    REQUIRE_OK(run_frame([&](CudaStream& s) {
        TRY_ST(K().hc_read(s, hc_args(h, sc, bX.view(), R, true)));
        return K().hc_read(s, hc_args(h, sm, bX.view(), R, false));
    }));
    std::vector<double> rx, ri, rx_all, ri_all, rxw, riw, rx_all_w;
    for (uint32_t r = 0; r < R; ++r) {
        hc_oracle(h, X.data() + size_t(r) * W, 4.0, rx, ri);
        rx_all.insert(rx_all.end(), rx.begin(), rx.end());
        ri_all.insert(ri_all.end(), ri.begin(), ri.end());
        hc_oracle(h, X.data() + size_t(r) * W, 1.0, rxw, riw); // wrong: missing "/ hc_count"
        rx_all_w.insert(rx_all_w.end(), rxw.begin(), rxw.end());
    }
    const uint16_t* xin = sc.x_in.as<uint16_t>();
    report(count_sentinel_u16(xin, size_t(R) * D) == 0 && count_sentinel_u16(sc.inj.as<uint16_t>(), size_t(R) * hc) == 0,
           "no surviving sentinel (x_in, inj)");
    check_tol("HcRead x_in vs FP64 oracle", bf16_to_d(xin, size_t(R) * D), rx_all, Tol{1.5e-2, 6e-3});
    check_tol("HcRead inj = 2 * sigmoid(rA(W_inj N) / 4) vs FP64", bf16_to_d(sc.inj.as<uint16_t>(), size_t(R) * hc),
              ri_all, Tol{1.5e-2, 6e-3});
    const TolResult tw = measure_tol(bf16_to_d(xin, size_t(R) * D), rx_all_w, Tol{1.5e-2, 6e-3});
    report(!tw.ok, "'/ hc_count' placement is observable (oracle without /4 rejected, rel_l2 = %.3e)", tw.rel);
    report(same_bytes(sm.x_in.as<uint16_t>(), xin, size_t(R) * D * 2),
           "hyper_connection_mixer (no inject) x_in == HcRead x_in with the same weights");

    // HcWrite: exact CPU twin (pure multiply / add with BF16 roundings).
    auto y = rand_bf16(size_t(R) * D, -1.5f, 1.5f);
    auto inj = download<uint16_t>(sc.inj, size_t(R) * hc);
    Buf by = make_buf_from(y), bXw = make_buf_from(X);
    REQUIRE_OK(run_frame([&](CudaStream& s) {
        HcWriteArgs a{bXw.view(), by.view(), sc.inj.view(), R, D, hc, 0, 0, 0};
        return K().hc_write(s, a);
    }));
    std::vector<uint16_t> twin(X);
    for (uint32_t r = 0; r < R; ++r)
        for (uint32_t s = 0; s < hc; ++s)
            for (uint32_t c = 0; c < D; ++c) {
                uint16_t& xv = twin[size_t(r) * W + s * D + c];
                const float t = rA(bf2f(y[size_t(r) * D + c]) * bf2f(inj[r * hc + s]));
                xv = f2bf(bf2f(xv) + t);
            }
    report(same_bytes(bXw.as<uint16_t>(), twin.data(), twin.size() * 2),
           "HcWrite X_s <- rA(X_s + rA(y * inj_s)) == exact CPU twin (all streams)");

    // Fused HcWrite in the GEMV (o_proj / out_proj epilogue) == unfused GEMV + qw4_hc_write.
    {
        const uint32_t Kin = 1024;
        auto wo = rand_bf16(size_t(D) * Kin, -0.05f, 0.05f);
        auto ain = rand_bf16(size_t(R) * Kin, -1.0f, 1.0f);
        Buf bwo = make_buf_from(wo), bain = make_buf_from(ain), bXf = make_buf_from(X), bXu = make_buf_from(X);
        Buf yf = make_buf(size_t(R) * D * 2), yu = make_buf(size_t(R) * D * 2);
        REQUIRE_OK(run_frame([&](CudaStream& s) {
            Bf16GemvArgs g;
            g.x = bain.view(); g.w = bwo.view(); g.y = yf.view(); g.rows = R; g.n = D; g.k = Kin;
            g.hc_fuse = true; g.hc_x = bXf.view(); g.hc_inj = sc.inj.view();
            TRY_ST(K().bf16_gemv(s, g));
            g.y = yu.view(); g.hc_fuse = false; g.hc_x = {}; g.hc_inj = {};
            TRY_ST(K().bf16_gemv(s, g));
            HcWriteArgs a{bXu.view(), yu.view(), sc.inj.view(), R, D, hc, 0, 0, 0};
            return K().hc_write(s, a);
        }));
        report(same_bytes(bXf.as<uint16_t>(), bXu.as<uint16_t>(), X.size() * 2) &&
                   same_bytes(yf.as<uint16_t>(), yu.as<uint16_t>(), size_t(R) * D * 2),
               "fused HcWrite (GEMV epilogue) == unfused GEMV + qw4_hc_write (bitwise)");
    }

    // Identical-stream init (embed repeat x4 bit copies) then HcRead.
    {
        const uint32_t V = 64;
        auto emb = rand_bf16(size_t(V) * D, -0.08f, 0.08f);
        std::vector<int> ids = {5, 63, 0, 17, 5, 42, 9, 31};
        Buf bemb = make_buf_from(emb), bids = make_buf_from(ids), bXe = make_buf(size_t(R) * W * 2);
        fill_sentinel(bXe);
        HcScratch se = make_hc_scratch(R, h);
        REQUIRE_OK(run_frame([&](CudaStream& s) {
            EmbedArgs e{bids.view(), bemb.view(), bXe.view(), R, D, hc, V, 0};
            TRY_ST(K().embed_hc_init(s, e));
            return K().hc_read(s, hc_args(h, se, bXe.view(), R, true));
        }));
        bool copies = true;
        for (uint32_t r = 0; r < R; ++r)
            for (uint32_t s = 0; s < hc; ++s)
                copies = copies && same_bytes(bXe.as<uint16_t>() + size_t(r) * W + s * D, emb.data() + size_t(ids[r]) * D,
                                              size_t(D) * 2);
        report(copies, "embed_hc_init: X[t, s, :] = embed[id_t] bit copies for all 4 streams");
        std::vector<double> ex;
        for (uint32_t r = 0; r < R; ++r) {
            hc_oracle(h, bXe.as<uint16_t>() + size_t(r) * W, 4.0, rx, ri);
            ex.insert(ex.end(), rx.begin(), rx.end());
        }
        check_tol("HcRead on identical-stream init vs FP64", bf16_to_d(se.x_in.as<uint16_t>(), size_t(R) * D), ex,
                  Tol{1.5e-2, 6e-3});
    }

    // Rows-exact HcRead.
    size_t bad = 0;
    for (uint32_t r = 0; r < R; ++r) {
        HcScratch s1 = make_hc_scratch(1, h);
        REQUIRE_OK(run_frame([&](CudaStream& s) {
            return K().hc_read(s, hc_args(h, s1, bX.at(uint64_t(r) * W * 2, uint64_t(W) * 2), 1, true));
        }));
        bad += !same_bytes(s1.x_in.as<uint16_t>(), xin + size_t(r) * D, size_t(D) * 2) ||
               !same_bytes(s1.inj.as<uint16_t>(), sc.inj.as<uint16_t>() + r * hc, hc * 2);
    }
    report(bad == 0, "HcRead rows-exact (x_in, inj of R=8 == 1-row calls; %zu bad rows)", bad);
}

// HF partial interleaved mRoPE-64 oracle (FP32 theta, BF16 cos/sin, HF rounding chain).
uint16_t rope_axis(uint32_t i, uint32_t sec_h, uint32_t sec_w) {
    if (i % 3 == 1 && i < 3 * sec_h) return 1;
    if (i % 3 == 2 && i < 3 * sec_w) return 2;
    return 0;
}

// CPU part of test_rope (runs before the device probe).
void test_rope_cpu() {
    std::printf("\n== qw4_rope64 [CPU part]: FP32 inv_freq table ==\n");
    auto inv = host_inv_freq();
    // inv_freq sanity: slot 0 = 1, slot 31 = 1e7^(-62/64).
    report(inv[0] == 1.0f && std::fabs(double(inv[31]) - std::pow(1e7, -62.0 / 64.0)) < 1e-12,
           "inv_freq[i] = 1 / 1e7^(2i/64) in FP32 (inv[0] = %g, inv[31] = %.6e)", double(inv[0]), double(inv[31]));
}

void test_rope() {
    std::printf("\n== qw4_rope64: partial interleaved mRoPE-64 ([11,11,10], theta = 1e7, 192-dim passthrough) ==\n");
    const uint32_t R = 8, H = 16, Dh = 256;
    auto inv = host_inv_freq();
    // (inv_freq sanity check: see test_rope_cpu, run before the device probe.)
    const int pT[R] = {0, 65536, 1048575, 7, 123456, 999, 2, 524288};
    for (int pass = 0; pass < 2; ++pass) {
        const bool distinct_axes = pass == 1;
        std::vector<int> pos(3 * R);
        for (uint32_t r = 0; r < R; ++r) {
            pos[r] = pT[r];
            pos[R + r] = distinct_axes ? pT[r] + 3 * int(r) + 1 : pT[r];
            pos[2 * R + r] = distinct_axes ? pT[r] + 5 * int(r) + 2 : pT[r];
        }
        auto x = rand_bf16(size_t(R) * H * Dh, -2.0f, 2.0f);
        Buf bx = make_buf_from(x), bp = make_buf_from(pos), bi = make_buf_from(inv), by = make_buf(x.size() * 2);
        Buf bin = make_buf_from(x);
        fill_sentinel(by);
        REQUIRE_OK(run_frame([&](CudaStream& s) {
            RopeArgs a{};
            a.x = bx.view(); a.positions = bp.view(); a.inv_freq = bi.view(); a.y = by.view(); a.rows = R; a.heads = H;
            a.head_dim = Dh;
            TRY_ST(K().rope64(s, a));
            a.x = bin.view(); a.y = bin.view(); // in place
            return K().rope64(s, a);
        }));
        std::vector<uint16_t> twin(x), contiguous(x);
        std::vector<double> ref(x.size());
        for (uint32_t r = 0; r < R; ++r)
            for (uint32_t h = 0; h < H; ++h) {
                const size_t b = (size_t(r) * H + h) * Dh;
                for (uint32_t d = 0; d < Dh; ++d) ref[b + d] = bf2f(x[b + d]);
                for (uint32_t i = 0; i < 32; ++i) {
                    for (int variant = 0; variant < 2; ++variant) {
                        const uint32_t ax = variant == 0 ? rope_axis(i, 11, 10) : (i < 11 ? 0u : (i < 22 ? 1u : 2u));
                        const float th = float(pos[ax * R + r]) * inv[i];
                        const float c = rA(float(std::cos(double(th)))), sn = rA(float(std::sin(double(th))));
                        const float x1 = bf2f(x[b + i]), x2 = bf2f(x[b + i + 32]);
                        const uint16_t y1 = f2bf(rA(x1 * c) + rA(-x2 * sn)), y2 = f2bf(rA(x2 * c) + rA(x1 * sn));
                        auto& dst = variant == 0 ? twin : contiguous;
                        dst[b + i] = y1;
                        dst[b + i + 32] = y2;
                        if (variant == 0) {
                            const double cd = rAd(std::cos(double(th))), sd = rAd(std::sin(double(th)));
                            ref[b + i] = rAd(rAd(x1 * cd) + rAd(-double(x2) * sd));
                            ref[b + i + 32] = rAd(rAd(x2 * cd) + rAd(double(x1) * sd));
                        }
                    }
                }
            }
        const uint16_t* y = by.as<uint16_t>();
        char nm[160];
        std::snprintf(nm, sizeof nm, "rope64 (%s) vs FP64 (FP32 theta, BF16 cos/sin)",
                      distinct_axes ? "distinct T/H/W" : "text: T = H = W");
        check_tol(nm, bf16_to_d(y, ref.size()), ref, Tol{1.5e-2, 6e-3});
        std::snprintf(nm, sizeof nm, "rope64 (%s) == HF rounding twin", distinct_axes ? "distinct T/H/W" : "T = H = W");
        check_twin(nm, y, twin.data(), x.size(), 1, 0.99);
        bool pass_ok = true;
        for (uint32_t r = 0; r < R; ++r)
            for (uint32_t h = 0; h < H; ++h) {
                const size_t b = (size_t(r) * H + h) * Dh;
                pass_ok = pass_ok && same_bytes(y + b + 64, x.data() + b + 64, (Dh - 64) * 2);
            }
        report(pass_ok, "dims 64..255 pass through bit-exactly");
        report(same_bytes(bin.as<uint16_t>(), y, x.size() * 2), "in-place == out-of-place");
        if (distinct_axes) {
            const BitCmp cc = cmp_bf16(y, contiguous.data(), x.size());
            report(cc.mism > 0, "interleaved section map (T = 0,3,..; H = 1,4,..,31; W = 2,5,..,29) != contiguous "
                                "[11,11,10] (%zu elements differ)", cc.mism);
        }
    }
}

// =========================================================================================================
// 4. Gated DeltaNet
// =========================================================================================================
constexpr uint32_t kHk = 16, kHv = 32, kDk = 128;
constexpr uint32_t kConvDim = 2 * kHk * kDk + kHv * kDk; // 8192

void test_gdn_conv() {
    std::printf("\n== qw4_gdn_conv: causal conv K = 4 + SiLU, ring state, commit truncation ==\n");
    const uint32_t C = kConvDim, R = 8, TR = gdn_tape_row_bytes(kHk, kHv), MO = gdn_tape_mixed_off(kHk, kHv);
    auto mixed = rand_bf16(size_t(R) * C, -2.0f, 2.0f);
    auto w = rand_bf16(size_t(C) * 4, -0.6f, 0.6f);
    auto st0 = rand_bf16(size_t(3) * C, -2.0f, 2.0f);
    std::vector<uint16_t> zero(size_t(3) * C, 0);
    Buf bm = make_buf_from(mixed), bw = make_buf_from(w);
    for (int init = 0; init < 2; ++init) {
        const std::vector<uint16_t>& s_init = init == 0 ? zero : st0;
        Buf bs = make_buf_from(s_init), bso = make_buf(size_t(3) * C * 2), by = make_buf(size_t(R) * C * 2);
        Buf tape = make_buf(size_t(R - 1) * TR);
        fill_sentinel(by);
        fill_sentinel(bso);
        REQUIRE_OK(run_frame([&](CudaStream& s) {
            GdnConvArgs a{bm.view(), bs.view(), bw.view(), by.view(), bso.view(), tape.view(), R, C, 0, 0, true, TR, MO};
            return K().gdn_conv(s, a);
        }));
        std::vector<double> ref(size_t(R) * C);
        for (uint32_t r = 0; r < R; ++r)
            for (uint32_t ch = 0; ch < C; ++ch) {
                double acc = 0;
                for (int j = 0; j < 4; ++j) {
                    const int src = int(r) - 3 + j;
                    const double v = src >= 0 ? bf2f(mixed[size_t(src) * C + ch]) : bf2f(s_init[size_t(3 + src) * C + ch]);
                    acc += double(bf2f(w[size_t(ch) * 4 + size_t(j)])) * v;
                }
                ref[size_t(r) * C + ch] = rAd(silu_d(rAd(acc)));
            }
        const char* nm = init == 0 ? "conv from sequence start (pos < 3 zero pad)" : "conv with carried state";
        char buf[200];
        std::snprintf(buf, sizeof buf, "%s vs FP64", nm);
        check_tol(buf, bf16_to_d(by.as<uint16_t>(), ref.size()), ref, Tol{1.5e-2, 6e-3});
        report(same_bytes(bso.as<uint16_t>(), mixed.data() + size_t(R - 3) * C, size_t(3) * C * 2),
               "%s: state_out == last 3 pre-conv rows", nm);
        bool tape_ok = true;
        for (uint32_t r = 0; r + 1 < R; ++r)
            tape_ok = tape_ok && same_bytes(tape.as<uint8_t>() + size_t(r) * TR + MO, mixed.data() + size_t(r) * C, C * 2);
        report(tape_ok, "%s: tape.mixed_qkv rows 0..R-2 recorded bit-exactly", nm);

        // Sequential 1-row steps (ping-pong state) -- the rows-exact reference.
        std::vector<std::vector<uint16_t>> ys(R), states(R + 1);
        states[0] = s_init;
        Buf pa = make_buf_from(s_init), pb = make_buf(size_t(3) * C * 2);
        for (uint32_t r = 0; r < R; ++r) {
            Buf y1 = make_buf(size_t(C) * 2);
            const Buf& st_in = (r % 2 == 0) ? pa : pb;
            const Buf& sout = (r % 2 == 0) ? pb : pa;
            REQUIRE_OK(run_frame([&](CudaStream& s) {
                GdnConvArgs a{bm.at(uint64_t(r) * C * 2, uint64_t(C) * 2), st_in.view(), bw.view(), y1.view(), sout.view(),
                              {}, 1, C, 0, 0, false, 0, 0};
                return K().gdn_conv(s, a);
            }));
            ys[r] = download<uint16_t>(y1, C);
            states[r + 1] = download<uint16_t>(sout, size_t(3) * C);
        }
        size_t bad = 0;
        for (uint32_t RR = 1; RR <= R; ++RR) {
            Buf yr = make_buf(size_t(RR) * C * 2), so = make_buf(size_t(3) * C * 2);
            REQUIRE_OK(run_frame([&](CudaStream& s) {
                GdnConvArgs a{bm.view(), bs.view(), bw.view(), yr.view(), so.view(), {}, RR, C, 0, 0, false, 0, 0};
                return K().gdn_conv(s, a);
            }));
            for (uint32_t r = 0; r < RR; ++r) bad += !same_bytes(yr.as<uint16_t>() + size_t(r) * C, ys[r].data(), C * 2);
            bad += !same_bytes(so.as<uint16_t>(), states[RR].data(), size_t(3) * C * 2);
        }
        report(bad == 0, "%s: rows-exact R=1..8 == sequential 1-row steps (outputs + ring state; %zu diffs)", nm, bad);
        // Commit truncation: accepted a < R -> ring_commit(state, tape.mixed, a); a = R -> verify state_out (flip).
        size_t cbad = 0;
        for (uint32_t acc = 1; acc < R; ++acc) {
            Buf nsb = make_buf(size_t(3) * C * 2);
            fill_sentinel(nsb);
            REQUIRE_OK(run_frame([&](CudaStream& s) {
                RingCommitArgs a{bs.view(), tape.view(), nsb.view(), 3, C, acc, TR, MO};
                return K().ring_commit(s, a);
            }));
            cbad += !same_bytes(nsb.as<uint16_t>(), states[acc].data(), size_t(3) * C * 2);
        }
        cbad += !same_bytes(bso.as<uint16_t>(), states[R].data(), size_t(3) * C * 2);
        report(cbad == 0, "%s: commit(accepted = 1..8) ring == sequential ring after `accepted` steps (%zu diffs)", nm,
               cbad);
    }
}

void test_gdn_gates() {
    std::printf("\n== qw4_gdn_gates: beta = rA(sigmoid(b)), g = -exp(A_log) softplus(a + dt_bias) ==\n");
    const uint32_t R = 8, Hv = kHv;
    auto a = rand_bf16(size_t(R) * Hv, -8.0f, 8.0f);
    auto b = rand_bf16(size_t(R) * Hv, -8.0f, 8.0f);
    auto alog = rand_bf16(Hv, -4.25f, 4.88f);
    auto dtb = rand_bf16(Hv, -1.0f, 1.0f);
    alog[0] = f2bf(4.875f);
    alog[1] = f2bf(-4.25f);
    a[0] = f2bf(25.0f);  // u > 20: softplus(u) = u
    a[1] = f2bf(19.5f);  // just below the threshold
    a[2] = f2bf(-60.0f); // softplus underflow region (log1p accuracy)
    dtb[0] = f2bf(0.0f);
    dtb[2] = f2bf(0.0f);
    Buf ba = make_buf_from(a), bb = make_buf_from(b), bl = make_buf_from(alog), bd = make_buf_from(dtb);
    Buf bbeta = make_buf(size_t(R) * Hv * 4), bg = make_buf(size_t(R) * Hv * 4);
    fill_sentinel(bbeta);
    fill_sentinel(bg);
    REQUIRE_OK(run_frame([&](CudaStream& s) {
        GdnGatesArgs g{ba.view(), bb.view(), bl.view(), bd.view(), bbeta.view(), bg.view(), R, Hv, 0, 0};
        return K().gdn_gates(s, g);
    }));
    std::vector<double> rb, rg, gb, gg;
    size_t beta_bf16 = 0;
    for (uint32_t r = 0; r < R; ++r)
        for (uint32_t j = 0; j < Hv; ++j) {
            const size_t i = size_t(r) * Hv + j;
            rb.push_back(rAd(sigmoid_d(bf2f(b[i]))));
            const double u = double(bf2f(a[i])) + bf2f(dtb[j]);
            const double sp = u > 20.0 ? u : std::log1p(std::exp(u));
            rg.push_back(-std::exp(double(bf2f(alog[j]))) * sp);
            gb.push_back(bbeta.as<float>()[i]);
            gg.push_back(bg.as<float>()[i]);
            beta_bf16 += f2bf(bbeta.as<float>()[i]) == f2bf(float(gb.back())) && rA(float(gb.back())) == float(gb.back());
        }
    report(beta_bf16 == rb.size(), "beta values are BF16-representable (rA applied; %zu/%zu)", beta_bf16, rb.size());
    check_tol("beta vs FP64 rA(sigmoid(b))", gb, rb, Tol{4e-3, 4e-3});
    check_tol("g vs FP64 (A_log extremes, softplus threshold 20, log1p tail)", gg, rg, Tol{1e-5, 1e-6});
    report(gg[0] == double(-std::exp(4.875f) * 25.0f) || std::fabs(gg[0] - rg[0]) <= 1e-5 * std::fabs(rg[0]),
           "u = 25 > 20 takes the linear branch (g = %.6f, ref %.6f)", gg[0], rg[0]);
    report(gg[2] < 0.0 && std::fabs(gg[2] - rg[2]) <= 1e-5 * std::fabs(rg[2]), "softplus(-60) tail accurate (g = %.6e)",
           gg[2]);
}

// FP64 recurrent oracle (contract 4.3-4.4); state [Hv][128][128], qkv rows BF16.
void gdn_oracle(const uint16_t* qkv, uint32_t stride, const float* beta, const float* g, uint32_t T, uint32_t hv,
                uint32_t hk, std::vector<double>& S, std::vector<double>* out, bool interleave = true) {
    const uint32_t D = kDk;
    for (uint32_t t = 0; t < T; ++t) {
        const uint16_t* row = qkv + size_t(t) * stride;
        for (uint32_t j = 0; j < hv; ++j) {
            const uint32_t h = interleave ? j / (hv / hk) : j % hk;
            double q[128] = {}, k[128] = {}, v[128] = {}, qs = 0, ks = 0;
            for (uint32_t d = 0; d < D; ++d) {
                q[d] = bf2f(row[h * D + d]);
                k[d] = bf2f(row[hk * D + h * D + d]);
                v[d] = bf2f(row[2 * hk * D + j * D + d]);
                qs += q[d] * q[d];
                ks += k[d] * k[d];
            }
            const double qr = 1.0 / std::sqrt(qs + 1e-6) / std::sqrt(128.0), kr = 1.0 / std::sqrt(ks + 1e-6);
            for (uint32_t d = 0; d < D; ++d) {
                q[d] *= qr;
                k[d] *= kr;
            }
            double* Sj = S.data() + size_t(j) * D * D;
            const double dec = std::exp(double(g[size_t(t) * hv + j])), bt = beta[size_t(t) * hv + j];
            for (size_t i = 0; i < size_t(D) * D; ++i) Sj[i] *= dec;
            for (uint32_t c = 0; c < D; ++c) {
                double kv = 0;
                for (uint32_t r = 0; r < D; ++r) kv += Sj[size_t(r) * D + c] * k[r];
                const double delta = (v[c] - kv) * bt;
                for (uint32_t r = 0; r < D; ++r) Sj[size_t(r) * D + c] += k[r] * delta;
            }
            if (out != nullptr)
                for (uint32_t c = 0; c < D; ++c) {
                    double o = 0;
                    for (uint32_t r = 0; r < D; ++r) o += Sj[size_t(r) * D + c] * q[r];
                    out->push_back(o);
                }
        }
    }
}

// Random post-conv qkv + gates for GDN tests.
struct GdnInputs {
    std::vector<uint16_t> qkv;
    std::vector<float> beta, g;
};

GdnInputs make_gdn_inputs(uint32_t T, uint32_t hv, uint32_t hk, bool with_wipe) {
    GdnInputs in;
    const uint32_t width = 2 * hk * kDk + hv * kDk;
    in.qkv = rand_bf16(size_t(T) * width, -1.0f, 1.0f);
    in.beta.resize(size_t(T) * hv);
    in.g.resize(size_t(T) * hv);
    for (size_t i = 0; i < in.beta.size(); ++i) {
        in.beta[i] = rA(urand(0.05f, 0.95f));
        in.g[i] = -std::exp(urand(-6.0f, 0.0f));
    }
    if (with_wipe)
        for (uint32_t t = 0; t < T; t += 3) in.g[size_t(t) * hv + 1] = -40.0f; // g << 0: state wiped (no clamping)
    return in;
}

// CPU part of test_gdn_recurrent_replay (runs before the device probe).
void test_gdn_recurrent_replay_cpu() {
    std::printf("\n== qw4_gdn_recurrent / qw4_gdn_replay [CPU part]: replay-tape row size ==\n");
    const uint32_t TR = gdn_tape_row_bytes(kHk, kHv);
    report(TR == 28928, "tape row = %u B/row/layer (contract: 28,928)", TR);
}

void test_gdn_recurrent_replay() {
    std::printf("\n== qw4_gdn_recurrent / qw4_gdn_replay: FP32 state, R = 1..8 rows-exact, commit-by-replay ==\n");
    const uint32_t R = 8, Hv = kHv, Hk = kHk, Wd = kConvDim, TR = gdn_tape_row_bytes(Hk, Hv);
    // (tape row size check: see test_gdn_recurrent_replay_cpu, run before the device probe.)
    GdnInputs in = make_gdn_inputs(R, Hv, Hk, true);
    const size_t SN = size_t(Hv) * kDk * kDk;
    std::vector<float> S0(SN);
    for (auto& v : S0) v = urand(-0.1f, 0.1f);
    Buf bq = make_buf_from(in.qkv), bb = make_buf_from(in.beta), bg = make_buf_from(in.g), bs0 = make_buf_from(S0);
    Buf bs8 = make_buf(SN * 4), bo8 = make_buf(size_t(R) * Hv * kDk * 2), tape = make_buf(size_t(R - 1) * TR);
    fill_sentinel(bs8);
    fill_sentinel(bo8);
    REQUIRE_OK(run_frame([&](CudaStream& s) {
        GdnRecurrentArgs a{bq.view(), bb.view(), bg.view(), bs0.view(), bs8.view(), bo8.view(), tape.view(), R, Hv, Hk,
                           0, true, true, TR};
        return K().gdn_recurrent(s, a);
    }));
    std::vector<double> S(S0.begin(), S0.end()), out;
    gdn_oracle(in.qkv.data(), Wd, in.beta.data(), in.g.data(), R, Hv, Hk, S, &out);
    report(count_sentinel_u16(bo8.as<uint16_t>(), out.size()) == 0 && count_sentinel_u32(bs8.as<uint32_t>(), SN) == 0,
           "no surviving sentinel (out, state)");
    check_tol("recurrent out vs FP64 (repeat_interleave heads, l2norm eps inside rsqrt)",
              bf16_to_d(bo8.as<uint16_t>(), out.size()), out, Tol{1.5e-2, 6e-3});
    check_tol("recurrent FP32 state vs FP64", f32_to_d(bs8.as<float>(), SN), S, Tol{1e-4, 1e-5});
    {
        std::vector<double> S2(S0.begin(), S0.end()), out2;
        gdn_oracle(in.qkv.data(), Wd, in.beta.data(), in.g.data(), R, Hv, Hk, S2, &out2, false);
        const TolResult tw = measure_tol(bf16_to_d(bo8.as<uint16_t>(), out.size()), out2, Tol{1.5e-2, 6e-3});
        report(!tw.ok, "head map is repeat_interleave (j / 2), not j %% 16 (wrong-map oracle rel_l2 = %.3e)", tw.rel);
    }
    // Tape contents.
    bool tape_ok = true;
    for (uint32_t r = 0; r + 1 < R; ++r) {
        const uint8_t* tr = tape.as<uint8_t>() + size_t(r) * TR;
        const uint16_t* row = in.qkv.data() + size_t(r) * Wd;
        tape_ok = tape_ok && same_bytes(tr, row + Hk * kDk, Hk * kDk * 2) &&
                  same_bytes(tr + Hk * kDk * 2, row + 2 * Hk * kDk, Hv * kDk * 2) &&
                  same_bytes(tr + (Hk + Hv) * kDk * 2, in.g.data() + size_t(r) * Hv, Hv * 4) &&
                  same_bytes(tr + (Hk + Hv) * kDk * 2 + Hv * 4, in.beta.data() + size_t(r) * Hv, Hv * 4);
    }
    report(tape_ok, "tape rows 0..R-2 hold (k, v, g, beta) bit-exactly");

    // Sequential 1-row decode steps (state carried) -> S^(r), outputs.
    std::vector<std::vector<float>> Ss(R + 1);
    std::vector<std::vector<uint16_t>> os(R);
    Ss[0] = S0;
    Buf sa = make_buf_from(S0), sb = make_buf(SN * 4);
    for (uint32_t r = 0; r < R; ++r) {
        Buf o1 = make_buf(size_t(Hv) * kDk * 2);
        const Buf& si = (r % 2 == 0) ? sa : sb;
        const Buf& so = (r % 2 == 0) ? sb : sa;
        REQUIRE_OK(run_frame([&](CudaStream& s) {
            GdnRecurrentArgs a{bq.at(uint64_t(r) * Wd * 2, uint64_t(Wd) * 2), bb.at(uint64_t(r) * Hv * 4, Hv * 4),
                               bg.at(uint64_t(r) * Hv * 4, Hv * 4), si.view(), so.view(), o1.view(), {}, 1, Hv, Hk, 0,
                               true, false, 0};
            return K().gdn_recurrent(s, a);
        }));
        os[r] = download<uint16_t>(o1, size_t(Hv) * kDk);
        Ss[r + 1] = download<float>(so, SN);
    }
    size_t bad = 0;
    for (uint32_t RR = 1; RR <= R; ++RR) {
        Buf so = make_buf(SN * 4), oo = make_buf(size_t(RR) * Hv * kDk * 2);
        REQUIRE_OK(run_frame([&](CudaStream& s) {
            GdnRecurrentArgs a{bq.view(), bb.view(), bg.view(), bs0.view(), so.view(), oo.view(), {}, RR, Hv, Hk, 0,
                               true, false, 0};
            return K().gdn_recurrent(s, a);
        }));
        for (uint32_t r = 0; r < RR; ++r)
            bad += !same_bytes(oo.as<uint16_t>() + size_t(r) * Hv * kDk, os[r].data(), size_t(Hv) * kDk * 2);
        bad += !same_bytes(so.as<float>(), Ss[RR].data(), SN * 4);
    }
    report(bad == 0, "rows-exact R=1..8: outputs + state == R sequential 1-row steps (0 ULP; %zu diffs)", bad);
    // Commit-by-replay.
    size_t rbad = 0;
    for (uint32_t j = 0; j + 1 < R; ++j) {
        Buf so = make_buf(SN * 4);
        fill_sentinel(so);
        REQUIRE_OK(run_frame([&](CudaStream& s) {
            GdnReplayArgs a{tape.view(), bs0.view(), so.view(), j + 1, Hv, Hk, TR};
            return K().gdn_replay(s, a);
        }));
        rbad += !same_bytes(so.as<float>(), Ss[j + 1].data(), SN * 4);
    }
    report(rbad == 0, "commit-by-replay: S^(j) for j = 0..R-2 == j+1 sequential decode steps (bitwise; %zu diffs)", rbad);
    report(same_bytes(bs8.as<float>(), Ss[R].data(), SN * 4), "all-accepted flip: verify working state == S^(R-1)");
}

void test_gdn_chunk() {
    std::printf("\n== qw4_gdn_chunk_scan: C = 64 WY/UT prefill, resume_grid_bitwise ==\n");
    const uint32_t Hv = 4, Hk = 2, Wd = 2 * Hk * kDk + Hv * kDk;
    const size_t SN = size_t(Hv) * kDk * kDk;
    for (uint32_t T : {1u, 63u, 64u, 65u, 4096u}) {
        GdnInputs in = make_gdn_inputs(T, Hv, Hk, T >= 64);
        std::vector<float> S0(SN);
        for (auto& v : S0) v = (T == 4096) ? 0.0f : urand(-0.1f, 0.1f);
        Buf bq = make_buf_from(in.qkv), bb = make_buf_from(in.beta), bg = make_buf_from(in.g), bs = make_buf_from(S0);
        Buf work = make_buf(gdn_chunk_work_bytes(T, Hv)), so = make_buf(SN * 4), bo = make_buf(size_t(T) * Hv * kDk * 2);
        fill_sentinel(so);
        fill_sentinel(bo);
        REQUIRE_OK(run_frame([&](CudaStream& s) {
            GdnChunkArgs a{bq.view(), bb.view(), bg.view(), work.view(), bs.view(), so.view(), bo.view(), T, Hv, Hk, 0};
            return K().gdn_chunk(s, a);
        }));
        std::vector<double> S(S0.begin(), S0.end()), out;
        gdn_oracle(in.qkv.data(), Wd, in.beta.data(), in.g.data(), T, Hv, Hk, S, &out);
        char nm[160];
        report(count_sentinel_u16(bo.as<uint16_t>(), out.size()) == 0, "T=%u: no surviving sentinel", T);
        std::snprintf(nm, sizeof nm, "T=%u chunked out vs FP64 recurrent oracle", T);
        check_tol(nm, bf16_to_d(bo.as<uint16_t>(), out.size()), out, Tol{2e-2, 8e-3});
        std::snprintf(nm, sizeof nm, "T=%u chunked FP32 state vs FP64 recurrent oracle", T);
        check_tol(nm, f32_to_d(so.as<float>(), SN), S, Tol{5e-4, 1e-4});
    }

    // resume_grid_bitwise: conv + gates + chunk, cold 192 == 64 + resumed 128 (and cold 128 == 64 + 64).
    {
        const uint32_t T = 192;
        auto mixed = rand_bf16(size_t(T) * Wd, -1.5f, 1.5f);
        auto cw = rand_bf16(size_t(Wd) * 4, -0.6f, 0.6f);
        auto av = rand_bf16(size_t(T) * Hv, -3.0f, 3.0f), bv = rand_bf16(size_t(T) * Hv, -3.0f, 3.0f);
        auto alog = rand_bf16(Hv, -2.0f, 1.0f), dtb = rand_bf16(Hv, -1.0f, 1.0f);
        std::vector<float> S0(SN);
        for (auto& v : S0) v = urand(-0.1f, 0.1f);
        std::vector<uint16_t> zc(size_t(3) * Wd, 0);
        Buf bm = make_buf_from(mixed), bcw = make_buf_from(cw), ba = make_buf_from(av), bb = make_buf_from(bv);
        Buf bal = make_buf_from(alog), bdt = make_buf_from(dtb), bs0 = make_buf_from(S0), bz = make_buf_from(zc);
        // Run [t0, t0 + n) from (conv_state_in, S_in): returns out rows, final state, final conv state.
        auto run_seg = [&](uint32_t t0, uint32_t n, const BufferView& cin, const BufferView& st_in, Buf& cout, Buf& sout,
                           Buf& out) -> Status {
            Buf qkv = make_buf(size_t(n) * Wd * 2), beta = make_buf(size_t(n) * Hv * 4), g = make_buf(size_t(n) * Hv * 4);
            Buf work = make_buf(gdn_chunk_work_bytes(n, Hv));
            return run_frame([&](CudaStream& s) {
                GdnConvArgs c{bm.at(uint64_t(t0) * Wd * 2, uint64_t(n) * Wd * 2), cin, bcw.view(), qkv.view(), cout.view(),
                              {}, n, Wd, 0, 0, false, 0, 0};
                TRY_ST(K().gdn_conv(s, c));
                GdnGatesArgs gg{ba.at(uint64_t(t0) * Hv * 2, uint64_t(n) * Hv * 2), bb.at(uint64_t(t0) * Hv * 2, uint64_t(n) * Hv * 2),
                                bal.view(), bdt.view(), beta.view(), g.view(), n, Hv, 0, 0};
                TRY_ST(K().gdn_gates(s, gg));
                GdnChunkArgs ch{qkv.view(), beta.view(), g.view(), work.view(), st_in, sout.view(), out.view(), n, Hv, Hk, 0};
                return K().gdn_chunk(s, ch);
            });
        };
        Buf c_cold = make_buf(size_t(3) * Wd * 2), s_cold = make_buf(SN * 4), o_cold = make_buf(size_t(T) * Hv * kDk * 2);
        REQUIRE_OK(run_seg(0, T, bz.view(), bs0.view(), c_cold, s_cold, o_cold));
        Buf c1 = make_buf(size_t(3) * Wd * 2), s1 = make_buf(SN * 4), o1 = make_buf(size_t(64) * Hv * kDk * 2);
        REQUIRE_OK(run_seg(0, 64, bz.view(), bs0.view(), c1, s1, o1));
        Buf c2 = make_buf(size_t(3) * Wd * 2), s2 = make_buf(SN * 4), o2 = make_buf(size_t(128) * Hv * kDk * 2);
        REQUIRE_OK(run_seg(64, 128, c1.view(), s1.view(), c2, s2, o2));
        const size_t ob = size_t(Hv) * kDk * 2;
        const bool ok192 = same_bytes(o_cold.as<uint8_t>(), o1.as<uint8_t>(), 64 * ob) &&
                           same_bytes(o_cold.as<uint8_t>() + 64 * ob, o2.as<uint8_t>(), 128 * ob) &&
                           same_bytes(s_cold.as<float>(), s2.as<float>(), SN * 4) &&
                           same_bytes(c_cold.as<uint16_t>(), c2.as<uint16_t>(), size_t(3) * Wd * 2);
        report(ok192, "resume_grid_bitwise: cold 192 == 64 + resumed 128 (outputs, FP32 state, conv state: 0-bit diff)");
        Buf c3 = make_buf(size_t(3) * Wd * 2), s3 = make_buf(SN * 4), o3 = make_buf(size_t(64) * Hv * kDk * 2);
        REQUIRE_OK(run_seg(64, 64, c1.view(), s1.view(), c3, s3, o3));
        Buf c4 = make_buf(size_t(3) * Wd * 2), s4 = make_buf(SN * 4), o4 = make_buf(size_t(128) * Hv * kDk * 2);
        REQUIRE_OK(run_seg(0, 128, bz.view(), bs0.view(), c4, s4, o4));
        const bool ok128 = same_bytes(o4.as<uint8_t>(), o1.as<uint8_t>(), 64 * ob) &&
                           same_bytes(o4.as<uint8_t>() + 64 * ob, o3.as<uint8_t>(), 64 * ob) &&
                           same_bytes(s4.as<float>(), s3.as<float>(), SN * 4);
        report(ok128, "resume_grid_bitwise: cold 128 == 64 + resumed 64 (0-bit diff)");

        // Prefill -> decode continuation: recurrent step at t = 192 from the chunked state vs FP64.
        auto extra = make_gdn_inputs(1, Hv, Hk, false);
        Buf eq = make_buf_from(extra.qkv), eb = make_buf_from(extra.beta), eg = make_buf_from(extra.g);
        Buf so = make_buf(SN * 4), oo = make_buf(size_t(Hv) * kDk * 2);
        REQUIRE_OK(run_frame([&](CudaStream& s) {
            GdnRecurrentArgs a{eq.view(), eb.view(), eg.view(), s_cold.view(), so.view(), oo.view(), {}, 1, Hv, Hk, 0,
                               true, false, 0};
            return K().gdn_recurrent(s, a);
        }));
        // FP64 oracle over the same post-conv inputs: recompute them with the GPU conv/gates (deterministic).
        Buf qa = make_buf(size_t(T) * Wd * 2), ba2 = make_buf(size_t(T) * Hv * 4), ga2 = make_buf(size_t(T) * Hv * 4);
        Buf cs = make_buf(size_t(3) * Wd * 2);
        REQUIRE_OK(run_frame([&](CudaStream& s) {
            GdnConvArgs c{bm.view(), bz.view(), bcw.view(), qa.view(), cs.view(), {}, T, Wd, 0, 0, false, 0, 0};
            TRY_ST(K().gdn_conv(s, c));
            GdnGatesArgs gg{ba.view(), bb.view(), bal.view(), bdt.view(), ba2.view(), ga2.view(), T, Hv, 0, 0};
            return K().gdn_gates(s, gg);
        }));
        std::vector<double> S(S0.begin(), S0.end()), o_ref;
        gdn_oracle(qa.as<uint16_t>(), Wd, ba2.as<float>(), ga2.as<float>(), T, Hv, Hk, S, nullptr);
        gdn_oracle(extra.qkv.data(), Wd, extra.beta.data(), extra.g.data(), 1, Hv, Hk, S, &o_ref);
        check_tol("prefill (chunked 192) -> decode step continuation vs FP64", bf16_to_d(oo.as<uint16_t>(), o_ref.size()),
                  o_ref, Tol{2e-2, 8e-3});
        check_tol("continuation state vs FP64", f32_to_d(so.as<float>(), SN), S, Tol{5e-4, 1e-4});
    }
}

// =========================================================================================================
// 5. QSA indexer + attention
// =========================================================================================================
constexpr uint32_t kQd = 128;

// Contract 6.4 compressed key oracle (CPU twin of the BF16 pipeline; RoPE cos/sin via libm).
std::vector<uint16_t> qsa_key_twin(const uint16_t* k4[4], const std::vector<uint16_t>& wn, uint32_t pos,
                                   const std::vector<float>& inv, bool norm_before_mean = false) {
    float kb[kQd] = {};
    if (!norm_before_mean) {
        for (uint32_t d = 0; d < kQd; ++d) {
            float s = 0.0f;
            for (int i = 0; i < 4; ++i) s = s + bf2f(k4[i][d]);
            kb[d] = rA(s * 0.25f);
        }
    } else {
        float acc[kQd] = {};
        for (int i = 0; i < 4; ++i) {
            double ss = 0;
            for (uint32_t d = 0; d < kQd; ++d) ss += double(bf2f(k4[i][d])) * bf2f(k4[i][d]);
            const float rs = float(1.0 / std::sqrt(ss / kQd + 1e-6));
            for (uint32_t d = 0; d < kQd; ++d) acc[d] += rA((bf2f(k4[i][d]) * rs) * (1.0f + bf2f(wn[d])));
        }
        for (uint32_t d = 0; d < kQd; ++d) kb[d] = rA(acc[d] * 0.25f);
    }
    float kn[kQd] = {};
    if (!norm_before_mean) {
        float part[128] = {};
        for (uint32_t d = 0; d < kQd; ++d) part[d] = kb[d] * kb[d];
        const float tot = ((tree32(part) + tree32(part + 32)) + tree32(part + 64)) + tree32(part + 96);
        const float rs = float(1.0 / std::sqrt(double(tot / 128.0f + 1e-6f)));
        for (uint32_t d = 0; d < kQd; ++d) kn[d] = rA((kb[d] * rs) * (1.0f + bf2f(wn[d])));
    } else {
        std::memcpy(kn, kb, sizeof kn);
    }
    std::vector<uint16_t> out(kQd);
    for (uint32_t i = 0; i < 32; ++i) {
        const float th = float(pos) * inv[i];
        const float c = rA(float(std::cos(double(th)))), s = rA(float(std::sin(double(th))));
        out[i] = f2bf(rA(kn[i] * c) + rA(-kn[i + 32] * s));
        out[i + 32] = f2bf(rA(kn[i + 32] * c) + rA(kn[i] * s));
    }
    for (uint32_t d = 64; d < kQd; ++d) out[d] = f2bf(kn[d]);
    return out;
}

void test_qsa_compress_tail() {
    std::printf("\n== QSA compressed keys: mean-before-norm, group-start RoPE, QSA_TAIL ring + rollback ==\n");
    const uint32_t N = 48;
    auto inv = host_inv_freq();
    auto wn = rand_bf16(kQd, -0.3f, 0.3f);
    std::vector<uint16_t> kr(size_t(N) * kQd);
    const float mag[4] = {1.0f, 64.0f, 1.0f / 64.0f, 8.0f};
    for (uint32_t p = 0; p < N; ++p)
        for (uint32_t d = 0; d < kQd; ++d) kr[size_t(p) * kQd + d] = f2bf(urand(-1.0f, 1.0f) * mag[(p * 7 + d / 32) % 4]);
    Buf bk = make_buf_from(kr), bw = make_buf_from(wn), bi = make_buf_from(inv);
    const uint32_t G = N / 4;

    // Sequential decode: compress (if a group completes) then tail commit, one position per frame.
    Buf pool_seq = make_buf(size_t(G) * kQd * 2), tail_seq = make_buf(4 * kQd * 2);
    fill_sentinel(pool_seq);
    std::vector<std::vector<uint16_t>> tails(N + 1);
    tails[0] = download<uint16_t>(tail_seq, 4 * kQd);
    auto step = [&](const Buf& pool, const Buf& tail, uint32_t pos0, uint32_t rows, uint32_t accepted,
                    const BufferView& krows) {
        return run_frame([&](CudaStream& s) {
            QsaCompressArgs c{krows, tail.view(), bw.view(), bi.view(), pool.view(), pos0, rows, 0, kRmsEps};
            TRY_ST(K().qsa_compress(s, c));
            QsaTailCommitArgs t{krows, tail.view(), pos0, accepted, 0};
            return K().qsa_tail_commit(s, t);
        });
    };
    for (uint32_t p = 0; p < N; ++p) {
        REQUIRE_OK(step(pool_seq, tail_seq, p, 1, 1, bk.at(uint64_t(p) * kQd * 2, kQd * 2)));
        tails[p + 1] = download<uint16_t>(tail_seq, 4 * kQd);
    }
    std::vector<uint16_t> twin, nbm, late;
    std::vector<double> ref;
    for (uint32_t g = 0; g < G; ++g) {
        const uint16_t* k4[4] = {&kr[(4 * g) * kQd], &kr[(4 * g + 1) * kQd], &kr[(4 * g + 2) * kQd], &kr[(4 * g + 3) * kQd]};
        auto t = qsa_key_twin(k4, wn, 4 * g, inv);
        auto a = qsa_key_twin(k4, wn, 4 * g, inv, true);
        auto l = qsa_key_twin(k4, wn, 4 * g + 3, inv);
        twin.insert(twin.end(), t.begin(), t.end());
        nbm.insert(nbm.end(), a.begin(), a.end());
        late.insert(late.end(), l.begin(), l.end());
        // FP64 oracle.
        double kb[kQd] = {}, ss = 0;
        for (uint32_t d = 0; d < kQd; ++d) {
            double s = 0;
            for (int i = 0; i < 4; ++i) s += bf2f(k4[i][d]);
            kb[d] = rAd(s / 4.0);
            ss += kb[d] * kb[d];
        }
        const double rs = 1.0 / std::sqrt(ss / kQd + 1e-6);
        double kn[kQd] = {};
        for (uint32_t d = 0; d < kQd; ++d) kn[d] = rAd(kb[d] * rs * (1.0 + bf2f(wn[d])));
        std::vector<double> o(kQd);
        for (uint32_t i = 0; i < 32; ++i) {
            const double th = double(float(4 * g) * inv[i]);
            const double c = rAd(std::cos(th)), s = rAd(std::sin(th));
            o[i] = rAd(rAd(kn[i] * c) + rAd(-kn[i + 32] * s));
            o[i + 32] = rAd(rAd(kn[i + 32] * c) + rAd(kn[i] * s));
        }
        for (uint32_t d = 64; d < kQd; ++d) o[d] = kn[d];
        ref.insert(ref.end(), o.begin(), o.end());
    }
    const uint16_t* pool = pool_seq.as<uint16_t>();
    report(count_sentinel_u16(pool, size_t(G) * kQd) == 0, "every completed group written (no sentinel)");
    check_tol("compressed keys vs FP64 (mean-before-norm, RoPE at 4g)", bf16_to_d(pool, ref.size()), ref, Tol{1e-2, 4e-3});
    check_twin("compressed keys == contract twin", pool, twin.data(), twin.size(), 1, 0.99);
    const BitCmp cn = cmp_bf16(pool, nbm.data(), twin.size()), cl = cmp_bf16(pool, late.data(), twin.size());
    report(cn.mism > twin.size() / 2, "mean-BEFORE-norm: norm-before-mean variant differs on %zu/%zu", cn.mism, twin.size());
    report(cl.mism > twin.size() / 8, "group-START RoPE: RoPE at 4g+3 differs on %zu/%zu", cl.mism, twin.size());
    bool tail_ok = true;
    for (uint32_t p = 0; p < N; ++p) tail_ok = tail_ok && same_bytes(tails[p + 1].data() + (p % 4) * kQd, &kr[size_t(p) * kQd], kQd * 2);
    report(tail_ok, "QSA_TAIL ring slot p %% 4 holds raw k of position p");

    // Speculative verify with garbage rejected rows, commit a prefix, continue: == never-speculated run.
    for (uint32_t pos0 : {21u, 14u, 3u}) {
        for (uint32_t acc : {1u, 2u, 5u}) {
            Buf pool = make_buf(size_t(G) * kQd * 2), tail = make_buf(4 * kQd * 2);
            for (uint32_t p = 0; p < pos0; ++p) REQUIRE_OK(step(pool, tail, p, 1, 1, bk.at(uint64_t(p) * kQd * 2, kQd * 2)));
            std::vector<uint16_t> spec(size_t(8) * kQd);
            std::memcpy(spec.data(), &kr[size_t(pos0) * kQd], size_t(acc) * kQd * 2);
            for (size_t i = size_t(acc) * kQd; i < spec.size(); ++i) spec[i] = f2bf(urand(-50.0f, 50.0f)); // garbage drafts
            Buf bspec = make_buf_from(spec);
            REQUIRE_OK(step(pool, tail, pos0, 8, acc, bspec.view()));
            for (uint32_t p = pos0 + acc; p < N; ++p) REQUIRE_OK(step(pool, tail, p, 1, 1, bk.at(uint64_t(p) * kQd * 2, kQd * 2)));
            report(same_bytes(pool.as<uint16_t>(), pool_seq.as<uint16_t>(), size_t(G) * kQd * 2) &&
                       same_bytes(tail.as<uint16_t>(), tail_seq.as<uint16_t>(), 4 * kQd * 2),
                   "rollback: verify 8 rows @%u, accept %u, continue -> pool + tail bitwise == sequential", pos0, acc);
        }
    }
    // All-accepted 8-row verify (groups completing mid-verify) == sequential.
    {
        Buf pool = make_buf(size_t(G) * kQd * 2), tail = make_buf(4 * kQd * 2);
        for (uint32_t p = 0; p < 13; ++p) REQUIRE_OK(step(pool, tail, p, 1, 1, bk.at(uint64_t(p) * kQd * 2, kQd * 2)));
        REQUIRE_OK(step(pool, tail, 13, 8, 8, bk.at(uint64_t(13) * kQd * 2, 8 * kQd * 2)));
        for (uint32_t p = 21; p < N; ++p) REQUIRE_OK(step(pool, tail, p, 1, 1, bk.at(uint64_t(p) * kQd * 2, kQd * 2)));
        report(same_bytes(pool.as<uint16_t>(), pool_seq.as<uint16_t>(), size_t(G) * kQd * 2) &&
                   same_bytes(tail.as<uint16_t>(), tail_seq.as<uint16_t>(), 4 * kQd * 2),
               "rows-exact compress: 8-row verify @13 (groups 3, 4 complete mid-verify) == sequential");
    }
}

// Stable (score desc, g asc) top-budget of the GPU scores; returns ascending group ids.
std::vector<int> topk_ref(const float* scores, uint32_t cg, uint32_t budget) {
    std::vector<int> ord(cg);
    std::iota(ord.begin(), ord.end(), 0);
    if (cg <= budget) return ord;
    std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return scores[a] > scores[b]; });
    ord.resize(budget);
    std::sort(ord.begin(), ord.end());
    return ord;
}

struct QsaRun {
    std::vector<float> scores;
    std::vector<int> sel;
    std::vector<uint32_t> cnt;
};

QsaRun run_qsa(const Buf& q, const Buf& pool, uint32_t pos0, uint32_t rows, uint32_t q_row_off_rows = 0) {
    QsaRun out;
    const uint32_t ng = (pos0 + rows) / 4;
    Buf sc = make_buf(size_t(rows) * ng * 4), sel = make_buf(size_t(rows) * kQsaBudgetGroups * 4), cnt = make_buf(rows * 4);
    fill_sentinel(sc);
    fill_sentinel(sel);
    fill_sentinel(cnt);
    const Status st = run_frame([&](CudaStream& s) {
        QsaScoreArgs a{q.from(uint64_t(q_row_off_rows) * 4 * kQd * 2), pool.view(), sc.view(), rows, pos0, 4, 0, kQd, ng};
        TRY_ST(K().qsa_score(s, a));
        QsaTopkArgs t{sc.view(), sel.view(), cnt.view(), rows, pos0, kQsaBudgetGroups, ng, 0};
        return K().qsa_topk(s, t);
    });
    if (!st.ok()) {
        report(false, "run_qsa: %s", st.message.c_str());
        return out;
    }
    out.scores = download<float>(sc, size_t(rows) * ng);
    out.sel = download<int>(sel, size_t(rows) * kQsaBudgetGroups);
    out.cnt = download<uint32_t>(cnt, rows);
    return out;
}

void test_qsa_index() {
    std::printf("\n== qw4_qsa_index (score + exact top-512): dense t = 2050 vs sparse t = 2051, ties -> lower g ==\n");
    const uint32_t G = 513;
    std::vector<uint16_t> pool = rand_bf16(size_t(G) * kQd, 0.1f, 1.0f);
    for (uint32_t d = 0; d < kQd; ++d) pool[size_t(512) * kQd + d] = f2bf(urand(-1.0f, -0.1f)); // group 512 scores 0
    auto q = rand_bf16(size_t(2) * 4 * kQd, 0.1f, 1.0f);
    Buf bp = make_buf_from(pool), bq = make_buf_from(q);
    QsaRun r0 = run_qsa(bq, bp, 2050, 1);
    QsaRun r1 = run_qsa(bq, bp, 2051, 1, 1);
    QsaRun r2 = run_qsa(bq, bp, 2050, 2);
    if (r0.sel.empty() || r1.sel.empty() || r2.sel.empty()) return;
    bool dense = r0.cnt[0] == 512;
    for (uint32_t i = 0; i < 512 && dense; ++i) dense = r0.sel[i] == int(i);
    report(dense, "t = 2050: cg = 512 <= budget -> all 512 groups selected, V(t) = {0..2050} (%u groups, |V| = %u)",
           r0.cnt[0], 4 * r0.cnt[0] + (2051 - 4 * 512));
    bool sparse = r1.cnt[0] == 512;
    for (uint32_t i = 0; i < 512 && sparse; ++i) sparse = r1.sel[i] == int(i);
    report(sparse, "t = 2051: cg = 513 > budget -> sparse; losing group 512 (tokens 2048..2051, incl. t itself) "
                   "excluded, |V| = 2048 + ((t+1) mod 4) = %u", 4 * r1.cnt[0] + (2052 - 4 * 513));
    report(r1.scores[512] == 0.0f, "ReLU: all-negative group key scores exactly 0 (got %g)", double(r1.scores[512]));
    report(r2.cnt[0] == r0.cnt[0] && r2.cnt[1] == r1.cnt[0] &&
               same_bytes(r2.sel.data(), r0.sel.data(), kQsaBudgetGroups * 4) &&
               same_bytes(r2.sel.data() + kQsaBudgetGroups, r1.sel.data(), kQsaBudgetGroups * 4) &&
               same_bytes(r2.scores.data(), r0.scores.data(), 512 * 4) &&
               same_bytes(r2.scores.data() + 513, r1.scores.data(), 513 * 4),
           "rows-exact: R=2 @2050 rows == separate 1-row calls (scores + selection)");
    // Score accuracy vs FP64.
    {
        std::vector<double> ref, got;
        for (uint32_t g = 0; g < 513; ++g) {
            double tot = 0;
            for (uint32_t h = 0; h < 4; ++h) {
                double dot = 0;
                for (uint32_t d = 0; d < kQd; ++d) dot += double(bf2f(q[size_t(4 + h) * kQd + d])) * bf2f(pool[size_t(g) * kQd + d]);
                tot += std::max(dot, 0.0);
            }
            ref.push_back(tot / std::sqrt(128.0));
            got.push_back(r1.scores[g]);
        }
        check_tol("indexer scores sum_h ReLU(q_h . k) / sqrt(128) vs FP64", got, ref, Tol{1e-3, 2e-4});
    }
    // Ties at the budget boundary: groups 0..509 strong, 510..519 identical keys, rest weak.
    {
        const uint32_t G2 = 600;
        std::vector<uint16_t> p2(size_t(G2) * kQd);
        auto tie = rand_bf16(kQd, 0.2f, 0.4f);
        for (uint32_t g = 0; g < G2; ++g)
            for (uint32_t d = 0; d < kQd; ++d)
                p2[size_t(g) * kQd + d] = (g >= 510 && g < 520) ? tie[d]
                                          : g < 510             ? f2bf(urand(0.5f, 1.0f))
                                                                : f2bf(urand(0.0f, 0.15f));
        Buf bp2 = make_buf_from(p2);
        QsaRun rt = run_qsa(bq, bp2, 4 * G2 - 1, 1);
        if (rt.sel.empty()) return;
        auto ref = topk_ref(rt.scores.data(), G2, 512);
        bool ok = rt.cnt[0] == 512 && same_bytes(rt.sel.data(), ref.data(), 512 * 4);
        report(ok && rt.sel[510] == 510 && rt.sel[511] == 511,
               "tie at the budget boundary (10 equal groups 510..519) -> lower g wins {510, 511}");
    }
    // Randomised with many duplicate scores; R = 8 rows crossing group completions.
    {
        const uint32_t G3 = 900, R = 8, pos0 = 3590;
        std::vector<uint16_t> p3(size_t(G3) * kQd);
        std::vector<std::vector<uint16_t>> protos;
        for (int i = 0; i < 6; ++i) protos.push_back(rand_bf16(kQd, -0.5f, 1.0f));
        for (uint32_t g = 0; g < G3; ++g) {
            const auto& pr = protos[size_t(irand(0, 5))];
            std::memcpy(&p3[size_t(g) * kQd], pr.data(), kQd * 2);
        }
        auto q3 = rand_bf16(size_t(R) * 4 * kQd, -0.5f, 1.0f);
        Buf bp3 = make_buf_from(p3), bq3 = make_buf_from(q3);
        QsaRun rr = run_qsa(bq3, bp3, pos0, R);
        if (rr.sel.empty()) return;
        const uint32_t ng = (pos0 + R) / 4;
        size_t bad = 0;
        for (uint32_t r = 0; r < R; ++r) {
            const uint32_t cg = (pos0 + r + 1) / 4;
            auto ref = topk_ref(rr.scores.data() + size_t(r) * ng, cg, 512);
            bad += rr.cnt[r] != ref.size() || !same_bytes(rr.sel.data() + size_t(r) * 512, ref.data(), ref.size() * 4);
            for (uint32_t g = cg; g < ng; ++g) bad += rr.scores[size_t(r) * ng + g] != -INFINITY;
        }
        report(bad == 0, "exact selected set == stable (score desc, g asc) sort on 8 rows with heavy ties; groups "
                         ">= cg(t) score -inf (%zu diffs)", bad);
        size_t rbad = 0;
        for (uint32_t r = 0; r < R; ++r) {
            QsaRun one = run_qsa(bq3, bp3, pos0 + r, 1, r);
            if (one.sel.empty()) return;
            const uint32_t cg = (pos0 + r + 1) / 4;
            rbad += one.cnt[0] != rr.cnt[r] || !same_bytes(one.sel.data(), rr.sel.data() + size_t(r) * 512, rr.cnt[r] * 4) ||
                    !same_bytes(one.scores.data(), rr.scores.data() + size_t(r) * ng, size_t(cg) * 4);
        }
        report(rbad == 0, "rows-exact: R=8 indexer rows == 1-row calls at pos0 + r (%zu diffs)", rbad);
    }
}

// Paged KV test fixture.
struct KvFixture {
    uint32_t H = 16, Hk = 2, Dh = 256, PT = 64, npos = 0, npages = 0;
    std::vector<int> page_table;
    std::vector<uint16_t> K, V; // logical [pos][Hk][Dh]
    Buf kpool, vpool, pt;
};

KvFixture make_kv(uint32_t npos, uint32_t extra_pages) {
    KvFixture f;
    f.npos = npos;
    f.npages = (npos + f.PT - 1) / f.PT + extra_pages;
    f.page_table.resize(f.npages);
    std::iota(f.page_table.begin(), f.page_table.end(), 0);
    std::shuffle(f.page_table.begin(), f.page_table.end(), g_rng);
    f.K = rand_bf16(size_t(npos) * f.Hk * f.Dh, -1.0f, 1.0f);
    f.V = rand_bf16(size_t(npos) * f.Hk * f.Dh, -1.0f, 1.0f);
    const size_t page_elems = size_t(f.PT) * f.Hk * f.Dh;
    f.kpool = make_buf(f.npages * page_elems * 2);
    f.vpool = make_buf(f.npages * page_elems * 2);
    f.pt = make_buf_from(f.page_table);
    return f;
}

// Write positions [0, n) of the fixture directly into the pools (host).
void kv_host_write(const KvFixture& f, uint32_t n, uint16_t* kp, uint16_t* vp) {
    const size_t row = size_t(f.Hk) * f.Dh;
    for (uint32_t p = 0; p < n; ++p) {
        const size_t a = (size_t(uint32_t(f.page_table[p / f.PT])) * f.PT + p % f.PT) * row;
        std::memcpy(kp + a, &f.K[size_t(p) * row], row * 2);
        std::memcpy(vp + a, &f.V[size_t(p) * row], row * 2);
    }
}

// FP64 gated attention oracle over an explicit visible list.
void attn_oracle(const KvFixture& f, const uint16_t* qg, uint32_t qg_stride_head, const std::vector<uint32_t>& vis,
                 uint32_t h, std::vector<double>& out) {
    const uint32_t Dh = f.Dh, kvh = h / (f.H / f.Hk);
    const uint16_t* q = qg + size_t(h) * qg_stride_head;
    const uint16_t* gt = q + Dh;
    std::vector<double> s(vis.size());
    double m = -INFINITY;
    for (size_t i = 0; i < vis.size(); ++i) {
        const uint16_t* k = &f.K[(size_t(vis[i]) * f.Hk + kvh) * Dh];
        double d = 0;
        for (uint32_t e = 0; e < Dh; ++e) d += double(bf2f(q[e])) * bf2f(k[e]);
        s[i] = d / std::sqrt(double(Dh));
        m = std::max(m, s[i]);
    }
    double l = 0;
    for (auto& v : s) l += (v = std::exp(v - m));
    for (uint32_t e = 0; e < Dh; ++e) {
        double o = 0;
        for (size_t i = 0; i < vis.size(); ++i) o += s[i] * bf2f(f.V[(size_t(vis[i]) * f.Hk + kvh) * Dh + e]);
        out.push_back(rAd(rAd(o / l) * rAd(sigmoid_d(bf2f(gt[e])))));
    }
}

AttnArgs attn_args(const KvFixture& f, const Buf& qg, const Buf& out, uint32_t pos0, uint32_t rows, uint32_t qrow0,
                   const BufferView& kp, const BufferView& vp) {
    AttnArgs a{};
    const uint32_t qgs = f.H * 2 * f.Dh;
    a.q = qg.from(uint64_t(qrow0) * qgs * 2);
    a.gate = qg.from(uint64_t(qrow0) * qgs * 2 + uint64_t(f.Dh) * 2);
    a.k_pool = kp; a.v_pool = vp; a.page_table = f.pt.view(); a.out = out.view();
    a.rows = rows; a.pos0 = pos0; a.heads = f.H; a.hk = f.Hk; a.head_dim = f.Dh; a.page_tokens = f.PT;
    a.q_row_stride = qgs; a.q_head_stride = 2 * f.Dh; a.g_row_stride = qgs; a.g_head_stride = 2 * f.Dh;
    return a;
}

void test_attention() {
    std::printf("\n== qw4_attn_decode / qw4_attn_ref: paged BF16 KV, H = 16, Hk = 2 (GQA 8:1), head_dim 256 ==\n");
    const uint32_t R = 8;
    for (int sparse = 0; sparse < 2; ++sparse) {
        const uint32_t pos0 = sparse ? 2051 : 300;
        KvFixture f = make_kv(pos0 + R, 1);
        const uint32_t qgs = f.H * 2 * f.Dh, row = f.Hk * f.Dh, HD = f.H * f.Dh;
        kv_host_write(f, pos0, f.kpool.as<uint16_t>(), f.vpool.as<uint16_t>());
        auto qg = rand_bf16(size_t(R) * qgs, -1.0f, 1.0f);
        for (size_t i = 0; i < qg.size(); ++i)
            if ((i / f.Dh) % 2 == 0) qg[i] = f2bf(bf2f(qg[i]) * 3.0f); // sharper softmax
        Buf bqg = make_buf_from(qg);
        Buf bk = make_buf_from(std::vector<uint16_t>(f.K.begin() + std::ptrdiff_t(size_t(pos0) * row), f.K.end()));
        Buf bv = make_buf_from(std::vector<uint16_t>(f.V.begin() + std::ptrdiff_t(size_t(pos0) * row), f.V.end()));
        // Selection (sparse): random compressed keys + indexer q.
        Buf sel = make_buf(size_t(R) * kQsaBudgetGroups * 4), cnt = make_buf(R * 4);
        std::vector<std::vector<uint32_t>> visible(R);
        if (sparse) {
            const uint32_t ng = (pos0 + R) / 4;
            Buf pool = make_buf_from(rand_bf16(size_t(ng) * kQd, -1.0f, 1.0f));
            Buf iq = make_buf_from(rand_bf16(size_t(R) * 4 * kQd, -1.0f, 1.0f));
            Buf sc = make_buf(size_t(R) * ng * 4);
            REQUIRE_OK(run_frame([&](CudaStream& s) {
                QsaScoreArgs a{iq.view(), pool.view(), sc.view(), R, pos0, 4, 0, kQd, ng};
                TRY_ST(K().qsa_score(s, a));
                QsaTopkArgs t{sc.view(), sel.view(), cnt.view(), R, pos0, kQsaBudgetGroups, ng, 0};
                return K().qsa_topk(s, t);
            }));
            size_t sbad = 0;
            for (uint32_t r = 0; r < R; ++r) {
                const uint32_t t = pos0 + r, cg = (t + 1) / 4;
                auto ref = topk_ref(sc.as<float>() + size_t(r) * ng, cg, 512);
                sbad += !same_bytes(sel.as<int>() + size_t(r) * 512, ref.data(), ref.size() * 4);
                for (int g : ref)
                    for (uint32_t o = 0; o < 4; ++o) visible[r].push_back(4 * uint32_t(g) + o);
                for (uint32_t p = 4 * cg; p <= t; ++p) visible[r].push_back(p);
            }
            report(sbad == 0, "sparse regime selection exact (t = %u..%u)", pos0, pos0 + R - 1);
            report(visible[0].size() == 2048 + ((pos0 + 1) % 4), "|V(t=%u)| = %zu = 2048 + ((t+1) mod 4)", pos0,
                   visible[0].size());
        } else {
            for (uint32_t r = 0; r < R; ++r)
                for (uint32_t p = 0; p <= pos0 + r; ++p) visible[r].push_back(p);
        }
        Buf out = make_buf(size_t(R) * HD * 2), outr = make_buf(size_t(R) * HD * 2);
        fill_sentinel(out);
        fill_sentinel(outr);
        REQUIRE_OK(run_frame([&](CudaStream& s) {
            KvAppendArgs ka{bk.view(), bv.view(), f.pt.view(), f.kpool.view(), f.vpool.view(), R, pos0, f.Hk, f.Dh, f.PT, 0, 0};
            TRY_ST(K().kv_append(s, ka));
            AttnArgs a = attn_args(f, bqg, out, pos0, R, 0, f.kpool.view(), f.vpool.view());
            a.sparse = sparse != 0; a.sel = sel.view(); a.sel_count = cnt.view();
            TRY_ST(K().attn_decode(s, a));
            a.out = outr.view();
            return K().attn_ref(s, a);
        }));
        // kv_append addressing: pools now match a host write of all positions.
        {
            Buf kh = make_buf(f.kpool.bytes()), vh = make_buf(f.vpool.bytes());
            kv_host_write(f, pos0 + R, kh.as<uint16_t>(), vh.as<uint16_t>());
            report(same_bytes(kh.as<uint8_t>(), f.kpool.as<uint8_t>(), f.kpool.bytes()) &&
                       same_bytes(vh.as<uint8_t>(), f.vpool.as<uint8_t>(), f.vpool.bytes()),
                   "%s: qw4_kv_append paged writes == host paged layout (shuffled page table)", sparse ? "sparse" : "dense");
        }
        std::vector<double> ref;
        for (uint32_t r = 0; r < R; ++r)
            for (uint32_t h = 0; h < f.H; ++h) attn_oracle(f, qg.data() + size_t(r) * qgs, 2 * f.Dh, visible[r], h, ref);
        const char* nm = sparse ? "sparse (QSA)" : "dense";
        char b[200];
        report(count_sentinel_u16(out.as<uint16_t>(), ref.size()) == 0, "%s: no surviving sentinel", nm);
        std::snprintf(b, sizeof b, "%s attn_decode (online softmax + sigmoid gate) vs FP64 @t=%u..%u", nm, pos0, pos0 + R - 1);
        check_tol(b, bf16_to_d(out.as<uint16_t>(), ref.size()), ref, Tol{1.5e-2, 6e-3});
        std::snprintf(b, sizeof b, "%s attn_ref (two-pass softmax) vs FP64", nm);
        check_tol(b, bf16_to_d(outr.as<uint16_t>(), ref.size()), ref, Tol{1.5e-2, 6e-3});
        const BitCmp pr = cmp_bf16(out.as<uint16_t>(), outr.as<uint16_t>(), ref.size());
        const uint16_t* p_dec = out.as<uint16_t>();
        const uint16_t* p_ref = outr.as<uint16_t>();
        double max_abs_diff = 0.0;
        int max_ulp_sig = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            const float fa = bf2f(p_dec[i]), fb = bf2f(p_ref[i]);
            max_abs_diff = std::max(max_abs_diff, std::fabs(double(fa) - double(fb)));
            if (std::max(std::fabs(fa), std::fabs(fb)) >= 1e-3f) {
                max_ulp_sig = std::max(max_ulp_sig, bf16_ulp(p_dec[i], p_ref[i]));
            }
        }
        report(max_ulp_sig <= 2 && max_abs_diff <= 1e-5,
               "%s: attn_ref vs attn_decode parity (max %d sig-ULP / %d raw-ULP, max_abs %.3e, %zu/%zu differ)", nm,
               max_ulp_sig, pr.max_ulp, max_abs_diff, pr.mism, ref.size());
        // Rows-exact (KV of all rows already appended).
        std::vector<std::vector<uint16_t>> one(R);
        for (uint32_t r = 0; r < R; ++r) {
            Buf o1 = make_buf(size_t(HD) * 2);
            Buf s1 = make_buf(kQsaBudgetGroups * 4), c1 = make_buf(4);
            std::memcpy(s1.as<int>(), sel.as<int>() + size_t(r) * 512, 512 * 4);
            c1.as<uint32_t>()[0] = cnt.as<uint32_t>()[r];
            REQUIRE_OK(run_frame([&](CudaStream& s) {
                AttnArgs a = attn_args(f, bqg, o1, pos0 + r, 1, r, f.kpool.view(), f.vpool.view());
                a.sparse = sparse != 0; a.sel = s1.view(); a.sel_count = c1.view();
                return K().attn_decode(s, a);
            }));
            one[r] = download<uint16_t>(o1, HD);
        }
        size_t bad = 0;
        for (uint32_t RR = 1; RR <= R; ++RR) {
            Buf o = make_buf(size_t(RR) * HD * 2);
            REQUIRE_OK(run_frame([&](CudaStream& s) {
                AttnArgs a = attn_args(f, bqg, o, pos0, RR, 0, f.kpool.view(), f.vpool.view());
                a.sparse = sparse != 0; a.sel = sel.view(); a.sel_count = cnt.view();
                return K().attn_decode(s, a);
            }));
            for (uint32_t r = 0; r < RR; ++r) bad += !same_bytes(o.as<uint16_t>() + size_t(r) * HD, one[r].data(), HD * 2);
        }
        report(bad == 0, "%s: rows-exact R=1..8 attn_decode == 1-row decode at pos0 + r (0 ULP; %zu bad rows)", nm, bad);
    }
    // attn_ref as a causal prefill kernel (T = 40 rows from position 0) vs FP64.
    {
        const uint32_t T = 40;
        KvFixture f = make_kv(T, 0);
        kv_host_write(f, T, f.kpool.as<uint16_t>(), f.vpool.as<uint16_t>());
        const uint32_t qgs = f.H * 2 * f.Dh, HD = f.H * f.Dh;
        auto qg = rand_bf16(size_t(T) * qgs, -2.0f, 2.0f);
        Buf bqg = make_buf_from(qg), out = make_buf(size_t(T) * HD * 2);
        fill_sentinel(out);
        REQUIRE_OK(run_frame([&](CudaStream& s) {
            return K().attn_ref(s, attn_args(f, bqg, out, 0, T, 0, f.kpool.view(), f.vpool.view()));
        }));
        std::vector<double> ref;
        for (uint32_t t = 0; t < T; ++t) {
            std::vector<uint32_t> vis(t + 1);
            std::iota(vis.begin(), vis.end(), 0u);
            for (uint32_t h = 0; h < f.H; ++h) attn_oracle(f, qg.data() + size_t(t) * qgs, 2 * f.Dh, vis, h, ref);
        }
        check_tol("attn_ref causal prefill (T = 40, t = 0 sees only itself) vs FP64",
                  bf16_to_d(out.as<uint16_t>(), ref.size()), ref, Tol{1.5e-2, 6e-3});
    }
}

void test_attention_ulong() {
    std::printf("\n== qw4_attn_decode 64-bit addressing: KV page beyond 2^32 elements (> 8 GiB pool) ==\n");
    KvFixture f = make_kv(260, 0); // 5 pages
    const uint32_t pos0 = 256, R = 4;
    const uint64_t page_elems = uint64_t(f.PT) * f.Hk * f.Dh, page_bytes = page_elems * 2;
    const uint64_t P0 = (uint64_t(1) << 32) / page_elems + 4; // even page id; element offset > 2^32
    const uint64_t big_pages = P0 + 2 * f.npages + 2;
    const uint64_t big_bytes = big_pages * page_bytes;
    // GB10 hangs instead of failing cleanly on OOM: gate the > 8 GiB managed pool on the meminfo budget first.
    const Status gst = OomGuard::check_budget(big_bytes, OomGuard::recommended_os_reserve_bytes(),
                                              "qwen4 attn_ulong > 8 GiB KV pool");
    if (!gst.ok()) {
        skip("OOM guard refused the %.2f GiB managed KV pool (%s) -- 64-bit addressing NOT verified on this machine",
             double(big_bytes) / double(1ull << 30), gst.message.c_str());
        return;
    }
    CudaBuffer big;
    const Status st = g_gpu->dev->alloc_managed(big_bytes, 256, &big);
    if (!st.ok() || big.host_ptr == nullptr) {
        skip("could not allocate %.2f GiB managed KV pool (%s) -- 64-bit addressing NOT verified on this machine",
             double(big_bytes) / double(1ull << 30), st.message.c_str());
        return;
    }
    // Big pool: K at page P0 + 2i, V at the following page (v_pool view = big + 1 page).
    std::vector<int> pt_big(f.npages);
    for (uint32_t i = 0; i < f.npages; ++i) pt_big[i] = int(P0 + 2 * i);
    report(uint64_t(pt_big[0]) * page_elems > (uint64_t(1) << 32),
           "first KV element offset %" PRIu64 " > 2^32 (pool %.2f GiB)", uint64_t(pt_big[0]) * page_elems,
           double(big_bytes) / double(1ull << 30));
    const size_t row = size_t(f.Hk) * f.Dh;
    uint16_t* bp = static_cast<uint16_t*>(big.host_ptr);
    for (uint32_t p = 0; p < pos0; ++p) {
        const uint64_t a = (uint64_t(uint32_t(pt_big[p / f.PT])) * f.PT + p % f.PT) * row;
        std::memcpy(bp + a, &f.K[size_t(p) * row], row * 2);
        std::memcpy(bp + a + page_elems, &f.V[size_t(p) * row], row * 2);
    }
    kv_host_write(f, pos0, f.kpool.as<uint16_t>(), f.vpool.as<uint16_t>());
    Buf ptb = make_buf_from(pt_big);
    const uint32_t qgs = f.H * 2 * f.Dh, HD = f.H * f.Dh;
    auto qg = rand_bf16(size_t(R) * qgs, -2.0f, 2.0f);
    Buf bqg = make_buf_from(qg);
    Buf bk = make_buf_from(std::vector<uint16_t>(f.K.begin() + std::ptrdiff_t(size_t(pos0) * row), f.K.end()));
    Buf bv = make_buf_from(std::vector<uint16_t>(f.V.begin() + std::ptrdiff_t(size_t(pos0) * row), f.V.end()));
    Buf o_small = make_buf(size_t(R) * HD * 2), o_big = make_buf(size_t(R) * HD * 2);
    fill_sentinel(o_small);
    fill_sentinel(o_big);
    const BufferView kbig = big.view(0, big_bytes - page_bytes), vbig = big.view(page_bytes, big_bytes - page_bytes);
    REQUIRE_OK(run_frame([&](CudaStream& s) {
        KvAppendArgs ka{bk.view(), bv.view(), f.pt.view(), f.kpool.view(), f.vpool.view(), R, pos0, f.Hk, f.Dh, f.PT, 0, 0};
        TRY_ST(K().kv_append(s, ka));
        ka.page_table = ptb.view(); ka.k_pool = kbig; ka.v_pool = vbig;
        TRY_ST(K().kv_append(s, ka));
        TRY_ST(K().attn_decode(s, attn_args(f, bqg, o_small, pos0, R, 0, f.kpool.view(), f.vpool.view())));
        AttnArgs a = attn_args(f, bqg, o_big, pos0, R, 0, kbig, vbig);
        a.page_table = ptb.view();
        return K().attn_decode(s, a);
    }));
    bool appended = true;
    for (uint32_t p = pos0; p < pos0 + R; ++p) {
        const uint64_t a = (uint64_t(uint32_t(pt_big[p / f.PT])) * f.PT + p % f.PT) * row;
        appended = appended && same_bytes(bp + a, &f.K[size_t(p) * row], row * 2) &&
                   same_bytes(bp + a + page_elems, &f.V[size_t(p) * row], row * 2);
    }
    report(appended, "qw4_kv_append wrote rows beyond the 2^32-element boundary at the exact 64-bit address");
    std::vector<double> ref;
    for (uint32_t r = 0; r < R; ++r) {
        std::vector<uint32_t> vis(pos0 + r + 1);
        std::iota(vis.begin(), vis.end(), 0u);
        for (uint32_t h = 0; h < f.H; ++h) attn_oracle(f, qg.data() + size_t(r) * qgs, 2 * f.Dh, vis, h, ref);
    }
    check_tol("attn_decode on the > 8 GiB pool vs FP64", bf16_to_d(o_big.as<uint16_t>(), ref.size()), ref, Tol{1.5e-2, 6e-3});
    report(same_bytes(o_big.as<uint16_t>(), o_small.as<uint16_t>(), ref.size() * 2),
           "pages at element offset > 2^32 give bit-identical attention to the same data at low addresses");
    big = CudaBuffer{}; // release the > 8 GiB pool immediately (all frames synchronised)
}

// =========================================================================================================
// 6. PLE
// =========================================================================================================
uint64_t splitmix64(uint64_t v) {
    v = v + 0x9E3779B97F4A7C15ULL;
    v = (v ^ (v >> 30)) * 0xBF58476D1CE4E5B9ULL;
    v = (v ^ (v >> 27)) * 0x94D049BB133111EBULL;
    return v ^ (v >> 31);
}

bool is_prime_u64(uint64_t v) {
    if (v < 2) return false;
    if (v % 2 == 0) return v == 2;
    for (uint64_t d = 3; d * d <= v; d += 2)
        if (v % d == 0) return false;
    return true;
}

// Literal contract 5.2 definition (seg_start / shifted_s over the full history).
std::vector<uint32_t> ple_ids_literal(const std::vector<int>& ids, int ctx0, int ctx1, int eos, const Qw4PleHashConsts& hc) {
    std::vector<int> h = {ctx0, ctx1};
    h.insert(h.end(), ids.begin(), ids.end());
    std::vector<uint32_t> out;
    for (size_t t = 2; t < h.size(); ++t) {
        int last_eos = -1;
        for (size_t u = 0; u < t; ++u)
            if (h[u] == eos) last_eos = int(u);
        const int seg = last_eos + 1;
        int sh[3] = {};
        for (int s = 0; s < 3; ++s) sh[s] = (int(t) - seg >= s && int(t) - s >= 0) ? h[t - size_t(s)] : eos;
        const uint64_t m2 = (uint64_t(uint32_t(sh[0])) * hc.mult[0]) ^ (uint64_t(uint32_t(sh[1])) * hc.mult[1]);
        const uint64_t m3 = m2 ^ (uint64_t(uint32_t(sh[2])) * hc.mult[2]);
        for (int hh = 0; hh < 16; ++hh) out.push_back(uint32_t((hh < 8 ? m2 : m3) % hc.prime[hh]) + hc.off[hh]);
    }
    return out;
}

// CPU part of test_ple_hash (constants + closed form vs literal definition; runs before the device probe).
void test_ple_hash_cpu() {
    std::printf("\n== PLE n-gram hash [CPU part]: splitmix64 multipliers, primes, offsets, EOS segmentation (exact) ==\n");
    const uint64_t GAMMA = 0x9E3779B97F4A7C15ULL;
    const uint64_t mult_max = 0x7FFFFFFFFFFFFFFFULL / 248320ULL, half_max = mult_max / 2;
    bool mult_ok = mult_max == 37143089710272ULL && half_max == 18571544855136ULL;
    for (uint64_t i = 0; i < 3; ++i) {
        const uint64_t m = 2 * (splitmix64(1234ULL + GAMMA * (i + 1)) % half_max) + 1;
        mult_ok = mult_ok && m == kPleHash.mult[i];
    }
    report(mult_ok, "multipliers = 2 * (splitmix64(1234 + GAMMA (i+1)) mod %" PRIu64 ") + 1 = [%" PRIu64 ", %" PRIu64
                    ", %" PRIu64 "]", half_max, kPleHash.mult[0], kPleHash.mult[1], kPleHash.mult[2]);
    bool primes_ok = true;
    uint64_t v = 10000000ULL - 1, off = 0;
    for (int h = 0; h < 16; ++h) {
        do {
            ++v;
        } while (!is_prime_u64(v));
        primes_ok = primes_ok && v == kPleHash.prime[h] && off == kPleHash.off[h];
        off += v;
    }
    const uint64_t padded = (off + 511) / 512 * 512;
    report(primes_ok && off == 160003086ULL && padded == 160003584ULL && padded == 128ULL * kPleShardRows,
           "16 primes after 9,999,999 + offsets; sum P = %" PRIu64 " -> padded %" PRIu64 " = 128 x 1,250,028", off, padded);

    const int E = kPleEosId;
    // Contract example [eos, eos | 5, 7, eos, 9, 11] + EOS-boundary leak checks.
    const std::vector<int> ex = {5, 7, E, 9, 11};
    auto lit = ple_ids_literal(ex, E, E, E, kPleHash);
    std::vector<uint32_t> cf(ex.size() * 16);
    const int32_t ctx[2] = {E, E};
    ple_ngram_row_ids_cpu(ex.data(), uint32_t(ex.size()), ctx, E, kPleHash, cf.data());
    report(lit == cf, "closed form == literal seg_start/shifted definition on [eos, eos | 5, 7, eos, 9, 11]");
    {
        const std::vector<int> ex2 = {6, 8, E, 9, 11}; // different pre-EOS tokens
        auto lit2 = ple_ids_literal(ex2, E, E, E, kPleHash);
        report(std::equal(lit.begin() + 3 * 16, lit.end(), lit2.begin() + 3 * 16) &&
                   !std::equal(lit.begin(), lit.begin() + 16, lit2.begin()),
               "tokens before EOS never leak into post-EOS bigrams / trigrams (rows of 9, 11 unchanged)");
        // Token right after EOS: bigram/trigram are (9, EOS) / (9, EOS, EOS).
        std::vector<uint32_t> after(16);
        const int32_t c2[2] = {E, E};
        const int one9 = 9;
        ple_ngram_row_ids_cpu(&one9, 1, c2, E, kPleHash, after.data());
        report(std::equal(after.begin(), after.end(), lit.begin() + 3 * 16),
               "first token after EOS hashes exactly like a sequence-initial token");
        const std::vector<int> imend = {5, 7, 248046, 9, 11}, imend2 = {6, 8, 248046, 9, 11};
        auto li = ple_ids_literal(imend, E, E, E, kPleHash), li2 = ple_ids_literal(imend2, E, E, E, kPleHash);
        report(!std::equal(li.begin() + 3 * 16, li.begin() + 4 * 16, li2.begin() + 3 * 16),
               "<|im_end|> (248046) does NOT reset n-gram history");
    }
}

void test_ple_hash() {
    std::printf("\n== PLE n-gram hash: splitmix64 multipliers, primes, offsets, EOS segmentation (exact) ==\n");
    // (constant / closed-form checks: see test_ple_hash_cpu, run before the device probe.)
    const int E = kPleEosId;
    const int32_t ctx[2] = {E, E};
    // Random sequences with EOS, GPU vs CPU, ctx carry-over, rows-exact.
    std::vector<int> seq(96);
    for (auto& t : seq) t = irand(0, 248319);
    for (size_t i : {size_t(0), size_t(7), size_t(8), size_t(30), size_t(31), size_t(32), size_t(60), size_t(95)}) seq[i] = E;
    seq[40] = 248046;
    auto lit_all = ple_ids_literal(seq, E, E, E, kPleHash);
    std::vector<uint32_t> cpu_all(seq.size() * 16);
    ple_ngram_row_ids_cpu(seq.data(), uint32_t(seq.size()), ctx, E, kPleHash, cpu_all.data());
    report(lit_all == cpu_all, "closed form == literal definition on 96 random tokens with EOS runs");
    Buf bc = make_buf(sizeof(Qw4PleHashConsts));
    std::memcpy(bc.as<void>(), &kPleHash, sizeof(Qw4PleHashConsts));
    Buf bs = make_buf_from(seq), bo = make_buf(seq.size() * 16 * 4);
    fill_sentinel(bo);
    REQUIRE_OK(run_frame([&](CudaStream& s) {
        PleIdsArgs a{bs.view(), bc.view(), bo.view(), uint32_t(seq.size()), E, E, E};
        return K().ple_ngram_ids(s, a);
    }));
    report(same_bytes(bo.as<uint32_t>(), cpu_all.data(), cpu_all.size() * 4), "GPU qw4_ple_ngram_ids == CPU (all 96 x 16 ids)");
    size_t bad = 0;
    for (uint32_t R = 1; R <= 8; ++R) {
        int c0 = E, c1 = E;
        for (uint32_t p = 0; p + R <= seq.size(); p += R) {
            Buf o = make_buf(size_t(R) * 16 * 4);
            REQUIRE_OK(run_frame([&](CudaStream& s) {
                PleIdsArgs a{bs.at(uint64_t(p) * 4, uint64_t(R) * 4), bc.view(), o.view(), R, E, c0, c1};
                return K().ple_ngram_ids(s, a);
            }));
            bad += !same_bytes(o.as<uint32_t>(), cpu_all.data() + size_t(p) * 16, size_t(R) * 64);
            c0 = R >= 2 ? seq[p + R - 2] : c1;
            c1 = seq[p + R - 1];
        }
    }
    report(bad == 0, "rows-exact R=1..8 with ctx carry-over == full recompute (%zu bad steps)", bad);
}

// CPU part of test_ple_dequant (runs before the device probe).
void test_ple_dequant_cpu() {
    std::printf("\n== PLE FP8_Embedding [CPU part]: scalar scale constant ==\n");
    report(kPleScalarScale == bf2f(0x3BA8) && kPleScalarScale == 21.0f * std::ldexp(1.0f, -12),
           "scalar_scale == BF16 0x3BA8 == 21 * 2^-12 == 0.005126953125");
}

void test_ple_dequant() {
    std::printf("\n== PLE FP8_Embedding: rA(e4m3 * 0.005126953125), shard-boundary rows ==\n");
    // (scalar_scale constant check: see test_ple_dequant_cpu, run before the device probe.)
    const uint32_t rows_tab = kPleShardRows + 72;
    std::vector<uint8_t> table(size_t(rows_tab) * 128);
    for (size_t i = 0; i < table.size(); ++i) table[i] = uint8_t((i * 131 + (i >> 7) * 7) & 0xFF);
    for (int d = 0; d < 128; ++d) {
        table[size_t(kPleShardRows - 1) * 128 + size_t(d)] = uint8_t(d);       // codes 0..127
        table[size_t(kPleShardRows) * 128 + size_t(d)] = uint8_t(128 + d);     // codes 128..255
    }
    std::vector<uint32_t> ids(32);
    const uint32_t picks[16] = {kPleShardRows - 1, kPleShardRows, 0, rows_tab - 1, 1, 777, kPleShardRows + 1, 5,
                                kPleShardRows - 1, kPleShardRows, 3, 99999, 1250000, 42, 2, kPleShardRows + 71};
    for (int i = 0; i < 16; ++i) {
        ids[size_t(i)] = picks[i];
        ids[size_t(16 + i)] = picks[15 - i];
    }
    Buf bt = make_buf_from(table), bi = make_buf_from(ids), be = make_buf(size_t(2) * 2048 * 2);
    fill_sentinel(be);
    REQUIRE_OK(run_frame([&](CudaStream& s) {
        PleGatherArgs a{bt.view(), bi.view(), be.view(), 2, 16, 128, 0, kPleScalarScale};
        return K().ple_gather(s, a);
    }));
    size_t bad = 0, exact_prod = 0, finite = 0;
    for (uint32_t r = 0; r < 2; ++r)
        for (uint32_t h = 0; h < 16; ++h)
            for (uint32_t d = 0; d < 128; ++d) {
                const uint8_t code = table[size_t(ids[r * 16 + h]) * 128 + d];
                const double dv = e4m3_to_double(code);
                const uint16_t got = be.as<uint16_t>()[size_t(r) * 2048 + h * 128 + d];
                if (std::isnan(dv)) {
                    bad += !std::isnan(bf2f(got));
                    continue;
                }
                const float prod = float(dv) * kPleScalarScale;
                exact_prod += double(prod) == dv * double(kPleScalarScale);
                ++finite;
                bad += got != f2bf(prod);
            }
    report(bad == 0, "gathered rows == rA(float(e4m3) * scale) bitwise incl. rows 1250027 / 1250028 (%zu mismatches)", bad);
    report(exact_prod == finite, "FP32 product e4m3 * scale is exact for every finite code (%zu/%zu)", exact_prod, finite);
}

// PLE weights + FP64 oracle (contract 5.5).
struct PleWeights {
    uint32_t D, hc;
    std::vector<uint16_t> wk, wv, nk, nq, nc, conv;
    Buf b_wk, b_wv, b_nk, b_nq, b_nc, b_conv;
};

std::vector<double> grouped_norm_d(const std::vector<double>& x, const std::vector<uint16_t>& w, uint32_t D, uint32_t hc) {
    std::vector<double> y(x.size());
    for (uint32_t s = 0; s < hc; ++s) {
        double ss = 0;
        for (uint32_t c = 0; c < D; ++c) ss += x[s * D + c] * x[s * D + c];
        const double rs = 1.0 / std::sqrt(ss / D + 1e-6);
        for (uint32_t c = 0; c < D; ++c) y[s * D + c] = rAd(x[s * D + c] * rs * (1.0 + bf2f(w[s * D + c])));
    }
    return y;
}

void test_ple_layer() {
    std::printf("\n== PLE layer: key/value proj, norm_{key,query,conv} (1+w), headwise gate, dilation-3 conv, X += PLE ==\n");
    const uint32_t D = 2048, hc = 4, W = D * hc, R = 8, L = 9;
    PleWeights pw{D, hc, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}};
    const float s1 = 2.0f / std::sqrt(float(D));
    pw.wk = rand_bf16(size_t(W) * D, -s1, s1);
    pw.wv = rand_bf16(size_t(D) * D, -s1, s1);
    pw.nk = rand_bf16(W, -0.35f, 1.47f);
    pw.nq = rand_bf16(W, -0.35f, 1.47f);
    pw.nc = rand_bf16(W, -0.35f, 0.5f);
    pw.conv = rand_bf16(size_t(W) * 4, -0.318f, 0.3f);
    pw.b_wk = make_buf_from(pw.wk); pw.b_wv = make_buf_from(pw.wv); pw.b_nk = make_buf_from(pw.nk);
    pw.b_nq = make_buf_from(pw.nq); pw.b_nc = make_buf_from(pw.nc); pw.b_conv = make_buf_from(pw.conv);
    auto e = rand_bf16(size_t(R) * D, -2.3f, 2.3f);
    auto X = rand_bf16(size_t(R) * W, -2.0f, 2.0f);
    auto ring0 = rand_bf16(size_t(L) * W, -2.0f, 2.0f);
    Buf be = make_buf_from(e), bx = make_buf_from(X), br = make_buf_from(ring0), bro = make_buf(size_t(L) * W * 2);
    Buf kp = make_buf(size_t(R) * W * 2), kn = make_buf(size_t(R) * W * 2), qn = make_buf(size_t(R) * W * 2);
    Buf vv = make_buf(size_t(R) * D * 2), gg = make_buf(size_t(R) * W * 2), gn = make_buf(size_t(R) * W * 2);
    Buf po = make_buf(size_t(R) * W * 2);
    fill_sentinel(po);
    fill_sentinel(bro);
    auto args = [&](uint32_t rows, const BufferView& ev, const BufferView& xv, const BufferView& rin, const BufferView& rout,
                    const BufferView& pov) {
        PleLayerArgs a{};
        a.e = ev; a.x = xv; a.w_key = pw.b_wk.view(); a.w_value = pw.b_wv.view(); a.w_norm_key = pw.b_nk.view();
        a.w_norm_query = pw.b_nq.view(); a.w_norm_conv = pw.b_nc.view(); a.w_conv = pw.b_conv.view();
        a.ring_in = rin; a.ring_out = rout; a.kp = kp.view(); a.kn = kn.view(); a.qn = qn.view(); a.v = vv.view();
        a.g = gg.view(); a.gn = gn.view(); a.ple_out = pov; a.rows = rows; a.d_model = D; a.hc_count = hc;
        return a;
    };
    REQUIRE_OK(run_frame([&](CudaStream& s) {
        return K().ple_layer(s, args(R, be.view(), bx.view(), br.view(), bro.view(), po.view()));
    }));
    auto gn_gpu = download<uint16_t>(gn, size_t(R) * W);
    // FP64 oracle.
    std::vector<double> ref_ple, ref_x, ref_ple_d1;
    std::vector<std::vector<double>> gn_hist;
    for (uint32_t i = 0; i < L; ++i) {
        std::vector<double> row(W);
        for (uint32_t c = 0; c < W; ++c) row[c] = bf2f(ring0[size_t(i) * W + c]);
        gn_hist.push_back(row);
    }
    for (uint32_t r = 0; r < R; ++r) {
        std::vector<double> ev(D), xv(W), kpd(W), vd(D);
        for (uint32_t i = 0; i < D; ++i) ev[i] = bf2f(e[size_t(r) * D + i]);
        for (uint32_t c = 0; c < W; ++c) xv[c] = bf2f(X[size_t(r) * W + c]);
        for (uint32_t n = 0; n < W; ++n) {
            double a = 0;
            for (uint32_t i = 0; i < D; ++i) a += double(bf2f(pw.wk[size_t(n) * D + i])) * ev[i];
            kpd[n] = rAd(a);
        }
        for (uint32_t n = 0; n < D; ++n) {
            double a = 0;
            for (uint32_t i = 0; i < D; ++i) a += double(bf2f(pw.wv[size_t(n) * D + i])) * ev[i];
            vd[n] = rAd(a);
        }
        auto Kn = grouped_norm_d(kpd, pw.nk, D, hc), Qn = grouped_norm_d(xv, pw.nq, D, hc);
        std::vector<double> G(W);
        for (uint32_t s = 0; s < hc; ++s) {
            double acc = 0;
            for (uint32_t c = 0; c < D; ++c) acc += rAd(Kn[s * D + c] * Qn[s * D + c]);
            const double g = rAd(rAd(acc) / std::sqrt(double(D)));
            const double mag = std::sqrt(std::max(std::fabs(g), 1e-6));
            const double gh = g > 0 ? mag : (g < 0 ? -mag : 0.0);
            for (uint32_t c = 0; c < D; ++c) G[s * D + c] = rAd(sigmoid_d(gh) * vd[c]);
        }
        auto Gn = grouped_norm_d(G, pw.nc, D, hc);
        gn_hist.push_back(Gn);
        const size_t t = gn_hist.size() - 1;
        for (uint32_t c = 0; c < W; ++c) {
            double acc = 0, acc1 = 0;
            for (uint32_t j = 0; j < 4; ++j) {
                acc += double(bf2f(pw.conv[size_t(c) * 4 + j])) * gn_hist[t - 3 * (3 - j)][c];
                acc1 += double(bf2f(pw.conv[size_t(c) * 4 + j])) * gn_hist[t - (3 - j)][c];
            }
            const double ple = rAd(G[c] + rAd(silu_d(acc)));
            ref_ple.push_back(ple);
            ref_ple_d1.push_back(rAd(G[c] + rAd(silu_d(acc1))));
            ref_x.push_back(rAd(xv[c] + ple));
        }
    }
    report(count_sentinel_u16(po.as<uint16_t>(), ref_ple.size()) == 0, "no surviving sentinel (PLE out)");
    check_tol("PLE(X) vs FP64 oracle", bf16_to_d(po.as<uint16_t>(), ref_ple.size()), ref_ple, Tol{1.5e-2, 6e-3});
    check_tol("X <- rA(X + PLE) (layers.1 = ple_layer_ids [2] stream injection) vs FP64", bf16_to_d(bx.as<uint16_t>(), ref_x.size()), ref_x,
              Tol{1.5e-2, 6e-3});
    const TolResult td = measure_tol(bf16_to_d(po.as<uint16_t>(), ref_ple.size()), ref_ple_d1, Tol{1.5e-2, 6e-3});
    report(!td.ok, "dilation 3 is observable (dilation-1 oracle rejected, rel_l2 = %.3e)", td.rel);
    {
        std::vector<uint16_t> cat(ring0);
        cat.insert(cat.end(), gn_gpu.begin(), gn_gpu.end());
        report(same_bytes(bro.as<uint16_t>(), cat.data() + size_t(R) * W, size_t(L) * W * 2),
               "ring_out == last 9 rows of (ring_in ++ Gn)");
    }
    // Sequential 1-row layer calls with ring carry == R-row call; partial commits via qw4_ring_commit (L = 9).
    std::vector<std::vector<uint16_t>> rings(R + 1);
    rings[0] = ring0;
    Buf ra = make_buf_from(ring0), rb = make_buf(size_t(L) * W * 2), x1 = make_buf_from(X);
    for (uint32_t r = 0; r < R; ++r) {
        const Buf& rin = (r % 2 == 0) ? ra : rb;
        const Buf& rout = (r % 2 == 0) ? rb : ra;
        REQUIRE_OK(run_frame([&](CudaStream& s) {
            return K().ple_layer(s, args(1, be.at(uint64_t(r) * D * 2, uint64_t(D) * 2),
                                        x1.at(uint64_t(r) * W * 2, uint64_t(W) * 2), rin.view(), rout.view(), {}));
        }));
        rings[r + 1] = download<uint16_t>(rout, size_t(L) * W);
    }
    report(same_bytes(x1.as<uint16_t>(), bx.as<uint16_t>(), X.size() * 2) &&
               same_bytes(rings[R].data(), bro.as<uint16_t>(), size_t(L) * W * 2),
           "rows-exact: R=8 PLE layer == 8 sequential 1-row steps (X + conv ring, 0-bit diff)");
    size_t bad = 0;
    for (uint32_t RR = 1; RR < R; ++RR) {
        Buf xr = make_buf_from(X), ro = make_buf(size_t(L) * W * 2);
        REQUIRE_OK(run_frame([&](CudaStream& s) {
            return K().ple_layer(s, args(RR, be.view(), xr.view(), br.view(), ro.view(), {}));
        }));
        bad += !same_bytes(xr.as<uint16_t>(), x1.as<uint16_t>(), size_t(RR) * W * 2) ||
               !same_bytes(ro.as<uint16_t>(), rings[RR].data(), size_t(L) * W * 2);
    }
    report(bad == 0, "rows-exact R=1..7 (X rows + ring) == sequential steps (%zu bad calls)", bad);
    size_t cbad = 0;
    for (uint32_t acc = 1; acc < R; ++acc) {
        Buf nr = make_buf(size_t(L) * W * 2);
        fill_sentinel(nr);
        REQUIRE_OK(run_frame([&](CudaStream& s) {
            RingCommitArgs a{br.view(), gn.view(), nr.view(), L, W, acc, W * 2, 0};
            return K().ring_commit(s, a);
        }));
        cbad += !same_bytes(nr.as<uint16_t>(), rings[acc].data(), size_t(L) * W * 2);
    }
    report(cbad == 0, "PLE ring commit(accepted = 1..7) == sequential ring after `accepted` steps (%zu diffs)", cbad);
}

// =========================================================================================================
// 7. Sampler
// =========================================================================================================
std::array<uint32_t, 4> philox_cpu(std::array<uint32_t, 4> c, std::array<uint32_t, 2> k) {
    for (int r = 0; r < 10; ++r) {
        const uint64_t p0 = uint64_t(0xD2511F53u) * c[0], p1 = uint64_t(0xCD9E8D57u) * c[2];
        c = std::array<uint32_t, 4>{{uint32_t(p1 >> 32) ^ c[1] ^ k[0], uint32_t(p1), uint32_t(p0 >> 32) ^ c[3] ^ k[1],
                                     uint32_t(p0)}};
        k[0] += 0x9E3779B9u;
        k[1] += 0xBB67AE85u;
    }
    return c;
}

void test_argmax() {
    std::printf("\n== qw4_argmax: greedy, lowest token id on exact ties, NaN never wins (V = 248,320) ==\n");
    const uint32_t V = 248320, R = 8;
    auto lg = rand_f32(size_t(R) * V, -10.0f, 10.0f);
    lg[size_t(0) * V + 1000] = 50.0f; lg[size_t(0) * V + 5] = 50.0f;           // tie -> 5
    lg[size_t(1) * V + 248319] = 60.0f;                                         // last id
    for (uint32_t i = 0; i < V; ++i) lg[size_t(2) * V + i] = 1.25f;              // all equal -> 0
    lg[size_t(3) * V + 77] = std::nanf(""); lg[size_t(3) * V + 78] = 40.0f; lg[size_t(3) * V + 200000] = 40.0f;
    lg[size_t(4) * V + 9] = 0.0f; lg[size_t(4) * V + 3] = -0.0f;
    for (uint32_t i = 0; i < V; ++i) lg[size_t(4) * V + i] = (i == 3 || i == 9) ? lg[size_t(4) * V + i] : -1.0f; // -0 == +0 -> 3
    Buf bl = make_buf_from(lg), bi = make_buf(R * 4), bv = make_buf(R * 4);
    fill_sentinel(bi);
    REQUIRE_OK(run_frame([&](CudaStream& s) {
        ArgmaxArgs a{bl.view(), bi.view(), bv.view(), R, V, 0};
        return K().argmax(s, a);
    }));
    size_t bad = 0;
    for (uint32_t r = 0; r < R; ++r) {
        int best = -1;
        float bv2 = 0;
        for (uint32_t i = 0; i < V; ++i) {
            const float v = lg[size_t(r) * V + i];
            if (std::isnan(v)) continue;
            if (best < 0 || v > bv2) {
                best = int(i);
                bv2 = v;
            }
        }
        bad += bi.as<int>()[r] != best;
    }
    const int* g = bi.as<int>();
    report(bad == 0, "argmax == CPU lowest-id oracle on all rows (%zu mismatches)", bad);
    report(g[0] == 5 && g[1] == 248319 && g[2] == 0 && g[3] == 78 && g[4] == 3,
           "edge rows: tie -> 5 (%d), last id (%d), all-equal -> 0 (%d), NaN skipped + tie -> 78 (%d), -0 == +0 -> 3 (%d)",
           g[0], g[1], g[2], g[3], g[4]);
}

// CPU part of test_philox (Random123 known-answer vectors; runs before the device probe).
void test_philox_cpu() {
    std::printf("\n== Philox4x32-10 [CPU part]: Random123 known-answer vectors ==\n");
    const auto k0 = philox_cpu({{0, 0, 0, 0}}, {{0, 0}});
    const auto k1 = philox_cpu({{0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu}}, {{0xFFFFFFFFu, 0xFFFFFFFFu}});
    const auto k2 = philox_cpu({{0x243F6A88u, 0x85A308D3u, 0x13198A2Eu, 0x03707344u}}, {{0xA4093822u, 0x299F31D0u}});
    report(k0 == std::array<uint32_t, 4>{{0x6627E8D5u, 0xE169C58Du, 0xBC57AC4Cu, 0x9B00DBD8u}} &&
               k1 == std::array<uint32_t, 4>{{0x408F276Du, 0x41C83B0Eu, 0xA20BC7C6u, 0x6D5451FDu}} &&
               k2 == std::array<uint32_t, 4>{{0xD16CFE09u, 0x94FDCCEBu, 0x5001E420u, 0x24126EA1u}},
           "CPU reference matches the 3 Random123 philox4x32-10 KAT vectors");
}

void test_philox() {
    std::printf("\n== Philox4x32-10: Random123 known-answer vectors, GPU == CPU ==\n");
    // (KAT check of the CPU reference: see test_philox_cpu, run before the device probe.)
    const uint32_t N = 4096;
    Buf o = make_buf(size_t(N) * 16), o2 = make_buf(size_t(N) * 16);
    fill_sentinel(o);
    const uint64_t key = 0x0123456789ABCDEFULL;
    REQUIRE_OK(run_frame([&](CudaStream& s) {
        PhiloxArgs a{o.view(), N, key, 1000, 7, 0xDEADBEEFu, 3};
        TRY_ST(K().philox_fill(s, a));
        a.out = o2.view();
        return K().philox_fill(s, a);
    }));
    size_t bad = 0;
    for (uint32_t i = 0; i < N; ++i) {
        const auto c = philox_cpu({{1000 + i, 7, 0xDEADBEEFu, 3}}, {{uint32_t(key), uint32_t(key >> 32)}});
        bad += !same_bytes(o.as<uint32_t>() + 4 * i, c.data(), 16);
    }
    report(bad == 0, "GPU qw4_philox_fill == CPU for 4096 counters (%zu mismatches)", bad);
    report(same_bytes(o.as<uint8_t>(), o2.as<uint8_t>(), size_t(N) * 16), "deterministic: repeated fill bit-identical");
}

double chi2(const std::vector<double>& cnt, const std::vector<double>& p, double n) {
    double x = 0;
    for (size_t i = 0; i < p.size(); ++i) x += (cnt[i] - n * p[i]) * (cnt[i] - n * p[i]) / (n * p[i]);
    return x;
}

void test_sampling() {
    std::printf("\n== qw4_sample (Philox Gumbel-max) + qw4_spec_verify_mode_b (zero-bias rejection sampling) ==\n");
    const uint32_t V = 8;
    const double crit = 24.32; // chi^2_{0.999}, 7 dof
    // Categorical sampling at T = 0.7.
    {
        const uint32_t N = 100000;
        const float T = 0.7f;
        std::vector<float> l = {1.0f, 0.5f, -0.25f, 2.0f, 0.0f, -1.0f, 1.5f, 0.25f};
        std::vector<float> lg(size_t(N) * V);
        for (uint32_t r = 0; r < N; ++r) std::memcpy(&lg[size_t(r) * V], l.data(), V * 4);
        Buf bl = make_buf_from(lg), a = make_buf(N * 4), b = make_buf(N * 4), c = make_buf(N * 4);
        REQUIRE_OK(run_frame([&](CudaStream& s) {
            SampleArgs sa{bl.view(), a.view(), N, V, 0, 0x1234ULL, 0, T, 0.0f};
            TRY_ST(K().sample(s, sa));
            sa.ids = b.view();
            TRY_ST(K().sample(s, sa));
            sa.ids = c.view(); sa.seed = 0x9999ULL;
            return K().sample(s, sa);
        }));
        std::vector<double> p(V), cnt(V, 0);
        double z = 0;
        for (uint32_t i = 0; i < V; ++i) z += (p[i] = std::exp(double(l[i]) / T));
        for (auto& v : p) v /= z;
        for (uint32_t r = 0; r < N; ++r) cnt[size_t(a.as<int>()[r])] += 1;
        const double x2 = chi2(cnt, p, N);
        report(x2 < crit, "categorical T=0.7: empirical == softmax(l/T) (chi^2 = %.2f < %.2f, N = %u)", x2, crit, N);
        report(same_bytes(a.as<int>(), b.as<int>(), N * 4), "same seed / counters -> bit-identical samples");
        size_t diff = 0;
        for (uint32_t r = 0; r < N; ++r) diff += a.as<int>()[r] != c.as<int>()[r];
        report(diff > N / 2, "different seed -> different samples (%zu/%u differ)", diff, N);
    }
    // Mode B with an adversarial draft distribution.
    const std::vector<double> p = {0.30, 0.25, 0.15, 0.10, 0.08, 0.06, 0.04, 0.02};
    const std::vector<double> q = {0.02, 0.04, 0.06, 0.08, 0.10, 0.15, 0.25, 0.30};
    const uint32_t N = 200000, R = 2;
    std::vector<float> logits(size_t(N) * R * V), qp(size_t(N) * V);
    for (uint32_t b = 0; b < N; ++b)
        for (uint32_t i = 0; i < V; ++i) {
            for (uint32_t r = 0; r < R; ++r) logits[(size_t(b) * R + r) * V + i] = float(std::log(p[i]));
            qp[size_t(b) * V + i] = float(q[i]);
        }
    std::mt19937_64 drng(0xD5AF7ULL);
    std::discrete_distribution<int> qd(q.begin(), q.end());
    std::vector<int> drafts(N);
    for (auto& d : drafts) d = qd(drng);
    Buf bl = make_buf_from(logits), bq = make_buf_from(qp), bd = make_buf_from(drafts);
    Buf bt = make_buf(size_t(N) * R * 4), bc = make_buf(N * 4), bt2 = make_buf(size_t(N) * R * 4), bc2 = make_buf(N * 4);
    fill_sentinel(bt);
    fill_sentinel(bc);
    fill_sentinel(bt2);
    fill_sentinel(bc2);
    REQUIRE_OK(run_frame([&](CudaStream& s) {
        ModeBArgs a{bl.view(), bq.view(), bd.view(), bt.view(), bc.view(), R, V, 0, 0, 0xC0FFEEULL, 1000, 1.0f, 0.0f, N};
        TRY_ST(K().spec_verify_mode_b(s, a));
        a.tokens = bt2.view(); a.count = bc2.view();
        return K().spec_verify_mode_b(s, a);
    }));
    std::vector<double> cnt(V, 0), bonus(V, 0);
    size_t accepted = 0, bad_count = 0;
    for (uint32_t b = 0; b < N; ++b) {
        const uint32_t c = bc.as<uint32_t>()[b];
        const int t0 = bt.as<int>()[size_t(b) * R];
        bad_count += (c != 1 && c != 2) || t0 < 0 || t0 >= int(V);
        if (bad_count) continue;
        cnt[size_t(t0)] += 1;
        if (c == 2) {
            ++accepted;
            bad_count += t0 != drafts[b];
            bonus[size_t(bt.as<int>()[size_t(b) * R + 1])] += 1;
        } else {
            bad_count += bt.as<int>()[size_t(b) * R + 1] != -1; // slot past count must be -1
        }
    }
    report(bad_count == 0, "outputs well-formed (count in {1, 2}, accepted token == draft, slots past count == -1)");
    const double x2 = chi2(cnt, p, N);
    report(x2 < crit, "Mode B emitted-token distribution == target p under adversarial q (chi^2 = %.2f < %.2f, N = %u)", x2,
           crit, N);
    // Discriminating power: resampling from p (instead of the residual) is biased.
    {
        double rej = 0;
        std::vector<double> bias(V, 0);
        for (uint32_t i = 0; i < V; ++i) {
            const double a = std::min(1.0, p[i] / q[i]);
            bias[i] += q[i] * a;
            rej += q[i] * (1 - a);
        }
        double ex = 0;
        for (uint32_t i = 0; i < V; ++i) {
            bias[i] += rej * p[i];
            ex += N * (bias[i] - p[i]) * (bias[i] - p[i]) / p[i];
        }
        report(ex > 100 * crit, "test is discriminating: a biased resample-from-p scheme would score chi^2 ~ %.0f", ex);
    }
    double acc_exp = 0;
    for (uint32_t i = 0; i < V; ++i) acc_exp += q[i] * std::min(1.0, p[i] / q[i]);
    const double sd = std::sqrt(N * acc_exp * (1 - acc_exp));
    report(std::fabs(double(accepted) - N * acc_exp) < 5 * sd, "acceptance rate %.4f == sum_d q min(1, p/q) = %.4f (+-5 sd)",
           double(accepted) / N, acc_exp);
    double nb = 0;
    for (auto v : bonus) nb += v;
    const double xb = chi2(bonus, p, nb);
    report(xb < crit, "bonus token after full acceptance ~ p_K (chi^2 = %.2f)", xb);
    report(same_bytes(bt.as<int>(), bt2.as<int>(), size_t(N) * R * 4) && same_bytes(bc.as<uint32_t>(), bc2.as<uint32_t>(), N * 4),
           "Philox-seeded Mode B is deterministic (repeat bit-identical)");
    // Exact accept rule: recompute u = (x >> 9) 2^-23 + 2^-24 from Philox (pos0 + r, b, 0, 'ACCP') on the CPU and
    // check accept <=> p > 0 && (p >= q || u q < p) per sequence (q = max(q, 0), NaN -> 0). Decisions within 1e-5
    // relative of the boundary (where the GPU's FP32 softmax vs the CPU's FP64 p could legitimately flip) are counted
    // separately, not as failures; p == 0 decisions are exact and always checked.
    // CUDA deviations from the .mm: (1) the .mm's 24-bit form (x >> 8) 2^-24 + 2^-25 rounds to 1.0f in FP32 at the
    // top of the lattice (Gumbel noise = +inf); qw4_u01 uses the exactly representable 23-bit lattice instead.
    // (2) the p > 0 accept guard (the Metal rule accepts a p = 0 draft when q = 0), matching st_sample_mode_b.
    {
        size_t decisive_bad = 0, ambiguous = 0;
        for (uint32_t b = 0; b < N && bad_count == 0; ++b) {
            const int d = drafts[b];
            const uint32_t x = philox_cpu({{1000u, b, 0u, 0x41434350u}}, {{0xC0FFEEu, 0u}})[0];
            const double u = double(x >> 9) * std::ldexp(1.0, -23) + std::ldexp(1.0, -24);
            const double qraw = double(float(q[size_t(d)]));
            const double pd = p[size_t(d)], qdv = (std::isnan(qraw) || qraw < 0.0) ? 0.0 : qraw;
            const bool want = pd > 0.0 && (pd >= qdv || u * qdv < pd);
            const bool got = bc.as<uint32_t>()[b] == 2;
            if (pd > 0.0 && std::fabs(u * qdv - pd) <= 1e-5 * pd) {
                ++ambiguous;
                continue;
            }
            decisive_bad += want != got;
        }
        report(bad_count == 0 && decisive_bad == 0,
               "accept decisions == CPU Philox u (23-bit interior lattice) under p > 0 && (p >= q || u q < p) for all %u sequences "
               "(%zu mismatches, %zu boundary-ambiguous skipped)", N, decisive_bad, ambiguous);
    }
    // p_d >= q_d must always accept.
    {
        const uint32_t M = 20000;
        std::vector<int> d0(M, 0); // p0 = 0.30 >= q0 = 0.02
        std::vector<int> d2(M, 2); // p2 = 0.15 >= q2 = 0.06
        Buf b0 = make_buf_from(d0), b2 = make_buf_from(d2), t0 = make_buf(size_t(M) * R * 4), c0 = make_buf(M * 4);
        Buf t2 = make_buf(size_t(M) * R * 4), c2 = make_buf(M * 4);
        REQUIRE_OK(run_frame([&](CudaStream& s) {
            ModeBArgs a{bl.view(), bq.view(), b0.view(), t0.view(), c0.view(), R, V, 0, 0, 0xABCULL, 0, 1.0f, 0.0f, M};
            TRY_ST(K().spec_verify_mode_b(s, a));
            a.drafts = b2.view(); a.tokens = t2.view(); a.count = c2.view();
            return K().spec_verify_mode_b(s, a);
        }));
        size_t rej = 0;
        for (uint32_t b = 0; b < M; ++b) {
            rej += c0.as<uint32_t>()[b] != 2 || t0.as<int>()[size_t(b) * R] != 0;
            rej += c2.as<uint32_t>()[b] != 2 || t2.as<int>()[size_t(b) * R] != 2;
        }
        report(rej == 0, "p(d) >= q(d) -> always accepted (%zu rejections in %u trials)", rej, 2 * M);
    }
    // Multi-draft (K = 3) chain: well-formed and deterministic.
    {
        const uint32_t M = 5000, R4 = 4;
        std::vector<float> l4(size_t(M) * R4 * V), q4(size_t(M) * (R4 - 1) * V);
        for (size_t i = 0; i < l4.size(); ++i) l4[i] = float(std::log(p[i % V]));
        for (size_t i = 0; i < q4.size(); ++i) q4[i] = float(q[i % V]);
        std::vector<int> d4(size_t(M) * (R4 - 1));
        for (auto& d : d4) d = qd(drng);
        Buf bl4 = make_buf_from(l4), bq4 = make_buf_from(q4), bd4 = make_buf_from(d4);
        Buf t = make_buf(size_t(M) * R4 * 4), c = make_buf(M * 4), tt = make_buf(size_t(M) * R4 * 4), cc = make_buf(M * 4);
        fill_sentinel(t);
        fill_sentinel(tt);
        REQUIRE_OK(run_frame([&](CudaStream& s) {
            ModeBArgs a{bl4.view(), bq4.view(), bd4.view(), t.view(), c.view(), R4, V, 0, 0, 0x77ULL, 50, 1.0f, 0.0f, M};
            TRY_ST(K().spec_verify_mode_b(s, a));
            a.tokens = tt.view(); a.count = cc.view();
            return K().spec_verify_mode_b(s, a);
        }));
        size_t bad = 0;
        for (uint32_t b = 0; b < M; ++b) {
            const uint32_t n = c.as<uint32_t>()[b];
            bad += n < 1 || n > R4;
            for (uint32_t i = 0; i + 1 < n && n <= R4; ++i) bad += t.as<int>()[size_t(b) * R4 + i] != d4[size_t(b) * 3 + i];
            for (uint32_t i = n; i < R4; ++i) bad += t.as<int>()[size_t(b) * R4 + i] != -1;
        }
        report(bad == 0 && same_bytes(t.as<int>(), tt.as<int>(), size_t(M) * R4 * 4) &&
                   same_bytes(c.as<uint32_t>(), cc.as<uint32_t>(), M * 4),
               "K = 3 draft chain: accepted prefix == drafts, 1 <= emitted <= 4, tail == -1, deterministic");
    }
}

// =========================================================================================================
// 13. R == 1 specialized decode kernels vs R in {2, 4, 8} 0-bit-diff G0 parity
// =========================================================================================================
void test_r1_parity() {
    std::printf("\n== R == 1 vs R in {2, 4, 8} 0-bit-diff G0 parity (bf16_gemv + nvfp4) ==\n");
    std::mt19937_64 rng(0x5231504152495459ULL);
    auto rbf16 = [&](size_t n, float lo, float hi) {
        std::uniform_real_distribution<float> d(lo, hi);
        std::vector<uint16_t> v(n);
        for (auto& x : v) x = f2bf(d(rng));
        return v;
    };
    auto rbytes = [&](size_t n) {
        std::vector<uint8_t> v(n);
        std::uniform_int_distribution<int> d(0, 255);
        for (auto& b : v) b = uint8_t(d(rng));
        return v;
    };
    auto re4m3_finite = [&](size_t n) {
        std::vector<uint8_t> v(n);
        std::uniform_int_distribution<int> s(0, 1), e(0, 14), m(0, 7);
        for (auto& b : v) b = uint8_t((s(rng) << 7) | (e(rng) << 3) | m(rng));
        return v;
    };

    // 1. qw4_bf16_gemv_r1 & qw4_bf16_gemv_smalln_r1 vs R in {2, 4, 8}
    {
        struct Shape { uint32_t N, Kd, xs_pad, ys_pad; };
        const Shape shapes[] = {
            {32,   2048, 0,  0},   // smalln, K <= 4096
            {256,  4096, 8,  4},   // smalln, K == 4096, padded strides
            {512,  8192, 16, 8},   // smalln, K == 8192
            {17,   1024, 0,  0},   // smalln, non-multiple-of-8 N
            {513,  2048, 8,  5},   // largen, K <= 4096 (SMEM x), tail warp
            {1024, 512,  0,  0},   // largen, K < 1024 (SMEM x)
            {2048, 4096, 8,  0},   // largen, K == 4096 (SMEM x boundary)
            {260,  8192, 0,  0},   // largen? no, 260 <= 512 && 8192 >= 1024 => smalln
            {520,  8192, 16, 4},   // largen, K > 4096 (no SMEM fallback)
            {19,   256,  0,  0},   // largen, K < 1024, tail warps
        };
        const uint32_t Rs[] = {2, 4, 8};
        size_t cases = 0, bad_y = 0, bad_hc = 0, sentinels = 0;

        for (const auto& sh : shapes) {
            const uint32_t Rmax = 8, xs = sh.Kd + sh.xs_pad, ys = sh.N + sh.ys_pad;
            const uint32_t hc_count = 4, hs = hc_count * sh.N + 8, is = hc_count + 2;
            const float ws = 1.5f / std::sqrt(float(sh.Kd));
            auto w = rbf16(size_t(sh.N) * sh.Kd, -ws, ws);
            auto x = rbf16(size_t(Rmax) * xs, -2.0f, 2.0f);
            auto hc_init = rbf16(size_t(Rmax) * hs, -1.0f, 1.0f);
            auto hc_inj = rbf16(size_t(Rmax) * is, -0.5f, 0.5f);
            Buf bw = make_buf_from(w), bx = make_buf_from(x), binj = make_buf_from(hc_inj);

            for (int mode = 0; mode < 3; ++mode) {
                const bool out_f32 = (mode == 1);
                const bool hc_fuse = (mode == 2);
                const uint32_t eb = out_f32 ? 4u : 2u;

                Buf y1 = make_buf(size_t(ys) * eb), hc1 = make_buf_from(hc_init);
                fill_sentinel(y1);
                REQUIRE_OK(run_frame([&](CudaStream& s) {
                    Bf16GemvArgs a;
                    a.x = bx.view(); a.w = bw.view(); a.y = y1.view();
                    a.rows = 1; a.n = sh.N; a.k = sh.Kd; a.x_stride = xs; a.y_stride = ys;
                    a.out_f32 = out_f32; a.hc_fuse = hc_fuse; a.hc_count = hc_count;
                    a.hc_row_stride = hs; a.inj_stride = is;
                    if (hc_fuse) { a.hc_x = hc1.view(); a.hc_inj = binj.view(); }
                    return K().bf16_gemv(s, a);
                }));
                if (out_f32) sentinels += count_sentinel_u32(y1.as<uint32_t>(), sh.N);
                else sentinels += count_sentinel_u16(y1.as<uint16_t>(), sh.N);

                for (uint32_t RR : Rs) {
                    ++cases;
                    Buf yR = make_buf(size_t(RR) * ys * eb), hcR = make_buf_from(hc_init);
                    fill_sentinel(yR);
                    REQUIRE_OK(run_frame([&](CudaStream& s) {
                        Bf16GemvArgs a;
                        a.x = bx.view(); a.w = bw.view(); a.y = yR.view();
                        a.rows = RR; a.n = sh.N; a.k = sh.Kd; a.x_stride = xs; a.y_stride = ys;
                        a.out_f32 = out_f32; a.hc_fuse = hc_fuse; a.hc_count = hc_count;
                        a.hc_row_stride = hs; a.inj_stride = is;
                        if (hc_fuse) { a.hc_x = hcR.view(); a.hc_inj = binj.view(); }
                        return K().bf16_gemv(s, a);
                    }));
                    if (!same_bytes(y1.as<uint8_t>(), yR.as<uint8_t>(), size_t(sh.N) * eb)) ++bad_y;
                    if (hc_fuse && !same_bytes(hc1.as<uint16_t>(), hcR.as<uint16_t>(), size_t(hc_count) * sh.N * 2)) ++bad_hc;
                }
            }
        }
        report(sentinels == 0 && bad_y == 0 && bad_hc == 0,
               "bf16_gemv R=1 vs R={2,4,8} across %zu cases (smalln/largen, K=256..8192, f32/hc_fuse): "
               "%zu bad_y, %zu bad_hc, %zu sentinels",
               cases, bad_y, bad_hc, sentinels);
    }

    // 2. nvfp4_gemv_exact R=1 vs R in {2, 4, 8} (incl. -0 nibbles, E4M3 subnormals, negative scales, 4B align, K>4096)
    {
        namespace nv = stator::qwen4::nvfp4;
        struct NvShape { uint32_t N, Kd, x_off_b, w_off_b; };
        const NvShape shapes[] = {
            {19,  256,  0, 0},  // vec + tail warps
            {256, 512,  0, 0},  // vec SMEM
            {513, 2048, 4, 0},  // vec non-16B 4B-aligned x
            {128, 4096, 0, 0},  // vec SMEM boundary
            {64,  8192, 0, 0},  // vec K > 4096 (no SMEM)
            {17,  256,  0, 1},  // unaligned w => 64-col scalar fallback
            {33,  192,  4, 0},  // K % 256 != 0 => 64-col scalar fallback
        };
        const uint32_t Rs[] = {2, 4, 8};
        size_t cases = 0, bad_y = 0, bad_hc = 0, sentinels = 0;

        for (const auto& sh : shapes) {
            const uint32_t Rmax = 8, xs = sh.Kd + 2, ys = sh.N + 3;
            const uint32_t hc_count = 4, hs = hc_count * sh.N + 4, is = hc_count + 1;
            auto w = rbytes(sh.w_off_b + size_t(sh.N) * (sh.Kd / 2));
            // Inject explicit -0 (0x8) and +0 (0x0) nibbles in the first 256 bytes so -0 scrub is exercised.
            for (size_t i = sh.w_off_b; i < std::min(w.size(), size_t(sh.w_off_b + 128)); i += 4) {
                w[i] = uint8_t((i & 4) ? 0x88u : 0x08u);
            }
            auto sb = re4m3_finite(size_t(sh.N) * (sh.Kd / 16));
            // Inject negative zero, subnormal, and negative scales into early blocks.
            if (sb.size() >= 8) {
                sb[0] = 0x80; sb[1] = 0x81; sb[2] = 0x01; sb[3] = 0x87;
                sb[4] = 0xFE; sb[5] = 0x7E; sb[6] = 0x00; sb[7] = 0x88;
            }
            auto x = rbf16(sh.x_off_b / 2 + size_t(Rmax) * xs, -2.0f, 2.0f);
            auto hc_init = rbf16(size_t(Rmax) * hs, -1.0f, 1.0f);
            auto hc_inj = rbf16(size_t(Rmax) * is, -0.5f, 0.5f);
            std::vector<float> st_vec = {0.125f};
            Buf bw = make_buf_from(w), bsb = make_buf_from(sb), bst = make_buf_from(st_vec);
            Buf bx = make_buf_from(x), binj = make_buf_from(hc_inj);

            for (int mode = 0; mode < 3; ++mode) {
                const bool out_f32 = (mode == 1);
                const bool hc_fuse = (mode == 2);
                const uint32_t eb = out_f32 ? 4u : 2u;

                Buf y1 = make_buf(size_t(ys) * eb), hc1 = make_buf_from(hc_init);
                fill_sentinel(y1);
                REQUIRE_OK(run_frame([&](CudaStream& s) {
                    nv::Nvfp4GemvArgs a;
                    a.x = bx.from(sh.x_off_b); a.w = bw.from(sh.w_off_b); a.s_block = bsb.view();
                    if (mode != 0) a.s_tensor = bst.view();
                    a.tensor_scale = 0.25f;
                    a.y = y1.view(); a.rows = 1; a.n = sh.N; a.k = sh.Kd; a.x_stride = xs; a.y_stride = ys;
                    a.out_f32 = out_f32; a.hc_fuse = hc_fuse; a.hc_count = hc_count;
                    a.hc_row_stride = hs; a.inj_stride = is;
                    if (hc_fuse) { a.hc_x = hc1.view(); a.hc_inj = binj.view(); }
                    return nv::nvfp4_gemv_exact(s, a);
                }));
                if (out_f32) sentinels += count_sentinel_u32(y1.as<uint32_t>(), sh.N);
                else sentinels += count_sentinel_u16(y1.as<uint16_t>(), sh.N);

                for (uint32_t RR : Rs) {
                    ++cases;
                    Buf yR = make_buf(size_t(RR) * ys * eb), hcR = make_buf_from(hc_init);
                    fill_sentinel(yR);
                    REQUIRE_OK(run_frame([&](CudaStream& s) {
                        nv::Nvfp4GemvArgs a;
                        a.x = bx.from(sh.x_off_b); a.w = bw.from(sh.w_off_b); a.s_block = bsb.view();
                        if (mode != 0) a.s_tensor = bst.view();
                        a.tensor_scale = 0.25f;
                        a.y = yR.view(); a.rows = RR; a.n = sh.N; a.k = sh.Kd; a.x_stride = xs; a.y_stride = ys;
                        a.out_f32 = out_f32; a.hc_fuse = hc_fuse; a.hc_count = hc_count;
                        a.hc_row_stride = hs; a.inj_stride = is;
                        if (hc_fuse) { a.hc_x = hcR.view(); a.hc_inj = binj.view(); }
                        return nv::nvfp4_gemv_exact(s, a);
                    }));
                    if (!same_bytes(y1.as<uint8_t>(), yR.as<uint8_t>(), size_t(sh.N) * eb)) ++bad_y;
                    if (hc_fuse && !same_bytes(hc1.as<uint16_t>(), hcR.as<uint16_t>(), size_t(hc_count) * sh.N * 2)) ++bad_hc;
                }
            }
        }
        report(sentinels == 0 && bad_y == 0 && bad_hc == 0,
               "nvfp4_gemv_exact R=1 vs R={2,4,8} across %zu cases (PTX/-0/subnormal/4B/unaligned): "
               "%zu bad_y, %zu bad_hc, %zu sentinels",
               cases, bad_y, bad_hc, sentinels);
    }

    // 3. nvfp4_moe_gate_up_exact & nvfp4_moe_down_exact R=1 vs R in {2, 4, 8}
    {
        namespace nv = stator::qwen4::nvfp4;
        struct MoeShape { uint32_t E, D, I, topk, x_off_b, h_off_b; };
        const MoeShape shapes[] = {
            {8, 2048, 512, 8, 0, 0},  // Qwen4-35B routed geometry (16B aligned, fused gate+up)
            {4, 256,  256, 2, 4, 4},  // 4B-only aligned x & h
            {4, 192,  64,  2, 0, 0},  // non-256-multiple D/I fallback
        };
        const uint32_t Rs[] = {2, 4, 8};
        size_t cases = 0, bad_h = 0, bad_y = 0;

        for (const auto& sh : shapes) {
            const uint32_t Rmax = 8;
            nv::Nvfp4ExpertWeights ew;
            ew.n_experts = sh.E; ew.d_model = sh.D; ew.d_ff = sh.I;
            const size_t wgu_n = size_t(sh.E) * sh.I * (sh.D / 2);
            const size_t sgu_n = size_t(sh.E) * sh.I * (sh.D / 16);
            const size_t wdn_n = size_t(sh.E) * sh.D * (sh.I / 2);
            const size_t sdn_n = size_t(sh.E) * sh.D * (sh.I / 16);

            auto wg = rbytes(wgu_n), wu = rbytes(wgu_n), wd = rbytes(wdn_n);
            auto sg = re4m3_finite(sgu_n), su = re4m3_finite(sgu_n), sd = re4m3_finite(sdn_n);
            auto stg = rand_f32(sh.E, 0.05f, 0.25f), stu = rand_f32(sh.E, 0.05f, 0.25f), stdn = rand_f32(sh.E, 0.05f, 0.25f);
            Buf bwg = make_buf_from(wg), bwu = make_buf_from(wu), bwd = make_buf_from(wd);
            Buf bsg = make_buf_from(sg), bsu = make_buf_from(su), bsd = make_buf_from(sd);
            Buf bstg = make_buf_from(stg), bstu = make_buf_from(stu), bstd = make_buf_from(stdn);
            ew.w_gate = bwg.view(); ew.s_gate_block = bsg.view(); ew.s_gate_tensor = bstg.view();
            ew.w_up   = bwu.view(); ew.s_up_block   = bsu.view(); ew.s_up_tensor   = bstu.view();
            ew.w_down = bwd.view(); ew.s_down_block = bsd.view(); ew.s_down_tensor = bstd.view();

            const uint32_t xs = sh.D + 2;
            auto x = rbf16(sh.x_off_b / 2 + size_t(Rmax) * xs, -1.5f, 1.5f);
            auto wts = rbf16(size_t(Rmax) * sh.topk, 0.05f, 0.4f);
            std::vector<int32_t> ids(size_t(Rmax) * sh.topk);
            for (uint32_t r = 0; r < Rmax; ++r) {
                for (uint32_t s = 0; s < sh.topk; ++s) {
                    ids[size_t(r) * sh.topk + s] = int32_t((r * 3u + s) % sh.E);
                }
            }
            Buf bx = make_buf_from(x), bwts = make_buf_from(wts), bids = make_buf_from(ids);

            // Compute union for R=1 and R=RR via K().moe_union.
            Buf u1_ids = make_buf(size_t(sh.topk) * 4), u1_cnt = make_buf(4);
            Buf h1 = make_buf(sh.h_off_b + size_t(sh.topk) * sh.I * 2);
            Buf y1 = make_buf(size_t(sh.topk) * sh.D * 2);
            REQUIRE_OK(run_frame([&](CudaStream& s) {
                MoeUnionArgs ua{bids.view(), u1_ids.view(), u1_cnt.view(), 1, sh.topk, sh.E};
                TRY_ST(K().moe_union(s, ua));
                nv::Nvfp4MoeGateUpArgs gu{bx.from(sh.x_off_b), bids.view(), u1_ids.view(), u1_cnt.view(),
                                          h1.from(sh.h_off_b), ew, 1, sh.topk, xs};
                TRY_ST(nv::nvfp4_moe_gate_up_exact(s, gu));
                nv::Nvfp4MoeDownArgs dn{h1.from(sh.h_off_b), bids.view(), bwts.view(), u1_ids.view(), u1_cnt.view(),
                                        y1.view(), ew, 1, sh.topk};
                return nv::nvfp4_moe_down_exact(s, dn);
            }));

            for (uint32_t RR : Rs) {
                ++cases;
                Buf uR_ids = make_buf(size_t(RR) * sh.topk * 4), uR_cnt = make_buf(4);
                Buf hR = make_buf(sh.h_off_b + size_t(RR) * sh.topk * sh.I * 2);
                Buf yR = make_buf(size_t(RR) * sh.topk * sh.D * 2);
                REQUIRE_OK(run_frame([&](CudaStream& s) {
                    MoeUnionArgs ua{bids.view(), uR_ids.view(), uR_cnt.view(), RR, sh.topk, sh.E};
                    TRY_ST(K().moe_union(s, ua));
                    nv::Nvfp4MoeGateUpArgs gu{bx.from(sh.x_off_b), bids.view(), uR_ids.view(), uR_cnt.view(),
                                              hR.from(sh.h_off_b), ew, RR, sh.topk, xs};
                    TRY_ST(nv::nvfp4_moe_gate_up_exact(s, gu));
                    nv::Nvfp4MoeDownArgs dn{hR.from(sh.h_off_b), bids.view(), bwts.view(), uR_ids.view(), uR_cnt.view(),
                                            yR.view(), ew, RR, sh.topk};
                    return nv::nvfp4_moe_down_exact(s, dn);
                }));
                if (!same_bytes(h1.from(sh.h_off_b).host_ptr, hR.from(sh.h_off_b).host_ptr,
                                size_t(sh.topk) * sh.I * 2)) {
                    ++bad_h;
                }
                if (!same_bytes(y1.as<uint16_t>(), yR.as<uint16_t>(), size_t(sh.topk) * sh.D * 2)) {
                    ++bad_y;
                }
            }
        }
        report(bad_h == 0 && bad_y == 0,
               "nvfp4_moe_{gate_up,down}_exact R=1 vs R={2,4,8} across %zu cases: %zu bad_h, %zu bad_y",
               cases, bad_h, bad_y);
    }
}

void test_fp8row_parity() {
    std::printf("\n== qw4_fp8row_{exact,mma}: R=1..8 parity, FP64 oracle, cuBLASLt MMA + HcWrite + CUDA Graph ==\n");
    namespace f8 = stator::qwen4::fp8row;
    auto rbytes = [](size_t n) {
        std::vector<uint8_t> v(n);
        for (auto& b : v) b = rand_e4m3(9);
        return v;
    };
    auto rbf16 = [](size_t n, float lo, float hi) { return rand_bf16(n, lo, hi); };

    // 1. Exact GEMV vs FP64 dequant oracle + single rounding + fused HcWrite == unfused hc_write
    {
        struct OracleShape { uint32_t N, Kd; const char* tag; };
        const OracleShape shapes[] = {
            {256,  8192, "smalln K>4096"},
            {512,  2048, "smalln K<=4096"},
            {1000, 2048, "largen K<=4096"},
            {256,  256,  "largen small K"},
        };
        for (const auto& sh : shapes) {
            const uint32_t R = 8, hc_count = 4;
            auto w = rbytes(size_t(sh.N) * sh.Kd);
            // Inject edge E4M3 codes (-0, min subnormal, negative subnormal, +-448).
            if (w.size() >= 16) {
                w[0] = 0x80; w[1] = 0x01; w[2] = 0x81; w[3] = 0x7E; w[4] = 0xFE; w[5] = 0x00;
            }
            std::vector<float> rs(sh.N);
            for (uint32_t n = 0; n < sh.N; ++n) {
                const float mag = std::ldexp(urand(0.5f, 1.0f), irand(-9, -2));
                rs[n] = (n & 1u) ? -mag : mag;
            }
            auto x = rbf16(size_t(R) * sh.Kd, -1.5f, 1.5f);
            auto hc_init = rbf16(size_t(R) * hc_count * sh.N, -1.0f, 1.0f);
            auto hc_inj = rbf16(size_t(R) * hc_count, -0.5f, 0.5f);
            Buf bw = make_buf_from(w), brs = make_buf_from(rs), bx = make_buf_from(x), binj = make_buf_from(hc_inj);
            Buf yb = make_buf(size_t(R) * sh.N * 2), yf = make_buf(size_t(R) * sh.N * 4);
            Buf hc_fused = make_buf_from(hc_init), hc_unfused = make_buf_from(hc_init);
            fill_sentinel(yb);
            fill_sentinel(yf);
            REQUIRE_OK(run_frame([&](CudaStream& s) {
                f8::Fp8RowGemvArgs a;
                a.x = bx.view(); a.w = bw.view(); a.row_scale = brs.view(); a.y = yf.view();
                a.rows = R; a.n = sh.N; a.k = sh.Kd; a.out_f32 = true;
                TRY_ST(f8::fp8row_gemv_exact(s, a));

                a.y = yb.view(); a.out_f32 = false; a.hc_fuse = true; a.hc_count = hc_count;
                a.hc_x = hc_fused.view(); a.hc_inj = binj.view();
                TRY_ST(f8::fp8row_gemv_exact(s, a));

                HcWriteArgs hw{hc_unfused.view(), yb.view(), binj.view(), R, sh.N, hc_count, 0, 0, 0};
                return K().hc_write(s, hw);
            }));

            std::vector<double> ref(size_t(R) * sh.N);
            for (uint32_t r = 0; r < R; ++r) {
                for (uint32_t n = 0; n < sh.N; ++n) {
                    double acc = 0.0;
                    for (uint32_t k = 0; k < sh.Kd; ++k) {
                        acc += e4m3_to_double(w[size_t(n) * sh.Kd + k]) * bf2f(x[size_t(r) * sh.Kd + k]);
                    }
                    ref[size_t(r) * sh.N + n] = acc * double(rs[n]);
                }
            }
            const size_t sent = count_sentinel_u16(yb.as<uint16_t>(), size_t(R) * sh.N) +
                                count_sentinel_u32(yf.as<uint32_t>(), size_t(R) * sh.N);
            report(sent == 0, "fp8row_gemv_exact %s (N=%u K=%u): no surviving sentinel", sh.tag, sh.N, sh.Kd);
            char nm[160];
            std::snprintf(nm, sizeof nm, "fp8row_gemv_exact %s BF16 vs FP64 oracle", sh.tag);
            check_tol(nm, bf16_to_d(yb.as<uint16_t>(), size_t(R) * sh.N), ref, Tol{1.5e-2, 2e-3});
            std::snprintf(nm, sizeof nm, "fp8row_gemv_exact %s F32 vs FP64 oracle", sh.tag);
            check_tol(nm, f32_to_d(yf.as<float>(), size_t(R) * sh.N), ref, Tol{1e-5, 1e-5});
            size_t mism = 0;
            for (size_t i = 0; i < size_t(R) * sh.N; ++i) mism += (yb.as<uint16_t>()[i] != f2bf(yf.as<float>()[i]));
            const bool hc_ok = same_bytes(hc_fused.as<uint16_t>(), hc_unfused.as<uint16_t>(),
                                          size_t(R) * hc_count * sh.N * 2);
            report(mism == 0 && hc_ok,
                   "fp8row_gemv_exact %s: BF16 == rA(F32) (%zu diffs) & fused HcWrite == unfused (%s)",
                   sh.tag, mism, hc_ok ? "exact" : "DIFF");
        }
    }

    // 2. R=1 vs R={2,4,8} bitwise parity (`memcmp == 0`) + chunked (rows=19)
    {
        struct Shape { uint32_t N, Kd; };
        const Shape shapes[] = {
            {256,  8192},  // smalln, K > 4096
            {512,  2048},  // smalln, K <= 4096
            {32,   1024},  // smalln boundary
            {256,  256},   // largen, small K
            {1000, 2048},  // largen, tail warps
            {64,   8192},  // largen, K > 4096 (no SMEM)
        };
        const uint32_t Rs[] = {2, 4, 8};
        size_t cases = 0, bad_y = 0, bad_hc = 0, sentinels = 0;

        for (const auto& sh : shapes) {
            const uint32_t Rmax = 8, xs = sh.Kd + 8, ys = sh.N + 4;
            const uint32_t hc_count = 4, hs = hc_count * sh.N + 4, is = hc_count + 1;
            auto w = rbytes(size_t(sh.N) * sh.Kd);
            auto rs = rand_f32(sh.N, -0.25f, 0.25f);
            auto x = rbf16(size_t(Rmax) * xs, -1.5f, 1.5f);
            auto hc_init = rbf16(size_t(Rmax) * hs, -1.0f, 1.0f);
            auto hc_inj = rbf16(size_t(Rmax) * is, -0.5f, 0.5f);
            Buf bw = make_buf_from(w), brs = make_buf_from(rs), bx = make_buf_from(x), binj = make_buf_from(hc_inj);

            for (int mode = 0; mode < 3; ++mode) {
                const bool out_f32 = (mode == 1);
                const bool hc_fuse = (mode == 2);
                const uint32_t eb = out_f32 ? 4u : 2u;

                Buf y1 = make_buf(size_t(ys) * eb), hc1 = make_buf_from(hc_init);
                fill_sentinel(y1);
                REQUIRE_OK(run_frame([&](CudaStream& s) {
                    f8::Fp8RowGemvArgs a;
                    a.x = bx.view(); a.w = bw.view(); a.row_scale = brs.view(); a.y = y1.view();
                    a.rows = 1; a.n = sh.N; a.k = sh.Kd; a.x_stride = xs; a.y_stride = ys;
                    a.out_f32 = out_f32; a.hc_fuse = hc_fuse; a.hc_count = hc_count;
                    a.hc_row_stride = hs; a.inj_stride = is;
                    if (hc_fuse) { a.hc_x = hc1.view(); a.hc_inj = binj.view(); }
                    return f8::fp8row_gemv_exact(s, a);
                }));
                if (out_f32) sentinels += count_sentinel_u32(y1.as<uint32_t>(), sh.N);
                else sentinels += count_sentinel_u16(y1.as<uint16_t>(), sh.N);

                for (uint32_t RR : Rs) {
                    ++cases;
                    Buf yR = make_buf(size_t(RR) * ys * eb), hcR = make_buf_from(hc_init);
                    fill_sentinel(yR);
                    REQUIRE_OK(run_frame([&](CudaStream& s) {
                        f8::Fp8RowGemvArgs a;
                        a.x = bx.view(); a.w = bw.view(); a.row_scale = brs.view(); a.y = yR.view();
                        a.rows = RR; a.n = sh.N; a.k = sh.Kd; a.x_stride = xs; a.y_stride = ys;
                        a.out_f32 = out_f32; a.hc_fuse = hc_fuse; a.hc_count = hc_count;
                        a.hc_row_stride = hs; a.inj_stride = is;
                        if (hc_fuse) { a.hc_x = hcR.view(); a.hc_inj = binj.view(); }
                        return f8::fp8row_gemv_exact(s, a);
                    }));
                    if (std::memcmp(y1.as<uint8_t>(), yR.as<uint8_t>(), size_t(sh.N) * eb) != 0) ++bad_y;
                    if (hc_fuse && std::memcmp(hc1.as<uint16_t>(), hcR.as<uint16_t>(), size_t(hc_count) * sh.N * 2) != 0) {
                        ++bad_hc;
                    }
                }
            }
        }
        report(sentinels == 0 && bad_y == 0 && bad_hc == 0,
               "fp8row_gemv_exact R=1 vs R={2,4,8} across %zu cases (smalln/largen, K=256..8192, f32/hc_fuse): "
               "%zu bad_y, %zu bad_hc, %zu sentinels",
               cases, bad_y, bad_hc, sentinels);

        // Chunked wrapper (rows = 19 = 8 + 8 + 3) vs 19 single-row calls.
        {
            const uint32_t R = 19, N = 256, Kd = 1024;
            auto w = rbytes(size_t(N) * Kd);
            auto rs = rand_f32(N, -0.2f, 0.2f);
            auto x = rbf16(size_t(R) * Kd, -1.5f, 1.5f);
            Buf bw = make_buf_from(w), brs = make_buf_from(rs), bx = make_buf_from(x);
            Buf yc = make_buf(size_t(R) * N * 2), y1s = make_buf(size_t(R) * N * 2);
            fill_sentinel(yc);
            REQUIRE_OK(run_frame([&](CudaStream& s) {
                f8::Fp8RowGemvArgs a;
                a.x = bx.view(); a.w = bw.view(); a.row_scale = brs.view(); a.y = yc.view();
                a.rows = R; a.n = N; a.k = Kd;
                TRY_ST(f8::fp8row_gemv_exact_chunked(s, a));
                for (uint32_t r = 0; r < R; ++r) {
                    f8::Fp8RowGemvArgs a1 = a;
                    a1.x = bx.at(uint64_t(r) * Kd * 2, uint64_t(Kd) * 2);
                    a1.y = y1s.at(uint64_t(r) * N * 2, uint64_t(N) * 2);
                    a1.rows = 1;
                    TRY_ST(f8::fp8row_gemv_exact(s, a1));
                }
                return Status::Ok();
            }));
            const bool eq = std::memcmp(yc.as<uint8_t>(), y1s.as<uint8_t>(), size_t(R) * N * 2) == 0;
            report(eq && count_sentinel_u16(yc.as<uint16_t>(), size_t(R) * N) == 0,
                   "fp8row_gemv_exact_chunked rows=19 == 19 sequential 1-row calls (memcmp == 0)");
        }
    }

    // 3. fp8row_gemm_mma (rows in {16, 64, 256}, hc_fuse, out_f32, exact-E4M3 sanity, rollback, CUDA Graph)
    {
        struct MmaShape { uint32_t rows, N, Kd; };
        const MmaShape shapes[] = {
            {16,  256,  2048},
            {64,  1024, 2048},
            {256, 512,  2048},
            {64,  2048, 256},
        };
        for (const auto& sh : shapes) {
            const uint32_t hc_count = 4;
            auto w = rbytes(size_t(sh.N) * sh.Kd);
            auto rs = rand_f32(sh.N, -0.2f, 0.2f);
            auto x = rbf16(size_t(sh.rows) * sh.Kd, -1.5f, 1.5f);
            auto hc_init = rbf16(size_t(sh.rows) * hc_count * sh.N, -1.0f, 1.0f);
            auto hc_inj = rbf16(size_t(sh.rows) * hc_count, -0.5f, 0.5f);
            Buf bw = make_buf_from(w), brs = make_buf_from(rs), bx = make_buf_from(x), binj = make_buf_from(hc_inj);
            Buf xf = make_buf(size_t(sh.rows) * sh.Kd), xs = make_buf(size_t(sh.rows) * 4);
            Buf rf = make_buf(size_t(sh.rows) * sh.N * 4);
            Buf y_mma = make_buf(size_t(sh.rows) * sh.N * 2), y_ref = make_buf(size_t(sh.rows) * sh.N * 2);
            Buf y_f32 = make_buf(size_t(sh.rows) * sh.N * 4);
            Buf hc_fused = make_buf_from(hc_init), hc_unfused = make_buf_from(hc_init);
            fill_sentinel(y_mma);
            fill_sentinel(y_f32);

            bool warmed = false, handled = false, handled_f32 = false;
            Status werr, merr, ferr;
            REQUIRE_OK(run_frame([&](CudaStream& s) {
                warmed = f8::prewarm_fp8row_gemm(s, sh.rows, sh.N, sh.Kd, &werr);
                if (!werr.ok()) return werr;
                f8::Fp8RowGemvArgs a;
                a.x = bx.view(); a.w = bw.view(); a.row_scale = brs.view(); a.y = y_mma.view();
                a.x_fp8 = xf.view(); a.x_scale = xs.view(); a.raw_f32 = rf.view();
                a.rows = sh.rows; a.n = sh.N; a.k = sh.Kd;
                a.hc_fuse = true; a.hc_count = hc_count; a.hc_x = hc_fused.view(); a.hc_inj = binj.view();
                handled = f8::fp8row_gemm_mma(s, a, &merr);
                if (!merr.ok()) return merr;

                f8::Fp8RowGemvArgs af = a;
                af.y = y_f32.view(); af.out_f32 = true; af.hc_fuse = false;
                handled_f32 = f8::fp8row_gemm_mma(s, af, &ferr);
                if (!ferr.ok()) return ferr;

                if (handled) {
                    HcWriteArgs hw{hc_unfused.view(), y_mma.view(), binj.view(), sh.rows, sh.N, hc_count, 0, 0, 0};
                    TRY_ST(K().hc_write(s, hw));
                }
                f8::Fp8RowGemvArgs ar;
                ar.x = bx.view(); ar.w = bw.view(); ar.row_scale = brs.view(); ar.y = y_ref.view();
                ar.rows = sh.rows; ar.n = sh.N; ar.k = sh.Kd;
                return f8::fp8row_gemv_exact(s, ar);
            }));
            report(warmed && handled && handled_f32 &&
                       count_sentinel_u16(y_mma.as<uint16_t>(), size_t(sh.rows) * sh.N) == 0 &&
                       count_sentinel_u32(y_f32.as<uint32_t>(), size_t(sh.rows) * sh.N) == 0,
                   "fp8row_gemm_mma rows=%u N=%u K=%u: prewarm=%d handled=%d f32=%d (no sentinel)",
                   sh.rows, sh.N, sh.Kd, warmed ? 1 : 0, handled ? 1 : 0, handled_f32 ? 1 : 0);
            char nm[160];
            std::snprintf(nm, sizeof nm, "fp8row_gemm_mma rows=%u N=%u K=%u vs exact (E4M3 act quant)",
                          sh.rows, sh.N, sh.Kd);
            check_tol(nm, bf16_to_d(y_mma.as<uint16_t>(), size_t(sh.rows) * sh.N),
                      bf16_to_d(y_ref.as<uint16_t>(), size_t(sh.rows) * sh.N), Tol{8e-2, 4e-2});
            // v0.14.0 (FP8_RAW_BF16): for rows >= 32, cuBLASLt writes raw CUDA_R_16BF before the CUDA epilogue
            // applies per-row/per-col scales and HC fusion, vs raw_f32 on the F32 path (rel_l2 ~2.8e-3, <= 2 BF16 ULP).
            // Exact BF16 parity under OUTER_VEC_32F is checked under STATOR_NO_V07_FP8_OUTERVEC=1.
            size_t mism = 0;
            int    max_ulp = 0;
            for (size_t i = 0; i < size_t(sh.rows) * sh.N; ++i) {
                const uint16_t ref = f2bf(y_f32.as<float>()[i]);
                if (y_mma.as<uint16_t>()[i] != ref) {
                    ++mism;
                    max_ulp = std::max(max_ulp, bf16_ulp(y_mma.as<uint16_t>()[i], ref));
                }
            }
            const bool hc_ok = std::memcmp(hc_fused.as<uint16_t>(), hc_unfused.as<uint16_t>(),
                                           size_t(sh.rows) * hc_count * sh.N * 2) == 0;
            std::printf("  [info] rows=%u N=%u K=%u: BF16 vs rA(F32): %zu diffs, max %d BF16 ULP\n", sh.rows, sh.N,
                        sh.Kd, mism, max_ulp);
            std::vector<double> d_f32r(size_t(sh.rows) * sh.N);
            for (size_t i = 0; i < d_f32r.size(); ++i) d_f32r[i] = rA(y_f32.as<float>()[i]);
            const TolResult twin = measure_tol(bf16_to_d(y_mma.as<uint16_t>(), size_t(sh.rows) * sh.N), d_f32r,
                                               Tol{1e-2, 4e-3});
            report(twin.ok && max_ulp <= 4 && hc_ok,
                   "fp8row_gemm_mma rows=%u N=%u K=%u: BF16 ~ rA(F32) (rel_l2 %.1e, %zu diffs, max %d ULP) & hc_fuse == unfused (%s)",
                   sh.rows, sh.N, sh.Kd, twin.rel, mism, max_ulp, hc_ok ? "exact" : "DIFF");
        }

        // Exact-representable E4M3 activation check (x in {-1, -0.5, 0, 0.5, 1} * 1.0 -> zero quant error).
        {
            const uint32_t R = 16, N = 256, Kd = 512;
            auto w = rbytes(size_t(N) * Kd);
            auto rs = rand_f32(N, -0.2f, 0.2f);
            std::vector<uint16_t> x(size_t(R) * Kd);
            const float vals[] = {-1.0f, -0.5f, 0.0f, 0.5f, 1.0f};
            for (size_t i = 0; i < x.size(); ++i) x[i] = f2bf(vals[size_t(irand(0, 4))]);
            for (uint32_t r = 0; r < R; ++r) x[size_t(r) * Kd] = f2bf(448.0f * (1.0f / 64.0f)); // max = 7.0 (exact)
            Buf bw = make_buf_from(w), brs = make_buf_from(rs), bx = make_buf_from(x);
            Buf xf = make_buf(size_t(R) * Kd), xs = make_buf(R * 4), rf = make_buf(size_t(R) * N * 4);
            Buf y_mma = make_buf(size_t(R) * N * 2), y_ref = make_buf(size_t(R) * N * 2);
            bool handled = false;
            Status err;
            REQUIRE_OK(run_frame([&](CudaStream& s) {
                f8::Fp8RowGemvArgs a;
                a.x = bx.view(); a.w = bw.view(); a.row_scale = brs.view(); a.y = y_mma.view();
                a.x_fp8 = xf.view(); a.x_scale = xs.view(); a.raw_f32 = rf.view();
                a.rows = R; a.n = N; a.k = Kd;
                handled = f8::fp8row_gemm_mma(s, a, &err);
                if (!err.ok()) return err;
                a.y = y_ref.view();
                return f8::fp8row_gemv_exact(s, a);
            }));
            report(handled, "fp8row_gemm_mma exact-E4M3 inputs handled");
            check_tol("fp8row_gemm_mma exact-E4M3 inputs vs fp8row_gemv_exact",
                      bf16_to_d(y_mma.as<uint16_t>(), size_t(R) * N),
                      bf16_to_d(y_ref.as<uint16_t>(), size_t(R) * N), Tol{1e-2, 3e-3});
        }

        // Rollback STATOR_NO_V06_FP8_DENSE_TC=1 & rows < 16 fallback safety.
        {
            const uint32_t R = 16, N = 256, Kd = 512, hc_count = 4;
            auto w = rbytes(size_t(N) * Kd);
            auto rs = rand_f32(N, -0.2f, 0.2f);
            auto x = rbf16(size_t(R) * Kd, -1.0f, 1.0f);
            Buf bw = make_buf_from(w), brs = make_buf_from(rs), bx = make_buf_from(x);
            Buf xf = make_buf(size_t(R) * Kd), xs = make_buf(R * 4), rf = make_buf(size_t(R) * N * 4);
            Buf y = make_buf(size_t(R) * N * 2), hcx = make_buf(size_t(R) * hc_count * N * 2), hinj = make_buf(R * hc_count * 2);
            fill_sentinel(y);
            fill_sentinel(hcx);

            setenv(f8::kTcDisableEnv, "1", 1);
            bool pre = true, run = true;
            Status pe, re;
            REQUIRE_OK(run_frame([&](CudaStream& s) {
                pre = f8::prewarm_fp8row_gemm(s, R, N, Kd, &pe);
                f8::Fp8RowGemvArgs a;
                a.x = bx.view(); a.w = bw.view(); a.row_scale = brs.view(); a.y = y.view();
                a.x_fp8 = xf.view(); a.x_scale = xs.view(); a.raw_f32 = rf.view();
                a.rows = R; a.n = N; a.k = Kd;
                a.hc_fuse = true; a.hc_count = hc_count; a.hc_x = hcx.view(); a.hc_inj = hinj.view();
                run = f8::fp8row_gemm_mma(s, a, &re);
                return Status::Ok();
            }));
            unsetenv(f8::kTcDisableEnv);

            bool run8 = true;
            Status re8;
            REQUIRE_OK(run_frame([&](CudaStream& s) {
                f8::Fp8RowGemvArgs a;
                a.x = bx.view(); a.w = bw.view(); a.row_scale = brs.view(); a.y = y.view();
                a.x_fp8 = xf.view(); a.x_scale = xs.view(); a.raw_f32 = rf.view();
                a.rows = 8; a.n = N; a.k = Kd;
                a.hc_fuse = true; a.hc_count = hc_count; a.hc_x = hcx.view(); a.hc_inj = hinj.view();
                run8 = f8::fp8row_gemm_mma(s, a, &re8);
                return Status::Ok();
            }));

            const bool untouched = count_sentinel_u16(y.as<uint16_t>(), size_t(R) * N) == size_t(R) * N &&
                                   count_sentinel_u16(hcx.as<uint16_t>(), size_t(R) * hc_count * N) ==
                                       size_t(R) * hc_count * N;
            report(!pre && pe.ok() && !run && re.ok() && !run8 && re8.ok() && untouched,
                   "STATOR_NO_V06_FP8_DENSE_TC=1 & rows=8 return false+Ok() with y/hc_x untouched");
        }

        // CUDA Graph capture & replay for prewarmed fp8row_gemm_mma (rows=16, hc_fuse=true)
        {
            const uint32_t R = 16, N = 256, Kd = 2048, hc_count = 4;
            auto w = rbytes(size_t(N) * Kd);
            auto rs = rand_f32(N, -0.2f, 0.2f);
            auto x1 = rbf16(size_t(R) * Kd, -1.5f, 1.5f);
            auto x2 = rbf16(size_t(R) * Kd, -1.5f, 1.5f);
            auto hc_init = rbf16(size_t(R) * hc_count * N, -1.0f, 1.0f);
            auto hc_inj = rbf16(size_t(R) * hc_count, -0.5f, 0.5f);
            Buf bw = make_buf_from(w), brs = make_buf_from(rs), bx = make_buf_from(x1), binj = make_buf_from(hc_inj);
            Buf xf = make_buf(size_t(R) * Kd), xs = make_buf(R * 4), rf = make_buf(size_t(R) * N * 4);
            Buf y_g = make_buf(size_t(R) * N * 2), y_e = make_buf(size_t(R) * N * 2);
            Buf hc_g = make_buf_from(hc_init), hc_e = make_buf_from(hc_init);

            bool warmed = false, cap_handled = false;
            Status werr, cerr;
            REQUIRE_OK(run_frame([&](CudaStream& s) {
                warmed = f8::prewarm_fp8row_gemm(s, R, N, Kd, &werr);
                return werr;
            }));

            cudaStream_t raw_s = static_cast<cudaStream_t>(g_gpu->stream->raw_stream());
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            cudaError_t ce = cudaStreamBeginCapture(raw_s, cudaStreamCaptureModeGlobal);
            if (ce == cudaSuccess) {
                f8::Fp8RowGemvArgs a;
                a.x = bx.view(); a.w = bw.view(); a.row_scale = brs.view(); a.y = y_g.view();
                a.x_fp8 = xf.view(); a.x_scale = xs.view(); a.raw_f32 = rf.view();
                a.rows = R; a.n = N; a.k = Kd;
                a.hc_fuse = true; a.hc_count = hc_count; a.hc_x = hc_g.view(); a.hc_inj = binj.view();
                cap_handled = f8::fp8row_gemm_mma(*g_gpu->stream, a, &cerr);
                ce = cudaStreamEndCapture(raw_s, &graph);
            }
            if (ce == cudaSuccess && graph != nullptr) {
                ce = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
            }

            // Replay 1 (with x1) and Replay 2 (with x2) vs eager calls.
            bool ok_r1 = false, ok_r2 = false;
            if (ce == cudaSuccess && exec != nullptr && cap_handled && cerr.ok()) {
                // Reset hc_g to hc_init and replay with x1
                std::memcpy(hc_g.cb.host_ptr, hc_init.data(), hc_init.size() * 2);
                fill_sentinel(y_g);
                ce = cudaGraphLaunch(exec, raw_s);
                if (ce == cudaSuccess) ce = cudaStreamSynchronize(raw_s);
                REQUIRE_OK(run_frame([&](CudaStream& s) {
                    f8::Fp8RowGemvArgs a;
                    a.x = bx.view(); a.w = bw.view(); a.row_scale = brs.view(); a.y = y_e.view();
                    a.x_fp8 = xf.view(); a.x_scale = xs.view(); a.raw_f32 = rf.view();
                    a.rows = R; a.n = N; a.k = Kd;
                    a.hc_fuse = true; a.hc_count = hc_count; a.hc_x = hc_e.view(); a.hc_inj = binj.view();
                    return f8::fp8row_gemm_mma(s, a, &cerr) ? Status::Ok() : cerr;
                }));
                ok_r1 = (ce == cudaSuccess) &&
                        std::memcmp(y_g.as<uint8_t>(), y_e.as<uint8_t>(), size_t(R) * N * 2) == 0 &&
                        std::memcmp(hc_g.as<uint8_t>(), hc_e.as<uint8_t>(), size_t(R) * hc_count * N * 2) == 0;

                // Replay 2 with x2
                std::memcpy(bx.cb.host_ptr, x2.data(), x2.size() * 2);
                std::memcpy(hc_g.cb.host_ptr, hc_init.data(), hc_init.size() * 2);
                std::memcpy(hc_e.cb.host_ptr, hc_init.data(), hc_init.size() * 2);
                fill_sentinel(y_g);
                ce = cudaGraphLaunch(exec, raw_s);
                if (ce == cudaSuccess) ce = cudaStreamSynchronize(raw_s);
                REQUIRE_OK(run_frame([&](CudaStream& s) {
                    f8::Fp8RowGemvArgs a;
                    a.x = bx.view(); a.w = bw.view(); a.row_scale = brs.view(); a.y = y_e.view();
                    a.x_fp8 = xf.view(); a.x_scale = xs.view(); a.raw_f32 = rf.view();
                    a.rows = R; a.n = N; a.k = Kd;
                    a.hc_fuse = true; a.hc_count = hc_count; a.hc_x = hc_e.view(); a.hc_inj = binj.view();
                    return f8::fp8row_gemm_mma(s, a, &cerr) ? Status::Ok() : cerr;
                }));
                ok_r2 = (ce == cudaSuccess) &&
                        std::memcmp(y_g.as<uint8_t>(), y_e.as<uint8_t>(), size_t(R) * N * 2) == 0 &&
                        std::memcmp(hc_g.as<uint8_t>(), hc_e.as<uint8_t>(), size_t(R) * hc_count * N * 2) == 0;
            }
            if (exec != nullptr) cudaGraphExecDestroy(exec);
            if (graph != nullptr) cudaGraphDestroy(graph);
            report(warmed && cap_handled && cerr.ok() && ce == cudaSuccess && ok_r1 && ok_r2,
                   "fp8row_gemm_mma CUDA Graph capture & 2 replays == eager (0-bit diff; ce=%s)",
                   cudaGetErrorName(ce));
        }
    }
    f8::release_resources();
}

// v0.11 (1/2): qw4_rmsnorm_vec2048<kChunks = 1, 2, 4> == scalar qw4_rmsnorm, 0-bit, randomized R = 1, 2, 3, 4, 8, 16.
// Both run through the public dispatcher: x 16-byte aligned => vec2048, x at +2 B (not 16-byte aligned) => scalar
// qw4_rmsnorm (its L <= 4096 register path for 2048 / 4096, the generic two-pass loop for 8192).
void test_v11_rmsnorm_vec() {
    std::printf("\n== v0.11 qw4_rmsnorm_vec2048<1, 2, 4> == scalar qw4_rmsnorm (0-bit, R = 1..16) ==\n");
    std::mt19937_64 rng(0x56313152534E4DULL);
    auto rbf = [&](size_t n, float lo, float hi) {
        std::uniform_real_distribution<float> d(lo, hi);
        std::vector<uint16_t> v(n);
        for (auto& x : v) x = f2bf(d(rng));
        return v;
    };
    struct VCase { uint32_t n_seg, seg_len; };
    const VCase cases[] = {{4, 2048}, {2, 4096}, {1, 8192}}; // kChunks = 1, 2, 4 (grouped hc_norm-style weights)
    const uint32_t Rs[] = {1, 2, 3, 4, 8, 16};
    const uint32_t w_len = 8192;
    for (const VCase& vc : cases) {
        const uint32_t row = vc.n_seg * vc.seg_len;
        size_t bad = 0, sent = 0, runs = 0;
        for (uint32_t R : Rs) {
            auto x = rbf(size_t(R) * row, -3.0f, 3.0f);
            for (uint32_t r = 0; r < R; ++r) { // per-row magnitude spread incl. an all-zero row
                const float sc = (r % 4 == 1) ? 0.0f : (r % 4 == 2) ? 1e-3f : (r % 4 == 3) ? 37.0f : 1.0f;
                for (uint32_t c = 0; c < row; ++c) {
                    uint16_t& v = x[size_t(r) * row + c];
                    v = f2bf(bf2f(v) * sc);
                }
            }
            auto w = rbf(w_len, -0.5f, 0.5f);
            std::vector<uint16_t> xs(x.size() + 1, 0);
            std::copy(x.begin(), x.end(), xs.begin() + 1);
            Buf bw = make_buf_from(w), bxv = make_buf_from(x), bxs = make_buf_from(xs);
            Buf yv = make_buf(size_t(R) * row * 2), ys = make_buf(size_t(R) * row * 2);
            fill_sentinel(yv);
            fill_sentinel(ys);
            REQUIRE_OK(run_frame([&](CudaStream& s) {
                RmsNormArgs a{};
                a.x = bxv.view(); a.w = bw.view(); a.y = yv.view(); a.rows = R; a.n_seg = vc.n_seg;
                a.seg_len = vc.seg_len; a.w_len = w_len;
                TRY_ST(K().rmsnorm(s, a)); // 16-byte aligned => qw4_rmsnorm_vec2048<seg_len / 2048>
                a.x = bxs.from(2); a.y = ys.view();
                return K().rmsnorm(s, a); // x at +2 B => scalar qw4_rmsnorm
            }));
            ++runs;
            const size_t n = size_t(R) * row;
            sent += count_sentinel_u16(yv.as<uint16_t>(), n) + count_sentinel_u16(ys.as<uint16_t>(), n);
            bad += !same_bytes(yv.as<uint16_t>(), ys.as<uint16_t>(), n * 2);
        }
        report(bad == 0 && sent == 0,
               "qw4_rmsnorm_vec2048<%u> (%u x %u) == scalar qw4_rmsnorm bitwise, R = {1,2,3,4,8,16}: %zu/%zu bad, "
               "%zu sentinels",
               vc.seg_len / 2048u, vc.n_seg, vc.seg_len, bad, runs, sent);
    }
}

// RAII env override (STATOR_NO_V11_HC_FUSE=1) restoring the previous value (an early return never leaks the flag).
struct HcFuseRollback {
    std::string prev;
    bool        had = false;
    explicit HcFuseRollback(const char* value) {
        if (const char* p = std::getenv(kHcUpMixDisableEnv)) {
            prev = p;
            had  = true;
        }
        setenv(kHcUpMixDisableEnv, value, 1);
    }
    ~HcFuseRollback() {
        if (had) setenv(kHcUpMixDisableEnv, prev.c_str(), 1);
        else unsetenv(kHcUpMixDisableEnv);
    }
    HcFuseRollback(const HcFuseRollback&) = delete;
    HcFuseRollback& operator=(const HcFuseRollback&) = delete;
};

// v0.11 (2/2): fused qw4_hc_up_mix_nvfp4 == nvfp4_gemv_exact(up -> u) + Qwen4Kernels::hc_mix(normed, u), 0-bit over
// every x_in element, randomized R = 1, 2, 3, 4, 8, 16, 31, with a canary row before and after x_in; -0 E2M1 nibbles,
// signed / subnormal / zero E4M3 block scales, s_tensor and tensor_scale, column tails, hc_count 1 / 3 / 4 / 8,
// rank 64 / 128 / 256 / 512. Plus the STATOR_NO_V11_HC_FUSE predicate and shape / argument validation.
void test_v11_hc_up_mix() {
    std::printf("\n== v0.11 qw4_hc_up_mix_nvfp4 == nvfp4_gemv_exact(up) + hc_mix (0-bit, canaries, R = 1..31) ==\n");
    namespace nv = stator::qwen4::nvfp4;
    {
        const bool start = hc_up_mix_nvfp4_enabled();
        bool off = true, zero_on = false;
        {
            HcFuseRollback rb("1");
            off = !hc_up_mix_nvfp4_enabled();
        }
        {
            HcFuseRollback rb("0");
            zero_on = hc_up_mix_nvfp4_enabled();
        }
        report(off && zero_on && hc_up_mix_nvfp4_enabled() == start,
               "STATOR_NO_V11_HC_FUSE: \"1\" disables, \"0\" enables, restored after scope (re-read per call)");
    }
    report(hc_up_mix_nvfp4_shape_ok(16, 2048, 4, 64) && hc_up_mix_nvfp4_shape_ok(31, 2048, 8, 512) &&
               !hc_up_mix_nvfp4_shape_ok(0, 2048, 4, 64) && !hc_up_mix_nvfp4_shape_ok(8, 2048, 9, 64) &&
               !hc_up_mix_nvfp4_shape_ok(8, 2048, 4, 192) && !hc_up_mix_nvfp4_shape_ok(8, 2048, 4, 1024) &&
               nv::detail::nvfp4_v16_lanes(8192, 64) == 2u && nv::detail::nvfp4_v16_lanes(400, 128) == 4u &&
               nv::detail::nvfp4_v16_lanes(288, 256) == 8u && nv::detail::nvfp4_v16_lanes(320, 512) == 16u,
           "hc_up_mix_nvfp4_shape_ok gates + nvfp4_v16_lanes(n, rank) == rank / 32 (one chunk per lane)");
    if (!nv::vec16_enabled()) {
        skip("STATOR_NO_V09_NVFP4_VEC16 is set: the fused kernel's bitwise reference is the vec16 exact GEMV");
        return;
    }
    std::mt19937_64 rng(0x5631315F4843ULL);
    auto rbf = [&](size_t n, float lo, float hi) {
        std::uniform_real_distribution<float> d(lo, hi);
        std::vector<uint16_t> v(n);
        for (auto& x : v) x = f2bf(d(rng));
        return v;
    };
    auto rbytes = [&](size_t n) {
        std::vector<uint8_t> v(n);
        std::uniform_int_distribution<int> d(0, 255);
        for (auto& b : v) b = uint8_t(d(rng));
        return v;
    };
    auto re4m3_finite = [&](size_t n) {
        std::vector<uint8_t> v(n);
        std::uniform_int_distribution<int> s(0, 1), e(0, 14), m(0, 7);
        for (auto& b : v) b = uint8_t((s(rng) << 7) | (e(rng) << 3) | m(rng));
        return v;
    };
    struct UCase { uint32_t D, hc, rank; bool st; const char* tag; };
    const UCase cases[] = {
        {2048, 4, 64,  true,  "Qwen4 HC D=2048 hc=4 rank=64, s_tensor"},
        {2048, 4, 64,  false, "D=2048 hc=4 rank=64, tensor_scale"},
        {200,  4, 128, true,  "D=200 (tail group) hc=4 rank=128"},
        {96,   3, 256, true,  "D=96 hc=3 (kHc=8 guard) rank=256"},
        {40,   8, 512, false, "D=40 (tail) hc=8 rank=512"},
        {64,   1, 64,  true,  "D=64 hc=1 rank=64"},
    };
    const uint32_t Rs[] = {1, 2, 3, 4, 8, 16, 31};
    for (const UCase& uc : cases) {
        const uint32_t Wn = uc.hc * uc.D, Kr = uc.rank;
        auto w = rbytes(size_t(Wn) * (Kr / 2u));
        for (size_t i = 0; i < std::min<size_t>(w.size(), 512); i += 4) w[i] = uint8_t((i & 4) ? 0x88u : 0x08u); // -0
        auto sb = re4m3_finite(size_t(Wn) * (Kr / 16u));
        if (sb.size() >= 8) { // -0, signed subnormal, subnormal, negative, max, +0, negative-min-normal scales
            sb[0] = 0x80; sb[1] = 0x81; sb[2] = 0x01; sb[3] = 0x87;
            sb[4] = 0xFE; sb[5] = 0x7E; sb[6] = 0x00; sb[7] = 0x88;
        }
        const std::vector<float> stv = {0.0625f};
        Buf bw = make_buf_from(w), bsb = make_buf_from(sb), bst = make_buf_from(stv);
        size_t bad = 0, canary = 0, sent = 0, runs = 0;
        for (uint32_t R : Rs) {
            auto av = rbf(size_t(R) * Kr, -0.5f, 3.0f); // silu(.)-like activations incl. -0 / +0
            av[0] = 0x8000u;
            if (av.size() > 1) av[1] = 0x0000u;
            const auto nrm = rbf(size_t(R) * Wn, -4.0f, 4.0f);
            Buf ba = make_buf_from(av), bn = make_buf_from(nrm), bu = make_buf(size_t(R) * Wn * 2);
            Buf xr = make_buf(size_t(R + 2) * uc.D * 2), xf = make_buf(size_t(R + 2) * uc.D * 2);
            fill_sentinel(bu);
            fill_sentinel(xr);
            fill_sentinel(xf);
            const uint64_t   row_b = uint64_t(uc.D) * 2u;
            const BufferView xr_v  = xr.at(row_b, uint64_t(R) * row_b);
            const BufferView xf_v  = xf.at(row_b, uint64_t(R) * row_b);
            REQUIRE_OK(run_frame([&](CudaStream& s) {
                nv::Nvfp4GemvArgs g;
                g.x = ba.view(); g.w = bw.view(); g.s_block = bsb.view();
                if (uc.st) g.s_tensor = bst.view();
                g.tensor_scale = 0.75f;
                g.y = bu.view(); g.rows = R; g.n = Wn; g.k = Kr;
                TRY_ST(nv::nvfp4_gemv_exact(s, g)); // reference: vec16 exact GEMV (u written)
                HcReadArgs h{};
                h.normed = bn.view(); h.u = bu.view(); h.x_in = xr_v; h.a = ba.view(); h.d = ba.view();
                h.rows = R; h.d_model = uc.D; h.hc_count = uc.hc; h.rank = Kr; h.has_inj = false;
                TRY_ST(K().hc_mix(s, h));
                HcUpMixNvfp4Args f{};
                f.a = ba.view(); f.w_up = bw.view(); f.s_block = bsb.view();
                if (uc.st) f.s_tensor = bst.view();
                f.tensor_scale = 0.75f;
                f.normed = bn.view(); f.x_in = xf_v;
                f.rows = R; f.d_model = uc.D; f.hc_count = uc.hc; f.rank = Kr;
                return K().hc_up_mix_nvfp4(s, f);
            }));
            ++runs;
            const uint16_t* pr   = xr.as<uint16_t>();
            const uint16_t* pf   = xf.as<uint16_t>();
            const size_t    body = size_t(R) * uc.D;
            canary += (size_t(uc.D) - count_sentinel_u16(pf, uc.D)) +
                      (size_t(uc.D) - count_sentinel_u16(pf + size_t(R + 1) * uc.D, uc.D)) +
                      (size_t(uc.D) - count_sentinel_u16(pr, uc.D)) +
                      (size_t(uc.D) - count_sentinel_u16(pr + size_t(R + 1) * uc.D, uc.D));
            sent += count_sentinel_u16(pr + uc.D, body) + count_sentinel_u16(pf + uc.D, body);
            if (!same_bytes(pr + uc.D, pf + uc.D, body * 2)) {
                ++bad;
                const BitCmp bc = cmp_bf16(pf + uc.D, pr + uc.D, body);
                std::printf("    [mismatch] %s R=%u: %zu/%zu elements, max %d BF16 ULP\n", uc.tag, R, bc.mism, body,
                            bc.max_ulp);
            }
        }
        report(bad == 0 && canary == 0 && sent == 0,
               "%s: fused == gemv + hc_mix bitwise, R = {1,2,3,4,8,16,31}: %zu/%zu bad, %zu canary hits, "
               "%zu sentinels",
               uc.tag, bad, runs, canary, sent);
    }
    // Argument validation: unsupported rank / misaligned w_up => InvalidArgument before any launch.
    {
        std::vector<uint8_t> wz(size_t(4) * 64 * 96 + 16, 0), sz(size_t(4) * 64 * 12 + 16, 0);
        std::vector<uint16_t> az(size_t(2) * 192, 0), nz(size_t(2) * 4 * 64, 0);
        Buf bw = make_buf_from(wz), bsb = make_buf_from(sz), ba = make_buf_from(az), bn = make_buf_from(nz);
        Buf bx = make_buf(size_t(2) * 64 * 2);
        HcUpMixNvfp4Args f{};
        f.a = ba.view(); f.w_up = bw.view(); f.s_block = bsb.view(); f.normed = bn.view(); f.x_in = bx.view();
        f.rows = 2; f.d_model = 64; f.hc_count = 4; f.rank = 192;
        const Status s_rank = run_frame([&](CudaStream& s) { return K().hc_up_mix_nvfp4(s, f); });
        f.rank = 64; f.w_up = bw.from(8);
        const Status s_align = run_frame([&](CudaStream& s) { return K().hc_up_mix_nvfp4(s, f); });
        report(s_rank.code == ErrorCode::InvalidArgument && s_align.code == ErrorCode::InvalidArgument,
               "hc_up_mix_nvfp4 rejects rank 192 / 8-byte-aligned w_up with InvalidArgument");
    }
}

// RAII env override (STATOR_NO_V07_FP8_OUTERVEC=1) so an early REQUIRE_OK return never leaks the rollback flag.
struct OuterVecRollback {
    OuterVecRollback() { setenv(stator::qwen4::fp8row::kOuterVecDisableEnv, "1", 1); }
    ~OuterVecRollback() { unsetenv(stator::qwen4::fp8row::kOuterVecDisableEnv); }
    OuterVecRollback(const OuterVecRollback&) = delete;
    OuterVecRollback& operator=(const OuterVecRollback&) = delete;
};

// v0.7: zero-raw_f32 cuBLASLt OUTER_VEC_32F BF16 GEMM, single-read SMEM quantizer + prequantized_x, 8-warp R=2..8 GEMV.
void test_fp8row_v07_outervec_and_r24() {
    std::printf("\n== qw4_fp8row v0.7: OUTER_VEC_32F direct BF16 (+hc), prequantized_x / SMEM quantizer, R=1 == R=2..8 (G0) ==\n");
    namespace f8 = stator::qwen4::fp8row;
    auto rbytes = [](size_t n) {
        std::vector<uint8_t> v(n);
        for (auto& b : v) b = rand_e4m3(9);
        return v;
    };

    // ---- 1. OUTER_VEC_32F vs raw_f32 fallback vs exact (hc_fuse false & true, padded strides) -------------------
    {
        struct Sh { uint32_t rows, N, Kd, ys_extra, hs_extra; };
        const Sh shapes[] = {
            {16, 256, 2048, 0, 0},  {64, 1024, 2048, 0, 0}, {256, 512, 2048, 0, 0},
            {64, 2048, 256, 0, 0},  {32, 256, 512, 8, 4},   {48, 272, 1024, 0, 0},
        };
        const uint32_t hc_count = 4;
        bool           g_outervec_seen = false;
        for (const auto& sh : shapes) {
            for (int hcm = 0; hcm < 2; ++hcm) {
                const bool     hc = (hcm == 1);
                const uint32_t ys = sh.N + sh.ys_extra, hs = hc_count * sh.N + sh.hs_extra;
                auto w = rbytes(size_t(sh.N) * sh.Kd);
                auto rs = rand_f32(sh.N, -0.2f, 0.2f);
                auto x = rand_bf16(size_t(sh.rows) * sh.Kd, -1.5f, 1.5f);
                auto hc_init = rand_bf16(size_t(sh.rows) * hs, -1.0f, 1.0f);
                auto inj = rand_bf16(size_t(sh.rows) * hc_count, -0.5f, 0.5f);
                Buf bw = make_buf_from(w), brs = make_buf_from(rs), bx = make_buf_from(x), binj = make_buf_from(inj);
                Buf xf = make_buf(size_t(sh.rows) * sh.Kd), xsc = make_buf(size_t(sh.rows) * 4);
                Buf rf = make_buf(size_t(sh.rows) * sh.N * 4);
                Buf y_vec = make_buf(size_t(sh.rows) * ys * 2), y_leg = make_buf(size_t(sh.rows) * ys * 2);
                Buf y_probe = make_buf(size_t(sh.rows) * ys * 2), y_ex = make_buf(size_t(sh.rows) * sh.N * 2);
                Buf hc_vec = make_buf_from(hc_init), hc_leg = make_buf_from(hc_init), hc_probe = make_buf_from(hc_init);
                fill_sentinel(y_vec);
                fill_sentinel(y_leg);
                fill_sentinel(y_probe);

                auto base = [&](const Buf& y, const Buf& hcx) {
                    f8::Fp8RowGemvArgs a;
                    a.x = bx.view(); a.w = bw.view(); a.row_scale = brs.view(); a.y = y.view();
                    a.x_fp8 = xf.view(); a.x_scale = xsc.view();
                    a.rows = sh.rows; a.n = sh.N; a.k = sh.Kd; a.y_stride = ys;
                    if (hc) {
                        a.hc_fuse = true; a.hc_count = hc_count; a.hc_x = hcx.view(); a.hc_inj = binj.view();
                        a.hc_row_stride = hs;
                    }
                    return a;
                };

                bool warmed = false, h_vec = false;
                Status we, ve;
                REQUIRE_OK(run_frame([&](CudaStream& s) {
                    warmed = f8::prewarm_fp8row_gemm(s, sh.rows, sh.N, sh.Kd, &we);
                    if (!we.ok()) return we;
                    h_vec = f8::fp8row_gemm_mma(s, base(y_vec, hc_vec), &ve); // NO raw_f32: only OUTER_VEC can handle
                    return ve;
                }));

                bool h_probe = true, h_leg = false;
                Status pe, le;
                {
                    OuterVecRollback rb;
                    REQUIRE_OK(run_frame([&](CudaStream& s) {
                        h_probe = f8::fp8row_gemm_mma(s, base(y_probe, hc_probe), &pe); // no raw_f32 + rollback
                        if (!pe.ok()) return pe;
                        f8::Fp8RowGemvArgs a = base(y_leg, hc_leg);
                        a.raw_f32 = rf.view();
                        h_leg = f8::fp8row_gemm_mma(s, a, &le);
                        return le;
                    }));
                }
                REQUIRE_OK(run_frame([&](CudaStream& s) {
                    f8::Fp8RowGemvArgs ar;
                    ar.x = bx.view(); ar.w = bw.view(); ar.row_scale = brs.view(); ar.y = y_ex.view();
                    ar.rows = sh.rows; ar.n = sh.N; ar.k = sh.Kd;
                    return f8::fp8row_gemv_exact(s, ar);
                }));

                auto compact = [&](const Buf& y) {
                    std::vector<double> v;
                    v.reserve(size_t(sh.rows) * sh.N);
                    for (uint32_t r = 0; r < sh.rows; ++r)
                        for (uint32_t c = 0; c < sh.N; ++c) v.push_back(bf2f(y.as<uint16_t>()[size_t(r) * ys + c]));
                    return v;
                };
                auto sentinels = [&](const Buf& y) {
                    size_t c = 0;
                    for (uint32_t r = 0; r < sh.rows; ++r)
                        c += count_sentinel_u16(y.as<uint16_t>() + size_t(r) * ys, sh.N);
                    return c;
                };
                char tag[96];
                std::snprintf(tag, sizeof tag, "rows=%u N=%u K=%u ys=%u hc=%d", sh.rows, sh.N, sh.Kd, ys, hc ? 1 : 0);

                // cuBLASLt may not offer OUTER_VEC_32F for FP8 on this device/toolkit (e.g. sm_121a, cuBLAS 13.1:
                // AlgoGetHeuristic -> NOT_SUPPORTED). Then, without raw_f32, the call must return false+Ok() and
                // leave y / hc_x untouched (clean fallback); with raw_f32 the F32 path handles it.
                if (h_vec) {
                    g_outervec_seen = true;
                    report(warmed && sentinels(y_vec) == 0,
                           "OUTER_VEC_32F %s: prewarm=%d handled WITHOUT raw_f32 (no sentinel)", tag, warmed ? 1 : 0);
                } else {
                    report(warmed && ve.ok() && sentinels(y_vec) == size_t(sh.rows) * sh.N &&
                               (!hc || std::memcmp(hc_vec.as<uint8_t>(), hc_init.data(), hc_init.size() * 2) == 0),
                           "OUTER_VEC_32F %s: unsupported by cuBLASLt here -> clean fallback (false, Ok(), y/hc_x untouched)",
                           tag);
                }
                const Buf& y_main = h_vec ? y_vec : y_leg;
                char       nm[160];
                std::snprintf(nm, sizeof nm, "%s %s vs fp8row_gemv_exact", h_vec ? "OUTER_VEC_32F" : "raw_f32 fallback", tag);
                check_tol(nm, compact(y_main), bf16_to_d(y_ex.as<uint16_t>(), size_t(sh.rows) * sh.N), Tol{8e-2, 4e-2});

                size_t mism = 0;
                int    max_ulp = 0;
                for (uint32_t r = 0; r < sh.rows; ++r) {
                    for (uint32_t c = 0; c < sh.N; ++c) {
                        const uint16_t a = y_main.as<uint16_t>()[size_t(r) * ys + c];
                        const uint16_t b = y_leg.as<uint16_t>()[size_t(r) * ys + c];
                        if (a != b) { ++mism; max_ulp = std::max(max_ulp, bf16_ulp(a, b)); }
                    }
                }
                std::printf("  [info] %s: OUTER_VEC vs raw_f32 fallback: %zu diffs, max %d BF16 ULP\n", tag, mism, max_ulp);
                report(h_leg && sentinels(y_leg) == 0, "%s: STATOR_NO_V07_FP8_OUTERVEC=1 raw_f32 fallback handled=%d (no sentinel)",
                       tag, h_leg ? 1 : 0);
                std::snprintf(nm, sizeof nm, "OUTER_VEC_32F %s vs raw_f32 fallback twin", tag);
                check_tol(nm, compact(y_main), compact(y_leg), Tol{1e-2, 2e-3});
                report(!h_probe && pe.ok() && sentinels(y_probe) == size_t(sh.rows) * sh.N &&
                           (!hc || std::memcmp(hc_probe.as<uint8_t>(), hc_init.data(), hc_init.size() * 2) == 0),
                       "%s: rollback without raw_f32 returns false+Ok() with y/hc_x untouched", tag);

                if (hc) {
                    // CPU HcWrite reference built from the y each path actually produced (must be bit-exact).
                    auto hc_ref = [&](const Buf& y) {
                        std::vector<uint16_t> ref = hc_init;
                        for (uint32_t r = 0; r < sh.rows; ++r)
                            for (uint32_t s = 0; s < hc_count; ++s)
                                for (uint32_t c = 0; c < sh.N; ++c) {
                                    const float yv = bf2f(y.as<uint16_t>()[size_t(r) * ys + c]);
                                    const float ij = bf2f(inj[size_t(r) * hc_count + s]);
                                    uint16_t&   e  = ref[size_t(r) * hs + size_t(s) * sh.N + c];
                                    e = f2bf(bf2f(e) + rA(yv * ij));
                                }
                        return ref;
                    };
                    const auto rv = hc_ref(y_main), rl = hc_ref(y_leg);
                    const Buf& hc_main = h_vec ? hc_vec : hc_leg;
                    report(std::memcmp(rv.data(), hc_main.as<uint8_t>(), rv.size() * 2) == 0 &&
                               std::memcmp(rl.data(), hc_leg.as<uint8_t>(), rl.size() * 2) == 0,
                           "%s: fused HcWrite (vectorised BF16 kernel + fallback epilogue) == CPU HcWrite(y) bit-exact", tag);
                }
            }
        }

        // F32 output is unaffected by OUTER_VEC (raw_f32 path): identical with / without the rollback flag.
        {
            const uint32_t R = 32, N = 512, Kd = 1024;
            auto w = rbytes(size_t(N) * Kd);
            auto rs = rand_f32(N, -0.2f, 0.2f);
            auto x = rand_bf16(size_t(R) * Kd, -1.5f, 1.5f);
            Buf bw = make_buf_from(w), brs = make_buf_from(rs), bx = make_buf_from(x);
            Buf xf = make_buf(size_t(R) * Kd), xsc = make_buf(R * 4), rf = make_buf(size_t(R) * N * 4);
            Buf ya = make_buf(size_t(R) * N * 4), yb = make_buf(size_t(R) * N * 4);
            bool ha = false, hb = false;
            auto run = [&](const Buf& y, bool& h) {
                return run_frame([&](CudaStream& s) {
                    f8::Fp8RowGemvArgs a;
                    a.x = bx.view(); a.w = bw.view(); a.row_scale = brs.view(); a.y = y.view();
                    a.x_fp8 = xf.view(); a.x_scale = xsc.view(); a.raw_f32 = rf.view();
                    a.rows = R; a.n = N; a.k = Kd; a.out_f32 = true;
                    Status e;
                    h = f8::fp8row_gemm_mma(s, a, &e);
                    return e;
                });
            };
            REQUIRE_OK(run(ya, ha));
            {
                OuterVecRollback rb;
                REQUIRE_OK(run(yb, hb));
            }
            report(ha && hb && std::memcmp(ya.as<uint8_t>(), yb.as<uint8_t>(), size_t(R) * N * 4) == 0,
                   "out_f32 path identical with and without STATOR_NO_V07_FP8_OUTERVEC=1 (memcmp == 0)");
        }

        // Timing A/B (informational only; not a pass/fail check): OUTER_VEC vs raw_f32 + epilogue.
        {
            const uint32_t R = 256, N = 4096, Kd = 2048, hc_count_t = 4;
            auto w = rbytes(size_t(N) * Kd);
            auto rs = rand_f32(N, -0.2f, 0.2f);
            auto x = rand_bf16(size_t(R) * Kd, -1.5f, 1.5f);
            auto hc_init = rand_bf16(size_t(R) * hc_count_t * N, -1.0f, 1.0f);
            auto inj = rand_bf16(size_t(R) * hc_count_t, -0.5f, 0.5f);
            Buf bw = make_buf_from(w), brs = make_buf_from(rs), bx = make_buf_from(x), binj = make_buf_from(inj);
            Buf hcx = make_buf_from(hc_init);
            Buf xf = make_buf(size_t(R) * Kd), xsc = make_buf(R * 4), rf = make_buf(size_t(R) * N * 4);
            Buf y = make_buf(size_t(R) * N * 2);
            auto time_us = [&](bool rollback) -> double {
                float ms = 0.f;
                std::unique_ptr<OuterVecRollback> rb;
                if (rollback) rb = std::make_unique<OuterVecRollback>();
                cudaEvent_t e0 = nullptr, e1 = nullptr;
                cudaEventCreate(&e0);
                cudaEventCreate(&e1);
                const Status st = run_frame([&](CudaStream& s) {
                    cudaStream_t rs_ = static_cast<cudaStream_t>(s.raw_stream());
                    f8::Fp8RowGemvArgs a;
                    a.x = bx.view(); a.w = bw.view(); a.row_scale = brs.view(); a.y = y.view();
                    a.x_fp8 = xf.view(); a.x_scale = xsc.view(); a.raw_f32 = rf.view();
                    a.rows = R; a.n = N; a.k = Kd;
                    a.hc_fuse = true; a.hc_count = hc_count_t; a.hc_x = hcx.view(); a.hc_inj = binj.view();
                    Status e;
                    for (int i = 0; i < 3; ++i) (void)f8::fp8row_gemm_mma(s, a, &e);
                    cudaEventRecord(e0, rs_);
                    for (int i = 0; i < 20; ++i) (void)f8::fp8row_gemm_mma(s, a, &e);
                    cudaEventRecord(e1, rs_);
                    return e;
                });
                if (st.ok()) cudaEventElapsedTime(&ms, e0, e1);
                cudaEventDestroy(e0);
                cudaEventDestroy(e1);
                return double(ms) * 1000.0 / 20.0;
            };
            const double t_vec = time_us(false), t_leg = time_us(true);
            std::printf("  [info] fp8row_gemm_mma rows=%u N=%u K=%u hc_fuse: default %.1f us vs STATOR_NO_V07_FP8_OUTERVEC=1 "
                        "raw_f32+epilogue %.1f us (%.2fx; OUTER_VEC %s on this device)\n",
                        R, N, Kd, t_vec, t_leg, t_vec > 0.0 ? t_leg / t_vec : 0.0,
                        g_outervec_seen ? "active" : "UNSUPPORTED -> both runs use the fallback");
        }
    }

    // ---- 2. quantize_bf16_to_fp8_row (SMEM single-read) + prequantized_x ------------------------------------------
    {
        // 2a. prequantized_x == in-kernel quantization (bitwise), x ignored when prequantized.
        const uint32_t R = 32, N = 256, Kd = 1024;
        auto w = rbytes(size_t(N) * Kd);
        auto rs = rand_f32(N, -0.2f, 0.2f);
        auto x = rand_bf16(size_t(R) * Kd, -1.5f, 1.5f);
        x[3] = f2bf(37.0f);                  // outlier
        for (uint32_t i = 0; i < Kd; ++i) x[size_t(5) * Kd + i] = 0;  // all-zero row (scale clamp)
        auto x_other = rand_bf16(size_t(R) * Kd, -3.0f, 3.0f);
        Buf bw = make_buf_from(w), brs = make_buf_from(rs), bx = make_buf_from(x), bxo = make_buf_from(x_other);
        Buf xf = make_buf(size_t(R) * Kd), xsc = make_buf(R * 4), rf = make_buf(size_t(R) * N * 4);
        Buf xf2 = make_buf(size_t(R) * Kd), xsc2 = make_buf(R * 4);
        Buf yn = make_buf(size_t(R) * N * 2), yp = make_buf(size_t(R) * N * 2);
        Buf ynf = make_buf(size_t(R) * N * 4), ypf = make_buf(size_t(R) * N * 4);
        bool hn = false, hp = false, hnf = false, hpf = false;
        Status e1, e2, e3, e4;
        REQUIRE_OK(run_frame([&](CudaStream& s) {
            f8::Fp8RowGemvArgs a;
            a.x = bx.view(); a.w = bw.view(); a.row_scale = brs.view(); a.y = yn.view();
            a.x_fp8 = xf.view(); a.x_scale = xsc.view(); a.raw_f32 = rf.view(); // raw_f32: fallback if no OUTER_VEC
            a.rows = R; a.n = N; a.k = Kd;
            hn = f8::fp8row_gemm_mma(s, a, &e1);
            if (!e1.ok()) return e1;
            TRY_ST(f8::quantize_bf16_to_fp8_row(s, bx.view(), xf2.view(), xsc2.view(), R, Kd));
            f8::Fp8RowGemvArgs b = a;
            b.x = bxo.view(); // must NOT be read when prequantized_x
            b.x_fp8 = xf2.view(); b.x_scale = xsc2.view(); b.y = yp.view(); b.prequantized_x = true;
            hp = f8::fp8row_gemm_mma(s, b, &e2);
            if (!e2.ok()) return e2;
            // raw_f32 (legacy) path + out_f32, normal vs prequantized (x view left empty: must not be touched)
            f8::Fp8RowGemvArgs c = a;
            c.y = ynf.view(); c.out_f32 = true; c.raw_f32 = rf.view();
            hnf = f8::fp8row_gemm_mma(s, c, &e3);
            if (!e3.ok()) return e3;
            f8::Fp8RowGemvArgs d = c;
            d.x = BufferView{};
            d.x_fp8 = xf2.view(); d.x_scale = xsc2.view(); d.y = ypf.view(); d.prequantized_x = true;
            hpf = f8::fp8row_gemm_mma(s, d, &e4);
            return e4;
        }));
        report(hn && hp && std::memcmp(xf.as<uint8_t>(), xf2.as<uint8_t>(), size_t(R) * Kd) == 0 &&
                   std::memcmp(xsc.as<uint8_t>(), xsc2.as<uint8_t>(), R * 4) == 0,
               "quantize_bf16_to_fp8_row API == in-kernel quantization of fp8row_gemm_mma (x_fp8 + x_scale memcmp == 0)");
        report(hn && hp && std::memcmp(yn.as<uint8_t>(), yp.as<uint8_t>(), size_t(R) * N * 2) == 0,
               "prequantized_x=true (x ignored) BF16 OUTER_VEC y == non-prequantized y (memcmp == 0)");
        report(hnf && hpf && std::memcmp(ynf.as<uint8_t>(), ypf.as<uint8_t>(), size_t(R) * N * 4) == 0,
               "prequantized_x=true (empty x view) F32 raw path y == non-prequantized y (memcmp == 0)");
        bool zero_row_ok = true;
        for (uint32_t i = 0; i < Kd; ++i) zero_row_ok = zero_row_ok && ((xf2.as<uint8_t>()[size_t(5) * Kd + i] & 0x7F) == 0);
        report(zero_row_ok && xsc2.as<float>()[5] > 0.0f && xsc2.as<float>()[5] < 1e-20f,
               "quantizer all-zero row: x_scale clamped to 1e-30 (got %.3e), codes +-0", double(xsc2.as<float>()[5]));
    }

    // 2b. Quantizer shape / alignment edge cases: scale + dequant accuracy vs CPU, and bit-identical to the aligned
    //     canonical run (covers SMEM-16B / SMEM-8B / SMEM-scalar / global-vec / global-scalar store paths).
    {
        struct QCase { uint32_t k, xs, x_off, dst_off; const char* what; };
        const QCase cases[] = {
            {1024, 1024, 0, 0, "smem uint4 stores"},
            {1024, 1024, 0, 8, "smem uint2 stores (dst%16==8)"},
            {1024, 1024, 0, 1, "smem byte stores (dst odd)"},
            {1032, 1032, 0, 0, "k%16==8 smem uint2"},
            {1024, 1040, 8, 0, "padded x_stride, x 16B-offset"},
            {1024, 1030, 1, 0, "unaligned x -> global scalar"},
            {8192, 8192, 0, 0, "k==8192 smem boundary"},
            {8192, 8192, 1, 0, "k==8192 unaligned x"},
            {8200, 8200, 0, 0, "k>8192 vec global"},
            {8200, 8208, 1, 4, "k>8192 unaligned x + dst"},
            {37, 40, 1, 0, "odd k scalar"},
            {24, 24, 0, 0, "tiny k=24"},
            {8, 8, 0, 0, "k=8"},
            {1, 1, 0, 0, "k=1"},
        };
        const uint32_t R = 3;
        size_t bad_bits = 0, bad_scale = 0, bad_deq = 0;
        for (const auto& cs : cases) {
            auto xv = rand_bf16(size_t(R) * cs.k, -2.0f, 2.0f);
            xv[size_t(cs.k) / 2] = f2bf(11.5f); // row-0 outlier
            // Canonical: aligned, dense, dst aligned.
            Buf bc = make_buf_from(xv), fc = make_buf(size_t(R) * cs.k + 32), sc = make_buf(R * 4);
            // Case under test.
            Buf bx = make_buf((size_t(R) * cs.xs + cs.x_off + 16) * 2);
            for (uint32_t r = 0; r < R; ++r)
                std::memcpy(bx.as<uint16_t>() + cs.x_off + size_t(r) * cs.xs, xv.data() + size_t(r) * cs.k, size_t(cs.k) * 2);
            Buf fx = make_buf(size_t(R) * cs.k + cs.dst_off + 32), sx = make_buf(R * 4);
            REQUIRE_OK(run_frame([&](CudaStream& s) {
                TRY_ST(f8::quantize_bf16_to_fp8_row(s, bc.view(), fc.at(0, size_t(R) * cs.k), sc.view(), R, cs.k));
                return f8::quantize_bf16_to_fp8_row(s, bx.at(uint64_t(cs.x_off) * 2, (size_t(R - 1) * cs.xs + cs.k) * 2),
                                                    fx.at(cs.dst_off, size_t(R) * cs.k), sx.view(), R, cs.k, cs.xs);
            }));
            if (std::memcmp(fc.as<uint8_t>(), fx.as<uint8_t>() + cs.dst_off, size_t(R) * cs.k) != 0 ||
                std::memcmp(sc.as<uint8_t>(), sx.as<uint8_t>(), R * 4) != 0) {
                ++bad_bits;
                std::printf("    [quant mismatch] k=%u %s\n", cs.k, cs.what);
            }
            for (uint32_t r = 0; r < R; ++r) {
                float amax = 0.f;
                for (uint32_t i = 0; i < cs.k; ++i) amax = std::max(amax, std::fabs(bf2f(xv[size_t(r) * cs.k + i])));
                const double ref_scale = std::max(double(amax) / 448.0, 1e-30);
                const double got_scale = sx.as<float>()[r];
                if (std::fabs(got_scale - ref_scale) > 1e-5 * ref_scale) ++bad_scale;
                for (uint32_t i = 0; i < cs.k; ++i) {
                    const double deq = e4m3_to_double(fx.as<uint8_t>()[cs.dst_off + size_t(r) * cs.k + i]) * got_scale;
                    const double xr = bf2f(xv[size_t(r) * cs.k + i]);
                    if (!(std::fabs(deq - xr) <= 0.07 * std::fabs(xr) + got_scale * std::ldexp(1.0, -9))) ++bad_deq;
                }
            }
        }
        report(bad_bits == 0 && bad_scale == 0 && bad_deq == 0,
               "quantize_bf16_to_fp8_row %zu shape/alignment cases: %zu non-canonical, %zu bad scales, %zu bad dequant",
               sizeof(cases) / sizeof(cases[0]), bad_bits, bad_scale, bad_deq);
    }

    // ---- 3. G0: R = 1 vs R = 2,3,4,5,6,7,8 (every row) 0-bit identical, new 8-warp SMEM-tiled GEMV --------------------
    {
        struct Sh { uint32_t N, Kd; const char* tag; };
        const Sh shapes[] = {
            {1, 16, "N=1 K=16 (lanes without chunks)"},
            {9, 256, "N tail, K=256 (kv16<32)"},
            {37, 1008, "K<1024 (kv16=63)"},
            {1001, 1040, "kv16=65 (tail tile 1 chunk)"},
            {600, 1536, "kv16=96 (64+32)"},
            {700, 1552, "kv16=97 (64+33)"},
            {513, 2048, "K=2048"},
            {520, 4096, "K=4096 (new-kernel boundary)"},
            {520, 4112, "K=4112 (> 4096, bigk kernel)"},
            {600, 8192, "K=8192 (bigk)"},
        };
        const uint32_t Rs[] = {2, 3, 4, 5, 6, 7, 8};
        const uint32_t hc_count = 4;
        size_t cases = 0, bad_y = 0, bad_hc = 0, sentinels = 0;
        for (const auto& sh : shapes) {
            const uint32_t Rmax = 8, xs = sh.Kd + 8, ys = sh.N + 4;
            const uint32_t hs = hc_count * sh.N + 4, is = hc_count + 1;
            auto w = rbytes(size_t(sh.N) * sh.Kd);
            auto rs = rand_f32(sh.N, -0.25f, 0.25f);
            auto x = rand_bf16(size_t(Rmax) * xs, -1.5f, 1.5f);
            auto hc_init = rand_bf16(size_t(Rmax) * hs, -1.0f, 1.0f);
            auto inj = rand_bf16(size_t(Rmax) * is, -0.5f, 0.5f);
            // 16B-offset (not 256B-aligned) weights and activations.
            Buf bw = make_buf(w.size() + 16), bx = make_buf((x.size() + 8) * 2);
            std::memcpy(bw.as<uint8_t>() + 16, w.data(), w.size());
            std::memcpy(bx.as<uint16_t>() + 8, x.data(), x.size() * 2);
            Buf brs = make_buf_from(rs), binj = make_buf_from(inj);

            for (int mode = 0; mode < 3; ++mode) {
                const bool     out_f32 = (mode == 1), hc_fuse = (mode == 2);
                const uint32_t eb = out_f32 ? 4u : 2u;
                // R = 1 reference for each of the 8 rows.
                Buf y1 = make_buf(size_t(Rmax) * ys * eb), hc1 = make_buf_from(hc_init);
                fill_sentinel(y1);
                auto setup = [&](f8::Fp8RowGemvArgs& a, uint32_t r0, uint32_t rows, const Buf& y, const Buf& hcx) {
                    a.x = bx.at(16 + uint64_t(r0) * xs * 2, (uint64_t(rows - 1) * xs + sh.Kd) * 2);
                    a.w = bw.at(16, w.size()); a.row_scale = brs.view();
                    a.y = y.at(uint64_t(r0) * ys * eb, (uint64_t(rows - 1) * ys + sh.N) * eb);
                    a.rows = rows; a.n = sh.N; a.k = sh.Kd; a.x_stride = xs; a.y_stride = ys;
                    a.out_f32 = out_f32; a.hc_fuse = hc_fuse; a.hc_count = hc_count;
                    a.hc_row_stride = hs; a.inj_stride = is;
                    if (hc_fuse) {
                        a.hc_x = hcx.at(uint64_t(r0) * hs * 2, (uint64_t(rows - 1) * hs + hc_count * sh.N) * 2);
                        a.hc_inj = binj.at(uint64_t(r0) * is * 2, (uint64_t(rows - 1) * is + hc_count) * 2);
                    }
                };
                REQUIRE_OK(run_frame([&](CudaStream& s) {
                    for (uint32_t r = 0; r < Rmax; ++r) {
                        f8::Fp8RowGemvArgs a;
                        setup(a, r, 1, y1, hc1);
                        TRY_ST(f8::fp8row_gemv_exact(s, a));
                    }
                    return Status::Ok();
                }));
                for (uint32_t r = 0; r < Rmax; ++r) {
                    if (out_f32) sentinels += count_sentinel_u32(y1.as<uint32_t>() + size_t(r) * ys, sh.N);
                    else sentinels += count_sentinel_u16(y1.as<uint16_t>() + size_t(r) * ys, sh.N);
                }
                for (uint32_t RR : Rs) {
                    ++cases;
                    Buf yR = make_buf(size_t(Rmax) * ys * eb), hcR = make_buf_from(hc_init);
                    fill_sentinel(yR);
                    REQUIRE_OK(run_frame([&](CudaStream& s) {
                        f8::Fp8RowGemvArgs a;
                        setup(a, 0, RR, yR, hcR);
                        return f8::fp8row_gemv_exact(s, a);
                    }));
                    bool y_ok = true;
                    for (uint32_t r = 0; r < RR; ++r) {
                        y_ok = y_ok && std::memcmp(y1.as<uint8_t>() + size_t(r) * ys * eb,
                                                   yR.as<uint8_t>() + size_t(r) * ys * eb, size_t(sh.N) * eb) == 0;
                    }
                    if (!y_ok) {
                        ++bad_y;
                        std::printf("    [G0 mismatch] %s mode=%d R=%u\n", sh.tag, mode, RR);
                    }
                    if (hc_fuse) {
                        for (uint32_t r = 0; r < RR; ++r) {
                            if (std::memcmp(hc1.as<uint8_t>() + size_t(r) * hs * 2, hcR.as<uint8_t>() + size_t(r) * hs * 2,
                                            size_t(hs) * 2) != 0) {
                                ++bad_hc;
                                break;
                            }
                        }
                    }
                }
            }
        }
        report(sentinels == 0 && bad_y == 0 && bad_hc == 0,
               "fp8row_gemv_exact (8-warp SMEM-tiled R=2..8) R=1 == R={2,3,4,5,6,7,8} every row, %zu cases "
               "(K=16..8192, N tails, padded strides, 16B-offset x/w, bf16/f32/hc_fuse): %zu bad_y, %zu bad_hc, %zu sentinels",
               cases, bad_y, bad_hc, sentinels);
    }
    f8::release_resources();
}

// =========================================================================================================
// v0.12 HeadScreen: fast Tier-1 NVFP4 pass1 (c = 1 + buckets 2/4/8/16) vs STATOR_NO_V12_HEADSCREEN_FAST=1, and the
// STATOR_NO_V12_PROMPT_HEADSCREEN rollback flag grammar.
// =========================================================================================================
constexpr const char* kV12HsFastEnv   = "STATOR_NO_V12_HEADSCREEN_FAST";
constexpr const char* kV12PromptHsEnv = "STATOR_NO_V12_PROMPT_HEADSCREEN";

// RAII env override (value == nullptr => unset) restoring the previous value (an early return never leaks the flag).
struct EnvOverride {
    std::string name;
    std::string prev;
    bool        had = false;
    EnvOverride(const char* n, const char* value) : name(n) {
        if (const char* p = std::getenv(n)) {
            prev = p;
            had  = true;
        }
        if (value != nullptr) setenv(n, value, 1);
        else unsetenv(n);
    }
    ~EnvOverride() {
        if (had) setenv(name.c_str(), prev.c_str(), 1);
        else unsetenv(name.c_str());
    }
    EnvOverride(const EnvOverride&) = delete;
    EnvOverride& operator=(const EnvOverride&) = delete;
};

// Both v0.12 rollback flags use the shared qw4_env_flag_set grammar (the HeadScreen launchers and the engine's
// prompt_head_screen_enabled() wrap exactly this), re-read on every call: unset / "" / "0" => feature ON; anything else
// => rollback.
void test_v12_headscreen_env_cpu() {
    std::printf("\n== v0.12 rollback flags (STATOR_NO_V12_HEADSCREEN_FAST / STATOR_NO_V12_PROMPT_HEADSCREEN) ==\n");
    struct Case {
        const char* value;
        bool        set;
    };
    const Case cases[] = {{nullptr, false}, {"", false},   {"0", false}, {"1", true},
                          {"true", true},   {"00", true}, {" ", true},  {nullptr, false}};
    for (const char* name : {kV12HsFastEnv, kV12PromptHsEnv}) {
        const bool start = qw4_env_flag_set(name);
        size_t     bad   = 0;
        for (const Case& c : cases) {
            EnvOverride ov(name, c.value);
            bad += (qw4_env_flag_set(name) != c.set) ? 1u : 0u;
        }
        bad += (qw4_env_flag_set(name) != start) ? 1u : 0u; // the previous value is restored
        report(bad == 0, "%s: unset/''/'0' => enabled, '1'/'true'/'00'/' ' => rollback, re-read per call, restored "
                         "(%zu bad)", name, bad);
    }
}

inline double e2m1_to_double(uint32_t n) {
    static const double kMag[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    const double        v       = kMag[n & 7u];
    return (n & 8u) != 0u ? -v : v;
}

inline uint16_t rand_bf16_subnormal() { return uint16_t((irand(0, 1) << 15) | irand(1, 127)); }

// Captures `rec` on the suite stream (cudaStreamCaptureModeGlobal: any unsafe CUDA call inside invalidates it) and
// instantiates it. Returns nullptr (error text in *err, non-sticky error cleared) when recording / capture / instantiate
// fails.
template <typename F> cudaGraphExec_t capture_exec(F&& rec, std::string* err) {
    CudaStream&        s  = *g_gpu->stream;
    const cudaStream_t rs = static_cast<cudaStream_t>(s.raw_stream());
    if (cudaStreamBeginCapture(rs, cudaStreamCaptureModeGlobal) != cudaSuccess) {
        *err = cudaGetErrorString(cudaGetLastError());
        return nullptr;
    }
    const Status      st = rec(s);
    cudaGraph_t       g  = nullptr;
    const cudaError_t ee = cudaStreamEndCapture(rs, &g);
    cudaGraphExec_t   ge = nullptr;
    if (st.ok() && ee == cudaSuccess && g != nullptr && cudaGraphInstantiate(&ge, g, 0ULL) != cudaSuccess) {
        ge = nullptr;
    }
    if (g != nullptr) (void)cudaGraphDestroy(g);
    if (ge == nullptr) {
        *err = !st.ok() ? st.message : std::string(cudaGetErrorString(ee != cudaSuccess ? ee : cudaGetLastError()));
        (void)cudaGetLastError();
    }
    return ge;
}

// Launches `ge` on the suite stream and waits; false on any launch / execution error.
bool graph_replay(cudaGraphExec_t ge) {
    CudaStream&       s  = *g_gpu->stream;
    const cudaError_t le = cudaGraphLaunch(ge, static_cast<cudaStream_t>(s.raw_stream()));
    const Status      st = s.synchronize();
    const cudaError_t ce = cudaGetLastError();
    return le == cudaSuccess && st.ok() && ce == cudaSuccess;
}

// Per-path tallies, index 0 = v0.12 fast, 1 = STATOR_NO_V12_HEADSCREEN_FAST=1 rollback.
struct HsV12Tally {
    size_t trials[2]   = {};
    size_t bad_tok[2]  = {};
    size_t canary[2]   = {};
    size_t sentinel[2] = {};
    size_t bad_tol[2]  = {};
    size_t inactive[2] = {};
    size_t tier1[2]    = {}; // slots resolved by Tier 1 (no Tier 2, no full fallback)
    size_t pruned[2]   = {}; // Tier-1 slots that kept < V / 4 candidates (the screen actually pruned)
    size_t subn[2]     = {}; // subnormal-x rows whose twin approx is far above tolerance (non-.ftz proof)
};

// Exact top-1 lossless contract of the fast Tier-1 NVFP4 pass1 (pass1 -> candidates_nvfp4 -> exact BF16 pass2):
//   * qw4_head_screen_candidates (c = 1) and qw4_head_screen_batch (live B of bucket: 1/1 2/2 3/4 4/4 5/8 8/8 11/16
//     16/16) return the argmax of the eager qw4_bf16_gemv FP32 logits (lowest id on ties) with the fast pass ON and with
//     STATOR_NO_V12_HEADSCREEN_FAST=1, eager calls re-reading the flag each time;
//   * every live approx[b, v] is written (0xFF sentinel) and within the FP32 summation bound of a CPU FP64 twin of the
//     NVFP4 dequantisation (s_row * e2m1 * e4m3); inactive approx rows / token slots and 4 canary slots are untouched;
//   * subnormal BF16 x (every element) still reaches approx (a .ftz flush would give exactly 0 and fail the twin);
//   * edge values: -0, zero x rows (all-tie overflow of the 4-chunk bound), 2^66-scaled x, an all-zero and an all-
//     subnormal lm_head row, exact duplicate rows 7 / V/2 / V-1 (ties -> 7);
//   * shapes: D = 2048 (bucket 16 => 64 KiB opt-in BF16 staging), D = 160 (D % 64 != 0, 5 chunks/row), D = 8192
//     (bucket 4 = 64 KiB opt-in, buckets 8 / 16 => __ldg fallback); V < 4096 and V % 8 != 0.
void test_v12_headscreen_fast() {
    std::printf("\n== v0.12 HeadScreen fast Tier-1 NVFP4 pass1 (c = 1, buckets 2/4/8/16) vs rollback ==\n");
    EnvOverride hs_on("STATOR_NO_V02_HEAD_SCREEN", nullptr);
    EnvOverride nv_on("STATOR_NO_V08_NVFP4_HEAD_SCREEN", nullptr);
    CudaDevice& dev = *g_gpu->dev;

    struct Shape {
        uint32_t V, D;
    };
    const Shape        shapes[]   = {{1537u, 2048u}, {613u, 160u}, {389u, 8192u}};
    const uint32_t     kLive[][2] = {{1u, 1u}, {2u, 2u}, {3u, 4u}, {4u, 4u}, {5u, 8u}, {8u, 8u}, {11u, 16u}, {16u, 16u}};
    constexpr uint32_t kRows      = kMaxHeadScreenBatch;
    constexpr uint32_t kKinds     = 4u;
    constexpr uint32_t kTokSlots  = kRows + 4u;
    constexpr int32_t  kCanary    = -777;

    for (const Shape& sh : shapes) {
        const uint32_t V = sh.V, D = sh.D;
        const float    ws = 1.7f / std::sqrt(float(D));
        std::vector<uint16_t> w = rand_bf16(size_t(V) * D, -ws, ws);
        std::fill_n(w.begin() + size_t(1) * D, D, uint16_t(0));
        for (uint32_t d = 0; d < D; ++d) w[size_t(2) * D + d] = rand_bf16_subnormal();
        std::copy_n(w.begin() + size_t(7) * D, D, w.begin() + size_t(V / 2u) * D);
        std::copy_n(w.begin() + size_t(7) * D, D, w.begin() + size_t(V - 1u) * D);
        Buf bw = make_buf_from(w);

        HeadScreenState hs;
        REQUIRE_OK(run_frame([&](CudaStream& s) { return head_screen_build(dev, s, bw.view(), V, D, &hs); }));
        REQUIRE_OK(run_frame([&](CudaStream& s) { return head_screen_build_draft_nvfp4(dev, s, bw.view(), V, D, &hs); }));
        if (!report(hs.valid() && hs.draft_valid() && hs.draft_vocab == V && hs.draft_dim == D,
                    "V=%u D=%u: FP8 + NVFP4 HeadScreen built (draft_valid)", V, D)) {
            return;
        }

        // CPU FP64 twin of the NVFP4 dequantisation: W_hat[v, d] / s_row[v] = e2m1(code) * e4m3(sb[v, d / 16]) (exact).
        std::vector<uint8_t> q(size_t(V) * D / 2u), sbv(size_t(V) * D / 16u);
        std::vector<float>   srow(V);
        REQUIRE_OK(run_frame([&](CudaStream& s) {
            TRY_ST(s.copy_d2h_async(q.data(), hs.draft_w_q.view(), q.size()));
            TRY_ST(s.copy_d2h_async(sbv.data(), hs.draft_sb.view(), sbv.size()));
            return s.copy_d2h_async(srow.data(), hs.draft_s_row.view(), uint64_t(V) * 4u);
        }));
        std::vector<double> wdec(size_t(V) * D);
        for (uint32_t v = 0; v < V; ++v) {
            for (uint32_t d = 0; d < D; ++d) {
                const size_t  e    = size_t(v) * D + d;
                const uint8_t byte = q[e / 2u];
                const uint32_t nib = (d & 1u) != 0u ? uint32_t(byte >> 4) : uint32_t(byte & 0xFu);
                wdec[e] = e2m1_to_double(nib) * e4m3_to_double(sbv[size_t(v) * (D / 16u) + d / 16u]);
            }
        }
        // gamma bound of any FP32 summation tree of depth <= D + 8 (v0.12: D / 2 + 7; v0.9: <= D + 6), plus subnormal
        // absolute rounding of the final s_row multiply.
        const double gam = 2.0 * (double(std::max(D, 32u)) + 8.0) * std::ldexp(1.0, -24);

        Buf bctrl = make_buf(sizeof(Qw4BatchCtrl));
        Buf btok  = make_buf(uint64_t(kTokSlots) * 4u);
        std::vector<Qw4HeadScreenWork> wk(kRows);
        HsV12Tally c1, bt;
        size_t     ref_sentinel = 0;
        // The flag must really switch kernels: the 2-accumulator tree rounds differently, so on random data (kind 0)
        // the fast and rollback approx arrays differ bitwise somewhere (identical tokens alone could not tell).
        size_t      flag_diff_c1 = 0, flag_diff_bt = 0;
        size_t      cap_runs = 0, cap_bad = 0;
        std::string cap_err;

        for (uint32_t kind = 0; kind < kKinds; ++kind) {
            // 0: uniform +-1; 1: even rows = lm_head row 7 (ties 7 / V/2 / V-1, sharp max => pruning), odd rows random;
            // 2: every element a BF16 subnormal; 3: rows % 3 == 0 zero, == 1 scaled by 2^66, == 2 random with -0 /
            //    subnormal sprinkles.
            std::vector<uint16_t> x(size_t(kRows) * D);
            for (uint32_t b = 0; b < kRows; ++b) {
                for (uint32_t d = 0; d < D; ++d) {
                    uint16_t v = 0;
                    if (kind == 0u) {
                        v = f2bf(urand(-1.0f, 1.0f));
                    } else if (kind == 1u) {
                        v = (b % 2u == 0u) ? w[size_t(7) * D + d] : f2bf(urand(-1.0f, 1.0f));
                    } else if (kind == 2u) {
                        v = rand_bf16_subnormal();
                    } else if (b % 3u == 0u) {
                        v = 0;
                    } else if (b % 3u == 1u) {
                        v = f2bf(std::ldexp(urand(-1.0f, 1.0f), 66));
                    } else {
                        v = (d % 7u == 0u) ? rand_bf16_subnormal()
                                           : (d % 11u == 0u ? uint16_t(0x8000u) : f2bf(urand(-1.0f, 1.0f)));
                    }
                    x[size_t(b) * D + d] = v;
                }
            }
            Buf bx   = make_buf_from(x);
            Buf blog = make_buf(uint64_t(kRows) * V * 4u);
            fill_sentinel(blog);
            REQUIRE_OK(run_frame([&](CudaStream& s) {
                for (uint32_t b = 0; b < kRows; ++b) {
                    Bf16GemvArgs a;
                    a.x = bx.at(uint64_t(b) * D * 2u, uint64_t(D) * 2u); a.w = bw.view();
                    a.y = blog.at(uint64_t(b) * V * 4u, uint64_t(V) * 4u); a.rows = 1; a.n = V; a.k = D;
                    a.out_f32 = true;
                    TRY_ST(K().bf16_gemv(s, a));
                }
                return Status::Ok();
            }));
            ref_sentinel += count_sentinel_u32(blog.as<uint32_t>(), size_t(kRows) * V);
            std::vector<int32_t> ref(kRows, 0);
            for (uint32_t b = 0; b < kRows; ++b) {
                const float* l    = blog.as<float>() + size_t(b) * V;
                uint32_t     best = 0;
                for (uint32_t v = 1; v < V; ++v) {
                    if (l[v] > l[best]) best = v; // strict: lowest id on ties
                }
                ref[b] = int32_t(best);
            }
            std::vector<double> aref(size_t(kRows) * V), tolv(size_t(kRows) * V);
            {
                std::vector<double> xd(D);
                for (uint32_t b = 0; b < kRows; ++b) {
                    for (uint32_t d = 0; d < D; ++d) xd[d] = bf2f(x[size_t(b) * D + d]);
                    for (uint32_t v = 0; v < V; ++v) {
                        const double* wr = wdec.data() + size_t(v) * D;
                        double        s = 0.0, sa = 0.0;
                        for (uint32_t d = 0; d < D; ++d) {
                            const double t = wr[d] * xd[d];
                            s += t;
                            sa += std::fabs(t);
                        }
                        const double sr         = double(srow[v]);
                        aref[size_t(b) * V + v] = sr * s;
                        tolv[size_t(b) * V + v] = gam * std::fabs(sr) * sa + 1e-44;
                    }
                }
            }
            // Checks approx row `b` (host copy `ap`, V floats) of a slot that stayed on Tier 1.
            auto check_approx = [&](HsV12Tally& t, uint32_t m, const float* ap, uint32_t b) {
                for (uint32_t v = 0; v < V; ++v) {
                    uint32_t bits;
                    std::memcpy(&bits, &ap[v], 4);
                    const double r = aref[size_t(b) * V + v], tl = tolv[size_t(b) * V + v];
                    if (bits == 0xFFFFFFFFu) {
                        ++t.sentinel[m];
                    } else if (!(std::fabs(double(ap[v]) - r) <= tl)) {
                        ++t.bad_tol[m];
                    } else if (kind == 2u && std::fabs(r) > 2.0 * tl) {
                        ++t.subn[m]; // passed although a .ftz flush (approx == 0) would have failed the bound
                    }
                }
            };
            auto tally_work = [&](HsV12Tally& t, uint32_t m, const Qw4HeadScreenWork& wkb) {
                if (wkb.used_fallback == 0u && wkb.used_tier2 == 0u) {
                    ++t.tier1[m];
                    if (wkb.tier1_cand_count < V / 4u) ++t.pruned[m];
                }
            };

            std::vector<float> c1_ap_fast, bt_ap_fast; // kind 0: fast-path approx of c = 1 row 0 / batch 16 of 16
            for (uint32_t m = 0; m < 2u; ++m) {
                EnvOverride fast_ov(kV12HsFastEnv, m == 0u ? nullptr : "1");
                // ---- c = 1: qw4_head_screen_candidates over every x row ----
                std::vector<float> ap(V);
                for (uint32_t b = 0; b < kRows; ++b) {
                    for (uint32_t i = 0; i < kTokSlots; ++i) btok.as<int32_t>()[i] = kCanary;
                    REQUIRE_OK(run_frame([&](CudaStream& s) {
                        TRY_ST(s.memset_async(hs.approx.view(), 0xFF, uint64_t(V) * 4u));
                        TRY_ST(qw4_head_screen_candidates(s, hs, bw.view(), bx.at(uint64_t(b) * D * 2u, uint64_t(D) * 2u),
                                                          btok.at(0, 4u)));
                        TRY_ST(s.copy_d2h_async(ap.data(), hs.approx.view(), uint64_t(V) * 4u));
                        return s.copy_d2h_async(wk.data(), hs.work.view(), sizeof(Qw4HeadScreenWork));
                    }));
                    ++c1.trials[m];
                    const int32_t* t = btok.as<int32_t>();
                    if (t[0] != ref[b] || wk[0].out_token != ref[b]) ++c1.bad_tok[m];
                    for (uint32_t i = 1; i < kTokSlots; ++i) c1.canary[m] += (t[i] != kCanary) ? 1u : 0u;
                    tally_work(c1, m, wk[0]);
                    if (wk[0].used_tier2 == 0u) check_approx(c1, m, ap.data(), b);
                    if (kind == 0u && b == 0u) {
                        if (m == 0u) c1_ap_fast = ap;
                        else if (std::memcmp(c1_ap_fast.data(), ap.data(), size_t(V) * 4u) != 0) ++flag_diff_c1;
                    }
                }
                // ---- batched: qw4_head_screen_batch, live B of batch_bucket ----
                std::vector<float> bap(size_t(kRows) * V);
                for (const auto& lb : kLive) {
                    const uint32_t B = lb[0], bucket = lb[1];
                    bctrl.as<Qw4BatchCtrl>()->active_count = B;
                    for (uint32_t i = 0; i < kTokSlots; ++i) btok.as<int32_t>()[i] = kCanary;
                    REQUIRE_OK(run_frame([&](CudaStream& s) {
                        TRY_ST(s.memset_async(hs.batch_approx.view(), 0xFF, uint64_t(kRows) * V * 4u));
                        TRY_ST(qw4_head_screen_batch(s, hs, bctrl.view().dev_ptr<const Qw4BatchCtrl>(), bw.view(),
                                                     bx.at(0, uint64_t(bucket) * D * 2u), bucket,
                                                     btok.at(0, uint64_t(bucket) * 4u)));
                        TRY_ST(s.copy_d2h_async(bap.data(), hs.batch_approx.view(), uint64_t(kRows) * V * 4u));
                        return s.copy_d2h_async(wk.data(), hs.batch_work.view(), uint64_t(B) * sizeof(Qw4HeadScreenWork));
                    }));
                    ++bt.trials[m];
                    const int32_t* t = btok.as<int32_t>();
                    for (uint32_t b = 0; b < kTokSlots; ++b) {
                        if (b < B) {
                            if (t[b] != ref[b] || wk[b].out_token != ref[b]) ++bt.bad_tok[m];
                        } else {
                            bt.canary[m] += (t[b] != kCanary) ? 1u : 0u; // inactive slots + canaries
                        }
                    }
                    for (uint32_t b = 0; b < kRows; ++b) {
                        const float* ab = bap.data() + size_t(b) * V;
                        if (b < B) {
                            tally_work(bt, m, wk[b]);
                            if (wk[b].used_tier2 == 0u) check_approx(bt, m, ab, b);
                        } else {
                            bt.inactive[m] += count_sentinel_u32(reinterpret_cast<const uint32_t*>(ab), V) != V ? 1u : 0u;
                        }
                    }
                    if (kind == 0u && B == kRows) {
                        if (m == 0u) bt_ap_fast = bap;
                        else if (std::memcmp(bt_ap_fast.data(), bap.data(), bap.size() * 4u) != 0) ++flag_diff_bt;
                    }
                }
            }

            if (kind == 1u) {
                // Warm CUDA-graph capture of the FAST path (head_screen_build_draft_nvfp4 already armed the opt-in cap
                // and the occupancy cache in-process, so recording performs lookups only; a cold capture is not
                // exercised here). Global capture mode invalidates the graph on any unsafe CUDA call; replays must
                // accept the recorded dynamic SMEM (bucket 16 at D = 2048 / bucket 4..16 at D = 8192 => opt-in or
                // __ldg) and re-read x / ctrl from device memory (new x row, partial active_count, no re-capture).
                EnvOverride fast_on(kV12HsFastEnv, nullptr);
                {
                    Buf             bxg = make_buf(uint64_t(D) * 2u);
                    cudaGraphExec_t ge  = capture_exec(
                        [&](CudaStream& s) {
                            return qw4_head_screen_candidates(s, hs, bw.view(), bxg.view(), btok.at(0, 4u));
                        },
                        &cap_err);
                    ++cap_runs;
                    if (ge == nullptr) {
                        ++cap_bad;
                    } else {
                        for (uint32_t r = 0; r < 2u; ++r) {
                            std::memcpy(bxg.as<uint16_t>(), x.data() + size_t(r) * D, size_t(D) * 2u);
                            btok.as<int32_t>()[0] = kCanary;
                            if (!graph_replay(ge) || btok.as<int32_t>()[0] != ref[r]) ++cap_bad;
                        }
                        (void)cudaGraphExecDestroy(ge);
                    }
                }
                for (const uint32_t bucket : {8u, 16u}) {
                    cudaGraphExec_t ge = capture_exec(
                        [&](CudaStream& s) {
                            return qw4_head_screen_batch(s, hs, bctrl.view().dev_ptr<const Qw4BatchCtrl>(), bw.view(),
                                                         bx.at(0, uint64_t(bucket) * D * 2u), bucket,
                                                         btok.at(0, uint64_t(bucket) * 4u));
                        },
                        &cap_err);
                    ++cap_runs;
                    if (ge == nullptr) {
                        ++cap_bad;
                        continue;
                    }
                    for (const uint32_t B : {bucket, 5u}) {
                        bctrl.as<Qw4BatchCtrl>()->active_count = B;
                        for (uint32_t i = 0; i < kTokSlots; ++i) btok.as<int32_t>()[i] = kCanary;
                        if (!graph_replay(ge)) {
                            ++cap_bad;
                            continue;
                        }
                        const int32_t* t = btok.as<int32_t>();
                        for (uint32_t b = 0; b < kTokSlots; ++b) {
                            if (t[b] != (b < B ? ref[b] : kCanary)) ++cap_bad;
                        }
                    }
                    (void)cudaGraphExecDestroy(ge);
                }
            }
        }

        auto both = [](const size_t (&a)[2]) { return a[0] + a[1]; };
        report(ref_sentinel == 0 && both(c1.bad_tok) == 0 && both(c1.canary) == 0,
               "V=%u D=%u c=1: token == eager BF16 argmax, fast %zu/%zu + rollback %zu/%zu trials, %zu canary hits, "
               "%zu ref sentinels",
               V, D, c1.trials[0] - c1.bad_tok[0], c1.trials[0], c1.trials[1] - c1.bad_tok[1], c1.trials[1],
               both(c1.canary), ref_sentinel);
        report(both(c1.sentinel) == 0 && both(c1.bad_tol) == 0,
               "V=%u D=%u c=1: approx[v] written + within FP32 bound of the NVFP4 FP64 twin (fast %zu/%zu bad/sentinel, "
               "rollback %zu/%zu)",
               V, D, c1.bad_tol[0], c1.sentinel[0], c1.bad_tol[1], c1.sentinel[1]);
        report(both(bt.bad_tok) == 0 && both(bt.canary) == 0,
               "V=%u D=%u batch (B/bucket 1/1..16/16): tokens == eager BF16 argmax, fast %zu + rollback %zu bad over "
               "%zu + %zu calls, %zu inactive/canary slot hits",
               V, D, bt.bad_tok[0], bt.bad_tok[1], bt.trials[0], bt.trials[1], both(bt.canary));
        report(both(bt.sentinel) == 0 && both(bt.bad_tol) == 0 && both(bt.inactive) == 0,
               "V=%u D=%u batch: live approx rows written + within twin bound (fast %zu/%zu, rollback %zu/%zu "
               "bad/sentinel), inactive approx rows untouched (%zu touched)",
               V, D, bt.bad_tol[0], bt.sentinel[0], bt.bad_tol[1], bt.sentinel[1], both(bt.inactive));
        const bool nonvac = c1.tier1[0] > 0 && c1.tier1[1] > 0 && bt.tier1[0] > 0 && bt.tier1[1] > 0 &&
                            c1.pruned[0] > 0 && c1.pruned[1] > 0 && bt.pruned[0] > 0 && bt.pruned[1] > 0 &&
                            c1.subn[0] > 0 && c1.subn[1] > 0 && bt.subn[0] > 0 && bt.subn[1] > 0 &&
                            flag_diff_c1 > 0 && flag_diff_bt > 0;
        report(nonvac,
               "V=%u D=%u non-vacuous: Tier-1 resolved c1 %zu/%zu bt %zu/%zu, pruned (< V/4 cand) c1 %zu/%zu bt "
               "%zu/%zu, non-.ftz subnormal-x approx hits c1 %zu/%zu bt %zu/%zu (fast/rollback), flag switches the "
               "kernel (approx bits differ: c1 %zu, bt %zu)",
               V, D, c1.tier1[0], c1.tier1[1], bt.tier1[0], bt.tier1[1], c1.pruned[0], c1.pruned[1], bt.pruned[0],
               bt.pruned[1], c1.subn[0], c1.subn[1], bt.subn[0], bt.subn[1], flag_diff_c1, flag_diff_bt);
        report(cap_runs == 3 && cap_bad == 0,
               "V=%u D=%u warm CUDA-graph capture (fast): c=1 + buckets 8/16 recorded (global mode) and replayed with "
               "new x / active_count 5 == eager argmax, inactive slots untouched (%zu captures, %zu bad%s%s)",
               V, D, cap_runs, cap_bad, cap_err.empty() ? "" : "; ", cap_err.c_str());
    }
}

// RAII env override: saves the current value of `name`, sets it (nullptr = unset) and restores it on scope exit, so an
// early return never leaks a rollback flag into later tests.
struct EnvRestore {
    const char* name;
    std::string prev;
    bool        had = false;
    explicit EnvRestore(const char* n) : name(n) {
        if (const char* p = std::getenv(n)) {
            prev = p;
            had  = true;
        }
    }
    void set(const char* value) const {
        if (value != nullptr) setenv(name, value, 1);
        else unsetenv(name);
    }
    ~EnvRestore() {
        if (had) setenv(name, prev.c_str(), 1);
        else unsetenv(name);
    }
    EnvRestore(const EnvRestore&) = delete;
    EnvRestore& operator=(const EnvRestore&) = delete;
};

// v0.17 (1/3): HC_DROP_NORMED. hc_norm_quant_inj(drop_normed = STATOR_NO_V17_HC_DROP_NORMED unset) + hc_normed_from_rs
// must be bitwise identical to the v0.16 path (env = 1): normed, x_fp8, x_scale, inj_raw. D = 2048, HC = 4 (the only
// geometry the fused kernel handles), rows in {32, 33, 4096, 4097}; random / zero / subnormal / +-65504 inputs.
void test_v17_hc_drop_normed() {
    std::printf("\n== v0.17 HC_DROP_NORMED: drop_normed + hc_normed_from_rs == v0.16 normed path (0-bit) ==\n");
    namespace f8 = stator::qwen4::fp8row;
    EnvRestore e_drop(f8::kHcDropNormedDisableEnv), e_fuse(f8::kHcFuseDisableEnv);
    e_fuse.set(nullptr);
    e_drop.set(nullptr);
    const bool on_default = f8::hc_drop_normed_enabled();
    e_drop.set("1");
    const bool off_with_flag = !f8::hc_drop_normed_enabled();
    e_drop.set("0");
    const bool on_with_zero = f8::hc_drop_normed_enabled();
    e_drop.set(nullptr);
    report(on_default && off_with_flag && on_with_zero && f8::hc_drop_normed_enabled(),
           "STATOR_NO_V17_HC_DROP_NORMED live toggle (unset on, =1 off, =0 on)");

    constexpr uint32_t D = 2048u, HC = 4u, W = HC * D;
    struct HcOut {
        Buf normed, fp8, xs, inj, rs;
    };
    auto subnormal = [](size_t n) {
        std::vector<uint16_t> v(n);
        for (auto& e : v) e = uint16_t(uint32_t(irand(1, 0x7F)) | (irand(0, 1) ? 0x8000u : 0u));
        return v;
    };
    auto extremes = [](size_t n) {
        std::vector<uint16_t> v(n);
        for (auto& e : v) {
            const int pick = irand(0, 3);
            e = pick == 0 ? f2bf(65504.0f) : pick == 1 ? f2bf(-65504.0f) : f2bf(urand(-3.0f, 3.0f));
        }
        return v;
    };
    struct Kind { const char* tag; int id; };
    const Kind kinds[] = {{"random", 0}, {"zeros", 1}, {"subnormal", 2}, {"+-65504", 3}};
    const uint32_t row_list[] = {32u, 33u, 4096u, 4097u};

    for (const uint32_t rows : row_list) {
        for (const Kind& kd : kinds) {
            if (rows >= 4096u && (kd.id == 1 || kd.id == 2)) continue; // keep the large-shape runtime bounded
            for (const bool has_inj : {true, false}) {
                if (!has_inj && kd.id != 0) continue;
                const size_t n = size_t(rows) * W;
                std::vector<uint16_t> hx, hwn;
                switch (kd.id) {
                case 1: hx.assign(n, 0); hwn = rand_bf16(W, -0.5f, 0.5f); break;
                case 2: hx = subnormal(n); hwn = subnormal(W); break;
                case 3: hx = extremes(n); hwn = extremes(W); break;
                default: hx = rand_bf16(n, -1.5f, 1.5f); hwn = rand_bf16(W, -0.5f, 0.5f); break;
                }
                const Buf bx = make_buf_from(hx), bwn = make_buf_from(hwn);
                const Buf bwi = make_buf_from(rand_bf16(size_t(HC) * W, -0.25f, 0.25f));
                HcOut ref{make_buf(uint64_t(n) * 2u), make_buf(n), make_buf(uint64_t(rows) * 4u),
                          make_buf(uint64_t(rows) * HC * 2u), make_buf(uint64_t(rows) * HC * 4u)};
                HcOut drp{make_buf(uint64_t(n) * 2u), make_buf(n), make_buf(uint64_t(rows) * 4u),
                          make_buf(uint64_t(rows) * HC * 2u), make_buf(uint64_t(rows) * HC * 4u)};
                fill_sentinel(ref.normed);
                fill_sentinel(drp.normed);
                fill_sentinel(ref.rs);
                bool   h_ref = false, h_drp = false, drop_ref = true, drop_new = false;
                Status s_ref, s_drp;
                auto launch = [&](const char* env_value, HcOut& o, bool* handled, bool* drop_used, Status* hs) {
                    e_drop.set(env_value);
                    const bool drop = f8::hc_drop_normed_enabled();
                    *drop_used      = drop;
                    return run_frame([&](CudaStream& s) {
                        f8::HcNormQuantInjArgs ha{};
                        ha.x = bx.view(); ha.w_norm = bwn.view(); ha.w_inj = bwi.view();
                        ha.x_fp8 = o.fp8.view(); ha.x_scale = o.xs.view(); ha.inj_raw = o.inj.view();
                        ha.rows = rows; ha.d_model = D; ha.hc_count = HC; ha.eps = 1e-6f; ha.has_inj = has_inj;
                        ha.drop_normed = drop;
                        if (drop) ha.rs = o.rs.view();
                        else ha.normed = o.normed.view();
                        *handled = f8::hc_norm_quant_inj(s, ha, hs);
                        if (!hs->ok() || !*handled || !drop) return *hs;
                        f8::HcNormedFromRsArgs fa{};
                        fa.x = bx.view(); fa.w_norm = bwn.view(); fa.rs = o.rs.view(); fa.normed = o.normed.view();
                        fa.rows = rows; fa.d_model = D; fa.hc_count = HC;
                        return f8::hc_normed_from_rs(s, fa);
                    });
                };
                const Status r0 = launch("1", ref, &h_ref, &drop_ref, &s_ref);
                const Status r1 = launch(nullptr, drp, &h_drp, &drop_new, &s_drp);
                e_drop.set(nullptr);
                if (!h_ref && !h_drp && r0.ok() && r1.ok()) {
                    skip("HC_DROP_NORMED rows=%u %s inj=%d: hc_norm_quant_inj not handled (no FP8 TC path)", rows,
                         kd.tag, has_inj ? 1 : 0);
                    continue;
                }
                const bool ran = r0.ok() && r1.ok() && h_ref && h_drp && !drop_ref && drop_new;
                bool n_ok = false, f_ok = false, x_ok = false, i_ok = false;
                if (ran) {
                    n_ok = same_bytes(ref.normed.as<uint16_t>(), drp.normed.as<uint16_t>(), n * 2u);
                    f_ok = same_bytes(ref.fp8.as<uint8_t>(), drp.fp8.as<uint8_t>(), n);
                    x_ok = same_bytes(ref.xs.as<float>(), drp.xs.as<float>(), size_t(rows) * 4u);
                    i_ok = !has_inj || same_bytes(ref.inj.as<uint16_t>(), drp.inj.as<uint16_t>(),
                                                  size_t(rows) * HC * 2u);
                }
                report(ran && n_ok && f_ok && x_ok && i_ok,
                       "HC_DROP_NORMED rows=%u %s inj=%d: normed %s, x_fp8 %s, x_scale %s, inj_raw %s (%s%s)", rows,
                       kd.tag, has_inj ? 1 : 0, n_ok ? "==" : "DIFF", f_ok ? "==" : "DIFF", x_ok ? "==" : "DIFF",
                       i_ok ? "==" : "DIFF", r0.message.c_str(), r1.message.c_str());
            }
        }
    }
    // Argument validation: drop_normed without an rs view must be declined, not launched.
    {
        const uint32_t rows = 32u;
        const Buf bx  = make_buf_from(rand_bf16(size_t(rows) * W, -1.0f, 1.0f));
        const Buf bwn = make_buf_from(rand_bf16(W, -0.5f, 0.5f));
        const Buf fp8 = make_buf(size_t(rows) * W), xs = make_buf(rows * 4u);
        bool   handled = true;
        Status hs;
        REQUIRE_OK(run_frame([&](CudaStream& s) {
            f8::HcNormQuantInjArgs ha{};
            ha.x = bx.view(); ha.w_norm = bwn.view(); ha.x_fp8 = fp8.view(); ha.x_scale = xs.view();
            ha.rows = rows; ha.d_model = D; ha.hc_count = HC; ha.has_inj = false; ha.drop_normed = true;
            handled = f8::hc_norm_quant_inj(s, ha, &hs);
            return Status::Ok();
        }));
        report(!handled, "HC_DROP_NORMED drop_normed without rs view is declined (handled=%d)", handled ? 1 : 0);
    }
}

// v0.17 (2/3): FP8_COLD_TUNE. prewarm_fp8row_gemm (cold-L2 real-buffer tune) must run clean, the rollback flag toggles
// fp8_cold_tune_enabled() live, and fp8row_gemm_mma after cold tune matches the exact reference and the v0.11 path.
void test_v17_fp8_cold_tune() {
    std::printf("\n== v0.17 FP8_COLD_TUNE: prewarm runs clean, live toggle, gemm_mma parity vs baseline ==\n");
    namespace f8 = stator::qwen4::fp8row;
    EnvRestore e_cold(f8::kFp8ColdTuneDisableEnv);
    e_cold.set(nullptr);
    const bool on_default = f8::fp8_cold_tune_enabled();
    e_cold.set("1");
    const bool off_with_flag = !f8::fp8_cold_tune_enabled();
    e_cold.set("0");
    const bool on_with_zero = f8::fp8_cold_tune_enabled();
    e_cold.set(nullptr);
    report(on_default && off_with_flag && on_with_zero && f8::fp8_cold_tune_enabled(),
           "STATOR_NO_V17_FP8_COLD_TUNE live toggle (unset on, =1 off, =0 on)");

    struct Shape { uint32_t rows, N, Kd; };
    const Shape shapes[] = {{16, 256, 2048}, {192, 768, 2048}, {256, 512, 2048}};
    for (const Shape& sh : shapes) {
        const size_t ny = size_t(sh.rows) * sh.N;
        std::vector<uint8_t> w(size_t(sh.N) * sh.Kd);
        for (auto& b : w) b = rand_e4m3(9);
        const Buf bw = make_buf_from(w), brs = make_buf_from(rand_f32(sh.N, -0.2f, 0.2f));
        const Buf bx = make_buf_from(rand_bf16(size_t(sh.rows) * sh.Kd, -1.5f, 1.5f));
        const Buf xf = make_buf(size_t(sh.rows) * sh.Kd), xs = make_buf(size_t(sh.rows) * 4u);
        const Buf rf = make_buf(ny * 4u);
        const Buf y_cold = make_buf(ny * 2u), y_base = make_buf(ny * 2u), y_ref = make_buf(ny * 2u);
        fill_sentinel(y_cold);
        fill_sentinel(y_base);
        auto run_mma = [&](const char* env_value, const Buf& y, bool* warmed, bool* handled, Status* ws,
                           Status* ms) {
            e_cold.set(env_value);
            return run_frame([&](CudaStream& s) {
                *warmed = f8::prewarm_fp8row_gemm(s, sh.rows, sh.N, sh.Kd, ws);
                if (!ws->ok()) return *ws;
                f8::Fp8RowGemvArgs a;
                a.x = bx.view(); a.w = bw.view(); a.row_scale = brs.view(); a.y = y.view();
                a.x_fp8 = xf.view(); a.x_scale = xs.view(); a.raw_f32 = rf.view();
                a.rows = sh.rows; a.n = sh.N; a.k = sh.Kd;
                *handled = f8::fp8row_gemm_mma(s, a, ms);
                return *ms;
            });
        };
        bool   w_c = false, h_c = false, w_b = false, h_b = false;
        Status ws_c, ms_c, ws_b, ms_b;
        const Status st_c = run_mma(nullptr, y_cold, &w_c, &h_c, &ws_c, &ms_c); // cold tune ON (default)
        const Status st_b = run_mma("1", y_base, &w_b, &h_b, &ws_b, &ms_b);     // v0.11 baseline
        e_cold.set(nullptr);
        const Status st_r = run_frame([&](CudaStream& s) {
            f8::Fp8RowGemvArgs ar;
            ar.x = bx.view(); ar.w = bw.view(); ar.row_scale = brs.view(); ar.y = y_ref.view();
            ar.rows = sh.rows; ar.n = sh.N; ar.k = sh.Kd;
            return f8::fp8row_gemv_exact(s, ar);
        });
        report(st_c.ok() && st_b.ok() && st_r.ok() && ws_c.ok() && ws_b.ok() && w_c && w_b && h_c && h_b &&
                   count_sentinel_u16(y_cold.as<uint16_t>(), ny) == 0 &&
                   count_sentinel_u16(y_base.as<uint16_t>(), ny) == 0,
               "prewarm + gemm_mma rows=%u N=%u K=%u clean for cold-tune on/off (warm %d/%d handled %d/%d; %s%s)",
               sh.rows, sh.N, sh.Kd, w_c ? 1 : 0, w_b ? 1 : 0, h_c ? 1 : 0, h_b ? 1 : 0, st_c.message.c_str(),
               st_b.message.c_str());
        if (!(st_c.ok() && st_b.ok() && st_r.ok() && h_c && h_b)) continue;
        char nm[160];
        std::snprintf(nm, sizeof nm, "fp8row_gemm_mma after cold tune rows=%u N=%u K=%u vs exact", sh.rows, sh.N,
                      sh.Kd);
        check_tol(nm, bf16_to_d(y_cold.as<uint16_t>(), ny), bf16_to_d(y_ref.as<uint16_t>(), ny), Tol{8e-2, 4e-2});
        std::snprintf(nm, sizeof nm, "fp8row_gemm_mma cold-tune vs v0.11 baseline rows=%u N=%u K=%u", sh.rows, sh.N,
                      sh.Kd);
        check_tol(nm, bf16_to_d(y_cold.as<uint16_t>(), ny), bf16_to_d(y_base.as<uint16_t>(), ny), Tol{1e-2, 4e-3});
    }
}

// v0.17 (3/3): the HC_DROP_NORMED kernels (hc_mix epilogue<from_rs>, hc_norm_quant_inj<*, drop>, hc_normed_from_rs)
// spill nothing: localSizeBytes == 0 for all 4 kernels.
void test_v17_local_bytes() {
    std::printf("\n== v0.17 HC_DROP_NORMED kernels: LOCAL: 0 (localSizeBytes via fp8row_v17_local_bytes_for_test) ==\n");
    uint32_t     mx = 999u, nk = 0u;
    const Status st = stator::qwen4::fp8row::fp8row_v17_local_bytes_for_test(&mx, &nk);
    report(st.ok() && nk == 4u && mx == 0u, "fp8row v17 kernels (%u kernels): max localSizeBytes = %u (%s)", nk, mx,
           st.message.c_str());
}

void test_v17_all() {
    test_v17_local_bytes();
    test_v17_hc_drop_normed();
    test_v17_fp8_cold_tune();
}

// =========================================================================================================
// v0.18: 0-bit parity of the four decode-tail speedups against their live rollback flags. Every kernel pair is run
// twice on identical inputs: STATOR_NO_V18_<X>=1 (the untouched v0.17 kernel) and the flag unset (v0.18 kernel); the
// flag is re-read by std::getenv on every dispatch, so toggling setenv / unsetenv between the two launches selects
// the kernel. Outputs are pre-filled with the 0xFF sentinel and compared over the WHOLE buffer (memcmp), so a stray
// or missing store shows up as a diff. Misaligned (+2 B / +4 B) pointer cases exercise the clean fallbacks.
// =========================================================================================================
Buf make_buf_at(const void* src, size_t bytes, size_t off) {
    Buf b = make_buf(bytes + off + 32);
    std::memcpy(static_cast<uint8_t*>(b.cb.host_ptr) + off, src, bytes);
    return b;
}

const uint16_t* u16_at(const Buf& b, size_t off_bytes) {
    return reinterpret_cast<const uint16_t*>(b.as<uint8_t>() + off_bytes);
}

const void* dev_ptr_of(const BufferView& v) { return reinterpret_cast<const void*>(static_cast<uintptr_t>(v.dev_addr)); }

// Live-toggle check of a `selected()` predicate that depends only on its rollback env var (unset / "0" => on,
// "1" => off), restoring the previous value afterwards. Guards against a vacuous parity test (both launches old).
bool live_toggle_ok(const char* env_name, bool (*selected)()) {
    EnvRestore er(env_name);
    er.set(nullptr);
    const bool on_unset = selected();
    er.set("1");
    const bool off_one = !selected();
    er.set("0");
    const bool on_zero = selected();
    er.set("");
    const bool on_empty = selected();
    er.set(nullptr);
    return on_unset && off_one && on_zero && on_empty && selected();
}

void test_v18_moe_combine_decode() {
    std::printf("\n== v0.18 qw4_moe_combine_dec8 == qw4_moe_combine (STATOR_NO_V18_MOE_COMBINE_DECODE=1), R = 1..8, 0-bit ==\n");
    EnvRestore e("STATOR_NO_V18_MOE_COMBINE_DECODE");
    // Pin the reference to the ORIGINAL scalar qw4_moe_combine: without this the rollback run of an aligned R = 8 call
    // would take the v0.12 qw4_moe_combine_vec8 kernel instead (dec8 ignores this flag, so the v0.18 run is unaffected).
    EnvRestore e12("STATOR_NO_V12_MOE_COMBINE_VEC");
    e12.set("1");
    const uint32_t Ds[] = {2048u, 256u, 200u}; // 200 % 8 != 0 => fallback to the scalar kernel
    const uint32_t Ks[] = {1u, 2u, 3u, 5u, 8u, 9u, 16u}; // top_k 9 / 16 => fallback (dec8 holds <= 8 experts)
    constexpr uint32_t HC = 4u;
    for (const uint32_t D : Ds) {
        size_t bad = 0, runs = 0, sent = 0, guard_bad = 0, dec8_runs = 0;
        for (uint32_t R = 1; R <= 8; ++R) {
            for (uint32_t flags = 0; flags < 8; ++flags) {
                const bool shared = (flags & 1u) != 0u, hf = (flags & 2u) != 0u, hcf = (flags & 4u) != 0u;
                const uint32_t Kt = Ks[irand(0, 6)];
                for (const uint32_t off : {0u, 2u}) { // +2 B: y / out misaligned => fallback
                    if (off != 0u && !(D == 2048u && (R == 1u || R == 4u || R == 8u))) continue;
                    auto yv = rand_bf16(size_t(R) * Kt * D, -4.0f, 4.0f);
                    yv[0] = 0x8000u; // -0
                    if (yv.size() > 3) {
                        yv[1] = f2bf(60000.0f);
                        yv[2] = f2bf(-60000.0f);
                        yv[3] = 0x0001u; // subnormal
                    }
                    std::vector<int32_t> ids(size_t(R) * Kt);
                    for (uint32_t r = 0; r < R; ++r) {
                        std::vector<int32_t> perm(256);
                        std::iota(perm.begin(), perm.end(), 0);
                        std::shuffle(perm.begin(), perm.end(), g_rng);
                        for (uint32_t k = 0; k < Kt; ++k) ids[size_t(r) * Kt + k] = perm[k];
                    }
                    const auto shv = rand_bf16(size_t(R) * D, -2.0f, 2.0f);
                    const auto gt  = rand_bf16(R, -3.0f, 3.0f);
                    const auto hx0 = rand_bf16(size_t(R) * HC * D, -2.0f, 2.0f);
                    const auto inj = rand_bf16(size_t(R) * HC, 0.0f, 2.0f);
                    const Buf by = make_buf_at(yv.data(), yv.size() * 2u, off);
                    const Buf bi = make_buf_from(ids), bs = make_buf_from(shv), bg = make_buf_from(gt),
                              bj = make_buf_from(inj);
                    const size_t obytes = size_t(R) * D * 2u + off + 32u;
                    Buf          bo[2]  = {make_buf(obytes), make_buf(obytes)};
                    Buf          bh[2]  = {make_buf_from(hx0), make_buf_from(hx0)};
                    bool         ran_ok = true;
                    for (int v = 0; v < 2; ++v) {
                        e.set(v == 0 ? "1" : nullptr); // v == 0: rollback (original kernel); v == 1: v0.18 dispatch
                        {   // the guard itself: dec8 iff flag clear && D % 8 == 0 && top_k <= 8 && aligned (off == 0)
                            const bool sel  = stator::qwen4::detail::qw4_v18_moe_combine_dec8_selected(
                                R, Kt, D, D, D, shared, hcf, HC * D, dev_ptr_of(by.from(off)), dev_ptr_of(bs.view()),
                                dev_ptr_of(bo[v].from(off)), dev_ptr_of(bh[v].view()));
                            const bool want = (v == 1) && (D % 8u == 0u) && (Kt <= 8u) && (off == 0u);
                            guard_bad += (sel != want);
                            dec8_runs += (v == 1 && sel);
                        }
                        fill_sentinel(bo[v]);
                        const Status st = run_frame([&](CudaStream& s) {
                            MoeCombineArgs a;
                            a.y_experts = by.from(off); a.ids = bi.view(); a.shared = bs.view();
                            a.shared_gate = bg.view(); a.out = bo[v].from(off); a.hc_x = bh[v].view();
                            a.hc_inj = bj.view();
                            a.rows = R; a.top_k = Kt; a.d_model = D; a.has_shared = shared; a.hf_bitwise = hf;
                            a.hc_fuse = hcf; a.hc_count = HC;
                            return K().moe_combine(s, a);
                        });
                        if (!st.ok()) {
                            ran_ok = false;
                            std::printf("    [error] moe_combine D=%u R=%u K=%u: %s\n", D, R, Kt, st.message.c_str());
                        }
                    }
                    e.set(nullptr);
                    ++runs;
                    sent += count_sentinel_u16(u16_at(bo[1], off), size_t(R) * D);
                    const bool same = ran_ok && same_bytes(bo[0].as<uint8_t>(), bo[1].as<uint8_t>(), obytes) &&
                                      same_bytes(bh[0].as<uint8_t>(), bh[1].as<uint8_t>(), size_t(R) * HC * D * 2u);
                    if (!same) {
                        ++bad;
                        std::printf("    [mismatch] D=%u R=%u top_k=%u shared=%d hf=%d hc_fuse=%d off=%u\n", D, R, Kt,
                                    shared, hf, hcf, off);
                    }
                }
            }
        }
        report(bad == 0 && sent == 0 && guard_bad == 0 && (D % 8u != 0u || dec8_runs > 0),
               "D=%u: dec8 (flag unset) == original scalar kernel (=1) bitwise over out + hc_x: %zu/%zu bad, %zu "
               "sentinels; dispatch guard wrong in %zu launches, dec8 actually taken in %zu runs", D, bad, runs, sent,
               guard_bad, dec8_runs);
    }
    uint32_t           lb = 999u;
    const cudaError_t  ce = stator::qwen4::detail::qw4_v18_moe_combine_dec8_local_bytes(&lb);
    report(ce == cudaSuccess && lb == 0u, "qw4_moe_combine_dec8: localSizeBytes = %u (%s)", lb, cudaGetErrorString(ce));
}

void test_v18_hc_up_v3() {
    std::printf("\n== v0.18 qw4_hc_up_mix_v2<kVec> == v0.17 staging (STATOR_NO_V18_HC_UP_V3=1), 0-bit ==\n");
    EnvRestore e("STATOR_NO_V18_HC_UP_V3");
    {
        // Guard self-enforcement: the vector staging needs rank / 8 to be a power of two (shift / mask indexing).
        alignas(16) static uint16_t dummy[16];
        e.set(nullptr);
        report(!stator::qwen4::detail::qw4_v18_hc_up_vec_selected(24u, 24u, 24u, dummy, nullptr) &&
                   !stator::qwen4::detail::qw4_v18_hc_up_vec_selected(0u, 8u, 8u, dummy, nullptr) &&
                   stator::qwen4::detail::qw4_v18_hc_up_vec_selected(64u, 64u, 64u, dummy, nullptr),
               "qw4_v18_hc_up_vec_selected rejects non-power-of-two rank (24) and rank 0, accepts 64");
    }
    struct Case {
        uint32_t D, hc, rank;
        bool     inj, mirror, st;
        uint32_t d_off, a_off; // byte offsets of d / a_out (2 => 16-byte misaligned => scalar fallback)
        const char* tag;
    };
    const Case cases[] = {
        {2048, 4, 64,  true,  true,  true,  0,  0, "D=2048 hc=4 rank=64 mirror inj"},
        {2048, 4, 128, true,  true,  false, 0,  0, "D=2048 hc=4 rank=128 mirror inj tensor_scale"},
        {2048, 4, 256, true,  true,  true,  0,  0, "D=2048 hc=4 rank=256 mirror inj"},
        {2048, 4, 512, true,  true,  true,  16, 0, "D=2048 hc=4 rank=512 d+16B"},
        {2048, 8, 256, false, true,  true,  0,  0, "D=2048 hc=8 rank=256 mirror no-inj"},
        {2048, 4, 128, true,  false, true,  0,  0, "D=2048 hc=4 rank=128 no-mirror"},
        {200,  3, 128, true,  true,  true,  0,  0, "D=200 (tail) hc=3 rank=128"},
        {40,   8, 512, true,  true,  false, 0,  0, "D=40 (tail) hc=8 rank=512"},
        {2048, 4, 256, true,  true,  true,  2,  0, "D=2048 hc=4 rank=256 d+2B (fallback)"},
        {2048, 4, 256, true,  true,  true,  0,  2, "D=2048 hc=4 rank=256 a_out+2B (fallback)"},
    };
    const uint32_t Rs[] = {1, 2, 3, 4, 5, 8};
    std::mt19937_64 rng(0x5631385F4843ULL);
    for (const Case& c : cases) {
        const uint32_t Wn = c.hc * c.D, Kr = c.rank;
        std::vector<uint8_t> w(size_t(Wn) * (Kr / 2u)), sb(size_t(Wn) * (Kr / 16u));
        {
            std::uniform_int_distribution<int> d8(0, 255), s(0, 1), ex(0, 14), m(0, 7);
            for (auto& b : w) b = uint8_t(d8(rng));
            for (auto& b : sb) b = uint8_t((s(rng) << 7) | (ex(rng) << 3) | m(rng)); // finite E4M3
        }
        const std::vector<float> stv = {0.0625f};
        const Buf bw = make_buf_from(w), bsb = make_buf_from(sb), bst = make_buf_from(stv);
        size_t bad = 0, runs = 0, sent = 0, guard_bad = 0;
        for (const uint32_t R : Rs) {
            auto dv = rand_bf16(size_t(R) * Kr, -6.0f, 6.0f);
            dv[0] = 0x8000u; // -0
            dv[1] = f2bf(30.0f);
            dv[2] = f2bf(-30.0f); // silu underflow tail
            const auto raw = rand_bf16(size_t(R) * c.hc, -3.0f, 3.0f);
            const auto nrm = rand_bf16(size_t(R) * Wn, -4.0f, 4.0f);
            const Buf  bd = make_buf_at(dv.data(), dv.size() * 2u, c.d_off), br = make_buf_from(raw),
                       bn = make_buf_from(nrm);
            const size_t abytes = size_t(R) * Kr * 2u + c.a_off + 32u;
            Buf          bx[2]  = {make_buf(size_t(R) * c.D * 2u), make_buf(size_t(R) * c.D * 2u)};
            Buf          bj[2]  = {make_buf(size_t(R) * c.hc * 2u), make_buf(size_t(R) * c.hc * 2u)};
            Buf          ba[2]  = {make_buf(abytes), make_buf(abytes)};
            bool         ran_ok = true;
            for (int v = 0; v < 2; ++v) {
                e.set(v == 0 ? "1" : nullptr);
                {   // the guard itself: vector staging iff flag clear && d 16-byte aligned && (no mirror || a_out aligned)
                    const bool sel  = stator::qwen4::detail::qw4_v18_hc_up_vec_selected(
                        Kr, Kr, Kr, dev_ptr_of(bd.from(c.d_off)), c.mirror ? dev_ptr_of(ba[v].from(c.a_off)) : nullptr);
                    const bool want = (v == 1) && (c.d_off % 16u == 0u) && (!c.mirror || c.a_off % 16u == 0u);
                    guard_bad += (sel != want);
                }
                fill_sentinel(bx[v]);
                fill_sentinel(bj[v]);
                fill_sentinel(ba[v]);
                const Status st = run_frame([&](CudaStream& s) {
                    HcReadArgs act{};
                    act.d = bd.from(c.d_off); act.rows = R; act.rank = Kr; act.hc_count = c.hc; act.has_inj = c.inj;
                    if (c.mirror) act.a = ba[v].from(c.a_off);
                    if (c.inj) { act.inj_raw = br.view(); act.inj = bj[v].view(); }
                    HcUpMixNvfp4Args up{};
                    up.w_up = bw.view(); up.s_block = bsb.view();
                    if (c.st) up.s_tensor = bst.view();
                    up.tensor_scale = 0.75f;
                    up.normed = bn.view(); up.x_in = bx[v].view();
                    up.rows = R; up.d_model = c.D; up.hc_count = c.hc; up.rank = Kr;
                    return stator::qwen4::hc_up_mix_v2(s, act, up);
                });
                if (!st.ok()) {
                    ran_ok = false;
                    std::printf("    [error] hc_up_mix_v2 %s R=%u: %s\n", c.tag, R, st.message.c_str());
                }
            }
            e.set(nullptr);
            ++runs;
            sent += count_sentinel_u16(bx[1].as<uint16_t>(), size_t(R) * c.D);
            const bool same = ran_ok && same_bytes(bx[0].as<uint8_t>(), bx[1].as<uint8_t>(), size_t(R) * c.D * 2u) &&
                              same_bytes(ba[0].as<uint8_t>(), ba[1].as<uint8_t>(), abytes) &&
                              same_bytes(bj[0].as<uint8_t>(), bj[1].as<uint8_t>(), size_t(R) * c.hc * 2u);
            if (!same) {
                ++bad;
                std::printf("    [mismatch] %s R=%u\n", c.tag, R);
            }
        }
        report(bad == 0 && sent == 0 && guard_bad == 0,
               "%s: x_in + a mirror + inj bitwise vs rollback, R = {1,2,3,4,5,8}: %zu/%zu bad, %zu sentinels; "
               "vec-staging guard wrong in %zu launches", c.tag, bad, runs, sent, guard_bad);
    }
    uint32_t     mx = 999u;
    const Status st = stator::qwen4::hc_up_mix_v2_max_local_bytes(&mx);
    report(st.ok() && mx == 0u, "qw4_hc_up_mix_v2 <4|8> x <scalar|vec> staging: max localSizeBytes = %u (%s)", mx,
           st.message.c_str());
}

void test_v18_gdn_rec_v2() {
    std::printf("\n== v0.18 qw4_gdn_recurrent<8, fused> == qw4_gdn_recurrent<8> (STATOR_NO_V18_GDN_REC_V2=1), 0-bit ==\n");
    EnvRestore e("STATOR_NO_V18_GDN_REC_V2"), e_fast("STATOR_NO_V11_GDN_FAST");
    e_fast.set(nullptr); // the fused kernel is a kWarps == 8 variant: keep the v0.11 fast path selected
    const uint32_t Hv = kHv, Hk = kHk, TR = gdn_tape_row_bytes(Hk, Hv);
    const size_t   SN = size_t(Hv) * kDk * kDk;
    struct Var { bool write_out; uint32_t q_off, s_off; const char* tag; };
    const Var vars[] = {
        {true, 0, 0, "out+tape aligned"}, {false, 0, 0, "state+tape only"}, {true, 2, 4, "qkv+2B / state+4B (fallbacks)"},
    };
    for (const Var& vr : vars) {
        size_t bad = 0, runs = 0, sent = 0;
        for (uint32_t R = 1; R <= 8; ++R) {
            const GdnInputs in = make_gdn_inputs(R, Hv, Hk, true);
            std::vector<float> S0(SN);
            for (auto& x : S0) x = urand(-0.1f, 0.1f);
            const bool tape_on = R > 1;
            const Buf  bq = make_buf_at(in.qkv.data(), in.qkv.size() * 2u, vr.q_off), bb = make_buf_from(in.beta),
                       bg = make_buf_from(in.g), bs0 = make_buf_at(S0.data(), SN * 4u, vr.s_off);
            const size_t sbytes = SN * 4u + vr.s_off + 32u, obytes = size_t(R) * Hv * kDk * 2u,
                         tbytes = size_t(std::max<uint32_t>(R - 1u, 1u)) * TR;
            Buf bso[2] = {make_buf(sbytes), make_buf(sbytes)}, bo[2] = {make_buf(obytes), make_buf(obytes)},
                bt[2] = {make_buf(tbytes), make_buf(tbytes)};
            bool ran_ok = true;
            for (int v = 0; v < 2; ++v) {
                e.set(v == 0 ? "1" : nullptr);
                fill_sentinel(bso[v]);
                fill_sentinel(bo[v]);
                fill_sentinel(bt[v]);
                const Status st = run_frame([&](CudaStream& s) {
                    GdnRecurrentArgs a;
                    a.qkv = bq.from(vr.q_off); a.beta = bb.view(); a.g = bg.view(); a.state_in = bs0.from(vr.s_off);
                    a.state_out = bso[v].from(vr.s_off); a.out = bo[v].view(); a.tape = bt[v].view();
                    a.rows = R; a.hv = Hv; a.hk = Hk; a.write_out = vr.write_out; a.write_tape = tape_on;
                    a.tape_row_bytes = TR;
                    return K().gdn_recurrent(s, a);
                });
                if (!st.ok()) {
                    ran_ok = false;
                    std::printf("    [error] gdn_recurrent R=%u: %s\n", R, st.message.c_str());
                }
            }
            e.set(nullptr);
            ++runs;
            if (vr.write_out) sent += count_sentinel_u16(bo[1].as<uint16_t>(), size_t(R) * Hv * kDk);
            sent += count_sentinel_u32(reinterpret_cast<const uint32_t*>(bso[1].as<uint8_t>() + vr.s_off), SN);
            const bool same = ran_ok && same_bytes(bso[0].as<uint8_t>(), bso[1].as<uint8_t>(), sbytes) &&
                              same_bytes(bo[0].as<uint8_t>(), bo[1].as<uint8_t>(), obytes) &&
                              same_bytes(bt[0].as<uint8_t>(), bt[1].as<uint8_t>(), tbytes);
            if (!same) {
                ++bad;
                std::printf("    [mismatch] %s R=%u\n", vr.tag, R);
            }
        }
        report(bad == 0 && sent == 0, "%s: out + FP32 state_out + tape bitwise vs rollback, R = 1..8: %zu/%zu bad, "
               "%zu sentinels", vr.tag, bad, runs, sent);
    }
    report(live_toggle_ok("STATOR_NO_V18_GDN_REC_V2", stator::qwen4::detail::qw4_v18_gdn_rec_v2_selected),
           "qw4_v18_gdn_rec_v2_selected follows STATOR_NO_V18_GDN_REC_V2 live (unset / 0 / empty => on, 1 => off)");
    e_fast.set("1"); // v0.11 fast path off => the fused kWarps == 8 kernel must not be selected
    report(!stator::qwen4::detail::qw4_v18_gdn_rec_v2_selected(),
           "qw4_v18_gdn_rec_v2_selected is false when STATOR_NO_V11_GDN_FAST=1");
    e_fast.set(nullptr);
    uint32_t          lb = 999u;
    const cudaError_t ce = stator::qwen4::detail::qw4_v18_gdn_recurrent_local_bytes(&lb);
    report(ce == cudaSuccess && lb == 0u, "qw4_gdn_recurrent<8, fused>: localSizeBytes = %u (%s)", lb,
           cudaGetErrorString(ce));
}

void test_v18_bf16_gemv_v2() {
    std::printf("\n== v0.18 qw4_bf16_gemv_smalln / _pair <MAX_R, parallel epilogue> == rollback (STATOR_NO_V18_BF16_GEMV_V2=1), 0-bit ==\n");
    EnvRestore e("STATOR_NO_V18_BF16_GEMV_V2");
    const uint32_t shapes[][2] = {{64, 2048}, {512, 1024}, {8, 4096}, {257, 1544}}; // {n, k}; n <= 512, k >= 1024
    constexpr uint32_t HC = 4u;
    for (const auto& sh : shapes) {
        const uint32_t N = sh[0], Kd = sh[1];
        const float    ws = 1.7f / std::sqrt(float(Kd));
        const auto     w0 = rand_bf16(size_t(N) * Kd, -ws, ws);
        const uint32_t N1 = N / 2u + 1u;
        const auto     w1 = rand_bf16(size_t(N1) * Kd, -ws, ws);
        const auto     xv = rand_bf16(size_t(8) * Kd, -2.0f, 2.0f);
        const Buf      bw0 = make_buf_from(w0), bw1 = make_buf_from(w1);
        size_t bad_s = 0, bad_p = 0, runs = 0, sent = 0;
        for (uint32_t R = 1; R <= 8; ++R) {
            const uint32_t xoff = (R == 3u) ? 16u : 0u; // 16-byte aligned but not 256-byte aligned
            const Buf      bx   = make_buf_at(xv.data(), size_t(R) * Kd * 2u, xoff);
            const auto     hx0  = rand_bf16(size_t(R) * HC * N, -2.0f, 2.0f);
            const auto     inj  = rand_bf16(size_t(R) * HC, 0.0f, 2.0f);
            const Buf      bj   = make_buf_from(inj);
            // smalln: 0 = BF16, 1 = F32, 2 = BF16 + fused HcWrite.
            for (uint32_t mode = 0; mode < 3u; ++mode) {
                const size_t ybytes = size_t(R) * N * (mode == 1u ? 4u : 2u);
                Buf          by[2]  = {make_buf(ybytes), make_buf(ybytes)};
                Buf          bh[2]  = {make_buf_from(hx0), make_buf_from(hx0)};
                bool         ran_ok = true;
                for (int v = 0; v < 2; ++v) {
                    e.set(v == 0 ? "1" : nullptr);
                    fill_sentinel(by[v]);
                    const Status st = run_frame([&](CudaStream& s) {
                        Bf16GemvArgs a;
                        a.x = bx.from(xoff); a.w = bw0.view(); a.y = by[v].view(); a.rows = R; a.n = N; a.k = Kd;
                        a.out_f32 = (mode == 1u);
                        if (mode == 2u) {
                            a.hc_fuse = true; a.hc_count = HC; a.hc_x = bh[v].view(); a.hc_inj = bj.view();
                        }
                        return K().bf16_gemv(s, a);
                    });
                    if (!st.ok()) {
                        ran_ok = false;
                        std::printf("    [error] bf16_gemv N=%u K=%u R=%u: %s\n", N, Kd, R, st.message.c_str());
                    }
                }
                e.set(nullptr);
                ++runs;
                sent += (mode == 1u) ? count_sentinel_u32(by[1].as<uint32_t>(), size_t(R) * N)
                                     : count_sentinel_u16(by[1].as<uint16_t>(), size_t(R) * N);
                const bool same = ran_ok && same_bytes(by[0].as<uint8_t>(), by[1].as<uint8_t>(), ybytes) &&
                                  same_bytes(bh[0].as<uint8_t>(), bh[1].as<uint8_t>(), size_t(R) * HC * N * 2u);
                if (!same) {
                    ++bad_s;
                    std::printf("    [mismatch] smalln N=%u K=%u R=%u mode=%u\n", N, Kd, R, mode);
                }
            }
            // pair (y0 = W0 . x, y1 = W1 . x), BF16 only.
            {
                const size_t y0b = size_t(R) * N * 2u, y1b = size_t(R) * N1 * 2u;
                Buf          b0[2] = {make_buf(y0b), make_buf(y0b)}, b1[2] = {make_buf(y1b), make_buf(y1b)};
                bool         ran_ok = true;
                for (int v = 0; v < 2; ++v) {
                    e.set(v == 0 ? "1" : nullptr);
                    fill_sentinel(b0[v]);
                    fill_sentinel(b1[v]);
                    const Status st = run_frame([&](CudaStream& s) {
                        Bf16GemvPairArgs a;
                        a.x = bx.from(xoff); a.w0 = bw0.view(); a.w1 = bw1.view(); a.y0 = b0[v].view();
                        a.y1 = b1[v].view(); a.rows = R; a.n0 = N; a.n1 = N1; a.k = Kd;
                        return K().bf16_gemv_pair(s, a);
                    });
                    if (!st.ok()) {
                        ran_ok = false;
                        std::printf("    [error] bf16_gemv_pair N=%u K=%u R=%u: %s\n", N, Kd, R, st.message.c_str());
                    }
                }
                e.set(nullptr);
                ++runs;
                sent += count_sentinel_u16(b0[1].as<uint16_t>(), size_t(R) * N) +
                        count_sentinel_u16(b1[1].as<uint16_t>(), size_t(R) * N1);
                const bool same = ran_ok && same_bytes(b0[0].as<uint8_t>(), b0[1].as<uint8_t>(), y0b) &&
                                  same_bytes(b1[0].as<uint8_t>(), b1[1].as<uint8_t>(), y1b);
                if (!same) {
                    ++bad_p;
                    std::printf("    [mismatch] pair N=%u K=%u R=%u\n", N, Kd, R);
                }
            }
        }
        report(bad_s == 0 && bad_p == 0 && sent == 0,
               "N=%u K=%u: smalln (bf16 / f32 / hc_fuse) + pair bitwise vs rollback, R = 1..8: %zu smalln + %zu pair bad "
               "of %zu, %zu sentinels", N, Kd, bad_s, bad_p, runs, sent);
    }
    report(live_toggle_ok("STATOR_NO_V18_BF16_GEMV_V2", stator::qwen4::detail::qw4_v18_bf16_gemv_par_selected),
           "qw4_v18_bf16_gemv_par_selected follows STATOR_NO_V18_BF16_GEMV_V2 live (unset / 0 / empty => on, 1 => off)");
    uint32_t          mx = 999u, nk = 0u;
    const cudaError_t ce = stator::qwen4::detail::qw4_v18_bf16_gemv_local_bytes(&mx, &nk);
    report(ce == cudaSuccess && nk == 6u && mx == 0u, "bf16 gemv v0.18 kernels (%u): max localSizeBytes = %u (%s)", nk,
           mx, cudaGetErrorString(ce));
}

void test_v18_all() {
    test_v18_moe_combine_decode();
    test_v18_hc_up_v3();
    test_v18_gdn_rec_v2();
    test_v18_bf16_gemv_v2();
}

// =========================================================================================================
// Test table (same order and filter names as the Metal .mm). `cpu` parts run before the device probe; `mm` is
// the number of checks the Metal suite performs for that test (cpu + gpu parts; parity is printed at the end).
// =========================================================================================================
struct TestEntry {
    const char* name;
    const char* fn;
    void (*cpu)();
    void (*gpu)();
    int mm;
};

const TestEntry kTests[] = {
    {"gemv", "test_bf16_gemv", nullptr, test_bf16_gemv, 15},
    {"e4m3", "test_e4m3_decode", nullptr, test_e4m3_decode, 3},
    {"fp8", "test_fp8b128_gemv", nullptr, test_fp8b128_gemv, 5},
    {"route", "test_moe_route", nullptr, test_moe_route, 8},
    {"moe", "test_moe_layer", nullptr, test_moe_layer, 9},
    {"rmsnorm", "test_rmsnorm", nullptr, test_rmsnorm, 19},
    {"gated", "test_rmsnorm_gated", nullptr, test_rmsnorm_gated, 7},
    {"hc", "test_hc", nullptr, test_hc, 10},
    {"rope", "test_rope", test_rope_cpu, test_rope, 10},
    {"conv", "test_gdn_conv", nullptr, test_gdn_conv, 10},
    {"gates", "test_gdn_gates", nullptr, test_gdn_gates, 5},
    {"recurrent", "test_gdn_recurrent_replay", test_gdn_recurrent_replay_cpu, test_gdn_recurrent_replay, 9},
    {"chunk", "test_gdn_chunk", nullptr, test_gdn_chunk, 19},
    {"qsa_keys", "test_qsa_compress_tail", nullptr, test_qsa_compress_tail, 16},
    {"qsa_index", "test_qsa_index", nullptr, test_qsa_index, 8},
    {"attn", "test_attention", nullptr, test_attention, 15},
    {"ulong", "test_attention_ulong", nullptr, test_attention_ulong, 4},
    {"ple_hash", "test_ple_hash", test_ple_hash_cpu, test_ple_hash, 9},
    {"ple_dequant", "test_ple_dequant", test_ple_dequant_cpu, test_ple_dequant, 3},
    {"ple_layer", "test_ple_layer", nullptr, test_ple_layer, 8},
    {"argmax", "test_argmax", nullptr, test_argmax, 2},
    {"philox", "test_philox", test_philox_cpu, test_philox, 3},
    {"sampling", "test_sampling", nullptr, test_sampling, 12},
    {"r1_parity", "test_r1_parity", nullptr, test_r1_parity, 3},
    {"fp8row_parity", "test_fp8row_parity", nullptr, test_fp8row_parity, 34},
    {"fp8row_v07", "test_fp8row_v07_outervec_and_r24", nullptr, test_fp8row_v07_outervec_and_r24, 73},
    {"rmsnorm_vec_v11", "test_v11_rmsnorm_vec", nullptr, test_v11_rmsnorm_vec, 3},
    {"hc_up_mix_v11", "test_v11_hc_up_mix", nullptr, test_v11_hc_up_mix, 9},
    {"headscreen_v12", "test_v12_headscreen_fast", test_v12_headscreen_env_cpu, test_v12_headscreen_fast, 23},
    {"fp8row_v17", "test_v17_all", nullptr, test_v17_all, 0},
    {"decode_tail_v18", "test_v18_all", nullptr, test_v18_all, 0},
};
constexpr size_t kNumTests = sizeof(kTests) / sizeof(kTests[0]);

int g_test_checks[kNumTests] = {};
int g_test_skips[kNumTests] = {};
bool g_test_ran[kNumTests] = {};

void run_part(size_t i, void (*fn)()) {
    const int c0 = g_checks, s0 = g_skips;
    fn();
    g_test_checks[i] += g_checks - c0;
    g_test_skips[i] += g_skips - s0;
    g_test_ran[i] = true;
}

void print_per_test_table() {
    std::printf("\n=== per-test check counts (CUDA vs Metal .mm) ===\n");
    int mm_total = 0;
    for (size_t i = 0; i < kNumTests; ++i) {
        if (!g_test_ran[i]) continue;
        mm_total += kTests[i].mm;
        std::printf("  %-28s checks=%3d  mm=%3d  skips=%d%s\n", kTests[i].fn, g_test_checks[i], kTests[i].mm,
                    g_test_skips[i], g_test_checks[i] == kTests[i].mm ? "" : "  (count differs: early exit or skip)");
    }
    std::printf("  %-28s checks=%3d  mm=%3d\n", "TOTAL", g_checks, mm_total);
}

int finish(int code) {
    print_per_test_table();
    print_summary();
    std::printf("%s\n", g_failures == 0 ? (code == 77 ? "SKIP (no CUDA device; CPU checks only)" : "ALL PASS") : "FAILED");
    return code;
}

} // namespace

// =========================================================================================================
// main
// =========================================================================================================
int main(int argc, char** argv) {
    std::printf("=== stator Qwen4 G0 kernel oracle suite (tests/qwen4/test_qwen4_kernels, CUDA) ===\n");
    const char* only = (argc > 1) ? argv[1] : nullptr;
    auto selected = [&](size_t i) { return only == nullptr || std::strcmp(only, kTests[i].name) == 0; };

    // 1. Pure-CPU checks (no device needed).
    for (size_t i = 0; i < kNumTests; ++i)
        if (kTests[i].cpu != nullptr && selected(i)) run_part(i, kTests[i].cpu);

    // 2. Device probe: no device / no driver -> SKIP (77) unless a CPU check failed.
    int n_dev = 0;
    const cudaError_t pe = cudaGetDeviceCount(&n_dev);
    if (pe != cudaSuccess || n_dev == 0) {
        std::printf("\nSKIP: no CUDA device (%s, %d devices) -- GPU checks not run\n",
                    pe != cudaSuccess ? cudaGetErrorString(pe) : "cudaSuccess", n_dev);
        (void)cudaGetLastError();
        return finish(g_failures ? 1 : 77);
    }
    Gpu gpu;
    g_gpu = &gpu;
    Status st = CudaDevice::create(&gpu.dev, 0);
    if (!st.ok() || gpu.dev == nullptr) {
        std::printf("\nSKIP: CudaDevice::create failed (%s) -- GPU checks not run\n", st.message.c_str());
        (void)cudaGetLastError();
        g_gpu = nullptr;
        return finish(g_failures ? 1 : 77);
    }
    const DeviceCapabilities& caps = gpu.dev->caps();
    std::printf("Device: %s (sm_%d%d, %u SMs)\n", caps.name.c_str(), caps.sm_major, caps.sm_minor, caps.sm_count);
    st = CudaStream::create(*gpu.dev, &gpu.stream);
    if (!st.ok()) {
        std::fprintf(stderr, "FAIL: CudaStream::create: %s\n", st.message.c_str());
        ++g_failures;
        g_gpu = nullptr;
        return finish(1);
    }
    st = gpu.k.init(*gpu.dev);
    if (!st.ok()) {
        std::fprintf(stderr, "FAIL: Qwen4Kernels::init: %s\n", st.message.c_str());
        ++g_failures;
        gpu.stream.reset();
        g_gpu = nullptr;
        return finish(1);
    }
    std::printf("Qwen4Kernels: %zu qw4_* kernels linked\n", kKernelNames.size());

    // 3. GPU tests (same order as the Metal suite; the shared RNG stream is consumed in the same order).
    for (size_t i = 0; i < kNumTests; ++i)
        if (selected(i)) run_part(i, kTests[i].gpu);

    const int code = finish(g_failures == 0 ? 0 : 1);
    gpu.stream.reset();
    gpu.dev.reset();
    g_gpu = nullptr;
    return code;
}
