// tests/qwen4/test_qwen4_prefill_mma.cu — unit suite for the Qwen4 v0.2.0 SM121 tensor-core PROMPT prefill
// (stator::qwen4::prefill: qw4_prefill_mma.cu, qw4_qsa_prefill.cu, qw4_prefill_dispatch.cpp).
//
// Every fast path is compared against the exact IEEE-strict Qwen4Kernels dispatchers on the same inputs:
//   * prefill_bf16_gemm (cuBLASLt)        vs bf16_gemv            (contract tolerance), rows 8..256 incl. tile tails,
//     BF16 / F32 out, fused HcWrite; the HcWrite epilogue is also checked BITWISE against hc_write on the same y.
//   * prefill_bf16_gemv_rows              vs bf16_gemv            BITWISE (y and fused HcWrite).
//   * prefill_moe_layer (grouped FP8 MMA) vs moe_layer looped over 8-row chunks (tolerance on out / hc_x) and
//     router logits / ids / weights BITWISE vs bf16_gemv + moe_route over all rows.
//   * prefill_qsa_attn                    vs attn_ref (all rows in one call), dense + QSA-sparse, GQA, pos0 > 0.
//   * STATOR_NO_V02_TC_PREFILL / rows < 8 / invalid args: returns false and leaves every output untouched.
//   * v0.10.0 NVFP4 routed experts (nvfp4::detail::launch_nvfp4_moe_experts_mma):
//     - W4A8 FP8 MMA (rows > 32, BM = 32 / 64, gate_up + SwiGLU and weighted down) vs a host emulation of the exact
//       per-(row, 64-tile) E4M3 quantisation of A and B (rel_l2 <= 5e-3: catches fragment / scale / layout bugs) and
//       vs the unquantised W4A16 FP64 oracle (cos >= 0.999 single GEMM, >= 0.998 after SwiGLU; never worse than the
//       emulation's own inherent E4M3 error by more than 10% + 2e-3), extreme block-scale ratios, zero / -0 rows,
//       invalid expert ids (y == 0), preserve_h bitwise invariance, STATOR_NO_V10_MOE_W4A8=1 rollback (== W4A16).
//     - grouped Warp-GEMV (rows <= 32) register prefetch: BITWISE identical to STATOR_NO_V10_GROUPED_GEMV=1.
// Every fast-path output buffer carries 256-byte canaries before and after the payload (out-of-bounds writes).
//
// Tolerance (contract §10.1 style): max_abs <= 1e-2 * max(1, max|ref|) AND rel_l2 <= 3e-3.
// Exit code: 0 = pass, 1 = failure, 77 = no CUDA device (pure-CPU checks still run).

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
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

// v0.10.0 rollback / capability probes defined in qw4_nvfp4_mma.cu (not exported by qw4_nvfp4_dispatch.hpp).
namespace stator::qwen4::nvfp4::detail {
bool w4a8_moe_mma_enabled() noexcept;
bool grouped_gemv_v10_enabled() noexcept;
bool device_supports_fp8_mma() noexcept;
} // namespace stator::qwen4::nvfp4::detail

using namespace stator;
using namespace stator::qwen4;
namespace pf = stator::qwen4::prefill;
namespace nv = stator::qwen4::nvfp4;

namespace {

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

void section(const char* title) {
    std::printf("\n== %s ==\n", title);
}

// =================================================================================================================
// SplitMix64 randomness + BF16 / E4M3 helpers
// =================================================================================================================
struct Rng {
    uint64_t s = 0x51A7E5EED0020ULL;
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    uint32_t below(uint32_t n) { return n == 0u ? 0u : uint32_t(next() % n); }
    float    unif(float lo, float hi) { return lo + (hi - lo) * float(double(next() >> 11) / 9007199254740992.0); }
};
Rng g_rng;

inline float bf2f(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16;
    float          f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f2bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return uint16_t((u >> 16) | 0x0040u);
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

std::vector<uint16_t> rand_bf16(size_t n, float lo, float hi) {
    std::vector<uint16_t> v(n);
    for (auto& x : v) {
        x = f2bf(g_rng.unif(lo, hi));
    }
    return v;
}

// Finite E4M3 codes with magnitudes in [2^-2, 1.875 * 2^1] (never the 0x7F / 0xFF NaN codes).
std::vector<uint8_t> rand_e4m3(size_t n) {
    std::vector<uint8_t> v(n);
    for (auto& b : v) {
        const uint32_t s = g_rng.below(2u), e = 5u + g_rng.below(4u), m = g_rng.below(8u);
        b = uint8_t((s << 7) | (e << 3) | m);
    }
    return v;
}

std::vector<float> rand_f32(size_t n, float lo, float hi) {
    std::vector<float> v(n);
    for (auto& x : v) {
        x = g_rng.unif(lo, hi);
    }
    return v;
}

// =================================================================================================================
// Tolerance
// =================================================================================================================
bool check_tol(const std::string& what, const std::vector<double>& got, const std::vector<double>& ref) {
    double max_ref = 0.0, max_err = 0.0, num = 0.0, den = 0.0;
    size_t nonfinite = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i])) {
            ++nonfinite;
        }
        const double e = got[i] - ref[i];
        max_ref = std::max(max_ref, std::fabs(ref[i]));
        max_err = std::max(max_err, std::fabs(e));
        num += e * e;
        den += ref[i] * ref[i];
    }
    const double rel = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
    const double lim = 1e-2 * std::max(1.0, max_ref);
    const bool   ok  = nonfinite == 0 && max_err <= lim && rel <= 3e-3 && !ref.empty();
    return report(ok, "%s: n=%zu max_abs=%.3e (lim %.3e) rel_l2=%.3e (lim 3e-3) nonfinite=%zu", what.c_str(), ref.size(),
                  max_err, lim, rel, nonfinite);
}

std::vector<double> bf16_vec(const uint16_t* p, size_t n) {
    std::vector<double> v(n);
    for (size_t i = 0; i < n; ++i) {
        v[i] = bf2f(p[i]);
    }
    return v;
}

__attribute__((format(printf, 1, 2))) std::string fmt(const char* f, ...) {
    char    buf[256];
    va_list ap;
    va_start(ap, f);
    std::vsnprintf(buf, sizeof(buf), f, ap);
    va_end(ap);
    return std::string(buf);
}

// =================================================================================================================
// GPU context, guarded managed buffers, frames
// =================================================================================================================
struct Gpu {
    std::unique_ptr<CudaDevice> dev;
    std::unique_ptr<CudaStream> stream;
    Qwen4Kernels                k;
};
Gpu* g_gpu = nullptr;

void print_summary() {
    std::printf("\n=== test_qwen4_prefill_mma: %d checks, %d failures ===\n", g_checks, g_failures);
}

[[noreturn]] void fatal_cuda(const char* what, const char* msg) {
    ++g_failures;
    std::printf("  [FAIL] FATAL CUDA error: %s: %s (sticky context error, aborting)\n", what, msg);
    print_summary();
    std::fflush(stdout);
    std::exit(1);
}

constexpr uint64_t kGuard  = 256;
constexpr uint8_t  kCanary = 0xA5u;

struct Buf {
    CudaBuffer cb;
    uint64_t   bytes = 0; // payload
    uint8_t*   raw() const { return static_cast<uint8_t*>(cb.host_ptr); }
    template <typename T> T* as() const { return reinterpret_cast<T*>(raw() + kGuard); }
    BufferView view() const { return cb.view(kGuard, bytes); }
    BufferView at(uint64_t off, uint64_t len) const { return cb.view(kGuard + off, len); }
};

// Payload zeroed, 256 B canaries before and after (payload stays 256-byte aligned).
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
    std::memcpy(b.as<uint8_t>(), v.data(), v.size() * sizeof(T));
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

bool same_payload(const Buf& a, const Buf& b, uint64_t n) {
    return std::memcmp(a.as<uint8_t>(), b.as<uint8_t>(), size_t(n)) == 0;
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

bool exact_ok(const Status& st, const char* what) {
    if (!st.ok()) {
        report(false, "%s (exact reference) failed: %s", what, st.message.c_str());
        return false;
    }
    return true;
}

// =================================================================================================================
// 0. Rollback flag parsing (pure CPU)
// =================================================================================================================
void cpu_env_flag() {
    section("STATOR_NO_V02_TC_PREFILL parsing (CPU)");
    const char* yes[] = {"1", "true", "TRUE", "True", "yes", "YES", "on", "ON"};
    const char* no[]  = {"0", "", "false", "off", "no", "2", "10", " 1"};
    bool        ok    = !pf::env_value_disables(nullptr);
    for (const char* v : yes) {
        ok = ok && pf::env_value_disables(v);
    }
    for (const char* v : no) {
        ok = ok && !pf::env_value_disables(v);
    }
    report(ok, "env_value_disables: 1/true/TRUE/True/yes/YES/on/ON disable; unset/0/empty/false/off/no/2/10 enable");

    setenv(pf::kTcDisableEnv, "1", 1);
    const bool off1 = !pf::tc_prefill_enabled();
    setenv(pf::kTcDisableEnv, "0", 1);
    const bool on0 = pf::tc_prefill_enabled();
    setenv(pf::kTcDisableEnv, "on", 1);
    const bool off2 = !pf::tc_prefill_enabled();
    unsetenv(pf::kTcDisableEnv);
    const bool on1 = pf::tc_prefill_enabled();
    report(off1 && on0 && off2 && on1,
           "tc_prefill_enabled re-reads the env every call (1 -> off, 0 -> on, on -> off, unset -> on)");
}

// =================================================================================================================
// 1. Dense BF16 GEMM (cuBLASLt) + HcWrite epilogue
// =================================================================================================================
constexpr uint32_t kHc = 4;

struct GemmFix {
    uint32_t rows = 0, n = 0, k = 0, xs = 0;
    bool     f32 = false;
    Buf      x, w, inj, y_ref, y_tc, hc_ref, hc_tc, hc_twin;
};

GemmFix make_gemm(uint32_t rows, uint32_t n, uint32_t kd, uint32_t xs, bool f32) {
    GemmFix f;
    f.rows = rows;
    f.n    = n;
    f.k    = kd;
    f.xs   = xs;
    f.f32  = f32;
    f.x    = upload(rand_bf16(size_t(rows) * xs, -1.0f, 1.0f));
    f.w    = upload(rand_bf16(size_t(n) * kd, -0.1f, 0.1f));
    f.inj  = upload(rand_bf16(size_t(rows) * kHc, 0.0f, 2.0f));
    const uint64_t yb = uint64_t(rows) * n * (f32 ? 4u : 2u);
    f.y_ref = make_buf(yb);
    f.y_tc  = make_buf(yb);
    const std::vector<uint16_t> hx = rand_bf16(size_t(rows) * kHc * n, -2.0f, 2.0f);
    f.hc_ref  = upload(hx);
    f.hc_tc   = upload(hx);
    f.hc_twin = upload(hx);
    return f;
}

Bf16GemvArgs gemm_args(const GemmFix& f, bool hc, const Buf& y, const Buf& hcx) {
    Bf16GemvArgs g{};
    g.x        = f.x.view();
    g.w        = f.w.view();
    g.y        = y.view();
    g.rows     = f.rows;
    g.n        = f.n;
    g.k        = f.k;
    g.x_stride = f.xs;
    g.out_f32  = f.f32;
    if (hc) {
        g.hc_fuse  = true;
        g.hc_count = kHc;
        g.hc_x     = hcx.view();
        g.hc_inj   = f.inj.view();
    }
    return g;
}

void gemm_case(uint32_t rows, uint32_t n, uint32_t kd, uint32_t xs, bool hc, bool f32) {
    GemmFix f = make_gemm(rows, n, kd, xs, f32);
    const std::string nm = fmt("gemm rows=%u N=%u K=%u xs=%u hc=%d f32=%d", rows, n, kd, xs, int(hc), int(f32));
    if (!exact_ok(run_frame([&](CudaStream& s) { return K().bf16_gemv(s, gemm_args(f, hc, f.y_ref, f.hc_ref)); }),
                  nm.c_str())) {
        return;
    }
    fill(f.y_tc, 0xFFu);
    bool   took = false;
    Status e;
    (void)run_frame([&](CudaStream& s) {
        took = pf::prefill_bf16_gemm(s, gemm_args(f, hc, f.y_tc, f.hc_tc), &e);
        return e;
    });
    if (!report(took && e.ok(), "%s: fast path taken (err: %s)", nm.c_str(), e.message.c_str())) {
        return;
    }
    const size_t ny = size_t(rows) * n;
    if (f32) {
        std::vector<double> got(ny), ref(ny);
        for (size_t i = 0; i < ny; ++i) {
            got[i] = f.y_tc.as<float>()[i];
            ref[i] = f.y_ref.as<float>()[i];
        }
        check_tol(nm + " y(F32)", got, ref);
    } else {
        check_tol(nm + " y", bf16_vec(f.y_tc.as<uint16_t>(), ny), bf16_vec(f.y_ref.as<uint16_t>(), ny));
    }
    report(guards_ok(f.y_tc) && guards_ok(f.hc_tc), "%s: canaries around y / hc_x intact", nm.c_str());
    if (hc) {
        const size_t nh = size_t(rows) * kHc * n;
        check_tol(nm + " hc_x", bf16_vec(f.hc_tc.as<uint16_t>(), nh), bf16_vec(f.hc_ref.as<uint16_t>(), nh));
        // Bitwise anchor: exact qw4_hc_write applied to the fast path's own y must reproduce hc_x exactly.
        HcWriteArgs hw{};
        hw.x        = f.hc_twin.view();
        hw.y        = f.y_tc.view();
        hw.inj      = f.inj.view();
        hw.rows     = rows;
        hw.d_model  = n;
        hw.hc_count = kHc;
        if (exact_ok(run_frame([&](CudaStream& s) { return K().hc_write(s, hw); }), "hc_write")) {
            report(same_payload(f.hc_twin, f.hc_tc, uint64_t(nh) * 2u),
                   "%s: fused HcWrite epilogue bitwise == qw4_hc_write(y_tc)", nm.c_str());
        }
    }
}

void test_gemm() {
    section("prefill_bf16_gemm (cuBLASLt BF16, FP32 accumulate) vs exact bf16_gemv");
    const uint32_t rows_list[] = {8, 9, 15, 16, 17, 31, 33, 63, 64, 127, 129, 256};
    for (uint32_t i = 0; i < sizeof(rows_list) / sizeof(rows_list[0]); ++i) {
        const uint32_t r = rows_list[i];
        gemm_case(r, 128, 128, 128, (i % 2u) == 0u, false);
        gemm_case(r, 512, 256, 256, (i % 2u) == 1u, false);
    }
    gemm_case(33, 128, 256, 264, true, false); // padded x stride
    gemm_case(17, 512, 128, 128, false, true); // F32 logits-style output
    gemm_case(64, 256, 256, 256, false, true);
}

// =================================================================================================================
// 2. Any-rows exact GEMV replica (bitwise)
// =================================================================================================================
void gemv_rows_case(uint32_t rows, uint32_t n, uint32_t kd, bool hc) {
    GemmFix f = make_gemm(rows, n, kd, kd, false);
    const std::string nm = fmt("gemv_rows rows=%u N=%u K=%u hc=%d", rows, n, kd, int(hc));
    if (!exact_ok(run_frame([&](CudaStream& s) { return K().bf16_gemv(s, gemm_args(f, hc, f.y_ref, f.hc_ref)); }),
                  nm.c_str())) {
        return;
    }
    bool   took = false;
    Status e;
    (void)run_frame([&](CudaStream& s) {
        took = pf::prefill_bf16_gemv_rows(s, gemm_args(f, hc, f.y_tc, f.hc_tc), &e);
        return e;
    });
    if (!report(took && e.ok(), "%s: taken", nm.c_str())) {
        return;
    }
    report(same_payload(f.y_tc, f.y_ref, uint64_t(rows) * n * 2u) &&
               same_payload(f.hc_tc, f.hc_ref, uint64_t(rows) * kHc * n * 2u) && guards_ok(f.y_tc) &&
               guards_ok(f.hc_tc),
           "%s: y and fused HcWrite BITWISE == Qwen4Kernels::bf16_gemv (canaries intact)", nm.c_str());
}

void test_gemv_rows() {
    section("prefill_bf16_gemv_rows (single launch) bitwise vs exact bf16_gemv");
    gemv_rows_case(8, 256, 128, false);
    gemv_rows_case(9, 1, 256, false);
    gemv_rows_case(33, 128, 256, true);
    gemv_rows_case(129, 64, 128, true);
}

// =================================================================================================================
// 3. Sparse-MoE block
// =================================================================================================================
struct MoeFix {
    uint32_t E = 0, K = 0, D = 0, I = 0, Is = 0;
    Buf      router, wg, sg, wu, su, wd, sd, shg, shu, shd, shs;
};

MoeFix make_moe(uint32_t E, uint32_t K, uint32_t D, uint32_t I, uint32_t Is) {
    MoeFix m;
    m.E  = E;
    m.K  = K;
    m.D  = D;
    m.I  = I;
    m.Is = Is;
    const size_t ew = size_t(E) * I * D;
    const size_t es = size_t(E) * (I / 128u) * (D / 128u);
    m.router = upload(rand_bf16(size_t(E) * D, -0.1f, 0.1f));
    m.wg     = upload(rand_e4m3(ew));
    m.sg     = upload(rand_f32(es, 0.004f, 0.012f));
    m.wu     = upload(rand_e4m3(ew));
    m.su     = upload(rand_f32(es, 0.004f, 0.012f));
    m.wd     = upload(rand_e4m3(ew));
    m.sd     = upload(rand_f32(es, 0.004f, 0.012f));
    m.shg    = upload(rand_bf16(size_t(Is) * D, -0.08f, 0.08f));
    m.shu    = upload(rand_bf16(size_t(Is) * D, -0.08f, 0.08f));
    m.shd    = upload(rand_bf16(size_t(D) * Is, -0.08f, 0.08f));
    m.shs    = upload(rand_bf16(D, -0.1f, 0.1f));
    return m;
}

struct MoeScratch {
    Buf logits, ids, weights, probs, uids, ucnt, h, ye, shg, shu, shh, sho, shgate;
};

MoeScratch make_scratch(const MoeFix& m, uint32_t rows) {
    MoeScratch s;
    const uint64_t P = uint64_t(rows) * m.K;
    s.logits  = make_buf(uint64_t(rows) * m.E * 2u);
    s.ids     = make_buf(P * 4u);
    s.weights = make_buf(P * 2u);
    s.probs   = make_buf(uint64_t(rows) * m.E * 4u);
    s.uids    = make_buf(P * 4u);
    s.ucnt    = make_buf(16u);
    s.h       = make_buf(P * m.I * 2u);
    s.ye      = make_buf(P * m.D * 2u);
    s.shg     = make_buf(uint64_t(rows) * m.Is * 2u);
    s.shu     = make_buf(uint64_t(rows) * m.Is * 2u);
    s.shh     = make_buf(uint64_t(rows) * m.Is * 2u);
    s.sho     = make_buf(uint64_t(rows) * m.D * 2u);
    s.shgate  = make_buf(uint64_t(rows) * 2u);
    return s;
}

MoeLayerArgs moe_args(const MoeFix& m, const MoeScratch& s, uint32_t rows, bool hc, bool hf_bitwise) {
    MoeLayerArgs a{};
    a.w_router          = m.router.view();
    a.experts.w_gate    = m.wg.view();
    a.experts.s_gate    = m.sg.view();
    a.experts.w_up      = m.wu.view();
    a.experts.s_up      = m.su.view();
    a.experts.w_down    = m.wd.view();
    a.experts.s_down    = m.sd.view();
    a.experts.n_experts = m.E;
    a.experts.d_model   = m.D;
    a.experts.d_ff      = m.I;
    a.w_sh_gate         = m.shg.view();
    a.w_sh_up           = m.shu.view();
    a.w_sh_down         = m.shd.view();
    a.w_sh_gate_scalar  = m.shs.view();
    a.shared_ff         = m.Is;
    a.logits            = s.logits.view();
    a.ids               = s.ids.view();
    a.weights           = s.weights.view();
    a.probs             = s.probs.view();
    a.union_ids         = s.uids.view();
    a.union_count       = s.ucnt.view();
    a.h                 = s.h.view();
    a.y_experts         = s.ye.view();
    a.sh_g              = s.shg.view();
    a.sh_u              = s.shu.view();
    a.sh_h              = s.shh.view();
    a.sh_out            = s.sho.view();
    a.sh_gate           = s.shgate.view();
    a.rows              = rows;
    a.top_k             = m.K;
    a.hf_bitwise        = hf_bitwise;
    a.hc_fuse           = hc;
    a.hc_count          = kHc;
    return a;
}

void moe_case(const MoeFix& m, uint32_t rows, bool hc, bool hf_bitwise) {
    const std::string nm = fmt("moe E=%u k=%u D=%u I=%u Is=%u rows=%u hc=%d hf=%d", m.E, m.K, m.D, m.I, m.Is, rows,
                               int(hc), int(hf_bitwise));
    const uint32_t D = m.D;
    Buf x   = upload(rand_bf16(size_t(rows) * D, -1.0f, 1.0f));
    Buf inj = upload(rand_bf16(size_t(rows) * kHc, 0.0f, 2.0f));
    const std::vector<uint16_t> hx = rand_bf16(size_t(rows) * kHc * D, -2.0f, 2.0f);
    Buf hc_ref = upload(hx), hc_tc = upload(hx);
    Buf out_ref = make_buf(uint64_t(rows) * D * 2u), out_tc = make_buf(uint64_t(rows) * D * 2u);

    // Exact reference: moe_layer looped over <= 8-row chunks (the engine's current Prompt path).
    const MoeScratch s8 = make_scratch(m, QW4_MAX_ROWS);
    const Status     es = run_frame([&](CudaStream& s) {
        for (uint32_t r0 = 0; r0 < rows; r0 += QW4_MAX_ROWS) {
            const uint32_t n = std::min<uint32_t>(QW4_MAX_ROWS, rows - r0);
            MoeLayerArgs   a = moe_args(m, s8, n, hc, hf_bitwise);
            a.x      = x.at(uint64_t(r0) * D * 2u, uint64_t(n) * D * 2u);
            a.out    = out_ref.at(uint64_t(r0) * D * 2u, uint64_t(n) * D * 2u);
            a.hc_x   = hc_ref.at(uint64_t(r0) * kHc * D * 2u, uint64_t(n) * kHc * D * 2u);
            a.hc_inj = inj.at(uint64_t(r0) * kHc * 2u, uint64_t(n) * kHc * 2u);
            const Status st = K().moe_layer(s, a);
            if (!st.ok()) {
                return st;
            }
        }
        return Status::Ok();
    });
    if (!exact_ok(es, nm.c_str())) {
        return;
    }

    // Fast path over all rows.
    const MoeScratch sr = make_scratch(m, rows);
    Buf              ws = make_buf(pf::moe_group_ws_bytes(rows, m.K, m.E));
    MoeLayerArgs     a  = moe_args(m, sr, rows, hc, hf_bitwise);
    a.x      = x.view();
    a.out    = out_tc.view();
    a.hc_x   = hc_tc.view();
    a.hc_inj = inj.view();
    bool   took = false;
    Status e;
    (void)run_frame([&](CudaStream& s) {
        took = pf::prefill_moe_layer(K(), s, a, ws.view(), &e);
        return e;
    });
    if (!report(took && e.ok(), "%s: fast path taken (err: %s)", nm.c_str(), e.message.c_str())) {
        return;
    }
    const size_t no = size_t(rows) * D;
    check_tol(nm + " out", bf16_vec(out_tc.as<uint16_t>(), no), bf16_vec(out_ref.as<uint16_t>(), no));
    if (hc) {
        const size_t nh = size_t(rows) * kHc * D;
        check_tol(nm + " hc_x", bf16_vec(hc_tc.as<uint16_t>(), nh), bf16_vec(hc_ref.as<uint16_t>(), nh));
    } else {
        report(same_payload(hc_tc, hc_ref, uint64_t(rows) * kHc * D * 2u), "%s: hc_x untouched when hc_fuse = 0",
               nm.c_str());
    }
    report(guards_ok(out_tc) && guards_ok(hc_tc) && guards_ok(sr.h) && guards_ok(sr.ye) && guards_ok(ws),
           "%s: canaries around out / hc_x / h / y_experts / group_ws intact", nm.c_str());

    // Bitwise routing anchor: exact bf16_gemv + moe_route over all rows.
    Buf lg = make_buf(uint64_t(rows) * m.E * 2u), ids = make_buf(uint64_t(rows) * m.K * 4u);
    Buf wt = make_buf(uint64_t(rows) * m.K * 2u), pr = make_buf(uint64_t(rows) * m.E * 4u);
    const Status rs = run_frame([&](CudaStream& s) {
        Bf16GemvArgs g{};
        g.x    = x.view();
        g.w    = m.router.view();
        g.y    = lg.view();
        g.rows = rows;
        g.n    = m.E;
        g.k    = D;
        const Status st = K().bf16_gemv(s, g);
        if (!st.ok()) {
            return st;
        }
        const MoeRouteArgs ra{lg.view(), ids.view(), wt.view(), pr.view(), rows, m.E, m.K, m.E};
        return K().moe_route(s, ra);
    });
    if (exact_ok(rs, "router reference")) {
        report(same_payload(lg, sr.logits, uint64_t(rows) * m.E * 2u) &&
                   same_payload(ids, sr.ids, uint64_t(rows) * m.K * 4u) &&
                   same_payload(wt, sr.weights, uint64_t(rows) * m.K * 2u),
               "%s: router logits / expert ids / weights BITWISE == exact", nm.c_str());
    }
}

void test_moe() {
    section("prefill_moe_layer (expert-grouped FP8_Block128 mma.sync) vs looped exact moe_layer");
    const MoeFix a = make_moe(16, 4, 256, 256, 128);
    moe_case(a, 8, true, false);
    moe_case(a, 17, true, false);
    moe_case(a, 64, false, false);
    moe_case(a, 129, true, true);
    const MoeFix b = make_moe(32, 8, 128, 128, 256);
    moe_case(b, 9, true, false);  // most experts get 0 tokens
    moe_case(b, 33, true, false);
    moe_case(b, 256, true, false);
    const MoeFix c = make_moe(8, 2, 128, 512, 128);
    moe_case(c, 63, true, false); // several 64-row tiles per expert + tails
}

// =================================================================================================================
// 4. (Q)SA attention prefill
// =================================================================================================================
struct AttnFix {
    uint32_t hd = 0, H = 0, Hk = 0, pt = 0, pos0 = 0, rows = 0, budget = 0;
    bool     sparse = false;
    Buf      q, qg, kpool, vpool, ptab, sel, scnt, out_ref, out_tc;
};

AttnFix make_attn(uint32_t hd, uint32_t H, uint32_t Hk, uint32_t pt, uint32_t pos0, uint32_t rows, bool sparse,
                  uint32_t budget) {
    AttnFix f;
    f.hd     = hd;
    f.H      = H;
    f.Hk     = Hk;
    f.pt     = pt;
    f.pos0   = pos0;
    f.rows   = rows;
    f.sparse = sparse;
    f.budget = budget;
    const uint32_t T      = pos0 + rows;
    const uint32_t used   = (T + pt - 1u) / pt;
    const uint32_t npages = used + 3u;
    std::vector<int32_t> perm(npages);
    for (uint32_t i = 0; i < npages; ++i) {
        perm[i] = int32_t(i);
    }
    for (uint32_t i = npages - 1u; i > 0u; --i) {
        std::swap(perm[i], perm[g_rng.below(i + 1u)]);
    }
    perm.resize(used);
    f.ptab  = upload(perm);
    f.kpool = upload(rand_bf16(size_t(npages) * pt * Hk * hd, -1.0f, 1.0f));
    f.vpool = upload(rand_bf16(size_t(npages) * pt * Hk * hd, -1.0f, 1.0f));
    f.q     = upload(rand_bf16(size_t(rows) * H * hd, -2.0f, 2.0f));
    f.qg    = upload(rand_bf16(size_t(rows) * 2u * H * hd, -3.0f, 3.0f));
    f.out_ref = make_buf(uint64_t(rows) * H * hd * 2u);
    f.out_tc  = make_buf(uint64_t(rows) * H * hd * 2u);
    // QSA selection: per row an ascending set of distinct groups g < cg(t), never an empty visible set.
    std::vector<int32_t>  sel(size_t(rows) * budget, -1);
    std::vector<uint32_t> cnt(rows, 0u);
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t t  = pos0 + r;
        const uint32_t cg = (t + 1u) / 4u;
        uint32_t       ns = std::min(budget, cg);
        if (ns > 0u && g_rng.below(4u) == 0u) {
            ns = g_rng.below(ns + 1u); // sometimes fewer (incl. 0) selections
        }
        if (ns == 0u && cg > 0u && t + 1u == 4u * cg) {
            ns = 1u; // empty tail and no selection would make the exact visible set empty
        }
        std::vector<int32_t> pool(cg);
        for (uint32_t g = 0; g < cg; ++g) {
            pool[g] = int32_t(g);
        }
        for (uint32_t i = 0; i < ns; ++i) {
            std::swap(pool[i], pool[i + g_rng.below(cg - i)]);
        }
        std::sort(pool.begin(), pool.begin() + ns);
        for (uint32_t i = 0; i < ns; ++i) {
            sel[size_t(r) * budget + i] = pool[i];
        }
        cnt[r] = ns;
    }
    f.sel  = upload(sel);
    f.scnt = upload(cnt);
    return f;
}

AttnArgs attn_args(const AttnFix& f, const Buf& out) {
    AttnArgs a{};
    a.q             = f.q.view();
    a.gate          = f.qg.at(uint64_t(f.hd) * 2u, f.qg.bytes - uint64_t(f.hd) * 2u);
    a.k_pool        = f.kpool.view();
    a.v_pool        = f.vpool.view();
    a.page_table    = f.ptab.view();
    a.sel           = f.sel.view();
    a.sel_count     = f.scnt.view();
    a.out           = out.view();
    a.rows          = f.rows;
    a.pos0          = f.pos0;
    a.heads         = f.H;
    a.hk            = f.Hk;
    a.head_dim      = f.hd;
    a.page_tokens   = f.pt;
    a.q_row_stride  = f.H * f.hd;
    a.q_head_stride = f.hd;
    a.g_row_stride  = 2u * f.H * f.hd;
    a.g_head_stride = 2u * f.hd;
    a.o_row_stride  = f.H * f.hd;
    a.o_head_stride = f.hd;
    a.sparse        = f.sparse;
    a.sel_stride    = f.budget;
    return a;
}

void attn_case(uint32_t hd, uint32_t H, uint32_t Hk, uint32_t pt, uint32_t pos0, uint32_t rows, bool sparse) {
    AttnFix f = make_attn(hd, H, Hk, pt, pos0, rows, sparse, 6u);
    const std::string nm =
        fmt("attn hd=%u H=%u Hk=%u page=%u pos0=%u rows=%u %s", hd, H, Hk, pt, pos0, rows, sparse ? "sparse" : "dense");
    if (!exact_ok(run_frame([&](CudaStream& s) { return K().attn_ref(s, attn_args(f, f.out_ref)); }), nm.c_str())) {
        return;
    }
    fill(f.out_tc, 0xFFu);
    bool   took = false;
    Status e;
    (void)run_frame([&](CudaStream& s) {
        took = pf::prefill_qsa_attn(s, attn_args(f, f.out_tc), &e);
        return e;
    });
    if (!report(took && e.ok(), "%s: fast path taken (err: %s)", nm.c_str(), e.message.c_str())) {
        return;
    }
    const size_t n = size_t(rows) * H * hd;
    check_tol(nm, bf16_vec(f.out_tc.as<uint16_t>(), n), bf16_vec(f.out_ref.as<uint16_t>(), n));
    report(guards_ok(f.out_tc), "%s: canaries around out intact", nm.c_str());
}

void test_attn() {
    section("prefill_qsa_attn (smem KV tiles, FP32 online softmax) vs exact attn_ref");
    for (int sp = 0; sp < 2; ++sp) {
        const bool s = sp != 0;
        attn_case(64, 4, 4, 16, 0, 8, s);    // MHA, G = 1 (16 rows per block)
        attn_case(128, 8, 2, 64, 0, 33, s);  // GQA 4:1
        attn_case(256, 16, 2, 32, 37, 40, s); // 35B geometry (GQA 8:1), pos0 > 0
        attn_case(128, 6, 2, 16, 70, 17, s); // G = 3 (non power of two)
        attn_case(64, 24, 1, 16, 5, 9, s);   // G = 24 > 16: two head chunks
        attn_case(32, 2, 1, 8, 300, 12, s);  // head_dim 32, long history, many pages
    }
}

// =================================================================================================================
// 5. Rollback flag / rows < 8 / invalid arguments: false and NOTHING caller-visible written
// =================================================================================================================
void test_not_taken() {
    section("STATOR_NO_V02_TC_PREFILL=1, rows < 8, invalid args: return false, outputs untouched");
    // GEMM
    {
        GemmFix f = make_gemm(16, 128, 128, 128, false);
        fill(f.y_tc, 0xFFu);
        const std::vector<uint16_t> hc0(f.hc_tc.as<uint16_t>(), f.hc_tc.as<uint16_t>() + size_t(16) * kHc * 128);
        setenv(pf::kTcDisableEnv, "1", 1);
        bool   took = true;
        Status e;
        (void)run_frame([&](CudaStream& s) {
            took = pf::prefill_bf16_gemm(s, gemm_args(f, true, f.y_tc, f.hc_tc), &e);
            return e;
        });
        report(!pf::tc_prefill_enabled() && !took && e.ok() && all_bytes(f.y_tc, 0xFFu) &&
                   std::memcmp(hc0.data(), f.hc_tc.as<uint16_t>(), hc0.size() * 2u) == 0,
               "gemm: env=1 -> false, err OK, y / hc_x untouched");
        bool took_rows = true;
        (void)run_frame([&](CudaStream& s) {
            took_rows = pf::prefill_bf16_gemv_rows(s, gemm_args(f, true, f.y_tc, f.hc_tc), &e);
            return e;
        });
        report(!took_rows && e.ok() && all_bytes(f.y_tc, 0xFFu), "gemv_rows: env=1 -> false, y untouched");
        unsetenv(pf::kTcDisableEnv);

        Bf16GemvArgs g7 = gemm_args(f, true, f.y_tc, f.hc_tc);
        g7.rows         = 7;
        (void)run_frame([&](CudaStream& s) {
            took = pf::prefill_bf16_gemm(s, g7, &e);
            return e;
        });
        report(!took && e.ok() && all_bytes(f.y_tc, 0xFFu), "gemm: rows = 7 -> false, err OK, y untouched");

        Bf16GemvArgs gs = gemm_args(f, true, f.y_tc, f.hc_tc);
        gs.y            = f.y_tc.at(0, 64); // far too small
        (void)run_frame([&](CudaStream& s) {
            took = pf::prefill_bf16_gemm(s, gs, &e);
            return Status::Ok();
        });
        report(!took && !e.ok() && all_bytes(f.y_tc, 0xFFu) &&
                   std::memcmp(hc0.data(), f.hc_tc.as<uint16_t>(), hc0.size() * 2u) == 0,
               "gemm: undersized y -> false with error (%s), nothing written", e.message.c_str());
    }
    // MoE
    {
        const MoeFix     m  = make_moe(8, 2, 128, 128, 128);
        const uint32_t   R  = 16;
        const MoeScratch sr = make_scratch(m, R);
        Buf x = upload(rand_bf16(size_t(R) * m.D, -1.0f, 1.0f)), inj = upload(rand_bf16(size_t(R) * kHc, 0.0f, 2.0f));
        Buf hcx = upload(rand_bf16(size_t(R) * kHc * m.D, -2.0f, 2.0f));
        const std::vector<uint16_t> hc0(hcx.as<uint16_t>(), hcx.as<uint16_t>() + size_t(R) * kHc * m.D);
        Buf out = make_buf(uint64_t(R) * m.D * 2u), ws = make_buf(pf::moe_group_ws_bytes(R, m.K, m.E));
        fill(out, 0xFFu);
        MoeLayerArgs a = moe_args(m, sr, R, true, false);
        a.x            = x.view();
        a.out          = out.view();
        a.hc_x         = hcx.view();
        a.hc_inj       = inj.view();
        setenv(pf::kTcDisableEnv, "TRUE", 1);
        bool   took = true;
        Status e;
        (void)run_frame([&](CudaStream& s) {
            took = pf::prefill_moe_layer(K(), s, a, ws.view(), &e);
            return e;
        });
        unsetenv(pf::kTcDisableEnv);
        const bool hc_same = std::memcmp(hc0.data(), hcx.as<uint16_t>(), hc0.size() * 2u) == 0;
        report(!took && e.ok() && all_bytes(out, 0xFFu) && hc_same, "moe: env=TRUE -> false, out / hc_x untouched");
        MoeLayerArgs a5 = a;
        a5.rows         = 5;
        (void)run_frame([&](CudaStream& s) {
            took = pf::prefill_moe_layer(K(), s, a5, ws.view(), &e);
            return e;
        });
        report(!took && e.ok() && all_bytes(out, 0xFFu), "moe: rows = 5 -> false, out untouched");
        (void)run_frame([&](CudaStream& s) {
            took = pf::prefill_moe_layer(K(), s, a, ws.at(0, 16), &e);
            return Status::Ok();
        });
        report(!took && !e.ok() && all_bytes(out, 0xFFu) &&
                   std::memcmp(hc0.data(), hcx.as<uint16_t>(), hc0.size() * 2u) == 0,
               "moe: undersized group_ws -> false with error (%s), nothing written", e.message.c_str());
    }
    // Attention
    {
        AttnFix f = make_attn(64, 4, 2, 16, 3, 12, false, 4u);
        fill(f.out_tc, 0xFFu);
        setenv(pf::kTcDisableEnv, "yes", 1);
        bool   took = true;
        Status e;
        (void)run_frame([&](CudaStream& s) {
            took = pf::prefill_qsa_attn(s, attn_args(f, f.out_tc), &e);
            return e;
        });
        unsetenv(pf::kTcDisableEnv);
        report(!took && e.ok() && all_bytes(f.out_tc, 0xFFu), "attn: env=yes -> false, out untouched");
        AttnArgs a6 = attn_args(f, f.out_tc);
        a6.rows     = 6;
        (void)run_frame([&](CudaStream& s) {
            took = pf::prefill_qsa_attn(s, a6, &e);
            return e;
        });
        report(!took && e.ok() && all_bytes(f.out_tc, 0xFFu), "attn: rows = 6 -> false, out untouched");
        setenv(pf::kTcDisableEnv, "0", 1);
        (void)run_frame([&](CudaStream& s) {
            took = pf::prefill_qsa_attn(s, attn_args(f, f.out_tc), &e);
            return e;
        });
        unsetenv(pf::kTcDisableEnv);
        report(took && e.ok() && !all_bytes(f.out_tc, 0xFFu) && guards_ok(f.out_tc),
               "attn: env=0 keeps the fast path enabled (taken, output written, canaries intact)");
    }
}

// =================================================================================================================
// 6. v0.10.0 NVFP4 routed experts: W4A8 FP8 MoE MMA (rows > 32) + grouped Warp-GEMV prefetch (rows <= 32)
// =================================================================================================================
constexpr const char* kW4a8Env  = "STATOR_NO_V10_MOE_W4A8";
constexpr const char* kGgV10Env = "STATOR_NO_V10_GROUPED_GEMV";

// ---- host numerics (IEEE FP32 / FP64; this TU's host code never uses fast math) --------------------------------
float e2m1_f(uint32_t c) {
    static constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float            m       = kMag[c & 7u];
    return ((c & 8u) != 0u && m != 0.0f) ? -m : m; // -0 (0x8) decodes to +0
}

float e4m3_f(uint8_t b) { // E4M3FN decode (0x7F / 0xFF = NaN, no Inf)
    const uint32_t ex = (uint32_t(b) >> 3) & 15u;
    const uint32_t mt = uint32_t(b) & 7u;
    float          mag;
    if (ex == 15u && mt == 7u) {
        mag = std::numeric_limits<float>::quiet_NaN();
    } else if (ex == 0u) {
        mag = std::ldexp(float(mt), -9);
    } else {
        mag = std::ldexp(1.0f + float(mt) / 8.0f, int(ex) - 7);
    }
    return (b & 0x80u) != 0u ? -mag : mag;
}

// cvt.rn.satfinite.e4m3 (E4M3FN): round to nearest even on the E4M3 grid, |x| >= 448 -> 448, NaN -> NaN.
float e4m3_rn(float x) {
    if (std::isnan(x)) {
        return x;
    }
    const double a = std::fabs(double(x));
    double       q;
    if (a >= 448.0) {
        q = 448.0;
    } else if (a < 0.015625) {
        q = std::nearbyint(a * 512.0) / 512.0; // subnormals: 2^-9 grid
    } else {
        int ex = 0;
        (void)std::frexp(a, &ex);                  // a = f * 2^ex, f in [0.5, 1)
        const double ulp = std::ldexp(1.0, ex - 4); // 3 mantissa bits
        q                = std::min(448.0, std::nearbyint(a / ulp) * ulp);
    }
    return float(std::copysign(q, double(x)));
}

float rA_h(float x) {
    return bf2f(f2bf(x));
}

float silu_h(float x) {
    return x / (1.0f + std::exp(-x));
}

// ---- NVFP4 projection [E, N, K] with host-side exact (W4A16) and W4A8-emulated decodes ---------------------------
struct NvProj {
    uint32_t             E = 0, N = 0, K = 0;
    std::vector<uint8_t> w, sb;   // packed E2M1 [E, N, K / 2] (low nibble = even k), E4M3 block scales [E, N, K / 16]
    std::vector<float>   st;      // s_tensor [E]
    std::vector<float>   wdq;     // e4m3(sb) * e2m1(q)                         [E, N, K]  (exact)
    std::vector<float>   wq;      // e4m3_rn(e2m1(q) * rel_q)                    [E, N, K]  (W4A8 B operand)
    std::vector<float>   sbt;     // max_q |sb| / 64 per (e, n, 64-wide k-tile)  [E, N, K / 64]
    Buf                  bw, bsb, bst;
};

uint8_t rand_scale_byte() { // E4M3 block scale in [2^-4, 3.75]
    const uint32_t ex = 3u + g_rng.below(6u), mt = g_rng.below(8u);
    return uint8_t((ex << 3) | mt);
}

NvProj make_proj(uint32_t E, uint32_t N, uint32_t K, bool extremes) {
    NvProj p;
    p.E = E;
    p.N = N;
    p.K = K;
    const uint32_t nb = K / 16u, nt = K / 64u, wb = K / 2u;
    p.w.resize(size_t(E) * N * wb);
    p.sb.resize(size_t(E) * N * nb);
    p.st.resize(E);
    for (auto& b : p.w) {
        b = uint8_t(g_rng.below(256u)); // includes -0 nibbles (0x8)
    }
    for (auto& b : p.sb) {
        b = rand_scale_byte();
    }
    for (auto& s : p.st) {
        s = g_rng.unif(0.02f, 0.04f);
    }
    if (extremes) {
        for (uint32_t e = 0; e < E; ++e) {
            auto           row = [&](uint32_t n) { return size_t(e) * N + n; };
            const uint32_t na = (e * 5u) % N, nb0 = (e * 5u + 1u) % N, nc = (e * 5u + 2u) % N;
            const uint32_t nd = (e * 5u + 3u) % N, nf = (e * 5u + 4u) % N;
            // [448, 2^-6, 0, 128] in k-tile 0 and [~1e-2, 96, 0.5, 0] in the last k-tile.
            const uint8_t s0[4] = {0x7Eu, 0x08u, 0x00u, 0x70u};
            const uint8_t s1[4] = {0x05u, 0x6Cu, 0x30u, 0x00u};
            for (uint32_t q = 0; q < 4u; ++q) {
                p.sb[row(na) * nb + q]             = s0[q];
                p.sb[row(na) * nb + (nb - 4u) + q] = s1[q];
            }
            for (uint32_t j = 0; j < nb; ++j) {
                p.sb[row(nb0) * nb + j] = 0u; // every block scale zero: smax == 0 in every k-tile
            }
            for (uint32_t j = 0; j < wb; ++j) {
                p.w[row(nc) * wb + j] = 0x88u; // every nibble -0
            }
            for (uint32_t j = 0; j < 32u; ++j) {
                p.w[row(nd) * wb + j] = 0x00u; // k-tile 0: all +0 nibbles with non-zero scales
            }
            for (uint32_t j = 0; j < 32u; ++j) {
                p.w[row(nf) * wb + j] = 0x7Fu; // k-tile 0: |e2m1| = 6 at scale 448 (e2m1 * rel = 384, no clip)
            }
            for (uint32_t q = 0; q < 4u; ++q) {
                p.sb[row(nf) * nb + q] = 0x7Eu;
            }
        }
    }
    p.wdq.assign(size_t(E) * N * K, 0.0f);
    p.wq.assign(size_t(E) * N * K, 0.0f);
    p.sbt.assign(size_t(E) * N * nt, 0.0f);
    for (uint32_t e = 0; e < E; ++e) {
        for (uint32_t n = 0; n < N; ++n) {
            const size_t   rw = size_t(e) * N + n;
            const uint8_t* wr = &p.w[rw * wb];
            const uint8_t* sr = &p.sb[rw * nb];
            for (uint32_t t = 0; t < nt; ++t) {
                float s[4]   = {0.0f, 0.0f, 0.0f, 0.0f};
                float rel[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float smax   = 0.0f;
                for (uint32_t q = 0; q < 4u; ++q) {
                    s[q] = e4m3_f(sr[t * 4u + q]);
                    smax = std::max(smax, std::fabs(s[q]));
                }
                if (smax > 0.0f) {
                    for (uint32_t q = 0; q < 4u; ++q) {
                        const float ratio = s[q] / smax;
                        rel[q]            = ratio * 64.0f;
                    }
                }
                p.sbt[rw * nt + t] = smax > 0.0f ? smax * (1.0f / 64.0f) : 0.0f;
                for (uint32_t i = 0; i < 64u; ++i) {
                    const uint32_t k   = t * 64u + i;
                    const float    v   = e2m1_f((uint32_t(wr[k >> 1]) >> ((k & 1u) * 4u)) & 0xFu);
                    p.wdq[rw * K + k]  = s[i / 16u] * v;
                    const float prod   = v * rel[i / 16u];
                    p.wq[rw * K + k]   = smax > 0.0f ? e4m3_rn(prod) : 0.0f;
                }
            }
        }
    }
    p.bw  = upload(p.w);
    p.bsb = upload(p.sb);
    p.bst = upload(p.st);
    return p;
}

struct NvMoe {
    uint32_t E = 0, topk = 0, D = 0, I = 0;
    NvProj   g, u, d; // gate / up [E, I, D], down [E, D, I]
};

NvMoe make_nvmoe(uint32_t E, uint32_t topk, uint32_t D, uint32_t I, bool extremes) {
    NvMoe m;
    m.E    = E;
    m.topk = topk;
    m.D    = D;
    m.I    = I;
    m.g    = make_proj(E, I, D, extremes);
    m.u    = make_proj(E, I, D, extremes);
    m.d    = make_proj(E, D, I, extremes);
    return m;
}

// Per-(row, 64-wide k-tile) W4A8 A quantisation, exactly as qw4_nvfp4_moe_mma_w4a8 (fdiv.rn / mul.rn / cvt.rn).
void quant_a(const std::vector<float>& a, uint32_t K, std::vector<float>& aq, std::vector<float>& sa) {
    const uint32_t nt = K / 64u;
    aq.assign(K, 0.0f);
    sa.assign(nt, 0.0f);
    for (uint32_t t = 0; t < nt; ++t) {
        float am = 0.0f;
        for (uint32_t i = 0; i < 64u; ++i) {
            am = std::max(am, std::fabs(a[t * 64u + i]));
        }
        sa[t]           = am * (1.0f / 448.0f);
        const float inv = am > 0.0f ? 448.0f / am : 0.0f;
        for (uint32_t i = 0; i < 64u; ++i) {
            const float v      = a[t * 64u + i] * inv;
            aq[t * 64u + i]    = e4m3_rn(v);
        }
    }
}

double dot_exact(const NvProj& p, uint32_t e, uint32_t n, const float* a) {
    const float* w = &p.wdq[(size_t(e) * p.N + n) * p.K];
    double       s = 0.0;
    for (uint32_t k = 0; k < p.K; ++k) {
        s += double(w[k]) * double(a[k]);
    }
    return s;
}

double dot_w4a8(const NvProj& p, uint32_t e, uint32_t n, const float* aq, const float* sa) {
    const size_t   rw  = size_t(e) * p.N + n;
    const uint32_t nt  = p.K / 64u;
    const float*   w   = &p.wq[rw * p.K];
    const float*   sbt = &p.sbt[rw * nt];
    double         s   = 0.0;
    for (uint32_t t = 0; t < nt; ++t) {
        double tt = 0.0;
        for (uint32_t i = 0; i < 64u; ++i) {
            tt += double(w[t * 64u + i]) * double(aq[t * 64u + i]);
        }
        const float sc = sa[t] * sbt[t]; // device: mul.rn.f32(sa, sbt)
        s += tt * double(sc);
    }
    return s;
}

uint16_t epi_gate_up(double g_acc, double u_acc, float stg, float stu) {
    const float gs = float(g_acc) * stg;
    const float us = float(u_acc) * stu;
    const float g  = rA_h(gs);
    const float u  = rA_h(us);
    const float sg = rA_h(silu_h(g));
    return f2bf(sg * u);
}

uint16_t epi_down(double acc, float std_, float wk) {
    const float ds = float(acc) * std_;
    const float d  = rA_h(ds);
    return f2bf(d * wk);
}

// ---- launch + compare ---------------------------------------------------------------------------------------------
struct NvOut {
    Buf         h, y;
    bool        ok     = false;
    bool        guards = false;
    std::string err;
};

NvOut run_nv(const NvMoe& m, const Buf& x, const Buf& ids, const Buf& wts, uint32_t rows, bool preserve_h) {
    NvOut          o;
    const uint64_t P = uint64_t(rows) * m.topk;
    o.h              = make_buf(P * m.I * 2u);
    o.y              = make_buf(P * m.D * 2u);
    fill(o.h, 0xCCu);
    fill(o.y, 0xCCu);
    Buf                          ws = make_buf(nv::nvfp4_group_ws_bytes(rows, m.topk, m.E));
    nv::detail::Nvfp4GroupLaunch gl{};
    gl.x          = x.as<uint16_t>();
    gl.ids        = ids.as<int32_t>();
    gl.weights    = wts.as<uint16_t>();
    gl.w.w_gate   = m.g.bw.as<uint8_t>();
    gl.w.sb_gate  = m.g.bsb.as<uint8_t>();
    gl.w.st_gate  = m.g.bst.as<float>();
    gl.w.w_up     = m.u.bw.as<uint8_t>();
    gl.w.sb_up    = m.u.bsb.as<uint8_t>();
    gl.w.st_up    = m.u.bst.as<float>();
    gl.w.w_down   = m.d.bw.as<uint8_t>();
    gl.w.sb_down  = m.d.bsb.as<uint8_t>();
    gl.w.st_down  = m.d.bst.as<float>();
    gl.h          = o.h.as<uint16_t>();
    gl.y          = o.y.as<uint16_t>();
    gl.ws         = ws.as<void>();
    gl.rows       = rows;
    gl.top_k      = m.topk;
    gl.n_experts  = m.E;
    gl.d_model    = m.D;
    gl.d_ff       = m.I;
    gl.preserve_h = preserve_h;
    const Status st =
        run_frame([&](CudaStream& s) { return nv::detail::launch_nvfp4_moe_experts_mma(s.raw_stream(), gl); });
    o.ok     = st.ok();
    o.err    = st.message;
    o.guards = guards_ok(o.h) && guards_ok(o.y) && guards_ok(ws);
    return o;
}

struct NvCmp {
    std::vector<double> h_gpu, h_emu, h_ex; // valid pairs x I   (h_emu: W4A8 emulation from x)
    std::vector<double> y_gpu, y_emu, y_ex; // valid pairs x D   (oracles fed with the DEVICE h of the pair)
    bool                invalid_y_zero = true;
    uint32_t            n_invalid      = 0;
};

NvCmp nv_compare(const NvMoe& m, const std::vector<uint16_t>& hx, const std::vector<int32_t>& ids,
                 const std::vector<uint16_t>& wts, uint32_t rows, const NvOut& o, bool emulate) {
    NvCmp              c;
    const uint32_t     D = m.D, I = m.I, tk = m.topk;
    const uint16_t*    hg = o.h.as<uint16_t>();
    const uint16_t*    yg = o.y.as<uint16_t>();
    std::vector<float> xa(D), ha(I), xq, xs, hq, hs;
    for (uint32_t p = 0; p < rows * tk; ++p) {
        const int32_t e = ids[p];
        if (e < 0 || uint32_t(e) >= m.E) {
            ++c.n_invalid;
            for (uint32_t d = 0; d < D; ++d) {
                c.invalid_y_zero = c.invalid_y_zero && yg[size_t(p) * D + d] == 0u;
            }
            continue;
        }
        const uint32_t eu = uint32_t(e), r = p / tk;
        for (uint32_t k = 0; k < D; ++k) {
            xa[k] = bf2f(hx[size_t(r) * D + k]);
        }
        if (emulate) {
            quant_a(xa, D, xq, xs);
        }
        for (uint32_t n = 0; n < I; ++n) {
            const double ge = dot_exact(m.g, eu, n, xa.data());
            const double ue = dot_exact(m.u, eu, n, xa.data());
            c.h_ex.push_back(bf2f(epi_gate_up(ge, ue, m.g.st[eu], m.u.st[eu])));
            if (emulate) {
                const double gq = dot_w4a8(m.g, eu, n, xq.data(), xs.data());
                const double uq = dot_w4a8(m.u, eu, n, xq.data(), xs.data());
                c.h_emu.push_back(bf2f(epi_gate_up(gq, uq, m.g.st[eu], m.u.st[eu])));
            }
            c.h_gpu.push_back(bf2f(hg[size_t(p) * I + n]));
        }
        for (uint32_t k = 0; k < I; ++k) {
            ha[k] = bf2f(hg[size_t(p) * I + k]);
        }
        if (emulate) {
            quant_a(ha, I, hq, hs);
        }
        const float wk = bf2f(wts[p]);
        for (uint32_t n = 0; n < D; ++n) {
            c.y_ex.push_back(bf2f(epi_down(dot_exact(m.d, eu, n, ha.data()), m.d.st[eu], wk)));
            if (emulate) {
                c.y_emu.push_back(bf2f(epi_down(dot_w4a8(m.d, eu, n, hq.data(), hs.data()), m.d.st[eu], wk)));
            }
            c.y_gpu.push_back(bf2f(yg[size_t(p) * D + n]));
        }
    }
    return c;
}

struct NvErr {
    size_t n = 0, nonfinite = 0;
    double max_abs = 0.0, max_ref = 0.0, rel_l2 = 0.0, cos = 1.0;
};

NvErr measure(const std::vector<double>& got, const std::vector<double>& ref) {
    NvErr  e;
    double num = 0.0, den = 0.0, gg = 0.0, gr = 0.0;
    e.n = ref.size();
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            ++e.nonfinite;
            continue;
        }
        const double d = got[i] - ref[i];
        e.max_abs      = std::max(e.max_abs, std::fabs(d));
        e.max_ref      = std::max(e.max_ref, std::fabs(ref[i]));
        num += d * d;
        den += ref[i] * ref[i];
        gg += got[i] * got[i];
        gr += got[i] * ref[i];
    }
    e.rel_l2 = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
    e.cos    = (gg > 0.0 && den > 0.0) ? gr / std::sqrt(gg * den) : ((gg == 0.0 && den == 0.0) ? 1.0 : 0.0);
    return e;
}

// Per-column normalisation by max |ref| of the column (extreme-scale columns cannot mask errors elsewhere). An
// all-zero reference column must be EXACTLY zero on the device (scaled by 1e20 otherwise).
NvErr measure_colnorm(std::vector<double> got, std::vector<double> ref, uint32_t ncols) {
    std::vector<double> cm(ncols, 0.0);
    for (size_t i = 0; i < ref.size(); ++i) {
        cm[i % ncols] = std::max(cm[i % ncols], std::fabs(ref[i]));
    }
    for (size_t i = 0; i < ref.size(); ++i) {
        const double s = 1.0 / std::max(cm[i % ncols], 1e-20);
        got[i] *= s;
        ref[i] *= s;
    }
    return measure(got, ref);
}

bool gate(const std::string& what, const NvErr& e, double rel_lim, double cos_min, double abs_lim_rel) {
    const double abs_lim = abs_lim_rel * std::max(1.0, e.max_ref);
    const bool   ok      = e.n > 0 && e.nonfinite == 0 && e.rel_l2 <= rel_lim && e.cos >= cos_min &&
                    (abs_lim_rel <= 0.0 || e.max_abs <= abs_lim);
    return report(ok, "%s: n=%zu rel_l2=%.3e (lim %.2e) cos=%.7f (min %.4f) max_abs=%.3e (lim %.3e) nonfinite=%zu",
                  what.c_str(), e.n, e.rel_l2, rel_lim, e.cos, cos_min, e.max_abs, abs_lim_rel > 0.0 ? abs_lim : -1.0,
                  e.nonfinite);
}

std::vector<int32_t> make_route(uint32_t rows, uint32_t topk, uint32_t E, bool skewed, bool invalid) {
    std::vector<int32_t> ids(size_t(rows) * topk);
    for (uint32_t p = 0; p < rows * topk; ++p) {
        if (invalid && p % 17u == 3u) {
            ids[p] = -1;
        } else if (invalid && p % 23u == 5u) {
            ids[p] = int32_t(E + p % 3u); // >= n_experts
        } else if (skewed && g_rng.below(10u) < 6u) {
            ids[p] = 0; // hot expert: many BM tiles + tail
        } else {
            ids[p] = int32_t(g_rng.below(E));
        }
    }
    return ids;
}

// BF16 activations in [-1, 1] plus an all-zero row (amax == 0), a row whose k-tile 0 is zero, and a 40.0 outlier.
std::vector<uint16_t> make_x(uint32_t rows, uint32_t D) {
    std::vector<uint16_t> hx = rand_bf16(size_t(rows) * D, -1.0f, 1.0f);
    for (uint32_t k = 0; k < D; ++k) {
        hx[size_t(1) * D + k] = 0u;
    }
    for (uint32_t k = 0; k < 64u; ++k) {
        hx[size_t(2) * D + k] = 0u;
    }
    hx[size_t(3) * D + 5u] = f2bf(40.0f);
    return hx;
}

std::vector<uint16_t> make_wts(uint32_t P) {
    std::vector<uint16_t> w(P);
    for (auto& v : w) {
        v = f2bf(g_rng.unif(0.05f, 0.5f));
    }
    return w;
}

void w4a8_case(const char* tag, uint32_t E, uint32_t topk, uint32_t D, uint32_t I, uint32_t rows, bool skewed,
               bool invalid, bool extremes, bool rollback, bool fp8) {
    const NvMoe                 m   = make_nvmoe(E, topk, D, I, extremes);
    const uint32_t              P   = rows * topk;
    const std::vector<uint16_t> hx  = make_x(rows, D);
    const std::vector<int32_t>  ids = make_route(rows, topk, E, skewed, invalid);
    const std::vector<uint16_t> wts = make_wts(P);
    Buf                         xb = upload(hx), idb = upload(ids), wtb = upload(wts);
    const std::string nm = fmt("w4a8[%s] E=%u k=%u D=%u I=%u rows=%u (BM=%u)%s%s%s", tag, E, topk, D, I, rows,
                               rows > nv::kNvfp4MoeBm32MaxRows ? 64u : 32u, skewed ? " skewed" : "",
                               invalid ? " invalid-ids" : "", extremes ? " extremes" : "");

    const NvOut o = run_nv(m, xb, idb, wtb, rows, true);
    if (!report(o.ok, "%s: launch (%s)", nm.c_str(), o.err.c_str())) {
        return;
    }
    report(o.guards, "%s: canaries around h / y / group_ws intact", nm.c_str());
    const NvOut oq = run_nv(m, xb, idb, wtb, rows, false);
    report(oq.ok && oq.guards && same_payload(o.h, oq.h, uint64_t(P) * I * 2u) &&
               same_payload(o.y, oq.y, uint64_t(P) * D * 2u),
           "%s: preserve_h=false BITWISE == preserve_h=true (h, y)", nm.c_str());

    const NvCmp c = nv_compare(m, hx, ids, wts, rows, o, fp8);
    report(c.invalid_y_zero, "%s: %u invalid-expert pairs give y == +0 exactly", nm.c_str(), c.n_invalid);
    if (fp8) {
        if (extremes) {
            gate(nm + " h vs W4A8 emulation (col-normalised)", measure_colnorm(c.h_gpu, c.h_emu, I), 5e-3, 0.9999,
                 2e-2);
            gate(nm + " y vs W4A8 emulation (col-normalised)", measure_colnorm(c.y_gpu, c.y_emu, D), 5e-3, 0.9999,
                 2e-2);
        }
        gate(nm + " h vs W4A8 emulation", measure(c.h_gpu, c.h_emu), 5e-3, 0.9999, 2e-2);
        gate(nm + " y vs W4A8 emulation", measure(c.y_gpu, c.y_emu), 5e-3, 0.9999, 2e-2);
        // Accuracy vs the unquantised W4A16 FP64 oracle; E4M3 RN noise (~2.5-3% RMS per operand element) sets the floor.
        const NvErr ih = measure(c.h_emu, c.h_ex), iy = measure(c.y_emu, c.y_ex);
        std::printf("  [info] %s inherent W4A8 error (emulation vs W4A16): h rel_l2=%.3e cos=%.6f | y rel_l2=%.3e "
                    "cos=%.6f\n",
                    nm.c_str(), ih.rel_l2, ih.cos, iy.rel_l2, iy.cos);
        gate(nm + " h vs W4A16 FP64 (SwiGLU of two W4A8 GEMMs)", measure(c.h_gpu, c.h_ex),
             std::min(6e-2, ih.rel_l2 * 1.1 + 2e-3), 0.998, -1.0);
        gate(nm + " y vs W4A16 FP64 (one W4A8 GEMM, device h)", measure(c.y_gpu, c.y_ex),
             std::min(4.5e-2, iy.rel_l2 * 1.1 + 2e-3), 0.999, -1.0);
    } else {
        std::printf("  [info] %s: device < sm_89 -> W4A16 BF16 fallback expected\n", nm.c_str());
        gate(nm + " h vs W4A16 FP64 (fallback)", measure(c.h_gpu, c.h_ex), 4e-3, 0.99999, 2e-2);
        gate(nm + " y vs W4A16 FP64 (fallback)", measure(c.y_gpu, c.y_ex), 4e-3, 0.99999, 2e-2);
    }

    if (rollback) {
        setenv(kW4a8Env, "1", 1);
        const bool  off = !nv::detail::w4a8_moe_mma_enabled();
        const NvOut ob  = run_nv(m, xb, idb, wtb, rows, true);
        unsetenv(kW4a8Env);
        if (report(off && ob.ok && ob.guards, "%s: %s=1 rollback launch (%s), canaries intact", nm.c_str(), kW4a8Env,
                   ob.err.c_str())) {
            const NvCmp cb = nv_compare(m, hx, ids, wts, rows, ob, false);
            gate(nm + " rollback h (W4A16 BF16 MMA) vs W4A16 FP64", measure(cb.h_gpu, cb.h_ex), 4e-3, 0.99999, 2e-2);
            gate(nm + " rollback y (W4A16 BF16 MMA) vs W4A16 FP64", measure(cb.y_gpu, cb.y_ex), 4e-3, 0.99999, 2e-2);
            report(cb.invalid_y_zero, "%s: rollback invalid-expert pairs give y == +0", nm.c_str());
            if (fp8) {
                report(!same_payload(o.h, ob.h, uint64_t(P) * I * 2u),
                       "%s: rollback really switches kernels (W4A8 h != W4A16 h)", nm.c_str());
            }
        }
        const NvOut oa = run_nv(m, xb, idb, wtb, rows, true);
        report(oa.ok && same_payload(o.h, oa.h, uint64_t(P) * I * 2u) && same_payload(o.y, oa.y, uint64_t(P) * D * 2u),
               "%s: unset %s re-enables W4A8 on the next call (bitwise == first run)", nm.c_str(), kW4a8Env);
    }
}

void test_nvfp4_w4a8_moe() {
    section("v0.10.0 NVFP4 MoE W4A8 FP8 MMA (mma.sync m16n8k32 e4m3) vs W4A8 emulation / W4A16 FP64");
    const bool fp8 = nv::detail::device_supports_fp8_mma();
    std::printf("  device_supports_fp8_mma() = %d, w4a8_moe_mma_enabled() = %d\n", int(fp8),
                int(nv::detail::w4a8_moe_mma_enabled()));
    w4a8_case("bm32-basic", 8, 2, 128, 256, 40, false, false, false, true, fp8);
    w4a8_case("bm32-skew-invalid", 16, 4, 192, 192, 300, true, true, false, false, fp8); // D = 192: partial BN=128
    w4a8_case("bm32-extremes", 4, 2, 256, 128, 64, false, true, true, false, fp8);
    w4a8_case("bm64-skew-invalid", 8, 2, 128, 128, 1100, true, true, false, true, fp8);
    w4a8_case("bm64-extremes-k1", 4, 1, 128, 64, 1056, false, false, true, false, fp8); // down k_dim = 64: 1 k-tile
    static constexpr uint32_t kDims[]  = {64u, 128u, 192u, 256u, 320u};
    static constexpr uint32_t kEs[]    = {4u, 8u, 16u, 32u};
    static constexpr uint32_t kTopks[] = {1u, 2u, 4u};
    for (uint32_t t = 0; t < 3u; ++t) {
        const uint32_t rows = 33u + g_rng.below(224u);
        const uint32_t E    = kEs[g_rng.below(4u)];
        const uint32_t topk = kTopks[g_rng.below(3u)];
        const uint32_t D    = kDims[g_rng.below(5u)];
        const uint32_t I    = kDims[g_rng.below(5u)];
        const std::string tag = fmt("random-%u", t);
        w4a8_case(tag.c_str(), E, topk, D, I, rows, g_rng.below(2u) == 0u, g_rng.below(2u) == 0u, false, false, fp8);
    }
}

void gg_case(uint32_t E, uint32_t topk, uint32_t D, uint32_t I, uint32_t rows) {
    const NvMoe                 m   = make_nvmoe(E, topk, D, I, false);
    const uint32_t              P   = rows * topk;
    const std::vector<uint16_t> hx  = make_x(rows, D);
    const std::vector<int32_t>  ids = make_route(rows, topk, E, false, true);
    const std::vector<uint16_t> wts = make_wts(P);
    Buf                         xb = upload(hx), idb = upload(ids), wtb = upload(wts);
    const std::string nm = fmt("grouped_gemv E=%u k=%u D=%u I=%u rows=%u", E, topk, D, I, rows);

    setenv(kGgV10Env, "1", 1);
    const bool  off  = !nv::detail::grouped_gemv_v10_enabled();
    const NvOut base = run_nv(m, xb, idb, wtb, rows, true);
    unsetenv(kGgV10Env);
    const NvOut v10 = run_nv(m, xb, idb, wtb, rows, true);
    if (!report(off && base.ok && v10.ok && base.guards && v10.guards, "%s: launches (v0.6 %s, v0.10 %s), canaries",
                nm.c_str(), base.err.c_str(), v10.err.c_str())) {
        return;
    }
    report(same_payload(base.h, v10.h, uint64_t(P) * I * 2u) && same_payload(base.y, v10.y, uint64_t(P) * D * 2u),
           "%s: v0.10 prefetch BITWISE == %s=1 (h, y)", nm.c_str(), kGgV10Env);
    const NvCmp c = nv_compare(m, hx, ids, wts, rows, v10, false);
    gate(nm + " h vs W4A16 FP64", measure(c.h_gpu, c.h_ex), 4e-3, 0.99999, 2e-2);
    gate(nm + " y vs W4A16 FP64", measure(c.y_gpu, c.y_ex), 4e-3, 0.99999, 2e-2);
    report(c.invalid_y_zero, "%s: %u invalid-expert pairs give y == +0", nm.c_str(), c.n_invalid);
}

void test_nvfp4_grouped_gemv_v10() {
    section("v0.10.0 NVFP4 grouped Warp-GEMV (rows <= 32) register prefetch: bitwise == v0.6 loop");
    setenv("STATOR_NO_V11_GROUPED_V16", "1", 1);
    gg_case(32, 8, 576, 512, 16); // gate_up: 2 full 256-col chunks + 64-col tail; down: 2 chunks
    gg_case(16, 4, 2304, 256, 32); // k_dim > 2048: __ldg activation path (no SMEM cache), 9 chunks
    gg_case(8, 2, 256, 64, 9);     // down k_dim = 64: zero full chunks (tail only)
    unsetenv("STATOR_NO_V11_GROUPED_V16");
}

void cpu_v10_env_flags() {
    section("v0.10.0 rollback flags re-read on every call (CPU)");
    bool ok = true;
    setenv(kW4a8Env, "1", 1);
    ok = ok && !nv::detail::w4a8_moe_mma_enabled();
    setenv(kW4a8Env, "0", 1);
    ok = ok && nv::detail::w4a8_moe_mma_enabled();
    setenv(kW4a8Env, "on", 1);
    ok = ok && !nv::detail::w4a8_moe_mma_enabled();
    unsetenv(kW4a8Env);
    ok = ok && nv::detail::w4a8_moe_mma_enabled();
    report(ok, "%s: 1 -> off, 0 -> on, on -> off, unset -> on", kW4a8Env);
    ok = true;
    setenv(kGgV10Env, "TRUE", 1);
    ok = ok && !nv::detail::grouped_gemv_v10_enabled();
    setenv(kGgV10Env, "", 1);
    ok = ok && nv::detail::grouped_gemv_v10_enabled();
    setenv(kGgV10Env, "yes", 1);
    ok = ok && !nv::detail::grouped_gemv_v10_enabled();
    unsetenv(kGgV10Env);
    ok = ok && nv::detail::grouped_gemv_v10_enabled();
    report(ok, "%s: TRUE -> off, empty -> on, yes -> off, unset -> on", kGgV10Env);
}

} // namespace

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;
    std::printf("=== stator Qwen4 v0.2.0 SM121 tensor-core prefill unit suite (test_qwen4_prefill_mma) ===\n");
    // CI may export rollback / opt-in flags that reroute the tested paths: run with them cleared, restore at exit.
    struct SavedEnv {
        const char* name;
        bool        had;
        std::string val;
    };
    const char* const kEnvs[] = {pf::kTcDisableEnv,     kW4a8Env, kGgV10Env, nv::kGroupedGemvDisableEnv,
                                 nv::kHwFp4MmaEnableEnv, nv::kHwFp4MmaDisableEnv};
    std::vector<SavedEnv> saved_env;
    for (const char* n : kEnvs) {
        const char* v = std::getenv(n);
        saved_env.push_back(SavedEnv{n, v != nullptr, v != nullptr ? std::string(v) : std::string()});
        unsetenv(n);
    }

    cpu_env_flag();
    cpu_v10_env_flags();

    int               n_dev = 0;
    const cudaError_t pe    = cudaGetDeviceCount(&n_dev);
    int               code  = 0;
    if (pe != cudaSuccess || n_dev == 0) {
        std::printf("\nSKIP: no CUDA device (%s) -- GPU checks not run\n", cudaGetErrorString(pe));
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
                test_gemm();
                test_gemv_rows();
                test_moe();
                test_attn();
                test_not_taken();
                test_nvfp4_w4a8_moe();
                test_nvfp4_grouped_gemv_v10();
                pf::release_resources();
                code = g_failures != 0 ? 1 : 0;
            }
            gpu.stream.reset();
        }
        gpu.dev.reset();
        g_gpu = nullptr;
    }
    for (const SavedEnv& s : saved_env) {
        if (s.had) {
            setenv(s.name, s.val.c_str(), 1);
        }
    }
    print_summary();
    std::printf("%s\n", code == 0 ? "ALL PASS" : (code == 77 ? "SKIP (no CUDA device)" : "FAILED"));
    return code;
}
