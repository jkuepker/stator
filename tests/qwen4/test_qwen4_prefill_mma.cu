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
// Every fast-path output buffer carries 256-byte canaries before and after the payload (out-of-bounds writes).
//
// Tolerance (contract §10.1 style): max_abs <= 1e-2 * max(1, max|ref|) AND rel_l2 <= 3e-3.
// Exit code: 0 = pass, 1 = failure, 77 = no CUDA device (pure-CPU checks still run).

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
namespace pf = stator::qwen4::prefill;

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

} // namespace

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;
    std::printf("=== stator Qwen4 v0.2.0 SM121 tensor-core prefill unit suite (test_qwen4_prefill_mma) ===\n");
    // CI may export the rollback flag: run with it cleared, restore it at exit.
    const char* prev_env = std::getenv(pf::kTcDisableEnv);
    const std::string saved = prev_env != nullptr ? std::string(prev_env) : std::string();
    const bool had_env = prev_env != nullptr;
    unsetenv(pf::kTcDisableEnv);

    cpu_env_flag();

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
                pf::release_resources();
                code = g_failures != 0 ? 1 : 0;
            }
            gpu.stream.reset();
        }
        gpu.dev.reset();
        g_gpu = nullptr;
    }
    if (had_env) {
        setenv(pf::kTcDisableEnv, saved.c_str(), 1);
    }
    print_summary();
    std::printf("%s\n", code == 0 ? "ALL PASS" : (code == 77 ? "SKIP (no CUDA device)" : "FAILED"));
    return code;
}
