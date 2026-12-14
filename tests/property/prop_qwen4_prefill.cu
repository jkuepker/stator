// tests/property/prop_qwen4_prefill.cu — randomized property suite for the Qwen4 v0.2.0 SM121 tensor-core PROMPT
// prefill (stator::qwen4::prefill) against the exact IEEE-strict Qwen4Kernels dispatchers.
//
// Properties (randomized shapes; every fast-path output has 256-byte canaries before and after):
//   P1 prefill_bf16_gemm ~ bf16_gemv (tolerance) for random rows in [8, 256] (tile-tail biased), N, K, x_stride,
//      BF16 / F32 out; with hc_fuse the HcWrite epilogue is BITWISE qw4_hc_write applied to the fast path's own y.
//   P2 prefill_bf16_gemv_rows == bf16_gemv BITWISE (y + fused HcWrite) for random shapes / row counts.
//   P3 prefill_moe_layer ~ moe_layer looped over 8-row chunks (tolerance on out / hc_x) for random E, top_k, D, I,
//      I_s, rows; router logits / ids / weights BITWISE == bf16_gemv + moe_route over all rows.
//   P4 prefill_qsa_attn ~ attn_ref (tolerance) for random head_dim, GQA group, page size, pos0, rows, dense / sparse
//      (random ascending selections incl. short / empty-selection rows), plus row-split invariance: splitting the rows
//      into [0, s) and [s, R) (pos0 + s) is BITWISE identical to one call (per-row results never depend on the block).
//   P5 not-taken invariants: rows in [1, 7] or a random "disable" spelling of STATOR_NO_V02_TC_PREFILL => false, error
//      OK, outputs byte-identical (a random non-disable spelling keeps the path enabled).
//   P8 qw4_qsa_attn_prefill_tc vs STATOR_NO_V10_QSA_TC=1 across rows in {1, 3, 17, 64, 128, 513, 1024, 2048},
//      pos0 in {0, 19, 256}, hd in {128, 256}, GQA groupings, partial tail tiles, live env toggle, 0 NaN/Inf,
//      rel_l2 <= 4e-3, max_abs <= 1e-2, and canary guards.
//   P9 sparse qw4_qsa_attn_prefill_tc vs STATOR_NO_V11_QSA_SPARSE_TC=1 covering n_keys = 0, partial < 64,
//      multi-tile > 64, hd in {96, 128, 160, 256}, out-of-range/duplicate sel clamping & masking, live env toggle,
//      row-split invariance, canary guards, and !same(tc, simt) dispatch proof.
//
//   P10 fp8row autotune determinism & threshold: rows < kFp8AutotuneMinRows (128) stay deterministically on candidate 0
//       (BITWISE == STATOR_NO_V11_FP8_AUTOTUNE=1 across cold/prewarmed restarts), >= 128 selects clear >3% winners,
//       and randomized +-2% jitter never flips a tie-broken lower heuristic index.
//   P11 v0.12 memory-bound prefill & batch-decode vectorization:
//       - qw4_moe_combine_vec8 vs STATOR_NO_V12_MOE_COMBINE_VEC=1 (0-bit ==, rows >= 8 & < 8, hf_bitwise & hc_fuse)
//       - qw4_hc_mix_vec8 vs STATOR_NO_V12_NORM_HC_VEC=1 (0-bit ==, incl. non-pow2 hc_count & fallback)
//       - qw4_rmsnorm_vec2048<1,2,4,true> (__ldcs/__stcs streaming for rows >= 32) vs STATOR_NO_V12_NORM_HC_VEC=1
//         (0-bit == rollback across all rows < 32 and >= 32, unaligned fallback, 0 nonfinite)
//   P12 v0.13 FP8 quant reg cache / epilogue vec4 / QSA cp.async (0-bit == rollback) and LOCAL: 0.
//   P13 v0.14 FP8_RAW_BF16 (CUDA_R_16BF cuBLASLt raw D for BF16 outputs with rows >= 32):
//       a. vs STATOR_NO_V14_FP8_RAW_BF16=1 raw_f32 (<= 2 BF16 ULP or rel <= 0.008, 0 nonfinite) over rows {32,64,256},
//          N {128,2048,4096,8192}, K {1024,2048}, hc_fuse {0,1}, in-place y (dense / padded y_stride) vs scratch D
//          (y_stride % 8 != 0, non-16B y, y aliasing x); path proofs: y == host epilogue of the BF16 (scratch) or F32
//          (rollback) raw bit-exact, raw_f32 sentinel intact for in-place, hc_x == host HcWrite(y) bit-exact.
//       b. live env re-read, rows < 32 / out_f32 0-bit == rollback, no-raw_f32 clean fallback, prewarm.
//       c. LOCAL: 0 for qw4_fp8row_epilogue_bf16_vec8 / qw4_fp8row_epilogue_bf16.
//   P20 v0.20 GDN prefill V2 (STATOR_NO_V20_GDN_PREFILL_V2, live toggle):
//       a. qw4_gdn_chunk_{prep,scan}_v20 / rmsnorm V2 kernels: LOCAL 0, REG <= 128, SMEM <= 48 KiB, occupancy.
//       c. chunk prep + scan for T in {1,7,31,63,64,65,127,128,129,192,255,256,320,513}, GQA / no-GQA, padded and odd
//          qkv strides, non-zero S0, NaN-poisoned work: V2 (FP32 U) BITWISE == V1; V1 / V2 vs FP64 reference
//          (rel <= 2.5e-2), V2 vs V1 (rel <= 1e-2); finite active work, untouched upper slab halves, canaries,
//          in-place state, 64-split invariance, 4 B-aligned work -> V1 fallback.
//       e. prefill_rmsnorm_gated 0-bit == Qwen4Kernels::rmsnorm_gated; unsupported shapes not handled, y untouched.
//   P22 v0.20 QSA top-k V2 (STATOR_NO_V20_QSA_TOPK_V2, live toggle) + V1 union tail page_table OOB regression:
//       a. live env re-read; prefill_qsa_topk not handled (false, err OK, outputs untouched) when disabled by either
//          flag; launch counter proves qw4_qsa_topk_v20 ran when enabled.
//       b. qw4_qsa_topk_v20: LOCAL 0, REG <= 128, SMEM <= 48128, occupancy >= 1.
//       c. prefill_qsa_topk BITWISE == Qwen4Kernels::qsa_topk (cg <= / > 8192, ties, +-0, subnormals, +-inf, NaN,
//          unaligned score rows, sel_stride > budget).
//       d. V1 qw4_qsa_attn_prefill_sparse_union_br2 with page_tokens % 4 != 0: tail-group keys past t_max never index
//          page_table out of bounds (clean vs attn_ref, dirty selections canary / NaN-free).
//   P23 v0.21 QSA sparse union BR=2 V3 (qw4_qsa_attn_prefill_sparse_union_br2_v21, STATOR_NO_V21_QSA_BR2_V3, live):
//       a. live env re-read (1/true/TRUE/yes/on disable; unset / 0 / "" / off / false keep V3).
//       b. kernel attributes: LOCAL 0, REG <= 128, static SMEM <= 48128 (+ ptxas reserve <= 49152), occupancy >= 1.
//       c. dispatch matrix with V3 / V1 launch counters: V3 only for head_dim 256, group 8, page_tokens % 4 == 0, cp.async
//          path, rows >= 2; every other shape (and STATOR_NO_V21_QSA_BR2_V3=1) launches V1 / BR=1, 0 V3 launches.
//       d. live on -> off -> on toggle on one fixture (launch counters per phase).
//       e. causal / union-shape matrix (pos0 == 0 and > 0, odd rows, 0 / 1 / many selected groups, skewed, full, partial,
//          all (pos0 + rows) % 4 tails, clean + dirty selections): V3 vs V1 and V3 / V1 vs attn_ref (tol_qsa_tc), output
//          and scratch canaries intact, NaN-free; shuffled page_table ends exactly at the last causal page (its 0xA5
//          guard decodes to a huge page id: any out-of-range lookup faults the run).
//       f. page_tokens % 4 != 0: V1 fallback, 0 V3 launches, tail keys past t_max stay in bounds.
//
// Seed: SplitMix64 (raw bits only, reproducible across standard libraries); `--seed <u64>` / `--seed=<u64>` or
// STATOR_PROP_SEED. Exit code: 0 = pass, 1 = failure, 77 = no CUDA device, 2 = usage.

#include "models/qwen4/kernels/qw4_fp8row_dispatch.hpp"
#include "models/qwen4/kernels/qw4_prefill_dispatch.hpp"
#include "models/qwen4/kernels/qwen4_kernels.hpp"
#include "models/qwen4/qwen4_constants.hpp"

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

using stator::BufferView;
using stator::CudaBuffer;
using stator::CudaDevice;
using stator::CudaStream;
using stator::Status;
using namespace stator::qwen4;
namespace pf  = stator::qwen4::prefill;
namespace f8r = stator::qwen4::fp8row;

namespace stator::qwen4::fp8row {
Status fp8row_v13_local_bytes_for_test(uint32_t* max_local, uint32_t* n_kernels);
Status fp8row_v14_local_bytes_for_test(uint32_t* max_local, uint32_t* n_kernels);
Status fp8row_v16_local_bytes_for_test(uint32_t* max_local, uint32_t* n_kernels);
}

namespace stator::qwen4::prefill::detail {
Status qsa_prefill_v13_local_bytes_for_test(uint32_t* max_local, uint32_t* n_kernels);
Status qsa_prefill_v16_local_bytes_for_test(uint32_t* max_local, uint32_t* n_kernels);
Status prefill_v15_local_bytes_for_test(uint32_t* max_local, uint32_t* n_kernels);
}

namespace {

constexpr uint64_t kDefaultSeed = 0x5EED0F57A70B2026ULL;
constexpr uint32_t kHc          = 4;

// =================================================================================================================
// Reporting
// =================================================================================================================
uint64_t g_seed     = kDefaultSeed;
int      g_checks   = 0;
int      g_failures = 0;

__attribute__((format(printf, 2, 3))) bool check(bool ok, const char* f, ...) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
    }
    std::printf("  [%s] ", ok ? "PASS" : "FAIL");
    va_list ap;
    va_start(ap, f);
    std::vprintf(f, ap);
    va_end(ap);
    if (!ok) {
        std::printf("   (reproduce: --seed 0x%016" PRIx64 ")", g_seed);
    }
    std::printf("\n");
    return ok;
}

__attribute__((format(printf, 1, 2))) std::string fmt(const char* f, ...) {
    char    buf[320];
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
    std::printf("\n=== prop_qwen4_prefill: %d checks, %d failures (seed 0x%016" PRIx64 ") ===\n", g_checks,
                g_failures, g_seed);
}

// =================================================================================================================
// SplitMix64
// =================================================================================================================
struct SplitMix64 {
    uint64_t s = 0;
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    uint32_t below(uint32_t n) { return n == 0u ? 0u : uint32_t(next() % n); }
    uint32_t range(uint32_t lo, uint32_t hi) { return lo + below(hi - lo + 1u); } // inclusive
    float    unif(float lo, float hi) { return lo + (hi - lo) * float(double(next() >> 11) / 9007199254740992.0); }
    template <typename T, size_t N> T pick(const T (&a)[N]) { return a[below(uint32_t(N))]; }
};
SplitMix64 g_rng;

bool parse_u64(const char* s, uint64_t* out) {
    if (s == nullptr || *s == '\0') {
        return false;
    }
    char*                    end = nullptr;
    const unsigned long long v   = std::strtoull(s, &end, 0);
    if (end == nullptr || *end != '\0') {
        return false;
    }
    *out = static_cast<uint64_t>(v);
    return true;
}

// =================================================================================================================
// BF16 / E4M3 data
// =================================================================================================================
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

inline float rA(float f) {
    return bf2f(f2bf(f));
}

inline float mul_rn(float a, float b) {
    return std::fmaf(a, b, -0.0f);
}

std::vector<uint16_t> rand_bf16(size_t n, float lo, float hi) {
    std::vector<uint16_t> v(n);
    for (auto& x : v) {
        x = f2bf(g_rng.unif(lo, hi));
    }
    return v;
}

std::vector<uint8_t> rand_e4m3(size_t n) {
    std::vector<uint8_t> v(n);
    for (auto& b : v) {
        const uint32_t s = g_rng.below(2u), e = 5u + g_rng.below(4u), m = g_rng.below(8u);
        b = uint8_t((s << 7) | (e << 3) | m); // finite, |v| in [0.25, 3.75]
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

// Contract §10.1 style tolerance: max_abs <= 1e-2 * max(1, max|ref|) AND rel_l2 <= 3e-3.
bool tol_bf16(const std::string& what, const uint16_t* got, const uint16_t* ref, size_t n) {
    double max_ref = 0.0, max_err = 0.0, num = 0.0, den = 0.0;
    size_t bad = 0;
    for (size_t i = 0; i < n; ++i) {
        const double g = bf2f(got[i]), r = bf2f(ref[i]);
        if (!std::isfinite(g)) {
            ++bad;
        }
        max_ref = std::max(max_ref, std::fabs(r));
        max_err = std::max(max_err, std::fabs(g - r));
        num += (g - r) * (g - r);
        den += r * r;
    }
    const double rel = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
    const double lim = 1e-2 * std::max(1.0, max_ref);
    return check(bad == 0 && max_err <= lim && rel <= 3e-3 && n > 0,
                 "%s: n=%zu max_abs=%.3e (lim %.3e) rel_l2=%.3e nonfinite=%zu", what.c_str(), n, max_err, lim, rel, bad);
}

bool tol_qsa_tc(const std::string& what, const uint16_t* got, const uint16_t* ref, size_t n) {
    double max_err = 0.0, num = 0.0, den = 0.0;
    size_t bad = 0;
    for (size_t i = 0; i < n; ++i) {
        const double g = bf2f(got[i]), r = bf2f(ref[i]);
        if (!std::isfinite(g) || !std::isfinite(r)) {
            ++bad;
        }
        max_err = std::max(max_err, std::fabs(g - r));
        num += (g - r) * (g - r);
        den += r * r;
    }
    const double rel = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
    return check(bad == 0 && max_err <= 1e-2 && rel <= 4e-3 && n > 0,
                 "%s: n=%zu max_abs=%.3e (lim 1.000e-02) rel_l2=%.3e (lim 4.000e-03) nonfinite=%zu", what.c_str(), n,
                 max_err, rel, bad);
}

bool tol_f32(const std::string& what, const float* got, const float* ref, size_t n) {
    double max_ref = 0.0, max_err = 0.0, num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double g = got[i], r = ref[i];
        max_ref = std::max(max_ref, std::fabs(r));
        max_err = std::max(max_err, std::fabs(g - r));
        num += (g - r) * (g - r);
        den += r * r;
    }
    const double rel = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
    const double lim = 1e-2 * std::max(1.0, max_ref);
    return check(max_err <= lim && rel <= 3e-3 && n > 0, "%s: n=%zu max_abs=%.3e (lim %.3e) rel_l2=%.3e", what.c_str(),
                 n, max_err, lim, rel);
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
    std::printf("  [FAIL] FATAL CUDA error: %s: %s (sticky, aborting; seed 0x%016" PRIx64 ")\n", what, msg, g_seed);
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
    std::memcpy(b.as<uint8_t>(), v.data(), v.size() * sizeof(T));
    return b;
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

bool same(const Buf& a, const Buf& b, uint64_t n) {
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

bool ref_ok(const Status& st, const std::string& what) {
    return st.ok() || check(false, "%s: exact reference failed: %s", what.c_str(), st.message.c_str());
}

// Row counts biased to tile edges (8 / 16 / 32 / 64-row tiles) plus uniform draws.
uint32_t rand_rows(uint32_t lo, uint32_t hi) {
    static const uint32_t kEdges[] = {8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256};
    if (g_rng.below(2u) == 0u) {
        for (int tries = 0; tries < 8; ++tries) {
            const uint32_t r = g_rng.pick(kEdges);
            if (r >= lo && r <= hi) {
                return r;
            }
        }
    }
    return g_rng.range(lo, hi);
}

// =================================================================================================================
// P1 / P2: dense projections
// =================================================================================================================
struct Proj {
    uint32_t rows = 0, n = 0, k = 0, xs = 0;
    bool     hc = false, f32 = false;
    Buf      x, w, inj, y_ref, y_tc, hc_ref, hc_tc, hc_twin;
};

Proj make_proj(uint32_t rows, uint32_t n, uint32_t k, uint32_t xs, bool hc, bool f32) {
    Proj p;
    p.rows = rows;
    p.n    = n;
    p.k    = k;
    p.xs   = xs;
    p.hc   = hc;
    p.f32  = f32;
    p.x    = upload(rand_bf16(size_t(rows) * xs, -1.0f, 1.0f));
    p.w    = upload(rand_bf16(size_t(n) * k, -0.1f, 0.1f));
    p.inj  = upload(rand_bf16(size_t(rows) * kHc, 0.0f, 2.0f));
    const uint64_t yb = uint64_t(rows) * n * (f32 ? 4u : 2u);
    p.y_ref = make_buf(yb);
    p.y_tc  = make_buf(yb);
    const std::vector<uint16_t> hx = rand_bf16(size_t(rows) * kHc * n, -2.0f, 2.0f);
    p.hc_ref  = upload(hx);
    p.hc_tc   = upload(hx);
    p.hc_twin = upload(hx);
    return p;
}

Bf16GemvArgs proj_args(const Proj& p, const Buf& y, const Buf& hcx) {
    Bf16GemvArgs g{};
    g.x        = p.x.view();
    g.w        = p.w.view();
    g.y        = y.view();
    g.rows     = p.rows;
    g.n        = p.n;
    g.k        = p.k;
    g.x_stride = p.xs;
    g.out_f32  = p.f32;
    if (p.hc) {
        g.hc_fuse  = true;
        g.hc_count = kHc;
        g.hc_x     = hcx.view();
        g.hc_inj   = p.inj.view();
    }
    return g;
}

void prop_gemm(uint32_t trials) {
    section("P1 prefill_bf16_gemm ~ bf16_gemv (+ bitwise HcWrite epilogue)");
    static const uint32_t kN[] = {64, 128, 192, 256, 512};
    static const uint32_t kK[] = {64, 128, 256, 384};
    for (uint32_t t = 0; t < trials; ++t) {
        const uint32_t rows = rand_rows(8, 256), n = g_rng.pick(kN), k = g_rng.pick(kK);
        const uint32_t xs   = k + 8u * g_rng.below(3u);
        const bool     f32  = g_rng.below(4u) == 0u;
        const bool     hc   = !f32 && g_rng.below(2u) == 0u;
        Proj           p    = make_proj(rows, n, k, xs, hc, f32);
        const std::string nm = fmt("P1[%u] rows=%u N=%u K=%u xs=%u hc=%d f32=%d", t, rows, n, k, xs, int(hc), int(f32));
        if (!ref_ok(run_frame([&](CudaStream& s) { return K().bf16_gemv(s, proj_args(p, p.y_ref, p.hc_ref)); }), nm)) {
            continue;
        }
        bool   took = false;
        Status e;
        (void)run_frame([&](CudaStream& s) {
            took = pf::prefill_bf16_gemm(s, proj_args(p, p.y_tc, p.hc_tc), &e);
            return e;
        });
        if (!check(took && e.ok(), "%s: taken (%s)", nm.c_str(), e.message.c_str())) {
            continue;
        }
        const size_t ny = size_t(rows) * n;
        if (f32) {
            tol_f32(nm + " y", p.y_tc.as<float>(), p.y_ref.as<float>(), ny);
        } else {
            tol_bf16(nm + " y", p.y_tc.as<uint16_t>(), p.y_ref.as<uint16_t>(), ny);
        }
        bool hc_bitwise = true;
        if (hc) {
            const size_t nh = size_t(rows) * kHc * n;
            tol_bf16(nm + " hc_x", p.hc_tc.as<uint16_t>(), p.hc_ref.as<uint16_t>(), nh);
            HcWriteArgs hw{};
            hw.x        = p.hc_twin.view();
            hw.y        = p.y_tc.view();
            hw.inj      = p.inj.view();
            hw.rows     = rows;
            hw.d_model  = n;
            hw.hc_count = kHc;
            hc_bitwise  = ref_ok(run_frame([&](CudaStream& s) { return K().hc_write(s, hw); }), nm) &&
                         same(p.hc_twin, p.hc_tc, uint64_t(nh) * 2u);
        }
        check(hc_bitwise && guards_ok(p.y_tc) && guards_ok(p.hc_tc),
              "%s: HcWrite epilogue bitwise == qw4_hc_write(y_tc); canaries intact", nm.c_str());
    }
}

void prop_gemv_rows(uint32_t trials) {
    section("P2 prefill_bf16_gemv_rows == bf16_gemv (bitwise)");
    static const uint32_t kN[] = {1, 7, 32, 100, 256};
    static const uint32_t kK[] = {8, 64, 136, 256};
    for (uint32_t t = 0; t < trials; ++t) {
        const uint32_t rows = rand_rows(8, 200), n = g_rng.pick(kN), k = g_rng.pick(kK);
        const bool     hc   = g_rng.below(2u) == 0u;
        Proj           p    = make_proj(rows, n, k, k, hc, false);
        const std::string nm = fmt("P2[%u] rows=%u N=%u K=%u hc=%d", t, rows, n, k, int(hc));
        if (!ref_ok(run_frame([&](CudaStream& s) { return K().bf16_gemv(s, proj_args(p, p.y_ref, p.hc_ref)); }), nm)) {
            continue;
        }
        bool   took = false;
        Status e;
        (void)run_frame([&](CudaStream& s) {
            took = pf::prefill_bf16_gemv_rows(s, proj_args(p, p.y_tc, p.hc_tc), &e);
            return e;
        });
        check(took && e.ok() && same(p.y_tc, p.y_ref, uint64_t(rows) * n * 2u) &&
                  same(p.hc_tc, p.hc_ref, uint64_t(rows) * kHc * n * 2u) && guards_ok(p.y_tc) && guards_ok(p.hc_tc),
              "%s: bitwise y / HcWrite, canaries intact (%s)", nm.c_str(), e.message.c_str());
    }
}

// =================================================================================================================
// P3: sparse-MoE block
// =================================================================================================================
struct Moe {
    uint32_t E = 0, K = 0, D = 0, I = 0, Is = 0;
    Buf      router, wg, sg, wu, su, wd, sd, shg, shu, shd, shs;
};

struct MoeScr {
    Buf logits, ids, weights, probs, uids, ucnt, h, ye, shg, shu, shh, sho, shgate;
};

Moe make_moe(uint32_t E, uint32_t K, uint32_t D, uint32_t I, uint32_t Is) {
    Moe m;
    m.E  = E;
    m.K  = K;
    m.D  = D;
    m.I  = I;
    m.Is = Is;
    const size_t ew = size_t(E) * I * D, es = size_t(E) * (I / 128u) * (D / 128u);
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

MoeScr make_scr(const Moe& m, uint32_t rows) {
    MoeScr         s;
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

MoeLayerArgs moe_args(const Moe& m, const MoeScr& s, uint32_t rows, bool hc) {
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
    a.hc_fuse           = hc;
    a.hc_count          = kHc;
    return a;
}

void prop_moe(uint32_t trials) {
    section("P3 prefill_moe_layer ~ looped moe_layer (bitwise routing)");
    static const uint32_t kE[]  = {8, 16, 32, 64};
    static const uint32_t kDI[] = {128, 256};
    for (uint32_t t = 0; t < trials; ++t) {
        const uint32_t E = g_rng.pick(kE), top_k = g_rng.range(1u, std::min<uint32_t>(8u, E));
        const uint32_t D = g_rng.pick(kDI), I = g_rng.pick(kDI), Is = g_rng.pick(kDI);
        const uint32_t rows = rand_rows(8, 160);
        const bool     hc   = g_rng.below(4u) != 0u;
        const Moe      m    = make_moe(E, top_k, D, I, Is);
        const std::string nm = fmt("P3[%u] E=%u k=%u D=%u I=%u Is=%u rows=%u hc=%d", t, E, top_k, D, I, Is, rows, int(hc));
        Buf x   = upload(rand_bf16(size_t(rows) * D, -1.0f, 1.0f));
        Buf inj = upload(rand_bf16(size_t(rows) * kHc, 0.0f, 2.0f));
        const std::vector<uint16_t> hx = rand_bf16(size_t(rows) * kHc * D, -2.0f, 2.0f);
        Buf hc_ref = upload(hx), hc_tc = upload(hx);
        Buf out_ref = make_buf(uint64_t(rows) * D * 2u), out_tc = make_buf(uint64_t(rows) * D * 2u);

        const MoeScr s8 = make_scr(m, QW4_MAX_ROWS);
        const Status es = run_frame([&](CudaStream& s) {
            for (uint32_t r0 = 0; r0 < rows; r0 += QW4_MAX_ROWS) {
                const uint32_t n = std::min<uint32_t>(QW4_MAX_ROWS, rows - r0);
                MoeLayerArgs   a = moe_args(m, s8, n, hc);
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
        if (!ref_ok(es, nm)) {
            continue;
        }
        const MoeScr sr = make_scr(m, rows);
        Buf          ws = make_buf(pf::moe_group_ws_bytes(rows, top_k, E));
        MoeLayerArgs a  = moe_args(m, sr, rows, hc);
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
        if (!check(took && e.ok(), "%s: taken (%s)", nm.c_str(), e.message.c_str())) {
            continue;
        }
        tol_bf16(nm + " out", out_tc.as<uint16_t>(), out_ref.as<uint16_t>(), size_t(rows) * D);
        if (hc) {
            tol_bf16(nm + " hc_x", hc_tc.as<uint16_t>(), hc_ref.as<uint16_t>(), size_t(rows) * kHc * D);
        }
        Buf lg = make_buf(uint64_t(rows) * E * 2u), ids = make_buf(uint64_t(rows) * top_k * 4u);
        Buf wt = make_buf(uint64_t(rows) * top_k * 2u), pr = make_buf(uint64_t(rows) * E * 4u);
        const Status rs = run_frame([&](CudaStream& s) {
            Bf16GemvArgs g{};
            g.x    = x.view();
            g.w    = m.router.view();
            g.y    = lg.view();
            g.rows = rows;
            g.n    = E;
            g.k    = D;
            const Status st = K().bf16_gemv(s, g);
            if (!st.ok()) {
                return st;
            }
            const MoeRouteArgs ra{lg.view(), ids.view(), wt.view(), pr.view(), rows, E, top_k, E};
            return K().moe_route(s, ra);
        });
        const bool routing = ref_ok(rs, nm) && same(lg, sr.logits, uint64_t(rows) * E * 2u) &&
                             same(ids, sr.ids, uint64_t(rows) * top_k * 4u) && same(wt, sr.weights, uint64_t(rows) * top_k * 2u);
        check(routing && (hc || same(hc_tc, hc_ref, uint64_t(rows) * kHc * D * 2u)) && guards_ok(out_tc) &&
                  guards_ok(hc_tc) && guards_ok(sr.h) && guards_ok(sr.ye) && guards_ok(ws),
              "%s: routing bitwise == exact, hc_x untouched unless fused, canaries intact", nm.c_str());
    }
}

// =================================================================================================================
// P4: attention prefill
// =================================================================================================================
struct Attn {
    uint32_t hd = 0, H = 0, Hk = 0, pt = 0, pos0 = 0, rows = 0, budget = 0;
    bool     sparse = false;
    Buf      q, qg, kpool, vpool, ptab, sel, scnt;
};

Attn make_attn(uint32_t hd, uint32_t H, uint32_t Hk, uint32_t pt, uint32_t pos0, uint32_t rows, bool sparse,
               uint32_t budget) {
    Attn f;
    f.hd     = hd;
    f.H      = H;
    f.Hk     = Hk;
    f.pt     = pt;
    f.pos0   = pos0;
    f.rows   = rows;
    f.sparse = sparse;
    f.budget = budget;
    const uint32_t used = (pos0 + rows + pt - 1u) / pt, npages = used + 2u;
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
    std::vector<int32_t>  sel(size_t(rows) * budget, -1);
    std::vector<uint32_t> cnt(rows, 0u);
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t t  = pos0 + r;
        const uint32_t cg = (t + 1u) / 4u;
        uint32_t       ns = std::min(budget, cg);
        if (ns > 0u && g_rng.below(3u) == 0u) {
            ns = g_rng.below(ns + 1u);
        }
        if (ns == 0u && cg > 0u && t + 1u == 4u * cg) {
            ns = 1u; // keep the exact visible set non-empty (exact: NaN, fast path: 0)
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

// Args for rows [r0, r0 + n) of the fixture (positions pos0 + r0 ..), writing into `out` at the same row offset.
stator::qwen4::AttnArgs attn_args(const Attn& f, const Buf& out, uint32_t r0, uint32_t n) {
    const uint64_t qrow = uint64_t(f.H) * f.hd * 2u, grow = 2u * qrow;
    AttnArgs       a{};
    a.q             = f.q.at(r0 * qrow, uint64_t(n) * qrow);
    a.gate          = f.qg.at(r0 * grow + uint64_t(f.hd) * 2u, uint64_t(n) * grow - uint64_t(f.hd) * 2u);
    a.k_pool        = f.kpool.view();
    a.v_pool        = f.vpool.view();
    a.page_table    = f.ptab.view();
    a.sel           = f.sel.at(uint64_t(r0) * f.budget * 4u, uint64_t(n) * f.budget * 4u);
    a.sel_count     = f.scnt.at(uint64_t(r0) * 4u, uint64_t(n) * 4u);
    a.out           = out.at(r0 * qrow, uint64_t(n) * qrow);
    a.rows          = n;
    a.pos0          = f.pos0 + r0;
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

void prop_attn(uint32_t trials) {
    section("P4 prefill_qsa_attn ~ attn_ref + bitwise row-split invariance");
    static const uint32_t kHd[] = {32, 64, 128, 256};
    static const uint32_t kG[]  = {1, 2, 3, 4, 8, 20};
    static const uint32_t kHk[] = {1, 2, 4};
    static const uint32_t kPt[] = {8, 16, 64};
    for (uint32_t t = 0; t < trials; ++t) {
        const uint32_t hd = g_rng.pick(kHd), G = g_rng.pick(kG), Hk = g_rng.pick(kHk), pt = g_rng.pick(kPt);
        const uint32_t H = G * Hk, pos0 = g_rng.below(2u) == 0u ? 0u : g_rng.range(1u, 300u);
        const uint32_t rows = rand_rows(16, 80);
        const bool     sparse = g_rng.below(2u) == 0u;
        const uint32_t budget = g_rng.range(1u, 12u);
        const Attn     f = make_attn(hd, H, Hk, pt, pos0, rows, sparse, budget);
        const std::string nm = fmt("P4[%u] hd=%u H=%u Hk=%u page=%u pos0=%u rows=%u %s budget=%u", t, hd, H, Hk, pt,
                                   pos0, rows, sparse ? "sparse" : "dense", budget);
        const uint64_t ob = uint64_t(rows) * H * hd * 2u;
        Buf out_ref = make_buf(ob), out_tc = make_buf(ob), out_split = make_buf(ob);
        if (!ref_ok(run_frame([&](CudaStream& s) { return K().attn_ref(s, attn_args(f, out_ref, 0, rows)); }), nm)) {
            continue;
        }
        bool   took = false;
        Status e;
        (void)run_frame([&](CudaStream& s) {
            took = pf::prefill_qsa_attn(s, attn_args(f, out_tc, 0, rows), &e);
            return e;
        });
        if (!check(took && e.ok(), "%s: taken (%s)", nm.c_str(), e.message.c_str())) {
            continue;
        }
        tol_bf16(nm, out_tc.as<uint16_t>(), out_ref.as<uint16_t>(), size_t(rows) * H * hd);
        const uint32_t sp = g_rng.range(8u, rows - 8u);
        bool           t1 = false, t2 = false;
        Status         e1, e2;
        (void)run_frame([&](CudaStream& s) {
            t1 = pf::prefill_qsa_attn(s, attn_args(f, out_split, 0, sp), &e1);
            t2 = pf::prefill_qsa_attn(s, attn_args(f, out_split, sp, rows - sp), &e2);
            return Status::Ok();
        });
        check(t1 && t2 && e1.ok() && e2.ok() && same(out_split, out_tc, ob) && guards_ok(out_tc) &&
                  guards_ok(out_split),
              "%s: split at %u bitwise == single call; canaries intact", nm.c_str(), sp);
        if (!sparse) {
            Buf out_simt = make_buf(ob), out_simt_split = make_buf(ob);
            setenv("STATOR_NO_V10_QSA_TC", "1", 1);
            bool   ts = false, ts1 = false, ts2 = false;
            Status es, es1, es2;
            (void)run_frame([&](CudaStream& s) {
                ts = pf::prefill_qsa_attn(s, attn_args(f, out_simt, 0, rows), &es);
                return es;
            });
            if (check(ts && es.ok(), "%s [SIMT rollback]: taken (%s)", nm.c_str(), es.message.c_str())) {
                tol_bf16(nm + " [SIMT rollback]", out_simt.as<uint16_t>(), out_ref.as<uint16_t>(),
                         size_t(rows) * H * hd);
                (void)run_frame([&](CudaStream& s) {
                    ts1 = pf::prefill_qsa_attn(s, attn_args(f, out_simt_split, 0, sp), &es1);
                    ts2 = pf::prefill_qsa_attn(s, attn_args(f, out_simt_split, sp, rows - sp), &es2);
                    return Status::Ok();
                });
                check(ts1 && ts2 && es1.ok() && es2.ok() && same(out_simt_split, out_simt, ob) &&
                          guards_ok(out_simt) && guards_ok(out_simt_split),
                      "%s [SIMT rollback]: split at %u bitwise == single call; canaries intact", nm.c_str(), sp);
            }
            unsetenv("STATOR_NO_V10_QSA_TC");
        }
    }
}

// =================================================================================================================
// P5: not-taken invariants
// =================================================================================================================
void prop_not_taken(uint32_t trials) {
    section("P5 rows < 8 / disable flag => false, err OK, outputs untouched");
    static const char* kOff[] = {"1", "true", "TRUE", "True", "yes", "YES", "on", "ON"};
    static const char* kOn[]  = {"0", "", "false", "off", "no", "2"};
    for (uint32_t t = 0; t < trials; ++t) {
        const bool     by_env = g_rng.below(2u) == 0u;
        const uint32_t rows   = by_env ? g_rng.range(8u, 40u) : g_rng.range(1u, 7u);
        const char*    val    = by_env ? g_rng.pick(kOff) : g_rng.pick(kOn);
        setenv(pf::kTcDisableEnv, val, 1);
        Proj p = make_proj(rows, 64, 64, 64, true, false);
        std::memset(p.y_tc.as<uint8_t>(), 0xEE, size_t(p.y_tc.bytes));
        Attn f = make_attn(32, 2, 1, 8, g_rng.below(20u), rows, g_rng.below(2u) == 0u, 3u);
        Buf  ao = make_buf(uint64_t(rows) * 2u * 32u * 2u);
        std::memset(ao.as<uint8_t>(), 0xEE, size_t(ao.bytes));
        bool   tg = true, tv = true, ta = true;
        Status eg, ev, ea;
        (void)run_frame([&](CudaStream& s) {
            tg = pf::prefill_bf16_gemm(s, proj_args(p, p.y_tc, p.hc_tc), &eg);
            tv = pf::prefill_bf16_gemv_rows(s, proj_args(p, p.y_tc, p.hc_tc), &ev);
            ta = pf::prefill_qsa_attn(s, attn_args(f, ao, 0, rows), &ea);
            return Status::Ok();
        });
        unsetenv(pf::kTcDisableEnv);
        bool untouched = same(p.hc_tc, p.hc_ref, uint64_t(rows) * kHc * 64u * 2u);
        for (uint64_t i = 0; i < p.y_tc.bytes; ++i) {
            untouched = untouched && p.y_tc.as<uint8_t>()[i] == 0xEEu;
        }
        for (uint64_t i = 0; i < ao.bytes; ++i) {
            untouched = untouched && ao.as<uint8_t>()[i] == 0xEEu;
        }
        check(!tg && !tv && !ta && eg.ok() && ev.ok() && ea.ok() && untouched,
              "P5[%u] rows=%u env='%s' (%s): all entrypoints false, err OK, outputs untouched", t, rows, val,
              by_env ? "disable spelling" : "rows < 8");
    }
    // A non-disable spelling keeps the fast path on.
    const char* on = g_rng.pick(kOn);
    setenv(pf::kTcDisableEnv, on, 1);
    const bool enabled = pf::tc_prefill_enabled();
    unsetenv(pf::kTcDisableEnv);
    check(enabled, "P5: env='%s' keeps tc_prefill_enabled() == true", on);
}

// =================================================================================================================
// P6: qw4_moe_combine bitwise CPU insertion-sort oracle (rows 1..256, top_k 1..8, hf_bitwise 0/1, hc_fuse 0/1)
// =================================================================================================================
void prop_moe_combine(uint32_t trials) {
    section("P6 qw4_moe_combine == bitwise CPU insertion-sort oracle");
    static const uint32_t kD[]    = {64, 136, 256, 300, 512};
    static const uint32_t kEdge[] = {1, 2, 7, 8, 16, 31, 64, 128, 255, 256};
    for (uint32_t t = 0; t < trials; ++t) {
        const uint32_t rows       = (g_rng.below(2u) == 0u) ? g_rng.pick(kEdge) : g_rng.range(1u, 256u);
        const uint32_t top_k      = g_rng.range(1u, 8u);
        const uint32_t d_model    = g_rng.pick(kD);
        const bool     hf_bitwise = (t & 1u) != 0u;
        const bool     hc_fuse    = ((t >> 1) & 1u) != 0u;
        const bool     has_shared = (t % 3u) != 0u;
        const uint32_t sh_stride  = d_model + 8u * g_rng.below(2u);
        const uint32_t gt_stride  = 1u + g_rng.below(3u);
        const uint32_t out_stride = d_model + 8u * g_rng.below(2u);
        const uint32_t hc_rstride = kHc * d_model + 8u * g_rng.below(2u);
        const uint32_t inj_stride = kHc + g_rng.below(3u);

        const std::vector<uint16_t> y_h   = rand_bf16(size_t(rows) * top_k * d_model, -1.5f, 1.5f);
        const std::vector<uint16_t> sh_h  = rand_bf16(size_t(rows) * sh_stride, -1.5f, 1.5f);
        const std::vector<uint16_t> inj_h = rand_bf16(size_t(rows) * inj_stride, 0.0f, 2.0f);
        const std::vector<uint16_t> hx0   = rand_bf16(size_t(rows) * hc_rstride, -2.0f, 2.0f);

        std::vector<int32_t> ids_h(size_t(rows) * top_k);
        for (size_t i = 0; i < ids_h.size(); ++i) {
            ids_h[i] = int32_t(g_rng.below(256u));
        }
        // Choose gate BF16 inputs whose sigmoid is not near a BF16 halfway tie so CPU/GPU expf agree to 0 bits.
        std::vector<uint16_t> gate_h(size_t(rows) * gt_stride, 0u);
        for (uint32_t r = 0; r < rows; ++r) {
            uint16_t gb = f2bf(0.0f);
            for (int tries = 0; tries < 16; ++tries) {
                const uint16_t cand = f2bf(g_rng.unif(-3.0f, 3.0f));
                const float    s    = 1.0f / (1.0f + std::exp(-bf2f(cand)));
                uint32_t       sb   = 0u;
                std::memcpy(&sb, &s, 4);
                const uint32_t frac = sb & 0xFFFFu;
                if (frac < 0x7F00u || frac > 0x8100u) {
                    gb = cand;
                    break;
                }
            }
            gate_h[size_t(r) * gt_stride] = gb;
        }

        const Buf y_d    = upload(y_h);
        const Buf ids_d  = upload(ids_h);
        const Buf sh_d   = upload(sh_h);
        const Buf gate_d = upload(gate_h);
        const Buf inj_d  = upload(inj_h);
        const Buf out_d  = make_buf(uint64_t(rows) * out_stride * 2u);
        const Buf hcx_d  = upload(hx0);

        MoeCombineArgs a{};
        a.y_experts     = y_d.view();
        a.ids           = ids_d.view();
        a.shared        = sh_d.view();
        a.shared_gate   = gate_d.view();
        a.out           = out_d.view();
        a.hc_x          = hcx_d.view();
        a.hc_inj        = inj_d.view();
        a.rows          = rows;
        a.top_k         = top_k;
        a.d_model       = d_model;
        a.has_shared    = has_shared;
        a.shared_stride = sh_stride;
        a.gate_stride   = gt_stride;
        a.out_stride    = out_stride;
        a.hf_bitwise    = hf_bitwise;
        a.hc_fuse       = hc_fuse;
        a.hc_count      = kHc;
        a.hc_row_stride = hc_rstride;
        a.inj_stride    = inj_stride;

        const std::string nm = fmt("P6[%u] rows=%u top_k=%u D=%u sh=%d hf=%d hc=%d", t, rows, top_k, d_model,
                                   int(has_shared), int(hf_bitwise), int(hc_fuse));
        if (!ref_ok(run_frame([&](CudaStream& s) { return K().moe_combine(s, a); }), nm)) {
            continue;
        }

        std::vector<uint16_t> out_ref(size_t(rows) * out_stride, 0u);
        std::vector<uint16_t> hcx_ref = hx0;
        for (uint32_t r = 0; r < rows; ++r) {
            uint32_t ord[16] = {};
            int32_t  key[16] = {};
            for (uint32_t s = 0; s < top_k; ++s) {
                const int32_t e = ids_h[size_t(r) * top_k + s];
                uint32_t      j = s;
                while (j > 0u && key[j - 1u] > e) {
                    key[j] = key[j - 1u];
                    ord[j] = ord[j - 1u];
                    --j;
                }
                key[j] = e;
                ord[j] = s;
            }
            const float sig = has_shared ? rA(1.0f / (1.0f + std::exp(-bf2f(gate_h[size_t(r) * gt_stride])))) : 0.0f;
            for (uint32_t d = 0; d < d_model; ++d) {
                const float shv = has_shared ? rA(mul_rn(sig, bf2f(sh_h[size_t(r) * sh_stride + d]))) : 0.0f;
                float       acc = 0.0f;
                for (uint32_t i = 0; i < top_k; ++i) {
                    const float ye = bf2f(y_h[(size_t(r) * top_k + ord[i]) * d_model + d]);
                    acc            = hf_bitwise ? rA(acc + ye) : (acc + ye);
                }
                const uint16_t ob                   = f2bf(acc + shv);
                out_ref[size_t(r) * out_stride + d] = ob;
                if (hc_fuse) {
                    const float ov = bf2f(ob);
                    for (uint32_t st = 0; st < kHc; ++st) {
                        const size_t xi = size_t(r) * hc_rstride + size_t(st) * d_model + d;
                        const float  tv = rA(mul_rn(ov, bf2f(inj_h[size_t(r) * inj_stride + st])));
                        hcx_ref[xi]     = f2bf(bf2f(hcx_ref[xi]) + tv);
                    }
                }
            }
        }

        const bool out_ok = std::memcmp(out_d.as<uint8_t>(), out_ref.data(), out_ref.size() * 2u) == 0;
        const bool hc_ok  = std::memcmp(hcx_d.as<uint8_t>(), hcx_ref.data(), hcx_ref.size() * 2u) == 0;
        check(out_ok && hc_ok && guards_ok(out_d) && guards_ok(hcx_d),
              "%s: out bitwise=%d hc_x bitwise=%d, canaries intact", nm.c_str(), int(out_ok), int(hc_ok));
    }
}

// =================================================================================================================
// P7: qw4_gdn_chunk vs qw4_gdn_recurrent equivalence across chunk boundaries (64, 128, 192 + non-multiples)
// =================================================================================================================
void prop_gdn_chunk_vs_recurrent(uint32_t trials) {
    section("P7 qw4_gdn_chunk ~ qw4_gdn_recurrent (state <= 1e-6, chunk-split bitwise)");
    static const uint32_t kBounds[] = {64, 128, 192};
    static const uint32_t kMisc[]   = {63, 65, 127, 129, 191};
    for (uint32_t t = 0; t < trials; ++t) {
        const uint32_t tokens = (t < 3u) ? kBounds[t] : ((t & 1u) == 0u ? g_rng.pick(kBounds) : g_rng.pick(kMisc));
        const uint32_t hk     = (t == 0u) ? 4u : 2u;
        const uint32_t hv     = hk * 2u;
        const uint32_t width  = 2u * hk * QW4_GDN_DK + hv * QW4_GDN_DV;
        const uint32_t qstr   = width + 4u * g_rng.below(2u);
        const size_t   sfloats = size_t(hv) * QW4_GDN_DK * QW4_GDN_DV;

        const Buf qkv_d  = upload(rand_bf16(size_t(tokens) * qstr, -0.8f, 0.8f));
        const Buf beta_d = upload(rand_f32(size_t(tokens) * hv, 0.05f, 0.95f));
        const Buf g_d    = upload(rand_f32(size_t(tokens) * hv, -0.8f, -0.02f));
        const Buf sin_d  = upload(rand_f32(sfloats, -0.25f, 0.25f));
        const Buf work_d = make_buf(gdn_chunk_work_bytes(tokens, hv));
        const Buf so_chk = make_buf(sfloats * 4u);
        const Buf so_rec = make_buf(sfloats * 4u);
        const Buf o_chk  = make_buf(uint64_t(tokens) * hv * QW4_GDN_DV * 2u);
        const Buf o_rec  = make_buf(uint64_t(tokens) * hv * QW4_GDN_DV * 2u);

        GdnChunkArgs ca{};
        ca.qkv        = qkv_d.view();
        ca.beta       = beta_d.view();
        ca.g          = g_d.view();
        ca.work       = work_d.view();
        ca.state_in   = sin_d.view();
        ca.state_out  = so_chk.view();
        ca.out        = o_chk.view();
        ca.tokens     = tokens;
        ca.hv         = hv;
        ca.hk         = hk;
        ca.qkv_stride = qstr;

        GdnRecurrentArgs ra{};
        ra.qkv        = qkv_d.view();
        ra.beta       = beta_d.view();
        ra.g          = g_d.view();
        ra.state_in   = sin_d.view();
        ra.state_out  = so_rec.view();
        ra.out        = o_rec.view();
        ra.rows       = tokens;
        ra.hv         = hv;
        ra.hk         = hk;
        ra.qkv_stride = qstr;
        ra.write_out  = true;

        const std::string nm = fmt("P7[%u] tokens=%u hk=%u hv=%u qstr=%u", t, tokens, hk, hv, qstr);
        if (!ref_ok(run_frame([&](CudaStream& s) { return K().gdn_recurrent(s, ra); }), nm)) {
            continue;
        }
        if (!ref_ok(run_frame([&](CudaStream& s) { return K().gdn_chunk(s, ca); }), nm)) {
            continue;
        }

        double max_state_err = 0.0;
        for (size_t i = 0; i < sfloats; ++i) {
            max_state_err = std::max(max_state_err, std::fabs(double(so_chk.as<float>()[i]) - so_rec.as<float>()[i]));
        }
        check(max_state_err <= 1e-6 && guards_ok(so_chk) && guards_ok(o_chk) && guards_ok(work_d),
              "%s: state_out max_abs=%.3e (<= 1e-6), canaries intact", nm.c_str(), max_state_err);
        tol_bf16(nm + " out", o_chk.as<uint16_t>(), o_rec.as<uint16_t>(), size_t(tokens) * hv * QW4_GDN_DV);

        // Chunk-split exactness (resuming at a 64-token boundary is bitwise identical to a cold run).
        if (tokens > QW4_GDN_CHUNK) {
            const uint32_t t1    = QW4_GDN_CHUNK;
            const uint32_t t2    = tokens - t1;
            const Buf      s_mid = make_buf(sfloats * 4u);
            const Buf      so_sp = make_buf(sfloats * 4u);
            const Buf      o_sp  = make_buf(uint64_t(tokens) * hv * QW4_GDN_DV * 2u);
            const uint64_t qoff  = uint64_t(t1) * qstr * 2u;
            const uint64_t goff  = uint64_t(t1) * hv * 4u;
            const uint64_t ooff  = uint64_t(t1) * hv * QW4_GDN_DV * 2u;

            GdnChunkArgs c1 = ca;
            c1.tokens       = t1;
            c1.state_out    = s_mid.view();
            c1.out          = o_sp.at(0u, ooff);

            GdnChunkArgs c2 = ca;
            c2.qkv          = qkv_d.at(qoff, uint64_t(t2) * qstr * 2u);
            c2.beta         = beta_d.at(goff, uint64_t(t2) * hv * 4u);
            c2.g            = g_d.at(goff, uint64_t(t2) * hv * 4u);
            c2.tokens       = t2;
            c2.state_in     = s_mid.view();
            c2.state_out    = so_sp.view();
            c2.out          = o_sp.at(ooff, uint64_t(t2) * hv * QW4_GDN_DV * 2u);

            if (ref_ok(run_frame([&](CudaStream& s) {
                    const Status st = K().gdn_chunk(s, c1);
                    return st.ok() ? K().gdn_chunk(s, c2) : st;
                }), nm + " split")) {
                const bool s_same = same(so_chk, so_sp, sfloats * 4u);
                const bool o_same = same(o_chk, o_sp, uint64_t(tokens) * hv * QW4_GDN_DV * 2u);
                check(s_same && o_same, "%s: 64+%u chunk-split bitwise == cold run (state=%d out=%d)", nm.c_str(), t2,
                      int(s_same), int(o_same));
            }
        }
    }
}

// =================================================================================================================
// P8: qw4_qsa_attn_prefill_tc vs STATOR_NO_V10_QSA_TC=1 (dense causal prefill)
// =================================================================================================================
constexpr const char* kQsaTcDisableEnv = "STATOR_NO_V10_QSA_TC";

Attn make_dense_attn(uint32_t hd, uint32_t H, uint32_t Hk, uint32_t pt, uint32_t pos0, uint32_t rows) {
    Attn f;
    f.hd     = hd;
    f.H      = H;
    f.Hk     = Hk;
    f.pt     = pt;
    f.pos0   = pos0;
    f.rows   = rows;
    f.sparse = false;
    f.budget = 1u;
    const uint32_t used = (pos0 + rows + pt - 1u) / pt, npages = used + 2u;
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
    f.sel   = make_buf(uint64_t(rows) * 4u);
    f.scnt  = make_buf(uint64_t(rows) * 4u);
    return f;
}

Qw4AttnParams qsa_attn_params(const AttnArgs& a) {
    Qw4AttnParams p{};
    p.rows          = a.rows;
    p.pos0          = a.pos0;
    p.heads         = a.heads;
    p.hk            = a.hk;
    p.head_dim      = a.head_dim;
    p.page_tokens   = a.page_tokens;
    p.q_row_stride  = a.q_row_stride;
    p.q_head_stride = a.q_head_stride;
    p.g_row_stride  = a.g_row_stride;
    p.g_head_stride = a.g_head_stride;
    p.o_row_stride  = a.o_row_stride;
    p.o_head_stride = a.o_head_stride;
    p.sparse        = a.sparse ? 1u : 0u;
    p.sel_stride    = a.sel_stride;
    p.scale         = a.scale > 0.0f ? a.scale : (1.0f / std::sqrt(static_cast<float>(a.head_dim)));
    return p;
}

Status run_qsa_prefill_direct(CudaStream& s, const AttnArgs& a) {
    const Qw4AttnParams p = qsa_attn_params(a);
    return pf::detail::launch_qsa_attn_prefill(
        s.raw_stream(), p, a.q.dev_ptr<const uint16_t>(), a.gate.dev_ptr<const uint16_t>(),
        a.k_pool.dev_ptr<const uint16_t>(), a.v_pool.dev_ptr<const uint16_t>(), a.page_table.dev_ptr<const int32_t>(),
        a.sparse ? a.sel.dev_ptr<const int32_t>() : nullptr,
        a.sparse ? a.sel_count.dev_ptr<const uint32_t>() : nullptr, a.out.dev_ptr<uint16_t>());
}

void prop_qsa_tc(uint32_t extra_trials) {
    section("P8 qw4_qsa_attn_prefill_tc vs STATOR_NO_V10_QSA_TC=1");
    static const uint32_t kRows[] = {1u, 3u, 17u, 64u, 128u, 513u, 1024u, 2048u};
    static const uint32_t kPos0[] = {0u, 19u, 256u};
    static const uint32_t kHd[]   = {96u, 128u, 160u, 256u};
    static const uint32_t kG[]    = {1u, 3u, 4u, 8u, 20u};
    static const uint32_t kHk[]   = {1u, 2u, 4u};
    static const uint32_t kPt[]   = {8u, 16u, 32u, 64u};

    // Live env re-read check: toggle STATOR_NO_V10_QSA_TC without restart and verify kernel switch + determinism.
    {
        const Attn     f  = make_dense_attn(256u, 16u, 2u, 32u, 19u, 17u);
        const uint64_t ob = uint64_t(f.rows) * f.H * f.hd * 2u;
        Buf tc1 = make_buf(ob), tc2 = make_buf(ob), simt1 = make_buf(ob), simt2 = make_buf(ob);
        std::memset(tc1.as<uint8_t>(), 0xEE, size_t(ob));
        std::memset(tc2.as<uint8_t>(), 0xEE, size_t(ob));
        std::memset(simt1.as<uint8_t>(), 0xEE, size_t(ob));
        std::memset(simt2.as<uint8_t>(), 0xEE, size_t(ob));
        unsetenv(kQsaTcDisableEnv);
        const Status st_tc1 =
            run_frame([&](CudaStream& s) { return run_qsa_prefill_direct(s, attn_args(f, tc1, 0u, f.rows)); });
        setenv(kQsaTcDisableEnv, "1", 1);
        const Status st_s1 =
            run_frame([&](CudaStream& s) { return run_qsa_prefill_direct(s, attn_args(f, simt1, 0u, f.rows)); });
        setenv(kQsaTcDisableEnv, "0", 1);
        const Status st_tc2 =
            run_frame([&](CudaStream& s) { return run_qsa_prefill_direct(s, attn_args(f, tc2, 0u, f.rows)); });
        setenv(kQsaTcDisableEnv, "true", 1);
        const Status st_s2 =
            run_frame([&](CudaStream& s) { return run_qsa_prefill_direct(s, attn_args(f, simt2, 0u, f.rows)); });
        unsetenv(kQsaTcDisableEnv);
        check(st_tc1.ok() && st_tc2.ok() && st_s1.ok() && st_s2.ok() && same(tc1, tc2, ob) &&
                  same(simt1, simt2, ob) && !same(tc1, simt1, ob) && guards_ok(tc1) && guards_ok(simt1),
              "P8 env live re-read: toggling STATOR_NO_V10_QSA_TC switches TC/SIMT deterministically, canaries intact");
    }

    uint32_t       diff_count = 0u;
    const uint32_t total      = uint32_t(sizeof(kRows) / sizeof(kRows[0])) + extra_trials;
    for (uint32_t t = 0u; t < total; ++t) {
        const uint32_t rows = (t < 8u) ? kRows[t] : g_rng.pick(kRows);
        const uint32_t pos0 = (t < 8u) ? kPos0[t % 3u] : g_rng.pick(kPos0);
        const uint32_t hd   = (t < 8u) ? ((t & 1u) != 0u ? 256u : 128u) : g_rng.pick(kHd);
        const uint32_t G    = (t < 8u) ? kG[t % 5u] : g_rng.pick(kG);
        const uint32_t Hk   = (G == 20u) ? 1u : g_rng.pick(kHk);
        const uint32_t H    = G * Hk;
        const uint32_t pt   = g_rng.pick(kPt);

        const Attn        f  = make_dense_attn(hd, H, Hk, pt, pos0, rows);
        const uint64_t    ob = uint64_t(rows) * H * hd * 2u;
        const std::string nm = fmt("P8[%u] rows=%u pos0=%u hd=%u H=%u Hk=%u page=%u", t, rows, pos0, hd, H, Hk, pt);

        Buf out_simt = make_buf(ob);
        Buf out_tc   = make_buf(ob);
        std::memset(out_simt.as<uint8_t>(), 0xEE, size_t(ob));
        std::memset(out_tc.as<uint8_t>(), 0xEE, size_t(ob));

        setenv(kQsaTcDisableEnv, "1", 1);
        const Status st_simt = run_frame([&](CudaStream& s) {
            if (rows >= pf::kTcMinRows) {
                Status     e;
                const bool took = pf::prefill_qsa_attn(s, attn_args(f, out_simt, 0u, rows), &e);
                return took ? e : Status::Err(stator::ErrorCode::InvalidArgument, "prefill_qsa_attn not taken");
            }
            return run_qsa_prefill_direct(s, attn_args(f, out_simt, 0u, rows));
        });
        unsetenv(kQsaTcDisableEnv);
        if (!check(st_simt.ok(), "%s: STATOR_NO_V10_QSA_TC=1 SIMT ok (%s)", nm.c_str(), st_simt.message.c_str())) {
            continue;
        }

        const Status st_tc = run_frame([&](CudaStream& s) {
            if (rows >= pf::kTcMinRows) {
                Status     e;
                const bool took = pf::prefill_qsa_attn(s, attn_args(f, out_tc, 0u, rows), &e);
                return took ? e : Status::Err(stator::ErrorCode::InvalidArgument, "prefill_qsa_attn not taken");
            }
            return run_qsa_prefill_direct(s, attn_args(f, out_tc, 0u, rows));
        });
        if (!check(st_tc.ok(), "%s: TC ok (%s)", nm.c_str(), st_tc.message.c_str())) {
            continue;
        }

        if (!same(out_tc, out_simt, ob)) {
            ++diff_count;
        }
        tol_qsa_tc(nm, out_tc.as<uint16_t>(), out_simt.as<uint16_t>(), size_t(rows) * H * hd);
        check(guards_ok(out_tc) && guards_ok(out_simt), "%s: canaries intact", nm.c_str());

        if (rows >= 17u) {
            Buf            out_split = make_buf(ob);
            std::memset(out_split.as<uint8_t>(), 0xEE, size_t(ob));
            const uint32_t sp        = g_rng.range(8u, rows - 8u);
            const Status   st_sp     = run_frame([&](CudaStream& s) {
                Status     e1, e2;
                const bool t1 = pf::prefill_qsa_attn(s, attn_args(f, out_split, 0u, sp), &e1);
                if (!t1 || !e1.ok()) {
                    return e1.ok() ? Status::Err(stator::ErrorCode::InvalidArgument, "split1 not taken") : e1;
                }
                const bool t2 = pf::prefill_qsa_attn(s, attn_args(f, out_split, sp, rows - sp), &e2);
                return (t2 && e2.ok())
                           ? Status::Ok()
                           : (e2.ok() ? Status::Err(stator::ErrorCode::InvalidArgument, "split2 not taken") : e2);
            });
            check(st_sp.ok() && same(out_split, out_tc, ob) && guards_ok(out_split),
                  "%s: split at %u bitwise == single call; canaries intact", nm.c_str(), sp);
        }
    }
    check(diff_count > 0u, "P8 dispatch proof: TC and STATOR_NO_V10_QSA_TC=1 differed bitwise in %u/%u trials",
          diff_count, total);
}

// =================================================================================================================
// P9: sparse qw4_qsa_attn_prefill_tc vs STATOR_NO_V11_QSA_SPARSE_TC=1
// =================================================================================================================
constexpr const char* kQsaSparseTcDisableEnv = "STATOR_NO_V11_QSA_SPARSE_TC";

Attn make_sparse_tc_attn(uint32_t hd, uint32_t H, uint32_t Hk, uint32_t pt, uint32_t pos0, uint32_t rows,
                         uint32_t budget, bool allow_empty_and_dirty) {
    Attn f;
    f.hd     = hd;
    f.H      = H;
    f.Hk     = Hk;
    f.pt     = pt;
    f.pos0   = pos0;
    f.rows   = rows;
    f.sparse = true;
    f.budget = budget;
    const uint32_t used = (pos0 + rows + pt - 1u) / pt, npages = used + 2u;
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
    std::vector<int32_t>  sel(size_t(rows) * budget, -1);
    std::vector<uint32_t> cnt(rows, 0u);
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t t  = pos0 + r;
        const uint32_t cg = (t + 1u) / 4u;
        uint32_t       ns = budget;
        if (allow_empty_and_dirty && r == 0u && cg > 0u && (t + 1u) == 4u * cg) {
            cnt[r] = 0u; // forces n_keys == 0u
            continue;
        }
        if (allow_empty_and_dirty && g_rng.below(5u) == 0u) {
            cnt[r] = budget + g_rng.range(1u, 8u); // tests sel_count > sel_stride clamping
            ns     = budget;
        } else {
            if (ns > 1u && g_rng.below(4u) == 0u) {
                ns = g_rng.range(1u, ns);
            }
            cnt[r] = ns;
        }
        for (uint32_t i = 0; i < ns; ++i) {
            const uint32_t kind = allow_empty_and_dirty ? g_rng.below(8u) : 0u;
            if (kind == 1u) {
                sel[size_t(r) * budget + i] = -int32_t(g_rng.range(1u, 7u)); // negative out-of-range
            } else if (kind == 2u) {
                sel[size_t(r) * budget + i] = int32_t(cg + g_rng.below(16u)); // >= cg out-of-range
            } else if (kind == 3u && i > 0u) {
                sel[size_t(r) * budget + i] = sel[size_t(r) * budget + (i - 1u)]; // duplicate
            } else if (cg > 0u) {
                sel[size_t(r) * budget + i] = int32_t(g_rng.below(cg));
            } else {
                sel[size_t(r) * budget + i] = -1;
            }
        }
    }
    f.sel  = upload(sel);
    f.scnt = upload(cnt);
    return f;
}

void prop_qsa_sparse_tc(uint32_t extra_trials) {
    section("P9 sparse qw4_qsa_attn_prefill_tc vs STATOR_NO_V11_QSA_SPARSE_TC=1");
    static const uint32_t kRows[]   = {1u, 3u, 8u, 17u, 64u, 128u};
    static const uint32_t kPos0[]   = {3u, 19u, 128u, 256u};
    static const uint32_t kHd[]     = {96u, 128u, 160u, 256u};
    static const uint32_t kG[]      = {1u, 3u, 4u, 8u, 16u, 20u};
    static const uint32_t kHk[]     = {1u, 2u, 4u};
    static const uint32_t kPt[]     = {8u, 16u, 32u, 64u};
    static const uint32_t kBudget[] = {4u, 12u, 15u, 17u, 32u, 48u};

    // 1. Live env re-read check: toggle STATOR_NO_V11_QSA_SPARSE_TC without restart.
    {
        const Attn     f  = make_sparse_tc_attn(128u, 16u, 2u, 32u, 256u, 17u, 24u, false);
        const uint64_t ob = uint64_t(f.rows) * f.H * f.hd * 2u;
        Buf tc1 = make_buf(ob), tc2 = make_buf(ob), simt1 = make_buf(ob), simt2 = make_buf(ob);
        std::memset(tc1.as<uint8_t>(), 0xEE, size_t(ob));
        std::memset(tc2.as<uint8_t>(), 0xEE, size_t(ob));
        std::memset(simt1.as<uint8_t>(), 0xEE, size_t(ob));
        std::memset(simt2.as<uint8_t>(), 0xEE, size_t(ob));
        unsetenv(kQsaSparseTcDisableEnv);
        const Status st_tc1 =
            run_frame([&](CudaStream& s) { return run_qsa_prefill_direct(s, attn_args(f, tc1, 0u, f.rows)); });
        setenv(kQsaSparseTcDisableEnv, "1", 1);
        const Status st_s1 =
            run_frame([&](CudaStream& s) { return run_qsa_prefill_direct(s, attn_args(f, simt1, 0u, f.rows)); });
        setenv(kQsaSparseTcDisableEnv, "0", 1);
        const Status st_tc2 =
            run_frame([&](CudaStream& s) { return run_qsa_prefill_direct(s, attn_args(f, tc2, 0u, f.rows)); });
        setenv(kQsaSparseTcDisableEnv, "true", 1);
        const Status st_s2 =
            run_frame([&](CudaStream& s) { return run_qsa_prefill_direct(s, attn_args(f, simt2, 0u, f.rows)); });
        unsetenv(kQsaSparseTcDisableEnv);
        check(st_tc1.ok() && st_tc2.ok() && st_s1.ok() && st_s2.ok() && same(tc1, tc2, ob) &&
                  same(simt1, simt2, ob) && !same(tc1, simt1, ob) && guards_ok(tc1) && guards_ok(simt1),
              "P9 env live re-read: toggling STATOR_NO_V11_QSA_SPARSE_TC switches TC/SIMT deterministically, canaries intact");
    }

    // 2. Explicit edge case: n_keys == 0 (pos0=3, sel_count[0]=0), all-masked sel, and sel_count > sel_stride clamping.
    {
        const Attn     f  = make_sparse_tc_attn(128u, 16u, 2u, 16u, 3u, 8u, 8u, true);
        const uint64_t ob = uint64_t(f.rows) * f.H * f.hd * 2u;
        Buf out_simt = make_buf(ob), out_tc = make_buf(ob);
        std::memset(out_simt.as<uint8_t>(), 0xEE, size_t(ob));
        std::memset(out_tc.as<uint8_t>(), 0xEE, size_t(ob));

        setenv(kQsaSparseTcDisableEnv, "1", 1);
        const Status st_simt =
            run_frame([&](CudaStream& s) { return run_qsa_prefill_direct(s, attn_args(f, out_simt, 0u, f.rows)); });
        unsetenv(kQsaSparseTcDisableEnv);
        const Status st_tc =
            run_frame([&](CudaStream& s) { return run_qsa_prefill_direct(s, attn_args(f, out_tc, 0u, f.rows)); });

        bool row0_zero = true;
        for (size_t i = 0; i < size_t(f.H) * f.hd; ++i) {
            row0_zero = row0_zero && (out_tc.as<uint16_t>()[i] == 0u) && (out_simt.as<uint16_t>()[i] == 0u);
        }
        check(st_simt.ok() && st_tc.ok() && row0_zero && guards_ok(out_tc) && guards_ok(out_simt),
              "P9 n_keys==0 edge case: row 0 zeroes output cleanly (never NaN, overwrote 0xEE), canaries intact");
        tol_qsa_tc("P9 edge clamping/masking", out_tc.as<uint16_t>(), out_simt.as<uint16_t>(),
                   size_t(f.rows) * f.H * f.hd);
    }

    // 3. Randomized sparse TC vs SIMT trials across partial (<64), multi-tile (>64), hd={96,128,160,256}, GQA.
    uint32_t       diff_count = 0u;
    const uint32_t total      = 8u + extra_trials;
    for (uint32_t t = 0u; t < total; ++t) {
        const uint32_t rows   = (t < 6u) ? kRows[t] : g_rng.pick(kRows);
        const uint32_t pos0   = (t < 4u) ? kPos0[t] : g_rng.pick(kPos0);
        const uint32_t hd     = (t < 4u) ? kHd[t] : g_rng.pick(kHd);
        const uint32_t G      = (t < 6u) ? kG[t] : g_rng.pick(kG);
        const uint32_t Hk     = (G == 20u) ? 1u : g_rng.pick(kHk);
        const uint32_t H      = G * Hk;
        const uint32_t pt     = g_rng.pick(kPt);
        const uint32_t budget = (t < 6u) ? kBudget[t] : g_rng.pick(kBudget);

        const Attn        f  = make_sparse_tc_attn(hd, H, Hk, pt, pos0, rows, budget, true);
        const uint64_t    ob = uint64_t(rows) * H * hd * 2u;
        const std::string nm = fmt("P9[%u] rows=%u pos0=%u hd=%u H=%u Hk=%u page=%u budget=%u", t, rows, pos0, hd, H,
                                   Hk, pt, budget);

        Buf out_simt = make_buf(ob), out_tc = make_buf(ob);
        std::memset(out_simt.as<uint8_t>(), 0xEE, size_t(ob));
        std::memset(out_tc.as<uint8_t>(), 0xEE, size_t(ob));

        setenv(kQsaSparseTcDisableEnv, "1", 1);
        const Status st_simt = run_frame([&](CudaStream& s) {
            if (rows >= pf::kTcMinRows) {
                Status     e;
                const bool took = pf::prefill_qsa_attn(s, attn_args(f, out_simt, 0u, rows), &e);
                return took ? e : Status::Err(stator::ErrorCode::InvalidArgument, "prefill_qsa_attn not taken");
            }
            return run_qsa_prefill_direct(s, attn_args(f, out_simt, 0u, rows));
        });
        unsetenv(kQsaSparseTcDisableEnv);
        if (!check(st_simt.ok(), "%s: STATOR_NO_V11_QSA_SPARSE_TC=1 SIMT ok (%s)", nm.c_str(),
                   st_simt.message.c_str())) {
            continue;
        }

        const Status st_tc = run_frame([&](CudaStream& s) {
            if (rows >= pf::kTcMinRows) {
                Status     e;
                const bool took = pf::prefill_qsa_attn(s, attn_args(f, out_tc, 0u, rows), &e);
                return took ? e : Status::Err(stator::ErrorCode::InvalidArgument, "prefill_qsa_attn not taken");
            }
            return run_qsa_prefill_direct(s, attn_args(f, out_tc, 0u, rows));
        });
        if (!check(st_tc.ok(), "%s: sparse TC ok (%s)", nm.c_str(), st_tc.message.c_str())) {
            continue;
        }

        if (!same(out_tc, out_simt, ob)) {
            ++diff_count;
        }
        tol_qsa_tc(nm, out_tc.as<uint16_t>(), out_simt.as<uint16_t>(), size_t(rows) * H * hd);
        check(guards_ok(out_tc) && guards_ok(out_simt), "%s: canaries intact", nm.c_str());

        if (rows >= 17u) {
            Buf            out_split = make_buf(ob);
            std::memset(out_split.as<uint8_t>(), 0xEE, size_t(ob));
            const uint32_t sp    = g_rng.range(8u, rows - 8u);
            const Status   st_sp = run_frame([&](CudaStream& s) {
                Status     e1, e2;
                const bool t1 = pf::prefill_qsa_attn(s, attn_args(f, out_split, 0u, sp), &e1);
                if (!t1 || !e1.ok()) {
                    return e1.ok() ? Status::Err(stator::ErrorCode::InvalidArgument, "split1 not taken") : e1;
                }
                const bool t2 = pf::prefill_qsa_attn(s, attn_args(f, out_split, sp, rows - sp), &e2);
                return (t2 && e2.ok())
                           ? Status::Ok()
                           : (e2.ok() ? Status::Err(stator::ErrorCode::InvalidArgument, "split2 not taken") : e2);
            });
            check(st_sp.ok() && same(out_split, out_tc, ob) && guards_ok(out_split),
                  "%s: split at %u bitwise == single call; canaries intact", nm.c_str(), sp);
        }
    }
    check(diff_count > 0u, "P9 dispatch proof: sparse TC and STATOR_NO_V11_QSA_SPARSE_TC=1 differed bitwise in %u/%u trials",
          diff_count, total);
}

// =================================================================================================================
// P11: v0.12 memory-bound prefill & batch decode vectorization
// =================================================================================================================
constexpr const char* kMoeCombineVecDisableEnv = "STATOR_NO_V12_MOE_COMBINE_VEC";
constexpr const char* kNormHcVecDisableEnv     = "STATOR_NO_V12_NORM_HC_VEC";
constexpr const char* kFp8QuantRegDisableEnv   = "STATOR_NO_V13_FP8_QUANT_REG";
constexpr const char* kFp8EpiVec4DisableEnv    = "STATOR_NO_V13_FP8_EPI_VEC4";
constexpr const char* kQsaAsyncDisableEnv      = "STATOR_NO_V13_QSA_ASYNC";
constexpr const char* kFp8RawBf16DisableEnv    = "STATOR_NO_V14_FP8_RAW_BF16";

void prop_v12_mem_vec() {
    // 1. qw4_moe_combine_vec8 vs STATOR_NO_V12_MOE_COMBINE_VEC=1 (0-bit identical across rows, hf_bitwise, hc_fuse).
    {
        section("P11b qw4_moe_combine_vec8 == STATOR_NO_V12_MOE_COMBINE_VEC=1 (0-bit)");
        struct CombineCase {
            uint32_t rows, top_k, d_model, out_off;
            bool     has_shared, hf_bitwise, hc_fuse;
        };
        const CombineCase cases[] = {
            {1u, 8u, 2048u, 0u, true, true, true},     // rows < 8 -> scalar
            {7u, 4u, 256u, 0u, true, false, true},     // rows < 8 -> scalar
            {8u, 8u, 256u, 0u, true, false, false},    // rows == 8 vec8
            {9u, 8u, 512u, 0u, true, true, false},     // hf_bitwise = 1
            {33u, 8u, 2048u, 0u, true, false, true},   // hf_bitwise = 0, hc_fuse = 1
            {64u, 8u, 2048u, 0u, true, true, true},    // hf_bitwise = 1, hc_fuse = 1
            {17u, 1u, 128u, 0u, false, false, true},   // has_shared = 0
            {16u, 4u, 132u, 0u, true, true, true},     // non-mult-8 fallback
            {16u, 4u, 128u, 2u, true, false, true},    // 2B-misaligned out fallback
        };
        for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
            const CombineCase& c          = cases[ci];
            const uint32_t     mult8_pad  = ((c.d_model & 7u) == 0u) ? 8u : 2u;
            const uint32_t     sh_stride  = c.d_model + mult8_pad;
            const uint32_t     out_stride = c.d_model + mult8_pad;
            const uint32_t     hc_rstride = kHc * c.d_model + mult8_pad;
            const uint32_t     gt_stride  = 2u;
            const uint32_t     inj_stride = kHc + 1u;

            std::vector<int32_t> ids_h(size_t(c.rows) * c.top_k);
            for (size_t i = 0; i < ids_h.size(); ++i) {
                ids_h[i] = int32_t(g_rng.below(256u));
            }
            const std::vector<uint16_t> hx0  = rand_bf16(size_t(c.rows) * hc_rstride, -2.0f, 2.0f);
            const Buf                   yd   = upload(rand_bf16(size_t(c.rows) * c.top_k * c.d_model, -1.5f, 1.5f));
            const Buf                   idsd = upload(ids_h);
            const Buf                   shd  = upload(rand_bf16(size_t(c.rows) * sh_stride, -1.5f, 1.5f));
            const Buf                   gtd  = upload(rand_bf16(size_t(c.rows) * gt_stride, -3.0f, 3.0f));
            const Buf                   injd = upload(rand_bf16(size_t(c.rows) * inj_stride, 0.0f, 2.0f));
            const uint64_t              ob   = uint64_t(c.rows) * out_stride * 2u;
            const uint64_t              hb   = uint64_t(c.rows) * hc_rstride * 2u;
            Buf                         o_vec = make_buf(ob + c.out_off), o_ref = make_buf(ob + c.out_off);
            Buf                         h_vec = upload(hx0), h_ref = upload(hx0);

            auto run_comb = [&](Buf& od, Buf& hd, const char* env_val) -> Status {
                if (env_val != nullptr) {
                    setenv(kMoeCombineVecDisableEnv, env_val, 1);
                } else {
                    unsetenv(kMoeCombineVecDisableEnv);
                }
                MoeCombineArgs a{};
                a.y_experts     = yd.view();
                a.ids           = idsd.view();
                a.shared        = shd.view();
                a.shared_gate   = gtd.view();
                a.out           = od.at(c.out_off, ob);
                a.hc_x          = hd.view();
                a.hc_inj        = injd.view();
                a.rows          = c.rows;
                a.top_k         = c.top_k;
                a.d_model       = c.d_model;
                a.has_shared    = c.has_shared;
                a.shared_stride = sh_stride;
                a.gate_stride   = gt_stride;
                a.out_stride    = out_stride;
                a.hf_bitwise    = c.hf_bitwise;
                a.hc_fuse       = c.hc_fuse;
                a.hc_count      = kHc;
                a.hc_row_stride = hc_rstride;
                a.inj_stride    = inj_stride;
                const Status st = run_frame([&](CudaStream& s) { return K().moe_combine(s, a); });
                unsetenv(kMoeCombineVecDisableEnv);
                return st;
            };

            const Status st_vec = run_comb(o_vec, h_vec, nullptr);
            const Status st_ref = run_comb(o_ref, h_ref, "1");
            const bool   o_ok   = std::memcmp(o_vec.as<uint8_t>() + c.out_off, o_ref.as<uint8_t>() + c.out_off, size_t(ob)) == 0;
            const bool   h_ok   = same(h_vec, h_ref, hb);
            check(st_vec.ok() && st_ref.ok() && o_ok && h_ok && guards_ok(o_vec) && guards_ok(o_ref) &&
                      guards_ok(h_vec) && guards_ok(h_ref),
                  "P11b[%zu] rows=%u top_k=%u D=%u sh=%d hf=%d hc=%d off=%u: 0-bit == rollback, canaries intact", ci,
                  c.rows, c.top_k, c.d_model, int(c.has_shared), int(c.hf_bitwise), int(c.hc_fuse), c.out_off);
        }
    }

    // 3. qw4_hc_mix_vec8 vs STATOR_NO_V12_NORM_HC_VEC=1 (0-bit identical).
    {
        section("P11c qw4_hc_mix_vec8 == STATOR_NO_V12_NORM_HC_VEC=1 (0-bit)");
        struct HcMixCase {
            uint32_t rows, d_model, hc, u_off;
        };
        const HcMixCase cases[] = {
            {1u, 2048u, 4u, 0u},
            {8u, 2048u, 4u, 0u},
            {33u, 2048u, 4u, 0u},
            {16u, 256u, 3u, 0u},    // non-power-of-2 hc_count division
            {16u, 128u, 8u, 0u},    // hc_count = 8
            {16u, 132u, 4u, 0u},    // non-mult-8 fallback
            {16u, 128u, 4u, 2u},    // 2B-misaligned u fallback
        };
        for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
            const HcMixCase& c     = cases[ci];
            const uint32_t   rank  = 64u;
            const uint32_t   W     = c.hc * c.d_model;
            const uint64_t   wb    = uint64_t(c.rows) * W * 2u;
            const uint64_t   ob    = uint64_t(c.rows) * c.d_model * 2u;
            const Buf        nrm   = upload(rand_bf16(size_t(c.rows) * W, -2.0f, 2.0f));
            const Buf        u_buf = upload(rand_bf16(size_t(c.rows) * W + c.u_off, -3.0f, 3.0f));
            const Buf        ad    = make_buf(uint64_t(c.rows) * rank * 2u);
            const Buf        dd    = make_buf(uint64_t(c.rows) * rank * 2u);
            Buf              x_vec = make_buf(ob);
            Buf              x_ref = make_buf(ob);

            auto run_mix = [&](Buf& xout, const char* env_val) -> Status {
                if (env_val != nullptr) {
                    setenv(kNormHcVecDisableEnv, env_val, 1);
                } else {
                    unsetenv(kNormHcVecDisableEnv);
                }
                HcReadArgs a{};
                a.x_in     = xout.view();
                a.normed   = nrm.view();
                a.a        = ad.view();
                a.d        = dd.view();
                a.u        = u_buf.at(c.u_off, wb);
                a.rows     = c.rows;
                a.d_model  = c.d_model;
                a.hc_count = c.hc;
                a.rank     = rank;
                a.has_inj  = false;
                const Status st = run_frame([&](CudaStream& s) { return K().hc_mix(s, a); });
                unsetenv(kNormHcVecDisableEnv);
                return st;
            };

            const Status st_vec = run_mix(x_vec, nullptr);
            const Status st_ref = run_mix(x_ref, "1");
            check(st_vec.ok() && st_ref.ok() && same(x_vec, x_ref, ob) && guards_ok(x_vec) && guards_ok(x_ref),
                  "P11c[%zu] rows=%u D=%u hc=%u u_off=%u: 0-bit == rollback, canaries intact", ci, c.rows, c.d_model,
                  c.hc, c.u_off);
        }
    }

    // 4. qw4_rmsnorm_vec2048<1, 2, 4, true> (streaming __ldcs/__stcs at rows >= 32) vs STATOR_NO_V12_NORM_HC_VEC=1.
    //    Must remain 100% 0-bit identical to rollback & scalar across all row counts and alignments.
    {
        section("P11d qw4_rmsnorm_vec2048 streaming == STATOR_NO_V12_NORM_HC_VEC=1 (0-bit)");
        struct NormCase {
            uint32_t rows, n_seg, seg_len, x_off;
            bool     add_one, per_seg_w;
        };
        const NormCase cases[] = {
            {1u, 4u, 2048u, 0u, true, false},     // rows < 32
            {16u, 2u, 4096u, 0u, false, true},    // rows == 16
            {31u, 1u, 8192u, 0u, true, false},    // rows == 31
            {32u, 4u, 2048u, 0u, true, false},    // kChunks = 1 streaming
            {64u, 2u, 4096u, 0u, false, true},    // kChunks = 2 streaming
            {48u, 1u, 8192u, 0u, true, false},    // kChunks = 4 streaming
            {33u, 1u, 2048u, 2u, true, false},    // unaligned rows >= 32 -> scalar fallback
        };
        for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
            const NormCase& c      = cases[ci];
            const uint32_t  xss    = c.seg_len;
            const uint32_t  yss    = c.seg_len;
            const uint32_t  xrs    = c.n_seg * xss + 8u;
            const uint32_t  yrs    = c.n_seg * yss + 8u;
            const uint32_t  w_len  = c.per_seg_w ? (c.n_seg * c.seg_len) : c.seg_len;
            const uint64_t  x_bytes = (uint64_t(c.rows - 1u) * xrs + uint64_t(c.n_seg) * xss) * 2u;
            const uint64_t  y_bytes = (uint64_t(c.rows - 1u) * yrs + uint64_t(c.n_seg) * yss) * 2u;

            std::vector<uint16_t> xh = rand_bf16(size_t(x_bytes / 2u) + c.x_off, -3.0f, 3.0f);
            // Include varied row magnitudes (zero row, small row, large row) for numeric robustness.
            for (uint32_t r = 0; r < c.rows; ++r) {
                const float sc = (r % 5u == 1u) ? 0.0f : (r % 5u == 2u) ? 1e-3f : (r % 5u == 3u) ? 25.0f : 1.0f;
                const size_t base = size_t(c.x_off / 2u) + size_t(r) * xrs;
                for (uint32_t k = 0; k < c.n_seg * c.seg_len; ++k) {
                    xh[base + k] = f2bf(bf2f(xh[base + k]) * sc);
                }
            }
            const Buf xd = upload(xh);
            const Buf wd = upload(rand_bf16(w_len, -0.5f, 0.5f));
            Buf       yf = make_buf(y_bytes);
            Buf       yr = make_buf(y_bytes);

            auto run_norm = [&](Buf& yout, const char* env_val) -> Status {
                if (env_val != nullptr) {
                    setenv(kNormHcVecDisableEnv, env_val, 1);
                } else {
                    unsetenv(kNormHcVecDisableEnv);
                }
                RmsNormArgs a{};
                a.x            = xd.at(c.x_off, x_bytes);
                a.w            = wd.view();
                a.y            = yout.view();
                a.rows         = c.rows;
                a.n_seg        = c.n_seg;
                a.seg_len      = c.seg_len;
                a.x_row_stride = xrs;
                a.x_seg_stride = xss;
                a.y_row_stride = yrs;
                a.y_seg_stride = yss;
                a.w_len        = w_len;
                a.add_one      = c.add_one;
                a.eps          = kRmsEps;
                const Status st = run_frame([&](CudaStream& s) { return K().rmsnorm(s, a); });
                unsetenv(kNormHcVecDisableEnv);
                return st;
            };

            const Status st_fast = run_norm(yf, nullptr);
            const Status st_ref  = run_norm(yr, "1");
            size_t       nonfin  = 0;
            for (uint32_t r = 0; r < c.rows; ++r) {
                for (uint32_t s = 0; s < c.n_seg; ++s) {
                    const size_t base = size_t(r) * yrs + size_t(s) * yss;
                    for (uint32_t e = 0; e < c.seg_len; ++e) {
                        if (!std::isfinite(bf2f(yf.as<uint16_t>()[base + e]))) {
                            ++nonfin;
                        }
                    }
                }
            }
            check(st_fast.ok() && st_ref.ok() && nonfin == 0 && same(yf, yr, y_bytes) && guards_ok(yf) &&
                      guards_ok(yr),
                  "P11d[%zu] rows=%u n_seg=%u L=%u x_off=%u: 0-bit == rollback, nonfinite=%zu, canaries intact", ci,
                  c.rows, c.n_seg, c.seg_len, c.x_off, nonfin);
        }
    }
}

// =================================================================================================================
// P12: v0.13.0 FP8 quant reg cache, FP8 epilogue vec4, QSA cp.async prefill, and LOCAL: 0
// =================================================================================================================
void prop_v13_fp8_qsa() {
    // 1. P12a: qw4_bf16_to_fp8_row_reg vs STATOR_NO_V13_FP8_QUANT_REG=1 (0-bit identical).
    {
        section("P12a qw4_bf16_to_fp8_row_reg == STATOR_NO_V13_FP8_QUANT_REG=1 (0-bit)");
        {
            const uint32_t rows = 17u, k = 2048u;
            const Buf      xb = upload(rand_bf16(size_t(rows) * k, -3.0f, 3.0f));
            Buf f1 = make_buf(size_t(rows) * k), f2 = make_buf(size_t(rows) * k);
            Buf r1 = make_buf(size_t(rows) * k), r2 = make_buf(size_t(rows) * k);
            Buf s1 = make_buf(size_t(rows) * 4u), s2 = make_buf(size_t(rows) * 4u);
            Buf sr1 = make_buf(size_t(rows) * 4u), sr2 = make_buf(size_t(rows) * 4u);
            unsetenv(kFp8QuantRegDisableEnv);
            const Status e1 = run_frame([&](CudaStream& s) {
                return f8r::quantize_bf16_to_fp8_row(s, xb.view(), f1.view(), s1.view(), rows, k);
            });
            setenv(kFp8QuantRegDisableEnv, "1", 1);
            const Status er1 = run_frame([&](CudaStream& s) {
                return f8r::quantize_bf16_to_fp8_row(s, xb.view(), r1.view(), sr1.view(), rows, k);
            });
            setenv(kFp8QuantRegDisableEnv, "0", 1);
            const Status e2 = run_frame([&](CudaStream& s) {
                return f8r::quantize_bf16_to_fp8_row(s, xb.view(), f2.view(), s2.view(), rows, k);
            });
            setenv(kFp8QuantRegDisableEnv, "true", 1);
            const Status er2 = run_frame([&](CudaStream& s) {
                return f8r::quantize_bf16_to_fp8_row(s, xb.view(), r2.view(), sr2.view(), rows, k);
            });
            unsetenv(kFp8QuantRegDisableEnv);
            check(e1.ok() && e2.ok() && er1.ok() && er2.ok() && same(f1, f2, size_t(rows) * k) &&
                      same(r1, r2, size_t(rows) * k) && same(f1, r1, size_t(rows) * k) &&
                      same(s1, sr1, size_t(rows) * 4u) && guards_ok(f1) && guards_ok(r1),
                  "P12a env live re-read: STATOR_NO_V13_FP8_QUANT_REG toggle deterministic & 0-bit identical");
        }

        static const uint32_t kCols[] = {64u, 72u, 128u, 256u, 512u, 1024u, 2048u, 3072u, 4096u, 6144u, 8192u, 10240u};
        for (uint32_t t = 0u; t < 16u; ++t) {
            const uint32_t k        = (t < 12u) ? kCols[t] : g_rng.range(8u, 1024u) * 8u;
            const uint32_t rows     = (t == 0u) ? 1u : rand_rows(1u, 64u);
            const uint32_t x_off    = (t == 13u) ? 2u : 0u;
            const uint32_t x_pad    = (t == 14u) ? 4u : ((t & 1u) != 0u ? 8u : 0u);
            const uint32_t x_stride = k + x_pad;
            const uint32_t dst_off  = (t == 15u) ? 1u : ((t == 1u) ? 8u : 0u);

            std::vector<uint16_t> xh = rand_bf16(size_t(rows) * x_stride + x_off / 2u, -4.0f, 4.0f);
            for (uint32_t r = 0u; r < rows; ++r) {
                const size_t row_base = x_off / 2u + size_t(r) * x_stride;
                if (r % 5u == 1u) {
                    for (uint32_t c = 0u; c < k; ++c) {
                        xh[row_base + c] = (c & 1u) ? 0x8000u : 0x0000u; // -0 / +0 row
                    }
                } else if (r % 5u == 2u) {
                    for (uint32_t c = 0u; c < k; ++c) {
                        xh[row_base + c] = f2bf(bf2f(xh[row_base + c]) * 1e-3f);
                    }
                } else if (r % 5u == 3u) {
                    for (uint32_t c = 0u; c < k; ++c) {
                        xh[row_base + c] = f2bf(bf2f(xh[row_base + c]) * 128.0f);
                    }
                }
            }
            const Buf      xd    = upload(xh);
            const uint64_t x_sz  = (uint64_t(rows - 1u) * x_stride + k) * 2u;
            const uint64_t fp_sz = uint64_t(rows) * k;
            const uint64_t sc_sz = uint64_t(rows) * 4u;
            Buf fp_on = make_buf(fp_sz + dst_off), fp_off = make_buf(fp_sz + dst_off);
            Buf sc_on = make_buf(sc_sz), sc_off = make_buf(sc_sz);

            unsetenv(kFp8QuantRegDisableEnv);
            const Status st_on = run_frame([&](CudaStream& s) {
                return f8r::quantize_bf16_to_fp8_row(s, xd.at(x_off, x_sz), fp_on.at(dst_off, fp_sz), sc_on.view(),
                                                     rows, k, x_stride);
            });
            setenv(kFp8QuantRegDisableEnv, "1", 1);
            const Status st_off = run_frame([&](CudaStream& s) {
                return f8r::quantize_bf16_to_fp8_row(s, xd.at(x_off, x_sz), fp_off.at(dst_off, fp_sz), sc_off.view(),
                                                     rows, k, x_stride);
            });
            unsetenv(kFp8QuantRegDisableEnv);

            const bool fp_ok = std::memcmp(fp_on.as<uint8_t>() + dst_off, fp_off.as<uint8_t>() + dst_off, size_t(fp_sz)) == 0;
            const bool sc_ok = same(sc_on, sc_off, sc_sz);
            check(st_on.ok() && st_off.ok() && fp_ok && sc_ok && guards_ok(fp_on) && guards_ok(fp_off) &&
                      guards_ok(sc_on) && guards_ok(sc_off),
                  "P12a[%u] rows=%u K=%u xs=%u x_off=%u dst_off=%u: 0-bit == rollback, canaries intact", t, rows, k,
                  x_stride, x_off, dst_off);
        }
    }

    // 2. P12b: qw4_fp8row_epilogue_vec4 vs STATOR_NO_V13_FP8_EPI_VEC4=1 (0-bit identical).
    {
        section("P12b qw4_fp8row_epilogue_vec4 == STATOR_NO_V13_FP8_EPI_VEC4=1 (0-bit)");
        setenv(f8r::kOuterVecDisableEnv, "1", 1);
        setenv(f8r::kFp8AutotuneDisableEnv, "1", 1);
        setenv(kFp8RawBf16DisableEnv, "1", 1); // pin the F32 raw path: rows >= 32 BF16 cases would take raw-BF16

        struct EpiCase {
            uint32_t rows, n, k, y_pad, hc_pad, y_off, rs_off, hx_off;
            bool     out_f32, hc_fuse;
        };
        const EpiCase cases[] = {
            {16u, 256u, 64u, 0u, 0u, 0u, 0u, 0u, false, false},
            {17u, 512u, 64u, 0u, 0u, 0u, 0u, 0u, false, true},
            {33u, 1024u, 128u, 4u, 4u, 0u, 0u, 0u, false, true},
            {16u, 2048u, 64u, 0u, 0u, 0u, 0u, 0u, false, true},
            {16u, 4096u, 64u, 0u, 0u, 0u, 0u, 0u, true, false},
            {16u, 8192u, 64u, 0u, 0u, 0u, 0u, 0u, false, false},
            {16u, 8192u, 64u, 0u, 0u, 0u, 0u, 0u, true, false},
            {16u, 256u, 64u, 2u, 0u, 0u, 0u, 0u, false, false}, // y_stride % 4 != 0 fallback
            {16u, 256u, 64u, 0u, 0u, 2u, 0u, 0u, false, true},  // non-8B y fallback
            {16u, 256u, 64u, 0u, 0u, 0u, 4u, 0u, false, false}, // non-16B row_scale fallback
            {16u, 256u, 64u, 0u, 2u, 0u, 0u, 2u, false, true},  // non-8B hc_x / hc_stride % 4 != 0 fallback
            {16u, 256u, 64u, 0u, 0u, 8u, 0u, 0u, true, false},  // non-16B out_f32 fallback
        };
        for (size_t ci = 0u; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
            const EpiCase& c         = cases[ci];
            const uint32_t ys        = c.n + c.y_pad;
            const uint32_t hs        = kHc * c.n + c.hc_pad;
            const uint32_t yb        = c.out_f32 ? 4u : 2u;
            const uint64_t y_bytes   = (uint64_t(c.rows - 1u) * ys + c.n) * yb;
            const uint64_t rs_bytes  = uint64_t(c.n) * 4u;
            const uint64_t hx_bytes  = (uint64_t(c.rows - 1u) * hs + kHc * c.n) * 2u;

            const Buf xb   = upload(rand_bf16(size_t(c.rows) * c.k, -2.0f, 2.0f));
            const Buf wb   = upload(rand_e4m3(size_t(c.n) * c.k));
            Buf       rsb  = make_buf(rs_bytes + c.rs_off);
            {
                const std::vector<float> rsv = rand_f32(c.n, 0.1f, 2.5f);
                std::memcpy(rsb.as<uint8_t>() + c.rs_off, rsv.data(), size_t(rs_bytes));
            }
            const Buf inb  = upload(rand_bf16(size_t(c.rows) * kHc, 0.0f, 2.0f));
            const Buf xfp8 = make_buf(uint64_t(c.rows) * c.k);
            const Buf xsc  = make_buf(uint64_t(c.rows) * 4u);
            const Buf raw  = make_buf(uint64_t(c.rows) * c.n * 4u);

            const std::vector<uint16_t> hx0 = rand_bf16(size_t(hx_bytes / 2u), -2.0f, 2.0f);
            Buf y_on = make_buf(y_bytes + c.y_off), y_off = make_buf(y_bytes + c.y_off);
            Buf hx_on = make_buf(hx_bytes + c.hx_off), hx_off = make_buf(hx_bytes + c.hx_off);
            std::memcpy(hx_on.as<uint8_t>() + c.hx_off, hx0.data(), size_t(hx_bytes));
            std::memcpy(hx_off.as<uint8_t>() + c.hx_off, hx0.data(), size_t(hx_bytes));

            auto run_epi = [&](Buf& yd, Buf& hxd, const char* env_val, bool* ran_out) -> Status {
                if (env_val != nullptr) {
                    setenv(kFp8EpiVec4DisableEnv, env_val, 1);
                } else {
                    unsetenv(kFp8EpiVec4DisableEnv);
                }
                f8r::Fp8RowGemvArgs fa{};
                fa.x             = xb.view();
                fa.w             = wb.view();
                fa.row_scale     = rsb.at(c.rs_off, rs_bytes);
                fa.y             = yd.at(c.y_off, y_bytes);
                fa.x_fp8         = xfp8.view();
                fa.x_scale       = xsc.view();
                fa.raw_f32       = raw.view();
                fa.rows          = c.rows;
                fa.n             = c.n;
                fa.k             = c.k;
                fa.y_stride      = ys;
                fa.out_f32       = c.out_f32;
                fa.hc_fuse       = c.hc_fuse;
                fa.hc_count      = kHc;
                fa.hc_row_stride = hs;
                if (c.hc_fuse) {
                    fa.hc_x   = hxd.at(c.hx_off, hx_bytes);
                    fa.hc_inj = inb.view();
                }
                Status me;
                const Status st = run_frame([&](CudaStream& s) {
                    *ran_out = f8r::fp8row_gemm_mma(s, fa, &me);
                    return me;
                });
                unsetenv(kFp8EpiVec4DisableEnv);
                return st;
            };

            bool ran_on = false, ran_off = false;
            const Status st_on  = run_epi(y_on, hx_on, nullptr, &ran_on);
            const Status st_off = run_epi(y_off, hx_off, "1", &ran_off);
            const bool   y_ok   = std::memcmp(y_on.as<uint8_t>() + c.y_off, y_off.as<uint8_t>() + c.y_off, size_t(y_bytes)) == 0;
            const bool   hx_ok  = !c.hc_fuse ||
                                  (std::memcmp(hx_on.as<uint8_t>() + c.hx_off, hx_off.as<uint8_t>() + c.hx_off, size_t(hx_bytes)) == 0);
            check(st_on.ok() && st_off.ok() && ran_on && ran_off && y_ok && hx_ok && guards_ok(y_on) &&
                      guards_ok(y_off) && guards_ok(hx_on) && guards_ok(hx_off),
                  "P12b[%zu] rows=%u N=%u f32=%d hc=%d y_off=%u rs_off=%u hx_off=%u: 0-bit == rollback, canaries intact",
                  ci, c.rows, c.n, int(c.out_f32), int(c.hc_fuse), c.y_off, c.rs_off, c.hx_off);
        }

        unsetenv(f8r::kOuterVecDisableEnv);
        unsetenv(f8r::kFp8AutotuneDisableEnv);
        unsetenv(kFp8RawBf16DisableEnv);
    }

    // 3. P12c: qw4_qsa_attn_prefill_tc cp.async vs STATOR_NO_V13_QSA_ASYNC=1 + non-16B fallback.
    {
        section("P12c qw4_qsa_attn_prefill_tc cp.async vs STATOR_NO_V13_QSA_ASYNC=1 (+ non-16B fallback)");
        // Live env toggle check (sparse hd=256)
        {
            const Attn     f  = make_sparse_tc_attn(256u, 16u, 2u, 32u, 256u, 17u, 24u, true);
            const uint64_t ob = uint64_t(f.rows) * f.H * f.hd * 2u;
            Buf a1 = make_buf(ob), a2 = make_buf(ob), s1 = make_buf(ob), s2 = make_buf(ob);
            unsetenv(kQsaAsyncDisableEnv);
            const Status e1 = run_frame([&](CudaStream& s) { return run_qsa_prefill_direct(s, attn_args(f, a1, 0u, f.rows)); });
            setenv(kQsaAsyncDisableEnv, "1", 1);
            const Status es1 = run_frame([&](CudaStream& s) { return run_qsa_prefill_direct(s, attn_args(f, s1, 0u, f.rows)); });
            setenv(kQsaAsyncDisableEnv, "0", 1);
            const Status e2 = run_frame([&](CudaStream& s) { return run_qsa_prefill_direct(s, attn_args(f, a2, 0u, f.rows)); });
            setenv(kQsaAsyncDisableEnv, "true", 1);
            const Status es2 = run_frame([&](CudaStream& s) { return run_qsa_prefill_direct(s, attn_args(f, s2, 0u, f.rows)); });
            unsetenv(kQsaAsyncDisableEnv);
            check(e1.ok() && e2.ok() && es1.ok() && es2.ok() && same(a1, a2, ob) && same(s1, s2, ob) &&
                      same(a1, s1, ob) && guards_ok(a1) && guards_ok(s1),
                  "P12c env live re-read: toggling STATOR_NO_V13_QSA_ASYNC deterministic & 0-bit identical");
        }

        static const uint32_t kHd[]   = {128u, 256u};
        static const uint32_t kRows[] = {8u, 17u, 64u, 128u};
        static const uint32_t kPos0[] = {0u, 3u, 19u, 256u};
        static const uint32_t kG[]    = {1u, 4u, 8u, 20u};
        static const uint32_t kHk[]   = {1u, 2u, 4u};
        for (uint32_t t = 0u; t < 12u; ++t) {
            const bool     sparse = (t & 1u) != 0u;
            const uint32_t hd     = kHd[(t >> 1) & 1u];
            const uint32_t rows   = kRows[t % 4u];
            const uint32_t pos0   = kPos0[(t + (sparse ? 1u : 0u)) % 4u];
            const uint32_t G      = kG[t % 4u];
            const uint32_t Hk     = (G == 20u) ? 1u : kHk[t % 3u];
            const uint32_t H      = G * Hk;
            const uint32_t pt     = (t & 2u) != 0u ? 32u : 16u;
            const uint32_t budget = 12u + (t % 3u) * 16u;

            const Attn        f  = sparse ? make_sparse_tc_attn(hd, H, Hk, pt, pos0, rows, budget, true)
                                          : make_dense_attn(hd, H, Hk, pt, pos0, rows);
            const uint64_t    ob = uint64_t(rows) * H * hd * 2u;
            const std::string nm = fmt("P12c[%u] %s hd=%u rows=%u pos0=%u H=%u Hk=%u", t, sparse ? "sparse" : "dense",
                                       hd, rows, pos0, H, Hk);
            Buf out_on = make_buf(ob), out_off = make_buf(ob), out_simt = make_buf(ob);
            unsetenv(kQsaAsyncDisableEnv);
            const Status st_on = run_frame([&](CudaStream& s) {
                Status e;
                const bool took = pf::prefill_qsa_attn(s, attn_args(f, out_on, 0u, rows), &e);
                return took ? e : Status::Err(stator::ErrorCode::InvalidArgument, "async not taken");
            });
            setenv(kQsaAsyncDisableEnv, "1", 1);
            const Status st_off = run_frame([&](CudaStream& s) {
                Status e;
                const bool took = pf::prefill_qsa_attn(s, attn_args(f, out_off, 0u, rows), &e);
                return took ? e : Status::Err(stator::ErrorCode::InvalidArgument, "sync not taken");
            });
            unsetenv(kQsaAsyncDisableEnv);

            const char* simt_env = sparse ? kQsaSparseTcDisableEnv : kQsaTcDisableEnv;
            setenv(simt_env, "1", 1);
            const Status st_simt = run_frame([&](CudaStream& s) {
                Status e;
                const bool took = pf::prefill_qsa_attn(s, attn_args(f, out_simt, 0u, rows), &e);
                return took ? e : Status::Err(stator::ErrorCode::InvalidArgument, "simt not taken");
            });
            unsetenv(simt_env);

            check(st_on.ok() && st_off.ok() && st_simt.ok() && same(out_on, out_off, ob) && guards_ok(out_on) &&
                      guards_ok(out_off),
                  "%s: cp.async 0-bit == sync rollback, canaries intact", nm.c_str());
            tol_qsa_tc(nm + " vs SIMT", out_on.as<uint16_t>(), out_simt.as<uint16_t>(), size_t(rows) * H * hd);
        }

        // Non-16B fallback path: prefill_qsa_attn returns false (out untouched); direct launch falls back safely.
        for (uint32_t fi = 0u; fi < 4u; ++fi) {
            const bool     sparse = (fi & 1u) != 0u;
            const uint32_t hd     = (fi < 2u) ? 128u : 256u;
            const uint32_t k_off  = (fi == 0u || fi == 3u) ? 2u : 0u;
            const uint32_t v_off  = (fi == 1u || fi == 2u) ? 8u : 0u;
            const Attn     f      = sparse ? make_sparse_tc_attn(hd, 8u, 2u, 16u, 19u, 17u, 8u, false)
                                           : make_dense_attn(hd, 8u, 2u, 16u, 19u, 17u);
            Buf kp_mis = make_buf(f.kpool.bytes + k_off), vp_mis = make_buf(f.vpool.bytes + v_off);
            std::memcpy(kp_mis.as<uint8_t>() + k_off, f.kpool.as<uint8_t>(), size_t(f.kpool.bytes));
            std::memcpy(vp_mis.as<uint8_t>() + v_off, f.vpool.as<uint8_t>(), size_t(f.vpool.bytes));

            AttnArgs ma  = attn_args(f, f.q, 0u, f.rows); // out replaced below
            ma.k_pool    = kp_mis.at(k_off, f.kpool.bytes);
            ma.v_pool    = vp_mis.at(v_off, f.vpool.bytes);
            const uint64_t ob = uint64_t(f.rows) * f.H * hd * 2u;
            Buf out_nt = make_buf(ob), out_dir = make_buf(ob), out_ref = make_buf(ob);
            std::memset(out_nt.as<uint8_t>(), 0xEE, size_t(ob));

            ma.out      = out_nt.view();
            bool   took = true;
            Status ent;
            (void)run_frame([&](CudaStream& s) {
                took = pf::prefill_qsa_attn(s, ma, &ent);
                return Status::Ok();
            });
            bool untouched = true;
            for (uint64_t i = 0u; i < ob; ++i) {
                untouched = untouched && (out_nt.as<uint8_t>()[i] == 0xEEu);
            }
            check(!took && ent.ok() && untouched && guards_ok(out_nt),
                  "P12c fallback[%u] %s hd=%u k_off=%u v_off=%u: prefill_qsa_attn false, out untouched", fi,
                  sparse ? "sparse" : "dense", hd, k_off, v_off);

            ma.out = out_dir.view();
            const Status st_dir = run_frame([&](CudaStream& s) { return run_qsa_prefill_direct(s, ma); });
            ma.out = out_ref.view();
            const Status st_ref = run_frame([&](CudaStream& s) { return K().attn_ref(s, ma); });
            check(st_dir.ok() && st_ref.ok() && guards_ok(out_dir),
                  "P12c fallback[%u] direct non-16B launch ok (%s)", fi, st_dir.message.c_str());
            tol_qsa_tc(fmt("P12c fallback[%u] direct vs attn_ref", fi), out_dir.as<uint16_t>(), out_ref.as<uint16_t>(),
                       size_t(f.rows) * f.H * hd);
        }
    }

    // 4. P12d: LOCAL: 0 runtime check (cudaFuncAttributes::localSizeBytes == 0).
    {
        section("P12d v0.13.0 fp8row & qsa_prefill kernels LOCAL: 0");
        uint32_t     mx_f = 999u, n_f = 0u, mx_q = 999u, n_q = 0u;
        const Status st_f = f8r::fp8row_v13_local_bytes_for_test(&mx_f, &n_f);
        const Status st_q = pf::detail::qsa_prefill_v13_local_bytes_for_test(&mx_q, &n_q);
        check(st_f.ok() && n_f == 5u && mx_f == 0u,
              "P12d qw4_fp8row_mma.cu (%u kernels): max localSizeBytes = %u (LOCAL: 0) (%s)", n_f, mx_f,
              st_f.message.c_str());
        check(st_q.ok() && n_q == 6u && mx_q == 0u,
              "P12d qw4_qsa_prefill.cu (%u kernels): max localSizeBytes = %u (LOCAL: 0) (%s)", n_q, mx_q,
              st_q.message.c_str());
    }
}

// =================================================================================================================
// P13: v0.14 FP8_RAW_BF16 (CUDA_R_16BF cuBLASLt raw D + qw4_fp8row_epilogue_bf16{,_vec8})
// =================================================================================================================
constexpr uint8_t kRawSentinel = 0x5Au;

int32_t bf16_ord(uint16_t b) {
    return (b & 0x8000u) != 0u ? -int32_t(b & 0x7FFFu) : int32_t(b & 0x7FFFu);
}

uint32_t bf16_ulp_dist(uint16_t a, uint16_t b) {
    const int32_t d = bf16_ord(a) - bf16_ord(b);
    return uint32_t(d < 0 ? -d : d);
}

// Host twin of the device epilogue: rA(raw * (xs * ws)) with single-rounded (fma-based, contraction-proof) products.
inline uint16_t host_epi(float raw, float xs, float ws) {
    return f2bf(mul_rn(raw, mul_rn(xs, ws)));
}

// # of y[r, c] (stride ys) != host_epi(raw[r * n + c], xs[r], rs[c]); raw = dense F32 or BF16 [rows, n] scratch.
size_t epi_mismatches(const uint16_t* y, uint32_t ys, const Buf& raw, bool raw_bf16, const float* xs, const float* rs,
                      uint32_t rows, uint32_t n) {
    size_t bad = 0;
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c = 0; c < n; ++c) {
            const size_t i  = size_t(r) * n + c;
            const float  rv = raw_bf16 ? bf2f(raw.as<uint16_t>()[i]) : raw.as<float>()[i];
            bad += (y[size_t(r) * ys + c] != host_epi(rv, xs[r], rs[c])) ? 1u : 0u;
        }
    }
    return bad;
}

// # of hc_x elements != host HcWrite(hx0, y): X_s <- rA(X_s + rA(y * inj_s)) (bit-exact twin of qw4f_hc_write_elem).
size_t hc_mismatches(const uint16_t* hc_got, const std::vector<uint16_t>& hx0, const uint16_t* y, uint32_t ys,
                     const uint16_t* inj, uint32_t rows, uint32_t n, uint32_t hs) {
    size_t bad = 0;
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t s = 0; s < kHc; ++s) {
            const float ij = bf2f(inj[size_t(r) * kHc + s]);
            for (uint32_t c = 0; c < n; ++c) {
                const size_t   xi  = size_t(r) * hs + size_t(s) * n + c;
                const float    yv  = bf2f(y[size_t(r) * ys + c]);
                const uint16_t ref = f2bf(bf2f(hx0[xi]) + rA(mul_rn(yv, ij)));
                bad += (hc_got[xi] != ref) ? 1u : 0u;
            }
        }
    }
    return bad;
}

bool raw_intact(const Buf& raw, uint64_t bytes) {
    const uint8_t* p = raw.as<uint8_t>();
    for (uint64_t i = 0; i < bytes; ++i) {
        if (p[i] != kRawSentinel) {
            return false;
        }
    }
    return true;
}

struct Bf16Cmp {
    size_t   n = 0, bad = 0, nonfinite = 0;
    uint32_t max_ulp = 0;
    double   max_rel = 0.0;
};

// got (raw-BF16) vs ref (raw_f32 rollback), both [rows, ys]: an element passes iff <= 2 BF16 ULP or rel <= 0.008, with
// rel measured against max(|ref|, 1e-3 * max|ref|) so accumulation-order noise on near-cancelled outputs never fails.
Bf16Cmp cmp_bf16(const uint16_t* got, const uint16_t* ref, uint32_t rows, uint32_t n, uint32_t ys) {
    Bf16Cmp o;
    double  max_ref = 0.0;
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c = 0; c < n; ++c) {
            const double v = std::fabs(double(bf2f(ref[size_t(r) * ys + c])));
            max_ref        = std::isfinite(v) ? std::max(max_ref, v) : max_ref;
        }
    }
    const double floor_abs = std::max(1e-3 * max_ref, 1e-30);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c = 0; c < n; ++c) {
            const uint16_t g  = got[size_t(r) * ys + c];
            const uint16_t rf = ref[size_t(r) * ys + c];
            const double   gd = bf2f(g), rd = bf2f(rf);
            ++o.n;
            if (!std::isfinite(gd) || !std::isfinite(rd)) {
                ++o.nonfinite;
                continue;
            }
            const uint32_t ulp = bf16_ulp_dist(g, rf);
            const double   rel = std::fabs(gd - rd) / std::max(std::fabs(rd), floor_abs);
            o.max_ulp          = std::max(o.max_ulp, ulp);
            o.max_rel          = std::max(o.max_rel, rel);
            if (ulp > 2u && rel > 0.008) {
                ++o.bad;
            }
        }
    }
    return o;
}

struct MmaRun {
    Status st;
    bool   ran = false;
};

// One fp8row_gemm_mma frame with STATOR_NO_V14_FP8_RAW_BF16 = rbf_env (nullptr => unset), restored to unset after.
MmaRun run_fp8_mma(const f8r::Fp8RowGemvArgs& fa, const char* rbf_env) {
    if (rbf_env != nullptr) {
        setenv(kFp8RawBf16DisableEnv, rbf_env, 1);
    } else {
        unsetenv(kFp8RawBf16DisableEnv);
    }
    MmaRun o;
    Status me;
    o.st = run_frame([&](CudaStream& s) {
        o.ran = f8r::fp8row_gemm_mma(s, fa, &me);
        return me;
    });
    unsetenv(kFp8RawBf16DisableEnv);
    return o;
}

void prop_v14_fp8_raw_bf16() {
    // OUTER_VEC off: every BF16 call takes the raw path (raw-BF16 when enabled & rows >= 32, else raw F32).
    setenv(f8r::kOuterVecDisableEnv, "1", 1);

    // 1. P13a: raw-BF16 vs STATOR_NO_V14_FP8_RAW_BF16=1 raw_f32 + per-path bit-exact proofs.
    {
        section("P13a FP8_RAW_BF16 vs STATOR_NO_V14_FP8_RAW_BF16=1 raw_f32 (<= 2 BF16 ULP | rel <= 0.008, 0 nonfinite)");
        enum Layout : uint32_t { kInPlace = 0u, kInPlacePad, kScratchPad, kScratchOff, kAliasX, kRsOff };
        static const char* const kLayoutName[] = {"inplace",      "inplace_ys+8", "scratch_ys+4",
                                                  "scratch_y+8B", "scratch_y=x",  "inplace_rs+4B"};
        struct Case {
            uint32_t rows, n, k;
            bool     hc;
            uint32_t layout, hc_pad;
        };
        static const uint32_t kRows[] = {32u, 64u, 256u};
        static const uint32_t kN[]    = {128u, 2048u, 4096u, 8192u};
        static const uint32_t kK[]    = {1024u, 2048u};
        std::vector<Case>     cases;
        for (uint32_t t = 0u; t < 12u; ++t) { // every (rows, N) pair once; each layout with hc 0 and 1
            Case c{};
            c.rows   = kRows[t % 3u];
            c.n      = kN[t / 3u];
            c.k      = g_rng.pick(kK);
            c.hc     = (((t / 4u) + t) & 1u) != 0u;
            c.layout = t % 4u;
            c.hc_pad = (c.hc && g_rng.below(2u) != 0u) ? 8u : 0u;
            cases.push_back(c);
        }
        cases.push_back({64u, 2048u, 2048u, true, kAliasX, 0u});     // y aliases x -> out-of-place vec8 (__ldcs/__stcs)
        cases.push_back({32u, 4096u, 1024u, true, kRsOff, 0u});      // non-16B row_scale -> in-place scalar epilogue
        cases.push_back({64u, 2048u, 1024u, true, kInPlacePad, 4u}); // hc_row_stride % 8 != 0 -> in-place scalar

        for (size_t ci = 0u; ci < cases.size(); ++ci) {
            const Case&    c        = cases[ci];
            const bool     alias_x  = c.layout == kAliasX; // constructed with n == k so y [rows, n] == x [rows, k]
            const uint32_t ys       = c.layout == kInPlacePad ? c.n + 8u : (c.layout == kScratchPad ? c.n + 4u : c.n);
            const uint32_t y_off    = c.layout == kScratchOff ? 8u : 0u;
            const uint32_t rs_off   = c.layout == kRsOff ? 4u : 0u;
            const bool     inplace  = c.layout == kInPlace || c.layout == kInPlacePad || c.layout == kRsOff;
            const uint32_t hs       = kHc * c.n + c.hc_pad;
            const uint64_t y_bytes  = (uint64_t(c.rows - 1u) * ys + c.n) * 2u;
            const uint64_t rs_bytes = uint64_t(c.n) * 4u;
            const uint64_t hx_bytes = (uint64_t(c.rows - 1u) * hs + uint64_t(kHc) * c.n) * 2u;
            const uint64_t rawb     = uint64_t(c.rows) * c.n * 4u;

            const std::vector<uint16_t> xh = rand_bf16(size_t(c.rows) * c.k, -2.0f, 2.0f);
            Buf       x_on = upload(xh), x_off = upload(xh); // y == x for kAliasX: each run starts from pristine x
            const Buf wb   = upload(rand_e4m3(size_t(c.n) * c.k));
            Buf       rsb  = make_buf(rs_bytes + rs_off);
            {
                const std::vector<float> rsv = rand_f32(c.n, 0.1f, 2.5f);
                std::memcpy(rsb.as<uint8_t>() + rs_off, rsv.data(), size_t(rs_bytes));
            }
            const float* rs_h = reinterpret_cast<const float*>(rsb.as<uint8_t>() + rs_off);
            const std::vector<uint16_t> injv = rand_bf16(size_t(c.rows) * kHc, 0.0f, 2.0f);
            const Buf inb  = upload(injv);
            const Buf xfp8 = make_buf(uint64_t(c.rows) * c.k);
            const Buf xsc  = make_buf(uint64_t(c.rows) * 4u);
            Buf       raw  = make_buf(rawb);
            const std::vector<uint16_t> hx0 = rand_bf16(size_t(hx_bytes / 2u), -2.0f, 2.0f);
            Buf hx_on = upload(hx0), hx_off = upload(hx0);
            Buf yb_on = make_buf(y_bytes + y_off), yb_off = make_buf(y_bytes + y_off);

            auto args = [&](Buf& yb, Buf& xb, Buf& hxb) {
                f8r::Fp8RowGemvArgs fa{};
                fa.x             = xb.view();
                fa.w             = wb.view();
                fa.row_scale     = rsb.at(rs_off, rs_bytes);
                fa.y             = alias_x ? xb.view() : yb.at(y_off, y_bytes);
                fa.x_fp8         = xfp8.view();
                fa.x_scale       = xsc.view();
                fa.raw_f32       = raw.view();
                fa.rows          = c.rows;
                fa.n             = c.n;
                fa.k             = c.k;
                fa.y_stride      = ys;
                fa.hc_fuse       = c.hc;
                fa.hc_count      = kHc;
                fa.hc_row_stride = hs;
                if (c.hc) {
                    fa.hc_x   = hxb.view();
                    fa.hc_inj = inb.view();
                }
                return fa;
            };
            auto y_host = [&](const Buf& yb, const Buf& xb) {
                return alias_x ? xb.as<uint16_t>() : reinterpret_cast<const uint16_t*>(yb.as<uint8_t>() + y_off);
            };

            // Flag unset: raw-BF16. In place => raw_f32 untouched; scratch => y == host epilogue of the BF16 raw.
            std::memset(raw.as<uint8_t>(), kRawSentinel, size_t(rawb));
            const MmaRun    r_on      = run_fp8_mma(args(yb_on, x_on, hx_on), nullptr);
            const uint16_t* y_on      = y_host(yb_on, x_on);
            const bool      untouched = raw_intact(raw, rawb);
            const size_t    epi_on    = untouched ? 0u
                                                  : epi_mismatches(y_on, ys, raw, true, xsc.as<float>(), rs_h, c.rows, c.n);
            const size_t    hc_on     = c.hc ? hc_mismatches(hx_on.as<uint16_t>(), hx0, y_on, ys, injv.data(), c.rows,
                                                             c.n, hs)
                                             : 0u;
            const bool      guard_on  = guards_ok(raw);

            // Flag = 1: exact raw_f32 fallback => y == host epilogue of the F32 raw bit-exact.
            std::memset(raw.as<uint8_t>(), kRawSentinel, size_t(rawb));
            const MmaRun    r_off   = run_fp8_mma(args(yb_off, x_off, hx_off), "1");
            const uint16_t* y_offh  = y_host(yb_off, x_off);
            const size_t    epi_off = epi_mismatches(y_offh, ys, raw, false, xsc.as<float>(), rs_h, c.rows, c.n);
            const size_t    hc_off  = c.hc ? hc_mismatches(hx_off.as<uint16_t>(), hx0, y_offh, ys, injv.data(), c.rows,
                                                           c.n, hs)
                                           : 0u;

            const std::string tag = fmt("P13a[%zu] %s rows=%u N=%u K=%u hc=%d ys=%u hs=%u", ci, kLayoutName[c.layout],
                                        c.rows, c.n, c.k, int(c.hc), ys, hs);
            const bool ran_ok = r_on.st.ok() && r_off.st.ok() && r_on.ran && r_off.ran;
            check(ran_ok && guard_on && guards_ok(raw) && guards_ok(yb_on) && guards_ok(yb_off) && guards_ok(x_on) &&
                      guards_ok(x_off) && guards_ok(hx_on) && guards_ok(hx_off),
                  "%s: both handled, errors OK, canaries intact (%s | %s)", tag.c_str(), r_on.st.message.c_str(),
                  r_off.st.message.c_str());
            if (!ran_ok) {
                continue;
            }
            check(untouched == inplace && epi_on == 0u && hc_on == 0u,
                  "%s: raw-BF16 %s path proof (raw_f32 untouched=%d, y vs host BF16-raw epilogue %zu diffs, hc %zu diffs)",
                  tag.c_str(), inplace ? "in-place" : "scratch", int(untouched), epi_on, hc_on);
            check(!raw_intact(raw, rawb) && epi_off == 0u && hc_off == 0u,
                  "%s: rollback == host F32-raw epilogue bit-exact (%zu diffs, hc %zu diffs)", tag.c_str(), epi_off,
                  hc_off);
            const Bf16Cmp cm = cmp_bf16(y_on, y_offh, c.rows, c.n, ys);
            check(cm.bad == 0u && cm.nonfinite == 0u && cm.n == size_t(c.rows) * c.n,
                  "%s: vs raw_f32 max %u ULP, max rel %.3e, %zu > tol, nonfinite=%zu", tag.c_str(), cm.max_ulp,
                  cm.max_rel, cm.bad, cm.nonfinite);
        }
    }

    // 2. P13b: live env re-read, gates (rows < 32, out_f32), no-raw_f32 clean fallback, prewarm.
    {
        section("P13b FP8_RAW_BF16 live env, rows < 32 / out_f32 0-bit == rollback, no-raw_f32 fallback, prewarm");
        struct Simple {
            uint32_t rows = 0, n = 0, k = 0;
            Buf      x, w, rs, xf, xs, raw;
        };
        auto make_simple = [](uint32_t rows, uint32_t n, uint32_t k) {
            Simple sm;
            sm.rows = rows;
            sm.n    = n;
            sm.k    = k;
            sm.x    = upload(rand_bf16(size_t(rows) * k, -2.0f, 2.0f));
            sm.w    = upload(rand_e4m3(size_t(n) * k));
            sm.rs   = upload(rand_f32(n, 0.1f, 2.5f));
            sm.xf   = make_buf(uint64_t(rows) * k);
            sm.xs   = make_buf(uint64_t(rows) * 4u);
            sm.raw  = make_buf(uint64_t(rows) * n * 4u);
            return sm;
        };
        auto simple_args = [](const Simple& sm, const Buf& y, bool out_f32, bool with_raw) {
            f8r::Fp8RowGemvArgs fa{};
            fa.x         = sm.x.view();
            fa.w         = sm.w.view();
            fa.row_scale = sm.rs.view();
            fa.y         = y.view();
            fa.x_fp8     = sm.xf.view();
            fa.x_scale   = sm.xs.view();
            if (with_raw) {
                fa.raw_f32 = sm.raw.view();
            }
            fa.rows    = sm.rows;
            fa.n       = sm.n;
            fa.k       = sm.k;
            fa.out_f32 = out_f32;
            return fa;
        };

        // (1) Live re-read: unset / "1" / "0" / "true" / unset. Raw-BF16 runs are in place (raw_f32 untouched) and
        //     0-bit identical to each other; rollback runs write raw_f32 and equal its host F32 epilogue bit-exact.
        {
            const Simple   sm    = make_simple(64u, 2048u, 1024u);
            const uint64_t yb    = uint64_t(sm.rows) * sm.n * 2u;
            const uint64_t rawb  = uint64_t(sm.rows) * sm.n * 4u;
            const char*    env[] = {nullptr, "1", "0", "true", nullptr};
            const bool     dis[] = {false, true, false, true, false};
            std::vector<Buf> ys;
            ys.reserve(5u);
            bool             ok = true;
            for (size_t i = 0u; i < 5u; ++i) {
                ys.push_back(make_buf(yb));
                std::memset(sm.raw.as<uint8_t>(), kRawSentinel, size_t(rawb));
                const MmaRun rr        = run_fp8_mma(simple_args(sm, ys.back(), false, true), env[i]);
                const bool   untouched = raw_intact(sm.raw, rawb);
                ok = ok && rr.st.ok() && rr.ran && guards_ok(ys.back()) && untouched == !dis[i];
                if (dis[i]) {
                    ok = ok && epi_mismatches(ys.back().as<uint16_t>(), sm.n, sm.raw, false, sm.xs.as<float>(),
                                              sm.rs.as<float>(), sm.rows, sm.n) == 0u;
                }
            }
            ok = ok && same(ys[0], ys[2], yb) && same(ys[0], ys[4], yb) && same(ys[1], ys[3], yb);
            check(ok, "P13b env live re-read: STATOR_NO_V14_FP8_RAW_BF16 unset/1/0/true/unset routes per call "
                      "(raw-BF16 runs 0-bit ==, rollback runs == host F32 epilogue)");
        }

        // (2) Gates: rows < 32 (BF16) and out_f32 (rows >= 32) are 0-bit identical to the rollback (raw F32 path).
        {
            struct Gate {
                uint32_t rows, n, k;
                bool     out_f32;
            };
            const Gate gates[] = {{16u, 2048u, 1024u, false}, {31u, 4096u, 2048u, false}, {64u, 2048u, 1024u, true},
                                  {256u, 128u, 2048u, true}};
            for (const Gate& g : gates) {
                const Simple   sm   = make_simple(g.rows, g.n, g.k);
                const uint64_t yb   = uint64_t(g.rows) * g.n * (g.out_f32 ? 4u : 2u);
                Buf            y_a  = make_buf(yb), y_b = make_buf(yb);
                const MmaRun   ra   = run_fp8_mma(simple_args(sm, y_a, g.out_f32, true), nullptr);
                const MmaRun   rb   = run_fp8_mma(simple_args(sm, y_b, g.out_f32, true), "1");
                check(ra.st.ok() && rb.st.ok() && ra.ran && rb.ran && same(y_a, y_b, yb) && guards_ok(y_a) &&
                          guards_ok(y_b),
                      "P13b gate rows=%u N=%u K=%u out_f32=%d: raw-BF16 not taken, 0-bit == rollback", g.rows, g.n, g.k,
                      int(g.out_f32));
            }
        }

        // (3) No raw_f32 scratch (OUTER_VEC off): still false + Ok() with y untouched, flag on or off.
        {
            const Simple   sm = make_simple(64u, 2048u, 1024u);
            const uint64_t yb = uint64_t(sm.rows) * sm.n * 2u;
            bool           ok = true;
            for (const char* e : {static_cast<const char*>(nullptr), "1"}) {
                Buf y = make_buf(yb);
                std::memset(y.as<uint8_t>(), 0xEE, size_t(yb));
                const MmaRun rr        = run_fp8_mma(simple_args(sm, y, false, false), e);
                bool         untouched = true;
                for (uint64_t i = 0u; i < yb; ++i) {
                    untouched = untouched && y.as<uint8_t>()[i] == 0xEEu;
                }
                ok = ok && rr.st.ok() && !rr.ran && untouched && guards_ok(y);
            }
            check(ok, "P13b no raw_f32 scratch: fp8row_gemm_mma false + Ok(), y untouched (flag unset & =1)");
        }

        // (4) Prewarm (BF16 OUTER_VEC tag + raw-BF16 plan) never errors with the flag unset or =1.
        {
            bool ok = true;
            for (const char* e : {static_cast<const char*>(nullptr), "1"}) {
                if (e != nullptr) {
                    setenv(kFp8RawBf16DisableEnv, e, 1);
                } else {
                    unsetenv(kFp8RawBf16DisableEnv);
                }
                unsetenv(f8r::kOuterVecDisableEnv);
                Status ps64, ps256;
                (void)f8r::prewarm_fp8row_gemm(*g_gpu->stream, 64u, 2048u, 1024u, &ps64);
                (void)f8r::prewarm_fp8row_gemm(*g_gpu->stream, 256u, 4096u, 2048u, &ps256);
                ok = ok && ps64.ok() && ps256.ok();
                setenv(f8r::kOuterVecDisableEnv, "1", 1);
                unsetenv(kFp8RawBf16DisableEnv);
            }
            check(ok, "P13b prewarm_fp8row_gemm (rows 64 / 256) OK with STATOR_NO_V14_FP8_RAW_BF16 unset & =1");
        }
    }

    // 3. P13c: LOCAL: 0 for the v0.14 epilogue kernels.
    {
        section("P13c v0.14 FP8_RAW_BF16 epilogue kernels LOCAL: 0");
        uint32_t     mx = 999u, nk = 0u;
        const Status st = f8r::fp8row_v14_local_bytes_for_test(&mx, &nk);
        check(st.ok() && nk == 2u && mx == 0u,
              "P13c qw4_fp8row_epilogue_bf16{_vec8,} (%u kernels): max localSizeBytes = %u (LOCAL: 0) (%s)", nk, mx,
              st.message.c_str());
    }

    unsetenv(f8r::kOuterVecDisableEnv);
}

// =================================================================================================================
// P14: v0.15 small-N vectorized GEMV (qw4_prefill_gemv_smalln_le8 / smalln_smem) 0-bit parity + LOCAL: 0
// =================================================================================================================
void prop_v15_smalln_vec8() {
    section("P14 v0.15 small-N prefill GEMV (N <= 64, rows >= 32): 0-bit parity vs SIMT rollback + LOCAL: 0");
    struct Case {
        uint32_t rows, n, k;
        bool     hc, out_f32;
    };
    static const Case kCases[] = {
        {32u, 1u, 128u, false, false},
        {33u, 4u, 256u, true, false},
        {64u, 8u, 192u, false, true},
        {129u, 16u, 128u, true, false},
        {65u, 32u, 256u, false, false},
        {96u, 32u, 128u, false, true},
        {48u, 64u, 128u, true, false},
    };
    for (size_t ci = 0u; ci < sizeof(kCases) / sizeof(kCases[0]); ++ci) {
        const Case& c = kCases[ci];
        Proj        p = make_proj(c.rows, c.n, c.k, c.k, c.hc, c.out_f32);
        const std::string nm = fmt("P14[%zu] rows=%u N=%u K=%u hc=%d f32=%d", ci, c.rows, c.n, c.k, int(c.hc),
                                   int(c.out_f32));
        bool took_fast = false, took_ref = false;
        Status ef, er;
        unsetenv("STATOR_NO_V15_ROUTER_TC");
        (void)run_frame([&](CudaStream& s) {
            took_fast = pf::prefill_bf16_gemv_rows(s, proj_args(p, p.y_tc, p.hc_tc), &ef);
            return ef;
        });
        setenv("STATOR_NO_V15_ROUTER_TC", "1", 1);
        (void)run_frame([&](CudaStream& s) {
            took_ref = pf::prefill_bf16_gemv_rows(s, proj_args(p, p.y_ref, p.hc_ref), &er);
            return er;
        });
        unsetenv("STATOR_NO_V15_ROUTER_TC");
        const uint64_t yb = uint64_t(c.rows) * c.n * (c.out_f32 ? 4u : 2u);
        const uint64_t hb = c.hc ? uint64_t(c.rows) * kHc * c.n * 2u : 0u;
        check(took_fast && took_ref && ef.ok() && er.ok() && same(p.y_tc, p.y_ref, yb) &&
                  (!c.hc || same(p.hc_tc, p.hc_ref, hb)) && guards_ok(p.y_tc) && guards_ok(p.hc_tc),
              "%s: 0-bit parity + canaries intact (%s / %s)", nm.c_str(), ef.message.c_str(), er.message.c_str());
    }
    uint32_t     mx = 999u, nk = 0u;
    const Status st = pf::detail::prefill_v15_local_bytes_for_test(&mx, &nk);
    check(st.ok() && nk == 3u && mx == 0u,
          "P14 qw4_prefill_gemv_smalln_{le8,smem<1>,smem<2>} (%u kernels): max localSizeBytes = %u (LOCAL: 0) (%s)",
          nk, mx, st.message.c_str());
}

void prop_v15_gdn_bf16() {
    section("P15 v0.15/v0.16 GDN m16n8k16 BF16 TC prefill + BF16 work buffer (LOCAL: 0, live toggle, accuracy, split)");
    uint32_t     mx = 999u, nk = 0u;
    const Status lst = pf::detail::gdn_v15_local_bytes_for_test(&mx, &nk);
    check(lst.ok() && nk >= 2u && mx == 0u,
          "P15 qw4_gdn_chunk_{prep,scan}_bf16_tc (%u kernels): max localSizeBytes = %u (LOCAL: 0) (%s)",
          nk, mx, lst.message.c_str());

    const char*       prev_env = std::getenv(pf::kGdnBf16DisableEnv);
    const bool        had_env  = prev_env != nullptr;
    const std::string sav_env  = had_env ? std::string(prev_env) : std::string();
    unsetenv(pf::kGdnBf16DisableEnv);
    const bool on0 = pf::gdn_bf16_tc_enabled();
    setenv(pf::kGdnBf16DisableEnv, "1", 1);
    const bool off1 = !pf::gdn_bf16_tc_enabled();
    setenv(pf::kGdnBf16DisableEnv, "0", 1);
    const bool on2 = pf::gdn_bf16_tc_enabled();
    unsetenv(pf::kGdnBf16DisableEnv);
    check(on0 && off1 && on2 && pf::gdn_bf16_tc_enabled(),
          "P15 STATOR_NO_V15_GDN_BF16 live toggle works");

    struct GdnB16Case {
        uint32_t tokens;
        float    g_lo, g_hi;
    };
    static constexpr GdnB16Case kCases[] = {
        {64u, -0.8f, -0.02f},
        {128u, -3.0f, -0.001f}, // wide decay dynamic range
        {257u, -1.2f, -0.05f},  // partial final chunk + >4 chunks
        {1024u, -0.6f, -0.01f}, // 16-chunk long-context accumulation
    };
    for (size_t ci = 0u; ci < sizeof(kCases) / sizeof(kCases[0]); ++ci) {
        const GdnB16Case& c       = kCases[ci];
        const uint32_t    hk      = 2u;
        const uint32_t    hv      = 4u;
        const uint32_t    width   = 2u * hk * QW4_GDN_DK + hv * QW4_GDN_DV;
        const size_t      sfloats = size_t(hv) * QW4_GDN_DK * QW4_GDN_DV;

        const Buf qkv  = upload(rand_bf16(size_t(c.tokens) * width, -0.8f, 0.8f));
        const Buf beta = upload(rand_f32(size_t(c.tokens) * hv, 0.05f, 0.95f));
        const Buf gg   = upload(rand_f32(size_t(c.tokens) * hv, c.g_lo, c.g_hi));
        const Buf sin  = upload(rand_f32(sfloats, -0.25f, 0.25f));

        const Buf work_tc  = make_buf(gdn_chunk_work_bytes(c.tokens, hv));
        const Buf work_ref = make_buf(gdn_chunk_work_bytes(c.tokens, hv));
        const Buf so_tc    = make_buf(sfloats * 4u);
        const Buf so_ref   = make_buf(sfloats * 4u);
        const Buf o_tc     = make_buf(uint64_t(c.tokens) * hv * QW4_GDN_DV * 2u);
        const Buf o_ref    = make_buf(uint64_t(c.tokens) * hv * QW4_GDN_DV * 2u);

        GdnChunkArgs a_tc{qkv.view(), beta.view(), gg.view(), work_tc.view(), sin.view(), so_tc.view(), o_tc.view(),
                          c.tokens, hv, hk, 0u};
        GdnChunkArgs a_rf{qkv.view(), beta.view(), gg.view(), work_ref.view(), sin.view(), so_ref.view(), o_ref.view(),
                          c.tokens, hv, hk, 0u};

        bool   took = false;
        Status e_tc, e_rf;
        unsetenv(pf::kGdnBf16DisableEnv);
        (void)run_frame([&](CudaStream& s) {
            took = pf::prefill_gdn_chunk(s, a_tc, &e_tc);
            return e_tc;
        });
        e_rf = run_frame([&](CudaStream& s) { return K().gdn_chunk(s, a_rf); });

        size_t bad_nan = 0u;
        double onum = 0.0, oden = 0.0, omax = 0.0;
        const size_t n_o = size_t(c.tokens) * hv * QW4_GDN_DV;
        for (size_t i = 0u; i < n_o; ++i) {
            const float g = bf2f(o_tc.as<uint16_t>()[i]);
            const float r = bf2f(o_ref.as<uint16_t>()[i]);
            if (!std::isfinite(g) || !std::isfinite(r)) {
                ++bad_nan;
            } else {
                const double d = double(g) - double(r);
                omax           = std::max(omax, std::fabs(d));
                onum += d * d;
                oden += double(r) * double(r);
            }
        }
        const double orel = (oden > 0.0) ? std::sqrt(onum / oden) : std::sqrt(onum);

        double snum = 0.0, sden = 0.0, smax = 0.0;
        for (size_t i = 0u; i < sfloats; ++i) {
            const float g = so_tc.as<float>()[i];
            const float r = so_ref.as<float>()[i];
            if (!std::isfinite(g) || !std::isfinite(r)) {
                ++bad_nan;
            } else {
                const double d = double(g) - double(r);
                smax           = std::max(smax, std::fabs(d));
                snum += d * d;
                sden += double(r) * double(r);
            }
        }
        const double srel = (sden > 0.0) ? std::sqrt(snum / sden) : std::sqrt(snum);

        check(took && e_tc.ok() && e_rf.ok() && bad_nan == 0u && orel <= 2.5e-2 && srel <= 2.5e-2 &&
                  guards_ok(o_tc) && guards_ok(so_tc) && guards_ok(work_tc),
              "P15[%zu] tokens=%u: out_rel=%.3e (max=%.3e) state_rel=%.3e (max=%.3e) nonfin=%zu guards=1 (%s / %s)",
              ci, c.tokens, orel, omax, srel, smax, bad_nan, e_tc.message.c_str(), e_rf.message.c_str());
    }

    // Property regression for delta-rule cancellation (v ~= S^T k => U ~= W @ S):
    // guards FP32 precision in chunk work buffers across multi-chunk sequences with non-zero state_in.
    for (uint32_t tok : {128u, 256u}) {
        const uint32_t hk      = 2u;
        const uint32_t hv      = 4u;
        const uint32_t width   = 2u * hk * QW4_GDN_DK + hv * QW4_GDN_DV;
        const size_t   sfloats = size_t(hv) * QW4_GDN_DK * QW4_GDN_DV;

        std::vector<float>    h_s  = rand_f32(sfloats, -0.5f, 0.5f);
        std::vector<uint16_t> h_qk = rand_bf16(size_t(tok) * width, -0.8f, 0.8f);
        for (uint32_t t = 0u; t < tok; ++t) {
            for (uint32_t j = 0u; j < hv; ++j) {
                const uint32_t hki  = j / (hv / hk);
                const uint32_t kofs = hk * QW4_GDN_DK + hki * QW4_GDN_DK;
                const uint32_t vofs = 2u * hk * QW4_GDN_DK + j * QW4_GDN_DV;
                double         ss   = 1e-6;
                for (uint32_t d = 0u; d < QW4_GDN_DK; ++d) {
                    const double kv = double(bf2f(h_qk[size_t(t) * width + kofs + d]));
                    ss += kv * kv;
                }
                const double rsk = 1.0 / std::sqrt(ss);
                for (uint32_t v = 0u; v < QW4_GDN_DV; ++v) {
                    double acc = 0.0;
                    for (uint32_t d = 0u; d < QW4_GDN_DK; ++d) {
                        const double kv = double(bf2f(h_qk[size_t(t) * width + kofs + d])) * rsk;
                        const double sv = double(h_s[(size_t(j) * QW4_GDN_DK + d) * QW4_GDN_DV + v]);
                        acc += kv * sv;
                    }
                    h_qk[size_t(t) * width + vofs + v] = f2bf(float(acc) + g_rng.unif(-0.02f, 0.02f));
                }
            }
        }

        const Buf qkv      = upload(h_qk);
        const Buf beta     = upload(rand_f32(size_t(tok) * hv, 0.2f, 0.9f));
        const Buf gg       = upload(rand_f32(size_t(tok) * hv, -0.15f, -0.002f));
        const Buf sin      = upload(h_s);
        const Buf work_tc  = make_buf(gdn_chunk_work_bytes(tok, hv));
        const Buf work_ref = make_buf(gdn_chunk_work_bytes(tok, hv));
        const Buf so_tc    = make_buf(sfloats * 4u);
        const Buf so_ref   = make_buf(sfloats * 4u);
        const Buf o_tc     = make_buf(uint64_t(tok) * hv * QW4_GDN_DV * 2u);
        const Buf o_ref    = make_buf(uint64_t(tok) * hv * QW4_GDN_DV * 2u);

        GdnChunkArgs a_tc{qkv.view(), beta.view(), gg.view(), work_tc.view(), sin.view(), so_tc.view(), o_tc.view(),
                          tok, hv, hk, 0u};
        GdnChunkArgs a_rf{qkv.view(), beta.view(), gg.view(), work_ref.view(), sin.view(), so_ref.view(), o_ref.view(),
                          tok, hv, hk, 0u};
        bool   took = false;
        Status e_tc, e_rf;
        unsetenv(pf::kGdnBf16DisableEnv);
        (void)run_frame([&](CudaStream& s) {
            took = pf::prefill_gdn_chunk(s, a_tc, &e_tc);
            return e_tc;
        });
        e_rf = run_frame([&](CudaStream& s) { return K().gdn_chunk(s, a_rf); });

        size_t bad_nan = 0u;
        double onum = 0.0, oden = 0.0;
        for (size_t i = 0u; i < size_t(tok) * hv * QW4_GDN_DV; ++i) {
            const float g = bf2f(o_tc.as<uint16_t>()[i]);
            const float r = bf2f(o_ref.as<uint16_t>()[i]);
            if (!std::isfinite(g) || !std::isfinite(r)) ++bad_nan;
            else {
                const double d = double(g) - double(r);
                onum += d * d;
                oden += double(r) * double(r);
            }
        }
        double snum = 0.0, sden = 0.0;
        for (size_t i = 0u; i < sfloats; ++i) {
            const float g = so_tc.as<float>()[i];
            const float r = so_ref.as<float>()[i];
            if (!std::isfinite(g) || !std::isfinite(r)) ++bad_nan;
            else {
                const double d = double(g) - double(r);
                snum += d * d;
                sden += double(r) * double(r);
            }
        }
        const double orel = (oden > 0.0) ? std::sqrt(onum / oden) : std::sqrt(onum);
        const double srel = (sden > 0.0) ? std::sqrt(snum / sden) : std::sqrt(snum);
        check(took && e_tc.ok() && e_rf.ok() && bad_nan == 0u && orel <= 2.5e-2 && srel <= 2.5e-2 &&
                  guards_ok(o_tc) && guards_ok(so_tc) && guards_ok(work_tc),
              "P15-cancel tokens=%u: out_rel=%.3e state_rel=%.3e nonfin=%zu guards=1", tok, orel, srel, bad_nan);
    }

    if (had_env) {
        setenv(pf::kGdnBf16DisableEnv, sav_env.c_str(), 1);
    } else {
        unsetenv(pf::kGdnBf16DisableEnv);
    }
}

// =================================================================================================================
// P16a/P16b: v0.16 hc_read dual fusion (qw4_hc_norm_quant_inj + qw4_fp8row_epilogue_hc_mix_vec8) + LOCAL: 0
// =================================================================================================================
void prop_v16_hc_fuse() {
    section("P16 v0.16 hc_read dual fusion (norm+quant+inj & hw.up+hc_mix): 0-bit/1-ULP parity + LOCAL: 0");
    uint32_t     mx = 999u, nk = 0u;
    const Status lst = f8r::fp8row_v16_local_bytes_for_test(&mx, &nk);
    check(lst.ok() && nk == 3u && mx == 0u,
          "P16 fp8row v16 kernels (%u kernels): max localSizeBytes = %u (LOCAL: 0) (%s)", nk, mx,
          lst.message.c_str());

    const bool on0 = f8r::hc_fuse_enabled();
    setenv(f8r::kHcFuseDisableEnv, "1", 1);
    const bool off1 = !f8r::hc_fuse_enabled();
    unsetenv(f8r::kHcFuseDisableEnv);
    check(on0 && off1 && f8r::hc_fuse_enabled(), "P16 STATOR_NO_V16_HC_FUSE live toggle works");

    // P16a: qw4_hc_norm_quant_inj (D=2048, HC=4, W=8192) vs unfused rmsnorm + quant + inj
    for (uint32_t rows : {32u, 64u}) {
        const uint32_t D = 2048u, HC = 4u, W = HC * D;
        const Buf bx     = upload(rand_bf16(size_t(rows) * W, -1.5f, 1.5f));
        const Buf bwn    = upload(rand_bf16(W, -0.5f, 0.5f));
        const Buf bwi    = upload(rand_bf16(size_t(HC) * W, -0.25f, 0.25f));

        const Buf nrm_f  = make_buf(uint64_t(rows) * W * 2u);
        const Buf fp8_f  = make_buf(uint64_t(rows) * W);
        const Buf xs_f   = make_buf(uint64_t(rows) * 4u);
        const Buf inj_f  = make_buf(uint64_t(rows) * HC * 2u);

        const Buf nrm_r  = make_buf(uint64_t(rows) * W * 2u);
        const Buf fp8_r  = make_buf(uint64_t(rows) * W);
        const Buf xs_r   = make_buf(uint64_t(rows) * 4u);
        const Buf inj_r  = make_buf(uint64_t(rows) * HC * 2u);

        bool         handled = false;
        Status       hf_st;
        const Status st = run_frame([&](CudaStream& s) {
            f8r::HcNormQuantInjArgs ha{};
            ha.x        = bx.view();
            ha.w_norm   = bwn.view();
            ha.w_inj    = bwi.view();
            ha.normed   = nrm_f.view();
            ha.x_fp8    = fp8_f.view();
            ha.x_scale  = xs_f.view();
            ha.inj_raw  = inj_f.view();
            ha.rows     = rows;
            ha.d_model  = D;
            ha.hc_count = HC;
            ha.eps      = 1e-6f;
            ha.has_inj  = true;
            handled     = f8r::hc_norm_quant_inj(s, ha, &hf_st);
            if (!hf_st.ok()) return hf_st;

            RmsNormArgs na{};
            na.x = bx.view(); na.w = bwn.view(); na.y = nrm_r.view(); na.rows = rows; na.n_seg = HC; na.seg_len = D;
            na.w_len = W; na.add_one = true; na.eps = 1e-6f;
            Status qst = K().rmsnorm(s, na);
            if (!qst.ok()) return qst;
            qst = f8r::quantize_bf16_to_fp8_row(s, nrm_r.view(), fp8_r.view(), xs_r.view(), rows, W);
            if (!qst.ok()) return qst;
            Bf16GemvArgs ga{};
            ga.x = nrm_r.view(); ga.w = bwi.view(); ga.y = inj_r.view(); ga.rows = rows; ga.n = HC; ga.k = W;
            return K().bf16_gemv(s, ga);
        });
        check(st.ok() && hf_st.ok() && handled && guards_ok(nrm_f) && guards_ok(fp8_f) && guards_ok(inj_f),
              "P16a rows=%u handled (%s / %s)", rows, st.message.c_str(), hf_st.message.c_str());
        if (st.ok() && handled) {
            size_t nrm_diff = 0u, fp8_diff = 0u, xs_diff = 0u;
            double max_nrm_rel = 0.0, max_inj_rel = 0.0;
            const uint16_t* nf = nrm_f.as<uint16_t>();
            const uint16_t* nr = nrm_r.as<uint16_t>();
            for (size_t i = 0u; i < size_t(rows) * W; ++i) {
                nrm_diff += (nf[i] != nr[i]);
                fp8_diff += (fp8_f.as<uint8_t>()[i] != fp8_r.as<uint8_t>()[i]);
                const float r = std::fabs(bf2f(nr[i]));
                const float d = std::fabs(bf2f(nf[i]) - bf2f(nr[i]));
                max_nrm_rel   = std::max(max_nrm_rel, double(d) / std::max<double>(r, 1.0));
            }
            for (uint32_t i = 0u; i < rows; ++i) {
                xs_diff += (xs_f.as<float>()[i] != xs_r.as<float>()[i]);
            }
            for (size_t i = 0u; i < size_t(rows) * HC; ++i) {
                const float a = bf2f(inj_f.as<uint16_t>()[i]);
                const float b = bf2f(inj_r.as<uint16_t>()[i]);
                max_inj_rel   = std::max(max_inj_rel, std::fabs(double(a) - double(b)) / std::max<double>(std::fabs(b), 1.0));
            }
            check(max_nrm_rel <= 1e-2 && max_inj_rel <= 1e-2 && fp8_diff <= size_t(rows) * W / 50u,
                  "P16a rows=%u parity: nrm_diff=%zu (rel=%.2e) fp8_diff=%zu xs_diff=%zu inj_rel=%.2e",
                  rows, nrm_diff, max_nrm_rel, fp8_diff, xs_diff, max_inj_rel);
        }
    }

    // P16a stress: rows=1024 (high CTA concurrency across 48 SMs), 8 repeated runs must be 0-bit identical for both
    // has_inj=false and has_inj=true, and match unfused rmsnorm + quant + bf16_gemv (catches SMEM WAR races on Stream 3).
    for (bool has_inj : {false, true}) {
        const uint32_t rows = 1024u, D = 2048u, HC = 4u, W = HC * D;
        const Buf bx  = upload(rand_bf16(size_t(rows) * W, -1.5f, 1.5f));
        const Buf bwn = upload(rand_bf16(W, -0.5f, 0.5f));
        const Buf bwi = upload(rand_bf16(size_t(HC) * W, -0.25f, 0.25f));

        const Buf nrm0 = make_buf(uint64_t(rows) * W * 2u);
        const Buf fp80 = make_buf(uint64_t(rows) * W);
        const Buf xs0  = make_buf(uint64_t(rows) * 4u);
        const Buf inj0 = make_buf(uint64_t(rows) * HC * 2u);

        const Buf nrm_cur = make_buf(uint64_t(rows) * W * 2u);
        const Buf fp8_cur = make_buf(uint64_t(rows) * W);
        const Buf xs_cur  = make_buf(uint64_t(rows) * 4u);
        const Buf inj_cur = make_buf(uint64_t(rows) * HC * 2u);

        const Buf nrm_r = make_buf(uint64_t(rows) * W * 2u);
        const Buf fp8_r = make_buf(uint64_t(rows) * W);
        const Buf xs_r  = make_buf(uint64_t(rows) * 4u);
        const Buf inj_r = make_buf(uint64_t(rows) * HC * 2u);

        auto run_once = [&](const Buf& nr, const Buf& fp, const Buf& xs, const Buf& ij, bool* h_out, Status* hs) {
            return run_frame([&](CudaStream& s) {
                f8r::HcNormQuantInjArgs ha{};
                ha.x = bx.view(); ha.w_norm = bwn.view(); ha.w_inj = bwi.view();
                ha.normed = nr.view(); ha.x_fp8 = fp.view(); ha.x_scale = xs.view(); ha.inj_raw = ij.view();
                ha.rows = rows; ha.d_model = D; ha.hc_count = HC; ha.eps = 1e-6f; ha.has_inj = has_inj;
                *h_out = f8r::hc_norm_quant_inj(s, ha, hs);
                return *hs;
            });
        };

        bool   h0 = false;
        Status s0, hst0;
        s0 = run_once(nrm0, fp80, xs0, inj0, &h0, &hst0);
        const Status sref = run_frame([&](CudaStream& s) {
            RmsNormArgs na{};
            na.x = bx.view(); na.w = bwn.view(); na.y = nrm_r.view(); na.rows = rows; na.n_seg = HC; na.seg_len = D;
            na.w_len = W; na.add_one = true; na.eps = 1e-6f;
            Status qst = K().rmsnorm(s, na);
            if (!qst.ok()) return qst;
            qst = f8r::quantize_bf16_to_fp8_row(s, nrm_r.view(), fp8_r.view(), xs_r.view(), rows, W);
            if (!qst.ok() || !has_inj) return qst;
            Bf16GemvArgs ga{};
            ga.x = nrm_r.view(); ga.w = bwi.view(); ga.y = inj_r.view(); ga.rows = rows; ga.n = HC; ga.k = W;
            return K().bf16_gemv(s, ga);
        });

        size_t det_diff = 0u;
        bool   ok_rep   = s0.ok() && sref.ok() && hst0.ok() && h0;
        for (int rep = 1; rep < 8 && ok_rep; ++rep) {
            bool   hr = false;
            Status hsr;
            const Status sr = run_once(nrm_cur, fp8_cur, xs_cur, inj_cur, &hr, &hsr);
            ok_rep = ok_rep && sr.ok() && hsr.ok() && hr;
            if (!ok_rep) break;
            for (size_t i = 0u; i < size_t(rows) * W; ++i) {
                det_diff += (nrm_cur.as<uint16_t>()[i] != nrm0.as<uint16_t>()[i]);
                det_diff += (fp8_cur.as<uint8_t>()[i] != fp80.as<uint8_t>()[i]);
            }
            for (uint32_t i = 0u; i < rows; ++i) {
                det_diff += (xs_cur.as<float>()[i] != xs0.as<float>()[i]);
            }
            if (has_inj) {
                for (size_t i = 0u; i < size_t(rows) * HC; ++i) {
                    det_diff += (inj_cur.as<uint16_t>()[i] != inj0.as<uint16_t>()[i]);
                }
            }
        }
        double max_nrm_rel = 0.0, max_inj_rel = 0.0;
        if (ok_rep) {
            const uint16_t* nf = nrm0.as<uint16_t>();
            const uint16_t* nr = nrm_r.as<uint16_t>();
            for (size_t i = 0u; i < size_t(rows) * W; ++i) {
                const double r = std::max<double>(std::fabs(bf2f(nr[i])), 1.0);
                max_nrm_rel    = std::max(max_nrm_rel, std::fabs(bf2f(nf[i]) - bf2f(nr[i])) / r);
            }
            if (has_inj) {
                for (size_t i = 0u; i < size_t(rows) * HC; ++i) {
                    const double b = bf2f(inj_r.as<uint16_t>()[i]);
                    max_inj_rel    = std::max(max_inj_rel, std::fabs(bf2f(inj0.as<uint16_t>()[i]) - b) /
                                                               std::max<double>(std::fabs(b), 1.0));
                }
            }
        }
        check(ok_rep && det_diff == 0u && max_nrm_rel <= 1e-2 && (!has_inj || max_inj_rel <= 1e-2) &&
                  guards_ok(nrm0) && guards_ok(fp80) && guards_ok(xs0) && (!has_inj || guards_ok(inj0)),
              "P16a stress rows=1024 has_inj=%d: 8x_det_diff=%zu nrm_rel=%.2e inj_rel=%.2e",
              int(has_inj), det_diff, max_nrm_rel, max_inj_rel);
    }

    // P16b: qw4_fp8row_epilogue_hc_mix_vec8 (hw.up + hc_mix) vs unfused fp8row_gemm_mma + hc_mix_vec8
    for (uint32_t rows : {32u, 64u, 256u}) {
        const uint32_t D = 2048u, HC = 4u, W = HC * D, Rk = 256u;
        const Buf bha   = upload(rand_bf16(size_t(rows) * Rk, -1.0f, 1.0f));
        const Buf bnrm  = upload(rand_bf16(size_t(rows) * W, -1.0f, 1.0f));
        std::vector<uint8_t> hw(size_t(W) * Rk);
        for (size_t i = 0u; i < hw.size(); ++i) hw[i] = static_cast<uint8_t>((g_rng.next() & 0x3Fu) | 0x20u);
        const Buf bw   = upload(hw);
        const Buf brs  = upload(rand_f32(W, 0.01f, 0.25f));
        const Buf bxq  = make_buf(uint64_t(rows) * Rk);
        const Buf bxs  = make_buf(uint64_t(rows) * 4u);
        const Buf braw = make_buf(uint64_t(rows) * W * 4u);
        const Buf bhu  = make_buf(uint64_t(rows) * W * 2u);
        const Buf out_f = make_buf(uint64_t(rows) * D * 2u);
        const Buf out_r = make_buf(uint64_t(rows) * D * 2u);

        bool   h_fuse = false, h_ref = false;
        Status ef, er;
        const Status st = run_frame([&](CudaStream& s) {
            f8r::Fp8RowGemvArgs fa{};
            fa.x = bha.view(); fa.w = bw.view(); fa.row_scale = brs.view();
            fa.x_fp8 = bxq.view(); fa.x_scale = bxs.view(); fa.raw_f32 = braw.view();
            fa.rows = rows; fa.n = W; fa.k = Rk;
            fa.hc_mix_fuse = true; fa.hc_mix_normed = bnrm.view(); fa.hc_mix_out = out_f.view();
            fa.hc_mix_d_model = D; fa.hc_mix_count = HC;
            h_fuse = f8r::fp8row_gemm_mma(s, fa, &ef);
            if (!ef.ok()) return ef;

            f8r::Fp8RowGemvArgs ra = fa;
            ra.hc_mix_fuse = false; ra.y = bhu.view();
            h_ref = f8r::fp8row_gemm_mma(s, ra, &er);
            if (!er.ok()) return er;
            HcReadArgs ha{};
            ha.normed = bnrm.view(); ha.u = bhu.view(); ha.x_in = out_r.view();
            ha.d = bha.view(); ha.a = bha.view(); ha.has_inj = false;
            ha.rows = rows; ha.d_model = D; ha.hc_count = HC; ha.rank = Rk;
            return K().hc_mix(s, ha);
        });
        check(st.ok() && ef.ok() && er.ok() && h_fuse && h_ref && guards_ok(out_f) && guards_ok(braw),
              "P16b rows=%u handled (st=%s ef=%s er=%s hf=%d hr=%d)", rows, st.message.c_str(), ef.message.c_str(),
              er.message.c_str(), int(h_fuse), int(h_ref));
        if (st.ok() && h_fuse && h_ref) {
            size_t diff = 0u;
            const uint16_t* o1 = out_f.as<uint16_t>();
            const uint16_t* o2 = out_r.as<uint16_t>();
            for (size_t i = 0u; i < size_t(rows) * D; ++i) {
                diff += (o1[i] != o2[i]);
            }
            check(diff == 0u, "P16b rows=%u fused hw.up+hc_mix == unfused (0-bit, diff=%zu)", rows, diff);
        }
    }
}

// =================================================================================================================
// P17: v0.16 multi-row union sparse QSA prefill (BR=2) vs BR=1 + exact attn_ref + LOCAL: 0
// =================================================================================================================
void prop_v16_qsa_union() {
    section("P17 v0.16 multi-row union sparse QSA prefill (BR=2): parity vs BR=1 & attn_ref + LOCAL: 0");
    uint32_t     mx = 999u, nk = 0u;
    const Status lst = pf::detail::qsa_prefill_v16_local_bytes_for_test(&mx, &nk);
    check(lst.ok() && nk == 3u && mx == 0u,
          "P17 qsa union kernels (%u kernels): max localSizeBytes = %u (LOCAL: 0) (%s)", nk, mx, lst.message.c_str());

    const char*       prev_u  = std::getenv(pf::kQsaUnionDisableEnv);
    const std::string sav_u   = prev_u ? prev_u : "";
    const bool        had_u   = prev_u != nullptr;

    unsetenv(pf::kQsaUnionDisableEnv);
    const bool u_on0 = pf::qsa_union_enabled();
    setenv(pf::kQsaUnionDisableEnv, "1", 1);
    const bool u_off1 = !pf::qsa_union_enabled();
    unsetenv(pf::kQsaUnionDisableEnv);
    check(u_on0 && u_off1 && pf::qsa_union_enabled(), "P17 STATOR_NO_V16_QSA_UNION live toggle works");

    struct Case {
        uint32_t pos0, rows, hd, hk, budget, pt;
    };
    static constexpr Case kCases[] = {
        {0u, 8u, 256u, 2u, 64u, 32u},     // pos0 % 4 == 0, n_keys == 0 edge case inside block 0
        {5u, 9u, 256u, 2u, 128u, 64u},    // pos0 % 4 == 1, odd tail
        {126u, 13u, 128u, 2u, 64u, 32u},  // pos0 % 4 == 2, hd=128
        {2047u, 17u, 256u, 2u, 512u, 64u},// pos0 % 4 == 3, Qwen4 exact geometry (G=8, Hk=2, bg=512)
        {4096u, 64u, 256u, 2u, 512u, 64u},// full 64-row sparse chunk
    };

    auto make_distinct_sparse = [&](uint32_t pos0, uint32_t rows, uint32_t hd, uint32_t H, uint32_t hk,
                                    uint32_t budget, uint32_t pt, bool dirty) {
        Attn f = make_sparse_tc_attn(hd, H, hk, pt, pos0, rows, budget, false);
        std::vector<int32_t>  sel(size_t(rows) * budget, -1);
        std::vector<uint32_t> cnt(rows, 0u);
        for (uint32_t r = 0u; r < rows; ++r) {
            const uint32_t t  = pos0 + r;
            const uint32_t cg = (t + 1u) / 4u;
            if (dirty && r == 0u && cg > 0u && (t + 1u) == 4u * cg) {
                cnt[r] = 0u;
                continue;
            }
            const uint32_t k_avail = std::min(cg, budget);
            std::vector<int32_t> pool(cg);
            for (uint32_t i = 0u; i < cg; ++i) pool[i] = int32_t(i);
            for (uint32_t i = 0u; i < k_avail; ++i) {
                const uint32_t j = i + g_rng.below(cg - i);
                std::swap(pool[i], pool[j]);
                sel[size_t(r) * budget + i] = pool[i];
            }
            if (dirty && budget > k_avail && g_rng.below(2u) == 0u) {
                sel[size_t(r) * budget + k_avail] = -1;
                cnt[r] = budget;
            } else {
                cnt[r] = k_avail;
            }
        }
        f.sel  = upload(sel);
        f.scnt = upload(cnt);
        return f;
    };

    for (size_t ci = 0u; ci < sizeof(kCases) / sizeof(kCases[0]); ++ci) {
        const Case& c  = kCases[ci];
        const uint32_t H = 8u * c.hk;
        const Attn     f = make_distinct_sparse(c.pos0, c.rows, c.hd, H, c.hk, c.budget, c.pt, true);
        const uint64_t ob = uint64_t(c.rows) * H * c.hd * 2u;
        const uint32_t bg = f.budget;
        const uint32_t max_blk = (c.rows + 1u) / 2u;
        const uint32_t max_entries = max_blk * 2u * (bg + 1u);
        const Buf      ug = make_buf(uint64_t(max_entries) * 4u);
        const Buf      um = make_buf(uint64_t(max_entries));
        const Buf      uc = make_buf(uint64_t(max_blk) * 4u);
        const pf::QsaUnionScratch usc{ug.view(), um.view(), uc.view()};

        Buf out_br1 = make_buf(ob), out_br2 = make_buf(ob);

        setenv(pf::kQsaUnionDisableEnv, "1", 1);
        Status e1;
        bool   tk1 = false;
        const Status s1 = run_frame([&](CudaStream& s) {
            tk1 = pf::prefill_qsa_attn(s, attn_args(f, out_br1, 0u, c.rows), &e1, &usc);
            return e1;
        });
        unsetenv(pf::kQsaUnionDisableEnv);

        Status e2;
        bool   tk2 = false;
        const Status s2 = run_frame([&](CudaStream& s) {
            tk2 = pf::prefill_qsa_attn(s, attn_args(f, out_br2, 0u, c.rows), &e2, &usc);
            return e2;
        });

        check(s1.ok() && s2.ok() && tk1 && tk2 && e1.ok() && e2.ok() &&
                  guards_ok(out_br1) && guards_ok(out_br2) && guards_ok(ug) && guards_ok(um) && guards_ok(uc),
              "P17[%zu] pos0=%u rows=%u hd=%u bg=%u ok (e1=%s e2=%s)", ci, c.pos0, c.rows, c.hd, c.budget,
              e1.message.c_str(), e2.message.c_str());

        if (s1.ok() && s2.ok() && tk1 && tk2) {
            tol_qsa_tc(fmt("P17[%zu] br2 vs br1", ci), out_br2.as<uint16_t>(), out_br1.as<uint16_t>(),
                       size_t(c.rows) * H * c.hd);
        }
        if (ci > 0u) {
            const Attn fc = make_distinct_sparse(c.pos0, c.rows, c.hd, H, c.hk, c.budget, c.pt, false);
            Buf        oc2 = make_buf(ob), oref = make_buf(ob);
            Status     ec2;
            bool       tc2 = false;
            const Status sc2 = run_frame([&](CudaStream& s) {
                tc2 = pf::prefill_qsa_attn(s, attn_args(fc, oc2, 0u, c.rows), &ec2, &usc);
                return ec2;
            });
            const Status scr = run_frame([&](CudaStream& s) { return K().attn_ref(s, attn_args(fc, oref, 0u, c.rows)); });
            check(sc2.ok() && scr.ok() && tc2 && ec2.ok(),
                  "P17[%zu] clean union vs attn_ref launch ok (%s)", ci, ec2.message.c_str());
            if (sc2.ok() && scr.ok() && tc2) {
                tol_qsa_tc(fmt("P17[%zu] clean br2 vs attn_ref", ci), oc2.as<uint16_t>(), oref.as<uint16_t>(),
                           size_t(c.rows) * H * c.hd);
            }
        }
    }

    if (had_u) setenv(pf::kQsaUnionDisableEnv, sav_u.c_str(), 1);
    else unsetenv(pf::kQsaUnionDisableEnv);
}

// =================================================================================================================
// P17_qsa: v0.17 QSA (ROW512 block invariance, TAIL_FAST)
// =================================================================================================================
struct EnvGuard {
    const char* name;
    bool        had;
    std::string saved;
    explicit EnvGuard(const char* n) : name(n), had(std::getenv(n) != nullptr), saved(had ? std::getenv(n) : "") {}
    ~EnvGuard() {
        if (had) {
            setenv(name, saved.c_str(), 1);
        } else {
            unsetenv(name);
        }
    }
};

struct QsaScratch {
    uint32_t            n_blks;
    uint32_t            u_stride;
    Buf                 ug, um, uc;
    pf::QsaUnionScratch view;
    QsaScratch(uint32_t rows, uint32_t bg)
        : n_blks((rows + 1u) / 2u), u_stride(2u * (bg + 1u)),
          ug(make_buf(uint64_t(n_blks) * u_stride * 4u)), um(make_buf(uint64_t(n_blks) * u_stride)),
          uc(make_buf(uint64_t(n_blks) * 4u)),
          view{ug.view(), um.view(), uc.view()} {}
    bool guards() const { return guards_ok(ug) && guards_ok(um) && guards_ok(uc); }
};

void prop_v17_qsa() {
    section("P17_qsa v0.17 QSA: ROW512 invariance, TAIL_FAST");
    EnvGuard g_row(pf::kQsaRow512DisableEnv), g_tail(pf::kQsaTailFastDisableEnv), g_un(pf::kQsaUnionDisableEnv);
    unsetenv(pf::kQsaRow512DisableEnv);
    unsetenv(pf::kQsaTailFastDisableEnv);
    unsetenv(pf::kQsaUnionDisableEnv);

    // 5. Live flag re-read.
    {
        bool ok = pf::qsa_row512_enabled() && pf::qsa_tail_fast_enabled();
        const char* names[2] = {pf::kQsaRow512DisableEnv, pf::kQsaTailFastDisableEnv};
        for (const char* n : names) {
            setenv(n, "1", 1);
            const int off = int(!pf::qsa_row512_enabled()) + int(!pf::qsa_tail_fast_enabled());
            unsetenv(n);
            ok = ok && off == 1 && pf::qsa_row512_enabled() && pf::qsa_tail_fast_enabled();
        }
        check(ok, "P17_qsa STATOR_NO_V17_QSA_{ROW512,TAIL_FAST} live re-read (each flag toggles independently)");
    }

    static constexpr uint32_t kPts[]     = {16u, 32u, 64u, 256u};
    static constexpr uint32_t kBudgets[] = {16u, 64u, 128u, 512u};

    // 1. ROW512 block-size invariance: one big call (512-row block) vs 64-row blocks (ROW512=1).
    // The r0 loop lives in qwen4_graph.cpp; blocks are even multiples of 64 so BR=2 pairs never straddle them.
    // v0.16 qw4_qsa_build_union emits union groups via atomicAdd compaction (non-deterministic reduction order), so
    // BR=2 union is verified within tol_qsa_tc and BR=1 (STATOR_NO_V16_QSA_UNION=1) is verified 0-bit identical.
    for (uint32_t ci = 0u; ci < 10u; ++ci) {
        const uint32_t hd = 256u, hk = 2u, H = 16u;
        const uint32_t rows = ci == 0u ? 1024u : (ci == 1u ? pf::kTcMinRows : g_rng.range(pf::kTcMinRows, 1024u));
        const uint32_t pos0 = (ci % 2u == 0u) ? g_rng.below(4096u) : (g_rng.below(2048u) | 1u); // odd on odd ci
        const uint32_t bg   = kBudgets[g_rng.below(4u)];
        const uint32_t pt   = kPts[g_rng.below(4u)];
        const Attn     f    = make_sparse_tc_attn(hd, H, hk, pt, pos0, rows, bg, true); // -1/oob/dup/partial/empty
        const uint64_t ob   = uint64_t(rows) * H * hd * 2u;
        Buf            o_big = make_buf(ob), o_blk = make_buf(ob);
        Buf            o_big_b1 = make_buf(ob), o_blk_b1 = make_buf(ob);
        QsaScratch     scr(rows, bg);
        Status         e1, e2, e3, e4;
        bool           t1 = false, t2 = true, t3 = false, t4 = true;
        const Status   s1 = run_frame([&](CudaStream& s) {
            unsetenv(pf::kQsaUnionDisableEnv);
            unsetenv(pf::kQsaRow512DisableEnv);
            t1 = pf::prefill_qsa_attn(s, attn_args(f, o_big, 0u, rows), &e1, &scr.view);
            return e1;
        });
        const Status s2 = run_frame([&](CudaStream& s) {
            unsetenv(pf::kQsaUnionDisableEnv);
            setenv(pf::kQsaRow512DisableEnv, "1", 1);
            Status e;
            for (uint32_t r0 = 0u; r0 < rows; r0 += kQsaRowBlock) {
                const uint32_t n = std::min(kQsaRowBlock, rows - r0);
                t2 = pf::prefill_qsa_attn(s, attn_args(f, o_blk, r0, n), &e, &scr.view) && t2;
                if (!e.ok()) {
                    break;
                }
            }
            unsetenv(pf::kQsaRow512DisableEnv);
            e2 = e;
            return e;
        });
        const Status s3 = run_frame([&](CudaStream& s) {
            setenv(pf::kQsaUnionDisableEnv, "1", 1);
            unsetenv(pf::kQsaRow512DisableEnv);
            t3 = pf::prefill_qsa_attn(s, attn_args(f, o_big_b1, 0u, rows), &e3, &scr.view);
            unsetenv(pf::kQsaUnionDisableEnv);
            return e3;
        });
        const Status s4 = run_frame([&](CudaStream& s) {
            setenv(pf::kQsaUnionDisableEnv, "1", 1);
            setenv(pf::kQsaRow512DisableEnv, "1", 1);
            Status e;
            for (uint32_t r0 = 0u; r0 < rows; r0 += kQsaRowBlock) {
                const uint32_t n = std::min(kQsaRowBlock, rows - r0);
                t4 = pf::prefill_qsa_attn(s, attn_args(f, o_blk_b1, r0, n), &e, &scr.view) && t4;
                if (!e.ok()) {
                    break;
                }
            }
            unsetenv(pf::kQsaRow512DisableEnv);
            unsetenv(pf::kQsaUnionDisableEnv);
            e4 = e;
            return e;
        });
        // A trailing sub-threshold block (0 < rows % 64 < kTcMinRows) declines TC in prefill_qsa_attn: skip compare there.
        const uint32_t tail_blk = rows % kQsaRowBlock;
        const bool     lone_row = (tail_blk != 0u) && (tail_blk < pf::kTcMinRows);
        check(s1.ok() && s2.ok() && s3.ok() && s4.ok() && t1 && (t2 || lone_row) && t3 && (t4 || lone_row) &&
                  guards_ok(o_big) && guards_ok(o_blk) && guards_ok(o_big_b1) && guards_ok(o_blk_b1) && scr.guards(),
              "P17_qsa ROW512[%u] rows=%u pos0=%u bg=%u pt=%u launches ok (%s %s %s %s)", ci, rows, pos0, bg, pt,
              e1.message.c_str(), e2.message.c_str(), e3.message.c_str(), e4.message.c_str());
        if (s1.ok() && s2.ok() && t1 && t2 && !lone_row) {
            tol_qsa_tc(fmt("P17_qsa ROW512[%u] union 512 vs 64", ci), o_big.as<uint16_t>(), o_blk.as<uint16_t>(),
                       size_t(ob / 2u));
        }
        if (s3.ok() && s4.ok() && t3 && t4 && !lone_row) {
            check(same(o_big_b1, o_blk_b1, ob), "P17_qsa ROW512[%u] br1 512-row block == 64-row blocks (0-bit)", ci);
        }
    }

    // 2. Reference parity vs qw4_qsa_attn_prefill_tc<true> (BR=1, union disabled) <= 1 bf16 ulp; empty -> 0.
    // Note: qw4_qsa_build_union deduplicates sel while BR=1 sums duplicates, so use distinct groups (matching topk).
    for (uint32_t ci = 0u; ci < 8u; ++ci) {
        const uint32_t hd = 256u, hk = 2u, H = 16u;
        const uint32_t rows  = ci == 0u ? pf::kTcMinRows : g_rng.range(pf::kTcMinRows, 130u);
        const uint32_t pos0  = (ci % 2u) ? (g_rng.below(3000u) | 1u) : g_rng.below(3000u);
        const uint32_t bg    = kBudgets[g_rng.below(4u)];
        const uint32_t pt    = kPts[g_rng.below(4u)];
        const bool     empty = ci == 7u;
        Attn           f     = make_sparse_tc_attn(hd, H, hk, pt, pos0, rows, bg, false);
        {
            std::vector<int32_t>  sel(size_t(rows) * bg, -1);
            std::vector<uint32_t> cnt(rows, 0u);
            if (!empty) {
                for (uint32_t r = 0u; r < rows; ++r) {
                    const uint32_t t  = pos0 + r;
                    const uint32_t cg = (t + 1u) / 4u;
                    if (ci == 0u && r == 0u && cg > 0u && (t + 1u) == 4u * cg) {
                        cnt[r] = 0u;
                        continue;
                    }
                    const uint32_t k_avail = std::min(cg, bg);
                    std::vector<int32_t> pool(cg);
                    for (uint32_t i = 0u; i < cg; ++i) pool[i] = int32_t(i);
                    for (uint32_t i = 0u; i < k_avail; ++i) {
                        const uint32_t j = i + g_rng.below(cg - i);
                        std::swap(pool[i], pool[j]);
                        sel[size_t(r) * bg + i] = pool[i];
                    }
                    if (bg > k_avail && g_rng.below(2u) == 0u) {
                        sel[size_t(r) * bg + k_avail] = -1;
                        cnt[r] = bg;
                    } else {
                        cnt[r] = k_avail;
                    }
                }
            }
            f.sel  = upload(sel);
            f.scnt = upload(cnt);
        }
        const uint64_t ob = uint64_t(rows) * H * hd * 2u;
        Buf            o_un = make_buf(ob), o_ref = make_buf(ob);
        QsaScratch     scr(rows, bg);
        Status         e1, e2;
        bool          t1 = false, t2 = false;
        const Status  s1 = run_frame([&](CudaStream& s) {
            t1 = pf::prefill_qsa_attn(s, attn_args(f, o_un, 0u, rows), &e1, &scr.view);
            return e1;
        });
        setenv(pf::kQsaUnionDisableEnv, "1", 1);
        const Status s2 = run_frame([&](CudaStream& s) {
            t2 = pf::prefill_qsa_attn(s, attn_args(f, o_ref, 0u, rows), &e2, &scr.view);
            return e2;
        });
        unsetenv(pf::kQsaUnionDisableEnv);
        check(s1.ok() && s2.ok() && t1 && t2 && guards_ok(o_un) && guards_ok(o_ref) && scr.guards(),
              "P17_qsa ref[%u] rows=%u pos0=%u bg=%u pt=%u %s: launch ok (%s %s)", ci, rows, pos0, bg, pt,
              empty ? "EMPTY" : "", e1.message.c_str(), e2.message.c_str());
        if (s1.ok() && s2.ok() && t1 && t2) {
            tol_qsa_tc(fmt("P17_qsa ref[%u] union vs br1", ci), o_un.as<uint16_t>(), o_ref.as<uint16_t>(),
                       size_t(ob / 2u));
        }
        if (empty && s1.ok()) {
            const uint16_t* o  = o_un.as<uint16_t>();
            size_t          nz = 0u;
            for (uint32_t r = 0u; r < rows; ++r) {
                if (((pos0 + r + 1u) % 4u) != 0u) continue; // tail group still attends when (t+1)%4 != 0
                const size_t base = size_t(r) * H * hd;
                for (size_t j = 0u; j < size_t(H) * hd; ++j) {
                    nz += ((o[base + j] & 0x7FFFu) != 0u) ? 1u : 0u; // +-0 ok; NaN / garbage not
                }
            }
            check(nz == 0u, "P17_qsa ref[%u] empty tail-aligned rows -> 0, not NaN (nonzero=%zu)", ci, nz);
        }
    }

    // 3. tail_commit bitwise parity TAIL_FAST=1 (full loop) vs ON, pos0 in [0, 8), accepted incl. 4096.
    {
        static constexpr uint32_t   kAcc[] = {1u, 2u, 3u, 4u, 5u, 63u, 4096u};
        const std::vector<uint16_t> kv     = rand_bf16(size_t(4096u) * 128u, -2.0f, 2.0f);
        const std::vector<uint16_t> t0     = rand_bf16(size_t(4u) * 128u, -2.0f, 2.0f);
        const Buf                   kr     = upload(kv);
        bool                        ok     = true;
        size_t                      n      = 0u;
        for (uint32_t pos0 = 0u; pos0 < 8u; ++pos0) {
            for (const uint32_t acc : kAcc) {
                const Buf t_on = upload(t0), t_off = upload(t0);
                auto      launch = [&](const Buf& t) {
                    return run_frame([&](CudaStream& s) {
                        QsaTailCommitArgs a{};
                        a.k_rows   = kr.view();
                        a.tail     = t.view();
                        a.pos0     = pos0;
                        a.accepted = acc;
                        return K().qsa_tail_commit(s, a);
                    });
                };
                unsetenv(pf::kQsaTailFastDisableEnv);
                const Status s_on = launch(t_on);
                setenv(pf::kQsaTailFastDisableEnv, "1", 1);
                const Status s_off = launch(t_off);
                unsetenv(pf::kQsaTailFastDisableEnv);
                std::vector<uint16_t> want(t0); // host oracle: last writer per ring slot
                for (uint32_t i = 0; i < acc; ++i) {
                    std::memcpy(want.data() + size_t((pos0 + i) % 4u) * 128u, kv.data() + size_t(i) * 128u, 256u);
                }
                const bool good = s_on.ok() && s_off.ok() && same(t_on, t_off, 4u * 128u * 2u) &&
                                  std::memcmp(t_on.as<uint8_t>(), want.data(), want.size() * 2u) == 0 &&
                                  guards_ok(t_on) && guards_ok(t_off);
                ok = ok && good;
                ++n;
                if (!good) {
                    check(false, "P17_qsa tail_commit pos0=%u accepted=%u: FAST != full loop / oracle", pos0, acc);
                }
            }
        }
        check(ok, "P17_qsa tail_commit TAIL_FAST ON == STATOR_NO_V17_QSA_TAIL_FAST=1 == host oracle (0-bit, %zu cases)",
              n);
    }
}

// =================================================================================================================
// P20: v0.20 GDN prefill V2 (STATOR_NO_V20_GDN_PREFILL_V2): BF16-packed work slab + cp.async scan (accuracy, V2 with
// FP32 U BITWISE == V1, NaN-poisoned work, canaries, in-place / split / misaligned-work fallback), and 0-bit
// qw4_gdn_rmsnorm_gated_v20 parity with the exact baseline.
// =================================================================================================================
constexpr uint32_t kNanBits = 0x7FC00000u;

void fill_nan(const Buf& b) {
    for (uint64_t i = 0; i + 4u <= b.bytes; i += 4u) {
        std::memcpy(b.as<uint8_t>() + i, &kNanBits, 4);
    }
}

void fill_bytes(const Buf& b, uint8_t v) {
    std::memset(b.as<uint8_t>(), v, size_t(b.bytes));
}

struct RelErr {
    double rel = 0.0, max_abs = 0.0;
    size_t nonfin = 0;
};

template <typename F> RelErr rel_err(size_t n, F&& got, const std::vector<double>& ref) {
    RelErr e;
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double gv = got(i);
        if (!std::isfinite(gv)) {
            ++e.nonfin;
            continue;
        }
        const double d = gv - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
        e.max_abs = std::max(e.max_abs, std::fabs(d));
    }
    e.rel = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
    return e;
}

// FP64 sequential Gated DeltaNet reference (contract §4): S <- e^g S; delta = (v - S^T khat) beta; S += khat (x) delta;
// o = S^T qhat. qkv BF16 [T, qs], beta / g [T, hv], S [hv, 128, 128].
void gdn_ref_host(const std::vector<uint16_t>& qkv, uint32_t qs, const std::vector<float>& beta,
                  const std::vector<float>& g, const std::vector<float>& s0, uint32_t T, uint32_t hv, uint32_t hk,
                  std::vector<double>& o, std::vector<double>& s) {
    const uint32_t D = 128u;
    s.assign(s0.begin(), s0.end());
    o.assign(size_t(T) * hv * D, 0.0);
    std::vector<double> kh(D), qh(D), kv(D), dl(D);
    for (uint32_t j = 0; j < hv; ++j) {
        const uint32_t hki  = j / std::max(hv / hk, 1u);
        const uint32_t kofs = hk * D + hki * D, qofs = hki * D, vofs = 2u * hk * D + j * D;
        double*        S    = &s[size_t(j) * D * D];
        for (uint32_t t = 0; t < T; ++t) {
            const uint16_t* row = &qkv[size_t(t) * qs];
            double          kss = 0.0, qss = 0.0;
            for (uint32_t d = 0; d < D; ++d) {
                kh[d] = bf2f(row[kofs + d]);
                qh[d] = bf2f(row[qofs + d]);
                kss += kh[d] * kh[d];
                qss += qh[d] * qh[d];
            }
            const double rk = 1.0 / std::sqrt(kss + 1e-6), rq = 1.0 / std::sqrt(qss + 1e-6) * 0.08838834764831845;
            for (uint32_t d = 0; d < D; ++d) {
                kh[d] *= rk;
                qh[d] *= rq;
            }
            const double dec = std::exp(double(g[size_t(t) * hv + j]));
            const double b   = double(beta[size_t(t) * hv + j]);
            std::fill(kv.begin(), kv.end(), 0.0);
            for (uint32_t d = 0; d < D; ++d) {
                for (uint32_t v = 0; v < D; ++v) {
                    S[d * D + v] *= dec;
                    kv[v] += S[d * D + v] * kh[d];
                }
            }
            for (uint32_t v = 0; v < D; ++v) {
                dl[v] = (double(bf2f(row[vofs + v])) - kv[v]) * b;
            }
            double* orow = &o[(size_t(t) * hv + j) * D];
            for (uint32_t d = 0; d < D; ++d) {
                for (uint32_t v = 0; v < D; ++v) {
                    S[d * D + v] += kh[d] * dl[v];
                    orow[v] += S[d * D + v] * qh[d];
                }
            }
        }
    }
}

void prop_v20_gdn_prefill_v2() {
    section("P20 v0.20 GDN prefill V2 (STATOR_NO_V20_GDN_PREFILL_V2): BF16 work + cp.async scan, conv / rmsnorm 0-bit");
    EnvGuard g_v2(pf::kGdnPrefillV2DisableEnv), g_b16(pf::kGdnBf16DisableEnv), g_wa("STATOR_NO_V17_GDN_BF16WA"),
        g_fast("STATOR_NO_V11_GDN_FAST"), g_tc(pf::kTcDisableEnv), g_ch(pf::kGdnChunkTcDisableEnv);
    for (const char* n : {pf::kGdnPrefillV2DisableEnv, pf::kGdnBf16DisableEnv, "STATOR_NO_V17_GDN_BF16WA",
                          "STATOR_NO_V11_GDN_FAST", pf::kTcDisableEnv, pf::kGdnChunkTcDisableEnv}) {
        unsetenv(n);
    }

    // P20a: kernel attributes (LOCAL: 0, REG <= 128, static SMEM <= 48 KiB, scan 3 blocks / SM, prep 2 blocks / SM).
    {
        pf::detail::GdnV20Attrs at{};
        const Status            st = pf::detail::gdn_v20_attrs_for_test(&at);
        check(st.ok() && at.n_kernels == 4u && at.max_local == 0u && at.max_regs <= 128u && at.max_smem <= 49152u &&
                  at.scan_blocks >= 3u && at.prep_blocks >= 2u,
              "P20a qw4_gdn_chunk_{prep,scan}_v20 x2: LOCAL=%u REG=%u SMEM prep=%u scan=%u blocks/SM prep=%u scan=%u (%s)",
              at.max_local, at.max_regs, at.prep_smem, at.scan_smem, at.prep_blocks, at.scan_blocks,
              st.message.c_str());
        uint32_t     ml = 999u, mr = 999u, nk = 0u;
        const Status se = pf::detail::gdn_exact_v20_attrs_for_test(&ml, &mr, &nk);
        check(se.ok() && nk == 1u && ml == 0u && mr <= 128u,
              "P20a qw4_gdn_rmsnorm_gated_v20: LOCAL=%u REG=%u (%s)", ml, mr,
              se.message.c_str());
    }

    // P20b: live env toggle (re-read on every call).
    {
        const bool on0 = pf::gdn_prefill_v2_enabled();
        setenv(pf::kGdnPrefillV2DisableEnv, "1", 1);
        const bool off1 = !pf::gdn_prefill_v2_enabled();
        setenv(pf::kGdnPrefillV2DisableEnv, "0", 1);
        const bool on2 = pf::gdn_prefill_v2_enabled();
        setenv(pf::kGdnPrefillV2DisableEnv, "true", 1);
        const bool off3 = !pf::gdn_prefill_v2_enabled();
        unsetenv(pf::kGdnPrefillV2DisableEnv);
        check(on0 && off1 && on2 && off3 && pf::gdn_prefill_v2_enabled(),
              "P20b STATOR_NO_V20_GDN_PREFILL_V2 live toggle (unset/0 = V2, 1/true = V1)");
    }

    // P20c: full chunk prep + scan pipeline, V1 (env=1) vs V2 (env=0) vs V2 with FP32 U (test hook) vs FP64 reference.
    static constexpr uint32_t kT[] = {1u, 7u, 31u, 63u, 64u, 65u, 127u, 128u, 129u, 192u, 255u, 256u, 320u, 513u};
    for (size_t ti = 0; ti < sizeof(kT) / sizeof(kT[0]); ++ti) {
        const uint32_t T      = kT[ti];
        const uint32_t hv     = 4u;
        const uint32_t hk     = (ti % 3u == 2u) ? 4u : 2u;
        const uint32_t width  = 2u * hk * QW4_GDN_DK + hv * QW4_GDN_DV;
        const uint32_t pad    = (ti % 4u == 1u) ? 8u : ((ti % 4u == 3u) ? 3u : 0u); // 3: odd stride -> scalar qkv path
        const uint32_t qs     = width + pad;
        const uint32_t nch    = (T + QW4_GDN_CHUNK - 1u) / QW4_GDN_CHUNK;
        const size_t   sf     = size_t(hv) * QW4_GDN_DK * QW4_GDN_DV;
        const uint64_t wbytes = gdn_chunk_work_bytes(T, hv);
        const uint64_t obytes = uint64_t(T) * hv * QW4_GDN_DV * 2u;

        const std::vector<uint16_t> h_qkv  = rand_bf16(size_t(T) * qs, -0.8f, 0.8f);
        const std::vector<float>    h_beta = rand_f32(size_t(T) * hv, 0.05f, 0.95f);
        const std::vector<float>    h_g    = rand_f32(size_t(T) * hv, -1.0f, -0.01f);
        const std::vector<float>    h_s0   = rand_f32(sf, -0.25f, 0.25f);
        const Buf qkv = upload(h_qkv), beta = upload(h_beta), gg = upload(h_g), sin = upload(h_s0);
        const Buf w1 = make_buf(wbytes), w2 = make_buf(wbytes), w3 = make_buf(wbytes);
        const Buf o1 = make_buf(obytes), o2 = make_buf(obytes), o3 = make_buf(obytes);
        const Buf s1 = make_buf(sf * 4u), s2 = make_buf(sf * 4u), s3 = make_buf(sf * 4u);
        fill_nan(w1);
        fill_nan(w2);
        fill_nan(w3);
        auto args = [&](const Buf& w, const Buf& so, const Buf& o) {
            return GdnChunkArgs{qkv.view(), beta.view(), gg.view(), w.view(), sin.view(), so.view(), o.view(),
                                T, hv, hk, qs};
        };
        auto run_chunk = [&](const GdnChunkArgs& a, bool* took) {
            Status e;
            (void)run_frame([&](CudaStream& s) {
                *took = pf::prefill_gdn_chunk(s, a, &e);
                return e;
            });
            return e;
        };
        bool took1 = false, took2 = false;
        setenv(pf::kGdnPrefillV2DisableEnv, "1", 1);
        const Status e1 = run_chunk(args(w1, s1, o1), &took1);
        setenv(pf::kGdnPrefillV2DisableEnv, "0", 1);
        const Status e2 = run_chunk(args(w2, s2, o2), &took2);
        unsetenv(pf::kGdnPrefillV2DisableEnv);
        const Qw4GdnChunkParams p{T, nch, hv, hk, qs, 0u, 0u, 0u};
        const Status e3 = run_frame([&](CudaStream& s) {
            return pf::detail::launch_gdn_chunk_v20_for_test(
                s.raw_stream(), p, qkv.view().dev_ptr<const uint16_t>(), beta.view().dev_ptr<const float>(),
                gg.view().dev_ptr<const float>(), w3.view().dev_ptr<float>(), sin.view().dev_ptr<const float>(),
                s3.view().dev_ptr<float>(), o3.view().dev_ptr<uint16_t>(), false);
        });

        const bool guards = guards_ok(w1) && guards_ok(w2) && guards_ok(w3) && guards_ok(o1) && guards_ok(o2) &&
                            guards_ok(o3) && guards_ok(s1) && guards_ok(s2) && guards_ok(s3) && guards_ok(sin) &&
                            guards_ok(qkv);
        const bool sin_kept = std::memcmp(sin.as<float>(), h_s0.data(), sf * 4u) == 0;
        check(took1 && took2 && e1.ok() && e2.ok() && e3.ok() && guards && sin_kept,
              "P20c T=%u hk=%u qs=%u: V1/V2/V2(fp32 U) launched, canaries intact, state_in untouched (%s|%s|%s)", T,
              hk, qs, e1.message.c_str(), e2.message.c_str(), e3.message.c_str());
        check(same(o3, o1, obytes) && same(s3, s1, sf * 4u),
              "P20c T=%u: V2 with FP32 U is BITWISE == V1 (out + S_final; prep/scan restructure is exact)", T);

        // V2 work: every active (lower-half BF16) operand finite even though work was NaN-poisoned; upper halves of
        // the K' / Q' slabs keep the poison (packing proof, no stray writes).
        size_t bad_w = 0, kept = 0, expect_kept = 0;
        for (uint32_t c = 0; c < nch; ++c) {
            for (uint32_t j = 0; j < hv; ++j) {
                const uint8_t* slab = w2.as<uint8_t>() + (size_t(c) * hv + j) * QW4_GDN_WORK_FLOATS * 4u;
                auto chk16 = [&](uint32_t off_f, uint32_t n16) {
                    for (uint32_t i = 0; i < n16; ++i) {
                        uint16_t v;
                        std::memcpy(&v, slab + size_t(off_f) * 4u + size_t(i) * 2u, 2);
                        bad_w += ((v & 0x7F80u) == 0x7F80u) ? 1u : 0u;
                    }
                };
                chk16(QW4_GDN_WORK_KHAT, 8192u);
                chk16(QW4_GDN_WORK_QHAT, 8192u);
                chk16(QW4_GDN_WORK_U, 8192u);
                chk16(QW4_GDN_WORK_W, 8192u);
                chk16(QW4_GDN_WORK_AQK, 4096u);
                for (uint32_t i = 0; i < QW4_GDN_CHUNK; ++i) {
                    float f;
                    std::memcpy(&f, slab + size_t(QW4_GDN_WORK_GAMMA + i) * 4u, 4);
                    bad_w += std::isfinite(f) ? 0u : 1u;
                }
                for (uint32_t base : {uint32_t(QW4_GDN_WORK_KHAT), uint32_t(QW4_GDN_WORK_QHAT)}) {
                    for (uint32_t i = 4096u; i < 8192u; ++i) {
                        uint32_t u;
                        std::memcpy(&u, slab + size_t(base + i) * 4u, 4);
                        kept += (u == kNanBits) ? 1u : 0u;
                        ++expect_kept;
                    }
                }
            }
        }
        check(bad_w == 0u && kept == expect_kept,
              "P20c T=%u: V2 work active BF16 regions finite (bad=%zu), upper halves untouched (%zu/%zu)", T, bad_w,
              kept, expect_kept);

        std::vector<double> ref_o, ref_s;
        gdn_ref_host(h_qkv, qs, h_beta, h_g, h_s0, T, hv, hk, ref_o, ref_s);
        const size_t   no  = size_t(T) * hv * QW4_GDN_DV;
        const uint16_t* q1 = o1.as<uint16_t>();
        const uint16_t* q2 = o2.as<uint16_t>();
        const RelErr eo1 = rel_err(no, [&](size_t i) { return double(bf2f(q1[i])); }, ref_o);
        const RelErr eo2 = rel_err(no, [&](size_t i) { return double(bf2f(q2[i])); }, ref_o);
        const RelErr es1 = rel_err(sf, [&](size_t i) { return double(s1.as<float>()[i]); }, ref_s);
        const RelErr es2 = rel_err(sf, [&](size_t i) { return double(s2.as<float>()[i]); }, ref_s);
        std::vector<double> v1o(no), v1s(sf);
        for (size_t i = 0; i < no; ++i) v1o[i] = bf2f(q1[i]);
        for (size_t i = 0; i < sf; ++i) v1s[i] = s1.as<float>()[i];
        const RelErr d_o = rel_err(no, [&](size_t i) { return double(bf2f(q2[i])); }, v1o);
        const RelErr d_s = rel_err(sf, [&](size_t i) { return double(s2.as<float>()[i]); }, v1s);
        check(eo1.nonfin + eo2.nonfin + es1.nonfin + es2.nonfin == 0u && eo2.rel <= 2.5e-2 && es2.rel <= 2.5e-2 &&
                  eo1.rel <= 2.5e-2 && es1.rel <= 2.5e-2 && d_o.rel <= 1e-2 && d_s.rel <= 1e-2,
              "P20c T=%u: vs FP64 ref out V1=%.2e V2=%.2e, S V1=%.2e V2=%.2e; V2-V1 out=%.2e S=%.2e (max %.2e)", T,
              eo1.rel, eo2.rel, es1.rel, es2.rel, d_o.rel, d_s.rel, d_o.max_abs);

        // In-place state (state_out == state_in) is bitwise the out-of-place V2 result.
        if (T == 127u || T == 513u) {
            const Buf sip = upload(h_s0), oip = make_buf(obytes), wip = make_buf(wbytes);
            fill_nan(wip);
            GdnChunkArgs a = args(wip, sip, oip);
            a.state_in     = sip.view();
            bool         took = false;
            const Status e    = run_chunk(a, &took);
            check(took && e.ok() && same(oip, o2, obytes) && same(sip, s2, sf * 4u) && guards_ok(sip) &&
                      guards_ok(oip) && guards_ok(wip),
                  "P20c T=%u: V2 in-place state_in == state_out BITWISE == out-of-place", T);
        }
        // Split at a 64-multiple: two V2 calls carrying FP32 state are bitwise one call.
        if (T == 320u || T == 513u) {
            const uint32_t t1 = 128u, t2 = T - t1;
            const Buf      sp = upload(h_s0), osp = make_buf(obytes), wsp = make_buf(gdn_chunk_work_bytes(T, hv));
            fill_nan(wsp);
            auto part = [&](uint32_t r0, uint32_t rows) {
                GdnChunkArgs a{};
                a.qkv        = qkv.at(uint64_t(r0) * qs * 2u, (uint64_t(rows - 1u) * qs + width) * 2u);
                a.beta       = beta.at(uint64_t(r0) * hv * 4u, uint64_t(rows) * hv * 4u);
                a.g          = gg.at(uint64_t(r0) * hv * 4u, uint64_t(rows) * hv * 4u);
                a.work       = wsp.at(0u, gdn_chunk_work_bytes(rows, hv));
                a.state_in   = sp.view();
                a.state_out  = sp.view();
                a.out        = osp.at(uint64_t(r0) * hv * QW4_GDN_DV * 2u, uint64_t(rows) * hv * QW4_GDN_DV * 2u);
                a.tokens     = rows;
                a.hv         = hv;
                a.hk         = hk;
                a.qkv_stride = qs;
                return a;
            };
            bool         ta = false, tb = false;
            const Status ea = run_chunk(part(0u, t1), &ta);
            const Status eb = run_chunk(part(t1, t2), &tb);
            check(ta && tb && ea.ok() && eb.ok() && same(osp, o2, obytes) && same(sp, s2, sf * 4u) &&
                      guards_ok(osp) && guards_ok(sp) && guards_ok(wsp),
                  "P20c T=%u: V2 split [0,%u)+[%u,%u) BITWISE == one call", T, t1, t1, T);
        }
        // Misaligned (4 B, not 16 B) work: V2 cleanly falls back to V1 (bitwise == env=1 result); the hook refuses it.
        if (T == 129u) {
            const Buf wmis = make_buf(wbytes + 16u), omis = make_buf(obytes), smis = make_buf(sf * 4u);
            fill_nan(wmis);
            GdnChunkArgs a = args(wmis, smis, omis);
            a.work         = wmis.at(4u, wbytes);
            bool         took = false;
            const Status e    = run_chunk(a, &took);
            const Status eh   = run_frame([&](CudaStream& s) {
                return pf::detail::launch_gdn_chunk_v20_for_test(
                    s.raw_stream(), p, qkv.view().dev_ptr<const uint16_t>(), beta.view().dev_ptr<const float>(),
                    gg.view().dev_ptr<const float>(), a.work.dev_ptr<float>(), sin.view().dev_ptr<const float>(),
                    smis.view().dev_ptr<float>(), omis.view().dev_ptr<uint16_t>(), true);
            });
            check(took && e.ok() && !eh.ok() && same(omis, o1, obytes) && same(smis, s1, sf * 4u) &&
                      guards_ok(wmis) && guards_ok(omis),
                  "P20c T=%u: 4 B-aligned work -> V1 fallback BITWISE == env=1; test hook rejects it", T);
        }
    }

    // P20e: prefill_rmsnorm_gated (qw4_gdn_rmsnorm_gated_v20) 0-bit == Qwen4Kernels::rmsnorm_gated; not-taken cases
    // leave y untouched.
    struct NormCase {
        uint32_t rows, heads, xpad, zpad, ypad, dim, off;
    };
    static constexpr NormCase kNorm[] = {
        {1u, 32u, 0u, 0u, 0u, 128u, 0u},  {7u, 5u, 0u, 0u, 0u, 128u, 0u},   {8u, 9u, 8u, 16u, 24u, 128u, 0u},
        {33u, 32u, 64u, 0u, 8u, 128u, 0u}, {300u, 32u, 0u, 0u, 0u, 128u, 0u}, {17u, 3u, 0u, 0u, 0u, 128u, 2u},
        {9u, 4u, 3u, 0u, 0u, 128u, 0u},   {12u, 4u, 0u, 0u, 0u, 64u, 0u},
    };
    for (const NormCase& nc : kNorm) {
        const uint32_t wd = nc.heads * nc.dim;
        const uint32_t xs = wd + nc.xpad, zs = wd + nc.zpad, ys = wd + nc.ypad;
        std::vector<uint16_t> hx = rand_bf16(size_t(nc.rows) * xs + 8u, -3.0f, 3.0f);
        for (uint32_t c = 0; c < wd && nc.rows > 1u; ++c) hx[size_t(xs) + c] = 0u; // an all-zero row (rs = rsqrt(eps))
        const Buf x = upload(hx), z = upload(rand_bf16(size_t(nc.rows) * zs + 8u, -12.0f, 12.0f));
        const Buf w = upload(rand_bf16(nc.dim, -2.0f, 2.0f));
        const uint64_t yb = (uint64_t(nc.rows - 1u) * ys + wd) * 2u;
        const Buf      yr = make_buf(yb), yv = make_buf(yb);
        fill_bytes(yr, 0xEEu);
        fill_bytes(yv, 0xEEu);
        auto nargs = [&](const Buf& y) {
            GatedNormArgs a{};
            a.x            = x.at(nc.off, (uint64_t(nc.rows - 1u) * xs + wd) * 2u);
            a.z            = z.view();
            a.w            = w.view();
            a.y            = y.view();
            a.rows         = nc.rows;
            a.heads        = nc.heads;
            a.dim          = nc.dim;
            a.x_row_stride = xs;
            a.z_row_stride = zs;
            a.y_row_stride = ys;
            return a;
        };
        const bool   want = nc.dim == 128u && nc.off == 0u && (xs % 8u) == 0u && (zs % 8u) == 0u && (ys % 8u) == 0u;
        const Status er   = run_frame([&](CudaStream& s) { return K().rmsnorm_gated(s, nargs(yr)); });
        bool         took_off = true, took = false;
        Status       eo, ev;
        setenv(pf::kGdnPrefillV2DisableEnv, "1", 1);
        (void)run_frame([&](CudaStream& s) {
            took_off = pf::prefill_rmsnorm_gated(s, nargs(yv), &eo);
            return eo;
        });
        unsetenv(pf::kGdnPrefillV2DisableEnv);
        const bool untouched_off = std::all_of(yv.as<uint8_t>(), yv.as<uint8_t>() + yb, [](uint8_t b) { return b == 0xEEu; });
        (void)run_frame([&](CudaStream& s) {
            took = pf::prefill_rmsnorm_gated(s, nargs(yv), &ev);
            return ev;
        });
        bool ok_out;
        if (want) {
            ok_out = took && same(yr, yv, yb);
        } else {
            ok_out = !took && std::all_of(yv.as<uint8_t>(), yv.as<uint8_t>() + yb, [](uint8_t b) { return b == 0xEEu; });
        }
        check(er.ok() && eo.ok() && ev.ok() && !took_off && untouched_off && ok_out && guards_ok(yr) && guards_ok(yv) &&
                  guards_ok(x),
              "P20e rmsnorm_gated rows=%u heads=%u dim=%u xs=%u zs=%u ys=%u off=%u: %s", nc.rows, nc.heads, nc.dim,
              xs, zs, ys, nc.off, want ? "V2 taken, y 0-bit == exact" : "not handled, y untouched");
    }
}

// =================================================================================================================
// P22: v0.20 QSA top-k V2 (qw4_qsa_topk_v20), rollback STATOR_NO_V20_QSA_TOPK_V2 (live), plus the V1 sparse union
// BR=2 tail-group page_table OOB regression (page_tokens % 4 != 0).
// =================================================================================================================

// Replace the fixture's selections. Clean: distinct, in range, ascending, budget-full (exact attn_ref comparable;
// tail-aligned rows get group 0 so no visible set is empty). Dirty: negative / >= cg / duplicate entries and
// sel_count > sel_stride (V1 must stay in bounds).
void p22_fill_sel(Attn& f, bool dirty) {
    const uint32_t        rows = f.rows, bg = f.budget;
    std::vector<int32_t>  sel(size_t(rows) * bg, -1);
    std::vector<uint32_t> cnt(rows, 0u);
    for (uint32_t r = 0u; r < rows; ++r) {
        const uint32_t       t  = f.pos0 + r;
        const uint32_t       cg = (t + 1u) / 4u;
        const uint32_t       mx = std::min(bg, cg);
        std::vector<int32_t> v;
        uint32_t             count = 0u;
        if (!dirty) {
            std::vector<int32_t> pool(cg);
            for (uint32_t g = 0u; g < cg; ++g) {
                pool[g] = int32_t(g);
            }
            for (uint32_t i = 0u; i < mx; ++i) {
                std::swap(pool[i], pool[i + g_rng.below(cg - i)]);
            }
            v.assign(pool.begin(), pool.begin() + mx);
            std::sort(v.begin(), v.end());
            if (v.empty() && cg > 0u && t + 1u == 4u * cg) {
                v.push_back(0); // keep the exact visible set non-empty
            }
            count = uint32_t(v.size());
        } else {
            const bool over = g_rng.below(5u) == 0u;
            const uint32_t n = over ? bg : (mx > 0u ? g_rng.range(1u, mx) : 0u);
            for (uint32_t i = 0u; i < n; ++i) {
                const uint32_t kind = g_rng.below(6u);
                if (kind == 0u) {
                    v.push_back(-int32_t(g_rng.range(1u, 7u)));
                } else if (kind == 1u) {
                    v.push_back(int32_t(cg + g_rng.below(16u)));
                } else if (kind == 2u && i > 0u) {
                    const int32_t dup = v[i - 1u];
                    v.push_back(dup);
                } else {
                    v.push_back(cg > 0u ? int32_t(g_rng.below(cg)) : -1);
                }
            }
            count = over ? bg + g_rng.range(1u, 8u) : n;
        }
        for (size_t i = 0u; i < v.size() && i < bg; ++i) {
            sel[size_t(r) * bg + i] = v[i];
        }
        cnt[r] = count;
    }
    f.sel  = upload(sel);
    f.scnt = upload(cnt);
}

// Raw FP32 score bit patterns. 0: ReLU-like >= 0, 1: 4-value ties, 2: adversarial specials (+-0, subnormals, +-inf,
// NaN payloads, +-FLT_MAX, ties), 3: all identical, 4: uniformly random bits (incl. NaN / inf / subnormal).
std::vector<uint32_t> p22_scores(size_t n, uint32_t dist) {
    static const uint32_t kAdv[] = {0x00000000u, 0x80000000u, 0x00000001u, 0x007FFFFFu, 0x80000001u, 0x807FFFFFu,
                                    0x7F800000u, 0xFF800000u, 0x7FC00000u, 0xFFC00001u, 0x7F800001u, 0xFFFFFFFFu,
                                    0x7F7FFFFFu, 0xFF7FFFFFu, 0x3F800000u, 0xBF800000u, 0x00800000u, 0x80800000u};
    std::vector<uint32_t> v(n);
    for (auto& x : v) {
        float f = 0.0f;
        switch (dist) {
        case 0u: f = g_rng.below(8u) == 0u ? 0.0f : g_rng.unif(0.0f, 8.0f); break;
        case 1u: f = 0.5f * float(g_rng.below(4u)); break;
        case 2u:
            if (g_rng.below(3u) == 0u) {
                f = 0.25f * float(g_rng.below(8u)) - 1.0f;
            } else {
                x = g_rng.pick(kAdv);
                continue;
            }
            break;
        case 3u: f = 1.0f; break;
        default: x = uint32_t(g_rng.next()); continue;
        }
        std::memcpy(&x, &f, 4);
    }
    return v;
}

void p22_topk_case(size_t ci, uint32_t pos0, uint32_t rows, uint32_t bg, uint32_t ss_extra, uint32_t sls_extra,
                   uint32_t dist) {
    const uint32_t ng      = (pos0 + rows) / 4u;
    const uint32_t ss      = ss_extra != 0u ? ng + ss_extra : std::max(ng, 1u);
    const uint32_t sls     = bg + sls_extra;
    const Buf      scores  = upload(p22_scores(size_t(rows) * ss, dist));
    const uint64_t sel_b   = uint64_t(rows) * sls * 4u;
    const Buf      sel_x   = make_buf(sel_b), sel_v = make_buf(sel_b);
    const Buf      cnt_x   = make_buf(uint64_t(rows) * 4u), cnt_v = make_buf(uint64_t(rows) * 4u);
    std::memset(sel_x.as<uint8_t>(), 0x5A, size_t(sel_b));
    std::memset(sel_v.as<uint8_t>(), 0x5A, size_t(sel_b));
    std::memset(cnt_x.as<uint8_t>(), 0x5A, size_t(rows) * 4u);
    std::memset(cnt_v.as<uint8_t>(), 0x5A, size_t(rows) * 4u);
    auto args = [&](const Buf& sel, const Buf& cnt) {
        QsaTopkArgs a{};
        a.scores        = scores.view();
        a.sel           = sel.view();
        a.sel_count     = cnt.view();
        a.rows          = rows;
        a.pos0          = pos0;
        a.budget_groups = bg;
        a.score_stride  = ss_extra != 0u ? ss : 0u; // 0 => default max(ng, 1)
        a.sel_stride    = sls_extra != 0u ? sls : 0u;
        return a;
    };
    const Status sx = run_frame([&](CudaStream& s) { return K().qsa_topk(s, args(sel_x, cnt_x)); });
    const uint64_t c0   = pf::detail::qsa_topk_v20_launches_for_test();
    bool         took = false;
    Status       ev;
    const Status sv = run_frame([&](CudaStream& s) {
        took = pf::prefill_qsa_topk(s, args(sel_v, cnt_v), &ev);
        return ev;
    });
    const uint64_t dl = pf::detail::qsa_topk_v20_launches_for_test() - c0;
    uint32_t       n_big = 0u, n_huge = 0u;
    for (uint32_t r = 0u; r < rows; ++r) {
        const uint32_t cg = (pos0 + r + 1u) / 4u;
        n_big += cg > bg ? 1u : 0u;
        n_huge += cg > 8192u ? 1u : 0u;
    }
    const std::string nm = fmt("P22c[%zu] pos0=%u rows=%u bg=%u ss=%u%s sls=%u dist=%u (rows cg>bg: %u, cg>8192: %u)",
                               ci, pos0, rows, bg, ss, (ss % 4u) != 0u ? " (unaligned rows)" : "", sls, dist, n_big,
                               n_huge);
    if (!ref_ok(sx, nm)) {
        return;
    }
    check(sv.ok() && took && ev.ok() && dl == 1u && guards_ok(sel_v) && guards_ok(cnt_v) && guards_ok(sel_x) &&
              guards_ok(cnt_x),
          "%s: qw4_qsa_topk_v20 taken (%" PRIu64 " launch), canaries intact (%s)", nm.c_str(), dl, ev.message.c_str());
    check(same(sel_x, sel_v, sel_b) && same(cnt_x, cnt_v, uint64_t(rows) * 4u),
          "%s: sel + sel_count (incl. untouched tails) BITWISE == Qwen4Kernels::qsa_topk", nm.c_str());
}

void prop_v20_qsa_topk_v2() {
    section("P22 v0.20 QSA top-k V2 (STATOR_NO_V20_QSA_TOPK_V2) + V1 union tail page_table OOB regression");
    EnvGuard g_v2(pf::kQsaTopkV2DisableEnv), g_tc(pf::kTcDisableEnv), g_un(pf::kQsaUnionDisableEnv),
        g_sp(kQsaSparseTcDisableEnv), g_as("STATOR_NO_V13_QSA_ASYNC");
    for (const char* n : {pf::kQsaTopkV2DisableEnv, pf::kTcDisableEnv, pf::kQsaUnionDisableEnv, kQsaSparseTcDisableEnv,
                          "STATOR_NO_V13_QSA_ASYNC"}) {
        unsetenv(n);
    }

    // ---- P22a: live env toggle + launch counter + untouched outputs when not handled ----
    {
        const bool on0 = pf::qsa_topk_v2_enabled();
        setenv(pf::kQsaTopkV2DisableEnv, "1", 1);
        const bool off1 = !pf::qsa_topk_v2_enabled();
        setenv(pf::kQsaTopkV2DisableEnv, "0", 1);
        const bool on2 = pf::qsa_topk_v2_enabled();
        setenv(pf::kQsaTopkV2DisableEnv, "true", 1);
        const bool off3 = !pf::qsa_topk_v2_enabled();
        setenv(pf::kQsaTopkV2DisableEnv, "yes", 1);
        const bool off4 = !pf::qsa_topk_v2_enabled();
        unsetenv(pf::kQsaTopkV2DisableEnv);
        check(on0 && off1 && on2 && off3 && off4 && pf::qsa_topk_v2_enabled(),
              "P22a STATOR_NO_V20_QSA_TOPK_V2 live toggle (unset/0 = V2, 1/true/yes = disabled)");

        // prefill_qsa_topk: disabled (V2 flag or global TC flag) => false, err OK, sel / sel_count untouched.
        const uint32_t rows = 16u, pos0 = 4000u, bg = 64u;
        const uint32_t ng   = (pos0 + rows) / 4u;
        const Buf      sc   = upload(p22_scores(size_t(rows) * ng, 0u));
        const Buf      sel  = make_buf(uint64_t(rows) * bg * 4u), cnt = make_buf(uint64_t(rows) * 4u);
        std::memset(sel.as<uint8_t>(), 0x5A, size_t(rows) * bg * 4u);
        std::memset(cnt.as<uint8_t>(), 0x5A, size_t(rows) * 4u);
        const std::vector<uint8_t> sel0(sel.as<uint8_t>(), sel.as<uint8_t>() + size_t(rows) * bg * 4u);
        QsaTopkArgs                a{};
        a.scores        = sc.view();
        a.sel           = sel.view();
        a.sel_count     = cnt.view();
        a.rows          = rows;
        a.pos0          = pos0;
        a.budget_groups = bg;
        a.sel_stride    = bg;
        auto run_tk     = [&](bool* took, Status* e) {
            (void)run_frame([&](CudaStream& s) {
                *took = pf::prefill_qsa_topk(s, a, e);
                return *e;
            });
        };
        bool   t1 = true, t2 = true, t3 = false;
        Status e1, e2, e3;
        setenv(pf::kQsaTopkV2DisableEnv, "1", 1);
        const uint64_t c0 = pf::detail::qsa_topk_v20_launches_for_test();
        run_tk(&t1, &e1);
        unsetenv(pf::kQsaTopkV2DisableEnv);
        setenv(pf::kTcDisableEnv, "1", 1);
        run_tk(&t2, &e2);
        unsetenv(pf::kTcDisableEnv);
        const uint64_t c1        = pf::detail::qsa_topk_v20_launches_for_test();
        const bool     untouched = std::memcmp(sel.as<uint8_t>(), sel0.data(), sel0.size()) == 0 &&
                               std::memcmp(cnt.as<uint8_t>(), sel0.data(), size_t(rows) * 4u) == 0;
        check(!t1 && !t2 && e1.ok() && e2.ok() && untouched && c1 == c0 && guards_ok(sel) && guards_ok(cnt),
              "P22a prefill_qsa_topk with STATOR_NO_V20_QSA_TOPK_V2=1 / STATOR_NO_V02_TC_PREFILL=1: false, err OK, "
              "0 launches, sel / sel_count untouched");
        run_tk(&t3, &e3);
        const uint64_t c2 = pf::detail::qsa_topk_v20_launches_for_test();
        check(t3 && e3.ok() && c2 == c1 + 1u, "P22a prefill_qsa_topk enabled: taken, 1 V2 launch (%s)",
              e3.message.c_str());
    }

    // ---- P22b: hardware resource audit ----
    {
        pf::detail::QsaV20Attrs at{};
        const Status            st = pf::detail::qsa_v20_attrs_for_test(&at);
        check(st.ok() && at.n_kernels == 1u && at.max_local == 0u && at.max_regs > 0u && at.max_regs <= 128u &&
                  at.max_smem <= 48128u && at.topk_blocks >= 1u,
              "P22b qw4_qsa_topk_v20 (%u kernel): LOCAL=%u REG=%u SMEM=%u (<= 48128, + ptxas reserve <= 49152) "
              "blocks/SM=%u (%s)",
              at.n_kernels, at.max_local, at.max_regs, at.max_smem, at.topk_blocks, st.message.c_str());
    }

    // ---- P22c: prefill_qsa_topk 0-bit == Qwen4Kernels::qsa_topk ----
    struct TkCase {
        uint32_t pos0, rows, bg, ss_extra, sls_extra, dist;
    };
    static const TkCase kTk[] = {
        {0u, 8u, 512u, 0u, 0u, 0u},       // every cg <= bg (identity rows, scores never read)
        {0u, 1u, 512u, 0u, 0u, 0u},       // rows = 1, ng = 0
        {2044u, 8u, 512u, 0u, 0u, 1u},    // cg 511..513 (cg == bg + 1), heavy ties
        {8188u, 16u, 512u, 1u, 0u, 2u},   // odd score_stride (unaligned rows), adversarial specials
        {32760u, 16u, 512u, 0u, 0u, 0u},  // cg 8190..8194: smem-cached path and global path
        {32761u, 9u, 512u, 3u, 0u, 2u},   // cg ~8190..8192, unaligned rows, specials
        {65530u, 8u, 512u, 0u, 0u, 1u},   // cg 16382..16384 (global multi-pass path), ties
        {65531u, 5u, 512u, 2u, 0u, 2u},   // cg ~16383, specials, stride % 4 == 2
        {1000u, 512u, 512u, 0u, 0u, 0u},  // rows = 512 (production row block)
        {123u, 300u, 7u, 5u, 4u, 4u},     // tiny budget, sel_stride > budget, random bits (NaN / inf / subnormal)
        {5000u, 64u, 1u, 0u, 0u, 3u},     // budget 1, all ties -> lowest g
        {4096u, 33u, 300u, 2u, 0u, 3u},   // all ties
        {16000u, 40u, 512u, 0u, 0u, 2u},  // cg ~4000, specials
        {20000u, 24u, 512u, 0u, 0u, 4u},  // random bits
    };
    for (size_t ci = 0u; ci < sizeof(kTk) / sizeof(kTk[0]); ++ci) {
        const TkCase& c = kTk[ci];
        p22_topk_case(ci, c.pos0, c.rows, c.bg, c.ss_extra, c.sls_extra, c.dist);
    }

    // ---- P22d: V1 qw4_qsa_attn_prefill_sparse_union_br2 tail-group page_table OOB regression (AGENTS.md §1.6) ----
    // page_tokens % 4 != 0: the incomplete tail group's keys past t_max used to be resolved through page_table beyond
    // its last valid entry. Clean selections must match attn_ref; dirty selections must stay in bounds, NaN-free.
    struct OobCase {
        uint32_t pos0, rows, hd, pt, bg;
        bool     dirty;
    };
    static const OobCase kOob[] = {
        {41u, 24u, 256u, 6u, 64u, false},
        {100u, 20u, 128u, 10u, 64u, true},
    };
    const uint32_t H = 16u, Hk = 2u;
    for (size_t ci = 0u; ci < sizeof(kOob) / sizeof(kOob[0]); ++ci) {
        const OobCase& c = kOob[ci];
        Attn           f = make_sparse_tc_attn(c.hd, H, Hk, c.pt, c.pos0, c.rows, c.bg, false);
        p22_fill_sel(f, c.dirty);
        const uint64_t    ob = uint64_t(c.rows) * H * c.hd * 2u;
        const Buf         o  = make_buf(ob);
        const QsaScratch  scr(c.rows, c.bg);
        const std::string nm = fmt("P22d[%zu] pos0=%u rows=%u hd=%u pt=%u bg=%u %s", ci, c.pos0, c.rows, c.hd, c.pt,
                                   c.bg, c.dirty ? "dirty" : "clean");
        bool         took = false;
        Status       e;
        const Status s = run_frame([&](CudaStream& st) {
            took = pf::prefill_qsa_attn(st, attn_args(f, o, 0u, c.rows), &e, &scr.view);
            return e;
        });
        size_t n_nan = 0u;
        for (size_t i = 0u; i < size_t(ob / 2u); ++i) {
            n_nan += (o.as<uint16_t>()[i] & 0x7FFFu) > 0x7F80u ? 1u : 0u;
        }
        if (!check(s.ok() && took && e.ok() && guards_ok(o) && scr.guards() && n_nan == 0u,
                   "%s: V1 union BR=2 taken, canaries intact, no NaN (nan=%zu) (%s)", nm.c_str(), n_nan,
                   e.message.c_str())) {
            continue;
        }
        if (!c.dirty) {
            Buf          oref = make_buf(ob);
            const Status sr   = run_frame([&](CudaStream& st) { return K().attn_ref(st, attn_args(f, oref, 0u, c.rows)); });
            if (ref_ok(sr, nm)) {
                tol_qsa_tc(nm + " vs attn_ref", o.as<uint16_t>(), oref.as<uint16_t>(), size_t(ob / 2u));
            }
        }
    }
}

// =================================================================================================================
// P23: v0.21 QSA sparse union BR=2 V3 (qw4_qsa_attn_prefill_sparse_union_br2_v21), rollback STATOR_NO_V21_QSA_BR2_V3.
// =================================================================================================================

// Clean (distinct, in-range, ascending) selections. 0 full budget, 1 single group, 2 skewed (hot head + tail groups
// shared by every row), 3 empty (tail-aligned rows keep group 0 so the exact visible set is non-empty), 4 partial.
void p23_fill_sel(Attn& f, uint32_t mode) {
    const uint32_t        rows = f.rows, bg = f.budget;
    std::vector<int32_t>  sel(size_t(rows) * bg, -1);
    std::vector<uint32_t> cnt(rows, 0u);
    for (uint32_t r = 0u; r < rows; ++r) {
        const uint32_t t  = f.pos0 + r;
        const uint32_t cg = (t + 1u) / 4u;
        const uint32_t mx = std::min(bg, cg);
        std::vector<int32_t> v;
        if (mode == 0u || mode == 4u) {
            const uint32_t       n = mode == 0u ? mx : g_rng.below(mx + 1u);
            std::vector<int32_t> pool(cg);
            for (uint32_t g = 0u; g < cg; ++g) {
                pool[g] = int32_t(g);
            }
            for (uint32_t i = 0u; i < n; ++i) {
                std::swap(pool[i], pool[i + g_rng.below(cg - i)]);
            }
            v.assign(pool.begin(), pool.begin() + n);
        } else if (mode == 1u && mx > 0u) {
            v.push_back(int32_t(g_rng.below(cg)));
        } else if (mode == 2u && mx > 0u) {
            const uint32_t n = g_rng.range(1u, mx);
            for (uint32_t g = 0u; g < std::min(cg, 4u) && v.size() < n; ++g) {
                v.push_back(int32_t(g));
            }
            for (uint32_t g = cg; g > 0u && v.size() < n && g + 2u > cg; --g) {
                if (std::find(v.begin(), v.end(), int32_t(g - 1u)) == v.end()) {
                    v.push_back(int32_t(g - 1u));
                }
            }
        }
        std::sort(v.begin(), v.end());
        if (v.empty() && cg > 0u && t + 1u == 4u * cg) {
            v.push_back(0);
        }
        for (size_t i = 0u; i < v.size(); ++i) {
            sel[size_t(r) * bg + i] = v[i];
        }
        cnt[r] = uint32_t(v.size());
    }
    f.sel  = upload(sel);
    f.scnt = upload(cnt);
}

struct P23Run {
    bool     took = false;
    Status   s, e;
    uint64_t d3 = 0u, d1 = 0u; // V3 / V1 union launches during the call
};

P23Run p23_run(const Attn& f, const Buf& o, const QsaScratch& scr, bool v3_on) {
    if (v3_on) {
        unsetenv(pf::kQsaBr2V3DisableEnv);
    } else {
        setenv(pf::kQsaBr2V3DisableEnv, "1", 1);
    }
    P23Run         r;
    const uint64_t c3 = pf::detail::qsa_union_v21_launches_for_test();
    const uint64_t c1 = pf::detail::qsa_union_v1_launches_for_test();
    r.s               = run_frame([&](CudaStream& st) {
        r.took = pf::prefill_qsa_attn(st, attn_args(f, o, 0u, f.rows), &r.e, &scr.view);
        return r.e;
    });
    r.d3              = pf::detail::qsa_union_v21_launches_for_test() - c3;
    r.d1              = pf::detail::qsa_union_v1_launches_for_test() - c1;
    unsetenv(pf::kQsaBr2V3DisableEnv);
    return r;
}

size_t p23_nan(const Buf& o, size_t n) {
    size_t bad = 0u;
    for (size_t i = 0u; i < n; ++i) {
        bad += (o.as<uint16_t>()[i] & 0x7FFFu) > 0x7F80u ? 1u : 0u;
    }
    return bad;
}

// One V3-on / V3-off pair on `f`. want_v3: V3 must have launched (else V3 must not). Clean fixtures are also compared
// with attn_ref. V3 reduces the head_dim in a permuted order and the union order is atomicAdd-compacted, so V3 vs V1
// is a tolerance comparison (tol_qsa_tc) exactly like P17.
void p23_pair(const Attn& f, const std::string& nm, bool want_v3, bool clean) {
    const uint32_t H = f.H, hd = f.hd, rows = f.rows;
    const uint64_t ob = uint64_t(rows) * H * hd * 2u;
    const size_t   n  = size_t(ob / 2u);
    const Buf      o3 = make_buf(ob), o1 = make_buf(ob);
    const QsaScratch s3(rows, f.budget), s1(rows, f.budget);
    const P23Run     r3 = p23_run(f, o3, s3, true);
    const P23Run     r1 = p23_run(f, o1, s1, false);
    const bool       launch_ok = r3.s.ok() && r3.took && r3.e.ok() && r1.s.ok() && r1.took && r1.e.ok() &&
                           r1.d3 == 0u && (want_v3 ? (r3.d3 >= 1u && r3.d1 == 0u) : r3.d3 == 0u);
    if (!check(launch_ok && guards_ok(o3) && guards_ok(o1) && s3.guards() && s1.guards() && p23_nan(o3, n) == 0u &&
                   p23_nan(o1, n) == 0u,
               "%s: V3 %s (d3=%" PRIu64 " d1=%" PRIu64 "), V1 when disabled (d3=%" PRIu64
               "), canaries intact, NaN-free (%s)",
               nm.c_str(), want_v3 ? "launched" : "not taken", r3.d3, r3.d1, r1.d3, r3.e.message.c_str())) {
        return;
    }
    tol_qsa_tc(nm + " V3 vs V1", o3.as<uint16_t>(), o1.as<uint16_t>(), n);
    if (clean) {
        const Buf    oref = make_buf(ob);
        const Status sr   = run_frame([&](CudaStream& st) { return K().attn_ref(st, attn_args(f, oref, 0u, rows)); });
        if (ref_ok(sr, nm)) {
            tol_qsa_tc(nm + " V3 vs attn_ref", o3.as<uint16_t>(), oref.as<uint16_t>(), n);
            tol_qsa_tc(nm + " V1 vs attn_ref", o1.as<uint16_t>(), oref.as<uint16_t>(), n);
        }
    }
}

void prop_v21_qsa_br2_v3() {
    section("P23 v0.21 QSA sparse union BR=2 V3 (STATOR_NO_V21_QSA_BR2_V3): live toggle, resources, parity vs V1 + attn_ref");
    EnvGuard g_v3(pf::kQsaBr2V3DisableEnv), g_tc(pf::kTcDisableEnv), g_un(pf::kQsaUnionDisableEnv),
        g_sp(kQsaSparseTcDisableEnv), g_as("STATOR_NO_V13_QSA_ASYNC");
    for (const char* e : {pf::kQsaBr2V3DisableEnv, pf::kTcDisableEnv, pf::kQsaUnionDisableEnv, kQsaSparseTcDisableEnv,
                          "STATOR_NO_V13_QSA_ASYNC"}) {
        unsetenv(e);
    }

    // ---- P23a: live env re-read (pure) ----
    {
        bool ok = pf::qsa_br2_v3_enabled();
        for (const char* v : {"1", "true", "TRUE", "yes", "on"}) {
            setenv(pf::kQsaBr2V3DisableEnv, v, 1);
            ok = ok && !pf::qsa_br2_v3_enabled();
        }
        for (const char* v : {"0", "", "off", "false"}) {
            setenv(pf::kQsaBr2V3DisableEnv, v, 1);
            ok = ok && pf::qsa_br2_v3_enabled();
        }
        unsetenv(pf::kQsaBr2V3DisableEnv);
        ok = ok && pf::qsa_br2_v3_enabled() && std::strcmp(pf::kQsaBr2V3DisableEnv, "STATOR_NO_V21_QSA_BR2_V3") == 0;
        check(ok, "P23a STATOR_NO_V21_QSA_BR2_V3 live re-read (unset/0 = V3, 1/true/TRUE/yes/on = disabled)");
    }

    // ---- P23b: hardware resource audit ----
    {
        pf::detail::QsaV21Attrs at{};
        const Status            st = pf::detail::qsa_v21_attrs_for_test(&at);
        check(st.ok() && at.n_kernels == 1u && at.max_local == 0u && at.max_regs > 0u && at.max_regs <= 128u &&
                  at.max_smem > 0u && at.max_smem <= 48128u && at.blocks >= 1u,
              "P23b qw4_qsa_attn_prefill_sparse_union_br2_v21 (%u kernel): LOCAL=%u REG=%u SMEM=%u (<= 48128, + ptxas "
              "reserve <= 49152) blocks/SM=%u (%s)",
              at.n_kernels, at.max_local, at.max_regs, at.max_smem, at.blocks, st.message.c_str());
    }

    // ---- P23c: dispatch matrix: V3 only for hd == 256, group == 8, pt % 4 == 0, async, union scratch, rows >= 2 ----
    {
        struct Dc {
            uint32_t hd, H, Hk, pt, pos0, rows;
            bool     async_off, want_v3, want_took;
        };
        static const Dc kDc[] = {
            {256u, 16u, 2u, 32u, 64u, 40u, false, true, true},   // supported
            {256u, 16u, 2u, 32u, 64u, 8u, false, true, true},    // smallest handled row count (kTcMinRows)
            {256u, 16u, 2u, 32u, 64u, 40u, true, false, true},   // cp.async path disabled (V1 sync)
            {128u, 16u, 2u, 32u, 64u, 40u, false, false, true},  // head_dim 128
            {256u, 16u, 2u, 6u, 64u, 40u, false, false, true},   // page_tokens % 4 != 0
            {256u, 8u, 2u, 16u, 64u, 40u, false, false, true},   // group 4: no union path at all
            {256u, 16u, 2u, 32u, 64u, 1u, false, false, false},  // rows < kTcMinRows: not handled, out untouched
        };
        for (size_t ci = 0u; ci < sizeof(kDc) / sizeof(kDc[0]); ++ci) {
            const Dc&         c = kDc[ci];
            Attn              f = make_sparse_tc_attn(c.hd, c.H, c.Hk, c.pt, c.pos0, c.rows, 24u, false);
            p23_fill_sel(f, 0u); // distinct groups: attn_ref sums duplicate selections, the union dedups them
            const uint64_t    ob = uint64_t(c.rows) * c.H * c.hd * 2u;
            const Buf         o  = make_buf(ob);
            const QsaScratch  scr(c.rows, 24u);
            if (c.async_off) {
                setenv("STATOR_NO_V13_QSA_ASYNC", "1", 1);
            }
            const P23Run on = p23_run(f, o, scr, true);
            unsetenv("STATOR_NO_V13_QSA_ASYNC");
            const std::string nm = fmt("P23c[%zu] hd=%u H=%u pt=%u rows=%u async_off=%d", ci, c.hd, c.H, c.pt, c.rows,
                                       int(c.async_off));
            if (!c.want_took) {
                check(c.rows < pf::kTcMinRows && on.s.ok() && !on.took && on.e.ok() && on.d3 == 0u && on.d1 == 0u &&
                          guards_ok(o) && scr.guards(),
                      "%s: rows < kTcMinRows not handled (took=%d, d3=%" PRIu64 " d1=%" PRIu64 ")", nm.c_str(),
                      int(on.took), on.d3, on.d1);
                continue; // `o` is untouched: nothing to compare with attn_ref
            }
            check(on.s.ok() && on.took && on.e.ok() && guards_ok(o) && scr.guards() &&
                      (c.want_v3 ? (on.d3 >= 1u && on.d1 == 0u) : on.d3 == 0u),
                  "%s: %s (d3=%" PRIu64 " d1=%" PRIu64 ")", nm.c_str(), c.want_v3 ? "V3 taken" : "V1 / BR=1 fallback",
                  on.d3, on.d1);
            const Buf    oref = make_buf(ob);
            const Status sr   = run_frame([&](CudaStream& st) { return K().attn_ref(st, attn_args(f, oref, 0u, c.rows)); });
            if (ref_ok(sr, nm)) {
                tol_qsa_tc(nm + " vs attn_ref", o.as<uint16_t>(), oref.as<uint16_t>(), size_t(ob / 2u));
            }
        }
    }

    // ---- P23d: live toggle on one fixture: on -> off -> on, V3 launches only while enabled ----
    {
        Attn             f  = make_sparse_tc_attn(256u, 16u, 2u, 16u, 129u, 64u, 48u, false);
        p23_fill_sel(f, 0u);
        const uint64_t   ob = uint64_t(f.rows) * f.H * f.hd * 2u;
        const Buf        a = make_buf(ob), b = make_buf(ob), c = make_buf(ob);
        const QsaScratch scr(f.rows, f.budget);
        const P23Run     ra = p23_run(f, a, scr, true);
        const P23Run     rb = p23_run(f, b, scr, false);
        const P23Run     rc = p23_run(f, c, scr, true);
        check(ra.s.ok() && rb.s.ok() && rc.s.ok() && ra.d3 >= 1u && ra.d1 == 0u && rb.d3 == 0u && rb.d1 >= 1u &&
                  rc.d3 >= 1u && rc.d1 == 0u && guards_ok(a) && guards_ok(b) && guards_ok(c),
              "P23d live toggle on/off/on: V3 launches %" PRIu64 "/%" PRIu64 "/%" PRIu64 ", V1 launches %" PRIu64
              "/%" PRIu64 "/%" PRIu64,
              ra.d3, rb.d3, rc.d3, ra.d1, rb.d1, rc.d1);
        const size_t n = size_t(ob / 2u);
        tol_qsa_tc("P23d V3 run 1 vs run 2 (same union order class)", a.as<uint16_t>(), c.as<uint16_t>(), n);
    }

    // ---- P23e: causal / union-shape matrix (V3 vs V1 vs attn_ref) ----
    {
        struct Cc {
            uint32_t pos0, rows, pt, bg, mode; // mode: p23_fill_sel mode
        };
        static const Cc kCc[] = {
            {0u, 33u, 16u, 16u, 0u},    // pos0 == 0, odd rows (r1 >= rows tail block), early rows have 0-1 groups
            {0u, 8u, 8u, 4u, 0u},       // smallest handled row count (kTcMinRows) at pos0 == 0
            {3u, 9u, 32u, 4u, 0u},      // cg 0 / 1: empty and single-group unions
            {1u, 17u, 8u, 8u, 3u},      // empty selections: tail group only
            {40u, 31u, 8u, 32u, 1u},    // single selected group + tail group
            {257u, 64u, 32u, 64u, 2u},  // skewed: hot head + tail groups, multi-tile union
            {515u, 65u, 64u, 128u, 0u}, // full budget, 1 / 2+ tiles, odd pos0 and odd rows
            {1024u, 40u, 16u, 48u, 4u}, // partial
            {2049u, 33u, 64u, 512u, 0u}, // large budget (union up to 33+ tiles), multi-chunk pos0
            {102u, 18u, 4u, 16u, 0u},   // pt == 4: one group per page
            {7u, 15u, 12u, 8u, 4u},     // pt % 4 == 0 but not a power of two
            {61u, 8u, 8u, 15u, 0u},     // (pos0 + rows) % 4 == 1: partial tail group
            {62u, 8u, 8u, 15u, 4u},     // (pos0 + rows) % 4 == 2
            {63u, 8u, 8u, 15u, 4u},     // (pos0 + rows) % 4 == 3
            {64u, 8u, 8u, 15u, 4u},     // (pos0 + rows) % 4 == 0
        };
        for (size_t ci = 0u; ci < sizeof(kCc) / sizeof(kCc[0]); ++ci) {
            const Cc& c = kCc[ci];
            Attn      f = make_sparse_tc_attn(256u, 16u, 2u, c.pt, c.pos0, c.rows, c.bg, false);
            p23_fill_sel(f, c.mode);
            p23_pair(f, fmt("P23e[%zu] pos0=%u rows=%u pt=%u bg=%u mode=%u", ci, c.pos0, c.rows, c.pt, c.bg, c.mode),
                     true, true);
        }
        // Randomized clean + dirty (negative / >= cg / duplicate / sel_count > stride) selections.
        static const uint32_t kPt[] = {4u, 8u, 16u, 32u, 64u};
        static const uint32_t kBg[] = {4u, 12u, 32u, 64u, 128u};
        for (uint32_t t = 0u; t < 10u; ++t) {
            const bool     dirty = (t & 1u) != 0u;
            const uint32_t pt = g_rng.pick(kPt), bg = g_rng.pick(kBg), rows = g_rng.range(pf::kTcMinRows, 80u);
            const uint32_t pos0 = g_rng.below(3u) == 0u ? g_rng.below(8u) : g_rng.below(1500u);
            Attn           f    = make_sparse_tc_attn(256u, 16u, 2u, pt, pos0, rows, bg, dirty);
            if (!dirty) {
                p23_fill_sel(f, g_rng.below(5u));
            }
            p23_pair(f, fmt("P23e rand[%u] pos0=%u rows=%u pt=%u bg=%u %s", t, pos0, rows, pt, bg,
                            dirty ? "dirty" : "clean"),
                     true, !dirty);
        }
    }

    // ---- P23f: page_tokens % 4 != 0 falls back to V1 (V3 never launches), tail keys past t_max stay in bounds ----
    {
        struct Fc {
            uint32_t pos0, rows, pt, bg;
            bool     dirty;
        };
        static const Fc kFc[] = {
            {41u, 24u, 6u, 64u, false}, {100u, 20u, 10u, 64u, true}, {9u, 33u, 14u, 16u, false}, {0u, 17u, 2u, 8u, false},
        };
        for (size_t ci = 0u; ci < sizeof(kFc) / sizeof(kFc[0]); ++ci) {
            const Fc& c = kFc[ci];
            Attn      f = make_sparse_tc_attn(256u, 16u, 2u, c.pt, c.pos0, c.rows, c.bg, false);
            p22_fill_sel(f, c.dirty);
            p23_pair(f, fmt("P23f[%zu] pos0=%u rows=%u pt=%u bg=%u %s", ci, c.pos0, c.rows, c.pt, c.bg,
                            c.dirty ? "dirty" : "clean"),
                     false, !c.dirty);
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    uint64_t seed = kDefaultSeed;
    if (const char* env = std::getenv("STATOR_PROP_SEED")) {
        if (!parse_u64(env, &seed)) {
            std::fprintf(stderr, "STATOR_PROP_SEED: not an unsigned integer: '%s'\n", env);
            return 2;
        }
    }
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--seed" && i + 1 < argc) {
            if (!parse_u64(argv[++i], &seed)) {
                std::fprintf(stderr, "--seed: not an unsigned integer: '%s'\n", argv[i]);
                return 2;
            }
        } else if (a.rfind("--seed=", 0) == 0) {
            if (!parse_u64(a.c_str() + 7, &seed)) {
                std::fprintf(stderr, "--seed: not an unsigned integer: '%s'\n", a.c_str() + 7);
                return 2;
            }
        } else if (a != "--gpu") {
            std::fprintf(stderr, "usage: %s [--seed <u64>]   (or STATOR_PROP_SEED=<u64>)\n", argv[0]);
            return 2;
        }
    }
    g_seed  = seed;
    g_rng.s = seed;
    std::printf("=== stator Qwen4 tensor-core prefill property suite (tests/property/prop_qwen4_prefill) ===\n");
    std::printf("seed = 0x%016" PRIx64 "  (reproduce: --seed 0x%016" PRIx64 " or STATOR_PROP_SEED)\n", seed, seed);

    // CI may export the rollback flags: clear them for the run and restore them at exit.
    const char*       prev    = std::getenv(pf::kTcDisableEnv);
    const bool        had_env = prev != nullptr;
    const std::string saved   = had_env ? std::string(prev) : std::string();
    unsetenv(pf::kTcDisableEnv);
    const char*       prev_qsa    = std::getenv(kQsaTcDisableEnv);
    const bool        had_qsa_env = prev_qsa != nullptr;
    const std::string saved_qsa   = had_qsa_env ? std::string(prev_qsa) : std::string();
    unsetenv(kQsaTcDisableEnv);
    const char*       prev_qsa_sp    = std::getenv(kQsaSparseTcDisableEnv);
    const bool        had_qsa_sp_env = prev_qsa_sp != nullptr;
    const std::string saved_qsa_sp   = had_qsa_sp_env ? std::string(prev_qsa_sp) : std::string();
    unsetenv(kQsaSparseTcDisableEnv);
    const char*       prev_fp8_au    = std::getenv(f8r::kFp8AutotuneDisableEnv);
    const bool        had_fp8_au_env = prev_fp8_au != nullptr;
    const std::string saved_fp8_au   = had_fp8_au_env ? std::string(prev_fp8_au) : std::string();
    unsetenv(f8r::kFp8AutotuneDisableEnv);
    const char*       prev_ov        = std::getenv(f8r::kOuterVecDisableEnv);
    const bool        had_ov_env     = prev_ov != nullptr;
    const std::string saved_ov       = had_ov_env ? std::string(prev_ov) : std::string();
    unsetenv(f8r::kOuterVecDisableEnv);
    const char*       prev_comb      = std::getenv(kMoeCombineVecDisableEnv);
    const bool        had_comb_env   = prev_comb != nullptr;
    const std::string saved_comb     = had_comb_env ? std::string(prev_comb) : std::string();
    unsetenv(kMoeCombineVecDisableEnv);
    const char*       prev_nhc       = std::getenv(kNormHcVecDisableEnv);
    const bool        had_nhc_env    = prev_nhc != nullptr;
    const std::string saved_nhc      = had_nhc_env ? std::string(prev_nhc) : std::string();
    unsetenv(kNormHcVecDisableEnv);
    const char*       prev_f8q       = std::getenv(kFp8QuantRegDisableEnv);
    const bool        had_f8q_env    = prev_f8q != nullptr;
    const std::string saved_f8q      = had_f8q_env ? std::string(prev_f8q) : std::string();
    unsetenv(kFp8QuantRegDisableEnv);
    const char*       prev_f8e       = std::getenv(kFp8EpiVec4DisableEnv);
    const bool        had_f8e_env    = prev_f8e != nullptr;
    const std::string saved_f8e      = had_f8e_env ? std::string(prev_f8e) : std::string();
    unsetenv(kFp8EpiVec4DisableEnv);
    const char*       prev_qasync    = std::getenv(kQsaAsyncDisableEnv);
    const bool        had_qasync_env = prev_qasync != nullptr;
    const std::string saved_qasync   = had_qasync_env ? std::string(prev_qasync) : std::string();
    unsetenv(kQsaAsyncDisableEnv);
    const char*       prev_rbf       = std::getenv(kFp8RawBf16DisableEnv);
    const bool        had_rbf_env    = prev_rbf != nullptr;
    const std::string saved_rbf      = had_rbf_env ? std::string(prev_rbf) : std::string();
    unsetenv(kFp8RawBf16DisableEnv);

    // Pure-CPU property: the disable parser accepts exactly the documented spellings.
    {
        static const char* kOff[] = {"1", "true", "TRUE", "True", "yes", "YES", "on", "ON"};
        bool               ok     = !pf::env_value_disables(nullptr) && pf::tc_prefill_enabled();
        for (const char* v : kOff) {
            ok = ok && pf::env_value_disables(v);
        }
        for (uint32_t i = 0; i < 64u; ++i) { // random non-matching strings never disable
            char           buf[8] = {};
            const uint32_t len    = g_rng.range(1u, 6u);
            for (uint32_t j = 0; j < len; ++j) {
                buf[j] = char('a' + g_rng.below(26u));
            }
            if (std::strcmp(buf, "true") != 0 && std::strcmp(buf, "yes") != 0 && std::strcmp(buf, "on") != 0) {
                ok = ok && !pf::env_value_disables(buf);
            }
        }
        check(ok, "CPU: env_value_disables accepts exactly 1/true/TRUE/True/yes/YES/on/ON (+64 random strings)");
    }

    // P10 (CPU): fp8 autotune rows threshold + deterministic 3% margin tie-break under +-2% timing jitter.
    {
        section("P10 CPU: fp8row autotune min-rows threshold & deterministic tie-break margin");
        bool ok_thr = true;
        unsetenv(f8r::kFp8AutotuneDisableEnv);
        for (uint32_t t = 0; t < 128u; ++t) {
            const uint32_t r = (t == 0u) ? 127u : ((t == 1u) ? 128u : g_rng.range(1u, 1024u));
            ok_thr = ok_thr && (f8r::fp8_autotune_for_rows(r) == (r >= f8r::kFp8AutotuneMinRows));
        }
        setenv(f8r::kFp8AutotuneDisableEnv, "1", 1);
        ok_thr = ok_thr && !f8r::fp8_autotune_enabled() && !f8r::fp8_autotune_for_rows(2048u);
        unsetenv(f8r::kFp8AutotuneDisableEnv);
        ok_thr = ok_thr && f8r::fp8_autotune_enabled() && f8r::fp8_autotune_for_rows(128u);
        check(ok_thr, "CPU: fp8_autotune_for_rows(r) gated at kFp8AutotuneMinRows=128 & honours env rollback");

        const float z[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const bool  none[4] = {false, false, false, false};
        const bool  one[4]  = {false, false, true, false};
        bool ok_edge = f8r::fp8_autotune_select_best(z, nullptr, 0) == -1 &&
                       f8r::fp8_autotune_select_best(z, none, 4) == -1 &&
                       f8r::fp8_autotune_select_best(z, nullptr, 4) == 0 &&
                       f8r::fp8_autotune_select_best(z, one, 4) == 2;
        bool ok_jitter = true;
        bool ok_clear  = true;
        for (uint32_t t = 0; t < 128u; ++t) {
            const int   n  = int(g_rng.range(2u, 16u));
            const int   w  = int(g_rng.below(uint32_t(n - 1)));
            const float t0 = g_rng.unif(0.05f, 50.0f);
            float       ms_a[16]{}, ms_b[16]{};
            bool        valid[16]{};
            for (int i = 0; i < n; ++i) {
                valid[i] = (i == w) || (g_rng.below(4u) != 0u);
                if (i < w) {
                    ms_a[i] = ms_b[i] = t0 * g_rng.unif(1.15f, 1.80f);
                } else if (i == w) {
                    ms_a[i] = t0 * g_rng.unif(0.998f, 1.002f);
                    ms_b[i] = t0 * g_rng.unif(0.998f, 1.002f);
                } else {
                    // Within +-0.2% of t0 vs w's +-0.2% => ratio >= 0.996 > 0.995 => lowest index w must never flip.
                    ms_a[i] = t0 * g_rng.unif(0.998f, 1.25f);
                    ms_b[i] = t0 * g_rng.unif(0.998f, 1.25f);
                }
            }
            const int ia = f8r::fp8_autotune_select_best(ms_a, valid, n);
            const int ib = f8r::fp8_autotune_select_best(ms_b, valid, n);
            if (ia != w || ib != w) {
                ok_jitter = false;
            }
            // Clear winner >0.5% faster than best_ms must win deterministically.
            const int cw = w + 1 + int(g_rng.below(uint32_t(n - 1 - w)));
            valid[cw]    = true;
            ms_a[cw]     = ms_a[w] * g_rng.unif(0.50f, 0.99f);
            if (f8r::fp8_autotune_select_best(ms_a, valid, n) != cw) {
                ok_clear = false;
            }
        }
        check(ok_edge && ok_jitter && ok_clear,
              "CPU: fp8_autotune_select_best deterministic on 128 jitter trials (+-0.2%% ties keep lower idx, >0.5%% wins)");
    }

    int               n_dev = 0;
    const cudaError_t pe    = cudaGetDeviceCount(&n_dev);
    int               code  = 0;
    if (pe != cudaSuccess || n_dev == 0) {
        std::printf("\nSKIP: no CUDA device (%s) -- GPU properties not run\n", cudaGetErrorString(pe));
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
                check(false, "GPU setup: %s", st.message.c_str());
                code = 1;
            } else {
                prop_gemm(12);
                prop_gemv_rows(8);
                prop_moe(6);
                prop_attn(10);
                prop_not_taken(6);
                prop_moe_combine(12);
                prop_gdn_chunk_vs_recurrent(8);
                prop_qsa_tc(8);
                prop_qsa_sparse_tc(10);
                prop_v12_mem_vec();
                prop_v13_fp8_qsa();
                prop_v14_fp8_raw_bf16();
                prop_v15_smalln_vec8();
                prop_v15_gdn_bf16();
                prop_v16_hc_fuse();
                prop_v16_qsa_union();
                prop_v17_qsa();
                prop_v20_gdn_prefill_v2();
                prop_v20_qsa_topk_v2();
                prop_v21_qsa_br2_v3();
                // P10 (GPU): fp8row_gemm_mma with rows < 128 is BITWISE identical across STATOR_NO_V11_FP8_AUTOTUNE=1
                // and cold / prewarmed autotune-enabled runs; rows >= 128 runs accurately with clean guards.
                {
                    section("P10 GPU: fp8row autotune <128 bitwise determinism & >=128 stability");
                    // P10 is about autotune determinism: pin the single-rounded raw F32 alternative (the v0.14
                    // raw-BF16 alternative is covered by P13a).
                    setenv(kFp8RawBf16DisableEnv, "1", 1);
                    static constexpr uint32_t kTestRows[] = {16u, 35u, 43u, 64u, 127u, 128u, 256u};
                    for (uint32_t rows : kTestRows) {
                        const uint32_t n = 256u;
                        const uint32_t k = 256u;
                        Buf xb   = upload(rand_bf16(size_t(rows) * k, -1.5f, 1.5f));
                        Buf wb   = upload(rand_e4m3(size_t(n) * k));
                        Buf rsb  = upload(rand_f32(n, 0.25f, 2.0f));
                        Buf xfp8 = make_buf(size_t(rows) * k);
                        Buf xsc  = make_buf(rows * sizeof(float));
                        Buf raw  = make_buf(size_t(rows) * n * sizeof(float));
                        Buf yoff = make_buf(size_t(rows) * n * sizeof(uint16_t));
                        Buf yon1 = make_buf(size_t(rows) * n * sizeof(uint16_t));
                        Buf yon2 = make_buf(size_t(rows) * n * sizeof(uint16_t));

                        auto run_fp8 = [&](Buf& yout, bool prewarm, bool disable_at) -> std::pair<bool, bool> {
                            f8r::release_resources();
                            if (disable_at) {
                                setenv(f8r::kFp8AutotuneDisableEnv, "1", 1);
                            } else {
                                unsetenv(f8r::kFp8AutotuneDisableEnv);
                            }
                            bool pw_ok = true;
                            if (prewarm) {
                                Status ps;
                                pw_ok = f8r::prewarm_fp8row_gemm(*g_gpu->stream, rows, n, k, &ps) && ps.ok();
                            }
                            bool ran = false;
                            Status rst = run_frame([&](CudaStream& s) {
                                f8r::Fp8RowGemvArgs fa{};
                                fa.x         = xb.view();
                                fa.w         = wb.view();
                                fa.row_scale = rsb.view();
                                fa.y         = yout.view();
                                fa.x_fp8     = xfp8.view();
                                fa.x_scale   = xsc.view();
                                fa.raw_f32   = raw.view();
                                fa.rows      = rows;
                                fa.n         = n;
                                fa.k         = k;
                                Status me;
                                ran = f8r::fp8row_gemm_mma(s, fa, &me);
                                return me;
                            });
                            unsetenv(f8r::kFp8AutotuneDisableEnv);
                            return {pw_ok && rst.ok(), ran};
                        };

                        const auto r_off = run_fp8(yoff, false, true);
                        const auto r_on1 = run_fp8(yon1, true, false);
                        const auto r_on2 = run_fp8(yon2, false, false);
                        const bool ok_launch = r_off.first && r_on1.first && r_on2.first &&
                                               r_off.second && r_on1.second && r_on2.second &&
                                               guards_ok(yoff) && guards_ok(yon1) && guards_ok(yon2);
                        check(ok_launch, "P10 rows=%u: fp8row_gemm_mma off/prewarm/cold launch & canaries", rows);
                        if (ok_launch) {
                            if (rows < f8r::kFp8AutotuneMinRows) {
                                check(same(yoff, yon1, size_t(rows) * n * 2u) &&
                                          same(yon1, yon2, size_t(rows) * n * 2u),
                                      "P10 rows=%u (<128): BITWISE == across STATOR_NO_V11_FP8_AUTOTUNE=1 / prewarm / cold",
                                      rows);
                            } else {
                                check(tol_bf16(fmt("P10 rows=%u on1 vs off", rows), yon1.as<uint16_t>(),
                                               yoff.as<uint16_t>(), size_t(rows) * n) &&
                                          tol_bf16(fmt("P10 rows=%u on2 vs off", rows), yon2.as<uint16_t>(),
                                                   yoff.as<uint16_t>(), size_t(rows) * n),
                                      "P10 rows=%u (>=128): autotune tol vs default heuristic", rows);
                            }
                        }
                    }
                    unsetenv(kFp8RawBf16DisableEnv);
                }
                f8r::release_resources();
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
    if (had_qsa_env) {
        setenv(kQsaTcDisableEnv, saved_qsa.c_str(), 1);
    }
    if (had_qsa_sp_env) {
        setenv(kQsaSparseTcDisableEnv, saved_qsa_sp.c_str(), 1);
    }
    if (had_fp8_au_env) {
        setenv(f8r::kFp8AutotuneDisableEnv, saved_fp8_au.c_str(), 1);
    }
    if (had_ov_env) {
        setenv(f8r::kOuterVecDisableEnv, saved_ov.c_str(), 1);
    }
    if (had_comb_env) {
        setenv(kMoeCombineVecDisableEnv, saved_comb.c_str(), 1);
    }
    if (had_nhc_env) {
        setenv(kNormHcVecDisableEnv, saved_nhc.c_str(), 1);
    }
    if (had_f8q_env) {
        setenv(kFp8QuantRegDisableEnv, saved_f8q.c_str(), 1);
    }
    if (had_f8e_env) {
        setenv(kFp8EpiVec4DisableEnv, saved_f8e.c_str(), 1);
    }
    if (had_qasync_env) {
        setenv(kQsaAsyncDisableEnv, saved_qasync.c_str(), 1);
    }
    if (had_rbf_env) {
        setenv(kFp8RawBf16DisableEnv, saved_rbf.c_str(), 1);
    }
    print_summary();
    std::printf("%s\n", code == 0 ? "ALL PASS" : (code == 77 ? "SKIP (no CUDA device)" : "FAILED"));
    return code;
}
