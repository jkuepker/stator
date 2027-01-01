// tests/muse_glimmer/test_mg_prefill_mxf4.cu — Muse-Glimmer-1.5 native sm_121a W4A4 prefill GEMM (mg_prefill_mxf4.cu):
// mg_nvfp4_prefill_mxf4_quant_rows (1-pass T = 1 / 2 activation quantizer), mg_nvfp4_prefill_mxf4_gemm (mma.sync
// mxf4nvf4 block_scale m16n8k64) and the cached-descriptor cuBLASLt fallback, against FP64 CPU references and
// mg_nvfp4_gemv_exact.
//
// CPU section (always runs): scratch layout arithmetic (odd-128 B q row stride, 256 B section alignment, T = 1 never
//   larger than T = 2), scale-slot bijection, eligibility predicates, STATOR_NO_MG_MXF4_PREFILL parsing.
// GPU section:
//   * quantizer (read back from the scratch): s_row 0 / power of 2 with amax / s_row in (512, 1024] (or clamped at
//     2^-126) / NaN for a non-finite row; codes 0 or 8..126; |x - x_hat| <= s_row * s_{T-1} per element; padded rows
//     exact zeros. Edge rows: zero, BF16-subnormal, huge (1e38), single spike, +Inf, NaN.
//   * GEMM vs the EXACT W4A4 math (x_hat from the scratch, FP64): |y - ref| <= 2^-8 |ref| (BF16) + 2^-14 sum |x_hat w|
//     s; F32 / BF16 out, ldo gap untouched, N % 8 != 0 / N < 128 / partial tiles, K 64 .. 19968, M 1 .. 300.
//   * every tile config (BM 128 / 64 / 32) BITWISE identical; row-prefix / row-subset invariance (bitwise).
//   * quantize-once reuse: Q / K / V / Gate GEMMs on one MgMxf4Rows == the convenience launcher, bitwise.
//   * non-finite activation row => all-NaN output row, other rows unaffected (bitwise).
//   * subnormal E4M3 weight block scales (0x01..0x07, read as UE4M3 by the tensor core) vs the exact math.
//   * accuracy vs mg_nvfp4_gemv_exact (16-row chunks): T1 rel <= 0.20 / cos >= 0.98, T2 rel <= 0.05 / cos >= 0.998,
//     T2 < T1.
//   * cuBLASLt cached fallback: ineligible K % 64 != 0 shape vs FP64, cache hit on the second call (no new miss),
//     bitwise repeatable.
//   * wide quantizer (kMgMxf4MaxRegK < K <= kMgMxf4MaxK, e.g. the DFlash-2 drafter fc K = 33280) vs the exact math.
//   * drafter fc K-split (TP = 2 shard emulation): the two K-half GEMMs (x + r * K / 2, ldx = K) summed == accuracy of
//     the full-K GEMM vs mg_nvfp4_gemv_exact.
//   * fused norm + quant (A'): mg_rmsnorm_mxf4_quant_rows (BF16 / F32 x, standard / centered) and
//     mg_post_norm_res_add_norm_mxf4_quant_rows (BF16 / F32 o, next centered / standard) BITWISE == the unfused
//     mg_rmsnorm_exact / mg_centered_rmsnorm_exact / mg_centered_rmsnorm_res_add_exact + quant_rows (whole scratch,
//     h_inout, BF16 x copy), incl. M % 128 != 0, zero / huge / +Inf / NaN rows, 1 and 2 blocks per thread.
//   * fused gate + quant (A''): mg_swiglu_mxf4_quant_rows / mg_attn_gate_mxf4_quant_rows BITWISE == mg_swiglu_exact /
//     mg_attn_gate_exact + quant_rows (whole scratch, BF16 copy, in place on either input) over T {1, 2} x rows
//     {1, 7, 128, 130} x K {64, 256, 2048, 9984} + K {4096, 8192, 19968, 24576} (every quantizer variant), with
//     zero / -0 / subnormal / +-100 / exp-overflow / +-Inf / NaN inputs, plus all 65536 BF16 gate bit patterns.
//   * GEMM tile-selection audit: auto tile of the MG-1.5 TP=2 shapes x M {1024, 2048, 4096} x T (BM 128 for N >= 2048
//     asserted on a 48-SM GB10).
//   * argument guards (nothing written on rejection), kernel resource audit (59 kernels, localSizeBytes == 0).
//   * micro-benchmark (skip with --no-bench): MXF4 T = 1 / T = 2 (quantizer + GEMM) vs mg_nvfp4_gemm_prefill
//     (dequant + per-call-heuristic cuBLASLt) and mg_nvfp4_prefill_cublaslt_cached on the Muse-Glimmer TP=1 / TP=2
//     shapes [N, K] = [4096, 6656], [19968, 6656], [9984, 6656], [6656, 19968], [6656, 9984], [6656, 2048] x
//     M {128, 512, 2048} (BF16 out; ms, TFLOPS). ~650 MB of device buffers, low iteration counts. Plus fused vs
//     unfused gate + quant at M 2048: SwiGLU K 9984 (TP=2 I_local), attention gate K 2048 (TP=2 QD_local).
//
// Exit code: 0 = pass, 1 = failure, 77 = no CUDA device / device < sm_120 (the CPU section still runs and can fail).

#include "models/muse_glimmer/kernels/mg_kernels.hpp"
#include "models/muse_glimmer/kernels/mg_prefill_mxf4.hpp"

#include <cublasLt.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cinttypes>
#include <climits>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <memory>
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
void print_summary() { std::printf("\n=== test_mg_prefill_mxf4: %d checks, %d failures ===\n", g_checks, g_failures); }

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
};
Rng g_rng{0x3E5E6113F4F12026ULL};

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

// Random NVFP4 weights: every E2M1 code; block scales normal UE4M3 0x28..0x4F ([2^-2, 2^2 * 1.875]) or, with
// `subnormal_scales`, 1 / 4 of them subnormal 0x01..0x07 (and 1 / 16 zero).
void fill_w(uint8_t* w, uint8_t* sb, uint32_t N, uint32_t K, bool subnormal_scales) {
    for (size_t i = 0; i < size_t(N) * K / 2u; ++i) w[i] = uint8_t(g_rng.next() & 0xFFu);
    for (size_t i = 0; i < size_t(N) * K / 16u; ++i) {
        const uint32_t r = g_rng.below(16);
        if (subnormal_scales && r < 4u) sb[i] = uint8_t(1u + g_rng.below(7));
        else if (subnormal_scales && r == 4u) sb[i] = 0u;
        else sb[i] = uint8_t(0x28u + g_rng.below(0x28));
    }
}
void fill_x(uint16_t* x, size_t n, double scale) {
    for (size_t i = 0; i < n; ++i) x[i] = f2bf(float(g_rng.normal() * scale));
}
// Exact FP32 weight e2m1 * e4m3 (no scalar scale), [N][K].
std::vector<float> dequant_w(const uint8_t* w, const uint8_t* sb, uint32_t N, uint32_t K) {
    std::vector<float> wf(size_t(N) * K);
    for (size_t n = 0; n < N; ++n) {
        for (uint32_t k = 0; k < K; ++k) {
            const uint8_t  byte = w[n * (K / 2u) + k / 2u];
            const uint32_t nib  = (k & 1u) != 0u ? uint32_t(byte >> 4) : uint32_t(byte & 15u);
            wf[n * K + k]       = e2m1_ref(nib) * e4m3_ref(sb[n * (K / 16u) + k / 16u]);
        }
    }
    return wf;
}

// ---------------------------------------------------------------------------------------------------------------------
// Scratch decode: x_hat[r][k] = s_row * sum_t e2m1(q_t) * ue4m3(s_t) (FP64) and the per-element residual bound
// s_row * s_{T-1}. Also validates the scratch invariants (codes, s_row form, padded rows). Returns "" on success.
// ---------------------------------------------------------------------------------------------------------------------
std::string decode_scratch(const uint8_t* scr, const MgMxf4Layout& l, std::vector<double>* xhat,
                           std::vector<double>* ebound, std::vector<float>* srow) {
    const uint32_t T = l.terms, K = l.k;
    xhat->assign(size_t(l.rows) * K, 0.0);
    ebound->assign(size_t(l.rows) * K, 0.0);
    srow->assign(l.rows, 0.0f);
    for (uint32_t r = 0; r < l.rows_padded; ++r) {
        float s_row;
        std::memcpy(&s_row, scr + mg_mxf4_r_offset(l, r), 4);
        const bool pad = r >= l.rows;
        if (pad && fbits(s_row) != 0u) return "padded row s_row != +0 at row " + std::to_string(r);
        if (!pad) (*srow)[r] = s_row;
        const bool row_nan = std::isnan(s_row);
        if (!pad && !row_nan && s_row != 0.0f) {
            int        ex = 0;
            const float m = std::frexp(s_row, &ex);
            if (m != 0.5f || s_row < 0x1p-126f) return "s_row not a normal power of 2 at row " + std::to_string(r);
        }
        for (uint32_t kt = 0; kt < l.nkt; ++kt) {
            for (uint32_t t = 0; t < T; ++t) {
                const uint8_t* sw = scr + mg_mxf4_s_offset(l, r, kt, t);
                const uint8_t* qb = scr + mg_mxf4_q_offset(l, r, kt, t);
                for (uint32_t j = 0; j < 4u; ++j) {
                    const uint32_t code = sw[j];
                    if (code != 0u && (code < 8u || code > 126u))
                        return "scale code " + std::to_string(code) + " outside {0, 8..126} at row " + std::to_string(r);
                    if ((pad || row_nan || s_row == 0.0f) && code != 0u)
                        return "non-zero scale code on a padded / zero / non-finite row " + std::to_string(r);
                    for (uint32_t e = 0; e < 16u; ++e) {
                        const uint8_t  byte = qb[j * 8u + e / 2u];
                        const uint32_t nib  = (e & 1u) != 0u ? uint32_t(byte >> 4) : uint32_t(byte & 15u);
                        if ((pad || row_nan || s_row == 0.0f) && (nib & 7u) != 0u)
                            return "non-zero E2M1 code on a padded / zero / non-finite row " + std::to_string(r);
                        if (pad || row_nan) continue;
                        const size_t i = size_t(r) * K + kt * 64u + j * 16u + e;
                        (*xhat)[i] += double(s_row) * double(e2m1_ref(nib)) * double(mg_mxf4_ue4m3_value(code));
                        if (t + 1u == T)
                            (*ebound)[i] = double(s_row) * double(mg_mxf4_ue4m3_value(code)) * (1.0 + 0x1p-20) +
                                           double(s_row) * 0x1p-140;
                    }
                }
            }
        }
    }
    return "";
}

// Quantizer invariants vs the original BF16 x [rows, ldx].
std::string check_quant(const uint16_t* x, uint32_t ldx, const MgMxf4Layout& l, const std::vector<double>& xhat,
                        const std::vector<double>& eb, const std::vector<float>& srow, double* worst_ratio) {
    *worst_ratio = 0.0;
    for (uint32_t r = 0; r < l.rows; ++r) {
        double amax = 0.0;
        bool   nonfinite = false;
        for (uint32_t k = 0; k < l.k; ++k) {
            const float v = bf2f(x[size_t(r) * ldx + k]);
            if (!std::isfinite(v)) nonfinite = true;
            else amax = std::max(amax, double(std::fabs(v)));
        }
        const float s = srow[r];
        if (nonfinite) {
            if (!std::isnan(s)) return "non-finite row " + std::to_string(r) + " without NaN s_row";
            continue;
        }
        if (amax == 0.0) {
            if (fbits(s) != 0u) return "zero row " + std::to_string(r) + " with s_row != 0";
            continue;
        }
        const double ratio = amax / double(s);
        if (!(ratio <= 1024.0) || (!(ratio > 512.0) && s != 0x1p-126f))
            return "amax / s_row = " + std::to_string(ratio) + " outside (512, 1024] at row " + std::to_string(r);
        for (uint32_t k = 0; k < l.k; ++k) {
            const size_t i   = size_t(r) * l.k + k;
            const double err = std::fabs(double(bf2f(x[size_t(r) * ldx + k])) - xhat[i]);
            if (!(err <= eb[i]))
                return "|x - x_hat| = " + std::to_string(err) + " > s_row * s_{T-1} = " + std::to_string(eb[i]) +
                       " at (" + std::to_string(r) + ", " + std::to_string(k) + ")";
            if (eb[i] > 0.0) *worst_ratio = std::max(*worst_ratio, err / eb[i]);
        }
    }
    return "";
}

// GEMM output vs the exact W4A4 math on x_hat (FP64); rows / cols subsampled by `stride` (>= 1).
struct GemmCheck {
    uint64_t n = 0, bad = 0, gap_bad = 0;
    double   worst = 0.0;  // max |err| / tol
};
// {0, stride, 2 stride, ...} plus the last index n - 1.
std::vector<uint32_t> sample_idx(uint32_t n, uint32_t stride) {
    std::vector<uint32_t> v;
    for (uint32_t i = 0; i < n; i += std::max(stride, 1u)) v.push_back(i);
    if (n != 0u && v.back() != n - 1u) v.push_back(n - 1u);
    return v;
}

GemmCheck check_gemm(const void* out, bool f32, uint32_t ldo, const std::vector<double>& xhat,
                     const std::vector<float>& srow, const std::vector<float>& wf, float ss, uint32_t M, uint32_t N,
                     uint32_t K, uint32_t stride, uint32_t gap_canary_bits) {
    GemmCheck                   g;
    const std::vector<uint32_t> cols = sample_idx(N, stride);
    for (const uint32_t r : sample_idx(M, stride)) {
        const bool row_nan = std::isnan(srow[r]);
        for (const uint32_t n : cols) {
            const size_t i   = size_t(r) * ldo + n;
            const double got = f32 ? double(static_cast<const float*>(out)[i]) : double(bf2f(static_cast<const uint16_t*>(out)[i]));
            ++g.n;
            if (row_nan) {
                if (!std::isnan(got)) ++g.bad;
            } else {
                double s = 0.0, sa = 0.0;
                for (uint32_t k = 0; k < K; ++k) {
                    const double p = xhat[size_t(r) * K + k] * double(wf[size_t(n) * K + k]);
                    s += p;
                    sa += std::fabs(p);
                }
                const double ref = s * double(ss);
                const double tol = std::ldexp(std::fabs(ref), f32 ? -20 : -8) + std::ldexp(sa * std::fabs(double(ss)), -14) + 1e-37;
                const double d   = std::fabs(got - ref);
                if (!(d <= tol)) ++g.bad;
                g.worst = std::max(g.worst, std::isfinite(d) ? d / tol : std::numeric_limits<double>::infinity());
            }
        }
        for (uint32_t c = N; c < ldo; ++c) {
            const size_t   i    = size_t(r) * ldo + c;
            const uint32_t bits = f32 ? fbits(static_cast<const float*>(out)[i])
                                      : uint32_t(static_cast<const uint16_t*>(out)[i]);
            g.gap_bad += bits != (f32 ? gap_canary_bits : (gap_canary_bits & 0xFFFFu));
        }
    }
    return g;
}

// =====================================================================================================================
// CPU section
// =====================================================================================================================
void test_cpu() {
    section("CPU: scratch layout / predicates / rollback flag");
    bool     lay_ok = true;
    uint32_t odd_bad = 0;
    for (uint32_t k = 64; k <= kMgMxf4MaxK; k += 64) {
        for (uint32_t T = 1; T <= 2; ++T) {
            const uint32_t q = mg_mxf4_q_row_bytes(k, T), raw = T * k / 2u;
            if (q < raw || (raw >= 512u && (q % 128u != 0u || ((q / 128u) & 1u) == 0u || q - raw >= 256u)) ||
                (raw < 512u && q != raw))
                ++odd_bad;
        }
        for (uint32_t rows : {1u, 2u, 127u, 128u, 129u, 2048u, kMgMaxPrefillRows}) {
            const MgMxf4Layout l1 = mg_nvfp4_prefill_mxf4_layout(rows, k, 1), l2 = mg_nvfp4_prefill_mxf4_layout(rows, k, 2);
            lay_ok = lay_ok && l1.total <= l2.total && l2.rows_padded % 128u == 0u && l2.rows_padded >= rows &&
                     l2.rows_padded < rows + 128u && l2.s_off % 256u == 0u && l2.r_off % 256u == 0u &&
                     l2.total % 256u == 0u && l2.s_off >= uint64_t(l2.rows_padded) * l2.q_row_bytes &&
                     l2.r_off >= l2.s_off + uint64_t(l2.nkt) * 2u * l2.rows_padded * 4u &&
                     mg_nvfp4_prefill_mxf4_scratch_bytes(rows, k) == l2.total;
        }
    }
    report(odd_bad == 0u && lay_ok, "layout: q_row_bytes dense (< 512 B) / odd multiple of 128 B, sections 256 B aligned, "
                                    "T1 <= T2 (%u stride violations)", odd_bad);
    bool bij = true;
    for (uint32_t blk = 0; blk < 4u; ++blk) {
        std::vector<int> seen(64, 0);
        for (uint32_t j = 0; j < 64u; ++j) {
            const uint32_t s = mg_mxf4_scale_slot(blk * 64u + j);
            bij              = bij && s / 64u == blk;
            ++seen[s % 64u];
        }
        for (int c : seen) bij = bij && c == 1;
    }
    // The 4 m16 rows of one MMA lane (j, j + 16, j + 32, j + 48) are 4 consecutive slots.
    for (uint32_t j = 0; j < 16u; ++j)
        for (uint32_t mt = 1; mt < 4u; ++mt) bij = bij && mg_mxf4_scale_slot(j + 16u * mt) == mg_mxf4_scale_slot(j) + mt;
    report(bij, "mg_mxf4_scale_slot is a bijection per 64-row block, lane rows contiguous");

    alignas(16) static uint8_t dummy[64];
    MgNvfp4Weight w{dummy, dummy, 1.0f, 100, 6656};
    bool          el = mg_nvfp4_prefill_mxf4_eligible(w);
    w.k              = 6656 + 16;
    el               = el && !mg_nvfp4_prefill_mxf4_eligible(w);
    w.k              = kMgMxf4MaxK + 64;
    el               = el && !mg_nvfp4_prefill_mxf4_eligible(w);
    w.k              = kMgInterSize;
    el               = el && mg_nvfp4_prefill_mxf4_eligible(w);
    w.k              = 5u * kMgHiddenSize;  // DFlash-2 drafter fc (wide quantizer)
    el               = el && mg_nvfp4_prefill_mxf4_eligible(w);
    w.k              = 5u * kMgHiddenSize / 2u;  // its TP = 2 K shard
    el               = el && mg_nvfp4_prefill_mxf4_eligible(w);
    w.w              = dummy + 8;
    el               = el && !mg_nvfp4_prefill_mxf4_eligible(w);
    w.w              = dummy;
    w.s_block        = dummy + 2;
    el               = el && !mg_nvfp4_prefill_mxf4_eligible(w);
    const uint16_t* xd = reinterpret_cast<const uint16_t*>(dummy);
    el = el && mg_nvfp4_prefill_mxf4_x_eligible(xd, 6656) && mg_nvfp4_prefill_mxf4_x_eligible(xd, 6656, 6664) &&
         !mg_nvfp4_prefill_mxf4_x_eligible(xd, 6656, 6660) && !mg_nvfp4_prefill_mxf4_x_eligible(xd + 4, 6656) &&
         !mg_nvfp4_prefill_mxf4_x_eligible(xd, 6656, 64) && !mg_nvfp4_prefill_mxf4_x_eligible(xd, 32);
    report(el, "eligibility predicates (k %% 64, k <= %u incl. K = 19968 / 33280 / 16640, w 16 B / s_block 4 B / x 16 B, "
               "ldx)",
           kMgMxf4MaxK);
    const bool nk = mg_mxf4_norm_quant_k_ok(64u) && mg_mxf4_norm_quant_k_ok(kMgHiddenSize) &&
                    mg_mxf4_norm_quant_k_ok(kMgMaxNormDim) && !mg_mxf4_norm_quant_k_ok(0u) &&
                    !mg_mxf4_norm_quant_k_ok(32u) && !mg_mxf4_norm_quant_k_ok(kMgHiddenSize + 16u) &&
                    !mg_mxf4_norm_quant_k_ok(kMgMaxNormDim + 64u);
    report(nk, "fused norm + quant row predicate: 64 <= k <= %u, k %% 64 == 0", kMgMxf4MaxNormK);

    struct Case {
        const char* v;
        bool        enabled;
    };
    const Case cases[] = {{nullptr, true}, {"", true}, {"0", true}, {"1", false}, {"true", false}, {"00", false}};
    struct Flag {
        const char* name;
        bool (*fn)() noexcept;
    };
    const Flag flags[] = {{kMgNoMxf4PrefillEnv, &mg_nvfp4_prefill_mxf4_enabled},
                          {kMgNoPrefillFusedQuantEnv, &mg_prefill_fused_quant_enabled}};
    for (const Flag& f : flags) {
        const char*       saved   = std::getenv(f.name);
        const std::string saved_v = saved != nullptr ? saved : "";
        bool              env_ok  = true;
        for (const Case& c : cases) {
            if (c.v == nullptr) unsetenv(f.name);
            else setenv(f.name, c.v, 1);
            env_ok = env_ok && f.fn() == c.enabled;
        }
        if (saved != nullptr) setenv(f.name, saved_v.c_str(), 1);
        else unsetenv(f.name);
        report(env_ok, "%s: unset / \"\" / \"0\" => enabled, \"1\" / \"true\" / \"00\" => disabled", f.name);
    }
}

// =====================================================================================================================
// GPU: quantizer + GEMM vs exact math, tile / row invariance
// =====================================================================================================================
// Row kinds injected at the top of x (when M is large enough): 0 zero, 1 BF16-subnormal, 2 huge, 3 single spike,
// 4 +Inf (if nonfinite), 5 NaN (if nonfinite).
void inject_edge_rows(uint16_t* x, uint32_t M, uint32_t K, uint32_t ldx, bool nonfinite) {
    if (M > 6u) {
        for (uint32_t k = 0; k < K; ++k) x[0u * ldx + k] = (k % 3u == 0u) ? 0x8000u : 0u;  // +-0
        for (uint32_t k = 0; k < K; ++k) x[1u * ldx + k] = uint16_t((g_rng.next() & 0x807Fu) | 1u);  // subnormal
        for (uint32_t k = 0; k < K; ++k) x[2u * ldx + k] = f2bf(float(g_rng.normal() * 1e30));  // sums stay finite
        for (uint32_t k = 0; k < K; ++k) x[3u * ldx + k] = f2bf(float(g_rng.normal() * 1e-3));
        x[3u * ldx + K / 2u] = f2bf(300.0f);
        if (nonfinite) {
            x[4u * ldx + K / 3u] = 0x7F80u;  // +Inf
            x[5u * ldx + 1u]     = 0x7FC1u;  // NaN
        }
    }
}

void test_gemm_case(uint32_t M, uint32_t N, uint32_t K, uint32_t T, bool nonfinite, uint32_t stride) {
    const uint32_t ldx = K + 64u, ldo = N + 6u;
    const float    ss  = 0.0371f;
    DBuf<uint8_t>  w(size_t(N) * K / 2u), sb(size_t(N) * K / 16u);
    fill_w(w.p, sb.p, N, K, false);
    DBuf<uint16_t> x(size_t(M) * ldx);
    fill_x(x.p, x.n, 1.0);
    for (uint32_t r = 0; r < M; ++r)
        for (uint32_t k = K; k < ldx; ++k) x.p[size_t(r) * ldx + k] = 0x7FC0u;  // NaN padding never read
    inject_edge_rows(x.p, M, K, ldx, nonfinite);
    const uint64_t sbytes = mg_nvfp4_prefill_mxf4_scratch_bytes(M, K, T);
    DBuf<uint8_t>  scr(sbytes);
    std::memset(scr.p, 0xCD, scr.bytes());  // stale bytes: padded rows must be rewritten
    DBuf<float>    oF(size_t(M) * ldo);
    DBuf<uint16_t> oB(size_t(M) * ldo);
    DBuf<uint16_t> oT0(size_t(M) * ldo), oT1(size_t(M) * ldo), oT2(size_t(M) * ldo);
    DBuf<uint16_t>* oT[3] = {&oT0, &oT1, &oT2};
    std::memset(oF.p, 0xFF, oF.bytes());
    std::memset(oB.p, 0xEE, oB.bytes());
    for (DBuf<uint16_t>* t : oT) std::memset(t->p, 0xEE, t->bytes());
    const MgNvfp4Weight W{w.p, sb.p, ss, N, K};
    MgMxf4Rows          a{};
    if (!st_ok(mg_nvfp4_prefill_mxf4_quant_rows(g_s, x.p, M, K, T, scr.p, sbytes, &a, ldx), "quant") ||
        !st_ok(mg_nvfp4_prefill_mxf4_gemm(g_s, a, W, oF.p, DType::F32, ldo), "gemm F32") ||
        !st_ok(mg_nvfp4_prefill_mxf4_gemm(g_s, a, W, oB.p, DType::BF16, ldo), "gemm BF16"))
        return;
    for (int c = 0; c < 3; ++c)
        if (!st_ok(mg_nvfp4_prefill_mxf4_gemm(g_s, a, W, oT[c]->p, DType::BF16, ldo, c), "gemm forced tile")) return;
    if (!sync_ok("gemm case")) return;

    std::vector<double> xhat, eb;
    std::vector<float>  srow;
    std::string         why = decode_scratch(scr.p, a.layout, &xhat, &eb, &srow);
    double              wr  = 0.0;
    if (why.empty()) why = check_quant(x.p, ldx, a.layout, xhat, eb, srow, &wr);
    report(why.empty(), "quant M %u K %u T %u%s: s_row / codes / |x - x_hat| <= s_row s_{T-1} (worst %.3f) / pad rows%s%s",
           M, K, T, nonfinite ? " (+Inf / NaN rows)" : "", wr, why.empty() ? "" : ": ", why.c_str());
    if (!why.empty()) return;
    const std::vector<float> wf = dequant_w(w.p, sb.p, N, K);
    const GemmCheck          gf = check_gemm(oF.p, true, ldo, xhat, srow, wf, ss, M, N, K, stride, 0xFFFFFFFFu);
    const GemmCheck          gb = check_gemm(oB.p, false, ldo, xhat, srow, wf, ss, M, N, K, stride, 0xEEEEu);
    report(gf.bad == 0u && gb.bad == 0u && gf.gap_bad == 0u && gb.gap_bad == 0u,
           "gemm M %u N %u K %u T %u vs exact W4A4 (FP64, %" PRIu64 " elems): F32 bad %" PRIu64 " (worst %.3f tol) / "
           "BF16 bad %" PRIu64 " (worst %.3f), ldo gap untouched",
           M, N, K, T, gf.n, gf.bad, gf.worst, gb.bad, gb.worst);
    bool tiles_same = true;
    for (int c = 0; c < 3; ++c) tiles_same = tiles_same && std::memcmp(oT[c]->p, oB.p, oB.bytes()) == 0;
    report(tiles_same, "gemm M %u N %u K %u T %u: BM 128 / 64 / 32 BITWISE identical to auto (tile %u)", M, N, K, T,
           mg_nvfp4_prefill_mxf4_auto_tile(M, N, T, DType::BF16));

    // Row-prefix / row-subset invariance: rows [r0, r0 + m) quantized + multiplied on their own == the full call.
    if (M >= 3u) {
        const uint32_t subs[3][2] = {{0u, 1u}, {0u, std::min(M, 17u)}, {M / 3u, M - M / 3u}};
        bool           same       = true;
        for (const auto& s : subs) {
            const uint32_t r0 = s[0], m = s[1];
            DBuf<uint8_t>  scr2(mg_nvfp4_prefill_mxf4_scratch_bytes(m, K, T));
            DBuf<uint16_t> o2(size_t(m) * ldo);
            std::memset(o2.p, 0xEE, o2.bytes());
            MgMxf4Rows a2{};
            if (!st_ok(mg_nvfp4_prefill_mxf4_quant_rows(g_s, x.p + size_t(r0) * ldx, m, K, T, scr2.p, scr2.bytes(), &a2, ldx),
                       "quant subset") ||
                !st_ok(mg_nvfp4_prefill_mxf4_gemm(g_s, a2, W, o2.p, DType::BF16, ldo), "gemm subset") || !sync_ok("subset"))
                return;
            for (uint32_t r = 0; r < m; ++r) {
                for (uint32_t n = 0; n < N; ++n) {
                    const uint16_t u = o2.p[size_t(r) * ldo + n], v = oB.p[size_t(r0 + r) * ldo + n];
                    same = same && (u == v || (std::isnan(bf2f(u)) && std::isnan(bf2f(v))));
                }
            }
        }
        report(same, "gemm M %u N %u K %u T %u: row subsets [0,1) / [0,17) / [M/3, M) BITWISE == full call", M, N, K, T);
    }
}

// Non-finite rows => all-NaN output rows; every other row bitwise unchanged vs the run with those rows zeroed.
void test_nonfinite_isolation() {
    const uint32_t M = 40, N = 136, K = 256, T = 2;
    DBuf<uint8_t>  w(size_t(N) * K / 2u), sb(size_t(N) * K / 16u);
    fill_w(w.p, sb.p, N, K, false);
    DBuf<uint16_t> x(size_t(M) * K), xz(size_t(M) * K);
    fill_x(x.p, x.n, 1.0);
    const uint32_t bad_rows[3] = {3u, 17u, 39u};
    std::memcpy(xz.p, x.p, x.bytes());
    x.p[3u * K + 5u]    = 0x7F80u;  // +Inf
    x.p[17u * K + 200u] = 0xFF80u;  // -Inf
    x.p[39u * K + 0u]   = 0x7FC0u;  // NaN
    for (uint32_t r : bad_rows)
        for (uint32_t k = 0; k < K; ++k) xz.p[size_t(r) * K + k] = 0u;
    const uint64_t      sbytes = mg_nvfp4_prefill_mxf4_scratch_bytes(M, K);
    DBuf<uint8_t>       s1(sbytes), s2(sbytes);
    DBuf<float>         o1(size_t(M) * N), o2(size_t(M) * N);
    const MgNvfp4Weight W{w.p, sb.p, 1.0f, N, K};
    if (!st_ok(mg_nvfp4_prefill_mxf4(g_s, x.p, W, o1.p, DType::F32, M, T, s1.p, sbytes), "nonfinite run") ||
        !st_ok(mg_nvfp4_prefill_mxf4(g_s, xz.p, W, o2.p, DType::F32, M, T, s2.p, sbytes), "zeroed run") ||
        !sync_ok("nonfinite"))
        return;
    bool ok = true;
    for (uint32_t r = 0; r < M; ++r) {
        const bool bad = r == 3u || r == 17u || r == 39u;
        for (uint32_t n = 0; n < N; ++n) {
            const float u = o1.p[size_t(r) * N + n], v = o2.p[size_t(r) * N + n];
            ok = ok && (bad ? (std::isnan(u) && v == 0.0f) : fbits(u) == fbits(v));
        }
    }
    report(ok, "non-finite activation rows (+Inf / -Inf / NaN) => all-NaN output rows, other rows bitwise unaffected");
}

// Quantize once, 4 projections (Q / K / V / Gate shapes, TP=2 local) == the convenience launcher per projection.
void test_quant_once_reuse() {
    const uint32_t M = 96, K = 6656, T = 2;
    const uint32_t Ns[4] = {2048u, 128u, 128u, 2048u};
    DBuf<uint16_t> x(size_t(M) * K);
    fill_x(x.p, x.n, 0.7);
    const uint64_t sbytes = mg_nvfp4_prefill_mxf4_scratch_bytes(M, K);
    DBuf<uint8_t>  shared(sbytes), own(sbytes);
    MgMxf4Rows     a{};
    if (!st_ok(mg_nvfp4_prefill_mxf4_quant_rows(g_s, x.p, M, K, T, shared.p, sbytes, &a), "quant once")) return;
    bool ok = true;
    for (uint32_t i = 0; i < 4u && ok; ++i) {
        DBuf<uint8_t> w(size_t(Ns[i]) * K / 2u), sb(size_t(Ns[i]) * K / 16u);
        fill_w(w.p, sb.p, Ns[i], K, false);
        DBuf<uint16_t>      o1(size_t(M) * Ns[i]), o2(size_t(M) * Ns[i]);
        const MgNvfp4Weight W{w.p, sb.p, 0.5f + 0.1f * float(i), Ns[i], K};
        ok = st_ok(mg_nvfp4_prefill_mxf4_gemm(g_s, a, W, o1.p, DType::BF16), "gemm shared") &&
             st_ok(mg_nvfp4_prefill_mxf4(g_s, x.p, W, o2.p, DType::BF16, M, T, own.p, sbytes), "convenience") &&
             sync_ok("reuse") && std::memcmp(o1.p, o2.p, o1.bytes()) == 0;
    }
    report(ok, "quantize-once reuse: Q / K / V / Gate (N 2048 / 128 / 128 / 2048, K 6656) on ONE MgMxf4Rows == fresh "
               "quantization per projection (bitwise)");
}

// Subnormal E4M3 weight block scales (UE4M3 subnormals on the tensor core) + zero scales vs the exact math.
void test_subnormal_scales() {
    const uint32_t M = 33, N = 200, K = 512, T = 2;
    DBuf<uint8_t>  w(size_t(N) * K / 2u), sb(size_t(N) * K / 16u);
    fill_w(w.p, sb.p, N, K, true);
    DBuf<uint16_t> x(size_t(M) * K);
    fill_x(x.p, x.n, 1.0);
    const uint64_t sbytes = mg_nvfp4_prefill_mxf4_scratch_bytes(M, K, T);
    DBuf<uint8_t>  scr(sbytes);
    DBuf<float>    o(size_t(M) * N);
    const MgNvfp4Weight W{w.p, sb.p, 3.0f, N, K};
    MgMxf4Rows          a{};
    if (!st_ok(mg_nvfp4_prefill_mxf4_quant_rows(g_s, x.p, M, K, T, scr.p, sbytes, &a), "quant") ||
        !st_ok(mg_nvfp4_prefill_mxf4_gemm(g_s, a, W, o.p, DType::F32), "gemm") || !sync_ok("subnormal scales"))
        return;
    std::vector<double> xhat, eb;
    std::vector<float>  srow;
    const std::string   why = decode_scratch(scr.p, a.layout, &xhat, &eb, &srow);
    if (!report(why.empty(), "subnormal-scale case scratch decode%s%s", why.empty() ? "" : ": ", why.c_str())) return;
    const GemmCheck g = check_gemm(o.p, true, N, xhat, srow, dequant_w(w.p, sb.p, N, K), 3.0f, M, N, K, 1, 0u);
    report(g.bad == 0u, "SUBNORMAL E4M3 weight block scales (0x01..0x07, 25%%) + zero scales: tensor-core UE4M3 decode == "
                        "exact math (%" PRIu64 " / %" PRIu64 " bad, worst %.3f tol)",
           g.bad, g.n, g.worst);
}

// =====================================================================================================================
// Accuracy vs mg_nvfp4_gemv_exact (the W4A16 contract)
// =====================================================================================================================
struct Acc {
    double e2 = 0.0, r2 = 0.0, y2 = 0.0, yr = 0.0;
    void   add(double y, double r) {
        e2 += (y - r) * (y - r);
        r2 += r * r;
        y2 += y * y;
        yr += y * r;
    }
    double rel() const { return r2 > 0.0 ? std::sqrt(e2 / r2) : 0.0; }
    double cosine() const { return (y2 > 0.0 && r2 > 0.0) ? yr / std::sqrt(y2 * r2) : 1.0; }
};

void test_accuracy_vs_gemv(uint32_t M, uint32_t N, uint32_t K) {
    DBuf<uint8_t> w(size_t(N) * K / 2u), sb(size_t(N) * K / 16u);
    fill_w(w.p, sb.p, N, K, false);
    DBuf<uint16_t> x(size_t(M) * K);
    fill_x(x.p, x.n, 1.0);
    const MgNvfp4Weight W{w.p, sb.p, 0.02f, N, K};
    DBuf<float>         ref(size_t(M) * N), y1(size_t(M) * N), y2(size_t(M) * N);
    const uint64_t      sbytes = mg_nvfp4_prefill_mxf4_scratch_bytes(M, K);
    DBuf<uint8_t>       scr(sbytes);
    for (uint32_t r0 = 0; r0 < M; r0 += kMgMaxRows) {
        const uint32_t R = std::min(kMgMaxRows, M - r0);
        if (!st_ok(mg_nvfp4_gemv_exact(g_s, x.p + size_t(r0) * K, W, ref.p + size_t(r0) * N, DType::F32, R), "gemv_exact"))
            return;
    }
    if (!st_ok(mg_nvfp4_prefill_mxf4(g_s, x.p, W, y1.p, DType::F32, M, 1, scr.p, sbytes), "mxf4 T1") ||
        !sync_ok("T1") || !st_ok(mg_nvfp4_prefill_mxf4(g_s, x.p, W, y2.p, DType::F32, M, 2, scr.p, sbytes), "mxf4 T2") ||
        !sync_ok("T2"))
        return;
    Acc a1, a2;
    for (size_t i = 0; i < size_t(M) * N; ++i) {
        a1.add(y1.p[i], ref.p[i]);
        a2.add(y2.p[i], ref.p[i]);
    }
    const bool ok = a2.rel() < a1.rel() && a1.rel() <= 0.20 && a2.rel() <= 0.05 && a1.cosine() >= 0.98 &&
                    a2.cosine() >= 0.998;
    report(ok, "accuracy vs mg_nvfp4_gemv_exact M %u N %u K %u: T1 rel %.4f cos %.6f | T2 rel %.4f cos %.6f (T2 < T1, "
               "<= 0.20 / 0.05)",
           M, N, K, a1.rel(), a1.cosine(), a2.rel(), a2.cosine());
}

// =====================================================================================================================
// cuBLASLt cached fallback
// =====================================================================================================================
void test_cublaslt_cached(cublasLtHandle_t lt) {
    const uint32_t N = 100, K = 272, T = 37, ldo = 104, tile_rows = 32;  // K % 64 != 0 => MXF4-ineligible
    const float    s2 = 0.0123f;
    DBuf<uint8_t>  w(size_t(N) * K / 2u), sb(size_t(N) * K / 16u), ws(4u << 20);
    fill_w(w.p, sb.p, N, K, true);
    sb.p[3] = 0xB8;  // negative scale: fine on the fallback (BF16 dequant)
    DBuf<uint16_t> x(size_t(T) * K), scr(size_t(tile_rows) * K);
    DBuf<float>    o1(size_t(T) * ldo), o2(size_t(T) * ldo);
    fill_x(x.p, x.n, 1.0);
    std::memset(o1.p, 0xFF, o1.bytes());
    std::memset(o2.p, 0xFF, o2.bytes());
    const MgNvfp4Weight W{w.p, sb.p, s2, N, K};
    report(!mg_nvfp4_prefill_mxf4_eligible(W), "K %u is MXF4-ineligible (fallback shape)", K);
    const uint64_t sbytes = mg_nvfp4_gemm_prefill_scratch_bytes(tile_rows, K);
    uint64_t       h0 = 0, m0 = 0, h1 = 0, m1 = 0, h2 = 0, m2 = 0, ent = 0;
    mg_nvfp4_prefill_cublaslt_cache_stats(&h0, &m0, nullptr);
    if (!st_ok(mg_nvfp4_prefill_cublaslt_cached(g_s, lt, x.p, W, o1.p, DType::F32, T, scr.p, sbytes, ws.p, ws.n, ldo),
               "cached #1") ||
        !sync_ok("cached #1"))
        return;
    mg_nvfp4_prefill_cublaslt_cache_stats(&h1, &m1, nullptr);
    if (!st_ok(mg_nvfp4_prefill_cublaslt_cached(g_s, lt, x.p, W, o2.p, DType::F32, T, scr.p, sbytes, ws.p, ws.n, ldo),
               "cached #2") ||
        !sync_ok("cached #2"))
        return;
    mg_nvfp4_prefill_cublaslt_cache_stats(&h2, &m2, &ent);
    double   worst = 0.0;
    uint64_t bad = 0, gap = 0;
    for (uint32_t r = 0; r < T; ++r) {
        for (uint32_t n = 0; n < N; ++n) {
            double s = 0.0, sa = 0.0;
            for (uint32_t k = 0; k < K; ++k) {
                const uint8_t  byte = w.p[size_t(n) * (K / 2u) + k / 2u];
                const double   wv   = double(e2m1_ref((k & 1u) ? (byte >> 4) : (byte & 15u))) *
                                  double(e4m3_ref(sb.p[size_t(n) * (K / 16u) + k / 16u]));
                const double p = double(bf2f(x.p[size_t(r) * K + k])) * wv;
                s += p;
                sa += std::fabs(p);
            }
            const double ref = s * double(s2), tol = 1e-30 + sa * double(s2) * double(K) * 1.2e-7 + std::fabs(ref) * 1e-6;
            const double d   = std::fabs(double(o1.p[size_t(r) * ldo + n]) - ref);
            if (!(d <= tol)) ++bad;
            worst = std::max(worst, d / tol);
        }
        for (uint32_t c = N; c < ldo; ++c) gap += fbits(o1.p[size_t(r) * ldo + c]) != 0xFFFFFFFFu;
    }
    report(bad == 0u && gap == 0u, "cublaslt_cached N %u K %u T %u (4 N tiles, ldo %u) vs FP64: %" PRIu64
                                   " bad (worst %.3f tol), ldo gap untouched",
           N, K, T, ldo, bad, worst);
    report(m2 == m1 && h2 >= h1 + 4u && m1 >= m0 && ent >= 1u && std::memcmp(o1.p, o2.p, o1.bytes()) == 0,
           "cublaslt_cached: 2nd call is all cache hits (hits +%" PRIu64 ", misses +%" PRIu64 "), %" PRIu64
           " cached plans, bitwise repeatable",
           h2 - h1, m2 - m1, ent);
}

// =====================================================================================================================
// DFlash-2 drafter fc K-split (TP = 2 shard emulation on one device)
// =====================================================================================================================
// Host copy of weight columns [c0, c0 + kc) of an NVFP4 [N, K] matrix (E2M1 bytes + E4M3 block scales).
void slice_w_cols(const uint8_t* w, const uint8_t* sb, uint32_t N, uint32_t K, uint32_t c0, uint32_t kc, uint8_t* w_out,
                  uint8_t* sb_out) {
    for (size_t n = 0; n < N; ++n) {
        std::memcpy(w_out + n * (kc / 2u), w + n * (K / 2u) + c0 / 2u, kc / 2u);
        std::memcpy(sb_out + n * (kc / 16u), sb + n * (K / 16u) + c0 / 16u, kc / 16u);
    }
}

// fc [N, K = 5 x 6656] on 48 rows: full-K GEMM (wide quantizer) and the sum of the two K-half GEMMs (rank r reads
// x + r * K / 2 with ldx = K, exactly as the K-sharded drafter does) are both within the T = 2 W4A4 tolerance of the
// W4A16 GEMV reference.
void test_fc_kshard() {
    const uint32_t M = 48, N = 256, K = 5u * kMgHiddenSize, Kh = K / 2u, T = 2;
    DBuf<uint8_t>  w(size_t(N) * K / 2u), sb(size_t(N) * K / 16u);
    fill_w(w.p, sb.p, N, K, false);
    DBuf<uint8_t> w0(size_t(N) * Kh / 2u), sb0(size_t(N) * Kh / 16u), w1(size_t(N) * Kh / 2u), sb1(size_t(N) * Kh / 16u);
    slice_w_cols(w.p, sb.p, N, K, 0u, Kh, w0.p, sb0.p);
    slice_w_cols(w.p, sb.p, N, K, Kh, Kh, w1.p, sb1.p);
    DBuf<uint16_t> x(size_t(M) * K);
    fill_x(x.p, x.n, 1.0);
    const float         s2 = 0.0173f;
    const MgNvfp4Weight Wf{w.p, sb.p, s2, N, K};
    const MgNvfp4Weight W0{w0.p, sb0.p, s2, N, Kh};
    const MgNvfp4Weight W1{w1.p, sb1.p, s2, N, Kh};
    DBuf<float>         ref(size_t(M) * N), yf(size_t(M) * N), p0(size_t(M) * N), p1(size_t(M) * N);
    for (uint32_t r0 = 0; r0 < M; r0 += kMgMaxRows) {
        const uint32_t R = std::min(kMgMaxRows, M - r0);
        if (!st_ok(mg_nvfp4_gemv_exact(g_s, x.p + size_t(r0) * K, Wf, ref.p + size_t(r0) * N, DType::F32, R), "gemv ref"))
            return;
    }
    const uint64_t sbytes = mg_nvfp4_prefill_mxf4_scratch_bytes(M, K, T);
    DBuf<uint8_t>  scr(sbytes);
    MgMxf4Rows     a{}, a0{}, a1{};
    if (!st_ok(mg_nvfp4_prefill_mxf4_quant_rows(g_s, x.p, M, K, T, scr.p, sbytes, &a), "quant full K") ||
        !st_ok(mg_nvfp4_prefill_mxf4_gemm(g_s, a, Wf, yf.p, DType::F32), "gemm full K") ||
        !st_ok(mg_nvfp4_prefill_mxf4_quant_rows(g_s, x.p, M, Kh, T, scr.p, sbytes, &a0, K), "quant rank 0") ||
        !st_ok(mg_nvfp4_prefill_mxf4_gemm(g_s, a0, W0, p0.p, DType::F32), "gemm rank 0") ||
        !st_ok(mg_nvfp4_prefill_mxf4_quant_rows(g_s, x.p + Kh, M, Kh, T, scr.p, sbytes, &a1, K), "quant rank 1") ||
        !st_ok(mg_nvfp4_prefill_mxf4_gemm(g_s, a1, W1, p1.p, DType::F32), "gemm rank 1") || !sync_ok("fc K-split"))
        return;
    Acc af, as;
    for (size_t i = 0; i < size_t(M) * N; ++i) {
        af.add(yf.p[i], ref.p[i]);
        as.add(double(p0.p[i]) + double(p1.p[i]), ref.p[i]);
    }
    report(af.rel() <= 0.05 && as.rel() <= 0.05 && af.cosine() >= 0.998 && as.cosine() >= 0.998,
           "drafter fc K %u (wide quantizer) rel %.4f cos %.6f | K-split 2 x %u (x + r K / 2, ldx K) summed rel %.4f "
           "cos %.6f (T2 <= 0.05 / >= 0.998)",
           K, af.rel(), af.cosine(), Kh, as.rel(), as.cosine());
}

// =====================================================================================================================
// Fused norm + quant (A') vs the unfused exact norm launch + quant_rows (BITWISE)
// =====================================================================================================================
// Edge rows at the top (M > 4): 0 all zero, 1 huge (sum of squares overflows: inv = 0), 2 one +Inf, 3 one NaN.
void inject_norm_edge_rows(float* xf, uint32_t M, uint32_t K) {
    if (M <= 4u) return;
    for (uint32_t k = 0; k < K; ++k) xf[0u * K + k] = 0.0f;
    for (uint32_t k = 0; k < K; ++k) xf[1u * K + k] = float(g_rng.normal() * 1e30);
    xf[2u * K + K / 2u] = std::numeric_limits<float>::infinity();
    xf[3u * K + 7u]     = std::numeric_limits<float>::quiet_NaN();
}

// mg_rmsnorm_mxf4_quant_rows (and the centered wrapper) == {mg_rmsnorm_exact | mg_centered_rmsnorm_exact}(bf16(x)) +
// mg_nvfp4_prefill_mxf4_quant_rows, bitwise: the whole scratch (both paths start from the same stale fill, so untouched
// alignment gaps compare equal too), the layout and the optional BF16 copy.
void test_fused_norm_quant(uint32_t M, uint32_t K, uint32_t T, bool x_f32, bool centered) {
    const float    eps = centered ? kMgRmsEps : 1e-6f;
    DBuf<uint16_t> w(K), xb(size_t(M) * K), xn(size_t(M) * K), xo(size_t(M) * K);
    DBuf<float>    xf(size_t(M) * K);
    for (uint32_t k = 0; k < K; ++k) w.p[k] = f2bf(float(g_rng.normal() * 0.3));
    for (size_t i = 0; i < xf.n; ++i) xf.p[i] = float(g_rng.normal() * 2.5);
    inject_norm_edge_rows(xf.p, M, K);
    for (size_t i = 0; i < xf.n; ++i) xb.p[i] = f2bf(xf.p[i]);  // == the fused launcher's F32 -> BF16 first rule
    std::memset(xo.p, 0xEE, xo.bytes());
    const uint64_t sbytes = mg_nvfp4_prefill_mxf4_scratch_bytes(M, K, T);
    DBuf<uint8_t>  s_ref(sbytes), s_fu(sbytes), s_fu2(sbytes);
    for (DBuf<uint8_t>* b : {&s_ref, &s_fu, &s_fu2}) std::memset(b->p, 0xCD, b->bytes());
    MgMxf4Rows   ar{}, af{}, af2{};
    const DType  dt = x_f32 ? DType::F32 : DType::BF16;
    const void*  xin = x_f32 ? static_cast<const void*>(xf.p) : static_cast<const void*>(xb.p);
    const Status sn  = centered ? mg_centered_rmsnorm_exact(g_s, xb.p, w.p, xn.p, M, K, eps)
                                : mg_rmsnorm_exact(g_s, xb.p, w.p, xn.p, M, K, eps);
    if (!st_ok(sn, "unfused norm") ||
        !st_ok(mg_nvfp4_prefill_mxf4_quant_rows(g_s, xn.p, M, K, T, s_ref.p, sbytes, &ar), "unfused quant") ||
        !st_ok(mg_rmsnorm_mxf4_quant_rows(g_s, xin, dt, w.p, eps, centered, M, K, T, s_fu.p, sbytes, &af, xo.p),
               "fused norm + quant"))
        return;
    const Status s2 = (centered && !x_f32)
                          ? mg_centered_rmsnorm_mxf4_quant_rows(g_s, xb.p, w.p, M, K, eps, T, s_fu2.p, sbytes, &af2)
                          : mg_rmsnorm_mxf4_quant_rows(g_s, xin, dt, w.p, eps, centered, M, K, T, s_fu2.p, sbytes, &af2);
    if (!st_ok(s2, "fused norm + quant (no BF16 copy)") || !sync_ok("fused norm + quant")) return;
    const bool lay = af.layout.total == ar.layout.total && af.layout.rows_padded == ar.layout.rows_padded &&
                     af.layout.q_row_bytes == ar.layout.q_row_bytes && af.layout.terms == ar.layout.terms &&
                     af2.layout.total == ar.layout.total && af.scratch == s_fu.p && af2.scratch == s_fu2.p;
    const bool scr  = std::memcmp(s_ref.p, s_fu.p, sbytes) == 0 && std::memcmp(s_ref.p, s_fu2.p, sbytes) == 0;
    const bool copy = std::memcmp(xn.p, xo.p, xn.bytes()) == 0;
    report(lay && scr && copy,
           "fused %s norm + quant M %u K %u T %u (%s x%s): scratch %s, BF16 copy %s, layout %s (BITWISE == unfused)",
           centered ? "centered" : "standard", M, K, T, x_f32 ? "F32" : "BF16", M > 4u ? ", zero / huge / Inf / NaN rows" : "",
           scr ? "==" : "DIFFERS", copy ? "==" : "DIFFERS", lay ? "ok" : "BAD");
}

// mg_post_norm_res_add_norm_mxf4_quant_rows (and the next-norm alias) == mg_centered_rmsnorm_res_add_exact(next_w) +
// quant_rows, bitwise: h_inout, the BF16 next-norm output and the whole scratch.
void test_fused_res_norm_quant(uint32_t M, uint32_t K, uint32_t T, bool o_f32, bool next_centered) {
    const float    peps = kMgPostNormEps, eps = kMgRmsEps;
    DBuf<uint16_t> pw(K), nw(K), ob(size_t(M) * K), h_ref(size_t(M) * K), h_fu(size_t(M) * K), h_fu2(size_t(M) * K);
    DBuf<uint16_t> xn(size_t(M) * K), xo(size_t(M) * K);
    DBuf<float>    of(size_t(M) * K);
    for (uint32_t k = 0; k < K; ++k) {
        pw.p[k] = f2bf(float(g_rng.normal() * 0.2));
        nw.p[k] = f2bf(float(g_rng.normal() * 0.2 + (next_centered ? 0.0 : 1.0)));
    }
    for (size_t i = 0; i < of.n; ++i) of.p[i] = float(g_rng.normal() * 0.8);
    inject_norm_edge_rows(of.p, M, K);
    for (size_t i = 0; i < of.n; ++i) ob.p[i] = f2bf(of.p[i]);
    fill_x(h_ref.p, h_ref.n, 3.0);
    std::memcpy(h_fu.p, h_ref.p, h_ref.bytes());
    std::memcpy(h_fu2.p, h_ref.p, h_ref.bytes());
    std::memset(xo.p, 0xEE, xo.bytes());
    const uint64_t sbytes = mg_nvfp4_prefill_mxf4_scratch_bytes(M, K, T);
    DBuf<uint8_t>  s_ref(sbytes), s_fu(sbytes), s_fu2(sbytes);
    for (DBuf<uint8_t>* b : {&s_ref, &s_fu, &s_fu2}) std::memset(b->p, 0xCD, b->bytes());
    MgMxf4Rows  ar{}, af{}, af2{};
    const DType dt = o_f32 ? DType::F32 : DType::BF16;
    const void* oin = o_f32 ? static_cast<const void*>(of.p) : static_cast<const void*>(ob.p);
    if (!st_ok(mg_centered_rmsnorm_res_add_exact(g_s, oin, dt, pw.p, h_ref.p, M, K, peps, nw.p, xn.p, eps, next_centered),
               "unfused res add + next norm") ||
        !st_ok(mg_nvfp4_prefill_mxf4_quant_rows(g_s, xn.p, M, K, T, s_ref.p, sbytes, &ar), "unfused quant") ||
        !st_ok(mg_post_norm_res_add_norm_mxf4_quant_rows(g_s, oin, dt, pw.p, h_fu.p, nw.p, M, K, peps, eps, next_centered,
                                                         T, s_fu.p, sbytes, &af, xo.p),
               "fused res add + norm + quant") ||
        !st_ok(mg_post_norm_res_add_next_norm_mxf4_quant_rows(g_s, oin, dt, pw.p, h_fu2.p, nw.p, M, K, peps, eps,
                                                              next_centered, T, s_fu2.p, sbytes, &af2),
               "fused (alias, no BF16 copy)") ||
        !sync_ok("fused res add + norm + quant"))
        return;
    const bool h_ok = std::memcmp(h_ref.p, h_fu.p, h_ref.bytes()) == 0 && std::memcmp(h_ref.p, h_fu2.p, h_ref.bytes()) == 0;
    const bool scr  = std::memcmp(s_ref.p, s_fu.p, sbytes) == 0 && std::memcmp(s_ref.p, s_fu2.p, sbytes) == 0;
    const bool copy = std::memcmp(xn.p, xo.p, xn.bytes()) == 0;
    const bool lay  = af.layout.total == ar.layout.total && af2.layout.total == ar.layout.total &&
                      af.layout.rows_padded == ar.layout.rows_padded;
    report(h_ok && scr && copy && lay,
           "fused post-norm res add + %s next norm + quant M %u K %u T %u (%s o): h %s, scratch %s, BF16 copy %s "
           "(BITWISE == unfused)",
           next_centered ? "centered" : "standard", M, K, T, o_f32 ? "F32" : "BF16", h_ok ? "==" : "DIFFERS",
           scr ? "==" : "DIFFERS", copy ? "==" : "DIFFERS");

    // W10: scalar staging (vec_io = false) is BITWISE == the default vectorized staging.
    DBuf<uint16_t> h_sc(size_t(M) * K);
    DBuf<uint8_t>  s_sc(sbytes);
    std::memset(s_sc.p, 0xCD, s_sc.bytes());
    fill_x(h_sc.p, h_sc.n, 3.0);
    DBuf<uint16_t> h_vc(size_t(M) * K);
    std::memcpy(h_vc.p, h_sc.p, h_sc.bytes());
    DBuf<uint8_t> s_vc(sbytes);
    std::memset(s_vc.p, 0xCD, s_vc.bytes());
    MgMxf4Rows asc{}, avc{};
    if (!st_ok(mg_post_norm_res_add_norm_mxf4_quant_rows(g_s, oin, dt, pw.p, h_sc.p, nw.p, M, K, peps, eps,
                                                         next_centered, T, s_sc.p, sbytes, &asc, nullptr, 0u, false),
               "scalar staging") ||
        !st_ok(mg_post_norm_res_add_norm_mxf4_quant_rows(g_s, oin, dt, pw.p, h_vc.p, nw.p, M, K, peps, eps,
                                                         next_centered, T, s_vc.p, sbytes, &avc),
               "vector staging") ||
        !sync_ok("vec_io equivalence"))
        return;
    const bool vio = std::memcmp(h_sc.p, h_vc.p, h_sc.bytes()) == 0 && std::memcmp(s_sc.p, s_vc.p, sbytes) == 0;
    report(vio, "fused res norm quant M %u K %u T %u: vec_io on == off (h and scratch) %s", M, K, T,
           vio ? "==" : "DIFFERS");
}

// Round 3 S1a: zero-SMEM register-direct res_norm_quant accuracy vs exact SMEM kernel (rel_l2 < 1e-4 on h and x_out,
// padded rows strictly zeroed, BF16 o, 16 B aligned o & h).
void test_r3_reg_norm_quant() {
    section("Round 3 S1a: zero-SMEM register-direct res_norm_quant accuracy (< 1e-4 rel_l2 vs exact)");
    struct Case {
        uint32_t M, K, T;
        bool     next_centered;
    };
    const Case cases[] = {
        {65u, 2048u, 1u, true},
        {130u, 4096u, 2u, false},
        {130u, kMgHiddenSize, 1u, true},
        {257u, kMgHiddenSize, 2u, false},
        {513u, kMgHiddenSize, 1u, true},
        {70u, kMgMaxNormDim, 2u, true},
    };
    auto bf16_rel_l2 = [](const uint16_t* a, const uint16_t* b, size_t n) -> double {
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double fa = bf2f(a[i]), fb = bf2f(b[i]);
            const double d  = fa - fb;
            num += d * d;
            den += fb * fb;
        }
        return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
    };
    for (const Case& c : cases) {
        const float    peps = kMgPostNormEps, eps = kMgRmsEps;
        DBuf<uint16_t> pw(c.K), nw(c.K), ob(size_t(c.M) * c.K);
        DBuf<uint16_t> h_ref(size_t(c.M) * c.K), h_reg(size_t(c.M) * c.K), h_reg2(size_t(c.M) * c.K);
        DBuf<uint16_t> x_ref(size_t(c.M) * c.K), x_reg(size_t(c.M) * c.K);
        for (uint32_t k = 0; k < c.K; ++k) {
            pw.p[k] = f2bf(float(g_rng.normal() * 0.2));
            nw.p[k] = f2bf(float(g_rng.normal() * 0.2 + (c.next_centered ? 0.0 : 1.0)));
        }
        fill_x(ob.p, ob.n, 0.8);
        fill_x(h_ref.p, h_ref.n, 3.0);
        std::memcpy(h_reg.p, h_ref.p, h_ref.bytes());
        std::memcpy(h_reg2.p, h_ref.p, h_ref.bytes());
        std::memset(x_ref.p, 0xEE, x_ref.bytes());
        std::memset(x_reg.p, 0xDD, x_reg.bytes());
        const uint64_t sbytes = mg_nvfp4_prefill_mxf4_scratch_bytes(c.M, c.K, c.T);
        DBuf<uint8_t>  s_ref(sbytes), s_reg(sbytes), s_reg2(sbytes);
        std::memset(s_ref.p, 0xCD, s_ref.bytes());
        std::memset(s_reg.p, 0xAB, s_reg.bytes());
        std::memset(s_reg2.p, 0xBC, s_reg2.bytes());
        MgMxf4Rows ar{}, ag{}, ag2{};
        if (!st_ok(mg_post_norm_res_add_norm_mxf4_quant_rows(g_s, ob.p, DType::BF16, pw.p, h_ref.p, nw.p, c.M, c.K,
                                                             peps, eps, c.next_centered, c.T, s_ref.p, sbytes, &ar,
                                                             x_ref.p, 0u, true, false),
                   "r3 ref res_norm_quant") ||
            !st_ok(mg_post_norm_res_add_norm_mxf4_quant_rows(g_s, ob.p, DType::BF16, pw.p, h_reg.p, nw.p, c.M, c.K,
                                                             peps, eps, c.next_centered, c.T, s_reg.p, sbytes, &ag,
                                                             x_reg.p, 0u, true, true),
                   "r3 reg_direct res_norm_quant") ||
            !st_ok(mg_post_norm_res_add_norm_mxf4_quant_rows(g_s, ob.p, DType::BF16, pw.p, h_reg2.p, nw.p, c.M, c.K,
                                                             peps, eps, c.next_centered, c.T, s_reg2.p, sbytes, &ag2,
                                                             nullptr, 0u, true, true),
                   "r3 reg_direct no x_out") ||
            !sync_ok("r3 reg_norm_quant"))
            return;
        const double h_err = bf16_rel_l2(h_reg.p, h_ref.p, h_ref.n);
        const double x_err = bf16_rel_l2(x_reg.p, x_ref.p, x_ref.n);
        const MgMxf4Layout& lg = ag.layout;
        bool same_nox = std::memcmp(h_reg.p, h_reg2.p, h_reg.bytes()) == 0 && ag2.layout.total == lg.total;
        for (uint32_t r = 0u; same_nox && r < lg.rows_padded; ++r) {
            const uint64_t row_bytes = uint64_t(lg.nkt) * lg.terms * 32u;
            if (std::memcmp(s_reg.p + lg.q_off + uint64_t(r) * lg.q_row_bytes,
                            s_reg2.p + lg.q_off + uint64_t(r) * lg.q_row_bytes, row_bytes) != 0)
                same_nox = false;
        }
        same_nox = same_nox &&
                   std::memcmp(s_reg.p + lg.s_off, s_reg2.p + lg.s_off,
                               static_cast<size_t>(uint64_t(lg.nkt) * lg.s_kt_bytes)) == 0 &&
                   std::memcmp(s_reg.p + lg.r_off, s_reg2.p + lg.r_off,
                               static_cast<size_t>(uint64_t(lg.rows_padded) * 4u)) == 0;
        // Verify padded rows [M, rows_padded) are strictly zeroed in s_reg (matching s_ref).
        bool pad_ok = ag.layout.total == ar.layout.total && ag.layout.rows_padded == ar.layout.rows_padded;
        for (uint32_t r = c.M; pad_ok && r < ag.layout.rows_padded; ++r) {
            const float rs = *reinterpret_cast<const float*>(s_reg.p + mg_mxf4_r_offset(ag.layout, r));
            if (rs != 0.0f) pad_ok = false;
        }
        report(h_err < 1e-4 && x_err < 1e-4 && same_nox && pad_ok,
               "r3 reg_norm_quant M=%u K=%u T=%u centered=%d: h_rel_l2=%.2e x_rel_l2=%.2e no_xout=%s pad=%s", c.M, c.K,
               c.T, int(c.next_centered), h_err, x_err, same_nox ? "==" : "DIFF", pad_ok ? "ok" : "FAIL");
    }
}

// Round 3 S1b: 512-row L2 strip-mining of (gate_up_swiglu_bm128 -> quant_rows_slice) + full-M mlp_down GEMM.
// Must be 100% 0-BIT IDENTICAL to unstripped gate_up_swiglu_bm128 -> quant_rows -> mlp_down.
void test_r3_l2_strip_exact() {
    section("Round 3 S1b: 512-row L2 strip (gate_up_swiglu_bm128 -> quant_rows_slice -> mlp_down) 0-bit exact");
    constexpr uint32_t kStrip = 512u;
    struct Case {
        uint32_t M, N, K, D_out, T;
    };
    const Case cases[] = {
        {513u, 256u, 6656u, 128u, 1u},   // 512 + 1 tail strip, T=1 (kGKt=2)
        {1024u, 256u, 6656u, 128u, 1u},  // exact 2 strips, T=1
        {1537u, 512u, 6656u, 256u, 2u},  // 3 strips + 1 tail row, T=2 (kGKt=1)
    };
    for (const Case& c : cases) {
        DBuf<uint16_t> x(size_t(c.M) * c.K);
        fill_x(x.p, x.n, 0.8);
        const uint64_t abytes = mg_nvfp4_prefill_mxf4_scratch_bytes(c.M, c.K, c.T);
        const uint64_t qbytes = mg_nvfp4_prefill_mxf4_scratch_bytes(c.M, c.N, c.T);
        DBuf<uint8_t>  ascr(abytes), q_full(qbytes), q_strip(qbytes);
        std::memset(q_full.p, 0xAA, q_full.bytes());
        std::memset(q_strip.p, 0x55, q_strip.bytes());
        MgMxf4Rows a{};
        if (!st_ok(mg_nvfp4_prefill_mxf4_quant_rows(g_s, x.p, c.M, c.K, c.T, ascr.p, abytes, &a), "r3 strip quant a"))
            return;
        DBuf<uint8_t> wg(size_t(c.N) * c.K / 2u), sbg(size_t(c.N) * c.K / 16u);
        DBuf<uint8_t> wu(size_t(c.N) * c.K / 2u), sbu(size_t(c.N) * c.K / 16u);
        DBuf<uint8_t> wd(size_t(c.D_out) * c.N / 2u), sbd(size_t(c.D_out) * c.N / 16u);
        fill_w(wg.p, sbg.p, c.N, c.K, false);
        fill_w(wu.p, sbu.p, c.N, c.K, false);
        fill_w(wd.p, sbd.p, c.D_out, c.N, false);
        const MgNvfp4Weight Wg{wg.p, sbg.p, 0.55f, c.N, c.K};
        const MgNvfp4Weight Wu{wu.p, sbu.p, 0.65f, c.N, c.K};
        const MgNvfp4Weight Wd{wd.p, sbd.p, 0.45f, c.D_out, c.N};

        DBuf<uint16_t> mgp_full(size_t(c.M) * c.N), mgp_strip(size_t(kStrip) * c.N);
        DBuf<uint16_t> out_full(size_t(c.M) * c.D_out), out_strip(size_t(c.M) * c.D_out);
        MgMxf4Rows     ad_full{}, ad_strip{};
        if (!st_ok(mg_nvfp4_prefill_mxf4_gate_up_swiglu_bm128(g_s, a, Wg, Wu, mgp_full.p), "r3 full gate_up") ||
            !st_ok(mg_nvfp4_prefill_mxf4_quant_rows(g_s, mgp_full.p, c.M, c.N, c.T, q_full.p, qbytes, &ad_full),
                   "r3 full quant") ||
            !st_ok(mg_nvfp4_prefill_mxf4_gemm(g_s, ad_full, Wd, out_full.p, DType::BF16), "r3 full down"))
            return;
        for (uint32_t m0 = 0u; m0 < c.M; m0 += kStrip) {
            const uint32_t sr = std::min(kStrip, c.M - m0);
            if (!st_ok(mg_nvfp4_prefill_mxf4_gate_up_swiglu_bm128(g_s, a, Wg, Wu, mgp_strip.p, m0, sr),
                       "r3 strip gate_up") ||
                !st_ok(mg_nvfp4_prefill_mxf4_quant_rows_slice(g_s, mgp_strip.p, sr, m0, c.M, c.N, c.T, q_strip.p,
                                                              qbytes, &ad_strip),
                       "r3 strip quant"))
                return;
        }
        if (!st_ok(mg_nvfp4_prefill_mxf4_gemm(g_s, ad_strip, Wd, out_strip.p, DType::BF16), "r3 strip down") ||
            !sync_ok("r3 l2 strip"))
            return;
        // Compare every live + padded byte of q, s, row_scale AND final mlp_down output (0-bit exact!).
        const MgMxf4Layout& lf = ad_full.layout;
        bool q_eq = (ad_strip.layout.total == lf.total);
        for (uint32_t r = 0u; q_eq && r < lf.rows_padded; ++r) {
            const uint64_t row_bytes = uint64_t(lf.nkt) * lf.terms * 32u;
            if (std::memcmp(q_full.p + lf.q_off + uint64_t(r) * lf.q_row_bytes,
                            q_strip.p + lf.q_off + uint64_t(r) * lf.q_row_bytes, row_bytes) != 0)
                q_eq = false;
        }
        const bool s_eq = q_eq && std::memcmp(q_full.p + lf.s_off, q_strip.p + lf.s_off,
                                              static_cast<size_t>(uint64_t(lf.nkt) * lf.s_kt_bytes)) == 0;
        const bool r_eq = s_eq && std::memcmp(q_full.p + lf.r_off, q_strip.p + lf.r_off,
                                              static_cast<size_t>(uint64_t(lf.rows_padded) * 4u)) == 0;
        const bool y_eq = std::memcmp(out_full.p, out_strip.p, out_full.bytes()) == 0;
        report(q_eq && s_eq && r_eq && y_eq,
               "r3 l2_strip M=%u N=%u K=%u T=%u: scratch(q=%s s=%s r=%s) down_gemm=%s (0-bit == unstripped)", c.M, c.N,
               c.K, c.T, q_eq ? "==" : "DIFF", s_eq ? "==" : "DIFF", r_eq ? "==" : "DIFF", y_eq ? "==" : "DIFF");

        // Guard checks on slice / row_off validation (on first case only).
        if (c.M == 513u) {
            MgMxf4Rows dummy{};
            const Status bad_ro = mg_nvfp4_prefill_mxf4_gate_up_swiglu_bm128(g_s, a, Wg, Wu, mgp_strip.p, 64u, 64u);
            const Status bad_do =
                mg_nvfp4_prefill_mxf4_quant_rows_slice(g_s, mgp_strip.p, 64u, 32u, c.M, c.N, c.T, q_strip.p, qbytes,
                                                       &dummy);
            const Status bad_rz =
                mg_nvfp4_prefill_mxf4_quant_rows_slice(g_s, mgp_strip.p, 64u, 0u, c.M, c.N, c.T, q_strip.p, qbytes,
                                                       &dummy, 0u, 513u);
            report(bad_ro.code == ErrorCode::InvalidArgument && bad_do.code == ErrorCode::InvalidArgument &&
                       bad_rz.code == ErrorCode::InvalidArgument,
                   "r3 l2_strip argument guards (unaligned row_off / dst_row_off / non-final rows_zero)");
        }
    }
}

// Argument guards of (A'): nothing enqueued on rejection (h / x copy / scratch untouched).
void test_fused_guards() {
    const uint32_t M = 8, K = 256, T = 2;
    DBuf<uint16_t> x(size_t(M) * K + 64u), w(K), h(size_t(M) * K), xo(size_t(M) * K + 16u);
    fill_x(x.p, x.n, 1.0);
    fill_x(w.p, w.n, 0.1);
    fill_x(h.p, h.n, 1.0);
    std::vector<uint16_t> h0(h.p, h.p + h.n);
    std::memset(xo.p, 0xEE, xo.bytes());
    const uint64_t sbytes = mg_nvfp4_prefill_mxf4_scratch_bytes(M, K, T);
    DBuf<uint8_t>  scr(sbytes + 256u);
    std::memset(scr.p, 0xCD, scr.bytes());
    MgMxf4Rows a{};
    auto       code = [](const Status& s) { return s.code; };
    auto       norm = [&](const void* xp, DType dt, const uint16_t* wp, uint32_t rows, uint32_t k, uint32_t terms,
                    void* sp, uint64_t sb, MgMxf4Rows* out, uint16_t* xop) {
        return code(mg_rmsnorm_mxf4_quant_rows(g_s, xp, dt, wp, kMgRmsEps, true, rows, k, terms, sp, sb, out, xop));
    };
    auto res = [&](const void* op, uint16_t* hp, const uint16_t* nwp, uint32_t k, void* sp, uint16_t* xop) {
        return code(mg_post_norm_res_add_norm_mxf4_quant_rows(g_s, op, DType::BF16, w.p, hp, nwp, M, k, kMgPostNormEps,
                                                              kMgRmsEps, true, T, sp, sbytes, &a, xop));
    };
    bool ok = true;
    ok = ok && norm(x.p, DType::BF16, w.p, 0u, K, T, scr.p, sbytes, &a, nullptr) == ErrorCode::Ok && a.layout.rows == 0u;
    ok = ok && norm(x.p, DType::BF16, w.p, M, K, 3u, scr.p, sbytes, &a, nullptr) == ErrorCode::InvalidArgument;
    ok = ok && norm(x.p, DType::BF16, w.p, M, K, T, scr.p, sbytes, nullptr, nullptr) == ErrorCode::InvalidArgument;
    ok = ok && norm(x.p, DType::BF16, nullptr, M, K, T, scr.p, sbytes, &a, nullptr) == ErrorCode::InvalidArgument;
    ok = ok && norm(x.p, DType::BF16, w.p, kMgMaxPrefillRows + 1u, K, T, scr.p, sbytes, &a, nullptr) ==
                   ErrorCode::InvalidArgument;
    ok = ok && norm(x.p, DType::BF16, w.p, M, K, T, scr.p, sbytes - 1u, &a, nullptr) == ErrorCode::InvalidArgument;
    ok = ok && norm(x.p, DType::BF16, w.p, M, K, T, scr.p + 8, sbytes, &a, nullptr) == ErrorCode::InvalidArgument;
    ok = ok && norm(x.p + 1, DType::BF16, w.p, M, K, T, scr.p, sbytes, &a, nullptr) == ErrorCode::InvalidArgument;
    ok = ok && norm(x.p, DType::BF16, w.p, M, K, T, scr.p, sbytes, &a, xo.p + 1) == ErrorCode::InvalidArgument;
    ok = ok && norm(x.p, DType::BF16, w.p, M, K, T, scr.p, sbytes, &a, x.p) == ErrorCode::InvalidArgument;  // x copy == x
    ok = ok && norm(x.p, DType::BF16, w.p, M, K, T, x.p, sbytes, &a, nullptr) != ErrorCode::Ok;  // scratch overlaps x
    ok = ok && norm(x.p, DType::F16, w.p, M, K, T, scr.p, sbytes, &a, nullptr) == ErrorCode::Unsupported;
    ok = ok && norm(x.p, DType::BF16, w.p, M, K + 16u, T, scr.p, sbytes * 2u, &a, nullptr) == ErrorCode::Unsupported;
    ok = ok && norm(x.p, DType::BF16, w.p, 1u, kMgMaxNormDim + 64u, T, scr.p, sbytes, &a, nullptr) == ErrorCode::Unsupported;
    report(ok, "mg_rmsnorm_mxf4_quant_rows guards: rows 0 Ok; terms 3 / null out / null w / rows > max / small or "
               "misaligned scratch / misaligned x / misaligned or aliasing BF16 copy => InvalidArgument; F16 / K %% 64 / "
               "K > 8192 => Unsupported");
    bool rok = true;
    rok = rok && res(x.p, nullptr, w.p, K, scr.p, nullptr) == ErrorCode::InvalidArgument;     // null h
    rok = rok && res(x.p, h.p, nullptr, K, scr.p, nullptr) == ErrorCode::InvalidArgument;     // null next_w
    rok = rok && res(h.p, h.p, w.p, K, scr.p, nullptr) == ErrorCode::InvalidArgument;         // o aliases h
    rok = rok && res(x.p, h.p, w.p, K, scr.p, h.p) == ErrorCode::InvalidArgument;             // copy aliases h
    rok = rok && res(x.p, h.p, w.p, K, h.p, nullptr) == ErrorCode::InvalidArgument;           // scratch overlaps h
    rok = rok && res(x.p, h.p, w.p, K + 16u, scr.p, nullptr) == ErrorCode::Unsupported;       // K % 64
    rok = rok && sync_ok("fused guards");
    uint64_t touched = 0;
    for (size_t i = 0; i < h.n; ++i) touched += h.p[i] != h0[i];
    for (size_t i = 0; i < xo.n; ++i) touched += xo.p[i] != 0xEEEEu;
    for (size_t i = 0; i < scr.n; ++i) touched += scr.p[i] != 0xCDu;
    report(rok && touched == 0u,
           "mg_post_norm_res_add_norm_mxf4_quant_rows guards: null h / next_w, o / BF16 copy / scratch aliasing h => "
           "InvalidArgument, K %% 64 => Unsupported; h / copy / scratch untouched (%" PRIu64 " touched)",
           touched);
}

// =====================================================================================================================
// Fused gate + quant (A'') vs the unfused exact elementwise launch + quant_rows (BITWISE)
// =====================================================================================================================
// BF16 bit patterns: finite edges (+-0, +-subnormal, +-1, +-100, exp(-g) over / underflow region |g| 87 .. 104) and
// non-finite / extreme ones (+-Inf, quiet / negative / signalling NaN payloads, +-max finite).
const uint16_t kGluFiniteEdges[] = {0x0000u, 0x8000u, 0x0001u, 0x807Fu, 0x0040u, 0x8005u, 0x3F80u, 0xBF80u,
                                    0x42C8u /* 100 */, 0xC2C8u /* -100 */, 0x42AEu /* 87 */, 0xC2AEu,
                                    0x42B1u /* 88.5 */, 0xC2B1u, 0x42D0u /* 104 */, 0xC2D0u};
const uint16_t kGluExtremeEdges[] = {0x7F80u, 0xFF80u, 0x7FC0u, 0xFFC1u, 0x7F81u, 0xFFFFu, 0x7F7Fu, 0xFF7Fu};
constexpr uint32_t kGluNumFinite  = sizeof(kGluFiniteEdges) / sizeof(kGluFiniteEdges[0]);
constexpr uint32_t kGluNumExtreme = sizeof(kGluExtremeEdges) / sizeof(kGluExtremeEdges[0]);

// One input element of row mode `mode` (rows cycle through the modes: row r uses r % 6).
uint16_t glu_value(uint32_t mode) {
    switch (mode) {
        case 0u:  // Gaussian + 1 / 8 finite edges
            return g_rng.below(8) == 0u ? kGluFiniteEdges[g_rng.below(kGluNumFinite)] : f2bf(float(g_rng.normal() * 2.5));
        case 1u:  // large magnitudes (exp(-g) overflow / underflow, +-100 scale)
            return f2bf(float(g_rng.normal() * 60.0));
        case 2u:  // Gaussian + 1 / 16 Inf / NaN / max finite (non-finite quantizer row)
            return g_rng.below(16) == 0u ? kGluExtremeEdges[g_rng.below(kGluNumExtreme)] : f2bf(float(g_rng.normal()));
        case 3u:  // +0 / -0 only (all-zero row)
            return g_rng.below(2) == 0u ? uint16_t(0x0000u) : uint16_t(0x8000u);
        case 4u:  // BF16 subnormals only
            return uint16_t((g_rng.below(2) << 15) | (1u + g_rng.below(0x7Fu)));
        default:  // small Gaussian + occasional +-100
            return g_rng.below(32) == 0u ? (g_rng.below(2) == 0u ? uint16_t(0x42C8u) : uint16_t(0xC2C8u))
                                         : f2bf(float(g_rng.normal() * 0.5));
    }
}
// exhaustive: the gate operand (SwiGLU gate / attention g) of element i is BF16 pattern i % 65536.
void fill_glu_inputs(bool swiglu, uint16_t* a, uint16_t* b, uint32_t M, uint32_t K, bool exhaustive) {
    for (uint32_t r = 0; r < M; ++r) {
        for (uint32_t c = 0; c < K; ++c) {
            const size_t i = size_t(r) * K + c;
            if (exhaustive) {
                const uint16_t pat   = uint16_t(i & 0xFFFFu);
                const uint16_t other = f2bf(float(g_rng.normal() * 1.5));
                a[i]                 = swiglu ? pat : other;
                b[i]                 = swiglu ? other : pat;
            } else {
                a[i] = glu_value(r % 6u);
                b[i] = glu_value(r % 6u);
            }
        }
    }
}

Status glu_fused(bool swiglu, const uint16_t* a, const uint16_t* b, uint32_t M, uint32_t K, uint32_t T, void* scr,
                 uint64_t sbytes, MgMxf4Rows* out, uint16_t* xo) {
    return swiglu ? mg_swiglu_mxf4_quant_rows(g_s, a, b, M, K, T, scr, sbytes, out, xo)
                  : mg_attn_gate_mxf4_quant_rows(g_s, a, b, M, K, T, scr, sbytes, out, xo);
}
Status glu_exact(bool swiglu, const uint16_t* a, const uint16_t* b, uint16_t* v, uint32_t M, uint32_t K) {
    return swiglu ? mg_swiglu_exact(g_s, a, b, v, M, K) : mg_attn_gate_exact(g_s, a, b, v, M, K);
}

// Fused == unfused, bitwise: whole scratch (same 0xCD stale fill => untouched gaps compare too), layout, BF16 copy,
// and in place on either input. Returns "" on success, else a description.
std::string glu_case(bool swiglu, uint32_t M, uint32_t K, uint32_t T, bool exhaustive) {
    const size_t   n = size_t(M) * K;
    DBuf<uint16_t> a(n), b(n), v(n), xo(n), ia(n), ib(n);
    fill_glu_inputs(swiglu, a.p, b.p, M, K, exhaustive);
    std::memcpy(ia.p, a.p, a.bytes());
    std::memcpy(ib.p, b.p, b.bytes());
    std::memset(xo.p, 0xEE, xo.bytes());
    const uint64_t sbytes = mg_nvfp4_prefill_mxf4_scratch_bytes(M, K, T);
    DBuf<uint8_t>  s_ref(sbytes), s_fu(sbytes), s_nc(sbytes), s_ia(sbytes), s_ib(sbytes);
    for (DBuf<uint8_t>* s : {&s_ref, &s_fu, &s_nc, &s_ia, &s_ib}) std::memset(s->p, 0xCD, s->bytes());
    MgMxf4Rows ar{}, af{}, an{}, aa{}, ab{};
    char       buf[256];
    auto fail = [&](const char* what, const Status& st) {
        std::snprintf(buf, sizeof(buf), "%s M %u K %u T %u: %s %s", swiglu ? "swiglu" : "attn_gate", M, K, T, what,
                      st.message.c_str());
        return std::string(buf);
    };
    if (Status st = glu_exact(swiglu, a.p, b.p, v.p, M, K); !st.ok()) return fail("exact", st);
    if (Status st = mg_nvfp4_prefill_mxf4_quant_rows(g_s, v.p, M, K, T, s_ref.p, sbytes, &ar); !st.ok())
        return fail("quant_rows", st);
    if (Status st = glu_fused(swiglu, a.p, b.p, M, K, T, s_fu.p, sbytes, &af, xo.p); !st.ok()) return fail("fused", st);
    if (Status st = glu_fused(swiglu, a.p, b.p, M, K, T, s_nc.p, sbytes, &an, nullptr); !st.ok())
        return fail("fused (no copy)", st);
    if (Status st = glu_fused(swiglu, ia.p, b.p, M, K, T, s_ia.p, sbytes, &aa, ia.p); !st.ok())
        return fail("fused (in place on input 0)", st);
    if (Status st = glu_fused(swiglu, a.p, ib.p, M, K, T, s_ib.p, sbytes, &ab, ib.p); !st.ok())
        return fail("fused (in place on input 1)", st);
    if (!sync_ok("fused gate + quant")) return fail("sync", Status::Ok());
    const bool lay = af.layout.total == ar.layout.total && af.layout.rows_padded == ar.layout.rows_padded &&
                     af.layout.q_row_bytes == ar.layout.q_row_bytes && af.layout.terms == ar.layout.terms &&
                     an.layout.total == ar.layout.total && aa.layout.total == ar.layout.total &&
                     ab.layout.total == ar.layout.total && af.scratch == s_fu.p && an.scratch == s_nc.p;
    const bool scr = std::memcmp(s_ref.p, s_fu.p, sbytes) == 0 && std::memcmp(s_ref.p, s_nc.p, sbytes) == 0 &&
                     std::memcmp(s_ref.p, s_ia.p, sbytes) == 0 && std::memcmp(s_ref.p, s_ib.p, sbytes) == 0;
    const bool copy = std::memcmp(v.p, xo.p, v.bytes()) == 0;
    const bool inpl = std::memcmp(v.p, ia.p, v.bytes()) == 0 && std::memcmp(v.p, ib.p, v.bytes()) == 0;
    if (lay && scr && copy && inpl) return std::string();
    size_t first = n;
    for (size_t i = 0; i < n && first == n; ++i)
        if (v.p[i] != xo.p[i]) first = i;
    std::snprintf(buf, sizeof(buf), "%s M %u K %u T %u: scratch %s, BF16 copy %s (first diff %zu), in place %s, layout %s",
                  swiglu ? "swiglu" : "attn_gate", M, K, T, scr ? "==" : "DIFFERS", copy ? "==" : "DIFFERS", first,
                  inpl ? "==" : "DIFFERS", lay ? "ok" : "BAD");
    return std::string(buf);
}

void test_glu_quant() {
    const uint32_t rows_l[] = {1u, 7u, 128u, 130u};
    const uint32_t ks_l[]   = {64u, 256u, 2048u, 9984u};
    for (const bool swiglu : {true, false}) {
        const char* name = swiglu ? "mg_swiglu_mxf4_quant_rows" : "mg_attn_gate_mxf4_quant_rows";
        for (uint32_t T = 1; T <= 2; ++T) {
            uint32_t    cases = 0, fails = 0;
            std::string first;
            for (const uint32_t M : rows_l) {
                for (const uint32_t K : ks_l) {
                    const std::string e = glu_case(swiglu, M, K, T, false);
                    ++cases;
                    if (!e.empty()) {
                        ++fails;
                        if (first.empty()) first = e;
                    }
                }
            }
            report(fails == 0u,
                   "%s T %u: rows {1, 7, 128, 130} x K {64, 256, 2048, 9984}, zero / -0 / subnormal / +-100 / "
                   "exp-overflow / Inf / NaN rows: %u / %u cases BITWISE == unfused (scratch, BF16 copy, in place)%s%s",
                   name, T, cases - fails, cases, first.empty() ? "" : "; first failure: ", first.c_str());
        }
        // Every other register-resident quantizer variant: (128 x 2), (128 x 4), (512 x 3) incl. the k limit.
        const uint32_t extra[][3] = {{37u, 4096u, 1u}, {33u, 8192u, 2u}, {70u, kMgInterSize, 2u}, {130u, kMgMxf4MaxRegK, 1u}};
        for (const auto& c : extra) {
            const std::string e = glu_case(swiglu, c[0], c[1], c[2], false);
            report(e.empty(), "%s M %u K %u T %u (quantizer variant %s): BITWISE == unfused%s%s", name, c[0], c[1], c[2],
                   c[1] <= 4096u ? "128 x 2" : (c[1] <= 8192u ? "128 x 4" : "512 x 3"), e.empty() ? "" : ": ",
                   e.c_str());
        }
        for (uint32_t T = 1; T <= 2; ++T) {
            const std::string e = glu_case(swiglu, 8u, 8192u, T, true);
            report(e.empty(), "%s T %u: all 65536 BF16 %s bit patterns (8 x 8192): BITWISE == unfused%s%s", name, T,
                   swiglu ? "gate" : "g", e.empty() ? "" : ": ", e.c_str());
        }
    }
}

// Argument guards of (A''): nothing enqueued on rejection (BF16 copy / scratch untouched).
void test_glu_guards() {
    const uint32_t M = 8, K = 256, T = 2;
    DBuf<uint16_t> a(size_t(M) * K + 64u), b(size_t(M) * K + 64u), xo(size_t(M) * K + 16u);
    fill_x(a.p, a.n, 1.0);
    fill_x(b.p, b.n, 1.0);
    std::memset(xo.p, 0xEE, xo.bytes());
    const uint64_t sbytes = mg_nvfp4_prefill_mxf4_scratch_bytes(M, K, T);
    DBuf<uint8_t>  scr(sbytes + 256u);
    std::memset(scr.p, 0xCD, scr.bytes());
    const ErrorCode IA = ErrorCode::InvalidArgument;
    const ErrorCode UN = ErrorCode::Unsupported;
    for (const bool swiglu : {true, false}) {
        MgMxf4Rows o{};
        auto       call = [&](const uint16_t* ap, const uint16_t* bp, uint32_t rows, uint32_t k, uint32_t terms, void* sp,
                        uint64_t sb, MgMxf4Rows* out, uint16_t* xop) {
            return glu_fused(swiglu, ap, bp, rows, k, terms, sp, sb, out, xop).code;
        };
        bool ok = true;
        ok = ok && call(a.p, b.p, 0u, K, T, scr.p, sbytes, &o, nullptr) == ErrorCode::Ok && o.layout.rows == 0u;
        ok = ok && call(a.p, b.p, M, K, 3u, scr.p, sbytes, &o, nullptr) == IA;
        ok = ok && call(a.p, b.p, M, K, T, scr.p, sbytes, nullptr, nullptr) == IA;
        ok = ok && call(nullptr, b.p, M, K, T, scr.p, sbytes, &o, nullptr) == IA;
        ok = ok && call(a.p, nullptr, M, K, T, scr.p, sbytes, &o, nullptr) == IA;
        ok = ok && call(a.p, b.p, M, K, T, nullptr, sbytes, &o, nullptr) == IA;
        ok = ok && call(a.p, b.p, kMgMaxPrefillRows + 1u, K, T, scr.p, sbytes, &o, nullptr) == IA;
        ok = ok && call(a.p, b.p, M, K, T, scr.p, sbytes - 1u, &o, nullptr) == IA;
        ok = ok && call(a.p, b.p, M, K, T, scr.p + 8, sbytes, &o, nullptr) == IA;
        ok = ok && call(a.p, b.p, M, K, T, scr.p, sbytes, &o, xo.p + 1) == IA;   // misaligned BF16 copy
        ok = ok && call(a.p, b.p, M, K, T, a.p, sbytes, &o, nullptr) == IA;      // scratch overlaps an input
        ok = ok && call(a.p, b.p, M, K, T, scr.p, sbytes, &o, reinterpret_cast<uint16_t*>(scr.p)) == IA;  // copy on scratch
        ok = ok && call(a.p, b.p, M, K, T, scr.p, sbytes, &o, a.p + 8) == IA;    // partial overlap with input 0
        ok = ok && call(a.p, b.p, M, K, T, scr.p, sbytes, &o, b.p + 8) == IA;    // partial overlap with input 1
        ok = ok && call(a.p, b.p, M, K + 16u, T, scr.p, sbytes * 2u, &o, nullptr) == UN;  // K % 64
        ok = ok && call(a.p, b.p, M, 0u, T, scr.p, sbytes, &o, nullptr) == UN;            // K 0
        ok = ok && call(a.p, b.p, 1u, kMgMxf4MaxRegK + 64u, T, scr.p, sbytes, &o, nullptr) == UN;  // K > reg limit
        ok = ok && call(a.p + 4, b.p, M, K, T, scr.p, sbytes, &o, nullptr) == UN;  // 8-byte aligned input 0
        ok = ok && call(a.p, b.p + 4, M, K, T, scr.p, sbytes, &o, nullptr) == UN;  // 8-byte aligned input 1
        ok = ok && sync_ok("fused gate guards");
        uint64_t touched = 0;
        for (size_t i = 0; i < xo.n; ++i) touched += xo.p[i] != 0xEEEEu;
        for (size_t i = 0; i < scr.n; ++i) touched += scr.p[i] != 0xCDu;
        report(ok && touched == 0u,
               "%s guards: rows 0 Ok; terms 3 / null out / inputs / scratch / rows > max / small or misaligned scratch / "
               "misaligned BF16 copy / scratch or partial input overlap => InvalidArgument; K %% 64 / K 0 / K > %u / "
               "misaligned inputs => Unsupported; copy / scratch untouched (%" PRIu64 " touched)",
               swiglu ? "mg_swiglu_mxf4_quant_rows" : "mg_attn_gate_mxf4_quant_rows", kMgMxf4MaxRegK, touched);
    }
}

// GEMM tile-selection audit: what the automatic selection picks for the MG-1.5 TP=2 shapes. On a 48-SM GB10 the
// makespan model (see mg_prefill_mxf4.cu) must pick BM 128 (cfg 0) for every N >= 2048 at M 1024 .. 4096, both T.
void test_tile_audit() {
    int sms = 0, dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {
        (void)cudaGetLastError();
        report(false, "tile audit: device query failed");
        return;
    }
    struct Shape {
        uint32_t    N, K;
        const char* what;
    };
    const Shape    shapes[] = {{6656u, 6656u, "[6656, 6656]"}, {2048u, 6656u, "[2048, 6656]"}, {128u, 6656u, "[128, 6656]"},
                               {6656u, 2048u, "[6656, 2048]"}, {9984u, 6656u, "[9984, 6656]"}, {6656u, 9984u, "[6656, 9984]"}};
    const uint32_t Ms[]     = {1024u, 2048u, 4096u};
    static const char* const kBM[] = {"128", " 64", " 32"};
    bool                     big_ok = true;
    std::printf("  %-14s %5s | %-17s | %-17s   (BM picked by mg_nvfp4_prefill_mxf4_auto_tile, BF16 out, %d SMs)\n",
                "[N, K]", "M", "T = 1", "T = 2", sms);
    for (const Shape& sh : shapes) {
        for (const uint32_t M : Ms) {
            const uint32_t t1 = mg_nvfp4_prefill_mxf4_auto_tile(M, sh.N, 1u, DType::BF16);
            const uint32_t t2 = mg_nvfp4_prefill_mxf4_auto_tile(M, sh.N, 2u, DType::BF16);
            std::printf("  %-14s %5u | BM %s (cfg %u)    | BM %s (cfg %u)\n", sh.what, M, kBM[t1 < 3u ? t1 : 1u], t1,
                        kBM[t2 < 3u ? t2 : 1u], t2);
            if (sh.N >= 2048u && (t1 != 0u || t2 != 0u)) big_ok = false;
        }
    }
    if (sms == 48) {
        report(big_ok, "tile audit (GB10, 48 SMs): BM 128 for every N >= 2048 shape at M {1024, 2048, 4096}, T {1, 2}");
    } else {
        std::printf("  (BM 128 for N >= 2048: %s — only asserted on a 48-SM GB10)\n", big_ok ? "yes" : "NO");
    }
}

// =====================================================================================================================
// Guards + resource audit
// =====================================================================================================================
void test_guards() {
    section("argument guards (nothing enqueued on rejection)");
    const uint32_t M = 8, N = 64, K = 128;
    DBuf<uint8_t>  w(size_t(N) * K / 2u + 64u), sb(size_t(N) * K / 16u + 64u);
    fill_w(w.p, sb.p, N, K, false);
    DBuf<uint16_t> x(size_t(M) * K + 64u);
    fill_x(x.p, size_t(M) * K, 1.0);
    const uint64_t sbytes = mg_nvfp4_prefill_mxf4_scratch_bytes(M, K);
    DBuf<uint8_t>  scr(sbytes + 256u);
    DBuf<float>    o(size_t(M) * N + 16u);
    std::memset(o.p, 0xFF, o.bytes());
    const MgNvfp4Weight W{w.p, sb.p, 1.0f, N, K};
    MgMxf4Rows          a{};
    auto                code = [](const Status& s) { return s.code; };
    bool                ok   = true;
    ok = ok && code(mg_nvfp4_prefill_mxf4_quant_rows(g_s, x.p, 0, K, 2, scr.p, sbytes, &a)) == ErrorCode::Ok && a.layout.rows == 0u;
    ok = ok && code(mg_nvfp4_prefill_mxf4_gemm(g_s, a, W, o.p, DType::F32)) == ErrorCode::Ok;  // rows 0 no-op
    ok = ok && code(mg_nvfp4_prefill_mxf4_quant_rows(g_s, x.p, M, K, 3, scr.p, sbytes, &a)) == ErrorCode::InvalidArgument;
    ok = ok && code(mg_nvfp4_prefill_mxf4_quant_rows(g_s, x.p, kMgMaxPrefillRows + 1u, K, 2, scr.p, sbytes, &a)) ==
                   ErrorCode::InvalidArgument;
    ok = ok && code(mg_nvfp4_prefill_mxf4_quant_rows(g_s, x.p, M, K, 2, scr.p, sbytes - 1u, &a)) == ErrorCode::InvalidArgument;
    ok = ok && code(mg_nvfp4_prefill_mxf4_quant_rows(g_s, x.p, M, K, 2, scr.p + 8, sbytes, &a)) == ErrorCode::InvalidArgument;
    ok = ok && code(mg_nvfp4_prefill_mxf4_quant_rows(g_s, x.p, M, K + 16u, 2, scr.p, sbytes * 2u, &a)) == ErrorCode::Unsupported;
    ok = ok && code(mg_nvfp4_prefill_mxf4_quant_rows(g_s, x.p + 4, M, K, 2, scr.p, sbytes, &a)) == ErrorCode::Unsupported;
    ok = ok && code(mg_nvfp4_prefill_mxf4_quant_rows(g_s, x.p, M, K, 2, scr.p, sbytes, nullptr)) == ErrorCode::InvalidArgument;
    ok = ok && code(mg_nvfp4_prefill_mxf4_quant_rows(g_s, x.p, M, K, 2, x.p, sbytes, &a)) != ErrorCode::Ok;  // x overlaps
    report(ok, "quant_rows guards: rows 0 Ok, terms 3 / rows > max / small / misaligned scratch / null out => "
               "InvalidArgument, K %% 64 / misaligned x => Unsupported, overlap rejected");
    ok = st_ok(mg_nvfp4_prefill_mxf4_quant_rows(g_s, x.p, M, K, 2, scr.p, sbytes, &a), "quant") && sync_ok("quant");
    MgNvfp4Weight Wk = W;
    Wk.k             = 2u * K;
    MgNvfp4Weight Wa = W;
    Wa.w             = w.p + 8;
    MgNvfp4Weight Ws = W;
    Ws.s_block       = sb.p + 2;
    MgMxf4Rows bad_l = a;
    bad_l.layout.q_row_bytes += 16u;
    ok = ok && code(mg_nvfp4_prefill_mxf4_gemm(g_s, a, Wk, o.p, DType::F32)) == ErrorCode::InvalidArgument;
    ok = ok && code(mg_nvfp4_prefill_mxf4_gemm(g_s, a, Wa, o.p, DType::F32)) == ErrorCode::Unsupported;
    ok = ok && code(mg_nvfp4_prefill_mxf4_gemm(g_s, a, Ws, o.p, DType::F32)) == ErrorCode::Unsupported;
    ok = ok && code(mg_nvfp4_prefill_mxf4_gemm(g_s, a, W, o.p, DType::F16)) == ErrorCode::Unsupported;
    ok = ok && code(mg_nvfp4_prefill_mxf4_gemm(g_s, a, W, o.p, DType::F32, N - 1u)) == ErrorCode::InvalidArgument;
    ok = ok && code(mg_nvfp4_prefill_mxf4_gemm(g_s, a, W, o.p, DType::F32, 0, 3)) == ErrorCode::InvalidArgument;
    ok = ok && code(mg_nvfp4_prefill_mxf4_gemm(g_s, a, W, o.p, DType::F32, 0, -2)) == ErrorCode::InvalidArgument;
    ok = ok && code(mg_nvfp4_prefill_mxf4_gemm(g_s, a, W, reinterpret_cast<uint8_t*>(o.p) + 2, DType::F32)) ==
                   ErrorCode::InvalidArgument;
    ok = ok && code(mg_nvfp4_prefill_mxf4_gemm(g_s, a, W, scr.p, DType::F32)) == ErrorCode::InvalidArgument;
    ok = ok && code(mg_nvfp4_prefill_mxf4_gemm(g_s, bad_l, W, o.p, DType::F32)) == ErrorCode::InvalidArgument;
    ok = ok && code(mg_nvfp4_prefill_mxf4(g_s, x.p, Wa, o.p, DType::F32, M, 2, scr.p, sbytes)) == ErrorCode::Unsupported;
    ok = ok && sync_ok("guards");
    uint64_t touched = 0;
    for (size_t i = 0; i < o.n; ++i) touched += fbits(o.p[i]) != 0xFFFFFFFFu;
    report(ok && touched == 0u, "gemm guards: k mismatch / ldo < n / bad tile_cfg / misaligned or overlapping out / "
                                "inconsistent layout => InvalidArgument, misaligned w / s_block / F16 => Unsupported; "
                                "output untouched (%" PRIu64 " touched)",
           touched);
}

void test_rows_zero_and_256x3() {
    section("Wave G11: rows_zero + pad32 + 256x3 variant + uint4 zero-fill");
    constexpr uint8_t  kSent   = 0xA5u;
    constexpr uint32_t kSent32 = 0xA5A5A5A5u;
    auto               check_rz = [&](const uint8_t* sr_buf, const uint8_t* sz_buf, const MgMxf4Layout& l, uint32_t rz) {
        const uint32_t qb = l.terms * (l.k / 2u);
        for (uint32_t r = 0u; r < l.rows_padded; ++r) {
            const uint8_t* qr = sr_buf + l.q_off + uint64_t(r) * l.q_row_bytes;
            const uint8_t* qz = sz_buf + l.q_off + uint64_t(r) * l.q_row_bytes;
            uint32_t       rr = 0u, rz_s = 0u;
            std::memcpy(&rr, sr_buf + mg_mxf4_r_offset(l, r), 4u);
            std::memcpy(&rz_s, sz_buf + mg_mxf4_r_offset(l, r), 4u);
            if (r < rz) {
                if (std::memcmp(qr, qz, qb) != 0 || rr != rz_s) return false;
            } else {
                for (uint32_t b = 0u; b < qb; ++b)
                    if (qz[b] != kSent) return false;
                if (rz_s != kSent32) return false;
            }
            for (uint32_t kt = 0u; kt < l.nkt; ++kt) {
                for (uint32_t t = 0u; t < l.terms; ++t) {
                    uint32_t sr = 0u, sz = 0u;
                    std::memcpy(&sr, sr_buf + mg_mxf4_s_offset(l, r, kt, t), 4u);
                    std::memcpy(&sz, sz_buf + mg_mxf4_s_offset(l, r, kt, t), 4u);
                    if (r < rz ? (sr != sz) : (sz != kSent32)) return false;
                }
            }
        }
        return true;
    };
    bool     all_ok = true;
    uint32_t cases  = 0u;
    for (uint32_t T : {1u, 2u}) {
        for (uint32_t K : {2048u, 6656u, 9984u, 12288u}) {
            for (uint32_t R : {1u, 16u, 31u, 32u, 64u}) {
                const uint32_t     rz = (R + 63u) & ~63u;
                const MgMxf4Layout l  = mg_nvfp4_prefill_mxf4_layout(R, K, T);
                DBuf<uint16_t>     x(size_t(R) * K), y(size_t(R) * K), w(K);
                fill_x(x.p, x.n, 1.5);
                fill_x(y.p, y.n, 1.5);
                fill_x(w.p, w.n, 0.25);
                inject_edge_rows(x.p, R, K, K, true);
                DBuf<uint8_t> s_ref(l.total), s_rz(l.total);
                MgMxf4Rows    ar{}, az{};
                // 1) Plain quant_rows
                std::memset(s_ref.p, kSent, l.total);
                std::memset(s_rz.p, kSent, l.total);
                if (!st_ok(mg_nvfp4_prefill_mxf4_quant_rows(g_s, x.p, R, K, T, s_ref.p, l.total, &ar, 0u, 0u),
                           "quant ref") ||
                    !st_ok(mg_nvfp4_prefill_mxf4_quant_rows(g_s, x.p, R, K, T, s_rz.p, l.total, &az, 0u, rz),
                           "quant rz") ||
                    !sync_ok("rows_zero quant"))
                    return;
                all_ok = all_ok && check_rz(s_ref.p, s_rz.p, l, rz);
                // 2) Fused centered_rmsnorm + quant (K <= 8192)
                if (K <= kMgMxf4MaxNormK) {
                    std::memset(s_ref.p, kSent, l.total);
                    std::memset(s_rz.p, kSent, l.total);
                    if (!st_ok(mg_centered_rmsnorm_mxf4_quant_rows(g_s, x.p, w.p, R, K, kMgRmsEps, T, s_ref.p, l.total,
                                                                   &ar, nullptr, 0u),
                               "norm quant ref") ||
                        !st_ok(mg_centered_rmsnorm_mxf4_quant_rows(g_s, x.p, w.p, R, K, kMgRmsEps, T, s_rz.p, l.total,
                                                                   &az, nullptr, rz),
                               "norm quant rz") ||
                        !sync_ok("rows_zero norm quant"))
                        return;
                    all_ok = all_ok && check_rz(s_ref.p, s_rz.p, l, rz);
                }
                // 3) Fused SwiGLU + quant (covers 256x3 at K = 9984 / 12288)
                std::memset(s_ref.p, kSent, l.total);
                std::memset(s_rz.p, kSent, l.total);
                if (!st_ok(mg_swiglu_mxf4_quant_rows(g_s, x.p, y.p, R, K, T, s_ref.p, l.total, &ar, nullptr, 0u),
                           "swiglu quant ref") ||
                    !st_ok(mg_swiglu_mxf4_quant_rows(g_s, x.p, y.p, R, K, T, s_rz.p, l.total, &az, nullptr, rz),
                           "swiglu quant rz") ||
                    !sync_ok("rows_zero swiglu quant"))
                    return;
                all_ok = all_ok && check_rz(s_ref.p, s_rz.p, l, rz);
                ++cases;
            }
        }
    }
    report(all_ok,
           "rows_zero=round_up(R, 64) + pad32 + 256x3 (%u cases, quant / norm+quant / swiglu+quant, K "
           "{2048,6656,9984,12288} x R {1,16,31,32,64} x T {1,2}): [0, 64) 0-bit == ref, [64, 128) sentinel untouched",
           cases);
}

void bench_verify_quant_pad() {
    section("micro-benchmark: verify quantizer rows_zero = 64 vs 128 (R = 32, TP=2 shapes)");
    constexpr uint32_t R = 32u, Kmax = 9984u;
    uint16_t*          x   = nullptr;
    uint8_t*           scr = nullptr;
    cudaEvent_t        e0 = nullptr, e1 = nullptr;
    const uint64_t     sb   = mg_nvfp4_prefill_mxf4_scratch_bytes(R, Kmax, 2u);
    const bool         have = cudaMalloc(reinterpret_cast<void**>(&x), size_t(R) * Kmax * 2u) == cudaSuccess &&
                      cudaMalloc(reinterpret_cast<void**>(&scr), sb) == cudaSuccess &&
                      cudaEventCreate(&e0) == cudaSuccess && cudaEventCreate(&e1) == cudaSuccess;
    bool ok = have;
    if (!have) {
        std::printf("  SKIP: could not allocate verify quant benchmark buffers\n");
        return;
    }
    std::vector<uint16_t> hx(size_t(R) * Kmax);
    for (auto& v : hx) v = f2bf(float(g_rng.normal()));
    ok = cudaMemcpyAsync(x, hx.data(), hx.size() * 2u, cudaMemcpyHostToDevice, g_s) == cudaSuccess &&
         cudaStreamSynchronize(g_s) == cudaSuccess;
    auto time_us = [&](int iters, auto&& fn) -> float {
        for (int i = 0; i < 5 && ok; ++i) ok = fn().ok();
        float ms = 0.0f;
        ok       = ok && cudaEventRecord(e0, g_s) == cudaSuccess;
        for (int i = 0; i < iters && ok; ++i) ok = fn().ok();
        ok = ok && cudaEventRecord(e1, g_s) == cudaSuccess && cudaEventSynchronize(e1) == cudaSuccess &&
             cudaEventElapsedTime(&ms, e0, e1) == cudaSuccess;
        return ok ? ms * 1000.0f / float(iters) : 0.0f;
    };
    std::printf("  %-22s %3s %5s %2s | %10s %10s | %7s\n", "shape", "R", "K", "T", "rz=128 us", "rz=64 us", "speedup");
    struct QCase {
        uint32_t    K;
        const char* what;
    };
    const QCase qcs[] = {{2048u, "at (QDl, 128x1)"}, {6656u, "x (D, 128x4)"}, {9984u, "mgp (Il, 256x3)"}};
    for (const QCase& qc : qcs) {
        for (uint32_t T = 1u; T <= 2u && ok; ++T) {
            MgMxf4Rows  a{};
            const float t128 = time_us(200, [&] {
                return mg_nvfp4_prefill_mxf4_quant_rows(g_s, x, R, qc.K, T, scr, sb, &a, 0u, 128u);
            });
            const float t64  = time_us(200, [&] {
                return mg_nvfp4_prefill_mxf4_quant_rows(g_s, x, R, qc.K, T, scr, sb, &a, 0u, 64u);
            });
            if (!ok) break;
            std::printf("  %-22s %3u %5u %2u | %10.3f %10.3f | %6.2fx\n", qc.what, R, qc.K, T, double(t128),
                        double(t64), double(t128) / double(t64));
        }
    }
    if (e0 != nullptr) (void)cudaEventDestroy(e0);
    if (e1 != nullptr) (void)cudaEventDestroy(e1);
    if (x != nullptr) (void)cudaFree(x);
    if (scr != nullptr) (void)cudaFree(scr);
    (void)cudaGetLastError();
    report(ok, "verify quantizer rows_zero=64 vs 128 micro-benchmark ran");
}

void test_attrs() {
    uint32_t     loc = 0, regs = 0, n = 0;
    const Status st  = mg_prefill_mxf4_kernel_attrs_for_test(&loc, &regs, &n);
    report(st.ok() && loc == 0u && regs <= 128u && n == kMgMxf4NumKernels,
           "resource audit: %u kernels (want %u), max localSizeBytes %u (want 0), max regs %u (<= 128)%s%s", n,
           kMgMxf4NumKernels, loc, regs, st.ok() ? "" : ": ", st.message.c_str());
}

// =====================================================================================================================
// Micro-benchmark (informational; never fails unless a launch fails)
// =====================================================================================================================
void bench(cublasLtHandle_t lt) {
    section("micro-benchmark: MXF4 W4A4 (T = 1 / 2) vs mg_nvfp4_gemm_prefill / cublaslt_cached (BF16 out)");
    struct Shape {
        uint32_t    N, K;
        const char* what;
    };
    const Shape    shapes[] = {{4096, 6656, "q/gate_proj TP1 (fused QG TP2)"}, {19968, 6656, "mlp gate/up TP1"},
                               {9984, 6656, "mlp gate/up TP2"},                {6656, 19968, "down_proj TP1"},
                               {6656, 9984, "down_proj TP2"},                  {6656, 2048, "o_proj TP2"}};
    const uint32_t Ms[]     = {128u, 512u, 2048u};
    const uint32_t Mmax = 2048u, NKmax = 19968u * 6656u, Kmax = 19968u, Nmax = 19968u;
    uint8_t *      w = nullptr, *sb = nullptr, *mscr = nullptr, *lws = nullptr;
    uint16_t *     x = nullptr, *out = nullptr, *wscr = nullptr;
    cudaEvent_t    e0 = nullptr, e1 = nullptr;
    const uint64_t mscr_b = mg_nvfp4_prefill_mxf4_scratch_bytes(Mmax, Kmax), wscr_b = uint64_t(NKmax) * 2u,
                   lws_b  = 32ull << 20;
    const bool have = cudaMalloc(reinterpret_cast<void**>(&w), NKmax / 2u) == cudaSuccess &&
                      cudaMalloc(reinterpret_cast<void**>(&sb), NKmax / 16u) == cudaSuccess &&
                      cudaMalloc(reinterpret_cast<void**>(&x), size_t(Mmax) * Kmax * 2u) == cudaSuccess &&
                      cudaMalloc(reinterpret_cast<void**>(&out), size_t(Mmax) * Nmax * 2u) == cudaSuccess &&
                      cudaMalloc(reinterpret_cast<void**>(&mscr), mscr_b) == cudaSuccess &&
                      cudaMalloc(reinterpret_cast<void**>(&wscr), wscr_b) == cudaSuccess &&
                      cudaMalloc(reinterpret_cast<void**>(&lws), lws_b) == cudaSuccess &&
                      cudaEventCreate(&e0) == cudaSuccess && cudaEventCreate(&e1) == cudaSuccess;
    bool ok = have;
    if (!have) std::printf("  SKIP: could not allocate the ~650 MB benchmark buffers\n");
    if (ok) {
        std::vector<uint16_t> hx(size_t(Mmax) * Kmax);
        for (auto& v : hx) v = f2bf(float(g_rng.normal()));
        ok = cudaMemsetAsync(w, 0x5A, NKmax / 2u, g_s) == cudaSuccess &&
             cudaMemsetAsync(sb, 0x38, NKmax / 16u, g_s) == cudaSuccess &&
             cudaMemcpyAsync(x, hx.data(), hx.size() * 2u, cudaMemcpyHostToDevice, g_s) == cudaSuccess &&
             cudaStreamSynchronize(g_s) == cudaSuccess;
    }
    auto time_ms = [&](int iters, auto&& fn) -> float {
        for (int i = 0; i < 2 && ok; ++i) ok = fn().ok();
        float ms = 0.0f;
        ok       = ok && cudaEventRecord(e0, g_s) == cudaSuccess;
        for (int i = 0; i < iters && ok; ++i) ok = fn().ok();
        ok = ok && cudaEventRecord(e1, g_s) == cudaSuccess && cudaEventSynchronize(e1) == cudaSuccess &&
             cudaEventElapsedTime(&ms, e0, e1) == cudaSuccess;
        return ok ? ms / float(iters) : 0.0f;
    };
    std::printf("  %-31s %5s %5s %4s | %8s %8s %8s %5s | %8s %8s %5s | %9s %9s | %6s %6s\n", "shape", "N", "K", "M",
                "q T1", "gemm T1", "TFLOPS", "tile", "q T2", "gemm T2", "tile", "lt-prefil", "lt-cached", "xT1", "xT2");
    for (const Shape& sh : shapes) {
        const MgNvfp4Weight W{w, sb, 1.0f, sh.N, sh.K};
        for (const uint32_t M : Ms) {
            if (!ok) break;
            const int  iters = M >= 2048u ? 5 : 10;
            MgMxf4Rows a1{}, a2{};
            const float q1 = time_ms(iters, [&] { return mg_nvfp4_prefill_mxf4_quant_rows(g_s, x, M, sh.K, 1, mscr, mscr_b, &a1); });
            const float g1 = time_ms(iters, [&] { return mg_nvfp4_prefill_mxf4_gemm(g_s, a1, W, out, DType::BF16); });
            const float q2 = time_ms(iters, [&] { return mg_nvfp4_prefill_mxf4_quant_rows(g_s, x, M, sh.K, 2, mscr, mscr_b, &a2); });
            const float g2 = time_ms(iters, [&] { return mg_nvfp4_prefill_mxf4_gemm(g_s, a2, W, out, DType::BF16); });
            const float lp = time_ms(iters, [&] {
                return mg_nvfp4_gemm_prefill(g_s, lt, x, W, out, DType::BF16, M, wscr, wscr_b, lws, lws_b);
            });
            const float lc = time_ms(iters, [&] {
                return mg_nvfp4_prefill_cublaslt_cached(g_s, lt, x, W, out, DType::BF16, M, wscr, wscr_b, lws, lws_b);
            });
            if (!ok) break;
            const double flop = 2.0 * double(M) * sh.N * sh.K;
            const double base = double(std::min(lp, lc));
            std::printf("  %-31s %5u %5u %4u | %8.4f %8.4f %8.1f %5u | %8.4f %8.4f %5u | %9.4f %9.4f | %5.2fx %5.2fx\n",
                        sh.what, sh.N, sh.K, M, double(q1), double(g1), flop / (double(g1) * 1e9),
                        mg_nvfp4_prefill_mxf4_auto_tile(M, sh.N, 1, DType::BF16), double(q2), double(g2),
                        mg_nvfp4_prefill_mxf4_auto_tile(M, sh.N, 2, DType::BF16), double(lp), double(lc),
                        base / double(q1 + g1), base / double(q2 + g2));
        }
    }
    std::printf("  (q = activation quantizer, amortised over every projection sharing x; xT = best cuBLASLt / (q + gemm))\n");
    if (e0 != nullptr) (void)cudaEventDestroy(e0);
    if (e1 != nullptr) (void)cudaEventDestroy(e1);
    for (void* p : {static_cast<void*>(w), static_cast<void*>(sb), static_cast<void*>(x), static_cast<void*>(out),
                    static_cast<void*>(mscr), static_cast<void*>(wscr), static_cast<void*>(lws)})
        if (p != nullptr) (void)cudaFree(p);
    (void)cudaGetLastError();
    if (have) report(ok, "micro-benchmark ran (6 Muse-Glimmer TP=1 / TP=2 shapes x M {128, 512, 2048})");
}

// Fused gate + quant (A'') vs unfused (exact elementwise launch + quant_rows) at M 2048: SwiGLU K 9984 (TP=2 I_local),
// attention gate K 2048 (TP=2 QD_local). Inputs are not modified (out-of-place BF16 copy / unfused intermediate).
void bench_glu() {
    section("micro-benchmark: fused gate + quant (A'') vs unfused exact elementwise + quant_rows");
    const uint32_t M = 2048u, Kmax = 9984u;
    const size_t   n = size_t(M) * Kmax;
    uint16_t *     a = nullptr, *b = nullptr, *v = nullptr;
    uint8_t*       scr = nullptr;
    cudaEvent_t    e0 = nullptr, e1 = nullptr;
    const uint64_t sb = mg_nvfp4_prefill_mxf4_scratch_bytes(M, Kmax, 2u);
    const bool have = cudaMalloc(reinterpret_cast<void**>(&a), n * 2u) == cudaSuccess &&
                      cudaMalloc(reinterpret_cast<void**>(&b), n * 2u) == cudaSuccess &&
                      cudaMalloc(reinterpret_cast<void**>(&v), n * 2u) == cudaSuccess &&
                      cudaMalloc(reinterpret_cast<void**>(&scr), sb) == cudaSuccess &&
                      cudaEventCreate(&e0) == cudaSuccess && cudaEventCreate(&e1) == cudaSuccess;
    bool ok = have;
    if (!have) std::printf("  SKIP: could not allocate the ~150 MB benchmark buffers\n");
    if (ok) {
        std::vector<uint16_t> h(n);
        for (auto& x : h) x = f2bf(float(g_rng.normal() * 2.0));
        ok = cudaMemcpyAsync(a, h.data(), n * 2u, cudaMemcpyHostToDevice, g_s) == cudaSuccess;
        for (auto& x : h) x = f2bf(float(g_rng.normal() * 2.0));
        ok = ok && cudaMemcpyAsync(b, h.data(), n * 2u, cudaMemcpyHostToDevice, g_s) == cudaSuccess &&
             cudaStreamSynchronize(g_s) == cudaSuccess;
    }
    auto time_ms = [&](int iters, auto&& fn) -> float {
        for (int i = 0; i < 2 && ok; ++i) ok = fn().ok();
        float ms = 0.0f;
        ok       = ok && cudaEventRecord(e0, g_s) == cudaSuccess;
        for (int i = 0; i < iters && ok; ++i) ok = fn().ok();
        ok = ok && cudaEventRecord(e1, g_s) == cudaSuccess && cudaEventSynchronize(e1) == cudaSuccess &&
             cudaEventElapsedTime(&ms, e0, e1) == cudaSuccess;
        return ok ? ms / float(iters) : 0.0f;
    };
    struct Case {
        bool        swiglu;
        uint32_t    K;
        const char* what;
    };
    const Case cases[] = {{true, 9984u, "SwiGLU (TP=2 I_local)"}, {false, 2048u, "attn gate (TP=2 QD_local)"}};
    std::printf("  %-27s %4s %5s %2s | %9s %9s %9s | %9s %9s | %7s %7s\n", "op", "M", "K", "T", "exact", "quant",
                "unfused", "fused", "fused+cp", "x", "x(+cp)");
    for (const Case& c : cases) {
        for (uint32_t T = 1; T <= 2 && ok; ++T) {
            const int   iters = 20;
            MgMxf4Rows  r{};
            const float te = time_ms(iters, [&] { return glu_exact(c.swiglu, a, b, v, M, c.K); });
            const float tq = time_ms(iters, [&] { return mg_nvfp4_prefill_mxf4_quant_rows(g_s, v, M, c.K, T, scr, sb, &r); });
            const float tu = time_ms(iters, [&] {
                const Status st = glu_exact(c.swiglu, a, b, v, M, c.K);
                return st.ok() ? mg_nvfp4_prefill_mxf4_quant_rows(g_s, v, M, c.K, T, scr, sb, &r) : st;
            });
            const float tf = time_ms(iters, [&] { return glu_fused(c.swiglu, a, b, M, c.K, T, scr, sb, &r, nullptr); });
            const float tc = time_ms(iters, [&] { return glu_fused(c.swiglu, a, b, M, c.K, T, scr, sb, &r, v); });
            if (!ok) break;
            std::printf("  %-27s %4u %5u %2u | %9.4f %9.4f %9.4f | %9.4f %9.4f | %6.2fx %6.2fx\n", c.what, M, c.K, T,
                        double(te), double(tq), double(tu), double(tf), double(tc), double(tu) / double(tf),
                        double(tu) / double(tc));
        }
    }
    std::printf("  (ms per call; unfused = exact elementwise + quant_rows back to back; fused+cp also writes the BF16 "
                "copy; x = unfused / fused)\n");
    if (e0 != nullptr) (void)cudaEventDestroy(e0);
    if (e1 != nullptr) (void)cudaEventDestroy(e1);
    for (void* p : {static_cast<void*>(a), static_cast<void*>(b), static_cast<void*>(v), static_cast<void*>(scr)})
        if (p != nullptr) (void)cudaFree(p);
    (void)cudaGetLastError();
    if (have) report(ok, "fused gate + quant micro-benchmark ran (SwiGLU M 2048 K 9984, attn gate M 2048 K 2048, T 1 / 2)");
}

void test_qkvg_and_gate_up_swiglu(bool do_bench) {
    section("Wave G12 P1: fused qkvg & gate_up_swiglu (0-bit parity + M=1024/2048 microbench)");
    const uint32_t D = 6656u, QDl = 2048u, Il = 9984u;
    const uint32_t Nq = QDl, Nk = 128u, Nv = 128u, Ng = QDl;
    for (uint32_t M : {37u, 129u}) {
        DBuf<uint16_t> x(size_t(M) * D);
        fill_x(x.p, x.n, 0.8);
        const uint64_t sbytes = mg_nvfp4_prefill_mxf4_scratch_bytes(M, D, 2u);
        DBuf<uint8_t>  scr(sbytes);
        MgMxf4Rows     a{};
        if (!st_ok(mg_nvfp4_prefill_mxf4_quant_rows(g_s, x.p, M, D, 2u, scr.p, sbytes, &a), "p1 quant")) return;
        DBuf<uint8_t> wq(size_t(Nq) * D / 2u), sbq(size_t(Nq) * D / 16u), wk(size_t(Nk) * D / 2u),
            sbk(size_t(Nk) * D / 16u), wv(size_t(Nv) * D / 2u), sbv(size_t(Nv) * D / 16u), wg(size_t(Ng) * D / 2u),
            sbg(size_t(Ng) * D / 16u);
        fill_w(wq.p, sbq.p, Nq, D, false);
        fill_w(wk.p, sbk.p, Nk, D, false);
        fill_w(wv.p, sbv.p, Nv, D, false);
        fill_w(wg.p, sbg.p, Ng, D, false);
        DBuf<uint16_t> oq(size_t(M) * Nq), ok(size_t(M) * Nk), ov(size_t(M) * Nv), og(size_t(M) * Ng);
        DBuf<uint16_t> rq(size_t(M) * Nq), rk(size_t(M) * Nk), rv(size_t(M) * Nv), rg(size_t(M) * Ng);
        const MgNvfp4Weight Wq{wq.p, sbq.p, 0.5f, Nq, D}, Wk{wk.p, sbk.p, 0.6f, Nk, D},
            Wv{wv.p, sbv.p, 0.7f, Nv, D}, Wg{wg.p, sbg.p, 0.8f, Ng, D};
        if (!st_ok(mg_nvfp4_prefill_mxf4_qkvg(g_s, a, Wq, Wk, Wv, Wg, oq.p, ok.p, ov.p, og.p), "qkvg") ||
            !st_ok(mg_nvfp4_prefill_mxf4_gemm(g_s, a, Wq, rq.p, DType::BF16), "q ref") ||
            !st_ok(mg_nvfp4_prefill_mxf4_gemm(g_s, a, Wk, rk.p, DType::BF16), "k ref") ||
            !st_ok(mg_nvfp4_prefill_mxf4_gemm(g_s, a, Wv, rv.p, DType::BF16), "v ref") ||
            !st_ok(mg_nvfp4_prefill_mxf4_gemm(g_s, a, Wg, rg.p, DType::BF16), "g ref") || !sync_ok("qkvg"))
            return;
        const bool same = std::memcmp(oq.p, rq.p, oq.bytes()) == 0 && std::memcmp(ok.p, rk.p, ok.bytes()) == 0 &&
                          std::memcmp(ov.p, rv.p, ov.bytes()) == 0 && std::memcmp(og.p, rg.p, og.bytes()) == 0;
        report(same, "qkvg M %u (QDl=%u, K=%u) 0-bit identical to 4x gemm", M, QDl, D);
    }
    if (do_bench) {
        cudaEvent_t e0 = nullptr, e1 = nullptr;
        if (cudaEventCreate(&e0) == cudaSuccess && cudaEventCreate(&e1) == cudaSuccess) {
            for (uint32_t M : {1024u, 2048u}) {
                DBuf<uint16_t> x(size_t(M) * D);
                fill_x(x.p, x.n, 0.8);
                const uint64_t sbytes = mg_nvfp4_prefill_mxf4_scratch_bytes(M, D, 2u);
                DBuf<uint8_t>  scr(sbytes);
                MgMxf4Rows     a{};
                if (!st_ok(mg_nvfp4_prefill_mxf4_quant_rows(g_s, x.p, M, D, 2u, scr.p, sbytes, &a), "bench quant"))
                    break;
                DBuf<uint8_t> wq(size_t(QDl) * D / 2u), sbq(size_t(QDl) * D / 16u), wk(size_t(128u) * D / 2u),
                    sbk(size_t(128u) * D / 16u), wv(size_t(128u) * D / 2u), sbv(size_t(128u) * D / 16u),
                    wg(size_t(QDl) * D / 2u), sbg(size_t(QDl) * D / 16u);
                DBuf<uint16_t> oq(size_t(M) * QDl), ok(size_t(M) * 128u), ov(size_t(M) * 128u), og(size_t(M) * QDl);
                const MgNvfp4Weight Wq{wq.p, sbq.p, 0.5f, QDl, D}, Wk{wk.p, sbk.p, 0.6f, 128u, D},
                    Wv{wv.p, sbv.p, 0.7f, 128u, D}, Wg{wg.p, sbg.p, 0.8f, QDl, D};
                float ms4 = 0.0f, ms1 = 0.0f;
                (void)cudaEventRecord(e0, g_s);
                for (int i = 0; i < 5; ++i) {
                    (void)mg_nvfp4_prefill_mxf4_gemm(g_s, a, Wq, oq.p, DType::BF16);
                    (void)mg_nvfp4_prefill_mxf4_gemm(g_s, a, Wk, ok.p, DType::BF16);
                    (void)mg_nvfp4_prefill_mxf4_gemm(g_s, a, Wv, ov.p, DType::BF16);
                    (void)mg_nvfp4_prefill_mxf4_gemm(g_s, a, Wg, og.p, DType::BF16);
                }
                (void)cudaEventRecord(e1, g_s);
                (void)cudaEventSynchronize(e1);
                (void)cudaEventElapsedTime(&ms4, e0, e1);
                (void)cudaEventRecord(e0, g_s);
                for (int i = 0; i < 5; ++i) (void)mg_nvfp4_prefill_mxf4_qkvg(g_s, a, Wq, Wk, Wv, Wg, oq.p, ok.p, ov.p, og.p);
                (void)cudaEventRecord(e1, g_s);
                (void)cudaEventSynchronize(e1);
                (void)cudaEventElapsedTime(&ms1, e0, e1);
                std::printf("  bench qkvg M=%u D=%u QDl=%u: 4x gemm %.4f ms vs fused %.4f ms (%.2fx)\n", M, D, QDl,
                            double(ms4) / 5.0, double(ms1) / 5.0, double(ms4) / double(ms1));
                (void)Il;
            }
            (void)cudaEventDestroy(e0);
            (void)cudaEventDestroy(e1);
        }
    }
}

void test_r1_qkvg_bm128(bool do_bench) {
    section("Round 1: BM128 split-col fused q | k | v | gate (0-bit oracle vs 4 separate GEMMs)");
    struct Case {
        uint32_t M, NQ, NK, K, T;
    };
    const Case cases[] = {
        {1u, 64u, 16u, 64u, 1u},        // K % 128 != 0 (kGKt=1), single row, partial k / v tile
        {37u, 63u, 65u, 128u, 1u},      // odd N (unpaired last column) in both pairs, kGKt=2
        {129u, 193u, 31u, 256u, 2u},    // multi-BM128 tile, T=2
        {1100u, 256u, 128u, 192u, 1u},  // more than kGroupM = 8 row tiles => several CTA raster groups
        {130u, 4096u, 256u, 6656u, 1u}, // MG-1.5 TP=1 shapes
        {257u, 2048u, 128u, 6656u, 2u}, // MG-1.5 TP=2 shapes, T=2
    };
    const auto guard = uint16_t(0x7E57u);
    for (const Case& c : cases) {
        DBuf<uint16_t> x(size_t(c.M) * c.K);
        fill_x(x.p, x.n, 0.8);
        const uint64_t sbytes = mg_nvfp4_prefill_mxf4_scratch_bytes(c.M, c.K, c.T);
        DBuf<uint8_t>  scr(sbytes);
        MgMxf4Rows     a{};
        if (!st_ok(mg_nvfp4_prefill_mxf4_quant_rows(g_s, x.p, c.M, c.K, c.T, scr.p, sbytes, &a), "r1 quant a")) return;
        const uint32_t n[4]  = {c.NQ, c.NK, c.NK, c.NQ};
        const float    ss[4] = {0.55f, 0.35f, 0.75f, 0.65f};
        std::vector<std::unique_ptr<DBuf<uint8_t>>>  w, sb;
        std::vector<std::unique_ptr<DBuf<uint16_t>>> out, ref;
        MgNvfp4Weight                                W[4];
        bool                                         ok = true;
        for (uint32_t i = 0; i < 4u; ++i) {
            w.push_back(std::make_unique<DBuf<uint8_t>>(size_t(n[i]) * c.K / 2u));
            sb.push_back(std::make_unique<DBuf<uint8_t>>(size_t(n[i]) * c.K / 16u));
            fill_w(w[i]->p, sb[i]->p, n[i], c.K, false);
            W[i] = MgNvfp4Weight{w[i]->p, sb[i]->p, ss[i], n[i], c.K};
            out.push_back(std::make_unique<DBuf<uint16_t>>(size_t(c.M) * n[i] + 64u));  // + guard tail
            ref.push_back(std::make_unique<DBuf<uint16_t>>(size_t(c.M) * n[i]));
            std::fill_n(out[i]->p, out[i]->n, guard);
            ok = ok && st_ok(mg_nvfp4_prefill_mxf4_gemm(g_s, a, W[i], ref[i]->p, DType::BF16), "r1 ref gemm");
        }
        if (!ok || !st_ok(mg_nvfp4_prefill_mxf4_qkvg_bm128(g_s, a, W[0], W[1], W[2], W[3], out[0]->p, out[1]->p, out[2]->p,
                                                           out[3]->p),
                          "r1 qkvg bm128") ||
            !sync_ok("r1 qkvg bm128"))
            return;
        bool eq = true, tail = true;
        for (uint32_t i = 0; i < 4u; ++i) {
            eq = eq && std::memcmp(out[i]->p, ref[i]->p, ref[i]->bytes()) == 0;
            for (size_t j = ref[i]->n; j < out[i]->n; ++j) tail = tail && out[i]->p[j] == guard;
        }
        report(eq && tail, "bm128 qkvg M=%u NQ=%u NK=%u K=%u T=%u: 0-bit == 4 GEMMs (%d), no write past the outputs (%d)", c.M,
               c.NQ, c.NK, c.K, c.T, int(eq), int(tail));
        if (c.NQ == 64u) {  // pair shape mismatch => Unsupported (the engine then runs the 4 GEMMs)
            const Status bs = mg_nvfp4_prefill_mxf4_qkvg_bm128(g_s, a, W[0], W[1], W[3], W[3], out[0]->p, out[1]->p,
                                                               out[2]->p, out[3]->p);
            report(!bs.ok() && bs.code == ErrorCode::Unsupported, "bm128 qkvg: n(k) != n(v) => Unsupported");
        }
    }
    if (!do_bench) return;
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    if (cudaEventCreate(&e0) != cudaSuccess || cudaEventCreate(&e1) != cudaSuccess) return;
    const uint32_t D = 6656u, NQ = 4096u, NK = 256u;
    for (const uint32_t M : {1024u, 2048u, 4096u}) {
        DBuf<uint16_t> x(size_t(M) * D), q(size_t(M) * NQ), g(size_t(M) * NQ), k(size_t(M) * NK), v(size_t(M) * NK);
        fill_x(x.p, x.n, 0.8);
        const uint64_t sbytes = mg_nvfp4_prefill_mxf4_scratch_bytes(M, D, 1u);
        DBuf<uint8_t>  scr(sbytes), w(size_t(NQ) * D / 2u), sb(size_t(NQ) * D / 16u);
        fill_w(w.p, sb.p, NQ, D, false);
        const MgNvfp4Weight Wq{w.p, sb.p, 0.5f, NQ, D}, Wk{w.p, sb.p, 0.5f, NK, D};
        MgMxf4Rows          a{};
        if (!st_ok(mg_nvfp4_prefill_mxf4_quant_rows(g_s, x.p, M, D, 1u, scr.p, sbytes, &a), "r1 bench quant")) break;
        float ms4 = 0.0f, ms1 = 0.0f;
        (void)cudaEventRecord(e0, g_s);
        for (int i = 0; i < 5; ++i) {
            (void)mg_nvfp4_prefill_mxf4_gemm(g_s, a, Wq, q.p, DType::BF16);
            (void)mg_nvfp4_prefill_mxf4_gemm(g_s, a, Wk, k.p, DType::BF16);
            (void)mg_nvfp4_prefill_mxf4_gemm(g_s, a, Wk, v.p, DType::BF16);
            (void)mg_nvfp4_prefill_mxf4_gemm(g_s, a, Wq, g.p, DType::BF16);
        }
        (void)cudaEventRecord(e1, g_s);
        (void)cudaEventSynchronize(e1);
        (void)cudaEventElapsedTime(&ms4, e0, e1);
        (void)cudaEventRecord(e0, g_s);
        for (int i = 0; i < 5; ++i) (void)mg_nvfp4_prefill_mxf4_qkvg_bm128(g_s, a, Wq, Wk, Wk, Wq, q.p, k.p, v.p, g.p);
        (void)cudaEventRecord(e1, g_s);
        (void)cudaEventSynchronize(e1);
        (void)cudaEventElapsedTime(&ms1, e0, e1);
        std::printf("  bench qkvg_bm128 M=%u: 4x gemm %.4f ms vs fused %.4f ms (%.2fx)\n", M, double(ms4) / 5.0,
                    double(ms1) / 5.0, double(ms4) / double(ms1));
    }
    (void)cudaEventDestroy(e0);
    (void)cudaEventDestroy(e1);
}

void test_w12_gate_up_swiglu_bm128(bool do_bench) {
    section("Wave 12: BM128 split-col fused gate_up_swiglu (0-bit oracle vs unfused gate_up + glu_quant)");
    struct Case {
        uint32_t M, N, K, T;
    };
    const Case cases[] = {
        {1u, 64u, 64u, 1u},        // K % 128 != 0 (kGKt=1), single row
        {37u, 63u, 128u, 1u},      // odd N < 64, partial M, kGKt=2
        {129u, 193u, 256u, 2u},    // odd N > 128, multi-BM128 tile, T=2
        {130u, 256u, 6656u, 1u},   // MG-1.5 D=6656 (kGKt=2), 2 BM128 tiles, N%64==0
        {257u, 512u, 6656u, 2u},   // MG-1.5 D=6656, 3 BM128 tiles, T=2
    };
    for (const Case& c : cases) {
        DBuf<uint16_t> x(size_t(c.M) * c.K);
        fill_x(x.p, x.n, 0.8);
        const uint64_t sbytes = mg_nvfp4_prefill_mxf4_scratch_bytes(c.M, c.K, c.T);
        DBuf<uint8_t>  scr(sbytes);
        MgMxf4Rows     a{};
        if (!st_ok(mg_nvfp4_prefill_mxf4_quant_rows(g_s, x.p, c.M, c.K, c.T, scr.p, sbytes, &a), "w12 quant a")) return;
        DBuf<uint8_t> wg(size_t(c.N) * c.K / 2u), sbg(size_t(c.N) * c.K / 16u);
        DBuf<uint8_t> wu(size_t(c.N) * c.K / 2u), sbu(size_t(c.N) * c.K / 16u);
        fill_w(wg.p, sbg.p, c.N, c.K, false);
        fill_w(wu.p, sbu.p, c.N, c.K, false);
        const MgNvfp4Weight Wg{wg.p, sbg.p, 0.55f, c.N, c.K};
        const MgNvfp4Weight Wu{wu.p, sbu.p, 0.65f, c.N, c.K};

        DBuf<uint16_t> out_bm128(size_t(c.M) * c.N);
        DBuf<uint16_t> ref_g(size_t(c.M) * c.N), ref_u(size_t(c.M) * c.N), ref_bf(size_t(c.M) * c.N);
        if (!st_ok(mg_nvfp4_prefill_mxf4_gate_up_swiglu_bm128(g_s, a, Wg, Wu, out_bm128.p), "w12 bm128") ||
            !st_ok(mg_nvfp4_prefill_mxf4_gemm(g_s, a, Wg, ref_g.p, DType::BF16), "w12 ref gate") ||
            !st_ok(mg_nvfp4_prefill_mxf4_gemm(g_s, a, Wu, ref_u.p, DType::BF16), "w12 ref up") ||
            !st_ok(mg_swiglu_exact(g_s, ref_g.p, ref_u.p, ref_bf.p, c.M, c.N), "w12 ref swiglu") || !sync_ok("w12 bf16"))
            return;
        const bool bf16_eq = std::memcmp(out_bm128.p, ref_bf.p, out_bm128.bytes()) == 0;
        report(bf16_eq, "bm128 gate_up_swiglu M=%u N=%u K=%u T=%u: 0-bit == unfused gate_up + swiglu", c.M, c.N, c.K,
               c.T);

        // When N is MXF4-quantizable (N >= 64, N % 64 == 0), also verify 0-bit exact MXF4 scratch match vs unfused
        // gate_up + mg_swiglu_mxf4_quant_rows!
        if (c.N >= 64u && (c.N % 64u) == 0u) {
            const uint64_t qbytes = mg_nvfp4_prefill_mxf4_scratch_bytes(c.M, c.N, c.T);
            DBuf<uint8_t>  q_bm128(qbytes), q_ref(qbytes);
            MgMxf4Rows     r_bm128{}, r_ref{};
            if (!st_ok(mg_nvfp4_prefill_mxf4_quant_rows(g_s, out_bm128.p, c.M, c.N, c.T, q_bm128.p, qbytes, &r_bm128),
                       "w12 quant bm128") ||
                !st_ok(mg_swiglu_mxf4_quant_rows(g_s, ref_g.p, ref_u.p, c.M, c.N, c.T, q_ref.p, qbytes, &r_ref),
                       "w12 ref glu_quant") ||
                !sync_ok("w12 quant"))
                return;
            const bool q_eq = r_bm128.layout.total == r_ref.layout.total &&
                              std::memcmp(q_bm128.p, q_ref.p, static_cast<size_t>(r_ref.layout.total)) == 0;
            report(q_eq, "bm128 gate_up_swiglu + quant M=%u N=%u K=%u T=%u: 0-bit == unfused gate_up + glu_quant", c.M,
                   c.N, c.K, c.T);
        }
    }
    if (do_bench) {
        cudaEvent_t e0 = nullptr, e1 = nullptr;
        if (cudaEventCreate(&e0) == cudaSuccess && cudaEventCreate(&e1) == cudaSuccess) {
            const uint32_t D = 6656u, Il = 9984u;
            for (uint32_t M : {1024u, 2048u}) {
                DBuf<uint16_t> x(size_t(M) * D);
                fill_x(x.p, x.n, 0.8);
                const uint64_t sbytes = mg_nvfp4_prefill_mxf4_scratch_bytes(M, D, 1u);
                const uint64_t qbytes = mg_nvfp4_prefill_mxf4_scratch_bytes(M, Il, 1u);
                DBuf<uint8_t>  scr(sbytes), qscr(qbytes);
                MgMxf4Rows     a{}, ad{};
                if (!st_ok(mg_nvfp4_prefill_mxf4_quant_rows(g_s, x.p, M, D, 1u, scr.p, sbytes, &a), "w12 bench quant"))
                    break;
                DBuf<uint8_t>  wg(size_t(Il) * D / 2u), sbg(size_t(Il) * D / 16u);
                DBuf<uint8_t>  wu(size_t(Il) * D / 2u), sbu(size_t(Il) * D / 16u);
                DBuf<uint16_t> mgp(size_t(M) * Il), mup(size_t(M) * Il);
                const MgNvfp4Weight Wg{wg.p, sbg.p, 0.5f, Il, D}, Wu{wu.p, sbu.p, 0.6f, Il, D};
                float ms_unfused = 0.0f, ms_bm128 = 0.0f;
                (void)cudaEventRecord(e0, g_s);
                for (int i = 0; i < 5; ++i) {
                    (void)mg_nvfp4_prefill_mxf4_gemm(g_s, a, Wg, mgp.p, DType::BF16);
                    (void)mg_nvfp4_prefill_mxf4_gemm(g_s, a, Wu, mup.p, DType::BF16);
                    (void)mg_swiglu_mxf4_quant_rows(g_s, mgp.p, mup.p, M, Il, 1u, qscr.p, qbytes, &ad);
                }
                (void)cudaEventRecord(e1, g_s);
                (void)cudaEventSynchronize(e1);
                (void)cudaEventElapsedTime(&ms_unfused, e0, e1);
                (void)cudaEventRecord(e0, g_s);
                for (int i = 0; i < 5; ++i) {
                    (void)mg_nvfp4_prefill_mxf4_gate_up_swiglu_bm128(g_s, a, Wg, Wu, mgp.p);
                    (void)mg_nvfp4_prefill_mxf4_quant_rows(g_s, mgp.p, M, Il, 1u, qscr.p, qbytes, &ad);
                }
                (void)cudaEventRecord(e1, g_s);
                (void)cudaEventSynchronize(e1);
                (void)cudaEventElapsedTime(&ms_bm128, e0, e1);
                std::printf("  bench gate_up_bm128 M=%u D=%u Il=%u T=1: unfused %.4f ms vs bm128 %.4f ms (%.2fx)\n", M,
                            D, Il, double(ms_unfused) / 5.0, double(ms_bm128) / 5.0,
                            double(ms_unfused) / double(ms_bm128));
            }
            (void)cudaEventDestroy(e0);
            (void)cudaEventDestroy(e1);
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = true;
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], "--no-bench") == 0) do_bench = false;
    std::printf("=== stator Muse-Glimmer MXF4 prefill (tests/muse_glimmer/test_mg_prefill_mxf4) ===\n");
    test_cpu();

    int               n_dev = 0;
    const cudaError_t pe    = cudaGetDeviceCount(&n_dev);
    if (pe != cudaSuccess || n_dev == 0) {
        std::printf("\nSKIP: no CUDA device (%s) -- GPU tests not run\n", cudaGetErrorString(pe));
        (void)cudaGetLastError();
        print_summary();
        return g_failures != 0 ? 1 : 77;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess)
        std::printf("Device: %s (sm_%d%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    if (!mg_nvfp4_prefill_mxf4_device_ok()) {
        std::printf("\nSKIP: device < sm_120 (no mxf4nvf4 mma.sync) -- GPU tests not run\n");
        print_summary();
        return g_failures != 0 ? 1 : 77;
    }
    if (cudaStreamCreate(&g_s) != cudaSuccess) {
        report(false, "cudaStreamCreate failed");
        print_summary();
        return 1;
    }

    section("quantizer + GEMM vs exact W4A4 math, tile / row invariance");
    for (uint32_t T = 1; T <= 2; ++T) {
        test_gemm_case(1, 128, 64, T, false, 1);
        test_gemm_case(37, 100, 128, T, true, 1);       // N % 8 != 0, single partial N tile, edge rows
        test_gemm_case(129, 256, 6656, T, true, 3);     // KV shape, M tail across a 128-row tile
        test_gemm_case(300, 1000, 2048, T, false, 7);   // o_proj K (TP=2), partial last N tile
        test_gemm_case(70, 136, kMgInterSize, T, true, 5);  // K 19968: 512-thread quantizer variant
    }
    test_gemm_case(64, 2056, 9984, 2, false, 11);
    for (uint32_t T = 1; T <= 2; ++T) test_gemm_case(40, 136, 5u * kMgHiddenSize, T, true, 9);  // wide quantizer
    test_gemm_case(130, 64, kMgMxf4MaxK, 2, false, 37);  // largest K (wide), M tail across a 128-row tile
    test_nonfinite_isolation();
    test_quant_once_reuse();
    test_subnormal_scales();

    section("accuracy vs mg_nvfp4_gemv_exact (W4A16 contract)");
    test_accuracy_vs_gemv(64, 512, kMgHiddenSize);
    test_accuracy_vs_gemv(40, 256, 9984);
    test_accuracy_vs_gemv(33, 128, 2048);
    test_fc_kshard();

    section("fused norm + quant (A') vs unfused norm + quant_rows (BITWISE)");
    // (M, K, T, F32 x, centered): 1 / 2 blocks per thread (K <= 4096 / > 4096), M % 128 != 0, edge rows at M > 4.
    test_fused_norm_quant(1, 64, 1, false, true);
    test_fused_norm_quant(37, 2048, 2, true, false);
    test_fused_norm_quant(65, 4096, 2, false, false);
    test_fused_norm_quant(40, 4160, 1, false, true);
    test_fused_norm_quant(130, kMgHiddenSize, 2, false, true);
    test_fused_norm_quant(130, kMgHiddenSize, 1, true, true);
    test_fused_norm_quant(33, kMgHiddenSize, 2, true, false);  // DFlash-2 hidden_norm of a TP = 2 FP32 fc sum
    test_fused_norm_quant(17, kMgMaxNormDim, 2, true, false);
    // (M, K, T, F32 o, next centered)
    test_fused_res_norm_quant(1, 64, 2, false, true);
    test_fused_res_norm_quant(37, kMgHiddenSize, 2, true, true);
    test_fused_res_norm_quant(130, kMgHiddenSize, 1, false, false);
    test_fused_res_norm_quant(20, 4096, 1, true, false);
    test_fused_res_norm_quant(33, kMgMaxNormDim, 2, false, true);
    test_fused_guards();

    section("fused gate + quant (A'') vs unfused mg_swiglu_exact / mg_attn_gate_exact + quant_rows (BITWISE)");
    test_glu_quant();
    test_glu_guards();

    section("GEMM tile-selection audit (MG-1.5 TP=2 shapes)");
    test_tile_audit();

    section("cuBLASLt cached fallback");
    cublasLtHandle_t lt = nullptr;
    if (cublasLtCreate(&lt) != CUBLAS_STATUS_SUCCESS) {
        report(false, "cublasLtCreate failed");
        lt = nullptr;
    }
    if (lt != nullptr) test_cublaslt_cached(lt);

    test_guards();
    test_rows_zero_and_256x3();
    test_qkvg_and_gate_up_swiglu(do_bench);
    test_w12_gate_up_swiglu_bm128(do_bench);
    test_r1_qkvg_bm128(do_bench);
    test_r3_reg_norm_quant();
    test_r3_l2_strip_exact();
    section("resource audit");
    test_attrs();
    if (do_bench && lt != nullptr) bench(lt);
    if (do_bench) bench_glu();
    if (do_bench) bench_verify_quant_pad();
    if (lt != nullptr) (void)cublasLtDestroy(lt);

    (void)cudaStreamDestroy(g_s);
    print_summary();
    return g_failures != 0 ? 1 : 0;
}
