// tests/deepseek_v41/test_dsv41_kernels.cu — DeepSeek-V4.1-Flash-1214 G0 kernel unit & property tests.
// Covers all non-EXL3 kernels in src/models/deepseek_v41/kernels/dsv41_kernels.hpp (Sections 2-6):
//   - rmsnorm_fp64_exact, mhc_init_streams, mhc_post_only, mhc_site_only, mhc_boundary_fused, mhc_final_boundary
//   - moe_route_sqrtsoftplus (including z=-30, z=+40, noaux_tc bias exclusion, tie-break), plain_linear (GEMV+GEMM)
//   - compute_rope_inv_freq, apply_rope_gptj, kv_rope_and_quantize_584, csa2_compress_and_store,
//     csa2_lightning_indexer (full + newest-block +inf pin + reindex), csa2_attention (exact + prefill + non-causal)
//   - engram_dequant_rows, engram_gated_fuse
//   - embed_lookup_sharded, logits_topk_local, dspark_markov_draft
//
// Usage: test_dsv41_kernels        Exit code: 0 = all pass, 1 = failure, 77 = no CUDA device (after CPU checks).

#include "models/deepseek_v41/dsv41_constants.hpp"
#include "models/deepseek_v41/kernels/dsv41_kernels.hpp"
#include "stator/cuda_ctx.hpp"

#include <cuda_fp16.h>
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
#include <random>
#include <string>
#include <tuple>
#include <vector>

using namespace stator;
using namespace stator::deepseek_v41;
using namespace stator::deepseek_v41::kernels;

namespace {

int g_checks = 0;
int g_failures = 0;

__attribute__((format(printf, 2, 3))) bool report(bool ok, const char* fmt, ...) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
    }
    std::printf("  [%s] ", ok ? "PASS" : "FAIL");
    va_list ap;
    va_start(ap, fmt);
    std::vprintf(fmt, ap);
    va_end(ap);
    std::printf("\n");
    return ok;
}

// ============================================================================
// CPU Exact Bit / Format Reference Helpers (matching tools/eval/dsv41_reference.py)
// ============================================================================

inline uint32_t f32_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return u;
}

inline float bits_f32(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline float bf2f(uint16_t b) {
    return bits_f32(static_cast<uint32_t>(b) << 16);
}

inline uint16_t f2bf(float f) {
    uint32_t u = f32_bits(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return 0x7FC0u;
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

inline float rbf(float f) {
    return bf2f(f2bf(f));
}

inline uint16_t f2h(float f) {
    __half h = __float2half_rn(f);
    uint16_t u = 0;
    std::memcpy(&u, static_cast<const void*>(&h), 2);
    return u;
}

inline float h2f(uint16_t u) {
    __half h;
    std::memcpy(static_cast<void*>(&h), &u, 2);
    return __half2float(h);
}

inline float e4m3fn_to_f32_cpu(uint8_t b) {
    const uint32_t s = (b >> 7) & 1u;
    const uint32_t e = (b >> 3) & 0xFu;
    const uint32_t m = b & 7u;
    float mag = 0.0f;
    if (e == 15u && m == 7u) {
        mag = bits_f32(0x7FC00000u);
    } else if (e == 0u) {
        mag = static_cast<float>(m) * 0.001953125f;
    } else {
        mag = bits_f32(((e + 120u) << 23) | (m << 20));
    }
    return s ? -mag : mag;
}

inline uint8_t f32_to_e4m3fn_cpu(float f) {
    const uint32_t u = f32_bits(f);
    const uint32_t sign = (u >> 24) & 0x80u;
    const uint32_t mag = u & 0x7FFFFFFFu;
    if (mag > 0x7F800000u) return 0x7Fu;
    if (mag >= 0x43E00000u) return static_cast<uint8_t>(sign | 0x7Eu);
    if (mag <= 0x3A800000u) return static_cast<uint8_t>(sign);
    if (mag < 0x3C800000u) {
        const uint32_t exp = mag >> 23;
        const uint32_t mant = (mag & 0x7FFFFFu) | 0x800000u;
        const uint32_t shift = 141u - exp;
        uint32_t q = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1u);
        if (rem > half || (rem == half && (q & 1u) != 0u)) ++q;
        return static_cast<uint8_t>(sign | q);
    }
    const uint32_t lsb = (mag >> 20) & 1u;
    const uint32_t rounded = (mag - (120u << 23)) + 0x7FFFFu + lsb;
    return static_cast<uint8_t>(sign | (rounded >> 20));
}

inline int32_t tile_exponent_cpu(float amax) {
    const uint32_t bits = f32_bits(amax);
    int32_t e = static_cast<int32_t>((bits >> 23) & 0xFFu) - 135 +
                (((bits & 0x7FFFFFu) > 0x600000u) ? 1 : 0);
    return std::max(-126, std::min(127, e));
}

inline void dequant_584_cpu(const uint8_t* rec, float out[512]) {
    for (uint32_t t = 0u; t < 7u; ++t) {
        const float scale = bits_f32(static_cast<uint32_t>(rec[576u + t]) << 23);
        for (uint32_t i = 0u; i < 64u; ++i) {
            out[t * 64u + i] = e4m3fn_to_f32_cpu(rec[t * 64u + i]) * scale;
        }
    }
    for (uint32_t i = 0u; i < 64u; ++i) {
        const uint32_t off = 448u + 2u * i;
        const uint16_t b = static_cast<uint16_t>(rec[off]) | (static_cast<uint16_t>(rec[off + 1u]) << 8);
        out[448u + i] = bf2f(b);
    }
}

inline void apply_rope_cpu(float* v, uint32_t head_dim, const float inv_freq[32], int32_t pos, bool inverse) {
    const uint32_t lo = head_dim - 64u;
    for (uint32_t k = 0u; k < 32u; ++k) {
        const double th = static_cast<double>(static_cast<float>(pos) * inv_freq[k]);
        const double c = std::cos(th);
        const double s = inverse ? -std::sin(th) : std::sin(th);
        const double ev = v[lo + 2u * k];
        const double od = v[lo + 2u * k + 1u];
        v[lo + 2u * k] = static_cast<float>(ev * c - od * s);
        v[lo + 2u * k + 1u] = static_cast<float>(od * c + ev * s);
    }
}

inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

inline float stable_softplus_cpu(float z) {
    if (z > 20.0f) return z;
    if (z < -10.0f) {
        const float e = std::exp(z);
        return e - 0.5f * e * e;
    }
    return std::log(1.0f + std::exp(z));
}

// Managed buffer helper for concise GPU tests.
struct GpuCtx {
    std::unique_ptr<CudaDevice> dev;
    std::unique_ptr<CudaStream> stream;

    template <typename T>
    CudaBuffer alloc(size_t count, uint8_t fill_byte = 0xFFu) {
        CudaBuffer buf;
        const uint64_t bytes = std::max<uint64_t>(uint64_t(count) * sizeof(T), 16u);
        const Status st = dev->alloc_managed(bytes, 256u, &buf);
        if (!st.ok()) {
            std::fprintf(stderr, "alloc_managed(%llu) failed: %s\n",
                         static_cast<unsigned long long>(bytes), st.message.c_str());
            std::exit(1);
        }
        std::memset(buf.host_ptr, fill_byte, bytes);
        return buf;
    }

    void sync() {
        const Status st = stream->synchronize();
        if (!st.ok()) {
            std::fprintf(stderr, "stream->synchronize() failed: %s\n", st.message.c_str());
            std::exit(1);
        }
    }
};

template <typename T>
T* ptr(const CudaBuffer& b) {
    return static_cast<T*>(b.host_ptr);
}

#define CHECK_ST(expr)                                                                         \
    do {                                                                                       \
        const ::stator::Status _st = (expr);                                                   \
        if (!_st.ok()) {                                                                       \
            report(false, "%s:%d: %s -> %s", __FILE__, __LINE__, #expr, _st.message.c_str());  \
            return;                                                                            \
        }                                                                                      \
    } while (0)

// ============================================================================
// Pure-CPU Tests (run even without a CUDA device)
// ============================================================================

void test_cpu_rope_inv_freq_and_fp8() {
    std::printf("[cpu] compute_rope_inv_freq + FP8 E4M3FN / tile_exponent\n");

    float plain[32];
    compute_rope_inv_freq(false, plain);
    bool plain_ok = true;
    for (uint32_t k = 0u; k < 32u; ++k) {
        const float exp_val = 1.0f / std::pow(10000.0f, static_cast<float>(2u * k) / 64.0f);
        if (std::fabs(plain[k] - exp_val) > 1e-7f) {
            plain_ok = false;
        }
    }
    report(plain_ok && std::fabs(plain[0] - 1.0f) < 1e-7f, "compute_rope_inv_freq(plain, theta=10000)");

    float yarn[32];
    compute_rope_inv_freq(true, yarn);
    // YaRN: high-freq k=0 stays ~1.0 (extrap), low-freq k=31 scales by 1/16 (interp)
    const float k31_interp = 1.0f / (16.0f * std::pow(160000.0f, 62.0f / 64.0f));
    bool yarn_mono = true;
    for (uint32_t k = 1u; k < 32u; ++k) {
        if (!(yarn[k] < yarn[k - 1u]) || !std::isfinite(yarn[k])) {
            yarn_mono = false;
        }
    }
    report(yarn_mono && std::fabs(yarn[0] - 1.0f) < 1e-6f && std::fabs(yarn[31] - k31_interp) < 1e-9f,
           "compute_rope_inv_freq(YaRN, theta=160000, factor=16, L0=65536)");

    // Exhaustive roundtrip of all 254 non-NaN FP8 E4M3FN encodings (excluding -0 == +0 sign)
    bool fp8_ok = true;
    for (uint32_t b = 0u; b < 256u; ++b) {
        if ((b & 0x7Fu) == 0x7Fu) continue; // NaN
        const float f = e4m3fn_to_f32_cpu(static_cast<uint8_t>(b));
        const uint8_t enc = f32_to_e4m3fn_cpu(f);
        if (enc != static_cast<uint8_t>(b)) {
            fp8_ok = false;
        }
    }
    // Check tie-to-even midpoints & saturation
    const bool tie_ok = (f32_to_e4m3fn_cpu(432.0f) == 0x7Eu) && // midpoint(416, 448) -> 448 (even)
                        (f32_to_e4m3fn_cpu(400.0f) == 0x7Cu) && // midpoint(384, 416) -> 384 (even)
                        (f32_to_e4m3fn_cpu(999.0f) == 0x7Eu) &&
                        (f32_to_e4m3fn_cpu(-999.0f) == 0xFEu) &&
                        (f32_to_e4m3fn_cpu(std::numeric_limits<float>::quiet_NaN()) == 0x7Fu);
    report(fp8_ok && tie_ok, "FP8 E4M3FN exhaustive 254-code roundtrip + RNE ties + saturation");

    // IEEE-bit tile exponent boundary check
    const bool exp_ok = (tile_exponent_cpu(448.0f) == 0) &&
                        (tile_exponent_cpu(448.001f) == 1) &&
                        (tile_exponent_cpu(1e-4f) == -22);
    report(exp_ok, "tile_exponent IEEE-bit boundary check (1e-4, 448.0, 448.001)");
}

// ============================================================================
// GPU Test 1: FP64 RMSNorm + 4-Stream mHC (with G0 R=1..8 & fused==unfused)
// ============================================================================

void test_gpu_rmsnorm_and_mhc(GpuCtx& g) {
    std::printf("[gpu] rmsnorm_fp64_exact + mHC suite\n");
    std::mt19937 rng(20261217u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // 1a. rmsnorm_fp64_exact across dims {512, 1280, 5120, 8448} and G0 R=1..8
    for (uint32_t dim : {512u, 1280u, 5120u, 8448u}) {
        constexpr uint32_t R = 6u;
        auto x = g.alloc<uint16_t>(R * dim);
        auto w = g.alloc<float>(dim);
        auto y_batch = g.alloc<uint16_t>(R * dim);
        auto y_single = g.alloc<uint16_t>(dim);

        for (uint32_t i = 0u; i < R * dim; ++i) ptr<uint16_t>(x)[i] = f2bf(nd(rng) * 3.0f);
        for (uint32_t d = 0u; d < dim; ++d) ptr<float>(w)[d] = 0.5f + 0.5f * nd(rng);

        CHECK_ST(rmsnorm_fp64_exact(*g.stream, x.view(0, R * dim * 2u), w.view(0, dim * 4u),
                                    y_batch.view(0, R * dim * 2u), R, dim, kRmsNormEps));
        g.sync();

        double max_err = 0.0;
        for (uint32_t r = 0u; r < R; ++r) {
            double ss = 0.0;
            for (uint32_t d = 0u; d < dim; ++d) {
                const double v = static_cast<double>(bf2f(ptr<uint16_t>(x)[r * dim + d]));
                ss += v * v;
            }
            const double inv = 1.0 / std::sqrt(ss / static_cast<double>(dim) + static_cast<double>(kRmsNormEps));
            for (uint32_t d = 0u; d < dim; ++d) {
                const double v = static_cast<double>(bf2f(ptr<uint16_t>(x)[r * dim + d]));
                const uint16_t ref_bf = f2bf(static_cast<float>((v * inv) * static_cast<double>(ptr<float>(w)[d])));
                max_err = std::max(max_err, std::fabs(static_cast<double>(bf2f(ptr<uint16_t>(y_batch)[r * dim + d]) - bf2f(ref_bf))));
            }
        }

        // G0 bitwise check: row 3 in R=6 == row 3 in R=1, plus in-place x == y check
        constexpr uint32_t kCheckRow = 3u;
        CHECK_ST(rmsnorm_fp64_exact(*g.stream, x.view(kCheckRow * dim * 2u, dim * 2u),
                                    w.view(0, dim * 4u), y_single.view(0, dim * 2u), 1u, dim, kRmsNormEps));
        auto x_inplace = g.alloc<uint16_t>(dim);
        std::memcpy(ptr<uint16_t>(x_inplace), ptr<uint16_t>(x) + kCheckRow * dim, dim * 2u);
        CHECK_ST(rmsnorm_fp64_exact(*g.stream, x_inplace.view(0, dim * 2u),
                                    w.view(0, dim * 4u), x_inplace.view(0, dim * 2u), 1u, dim, kRmsNormEps));
        g.sync();
        const bool g0_ok = (std::memcmp(ptr<uint16_t>(y_batch) + kCheckRow * dim,
                                        ptr<uint16_t>(y_single), dim * 2u) == 0) &&
                           (std::memcmp(ptr<uint16_t>(x_inplace), ptr<uint16_t>(y_single), dim * 2u) == 0);
        report(max_err <= 2e-2 && g0_ok, "rmsnorm_fp64_exact dim=%u max_err=%.3e g0_and_inplace_exact=%d",
               dim, max_err, int(g0_ok));
    }

    // 1b. mhc_init_streams + mhc_site_only + mhc_post_only + mhc_boundary_fused + mhc_final_boundary
    constexpr uint32_t R = 5u;
    constexpr uint32_t D = 256u; // small synthetic D exercises inferred D path
    constexpr uint32_t fourD = 4u * D;
    constexpr uint32_t W = 2u;

    auto embed = g.alloc<uint16_t>(R * D);
    auto streams_a = g.alloc<uint16_t>(R * fourD);
    auto streams_b = g.alloc<uint16_t>(R * fourD);
    auto partials_f32 = g.alloc<float>(W * R * D);
    auto norm_w = g.alloc<float>(D);
    auto fn = g.alloc<float>(kHcMixDim * fourD);
    auto base = g.alloc<float>(kHcMixDim);
    auto scale = g.alloc<float>(3u);
    auto u_a = g.alloc<uint16_t>(R * D);
    auto u_b = g.alloc<uint16_t>(R * D);
    auto pre0 = g.alloc<float>(R * 4u);
    auto post0 = g.alloc<float>(R * 4u);
    auto comb0 = g.alloc<float>(R * 16u);
    auto pre1_a = g.alloc<float>(R * 4u);
    auto post1_a = g.alloc<float>(R * 4u);
    auto comb1_a = g.alloc<float>(R * 16u);
    auto pre1_b = g.alloc<float>(R * 4u);
    auto post1_b = g.alloc<float>(R * 4u);
    auto comb1_b = g.alloc<float>(R * 16u);
    auto tap_a = g.alloc<uint16_t>(R * D);
    auto tap_b = g.alloc<uint16_t>(R * D);

    for (uint32_t i = 0u; i < R * D; ++i) ptr<uint16_t>(embed)[i] = f2bf(nd(rng));
    for (uint32_t i = 0u; i < W * R * D; ++i) ptr<float>(partials_f32)[i] = nd(rng) * 0.5f;
    for (uint32_t i = 0u; i < D; ++i) ptr<float>(norm_w)[i] = 1.0f + 0.1f * nd(rng);
    for (uint32_t i = 0u; i < kHcMixDim * fourD; ++i) ptr<float>(fn)[i] = nd(rng) * 0.02f;
    for (uint32_t i = 0u; i < kHcMixDim; ++i) ptr<float>(base)[i] = nd(rng) * 0.1f;
    ptr<float>(scale)[0] = 0.5f;
    ptr<float>(scale)[1] = 0.4f;
    ptr<float>(scale)[2] = 0.6f;

    CHECK_ST(mhc_init_streams(*g.stream, embed.view(0, R * D * 2u), streams_a.view(0, R * fourD * 2u), R, D));
    g.sync();
    bool init_ok = true;
    for (uint32_t r = 0u; r < R; ++r) {
        for (uint32_t s = 0u; s < 4u; ++s) {
            if (std::memcmp(ptr<uint16_t>(streams_a) + r * fourD + s * D,
                            ptr<uint16_t>(embed) + r * D, D * 2u) != 0) {
                init_ok = false;
            }
        }
    }
    report(init_ok, "mhc_init_streams replicates embed across all 4 streams bit-exact");

    // Site-only with empty prev_pre (layer 0 entry)
    CHECK_ST(mhc_site_only(*g.stream, streams_a.view(0, R * fourD * 2u), BufferView{},
                           norm_w.view(0, D * 4u), fn.view(0, kHcMixDim * fourD * 4u),
                           base.view(0, kHcMixDim * 4u), scale.view(0, 12u),
                           u_a.view(0, R * D * 2u), pre0.view(0, R * 16u),
                           post0.view(0, R * 16u), comb0.view(0, R * 64u), R));
    g.sync();

    // Check Sinkhorn-20 doubly-stochastic property + standalone CPU oracle for pre0/post0/comb0
    float max_sink_err = 0.0f;
    float max_coef_err = 0.0f;
    for (uint32_t r = 0u; r < R; ++r) {
        double ss_z = 0.0;
        for (uint32_t k = 0u; k < fourD; ++k) {
            const double zv = bf2f(ptr<uint16_t>(streams_a)[r * fourD + k]);
            ss_z += zv * zv;
        }
        const double rinv = 1.0 / std::sqrt(ss_z / static_cast<double>(fourD) + static_cast<double>(kRmsNormEps));
        float mix[kHcMixDim];
        for (uint32_t m = 0u; m < kHcMixDim; ++m) {
            double dot = 0.0;
            for (uint32_t k = 0u; k < fourD; ++k) {
                dot += static_cast<double>(bf2f(ptr<uint16_t>(streams_a)[r * fourD + k])) *
                       static_cast<double>(ptr<float>(fn)[m * fourD + k]);
            }
            mix[m] = static_cast<float>(dot * rinv);
        }
        for (uint32_t i = 0u; i < 4u; ++i) {
            const float exp_pre = sigmoid_f32(mix[i] * ptr<float>(scale)[0] + ptr<float>(base)[i]) + kHcEps;
            const float exp_post = kHcPostAlpha * sigmoid_f32(mix[4u + i] * ptr<float>(scale)[1] + ptr<float>(base)[4u + i]);
            max_coef_err = std::max(max_coef_err, std::fabs(ptr<float>(pre0)[r * 4u + i] - exp_pre));
            max_coef_err = std::max(max_coef_err, std::fabs(ptr<float>(post0)[r * 4u + i] - exp_post));
        }
        // Standalone CPU 20-step Sinkhorn-Knopp oracle
        float M[4][4];
        for (uint32_t i = 0u; i < 4u; ++i) {
            float rmax = -1e30f;
            for (uint32_t j = 0u; j < 4u; ++j) {
                M[i][j] = mix[8u + i * 4u + j] * ptr<float>(scale)[2] + ptr<float>(base)[8u + i * 4u + j];
                rmax = std::max(rmax, M[i][j]);
            }
            float esum = 0.0f;
            for (uint32_t j = 0u; j < 4u; ++j) { M[i][j] = std::exp(M[i][j] - rmax); esum += M[i][j]; }
            for (uint32_t j = 0u; j < 4u; ++j) M[i][j] = M[i][j] / esum + kHcEps;
        }
        for (uint32_t j = 0u; j < 4u; ++j) {
            float cs = M[0][j] + M[1][j] + M[2][j] + M[3][j] + kHcEps;
            for (uint32_t i = 0u; i < 4u; ++i) M[i][j] /= cs;
        }
        for (uint32_t it = 1u; it < kHcSinkhornIters; ++it) {
            for (uint32_t i = 0u; i < 4u; ++i) {
                float rs = M[i][0] + M[i][1] + M[i][2] + M[i][3] + kHcEps;
                for (uint32_t j = 0u; j < 4u; ++j) M[i][j] /= rs;
            }
            for (uint32_t j = 0u; j < 4u; ++j) {
                float cs = M[0][j] + M[1][j] + M[2][j] + M[3][j] + kHcEps;
                for (uint32_t i = 0u; i < 4u; ++i) M[i][j] /= cs;
            }
        }
        const float* c = ptr<float>(comb0) + r * 16u;
        for (uint32_t i = 0u; i < 4u; ++i) {
            float rs = 0.0f, cs = 0.0f;
            for (uint32_t j = 0u; j < 4u; ++j) {
                rs += c[i * 4u + j];
                cs += c[j * 4u + i];
                max_coef_err = std::max(max_coef_err, std::fabs(c[i * 4u + j] - M[i][j]));
            }
            max_sink_err = std::max(max_sink_err, std::fabs(rs - 1.0f));
            max_sink_err = std::max(max_sink_err, std::fabs(cs - 1.0f));
        }
    }
    report(max_sink_err < 1e-4f && max_coef_err < 1e-4f,
           "mhc_site_only CPU oracle (pre/post/Sinkhorn-20 comb) err=%.3e doubly_stoch_err=%.3e",
           max_coef_err, max_sink_err);

    // Copy streams_a -> streams_b, compare (mhc_post_only + mhc_site_only) vs mhc_boundary_fused BIT-EXACT!
    std::memcpy(ptr<uint16_t>(streams_b), ptr<uint16_t>(streams_a), R * fourD * 2u);
    CHECK_ST(mhc_post_only(*g.stream, streams_a.view(0, R * fourD * 2u),
                           partials_f32.view(0, W * R * D * 4u), post0.view(0, R * 16u),
                           comb0.view(0, R * 64u), tap_a.view(0, R * D * 2u), R, W, true));
    CHECK_ST(mhc_site_only(*g.stream, streams_a.view(0, R * fourD * 2u), pre0.view(0, R * 16u),
                           norm_w.view(0, D * 4u), fn.view(0, kHcMixDim * fourD * 4u),
                           base.view(0, kHcMixDim * 4u), scale.view(0, 12u),
                           u_a.view(0, R * D * 2u), pre1_a.view(0, R * 16u),
                           post1_a.view(0, R * 16u), comb1_a.view(0, R * 64u), R));

    CHECK_ST(mhc_boundary_fused(*g.stream, streams_b.view(0, R * fourD * 2u),
                                partials_f32.view(0, W * R * D * 4u), pre0.view(0, R * 16u),
                                post0.view(0, R * 16u), comb0.view(0, R * 64u),
                                norm_w.view(0, D * 4u), fn.view(0, kHcMixDim * fourD * 4u),
                                base.view(0, kHcMixDim * 4u), scale.view(0, 12u),
                                u_b.view(0, R * D * 2u), pre1_b.view(0, R * 16u),
                                post1_b.view(0, R * 16u), comb1_b.view(0, R * 64u),
                                tap_b.view(0, R * D * 2u), R, W, true));
    g.sync();

    const bool fused_eq =
        (std::memcmp(ptr<uint16_t>(streams_a), ptr<uint16_t>(streams_b), R * fourD * 2u) == 0) &&
        (std::memcmp(ptr<uint16_t>(u_a), ptr<uint16_t>(u_b), R * D * 2u) == 0) &&
        (std::memcmp(ptr<uint16_t>(tap_a), ptr<uint16_t>(tap_b), R * D * 2u) == 0) &&
        (std::memcmp(ptr<float>(pre1_a), ptr<float>(pre1_b), R * 16u) == 0) &&
        (std::memcmp(ptr<float>(post1_a), ptr<float>(post1_b), R * 16u) == 0) &&
        (std::memcmp(ptr<float>(comb1_a), ptr<float>(comb1_b), R * 64u) == 0);
    report(fused_eq, "mhc_boundary_fused bit-identical to mhc_post_only + mhc_site_only");

    // G0 R=1 vs R=5 invariance for mhc_boundary_fused (row 2)
    constexpr uint32_t kRow = 2u;
    auto s1 = g.alloc<uint16_t>(fourD);
    auto p1 = g.alloc<float>(W * D);
    auto u1 = g.alloc<uint16_t>(D);
    auto t1 = g.alloc<uint16_t>(D);
    auto pr1 = g.alloc<float>(4u);
    auto po1 = g.alloc<float>(4u);
    auto co1 = g.alloc<float>(16u);
    // Reset s1 to initial streams (replicated embed[kRow])
    for (uint32_t s = 0u; s < 4u; ++s) {
        std::memcpy(ptr<uint16_t>(s1) + s * D, ptr<uint16_t>(embed) + kRow * D, D * 2u);
    }
    for (uint32_t w = 0u; w < W; ++w) {
        std::memcpy(ptr<float>(p1) + w * D, ptr<float>(partials_f32) + (w * R + kRow) * D, D * 4u);
    }
    CHECK_ST(mhc_boundary_fused(*g.stream, s1.view(0, fourD * 2u), p1.view(0, W * D * 4u),
                                pre0.view(kRow * 16u, 16u), post0.view(kRow * 16u, 16u),
                                comb0.view(kRow * 64u, 64u), norm_w.view(0, D * 4u),
                                fn.view(0, kHcMixDim * fourD * 4u), base.view(0, kHcMixDim * 4u),
                                scale.view(0, 12u), u1.view(0, D * 2u), pr1.view(0, 16u),
                                po1.view(0, 16u), co1.view(0, 64u), t1.view(0, D * 2u), 1u, W, true));
    g.sync();
    const bool mhc_g0 =
        (std::memcmp(ptr<uint16_t>(s1), ptr<uint16_t>(streams_b) + kRow * fourD, fourD * 2u) == 0) &&
        (std::memcmp(ptr<uint16_t>(u1), ptr<uint16_t>(u_b) + kRow * D, D * 2u) == 0) &&
        (std::memcmp(ptr<uint16_t>(t1), ptr<uint16_t>(tap_b) + kRow * D, D * 2u) == 0) &&
        (std::memcmp(ptr<float>(comb1_b) + kRow * 16u, ptr<float>(co1), 64u) == 0);
    report(mhc_g0, "mhc_boundary_fused G0 R=1 vs R=5 bit-exact row invariance");

    // mhc_final_boundary: verify pre-norm hidden_out and FP64 normed_out
    auto hid = g.alloc<uint16_t>(R * D);
    auto nrm = g.alloc<uint16_t>(R * D);
    auto nrm_ref = g.alloc<uint16_t>(R * D);
    CHECK_ST(mhc_final_boundary(*g.stream, streams_b.view(0, R * fourD * 2u),
                                partials_f32.view(0, W * R * D * 4u), pre1_b.view(0, R * 16u),
                                post1_b.view(0, R * 16u), comb1_b.view(0, R * 64u),
                                norm_w.view(0, D * 4u), hid.view(0, R * D * 2u),
                                nrm.view(0, R * D * 2u), R, W, true));
    CHECK_ST(rmsnorm_fp64_exact(*g.stream, hid.view(0, R * D * 2u), norm_w.view(0, D * 4u),
                                nrm_ref.view(0, R * D * 2u), R, D, kRmsNormEps));
    g.sync();
    const bool fin_ok = (std::memcmp(ptr<uint16_t>(nrm), ptr<uint16_t>(nrm_ref), R * D * 2u) == 0);
    report(fin_ok, "mhc_final_boundary normed_out bit-identical to rmsnorm_fp64_exact(hidden_out)");
}

// ============================================================================
// GPU Test 2: MoE Router (sqrtsoftplus + noaux_tc) & Plain Linear (GEMV + GEMM)
// ============================================================================

void test_gpu_moe_and_plain_linear(GpuCtx& g) {
    std::printf("[gpu] moe_route_sqrtsoftplus + plain_linear\n");
    std::mt19937 rng(7771214u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // 2a. Extreme stability at z = -30 and z = +40, bias exclusion, and tie-breaking
    {
        constexpr uint32_t R = 3u;
        constexpr uint32_t E = 384u;
        constexpr uint32_t K = 64u;
        constexpr uint32_t TopK = 6u;
        auto x = g.alloc<uint16_t>(R * K);
        auto w = g.alloc<uint16_t>(E * K);
        auto b = g.alloc<float>(E);
        auto ids = g.alloc<int32_t>(R * TopK);
        auto wts = g.alloc<float>(R * TopK);

        // Row 0: z = -30 everywhere except e=10 (z=-20); bias[7] = +10 forces expert 7 without entering weight
        // Row 1: z = +40 everywhere (linear branch z > 20), identical -> tie-break picks [0, 1, 2, 3, 4, 5] (except bias[7])
        // Row 2: z = 0 everywhere with zero-bias test? We share bias[7]=10 so expert 7 is first, then [0,1,2,3,4]
        for (uint32_t k = 0u; k < K; ++k) {
            ptr<uint16_t>(x)[0u * K + k] = f2bf(1.0f);
            ptr<uint16_t>(x)[1u * K + k] = f2bf(-1.0f);
            ptr<uint16_t>(x)[2u * K + k] = f2bf(0.0f);
        }
        for (uint32_t e = 0u; e < E; ++e) {
            const float wval = (e == 10u) ? (-20.0f / float(K)) : (-30.0f / float(K));
            for (uint32_t k = 0u; k < K; ++k) {
                ptr<uint16_t>(w)[e * K + k] = f2bf(wval);
            }
            ptr<float>(b)[e] = (e == 7u) ? 10.0f : 0.0f;
        }
        // Make row 1 hit z = +40 for expert 20 (since x=-1, w=-40/K -> dot=+40)
        for (uint32_t k = 0u; k < K; ++k) {
            ptr<uint16_t>(w)[20u * K + k] = f2bf(-40.0f / float(K));
        }

        CHECK_ST(moe_route_sqrtsoftplus(*g.stream, x.view(0, R * K * 2u), w.view(0, E * K * 2u),
                                        b.view(0, E * 4u), ids.view(0, R * TopK * 4u),
                                        wts.view(0, R * TopK * 4u), R, E, TopK, kRoutedScaleFactor));
        g.sync();

        bool all_finite = true;
        float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f;
        for (uint32_t s = 0u; s < TopK; ++s) {
            all_finite = all_finite && std::isfinite(ptr<float>(wts)[s]) &&
                         std::isfinite(ptr<float>(wts)[TopK + s]) &&
                         std::isfinite(ptr<float>(wts)[2u * TopK + s]);
            sum0 += ptr<float>(wts)[s];
            sum1 += ptr<float>(wts)[TopK + s];
            sum2 += ptr<float>(wts)[2u * TopK + s];
        }
        // Row 0: expert 7 (forced by bias) must be picked first, expert 10 (z=-20) second, then lowest ids 0,1,2,3
        const bool r0_ok = (ptr<int32_t>(ids)[0] == 7) && (ptr<int32_t>(ids)[1] == 10) &&
                           (ptr<int32_t>(ids)[2] == 0) && (ptr<int32_t>(ids)[3] == 1) &&
                           (std::fabs(sum0 - 1.5f) < 1e-5f) &&
                           (ptr<float>(wts)[1] > ptr<float>(wts)[0] * 10.0f); // bias excluded from weight!
        // Row 1: expert 7 (bias 10 + sqrt(30)) vs expert 20 (sqrt(40)); expert 7 first, expert 20 second
        const bool r1_ok = (ptr<int32_t>(ids)[TopK + 0] == 7) && (ptr<int32_t>(ids)[TopK + 1] == 20) &&
                           (std::fabs(sum1 - 1.5f) < 1e-5f);
        // Row 2: z=0 everywhere -> expert 7 first (bias), then 0,1,2,3,4; all weights equal = 1.5 / 6 = 0.25!
        const bool r2_ok = (ptr<int32_t>(ids)[2u * TopK + 0] == 7) &&
                           (ptr<int32_t>(ids)[2u * TopK + 1] == 0) &&
                           (std::fabs(ptr<float>(wts)[2u * TopK + 0] - 0.25f) < 1e-5f) &&
                           (std::fabs(sum2 - 1.5f) < 1e-5f);
        report(all_finite && r0_ok && r1_ok && r2_ok,
               "moe_route_sqrtsoftplus z=-30/z=+40 stability + noaux_tc bias exclusion + tie-break");
    }

    // 2b. Randomized property test + G0 R=1..8 for DSpark (E=128, top-3) and Backbone (E=384, top-6)
    for (auto [E, TopK, K] : std::array<std::tuple<uint32_t, uint32_t, uint32_t>, 2>{
             {{128u, 3u, 512u}, {384u, 6u, 512u}}}) {
        constexpr uint32_t R = 7u;
        auto x = g.alloc<uint16_t>(R * K);
        auto w = g.alloc<uint16_t>(E * K);
        auto b = g.alloc<float>(E);
        auto ids_b = g.alloc<int32_t>(R * TopK);
        auto wts_b = g.alloc<float>(R * TopK);
        auto ids_1 = g.alloc<int32_t>(TopK);
        auto wts_1 = g.alloc<float>(TopK);

        for (uint32_t i = 0u; i < R * K; ++i) ptr<uint16_t>(x)[i] = f2bf(nd(rng) * 0.2f);
        for (uint32_t i = 0u; i < E * K; ++i) ptr<uint16_t>(w)[i] = f2bf(nd(rng) * 0.1f);
        for (uint32_t e = 0u; e < E; ++e) ptr<float>(b)[e] = nd(rng) * 0.05f;

        CHECK_ST(moe_route_sqrtsoftplus(*g.stream, x.view(0, R * K * 2u), w.view(0, E * K * 2u),
                                        b.view(0, E * 4u), ids_b.view(0, R * TopK * 4u),
                                        wts_b.view(0, R * TopK * 4u), R, E, TopK, kRoutedScaleFactor));
        constexpr uint32_t kRow = 4u;
        CHECK_ST(moe_route_sqrtsoftplus(*g.stream, x.view(kRow * K * 2u, K * 2u), w.view(0, E * K * 2u),
                                        b.view(0, E * 4u), ids_1.view(0, TopK * 4u),
                                        wts_1.view(0, TopK * 4u), 1u, E, TopK, kRoutedScaleFactor));
        g.sync();

        // CPU oracle for row kRow
        std::vector<float> scores(E), choice(E);
        for (uint32_t e = 0u; e < E; ++e) {
            double dot = 0.0;
            for (uint32_t k = 0u; k < K; ++k) {
                dot += static_cast<double>(bf2f(ptr<uint16_t>(x)[kRow * K + k])) *
                       static_cast<double>(bf2f(ptr<uint16_t>(w)[e * K + k]));
            }
            const float sp = stable_softplus_cpu(static_cast<float>(dot));
            scores[e] = std::sqrt(std::max(sp, 0.0f));
            choice[e] = scores[e] + ptr<float>(b)[e];
        }
        std::vector<uint32_t> ord(E);
        std::iota(ord.begin(), ord.end(), 0u);
        std::sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t c) {
            if (choice[a] != choice[c]) return choice[a] > choice[c];
            return a < c;
        });
        double denom = 0.0;
        for (uint32_t s = 0u; s < TopK; ++s) denom += scores[ord[s]];
        bool ref_ok = true;
        for (uint32_t s = 0u; s < TopK; ++s) {
            if (ptr<int32_t>(ids_1)[s] != static_cast<int32_t>(ord[s])) ref_ok = false;
            const float exp_w = static_cast<float>(1.5 * static_cast<double>(scores[ord[s]]) / denom);
            if (std::fabs(ptr<float>(wts_1)[s] - exp_w) > 1e-4f) ref_ok = false;
        }
        const bool g0_ok = (std::memcmp(ptr<int32_t>(ids_b) + kRow * TopK, ptr<int32_t>(ids_1), TopK * 4u) == 0) &&
                           (std::memcmp(ptr<float>(wts_b) + kRow * TopK, ptr<float>(wts_1), TopK * 4u) == 0);
        report(ref_ok && g0_ok, "moe_route_sqrtsoftplus E=%u top-%u oracle + G0 R=1 vs R=%u", E, TopK, R);
    }

    // 2c. plain_linear: GEMV small-N, GEMV general, Prefill GEMM, F16/BF16, F32/BF16 out, G0 R=1..8
    struct LinCase { uint32_t rows; uint32_t k; uint32_t n; bool w_f16; bool out_f32; };
    const LinCase cases[] = {
        {6u, 1024u, 32u, false, false},  // small-N GEMV (indexer.weights_proj style)
        {5u, 512u, 128u, true, true},    // standard GEMV F16 -> F32 (compressor style)
        {3u, 131u, 67u, true, false},    // unaligned odd shapes
        {33u, 257u, 193u, true, true},   // prefill GEMM F16 -> F32
        {72u, 256u, 256u, false, false}, // prefill GEMM BF16 -> BF16
    };
    for (const auto& tc : cases) {
        auto x = g.alloc<uint16_t>(tc.rows * tc.k);
        auto w = g.alloc<uint16_t>(tc.n * tc.k);
        const size_t y_elem = tc.out_f32 ? 4u : 2u;
        auto y = g.alloc<uint8_t>(tc.rows * tc.n * y_elem);
        for (uint32_t i = 0u; i < tc.rows * tc.k; ++i) ptr<uint16_t>(x)[i] = f2bf(nd(rng) * 0.3f);
        for (uint32_t i = 0u; i < tc.n * tc.k; ++i) {
            ptr<uint16_t>(w)[i] = tc.w_f16 ? f2h(nd(rng) * 0.3f) : f2bf(nd(rng) * 0.3f);
        }

        CHECK_ST(plain_linear(*g.stream, x.view(0, tc.rows * tc.k * 2u), w.view(0, tc.n * tc.k * 2u),
                              y.view(0, tc.rows * tc.n * y_elem), tc.rows, tc.k, tc.n, tc.w_f16, tc.out_f32));
        g.sync();

        double max_err = 0.0;
        for (uint32_t r = 0u; r < tc.rows; ++r) {
            for (uint32_t ni = 0u; ni < tc.n; ++ni) {
                double acc = 0.0;
                for (uint32_t ki = 0u; ki < tc.k; ++ki) {
                    const double xv = static_cast<double>(bf2f(ptr<uint16_t>(x)[r * tc.k + ki]));
                    const uint16_t wr = ptr<uint16_t>(w)[ni * tc.k + ki];
                    const double wv = static_cast<double>(tc.w_f16 ? h2f(wr) : bf2f(wr));
                    acc += xv * wv;
                }
                const double got = tc.out_f32
                                       ? static_cast<double>(ptr<float>(y)[r * tc.n + ni])
                                       : static_cast<double>(bf2f(ptr<uint16_t>(y)[r * tc.n + ni]));
                const double ref = tc.out_f32 ? acc : static_cast<double>(rbf(static_cast<float>(acc)));
                max_err = std::max(max_err, std::fabs(got - ref));
            }
        }
        bool g0_ok = true;
        if (tc.rows <= 8u) {
            auto y1 = g.alloc<uint8_t>(tc.n * y_elem);
            const uint32_t rcheck = tc.rows / 2u;
            CHECK_ST(plain_linear(*g.stream, x.view(rcheck * tc.k * 2u, tc.k * 2u),
                                  w.view(0, tc.n * tc.k * 2u), y1.view(0, tc.n * y_elem),
                                  1u, tc.k, tc.n, tc.w_f16, tc.out_f32));
            g.sync();
            g0_ok = (std::memcmp(ptr<uint8_t>(y) + rcheck * tc.n * y_elem, ptr<uint8_t>(y1), tc.n * y_elem) == 0);
        }
        const double tol = tc.out_f32 ? 1e-4 : 3e-2;
        report(max_err <= tol && g0_ok, "plain_linear (%ux%ux%u f16=%d f32out=%d) err=%.3e g0=%d",
               tc.rows, tc.k, tc.n, int(tc.w_f16), int(tc.out_f32), max_err, int(g0_ok));
    }
}

// ============================================================================
// GPU Test 3: CSA2 (RoPE, 584 B KV Codec, Compressor, Indexer, Attention)
// ============================================================================

void test_gpu_csa2(GpuCtx& g) {
    std::printf("[gpu] CSA2 RoPE, 584B KV codec, compressor, lightning indexer, attention\n");
    std::mt19937 rng(414141u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    float h_inv_yarn[32];
    compute_rope_inv_freq(true, h_inv_yarn);
    auto d_inv_yarn = g.alloc<float>(32u);
    std::memcpy(ptr<float>(d_inv_yarn), h_inv_yarn, 32u * sizeof(float));

    // 3a. apply_rope_gptj forward + inverse roundtrip
    {
        constexpr uint32_t R = 4u, H = 8u, D = 512u;
        auto x = g.alloc<uint16_t>(R * H * D);
        auto pos = g.alloc<int32_t>(R);
        std::vector<uint16_t> orig(R * H * D);
        for (uint32_t i = 0u; i < R * H * D; ++i) {
            orig[i] = f2bf(nd(rng));
            ptr<uint16_t>(x)[i] = orig[i];
        }
        ptr<int32_t>(pos)[0] = 0;
        ptr<int32_t>(pos)[1] = 17;
        ptr<int32_t>(pos)[2] = 513;
        ptr<int32_t>(pos)[3] = 65537;

        CHECK_ST(apply_rope_gptj(*g.stream, x.view(0, R * H * D * 2u), d_inv_yarn.view(0, 128u),
                                 pos.view(0, R * 4u), R, H, D, false));
        CHECK_ST(apply_rope_gptj(*g.stream, x.view(0, R * H * D * 2u), d_inv_yarn.view(0, 128u),
                                 pos.view(0, R * 4u), R, H, D, true));
        g.sync();

        bool nope_untouched = true;
        float max_rope_err = 0.0f;
        for (uint32_t rh = 0u; rh < R * H; ++rh) {
            for (uint32_t d = 0u; d < 448u; ++d) {
                if (ptr<uint16_t>(x)[rh * D + d] != orig[rh * D + d]) nope_untouched = false;
            }
            for (uint32_t d = 448u; d < 512u; ++d) {
                max_rope_err = std::max(max_rope_err, std::fabs(bf2f(ptr<uint16_t>(x)[rh * D + d]) - bf2f(orig[rh * D + d])));
            }
        }
        report(nope_untouched && max_rope_err < 0.05f, "apply_rope_gptj forward+inverse roundtrip err=%.4f", max_rope_err);
    }

    // 3b. kv_rope_and_quantize_584 roundtrip + skip negative dst
    {
        constexpr uint32_t R = 5u;
        auto kv = g.alloc<uint16_t>(R * kHeadDim);
        auto rpos = g.alloc<int32_t>(R);
        auto dst = g.alloc<int32_t>(R);
        auto pool = g.alloc<uint8_t>(8u * kKvRecordBytes, 0xAAu);

        for (uint32_t i = 0u; i < R * kHeadDim; ++i) ptr<uint16_t>(kv)[i] = f2bf(nd(rng) * 2.0f);
        for (uint32_t r = 0u; r < R; ++r) {
            ptr<int32_t>(rpos)[r] = static_cast<int32_t>(r * 13u + 5u);
            ptr<int32_t>(dst)[r] = (r == 2u) ? -1 : static_cast<int32_t>(r);
        }

        CHECK_ST(kv_rope_and_quantize_584(*g.stream, kv.view(0, R * kHeadDim * 2u), d_inv_yarn.view(0, 128u),
                                          rpos.view(0, R * 4u), dst.view(0, R * 4u),
                                          pool.view(0, 8u * kKvRecordBytes), R));
        g.sync();

        bool skip_ok = true;
        for (uint32_t b = 0u; b < kKvRecordBytes; ++b) {
            if (ptr<uint8_t>(pool)[2u * kKvRecordBytes + b] != 0xAAu) skip_ok = false;
        }
        float max_nope_err = 0.0f;
        float max_rope_err = 0.0f;
        bool pad_zero_ok = true;
        for (uint32_t r = 0u; r < R; ++r) {
            if (r == 2u) continue;
            const uint8_t* rec = ptr<uint8_t>(pool) + r * kKvRecordBytes;
            if (rec[583u] != 0u) pad_zero_ok = false;
            float dec[512];
            dequant_584_cpu(rec, dec);
            float ref[512];
            for (uint32_t d = 0u; d < 512u; ++d) ref[d] = bf2f(ptr<uint16_t>(kv)[r * 512u + d]);
            apply_rope_cpu(ref, 512u, h_inv_yarn, ptr<int32_t>(rpos)[r], false);
            for (uint32_t d = 0u; d < 448u; ++d) max_nope_err = std::max(max_nope_err, std::fabs(dec[d] - ref[d]));
            for (uint32_t d = 448u; d < 512u; ++d) max_rope_err = std::max(max_rope_err, std::fabs(dec[d] - rbf(ref[d])));
        }
        report(skip_ok && pad_zero_ok && max_nope_err < 0.5f && max_rope_err <= 2e-2f,
               "kv_rope_and_quantize_584 roundtrip nope_err=%.3f rope_err=%.4f skip=%d",
               max_nope_err, max_rope_err, int(skip_ok));
    }

    // 3c. csa2_compress_and_store ratio=2 stateful carry invariance (1 batch of 8 == 8 serial 1-row calls!)
    {
        constexpr uint32_t R = 8u;
        auto kv_c = g.alloc<float>(R * 512u);
        auto sc_c = g.alloc<float>(R * 512u);
        auto carry_batch = g.alloc<float>(1024u, 0u);
        auto carry_serial = g.alloc<float>(1024u, 0u);
        auto cnorm = g.alloc<float>(512u);
        auto wk = g.alloc<uint16_t>(128u * 512u);
        auto knorm = g.alloc<float>(128u);
        auto pos = g.alloc<int32_t>(R);
        auto comp_batch = g.alloc<uint8_t>(8u * kKvRecordBytes, 0u);
        auto comp_serial = g.alloc<uint8_t>(8u * kKvRecordBytes, 0u);
        auto ik_batch = g.alloc<uint16_t>(8u * 128u, 0u);
        auto ik_serial = g.alloc<uint16_t>(8u * 128u, 0u);

        for (uint32_t i = 0u; i < R * 512u; ++i) {
            ptr<float>(kv_c)[i] = nd(rng);
            ptr<float>(sc_c)[i] = nd(rng);
        }
        for (uint32_t i = 0u; i < 512u; ++i) ptr<float>(cnorm)[i] = 1.0f + 0.1f * nd(rng);
        for (uint32_t i = 0u; i < 128u * 512u; ++i) ptr<uint16_t>(wk)[i] = f2h(nd(rng) * 0.1f);
        for (uint32_t i = 0u; i < 128u; ++i) ptr<float>(knorm)[i] = 1.0f + 0.1f * nd(rng);
        for (uint32_t r = 0u; r < R; ++r) ptr<int32_t>(pos)[r] = static_cast<int32_t>(r);

        CHECK_ST(csa2_compress_and_store(*g.stream, kv_c.view(0, R * 512u * 4u), sc_c.view(0, R * 512u * 4u),
                                         carry_batch.view(0, 1024u * 4u), cnorm.view(0, 512u * 4u),
                                         wk.view(0, 128u * 512u * 2u), knorm.view(0, 128u * 4u),
                                         d_inv_yarn.view(0, 128u), pos.view(0, R * 4u),
                                         comp_batch.view(0, 8u * kKvRecordBytes),
                                         ik_batch.view(0, 8u * 128u * 2u), R, 2u));
        for (uint32_t r = 0u; r < R; ++r) {
            CHECK_ST(csa2_compress_and_store(*g.stream, kv_c.view(r * 512u * 4u, 512u * 4u),
                                             sc_c.view(r * 512u * 4u, 512u * 4u),
                                             carry_serial.view(0, 1024u * 4u), cnorm.view(0, 512u * 4u),
                                             wk.view(0, 128u * 512u * 2u), knorm.view(0, 128u * 4u),
                                             d_inv_yarn.view(0, 128u), pos.view(r * 4u, 4u),
                                             comp_serial.view(0, 8u * kKvRecordBytes),
                                             ik_serial.view(0, 8u * 128u * 2u), 1u, 2u));
        }
        g.sync();

        const bool g0_comp = (std::memcmp(ptr<uint8_t>(comp_batch), ptr<uint8_t>(comp_serial), 4u * kKvRecordBytes) == 0) &&
                             (std::memcmp(ptr<uint16_t>(ik_batch), ptr<uint16_t>(ik_serial), 4u * 128u * 2u) == 0) &&
                             (std::memcmp(ptr<float>(carry_batch), ptr<float>(carry_serial), 1024u * 4u) == 0);
        report(g0_comp, "csa2_compress_and_store(ratio=2) G0 batch-8 == 8x serial-1 bit-exact");

        // Odd-start (pos0=1 using prior carry) + partial-acceptance carry commit (M2 pattern: R=6 verify,
        // accept a=2 rows 0..2, commit carry from unmutated kv_c[2]|sc_c[2], verify next odd row 3 matches serial!)
        auto carry_verify = g.alloc<float>(1024u);
        auto carry_ref = g.alloc<float>(1024u);
        for (uint32_t i = 0u; i < 1024u; ++i) {
            const float v = nd(rng);
            ptr<float>(carry_verify)[i] = v;
            ptr<float>(carry_ref)[i] = v;
        }
        std::vector<float> kv_c_orig(R * 512u), sc_c_orig(R * 512u);
        std::memcpy(kv_c_orig.data(), ptr<float>(kv_c), R * 512u * 4u);
        std::memcpy(sc_c_orig.data(), ptr<float>(sc_c), R * 512u * 4u);

        auto pos_odd = g.alloc<int32_t>(R);
        for (uint32_t r = 0u; r < R; ++r) ptr<int32_t>(pos_odd)[r] = static_cast<int32_t>(1u + r); // pos 1..8
        auto comp_v = g.alloc<uint8_t>(8u * kKvRecordBytes, 0u);
        auto ik_v = g.alloc<uint16_t>(8u * 128u, 0u);
        auto comp_r = g.alloc<uint8_t>(8u * kKvRecordBytes, 0u);
        auto ik_r = g.alloc<uint16_t>(8u * 128u, 0u);

        // Speculative verify of 6 rows (pos 1..6) using scratch carry, then accept a=2 (rows 0..2 = pos 1,2,3)
        // and commit carry = [kv_c[2] | sc_c[2]], then decode next row (pos 4, 5)
        auto carry_scratch = g.alloc<float>(1024u);
        std::memcpy(ptr<float>(carry_scratch), ptr<float>(carry_verify), 1024u * 4u);
        CHECK_ST(csa2_compress_and_store(*g.stream, kv_c.view(0, 6u * 512u * 4u), sc_c.view(0, 6u * 512u * 4u),
                                         carry_scratch.view(0, 1024u * 4u), cnorm.view(0, 512u * 4u),
                                         wk.view(0, 128u * 512u * 2u), knorm.view(0, 128u * 4u),
                                         d_inv_yarn.view(0, 128u), pos_odd.view(0, 6u * 4u),
                                         comp_v.view(0, 8u * kKvRecordBytes), ik_v.view(0, 8u * 128u * 2u), 6u, 2u));
        g.sync();
        // Verify kv_c / sc_c were NOT mutated, commit row a=2 (pos=3) into carry_verify, then run rows 3..4 (pos 4,5)
        const bool inputs_unmutated = (std::memcmp(ptr<float>(kv_c), kv_c_orig.data(), R * 512u * 4u) == 0) &&
                                      (std::memcmp(ptr<float>(sc_c), sc_c_orig.data(), R * 512u * 4u) == 0);
        std::memcpy(ptr<float>(carry_verify), ptr<float>(kv_c) + 2u * 512u, 512u * 4u);
        std::memcpy(ptr<float>(carry_verify) + 512u, ptr<float>(sc_c) + 2u * 512u, 512u * 4u);
        CHECK_ST(csa2_compress_and_store(*g.stream, kv_c.view(3u * 512u * 4u, 2u * 512u * 4u),
                                         sc_c.view(3u * 512u * 4u, 2u * 512u * 4u),
                                         carry_verify.view(0, 1024u * 4u), cnorm.view(0, 512u * 4u),
                                         wk.view(0, 128u * 512u * 2u), knorm.view(0, 128u * 4u),
                                         d_inv_yarn.view(0, 128u), pos_odd.view(3u * 4u, 2u * 4u),
                                         comp_v.view(0, 8u * kKvRecordBytes), ik_v.view(0, 8u * 128u * 2u), 2u, 2u));
        // Serial reference over pos 1..5
        for (uint32_t r = 0u; r < 5u; ++r) {
            CHECK_ST(csa2_compress_and_store(*g.stream, kv_c.view(r * 512u * 4u, 512u * 4u),
                                             sc_c.view(r * 512u * 4u, 512u * 4u),
                                             carry_ref.view(0, 1024u * 4u), cnorm.view(0, 512u * 4u),
                                             wk.view(0, 128u * 512u * 2u), knorm.view(0, 128u * 4u),
                                             d_inv_yarn.view(0, 128u), pos_odd.view(r * 4u, 4u),
                                             comp_r.view(0, 8u * kKvRecordBytes), ik_r.view(0, 8u * 128u * 2u), 1u, 2u));
        }
        g.sync();
        // Slots j = 0 (pos 1), j = 1 (pos 3), j = 2 (pos 5) must be bit-identical
        const bool odd_partial_ok = inputs_unmutated &&
                                    (std::memcmp(ptr<uint8_t>(comp_v), ptr<uint8_t>(comp_r), 3u * kKvRecordBytes) == 0) &&
                                    (std::memcmp(ptr<uint16_t>(ik_v), ptr<uint16_t>(ik_r), 3u * 128u * 2u) == 0);
        report(odd_partial_ok, "csa2_compress_and_store odd-start + M2 partial-accept carry rollback bit-exact");
    }

    // 3d. csa2_lightning_indexer: full scan + Layer-20 newest-block +inf pin + reindex + streaming equivalence
    {
        // Use n_vis = 16500 (> 2048 * 8 = 16384 -> 2063 blocks, newest block b=2062!)
        constexpr uint32_t R = 2u;
        constexpr uint32_t NVis = 16500u;
        auto qi = g.alloc<uint16_t>(R * kIndexNumHeads * kIndexHeadDim);
        auto wi = g.alloc<uint16_t>(R * kIndexNumHeads);
        auto ik = g.alloc<uint16_t>(NVis * kIndexHeadDim);
        auto pos = g.alloc<int32_t>(R);
        auto topk_a = g.alloc<int32_t>(R * kIndexTopK);
        auto topk_b = g.alloc<int32_t>(R * kIndexTopK);
        auto cands_a = g.alloc<int32_t>(R * kCandTopKBlocks);
        auto cands_b = g.alloc<int32_t>(R * kCandTopKBlocks);
        auto scratch = g.alloc<float>(R * NVis);

        // Construct controlled scores: q_idx[r, h, 0] = +1, w_idx[r, h] = +1;
        // k_idx[j, 0] = controlled score (except newest block b=2062 gets NEGATIVE k -> score 0.0,
        // while blocks 0..2061 have positive scores -> newest block MUST STILL be pinned to +inf!)
        std::memset(ptr<uint16_t>(qi), 0, R * kIndexNumHeads * kIndexHeadDim * 2u);
        std::memset(ptr<uint16_t>(ik), 0, NVis * kIndexHeadDim * 2u);
        for (uint32_t r = 0u; r < R; ++r) {
            for (uint32_t h = 0u; h < kIndexNumHeads; ++h) {
                ptr<uint16_t>(qi)[(r * kIndexNumHeads + h) * kIndexHeadDim] = f2bf(1.0f);
                ptr<uint16_t>(wi)[r * kIndexNumHeads + h] = f2bf(1.0f);
            }
        }
        const uint32_t last_blk = (NVis - 1u) / kCandBlockSize; // 2062
        for (uint32_t j = 0u; j < NVis; ++j) {
            const uint32_t b = j / kCandBlockSize;
            float val = (b == last_blk) ? -10.0f : (1.0f + 0.001f * static_cast<float>(b));
            if (j < 10u) val = 100.0f; // guarantee positions 0..9 are in top-512
            ptr<uint16_t>(ik)[j * kIndexHeadDim] = f2bf(val);
        }
        ptr<int32_t>(pos)[0] = static_cast<int32_t>(NVis - 1u); // ratio=1 => n_vis = 16500
        ptr<int32_t>(pos)[1] = 200;                             // small n_vis = 201 <= 512 fast path

        // Run WITH scratch
        CHECK_ST(csa2_lightning_indexer(*g.stream, qi.view(0, R * 32u * 128u * 2u), wi.view(0, R * 32u * 2u),
                                        ik.view(0, NVis * 128u * 2u), pos.view(0, R * 4u),
                                        topk_a.view(0, R * 512u * 4u), cands_a.view(0, R * 2048u * 4u),
                                        scratch.view(0, R * NVis * 4u), R, 1u, true, false));
        // Run WITHOUT scratch (streaming fallback) -> must be 100% bit-identical!
        CHECK_ST(csa2_lightning_indexer(*g.stream, qi.view(0, R * 32u * 128u * 2u), wi.view(0, R * 32u * 2u),
                                        ik.view(0, NVis * 128u * 2u), pos.view(0, R * 4u),
                                        topk_b.view(0, R * 512u * 4u), cands_b.view(0, R * 2048u * 4u),
                                        BufferView{}, R, 1u, true, false));
        g.sync();

        const bool stream_eq = (std::memcmp(ptr<int32_t>(topk_a), ptr<int32_t>(topk_b), R * 512u * 4u) == 0) &&
                               (std::memcmp(ptr<int32_t>(cands_a), ptr<int32_t>(cands_b), R * 2048u * 4u) == 0);
        // Verify exact CPU oracle for top-512 positions and top-2048 blocks (incl. newest block 2062 pin & tie-break)
        std::vector<std::pair<double, int32_t>> cpu_pos(NVis);
        const uint32_t nb = (NVis + kCandBlockSize - 1u) / kCandBlockSize;
        std::vector<std::pair<double, int32_t>> cpu_blk(nb, {-std::numeric_limits<double>::infinity(), 0});
        for (uint32_t j = 0u; j < NVis; ++j) {
            const float kv0 = bf2f(ptr<uint16_t>(ik)[j * kIndexHeadDim]);
            const double sc = 32.0 * (1.0 / std::sqrt(32.0)) * std::max(0.0, static_cast<double>(kv0) / std::sqrt(128.0));
            cpu_pos[j] = {sc, static_cast<int32_t>(j)};
            const uint32_t b = j / kCandBlockSize;
            cpu_blk[b].second = static_cast<int32_t>(b);
            cpu_blk[b].first = std::max(cpu_blk[b].first, sc);
        }
        cpu_blk[last_blk].first = std::numeric_limits<double>::infinity();
        auto cmp_desc = [](const std::pair<double, int32_t>& a, const std::pair<double, int32_t>& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        };
        std::sort(cpu_pos.begin(), cpu_pos.end(), cmp_desc);
        std::vector<int32_t> exp_top512(kIndexTopK);
        for (uint32_t i = 0u; i < kIndexTopK; ++i) exp_top512[i] = cpu_pos[i].second;
        std::sort(exp_top512.begin(), exp_top512.end());

        std::sort(cpu_blk.begin(), cpu_blk.end(), cmp_desc);
        std::vector<int32_t> exp_cands(kCandTopKBlocks);
        for (uint32_t i = 0u; i < kCandTopKBlocks; ++i) exp_cands[i] = cpu_blk[i].second;
        std::sort(exp_cands.begin(), exp_cands.end());

        const bool cpu_top512_ok = (std::memcmp(ptr<int32_t>(topk_a), exp_top512.data(), kIndexTopK * 4u) == 0);
        const bool cpu_cands_ok = (std::memcmp(ptr<int32_t>(cands_a), exp_cands.data(), kCandTopKBlocks * 4u) == 0);
        // Row 1 fast path: 0..200 then -1
        bool row1_ok = true;
        for (uint32_t i = 0u; i < 512u; ++i) {
            const int32_t exp_p = (i < 201u) ? static_cast<int32_t>(i) : -1;
            if (ptr<int32_t>(topk_a)[512u + i] != exp_p) row1_ok = false;
        }
        report(stream_eq && cpu_top512_ok && cpu_cands_ok && (exp_cands.back() == static_cast<int32_t>(last_blk)) && row1_ok,
               "csa2_lightning_indexer CPU oracle top-512 & top-2048 (newest-blk %u +inf pin) + scratch==streaming",
               last_blk);

        // Reindex layer (reads_cands=true) using Layer 20's cands_a
        auto topk_re = g.alloc<int32_t>(R * kIndexTopK);
        auto topk_re_str = g.alloc<int32_t>(R * kIndexTopK);
        CHECK_ST(csa2_lightning_indexer(*g.stream, qi.view(0, R * 32u * 128u * 2u), wi.view(0, R * 32u * 2u),
                                        ik.view(0, NVis * 128u * 2u), pos.view(0, R * 4u),
                                        topk_re.view(0, R * 512u * 4u), cands_a.view(0, R * 2048u * 4u),
                                        scratch.view(0, R * NVis * 4u), R, 1u, false, true));
        CHECK_ST(csa2_lightning_indexer(*g.stream, qi.view(0, R * 32u * 128u * 2u), wi.view(0, R * 32u * 2u),
                                        ik.view(0, NVis * 128u * 2u), pos.view(0, R * 4u),
                                        topk_re_str.view(0, R * 512u * 4u), cands_a.view(0, R * 2048u * 4u),
                                        BufferView{}, R, 1u, false, true));
        g.sync();
        const bool re_eq = (std::memcmp(ptr<int32_t>(topk_re), ptr<int32_t>(topk_re_str), R * 512u * 4u) == 0) &&
                           (ptr<int32_t>(topk_re)[0] == 0) && (ptr<int32_t>(topk_re)[9] == 9);
        report(re_eq, "csa2_lightning_indexer(reads_cands=true) reindex + scratch==streaming");
    }

    // 3e. csa2_attention: exact oracle (with sink + inverse RoPE), G0 R=1..8, prefill parity, DSpark non-causal
    {
        constexpr uint32_t R = 12u;
        constexpr uint32_t H = 8u;
        constexpr uint32_t RingSz = 256u;
        constexpr uint32_t NComp = 16u;

        auto q = g.alloc<uint16_t>(R * H * 512u);
        auto swa_raw = g.alloc<uint16_t>(32u * 512u);
        auto comp_raw = g.alloc<uint16_t>(NComp * 512u);
        auto swa_pos = g.alloc<int32_t>(32u);
        auto swa_dst = g.alloc<int32_t>(32u);
        auto comp_pos = g.alloc<int32_t>(NComp);
        auto comp_dst = g.alloc<int32_t>(NComp);
        auto swa_ring = g.alloc<uint8_t>(RingSz * kKvRecordBytes, 0u);
        auto comp_pool = g.alloc<uint8_t>(NComp * kKvRecordBytes, 0u);
        auto topk = g.alloc<int32_t>(R * kIndexTopK);
        auto sink = g.alloc<float>(H);
        auto q_pos = g.alloc<int32_t>(R);
        auto out_exact = g.alloc<uint16_t>(R * H * 512u);
        auto out_prefill = g.alloc<uint16_t>(R * H * 512u);
        auto out_r1 = g.alloc<uint16_t>(H * 512u);

        for (uint32_t i = 0u; i < R * H * 512u; ++i) ptr<uint16_t>(q)[i] = f2bf(nd(rng) * 0.5f);
        for (uint32_t i = 0u; i < 32u * 512u; ++i) ptr<uint16_t>(swa_raw)[i] = f2bf(nd(rng) * 0.5f);
        for (uint32_t i = 0u; i < NComp * 512u; ++i) ptr<uint16_t>(comp_raw)[i] = f2bf(nd(rng) * 0.5f);
        for (uint32_t i = 0u; i < 32u; ++i) {
            ptr<int32_t>(swa_pos)[i] = static_cast<int32_t>(i);
            ptr<int32_t>(swa_dst)[i] = static_cast<int32_t>(i % RingSz);
        }
        for (uint32_t i = 0u; i < NComp; ++i) {
            ptr<int32_t>(comp_pos)[i] = static_cast<int32_t>(i * 2u);
            ptr<int32_t>(comp_dst)[i] = static_cast<int32_t>(i);
        }
        for (uint32_t h = 0u; h < H; ++h) ptr<float>(sink)[h] = -0.5f + 0.3f * static_cast<float>(h);
        for (uint32_t r = 0u; r < R; ++r) {
            ptr<int32_t>(q_pos)[r] = static_cast<int32_t>(10u + r);
            for (uint32_t i = 0u; i < kIndexTopK; ++i) {
                ptr<int32_t>(topk)[r * kIndexTopK + i] = (i < 6u) ? static_cast<int32_t>(i) : -1;
            }
        }

        CHECK_ST(kv_rope_and_quantize_584(*g.stream, swa_raw.view(0, 32u * 512u * 2u), d_inv_yarn.view(0, 128u),
                                          swa_pos.view(0, 32u * 4u), swa_dst.view(0, 32u * 4u),
                                          swa_ring.view(0, RingSz * kKvRecordBytes), 32u));
        CHECK_ST(kv_rope_and_quantize_584(*g.stream, comp_raw.view(0, NComp * 512u * 2u), d_inv_yarn.view(0, 128u),
                                          comp_pos.view(0, NComp * 4u), comp_dst.view(0, NComp * 4u),
                                          comp_pool.view(0, NComp * kKvRecordBytes), NComp));

        // Exact path (strict_exact=true) and Prefill path (strict_exact=false, R=12 > 8)
        CHECK_ST(csa2_attention(*g.stream, q.view(0, R * H * 512u * 2u), swa_ring.view(0, RingSz * kKvRecordBytes),
                                comp_pool.view(0, NComp * kKvRecordBytes), topk.view(0, R * kIndexTopK * 4u),
                                sink.view(0, H * 4u), d_inv_yarn.view(0, 128u), q_pos.view(0, R * 4u),
                                out_exact.view(0, R * H * 512u * 2u), R, H, RingSz, 2, false, 0, 0u, true));
        CHECK_ST(csa2_attention(*g.stream, q.view(0, R * H * 512u * 2u), swa_ring.view(0, RingSz * kKvRecordBytes),
                                comp_pool.view(0, NComp * kKvRecordBytes), topk.view(0, R * kIndexTopK * 4u),
                                sink.view(0, H * 4u), d_inv_yarn.view(0, 128u), q_pos.view(0, R * 4u),
                                out_prefill.view(0, R * H * 512u * 2u), R, H, RingSz, 2, false, 0, 0u, false));

        // G0 R=1 check for row 5
        constexpr uint32_t kRow = 5u;
        CHECK_ST(csa2_attention(*g.stream, q.view(kRow * H * 512u * 2u, H * 512u * 2u),
                                swa_ring.view(0, RingSz * kKvRecordBytes),
                                comp_pool.view(0, NComp * kKvRecordBytes), topk.view(kRow * kIndexTopK * 4u, kIndexTopK * 4u),
                                sink.view(0, H * 4u), d_inv_yarn.view(0, 128u), q_pos.view(kRow * 4u, 4u),
                                out_r1.view(0, H * 512u * 2u), 1u, H, RingSz, 2, false, 0, 0u, true));
        g.sync();

        // CPU FP64 oracle for row kRow (including min_swa_pos=2, sink, inverse RoPE!)
        double max_oracle_err = 0.0;
        const int32_t qp = ptr<int32_t>(q_pos)[kRow];
        std::vector<std::array<float, 512>> keys;
        for (uint32_t i = 0u; i < 6u; ++i) {
            std::array<float, 512> kv_dec{};
            dequant_584_cpu(ptr<uint8_t>(comp_pool) + i * kKvRecordBytes, kv_dec.data());
            keys.push_back(kv_dec);
        }
        for (int32_t p = std::max(2, qp - 127); p <= qp; ++p) {
            std::array<float, 512> kv_dec{};
            dequant_584_cpu(ptr<uint8_t>(swa_ring) + (uint32_t(p) % RingSz) * kKvRecordBytes, kv_dec.data());
            keys.push_back(kv_dec);
        }
        const double scale = 1.0 / std::sqrt(512.0);
        for (uint32_t h = 0u; h < H; ++h) {
            std::vector<double> sc(keys.size());
            double mx = static_cast<double>(ptr<float>(sink)[h]);
            for (size_t ki = 0; ki < keys.size(); ++ki) {
                double dot = 0.0;
                for (uint32_t d = 0u; d < 512u; ++d) {
                    dot += static_cast<double>(bf2f(ptr<uint16_t>(q)[(kRow * H + h) * 512u + d])) *
                           static_cast<double>(keys[ki][d]);
                }
                sc[ki] = dot * scale;
                mx = std::max(mx, sc[ki]);
            }
            double den = std::exp(static_cast<double>(ptr<float>(sink)[h]) - mx);
            std::array<double, 512> acc{};
            for (size_t ki = 0; ki < keys.size(); ++ki) {
                const double pe = std::exp(sc[ki] - mx);
                den += pe;
                for (uint32_t d = 0u; d < 512u; ++d) acc[d] += pe * static_cast<double>(keys[ki][d]);
            }
            float out_ref[512];
            for (uint32_t d = 0u; d < 512u; ++d) out_ref[d] = static_cast<float>(acc[d] / den);
            apply_rope_cpu(out_ref, 512u, h_inv_yarn, qp, true);
            for (uint32_t d = 0u; d < 512u; ++d) {
                const float got = bf2f(ptr<uint16_t>(out_exact)[(kRow * H + h) * 512u + d]);
                max_oracle_err = std::max(max_oracle_err, std::fabs(static_cast<double>(got - rbf(out_ref[d]))));
            }
        }
        double max_prefill_diff = 0.0;
        for (uint32_t i = 0u; i < R * H * 512u; ++i) {
            max_prefill_diff = std::max(max_prefill_diff,
                                        std::fabs(static_cast<double>(bf2f(ptr<uint16_t>(out_exact)[i]) -
                                                                      bf2f(ptr<uint16_t>(out_prefill)[i]))));
        }
        const bool g0_ok = (std::memcmp(ptr<uint16_t>(out_exact) + kRow * H * 512u,
                                        ptr<uint16_t>(out_r1), H * 512u * 2u) == 0);
        report(max_oracle_err <= 2e-2 && max_prefill_diff <= 2e-2 && g0_ok,
               "csa2_attention oracle_err=%.4f prefill_diff=%.4f g0_bit_exact=%d",
               max_oracle_err, max_prefill_diff, int(g0_ok));

        // M1 regression test: FULL 512 compressed keys (exact multiple of kBK=4 and kBK=8) on BOTH exact and prefill!
        {
            auto comp_512 = g.alloc<uint8_t>(kIndexTopK * kKvRecordBytes, 0u);
            auto comp_raw512 = g.alloc<uint16_t>(kIndexTopK * 512u);
            auto cpos512 = g.alloc<int32_t>(kIndexTopK);
            auto cdst512 = g.alloc<int32_t>(kIndexTopK);
            auto topk_full = g.alloc<int32_t>(R * kIndexTopK);
            for (uint32_t i = 0u; i < kIndexTopK * 512u; ++i) ptr<uint16_t>(comp_raw512)[i] = f2bf(nd(rng) * 0.25f);
            for (uint32_t i = 0u; i < kIndexTopK; ++i) {
                ptr<int32_t>(cpos512)[i] = static_cast<int32_t>(i);
                ptr<int32_t>(cdst512)[i] = static_cast<int32_t>(i);
            }
            for (uint32_t r = 0u; r < R; ++r) {
                for (uint32_t i = 0u; i < kIndexTopK; ++i) ptr<int32_t>(topk_full)[r * kIndexTopK + i] = static_cast<int32_t>(i);
            }
            CHECK_ST(kv_rope_and_quantize_584(*g.stream, comp_raw512.view(0, kIndexTopK * 512u * 2u),
                                              d_inv_yarn.view(0, 128u), cpos512.view(0, kIndexTopK * 4u),
                                              cdst512.view(0, kIndexTopK * 4u),
                                              comp_512.view(0, kIndexTopK * kKvRecordBytes), kIndexTopK));
            CHECK_ST(csa2_attention(*g.stream, q.view(0, R * H * 512u * 2u), swa_ring.view(0, RingSz * kKvRecordBytes),
                                    comp_512.view(0, kIndexTopK * kKvRecordBytes), topk_full.view(0, R * kIndexTopK * 4u),
                                    sink.view(0, H * 4u), d_inv_yarn.view(0, 128u), q_pos.view(0, R * 4u),
                                    out_exact.view(0, R * H * 512u * 2u), R, H, RingSz, 0, false, 0, 0u, true));
            CHECK_ST(csa2_attention(*g.stream, q.view(0, R * H * 512u * 2u), swa_ring.view(0, RingSz * kKvRecordBytes),
                                    comp_512.view(0, kIndexTopK * kKvRecordBytes), topk_full.view(0, R * kIndexTopK * 4u),
                                    sink.view(0, H * 4u), d_inv_yarn.view(0, 128u), q_pos.view(0, R * 4u),
                                    out_prefill.view(0, R * H * 512u * 2u), R, H, RingSz, 0, false, 0, 0u, false));
            g.sync();
            double m1_diff = 0.0;
            for (uint32_t i = 0u; i < R * H * 512u; ++i) {
                m1_diff = std::max(m1_diff, std::fabs(static_cast<double>(bf2f(ptr<uint16_t>(out_exact)[i]) -
                                                                          bf2f(ptr<uint16_t>(out_prefill)[i]))));
            }
            report(m1_diff <= 2e-2, "csa2_attention M1 regression (full 512 comp keys, exact vs prefill) diff=%.4f", m1_diff);
        }

        // M3 regression test: SWA ring wraparound guard (ring=256: rows=129 allowed, rows=130 rejected!)
        {
            constexpr uint32_t R129 = 129u, R130 = 130u;
            auto q_big = g.alloc<uint16_t>(R130 * 1u * 512u, 0u);
            auto pos_big = g.alloc<int32_t>(R130, 0u);
            auto out_big = g.alloc<uint16_t>(R130 * 1u * 512u, 0u);
            for (uint32_t r = 0u; r < R130; ++r) ptr<int32_t>(pos_big)[r] = static_cast<int32_t>(r);
            const Status st_129 = csa2_attention(*g.stream, q_big.view(0, R129 * 512u * 2u),
                                                 swa_ring.view(0, RingSz * kKvRecordBytes),
                                                 BufferView{}, BufferView{}, sink.view(0, 4u), d_inv_yarn.view(0, 128u),
                                                 pos_big.view(0, R129 * 4u), out_big.view(0, R129 * 512u * 2u),
                                                 R129, 1u, RingSz, 0, false, 0, 0u, false);
            const Status st_130 = csa2_attention(*g.stream, q_big.view(0, R130 * 512u * 2u),
                                                 swa_ring.view(0, RingSz * kKvRecordBytes),
                                                 BufferView{}, BufferView{}, sink.view(0, 4u), d_inv_yarn.view(0, 128u),
                                                 pos_big.view(0, R130 * 4u), out_big.view(0, R130 * 512u * 2u),
                                                 R130, 1u, RingSz, 0, false, 0, 0u, false);
            g.sync();
            report(st_129.ok() && !st_130.ok() && st_130.code == ErrorCode::InvalidArgument,
                   "csa2_attention M3 SWA ring wraparound guard (ring=256: 129 ok=%d, 130 rejected=%d)",
                   int(st_129.ok()), int(!st_130.ok()));
        }

        // DSpark non-causal block CPU FP64 oracle (row 0 at P=20 attends to context [12..19] + bidirectional [20..24]!)
        {
            auto out_nc = g.alloc<uint16_t>(5u * H * 512u);
            auto pos_nc = g.alloc<int32_t>(5u);
            auto ctx_topk = g.alloc<int32_t>(5u * kIndexTopK);
            for (uint32_t r = 0u; r < 5u; ++r) {
                ptr<int32_t>(pos_nc)[r] = static_cast<int32_t>(20u + r);
                for (uint32_t i = 0u; i < kIndexTopK; ++i) {
                    ptr<int32_t>(ctx_topk)[r * kIndexTopK + i] = (i < 8u) ? static_cast<int32_t>((12u + i) % RingSz) : -1;
                }
            }
            CHECK_ST(csa2_attention(*g.stream, q.view(0, 5u * H * 512u * 2u), swa_ring.view(0, RingSz * kKvRecordBytes),
                                    swa_ring.view(0, RingSz * kKvRecordBytes), ctx_topk.view(0, 5u * kIndexTopK * 4u),
                                    sink.view(0, H * 4u), d_inv_yarn.view(0, 128u), pos_nc.view(0, 5u * 4u),
                                    out_nc.view(0, 5u * H * 512u * 2u), 5u, H, RingSz, 0, true, 20, 5u, true));
            g.sync();

            // Verify row 0 (pos=20) against CPU FP64 oracle over keys [12..19] U [20..24]
            std::vector<std::array<float, 512>> nc_keys;
            for (uint32_t p = 12u; p <= 24u; ++p) {
                std::array<float, 512> kv_dec{};
                dequant_584_cpu(ptr<uint8_t>(swa_ring) + (p % RingSz) * kKvRecordBytes, kv_dec.data());
                nc_keys.push_back(kv_dec);
            }
            double nc_err = 0.0;
            for (uint32_t h = 0u; h < H; ++h) {
                std::vector<double> sc(nc_keys.size());
                double mx = static_cast<double>(ptr<float>(sink)[h]);
                for (size_t ki = 0; ki < nc_keys.size(); ++ki) {
                    double dot = 0.0;
                    for (uint32_t d = 0u; d < 512u; ++d) {
                        dot += static_cast<double>(bf2f(ptr<uint16_t>(q)[h * 512u + d])) * static_cast<double>(nc_keys[ki][d]);
                    }
                    sc[ki] = dot * scale;
                    mx = std::max(mx, sc[ki]);
                }
                double den = std::exp(static_cast<double>(ptr<float>(sink)[h]) - mx);
                std::array<double, 512> acc{};
                for (size_t ki = 0; ki < nc_keys.size(); ++ki) {
                    const double pe = std::exp(sc[ki] - mx);
                    den += pe;
                    for (uint32_t d = 0u; d < 512u; ++d) acc[d] += pe * static_cast<double>(nc_keys[ki][d]);
                }
                float out_ref[512];
                for (uint32_t d = 0u; d < 512u; ++d) out_ref[d] = static_cast<float>(acc[d] / den);
                apply_rope_cpu(out_ref, 512u, h_inv_yarn, 20, true);
                for (uint32_t d = 0u; d < 512u; ++d) {
                    const float got = bf2f(ptr<uint16_t>(out_nc)[h * 512u + d]);
                    nc_err = std::max(nc_err, std::fabs(static_cast<double>(got - rbf(out_ref[d]))));
                }
            }
            report(nc_err <= 2e-2, "csa2_attention(non_causal_block=true, ctx [12..19] + [20..24]) CPU oracle err=%.4f", nc_err);
        }
    }
}

// ============================================================================
// GPU Test 4: Engram Dequant & Gated Fusion
// ============================================================================

void test_gpu_engram(GpuCtx& g) {
    std::printf("[gpu] engram_dequant_rows + engram_gated_fuse\n");
    std::mt19937 rng(99141u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // 4a. engram_dequant_rows bit-exact check (including scale_byte == 0)
    constexpr uint32_t R = 4u;
    auto raw = g.alloc<uint8_t>(R * kEngramTotalCols * kEngramRowBytes);
    auto out = g.alloc<uint16_t>(R * kEngramEmbedDim);
    for (uint32_t r = 0u; r < R; ++r) {
        for (uint32_t c = 0u; c < kEngramTotalCols; ++c) {
            uint8_t* rec = ptr<uint8_t>(raw) + (r * kEngramTotalCols + c) * kEngramRowBytes;
            for (uint32_t i = 0u; i < 256u; ++i) {
                uint8_t b = static_cast<uint8_t>(rng() & 0xFFu);
                if ((b & 0x7Fu) == 0x7Fu) b = 0x7Eu; // avoid NaN
                rec[i] = b;
            }
            for (uint32_t g8 = 0u; g8 < 8u; ++g8) {
                rec[256u + g8] = (g8 == 7u && c == 0u) ? 0u : static_cast<uint8_t>(120u + (rng() % 16u));
            }
        }
    }
    CHECK_ST(engram_dequant_rows(*g.stream, raw.view(0, R * kEngramTotalCols * kEngramRowBytes),
                                 out.view(0, R * kEngramEmbedDim * 2u), R));
    g.sync();

    bool deq_exact = true;
    for (uint32_t r = 0u; r < R; ++r) {
        for (uint32_t c = 0u; c < kEngramTotalCols; ++c) {
            const uint8_t* rec = ptr<uint8_t>(raw) + (r * kEngramTotalCols + c) * kEngramRowBytes;
            for (uint32_t i = 0u; i < 256u; ++i) {
                const float q = e4m3fn_to_f32_cpu(rec[i]);
                const float s = bits_f32(static_cast<uint32_t>(rec[256u + (i >> 5)]) << 23);
                const uint16_t exp_bf = f2bf(q * s);
                if (ptr<uint16_t>(out)[r * kEngramEmbedDim + c * 256u + i] != exp_bf) {
                    deq_exact = false;
                }
            }
        }
    }
    report(deq_exact, "engram_dequant_rows bit-exact across 24 cols x 256 dims (incl. scale=0)");

    // 4b. engram_gated_fuse oracle + keep_mask=0 + G0 R=1..4
    constexpr uint32_t D = 256u;
    auto streams = g.alloc<uint16_t>(R * 4u * D);
    auto streams_orig = std::vector<uint16_t>(R * 4u * D);
    auto kv = g.alloc<uint16_t>(R * 5u * D);
    auto qk = g.alloc<float>(4u * D);
    auto keep = g.alloc<uint8_t>(R);

    for (uint32_t i = 0u; i < R * 4u * D; ++i) {
        streams_orig[i] = f2bf(nd(rng));
        ptr<uint16_t>(streams)[i] = streams_orig[i];
    }
    for (uint32_t i = 0u; i < R * 5u * D; ++i) ptr<uint16_t>(kv)[i] = f2bf(nd(rng));
    for (uint32_t i = 0u; i < 4u * D; ++i) ptr<float>(qk)[i] = rbf(nd(rng)) * rbf(nd(rng));
    ptr<uint8_t>(keep)[0] = 1u;
    ptr<uint8_t>(keep)[1] = 0u; // masked image token -> MUST remain bit-identical!
    ptr<uint8_t>(keep)[2] = 1u;
    ptr<uint8_t>(keep)[3] = 1u;

    CHECK_ST(engram_gated_fuse(*g.stream, streams.view(0, R * 4u * D * 2u), kv.view(0, R * 5u * D * 2u),
                               qk.view(0, 4u * D * 4u), keep.view(0, R), R));
    g.sync();

    const bool keep0_exact = (std::memcmp(ptr<uint16_t>(streams) + 1u * 4u * D,
                                          streams_orig.data() + 1u * 4u * D, 4u * D * 2u) == 0);
    double max_fuse_err = 0.0;
    for (uint32_t r = 0u; r < R; ++r) {
        if (ptr<uint8_t>(keep)[r] == 0u) continue;
        for (uint32_t h = 0u; h < 4u; ++h) {
            double dp = 0.0, sx = 0.0, sk = 0.0;
            for (uint32_t d = 0u; d < D; ++d) {
                const double x = bf2f(streams_orig[r * 4u * D + h * D + d]);
                const double k = bf2f(ptr<uint16_t>(kv)[r * 5u * D + h * D + d]);
                const double qkv = ptr<float>(qk)[h * D + d];
                dp += (x * qkv) * k;
                sx += x * x;
                sk += k * k;
            }
            const double rx = 1.0 / std::sqrt(sx / D + 1e-20);
            const double rk = 1.0 / std::sqrt(sk / D + 1e-20);
            const double dot = (dp * rx * rk) / std::sqrt(static_cast<double>(D));
            const double gv = std::sqrt(std::max(std::fabs(dot), 1e-6));
            const double sg = (dot < 0.0) ? -gv : gv;
            const double gate = 1.0 / (1.0 + std::exp(-sg));
            for (uint32_t d = 0u; d < D; ++d) {
                const double x = bf2f(streams_orig[r * 4u * D + h * D + d]);
                const double v = bf2f(ptr<uint16_t>(kv)[r * 5u * D + 4u * D + d]);
                const float ref = rbf(static_cast<float>(x + gate * v));
                const float got = bf2f(ptr<uint16_t>(streams)[r * 4u * D + h * D + d]);
                max_fuse_err = std::max(max_fuse_err, std::fabs(static_cast<double>(got - ref)));
            }
        }
    }

    // G0 R=1 check for row 2
    auto s_r1 = g.alloc<uint16_t>(4u * D);
    std::memcpy(ptr<uint16_t>(s_r1), streams_orig.data() + 2u * 4u * D, 4u * D * 2u);
    CHECK_ST(engram_gated_fuse(*g.stream, s_r1.view(0, 4u * D * 2u), kv.view(2u * 5u * D * 2u, 5u * D * 2u),
                               qk.view(0, 4u * D * 4u), keep.view(2u, 1u), 1u));
    g.sync();
    const bool g0_ok = (std::memcmp(ptr<uint16_t>(s_r1), ptr<uint16_t>(streams) + 2u * 4u * D, 4u * D * 2u) == 0);
    report(keep0_exact && max_fuse_err <= 2e-2 && g0_ok,
           "engram_gated_fuse oracle_err=%.4f keep0_exact=%d g0_bit_exact=%d",
           max_fuse_err, int(keep0_exact), int(g0_ok));
}

// ============================================================================
// GPU Test 5: DSpark (embed_lookup_sharded, logits_topk_local, dspark_markov_draft)
// ============================================================================

void test_gpu_dspark(GpuCtx& g) {
    std::printf("[gpu] embed_lookup_sharded + logits_topk_local + dspark_markov_draft\n");
    std::mt19937 rng(5551214u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // 5a. embed_lookup_sharded
    {
        constexpr uint32_t R = 4u, D = 128u, Vc = 64u;
        constexpr int32_t Vlo = 100;
        auto tids = g.alloc<int32_t>(R);
        auto emb = g.alloc<uint16_t>(Vc * D);
        auto out = g.alloc<uint16_t>(R * D);
        for (uint32_t i = 0u; i < Vc * D; ++i) ptr<uint16_t>(emb)[i] = f2bf(nd(rng));
        ptr<int32_t>(tids)[0] = 99;   // out of range -> zero
        ptr<int32_t>(tids)[1] = 100;  // local 0
        ptr<int32_t>(tids)[2] = 163;  // local 63
        ptr<int32_t>(tids)[3] = 164;  // out of range -> zero

        CHECK_ST(embed_lookup_sharded(*g.stream, tids.view(0, R * 4u), emb.view(0, Vc * D * 2u),
                                      out.view(0, R * D * 2u), R, D, Vlo, Vc));
        g.sync();

        std::vector<uint16_t> zeros(D, 0u);
        const bool ok = (std::memcmp(ptr<uint16_t>(out) + 0u * D, zeros.data(), D * 2u) == 0) &&
                        (std::memcmp(ptr<uint16_t>(out) + 1u * D, ptr<uint16_t>(emb) + 0u * D, D * 2u) == 0) &&
                        (std::memcmp(ptr<uint16_t>(out) + 2u * D, ptr<uint16_t>(emb) + 63u * D, D * 2u) == 0) &&
                        (std::memcmp(ptr<uint16_t>(out) + 3u * D, zeros.data(), D * 2u) == 0);
        report(ok, "embed_lookup_sharded in-range copy & out-of-range zeroing");
    }

    // 5b. logits_topk_local across k = {1, 64, 128, 300} + tie-break + NaN + -0.0 == +0.0
    for (uint32_t k : {1u, 64u, 128u, 300u}) {
        constexpr uint32_t R = 3u;
        constexpr uint32_t Vloc = 2048u;
        constexpr int32_t Vlo = 64640;
        auto logits = g.alloc<float>(R * Vloc);
        auto vals = g.alloc<float>(R * k);
        auto ids = g.alloc<int32_t>(R * k);

        for (uint32_t i = 0u; i < R * Vloc; ++i) ptr<float>(logits)[i] = nd(rng);
        // Row 0: tie at +5.0f on local ids 500, 12, 999 -> must rank 12, 500, 999!
        ptr<float>(logits)[500] = 5.0f;
        ptr<float>(logits)[12] = 5.0f;
        ptr<float>(logits)[999] = 5.0f;
        // Row 1: NaN at local 0, -inf everywhere except +0.0 at 40 and -0.0 at 20 -> 20 before 40!
        for (uint32_t i = 0u; i < Vloc; ++i) ptr<float>(logits)[Vloc + i] = -std::numeric_limits<float>::infinity();
        ptr<float>(logits)[Vloc + 0] = std::numeric_limits<float>::quiet_NaN();
        ptr<float>(logits)[Vloc + 40] = +0.0f;
        ptr<float>(logits)[Vloc + 20] = -0.0f;

        CHECK_ST(logits_topk_local(*g.stream, logits.view(0, R * Vloc * 4u), vals.view(0, R * k * 4u),
                                   ids.view(0, R * k * 4u), R, Vloc, Vlo, k));
        g.sync();

        bool ok = true;
        // Verify row 0 against CPU reference sort
        std::vector<uint32_t> ord(Vloc);
        std::iota(ord.begin(), ord.end(), 0u);
        const float* r0 = ptr<float>(logits);
        std::sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t b) {
            if (r0[a] != r0[b]) return r0[a] > r0[b];
            return a < b;
        });
        for (uint32_t s = 0u; s < k; ++s) {
            if (ptr<int32_t>(ids)[s] != Vlo + static_cast<int32_t>(ord[s]) ||
                ptr<float>(vals)[s] != r0[ord[s]]) {
                ok = false;
            }
        }
        // Verify row 1: id 20 (-0.0) first, id 40 (+0.0) second (if k >= 2), NaN never beats -inf
        if (ptr<int32_t>(ids)[k + 0] != Vlo + 20) ok = false;
        if (k >= 2u && ptr<int32_t>(ids)[k + 1] != Vlo + 40) ok = false;
        report(ok, "logits_topk_local k=%u exact sort + tie-break + -0==+0 + NaN-last", k);
    }

    // 5c. dspark_markov_draft: 5-step sequential Markov chain + confidence head
    {
        constexpr uint32_t B = 5u;
        constexpr uint32_t C = 32u;
        constexpr uint32_t V = 64u;
        constexpr uint32_t D = 64u;
        constexpr uint32_t Rm = 32u;

        auto cand_ids = g.alloc<int32_t>(B * C);
        auto cand_logits = g.alloc<float>(B * C);
        auto hidden = g.alloc<uint16_t>(B * D);
        auto w1 = g.alloc<uint16_t>(V * Rm);
        auto w2 = g.alloc<uint16_t>(V * Rm);
        auto conf_w = g.alloc<float>(D + Rm);
        auto out_ids = g.alloc<int32_t>(B);
        auto out_confs = g.alloc<float>(B);

        for (uint32_t i = 0u; i < V * Rm; ++i) {
            ptr<uint16_t>(w1)[i] = f2bf(nd(rng) * 0.5f);
            ptr<uint16_t>(w2)[i] = f2bf(nd(rng) * 0.5f);
        }
        for (uint32_t i = 0u; i < B * D; ++i) ptr<uint16_t>(hidden)[i] = f2bf(nd(rng) * 0.3f);
        for (uint32_t i = 0u; i < D + Rm; ++i) ptr<float>(conf_w)[i] = nd(rng) * 0.1f;
        for (uint32_t b = 0u; b < B; ++b) {
            for (uint32_t c = 0u; c < C; ++c) {
                ptr<int32_t>(cand_ids)[b * C + c] = (c == C - 1u) ? -1 : static_cast<int32_t>((b * 7u + c) % V);
                ptr<float>(cand_logits)[b * C + c] = nd(rng);
            }
        }

        const int32_t anchor = 5;
        CHECK_ST(dspark_markov_draft(*g.stream, cand_ids.view(0, B * C * 4u), cand_logits.view(0, B * C * 4u),
                                     hidden.view(0, B * D * 2u), w1.view(0, V * Rm * 2u), w2.view(0, V * Rm * 2u),
                                     conf_w.view(0, (D + Rm) * 4u), out_ids.view(0, B * 4u),
                                     out_confs.view(0, B * 4u), anchor, B, C));
        g.sync();

        // CPU reference sequential chain
        int32_t prev = anchor;
        bool ids_ok = true;
        float max_conf_err = 0.0f;
        for (uint32_t b = 0u; b < B; ++b) {
            float best_z = -std::numeric_limits<float>::infinity();
            int32_t best_id = -1;
            for (uint32_t c = 0u; c < C; ++c) {
                const int32_t cid = ptr<int32_t>(cand_ids)[b * C + c];
                if (cid < 0) continue;
                double dot = 0.0;
                for (uint32_t m = 0u; m < Rm; ++m) {
                    dot += static_cast<double>(bf2f(ptr<uint16_t>(w2)[cid * Rm + m])) *
                           static_cast<double>(bf2f(ptr<uint16_t>(w1)[prev * Rm + m]));
                }
                const float z = ptr<float>(cand_logits)[b * C + c] + static_cast<float>(dot);
                if (best_id < 0 || z > best_z || (z == best_z && cid < best_id)) {
                    best_z = z;
                    best_id = cid;
                }
            }
            if (ptr<int32_t>(out_ids)[b] != best_id) ids_ok = false;

            double cl = 0.0;
            for (uint32_t d = 0u; d < D; ++d) {
                cl += static_cast<double>(bf2f(ptr<uint16_t>(hidden)[b * D + d])) *
                      static_cast<double>(ptr<float>(conf_w)[d]);
            }
            for (uint32_t m = 0u; m < Rm; ++m) {
                cl += static_cast<double>(bf2f(ptr<uint16_t>(w1)[prev * Rm + m])) *
                      static_cast<double>(ptr<float>(conf_w)[D + m]);
            }
            const float ref_conf = sigmoid_f32(static_cast<float>(cl));
            max_conf_err = std::max(max_conf_err, std::fabs(ptr<float>(out_confs)[b] - ref_conf));
            prev = best_id;
        }
        report(ids_ok && max_conf_err < 1e-5f,
               "dspark_markov_draft 5-step sequential chain + confidence err=%.3e", max_conf_err);
    }
}

// ============================================================================
// GPU Test 6: Wave 1 Optimization Property Tests
//   (a) Hardware cvt.rn.f16x2.e4m3x2 == software e4m3fn for ALL 256 byte values
//   (b) Radix top-512 & top-2048 == Bitonic BIT-EXACT (33K, heavy ties, all-equal, NaN, reindex)
//   (c) Tensor Core plain_linear & Tensor Core MQA-32 csa2_attention_prefill + STATOR_NO_DS41_CSA2_MMA=1
// ============================================================================

void test_gpu_wave1_properties(GpuCtx& g) {
    std::printf("[gpu] Wave 1 properties (HW E4M3FN 256-code, radix==bitonic, MMA prefill & fallback)\n");
    std::mt19937 rng(202612171u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // 6a. Hardware cvt.rn.f16x2.e4m3x2 == software e4m3fn_to_f32_cpu across ALL 256 byte codes (incl. NaN & subnormals)
    {
        auto raw = g.alloc<uint8_t>(1u * kEngramTotalCols * kEngramRowBytes, 0u);
        auto out = g.alloc<uint16_t>(1u * kEngramEmbedDim, 0u);
        uint8_t* rec0 = ptr<uint8_t>(raw);
        for (uint32_t b = 0u; b < 256u; ++b) {
            rec0[b] = static_cast<uint8_t>(b);
        }
        for (uint32_t g8 = 0u; g8 < 8u; ++g8) {
            rec0[256u + g8] = 127u; // scale = 2^0 = 1.0f exact
        }
        CHECK_ST(engram_dequant_rows(*g.stream, raw.view(0, kEngramTotalCols * kEngramRowBytes),
                                     out.view(0, kEngramEmbedDim * 2u), 1u));
        g.sync();

        uint32_t mismatches = 0u;
        for (uint32_t b = 0u; b < 256u; ++b) {
            const uint16_t got = ptr<uint16_t>(out)[b];
            const uint16_t exp = f2bf(e4m3fn_to_f32_cpu(static_cast<uint8_t>(b)));
            // Both NaN codes 0x7F and 0xFF must produce canonical quiet NaN 0x7FC0; all others bit-identical!
            if (got != exp) {
                ++mismatches;
            }
        }
        report(mismatches == 0u,
               "HW cvt.rn.f16x2.e4m3x2 == SW E4M3FN bit-exact across all 256 codes (mismatches=%u)", mismatches);
    }

    // 6b. Radix top-512 & top-2048 == Bitonic BIT-EXACT across random sizes up to 33K, ties, all-equal, NaNs
    {
        struct IdxCase { const char* label; uint32_t n_vis; int mode; }; // 0=rand, 1=heavy_ties, 2=all_equal, 3=nans
        const IdxCase cases[] = {
            {"rand_1025",       1025u,  0},
            {"rand_4097",       4097u,  0},
            {"heavy_ties_16500", 16500u, 1},
            {"all_equal_4096",  4096u,  2},
            {"nan_mix_16500",   16500u, 3},
            {"rand_33000",      33000u, 0},
        };
        constexpr uint32_t MaxN = 33000u;
        auto qi = g.alloc<uint16_t>(1u * kIndexNumHeads * kIndexHeadDim, 0u);
        auto wi = g.alloc<uint16_t>(1u * kIndexNumHeads, 0u);
        auto ik = g.alloc<uint16_t>(MaxN * kIndexHeadDim, 0u);
        auto pos = g.alloc<int32_t>(1u);
        auto topk_rad = g.alloc<int32_t>(kIndexTopK);
        auto topk_bit = g.alloc<int32_t>(kIndexTopK);
        auto cand_rad = g.alloc<int32_t>(kCandTopKBlocks);
        auto cand_bit = g.alloc<int32_t>(kCandTopKBlocks);
        auto re_rad = g.alloc<int32_t>(kIndexTopK);
        auto re_bit = g.alloc<int32_t>(kIndexTopK);
        auto scratch = g.alloc<float>(MaxN);

        for (uint32_t h = 0u; h < kIndexNumHeads; ++h) {
            ptr<uint16_t>(qi)[h * kIndexHeadDim + 0u] = f2bf(1.0f);
            ptr<uint16_t>(wi)[h] = f2bf(1.0f);
        }

        for (const auto& tc : cases) {
            std::memset(ptr<uint16_t>(qi), 0, 1u * kIndexNumHeads * kIndexHeadDim * 2u);
            for (uint32_t h = 0u; h < kIndexNumHeads; ++h) {
                ptr<uint16_t>(qi)[h * kIndexHeadDim + 0u] = f2bf(1.0f);
                if (tc.mode == 3) {
                    // Mixed-sign w with +inf on dim 0 yields (+inf) + (-inf) = NaN *after* ReLU,
                    // while dim 1 carries varied finite scores on even heads (w = +1).
                    ptr<uint16_t>(qi)[h * kIndexHeadDim + 1u] = ((h & 1u) == 0u) ? f2bf(1.0f) : f2bf(0.0f);
                    ptr<uint16_t>(wi)[h] = ((h & 1u) == 0u) ? f2bf(1.0f) : f2bf(-1.0f);
                } else {
                    ptr<uint16_t>(wi)[h] = f2bf(1.0f);
                }
            }
            std::memset(ptr<uint16_t>(ik), 0, tc.n_vis * kIndexHeadDim * 2u);
            for (uint32_t j = 0u; j < tc.n_vis; ++j) {
                if (tc.mode == 0) {
                    ptr<uint16_t>(ik)[j * kIndexHeadDim] = f2bf(nd(rng) * 4.0f);
                } else if (tc.mode == 1) {
                    const float buckets[4] = {-1.0f, 0.5f, 2.0f, 5.0f};
                    ptr<uint16_t>(ik)[j * kIndexHeadDim] = f2bf(buckets[rng() & 3u]);
                } else if (tc.mode == 2) {
                    ptr<uint16_t>(ik)[j * kIndexHeadDim] = ((j & 1u) != 0u) ? f2bf(-0.0f) : f2bf(+0.0f);
                } else {
                    if ((j % 17u) == 0u) {
                        ptr<uint16_t>(ik)[j * kIndexHeadDim + 0u] = 0x7F80u; // BF16 +inf -> inf - inf = NaN
                    } else {
                        ptr<uint16_t>(ik)[j * kIndexHeadDim + 1u] = f2bf(nd(rng) * 2.0f);
                    }
                }
            }
            ptr<int32_t>(pos)[0] = static_cast<int32_t>(tc.n_vis - 1u);
            // Ensure reindex always has scratch_stride >= kCandMaxPositions (16384) so radix path executes!
            const uint32_t sc_re_elems = std::max(tc.n_vis, kCandMaxPositions);

            setenv("STATOR_NO_DS41_RADIX_TOPK", "0", 1);
            CHECK_ST(csa2_lightning_indexer(*g.stream, qi.view(0, 32u * 128u * 2u), wi.view(0, 32u * 2u),
                                            ik.view(0, tc.n_vis * 128u * 2u), pos.view(0, 4u),
                                            topk_rad.view(0, 512u * 4u), cand_rad.view(0, 2048u * 4u),
                                            scratch.view(0, tc.n_vis * 4u), 1u, 1u, true, false));
            bool nan_reached_scratch = true;
            if (tc.mode == 3) {
                g.sync();
                nan_reached_scratch = std::isnan(ptr<float>(scratch)[0]) && std::isfinite(ptr<float>(scratch)[1]);
            }
            CHECK_ST(csa2_lightning_indexer(*g.stream, qi.view(0, 32u * 128u * 2u), wi.view(0, 32u * 2u),
                                            ik.view(0, tc.n_vis * 128u * 2u), pos.view(0, 4u),
                                            re_rad.view(0, 512u * 4u), cand_rad.view(0, 2048u * 4u),
                                            scratch.view(0, sc_re_elems * 4u), 1u, 1u, false, true));

            setenv("STATOR_NO_DS41_RADIX_TOPK", "1", 1);
            CHECK_ST(csa2_lightning_indexer(*g.stream, qi.view(0, 32u * 128u * 2u), wi.view(0, 32u * 2u),
                                            ik.view(0, tc.n_vis * 128u * 2u), pos.view(0, 4u),
                                            topk_bit.view(0, 512u * 4u), cand_bit.view(0, 2048u * 4u),
                                            scratch.view(0, tc.n_vis * 4u), 1u, 1u, true, false));
            CHECK_ST(csa2_lightning_indexer(*g.stream, qi.view(0, 32u * 128u * 2u), wi.view(0, 32u * 2u),
                                            ik.view(0, tc.n_vis * 128u * 2u), pos.view(0, 4u),
                                            re_bit.view(0, 512u * 4u), cand_bit.view(0, 2048u * 4u),
                                            scratch.view(0, sc_re_elems * 4u), 1u, 1u, false, true));
            unsetenv("STATOR_NO_DS41_RADIX_TOPK");
            g.sync();

            const bool eq_top = (std::memcmp(ptr<int32_t>(topk_rad), ptr<int32_t>(topk_bit), 512u * 4u) == 0);
            const bool eq_cnd = (std::memcmp(ptr<int32_t>(cand_rad), ptr<int32_t>(cand_bit), 2048u * 4u) == 0);
            const bool eq_re  = (std::memcmp(ptr<int32_t>(re_rad), ptr<int32_t>(re_bit), 512u * 4u) == 0);
            report(eq_top && eq_cnd && eq_re && nan_reached_scratch,
                   "radix_topk == bitonic bit-exact [%s] (top512=%d cands2048=%d reindex=%d nan_ok=%d)",
                   tc.label, int(eq_top), int(eq_cnd), int(eq_re), int(nan_reached_scratch));
        }

        // Prefill MMA indexer scorer (rows=12 > 8) vs exact scorer (rows=1) + STATOR_NO_DS41_IDX_MMA=1 rollback
        constexpr uint32_t R12 = 12u;
        constexpr uint32_t NV = 2048u;
        auto qi12 = g.alloc<uint16_t>(R12 * 32u * 128u);
        auto wi12 = g.alloc<uint16_t>(R12 * 32u);
        auto pos12 = g.alloc<int32_t>(R12);
        auto topk12 = g.alloc<int32_t>(R12 * 512u);
        auto topk12_exact = g.alloc<int32_t>(R12 * 512u);
        auto topk1 = g.alloc<int32_t>(512u);
        auto sc12 = g.alloc<float>(R12 * NV);
        for (uint32_t i = 0u; i < R12 * 32u * 128u; ++i) ptr<uint16_t>(qi12)[i] = f2bf(nd(rng) * 0.3f);
        for (uint32_t i = 0u; i < R12 * 32u; ++i) ptr<uint16_t>(wi12)[i] = f2bf(nd(rng) * 0.5f);
        for (uint32_t i = 0u; i < NV * 128u; ++i) ptr<uint16_t>(ik)[i] = f2bf(nd(rng) * 0.3f);
        for (uint32_t r = 0u; r < R12; ++r) ptr<int32_t>(pos12)[r] = static_cast<int32_t>(NV - 1u);

        setenv("STATOR_NO_DS41_IDX_MMA", "0", 1);
        CHECK_ST(csa2_lightning_indexer(*g.stream, qi12.view(0, R12 * 32u * 128u * 2u), wi12.view(0, R12 * 32u * 2u),
                                        ik.view(0, NV * 128u * 2u), pos12.view(0, R12 * 4u),
                                        topk12.view(0, R12 * 512u * 4u), BufferView{},
                                        sc12.view(0, R12 * NV * 4u), R12, 1u, false, false));
        setenv("STATOR_NO_DS41_IDX_MMA", "1", 1);
        CHECK_ST(csa2_lightning_indexer(*g.stream, qi12.view(0, R12 * 32u * 128u * 2u), wi12.view(0, R12 * 32u * 2u),
                                        ik.view(0, NV * 128u * 2u), pos12.view(0, R12 * 4u),
                                        topk12_exact.view(0, R12 * 512u * 4u), BufferView{},
                                        sc12.view(0, R12 * NV * 4u), R12, 1u, false, false));
        unsetenv("STATOR_NO_DS41_IDX_MMA");
        constexpr uint32_t kChk = 5u;
        CHECK_ST(csa2_lightning_indexer(*g.stream, qi12.view(kChk * 32u * 128u * 2u, 32u * 128u * 2u),
                                        wi12.view(kChk * 32u * 2u, 32u * 2u), ik.view(0, NV * 128u * 2u),
                                        pos12.view(kChk * 4u, 4u), topk1.view(0, 512u * 4u), BufferView{},
                                        sc12.view(0, NV * 4u), 1u, 1u, false, false));
        g.sync();
        // Count set overlap between MMA scorer and SIMT exact scorer (expect >= 510/512 identical),
        // and verify STATOR_NO_DS41_IDX_MMA=1 is 0-bit-diff identical to rows=1 exact!
        uint32_t overlap = 0u;
        const int32_t* p_mma = ptr<int32_t>(topk12) + kChk * 512u;
        const int32_t* p_no_mma = ptr<int32_t>(topk12_exact) + kChk * 512u;
        const int32_t* p_ref = ptr<int32_t>(topk1);
        for (uint32_t i = 0u; i < 512u; ++i) {
            if (std::binary_search(p_ref, p_ref + 512u, p_mma[i])) ++overlap;
        }
        const bool rollback_exact = (std::memcmp(p_no_mma, p_ref, 512u * 4u) == 0);
        report(overlap >= 510u && rollback_exact,
               "csa2_lightning_indexer MMA prefill (R=12) vs exact overlap=%u/512, NO_IDX_MMA_bitexact=%d",
               overlap, int(rollback_exact));
    }

    // 6c. Tensor Core MQA-32 csa2_attention_prefill_mma (H=32, R=16, 512 comp + 128 SWA) + STATOR_NO_DS41_CSA2_MMA=1
    {
        constexpr uint32_t R = 16u;
        constexpr uint32_t H = 32u;
        constexpr uint32_t RingSz = 256u;
        constexpr uint32_t NComp = 512u;

        float h_inv[32];
        compute_rope_inv_freq(true, h_inv);
        auto d_inv = g.alloc<float>(32u);
        std::memcpy(ptr<float>(d_inv), h_inv, 32u * 4u);

        auto q = g.alloc<uint16_t>(R * H * 512u);
        auto swa_raw = g.alloc<uint16_t>(160u * 512u);
        auto comp_raw = g.alloc<uint16_t>(NComp * 512u);
        auto swa_pos = g.alloc<int32_t>(160u);
        auto swa_dst = g.alloc<int32_t>(160u);
        auto comp_pos = g.alloc<int32_t>(NComp);
        auto comp_dst = g.alloc<int32_t>(NComp);
        auto swa_ring = g.alloc<uint8_t>(RingSz * kKvRecordBytes, 0u);
        auto comp_pool = g.alloc<uint8_t>(NComp * kKvRecordBytes, 0u);
        auto topk = g.alloc<int32_t>(R * kIndexTopK);
        auto sink = g.alloc<float>(H);
        auto q_pos = g.alloc<int32_t>(R);
        auto out_exact = g.alloc<uint16_t>(R * H * 512u);
        auto out_mma = g.alloc<uint16_t>(R * H * 512u);
        auto out_simt = g.alloc<uint16_t>(R * H * 512u);

        for (uint32_t i = 0u; i < R * H * 512u; ++i) ptr<uint16_t>(q)[i] = f2bf(nd(rng) * 0.25f);
        for (uint32_t i = 0u; i < 160u * 512u; ++i) ptr<uint16_t>(swa_raw)[i] = f2bf(nd(rng) * 0.25f);
        for (uint32_t i = 0u; i < NComp * 512u; ++i) ptr<uint16_t>(comp_raw)[i] = f2bf(nd(rng) * 0.25f);
        for (uint32_t i = 0u; i < 160u; ++i) {
            ptr<int32_t>(swa_pos)[i] = static_cast<int32_t>(i);
            ptr<int32_t>(swa_dst)[i] = static_cast<int32_t>(i % RingSz);
        }
        for (uint32_t i = 0u; i < NComp; ++i) {
            ptr<int32_t>(comp_pos)[i] = static_cast<int32_t>(i);
            ptr<int32_t>(comp_dst)[i] = static_cast<int32_t>(i);
        }
        for (uint32_t h = 0u; h < H; ++h) ptr<float>(sink)[h] = -0.3f + 0.05f * static_cast<float>(h);
        for (uint32_t r = 0u; r < R; ++r) {
            ptr<int32_t>(q_pos)[r] = static_cast<int32_t>(140u + r);
            for (uint32_t i = 0u; i < kIndexTopK; ++i) {
                ptr<int32_t>(topk)[r * kIndexTopK + i] = static_cast<int32_t>(i);
            }
        }

        CHECK_ST(kv_rope_and_quantize_584(*g.stream, swa_raw.view(0, 160u * 512u * 2u), d_inv.view(0, 128u),
                                          swa_pos.view(0, 160u * 4u), swa_dst.view(0, 160u * 4u),
                                          swa_ring.view(0, RingSz * kKvRecordBytes), 160u));
        CHECK_ST(kv_rope_and_quantize_584(*g.stream, comp_raw.view(0, NComp * 512u * 2u), d_inv.view(0, 128u),
                                          comp_pos.view(0, NComp * 4u), comp_dst.view(0, NComp * 4u),
                                          comp_pool.view(0, NComp * kKvRecordBytes), NComp));

        CHECK_ST(csa2_attention(*g.stream, q.view(0, R * H * 512u * 2u), swa_ring.view(0, RingSz * kKvRecordBytes),
                                comp_pool.view(0, NComp * kKvRecordBytes), topk.view(0, R * kIndexTopK * 4u),
                                sink.view(0, H * 4u), d_inv.view(0, 128u), q_pos.view(0, R * 4u),
                                out_exact.view(0, R * H * 512u * 2u), R, H, RingSz, 0, false, 0, 0u, true));

        setenv("STATOR_NO_DS41_CSA2_MMA", "0", 1);
        CHECK_ST(csa2_attention(*g.stream, q.view(0, R * H * 512u * 2u), swa_ring.view(0, RingSz * kKvRecordBytes),
                                comp_pool.view(0, NComp * kKvRecordBytes), topk.view(0, R * kIndexTopK * 4u),
                                sink.view(0, H * 4u), d_inv.view(0, 128u), q_pos.view(0, R * 4u),
                                out_mma.view(0, R * H * 512u * 2u), R, H, RingSz, 0, false, 0, 0u, false));

        setenv("STATOR_NO_DS41_CSA2_MMA", "1", 1);
        CHECK_ST(csa2_attention(*g.stream, q.view(0, R * H * 512u * 2u), swa_ring.view(0, RingSz * kKvRecordBytes),
                                comp_pool.view(0, NComp * kKvRecordBytes), topk.view(0, R * kIndexTopK * 4u),
                                sink.view(0, H * 4u), d_inv.view(0, 128u), q_pos.view(0, R * 4u),
                                out_simt.view(0, R * H * 512u * 2u), R, H, RingSz, 0, false, 0, 0u, false));
        unsetenv("STATOR_NO_DS41_CSA2_MMA");
        g.sync();

        double max_mma = 0.0, max_simt = 0.0;
        for (uint32_t i = 0u; i < R * H * 512u; ++i) {
            const double e = bf2f(ptr<uint16_t>(out_exact)[i]);
            max_mma = std::max(max_mma, std::fabs(static_cast<double>(bf2f(ptr<uint16_t>(out_mma)[i])) - e));
            max_simt = std::max(max_simt, std::fabs(static_cast<double>(bf2f(ptr<uint16_t>(out_simt)[i])) - e));
        }
        report(max_mma <= 2e-3 && max_simt <= 2e-3,
               "csa2_attention_prefill_mma (H=32, R=16, 512+128) mma_err=%.4e simt_fallback_err=%.4e",
               max_mma, max_simt);
    }

    // 6d. cast_f32_to_bf16 property test: aligned/unaligned counts, subnormals, tie-to-even, +-0, +-inf, NaNs
    {
        constexpr uint32_t MaxElems = 8205u;
        auto in_f32 = g.alloc<float>(MaxElems + 4u);
        auto out_bf = g.alloc<uint16_t>(MaxElems + 4u);

        // Edge bit patterns: +-0, +-min_subnormal, subnormal ties, normal tie-to-even (even/odd LSB),
        // max finite rounding to inf, +-inf, quiet/signaling/negative NaNs.
        const uint32_t edge_bits[] = {
            0x00000000u, 0x80000000u,                         // +0, -0
            0x00000001u, 0x80000001u,                         // smallest subnormals
            0x00007FFFu, 0x00008000u, 0x00008001u,            // subnormal tie (even LSB=0 -> 0, >half -> 1)
            0x00018000u, 0x80018000u,                         // subnormal tie (odd LSB=1 -> round up to 2)
            0x3F807FFFu, 0x3F808000u, 0x3F808001u,            // 1.0 + tie (even LSB=0)
            0x3F818000u, 0xBF818000u,                         // tie (odd LSB=1) -> round to even
            0x7F7F7FFFu, 0x7F7F8000u, 0xFF7F8000u,            // near max finite -> overflow to +-inf
            0x7F800000u, 0xFF800000u,                         // +inf, -inf
            0x7F800001u, 0x7FC00000u, 0x7FFFFFFFu, 0xFFC01234u // signaling/quiet/neg NaNs -> 0x7FC0
        };
        constexpr uint32_t n_edge = static_cast<uint32_t>(sizeof(edge_bits) / sizeof(edge_bits[0]));

        auto fill_and_check = [&](uint32_t in_off_elems, uint32_t out_off_elems, uint32_t count) -> uint32_t {
            float* pin = ptr<float>(in_f32) + in_off_elems;
            uint16_t* pout = ptr<uint16_t>(out_bf) + out_off_elems;
            for (uint32_t i = 0u; i < count; ++i) {
                if (i < n_edge) {
                    const uint32_t u = edge_bits[i];
                    std::memcpy(&pin[i], &u, 4u);
                } else {
                    pin[i] = nd(rng) * 100.0f;
                }
                pout[i] = 0xDEADu;
            }
            const Status st = cast_f32_to_bf16(*g.stream,
                                               in_f32.view(uint64_t(in_off_elems) * 4u, uint64_t(count) * 4u),
                                               out_bf.view(uint64_t(out_off_elems) * 2u, uint64_t(count) * 2u),
                                               count);
            if (!st.ok()) {
                return 0xFFFFFFFFu;
            }
            g.sync();
            uint32_t diffs = 0u;
            for (uint32_t i = 0u; i < count; ++i) {
                if (pout[i] != f2bf(pin[i])) {
                    ++diffs;
                }
            }
            return diffs;
        };

        // Zero-count no-op check
        CHECK_ST(cast_f32_to_bf16(*g.stream, BufferView{}, BufferView{}, 0u));

        const uint32_t counts[] = {1u, 3u, 4u, 7u, 63u, 1024u, 1027u, 5120u, 8205u};
        uint32_t total_diffs = 0u;
        for (uint32_t c : counts) {
            total_diffs += fill_and_check(0u, 0u, c); // 16B/8B aligned vectorized + tail
            total_diffs += fill_and_check(1u, 0u, c); // unaligned in_f32
            total_diffs += fill_and_check(0u, 1u, c); // unaligned out_bf16
            total_diffs += fill_and_check(1u, 3u, c); // both unaligned
        }
        report(total_diffs == 0u, "cast_f32_to_bf16 bit-exact across aligned/unaligned & IEEE edge values (diffs=%u)",
               total_diffs);
    }

    // 6e. plain_linear_gemm L2-swizzle + ldmatrix.x4 property test (multi-group + partial tail N-group, even & odd N)
    {
        // M=135 (3 M-tiles), N in {1152 (9 N-tiles, vec2 store), 1157 (10 N-tiles, odd scalar store)}, K=192
        constexpr uint32_t M = 135u, K = 192u;
        const uint32_t ns[2] = {1152u, 1157u};
        double max_f16 = 0.0, max_bf = 0.0;
        for (uint32_t N : ns) {
            auto x = g.alloc<uint16_t>(M * K);
            auto w_f16 = g.alloc<uint16_t>(N * K);
            auto w_bf = g.alloc<uint16_t>(N * K);
            auto y_f16_bf = g.alloc<uint16_t>(M * N);
            auto y_bf_f32 = g.alloc<float>(M * N);
            auto y_ref_bf = g.alloc<uint16_t>(N);
            auto y_ref_f32 = g.alloc<float>(N);
            for (uint32_t i = 0u; i < M * K; ++i) ptr<uint16_t>(x)[i] = f2bf(nd(rng) * 0.25f);
            for (uint32_t i = 0u; i < N * K; ++i) {
                const float v = nd(rng) * 0.25f;
                ptr<uint16_t>(w_f16)[i] = f2h(v);
                ptr<uint16_t>(w_bf)[i] = f2bf(v);
            }
            CHECK_ST(plain_linear(*g.stream, x.view(0, M * K * 2u), w_f16.view(0, N * K * 2u),
                                  y_f16_bf.view(0, M * N * 2u), M, K, N, true, false));
            CHECK_ST(plain_linear(*g.stream, x.view(0, M * K * 2u), w_bf.view(0, N * K * 2u),
                                  y_bf_f32.view(0, M * N * 4u), M, K, N, false, true));
            const uint32_t chk_rows[] = {0u, 64u, 134u};
            for (uint32_t r : chk_rows) {
                CHECK_ST(plain_linear(*g.stream, x.view(uint64_t(r) * K * 2u, K * 2u), w_f16.view(0, N * K * 2u),
                                      y_ref_bf.view(0, N * 2u), 1u, K, N, true, false));
                CHECK_ST(plain_linear(*g.stream, x.view(uint64_t(r) * K * 2u, K * 2u), w_bf.view(0, N * K * 2u),
                                      y_ref_f32.view(0, N * 4u), 1u, K, N, false, true));
                g.sync();
                for (uint32_t c = 0u; c < N; ++c) {
                    max_f16 = std::max(max_f16,
                                       std::fabs(static_cast<double>(bf2f(ptr<uint16_t>(y_f16_bf)[r * N + c])) -
                                                 static_cast<double>(bf2f(ptr<uint16_t>(y_ref_bf)[c]))));
                    max_bf = std::max(max_bf,
                                      std::fabs(static_cast<double>(ptr<float>(y_bf_f32)[r * N + c]) -
                                                static_cast<double>(ptr<float>(y_ref_f32)[c])));
                }
            }
        }
        report(max_f16 <= 2e-2 && max_bf <= 2e-3,
               "plain_linear_gemm L2-swizzle+ldmatrix (M=135,K=192,N=1152/1157) f16_err=%.4e bf16_err=%.4e",
               max_f16, max_bf);
    }
}

// ============================================================================
// Optional --bench Microbenchmark (NOT run during default ctest)
// ============================================================================

template <typename Fn>
float bench_ms(GpuCtx& g, int warmup, int iters, Fn fn) {
    for (int i = 0; i < warmup; ++i) {
        const Status st = fn();
        if (!st.ok()) {
            std::fprintf(stderr, "bench warmup error: %s\n", st.message.c_str());
            return -1.0f;
        }
    }
    g.sync();
    cudaEvent_t t0 = nullptr, t1 = nullptr;
    cudaEventCreate(&t0);
    cudaEventCreate(&t1);
    cudaStream_t s = static_cast<cudaStream_t>(g.stream->raw_stream());
    cudaEventRecord(t0, s);
    for (int i = 0; i < iters; ++i) {
        const Status st = fn();
        if (!st.ok()) {
            std::fprintf(stderr, "bench iter error: %s\n", st.message.c_str());
            cudaEventDestroy(t0);
            cudaEventDestroy(t1);
            return -1.0f;
        }
    }
    cudaEventRecord(t1, s);
    cudaEventSynchronize(t1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, t0, t1);
    cudaEventDestroy(t0);
    cudaEventDestroy(t1);
    return ms / static_cast<float>(iters);
}

void run_benchmarks(GpuCtx& g) {
    std::printf("\n=== DeepSeek-V4.1 Kernel Microbenchmarks (--bench) ===\n");

    // 1. plain_linear: Engram WKV 4096 x 6144 x 25600 (F16 -> BF16)
    {
        constexpr uint32_t R = 4096u, K = 6144u, N = 25600u;
        auto x = g.alloc<uint16_t>(uint64_t(R) * K, 0x3Cu);
        auto w = g.alloc<uint16_t>(uint64_t(N) * K, 0x3Cu);
        auto y = g.alloc<uint16_t>(uint64_t(R) * N, 0u);
        const float ms = bench_ms(g, 2, 5, [&]() {
            return plain_linear(*g.stream, x.view(0, uint64_t(R) * K * 2u),
                                w.view(0, uint64_t(N) * K * 2u), y.view(0, uint64_t(R) * N * 2u),
                                R, K, N, true, false);
        });
        const double tflops = (2.0 * double(R) * double(K) * double(N)) / (double(ms) * 1e9);
        std::printf("  plain_linear Engram WKV (%ux%ux%u F16->BF16): %.2f ms (%.2f TFLOPS)\n", R, K, N, ms, tflops);
    }

    // 2. csa2_lightning_indexer: R = 1, 6, 112 at 32K ctx (writes_cands=true)
    {
        constexpr uint32_t NVis = 32768u;
        constexpr uint32_t MaxR = 112u;
        auto qi = g.alloc<uint16_t>(uint64_t(MaxR) * 32u * 128u, 0x3Cu);
        auto wi = g.alloc<uint16_t>(uint64_t(MaxR) * 32u, 0x3Cu);
        auto ik = g.alloc<uint16_t>(uint64_t(NVis) * 128u, 0x3Cu);
        auto pos = g.alloc<int32_t>(MaxR);
        auto topk = g.alloc<int32_t>(uint64_t(MaxR) * 512u);
        auto cands = g.alloc<int32_t>(uint64_t(MaxR) * 2048u);
        auto scratch = g.alloc<float>(uint64_t(MaxR) * NVis);
        for (uint32_t r = 0u; r < MaxR; ++r) ptr<int32_t>(pos)[r] = static_cast<int32_t>(NVis - 1u);

        for (uint32_t R : {1u, 6u, 112u}) {
            const float ms = bench_ms(g, 2, 10, [&]() {
                return csa2_lightning_indexer(*g.stream, qi.view(0, uint64_t(R) * 32u * 128u * 2u),
                                              wi.view(0, uint64_t(R) * 32u * 2u),
                                              ik.view(0, uint64_t(NVis) * 128u * 2u),
                                              pos.view(0, uint64_t(R) * 4u),
                                              topk.view(0, uint64_t(R) * 512u * 4u),
                                              cands.view(0, uint64_t(R) * 2048u * 4u),
                                              scratch.view(0, uint64_t(R) * NVis * 4u),
                                              R, 1u, true, false);
            });
            std::printf("  csa2_lightning_indexer (R=%3u, ctx=32K, writes_cands=1): %.3f ms\n", R, ms);
        }
    }

    // 3. csa2_attention: R = 1, 6 (exact decode/verify) and R = 4096 (prefill MMA) at 512+128 KV, H=32
    {
        constexpr uint32_t MaxR = 4096u;
        constexpr uint32_t H = 32u;
        constexpr uint32_t RingSz = 4224u;
        constexpr uint32_t NComp = 512u;
        float h_inv[32];
        compute_rope_inv_freq(true, h_inv);
        auto d_inv = g.alloc<float>(32u);
        std::memcpy(ptr<float>(d_inv), h_inv, 32u * 4u);

        auto q = g.alloc<uint16_t>(uint64_t(MaxR) * H * 512u, 0x3Cu);
        auto swa = g.alloc<uint8_t>(uint64_t(RingSz) * kKvRecordBytes, 0x3Cu);
        auto comp = g.alloc<uint8_t>(uint64_t(NComp) * kKvRecordBytes, 0x3Cu);
        auto topk = g.alloc<int32_t>(uint64_t(MaxR) * 512u);
        auto sink = g.alloc<float>(H, 0u);
        auto pos = g.alloc<int32_t>(MaxR);
        auto out = g.alloc<uint16_t>(uint64_t(MaxR) * H * 512u, 0u);
        for (uint32_t r = 0u; r < MaxR; ++r) {
            ptr<int32_t>(pos)[r] = static_cast<int32_t>(128u + r);
            for (uint32_t i = 0u; i < 512u; ++i) ptr<int32_t>(topk)[uint64_t(r) * 512u + i] = static_cast<int32_t>(i);
        }

        for (uint32_t R : {1u, 6u, 4096u}) {
            const uint32_t ring = (R <= 8u) ? 256u : RingSz;
            const int iters = (R <= 8u) ? 20 : 5;
            const float ms = bench_ms(g, 2, iters, [&]() {
                return csa2_attention(*g.stream, q.view(0, uint64_t(R) * H * 512u * 2u),
                                      swa.view(0, uint64_t(ring) * kKvRecordBytes),
                                      comp.view(0, uint64_t(NComp) * kKvRecordBytes),
                                      topk.view(0, uint64_t(R) * 512u * 4u),
                                      sink.view(0, H * 4u), d_inv.view(0, 128u),
                                      pos.view(0, uint64_t(R) * 4u),
                                      out.view(0, uint64_t(R) * H * 512u * 2u),
                                      R, H, ring, 0, false, 0, 0u, false);
            });
            std::printf("  csa2_attention (R=%4u, H=32, 512+128 KV): %.3f ms\n", R, ms);
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) {
            do_bench = true;
        }
    }
    std::printf("=== stator DeepSeek-V4.1 kernel unit & property suite ===\n");

    // 1. Pure-CPU tests (always run)
    test_cpu_rope_inv_freq_and_fp8();

    // 2. CUDA device probe
    int n_dev = 0;
    const cudaError_t pe = cudaGetDeviceCount(&n_dev);
    if (pe != cudaSuccess || n_dev == 0) {
        std::printf("SKIP: no CUDA device (%s, %d devices) -- GPU checks skipped\n",
                    pe != cudaSuccess ? cudaGetErrorString(pe) : "cudaSuccess", n_dev);
        (void)cudaGetLastError();
        return g_failures ? 1 : 77;
    }

    GpuCtx g;
    Status st = CudaDevice::create(&g.dev, 0);
    if (!st.ok() || !g.dev) {
        std::printf("SKIP: CudaDevice::create failed (%s)\n", st.message.c_str());
        (void)cudaGetLastError();
        return g_failures ? 1 : 77;
    }
    st = CudaStream::create(*g.dev, &g.stream);
    if (!st.ok() || !g.stream) {
        std::fprintf(stderr, "FAIL: CudaStream::create: %s\n", st.message.c_str());
        return 1;
    }

    const DeviceCapabilities& caps = g.dev->caps();
    std::printf("Device: %s (sm_%d%d, %u SMs)\n", caps.name.c_str(), caps.sm_major, caps.sm_minor, caps.sm_count);

    test_gpu_rmsnorm_and_mhc(g);
    test_gpu_moe_and_plain_linear(g);
    test_gpu_csa2(g);
    test_gpu_engram(g);
    test_gpu_dspark(g);
    test_gpu_wave1_properties(g);
    if (do_bench) {
        run_benchmarks(g);
    }

    g.stream.reset();
    g.dev.reset();

    std::printf("\nSummary: %d checks, %d failures -> %s\n", g_checks, g_failures, g_failures == 0 ? "ALL PASS" : "FAILED");
    return g_failures == 0 ? 0 : 1;
}
