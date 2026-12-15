// tests/property/prop_nvfp4_dense_mma.cu — randomized property suite (+ optional `--bench`) for the Qwen4 v0.23.0
// W4A4_DENSE kernels: qw4_nvfp4_dense_quant_v23 (1-pass T-term NVFP4 activation quantizer) and
// qw4_nvfp4_dense_mma_v23 (sm_121a mma.sync mxf4nvf4 block_scale m16n8k64 GEMM + fused HcMode epilogues).
//
// NOTE: the file name matches the `_mma` fast-math rule (CudaBlackwell.cmake => --use_fast_math). The only device
// code here is the reference GEMM, which forms exact FP32 products and accumulates them in DOUBLE (__fma_rn), so it is
// independent of the fast-math flags.
//
// Properties (deterministic SplitMix64 seed; `--seed <u64>` / STATOR_PROP_SEED reproduce):
//   1. Live env flags: nvfp4_dense_v23_enabled() (STATOR_NO_V23_W4A4_DENSE: unset / "0" / "" / "00" => on, "1" /
//      "true" / "yes" => off) and nvfp4_dense_v23_terms() (STATOR_V23_W4A4_TERMS exactly "1" / "2", else 2) re-read
//      on every call; the dispatcher honours both live (disabled => false + OK, nothing written, no launch).
//   2. cudaFuncGetAttributes over all 28 instantiated qw4_nvfp4_dense_* kernels: numRegs <= 128, localSizeBytes == 0.
//   3. Quantizer (read back from the workspace): s_row is 0 (zero row) or a power of 2 with rmax / s_row in
//      (512, 1024]; every UE4M3 block code is 0 or normal (8..126); |x - x_hat| <= s_row * s_{T-1} per element
//      (residual bound of the last term); padded rows rows .. rows_padded - 1 are exact zeros (q, scales, s_row).
//   4. GEMM vs the EXACT W4A4 math (x_hat from the workspace x dequant(W), double accumulation):
//      |y - ref| <= 2^-8 |ref| + 2^-14 sum_k |x_hat w| s_tensor on every element (BF16 output rounding + FP32
//      accumulation-order slack; any fragment / scale / swizzle mapping bug is O(|ref|)).
//   5. Accuracy vs the FP32 activation reference (bf16(x) x dequant(W)): TERMS = 2 strictly beats TERMS = 1 on every
//      shape, rel-Frobenius / cosine bounds for both.
//   6. All 5 HcModes on the same quantized activations (prequantized_x): HcKeepY y bitwise == Plain y and hc_x
//      bitwise == host HcWrite(hc0, Plain y, inj); HcDropY never touches y and writes the same hc_x; MixNormed /
//      MixFromRs within <= 2 BF16 ULP of the host hc_mix sequence on Plain y (sign-structured normed: no cancellation),
//      INCLUDING the |u| ~ 87..89 tail where sigmoid(u) is FP32-subnormal (ftz regression: must be covered, <= 2 ULP).
//   7. Shapes: M in {1, 16, 65, 512, 1025} x (N, K) in {2048x2048, 256x8192, 4096x2048, 512x2048}, both TERMS.
//   8. Edges: x_stride padding invariance, s_tensor pointer vs tensor_scale, non-finite row => NaN row only,
//      row-prefix invariance across tile configs (rows 1 / 16 vs 1025), declines (nothing written, no launch).
//      Tiles: STATOR_V23_W4A4_TILE = 0 / 1 / 2 (BM 128 / 64 / 32) is honoured and all 5 modes x both TERMS are
//      BITWISE identical across the three tile configs (M = 257: tail tiles); env parse + A-scale slot permutation.
//   9. `--bench` (never in the 0-arg ctest run): W4A4 T = 1 / 2 (auto tile + a forced BM 128 / 64 / 32 GEMM sweep) vs
//      fp8row_gemm_fused_v22 on [4096, 4096, 2048] and [4096, 256, 8192] (CUDA events, warmup + timed reps): ms,
//      TFLOPS, effective GB/s, speedup.
//
// Exit code: 0 = all pass, 1 = failure, 77 = no CUDA device (CPU-only env checks still run first), 2 = usage.

#include "models/qwen4/kernels/qw4_fp8row_dispatch.hpp"
#include "models/qwen4/kernels/qw4_nvfp4_dense_dispatch.hpp"
#include "models/qwen4/qwen4_weights.hpp"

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

using stator::BufferView;
using stator::CudaBuffer;
using stator::CudaDevice;
using stator::CudaStream;
using stator::Status;

namespace nd  = stator::qwen4::nvfp4dense;
namespace f8r = stator::qwen4::fp8row;

namespace {

constexpr uint64_t kDefaultSeed = 0x23F4D3A4E5EED023ULL;
constexpr uint8_t  kSentinel    = 0xA5u;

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
    char    buf[512];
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
    std::printf("\n=== prop_nvfp4_dense_mma: %d checks, %d failures (seed 0x%016" PRIx64 ") ===\n", g_checks,
                g_failures, g_seed);
}

// =================================================================================================================
// SplitMix64 (raw bits only: reproducible across standard libraries)
// =================================================================================================================
struct SplitMix64 {
    uint64_t s = 0;
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z          = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z          = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    uint32_t u32() { return uint32_t(next() >> 32); }
    uint32_t below(uint32_t n) { return uint32_t((uint64_t(u32()) * n) >> 32); } // n > 0
    double   unit() { return double(next() >> 11) * (1.0 / 9007199254740992.0); } // [0, 1)
};

SplitMix64 g_rng;

float uni(float lo, float hi) {
    return lo + (hi - lo) * float(g_rng.unit());
}

// =================================================================================================================
// Host numerics
// =================================================================================================================
uint32_t fbits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return u;
}

float bitsf(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

// IEEE RNE FP32 -> BF16 (NaN quietened), identical to qw4_f2bf.
uint16_t f2bf(float f) {
    uint32_t u = fbits(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return uint16_t((u >> 16) | 0x0040u);
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

float bf2f(uint16_t h) {
    return bitsf(uint32_t(h) << 16);
}

float rA(float f) {
    return bf2f(f2bf(f));
}

bool bf_isnan(uint16_t h) {
    return (h & 0x7F80u) == 0x7F80u && (h & 0x007Fu) != 0u;
}

// Independent E4M3 (OCP FP8, bias 7, no inf, S.1111.111 = NaN) reference; == UE4M3 for codes 0..126.
float e4m3_ref(uint32_t c) {
    const uint32_t e   = (c >> 3) & 15u;
    const uint32_t m   = c & 7u;
    const bool     neg = (c & 0x80u) != 0u;
    if (e == 15u && m == 7u) {
        return std::nanf("");
    }
    const double mag = (e == 0u) ? std::ldexp(double(m), -9) : std::ldexp(1.0 + double(m) / 8.0, int(e) - 7);
    return neg ? -float(mag) : float(mag);
}

// E2M1 (bit 3 = sign): {0, 0.5, 1, 1.5, 2, 3, 4, 6}.
float e2m1_ref(uint32_t c) {
    static constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float            m       = kMag[c & 7u];
    return (c & 8u) != 0u ? -m : m;
}

// BF16 ULP distance (both NaN 0, one NaN / mismatched Inf 0xFFFF, +-0 equal), as in P22.
uint32_t bf16_ulp(uint16_t a, uint16_t b) {
    const bool na = bf_isnan(a);
    const bool nb = bf_isnan(b);
    if (na && nb) {
        return 0u;
    }
    if (na || nb) {
        return 0xFFFFu;
    }
    if ((a & 0x7FFFu) == 0x7F80u || (b & 0x7FFFu) == 0x7F80u) {
        return a == b ? 0u : 0xFFFFu;
    }
    if ((a & 0x7FFFu) == 0u && (b & 0x7FFFu) == 0u) {
        return 0u;
    }
    const auto rank = [](uint16_t u) -> int32_t {
        return (u & 0x8000u) != 0u ? -int32_t(u & 0x7FFFu) : int32_t(u & 0x7FFFu);
    };
    return uint32_t(std::abs(rank(a) - rank(b)));
}

// HcWrite element: X <- f2bf(X + rA(y * inj)) (IEEE RN on the host == the device mul.rn / add.rn sequence).
uint16_t host_hc_write(uint16_t x_bits, float y, float inj) {
    const float prod = y * inj;
    const float t    = rA(prod);
    const float sum  = bf2f(x_bits) + t;
    return f2bf(sum);
}

class EnvSave {
public:
    explicit EnvSave(const char* n) : name_(n) {
        const char* v = std::getenv(n);
        had_          = v != nullptr;
        if (had_) {
            val_ = v;
        }
    }
    ~EnvSave() {
        if (had_) {
            setenv(name_.c_str(), val_.c_str(), 1);
        } else {
            unsetenv(name_.c_str());
        }
    }
    EnvSave(const EnvSave&)            = delete;
    EnvSave& operator=(const EnvSave&) = delete;

private:
    std::string name_;
    std::string val_;
    bool        had_ = false;
};

void set_env(const char* name, const char* v) {
    if (v == nullptr) {
        unsetenv(name);
    } else {
        setenv(name, v, 1);
    }
}

// =================================================================================================================
// GPU harness (managed buffers; every frame is synchronised before the host touches a buffer)
// =================================================================================================================
struct Gpu {
    std::unique_ptr<CudaDevice> dev;
    std::unique_ptr<CudaStream> stream;
};

Gpu* g_gpu = nullptr;

[[noreturn]] void fatal(const char* what, const char* msg) {
    ++g_failures;
    std::fprintf(stderr, "FATAL: %s: %s (seed 0x%016" PRIx64 ") -- aborting (CUDA context errors are sticky)\n",
                 what, msg, g_seed);
    std::printf("  [FAIL] FATAL: %s: %s\n", what, msg);
    print_summary();
    std::fflush(stdout);
    std::exit(1);
}

struct Buf {
    CudaBuffer cb;
    uint8_t*   h() const { return static_cast<uint8_t*>(cb.host_ptr); }
    template <typename T>
    T* as() const {
        return static_cast<T*>(cb.host_ptr);
    }
    BufferView view() const { return cb.view(); }
    BufferView at(uint64_t off, uint64_t len) const { return cb.view(off, len); }
    uint64_t   bytes() const { return cb.size; }
};

Buf make_buf(uint64_t bytes) {
    Buf          b;
    const Status st = g_gpu->dev->alloc_managed(std::max<uint64_t>(bytes, 16), 256, &b.cb);
    if (!st.ok() || b.cb.host_ptr == nullptr) {
        fatal("alloc_managed", st.message.c_str());
    }
    std::memset(b.cb.host_ptr, 0, size_t(b.cb.size));
    return b;
}

Buf sentinel_buf(uint64_t bytes) {
    Buf b = make_buf(bytes);
    std::memset(b.h(), kSentinel, size_t(b.bytes()));
    return b;
}

template <typename T>
Buf buf_from(const std::vector<T>& v) {
    Buf b = make_buf(uint64_t(v.size()) * sizeof(T));
    std::memcpy(b.h(), v.data(), v.size() * sizeof(T));
    return b;
}

bool all_bytes(const Buf& b, uint8_t v) {
    const uint8_t* p = b.h();
    for (uint64_t i = 0; i < b.bytes(); ++i) {
        if (p[i] != v) {
            return false;
        }
    }
    return true;
}

template <typename F>
Status frame(F&& enc) {
    CudaStream&       s   = *g_gpu->stream;
    const Status      est = enc(s);
    const Status      sst = s.synchronize();
    const cudaError_t ce  = cudaGetLastError();
    if (ce != cudaSuccess) {
        fatal(cudaGetErrorName(ce), cudaGetErrorString(ce));
    }
    if (!sst.ok()) {
        fatal("CudaStream::synchronize", sst.message.c_str());
    }
    return est;
}

// One nvfp4_dense_gemm_v23 call in its own frame. Returns `handled`; *err receives the dispatcher status.
bool gemm(const char* what, const nd::Nvfp4DenseV23Args& a, Status* err = nullptr) {
    bool   h = false;
    Status e;
    (void)frame([&](CudaStream& cs) {
        h = nd::nvfp4_dense_gemm_v23(cs, a, &e);
        return Status::Ok();
    });
    if (!e.ok()) {
        check(false, "%s: dispatcher error: %s", what, e.message.c_str());
    }
    if (err != nullptr) {
        *err = e;
    }
    return h && e.ok();
}

struct Counts {
    uint64_t q                  = 0;
    uint64_t g[nd::kV23NumModes] = {};
};

Counts counts() {
    Counts c;
    nd::nvfp4_dense_v23_launch_counts_for_test(&c.q, c.g);
    return c;
}

// Launch-counter delta == exactly `dq` quantizer launches and one GEMM launch of `mode` (mode < 0: none).
bool delta_is(const Counts& before, uint64_t dq, int mode) {
    const Counts now = counts();
    if (now.q - before.q != dq) {
        return false;
    }
    for (uint32_t m = 0; m < nd::kV23NumModes; ++m) {
        const uint64_t expect = (int(m) == mode) ? 1u : 0u;
        if (now.g[m] - before.g[m] != expect) {
            return false;
        }
    }
    return true;
}

// =================================================================================================================
// Reference GEMM: c[r, j] = sum_k a[r, k] * b[j, k] (exact FP32 products, DOUBLE accumulation), cabs = sum |a b|.
// 16 x 16 outputs per 256-thread block, 64-wide K tiles staged in SMEM (stride 65: conflict-free).
// =================================================================================================================
__global__ void prop_v23_ref_gemm(const float* a, const float* b, float* c, float* cabs, uint32_t m, uint32_t n,
                                  uint32_t k) {
    __shared__ float at[16][65];
    __shared__ float bt[16][65];
    const uint32_t   tx  = threadIdx.x;
    const uint32_t   ty  = threadIdx.y;
    const uint32_t   tid = ty * 16u + tx;
    const uint32_t   r0  = blockIdx.y * 16u;
    const uint32_t   c0  = blockIdx.x * 16u;
    double           acc = 0.0;
    double           aab = 0.0;
    for (uint32_t k0 = 0u; k0 < k; k0 += 64u) {
        for (uint32_t i = tid; i < 16u * 64u; i += 256u) {
            const uint32_t rr  = i / 64u;
            const uint32_t kk  = i % 64u;
            const bool     kin = k0 + kk < k;
            at[rr][kk]         = (kin && r0 + rr < m) ? a[uint64_t(r0 + rr) * k + k0 + kk] : 0.0f;
            bt[rr][kk]         = (kin && c0 + rr < n) ? b[uint64_t(c0 + rr) * k + k0 + kk] : 0.0f;
        }
        __syncthreads();
        const uint32_t kn = (k - k0) < 64u ? (k - k0) : 64u;
        for (uint32_t kk = 0u; kk < kn; ++kk) {
            const double pr = __dmul_rn(double(at[ty][kk]), double(bt[tx][kk]));
            acc             = __dadd_rn(acc, pr);
            aab             = __dadd_rn(aab, fabs(pr));
        }
        __syncthreads();
    }
    const uint32_t r = r0 + ty;
    const uint32_t j = c0 + tx;
    if (r < m && j < n) {
        c[uint64_t(r) * n + j]    = float(acc);
        cabs[uint64_t(r) * n + j] = float(aab);
    }
}

void ref_gemm(const Buf& a, const Buf& b, const Buf& c, const Buf& cabs, uint32_t m, uint32_t n, uint32_t k) {
    (void)frame([&](CudaStream& cs) {
        const dim3 grid((n + 15u) / 16u, (m + 15u) / 16u);
        prop_v23_ref_gemm<<<grid, dim3(16u, 16u), 0, static_cast<cudaStream_t>(cs.raw_stream())>>>(
            a.view().dev_ptr<const float>(), b.view().dev_ptr<const float>(), c.view().dev_ptr<float>(),
            cabs.view().dev_ptr<float>(), m, n, k);
        return Status::Ok();
    });
}

// =================================================================================================================
// Test data
// =================================================================================================================
struct WSet {
    uint32_t n        = 0;
    uint32_t k        = 0;
    float    s_tensor = 1.0f;
    Buf      w;  // U8 packed E2M1 [n, k / 2]
    Buf      sb; // U8 E4M3 [n, k / 16]
    Buf      st; // F32 [1]
    Buf      wf; // F32 [n, k] = e2m1 * e4m3 (exact, without s_tensor)
};

WSet make_weights(uint32_t n, uint32_t k) {
    WSet W;
    W.n = n;
    W.k = k;
    std::vector<uint8_t> w(size_t(n) * k / 2u);
    std::vector<uint8_t> sb(size_t(n) * k / 16u);
    for (uint8_t& v : w) {
        v = uint8_t(g_rng.next() >> 56); // every E2M1 code incl. -0 (0x8)
    }
    for (uint8_t& v : sb) {
        v = uint8_t(((5u + g_rng.below(5u)) << 3) | g_rng.below(8u)); // UE4M3 in [2^-2, 2^2 * 1.875]
    }
    W.s_tensor = uni(0.25f, 1.5f);
    std::vector<float> wf(size_t(n) * k);
    for (size_t i = 0; i < wf.size(); ++i) {
        const uint32_t nib = (w[i / 2u] >> (4u * uint32_t(i & 1u))) & 0xFu;
        wf[i]              = e2m1_ref(nib) * e4m3_ref(sb[i / 16u]);
    }
    W.w  = buf_from(w);
    W.sb = buf_from(sb);
    W.st = buf_from(std::vector<float>{W.s_tensor});
    W.wf = buf_from(wf);
    return W;
}

stator::qwen4::DenseWeight dense_of(const WSet& W) {
    stator::qwen4::DenseWeight d;
    d.w        = W.w.view();
    d.s_block  = W.sb.view();
    d.s_tensor = W.st.view();
    d.n_rows   = W.n;
    d.k_cols   = W.k;
    d.quant    = stator::QuantKind::NVFP4_G16;
    return d;
}

// BF16 [rows, xs]: per-row magnitude 2^-4 .. 2^4, ~1 % 8x outliers (heterogeneous blocks), optional all-zero row 1;
// stride padding is a huge value that must never influence anything.
std::vector<uint16_t> make_x(uint32_t rows, uint32_t k, uint32_t xs, bool zero_row) {
    std::vector<uint16_t> x(size_t(rows) * xs, f2bf(30000.0f));
    for (uint32_t r = 0; r < rows; ++r) {
        const float mag = std::ldexp(1.0f, int(g_rng.below(9u)) - 4);
        for (uint32_t j = 0; j < k; ++j) {
            float v = uni(-1.0f, 1.0f) * mag;
            if (g_rng.below(97u) == 0u) {
                v *= 8.0f;
            }
            x[size_t(r) * xs + j] = f2bf(v);
        }
    }
    if (zero_row && rows >= 3u) {
        std::fill(x.begin() + std::ptrdiff_t(xs), x.begin() + std::ptrdiff_t(xs) + std::ptrdiff_t(k), uint16_t(0));
    }
    return x;
}

nd::Nvfp4DenseV23Args args_for(const WSet& W, const Buf& x, uint32_t rows, uint32_t xs, const Buf& ws, uint32_t terms) {
    nd::Nvfp4DenseV23Args a;
    if (!nd::nvfp4_dense_v23_bind_weight(dense_of(W), &a)) {
        fatal("nvfp4_dense_v23_bind_weight", "declined a valid NVFP4_G16 DenseWeight");
    }
    a.x         = x.view();
    a.x_stride  = xs;
    a.rows      = rows;
    a.workspace = ws.view();
    a.terms     = terms;
    return a;
}

// =================================================================================================================
// Quantizer inspection: rebuild x_hat = s_row * sum_t e2m1(q_t) * ue4m3(s_t) from the workspace and check (3).
// =================================================================================================================
struct QStats {
    uint64_t bad_rs = 0, bad_code = 0, bad_bound = 0, bad_pad = 0, elems = 0;
    double   max_ratio = 0.0; // max |x - x_hat| / (s_row * s_last)
};

void inspect_quant(const Buf& ws, uint32_t rows, uint32_t k, uint32_t T, const std::vector<uint16_t>& x, uint32_t xs,
                   std::vector<float>* xhat, QStats* q) {
    // Decoded ONLY through the header's layout helpers (single source of truth for the term-interleaved, row-skewed
    // E2M1 rows and the [kt][T][slot-permuted rows] scale planes).
    const nd::Nvfp4DenseV23Layout L    = nd::nvfp4_dense_v23_layout(rows, k, T);
    const uint8_t*                base = ws.h();
    const uint32_t                nblk = k / 16u;
    auto code_of = [&](uint32_t t, uint32_t r, uint32_t b) -> uint32_t {
        return base[nd::nvfp4_dense_v23_s_offset(L, r, b / 4u, t) + (b % 4u)];
    };
    auto nib_of = [&](uint32_t t, uint32_t r, uint32_t j) -> uint32_t {
        const uint32_t jj = j % 64u; // position inside the 64-wide k-tile: byte jj / 2 of its 32-byte term record
        return (base[nd::nvfp4_dense_v23_q_offset(L, r, j / 64u, t) + jj / 2u] >> (4u * (j & 1u))) & 0xFu;
    };
    xhat->assign(size_t(rows) * k, 0.0f);
    for (uint32_t r = 0; r < rows; ++r) {
        float s_row = 0.0f;
        std::memcpy(&s_row, base + L.r_off + uint64_t(r) * 4u, 4);
        double rmax = 0.0;
        for (uint32_t j = 0; j < k; ++j) {
            rmax = std::max(rmax, double(std::fabs(bf2f(x[size_t(r) * xs + j]))));
        }
        if (rmax == 0.0) {
            q->bad_rs += s_row != 0.0f ? 1u : 0u;
        } else {
            const bool   pow2  = s_row > 0.0f && (fbits(s_row) & 0x007FFFFFu) == 0u;
            const double ratio = rmax / double(s_row);
            q->bad_rs += (!pow2 || !(ratio > 512.0 && ratio <= 1024.0)) ? 1u : 0u;
        }
        for (uint32_t b = 0; b < nblk; ++b) {
            double s_t[nd::kV23MaxTerms] = {};
            for (uint32_t t = 0; t < T; ++t) {
                const uint32_t c = code_of(t, r, b);
                q->bad_code += (c != 0u && (c < 8u || c > 126u)) ? 1u : 0u;
                s_t[t] = double(e4m3_ref(c & 0x7Fu));
            }
            const double bound = double(s_row) * s_t[T - 1u] * (1.0 + 1.0 / 1024.0);
            for (uint32_t e = 0; e < 16u; ++e) {
                const uint32_t j = b * 16u + e;
                double         v = 0.0;
                for (uint32_t t = 0; t < T; ++t) {
                    v += double(e2m1_ref(nib_of(t, r, j))) * s_t[t];
                }
                const double xh               = v * double(s_row);
                (*xhat)[size_t(r) * k + j]    = float(xh);
                const double err              = std::fabs(double(bf2f(x[size_t(r) * xs + j])) - xh);
                ++q->elems;
                if (err > bound) {
                    ++q->bad_bound;
                }
                const double unit = double(s_row) * s_t[T - 1u];
                if (unit > 0.0) {
                    q->max_ratio = std::max(q->max_ratio, err / unit);
                }
            }
        }
    }
    // Padded rows: every byte the quantizer owns must be an exact zero (the workspace was pre-filled with 0xA5).
    for (uint32_t r = rows; r < L.rows_padded; ++r) {
        float s_row = 1.0f;
        std::memcpy(&s_row, base + L.r_off + uint64_t(r) * 4u, 4);
        uint64_t bad = s_row != 0.0f ? 1u : 0u;
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t kt = 0; kt < L.nkt; ++kt) {
                const uint64_t off = nd::nvfp4_dense_v23_q_offset(L, r, kt, t);
                for (uint32_t j = 0; j < 32u; ++j) {
                    bad += base[off + j] != 0u ? 1u : 0u;
                }
            }
            for (uint32_t b = 0; b < nblk; ++b) {
                bad += code_of(t, r, b) != 0u ? 1u : 0u;
            }
        }
        q->bad_pad += bad;
    }
}

// =================================================================================================================
// Output comparisons
// =================================================================================================================
struct Acc {
    double e2 = 0.0, r2 = 0.0, yr = 0.0, y2 = 0.0;
    void   add(double y, double r) {
        e2 += (y - r) * (y - r);
        r2 += r * r;
        yr += y * r;
        y2 += y * y;
    }
    double rel() const { return r2 > 0.0 ? std::sqrt(e2 / r2) : 0.0; }
    double cosine() const { return (y2 > 0.0 && r2 > 0.0) ? yr / std::sqrt(y2 * r2) : 1.0; }
};

struct Exact {
    uint64_t n = 0, viol = 0;
    double   max_norm = 0.0;
};

// (4) exact W4A4 bound vs c2 (x_hat x W) and (5) accuracy accumulation vs c1 (bf16(x) x W); both scaled by s_tensor.
void cmp_plain(Exact* ex, Acc* acc, const uint16_t* y, const float* c2, const float* c2abs, const float* c1, float st,
               uint64_t count) {
    for (uint64_t i = 0; i < count; ++i) {
        const double yv  = double(bf2f(y[i]));
        const double ref = double(c2[i]) * st;
        const double tol = std::ldexp(std::fabs(ref), -8) + std::ldexp(double(c2abs[i]) * st, -14) + 1e-30;
        const double d   = std::fabs(yv - ref);
        ++ex->n;
        if (!(d <= tol)) {
            ++ex->viol;
        }
        if (std::isfinite(d)) {
            ex->max_norm = std::max(ex->max_norm, d / tol);
        }
        acc->add(yv, double(c1[i]) * st);
    }
}

// hc_x [rows, 4 n] (stream s at column s * n) bitwise == host HcWrite(hc0, y, inj).
uint64_t cmp_hc(const uint16_t* hc, const std::vector<uint16_t>& hc0, const uint16_t* y,
                const std::vector<uint16_t>& inj, uint32_t M, uint32_t N) {
    uint64_t bad = 0;
    for (uint32_t r = 0; r < M; ++r) {
        for (uint32_t s = 0; s < 4u; ++s) {
            const float iv = bf2f(inj[size_t(r) * 4u + s]);
            for (uint32_t c = 0; c < N; ++c) {
                const size_t i = (size_t(r) * 4u + s) * N + c;
                bad += hc[i] != host_hc_write(hc0[i], bf2f(y[size_t(r) * N + c]), iv) ? 1u : 0u;
            }
        }
    }
    return bad;
}

struct Ulp {
    uint32_t max      = 0;
    uint64_t over     = 0;
    uint64_t n        = 0;
    uint64_t sub      = 0; // elements with >= 1 FP32-subnormal host sigmoid (u in (-88.72, -87.34)): ftz regression
    uint32_t sub_max  = 0; // max ULP over those elements
    uint64_t sub_over = 0; // ... and how many exceed 2 ULP
};

// hc_mix on the host from Plain y (u_s = y[r, s * D + c] == rA(acc_s * sc)): normed (rs == nullptr) or from_rs.
void cmp_mix(Ulp* u, const uint16_t* out, const uint16_t* y, const std::vector<uint16_t>& src, const float* rs,
             const std::vector<uint16_t>& wn, uint32_t M, uint32_t D) {
    const uint32_t N = 4u * D;
    for (uint32_t r = 0; r < M; ++r) {
        for (uint32_t c = 0; c < D; ++c) {
            float a       = 0.0f;
            bool  sub_sig = false;
            for (uint32_t s = 0; s < 4u; ++s) {
                const uint32_t col = s * D + c;
                const float    uv  = bf2f(y[size_t(r) * N + col]);
                const float    sg  = 1.0f / (1.0f + std::exp(-uv)); // IEEE: keeps subnormal quotients
                sub_sig            = sub_sig || (sg > 0.0f && sg < std::numeric_limits<float>::min());
                const float m      = rA(sg);
                float          nf  = bf2f(src[size_t(r) * N + col]);
                if (rs != nullptr) {
                    const float t1 = nf * rs[size_t(r) * 4u + s];
                    const float t2 = 1.0f + bf2f(wn[col]);
                    nf             = rA(t1 * t2);
                }
                a = a + rA(m * nf);
            }
            const uint32_t d = bf16_ulp(out[size_t(r) * D + c], f2bf(a / 4.0f));
            u->max           = std::max(u->max, d);
            u->over += d > 2u ? 1u : 0u;
            ++u->n;
            if (sub_sig) {
                ++u->sub;
                u->sub_max = std::max(u->sub_max, d);
                u->sub_over += d > 2u ? 1u : 0u;
            }
        }
    }
}

// =================================================================================================================
// (1) env flags (CPU only)
// =================================================================================================================
void t_env_cpu() {
    section("env: STATOR_NO_V23_W4A4_DENSE / STATOR_V23_W4A4_TERMS re-read live");
    const EnvSave s1(nd::kV23W4A4DenseDisableEnv);
    const EnvSave s2(nd::kV23W4A4TermsEnv);
    struct E {
        const char* v;
        bool        on;
    };
    static constexpr E kE[] = {{nullptr, true}, {"1", false},    {"0", true},   {"", true}, {"true", false},
                               {"00", true},    {"yes", false},  {"2", false},  {nullptr, true}};
    size_t bad = 0;
    for (const E& e : kE) {
        set_env(nd::kV23W4A4DenseDisableEnv, e.v);
        bad += nd::nvfp4_dense_v23_enabled() != e.on ? 1u : 0u;
    }
    check(bad == 0u,
          "nvfp4_dense_v23_enabled(): unset/1/0/\"\"/true/00/yes/2/unset (set && v[0] != 0 && v[0] != '0' disables), "
          "mismatches=%zu",
          bad);
    struct T {
        const char* v;
        uint32_t    t;
    };
    static constexpr T kT[] = {{nullptr, 2u}, {"1", 1u}, {"2", 2u},  {"3", 2u}, {"0", 2u},
                               {"", 2u},      {"12", 2u}, {" 1", 2u}, {"x", 2u}, {"1", 1u}};
    bad = 0;
    for (const T& t : kT) {
        set_env(nd::kV23W4A4TermsEnv, t.v);
        bad += nd::nvfp4_dense_v23_terms() != t.t ? 1u : 0u;
    }
    check(bad == 0u, "nvfp4_dense_v23_terms(): exactly \"1\" / \"2\" select 1 / 2, anything else 2, mismatches=%zu",
          bad);
    const EnvSave s3(nd::kV23W4A4TileEnv);
    struct G {
        const char* v;
        int         c;
    };
    static constexpr G kG[] = {{nullptr, -1}, {"0", 0}, {"1", 1}, {"2", 2}, {"3", -1},
                               {"", -1},      {"01", -1}, {"x", -1}, {"2", 2}, {nullptr, -1}};
    bad = 0;
    for (const G& g : kG) {
        set_env(nd::kV23W4A4TileEnv, g.v);
        bad += nd::nvfp4_dense_v23_tile_override() != g.c ? 1u : 0u;
    }
    check(bad == 0u, "nvfp4_dense_v23_tile_override(): exactly \"0\" / \"1\" / \"2\" force a tile, else auto (-1), "
                     "mismatches=%zu",
          bad);
    // Scale-slot permutation: a bijection on every 64-row block, and the 4 m16 rows of a lane are contiguous.
    std::vector<uint8_t> seen(256u, 0u);
    bad = 0;
    for (uint32_t r = 0; r < 256u; ++r) {
        const uint32_t s = nd::nvfp4_dense_v23_scale_slot(r);
        bad += (s >= 256u || (s & ~63u) != (r & ~63u) || seen[s] != 0u) ? 1u : 0u;
        if (s < 256u) {
            seen[s] = 1u;
        }
    }
    for (uint32_t g = 0; g < 8u; ++g) {
        for (uint32_t h = 0; h < 2u; ++h) {
            for (uint32_t mt = 0; mt < 4u; ++mt) {
                bad += nd::nvfp4_dense_v23_scale_slot(64u + 16u * mt + 8u * h + g) != 64u + (2u * g + h) * 4u + mt
                           ? 1u
                           : 0u;
            }
        }
    }
    check(bad == 0u,
          "nvfp4_dense_v23_scale_slot: bijective per 64-row block, row 16 mt + 8 h + g -> (2 g + h) * 4 + mt, bad=%zu",
          bad);
    const nd::Nvfp4DenseV23Layout l2 = nd::nvfp4_dense_v23_layout(129u, 64u, 2u);
    check(l2.rows_padded == 256u && nd::nvfp4_dense_v23_layout(128u, 64u, 2u).rows_padded == 128u &&
              nd::nvfp4_dense_v23_layout(1u, 64u, 1u).rows_padded == 128u,
          "rows_padded = round_up(rows, 128) (largest BM): 129 -> %u", l2.rows_padded);

    // E2M1 row stride (regression: K = 8192 gave a 4 KiB / 16 MiB power-of-2 row / term stride => L2-set / channel
    // aliasing, T = 2 [4096, 256, 8192] 4.4x slower than T = 1): every row holds T * k / 2 bytes, is 16 B (cp.async)
    // aligned, and rows >= 512 B use an ODD multiple of 128 B; the workspace regions never overlap and the T = 1
    // layout always fits in nvfp4_dense_v23_workspace_bytes.
    bad = 0;
    for (uint32_t k = 64u; k <= 16384u; k += 64u) {
        for (uint32_t nt = 1u; nt <= 2u; ++nt) {
            const uint32_t qr  = nd::nvfp4_dense_v23_q_row_bytes(k, nt);
            const uint32_t raw = nt * k / 2u;
            bool           ok  = qr >= raw && (qr % 16u) == 0u;
            if (raw >= 512u) {
                ok = ok && (qr % 128u) == 0u && ((qr / 128u) % 2u) == 1u && qr - raw < 256u;
            } else {
                ok = ok && qr == raw;
            }
            const nd::Nvfp4DenseV23Layout L = nd::nvfp4_dense_v23_layout(1000u, k, nt);
            ok = ok && L.q_row_bytes == qr && L.terms == nt &&
                 nd::nvfp4_dense_v23_q_offset(L, L.rows_padded - 1u, L.nkt - 1u, nt - 1u) + 32u <= L.s_off &&
                 nd::nvfp4_dense_v23_s_offset(L, L.rows_padded - 1u, L.nkt - 1u, nt - 1u) + 4u <= L.r_off &&
                 L.r_off + uint64_t(L.rows_padded) * 4u <= L.total && L.s_off % 256u == 0u && L.r_off % 256u == 0u &&
                 L.total <= nd::nvfp4_dense_v23_workspace_bytes(1000u, k);
            bad += ok ? 0u : 1u;
        }
    }
    check(bad == 0u && nd::nvfp4_dense_v23_q_row_bytes(8192u, 1u) == 4224u &&
              nd::nvfp4_dense_v23_q_row_bytes(8192u, 2u) == 8320u &&
              nd::nvfp4_dense_v23_q_row_bytes(2048u, 2u) == 2176u,
          "E2M1 row stride: >= T * k / 2, 16 B aligned, odd multiple of 128 B when >= 512 B (k 8192: 4224 / 8320 B, "
          "k 2048 T2: 2176 B), regions disjoint, T = 1 fits the T = 2 workspace; bad=%zu",
          bad);
    const nd::Nvfp4DenseV23Layout l = nd::nvfp4_dense_v23_layout(65u, 2048u, 2u);
    check(l.rows_padded == 128u && l.nkt == 32u && l.q_row_bytes == 2176u && l.s_off == 128u * 2176u &&
              l.s_kt_bytes == 2u * 128u * 4u && l.s_term_bytes == 128u * 4u &&
              nd::nvfp4_dense_v23_q_offset(l, 3u, 5u, 1u) == 3u * 2176u + (5u * 2u + 1u) * 32u &&
              nd::nvfp4_dense_v23_s_offset(l, 70u, 5u, 1u) ==
                  l.s_off + 5u * l.s_kt_bytes + l.s_term_bytes + 4u * nd::nvfp4_dense_v23_scale_slot(70u),
          "workspace layout (rows 65, k 2048, T 2): rows_padded=%u nkt=%u q_row=%u s_off=%llu r_off=%llu total=%llu",
          l.rows_padded, l.nkt, l.q_row_bytes, static_cast<unsigned long long>(l.s_off),
          static_cast<unsigned long long>(l.r_off), static_cast<unsigned long long>(l.total));
}

// =================================================================================================================
// (2) register / local-memory audit
// =================================================================================================================
void t_attrs() {
    section("attrs: cudaFuncGetAttributes over every qw4_nvfp4_dense_* kernel (REG <= 128, LOCAL == 0)");
    nd::Nvfp4DenseV23FuncAttr at[64];
    uint32_t                  n  = 0;
    const Status              st = nd::nvfp4_dense_v23_func_attrs_for_test(at, 64u, &n);
    uint32_t                  bad = 0, max_regs = 0, max_local = 0;
    for (uint32_t i = 0; i < std::min(n, 64u); ++i) {
        const bool ok = at[i].local_bytes == 0u && at[i].num_regs > 0u && at[i].num_regs <= 128u;
        bad += ok ? 0u : 1u;
        max_regs  = std::max(max_regs, at[i].num_regs);
        max_local = std::max(max_local, at[i].local_bytes);
        std::printf("    %-48s regs %3u  local %u  smem %5u  max_threads %u%s\n",
                    at[i].name != nullptr ? at[i].name : "(probe failed)", at[i].num_regs,
                    at[i].local_bytes, at[i].static_smem, at[i].max_threads, ok ? "" : "   <-- VIOLATION");
    }
    check(st.ok() && n == nd::kV23NumKernels && bad == 0u,
          "%u / %u kernels: max numRegs %u (<= 128), max localSizeBytes %u (== 0), violations=%u%s%s", n,
          nd::kV23NumKernels, max_regs, max_local, bad, st.ok() ? "" : " ", st.ok() ? "" : st.message.c_str());
}

// =================================================================================================================
// (3)-(7) shapes x TERMS x modes
// =================================================================================================================
struct Agg {
    uint64_t    cases = 0, bad_calls = 0;
    QStats      q;
    Exact       ex;
    uint64_t    y_mismatch = 0, hc_mismatch = 0, drop_touched = 0;
    Ulp         mix_n, mix_rs;
    uint64_t    terms_order_bad = 0, terms_bound_bad = 0;
    double      worst_rel[3] = {0.0, 0.0, 0.0};
    double      worst_cos[3] = {1.0, 1.0, 1.0};
    std::string first_bad;
};

void note_bad(Agg* g, const std::string& what) {
    if (g->first_bad.empty()) {
        g->first_bad = " (first: " + what + ")";
    }
}

void run_shape(uint32_t M, const WSet& W, Agg* g) {
    const uint32_t N = W.n, K = W.k, D = N / 4u;
    const std::string name = fmt("M=%u N=%u K=%u", M, N, K);

    const std::vector<uint16_t> xh = make_x(M, K, K, true);
    const Buf                   bx = buf_from(xh);
    std::vector<float>          xf(xh.size());
    for (size_t i = 0; i < xh.size(); ++i) {
        xf[i] = bf2f(xh[i]);
    }
    const Buf bxf  = buf_from(xf);
    const Buf c1   = make_buf(uint64_t(M) * N * 4u);
    const Buf c1ab = make_buf(uint64_t(M) * N * 4u);
    ref_gemm(bxf, W.wf, c1, c1ab, M, N, K);

    // HC / hc_mix inputs (shared by both TERMS). normed / hx: one sign per (r, c) across the 4 streams.
    std::vector<uint16_t> hc0(size_t(M) * 4u * N), inj(size_t(M) * 4u), normed(size_t(M) * N), hx(size_t(M) * N),
        wn(N);
    std::vector<float> rs(size_t(M) * 4u);
    for (uint16_t& v : hc0) {
        v = f2bf(uni(-3.0f, 3.0f));
    }
    for (uint16_t& v : inj) {
        v = f2bf(uni(-1.5f, 1.5f));
    }
    for (uint32_t r = 0; r < M; ++r) {
        for (uint32_t c = 0; c < D; ++c) {
            const float sg0 = g_rng.below(2u) != 0u ? -1.0f : 1.0f;
            const float sg1 = g_rng.below(2u) != 0u ? -1.0f : 1.0f;
            for (uint32_t s = 0; s < 4u; ++s) {
                normed[size_t(r) * N + s * D + c] = f2bf(sg0 * uni(0.5f, 2.0f));
                hx[size_t(r) * N + s * D + c]     = f2bf(sg1 * uni(0.5f, 2.0f));
            }
        }
    }
    for (float& v : rs) {
        v = uni(0.5f, 2.0f);
    }
    for (uint16_t& v : wn) {
        v = f2bf(uni(-0.5f, 0.5f));
    }
    const Buf binj = buf_from(inj), bnormed = buf_from(normed), bhx = buf_from(hx), bwn = buf_from(wn),
              brs = buf_from(rs);

    double rel[3] = {0.0, 0.0, 0.0};
    double cs[3]  = {1.0, 1.0, 1.0};
    for (uint32_t T = 1u; T <= 2u; ++T) {
        ++g->cases;
        const std::string tag = fmt("%s T=%u", name.c_str(), T);
        const Buf         ws  = sentinel_buf(nd::nvfp4_dense_v23_workspace_bytes(M, K));
        const Buf         by  = make_buf(uint64_t(M) * N * 2u);
        nd::Nvfp4DenseV23Args a = args_for(W, bx, M, K, ws, T);
        a.y                     = by.view();

        // ---- Plain through the DenseWeight overload (quantizer + GEMM).
        Counts before = counts();
        bool   h      = false;
        Status e;
        (void)frame([&](CudaStream& cs_) {
            h = nd::nvfp4_dense_gemm_v23(cs_, dense_of(W), a, &e);
            return Status::Ok();
        });
        if (!h || !e.ok() || !delta_is(before, 1u, int(nd::HcMode::Plain))) {
            ++g->bad_calls;
            note_bad(g, tag + " plain");
            continue;
        }
        std::vector<float> xhat;
        QStats             q;
        inspect_quant(ws, M, K, T, xh, K, &xhat, &q);
        g->q.bad_rs += q.bad_rs;
        g->q.bad_code += q.bad_code;
        g->q.bad_bound += q.bad_bound;
        g->q.bad_pad += q.bad_pad;
        g->q.elems += q.elems;
        g->q.max_ratio = std::max(g->q.max_ratio, q.max_ratio);
        if (q.bad_rs + q.bad_code + q.bad_bound + q.bad_pad != 0u) {
            note_bad(g, tag + fmt(" quant rs=%llu code=%llu bound=%llu pad=%llu",
                                  static_cast<unsigned long long>(q.bad_rs), static_cast<unsigned long long>(q.bad_code),
                                  static_cast<unsigned long long>(q.bad_bound),
                                  static_cast<unsigned long long>(q.bad_pad)));
        }
        const Buf bxh  = buf_from(xhat);
        const Buf c2   = make_buf(uint64_t(M) * N * 4u);
        const Buf c2ab = make_buf(uint64_t(M) * N * 4u);
        ref_gemm(bxh, W.wf, c2, c2ab, M, N, K);
        Acc            acc;
        const uint64_t v0 = g->ex.viol;
        cmp_plain(&g->ex, &acc, by.as<uint16_t>(), c2.as<float>(), c2ab.as<float>(), c1.as<float>(), W.s_tensor,
                  uint64_t(M) * N);
        if (g->ex.viol != v0) {
            note_bad(g, tag + fmt(" exact viol=%llu", static_cast<unsigned long long>(g->ex.viol - v0)));
        }
        rel[T] = acc.rel();
        cs[T]  = acc.cosine();

        // ---- HcKeepY (prequantized: reuses the Plain call's workspace).
        nd::Nvfp4DenseV23Args ah = a;
        ah.prequantized_x        = true;
        ah.hc_fuse               = true;
        ah.hc_inj                = binj.view();
        {
            const Buf by2 = sentinel_buf(uint64_t(M) * N * 2u);
            const Buf bhc = buf_from(hc0);
            ah.y          = by2.view();
            ah.hc_x       = bhc.view();
            before        = counts();
            if (!gemm("hc_keep_y", ah) || !delta_is(before, 0u, int(nd::HcMode::HcKeepY))) {
                ++g->bad_calls;
                note_bad(g, tag + " hc_keep_y call");
            } else {
                const uint64_t ym = std::memcmp(by2.h(), by.h(), size_t(M) * N * 2u) != 0 ? 1u : 0u;
                const uint64_t hm = cmp_hc(bhc.as<uint16_t>(), hc0, by.as<uint16_t>(), inj, M, N);
                g->y_mismatch += ym;
                g->hc_mismatch += hm;
                if (ym + hm != 0u) {
                    note_bad(g, tag + fmt(" hc_keep_y y_diff=%llu hc_diff=%llu", static_cast<unsigned long long>(ym),
                                          static_cast<unsigned long long>(hm)));
                }
            }
        }
        // ---- HcDropY: y never written, same hc_x.
        {
            const Buf by3 = sentinel_buf(uint64_t(M) * N * 2u);
            const Buf bhc = buf_from(hc0);
            ah.y          = by3.view();
            ah.hc_x       = bhc.view();
            ah.y_discard  = true;
            before        = counts();
            if (!gemm("hc_drop_y", ah) || !delta_is(before, 0u, int(nd::HcMode::HcDropY))) {
                ++g->bad_calls;
                note_bad(g, tag + " hc_drop_y call");
            } else {
                const uint64_t tm = all_bytes(by3, kSentinel) ? 0u : 1u;
                const uint64_t hm = cmp_hc(bhc.as<uint16_t>(), hc0, by.as<uint16_t>(), inj, M, N);
                g->drop_touched += tm;
                g->hc_mismatch += hm;
                if (tm + hm != 0u) {
                    note_bad(g, tag + fmt(" hc_drop_y y_touched=%llu hc_diff=%llu",
                                          static_cast<unsigned long long>(tm), static_cast<unsigned long long>(hm)));
                }
            }
        }
        // ---- MixNormed / MixFromRs over the same W viewed as hw.up [4 D, K].
        for (uint32_t from_rs = 0u; from_rs < 2u; ++from_rs) {
            nd::Nvfp4DenseV23Args am = a;
            am.prequantized_x        = true;
            am.y                     = BufferView{};
            am.hc_mix_fuse           = true;
            am.hc_mix_count          = 4u;
            am.hc_mix_d_model        = D;
            am.hc_mix_from_rs        = from_rs != 0u;
            const Buf bo             = sentinel_buf(uint64_t(M) * D * 2u);
            am.hc_mix_out            = bo.view();
            if (from_rs != 0u) {
                am.hc_mix_x      = bhx.view();
                am.hc_mix_rs     = brs.view();
                am.hc_mix_w_norm = bwn.view();
            } else {
                am.hc_mix_normed = bnormed.view();
            }
            const nd::HcMode mode = from_rs != 0u ? nd::HcMode::MixFromRs : nd::HcMode::MixNormed;
            before                = counts();
            if (!gemm(nd::hc_mode_name(mode), am) || !delta_is(before, 0u, int(mode))) {
                ++g->bad_calls;
                note_bad(g, tag + " " + nd::hc_mode_name(mode) + " call");
                continue;
            }
            Ulp*           u  = from_rs != 0u ? &g->mix_rs : &g->mix_n;
            const uint64_t o0 = u->over;
            cmp_mix(u, bo.as<uint16_t>(), by.as<uint16_t>(), from_rs != 0u ? hx : normed,
                    from_rs != 0u ? rs.data() : nullptr, wn, M, D);
            if (u->over != o0) {
                note_bad(g, tag + " " + nd::hc_mode_name(mode) +
                                fmt(" > 2 ULP: %llu", static_cast<unsigned long long>(u->over - o0)));
            }
        }
    }
    // (5) TERMS accuracy: T = 2 strictly better; both within bounds.
    const bool order = rel[2] < rel[1];
    const bool bound = rel[1] <= 0.20 && rel[2] <= 0.05 && cs[1] >= 0.98 && cs[2] >= 0.998;
    g->terms_order_bad += order ? 0u : 1u;
    g->terms_bound_bad += bound ? 0u : 1u;
    for (uint32_t T = 1u; T <= 2u; ++T) {
        g->worst_rel[T] = std::max(g->worst_rel[T], rel[T]);
        g->worst_cos[T] = std::min(g->worst_cos[T], cs[T]);
    }
    std::printf("    %-24s vs FP32-activation ref: T1 rel %.4f cos %.6f | T2 rel %.4f cos %.6f%s\n", name.c_str(),
                rel[1], cs[1], rel[2], cs[2], (order && bound) ? "" : "   <-- VIOLATION");
    if (!order || !bound) {
        note_bad(g, name + " TERMS accuracy");
    }
}

void t_shapes(const std::vector<WSet>& ws) {
    section("shapes: M {1, 16, 65, 512, 1025} x (N, K) {2048x2048, 256x8192, 4096x2048, 512x2048} x TERMS {1, 2} x "
            "5 HcModes");
    const EnvSave s1(nd::kV23W4A4DenseDisableEnv);
    unsetenv(nd::kV23W4A4DenseDisableEnv);
    static constexpr uint32_t kM[] = {1u, 16u, 65u, 512u, 1025u};
    Agg                       g;
    for (const WSet& W : ws) {
        for (const uint32_t M : kM) {
            run_shape(M, W, &g);
        }
    }
    check(g.bad_calls == 0u && g.cases == 2u * 5u * ws.size(),
          "dispatch: %llu (shape, TERMS) cases, every mode handled with exactly 1 GEMM launch (+1 quant for the "
          "non-prequantized call), bad=%llu%s",
          static_cast<unsigned long long>(g.cases), static_cast<unsigned long long>(g.bad_calls),
          g.first_bad.c_str());
    check(g.q.bad_rs == 0u && g.q.bad_code == 0u && g.q.bad_bound == 0u && g.q.bad_pad == 0u && g.q.elems > 0u,
          "quantizer: s_row pow2 & rmax/s_row in (512, 1024] (bad %llu), codes 0 | 8..126 (bad %llu), |x - x_hat| <= "
          "s_row * s_last over %llu elems (bad %llu, max ratio %.4f), padded rows zero (bad %llu)",
          static_cast<unsigned long long>(g.q.bad_rs), static_cast<unsigned long long>(g.q.bad_code),
          static_cast<unsigned long long>(g.q.elems), static_cast<unsigned long long>(g.q.bad_bound), g.q.max_ratio,
          static_cast<unsigned long long>(g.q.bad_pad));
    check(g.ex.viol == 0u && g.ex.n > 0u,
          "GEMM vs exact W4A4 math (x_hat x dequant W, double): |y - ref| <= 2^-8 |ref| + 2^-14 sum|x_hat w| on "
          "%llu elems: violations=%llu, max |err| / tol = %.4f",
          static_cast<unsigned long long>(g.ex.n), static_cast<unsigned long long>(g.ex.viol), g.ex.max_norm);
    check(g.terms_order_bad == 0u && g.terms_bound_bad == 0u,
          "TERMS accuracy vs FP32-activation ref: T2 < T1 on every shape (bad %llu); worst T1 rel %.4f (<= 0.20) cos "
          "%.6f (>= 0.98), worst T2 rel %.4f (<= 0.05) cos %.6f (>= 0.998) (bad %llu)",
          static_cast<unsigned long long>(g.terms_order_bad), g.worst_rel[1], g.worst_cos[1], g.worst_rel[2],
          g.worst_cos[2], static_cast<unsigned long long>(g.terms_bound_bad));
    check(g.y_mismatch == 0u && g.hc_mismatch == 0u && g.drop_touched == 0u,
          "HcKeepY y bitwise == Plain y (diff %llu), HcWrite hc_x bitwise == host on Plain y (diff %llu), HcDropY "
          "never touches y (touched %llu)",
          static_cast<unsigned long long>(g.y_mismatch), static_cast<unsigned long long>(g.hc_mismatch),
          static_cast<unsigned long long>(g.drop_touched));
    check(g.mix_n.over == 0u && g.mix_rs.over == 0u && g.mix_n.n > 0u && g.mix_rs.n > 0u,
          "hc_mix vs host sequence on Plain y: MixNormed max %u ULP (%llu > 2 of %llu), MixFromRs max %u ULP (%llu > "
          "2 of %llu)",
          g.mix_n.max, static_cast<unsigned long long>(g.mix_n.over), static_cast<unsigned long long>(g.mix_n.n),
          g.mix_rs.max, static_cast<unsigned long long>(g.mix_rs.over), static_cast<unsigned long long>(g.mix_rs.n));
    // Regression (spark1 2026-12-15, seed 0x23f4d3a4e5eed023: MixNormed max 170 ULP / 1623 elems, MixFromRs 182 / 1533):
    // __fdiv_rn under the TU's -ftz=true flushed FP32-subnormal sigmoid(u), u in (-88.72, -87.34), to 0, so elements
    // whose 4 streams all have u <~ -87 came out 0 instead of ~1e-38 (BF16 rank ~170). The real Plain y here spans
    // |u| ~ 1e2 .. 1e3, so that tail is hit thousands of times per run: require it to be covered AND within 2 ULP.
    check(g.mix_n.sub > 0u && g.mix_rs.sub > 0u && g.mix_n.sub_over == 0u && g.mix_rs.sub_over == 0u,
          "hc_mix ftz regression: elements with an FP32-subnormal sigmoid covered (normed %llu, from_rs %llu), max "
          "%u / %u ULP, > 2 ULP: %llu / %llu",
          static_cast<unsigned long long>(g.mix_n.sub), static_cast<unsigned long long>(g.mix_rs.sub),
          g.mix_n.sub_max, g.mix_rs.sub_max, static_cast<unsigned long long>(g.mix_n.sub_over),
          static_cast<unsigned long long>(g.mix_rs.sub_over));
}

// =================================================================================================================
// (8) edges
// =================================================================================================================
void t_edges(const WSet& W, const WSet& W2) {
    section("edges: x_stride invariance, s_tensor ptr vs scalar, non-finite row, row-prefix invariance across tiles");
    const EnvSave s1(nd::kV23W4A4DenseDisableEnv);
    unsetenv(nd::kV23W4A4DenseDisableEnv);
    {
        const uint32_t M = 65u, N = W.n, K = W.k, xs = K + 72u;
        const std::vector<uint16_t> xd = make_x(M, K, K, true);
        std::vector<uint16_t>       xp(size_t(M) * xs, f2bf(30000.0f));
        for (uint32_t r = 0; r < M; ++r) {
            std::memcpy(&xp[size_t(r) * xs], &xd[size_t(r) * K], size_t(K) * 2u);
        }
        const Buf bxd = buf_from(xd), bxp = buf_from(xp);
        const Buf ws  = make_buf(nd::nvfp4_dense_v23_workspace_bytes(M, K));
        const uint64_t yb = uint64_t(M) * N * 2u;
        const Buf      y0 = make_buf(yb), y1 = make_buf(yb), y2 = make_buf(yb), y3 = make_buf(yb);

        nd::Nvfp4DenseV23Args a = args_for(W, bxd, M, K, ws, 2u);
        a.y                     = y0.view();
        const bool h0           = gemm("edge dense", a);
        nd::Nvfp4DenseV23Args b = args_for(W, bxp, M, xs, ws, 2u);
        b.y                     = y1.view();
        const bool h1           = gemm("edge strided", b);
        check(h0 && h1 && std::memcmp(y0.h(), y1.h(), size_t(yb)) == 0,
              "x_stride = K + 72 (huge stride padding) bitwise == dense x (M=%u N=%u K=%u)", M, N, K);

        nd::Nvfp4DenseV23Args c = a;
        c.s_tensor              = BufferView{};
        c.tensor_scale          = W.s_tensor;
        c.y                     = y2.view();
        const bool h2           = gemm("edge tensor_scale", c);
        check(h2 && std::memcmp(y0.h(), y2.h(), size_t(yb)) == 0,
              "s_tensor device pointer bitwise == tensor_scale scalar fallback");

        std::vector<uint16_t> xn = xd;
        xn[size_t(5) * K + 77u]  = 0x7F80u; // +Inf in row 5
        const Buf bxn            = buf_from(xn);
        nd::Nvfp4DenseV23Args d  = args_for(W, bxn, M, K, ws, 2u);
        d.y                      = y3.view();
        const bool h3            = gemm("edge non-finite row", d);
        uint64_t   not_nan = 0, other_diff = 0;
        for (uint32_t r = 0; r < M; ++r) {
            for (uint32_t j = 0; j < N; ++j) {
                const uint16_t v = y3.as<uint16_t>()[size_t(r) * N + j];
                if (r == 5u) {
                    not_nan += bf_isnan(v) ? 0u : 1u;
                } else {
                    other_diff += v != y0.as<uint16_t>()[size_t(r) * N + j] ? 1u : 0u;
                }
            }
        }
        check(h3 && not_nan == 0u && other_diff == 0u,
              "non-finite row: row 5 all NaN (non-NaN %llu), every other row bitwise unchanged (diff %llu)",
              static_cast<unsigned long long>(not_nan), static_cast<unsigned long long>(other_diff));
    }
    {
        const uint32_t              Mb = 1025u, N = W2.n, K = W2.k;
        const std::vector<uint16_t> xb = make_x(Mb, K, K, true);
        const Buf                   bx = buf_from(xb);
        const Buf                   ws = make_buf(nd::nvfp4_dense_v23_workspace_bytes(Mb, K));
        const Buf                   yb = make_buf(uint64_t(Mb) * N * 2u);
        nd::Nvfp4DenseV23Args       a  = args_for(W2, bx, Mb, K, ws, 2u);
        a.y                            = yb.view();
        const bool hb                  = gemm("prefix 1025", a);
        uint32_t   cfg_b = 9u, t_b = 0u;
        nd::nvfp4_dense_v23_last_plan_for_test(&cfg_b, &t_b);
        bool     ok = hb;
        uint32_t cfg_s[2] = {9u, 9u};
        for (uint32_t i = 0; i < 2u; ++i) {
            const uint32_t m  = i == 0u ? 16u : 1u;
            const Buf      ys = make_buf(uint64_t(m) * N * 2u);
            nd::Nvfp4DenseV23Args s = a;
            s.rows                  = m;
            s.y                     = ys.view();
            ok = ok && gemm("prefix small", s) && std::memcmp(ys.h(), yb.h(), size_t(m) * N * 2u) == 0;
            nd::nvfp4_dense_v23_last_plan_for_test(&cfg_s[i], nullptr);
        }
        check(ok, "row-prefix invariance: rows 16 / 1 (tile cfg %u / %u) bitwise == the first rows of rows 1025 "
                  "(tile cfg %u), N=%u K=%u",
              cfg_s[0], cfg_s[1], cfg_b, N, K);
    }
}

// =================================================================================================================
// Declines and live toggles
// =================================================================================================================
// =================================================================================================================
// Tile-config invariance: every forced tile config (STATOR_V23_W4A4_TILE = 0 / 1 / 2 = BM 128 / 64 / 32) produces
// BITWISE identical outputs in all 5 HcModes and both TERMS (same per-element MMA chain; covers the BM 128 4 x m16
// fragment / slot-permuted A-scale paths and the BM 32 half-block A-scale staging on a tail tile).
// =================================================================================================================
void t_tiles(const WSet& W) {
    section("tiles: STATOR_V23_W4A4_TILE 0 / 1 / 2 (BM 128 / 64 / 32) bitwise identical in all 5 HcModes x TERMS");
    const EnvSave s1(nd::kV23W4A4DenseDisableEnv);
    const EnvSave s2(nd::kV23W4A4TileEnv);
    unsetenv(nd::kV23W4A4DenseDisableEnv);
    const uint32_t M = 257u, N = W.n, K = W.k, D = N / 4u; // 2 x 128 + 1 rows: a 1-row tail tile in every config
    const Buf      bx = buf_from(make_x(M, K, K, true));
    const Buf      ws = make_buf(nd::nvfp4_dense_v23_workspace_bytes(M, K));
    std::vector<uint16_t> hc0(size_t(M) * 4u * N), inj(size_t(M) * 4u), nrm(size_t(M) * N), wn(N);
    std::vector<float>    rs(size_t(M) * 4u);
    for (uint16_t& v : hc0) {
        v = f2bf(uni(-3.0f, 3.0f));
    }
    for (uint16_t& v : inj) {
        v = f2bf(uni(-1.5f, 1.5f));
    }
    for (uint16_t& v : nrm) {
        v = f2bf(uni(-2.0f, 2.0f));
    }
    for (uint16_t& v : wn) {
        v = f2bf(uni(-0.5f, 0.5f));
    }
    for (float& v : rs) {
        v = uni(0.5f, 2.0f);
    }
    const Buf binj = buf_from(inj), bnrm = buf_from(nrm), bwn = buf_from(wn), brs = buf_from(rs);

    static constexpr const char* kTileVal[nd::kV23NumTileCfgs] = {"0", "1", "2"};
    size_t                       bad = 0, runs = 0;
    std::string                  first;
    for (uint32_t T = 1u; T <= 2u; ++T) {
        std::vector<uint8_t> ref[nd::kV23NumModes];
        for (uint32_t tile = 0u; tile < nd::kV23NumTileCfgs; ++tile) {
            set_env(nd::kV23W4A4TileEnv, kTileVal[tile]);
            for (uint32_t mode = 0u; mode < nd::kV23NumModes; ++mode) {
                const nd::HcMode      hm  = static_cast<nd::HcMode>(mode);
                const bool            mix = hm == nd::HcMode::MixNormed || hm == nd::HcMode::MixFromRs;
                const bool            hc  = hm == nd::HcMode::HcKeepY || hm == nd::HcMode::HcDropY;
                const Buf             by  = sentinel_buf(uint64_t(M) * N * 2u);
                const Buf             bhc = buf_from(hc0);
                const Buf             bo  = sentinel_buf(uint64_t(M) * D * 2u);
                nd::Nvfp4DenseV23Args a   = args_for(W, bx, M, K, ws, T);
                a.y                       = by.view();
                if (hc) {
                    a.hc_fuse   = true;
                    a.hc_x      = bhc.view();
                    a.hc_inj    = binj.view();
                    a.y_discard = hm == nd::HcMode::HcDropY;
                }
                if (mix) {
                    a.y              = BufferView{};
                    a.hc_mix_fuse    = true;
                    a.hc_mix_count   = 4u;
                    a.hc_mix_d_model = D;
                    a.hc_mix_out     = bo.view();
                    a.hc_mix_from_rs = hm == nd::HcMode::MixFromRs;
                    if (a.hc_mix_from_rs) {
                        a.hc_mix_x      = bnrm.view();
                        a.hc_mix_rs     = brs.view();
                        a.hc_mix_w_norm = bwn.view();
                    } else {
                        a.hc_mix_normed = bnrm.view();
                    }
                }
                ++runs;
                const bool h   = gemm("tile invariance", a);
                uint32_t   cfg = 9u, used_t = 0u;
                nd::nvfp4_dense_v23_last_plan_for_test(&cfg, &used_t);
                std::vector<uint8_t> img(by.h(), by.h() + by.bytes());
                img.insert(img.end(), bhc.h(), bhc.h() + bhc.bytes());
                img.insert(img.end(), bo.h(), bo.h() + bo.bytes());
                bool ok = h && cfg == tile && used_t == T;
                if (tile == 0u) {
                    ref[mode] = std::move(img);
                } else {
                    ok = ok && img == ref[mode];
                }
                if (!ok) {
                    ++bad;
                    if (first.empty()) {
                        first = fmt(" (first: T=%u tile=%u mode=%s handled=%d cfg=%u)", T, tile, nd::hc_mode_name(hm),
                                    int(h), cfg);
                    }
                }
            }
        }
    }
    check(bad == 0u && runs == 2u * nd::kV23NumTileCfgs * nd::kV23NumModes,
          "M=%u N=%u K=%u: %zu runs, each forced tile honoured and every output (y | hc_x | hc_mix_out) bitwise equal to "
          "BM 128, bad=%zu%s",
          M, N, K, runs, bad, first.c_str());
}

void t_declines(const WSet& W) {
    section("declines: false + OK, nothing written, no launch");
    const EnvSave s1(nd::kV23W4A4DenseDisableEnv);
    unsetenv(nd::kV23W4A4DenseDisableEnv);
    const uint32_t              M = 65u, N = W.n, K = W.k;
    const std::vector<uint16_t> xh = make_x(M, K, K + 8u, false);
    const Buf                   bx = buf_from(xh);
    const uint64_t              wsb = nd::nvfp4_dense_v23_workspace_bytes(M, K);
    const Buf                   ws  = sentinel_buf(wsb + 64u);
    const Buf                   by  = sentinel_buf(uint64_t(M) * N * 2u);
    const Buf                   bhc = sentinel_buf(uint64_t(M) * 4u * N * 2u);
    const Buf                   bij = make_buf(uint64_t(M) * 8u);
    nd::Nvfp4DenseV23Args       base = args_for(W, bx, M, K + 8u, ws, 2u);
    base.workspace                   = ws.at(0u, wsb);
    base.y                           = by.view();

    struct D {
        std::string           what;
        nd::Nvfp4DenseV23Args a;
    };
    std::vector<D> cases;
    auto           add = [&](const char* what, auto&& mut) {
        D d{what, base};
        mut(d.a);
        cases.push_back(std::move(d));
    };
    add("k % 64 != 0 (k = 96)", [](nd::Nvfp4DenseV23Args& a) { a.k = 96u; });
    add("n % 8 != 0 (n = 12)", [](nd::Nvfp4DenseV23Args& a) { a.n = 12u; });
    add("rows == 0", [](nd::Nvfp4DenseV23Args& a) { a.rows = 0u; });
    add("terms == 3", [](nd::Nvfp4DenseV23Args& a) { a.terms = 3u; });
    add("w not 16 B aligned", [&](nd::Nvfp4DenseV23Args& a) { a.w = W.w.at(8u, W.w.bytes() - 8u); });
    add("s_block not 4 B aligned", [&](nd::Nvfp4DenseV23Args& a) { a.s_block = W.sb.at(2u, W.sb.bytes() - 2u); });
    add("workspace too small", [&](nd::Nvfp4DenseV23Args& a) { a.workspace = ws.at(0u, wsb - 16u); });
    add("workspace not 16 B aligned", [&](nd::Nvfp4DenseV23Args& a) { a.workspace = ws.at(8u, wsb); });
    add("x_stride % 8 != 0", [](nd::Nvfp4DenseV23Args& a) { a.x_stride = a.k + 4u; });
    add("y_stride < n", [](nd::Nvfp4DenseV23Args& a) { a.y_stride = a.n - 8u; });
    add("y overlaps workspace", [&](nd::Nvfp4DenseV23Args& a) { a.y = ws.at(64u, uint64_t(M) * N * 2u); });
    add("hc_fuse with hc_count 3", [&](nd::Nvfp4DenseV23Args& a) {
        a.hc_fuse  = true;
        a.hc_count = 3u;
        a.hc_x     = bhc.view();
        a.hc_inj   = bij.view();
    });
    add("hc_mix n != 4 * d_model", [&](nd::Nvfp4DenseV23Args& a) {
        a.hc_mix_fuse    = true;
        a.hc_mix_count   = 4u;
        a.hc_mix_d_model = a.n / 4u + 8u;
        a.hc_mix_normed  = bhc.view();
        a.hc_mix_out     = bij.view();
    });
    add("x missing (not prequantized)", [](nd::Nvfp4DenseV23Args& a) { a.x = BufferView{}; });
    add("s_tensor view < 4 bytes", [&](nd::Nvfp4DenseV23Args& a) { a.s_tensor = W.st.at(0u, 2u); });

    size_t      bad = 0;
    std::string first;
    for (const D& d : cases) {
        const Counts before = counts();
        bool         h      = true;
        Status       e;
        (void)frame([&](CudaStream& cs) {
            h = nd::nvfp4_dense_gemm_v23(cs, d.a, &e);
            return Status::Ok();
        });
        const bool ok = !h && e.ok() && delta_is(before, 0u, -1) && all_bytes(ws, kSentinel) &&
                        all_bytes(by, kSentinel) && all_bytes(bhc, kSentinel);
        if (!ok) {
            ++bad;
            if (first.empty()) {
                first = " (first: " + d.what + ")";
            }
        }
    }
    check(bad == 0u, "%zu decline cases return false + OK with no launch and every buffer untouched, bad=%zu%s",
          cases.size(), bad, first.c_str());
}

void t_toggle_dispatch(const WSet& W) {
    section("live toggles through the dispatcher (STATOR_NO_V23_W4A4_DENSE, STATOR_V23_W4A4_TERMS)");
    const EnvSave  s1(nd::kV23W4A4DenseDisableEnv);
    const EnvSave  s2(nd::kV23W4A4TermsEnv);
    const uint32_t M = 65u, N = W.n, K = W.k;
    const Buf      bx  = buf_from(make_x(M, K, K, false));
    const Buf      ws  = sentinel_buf(nd::nvfp4_dense_v23_workspace_bytes(M, K));
    const uint64_t yb  = uint64_t(M) * N * 2u;
    const Buf      y   = sentinel_buf(yb);
    nd::Nvfp4DenseV23Args a = args_for(W, bx, M, K, ws, 0u);
    a.y                     = y.view();

    size_t bad = 0;
    for (const char* v : {"1", "true"}) {
        set_env(nd::kV23W4A4DenseDisableEnv, v);
        const Counts before = counts();
        Status       e;
        bool         h = true;
        (void)frame([&](CudaStream& cs) {
            h = nd::nvfp4_dense_gemm_v23(cs, a, &e);
            return Status::Ok();
        });
        bool hq = true;
        (void)frame([&](CudaStream& cs) {
            hq = nd::nvfp4_dense_quant_v23(cs, bx.view(), M, K, K, 0u, ws.view(), &e);
            return Status::Ok();
        });
        bad += (h || hq || !e.ok() || !delta_is(before, 0u, -1) || !all_bytes(y, kSentinel) ||
                !all_bytes(ws, kSentinel))
                   ? 1u
                   : 0u;
    }
    check(bad == 0u, "STATOR_NO_V23_W4A4_DENSE=1 / true: gemm + quant entry return false + OK, no launch, y / "
                     "workspace untouched (bad %zu)",
          bad);

    // Enabled spellings + TERMS selection (a.terms == 0 => env, explicit overrides env).
    auto run = [&](const char* dis, const char* terms_env, uint32_t terms, std::vector<uint8_t>* out,
                   uint32_t* used) -> bool {
        set_env(nd::kV23W4A4DenseDisableEnv, dis);
        set_env(nd::kV23W4A4TermsEnv, terms_env);
        nd::Nvfp4DenseV23Args b = a;
        b.terms                 = terms;
        std::memset(y.h(), kSentinel, size_t(yb));
        const bool h = gemm("toggle", b);
        nd::nvfp4_dense_v23_last_plan_for_test(nullptr, used);
        out->assign(y.h(), y.h() + yb);
        return h;
    };
    std::vector<uint8_t> e1, t1, e2, u2, g2, x2, z2;
    uint32_t             ue1 = 0, ut1 = 0, ue2 = 0, uu2 = 0, ug2 = 0, ux2 = 0, uz2 = 0;
    const bool           ok = run("0", "1", 0u, &e1, &ue1) && run(nullptr, "2", 1u, &t1, &ut1) &&
                    run("", "2", 0u, &e2, &ue2) && run(nullptr, nullptr, 0u, &u2, &uu2) &&
                    run("00", "7", 0u, &g2, &ug2) && run(nullptr, "1", 2u, &x2, &ux2) &&
                    run(nullptr, "12", 0u, &z2, &uz2);
    check(ok && ue1 == 1u && ut1 == 1u && ue2 == 2u && uu2 == 2u && ug2 == 2u && ux2 == 2u && uz2 == 2u &&
              e1 == t1 && e2 == u2 && e2 == g2 && e2 == x2 && e2 == z2 && e1 != e2,
          "enabled when unset / 0 / \"\" / 00; TERMS env 1 == explicit 1 (bitwise), env 2 == unset == \"7\" == \"12\" "
          "== explicit 2 overriding env 1 (bitwise), T1 != T2 (terms used: %u %u %u %u %u %u %u)",
          ue1, ut1, ue2, uu2, ug2, ux2, uz2);

    // Standalone quantizer (terms from env = 1) + prequantized GEMM with explicit terms 1 == the fused T1 result.
    set_env(nd::kV23W4A4DenseDisableEnv, nullptr);
    set_env(nd::kV23W4A4TermsEnv, "1");
    bool   hq = false;
    Status eq;
    (void)frame([&](CudaStream& cs) {
        hq = nd::nvfp4_dense_quant_v23(cs, bx.view(), M, K, 0u, 0u, ws.view(), &eq);
        return Status::Ok();
    });
    set_env(nd::kV23W4A4TermsEnv, "2");
    nd::Nvfp4DenseV23Args p = a;
    p.prequantized_x        = true;
    p.x                     = BufferView{};
    p.terms                 = 1u;
    std::memset(y.h(), kSentinel, size_t(yb));
    const Counts before = counts();
    const bool   hp     = gemm("prequantized", p);
    check(hq && eq.ok() && hp && delta_is(before, 0u, int(nd::HcMode::Plain)) &&
              std::memcmp(y.h(), e1.data(), size_t(yb)) == 0,
          "nvfp4_dense_quant_v23 (env T=1) + prequantized_x GEMM (x not read, no quant launch) bitwise == fused T1");
}

// =================================================================================================================
// (9) --bench
// =================================================================================================================
CudaBuffer dev_alloc(uint64_t bytes) {
    CudaBuffer   b;
    const Status st = g_gpu->dev->alloc_device(std::max<uint64_t>(bytes, 16u), 256u, &b);
    if (!st.ok()) {
        fatal("alloc_device", st.message.c_str());
    }
    return b;
}

template <typename T>
CudaBuffer dev_from(const std::vector<T>& v) {
    CudaBuffer  b  = dev_alloc(uint64_t(v.size()) * sizeof(T));
    CudaStream& s  = *g_gpu->stream;
    Status      st = s.copy_h2d_async(b.view(), v.data(), uint64_t(v.size()) * sizeof(T));
    if (st.ok()) {
        st = s.synchronize();
    }
    if (!st.ok()) {
        fatal("copy_h2d_async", st.message.c_str());
    }
    return b;
}

// Mean ms over `iters` back-to-back enqueues of fn() (after `warm` warmups), CUDA events on the test stream.
template <typename F>
double time_ms(F&& fn, int warm, int iters) {
    const cudaStream_t st = static_cast<cudaStream_t>(g_gpu->stream->raw_stream());
    for (int i = 0; i < warm; ++i) {
        fn();
    }
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    if (cudaEventCreate(&e0) != cudaSuccess || cudaEventCreate(&e1) != cudaSuccess ||
        cudaEventRecord(e0, st) != cudaSuccess) {
        fatal("cudaEvent", "create / record failed");
    }
    for (int i = 0; i < iters; ++i) {
        fn();
    }
    float ms = 0.0f;
    if (cudaEventRecord(e1, st) != cudaSuccess || cudaEventSynchronize(e1) != cudaSuccess ||
        cudaEventElapsedTime(&ms, e0, e1) != cudaSuccess) {
        fatal("cudaEvent", "record / synchronize / elapsed failed");
    }
    (void)cudaEventDestroy(e0);
    (void)cudaEventDestroy(e1);
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        fatal(cudaGetErrorName(ce), cudaGetErrorString(ce));
    }
    return double(ms) / double(iters);
}

void bench_shape(uint32_t M, uint32_t N, uint32_t K) {
    constexpr int kWarm = 5, kIters = 20;
    std::vector<uint16_t> xh(size_t(M) * K);
    for (uint16_t& v : xh) {
        v = f2bf(uni(-2.0f, 2.0f));
    }
    std::vector<uint8_t> w4(size_t(N) * K / 2u), sb4(size_t(N) * K / 16u), w8(size_t(N) * K);
    for (uint8_t& v : w4) {
        v = uint8_t(g_rng.next() >> 56);
    }
    for (uint8_t& v : sb4) {
        v = uint8_t(((5u + g_rng.below(5u)) << 3) | g_rng.below(8u));
    }
    for (uint8_t& v : w8) {
        v = uint8_t((g_rng.below(2u) << 7) | (g_rng.below(9u) << 3) | g_rng.below(8u)); // |v| <= 3.75, never NaN
    }
    std::vector<float> rs8(N);
    for (float& v : rs8) {
        v = uni(0.01f, 0.02f);
    }
    const CudaBuffer bx = dev_from(xh), bw4 = dev_from(w4), bsb4 = dev_from(sb4), bst = dev_from(std::vector<float>{0.5f});
    const CudaBuffer bw8 = dev_from(w8), brs8 = dev_from(rs8);
    const CudaBuffer ws  = dev_alloc(nd::nvfp4_dense_v23_workspace_bytes(M, K));
    const CudaBuffer y4  = dev_alloc(uint64_t(M) * N * 2u);
    const CudaBuffer xq  = dev_alloc(uint64_t(M) * K);
    const CudaBuffer xsc = dev_alloc(uint64_t(M) * 4u);
    const CudaBuffer y8  = dev_alloc(uint64_t(M) * N * 2u);
    CudaStream&      cs  = *g_gpu->stream;

    nd::Nvfp4DenseV23Args a;
    a.x         = bx.view();
    a.w         = bw4.view();
    a.s_block   = bsb4.view();
    a.s_tensor  = bst.view();
    a.workspace = ws.view();
    a.y         = y4.view();
    a.rows      = M;
    a.n         = N;
    a.k         = K;

    f8r::Fp8RowGemvArgs f;
    f.x         = bx.view();
    f.w         = bw8.view();
    f.row_scale = brs8.view();
    f.y         = y8.view();
    f.x_fp8     = xq.view();
    f.x_scale   = xsc.view();
    f.rows      = M;
    f.n         = N;
    f.k         = K;

    const double flops = 2.0 * double(M) * double(N) * double(K);
    const double mk = double(M) * K, nk = double(N) * K, mn = double(M) * N;
    struct Row {
        std::string name;
        double      ms;
        double      bytes;
    };
    std::vector<Row> rows;
    auto             add = [&](const std::string& name, bool handled, double ms, double bytes) {
        if (!handled) {
            std::printf("    %-44s declined (not handled / forced tile not resident)\n", name.c_str());
            return;
        }
        rows.push_back(Row{name, ms, bytes});
    };
    static constexpr const char* kTileVal[nd::kV23NumTileCfgs] = {"0", "1", "2"};
    static constexpr uint32_t    kTileBM[nd::kV23NumTileCfgs]  = {128u, 64u, 32u};
    for (uint32_t T = 1u; T <= 2u; ++T) {
        unsetenv(nd::kV23W4A4TileEnv); // auto selection
        nd::Nvfp4DenseV23Args b = a;
        b.terms                 = T;
        Status     e;
        const bool h = nd::nvfp4_dense_gemm_v23(cs, b, &e) && e.ok();
        (void)cs.synchronize();
        uint32_t auto_cfg = 9u;
        nd::nvfp4_dense_v23_last_plan_for_test(&auto_cfg, nullptr);
        const double ws_bytes = T * (mk / 2.0 + mk / 16.0) + 4.0 * M;
        const double w_bytes  = nk / 2.0 + nk / 16.0;
        double       ms_full = 0.0, ms_gemm = 0.0;
        nd::Nvfp4DenseV23Args p = b;
        p.prequantized_x        = true;
        if (h) {
            ms_full = time_ms([&] { (void)nd::nvfp4_dense_gemm_v23(cs, b, nullptr); }, kWarm, kIters);
            ms_gemm = time_ms([&] { (void)nd::nvfp4_dense_gemm_v23(cs, p, nullptr); }, kWarm, kIters);
        }
        const uint32_t abm = auto_cfg < nd::kV23NumTileCfgs ? kTileBM[auto_cfg] : 0u;
        add(fmt("v23 W4A4 T=%u quant+gemm [auto BM%u]", T, abm), h, ms_full,
            2.0 * mk + 2.0 * ws_bytes + w_bytes + 2.0 * mn);
        add(fmt("v23 W4A4 T=%u gemm prequantized [auto BM%u]", T, abm), h, ms_gemm, ws_bytes + w_bytes + 2.0 * mn);
        // Per-tile GEMM-only sweep (STATOR_V23_W4A4_TILE forced): calibration data for the tile-selection model.
        for (uint32_t tile = 0u; tile < nd::kV23NumTileCfgs; ++tile) {
            set_env(nd::kV23W4A4TileEnv, kTileVal[tile]);
            Status     et;
            const bool ht = h && nd::nvfp4_dense_gemm_v23(cs, p, &et) && et.ok();
            (void)cs.synchronize();
            uint32_t used = 9u;
            nd::nvfp4_dense_v23_last_plan_for_test(&used, nullptr);
            double ms = 0.0;
            if (ht && used == tile) {
                ms = time_ms([&] { (void)nd::nvfp4_dense_gemm_v23(cs, p, nullptr); }, kWarm, kIters);
            }
            add(fmt("v23 W4A4 T=%u gemm prequantized [BM%u]", T, kTileBM[tile]), ht && used == tile, ms,
                ws_bytes + w_bytes + 2.0 * mn);
        }
        unsetenv(nd::kV23W4A4TileEnv);
    }
    {
        Status       e;
        const bool   h        = f8r::fp8row_gemm_fused_v22(cs, f, &e) && e.ok();
        const double xq_bytes = mk + 4.0 * M;
        (void)cs.synchronize();
        double ms_full = 0.0, ms_gemm = 0.0;
        if (h) {
            ms_full = time_ms([&] { (void)f8r::fp8row_gemm_fused_v22(cs, f, nullptr); }, kWarm, kIters);
            f8r::Fp8RowGemvArgs p = f;
            p.prequantized_x      = true;
            ms_gemm = time_ms([&] { (void)f8r::fp8row_gemm_fused_v22(cs, p, nullptr); }, kWarm, kIters);
        }
        add("v22 FP8 fused quant+gemm", h, ms_full, 2.0 * mk + 2.0 * xq_bytes + nk + 4.0 * N + 2.0 * mn);
        add("v22 FP8 fused gemm (prequantized)", h, ms_gemm, xq_bytes + nk + 4.0 * N + 2.0 * mn);
    }
    double ref_full = 0.0, ref_gemm = 0.0;
    for (const Row& r : rows) {
        if (r.name == "v22 FP8 fused quant+gemm") {
            ref_full = r.ms;
        } else if (r.name == "v22 FP8 fused gemm (prequantized)") {
            ref_gemm = r.ms;
        }
    }
    std::printf("  [M=%u N=%u K=%u]  (%d warmup + %d timed reps, mean per call)\n", M, N, K, kWarm, kIters);
    std::printf("    %-44s %9s %9s %9s %12s\n", "path", "ms", "TFLOPS", "GB/s", "vs v22 FP8");
    for (const Row& r : rows) {
        const bool   gemm_only = r.name.find("prequantized") != std::string::npos;
        const double ref       = gemm_only ? ref_gemm : ref_full;
        std::printf("    %-44s %9.4f %9.2f %9.1f %11.3fx\n", r.name.c_str(), r.ms, flops / (r.ms * 1e-3) / 1e12,
                    r.bytes / (r.ms * 1e-3) / 1e9, (ref > 0.0 && r.ms > 0.0) ? ref / r.ms : 0.0);
    }
}

void t_bench() {
    section("bench: v23 W4A4 (T = 1, 2) vs fp8row_gemm_fused_v22 (CUDA events)");
    const EnvSave s1(nd::kV23W4A4DenseDisableEnv);
    const EnvSave s2(f8r::kFp8FusedMmaV22DisableEnv);
    const EnvSave s3(f8r::kTcDisableEnv);
    const EnvSave s4(nd::kV23W4A4TileEnv);
    unsetenv(nd::kV23W4A4DenseDisableEnv);
    unsetenv(f8r::kFp8FusedMmaV22DisableEnv);
    unsetenv(f8r::kTcDisableEnv);
    bench_shape(4096u, 4096u, 2048u);
    bench_shape(4096u, 256u, 8192u);
    std::printf("  (BN = 128 everywhere; BM128 = 2x4 warps of 64x32, BM64 = 2x4 of 32x32, BM32 = 1x4 of 32x32)\n");
}

bool parse_u64(const char* s, uint64_t* out) {
    char*                    end = nullptr;
    const unsigned long long v   = std::strtoull(s, &end, 0);
    if (end == s || *end != '\0') {
        return false;
    }
    *out = uint64_t(v);
    return true;
}

} // namespace

// =================================================================================================================
// main
// =================================================================================================================
int main(int argc, char** argv) {
    uint64_t seed  = kDefaultSeed;
    bool     bench = false;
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
        } else if (a == "--bench") {
            bench = true;
        } else if (a != "--gpu") {
            std::fprintf(stderr, "usage: %s [--seed <u64>] [--bench]   (or STATOR_PROP_SEED=<u64>)\n", argv[0]);
            return 2;
        }
    }
    g_seed  = seed;
    g_rng.s = seed;
    std::printf("=== stator Qwen4 v0.23 W4A4_DENSE property suite (tests/property/prop_nvfp4_dense_mma) ===\n");
    std::printf("seed = 0x%016" PRIx64 "  (reproduce: --seed 0x%016" PRIx64 " or STATOR_PROP_SEED)\n", seed, seed);

    // 1. Pure-CPU checks.
    t_env_cpu();

    // 2. Device probe: no device -> 77 unless a CPU check failed.
    int               n_dev = 0;
    const cudaError_t pe    = cudaGetDeviceCount(&n_dev);
    if (pe != cudaSuccess || n_dev == 0) {
        std::printf("\nSKIP: no CUDA device (%s, %d devices) -- GPU properties not run\n",
                    pe != cudaSuccess ? cudaGetErrorString(pe) : "cudaSuccess", n_dev);
        (void)cudaGetLastError();
        print_summary();
        return g_failures != 0 ? 1 : 77;
    }
    Gpu gpu;
    g_gpu     = &gpu;
    Status st = CudaDevice::create(&gpu.dev, 0);
    if (!st.ok() || gpu.dev == nullptr) {
        std::printf("\nSKIP: CudaDevice::create failed (%s) -- GPU properties not run\n", st.message.c_str());
        (void)cudaGetLastError();
        g_gpu = nullptr;
        print_summary();
        return g_failures != 0 ? 1 : 77;
    }
    st = CudaStream::create(*gpu.dev, &gpu.stream);
    if (!st.ok()) {
        check(false, "GPU setup (CudaStream::create): %s", st.message.c_str());
        g_gpu = nullptr;
        print_summary();
        return 1;
    }
    const stator::DeviceCapabilities& caps = gpu.dev->caps();
    std::printf("Device: %s (sm_%d%d, %u SMs)\n", caps.name.c_str(), caps.sm_major, caps.sm_minor, caps.sm_count);

    if (!nd::nvfp4_dense_v23_device_ok()) {
        std::printf("\nSKIP: sm_%d%d < sm_120 (no mxf4nvf4 mma.sync) -- W4A4 kernels not run\n", caps.sm_major,
                    caps.sm_minor);
    } else {
        // 3. GPU properties.
        t_attrs();
        std::vector<WSet> wsets;
        wsets.push_back(make_weights(2048u, 2048u));
        wsets.push_back(make_weights(256u, 8192u));
        wsets.push_back(make_weights(4096u, 2048u));
        wsets.push_back(make_weights(512u, 2048u));
        t_toggle_dispatch(wsets[3]);
        t_declines(wsets[3]);
        t_edges(wsets[3], wsets[0]);
        t_tiles(wsets[3]);
        t_shapes(wsets);
        if (bench) {
            t_bench();
        }
    }

    print_summary();
    std::printf("%s\n", g_failures == 0 ? "PASSED" : "FAILED");
    gpu.stream.reset();
    gpu.dev.reset();
    g_gpu = nullptr;
    return g_failures == 0 ? 0 : 1;
}
