// src/models/qwen4/kernels/qw4_fp8row_mma.cu — Qwen4 dense FP8_Row SM121 (`sm_121a`) cuBLASLt FP8 TN GEMM +
// activation quantizer + scaled epilogue (+ optional non-ftz HcWrite).
//
// Fast-math TU (`*_mma.cu`, CudaBlackwell.cmake: --use_fast_math). The HcWrite element update uses explicit non-.ftz
// inline PTX (`mul.rn.f32`, `add.rn.f32`) so it stays bitwise consistent with `qw4_hc_write`.
//
// Row-major -> column-major cuBLASLt FP8 TN mapping for raw_f32[rows, N] = x_fp8[rows, K] . W[N, K]^T:
//   W     row-major [N, K]    (ld K) == col-major [K, N]    (ld K) -> A, transa = CUBLAS_OP_T => op(A) = [N, K]
//   x_fp8 row-major [rows, K] (ld K) == col-major [K, rows] (ld K) -> B, transb = CUBLAS_OP_N => op(B) = [K, rows]
//   raw   row-major [rows, N] (ld N) == col-major [N, rows] (ld N) -> C = D, m = N, n = rows, k = K.
//
// v0.14 FP8_RAW_BF16 (rollback STATOR_NO_V14_FP8_RAW_BF16=1, re-read live on every call): for BF16 output with
// rows >= 32 the raw path asks cuBLASLt for a CUDA_R_16BF D (sm_121a microbench 191.8 vs 130.1 TFLOPS, half the
// epilogue bytes). D is `y` itself (ldc = y_stride, scaled in place by qw4_fp8row_epilogue_bf16_vec8) when y is 16B
// aligned, y_stride % 8 == 0 and y overlaps no GEMM operand / quant source / HcWrite buffer; otherwise D is the
// raw_f32 scratch reinterpreted as BF16 [rows, N] (ldc = N). The epilogue is y = rA(bf16(raw) * (x_scale * row_scale))
// (non-ftz mul.rn), i.e. one extra BF16 rounding of the raw accumulator vs the F32 path (<= ~1 BF16 ULP). F32 output,
// rows < 32 or the rollback flag keep the raw_f32 path bit-for-bit unchanged.
//
// v0.20.0 HC_EPI_V2 (rollback STATOR_NO_V20_HC_EPI_V2, re-read live; prefill rows >= 16 tensor-core paths only):
// qw4_bf16_to_fp8_row_v20 (warp-group per row, k <= 4096, <= 48 regs), qw4_hc_norm_quant_inj_v20 (all 4 streams
// hoisted, 4 vs 13 barriers, <= 80 regs), qw4_fp8row_epilogue_bf16_v20 (hc_fuse + Fp8RowGemvArgs::y_discard: V2<4>
// minus the dead y store, <= 80 regs), qw4_fp8row_epilogue_hc_mix_v20 (just-in-time L2 constants, <= 80 regs vs
// V2's 96). Every v20 kernel is one row per CTA with a launch-bounds register cap (no row blocking: v0.20.0's
// row-blocked variants doubled registers and lost occupancy). All live in this fast-math TU on purpose: they reuse
// the baseline kernels' exact per-element sequences (rsqrtf, `/ 448.0f`, qw4f_* inline-PTX mul.rn / add.rn,
// qw4f_quant4_ptx), so every output is BITWISE identical to the v0.19 kernels; an IEEE-strict TU would change x_scale / rs.

#include "qw4_fp8row_dispatch.hpp"

#include "qw4_common.cuh"

#include <cublasLt.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <tuple>
#include <utility>

namespace stator::qwen4::fp8row {

namespace {

namespace q4 = ::stator::qwen4::detail;

inline cudaStream_t as_stream(void* s) noexcept {
    return static_cast<cudaStream_t>(s);
}

inline Status bad(const char* msg) {
    return Status::Err(ErrorCode::InvalidArgument, msg);
}

inline bool fail(Status* err, Status st) {
    if (err != nullptr) {
        *err = std::move(st);
    }
    return false;
}

inline void reset(Status* err) {
    if (err != nullptr) {
        *err = Status::Ok();
    }
}

inline bool has(const BufferView& v, uint64_t bytes) noexcept {
    return v.valid() && v.size >= bytes;
}

inline uint32_t or_default(uint32_t v, uint32_t d) noexcept {
    return v != 0u ? v : d;
}

inline uint64_t span(uint32_t rows, uint32_t stride, uint32_t width, uint32_t elem) noexcept {
    return rows == 0u ? 0u : (uint64_t(rows - 1u) * stride + width) * elem;
}

// v0.14 FP8_RAW_BF16: CUDA_R_16BF cuBLASLt D for BF16 outputs with rows >= kRawBf16MinRows.
constexpr const char* kRawBf16DisableEnv = "STATOR_NO_V14_FP8_RAW_BF16";
constexpr uint32_t    kRawBf16MinRows    = 32u;

// Re-read live on every call (never cached) so the rollback flag can be toggled at runtime.
inline bool raw_bf16_enabled() noexcept {
    return !env_value_disables(std::getenv(kRawBf16DisableEnv));
}

// v0.19.0 FP8 epilogue V2 (qw4_fp8row_epilogue_bf16_vec8_v2 / qw4_fp8row_epilogue_hc_mix_vec8_v2). v0.18.0 spelling:
// set && != "0" disables (rollback to the v0.14 / v0.16 kernels); re-read live on every launch, BITWISE neutral.
constexpr const char* kFp8EpilogueV2DisableEnv = "STATOR_NO_V19_FP8_EPILOGUE_V2";
inline bool fp8_epilogue_v2_enabled() noexcept {
    const char* v = std::getenv(kFp8EpilogueV2DisableEnv);
    return v == nullptr || std::strcmp(v, "0") == 0;
}

// v0.20.0 HC_EPI_V2 (rollback STATOR_NO_V20_HC_EPI_V2, see hc_epi_v2_enabled()): host launch counters of the v0.20
// kernels (successful enqueues only), exposed to the property suite via fp8row_v20_launch_counts_for_test.
std::atomic<uint64_t> g_v20_epi_launches{0u};
std::atomic<uint64_t> g_v20_hnq_launches{0u};
std::atomic<uint64_t> g_v20_quant_launches{0u};
std::atomic<uint64_t> g_v20_mix_launches{0u};

// v0.22 FP8_FUSED_MMA host launch counters (final dispatches only; autotune timing reps are not counted), exposed via
// fp8row_v22_launch_counts_for_test.
std::atomic<uint64_t> g_v22_plain_launches{0u};
std::atomic<uint64_t> g_v22_hc_launches{0u};
std::atomic<uint64_t> g_v22_mix_launches{0u};

// Half-open byte ranges [a0, a1) and [b0, b1) overlap?
inline bool byte_ranges_overlap(const void* a, uint64_t a_bytes, const void* b, uint64_t b_bytes) noexcept {
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(a);
    const uintptr_t b0 = reinterpret_cast<uintptr_t>(b);
    return a_bytes != 0u && b_bytes != 0u && a0 < b0 + b_bytes && b0 < a0 + a_bytes;
}

// v0.17: STATOR_FP8_TUNE_LOG is an ENABLE flag (off by default): only an explicit truthy spelling turns it on, so
// "0" / "false" / "off" / "" / unset are all off. (Do not route through env_value_disables(): its name inverts intent.)
inline bool env_value_truthy(const char* v) noexcept {
    if (v == nullptr) {
        return false;
    }
    static constexpr const char* kTruthy[] = {"1", "true", "TRUE", "True", "yes", "YES", "Yes", "on", "ON", "On"};
    for (const char* s : kTruthy) {
        if (std::strcmp(v, s) == 0) {
            return true;
        }
    }
    return false;
}

inline bool tune_log_enabled() noexcept {
    return env_value_truthy(std::getenv(kFp8TuneLogEnv));
}

// True iff the byte ranges [a, a + a_bytes) and [b, b + b_bytes) intersect (empty / null ranges never overlap).
inline bool ranges_overlap(uint64_t a, uint64_t a_bytes, uint64_t b, uint64_t b_bytes) noexcept {
    if (a == 0u || b == 0u || a_bytes == 0u || b_bytes == 0u) {
        return false;
    }
    return a < b + b_bytes && b < a + a_bytes;
}

Status cuda_status(cudaError_t e, const char* what) {
    return Status::Err(ErrorCode::BackendError, std::string(what) + ": " + cudaGetErrorString(e));
}

Status last_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? Status::Ok() : cuda_status(e, what);
}

// last_launch + bump `counter` on success (v0.20 path-selection probe).
Status counted_launch(std::atomic<uint64_t>& counter, const char* what) {
    Status st = last_launch(what);
    if (st.ok()) {
        counter.fetch_add(1u, std::memory_order_relaxed);
    }
    return st;
}

// ---------------------------------------------------------------------------------------------------------------
// Non-ftz IEEE RN primitives (immune to --use_fast_math / --ftz=true).
// ---------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ float qw4f_add_rn(float a, float b) {
    float d;
    asm("add.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}

__device__ __forceinline__ float qw4f_mul_rn(float a, float b) {
    float d;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}

__device__ __forceinline__ uint16_t qw4f_hc_write_elem(uint16_t x_bits, float y, float inj) {
    const float t = q4::qw4_rA(qw4f_mul_rn(y, inj));
    return q4::qw4_f2bf(qw4f_add_rn(q4::qw4_bf2f(x_bits), t));
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_bf16_to_fp8_row: Grid(rows) x 256. Computes per-row absmax -> x_scale[r] = max(amax / 448, 1e-30) and
// quantises x[r, k] (stride x_stride) into dense x_fp8[r, k] (stride k) as e4m3(x * (1 / x_scale)).
// Single DRAM read: when the row is 16B-vector-loadable and k <= 8192 the BF16 row is cached in a 16 KiB SMEM tile
// (pass 1 absmax + fill, pass 2 reads SMEM). Larger k / unaligned rows fall back to global re-reads (never OOB).
// ---------------------------------------------------------------------------------------------------------------
constexpr uint32_t kQuantSmemVec = 1024u; // uint4 entries -> k <= 8192

__device__ __forceinline__ uint32_t qw4f_quant4(const float* v, float inv) {
    uint32_t o = 0u;
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        o |= (static_cast<uint32_t>(__nv_cvt_float_to_fp8(v[j] * inv, __NV_SATFINITE, __NV_E4M3)) & 0xFFu)
             << (8u * j);
    }
    return o;
}

__device__ __forceinline__ uint32_t qw4f_quant4_ptx(const float* v, float inv) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const float f0 = v[0] * inv;
    const float f1 = v[1] * inv;
    const float f2 = v[2] * inv;
    const float f3 = v[3] * inv;
    uint16_t    lo = 0u;
    uint16_t    hi = 0u;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(f0), "f"(f1));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(f2), "f"(f3));
    return uint32_t(lo) | (uint32_t(hi) << 16);
#else
    return qw4f_quant4(v, inv);
#endif
}

__global__ void qw4_bf16_to_fp8_row(const uint16_t* x, uint8_t* x_fp8, float* x_scale, uint32_t k,
                                    uint32_t x_stride) {
    __shared__ uint4 sx[kQuantSmemVec];
    __shared__ float red[8];
    const uint32_t   r    = blockIdx.x;
    const uint32_t   tid  = threadIdx.x;
    const uint32_t   sg   = tid >> 5;
    const uint32_t   lane = tid & 31u;
    const uint16_t*  xr   = x + uint64_t(r) * uint64_t(x_stride);
    uint8_t*         dst  = x_fp8 + uint64_t(r) * uint64_t(k);

    const bool     vec_x    = ((k & 7u) == 0u) && ((reinterpret_cast<uintptr_t>(xr) & 15u) == 0u);
    const uint32_t kv8      = k >> 3;
    const bool     use_smem = vec_x && (kv8 <= kQuantSmemVec);
    float          amax     = 0.0f;
    if (use_smem) {
        const uint4* x4 = reinterpret_cast<const uint4*>(xr);
        for (uint32_t c = tid; c < kv8; c += 256u) {
            const uint4 v = __ldg(&x4[c]);
            sx[c]         = v;
            float xf[8];
            q4::qw4_unpack8(v, xf);
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                amax = fmaxf(amax, fabsf(xf[j]));
            }
        }
    } else if (vec_x) {
        const uint4* x4 = reinterpret_cast<const uint4*>(xr);
        for (uint32_t c = tid; c < kv8; c += 256u) {
            float xf[8];
            q4::qw4_unpack8(__ldg(&x4[c]), xf);
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                amax = fmaxf(amax, fabsf(xf[j]));
            }
        }
    } else {
        for (uint32_t c = tid; c < k; c += 256u) {
            amax = fmaxf(amax, fabsf(q4::qw4_bf2f(xr[c])));
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(q4::kQw4FullMask, amax, off));
    }
    if (lane == 0u) {
        red[sg] = amax;
    }
    __syncthreads();

    float bmax = red[0];
#pragma unroll
    for (uint32_t i = 1u; i < 8u; ++i) {
        bmax = fmaxf(bmax, red[i]);
    }
    const float scale = fmaxf(bmax / 448.0f, 1.0e-30f);
    if (tid == 0u) {
        x_scale[r] = scale;
    }

    const float    inv   = __frcp_rn(scale); // pass 2 multiplies; never a division in the inner loop
    const uint32_t d_al  = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(dst) & 15u);
    if (use_smem) {
        if ((k & 15u) == 0u && d_al == 0u) {
            // 16B coalesced stores: each thread quantises 16 consecutive elements (two SMEM uint4).
            uint4*         d4   = reinterpret_cast<uint4*>(dst);
            const uint32_t kv16 = k >> 4;
            for (uint32_t c = tid; c < kv16; c += 256u) {
                float a[8];
                float b[8];
                q4::qw4_unpack8(sx[2u * c], a);
                q4::qw4_unpack8(sx[2u * c + 1u], b);
                d4[c] = make_uint4(qw4f_quant4(a, inv), qw4f_quant4(a + 4, inv), qw4f_quant4(b, inv),
                                   qw4f_quant4(b + 4, inv));
            }
        } else if ((d_al & 7u) == 0u) {
            uint2* d2 = reinterpret_cast<uint2*>(dst);
            for (uint32_t c = tid; c < kv8; c += 256u) {
                float a[8];
                q4::qw4_unpack8(sx[c], a);
                d2[c] = make_uint2(qw4f_quant4(a, inv), qw4f_quant4(a + 4, inv));
            }
        } else {
            for (uint32_t c = tid; c < kv8; c += 256u) {
                float a[8];
                q4::qw4_unpack8(sx[c], a);
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    dst[8u * c + j] = static_cast<uint8_t>(
                        __nv_cvt_float_to_fp8(a[j] * inv, __NV_SATFINITE, __NV_E4M3));
                }
            }
        }
    } else if (vec_x && ((d_al & 7u) == 0u)) {
        const uint4* x4 = reinterpret_cast<const uint4*>(xr);
        uint2*       d2 = reinterpret_cast<uint2*>(dst);
        for (uint32_t c = tid; c < kv8; c += 256u) {
            float a[8];
            q4::qw4_unpack8(__ldg(&x4[c]), a);
            d2[c] = make_uint2(qw4f_quant4(a, inv), qw4f_quant4(a + 4, inv));
        }
    } else {
        for (uint32_t c = tid; c < k; c += 256u) {
            dst[c] = static_cast<uint8_t>(
                __nv_cvt_float_to_fp8(q4::qw4_bf2f(xr[c]) * inv, __NV_SATFINITE, __NV_E4M3));
        }
    }
}

// Register-cached activation quantizer (0 B data SMEM, only 32 B reduction SMEM) for 16B-aligned rows with
// k % 8 == 0 and k <= 8192. Each of the 256 threads caches at most 4 uint4s in registers via __ldcs, reduces amax,
// and writes E4M3 via hardware cvt.rn.satfinite.e4m3x2.f32 + __stcs.
__launch_bounds__(256)
__global__ void qw4_bf16_to_fp8_row_reg(const uint16_t* x, uint8_t* x_fp8, float* x_scale, uint32_t k,
                                        uint32_t x_stride) {
    __shared__ float red[8];
    const uint32_t   r    = blockIdx.x;
    const uint32_t   tid  = threadIdx.x;
    const uint32_t   sg   = tid >> 5;
    const uint32_t   lane = tid & 31u;
    const uint16_t*  xr   = x + uint64_t(r) * uint64_t(x_stride);
    uint8_t*         dst  = x_fp8 + uint64_t(r) * uint64_t(k);

    const uint4*   x4        = reinterpret_cast<const uint4*>(xr);
    const uint32_t kv8       = k >> 3;
    const uint32_t d_al      = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(dst) & 15u);
    const bool     vec16_out = ((k & 15u) == 0u) && (d_al == 0u);

    uint4 regs[4] = {};
    float amax    = 0.0f;
    if (vec16_out) {
        const uint32_t kv16 = k >> 4;
#pragma unroll
        for (uint32_t i = 0u; i < 2u; ++i) {
            const uint32_t c16 = tid + 256u * i;
            if (c16 < kv16) {
                const uint4 v0      = __ldcs(&x4[2u * c16]);
                const uint4 v1      = __ldcs(&x4[2u * c16 + 1u]);
                regs[2u * i]        = v0;
                regs[2u * i + 1u]   = v1;
                float xf[8];
                q4::qw4_unpack8(v0, xf);
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    amax = fmaxf(amax, fabsf(xf[j]));
                }
                q4::qw4_unpack8(v1, xf);
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    amax = fmaxf(amax, fabsf(xf[j]));
                }
            }
        }
    } else {
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t c = tid + 256u * i;
            if (c < kv8) {
                const uint4 v = __ldcs(&x4[c]);
                regs[i]       = v;
                float xf[8];
                q4::qw4_unpack8(v, xf);
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    amax = fmaxf(amax, fabsf(xf[j]));
                }
            }
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(q4::kQw4FullMask, amax, off));
    }
    if (lane == 0u) {
        red[sg] = amax;
    }
    __syncthreads();

    float bmax = red[0];
#pragma unroll
    for (uint32_t i = 1u; i < 8u; ++i) {
        bmax = fmaxf(bmax, red[i]);
    }
    const float scale = fmaxf(bmax / 448.0f, 1.0e-30f);
    if (tid == 0u) {
        x_scale[r] = scale;
    }

    const float inv = __frcp_rn(scale);
    if (vec16_out) {
        uint4*         d4   = reinterpret_cast<uint4*>(dst);
        const uint32_t kv16 = k >> 4;
#pragma unroll
        for (uint32_t i = 0u; i < 2u; ++i) {
            const uint32_t c16 = tid + 256u * i;
            if (c16 < kv16) {
                float a[8];
                float b[8];
                q4::qw4_unpack8(regs[2u * i], a);
                q4::qw4_unpack8(regs[2u * i + 1u], b);
                __stcs(&d4[c16], make_uint4(qw4f_quant4_ptx(a, inv), qw4f_quant4_ptx(a + 4, inv),
                                            qw4f_quant4_ptx(b, inv), qw4f_quant4_ptx(b + 4, inv)));
            }
        }
    } else if ((d_al & 7u) == 0u) {
        uint2* d2 = reinterpret_cast<uint2*>(dst);
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t c = tid + 256u * i;
            if (c < kv8) {
                float a[8];
                q4::qw4_unpack8(regs[i], a);
                __stcs(&d2[c], make_uint2(qw4f_quant4_ptx(a, inv), qw4f_quant4_ptx(a + 4, inv)));
            }
        }
    } else {
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t c = tid + 256u * i;
            if (c < kv8) {
                float a[8];
                q4::qw4_unpack8(regs[i], a);
                const uint32_t q0  = qw4f_quant4_ptx(a, inv);
                const uint32_t q1  = qw4f_quant4_ptx(a + 4, inv);
                dst[8u * c + 0u]   = static_cast<uint8_t>(q0 & 0xFFu);
                dst[8u * c + 1u]   = static_cast<uint8_t>((q0 >> 8) & 0xFFu);
                dst[8u * c + 2u]   = static_cast<uint8_t>((q0 >> 16) & 0xFFu);
                dst[8u * c + 3u]   = static_cast<uint8_t>((q0 >> 24) & 0xFFu);
                dst[8u * c + 4u]   = static_cast<uint8_t>(q1 & 0xFFu);
                dst[8u * c + 5u]   = static_cast<uint8_t>((q1 >> 8) & 0xFFu);
                dst[8u * c + 6u]   = static_cast<uint8_t>((q1 >> 16) & 0xFFu);
                dst[8u * c + 7u]   = static_cast<uint8_t>((q1 >> 24) & 0xFFu);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// v0.20.0 HC_EPI_V2: qw4_bf16_to_fp8_row_v20<kG> -- register-cached activation quantizer with kG warps per row
// (kG = 1: k <= 1024, kG = 2: k <= 2048, kG = 4: k <= 4096), 256 threads = 8 / kG rows per CTA; k > 4096 stays on
// qw4_bf16_to_fp8_row_reg (whose 256 threads are all busy there).
// qw4_bf16_to_fp8_row_reg runs ONE 256-thread CTA per row: at k = 2048 its vec16 path leaves threads 128..255 idle
// (k = 256: 240 of 256 idle), and every row pays a __syncthreads + 8-way SMEM reduction. v20 keeps the lanes busy
// (lane li of a row group owns 8-element chunks c = li + 32 * kG * i, i < 4: per-warp 512 B coalesced 16B loads,
// 256 B coalesced 8B stores), x is read from DRAM exactly once (<= 4 uint4 = 16 data regs / lane, the same as _reg's
// 40-reg budget, __ldcs), kG = 1 needs no CTA barrier at all. __launch_bounds__(256, 5) caps it at 48 regs =>
// >= 5 CTAs / SM (v0.20.0's 8-chunk variant measured 82..84 regs / 3 CTAs).
// BITWISE == qw4_bf16_to_fp8_row_reg: amax = fmaxf over fabsf (NaN-dropping, -0 free => order independent), then the
// identical `fmaxf(amax / 448.0f, 1e-30f)`, `__frcp_rn` and per-element qw4f_quant4_ptx of the same fast-math TU.
// Requirements (host-checked, same as _reg): 16B-aligned rows (x_stride % 8 == 0), k % 8 == 0, k <= 1024 * kG.
// ---------------------------------------------------------------------------------------------------------------
constexpr uint32_t kV20QuantChunks = 4u;    // 8-element uint4 chunks cached per lane
constexpr uint32_t kV20QuantMaxK   = 4096u; // larger k => qw4_bf16_to_fp8_row_reg

template <uint32_t kG>
__launch_bounds__(256, 5)
__global__ void qw4_bf16_to_fp8_row_v20(const uint16_t* x, uint8_t* x_fp8, float* x_scale, uint32_t rows, uint32_t k,
                                        uint32_t x_stride) {
    static_assert(kG == 1u || kG == 2u || kG == 4u, "v20 quant: kG must be 1, 2 or 4 warps per row");
    constexpr uint32_t kRowsPerCta = 8u / kG;
    constexpr uint32_t kLanes      = 32u * kG;
    __shared__ float   red[8];
    const uint32_t     tid  = threadIdx.x;
    const uint32_t     sg   = tid >> 5;
    const uint32_t     lane = tid & 31u;
    const uint32_t     gi   = sg / kG;          // row slot inside the CTA
    const uint32_t     li   = tid - gi * kLanes; // lane index inside the row group
    const uint32_t     r    = blockIdx.x * kRowsPerCta + gi;
    const bool         live = r < rows;          // warp-uniform
    const uint32_t     kv8  = k >> 3;
    const uint4*       x4   = reinterpret_cast<const uint4*>(x + uint64_t(live ? r : 0u) * uint64_t(x_stride));

    uint4 regs[kV20QuantChunks];
    float amax = 0.0f;
#pragma unroll
    for (uint32_t i = 0u; i < kV20QuantChunks; ++i) {
        const uint32_t c = li + kLanes * i;
        regs[i]          = make_uint4(0u, 0u, 0u, 0u);
        if (live && c < kv8) {
            regs[i] = __ldcs(&x4[c]);
        }
    }
#pragma unroll
    for (uint32_t i = 0u; i < kV20QuantChunks; ++i) {
        // Zero-filled (dead) chunks contribute fabsf(0) = 0 <= amax: no effect on the row maximum.
        float xf[8];
        q4::qw4_unpack8(regs[i], xf);
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            amax = fmaxf(amax, fabsf(xf[j]));
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(q4::kQw4FullMask, amax, off));
    }
    if constexpr (kG > 1u) {
        if (lane == 0u) {
            red[sg] = amax;
        }
        __syncthreads(); // every warp (live or not) reaches this barrier
#pragma unroll
        for (uint32_t j = 0u; j < kG; ++j) {
            amax = fmaxf(amax, red[gi * kG + j]);
        }
    } else {
        (void)red;
        (void)lane;
    }
    if (!live) {
        return;
    }

    const float scale = fmaxf(amax / 448.0f, 1.0e-30f);
    if (li == 0u) {
        x_scale[r] = scale;
    }
    const float inv = __frcp_rn(scale);
    uint8_t*    dst = x_fp8 + uint64_t(r) * uint64_t(k);
    if ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u) { // k % 8 == 0 => uniform over the rows of one launch
        uint2* d2 = reinterpret_cast<uint2*>(dst);
#pragma unroll
        for (uint32_t i = 0u; i < kV20QuantChunks; ++i) {
            const uint32_t c = li + kLanes * i;
            if (c < kv8) {
                float a[8];
                q4::qw4_unpack8(regs[i], a);
                __stcs(&d2[c], make_uint2(qw4f_quant4_ptx(a, inv), qw4f_quant4_ptx(a + 4, inv)));
            }
        }
    } else {
#pragma unroll
        for (uint32_t i = 0u; i < kV20QuantChunks; ++i) {
            const uint32_t c = li + kLanes * i;
            if (c < kv8) {
                float a[8];
                q4::qw4_unpack8(regs[i], a);
                const uint32_t q0 = qw4f_quant4_ptx(a, inv);
                const uint32_t q1 = qw4f_quant4_ptx(a + 4, inv);
#pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    dst[8u * c + j]      = static_cast<uint8_t>((q0 >> (8u * j)) & 0xFFu);
                    dst[8u * c + 4u + j] = static_cast<uint8_t>((q1 >> (8u * j)) & 0xFFu);
                }
            }
        }
    }
}

Status launch_quant_v20(cudaStream_t st, const uint16_t* x, uint8_t* x_fp8, float* x_scale, uint32_t rows, uint32_t k,
                        uint32_t x_stride) {
    if (k <= 1024u) {
        qw4_bf16_to_fp8_row_v20<1u><<<dim3(q4::qw4_ceil_div(rows, 8u)), dim3(256), 0, st>>>(x, x_fp8, x_scale, rows, k,
                                                                                            x_stride);
    } else if (k <= 2048u) {
        qw4_bf16_to_fp8_row_v20<2u><<<dim3(q4::qw4_ceil_div(rows, 4u)), dim3(256), 0, st>>>(x, x_fp8, x_scale, rows, k,
                                                                                            x_stride);
    } else {
        qw4_bf16_to_fp8_row_v20<4u><<<dim3(q4::qw4_ceil_div(rows, 2u)), dim3(256), 0, st>>>(x, x_fp8, x_scale, rows, k,
                                                                                            x_stride);
    }
    return counted_launch(g_v20_quant_launches, "qw4_bf16_to_fp8_row_v20");
}

// v20 = hc_epi_v2_enabled() as read ONCE by the calling dispatcher entry (rows >= kMmaMinRows prefill only).
Status launch_quant(cudaStream_t st, const uint16_t* x, uint8_t* x_fp8, float* x_scale, uint32_t rows, uint32_t k,
                    uint32_t x_stride, bool v20 = false) {
    const bool reg_en   = !env_value_disables(std::getenv("STATOR_NO_V13_FP8_QUANT_REG"));
    const bool row_al16 = ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) && (rows == 1u || (x_stride & 7u) == 0u);
    if (reg_en && row_al16 && (k & 7u) == 0u && k <= 8192u) {
        if (v20 && rows >= kMmaMinRows && k <= kV20QuantMaxK) {
            return launch_quant_v20(st, x, x_fp8, x_scale, rows, k, x_stride);
        }
        qw4_bf16_to_fp8_row_reg<<<dim3(rows), dim3(256), 0, st>>>(x, x_fp8, x_scale, k, x_stride);
        return last_launch("qw4_bf16_to_fp8_row_reg");
    }
    qw4_bf16_to_fp8_row<<<dim3(rows), dim3(256), 0, st>>>(x, x_fp8, x_scale, k, x_stride);
    return last_launch("qw4_bf16_to_fp8_row");
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_fp8row_epilogue: Grid(ceil(n / 256), rows) x 256.
// Scales raw_f32[r, c] * x_scale[r] * row_scale[c], writes y[r, c] (BF16 or F32), and applies HcWrite if hc_fuse.
// ---------------------------------------------------------------------------------------------------------------
struct Qw4Fp8EpilogueParams {
    uint32_t rows;
    uint32_t n;
    uint32_t y_stride;
    uint32_t out_f32;
    uint32_t hc_fuse;
    uint32_t hc_count;
    uint32_t hc_row_stride;
    uint32_t inj_stride;
};

__device__ __forceinline__ void qw4f_hc_write_vec8(uint16_t* hc_x, const uint16_t* hc_inj, uint32_t r,
                                                   uint32_t t, uint32_t n, uint32_t hc_count, uint32_t hc_row_stride,
                                                   uint32_t inj_stride, uint4 yq) {
    float yv[8];
    q4::qw4_unpack8(yq, yv);
#pragma unroll 1
    for (uint32_t s = 0u; s < hc_count; ++s) {
        const float inj = q4::qw4_bf2f(__ldg(&hc_inj[uint64_t(r) * inj_stride + s]));
        uint4*      hp  = reinterpret_cast<uint4*>(hc_x + uint64_t(r) * hc_row_stride + uint64_t(s) * n +
                                              uint64_t(t) * 8u);
        const uint4 hq   = *hp;
        uint32_t    w[4] = {hq.x, hq.y, hq.z, hq.w};
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t lo = qw4f_hc_write_elem(static_cast<uint16_t>(w[j] & 0xFFFFu), yv[2u * j], inj);
            const uint32_t hi = qw4f_hc_write_elem(static_cast<uint16_t>(w[j] >> 16), yv[2u * j + 1u], inj);
            w[j]              = lo | (hi << 16);
        }
        *hp = make_uint4(w[0], w[1], w[2], w[3]);
    }
}

__global__ void qw4_fp8row_epilogue(const float* raw_f32, const float* x_scale, const float* row_scale, void* y,
                                    uint16_t* hc_x, const uint16_t* hc_inj, Qw4Fp8EpilogueParams p) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = blockIdx.y;
    if (c >= p.n || r >= p.rows) {
        return;
    }
    const float xs  = __ldg(&x_scale[r]);
    const float ws  = __ldg(&row_scale[c]);
    const float raw = raw_f32[uint64_t(r) * uint64_t(p.n) + c];
    const float val = qw4f_mul_rn(raw, qw4f_mul_rn(xs, ws));
    if (p.out_f32 != 0u) {
        reinterpret_cast<float*>(y)[uint64_t(r) * uint64_t(p.y_stride) + c] = val;
    } else {
        const uint16_t yb = q4::qw4_f2bf(val);
        reinterpret_cast<uint16_t*>(y)[uint64_t(r) * uint64_t(p.y_stride) + c] = yb;
        if (p.hc_fuse != 0u) {
            const float yv = q4::qw4_bf2f(yb);
#pragma unroll 1
            for (uint32_t s = 0u; s < p.hc_count; ++s) {
                const uint64_t xi  = uint64_t(r) * uint64_t(p.hc_row_stride) + uint64_t(s) * uint64_t(p.n) + c;
                const float    inj = q4::qw4_bf2f(__ldg(&hc_inj[uint64_t(r) * uint64_t(p.inj_stride) + s]));
                hc_x[xi] = qw4f_hc_write_elem(hc_x[xi], yv, inj);
            }
        }
    }
}

// 128 threads/block x 4 cols/thread = 512 cols/CTA: high SM occupancy across N=2048..8192 while streaming
// 16B raw_f32 reads (__ldcs) and 16B/8B y writes (__stcs) with non-.ftz rounding (0-bit == qw4_fp8row_epilogue).
__launch_bounds__(128)
__global__ void qw4_fp8row_epilogue_vec4(const float* raw_f32, const float* x_scale, const float* row_scale, void* y,
                                         uint16_t* hc_x, const uint16_t* hc_inj, Qw4Fp8EpilogueParams p) {
    const uint32_t c0 = (blockIdx.x * 128u + threadIdx.x) * 4u;
    const uint32_t r  = blockIdx.y;
    if (c0 >= p.n || r >= p.rows) {
        return;
    }
    const float  xs  = __ldg(&x_scale[r]);
    const float4 ws  = __ldg(reinterpret_cast<const float4*>(row_scale + c0));
    const float4 raw = __ldcs(reinterpret_cast<const float4*>(raw_f32 + uint64_t(r) * uint64_t(p.n) + c0));
    const float  v0  = qw4f_mul_rn(raw.x, qw4f_mul_rn(xs, ws.x));
    const float  v1  = qw4f_mul_rn(raw.y, qw4f_mul_rn(xs, ws.y));
    const float  v2  = qw4f_mul_rn(raw.z, qw4f_mul_rn(xs, ws.z));
    const float  v3  = qw4f_mul_rn(raw.w, qw4f_mul_rn(xs, ws.w));
    if (p.out_f32 != 0u) {
        __stcs(reinterpret_cast<float4*>(reinterpret_cast<float*>(y) + uint64_t(r) * uint64_t(p.y_stride) + c0),
               make_float4(v0, v1, v2, v3));
    } else {
        const uint16_t b0 = q4::qw4_f2bf(v0);
        const uint16_t b1 = q4::qw4_f2bf(v1);
        const uint16_t b2 = q4::qw4_f2bf(v2);
        const uint16_t b3 = q4::qw4_f2bf(v3);
        const uint2    y2 = make_uint2(uint32_t(b0) | (uint32_t(b1) << 16), uint32_t(b2) | (uint32_t(b3) << 16));
        __stcs(reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(y) + uint64_t(r) * uint64_t(p.y_stride) + c0),
               y2);
        if (p.hc_fuse != 0u) {
            const float yv0 = q4::qw4_bf2f(b0);
            const float yv1 = q4::qw4_bf2f(b1);
            const float yv2 = q4::qw4_bf2f(b2);
            const float yv3 = q4::qw4_bf2f(b3);
#pragma unroll 1
            for (uint32_t s = 0u; s < p.hc_count; ++s) {
                const float    inj = q4::qw4_bf2f(__ldg(&hc_inj[uint64_t(r) * uint64_t(p.inj_stride) + s]));
                uint2*         hp  = reinterpret_cast<uint2*>(hc_x + uint64_t(r) * uint64_t(p.hc_row_stride) +
                                                       uint64_t(s) * uint64_t(p.n) + c0);
                const uint2    hq  = *hp;
                const uint32_t h0  = qw4f_hc_write_elem(static_cast<uint16_t>(hq.x & 0xFFFFu), yv0, inj);
                const uint32_t h1  = qw4f_hc_write_elem(static_cast<uint16_t>(hq.x >> 16), yv1, inj);
                const uint32_t h2  = qw4f_hc_write_elem(static_cast<uint16_t>(hq.y & 0xFFFFu), yv2, inj);
                const uint32_t h3  = qw4f_hc_write_elem(static_cast<uint16_t>(hq.y >> 16), yv3, inj);
                *hp                = make_uint2(h0 | (h1 << 16), h2 | (h3 << 16));
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// v0.14 FP8_RAW_BF16 epilogues: raw_bf16[r, c] (ld raw_ld, CUDA_R_16BF cuBLASLt D) -> y[r, c] =
// rA(bf2f(raw) * (x_scale[r] * row_scale[c])) with the same non-ftz mul.rn order as qw4_fp8row_epilogue, + HcWrite.
// raw_bf16 may alias y exactly (in-place: raw_ld == y_stride, each thread reads its own columns before writing them).
// ---------------------------------------------------------------------------------------------------------------

// 128 threads x 8 BF16 cols = 1024 cols/CTA; Grid(ceil(n / 1024), rows). Requires n % 8 == 0, 16B-aligned raw / y /
// row_scale, raw_ld % 8 == 0, y_stride % 8 == 0 (and hc_x 16B-aligned, hc_row_stride % 8 == 0 when hc_fuse).
// Out-of-place: streaming __ldcs / __stcs. In-place (inplace != 0): plain 16B load / store so y stays L2-resident
// for the HcWrite / next consumer.
__launch_bounds__(128)
__global__ void qw4_fp8row_epilogue_bf16_vec8(const uint16_t* raw_bf16, const float* x_scale, const float* row_scale,
                                              uint16_t* y, uint16_t* hc_x, const uint16_t* hc_inj,
                                              Qw4Fp8EpilogueParams p, uint32_t raw_ld, uint32_t inplace) {
    const uint32_t t  = blockIdx.x * 128u + threadIdx.x;
    const uint32_t c0 = t * 8u;
    const uint32_t r  = blockIdx.y;
    if (c0 >= p.n || r >= p.rows) {
        return;
    }
    const uint4* rp = reinterpret_cast<const uint4*>(raw_bf16 + uint64_t(r) * uint64_t(raw_ld) + c0);
    uint4*       yp = reinterpret_cast<uint4*>(y + uint64_t(r) * uint64_t(p.y_stride) + c0);
    const uint4  rq = (inplace != 0u) ? *rp : __ldcs(rp);
    const float  xs = __ldg(&x_scale[r]);
    const float4 w0 = __ldg(reinterpret_cast<const float4*>(row_scale + c0));
    const float4 w1 = __ldg(reinterpret_cast<const float4*>(row_scale + c0 + 4u));
    float        rv[8];
    q4::qw4_unpack8(rq, rv);
    const float ws[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    uint32_t    o[4];
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        const uint32_t lo = q4::qw4_f2bf(qw4f_mul_rn(rv[2u * j], qw4f_mul_rn(xs, ws[2u * j])));
        const uint32_t hi = q4::qw4_f2bf(qw4f_mul_rn(rv[2u * j + 1u], qw4f_mul_rn(xs, ws[2u * j + 1u])));
        o[j]              = lo | (hi << 16);
    }
    const uint4 yq = make_uint4(o[0], o[1], o[2], o[3]);
    if (inplace != 0u) {
        *yp = yq;
    } else {
        __stcs(yp, yq);
    }
    if (p.hc_fuse != 0u) {
        qw4f_hc_write_vec8(hc_x, hc_inj, r, t, p.n, p.hc_count, p.hc_row_stride, p.inj_stride, yq);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// v0.16 P3b: qw4_fp8row_epilogue_hc_mix_vec8
// Fuses BF16 hw.up epilogue (`raw_bf16[r, s * D + c0..c0+7] * x_scale[r] * row_scale[s * D + c0..c0+7]`) with
// `qw4_hc_mix_vec8` (`acc = sum_s rA(rA(sigmoid(u)) * normed)`, `out = rA(acc / float(hc_count))`).
// 128 threads x 8 BF16 cols = 1024 cols/CTA; Grid(ceil((D/8) / 128), rows) x 128.
// ---------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ float qw4f_sigmoid_rn(float x) {
    return __fdiv_rn(1.0f, qw4f_add_rn(1.0f, expf(-x)));
}

// v0.17 HC_DROP_NORMED: the exact per-element normed recompute of qw4_hc_norm_quant_inj (non-ftz PTX mul.rn / add.rn
// only, so --use_fast_math can neither flush subnormals nor contract): f2bf(mul_rn(mul_rn(x, rs), add_rn(1, w))).
__device__ __forceinline__ uint16_t qw4f_hc_normed_elem(float x, float rs, float w) {
    return q4::qw4_f2bf(qw4f_mul_rn(qw4f_mul_rn(x, rs), qw4f_add_rn(1.0f, w)));
}

// kFromRs = false: normed BF16 [rows, n_tot] is read (v0.16). kFromRs = true (v0.17 HC_DROP_NORMED): normed is
// recomputed bitwise from hx BF16 [rows, n_tot], hrs F32 [rows, hc_count] and hwn BF16 [n_tot]; `normed` is unused.
template <bool kFromRs = false>
__launch_bounds__(128)
__global__ void qw4_fp8row_epilogue_hc_mix_vec8(const uint16_t* raw_bf16, const float* x_scale, const float* row_scale,
                                                const uint16_t* normed, uint16_t* out, uint32_t rows, uint32_t d_model,
                                                uint32_t hc_count, const uint16_t* hx, const float* hrs,
                                                const uint16_t* hwn) {
    const uint32_t t  = blockIdx.x * 128u + threadIdx.x;
    const uint32_t c0 = t * 8u;
    const uint32_t r  = blockIdx.y;
    if (c0 >= d_model || r >= rows) {
        return;
    }
    const uint32_t n_tot = hc_count * d_model;
    const float    xs    = __ldg(&x_scale[r]);
    float          acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t s = 0u; s < hc_count; ++s) {
        const uint32_t col = s * d_model + c0;
        const uint4    rq  = __ldcs(reinterpret_cast<const uint4*>(raw_bf16 + uint64_t(r) * n_tot + col));
        const float4   w0  = __ldg(reinterpret_cast<const float4*>(row_scale + col));
        const float4   w1  = __ldg(reinterpret_cast<const float4*>(row_scale + col + 4u));
        float          rv[8], nf[8];
        q4::qw4_unpack8(rq, rv);
        if constexpr (kFromRs) {
            (void)normed;
            const uint4 x4  = __ldcs(reinterpret_cast<const uint4*>(hx + uint64_t(r) * n_tot + col));
            const uint4 wn4 = __ldg(reinterpret_cast<const uint4*>(hwn + col));
            const float rsv = __ldg(&hrs[uint64_t(r) * hc_count + s]);
            float       xf[8], wf[8];
            q4::qw4_unpack8(x4, xf);
            q4::qw4_unpack8(wn4, wf);
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                nf[j] = q4::qw4_bf2f(qw4f_hc_normed_elem(xf[j], rsv, wf[j]));
            }
        } else {
            (void)hx;
            (void)hrs;
            (void)hwn;
            const uint4 n4 = __ldcs(reinterpret_cast<const uint4*>(normed + uint64_t(r) * n_tot + col));
            q4::qw4_unpack8(n4, nf);
        }
        const float ws[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const float u  = q4::qw4_rA(qw4f_mul_rn(rv[j], qw4f_mul_rn(xs, ws[j])));
            const float m  = q4::qw4_rA(qw4f_sigmoid_rn(u));
            const float pv = q4::qw4_rA(qw4f_mul_rn(m, nf[j]));
            acc[j]         = qw4f_add_rn(acc[j], pv);
        }
    }
    const float hc_f = float(hc_count);
    uint16_t    ob[8];
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        ob[j] = q4::qw4_f2bf(__fdiv_rn(acc[j], hc_f));
    }
    const uint4 out4 = make_uint4(uint32_t(ob[0]) | (uint32_t(ob[1]) << 16), uint32_t(ob[2]) | (uint32_t(ob[3]) << 16),
                                  uint32_t(ob[4]) | (uint32_t(ob[5]) << 16), uint32_t(ob[6]) | (uint32_t(ob[7]) << 16));
    __stcs(reinterpret_cast<uint4*>(out + uint64_t(r) * d_model + c0), out4);
}

// ---------------------------------------------------------------------------------------------------------------
// v0.19.0 FP8 epilogue V2 (rollback STATOR_NO_V19_FP8_EPILOGUE_V2: set && != "0" => the v0.14 / v0.16 kernels above).
// Memory-latency bound kernels: V2 changes only WHEN loads are issued and how many 16-B vectors a thread owns, never
// the per-element op sequence, so outputs are BITWISE identical to the rollback kernels:
//   * qw4_fp8row_epilogue_bf16_vec8_v2<kHc>: each thread owns 2 vectors (cols t * 8 and t * 8 + 1024 of a 2048-col
//     CTA span, coalesced per vector) and issues BOTH raw loads, the 4 row_scale float4s and (kHc = 4) all 8 hc_x
//     vectors + 4 hc_inj scalars before any math (the rollback RMWs hc_x one stream at a time: 4 dependent DRAM round
//     trips per vector). kHc = 0: no HcWrite; kHc = 4: hc_fuse with hc_count == 4 and hc_x NOT overlapping y / raw
//     (host-checked, required to hoist the hc_x loads above the y store). Grid(ceil(n / 2048), rows) x 128.
//   * qw4_fp8row_epilogue_hc_mix_vec8_v2<kFromRs>: hc_count == 4 fully unrolled; every stream's raw / row_scale /
//     normed (or hx / hwn / hrs) loads are issued before the first sigmoid, then accumulated in ascending s exactly as
//     the rollback. Same grid as the rollback.
// ---------------------------------------------------------------------------------------------------------------
template <uint32_t kHc>
__launch_bounds__(128)
__global__ void qw4_fp8row_epilogue_bf16_vec8_v2(const uint16_t* raw_bf16, const float* x_scale,
                                                 const float* row_scale, uint16_t* y, uint16_t* hc_x,
                                                 const uint16_t* hc_inj, Qw4Fp8EpilogueParams p, uint32_t raw_ld,
                                                 uint32_t inplace) {
    static_assert(kHc == 0u || kHc == 4u, "V2 BF16 epilogue: kHc must be 0 (no HcWrite) or 4");
    constexpr uint32_t kV  = 2u;
    constexpr uint32_t kHs = (kHc == 0u) ? 1u : kHc;
    const uint32_t     r   = blockIdx.y;
    if (r >= p.rows) {
        return; // block-uniform
    }
    const float xs = __ldg(&x_scale[r]);
    uint32_t    tv[kV];
    bool        ok[kV];
    uint4       rq[kV];
    float4      w0[kV], w1[kV];
#pragma unroll
    for (uint32_t v = 0u; v < kV; ++v) {
        tv[v] = blockIdx.x * (128u * kV) + v * 128u + threadIdx.x;
        ok[v] = tv[v] * 8u < p.n;
        rq[v] = make_uint4(0u, 0u, 0u, 0u);
        w0[v] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        w1[v] = w0[v];
        if (ok[v]) {
            const uint32_t c0 = tv[v] * 8u;
            const uint4*   rp = reinterpret_cast<const uint4*>(raw_bf16 + uint64_t(r) * uint64_t(raw_ld) + c0);
            rq[v]             = (inplace != 0u) ? *rp : __ldcs(rp);
            w0[v]             = __ldg(reinterpret_cast<const float4*>(row_scale + c0));
            w1[v]             = __ldg(reinterpret_cast<const float4*>(row_scale + c0 + 4u));
        }
    }
    [[maybe_unused]] uint4 hq[kV][kHs];
    [[maybe_unused]] float inj[kHs];
    if constexpr (kHc != 0u) {
#pragma unroll
        for (uint32_t s = 0u; s < kHc; ++s) {
            inj[s] = q4::qw4_bf2f(__ldg(&hc_inj[uint64_t(r) * p.inj_stride + s]));
        }
#pragma unroll
        for (uint32_t v = 0u; v < kV; ++v) {
#pragma unroll
            for (uint32_t s = 0u; s < kHc; ++s) {
                hq[v][s] = ok[v] ? *reinterpret_cast<const uint4*>(hc_x + uint64_t(r) * p.hc_row_stride +
                                                                   uint64_t(s) * p.n + uint64_t(tv[v]) * 8u)
                                 : make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }
#pragma unroll
    for (uint32_t v = 0u; v < kV; ++v) {
        if (!ok[v]) {
            continue;
        }
        const uint32_t c0 = tv[v] * 8u;
        float          rv[8];
        q4::qw4_unpack8(rq[v], rv);
        const float ws[8] = {w0[v].x, w0[v].y, w0[v].z, w0[v].w, w1[v].x, w1[v].y, w1[v].z, w1[v].w};
        uint32_t    o[4];
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t lo = q4::qw4_f2bf(qw4f_mul_rn(rv[2u * j], qw4f_mul_rn(xs, ws[2u * j])));
            const uint32_t hi = q4::qw4_f2bf(qw4f_mul_rn(rv[2u * j + 1u], qw4f_mul_rn(xs, ws[2u * j + 1u])));
            o[j]              = lo | (hi << 16);
        }
        const uint4 yq = make_uint4(o[0], o[1], o[2], o[3]);
        uint4*      yp = reinterpret_cast<uint4*>(y + uint64_t(r) * uint64_t(p.y_stride) + c0);
        if (inplace != 0u) {
            *yp = yq;
        } else {
            __stcs(yp, yq);
        }
        if constexpr (kHc != 0u) {
            float yv[8];
            q4::qw4_unpack8(yq, yv);
#pragma unroll
            for (uint32_t s = 0u; s < kHc; ++s) {
                uint32_t w[4] = {hq[v][s].x, hq[v][s].y, hq[v][s].z, hq[v][s].w};
#pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const uint32_t lo = qw4f_hc_write_elem(static_cast<uint16_t>(w[j] & 0xFFFFu), yv[2u * j], inj[s]);
                    const uint32_t hi = qw4f_hc_write_elem(static_cast<uint16_t>(w[j] >> 16), yv[2u * j + 1u], inj[s]);
                    w[j]              = lo | (hi << 16);
                }
                *reinterpret_cast<uint4*>(hc_x + uint64_t(r) * p.hc_row_stride + uint64_t(s) * p.n + c0) =
                    make_uint4(w[0], w[1], w[2], w[3]);
            }
        }
    }
}

template <bool kFromRs = false>
__launch_bounds__(128)
__global__ void qw4_fp8row_epilogue_hc_mix_vec8_v2(const uint16_t* raw_bf16, const float* x_scale,
                                                   const float* row_scale, const uint16_t* normed, uint16_t* out,
                                                   uint32_t rows, uint32_t d_model, const uint16_t* hx,
                                                   const float* hrs, const uint16_t* hwn) {
    constexpr uint32_t kHc = 4u;
    const uint32_t     t   = blockIdx.x * 128u + threadIdx.x;
    const uint32_t     c0  = t * 8u;
    const uint32_t     r   = blockIdx.y;
    if (c0 >= d_model || r >= rows) {
        return;
    }
    const uint32_t n_tot = kHc * d_model;
    const float    xs    = __ldg(&x_scale[r]);
    uint4          rq[kHc], q4v[kHc];
    float4         w0[kHc], w1[kHc];
    [[maybe_unused]] uint4 wn4[kHc];
    [[maybe_unused]] float rsv[kHc];
#pragma unroll
    for (uint32_t s = 0u; s < kHc; ++s) {
        const uint32_t col = s * d_model + c0;
        rq[s]              = __ldcs(reinterpret_cast<const uint4*>(raw_bf16 + uint64_t(r) * n_tot + col));
        w0[s]              = __ldg(reinterpret_cast<const float4*>(row_scale + col));
        w1[s]              = __ldg(reinterpret_cast<const float4*>(row_scale + col + 4u));
        if constexpr (kFromRs) {
            q4v[s] = __ldcs(reinterpret_cast<const uint4*>(hx + uint64_t(r) * n_tot + col));
            wn4[s] = __ldg(reinterpret_cast<const uint4*>(hwn + col));
            rsv[s] = __ldg(&hrs[uint64_t(r) * kHc + s]);
        } else {
            q4v[s] = __ldcs(reinterpret_cast<const uint4*>(normed + uint64_t(r) * n_tot + col));
        }
    }
    if constexpr (kFromRs) {
        (void)normed;
    } else {
        (void)hx;
        (void)hrs;
        (void)hwn;
    }
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (uint32_t s = 0u; s < kHc; ++s) {
        float rv[8], nf[8];
        q4::qw4_unpack8(rq[s], rv);
        if constexpr (kFromRs) {
            float xf[8], wf[8];
            q4::qw4_unpack8(q4v[s], xf);
            q4::qw4_unpack8(wn4[s], wf);
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                nf[j] = q4::qw4_bf2f(qw4f_hc_normed_elem(xf[j], rsv[s], wf[j]));
            }
        } else {
            q4::qw4_unpack8(q4v[s], nf);
        }
        const float ws[8] = {w0[s].x, w0[s].y, w0[s].z, w0[s].w, w1[s].x, w1[s].y, w1[s].z, w1[s].w};
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const float u  = q4::qw4_rA(qw4f_mul_rn(rv[j], qw4f_mul_rn(xs, ws[j])));
            const float m  = q4::qw4_rA(qw4f_sigmoid_rn(u));
            const float pv = q4::qw4_rA(qw4f_mul_rn(m, nf[j]));
            acc[j]         = qw4f_add_rn(acc[j], pv);
        }
    }
    const float hc_f = float(kHc);
    uint16_t    ob[8];
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        ob[j] = q4::qw4_f2bf(__fdiv_rn(acc[j], hc_f));
    }
    const uint4 out4 = make_uint4(uint32_t(ob[0]) | (uint32_t(ob[1]) << 16), uint32_t(ob[2]) | (uint32_t(ob[3]) << 16),
                                  uint32_t(ob[4]) | (uint32_t(ob[5]) << 16), uint32_t(ob[6]) | (uint32_t(ob[7]) << 16));
    __stcs(reinterpret_cast<uint4*>(out + uint64_t(r) * d_model + c0), out4);
}

// ---------------------------------------------------------------------------------------------------------------
// v0.20.0 HC_EPI_V2: qw4_fp8row_epilogue_bf16_v20 (rollback STATOR_NO_V20_HC_EPI_V2 => vec8_v2<4> + y store).
// hc_fuse (hc_count == 4) BF16 epilogue for a caller-DISCARDED y (Fp8RowGemvArgs::y_discard; Prompt sc.y, which no
// kernel ever reads): exactly the V2<4> one-row-per-CTA structure (2 x 16B vectors per thread, every raw / row_scale /
// hc_x / hc_inj load issued before any math) minus the dead BF16 y store => -rows * n * 2 DRAM write bytes per call
// (128 MiB per o_proj / out_proj at 32K rows, ~5 GiB per 32K prefill) at no occupancy cost (one fewer live address /
// store; __launch_bounds__(128, 6) caps it at 80 regs => >= 6 CTAs / SM). No HcWrite or y-kept cases run the
// unchanged V2 kernels (v0.20.0 measured row-blocked variants: 36 -> 70 / 72 -> 114 regs, an occupancy loss).
// Per element the op sequence is V2's verbatim (f2bf(mul.rn(raw, mul.rn(xs, ws))) -> HcWrite through
// qw4f_hc_write_elem in ascending s), so hc_x is BITWISE identical. Same preconditions as V2<4> (n % 8 == 0, 16B
// raw / row_scale / hc_x, raw_ld / hc_row_stride % 8 == 0, hc_x disjoint from y / raw). Grid(ceil(n / 2048), rows).
// ---------------------------------------------------------------------------------------------------------------

// y8 = f2bf(mul.rn(raw, mul.rn(xs, ws[j]))) for 8 packed BF16 raw values: the exact V2 element sequence.
__device__ __forceinline__ uint4 qw4f_epi_scale8(uint4 rq, float xs, const float* ws) {
    float rv[8];
    q4::qw4_unpack8(rq, rv);
    uint32_t o[4];
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        const uint32_t lo = q4::qw4_f2bf(qw4f_mul_rn(rv[2u * j], qw4f_mul_rn(xs, ws[2u * j])));
        const uint32_t hi = q4::qw4_f2bf(qw4f_mul_rn(rv[2u * j + 1u], qw4f_mul_rn(xs, ws[2u * j + 1u])));
        o[j]              = lo | (hi << 16);
    }
    return make_uint4(o[0], o[1], o[2], o[3]);
}

__launch_bounds__(128, 6)
__global__ void qw4_fp8row_epilogue_bf16_v20(const uint16_t* raw_bf16, const float* x_scale, const float* row_scale,
                                             const uint16_t* hc_inj, uint16_t* hc_x, Qw4Fp8EpilogueParams p,
                                             uint32_t raw_ld, uint32_t inplace) {
    constexpr uint32_t kV  = 2u;
    constexpr uint32_t kHc = 4u;
    const uint32_t     r   = blockIdx.y;
    if (r >= p.rows) {
        return; // block-uniform
    }
    const float xs = __ldg(&x_scale[r]);
    uint32_t    c0[kV];
    bool        ok[kV];
    uint4       rq[kV];
    float4      w0[kV], w1[kV];
#pragma unroll
    for (uint32_t v = 0u; v < kV; ++v) {
        c0[v] = (blockIdx.x * (128u * kV) + v * 128u + threadIdx.x) * 8u;
        ok[v] = c0[v] < p.n;
        rq[v] = make_uint4(0u, 0u, 0u, 0u);
        w0[v] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        w1[v] = w0[v];
        if (ok[v]) {
            const uint4* rp = reinterpret_cast<const uint4*>(raw_bf16 + uint64_t(r) * uint64_t(raw_ld) + c0[v]);
            rq[v]           = (inplace != 0u) ? *rp : __ldcs(rp);
            w0[v]           = __ldg(reinterpret_cast<const float4*>(row_scale + c0[v]));
            w1[v]           = __ldg(reinterpret_cast<const float4*>(row_scale + c0[v] + 4u));
        }
    }
    float inj[kHc];
#pragma unroll
    for (uint32_t s = 0u; s < kHc; ++s) {
        inj[s] = q4::qw4_bf2f(__ldg(&hc_inj[uint64_t(r) * p.inj_stride + s]));
    }
    uint4 hq[kV][kHc];
#pragma unroll
    for (uint32_t v = 0u; v < kV; ++v) {
#pragma unroll
        for (uint32_t s = 0u; s < kHc; ++s) {
            hq[v][s] = ok[v] ? *reinterpret_cast<const uint4*>(hc_x + uint64_t(r) * p.hc_row_stride +
                                                               uint64_t(s) * p.n + c0[v])
                             : make_uint4(0u, 0u, 0u, 0u);
        }
    }
#pragma unroll
    for (uint32_t v = 0u; v < kV; ++v) {
        if (!ok[v]) {
            continue;
        }
        const float ws[8] = {w0[v].x, w0[v].y, w0[v].z, w0[v].w, w1[v].x, w1[v].y, w1[v].z, w1[v].w};
        float       yv[8];
        q4::qw4_unpack8(qw4f_epi_scale8(rq[v], xs, ws), yv); // == bf2f(y) of V2; the y store itself is elided
#pragma unroll
        for (uint32_t s = 0u; s < kHc; ++s) {
            uint32_t w[4] = {hq[v][s].x, hq[v][s].y, hq[v][s].z, hq[v][s].w};
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t lo = qw4f_hc_write_elem(static_cast<uint16_t>(w[j] & 0xFFFFu), yv[2u * j], inj[s]);
                const uint32_t hi = qw4f_hc_write_elem(static_cast<uint16_t>(w[j] >> 16), yv[2u * j + 1u], inj[s]);
                w[j]              = lo | (hi << 16);
            }
            *reinterpret_cast<uint4*>(hc_x + uint64_t(r) * p.hc_row_stride + uint64_t(s) * p.n + c0[v]) =
                make_uint4(w[0], w[1], w[2], w[3]);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// v0.20.0 HC_EPI_V2: qw4_fp8row_epilogue_hc_mix_v20<kFromRs> (rollback STATOR_NO_V20_HC_EPI_V2 => the V2 kernel).
// Register-lean hw.up + hc_mix epilogue (same grid / 128-thread CTA / 8 cols per thread as V2). V2 holds every
// stream's raw, hx (or normed), 2 x float4 row_scale and w_norm in registers at once (~84 load regs -> 96 regs ->
// 5 CTAs / SM). v20 keeps only the DRAM streams in flight up front (4 x raw + 4 x hx / normed uint4 = 32 regs + 4 rs)
// and fetches the L2-resident row_scale / w_norm of stream s right before consuming it; elements are extracted from
// the packed words one at a time (no 8-float unpack arrays). __launch_bounds__(128, 6) caps it at 80 regs (~67 live
// estimated) => 6 CTAs / SM (+20% resident warps over V2). Per element the sequence u = rA(mul.rn(raw, mul.rn(xs,
// ws))), m = rA(sigmoid_rn(u)), normed via qw4f_hc_normed_elem, acc = add.rn(acc, rA(mul.rn(m, normed))) in
// ascending s, out = f2bf(div.rn(acc, 4)) is V2's verbatim => out is BITWISE identical. hc_count == 4 only.
// Grid(ceil((D / 8) / 128), rows) x 128.
// ---------------------------------------------------------------------------------------------------------------

// Element j (compile-time after unrolling) of 8 BF16 packed in a uint4, exactly as qw4_unpack8 decodes it.
__device__ __forceinline__ float qw4f_bf16_at(uint4 q, uint32_t j) {
    const uint32_t w = (j < 2u) ? q.x : (j < 4u) ? q.y : (j < 6u) ? q.z : q.w;
    return ((j & 1u) != 0u) ? __uint_as_float(w & 0xFFFF0000u) : __uint_as_float(w << 16);
}

template <bool kFromRs>
__launch_bounds__(128, 6)
__global__ void qw4_fp8row_epilogue_hc_mix_v20(const uint16_t* raw_bf16, const float* x_scale, const float* row_scale,
                                               const uint16_t* normed, uint16_t* out, uint32_t rows, uint32_t d_model,
                                               const uint16_t* hx, const float* hrs, const uint16_t* hwn) {
    constexpr uint32_t kHc = 4u;
    const uint32_t     t   = blockIdx.x * 128u + threadIdx.x;
    const uint32_t     c0  = t * 8u;
    const uint32_t     r   = blockIdx.y;
    if (c0 >= d_model || r >= rows) {
        return;
    }
    const uint32_t n_tot = kHc * d_model;
    if constexpr (kFromRs) {
        (void)normed;
    } else {
        (void)hx;
        (void)hrs;
        (void)hwn;
    }
    // DRAM streams of all 4 HC streams in flight before any math (V2's latency hiding, 32 + 4 regs).
    uint4 rq[kHc], q4v[kHc];
    [[maybe_unused]] float rsv[kHc];
#pragma unroll
    for (uint32_t s = 0u; s < kHc; ++s) {
        const uint32_t col = s * d_model + c0;
        rq[s]              = __ldcs(reinterpret_cast<const uint4*>(raw_bf16 + uint64_t(r) * n_tot + col));
        if constexpr (kFromRs) {
            q4v[s] = __ldcs(reinterpret_cast<const uint4*>(hx + uint64_t(r) * n_tot + col));
            rsv[s] = __ldg(&hrs[uint64_t(r) * kHc + s]);
        } else {
            q4v[s] = __ldcs(reinterpret_cast<const uint4*>(normed + uint64_t(r) * n_tot + col));
        }
    }
    const float xs     = __ldg(&x_scale[r]);
    float       acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (uint32_t s = 0u; s < kHc; ++s) {
        const uint32_t col = s * d_model + c0;
        // L2-resident per-column constants of stream s, fetched just-in-time (short live ranges).
        const float4 w0    = __ldg(reinterpret_cast<const float4*>(row_scale + col));
        const float4 w1    = __ldg(reinterpret_cast<const float4*>(row_scale + col + 4u));
        const float  ws[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
        [[maybe_unused]] uint4 wn = make_uint4(0u, 0u, 0u, 0u);
        if constexpr (kFromRs) {
            wn = __ldg(reinterpret_cast<const uint4*>(hwn + col));
        }
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            float nf;
            if constexpr (kFromRs) {
                nf = q4::qw4_bf2f(qw4f_hc_normed_elem(qw4f_bf16_at(q4v[s], j), rsv[s], qw4f_bf16_at(wn, j)));
            } else {
                nf = qw4f_bf16_at(q4v[s], j);
            }
            const float u  = q4::qw4_rA(qw4f_mul_rn(qw4f_bf16_at(rq[s], j), qw4f_mul_rn(xs, ws[j])));
            const float m  = q4::qw4_rA(qw4f_sigmoid_rn(u));
            const float pv = q4::qw4_rA(qw4f_mul_rn(m, nf));
            acc[j]         = qw4f_add_rn(acc[j], pv);
        }
    }
    const float hc_f = float(kHc);
    uint32_t    o[4];
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        o[j] = uint32_t(q4::qw4_f2bf(__fdiv_rn(acc[2u * j], hc_f))) |
               (uint32_t(q4::qw4_f2bf(__fdiv_rn(acc[2u * j + 1u], hc_f))) << 16);
    }
    __stcs(reinterpret_cast<uint4*>(out + uint64_t(r) * d_model + c0), make_uint4(o[0], o[1], o[2], o[3]));
}

// ---------------------------------------------------------------------------------------------------------------
// v0.22 FP8_FUSED_MMA: qw4_fp8row_mma_fused_v22<kMode, kWM> (rollback STATOR_NO_V22_FP8_FUSED_MMA, re-read live).
// One warp-level tensor-core kernel = FP8 GEMM + scaled epilogue: the unscaled [rows, n] raw intermediate (raw_bf16 /
// raw_f32 / in-place y) is never written to or re-read from DRAM.
//   * mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 (FP32 accumulate), cp.async.cg 16 B zero-fill loads into a
//     2- (kWM = 1) / 3-stage (kWM = 2) SMEM ring (BK = 64 B per row, 16 B chunks XOR-swizzled chunk ^ ((row >> 1) & 3):
//     conflict-free cp.async writes AND ldmatrix reads with zero padding), ldmatrix.sync.aligned.m8n8.x4.shared.b16
//     (non-transposed) loads all four A registers of one m16k32 fragment, or both B registers of TWO n8k32 fragments,
//     in one instruction.
//   * kWM M-warps x 4 N-warps; every warp owns 32 rows (2 x m16) x 4 n8 subtiles = 32 FP32 accumulators / thread.
//     kWM = 2: BM = 64, 256 threads, 3 stages = 36 KiB static SMEM, (256, 2) launch bounds (<= 128 regs, 2 CTAs / SM);
//     kWM = 1: BM = 32, 128 threads, 2 stages = 20 KiB, (128, 4) (<= 128 regs, 4 CTAs / SM) for small grids.
//     B tile = 128 W rows.
//   * Plain / HcWrite (kMode 0..2): CTA = [BM, 128] output columns; y = f2bf(mul.rn(acc, mul.rn(xs, ws))) (non-ftz);
//     HcWrite: X_s <- qw4f_hc_write_elem(X_s, bf2f(y), inj_s) for s = 0..3 (ascending), y optionally not stored.
//   * hc_mix (kMode 3, 4): CTA = [BM, 32] d_model columns x all 4 streams (B rows s * 32 + j <- W row s * D + c0 + j),
//     so each thread holds every stream of its (row, col) pairs in registers: u = rA(mul.rn(acc, mul.rn(xs, ws))),
//     m = rA(sigmoid_rn(u)), acc_mix = add.rn(acc_mix, rA(mul.rn(m, normed))) in ascending s, out = f2bf(acc_mix / 4)
//     — the qw4_fp8row_epilogue_hc_mix_v20 element sequence with the FP32 accumulator in place of bf16(raw).
//   * Grouped (kV22GroupM = 8) CTA raster so consecutive CTAs share W / x_fp8 tiles in L2.
// Any k % 16 == 0 (16 B chunks past k are hardware zero-filled), n % 16 == 0, rows >= 1 (tail rows / cols predicated).
// ---------------------------------------------------------------------------------------------------------------
constexpr uint32_t kV22Plain     = 0u; // y only
constexpr uint32_t kV22HcKeepY   = 1u; // y + HcWrite (hc_count == 4)
constexpr uint32_t kV22HcDropY   = 2u; // HcWrite only (Fp8RowGemvArgs::y_discard honoured)
constexpr uint32_t kV22MixNormed = 3u; // hw.up + hc_mix, BF16 normed input
constexpr uint32_t kV22MixFromRs = 4u; // hw.up + hc_mix, normed recomputed from x / rs / w_norm (HC_DROP_NORMED)
constexpr uint32_t kV22BK        = 64u;  // K bytes per SMEM row and k-tile
constexpr uint32_t kV22BN        = 128u; // W rows per CTA tile
constexpr uint32_t kV22MixBD     = 32u;  // d_model columns per hc_mix CTA (x 4 streams = kV22BN W rows)
constexpr uint32_t kV22GroupM    = 8u;

// cp.async ring depth per kWM (kStages in the kernel): kWM = 1 -> 2 stages (2 x 10 KiB = 20 KiB; 4 CTAs x (20 + 1
// reserved) KiB = 84 KiB <= 100 KiB SMEM / SM on sm_89 / sm_120 / sm_121, matching __launch_bounds__(128, 4)); kWM = 2
// -> 3 stages (3 x 12 KiB = 36 KiB; 2 CTAs x 37 KiB = 74 KiB, matching (256, 2)). Both request exactly 512 threads / SM
// => <= 128 regs / thread.
static_assert(kV22MixBD * 4u == kV22BN, "hc_mix tile: 4 streams x kV22MixBD W rows == kV22BN");

struct Qw4V22Params {
    const uint8_t*  x_fp8;
    const float*    x_scale;
    const uint8_t*  w;
    const float*    row_scale;
    uint16_t*       y;
    uint16_t*       hc_x;
    const uint16_t* hc_inj;
    const uint16_t* mix_normed;
    const uint16_t* mix_x;
    const float*    mix_rs;
    const uint16_t* mix_wn;
    uint16_t*       mix_out;
    uint32_t        rows;
    uint32_t        n;             // W rows (hc_mix: 4 * d_model)
    uint32_t        k;
    uint32_t        y_stride;
    uint32_t        hc_row_stride;
    uint32_t        inj_stride;
    uint32_t        d_model;       // hc_mix only
    uint32_t        y_pair;        // 1 => y 4B-aligned BF16-pair stores, 0 => 2 x 16-bit stores
    uint32_t        hc_pair;       // 1 => hc_x 4B-aligned BF16-pair loads / stores
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
// D += A (16 x 32 E4M3, row) * B (32 x 8 E4M3, col), FP32 accumulate (fragment map: see qw4nm_mma_e4m3_16832).
__device__ __forceinline__ void qw4f_v22_mma(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, "
                 "{%8, %9}, {%0, %1, %2, %3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Lanes 8 i .. 8 i + 7 supply the 8 16-byte row addresses of matrix i; lane l receives bytes [4 (l % 4), +3] of row
// l / 4 of matrix i in r[i].
__device__ __forceinline__ void qw4f_v22_ldsm4(uint32_t saddr, uint32_t* r) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(saddr));
}

// 16 B cp.async with zero fill (src_bytes = 0 reads nothing and writes 16 zero bytes).
__device__ __forceinline__ void qw4f_v22_cp16(uint32_t saddr, const void* gmem, uint32_t src_bytes) {
    const uint64_t g = static_cast<uint64_t>(__cvta_generic_to_global(gmem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(saddr), "l"(g), "r"(src_bytes) : "memory");
}

__device__ __forceinline__ void qw4f_v22_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int kPending> __device__ __forceinline__ void qw4f_v22_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(kPending) : "memory");
}

// Two adjacent BF16 (low = element c, high = c + 1): one 32-bit access when 4B-aligned, else two 16-bit accesses.
__device__ __forceinline__ uint32_t qw4f_v22_ld2(const uint16_t* p, uint32_t pair) {
    if (pair != 0u) {
        return *reinterpret_cast<const uint32_t*>(p);
    }
    return uint32_t(p[0]) | (uint32_t(p[1]) << 16);
}

__device__ __forceinline__ void qw4f_v22_st2(uint16_t* p, uint32_t v, uint32_t pair) {
    if (pair != 0u) {
        *reinterpret_cast<uint32_t*>(p) = v;
    } else {
        p[0] = static_cast<uint16_t>(v & 0xFFFFu);
        p[1] = static_cast<uint16_t>(v >> 16);
    }
}

__device__ __forceinline__ float qw4f_v22_lo(uint32_t w) {
    return __uint_as_float(w << 16);
}

__device__ __forceinline__ float qw4f_v22_hi(uint32_t w) {
    return __uint_as_float(w & 0xFFFF0000u);
}
#endif

template <uint32_t kMode, uint32_t kWM>
__launch_bounds__(128u * kWM, 4u / kWM)
__global__ void qw4_fp8row_mma_fused_v22(Qw4V22Params p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    constexpr bool                  kMix    = kMode == kV22MixNormed || kMode == kV22MixFromRs;
    [[maybe_unused]] constexpr bool kFromRs = kMode == kV22MixFromRs;
    [[maybe_unused]] constexpr bool kHc     = kMode == kV22HcKeepY || kMode == kV22HcDropY;
    [[maybe_unused]] constexpr bool kWriteY = kMode == kV22Plain || kMode == kV22HcKeepY;
    constexpr uint32_t kThreads = 128u * kWM;
    constexpr uint32_t kBM      = 32u * kWM;
    constexpr uint32_t kATile   = kBM * kV22BK;            // A bytes per stage
    constexpr uint32_t kStage   = kATile + kV22BN * kV22BK; // A + B bytes per stage
    constexpr uint32_t kBPer    = (kV22BN * 4u) / kThreads; // 16 B B-chunks per thread per k-tile
    constexpr uint32_t kStages  = (kWM == 1u) ? 2u : 3u;
    constexpr uint32_t kMinCtas = 4u / kWM; // == the __launch_bounds__ minBlocksPerMultiprocessor
    static_assert(kWM == 1u || kWM == 2u, "kWM in {1, 2}");
    static_assert(kBM * 4u == kThreads, "exactly one 16 B A-chunk per thread per k-tile");
    static_assert(kStages >= 2u && kStages * kStage <= 48u * 1024u, "static SMEM <= 48 KiB (no opt-in)");
    static_assert(kMinCtas * (kStages * kStage + 1024u) <= 100u * 1024u,
                  "minBlocksPerMultiprocessor CTAs (+ 1 KiB reserved each) fit 100 KiB SMEM / SM (sm_89 / sm_12x)");
    __shared__ __align__(128) uint8_t smem[kStages * kStage];

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t wn   = warp & 3u;
    const uint32_t wm   = warp >> 2;
    const uint32_t gid  = lane >> 2;
    const uint32_t tig  = lane & 3u;

    // Grouped CTA raster: kV22GroupM consecutive M-tiles sweep the N-tiles together (bijective over the grid).
    const uint32_t num_n     = gridDim.x;
    const uint32_t num_m     = gridDim.y;
    const uint32_t pid       = blockIdx.y * num_n + blockIdx.x;
    const uint32_t per_group = kV22GroupM * num_n;
    const uint32_t group_id  = pid / per_group;
    const uint32_t first_m   = group_id * kV22GroupM;
    const uint32_t group_m   = q4::qw4_minu(num_m - first_m, kV22GroupM);
    const uint32_t in_group  = pid - group_id * per_group;
    const uint32_t m0        = (first_m + in_group % group_m) * kBM;
    const uint32_t c0        = (in_group / group_m) * (kMix ? kV22MixBD : kV22BN); // W row / d_model column base

    const uint32_t k  = p.k;
    const uint32_t nk = (k + kV22BK - 1u) / kV22BK;

    // ---- cp.async producer: thread -> (row tid / 4, 16 B chunk tid % 4) of A and of every (kThreads / 4)-th B row.
    const uint32_t ld_row = tid >> 2;
    const uint32_t ld_ch  = tid & 3u;
    const uint32_t ld_kof = ld_ch * 16u;
    const bool     a_ok   = m0 + ld_row < p.rows;
    const uint8_t* a_src  = p.x_fp8 + (a_ok ? uint64_t(m0 + ld_row) * k : 0u) + ld_kof;
    const uint32_t a_dst  = ld_row * kV22BK + ((ld_ch ^ ((ld_row >> 1) & 3u)) << 4);
    const uint8_t* b_src[kBPer];
    bool           b_ok[kBPer];
    uint32_t       b_dst[kBPer];
#pragma unroll
    for (uint32_t i = 0u; i < kBPer; ++i) {
        const uint32_t br = ld_row + i * (kThreads / 4u);
        uint32_t       grow;
        if constexpr (kMix) {
            const uint32_t col = c0 + (br % kV22MixBD);
            b_ok[i]            = col < p.d_model;
            grow               = (br / kV22MixBD) * p.d_model + col;
        } else {
            grow    = c0 + br;
            b_ok[i] = grow < p.n;
        }
        b_src[i] = p.w + (b_ok[i] ? uint64_t(grow) * k : 0u) + ld_kof;
        b_dst[i] = kATile + br * kV22BK + ((ld_ch ^ ((br >> 1) & 3u)) << 4);
    }
    const uint32_t s_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    const void*    a_zero = p.x_fp8; // valid aligned dummy source for zero-fill chunks (never dereferenced)
    const void*    b_zero = p.w;
    // By-value captures only (no address of the kernel parameter / register arrays escapes).
    auto issue = [=](uint32_t kt, uint32_t stage) {
        const uint32_t kof = kt * kV22BK;
        const bool     kin = kof + ld_kof < k; // k % 16 == 0: a 16 B chunk is fully inside or fully outside [0, k)
        const uint32_t sb  = s_base + stage * kStage;
        const bool     ao  = a_ok && kin;
        qw4f_v22_cp16(sb + a_dst, ao ? static_cast<const void*>(a_src + kof) : a_zero, ao ? 16u : 0u);
#pragma unroll
        for (uint32_t i = 0u; i < kBPer; ++i) {
            const bool bo = b_ok[i] && kin;
            qw4f_v22_cp16(sb + b_dst[i], bo ? static_cast<const void*>(b_src[i] + kof) : b_zero, bo ? 16u : 0u);
        }
    };

    // ---- ldmatrix consumer addressing. Every 8-row group starts at a multiple of 8, so the swizzle term of row
    // base + r8 is (r8 >> 1) & 3 for all of them.
    const uint32_t q8  = lane >> 3;
    const uint32_t r8  = lane & 7u;
    const uint32_t swz = (r8 >> 1) & 3u;
    uint32_t       a_off[2];
    uint32_t       b_off[2];
#pragma unroll
    for (uint32_t mt = 0u; mt < 2u; ++mt) {
        // matrices 0 / 1: rows +0..7 / +8..15 at k-chunk 2 ks; matrices 2 / 3: same rows at k-chunk 2 ks + 1.
        a_off[mt] = (wm * 32u + mt * 16u + ((q8 & 1u) << 3) + r8) * kV22BK;
    }
#pragma unroll
    for (uint32_t pp = 0u; pp < 2u; ++pp) {
        // Subtile pair (2 pp, 2 pp + 1). Plain: SMEM rows wn * 32 + 8 j. hc_mix: subtile j = stream j, rows 32 j + wn * 8.
        // matrices 0 / 1: subtile 2 pp at k-chunks 2 ks / 2 ks + 1; matrices 2 / 3: subtile 2 pp + 1.
        const uint32_t nb0 = kMix ? (64u * pp + wn * 8u) : (wn * 32u + 16u * pp);
        b_off[pp]          = kATile + (nb0 + ((q8 >> 1) != 0u ? (kMix ? 32u : 8u) : 0u) + r8) * kV22BK;
    }
    uint32_t a_ch[2];
    uint32_t b_ch[2];
#pragma unroll
    for (uint32_t ks = 0u; ks < 2u; ++ks) {
        a_ch[ks] = ((2u * ks + (q8 >> 1)) ^ swz) << 4;
        b_ch[ks] = ((2u * ks + (q8 & 1u)) ^ swz) << 4;
    }

    float acc[2][4][4];
#pragma unroll
    for (uint32_t mt = 0u; mt < 2u; ++mt) {
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
#pragma unroll
            for (uint32_t e = 0u; e < 4u; ++e) {
                acc[mt][j][e] = 0.0f;
            }
        }
    }

    // ---- kStages-deep cp.async ring: the prologue fills kStages - 1 stages, one commit group per k-tile slot (empty
    // groups keep the count uniform), one barrier per k-tile. Tile kt + kStages - 1 is issued into stage wr =
    // (kt + kStages - 1) % kStages != rd = kt % kStages, i.e. the stage read during iteration kt - 1, whose ldmatrix
    // reads the barrier just retired in every warp (kStages = 2: plain double buffering with wait_group 0).
#pragma unroll
    for (uint32_t s = 0u; s + 1u < kStages; ++s) {
        if (s < nk) {
            issue(s, s);
        }
        qw4f_v22_commit();
    }
    uint32_t rd = 0u;
    uint32_t wr = kStages - 1u;
    for (uint32_t kt = 0u; kt < nk; ++kt) {
        qw4f_v22_wait<int(kStages) - 2>(); // tile kt landed (this thread's chunks)
        __syncthreads();                   // ... and every thread's; stage wr (tile kt - 1) fully consumed
        if (kt + kStages - 1u < nk) {
            issue(kt + kStages - 1u, wr);
        }
        qw4f_v22_commit();
        wr = (wr + 1u == kStages) ? 0u : wr + 1u;
        const uint32_t sb = s_base + rd * kStage;
        rd                = (rd + 1u == kStages) ? 0u : rd + 1u;
#pragma unroll
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
            uint32_t af[2][4];
            uint32_t bf[2][4];
#pragma unroll
            for (uint32_t mt = 0u; mt < 2u; ++mt) {
                qw4f_v22_ldsm4(sb + a_off[mt] + a_ch[ks], af[mt]);
            }
#pragma unroll
            for (uint32_t pp = 0u; pp < 2u; ++pp) {
                qw4f_v22_ldsm4(sb + b_off[pp] + b_ch[ks], bf[pp]);
            }
#pragma unroll
            for (uint32_t mt = 0u; mt < 2u; ++mt) {
#pragma unroll
                for (uint32_t pp = 0u; pp < 2u; ++pp) {
                    qw4f_v22_mma(acc[mt][2u * pp], af[mt], bf[pp][0], bf[pp][1]);
                    qw4f_v22_mma(acc[mt][2u * pp + 1u], af[mt], bf[pp][2], bf[pp][3]);
                }
            }
        }
    }
    qw4f_v22_wait<0>(); // drain the trailing (empty) groups

    // ---- Epilogue: acc[mt][j][2 h + e] = D[row m0 + wm * 32 + mt * 16 + 8 h + gid][subtile j, col 2 tig + e].
    if constexpr (!kMix) {
#pragma unroll
        for (uint32_t mt = 0u; mt < 2u; ++mt) {
#pragma unroll
            for (uint32_t h = 0u; h < 2u; ++h) {
                const uint32_t r = m0 + wm * 32u + mt * 16u + h * 8u + gid;
                if (r >= p.rows) {
                    continue;
                }
                const float            xs     = __ldg(&p.x_scale[r]);
                [[maybe_unused]] float inj[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if constexpr (kHc) {
#pragma unroll
                    for (uint32_t s = 0u; s < 4u; ++s) {
                        inj[s] = q4::qw4_bf2f(__ldg(&p.hc_inj[uint64_t(r) * p.inj_stride + s]));
                    }
                }
#pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const uint32_t c = c0 + wn * 32u + j * 8u + 2u * tig; // n % 16 == 0 => c + 1 < n too
                    if (c >= p.n) {
                        continue;
                    }
                    const float    ws0 = __ldg(&p.row_scale[c]);
                    const float    ws1 = __ldg(&p.row_scale[c + 1u]);
                    const uint32_t y0  = q4::qw4_f2bf(qw4f_mul_rn(acc[mt][j][2u * h], qw4f_mul_rn(xs, ws0)));
                    const uint32_t y1  = q4::qw4_f2bf(qw4f_mul_rn(acc[mt][j][2u * h + 1u], qw4f_mul_rn(xs, ws1)));
                    if constexpr (kWriteY) {
                        qw4f_v22_st2(p.y + uint64_t(r) * p.y_stride + c, y0 | (y1 << 16), p.y_pair);
                    }
                    if constexpr (kHc) {
                        uint16_t* hp = p.hc_x + uint64_t(r) * p.hc_row_stride + c;
                        uint32_t  hv[4];
#pragma unroll
                        for (uint32_t s = 0u; s < 4u; ++s) {
                            hv[s] = qw4f_v22_ld2(hp + uint64_t(s) * p.n, p.hc_pair);
                        }
                        const float yv0 = q4::qw4_bf2f(static_cast<uint16_t>(y0));
                        const float yv1 = q4::qw4_bf2f(static_cast<uint16_t>(y1));
#pragma unroll
                        for (uint32_t s = 0u; s < 4u; ++s) {
                            const uint32_t lo = qw4f_hc_write_elem(static_cast<uint16_t>(hv[s] & 0xFFFFu), yv0, inj[s]);
                            const uint32_t hi = qw4f_hc_write_elem(static_cast<uint16_t>(hv[s] >> 16), yv1, inj[s]);
                            qw4f_v22_st2(hp + uint64_t(s) * p.n, lo | (hi << 16), p.hc_pair);
                        }
                    }
                }
            }
        }
    } else {
        const uint32_t D     = p.d_model;
        const uint32_t n_tot = 4u * D;
        const uint32_t c     = c0 + wn * 8u + 2u * tig; // D % 8 == 0 => the warp's 8 columns are all in or all out
        if (c < D) {
#pragma unroll
            for (uint32_t mt = 0u; mt < 2u; ++mt) {
#pragma unroll
                for (uint32_t h = 0u; h < 2u; ++h) {
                    const uint32_t r = m0 + wm * 32u + mt * 16u + h * 8u + gid;
                    if (r >= p.rows) {
                        continue;
                    }
                    // DRAM streams of all 4 HC streams in flight before any math.
                    uint32_t               q[4];
                    [[maybe_unused]] float rsv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                    for (uint32_t s = 0u; s < 4u; ++s) {
                        const uint64_t off = uint64_t(r) * n_tot + s * D + c;
                        if constexpr (kFromRs) {
                            q[s]   = __ldg(reinterpret_cast<const unsigned int*>(p.mix_x + off));
                            rsv[s] = __ldg(&p.mix_rs[uint64_t(r) * 4u + s]);
                        } else {
                            q[s] = __ldg(reinterpret_cast<const unsigned int*>(p.mix_normed + off));
                        }
                    }
                    const float xs = __ldg(&p.x_scale[r]);
                    float       a0 = 0.0f;
                    float       a1 = 0.0f;
#pragma unroll
                    for (uint32_t s = 0u; s < 4u; ++s) {
                        const uint32_t col = s * D + c;
                        const float    ws0 = __ldg(&p.row_scale[col]);
                        const float    ws1 = __ldg(&p.row_scale[col + 1u]);
                        float          nf0;
                        float          nf1;
                        if constexpr (kFromRs) {
                            const uint32_t wnv = __ldg(reinterpret_cast<const unsigned int*>(p.mix_wn + col));
                            nf0 = q4::qw4_bf2f(qw4f_hc_normed_elem(qw4f_v22_lo(q[s]), rsv[s], qw4f_v22_lo(wnv)));
                            nf1 = q4::qw4_bf2f(qw4f_hc_normed_elem(qw4f_v22_hi(q[s]), rsv[s], qw4f_v22_hi(wnv)));
                        } else {
                            nf0 = qw4f_v22_lo(q[s]);
                            nf1 = qw4f_v22_hi(q[s]);
                        }
                        const float u0 = q4::qw4_rA(qw4f_mul_rn(acc[mt][s][2u * h], qw4f_mul_rn(xs, ws0)));
                        const float u1 = q4::qw4_rA(qw4f_mul_rn(acc[mt][s][2u * h + 1u], qw4f_mul_rn(xs, ws1)));
                        const float m0f = q4::qw4_rA(qw4f_sigmoid_rn(u0));
                        const float m1f = q4::qw4_rA(qw4f_sigmoid_rn(u1));
                        a0              = qw4f_add_rn(a0, q4::qw4_rA(qw4f_mul_rn(m0f, nf0)));
                        a1              = qw4f_add_rn(a1, q4::qw4_rA(qw4f_mul_rn(m1f, nf1)));
                    }
                    const uint32_t o = uint32_t(q4::qw4_f2bf(__fdiv_rn(a0, 4.0f))) |
                                       (uint32_t(q4::qw4_f2bf(__fdiv_rn(a1, 4.0f))) << 16);
                    *reinterpret_cast<uint32_t*>(p.mix_out + uint64_t(r) * D + c) = o;
                }
            }
        }
    }
#else
    (void)p;
    __trap(); // unreachable: the host dispatch is gated on v22_device_ok() (sm_89+)
#endif
}

// ---------------------------------------------------------------------------------------------------------------
// v0.16 P3a: qw4_hc_norm_quant_inj<kHasInj>
// Fuses 4-stream grouped RMSNorm (D=2048, HC=4, W=8192) + FP8 per-row activation quant + hw.inject BF16 GEMV
// into one Grid(rows) x 256 launch with zero redundant DRAM traffic for sc.normed (1x read of X, 1x read of w_inj).
// ---------------------------------------------------------------------------------------------------------------
// v0.17 HC_DROP_NORMED (kDropNormed = true): `normed` is never written (may be null); instead tid 0 stores the
// per-(row, stream) rsqrt factor into rs_out[r * 4 + s]. x_fp8 / x_scale / inj_raw are computed from the very same
// in-register nb[] values, so they are bitwise identical to kDropNormed = false.
template <bool kHasInj, bool kDropNormed = false>
__launch_bounds__(256)
__global__ void qw4_hc_norm_quant_inj(const uint16_t* x, const uint16_t* w_norm, const uint16_t* w_inj,
                                      uint16_t* normed, uint8_t* x_fp8, float* x_scale, uint16_t* inj_raw,
                                      uint32_t rows, float eps, float* rs_out) {
    constexpr uint32_t kHc = 4u;
    constexpr uint32_t kD  = 2048u;
    constexpr uint32_t kW  = kHc * kD;
    __shared__ uint4 sx_norm[256]; // 4,096 B staging for exact qw4_rmsnorm_vec2048 sum_sq order
    __shared__ float red[8];
    __shared__ float red_amax[8];
    __shared__ float red_inj[kHc][8];

    const uint32_t r    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t sg   = tid >> 5;
    const uint32_t lane = tid & 31u;
    if (r >= rows) {
        return;
    }

    const uint4* xin4   = reinterpret_cast<const uint4*>(x + uint64_t(r) * kW);
    const uint4* wn4    = reinterpret_cast<const uint4*>(w_norm);
    const uint4* winj4  = reinterpret_cast<const uint4*>(w_inj);
    uint2*       xfp8_2 = reinterpret_cast<uint2*>(x_fp8 + uint64_t(r) * kW);

    uint4 nreg[kHc];
    float amax = 0.0f;
    float inj_acc[kHc] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t s = 0u; s < kHc; ++s) {
        const uint32_t off = s * 256u + tid;
        const uint4    xv4 = __ldcs(xin4 + off);
        sx_norm[tid]       = xv4;
        __syncthreads();

        const uint16_t* sx = reinterpret_cast<const uint16_t*>(sx_norm);
        float           ss = 0.0f;
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const float v = q4::qw4_bf2f(sx[tid + i * 256u]);
            ss            = __fmaf_rn(v, v, ss);
        }
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            ss = qw4f_add_rn(ss, __shfl_xor_sync(q4::kQw4FullMask, ss, m));
        }
        if (lane == 0u) {
            red[sg] = ss;
        }
        __syncthreads();
        float total = 0.0f;
        if (sg == 0u) {
            total = (lane < 8u) ? red[lane] : 0.0f;
#pragma unroll
            for (int m = 4; m > 0; m >>= 1) {
                total = qw4f_add_rn(total, __shfl_xor_sync(q4::kQw4FullMask, total, m));
            }
            if (lane == 0u) {
                red[0] = total;
            }
        }
        __syncthreads();
        total              = red[0];
        const float mean   = __fdiv_rn(total, float(kD));
        const float rs     = rsqrtf(qw4f_add_rn(mean, eps));
        if constexpr (kDropNormed) {
            if (tid == 0u) {
                rs_out[uint64_t(r) * kHc + s] = rs;
            }
        }
        const uint4 wv4    = __ldg(wn4 + off);
        float       xf[8], wf[8], nf[8];
        q4::qw4_unpack8(xv4, xf);
        q4::qw4_unpack8(wv4, wf);
        uint16_t nb[8];
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const float g = qw4f_add_rn(1.0f, wf[j]);
            const uint16_t nbj = q4::qw4_f2bf(qw4f_mul_rn(qw4f_mul_rn(xf[j], rs), g));
            nb[j]              = nbj;
            const float nfv    = q4::qw4_bf2f(nbj);
            nf[j]              = nfv;
            amax               = fmaxf(amax, fabsf(nfv));
        }
        const uint4 nv = make_uint4(uint32_t(nb[0]) | (uint32_t(nb[1]) << 16),
                                    uint32_t(nb[2]) | (uint32_t(nb[3]) << 16),
                                    uint32_t(nb[4]) | (uint32_t(nb[5]) << 16),
                                    uint32_t(nb[6]) | (uint32_t(nb[7]) << 16));
        if constexpr (kDropNormed) {
            (void)normed;
        } else {
            (void)rs_out;
            __stcs(reinterpret_cast<uint4*>(normed + uint64_t(r) * kW) + off, nv);
        }
        nreg[s] = nv;

        if constexpr (kHasInj) {
#pragma unroll
            for (uint32_t k = 0u; k < kHc; ++k) {
                const uint4 iw = __ldg(winj4 + k * (kW / 8u) + off);
                float       iwf[8];
                q4::qw4_unpack8(iw, iwf);
                float a = inj_acc[k];
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    a = __fmaf_rn(iwf[j], nf[j], a);
                }
                inj_acc[k] = a;
            }
        }
    }

    // Block reduce amax across 256 threads
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(q4::kQw4FullMask, amax, off));
    }
    if (lane == 0u) {
        red_amax[sg] = amax;
    }
    if constexpr (kHasInj) {
#pragma unroll
        for (uint32_t k = 0u; k < kHc; ++k) {
            float a = inj_acc[k];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                a = qw4f_add_rn(a, __shfl_xor_sync(q4::kQw4FullMask, a, off));
            }
            if (lane == 0u) {
                red_inj[k][sg] = a;
            }
        }
    }
    __syncthreads();

    float bmax = red_amax[0];
#pragma unroll
    for (uint32_t i = 1u; i < 8u; ++i) {
        bmax = fmaxf(bmax, red_amax[i]);
    }
    const float scale = fmaxf(bmax / 448.0f, 1.0e-30f);
    if (tid == 0u) {
        x_scale[r] = scale;
        if constexpr (kHasInj) {
            uint16_t ob[kHc];
#pragma unroll
            for (uint32_t k = 0u; k < kHc; ++k) {
                float ssum = red_inj[k][0];
#pragma unroll
                for (uint32_t w = 1u; w < 8u; ++w) {
                    ssum = qw4f_add_rn(ssum, red_inj[k][w]);
                }
                ob[k] = q4::qw4_f2bf(ssum);
            }
            *reinterpret_cast<uint2*>(inj_raw + uint64_t(r) * kHc) =
                make_uint2(uint32_t(ob[0]) | (uint32_t(ob[1]) << 16), uint32_t(ob[2]) | (uint32_t(ob[3]) << 16));
        }
    }
    const float inv = __frcp_rn(scale);
#pragma unroll
    for (uint32_t s = 0u; s < kHc; ++s) {
        float nf[8];
        q4::qw4_unpack8(nreg[s], nf);
        __stcs(xfp8_2 + s * 256u + tid, make_uint2(qw4f_quant4_ptx(nf, inv), qw4f_quant4_ptx(nf + 4, inv)));
    }
}

// ---------------------------------------------------------------------------------------------------------------
// v0.20.0 HC_EPI_V2: qw4_hc_norm_quant_inj_v20<kHasInj, kDropNormed> (rollback STATOR_NO_V20_HC_EPI_V2 => v0.16/17).
// The v0.16 kernel walks the 4 streams serially: per stream ONE 16B x load -> SMEM -> 3 __syncthreads (sum-of-squares,
// warp-0 combine, broadcast), i.e. 4 dependent DRAM round trips + 13 CTA barriers per row (incl. the final amax one).
// v20 issues all 4 streams' x loads up front, stages the whole 16 KiB row in SMEM once and
// needs 4 barriers per row (3 below + the unchanged final amax / inject one):
//   (1) staged -> every thread forms the 4 per-stream partial sums of squares (exact v0.16 transposed index
//       sx[s][tid + 256 * i], ascending i, __fmaf_rn) and runs the 4 xor 16..1 add.rn butterflies;
//   (2) warp partials -> warp 0 combines stream s in lanes [8s, 8s + 8) with the xor 4, 2, 1 add.rn butterfly: per
//       lane exactly the v0.16 lane-0..7 operand order (self first, partner second, partners inside the 8-lane group);
//   (3) totals -> the per-stream normalize / amax / inject loop (s outer, j inner, k inner: v0.16 order) reading the
//       thread's own 8 elements back from SMEM, then the unchanged amax / inject reductions and FP8 quantization.
// x is read from DRAM exactly once; normed / rs / x_fp8 / x_scale / inj_raw are BITWISE identical to
// qw4_hc_norm_quant_inj (same fast-math TU, same rsqrtf / __fdiv_rn / qw4f_* / qw4f_quant4_ptx sequences).
// Grid(rows) x 256, 16 KiB + 0.3 KiB static SMEM. w_norm is fetched per stream from L2 (not hoisted: -16 live regs);
// __launch_bounds__(256, 3) caps it at 80 regs => 3 CTAs / SM (61,440 regs, 52 KiB SMEM).
// ---------------------------------------------------------------------------------------------------------------
template <bool kHasInj, bool kDropNormed>
__launch_bounds__(256, 3)
__global__ void qw4_hc_norm_quant_inj_v20(const uint16_t* x, const uint16_t* w_norm, const uint16_t* w_inj,
                                          uint16_t* normed, uint8_t* x_fp8, float* x_scale, uint16_t* inj_raw,
                                          uint32_t rows, float eps, float* rs_out) {
    constexpr uint32_t kHc = 4u;
    constexpr uint32_t kD  = 2048u;
    constexpr uint32_t kW  = kHc * kD;
    __shared__ uint4 sx_all[kHc][256]; // 16 KiB: the whole [HC, D] BF16 row
    __shared__ float red_ss[kHc][8];
    __shared__ float tot_ss[kHc];
    __shared__ float red_amax[8];
    __shared__ float red_inj[kHc][8];

    const uint32_t r    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t sg   = tid >> 5;
    const uint32_t lane = tid & 31u;
    if (r >= rows) {
        return; // block-uniform
    }

    const uint4* xin4   = reinterpret_cast<const uint4*>(x + uint64_t(r) * kW);
    const uint4* wn4    = reinterpret_cast<const uint4*>(w_norm);
    const uint4* winj4  = reinterpret_cast<const uint4*>(w_inj);
    uint2*       xfp8_2 = reinterpret_cast<uint2*>(x_fp8 + uint64_t(r) * kW);

    // ---- all DRAM loads of the row in flight at once (w_norm is L2-resident: loaded per stream below) ---------
    {
        uint4 xv[kHc];
#pragma unroll
        for (uint32_t s = 0u; s < kHc; ++s) {
            xv[s] = __ldcs(xin4 + s * 256u + tid);
        }
#pragma unroll
        for (uint32_t s = 0u; s < kHc; ++s) {
            sx_all[s][tid] = xv[s];
        }
    }
    __syncthreads(); // (1)

    // ---- per-stream sum of squares: exact v0.16 order ------------------------------------------------------------
    float ss[kHc];
#pragma unroll
    for (uint32_t s = 0u; s < kHc; ++s) {
        const uint16_t* sx = reinterpret_cast<const uint16_t*>(sx_all[s]);
        float           a  = 0.0f;
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const float v = q4::qw4_bf2f(sx[tid + i * 256u]);
            a             = __fmaf_rn(v, v, a);
        }
        ss[s] = a;
    }
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
#pragma unroll
        for (uint32_t s = 0u; s < kHc; ++s) {
            ss[s] = qw4f_add_rn(ss[s], __shfl_xor_sync(q4::kQw4FullMask, ss[s], m));
        }
    }
    if (lane == 0u) {
#pragma unroll
        for (uint32_t s = 0u; s < kHc; ++s) {
            red_ss[s][sg] = ss[s];
        }
    }
    __syncthreads(); // (2)
    if (sg == 0u) {
        // Lanes [8s, 8s + 8) hold red_ss[s][0..7] exactly like v0.16 lanes 0..7 hold red[0..7]; xor 4/2/1 never
        // leaves the 8-lane group, so lane 8s reproduces v0.16 lane 0 bit for bit.
        float total = red_ss[lane >> 3][lane & 7u];
#pragma unroll
        for (int m = 4; m > 0; m >>= 1) {
            total = qw4f_add_rn(total, __shfl_xor_sync(q4::kQw4FullMask, total, m));
        }
        if ((lane & 7u) == 0u) {
            tot_ss[lane >> 3] = total;
        }
    }
    __syncthreads(); // (3)

    // ---- normalize + amax + inject (v0.16 order: s outer, j inner; inject k inner) --------------------------------
    uint4 nreg[kHc];
    float amax         = 0.0f;
    float inj_acc[kHc] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (uint32_t s = 0u; s < kHc; ++s) {
        const uint32_t off  = s * 256u + tid;
        const float    mean = __fdiv_rn(tot_ss[s], float(kD));
        const float    rs   = rsqrtf(qw4f_add_rn(mean, eps));
        if constexpr (kDropNormed) {
            if (tid == 0u) {
                rs_out[uint64_t(r) * kHc + s] = rs;
            }
        }
        float xf[8], wf[8], nf[8];
        q4::qw4_unpack8(sx_all[s][tid], xf);
        q4::qw4_unpack8(__ldg(wn4 + off), wf);
        uint16_t nb[8];
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const float    g   = qw4f_add_rn(1.0f, wf[j]);
            const uint16_t nbj = q4::qw4_f2bf(qw4f_mul_rn(qw4f_mul_rn(xf[j], rs), g));
            nb[j]              = nbj;
            const float nfv    = q4::qw4_bf2f(nbj);
            nf[j]              = nfv;
            amax               = fmaxf(amax, fabsf(nfv));
        }
        const uint4 nv = make_uint4(uint32_t(nb[0]) | (uint32_t(nb[1]) << 16), uint32_t(nb[2]) | (uint32_t(nb[3]) << 16),
                                    uint32_t(nb[4]) | (uint32_t(nb[5]) << 16), uint32_t(nb[6]) | (uint32_t(nb[7]) << 16));
        if constexpr (kDropNormed) {
            (void)normed;
        } else {
            (void)rs_out;
            __stcs(reinterpret_cast<uint4*>(normed + uint64_t(r) * kW) + off, nv);
        }
        nreg[s] = nv;

        if constexpr (kHasInj) {
#pragma unroll
            for (uint32_t k = 0u; k < kHc; ++k) {
                const uint4 iw = __ldg(winj4 + k * (kW / 8u) + off);
                float       iwf[8];
                q4::qw4_unpack8(iw, iwf);
                float a = inj_acc[k];
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    a = __fmaf_rn(iwf[j], nf[j], a);
                }
                inj_acc[k] = a;
            }
        } else {
            (void)winj4;
        }
    }

    // ---- amax / inject block reductions + FP8 quantization: v0.16 verbatim ------------------------------------
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(q4::kQw4FullMask, amax, off));
    }
    if (lane == 0u) {
        red_amax[sg] = amax;
    }
    if constexpr (kHasInj) {
#pragma unroll
        for (uint32_t k = 0u; k < kHc; ++k) {
            float a = inj_acc[k];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                a = qw4f_add_rn(a, __shfl_xor_sync(q4::kQw4FullMask, a, off));
            }
            if (lane == 0u) {
                red_inj[k][sg] = a;
            }
        }
    } else {
        (void)red_inj;
        (void)inj_raw;
    }
    __syncthreads();

    float bmax = red_amax[0];
#pragma unroll
    for (uint32_t i = 1u; i < 8u; ++i) {
        bmax = fmaxf(bmax, red_amax[i]);
    }
    const float scale = fmaxf(bmax / 448.0f, 1.0e-30f);
    if (tid == 0u) {
        x_scale[r] = scale;
        if constexpr (kHasInj) {
            uint16_t ob[kHc];
#pragma unroll
            for (uint32_t k = 0u; k < kHc; ++k) {
                float ssum = red_inj[k][0];
#pragma unroll
                for (uint32_t w = 1u; w < 8u; ++w) {
                    ssum = qw4f_add_rn(ssum, red_inj[k][w]);
                }
                ob[k] = q4::qw4_f2bf(ssum);
            }
            *reinterpret_cast<uint2*>(inj_raw + uint64_t(r) * kHc) =
                make_uint2(uint32_t(ob[0]) | (uint32_t(ob[1]) << 16), uint32_t(ob[2]) | (uint32_t(ob[3]) << 16));
        }
    }
    const float inv = __frcp_rn(scale);
#pragma unroll
    for (uint32_t s = 0u; s < kHc; ++s) {
        float nf[8];
        q4::qw4_unpack8(nreg[s], nf);
        __stcs(xfp8_2 + s * 256u + tid, make_uint2(qw4f_quant4_ptx(nf, inv), qw4f_quant4_ptx(nf + 4, inv)));
    }
}

// ---------------------------------------------------------------------------------------------------------------
// v0.17 HC_DROP_NORMED fallback: qw4_hc_normed_from_rs. normed[r, c] = qw4f_hc_normed_elem(x[r, c], rs[r, c / D],
// w_norm[c]) -- the identical op sequence of qw4_hc_norm_quant_inj, so the materialised tensor is bitwise equal to
// the v0.16 sc.normed. 128 threads x 8 BF16 cols; Grid(ceil((W / 8) / 128), rows) x 128.
// ---------------------------------------------------------------------------------------------------------------
__launch_bounds__(128)
__global__ void qw4_hc_normed_from_rs(const uint16_t* x, const uint16_t* w_norm, const float* rs, uint16_t* normed,
                                      uint32_t rows, uint32_t d_model, uint32_t hc_count) {
    const uint32_t t     = blockIdx.x * 128u + threadIdx.x;
    const uint32_t c0    = t * 8u;
    const uint32_t r     = blockIdx.y;
    const uint32_t n_tot = hc_count * d_model;
    if (c0 >= n_tot || r >= rows) {
        return;
    }
    const uint32_t s   = c0 / d_model; // d_model % 8 == 0: the 8 columns never straddle a stream boundary
    const float    rsv = __ldg(&rs[uint64_t(r) * hc_count + s]);
    const uint4    x4  = __ldg(reinterpret_cast<const uint4*>(x + uint64_t(r) * n_tot + c0));
    const uint4    w4  = __ldg(reinterpret_cast<const uint4*>(w_norm + c0));
    float          xf[8], wf[8];
    q4::qw4_unpack8(x4, xf);
    q4::qw4_unpack8(w4, wf);
    uint16_t nb[8];
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        nb[j] = qw4f_hc_normed_elem(xf[j], rsv, wf[j]);
    }
    const uint4 nv = make_uint4(uint32_t(nb[0]) | (uint32_t(nb[1]) << 16), uint32_t(nb[2]) | (uint32_t(nb[3]) << 16),
                                uint32_t(nb[4]) | (uint32_t(nb[5]) << 16), uint32_t(nb[6]) | (uint32_t(nb[7]) << 16));
    *reinterpret_cast<uint4*>(normed + uint64_t(r) * n_tot + c0) = nv;
}

// Scalar fallback (any alignment / n): Grid(ceil(n / 256), rows) x 256.
__global__ void qw4_fp8row_epilogue_bf16(const uint16_t* raw_bf16, const float* x_scale, const float* row_scale,
                                         uint16_t* y, uint16_t* hc_x, const uint16_t* hc_inj, Qw4Fp8EpilogueParams p,
                                         uint32_t raw_ld) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = blockIdx.y;
    if (c >= p.n || r >= p.rows) {
        return;
    }
    const float    xs  = __ldg(&x_scale[r]);
    const float    ws  = __ldg(&row_scale[c]);
    const float    raw = q4::qw4_bf2f(raw_bf16[uint64_t(r) * uint64_t(raw_ld) + c]);
    const uint16_t yb  = q4::qw4_f2bf(qw4f_mul_rn(raw, qw4f_mul_rn(xs, ws)));
    y[uint64_t(r) * uint64_t(p.y_stride) + c] = yb;
    if (p.hc_fuse != 0u) {
        const float yv = q4::qw4_bf2f(yb);
#pragma unroll 1
        for (uint32_t s = 0u; s < p.hc_count; ++s) {
            const uint64_t xi  = uint64_t(r) * uint64_t(p.hc_row_stride) + uint64_t(s) * uint64_t(p.n) + c;
            const float    inj = q4::qw4_bf2f(__ldg(&hc_inj[uint64_t(r) * uint64_t(p.inj_stride) + s]));
            hc_x[xi]           = qw4f_hc_write_elem(hc_x[xi], yv, inj);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_fp8row_hc_write_bf16: Grid(ceil(chunks / 256), rows) x 256, chunks = n / 8 (vec) or n (scalar).
// HcWrite X_s <- rA(X_s + rA(y * inj_s)) from the BF16 OUTER_VEC output `y` (non-ftz PTX qw4f_hc_write_elem), 16B
// vectorised over 8 consecutive columns when y / hc_x are 16B-aligned and the strides are multiples of 8.
// ---------------------------------------------------------------------------------------------------------------
struct Qw4Fp8HcParams {
    uint32_t rows;
    uint32_t n;
    uint32_t y_stride;
    uint32_t hc_count;
    uint32_t hc_row_stride;
    uint32_t inj_stride;
    uint32_t vec;
};

__global__ void qw4_fp8row_hc_write_bf16(const uint16_t* y, uint16_t* hc_x, const uint16_t* hc_inj,
                                         Qw4Fp8HcParams p) {
    const uint32_t r = blockIdx.y;
    const uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= p.rows) {
        return;
    }
    if (p.vec != 0u) {
        if (t * 8u >= p.n) {
            return;
        }
        const uint4 yq = *reinterpret_cast<const uint4*>(y + uint64_t(r) * p.y_stride + uint64_t(t) * 8u);
        qw4f_hc_write_vec8(hc_x, hc_inj, r, t, p.n, p.hc_count, p.hc_row_stride, p.inj_stride, yq);
    } else {
        if (t >= p.n) {
            return;
        }
        const float yv = q4::qw4_bf2f(y[uint64_t(r) * p.y_stride + t]);
#pragma unroll 1
        for (uint32_t s = 0u; s < p.hc_count; ++s) {
            const uint64_t xi  = uint64_t(r) * p.hc_row_stride + uint64_t(s) * p.n + t;
            const float    inj = q4::qw4_bf2f(__ldg(&hc_inj[uint64_t(r) * p.inj_stride + s]));
            hc_x[xi]           = qw4f_hc_write_elem(hc_x[xi], yv, inj);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// cuBLASLt handle / workspace / FP8 heuristic cache (identical lifecycle to qw4_prefill_mma.cu).
// ---------------------------------------------------------------------------------------------------------------
constexpr uint64_t kLtWorkspaceBytes    = 8ull << 20;
constexpr int      kMaxLtHeuristicAlgos = 16;

// CUBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F landed in cuBLAS 12.9.
#if defined(CUBLAS_VERSION) && (CUBLAS_VERSION >= 120900)
#define QW4F_HAVE_OUTER_VEC 1
#else
#define QW4F_HAVE_OUTER_VEC 0
#endif

struct LtWorkspace {
    void*    ptr   = nullptr;
    uint64_t bytes = 0;
};

struct LtAlgo {
    bool                 ok         = false;
    bool                 tuned      = false;
    bool                 prefer_f32 = false; // OUTER_VEC entries: raw (F32 or, with bit 26, BF16) + epilogue is faster
    cublasLtMatmulAlgo_t algo{};
    uint64_t             ws         = 0;
};

// Key: (device, ws_bytes, rows, n, k, align_key, ldc). align_key = al_a | al_b << 8 | al_c << 16 | bit 24 (BF16
// OUTER_VEC_32F) | bit 25 (autotune) | bit 26 (v0.14 raw_bf16: CUDA_R_16BF raw D, or for OUTER_VEC entries "the
// prefer_f32 alternative is the raw-BF16 path") so CUDA_R_16BF and CUDA_R_32F algos / decisions never collide.
using LtKey = std::tuple<int, uint64_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>;

// v0.22 FP8_FUSED_MMA decision key: (device, rows, n, k, v22 mode). Per epilogue mode because the costs differ per
// mode: the cuBLASLt side of HcWrite (+ y_discard) pays a separate epilogue kernel re-reading raw / y plus the dense y store
// that the fused kHcDropY kernel skips, so a plain-y decision must not leak into HcWrite calls of the same shape (or
// vice versa). Consequence: plain and fused (HcWrite / hc_mix) calls of one shape may take different GEMMs, so they
// agree within <= 2 BF16 ULP rather than bitwise once autotuning (rows >= kFp8AutotuneMinRows) is live.
using V22Key = std::tuple<int, uint32_t, uint32_t, uint32_t, uint32_t>;

struct LtState {
    std::mutex                                     mu;
    std::map<int, cublasLtHandle_t>                handles;
    std::map<std::pair<int, uintptr_t>, LtWorkspace> workspaces;
    std::map<LtKey, LtAlgo>                        algos;
    std::map<int, LtWorkspace>                     scrubs; // v0.17: per-device kFp8ColdScrubBytes L2 scrub buffer
    std::map<V22Key, bool>                         v22;    // v0.22: true => fused v22 beat cuBLASLt (+ epilogue)
};

LtState& lt_state() {
    static LtState* st = new LtState();
    return *st;
}

uint32_t ptr_align_128(const void* p) noexcept {
    const uintptr_t v = reinterpret_cast<uintptr_t>(p);
    if (v == 0u) {
        return 128u;
    }
    const uintptr_t low = v & (~v + 1u);
    return low >= 128u ? 128u : static_cast<uint32_t>(low);
}

const char* lt_status_name(cublasStatus_t st) noexcept {
    switch (st) {
    case CUBLAS_STATUS_SUCCESS: return "CUBLAS_STATUS_SUCCESS";
    case CUBLAS_STATUS_NOT_INITIALIZED: return "CUBLAS_STATUS_NOT_INITIALIZED";
    case CUBLAS_STATUS_ALLOC_FAILED: return "CUBLAS_STATUS_ALLOC_FAILED";
    case CUBLAS_STATUS_INVALID_VALUE: return "CUBLAS_STATUS_INVALID_VALUE";
    case CUBLAS_STATUS_ARCH_MISMATCH: return "CUBLAS_STATUS_ARCH_MISMATCH";
    case CUBLAS_STATUS_EXECUTION_FAILED: return "CUBLAS_STATUS_EXECUTION_FAILED";
    case CUBLAS_STATUS_INTERNAL_ERROR: return "CUBLAS_STATUS_INTERNAL_ERROR";
    case CUBLAS_STATUS_NOT_SUPPORTED: return "CUBLAS_STATUS_NOT_SUPPORTED";
    default: return "CUBLAS_STATUS_<other>";
    }
}

Status lt_err(cublasStatus_t st, const char* what) {
    return Status::Err(ErrorCode::BackendError, std::string(what) + ": " + lt_status_name(st));
}

struct LtDescs {
    cublasLtMatmulDesc_t       op   = nullptr;
    cublasLtMatrixLayout_t     a    = nullptr;
    cublasLtMatrixLayout_t     b    = nullptr;
    cublasLtMatrixLayout_t     c    = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;

    LtDescs() = default;
    LtDescs(const LtDescs&) = delete;
    LtDescs& operator=(const LtDescs&) = delete;
    ~LtDescs() {
        if (pref != nullptr) {
            cublasLtMatmulPreferenceDestroy(pref);
        }
        if (c != nullptr) {
            cublasLtMatrixLayoutDestroy(c);
        }
        if (b != nullptr) {
            cublasLtMatrixLayoutDestroy(b);
        }
        if (a != nullptr) {
            cublasLtMatrixLayoutDestroy(a);
        }
        if (op != nullptr) {
            cublasLtMatmulDescDestroy(op);
        }
    }
};

#define QW4F_LT(expr, what)                   \
    do {                                      \
        const cublasStatus_t _ls = (expr);    \
        if (_ls != CUBLAS_STATUS_SUCCESS) {   \
            return lt_err(_ls, (what));       \
        }                                     \
    } while (0)

struct LtPrepared {
    cublasLtHandle_t                handle  = nullptr;
    LtWorkspace                     ws{};
    LtAlgo                          algo{};
    LtKey                           key{};
    cublasLtMatmulHeuristicResult_t cands[kMaxLtHeuristicAlgos]{};
    int                             n_cands = 0;
    bool                            ready   = false;
};

// Plan request. vec = false: C = D = raw F32 [rows, n] (ld n), or with raw_bf16 a raw CUDA_R_16BF D (ld ldc: y_stride
// in place, n in scratch). vec = true: C = D = BF16 y (ld ldc) with OUTER_VEC_32F scaling (A scale = row_scale [n],
// B scale = x_scale [rows]); scale pointers may be null while prewarming. For vec requests raw_bf16 only tags the key
// (the cached prefer_f32 decision was made against the raw-BF16 alternative).
struct LtReq {
    const void* w        = nullptr;
    const void* x_fp8    = nullptr;
    const void* c        = nullptr;
    const void* a_scale  = nullptr;
    const void* b_scale  = nullptr;
    uint32_t    rows     = 0;
    uint32_t    n        = 0;
    uint32_t    k        = 0;
    uint32_t    ldc      = 0;
    bool        vec      = false;
    bool        raw_bf16 = false;
};

uint32_t low_align_128(uint64_t v) noexcept {
    if (v == 0u) {
        return 128u;
    }
    const uint64_t low = v & (~v + 1u);
    return low >= 128u ? 128u : static_cast<uint32_t>(low);
}

Status prepare_lt_fp8(cudaStream_t st, const LtReq& q, LtDescs* d, LtPrepared* out, bool autotune) {
    out->ready   = false;
    out->n_cands = 0;
    const void*    w      = q.w;
    const void*    x_fp8  = q.x_fp8;
    const uint32_t rows   = q.rows;
    const uint32_t n      = q.n;
    const uint32_t k      = q.k;
    const bool     vec    = q.vec;
    // D element type CUDA_R_16BF; BF16-D heuristic errors degrade to "not handled" (caller falls back to raw F32).
    const bool     d_bf16 = vec || q.raw_bf16;
#if !QW4F_HAVE_OUTER_VEC
    if (vec) {
        return Status::Ok(); // toolkit predates OUTER_VEC_32F: not handled -> raw_f32 fallback
    }
#endif
    int dev = 0;
    {
        const cudaError_t ce = cudaGetDevice(&dev);
        if (ce != cudaSuccess) {
            return cuda_status(ce, "fp8row_gemm_mma: cudaGetDevice");
        }
    }

    LtState& S = lt_state();
    {
        std::lock_guard<std::mutex> lk(S.mu);
        auto hit = S.handles.find(dev);
        if (hit == S.handles.end()) {
            cublasLtHandle_t h = nullptr;
            QW4F_LT(cublasLtCreate(&h), "fp8row_gemm_mma: cublasLtCreate");
            hit = S.handles.emplace(dev, h).first;
        }
        out->handle = hit->second;
        const std::pair<int, uintptr_t> wk{dev, reinterpret_cast<uintptr_t>(st)};
        auto wit = S.workspaces.find(wk);
        if (wit == S.workspaces.end()) {
            LtWorkspace nw{};
            if (cudaMalloc(&nw.ptr, kLtWorkspaceBytes) == cudaSuccess) {
                nw.bytes = kLtWorkspaceBytes;
            } else {
                (void)cudaGetLastError();
                nw.ptr   = nullptr;
                nw.bytes = 0;
            }
            wit = S.workspaces.emplace(wk, nw).first;
        }
        out->ws = wit->second;
    }

    const uint32_t al_a = w != nullptr ? ptr_align_128(w) : 128u;
    const uint32_t al_b = x_fp8 != nullptr ? ptr_align_128(x_fp8) : 128u;
    // C / D alignment = pointer alignment AND leading-dimension byte alignment (BF16 y rows may be padded).
    const uint32_t ebytes = d_bf16 ? 2u : 4u;
    uint32_t       al_c   = q.c != nullptr ? ptr_align_128(q.c) : 128u;
    al_c                  = std::min(al_c, low_align_128(uint64_t(q.ldc) * ebytes));
    if (al_a < 16u || al_b < 16u || al_c < 16u) {
        return Status::Ok(); // not handled: FP8 tensor cores require >= 16B alignment
    }
    const uint32_t align_key = al_a | (al_b << 8) | (al_c << 16) | (vec ? (1u << 24) : 0u) |
                               (autotune ? (1u << 25) : 0u) | (q.raw_bf16 ? (1u << 26) : 0u);

    QW4F_LT(cublasLtMatmulDescCreate(&d->op, CUBLAS_COMPUTE_32F, CUDA_R_32F), "fp8row_gemm_mma: MatmulDescCreate");
    const cublasOperation_t op_t = CUBLAS_OP_T;
    const cublasOperation_t op_n = CUBLAS_OP_N;
    QW4F_LT(cublasLtMatmulDescSetAttribute(d->op, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t)),
            "fp8row_gemm_mma: TRANSA");
    QW4F_LT(cublasLtMatmulDescSetAttribute(d->op, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)),
            "fp8row_gemm_mma: TRANSB");
#if QW4F_HAVE_OUTER_VEC
    if (vec) {
        // Any failure to configure the vec scale modes means "OUTER_VEC unsupported" -> caller falls back.
        const cublasLtMatmulMatrixScale_t mode = CUBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F;
        if (cublasLtMatmulDescSetAttribute(d->op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &mode, sizeof(mode)) !=
                CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulDescSetAttribute(d->op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &mode, sizeof(mode)) !=
                CUBLAS_STATUS_SUCCESS) {
            return Status::Ok();
        }
        // Prewarm has no real scale vectors yet: hand the heuristic non-null (16B-aligned workspace) placeholders;
        // the real pointers are re-set on the per-call descriptor, the cached algorithm is pointer-independent.
        if (q.a_scale != nullptr || out->ws.ptr != nullptr) {
            const void* p = q.a_scale != nullptr ? q.a_scale : out->ws.ptr;
            if (cublasLtMatmulDescSetAttribute(d->op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &p, sizeof(p)) !=
                CUBLAS_STATUS_SUCCESS) {
                return Status::Ok();
            }
        }
        if (q.b_scale != nullptr || out->ws.ptr != nullptr) {
            const void* p = q.b_scale != nullptr ? q.b_scale : out->ws.ptr;
            if (cublasLtMatmulDescSetAttribute(d->op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &p, sizeof(p)) !=
                CUBLAS_STATUS_SUCCESS) {
                return Status::Ok();
            }
        }
    }
#endif
    QW4F_LT(cublasLtMatrixLayoutCreate(&d->a, CUDA_R_8F_E4M3, k, n, int64_t(k)), "fp8row_gemm_mma: layout A");
    QW4F_LT(cublasLtMatrixLayoutCreate(&d->b, CUDA_R_8F_E4M3, k, rows, int64_t(k)), "fp8row_gemm_mma: layout B");
    QW4F_LT(cublasLtMatrixLayoutCreate(&d->c, d_bf16 ? CUDA_R_16BF : CUDA_R_32F, n, rows, int64_t(q.ldc)),
            "fp8row_gemm_mma: layout C");

    const LtKey key{dev, out->ws.bytes, rows, n, k, align_key, q.ldc};
    out->key    = key;
    bool cached = false;
    {
        std::lock_guard<std::mutex> lk(S.mu);
        auto it = S.algos.find(key);
        if (it != S.algos.end()) {
            out->algo = it->second;
            cached    = true;
        }
    }
    const bool need_heuristic = !cached || (autotune && out->algo.ok && !out->algo.tuned && w != nullptr);
    if (need_heuristic) {
        QW4F_LT(cublasLtMatmulPreferenceCreate(&d->pref), "fp8row_gemm_mma: PreferenceCreate");
        const uint64_t ws_bytes = out->ws.bytes;
        QW4F_LT(cublasLtMatmulPreferenceSetAttribute(d->pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes,
                                                     sizeof(ws_bytes)),
                "fp8row_gemm_mma: MAX_WORKSPACE_BYTES");
        QW4F_LT(cublasLtMatmulPreferenceSetAttribute(d->pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, &al_a,
                                                     sizeof(al_a)),
                "fp8row_gemm_mma: MIN_ALIGNMENT_A");
        QW4F_LT(cublasLtMatmulPreferenceSetAttribute(d->pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES, &al_b,
                                                     sizeof(al_b)),
                "fp8row_gemm_mma: MIN_ALIGNMENT_B");
        QW4F_LT(cublasLtMatmulPreferenceSetAttribute(d->pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, &al_c,
                                                     sizeof(al_c)),
                "fp8row_gemm_mma: MIN_ALIGNMENT_C");
        QW4F_LT(cublasLtMatmulPreferenceSetAttribute(d->pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES, &al_c,
                                                     sizeof(al_c)),
                "fp8row_gemm_mma: MIN_ALIGNMENT_D");
        // v0.17 FP8_COLD_TUNE: always request every candidate (the heuristic's first pick is unchanged, so the
        // non-autotune choice below stays cands[first_ok]); rollback restores req_count 1 when not autotuning.
        const int            req_count = (autotune || fp8_cold_tune_enabled()) ? kMaxLtHeuristicAlgos : 1;
        const cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(out->handle, d->op, d->a, d->b, d->c, d->c, d->pref,
                                                                 req_count, out->cands, &out->n_cands);
        if (!cached) {
            int first_ok  = -1;
            int valid_cnt = 0;
            if (hs == CUBLAS_STATUS_SUCCESS && out->n_cands > 0) {
                for (int i = 0; i < out->n_cands; ++i) {
                    if (out->cands[i].state == CUBLAS_STATUS_SUCCESS &&
                        static_cast<uint64_t>(out->cands[i].workspaceSize) <= out->ws.bytes) {
                        if (first_ok < 0) {
                            first_ok = i;
                        }
                        ++valid_cnt;
                    }
                }
            }
            if (first_ok >= 0) {
                out->algo.ok    = true;
                out->algo.algo  = out->cands[first_ok].algo;
                out->algo.ws    = static_cast<uint64_t>(out->cands[first_ok].workspaceSize);
                out->algo.tuned = !autotune || (!vec && valid_cnt <= 1);
            } else if (!d_bf16 && hs != CUBLAS_STATUS_SUCCESS && hs != CUBLAS_STATUS_NOT_SUPPORTED &&
                       hs != CUBLAS_STATUS_INVALID_VALUE) {
                return lt_err(hs, "fp8row_gemm_mma: cublasLtMatmulAlgoGetHeuristic");
            } else {
                out->algo.ok    = false;
                out->algo.tuned = true;
            }
            std::lock_guard<std::mutex> lk(S.mu);
            S.algos[key] = out->algo; // cache negative heuristic too so unsupported shapes never re-query
        } else if (hs != CUBLAS_STATUS_SUCCESS || out->n_cands <= 0) {
            out->algo.tuned = true;
            std::lock_guard<std::mutex> lk(S.mu);
            S.algos[key] = out->algo;
        }
    }
    if (!out->algo.ok || out->algo.ws > out->ws.bytes) {
        return Status::Ok();
    }
    out->ready = true;
    return Status::Ok();
}

struct CudaEventPair {
    cudaEvent_t e0 = nullptr;
    cudaEvent_t e1 = nullptr;
    CudaEventPair() = default;
    CudaEventPair(const CudaEventPair&) = delete;
    CudaEventPair& operator=(const CudaEventPair&) = delete;
    ~CudaEventPair() {
        if (e1 != nullptr) {
            (void)cudaEventDestroy(e1);
        }
        if (e0 != nullptr) {
            (void)cudaEventDestroy(e0);
        }
    }
    Status init() {
        cudaError_t ce = cudaEventCreate(&e0);
        if (ce != cudaSuccess) {
            return cuda_status(ce, "fp8row_gemm_mma: cudaEventCreate");
        }
        ce = cudaEventCreate(&e1);
        if (ce != cudaSuccess) {
            return cuda_status(ce, "fp8row_gemm_mma: cudaEventCreate");
        }
        return Status::Ok();
    }
};

void lock_cached_algo(const LtKey& key, const LtAlgo& algo) {
    LtState& S = lt_state();
    std::lock_guard<std::mutex> lk(S.mu);
    S.algos[key] = algo;
}

// v0.17 FP8_COLD_TUNE: per-device kFp8ColdScrubBytes buffer (lazily allocated, freed by release_resources). Only ever
// called from non-capturing autotune paths. nullptr (allocation failed, cached) => callers fall back to hot timing.
void* cold_scrub_buffer() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return nullptr;
    }
    LtState&                    S = lt_state();
    std::lock_guard<std::mutex> lk(S.mu);
    auto                        it = S.scrubs.find(dev);
    if (it == S.scrubs.end()) {
        LtWorkspace sb{};
        if (cudaMalloc(&sb.ptr, kFp8ColdScrubBytes) == cudaSuccess) {
            sb.bytes = kFp8ColdScrubBytes;
        } else {
            (void)cudaGetLastError();
            sb.ptr   = nullptr;
            sb.bytes = 0;
        }
        it = S.scrubs.emplace(dev, sb).first;
    }
    return it->second.ptr;
}

// v0.17 FP8_COLD_TUNE timing: `reps` x (32 MiB cudaMemsetAsync L2 scrub -> e0 -> run() -> e1 -> sync), so each rep
// starts with weights / activations evicted from L2 (the prefill steady state, where a layer's weights are never
// L2-resident). *ms_per_rep = mean of the timed regions only (the scrub itself is excluded).
template <typename F>
Status time_cold_reps(cudaStream_t st, const CudaEventPair& ev, void* scrub, int reps, F&& run, float* ms_per_rep) {
    *ms_per_rep = 1.0e30f;
    float total = 0.0f;
    for (int rep = 0; rep < reps; ++rep) {
        cudaError_t ce = cudaMemsetAsync(scrub, (rep & 1) != 0 ? 0x5A : 0xA5, static_cast<size_t>(kFp8ColdScrubBytes),
                                         st);
        if (ce == cudaSuccess) {
            ce = cudaEventRecord(ev.e0, st);
        }
        if (ce != cudaSuccess) {
            return cuda_status(ce, "fp8row_gemm_mma: cold-L2 scrub / cudaEventRecord");
        }
        const Status rs = run();
        if (!rs.ok()) {
            return rs;
        }
        ce = cudaEventRecord(ev.e1, st);
        if (ce == cudaSuccess) {
            ce = cudaEventSynchronize(ev.e1);
        }
        float ms = 0.0f;
        if (ce == cudaSuccess) {
            ce = cudaEventElapsedTime(&ms, ev.e0, ev.e1);
        }
        if (ce != cudaSuccess) {
            return cuda_status(ce, "fp8row_gemm_mma: cold-L2 autotune event");
        }
        total += ms;
    }
    *ms_per_rep = total / float(reps > 0 ? reps : 1);
    return Status::Ok();
}

int lt_algo_id(const cublasLtMatmulAlgo_t& algo) noexcept {
    int    id = -1;
    size_t wr = 0;
    if (cublasLtMatmulAlgoConfigGetAttribute(&algo, CUBLASLT_ALGO_CONFIG_ID, &id, sizeof(id), &wr) !=
        CUBLAS_STATUS_SUCCESS) {
        id = -1;
    }
    return id;
}

void log_tuned_plan(const LtPrepared& prep, int n_eval, int n_timed, int best_idx, float best_ms, float cand0_ms,
                    bool cold) {
    if (!tune_log_enabled()) {
        return;
    }
    const LtKey& k = prep.key;
    std::fprintf(stderr,
                 "[stator fp8 tune] rows=%u n=%u k=%u ldc=%u align=0x%08x %s cands=%d timed=%d best=%d algo_id=%d "
                 "best_ms=%.4f cand0_ms=%.4f\n",
                 static_cast<unsigned>(std::get<2>(k)), static_cast<unsigned>(std::get<3>(k)),
                 static_cast<unsigned>(std::get<4>(k)), static_cast<unsigned>(std::get<6>(k)),
                 static_cast<unsigned>(std::get<5>(k)), cold ? "cold-L2" : "hot-L2", n_eval, n_timed, best_idx,
                 best_idx >= 0 ? lt_algo_id(prep.cands[best_idx].algo) : -1, static_cast<double>(best_ms),
                 static_cast<double>(cand0_ms));
}

Status autotune_lt_cands(cudaStream_t st, const LtDescs& d, LtPrepared* prep, const void* w_ptr, const void* xf_ptr,
                         void* out_ptr, float* best_ms_out) {
    *best_ms_out = 0.0f;
    if (!prep->ready || prep->n_cands <= 0) {
        return Status::Ok();
    }
    CudaEventPair ev;
    const Status  is = ev.init();
    if (!is.ok()) {
        return is;
    }

    const float alpha                           = 1.0f;
    const float beta                            = 0.0f;
    float       cand_ms[kMaxLtHeuristicAlgos]   = {};
    bool        cand_valid[kMaxLtHeuristicAlgos] = {};
    const int   n_eval                          = prep->n_cands < kMaxLtHeuristicAlgos ? prep->n_cands : kMaxLtHeuristicAlgos;
    // v0.17 FP8_COLD_TUNE: per-candidate cold-L2 timing (live env read; hot v0.11 timing when rolled back or the
    // scrub buffer is unavailable). Cold mode reports ms per rep; hot mode keeps the v0.11 summed 4-rep value.
    void* const scrub = fp8_cold_tune_enabled() ? cold_scrub_buffer() : nullptr;
    const bool  cold  = scrub != nullptr;
    int         n_timed = 0;

    for (int i = 0; i < n_eval; ++i) {
        if (prep->cands[i].state != CUBLAS_STATUS_SUCCESS ||
            static_cast<uint64_t>(prep->cands[i].workspaceSize) > prep->ws.bytes) {
            continue;
        }
        const cublasStatus_t ws = cublasLtMatmul(prep->handle, d.op, &alpha, w_ptr, d.a, xf_ptr, d.b, &beta, out_ptr,
                                                 d.c, out_ptr, d.c, &prep->cands[i].algo, prep->ws.ptr,
                                                 static_cast<size_t>(prep->ws.bytes), st);
        if (ws == CUBLAS_STATUS_NOT_SUPPORTED || ws == CUBLAS_STATUS_INVALID_VALUE) {
            (void)cudaGetLastError();
            continue;
        }
        if (ws != CUBLAS_STATUS_SUCCESS) {
            return lt_err(ws, "fp8row_gemm_mma: autotune cublasLtMatmul");
        }
        const cudaError_t wce = cudaGetLastError();
        if (wce != cudaSuccess) {
            return cuda_status(wce, "fp8row_gemm_mma: autotune warmup");
        }

        if (cold) {
            const cublasLtMatmulAlgo_t* algo_i = &prep->cands[i].algo;
            float                       cms    = 0.0f;
            const Status                cs     = time_cold_reps(
                st, ev, scrub, 3,
                [&]() -> Status {
                    const cublasStatus_t ts = cublasLtMatmul(prep->handle, d.op, &alpha, w_ptr, d.a, xf_ptr, d.b,
                                                             &beta, out_ptr, d.c, out_ptr, d.c, algo_i, prep->ws.ptr,
                                                             static_cast<size_t>(prep->ws.bytes), st);
                    return ts == CUBLAS_STATUS_SUCCESS ? Status::Ok()
                                                       : lt_err(ts, "fp8row_gemm_mma: cold autotune cublasLtMatmul");
                },
                &cms);
            if (!cs.ok()) {
                return cs;
            }
            cand_ms[i]    = cms;
            cand_valid[i] = true;
            ++n_timed;
            continue;
        }

        cudaError_t ce = cudaEventRecord(ev.e0, st);
        if (ce != cudaSuccess) {
            return cuda_status(ce, "fp8row_gemm_mma: cudaEventRecord");
        }
        for (int rep = 0; rep < 4; ++rep) {
            const cublasStatus_t ts = cublasLtMatmul(prep->handle, d.op, &alpha, w_ptr, d.a, xf_ptr, d.b, &beta,
                                                     out_ptr, d.c, out_ptr, d.c, &prep->cands[i].algo, prep->ws.ptr,
                                                     static_cast<size_t>(prep->ws.bytes), st);
            if (ts != CUBLAS_STATUS_SUCCESS) {
                return lt_err(ts, "fp8row_gemm_mma: autotune timed cublasLtMatmul");
            }
        }
        ce = cudaEventRecord(ev.e1, st);
        if (ce == cudaSuccess) {
            ce = cudaEventSynchronize(ev.e1);
        }
        float ms = 0.0f;
        if (ce == cudaSuccess) {
            ce = cudaEventElapsedTime(&ms, ev.e0, ev.e1);
        }
        if (ce != cudaSuccess) {
            return cuda_status(ce, "fp8row_gemm_mma: autotune event");
        }
        cand_ms[i]    = ms;
        cand_valid[i] = true;
        ++n_timed;
    }

    const int best_idx = fp8_autotune_select_best(cand_ms, cand_valid, n_eval);
    {
        float cand0_ms = -1.0f;
        for (int i = 0; i < n_eval; ++i) {
            if (cand_valid[i]) {
                cand0_ms = cand_ms[i];
                break;
            }
        }
        log_tuned_plan(*prep, n_eval, n_timed, best_idx, best_idx >= 0 ? cand_ms[best_idx] : -1.0f, cand0_ms, cold);
    }
    if (best_idx >= 0) {
        prep->algo.ok    = true;
        prep->algo.tuned = true;
        prep->algo.algo  = prep->cands[best_idx].algo;
        prep->algo.ws    = static_cast<uint64_t>(prep->cands[best_idx].workspaceSize);
        *best_ms_out     = cand_ms[best_idx];
    } else {
        prep->algo.ok    = false;
        prep->algo.tuned = true;
        prep->ready      = false;
    }
    lock_cached_algo(prep->key, prep->algo);
    return Status::Ok();
}

Status launch_fp8row_epilogue(cudaStream_t st, const float* raw_f32, const float* x_scale, const float* row_scale,
                              void* y, uint16_t* hc_x, const uint16_t* hc_inj, const Qw4Fp8EpilogueParams& ep,
                              const char* label) {
    const bool      vec4_en = !env_value_disables(std::getenv("STATOR_NO_V13_FP8_EPI_VEC4"));
    const uintptr_t y_req   = (ep.out_f32 != 0u) ? 15u : 7u;
    const bool      hc_ok   = (ep.hc_fuse == 0u) ||
                              (((ep.hc_row_stride & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(hc_x) & 7u) == 0u));
    const bool      vec4_ok = vec4_en && (ep.n & 3u) == 0u && (ep.y_stride & 3u) == 0u &&
                              ((reinterpret_cast<uintptr_t>(raw_f32) & 15u) == 0u) &&
                              ((reinterpret_cast<uintptr_t>(row_scale) & 15u) == 0u) &&
                              ((reinterpret_cast<uintptr_t>(y) & y_req) == 0u) && hc_ok;
    if (vec4_ok) {
        qw4_fp8row_epilogue_vec4<<<dim3(q4::qw4_ceil_div(ep.n, 512u), ep.rows), dim3(128), 0, st>>>(
            raw_f32, x_scale, row_scale, y, hc_x, hc_inj, ep);
        return last_launch(label);
    }
    qw4_fp8row_epilogue<<<dim3(q4::qw4_ceil_div(ep.n, 256u), ep.rows), dim3(256), 0, st>>>(
        raw_f32, x_scale, row_scale, y, hc_x, hc_inj, ep);
    return last_launch(label);
}

// v0.14 FP8_RAW_BF16 epilogue dispatch: vec8 when every 16B / stride-of-8 precondition holds, else scalar.
// raw_bf16 == y (with raw_ld == y_stride) selects the in-place (L2-resident, non-streaming) vec8 variant.
// v0.20 (v20 = hc_epi_v2_enabled() read once by the caller): hc_fuse + y_discard on the V2<4> path runs
// qw4_fp8row_epilogue_bf16_v20 (no y store). Every other case (incl. y_discard on a non-V2 path) writes y as before.
Status launch_fp8row_epilogue_bf16(cudaStream_t st, const uint16_t* raw_bf16, uint32_t raw_ld, const float* x_scale,
                                   const float* row_scale, uint16_t* y, uint16_t* hc_x, const uint16_t* hc_inj,
                                   const Qw4Fp8EpilogueParams& ep, const char* label, bool v20 = false,
                                   bool y_discard = false) {
    const auto al16 = [](const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u; };
    const bool inplace = static_cast<const void*>(raw_bf16) == static_cast<const void*>(y) && raw_ld == ep.y_stride;
    const bool hc_ok   = (ep.hc_fuse == 0u) || (((ep.hc_row_stride & 7u) == 0u) && al16(hc_x));
    const bool vec8_ok = (ep.n & 7u) == 0u && (raw_ld & 7u) == 0u && (ep.y_stride & 7u) == 0u && al16(raw_bf16) &&
                         al16(y) && al16(row_scale) && hc_ok;
    if (vec8_ok) {
        // v0.19.0 V2: no HcWrite, or HcWrite with hc_count == 4 whose hc_x span overlaps neither y nor raw (the V2
        // kernel loads hc_x before storing y). Else / STATOR_NO_V19_FP8_EPILOGUE_V2: the v0.14 kernel. BITWISE equal.
        if (fp8_epilogue_v2_enabled()) {
            const uint64_t y_bytes  = (ep.rows == 0u) ? 0u : (uint64_t(ep.rows - 1u) * ep.y_stride + ep.n) * 2u;
            const uint64_t r_bytes  = (ep.rows == 0u) ? 0u : (uint64_t(ep.rows - 1u) * raw_ld + ep.n) * 2u;
            const uint64_t hc_bytes = (ep.rows == 0u || ep.hc_fuse == 0u)
                                          ? 0u
                                          : (uint64_t(ep.rows - 1u) * ep.hc_row_stride + uint64_t(ep.hc_count) * ep.n) * 2u;
            const dim3 grid_v2(q4::qw4_ceil_div(ep.n, 2048u), ep.rows);
            const bool hc4_ok = ep.hc_fuse != 0u && ep.hc_count == 4u &&
                                !byte_ranges_overlap(hc_x, hc_bytes, y, y_bytes) &&
                                !byte_ranges_overlap(hc_x, hc_bytes, raw_bf16, r_bytes);
            // v0.20 HC_EPI_V2: only the hc_fuse + discarded-y case changes kernel (V2<4> minus the dead y store);
            // no-HcWrite (V2<0>, 36 regs) and y-kept HcWrite (V2<4>, 72 regs) stay on the high-occupancy V2 kernels.
            if (v20 && y_discard && hc4_ok) {
                qw4_fp8row_epilogue_bf16_v20<<<grid_v2, dim3(128), 0, st>>>(raw_bf16, x_scale, row_scale, hc_inj, hc_x,
                                                                            ep, raw_ld, inplace ? 1u : 0u);
                return counted_launch(g_v20_epi_launches, label);
            }
            if (ep.hc_fuse == 0u) {
                qw4_fp8row_epilogue_bf16_vec8_v2<0u><<<grid_v2, dim3(128), 0, st>>>(
                    raw_bf16, x_scale, row_scale, y, hc_x, hc_inj, ep, raw_ld, inplace ? 1u : 0u);
                return last_launch(label);
            }
            if (hc4_ok) {
                qw4_fp8row_epilogue_bf16_vec8_v2<4u><<<grid_v2, dim3(128), 0, st>>>(
                    raw_bf16, x_scale, row_scale, y, hc_x, hc_inj, ep, raw_ld, inplace ? 1u : 0u);
                return last_launch(label);
            }
        }
        qw4_fp8row_epilogue_bf16_vec8<<<dim3(q4::qw4_ceil_div(ep.n, 1024u), ep.rows), dim3(128), 0, st>>>(
            raw_bf16, x_scale, row_scale, y, hc_x, hc_inj, ep, raw_ld, inplace ? 1u : 0u);
        return last_launch(label);
    }
    qw4_fp8row_epilogue_bf16<<<dim3(q4::qw4_ceil_div(ep.n, 256u), ep.rows), dim3(256), 0, st>>>(
        raw_bf16, x_scale, row_scale, y, hc_x, hc_inj, ep, raw_ld);
    return last_launch(label);
}

// Times (raw GEMM -> scaled epilogue) x 2 after one warm-up. raw_bf16 = false: CUDA_R_32F raw in rf_ptr (ld n) +
// qw4_fp8row_epilogue*; raw_bf16 = true: CUDA_R_16BF raw in rf_ptr (ld raw_ld; may be y itself) + the BF16 epilogue.
Status time_raw_with_epilogue(cudaStream_t st, const LtDescs& d, const LtPrepared& prep, const void* w_ptr,
                              const void* xf_ptr, void* rf_ptr, bool raw_bf16, uint32_t raw_ld, const float* x_scale,
                              const float* row_scale, void* y_ptr, uint32_t rows, uint32_t n, uint32_t ys,
                              float* ms_out) {
    *ms_out = 1.0e30f;
    CudaEventPair ev;
    const Status  is = ev.init();
    if (!is.ok()) {
        return is;
    }
    const float          alpha = 1.0f;
    const float          beta  = 0.0f;
    Qw4Fp8EpilogueParams ep{};
    ep.rows     = rows;
    ep.n        = n;
    ep.y_stride = ys;
    ep.out_f32  = 0u;
    ep.hc_fuse  = 0u;
    auto run_once = [&]() -> Status {
        const cublasStatus_t ms = cublasLtMatmul(prep.handle, d.op, &alpha, w_ptr, d.a, xf_ptr, d.b, &beta, rf_ptr,
                                                 d.c, rf_ptr, d.c, &prep.algo.algo, prep.ws.ptr,
                                                 static_cast<size_t>(prep.ws.bytes), st);
        if (ms != CUBLAS_STATUS_SUCCESS) {
            return lt_err(ms, raw_bf16 ? "fp8row_gemm_mma: autotune raw-bf16 cublasLtMatmul"
                                       : "fp8row_gemm_mma: autotune f32 cublasLtMatmul");
        }
        if (raw_bf16) {
            return launch_fp8row_epilogue_bf16(st, static_cast<const uint16_t*>(rf_ptr), raw_ld, x_scale, row_scale,
                                               static_cast<uint16_t*>(y_ptr), nullptr, nullptr, ep,
                                               "qw4_fp8row_epilogue_bf16 (autotune)");
        }
        return launch_fp8row_epilogue(st, static_cast<const float*>(rf_ptr), x_scale, row_scale, y_ptr, nullptr,
                                      nullptr, ep, "qw4_fp8row_epilogue (autotune)");
    };

    Status st_w = run_once();
    if (!st_w.ok()) {
        return st_w;
    }
    // v0.17 FP8_COLD_TUNE: same cold-L2 per-rep metric as autotune_lt_cands, so the OUTER_VEC vs raw+epilogue
    // prefer_f32 decision compares like with like (hot rollback keeps the v0.11 summed 2-rep value).
    if (fp8_cold_tune_enabled()) {
        void* const scrub = cold_scrub_buffer();
        if (scrub != nullptr) {
            return time_cold_reps(st, ev, scrub, 2, run_once, ms_out);
        }
    }
    cudaError_t ce = cudaEventRecord(ev.e0, st);
    if (ce != cudaSuccess) {
        return cuda_status(ce, "fp8row_gemm_mma: cudaEventRecord");
    }
    for (int rep = 0; rep < 2; ++rep) {
        Status st_t = run_once();
        if (!st_t.ok()) {
            return st_t;
        }
    }
    ce = cudaEventRecord(ev.e1, st);
    if (ce == cudaSuccess) {
        ce = cudaEventSynchronize(ev.e1);
    }
    float ms = 0.0f;
    if (ce == cudaSuccess) {
        ce = cudaEventElapsedTime(&ms, ev.e0, ev.e1);
    }
    if (ce != cudaSuccess) {
        return cuda_status(ce, "fp8row_gemm_mma: autotune raw+epi event");
    }
    *ms_out = ms;
    return Status::Ok();
}

// ---------------------------------------------------------------------------------------------------------------
// v0.22 FP8_FUSED_MMA host side.
// ---------------------------------------------------------------------------------------------------------------

// Set while fp8row_gemm_mma must not consider v22 on this thread: the cuBLASLt baseline timed by v22_tune (recursive
// fp8row_gemm_mma calls) and prewarm_fp8row_gemm's temp-buffer tune (the fused-vs-cuBLASLt decision is taken on the
// first real eager call of a shape, in that call's epilogue mode).
thread_local bool t_v22_inhibit = false;

struct V22Inhibit {
    bool prev;
    V22Inhibit() : prev(t_v22_inhibit) { t_v22_inhibit = true; }
    ~V22Inhibit() { t_v22_inhibit = prev; }
    V22Inhibit(const V22Inhibit&)            = delete;
    V22Inhibit& operator=(const V22Inhibit&) = delete;
};

// STATOR_V22_FP8_FUSED_FORCE (test-only ENABLE flag, re-read live): truthy spellings only.
inline bool v22_force_enabled() noexcept {
    return env_value_truthy(std::getenv(kFp8FusedMmaV22ForceEnv));
}

// Device compute capability >= 8.9 (FP8 mma.sync). Hardware property cached per device id (env flags never cached).
bool v22_device_ok() noexcept {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    static constexpr int    kMaxCachedDevs = 16;
    static std::atomic<int> s_cc_plus_one[kMaxCachedDevs]{};
    if (dev >= 0 && dev < kMaxCachedDevs) {
        const int cached = s_cc_plus_one[dev].load(std::memory_order_relaxed);
        if (cached > 0) {
            return (cached - 1) >= 89;
        }
    }
    int maj = 0;
    int mnr = 0;
    if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    const int cc = maj * 10 + mnr;
    if (dev >= 0 && dev < kMaxCachedDevs) {
        s_cc_plus_one[dev].store(cc + 1, std::memory_order_relaxed);
    }
    return cc >= 89;
}

struct V22Plan {
    uint32_t     mode = kV22Plain;
    uint32_t     wm   = 2u;
    uint32_t     gx   = 1u;
    uint32_t     gy   = 1u;
    Qw4V22Params p{};
};

// Pure host eligibility + launch geometry (touches nothing). y_discard = the caller's EFFECTIVE flag (already gated on
// hc_epi_v2_enabled() && hc_fuse). False => v22 cannot run this call (shape / alignment / view size / aliasing).
bool v22_plan(const Fp8RowGemvArgs& a, bool y_discard, V22Plan* pl) noexcept {
    if (a.out_f32 || a.rows < kMmaMinRows || a.rows > 65535u || a.n == 0u || a.k == 0u || (a.n % 16u) != 0u ||
        (a.k % 16u) != 0u) {
        return false;
    }
    const uint64_t rows = a.rows;
    const uint32_t xs   = or_default(a.x_stride, a.k);
    const uint32_t ys   = or_default(a.y_stride, a.n);
    const uint32_t hs   = or_default(a.hc_row_stride, a.hc_count * a.n);
    const uint32_t is   = or_default(a.inj_stride, a.hc_count);
    if (!has(a.w, uint64_t(a.n) * a.k) || (a.w.dev_addr % 16u) != 0u || !has(a.x_fp8, rows * a.k) ||
        (a.x_fp8.dev_addr % 16u) != 0u || !has(a.x_scale, rows * 4u) || (a.x_scale.dev_addr % 4u) != 0u ||
        !has(a.row_scale, uint64_t(a.n) * 4u) || (a.row_scale.dev_addr % 4u) != 0u) {
        return false;
    }
    if (!a.prequantized_x && (xs < a.k || !has(a.x, span(a.rows, xs, a.k, 2u)) || (a.x.dev_addr % 2u) != 0u)) {
        return false;
    }
    uint32_t mode = kV22Plain;
    if (a.hc_mix_fuse) {
        if (a.hc_fuse || a.hc_mix_count != 4u || a.hc_mix_d_model == 0u || (a.hc_mix_d_model % 8u) != 0u ||
            a.n != 4u * a.hc_mix_d_model) {
            return false;
        }
        mode = a.hc_mix_from_rs ? kV22MixFromRs : kV22MixNormed;
    } else if (a.hc_fuse) {
        if (a.hc_count != 4u) {
            return false;
        }
        mode = y_discard ? kV22HcDropY : kV22HcKeepY;
    }
    const bool write_y = mode == kV22Plain || mode == kV22HcKeepY;
    const bool hc      = mode == kV22HcKeepY || mode == kV22HcDropY;
    const bool mix     = mode == kV22MixNormed || mode == kV22MixFromRs;

    // Read-only inputs every CTA streams; no output may alias any of them (or another output).
    uint64_t in_a[7]  = {a.x_fp8.dev_addr, a.x_scale.dev_addr, a.w.dev_addr, a.row_scale.dev_addr, 0u, 0u, 0u};
    uint64_t in_b[7]  = {rows * a.k, rows * 4u, uint64_t(a.n) * a.k, uint64_t(a.n) * 4u, 0u, 0u, 0u};
    uint32_t n_in     = 4u;
    uint64_t out_a[2] = {0u, 0u};
    uint64_t out_b[2] = {0u, 0u};
    uint32_t n_out    = 0u;
    if (write_y) {
        if (ys < a.n || !has(a.y, span(a.rows, ys, a.n, 2u)) || (a.y.dev_addr % 2u) != 0u) {
            return false;
        }
        out_a[n_out]   = a.y.dev_addr;
        out_b[n_out++] = span(a.rows, ys, a.n, 2u);
    }
    if (hc) {
        const uint64_t hb = span(a.rows, hs, 4u * a.n, 2u);
        const uint64_t ib = span(a.rows, is, 4u, 2u);
        if (hs < 4u * a.n || is < 4u || !has(a.hc_x, hb) || !has(a.hc_inj, ib) || (a.hc_x.dev_addr % 2u) != 0u ||
            (a.hc_inj.dev_addr % 2u) != 0u) {
            return false;
        }
        out_a[n_out]   = a.hc_x.dev_addr;
        out_b[n_out++] = hb;
        in_a[n_in]     = a.hc_inj.dev_addr;
        in_b[n_in++]   = ib;
    }
    if (mix) {
        const uint64_t ob = rows * a.hc_mix_d_model * 2u;
        const uint64_t xb = rows * a.n * 2u;
        if (!has(a.hc_mix_out, ob) || (a.hc_mix_out.dev_addr % 4u) != 0u) {
            return false;
        }
        if (a.hc_mix_from_rs) {
            if (!has(a.hc_mix_x, xb) || !has(a.hc_mix_rs, rows * 16u) || !has(a.hc_mix_w_norm, uint64_t(a.n) * 2u) ||
                (a.hc_mix_x.dev_addr % 4u) != 0u || (a.hc_mix_rs.dev_addr % 4u) != 0u ||
                (a.hc_mix_w_norm.dev_addr % 4u) != 0u) {
                return false;
            }
            in_a[n_in]   = a.hc_mix_x.dev_addr;
            in_b[n_in++] = xb;
            in_a[n_in]   = a.hc_mix_rs.dev_addr;
            in_b[n_in++] = rows * 16u;
            in_a[n_in]   = a.hc_mix_w_norm.dev_addr;
            in_b[n_in++] = uint64_t(a.n) * 2u;
        } else {
            if (!has(a.hc_mix_normed, xb) || (a.hc_mix_normed.dev_addr % 4u) != 0u) {
                return false;
            }
            in_a[n_in]   = a.hc_mix_normed.dev_addr;
            in_b[n_in++] = xb;
        }
        out_a[n_out]   = a.hc_mix_out.dev_addr;
        out_b[n_out++] = ob;
    }
    for (uint32_t o = 0u; o < n_out; ++o) {
        for (uint32_t i = 0u; i < n_in; ++i) {
            if (ranges_overlap(out_a[o], out_b[o], in_a[i], in_b[i])) {
                return false;
            }
        }
        for (uint32_t o2 = o + 1u; o2 < n_out; ++o2) {
            if (ranges_overlap(out_a[o], out_b[o], out_a[o2], out_b[o2])) {
                return false;
            }
        }
    }

    V22Plan        r{};
    Qw4V22Params&  p = r.p;
    p.x_fp8          = a.x_fp8.dev_ptr<const uint8_t>();
    p.x_scale        = a.x_scale.dev_ptr<const float>();
    p.w              = a.w.dev_ptr<const uint8_t>();
    p.row_scale      = a.row_scale.dev_ptr<const float>();
    p.y              = write_y ? a.y.dev_ptr<uint16_t>() : nullptr;
    p.hc_x           = hc ? a.hc_x.dev_ptr<uint16_t>() : nullptr;
    p.hc_inj         = hc ? a.hc_inj.dev_ptr<const uint16_t>() : nullptr;
    p.mix_normed     = (mix && !a.hc_mix_from_rs) ? a.hc_mix_normed.dev_ptr<const uint16_t>() : nullptr;
    p.mix_x          = (mix && a.hc_mix_from_rs) ? a.hc_mix_x.dev_ptr<const uint16_t>() : nullptr;
    p.mix_rs         = (mix && a.hc_mix_from_rs) ? a.hc_mix_rs.dev_ptr<const float>() : nullptr;
    p.mix_wn         = (mix && a.hc_mix_from_rs) ? a.hc_mix_w_norm.dev_ptr<const uint16_t>() : nullptr;
    p.mix_out        = mix ? a.hc_mix_out.dev_ptr<uint16_t>() : nullptr;
    p.rows           = a.rows;
    p.n              = a.n;
    p.k              = a.k;
    p.y_stride       = ys;
    p.hc_row_stride  = hs;
    p.inj_stride     = is;
    p.d_model        = mix ? a.hc_mix_d_model : 0u;
    p.y_pair         = (write_y && (a.y.dev_addr % 4u) == 0u && (ys % 2u) == 0u) ? 1u : 0u;
    p.hc_pair        = (hc && (a.hc_x.dev_addr % 4u) == 0u && (hs % 2u) == 0u) ? 1u : 0u;
    r.mode           = mode;
    r.gx             = mix ? q4::qw4_ceil_div(a.hc_mix_d_model, kV22MixBD) : q4::qw4_ceil_div(a.n, kV22BN);
    // BM = 32 (128 threads) when BM = 64 would leave fewer than 2 CTAs per SM (48 SMs on GB10).
    r.wm             = (uint64_t(r.gx) * q4::qw4_ceil_div(a.rows, 64u) < 96u) ? 1u : 2u;
    r.gy             = q4::qw4_ceil_div(a.rows, 32u * r.wm);
    *pl              = r;
    return true;
}

template <uint32_t kMode>
void v22_enqueue(cudaStream_t st, const V22Plan& pl) {
    const dim3 grid(pl.gx, pl.gy);
    if (pl.wm == 1u) {
        qw4_fp8row_mma_fused_v22<kMode, 1u><<<grid, dim3(128), 0, st>>>(pl.p);
    } else {
        qw4_fp8row_mma_fused_v22<kMode, 2u><<<grid, dim3(256), 0, st>>>(pl.p);
    }
}

// Enqueues the fused kernel (x_fp8 / x_scale must already hold the quantized activations). count = final dispatch
// (bumps the per-mode launch counter on success); timing reps pass false.
Status v22_launch(cudaStream_t st, const V22Plan& pl, bool count) {
    switch (pl.mode) {
    case kV22Plain: v22_enqueue<kV22Plain>(st, pl); break;
    case kV22HcKeepY: v22_enqueue<kV22HcKeepY>(st, pl); break;
    case kV22HcDropY: v22_enqueue<kV22HcDropY>(st, pl); break;
    case kV22MixNormed: v22_enqueue<kV22MixNormed>(st, pl); break;
    default: v22_enqueue<kV22MixFromRs>(st, pl); break;
    }
    if (!count) {
        return last_launch("qw4_fp8row_mma_fused_v22 (autotune)");
    }
    std::atomic<uint64_t>& ctr = (pl.mode == kV22Plain)                            ? g_v22_plain_launches
                                 : (pl.mode == kV22HcKeepY || pl.mode == kV22HcDropY) ? g_v22_hc_launches
                                                                                      : g_v22_mix_launches;
    return counted_launch(ctr, "qw4_fp8row_mma_fused_v22");
}

// Mean ms per rep of `run`, with the SAME metric autotune_lt_cands uses (cold-L2 scrub per rep when FP8_COLD_TUNE is
// on and the scrub buffer exists, else back-to-back hot reps divided by the rep count).
template <typename F>
Status v22_time(cudaStream_t st, const CudaEventPair& ev, F& run, float* ms_per_rep) {
    constexpr int kReps = 3;
    if (fp8_cold_tune_enabled()) {
        void* const scrub = cold_scrub_buffer();
        if (scrub != nullptr) {
            return time_cold_reps(st, ev, scrub, kReps, run, ms_per_rep);
        }
    }
    *ms_per_rep    = 1.0e30f;
    cudaError_t ce = cudaEventRecord(ev.e0, st);
    if (ce != cudaSuccess) {
        return cuda_status(ce, "fp8row_gemm_mma: v22 cudaEventRecord");
    }
    for (int rep = 0; rep < kReps; ++rep) {
        const Status rs = run();
        if (!rs.ok()) {
            return rs;
        }
    }
    ce = cudaEventRecord(ev.e1, st);
    if (ce == cudaSuccess) {
        ce = cudaEventSynchronize(ev.e1);
    }
    float ms = 0.0f;
    if (ce == cudaSuccess) {
        ce = cudaEventElapsedTime(&ms, ev.e0, ev.e1);
    }
    if (ce != cudaSuccess) {
        return cuda_status(ce, "fp8row_gemm_mma: v22 autotune event");
    }
    *ms_per_rep = ms / float(kReps);
    return Status::Ok();
}

// Temporary device scratch of v22_tune: the stream is synchronised before cudaFree on every exit path.
struct V22TuneTemp {
    cudaStream_t st  = nullptr;
    void*        ptr = nullptr;
    V22TuneTemp() = default;
    ~V22TuneTemp() {
        if (ptr != nullptr) {
            (void)cudaStreamSynchronize(st);
            (void)cudaFree(ptr);
        }
    }
    V22TuneTemp(const V22TuneTemp&)            = delete;
    V22TuneTemp& operator=(const V22TuneTemp&) = delete;
};

// HcWrite head-to-head on DISJOINT dummy buffers (hc_x is read-modify-write and must be applied exactly once by the
// real call; with y_discard the caller's y must not be written either). Redirects b.y / b.hc_x / b.hc_inj (dense
// strides) and b.raw_f32 (only when `a` has a usable one, so the baseline takes the same cuBLASLt route) to zeroed
// 256 B-aligned slices of either
//   (A) a temp cudaMalloc at the exact a.rows when that footprint is <= kFp8ColdScrubBytes, or
//   (B) a.raw_f32 itself (fp8row_gemm_mma scratch: [rows, n] F32 = 4 rows * n bytes, ~0.28 rows of the 14 n + 8 B/row
//       dummy set) for the largest m_sub (multiple of 64) >= kFp8AutotuneMinRows that fits, when a.raw_f32 overlaps no
//       other view of the call (DRAM-bound cold-L2 regime: 9344 rows at rows = 32768, n = 2048), else
//   (C) a temp cudaMalloc of kFp8AutotuneMinRows rows (so the cuBLASLt baseline still autotunes; capped at
//       kFp8PrewarmTuneMaxBytes).
// b.x_fp8 / b.x_scale become the first m_sub rows of the (read-only, already quantized) activations. False => untimed.
bool v22_hc_tune_buffers(cudaStream_t st, const Fp8RowGemvArgs& a, Fp8RowGemvArgs* b, V22TuneTemp* tmp) {
    const bool     has_raw = a.raw_f32.valid() && (a.raw_f32.dev_addr % 16u) == 0u;
    const uint64_t n       = a.n;
    const auto     up      = [](uint64_t v) { return (v + 255u) & ~uint64_t(255u); };
    const auto     need    = [&](uint64_t m) {
        return (has_raw ? up(m * n * 4u) : 0u) + up(m * n * 2u) + up(m * n * 8u) + up(m * 8u);
    };
    uint64_t m    = a.rows; // (A) unless the footprint exceeds kFp8ColdScrubBytes
    uint64_t base = 0u;     // 256 B-aligned device address of the dummy set (0 => temp cudaMalloc below)
    if (need(m) > kFp8ColdScrubBytes) {
        uint64_t m_carve = 0u;
        if (has_raw) {
            const uint64_t ra  = a.raw_f32.dev_addr;
            const uint64_t rsz = a.raw_f32.size;
            const uint32_t xs  = or_default(a.x_stride, a.k);
            const uint32_t ys  = or_default(a.y_stride, a.n);
            const uint32_t hs  = or_default(a.hc_row_stride, a.hc_count * a.n);
            const uint32_t is  = or_default(a.inj_stride, a.hc_count);
            const bool     disjoint =
                !ranges_overlap(ra, rsz, a.y.dev_addr, span(a.rows, ys, a.n, 2u)) &&
                !ranges_overlap(ra, rsz, a.hc_x.dev_addr, span(a.rows, hs, a.hc_count * a.n, 2u)) &&
                !ranges_overlap(ra, rsz, a.hc_inj.dev_addr, span(a.rows, is, a.hc_count, 2u)) &&
                !ranges_overlap(ra, rsz, a.x_fp8.dev_addr, uint64_t(a.rows) * a.k) &&
                !ranges_overlap(ra, rsz, a.x_scale.dev_addr, uint64_t(a.rows) * 4u) &&
                !ranges_overlap(ra, rsz, a.w.dev_addr, n * a.k) &&
                !ranges_overlap(ra, rsz, a.row_scale.dev_addr, n * 4u) &&
                (a.prequantized_x || !ranges_overlap(ra, rsz, a.x.dev_addr, span(a.rows, xs, a.k, 2u)));
            const uint64_t start = up(ra);
            const uint64_t slack = (start - ra) + 4u * 256u; // leading alignment + per-slice round-up
            if (disjoint && rsz > slack) {
                uint64_t mc = (rsz - slack) / (14u * n + 8u);
                mc          = std::min<uint64_t>(mc, a.rows) & ~uint64_t(63u);
                while (mc >= kFp8AutotuneMinRows && (start - ra) + need(mc) > rsz) {
                    mc -= 64u;
                }
                if (mc >= kFp8AutotuneMinRows) {
                    m_carve = mc;
                    base    = start; // (B)
                }
            }
        }
        if (m_carve != 0u) {
            m = m_carve;
        } else {
            m = std::min<uint64_t>(a.rows, kFp8AutotuneMinRows); // (C)
            if (need(m) > kFp8PrewarmTuneMaxBytes) {
                return false;
            }
        }
    }
    const uint64_t total = need(m);
    if (base == 0u) {
        void* p = nullptr;
        if (cudaMalloc(&p, static_cast<size_t>(total)) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        tmp->st  = st;
        tmp->ptr = p;
        base     = reinterpret_cast<uintptr_t>(p);
    }
    if (cudaMemsetAsync(reinterpret_cast<void*>(static_cast<uintptr_t>(base)), 0, static_cast<size_t>(total), st) !=
        cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    const auto bv = [](uint64_t addr, uint64_t bytes) { return BufferView{nullptr, 0u, bytes, nullptr, addr}; };
    uint64_t   off = base;
    if (has_raw) {
        b->raw_f32 = bv(off, m * n * 4u);
        off += up(m * n * 4u);
    } else {
        b->raw_f32 = BufferView{};
    }
    b->y = bv(off, m * n * 2u);
    off += up(m * n * 2u);
    b->hc_x = bv(off, m * n * 8u);
    off += up(m * n * 8u);
    b->hc_inj        = bv(off, m * 8u);
    b->rows          = static_cast<uint32_t>(m);
    b->x_fp8         = a.x_fp8.slice(0u, m * a.k);
    b->x_scale       = a.x_scale.slice(0u, m * 4u);
    b->y_stride      = 0u;
    b->hc_row_stride = 0u;
    b->inj_stride    = 0u;
    b->hc_count      = 4u;
    return true;
}

// One-time (per V22Key = (device, rows, n, k, mode)) head-to-head: the existing fp8row_gemm_mma path (cuBLASLt
// OUTER_VEC / raw + epilogue, with its own autotune absorbed by a warm-up call) vs the fused kernel, both on `a`'s
// already-quantized activations and in the call's REAL epilogue mode. Called only from non-capturing eager calls with
// autotune on. *use = v22 strictly faster (margin kFp8AutotuneMargin). Plain y and hc_mix output are write-only and
// timed in place (the real call rewrites them right after). HcWrite (y kept or discarded) is timed with the real
// HcWrite epilogue + y_discard on disjoint dummy buffers (v22_hc_tune_buffers): the caller's hc_x is updated exactly
// once (by the real call) and its y is never touched here. Not recorded (=> *use false, re-evaluated next call) when
// the shape cannot be timed safely or the existing path declines (v22 never adds coverage).
Status v22_tune(CudaStream& s, cudaStream_t st, int dev, const Fp8RowGemvArgs& a, const V22Plan& pl, bool* use) {
    *use             = false;
    Fp8RowGemvArgs b = a;
    b.prequantized_x = true;
    V22Plan     tp   = pl;
    V22TuneTemp tmp;
    if (a.hc_fuse) {
        if (!v22_hc_tune_buffers(st, a, &b, &tmp) || !v22_plan(b, pl.mode == kV22HcDropY, &tp) || tp.mode != pl.mode) {
            return Status::Ok();
        }
    }
    CudaEventPair ev;
    Status        es = ev.init();
    if (!es.ok()) {
        return es;
    }
    const V22Inhibit inhibit; // the baseline below is the pre-v22 fp8row_gemm_mma
    bool             handled  = false;
    auto             run_base = [&]() -> Status {
        Status be = Status::Ok();
        handled   = fp8row_gemm_mma(s, b, &be);
        return be;
    };
    auto run_v22 = [&]() -> Status { return v22_launch(st, tp, false); };
    es           = run_base(); // warm-up: absorbs the cuBLASLt plan autotune of this shape
    if (!es.ok()) {
        return es;
    }
    if (!handled) {
        return Status::Ok();
    }
    es = run_v22();
    if (!es.ok()) {
        return es;
    }
    float base_ms = 0.0f;
    float v22_ms  = 0.0f;
    es            = v22_time(st, ev, run_base, &base_ms);
    if (es.ok()) {
        es = v22_time(st, ev, run_v22, &v22_ms);
    }
    if (!es.ok()) {
        return es;
    }
    if (!handled) {
        return Status::Ok();
    }
    *use = v22_ms < base_ms * kFp8AutotuneMargin;
    {
        LtState&                    S = lt_state();
        std::lock_guard<std::mutex> lk(S.mu);
        S.v22[V22Key{dev, a.rows, a.n, a.k, pl.mode}] = *use;
    }
    if (tune_log_enabled()) {
        static constexpr const char* kModeName[] = {"plain", "hc_keep_y", "hc_drop_y", "hc_mix_normed", "hc_mix_rs"};
        std::fprintf(stderr,
                     "[stator fp8 v22] rows=%u n=%u k=%u mode=%s timed_rows=%u%s %s cublaslt_ms=%.4f v22_ms=%.4f "
                     "-> %s\n",
                     static_cast<unsigned>(a.rows), static_cast<unsigned>(a.n), static_cast<unsigned>(a.k),
                     kModeName[pl.mode < 5u ? pl.mode : 0u], static_cast<unsigned>(b.rows),
                     a.hc_fuse ? " (dummy hc_x / y)" : "", fp8_cold_tune_enabled() ? "cold-L2" : "hot-L2",
                     static_cast<double>(base_ms),
                     static_cast<double>(v22_ms), *use ? "v22" : "cublaslt");
    }
    return Status::Ok();
}

#undef QW4F_LT

#define QW4FM_REQUIRE(cond, msg)         \
    do {                                 \
        if (!(cond)) {                   \
            return fail(err, bad(msg));  \
        }                                \
    } while (0)

#define QW4FM_TRY(expr)                          \
    do {                                         \
        Status _st = (expr);                     \
        if (!_st.ok()) {                         \
            return fail(err, std::move(_st));    \
        }                                        \
    } while (0)

} // namespace

bool env_value_disables(const char* v) noexcept {
    if (v == nullptr) {
        return false;
    }
    static constexpr const char* kDisable[] = {"1", "true", "TRUE", "True", "yes", "YES", "Yes", "on", "ON", "On"};
    for (const char* s : kDisable) {
        if (std::strcmp(v, s) == 0) {
            return true;
        }
    }
    return false;
}

bool tc_fp8_enabled() noexcept {
    return !env_value_disables(std::getenv(kTcDisableEnv));
}

bool outervec_fp8_enabled() noexcept {
    return !env_value_disables(std::getenv(kOuterVecDisableEnv));
}

bool fp8_autotune_enabled() noexcept {
    return !env_value_disables(std::getenv(kFp8AutotuneDisableEnv));
}

bool hc_fuse_enabled() noexcept {
    return !env_value_disables(std::getenv(kHcFuseDisableEnv));
}

bool fp8_cold_tune_enabled() noexcept {
    return !env_value_disables(std::getenv(kFp8ColdTuneDisableEnv));
}

bool hc_drop_normed_enabled() noexcept {
    return hc_fuse_enabled() && !env_value_disables(std::getenv(kHcDropNormedDisableEnv));
}

bool fp8_tune_log_enabled() noexcept {
    return tune_log_enabled();
}

bool hc_epi_v2_enabled() noexcept {
    const char* v = std::getenv(kHcEpiV2DisableEnv);
    return !(v != nullptr && v[0] != '\0' && v[0] != '0');
}

bool fp8_fused_mma_v22_enabled() noexcept {
    const char* v = std::getenv(kFp8FusedMmaV22DisableEnv);
    return !(v != nullptr && v[0] != '\0' && v[0] != '0');
}

bool fp8row_gemm_fused_v22(CudaStream& s, const Fp8RowGemvArgs& a, Status* err) {
    reset(err);
    if (!fp8_fused_mma_v22_enabled() || !tc_fp8_enabled() || a.out_f32 || a.rows < kMmaMinRows) {
        return false;
    }
    // Same effective y_discard as fp8row_gemm_mma (honoured only on the HC_EPI_V2 hc_fuse BF16 path).
    const bool v20       = hc_epi_v2_enabled();
    const bool y_discard = v20 && a.y_discard && a.hc_fuse;
    V22Plan    pl;
    if (!v22_plan(a, y_discard, &pl) || !v22_device_ok()) {
        return false; // nothing touched
    }
    const cudaStream_t st = as_stream(s.raw_stream());
    if (!a.prequantized_x) {
        QW4FM_TRY(launch_quant(st, a.x.dev_ptr<const uint16_t>(), a.x_fp8.dev_ptr<uint8_t>(), a.x_scale.dev_ptr<float>(),
                               a.rows, a.k, or_default(a.x_stride, a.k), v20));
    }
    QW4FM_TRY(v22_launch(st, pl, true));
    return true;
}

bool hc_norm_quant_inj(CudaStream& s, const HcNormQuantInjArgs& a, Status* err) {
    reset(err);
    if (!hc_fuse_enabled() || !tc_fp8_enabled() || a.rows < 32u || a.rows > 65535u || a.d_model != 2048u ||
        a.hc_count != 4u) {
        return false;
    }
    const uint64_t W    = uint64_t(a.hc_count) * a.d_model;
    const bool     drop = a.drop_normed;
    if (!has(a.x, uint64_t(a.rows) * W * 2u) || !has(a.w_norm, W * 2u) || !has(a.x_fp8, uint64_t(a.rows) * W) ||
        !has(a.x_scale, uint64_t(a.rows) * 4u)) {
        return false;
    }
    // v0.17 HC_DROP_NORMED: normed is neither required nor written; rs F32 [rows, HC] (4B aligned) is required instead.
    if (drop ? (!has(a.rs, uint64_t(a.rows) * a.hc_count * 4u) || (a.rs.dev_addr % 4u) != 0u)
             : (!has(a.normed, uint64_t(a.rows) * W * 2u) || (a.normed.dev_addr % 16u) != 0u)) {
        return false;
    }
    if (a.has_inj && (!has(a.w_inj, uint64_t(a.hc_count) * W * 2u) ||
                      !has(a.inj_raw, uint64_t(a.rows) * a.hc_count * 2u))) {
        return false;
    }
    if ((a.x.dev_addr % 16u) != 0u || (a.w_norm.dev_addr % 16u) != 0u || (a.x_fp8.dev_addr % 16u) != 0u ||
        (a.x_scale.dev_addr % 4u) != 0u) {
        return false;
    }
    if (a.has_inj && ((a.w_inj.dev_addr % 16u) != 0u || (a.inj_raw.dev_addr % 8u) != 0u)) {
        return false;
    }
    const cudaStream_t st     = as_stream(s.raw_stream());
    const uint16_t*    xp     = a.x.dev_ptr<const uint16_t>();
    const uint16_t*    wnp    = a.w_norm.dev_ptr<const uint16_t>();
    const uint16_t*    wip    = a.has_inj ? a.w_inj.dev_ptr<const uint16_t>() : nullptr;
    uint16_t*          nrmp   = drop ? nullptr : a.normed.dev_ptr<uint16_t>();
    uint8_t*           fp8p   = a.x_fp8.dev_ptr<uint8_t>();
    float*             xsp    = a.x_scale.dev_ptr<float>();
    uint16_t*          injp   = a.has_inj ? a.inj_raw.dev_ptr<uint16_t>() : nullptr;
    float*             rsp    = drop ? a.rs.dev_ptr<float>() : nullptr;
    const dim3         grid(a.rows);
    const dim3         block(256);
    // v0.20 HC_EPI_V2 (STATOR_NO_V20_HC_EPI_V2 read once per call): all-streams-hoisted kernel, BITWISE identical.
    if (hc_epi_v2_enabled()) {
        if (a.has_inj && drop) {
            qw4_hc_norm_quant_inj_v20<true, true><<<grid, block, 0, st>>>(xp, wnp, wip, nrmp, fp8p, xsp, injp, a.rows,
                                                                          a.eps, rsp);
        } else if (a.has_inj) {
            qw4_hc_norm_quant_inj_v20<true, false><<<grid, block, 0, st>>>(xp, wnp, wip, nrmp, fp8p, xsp, injp, a.rows,
                                                                           a.eps, rsp);
        } else if (drop) {
            qw4_hc_norm_quant_inj_v20<false, true><<<grid, block, 0, st>>>(xp, wnp, wip, nrmp, fp8p, xsp, injp, a.rows,
                                                                           a.eps, rsp);
        } else {
            qw4_hc_norm_quant_inj_v20<false, false><<<grid, block, 0, st>>>(xp, wnp, wip, nrmp, fp8p, xsp, injp, a.rows,
                                                                            a.eps, rsp);
        }
        const Status ls = counted_launch(g_v20_hnq_launches, "qw4_hc_norm_quant_inj_v20");
        if (!ls.ok()) {
            return fail(err, ls);
        }
        return true;
    }
    if (a.has_inj && drop) {
        qw4_hc_norm_quant_inj<true, true><<<grid, block, 0, st>>>(xp, wnp, wip, nrmp, fp8p, xsp, injp, a.rows, a.eps,
                                                                  rsp);
    } else if (a.has_inj) {
        qw4_hc_norm_quant_inj<true, false><<<grid, block, 0, st>>>(xp, wnp, wip, nrmp, fp8p, xsp, injp, a.rows, a.eps,
                                                                   rsp);
    } else if (drop) {
        qw4_hc_norm_quant_inj<false, true><<<grid, block, 0, st>>>(xp, wnp, wip, nrmp, fp8p, xsp, injp, a.rows, a.eps,
                                                                   rsp);
    } else {
        qw4_hc_norm_quant_inj<false, false><<<grid, block, 0, st>>>(xp, wnp, wip, nrmp, fp8p, xsp, injp, a.rows,
                                                                    a.eps, rsp);
    }
    const Status ls = last_launch("qw4_hc_norm_quant_inj");
    if (!ls.ok()) {
        return fail(err, ls);
    }
    return true;
}

Status hc_normed_from_rs(CudaStream& s, const HcNormedFromRsArgs& a) {
    if (a.rows == 0u || a.d_model == 0u || (a.d_model % 8u) != 0u || a.hc_count == 0u || a.hc_count > 8u ||
        a.rows > 65535u) {
        return bad("hc_normed_from_rs: bad geometry (rows 1..65535, d_model % 8 == 0, 1 <= hc_count <= 8)");
    }
    const uint64_t W = uint64_t(a.hc_count) * a.d_model;
    if (!has(a.x, uint64_t(a.rows) * W * 2u) || !has(a.w_norm, W * 2u) ||
        !has(a.rs, uint64_t(a.rows) * a.hc_count * 4u) || !has(a.normed, uint64_t(a.rows) * W * 2u)) {
        return bad("hc_normed_from_rs: view too small");
    }
    if ((a.x.dev_addr % 16u) != 0u || (a.w_norm.dev_addr % 16u) != 0u || (a.normed.dev_addr % 16u) != 0u ||
        (a.rs.dev_addr % 4u) != 0u) {
        return bad("hc_normed_from_rs: x / w_norm / normed must be 16B and rs 4B aligned");
    }
    const uint32_t items = static_cast<uint32_t>(W / 8u);
    qw4_hc_normed_from_rs<<<dim3(q4::qw4_ceil_div(items, 128u), a.rows), dim3(128), 0, as_stream(s.raw_stream())>>>(
        a.x.dev_ptr<const uint16_t>(), a.w_norm.dev_ptr<const uint16_t>(), a.rs.dev_ptr<const float>(),
        a.normed.dev_ptr<uint16_t>(), a.rows, a.d_model, a.hc_count);
    return last_launch("qw4_hc_normed_from_rs");
}

bool prewarm_fp8row_gemm(CudaStream& s, uint32_t rows, uint32_t n, uint32_t k, Status* err) {
    reset(err);
    if (!tc_fp8_enabled() || rows < kMmaMinRows || rows > 65535u || n == 0u || k == 0u || (k % 16u) != 0u ||
        (n % 16u) != 0u) {
        return false;
    }
    const cudaStream_t st       = as_stream(s.raw_stream());
    const bool         autotune = fp8_autotune_for_rows(rows);
    // BF16-output callers with rows >= 32 take the v0.14 raw-BF16 path (live env read, same gate as fp8row_gemm_mma).
    const bool         raw_bf16 = rows >= kRawBf16MinRows && raw_bf16_enabled();
    bool               any      = false;
    if (outervec_fp8_enabled()) {
        LtDescs    dv;
        LtPrepared pv;
        LtReq      q;
        q.rows     = rows;
        q.n        = n;
        q.k        = k;
        q.ldc      = n;
        q.vec      = true;
        q.raw_bf16 = raw_bf16;
        QW4FM_TRY(prepare_lt_fp8(st, q, &dv, &pv, autotune));
        any = pv.ready;
    }
    if (raw_bf16) {
        LtDescs    db;
        LtPrepared pb;
        LtReq      q;
        q.rows     = rows;
        q.n        = n;
        q.k        = k;
        q.ldc      = n;
        q.raw_bf16 = true;
        QW4FM_TRY(prepare_lt_fp8(st, q, &db, &pb, autotune));
        any = any || pb.ready;
    }
    {
        LtDescs    dl;
        LtPrepared pl;
        LtReq      q;
        q.rows = rows;
        q.n    = n;
        q.k    = k;
        q.ldc  = n;
        QW4FM_TRY(prepare_lt_fp8(st, q, &dl, &pl, autotune));
        any = any || pl.ready;
    }
    if (!any || !autotune || !fp8_cold_tune_enabled()) {
        return any; // v0.11 behaviour: heuristic-only prewarm, nothing enqueued on `s`
    }
    // ---- v0.17 FP8_COLD_TUNE: cold-L2 autotune the prefill shape on temporary device buffers -------------------
    // Never while `s` is capturing (cudaMalloc / event sync are illegal there): the plans then stay untuned and the
    // first eager pass tunes them. Temp buffers are 256B aligned with dense ldc = n, i.e. the same LtKey (alignment
    // 128 / 128 / 128, ldc n) as 128B-aligned dense real prefill buffers.
    {
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        const cudaError_t       ce     = cudaStreamIsCapturing(st, &cap_st);
        if (ce != cudaSuccess) {
            return fail(err, cuda_status(ce, "prewarm_fp8row_gemm: cudaStreamIsCapturing"));
        }
        if (cap_st != cudaStreamCaptureStatusNone) {
            return any;
        }
    }
    const auto     up256   = [](uint64_t v) { return (v + 255u) & ~uint64_t(255u); };
    const uint64_t o_w     = 0u;
    const uint64_t o_x     = o_w + up256(uint64_t(n) * k);
    const uint64_t o_xs    = o_x + up256(uint64_t(rows) * k);
    const uint64_t o_rs    = o_xs + up256(uint64_t(rows) * 4u);
    const uint64_t o_y     = o_rs + up256(uint64_t(n) * 4u);
    const uint64_t o_raw   = o_y + up256(uint64_t(rows) * n * 2u);
    const uint64_t total   = o_raw + up256(uint64_t(rows) * n * 4u);
    if (total + kFp8ColdScrubBytes > kFp8PrewarmTuneMaxBytes) {
        return any; // too large for a temp-buffer tune: the first real pass tunes (cold) instead
    }
    void* base = nullptr;
    if (cudaMalloc(&base, static_cast<size_t>(total)) != cudaSuccess) {
        (void)cudaGetLastError();
        return any; // best effort: no temp memory -> leave the plans to the first real pass
    }
    // 0x38 = E4M3 +1.0 (never the 0x7F / 0xFF NaN codes); as F32 scales 0x38383838 ~ 4.4e-5 (finite, normal).
    cudaError_t fe = cudaMemsetAsync(base, 0x38, static_cast<size_t>(total), st);
    bool        ok = false;
    Status      ts = Status::Ok();
    if (fe == cudaSuccess) {
        const uint64_t b  = reinterpret_cast<uintptr_t>(base);
        const auto     bv = [b](uint64_t off, uint64_t bytes) {
            return BufferView{nullptr, 0u, bytes, nullptr, b + off};
        };
        Fp8RowGemvArgs ga{};
        ga.w              = bv(o_w, uint64_t(n) * k);
        ga.x_fp8          = bv(o_x, uint64_t(rows) * k);
        ga.x_scale        = bv(o_xs, uint64_t(rows) * 4u);
        ga.row_scale      = bv(o_rs, uint64_t(n) * 4u);
        ga.y              = bv(o_y, uint64_t(rows) * n * 2u);
        ga.raw_f32        = bv(o_raw, uint64_t(rows) * n * 4u);
        ga.rows           = rows;
        ga.n              = n;
        ga.k              = k;
        ga.prequantized_x = true;
        const V22Inhibit no_v22; // v0.22: the fused-vs-cuBLASLt decision is taken by the first real call (its mode)
        ok = fp8row_gemm_mma(s, ga, &ts); // tunes OUTER_VEC + the raw alternative (or raw BF16 / raw F32) cold
    } else {
        ts = cuda_status(fe, "prewarm_fp8row_gemm: cudaMemsetAsync");
    }
    const cudaError_t se = cudaStreamSynchronize(st); // temp buffers must be idle before cudaFree
    (void)cudaFree(base);
    if (!ts.ok()) {
        return fail(err, std::move(ts));
    }
    if (se != cudaSuccess) {
        return fail(err, cuda_status(se, "prewarm_fp8row_gemm: cudaStreamSynchronize"));
    }
    return any || ok;
}

Status quantize_bf16_to_fp8_row(CudaStream& s, const BufferView& x, const BufferView& x_fp8, const BufferView& x_scale,
                                uint32_t rows, uint32_t k, uint32_t x_stride) {
    const uint32_t xs = or_default(x_stride, k);
    if (rows == 0u || k == 0u) {
        return bad("quantize_bf16_to_fp8_row: empty shape");
    }
    if (xs < k) {
        return bad("quantize_bf16_to_fp8_row: x_stride smaller than row");
    }
    if (!has(x, span(rows, xs, k, 2u)) || !has(x_fp8, uint64_t(rows) * k) || !has(x_scale, uint64_t(rows) * 4u)) {
        return bad("quantize_bf16_to_fp8_row: view too small");
    }
    if ((x.dev_addr % 2u) != 0u || (x_scale.dev_addr % 4u) != 0u) {
        return bad("quantize_bf16_to_fp8_row: x must be 2-byte and x_scale 4-byte aligned");
    }
    return launch_quant(as_stream(s.raw_stream()), x.dev_ptr<const uint16_t>(), x_fp8.dev_ptr<uint8_t>(),
                        x_scale.dev_ptr<float>(), rows, k, xs, hc_epi_v2_enabled());
}

bool fp8row_gemm_mma(CudaStream& s, const Fp8RowGemvArgs& a, Status* err) {
    reset(err);
    if (!tc_fp8_enabled() || a.rows < kMmaMinRows) {
        return false;
    }
    // v0.20 HC_EPI_V2 (STATOR_NO_V20_HC_EPI_V2, read ONCE per call so the quantizer and the epilogue agree). y_discard
    // is honoured only on the hc_fuse BF16 path; the rollback always writes y.
    const bool     v20       = hc_epi_v2_enabled();
    const bool     y_discard = v20 && a.y_discard && a.hc_fuse && !a.out_f32;
    const uint32_t xs = or_default(a.x_stride, a.k);
    const uint32_t ys = or_default(a.y_stride, a.n);
    const uint32_t hs = or_default(a.hc_row_stride, a.hc_count * a.n);
    const uint32_t is = or_default(a.inj_stride, a.hc_count);
    QW4FM_REQUIRE(a.n > 0u && a.k > 0u, "fp8row_gemm_mma: empty shape");
    QW4FM_REQUIRE(xs >= a.k && ys >= a.n, "fp8row_gemm_mma: stride smaller than row");
    QW4FM_REQUIRE(!(a.hc_fuse && a.out_f32), "fp8row_gemm_mma: hc_fuse requires BF16 output");
    const uint32_t yb = a.out_f32 ? 4u : 2u;
    QW4FM_REQUIRE(has(a.w, uint64_t(a.n) * a.k), "fp8row_gemm_mma: weight view too small");
    QW4FM_REQUIRE(has(a.row_scale, uint64_t(a.n) * 4u), "fp8row_gemm_mma: row_scale view too small");
    QW4FM_REQUIRE(a.prequantized_x || has(a.x, span(a.rows, xs, a.k, 2u)), "fp8row_gemm_mma: x view too small");
    if (a.hc_mix_fuse) {
        QW4FM_REQUIRE(!a.out_f32 && !a.hc_fuse, "fp8row_gemm_mma: hc_mix_fuse incompatible with out_f32 / hc_fuse");
        QW4FM_REQUIRE(a.hc_mix_count > 0u && a.hc_mix_count <= 8u && a.hc_mix_d_model > 0u &&
                          (a.hc_mix_d_model % 8u) == 0u && a.n == a.hc_mix_count * a.hc_mix_d_model,
                      "fp8row_gemm_mma: bad hc_mix geometry");
        QW4FM_REQUIRE(has(a.hc_mix_out, uint64_t(a.rows) * a.hc_mix_d_model * 2u),
                      "fp8row_gemm_mma: hc_mix_out too small");
        if (a.hc_mix_from_rs) {
            // v0.17 HC_DROP_NORMED: normed recomputed from x + rs + w_norm (hc_mix_normed ignored).
            QW4FM_REQUIRE(has(a.hc_mix_x, uint64_t(a.rows) * a.n * 2u) &&
                              has(a.hc_mix_rs, uint64_t(a.rows) * a.hc_mix_count * 4u) &&
                              has(a.hc_mix_w_norm, uint64_t(a.n) * 2u),
                          "fp8row_gemm_mma: hc_mix_x / hc_mix_rs / hc_mix_w_norm too small");
        } else {
            QW4FM_REQUIRE(has(a.hc_mix_normed, uint64_t(a.rows) * a.n * 2u), "fp8row_gemm_mma: hc_mix_normed too small");
        }
    } else {
        QW4FM_REQUIRE(has(a.y, span(a.rows, ys, a.n, yb)), "fp8row_gemm_mma: y view too small");
    }
    if (a.hc_fuse) {
        QW4FM_REQUIRE(a.hc_count > 0u && a.hc_count <= 8u, "fp8row_gemm_mma: hc_count out of range");
        QW4FM_REQUIRE(has(a.hc_x, span(a.rows, hs, a.hc_count * a.n, 2u)), "fp8row_gemm_mma: hc_x view too small");
        QW4FM_REQUIRE(has(a.hc_inj, span(a.rows, is, a.hc_count, 2u)), "fp8row_gemm_mma: hc_inj view too small");
    }
    if (!a.x_fp8.valid() || !a.x_scale.valid()) {
        return false; // scratch not provided: clean fallback
    }
    QW4FM_REQUIRE(has(a.x_fp8, uint64_t(a.rows) * a.k), "fp8row_gemm_mma: x_fp8 scratch too small");
    QW4FM_REQUIRE(has(a.x_scale, uint64_t(a.rows) * 4u), "fp8row_gemm_mma: x_scale scratch too small");
    // raw_f32 is optional: only the F32-output / OUTER_VEC-fallback path needs it.
    QW4FM_REQUIRE(!a.raw_f32.valid() || has(a.raw_f32, uint64_t(a.rows) * a.n * 4u),
                  "fp8row_gemm_mma: raw_f32 scratch too small");

    if (a.rows > 65535u || (a.k % 16u) != 0u || (a.n % 16u) != 0u || (!a.prequantized_x && (a.x.dev_addr % 2u) != 0u) ||
        (a.w.dev_addr % 16u) != 0u || (a.x_fp8.dev_addr % 16u) != 0u || (a.row_scale.dev_addr % 4u) != 0u ||
        (a.x_scale.dev_addr % 4u) != 0u || (!a.hc_mix_fuse && (a.y.dev_addr % yb) != 0u) ||
        (a.hc_mix_fuse && ((a.hc_mix_out.dev_addr % 16u) != 0u || (a.row_scale.dev_addr % 16u) != 0u ||
                           !hc_fuse_enabled() ||
                           (a.hc_mix_from_rs ? ((a.hc_mix_x.dev_addr % 16u) != 0u ||
                                                (a.hc_mix_w_norm.dev_addr % 16u) != 0u ||
                                                (a.hc_mix_rs.dev_addr % 4u) != 0u)
                                             : (a.hc_mix_normed.dev_addr % 16u) != 0u)))) {
        return false; // unsupported shape / alignment: clean fallback
    }

    const cudaStream_t st        = as_stream(s.raw_stream());
    const void*        w_ptr     = a.w.dev_ptr<const void>();
    void*              xf_ptr    = a.x_fp8.dev_ptr<void>();
    const float        alpha     = 1.0f;
    const float        beta      = 0.0f;
    bool               quantized = a.prequantized_x; // Dynamic per-row BF16 -> FP8 quantization (scratch only)

    const bool autotune = fp8_autotune_for_rows(a.rows);
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    {
        const cudaError_t ce = cudaStreamIsCapturing(st, &cap_st);
        if (ce != cudaSuccess) {
            return fail(err, cuda_status(ce, "fp8row_gemm_mma: cudaStreamIsCapturing"));
        }
    }
    const bool can_autotune = autotune && (cap_st == cudaStreamCaptureStatusNone);
    // v0.17 FP8_COLD_TUNE (live, once per call): while capturing, an untuned plan is used as-is but never locked.
    const bool cold_tune    = fp8_cold_tune_enabled();
    const bool has_raw_f32  = a.raw_f32.valid() && (a.raw_f32.dev_addr % 16u) == 0u;
    void* const rf_ptr      = has_raw_f32 ? a.raw_f32.dev_ptr<void>() : nullptr;

    // ---- v0.14 FP8_RAW_BF16 routing (STATOR_NO_V14_FP8_RAW_BF16 re-read live, once per call) -------------------
    // raw_bf16_live tags the OUTER_VEC key (its prefer_f32 decision is made against the raw-BF16 alternative);
    // use_raw_bf16 additionally needs the raw_f32 scratch (scratch D + the F32 fallback, and it keeps the
    // "no raw_f32 => false with y untouched" contract when OUTER_VEC is unavailable).
    const bool raw_bf16_live = !a.out_f32 && a.rows >= kRawBf16MinRows && raw_bf16_enabled();
    const bool use_raw_bf16  = raw_bf16_live && has_raw_f32;
    if (a.hc_mix_fuse && !use_raw_bf16) {
        return false; // hc_mix_fuse requires raw BF16 path cleanly before touching anything
    }

    // ---- v0.22 FP8_FUSED_MMA (STATOR_NO_V22_FP8_FUSED_MMA re-read live on every call; never cached) -------------
    // v22 only REPLACES the default v0.21 pipeline: it is considered only while the OUTER_VEC and raw-BF16 legacy paths
    // are enabled (their rollback flags keep pinning the legacy kernels bit for bit) and only for calls that path
    // would handle (plain / HcWrite: OUTER_VEC-eligible or raw_f32 present; hc_mix: the raw-BF16 path above).
    // Selection: STATOR_V22_FP8_FUSED_FORCE (test-only) => always; else only when autotuning rows
    // (>= kFp8FusedMmaV22AutoMinRows = 512, autotune on; rows < 512 stay bit-identical on cuBLASLt) and the cached per-(device, rows, n, k, mode) head-to-head says v22 is strictly faster. The cache is consulted
    // only after these live checks, so a rollback flag set at any time wins immediately over a cached "v22" decision.
    if (!t_v22_inhibit && fp8_fused_mma_v22_enabled() && outervec_fp8_enabled() && raw_bf16_enabled()) {
        const bool lt_handles = a.hc_mix_fuse ? use_raw_bf16
                                              : (has_raw_f32 || (QW4F_HAVE_OUTER_VEC != 0 && !a.out_f32 &&
                                                                 (a.row_scale.dev_addr % 16u) == 0u &&
                                                                 (a.x_scale.dev_addr % 16u) == 0u));
        V22Plan    pl;
        if (lt_handles && v22_plan(a, y_discard, &pl) && v22_device_ok()) {
            bool use_v22 = v22_force_enabled();
            if (!use_v22 && autotune && a.rows >= kFp8FusedMmaV22AutoMinRows && a.n >= 256u && a.k >= 256u) {
                int dev = 0;
                if (cudaGetDevice(&dev) != cudaSuccess) {
                    (void)cudaGetLastError();
                    dev = -1;
                }
                int cached = -1; // -1 untuned, 0 cuBLASLt, 1 v22
                {
                    LtState&                    S = lt_state();
                    std::lock_guard<std::mutex> lk(S.mu);
                    const auto                  it = S.v22.find(V22Key{dev, a.rows, a.n, a.k, pl.mode});
                    if (it != S.v22.end()) {
                        cached = it->second ? 1 : 0;
                    }
                }
                if (cached >= 0) {
                    use_v22 = cached == 1;
                } else if (can_autotune && dev >= 0) {
                    // Capturing streams never tune (cudaEventSynchronize is illegal there): they take the existing
                    // path, unrecorded, and the next eager call decides.
                    if (!quantized) {
                        QW4FM_TRY(launch_quant(st, a.x.dev_ptr<const uint16_t>(), a.x_fp8.dev_ptr<uint8_t>(),
                                               a.x_scale.dev_ptr<float>(), a.rows, a.k, xs, v20));
                        quantized = true;
                    }
                    QW4FM_TRY(v22_tune(s, st, dev, a, pl, &use_v22));
                }
            }
            if (use_v22) {
                if (!quantized) {
                    QW4FM_TRY(launch_quant(st, a.x.dev_ptr<const uint16_t>(), a.x_fp8.dev_ptr<uint8_t>(),
                                           a.x_scale.dev_ptr<float>(), a.rows, a.k, xs, v20));
                    quantized = true;
                }
                QW4FM_TRY(v22_launch(st, pl, true));
                return true;
            }
        }
    }

    bool raw_inplace = false;
    if (use_raw_bf16 && !a.hc_mix_fuse) {
        // y is D itself only when 16B aligned with ldc = y_stride a multiple of 8 BF16 (16B rows) and disjoint from
        // every buffer the GEMM / quantizer / HcWrite reads, so the raw write can never corrupt an input.
        const uint64_t yd  = a.y.dev_addr;
        const uint64_t ybt = span(a.rows, ys, a.n, 2u);
        raw_inplace = (yd % 16u) == 0u && (ys & 7u) == 0u &&
                      !ranges_overlap(yd, ybt, a.w.dev_addr, uint64_t(a.n) * a.k) &&
                      !ranges_overlap(yd, ybt, a.x_fp8.dev_addr, uint64_t(a.rows) * a.k) &&
                      !ranges_overlap(yd, ybt, a.x_scale.dev_addr, uint64_t(a.rows) * 4u) &&
                      !ranges_overlap(yd, ybt, a.row_scale.dev_addr, uint64_t(a.n) * 4u) &&
                      (a.prequantized_x || !ranges_overlap(yd, ybt, a.x.dev_addr, span(a.rows, xs, a.k, 2u))) &&
                      (!a.hc_fuse ||
                       (!ranges_overlap(yd, ybt, a.hc_x.dev_addr, span(a.rows, hs, a.hc_count * a.n, 2u)) &&
                        !ranges_overlap(yd, ybt, a.hc_inj.dev_addr, span(a.rows, is, a.hc_count, 2u))));
    }
    void* const    rb_ptr = use_raw_bf16 ? (raw_inplace ? a.y.dev_ptr<void>() : rf_ptr) : nullptr;
    const uint32_t rb_ld  = raw_inplace ? ys : a.n; // scratch: dense BF16 [rows, n] inside raw_f32
    auto raw_req = [&](bool bf16) {
        LtReq q;
        q.w        = w_ptr;
        q.x_fp8    = xf_ptr;
        q.c        = bf16 ? rb_ptr : rf_ptr;
        q.rows     = a.rows;
        q.n        = a.n;
        q.k        = a.k;
        q.ldc      = bf16 ? rb_ld : a.n;
        q.raw_bf16 = bf16;
        return q;
    };
    // Prepares (+ autotunes) the raw GEMM of one kind and times raw GEMM + epilogue into y (OUTER_VEC autotune only).
    auto time_raw_alt = [&](bool bf16, bool* timed, float* ms) -> Status {
        *timed = false;
        LtDescs     dr;
        LtPrepared  pr;
        const LtReq qr  = raw_req(bf16);
        void* const dst = bf16 ? rb_ptr : rf_ptr;
        Status      s0  = prepare_lt_fp8(st, qr, &dr, &pr, autotune);
        if (s0.ok() && pr.ready && !pr.algo.tuned) {
            float dummy_ms = 0.0f;
            s0             = autotune_lt_cands(st, dr, &pr, w_ptr, xf_ptr, dst, &dummy_ms);
        }
        if (!s0.ok() || !pr.ready) {
            return s0;
        }
        s0     = time_raw_with_epilogue(st, dr, pr, w_ptr, xf_ptr, dst, bf16, qr.ldc, a.x_scale.dev_ptr<const float>(),
                                        a.row_scale.dev_ptr<const float>(), a.y.dev_ptr<void>(), a.rows, a.n, ys, ms);
        *timed = s0.ok();
        return s0;
    };

    // ---- Path A: BF16 OUTER_VEC_32F straight into y (zero raw_f32) ------------------------------------------
    const bool want_vec = !a.out_f32 && !a.hc_mix_fuse && outervec_fp8_enabled() && (a.row_scale.dev_addr % 16u) == 0u &&
                          (a.x_scale.dev_addr % 16u) == 0u;
    if (want_vec) {
        LtDescs    dv;
        LtPrepared pv;
        LtReq      q;
        q.w        = w_ptr;
        q.x_fp8    = xf_ptr;
        q.c        = a.y.dev_ptr<const void>();
        q.a_scale  = a.row_scale.dev_ptr<const void>();
        q.b_scale  = a.x_scale.dev_ptr<const void>();
        q.rows     = a.rows;
        q.n        = a.n;
        q.k        = a.k;
        q.ldc      = ys;
        q.vec      = true;
        q.raw_bf16 = raw_bf16_live;
        QW4FM_TRY(prepare_lt_fp8(st, q, &dv, &pv, autotune));

        if (pv.ready && !pv.algo.tuned) {
            if (can_autotune) {
                if (!quantized) {
                    QW4FM_TRY(launch_quant(st, a.x.dev_ptr<const uint16_t>(), a.x_fp8.dev_ptr<uint8_t>(),
                                           a.x_scale.dev_ptr<float>(), a.rows, a.k, xs, v20));
                    quantized = true;
                }
                float best_vec_ms = 0.0f;
                QW4FM_TRY(autotune_lt_cands(st, dv, &pv, w_ptr, xf_ptr, a.y.dev_ptr<void>(), &best_vec_ms));
                if (pv.ready && has_raw_f32) {
                    // Alternative = the raw path Path B would take: raw-BF16 (v0.14) if eligible and supported,
                    // else raw F32 (+ epilogue).
                    bool  timed      = false;
                    float raw_epi_ms = 0.0f;
                    if (use_raw_bf16) {
                        QW4FM_TRY(time_raw_alt(true, &timed, &raw_epi_ms));
                    }
                    if (!timed) {
                        QW4FM_TRY(time_raw_alt(false, &timed, &raw_epi_ms));
                    }
                    if (timed) {
                        pv.algo.prefer_f32 = (raw_epi_ms < best_vec_ms);
                        lock_cached_algo(pv.key, pv.algo);
                    }
                }
            } else if (!cold_tune) {
                pv.algo.tuned = true; // v0.11 rollback: untimed lock while capturing
                lock_cached_algo(pv.key, pv.algo);
            } // v0.17: capturing -> run the heuristic pick, keep the entry untuned so the next eager call times it
        }

        if (pv.ready && !(pv.algo.prefer_f32 && has_raw_f32)) {
            if (!quantized) {
                QW4FM_TRY(launch_quant(st, a.x.dev_ptr<const uint16_t>(), a.x_fp8.dev_ptr<uint8_t>(),
                                       a.x_scale.dev_ptr<float>(), a.rows, a.k, xs, v20));
                quantized = true;
            }
            void*                y_ptr = a.y.dev_ptr<void>();
            const cublasStatus_t vs    = cublasLtMatmul(pv.handle, dv.op, &alpha, w_ptr, dv.a, xf_ptr, dv.b, &beta, y_ptr,
                                                        dv.c, y_ptr, dv.c, &pv.algo.algo, pv.ws.ptr,
                                                        static_cast<size_t>(pv.ws.bytes), st);
            if (vs == CUBLAS_STATUS_SUCCESS) {
                QW4FM_TRY(last_launch("fp8row_gemm_mma: cublasLtMatmul (OUTER_VEC_32F)"));
                if (a.hc_fuse) {
                    const bool vec8 = (a.n % 8u) == 0u && (ys % 8u) == 0u && (hs % 8u) == 0u &&
                                      (a.y.dev_addr % 16u) == 0u && (a.hc_x.dev_addr % 16u) == 0u;
                    Qw4Fp8HcParams hp{};
                    hp.rows          = a.rows;
                    hp.n             = a.n;
                    hp.y_stride      = ys;
                    hp.hc_count      = a.hc_count;
                    hp.hc_row_stride = hs;
                    hp.inj_stride    = is;
                    hp.vec           = vec8 ? 1u : 0u;
                    const uint32_t items = vec8 ? (a.n / 8u) : a.n;
                    qw4_fp8row_hc_write_bf16<<<dim3(q4::qw4_ceil_div(items, 256u), a.rows), dim3(256), 0, st>>>(
                        a.y.dev_ptr<const uint16_t>(), a.hc_x.dev_ptr<uint16_t>(), a.hc_inj.dev_ptr<const uint16_t>(),
                        hp);
                    QW4FM_TRY(last_launch("qw4_fp8row_hc_write_bf16"));
                }
                return true;
            }
            if (vs != CUBLAS_STATUS_NOT_SUPPORTED && vs != CUBLAS_STATUS_INVALID_VALUE) {
                return fail(err, lt_err(vs, "fp8row_gemm_mma: cublasLtMatmul (OUTER_VEC_32F)"));
            }
            // NOT_SUPPORTED / INVALID_VALUE: nothing caller-visible was written -> fall through to the raw_f32 path.
            (void)cudaGetLastError();
        }
    }

    if (!has_raw_f32) {
        return false; // no usable raw_f32 scratch: clean fallback
    }

    // Scaled-epilogue parameters shared by Path B (raw BF16) and Path C (raw F32).
    Qw4Fp8EpilogueParams ep{};
    ep.rows          = a.rows;
    ep.n             = a.n;
    ep.y_stride      = ys;
    ep.out_f32       = a.out_f32 ? 1u : 0u;
    ep.hc_fuse       = a.hc_fuse ? 1u : 0u;
    ep.hc_count      = a.hc_count;
    ep.hc_row_stride = hs;
    ep.inj_stride    = is;

    // ---- Path B (v0.14 FP8_RAW_BF16): raw CUDA_R_16BF (in y or raw_f32 scratch) -> BF16 epilogue -------------
    // y_dirty: an in-place raw-BF16 GEMM already wrote y, so from here on the call must not report "not handled".
    bool y_dirty = false;
    if (use_raw_bf16) {
        LtDescs     db;
        LtPrepared  pb;
        const LtReq qb = raw_req(true);
        QW4FM_TRY(prepare_lt_fp8(st, qb, &db, &pb, autotune));
        if (pb.ready) {
            if (!quantized) {
                QW4FM_TRY(launch_quant(st, a.x.dev_ptr<const uint16_t>(), a.x_fp8.dev_ptr<uint8_t>(),
                                       a.x_scale.dev_ptr<float>(), a.rows, a.k, xs, v20));
                quantized = true;
            }
            if (!pb.algo.tuned) {
                if (can_autotune) {
                    float dummy_ms = 0.0f;
                    QW4FM_TRY(autotune_lt_cands(st, db, &pb, w_ptr, xf_ptr, rb_ptr, &dummy_ms));
                    y_dirty = raw_inplace && pb.ready; // >= 1 candidate ran into y iff one was selected
                } else if (!cold_tune) {
                    pb.algo.tuned = true; // v0.11 rollback: untimed lock while capturing
                    lock_cached_algo(pb.key, pb.algo);
                }
            }
        }
        if (pb.ready) {
            const cublasStatus_t bs = cublasLtMatmul(pb.handle, db.op, &alpha, w_ptr, db.a, xf_ptr, db.b, &beta, rb_ptr,
                                                     db.c, rb_ptr, db.c, &pb.algo.algo, pb.ws.ptr,
                                                     static_cast<size_t>(pb.ws.bytes), st);
            if (bs == CUBLAS_STATUS_SUCCESS) {
                QW4FM_TRY(last_launch("fp8row_gemm_mma: cublasLtMatmul (raw BF16)"));
                if (a.hc_mix_fuse) {
                    const dim3 mgrid(q4::qw4_ceil_div(a.hc_mix_d_model / 8u, 128u), a.rows);
                    // v0.19.0 V2 (hc_count == 4: all four streams' loads hoisted; BITWISE == the v0.16 kernel).
                    const bool mix_v2 = a.hc_mix_count == 4u && fp8_epilogue_v2_enabled();
                    if (mix_v2 && v20) {
                        // v0.20 HC_EPI_V2: register-lean (<= 80 regs, 6 CTAs / SM), BITWISE == the V2 kernel below.
                        const dim3 vgrid(q4::qw4_ceil_div(a.hc_mix_d_model / 8u, 128u), a.rows);
                        if (a.hc_mix_from_rs) {
                            qw4_fp8row_epilogue_hc_mix_v20<true><<<vgrid, dim3(128), 0, st>>>(
                                static_cast<const uint16_t*>(rb_ptr), a.x_scale.dev_ptr<const float>(),
                                a.row_scale.dev_ptr<const float>(), nullptr, a.hc_mix_out.dev_ptr<uint16_t>(), a.rows,
                                a.hc_mix_d_model, a.hc_mix_x.dev_ptr<const uint16_t>(),
                                a.hc_mix_rs.dev_ptr<const float>(), a.hc_mix_w_norm.dev_ptr<const uint16_t>());
                        } else {
                            qw4_fp8row_epilogue_hc_mix_v20<false><<<vgrid, dim3(128), 0, st>>>(
                                static_cast<const uint16_t*>(rb_ptr), a.x_scale.dev_ptr<const float>(),
                                a.row_scale.dev_ptr<const float>(), a.hc_mix_normed.dev_ptr<const uint16_t>(),
                                a.hc_mix_out.dev_ptr<uint16_t>(), a.rows, a.hc_mix_d_model, nullptr, nullptr, nullptr);
                        }
                        QW4FM_TRY(counted_launch(g_v20_mix_launches, "qw4_fp8row_epilogue_hc_mix_v20"));
                        return true;
                    }
                    if (mix_v2 && a.hc_mix_from_rs) {
                        qw4_fp8row_epilogue_hc_mix_vec8_v2<true><<<mgrid, dim3(128), 0, st>>>(
                            static_cast<const uint16_t*>(rb_ptr), a.x_scale.dev_ptr<const float>(),
                            a.row_scale.dev_ptr<const float>(), nullptr, a.hc_mix_out.dev_ptr<uint16_t>(), a.rows,
                            a.hc_mix_d_model, a.hc_mix_x.dev_ptr<const uint16_t>(),
                            a.hc_mix_rs.dev_ptr<const float>(), a.hc_mix_w_norm.dev_ptr<const uint16_t>());
                    } else if (mix_v2) {
                        qw4_fp8row_epilogue_hc_mix_vec8_v2<false><<<mgrid, dim3(128), 0, st>>>(
                            static_cast<const uint16_t*>(rb_ptr), a.x_scale.dev_ptr<const float>(),
                            a.row_scale.dev_ptr<const float>(), a.hc_mix_normed.dev_ptr<const uint16_t>(),
                            a.hc_mix_out.dev_ptr<uint16_t>(), a.rows, a.hc_mix_d_model, nullptr, nullptr, nullptr);
                    } else if (a.hc_mix_from_rs) {
                        qw4_fp8row_epilogue_hc_mix_vec8<true><<<mgrid, dim3(128), 0, st>>>(
                            static_cast<const uint16_t*>(rb_ptr), a.x_scale.dev_ptr<const float>(),
                            a.row_scale.dev_ptr<const float>(), nullptr, a.hc_mix_out.dev_ptr<uint16_t>(), a.rows,
                            a.hc_mix_d_model, a.hc_mix_count, a.hc_mix_x.dev_ptr<const uint16_t>(),
                            a.hc_mix_rs.dev_ptr<const float>(), a.hc_mix_w_norm.dev_ptr<const uint16_t>());
                    } else {
                        qw4_fp8row_epilogue_hc_mix_vec8<false><<<mgrid, dim3(128), 0, st>>>(
                            static_cast<const uint16_t*>(rb_ptr), a.x_scale.dev_ptr<const float>(),
                            a.row_scale.dev_ptr<const float>(), a.hc_mix_normed.dev_ptr<const uint16_t>(),
                            a.hc_mix_out.dev_ptr<uint16_t>(), a.rows, a.hc_mix_d_model, a.hc_mix_count, nullptr,
                            nullptr, nullptr);
                    }
                    QW4FM_TRY(last_launch("qw4_fp8row_epilogue_hc_mix_vec8"));
                    return true;
                }
                QW4FM_TRY(launch_fp8row_epilogue_bf16(
                    st, static_cast<const uint16_t*>(rb_ptr), rb_ld, a.x_scale.dev_ptr<const float>(),
                    a.row_scale.dev_ptr<const float>(), a.y.dev_ptr<uint16_t>(),
                    a.hc_fuse ? a.hc_x.dev_ptr<uint16_t>() : nullptr,
                    a.hc_fuse ? a.hc_inj.dev_ptr<const uint16_t>() : nullptr, ep, "qw4_fp8row_epilogue_bf16", v20,
                    y_discard));
                return true;
            }
            if (bs != CUBLAS_STATUS_NOT_SUPPORTED && bs != CUBLAS_STATUS_INVALID_VALUE) {
                return fail(err, lt_err(bs, "fp8row_gemm_mma: cublasLtMatmul (raw BF16)"));
            }
            // Rejected before launch: cache the negative result and fall through to the raw F32 path.
            (void)cudaGetLastError();
            pb.algo.ok    = false;
            pb.algo.tuned = true;
            lock_cached_algo(pb.key, pb.algo);
        }
    }
    auto not_handled = [&](const char* what) -> bool {
        if (y_dirty) {
            return fail(err, Status::Err(ErrorCode::BackendError, what));
        }
        return false; // nothing caller-visible was written
    };

    // ---- Path C: raw F32 -> scaled epilogue (F32 output / OUTER_VEC + raw BF16 disabled or unsupported) -------
    LtDescs    d;
    LtPrepared prep;
    {
        LtReq q;
        q.w     = w_ptr;
        q.x_fp8 = xf_ptr;
        q.c     = rf_ptr;
        q.rows  = a.rows;
        q.n     = a.n;
        q.k     = a.k;
        q.ldc   = a.n;
        QW4FM_TRY(prepare_lt_fp8(st, q, &d, &prep, autotune));
    }
    if (!prep.ready) {
        return not_handled("fp8row_gemm_mma: raw BF16 wrote y but no raw F32 algorithm"); // else nothing written
    }

    // 1. Dynamic per-row BF16 -> FP8 E4M3 activation quantization (writes scratch only; skipped if done / prequantized).
    if (!quantized) {
        QW4FM_TRY(launch_quant(st, a.x.dev_ptr<const uint16_t>(), a.x_fp8.dev_ptr<uint8_t>(),
                               a.x_scale.dev_ptr<float>(), a.rows, a.k, xs, v20));
        quantized = true;
    }

    if (!prep.algo.tuned) {
        if (can_autotune) {
            float dummy_ms = 0.0f;
            QW4FM_TRY(autotune_lt_cands(st, d, &prep, w_ptr, xf_ptr, rf_ptr, &dummy_ms));
            if (!prep.ready) {
                return not_handled("fp8row_gemm_mma: raw BF16 wrote y but no raw F32 candidate ran");
            }
        } else if (!cold_tune) {
            prep.algo.tuned = true; // v0.11 rollback: untimed lock while capturing
            lock_cached_algo(prep.key, prep.algo);
        }
    }

    // 2. Native SM121 cuBLASLt FP8 TN GEMM -> raw_f32 (writes scratch only).
    const cublasStatus_t ms    = cublasLtMatmul(prep.handle, d.op, &alpha, w_ptr, d.a, xf_ptr, d.b, &beta, rf_ptr, d.c,
                                                rf_ptr, d.c, &prep.algo.algo, prep.ws.ptr,
                                                static_cast<size_t>(prep.ws.bytes), st);
    if (ms == CUBLAS_STATUS_NOT_SUPPORTED) {
        return not_handled("fp8row_gemm_mma: raw BF16 wrote y but raw F32 cublasLtMatmul NOT_SUPPORTED");
    }
    if (ms != CUBLAS_STATUS_SUCCESS) {
        return fail(err, lt_err(ms, "fp8row_gemm_mma: cublasLtMatmul"));
    }
    QW4FM_TRY(last_launch("fp8row_gemm_mma: cublasLtMatmul"));

    // 3. Scaled epilogue (+ optional HcWrite): the ONLY caller-visible writes.
    if (a.hc_mix_fuse) {
        return not_handled("fp8row_gemm_mma: hc_mix_fuse skipped on F32 fallback");
    }
    QW4FM_TRY(launch_fp8row_epilogue(st, a.raw_f32.dev_ptr<const float>(), a.x_scale.dev_ptr<const float>(),
                                     a.row_scale.dev_ptr<const float>(), a.y.dev_ptr<void>(),
                                     a.hc_fuse ? a.hc_x.dev_ptr<uint16_t>() : nullptr,
                                     a.hc_fuse ? a.hc_inj.dev_ptr<const uint16_t>() : nullptr, ep,
                                     "qw4_fp8row_epilogue"));
    return true;
}

void release_resources() noexcept {
    LtState& S = lt_state();
    std::lock_guard<std::mutex> lk(S.mu);
    for (auto& kv : S.workspaces) {
        if (kv.second.ptr != nullptr) {
            int cur = 0;
            if (cudaGetDevice(&cur) == cudaSuccess && cur != kv.first.first) {
                (void)cudaSetDevice(kv.first.first);
                (void)cudaFree(kv.second.ptr);
                (void)cudaSetDevice(cur);
            } else {
                (void)cudaFree(kv.second.ptr);
            }
        }
    }
    S.workspaces.clear();
    for (auto& kv : S.scrubs) {
        if (kv.second.ptr != nullptr) {
            int cur = 0;
            if (cudaGetDevice(&cur) == cudaSuccess && cur != kv.first) {
                (void)cudaSetDevice(kv.first);
                (void)cudaFree(kv.second.ptr);
                (void)cudaSetDevice(cur);
            } else {
                (void)cudaFree(kv.second.ptr);
            }
        }
    }
    S.scrubs.clear();
    for (auto& kv : S.handles) {
        (void)cublasLtDestroy(kv.second);
    }
    S.handles.clear();
    S.algos.clear();
    S.v22.clear();
    (void)cudaGetLastError();
}

template <typename F> void probe_local_fp8row(F* fn, const char* name, uint32_t* mx, uint32_t* n, Status* st) {
    if (!st->ok()) {
        return;
    }
    cudaFuncAttributes fa{};
    const cudaError_t  e = cudaFuncGetAttributes(&fa, fn);
    if (e != cudaSuccess) {
        (void)cudaGetLastError();
        *st = Status::Err(ErrorCode::BackendError, std::string(name) + ": " + cudaGetErrorString(e));
        return;
    }
    const uint32_t lb = fa.localSizeBytes > 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<uint32_t>(fa.localSizeBytes);
    *mx               = lb > *mx ? lb : *mx;
    ++*n;
}

Status fp8row_v13_local_bytes_for_test(uint32_t* max_local, uint32_t* n_kernels) {
    uint32_t mx = 0u, n = 0u;
    Status   st = Status::Ok();
    probe_local_fp8row(qw4_bf16_to_fp8_row, "qw4_bf16_to_fp8_row", &mx, &n, &st);
    probe_local_fp8row(qw4_bf16_to_fp8_row_reg, "qw4_bf16_to_fp8_row_reg", &mx, &n, &st);
    probe_local_fp8row(qw4_fp8row_epilogue, "qw4_fp8row_epilogue", &mx, &n, &st);
    probe_local_fp8row(qw4_fp8row_epilogue_vec4, "qw4_fp8row_epilogue_vec4", &mx, &n, &st);
    probe_local_fp8row(qw4_fp8row_hc_write_bf16, "qw4_fp8row_hc_write_bf16", &mx, &n, &st);
    if (max_local != nullptr) {
        *max_local = mx;
    }
    if (n_kernels != nullptr) {
        *n_kernels = n;
    }
    return st;
}

// v0.14 FP8_RAW_BF16 epilogue kernels (qw4_fp8row_epilogue_bf16_vec8 + scalar qw4_fp8row_epilogue_bf16): LOCAL: 0 probe.
Status fp8row_v14_local_bytes_for_test(uint32_t* max_local, uint32_t* n_kernels) {
    uint32_t mx = 0u, n = 0u;
    Status   st = Status::Ok();
    probe_local_fp8row(qw4_fp8row_epilogue_bf16_vec8, "qw4_fp8row_epilogue_bf16_vec8", &mx, &n, &st);
    probe_local_fp8row(qw4_fp8row_epilogue_bf16, "qw4_fp8row_epilogue_bf16", &mx, &n, &st);
    if (max_local != nullptr) {
        *max_local = mx;
    }
    if (n_kernels != nullptr) {
        *n_kernels = n;
    }
    return st;
}

// v0.16 hc_read dual-fusion kernels: LOCAL: 0 probe.
Status fp8row_v16_local_bytes_for_test(uint32_t* max_local, uint32_t* n_kernels) {
    uint32_t mx = 0u, n = 0u;
    Status   st = Status::Ok();
    probe_local_fp8row(qw4_fp8row_epilogue_hc_mix_vec8<false>, "qw4_fp8row_epilogue_hc_mix_vec8", &mx, &n, &st);
    probe_local_fp8row(qw4_hc_norm_quant_inj<true, false>, "qw4_hc_norm_quant_inj<true>", &mx, &n, &st);
    probe_local_fp8row(qw4_hc_norm_quant_inj<false, false>, "qw4_hc_norm_quant_inj<false>", &mx, &n, &st);
    if (max_local != nullptr) {
        *max_local = mx;
    }
    if (n_kernels != nullptr) {
        *n_kernels = n;
    }
    return st;
}

// v0.17 HC_DROP_NORMED kernels: LOCAL: 0 probe (4 kernels; the v16 probe above keeps its 3-kernel contract).
Status fp8row_v17_local_bytes_for_test(uint32_t* max_local, uint32_t* n_kernels) {
    uint32_t mx = 0u, n = 0u;
    Status   st = Status::Ok();
    probe_local_fp8row(qw4_fp8row_epilogue_hc_mix_vec8<true>, "qw4_fp8row_epilogue_hc_mix_vec8<from_rs>", &mx, &n,
                       &st);
    probe_local_fp8row(qw4_hc_norm_quant_inj<true, true>, "qw4_hc_norm_quant_inj<true, drop_normed>", &mx, &n, &st);
    probe_local_fp8row(qw4_hc_norm_quant_inj<false, true>, "qw4_hc_norm_quant_inj<false, drop_normed>", &mx, &n, &st);
    probe_local_fp8row(qw4_hc_normed_from_rs, "qw4_hc_normed_from_rs", &mx, &n, &st);
    if (max_local != nullptr) {
        *max_local = mx;
    }
    if (n_kernels != nullptr) {
        *n_kernels = n;
    }
    return st;
}

// v0.20 HC_EPI_V2 kernels: per-kernel localSizeBytes + numRegs (STACK: 0 / LOCAL: 0 / REG <= 128 property).
template <typename F>
void probe_attrs_fp8row(F* fn, const char* name, uint32_t* lb, uint32_t* nr, uint32_t cap, uint32_t* n, Status* st) {
    if (!st->ok()) {
        return;
    }
    cudaFuncAttributes fa{};
    const cudaError_t  e = cudaFuncGetAttributes(&fa, fn);
    if (e != cudaSuccess) {
        (void)cudaGetLastError();
        *st = Status::Err(ErrorCode::BackendError, std::string(name) + ": " + cudaGetErrorString(e));
        return;
    }
    if (*n < cap) {
        if (lb != nullptr) {
            lb[*n] = fa.localSizeBytes > 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<uint32_t>(fa.localSizeBytes);
        }
        if (nr != nullptr) {
            nr[*n] = fa.numRegs < 0 ? 0u : static_cast<uint32_t>(fa.numRegs);
        }
    }
    ++*n;
}

Status fp8row_v20_func_attrs_for_test(uint32_t* local_bytes, uint32_t* num_regs, uint32_t cap, uint32_t* n) {
    uint32_t cnt = 0u;
    Status   st  = Status::Ok();
    // Order is part of the test contract (prop_p20_hc_epi per-kernel register caps): [0] epilogue,
    // [1..4] norm-quant-inj, [5..7] quantizer kG = 1 / 2 / 4, [8..9] hc_mix.
    probe_attrs_fp8row(qw4_fp8row_epilogue_bf16_v20, "qw4_fp8row_epilogue_bf16_v20", local_bytes, num_regs, cap, &cnt,
                       &st);
    probe_attrs_fp8row(qw4_hc_norm_quant_inj_v20<true, true>, "qw4_hc_norm_quant_inj_v20<inj, drop>", local_bytes,
                       num_regs, cap, &cnt, &st);
    probe_attrs_fp8row(qw4_hc_norm_quant_inj_v20<true, false>, "qw4_hc_norm_quant_inj_v20<inj>", local_bytes, num_regs,
                       cap, &cnt, &st);
    probe_attrs_fp8row(qw4_hc_norm_quant_inj_v20<false, true>, "qw4_hc_norm_quant_inj_v20<drop>", local_bytes,
                       num_regs, cap, &cnt, &st);
    probe_attrs_fp8row(qw4_hc_norm_quant_inj_v20<false, false>, "qw4_hc_norm_quant_inj_v20<>", local_bytes, num_regs,
                       cap, &cnt, &st);
    probe_attrs_fp8row(qw4_bf16_to_fp8_row_v20<1u>, "qw4_bf16_to_fp8_row_v20<1>", local_bytes, num_regs, cap, &cnt,
                       &st);
    probe_attrs_fp8row(qw4_bf16_to_fp8_row_v20<2u>, "qw4_bf16_to_fp8_row_v20<2>", local_bytes, num_regs, cap, &cnt,
                       &st);
    probe_attrs_fp8row(qw4_bf16_to_fp8_row_v20<4u>, "qw4_bf16_to_fp8_row_v20<4>", local_bytes, num_regs, cap, &cnt,
                       &st);
    probe_attrs_fp8row(qw4_fp8row_epilogue_hc_mix_v20<true>, "qw4_fp8row_epilogue_hc_mix_v20<from_rs>", local_bytes,
                       num_regs, cap, &cnt, &st);
    probe_attrs_fp8row(qw4_fp8row_epilogue_hc_mix_v20<false>, "qw4_fp8row_epilogue_hc_mix_v20<normed>", local_bytes,
                       num_regs, cap, &cnt, &st);
    if (n != nullptr) {
        *n = cnt;
    }
    return st;
}

void fp8row_v20_launch_counts_for_test(uint64_t* epi, uint64_t* hnq, uint64_t* quant, uint64_t* mix) {
    if (mix != nullptr) {
        *mix = g_v20_mix_launches.load(std::memory_order_relaxed);
    }
    if (epi != nullptr) {
        *epi = g_v20_epi_launches.load(std::memory_order_relaxed);
    }
    if (hnq != nullptr) {
        *hnq = g_v20_hnq_launches.load(std::memory_order_relaxed);
    }
    if (quant != nullptr) {
        *quant = g_v20_quant_launches.load(std::memory_order_relaxed);
    }
}

Status fp8row_v22_func_attrs_for_test(uint32_t* local_bytes, uint32_t* num_regs, uint32_t cap, uint32_t* n) {
    uint32_t cnt = 0u;
    Status   st  = Status::Ok();
    // Order is part of the test contract: modes plain, hc_keep_y, hc_drop_y, hc_mix_normed, hc_mix_rs; each kWM 1, 2.
    probe_attrs_fp8row(qw4_fp8row_mma_fused_v22<kV22Plain, 1u>, "qw4_fp8row_mma_fused_v22<plain, 1>", local_bytes,
                       num_regs, cap, &cnt, &st);
    probe_attrs_fp8row(qw4_fp8row_mma_fused_v22<kV22Plain, 2u>, "qw4_fp8row_mma_fused_v22<plain, 2>", local_bytes,
                       num_regs, cap, &cnt, &st);
    probe_attrs_fp8row(qw4_fp8row_mma_fused_v22<kV22HcKeepY, 1u>, "qw4_fp8row_mma_fused_v22<hc_keep_y, 1>",
                       local_bytes, num_regs, cap, &cnt, &st);
    probe_attrs_fp8row(qw4_fp8row_mma_fused_v22<kV22HcKeepY, 2u>, "qw4_fp8row_mma_fused_v22<hc_keep_y, 2>",
                       local_bytes, num_regs, cap, &cnt, &st);
    probe_attrs_fp8row(qw4_fp8row_mma_fused_v22<kV22HcDropY, 1u>, "qw4_fp8row_mma_fused_v22<hc_drop_y, 1>",
                       local_bytes, num_regs, cap, &cnt, &st);
    probe_attrs_fp8row(qw4_fp8row_mma_fused_v22<kV22HcDropY, 2u>, "qw4_fp8row_mma_fused_v22<hc_drop_y, 2>",
                       local_bytes, num_regs, cap, &cnt, &st);
    probe_attrs_fp8row(qw4_fp8row_mma_fused_v22<kV22MixNormed, 1u>, "qw4_fp8row_mma_fused_v22<hc_mix_normed, 1>",
                       local_bytes, num_regs, cap, &cnt, &st);
    probe_attrs_fp8row(qw4_fp8row_mma_fused_v22<kV22MixNormed, 2u>, "qw4_fp8row_mma_fused_v22<hc_mix_normed, 2>",
                       local_bytes, num_regs, cap, &cnt, &st);
    probe_attrs_fp8row(qw4_fp8row_mma_fused_v22<kV22MixFromRs, 1u>, "qw4_fp8row_mma_fused_v22<hc_mix_rs, 1>",
                       local_bytes, num_regs, cap, &cnt, &st);
    probe_attrs_fp8row(qw4_fp8row_mma_fused_v22<kV22MixFromRs, 2u>, "qw4_fp8row_mma_fused_v22<hc_mix_rs, 2>",
                       local_bytes, num_regs, cap, &cnt, &st);
    if (n != nullptr) {
        *n = cnt;
    }
    return st;
}

void fp8row_v22_launch_counts_for_test(uint64_t* plain, uint64_t* hc_write, uint64_t* hc_mix) {
    if (plain != nullptr) {
        *plain = g_v22_plain_launches.load(std::memory_order_relaxed);
    }
    if (hc_write != nullptr) {
        *hc_write = g_v22_hc_launches.load(std::memory_order_relaxed);
    }
    if (hc_mix != nullptr) {
        *hc_mix = g_v22_mix_launches.load(std::memory_order_relaxed);
    }
}

#undef QW4FM_REQUIRE
#undef QW4FM_TRY

} // namespace stator::qwen4::fp8row
