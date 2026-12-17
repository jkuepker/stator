// src/models/deepseek_v41/kernels/ds41_csa2_exact.cu — DeepSeek-V4.1-Flash-1214 IEEE-strict
// RoPE/YaRN, 584 B FP8+BF16 KV codec, CSA2 Compressor, Hierarchical Lightning Indexer
// (48-SM scorer w/ sm_121a Tensor Core MMA for prefill + exact 4-byte 256-bin radix top-K),
// and exact CSA2 Attention (2-head/block high-occupancy decode + hardware cvt.rn.f16x2.e4m3x2).
// Authoritative contract: docs/plans/2026-12-16-deepseek-v41-math-contracts.md §3 & §6.2.

#include "dsv41_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

namespace stator::deepseek_v41::kernels {

namespace detail {
// Defined in ds41_csa2_prefill.cu (compiled with --use_fast_math for rows > 8 prefill).
Status launch_csa2_attention_prefill(CudaStream& stream,
                                     const BufferView& q_bf16,
                                     const BufferView& swa_ring_u8,
                                     const BufferView& comp_kv_pool_u8,
                                     const BufferView& topk_pos_i32,
                                     const BufferView& attn_sink_f32,
                                     const BufferView& inv_freq_f32,
                                     const BufferView& positions_i32,
                                     const BufferView& out_bf16,
                                     uint32_t rows,
                                     uint32_t local_heads,
                                     uint32_t swa_ring_size,
                                     int32_t min_swa_pos,
                                     bool non_causal_block,
                                     int32_t block_start_pos,
                                     uint32_t block_len);
} // namespace detail

namespace {

inline constexpr unsigned kFullMask = 0xffffffffu;
inline constexpr float kKvAmaxFloor = 1e-4f;
inline constexpr float kInvSqrt32   = 0.17677669529663689f;
inline constexpr float kInvSqrt128  = 0.08838834764831845f;
inline constexpr float kInvSqrt512  = 0.04419417382415922f;
inline constexpr uint32_t kIdxScoreBlocks = 48u; // Full 48 SMs on GB10

inline Status cuda_err(cudaError_t e, const char* what) {
    const ErrorCode code = (e == cudaErrorMemoryAllocation) ? ErrorCode::OutOfMemory : ErrorCode::BackendError;
    return Status::Err(code, std::string(what) + ": " + cudaGetErrorString(e));
}

inline bool radix_topk_disabled() noexcept {
    const char* v = std::getenv("STATOR_NO_DS41_RADIX_TOPK");
    return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
}

inline bool idx_mma_disabled() noexcept {
    const char* v = std::getenv("STATOR_NO_DS41_IDX_MMA");
    return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
}

__host__ __device__ __forceinline__ uint32_t ceil_div(uint32_t a, uint32_t b) {
    return (a + b - 1u) / b;
}

__device__ __forceinline__ float ds41_bf2f(uint16_t b) {
    return __uint_as_float(uint32_t(b) << 16);
}

__device__ __forceinline__ uint16_t ds41_f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return uint16_t(0x7FC0u);
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

__device__ __forceinline__ void ds41_unpack8_bf16(uint4 q, float out[8]) {
    out[0] = __uint_as_float(q.x << 16);
    out[1] = __uint_as_float(q.x & 0xFFFF0000u);
    out[2] = __uint_as_float(q.y << 16);
    out[3] = __uint_as_float(q.y & 0xFFFF0000u);
    out[4] = __uint_as_float(q.z << 16);
    out[5] = __uint_as_float(q.z & 0xFFFF0000u);
    out[6] = __uint_as_float(q.w << 16);
    out[7] = __uint_as_float(q.w & 0xFFFF0000u);
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 890
// Exact OCP FP8 E4M3FN software decode -> FP32 (bias 7, no inf, 0x7F/0xFF = NaN, subnormals m * 2^-9, max 448).
__device__ __forceinline__ float ds41_e4m3fn_to_f32_sw(uint32_t v) {
    const uint32_t s = (v >> 7) & 1u;
    const uint32_t e = (v >> 3) & 0xFu;
    const uint32_t m = v & 7u;
    float mag;
    if (e == 15u && m == 7u) {
        mag = __uint_as_float(0x7FC00000u);
    } else if (e == 0u) {
        mag = __fmul_rn(static_cast<float>(m), 0.001953125f); // m * 2^-9
    } else {
        mag = __uint_as_float(((e + 120u) << 23) | (m << 20));
    }
    return (s != 0u) ? -mag : mag;
}
#endif

// Hardware PTX E4M3FN x 4 -> FP32 x 4 (sm_89+ / sm_121a; bit-exact across all 256 byte values).
__device__ __forceinline__ void ds41_e4m3x4_to_f32x4(uint32_t w, float out[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t h01, h23;
    const uint16_t lo = static_cast<uint16_t>(w & 0xFFFFu);
    const uint16_t hi = static_cast<uint16_t>(w >> 16);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h01) : "h"(lo));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h23) : "h"(hi));
    const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&h01));
    const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&h23));
    out[0] = f01.x;
    out[1] = f01.y;
    out[2] = f23.x;
    out[3] = f23.y;
#else
    out[0] = ds41_e4m3fn_to_f32_sw(w & 0xFFu);
    out[1] = ds41_e4m3fn_to_f32_sw((w >> 8) & 0xFFu);
    out[2] = ds41_e4m3fn_to_f32_sw((w >> 16) & 0xFFu);
    out[3] = ds41_e4m3fn_to_f32_sw((w >> 24) & 0xFFu);
#endif
}

// Exact OCP FP8 E4M3FN encode from FP32 (round-to-nearest-even, saturate at +-448.0, NaN -> 0x7F).
__device__ __forceinline__ uint8_t ds41_f32_to_e4m3fn(float f) {
    const uint32_t u = __float_as_uint(f);
    const uint32_t sign = (u >> 24) & 0x80u;
    const uint32_t mag = u & 0x7FFFFFFFu;
    if (mag > 0x7F800000u) {
        return 0x7Fu;
    }
    if (mag >= 0x43E00000u) {
        return static_cast<uint8_t>(sign | 0x7Eu);
    }
    if (mag <= 0x3A800000u) {
        return static_cast<uint8_t>(sign);
    }
    if (mag < 0x3C800000u) {
        const uint32_t exp = mag >> 23;
        const uint32_t mant = (mag & 0x7FFFFFu) | 0x800000u;
        const uint32_t shift = 141u - exp; // in [21, 24]
        uint32_t q = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1u);
        if (rem > half || (rem == half && (q & 1u) != 0u)) {
            ++q;
        }
        return static_cast<uint8_t>(sign | q);
    }
    const uint32_t lsb = (mag >> 20) & 1u;
    const uint32_t rounded = (mag - (120u << 23)) + 0x7FFFFu + lsb;
    const uint32_t code = rounded >> 20;
    return static_cast<uint8_t>(sign | code);
}

// Contract §3.6 IEEE-bit tile exponent: smallest integer e with amax <= 448 * 2^e.
__device__ __forceinline__ int32_t ds41_tile_exponent(float amax) {
    const uint32_t bits = __float_as_uint(amax);
    int32_t e = static_cast<int32_t>((bits >> 23) & 0xFFu) - 135 +
                (((bits & 0x7FFFFFu) > 0x600000u) ? 1 : 0);
    if (e < -126) {
        e = -126;
    } else if (e > 127) {
        e = 127;
    }
    return e;
}

__device__ __forceinline__ float ds41_warp_sum_f32(float v) {
    v = __fadd_rn(v, __shfl_xor_sync(kFullMask, v, 16));
    v = __fadd_rn(v, __shfl_xor_sync(kFullMask, v, 8));
    v = __fadd_rn(v, __shfl_xor_sync(kFullMask, v, 4));
    v = __fadd_rn(v, __shfl_xor_sync(kFullMask, v, 2));
    v = __fadd_rn(v, __shfl_xor_sync(kFullMask, v, 1));
    return v;
}

__device__ __forceinline__ float ds41_warp_max_f32(float v) {
    v = fmaxf(v, __shfl_xor_sync(kFullMask, v, 16));
    v = fmaxf(v, __shfl_xor_sync(kFullMask, v, 8));
    v = fmaxf(v, __shfl_xor_sync(kFullMask, v, 4));
    v = fmaxf(v, __shfl_xor_sync(kFullMask, v, 2));
    v = fmaxf(v, __shfl_xor_sync(kFullMask, v, 1));
    return v;
}

__device__ __forceinline__ float ds41_block_sum256_f32(float v, float* red, uint32_t sg, uint32_t lane) {
    v = ds41_warp_sum_f32(v);
    if (lane == 0u) {
        red[sg] = v;
    }
    __syncthreads();
    float s = red[0];
#pragma unroll
    for (uint32_t i = 1u; i < 8u; ++i) {
        s = __fadd_rn(s, red[i]);
    }
    __syncthreads();
    return s;
}

__device__ __forceinline__ void ds41_mma_m16n8k16_bf16(float (&d)[4],
                                                       uint32_t a0,
                                                       uint32_t a1,
                                                       uint32_t a2,
                                                       uint32_t a3,
                                                       uint32_t b0,
                                                       uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, "
                 "{%8, %9}, {%0, %1, %2, %3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;
    float res[4];
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint32_t row = g + 8u * (i >> 1);
        const uint32_t col = 2u * t + (i & 1u);
        float sum = d[i];
        for (uint32_t kk = 0u; kk < 16u; ++kk) {
            const uint32_t la = (row & 7u) * 4u + ((kk & 7u) >> 1);
            const uint32_t ra = (row >> 3) + 2u * (kk >> 3);
            const uint32_t x0 = __shfl_sync(kFullMask, a0, la);
            const uint32_t x1 = __shfl_sync(kFullMask, a1, la);
            const uint32_t x2 = __shfl_sync(kFullMask, a2, la);
            const uint32_t x3 = __shfl_sync(kFullMask, a3, la);
            const uint32_t ar = (ra == 0u) ? x0 : ((ra == 1u) ? x1 : ((ra == 2u) ? x2 : x3));
            const uint32_t lb = col * 4u + ((kk & 7u) >> 1);
            const uint32_t y0 = __shfl_sync(kFullMask, b0, lb);
            const uint32_t y1 = __shfl_sync(kFullMask, b1, lb);
            const uint32_t br = ((kk >> 3) != 0u) ? y1 : y0;
            const uint16_t ah = static_cast<uint16_t>(((kk & 1u) != 0u) ? (ar >> 16) : (ar & 0xFFFFu));
            const uint16_t bh = static_cast<uint16_t>(((kk & 1u) != 0u) ? (br >> 16) : (br & 0xFFFFu));
            sum = fmaf(ds41_bf2f(ah), ds41_bf2f(bh), sum);
        }
        res[i] = sum;
    }
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        d[i] = res[i];
    }
#endif
}

// Ordered FP32 -> uint32 total order (NaN -> 0 strictly below -inf, -0.0 == +0.0, +inf -> 0xFF800000).
__device__ __forceinline__ uint32_t ds41_ordered_fp32(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return 0u;
    }
    if ((u & 0x7FFFFFFFu) == 0u) {
        u = 0u;
    }
    return ((u & 0x80000000u) != 0u) ? ~u : (u | 0x80000000u);
}

// Unique deterministic sort key: (ordered_fp32(score) << 32) | (0x7FFFFFFF - pos).
// Higher key wins: score desc, pos asc. Empty sentinel is 0ULL (strictly below every valid key).
__device__ __forceinline__ uint64_t ds41_make_key(float score, uint32_t pos) {
    return (uint64_t(ds41_ordered_fp32(score)) << 32) | uint64_t(0x7FFFFFFFu - pos);
}

// 512-thread block bitonic sort on power-of-2 SMEM array `arr[N]`.
template <typename T, uint32_t N, bool Desc>
__device__ __forceinline__ void ds41_bitonic_sort_512t(T* arr, uint32_t tid) {
    for (uint32_t size = 2u; size <= N; size <<= 1) {
        for (uint32_t stride = size >> 1; stride > 0u; stride >>= 1) {
            for (uint32_t p = tid; p < (N >> 1); p += 512u) {
                const uint32_t blk = p / stride;
                const uint32_t off = p % stride;
                const uint32_t i = (blk * 2u * stride) + off;
                const uint32_t j = i + stride;
                const bool dir_desc = ((i & size) == 0u) ? Desc : !Desc;
                const T vi = arr[i];
                const T vj = arr[j];
                const bool do_swap = dir_desc ? (vi < vj) : (vi > vj);
                if (do_swap) {
                    arr[i] = vj;
                    arr[j] = vi;
                }
            }
            __syncthreads();
        }
    }
}

// Warp-level Lightning Indexer score for 1 compressed key `ikeys[j]`:
//   s_j = sum_{h=0..31} (w_h / sqrt(32)) * max(0, q_h . k_j / sqrt(128))
// All 32 lanes of the warp must call this together (lane h owns head h).
__device__ __forceinline__ float ds41_idx_score_key_warp(const uint16_t* q_smem,
                                                         const float* w_smem,
                                                         uint16_t* k_smem_warp,
                                                         const uint16_t* k_global_row,
                                                         uint32_t lane) {
    // Cooperative coalesced load of 128 BF16 (256 B) via 32 lanes x uint2 (4 BF16/lane).
    const uint2* kg2 = reinterpret_cast<const uint2*>(k_global_row);
    uint2* ks2 = reinterpret_cast<uint2*>(k_smem_warp);
    ks2[lane] = __ldg(kg2 + lane);
    __syncwarp();

    const uint4* qv = reinterpret_cast<const uint4*>(q_smem + lane * kIndexHeadDim);
    const uint4* kv = reinterpret_cast<const uint4*>(k_smem_warp);
    float dot = 0.0f;
#pragma unroll
    for (uint32_t v = 0u; v < 16u; ++v) {
        float qf[8];
        float kf[8];
        ds41_unpack8_bf16(qv[v], qf);
        ds41_unpack8_bf16(kv[v], kf);
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            dot = fmaf(qf[e], kf[e], dot);
        }
    }
    const float relu_d = fmaxf(__fmul_rn(dot, kInvSqrt128), 0.0f);
    const float term = __fmul_rn(__fmul_rn(w_smem[lane], kInvSqrt32), relu_d);
    __syncwarp(); // ensure all lanes finish reading k_smem_warp before caller reuses it
    return ds41_warp_sum_f32(term);
}

// Quantize a 512-dim float vector (read from SMEM) with forward RoPE on [448..512)
// into a 584-byte KV record using 8 warps (warps 0..6: 7 NoPE tiles; warp 7: 64 RoPE dims).
__device__ __forceinline__ void ds41_quantize_584_from_smem(const float* kv_f32,
                                                            const float* inv_freq,
                                                            int32_t rope_pos,
                                                            uint8_t* rec,
                                                            uint32_t warp_id,
                                                            uint32_t lane) {
    if (warp_id < kKvNopeTiles) {
        const uint32_t base = warp_id * kKvNopeTileSize;
        const float v0 = kv_f32[base + lane];
        const float v1 = kv_f32[base + 32u + lane];
        const float amax = fmaxf(ds41_warp_max_f32(fmaxf(fabsf(v0), fabsf(v1))), kKvAmaxFloor);
        const int32_t e = ds41_tile_exponent(amax);
        const float inv_s = __uint_as_float(static_cast<uint32_t>(127 - e) << 23);
        rec[base + lane] = ds41_f32_to_e4m3fn(__fmul_rn(v0, inv_s));
        rec[base + 32u + lane] = ds41_f32_to_e4m3fn(__fmul_rn(v1, inv_s));
        if (lane == 0u) {
            rec[576u + warp_id] = static_cast<uint8_t>(e + 127);
        }
    } else {
        const float ev = kv_f32[kNopeDim + 2u * lane];
        const float od = kv_f32[kNopeDim + 2u * lane + 1u];
        const float theta = __fmul_rn(static_cast<float>(rope_pos), __ldg(inv_freq + lane));
        const float c = cosf(theta);
        const float s = sinf(theta);
        const uint16_t e_bf = ds41_f2bf(__fadd_rn(__fmul_rn(ev, c), -__fmul_rn(od, s)));
        const uint16_t o_bf = ds41_f2bf(__fadd_rn(__fmul_rn(od, c), __fmul_rn(ev, s)));
        const uint32_t off = kNopeDim + 4u * lane;
        rec[off + 0u] = static_cast<uint8_t>(e_bf & 0xFFu);
        rec[off + 1u] = static_cast<uint8_t>(e_bf >> 8);
        rec[off + 2u] = static_cast<uint8_t>(o_bf & 0xFFu);
        rec[off + 3u] = static_cast<uint8_t>(o_bf >> 8);
        if (lane == 0u) {
            rec[583u] = 0u;
        }
    }
}

// Vectorized 64-thread dequantization of one 584-byte KV record into `dst_f32[512]`
// using 8-byte `uint2` loads (always aligned since 584 = 73*8) + hardware cvt.rn.f16x2.e4m3x2.
__device__ __forceinline__ void ds41_dequant_584_to_f32_64t(const uint8_t* __restrict__ rec,
                                                            float* __restrict__ dst_f32,
                                                            uint32_t lt) {
    if (lt < 56u) {
        const uint2 sc2 = __ldg(reinterpret_cast<const uint2*>(rec + 576u));
        const uint32_t tile = lt >> 3; // 0..6
        const uint32_t s_byte = (tile < 4u) ? ((sc2.x >> (tile * 8u)) & 0xFFu)
                                            : ((sc2.y >> ((tile - 4u) * 8u)) & 0xFFu);
        const float scale = __uint_as_float(s_byte << 23);
        const uint2 q2 = __ldg(reinterpret_cast<const uint2*>(rec + lt * 8u));
        float f0[4];
        float f1[4];
        ds41_e4m3x4_to_f32x4(q2.x, f0);
        ds41_e4m3x4_to_f32x4(q2.y, f1);
        float* dst = dst_f32 + lt * 8u;
        dst[0] = __fmul_rn(f0[0], scale);
        dst[1] = __fmul_rn(f0[1], scale);
        dst[2] = __fmul_rn(f0[2], scale);
        dst[3] = __fmul_rn(f0[3], scale);
        dst[4] = __fmul_rn(f1[0], scale);
        dst[5] = __fmul_rn(f1[1], scale);
        dst[6] = __fmul_rn(f1[2], scale);
        dst[7] = __fmul_rn(f1[3], scale);
    } else {
        const uint32_t r_seg = lt - 56u; // 0..7
        const uint2* src2 = reinterpret_cast<const uint2*>(rec + kNopeDim + r_seg * 16u);
        const uint2 a = __ldg(src2 + 0u);
        const uint2 b = __ldg(src2 + 1u);
        float* dst = dst_f32 + kNopeDim + r_seg * 8u;
        dst[0] = __uint_as_float(a.x << 16);
        dst[1] = __uint_as_float(a.x & 0xFFFF0000u);
        dst[2] = __uint_as_float(a.y << 16);
        dst[3] = __uint_as_float(a.y & 0xFFFF0000u);
        dst[4] = __uint_as_float(b.x << 16);
        dst[5] = __uint_as_float(b.x & 0xFFFF0000u);
        dst[6] = __uint_as_float(b.y << 16);
        dst[7] = __uint_as_float(b.y & 0xFFFF0000u);
    }
}

} // namespace

// ============================================================================
// 1. Host RoPE / DeepSeek YaRN Inverse Frequency Precomputation (§3.2)
// ============================================================================
void compute_rope_inv_freq(bool use_yarn, float out_inv_freq[32]) noexcept {
    constexpr double kPi = 3.141592653589793238462643383279502884;
    if (!use_yarn) {
        for (uint32_t k = 0u; k < 32u; ++k) {
            const float exp_f = static_cast<float>(2u * k) / static_cast<float>(kRopeDim);
            const float pos_freq = std::pow(kRopeThetaPlain, exp_f);
            out_inv_freq[k] = 1.0f / pos_freq;
        }
        return;
    }

    auto corr_dim = [&](double num_rot) -> double {
        return (static_cast<double>(kRopeDim) *
                std::log(static_cast<double>(kYarnOrigMaxPos) / (num_rot * 2.0 * kPi))) /
               (2.0 * std::log(static_cast<double>(kRopeThetaCompress)));
    };
    const double low = std::max(0.0, std::floor(corr_dim(static_cast<double>(kYarnBetaFast))));
    double high = std::min(static_cast<double>(kRopeDim - 1u), std::ceil(corr_dim(static_cast<double>(kYarnBetaSlow))));
    if (low == high) {
        high += 0.001;
    }

    const float lo_f = static_cast<float>(low);
    const float hi_f = static_cast<float>(high);
    for (uint32_t k = 0u; k < 32u; ++k) {
        const float exp_f = static_cast<float>(2u * k) / static_cast<float>(kRopeDim);
        const float pos_freq = std::pow(kRopeThetaCompress, exp_f);
        const float extrap = 1.0f / pos_freq;
        const float interp = 1.0f / (kYarnFactor * pos_freq);
        float ramp = (static_cast<float>(k) - lo_f) / (hi_f - lo_f);
        if (ramp < 0.0f) {
            ramp = 0.0f;
        } else if (ramp > 1.0f) {
            ramp = 1.0f;
        }
        const float mask = 1.0f - ramp;
        out_inv_freq[k] = interp * (1.0f - mask) + extrap * mask;
    }
}

// ============================================================================
// 2. GPT-J Interleaved RoPE on last 64 dims (forward & inverse, §3.2)
// ============================================================================
__launch_bounds__(256)
__global__ void ds41_apply_rope_gptj(uint16_t* __restrict__ x,
                                     const float* __restrict__ inv_freq,
                                     const int32_t* __restrict__ positions,
                                     uint32_t rows,
                                     uint32_t num_heads,
                                     uint32_t head_dim,
                                     bool inverse) {
    const uint32_t pair = threadIdx.x; // 0..31
    const uint32_t vec_idx = blockIdx.x * 8u + threadIdx.y;
    const uint32_t total_vecs = rows * num_heads;
    if (vec_idx >= total_vecs) {
        return;
    }
    const uint32_t r = vec_idx / num_heads;
    const uint32_t h = vec_idx - r * num_heads;
    const int32_t pos = positions[r];

    const uint32_t lo = head_dim - kRopeDim;
    uint16_t* ptr = x + (uint64_t(r) * num_heads + h) * head_dim + lo + 2u * pair;

    const float ev = ds41_bf2f(ptr[0]);
    const float od = ds41_bf2f(ptr[1]);
    const float theta = __fmul_rn(static_cast<float>(pos), __ldg(inv_freq + pair));
    const float c = cosf(theta);
    const float s = inverse ? -sinf(theta) : sinf(theta);
    ptr[0] = ds41_f2bf(__fadd_rn(__fmul_rn(ev, c), -__fmul_rn(od, s)));
    ptr[1] = ds41_f2bf(__fadd_rn(__fmul_rn(od, c), __fmul_rn(ev, s)));
}

// ============================================================================
// 3. KV Forward RoPE + 584-byte FP8/BF16 Record Quantization (§3.6)
// ============================================================================
__launch_bounds__(256)
__global__ void ds41_kv_rope_and_quantize_584(const uint16_t* __restrict__ kv_bf16,
                                              const float* __restrict__ inv_freq,
                                              const int32_t* __restrict__ rope_positions,
                                              const int32_t* __restrict__ dst_indices,
                                              uint8_t* __restrict__ kv_pool_u8) {
    const uint32_t r = blockIdx.x;
    const int32_t dst = dst_indices[r];
    if (dst < 0) {
        return;
    }
    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint16_t* src = kv_bf16 + uint64_t(r) * kHeadDim;
    uint8_t* rec = kv_pool_u8 + uint64_t(dst) * kKvRecordBytes;

    if (warp_id < kKvNopeTiles) {
        const uint32_t base = warp_id * kKvNopeTileSize;
        const float v0 = ds41_bf2f(src[base + lane]);
        const float v1 = ds41_bf2f(src[base + 32u + lane]);
        const float amax = fmaxf(ds41_warp_max_f32(fmaxf(fabsf(v0), fabsf(v1))), kKvAmaxFloor);
        const int32_t e = ds41_tile_exponent(amax);
        const float inv_s = __uint_as_float(static_cast<uint32_t>(127 - e) << 23);
        rec[base + lane] = ds41_f32_to_e4m3fn(__fmul_rn(v0, inv_s));
        rec[base + 32u + lane] = ds41_f32_to_e4m3fn(__fmul_rn(v1, inv_s));
        if (lane == 0u) {
            rec[576u + warp_id] = static_cast<uint8_t>(e + 127);
        }
    } else {
        const float ev = ds41_bf2f(src[kNopeDim + 2u * lane]);
        const float od = ds41_bf2f(src[kNopeDim + 2u * lane + 1u]);
        const float theta = __fmul_rn(static_cast<float>(rope_positions[r]), __ldg(inv_freq + lane));
        const float c = cosf(theta);
        const float s = sinf(theta);
        const uint16_t e_bf = ds41_f2bf(__fadd_rn(__fmul_rn(ev, c), -__fmul_rn(od, s)));
        const uint16_t o_bf = ds41_f2bf(__fadd_rn(__fmul_rn(od, c), __fmul_rn(ev, s)));
        const uint32_t off = kNopeDim + 4u * lane;
        rec[off + 0u] = static_cast<uint8_t>(e_bf & 0xFFu);
        rec[off + 1u] = static_cast<uint8_t>(e_bf >> 8);
        rec[off + 2u] = static_cast<uint8_t>(o_bf & 0xFFu);
        rec[off + 3u] = static_cast<uint8_t>(o_bf >> 8);
        if (lane == 0u) {
            rec[583u] = 0u;
        }
    }
}

// ============================================================================
// 4. CSA2 Compressor + 584 B KV Store + Index Key Projection/Norm/RoPE (§3.3)
// ============================================================================
__launch_bounds__(256)
__global__ void ds41_csa2_compress_and_store(const float* __restrict__ kv_c,
                                             const float* __restrict__ sc_c,
                                             const float* __restrict__ carry,
                                             const float* __restrict__ comp_norm,
                                             const uint16_t* __restrict__ idx_wk_f16,
                                             const float* __restrict__ idx_knorm,
                                             const float* __restrict__ inv_freq,
                                             const int32_t* __restrict__ positions,
                                             uint8_t* __restrict__ comp_kv_pool_u8,
                                             uint16_t* __restrict__ ikeys_bf16,
                                             uint32_t compress_ratio) {
    __shared__ float s_lat[kHeadDim];
    __shared__ float s_kraw[kIndexHeadDim];
    __shared__ uint16_t s_knorm_bf[kIndexHeadDim];
    __shared__ float s_red[8];

    const uint32_t r = blockIdx.x;
    const int32_t q = positions[r];
    if (q < 0) {
        return;
    }
    if (compress_ratio == 2u && (((q + 1) & 1) != 0)) {
        return;
    }

    const uint32_t j = static_cast<uint32_t>(q) / compress_ratio;
    const int32_t t_grp = static_cast<int32_t>(j * compress_ratio);

    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint32_t d0 = tid;
    const uint32_t d1 = tid + 256u;
    float p0;
    float p1;
    if (compress_ratio == 2u) {
        const float* ka_ptr = (r == 0u) ? carry : (kv_c + uint64_t(r - 1u) * kHeadDim);
        const float* sa_ptr = (r == 0u) ? (carry + kHeadDim) : (sc_c + uint64_t(r - 1u) * kHeadDim);
        const float* kb_ptr = kv_c + uint64_t(r) * kHeadDim;
        const float* sb_ptr = sc_c + uint64_t(r) * kHeadDim;

        const float sa0 = sa_ptr[d0];
        const float sb0 = sb_ptr[d0];
        const float pk0 = fmaxf(sa0, sb0);
        const float wa0 = expf(__fadd_rn(sa0, -pk0));
        const float wb0 = expf(__fadd_rn(sb0, -pk0));
        p0 = __fdiv_rn(__fadd_rn(__fmul_rn(ka_ptr[d0], wa0), __fmul_rn(kb_ptr[d0], wb0)), __fadd_rn(wa0, wb0));

        const float sa1 = sa_ptr[d1];
        const float sb1 = sb_ptr[d1];
        const float pk1 = fmaxf(sa1, sb1);
        const float wa1 = expf(__fadd_rn(sa1, -pk1));
        const float wb1 = expf(__fadd_rn(sb1, -pk1));
        p1 = __fdiv_rn(__fadd_rn(__fmul_rn(ka_ptr[d1], wa1), __fmul_rn(kb_ptr[d1], wb1)), __fadd_rn(wa1, wb1));
    } else {
        const float* kb_ptr = kv_c + uint64_t(r) * kHeadDim;
        p0 = kb_ptr[d0];
        p1 = kb_ptr[d1];
    }

    const float ss_lat = ds41_block_sum256_f32(fmaf(p0, p0, __fmul_rn(p1, p1)), s_red, warp_id, lane);
    const float rs_lat = rsqrtf(__fadd_rn(__fdiv_rn(ss_lat, static_cast<float>(kHeadDim)), kRmsNormEps));
    s_lat[d0] = ds41_bf2f(ds41_f2bf(__fmul_rn(__fmul_rn(p0, rs_lat), __ldg(comp_norm + d0))));
    s_lat[d1] = ds41_bf2f(ds41_f2bf(__fmul_rn(__fmul_rn(p1, rs_lat), __ldg(comp_norm + d1))));
    __syncthreads();

    ds41_quantize_584_from_smem(s_lat, inv_freq, t_grp, comp_kv_pool_u8 + uint64_t(j) * kKvRecordBytes, warp_id, lane);

    for (uint32_t m = warp_id; m < kIndexHeadDim; m += 8u) {
        const uint16_t* w_row = idx_wk_f16 + uint64_t(m) * kHeadDim;
        float acc = 0.0f;
        for (uint32_t c = lane; c < kHeadDim; c += 32u) {
            const float wv = __half2float(__ushort_as_half(__ldg(w_row + c)));
            acc = fmaf(s_lat[c], wv, acc);
        }
        const float sum = ds41_warp_sum_f32(acc);
        if (lane == 0u) {
            s_kraw[m] = sum;
        }
    }
    __syncthreads();

    const float kv = (tid < kIndexHeadDim) ? s_kraw[tid] : 0.0f;
    const float ss_k = ds41_block_sum256_f32(__fmul_rn(kv, kv), s_red, warp_id, lane);
    const float rs_k = rsqrtf(__fadd_rn(__fdiv_rn(ss_k, static_cast<float>(kIndexHeadDim)), kRmsNormEps));
    if (tid < kIndexHeadDim) {
        s_knorm_bf[tid] = ds41_f2bf(__fmul_rn(__fmul_rn(kv, rs_k), __ldg(idx_knorm + tid)));
    }
    __syncthreads();

    uint16_t* ik_out = ikeys_bf16 + uint64_t(j) * kIndexHeadDim;
    if (tid < 64u) {
        ik_out[tid] = s_knorm_bf[tid];
    } else if (tid < 96u) {
        const uint32_t pair = tid - 64u;
        const float ev = ds41_bf2f(s_knorm_bf[64u + 2u * pair]);
        const float od = ds41_bf2f(s_knorm_bf[64u + 2u * pair + 1u]);
        const float theta = __fmul_rn(static_cast<float>(t_grp), __ldg(inv_freq + pair));
        const float c = cosf(theta);
        const float s = sinf(theta);
        ik_out[64u + 2u * pair] = ds41_f2bf(__fadd_rn(__fmul_rn(ev, c), -__fmul_rn(od, s)));
        ik_out[64u + 2u * pair + 1u] = ds41_f2bf(__fadd_rn(__fmul_rn(od, c), __fmul_rn(ev, s)));
    }
}

__launch_bounds__(512)
__global__ void ds41_csa2_update_carry(const float* __restrict__ kv_c_last,
                                       const float* __restrict__ sc_c_last,
                                       float* __restrict__ carry) {
    const uint32_t d = threadIdx.x;
    if (d < kHeadDim) {
        carry[d] = kv_c_last[d];
        carry[kHeadDim + d] = sc_c_last[d];
    }
}

// ============================================================================
// 5. Hierarchical Lightning Indexer (§3.4)
//    - 48-SM parallel scorers: IEEE-strict for rows <= 8 (G0 exact), sm_121a Tensor Core MMA for rows > 8.
//    - Exact 4-byte 256-bin radix-histogram top-512 & top-2048 selector (bit-identical to bitonic!).
// ============================================================================

// IEEE-strict full-scan parallel scorer (rows <= 8): Grid = (48, rows), Block = (256) (8 warps/block).
__launch_bounds__(256)
__global__ void ds41_idx_score_full(const uint16_t* __restrict__ q_idx,
                                    const uint16_t* __restrict__ w_idx,
                                    const uint16_t* __restrict__ ikeys,
                                    const int32_t* __restrict__ positions,
                                    float* __restrict__ scratch,
                                    uint32_t scratch_stride,
                                    uint32_t compress_ratio,
                                    bool writes_cands) {
    __shared__ __align__(16) uint16_t s_q[kIndexNumHeads * kIndexHeadDim];
    __shared__ float s_w[kIndexNumHeads];
    __shared__ __align__(16) uint16_t s_k[8 * kIndexHeadDim];

    const uint32_t r = blockIdx.y;
    const int32_t q_pos = positions[r];
    if (q_pos < 0) {
        return;
    }
    const uint32_t n_vis = static_cast<uint32_t>(q_pos + 1) / compress_ratio;
    if (n_vis <= kIndexTopK && (!writes_cands || ((n_vis + kCandBlockSize - 1u) / kCandBlockSize) <= kCandTopKBlocks)) {
        return;
    }
    if (n_vis > scratch_stride) {
        return;
    }

    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint16_t* q_row = q_idx + uint64_t(r) * (kIndexNumHeads * kIndexHeadDim);
    for (uint32_t i = tid; i < kIndexNumHeads * kIndexHeadDim; i += 256u) {
        s_q[i] = __ldg(q_row + i);
    }
    if (tid < kIndexNumHeads) {
        s_w[tid] = ds41_bf2f(__ldg(w_idx + uint64_t(r) * kIndexNumHeads + tid));
    }
    __syncthreads();

    float* out_scores = scratch + uint64_t(r) * scratch_stride;
    const uint32_t global_warp = blockIdx.x * 8u + warp_id;
    const uint32_t total_warps = gridDim.x * 8u;
    uint16_t* k_buf = s_k + warp_id * kIndexHeadDim;

    for (uint32_t j = global_warp; j < n_vis; j += total_warps) {
        const float s = ds41_idx_score_key_warp(s_q, s_w, k_buf, ikeys + uint64_t(j) * kIndexHeadDim, lane);
        if (lane == 0u) {
            out_scores[j] = s;
        }
    }
}

// Tensor Core MMA full-scan scorer (rows > 8): Grid = (48, rows), Block = (128) (4 warps x 16 keys/warp).
__launch_bounds__(128)
__global__ void ds41_idx_score_full_mma(const uint16_t* __restrict__ q_idx,
                                        const uint16_t* __restrict__ w_idx,
                                        const uint16_t* __restrict__ ikeys,
                                        const int32_t* __restrict__ positions,
                                        float* __restrict__ scratch,
                                        uint32_t scratch_stride,
                                        uint32_t compress_ratio,
                                        bool writes_cands) {
    constexpr uint32_t kKStride = 136u; // 128 + 8 BF16 (272 B/row, 16B aligned)
    __shared__ __align__(16) uint16_t s_q[kIndexNumHeads * kIndexHeadDim];
    __shared__ float s_ws[kIndexNumHeads];
    __shared__ __align__(16) uint16_t s_k[4][16][kKStride];

    const uint32_t r = blockIdx.y;
    const int32_t q_pos = positions[r];
    if (q_pos < 0) {
        return;
    }
    const uint32_t n_vis = static_cast<uint32_t>(q_pos + 1) / compress_ratio;
    if (n_vis <= kIndexTopK && (!writes_cands || ((n_vis + kCandBlockSize - 1u) / kCandBlockSize) <= kCandTopKBlocks)) {
        return;
    }
    if (n_vis > scratch_stride) {
        return;
    }

    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;

    const uint16_t* q_row = q_idx + uint64_t(r) * (kIndexNumHeads * kIndexHeadDim);
    for (uint32_t i = tid; i < kIndexNumHeads * kIndexHeadDim; i += 128u) {
        s_q[i] = __ldg(q_row + i);
    }
    if (tid < kIndexNumHeads) {
        s_ws[tid] = __fmul_rn(ds41_bf2f(__ldg(w_idx + uint64_t(r) * kIndexNumHeads + tid)), kInvSqrt32);
    }
    __syncthreads();

    const float ws_g0 = s_ws[g];
    const float ws_g8 = s_ws[g + 8u];
    const float ws_g16 = s_ws[16u + g];
    const float ws_g24 = s_ws[24u + g];

    float* out_scores = scratch + uint64_t(r) * scratch_stride;
    const uint32_t global_warp = blockIdx.x * 4u + warp_id;
    const uint32_t total_warps = gridDim.x * 4u;

    for (uint32_t j_base = global_warp * 16u; j_base < n_vis; j_base += total_warps * 16u) {
        // Stage 16 keys for this warp (32 lanes x 4 BF16/lane = 128 BF16 per key)
#pragma unroll
        for (uint32_t ki = 0u; ki < 16u; ++ki) {
            const uint32_t j = j_base + ki;
            uint2 v = {0u, 0u};
            if (j < n_vis) {
                v = __ldg(reinterpret_cast<const uint2*>(ikeys + uint64_t(j) * kIndexHeadDim) + lane);
            }
            reinterpret_cast<uint2*>(s_k[warp_id][ki])[lane] = v;
        }
        __syncwarp();

        float acc[2][2][4] = {{{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}},
                              {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}}};
#pragma unroll
        for (uint32_t kk = 0u; kk < 8u; ++kk) {
            const uint32_t k0 = kk * 16u;
            const uint32_t b0_lo = *reinterpret_cast<const uint32_t*>(&s_k[warp_id][g][k0 + 2u * t]);
            const uint32_t b1_lo = *reinterpret_cast<const uint32_t*>(&s_k[warp_id][g][k0 + 8u + 2u * t]);
            const uint32_t b0_hi = *reinterpret_cast<const uint32_t*>(&s_k[warp_id][g + 8u][k0 + 2u * t]);
            const uint32_t b1_hi = *reinterpret_cast<const uint32_t*>(&s_k[warp_id][g + 8u][k0 + 8u + 2u * t]);
#pragma unroll
            for (uint32_t mh = 0u; mh < 2u; ++mh) {
                const uint32_t h0 = mh * 16u + g;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[h0 * kIndexHeadDim + k0 + 2u * t]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[(h0 + 8u) * kIndexHeadDim + k0 + 2u * t]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[h0 * kIndexHeadDim + k0 + 8u + 2u * t]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[(h0 + 8u) * kIndexHeadDim + k0 + 8u + 2u * t]);
                ds41_mma_m16n8k16_bf16(acc[mh][0], a0, a1, a2, a3, b0_lo, b1_lo);
                ds41_mma_m16n8k16_bf16(acc[mh][1], a0, a1, a2, a3, b0_hi, b1_hi);
            }
        }
        __syncwarp();

        // Weighted ReLU sum over all 32 heads for each of the 4 keys belonging to lane-col t
#pragma unroll
        for (uint32_t nk = 0u; nk < 2u; ++nk) {
#pragma unroll
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                float s = __fmul_rn(ws_g0, fmaxf(__fmul_rn(acc[0][nk][sub], kInvSqrt128), 0.0f));
                s = fmaf(ws_g8, fmaxf(__fmul_rn(acc[0][nk][sub + 2u], kInvSqrt128), 0.0f), s);
                s = fmaf(ws_g16, fmaxf(__fmul_rn(acc[1][nk][sub], kInvSqrt128), 0.0f), s);
                s = fmaf(ws_g24, fmaxf(__fmul_rn(acc[1][nk][sub + 2u], kInvSqrt128), 0.0f), s);
                // Reduce across g = 0..7 (stride 4 lanes apart)
                s = __fadd_rn(s, __shfl_xor_sync(kFullMask, s, 16));
                s = __fadd_rn(s, __shfl_xor_sync(kFullMask, s, 8));
                s = __fadd_rn(s, __shfl_xor_sync(kFullMask, s, 4));
                const uint32_t j = j_base + nk * 8u + 2u * t + sub;
                if (g == 0u && j < n_vis) {
                    out_scores[j] = s;
                }
            }
        }
    }
}

// Fast exact 4-byte 256-bin radix-histogram selector for `K` top items in ascending `pos` order.
// Bit-identical to bitonic top-K over `(ordered_fp32(score) << 32) | (0x7FFFFFFF - pos)`.
// `get_item(i, &valid, &ord32, &pos)` must yield strictly ascending `pos` across valid `i`.
template <uint32_t K, typename ItemFn>
__device__ __forceinline__ void ds41_radix_select_asc_512t(uint32_t n_items,
                                                           ItemFn get_item,
                                                           int32_t* s_pos_out,
                                                           uint32_t* s_hist,
                                                           uint32_t* s_warp_cnt,
                                                           uint32_t* s_warp_base,
                                                           uint32_t* s_ctrl,
                                                           uint32_t tid,
                                                           uint32_t warp_id,
                                                           uint32_t lane) {
    // s_ctrl layout: [0]=prefix, [1]=remaining, [2]=gt_cnt, [3]=all_valid, [4]=gt_wr, [5]=eq_taken
    if (tid == 0u) {
        s_ctrl[0] = 0u;
        s_ctrl[1] = K;
        s_ctrl[2] = 0u;
        s_ctrl[3] = 0u;
    }
    __syncthreads();

    for (uint32_t pass = 0u; pass < 4u; ++pass) {
        if (s_ctrl[3] != 0u) {
            break;
        }
        const uint32_t shift = 24u - pass * 8u;
        const uint32_t prefix_mask = (pass == 0u) ? 0u : (~0u << (shift + 8u));
        const uint32_t prefix = s_ctrl[0];

        if (tid < 256u) {
            s_hist[tid] = 0u;
        }
        __syncthreads();

        for (uint32_t i = tid; i < n_items; i += 512u) {
            bool valid = false;
            uint32_t ord32 = 0u;
            int32_t pos = 0;
            get_item(i, valid, ord32, pos);
            if (valid && ((ord32 & prefix_mask) == prefix)) {
                atomicAdd(&s_hist[(ord32 >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();

        if (tid == 0u) {
            if (pass == 0u) {
                uint32_t total = 0u;
                for (uint32_t b = 0u; b < 256u; ++b) {
                    total += s_hist[b];
                }
                if (total <= K) {
                    s_ctrl[3] = 1u;
                }
            }
            if (s_ctrl[3] == 0u) {
                const uint32_t rem = s_ctrl[1];
                uint32_t acc = 0u;
                uint32_t cut_bin = 0u;
                for (int b = 255; b >= 0; --b) {
                    const uint32_t c = s_hist[b];
                    if (acc + c >= rem) {
                        cut_bin = static_cast<uint32_t>(b);
                        break;
                    }
                    acc += c;
                }
                s_ctrl[0] = prefix | (cut_bin << shift);
                s_ctrl[2] += acc;
                s_ctrl[1] = rem - acc;
            }
        }
        __syncthreads();
    }

    // Initialize output buffer with sentinel INT32_MAX (-1 after sort)
    for (uint32_t i = tid; i < K; i += 512u) {
        s_pos_out[i] = 0x7FFFFFFF;
    }
    if (tid == 0u) {
        s_ctrl[4] = 0u;
        s_ctrl[5] = 0u;
    }
    __syncthreads();

    if (s_ctrl[3] != 0u) {
        // Total valid items <= K: gather every valid item
        for (uint32_t i = tid; i < n_items; i += 512u) {
            bool valid = false;
            uint32_t ord32 = 0u;
            int32_t pos = 0;
            get_item(i, valid, ord32, pos);
            if (valid) {
                const uint32_t dst = atomicAdd(&s_ctrl[4], 1u);
                if (dst < K) {
                    s_pos_out[dst] = pos;
                }
            }
        }
        __syncthreads();
        ds41_bitonic_sort_512t<int32_t, K, false>(s_pos_out, tid);
        return;
    }

    const uint32_t cutoff_ord = s_ctrl[0];
    const uint32_t need_eq = s_ctrl[1];
    const uint32_t expected_gt = s_ctrl[2];

    for (uint32_t base = 0u; base < n_items; base += 512u) {
        const uint32_t i = base + tid;
        bool valid = false;
        uint32_t ord32 = 0u;
        int32_t pos = 0;
        if (i < n_items) {
            get_item(i, valid, ord32, pos);
        }
        if (valid && ord32 > cutoff_ord) {
            const uint32_t dst = atomicAdd(&s_ctrl[4], 1u);
            s_pos_out[dst] = pos;
        }
        const uint32_t taken_before = s_ctrl[5];
        const bool is_eq = valid && (ord32 == cutoff_ord) && (taken_before < need_eq);
        const int n_eq = __syncthreads_count(is_eq ? 1 : 0);
        if (n_eq > 0) {
            const unsigned mask = __ballot_sync(kFullMask, is_eq);
            const uint32_t w_off = static_cast<uint32_t>(__popc(mask & ((1u << lane) - 1u)));
            if (lane == 0u) {
                s_warp_cnt[warp_id] = static_cast<uint32_t>(__popc(mask));
            }
            __syncthreads();
            if (tid == 0u) {
                uint32_t sum = 0u;
#pragma unroll
                for (uint32_t w = 0u; w < 16u; ++w) {
                    s_warp_base[w] = sum;
                    sum += s_warp_cnt[w];
                }
            }
            __syncthreads();
            const uint32_t rank = s_warp_base[warp_id] + w_off;
            if (is_eq && (taken_before + rank < need_eq)) {
                s_pos_out[expected_gt + taken_before + rank] = pos;
            }
            __syncthreads();
            if (tid == 0u) {
                const uint32_t add = static_cast<uint32_t>(n_eq);
                s_ctrl[5] = (taken_before + add < need_eq) ? (taken_before + add) : need_eq;
            }
            __syncthreads();
        }
    }
    __syncthreads();
    ds41_bitonic_sort_512t<int32_t, K, false>(s_pos_out, tid);
}

// Full-scan selector (+ optional Layer-20 top-2048 candidate blocks with newest-block +inf pin).
// Grid = (rows), Block = (512) (16 warps). Uses exact 4-byte radix when scratch available, streaming bitonic otherwise.
__launch_bounds__(512)
__global__ void ds41_idx_select_full(const uint16_t* __restrict__ q_idx,
                                     const uint16_t* __restrict__ w_idx,
                                     const uint16_t* __restrict__ ikeys,
                                     const int32_t* __restrict__ positions,
                                     const float* __restrict__ scratch,
                                     int32_t* __restrict__ topk_pos,
                                     int32_t* __restrict__ cand_blocks,
                                     uint32_t scratch_stride,
                                     uint32_t compress_ratio,
                                     bool writes_cands,
                                     bool use_radix) {
    __shared__ __align__(16) uint16_t s_q[kIndexNumHeads * kIndexHeadDim];
    __shared__ float s_w[kIndexNumHeads];
    __shared__ __align__(16) uint16_t s_k[16 * kIndexHeadDim];
    __shared__ union {
        uint64_t keys[kCandTopKBlocks];
        int32_t  pos[kCandTopKBlocks];
    } s_top;
    __shared__ uint64_t s_buf[kIndexTopK];
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_warp_cnt[16];
    __shared__ uint32_t s_warp_base[16];
    __shared__ uint32_t s_ctrl[6];

    const uint32_t r = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane = tid & 31u;

    const int32_t q_pos = positions[r];
    const uint32_t n_vis = (q_pos >= 0) ? (static_cast<uint32_t>(q_pos + 1) / compress_ratio) : 0u;

    int32_t* out_topk = topk_pos + uint64_t(r) * kIndexTopK;
    int32_t* out_cands = writes_cands ? (cand_blocks + uint64_t(r) * kCandTopKBlocks) : nullptr;

    if (n_vis <= kIndexTopK) {
        out_topk[tid] = (tid < n_vis) ? static_cast<int32_t>(tid) : -1;
        if (writes_cands) {
            const uint32_t nb = (n_vis + kCandBlockSize - 1u) / kCandBlockSize;
            for (uint32_t b = tid; b < kCandTopKBlocks; b += 512u) {
                out_cands[b] = (b < nb) ? static_cast<int32_t>(b) : -1;
            }
        }
        return;
    }

    const bool use_scratch = (scratch != nullptr) && (n_vis <= scratch_stride);
    if (!use_scratch) {
        const uint16_t* q_row = q_idx + uint64_t(r) * (kIndexNumHeads * kIndexHeadDim);
        for (uint32_t i = tid; i < kIndexNumHeads * kIndexHeadDim; i += 512u) {
            s_q[i] = __ldg(q_row + i);
        }
        if (tid < kIndexNumHeads) {
            s_w[tid] = ds41_bf2f(__ldg(w_idx + uint64_t(r) * kIndexNumHeads + tid));
        }
        __syncthreads();
    }

    const float* row_scores = use_scratch ? (scratch + uint64_t(r) * scratch_stride) : nullptr;
    uint16_t* k_buf = s_k + warp_id * kIndexHeadDim;

    // Pass A: Top-512 positions
    if (use_scratch && use_radix && n_vis > 1024u) {
        auto get_pos_item = [&](uint32_t j, bool& valid, uint32_t& ord32, int32_t& pos) {
            valid = true;
            ord32 = ds41_ordered_fp32(__ldg(row_scores + j));
            pos = static_cast<int32_t>(j);
        };
        ds41_radix_select_asc_512t<kIndexTopK>(
            n_vis, get_pos_item, s_top.pos, s_hist, s_warp_cnt, s_warp_base, s_ctrl, tid, warp_id, lane);
        const int32_t p_out = s_top.pos[tid];
        out_topk[tid] = (p_out == 0x7FFFFFFF) ? -1 : p_out;
    } else {
        s_top.keys[tid] = 0ULL;
        __syncthreads();

        for (uint32_t base = 0u; base < n_vis; base += kIndexTopK) {
            if (use_scratch) {
                const uint32_t j = base + tid;
                s_buf[tid] = (j < n_vis) ? ds41_make_key(row_scores[j], j) : 0ULL;
            } else {
                for (uint32_t step = 0u; step < 32u; ++step) {
                    const uint32_t local = warp_id * 32u + step;
                    const uint32_t j = base + local;
                    if (j < n_vis) {
                        const float sc = ds41_idx_score_key_warp(s_q, s_w, k_buf, ikeys + uint64_t(j) * kIndexHeadDim, lane);
                        if (lane == 0u) {
                            s_buf[local] = ds41_make_key(sc, j);
                        }
                    } else if (lane == 0u) {
                        s_buf[local] = 0ULL;
                    }
                }
            }
            __syncthreads();

            ds41_bitonic_sort_512t<uint64_t, kIndexTopK, false>(s_buf, tid);
            if (s_buf[tid] > s_top.keys[tid]) {
                s_top.keys[tid] = s_buf[tid];
            }
            __syncthreads();
            ds41_bitonic_sort_512t<uint64_t, kIndexTopK, true>(s_top.keys, tid);
        }

        const uint64_t k_win = s_top.keys[tid];
        __syncthreads();
        s_top.pos[tid] = (k_win == 0ULL) ? 0x7FFFFFFF : static_cast<int32_t>(0x7FFFFFFFu - static_cast<uint32_t>(k_win & 0xFFFFFFFFu));
        __syncthreads();
        ds41_bitonic_sort_512t<int32_t, kIndexTopK, false>(s_top.pos, tid);
        const int32_t p_out = s_top.pos[tid];
        out_topk[tid] = (p_out == 0x7FFFFFFF) ? -1 : p_out;
    }

    if (!writes_cands) {
        return;
    }

    // Pass B: Layer-20 top-2048 candidate blocks (block size 8, newest block pinned to +inf)
    __syncthreads();
    const uint32_t nb = (n_vis + kCandBlockSize - 1u) / kCandBlockSize;
    if (nb <= kCandTopKBlocks) {
        for (uint32_t b = tid; b < kCandTopKBlocks; b += 512u) {
            out_cands[b] = (b < nb) ? static_cast<int32_t>(b) : -1;
        }
        return;
    }

    const uint32_t last_b = (n_vis - 1u) / kCandBlockSize;

    if (use_scratch && use_radix) {
        auto get_blk_item = [&](uint32_t b, bool& valid, uint32_t& ord32, int32_t& pos) {
            valid = true;
            pos = static_cast<int32_t>(b);
            if (b == last_b) {
                ord32 = 0xFF800000u; // +inf pin for newest block!
            } else {
                const uint32_t j0 = b * kCandBlockSize;
                const uint32_t j1 = (j0 + kCandBlockSize < n_vis) ? (j0 + kCandBlockSize) : n_vis;
                float bsc = __uint_as_float(0xFF800000u);
                for (uint32_t j = j0; j < j1; ++j) {
                    bsc = fmaxf(bsc, __ldg(row_scores + j));
                }
                ord32 = ds41_ordered_fp32(bsc);
            }
        };
        ds41_radix_select_asc_512t<kCandTopKBlocks>(
            nb, get_blk_item, s_top.pos, s_hist, s_warp_cnt, s_warp_base, s_ctrl, tid, warp_id, lane);
#pragma unroll
        for (uint32_t step = 0u; step < 4u; ++step) {
            const uint32_t idx = tid + step * 512u;
            const int32_t b_out = s_top.pos[idx];
            out_cands[idx] = (b_out == 0x7FFFFFFF) ? -1 : b_out;
        }
        return;
    }

    for (uint32_t i = tid; i < kCandTopKBlocks; i += 512u) {
        s_top.keys[i] = 0ULL;
    }
    __syncthreads();

    for (uint32_t b_base = 0u; b_base < nb; b_base += kIndexTopK) {
        if (use_scratch) {
            const uint32_t b = b_base + tid;
            if (b < nb) {
                float bsc;
                if (b == last_b) {
                    bsc = __uint_as_float(0x7F800000u);
                } else {
                    const uint32_t j0 = b * kCandBlockSize;
                    const uint32_t j1 = (j0 + kCandBlockSize < n_vis) ? (j0 + kCandBlockSize) : n_vis;
                    bsc = __uint_as_float(0xFF800000u);
                    for (uint32_t j = j0; j < j1; ++j) {
                        bsc = fmaxf(bsc, row_scores[j]);
                    }
                }
                s_buf[tid] = ds41_make_key(bsc, b);
            } else {
                s_buf[tid] = 0ULL;
            }
        } else {
            for (uint32_t step = 0u; step < 32u; ++step) {
                const uint32_t local = warp_id * 32u + step;
                const uint32_t b = b_base + local;
                if (b < nb) {
                    if (b == last_b) {
                        if (lane == 0u) {
                            s_buf[local] = ds41_make_key(__uint_as_float(0x7F800000u), b);
                        }
                    } else {
                        const uint32_t j0 = b * kCandBlockSize;
                        const uint32_t j1 = (j0 + kCandBlockSize < n_vis) ? (j0 + kCandBlockSize) : n_vis;
                        float bsc = __uint_as_float(0xFF800000u);
                        for (uint32_t j = j0; j < j1; ++j) {
                            const float sc = ds41_idx_score_key_warp(s_q, s_w, k_buf, ikeys + uint64_t(j) * kIndexHeadDim, lane);
                            bsc = fmaxf(bsc, sc);
                        }
                        if (lane == 0u) {
                            s_buf[local] = ds41_make_key(bsc, b);
                        }
                    }
                } else if (lane == 0u) {
                    s_buf[local] = 0ULL;
                }
            }
        }
        __syncthreads();

        ds41_bitonic_sort_512t<uint64_t, kIndexTopK, false>(s_buf, tid);
        const uint32_t dst_slot = (kCandTopKBlocks - kIndexTopK) + tid;
        if (s_buf[tid] > s_top.keys[dst_slot]) {
            s_top.keys[dst_slot] = s_buf[tid];
        }
        __syncthreads();
        ds41_bitonic_sort_512t<uint64_t, kCandTopKBlocks, true>(s_top.keys, tid);
    }

    int32_t local_b[4];
#pragma unroll
    for (uint32_t step = 0u; step < 4u; ++step) {
        const uint64_t kb = s_top.keys[tid + step * 512u];
        local_b[step] = (kb == 0ULL) ? 0x7FFFFFFF : static_cast<int32_t>(0x7FFFFFFFu - static_cast<uint32_t>(kb & 0xFFFFFFFFu));
    }
    __syncthreads();
#pragma unroll
    for (uint32_t step = 0u; step < 4u; ++step) {
        s_top.pos[tid + step * 512u] = local_b[step];
    }
    __syncthreads();
    ds41_bitonic_sort_512t<int32_t, kCandTopKBlocks, false>(s_top.pos, tid);
#pragma unroll
    for (uint32_t step = 0u; step < 4u; ++step) {
        const uint32_t idx = tid + step * 512u;
        const int32_t b_out = s_top.pos[idx];
        out_cands[idx] = (b_out == 0x7FFFFFFF) ? -1 : b_out;
    }
}

// Reindex parallel scorer (IEEE-strict for rows <= 8): Grid = (48, rows), Block = (256) (8 warps/block).
__launch_bounds__(256)
__global__ void ds41_idx_score_cands(const uint16_t* __restrict__ q_idx,
                                     const uint16_t* __restrict__ w_idx,
                                     const uint16_t* __restrict__ ikeys,
                                     const int32_t* __restrict__ positions,
                                     const int32_t* __restrict__ cand_blocks,
                                     float* __restrict__ scratch,
                                     uint32_t scratch_stride,
                                     uint32_t compress_ratio) {
    __shared__ __align__(16) uint16_t s_q[kIndexNumHeads * kIndexHeadDim];
    __shared__ float s_w[kIndexNumHeads];
    __shared__ __align__(16) uint16_t s_k[8 * kIndexHeadDim];

    const uint32_t r = blockIdx.y;
    const int32_t q_pos = positions[r];
    if (q_pos < 0 || scratch_stride < kCandMaxPositions) {
        return;
    }
    const uint32_t n_vis = static_cast<uint32_t>(q_pos + 1) / compress_ratio;
    if (n_vis == 0u) {
        return;
    }

    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint16_t* q_row = q_idx + uint64_t(r) * (kIndexNumHeads * kIndexHeadDim);
    for (uint32_t i = tid; i < kIndexNumHeads * kIndexHeadDim; i += 256u) {
        s_q[i] = __ldg(q_row + i);
    }
    if (tid < kIndexNumHeads) {
        s_w[tid] = ds41_bf2f(__ldg(w_idx + uint64_t(r) * kIndexNumHeads + tid));
    }
    __syncthreads();

    const int32_t* cands_r = cand_blocks + uint64_t(r) * kCandTopKBlocks;
    float* out_scores = scratch + uint64_t(r) * scratch_stride;
    uint16_t* k_buf = s_k + warp_id * kIndexHeadDim;

    const uint32_t global_warp = blockIdx.x * 8u + warp_id;
    const uint32_t total_warps = gridDim.x * 8u;
    for (uint32_t slot = global_warp; slot < kCandMaxPositions; slot += total_warps) {
        const int32_t blk = cands_r[slot >> 3];
        const uint32_t off = slot & 7u;
        if (blk >= 0) {
            const uint32_t j = static_cast<uint32_t>(blk) * kCandBlockSize + off;
            if (j < n_vis) {
                const float sc = ds41_idx_score_key_warp(s_q, s_w, k_buf, ikeys + uint64_t(j) * kIndexHeadDim, lane);
                if (lane == 0u) {
                    out_scores[slot] = sc;
                }
                continue;
            }
        }
        if (lane == 0u) {
            out_scores[slot] = __uint_as_float(0xFF800000u);
        }
    }
}

// Reindex Tensor Core MMA scorer (rows > 8): Grid = (48, rows), Block = (128) (4 warps x 16 slots/warp).
__launch_bounds__(128)
__global__ void ds41_idx_score_cands_mma(const uint16_t* __restrict__ q_idx,
                                         const uint16_t* __restrict__ w_idx,
                                         const uint16_t* __restrict__ ikeys,
                                         const int32_t* __restrict__ positions,
                                         const int32_t* __restrict__ cand_blocks,
                                         float* __restrict__ scratch,
                                         uint32_t scratch_stride,
                                         uint32_t compress_ratio) {
    constexpr uint32_t kKStride = 136u;
    __shared__ __align__(16) uint16_t s_q[kIndexNumHeads * kIndexHeadDim];
    __shared__ float s_ws[kIndexNumHeads];
    __shared__ __align__(16) uint16_t s_k[4][16][kKStride];

    const uint32_t r = blockIdx.y;
    const int32_t q_pos = positions[r];
    if (q_pos < 0 || scratch_stride < kCandMaxPositions) {
        return;
    }
    const uint32_t n_vis = static_cast<uint32_t>(q_pos + 1) / compress_ratio;
    if (n_vis == 0u) {
        return;
    }

    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;

    const uint16_t* q_row = q_idx + uint64_t(r) * (kIndexNumHeads * kIndexHeadDim);
    for (uint32_t i = tid; i < kIndexNumHeads * kIndexHeadDim; i += 128u) {
        s_q[i] = __ldg(q_row + i);
    }
    if (tid < kIndexNumHeads) {
        s_ws[tid] = __fmul_rn(ds41_bf2f(__ldg(w_idx + uint64_t(r) * kIndexNumHeads + tid)), kInvSqrt32);
    }
    __syncthreads();

    const float ws_g0 = s_ws[g];
    const float ws_g8 = s_ws[g + 8u];
    const float ws_g16 = s_ws[16u + g];
    const float ws_g24 = s_ws[24u + g];

    const int32_t* cands_r = cand_blocks + uint64_t(r) * kCandTopKBlocks;
    float* out_scores = scratch + uint64_t(r) * scratch_stride;
    const uint32_t global_warp = blockIdx.x * 4u + warp_id;
    const uint32_t total_warps = gridDim.x * 4u;

    for (uint32_t slot_base = global_warp * 16u; slot_base < kCandMaxPositions; slot_base += total_warps * 16u) {
        const int32_t blk0 = cands_r[slot_base >> 3];
        const int32_t blk1 = cands_r[(slot_base + 8u) >> 3];
        if (blk0 < 0 && blk1 < 0) {
            if (lane < 16u) {
                out_scores[slot_base + lane] = __uint_as_float(0xFF800000u);
            }
            continue;
        }
#pragma unroll
        for (uint32_t ki = 0u; ki < 16u; ++ki) {
            const int32_t blk = (ki < 8u) ? blk0 : blk1;
            const uint32_t off = ki & 7u;
            uint2 v = {0u, 0u};
            if (blk >= 0) {
                const uint32_t j = static_cast<uint32_t>(blk) * kCandBlockSize + off;
                if (j < n_vis) {
                    v = __ldg(reinterpret_cast<const uint2*>(ikeys + uint64_t(j) * kIndexHeadDim) + lane);
                }
            }
            reinterpret_cast<uint2*>(s_k[warp_id][ki])[lane] = v;
        }
        __syncwarp();

        float acc[2][2][4] = {{{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}},
                              {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}}};
#pragma unroll
        for (uint32_t kk = 0u; kk < 8u; ++kk) {
            const uint32_t k0 = kk * 16u;
            const uint32_t b0_lo = *reinterpret_cast<const uint32_t*>(&s_k[warp_id][g][k0 + 2u * t]);
            const uint32_t b1_lo = *reinterpret_cast<const uint32_t*>(&s_k[warp_id][g][k0 + 8u + 2u * t]);
            const uint32_t b0_hi = *reinterpret_cast<const uint32_t*>(&s_k[warp_id][g + 8u][k0 + 2u * t]);
            const uint32_t b1_hi = *reinterpret_cast<const uint32_t*>(&s_k[warp_id][g + 8u][k0 + 8u + 2u * t]);
#pragma unroll
            for (uint32_t mh = 0u; mh < 2u; ++mh) {
                const uint32_t h0 = mh * 16u + g;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[h0 * kIndexHeadDim + k0 + 2u * t]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[(h0 + 8u) * kIndexHeadDim + k0 + 2u * t]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[h0 * kIndexHeadDim + k0 + 8u + 2u * t]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[(h0 + 8u) * kIndexHeadDim + k0 + 8u + 2u * t]);
                ds41_mma_m16n8k16_bf16(acc[mh][0], a0, a1, a2, a3, b0_lo, b1_lo);
                ds41_mma_m16n8k16_bf16(acc[mh][1], a0, a1, a2, a3, b0_hi, b1_hi);
            }
        }
        __syncwarp();

#pragma unroll
        for (uint32_t nk = 0u; nk < 2u; ++nk) {
            const int32_t blk = (nk == 0u) ? blk0 : blk1;
#pragma unroll
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                float s = __fmul_rn(ws_g0, fmaxf(__fmul_rn(acc[0][nk][sub], kInvSqrt128), 0.0f));
                s = fmaf(ws_g8, fmaxf(__fmul_rn(acc[0][nk][sub + 2u], kInvSqrt128), 0.0f), s);
                s = fmaf(ws_g16, fmaxf(__fmul_rn(acc[1][nk][sub], kInvSqrt128), 0.0f), s);
                s = fmaf(ws_g24, fmaxf(__fmul_rn(acc[1][nk][sub + 2u], kInvSqrt128), 0.0f), s);
                s = __fadd_rn(s, __shfl_xor_sync(kFullMask, s, 16));
                s = __fadd_rn(s, __shfl_xor_sync(kFullMask, s, 8));
                s = __fadd_rn(s, __shfl_xor_sync(kFullMask, s, 4));
                if (g == 0u) {
                    const uint32_t off = 2u * t + sub;
                    const uint32_t slot = slot_base + nk * 8u + off;
                    const bool ok = (blk >= 0) && (static_cast<uint32_t>(blk) * kCandBlockSize + off < n_vis);
                    out_scores[slot] = ok ? s : __uint_as_float(0xFF800000u);
                }
            }
        }
    }
}

// Reindex top-512 selector: Grid = (rows), Block = (512). Uses exact 4-byte radix when scratch available & sorted.
__launch_bounds__(512)
__global__ void ds41_idx_select_cands(const uint16_t* __restrict__ q_idx,
                                      const uint16_t* __restrict__ w_idx,
                                      const uint16_t* __restrict__ ikeys,
                                      const int32_t* __restrict__ positions,
                                      const int32_t* __restrict__ cand_blocks,
                                      const float* __restrict__ scratch,
                                      int32_t* __restrict__ topk_pos,
                                      uint32_t scratch_stride,
                                      uint32_t compress_ratio,
                                      bool use_radix) {
    __shared__ __align__(16) uint16_t s_q[kIndexNumHeads * kIndexHeadDim];
    __shared__ float s_w[kIndexNumHeads];
    __shared__ __align__(16) uint16_t s_k[16 * kIndexHeadDim];
    __shared__ union {
        uint64_t keys[kIndexTopK];
        int32_t  pos[kIndexTopK];
    } s_top;
    __shared__ uint64_t s_buf[kIndexTopK];
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_warp_cnt[16];
    __shared__ uint32_t s_warp_base[16];
    __shared__ uint32_t s_ctrl[6];
    __shared__ uint32_t s_unsorted;

    const uint32_t r = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane = tid & 31u;

    const int32_t q_pos = positions[r];
    const uint32_t n_vis = (q_pos >= 0) ? (static_cast<uint32_t>(q_pos + 1) / compress_ratio) : 0u;
    int32_t* out_topk = topk_pos + uint64_t(r) * kIndexTopK;

    if (n_vis == 0u) {
        out_topk[tid] = -1;
        return;
    }

    const int32_t* cands_r = cand_blocks + uint64_t(r) * kCandTopKBlocks;
    const bool use_scratch = (scratch != nullptr) && (scratch_stride >= kCandMaxPositions);

    // Verify candidate blocks are ascending (always true for Layer-20 outputs) before radix select
    bool do_radix = use_scratch && use_radix;
    if (do_radix) {
        if (tid == 0u) {
            s_unsorted = 0u;
        }
        __syncthreads();
        for (uint32_t bi = tid + 1u; bi < kCandTopKBlocks; bi += 512u) {
            const int32_t cur = cands_r[bi];
            const int32_t prev = cands_r[bi - 1u];
            if (cur >= 0 && (prev < 0 || cur <= prev)) {
                s_unsorted = 1u;
            }
        }
        __syncthreads();
        if (s_unsorted != 0u) {
            do_radix = false;
        }
    }

    const float* row_scores = use_scratch ? (scratch + uint64_t(r) * scratch_stride) : nullptr;
    if (do_radix) {
        auto get_cand_item = [&](uint32_t slot, bool& valid, uint32_t& ord32, int32_t& pos) {
            const int32_t blk = cands_r[slot >> 3];
            if (blk >= 0) {
                const uint32_t j = static_cast<uint32_t>(blk) * kCandBlockSize + (slot & 7u);
                if (j < n_vis) {
                    valid = true;
                    ord32 = ds41_ordered_fp32(__ldg(row_scores + slot));
                    pos = static_cast<int32_t>(j);
                    return;
                }
            }
            valid = false;
            ord32 = 0u;
            pos = 0;
        };
        ds41_radix_select_asc_512t<kIndexTopK>(
            kCandMaxPositions, get_cand_item, s_top.pos, s_hist, s_warp_cnt, s_warp_base, s_ctrl, tid, warp_id, lane);
        const int32_t p_out = s_top.pos[tid];
        out_topk[tid] = (p_out == 0x7FFFFFFF) ? -1 : p_out;
        return;
    }

    if (!use_scratch) {
        const uint16_t* q_row = q_idx + uint64_t(r) * (kIndexNumHeads * kIndexHeadDim);
        for (uint32_t i = tid; i < kIndexNumHeads * kIndexHeadDim; i += 512u) {
            s_q[i] = __ldg(q_row + i);
        }
        if (tid < kIndexNumHeads) {
            s_w[tid] = ds41_bf2f(__ldg(w_idx + uint64_t(r) * kIndexNumHeads + tid));
        }
        __syncthreads();
    }

    uint16_t* k_buf = s_k + warp_id * kIndexHeadDim;
    s_top.keys[tid] = 0ULL;
    __syncthreads();

    for (uint32_t slot_base = 0u; slot_base < kCandMaxPositions; slot_base += kIndexTopK) {
        if (use_scratch) {
            const uint32_t slot = slot_base + tid;
            const int32_t blk = cands_r[slot >> 3];
            if (blk >= 0) {
                const uint32_t j = static_cast<uint32_t>(blk) * kCandBlockSize + (slot & 7u);
                s_buf[tid] = (j < n_vis) ? ds41_make_key(row_scores[slot], j) : 0ULL;
            } else {
                s_buf[tid] = 0ULL;
            }
        } else {
            for (uint32_t step = 0u; step < 32u; ++step) {
                const uint32_t local = warp_id * 32u + step;
                const uint32_t slot = slot_base + local;
                const int32_t blk = cands_r[slot >> 3];
                if (blk >= 0) {
                    const uint32_t j = static_cast<uint32_t>(blk) * kCandBlockSize + (slot & 7u);
                    if (j < n_vis) {
                        const float sc = ds41_idx_score_key_warp(s_q, s_w, k_buf, ikeys + uint64_t(j) * kIndexHeadDim, lane);
                        if (lane == 0u) {
                            s_buf[local] = ds41_make_key(sc, j);
                        }
                        continue;
                    }
                }
                if (lane == 0u) {
                    s_buf[local] = 0ULL;
                }
            }
        }
        __syncthreads();

        ds41_bitonic_sort_512t<uint64_t, kIndexTopK, false>(s_buf, tid);
        if (s_buf[tid] > s_top.keys[tid]) {
            s_top.keys[tid] = s_buf[tid];
        }
        __syncthreads();
        ds41_bitonic_sort_512t<uint64_t, kIndexTopK, true>(s_top.keys, tid);
    }

    const uint64_t k_win = s_top.keys[tid];
    __syncthreads();
    s_top.pos[tid] = (k_win == 0ULL) ? 0x7FFFFFFF : static_cast<int32_t>(0x7FFFFFFFu - static_cast<uint32_t>(k_win & 0xFFFFFFFFu));
    __syncthreads();
    ds41_bitonic_sort_512t<int32_t, kIndexTopK, false>(s_top.pos, tid);
    const int32_t p_out = s_top.pos[tid];
    out_topk[tid] = (p_out == 0x7FFFFFFF) ? -1 : p_out;
}

// ============================================================================
// 6. CSA2 Attention Core — High-Occupancy IEEE-Strict Decode/Verify Kernel (§3.5 & §6.2)
//    Grid = (ceil(local_heads / 2), rows), Block = (64) (2 warps = 2 heads/block -> 16 blocks @ R=1, 96 @ R=6).
//    kBK = 8 (16 KiB SMEM, 2x fewer barriers), vectorized uint2 + hardware cvt.rn.f16x2.e4m3x2 decode.
//    100% G0 row-exact for R = 1..8 (row r independent of rows).
// ============================================================================
__launch_bounds__(64)
__global__ void ds41_csa2_attention_exact(const uint16_t* __restrict__ q_bf16,
                                          const uint8_t* __restrict__ swa_ring_u8,
                                          const uint8_t* __restrict__ comp_kv_pool_u8,
                                          const int32_t* __restrict__ topk_pos_i32,
                                          const float* __restrict__ attn_sink_f32,
                                          const float* __restrict__ inv_freq_f32,
                                          const int32_t* __restrict__ positions_i32,
                                          uint16_t* __restrict__ out_bf16,
                                          uint32_t local_heads,
                                          uint32_t swa_ring_size,
                                          int32_t min_swa_pos,
                                          bool non_causal_block,
                                          int32_t block_start_pos,
                                          uint32_t block_len) {
    constexpr uint32_t kBK = 8u;
    __shared__ float s_k[kBK][kHeadDim];
    __shared__ int32_t s_batch_idx[kBK];
    __shared__ uint32_t s_cursor;

    const uint32_t r = blockIdx.y;
    const uint32_t tid = threadIdx.x; // 0..63
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t h = blockIdx.x * 2u + warp_id;
    const bool h_valid = (h < local_heads);

    const int32_t q_pos = positions_i32[r];

    float q_nope[14];
    float q_re = 0.0f;
    float q_ro = 0.0f;
    float acc_nope[14];
    float acc_re = 0.0f;
    float acc_ro = 0.0f;
    float m = 0.0f;
    float l = 1.0f;

    if (h_valid) {
        const uint16_t* q_h = q_bf16 + (uint64_t(r) * local_heads + h) * kHeadDim;
#pragma unroll
        for (uint32_t t = 0u; t < 7u; ++t) {
            q_nope[2u * t + 0u] = ds41_bf2f(q_h[t * 64u + lane]);
            q_nope[2u * t + 1u] = ds41_bf2f(q_h[t * 64u + 32u + lane]);
            acc_nope[2u * t + 0u] = 0.0f;
            acc_nope[2u * t + 1u] = 0.0f;
        }
        q_re = ds41_bf2f(q_h[kNopeDim + 2u * lane]);
        q_ro = ds41_bf2f(q_h[kNopeDim + 2u * lane + 1u]);
        m = attn_sink_f32[h];
    }

    auto process_batch = [&](uint32_t cnt) {
        if (h_valid) {
            for (uint32_t ki = 0u; ki < cnt; ++ki) {
                const float* k_row = s_k[ki];
                float dot = 0.0f;
#pragma unroll
                for (uint32_t t = 0u; t < 7u; ++t) {
                    dot = fmaf(q_nope[2u * t + 0u], k_row[t * 64u + lane], dot);
                    dot = fmaf(q_nope[2u * t + 1u], k_row[t * 64u + 32u + lane], dot);
                }
                dot = fmaf(q_re, k_row[kNopeDim + 2u * lane], dot);
                dot = fmaf(q_ro, k_row[kNopeDim + 2u * lane + 1u], dot);
                const float score = __fmul_rn(ds41_warp_sum_f32(dot), kInvSqrt512);
                if (score > m) {
                    const float alpha = expf(__fadd_rn(m, -score));
                    l = __fadd_rn(__fmul_rn(l, alpha), 1.0f);
#pragma unroll
                    for (uint32_t t = 0u; t < 7u; ++t) {
                        acc_nope[2u * t + 0u] = fmaf(acc_nope[2u * t + 0u], alpha, k_row[t * 64u + lane]);
                        acc_nope[2u * t + 1u] = fmaf(acc_nope[2u * t + 1u], alpha, k_row[t * 64u + 32u + lane]);
                    }
                    acc_re = fmaf(acc_re, alpha, k_row[kNopeDim + 2u * lane]);
                    acc_ro = fmaf(acc_ro, alpha, k_row[kNopeDim + 2u * lane + 1u]);
                    m = score;
                } else {
                    const float p = expf(__fadd_rn(score, -m));
                    l = __fadd_rn(l, p);
#pragma unroll
                    for (uint32_t t = 0u; t < 7u; ++t) {
                        acc_nope[2u * t + 0u] = fmaf(p, k_row[t * 64u + lane], acc_nope[2u * t + 0u]);
                        acc_nope[2u * t + 1u] = fmaf(p, k_row[t * 64u + 32u + lane], acc_nope[2u * t + 1u]);
                    }
                    acc_re = fmaf(p, k_row[kNopeDim + 2u * lane], acc_re);
                    acc_ro = fmaf(p, k_row[kNopeDim + 2u * lane + 1u], acc_ro);
                }
            }
        }
    };

    // 1. Selected compressed KV rows (skipped if comp_kv_pool_u8 or topk_pos_i32 is null)
    if (comp_kv_pool_u8 != nullptr && topk_pos_i32 != nullptr) {
        const int32_t* topk_r = topk_pos_i32 + uint64_t(r) * kIndexTopK;
        if (tid == 0u) {
            s_cursor = 0u;
        }
        __syncthreads();
        while (true) {
            if (tid == 0u) {
                uint32_t c = s_cursor;
                uint32_t cnt = 0u;
                while (c < kIndexTopK && cnt < kBK) {
                    const int32_t idx = topk_r[c++];
                    if (idx >= 0) {
                        s_batch_idx[cnt++] = idx;
                    }
                }
                s_cursor = c;
                while (cnt < kBK) {
                    s_batch_idx[cnt++] = -1;
                }
            }
            __syncthreads();
            const bool done = (s_cursor >= kIndexTopK);
            uint32_t valid_cnt = 0u;
#pragma unroll
            for (uint32_t ki = 0u; ki < kBK; ++ki) {
                if (s_batch_idx[ki] >= 0) {
                    ++valid_cnt;
                }
            }
            if (valid_cnt == 0u) {
                break;
            }
            for (uint32_t ki = 0u; ki < valid_cnt; ++ki) {
                ds41_dequant_584_to_f32_64t(
                    comp_kv_pool_u8 + uint64_t(s_batch_idx[ki]) * kKvRecordBytes, s_k[ki], tid);
            }
            __syncthreads();
            process_batch(valid_cnt);
            __syncthreads();
            if (done) {
                break;
            }
        }
    }

    // 2. SWA ring rows in [swa_lo, swa_hi]
    int32_t swa_lo;
    int32_t swa_hi;
    if (non_causal_block) {
        swa_lo = block_start_pos;
        swa_hi = (block_len > 0u) ? (block_start_pos + static_cast<int32_t>(block_len) - 1) : (block_start_pos - 1);
    } else {
        const int32_t q_lo = q_pos - static_cast<int32_t>(kSlidingWindow - 1u);
        swa_lo = (min_swa_pos > 0) ? min_swa_pos : 0;
        if (q_lo > swa_lo) {
            swa_lo = q_lo;
        }
        swa_hi = q_pos;
    }

    for (int32_t p0 = swa_lo; p0 <= swa_hi; p0 += static_cast<int32_t>(kBK)) {
        const int32_t rem = swa_hi - p0 + 1;
        const uint32_t cnt = (rem < static_cast<int32_t>(kBK)) ? static_cast<uint32_t>(rem) : kBK;
        for (uint32_t ki = 0u; ki < cnt; ++ki) {
            const uint32_t slot = static_cast<uint32_t>(p0 + static_cast<int32_t>(ki)) % swa_ring_size;
            ds41_dequant_584_to_f32_64t(swa_ring_u8 + uint64_t(slot) * kKvRecordBytes, s_k[ki], tid);
        }
        __syncthreads();
        process_batch(cnt);
        __syncthreads();
    }

    // 3. Normalize + apply INVERSE RoPE at query position q_pos on last 64 dims -> BF16
    if (h_valid) {
        uint16_t* out_h = out_bf16 + (uint64_t(r) * local_heads + h) * kHeadDim;
        const float inv_l = __fdiv_rn(1.0f, l);
#pragma unroll
        for (uint32_t t = 0u; t < 7u; ++t) {
            out_h[t * 64u + lane] = ds41_f2bf(__fmul_rn(acc_nope[2u * t + 0u], inv_l));
            out_h[t * 64u + 32u + lane] = ds41_f2bf(__fmul_rn(acc_nope[2u * t + 1u], inv_l));
        }
        const float oe_raw = __fmul_rn(acc_re, inv_l);
        const float oo_raw = __fmul_rn(acc_ro, inv_l);
        const float theta = __fmul_rn(static_cast<float>(q_pos), __ldg(inv_freq_f32 + lane));
        const float c = cosf(theta);
        const float s = -sinf(theta); // inverse RoPE!
        out_h[kNopeDim + 2u * lane] = ds41_f2bf(__fadd_rn(__fmul_rn(oe_raw, c), -__fmul_rn(oo_raw, s)));
        out_h[kNopeDim + 2u * lane + 1u] = ds41_f2bf(__fadd_rn(__fmul_rn(oo_raw, c), __fmul_rn(oe_raw, s)));
    }
}

// ============================================================================
// Public Launchers
// ============================================================================

Status apply_rope_gptj(CudaStream& stream,
                       const BufferView& x_bf16,
                       const BufferView& inv_freq_f32,
                       const BufferView& positions_i32,
                       uint32_t rows,
                       uint32_t num_heads,
                       uint32_t head_dim,
                       bool inverse) {
    if (rows == 0u || num_heads == 0u) {
        return Status::Ok();
    }
    if (head_dim < kRopeDim || !x_bf16.valid() || !inv_freq_f32.valid() || !positions_i32.valid()) {
        return Status::Err(ErrorCode::InvalidArgument, "apply_rope_gptj: invalid argument");
    }
    if (x_bf16.size < uint64_t(rows) * num_heads * head_dim * sizeof(uint16_t) ||
        inv_freq_f32.size < 32u * sizeof(float) ||
        positions_i32.size < uint64_t(rows) * sizeof(int32_t)) {
        return Status::Err(ErrorCode::InvalidArgument, "apply_rope_gptj: buffer too small");
    }
    cudaStream_t s = static_cast<cudaStream_t>(stream.raw_stream());
    const uint32_t total_vecs = rows * num_heads;
    ds41_apply_rope_gptj<<<dim3(ceil_div(total_vecs, 8u)), dim3(32u, 8u), 0, s>>>(
        x_bf16.dev_ptr<uint16_t>(),
        inv_freq_f32.dev_ptr<float>(),
        positions_i32.dev_ptr<int32_t>(),
        rows,
        num_heads,
        head_dim,
        inverse);
    const cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? Status::Ok() : cuda_err(err, "apply_rope_gptj");
}

Status kv_rope_and_quantize_584(CudaStream& stream,
                                const BufferView& kv_bf16,
                                const BufferView& inv_freq_f32,
                                const BufferView& rope_positions_i32,
                                const BufferView& dst_indices_i32,
                                const BufferView& kv_pool_u8,
                                uint32_t rows) {
    if (rows == 0u) {
        return Status::Ok();
    }
    if (!kv_bf16.valid() || !inv_freq_f32.valid() || !rope_positions_i32.valid() ||
        !dst_indices_i32.valid() || !kv_pool_u8.valid()) {
        return Status::Err(ErrorCode::InvalidArgument, "kv_rope_and_quantize_584: invalid argument");
    }
    if (kv_bf16.size < uint64_t(rows) * kHeadDim * sizeof(uint16_t) ||
        inv_freq_f32.size < 32u * sizeof(float) ||
        rope_positions_i32.size < uint64_t(rows) * sizeof(int32_t) ||
        dst_indices_i32.size < uint64_t(rows) * sizeof(int32_t) ||
        kv_pool_u8.size < kKvRecordBytes) {
        return Status::Err(ErrorCode::InvalidArgument, "kv_rope_and_quantize_584: buffer too small");
    }
    cudaStream_t s = static_cast<cudaStream_t>(stream.raw_stream());
    ds41_kv_rope_and_quantize_584<<<dim3(rows), dim3(256u), 0, s>>>(
        kv_bf16.dev_ptr<uint16_t>(),
        inv_freq_f32.dev_ptr<float>(),
        rope_positions_i32.dev_ptr<int32_t>(),
        dst_indices_i32.dev_ptr<int32_t>(),
        kv_pool_u8.dev_ptr<uint8_t>());
    const cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? Status::Ok() : cuda_err(err, "kv_rope_and_quantize_584");
}

Status csa2_compress_and_store(CudaStream& stream,
                               const BufferView& kv_c_f32,
                               const BufferView& sc_c_f32,
                               const BufferView& carry_f32,
                               const BufferView& comp_norm_f32,
                               const BufferView& idx_wk_f16,
                               const BufferView& idx_knorm_f32,
                               const BufferView& inv_freq_f32,
                               const BufferView& positions_i32,
                               const BufferView& comp_kv_pool_u8,
                               const BufferView& ikeys_bf16,
                               uint32_t rows,
                               uint32_t compress_ratio) {
    if (rows == 0u) {
        return Status::Ok();
    }
    if ((compress_ratio != 1u && compress_ratio != 2u) ||
        !kv_c_f32.valid() || !comp_norm_f32.valid() || !idx_wk_f16.valid() ||
        !idx_knorm_f32.valid() || !inv_freq_f32.valid() || !positions_i32.valid() ||
        !comp_kv_pool_u8.valid() || !ikeys_bf16.valid()) {
        return Status::Err(ErrorCode::InvalidArgument, "csa2_compress_and_store: invalid argument");
    }
    if (compress_ratio == 2u && (!sc_c_f32.valid() || !carry_f32.valid())) {
        return Status::Err(ErrorCode::InvalidArgument, "csa2_compress_and_store: ratio=2 requires sc_c and carry");
    }
    if (kv_c_f32.size < uint64_t(rows) * kHeadDim * sizeof(float) ||
        comp_norm_f32.size < kHeadDim * sizeof(float) ||
        idx_wk_f16.size < uint64_t(kIndexHeadDim) * kHeadDim * sizeof(uint16_t) ||
        idx_knorm_f32.size < kIndexHeadDim * sizeof(float) ||
        inv_freq_f32.size < 32u * sizeof(float) ||
        positions_i32.size < uint64_t(rows) * sizeof(int32_t) ||
        comp_kv_pool_u8.size < kKvRecordBytes ||
        ikeys_bf16.size < kIndexHeadDim * sizeof(uint16_t)) {
        return Status::Err(ErrorCode::InvalidArgument, "csa2_compress_and_store: buffer too small");
    }
    if (compress_ratio == 2u &&
        (sc_c_f32.size < uint64_t(rows) * kHeadDim * sizeof(float) ||
         carry_f32.size < 2u * kHeadDim * sizeof(float))) {
        return Status::Err(ErrorCode::InvalidArgument, "csa2_compress_and_store: ratio=2 buffer too small");
    }

    cudaStream_t s = static_cast<cudaStream_t>(stream.raw_stream());
    ds41_csa2_compress_and_store<<<dim3(rows), dim3(256u), 0, s>>>(
        kv_c_f32.dev_ptr<float>(),
        sc_c_f32.valid() ? sc_c_f32.dev_ptr<float>() : nullptr,
        carry_f32.valid() ? carry_f32.dev_ptr<float>() : nullptr,
        comp_norm_f32.dev_ptr<float>(),
        idx_wk_f16.dev_ptr<uint16_t>(),
        idx_knorm_f32.dev_ptr<float>(),
        inv_freq_f32.dev_ptr<float>(),
        positions_i32.dev_ptr<int32_t>(),
        comp_kv_pool_u8.dev_ptr<uint8_t>(),
        ikeys_bf16.dev_ptr<uint16_t>(),
        compress_ratio);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return cuda_err(err, "csa2_compress_and_store");
    }

    // Note: updates carry_f32 to the final row (rows - 1) of this call. For speculative open-verify
    // with partial acceptance (0..a committed, a < rows - 1), the engine snapshots carry_f32 or
    // commits [kv_c[a] | sc_c[a]] into carry_f32 on commit_open(a + 1) to preserve G1 parity.
    if (compress_ratio == 2u) {
        const uint64_t last_off = uint64_t(rows - 1u) * kHeadDim;
        ds41_csa2_update_carry<<<dim3(1u), dim3(512u), 0, s>>>(
            kv_c_f32.dev_ptr<float>() + last_off,
            sc_c_f32.dev_ptr<float>() + last_off,
            carry_f32.dev_ptr<float>());
        err = cudaGetLastError();
        if (err != cudaSuccess) {
            return cuda_err(err, "csa2_compress_and_store(update_carry)");
        }
    }
    return Status::Ok();
}

Status csa2_lightning_indexer(CudaStream& stream,
                              const BufferView& q_idx_bf16,
                              const BufferView& w_idx_bf16,
                              const BufferView& ikeys_bf16,
                              const BufferView& positions_i32,
                              const BufferView& topk_pos_i32,
                              const BufferView& cand_blocks_i32,
                              const BufferView& scratch_f32,
                              uint32_t rows,
                              uint32_t compress_ratio,
                              bool writes_cands,
                              bool reads_cands) {
    if (rows == 0u) {
        return Status::Ok();
    }
    if ((compress_ratio != 1u && compress_ratio != 2u) ||
        !q_idx_bf16.valid() || !w_idx_bf16.valid() || !ikeys_bf16.valid() ||
        !positions_i32.valid() || !topk_pos_i32.valid()) {
        return Status::Err(ErrorCode::InvalidArgument, "csa2_lightning_indexer: invalid argument");
    }
    if ((writes_cands || reads_cands) && !cand_blocks_i32.valid()) {
        return Status::Err(ErrorCode::InvalidArgument, "csa2_lightning_indexer: cand_blocks_i32 required");
    }
    if (q_idx_bf16.size < uint64_t(rows) * kIndexNumHeads * kIndexHeadDim * sizeof(uint16_t) ||
        w_idx_bf16.size < uint64_t(rows) * kIndexNumHeads * sizeof(uint16_t) ||
        positions_i32.size < uint64_t(rows) * sizeof(int32_t) ||
        topk_pos_i32.size < uint64_t(rows) * kIndexTopK * sizeof(int32_t)) {
        return Status::Err(ErrorCode::InvalidArgument, "csa2_lightning_indexer: buffer too small");
    }
    if ((writes_cands || reads_cands) &&
        cand_blocks_i32.size < uint64_t(rows) * kCandTopKBlocks * sizeof(int32_t)) {
        return Status::Err(ErrorCode::InvalidArgument, "csa2_lightning_indexer: cand_blocks_i32 too small");
    }

    const uint64_t stride_u64 = scratch_f32.valid() ? (scratch_f32.size / (uint64_t(rows) * sizeof(float))) : 0u;
    const uint32_t scratch_stride = (stride_u64 > 0x7FFFFFFFu) ? 0x7FFFFFFFu : static_cast<uint32_t>(stride_u64);
    float* scratch_ptr = (scratch_stride > 0u) ? scratch_f32.dev_ptr<float>() : nullptr;
    const bool use_radix = !radix_topk_disabled();
    const bool use_idx_mma = (rows > 8u) && !idx_mma_disabled();

    cudaStream_t s = static_cast<cudaStream_t>(stream.raw_stream());
    cudaError_t err = cudaSuccess;

    if (reads_cands) {
        if (scratch_ptr != nullptr && scratch_stride >= kCandMaxPositions) {
            if (use_idx_mma) {
                ds41_idx_score_cands_mma<<<dim3(kIdxScoreBlocks, rows), dim3(128u), 0, s>>>(
                    q_idx_bf16.dev_ptr<uint16_t>(),
                    w_idx_bf16.dev_ptr<uint16_t>(),
                    ikeys_bf16.dev_ptr<uint16_t>(),
                    positions_i32.dev_ptr<int32_t>(),
                    cand_blocks_i32.dev_ptr<int32_t>(),
                    scratch_ptr,
                    scratch_stride,
                    compress_ratio);
            } else {
                ds41_idx_score_cands<<<dim3(kIdxScoreBlocks, rows), dim3(256u), 0, s>>>(
                    q_idx_bf16.dev_ptr<uint16_t>(),
                    w_idx_bf16.dev_ptr<uint16_t>(),
                    ikeys_bf16.dev_ptr<uint16_t>(),
                    positions_i32.dev_ptr<int32_t>(),
                    cand_blocks_i32.dev_ptr<int32_t>(),
                    scratch_ptr,
                    scratch_stride,
                    compress_ratio);
            }
            err = cudaGetLastError();
            if (err != cudaSuccess) {
                return cuda_err(err, "csa2_lightning_indexer(score_cands)");
            }
        }
        ds41_idx_select_cands<<<dim3(rows), dim3(512u), 0, s>>>(
            q_idx_bf16.dev_ptr<uint16_t>(),
            w_idx_bf16.dev_ptr<uint16_t>(),
            ikeys_bf16.dev_ptr<uint16_t>(),
            positions_i32.dev_ptr<int32_t>(),
            cand_blocks_i32.dev_ptr<int32_t>(),
            scratch_ptr,
            topk_pos_i32.dev_ptr<int32_t>(),
            scratch_stride,
            compress_ratio,
            use_radix);
        err = cudaGetLastError();
        return (err == cudaSuccess) ? Status::Ok() : cuda_err(err, "csa2_lightning_indexer(select_cands)");
    }

    if (scratch_ptr != nullptr && scratch_stride > kIndexTopK) {
        if (use_idx_mma) {
            ds41_idx_score_full_mma<<<dim3(kIdxScoreBlocks, rows), dim3(128u), 0, s>>>(
                q_idx_bf16.dev_ptr<uint16_t>(),
                w_idx_bf16.dev_ptr<uint16_t>(),
                ikeys_bf16.dev_ptr<uint16_t>(),
                positions_i32.dev_ptr<int32_t>(),
                scratch_ptr,
                scratch_stride,
                compress_ratio,
                writes_cands);
        } else {
            ds41_idx_score_full<<<dim3(kIdxScoreBlocks, rows), dim3(256u), 0, s>>>(
                q_idx_bf16.dev_ptr<uint16_t>(),
                w_idx_bf16.dev_ptr<uint16_t>(),
                ikeys_bf16.dev_ptr<uint16_t>(),
                positions_i32.dev_ptr<int32_t>(),
                scratch_ptr,
                scratch_stride,
                compress_ratio,
                writes_cands);
        }
        err = cudaGetLastError();
        if (err != cudaSuccess) {
            return cuda_err(err, "csa2_lightning_indexer(score_full)");
        }
    }
    ds41_idx_select_full<<<dim3(rows), dim3(512u), 0, s>>>(
        q_idx_bf16.dev_ptr<uint16_t>(),
        w_idx_bf16.dev_ptr<uint16_t>(),
        ikeys_bf16.dev_ptr<uint16_t>(),
        positions_i32.dev_ptr<int32_t>(),
        scratch_ptr,
        topk_pos_i32.dev_ptr<int32_t>(),
        writes_cands ? cand_blocks_i32.dev_ptr<int32_t>() : nullptr,
        scratch_stride,
        compress_ratio,
        writes_cands,
        use_radix);
    err = cudaGetLastError();
    return (err == cudaSuccess) ? Status::Ok() : cuda_err(err, "csa2_lightning_indexer(select_full)");
}

Status csa2_attention(CudaStream& stream,
                      const BufferView& q_bf16,
                      const BufferView& swa_ring_u8,
                      const BufferView& comp_kv_pool_u8,
                      const BufferView& topk_pos_i32,
                      const BufferView& attn_sink_f32,
                      const BufferView& inv_freq_f32,
                      const BufferView& positions_i32,
                      const BufferView& out_bf16,
                      uint32_t rows,
                      uint32_t local_heads,
                      uint32_t swa_ring_size,
                      int32_t min_swa_pos,
                      bool non_causal_block,
                      int32_t block_start_pos,
                      uint32_t block_len,
                      bool strict_exact) {
    if (rows == 0u || local_heads == 0u) {
        return Status::Ok();
    }
    if (swa_ring_size == 0u || !q_bf16.valid() || !swa_ring_u8.valid() ||
        !attn_sink_f32.valid() || !inv_freq_f32.valid() || !positions_i32.valid() || !out_bf16.valid()) {
        return Status::Err(ErrorCode::InvalidArgument, "csa2_attention: invalid argument");
    }
    if (!non_causal_block && (uint64_t(rows) + (kSlidingWindow - 1u) > uint64_t(swa_ring_size))) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "csa2_attention: rows + kSlidingWindow - 1 exceeds swa_ring_size (ring wraparound)");
    }
    if (q_bf16.size < uint64_t(rows) * local_heads * kHeadDim * sizeof(uint16_t) ||
        out_bf16.size < uint64_t(rows) * local_heads * kHeadDim * sizeof(uint16_t) ||
        swa_ring_u8.size < uint64_t(swa_ring_size) * kKvRecordBytes ||
        attn_sink_f32.size < uint64_t(local_heads) * sizeof(float) ||
        inv_freq_f32.size < 32u * sizeof(float) ||
        positions_i32.size < uint64_t(rows) * sizeof(int32_t)) {
        return Status::Err(ErrorCode::InvalidArgument, "csa2_attention: buffer too small");
    }
    const bool use_comp = comp_kv_pool_u8.valid() && topk_pos_i32.valid();
    if (use_comp && topk_pos_i32.size < uint64_t(rows) * kIndexTopK * sizeof(int32_t)) {
        return Status::Err(ErrorCode::InvalidArgument, "csa2_attention: topk_pos_i32 too small");
    }

    if (rows > 8u && !strict_exact) {
        return detail::launch_csa2_attention_prefill(stream,
                                                     q_bf16,
                                                     swa_ring_u8,
                                                     comp_kv_pool_u8,
                                                     topk_pos_i32,
                                                     attn_sink_f32,
                                                     inv_freq_f32,
                                                     positions_i32,
                                                     out_bf16,
                                                     rows,
                                                     local_heads,
                                                     swa_ring_size,
                                                     min_swa_pos,
                                                     non_causal_block,
                                                     block_start_pos,
                                                     block_len);
    }

    cudaStream_t s = static_cast<cudaStream_t>(stream.raw_stream());
    const dim3 grid(ceil_div(local_heads, 2u), rows);
    ds41_csa2_attention_exact<<<grid, dim3(64u), 0, s>>>(
        q_bf16.dev_ptr<uint16_t>(),
        swa_ring_u8.dev_ptr<uint8_t>(),
        use_comp ? comp_kv_pool_u8.dev_ptr<uint8_t>() : nullptr,
        use_comp ? topk_pos_i32.dev_ptr<int32_t>() : nullptr,
        attn_sink_f32.dev_ptr<float>(),
        inv_freq_f32.dev_ptr<float>(),
        positions_i32.dev_ptr<int32_t>(),
        out_bf16.dev_ptr<uint16_t>(),
        local_heads,
        swa_ring_size,
        min_swa_pos,
        non_causal_block,
        block_start_pos,
        block_len);
    const cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? Status::Ok() : cuda_err(err, "csa2_attention");
}

} // namespace stator::deepseek_v41::kernels
