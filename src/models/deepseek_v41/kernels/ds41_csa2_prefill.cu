// src/models/deepseek_v41/kernels/ds41_csa2_prefill.cu — DeepSeek-V4.1-Flash-1214 high-throughput
// Tensor Core MQA-32 CSA2 prefill attention (rows > 8, sm_121a; compiles with --use_fast_math per AGENTS.md §1.4).
// - Primary path (`ds41_csa2_attention_prefill_mma`): 1 CTA = 8 warps = 32 query heads sharing every KV record
//   load (4x less KV DRAM traffic), hardware `uint2` + `cvt.rn.f16x2.e4m3x2` dequantization into BF16 SMEM
//   (BK=16), `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` for both QK^T and PV (NO tcgen05/TMEM),
//   and exact FP64-trig inverse RoPE directly in registers (safe out to 1M context).
// - Wave 8 (default): the online softmax runs on 128 threads (4 per head) with no dynamically indexed local array,
//   same rounded operations in the same order. `STATOR_NO_DS41_W8_CSA2_SOFTMAX=1` selects the 32-thread loop.
// - Rollback path (`STATOR_NO_DS41_CSA2_MMA=1`): 8-head/block SIMT prefill with hardware E4M3FN decode.

#include "dsv41_kernels.hpp"
#include "dsv41_w8_plan.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

namespace stator::deepseek_v41::kernels::detail {

namespace {

inline constexpr unsigned kFullMask = 0xffffffffu;
inline constexpr float kInvSqrt512 = 0.04419417382415922f;

inline Status cuda_err(cudaError_t e, const char* what) {
    const ErrorCode code = (e == cudaErrorMemoryAllocation) ? ErrorCode::OutOfMemory : ErrorCode::BackendError;
    return Status::Err(code, std::string(what) + ": " + cudaGetErrorString(e));
}

inline bool csa2_mma_disabled() noexcept {
    const char* v = std::getenv("STATOR_NO_DS41_CSA2_MMA");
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

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 890
__device__ __forceinline__ float ds41_e4m3fn_to_f32_sw(uint32_t v) {
    const uint32_t s = (v >> 7) & 1u;
    const uint32_t e = (v >> 3) & 0xFu;
    const uint32_t m = v & 7u;
    float mag;
    if (e == 15u && m == 7u) {
        mag = __uint_as_float(0x7FC00000u);
    } else if (e == 0u) {
        mag = static_cast<float>(m) * 0.001953125f;
    } else {
        mag = __uint_as_float(((e + 120u) << 23) | (m << 20));
    }
    return (s != 0u) ? -mag : mag;
}
#endif

// Hardware PTX E4M3FN x 4 -> FP32 x 4 (sm_89+ / sm_121a; bit-exact across all 256 byte codes).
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

__device__ __forceinline__ float ds41_warp_sum_f32(float v) {
    v += __shfl_xor_sync(kFullMask, v, 16);
    v += __shfl_xor_sync(kFullMask, v, 8);
    v += __shfl_xor_sync(kFullMask, v, 4);
    v += __shfl_xor_sync(kFullMask, v, 2);
    v += __shfl_xor_sync(kFullMask, v, 1);
    return v;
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

// Dequantize one 584-byte KV record using 64 threads (`lt in 0..63`):
//   lt < 56:  each loads 1 uint2 (8 E4M3FN bytes) -> hardware cvt -> 8 BF16 -> 1 uint4 store into dst_bf16[512]
//   lt 56..63: each loads 2 uint2 (8 BF16 RoPE elems) -> 1 uint4 store into dst_bf16[448..511]
// 584 = 73 * 8 -> every record is 8-byte aligned (uint2-safe even for odd indices!).
__device__ __forceinline__ void ds41_dequant_584_to_bf16_64t(const uint8_t* __restrict__ rec,
                                                             uint16_t* __restrict__ dst_bf16,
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
        uint4 out4;
        out4.x = static_cast<uint32_t>(ds41_f2bf(f0[0] * scale)) |
                 (static_cast<uint32_t>(ds41_f2bf(f0[1] * scale)) << 16);
        out4.y = static_cast<uint32_t>(ds41_f2bf(f0[2] * scale)) |
                 (static_cast<uint32_t>(ds41_f2bf(f0[3] * scale)) << 16);
        out4.z = static_cast<uint32_t>(ds41_f2bf(f1[0] * scale)) |
                 (static_cast<uint32_t>(ds41_f2bf(f1[1] * scale)) << 16);
        out4.w = static_cast<uint32_t>(ds41_f2bf(f1[2] * scale)) |
                 (static_cast<uint32_t>(ds41_f2bf(f1[3] * scale)) << 16);
        *reinterpret_cast<uint4*>(dst_bf16 + lt * 8u) = out4;
    } else {
        const uint32_t r_seg = lt - 56u; // 0..7
        const uint2* src2 = reinterpret_cast<const uint2*>(rec + kNopeDim + r_seg * 16u);
        const uint2 a = __ldg(src2 + 0u);
        const uint2 b = __ldg(src2 + 1u);
        uint4 out4;
        out4.x = a.x;
        out4.y = a.y;
        out4.z = b.x;
        out4.w = b.y;
        *reinterpret_cast<uint4*>(dst_bf16 + kNopeDim + r_seg * 8u) = out4;
    }
}

} // namespace

// ============================================================================
// 1. Primary Prefill Kernel: Tensor Core MQA-32 CSA2 Attention (sm_121a)
//    Grid = (ceil(local_heads / 32), rows), Block = (256) (8 warps = 2 head-groups x 4 dim-slices).
//    Total SMEM = 26.3 KiB (sK[16][520] + sS[2][4][16][16] + sP[32][16] + scalars).
// ============================================================================
template <bool kW8Softmax>
__launch_bounds__(256, kW8Softmax ? 2 : 1)
__global__ void ds41_csa2_attention_prefill_mma(const uint16_t* __restrict__ q_bf16,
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
    constexpr uint32_t kBK = 16u;
    constexpr uint32_t kKStride = 520u; // 512 + 8 -> 1040 B/row (16B aligned + low bank conflict)
    static_assert(kBK == w8::kSoftmaxKeys, "Wave 8 softmax ownership assumes a 16-key batch");

    __shared__ __align__(16) uint16_t sK[kBK][kKStride];
    __shared__ float sS[2][4][16][16];
    __shared__ __align__(16) uint16_t sP[32][kBK];
    __shared__ float sM[32];
    __shared__ float sL[32];
    __shared__ float sAlpha[32];
    __shared__ int32_t s_batch_idx[kBK];
    __shared__ uint32_t s_cursor;

    const uint32_t r = blockIdx.y;
    const uint32_t h0 = blockIdx.x * 32u;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wg = warp_id >> 2;  // 0..1 (heads +0..15 / +16..31)
    const uint32_t wd = warp_id & 3u;  // 0..3 (dims 0..127 / 128..255 / 256..383 / 384..511)
    const uint32_t g = lane >> 2;      // 0..7
    const uint32_t t = lane & 3u;      // 0..3

    const int32_t q_pos = positions_i32[r];

    // Load Q[16, 128] for this warp ONCE into 32 registers (0 SMEM used for Q).
    const uint32_t hr0 = h0 + wg * 16u + g;
    const uint32_t hr1 = hr0 + 8u;
    const uint16_t* q_ptr0 = (hr0 < local_heads) ? (q_bf16 + (uint64_t(r) * local_heads + hr0) * kHeadDim) : nullptr;
    const uint16_t* q_ptr1 = (hr1 < local_heads) ? (q_bf16 + (uint64_t(r) * local_heads + hr1) * kHeadDim) : nullptr;

    uint32_t q_reg[8][4];
#pragma unroll
    for (uint32_t kk = 0u; kk < 8u; ++kk) {
        const uint32_t db = wd * 128u + kk * 16u;
        q_reg[kk][0] = q_ptr0 ? __ldg(reinterpret_cast<const uint32_t*>(q_ptr0 + db + 2u * t)) : 0u;
        q_reg[kk][1] = q_ptr1 ? __ldg(reinterpret_cast<const uint32_t*>(q_ptr1 + db + 2u * t)) : 0u;
        q_reg[kk][2] = q_ptr0 ? __ldg(reinterpret_cast<const uint32_t*>(q_ptr0 + db + 8u + 2u * t)) : 0u;
        q_reg[kk][3] = q_ptr1 ? __ldg(reinterpret_cast<const uint32_t*>(q_ptr1 + db + 8u + 2u * t)) : 0u;
    }

    float o_reg[16][4];
#pragma unroll
    for (uint32_t nt = 0u; nt < 16u; ++nt) {
        o_reg[nt][0] = 0.0f;
        o_reg[nt][1] = 0.0f;
        o_reg[nt][2] = 0.0f;
        o_reg[nt][3] = 0.0f;
    }

    // Initialize online softmax state with per-head attn_sink.
    if (tid < 32u) {
        const uint32_t h = h0 + tid;
        sM[tid] = (h < local_heads) ? attn_sink_f32[h] : 0.0f;
        sL[tid] = 1.0f;
    }
    __syncthreads();

    auto process_mma_batch = [&](uint32_t cnt) {
        // Stage 1: Q[16, 128] @ K[16, 128]^T -> partial scores in sS[wg][wd][16][16]
        float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (uint32_t kk = 0u; kk < 8u; ++kk) {
            const uint32_t db = wd * 128u + kk * 16u;
            const uint32_t b0_lo = *reinterpret_cast<const uint32_t*>(&sK[g][db + 2u * t]);
            const uint32_t b1_lo = *reinterpret_cast<const uint32_t*>(&sK[g][db + 8u + 2u * t]);
            const uint32_t b0_hi = *reinterpret_cast<const uint32_t*>(&sK[g + 8u][db + 2u * t]);
            const uint32_t b1_hi = *reinterpret_cast<const uint32_t*>(&sK[g + 8u][db + 8u + 2u * t]);
            ds41_mma_m16n8k16_bf16(s0, q_reg[kk][0], q_reg[kk][1], q_reg[kk][2], q_reg[kk][3], b0_lo, b1_lo);
            ds41_mma_m16n8k16_bf16(s1, q_reg[kk][0], q_reg[kk][1], q_reg[kk][2], q_reg[kk][3], b0_hi, b1_hi);
        }
        sS[wg][wd][g][2u * t] = s0[0];
        sS[wg][wd][g][2u * t + 1u] = s0[1];
        sS[wg][wd][g + 8u][2u * t] = s0[2];
        sS[wg][wd][g + 8u][2u * t + 1u] = s0[3];
        sS[wg][wd][g][8u + 2u * t] = s1[0];
        sS[wg][wd][g][8u + 2u * t + 1u] = s1[1];
        sS[wg][wd][g + 8u][8u + 2u * t] = s1[2];
        sS[wg][wd][g + 8u][8u + 2u * t + 1u] = s1[3];
        __syncthreads();

        // Stage 2: Online softmax across all 32 heads
        if constexpr (kW8Softmax) {
            // 4 lanes per head, 4 keys each. The row sum is chained lane to lane in key order, so every rounded add
            // happens in the same sequence as the single-thread loop.
            if (tid < w8::kSoftmaxThreads) {
                const uint32_t h = w8::softmax_head(tid);
                const uint32_t q = w8::softmax_quarter(tid);
                const uint32_t wgh = h >> 4;
                const uint32_t hl = h & 15u;
                float sc[w8::kSoftmaxKeysThread];
                float bmax = __uint_as_float(0xFF800000u);
#pragma unroll
                for (uint32_t i = 0u; i < w8::kSoftmaxKeysThread; ++i) {
                    const uint32_t ki = w8::softmax_key(tid, i);
                    const float tot = (sS[wgh][0][hl][ki] + sS[wgh][1][hl][ki]) +
                                      (sS[wgh][2][hl][ki] + sS[wgh][3][hl][ki]);
                    sc[i] = __fmul_rn(tot, kInvSqrt512);
                    if (ki < cnt) {
                        bmax = fmaxf(bmax, sc[i]);
                    }
                }
                bmax = fmaxf(bmax, __shfl_xor_sync(kFullMask, bmax, 1));
                bmax = fmaxf(bmax, __shfl_xor_sync(kFullMask, bmax, 2));
                const float m_old = sM[h];
                const float m_new = fmaxf(m_old, bmax);
                const float alpha = __expf(m_old - m_new);
                float l_new = __fmul_rn(sL[h], alpha);
                float p[w8::kSoftmaxKeysThread];
#pragma unroll
                for (uint32_t i = 0u; i < w8::kSoftmaxKeysThread; ++i) {
                    const uint32_t ki = w8::softmax_key(tid, i);
                    p[i] = (ki < cnt) ? __expf(sc[i] - m_new) : 0.0f;
                    sP[h][ki] = ds41_f2bf(p[i]);
                }
#pragma unroll
                for (uint32_t turn = 0u; turn < w8::kSoftmaxThreadsHead; ++turn) {
                    float cand = l_new;
                    if (q == turn) {
#pragma unroll
                        for (uint32_t i = 0u; i < w8::kSoftmaxKeysThread; ++i) {
                            cand = __fadd_rn(cand, p[i]);
                        }
                    }
                    l_new = __shfl_sync(kFullMask, cand, (lane & ~3u) | turn);
                }
                __syncwarp();  // all 4 lanes have read sM / sL before lane 0 of the group overwrites them
                if (q == 0u) {
                    sM[h] = m_new;
                    sL[h] = l_new;
                    sAlpha[h] = alpha;
                }
            }
        } else {
            if (tid < 32u) {
                const uint32_t wgh = tid >> 4;
                const uint32_t hl = tid & 15u;
                float sc[kBK];
                float bmax = __uint_as_float(0xFF800000u);
                for (uint32_t ki = 0u; ki < cnt; ++ki) {
                    const float tot = (sS[wgh][0][hl][ki] + sS[wgh][1][hl][ki]) +
                                      (sS[wgh][2][hl][ki] + sS[wgh][3][hl][ki]);
                    sc[ki] = tot * kInvSqrt512;
                    bmax = fmaxf(bmax, sc[ki]);
                }
                const float m_old = sM[tid];
                const float m_new = fmaxf(m_old, bmax);
                const float alpha = __expf(m_old - m_new);
                float l_new = sL[tid] * alpha;
                for (uint32_t ki = 0u; ki < cnt; ++ki) {
                    const float p = __expf(sc[ki] - m_new);
                    l_new += p;
                    sP[tid][ki] = ds41_f2bf(p);
                }
                for (uint32_t ki = cnt; ki < kBK; ++ki) {
                    sP[tid][ki] = 0u;
                }
                sM[tid] = m_new;
                sL[tid] = l_new;
                sAlpha[tid] = alpha;
            }
        }
        __syncthreads();

        // Stage 3: Rescale O + Tensor Core PV: O[16, 128] += P[16, 16] @ K[16, 128]
        const float a0 = sAlpha[wg * 16u + g];
        const float a1 = sAlpha[wg * 16u + g + 8u];
        const uint32_t p0 = *reinterpret_cast<const uint32_t*>(&sP[wg * 16u + g][2u * t]);
        const uint32_t p1 = *reinterpret_cast<const uint32_t*>(&sP[wg * 16u + g + 8u][2u * t]);
        const uint32_t p2 = *reinterpret_cast<const uint32_t*>(&sP[wg * 16u + g][8u + 2u * t]);
        const uint32_t p3 = *reinterpret_cast<const uint32_t*>(&sP[wg * 16u + g + 8u][8u + 2u * t]);

#pragma unroll
        for (uint32_t nt = 0u; nt < 16u; ++nt) {
            o_reg[nt][0] *= a0;
            o_reg[nt][1] *= a0;
            o_reg[nt][2] *= a1;
            o_reg[nt][3] *= a1;
            const uint32_t d = wd * 128u + nt * 8u + g;
            const uint32_t b0 = static_cast<uint32_t>(sK[2u * t][d]) |
                                (static_cast<uint32_t>(sK[2u * t + 1u][d]) << 16);
            const uint32_t b1 = static_cast<uint32_t>(sK[8u + 2u * t][d]) |
                                (static_cast<uint32_t>(sK[8u + 2u * t + 1u][d]) << 16);
            ds41_mma_m16n8k16_bf16(o_reg[nt], p0, p1, p2, p3, b0, b1);
        }
        __syncthreads();
    };

    const uint32_t rec_lane = tid >> 6; // 0..3 (4 records dequantized in parallel)
    const uint32_t lt = tid & 63u;      // 0..63

    // 1. Selected compressed KV rows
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
            for (uint32_t base_k = 0u; base_k < kBK; base_k += 4u) {
                const uint32_t ki = base_k + rec_lane;
                if (ki < valid_cnt) {
                    ds41_dequant_584_to_bf16_64t(
                        comp_kv_pool_u8 + uint64_t(s_batch_idx[ki]) * kKvRecordBytes, sK[ki], lt);
                } else {
                    *reinterpret_cast<uint4*>(sK[ki] + lt * 8u) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();
            process_mma_batch(valid_cnt);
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
        for (uint32_t base_k = 0u; base_k < kBK; base_k += 4u) {
            const uint32_t ki = base_k + rec_lane;
            if (ki < cnt) {
                const uint32_t slot = static_cast<uint32_t>(p0 + static_cast<int32_t>(ki)) % swa_ring_size;
                ds41_dequant_584_to_bf16_64t(swa_ring_u8 + uint64_t(slot) * kKvRecordBytes, sK[ki], lt);
            } else {
                *reinterpret_cast<uint4*>(sK[ki] + lt * 8u) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();
        process_mma_batch(cnt);
    }

    // 3. Normalize + exact FP64-trig INVERSE RoPE directly on registers -> BF16
    const float inv_l0 = 1.0f / sL[wg * 16u + g];
    const float inv_l1 = 1.0f / sL[wg * 16u + g + 8u];
    uint16_t* out0 = (hr0 < local_heads) ? (out_bf16 + (uint64_t(r) * local_heads + hr0) * kHeadDim) : nullptr;
    uint16_t* out1 = (hr1 < local_heads) ? (out_bf16 + (uint64_t(r) * local_heads + hr1) * kHeadDim) : nullptr;

#pragma unroll
    for (uint32_t nt = 0u; nt < 16u; ++nt) {
        const uint32_t d0 = wd * 128u + nt * 8u + 2u * t;
        float v00 = o_reg[nt][0] * inv_l0;
        float v01 = o_reg[nt][1] * inv_l0;
        float v10 = o_reg[nt][2] * inv_l1;
        float v11 = o_reg[nt][3] * inv_l1;
        if (wd == 3u && nt >= 8u) {
            // Exact GPT-J interleaved pair (d0, d0+1) in [448..512)
            const uint32_t pair = (nt - 8u) * 4u + t;
            const double th = static_cast<double>(static_cast<float>(q_pos) * __ldg(inv_freq_f32 + pair));
            const float c = static_cast<float>(cos(th));
            const float s = static_cast<float>(-sin(th));
            const float r00 = v00 * c - v01 * s;
            const float r01 = v01 * c + v00 * s;
            const float r10 = v10 * c - v11 * s;
            const float r11 = v11 * c + v10 * s;
            v00 = r00;
            v01 = r01;
            v10 = r10;
            v11 = r11;
        }
        if (out0 != nullptr) {
            out0[d0] = ds41_f2bf(v00);
            out0[d0 + 1u] = ds41_f2bf(v01);
        }
        if (out1 != nullptr) {
            out1[d0] = ds41_f2bf(v10);
            out1[d0 + 1u] = ds41_f2bf(v11);
        }
    }
}

// ============================================================================
// 2. Fallback SIMT Prefill Kernel (`STATOR_NO_DS41_CSA2_MMA=1`)
//    Upgraded with vectorized uint2 + hardware cvt.rn.f16x2.e4m3x2 decode.
// ============================================================================
__launch_bounds__(256)
__global__ void ds41_csa2_attention_prefill(const uint16_t* __restrict__ q_bf16,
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
    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t h = blockIdx.x * 8u + warp_id;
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
                const float score = ds41_warp_sum_f32(dot) * kInvSqrt512;
                if (score > m) {
                    const float alpha = __expf(m - score);
                    l = l * alpha + 1.0f;
#pragma unroll
                    for (uint32_t t = 0u; t < 7u; ++t) {
                        acc_nope[2u * t + 0u] = fmaf(acc_nope[2u * t + 0u], alpha, k_row[t * 64u + lane]);
                        acc_nope[2u * t + 1u] = fmaf(acc_nope[2u * t + 1u], alpha, k_row[t * 64u + 32u + lane]);
                    }
                    acc_re = fmaf(acc_re, alpha, k_row[kNopeDim + 2u * lane]);
                    acc_ro = fmaf(acc_ro, alpha, k_row[kNopeDim + 2u * lane + 1u]);
                    m = score;
                } else {
                    const float p = __expf(score - m);
                    l += p;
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

    const uint32_t rec_lane = tid >> 6; // 0..3
    const uint32_t lt = tid & 63u;      // 0..63
    auto dequant_record_f32_64t = [&](const uint8_t* rec, uint32_t ki) {
        if (lt < 56u) {
            const uint2 sc2 = __ldg(reinterpret_cast<const uint2*>(rec + 576u));
            const uint32_t tile = lt >> 3;
            const uint32_t s_byte = (tile < 4u) ? ((sc2.x >> (tile * 8u)) & 0xFFu)
                                                : ((sc2.y >> ((tile - 4u) * 8u)) & 0xFFu);
            const float scale = __uint_as_float(s_byte << 23);
            const uint2 q2 = __ldg(reinterpret_cast<const uint2*>(rec + lt * 8u));
            float f0[4];
            float f1[4];
            ds41_e4m3x4_to_f32x4(q2.x, f0);
            ds41_e4m3x4_to_f32x4(q2.y, f1);
            float* dst = s_k[ki] + lt * 8u;
            dst[0] = f0[0] * scale;
            dst[1] = f0[1] * scale;
            dst[2] = f0[2] * scale;
            dst[3] = f0[3] * scale;
            dst[4] = f1[0] * scale;
            dst[5] = f1[1] * scale;
            dst[6] = f1[2] * scale;
            dst[7] = f1[3] * scale;
        } else {
            const uint32_t r_seg = lt - 56u;
            const uint2* src2 = reinterpret_cast<const uint2*>(rec + kNopeDim + r_seg * 16u);
            const uint2 a = __ldg(src2 + 0u);
            const uint2 b = __ldg(src2 + 1u);
            float* dst = s_k[ki] + kNopeDim + r_seg * 8u;
            dst[0] = __uint_as_float(a.x << 16);
            dst[1] = __uint_as_float(a.x & 0xFFFF0000u);
            dst[2] = __uint_as_float(a.y << 16);
            dst[3] = __uint_as_float(a.y & 0xFFFF0000u);
            dst[4] = __uint_as_float(b.x << 16);
            dst[5] = __uint_as_float(b.x & 0xFFFF0000u);
            dst[6] = __uint_as_float(b.y << 16);
            dst[7] = __uint_as_float(b.y & 0xFFFF0000u);
        }
    };

    // 1. Selected compressed KV rows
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
            for (uint32_t base_k = 0u; base_k < valid_cnt; base_k += 4u) {
                const uint32_t ki = base_k + rec_lane;
                if (ki < valid_cnt) {
                    dequant_record_f32_64t(comp_kv_pool_u8 + uint64_t(s_batch_idx[ki]) * kKvRecordBytes, ki);
                }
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
        for (uint32_t base_k = 0u; base_k < cnt; base_k += 4u) {
            const uint32_t ki = base_k + rec_lane;
            if (ki < cnt) {
                const uint32_t slot = static_cast<uint32_t>(p0 + static_cast<int32_t>(ki)) % swa_ring_size;
                dequant_record_f32_64t(swa_ring_u8 + uint64_t(slot) * kKvRecordBytes, ki);
            }
        }
        __syncthreads();
        process_batch(cnt);
        __syncthreads();
    }

    // 3. Normalize + exact FP64-trig INVERSE RoPE at q_pos
    if (h_valid) {
        uint16_t* out_h = out_bf16 + (uint64_t(r) * local_heads + h) * kHeadDim;
        const float inv_l = 1.0f / l;
#pragma unroll
        for (uint32_t t = 0u; t < 7u; ++t) {
            out_h[t * 64u + lane] = ds41_f2bf(acc_nope[2u * t + 0u] * inv_l);
            out_h[t * 64u + 32u + lane] = ds41_f2bf(acc_nope[2u * t + 1u] * inv_l);
        }
        const float oe_raw = acc_re * inv_l;
        const float oo_raw = acc_ro * inv_l;
        const double theta = static_cast<double>(static_cast<float>(q_pos) * __ldg(inv_freq_f32 + lane));
        const float c = static_cast<float>(cos(theta));
        const float s = static_cast<float>(-sin(theta));
        out_h[kNopeDim + 2u * lane] = ds41_f2bf(oe_raw * c - oo_raw * s);
        out_h[kNopeDim + 2u * lane + 1u] = ds41_f2bf(oo_raw * c + oe_raw * s);
    }
}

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
                                     uint32_t block_len) {
    if (!non_causal_block && (uint64_t(rows) + (kSlidingWindow - 1u) > uint64_t(swa_ring_size))) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "csa2_attention_prefill: rows + kSlidingWindow - 1 exceeds swa_ring_size");
    }
    const bool use_comp = comp_kv_pool_u8.valid() && topk_pos_i32.valid();
    cudaStream_t s = static_cast<cudaStream_t>(stream.raw_stream());

    if (!csa2_mma_disabled()) {
        const dim3 grid(ceil_div(local_heads, 32u), rows);
        const auto mma_kernel = w8::env_disables("STATOR_NO_DS41_W8_CSA2_SOFTMAX")
                                    ? ds41_csa2_attention_prefill_mma<false>
                                    : ds41_csa2_attention_prefill_mma<true>;
        mma_kernel<<<grid, dim3(256u), 0, s>>>(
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
    } else {
        const dim3 grid(ceil_div(local_heads, 8u), rows);
        ds41_csa2_attention_prefill<<<grid, dim3(256u), 0, s>>>(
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
    }
    const cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? Status::Ok() : cuda_err(err, "csa2_attention_prefill");
}

} // namespace stator::deepseek_v41::kernels::detail
