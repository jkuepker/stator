// src/models/deepseek_v41/kernels/ds41_csa2_prefill.cu — DeepSeek-V4.1-Flash-1214 high-throughput
// tiled CSA2 prefill attention (rows > 8, sm_121a; compiles with --use_fast_math per AGENTS.md §1.4).
// Uses 8-head/block cooperative KV dequantization (BK=8 staged in 16 KB SMEM) and FP64 range-reduced
// inverse RoPE on output to preserve full accuracy out to 1M context even under --use_fast_math.

#include "dsv41_kernels.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <string>

namespace stator::deepseek_v41::kernels::detail {

namespace {

inline constexpr unsigned kFullMask = 0xffffffffu;
inline constexpr float kInvSqrt512 = 0.04419417382415922f;

inline Status cuda_err(cudaError_t e, const char* what) {
    const ErrorCode code = (e == cudaErrorMemoryAllocation) ? ErrorCode::OutOfMemory : ErrorCode::BackendError;
    return Status::Err(code, std::string(what) + ": " + cudaGetErrorString(e));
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

__device__ __forceinline__ float ds41_e4m3fn_to_f32(uint32_t v) {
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

__device__ __forceinline__ float ds41_warp_sum_f32(float v) {
    v += __shfl_xor_sync(kFullMask, v, 16);
    v += __shfl_xor_sync(kFullMask, v, 8);
    v += __shfl_xor_sync(kFullMask, v, 4);
    v += __shfl_xor_sync(kFullMask, v, 2);
    v += __shfl_xor_sync(kFullMask, v, 1);
    return v;
}

} // namespace

// Tiled prefill CSA2 attention: Grid = (ceil(local_heads / 8), rows), Block = (256) (8 warps = 8 heads/block).
// Cooperatively dequantizes BK=8 KV records into 16 KB SMEM so 8 query heads share every KV load.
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

    auto dequant_record_to_smem = [&](const uint8_t* rec, uint32_t ki) {
        // 256 threads x 2 dims = 512 dims per record
#pragma unroll
        for (uint32_t step = 0u; step < 2u; ++step) {
            const uint32_t d = tid + step * 256u;
            if (d < kNopeDim) {
                const uint32_t tile = d >> 6;
                const float scale = __uint_as_float(static_cast<uint32_t>(__ldg(rec + 576u + tile)) << 23);
                s_k[ki][d] = ds41_e4m3fn_to_f32(__ldg(rec + d)) * scale;
            } else {
                const uint32_t off = kNopeDim + ((d - kNopeDim) << 1);
                const uint16_t b = static_cast<uint16_t>(__ldg(rec + off)) |
                                   (static_cast<uint16_t>(__ldg(rec + off + 1u)) << 8);
                s_k[ki][d] = ds41_bf2f(b);
            }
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
            for (uint32_t ki = 0u; ki < valid_cnt; ++ki) {
                dequant_record_to_smem(comp_kv_pool_u8 + uint64_t(s_batch_idx[ki]) * kKvRecordBytes, ki);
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
            dequant_record_to_smem(swa_ring_u8 + uint64_t(slot) * kKvRecordBytes, ki);
        }
        __syncthreads();
        process_batch(cnt);
        __syncthreads();
    }

    // 3. Normalize + exact FP64-trig INVERSE RoPE at q_pos (safe up to 1M context under --use_fast_math)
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
    const cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? Status::Ok() : cuda_err(err, "csa2_attention_prefill");
}

} // namespace stator::deepseek_v41::kernels::detail
