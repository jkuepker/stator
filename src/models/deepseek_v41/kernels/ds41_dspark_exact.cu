// src/models/deepseek_v41/kernels/ds41_dspark_exact.cu — DeepSeek-V4.1-Flash-1214 IEEE-strict
// Vocab-sharded embedding lookup, deterministic local logit top-K, and DSpark sequential Markov + confidence head.
// Authoritative contract: docs/plans/2026-12-16-deepseek-v41-math-contracts.md §6.3 & §7.

#include "dsv41_kernels.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <string>

namespace stator::deepseek_v41::kernels {

namespace {

inline constexpr unsigned kFullMask = 0xffffffffu;
inline constexpr uint32_t kMaxMarkovRank = 512u;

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

__device__ __forceinline__ float ds41_sigmoid(float x) {
    return __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-x)));
}

__device__ __forceinline__ bool ds41_isnan(float f) {
    return (__float_as_uint(f) & 0x7FFFFFFFu) > 0x7F800000u;
}

__device__ __forceinline__ float ds41_warp_sum_f32(float v) {
    v = __fadd_rn(v, __shfl_xor_sync(kFullMask, v, 16));
    v = __fadd_rn(v, __shfl_xor_sync(kFullMask, v, 8));
    v = __fadd_rn(v, __shfl_xor_sync(kFullMask, v, 4));
    v = __fadd_rn(v, __shfl_xor_sync(kFullMask, v, 2));
    v = __fadd_rn(v, __shfl_xor_sync(kFullMask, v, 1));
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

// Ordered FP32 -> uint32 total order: NaN -> 0 (strictly below -inf), -0.0 == +0.0, +inf -> 0xFF800000.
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

// Unique deterministic sort key: (ordered_fp32(val) << 32) | (0x7FFFFFFF - local_id).
// Higher key wins: val desc, local_id asc (which equals global_id asc). Empty sentinel = 0ULL.
__device__ __forceinline__ uint64_t ds41_make_key(float val, uint32_t local_id) {
    return (uint64_t(ds41_ordered_fp32(val)) << 32) | uint64_t(0x7FFFFFFFu - local_id);
}

// Deterministic comparator for signed global token IDs: (val desc, id asc), NaN loses, negative id invalid.
__device__ __forceinline__ bool ds41_better_token(float va, int32_t ia, float vb, int32_t ib) {
    if (ia < 0) {
        return false;
    }
    if (ib < 0) {
        return true;
    }
    const bool na = ds41_isnan(va);
    const bool nb = ds41_isnan(vb);
    if (na != nb) {
        return !na;
    }
    if (na) {
        return ia < ib;
    }
    if (va != vb) {
        return va > vb;
    }
    return ia < ib;
}

// 256-thread bitonic sort on power-of-2 SMEM array `arr[M]` (M <= 256).
template <uint32_t M, bool Desc>
__device__ __forceinline__ void ds41_bitonic_sort_256t(uint64_t* arr, uint32_t tid) {
    for (uint32_t size = 2u; size <= M; size <<= 1) {
        for (uint32_t stride = size >> 1; stride > 0u; stride >>= 1) {
            if (tid < (M >> 1)) {
                const uint32_t blk = tid / stride;
                const uint32_t off = tid % stride;
                const uint32_t i = (blk * 2u * stride) + off;
                const uint32_t j = i + stride;
                const bool dir_desc = ((i & size) == 0u) ? Desc : !Desc;
                const uint64_t vi = arr[i];
                const uint64_t vj = arr[j];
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

} // namespace

// ============================================================================
// 1. Vocab-Sharded BF16 Embedding Lookup (§7)
//    Grid = (ceil(d_model / 256), rows), Block = (256).
// ============================================================================
__launch_bounds__(256)
__global__ void ds41_embed_lookup_sharded(const int32_t* __restrict__ token_ids,
                                          const uint16_t* __restrict__ embed_w,
                                          uint16_t* __restrict__ out,
                                          uint32_t d_model,
                                          int32_t vocab_lo,
                                          uint32_t vocab_count) {
    const uint32_t d = blockIdx.x * 256u + threadIdx.x;
    const uint32_t r = blockIdx.y;
    if (d >= d_model) {
        return;
    }
    const int64_t local = static_cast<int64_t>(token_ids[r]) - static_cast<int64_t>(vocab_lo);
    uint16_t val = 0u;
    if (local >= 0 && static_cast<uint64_t>(local) < static_cast<uint64_t>(vocab_count)) {
        val = __ldg(embed_w + static_cast<uint64_t>(local) * d_model + d);
    }
    out[uint64_t(r) * d_model + d] = val;
}

// ============================================================================
// 2. Local Top-K Logit Extraction (desc val, asc global_id)
// ============================================================================

// Fast path for k == 1 (greedy argmax per rank): Grid = (rows), Block = (512).
__launch_bounds__(512)
__global__ void ds41_logits_argmax_local(const float* __restrict__ logits,
                                         float* __restrict__ out_vals,
                                         int32_t* __restrict__ out_ids,
                                         uint32_t vocab_local,
                                         int32_t vocab_lo) {
    __shared__ uint64_t s_wk[16];
    const uint32_t r = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane = tid & 31u;

    const float* row = logits + uint64_t(r) * vocab_local;
    uint64_t best = 0ULL;
    for (uint32_t i = tid; i < vocab_local; i += 512u) {
        const uint64_t key = ds41_make_key(__ldg(row + i), i);
        if (key > best) {
            best = key;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint64_t other = __shfl_xor_sync(kFullMask, best, off);
        if (other > best) {
            best = other;
        }
    }
    if (lane == 0u) {
        s_wk[warp_id] = best;
    }
    __syncthreads();

    if (tid == 0u) {
        uint64_t gbest = s_wk[0];
        for (uint32_t w = 1u; w < 16u; ++w) {
            if (s_wk[w] > gbest) {
                gbest = s_wk[w];
            }
        }
        if (gbest == 0ULL) {
            out_vals[r] = __uint_as_float(0xFF800000u);
            out_ids[r] = -1;
        } else {
            const uint32_t lid = 0x7FFFFFFFu - static_cast<uint32_t>(gbest & 0xFFFFFFFFu);
            out_vals[r] = row[lid];
            out_ids[r] = vocab_lo + static_cast<int32_t>(lid);
        }
    }
}

// Fast threshold-filtered bitonic top-K for 1 < k <= 256 (M in {64, 128, 256}).
// Grid = (rows), Block = (256). Zero scratch required.
template <uint32_t M>
__launch_bounds__(256)
__global__ void ds41_logits_topk_local(const float* __restrict__ logits,
                                       float* __restrict__ out_vals,
                                       int32_t* __restrict__ out_ids,
                                       uint32_t vocab_local,
                                       int32_t vocab_lo,
                                       uint32_t k) {
    __shared__ uint64_t s_top[M];
    __shared__ uint64_t s_chunk[M];
    __shared__ uint64_t s_buf[256];
    __shared__ uint32_t s_warp_cnt[8];
    __shared__ uint32_t s_warp_base[8];

    const uint32_t r = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane = tid & 31u;

    const float* row = logits + uint64_t(r) * vocab_local;

    if (tid < M) {
        s_top[tid] = 0ULL;
    }
    __syncthreads();

    uint64_t threshold = 0ULL;
    for (uint32_t base = 0u; base < vocab_local; base += 256u) {
        const uint32_t idx = base + tid;
        const uint64_t key = (idx < vocab_local) ? ds41_make_key(__ldg(row + idx), idx) : 0ULL;
        const bool pass = (key > threshold);
        const int n_pass = __syncthreads_count(pass ? 1 : 0);
        if (n_pass == 0) {
            continue;
        }

        // Deterministic warp+block compaction of passing keys into s_buf[0..n_pass-1]
        const unsigned mask = __ballot_sync(kFullMask, pass);
        const uint32_t w_off = static_cast<uint32_t>(__popc(mask & ((1u << lane) - 1u)));
        if (lane == 0u) {
            s_warp_cnt[warp_id] = static_cast<uint32_t>(__popc(mask));
        }
        __syncthreads();
        if (tid == 0u) {
            uint32_t acc = 0u;
#pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                s_warp_base[w] = acc;
                acc += s_warp_cnt[w];
            }
        }
        __syncthreads();
        if (pass) {
            s_buf[s_warp_base[warp_id] + w_off] = key;
        }
        __syncthreads();

        // Merge compacted passing keys in batches of M into descending s_top[0..M-1]
        const uint32_t total_pass = static_cast<uint32_t>(n_pass);
        for (uint32_t off = 0u; off < total_pass; off += M) {
            if (tid < M) {
                s_chunk[tid] = (off + tid < total_pass) ? s_buf[off + tid] : 0ULL;
            }
            __syncthreads();
            ds41_bitonic_sort_256t<M, false>(s_chunk, tid);
            if (tid < M && s_chunk[tid] > s_top[tid]) {
                s_top[tid] = s_chunk[tid];
            }
            __syncthreads();
            ds41_bitonic_sort_256t<M, true>(s_top, tid);
        }
        threshold = s_top[M - 1u];
    }

    if (tid < k) {
        const uint64_t kw = s_top[tid];
        float* ov = out_vals + uint64_t(r) * k;
        int32_t* oi = out_ids + uint64_t(r) * k;
        if (kw == 0ULL) {
            ov[tid] = __uint_as_float(0xFF800000u);
            oi[tid] = -1;
        } else {
            const uint32_t lid = 0x7FFFFFFFu - static_cast<uint32_t>(kw & 0xFFFFFFFFu);
            ov[tid] = row[lid];
            oi[tid] = vocab_lo + static_cast<int32_t>(lid);
        }
    }
}

// General exact fallback for k > 256: iterative strict-ceiling argmax using unique uint64 keys.
__launch_bounds__(256)
__global__ void ds41_logits_topk_general(const float* __restrict__ logits,
                                         float* __restrict__ out_vals,
                                         int32_t* __restrict__ out_ids,
                                         uint32_t vocab_local,
                                         int32_t vocab_lo,
                                         uint32_t k) {
    __shared__ uint64_t s_wk[8];
    __shared__ uint64_t s_ceil;
    const uint32_t r = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane = tid & 31u;

    const float* row = logits + uint64_t(r) * vocab_local;
    float* ov = out_vals + uint64_t(r) * k;
    int32_t* oi = out_ids + uint64_t(r) * k;

    if (tid == 0u) {
        s_ceil = 0xFFFFFFFFFFFFFFFFULL;
    }
    __syncthreads();

    for (uint32_t slot = 0u; slot < k; ++slot) {
        const uint64_t ceil_k = s_ceil;
        uint64_t best = 0ULL;
        for (uint32_t i = tid; i < vocab_local; i += 256u) {
            const uint64_t key = ds41_make_key(__ldg(row + i), i);
            if (key < ceil_k && key > best) {
                best = key;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const uint64_t other = __shfl_xor_sync(kFullMask, best, off);
            if (other > best) {
                best = other;
            }
        }
        if (lane == 0u) {
            s_wk[warp_id] = best;
        }
        __syncthreads();

        if (tid == 0u) {
            uint64_t gbest = s_wk[0];
            for (uint32_t w = 1u; w < 8u; ++w) {
                if (s_wk[w] > gbest) {
                    gbest = s_wk[w];
                }
            }
            if (gbest == 0ULL) {
                ov[slot] = __uint_as_float(0xFF800000u);
                oi[slot] = -1;
                s_ceil = 0ULL;
            } else {
                const uint32_t lid = 0x7FFFFFFFu - static_cast<uint32_t>(gbest & 0xFFFFFFFFu);
                ov[slot] = row[lid];
                oi[slot] = vocab_lo + static_cast<int32_t>(lid);
                s_ceil = gbest;
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// 3. DSpark Sequential Markov + Confidence Head (§6.3, 1 tiny launch on device)
//    Grid = (1), Block = (256) (8 warps).
// ============================================================================
__launch_bounds__(256)
__global__ void ds41_dspark_markov_draft(const int32_t* __restrict__ cand_ids,
                                         const float* __restrict__ cand_logits,
                                         const uint16_t* __restrict__ hidden_bf16,
                                         const uint16_t* __restrict__ markov_w1,
                                         const uint16_t* __restrict__ markov_w2,
                                         const float* __restrict__ conf_w,
                                         int32_t* __restrict__ out_draft_ids,
                                         float* __restrict__ out_confs,
                                         int32_t anchor_token_id,
                                         uint32_t block_size,
                                         uint32_t num_cands,
                                         uint32_t d_model,
                                         uint32_t markov_rank) {
    __shared__ float s_me[kMaxMarkovRank];
    __shared__ float s_wv[8];
    __shared__ int32_t s_wi[8];
    __shared__ float s_red[8];
    __shared__ int32_t s_prev;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane = tid & 31u;

    if (tid == 0u) {
        s_prev = anchor_token_id;
    }
    __syncthreads();

    for (uint32_t i = 0u; i < block_size; ++i) {
        const int32_t prev = s_prev;

        // 1. Load me = markov_w1[prev] [markov_rank] into SMEM
        for (uint32_t m = tid; m < markov_rank; m += 256u) {
            s_me[m] = (prev >= 0) ? ds41_bf2f(__ldg(markov_w1 + uint64_t(prev) * markov_rank + m)) : 0.0f;
        }
        __syncthreads();

        // 2. Score all num_cands candidates in parallel across 8 warps and track best (z desc, id asc)
        const int32_t* ids_row = cand_ids + uint64_t(i) * num_cands;
        const float* base_row = cand_logits + uint64_t(i) * num_cands;

        float best_z = __uint_as_float(0xFF800000u);
        int32_t best_id = -1;

        for (uint32_t c = warp_id; c < num_cands; c += 8u) {
            const int32_t cid = ids_row[c];
            if (cid < 0) {
                continue;
            }
            const uint16_t* w2_row = markov_w2 + uint64_t(cid) * markov_rank;
            float dot = 0.0f;
            for (uint32_t m = lane; m < markov_rank; m += 32u) {
                dot = fmaf(ds41_bf2f(__ldg(w2_row + m)), s_me[m], dot);
            }
            const float bias_dot = ds41_warp_sum_f32(dot);
            if (lane == 0u) {
                const float z = __fadd_rn(base_row[c], bias_dot);
                if (ds41_better_token(z, cid, best_z, best_id)) {
                    best_z = z;
                    best_id = cid;
                }
            }
        }

        if (lane == 0u) {
            s_wv[warp_id] = best_z;
            s_wi[warp_id] = best_id;
        }
        __syncthreads();

        if (tid == 0u) {
            float gz = s_wv[0];
            int32_t gid = s_wi[0];
            for (uint32_t w = 1u; w < 8u; ++w) {
                if (ds41_better_token(s_wv[w], s_wi[w], gz, gid)) {
                    gz = s_wv[w];
                    gid = s_wi[w];
                }
            }
            out_draft_ids[i] = gid;
            s_prev = gid;
        }

        // 3. Confidence head: sigmoid(hidden[i] . conf_w[0..D-1] + me . conf_w[D..D+R-1])
        if (out_confs != nullptr && hidden_bf16 != nullptr && conf_w != nullptr) {
            const uint16_t* h_row = hidden_bf16 + uint64_t(i) * d_model;
            float acc = 0.0f;
            for (uint32_t d = tid; d < d_model; d += 256u) {
                acc = fmaf(ds41_bf2f(__ldg(h_row + d)), __ldg(conf_w + d), acc);
            }
            for (uint32_t m = tid; m < markov_rank; m += 256u) {
                acc = fmaf(s_me[m], __ldg(conf_w + d_model + m), acc);
            }
            const float logit_c = ds41_block_sum256_f32(acc, s_red, warp_id, lane);
            if (tid == 0u) {
                out_confs[i] = ds41_sigmoid(logit_c);
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// Public Launchers
// ============================================================================

Status embed_lookup_sharded(CudaStream& stream,
                            const BufferView& token_ids_i32,
                            const BufferView& embed_w_bf16,
                            const BufferView& out_bf16,
                            uint32_t rows,
                            uint32_t d_model,
                            int32_t vocab_lo,
                            uint32_t vocab_count) {
    if (rows == 0u || d_model == 0u) {
        return Status::Ok();
    }
    if (!token_ids_i32.valid() || !embed_w_bf16.valid() || !out_bf16.valid()) {
        return Status::Err(ErrorCode::InvalidArgument, "embed_lookup_sharded: invalid argument");
    }
    if (token_ids_i32.size < uint64_t(rows) * sizeof(int32_t) ||
        embed_w_bf16.size < uint64_t(vocab_count) * d_model * sizeof(uint16_t) ||
        out_bf16.size < uint64_t(rows) * d_model * sizeof(uint16_t)) {
        return Status::Err(ErrorCode::InvalidArgument, "embed_lookup_sharded: buffer too small");
    }
    cudaStream_t s = static_cast<cudaStream_t>(stream.raw_stream());
    ds41_embed_lookup_sharded<<<dim3(ceil_div(d_model, 256u), rows), dim3(256u), 0, s>>>(
        token_ids_i32.dev_ptr<int32_t>(),
        embed_w_bf16.dev_ptr<uint16_t>(),
        out_bf16.dev_ptr<uint16_t>(),
        d_model,
        vocab_lo,
        vocab_count);
    const cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? Status::Ok() : cuda_err(err, "embed_lookup_sharded");
}

Status logits_topk_local(CudaStream& stream,
                         const BufferView& logits_f32,
                         const BufferView& out_vals_f32,
                         const BufferView& out_ids_i32,
                         uint32_t rows,
                         uint32_t vocab_local,
                         int32_t vocab_lo,
                         uint32_t k) {
    if (rows == 0u || k == 0u) {
        return Status::Ok();
    }
    if (!logits_f32.valid() || !out_vals_f32.valid() || !out_ids_i32.valid()) {
        return Status::Err(ErrorCode::InvalidArgument, "logits_topk_local: invalid argument");
    }
    if (logits_f32.size < uint64_t(rows) * vocab_local * sizeof(float) ||
        out_vals_f32.size < uint64_t(rows) * k * sizeof(float) ||
        out_ids_i32.size < uint64_t(rows) * k * sizeof(int32_t)) {
        return Status::Err(ErrorCode::InvalidArgument, "logits_topk_local: buffer too small");
    }

    cudaStream_t s = static_cast<cudaStream_t>(stream.raw_stream());
    const float* lp = logits_f32.dev_ptr<float>();
    float* vp = out_vals_f32.dev_ptr<float>();
    int32_t* ip = out_ids_i32.dev_ptr<int32_t>();

    if (k == 1u) {
        ds41_logits_argmax_local<<<dim3(rows), dim3(512u), 0, s>>>(lp, vp, ip, vocab_local, vocab_lo);
    } else if (k <= 64u) {
        ds41_logits_topk_local<64u><<<dim3(rows), dim3(256u), 0, s>>>(lp, vp, ip, vocab_local, vocab_lo, k);
    } else if (k <= 128u) {
        ds41_logits_topk_local<128u><<<dim3(rows), dim3(256u), 0, s>>>(lp, vp, ip, vocab_local, vocab_lo, k);
    } else if (k <= 256u) {
        ds41_logits_topk_local<256u><<<dim3(rows), dim3(256u), 0, s>>>(lp, vp, ip, vocab_local, vocab_lo, k);
    } else {
        ds41_logits_topk_general<<<dim3(rows), dim3(256u), 0, s>>>(lp, vp, ip, vocab_local, vocab_lo, k);
    }
    const cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? Status::Ok() : cuda_err(err, "logits_topk_local");
}

Status dspark_markov_draft(CudaStream& stream,
                           const BufferView& cand_ids_i32,
                           const BufferView& cand_logits_f32,
                           const BufferView& hidden_bf16,
                           const BufferView& markov_w1_bf16,
                           const BufferView& markov_w2_bf16,
                           const BufferView& conf_w_f32,
                           const BufferView& out_draft_ids,
                           const BufferView& out_confs_f32,
                           int32_t anchor_token_id,
                           uint32_t block_size,
                           uint32_t num_cands) {
    if (block_size == 0u) {
        return Status::Ok();
    }
    if (num_cands == 0u || !cand_ids_i32.valid() || !cand_logits_f32.valid() ||
        !markov_w1_bf16.valid() || !markov_w2_bf16.valid() || !out_draft_ids.valid()) {
        return Status::Err(ErrorCode::InvalidArgument, "dspark_markov_draft: invalid argument");
    }
    if (cand_ids_i32.size < uint64_t(block_size) * num_cands * sizeof(int32_t) ||
        cand_logits_f32.size < uint64_t(block_size) * num_cands * sizeof(float) ||
        out_draft_ids.size < uint64_t(block_size) * sizeof(int32_t)) {
        return Status::Err(ErrorCode::InvalidArgument, "dspark_markov_draft: buffer too small");
    }

    uint32_t d_model = kHiddenSize;
    uint32_t markov_rank = kDsparkMarkovRank;
    const bool want_conf = out_confs_f32.valid() && hidden_bf16.valid() && conf_w_f32.valid();
    if (want_conf) {
        if (out_confs_f32.size < uint64_t(block_size) * sizeof(float)) {
            return Status::Err(ErrorCode::InvalidArgument, "dspark_markov_draft: out_confs_f32 too small");
        }
        if (conf_w_f32.size != uint64_t(kDsparkConfDim) * sizeof(float)) {
            if ((conf_w_f32.size % sizeof(float)) != 0u) {
                return Status::Err(ErrorCode::InvalidArgument, "dspark_markov_draft: invalid conf_w_f32 size");
            }
            const uint64_t conf_dim = conf_w_f32.size / sizeof(float);
            const uint64_t h_denom = uint64_t(block_size) * sizeof(uint16_t);
            if ((hidden_bf16.size % h_denom) != 0u) {
                return Status::Err(ErrorCode::InvalidArgument, "dspark_markov_draft: invalid hidden_bf16 size");
            }
            const uint64_t inf_d = hidden_bf16.size / h_denom;
            if (inf_d == 0u || conf_dim <= inf_d || (conf_dim - inf_d) > kMaxMarkovRank) {
                return Status::Err(ErrorCode::InvalidArgument, "dspark_markov_draft: cannot infer dims");
            }
            d_model = static_cast<uint32_t>(inf_d);
            markov_rank = static_cast<uint32_t>(conf_dim - inf_d);
        }
    }

    cudaStream_t s = static_cast<cudaStream_t>(stream.raw_stream());
    ds41_dspark_markov_draft<<<dim3(1u), dim3(256u), 0, s>>>(
        cand_ids_i32.dev_ptr<int32_t>(),
        cand_logits_f32.dev_ptr<float>(),
        want_conf ? hidden_bf16.dev_ptr<uint16_t>() : nullptr,
        markov_w1_bf16.dev_ptr<uint16_t>(),
        markov_w2_bf16.dev_ptr<uint16_t>(),
        want_conf ? conf_w_f32.dev_ptr<float>() : nullptr,
        out_draft_ids.dev_ptr<int32_t>(),
        want_conf ? out_confs_f32.dev_ptr<float>() : nullptr,
        anchor_token_id,
        block_size,
        num_cands,
        d_model,
        markov_rank);
    const cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? Status::Ok() : cuda_err(err, "dspark_markov_draft");
}

} // namespace stator::deepseek_v41::kernels
