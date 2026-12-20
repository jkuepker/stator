// src/models/muse_glimmer/kernels/mg_dflash_exact.cu — Muse-Glimmer DFlash-2 drafter kernels, IEEE-strict (sm_121a).
//
// Compiled WITHOUT fast math (CMake filename rule: --ftz=false --prec-div=true --prec-sqrt=true). Every rounding step is
// spelled with an explicit round-to-nearest intrinsic (__fmul_rn / __fadd_rn / __fsub_rn / __fdiv_rn / __fsqrt_rn /
// __fmaf_rn: never contracted or re-associated by nvcc); libdevice expf / tanhf only (never __expf / __tanhf); RoPE
// sin / cos via the register-only mg_sincosf_bits_exact. No tcgen05 / TMEM. No local arrays: every per-thread array is
// indexed only by compile-time-unrolled indices => mg_df_kernel_attrs_for_test expects localSizeBytes == 0.
// Contracts: mg_dflash_kernels.hpp.

#include "mg_dflash_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>

namespace stator::muse_glimmer::kernels {

// Kernel list of mg_dflash_mma.cu for the resource audit (defined there; not part of the public header).
namespace detail {
uint32_t mg_dfm_kernel_fns(const void** out, uint32_t cap) noexcept;
} // namespace detail

namespace {

// =====================================================================================================================
// Host helpers
// =====================================================================================================================
Status bad(const char* fn, const char* what) {
    return Status::Err(ErrorCode::InvalidArgument, std::string(fn) + ": " + what);
}
Status unsupported(const char* fn, const char* what) {
    return Status::Err(ErrorCode::Unsupported, std::string(fn) + ": " + what);
}
Status launch_status(const char* fn) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return Status::Ok();
    return Status::Err(ErrorCode::BackendError, std::string(fn) + ": " + cudaGetErrorString(e));
}
bool aligned(const void* p, uintptr_t a) noexcept { return (reinterpret_cast<uintptr_t>(p) & (a - 1u)) == 0u; }
uint32_t grid_1d(uint64_t n, uint32_t threads) noexcept {
    const uint64_t g = (n + threads - 1u) / threads;
    return static_cast<uint32_t>(g > 65535ull * 16ull ? 65535ull * 16ull : (g == 0u ? 1u : g));
}
// Byte ranges [a, a + an) and [b, b + bn) overlap.
bool overlap(const void* a, uint64_t an, const void* b, uint64_t bn) noexcept {
    const uintptr_t x = reinterpret_cast<uintptr_t>(a), y = reinterpret_cast<uintptr_t>(b);
    return an > 0u && bn > 0u && x < y + bn && y < x + an;
}

// =====================================================================================================================
// Device helpers
// =====================================================================================================================
constexpr uint32_t kFull = 0xFFFFFFFFu;

__device__ __forceinline__ float bf2f(uint32_t b) { return __uint_as_float((b & 0xFFFFu) << 16); }

// IEEE RNE float -> BF16 (NaN kept NaN and quietened).
__device__ __forceinline__ uint16_t f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16) | 0x40u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

__device__ __forceinline__ float neg_inf() { return __uint_as_float(0xFF800000u); }
__device__ __forceinline__ float sanitize(float v) { return v != v ? neg_inf() : v; }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = __fadd_rn(v, __shfl_xor_sync(kFull, v, off));
    return v;
}

// (value, id) candidate order with "absent" (id < 0) below everything.
__device__ __forceinline__ bool cand_better(float va, int32_t ia, float vb, int32_t ib) {
    if (ia < 0) return false;
    if (ib < 0) return true;
    return mg_df_better(va, ia, vb, ib);
}

// Block (256 threads) best candidate under cand_better; every thread receives the same (bv, bi). The max of a set under
// a strict total order is unique => independent of the reduction tree. `sv` / `si` are [8] shared arrays.
__device__ __forceinline__ void block_best256(float* bv, int32_t* bi, float* sv, int32_t* si) {
    float   v = *bv;
    int32_t i = *bi;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float   ov = __shfl_xor_sync(kFull, v, off);
        const int32_t oi = __shfl_xor_sync(kFull, i, off);
        if (cand_better(ov, oi, v, i)) {
            v = ov;
            i = oi;
        }
    }
    __syncthreads();  // the previous call's readers are done with sv / si
    if ((threadIdx.x & 31u) == 0u) {
        sv[threadIdx.x >> 5] = v;
        si[threadIdx.x >> 5] = i;
    }
    __syncthreads();
    v = sv[0];
    i = si[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) {
        if (cand_better(sv[w], si[w], v, i)) {
            v = sv[w];
            i = si[w];
        }
    }
    *bv = v;
    *bi = i;
}

// =====================================================================================================================
// 1. Tap capture
// =====================================================================================================================
__global__ void mg_df_capture_tap_kernel(const uint4* __restrict__ h, uint4* __restrict__ taps, uint64_t n_vec,
                                         uint32_t hv, uint32_t tap, uint32_t num_taps) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n_vec; i += uint64_t(gridDim.x) * blockDim.x) {
        const uint64_t r = i / hv, c = i - r * hv;
        taps[(r * num_taps + tap) * hv + c] = h[i];
    }
}

// =====================================================================================================================
// 2. Grouped dynamic conv (+ fused residual)
// =====================================================================================================================
// x element i as the BF16 value the TP = 1 path would hold (F32 inputs are rounded to BF16 first).
__device__ __forceinline__ float conv_x(const void* x, int x_f32, uint64_t i) {
    return x_f32 != 0 ? bf2f(f2bf(static_cast<const float*>(x)[i])) : bf2f(static_cast<const uint16_t*>(x)[i]);
}

__global__ void mg_df_dyn_conv_kernel(const void* __restrict__ x, int x_f32, const uint16_t* __restrict__ kp,
                                      const uint16_t* __restrict__ base, uint16_t* out, uint16_t* res, uint32_t rows,
                                      uint32_t H, uint32_t conv_k, uint32_t G, uint32_t conv_g, uint32_t side) {
    const uint64_t n = uint64_t(rows) * H;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += uint64_t(gridDim.x) * blockDim.x) {
        const uint32_t t   = static_cast<uint32_t>(i / H);
        const uint32_t c   = static_cast<uint32_t>(i - uint64_t(t) * H);
        const uint32_t g   = c / conv_g;
        const uint16_t* kr = kp + uint64_t(t) * (2u * conv_k * G);
        const float    w0  = __fadd_rn(bf2f(base[uint64_t(side * conv_k) * H + c]), bf2f(kr[(side * conv_k) * G + g]));
        float          y   = __fmul_rn(w0, conv_x(x, x_f32, i));
        if (conv_k == 2u && t > 0u) {
            const float w1 = __fadd_rn(bf2f(base[uint64_t(side * conv_k + 1u) * H + c]),
                                       bf2f(kr[(side * conv_k + 1u) * G + g]));
            y = __fadd_rn(y, __fmul_rn(w1, conv_x(x, x_f32, i - H)));
        }
        if (res != nullptr) {
            res[i] = f2bf(__fadd_rn(bf2f(res[i]), bf2f(f2bf(y))));
        } else {
            out[i] = f2bf(y);
        }
    }
}

// =====================================================================================================================
// 3. q / k RMSNorm (weighted) + NeoX RoPE + KV ring write. Grid (rows - first_row, q_heads + kv_heads), 128 threads.
// =====================================================================================================================
__global__ void mg_df_qk_rope_ring_kernel(const uint16_t* __restrict__ q_in, const uint16_t* __restrict__ k_in,
                                          const uint16_t* __restrict__ v_in, const uint16_t* __restrict__ qw,
                                          const uint16_t* __restrict__ kw, const float* __restrict__ inv_freq,
                                          uint16_t* __restrict__ q_out, uint16_t* __restrict__ k_ring,
                                          uint16_t* __restrict__ v_ring, uint32_t q_heads, uint32_t kv_heads,
                                          uint32_t ring_cap, float eps, const MgDfStepParamsDev* dp, int32_t pos0,
                                          uint32_t first_row) {
    __shared__ float xs[kMgDfHeadDim];
    __shared__ float red[4];
    const uint32_t r    = blockIdx.x + first_row;
    const uint32_t hd   = blockIdx.y;
    const uint32_t d    = threadIdx.x;
    const bool     isq  = hd < q_heads;
    const int64_t  base = dp != nullptr ? int64_t(dp->anchor_pos) : int64_t(pos0);
    const int64_t  posl = base + int64_t(r);
    const uint32_t pos  = posl > 0 ? static_cast<uint32_t>(posl) : 0u;
    const uint32_t kvh  = isq ? 0u : hd - q_heads;
    const uint16_t* src = isq ? q_in + (uint64_t(r) * q_heads + hd) * kMgDfHeadDim
                              : k_in + (uint64_t(r) * kv_heads + kvh) * kMgDfHeadDim;
    const float x = bf2f(src[d]);
    float       ss = warp_sum(__fmul_rn(x, x));
    if ((d & 31u) == 0u) red[d >> 5] = ss;
    __syncthreads();
    ss = __fadd_rn(__fadd_rn(__fadd_rn(red[0], red[1]), red[2]), red[3]);
    const float inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(ss, float(kMgDfHeadDim)), eps)));
    const float wv  = bf2f(isq ? qw[d] : kw[d]);
    const float xn  = __fmul_rn(__fmul_rn(x, inv), wv);
    xs[d]           = xn;
    __syncthreads();
    const uint32_t i   = d & 63u;
    const float    ang = __fmul_rn(float(pos), inv_freq[i]);
    float          sn = 0.0f, cs = 0.0f;
    mg_sincosf_bits_exact(ang, __float_as_uint(ang), &sn, &cs);
    const float y = d < 64u ? __fsub_rn(__fmul_rn(xn, cs), __fmul_rn(xs[d + 64u], sn))
                            : __fadd_rn(__fmul_rn(xn, cs), __fmul_rn(xs[d - 64u], sn));
    if (isq) {
        q_out[(uint64_t(r) * q_heads + hd) * kMgDfHeadDim + d] = f2bf(y);
    } else {
        const uint64_t slot = pos % ring_cap;
        const uint64_t o    = (slot * kv_heads + kvh) * kMgDfHeadDim + d;
        k_ring[o]           = f2bf(y);
        v_ring[o]           = v_in[(uint64_t(r) * kv_heads + kvh) * kMgDfHeadDim + d];
    }
}

// =====================================================================================================================
// 4. Block attention: partial (grid q_heads x kMgDfAttnSplits, 4 warps x 4 rows) + combine (grid q_heads x rows)
// =====================================================================================================================
constexpr uint32_t kAttnThreads    = 128;
constexpr uint32_t kAttnRowsPerWarp = 4;
static_assert(kAttnThreads / 32u * kAttnRowsPerWarp == kMgDfMaxBlock, "4 warps x 4 rows cover the block");
constexpr uint32_t kAttnRec = 2u + kMgDfHeadDim;

__device__ __forceinline__ void unpack4(uint2 u, float* f) {
    f[0] = bf2f(u.x);
    f[1] = bf2f(u.x >> 16);
    f[2] = bf2f(u.y);
    f[3] = bf2f(u.y >> 16);
}

__global__ void mg_df_block_attn_kernel(const uint16_t* __restrict__ q, const uint16_t* __restrict__ kr,
                                        const uint16_t* __restrict__ vr, float* __restrict__ part, uint32_t rows,
                                        uint32_t q_heads, uint32_t kv_heads, uint32_t ring_cap, uint32_t window,
                                        int causal, const MgDfStepParamsDev* dp, int32_t pos0_h, float scale) {
    const uint32_t h     = blockIdx.x;
    const uint32_t split = blockIdx.y;
    const uint32_t warp  = threadIdx.x >> 5;
    const uint32_t lane  = threadIdx.x & 31u;
    const int32_t  p0i   = dp != nullptr ? dp->anchor_pos : pos0_h;
    const uint32_t pos0  = p0i > 0 ? static_cast<uint32_t>(p0i) : 0u;
    const uint32_t lo    = mg_df_ctx_lo(pos0, window);
    const uint32_t end   = pos0 + rows;
    const uint32_t len   = mg_df_attn_split_len(end - lo);
    const uint64_t k0w   = uint64_t(lo) + uint64_t(split) * len;
    const uint32_t k0    = k0w < end ? static_cast<uint32_t>(k0w) : end;
    const uint32_t k1    = uint64_t(k0) + len < end ? k0 + len : end;
    const uint32_t kvh   = h / (q_heads / kv_heads);
    const uint64_t kvd   = uint64_t(kv_heads) * kMgDfHeadDim;
    const bool     is_c  = causal != 0;

    float qv[kAttnRowsPerWarp][4], acc[kAttnRowsPerWarp][4], m[kAttnRowsPerWarp], l[kAttnRowsPerWarp];
#pragma unroll
    for (uint32_t j = 0; j < kAttnRowsPerWarp; ++j) {
        const uint32_t r = warp * kAttnRowsPerWarp + j;
        m[j]             = neg_inf();
        l[j]             = 0.0f;
#pragma unroll
        for (uint32_t e = 0; e < 4u; ++e) {
            acc[j][e] = 0.0f;
            qv[j][e]  = 0.0f;
        }
        if (r < rows) {
            const uint2 qq = *reinterpret_cast<const uint2*>(q + (uint64_t(r) * q_heads + h) * kMgDfHeadDim + lane * 4u);
            unpack4(qq, qv[j]);
        }
    }
    for (uint32_t kp = k0; kp < k1; ++kp) {
        const uint64_t off = uint64_t(kp % ring_cap) * kvd + uint64_t(kvh) * kMgDfHeadDim + lane * 4u;
        float          kf[4], vf[4];
        unpack4(__ldg(reinterpret_cast<const uint2*>(kr + off)), kf);
        unpack4(__ldg(reinterpret_cast<const uint2*>(vr + off)), vf);
#pragma unroll
        for (uint32_t j = 0; j < kAttnRowsPerWarp; ++j) {
            const uint32_t r = warp * kAttnRowsPerWarp + j;
            if (r < rows && mg_df_attn_visible(kp, pos0, r, window, is_c)) {  // warp-uniform
                float dd = __fmul_rn(qv[j][0], kf[0]);
                dd       = __fmaf_rn(qv[j][1], kf[1], dd);
                dd       = __fmaf_rn(qv[j][2], kf[2], dd);
                dd       = __fmaf_rn(qv[j][3], kf[3], dd);
                const float s  = __fmul_rn(warp_sum(dd), scale);
                const float mn = fmaxf(m[j], s);
                const float al = expf(__fsub_rn(m[j], mn));  // m = -inf => 0
                const float p  = expf(__fsub_rn(s, mn));
                l[j]           = __fadd_rn(__fmul_rn(l[j], al), p);
#pragma unroll
                for (uint32_t e = 0; e < 4u; ++e) acc[j][e] = __fmaf_rn(p, vf[e], __fmul_rn(acc[j][e], al));
                m[j] = mn;
            }
        }
    }
#pragma unroll
    for (uint32_t j = 0; j < kAttnRowsPerWarp; ++j) {
        const uint32_t r = warp * kAttnRowsPerWarp + j;
        if (r < rows) {
            float* rec = part + ((uint64_t(h) * kMgDfAttnSplits + split) * rows + r) * kAttnRec;
            if (lane == 0u) {
                rec[0] = m[j];
                rec[1] = l[j];
            }
#pragma unroll
            for (uint32_t e = 0; e < 4u; ++e) rec[2u + lane * 4u + e] = acc[j][e];
        }
    }
}

__global__ void mg_df_attn_combine_kernel(const float* __restrict__ part, uint16_t* __restrict__ out, uint32_t rows,
                                          uint32_t q_heads) {
    const uint32_t h = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
    float          M = neg_inf();
    for (uint32_t s = 0; s < kMgDfAttnSplits; ++s) {
        const float* rec = part + ((uint64_t(h) * kMgDfAttnSplits + s) * rows + r) * kAttnRec;
        if (rec[0] != neg_inf()) M = fmaxf(M, rec[0]);
    }
    float o = 0.0f;
    if (M != neg_inf()) {
        float L = 0.0f, O = 0.0f;
        for (uint32_t s = 0; s < kMgDfAttnSplits; ++s) {
            const float* rec = part + ((uint64_t(h) * kMgDfAttnSplits + s) * rows + r) * kAttnRec;
            if (rec[0] == neg_inf()) continue;
            const float w = expf(__fsub_rn(rec[0], M));
            L             = __fadd_rn(L, __fmul_rn(rec[1], w));
            O             = __fadd_rn(O, __fmul_rn(rec[2u + d], w));
        }
        o = __fdiv_rn(O, L);
    }
    out[(uint64_t(r) * q_heads + h) * kMgDfHeadDim + d] = f2bf(o);
}

// =====================================================================================================================
// 5. BF16 linear (warp per output row, 8 warps per block, rows <= 16 kept in registers)
// =====================================================================================================================
constexpr uint32_t kLinThreads = 256;
constexpr uint32_t kLinRmax    = 16;

__device__ __forceinline__ void unpack8(uint4 u, float* f) {
    f[0] = bf2f(u.x);
    f[1] = bf2f(u.x >> 16);
    f[2] = bf2f(u.y);
    f[3] = bf2f(u.y >> 16);
    f[4] = bf2f(u.z);
    f[5] = bf2f(u.z >> 16);
    f[6] = bf2f(u.w);
    f[7] = bf2f(u.w >> 16);
}

__global__ void mg_df_linear_bf16_kernel(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w, void* out,
                                         int out_f32, uint32_t R, uint32_t N, uint32_t K, uint32_t ldo) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n    = blockIdx.x * (kLinThreads / 32u) + (threadIdx.x >> 5);
    if (n >= N) return;  // whole warp
    float acc[kLinRmax];
#pragma unroll
    for (uint32_t r = 0; r < kLinRmax; ++r) acc[r] = 0.0f;
    const uint4*   wr = reinterpret_cast<const uint4*>(w + uint64_t(n) * K);
    const uint32_t C  = K / 8u;
    for (uint32_t c = lane; c < C; c += 32u) {
        float wf[8];
        unpack8(__ldg(wr + c), wf);
#pragma unroll
        for (uint32_t r = 0; r < kLinRmax; ++r) {
            if (r < R) {
                float xf[8];
                unpack8(__ldg(reinterpret_cast<const uint4*>(x + uint64_t(r) * K) + c), xf);
                float a = acc[r];
#pragma unroll
                for (uint32_t e = 0; e < 8u; ++e) a = __fmaf_rn(xf[e], wf[e], a);
                acc[r] = a;
            }
        }
    }
#pragma unroll
    for (uint32_t r = 0; r < kLinRmax; ++r) {
        if (r < R) {
            const float s = warp_sum(acc[r]);
            if (lane == 0u) {
                const uint64_t o = uint64_t(r) * ldo + n;
                if (out_f32 != 0) {
                    static_cast<float*>(out)[o] = s;
                } else {
                    static_cast<uint16_t*>(out)[o] = f2bf(s);
                }
            }
        }
    }
}

// =====================================================================================================================
// 6. Top-16: stage 1 (grid kMgDfTopChunks x rows) and list merge (grid rows), 16 register-only selection passes each
// =====================================================================================================================
constexpr uint32_t kTopThreads = 256;

__global__ void mg_df_top16_chunk_kernel(const float* __restrict__ logits, uint32_t V, uint32_t ld, uint32_t rows,
                                         int32_t vocab_offset, int32_t* __restrict__ sid, float* __restrict__ sval) {
    __shared__ float   sv[8];
    __shared__ int32_t si[8];
    const uint32_t c   = blockIdx.x;
    const uint32_t r   = blockIdx.y;
    const uint32_t cs  = (V + kMgDfTopChunks - 1u) / kMgDfTopChunks;
    const uint64_t lo  = uint64_t(c) * cs;
    const uint64_t hi  = lo + cs < uint64_t(V) ? lo + cs : uint64_t(V);
    const float*   row = logits + uint64_t(r) * ld;
    float          pv  = 0.0f;
    int32_t        pi  = -1;
    bool           has_prev = false, done = false;
    for (uint32_t p = 0; p < kMgDfTopK; ++p) {
        float   bv = neg_inf();
        int32_t bi = -1;
        if (!done) {
            for (uint64_t i = lo + threadIdx.x; i < hi; i += kTopThreads) {
                const float   v  = sanitize(row[i]);
                const int32_t id = static_cast<int32_t>(int64_t(i) + vocab_offset);
                if (has_prev && !mg_df_better(pv, pi, v, id)) continue;  // strictly worse than the previous pick
                if (cand_better(v, id, bv, bi)) {
                    bv = v;
                    bi = id;
                }
            }
            block_best256(&bv, &bi, sv, si);
        }
        if (threadIdx.x == 0u) {
            const uint64_t o = (uint64_t(c) * rows + r) * kMgDfTopK + p;
            sid[o]           = bi;
            sval[o]          = bi >= 0 ? bv : neg_inf();
        }
        if (bi < 0) done = true;  // block-uniform (every thread holds the same bi)
        pv       = bv;
        pi       = bi;
        has_prev = true;
    }
}

__global__ void mg_df_top16_merge_kernel(const int32_t* __restrict__ ids, const float* __restrict__ vals,
                                         uint32_t nlists, uint64_t stride, uint32_t rows, int32_t* __restrict__ oid,
                                         float* __restrict__ oval) {
    __shared__ float   sv[8];
    __shared__ int32_t si[8];
    const uint32_t r = blockIdx.x;
    const uint32_t n = nlists * kMgDfTopK;
    float          pv = 0.0f;
    int32_t        pi = -1;
    bool           has_prev = false, done = false;
    for (uint32_t p = 0; p < kMgDfTopK; ++p) {
        float   bv = neg_inf();
        int32_t bi = -1;
        if (!done) {
            for (uint32_t e = threadIdx.x; e < n; e += kTopThreads) {
                const uint64_t o  = uint64_t(e >> 4) * stride + uint64_t(r) * kMgDfTopK + (e & 15u);
                const int32_t  id = ids[o];
                if (id < 0) continue;
                const float v = sanitize(vals[o]);
                if (has_prev && !mg_df_better(pv, pi, v, id)) continue;
                if (cand_better(v, id, bv, bi)) {
                    bv = v;
                    bi = id;
                }
            }
            block_best256(&bv, &bi, sv, si);
        }
        if (threadIdx.x == 0u) {
            oid[uint64_t(r) * kMgDfTopK + p]  = bi;
            oval[uint64_t(r) * kMgDfTopK + p] = bi >= 0 ? bv : neg_inf();
        }
        if (bi < 0) done = true;
        pv       = bv;
        pi       = bi;
        has_prev = true;
    }
    (void)rows;
}

// =====================================================================================================================
// 7. Candidate selector (one block of 256 threads; chain steps sequential)
// =====================================================================================================================
constexpr uint32_t kSelThreads = 256;

__device__ __forceinline__ float sel_softcap(float v, float mult, float cap) {
    const float x = __fmul_rn(v, mult);
    return cap > 0.0f ? __fmul_rn(cap, tanhf(__fdiv_rn(x, cap))) : x;
}

__global__ void mg_df_selector_kernel(const float* __restrict__ hp, const uint16_t* __restrict__ pcb,
                                      const uint16_t* __restrict__ scb, const int32_t* __restrict__ cid,
                                      const float* __restrict__ cval, int32_t anchor_h, uint32_t K, uint32_t V,
                                      uint32_t rank, float mult, float cap, int32_t* __restrict__ out,
                                      const MgDfStepParamsDev* dp) {
    __shared__ float   ph[kMgDfMaxSelRank];
    __shared__ float   lj[kMgDfTopK];
    __shared__ int32_t lid[kMgDfTopK];
    __shared__ int32_t prev_s;
    __shared__ int32_t stop_s;
    __shared__ int32_t nk_s;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    for (uint32_t i = tid; i < kMgDfPackInts; i += kSelThreads) out[i] = 0;
    if (tid == 0u) {
        prev_s = dp != nullptr ? dp->ids[0] : anchor_h;
        stop_s = 0;
        nk_s   = 0;
    }
    __syncthreads();
    for (uint32_t s = 0; s < K; ++s) {
        if (stop_s != 0) break;  // block-uniform (read after a barrier)
        const int32_t prev = prev_s;
        if (tid < rank) {
            ph[tid] = (prev >= 0 && uint32_t(prev) < V)
                          ? __fmul_rn(bf2f(pcb[uint64_t(prev) * rank + tid]), hp[uint64_t(s) * rank + tid])
                          : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (uint32_t q = 0; q < 2u; ++q) {
            const uint32_t j  = warp + 8u * q;
            const int32_t  id = cid[uint64_t(s) * kMgDfTopK + j];
            const bool     ok = id >= 0 && uint32_t(id) < V;  // warp-uniform
            float          l  = neg_inf();
            if (ok) {
                float d = 0.0f;
                for (uint32_t i = lane; i < rank; i += 32u) d = __fmaf_rn(bf2f(scb[uint64_t(id) * rank + i]), ph[i], d);
                d = warp_sum(d);
                l = __fadd_rn(sel_softcap(sanitize(cval[uint64_t(s) * kMgDfTopK + j]), mult, cap), d);
            }
            if (lane == 0u) {
                lj[j]  = sanitize(l);
                lid[j] = ok ? id : -1;
            }
        }
        __syncthreads();
        if (tid == 0u) {
            float   bv = neg_inf();
            int32_t bi = -1;
            for (uint32_t j = 0; j < kMgDfTopK; ++j) {
                if (cand_better(lj[j], lid[j], bv, bi)) {
                    bv = lj[j];
                    bi = lid[j];
                }
            }
            if (bi < 0) {
                stop_s = 1;
            } else {
                float sum = 0.0f;
                for (uint32_t j = 0; j < kMgDfTopK; ++j) {
                    if (lid[j] < 0) continue;
                    const float e = lj[j] == bv ? 1.0f : expf(__fsub_rn(lj[j], bv));
                    sum           = __fadd_rn(sum, e);
                }
                const float prob = __fdiv_rn(1.0f, sum);
                out[1u + s]              = bi;
                out[1u + kMgDfTopK + s]  = __float_as_int(prob);
                prev_s                   = bi;
                nk_s                     = int32_t(s + 1u);
            }
        }
        __syncthreads();
    }
    if (tid == 0u) out[0] = nk_s;
}

} // namespace

// =====================================================================================================================
// Launchers
// =====================================================================================================================
Status mg_df_capture_tap_exact(cudaStream_t stream, const uint16_t* h_bf16, uint16_t* taps_bf16, uint32_t rows,
                               uint32_t hidden, uint32_t tap_idx, uint32_t num_taps) {
    constexpr const char* fn = "mg_df_capture_tap_exact";
    if (rows == 0u) return Status::Ok();
    if (h_bf16 == nullptr || taps_bf16 == nullptr) return bad(fn, "null pointer");
    if (rows > kMgMaxPrefillRows) return bad(fn, "rows > kMgMaxPrefillRows");
    if (hidden == 0u || (hidden % 8u) != 0u) return bad(fn, "hidden must be a positive multiple of 8");
    if (num_taps == 0u || tap_idx >= num_taps) return bad(fn, "tap_idx out of range");
    if (!aligned(h_bf16, 16u) || !aligned(taps_bf16, 16u)) return bad(fn, "h / taps must be 16-byte aligned");
    if (overlap(h_bf16, uint64_t(rows) * hidden * 2u, taps_bf16, uint64_t(rows) * num_taps * hidden * 2u))
        return bad(fn, "h overlaps taps");
    const uint32_t hv = hidden / 8u;
    const uint64_t nv = uint64_t(rows) * hv;
    mg_df_capture_tap_kernel<<<grid_1d(nv, 256u), 256u, 0, stream>>>(reinterpret_cast<const uint4*>(h_bf16),
                                                                    reinterpret_cast<uint4*>(taps_bf16), nv, hv,
                                                                    tap_idx, num_taps);
    return launch_status(fn);
}

Status mg_df_dyn_conv_exact(cudaStream_t stream, const void* x, DType x_dtype, const uint16_t* kp_bf16,
                            const uint16_t* base_bf16, uint16_t* out_bf16, uint16_t* res_inout_bf16, uint32_t rows,
                            uint32_t hidden, uint32_t conv_k, uint32_t conv_g, uint32_t side) {
    constexpr const char* fn = "mg_df_dyn_conv_exact";
    if (rows == 0u) return Status::Ok();
    if (x_dtype != DType::BF16 && x_dtype != DType::F32) return unsupported(fn, "x_dtype must be BF16 or F32");
    if (x == nullptr || kp_bf16 == nullptr || base_bf16 == nullptr) return bad(fn, "null pointer");
    if (res_inout_bf16 == nullptr && out_bf16 == nullptr) return bad(fn, "need out or res_inout");
    if (rows > kMgMaxPrefillRows) return bad(fn, "rows > kMgMaxPrefillRows");
    if (conv_k != 1u && conv_k != 2u) return unsupported(fn, "conv_k must be 1 or 2");
    if (side > 1u) return bad(fn, "side must be 0 or 1");
    if (hidden == 0u || conv_g == 0u || (hidden % conv_g) != 0u) return bad(fn, "hidden % conv_g != 0");
    const uint64_t bytes = uint64_t(rows) * hidden * 2u;
    const uint64_t xb    = bytes * (x_dtype == DType::F32 ? 2u : 1u);
    uint16_t*      dst   = res_inout_bf16 != nullptr ? res_inout_bf16 : out_bf16;
    if (overlap(x, xb, dst, bytes)) return bad(fn, "x must not alias out / res_inout");
    const uint64_t n = uint64_t(rows) * hidden;
    mg_df_dyn_conv_kernel<<<grid_1d(n, 256u), 256u, 0, stream>>>(x, x_dtype == DType::F32 ? 1 : 0, kp_bf16, base_bf16,
                                                                out_bf16, res_inout_bf16, rows, hidden, conv_k,
                                                                hidden / conv_g, conv_g, side);
    return launch_status(fn);
}

Status mg_df_qk_norm_rope_ring_exact(cudaStream_t stream, const uint16_t* q_in_bf16, const uint16_t* k_in_bf16,
                                     const uint16_t* v_in_bf16, const uint16_t* q_norm_bf16,
                                     const uint16_t* k_norm_bf16, const float* inv_freq_f32, uint16_t* q_out_bf16,
                                     uint16_t* k_ring_bf16, uint16_t* v_ring_bf16, uint32_t rows, uint32_t first_row,
                                     uint32_t q_heads, uint32_t kv_heads, uint32_t ring_cap, float eps,
                                     const MgDfStepParamsDev* d_params, int32_t pos0) {
    constexpr const char* fn = "mg_df_qk_norm_rope_ring_exact";
    if (rows == 0u || first_row >= rows) return Status::Ok();
    if (rows > kMgMaxPrefillRows) return bad(fn, "rows > kMgMaxPrefillRows");
    if (kv_heads == 0u || q_heads + kv_heads > 65535u) return bad(fn, "bad head counts");
    if (k_in_bf16 == nullptr || v_in_bf16 == nullptr || k_norm_bf16 == nullptr || inv_freq_f32 == nullptr ||
        k_ring_bf16 == nullptr || v_ring_bf16 == nullptr)
        return bad(fn, "null pointer");
    if (q_heads > 0u && (q_in_bf16 == nullptr || q_out_bf16 == nullptr || q_norm_bf16 == nullptr))
        return bad(fn, "q_heads > 0 needs q_in / q_out / q_norm");
    if (ring_cap == 0u || rows - first_row > ring_cap) return bad(fn, "rows - first_row must be <= ring_cap");
    if (d_params == nullptr && pos0 < 0) return bad(fn, "pos0 must be >= 0");
    if (!(eps >= 0.0f)) return bad(fn, "eps must be >= 0");
    const dim3 grid(rows - first_row, q_heads + kv_heads);
    mg_df_qk_rope_ring_kernel<<<grid, kMgDfHeadDim, 0, stream>>>(q_in_bf16, k_in_bf16, v_in_bf16, q_norm_bf16,
                                                                 k_norm_bf16, inv_freq_f32, q_out_bf16, k_ring_bf16,
                                                                 v_ring_bf16, q_heads, kv_heads, ring_cap, eps,
                                                                 d_params, pos0, first_row);
    return launch_status(fn);
}

Status mg_df_block_attn_exact(cudaStream_t stream, const uint16_t* q_bf16, const uint16_t* k_ring_bf16,
                              const uint16_t* v_ring_bf16, uint16_t* out_bf16, float* partial_f32,
                              uint64_t partial_bytes, uint32_t rows, uint32_t q_heads, uint32_t kv_heads,
                              uint32_t ring_cap, uint32_t window, bool is_causal, const MgDfStepParamsDev* d_params,
                              int32_t anchor_pos, float softmax_scale) {
    constexpr const char* fn = "mg_df_block_attn_exact";
    if (rows == 0u) return Status::Ok();
    if (rows > kMgDfMaxBlock) return bad(fn, "rows > kMgDfMaxBlock");
    if (q_bf16 == nullptr || k_ring_bf16 == nullptr || v_ring_bf16 == nullptr || out_bf16 == nullptr ||
        partial_f32 == nullptr)
        return bad(fn, "null pointer");
    if (kv_heads == 0u || q_heads == 0u || (q_heads % kv_heads) != 0u || q_heads > 65535u)
        return bad(fn, "q_heads % kv_heads != 0");
    if (ring_cap == 0u || uint64_t(window) + rows > uint64_t(ring_cap) + 1u)
        return bad(fn, "window + rows - 1 must be <= ring_cap");
    if (partial_bytes < mg_df_attn_partial_bytes(q_heads, rows)) return bad(fn, "partial_f32 too small");
    if (d_params == nullptr && anchor_pos < 0) return bad(fn, "anchor_pos must be >= 0");
    if (!aligned(q_bf16, 8u) || !aligned(k_ring_bf16, 8u) || !aligned(v_ring_bf16, 8u))
        return bad(fn, "q / ring must be 8-byte aligned");
    mg_df_block_attn_kernel<<<dim3(q_heads, kMgDfAttnSplits), kAttnThreads, 0, stream>>>(
        q_bf16, k_ring_bf16, v_ring_bf16, partial_f32, rows, q_heads, kv_heads, ring_cap, window, is_causal ? 1 : 0,
        d_params, anchor_pos, softmax_scale);
    {
        const Status s = launch_status(fn);
        if (!s.ok()) return s;
    }
    mg_df_attn_combine_kernel<<<dim3(q_heads, rows), kMgDfHeadDim, 0, stream>>>(partial_f32, out_bf16, rows, q_heads);
    return launch_status(fn);
}

Status mg_df_linear_bf16_exact(cudaStream_t stream, const uint16_t* x_bf16, const uint16_t* w_bf16, void* out,
                               DType out_dtype, uint32_t rows, uint32_t n_rows, uint32_t k_cols, uint32_t ldo) {
    constexpr const char* fn = "mg_df_linear_bf16_exact";
    if (rows == 0u) return Status::Ok();
    if (rows > kLinRmax) return bad(fn, "rows must be 1..16");
    if (out_dtype != DType::BF16 && out_dtype != DType::F32) return unsupported(fn, "out_dtype must be BF16 or F32");
    if (x_bf16 == nullptr || w_bf16 == nullptr || out == nullptr) return bad(fn, "null pointer");
    if (n_rows == 0u || k_cols == 0u || (k_cols % 8u) != 0u) return bad(fn, "k_cols must be a positive multiple of 8");
    if (!aligned(x_bf16, 16u) || !aligned(w_bf16, 16u)) return bad(fn, "x / w must be 16-byte aligned");
    if (ldo == 0u) ldo = n_rows;
    if (ldo < n_rows) return bad(fn, "ldo < n_rows");
    const uint64_t ob = (uint64_t(rows - 1u) * ldo + n_rows) * (out_dtype == DType::F32 ? 4u : 2u);
    if (overlap(x_bf16, uint64_t(rows) * k_cols * 2u, out, ob)) return bad(fn, "out must not alias x");
    const uint32_t blocks = (n_rows + kLinThreads / 32u - 1u) / (kLinThreads / 32u);
    mg_df_linear_bf16_kernel<<<blocks, kLinThreads, 0, stream>>>(x_bf16, w_bf16, out, out_dtype == DType::F32 ? 1 : 0,
                                                                 rows, n_rows, k_cols, ldo);
    return launch_status(fn);
}

Status mg_df_top16_exact(cudaStream_t stream, const float* logits_f32, uint32_t rows, uint32_t vocab_local, uint32_t ld,
                         int32_t vocab_offset, void* scratch, uint64_t scratch_bytes, int32_t* out_ids_i32,
                         float* out_vals_f32) {
    constexpr const char* fn = "mg_df_top16_exact";
    if (rows == 0u) return Status::Ok();
    if (rows > kMgMaxRows) return bad(fn, "rows > kMgMaxRows");
    if (logits_f32 == nullptr || scratch == nullptr || out_ids_i32 == nullptr || out_vals_f32 == nullptr)
        return bad(fn, "null pointer");
    if (vocab_local == 0u || vocab_local > 0x7FFFFFFFu) return bad(fn, "vocab_local out of range");
    if (ld == 0u) ld = vocab_local;
    if (ld < vocab_local) return bad(fn, "ld < vocab_local");
    if (vocab_offset < 0 || int64_t(vocab_offset) + vocab_local > 0x7FFFFFFFLL) return bad(fn, "vocab_offset out of range");
    if (scratch_bytes < mg_df_top16_scratch_bytes(rows)) return bad(fn, "scratch too small");
    if (!aligned(scratch, 4u)) return bad(fn, "scratch must be 4-byte aligned");
    auto*          sid = static_cast<int32_t*>(scratch);
    const uint64_t ne  = uint64_t(kMgDfTopChunks) * rows * kMgDfTopK;
    auto*          sv  = reinterpret_cast<float*>(sid + ne);
    mg_df_top16_chunk_kernel<<<dim3(kMgDfTopChunks, rows), kTopThreads, 0, stream>>>(logits_f32, vocab_local, ld, rows,
                                                                                    vocab_offset, sid, sv);
    {
        const Status s = launch_status(fn);
        if (!s.ok()) return s;
    }
    mg_df_top16_merge_kernel<<<rows, kTopThreads, 0, stream>>>(sid, sv, kMgDfTopChunks, uint64_t(rows) * kMgDfTopK, rows,
                                                               out_ids_i32, out_vals_f32);
    return launch_status(fn);
}

Status mg_df_top16_merge_exact(cudaStream_t stream, const int32_t* ids_i32, const float* vals_f32, uint32_t nlists,
                               uint64_t list_stride, uint32_t rows, int32_t* out_ids_i32, float* out_vals_f32) {
    constexpr const char* fn = "mg_df_top16_merge_exact";
    if (rows == 0u) return Status::Ok();
    if (rows > kMgMaxRows) return bad(fn, "rows > kMgMaxRows");
    if (nlists == 0u || nlists > kMgDfMaxMergeLists) return bad(fn, "nlists must be 1..64");
    if (list_stride < uint64_t(rows) * kMgDfTopK) return bad(fn, "list_stride < rows * 16");
    if (ids_i32 == nullptr || vals_f32 == nullptr || out_ids_i32 == nullptr || out_vals_f32 == nullptr)
        return bad(fn, "null pointer");
    mg_df_top16_merge_kernel<<<rows, kTopThreads, 0, stream>>>(ids_i32, vals_f32, nlists, list_stride, rows, out_ids_i32,
                                                               out_vals_f32);
    return launch_status(fn);
}

Status mg_df_candidate_selector_exact(cudaStream_t stream, const float* hp_f32, const uint16_t* pred_cb_bf16,
                                      const uint16_t* succ_cb_bf16, const int32_t* cand_ids_i32,
                                      const float* cand_vals_f32, int32_t anchor_tok, uint32_t k_draft,
                                      uint32_t vocab, uint32_t sel_rank, float mult, float cap,
                                      int32_t* out_packed_i32, const MgDfStepParamsDev* d_params) {
    constexpr const char* fn = "mg_df_candidate_selector_exact";
    if (out_packed_i32 == nullptr) return bad(fn, "null out");
    if (k_draft > kMgDfTopK) return bad(fn, "k_draft > 16");
    if (sel_rank == 0u || sel_rank > kMgDfMaxSelRank) return bad(fn, "sel_rank must be 1..256");
    if (vocab == 0u || vocab > 0x7FFFFFFFu) return bad(fn, "vocab out of range");
    if (k_draft > 0u && (hp_f32 == nullptr || pred_cb_bf16 == nullptr || succ_cb_bf16 == nullptr ||
                         cand_ids_i32 == nullptr || cand_vals_f32 == nullptr))
        return bad(fn, "null pointer");
    if (!std::isfinite(mult) || !std::isfinite(cap) || cap < 0.0f) return bad(fn, "mult / cap must be finite, cap >= 0");
    mg_df_selector_kernel<<<1, kSelThreads, 0, stream>>>(hp_f32, pred_cb_bf16, succ_cb_bf16, cand_ids_i32, cand_vals_f32,
                                                         anchor_tok, k_draft, vocab, sel_rank, mult, cap,
                                                         out_packed_i32, d_params);
    return launch_status(fn);
}

Status mg_df_kernel_attrs_for_test(uint32_t* max_local_bytes, uint32_t* max_regs, uint32_t* num_kernels) {
    if (max_local_bytes == nullptr || max_regs == nullptr || num_kernels == nullptr)
        return bad("mg_df_kernel_attrs_for_test", "null out");
    const void* fns[32] = {
        reinterpret_cast<const void*>(&mg_df_capture_tap_kernel),
        reinterpret_cast<const void*>(&mg_df_dyn_conv_kernel),
        reinterpret_cast<const void*>(&mg_df_qk_rope_ring_kernel),
        reinterpret_cast<const void*>(&mg_df_block_attn_kernel),
        reinterpret_cast<const void*>(&mg_df_attn_combine_kernel),
        reinterpret_cast<const void*>(&mg_df_linear_bf16_kernel),
        reinterpret_cast<const void*>(&mg_df_top16_chunk_kernel),
        reinterpret_cast<const void*>(&mg_df_top16_merge_kernel),
        reinterpret_cast<const void*>(&mg_df_selector_kernel),
    };
    uint32_t count = 9u;
    count += detail::mg_dfm_kernel_fns(fns + count, 32u - count);
    uint32_t mx_lb = 0u, mx_regs = 0u;
    for (uint32_t i = 0; i < count; ++i) {
        cudaFuncAttributes fa{};
        const cudaError_t  e = cudaFuncGetAttributes(&fa, fns[i]);
        if (e != cudaSuccess) {
            (void)cudaGetLastError();
            return Status::Err(ErrorCode::BackendError, std::string("mg_df_kernel_attrs_for_test: ") + cudaGetErrorString(e));
        }
        const uint32_t lb = fa.localSizeBytes > 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<uint32_t>(fa.localSizeBytes);
        mx_lb             = std::max(mx_lb, lb);
        mx_regs           = std::max(mx_regs, fa.numRegs > 0 ? static_cast<uint32_t>(fa.numRegs) : 0u);
    }
    *max_local_bytes = mx_lb;
    *max_regs        = mx_regs;
    *num_kernels     = count;
    return Status::Ok();
}

} // namespace stator::muse_glimmer::kernels
