// src/models/muse_glimmer/kernels/mg_exact.cu — Muse-Glimmer-1.5 IEEE-strict decode / verify kernels (sm_121a).
//
// Compiled WITHOUT fast math (--ftz=false --prec-div=true --prec-sqrt=true, CMake filename rule). Every arithmetic step
// whose rounding matters is spelled with an explicit round-to-nearest intrinsic (__fmul_rn / __fadd_rn / __fsub_rn /
// __fdiv_rn / __fsqrt_rn / __fmaf_rn): those are never contracted or re-associated by nvcc, so the bits depend only on
// the documented order (header mg_kernels.hpp), never on template parameters, `rows`, or the grid. libdevice expf /
// tanhf are used (never __expf / __tanhf). No tcgen05 / TMEM; no local arrays (every per-thread array is indexed by
// compile-time-unrolled indices) => the mg_kernel_attrs_for_test audit expects localSizeBytes == 0.
//
// Reduction orders (shared by every launch => rows-exact):
//   * block sums (256 threads): thread t accumulates i = t, t + 256, ... with __fmaf_rn(x, x, acc); warp xor
//     butterfly 16, 8, 4, 2, 1 (commutative => every lane holds the same bits); warp partials summed 0..7 in order.
//   * GEMV: warp per output n; lane l takes 32-element chunks c = l, l + 32, ... (uint4 weight loads) and within a
//     chunk elements 0..31 in order (__fmaf_rn); then the warp xor butterfly; then * scalar_scale.
//   * attention: one block per (row, kv head, split); keys in tiles of 32 in ascending position, online softmax per q
//     head (tile max sequential over the 32 keys, l += sequential tile sum, o = o * alpha + sum_k p v sequential k).

#include "mg_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>

namespace stator::muse_glimmer::kernels {

// Kernel list of mg_mma.cu for the resource audit (defined there; not part of the public header).
namespace detail {
uint32_t mg_mma_kernel_fns(const void** out, uint32_t cap) noexcept;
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
uint32_t ceil_div(uint64_t a, uint64_t b) noexcept { return static_cast<uint32_t>((a + b - 1u) / b); }
uint32_t grid_1d(uint64_t n, uint32_t threads) noexcept {
    const uint64_t g = (n + threads - 1u) / threads;
    return static_cast<uint32_t>(g > 65535ull * 16ull ? 65535ull * 16ull : (g == 0u ? 1u : g));
}
bool is_act_dtype(DType d) noexcept { return d == DType::BF16 || d == DType::F32; }

// =====================================================================================================================
// Device helpers
// =====================================================================================================================
constexpr uint32_t kFull = 0xFFFFFFFFu;

__device__ __forceinline__ float bf2f(uint16_t b) { return __uint_as_float(uint32_t(b) << 16); }

// IEEE RNE float -> BF16 (NaN kept NaN and quietened), == the host f2bf of the tests.
__device__ __forceinline__ uint16_t f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16) | 0x40u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

// E2M1 magnitude-sign code -> FP32 (exact, register-only; == mg_e2m1_value).
__device__ __forceinline__ float e2m1f(uint32_t c) {
    const uint32_t mag  = c & 7u;
    uint32_t       bits = mag < 2u ? (mag != 0u ? 0x3F000000u : 0u) : ((((mag >> 1) + 126u) << 23) | ((mag & 1u) << 22));
    bits |= (c & 8u) << 28;
    return __uint_as_float(bits);
}

// float8_e4m3fn -> FP32 (exact; 0x7F / 0xFF => NaN; == mg_e4m3_value).
__device__ __forceinline__ float e4m3f(uint32_t b) {
    const uint32_t e = (b >> 3) & 15u, m = b & 7u, s = (b & 0x80u) << 24;
    if (e == 15u && m == 7u) return __uint_as_float(0x7FC00000u | s);
    if (e == 0u) return __uint_as_float(s | __float_as_uint(__fmul_rn(float(m), 0.001953125f)));
    return __uint_as_float(s | ((e + 120u) << 23) | (m << 20));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = __fadd_rn(v, __shfl_xor_sync(kFull, v, off));
    return v;
}

// Block (256 threads) sum, identical bits in every thread. `red` is a [8] shared array; safe for back-to-back calls.
__device__ __forceinline__ float block_sum256(float v, float* red) {
    v = warp_sum(v);
    __syncthreads();
    if ((threadIdx.x & 31u) == 0u) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float s = red[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) s = __fadd_rn(s, red[i]);
    return s;
}

// inv = 1 / sqrt(ss / dim + eps), every step correctly rounded.
__device__ __forceinline__ float rms_inv(float ss, uint32_t dim, float eps) {
    return __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(ss, float(dim)), eps)));
}

constexpr uint32_t kNormThreads = 256;

// Norm modes: 0 weightless (x * inv), 1 standard (x * inv * w), 2 centered (x * inv * (1 + w)).
__device__ __forceinline__ float norm_apply(float x, float inv, const uint16_t* w, uint32_t i, int mode) {
    float y = __fmul_rn(x, inv);
    if (mode == 1) y = __fmul_rn(y, bf2f(w[i]));
    else if (mode == 2) y = __fmul_rn(y, __fadd_rn(1.0f, bf2f(w[i])));
    return y;
}

// Sum of squares of a staged row (fixed thread-strided order + block_sum256).
__device__ __forceinline__ float row_sumsq(const float* xs, uint32_t dim, float* red) {
    float acc = 0.0f;
    for (uint32_t i = threadIdx.x; i < dim; i += kNormThreads) acc = __fmaf_rn(xs[i], xs[i], acc);
    return block_sum256(acc, red);
}

// =====================================================================================================================
// 1. Embedding & norms
// =====================================================================================================================
__global__ void mg_embed_nvfp4_kernel(const int32_t* __restrict__ tokens, const uint8_t* __restrict__ w,
                                      const uint8_t* __restrict__ sb, float s2, uint32_t n_vocab, uint32_t K,
                                      int32_t vocab_offset, int apply_norm, float eps, uint16_t* __restrict__ out) {
    __shared__ float xs[kMgMaxNormDim];
    __shared__ float red[8];
    const uint32_t r     = blockIdx.x;
    const int64_t  local = int64_t(tokens[r]) - int64_t(vocab_offset);
    uint16_t*      orow  = out + uint64_t(r) * K;
    if (tokens[r] < 0 || local < 0 || local >= int64_t(n_vocab)) {
        for (uint32_t i = threadIdx.x; i < K; i += kNormThreads) orow[i] = 0u;
        return;
    }
    const uint8_t* wrow = w + uint64_t(local) * (K / 2u);
    const uint8_t* srow = sb + uint64_t(local) * (K / 16u);
    for (uint32_t j = threadIdx.x; j < K / 2u; j += kNormThreads) {
        const uint32_t byte = wrow[j];
        const float    sc   = e4m3f(srow[(2u * j) / 16u]);
        const float    e0   = bf2f(f2bf(__fmul_rn(__fmul_rn(e2m1f(byte & 15u), sc), s2)));
        const float    e1   = bf2f(f2bf(__fmul_rn(__fmul_rn(e2m1f(byte >> 4), sc), s2)));
        xs[2u * j]          = e0;
        xs[2u * j + 1u]     = e1;
    }
    __syncthreads();
    if (apply_norm == 0) {
        for (uint32_t i = threadIdx.x; i < K; i += kNormThreads) orow[i] = f2bf(xs[i]);
        return;
    }
    const float inv = rms_inv(row_sumsq(xs, K, red), K, eps);
    for (uint32_t i = threadIdx.x; i < K; i += kNormThreads) orow[i] = f2bf(norm_apply(xs[i], inv, nullptr, i, 0));
}

// mode 1 standard / 2 centered. out may alias x (the row is staged before any write).
__global__ void mg_rmsnorm_kernel(const uint16_t* x, const uint16_t* __restrict__ w, uint16_t* out, uint32_t dim,
                                  float eps, int mode) {
    __shared__ float xs[kMgMaxNormDim];
    __shared__ float red[8];
    const uint64_t   base = uint64_t(blockIdx.x) * dim;
    for (uint32_t i = threadIdx.x; i < dim; i += kNormThreads) xs[i] = bf2f(x[base + i]);
    __syncthreads();
    const float inv = rms_inv(row_sumsq(xs, dim, red), dim, eps);
    for (uint32_t i = threadIdx.x; i < dim; i += kNormThreads) out[base + i] = f2bf(norm_apply(xs[i], inv, w, i, mode));
}

// h = bf16(h + bf16(centered_norm(x))); optional next norm of the BF16 h (mode next_mode) -> next_out.
__global__ void mg_rmsnorm_res_add_kernel(const void* x, int x_f32, const uint16_t* __restrict__ w, uint16_t* h,
                                          uint32_t dim, float eps, const uint16_t* __restrict__ next_w,
                                          uint16_t* __restrict__ next_out, float next_eps, int next_mode) {
    __shared__ float xs[kMgMaxNormDim];
    __shared__ float red[8];
    const uint64_t   base = uint64_t(blockIdx.x) * dim;
    if (x_f32 != 0) {
        const float* xf = static_cast<const float*>(x);
        for (uint32_t i = threadIdx.x; i < dim; i += kNormThreads) xs[i] = xf[base + i];
    } else {
        const uint16_t* xb = static_cast<const uint16_t*>(x);
        for (uint32_t i = threadIdx.x; i < dim; i += kNormThreads) xs[i] = bf2f(xb[base + i]);
    }
    __syncthreads();
    const float inv = rms_inv(row_sumsq(xs, dim, red), dim, eps);
    // Each thread owns indices i = t + 256 k: it reads xs[i] and h[i], then overwrites xs[i] with the new BF16 h.
    for (uint32_t i = threadIdx.x; i < dim; i += kNormThreads) {
        const float    n  = bf2f(f2bf(norm_apply(xs[i], inv, w, i, 2)));
        const uint16_t hb = f2bf(__fadd_rn(bf2f(h[base + i]), n));
        h[base + i]       = hb;
        xs[i]             = bf2f(hb);
    }
    if (next_w == nullptr) return;
    __syncthreads();
    const float inv2 = rms_inv(row_sumsq(xs, dim, red), dim, next_eps);
    for (uint32_t i = threadIdx.x; i < dim; i += kNormThreads)
        next_out[base + i] = f2bf(norm_apply(xs[i], inv2, next_w, i, next_mode));
}

// =====================================================================================================================
// 2. QK norm + RoPE, KV writes
// =====================================================================================================================
// grid (rows, q_heads + kv_heads), 64 threads: thread i owns the RoPE pair (i, i + 64) of one head.
__global__ void mg_qk_norm_rope_kernel(const uint16_t* q_in, const uint16_t* k_in, uint16_t* q_out, uint16_t* k_out,
                                       const float* __restrict__ inv_freq, uint32_t q_heads, uint32_t kv_heads,
                                       const MgStepMetaDev* __restrict__ meta, int32_t pos0, int apply_rope,
                                       float q_scale, float k_scale, float eps) {
    __shared__ float red[2];
    const uint32_t   r    = blockIdx.x;
    const uint32_t   hh   = blockIdx.y;
    const bool       is_q = hh < q_heads;
    const uint32_t   h    = is_q ? hh : hh - q_heads;
    const uint64_t   off  = uint64_t(r) * ((is_q ? q_heads : kv_heads) * kMgHeadDim) + uint64_t(h) * kMgHeadDim;
    const uint16_t*  src  = (is_q ? q_in : k_in) + off;
    uint16_t*        dst  = (is_q ? q_out : k_out) + off;
    const uint32_t   i    = threadIdx.x;
    const float      x0   = bf2f(src[i]);
    const float      x1   = bf2f(src[i + 64u]);
    float            ss   = warp_sum(__fmaf_rn(x1, x1, __fmul_rn(x0, x0)));
    if ((i & 31u) == 0u) red[i >> 5] = ss;
    __syncthreads();
    ss              = __fadd_rn(red[0], red[1]);
    const float inv = rms_inv(ss, kMgHeadDim, eps);
    const float sc  = is_q ? q_scale : k_scale;
    const float xs0 = __fmul_rn(__fmul_rn(x0, inv), sc);
    const float xs1 = __fmul_rn(__fmul_rn(x1, inv), sc);
    float       y0 = xs0, y1 = xs1;
    if (apply_rope != 0) {
        int32_t pos = meta != nullptr ? meta->pos[r] : pos0 + int32_t(r);
        if (pos < 0) pos = 0;
        const float ang = __fmul_rn(float(pos), inv_freq[i]);
        float       s = 0.0f, c = 0.0f;
        mg_sincosf_bits_exact(ang, __float_as_uint(ang), &s, &c);
        y0 = __fsub_rn(__fmul_rn(xs0, c), __fmul_rn(xs1, s));
        y1 = __fadd_rn(__fmul_rn(xs1, c), __fmul_rn(xs0, s));
    }
    dst[i]       = f2bf(y0);
    dst[i + 64u] = f2bf(y1);
}

// Prefill form of mg_qk_norm_rope_kernel (bitwise identical outputs): grid (rows), 256 threads. sincos depends only on
// (pos, i), so it is computed ONCE per row (64 pairs, FP64 range reduction) instead of once per head; warp w then
// walks heads w, w + 8, ... with no further barrier. Lane l owns the RoPE pairs (l, l + 64) and (l + 32, l + 96): the
// two warp sums are exactly red[0] / red[1] of the 64-thread kernel. In place is safe (a lane writes what it read).
constexpr uint32_t kQkRowThreads = 256;

__launch_bounds__(kQkRowThreads)
__global__ void mg_qk_norm_rope_rows_kernel(const uint16_t* q_in, const uint16_t* k_in, uint16_t* q_out,
                                            uint16_t* k_out, const float* __restrict__ inv_freq, uint32_t q_heads,
                                            uint32_t kv_heads, const MgStepMetaDev* __restrict__ meta, int32_t pos0,
                                            int apply_rope, float q_scale, float k_scale, float eps) {
    __shared__ float sn[64];
    __shared__ float cs[64];
    const uint32_t   r    = blockIdx.x;
    const uint32_t   tid  = threadIdx.x;
    const uint32_t   lane = tid & 31u;
    float            s0 = 0.0f, c0 = 1.0f, s1 = 0.0f, c1 = 1.0f;
    if (apply_rope != 0) {
        if (tid < 64u) {
            int32_t pos = meta != nullptr ? meta->pos[r] : pos0 + int32_t(r);
            if (pos < 0) pos = 0;
            const float ang = __fmul_rn(float(pos), inv_freq[tid]);
            float       s = 0.0f, c = 0.0f;
            mg_sincosf_bits_exact(ang, __float_as_uint(ang), &s, &c);
            sn[tid] = s;
            cs[tid] = c;
        }
        __syncthreads();
        s0 = sn[lane];
        c0 = cs[lane];
        s1 = sn[lane + 32u];
        c1 = cs[lane + 32u];
    }
    for (uint32_t hh = tid >> 5; hh < q_heads + kv_heads; hh += kQkRowThreads / 32u) {
        const bool      is_q = hh < q_heads;
        const uint32_t  h    = is_q ? hh : hh - q_heads;
        const uint64_t  off  = uint64_t(r) * ((is_q ? q_heads : kv_heads) * kMgHeadDim) + uint64_t(h) * kMgHeadDim;
        const uint16_t* src  = (is_q ? q_in : k_in) + off;
        uint16_t*       dst  = (is_q ? q_out : k_out) + off;
        const float     a0   = bf2f(src[lane]);
        const float     b0   = bf2f(src[lane + 32u]);
        const float     a1   = bf2f(src[lane + 64u]);
        const float     b1   = bf2f(src[lane + 96u]);
        const float     ssa  = warp_sum(__fmaf_rn(a1, a1, __fmul_rn(a0, a0)));
        const float     ssb  = warp_sum(__fmaf_rn(b1, b1, __fmul_rn(b0, b0)));
        const float     inv  = rms_inv(__fadd_rn(ssa, ssb), kMgHeadDim, eps);
        const float     sc   = is_q ? q_scale : k_scale;
        float           y0 = __fmul_rn(__fmul_rn(a0, inv), sc), y1 = __fmul_rn(__fmul_rn(a1, inv), sc);
        float           z0 = __fmul_rn(__fmul_rn(b0, inv), sc), z1 = __fmul_rn(__fmul_rn(b1, inv), sc);
        if (apply_rope != 0) {
            const float t0 = __fsub_rn(__fmul_rn(y0, c0), __fmul_rn(y1, s0));
            y1             = __fadd_rn(__fmul_rn(y1, c0), __fmul_rn(y0, s0));
            y0             = t0;
            const float u0 = __fsub_rn(__fmul_rn(z0, c1), __fmul_rn(z1, s1));
            z1             = __fadd_rn(__fmul_rn(z1, c1), __fmul_rn(z0, s1));
            z0             = u0;
        }
        dst[lane]       = f2bf(y0);
        dst[lane + 32u] = f2bf(z0);
        dst[lane + 64u] = f2bf(y1);
        dst[lane + 96u] = f2bf(z1);
    }
}

// SWA ring commit. grid-stride over (row, element) of `rows` rows x width elements.
__global__ void mg_swa_kv_write_kernel(const uint16_t* __restrict__ ks, const uint16_t* __restrict__ vs,
                                       uint16_t* __restrict__ kr, uint16_t* __restrict__ vr, uint32_t rows,
                                       uint32_t width, uint32_t ring_cap, const MgStepMetaDev* __restrict__ meta,
                                       int32_t pos0) {
    int32_t n    = int32_t(rows);
    int32_t base = pos0;
    if (meta != nullptr) {
        n    = meta->n_commit;
        n    = n < 0 ? 0 : (n > int32_t(rows) ? int32_t(rows) : n);
        base = meta->hist_len;
    }
    if (base < 0) return;
    const int32_t  r0    = n > int32_t(ring_cap) ? n - int32_t(ring_cap) : 0;
    const uint64_t total = uint64_t(n - r0) * width;
    for (uint64_t idx = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
         idx += uint64_t(gridDim.x) * blockDim.x) {
        const uint32_t r    = uint32_t(r0) + uint32_t(idx / width);
        const uint32_t e    = uint32_t(idx % width);
        const uint64_t slot = (uint64_t(base) + r) % ring_cap;
        kr[slot * width + e] = ks[uint64_t(r) * width + e];
        vr[slot * width + e] = vs[uint64_t(r) * width + e];
    }
}

// Paged pool element offset of (position p, element e) or -1 when masked (device guards of MgPagedKv).
__device__ __forceinline__ int64_t paged_off(const MgPagedKv& kv, int64_t p, uint32_t width, uint32_t e) {
    if (p < 0) return -1;
    const int64_t page = p / int64_t(kv.page_tokens);
    if (page >= int64_t(kv.max_blocks)) return -1;
    const int32_t ent = kv.block_table[page];
    if (ent < 0 || uint32_t(ent) >= kv.num_pages) return -1;
    const int64_t slot = p - page * int64_t(kv.page_tokens);
    return (int64_t(ent) * kv.page_tokens + slot) * int64_t(width) + e;
}

__global__ void mg_paged_kv_write_kernel(const uint16_t* __restrict__ ks, const uint16_t* __restrict__ vs, MgPagedKv kv,
                                         uint32_t rows, uint32_t width, const MgStepMetaDev* __restrict__ meta,
                                         int32_t pos0) {
    const uint64_t total = uint64_t(rows) * width;
    uint16_t*      kp    = static_cast<uint16_t*>(kv.k_pool);
    uint16_t*      vp    = static_cast<uint16_t*>(kv.v_pool);
    for (uint64_t idx = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
         idx += uint64_t(gridDim.x) * blockDim.x) {
        const uint32_t r   = uint32_t(idx / width);
        const uint32_t e   = uint32_t(idx % width);
        const int64_t  pos = meta != nullptr ? int64_t(meta->pos[r]) : int64_t(pos0) + r;
        const int64_t  o   = paged_off(kv, pos, width, e);
        if (o < 0) continue;
        kp[o] = ks[uint64_t(r) * width + e];
        vp[o] = vs[uint64_t(r) * width + e];
    }
}

// =====================================================================================================================
// 3. Decode / verify attention (SWA ring + step rows, or paged full)
// =====================================================================================================================
constexpr uint32_t kAttnThreads = 128;  // == head_dim
constexpr uint32_t kAttnTile    = 32;   // keys per tile
constexpr uint32_t kAttnMaxG    = 16;   // q heads per kv head
constexpr uint32_t kKPad        = 65;   // K tile row stride in uint32 words (130 bf16) => conflict-free dots

struct AttnArgs {
    const uint16_t*      q;
    const uint16_t*      k_step;
    const uint16_t*      v_step;
    const uint16_t*      k_ring;
    const uint16_t*      v_ring;
    MgPagedKv            kv;
    uint16_t*            out;
    float*               partial;
    const MgStepMetaDev* meta;
    int32_t              pos0;
    uint32_t             rows;
    uint32_t             q_heads;
    uint32_t             kv_heads;
    uint32_t             ring_cap;
    uint32_t             window;
    float                scale;
    int                  split;  // 1 => split-KV into partial, 0 => one split, direct epilogue
};

// Visible key range [lo, hi) of row r (empty when hi <= lo) and the step history length.
template <bool kPaged>
__device__ __forceinline__ void attn_range(const AttnArgs& a, uint32_t r, int64_t* lo, int64_t* hi, int64_t* hist) {
    const int64_t kv_len = a.meta != nullptr ? int64_t(a.meta->kv_len[r]) : int64_t(a.pos0) + r + 1;
    if (kPaged) {
        const int64_t cap = int64_t(a.kv.max_blocks) * int64_t(a.kv.page_tokens);
        *hist             = 0;
        *lo               = 0;
        *hi               = kv_len < cap ? kv_len : cap;
        return;
    }
    const int64_t hs = a.meta != nullptr ? int64_t(a.meta->hist_len) : int64_t(a.pos0);
    *hist            = hs;
    if (hs < 0) {
        *lo = 0;
        *hi = 0;
        return;
    }
    int64_t h = kv_len;
    if (h > hs + int64_t(a.rows)) h = hs + int64_t(a.rows);
    int64_t l = 0;
    if (a.window != 0u && h > int64_t(a.window)) l = h - int64_t(a.window);
    if (hs - int64_t(a.ring_cap) > l) l = hs - int64_t(a.ring_cap);
    *lo = l;
    *hi = h;
}

// Row-major element offset of (key position p, element e) of kv head g, or -1 when masked.
template <bool kPaged>
__device__ __forceinline__ const uint16_t* key_row(const AttnArgs& a, int64_t p, int64_t hist, uint32_t g, bool v) {
    const uint32_t width = a.kv_heads * kMgHeadDim;
    if (kPaged) {
        const int64_t o = paged_off(a.kv, p, width, g * kMgHeadDim);
        if (o < 0) return nullptr;
        return static_cast<const uint16_t*>(v ? a.kv.v_pool : a.kv.k_pool) + o;
    }
    if (p < hist) {
        const uint64_t slot = uint64_t(p) % a.ring_cap;
        return (v ? a.v_ring : a.k_ring) + slot * width + uint64_t(g) * kMgHeadDim;
    }
    return (v ? a.v_step : a.k_step) + uint64_t(p - hist) * width + uint64_t(g) * kMgHeadDim;
}

__device__ __forceinline__ uint64_t part_off(uint32_t r, uint32_t hq, uint32_t s, uint32_t q_heads) {
    return ((uint64_t(r) * q_heads + hq) * kMgAttnMaxSplits + s) * (2ull + kMgHeadDim);
}

// grid (splits, kv_heads, rows), 128 threads. Thread d owns output dimension d of the G q heads.
template <bool kPaged>
__global__ void mg_attn_decode_kernel(AttnArgs a) {
    __shared__ uint32_t k_s[kAttnTile * kKPad];
    __shared__ __align__(16) uint16_t v_s[kAttnTile * kMgHeadDim];
    __shared__ float    q_s[kAttnMaxG * kMgHeadDim];
    __shared__ float    p_s[kAttnMaxG * kAttnTile];
    __shared__ float    alpha_s[kAttnMaxG];
    __shared__ float    mnew_s[kAttnMaxG];
    __shared__ float    l_s[kAttnMaxG];
    __shared__ int      valid_s[kAttnTile];
    __shared__ const uint32_t* krow_s[kAttnTile];
    __shared__ const uint32_t* vrow_s[kAttnTile];

    const uint32_t s   = blockIdx.x;
    const uint32_t g   = blockIdx.y;
    const uint32_t r   = blockIdx.z;
    const uint32_t tid = threadIdx.x;
    const uint32_t G   = a.q_heads / a.kv_heads;

    int64_t lo = 0, hi = 0, hist = 0;
    attn_range<kPaged>(a, r, &lo, &hi, &hist);
    const int64_t  n_keys = hi > lo ? hi - lo : 0;
    const uint32_t nsplit = a.split != 0 ? mg_attn_num_splits(uint32_t(n_keys)) : 1u;
    if (s >= nsplit) return;  // uniform per block
    const int64_t len  = a.split != 0 ? int64_t(mg_attn_split_len(uint32_t(n_keys))) : n_keys;
    int64_t       s_lo = lo + int64_t(s) * len;
    int64_t       s_hi = s_lo + len;
    if (s_hi > hi) s_hi = hi;
    if (s_lo > hi) s_lo = hi;

    for (uint32_t idx = tid; idx < G * kMgHeadDim; idx += kAttnThreads) {
        const uint32_t h = idx / kMgHeadDim, d = idx % kMgHeadDim;
        q_s[idx]         = bf2f(a.q[uint64_t(r) * a.q_heads * kMgHeadDim + uint64_t(g * G + h) * kMgHeadDim + d]);
    }
    float m_reg = -INFINITY, l_reg = 0.0f;  // owned by threads tid < G
    float acc[kAttnMaxG];
#pragma unroll
    for (uint32_t h = 0; h < kAttnMaxG; ++h) acc[h] = 0.0f;

    for (int64_t t0 = s_lo; t0 < s_hi; t0 += kAttnTile) {
        __syncthreads();  // previous tile fully consumed (and q_s visible on the first pass)
        // ---- resolve the tile's key rows once (ring / step / page table); nullptr => masked key
        if (tid < kAttnTile) {
            const int64_t   p  = t0 + tid;
            const uint16_t* kr = nullptr;
            const uint16_t* vr = nullptr;
            if (p < s_hi) {
                kr = key_row<kPaged>(a, p, hist, g, false);
                vr = key_row<kPaged>(a, p, hist, g, true);
            }
            const bool ok = kr != nullptr && vr != nullptr;
            krow_s[tid]   = ok ? reinterpret_cast<const uint32_t*>(kr) : nullptr;
            vrow_s[tid]   = ok ? reinterpret_cast<const uint32_t*>(vr) : nullptr;
            valid_s[tid]  = ok ? 1 : 0;
        }
        __syncthreads();
        // ---- load K (padded, uint32 pairs) and V tiles (4-byte loads, rows 4-byte aligned); zero masked keys
        for (uint32_t idx = tid; idx < kAttnTile * 64u; idx += kAttnThreads) {
            const uint32_t  j  = idx >> 6, wd = idx & 63u;
            const uint32_t* kr = krow_s[j];
            const uint32_t* vr = vrow_s[j];
            uint32_t        kw = 0u, vw = 0u;
            if (kr != nullptr) {
                kw = kr[wd];
                vw = vr[wd];
            }
            k_s[j * kKPad + wd]                           = kw;
            reinterpret_cast<uint32_t*>(v_s)[j * 64u + wd] = vw;
        }
        __syncthreads();
        // ---- scores: thread -> key j = lane, heads h = warp + 4 i (i < 4); dot over d = 0..127 in order
        {
            const uint32_t j = tid & 31u;
#pragma unroll
            for (uint32_t i = 0; i < kAttnMaxG / 4u; ++i) {
                const uint32_t h = (tid >> 5) + 4u * i;
                if (h < G) {
                    float dot = 0.0f;
                    for (uint32_t wd = 0; wd < 64u; ++wd) {
                        const uint32_t kw = k_s[j * kKPad + wd];
                        dot = __fmaf_rn(q_s[h * kMgHeadDim + 2u * wd], __uint_as_float(kw << 16), dot);
                        dot = __fmaf_rn(q_s[h * kMgHeadDim + 2u * wd + 1u], __uint_as_float(kw & 0xFFFF0000u), dot);
                    }
                    p_s[h * kAttnTile + j] = valid_s[j] != 0 ? __fmul_rn(dot, a.scale) : -INFINITY;
                }
            }
        }
        __syncthreads();
        // ---- per-head running max (sequential over the tile)
        if (tid < G) {
            float tmax = -INFINITY;
            for (uint32_t j = 0; j < kAttnTile; ++j) tmax = fmaxf(tmax, p_s[tid * kAttnTile + j]);
            const float m_new = fmaxf(m_reg, tmax);
            float       alpha = 1.0f;
            if (m_new != -INFINITY) alpha = (m_reg == -INFINITY) ? 0.0f : expf(__fsub_rn(m_reg, m_new));
            alpha_s[tid] = alpha;
            mnew_s[tid]  = m_new;
            m_reg        = m_new;
        }
        __syncthreads();
        // ---- probabilities (each thread its own 4 scores)
        {
            const uint32_t j = tid & 31u;
#pragma unroll
            for (uint32_t i = 0; i < kAttnMaxG / 4u; ++i) {
                const uint32_t h = (tid >> 5) + 4u * i;
                if (h < G) {
                    const float sc = p_s[h * kAttnTile + j];
                    const float mn = mnew_s[h];
                    p_s[h * kAttnTile + j] = (sc == -INFINITY || mn == -INFINITY) ? 0.0f : expf(__fsub_rn(sc, mn));
                }
            }
        }
        __syncthreads();
        // ---- l update (sequential) and o update (thread d)
        if (tid < G) {
            float ts = 0.0f;
            for (uint32_t j = 0; j < kAttnTile; ++j) ts = __fadd_rn(ts, p_s[tid * kAttnTile + j]);
            l_reg = __fadd_rn(__fmul_rn(l_reg, alpha_s[tid]), ts);
        }
#pragma unroll
        for (uint32_t h = 0; h < kAttnMaxG; ++h) {
            if (h < G) {
                float o = __fmul_rn(acc[h], alpha_s[h]);
                for (uint32_t j = 0; j < kAttnTile; ++j)
                    o = __fmaf_rn(p_s[h * kAttnTile + j], bf2f(v_s[j * kMgHeadDim + tid]), o);
                acc[h] = o;
            }
        }
    }
    if (tid < G) l_s[tid] = l_reg;
    if (tid < G) mnew_s[tid] = m_reg;
    __syncthreads();
    if (a.split != 0) {
        for (uint32_t h = 0; h < G; ++h) {
            float* part = a.partial + part_off(r, g * G + h, s, a.q_heads);
            if (tid == 0u) {
                part[0] = mnew_s[h];
                part[1] = l_s[h];
            }
        }
#pragma unroll
        for (uint32_t h = 0; h < kAttnMaxG; ++h)
            if (h < G) a.partial[part_off(r, g * G + h, s, a.q_heads) + 2u + tid] = acc[h];
        return;
    }
#pragma unroll
    for (uint32_t h = 0; h < kAttnMaxG; ++h) {
        if (h < G) {
            const float l = l_s[h];
            const float o = l > 0.0f ? __fdiv_rn(acc[h], l) : 0.0f;
            a.out[uint64_t(r) * a.q_heads * kMgHeadDim + uint64_t(g * G + h) * kMgHeadDim + tid] = f2bf(o);
        }
    }
}

// Split combine: grid (q_heads, rows), 128 threads. Splits merged in index order.
template <bool kPaged>
__global__ void mg_attn_combine_kernel(AttnArgs a) {
    const uint32_t hq = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
    int64_t        lo = 0, hi = 0, hist = 0;
    attn_range<kPaged>(a, r, &lo, &hi, &hist);
    const int64_t  n_keys = hi > lo ? hi - lo : 0;
    const uint32_t nsplit = mg_attn_num_splits(uint32_t(n_keys));
    float          M      = -INFINITY;
    for (uint32_t s = 0; s < nsplit; ++s) M = fmaxf(M, a.partial[part_off(r, hq, s, a.q_heads)]);
    float L = 0.0f, o = 0.0f;
    if (n_keys > 0 && M != -INFINITY) {
        for (uint32_t s = 0; s < nsplit; ++s) {
            const float* part = a.partial + part_off(r, hq, s, a.q_heads);
            const float  ms   = part[0];
            if (ms == -INFINITY) continue;
            const float w = expf(__fsub_rn(ms, M));
            L             = __fmaf_rn(part[1], w, L);
            o             = __fmaf_rn(part[2u + d], w, o);
        }
    }
    const float y = L > 0.0f ? __fdiv_rn(o, L) : 0.0f;
    a.out[uint64_t(r) * a.q_heads * kMgHeadDim + uint64_t(hq) * kMgHeadDim + d] = f2bf(y);
}

// =====================================================================================================================
// 4. Elementwise
// =====================================================================================================================
__device__ __forceinline__ float sigmoid_exact(float g) { return __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-g))); }

__global__ void mg_attn_gate_kernel(const uint16_t* attn, const uint16_t* gate, uint16_t* out, uint64_t n) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += uint64_t(gridDim.x) * blockDim.x)
        out[i] = f2bf(__fmul_rn(bf2f(attn[i]), sigmoid_exact(bf2f(gate[i]))));
}

__global__ void mg_swiglu_kernel(const uint16_t* gate, const uint16_t* up, uint16_t* out, uint64_t n) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += uint64_t(gridDim.x) * blockDim.x) {
        const float g = bf2f(gate[i]);
        out[i]        = f2bf(__fmul_rn(__fmul_rn(g, sigmoid_exact(g)), bf2f(up[i])));
    }
}

__global__ void mg_residual_add_kernel(const uint16_t* a, const void* b, int b_f32, uint16_t* out, uint64_t n) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += uint64_t(gridDim.x) * blockDim.x) {
        const float bv = b_f32 != 0 ? static_cast<const float*>(b)[i] : bf2f(static_cast<const uint16_t*>(b)[i]);
        out[i]         = f2bf(__fadd_rn(bf2f(a[i]), bv));
    }
}

__global__ void mg_logit_softcap_kernel(const void* in, int in_f32, float* out, uint64_t n, float mult, float cap) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += uint64_t(gridDim.x) * blockDim.x) {
        const float x = in_f32 != 0 ? static_cast<const float*>(in)[i] : bf2f(static_cast<const uint16_t*>(in)[i]);
        out[i]        = __fmul_rn(cap, tanhf(__fdiv_rn(__fmul_rn(x, mult), cap)));
    }
}

// =====================================================================================================================
// 5. Argmax (block of 256 per row; total order => any reduction tree gives the same answer)
// =====================================================================================================================
constexpr uint32_t kArgThreads = 256;
constexpr int32_t  kNoId       = 0x7FFFFFFF;

__device__ __forceinline__ void arg_take(float vb, int32_t ib, float* va, int32_t* ia) {
    // (vb, ib) replaces (va, ia) iff better; the "none" candidate (-inf, kNoId) loses to every real -inf.
    if (mg_argmax_better(vb, ib, *va, *ia)) {
        *va = vb;
        *ia = ib;
    }
}

__global__ void mg_argmax_kernel(const void* logits, int f32, uint32_t V, uint32_t ld, int32_t vocab_offset,
                                 int32_t* out_ids, float* out_vals) {
    __shared__ float   sv[kArgThreads / 32u];
    __shared__ int32_t si[kArgThreads / 32u];
    const uint32_t     r  = blockIdx.x;
    float              bv = -INFINITY;
    int32_t            bi = kNoId;
    for (uint32_t v = threadIdx.x; v < V; v += kArgThreads) {
        const uint64_t o = uint64_t(r) * ld + v;
        const float    x = f32 != 0 ? static_cast<const float*>(logits)[o] : bf2f(static_cast<const uint16_t*>(logits)[o]);
        if (x != x) continue;  // NaN ignored
        arg_take(x, int32_t(v), &bv, &bi);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float   ov = __shfl_xor_sync(kFull, bv, off);
        const int32_t oi = __shfl_xor_sync(kFull, bi, off);
        arg_take(ov, oi, &bv, &bi);
    }
    if ((threadIdx.x & 31u) == 0u) {
        sv[threadIdx.x >> 5] = bv;
        si[threadIdx.x >> 5] = bi;
    }
    __syncthreads();
    if (threadIdx.x != 0u) return;
    for (uint32_t w = 1; w < kArgThreads / 32u; ++w) arg_take(sv[w], si[w], &bv, &bi);
    if (bi == kNoId) {
        out_ids[r] = vocab_offset;
        if (out_vals != nullptr) out_vals[r] = __uint_as_float(0x7FC00000u);
    } else {
        out_ids[r] = vocab_offset + bi;
        if (out_vals != nullptr) out_vals[r] = bv;
    }
}

// =====================================================================================================================
// 6. NVFP4 GEMV (warp per output, rows-exact)
// =====================================================================================================================
constexpr uint32_t kGemvThreads = 256;

__device__ __forceinline__ void decode8(uint32_t word, float sc, float* wf) {
#pragma unroll
    for (uint32_t b = 0; b < 4u; ++b) {
        const uint32_t byte = (word >> (8u * b)) & 0xFFu;
        wf[2u * b]          = __fmul_rn(e2m1f(byte & 15u), sc);
        wf[2u * b + 1u]     = __fmul_rn(e2m1f(byte >> 4), sc);
    }
}

// Vec path: K % 32 == 0 and 16-byte aligned w / x (rows K * 2 bytes apart); chunk = 32 elements = one uint4.
// Scalar path: any K % 16 == 0; group of 16 elements (8 bytes) per lane step, lane-strided groups.
template <uint32_t RMAX, bool kVec>
__global__ void mg_nvfp4_gemv_kernel(const uint16_t* __restrict__ x, const uint8_t* __restrict__ w,
                                     const uint8_t* __restrict__ sb, float s2, void* out, int out_f32, uint32_t N,
                                     uint32_t K, uint32_t R, uint32_t ldo) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n    = blockIdx.x * (kGemvThreads / 32u) + (threadIdx.x >> 5);
    if (n >= N) return;  // whole warp; no block-level sync below
    float acc[RMAX];
#pragma unroll
    for (uint32_t r = 0; r < RMAX; ++r) acc[r] = 0.0f;
    const uint8_t* srow = sb + uint64_t(n) * (K / 16u);
    if constexpr (kVec) {
        const uint4*   wrow = reinterpret_cast<const uint4*>(w + uint64_t(n) * (K / 2u));
        const uint32_t C    = K / 32u;
        for (uint32_t c = lane; c < C; c += 32u) {
            const uint4 wq = __ldg(wrow + c);
            const float s0 = e4m3f(__ldg(srow + 2u * c));
            const float s1 = e4m3f(__ldg(srow + 2u * c + 1u));
            float       wf[32];
            decode8(wq.x, s0, wf);
            decode8(wq.y, s0, wf + 8);
            decode8(wq.z, s1, wf + 16);
            decode8(wq.w, s1, wf + 24);
#pragma unroll
            for (uint32_t r = 0; r < RMAX; ++r) {
                if (r < R) {
                    const uint4* xr = reinterpret_cast<const uint4*>(x + uint64_t(r) * K + uint64_t(c) * 32u);
                    float        a  = acc[r];
#pragma unroll
                    for (uint32_t q = 0; q < 4u; ++q) {
                        const uint4    xv    = __ldg(xr + q);
                        const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
                        for (uint32_t e = 0; e < 4u; ++e) {
                            a = __fmaf_rn(__uint_as_float(xw[e] << 16), wf[8u * q + 2u * e], a);
                            a = __fmaf_rn(__uint_as_float(xw[e] & 0xFFFF0000u), wf[8u * q + 2u * e + 1u], a);
                        }
                    }
                    acc[r] = a;
                }
            }
        }
    } else {
        const uint8_t* wrow = w + uint64_t(n) * (K / 2u);
        const uint32_t Gn   = K / 16u;
        for (uint32_t gi = lane; gi < Gn; gi += 32u) {
            const float sc = e4m3f(__ldg(srow + gi));
            float       wf[16];
#pragma unroll
            for (uint32_t b = 0; b < 8u; ++b) {
                const uint32_t byte = __ldg(wrow + 8u * gi + b);
                wf[2u * b]          = __fmul_rn(e2m1f(byte & 15u), sc);
                wf[2u * b + 1u]     = __fmul_rn(e2m1f(byte >> 4), sc);
            }
#pragma unroll
            for (uint32_t r = 0; r < RMAX; ++r) {
                if (r < R) {
                    const uint16_t* xr = x + uint64_t(r) * K + uint64_t(gi) * 16u;
                    float           a  = acc[r];
#pragma unroll
                    for (uint32_t e = 0; e < 16u; ++e) a = __fmaf_rn(bf2f(__ldg(xr + e)), wf[e], a);
                    acc[r] = a;
                }
            }
        }
    }
#pragma unroll
    for (uint32_t r = 0; r < RMAX; ++r) {
        if (r < R) {
            const float y = __fmul_rn(warp_sum(acc[r]), s2);
            if (lane == (r & 31u)) {
                const uint64_t o = uint64_t(r) * ldo + n;
                if (out_f32 != 0) static_cast<float*>(out)[o] = y;
                else static_cast<uint16_t*>(out)[o] = f2bf(y);
            }
        }
    }
}

template <uint32_t RMAX>
void launch_gemv(cudaStream_t st, bool vec, const uint16_t* x, const MgNvfp4Weight& w, void* out, int f32,
                 uint32_t R, uint32_t ldo) {
    const dim3 grid(ceil_div(w.n, kGemvThreads / 32u));
    if (vec)
        mg_nvfp4_gemv_kernel<RMAX, true><<<grid, kGemvThreads, 0, st>>>(x, w.w, w.s_block, w.scalar_scale, out, f32,
                                                                       w.n, w.k, R, ldo);
    else
        mg_nvfp4_gemv_kernel<RMAX, false><<<grid, kGemvThreads, 0, st>>>(x, w.w, w.s_block, w.scalar_scale, out, f32,
                                                                        w.n, w.k, R, ldo);
}

// =====================================================================================================================
// Shared host validation
// =====================================================================================================================
Status check_heads(const char* fn, uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim) {
    if (head_dim != kMgHeadDim) return unsupported(fn, "head_dim must be 128");
    if (q_heads == 0u || kv_heads == 0u || q_heads % kv_heads != 0u) return bad(fn, "q_heads % kv_heads != 0 or zero");
    if (q_heads / kv_heads > kAttnMaxG) return unsupported(fn, "q_heads / kv_heads > 16");
    return Status::Ok();
}

Status check_paged(const char* fn, const MgPagedKv& kv) {
    if (kv.kv_dtype == KVDtype::FP4_E2M1_G16) return unsupported(fn, "FP4_E2M1_G16 KV is a reserved hook");
    if (kv.kv_dtype != KVDtype::BF16) return unsupported(fn, "kv_dtype must be BF16");
    if (kv.k_scale != nullptr || kv.v_scale != nullptr) return bad(fn, "BF16 pool takes no k_scale / v_scale");
    if (kv.k_pool == nullptr || kv.v_pool == nullptr || kv.block_table == nullptr) return bad(fn, "null pool / table");
    if (kv.page_tokens == 0u || kv.num_pages == 0u || kv.max_blocks == 0u) return bad(fn, "empty pool geometry");
    return Status::Ok();
}

Status attn_common(const char* fn, cudaStream_t stream, const AttnArgs& a, bool paged, float* partial,
                   uint64_t partial_bytes) {
    const bool split = partial != nullptr;
    if (split && partial_bytes < mg_attn_partial_bytes(a.rows, a.q_heads, kMgHeadDim))
        return bad(fn, "partial_bytes < mg_attn_partial_bytes(rows, q_heads, 128)");
    if (split && !aligned(partial, 4u)) return bad(fn, "partial_f32 must be 4-byte aligned");
    AttnArgs args = a;
    args.partial  = partial;
    args.split    = split ? 1 : 0;
    const dim3 grid(split ? kMgAttnMaxSplits : 1u, a.kv_heads, a.rows);
    if (paged) mg_attn_decode_kernel<true><<<grid, kAttnThreads, 0, stream>>>(args);
    else mg_attn_decode_kernel<false><<<grid, kAttnThreads, 0, stream>>>(args);
    if (split) {
        const dim3 cg(a.q_heads, a.rows);
        if (paged) mg_attn_combine_kernel<true><<<cg, kAttnThreads, 0, stream>>>(args);
        else mg_attn_combine_kernel<false><<<cg, kAttnThreads, 0, stream>>>(args);
    }
    return launch_status(fn);
}

} // namespace

// =====================================================================================================================
// Launchers
// =====================================================================================================================
Status mg_embed_nvfp4_exact(cudaStream_t stream, const int32_t* tokens_i32, const MgNvfp4Weight& embed,
                            uint16_t* out_bf16, uint32_t rows, int32_t vocab_offset, bool apply_embed_norm, float eps) {
    constexpr const char* fn = "mg_embed_nvfp4_exact";
    if (rows == 0u) return Status::Ok();
    if (rows > kMgMaxPrefillRows) return bad(fn, "rows > kMgMaxPrefillRows");
    if (tokens_i32 == nullptr || out_bf16 == nullptr || embed.w == nullptr || embed.s_block == nullptr)
        return bad(fn, "null pointer");
    if (embed.k == 0u || embed.k % 16u != 0u || embed.k > kMgMaxNormDim) return bad(fn, "embed.k must be 16..8192, % 16");
    if (embed.n == 0u) return bad(fn, "embed.n == 0");
    mg_embed_nvfp4_kernel<<<rows, kNormThreads, 0, stream>>>(tokens_i32, embed.w, embed.s_block, embed.scalar_scale,
                                                            embed.n, embed.k, vocab_offset, apply_embed_norm ? 1 : 0,
                                                            eps, out_bf16);
    return launch_status(fn);
}

namespace {
Status norm_check(const char* fn, const void* x, const void* w, const void* out, uint32_t rows, uint32_t dim) {
    if (rows > kMgMaxPrefillRows) return bad(fn, "rows > kMgMaxPrefillRows");
    if (x == nullptr || w == nullptr || out == nullptr) return bad(fn, "null pointer");
    if (dim == 0u || dim > kMgMaxNormDim) return bad(fn, "dim must be 1..8192");
    return Status::Ok();
}
} // namespace

Status mg_centered_rmsnorm_exact(cudaStream_t stream, const uint16_t* x_bf16, const uint16_t* w_bf16,
                                 uint16_t* out_bf16, uint32_t rows, uint32_t dim, float eps) {
    constexpr const char* fn = "mg_centered_rmsnorm_exact";
    if (rows == 0u) return Status::Ok();
    if (Status st = norm_check(fn, x_bf16, w_bf16, out_bf16, rows, dim); !st.ok()) return st;
    mg_rmsnorm_kernel<<<rows, kNormThreads, 0, stream>>>(x_bf16, w_bf16, out_bf16, dim, eps, 2);
    return launch_status(fn);
}

Status mg_centered_rmsnorm_res_add_exact(cudaStream_t stream, const void* x, DType x_dtype, const uint16_t* w_bf16,
                                         uint16_t* h_inout_bf16, uint32_t rows, uint32_t dim, float eps,
                                         const uint16_t* next_w_bf16, uint16_t* next_out_bf16, float next_eps,
                                         bool next_centered) {
    constexpr const char* fn = "mg_centered_rmsnorm_res_add_exact";
    if (rows == 0u) return Status::Ok();
    if (!is_act_dtype(x_dtype)) return unsupported(fn, "x_dtype must be BF16 or F32");
    if (Status st = norm_check(fn, x, w_bf16, h_inout_bf16, rows, dim); !st.ok()) return st;
    if ((next_w_bf16 == nullptr) != (next_out_bf16 == nullptr)) return bad(fn, "next_w / next_out must both be set");
    if (next_out_bf16 != nullptr) {
        const uintptr_t no = reinterpret_cast<uintptr_t>(next_out_bf16), ne = no + uint64_t(rows) * dim * 2u;
        const uintptr_t ho = reinterpret_cast<uintptr_t>(h_inout_bf16), he = ho + uint64_t(rows) * dim * 2u;
        const uintptr_t xo = reinterpret_cast<uintptr_t>(x);
        const uintptr_t xe = xo + uint64_t(rows) * dim * (x_dtype == DType::F32 ? 4u : 2u);
        if ((no < he && ho < ne) || (no < xe && xo < ne)) return bad(fn, "next_out aliases h_inout or x");
    }
    mg_rmsnorm_res_add_kernel<<<rows, kNormThreads, 0, stream>>>(x, x_dtype == DType::F32 ? 1 : 0, w_bf16,
                                                                h_inout_bf16, dim, eps, next_w_bf16, next_out_bf16,
                                                                next_eps, next_centered ? 2 : 1);
    return launch_status(fn);
}

Status mg_rmsnorm_exact(cudaStream_t stream, const uint16_t* x_bf16, const uint16_t* w_bf16, uint16_t* out_bf16,
                        uint32_t rows, uint32_t dim, float eps) {
    constexpr const char* fn = "mg_rmsnorm_exact";
    if (rows == 0u) return Status::Ok();
    if (Status st = norm_check(fn, x_bf16, w_bf16, out_bf16, rows, dim); !st.ok()) return st;
    mg_rmsnorm_kernel<<<rows, kNormThreads, 0, stream>>>(x_bf16, w_bf16, out_bf16, dim, eps, 1);
    return launch_status(fn);
}

namespace {

// Shared argument checks of the two QK norm + RoPE launchers.
Status qk_rope_check(const char* fn, const uint16_t* q_in_bf16, const uint16_t* k_in_bf16, const uint16_t* q_out_bf16,
                     const uint16_t* k_out_bf16, const float* inv_freq_f32, uint32_t rows, uint32_t q_heads,
                     uint32_t kv_heads, uint32_t head_dim, const MgStepMetaDev* d_meta, int32_t pos0,
                     bool apply_rope) {
    if (rows > (d_meta != nullptr ? kMgMaxRows : kMgMaxPrefillRows)) return bad(fn, "rows over limit");
    if (head_dim != kMgHeadDim) return unsupported(fn, "head_dim must be 128");
    if (q_heads + kv_heads == 0u || q_heads + kv_heads > 65535u) return bad(fn, "bad head counts");
    if ((q_heads != 0u && (q_in_bf16 == nullptr || q_out_bf16 == nullptr)) ||
        (kv_heads != 0u && (k_in_bf16 == nullptr || k_out_bf16 == nullptr)))
        return bad(fn, "null q / k pointer");
    if (apply_rope && inv_freq_f32 == nullptr) return bad(fn, "apply_rope needs inv_freq_f32");
    if (d_meta == nullptr && apply_rope && int64_t(pos0) + rows - 1 > INT32_MAX) return bad(fn, "pos0 + rows overflow");
    return Status::Ok();
}

}  // namespace

Status mg_qk_norm_rope_exact(cudaStream_t stream, const uint16_t* q_in_bf16, const uint16_t* k_in_bf16,
                             uint16_t* q_out_bf16, uint16_t* k_out_bf16, const float* inv_freq_f32, uint32_t rows,
                             uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim, const MgStepMetaDev* d_meta,
                             int32_t pos0, bool apply_rope, float q_scale, float k_scale, float eps) {
    constexpr const char* fn = "mg_qk_norm_rope_exact";
    if (rows == 0u) return Status::Ok();
    if (Status st = qk_rope_check(fn, q_in_bf16, k_in_bf16, q_out_bf16, k_out_bf16, inv_freq_f32, rows, q_heads,
                                  kv_heads, head_dim, d_meta, pos0, apply_rope);
        !st.ok())
        return st;
    const dim3 grid(rows, q_heads + kv_heads);
    mg_qk_norm_rope_kernel<<<grid, 64, 0, stream>>>(q_in_bf16, k_in_bf16, q_out_bf16, k_out_bf16, inv_freq_f32,
                                                   q_heads, kv_heads, d_meta, pos0, apply_rope ? 1 : 0, q_scale,
                                                   k_scale, eps);
    return launch_status(fn);
}

Status mg_qk_norm_rope_rows_exact(cudaStream_t stream, const uint16_t* q_in_bf16, const uint16_t* k_in_bf16,
                             uint16_t* q_out_bf16, uint16_t* k_out_bf16, const float* inv_freq_f32, uint32_t rows,
                             uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim, const MgStepMetaDev* d_meta,
                             int32_t pos0, bool apply_rope, float q_scale, float k_scale, float eps) {
    constexpr const char* fn = "mg_qk_norm_rope_rows_exact";
    if (rows == 0u) return Status::Ok();
    if (Status st = qk_rope_check(fn, q_in_bf16, k_in_bf16, q_out_bf16, k_out_bf16, inv_freq_f32, rows, q_heads,
                                  kv_heads, head_dim, d_meta, pos0, apply_rope);
        !st.ok())
        return st;
    mg_qk_norm_rope_rows_kernel<<<rows, kQkRowThreads, 0, stream>>>(q_in_bf16, k_in_bf16, q_out_bf16, k_out_bf16,
                                                                    inv_freq_f32, q_heads, kv_heads, d_meta, pos0,
                                                                    apply_rope ? 1 : 0, q_scale, k_scale, eps);
    return launch_status(fn);
}

Status mg_swa_kv_write_exact(cudaStream_t stream, const uint16_t* k_step_bf16, const uint16_t* v_step_bf16,
                             uint16_t* k_ring_bf16, uint16_t* v_ring_bf16, uint32_t rows, uint32_t kv_heads,
                             uint32_t head_dim, uint32_t ring_cap, const MgStepMetaDev* d_meta, int32_t pos0) {
    constexpr const char* fn = "mg_swa_kv_write_exact";
    if (rows == 0u) return Status::Ok();
    if (rows > (d_meta != nullptr ? kMgMaxRows : kMgMaxPrefillRows)) return bad(fn, "rows over limit");
    if (head_dim != kMgHeadDim) return unsupported(fn, "head_dim must be 128");
    if (kv_heads == 0u || ring_cap == 0u) return bad(fn, "kv_heads / ring_cap == 0");
    if (k_step_bf16 == nullptr || v_step_bf16 == nullptr || k_ring_bf16 == nullptr || v_ring_bf16 == nullptr)
        return bad(fn, "null pointer");
    const uint32_t width = kv_heads * kMgHeadDim;
    mg_swa_kv_write_kernel<<<grid_1d(uint64_t(rows) * width, 256u), 256u, 0, stream>>>(
        k_step_bf16, v_step_bf16, k_ring_bf16, v_ring_bf16, rows, width, ring_cap, d_meta, pos0);
    return launch_status(fn);
}

Status mg_swa_attn_exact(cudaStream_t stream, const uint16_t* q_bf16, const uint16_t* k_step_bf16,
                         const uint16_t* v_step_bf16, const uint16_t* k_ring_bf16, const uint16_t* v_ring_bf16,
                         uint16_t* out_bf16, float* partial_f32, uint64_t partial_bytes, uint32_t rows,
                         uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim, uint32_t ring_cap, uint32_t window,
                         const MgStepMetaDev* d_meta, int32_t pos0, float softmax_scale) {
    constexpr const char* fn = "mg_swa_attn_exact";
    if (rows == 0u) return Status::Ok();
    if (rows > kMgMaxRows) return bad(fn, "rows > 16");
    if (Status st = check_heads(fn, q_heads, kv_heads, head_dim); !st.ok()) return st;
    if (q_bf16 == nullptr || k_step_bf16 == nullptr || v_step_bf16 == nullptr || k_ring_bf16 == nullptr ||
        v_ring_bf16 == nullptr || out_bf16 == nullptr)
        return bad(fn, "null pointer");
    if (ring_cap == 0u || ring_cap < window) return bad(fn, "ring_cap must be >= window and > 0");
    if (!aligned(k_step_bf16, 4u) || !aligned(v_step_bf16, 4u) || !aligned(k_ring_bf16, 4u) ||
        !aligned(v_ring_bf16, 4u))
        return bad(fn, "K / V pointers must be 4-byte aligned");
    AttnArgs a{};
    a.q = q_bf16;
    a.k_step = k_step_bf16;
    a.v_step = v_step_bf16;
    a.k_ring = k_ring_bf16;
    a.v_ring = v_ring_bf16;
    a.out = out_bf16;
    a.meta = d_meta;
    a.pos0 = pos0;
    a.rows = rows;
    a.q_heads = q_heads;
    a.kv_heads = kv_heads;
    a.ring_cap = ring_cap;
    a.window = window;
    a.scale = softmax_scale;
    return attn_common(fn, stream, a, false, partial_f32, partial_bytes);
}

Status mg_paged_kv_write_exact(cudaStream_t stream, const uint16_t* k_step_bf16, const uint16_t* v_step_bf16,
                               const MgPagedKv& kv, uint32_t rows, uint32_t kv_heads, uint32_t head_dim,
                               const MgStepMetaDev* d_meta, int32_t pos0) {
    constexpr const char* fn = "mg_paged_kv_write_exact";
    if (rows == 0u) return Status::Ok();
    if (rows > (d_meta != nullptr ? kMgMaxRows : kMgMaxPrefillRows)) return bad(fn, "rows over limit");
    if (head_dim != kMgHeadDim) return unsupported(fn, "head_dim must be 128");
    if (kv_heads == 0u) return bad(fn, "kv_heads == 0");
    if (Status st = check_paged(fn, kv); !st.ok()) return st;
    if (k_step_bf16 == nullptr || v_step_bf16 == nullptr) return bad(fn, "null pointer");
    const uint32_t width = kv_heads * kMgHeadDim;
    mg_paged_kv_write_kernel<<<grid_1d(uint64_t(rows) * width, 256u), 256u, 0, stream>>>(k_step_bf16, v_step_bf16, kv,
                                                                                        rows, width, d_meta, pos0);
    return launch_status(fn);
}

Status mg_full_attn_exact(cudaStream_t stream, const uint16_t* q_bf16, const MgPagedKv& kv, uint16_t* out_bf16,
                          float* partial_f32, uint64_t partial_bytes, uint32_t rows, uint32_t q_heads,
                          uint32_t kv_heads, uint32_t head_dim, const MgStepMetaDev* d_meta, int32_t pos0,
                          float softmax_scale) {
    constexpr const char* fn = "mg_full_attn_exact";
    if (rows == 0u) return Status::Ok();
    if (rows > kMgMaxRows) return bad(fn, "rows > 16");
    if (Status st = check_heads(fn, q_heads, kv_heads, head_dim); !st.ok()) return st;
    if (Status st = check_paged(fn, kv); !st.ok()) return st;
    if (q_bf16 == nullptr || out_bf16 == nullptr) return bad(fn, "null pointer");
    if (!aligned(kv.k_pool, 4u) || !aligned(kv.v_pool, 4u)) return bad(fn, "K / V pools must be 4-byte aligned");
    AttnArgs a{};
    a.q = q_bf16;
    a.kv = kv;
    a.out = out_bf16;
    a.meta = d_meta;
    a.pos0 = pos0;
    a.rows = rows;
    a.q_heads = q_heads;
    a.kv_heads = kv_heads;
    a.ring_cap = 1u;
    a.window = 0u;
    a.scale = softmax_scale;
    return attn_common(fn, stream, a, true, partial_f32, partial_bytes);
}

Status mg_attn_gate_exact(cudaStream_t stream, const uint16_t* attn_bf16, const uint16_t* gate_bf16,
                          uint16_t* out_bf16, uint32_t rows, uint32_t dim) {
    constexpr const char* fn = "mg_attn_gate_exact";
    if (rows == 0u || dim == 0u) return Status::Ok();
    if (rows > kMgMaxPrefillRows) return bad(fn, "rows > kMgMaxPrefillRows");
    if (attn_bf16 == nullptr || gate_bf16 == nullptr || out_bf16 == nullptr) return bad(fn, "null pointer");
    const uint64_t n = uint64_t(rows) * dim;
    mg_attn_gate_kernel<<<grid_1d(n, 256u), 256u, 0, stream>>>(attn_bf16, gate_bf16, out_bf16, n);
    return launch_status(fn);
}

Status mg_swiglu_exact(cudaStream_t stream, const uint16_t* gate_bf16, const uint16_t* up_bf16, uint16_t* out_bf16,
                       uint32_t rows, uint32_t inter_dim) {
    constexpr const char* fn = "mg_swiglu_exact";
    if (rows == 0u || inter_dim == 0u) return Status::Ok();
    if (rows > kMgMaxPrefillRows) return bad(fn, "rows > kMgMaxPrefillRows");
    if (gate_bf16 == nullptr || up_bf16 == nullptr || out_bf16 == nullptr) return bad(fn, "null pointer");
    const uint64_t n = uint64_t(rows) * inter_dim;
    mg_swiglu_kernel<<<grid_1d(n, 256u), 256u, 0, stream>>>(gate_bf16, up_bf16, out_bf16, n);
    return launch_status(fn);
}

Status mg_nvfp4_gemv_exact(cudaStream_t stream, const uint16_t* x_bf16, const MgNvfp4Weight& w, void* out,
                           DType out_dtype, uint32_t rows, uint32_t ldo) {
    constexpr const char* fn = "mg_nvfp4_gemv_exact";
    if (rows == 0u) return Status::Ok();
    if (rows > kMgMaxRows) return bad(fn, "rows > 16");
    if (!is_act_dtype(out_dtype)) return unsupported(fn, "out_dtype must be BF16 or F32");
    if (x_bf16 == nullptr || out == nullptr || w.w == nullptr || w.s_block == nullptr) return bad(fn, "null pointer");
    if (w.n == 0u || w.k == 0u || w.k % 16u != 0u) return bad(fn, "w.n == 0 or w.k % 16 != 0");
    if (ldo == 0u) ldo = w.n;
    if (ldo < w.n) return bad(fn, "ldo < w.n");
    const uint64_t es = out_dtype == DType::F32 ? 4u : 2u;
    {
        const uintptr_t xo = reinterpret_cast<uintptr_t>(x_bf16), xe = xo + uint64_t(rows) * w.k * 2u;
        const uintptr_t oo = reinterpret_cast<uintptr_t>(out), oe = oo + (uint64_t(rows - 1u) * ldo + w.n) * es;
        if (oo < xe && xo < oe) return bad(fn, "out aliases x");
    }
    const bool vec = w.k % 32u == 0u && aligned(x_bf16, 16u) && aligned(w.w, 16u);
    const int  f32 = out_dtype == DType::F32 ? 1 : 0;
    if (rows == 1u) launch_gemv<1>(stream, vec, x_bf16, w, out, f32, rows, ldo);
    else if (rows <= 2u) launch_gemv<2>(stream, vec, x_bf16, w, out, f32, rows, ldo);
    else if (rows <= 4u) launch_gemv<4>(stream, vec, x_bf16, w, out, f32, rows, ldo);
    else if (rows <= 8u) launch_gemv<8>(stream, vec, x_bf16, w, out, f32, rows, ldo);
    else launch_gemv<16>(stream, vec, x_bf16, w, out, f32, rows, ldo);
    return launch_status(fn);
}

Status mg_logit_softcap_exact(cudaStream_t stream, const void* logits_in, DType in_dtype, float* out_f32,
                              uint32_t rows, uint32_t vocab_local, float mult, float cap) {
    constexpr const char* fn = "mg_logit_softcap_exact";
    if (rows == 0u || vocab_local == 0u) return Status::Ok();
    if (rows > kMgMaxPrefillRows) return bad(fn, "rows > kMgMaxPrefillRows");
    if (!is_act_dtype(in_dtype)) return unsupported(fn, "in_dtype must be BF16 or F32");
    if (logits_in == nullptr || out_f32 == nullptr) return bad(fn, "null pointer");
    if (!(cap > 0.0f)) return bad(fn, "cap must be > 0");
    if (in_dtype == DType::BF16) {
        const uintptr_t io = reinterpret_cast<uintptr_t>(logits_in), ie = io + uint64_t(rows) * vocab_local * 2u;
        const uintptr_t oo = reinterpret_cast<uintptr_t>(out_f32), oe = oo + uint64_t(rows) * vocab_local * 4u;
        if (oo < ie && io < oe) return bad(fn, "F32 out may only alias an F32 input");
    }
    const uint64_t n = uint64_t(rows) * vocab_local;
    mg_logit_softcap_kernel<<<grid_1d(n, 256u), 256u, 0, stream>>>(logits_in, in_dtype == DType::F32 ? 1 : 0, out_f32,
                                                                  n, mult, cap);
    return launch_status(fn);
}

Status mg_argmax_exact(cudaStream_t stream, const void* logits, DType dtype, int32_t* out_ids_i32, float* out_vals_f32,
                       uint32_t rows, uint32_t vocab_local, int32_t vocab_offset, uint32_t ld) {
    constexpr const char* fn = "mg_argmax_exact";
    if (rows == 0u) return Status::Ok();
    if (rows > kMgMaxPrefillRows) return bad(fn, "rows > kMgMaxPrefillRows");
    if (!is_act_dtype(dtype)) return unsupported(fn, "dtype must be BF16 or F32");
    if (logits == nullptr || out_ids_i32 == nullptr) return bad(fn, "null pointer");
    if (vocab_local == 0u || vocab_local > uint32_t(INT32_MAX) - 1u) return bad(fn, "bad vocab_local");
    if (ld == 0u) ld = vocab_local;
    if (ld < vocab_local) return bad(fn, "ld < vocab_local");
    mg_argmax_kernel<<<rows, kArgThreads, 0, stream>>>(logits, dtype == DType::F32 ? 1 : 0, vocab_local, ld,
                                                      vocab_offset, out_ids_i32, out_vals_f32);
    return launch_status(fn);
}

Status mg_residual_add_exact(cudaStream_t stream, const uint16_t* a_bf16, const void* b, DType b_dtype,
                             uint16_t* out_bf16, uint32_t rows, uint32_t dim) {
    constexpr const char* fn = "mg_residual_add_exact";
    if (rows == 0u || dim == 0u) return Status::Ok();
    if (rows > kMgMaxPrefillRows) return bad(fn, "rows > kMgMaxPrefillRows");
    if (!is_act_dtype(b_dtype)) return unsupported(fn, "b_dtype must be BF16 or F32");
    if (a_bf16 == nullptr || b == nullptr || out_bf16 == nullptr) return bad(fn, "null pointer");
    if (b_dtype == DType::F32) {
        const uintptr_t bo = reinterpret_cast<uintptr_t>(b), be = bo + uint64_t(rows) * dim * 4u;
        const uintptr_t oo = reinterpret_cast<uintptr_t>(out_bf16), oe = oo + uint64_t(rows) * dim * 2u;
        if (oo < be && bo < oe) return bad(fn, "BF16 out may not alias an F32 b");
    }
    const uint64_t n = uint64_t(rows) * dim;
    mg_residual_add_kernel<<<grid_1d(n, 256u), 256u, 0, stream>>>(a_bf16, b, b_dtype == DType::F32 ? 1 : 0, out_bf16,
                                                                 n);
    return launch_status(fn);
}

Status mg_kernel_attrs_for_test(uint32_t* max_local_bytes, uint32_t* max_regs, uint32_t* num_kernels) {
    if (max_local_bytes == nullptr || max_regs == nullptr || num_kernels == nullptr)
        return bad("mg_kernel_attrs_for_test", "null out");
    const void* fns[64] = {
        reinterpret_cast<const void*>(&mg_embed_nvfp4_kernel),
        reinterpret_cast<const void*>(&mg_rmsnorm_kernel),
        reinterpret_cast<const void*>(&mg_rmsnorm_res_add_kernel),
        reinterpret_cast<const void*>(&mg_qk_norm_rope_kernel),
        reinterpret_cast<const void*>(&mg_qk_norm_rope_rows_kernel),
        reinterpret_cast<const void*>(&mg_swa_kv_write_kernel),
        reinterpret_cast<const void*>(&mg_paged_kv_write_kernel),
        reinterpret_cast<const void*>(&mg_attn_decode_kernel<false>),
        reinterpret_cast<const void*>(&mg_attn_decode_kernel<true>),
        reinterpret_cast<const void*>(&mg_attn_combine_kernel<false>),
        reinterpret_cast<const void*>(&mg_attn_combine_kernel<true>),
        reinterpret_cast<const void*>(&mg_attn_gate_kernel),
        reinterpret_cast<const void*>(&mg_swiglu_kernel),
        reinterpret_cast<const void*>(&mg_residual_add_kernel),
        reinterpret_cast<const void*>(&mg_logit_softcap_kernel),
        reinterpret_cast<const void*>(&mg_argmax_kernel),
        reinterpret_cast<const void*>(&mg_nvfp4_gemv_kernel<1, true>),
        reinterpret_cast<const void*>(&mg_nvfp4_gemv_kernel<2, true>),
        reinterpret_cast<const void*>(&mg_nvfp4_gemv_kernel<4, true>),
        reinterpret_cast<const void*>(&mg_nvfp4_gemv_kernel<8, true>),
        reinterpret_cast<const void*>(&mg_nvfp4_gemv_kernel<16, true>),
        reinterpret_cast<const void*>(&mg_nvfp4_gemv_kernel<1, false>),
        reinterpret_cast<const void*>(&mg_nvfp4_gemv_kernel<2, false>),
        reinterpret_cast<const void*>(&mg_nvfp4_gemv_kernel<4, false>),
        reinterpret_cast<const void*>(&mg_nvfp4_gemv_kernel<8, false>),
        reinterpret_cast<const void*>(&mg_nvfp4_gemv_kernel<16, false>),
    };
    uint32_t count = 26u;
    count += detail::mg_mma_kernel_fns(fns + count, 64u - count);
    uint32_t mx_lb = 0u, mx_regs = 0u;
    for (uint32_t i = 0; i < count; ++i) {
        cudaFuncAttributes fa{};
        const cudaError_t  e = cudaFuncGetAttributes(&fa, fns[i]);
        if (e != cudaSuccess) {
            (void)cudaGetLastError();
            return Status::Err(ErrorCode::BackendError, std::string("mg_kernel_attrs_for_test: ") + cudaGetErrorString(e));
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
