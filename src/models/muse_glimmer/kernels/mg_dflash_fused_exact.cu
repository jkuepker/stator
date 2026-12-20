// src/models/muse_glimmer/kernels/mg_dflash_fused_exact.cu — Muse-Glimmer DFlash-2 drafter fused conv / norm kernels,
// IEEE-strict (sm_121a). Contract: mg_dflash_fused_exact.hpp.
//
// Compiled WITHOUT fast math (CMake filename rule: `_exact` => --ftz=false --prec-div=true --prec-sqrt=true). Every
// rounding step is an explicit round-to-nearest intrinsic (never contracted / re-associated), copied operation for
// operation from mg_dflash_exact.cu (mg_df_dyn_conv_kernel, mg_df_linear_bf16_kernel) and mg_exact.cu
// (mg_rmsnorm_kernel: row_sumsq / block_sum256 / rms_inv / norm_apply mode 1). No tcgen05 / TMEM; every per-thread array
// is indexed by compile-time-unrolled indices only (incl. the Wave G10c conv1 load batches: 7 x 16 + 32 registers at
// most) => mg_df_fused_kernel_attrs_for_test expects localSizeBytes == 0.

#include "mg_dflash_fused_exact.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <string>

namespace stator::muse_glimmer::kernels {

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
// Byte ranges [a, a + an) and [b, b + bn) overlap.
bool overlap(const void* a, uint64_t an, const void* b, uint64_t bn) noexcept {
    const uintptr_t x = reinterpret_cast<uintptr_t>(a);
    const uintptr_t y = reinterpret_cast<uintptr_t>(b);
    return an > 0u && bn > 0u && x < y + bn && y < x + an;
}

// =====================================================================================================================
// Device helpers (== mg_dflash_exact.cu / mg_exact.cu)
// =====================================================================================================================
constexpr uint32_t kFull    = 0xFFFFFFFFu;
constexpr uint32_t kThreads = 256;  // both kernels (== kNormThreads / kLinThreads)
constexpr uint32_t kRmax    = 16;   // rows of the fused projection (== kLinRmax)

__device__ __forceinline__ float bf2f(uint32_t b) { return __uint_as_float((b & 0xFFFFu) << 16); }

// IEEE RNE float -> BF16 (NaN kept NaN and quietened).
__device__ __forceinline__ uint16_t f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16) | 0x40u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = __fadd_rn(v, __shfl_xor_sync(kFull, v, off));
    return v;
}

// == mg_exact.cu block_sum256 (identical bits in every thread; `red` [8] shared).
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

// == mg_exact.cu rms_inv.
__device__ __forceinline__ float rms_inv(float ss, uint32_t dim, float eps) {
    return __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(ss, float(dim)), eps)));
}

// x element as the BF16 value the TP = 1 path would hold (== mg_dflash_exact.cu conv_x), from its raw loaded bits
// (F32 bits when x_f32, else the BF16 bits zero-extended).
__device__ __forceinline__ float conv_xv(uint32_t raw, int x_f32) {
    return x_f32 != 0 ? bf2f(f2bf(__uint_as_float(raw))) : bf2f(raw);
}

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

// =====================================================================================================================
// (1) side-1 dynamic conv (+ residual) + standard RMSNorm: grid rows, 256 threads
// =====================================================================================================================
// Wave G10c: latency-batched rewrite (nsys_g9c: 36.3 us / launch at grid 16 = 5.9 GB/s — a scalar loop paying one
// full DRAM latency per element twice, plus a per-element `c / conv_g` divide). Thread tid still owns EXACTLY the
// elements c = tid + 256 s (slot s = 0, 1, ...; s < nslot <= kConvSlots = 32 since H <= 8192) and processes them in
// ascending s, so every per-element value and the per-thread sum-of-squares order are unchanged; the block reduction
// is the same block_sum256. What changed (performance only, every rounding step copied verbatim):
//   * ALL global loads of a kConvBatch (16)-slot batch (x row t, x row t - 1, both base taps, both kp group values,
//     res) are issued before the first FP op of the batch => <= 2 batches (H = 6656: 26 slots) => ~2 DRAM round trips
//     instead of 26; read-only operands (x, kp, base, nw) go through __ldg.
//   * `two` (conv_k == 2 && t > 0) is CTA-uniform and hoisted; the group index uses a shift when conv_g is a power of
//     two (Muse-Glimmer: conv_g 16) and the exact `/` otherwise.
//   * the sum of squares is fused into the conv loop (fma(h, h, acc) on the same bf2f(hb) value in the same slot order
//     as the old separate xs loop); xs (SMEM) is kept only for the norm-apply pass (bounded registers, LOCAL 0).
//   * the norm weights of all slots are prefetched into registers before block_sum256 (latency hidden by its barriers).
constexpr uint32_t kConvBatch = 16u;                       // slots whose loads are in flight together
constexpr uint32_t kConvSlots = kMgMaxNormDim / kThreads;  // 32 slots per thread at H = 8192
static_assert(kConvSlots * kThreads == kMgMaxNormDim && kConvSlots % kConvBatch == 0u, "slot batches tile 8192");

__global__ void mg_df_conv1_rmsnorm_kernel(const void* __restrict__ x, int x_f32, const uint16_t* __restrict__ kp,
                                           const uint16_t* __restrict__ base, uint16_t* __restrict__ res,
                                           const uint16_t* __restrict__ nw, uint16_t* __restrict__ nout, uint32_t H,
                                           uint32_t conv_k, uint32_t G, uint32_t conv_g, float eps) {
    __shared__ float xs[kMgMaxNormDim];
    __shared__ float red[8];
    const uint32_t   t     = blockIdx.x;
    const uint32_t   tid   = threadIdx.x;
    const uint64_t   rowo  = uint64_t(t) * H;
    const uint32_t   nslot = tid < H ? (H - tid + kThreads - 1u) / kThreads : 0u;  // slot s live iff s < nslot
    // side 1 (mg_df_dyn_conv_kernel, res path): tap 0 = kp / base row side * conv_k = conv_k (x row t), tap 1 =
    // conv_k + 1 (x row t - 1, conv_k == 2 && t > 0 only). With conv_k == 1 the tap-1 pointers kr1 / b1 point past the
    // kp row / base taps and are never dereferenced (`two` is false).
    const uint16_t* const kr0  = kp + uint64_t(t) * (2u * conv_k * G) + uint64_t(conv_k) * G;
    const uint16_t* const kr1  = kr0 + G;
    const uint16_t* const b0   = base + uint64_t(conv_k) * H + tid;
    const uint16_t* const b1   = b0 + H;
    uint16_t* const       rrow = res + rowo + tid;
    const bool            two  = conv_k == 2u && t > 0u;  // CTA-uniform
    const bool            pow2 = (conv_g & (conv_g - 1u)) == 0u;
    const uint32_t        gsh  = pow2 ? uint32_t(__ffs(int(conv_g)) - 1) : 0u;
    // x rows t (cur) / t - 1 (prev, only formed when `two`, i.e. t >= 1) at column tid, in the dtype of x.
    const float* const    xf   = x_f32 != 0 ? static_cast<const float*>(x) + rowo + tid : nullptr;
    const uint16_t* const xb   = x_f32 != 0 ? nullptr : static_cast<const uint16_t*>(x) + rowo + tid;
    const float* const    xfp  = (x_f32 != 0 && two) ? xf - H : nullptr;
    const uint16_t* const xbp  = (x_f32 == 0 && two) ? xb - H : nullptr;

    float acc = 0.0f;  // == the old `acc = fma(xs[c], xs[c], acc)` loop, same slot order
#pragma unroll
    for (uint32_t bs = 0u; bs < kConvSlots; bs += kConvBatch) {
        if (bs < nslot) {  // CTA-divergent only in the last partial batch; predicated slots below
            uint32_t xv0[kConvBatch], xv1[kConvBatch], bv0[kConvBatch], bv1[kConvBatch], kv0[kConvBatch],
                kv1[kConvBatch], rv[kConvBatch];
            // ---- issue every load of the batch ----------------------------------------------------------------------
#pragma unroll
            for (uint32_t j = 0u; j < kConvBatch; ++j) {
                const uint32_t s = bs + j;
                xv0[j] = xv1[j] = bv0[j] = bv1[j] = kv0[j] = kv1[j] = rv[j] = 0u;
                if (s < nslot) {
                    const uint32_t c = tid + s * kThreads;
                    const uint32_t g = pow2 ? (c >> gsh) : (c / conv_g);
                    const uint64_t o = uint64_t(s) * kThreads;
                    if (x_f32 != 0) xv0[j] = __float_as_uint(__ldg(xf + o));
                    else xv0[j] = __ldg(xb + o);
                    bv0[j] = __ldg(b0 + o);
                    kv0[j] = __ldg(kr0 + g);
                    rv[j]  = rrow[o];
                    if (two) {
                        if (x_f32 != 0) xv1[j] = __float_as_uint(__ldg(xfp + o));
                        else xv1[j] = __ldg(xbp + o);
                        bv1[j] = __ldg(b1 + o);
                        kv1[j] = __ldg(kr1 + g);
                    }
                }
            }
            // ---- conv + residual (+ sumsq): operation for operation == the scalar kernel ---------------------------
#pragma unroll
            for (uint32_t j = 0u; j < kConvBatch; ++j) {
                const uint32_t s = bs + j;
                if (s < nslot) {
                    const float w0 = __fadd_rn(bf2f(bv0[j]), bf2f(kv0[j]));
                    float       y  = __fmul_rn(w0, conv_xv(xv0[j], x_f32));
                    if (two) {
                        const float w1 = __fadd_rn(bf2f(bv1[j]), bf2f(kv1[j]));
                        y              = __fadd_rn(y, __fmul_rn(w1, conv_xv(xv1[j], x_f32)));
                    }
                    const uint16_t hb = f2bf(__fadd_rn(bf2f(rv[j]), bf2f(f2bf(y))));
                    const float    hf = bf2f(hb);  // == mg_rmsnorm_kernel's staged row (bf2f of the BF16 residual)
                    rrow[uint64_t(s) * kThreads] = hb;
                    xs[tid + s * kThreads]       = hf;
                    acc                          = __fmaf_rn(hf, hf, acc);
                }
            }
        }
    }
    // RMSNorm (mg_rmsnorm_kernel, mode 1): thread tid reads exactly the xs entries it wrote above (no barrier needed
    // before the reads; block_sum256 synchronizes for `red`). nw (shared by every row CTA, L2 resident) is prefetched
    // for all slots so its latency overlaps the reduction.
    uint32_t nwv[kConvSlots];
#pragma unroll
    for (uint32_t s = 0u; s < kConvSlots; ++s) nwv[s] = s < nslot ? uint32_t(__ldg(nw + tid + s * kThreads)) : 0u;
    const float inv = rms_inv(block_sum256(acc, red), H, eps);
#pragma unroll
    for (uint32_t s = 0u; s < kConvSlots; ++s) {
        if (s < nslot) {
            const uint32_t c = tid + s * kThreads;
            nout[rowo + c]   = f2bf(__fmul_rn(__fmul_rn(xs[c], inv), bf2f(nwv[s])));
        }
    }
}

// =====================================================================================================================
// (2) kernel projection (BF16 linear) + side-0 dynamic conv: grid ceil(G / gpb), 256 threads (8 warps)
// =====================================================================================================================
// gpb = groups per CTA = 8 / (2 conv_k) (conv_k 2 => 2, conv_k 1 => 4); warp w -> tap w / gpb (0 .. 2 conv_k - 1),
// group g0 + w % gpb, kp column tap * G + g. Every kp column of the matrix belongs to exactly one warp of one CTA.
__global__ void mg_df_kp_conv0_kernel(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
                                      const uint16_t* __restrict__ base, uint16_t* __restrict__ kp_out,
                                      uint16_t* __restrict__ conv_out, uint32_t R, uint32_t H, uint32_t conv_k,
                                      uint32_t G, uint32_t conv_g) {
    __shared__ float kps[(kThreads / 32u) * kRmax];  // [warp][row] BF16 kp values (as float)
    const uint32_t   lane = threadIdx.x & 31u;
    const uint32_t   warp = threadIdx.x >> 5;
    const uint32_t   gpb  = (kThreads / 32u) / (2u * conv_k);
    const uint32_t   g0   = blockIdx.x * gpb;
    const uint32_t   tap  = warp / gpb;
    const uint32_t   g    = g0 + warp % gpb;
    const uint32_t   kpn  = 2u * conv_k * G;
    if (g < G) {  // warp-uniform
        const uint32_t n = tap * G + g;
        // == mg_df_linear_bf16_kernel for output column n (ldo = kp_n)
        float acc[kRmax];
#pragma unroll
        for (uint32_t r = 0; r < kRmax; ++r) acc[r] = 0.0f;
        const uint4*   wr = reinterpret_cast<const uint4*>(w + uint64_t(n) * H);
        const uint32_t C  = H / 8u;
        for (uint32_t c = lane; c < C; c += 32u) {
            float wf[8];
            unpack8(__ldg(wr + c), wf);
#pragma unroll
            for (uint32_t r = 0; r < kRmax; ++r) {
                if (r < R) {
                    float xf[8];
                    unpack8(__ldg(reinterpret_cast<const uint4*>(x + uint64_t(r) * H) + c), xf);
                    float a = acc[r];
#pragma unroll
                    for (uint32_t e = 0; e < 8u; ++e) a = __fmaf_rn(xf[e], wf[e], a);
                    acc[r] = a;
                }
            }
        }
#pragma unroll
        for (uint32_t r = 0; r < kRmax; ++r) {
            if (r < R) {
                const float s = warp_sum(acc[r]);
                if (lane == 0u) {
                    const uint16_t kb             = f2bf(s);
                    kp_out[uint64_t(r) * kpn + n] = kb;
                    kps[warp * kRmax + r]         = bf2f(kb);
                }
            }
        }
    }
    __syncthreads();
    // side-0 conv of this CTA's groups (mg_df_dyn_conv_kernel, side 0, out path). Tap tp of group g0 + gl lives in
    // warp slot tp * gpb + gl.
    const uint32_t ng  = g0 < G ? (G - g0 < gpb ? G - g0 : gpb) : 0u;
    const uint32_t ne  = ng * conv_g;  // elements per row of this CTA
    const uint32_t c0  = g0 * conv_g;
    const uint32_t tot = R * ne;
    for (uint32_t idx = threadIdx.x; idx < tot; idx += kThreads) {
        const uint32_t t  = idx / ne;
        const uint32_t cl = idx - t * ne;
        const uint32_t c  = c0 + cl;
        const uint32_t gl = cl / conv_g;
        const uint64_t i  = uint64_t(t) * H + c;
        const float    w0 = __fadd_rn(bf2f(base[c]), kps[(0u * gpb + gl) * kRmax + t]);
        float          y  = __fmul_rn(w0, bf2f(x[i]));
        if (conv_k == 2u && t > 0u) {
            const float w1 = __fadd_rn(bf2f(base[uint64_t(1u) * H + c]), kps[(1u * gpb + gl) * kRmax + t]);
            y              = __fadd_rn(y, __fmul_rn(w1, bf2f(x[i - H])));
        }
        conv_out[i] = f2bf(y);
    }
}

} // namespace

// =====================================================================================================================
// Launchers
// =====================================================================================================================
Status mg_df_dyn_conv_side1_rmsnorm_exact(cudaStream_t stream, const void* x_in, DType x_dtype, const uint16_t* kp_bf16,
                                          const uint16_t* base_bf16, uint16_t* res_inout_bf16,
                                          const uint16_t* norm_w_bf16, uint16_t* norm_out_bf16, uint32_t rows,
                                          uint32_t hidden, uint32_t conv_k, uint32_t conv_g, float eps) {
    constexpr const char* fn = "mg_df_dyn_conv_side1_rmsnorm_exact";
    if (rows == 0u) return Status::Ok();
    if (x_dtype != DType::BF16 && x_dtype != DType::F32) return unsupported(fn, "x_dtype must be BF16 or F32");
    if (x_in == nullptr || kp_bf16 == nullptr || base_bf16 == nullptr || res_inout_bf16 == nullptr ||
        norm_w_bf16 == nullptr || norm_out_bf16 == nullptr)
        return bad(fn, "null pointer");
    if (rows > kMgMaxPrefillRows) return bad(fn, "rows > kMgMaxPrefillRows");
    if (conv_k != 1u && conv_k != 2u) return unsupported(fn, "conv_k must be 1 or 2");
    if (hidden == 0u || conv_g == 0u || (hidden % conv_g) != 0u) return bad(fn, "hidden % conv_g != 0");
    if (hidden > kMgMaxNormDim) return unsupported(fn, "hidden > 8192");
    const uint32_t G     = hidden / conv_g;
    const uint64_t bytes = uint64_t(rows) * hidden * 2u;
    const uint64_t xb    = bytes * (x_dtype == DType::F32 ? 2u : 1u);
    const uint64_t kpb   = uint64_t(rows) * 2u * conv_k * G * 2u;
    const uint64_t baseb = uint64_t(2u * conv_k) * hidden * 2u;
    const uint64_t nwb   = uint64_t(hidden) * 2u;
    if (overlap(x_in, xb, res_inout_bf16, bytes) || overlap(x_in, xb, norm_out_bf16, bytes))
        return bad(fn, "x must not alias res_inout / norm_out");
    if (overlap(norm_out_bf16, bytes, res_inout_bf16, bytes) || overlap(norm_out_bf16, bytes, kp_bf16, kpb))
        return bad(fn, "norm_out must not alias res_inout / kp");
    if (overlap(kp_bf16, kpb, res_inout_bf16, bytes) || overlap(base_bf16, baseb, res_inout_bf16, bytes) ||
        overlap(norm_w_bf16, nwb, res_inout_bf16, bytes) || overlap(base_bf16, baseb, norm_out_bf16, bytes) ||
        overlap(norm_w_bf16, nwb, norm_out_bf16, bytes))
        return bad(fn, "kp / base / norm_w must not alias res_inout / norm_out");
    mg_df_conv1_rmsnorm_kernel<<<rows, kThreads, 0, stream>>>(x_in, x_dtype == DType::F32 ? 1 : 0, kp_bf16, base_bf16,
                                                              res_inout_bf16, norm_w_bf16, norm_out_bf16, hidden,
                                                              conv_k, G, conv_g, eps);
    return launch_status(fn);
}

Status mg_df_kp_dyn_conv_side0_exact(cudaStream_t stream, const uint16_t* nrm_bf16, const uint16_t* kp_w_bf16,
                                     const uint16_t* base_bf16, uint16_t* kp_out_bf16, uint16_t* conv_out_bf16,
                                     uint32_t rows, uint32_t hidden, uint32_t kp_n, uint32_t conv_k, uint32_t conv_g) {
    constexpr const char* fn = "mg_df_kp_dyn_conv_side0_exact";
    if (rows == 0u) return Status::Ok();
    if (nrm_bf16 == nullptr || kp_w_bf16 == nullptr || base_bf16 == nullptr || kp_out_bf16 == nullptr ||
        conv_out_bf16 == nullptr)
        return bad(fn, "null pointer");
    if (rows > kRmax) return bad(fn, "rows must be 1..16");
    if (conv_k != 1u && conv_k != 2u) return unsupported(fn, "conv_k must be 1 or 2");
    if (hidden == 0u || conv_g == 0u || (hidden % conv_g) != 0u) return bad(fn, "hidden % conv_g != 0");
    if ((hidden % 8u) != 0u) return bad(fn, "hidden must be a multiple of 8");
    if (!mg_df_kp_conv_fusable(rows, hidden, kp_n, conv_k, conv_g))
        return unsupported(fn, "kp_n != 2 * conv_k * (hidden / conv_g): use the unfused pair");
    if (!aligned(nrm_bf16, 16u) || !aligned(kp_w_bf16, 16u)) return bad(fn, "nrm / kp_w must be 16-byte aligned");
    const uint64_t xb  = uint64_t(rows) * hidden * 2u;
    const uint64_t kpb = uint64_t(rows) * kp_n * 2u;
    if (overlap(nrm_bf16, xb, kp_out_bf16, kpb) || overlap(nrm_bf16, xb, conv_out_bf16, xb))
        return bad(fn, "nrm must not alias kp_out / conv_out");
    if (overlap(kp_out_bf16, kpb, conv_out_bf16, xb)) return bad(fn, "kp_out and conv_out must not overlap");
    const uint32_t G    = hidden / conv_g;
    const uint32_t gpb  = (kThreads / 32u) / (2u * conv_k);
    const uint32_t grid = (G + gpb - 1u) / gpb;
    mg_df_kp_conv0_kernel<<<grid, kThreads, 0, stream>>>(nrm_bf16, kp_w_bf16, base_bf16, kp_out_bf16, conv_out_bf16,
                                                         rows, hidden, conv_k, G, conv_g);
    return launch_status(fn);
}

Status mg_df_fused_kernel_attrs_for_test(uint32_t* max_local_bytes, uint32_t* max_regs, uint32_t* num_kernels) {
    if (max_local_bytes == nullptr || max_regs == nullptr || num_kernels == nullptr)
        return bad("mg_df_fused_kernel_attrs_for_test", "null out");
    const void* fns[] = {
        reinterpret_cast<const void*>(&mg_df_conv1_rmsnorm_kernel),
        reinterpret_cast<const void*>(&mg_df_kp_conv0_kernel),
    };
    constexpr uint32_t count = static_cast<uint32_t>(sizeof(fns) / sizeof(fns[0]));
    static_assert(count == kMgDfFusedNumKernels, "audit list");
    uint32_t mx_lb   = 0u;
    uint32_t mx_regs = 0u;
    for (uint32_t i = 0; i < count; ++i) {
        cudaFuncAttributes fa{};
        const cudaError_t  e = cudaFuncGetAttributes(&fa, fns[i]);
        if (e != cudaSuccess) {
            (void)cudaGetLastError();
            return Status::Err(ErrorCode::BackendError,
                               std::string("mg_df_fused_kernel_attrs_for_test: ") + cudaGetErrorString(e));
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
