// tests/property/prop_collective_roce.cu -- randomized property suite for the TP=2 RoceCollective (v23 + v24-roce-fast)
// over the in-process loopback transport (rank 0 and rank 1 are two threads on one GPU; the full GPU staging +
// DoorbellCtrl + CPU proxy + st_roce_*_exact kernels path runs). SplitMix64 seeding via prop_runner.hpp; replay with
// STATOR_PROP_SEED / STATOR_PROP_TRIALS.
//
// Properties:
//   1. Collective parity: all_reduce (F32, BF16) and all_gather (BF16) outputs are 0-bit identical on rank 0 and
//      rank 1 and equal to the host FP32 reference (rank0 + rank1 in that operand order, BF16 widened exactly and
//      rounded RNE; NaN compared by class) for count in {0, 1, 7, 127, 2048, 4096, 8193, 65536, 1048576} + random,
//      in-place and out-of-place (send buffer untouched), random element-aligned offsets (vector vs scalar paths),
//      edge values (+-0, subnormals, huge, FLT_MAX, inf, NaN payloads) and cancellation pairs a + (-a +- ulp).
//   1b. Same on a 64 KiB-staging fabric (4 x 16 KiB slots): counts straddling chunk boundaries and 256 KiB
//      collectives, so the single-CTA multi-chunk loop (<= 64 KiB) and the v24 multi-CTA pipeline (> 64 KiB, up to 64
//      chunks per call) wrap the 4-slot ring many times per call.
//   2. CUDA graph: [D2D copy -> collective -> D2D copy] captured concurrently on both rank streams, replayed 64x with
//      the input mutated between replays (no re-capture): every replay is 0-bit equal to an eager call on the same
//      input, across ranks and vs the reference. Then back-to-back replays without host sync: final output correct and
//      completed_seq advanced by exactly replays * chunks (device-side monotonic seq). Cases: single-CTA all_reduce
//      F32 / BF16 (<= 64 KiB), pipelined all_reduce F32 / BF16 and all_gather (> 64 KiB, 6..10 chunks), and the fused
//      all_reduce_bf16_hc_write (single-CTA and pipelined; X re-seeded inside the graph each replay) whose X / y are
//      also bitwise equal to the unfused all_reduce_bf16 + qw4_hc_write replica kernel.
//   3. broadcast_bytes (root 0) / broadcast_from (root 0 or 1) + barrier over random payload sizes 0 .. 1 MiB.
//   5. Fused hc_write parity (v24): random rows (0, decode 1..16, prefill), d_model (odd, non-uint4, 1 .. 5000),
//      hc_count 1..4, padded x_row_stride / inj_stride, y_stride 0 / d_model, y_discard, edge values (NaN payloads,
//      inf, subnormals, cancellation): fused X and y are bitwise equal to all_reduce_bf16 + st_test_hc_write_ref (a
//      replica of qw4_hc_write) on both ranks; y matches the host reference (NaN by class); y_discard leaves y untouched.
//      Run on both fabrics (4 MiB slots: one chunk; 16 KiB slots: up to 64 chunks, rows split across chunk boundaries).
//   6. STATOR_NO_V24_ROCE_FAST=1 live rollback: all_reduce_bf16_hc_write -> Unsupported with nothing rung, and the
//      fixed multi-chunk shapes still pass through the v23 1-CTA kernel; the fast path resumes after unsetenv.
//   7. Wave D lane D1 fused all_reduce_bf16_res_norm: y / h_inout / x_out 0-bit equal to all_reduce_bf16 +
//      st_test_res_norm_ref (replica of mg_rmsnorm_res_add_kernel) on both ranks for rows {1,2,4,8,16,31,32} x d_model
//      {256,1024,2048,6656} x every (post_centered, next_centered, next_w, y_discard) combination + random shapes
//      (d 1..8192, odd / non-uint4 rows) with NaN payloads / inf / subnormals / cancellation; single-CTA (<= 64 KiB)
//      and per-row pipeline (> 64 KiB) paths; each fused call advances seq by exactly 1. d_model > 8192, payloads
//      above one slot, STATOR_NO_MG_ROCE_FUSE=1 and STATOR_NO_V24_ROCE_FAST=1 -> Unsupported with nothing rung.
//   8. Wave G2a fused all_reduce_bf16_res_norm + MXF4 (T = 1 / 2): y / h_inout / x_out (or x_out untouched when empty /
//      discarded) and the WHOLE poisoned q / s / row_scale images (padded rows zero, stride padding untouched) 0-bit
//      equal to the unfused res_norm + st_test_mxf4_quant_ref (replica of the stand-alone 1-pass row quantizer with
//      the hardware E2M1 cvt) on both ranks; d_model multiples of 64 up to 8192, rows 1..64, rows_padded 128 / 256,
//      NaN / inf / zero rows; single launch and rows_padded pipeline paths. SKIPPED when the device reports
//      Unsupported (CC < 12). Wave G10b (fused row max in step 4, 32 padded rows per combine CTA, rows_zero):
//      rows_zero in {0, rows, round_up(rows, 64), rows_padded, rows + 1 / 31 / 32 / 33 / 96 / 127, random} — padded
//      rows [rows, rows_zero) explicitly exact zeros, rows [rows_zero, rows_padded) still poisoned (untouched), plus a
//      fixed pad-CTA sweep (rows_zero - rows in {0, 1, 31, 32, 33, 96, 123, 127}) on both launch paths.
//   9. Wave G2b FP8 E4M3 group-128 wire (CollectiveResNorm::fp8_ar, T = 0 / 1 / 2): (a) the raw hardware
//      cvt.rn.satfinite.e4m3x2.f32 == the host RNE / satfinite encoder with a -> bits [15:8], b -> [7:0] (boundary,
//      tie, saturation, signed-zero, fp32-subnormal, dense and random inputs); (a') Wave G5c: the hardware decode
//      cvt.rn.f16x2.e4m3x2 + cvt.f32.f16 == the exact decode for all 65536 x 2 codes (byte -> half order pinned,
//      reserved -> NaN) and cvt.rn.bf16x2.f32 == 2 x RNE / canonical-NaN BF16; (b) y / h_inout / x_out / MXF4 images
//      0-bit equal on both ranks to the BF16 fused res_norm fed (host FP8 replica y_red8, -0) for R {1,2,3,4,9,16,
//      31,32,48,49,64} x d {128,256,512,1024,1152,2048,4096,6656,8192} (Wave G7a few-CTA whole-row stage; device
//      FP8 local-row mirror on both ranks / rank 0 only) + random d % 128 == 0
//      shapes, value modes 0..3 + heavy outliers (|x| ~1e-4 .. 1e3 in one
//      row); y_red8 per-element error bound vs the exact sum, non-finite locality (NaN / Inf never leak to other
//      elements, groups or rows), tensor cosine >= 0.999; each fused call advances seq by exactly 1. Wave G10b: the
//      FP8 call takes a random rows_zero while its BF16 reference runs with rows_zero = 0 (legacy full zero-fill,
//      rows >= rows_zero re-poisoned on the host), so the FP8 combine's 32-row pad CTAs / rows_zero bound and the
//      fused row max are checked against an independent image.
//
// CLI benchmark (2 Sparks, one process per Spark; or both ranks in-process with hcas == "loopback" / --loopback):
//   prop_collective_roce --bench-tp2 <rank> <master_ip> <port> <hcas> [--loopback] [--iters-small N]
//                        [--iters-large N] [--staging BYTES] [--res-norm] [--iters-rn N]
//   Prints `BENCH_TP2 ...` lines (eager + CUDA graph BF16 all_reduce at 4 KB / 64 KB / 1 MB / 16 MB) and one
//   `BENCH_TP2_SUMMARY ...` line per rank (4 KB latency in us, 16 MB bandwidth in GB/s). Wave G10b --res-norm adds
//   `BENCH_TP2 ... size=res_norm_{bf16|fp8}_R32_d6656_T{0,1,2}_rz{128,64}` lines: the fused all_reduce_bf16_res_norm
//   (+ MXF4, x_discard) at the Muse-Glimmer verify shape (426 KB BF16 payload: stage_multi + wait_ack + combine),
//   for sweeping -DST_ROCE_BF16_STAGE_MAX_CTAS=4|6|8|13 / -DST_ROCE_FP8_STAGE_MAX_CTAS builds.
//
// Exit code: 0 = all pass, 1 = failure, 77 = no CUDA device.

#include "prop_runner.hpp"

#include "cuda/collective_roce.hpp"

#include "stator/collective.hpp"
#include "stator/cuda_ctx.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <string>
#include <thread>
#include <vector>

#include <stdlib.h>  // setenv / unsetenv

using namespace stator;

// ---------------------------------------------------------------------------------------------------------------------
// GPU replica of qw4_hc_write (src/models/qwen4/kernels/qw4_norm_hc_exact.cu + qw4_common.cuh qw4_hc_write_elem):
// the unfused reference the fused all_reduce_bf16_hc_write must match bit for bit. Grid (ceil(D / 256), rows) x 256.
// ---------------------------------------------------------------------------------------------------------------------
static __device__ __forceinline__ float st_test_bf2f(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

static __device__ __forceinline__ uint16_t st_test_f2bf(float f) {  // == qw4_f2bf (RNE, NaN quieted with payload)
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

__global__ void st_test_hc_write_ref(uint16_t* hx, const uint16_t* y, const uint16_t* inj, uint32_t rows,
                                     uint32_t d_model, uint32_t hc_count, uint32_t x_row_stride, uint32_t y_stride,
                                     uint32_t inj_stride) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = blockIdx.y;
    if (c >= d_model || r >= rows) return;
    const float yv = st_test_bf2f(y[static_cast<uint64_t>(r) * y_stride + c]);
    for (uint32_t s = 0u; s < hc_count; ++s) {
        const uint64_t xi = static_cast<uint64_t>(r) * x_row_stride + static_cast<uint64_t>(s) * d_model + c;
        const float    t  = st_test_bf2f(st_test_f2bf(__fmul_rn(yv, st_test_bf2f(inj[static_cast<uint64_t>(r) *
                                                                                       inj_stride + s]))));
        hx[xi] = st_test_f2bf(__fadd_rn(st_test_bf2f(hx[xi]), t));
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// GPU replica of mg_rmsnorm_res_add_kernel (src/models/muse_glimmer/kernels/mg_exact.cu, the kernel behind
// mg_centered_rmsnorm_res_add_exact; family headers are off limits here): the unfused reference the fused
// all_reduce_bf16_res_norm must match bit for bit. Line-for-line copy except that the post-norm mode is a parameter
// (the MG launcher hardcodes 2 = centered; 1 = standard). Grid rows x 256, x = the all_reduce_bf16 output.
// ---------------------------------------------------------------------------------------------------------------------
static __device__ __forceinline__ float st_test_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
}

static __device__ __forceinline__ float st_test_block_sum256(float v, float* red) {
    v = st_test_warp_sum(v);
    __syncthreads();
    if ((threadIdx.x & 31u) == 0u) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float s = red[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) s = __fadd_rn(s, red[i]);
    return s;
}

static __device__ __forceinline__ float st_test_rms_inv(float ss, uint32_t dim, float eps) {
    return __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(ss, float(dim)), eps)));
}

static __device__ __forceinline__ float st_test_norm_apply(float x, float inv, const uint16_t* w, uint32_t i,
                                                           int mode) {
    float y = __fmul_rn(x, inv);
    if (mode == 1) y = __fmul_rn(y, st_test_bf2f(w[i]));
    else if (mode == 2) y = __fmul_rn(y, __fadd_rn(1.0f, st_test_bf2f(w[i])));
    return y;
}

static __device__ __forceinline__ float st_test_row_sumsq(const float* xs, uint32_t dim, float* red) {
    float acc = 0.0f;
    for (uint32_t i = threadIdx.x; i < dim; i += 256u) acc = __fmaf_rn(xs[i], xs[i], acc);
    return st_test_block_sum256(acc, red);
}

__global__ void st_test_res_norm_ref(const uint16_t* x, const uint16_t* __restrict__ w, uint16_t* h, uint32_t dim,
                                     float eps, int post_mode, const uint16_t* __restrict__ next_w,
                                     uint16_t* __restrict__ next_out, float next_eps, int next_mode) {
    __shared__ float xs[8192];
    __shared__ float red[8];
    const uint64_t   base = uint64_t(blockIdx.x) * dim;
    for (uint32_t i = threadIdx.x; i < dim; i += 256u) xs[i] = st_test_bf2f(x[base + i]);
    __syncthreads();
    const float inv = st_test_rms_inv(st_test_row_sumsq(xs, dim, red), dim, eps);
    for (uint32_t i = threadIdx.x; i < dim; i += 256u) {
        const float    n  = st_test_bf2f(st_test_f2bf(st_test_norm_apply(xs[i], inv, w, i, post_mode)));
        const uint16_t hb = st_test_f2bf(__fadd_rn(st_test_bf2f(h[base + i]), n));
        h[base + i]       = hb;
        xs[i]             = st_test_bf2f(hb);
    }
    if (next_w == nullptr) return;
    __syncthreads();
    const float inv2 = st_test_rms_inv(st_test_row_sumsq(xs, dim, red), dim, next_eps);
    for (uint32_t i = threadIdx.x; i < dim; i += 256u) {
        next_out[base + i] = st_test_f2bf(st_test_norm_apply(xs[i], inv2, next_w, i, next_mode));
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// GPU replica of the stand-alone 1-pass T-term MXF4 row quantizer (mg_nvfp4_mxf4_quant_kernel<T, 256, 2> of
// src/models/muse_glimmer/kernels/mg_prefill_mxf4.cu; family headers are off limits here): the unfused reference the
// fused all_reduce_bf16_res_norm + MXF4 must match bit for bit. Line-for-line copy (register-resident blocks, __ldcs
// loads, __reduce_max_sync block max, hardware cvt.rn.satfinite.e2m1x2) — deliberately NOT the SMEM-loop structure of
// the fused kernel, so the property also proves the two loop structures equivalent. Grid rows_padded x 256, sm_120+.
// ---------------------------------------------------------------------------------------------------------------------
struct StTestMxParams {
    const uint16_t* x;
    uint8_t*        q;          // (row, kt, t) at row * q_row + (kt * T + t) * 32
    uint32_t*       s;          // (kt, t, row) at kt * s_kt + t * s_term + slot(row)   (words)
    float*          row_scale;  // [rows_padded]
    uint64_t        q_row;      // bytes
    uint64_t        s_term;     // words
    uint64_t        s_kt;       // words
    uint32_t        ldx;
    uint32_t        rows;
    uint32_t        k;
};

namespace st_test_mx {  // external linkage, helpers only exist in sm_120+ device passes (no unused-function warnings)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
__device__ __forceinline__ uint32_t minu(uint32_t a, uint32_t b) { return a < b ? a : b; }
__device__ __forceinline__ uint32_t slot(uint32_t r) {
    return (r & ~63u) | ((((r & 7u) << 1) | ((r >> 3) & 1u)) << 2) | ((r >> 4) & 3u);
}
__device__ __forceinline__ float mul_rn(float a, float b) {
    float d;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}
__device__ __forceinline__ float div_rn(float a, float b) {
    float d;
    asm("div.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}
__device__ __forceinline__ float fma_rn(float a, float b, float c) {
    float d;
    asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(d) : "f"(a), "f"(b), "f"(c));
    return d;
}
__device__ __forceinline__ float e2m1f(uint32_t c) {
    const uint32_t mag  = c & 7u;
    uint32_t       bits = mag < 2u ? (mag != 0u ? 0x3F000000u : 0u) : ((((mag >> 1) + 126u) << 23) | ((mag & 1u) << 22));
    bits |= (c & 8u) << 28;
    return __uint_as_float(bits);
}
__device__ __forceinline__ uint32_t absmax_pair(uint32_t acc, uint32_t w) {
    const uint32_t lo = minu(w & 0x7FFFu, 0x7F80u);
    const uint32_t hi = minu((w >> 16) & 0x7FFFu, 0x7F80u);
    const uint32_t m  = lo > hi ? lo : hi;
    return acc > m ? acc : m;
}
__device__ __forceinline__ void row_scale(uint32_t am16, float* s_row, float* inv_row) {
    if (am16 >= 0x7F80u) {
        *s_row   = __uint_as_float(0x7FC00000u);
        *inv_row = 0.0f;
        return;
    }
    if (am16 == 0u) {
        *s_row   = 0.0f;
        *inv_row = 0.0f;
        return;
    }
    const uint32_t ab = am16 << 16;
    int            e  = int(ab >> 23) - 127 + ((ab & 0x007FFFFFu) != 0u ? 1 : 0) - 10;
    if (e < -126) e = -126;
    *s_row   = __uint_as_float(uint32_t(e + 127) << 23);
    *inv_row = __uint_as_float(uint32_t(127 - e) << 23);
}
__device__ __forceinline__ uint32_t block_code(uint32_t amb) {
    if (amb == 0u) return 0u;
    const uint32_t vb = __float_as_uint(div_rn(__uint_as_float(amb), 6.0f));
    if (vb <= 0x3C800000u) return 8u;
    if (vb >= 0x43E00000u) return 126u;
    const uint32_t c = ((vb + 0x000FFFFFu) >> 20) - 960u;
    return c > 126u ? 126u : c;
}
__device__ __forceinline__ float ue4m3_f32(uint32_t c) { return c == 0u ? 0.0f : __uint_as_float((c + 960u) << 20); }
__device__ __forceinline__ uint32_t quant8(float* r, float s_blk, bool live, bool compute_res) {
    float v[8];
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) v[j] = live ? div_rn(r[j], s_blk) : 0.0f;
    uint32_t packed;
    asm("{\n"
        "  .reg .b8 q0, q1, q2, q3;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 q0, %2, %1;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 q1, %4, %3;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 q2, %6, %5;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 q3, %8, %7;\n"
        "  mov.b32 %0, {q0, q1, q2, q3};\n"
        "}\n"
        : "=r"(packed)
        : "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]), "f"(v[4]), "f"(v[5]), "f"(v[6]), "f"(v[7]));
    if (compute_res && live) {
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) r[j] = fma_rn(-e2m1f((packed >> (4u * j)) & 0xFu), s_blk, r[j]);
    }
    return packed;
}
template <uint32_t kTerms>
__device__ __forceinline__ void quant_block(float (&xs)[16], uint32_t (&q)[kTerms][2], uint32_t (&sc)[kTerms]) {
#pragma unroll
    for (uint32_t t = 0u; t < kTerms; ++t) {
        uint32_t amb = 0u;
#pragma unroll
        for (uint32_t j = 0u; j < 16u; ++j) {
            const uint32_t a = __float_as_uint(xs[j]) & 0x7FFFFFFFu;
            amb              = amb > a ? amb : a;
        }
        const uint32_t c      = block_code(amb);
        const float    s_blk  = ue4m3_f32(c);
        const bool     do_res = (t + 1u < kTerms);
        q[t][0]               = quant8(&xs[0], s_blk, c != 0u, do_res);
        q[t][1]               = quant8(&xs[8], s_blk, c != 0u, do_res);
        sc[t]                 = c;
    }
}
template <uint32_t kTerms>
__device__ __forceinline__ void zero_row(const StTestMxParams& p, uint32_t row, uint32_t tid, uint32_t nthr) {
    const uint32_t nblk = p.k >> 4;
    const uint32_t nkt  = p.k >> 6;
    const uint32_t sl   = slot(row);
    uint8_t* const qrow = p.q + uint64_t(row) * p.q_row;
    for (uint32_t b = tid; b < nblk; b += nthr) {
#pragma unroll
        for (uint32_t t = 0u; t < kTerms; ++t)
            *reinterpret_cast<uint2*>(qrow + (uint64_t(b >> 2) * kTerms + t) * 32u + (b & 3u) * 8u) = make_uint2(0u, 0u);
    }
    for (uint32_t j = tid; j < nkt; j += nthr) {
#pragma unroll
        for (uint32_t t = 0u; t < kTerms; ++t) p.s[uint64_t(j) * p.s_kt + t * p.s_term + sl] = 0u;
    }
    if (tid == 0u) p.row_scale[row] = 0.0f;
}
__device__ __forceinline__ uint32_t absmax_block(uint32_t am, uint4 x0, uint4 x1) {
    am = absmax_pair(am, x0.x);
    am = absmax_pair(am, x0.y);
    am = absmax_pair(am, x0.z);
    am = absmax_pair(am, x0.w);
    am = absmax_pair(am, x1.x);
    am = absmax_pair(am, x1.y);
    am = absmax_pair(am, x1.z);
    return absmax_pair(am, x1.w);
}
template <uint32_t kThreads>
__device__ __forceinline__ uint32_t block_max(uint32_t am, uint32_t* red) {
    am = __reduce_max_sync(0xffffffffu, am);
    if ((threadIdx.x & 31u) == 0u) red[threadIdx.x >> 5] = am;
    __syncthreads();
    uint32_t rmax = red[0];
#pragma unroll
    for (uint32_t w = 1u; w < kThreads / 32u; ++w) rmax = rmax > red[w] ? rmax : red[w];
    return rmax;
}
template <uint32_t kTerms>
__device__ __forceinline__ void quant_emit(const StTestMxParams& p, uint8_t* qrow, uint32_t sl, uint32_t b, bool act,
                                           uint4 x0, uint4 x1, bool live, float inv_row, uint32_t sub) {
    const uint32_t wv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
    float          xs[16];
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        xs[2u * j]      = live ? mul_rn(__uint_as_float(wv[j] << 16), inv_row) : 0.0f;
        xs[2u * j + 1u] = live ? mul_rn(__uint_as_float(wv[j] & 0xFFFF0000u), inv_row) : 0.0f;
    }
    uint32_t q[kTerms][2];
    uint32_t sc[kTerms];
    quant_block<kTerms>(xs, q, sc);
    const uint32_t kt = b >> 2;
#pragma unroll
    for (uint32_t t = 0u; t < kTerms; ++t) {
        uint32_t w = (sc[t] & 0xFFu) << (8u * sub);
        w |= __shfl_xor_sync(0xffffffffu, w, 1);
        w |= __shfl_xor_sync(0xffffffffu, w, 2);
        if (act) {
            *reinterpret_cast<uint2*>(qrow + (uint64_t(kt) * kTerms + t) * 32u + (b & 3u) * 8u) =
                make_uint2(q[t][0], q[t][1]);
            if (sub == 0u) p.s[uint64_t(kt) * p.s_kt + t * p.s_term + sl] = w;
        }
    }
}
#endif
} // namespace st_test_mx

template <uint32_t kTerms>
__launch_bounds__(256)
__global__ void st_test_mxf4_quant_ref(StTestMxParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    using namespace st_test_mx;
    constexpr uint32_t  kThreads = 256u;
    constexpr uint32_t  kBPT     = 2u;
    __shared__ uint32_t red[kThreads / 32u];
    const uint32_t      tid  = threadIdx.x;
    const uint32_t      row  = blockIdx.x;
    const uint32_t      nblk = p.k >> 4;
    if (row >= p.rows) {
        zero_row<kTerms>(p, row, tid, kThreads);
        return;
    }
    const uint16_t* const xrow = p.x + uint64_t(row) * p.ldx;
    uint4                 xr[kBPT][2];
    uint32_t              am = 0u;
#pragma unroll
    for (uint32_t i = 0u; i < kBPT; ++i) {
        const uint32_t b = tid + i * kThreads;
        if (b < nblk) {
            xr[i][0] = __ldcs(reinterpret_cast<const uint4*>(xrow + uint64_t(b) * 16u));
            xr[i][1] = __ldcs(reinterpret_cast<const uint4*>(xrow + uint64_t(b) * 16u + 8u));
        } else {
            xr[i][0] = make_uint4(0u, 0u, 0u, 0u);
            xr[i][1] = make_uint4(0u, 0u, 0u, 0u);
        }
        am = absmax_block(am, xr[i][0], xr[i][1]);
    }
    const uint32_t rmax    = block_max<kThreads>(am, red);
    float          s_row   = 0.0f;
    float          inv_row = 0.0f;
    row_scale(rmax, &s_row, &inv_row);
    const bool     live = rmax != 0u && rmax < 0x7F80u;
    const uint32_t sl   = slot(row);
    const uint32_t sub  = tid & 3u;
    uint8_t* const qrow = p.q + uint64_t(row) * p.q_row;
#pragma unroll
    for (uint32_t i = 0u; i < kBPT; ++i) {
        const uint32_t b = tid + i * kThreads;
        quant_emit<kTerms>(p, qrow, sl, b, b < nblk, xr[i][0], xr[i][1], live, inv_row, sub);
    }
    if (tid == 0u) p.row_scale[row] = s_row;
#else
    (void)p;
#  if defined(__CUDA_ARCH__)
    __trap();  // sm_120+ only (the property is skipped when the fused path reports Unsupported)
#  endif
#endif
}

// ---------------------------------------------------------------------------------------------------------------------
// Raw hardware E4M3 cvt (Wave G2b): out[i] = cvt.rn.satfinite.e4m3x2.f32 d, a = in[2 i], b = in[2 i + 1]. The host
// checks d[15:8] == e4m3(a) and d[7:0] == e4m3(b) against its RNE / satfinite replica — pinning both the PTX operand
// order (FIRST source -> UPPER byte, which the library packing relies on) and the encoder. sm_89+ (skipped below).
// ---------------------------------------------------------------------------------------------------------------------
__global__ void st_test_e4m3x2_cvt(const float* in, uint16_t* out, uint32_t n_pairs) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_pairs) return;
    uint16_t d;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(d) : "f"(in[2u * i]), "f"(in[2u * i + 1u]));
    out[i] = d;
#else
    (void)in, (void)out, (void)n_pairs;
#endif
}

// Wave G5c: the exact PTX sequence of the library's hardware FP8 decode (collective_roce_exact.cu
// st_roce_fp8_cvt_f32x4: mov.b32 {lo, hi} -> cvt.rn.f16x2.e4m3x2 -> mov.b32 {h0, h1} -> cvt.f32.f16) applied to every
// .b16 input c (out[2 c] = element of the LOW byte, out[2 c + 1] = HIGH byte), and the packed BF16 rounding
// (st_roce_bf16x2_rn: cvt.rn.bf16x2.f32 d, hi, lo).
__global__ void st_test_e4m3x2_dec(uint32_t* out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= 65536u) return;
    float f0, f1, f2, f3;
    asm("{\n"
        "  .reg .b16 c01, c23, h0, h1, h2, h3;\n"
        "  .reg .b32 p01, p23;\n"
        "  mov.b32 {c01, c23}, %4;\n"
        "  cvt.rn.f16x2.e4m3x2 p01, c01;\n"
        "  cvt.rn.f16x2.e4m3x2 p23, c23;\n"
        "  mov.b32 {h0, h1}, p01;\n"
        "  mov.b32 {h2, h3}, p23;\n"
        "  cvt.f32.f16 %0, h0;\n"
        "  cvt.f32.f16 %1, h1;\n"
        "  cvt.f32.f16 %2, h2;\n"
        "  cvt.f32.f16 %3, h3;\n"
        "}\n"
        : "=f"(f0), "=f"(f1), "=f"(f2), "=f"(f3)
        : "r"(c | (c << 16)));  // the high .b16 repeats c: both cvt instances checked
    // Both instances see the same input, so their bits (NaN results included) must agree; flag a mismatch.
    if (__float_as_uint(f0) != __float_as_uint(f2)) f0 = 12345.0f;
    if (__float_as_uint(f1) != __float_as_uint(f3)) f1 = 12345.0f;
    out[2u * c]      = __float_as_uint(f0);
    out[2u * c + 1u] = __float_as_uint(f1);
#else
    (void)out;
#endif
}

__global__ void st_test_bf16x2_rn(const float* in, uint32_t* out, uint32_t n_pairs) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_pairs) return;
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(in[2u * i + 1u]), "f"(in[2u * i]));
    out[i] = r;
#else
    (void)in, (void)out, (void)n_pairs;
#endif
}

namespace {

constexpr uint64_t kKiB = 1024;
constexpr uint64_t kMiB = 1024 * 1024;

template <class F>
void on_both(F&& f) {
    std::thread t([&] { f(1); });
    f(0);
    t.join();
}

// ---------------------------------------------------------------------------------------------------------------------
// Numerics helpers (host reference)
// ---------------------------------------------------------------------------------------------------------------------
float bits_f32(uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
uint32_t f32_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}
float    bf2f(uint16_t b) { return bits_f32(static_cast<uint32_t>(b) << 16); }
uint16_t f2bf(float f) {
    uint32_t u = f32_bits(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}
bool f32_nan(uint32_t u) { return (u & 0x7FFFFFFFu) > 0x7F800000u; }
bool bf16_nan(uint16_t b) { return (b & 0x7FFFu) > 0x7F80u; }

uint32_t op_elem(uint32_t op) { return op == roce::kRoceOpSumF32 ? 4u : 2u; }
const char* op_name(uint32_t op) {
    return op == roce::kRoceOpSumF32       ? "allreduce_f32"
           : op == roce::kRoceOpSumBF16    ? "allreduce_bf16"
           : op == roce::kRoceOpHcWriteBF16 ? "allreduce_bf16_hc_write"
                                            : "allgather_bf16";
}

// Value modes: 0 ordinary, 1 edge mix, 2 cancellation (b = -a +- few ulp), 3 exact cancellation (b = -a).
uint32_t gen_f32(prop::Rng& r, bool edge) {
    const uint32_t sign = r.chance(1, 2) ? 0x80000000u : 0u;
    const uint32_t pick = edge ? static_cast<uint32_t>(r.below(10)) : 9u;
    switch (pick) {
        case 0: return sign;                                                            // +-0
        case 1: return sign | static_cast<uint32_t>(r.range(1, 0x007FFFFFu));          // subnormal
        case 2: return sign | 0x00800000u | (r.next_u32() & 0xFFFFu);                  // tiny normal
        case 3: return sign | 0x7F000000u | (r.next_u32() & 0x7FFFFFu);                // huge (exp 254)
        case 4: return sign | 0x7F7FFFFFu;                                              // FLT_MAX
        case 5: return sign | 0x7F800000u;                                              // inf
        case 6: return sign | 0x7FC00000u | (r.next_u32() & 0x3FFFFFu);                // qNaN + payload
        default: {
            const uint32_t e = static_cast<uint32_t>(r.range(103, 151));                // |x| ~ 2^-24 .. 2^24
            return sign | (e << 23) | (r.next_u32() & 0x7FFFFFu);
        }
    }
}

uint16_t gen_bf16(prop::Rng& r, bool edge) {
    if (edge && r.chance(1, 4)) {
        const uint16_t sign = r.chance(1, 2) ? 0x8000u : 0u;
        switch (r.below(4)) {
            case 0: return static_cast<uint16_t>(sign | r.range(1, 0x7F));              // bf16 subnormal
            case 1: return static_cast<uint16_t>(sign | 0x7F7Fu);                       // bf16 max
            case 2: return static_cast<uint16_t>(sign | 0x7FC0u | (r.next_u32() & 0x3Fu));  // NaN payload
            default: return sign;                                                       // +-0
        }
    }
    return f2bf(bits_f32(gen_f32(r, edge)));
}

void gen_inputs(prop::Rng& r, uint32_t op, uint64_t count, uint32_t mode, std::vector<uint8_t> in[2]) {
    const uint32_t elem = op_elem(op);
    in[0].assign(count * elem, 0);
    in[1].assign(count * elem, 0);
    for (uint64_t i = 0; i < count; ++i) {
        if (elem == 4) {
            const uint32_t a = gen_f32(r, mode == 1);
            uint32_t       b = gen_f32(r, mode == 1);
            if (mode == 2 || mode == 3) {
                b = a ^ 0x80000000u;
                if (mode == 2 && (a & 0x7FFFFFFFu) > 4u && (a & 0x7F800000u) != 0x7F800000u) {
                    b = static_cast<uint32_t>(b + r.below(5) - 2u);  // -a +- up to 2 ulp (finite, nonzero)
                }
            }
            std::memcpy(&in[0][i * 4], &a, 4);
            std::memcpy(&in[1][i * 4], &b, 4);
        } else {
            const uint16_t a = gen_bf16(r, mode == 1);
            uint16_t       b = gen_bf16(r, mode == 1);
            if (mode == 2 || mode == 3) {
                b = static_cast<uint16_t>(a ^ 0x8000u);
                if (mode == 2 && (a & 0x7FFFu) > 4u && (a & 0x7F80u) != 0x7F80u) {
                    b = static_cast<uint16_t>(b + r.below(5) - 2u);
                }
            }
            std::memcpy(&in[0][i * 2], &a, 2);
            std::memcpy(&in[1][i * 2], &b, 2);
        }
    }
}

// Host reference of rank0 (+) rank1; returns an explanation on mismatch.
bool check_reference(uint32_t op, uint64_t count, const std::vector<uint8_t> in[2], const std::vector<uint8_t>& out,
                     std::string* why) {
    if (op == roce::kRoceOpGatherBF16) {
        const size_t bytes = static_cast<size_t>(count) * 2;
        if (bytes == 0) return out.empty();
        if (out.size() != 2 * bytes || std::memcmp(out.data(), in[0].data(), bytes) != 0 ||
            std::memcmp(out.data() + bytes, in[1].data(), bytes) != 0) {
            if (why) *why = "all_gather output != [rank0 input | rank1 input]";
            return false;
        }
        return true;
    }
    for (uint64_t i = 0; i < count; ++i) {
        if (op == roce::kRoceOpSumF32) {
            uint32_t a, b, o;
            std::memcpy(&a, &in[0][i * 4], 4);
            std::memcpy(&b, &in[1][i * 4], 4);
            std::memcpy(&o, &out[i * 4], 4);
            const uint32_t ref = f32_bits(bits_f32(a) + bits_f32(b));
            const bool     ok  = f32_nan(ref) ? f32_nan(o) : (o == ref);
            if (!ok) {
                if (why) {
                    char buf[160];
                    std::snprintf(buf, sizeof(buf), "f32 elem %llu: %08x + %08x -> got %08x, ref %08x",
                                  static_cast<unsigned long long>(i), a, b, o, ref);
                    *why = buf;
                }
                return false;
            }
        } else {
            uint16_t a, b, o;
            std::memcpy(&a, &in[0][i * 2], 2);
            std::memcpy(&b, &in[1][i * 2], 2);
            std::memcpy(&o, &out[i * 2], 2);
            const uint16_t ref = f2bf(bf2f(a) + bf2f(b));
            const bool     ok  = bf16_nan(ref) ? bf16_nan(o) : (o == ref);
            if (!ok) {
                if (why) {
                    char buf[160];
                    std::snprintf(buf, sizeof(buf), "bf16 elem %llu: %04x + %04x -> got %04x, ref %04x",
                                  static_cast<unsigned long long>(i), static_cast<unsigned>(a),
                                  static_cast<unsigned>(b), static_cast<unsigned>(o), static_cast<unsigned>(ref));
                    *why = buf;
                }
                return false;
            }
        }
    }
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------
// Fabric: a loopback rank-0 / rank-1 pair on one device
// ---------------------------------------------------------------------------------------------------------------------
struct Endpoint {
    std::unique_ptr<RoceCollective> comm;
    std::unique_ptr<CudaStream>     stream;
    CudaBuffer                      a, b, c;      // device scratch
    CudaBuffer                      x, xr, inj;   // hc_write scratch (fused X, unfused-reference X, inj / spare)
};

struct Fabric {
    Endpoint ep[2];
    uint64_t scratch = 0;
};

RoceConfig loop_cfg(int rank, const std::string& addr, uint16_t port) {
    RoceConfig cfg;
    cfg.rank        = rank;
    cfg.world_size  = 2;
    cfg.master_addr = addr;
    cfg.master_port = port;
    cfg.loopback    = true;
    return cfg;
}

// fp8_local_dev_mask: bit r = rank r allocates the Wave G7a device-memory FP8 local-row mirror (RoceOptions).
bool make_fabric(CudaDevice& dev, uint16_t port, uint64_t staging, uint64_t scratch, Fabric* f,
                 uint32_t fp8_local_dev_mask = 3u) {
    roce::RoceOptions o;
    o.staging_bytes      = staging;
    o.connect_timeout_ms = 30000;
    o.op_timeout_ms      = 30000;
    // STATOR_ROCE_TIMEOUT_MS / STATOR_ROCE_CONNECT_TIMEOUT_MS override (e.g. 180000 under compute-sanitizer).
    const roce::RoceOptions env = roce::options_from_env();
    if (std::getenv("STATOR_ROCE_TIMEOUT_MS") != nullptr) o.op_timeout_ms = env.op_timeout_ms;
    if (std::getenv("STATOR_ROCE_CONNECT_TIMEOUT_MS") != nullptr) o.connect_timeout_ms = env.connect_timeout_ms;
    f->scratch           = scratch;
    Status st[2];
    on_both([&](int r) {
        Endpoint&         e  = f->ep[r];
        roce::RoceOptions ro = o;  // per-rank copy (both ranks run concurrently)
        ro.fp8_local_dev     = ((fp8_local_dev_mask >> r) & 1u) != 0u;
        st[r] = RoceCollective::create(loop_cfg(r, "prop-collective-roce", port), ro, &e.comm);
        if (st[r].ok()) st[r] = CudaStream::create(dev, &e.stream);
        if (st[r].ok()) st[r] = dev.alloc_device(scratch, 256, &e.a);
        if (st[r].ok()) st[r] = dev.alloc_device(scratch, 256, &e.b);
        if (st[r].ok()) st[r] = dev.alloc_device(scratch, 256, &e.c);
        if (st[r].ok()) st[r] = dev.alloc_device(scratch, 256, &e.x);
        if (st[r].ok()) st[r] = dev.alloc_device(scratch, 256, &e.xr);
        if (st[r].ok()) st[r] = dev.alloc_device(scratch, 256, &e.inj);
        // Both ranks finish their synchronous allocations before either can launch a spinning doorbell kernel.
        if (st[r].ok() && e.comm) st[r] = e.comm->barrier();
    });
    for (int r = 0; r < 2; ++r) {
        if (!st[r].ok()) {
            std::fprintf(stderr, "make_fabric(port %u, rank %d): %s\n", static_cast<unsigned>(port), r,
                         st[r].message.c_str());
            return false;
        }
    }
    if (!f->ep[0].comm->gpu_ready() || !f->ep[1].comm->gpu_ready()) {
        std::fprintf(stderr, "make_fabric: staging is not GPU-mapped\n");
        return false;
    }
    // Wave G7a: the requested mirror configuration must be the one under test (a silent cudaMalloc fallback would drop
    // the coverage of one FP8 combine read path).
    for (int r = 0; r < 2; ++r) {
        const bool want = ((fp8_local_dev_mask >> r) & 1u) != 0u;
        if (f->ep[r].comm->fp8_local_dev() != want) {
            std::fprintf(stderr, "make_fabric(port %u, rank %d): fp8_local_dev %d, expected %d\n",
                         static_cast<unsigned>(port), r, f->ep[r].comm->fp8_local_dev() ? 1 : 0, want ? 1 : 0);
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------
// Property 1: collective parity
// ---------------------------------------------------------------------------------------------------------------------
struct CollTrial {
    uint32_t             op       = roce::kRoceOpSumF32;
    uint64_t             count    = 0;
    bool                 in_place = false;
    uint32_t             mode     = 0;
    uint64_t             off_in   = 0;  // byte offsets (element multiples)
    uint64_t             off_out  = 0;
    std::vector<uint8_t> in[2];
};

std::string show_trial(const CollTrial& t) {
    char buf[200];
    std::snprintf(buf, sizeof(buf), "op=%s count=%llu in_place=%d mode=%u off_in=%llu off_out=%llu", op_name(t.op),
                  static_cast<unsigned long long>(t.count), t.in_place ? 1 : 0, t.mode,
                  static_cast<unsigned long long>(t.off_in), static_cast<unsigned long long>(t.off_out));
    return buf;
}

CollTrial gen_trial(prop::Rng& r, const std::vector<uint64_t>& counts, uint64_t random_max) {
    CollTrial      t;
    const uint32_t ops[3] = {roce::kRoceOpSumF32, roce::kRoceOpSumBF16, roce::kRoceOpGatherBF16};
    t.op                  = ops[r.below(3)];
    t.count               = r.chance(3, 4) ? r.pick(counts) : prop::log_uniform_u64(r, random_max);
    if (t.count >= kMiB && !r.chance(1, 4)) t.count = r.pick(counts) % kMiB;  // keep 1M-element trials rare
    t.in_place = r.chance(1, 2);
    t.mode     = static_cast<uint32_t>(r.below(4));
    const uint64_t elem = op_elem(t.op);
    t.off_in  = r.chance(1, 3) ? r.below(9) * elem : 0;
    t.off_out = r.chance(1, 3) ? r.below(9) * elem : 0;
    gen_inputs(r, t.op, t.count, t.mode, t.in);
    return t;
}

bool run_trial(Fabric& f, const CollTrial& t, std::string* why) {
    const uint64_t       elem      = op_elem(t.op);
    const uint64_t       bytes     = t.count * elem;
    const uint64_t       out_bytes = (t.op == roce::kRoceOpGatherBF16) ? 2 * bytes : bytes;
    std::vector<uint8_t> out[2], send_after[2];
    Status               st[2];
    on_both([&](int r) {
        Endpoint&        e    = f.ep[r];
        const BufferView outv = e.b.view(t.off_out, out_bytes);
        BufferView       sendv;
        if (t.in_place) {
            sendv = (t.op == roce::kRoceOpGatherBF16) ? outv.slice(static_cast<uint64_t>(r) * bytes, bytes) : outv;
        } else {
            sendv = e.a.view(t.off_in, bytes);
        }
        out[r].assign(out_bytes, 0);
        send_after[r].assign(bytes, 0);
        Status s = e.stream->memset_async(e.b.view(), 0xCD, f.scratch);  // poison the output region
        if (s.ok()) s = e.stream->copy_h2d_async(sendv, t.in[r].data(), bytes);
        if (s.ok()) {
            if (t.op == roce::kRoceOpGatherBF16) {
                s = e.comm->all_gather_bf16(sendv, outv, t.count, *e.stream);
            } else {
                s = e.comm->all_reduce(sendv, outv, t.count, t.op == roce::kRoceOpSumF32 ? DType::F32 : DType::BF16,
                                       *e.stream);
            }
        }
        if (s.ok()) s = e.stream->copy_d2h_async(out[r].data(), outv, out_bytes);
        if (s.ok() && !t.in_place) s = e.stream->copy_d2h_async(send_after[r].data(), sendv, bytes);
        if (s.ok()) s = e.stream->synchronize();
        st[r] = s;
    });
    for (int r = 0; r < 2; ++r) {
        if (!st[r].ok()) {
            if (why) *why = "rank " + std::to_string(r) + ": " + st[r].message;
            return false;
        }
        if (!f.ep[r].comm->healthy()) {  // a faulted doorbell kernel exits without writing; synchronize() succeeds
            if (why) *why = "rank " + std::to_string(r) + " unhealthy: " + f.ep[r].comm->last_error();
            return false;
        }
    }
    if (out[0] != out[1]) {
        if (why) *why = "rank 0 and rank 1 outputs differ (bitwise)";
        return false;
    }
    if (!t.in_place && (send_after[0] != t.in[0] || send_after[1] != t.in[1])) {
        if (why) *why = "out-of-place send buffer was modified";
        return false;
    }
    return check_reference(t.op, t.count, t.in, out[0], why);
}

bool prop_parity(Fabric& f, const prop::Config& cfg, const char* name, const std::vector<uint64_t>& counts,
                 uint64_t random_max) {
    return prop::check<CollTrial>(
        name, cfg, [&](prop::Rng& r) { return gen_trial(r, counts, random_max); },
        [&](const CollTrial& t, std::string* why) { return run_trial(f, t, why); },
        [](const CollTrial& t) { return show_trial(t); });
}

// Deterministic sweep: every listed count x {f32, bf16, gather} x {in-place, out-of-place} runs at least once
// (the randomized property above samples the same space but may skip the 1M-element shapes for a given seed).
bool prop_fixed_shapes(Fabric& f, uint64_t seed, const char* name, const std::vector<uint64_t>& counts) {
    const uint32_t ops[3] = {roce::kRoceOpSumF32, roce::kRoceOpSumBF16, roce::kRoceOpGatherBF16};
    uint32_t       idx    = 0;
    for (const uint64_t n : counts) {
        for (const uint32_t op : ops) {
            for (int in_place = 0; in_place < 2; ++in_place, ++idx) {
                prop::Rng rng(prop::trial_seed(seed, idx));
                CollTrial t;
                t.op       = op;
                t.count    = n;
                t.in_place = in_place != 0;
                t.mode     = idx % 4;
                t.off_in   = (idx % 3 == 1) ? op_elem(op) : 0;  // mix vector and scalar paths
                t.off_out  = (idx % 5 == 2) ? 3 * op_elem(op) : 0;
                gen_inputs(rng, t.op, t.count, t.mode, t.in);
                std::string why;
                if (!run_trial(f, t, &why)) {
                    std::fprintf(stderr, "[PROP FAIL] %s\n  input  : %s\n  reason : %s\n", name, show_trial(t).c_str(),
                                 why.c_str());
                    return false;
                }
            }
        }
    }
    std::printf("[prop] PASS %s (%u fixed shapes)\n", name, idx);
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------
// Property 2: CUDA graph capture & replay
// ---------------------------------------------------------------------------------------------------------------------
struct GraphCase {
    uint32_t op;        // kRoceOpSumF32 / kRoceOpSumBF16 / kRoceOpGatherBF16 / kRoceOpHcWriteBF16
    uint64_t count;     // elements per rank (hc_write: rows * d_model)
    uint32_t rows;      // hc_write only (default strides, y_discard = false)
    uint32_t d_model;
    uint32_t hc_count;
    uint32_t burst;     // back-to-back replays without host sync
};

struct GraphRun {
    // Per replay: [collective result (y / gather recv) | hc_write X]; ref_out = unfused all_reduce_bf16 + replica.
    std::vector<std::vector<uint8_t>> graph_out, eager_out, ref_out;
    std::vector<uint8_t>              burst_out;
    uint64_t                          burst_delta = 0;
    std::string                       error;
};

// One collective of the case, issued into the current stream (eager or under capture).
Status graph_issue(Endpoint& e, const GraphCase& gc, const BufferView& work, const BufferView& recv,
                   const BufferView& x, const BufferView& inj) {
    if (gc.op == roce::kRoceOpGatherBF16) return e.comm->all_gather_bf16(work, recv, gc.count, *e.stream);
    if (gc.op == roce::kRoceOpHcWriteBF16) {
        CollectiveHcWrite w;
        w.x        = x;
        w.inj      = inj;
        w.rows     = gc.rows;
        w.d_model  = gc.d_model;
        w.hc_count = gc.hc_count;
        return e.comm->all_reduce_bf16_hc_write(work, w, *e.stream);
    }
    return e.comm->all_reduce(work, work, gc.count, gc.op == roce::kRoceOpSumF32 ? DType::F32 : DType::BF16, *e.stream);
}

#define GR_CUDA(expr)                                                                                  \
    do {                                                                                               \
        const cudaError_t e__ = (expr);                                                                \
        if (e__ != cudaSuccess) {                                                                      \
            run->error = std::string(#expr) + ": " + cudaGetErrorString(e__);                          \
            return;                                                                                    \
        }                                                                                              \
    } while (0)
#define GR_OK(expr)                                                                                    \
    do {                                                                                               \
        const Status s__ = (expr);                                                                     \
        if (!s__.ok()) {                                                                               \
            run->error = std::string(#expr) + ": " + s__.message;                                      \
            return;                                                                                    \
        }                                                                                              \
    } while (0)

void graph_rank(Fabric& f, int r, const GraphCase& gc, uint32_t replays, uint64_t seed, GraphRun* run) {
    Endpoint&          e       = f.ep[r];
    const cudaStream_t cs      = static_cast<cudaStream_t>(e.stream->raw_stream());
    const uint64_t     h       = f.scratch / 2;
    const bool         gather  = gc.op == roce::kRoceOpGatherBF16;
    const bool         hcw     = gc.op == roce::kRoceOpHcWriteBF16;
    const uint64_t     bytes   = gc.count * op_elem(gc.op);
    const uint64_t     res     = gather ? 2 * bytes : bytes;  // collective result: y or gather recv
    const uint64_t     x_bytes = hcw ? static_cast<uint64_t>(gc.rows) * gc.hc_count * gc.d_model * 2 : 0;
    const uint64_t     i_bytes = hcw ? static_cast<uint64_t>(gc.rows) * gc.hc_count * 2 : 0;
    const uint64_t     out_len = res + x_bytes;
    if (bytes == 0 || res > h || x_bytes > h || i_bytes > h || (hcw && gc.count != uint64_t(gc.rows) * gc.d_model)) {
        run->error = "graph case does not fit the scratch layout";
        return;
    }
    // Regions (h = scratch / 2). Graph: input -> g_work (-> g_recv) -> g_out (+ g_x -> g_xout). Eager: input ->
    // e_work (-> e_recv) (+ x_init -> e_x). Unfused hc reference: input -> u_y (all_reduce_bf16) + x_init -> u_x.
    const BufferView input  = e.a.view(0, bytes);
    const BufferView e_work = e.a.view(h, bytes);
    const BufferView g_work = e.b.view(0, bytes);
    const BufferView g_recv = e.b.view(h, res);
    const BufferView g_out  = e.c.view(0, res);
    const BufferView g_xout = e.c.view(h, x_bytes);
    const BufferView x_init = e.x.view(0, x_bytes);
    const BufferView g_x    = e.x.view(h, x_bytes);
    const BufferView e_x    = e.xr.view(0, x_bytes);
    const BufferView u_x    = e.xr.view(h, x_bytes);
    const BufferView inj    = e.inj.view(0, i_bytes);
    const BufferView e_recv = e.inj.view(h, res);  // gather eager recv; hc: unfused y (u_y)

    // Eager warm-up on zero inputs before capture.
    {
        std::vector<uint8_t> zeros(std::max<uint64_t>(std::max(bytes, x_bytes), i_bytes), 0);
        GR_OK(e.stream->copy_h2d_async(g_work, zeros.data(), bytes));
        if (hcw) {
            GR_OK(e.stream->copy_h2d_async(g_x, zeros.data(), x_bytes));
            GR_OK(e.stream->copy_h2d_async(inj, zeros.data(), i_bytes));
        }
        GR_OK(graph_issue(e, gc, g_work, g_recv, g_x, inj));
        GR_OK(e.stream->synchronize());
    }
    GR_OK(e.comm->barrier());  // keep 1-GPU stream capture separate from peer's warmup kernel

    cudaGraph_t     graph = nullptr;
    cudaGraphExec_t exec  = nullptr;
    GR_CUDA(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal));
    Status cst;
    auto   cap_copy = [&](const BufferView& dst, const BufferView& src, uint64_t n) {
        if (!cst.ok() || n == 0) return;
        const cudaError_t ce = cudaMemcpyAsync(dst.dev_ptr(), src.dev_ptr(), n, cudaMemcpyDeviceToDevice, cs);
        if (ce != cudaSuccess) cst = Status::Err(ErrorCode::BackendError, cudaGetErrorString(ce));
    };
    cap_copy(g_work, input, bytes);
    cap_copy(g_x, x_init, x_bytes);  // hc_write: X re-seeded inside the graph -> every replay is deterministic
    if (cst.ok()) cst = graph_issue(e, gc, g_work, g_recv, g_x, inj);
    cap_copy(g_out, gather ? g_recv : g_work, res);
    cap_copy(g_xout, g_x, x_bytes);
    const cudaError_t end_e = cudaStreamEndCapture(cs, &graph);  // always end the capture
    if (!cst.ok() || end_e != cudaSuccess || graph == nullptr) {
        if (graph != nullptr) (void)cudaGraphDestroy(graph);
        run->error = "capture failed: " + (cst.ok() ? std::string(cudaGetErrorString(end_e)) : cst.message);
        return;
    }
    const cudaError_t ie = cudaGraphInstantiate(&exec, graph, 0ULL);
    (void)cudaGraphDestroy(graph);
    if (ie != cudaSuccess) {
        run->error = std::string("cudaGraphInstantiate: ") + cudaGetErrorString(ie);
        return;
    }
    GR_OK(e.comm->barrier());  // neither rank calls cudaGraphInstantiate/Destroy while peer launches spinning kernel

    std::vector<uint8_t>  in[2];
    std::vector<uint16_t> xh(x_bytes / 2), ih(i_bytes / 2);
    run->graph_out.assign(replays, {});
    run->eager_out.assign(replays, {});
    run->ref_out.assign(replays, {});
    for (uint32_t k = 0; k < replays; ++k) {
        prop::Rng rng(prop::trial_seed(seed, k));
        gen_inputs(rng, gc.op, gc.count, static_cast<uint32_t>(k % 4), in);  // identical on both ranks
        for (auto& v : xh) v = gen_bf16(rng, (k & 1u) != 0u);
        for (auto& v : ih) v = gen_bf16(rng, (k & 1u) != 0u);
        run->graph_out[k].assign(out_len, 0);
        run->eager_out[k].assign(out_len, 0);
        GR_OK(e.stream->copy_h2d_async(input, in[r].data(), bytes));
        if (hcw) {
            GR_OK(e.stream->copy_h2d_async(x_init, xh.data(), x_bytes));
            GR_OK(e.stream->copy_h2d_async(inj, ih.data(), i_bytes));
        }
        GR_CUDA(cudaGraphLaunch(exec, cs));
        // Eager call on the same input (mixed with replays on the same device-side sequence).
        GR_CUDA(cudaMemcpyAsync(e_work.dev_ptr(), input.dev_ptr(), bytes, cudaMemcpyDeviceToDevice, cs));
        if (hcw) GR_CUDA(cudaMemcpyAsync(e_x.dev_ptr(), x_init.dev_ptr(), x_bytes, cudaMemcpyDeviceToDevice, cs));
        GR_OK(graph_issue(e, gc, e_work, e_recv, e_x, inj));
        GR_OK(e.stream->copy_d2h_async(run->graph_out[k].data(), g_out, res));
        GR_OK(e.stream->copy_d2h_async(run->eager_out[k].data(), gather ? e_recv : e_work, res));
        if (hcw) {
            GR_OK(e.stream->copy_d2h_async(run->graph_out[k].data() + res, g_xout, x_bytes));
            GR_OK(e.stream->copy_d2h_async(run->eager_out[k].data() + res, e_x, x_bytes));
            // Unfused reference: all_reduce_bf16 + qw4_hc_write replica on the same inputs.
            run->ref_out[k].assign(out_len, 0);
            GR_CUDA(cudaMemcpyAsync(e_recv.dev_ptr(), input.dev_ptr(), bytes, cudaMemcpyDeviceToDevice, cs));
            GR_OK(e.comm->all_reduce_bf16(e_recv, static_cast<size_t>(gc.count), *e.stream));
            GR_CUDA(cudaMemcpyAsync(u_x.dev_ptr(), x_init.dev_ptr(), x_bytes, cudaMemcpyDeviceToDevice, cs));
            st_test_hc_write_ref<<<dim3((gc.d_model + 255u) / 256u, gc.rows), dim3(256), 0, cs>>>(
                u_x.dev_ptr<uint16_t>(), e_recv.dev_ptr<const uint16_t>(), inj.dev_ptr<const uint16_t>(), gc.rows,
                gc.d_model, gc.hc_count, gc.hc_count * gc.d_model, gc.d_model, gc.hc_count);
            GR_CUDA(cudaGetLastError());
            GR_OK(e.stream->copy_d2h_async(run->ref_out[k].data(), e_recv, res));
            GR_OK(e.stream->copy_d2h_async(run->ref_out[k].data() + res, u_x, x_bytes));
        }
        GR_OK(e.stream->synchronize());
    }
    // Burst: the inputs of the last replay stay in place; replay without any host sync in between.
    const uint64_t seq0 = e.comm->completed_seq();
    for (uint32_t i = 0; i < gc.burst; ++i) GR_CUDA(cudaGraphLaunch(exec, cs));
    GR_OK(e.stream->synchronize());
    run->burst_delta = e.comm->completed_seq() - seq0;
    run->burst_out.assign(out_len, 0);
    GR_OK(e.stream->copy_d2h_async(run->burst_out.data(), g_out, res));
    if (hcw) GR_OK(e.stream->copy_d2h_async(run->burst_out.data() + res, g_xout, x_bytes));
    GR_OK(e.stream->synchronize());
    GR_OK(e.comm->barrier());  // drain peer's burst graph before synchronous cudaGraphExecDestroy
    (void)cudaGraphExecDestroy(exec);
}

bool prop_graph(Fabric& f, const prop::Config& cfg) {
    bool           ok   = true;
    const uint64_t slot = f.ep[0].comm->slot_bytes();  // 16 KiB on the small fabric
    constexpr uint32_t kF32 = roce::kRoceOpSumF32, kBF16 = roce::kRoceOpSumBF16, kGAT = roce::kRoceOpGatherBF16,
                       kHCW = roce::kRoceOpHcWriteBF16;
    const GraphCase cases[] = {
        {kF32, (slot / 4) * 2 + 1234, 0, 0, 0, 1000},  // single-CTA (<= 64 KiB), 3 chunks, partial last chunk
        {kBF16, (slot / 2) * 2 + 999, 0, 0, 0, 1000},  // single-CTA, 3 chunks
        {kF32, 3, 0, 0, 0, 1000},                      // tiny
        {kF32, (slot / 4) * 9 + 77, 0, 0, 0, 200},     // > 64 KiB: multi-CTA pipeline, 10 chunks (ring wraps)
        {kBF16, (slot / 2) * 9 + 5, 0, 0, 0, 200},     // pipeline, 10 chunks
        {kGAT, (slot / 2) * 5 + 3, 0, 0, 0, 200},      // pipeline gather, 6 chunks
        {kGAT, 1000, 0, 0, 0, 500},                    // single-CTA gather
        {kHCW, 16ULL * 2048, 16, 2048, 4, 300},        // fused hc_write, exactly 64 KiB: single-CTA, 4 chunks
        {kHCW, 24ULL * 3000, 24, 3000, 4, 100},        // fused hc_write, pipeline, 9 chunks (rows split)
    };
    constexpr uint32_t kReplays = 64;
    for (const GraphCase& c : cases) {
        const uint64_t seed = prop::trial_seed(cfg.seed, 0x6A6Au + c.count + c.op);
        GraphRun       run[2];
        on_both([&](int r) { graph_rank(f, r, c, kReplays, seed, &run[r]); });
        std::string why;
        for (int r = 0; r < 2 && why.empty(); ++r) {
            if (!run[r].error.empty()) why = "rank " + std::to_string(r) + ": " + run[r].error;
            if (why.empty() && !f.ep[r].comm->healthy()) {
                why = "rank " + std::to_string(r) + " unhealthy: " + f.ep[r].comm->last_error();
            }
        }
        const bool     hcw    = c.op == kHCW;
        const uint32_t ref_op = hcw ? kBF16 : c.op;
        const size_t   res    = static_cast<size_t>(c.count * op_elem(c.op) * (c.op == kGAT ? 2u : 1u));
        std::vector<uint8_t> in[2];
        for (uint32_t k = 0; k < kReplays && why.empty(); ++k) {
            prop::Rng rng(prop::trial_seed(seed, k));
            gen_inputs(rng, c.op, c.count, static_cast<uint32_t>(k % 4), in);
            const std::vector<uint8_t> y(run[0].graph_out[k].begin(), run[0].graph_out[k].begin() + res);
            if (run[0].graph_out[k] != run[0].eager_out[k] || run[1].graph_out[k] != run[1].eager_out[k]) {
                why = "replay " + std::to_string(k) + ": graph output != eager output";
            } else if (run[0].graph_out[k] != run[1].graph_out[k]) {
                why = "replay " + std::to_string(k) + ": rank 0 != rank 1";
            } else if (!check_reference(ref_op, c.count, in, y, &why)) {
                why = "replay " + std::to_string(k) + ": " + why;
            } else if (hcw && (run[0].graph_out[k] != run[0].ref_out[k] || run[1].graph_out[k] != run[1].ref_out[k])) {
                why = "replay " + std::to_string(k) + ": fused hc_write != all_reduce_bf16 + qw4_hc_write replica";
            }
        }
        const uint64_t chunk_elems = slot / op_elem(c.op);
        const uint64_t chunks      = (c.count + chunk_elems - 1) / chunk_elems;
        if (why.empty()) {
            if (run[0].burst_out != run[0].graph_out[kReplays - 1] || run[1].burst_out != run[1].graph_out[kReplays - 1]) {
                why = "burst replay output != last mutating replay";
            } else if (run[0].burst_delta != c.burst * chunks || run[1].burst_delta != c.burst * chunks) {
                why = "burst seq delta " + std::to_string(run[0].burst_delta) + " / " +
                      std::to_string(run[1].burst_delta) + ", expected " + std::to_string(c.burst * chunks);
            }
        }
        if (!why.empty()) {
            std::fprintf(stderr, "[PROP FAIL] graph replay op=%s count=%llu: %s (seed %s)\n", op_name(c.op),
                         static_cast<unsigned long long>(c.count), why.c_str(), prop::hex64(cfg.seed).c_str());
            ok = false;
        } else {
            std::printf("[prop] PASS graph replay op=%s count=%llu chunks=%llu path=%s (%u mutating replays + %u "
                        "burst)\n",
                        op_name(c.op), static_cast<unsigned long long>(c.count),
                        static_cast<unsigned long long>(chunks),
                        roce::use_pipeline(c.count * op_elem(c.op), true) ? "pipeline" : "single-CTA", kReplays,
                        c.burst);
        }
    }
    return ok;
}

// ---------------------------------------------------------------------------------------------------------------------
// Property 3: broadcast & barrier
// ---------------------------------------------------------------------------------------------------------------------
struct BcastTrial {
    uint64_t             bytes = 0;
    int                  root  = 0;
    bool                 iface = false;  // true: CollectiveBackend::broadcast_bytes (root 0)
    std::vector<uint8_t> payload;
};

bool prop_broadcast(Fabric& f, const prop::Config& cfg) {
    return prop::check<BcastTrial>(
        "broadcast_bytes / broadcast_from + barrier (0 .. 1 MiB)", cfg,
        [](prop::Rng& r) {
            BcastTrial t;
            t.bytes = r.chance(1, 4) ? r.pick(std::vector<uint64_t>{0, 1, 17, 4096, 4097, kMiB})
                                     : prop::log_uniform_u64(r, kMiB);
            t.iface = r.chance(1, 3);
            t.root  = t.iface ? 0 : static_cast<int>(r.below(2));
            t.payload = r.bytes(static_cast<size_t>(t.bytes));
            return t;
        },
        [&](const BcastTrial& t, std::string* why) {
            std::vector<uint8_t> buf[2];
            Status               st[2];
            on_both([&](int r) {
                buf[r] = (r == t.root) ? t.payload : std::vector<uint8_t>(t.payload.size(), 0x3C);
                void* p = buf[r].empty() ? nullptr : buf[r].data();
                Status s = t.iface ? static_cast<CollectiveBackend&>(*f.ep[r].comm).broadcast_bytes(p, t.bytes)
                                   : f.ep[r].comm->broadcast_from(p, t.bytes, t.root);
                if (s.ok()) s = f.ep[r].comm->barrier();
                st[r] = s;
            });
            for (int r = 0; r < 2; ++r) {
                if (!st[r].ok()) {
                    *why = "rank " + std::to_string(r) + ": " + st[r].message;
                    return false;
                }
            }
            if (buf[0] != t.payload || buf[1] != t.payload) {
                *why = "payload mismatch after broadcast";
                return false;
            }
            return true;
        },
        [](const BcastTrial& t) {
            return "bytes=" + std::to_string(t.bytes) + " root=" + std::to_string(t.root) + " iface=" +
                   std::to_string(t.iface ? 1 : 0);
        });
}

// ---------------------------------------------------------------------------------------------------------------------
// Property 4: partial overlap rejected vs disjoint/adjacent slices accepted (regression for adjacent vs overlap span)
// ---------------------------------------------------------------------------------------------------------------------
struct OverlapTrial {
    uint64_t s_off   = 0;
    uint64_t d_off   = 0;
    uint64_t count   = 0;
    bool     is_f32  = false;
    bool     overlap = false;
};

bool prop_slice_overlap(Fabric& f, const prop::Config& cfg) {
    return prop::check<OverlapTrial>(
        "partial overlap vs disjoint/adjacent slice detection", cfg,
        [](prop::Rng& r) {
            OverlapTrial t;
            t.is_f32            = r.chance(1, 2);
            const uint64_t esz  = t.is_f32 ? 4ULL : 2ULL;
            t.count             = 4ULL + r.below(250ULL) * 2ULL;  // even >= 4 so span is 4B-aligned & >= 8B
            const uint64_t span = t.count * esz;
            t.s_off             = r.below(256ULL) * 4ULL;
            if (r.chance(1, 2)) {
                const uint64_t max_step = std::max<uint64_t>(1ULL, (span - 4ULL) / 4ULL);
                const uint64_t step     = (1ULL + r.below(max_step)) * 4ULL;
                t.d_off   = t.s_off + (step < span ? step : 4ULL);
                t.overlap = true;
            } else {
                t.d_off   = t.s_off + span + (r.chance(1, 2) ? 0ULL : (r.below(64ULL) * 4ULL));
                t.overlap = false;
            }
            return t;
        },
        [&](const OverlapTrial& t, std::string* why) {
            const DType    dt   = t.is_f32 ? DType::F32 : DType::BF16;
            const uint64_t esz  = t.is_f32 ? 4ULL : 2ULL;
            const uint64_t span = t.count * esz;
            if (t.overlap) {
                BufferView fake;
                fake.size     = 64 * kKiB;
                fake.dev_addr = 0x100000;
                const Status st = f.ep[0].comm->all_reduce(fake.slice(t.s_off, span), fake.slice(t.d_off, span),
                                                           t.count, dt, *f.ep[0].stream);
                if (st.code != ErrorCode::InvalidArgument) {
                    *why = "expected InvalidArgument on partial overlap, got " + std::to_string(static_cast<int>(st.code));
                    return false;
                }
                return true;
            }
            Status st[2];
            on_both([&](int r) {
                const BufferView sv = f.ep[r].a.view().slice(t.s_off, span);
                const BufferView dv = f.ep[r].a.view().slice(t.d_off, span);
                st[r] = f.ep[r].comm->all_reduce(sv, dv, t.count, dt, *f.ep[r].stream);
                if (st[r].ok()) st[r] = f.ep[r].stream->synchronize();
            });
            for (int r = 0; r < 2; ++r) {
                if (!st[r].ok()) {
                    *why = "rank " + std::to_string(r) + " adjacent/disjoint failed: " + st[r].message;
                    return false;
                }
            }
            return true;
        },
        [](const OverlapTrial& t) {
            return "s_off=" + std::to_string(t.s_off) + " d_off=" + std::to_string(t.d_off) + " count=" +
                   std::to_string(t.count) + " ov=" + std::to_string(t.overlap ? 1 : 0);
        });
}

// ---------------------------------------------------------------------------------------------------------------------
// Property 5: fused all_reduce_bf16_hc_write == all_reduce_bf16 + qw4_hc_write (bitwise, both ranks)
// ---------------------------------------------------------------------------------------------------------------------
struct HcTrial {
    uint32_t              rows         = 0;
    uint32_t              d_model      = 1;
    uint32_t              hc_count     = 1;
    uint32_t              x_row_stride = 0;  // 0 = hc_count * d_model
    uint32_t              inj_stride   = 0;  // 0 = hc_count
    uint32_t              y_stride     = 0;  // 0 or d_model
    bool                  y_discard    = false;
    uint32_t              mode         = 0;
    std::vector<uint8_t>  y[2];              // per-rank BF16 partials
    std::vector<uint16_t> x, inj;            // replicated HC state / injection weights
};

uint64_t hc_x_rs(const HcTrial& t) { return t.x_row_stride != 0 ? t.x_row_stride : uint64_t(t.hc_count) * t.d_model; }
uint64_t hc_inj_s(const HcTrial& t) { return t.inj_stride != 0 ? t.inj_stride : t.hc_count; }

std::string show_hc(const HcTrial& t) {
    char buf[220];
    std::snprintf(buf, sizeof(buf),
                  "rows=%u d_model=%u hc=%u x_row_stride=%u inj_stride=%u y_stride=%u y_discard=%d mode=%u", t.rows,
                  t.d_model, t.hc_count, t.x_row_stride, t.inj_stride, t.y_stride, t.y_discard ? 1 : 0, t.mode);
    return buf;
}

// Values for a fixed shape: per-rank y partials (mode 0..3), replicated X / inj (edge values in mode 1).
void fill_hc_values(prop::Rng& r, HcTrial* t) {
    const uint64_t n = uint64_t(t->rows) * t->d_model;
    gen_inputs(r, roce::kRoceOpSumBF16, n, t->mode, t->y);
    const uint64_t x_el   = t->rows != 0 ? (t->rows - 1u) * hc_x_rs(*t) + uint64_t(t->hc_count) * t->d_model : 0;
    const uint64_t inj_el = t->rows != 0 ? (t->rows - 1u) * hc_inj_s(*t) + t->hc_count : 0;
    t->x.resize(x_el);
    t->inj.resize(inj_el);
    for (auto& v : t->x) v = gen_bf16(r, t->mode == 1);
    for (auto& v : t->inj) v = gen_bf16(r, t->mode == 1);
}

HcTrial gen_hc(prop::Rng& r, uint64_t half_scratch) {
    HcTrial t;
    static const std::vector<uint64_t> dms = {1, 2, 3, 7, 8, 9, 64, 127, 1000, 2048, 2051, 4099};
    t.d_model  = static_cast<uint32_t>(r.chance(2, 3) ? r.pick(dms) : r.range(1, 5000));
    t.hc_count = static_cast<uint32_t>(r.range(1, 4));
    t.x_row_stride = r.chance(1, 2) ? 0u : t.hc_count * t.d_model + static_cast<uint32_t>(r.below(17));
    t.inj_stride   = r.chance(1, 2) ? 0u : t.hc_count + static_cast<uint32_t>(r.below(5));
    t.y_stride     = r.chance(1, 2) ? 0u : t.d_model;
    t.y_discard    = r.chance(1, 3);
    t.mode         = static_cast<uint32_t>(r.below(4));
    // rows: 0 (no-op), decode c = 1..16, or prefill up to what the scratch holds (y and X both <= half_scratch).
    const uint64_t x_rs     = hc_x_rs(t);
    const uint64_t max_rows = std::min<uint64_t>(half_scratch / (2 * x_rs), half_scratch / (2 * uint64_t(t.d_model)));
    if (r.chance(1, 20)) {
        t.rows = 0;
    } else if (r.chance(1, 2)) {
        t.rows = static_cast<uint32_t>(r.range(1, 16));
    } else {
        t.rows = static_cast<uint32_t>(1 + prop::log_uniform_u64(r, 4096));
    }
    t.rows = static_cast<uint32_t>(std::min<uint64_t>(t.rows, max_rows));
    fill_hc_values(r, &t);
    return t;
}

bool run_hc_trial(Fabric& f, const HcTrial& t, std::string* why);  // defined below

// Fixed-shape hc_write regressions: the exact replay inputs of the 9f20301 Spark failures (shape + value mode), run on
// every fabric whose scratch holds them. Rows 503 x d 2085 is a single 2 MB pipelined chunk on 4 MiB slots (129 chunks
// on 16 KiB slots); rows 67 x d 3876 with y_discard covers the per-rank y semantics of discard.
bool prop_hc_regressions(Fabric& f, uint64_t seed, const char* fabric) {
    struct Shape {
        uint32_t rows, d_model, hc_count, x_row_stride, inj_stride, y_stride;
        bool     y_discard;
        uint32_t mode;
    };
    const Shape shapes[] = {
        {503, 2085, 2, 0, 0, 0, false, 3},     // replay STATOR_PROP_SEED=24671985957937190 (16 MiB staging)
        {67, 3876, 2, 7759, 5, 3876, true, 0},  // replay STATOR_PROP_SEED=24766843092171388 (64 KiB staging)
        {67, 3876, 2, 7759, 5, 3876, false, 1}, // same geometry, y written back, edge values
        // Wave 3 uint4 fast path, Qwen4 geometry d_model 2048 hc 4 (shapes larger than the fabric scratch are
        // skipped: big fabric holds R <= 256, small R <= 64). Decode R = 1..16: single-CTA; R >= 32 is > 64 KiB:
        // pipeline (small fabric: 16 KiB slots -> 4 .. 16 chunks, e0 splits at multiples of 2048 elements).
        {1, 2048, 4, 0, 0, 0, false, 0},
        {2, 2048, 4, 0, 0, 2048, true, 1},
        {5, 2048, 4, 0, 0, 0, false, 2},
        {16, 2048, 4, 0, 0, 2048, true, 3},
        {16, 2048, 4, 0, 0, 0, false, 1},
        {33, 2048, 4, 0, 0, 0, false, 0},
        {64, 2048, 4, 0, 0, 2048, true, 2},
        {64, 2048, 4, 8200, 4, 0, false, 1},     // padded, 8-aligned X rows: still vector
        {64, 2048, 4, 8196, 6, 0, false, 3},     // X stride not a multiple of 8: scalar fallback
        {128, 2048, 4, 0, 0, 0, false, 0},
        {128, 2048, 4, 0, 0, 2048, true, 1},
        {255, 2048, 4, 0, 0, 0, false, 2},
        {256, 2048, 4, 0, 0, 2048, true, 3},
        {256, 2048, 4, 0, 0, 0, false, 1},
        {40, 1000, 4, 0, 0, 0, false, 0},        // d_model % 8 == 0 (1000 = 125 x 8), not a power of two: vector
        {40, 1004, 4, 0, 0, 0, false, 1},        // d_model % 8 != 0: scalar
    };
    const uint64_t half = f.scratch / 2;
    bool           ok   = true;
    uint32_t       idx  = 0;
    for (const Shape& s : shapes) {
        HcTrial t;
        t.rows         = s.rows;
        t.d_model      = s.d_model;
        t.hc_count     = s.hc_count;
        t.x_row_stride = s.x_row_stride;
        t.inj_stride   = s.inj_stride;
        t.y_stride     = s.y_stride;
        t.y_discard    = s.y_discard;
        t.mode         = s.mode;
        if (uint64_t(t.rows) * hc_x_rs(t) * 2 > half || uint64_t(t.rows) * t.d_model * 2 > half) continue;
        prop::Rng rng(prop::trial_seed(seed, 0xFEEDu + idx++));
        fill_hc_values(rng, &t);
        std::string why;
        if (!run_hc_trial(f, t, &why)) {
            std::fprintf(stderr, "[PROP FAIL] hc_write regression (%s)\n  input  : %s\n  reason : %s\n", fabric,
                         show_hc(t).c_str(), why.c_str());
            ok = false;
        }
    }
    if (ok) std::printf("[prop] PASS hc_write fixed replay regressions (%s, %u shapes)\n", fabric, idx);
    return ok;
}

bool run_hc_trial(Fabric& f, const HcTrial& t, std::string* why) {
    const uint64_t n      = uint64_t(t.rows) * t.d_model;
    const uint64_t nb     = n * 2;
    const uint64_t xb     = t.x.size() * 2;
    const uint64_t ib     = t.inj.size() * 2;
    const uint64_t chunk  = f.ep[0].comm->slot_bytes() / 2;
    const uint64_t chunks = (n + chunk - 1) / chunk;
    std::vector<uint8_t>  y_f[2], y_u[2];
    std::vector<uint16_t> x_f[2], x_u[2];
    uint64_t              seq0[2] = {0, 0}, seq1[2] = {0, 0};
    Status                st[2];
    on_both([&](int r) {
        Endpoint&          e  = f.ep[r];
        const cudaStream_t cs = static_cast<cudaStream_t>(e.stream->raw_stream());
        y_f[r].assign(nb, 0);
        y_u[r].assign(nb, 0);
        x_f[r].assign(t.x.size(), 0);
        x_u[r].assign(t.x.size(), 0);
        seq0[r] = e.comm->completed_seq();
        CollectiveHcWrite w;
        w.x            = e.x.view(0, std::max<uint64_t>(xb, 2));
        w.inj          = e.inj.view(0, std::max<uint64_t>(ib, 2));
        w.rows         = t.rows;
        w.d_model      = t.d_model;
        w.hc_count     = t.hc_count;
        w.x_row_stride = t.x_row_stride;
        w.inj_stride   = t.inj_stride;
        w.y_stride     = t.y_stride;
        w.y_discard    = t.y_discard;
        const BufferView yv = e.a.view(0, std::max<uint64_t>(nb, 2));
        Status s;
        if (n > 0) {
            s = e.stream->copy_h2d_async(yv, t.y[r].data(), nb);
            if (s.ok()) s = e.stream->copy_h2d_async(e.x.view(), t.x.data(), xb);
            if (s.ok()) s = e.stream->copy_h2d_async(e.inj.view(), t.inj.data(), ib);
        }
        if (s.ok()) s = e.comm->all_reduce_bf16_hc_write(yv, w, *e.stream);  // fused
        if (s.ok() && n > 0) {
            s = e.stream->copy_d2h_async(y_f[r].data(), yv, nb);
            if (s.ok()) s = e.stream->copy_d2h_async(x_f[r].data(), e.x.view(), xb);
            // Unfused reference: all_reduce_bf16 + qw4_hc_write replica on identical inputs.
            if (s.ok()) s = e.stream->copy_h2d_async(e.b.view(), t.y[r].data(), nb);
            if (s.ok()) s = e.stream->copy_h2d_async(e.xr.view(), t.x.data(), xb);
            if (s.ok()) s = e.comm->all_reduce_bf16(e.b.view(0, nb), static_cast<size_t>(n), *e.stream);
            if (s.ok()) {
                st_test_hc_write_ref<<<dim3((t.d_model + 255u) / 256u, t.rows), dim3(256), 0, cs>>>(
                    e.xr.view().dev_ptr<uint16_t>(), e.b.view().dev_ptr<const uint16_t>(),
                    e.inj.view().dev_ptr<const uint16_t>(), t.rows, t.d_model, t.hc_count,
                    static_cast<uint32_t>(hc_x_rs(t)), t.d_model, static_cast<uint32_t>(hc_inj_s(t)));
                const cudaError_t ce = cudaGetLastError();
                if (ce != cudaSuccess) s = Status::Err(ErrorCode::BackendError, cudaGetErrorString(ce));
            }
            if (s.ok()) s = e.stream->copy_d2h_async(y_u[r].data(), e.b.view(), nb);
            if (s.ok()) s = e.stream->copy_d2h_async(x_u[r].data(), e.xr.view(), xb);
        }
        if (s.ok()) s = e.stream->synchronize();
        seq1[r] = e.comm->completed_seq();
        st[r]   = s;
    });
    for (int r = 0; r < 2; ++r) {
        if (!st[r].ok()) {
            *why = "rank " + std::to_string(r) + ": " + st[r].message;
            return false;
        }
        if (seq1[r] - seq0[r] != 2 * chunks) {
            *why = "rank " + std::to_string(r) + ": seq advanced by " + std::to_string(seq1[r] - seq0[r]) +
                   ", expected " + std::to_string(2 * chunks);
            return false;
        }
    }
    // A GPU doorbell fault (e.g. a timed-out wait) makes the kernel skip its combine silently; report it as such
    // instead of as a data mismatch.
    for (int r = 0; r < 2; ++r) {
        if (!f.ep[r].comm->healthy()) {
            *why = "rank " + std::to_string(r) + " unhealthy: " + f.ep[r].comm->last_error();
            return false;
        }
    }
    if (n == 0) return true;
    // With y_discard the fused y keeps each rank's OWN partial (checked per rank below), so y_f is rank-specific.
    if (y_u[0] != y_u[1] || x_u[0] != x_u[1] || x_f[0] != x_f[1] || (!t.y_discard && y_f[0] != y_f[1])) {
        *why = std::string("rank 0 and rank 1 differ (bitwise):") + (y_u[0] != y_u[1] ? " unfused-y" : "") +
               (x_u[0] != x_u[1] ? " unfused-X" : "") + (x_f[0] != x_f[1] ? " fused-X" : "") +
               (!t.y_discard && y_f[0] != y_f[1] ? " fused-y" : "");
        return false;
    }
    if (!check_reference(roce::kRoceOpSumBF16, n, t.y, y_u[0], why)) return false;
    if (x_f[0] != x_u[0]) {
        for (size_t i = 0; i < x_f[0].size(); ++i) {
            if (x_f[0][i] != x_u[0][i]) {
                char buf[160];
                std::snprintf(buf, sizeof(buf), "X[%zu]: fused %04x != unfused %04x", i,
                              static_cast<unsigned>(x_f[0][i]), static_cast<unsigned>(x_u[0][i]));
                *why = buf;
                break;
            }
        }
        return false;
    }
    for (int r = 0; r < 2; ++r) {
        if (y_f[r] != (t.y_discard ? t.y[r] : y_u[r])) {
            *why = t.y_discard ? "y_discard modified y" : "fused y != all_reduce_bf16 y";
            return false;
        }
    }
    return true;
}

bool prop_hc_write(Fabric& f, const prop::Config& cfg, const char* name) {
    const uint64_t half = f.scratch / 2;
    return prop::check<HcTrial>(
        name, cfg, [&](prop::Rng& r) { return gen_hc(r, half); },
        [&](const HcTrial& t, std::string* why) { return run_hc_trial(f, t, why); },
        [](const HcTrial& t) { return show_hc(t); });
}

// ---------------------------------------------------------------------------------------------------------------------
// Property 6: STATOR_NO_V24_ROCE_FAST=1 live rollback
// ---------------------------------------------------------------------------------------------------------------------
bool prop_rollback(Fabric& f, uint64_t seed, const std::vector<uint64_t>& counts) {
    const char* old     = std::getenv("STATOR_NO_V24_ROCE_FAST");
    const bool  had_old = old != nullptr;
    std::string saved   = had_old ? std::string(old) : std::string();
    ::setenv("STATOR_NO_V24_ROCE_FAST", "1", 1);  // set from the main thread only (no concurrent getenv writers)
    bool ok = !roce::roce_v24_fast_enabled();
    if (ok) {
        Status   st[2];
        uint64_t seq0[2] = {0, 0}, seq1[2] = {0, 0};
        on_both([&](int r) {
            Endpoint&         e = f.ep[r];
            CollectiveHcWrite w;
            w.x        = e.x.view();
            w.inj      = e.inj.view();
            w.rows     = 4;
            w.d_model  = 2048;
            w.hc_count = 4;
            seq0[r]    = e.comm->completed_seq();
            st[r]      = e.comm->all_reduce_bf16_hc_write(e.a.view(), w, *e.stream);
            seq1[r]    = e.comm->completed_seq();
        });
        for (int r = 0; r < 2; ++r) {
            if (st[r].code != ErrorCode::Unsupported || seq0[r] != seq1[r]) {
                std::fprintf(stderr, "[PROP FAIL] rollback: rank %d hc_write returned code %d (seq %llu -> %llu)\n",
                             r, static_cast<int>(st[r].code), static_cast<unsigned long long>(seq0[r]),
                             static_cast<unsigned long long>(seq1[r]));
                ok = false;
            }
        }
        if (ok) ok = prop_fixed_shapes(f, seed, "STATOR_NO_V24_ROCE_FAST=1: fixed multi-chunk shapes (v23 1-CTA)", counts);
    } else {
        std::fprintf(stderr, "[PROP FAIL] rollback: STATOR_NO_V24_ROCE_FAST=1 not observed\n");
    }
    if (had_old) {
        ::setenv("STATOR_NO_V24_ROCE_FAST", saved.c_str(), 1);
    } else {
        ::unsetenv("STATOR_NO_V24_ROCE_FAST");
    }
    // The v24 path resumes on the same communicator (device-side sequence stays consistent across mixed paths).
    if (ok) ok = prop_fixed_shapes(f, seed ^ 0x77ULL, "after rollback: fixed multi-chunk shapes (v24 path)", counts);
    if (ok) std::printf("[prop] PASS STATOR_NO_V24_ROCE_FAST=1 live rollback (hc_write Unsupported, v23 parity)\n");
    return ok;
}

// ---------------------------------------------------------------------------------------------------------------------
// Property 7 (Wave D lane D1): fused all_reduce_bf16_res_norm == all_reduce_bf16 + st_test_res_norm_ref (a replica of
// mg_rmsnorm_res_add_kernel), 0-bit diff on y / h_inout / x_out on both ranks, for every flag combination
// (post_centered, next_centered, next_w null / valid, y_discard), value modes 0..3 (NaN payloads, inf, subnormals,
// huge, cancellation in y / h / weights) and both the single-CTA (<= 64 KiB) and per-row pipeline (> 64 KiB) paths.
// ---------------------------------------------------------------------------------------------------------------------
struct RnTrial {
    uint32_t              rows          = 1;
    uint32_t              d_model       = 1;
    bool                  post_centered = true;
    bool                  next_centered = true;
    bool                  next          = true;
    bool                  y_discard     = false;
    uint32_t              mode          = 0;
    float                 post_eps      = 1e-8f;
    float                 next_eps      = 1e-5f;
    std::vector<uint8_t>  y[2];         // per-rank BF16 partials
    std::vector<uint16_t> h, pw, nw;    // replicated residual stream / weights
};

std::string show_rn(const RnTrial& t) {
    char buf[240];
    std::snprintf(buf, sizeof(buf),
                  "rows=%u d_model=%u post_centered=%d next_centered=%d next=%d y_discard=%d mode=%u post_eps=%g "
                  "next_eps=%g",
                  t.rows, t.d_model, t.post_centered ? 1 : 0, t.next_centered ? 1 : 0, t.next ? 1 : 0,
                  t.y_discard ? 1 : 0, t.mode, static_cast<double>(t.post_eps), static_cast<double>(t.next_eps));
    return buf;
}

void fill_rn_values(prop::Rng& r, RnTrial* t) {
    const uint64_t n    = uint64_t(t->rows) * t->d_model;
    const bool     edge = t->mode == 1;
    gen_inputs(r, roce::kRoceOpSumBF16, n, t->mode, t->y);
    t->h.resize(n);
    t->pw.resize(t->d_model);
    t->nw.resize(t->d_model);
    for (auto& v : t->h) v = gen_bf16(r, edge);
    for (auto& v : t->pw) v = gen_bf16(r, edge);
    for (auto& v : t->nw) v = gen_bf16(r, edge);
    t->post_eps = r.chance(1, 2) ? 1e-8f : 1e-6f;
    t->next_eps = r.chance(1, 2) ? 1e-5f : 1e-6f;
}

RnTrial gen_rn(prop::Rng& r, uint64_t slot_bytes) {
    static const std::vector<uint64_t> dms       = {1, 7, 8, 9, 256, 999, 1000, 1024, 2048, 4096, 6656, 8192};
    static const std::vector<uint64_t> rows_list = {1, 2, 4, 8, 16, 31, 32};
    RnTrial                            t;
    t.d_model               = static_cast<uint32_t>(r.chance(2, 3) ? r.pick(dms) : r.range(1, 8192));
    const uint64_t max_rows = slot_bytes / (2 * uint64_t(t.d_model));  // >= 1: slots are >= 16 KiB
    const uint64_t rows     = r.chance(2, 3) ? r.pick(rows_list) : r.range(1, 32);
    t.rows                  = static_cast<uint32_t>(std::min(rows, max_rows));
    t.post_centered         = r.chance(1, 2);
    t.next_centered         = r.chance(1, 2);
    t.next                  = r.chance(2, 3);
    t.y_discard             = r.chance(1, 3);
    t.mode                  = static_cast<uint32_t>(r.below(4));
    fill_rn_values(r, &t);
    return t;
}

// Buffers (all within scratch / 2): fused y = a[0], h = x[0], x_out = c[0]; unfused y = b[0], h = xr[0],
// x_out = c[half]; post_w = inj[0], next_w = inj[half].
bool run_rn_trial(Fabric& f, const RnTrial& t, std::string* why) {
    const uint64_t n    = uint64_t(t.rows) * t.d_model;
    const uint64_t nb   = n * 2;
    const uint64_t wb   = uint64_t(t.d_model) * 2;
    const uint64_t half = f.scratch / 2;
    if (n == 0 || nb > half || wb > half) {
        *why = "res_norm trial does not fit the scratch layout";
        return false;
    }
    std::vector<uint16_t> y_f[2], h_f[2], x_f[2], y_u[2], h_u[2], x_u[2];
    uint64_t              seq0[2] = {0, 0}, seq_mid[2] = {0, 0}, seq1[2] = {0, 0};
    Status                st[2];
    on_both([&](int r) {
        Endpoint&          e  = f.ep[r];
        const cudaStream_t cs = static_cast<cudaStream_t>(e.stream->raw_stream());
        for (auto* v : {&y_f[r], &h_f[r], &x_f[r], &y_u[r], &h_u[r], &x_u[r]}) v->assign(n, 0);
        const BufferView y   = e.a.view(0, nb);
        const BufferView h   = e.x.view(0, nb);
        const BufferView xo  = e.c.view(0, nb);
        const BufferView yu  = e.b.view(0, nb);
        const BufferView hu  = e.xr.view(0, nb);
        const BufferView xu  = e.c.view(half, nb);
        const BufferView pwv = e.inj.view(0, wb);
        const BufferView nwv = e.inj.view(half, wb);
        CollectiveResNorm d;
        d.post_w        = pwv;
        d.h_inout       = h;
        d.next_w        = t.next ? nwv : BufferView{};
        d.x_out         = t.next ? xo : BufferView{};
        d.rows          = t.rows;
        d.d_model       = t.d_model;
        d.post_eps      = t.post_eps;
        d.next_eps      = t.next_eps;
        d.post_centered = t.post_centered;
        d.next_centered = t.next_centered;
        d.y_discard     = t.y_discard;
        seq0[r]         = e.comm->completed_seq();
        Status s        = e.stream->copy_h2d_async(y, t.y[r].data(), nb);
        if (s.ok()) s = e.stream->copy_h2d_async(h, t.h.data(), nb);
        if (s.ok()) s = e.stream->copy_h2d_async(hu, t.h.data(), nb);
        if (s.ok()) s = e.stream->copy_h2d_async(pwv, t.pw.data(), wb);
        if (s.ok()) s = e.stream->copy_h2d_async(nwv, t.nw.data(), wb);
        if (s.ok()) s = e.stream->memset_async(xo, 0, nb);
        if (s.ok()) s = e.stream->memset_async(xu, 0, nb);
        if (s.ok()) s = e.comm->all_reduce_bf16_res_norm(y, d, *e.stream);  // fused
        if (s.ok()) s = e.stream->synchronize();
        seq_mid[r] = e.comm->completed_seq();
        // Unfused reference: all_reduce_bf16 + the mg_rmsnorm_res_add_kernel replica on identical inputs.
        if (s.ok()) s = e.stream->copy_h2d_async(yu, t.y[r].data(), nb);
        if (s.ok()) s = e.comm->all_reduce_bf16(yu, static_cast<size_t>(n), *e.stream);
        if (s.ok()) {
            st_test_res_norm_ref<<<t.rows, 256, 0, cs>>>(
                yu.dev_ptr<const uint16_t>(), pwv.dev_ptr<const uint16_t>(), hu.dev_ptr<uint16_t>(), t.d_model,
                t.post_eps, t.post_centered ? 2 : 1, t.next ? nwv.dev_ptr<const uint16_t>() : nullptr,
                t.next ? xu.dev_ptr<uint16_t>() : nullptr, t.next_eps, t.next_centered ? 2 : 1);
            const cudaError_t ce = cudaGetLastError();
            if (ce != cudaSuccess) s = Status::Err(ErrorCode::BackendError, cudaGetErrorString(ce));
        }
        if (s.ok()) s = e.stream->copy_d2h_async(y_f[r].data(), y, nb);
        if (s.ok()) s = e.stream->copy_d2h_async(h_f[r].data(), h, nb);
        if (s.ok()) s = e.stream->copy_d2h_async(x_f[r].data(), xo, nb);
        if (s.ok()) s = e.stream->copy_d2h_async(y_u[r].data(), yu, nb);
        if (s.ok()) s = e.stream->copy_d2h_async(h_u[r].data(), hu, nb);
        if (s.ok()) s = e.stream->copy_d2h_async(x_u[r].data(), xu, nb);
        if (s.ok()) s = e.stream->synchronize();
        seq1[r] = e.comm->completed_seq();
        st[r]   = s;
    });
    for (int r = 0; r < 2; ++r) {
        if (!st[r].ok()) {
            *why = "rank " + std::to_string(r) + ": " + st[r].message;
            return false;
        }
        if (!f.ep[r].comm->healthy()) {
            *why = "rank " + std::to_string(r) + " unhealthy: " + f.ep[r].comm->last_error();
            return false;
        }
        if (seq_mid[r] - seq0[r] != 1 || seq1[r] - seq_mid[r] != 1) {
            *why = "rank " + std::to_string(r) + ": seq advanced by " + std::to_string(seq_mid[r] - seq0[r]) +
                   " (fused) / " + std::to_string(seq1[r] - seq_mid[r]) + " (unfused), expected 1 / 1";
            return false;
        }
    }
    std::vector<uint8_t> yu_bytes(nb);
    std::memcpy(yu_bytes.data(), y_u[0].data(), nb);
    if (y_u[0] != y_u[1]) {
        *why = "unfused all_reduce_bf16 differs across ranks";
        return false;
    }
    if (!check_reference(roce::kRoceOpSumBF16, n, t.y, yu_bytes, why)) return false;
    auto first_diff = [&](const char* what, int r, const std::vector<uint16_t>& got, const std::vector<uint16_t>& ref) {
        for (size_t i = 0; i < got.size(); ++i) {
            if (got[i] != ref[i]) {
                char buf[200];
                std::snprintf(buf, sizeof(buf), "rank %d %s[%zu] (row %zu): fused %04x != unfused %04x", r, what, i,
                              i / t.d_model, static_cast<unsigned>(got[i]), static_cast<unsigned>(ref[i]));
                *why = buf;
                return true;
            }
        }
        return false;
    };
    for (int r = 0; r < 2; ++r) {
        if (first_diff("h_inout", r, h_f[r], h_u[r])) return false;
        if (t.next && first_diff("x_out", r, x_f[r], x_u[r])) return false;
        if (!t.next && first_diff("x_out(untouched)", r, x_f[r], std::vector<uint16_t>(n, 0))) return false;
        std::vector<uint16_t> y_expect(n);
        if (t.y_discard) {
            std::memcpy(y_expect.data(), t.y[r].data(), nb);  // y keeps the rank's own partial
        } else {
            y_expect = y_u[r];
        }
        if (first_diff(t.y_discard ? "y(discard)" : "y", r, y_f[r], y_expect)) return false;
    }
    if (h_f[0] != h_f[1] || (t.next && x_f[0] != x_f[1])) {
        *why = "fused h / x_out differ across ranks";
        return false;
    }
    return true;
}

// Deterministic sweep: rows x d_model x the full flag cross product (16 combos) on the given fabric, every shape that
// fits ONE slot; value mode rotates with the index.
bool prop_res_norm_sweep(Fabric& f, uint64_t seed, const char* name) {
    const uint64_t slot        = f.ep[0].comm->slot_bytes();
    const uint32_t rows_list[] = {1, 2, 4, 8, 16, 31, 32};
    const uint32_t dms[]       = {256, 1024, 2048, 6656};
    uint32_t       idx         = 0;
    for (const uint32_t rows : rows_list) {
        for (const uint32_t dm : dms) {
            if (uint64_t(rows) * dm * 2 > slot) continue;
            for (uint32_t flags = 0; flags < 16u; ++flags, ++idx) {
                prop::Rng rng(prop::trial_seed(seed, idx));
                RnTrial   t;
                t.rows          = rows;
                t.d_model       = dm;
                t.post_centered = (flags & 1u) != 0u;
                t.next_centered = (flags & 2u) != 0u;
                t.next          = (flags & 4u) != 0u;
                t.y_discard     = (flags & 8u) != 0u;
                t.mode          = idx % 4u;
                fill_rn_values(rng, &t);
                std::string why;
                if (!run_rn_trial(f, t, &why)) {
                    std::fprintf(stderr, "[PROP FAIL] %s\n  input  : %s\n  reason : %s\n", name, show_rn(t).c_str(),
                                 why.c_str());
                    return false;
                }
            }
        }
    }
    std::printf("[prop] PASS %s (%u fixed shapes)\n", name, idx);
    return true;
}

bool prop_res_norm(Fabric& f, const prop::Config& cfg, const char* name) {
    const uint64_t slot = f.ep[0].comm->slot_bytes();
    return prop::check<RnTrial>(
        name, cfg, [&](prop::Rng& r) { return gen_rn(r, slot); },
        [&](const RnTrial& t, std::string* why) { return run_rn_trial(f, t, why); },
        [](const RnTrial& t) { return show_rn(t); });
}

// Fit limits + live rollbacks: Unsupported with nothing rung on either rank (callers then run the unfused pair); the
// fused path resumes afterwards on the same communicator.
bool prop_res_norm_unsupported(Fabric& f, uint64_t seed) {
    const uint64_t slot = f.ep[0].comm->slot_bytes();
    struct Probe {
        const char* env;  // rollback flag to set, or nullptr
        uint32_t    rows;
        uint32_t    d_model;
    };
    const uint32_t over_rows = static_cast<uint32_t>(slot / (2 * 256)) + 1;  // one row past one slot at d 256
    const Probe    probes[]  = {
        {nullptr, 1, 8193},                        // d_model > 8192
        {nullptr, over_rows, 256},                 // > one staging slot
        {"STATOR_NO_MG_ROCE_FUSE", 4, 1024},       // rollback
        {"STATOR_NO_V24_ROCE_FAST", 4, 1024},      // v24 rollback also disables the fused path
    };
    bool ok = true;
    for (const Probe& pr : probes) {
        std::string saved;
        bool        had = false;
        if (pr.env != nullptr) {  // set from the main thread only (no concurrent getenv writers)
            const char* old = std::getenv(pr.env);
            had             = old != nullptr;
            if (had) saved = old;
            ::setenv(pr.env, "1", 1);
        }
        Status   st[2];
        uint64_t seq0[2] = {0, 0}, seq1[2] = {0, 0};
        on_both([&](int r) {
            Endpoint&         e = f.ep[r];
            CollectiveResNorm d;
            d.post_w  = e.inj.view(0, 2 * 8192);
            d.h_inout = e.x.view();
            d.rows    = pr.rows;
            d.d_model = pr.d_model;
            seq0[r]   = e.comm->completed_seq();
            st[r]     = e.comm->all_reduce_bf16_res_norm(e.a.view(), d, *e.stream);
            seq1[r]   = e.comm->completed_seq();
        });
        if (pr.env != nullptr) {
            if (had) {
                ::setenv(pr.env, saved.c_str(), 1);
            } else {
                ::unsetenv(pr.env);
            }
        }
        for (int r = 0; r < 2; ++r) {
            if (st[r].code != ErrorCode::Unsupported || seq0[r] != seq1[r]) {
                std::fprintf(stderr, "[PROP FAIL] res_norm %s rows=%u d=%u: rank %d code %d (seq %llu -> %llu)\n",
                             pr.env != nullptr ? pr.env : "fit", pr.rows, pr.d_model, r, static_cast<int>(st[r].code),
                             static_cast<unsigned long long>(seq0[r]), static_cast<unsigned long long>(seq1[r]));
                ok = false;
            }
        }
    }
    // The fused path resumes (flags unset again).
    if (ok) {
        prop::Rng rng(prop::trial_seed(seed, 0xD1u));
        RnTrial   t;
        t.rows    = static_cast<uint32_t>(std::min<uint64_t>(4, slot / (2 * 1024)));
        t.d_model = 1024;
        fill_rn_values(rng, &t);
        std::string why;
        if (!run_rn_trial(f, t, &why)) {
            std::fprintf(stderr, "[PROP FAIL] res_norm after rollback: %s (%s)\n", why.c_str(), show_rn(t).c_str());
            ok = false;
        }
    }
    if (ok) {
        std::printf("[prop] PASS res_norm Unsupported (d > 8192, > 1 slot, STATOR_NO_MG_ROCE_FUSE=1, "
                    "STATOR_NO_V24_ROCE_FAST=1) with nothing rung; fused path resumes\n");
    }
    return ok;
}

// ---------------------------------------------------------------------------------------------------------------------
// Property 8 (Wave G2a): fused all_reduce_bf16_res_norm + MXF4 (T = 1 / 2) == unfused all_reduce_bf16_res_norm (mxf4
// off, x_out written) + st_test_mxf4_quant_ref over that x_out, 0-bit diff on y / h_inout / x_out (or x_out untouched
// when empty / discarded) and on the WHOLE poisoned q / s / row_scale images (padded rows [rows, rows_padded) zero,
// stride padding untouched), both ranks, single launch (<= 64 KiB: CTA 0 spins, CTAs >= 1 zero-fill) and pipeline
// (> 64 KiB: rows_padded combine CTAs) paths, value modes 0..3 (NaN / inf rows -> qNaN row scale + zero codes,
// subnormals, cancellation) plus forced all-zero rows; each fused call advances seq by exactly 1.
// ---------------------------------------------------------------------------------------------------------------------
struct MxTrial {
    RnTrial  rn;                 // rows / d_model / norm flags / values (rn.next is always true)
    uint32_t terms       = 2;
    uint32_t rows_padded = 128;
    uint32_t x_mode      = 0;    // 0: x_out written, 1: x_out empty, 2: x_out valid + x_discard
    uint32_t pad         = 0;    // extra stride bytes (q_row + 16 pad, s_term / s_kt + 4 pad)
    uint32_t zero_row    = ~0u;  // row forced to exact zeros (y on both ranks and h), ~0u: none
    uint32_t rows_zero   = 0;    // Wave G10b CollectiveMxf4Out::rows_zero (0: rows_padded)
    uint32_t rz() const { return rows_zero == 0u ? rows_padded : rows_zero; }
    uint64_t q_row() const { return uint64_t(terms) * rn.d_model / 2u + uint64_t(pad) * 16u; }
    uint64_t s_term() const { return uint64_t(rows_padded) * 4u + uint64_t(pad) * 4u; }
    uint64_t s_kt() const { return uint64_t(terms) * s_term() + uint64_t(pad) * 4u; }
    uint64_t q_bytes() const { return uint64_t(rows_padded) * q_row(); }
    uint64_t s_bytes() const { return uint64_t(rn.d_model / 64u) * s_kt(); }
    uint64_t r_bytes() const { return uint64_t(rows_padded) * 4u; }
};

constexpr uint64_t kMxQBytes = 2304 * kKiB;  // >= 256 rows x (2 x 8192 / 2 + 16) B
constexpr uint64_t kMxSBytes = 512 * kKiB;   // >= 128 k-tiles x (2 x (256 x 4 + 4) + 4) B
constexpr uint64_t kMxRBytes = 4 * kKiB;     // >= 256 x 4 B
constexpr int      kMxPoison = 0xA5;
constexpr int      kMxXPoison = 0x7B;

struct MxBufs {
    CudaBuffer q, s, r, qr, sr, rr;  // fused / reference images
};

std::string show_mx(const MxTrial& t) {
    char buf[192];
    std::snprintf(buf, sizeof(buf), " terms=%u rows_padded=%u rows_zero=%u x_mode=%u pad=%u zero_row=%d", t.terms,
                  t.rows_padded, t.rows_zero, t.x_mode, t.pad, t.zero_row == ~0u ? -1 : static_cast<int>(t.zero_row));
    return show_rn(t.rn) + buf;
}

// ---- Wave G10b: CollectiveMxf4Out::rows_zero helpers (host) ----------------------------------------------------------
// A fused call with rows_zero = rz writes rows [0, rows) (quantized), zero-fills [rows, rz) and must leave [rz,
// rows_padded) untouched. Every reference below quantizes / zero-fills ALL rows_padded rows over a kMxPoison image, so
// mx_repoison_rows turns it into the exact expected image of an rz call by re-poisoning the bytes a row owns: q bytes
// [r * q_row, + T * d / 2) (stride padding is never written by anyone), its T * d / 64 scale words (slot-permuted) and
// row_scale[r]. q_row / s_term / s_kt in BYTES.
uint32_t mx_slot_host(uint32_t r) {  // == st_roce_mx_slot / CollectiveMxf4Out's slot(r)
    return (r & ~63u) | ((((r & 7u) << 1) | ((r >> 3) & 1u)) << 2) | ((r >> 4) & 3u);
}

void mx_repoison_rows(std::vector<uint8_t>* q, std::vector<uint8_t>* s, std::vector<uint8_t>* rs, uint32_t terms,
                      uint32_t d, uint64_t q_row, uint64_t s_term, uint64_t s_kt, uint32_t rz, uint32_t rows_padded) {
    for (uint32_t r = rz; r < rows_padded; ++r) {
        std::memset(q->data() + uint64_t(r) * q_row, kMxPoison, uint64_t(terms) * d / 2u);
        for (uint32_t kt = 0; kt < d / 64u; ++kt) {
            for (uint32_t t = 0; t < terms; ++t) {
                std::memset(s->data() + uint64_t(kt) * s_kt + uint64_t(t) * s_term + uint64_t(mx_slot_host(r)) * 4u,
                            kMxPoison, 4);
            }
        }
        std::memset(rs->data() + uint64_t(r) * 4u, kMxPoison, 4);
    }
}

// Explicit (reference-independent) check that rows [rows, rz) of a fused image are exact zeros. "" when they are.
std::string mx_pad_rows_zero(const std::vector<uint8_t>& q, const std::vector<uint8_t>& s,
                             const std::vector<uint8_t>& rs, uint32_t terms, uint32_t d, uint64_t q_row,
                             uint64_t s_term, uint64_t s_kt, uint32_t rows, uint32_t rz) {
    char buf[160];
    for (uint32_t r = rows; r < rz; ++r) {
        for (uint64_t i = 0; i < uint64_t(terms) * d / 2u; ++i) {
            if (q[uint64_t(r) * q_row + i] != 0) {
                std::snprintf(buf, sizeof(buf), "padded row %u: q byte %llu != 0", r,
                              static_cast<unsigned long long>(i));
                return buf;
            }
        }
        for (uint32_t kt = 0; kt < d / 64u; ++kt) {
            for (uint32_t t = 0; t < terms; ++t) {
                const uint64_t o = uint64_t(kt) * s_kt + uint64_t(t) * s_term + uint64_t(mx_slot_host(r)) * 4u;
                if ((s[o] | s[o + 1] | s[o + 2] | s[o + 3]) != 0) {
                    std::snprintf(buf, sizeof(buf), "padded row %u: scale word (kt %u, t %u) != 0", r, kt, t);
                    return buf;
                }
            }
        }
        if ((rs[4u * r] | rs[4u * r + 1] | rs[4u * r + 2] | rs[4u * r + 3]) != 0) {
            std::snprintf(buf, sizeof(buf), "padded row %u: row_scale != +0", r);
            return buf;
        }
    }
    return "";
}

// rows_zero choice: 0 (legacy), rows (no padding), round_up(rows, 64) (the Muse-Glimmer value), rows_padded, rows +
// {1, 31, 32, 33, 96, 127} (32-row pad-CTA boundaries) and uniform [rows, rows_padded]; always <= rows_padded.
uint32_t pick_rows_zero(prop::Rng& r, uint32_t rows, uint32_t rows_padded) {
    static const uint32_t kAdd[] = {1, 31, 32, 33, 96, 127};
    switch (r.below(6)) {
        case 0: return 0u;
        case 1: return rows;
        case 2: return std::min(rows_padded, (rows + 63u) & ~63u);
        case 3: return rows_padded;
        case 4: return std::min(rows_padded, rows + kAdd[r.below(6)]);
        default: return rows + static_cast<uint32_t>(r.below(uint64_t(rows_padded - rows) + 1u));
    }
}

void mx_apply_zero_row(MxTrial* t) {
    if (t->zero_row >= t->rn.rows) return;
    const uint64_t d = t->rn.d_model, base = uint64_t(t->zero_row) * d;
    for (uint64_t i = 0; i < d; ++i) {
        t->rn.h[base + i] = 0;
        for (int r = 0; r < 2; ++r) std::memset(t->rn.y[r].data() + (base + i) * 2, 0, 2);
    }
}

MxTrial gen_mx(prop::Rng& r, uint64_t slot_bytes, uint64_t half_scratch) {
    static const std::vector<uint64_t> dms       = {64, 128, 1024, 2048, 4096, 6656, 8192};
    static const std::vector<uint64_t> rows_list = {1, 2, 3, 4, 5, 8, 16, 31, 32, 33, 47, 63, 64};  // G10b: to 64
    MxTrial                            t;
    t.rn.d_model            = static_cast<uint32_t>(r.chance(2, 3) ? r.pick(dms) : 64u * r.range(1, 128));
    const uint64_t row_b    = 2 * uint64_t(t.rn.d_model);
    const uint64_t max_rows = std::min(slot_bytes / row_b, half_scratch / row_b);  // >= 1
    t.rn.rows               = static_cast<uint32_t>(std::min<uint64_t>(r.pick(rows_list), max_rows));
    t.rn.post_centered      = r.chance(1, 2);
    t.rn.next_centered      = r.chance(1, 2);
    t.rn.next               = true;
    t.rn.y_discard          = r.chance(1, 3);
    t.rn.mode               = static_cast<uint32_t>(r.below(4));
    t.terms                 = r.chance(1, 2) ? 1u : 2u;
    t.rows_padded           = r.chance(3, 4) ? 128u : 256u;
    t.x_mode                = static_cast<uint32_t>(r.below(3));
    t.pad                   = r.chance(1, 3) ? 1u : 0u;
    t.zero_row              = r.chance(1, 4) ? static_cast<uint32_t>(r.below(t.rn.rows)) : ~0u;
    t.rows_zero             = pick_rows_zero(r, t.rn.rows, t.rows_padded);
    fill_rn_values(r, &t.rn);
    mx_apply_zero_row(&t);
    return t;
}

// Buffers as run_rn_trial (fused y = a[0], h = x[0], x_out = c[0]; unfused y = b[0], h = xr[0], x_out = c[half];
// post_w = inj[0], next_w = inj[half]) + MxBufs. *unsupported = true (and true returned) when the fused MXF4 call is
// Unsupported on both ranks (CC < 12.0) with nothing rung.
bool run_mx_trial(Fabric& f, MxBufs mb[2], const MxTrial& t, std::string* why, bool* unsupported) {
    const RnTrial& rt   = t.rn;
    const uint32_t d    = rt.d_model;
    const uint64_t n    = uint64_t(rt.rows) * d;
    const uint64_t nb   = n * 2;
    const uint64_t wb   = uint64_t(d) * 2;
    const uint64_t half = f.scratch / 2;
    *unsupported        = false;
    if (n == 0 || nb > half || wb > half || t.q_bytes() > kMxQBytes || t.s_bytes() > kMxSBytes ||
        t.r_bytes() > kMxRBytes) {
        *why = "mxf4 trial does not fit the scratch layout";
        return false;
    }
    const uint64_t        qb = t.q_bytes(), sb = t.s_bytes(), rb = t.r_bytes();
    std::vector<uint16_t> y_f[2], h_f[2], x_f[2], y_u[2], h_u[2], x_u[2];
    std::vector<uint8_t>  q_f[2], s_f[2], r_f[2], q_u[2], s_u[2], r_u[2];
    uint64_t              seq0[2] = {0, 0}, seq_mid[2] = {0, 0}, seq1[2] = {0, 0};
    Status                st[2], fused[2];
    on_both([&](int r) {
        Endpoint&          e  = f.ep[r];
        MxBufs&            m  = mb[r];
        const cudaStream_t cs = static_cast<cudaStream_t>(e.stream->raw_stream());
        for (auto* v : {&y_f[r], &h_f[r], &x_f[r], &y_u[r], &h_u[r], &x_u[r]}) v->assign(n, 0);
        for (auto* v : {&q_f[r], &q_u[r]}) v->assign(qb, 0);
        for (auto* v : {&s_f[r], &s_u[r]}) v->assign(sb, 0);
        for (auto* v : {&r_f[r], &r_u[r]}) v->assign(rb, 0);
        const BufferView y   = e.a.view(0, nb);
        const BufferView h   = e.x.view(0, nb);
        const BufferView xo  = e.c.view(0, nb);
        const BufferView yu  = e.b.view(0, nb);
        const BufferView hu  = e.xr.view(0, nb);
        const BufferView xu  = e.c.view(half, nb);
        const BufferView pwv = e.inj.view(0, wb);
        const BufferView nwv = e.inj.view(half, wb);
        CollectiveResNorm d0;
        d0.post_w        = pwv;
        d0.h_inout       = h;
        d0.next_w        = nwv;
        d0.x_out         = xo;
        d0.rows          = rt.rows;
        d0.d_model       = d;
        d0.post_eps      = rt.post_eps;
        d0.next_eps      = rt.next_eps;
        d0.post_centered = rt.post_centered;
        d0.next_centered = rt.next_centered;
        d0.y_discard     = rt.y_discard;
        CollectiveResNorm df = d0;
        if (t.x_mode == 1u) df.x_out = BufferView{};
        df.x_discard          = t.x_mode == 2u;
        df.mxf4.q_out         = m.q.view().dev_ptr<uint8_t>();
        df.mxf4.s_out         = m.s.view().dev_ptr<uint32_t>();
        df.mxf4.row_scale_out = m.r.view().dev_ptr<float>();
        df.mxf4.q_row_bytes   = t.q_row();
        df.mxf4.s_term_bytes  = t.s_term();
        df.mxf4.s_kt_bytes    = t.s_kt();
        df.mxf4.rows_padded   = t.rows_padded;
        df.mxf4.terms         = t.terms;
        df.mxf4.rows_zero     = t.rows_zero;
        seq0[r]  = e.comm->completed_seq();
        Status s = e.stream->copy_h2d_async(y, rt.y[r].data(), nb);
        if (s.ok()) s = e.stream->copy_h2d_async(h, rt.h.data(), nb);
        if (s.ok()) s = e.stream->copy_h2d_async(hu, rt.h.data(), nb);
        if (s.ok()) s = e.stream->copy_h2d_async(pwv, rt.pw.data(), wb);
        if (s.ok()) s = e.stream->copy_h2d_async(nwv, rt.nw.data(), wb);
        if (s.ok()) s = e.stream->memset_async(xo, kMxXPoison, nb);
        if (s.ok()) s = e.stream->memset_async(xu, 0, nb);
        for (const CudaBuffer* b : {&m.q, &m.qr}) {
            if (s.ok()) s = e.stream->memset_async(b->view(), kMxPoison, qb);
        }
        for (const CudaBuffer* b : {&m.s, &m.sr}) {
            if (s.ok()) s = e.stream->memset_async(b->view(), kMxPoison, sb);
        }
        for (const CudaBuffer* b : {&m.r, &m.rr}) {
            if (s.ok()) s = e.stream->memset_async(b->view(), kMxPoison, rb);
        }
        if (s.ok()) {
            fused[r] = e.comm->all_reduce_bf16_res_norm(y, df, *e.stream);  // fused + MXF4
            if (fused[r].code == ErrorCode::Unsupported) {
                seq1[r] = e.comm->completed_seq();
                st[r]   = e.stream->synchronize();
                return;
            }
            s = fused[r];
        }
        if (s.ok()) s = e.stream->synchronize();
        seq_mid[r] = e.comm->completed_seq();
        // Unfused reference: res_norm without MXF4 (x_out written) + the stand-alone quantizer replica over x_out.
        if (s.ok()) s = e.stream->copy_h2d_async(yu, rt.y[r].data(), nb);
        CollectiveResNorm du = d0;  // mxf4 off, x_out always written
        du.h_inout           = hu;
        du.x_out             = xu;
        if (s.ok()) s = e.comm->all_reduce_bf16_res_norm(yu, du, *e.stream);
        if (s.ok()) {
            StTestMxParams qp{};
            qp.x         = xu.dev_ptr<const uint16_t>();
            qp.q         = m.qr.view().dev_ptr<uint8_t>();
            qp.s         = m.sr.view().dev_ptr<uint32_t>();
            qp.row_scale = m.rr.view().dev_ptr<float>();
            qp.q_row     = t.q_row();
            qp.s_term    = t.s_term() / 4u;
            qp.s_kt      = t.s_kt() / 4u;
            qp.ldx       = d;
            qp.rows      = rt.rows;
            qp.k         = d;
            if (t.terms == 1u) {
                st_test_mxf4_quant_ref<1u><<<t.rows_padded, 256, 0, cs>>>(qp);
            } else {
                st_test_mxf4_quant_ref<2u><<<t.rows_padded, 256, 0, cs>>>(qp);
            }
            const cudaError_t ce = cudaGetLastError();
            if (ce != cudaSuccess) s = Status::Err(ErrorCode::BackendError, cudaGetErrorString(ce));
        }
        if (s.ok()) s = e.stream->copy_d2h_async(y_f[r].data(), y, nb);
        if (s.ok()) s = e.stream->copy_d2h_async(h_f[r].data(), h, nb);
        if (s.ok()) s = e.stream->copy_d2h_async(x_f[r].data(), xo, nb);
        if (s.ok()) s = e.stream->copy_d2h_async(y_u[r].data(), yu, nb);
        if (s.ok()) s = e.stream->copy_d2h_async(h_u[r].data(), hu, nb);
        if (s.ok()) s = e.stream->copy_d2h_async(x_u[r].data(), xu, nb);
        if (s.ok()) s = e.stream->copy_d2h_async(q_f[r].data(), m.q.view(), qb);
        if (s.ok()) s = e.stream->copy_d2h_async(s_f[r].data(), m.s.view(), sb);
        if (s.ok()) s = e.stream->copy_d2h_async(r_f[r].data(), m.r.view(), rb);
        if (s.ok()) s = e.stream->copy_d2h_async(q_u[r].data(), m.qr.view(), qb);
        if (s.ok()) s = e.stream->copy_d2h_async(s_u[r].data(), m.sr.view(), sb);
        if (s.ok()) s = e.stream->copy_d2h_async(r_u[r].data(), m.rr.view(), rb);
        if (s.ok()) s = e.stream->synchronize();
        seq1[r] = e.comm->completed_seq();
        st[r]   = s;
    });
    if (fused[0].code == ErrorCode::Unsupported || fused[1].code == ErrorCode::Unsupported) {
        if (fused[0].code != fused[1].code || seq1[0] != seq0[0] || seq1[1] != seq0[1]) {
            *why = "fused MXF4 Unsupported on one rank only, or something was rung";
            return false;
        }
        *unsupported = true;
        return true;
    }
    for (int r = 0; r < 2; ++r) {
        if (!st[r].ok()) {
            *why = "rank " + std::to_string(r) + ": " + st[r].message;
            return false;
        }
        if (!f.ep[r].comm->healthy()) {
            *why = "rank " + std::to_string(r) + " unhealthy: " + f.ep[r].comm->last_error();
            return false;
        }
        if (seq_mid[r] - seq0[r] != 1 || seq1[r] - seq_mid[r] != 1) {
            *why = "rank " + std::to_string(r) + ": seq advanced by " + std::to_string(seq_mid[r] - seq0[r]) +
                   " (fused) / " + std::to_string(seq1[r] - seq_mid[r]) + " (unfused), expected 1 / 1";
            return false;
        }
    }
    auto diff16 = [&](const char* what, int r, const std::vector<uint16_t>& got, const std::vector<uint16_t>& ref) {
        for (size_t i = 0; i < got.size(); ++i) {
            if (got[i] != ref[i]) {
                char buf[200];
                std::snprintf(buf, sizeof(buf), "rank %d %s[%zu] (row %zu): fused %04x != unfused %04x", r, what, i,
                              i / d, static_cast<unsigned>(got[i]), static_cast<unsigned>(ref[i]));
                *why = buf;
                return true;
            }
        }
        return false;
    };
    auto diff8 = [&](const char* what, int r, const std::vector<uint8_t>& got, const std::vector<uint8_t>& ref,
                     uint64_t row_bytes) {
        for (size_t i = 0; i < got.size(); ++i) {
            if (got[i] != ref[i]) {
                char                     buf[200];
                const unsigned long long row = row_bytes != 0 ? static_cast<unsigned long long>(i / row_bytes) : 0ULL;
                std::snprintf(buf, sizeof(buf), "rank %d %s byte %zu (row %llu): fused %02x != reference %02x", r, what,
                              i, row, static_cast<unsigned>(got[i]), static_cast<unsigned>(ref[i]));
                *why = buf;
                return true;
            }
        }
        return false;
    };
    const std::vector<uint16_t> x_poison(n, static_cast<uint16_t>(kMxXPoison | (kMxXPoison << 8)));
    for (int r = 0; r < 2; ++r) {
        if (diff16("y", r, y_f[r], y_u[r])) return false;
        if (diff16("h_inout", r, h_f[r], h_u[r])) return false;
        if (diff16(t.x_mode == 0u ? "x_out" : "x_out(untouched)", r, x_f[r], t.x_mode == 0u ? x_u[r] : x_poison)) {
            return false;
        }
        // Wave G10b: padded rows [rows, rz) exact zeros (explicit), rows [rz, rows_padded) untouched (the reference
        // zero-fills every padded row, so its rows >= rz are re-poisoned before the whole-image comparison).
        const std::string pz = mx_pad_rows_zero(q_f[r], s_f[r], r_f[r], t.terms, d, t.q_row(), t.s_term(), t.s_kt(),
                                                rt.rows, t.rz());
        if (!pz.empty()) {
            *why = "rank " + std::to_string(r) + ": " + pz;
            return false;
        }
        mx_repoison_rows(&q_u[r], &s_u[r], &r_u[r], t.terms, d, t.q_row(), t.s_term(), t.s_kt(), t.rz(),
                         t.rows_padded);
        if (diff8("q", r, q_f[r], q_u[r], t.q_row())) return false;
        if (diff8("s", r, s_f[r], s_u[r], 0)) return false;
        if (diff8("row_scale", r, r_f[r], r_u[r], 4)) return false;
    }
    if (q_f[0] != q_f[1] || s_f[0] != s_f[1] || r_f[0] != r_f[1]) {
        *why = "fused MXF4 images differ across ranks";
        return false;
    }
    return true;
}

bool alloc_mx_bufs(CudaDevice& dev, Fabric& f, MxBufs mb[2]) {
    Status st[2];
    on_both([&](int r) {
        MxBufs& m = mb[r];
        st[r]     = dev.alloc_device(kMxQBytes, 256, &m.q);
        if (st[r].ok()) st[r] = dev.alloc_device(kMxQBytes, 256, &m.qr);
        if (st[r].ok()) st[r] = dev.alloc_device(kMxSBytes, 256, &m.s);
        if (st[r].ok()) st[r] = dev.alloc_device(kMxSBytes, 256, &m.sr);
        if (st[r].ok()) st[r] = dev.alloc_device(kMxRBytes, 256, &m.r);
        if (st[r].ok()) st[r] = dev.alloc_device(kMxRBytes, 256, &m.rr);
        // Both ranks finish their synchronous allocations before either can launch a spinning doorbell kernel.
        const Status b = f.ep[r].comm->barrier();
        if (st[r].ok()) st[r] = b;
    });
    for (int r = 0; r < 2; ++r) {
        if (!st[r].ok()) {
            std::fprintf(stderr, "[PROP FAIL] mxf4 buffers rank %d: %s\n", r, st[r].message.c_str());
            return false;
        }
    }
    return true;
}

// Deterministic sweep (rows x d x T x x_mode, rows_padded 128 / 256, single launch + pipeline) then random trials.
// Buffers are allocated / released between barriers (synchronous cudaMalloc / cudaFree never overlap a spinning peer).
bool prop_res_norm_mxf4(CudaDevice& dev, Fabric& f, const prop::Config& cfg, const char* name) {
    const uint64_t slot = f.ep[0].comm->slot_bytes();
    const uint64_t half = f.scratch / 2;
    MxBufs         mb[2];
    if (!alloc_mx_bufs(dev, f, mb)) return false;
    bool        ok          = true;
    bool        unsupported = false;
    uint32_t    idx         = 0;
    std::string why;
    const uint32_t rows_list[] = {1, 2, 4, 5, 8, 31, 32, 33, 63, 64};
    const uint32_t dms[]       = {64, 1024, 6656, 8192};
    for (const uint32_t rows : rows_list) {
        for (const uint32_t dm : dms) {
            if (uint64_t(rows) * dm * 2 > std::min(slot, half)) continue;
            for (uint32_t combo = 0; combo < 6u && ok && !unsupported; ++combo, ++idx) {
                prop::Rng rng(prop::trial_seed(cfg.seed ^ 0x6A2AULL, idx));
                MxTrial   t;
                t.rn.rows          = rows;
                t.rn.d_model       = dm;
                t.rn.post_centered = (idx & 1u) != 0u;
                t.rn.next_centered = (idx & 2u) != 0u;
                t.rn.next          = true;
                t.rn.y_discard     = (idx & 4u) != 0u;
                t.rn.mode          = idx % 4u;
                t.terms            = 1u + (combo & 1u);
                t.x_mode           = combo >> 1;
                t.rows_padded      = (idx % 5u == 0u) ? 256u : 128u;
                t.pad              = idx % 2u;
                t.zero_row         = (idx % 3u == 0u) ? rows / 2u : ~0u;
                // Wave G10b rows_zero rotation: 0 (legacy), round_up(rows, 64), rows, rows_padded.
                const uint32_t rz_opts[] = {0u, (rows + 63u) & ~63u, rows, t.rows_padded};
                t.rows_zero        = rz_opts[(idx / 3u) % 4u];
                fill_rn_values(rng, &t.rn);
                mx_apply_zero_row(&t);
                if (!run_mx_trial(f, mb, t, &why, &unsupported)) {
                    std::fprintf(stderr, "[PROP FAIL] %s (sweep)\n  input  : %s\n  reason : %s\n", name,
                                 show_mx(t).c_str(), why.c_str());
                    ok = false;
                }
            }
        }
    }
    // Wave G10b pad-CTA geometry (kRocePadRowsPerCta = 32): rows_zero - rows in {1, 31, 32, 33, 96, 127} (+ 0 and
    // 123) on the single launch (<= 64 KiB: one CTA per padded row) and the multi-CTA combine (> 64 KiB: 32 rows per
    // extra CTA, partial last CTA), T 1 / 2 each.
    struct PadCase {
        uint32_t rows, d, rows_padded, rows_zero;
    };
    const PadCase pads[] = {
        {1, 1024, 128, 2},     {1, 1024, 128, 32},    {1, 1024, 128, 33},   {1, 1024, 128, 34},
        {1, 1024, 128, 128},   {32, 1024, 128, 128},  {32, 6656, 128, 128}, {32, 6656, 128, 64},
        {32, 6656, 128, 63},   {32, 6656, 128, 65},   {63, 1024, 128, 64},  {33, 2048, 256, 160},
        {64, 2048, 128, 64},   {5, 8192, 128, 128},   {31, 6656, 256, 127}, {64, 1024, 256, 160},
    };
    for (const PadCase& pc : pads) {
        if (uint64_t(pc.rows) * pc.d * 2 > std::min(slot, half)) continue;
        for (uint32_t T = 1; T <= 2u && ok && !unsupported; ++T, ++idx) {
            prop::Rng rng(prop::trial_seed(cfg.seed ^ 0x6A2BULL, idx));
            MxTrial   t;
            t.rn.rows          = pc.rows;
            t.rn.d_model       = pc.d;
            t.rn.post_centered = (idx & 1u) != 0u;
            t.rn.next_centered = (idx & 2u) != 0u;
            t.rn.next          = true;
            t.rn.y_discard     = (idx & 4u) != 0u;
            t.rn.mode          = idx % 4u;
            t.terms            = T;
            t.x_mode           = idx % 3u;
            t.rows_padded      = pc.rows_padded;
            t.pad              = idx % 2u;
            t.rows_zero        = pc.rows_zero;
            fill_rn_values(rng, &t.rn);
            if (!run_mx_trial(f, mb, t, &why, &unsupported)) {
                std::fprintf(stderr, "[PROP FAIL] %s (pad sweep)\n  input  : %s\n  reason : %s\n", name,
                             show_mx(t).c_str(), why.c_str());
                ok = false;
            }
        }
    }
    if (ok && !unsupported) {
        std::printf("[prop] PASS %s: %u fixed shapes\n", name, idx);
        bool skip = false;
        ok        = prop::check<MxTrial>(
            name, cfg, [&](prop::Rng& r) { return gen_mx(r, slot, half); },
            [&](const MxTrial& t, std::string* w) {
                bool u = false;
                if (!run_mx_trial(f, mb, t, w, &u)) return false;
                skip = skip || u;
                return true;
            },
            [](const MxTrial& t) { return show_mx(t); });
        if (skip) unsupported = true;
    }
    if (unsupported) std::printf("[prop] SKIP %s: fused MXF4 Unsupported on this device (CC < 12.0)\n", name);
    on_both([&](int r) { (void)f.ep[r].comm->barrier(); });  // both idle before the synchronous cudaFree
    return ok;
}

// ---------------------------------------------------------------------------------------------------------------------
// Property 9 (Wave G2b): FP8 E4M3 group-128 wire (CollectiveResNorm::fp8_ar). Host replica of the wire (RNE +
// satfinite e4m3fn encode == cvt.rn.satfinite.e4m3x2.f32, group scale div(amax, 448), codes of x * (1 / s) (Wave G4b;
// x / s where 1 / s overflows), reserved 0x7F code, NaN-flagged
// scale sign, exact decode, rank-0-first sum, __float2bfloat16_rn) -> y_red8. Each FP step is one IEEE single op in its
// own statement (no host contraction).
// ---------------------------------------------------------------------------------------------------------------------
const std::vector<float>& f8_grid() {  // |value| of e4m3fn codes 0 .. 126 (ascending)
    static const std::vector<float> g = [] {
        std::vector<float> v(127);
        for (uint32_t c = 0; c < 127u; ++c) {
            const uint32_t e = c >> 3, m = c & 7u;
            v[c] = e != 0u ? bits_f32(((e + 120u) << 23) | (m << 20)) : static_cast<float>(m) * 0.001953125f;
        }
        return v;
    }();
    return g;
}

uint32_t f8_rne(float v) {  // finite v -> e4m3fn code (RNE ties-to-even code, |v| >= 448 -> 448, -0 -> 0x80)
    const uint32_t            sign = (f32_bits(v) >> 24) & 0x80u;
    const float               a    = std::fabs(v);
    const std::vector<float>& g    = f8_grid();
    if (a >= 448.0f) return sign | 0x7Eu;
    const uint32_t lo  = static_cast<uint32_t>(std::upper_bound(g.begin(), g.end(), a) - g.begin()) - 1u;
    const float    dlo = a - g[lo];
    const float    dhi = g[lo + 1] - a;
    return sign | (dlo < dhi ? lo : (dhi < dlo ? lo + 1u : ((lo & 1u) == 0u ? lo : lo + 1u)));
}

float f8_dec(uint32_t c, uint32_t sw) {
    if ((c & 0x7Fu) == 0x7Fu) return bits_f32((sw >> 31) != 0u ? 0x7FC00000u : (0x7F800000u | ((c & 0x80u) << 24)));
    const float mag = f8_grid()[c & 0x7Fu];
    const float v   = (c & 0x80u) != 0u ? -mag : mag;
    const float p   = v * bits_f32(sw & 0x7FFFFFFFu);
    return p;
}

uint16_t f8_f2bf_rn(float f) {  // __float2bfloat16_rn: RNE, canonical NaN
    uint32_t u = f32_bits(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FFFu;
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

struct F8Ref {
    std::vector<uint16_t> y;         // y_red8
    std::vector<uint32_t> scale[2];  // per rank scale words, index = element / 128
};

// part[r]: rank r's BF16 partials as bytes (RnTrial::y layout), rows * d elements, d % 128 == 0.
F8Ref f8_reduce(const std::vector<uint8_t> part[2], uint64_t n) {
    F8Ref                ref;
    std::vector<uint8_t> code[2];
    for (int r = 0; r < 2; ++r) {
        code[r].assign(n, 0);
        ref.scale[r].assign(n / 128u, 0);
        for (uint64_t g = 0; g < n / 128u; ++g) {
            uint16_t x[128];
            std::memcpy(x, part[r].data() + g * 256u, 256);
            uint32_t am = 0, nan = 0;
            for (uint32_t i = 0; i < 128u; ++i) {
                const uint32_t a = x[i] & 0x7FFFu;
                if (a < 0x7F80u) am = std::max(am, a);
                if (a > 0x7F80u) nan = 1;
            }
            const float s   = am == 0u ? 0.0f : bf2f(static_cast<uint16_t>(am)) / 448.0f;
            const float inv = am == 0u ? 0.0f : 1.0f / s;  // Wave G4b: one reciprocal per group
            const bool  rcp = std::isfinite(inv);          // 1 / s overflows below amax ~ 448 * 2^-128: x / s
            for (uint32_t i = 0; i < 128u; ++i) {
                uint8_t& c = code[r][g * 128u + i];
                if ((x[i] & 0x7FFFu) >= 0x7F80u) {
                    c = static_cast<uint8_t>(0x7Fu | ((x[i] >> 8) & 0x80u));
                    continue;
                }
                const float xv = bf2f(x[i]);
                const float q  = am == 0u ? xv : (rcp ? xv * inv : xv / s);
                c              = static_cast<uint8_t>(f8_rne(q));
            }
            ref.scale[r][g] = f32_bits(s) | (nan << 31);
        }
    }
    ref.y.assign(n, 0);
    for (uint64_t i = 0; i < n; ++i) {
        const float v0  = f8_dec(code[0][i], ref.scale[0][i / 128u]);
        const float v1  = f8_dec(code[1][i], ref.scale[1][i / 128u]);
        const float sum = v0 + v1;
        ref.y[i]        = f8_f2bf_rn(sum);
    }
    return ref;
}

// Property 9a: the raw hardware cvt (st_test_e4m3x2_cvt) == the host encoder, byte order included, over boundary
// values (448 / 464 saturation, e4m3 subnormal ties 2^-10, 1.5 2^-9, normal ties, signed zeros, fp32 subnormals, huge)
// plus a dense dyadic sweep and random log-uniform values. Run before any fabric exists (no spinning peer).
bool prop_fp8_cvt(uint64_t seed) {
    std::vector<float> v = {0.0f,      -0.0f,        448.0f,      -448.0f,      449.0f,     463.99f,    464.0f,
                            465.0f,    1e6f,         -1e6f,       3e38f,        0.015625f,  0.0078125f, 0.001953125f,
                            0.0009765625f, 0.0029296875f, 0.0048828125f, 0.0068359375f, 0.00048828125f, 1e-40f,
                            -1e-40f,   1.0625f,      1.1875f,     -1.0625f,     248.0f,     -248.0f,    240.0f,
                            232.0f,    0.01416015625f};
    for (uint32_t k = 0; k <= 16384u; ++k) v.push_back(static_cast<float>(k) * 0.0001220703125f);  // k 2^-13
    for (uint32_t k = 0; k <= 4000u; ++k) v.push_back(static_cast<float>(k) * -0.125f);
    prop::Rng rng(prop::trial_seed(seed, 0xF8u));
    for (uint32_t k = 0; k < 60000u; ++k) {
        const uint32_t sign = rng.chance(1, 2) ? 0x80000000u : 0u;
        const uint32_t ex   = static_cast<uint32_t>(rng.range(100, 137));  // 2^-27 .. 2^10
        v.push_back(bits_f32(sign | (ex << 23) | (rng.next_u32() & 0x7FFFFFu)));
    }
    if (v.size() % 2u != 0u) v.push_back(0.5f);
    const uint32_t        pairs = static_cast<uint32_t>(v.size() / 2u);
    std::vector<uint16_t> got(pairs, 0);
    float*                d_in  = nullptr;
    uint16_t*             d_out = nullptr;
    bool                  ok    = cudaMalloc(&d_in, v.size() * sizeof(float)) == cudaSuccess &&
               cudaMalloc(&d_out, pairs * sizeof(uint16_t)) == cudaSuccess &&
               cudaMemcpy(d_in, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
    if (ok) {
        st_test_e4m3x2_cvt<<<(pairs + 255u) / 256u, 256>>>(d_in, d_out, pairs);
        ok = cudaGetLastError() == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess &&
             cudaMemcpy(got.data(), d_out, pairs * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess;
    }
    (void)cudaFree(d_in);
    (void)cudaFree(d_out);
    if (!ok) {
        std::fprintf(stderr, "[PROP FAIL] e4m3x2 cvt kernel: %s\n", cudaGetErrorString(cudaGetLastError()));
        return false;
    }
    for (uint32_t i = 0; i < pairs; ++i) {
        const uint32_t hi = f8_rne(v[2u * i]), lo = f8_rne(v[2u * i + 1u]);
        if (got[i] != ((hi << 8) | lo)) {
            std::fprintf(stderr,
                         "[PROP FAIL] cvt.rn.satfinite.e4m3x2.f32 d, a=%a, b=%a -> 0x%04x, host expects 0x%02x%02x "
                         "(a -> [15:8], b -> [7:0])\n",
                         static_cast<double>(v[2u * i]), static_cast<double>(v[2u * i + 1u]),
                         static_cast<unsigned>(got[i]), hi, lo);
            return false;
        }
    }
    std::printf("[prop] PASS e4m3x2 cvt == host RNE / satfinite encoder, a -> upper byte (%u pairs)\n", pairs);
    return true;
}

// Property 9a' (Wave G5c): (1) the hardware decode sequence (st_test_e4m3x2_dec == the library's st_roce_fp8_cvt_f32x4)
// gives, for EVERY .b16 input, bits == the exact host decode (f8_grid, signed, -0 for 0x80, subnormals m 2^-9) for
// both the low byte (-> low f16 half) and the high byte (-> high half), and NaN for the reserved 0x7F / 0xFF (the
// library replaces those); (2) cvt.rn.bf16x2.f32 d, hi, lo == (f8_f2bf_rn(lo) | f8_f2bf_rn(hi) << 16) (RNE ties, NaN
// payloads -> canonical 0x7FFF, overflow, f32 subnormals, random bits) — the packed rounding of the FP8 combine.
bool prop_fp8_decode(uint64_t seed) {
    std::vector<uint32_t> got(2u * 65536u, 0);
    uint32_t*             d_out = nullptr;
    bool                  ok    = cudaMalloc(&d_out, got.size() * sizeof(uint32_t)) == cudaSuccess;
    if (ok) {
        st_test_e4m3x2_dec<<<256, 256>>>(d_out);
        ok = cudaGetLastError() == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess &&
             cudaMemcpy(got.data(), d_out, got.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost) == cudaSuccess;
    }
    (void)cudaFree(d_out);
    if (!ok) {
        std::fprintf(stderr, "[PROP FAIL] e4m3x2 decode kernel: %s\n", cudaGetErrorString(cudaGetLastError()));
        return false;
    }
    for (uint32_t c = 0; c < 65536u; ++c) {
        for (uint32_t half = 0; half < 2u; ++half) {
            const uint32_t b = half == 0u ? (c & 0xFFu) : (c >> 8);
            const uint32_t g = got[2u * c + half];
            if ((b & 0x7Fu) == 0x7Fu) {
                if ((g & 0x7FFFFFFFu) <= 0x7F800000u) {
                    std::fprintf(stderr, "[PROP FAIL] e4m3 decode of reserved 0x%02x (input 0x%04x) -> 0x%08x, not NaN\n",
                                 b, c, g);
                    return false;
                }
                continue;
            }
            const uint32_t want = f32_bits(f8_grid()[b & 0x7Fu]) | ((b & 0x80u) << 24);
            if (g != want) {
                std::fprintf(stderr,
                             "[PROP FAIL] cvt.rn.f16x2.e4m3x2 + cvt.f32.f16: input 0x%04x %s byte 0x%02x -> 0x%08x, "
                             "exact decode 0x%08x (low byte -> low half expected)\n",
                             c, half == 0u ? "low" : "high", b, g, want);
                return false;
            }
        }
    }
    std::vector<uint32_t> bits = {0x00000000u, 0x80000000u, 0x3F800000u, 0xBF800000u, 0x7F800000u, 0xFF800000u,
                                  0x7FC00000u, 0xFFC00000u, 0x7FC00001u, 0xFFA00000u, 0x7F800001u, 0xFF800001u,
                                  0x3F808000u, 0x3F818000u, 0x3F808001u, 0x3F807FFFu, 0xBF808000u, 0xBF818000u,
                                  0x7F7FFFFFu, 0x7F7F8000u, 0x7F7F7FFFu, 0xFF7F8000u, 0x00000001u, 0x00008000u,
                                  0x00018000u, 0x80018000u, 0x007F8000u, 0x007FFFFFu, 0x00800000u, 0x807FFFFFu};
    prop::Rng rng(prop::trial_seed(seed, 0xBF16u));
    for (uint32_t k = 0; k < 200000u; ++k) bits.push_back(rng.next_u32());
    if (bits.size() % 2u != 0u) bits.push_back(0x3F800000u);
    const uint32_t        pairs = static_cast<uint32_t>(bits.size() / 2u);
    std::vector<uint32_t> packed(pairs, 0);
    float*                d_in  = nullptr;
    uint32_t*             d_pk  = nullptr;
    ok = cudaMalloc(&d_in, bits.size() * sizeof(float)) == cudaSuccess &&
         cudaMalloc(&d_pk, pairs * sizeof(uint32_t)) == cudaSuccess &&
         cudaMemcpy(d_in, bits.data(), bits.size() * sizeof(uint32_t), cudaMemcpyHostToDevice) == cudaSuccess;
    if (ok) {
        st_test_bf16x2_rn<<<(pairs + 255u) / 256u, 256>>>(d_in, d_pk, pairs);
        ok = cudaGetLastError() == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess &&
             cudaMemcpy(packed.data(), d_pk, pairs * sizeof(uint32_t), cudaMemcpyDeviceToHost) == cudaSuccess;
    }
    (void)cudaFree(d_in);
    (void)cudaFree(d_pk);
    if (!ok) {
        std::fprintf(stderr, "[PROP FAIL] bf16x2 cvt kernel: %s\n", cudaGetErrorString(cudaGetLastError()));
        return false;
    }
    for (uint32_t i = 0; i < pairs; ++i) {
        const uint32_t want = static_cast<uint32_t>(f8_f2bf_rn(bits_f32(bits[2u * i]))) |
                              (static_cast<uint32_t>(f8_f2bf_rn(bits_f32(bits[2u * i + 1u]))) << 16);
        if (packed[i] != want) {
            std::fprintf(stderr,
                         "[PROP FAIL] cvt.rn.bf16x2.f32 d, hi=0x%08x, lo=0x%08x -> 0x%08x, host (lo | hi << 16) 0x%08x\n",
                         bits[2u * i + 1u], bits[2u * i], packed[i], want);
            return false;
        }
    }
    std::printf("[prop] PASS e4m3x2 hw decode == exact decode (65536 x 2 codes), bf16x2 rn == 2 x bf16 rn (%u pairs)\n",
                pairs);
    return true;
}

struct F8Trial {
    RnTrial  rn;                 // rows / d_model / flags / values (rn.mode 0..3 = gen_inputs modes)
    uint32_t terms       = 0;    // 0: no MXF4, 1 / 2
    uint32_t rows_padded = 128;
    uint32_t x_mode      = 0;    // 0: x_out written, 1: no x_out (T 0: no next norm), 2: x_discard (T >= 1)
    bool     outliers    = false;  // partials |x| log-uniform in ~[1.2e-4, 1e3] with sign, same rows / groups
    uint32_t rows_zero   = 0;    // Wave G10b CollectiveMxf4Out::rows_zero (0: rows_padded; T >= 1 only)
    uint32_t rz() const { return rows_zero == 0u ? rows_padded : rows_zero; }
};

std::string show_f8(const F8Trial& t) {
    char buf[192];
    std::snprintf(buf, sizeof(buf), " fp8 terms=%u rows_padded=%u rows_zero=%u x_mode=%u outliers=%d", t.terms,
                  t.rows_padded, t.rows_zero, t.x_mode, t.outliers ? 1 : 0);
    return show_rn(t.rn) + buf;
}

void fill_f8_values(prop::Rng& r, F8Trial* t) {
    fill_rn_values(r, &t->rn);
    if (!t->outliers) return;
    for (int k = 0; k < 2; ++k) {
        for (size_t i = 0; i + 1 < t->rn.y[k].size(); i += 2) {
            const uint32_t sign = r.chance(1, 2) ? 0x8000u : 0u;
            const uint32_t ex   = static_cast<uint32_t>(r.range(114, 136));  // 2^-13 .. < 2^10
            const uint16_t b    = static_cast<uint16_t>(sign | (ex << 7) | (r.next_u32() & 0x7Fu));
            std::memcpy(&t->rn.y[k][i], &b, 2);
        }
    }
}

// Rows clipped so the trial fits ONE slot as FP8 AND as BF16 (the reference is the BF16 fused res_norm) and the
// scratch layout.
F8Trial gen_f8(prop::Rng& r, uint64_t slot_bytes, uint64_t half_scratch) {
    static const std::vector<uint64_t> dms       = {256, 512, 1024, 1152, 2048, 6656, 8192};
    static const std::vector<uint64_t> rows_list = {1, 2, 3, 4, 16, 31, 32, 33, 47, 48, 49, 63, 64};
    F8Trial                            t;
    t.rn.d_model            = static_cast<uint32_t>(r.chance(3, 4) ? r.pick(dms) : 128u * r.range(1, 64));
    const uint64_t row_b    = 2 * uint64_t(t.rn.d_model);
    const uint64_t max_rows = std::min(slot_bytes / row_b, half_scratch / row_b);  // >= 1
    t.rn.rows               = static_cast<uint32_t>(std::min<uint64_t>(r.pick(rows_list), max_rows));
    t.rn.post_centered      = r.chance(1, 2);
    t.rn.next_centered      = r.chance(1, 2);
    t.rn.y_discard          = r.chance(1, 3);
    t.rn.mode               = static_cast<uint32_t>(r.below(4));
    t.terms                 = static_cast<uint32_t>(r.below(3));
    t.rows_padded           = r.chance(3, 4) ? 128u : 256u;
    t.x_mode                = static_cast<uint32_t>(r.below(t.terms == 0u ? 2 : 3));
    t.rn.next               = t.terms != 0u || t.x_mode == 0u;
    t.outliers              = r.chance(1, 3);
    t.rows_zero             = t.terms != 0u ? pick_rows_zero(r, t.rn.rows, t.rows_padded) : 0u;
    fill_f8_values(r, &t);
    return t;
}

// Buffers as run_mx_trial (fused y = a[0], h = x[0], x_out = c[0]; reference y = b[0], h = xr[0], x_out = c[half];
// post_w = inj[0], next_w = inj[half]; MXF4 fused q / s / r, reference qr / sr / rr). Reference = the BF16 fused
// res_norm (+ MXF4, x_out written) fed rank 0 = host y_red8, rank 1 = -0. Checks: every output 0-bit equal to the
// reference on both ranks, seq + 1 per fused call, y_red8 error bound / non-finite locality vs the exact BF16 partials,
// tensor cosine >= 0.999 for the outlier and ordinary value modes.
bool run_f8_trial(Fabric& f, MxBufs mb[2], const F8Trial& t, std::string* why, bool* unsupported, double* min_cos) {
    const RnTrial& rt   = t.rn;
    const uint32_t d    = rt.d_model;
    const uint64_t n    = uint64_t(rt.rows) * d;
    const uint64_t nb   = n * 2;
    const uint64_t wb   = uint64_t(d) * 2;
    const uint64_t half = f.scratch / 2;
    const bool     mx   = t.terms != 0u;
    const bool     x_wr = rt.next && t.x_mode == 0u;
    const uint32_t T    = mx ? t.terms : 1u;
    const uint64_t q_row = uint64_t(T) * d / 2u, s_term = uint64_t(t.rows_padded) * 4u, s_kt = uint64_t(T) * s_term;
    const uint64_t qb = mx ? uint64_t(t.rows_padded) * q_row : 0, sb = mx ? uint64_t(d / 64u) * s_kt : 0;
    const uint64_t rb = mx ? uint64_t(t.rows_padded) * 4u : 0;
    *unsupported      = false;
    if (n == 0 || d % 128u != 0u || nb > half || wb > half || qb > kMxQBytes || sb > kMxSBytes || rb > kMxRBytes) {
        *why = "fp8 trial does not fit the scratch layout";
        return false;
    }
    const F8Ref          ref = f8_reduce(rt.y, n);
    std::vector<uint8_t> ref_part[2];
    ref_part[0].resize(nb);
    std::memcpy(ref_part[0].data(), ref.y.data(), nb);
    ref_part[1].assign(nb, 0);
    for (uint64_t i = 0; i < n; ++i) ref_part[1][2 * i + 1] = 0x80u;  // -0 (little endian)
    std::vector<uint16_t> y_f[2], h_f[2], x_f[2], y_u[2], h_u[2], x_u[2];
    std::vector<uint8_t>  q_f[2], s_f[2], r_f[2], q_u[2], s_u[2], r_u[2];
    uint64_t              seq0[2] = {0, 0}, seq_mid[2] = {0, 0}, seq1[2] = {0, 0};
    Status                st[2], fused[2];
    on_both([&](int r) {
        Endpoint& e = f.ep[r];
        MxBufs&   m = mb[r];
        for (auto* v : {&y_f[r], &h_f[r], &x_f[r], &y_u[r], &h_u[r], &x_u[r]}) v->assign(n, 0);
        for (auto* v : {&q_f[r], &q_u[r]}) v->assign(qb, 0);
        for (auto* v : {&s_f[r], &s_u[r]}) v->assign(sb, 0);
        for (auto* v : {&r_f[r], &r_u[r]}) v->assign(rb, 0);
        const BufferView y   = e.a.view(0, nb);
        const BufferView h   = e.x.view(0, nb);
        const BufferView xo  = e.c.view(0, nb);
        const BufferView yu  = e.b.view(0, nb);
        const BufferView hu  = e.xr.view(0, nb);
        const BufferView xu  = e.c.view(half, nb);
        const BufferView pwv = e.inj.view(0, wb);
        const BufferView nwv = e.inj.view(half, wb);
        CollectiveResNorm df;
        df.post_w        = pwv;
        df.h_inout       = h;
        df.next_w        = rt.next ? nwv : BufferView{};
        df.x_out         = rt.next && t.x_mode != 1u ? xo : BufferView{};
        df.rows          = rt.rows;
        df.d_model       = d;
        df.post_eps      = rt.post_eps;
        df.next_eps      = rt.next_eps;
        df.post_centered = rt.post_centered;
        df.next_centered = rt.next_centered;
        df.y_discard     = rt.y_discard;
        CollectiveResNorm du = df;  // reference: BF16 wire, y written, x_out written whenever there is a next norm
        du.h_inout           = hu;
        du.x_out             = rt.next ? xu : BufferView{};
        du.y_discard         = false;
        df.fp8_ar            = true;
        if (mx) {
            df.x_discard          = t.x_mode == 2u;
            df.mxf4.q_out         = m.q.view().dev_ptr<uint8_t>();
            df.mxf4.s_out         = m.s.view().dev_ptr<uint32_t>();
            df.mxf4.row_scale_out = m.r.view().dev_ptr<float>();
            df.mxf4.q_row_bytes   = q_row;
            df.mxf4.s_term_bytes  = s_term;
            df.mxf4.s_kt_bytes    = s_kt;
            df.mxf4.rows_padded   = t.rows_padded;
            df.mxf4.terms         = t.terms;
            df.mxf4.rows_zero     = t.rows_zero;
            du.mxf4               = df.mxf4;
            du.mxf4.rows_zero     = 0u;  // independent reference: legacy full zero-fill, re-poisoned on the host
            du.mxf4.q_out         = m.qr.view().dev_ptr<uint8_t>();
            du.mxf4.s_out         = m.sr.view().dev_ptr<uint32_t>();
            du.mxf4.row_scale_out = m.rr.view().dev_ptr<float>();
        }
        seq0[r]  = e.comm->completed_seq();
        Status s = e.stream->copy_h2d_async(y, rt.y[r].data(), nb);
        if (s.ok()) s = e.stream->copy_h2d_async(h, rt.h.data(), nb);
        if (s.ok()) s = e.stream->copy_h2d_async(hu, rt.h.data(), nb);
        if (s.ok()) s = e.stream->copy_h2d_async(pwv, rt.pw.data(), wb);
        if (s.ok()) s = e.stream->copy_h2d_async(nwv, rt.nw.data(), wb);
        if (s.ok()) s = e.stream->memset_async(xo, kMxXPoison, nb);
        if (s.ok()) s = e.stream->memset_async(xu, 0, nb);
        if (mx) {
            for (const CudaBuffer* b : {&m.q, &m.qr}) {
                if (s.ok()) s = e.stream->memset_async(b->view(), kMxPoison, qb);
            }
            for (const CudaBuffer* b : {&m.s, &m.sr}) {
                if (s.ok()) s = e.stream->memset_async(b->view(), kMxPoison, sb);
            }
            for (const CudaBuffer* b : {&m.r, &m.rr}) {
                if (s.ok()) s = e.stream->memset_async(b->view(), kMxPoison, rb);
            }
        }
        if (s.ok()) {
            fused[r] = e.comm->all_reduce_bf16_res_norm(y, df, *e.stream);  // fused FP8 wire
            if (fused[r].code == ErrorCode::Unsupported) {
                seq1[r] = e.comm->completed_seq();
                st[r]   = e.stream->synchronize();
                return;
            }
            s = fused[r];
        }
        if (s.ok()) s = e.stream->synchronize();
        seq_mid[r] = e.comm->completed_seq();
        if (s.ok()) s = e.stream->copy_h2d_async(yu, ref_part[r].data(), nb);
        if (s.ok()) s = e.comm->all_reduce_bf16_res_norm(yu, du, *e.stream);  // BF16 reference on (y_red8, -0)
        if (s.ok()) s = e.stream->copy_d2h_async(y_f[r].data(), y, nb);
        if (s.ok()) s = e.stream->copy_d2h_async(h_f[r].data(), h, nb);
        if (s.ok()) s = e.stream->copy_d2h_async(x_f[r].data(), xo, nb);
        if (s.ok()) s = e.stream->copy_d2h_async(y_u[r].data(), yu, nb);
        if (s.ok()) s = e.stream->copy_d2h_async(h_u[r].data(), hu, nb);
        if (s.ok()) s = e.stream->copy_d2h_async(x_u[r].data(), xu, nb);
        if (mx) {
            if (s.ok()) s = e.stream->copy_d2h_async(q_f[r].data(), m.q.view(), qb);
            if (s.ok()) s = e.stream->copy_d2h_async(s_f[r].data(), m.s.view(), sb);
            if (s.ok()) s = e.stream->copy_d2h_async(r_f[r].data(), m.r.view(), rb);
            if (s.ok()) s = e.stream->copy_d2h_async(q_u[r].data(), m.qr.view(), qb);
            if (s.ok()) s = e.stream->copy_d2h_async(s_u[r].data(), m.sr.view(), sb);
            if (s.ok()) s = e.stream->copy_d2h_async(r_u[r].data(), m.rr.view(), rb);
        }
        if (s.ok()) s = e.stream->synchronize();
        seq1[r] = e.comm->completed_seq();
        st[r]   = s;
    });
    if (fused[0].code == ErrorCode::Unsupported || fused[1].code == ErrorCode::Unsupported) {
        if (fused[0].code != fused[1].code || seq1[0] != seq0[0] || seq1[1] != seq0[1]) {
            *why = "fused FP8 Unsupported on one rank only, or something was rung";
            return false;
        }
        *unsupported = true;
        return true;
    }
    for (int r = 0; r < 2; ++r) {
        if (!st[r].ok()) {
            *why = "rank " + std::to_string(r) + ": " + st[r].message;
            return false;
        }
        if (!f.ep[r].comm->healthy()) {
            *why = "rank " + std::to_string(r) + " unhealthy: " + f.ep[r].comm->last_error();
            return false;
        }
        if (seq_mid[r] - seq0[r] != 1 || seq1[r] - seq_mid[r] != 1) {
            *why = "rank " + std::to_string(r) + ": seq advanced by " + std::to_string(seq_mid[r] - seq0[r]) +
                   " (fused FP8) / " + std::to_string(seq1[r] - seq_mid[r]) + " (reference), expected 1 / 1";
            return false;
        }
    }
    auto diff16 = [&](const char* what, int r, const std::vector<uint16_t>& got, const std::vector<uint16_t>& want) {
        for (size_t i = 0; i < got.size(); ++i) {
            if (got[i] != want[i]) {
                char buf[200];
                std::snprintf(buf, sizeof(buf), "rank %d %s[%zu] (row %zu): fused FP8 %04x != reference %04x", r, what,
                              i, i / d, static_cast<unsigned>(got[i]), static_cast<unsigned>(want[i]));
                *why = buf;
                return true;
            }
        }
        return false;
    };
    const std::vector<uint16_t> x_poison(n, static_cast<uint16_t>(kMxXPoison | (kMxXPoison << 8)));
    for (int r = 0; r < 2; ++r) {
        std::vector<uint16_t> part(n);
        std::memcpy(part.data(), rt.y[r].data(), nb);
        if (diff16("y_ref(y_red8 + -0)", r, y_u[r], ref.y)) return false;
        if (diff16(rt.y_discard ? "y(discard)" : "y", r, y_f[r], rt.y_discard ? part : ref.y)) return false;
        if (diff16("h_inout", r, h_f[r], h_u[r])) return false;
        if (diff16(x_wr ? "x_out" : "x_out(untouched)", r, x_f[r], x_wr ? x_u[r] : x_poison)) return false;
        if (mx) {  // Wave G10b: [rows, rz) exact zeros, [rz, rows_padded) untouched (reference rows >= rz re-poisoned)
            const std::string pz =
                mx_pad_rows_zero(q_f[r], s_f[r], r_f[r], T, d, q_row, s_term, s_kt, rt.rows, t.rz());
            if (!pz.empty()) {
                *why = "rank " + std::to_string(r) + ": fused FP8 MXF4 " + pz;
                return false;
            }
            mx_repoison_rows(&q_u[r], &s_u[r], &r_u[r], T, d, q_row, s_term, s_kt, t.rz(), t.rows_padded);
        }
        if (mx && (q_f[r] != q_u[r] || s_f[r] != s_u[r] || r_f[r] != r_u[r])) {
            *why = "rank " + std::to_string(r) + ": fused FP8 MXF4 images != BF16 reference images";
            return false;
        }
    }
    if (h_f[0] != h_f[1] || x_f[0] != x_f[1] || (mx && q_f[0] != q_f[1])) {
        *why = "fused FP8 outputs differ across ranks";
        return false;
    }
    // y_red8 vs the exact BF16 partials. Finite a, b: |y8 - (a + b)| <= 1.01 (2^-4 (|a| + |b|) + 2^-10 (s_a + s_b)) +
    // 2^-8 |a + b| + 1e-37 unless the perturbed sum legitimately overflows BF16. Non-finite: NaN -> NaN, +-Inf -> the
    // same Inf (or NaN when that rank's group also holds a NaN); never leaks into other elements.
    // Cosine over every all-finite row of the tensor (many energy-carrying elements, so the 0.999 floor is never a
    // statistical fluke; the per-element bound above is the strict check).
    constexpr double kBf16Overflow = 3.3961775292304e38;  // (0x7F7F + 0x7F80) / 2 in BF16 units
    const bool       cos_mode      = t.outliers || (rt.mode == 0u && n >= 1024u);
    double           dot_t = 0, n8_t = 0, nx_t = 0;
    for (uint32_t row = 0; row < rt.rows; ++row) {
        double dot = 0, n8 = 0, nx = 0;
        bool   finite_row = true;
        for (uint32_t j = 0; j < d; ++j) {
            const uint64_t i = uint64_t(row) * d + j;
            uint16_t       ab, bb;
            std::memcpy(&ab, rt.y[0].data() + 2 * i, 2);
            std::memcpy(&bb, rt.y[1].data() + 2 * i, 2);
            const uint16_t y8   = ref.y[i];
            const bool     fa   = (ab & 0x7F80u) != 0x7F80u, fb = (bb & 0x7F80u) != 0x7F80u;
            const bool     f8ok = (y8 & 0x7F80u) != 0x7F80u;
            char           buf[220];
            if (fa && fb) {
                const double a = bf2f(ab), b = bf2f(bb), ex = a + b, yv = bf2f(y8);
                const double sa  = bits_f32(ref.scale[0][i / 128u] & 0x7FFFFFFFu);
                const double sbs = bits_f32(ref.scale[1][i / 128u] & 0x7FFFFFFFu);
                const double tol = 1.01 * (0.0625 * (std::fabs(a) + std::fabs(b)) + (sa + sbs) / 1024.0) +
                                   std::fabs(ex) / 256.0 + 1e-37;
                const bool ok = f8ok ? std::fabs(yv - ex) <= tol : std::fabs(ex) + tol >= kBf16Overflow;
                if (!ok) {
                    std::snprintf(buf, sizeof(buf), "y_red8[%llu]: a=%g b=%g -> %04x (tol %g)",
                                  static_cast<unsigned long long>(i), a, b, static_cast<unsigned>(y8), tol);
                    *why = buf;
                    return false;
                }
                if (f8ok) {
                    dot += yv * ex;
                    n8 += yv * yv;
                    nx += ex * ex;
                } else {
                    finite_row = false;
                }
                continue;
            }
            finite_row             = false;
            const uint16_t exact   = f8_f2bf_rn(bf2f(ab) + bf2f(bb));
            const bool     nan_grp = ((ref.scale[0][i / 128u] | ref.scale[1][i / 128u]) >> 31) != 0u;
            const bool     ok      = bf16_nan(exact) ? y8 == 0x7FFFu : (y8 == exact || (nan_grp && y8 == 0x7FFFu));
            if (!ok) {
                std::snprintf(buf, sizeof(buf), "y_red8[%llu]: non-finite %04x + %04x -> %04x (exact %04x)",
                              static_cast<unsigned long long>(i), static_cast<unsigned>(ab), static_cast<unsigned>(bb),
                              static_cast<unsigned>(y8), static_cast<unsigned>(exact));
                *why = buf;
                return false;
            }
        }
        if (finite_row) {
            dot_t += dot;
            n8_t += n8;
            nx_t += nx;
        }
    }
    if (cos_mode && nx_t > 0) {
        const double c = dot_t / std::sqrt(n8_t * nx_t);
        *min_cos       = std::min(*min_cos, c);
        if (!(c >= 0.999)) {
            char buf[120];
            std::snprintf(buf, sizeof(buf), "cosine(y_red8, exact) %.6f < 0.999 over the finite rows", c);
            *why = buf;
            return false;
        }
    }
    return true;
}

// Deterministic sweep (R {1, 2, 3, 4, 16, 31, 32, 48, 49, 64} x d {128, 256, 512, 1024, 1152, 2048, 4096, 6656, 8192}
// x T {0, 1, 2}, rotating x mode / value mode / outliers / flags; rows clipped to the fabric) then random trials.
// Wave G7a: covers the few-CTA multi-row stage (grid = min(R, 8): one row per CTA for R <= 8, uneven whole-row
// strides for R = 9 (CTA 0: 2 rows), 31 (4 / 3 rows), 49; even for 16 / 32 / 48 / 64) and the single-CTA kernel (R =
// 1); on the big fabric both ranks read their own row from the device mirror, on the small fabric rank 0 does and
// rank 1 reads stage_send (cross-rank bitwise equality pins the two paths). SKIPPED when the device reports
// Unsupported.
bool prop_res_norm_fp8(CudaDevice& dev, Fabric& f, const prop::Config& cfg, const char* name) {
    const uint64_t slot = f.ep[0].comm->slot_bytes();
    const uint64_t half = f.scratch / 2;
    MxBufs         mb[2];
    if (!alloc_mx_bufs(dev, f, mb)) return false;
    bool        ok          = true;
    bool        unsupported = false;
    uint32_t    idx         = 0;
    double      min_cos     = 1.0;
    std::string why;
    const uint32_t rows_list[] = {1, 2, 3, 4, 9, 16, 31, 32, 48, 49, 64};
    const uint32_t dms[]       = {128, 256, 512, 1024, 1152, 2048, 4096, 6656, 8192};
    for (const uint32_t rows0 : rows_list) {
        for (const uint32_t dm : dms) {
            const uint64_t max_rows = std::min(slot, half) / (2u * uint64_t(dm));
            if (max_rows == 0) continue;
            const uint32_t rows = static_cast<uint32_t>(std::min<uint64_t>(rows0, max_rows));
            for (uint32_t T = 0; T < 3u && ok && !unsupported; ++T, ++idx) {
                prop::Rng rng(prop::trial_seed(cfg.seed ^ 0xF8F8ULL, idx));
                F8Trial   t;
                t.rn.rows          = rows;
                t.rn.d_model       = dm;
                t.rn.post_centered = (idx & 1u) != 0u;
                t.rn.next_centered = (idx & 2u) != 0u;
                t.rn.y_discard     = (idx & 4u) != 0u;
                t.rn.mode          = idx % 4u;
                t.terms            = T;
                t.x_mode           = idx % (T == 0u ? 2u : 3u);
                t.rn.next          = T != 0u || t.x_mode == 0u;
                t.rows_padded      = (idx % 5u == 0u) ? 256u : 128u;
                t.outliers         = (idx % 3u) == 1u;
                // Wave G10b rows_zero rotation (T >= 1): 0, round_up(rows, 64), rows, rows + 33 (<= rows_padded).
                const uint32_t rz_opts[] = {0u, (rows + 63u) & ~63u, rows, std::min(t.rows_padded, rows + 33u)};
                t.rows_zero        = T != 0u ? rz_opts[(idx / 3u) % 4u] : 0u;
                fill_f8_values(rng, &t);
                if (!run_f8_trial(f, mb, t, &why, &unsupported, &min_cos)) {
                    std::fprintf(stderr, "[PROP FAIL] %s (sweep)\n  input  : %s\n  reason : %s\n", name,
                                 show_f8(t).c_str(), why.c_str());
                    ok = false;
                }
            }
        }
    }
    if (ok && !unsupported) {
        std::printf("[prop] PASS %s: %u fixed shapes\n", name, idx);
        bool skip = false;
        ok        = prop::check<F8Trial>(
            name, cfg, [&](prop::Rng& r) { return gen_f8(r, slot, half); },
            [&](const F8Trial& t, std::string* w) {
                bool u = false;
                if (!run_f8_trial(f, mb, t, w, &u, &min_cos)) return false;
                skip = skip || u;
                return true;
            },
            [](const F8Trial& t) { return show_f8(t); });
        if (skip) unsupported = true;
        if (ok) std::printf("[prop] %s: min tensor cosine(y_red8, exact) %.6f\n", name, min_cos);
    }
    if (unsupported) std::printf("[prop] SKIP %s: fused FP8 res_norm Unsupported on this device\n", name);
    on_both([&](int r) { (void)f.ep[r].comm->barrier(); });  // both idle before the synchronous cudaFree
    return ok;
}

// ---------------------------------------------------------------------------------------------------------------------
// --bench-tp2
// ---------------------------------------------------------------------------------------------------------------------
struct LatStats {
    double median_us = 0, mean_us = 0, p99_us = 0, min_us = 0;
};

LatStats summarize(std::vector<double> v) {
    LatStats s;
    if (v.empty()) return s;
    std::sort(v.begin(), v.end());
    double sum = 0;
    for (const double x : v) sum += x;
    s.mean_us   = sum / static_cast<double>(v.size());
    s.median_us = v[v.size() / 2];
    s.p99_us    = v[std::min(v.size() - 1, (v.size() * 99) / 100)];
    s.min_us    = v.front();
    return s;
}

struct BenchArgs {
    int         rank        = 0;
    std::string master;
    uint16_t    port        = 0;
    std::string hcas;
    bool        loopback    = false;
    uint32_t    iters_small = 1000;
    uint32_t    iters_large = 100;
    uint64_t    staging     = 0;  // 0 = options_from_env()
    bool        res_norm    = false;  // Wave G10b --res-norm: fused res_norm (+ MXF4 / FP8) at R 32 x d 6656
    uint32_t    iters_rn    = 300;
};

double now_us() {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void print_line(int rank, const char* mode, const char* label, uint64_t bytes, uint32_t iters, const LatStats& s,
                uint32_t bf16_stage_max_ctas = 0u) {
    const double algbw = (s.median_us > 0) ? static_cast<double>(bytes) / (s.median_us * 1e-6) / 1e9 : 0.0;
    const double busbw = algbw * 2.0 * (2 - 1) / 2;  // n = 2 ranks: busbw == algbw
    if (bf16_stage_max_ctas != 0u) {
        std::printf("BENCH_TP2 rank=%d mode=%s size=%s bytes=%llu iters=%u median_us=%.2f mean_us=%.2f p99_us=%.2f "
                    "min_us=%.2f algbw_GBps=%.3f busbw_GBps=%.3f bf16_stage_max_ctas=%u\n",
                    rank, mode, label, static_cast<unsigned long long>(bytes), iters, s.median_us, s.mean_us, s.p99_us,
                    s.min_us, algbw, busbw, bf16_stage_max_ctas);
    } else {
        std::printf("BENCH_TP2 rank=%d mode=%s size=%s bytes=%llu iters=%u median_us=%.2f mean_us=%.2f p99_us=%.2f "
                    "min_us=%.2f algbw_GBps=%.3f busbw_GBps=%.3f\n",
                    rank, mode, label, static_cast<unsigned long long>(bytes), iters, s.median_us, s.mean_us, s.p99_us,
                    s.min_us, algbw, busbw);
    }
}

bool bench_rank(CudaDevice& dev, const BenchArgs& a, int rank) {
    RoceConfig cfg;
    cfg.rank        = rank;
    cfg.world_size  = 2;
    cfg.master_addr = a.master;
    cfg.master_port = a.port;
    cfg.hca_list    = a.loopback ? std::string("rocep1s0f0,roceP2p1s0f0") : a.hcas;
    cfg.loopback    = a.loopback;
    roce::RoceOptions opt = roce::options_from_env();
    if (a.staging != 0) opt.staging_bytes = a.staging;

    std::unique_ptr<RoceCollective> c;
    Status st = RoceCollective::create(cfg, opt, &c);
    if (!st.ok()) {
        std::fprintf(stderr, "BENCH_TP2 rank=%d create failed: %s\n", rank, st.message.c_str());
        return false;
    }
    std::string names;
    for (const std::string& n : c->hca_names()) names += (names.empty() ? "" : ",") + n;
    std::printf("BENCH_TP2_CONFIG rank=%d loopback=%d hcas=%s active_hcas=%u slot_bytes=%llu stripe=%d "
                "bf16_stage_max_ctas=%u\n",
                rank, a.loopback ? 1 : 0, names.empty() ? "-" : names.c_str(), c->num_hcas(),
                static_cast<unsigned long long>(c->slot_bytes()), opt.stripe ? 1 : 0, c->bf16_stage_max_ctas());

    std::unique_ptr<CudaStream> s;
    st = CudaStream::create(dev, &s);
    CudaBuffer buf;
    if (st.ok()) st = dev.alloc_device(16 * kMiB, 256, &buf);
    // Wave G10b --res-norm buffers (allocated BEFORE the first collective: no synchronous cudaMalloc can ever overlap
    // the peer's spinning doorbell kernel on the loopback plane). Muse-Glimmer verify shape: R 32, d 6656 (426 KB BF16
    // payload), rows_padded 128, T <= 2 (q_row = T * d / 2, s_term = rows_padded * 4 B, s_kt = T * s_term).
    constexpr uint32_t kRnRows = 32, kRnDim = 6656, kRnPad = 128;
    constexpr uint64_t kRnBytes = uint64_t(kRnRows) * kRnDim * 2;
    CudaBuffer         rn_y, rn_h, rn_x, rn_w, rn_q, rn_s, rn_r;
    if (a.res_norm) {
        for (CudaBuffer* b : {&rn_y, &rn_h, &rn_x}) {
            if (st.ok()) st = dev.alloc_device(kRnBytes, 256, b);
        }
        if (st.ok()) st = dev.alloc_device(4u * kRnDim, 256, &rn_w);  // post_w | next_w
        if (st.ok()) st = dev.alloc_device(uint64_t(kRnPad) * kRnDim, 256, &rn_q);
        if (st.ok()) st = dev.alloc_device(uint64_t(kRnDim / 64u) * 2u * kRnPad * 4u, 256, &rn_s);
        if (st.ok()) st = dev.alloc_device(uint64_t(kRnPad) * 4u, 256, &rn_r);
    }
    if (!st.ok()) {
        std::fprintf(stderr, "BENCH_TP2 rank=%d setup failed: %s\n", rank, st.message.c_str());
        return false;
    }
    const cudaStream_t cs = static_cast<cudaStream_t>(s->raw_stream());

    // Correctness gate over the full 16 MB: rank0 = 1.0, rank1 = 2.0 -> 3.0 everywhere.
    const uint64_t        n_max = 8 * kMiB;  // BF16 elements in 16 MiB
    std::vector<uint16_t> host(n_max, f2bf(static_cast<float>(rank + 1)));
    st = s->copy_h2d_async(buf.view(), host.data(), n_max * 2);
    if (st.ok()) st = c->all_reduce_bf16(buf.view(), n_max, *s);
    if (st.ok()) st = s->copy_d2h_async(host.data(), buf.view(), n_max * 2);
    if (st.ok()) st = s->synchronize();
    bool verify = st.ok();
    for (uint64_t i = 0; verify && i < n_max; ++i) verify = host[i] == f2bf(3.0f);
    if (st.ok()) st = s->memset_async(buf.view(), 0, 16 * kMiB);  // zeros stay zeros under repeated sums
    if (st.ok()) st = s->synchronize();
    if (!st.ok()) {
        std::fprintf(stderr, "BENCH_TP2 rank=%d verify failed: %s\n", rank, st.message.c_str());
        return false;
    }

    struct Size {
        uint64_t    elems;
        const char* label;
    };
    const Size sizes[] = {{2048, "4KB"}, {32768, "64KB"}, {524288, "1MB"}, {8388608, "16MB"}};
    LatStats   lat4k[2], lat16m[2];
    bool       ok = true;
    for (const Size& sz : sizes) {
        const uint64_t bytes = sz.elems * 2;
        const uint32_t iters = bytes <= 64 * kKiB ? a.iters_small : bytes <= kMiB ? std::max(a.iters_large, 200u)
                                                                                    : a.iters_large;
        const BufferView v = buf.view(0, bytes);
        for (int mode = 0; mode < 2 && ok; ++mode) {
            cudaGraphExec_t exec = nullptr;
            if (mode == 1) {
                cudaGraph_t g = nullptr;
                if (cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
                    ok = false;
                    break;
                }
                const Status      cst = c->all_reduce_bf16(v, sz.elems, *s);
                const cudaError_t ee  = cudaStreamEndCapture(cs, &g);
                if (!cst.ok() || ee != cudaSuccess || g == nullptr ||
                    cudaGraphInstantiate(&exec, g, 0ULL) != cudaSuccess) {
                    if (g != nullptr) (void)cudaGraphDestroy(g);
                    std::fprintf(stderr, "BENCH_TP2 rank=%d graph capture failed\n", rank);
                    ok = false;
                    break;
                }
                (void)cudaGraphDestroy(g);
            }
            auto one = [&]() -> bool {
                if (mode == 0) return c->all_reduce_bf16(v, sz.elems, *s).ok();
                return cudaGraphLaunch(exec, cs) == cudaSuccess;
            };
            for (int w = 0; w < 10 && ok; ++w) ok = one() && cudaStreamSynchronize(cs) == cudaSuccess;
            if (ok) ok = c->barrier().ok();  // align both ranks before timing
            std::vector<double> us;
            us.reserve(iters);
            for (uint32_t i = 0; i < iters && ok; ++i) {
                const double t0 = now_us();
                ok = one() && cudaStreamSynchronize(cs) == cudaSuccess;
                us.push_back(now_us() - t0);
            }
            if (exec != nullptr) (void)cudaGraphExecDestroy(exec);
            if (!ok) {
                std::fprintf(stderr, "BENCH_TP2 rank=%d %s %s failed (%s)\n", rank, mode ? "graph" : "eager",
                             sz.label, c->last_error().c_str());
                break;
            }
            const LatStats ls = summarize(us);
            print_line(rank, mode ? "graph" : "eager", sz.label, bytes, iters, ls);
            if (sz.elems == 2048) lat4k[mode] = ls;
            if (sz.elems == 8388608) lat16m[mode] = ls;
        }
        if (!ok) break;
    }
    // Wave G10b --res-norm: fused all_reduce_bf16_res_norm at R 32 x d 6656 (BF16 wire: stage_multi -> wait_ack ->
    // combine; FP8 wire: stage_fp8_multi -> wait_ack -> combine) x MXF4 T 0 / 1 / 2 x rows_zero rows_padded / 64,
    // eager + CUDA graph, timed per call (host sync). Sweep the stage grids by rebuilding with
    // STATOR_ROCE_BF16_STAGE_MAX_CTAS=1|2|4|6|8|13|48 (Wave G11 default 4) or -DST_ROCE_FP8_STAGE_MAX_CTAS=N. A shape the
    // device rejects (Unsupported: CC < 12.0 for MXF4, < 8.9 for FP8) prints a SKIP line on both ranks.
    auto time_call = [&](const char* label, uint64_t bytes, uint32_t iters, auto&& call) -> bool {
        const Status w0 = call();
        if (w0.code == ErrorCode::Unsupported) {
            std::printf("BENCH_TP2 rank=%d size=%s SKIP (%s)\n", rank, label, w0.message.c_str());
            return true;
        }
        if (!w0.ok() || cudaStreamSynchronize(cs) != cudaSuccess) return false;
        for (int mode = 0; mode < 2; ++mode) {
            cudaGraphExec_t exec = nullptr;
            if (mode == 1) {
                cudaGraph_t g = nullptr;
                if (cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal) != cudaSuccess) return false;
                const Status      cst = call();
                const cudaError_t ee  = cudaStreamEndCapture(cs, &g);
                if (!cst.ok() || ee != cudaSuccess || g == nullptr ||
                    cudaGraphInstantiate(&exec, g, 0ULL) != cudaSuccess) {
                    if (g != nullptr) (void)cudaGraphDestroy(g);
                    std::fprintf(stderr, "BENCH_TP2 rank=%d %s graph capture failed\n", rank, label);
                    return false;
                }
                (void)cudaGraphDestroy(g);
            }
            auto one = [&]() -> bool {
                if (mode == 0) return call().ok();
                return cudaGraphLaunch(exec, cs) == cudaSuccess;
            };
            bool good = true;
            for (int w = 0; w < 10 && good; ++w) good = one() && cudaStreamSynchronize(cs) == cudaSuccess;
            if (good) good = c->barrier().ok();  // align both ranks before timing
            std::vector<double> us;
            us.reserve(iters);
            for (uint32_t i = 0; i < iters && good; ++i) {
                const double t0 = now_us();
                good            = one() && cudaStreamSynchronize(cs) == cudaSuccess;
                us.push_back(now_us() - t0);
            }
            if (exec != nullptr) (void)cudaGraphExecDestroy(exec);
            if (!good) {
                std::fprintf(stderr, "BENCH_TP2 rank=%d %s %s failed (%s)\n", rank, mode ? "graph" : "eager", label,
                             c->last_error().c_str());
                return false;
            }
            print_line(rank, mode ? "graph" : "eager", label, bytes, iters, summarize(us), c->bf16_stage_max_ctas());
        }
        return true;
    };
    if (ok && a.res_norm) {
        // Finite inputs: y (constant: y_discard), h (accumulates a bounded n per call), small weights.
        std::vector<uint16_t> yv(kRnBytes / 2), hv(kRnBytes / 2), wv(2u * kRnDim);
        for (size_t i = 0; i < yv.size(); ++i) {
            yv[i] = f2bf(0.03125f * static_cast<float>(static_cast<int>((i * 7u + static_cast<size_t>(rank)) % 17u) - 8));
            hv[i] = f2bf(0.015625f * static_cast<float>(static_cast<int>(i % 13u) - 6));
        }
        for (size_t i = 0; i < wv.size(); ++i) {
            wv[i] = f2bf(0.0078125f * static_cast<float>(static_cast<int>(i % 5u) - 2));
        }
        st = s->copy_h2d_async(rn_y.view(), yv.data(), kRnBytes);
        if (st.ok()) st = s->copy_h2d_async(rn_h.view(), hv.data(), kRnBytes);
        if (st.ok()) st = s->copy_h2d_async(rn_w.view(), wv.data(), wv.size() * 2u);
        if (st.ok()) st = s->synchronize();
        ok = st.ok();
        const BufferView y = rn_y.view(0, kRnBytes);
        for (uint32_t wire = 0; wire < 2u && ok; ++wire) {  // 0: BF16 (exact), 1: FP8 (fp8_ar)
            for (uint32_t T = 0; T <= 2u && ok; ++T) {
                for (const uint32_t rz : {0u, 64u}) {
                    if (!ok || (T == 0u && rz != 0u)) continue;
                    CollectiveResNorm rn;
                    rn.post_w        = rn_w.view(0, uint64_t(kRnDim) * 2u);
                    rn.h_inout       = rn_h.view(0, kRnBytes);
                    rn.next_w        = rn_w.view(uint64_t(kRnDim) * 2u, uint64_t(kRnDim) * 2u);
                    rn.x_out         = rn_x.view(0, kRnBytes);
                    rn.rows          = kRnRows;
                    rn.d_model       = kRnDim;
                    rn.post_centered = true;
                    rn.next_centered = true;
                    rn.y_discard     = true;
                    rn.fp8_ar        = wire == 1u;
                    if (T != 0u) {  // the Muse-Glimmer fused verify operand: x_discard + MXF4
                        rn.x_discard          = true;
                        rn.mxf4.q_out         = rn_q.view().dev_ptr<uint8_t>();
                        rn.mxf4.s_out         = rn_s.view().dev_ptr<uint32_t>();
                        rn.mxf4.row_scale_out = rn_r.view().dev_ptr<float>();
                        rn.mxf4.q_row_bytes   = uint64_t(T) * kRnDim / 2u;
                        rn.mxf4.s_term_bytes  = uint64_t(kRnPad) * 4u;
                        rn.mxf4.s_kt_bytes    = uint64_t(T) * kRnPad * 4u;
                        rn.mxf4.rows_padded   = kRnPad;
                        rn.mxf4.terms         = T;
                        rn.mxf4.rows_zero     = rz;
                    }
                    char label[64];
                    std::snprintf(label, sizeof(label), "res_norm_%s_R32_d6656_T%u_rz%u", wire ? "fp8" : "bf16", T,
                                  rz == 0u ? kRnPad : rz);
                    ok = time_call(label, kRnBytes, a.iters_rn,
                                   [&]() { return c->all_reduce_bf16_res_norm(y, rn, *s); });
                }
            }
        }
    }
    auto gbps = [](const LatStats& l) { return l.median_us > 0 ? 16.0 * kMiB / (l.median_us * 1e-6) / 1e9 : 0.0; };
    std::printf("BENCH_TP2_SUMMARY rank=%d loopback=%d active_hcas=%u lat4k_eager_us=%.2f lat4k_graph_us=%.2f "
                "lat4k_eager_p99_us=%.2f lat16m_eager_ms=%.3f lat16m_graph_ms=%.3f bw16m_eager_GBps=%.3f "
                "bw16m_graph_GBps=%.3f verify=%s\n",
                rank, a.loopback ? 1 : 0, c->num_hcas(), lat4k[0].median_us, lat4k[1].median_us, lat4k[0].p99_us,
                lat16m[0].median_us / 1000.0, lat16m[1].median_us / 1000.0, gbps(lat16m[0]), gbps(lat16m[1]),
                verify ? "PASS" : "FAIL");
    if (ok) ok = c->barrier().ok();  // neither rank tears down while the other still benchmarks
    return ok && verify;
}

int run_bench(int argc, char** argv, int at) {
    if (at + 4 >= argc) {
        std::fprintf(stderr, "usage: %s --bench-tp2 <rank> <master_ip> <port> <hcas|loopback> [--loopback] "
                             "[--iters-small N] [--iters-large N] [--staging BYTES] [--res-norm] [--iters-rn N]\n",
                     argv[0]);
        return 2;
    }
    BenchArgs a;
    a.rank   = std::atoi(argv[at + 1]);
    a.master = argv[at + 2];
    const long port = std::strtol(argv[at + 3], nullptr, 10);
    a.hcas   = argv[at + 4];
    a.loopback = a.hcas == "loopback";
    for (int i = at + 5; i < argc; ++i) {
        const std::string f = argv[i];
        if (f == "--loopback") {
            a.loopback = true;
        } else if (f == "--iters-small" && i + 1 < argc) {
            a.iters_small = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (f == "--iters-large" && i + 1 < argc) {
            a.iters_large = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (f == "--staging" && i + 1 < argc) {
            a.staging = std::strtoull(argv[++i], nullptr, 0);
        } else if (f == "--res-norm") {
            a.res_norm = true;
        } else if (f == "--iters-rn" && i + 1 < argc) {
            a.iters_rn = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        }
    }
    if ((a.rank != 0 && a.rank != 1) || port <= 0 || port > 65535 || a.iters_small == 0 || a.iters_large == 0 ||
        a.iters_rn == 0) {
        std::fprintf(stderr, "--bench-tp2: invalid rank / port / iteration count\n");
        return 2;
    }
    a.port = static_cast<uint16_t>(port);

    std::unique_ptr<CudaDevice> dev;
    const Status                st = CudaDevice::create(&dev, 0);
    if (!st.ok() || dev == nullptr) {
        std::fprintf(stderr, "--bench-tp2: no CUDA device (%s)\n", st.message.c_str());
        return 77;
    }
    std::printf("BENCH_TP2_START rank=%d master=%s:%u hcas=%s loopback=%d iters_small=%u iters_large=%u\n", a.rank,
                a.master.c_str(), static_cast<unsigned>(a.port), a.hcas.c_str(), a.loopback ? 1 : 0, a.iters_small,
                a.iters_large);
    std::fflush(stdout);
    bool ok = true;
    if (a.loopback) {  // dry run: both ranks in this process
        bool r_ok[2] = {false, false};
        on_both([&](int r) { r_ok[r] = bench_rank(*dev, a, r); });
        ok = r_ok[0] && r_ok[1];
    } else {
        ok = bench_rank(*dev, a, a.rank);
    }
    std::printf("BENCH_TP2_END status=%s\n", ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}

// ---------------------------------------------------------------------------------------------------------------------
// Property 10 (Wave G11): bf16_stage_max_ctas invariance across cap in {1, 2, 4, 6, 8, 13, 48} and rollback
// STATOR_NO_ROCE_G11_STAGE_CAP=1, plus preloaded local combine + __ldg / prefetched next_w alignment parity and
// sticky-fault / abort safety.
// ---------------------------------------------------------------------------------------------------------------------
class ScopedEnv {
public:
    ScopedEnv(const char* name, const char* val) : name_(name) {
        const char* old = std::getenv(name);
        had_            = old != nullptr;
        if (had_) old_ = old;
        if (val != nullptr) {
            ::setenv(name, val, 1);
        } else {
            ::unsetenv(name);
        }
    }
    ~ScopedEnv() {
        if (had_) {
            ::setenv(name_.c_str(), old_.c_str(), 1);
        } else {
            ::unsetenv(name_.c_str());
        }
    }
    ScopedEnv(const ScopedEnv&) = delete;
    ScopedEnv& operator=(const ScopedEnv&) = delete;

private:
    std::string name_;
    std::string old_;
    bool        had_ = false;
};

struct CapCase {
    MxTrial  mx;
    bool     use_mx = false;
};

struct CapOut {
    std::vector<uint16_t> y[2], h[2], x[2];
    std::vector<uint8_t>  q[2], s[2], r[2];
};

bool run_cap_case(Fabric& f, MxBufs mb[2], const CapCase& tc, CapOut* out, bool* mx_unsupported, std::string* why) {
    const RnTrial& rt   = tc.mx.rn;
    const uint32_t d    = rt.d_model;
    const uint64_t n    = uint64_t(rt.rows) * d;
    const uint64_t nb   = n * 2;
    const uint64_t wb   = uint64_t(d) * 2;
    const uint64_t half = f.scratch / 2;
    const bool     mx   = tc.use_mx;
    const uint64_t qb   = mx ? tc.mx.q_bytes() : 0;
    const uint64_t sb   = mx ? tc.mx.s_bytes() : 0;
    const uint64_t rb   = mx ? tc.mx.r_bytes() : 0;
    *mx_unsupported     = false;
    Status st[2], call_st[2];
    on_both([&](int r) {
        Endpoint& e = f.ep[r];
        MxBufs&   m = mb[r];
        out->y[r].assign(n, 0);
        out->h[r].assign(n, 0);
        out->x[r].assign(n, 0);
        out->q[r].assign(qb, 0);
        out->s[r].assign(sb, 0);
        out->r[r].assign(rb, 0);
        const BufferView y   = e.a.view(0, nb);
        const BufferView h   = e.x.view(0, nb);
        const BufferView xo  = e.c.view(0, nb);
        const BufferView pwv = e.inj.view(0, wb);
        const BufferView nwv = e.inj.view(half, wb);
        CollectiveResNorm rn;
        rn.post_w        = pwv;
        rn.h_inout       = h;
        rn.next_w        = rt.next ? nwv : BufferView{};
        rn.x_out         = rt.next && (!mx || tc.mx.x_mode != 1u) ? xo : BufferView{};
        rn.rows          = rt.rows;
        rn.d_model       = d;
        rn.post_eps      = rt.post_eps;
        rn.next_eps      = rt.next_eps;
        rn.post_centered = rt.post_centered;
        rn.next_centered = rt.next_centered;
        rn.y_discard     = rt.y_discard;
        if (mx) {
            rn.x_discard          = tc.mx.x_mode == 2u;
            rn.mxf4.q_out         = m.q.view().dev_ptr<uint8_t>();
            rn.mxf4.s_out         = m.s.view().dev_ptr<uint32_t>();
            rn.mxf4.row_scale_out = m.r.view().dev_ptr<float>();
            rn.mxf4.q_row_bytes   = tc.mx.q_row();
            rn.mxf4.s_term_bytes  = tc.mx.s_term();
            rn.mxf4.s_kt_bytes    = tc.mx.s_kt();
            rn.mxf4.rows_padded   = tc.mx.rows_padded;
            rn.mxf4.terms         = tc.mx.terms;
            rn.mxf4.rows_zero     = tc.mx.rows_zero;
        }
        Status s = e.stream->copy_h2d_async(y, rt.y[r].data(), nb);
        if (s.ok()) s = e.stream->copy_h2d_async(h, rt.h.data(), nb);
        if (s.ok()) s = e.stream->copy_h2d_async(pwv, rt.pw.data(), wb);
        if (s.ok()) s = e.stream->copy_h2d_async(nwv, rt.nw.data(), wb);
        if (s.ok()) s = e.stream->memset_async(xo, kMxXPoison, nb);
        if (mx) {
            if (s.ok()) s = e.stream->memset_async(m.q.view(), kMxPoison, qb);
            if (s.ok()) s = e.stream->memset_async(m.s.view(), kMxPoison, sb);
            if (s.ok()) s = e.stream->memset_async(m.r.view(), kMxPoison, rb);
        }
        if (s.ok()) {
            call_st[r] = e.comm->all_reduce_bf16_res_norm(y, rn, *e.stream);
            if (call_st[r].code == ErrorCode::Unsupported) {
                st[r] = e.stream->synchronize();
                return;
            }
            s = call_st[r];
        }
        if (s.ok()) s = e.stream->copy_d2h_async(out->y[r].data(), y, nb);
        if (s.ok()) s = e.stream->copy_d2h_async(out->h[r].data(), h, nb);
        if (s.ok()) s = e.stream->copy_d2h_async(out->x[r].data(), xo, nb);
        if (mx) {
            if (s.ok()) s = e.stream->copy_d2h_async(out->q[r].data(), m.q.view(), qb);
            if (s.ok()) s = e.stream->copy_d2h_async(out->s[r].data(), m.s.view(), sb);
            if (s.ok()) s = e.stream->copy_d2h_async(out->r[r].data(), m.r.view(), rb);
        }
        if (s.ok()) s = e.stream->synchronize();
        st[r] = s;
    });
    if (mx && (call_st[0].code == ErrorCode::Unsupported || call_st[1].code == ErrorCode::Unsupported)) {
        if (call_st[0].code != call_st[1].code) {
            *why = "MXF4 Unsupported on one rank only";
            return false;
        }
        *mx_unsupported = true;
        return true;
    }
    for (int r = 0; r < 2; ++r) {
        if (!st[r].ok()) {
            *why = "rank " + std::to_string(r) + ": " + st[r].message;
            return false;
        }
        if (!f.ep[r].comm->healthy()) {
            *why = "rank " + std::to_string(r) + " unhealthy: " + f.ep[r].comm->last_error();
            return false;
        }
    }
    return true;
}

bool prop_bf16_stage_cap_invariance(CudaDevice& dev, const prop::Config& cfg) {
    // 2 MiB staging -> 512 KiB slots (fits R=32 x d=6656 = 426 KiB and R=32 x d=8192 = 524 KiB -> wait: 32*8192*2 =
    // 524288 == 512 KiB exactly!). Use 4 MiB staging (1 MiB slots) so even R=64 x d=8192 fits comfortably.
    constexpr uint64_t kCapStaging = 4 * kMiB;
    constexpr uint64_t kCapScratch = 2 * kMiB + 4096;
    prop::Rng          rng(prop::trial_seed(cfg.seed ^ 0x611CA9ULL, 0));

    std::vector<CapCase> cases;
    auto add_fixed = [&](uint32_t rows, uint32_t d, uint32_t terms, uint32_t rp, uint32_t rz, uint32_t x_mode,
                         bool next, bool y_disc, uint32_t mode) {
        CapCase c;
        c.use_mx              = terms != 0u;
        c.mx.rn.rows          = rows;
        c.mx.rn.d_model       = d;
        c.mx.rn.post_centered = rng.chance(1, 2);
        c.mx.rn.next_centered = rng.chance(1, 2);
        c.mx.rn.next          = c.use_mx ? true : next;
        c.mx.rn.y_discard     = y_disc;
        c.mx.rn.mode          = mode;
        c.mx.terms            = terms;
        c.mx.rows_padded      = rp;
        c.mx.rows_zero        = rz;
        c.mx.x_mode           = x_mode;
        c.mx.pad              = rng.chance(1, 2) ? 1u : 0u;
        fill_rn_values(rng, &c.mx.rn);
        cases.push_back(std::move(c));
    };
    // Exact Muse-Glimmer verify shape + edge cases (all > 64 KiB -> stage_multi + combine_multi).
    add_fixed(32, 6656, 2, 128, 64, 2, true, true, 0);
    add_fixed(32, 6656, 1, 128, 128, 0, true, false, 1);  // edge NaN/Inf/-0
    add_fixed(32, 6656, 0, 128, 0, 0, true, false, 1);    // non-MXF4 edge NaN/Inf/-0
    add_fixed(16, 8192, 2, 128, 64, 1, true, true, 2);    // max dim 8192, 2 batches of next_w
    add_fixed(24, 4160, 0, 128, 0, 0, false, false, 3);   // next_w == nullptr, > 64 KiB

    const uint32_t n_rand = std::min<uint32_t>(cfg.trials, 16u);
    static const std::vector<uint64_t> kCapDims = {2048, 4096, 4160, 6656, 8192};
    for (uint32_t i = 0; i < n_rand; ++i) {
        const uint32_t d        = static_cast<uint32_t>(rng.chance(2, 3) ? rng.pick(kCapDims) : 64u * rng.range(16, 128));
        const uint32_t min_rows = static_cast<uint32_t>((roce::kRoceFastMinBytes / (2u * uint64_t(d))) + 1u);
        const uint32_t max_rows = static_cast<uint32_t>(std::min<uint64_t>(48u, (kCapStaging / 4u) / (2u * uint64_t(d))));
        const uint32_t rows =
            min_rows <= max_rows ? static_cast<uint32_t>(rng.range(min_rows, max_rows)) : max_rows;
        const uint32_t terms = static_cast<uint32_t>(rng.below(3));  // 0, 1, 2
        const uint32_t rp    = rng.chance(3, 4) ? 128u : 256u;
        const uint32_t rz    = terms != 0u ? pick_rows_zero(rng, rows, rp) : 0u;
        add_fixed(rows, d, terms, rp, rz, static_cast<uint32_t>(rng.below(3)), rng.chance(3, 4), rng.chance(1, 2),
                  static_cast<uint32_t>(rng.below(4)));
    }

    // 1. Baseline via rollback STATOR_NO_ROCE_G11_STAGE_CAP=1 (uncapped = 48).
    std::vector<CapOut> baseline(cases.size());
    std::vector<bool>   skipped(cases.size(), false);
    {
        ScopedEnv rb("STATOR_NO_ROCE_G11_STAGE_CAP", "1");
        ScopedEnv tu("STATOR_ROCE_BF16_STAGE_MAX_CTAS", nullptr);
        Fabric    fb;
        if (!make_fabric(dev, 41010, kCapStaging, kCapScratch, &fb)) return false;
        for (int r = 0; r < 2; ++r) {
            if (fb.ep[r].comm->bf16_stage_max_ctas() != roce::kRoceMaxCtas) {
                std::fprintf(stderr, "[PROP FAIL] G11 rollback cap rank %d: got %u, expected %u\n", r,
                             fb.ep[r].comm->bf16_stage_max_ctas(), roce::kRoceMaxCtas);
                return false;
            }
        }
        MxBufs mb[2];
        if (!alloc_mx_bufs(dev, fb, mb)) return false;
        for (size_t i = 0; i < cases.size(); ++i) {
            bool        unsup = false;
            std::string why;
            if (!run_cap_case(fb, mb, cases[i], &baseline[i], &unsup, &why)) {
                std::fprintf(stderr, "[PROP FAIL] G11 stage-cap baseline case %zu (%s): %s\n", i,
                             show_mx(cases[i].mx).c_str(), why.c_str());
                return false;
            }
            skipped[i] = unsup;
        }
        on_both([&](int r) { (void)fb.ep[r].comm->barrier(); });
    }

    // 2. Sweep cap in {1, 2, 4, 6, 8, 13, 48} via STATOR_ROCE_BF16_STAGE_MAX_CTAS; require 0-bit identity vs baseline.
    const uint32_t caps[] = {1u, 2u, 4u, 6u, 8u, 13u, 48u};
    for (size_t ci = 0; ci < sizeof(caps) / sizeof(caps[0]); ++ci) {
        const uint32_t    cap = caps[ci];
        const std::string val = std::to_string(cap);
        ScopedEnv         rb("STATOR_NO_ROCE_G11_STAGE_CAP", nullptr);
        ScopedEnv         tu("STATOR_ROCE_BF16_STAGE_MAX_CTAS", val.c_str());
        Fabric            fc;
        if (!make_fabric(dev, static_cast<uint16_t>(41011u + ci), kCapStaging, kCapScratch, &fc)) return false;
        for (int r = 0; r < 2; ++r) {
            if (fc.ep[r].comm->bf16_stage_max_ctas() != cap) {
                std::fprintf(stderr, "[PROP FAIL] G11 stage cap=%u rank %d: accessor returned %u\n", cap, r,
                             fc.ep[r].comm->bf16_stage_max_ctas());
                return false;
            }
        }
        MxBufs mb[2];
        if (!alloc_mx_bufs(dev, fc, mb)) return false;
        for (size_t i = 0; i < cases.size(); ++i) {
            CapOut      got;
            bool        unsup = false;
            std::string why;
            if (!run_cap_case(fc, mb, cases[i], &got, &unsup, &why)) {
                std::fprintf(stderr, "[PROP FAIL] G11 stage cap=%u case %zu (%s): %s\n", cap, i,
                             show_mx(cases[i].mx).c_str(), why.c_str());
                return false;
            }
            if (unsup != skipped[i]) {
                std::fprintf(stderr, "[PROP FAIL] G11 stage cap=%u case %zu: Unsupported mismatch\n", cap, i);
                return false;
            }
            if (unsup) continue;
            for (int r = 0; r < 2; ++r) {
                if (got.y[r] != baseline[i].y[r] || got.h[r] != baseline[i].h[r] || got.x[r] != baseline[i].x[r] ||
                    got.q[r] != baseline[i].q[r] || got.s[r] != baseline[i].s[r] || got.r[r] != baseline[i].r[r]) {
                    std::fprintf(stderr,
                                 "[PROP FAIL] G11 stage cap=%u vs rollback(48) case %zu rank %d (%s): bitwise diff\n",
                                 cap, i, r, show_mx(cases[i].mx).c_str());
                    return false;
                }
            }
        }
        on_both([&](int r) { (void)fc.ep[r].comm->barrier(); });
    }
    std::printf("[prop] PASS G11 bf16_stage_max_ctas invariance ({1,2,4,6,8,13,48} == STATOR_NO_ROCE_G11_STAGE_CAP=1, "
                "%zu cases)\n",
                cases.size());
    return true;
}

// Preloaded local combine + __ldg / prefetched next_w parity for BOTH 16 B aligned and misaligned BF16 pointers
// (off in {0, 2, 4, 6, 8, 10, 12, 14} B) across d <= 4096 (1 batch) and d > 4096 (2 batches, incl. 4094/4096/4098/6656/8192).
bool prop_res_norm_preload_align(CudaDevice& dev, Fabric& f, const prop::Config& cfg) {
    const uint64_t slot = f.ep[0].comm->slot_bytes();
    const uint64_t half = f.scratch / 2;
    MxBufs         mb[2];
    if (!alloc_mx_bufs(dev, f, mb)) return false;

    prop::Rng          rng(prop::trial_seed(cfg.seed ^ 0x611A116ULL, 0));
    const uint32_t     dms[]     = {2048, 4094, 4096, 4098, 4100, 6656, 8192};
    const uint64_t     offsets[] = {0, 2, 4, 6, 8, 10, 12, 14};
    bool               ok        = true;
    uint32_t           checked   = 0;
    uint32_t           mx_checked = 0;

    for (uint32_t idx = 0; idx < 32u && ok; ++idx) {
        const uint32_t d        = idx < 14u ? dms[idx % 7u] : static_cast<uint32_t>(rng.chance(1, 2) ? dms[rng.below(7)]
                                                                                                     : rng.range(1024, 8192));
        const uint64_t off_y    = (idx & 1u) == 0u ? 0u : offsets[1u + (idx / 2u) % 7u];  // alternate aligned / misaligned
        const uint64_t off_h    = offsets[rng.below(8)];
        const uint64_t off_x    = offsets[rng.below(8)];
        const uint64_t off_pw   = offsets[rng.below(8)];
        const uint64_t off_nw   = offsets[rng.below(8)];
        const uint32_t min_rows = static_cast<uint32_t>((roce::kRoceFastMinBytes / (2u * uint64_t(d))) + 1u);
        const uint32_t max_rows = static_cast<uint32_t>(std::min<uint64_t>(32u, (std::min(slot, half) - 64u) / (2u * d)));
        const uint32_t rows     = min_rows <= max_rows ? static_cast<uint32_t>(rng.range(min_rows, max_rows)) : max_rows;
        const bool     want_mx  = (d % 64u == 0u) && ((idx % 3u) != 0u);
        const uint32_t terms    = want_mx ? (1u + (idx & 1u)) : 0u;

        RnTrial t;
        t.rows          = rows;
        t.d_model       = d;
        t.post_centered = (idx & 1u) != 0u;
        t.next_centered = (idx & 2u) != 0u;
        t.next          = want_mx ? true : ((idx & 4u) != 0u);
        t.y_discard     = (idx & 8u) != 0u;
        t.mode          = idx % 4u;
        fill_rn_values(rng, &t);

        const uint64_t n      = uint64_t(rows) * d;
        const uint64_t nb     = n * 2;
        const uint64_t wb     = uint64_t(d) * 2;
        const uint32_t rp     = 128u;
        const uint32_t rz     = want_mx ? pick_rows_zero(rng, rows, rp) : 0u;
        const uint64_t q_row  = want_mx ? uint64_t(terms) * d / 2u : 0u;
        const uint64_t s_term = uint64_t(rp) * 4u;
        const uint64_t s_kt   = uint64_t(terms) * s_term;
        const uint64_t qb     = want_mx ? uint64_t(rp) * q_row : 0u;
        const uint64_t sb     = want_mx ? uint64_t(d / 64u) * s_kt : 0u;
        const uint64_t rb     = want_mx ? uint64_t(rp) * 4u : 0u;

        std::vector<uint16_t> y_f[2], h_f[2], x_f[2], y_u[2], h_u[2], x_u[2];
        std::vector<uint8_t>  q_f[2], s_f[2], r_f[2], q_u[2], s_u[2], r_u[2];
        Status                st[2], fused_st[2];
        bool                  ran_mx[2] = {false, false};
        on_both([&](int r) {
            Endpoint&          e  = f.ep[r];
            MxBufs&            m  = mb[r];
            const cudaStream_t cs = static_cast<cudaStream_t>(e.stream->raw_stream());
            for (auto* v : {&y_f[r], &h_f[r], &x_f[r], &y_u[r], &h_u[r], &x_u[r]}) v->assign(n, 0);
            for (auto* v : {&q_f[r], &q_u[r]}) v->assign(qb, 0);
            for (auto* v : {&s_f[r], &s_u[r]}) v->assign(sb, 0);
            for (auto* v : {&r_f[r], &r_u[r]}) v->assign(rb, 0);
            const BufferView y   = e.a.view(off_y, nb);
            const BufferView h   = e.x.view(off_h, nb);
            const BufferView xo  = e.c.view(off_x, nb);
            const BufferView yu  = e.b.view(0, nb);
            const BufferView hu  = e.xr.view(0, nb);
            const BufferView xu  = e.c.view(half, nb);
            const BufferView pwv = e.inj.view(off_pw, wb);
            const BufferView nwv = e.inj.view(half + off_nw, wb);

            CollectiveResNorm df;
            df.post_w        = pwv;
            df.h_inout       = h;
            df.next_w        = t.next ? nwv : BufferView{};
            df.x_out         = t.next ? xo : BufferView{};
            df.rows          = rows;
            df.d_model       = d;
            df.post_eps      = t.post_eps;
            df.next_eps      = t.next_eps;
            df.post_centered = t.post_centered;
            df.next_centered = t.next_centered;
            df.y_discard     = t.y_discard;
            if (want_mx) {
                df.mxf4.q_out         = m.q.view().dev_ptr<uint8_t>();
                df.mxf4.s_out         = m.s.view().dev_ptr<uint32_t>();
                df.mxf4.row_scale_out = m.r.view().dev_ptr<float>();
                df.mxf4.q_row_bytes   = q_row;
                df.mxf4.s_term_bytes  = s_term;
                df.mxf4.s_kt_bytes    = s_kt;
                df.mxf4.rows_padded   = rp;
                df.mxf4.terms         = terms;
                df.mxf4.rows_zero     = rz;
            }
            Status s = e.stream->copy_h2d_async(y, t.y[r].data(), nb);
            if (s.ok()) s = e.stream->copy_h2d_async(h, t.h.data(), nb);
            if (s.ok()) s = e.stream->copy_h2d_async(hu, t.h.data(), nb);
            if (s.ok()) s = e.stream->copy_h2d_async(pwv, t.pw.data(), wb);
            if (s.ok()) s = e.stream->copy_h2d_async(nwv, t.nw.data(), wb);
            if (s.ok()) s = e.stream->memset_async(xo, kMxXPoison, nb);
            if (s.ok()) s = e.stream->memset_async(xu, 0, nb);
            if (want_mx) {
                for (const CudaBuffer* b : {&m.q, &m.qr}) {
                    if (s.ok()) s = e.stream->memset_async(b->view(), kMxPoison, qb);
                }
                for (const CudaBuffer* b : {&m.s, &m.sr}) {
                    if (s.ok()) s = e.stream->memset_async(b->view(), kMxPoison, sb);
                }
                for (const CudaBuffer* b : {&m.r, &m.rr}) {
                    if (s.ok()) s = e.stream->memset_async(b->view(), kMxPoison, rb);
                }
            }
            if (s.ok()) {
                fused_st[r] = e.comm->all_reduce_bf16_res_norm(y, df, *e.stream);
                if (want_mx && fused_st[r].code == ErrorCode::Unsupported) {
                    // Fall back to non-MXF4 on CC < 12.0 so alignment parity still runs.
                    df.mxf4     = CollectiveMxf4Out{};
                    fused_st[r] = e.comm->all_reduce_bf16_res_norm(y, df, *e.stream);
                }
                s = fused_st[r];
            }
            ran_mx[r] = df.mxf4.terms != 0u;
            if (s.ok()) s = e.stream->synchronize();
            // Unfused reference: all_reduce_bf16 + st_test_res_norm_ref (+ st_test_mxf4_quant_ref).
            if (s.ok()) s = e.stream->copy_h2d_async(yu, t.y[r].data(), nb);
            if (s.ok()) s = e.comm->all_reduce_bf16(yu, static_cast<size_t>(n), *e.stream);
            if (s.ok()) {
                st_test_res_norm_ref<<<rows, 256, 0, cs>>>(
                    yu.dev_ptr<const uint16_t>(), pwv.dev_ptr<const uint16_t>(), hu.dev_ptr<uint16_t>(), d, t.post_eps,
                    t.post_centered ? 2 : 1, t.next ? nwv.dev_ptr<const uint16_t>() : nullptr,
                    t.next ? xu.dev_ptr<uint16_t>() : nullptr, t.next_eps, t.next_centered ? 2 : 1);
                const cudaError_t ce = cudaGetLastError();
                if (ce != cudaSuccess) s = Status::Err(ErrorCode::BackendError, cudaGetErrorString(ce));
            }
            if (s.ok() && df.mxf4.terms != 0u) {
                StTestMxParams qp{};
                qp.x         = xu.dev_ptr<const uint16_t>();
                qp.q         = m.qr.view().dev_ptr<uint8_t>();
                qp.s         = m.sr.view().dev_ptr<uint32_t>();
                qp.row_scale = m.rr.view().dev_ptr<float>();
                qp.q_row     = q_row;
                qp.s_term    = s_term / 4u;
                qp.s_kt      = s_kt / 4u;
                qp.ldx       = d;
                qp.rows      = rows;
                qp.k         = d;
                if (terms == 1u) {
                    st_test_mxf4_quant_ref<1u><<<rp, 256, 0, cs>>>(qp);
                } else {
                    st_test_mxf4_quant_ref<2u><<<rp, 256, 0, cs>>>(qp);
                }
                const cudaError_t ce = cudaGetLastError();
                if (ce != cudaSuccess) s = Status::Err(ErrorCode::BackendError, cudaGetErrorString(ce));
            }
            if (s.ok()) s = e.stream->copy_d2h_async(y_f[r].data(), y, nb);
            if (s.ok()) s = e.stream->copy_d2h_async(h_f[r].data(), h, nb);
            if (s.ok()) s = e.stream->copy_d2h_async(x_f[r].data(), xo, nb);
            if (s.ok()) s = e.stream->copy_d2h_async(y_u[r].data(), yu, nb);
            if (s.ok()) s = e.stream->copy_d2h_async(h_u[r].data(), hu, nb);
            if (s.ok()) s = e.stream->copy_d2h_async(x_u[r].data(), xu, nb);
            if (df.mxf4.terms != 0u) {
                if (s.ok()) s = e.stream->copy_d2h_async(q_f[r].data(), m.q.view(), qb);
                if (s.ok()) s = e.stream->copy_d2h_async(s_f[r].data(), m.s.view(), sb);
                if (s.ok()) s = e.stream->copy_d2h_async(r_f[r].data(), m.r.view(), rb);
                if (s.ok()) s = e.stream->copy_d2h_async(q_u[r].data(), m.qr.view(), qb);
                if (s.ok()) s = e.stream->copy_d2h_async(s_u[r].data(), m.sr.view(), sb);
                if (s.ok()) s = e.stream->copy_d2h_async(r_u[r].data(), m.rr.view(), rb);
            }
            if (s.ok()) s = e.stream->synchronize();
            st[r] = s;
        });
        for (int r = 0; r < 2 && ok; ++r) {
            if (!st[r].ok() || !f.ep[r].comm->healthy()) {
                std::fprintf(stderr, "[PROP FAIL] G11 preload/align idx=%u rank %d: %s\n", idx, r,
                             st[r].ok() ? f.ep[r].comm->last_error().c_str() : st[r].message.c_str());
                ok = false;
                break;
            }
            std::vector<uint16_t> y_expect(n);
            if (t.y_discard) {
                std::memcpy(y_expect.data(), t.y[r].data(), nb);
            } else {
                y_expect = y_u[r];
            }
            const std::vector<uint16_t> x_poison(n, static_cast<uint16_t>(kMxXPoison | (kMxXPoison << 8)));
            if (y_f[r] != y_expect || h_f[r] != h_u[r] || x_f[r] != (t.next ? x_u[r] : x_poison)) {
                std::fprintf(stderr,
                             "[PROP FAIL] G11 preload/align idx=%u rank %d (rows=%u d=%u off_y=%llu): BF16 mismatch\n",
                             idx, r, rows, d, static_cast<unsigned long long>(off_y));
                ok = false;
                break;
            }
            if (ran_mx[r]) {
                const uint32_t eff_rz = rz == 0u ? rp : rz;
                mx_repoison_rows(&q_u[r], &s_u[r], &r_u[r], terms, d, q_row, s_term, s_kt, eff_rz, rp);
                if (q_f[r] != q_u[r] || s_f[r] != s_u[r] || r_f[r] != r_u[r]) {
                    std::fprintf(stderr,
                                 "[PROP FAIL] G11 preload/align idx=%u rank %d (rows=%u d=%u off_y=%llu T=%u): MXF4 "
                                 "mismatch\n",
                                 idx, r, rows, d, static_cast<unsigned long long>(off_y), terms);
                    ok = false;
                    break;
                }
                if (r == 0) ++mx_checked;
            }
        }
        if (ok && (h_f[0] != h_f[1] || (t.next && x_f[0] != x_f[1]))) {
            std::fprintf(stderr, "[PROP FAIL] G11 preload/align idx=%u: outputs differ across ranks\n", idx);
            ok = false;
        }
        ++checked;
    }
    on_both([&](int r) { (void)f.ep[r].comm->barrier(); });
    if (ok) {
        std::printf("[prop] PASS G11 preloaded combine + __ldg / prefetched next_w (aligned & misaligned, %u cases, %u "
                    "MXF4)\n",
                    checked, mx_checked);
    }
    return ok;
}

// Sticky-fault / abort safety: when fault_flag is set before launch, the preloaded combine
// (st_roce_combine_res_norm_multi_exact & st_roce_combine_res_norm_mxf4_multi_exact<1/2>) reads p.src purely and leaves
// dst, h, x_out, and MXF4 (q, s, row_scale) 100% untouched, for both aligned and misaligned pointers.
bool prop_res_norm_fault_untouched(CudaDevice& dev, uint64_t seed) {
    (void)seed;
    int major = 0;
    (void)cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0);
    const bool has_mxf4 = major >= 12;

    std::unique_ptr<CudaStream> stream;
    if (!CudaStream::create(dev, &stream).ok()) {
        std::fprintf(stderr, "[PROP FAIL] G11 fault test: CudaStream::create failed\n");
        return false;
    }
    constexpr uint32_t kRows    = 32;
    constexpr uint32_t kDim     = 6656;
    constexpr uint32_t kPad     = 128;
    constexpr uint64_t kSlot    = 512 * kKiB;
    constexpr uint64_t kRowB    = uint64_t(kRows) * kDim * 2;
    constexpr uint64_t kWb      = uint64_t(kDim) * 2;
    constexpr uint64_t kBlockB  = roce::kRoceCtrlBytes + 2 * roce::kRoceSlots * kSlot;
    void*              host_blk = nullptr;
    void*              dev_blk  = nullptr;
    if (cudaHostAlloc(&host_blk, static_cast<size_t>(kBlockB), cudaHostAllocMapped | cudaHostAllocPortable) !=
            cudaSuccess ||
        cudaHostGetDevicePointer(&dev_blk, host_blk, 0) != cudaSuccess) {
        if (host_blk != nullptr) (void)cudaFreeHost(host_blk);
        std::fprintf(stderr, "[PROP FAIL] G11 fault test: cudaHostAlloc mapped failed\n");
        return false;
    }
    std::memset(host_blk, 0, static_cast<size_t>(kBlockB));
    auto* ctrl      = new (host_blk) roce::DoorbellCtrl();
    auto* ctrl_dev  = static_cast<roce::DoorbellCtrl*>(dev_blk);
    auto* send_dev  = static_cast<uint8_t*>(dev_blk) + roce::kRoceCtrlBytes;
    auto* recv_dev  = send_dev + roce::kRoceSlots * kSlot;

    CudaBuffer ticket_buf, y_src_buf, y_dst_buf, h_buf, x_buf, w_buf, q_buf, s_buf, r_buf;
    Status     st = dev.alloc_device(128, 128, &ticket_buf);
    if (st.ok()) st = dev.alloc_device(kRowB + 64, 256, &y_src_buf);
    if (st.ok()) st = dev.alloc_device(kRowB + 64, 256, &y_dst_buf);
    if (st.ok()) st = dev.alloc_device(kRowB + 64, 256, &h_buf);
    if (st.ok()) st = dev.alloc_device(kRowB + 64, 256, &x_buf);
    if (st.ok()) st = dev.alloc_device(2 * kWb + 64, 256, &w_buf);
    if (st.ok()) st = dev.alloc_device(kMxQBytes, 256, &q_buf);
    if (st.ok()) st = dev.alloc_device(kMxSBytes, 256, &s_buf);
    if (st.ok()) st = dev.alloc_device(kMxRBytes, 256, &r_buf);
    if (!st.ok()) {
        (void)cudaFreeHost(host_blk);
        std::fprintf(stderr, "[PROP FAIL] G11 fault test alloc: %s\n", st.message.c_str());
        return false;
    }

    bool ok = true;
    for (const uint64_t off : {uint64_t{0}, uint64_t{2}}) {  // aligned (vec_pre=true) and misaligned (vec_pre=false)
        for (uint32_t T = 0; T <= (has_mxf4 ? 2u : 0u) && ok; ++T) {
            for (const uint32_t rz : {uint32_t{64}, uint32_t{128}}) {
                if (T == 0u && rz != 64u) continue;
                const uint64_t q_row  = T != 0u ? uint64_t(T) * kDim / 2u : 0u;
                const uint64_t s_term = uint64_t(kPad) * 4u;
                const uint64_t s_kt   = uint64_t(T) * s_term;
                const uint64_t qb     = T != 0u ? uint64_t(kPad) * q_row : 0u;
                const uint64_t sb     = T != 0u ? uint64_t(kDim / 64u) * s_kt : 0u;
                const uint64_t rb     = T != 0u ? uint64_t(kPad) * 4u : 0u;

                // Sticky fault ALREADY set before launch; dev_seq / ack_seq valid so ONLY fault_flag aborts.
                *ctrl            = roce::DoorbellCtrl{};
                ctrl->dev_seq    = 1;
                ctrl->ack_seq    = 1;
                ctrl->fault_flag = 1;
                ctrl->fault_code = roce::kRoceFaultAborted;
                ctrl->fault_seq  = 1;

                Status s = stream->memset_async(ticket_buf.view(), 0, 128);
                if (s.ok()) s = stream->memset_async(y_src_buf.view(), 0x11, kRowB + 64);
                if (s.ok()) s = stream->memset_async(y_dst_buf.view(), 0xB1, kRowB + 64);
                if (s.ok()) s = stream->memset_async(h_buf.view(), 0xB2, kRowB + 64);
                if (s.ok()) s = stream->memset_async(x_buf.view(), 0xB3, kRowB + 64);
                if (s.ok()) s = stream->memset_async(w_buf.view(), 0x22, 2 * kWb + 64);
                if (T != 0u) {
                    if (s.ok()) s = stream->memset_async(q_buf.view(), 0xB4, qb);
                    if (s.ok()) s = stream->memset_async(s_buf.view(), 0xB5, sb);
                    if (s.ok()) s = stream->memset_async(r_buf.view(), 0xB6, rb);
                }
                if (s.ok()) {
                    roce::RoceKernelParams p{};
                    p.src                 = y_src_buf.view(off, kRowB).dev_ptr<const void>();
                    p.dst                 = y_dst_buf.view(off, kRowB).dev_ptr<void>();
                    p.count               = uint64_t(kRows) * kDim;
                    p.stage_send          = send_dev;
                    p.stage_recv          = recv_dev;
                    p.ctrl                = ctrl_dev;
                    p.ticket              = ticket_buf.view().dev_ptr<uint32_t>();
                    p.slot_bytes          = kSlot;
                    p.timeout_ns          = 1000000000ULL;
                    p.op                  = roce::kRoceOpResNormBF16;
                    p.rank                = 0;
                    p.fast                = 1u;
                    p.bf16_stage_max_ctas = 8u;

                    roce::RoceResNormParams rn{};
                    rn.post_w        = w_buf.view(0, kWb).dev_ptr<const uint16_t>();
                    rn.h             = h_buf.view(off, kRowB).dev_ptr<uint16_t>();
                    rn.next_w        = w_buf.view(kWb, kWb).dev_ptr<const uint16_t>();
                    rn.x_out         = x_buf.view(off, kRowB).dev_ptr<uint16_t>();
                    rn.rows          = kRows;
                    rn.d_model       = kDim;
                    rn.post_eps      = 1e-6f;
                    rn.next_eps      = 1e-6f;
                    rn.post_centered = 1u;
                    rn.next_centered = 1u;
                    rn.y_discard     = 0u;

                    roce::RoceResNormMxf4Params mx{};
                    if (T != 0u) {
                        mx.q           = q_buf.view().dev_ptr<uint8_t>();
                        mx.s           = s_buf.view().dev_ptr<uint32_t>();
                        mx.row_scale   = r_buf.view().dev_ptr<float>();
                        mx.q_row       = q_row;
                        mx.s_term      = s_term / 4u;
                        mx.s_kt        = s_kt / 4u;
                        mx.rows_padded = kPad;
                        mx.terms       = T;
                        mx.rows_zero   = rz;
                    }
                    s = roce::launch_roce_collective(p, stream->raw_stream(), &rn, T != 0u ? &mx : nullptr);
                }
                std::vector<uint8_t> d_y(kRowB), d_h(kRowB), d_x(kRowB), d_q(qb), d_s(sb), d_r(rb);
                uint32_t             ticket_after = 0xDEADu;
                if (s.ok()) s = stream->copy_d2h_async(d_y.data(), y_dst_buf.view(off, kRowB), kRowB);
                if (s.ok()) s = stream->copy_d2h_async(d_h.data(), h_buf.view(off, kRowB), kRowB);
                if (s.ok()) s = stream->copy_d2h_async(d_x.data(), x_buf.view(off, kRowB), kRowB);
                if (s.ok()) s = stream->copy_d2h_async(&ticket_after, ticket_buf.view(0, 4), 4);
                if (T != 0u) {
                    if (s.ok()) s = stream->copy_d2h_async(d_q.data(), q_buf.view(0, qb), qb);
                    if (s.ok()) s = stream->copy_d2h_async(d_s.data(), s_buf.view(0, sb), sb);
                    if (s.ok()) s = stream->copy_d2h_async(d_r.data(), r_buf.view(0, rb), rb);
                }
                if (s.ok()) s = stream->synchronize();
                auto all_byte = [](const std::vector<uint8_t>& v, uint8_t b) {
                    for (uint8_t x : v) {
                        if (x != b) return false;
                    }
                    return true;
                };
                if (!s.ok() || ctrl->req_seq != 0u || ticket_after != 0u || !all_byte(d_y, 0xB1) ||
                    !all_byte(d_h, 0xB2) || !all_byte(d_x, 0xB3) || (T != 0u && (!all_byte(d_q, 0xB4) ||
                                                                                  !all_byte(d_s, 0xB5) ||
                                                                                  !all_byte(d_r, 0xB6)))) {
                    std::fprintf(stderr,
                                 "[PROP FAIL] G11 fault untouched (off=%llu T=%u rz=%u): st=%s req_seq=%llu ticket=%u\n",
                                 static_cast<unsigned long long>(off), T, rz, s.ok() ? "OK" : s.message.c_str(),
                                 static_cast<unsigned long long>(ctrl->req_seq), ticket_after);
                    ok = false;
                }
            }
        }
    }
    (void)cudaFreeHost(host_blk);
    if (ok) {
        std::printf("[prop] PASS G11 sticky-fault / abort safety (preloaded combine leaves dst/h/x_out%s 100%% "
                    "untouched)\n",
                    has_mxf4 ? "/MXF4" : "");
    }
    return ok;
}

} // namespace

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench-tp2") == 0) return run_bench(argc, argv, i);
    }
    const prop::Config cfg = prop::config_from_args(argc, argv, 60);
    prop::print_banner("prop_collective_roce", cfg);

    int               n_dev = 0;
    const cudaError_t pe    = cudaGetDeviceCount(&n_dev);
    if (pe != cudaSuccess || n_dev == 0) {
        std::printf("\nSKIP: no CUDA device (%s, %d devices)\n", pe != cudaSuccess ? cudaGetErrorString(pe) : "cudaSuccess",
                    n_dev);
        (void)cudaGetLastError();
        return 77;
    }
    std::unique_ptr<CudaDevice> dev;
    const Status                st = CudaDevice::create(&dev, 0);
    if (!st.ok() || dev == nullptr) {
        std::printf("\nSKIP: CudaDevice::create failed (%s)\n", st.message.c_str());
        (void)cudaGetLastError();
        return 77;
    }
    // Regression: load the test-local replica kernel EAGERLY, before any doorbell kernel exists. Under
    // CUDA_MODULE_LOADING=LAZY its first launch (inside prop_hc_write, while the peer rank's st_roce wait kernel spins
    // on the same GPU) loaded the module with a context synchronization that waited for the spinning peer, which in
    // turn waited for this rank's next ring -> the peer's wait timed out (sticky fault code 1), its combine was
    // skipped ("rank 0 and rank 1 differ") and the dead communicator failed the next property. Same rule as
    // roce::preload_roce_kernels() for the library kernels.
    {
        cudaFuncAttributes attr{};
        cudaError_t        le = cudaFuncGetAttributes(&attr, st_test_hc_write_ref);
        if (le != cudaSuccess) {
            std::fprintf(stderr, "preload st_test_hc_write_ref: %s\n", cudaGetErrorString(le));
            return 1;
        }
        le = cudaFuncGetAttributes(&attr, st_test_res_norm_ref);  // Wave D lane D1 replica: same lazy-load rule
        if (le != cudaSuccess) {
            std::fprintf(stderr, "preload st_test_res_norm_ref: %s\n", cudaGetErrorString(le));
            return 1;
        }
        le = cudaFuncGetAttributes(&attr, st_test_mxf4_quant_ref<1u>);  // Wave G2a replicas: same lazy-load rule
        if (le == cudaSuccess) le = cudaFuncGetAttributes(&attr, st_test_mxf4_quant_ref<2u>);
        if (le != cudaSuccess) {
            std::fprintf(stderr, "preload st_test_mxf4_quant_ref: %s\n", cudaGetErrorString(le));
            return 1;
        }
    }
    // STACK:0 LOCAL:0 audit of EVERY st_roce kernel — BF16 / F32 / gather / hc_write / res_norm / stage / wait, no
    // exemptions (incl. the Wave D res_norm pair with its 16 KB static s_row). Offending kernels are named on stderr
    // by roce_kernel_attrs_for_test ("[roce audit] <kernel>: localSizeBytes N").
    {
        uint64_t     max_local = 0, max_smem = 0;
        const Status as        = roce::roce_kernel_attrs_for_test(&max_local, &max_smem);
        if (!as.ok() || max_local != 0 || max_smem > 48 * kKiB) {
            std::fprintf(stderr,
                         "[PROP FAIL] st_roce kernel attributes: %s localSizeBytes max %llu (must be 0; offenders listed "
                         "as [roce audit] above), static smem max %llu\n",
                         as.ok() ? "" : as.message.c_str(), static_cast<unsigned long long>(max_local),
                         static_cast<unsigned long long>(max_smem));
            return 1;
        }
        std::printf("[prop] PASS st_roce kernel attributes (localSizeBytes 0, static smem max %llu B)\n",
                    static_cast<unsigned long long>(max_smem));
    }

    bool ok = true;
    {
        // Wave G2b: hardware E4M3 cvt == host encoder (byte order pinned), before any fabric / doorbell kernel exists.
        int major = 0, minor = 0;
        (void)cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0);
        (void)cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0);
        if (major > 8 || (major == 8 && minor >= 9)) {
            ok = prop_fp8_cvt(cfg.seed) && ok;
            ok = prop_fp8_decode(cfg.seed) && ok;  // Wave G5c hardware decode + packed BF16 rounding
        } else {
            std::printf("[prop] SKIP e4m3x2 cvt: CC %d.%d < 8.9\n", major, minor);
        }
    }
    {
        // Default geometry: 16 MiB staging (4 x 4 MiB slots); 1M f32 elements (4 MiB, > 64 KiB: multi-CTA pipeline)
        // fit one chunk.
        Fabric big;
        if (!make_fabric(*dev, 41001, roce::kRoceDefaultStaging, 8 * kMiB + 4096, &big)) return 1;
        const std::vector<uint64_t> counts = {0, 1, 7, 127, 2048, 4096, 8193, 16384, 16385, 65536, 1048576};
        ok = prop_fixed_shapes(big, cfg.seed, "fixed shapes x ops x in/out-of-place (16 MiB staging)", counts) && ok;
        ok = prop_parity(big, cfg, "parity: rank0 == rank1 == FP32 reference (16 MiB staging)", counts, 200000) && ok;
        ok = prop_hc_regressions(big, cfg.seed, "16 MiB staging") && ok;
        ok = prop_hc_write(big, cfg, "fused hc_write == all_reduce_bf16 + qw4_hc_write (16 MiB staging)") && ok;
        ok = prop_res_norm_sweep(big, cfg.seed ^ 0xD1D1ULL,
                                 "fused res_norm == all_reduce_bf16 + mg_rmsnorm_res_add (16 MiB staging, R <= 32, "
                                 "single-CTA + per-row pipeline, 16 flag combos)") &&
             ok;
        ok = prop_res_norm(big, cfg, "fused res_norm random shapes / values (16 MiB staging)") && ok;
        ok = prop_res_norm_mxf4(*dev, big, cfg,
                                "fused res_norm + MXF4 == res_norm + stand-alone quantizer (16 MiB staging, T 1 / 2, "
                                "single launch + rows_padded pipeline)") &&
             ok;
        ok = prop_res_norm_fp8(*dev, big, cfg,
                               "fused res_norm over the FP8 E4M3 group-128 wire == host FP8 replica + BF16 fused "
                               "res_norm (16 MiB staging, R <= 64, T 0 / 1 / 2)") &&
             ok;
        ok = prop_res_norm_preload_align(*dev, big, cfg) && ok;
        ok = prop_broadcast(big, cfg) && ok;
        ok = prop_slice_overlap(big, cfg) && ok;
    }
    ok = prop_bf16_stage_cap_invariance(*dev, cfg) && ok;
    ok = prop_res_norm_fault_untouched(*dev, cfg.seed) && ok;
    {
        // Small geometry: 64 KiB staging (4 x 16 KiB slots) -> many chunks per call: <= 64 KiB payloads loop inside
        // the single-CTA kernel, larger ones run the multi-CTA pipeline (up to 64 chunks, 16 laps of the slot ring).
        // Wave G7a: rank 0 WITH the device FP8 local-row mirror, rank 1 WITHOUT (stage_send read path), so every FP8
        // trial below also proves the two combine read paths bitwise equal (outputs are compared across ranks).
        Fabric small;
        if (!make_fabric(*dev, 41002, 64 * kKiB, 2 * kMiB, &small, 1u)) return 1;
        const uint64_t              slot      = small.ep[0].comm->slot_bytes();
        const uint64_t              f32_chunk = slot / 4, bf_chunk = slot / 2;
        const std::vector<uint64_t> counts = {f32_chunk - 1,     f32_chunk,      f32_chunk + 1, 2 * f32_chunk + 1,
                                              bf_chunk - 1,      bf_chunk,       bf_chunk + 1,  65536,
                                              131072,            3 * bf_chunk + 7, 9 * bf_chunk + 3,
                                              17 * f32_chunk + 5};
        prop::Config small_cfg = cfg;
        small_cfg.seed ^= 0x5A5A5A5A5A5AULL;
        ok = prop_fixed_shapes(small, small_cfg.seed, "fixed multi-chunk shapes (64 KiB staging)", counts) && ok;
        ok = prop_parity(small, small_cfg, "parity multi-chunk (64 KiB staging, 256 KiB collectives)", counts, 140000) &&
             ok;
        ok = prop_hc_regressions(small, small_cfg.seed, "64 KiB staging") && ok;
        ok = prop_hc_write(small, small_cfg, "fused hc_write multi-chunk (64 KiB staging, rows split across chunks)") &&
             ok;
        ok = prop_graph(small, cfg) && ok;
        ok = prop_rollback(small, small_cfg.seed ^ 0xB0B0ULL, counts) && ok;
        ok = prop_res_norm_sweep(small, small_cfg.seed ^ 0xD1D1ULL,
                                 "fused res_norm fixed shapes fitting one 16 KiB slot (64 KiB staging)") &&
             ok;
        ok = prop_res_norm(small, small_cfg, "fused res_norm random shapes (64 KiB staging, rows clipped to 1 slot)") &&
             ok;
        ok = prop_res_norm_unsupported(small, small_cfg.seed ^ 0xD1ULL) && ok;
        ok = prop_res_norm_mxf4(*dev, small, small_cfg,
                                "fused res_norm + MXF4 (64 KiB staging, single launch only, rows clipped to 1 slot)") &&
             ok;
        ok = prop_res_norm_fp8(*dev, small, small_cfg,
                               "fused res_norm FP8 wire (64 KiB staging, rows clipped to one BF16 slot)") &&
             ok;
        for (int r = 0; r < 2; ++r) {
            if (!small.ep[r].comm->healthy()) {
                std::fprintf(stderr, "[PROP FAIL] rank %d unhealthy after suite: %s\n", r,
                             small.ep[r].comm->last_error().c_str());
                ok = false;
            }
        }
    }
    std::printf("\n%s\n", ok ? "ALL PROPERTIES PASS" : "PROPERTY FAILURES");
    return ok ? 0 : 1;
}
