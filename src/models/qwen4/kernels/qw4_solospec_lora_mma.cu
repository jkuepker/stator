// src/models/qwen4/kernels/qw4_solospec_lora_mma.cu — Qwen4 SoloSpec runtime LoRA update kernels (sm_121a).
//
// Compiled with `--use_fast_math` (*_mma.cu filename rule; draft pass only — verify pass NEVER runs LoRA).
// Computes y[row_start + r, n] += scale * sum_k B[n, k] * (sum_j A[k, j] * x[row_start + r, j]) for r in [0, row_count).
// Supporting an explicit [row_start, row_start + row_count) slice makes the exact same kernel serve both Two-Pass
// (row_start = 0, row_count = B) and One-Pass packed V+D (row_start = N_verify, row_count = B_draft) without changes.

#include "qw4_common.cuh"
#include "qw4_solospec_kernels.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>

namespace stator::qwen4::detail {

struct Qw4sLoraAParams {
    uint32_t row_start;
    uint32_t row_count;
    uint32_t k_in;
    uint32_t rank;
};

struct Qw4sLoraBParams {
    uint32_t row_start;
    uint32_t row_count;
    uint32_t rank;
    uint32_t n_out;
    float    scale;
};

// Stage 1: tmp[r, rk] = dot(A[rk, 0..k_in-1], x[row_start + r, 0..k_in-1])  (F32).
// Batched-row tiling (up to 8 rows per block): reads A[rk, :] ONCE from DRAM per 8-row tile instead of
// row_count times (8x DRAM bandwidth reduction on GB10 for B=8..16).
// Grid: (ceil_div(rank, 4), ceil_div(row_count, 8)), Block: 128 (4 warps, 1 rank row per warp).
__launch_bounds__(128, 4)
__global__ void qw4_solospec_lora_a_mma(const uint16_t* __restrict__ x, const uint16_t* __restrict__ a,
                                        float* __restrict__ tmp, Qw4sLoraAParams p) {
    constexpr uint32_t kTileR = 8u;
    const uint32_t     warp   = threadIdx.x >> 5;
    const uint32_t     lane   = threadIdx.x & 31u;
    const uint32_t     rk     = blockIdx.x * 4u + warp;
    const uint32_t     r0     = blockIdx.y * kTileR;
    if (r0 >= p.row_count || rk >= p.rank) return;
    const uint32_t nr = qw4_minu(kTileR, p.row_count - r0);

    const uint16_t* ar = a + uint64_t(rk) * p.k_in;
    float           acc[kTileR];
#pragma unroll
    for (uint32_t r = 0u; r < kTileR; ++r) acc[r] = 0.0f;

    const uint32_t vec_end = (p.k_in & ~7u);
    const bool     aligned = ((p.k_in & 7u) == 0u) && ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) &&
                             ((reinterpret_cast<uintptr_t>(ar) & 15u) == 0u);
    if (aligned) {
        const auto*    av = reinterpret_cast<const uint4*>(ar);
        const auto*    xv = reinterpret_cast<const uint4*>(x + uint64_t(p.row_start + r0) * p.k_in);
        const uint32_t nv = vec_end >> 3;
        for (uint32_t i = lane; i < nv; i += 32u) {
            float af[8];
            qw4_unpack8(__ldg(&av[i]), af);
#pragma unroll
            for (uint32_t r = 0u; r < kTileR; ++r) {
                if (r < nr) {
                    float xf[8];
                    qw4_unpack8(__ldg(&xv[uint64_t(r) * nv + i]), xf);
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        acc[r] = fmaf(xf[j], af[j], acc[r]);
                    }
                }
            }
        }
    } else {
        for (uint32_t k = lane; k < p.k_in; k += 32u) {
            const float af = qw4_bf2f(ar[k]);
#pragma unroll
            for (uint32_t r = 0u; r < kTileR; ++r) { // constant indices only: acc[] stays in registers (no stack)
                if (r < nr) {
                    const uint16_t* xr = x + uint64_t(p.row_start + r0 + r) * p.k_in;
                    acc[r]             = fmaf(qw4_bf2f(xr[k]), af, acc[r]);
                }
            }
        }
    }

#pragma unroll
    for (uint32_t r = 0u; r < kTileR; ++r) {
        if (r < nr) {
            const float s = qw4_warp_sum(acc[r]);
            if (lane == 0u) {
                tmp[uint64_t(r0 + r) * p.rank + rk] = s;
            }
        }
    }
}

// Stage 2: y[row_start + r, n] = bf16(bf2f(y[row_start + r, n]) + scale * dot(B[n, 0..rank-1], tmp[r, 0..rank-1])).
// Batched-row tiling (up to 16 rows per block): reads B[n, :] ONCE from DRAM for all rows <= 16 (16x DRAM
// bandwidth reduction on GB10: 7.3 GB -> 456 MiB per draft pass at B=16, r=256!).
// Grid: (ceil_div(n_out, 4), ceil_div(row_count, 16)), Block: 128 (4 warps, 1 output row per warp).
__launch_bounds__(128, 4)
__global__ void qw4_solospec_lora_b_add_mma(const float* __restrict__ tmp, const uint16_t* __restrict__ b,
                                            uint16_t* __restrict__ y, Qw4sLoraBParams p) {
    constexpr uint32_t kTileR = 16u;
    const uint32_t     warp   = threadIdx.x >> 5;
    const uint32_t     lane   = threadIdx.x & 31u;
    const uint32_t     n      = blockIdx.x * 4u + warp;
    const uint32_t     r0     = blockIdx.y * kTileR;
    if (r0 >= p.row_count || n >= p.n_out) return;
    const uint32_t nr = qw4_minu(kTileR, p.row_count - r0);

    const uint16_t* br = b + uint64_t(n) * p.rank;
    const float*    t0 = tmp + uint64_t(r0) * p.rank;

    float acc[kTileR];
#pragma unroll
    for (uint32_t r = 0u; r < kTileR; ++r) acc[r] = 0.0f;

    const bool aligned8 = ((p.rank & 7u) == 0u) && ((reinterpret_cast<uintptr_t>(br) & 15u) == 0u);
    if (aligned8) {
        const auto*    bv = reinterpret_cast<const uint4*>(br);
        const uint32_t nv = p.rank >> 3;
        for (uint32_t i = lane; i < nv; i += 32u) {
            float bf[8];
            qw4_unpack8(__ldg(&bv[i]), bf);
            const uint32_t rk0 = i << 3;
#pragma unroll
            for (uint32_t r = 0u; r < kTileR; ++r) { // constant indices only: acc[] stays in registers (no stack)
                if (r < nr) {
                    const float* tr = t0 + uint64_t(r) * p.rank + rk0;
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        acc[r] = fmaf(tr[j], bf[j], acc[r]);
                    }
                }
            }
        }
    } else {
        for (uint32_t rk = lane; rk < p.rank; rk += 32u) {
            const float bf = qw4_bf2f(br[rk]);
#pragma unroll
            for (uint32_t r = 0u; r < kTileR; ++r) {
                if (r < nr) {
                    acc[r] = fmaf(t0[uint64_t(r) * p.rank + rk], bf, acc[r]);
                }
            }
        }
    }

#pragma unroll
    for (uint32_t r = 0u; r < kTileR; ++r) {
        if (r < nr) { // warp-uniform
            const float s = qw4_warp_sum(acc[r]);
            if (lane == 0u) {
                uint16_t*   outp = y + uint64_t(p.row_start + r0 + r) * p.n_out + n;
                const float cur  = qw4_bf2f(*outp);
                *outp            = qw4_f2bf(fmaf(p.scale, s, cur));
            }
        }
    }
}

} // namespace stator::qwen4::detail

namespace stator::qwen4 {

namespace {
Status lora_bad(const char* msg) { return Status::Err(ErrorCode::InvalidArgument, msg); }
Status lora_cuda(cudaError_t e, const char* what) {
    return Status::Err(ErrorCode::BackendError, std::string(what) + ": " + cudaGetErrorString(e));
}
cudaStream_t lora_raw(CudaStream& s) noexcept { return static_cast<cudaStream_t>(s.raw_stream()); }
} // namespace

Status dispatch_solospec_lora_add(CudaStream& s, const SoloSpecLoraAddArgs& a) {
    if (a.row_count == 0u || a.rank == 0u || a.k_in == 0u || a.n_out == 0u) return Status::Ok();
    if (!a.x.valid() || !a.a.valid() || !a.b.valid() || !a.tmp.valid() || !a.y.valid()) {
        return lora_bad("solospec_lora_add: invalid buffer view");
    }
    const uint64_t need_x   = uint64_t(a.row_start + a.row_count) * a.k_in * 2ull;
    const uint64_t need_a   = uint64_t(a.rank) * a.k_in * 2ull;
    const uint64_t need_b   = uint64_t(a.n_out) * a.rank * 2ull;
    const uint64_t need_tmp = uint64_t(a.row_count) * a.rank * 4ull;
    const uint64_t need_y   = uint64_t(a.row_start + a.row_count) * a.n_out * 2ull;
    if (a.x.size < need_x || a.a.size < need_a || a.b.size < need_b || a.tmp.size < need_tmp || a.y.size < need_y) {
        return lora_bad("solospec_lora_add: buffer view too small");
    }

    const detail::Qw4sLoraAParams pa{a.row_start, a.row_count, a.k_in, a.rank};
    const dim3                    ga(detail::qw4_ceil_div(a.rank, 4u), detail::qw4_ceil_div(a.row_count, 8u), 1u);
    detail::qw4_solospec_lora_a_mma<<<ga, 128u, 0, lora_raw(s)>>>(
        reinterpret_cast<const uint16_t*>(a.x.dev_addr), reinterpret_cast<const uint16_t*>(a.a.dev_addr),
        reinterpret_cast<float*>(a.tmp.dev_addr), pa);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return lora_cuda(e, "qw4_solospec_lora_a_mma");

    const detail::Qw4sLoraBParams pb{a.row_start, a.row_count, a.rank, a.n_out, a.scale};
    const dim3                    gb(detail::qw4_ceil_div(a.n_out, 4u), detail::qw4_ceil_div(a.row_count, 16u), 1u);
    detail::qw4_solospec_lora_b_add_mma<<<gb, 128u, 0, lora_raw(s)>>>(
        reinterpret_cast<const float*>(a.tmp.dev_addr), reinterpret_cast<const uint16_t*>(a.b.dev_addr),
        reinterpret_cast<uint16_t*>(a.y.dev_addr), pb);
    e = cudaGetLastError();
    return (e == cudaSuccess) ? Status::Ok() : lora_cuda(e, "qw4_solospec_lora_b_add_mma");
}

} // namespace stator::qwen4
