// src/models/qwen4/kernels/qw4_nvfp4_exact.cu — Qwen4 v0.3.0 NVFP4_G16 GEMV + routed experts (decode & verify,
// R = 1..8), IEEE-strict (sm_121a; `--ftz=false --prec-div=true --prec-sqrt=true`, never fast-math intrinsics).
//
// Weights (qw4_nvfp4_dispatch.hpp): packed E2M1 [N, K/2] (low nibble = even k), E4M3 block-16 scales [N, K/16],
// per-expert F32 tensor scale s_t:
//   W[n, k] = s_t * (e4m3(sb[n, k/16]) * e2m1(q[n, k]))
// e4m3 * e2m1 has <= 6 significant bits and |.| in [2^-10, 2688] (never subnormal): the product `w` is EXACT in FP32,
// so the only roundings are the FP32 accumulation and one final multiply by s_t:
//   y = s_t * sum_k w[n, k] * x[k]           (FP32 fmaf chain per lane, fixed xor tree, then __fmul_rn by s_t)
//
// Lane assignment (K % 64 == 0): K step kb covers columns [64 kb, 64 kb + 64); lane l owns columns 64 kb + 2 l and
// 64 kb + 2 l + 1 = the two nibbles of packed byte 32 kb + l, block scale byte 4 kb + l / 8 (8 lanes per 16-group),
// activations = one uint32 (2 BF16) per row. Per lane: acc = fmaf(w0, x0, acc); acc = fmaf(w1, x1, acc) for every kb
// in ascending order; then qw4_warp_sum. The sequence depends only on (lane, K), never on R / mask / other rows, so
// every row is bit-identical to a 1-row call (rows-exact).
//
// Experts (same rounding points as qw4_fp8b128_moe_exact.cu, contract §7):
//   g = rA(s_g * Wg . x), u = rA(s_u * Wu . x), h = rA(rA(silu(g)) * u), y_e = rA(rA(s_d * Wd . h) * w_k).

#include "qw4_nvfp4_dispatch.hpp"

#include "qw4_common.cuh"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>

namespace stator::qwen4::detail {

using Qw4NvxPtrs   = ::stator::qwen4::nvfp4::detail::Nvfp4ExpertPtrs;
using Qw4NvxGemvP  = ::stator::qwen4::nvfp4::detail::Qw4Nvfp4GemvParams;
using Qw4NvxExpert = ::stator::qwen4::nvfp4::detail::Qw4Nvfp4ExpertParams;

// E2M1 code (0..15) -> exact FP32: magnitude {0, 0.5, 1, 1.5, 2, 3, 4, 6}, bit 3 = sign; code 8 ("-0") -> +0.
__constant__ float kQw4E2m1Lut[16] = {
    0.f,  0.5f,  1.f,  1.5f,  2.f,  3.f,  4.f,  6.f,
    0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f,
};

// m >= 2: value = (1 + (m & 1) / 2) * 2^((m >> 1) - 1), built from bits (no table, no local memory).
__device__ __forceinline__ float qw4n_e2m1_to_f32(uint32_t c) {
    const uint32_t m    = c & 7u;
    const uint32_t mag  = (m < 2u) ? (m == 1u ? 0x3F000000u : 0u) : (((126u + (m >> 1)) << 23) | ((m & 1u) << 22));
    const uint32_t sign = (m != 0u) ? ((c & 8u) << 28) : 0u;
    return __uint_as_float(mag | sign);
}

__device__ __forceinline__ bool qw4n_can_vec(const uint8_t* wrow, uint32_t K) {
    return ((K & 255u) == 0u) && ((reinterpret_cast<uintptr_t>(wrow) & 3u) == 0u);
}

// Fast coalesced path when K % 256 == 0 and wrow is 4B aligned (row-independent, preserving G0 R=1..8 parity
// across arbitrary even x_stride): each step kb covers 256 columns (32 lanes x 8 cols): 1 uint32_t packed E2M1
// (128 B/warp), 1 E4M3 scale byte (lane >> 1), and 8 BF16 activations (uint4 __ldg when row is 16B aligned,
// 4x uint32_t __ldg when only 4B aligned). Fixed ascending kb + 0..7 + qw4_warp_sum.
__device__ __forceinline__ void qw4n_dot_rows_vec(const uint8_t* wrow, const uint8_t* sbrow, const uint16_t* x,
                                                  const uint64_t* xoff, uint32_t K, uint32_t mask, uint32_t lane,
                                                  float* acc) {
    const uint32_t  nkb = K >> 8;
    const uint32_t  gl  = lane >> 1;
    const uint32_t* w4  = reinterpret_cast<const uint32_t*>(wrow);
    uint32_t        x16_mask = 0u;
#pragma unroll
    for (uint32_t r = 0u; r < QW4_MAX_ROWS; ++r) {
        if (((mask >> r) & 1u) != 0u && ((reinterpret_cast<uintptr_t>(x + xoff[r]) & 15u) == 0u)) {
            x16_mask |= (1u << r);
        }
    }
    for (uint32_t kb = 0u; kb < nkb; ++kb) {
        const uint32_t wpack = __ldg(&w4[uint64_t(kb) * 32u + lane]);
        const float    sb    = qw4_e4m3_to_f32(__ldg(&sbrow[uint64_t(kb) * 16u + gl]));
        float wf[8];
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            wf[j] = __fmul_rn(kQw4E2m1Lut[(wpack >> (4u * j)) & 0xFu], sb); // exact
        }
#pragma unroll
        for (uint32_t r = 0u; r < QW4_MAX_ROWS; ++r) {
            if ((mask >> r) & 1u) { // warp-uniform
                const uint16_t* xr = x + xoff[r] + uint64_t(kb) * 256u;
                uint4           xq;
                if ((x16_mask >> r) & 1u) { // warp-uniform
                    xq = __ldg(reinterpret_cast<const uint4*>(xr) + lane);
                } else {
                    const uint32_t* x32 = reinterpret_cast<const uint32_t*>(xr) + uint64_t(lane) * 4u;
                    xq = make_uint4(__ldg(&x32[0]), __ldg(&x32[1]), __ldg(&x32[2]), __ldg(&x32[3]));
                }
                float xf[8];
                qw4_unpack8(xq, xf);
                float a = acc[r];
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    a = fmaf(wf[j], xf[j], a);
                }
                acc[r] = a;
            }
        }
    }
#pragma unroll
    for (uint32_t r = 0u; r < QW4_MAX_ROWS; ++r) {
        if ((mask >> r) & 1u) { // warp-uniform: all 32 lanes join the butterfly
            acc[r] = qw4_warp_sum(acc[r]);
        }
    }
}

// One warp: NVFP4 dot products of weight row `wrow` (K / 2 packed bytes, block scales `sbrow`) against up to 8 BF16
// rows (row r iff bit r of the warp-uniform `mask`; rows at x + xoff[r]). On return acc[r] (masked rows) holds the
// warp-reduced UNSCALED sum (identical in every lane). Alignment (validated by the dispatcher): x rows 4 B.
__device__ __forceinline__ void qw4n_dot_rows(const uint8_t* wrow, const uint8_t* sbrow, const uint16_t* x,
                                              const uint64_t* xoff, uint32_t K, uint32_t mask, uint32_t lane,
                                              float* acc) {
    const uint32_t nkb = K >> 6;
    const uint32_t gl  = lane >> 3;
#pragma unroll 2
    for (uint32_t kb = 0u; kb < nkb; ++kb) {
        const uint32_t b  = wrow[uint64_t(kb) * 32u + lane];
        const float    sb = qw4_e4m3_to_f32(sbrow[uint64_t(kb) * 4u + gl]);
        const float    w0 = __fmul_rn(qw4n_e2m1_to_f32(b & 0xFu), sb); // exact
        const float    w1 = __fmul_rn(qw4n_e2m1_to_f32(b >> 4), sb);   // exact
#pragma unroll
        for (uint32_t r = 0u; r < QW4_MAX_ROWS; ++r) {
            if ((mask >> r) & 1u) { // warp-uniform
                const uint32_t xq = *reinterpret_cast<const uint32_t*>(x + xoff[r] + uint64_t(kb) * 64u + lane * 2u);
                acc[r] = fmaf(w0, __uint_as_float(xq << 16), acc[r]);
                acc[r] = fmaf(w1, __uint_as_float(xq & 0xFFFF0000u), acc[r]);
            }
        }
    }
#pragma unroll
    for (uint32_t r = 0u; r < QW4_MAX_ROWS; ++r) {
        if ((mask >> r) & 1u) { // warp-uniform: all 32 lanes join the butterfly
            acc[r] = qw4_warp_sum(acc[r]);
        }
    }
}

// Rows of the step that selected expert `e` (bit r) and their slot index (== qw4_fp8b128_moe_exact.cu).
__device__ __forceinline__ uint32_t qw4n_rows_for_expert(const int32_t* ids, uint32_t R, uint32_t K, int32_t e,
                                                         uint32_t* slot) {
    uint32_t mask = 0u;
#pragma unroll
    for (uint32_t r = 0u; r < QW4_MAX_ROWS; ++r) {
        slot[r] = 0u;
        if (r < R) {
            for (uint32_t s = 0u; s < K; ++s) {
                if (ids[r * K + s] == e) {
                    mask |= 1u << r;
                    slot[r] = s;
                }
            }
        }
    }
    return mask;
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_nvfp4_gemv: y[r, n] = rA(s_t * W[n, :] . x[r, :]) (or FP32), optional fused HcWrite.
// Grid: ceil(N / 4) x 128 threads (4 warps/block, one warp per output feature), rows <= 8 per launch.
// ---------------------------------------------------------------------------------------------------------------
__global__ void qw4_nvfp4_gemv(const uint16_t* x, const uint8_t* w, const uint8_t* sbk, const float* st, void* y, uint16_t* hc_x, const uint16_t* hc_inj, Qw4NvxGemvP p) {
    const uint32_t sg   = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n    = blockIdx.x * 4u + sg;
    if (n >= p.n) {
        return; // warp-uniform
    }
    const uint32_t R = qw4_minu(p.rows, QW4_MAX_ROWS);
    uint64_t xoff[QW4_MAX_ROWS];
    float    acc[QW4_MAX_ROWS];
#pragma unroll
    for (uint32_t r = 0u; r < QW4_MAX_ROWS; ++r) {
        xoff[r] = uint64_t(r) * p.x_stride;
        acc[r]  = 0.0f;
    }
    const uint32_t mask  = (1u << R) - 1u;
    const uint8_t* wrow  = w + uint64_t(n) * (p.k >> 1);
    const uint8_t* sbrow = sbk + uint64_t(n) * (p.k >> 4);
    if (qw4n_can_vec(wrow, p.k)) {
        qw4n_dot_rows_vec(wrow, sbrow, x, xoff, p.k, mask, lane, acc);
    } else {
        qw4n_dot_rows(wrow, sbrow, x, xoff, p.k, mask, lane, acc);
    }
    const float ts = (p.has_tensor_ptr != 0u) ? st[0] : p.tensor_scale;
    if (lane == 0u) {
#pragma unroll 1
        for (uint32_t r = 0u; r < R; ++r) {
            const float v = __fmul_rn(acc[r], ts);
            if (p.out_f32 != 0u) {
                reinterpret_cast<float*>(y)[uint64_t(r) * p.y_stride + n] = v;
            } else {
                const uint16_t yb = qw4_f2bf(v);
                reinterpret_cast<uint16_t*>(y)[uint64_t(r) * p.y_stride + n] = yb;
                if (p.hc_fuse != 0u) {
                    const float yv = qw4_bf2f(yb);
                    for (uint32_t s = 0u; s < p.hc_count; ++s) {
                        const uint64_t xi  = uint64_t(r) * p.hc_row_stride + uint64_t(s) * p.n + n;
                        const float    inj = qw4_bf2f(hc_inj[uint64_t(r) * p.inj_stride + s]);
                        hc_x[xi] = qw4_hc_write_elem(hc_x[xi], yv, inj);
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_nvfp4_moe_gate_up: h[r, s, n] = rA(rA(silu(g)) * u) for every row r selecting union expert e.
// Grid: (ceil(I / 4), R * k) x 128 threads; blocks beyond union_count exit.
// ---------------------------------------------------------------------------------------------------------------
__global__ void qw4_nvfp4_moe_gate_up(const uint16_t* x, const int32_t* ids, const int32_t* union_ids, const uint32_t* union_count, Qw4NvxPtrs w, uint16_t* h, Qw4NvxExpert p) {
    if (blockIdx.y >= union_count[0]) {
        return; // block-uniform
    }
    const int32_t  e    = union_ids[blockIdx.y];
    const uint32_t sg   = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n    = blockIdx.x * 4u + sg;
    if (e < 0 || uint32_t(e) >= p.n_experts || n >= p.d_ff) {
        return; // warp-uniform
    }
    const uint32_t R = qw4_minu(p.rows, QW4_MAX_ROWS);
    const uint32_t K = qw4_minu(p.top_k, 16u);
    uint32_t       slot[QW4_MAX_ROWS];
    const uint32_t mask = qw4n_rows_for_expert(ids, R, K, e, slot);

    uint64_t xoff[QW4_MAX_ROWS];
    float    ag[QW4_MAX_ROWS];
    float    au[QW4_MAX_ROWS];
#pragma unroll
    for (uint32_t r = 0u; r < QW4_MAX_ROWS; ++r) {
        xoff[r] = uint64_t(r) * p.x_stride;
        ag[r]   = 0.0f;
        au[r]   = 0.0f;
    }
    const uint64_t row      = uint64_t(e) * p.d_ff + n;
    const uint8_t* wgate_r  = w.w_gate + row * (p.d_model >> 1);
    const uint8_t* sbgate_r = w.sb_gate + row * (p.d_model >> 4);
    const uint8_t* wup_r    = w.w_up + row * (p.d_model >> 1);
    const uint8_t* sbup_r   = w.sb_up + row * (p.d_model >> 4);
    if (qw4n_can_vec(wgate_r, p.d_model)) {
        qw4n_dot_rows_vec(wgate_r, sbgate_r, x, xoff, p.d_model, mask, lane, ag);
    } else {
        qw4n_dot_rows(wgate_r, sbgate_r, x, xoff, p.d_model, mask, lane, ag);
    }
    if (qw4n_can_vec(wup_r, p.d_model)) {
        qw4n_dot_rows_vec(wup_r, sbup_r, x, xoff, p.d_model, mask, lane, au);
    } else {
        qw4n_dot_rows(wup_r, sbup_r, x, xoff, p.d_model, mask, lane, au);
    }
    if (lane == 0u) {
        const float stg = w.st_gate[e];
        const float stu = w.st_up[e];
#pragma unroll
        for (uint32_t r = 0u; r < QW4_MAX_ROWS; ++r) {
            if (r < R && ((mask >> r) & 1u)) {
                const float g  = qw4_rA(__fmul_rn(ag[r], stg));
                const float u  = qw4_rA(__fmul_rn(au[r], stu));
                const float hv = __fmul_rn(qw4_rA(qw4_silu(g)), u);
                h[(uint64_t(r) * K + slot[r]) * p.d_ff + n] = qw4_f2bf(hv);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_nvfp4_moe_down: y[r, s, n] = rA(rA(s_d * Wd_e . h[r, s]) * w[r, s]) for every row r selecting e.
// Grid: (ceil(D / 4), R * k) x 128 threads.
// ---------------------------------------------------------------------------------------------------------------
__global__ void qw4_nvfp4_moe_down(const uint16_t* hsrc, const int32_t* ids, const uint16_t* wts, const int32_t* union_ids, const uint32_t* union_count, Qw4NvxPtrs w, uint16_t* y, Qw4NvxExpert p) {
    if (blockIdx.y >= union_count[0]) {
        return; // block-uniform
    }
    const int32_t  e    = union_ids[blockIdx.y];
    const uint32_t sg   = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n    = blockIdx.x * 4u + sg;
    if (e < 0 || uint32_t(e) >= p.n_experts || n >= p.d_model) {
        return; // warp-uniform
    }
    const uint32_t R = qw4_minu(p.rows, QW4_MAX_ROWS);
    const uint32_t K = qw4_minu(p.top_k, 16u);
    uint32_t       slot[QW4_MAX_ROWS];
    const uint32_t mask = qw4n_rows_for_expert(ids, R, K, e, slot);

    uint64_t xoff[QW4_MAX_ROWS];
    float    acc[QW4_MAX_ROWS];
#pragma unroll
    for (uint32_t r = 0u; r < QW4_MAX_ROWS; ++r) {
        xoff[r] = (uint64_t(r) * K + slot[r]) * p.d_ff;
        acc[r]  = 0.0f;
    }
    const uint64_t row      = uint64_t(e) * p.d_model + n;
    const uint8_t* wdown_r  = w.w_down + row * (p.d_ff >> 1);
    const uint8_t* sbdown_r = w.sb_down + row * (p.d_ff >> 4);
    if (qw4n_can_vec(wdown_r, p.d_ff)) {
        qw4n_dot_rows_vec(wdown_r, sbdown_r, hsrc, xoff, p.d_ff, mask, lane, acc);
    } else {
        qw4n_dot_rows(wdown_r, sbdown_r, hsrc, xoff, p.d_ff, mask, lane, acc);
    }
    if (lane == 0u) {
        const float sdn = w.st_down[e];
#pragma unroll
        for (uint32_t r = 0u; r < QW4_MAX_ROWS; ++r) {
            if (r < R && ((mask >> r) & 1u)) {
                const float wk = qw4_bf2f(wts[uint64_t(r) * K + slot[r]]);
                const float d  = qw4_rA(__fmul_rn(acc[r], sdn));
                y[(uint64_t(r) * K + slot[r]) * p.d_model + n] = qw4_f2bf(__fmul_rn(d, wk));
            }
        }
    }
}

} // namespace stator::qwen4::detail

// ===============================================================================================================
// Host launchers (declared in qw4_nvfp4_dispatch.hpp; arguments validated by qw4_nvfp4_dispatch.cpp)
// ===============================================================================================================
namespace stator::qwen4::nvfp4::detail {

namespace q4 = ::stator::qwen4::detail;

namespace {

inline cudaStream_t as_stream(void* s) noexcept {
    return static_cast<cudaStream_t>(s);
}

Status last_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) {
        return Status::Ok();
    }
    return Status::Err(ErrorCode::CudaError, std::string(what) + ": " + cudaGetErrorString(e));
}

} // namespace

Status launch_nvfp4_gemv(void* stream, const Qw4Nvfp4GemvParams& p, const uint16_t* x, const uint8_t* w,
                         const uint8_t* s_block, const float* s_tensor, void* y, uint16_t* hc_x,
                         const uint16_t* hc_inj) {
    q4::qw4_nvfp4_gemv<<<dim3(q4::qw4_ceil_div(p.n, 4u)), dim3(128), 0, as_stream(stream)>>>(x, w, s_block, s_tensor, y,
                                                                                           hc_x, hc_inj, p);
    return last_launch("qw4_nvfp4_gemv");
}

Status launch_nvfp4_moe_gate_up(void* stream, const Qw4Nvfp4ExpertParams& p, uint32_t grid_y, const uint16_t* x,
                                const int32_t* ids, const int32_t* union_ids, const uint32_t* union_count,
                                const Nvfp4ExpertPtrs& w, uint16_t* h) {
    q4::qw4_nvfp4_moe_gate_up<<<dim3(q4::qw4_ceil_div(p.d_ff, 4u), grid_y), dim3(128), 0, as_stream(stream)>>>(
        x, ids, union_ids, union_count, w, h, p);
    return last_launch("qw4_nvfp4_moe_gate_up");
}

Status launch_nvfp4_moe_down(void* stream, const Qw4Nvfp4ExpertParams& p, uint32_t grid_y, const uint16_t* h,
                             const int32_t* ids, const uint16_t* weights, const int32_t* union_ids,
                             const uint32_t* union_count, const Nvfp4ExpertPtrs& w, uint16_t* y) {
    q4::qw4_nvfp4_moe_down<<<dim3(q4::qw4_ceil_div(p.d_model, 4u), grid_y), dim3(128), 0, as_stream(stream)>>>(
        h, ids, weights, union_ids, union_count, w, y, p);
    return last_launch("qw4_nvfp4_moe_down");
}

} // namespace stator::qwen4::nvfp4::detail
