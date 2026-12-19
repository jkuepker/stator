// src/models/muse_glimmer/kernels/mg_dflash_mma.cu — Muse-Glimmer DFlash-2 fast-math TU (sm_121a): BF16 W16A16 warp-MMA
// linear for the drafter's BF16 projections (conv kernel projections [1664, 6656], selector hidden projection
// [256, 6656]) at <= 16 rows.
//
// `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` (SM80+ warp MMA, available on SM121; NO tcgen05 / TMEM).
// One warp computes an [M = 16 rows] x [N = 8 columns] output tile over the full K (K stepped by 16 in ascending order,
// FP32 accumulation in the MMA) => deterministic, but NOT bitwise equal to mg_df_linear_bf16_exact. Fragment layout
// (PTX ISA, m16n8k16 .bf16), g = lane / 4, q = lane % 4:
//   A regs {a0a1, a2a3, a4a5, a6a7} = x[g][kb + 2q .. +1], x[g + 8][kb + 2q .. +1], x[g][kb + 2q + 8 .. +9],
//                                     x[g + 8][kb + 2q + 8 .. +9]     (rows >= R read as 0)
//   B regs {b0b1, b2b3}             = W[n0 + g][kb + 2q .. +1], W[n0 + g][kb + 2q + 8 .. +9]   (B[k][n] = W[n][k])
//   C regs {c0, c1, c2, c3}         = out[g][n0 + 2q], out[g][n0 + 2q + 1], out[g + 8][n0 + 2q], out[g + 8][n0 + 2q + 1]
// (the lower-addressed BF16 of each 32-bit register is the lower column index).

#include "mg_dflash_kernels.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>

namespace stator::muse_glimmer::kernels {

namespace {

Status bad(const char* fn, const char* what) { return Status::Err(ErrorCode::InvalidArgument, std::string(fn) + ": " + what); }
Status launch_status(const char* fn) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return Status::Ok();
    return Status::Err(ErrorCode::CudaError, std::string(fn) + ": " + cudaGetErrorString(e));
}
bool aligned(const void* p, uintptr_t a) noexcept { return (reinterpret_cast<uintptr_t>(p) & (a - 1u)) == 0u; }

constexpr uint32_t kMmaWarps   = 4;
constexpr uint32_t kMmaThreads = kMmaWarps * 32u;

__device__ __forceinline__ uint16_t f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16) | 0x40u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

__device__ __forceinline__ void mma_bf16(float& d0, float& d1, float& d2, float& d3, uint32_t a0, uint32_t a1, uint32_t a2,
                                         uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0;
    (void)d1;
    (void)d2;
    (void)d3;
    (void)a0;
    (void)a1;
    (void)a2;
    (void)a3;
    (void)b0;
    (void)b1;
    __trap();
#endif
}

__device__ __forceinline__ void store_out(void* out, int out_f32, uint32_t row, uint32_t col, uint32_t R, uint32_t N,
                                          uint32_t ldo, float v) {
    if (row >= R || col >= N) return;
    const uint64_t o = uint64_t(row) * ldo + col;
    if (out_f32 != 0) static_cast<float*>(out)[o] = v;
    else static_cast<uint16_t*>(out)[o] = f2bf(v);
}

// No launch-bounds attribute: the 128-thread block needs few registers (and the prefix check wants the name first).
__global__ void mg_dfm_linear_bf16_kernel(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w, void* out,
                                          int out_f32, uint32_t N, uint32_t K, uint32_t R, uint32_t ldo) {
    const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const uint32_t n0   = (blockIdx.x * kMmaWarps + warp) * 8u;
    if (n0 >= N) return;  // whole warp
    const uint32_t g = lane >> 2, q = lane & 3u;
    const uint32_t n = n0 + g;
    const bool     r0ok = g < R, r1ok = g + 8u < R, nok = n < N;
    const uint32_t* xr0 = reinterpret_cast<const uint32_t*>(x + uint64_t(r0ok ? g : 0u) * K);
    const uint32_t* xr1 = reinterpret_cast<const uint32_t*>(x + uint64_t(r1ok ? g + 8u : 0u) * K);
    const uint32_t* wr  = reinterpret_cast<const uint32_t*>(w + uint64_t(nok ? n : 0u) * K);
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    for (uint32_t kb = 0; kb < K; kb += 16u) {
        const uint32_t c0 = (kb >> 1) + q;  // 32-bit word of elements kb + 2q, kb + 2q + 1
        const uint32_t c1 = c0 + 4u;        // ... of elements kb + 2q + 8, kb + 2q + 9
        const uint32_t a0 = r0ok ? __ldg(xr0 + c0) : 0u;
        const uint32_t a1 = r1ok ? __ldg(xr1 + c0) : 0u;
        const uint32_t a2 = r0ok ? __ldg(xr0 + c1) : 0u;
        const uint32_t a3 = r1ok ? __ldg(xr1 + c1) : 0u;
        const uint32_t b0 = nok ? __ldg(wr + c0) : 0u;
        const uint32_t b1 = nok ? __ldg(wr + c1) : 0u;
        mma_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
    }
    const uint32_t col = n0 + 2u * q;
    store_out(out, out_f32, g, col, R, N, ldo, d0);
    store_out(out, out_f32, g, col + 1u, R, N, ldo, d1);
    store_out(out, out_f32, g + 8u, col, R, N, ldo, d2);
    store_out(out, out_f32, g + 8u, col + 1u, R, N, ldo, d3);
}

} // namespace

namespace detail {
uint32_t mg_dfm_kernel_fns(const void** out, uint32_t cap) noexcept {
    if (cap == 0u) return 0u;
    out[0] = reinterpret_cast<const void*>(&mg_dfm_linear_bf16_kernel);
    return 1u;
}
} // namespace detail

Status mg_dfm_linear_bf16_mma(cudaStream_t stream, const uint16_t* x_bf16, const uint16_t* w_bf16, void* out,
                              DType out_dtype, uint32_t rows, uint32_t n_rows, uint32_t k_cols, uint32_t ldo) {
    constexpr const char* fn = "mg_dfm_linear_bf16_mma";
    if (rows == 0u) return Status::Ok();
    if (rows > kMgMaxRows) return bad(fn, "rows > 16");
    if (out_dtype != DType::BF16 && out_dtype != DType::F32)
        return Status::Err(ErrorCode::Unsupported, std::string(fn) + ": out_dtype must be BF16 or F32");
    if (x_bf16 == nullptr || w_bf16 == nullptr || out == nullptr) return bad(fn, "null pointer");
    if (n_rows == 0u || k_cols == 0u || k_cols % 16u != 0u) return bad(fn, "n_rows == 0 or k_cols % 16 != 0");
    if (!aligned(x_bf16, 4u) || !aligned(w_bf16, 4u)) return bad(fn, "x / w must be 4-byte aligned");
    if (ldo == 0u) ldo = n_rows;
    if (ldo < n_rows) return bad(fn, "ldo < n_rows");
    {
        const uint64_t  es = out_dtype == DType::F32 ? 4u : 2u;
        const uintptr_t xo = reinterpret_cast<uintptr_t>(x_bf16), xe = xo + uint64_t(rows) * k_cols * 2u;
        const uintptr_t oo = reinterpret_cast<uintptr_t>(out), oe = oo + (uint64_t(rows - 1u) * ldo + n_rows) * es;
        if (oo < xe && xo < oe) return bad(fn, "out aliases x");
    }
    const uint32_t cols_per_block = kMmaWarps * 8u;
    const uint32_t grid           = (n_rows + cols_per_block - 1u) / cols_per_block;
    mg_dfm_linear_bf16_kernel<<<grid, kMmaThreads, 0, stream>>>(x_bf16, w_bf16, out, out_dtype == DType::F32 ? 1 : 0, n_rows,
                                                                k_cols, rows, ldo);
    return launch_status(fn);
}

} // namespace stator::muse_glimmer::kernels
