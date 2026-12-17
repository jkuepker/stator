// src/models/qwen4/kernels/qw4_dflash_mma.cu — Qwen4 DFlash2 drafter warp-MMA projections (sm_121a, fast-math TU).
//
//   * qw4_df_linear_nvfp4_mma : out = bf16(s_tensor * x @ W^T), W NVFP4_G16 (or BF16) [N, K]
//   * qw4_df_swiglu_nvfp4_mma : out = bf16(silu(s_g * x @ Wg^T) * (s_u * x @ Wu^T)), separate or fused gate|up
//
// W16A16 tensor-core path: every NVFP4 weight is dequantised to BF16 EXACTLY (e2m1 has <= 2 significant bits, e4m3
// <= 4, so the product has <= 6 <= 8 significant bits and lies inside the BF16 exponent range), the BF16 activations
// are used as-is, and `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` accumulates in FP32; the per-tensor
// scale is applied once to the FP32 dot product before the BF16 rounding (stator NVFP4 convention). No activation
// quantisation => no workspace (the `ws` argument is accepted and ignored). The MMA is guarded by
// `__CUDA_ARCH__ >= 1200` (SM120 / SM121 warp-level mma.sync only, no tensor memory); below that a CUDA-core fallback
// computes the same tile with per-element FP32 dot products.
//
// Tiling: block = 4 warps, warp tile = 16 rows x 8 output columns over the full K (K % 16 == 0), grid = (ceil(N / 32),
// ceil(rows / 16)). Each output element's FP32 accumulation depends only on its own row and column => rows-exact.

#include "qw4_dflash_kernels.hpp"

#include "qw4_common.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <string>

// Device helpers live in a NAMED namespace as non-static __forceinline__ functions (like qw4_common.cuh), so an
// arch-specific unused helper never trips nvcc's "declared but never referenced" diagnostic under -Werror.
namespace stator::qwen4::dflash::dfm_detail {

using namespace stator::qwen4::detail;

// E2M1 code -> value (code 8 "-0" -> +0).
__device__ __forceinline__ float dfm_e2m1(uint32_t c) {
    const uint32_t m   = c & 7u;
    const float    mag = (m < 4u) ? 0.5f * float(m) : (m == 4u ? 2.0f : (m == 5u ? 3.0f : (m == 6u ? 4.0f : 6.0f)));
    return ((c & 8u) != 0u && m != 0u) ? -mag : mag;
}

__device__ __forceinline__ uint32_t dfm_ld32(const uint16_t* p) { return *reinterpret_cast<const uint32_t*>(p); }

// Packed BF16 pair (low half = even k) of NVFP4 elements (k, k + 1), k even: exact dequantisation, so the FP32 -> BF16
// conversion is a plain truncation.
__device__ __forceinline__ uint32_t dfm_fp4_pair(const uint8_t* qrow, float sc, uint32_t k) {
    const uint32_t byte = qrow[k >> 1];
    const float    lo   = __fmul_rn(dfm_e2m1(byte & 0xFu), sc);
    const float    hi   = __fmul_rn(dfm_e2m1(byte >> 4), sc);
    return (__float_as_uint(lo) >> 16) | (__float_as_uint(hi) & 0xFFFF0000u);
}

// One weight element (fallback path).
template <bool kFp4>
__device__ __forceinline__ float dfm_w(const uint8_t* q, const uint8_t* sb, const uint16_t* wbf, uint32_t n, uint32_t K,
                                       uint32_t k) {
    if constexpr (kFp4) {
        const uint32_t byte = q[uint64_t(n) * (K >> 1) + (k >> 1)];
        const uint32_t nib  = (k & 1u) != 0u ? (byte >> 4) : (byte & 0xFu);
        return __fmul_rn(dfm_e2m1(nib), qw4_e4m3_to_f32(sb[uint64_t(n) * (K >> 4) + (k >> 4)]));
    } else {
        return qw4_bf2f(wbf[uint64_t(n) * K + k]);
    }
}

// B fragment (k rows kc, kc + 1 and kc + 8, kc + 9; column n) of a weight [N, K].
template <bool kFp4>
__device__ __forceinline__ void dfm_load_b(const uint8_t* q, const uint8_t* sb, const uint16_t* wbf, uint32_t n,
                                           uint32_t K, uint32_t k0, uint32_t kc, uint32_t& b0, uint32_t& b1) {
    if constexpr (kFp4) {
        const uint8_t* qrow = q + uint64_t(n) * (K >> 1);
        const float    sc   = qw4_e4m3_to_f32(sb[uint64_t(n) * (K >> 4) + (k0 >> 4)]);
        b0                  = dfm_fp4_pair(qrow, sc, kc);
        b1                  = dfm_fp4_pair(qrow, sc, kc + 8u);
    } else {
        const uint16_t* wrow = wbf + uint64_t(n) * K;
        b0                   = dfm_ld32(wrow + kc);
        b1                   = dfm_ld32(wrow + kc + 8u);
    }
}

// Epilogue of one output element. Linear: bf16(st0 * a0). SwiGLU: g = st0 * a0, u = st1 * a1,
// bf16((g * sigmoid(g)) * u) with sigmoid = 1 / (1 + exp(-g)) (magneto k_dflash_swiglu_*).
template <bool kSwiglu>
__device__ __forceinline__ void dfm_store(uint16_t* out, uint32_t rows, uint32_t N, uint32_t r, uint32_t c, float a0,
                                          float a1, float st0, float st1) {
    if (r >= rows || c >= N) return;
    float y;
    if constexpr (kSwiglu) {
        const float g   = st0 * a0;
        const float u   = st1 * a1;
        const float sig = 1.0f / (1.0f + expf(-g));
        y               = (g * sig) * u;
    } else {
        y = st0 * a0;
    }
    out[uint64_t(r) * N + c] = qw4_f2bf(y);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
// SM120 / SM121 warp-level BF16 MMA (identical PTX to qw4_nvfp4_mma.cu / qw4_prefill_mma.cu), FP32 accumulate.
__device__ __forceinline__ void dfm_mma_bf16_16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, "
                 "{%8, %9}, {%0, %1, %2, %3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#endif

} // namespace stator::qwen4::dflash::dfm_detail

namespace stator::qwen4::dflash {
namespace {

using namespace stator::qwen4::detail;
using namespace stator::qwen4::dflash::dfm_detail;

constexpr uint32_t kMmaWarps = 4;
constexpr uint32_t kMmaColsPerBlock = kMmaWarps * 8u;

// Weight 0 = linear weight / gate, weight 1 = up (kSwiglu only). FP4: q / sb / st; BF16: wbf (st == nullptr => 1).
template <bool kFp4, bool kSwiglu>
__global__ void qw4_dfm_mma_kernel(const uint16_t* __restrict__ x, uint32_t rows, uint32_t K, uint32_t N,
                                   const uint8_t* __restrict__ q0, const uint8_t* __restrict__ sb0,
                                   const uint16_t* __restrict__ wbf0, const float* __restrict__ st0p,
                                   const uint8_t* __restrict__ q1, const uint8_t* __restrict__ sb1,
                                   const uint16_t* __restrict__ wbf1, const float* __restrict__ st1p,
                                   uint16_t* __restrict__ out) {
    const uint32_t warp   = threadIdx.x >> 5;
    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t n_base = (blockIdx.x * kMmaWarps + warp) * 8u;
    const uint32_t m0     = blockIdx.y * 16u;
    if (n_base >= N) return;  // warp-uniform; the kernel has no block barriers
    const float st0 = st0p != nullptr ? *st0p : 1.0f;
    const float st1 = st1p != nullptr ? *st1p : 1.0f;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    const uint32_t  gid = lane >> 2, tig = lane & 3u;
    const uint32_t  ra = m0 + gid, rb = m0 + gid + 8u;
    const bool      va = ra < rows, vb = rb < rows;
    const uint16_t* xa = x + uint64_t(va ? ra : 0u) * K;
    const uint16_t* xb = x + uint64_t(vb ? rb : 0u) * K;
    const uint32_t  ncol = n_base + gid;
    const bool      vn   = ncol < N;
    const uint32_t  ncl  = vn ? ncol : (N - 1u);  // clamped address; the fragment is zeroed below
    float           c0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float           c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t k0 = 0; k0 < K; k0 += 16u) {
        const uint32_t kc = k0 + tig * 2u;
        uint32_t       a[4];
        a[0] = va ? dfm_ld32(xa + kc) : 0u;
        a[1] = vb ? dfm_ld32(xb + kc) : 0u;
        a[2] = va ? dfm_ld32(xa + kc + 8u) : 0u;
        a[3] = vb ? dfm_ld32(xb + kc + 8u) : 0u;
        uint32_t b0 = 0u, b1 = 0u;
        dfm_load_b<kFp4>(q0, sb0, wbf0, ncl, K, k0, kc, b0, b1);
        if (!vn) b0 = b1 = 0u;
        dfm_mma_bf16_16816(c0, a, b0, b1);
        if constexpr (kSwiglu) {
            uint32_t u0 = 0u, u1 = 0u;
            dfm_load_b<kFp4>(q1, sb1, wbf1, ncl, K, k0, kc, u0, u1);
            if (!vn) u0 = u1 = 0u;
            dfm_mma_bf16_16816(c1, a, u0, u1);
        }
    }
    // c[h * 2 + j] -> row m0 + gid + 8 h, column n_base + 2 tig + j.
#pragma unroll
    for (uint32_t h = 0; h < 2u; ++h) {
#pragma unroll
        for (uint32_t j = 0; j < 2u; ++j) {
            dfm_store<kSwiglu>(out, rows, N, m0 + gid + 8u * h, n_base + 2u * tig + j, c0[h * 2u + j], c1[h * 2u + j],
                               st0, st1);
        }
    }
#else
    // CUDA-core fallback: lane -> column n_base + (lane & 7), rows m0 + (lane >> 3) + 4 i.
    const uint32_t col = n_base + (lane & 7u);
    for (uint32_t i = 0; i < 4u; ++i) {
        const uint32_t r  = m0 + (lane >> 3) + 4u * i;
        float          a0 = 0.0f, a1 = 0.0f;
        if (r < rows && col < N) {
            const uint16_t* xr = x + uint64_t(r) * K;
            for (uint32_t k = 0; k < K; ++k) {
                const float xv = qw4_bf2f(xr[k]);
                a0             = fmaf(xv, dfm_w<kFp4>(q0, sb0, wbf0, col, K, k), a0);
                if constexpr (kSwiglu) a1 = fmaf(xv, dfm_w<kFp4>(q1, sb1, wbf1, col, K, k), a1);
            }
        }
        dfm_store<kSwiglu>(out, rows, N, r, col, a0, a1, st0, st1);
    }
#endif
}

// ---------------------------------------------------------------------------------------------------------------------
// Host helpers
// ---------------------------------------------------------------------------------------------------------------------
Status mma_bad(const char* m) { return Status::Err(ErrorCode::InvalidArgument, m); }

bool mma_span_ok(const BufferView& b, uint64_t bytes) { return b.valid() && b.size >= bytes; }
bool mma_aligned(const BufferView& b, uint64_t a) { return (b.dev_addr & (a - 1u)) == 0u; }

struct MmaW {
    const uint8_t*  q   = nullptr;
    const uint8_t*  sb  = nullptr;
    const uint16_t* bf  = nullptr;
    const float*    st  = nullptr;
};

// Validates rows [row0, row0 + n) of `w` ([w.n_rows, K]) and returns the device views of that row range.
Status mma_weight(const DenseWeight& w, uint32_t row0, uint32_t n, uint32_t K, bool* fp4, MmaW* out) {
    if (w.row_scale.valid() || (w.quant != QuantKind::None && w.quant != QuantKind::NVFP4_G16)) {
        return Status::Err(ErrorCode::Unsupported, "dflash mma: weight must be BF16 or NVFP4_G16");
    }
    *fp4                  = w.is_nvfp4();
    const uint64_t rows_e = uint64_t(row0) + n;
    if (rows_e > w.n_rows || w.k_cols != K) return mma_bad("dflash mma: weight geometry mismatch");
    if (*fp4) {
        if (!mma_span_ok(w.w, rows_e * K / 2u) || !mma_span_ok(w.s_block, rows_e * K / 16u)) {
            return mma_bad("dflash mma: NVFP4 weight too small");
        }
        out->q  = w.w.dev_ptr<const uint8_t>() + uint64_t(row0) * (K / 2u);
        out->sb = w.s_block.dev_ptr<const uint8_t>() + uint64_t(row0) * (K / 16u);
        // Only an absent s_tensor means "scale 1"; a present but undersized / misaligned one is an error.
        if (w.s_tensor.valid() && (!mma_span_ok(w.s_tensor, 4u) || !mma_aligned(w.s_tensor, 4u))) {
            return mma_bad("dflash mma: s_tensor must be >= 4 bytes and 4-byte aligned");
        }
        out->st = w.s_tensor.valid() ? w.s_tensor.dev_ptr<const float>() : nullptr;
    } else {
        if (!mma_span_ok(w.w, rows_e * K * 2u) || !mma_aligned(w.w, 4u)) return mma_bad("dflash mma: BF16 weight invalid");
        out->bf = w.w.dev_ptr<const uint16_t>() + uint64_t(row0) * K;
    }
    return Status::Ok();
}

Status mma_launch_status(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return Status::Ok();
    return Status::Err(ErrorCode::CudaError, std::string(what) + ": " + cudaGetErrorString(e));
}

Status mma_check_x_out(BufferView x, BufferView out, uint32_t rows, uint32_t K, uint32_t N) {
    if (K == 0u || (K % 16u) != 0u) return mma_bad("dflash mma: K must be a positive multiple of 16");
    if (N == 0u) return mma_bad("dflash mma: N == 0");
    if (rows > 65535u * 16u) return mma_bad("dflash mma: too many rows");
    const uint64_t xb = uint64_t(rows) * K * 2u, ob = uint64_t(rows) * N * 2u;
    if (!mma_span_ok(x, xb) || !mma_aligned(x, 4u)) return mma_bad("dflash mma: x invalid (size / 4-byte alignment)");
    if (!mma_span_ok(out, ob) || !mma_aligned(out, 2u)) return mma_bad("dflash mma: out invalid");
    if (out.dev_addr < x.dev_addr + xb && x.dev_addr < out.dev_addr + ob) return mma_bad("dflash mma: out aliases x");
    return Status::Ok();
}

template <bool kFp4, bool kSwiglu>
void mma_launch(cudaStream_t st, const uint16_t* x, uint32_t rows, uint32_t K, uint32_t N, const MmaW& w0,
                const MmaW& w1, uint16_t* out) {
    const dim3 grid((N + kMmaColsPerBlock - 1u) / kMmaColsPerBlock, (rows + 15u) / 16u);
    qw4_dfm_mma_kernel<kFp4, kSwiglu><<<grid, kMmaWarps * 32u, 0, st>>>(x, rows, K, N, w0.q, w0.sb, w0.bf, w0.st, w1.q,
                                                                        w1.sb, w1.bf, w1.st, out);
}

} // namespace

Status qw4_df_linear_nvfp4_mma(const CudaStream& s, BufferView x_bf16, const DenseWeight& w, BufferView out_bf16,
                               BufferView ws, uint32_t rows) {
    (void)ws;  // W16A16 MMA: no activation quantisation scratch
    if (rows == 0u) return Status::Ok();
    const uint32_t N = w.n_rows, K = w.k_cols;
    Status         st = mma_check_x_out(x_bf16, out_bf16, rows, K, N);
    if (!st.ok()) return st;
    bool fp4 = false;
    MmaW w0{};
    if (!(st = mma_weight(w, 0u, N, K, &fp4, &w0)).ok()) return st;
    const MmaW         none{};
    const cudaStream_t cs = static_cast<cudaStream_t>(s.raw_stream());
    if (fp4) {
        mma_launch<true, false>(cs, x_bf16.dev_ptr<const uint16_t>(), rows, K, N, w0, none, out_bf16.dev_ptr<uint16_t>());
    } else {
        mma_launch<false, false>(cs, x_bf16.dev_ptr<const uint16_t>(), rows, K, N, w0, none, out_bf16.dev_ptr<uint16_t>());
    }
    return mma_launch_status("qw4_df_linear_nvfp4_mma");
}

Status qw4_df_swiglu_nvfp4_mma(const CudaStream& s, BufferView x_bf16, const DenseWeight& w_gate, const DenseWeight& w_up,
                               BufferView out_bf16, uint32_t rows) {
    if (rows == 0u) return Status::Ok();
    const bool     fused = !w_up.w.valid();
    const uint32_t K     = w_gate.k_cols;
    uint32_t       I     = 0u;
    if (fused) {
        if (w_gate.n_rows == 0u || (w_gate.n_rows % 2u) != 0u) return mma_bad("dflash swiglu: fused gate|up needs 2 I rows");
        I = w_gate.n_rows / 2u;
    } else {
        I = w_gate.n_rows;
        if (w_up.n_rows != I || w_up.k_cols != K || w_up.is_nvfp4() != w_gate.is_nvfp4()) {
            return mma_bad("dflash swiglu: gate / up geometry or format mismatch");
        }
    }
    Status st = mma_check_x_out(x_bf16, out_bf16, rows, K, I);
    if (!st.ok()) return st;
    bool fp4_g = false, fp4_u = false;
    MmaW wg{}, wu{};
    if (!(st = mma_weight(w_gate, 0u, I, K, &fp4_g, &wg)).ok()) return st;
    if (!(st = mma_weight(fused ? w_gate : w_up, fused ? I : 0u, I, K, &fp4_u, &wu)).ok()) return st;
    if (fp4_g != fp4_u) return mma_bad("dflash swiglu: gate / up format mismatch");
    const cudaStream_t cs = static_cast<cudaStream_t>(s.raw_stream());
    if (fp4_g) {
        mma_launch<true, true>(cs, x_bf16.dev_ptr<const uint16_t>(), rows, K, I, wg, wu, out_bf16.dev_ptr<uint16_t>());
    } else {
        mma_launch<false, true>(cs, x_bf16.dev_ptr<const uint16_t>(), rows, K, I, wg, wu, out_bf16.dev_ptr<uint16_t>());
    }
    return mma_launch_status("qw4_df_swiglu_nvfp4_mma");
}

} // namespace stator::qwen4::dflash
