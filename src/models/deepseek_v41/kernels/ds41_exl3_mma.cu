// src/models/deepseek_v41/kernels/ds41_exl3_mma.cu — DeepSeek-V4.1-Flash-1214 EXL3 v3 `mul1` PREFILL GEMM on sm_121a
// warp-level tensor cores (`mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`). No tcgen05 / TMEM (GB10 = SM121).
// Fast-math TU (`*_mma.cu`); it contains no FP32 elementwise math at all (the trellis decode is integer + __hfma2,
// accumulation happens inside the tensor core), so the flags cannot change any result. Rotations, SwiGLU and the
// slot reduction stay in the IEEE-strict ds41_exl3_exact.cu and are shared with the exact path.
//
//   C[m, n] = sum_k A[m, k] * Wq[expert][k, n]       A: F16 [rows, K] (pre-rotated), C: F32 [rows, N] (rotated domain)
//
// Block = 128 threads (4 warps) on a BM = 64 (rows) x BN = 64 (cols) output tile; warp w owns EXL3 column tile
// nt = 4 blockIdx.x + w (16 columns) for all 64 rows: 4 m16 tiles x 2 n8 halves = 8 FP32 m16n8 accumulators.
//   * A: staged in SMEM per BK = 64 chunk (64 x 72-half padded rows -> conflict-free 32-bit fragment loads), double
//     buffered with 16-byte `cp.async.cg` (rows past the tile's valid count are zero-filled via src-size 0).
//   * B: ZERO SMEM staging. Each lane fetches only the 2 (K2 = 5, 6) or 3 (K2 = 10, 12) 32-bit trellis words that
//     hold its eight 16-bit states (a 16x16 tile is 80 / 96 / 160 / 192 B, so the warp touches each 32 B sector once),
//     register-prefetched one BK chunk ahead, then decodes `mul1` straight into the B fragments: the contract §1.3
//     stream mapping p = 8 lane + j IS the PTX m16n8k16 B layout (row = 2 (lane % 4) + (j & 1) + 8 ((j >> 1) & 1),
//     col = lane / 4 + 8 (j >> 2)), so half2 (j, j + 1) for j = 0, 2 are {b0, b1} of columns 0..7 and j = 4, 6 are
//     {b0, b1} of columns 8..15 (verified by simulation against tools/eval/dsv41_reference.py).
//   * PTX operand layout (groupID g = lane >> 2, t = lane & 3):
//       a0 = A[g][2t, 2t+1]   a1 = A[g+8][2t, 2t+1]   a2 = A[g][2t+8, 2t+9]   a3 = A[g+8][2t+8, 2t+9]
//       c0, c1 = C[g][2t, 2t+1]                       c2, c3 = C[g+8][2t, 2t+1]
// Grouped MoE: tiles[0] = count, then (expert, start, count <= BM) records produced by the deterministic bucketing
// kernel in ds41_exl3_exact.cu; A / C rows [start, start + count) are contiguous (buffers sorted by expert).

#include "dsv41_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>

namespace stator::deepseek_v41::kernels::detail::exl3 {

// Host launchers (declared identically in ds41_exl3_exact.cu).
cudaError_t launch_mma_gemm(cudaStream_t s, uint32_t k2, const uint32_t* trellis, uint64_t expert_stride_words,
                            uint32_t k, uint32_t n, const __half* a, float* c, uint32_t m_rows, const int32_t* tiles,
                            uint32_t max_tiles);
uint32_t mma_tile_rows() noexcept;

namespace mma {

inline constexpr uint32_t kFullMask  = 0xffffffffu;
inline constexpr uint32_t kBM        = 64u;
inline constexpr uint32_t kBN        = 64u;
inline constexpr uint32_t kBK        = 64u;
inline constexpr uint32_t kWarps     = 4u;
inline constexpr uint32_t kThreads   = kWarps * 32u;
inline constexpr uint32_t kAStride   = kBK + 8u;  // halves per SMEM row (144 B: 16 B aligned, bank-conflict free)
inline constexpr uint32_t kASegs     = (kBM * kBK / 8u) / kThreads;  // 16-byte cp.async segments per thread
inline constexpr uint32_t kMaxGridY  = 65535u;
inline constexpr uint32_t kMul1Mult  = 0x83DCD12Du;
inline constexpr uint32_t kMul1Scale = 0x1EEE1EEEu;
inline constexpr uint32_t kMul1Bias  = 0xC931C931u;

static_assert(kASegs * kThreads * 8u == kBM * kBK, "A staging must cover the BM x BK chunk exactly");
static_assert(kBN == kWarps * 16u, "one EXL3 column tile per warp");

struct MmaGemmArgs {
    const uint32_t* trellis;
    uint64_t        expert_stride_words;
    const __half*   a;
    float*          c;
    const int32_t*  tiles;
    uint32_t        k;
    uint32_t        n;
    uint32_t        m_rows;
};

// ---- trellis geometry & decode (identical math to ds41_exl3_exact.cu, contract §1.2–§1.4) -------------------------
__host__ __device__ constexpr uint32_t mma_end(uint32_t p, uint32_t k2) {
    return (k2 & 1u) != 0u ? ((p + 1u) * k2 - ((p + 1u) & 1u)) / 2u : (p + 1u) * (k2 / 2u);
}

struct MmaLane {
    uint32_t i0;
    uint32_t i1;
    uint32_t i2;
    uint32_t off;
};

template <uint32_t K2>
__device__ __forceinline__ MmaLane mma_lane(uint32_t lane) {
    constexpr uint32_t kW    = 4u * K2;
    constexpr uint32_t kR    = 32u * kW;
    const uint32_t     first = (mma_end(8u * lane, K2) + kR - 16u) % kR;
    MmaLane            c;
    c.i0  = first >> 5;
    c.off = first & 31u;
    c.i1  = (c.i0 + 1u) % kW;
    c.i2  = (c.i0 + 2u) % kW;
    return c;
}

__device__ __forceinline__ __half2 mma_u2h(uint32_t u) {
    __half2 h;
    std::memcpy(&h, &u, sizeof(h));
    return h;
}

__device__ __forceinline__ uint32_t mma_h2u(__half2 h) {
    uint32_t u;
    std::memcpy(&u, &h, sizeof(u));
    return u;
}

__device__ __forceinline__ uint32_t mma_mul1_hbits(uint32_t s) {
    const uint32_t x = s * kMul1Mult;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(x, 0x01010101u, 0x6400u);
#else
    return 0x6400u + (x & 0xFFu) + ((x >> 8) & 0xFFu) + ((x >> 16) & 0xFFu) + (x >> 24);
#endif
}

// b[0], b[1] = B fragment of n-columns 0..7; b[2], b[3] = B fragment of n-columns 8..15.
template <uint32_t K2>
__device__ __forceinline__ void mma_decode8(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t off, uint32_t (&b)[4]) {
    const uint32_t hi    = __funnelshift_l(w1, w0, off);
    const uint32_t lo    = __funnelshift_l(w2, w1, off);
    const uint64_t win   = (uint64_t(hi) << 32) | uint64_t(lo);
    const __half2  scale = mma_u2h(kMul1Scale);
    const __half2  bias  = mma_u2h(kMul1Bias);
#pragma unroll
    for (uint32_t m = 0u; m < 4u; ++m) {
        const uint32_t r0     = mma_end(2u * m, K2) - mma_end(0u, K2);
        const uint32_t r1     = mma_end(2u * m + 1u, K2) - mma_end(0u, K2);
        const uint32_t s0     = uint32_t(win >> (48u - r0)) & 0xFFFFu;
        const uint32_t s1     = uint32_t(win >> (48u - r1)) & 0xFFFFu;
        const uint32_t packed = mma_mul1_hbits(s0) | (mma_mul1_hbits(s1) << 16);
        b[m]                  = mma_h2u(__hfma2(mma_u2h(packed), scale, bias));
    }
}

// Words of the BK chunk's 4 k-tiles (kt0 .. kt0 + 3) for this lane.
template <uint32_t K2>
__device__ __forceinline__ void mma_load_w4(const uint32_t* tcol, uint32_t kt0, uint64_t kt_step, const MmaLane& lc,
                                            uint32_t (&w)[4][3]) {
#pragma unroll
    for (uint32_t kk = 0u; kk < 4u; ++kk) {
        const uint32_t* tile = tcol + uint64_t(kt0 + kk) * kt_step;
        w[kk][0]             = __ldg(tile + lc.i0);
        w[kk][1]             = __ldg(tile + lc.i1);
        if constexpr (K2 > 6u) {
            w[kk][2] = __ldg(tile + lc.i2);
        } else {
            w[kk][2] = 0u;
        }
    }
}

// ---- cp.async (sm_80+) with synchronous fallback ---------------------------------------------------------------
__device__ __forceinline__ void mma_cp_async16(void* smem, const void* gmem, bool pred) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t sa  = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    const uint32_t src = pred ? 16u : 0u;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(gmem), "r"(src) : "memory");
#else
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (pred) {
        v = *reinterpret_cast<const uint4*>(gmem);
    }
    *reinterpret_cast<uint4*>(smem) = v;
#endif
}

__device__ __forceinline__ void mma_cp_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void mma_cp_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
#endif
}

// Stage A[rows 0..BM) x [kbase, kbase + BK) of the tile into SMEM (rows >= cnt zero-filled).
__device__ __forceinline__ void mma_stage_a(uint16_t* dst, const __half* a0, uint32_t cnt, uint32_t k, uint32_t kbase,
                                            uint32_t tid) {
#pragma unroll
    for (uint32_t i = 0u; i < kASegs; ++i) {
        const uint32_t seg = tid + i * kThreads;
        const uint32_t row = seg >> 3;
        const uint32_t cs  = seg & 7u;
        const bool     ok  = row < cnt;
        const __half*  src = ok ? (a0 + uint64_t(row) * k + kbase + cs * 8u) : a0;
        mma_cp_async16(dst + row * kAStride + cs * 8u, src, ok);
    }
}

// D = A (16x16, row) * B (16x8, col) + D, FP16 inputs, FP32 accumulate.
__device__ __forceinline__ void mma_16816(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                          uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, "
                 "{%8, %9}, {%0, %1, %2, %3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    // Portable warp emulation of the same fragment semantics (only compiled for < sm_80 targets).
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;
    float          res[4];
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint32_t row = g + 8u * (i >> 1);
        const uint32_t col = 2u * t + (i & 1u);
        float          sum = d[i];
        for (uint32_t kk = 0u; kk < 16u; ++kk) {
            const uint32_t la  = (row & 7u) * 4u + ((kk & 7u) >> 1);
            const uint32_t ra  = (row >> 3) + 2u * (kk >> 3);
            const uint32_t x0  = __shfl_sync(kFullMask, a0, la);
            const uint32_t x1  = __shfl_sync(kFullMask, a1, la);
            const uint32_t x2  = __shfl_sync(kFullMask, a2, la);
            const uint32_t x3  = __shfl_sync(kFullMask, a3, la);
            const uint32_t ar  = ra == 0u ? x0 : (ra == 1u ? x1 : (ra == 2u ? x2 : x3));
            const uint32_t lb  = col * 4u + ((kk & 7u) >> 1);
            const uint32_t y0  = __shfl_sync(kFullMask, b0, lb);
            const uint32_t y1  = __shfl_sync(kFullMask, b1, lb);
            const uint32_t br  = (kk >> 3) != 0u ? y1 : y0;
            const float2   af  = __half22float2(mma_u2h(ar));
            const float2   bf  = __half22float2(mma_u2h(br));
            sum                = fmaf((kk & 1u) != 0u ? af.y : af.x, (kk & 1u) != 0u ? bf.y : bf.x, sum);
        }
        res[i] = sum;
    }
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        d[i] = res[i];
    }
#endif
}

template <uint32_t K2>
__launch_bounds__(128)
__global__ void ds41_exl3_mma_gemm_kernel(MmaGemmArgs p) {
    __shared__ __align__(16) uint16_t sA[2][kBM * kAStride];

    constexpr uint32_t kTileWords = 4u * K2;
    const uint32_t     tid        = threadIdx.x;
    const uint32_t     lane       = tid & 31u;
    const uint32_t     warp       = tid >> 5;
    const uint32_t     g          = lane >> 2;
    const uint32_t     t          = lane & 3u;
    const uint32_t     nt_total   = p.n >> 4;
    const uint32_t     nt         = blockIdx.x * kWarps + warp;
    const uint64_t     kt_step    = uint64_t(nt_total) * kTileWords;
    const uint32_t     nchunks    = p.k / kBK;
    const MmaLane      lc         = mma_lane<K2>(lane);
    const uint32_t     n_tiles    = p.tiles != nullptr ? uint32_t(p.tiles[0]) : (p.m_rows + kBM - 1u) / kBM;

    for (uint32_t tile = blockIdx.y; tile < n_tiles; tile += gridDim.y) {
        uint32_t expert = 0u;
        uint32_t start  = 0u;
        uint32_t cnt    = 0u;
        if (p.tiles != nullptr) {
            const int32_t* rec = p.tiles + 1u + 3u * uint64_t(tile);
            expert             = uint32_t(rec[0]);
            start              = uint32_t(rec[1]);
            cnt                = uint32_t(rec[2]);
        } else {
            start = tile * kBM;
            cnt   = (p.m_rows - start) < kBM ? (p.m_rows - start) : kBM;
        }

        const __half*   a0   = p.a + uint64_t(start) * p.k;
        const uint32_t* tcol = p.trellis + uint64_t(expert) * p.expert_stride_words + uint64_t(nt) * kTileWords;

        float acc[4][2][4];
#pragma unroll
        for (uint32_t mi = 0u; mi < 4u; ++mi) {
#pragma unroll
            for (uint32_t j = 0u; j < 2u; ++j) {
#pragma unroll
                for (uint32_t e = 0u; e < 4u; ++e) {
                    acc[mi][j][e] = 0.0f;
                }
            }
        }

        mma_stage_a(sA[0], a0, cnt, p.k, 0u, tid);
        mma_cp_commit();
        uint32_t wc[4][3];
        mma_load_w4<K2>(tcol, 0u, kt_step, lc, wc);

        for (uint32_t c = 0u; c < nchunks; ++c) {
            uint32_t wn[4][3];
            if (c + 1u < nchunks) {
                mma_stage_a(sA[(c + 1u) & 1u], a0, cnt, p.k, (c + 1u) * kBK, tid);
                mma_cp_commit();
                mma_load_w4<K2>(tcol, (c + 1u) * 4u, kt_step, lc, wn);
                mma_cp_wait<1>();
            } else {
#pragma unroll
                for (uint32_t kk = 0u; kk < 4u; ++kk) {
                    wn[kk][0] = 0u;
                    wn[kk][1] = 0u;
                    wn[kk][2] = 0u;
                }
                mma_cp_wait<0>();
            }
            __syncthreads();

            const uint16_t* As = sA[c & 1u];
#pragma unroll
            for (uint32_t kk = 0u; kk < 4u; ++kk) {
                uint32_t b[4];
                mma_decode8<K2>(wc[kk][0], wc[kk][1], wc[kk][2], lc.off, b);
#pragma unroll
                for (uint32_t mi = 0u; mi < 4u; ++mi) {
                    const uint16_t* r0 = As + (mi * 16u + g) * kAStride + kk * 16u + 2u * t;
                    const uint16_t* r8 = r0 + 8u * kAStride;
                    const uint32_t  a0r = *reinterpret_cast<const uint32_t*>(r0);
                    const uint32_t  a1r = *reinterpret_cast<const uint32_t*>(r8);
                    const uint32_t  a2r = *reinterpret_cast<const uint32_t*>(r0 + 8);
                    const uint32_t  a3r = *reinterpret_cast<const uint32_t*>(r8 + 8);
                    mma_16816(acc[mi][0], a0r, a1r, a2r, a3r, b[0], b[1]);
                    mma_16816(acc[mi][1], a0r, a1r, a2r, a3r, b[2], b[3]);
                }
            }
            __syncthreads();  // all warps done with sA[c & 1] before chunk c + 2 is staged into it

#pragma unroll
            for (uint32_t kk = 0u; kk < 4u; ++kk) {
                wc[kk][0] = wn[kk][0];
                wc[kk][1] = wn[kk][1];
                wc[kk][2] = wn[kk][2];
            }
        }

#pragma unroll
        for (uint32_t mi = 0u; mi < 4u; ++mi) {
#pragma unroll
            for (uint32_t j = 0u; j < 2u; ++j) {
                const uint32_t rl  = mi * 16u + g;
                const uint64_t col = uint64_t(nt) * 16u + j * 8u + 2u * t;
                if (rl < cnt) {
                    *reinterpret_cast<float2*>(p.c + uint64_t(start + rl) * p.n + col) =
                        make_float2(acc[mi][j][0], acc[mi][j][1]);
                }
                if (rl + 8u < cnt) {
                    *reinterpret_cast<float2*>(p.c + uint64_t(start + rl + 8u) * p.n + col) =
                        make_float2(acc[mi][j][2], acc[mi][j][3]);
                }
            }
        }
    }
}

} // namespace mma

cudaError_t launch_mma_gemm(cudaStream_t s, uint32_t k2, const uint32_t* trellis, uint64_t expert_stride_words,
                            uint32_t k, uint32_t n, const __half* a, float* c, uint32_t m_rows, const int32_t* tiles,
                            uint32_t max_tiles) {
    if (k == 0u || n == 0u || (k % mma::kBK) != 0u || (n % mma::kBN) != 0u) {
        return cudaErrorInvalidValue;
    }
    if (max_tiles == 0u || (tiles == nullptr && m_rows == 0u)) {
        return cudaSuccess;
    }
    mma::MmaGemmArgs p{};
    p.trellis             = trellis;
    p.expert_stride_words = expert_stride_words;
    p.a                   = a;
    p.c                   = c;
    p.tiles               = tiles;
    p.k                   = k;
    p.n                   = n;
    p.m_rows              = m_rows;
    const dim3 grid(n / mma::kBN, max_tiles < mma::kMaxGridY ? max_tiles : mma::kMaxGridY);
    switch (k2) {
    case 5u:
        mma::ds41_exl3_mma_gemm_kernel<5u><<<grid, mma::kThreads, 0, s>>>(p);
        break;
    case 6u:
        mma::ds41_exl3_mma_gemm_kernel<6u><<<grid, mma::kThreads, 0, s>>>(p);
        break;
    case 10u:
        mma::ds41_exl3_mma_gemm_kernel<10u><<<grid, mma::kThreads, 0, s>>>(p);
        break;
    case 12u:
        mma::ds41_exl3_mma_gemm_kernel<12u><<<grid, mma::kThreads, 0, s>>>(p);
        break;
    default:
        return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

uint32_t mma_tile_rows() noexcept {
    return mma::kBM;
}

} // namespace stator::deepseek_v41::kernels::detail::exl3
