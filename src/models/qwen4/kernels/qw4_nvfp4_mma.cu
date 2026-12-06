// src/models/qwen4/kernels/qw4_nvfp4_mma.cu — Qwen4 v0.3.0 SM121 (`sm_121a`) NVFP4_G16 routed-expert GEMMs for
// prefill / batched passes (rows >= 8): expert grouping (count / scan / scatter) + W4A16 expert-grouped GEMMs on
// warp-level `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` (FP32 accumulate).
//
// Fast-math TU (`*_mma.cu`, CudaBlackwell.cmake: --use_fast_math). Every multiply that defines a contract value uses
// non-ftz inline PTX (`mul.rn.f32`), so the compile flags cannot change the weight dequantisation or the s_tensor
// scaling. No sm_100a-only tensor-memory instructions (sm_121a has none): only `mma.sync` (warp-level) + shared
// memory.
//
// W4A16 (activations are never quantised): each B tile element is dequantised in registers as
//     bf16(e4m3(sb[e, n, k / 16]) * e2m1(q[e, n, k]))
// which is LOSSLESS — the product has <= 6 significant bits (15 * 3 = 45) and magnitude in [2^-10, 2688], so it is a
// normal FP32 whose low 16 bits are zero (truncating to BF16 is exact; never subnormal, so ftz is irrelevant). The
// tensor cores therefore see exactly the weights of the IEEE-strict kernels (qw4_nvfp4_exact.cu); the per-expert F32
// s_tensor[e] multiplies the FP32 accumulator once in the epilogue, before the contract's BF16 rounding:
//   gate_up: h = rA(rA(silu(rA(s_g * acc_g))) * rA(s_u * acc_u)) -> h[pair, n]
//   down:    y = rA(rA(s_d * acc) * w[pair])                       -> y[pair, n]
// The only difference from the exact path is the FP32 accumulation order (tensor-core tree vs lane fmaf chain) and the
// fast-math silu (exp / division) in gate_up.
//
// Tile (== qw4_prefill_mma.cu geometry): block = one expert tile of BM = 64 token-pairs x BN = 64 output features;
// 256 threads = 8 warps in a 2 (M) x 4 (N) grid, each warp 32 x 16 = 2 x 2 m16n8 accumulators; BK = 32 per smem
// stage with a register prefetch of the next stage. B loader: thread (row = tid / 4, chunk = tid % 4) reads ONE
// uint32 (8 packed E2M1 = columns 8 chunk .. 8 chunk + 7 of the stage) and ONE E4M3 byte (block 2 kt + chunk / 2:
// a 16-group never straddles a chunk), so no per-K-block scale bookkeeping is needed at all.
// Requirements (validated by qw4_nvfp4_dispatch.cpp): D, I multiples of 64; packed weights / tensor scales 4-byte
// aligned (row stride K / 2 is a multiple of 32 B); A sources (x, h) 16-byte aligned; outputs 4-byte aligned.

#include "qw4_nvfp4_dispatch.hpp"

#include "qw4_common.cuh"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>

namespace stator::qwen4::detail {

// ===============================================================================================================
// Non-ftz IEEE RN primitives (inline PTX is immune to --use_fast_math / --ftz=true).
// ===============================================================================================================
__device__ __forceinline__ float qw4nm_mul_rn(float a, float b) {
    float d;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}

// E2M1 code -> exact FP32 (== qw4n_e2m1_to_f32 in qw4_nvfp4_exact.cu; pure bit construction, flag independent).
__device__ __forceinline__ float qw4nm_e2m1_to_f32(uint32_t c) {
    const uint32_t m    = c & 7u;
    const uint32_t mag  = (m < 2u) ? (m == 1u ? 0x3F000000u : 0u) : (((126u + (m >> 1)) << 23) | ((m & 1u) << 22));
    const uint32_t sign = (m != 0u) ? ((c & 8u) << 28) : 0u;
    return __uint_as_float(mag | sign);
}

// One nibble times the decoded block scale -> BF16 bits (exact: <= 6 significant bits, never subnormal).
__device__ __forceinline__ uint32_t qw4nm_nib_bf16(uint32_t nib, float s) {
    return __float_as_uint(qw4nm_mul_rn(qw4nm_e2m1_to_f32(nib & 0xFu), s)) >> 16;
}

// 8 packed E2M1 (one uint32, element j = nibble j, low nibble first) x one E4M3 scale -> 8 BF16 in a uint4
// (element 2i = low half of word i, the qw4_unpack8 / smem tile order).
__device__ __forceinline__ uint4 qw4nm_dequant8(uint32_t packed, uint32_t sbyte) {
    const float s = qw4_e4m3_to_f32(sbyte & 0xFFu);
    uint4       o;
    o.x = qw4nm_nib_bf16(packed, s) | (qw4nm_nib_bf16(packed >> 4, s) << 16);
    o.y = qw4nm_nib_bf16(packed >> 8, s) | (qw4nm_nib_bf16(packed >> 12, s) << 16);
    o.z = qw4nm_nib_bf16(packed >> 16, s) | (qw4nm_nib_bf16(packed >> 20, s) << 16);
    o.w = qw4nm_nib_bf16(packed >> 24, s) | (qw4nm_nib_bf16(packed >> 28, s) << 16);
    return o;
}

__device__ __forceinline__ uint32_t qw4nm_ld32(const uint16_t* p) {
    return *reinterpret_cast<const uint32_t*>(p);
}

__device__ __forceinline__ void qw4nm_mma_bf16_16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, "
                 "{%8, %9}, {%0, %1, %2, %3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// ===============================================================================================================
// Routed-expert grouping: count -> scan (offsets + tile list) -> scatter (pairs grouped by expert).
// ===============================================================================================================
__global__ void qw4_nvfp4_moe_count(const int32_t* ids, uint32_t n_pairs, uint32_t n_experts, uint32_t* counts, uint16_t* y, uint32_t d_model) {
    const uint32_t pi = blockIdx.x * blockDim.x + threadIdx.x;
    if (pi >= n_pairs) {
        return;
    }
    const int32_t e = ids[pi];
    if (e >= 0 && uint32_t(e) < n_experts) {
        atomicAdd(&counts[uint32_t(e)], 1u);
    } else {
        // Invalid expert id: this pair contributes exactly 0 to the combine (deterministic, never garbage).
        uint16_t* yr = y + uint64_t(pi) * d_model;
        for (uint32_t d = 0u; d < d_model; ++d) {
            yr[d] = 0u;
        }
    }
}

// Single thread (E <= 1024, tiles <= max_tiles): exclusive prefix + tile list in ascending expert order.
// Picks BM = 32 when try_bm32 != 0 and actual BM = 32 tiles fit within max_tiles (signalled via bit 31 of
// n_tiles[0]), otherwise falls back to BM = 64 so tile_e / tile_m0 never overflow nvfp4_group_ws_bytes.
__global__ void qw4_nvfp4_moe_scan(const uint32_t* counts, uint32_t n_experts, uint32_t max_tiles, uint32_t try_bm32, uint32_t* offsets, uint32_t* n_tiles, uint32_t* tile_e, uint32_t* tile_m0) {
    if (threadIdx.x != 0u || blockIdx.x != 0u) {
        return;
    }
    uint32_t tile_m = 64u;
    if (try_bm32 != 0u) {
        uint32_t t32 = 0u;
        for (uint32_t e = 0u; e < n_experts; ++e) {
            const uint32_t c = counts[e];
            t32 += (c + 31u) >> 5;
        }
        if (t32 <= max_tiles) {
            tile_m = 32u;
        }
    }
    uint32_t off = 0u;
    uint32_t t   = 0u;
    for (uint32_t e = 0u; e < n_experts; ++e) {
        const uint32_t c = counts[e];
        offsets[e]       = off;
        for (uint32_t m0 = 0u; m0 < c; m0 += tile_m) {
            tile_e[t]  = e;
            tile_m0[t] = m0;
            ++t;
        }
        off += c;
    }
    offsets[n_experts] = off;
    n_tiles[0]         = (tile_m == 32u) ? (t | 0x80000000u) : t;
}

__global__ void qw4_nvfp4_moe_scatter(const int32_t* ids, uint32_t n_pairs, uint32_t n_experts, const uint32_t* offsets, uint32_t* cursor, uint32_t* perm) {
    const uint32_t pi = blockIdx.x * blockDim.x + threadIdx.x;
    if (pi >= n_pairs) {
        return;
    }
    const int32_t e = ids[pi];
    if (e >= 0 && uint32_t(e) < n_experts) {
        const uint32_t slot = atomicAdd(&cursor[uint32_t(e)], 1u);
        perm[offsets[uint32_t(e)] + slot] = pi;
    }
}

// ===============================================================================================================
// qw4_nvfp4_moe_mma<kGateUp>: expert-grouped NVFP4 W4A16 GEMM tile on mma.sync m16n8k16 BF16.
//   A rows are gathered per pair (gate_up: x[pair / top_k], down: h[pair]); B = packed E2M1 rows of expert e
//   dequantised losslessly with their block-16 E4M3 scale; accumulators hold the UNSCALED W . a, multiplied by
//   s_tensor[e] in the epilogue.
// ===============================================================================================================
struct Qw4Nvfp4MmaParams {
    uint32_t top_k;
    uint32_t k_dim;    // reduction dim: D (gate_up) | I (down)
    uint32_t n_dim;    // output dim:    I (gate_up) | D (down)
    uint32_t a_stride; // elements between gathered A rows: D (x) | I (h)
};

inline constexpr uint32_t kQw4NvBM     = ::stator::qwen4::nvfp4::kNvfp4MoeTileM;
inline constexpr uint32_t kQw4NvBN     = ::stator::qwen4::nvfp4::kNvfp4MoeTileN;
inline constexpr uint32_t kQw4NvBK     = ::stator::qwen4::nvfp4::kNvfp4MoeTileK;
inline constexpr uint32_t kQw4NvLDS    = kQw4NvBK + 8u; // padded smem row (80 B): conflict-free fragment loads
inline constexpr uint32_t kQw4NvNoPair = 0xFFFFFFFFu;

static_assert(kQw4NvBM == 64u && kQw4NvBN == 64u && kQw4NvBK == 32u, "loader mapping assumes 64 x 64 x 32 tiles");

template <bool kGateUp, uint32_t kBM>
__device__ __forceinline__ void qw4_nvfp4_moe_mma_impl(const uint16_t* asrc, const uint8_t* w0, const uint8_t* sb0,
                                                       const float* st0, const uint8_t* w1, const uint8_t* sb1,
                                                       const float* st1, const uint32_t* offsets,
                                                       const uint32_t* n_tiles, const uint32_t* tile_e,
                                                       const uint32_t* tile_m0, const uint32_t* perm,
                                                       const uint16_t* wts, uint16_t* out, Qw4Nvfp4MmaParams p) {
    static_assert(kBM == 32u || kBM == 64u, "BM must be 32 or 64");
    constexpr uint32_t BM       = kBM;
    constexpr uint32_t BN       = kQw4NvBN;
    constexpr uint32_t BK       = kQw4NvBK;
    constexpr uint32_t LDS      = kQw4NvLDS;
    constexpr uint32_t NB       = kGateUp ? 2u : 1u;
    constexpr uint32_t kBChunks = (kBM == 32u) ? 2u : 1u;

    const uint32_t nt_raw  = n_tiles[0];
    const bool     is_bm32 = (nt_raw & 0x80000000u) != 0u;
    if constexpr (kBM == 32u) {
        if (!is_bm32) {
            return;
        }
    } else {
        if (is_bm32) {
            return;
        }
    }
    const uint32_t tile = blockIdx.y;
    const uint32_t nt   = nt_raw & 0x7FFFFFFFu;
    if (tile >= nt) {
        return; // block-uniform
    }

    __shared__ __align__(16) uint16_t sa[BM * LDS];
    __shared__ __align__(16) uint16_t sb[NB][BN * LDS];
    __shared__ uint32_t spair[BM];

    const uint32_t e    = tile_e[tile];
    const uint32_t m0   = tile_m0[tile];
    const uint32_t g0   = offsets[e];
    const uint32_t cnt  = offsets[e + 1u] - g0;
    const uint32_t n0   = blockIdx.x * BN;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wm   = (kBM == 32u) ? 0u : (warp & 1u);
    const uint32_t wn   = (kBM == 32u) ? warp : (warp >> 1u);
    const uint32_t gid  = lane >> 2;
    const uint32_t tig  = lane & 3u;

    if (tid < BM) {
        spair[tid] = (m0 + tid < cnt) ? perm[g0 + m0 + tid] : kQw4NvNoPair;
    }
    __syncthreads();

    // Loader mapping: thread -> (row = tid / 4, 8-element chunk = tid % 4) of the BM x 32 A tile;
    // B tile is always 64 x 32 (BM=64: 1 chunk/thread, BM=32: 2 chunks/thread at lrow and lrow + 32).
    const uint32_t  lrow     = tid >> 2;
    const uint32_t  lch      = tid & 3u;
    const uint32_t  lp       = spair[lrow];
    const bool      a_ok     = lp != kQw4NvNoPair;
    const uint64_t  arow_idx = a_ok ? (kGateUp ? uint64_t(lp / p.top_k) : uint64_t(lp)) : 0u;
    const uint16_t* arow     = asrc + arow_idx * p.a_stride + lch * 8u;
    const uint64_t  brow_idx = uint64_t(e) * p.n_dim + n0 + lrow;
    const uint64_t  wrow0    = brow_idx * uint64_t(p.k_dim >> 1) + lch * 4u;
    const uint64_t  sbrow0   = brow_idx * uint64_t(p.k_dim >> 4) + (lch >> 1);
    const uint64_t  wstr32   = 32ull * uint64_t(p.k_dim >> 1);
    const uint64_t  sstr32   = 32ull * uint64_t(p.k_dim >> 4);
    // Operand b (< NB) row pointers; slot 1 aliases slot 0 for the single-operand down GEMM.
    const uint8_t* const brow[2] = {w0 + wrow0, (kGateUp ? w1 : w0) + wrow0};
    const uint8_t* const bscl[2] = {sb0 + sbrow0, (kGateUp ? sb1 : sb0) + sbrow0};

    float acc[NB][2][2][4];
#pragma unroll
    for (uint32_t b = 0u; b < NB; ++b) {
#pragma unroll
        for (uint32_t mt = 0u; mt < 2u; ++mt) {
#pragma unroll
            for (uint32_t nt_i = 0u; nt_i < 2u; ++nt_i) {
#pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    acc[b][mt][nt_i][i] = 0.0f;
                }
            }
        }
    }

    // Register prefetch of k-tile 0.
    uint4    ra = a_ok ? __ldg(reinterpret_cast<const uint4*>(arow)) : make_uint4(0u, 0u, 0u, 0u);
    uint32_t rw[kBChunks][NB];
    uint32_t rs[kBChunks][NB];
#pragma unroll
    for (uint32_t bc = 0u; bc < kBChunks; ++bc) {
        const uint64_t woff = bc * wstr32;
        const uint64_t soff = bc * sstr32;
#pragma unroll
        for (uint32_t b = 0u; b < NB; ++b) {
            rw[bc][b] = __ldg(reinterpret_cast<const uint32_t*>(brow[b] + woff));
            rs[bc][b] = __ldg(bscl[b] + soff);
        }
    }

    const uint32_t nk = p.k_dim / BK;
    for (uint32_t kt = 0u; kt < nk; ++kt) {
        // Stage the prefetched tile (B dequantised losslessly to BF16).
        *reinterpret_cast<uint4*>(&sa[lrow * LDS + lch * 8u]) = ra;
#pragma unroll
        for (uint32_t bc = 0u; bc < kBChunks; ++bc) {
            const uint32_t brow_local = lrow + bc * 32u;
#pragma unroll
            for (uint32_t b = 0u; b < NB; ++b) {
                *reinterpret_cast<uint4*>(&sb[b][brow_local * LDS + lch * 8u]) = qw4nm_dequant8(rw[bc][b], rs[bc][b]);
            }
        }
        __syncthreads();

        // Prefetch the next k-tile while this one is consumed.
        if (kt + 1u < nk) {
            const uint32_t k1 = (kt + 1u) * BK;
            ra = a_ok ? __ldg(reinterpret_cast<const uint4*>(arow + k1)) : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
            for (uint32_t bc = 0u; bc < kBChunks; ++bc) {
                const uint64_t woff = bc * wstr32 + (k1 >> 1);
                const uint64_t soff = bc * sstr32 + (k1 >> 4);
#pragma unroll
                for (uint32_t b = 0u; b < NB; ++b) {
                    rw[bc][b] = __ldg(reinterpret_cast<const uint32_t*>(brow[b] + woff));
                    rs[bc][b] = __ldg(bscl[b] + soff);
                }
            }
        }

#pragma unroll
        for (uint32_t ks = 0u; ks < BK / 16u; ++ks) {
            const uint32_t kc = ks * 16u + tig * 2u;
            uint32_t       af[2][4];
#pragma unroll
            for (uint32_t mt = 0u; mt < 2u; ++mt) {
                const uint32_t r = wm * 32u + mt * 16u + gid;
                af[mt][0] = qw4nm_ld32(&sa[r * LDS + kc]);
                af[mt][1] = qw4nm_ld32(&sa[(r + 8u) * LDS + kc]);
                af[mt][2] = qw4nm_ld32(&sa[r * LDS + kc + 8u]);
                af[mt][3] = qw4nm_ld32(&sa[(r + 8u) * LDS + kc + 8u]);
            }
#pragma unroll
            for (uint32_t b = 0u; b < NB; ++b) {
#pragma unroll
                for (uint32_t nt_i = 0u; nt_i < 2u; ++nt_i) {
                    const uint32_t c  = wn * 16u + nt_i * 8u + gid;
                    const uint32_t b0 = qw4nm_ld32(&sb[b][c * LDS + kc]);
                    const uint32_t b1 = qw4nm_ld32(&sb[b][c * LDS + kc + 8u]);
#pragma unroll
                    for (uint32_t mt = 0u; mt < 2u; ++mt) {
                        qw4nm_mma_bf16_16816(acc[b][mt][nt_i], af[mt], b0, b1);
                    }
                }
            }
        }
        __syncthreads(); // smem stage is overwritten next iteration
    }

    // Epilogue: accumulator (half hf) covers local row gid + 8 hf, columns 2 tig, 2 tig + 1.
    const float                  sv0    = __ldg(&st0[e]);
    [[maybe_unused]] const float sv1    = kGateUp ? __ldg(&st1[e]) : sv0; // st1 is never read by the down GEMM
    const uint32_t               n_base = n0 + wn * 16u + tig * 2u;
#pragma unroll
    for (uint32_t mt = 0u; mt < 2u; ++mt) {
#pragma unroll
        for (uint32_t hf = 0u; hf < 2u; ++hf) {
            const uint32_t lr   = wm * 32u + mt * 16u + gid + hf * 8u;
            const uint32_t pair = spair[lr];
            if (pair == kQw4NvNoPair) {
                continue;
            }
            uint16_t* const              out_row = out + uint64_t(pair) * p.n_dim + n_base;
            [[maybe_unused]] const float wk      = kGateUp ? 0.0f : qw4_bf2f(__ldg(&wts[pair]));
#pragma unroll
            for (uint32_t nt_i = 0u; nt_i < 2u; ++nt_i) {
                uint32_t packed;
                if constexpr (kGateUp) {
                    uint32_t hb[2];
#pragma unroll
                    for (uint32_t j = 0u; j < 2u; ++j) {
                        const float g = qw4_rA(qw4nm_mul_rn(acc[0][mt][nt_i][hf * 2u + j], sv0));
                        const float u = qw4_rA(qw4nm_mul_rn(acc[NB - 1u][mt][nt_i][hf * 2u + j], sv1));
                        hb[j] = qw4_f2bf(qw4nm_mul_rn(qw4_rA(qw4_silu(g)), u));
                    }
                    packed = hb[0] | (hb[1] << 16);
                } else {
                    uint32_t yb[2];
#pragma unroll
                    for (uint32_t j = 0u; j < 2u; ++j) {
                        const float d = qw4_rA(qw4nm_mul_rn(acc[0][mt][nt_i][hf * 2u + j], sv0));
                        yb[j] = qw4_f2bf(qw4nm_mul_rn(d, wk));
                    }
                    packed = yb[0] | (yb[1] << 16);
                }
                *reinterpret_cast<uint32_t*>(out_row + nt_i * 8u) = packed;
            }
        }
    }
}

template <bool kGateUp>
__launch_bounds__(128)
__global__ void qw4_nvfp4_moe_mma_bm32(const uint16_t* asrc, const uint8_t* w0, const uint8_t* sb0, const float* st0, const uint8_t* w1, const uint8_t* sb1, const float* st1, const uint32_t* offsets, const uint32_t* n_tiles, const uint32_t* tile_e, const uint32_t* tile_m0, const uint32_t* perm, const uint16_t* wts, uint16_t* out, Qw4Nvfp4MmaParams p) {
    qw4_nvfp4_moe_mma_impl<kGateUp, 32u>(asrc, w0, sb0, st0, w1, sb1, st1, offsets, n_tiles, tile_e, tile_m0, perm,
                                         wts, out, p);
}

template <bool kGateUp>
__launch_bounds__(256)
__global__ void qw4_nvfp4_moe_mma_bm64(const uint16_t* asrc, const uint8_t* w0, const uint8_t* sb0, const float* st0, const uint8_t* w1, const uint8_t* sb1, const float* st1, const uint32_t* offsets, const uint32_t* n_tiles, const uint32_t* tile_e, const uint32_t* tile_m0, const uint32_t* perm, const uint16_t* wts, uint16_t* out, Qw4Nvfp4MmaParams p) {
    qw4_nvfp4_moe_mma_impl<kGateUp, 64u>(asrc, w0, sb0, st0, w1, sb1, st1, offsets, n_tiles, tile_e, tile_m0, perm,
                                         wts, out, p);
}

} // namespace stator::qwen4::detail

// ===============================================================================================================
// Host launcher (declared in qw4_nvfp4_dispatch.hpp; arguments validated by qw4_nvfp4_dispatch.cpp)
// ===============================================================================================================
namespace stator::qwen4::nvfp4::detail {

namespace q4 = ::stator::qwen4::detail;

namespace {

inline cudaStream_t as_stream(void* s) noexcept {
    return static_cast<cudaStream_t>(s);
}

Status cuda_status(cudaError_t e, const char* what) {
    return Status::Err(ErrorCode::CudaError, std::string(what) + ": " + cudaGetErrorString(e));
}

Status last_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? Status::Ok() : cuda_status(e, what);
}

} // namespace

Status launch_nvfp4_moe_experts_mma(void* stream, const Nvfp4GroupLaunch& m) {
    const cudaStream_t  st  = as_stream(stream);
    const Nvfp4WsLayout L   = nvfp4_ws_layout(m.rows, m.top_k, m.n_experts);
    const uint64_t      P64 = uint64_t(m.rows) * m.top_k;
    const uint32_t      P   = m.rows * m.top_k;
    uint32_t*           wsw = static_cast<uint32_t*>(m.ws);

    // counts + cursor are contiguous (words [0, 2E)): one memset (graph-capturable memset node).
    {
        const cudaError_t ce = cudaMemsetAsync(wsw + L.counts, 0, uint64_t(2u) * m.n_experts * 4u, st);
        if (ce != cudaSuccess) {
            return cuda_status(ce, "nvfp4_moe_mma: cudaMemsetAsync(counts)");
        }
    }
    const uint32_t pb = q4::qw4_ceil_div(P, 256u);
    q4::qw4_nvfp4_moe_count<<<dim3(pb), dim3(256), 0, st>>>(m.ids, P, m.n_experts, wsw + L.counts, m.y, m.d_model);
    {
        const Status s = last_launch("qw4_nvfp4_moe_count");
        if (!s.ok()) {
            return s;
        }
    }
    const uint64_t a_max       = P64 < uint64_t(m.n_experts) ? P64 : uint64_t(m.n_experts);
    const uint64_t worst_bm32  = (P64 == 0ull) ? 0ull : a_max + (P64 - a_max) / 32ull;
    const bool     always_bm32 = worst_bm32 <= uint64_t(L.max_tiles);
    const bool     try_bm32    = always_bm32 || (P64 <= uint64_t(m.n_experts) * 48ull);
    q4::qw4_nvfp4_moe_scan<<<dim3(1), dim3(32), 0, st>>>(wsw + L.counts, m.n_experts, L.max_tiles,
                                                         try_bm32 ? 1u : 0u, wsw + L.offsets, wsw + L.n_tiles,
                                                         wsw + L.tile_e, wsw + L.tile_m0);
    {
        const Status s = last_launch("qw4_nvfp4_moe_scan");
        if (!s.ok()) {
            return s;
        }
    }
    q4::qw4_nvfp4_moe_scatter<<<dim3(pb), dim3(256), 0, st>>>(m.ids, P, m.n_experts, wsw + L.offsets, wsw + L.cursor,
                                                              wsw + L.perm);
    {
        const Status s = last_launch("qw4_nvfp4_moe_scatter");
        if (!s.ok()) {
            return s;
        }
    }

    q4::Qw4Nvfp4MmaParams gp{};
    gp.top_k    = m.top_k;
    gp.k_dim    = m.d_model;
    gp.n_dim    = m.d_ff;
    gp.a_stride = m.d_model;
    if (try_bm32) {
        q4::qw4_nvfp4_moe_mma_bm32<true><<<dim3(m.d_ff / kNvfp4MoeTileN, L.max_tiles), dim3(128), 0, st>>>(
            m.x, m.w.w_gate, m.w.sb_gate, m.w.st_gate, m.w.w_up, m.w.sb_up, m.w.st_up, wsw + L.offsets, wsw + L.n_tiles,
            wsw + L.tile_e, wsw + L.tile_m0, wsw + L.perm, m.weights, m.h, gp);
        const Status s = last_launch("qw4_nvfp4_moe_mma_bm32<gate_up>");
        if (!s.ok()) {
            return s;
        }
    }
    if (!always_bm32) {
        q4::qw4_nvfp4_moe_mma_bm64<true><<<dim3(m.d_ff / kNvfp4MoeTileN, L.max_tiles), dim3(256), 0, st>>>(
            m.x, m.w.w_gate, m.w.sb_gate, m.w.st_gate, m.w.w_up, m.w.sb_up, m.w.st_up, wsw + L.offsets, wsw + L.n_tiles,
            wsw + L.tile_e, wsw + L.tile_m0, wsw + L.perm, m.weights, m.h, gp);
        const Status s = last_launch("qw4_nvfp4_moe_mma_bm64<gate_up>");
        if (!s.ok()) {
            return s;
        }
    }

    q4::Qw4Nvfp4MmaParams dp{};
    dp.top_k    = m.top_k;
    dp.k_dim    = m.d_ff;
    dp.n_dim    = m.d_model;
    dp.a_stride = m.d_ff;
    if (try_bm32) {
        q4::qw4_nvfp4_moe_mma_bm32<false><<<dim3(m.d_model / kNvfp4MoeTileN, L.max_tiles), dim3(128), 0, st>>>(
            m.h, m.w.w_down, m.w.sb_down, m.w.st_down, nullptr, nullptr, nullptr, wsw + L.offsets, wsw + L.n_tiles,
            wsw + L.tile_e, wsw + L.tile_m0, wsw + L.perm, m.weights, m.y, dp);
        const Status s = last_launch("qw4_nvfp4_moe_mma_bm32<down>");
        if (!s.ok()) {
            return s;
        }
    }
    if (!always_bm32) {
        q4::qw4_nvfp4_moe_mma_bm64<false><<<dim3(m.d_model / kNvfp4MoeTileN, L.max_tiles), dim3(256), 0, st>>>(
            m.h, m.w.w_down, m.w.sb_down, m.w.st_down, nullptr, nullptr, nullptr, wsw + L.offsets, wsw + L.n_tiles,
            wsw + L.tile_e, wsw + L.tile_m0, wsw + L.perm, m.weights, m.y, dp);
        return last_launch("qw4_nvfp4_moe_mma_bm64<down>");
    }
    return Status::Ok();
}

} // namespace stator::qwen4::nvfp4::detail
