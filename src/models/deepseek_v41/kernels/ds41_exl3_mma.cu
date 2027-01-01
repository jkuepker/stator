// src/models/deepseek_v41/kernels/ds41_exl3_mma.cu — DeepSeek-V4.1-Flash-1214 EXL3 v3 `mul1` PREFILL GEMM on sm_121a
// warp-level tensor cores. No tcgen05 / TMEM (GB10 = SM121). Fast-math TU (`*_mma.cu`): every op whose rounding
// matters here is an explicit __fadd_rn / __fsub_rn / __fmul_rn or happens inside the tensor core / cvt instructions.
//
//   C[m, n] = sum_k A[m, k] * Wq[expert][k, n]       A: pre-rotated activations, C: rotated domain (or fused postrot)
//
// v1 (wave 1) CTA = 256 threads (8 warps) on a BM = 64 (rows) x BN = 128 (cols = ONE Hadamard block = the 8
// consecutive nt tiles of a k-tile row, 640 / 768 / 1280 / 1536 B = whole 128 B lines). Warp w owns EXL3 column
// tile nt = 8 blockIdx.x + w for all 64 rows (4 m16 tiles x 2 n8 halves = 32 FP32 accumulators): every weight tile
// is decoded exactly ONCE per CTA (decode is the ALU bottleneck; a 2 (M) x 4 (N) warp grid would decode each tile
// twice), and A fragments come from SMEM via ldmatrix.x4 (1 instruction per m16 tile).
//   * A: staged per 128-byte K chunk (64 k FP16 / 128 k FP8) in SMEM rows of 144 B (conflict-free ldmatrix), double
//     buffered with 16-byte `cp.async.cg` (rows past the tile's valid count zero-filled via src-size 0).
//   * B: ZERO SMEM. Each lane fetches only the 2 (K2 = 5, 6) or 3 (K2 = 10, 12) words holding its eight 16-bit states
//     (register-prefetched one chunk ahead) and decodes `mul1` straight into B fragments (contract §1.3 stream order
//     == PTX m16n8k16 B layout: half2 h[0], h[1] = {b0, b1} of columns 0..7, h[2], h[3] = columns 8..15).
//   * FP8 (default; sm_89+; STATOR_NO_DS41_FP8_MMA=1 -> FP16): mma.sync.m16n8k32.row.col.f32.e4m3.e4m3.f32 over two
//     k-tiles. B: b0 = e4m3x2(h[0]) | e4m3x2(h[1]) << 16 of k-tile kt, b1 = same of kt + 1, i.e. byte 4 t + j of b0
//     holds k = pi(4 t + j) = 2 t + (j & 1) + 8 (j >> 1). A rows are stored with every 16-element k-tile in that
//     SAME permuted byte order (launch_fp8_rows), so a0..a3 (ldmatrix) pair with b0 / b1 element-for-element:
//     sum_u A[pi(u)] B[pi(u)] == A . B — zero shuffles / byte-perms in the inner loop (verified by a 32-lane Python
//     simulation of the PTX fragment layouts). Per-row scale s_r = amax_r / 448 (weights |w| <= 3.46 need none);
//     acc * s_r in the epilogue. Expected error vs FP16: rel_l2 ~3.8 %, cos ~0.9993 per GEMM (E4M3 3-bit mantissa).
//   * Epilogue: raw F32 C, or (svh != nullptr) fused postrot: the 64 x 128 tile goes through SMEM in two 32-row
//     sweeps, each warp runs FWHT_128 * svh[expert] on 4 rows and stores BF16 / F32 (+ accum) directly.
// Wave 2A: ds41_exl3_moe_prerot_fp8_kernel fuses the MoE prerot(suh1 / suh3) with the per-row E4M3 quantisation
// (shared device helpers with ds41_exl3_fp8_rows_kernel => identical bytes); mma_fp8_available() also checks that
// the FP8 GEMM was compiled for an sm_89+ target.
// Wave 2C grouped mode (exl3_grouped_linear, e.g. wo_a): num_groups != 0 -> tile id = g * tiles_m + tm, per-group
// trellis / svh picked from a by-value pointer table, A of group g at a + g * rows * 2k, C written row-major
// [rows, G, n] (ldc = G * n, column offset g * n). Same arithmetic per tile => bitwise == per-group exl3_linear.
// Grouped MoE: tiles[0] = count, then (expert, start, count <= BM) records from the deterministic bucketing kernel in
// ds41_exl3_exact.cu; A / C rows [start, start + count) are contiguous (buffers sorted by expert).

#include "dsv41_kernels.hpp"
#include "dsv41_w8_plan.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>

namespace stator::deepseek_v41::kernels::detail::exl3 {

// Per-group weight pointers for exl3_grouped_linear, passed BY VALUE in kernel arguments (no device pointer table,
// CUDA-graph safe). Defined identically in ds41_exl3_exact.cu.
struct Exl3GroupPtrs {
    const uint32_t* trellis[8];
    const __half*   suh[8];
    const __half*   svh[8];
};

// Host launchers (declared identically in ds41_exl3_exact.cu).
// Wave 2C grouped prefill: group g's prepared A rows ([rows] rows of 2k bytes, F16 or [scale | .. | e4m3]) live at
// a + g * rows * 2k; y_bf16[r, g, n] (row-major, row stride num_groups * n) = postrot(A_g @ Wq_g, svh_g), BF16.
cudaError_t launch_mma_gemm_grouped(cudaStream_t s, uint32_t k2, uint32_t fp8, const Exl3GroupPtrs& ptrs,
                                    uint32_t num_groups, uint32_t k, uint32_t n, const void* a, uint32_t rows,
                                    void* y_bf16);
// x_bf16 [rows, num_groups, k] row-major -> group-major FP8 rows (g * rows + r) of 2k bytes, prerot with suh_g
// (bytes identical to launch_fp8_rows on the de-interleaved group slice). Requires k <= max_k.
cudaError_t launch_grouped_prerot_fp8(cudaStream_t s, const uint16_t* x_bf16, const Exl3GroupPtrs& ptrs,
                                      uint32_t num_groups, uint32_t rows, uint32_t k, void* buf);
cudaError_t launch_mma_gemm(cudaStream_t s, uint32_t k2, uint32_t fp8, const uint32_t* trellis,
                            uint64_t expert_stride_words, uint32_t k, uint32_t n, const void* a, uint32_t m_rows,
                            const int32_t* tiles, uint32_t max_tiles, const __half* svh, void* c, uint32_t c_f32,
                            uint32_t c_accum);
cudaError_t launch_fp8_rows(cudaStream_t s, void* buf, uint32_t rows, uint32_t k, const uint16_t* x_bf16,
                            const __half* suh);
cudaError_t launch_moe_prerot_fp8(cudaStream_t s, const uint16_t* x_bf16, const int32_t* ids,
                                  const int32_t* pair_of_buf, uint32_t nbuf, uint32_t top_k, uint32_t num_experts,
                                  uint32_t k, const __half* suh1, const __half* suh3, void* xa, void* xb);
bool     mma_fp8_available() noexcept;
uint32_t mma_fp8_max_k() noexcept;
uint32_t mma_tile_rows() noexcept;

namespace mma {

inline constexpr uint32_t kFullMask    = 0xffffffffu;
inline constexpr uint32_t kBM          = 64u;
inline constexpr uint32_t kBN          = 128u;
inline constexpr uint32_t kWarps       = 8u;
inline constexpr uint32_t kThreads     = kWarps * 32u;
inline constexpr uint32_t kChunkBytes  = 128u;                 // A bytes per row per pipeline stage
inline constexpr uint32_t kARowBytes   = kChunkBytes + 16u;    // 144 B SMEM row (16 B aligned, conflict-free)
inline constexpr uint32_t kStageBytes  = kBM * kARowBytes;     // 9216 B
inline constexpr uint32_t kSmemBytes   = 2u * kStageBytes;     // 18432 B (double buffer)
inline constexpr uint32_t kASegs       = (kBM * kChunkBytes / 16u) / kThreads;  // cp.async segments per thread
inline constexpr uint32_t kSweepRows   = 32u;
inline constexpr uint32_t kCStride     = kBN + 4u;             // floats per epilogue SMEM row
inline constexpr uint32_t kMaxGridY    = 65535u;
inline constexpr uint32_t kMul1Mult    = 0x83DCD12Du;
inline constexpr uint32_t kMul1Scale   = 0x1EEE1EEEu;
inline constexpr uint32_t kMul1Bias    = 0xC931C931u;
inline constexpr float    kInvSqrt128  = 0.08838834764831845f;
inline constexpr uint32_t kFp8MaxK     = 16384u;               // SMEM row staging of the quantiser (32 KiB F16)
inline constexpr float    kE4m3Max     = 448.0f;

static_assert(kASegs * kThreads * 16u == kBM * kChunkBytes, "A staging must cover the BM x 128 B chunk exactly");
static_assert(kBN == kWarps * 16u, "one EXL3 column tile per warp");
static_assert(kSweepRows * kCStride * 4u <= kSmemBytes, "epilogue sweep fits in the A staging buffer");
static_assert((kARowBytes % 16u) == 0u, "16-byte aligned SMEM rows (cp.async / ldmatrix)");

struct MmaGemmArgs {
    const uint32_t* trellis;
    uint64_t        expert_stride_words;
    const uint8_t*  a;        // row r at a + r * 2k bytes
    const int32_t*  tiles;
    const __half*   svh;      // nullptr: raw F32 C
    void*           c;
    uint32_t        k;
    uint32_t        n;
    uint32_t        m_rows;
    uint32_t        c_f32;
    uint32_t        c_accum;
    uint32_t        ldc;          // C row stride in elements (n, or num_groups * n in grouped mode)
    uint32_t        num_groups;   // 0: single / expert-tiled mode; 1..8: grouped mode (Wave 2C)
    uint32_t        tiles_m;      // grouped: 64-row tiles per group; tile id = g * tiles_m + tm
    Exl3GroupPtrs   grp;          // grouped: per-group trellis / svh (A of group g at a + g * m_rows * 2k bytes,
                                  // C of group g at column offset g * n of every C row)
    uint32_t        skip_tail;    // Wave 8: no tensor-core work for m16 row groups >= cnt (their C is never stored)
};

// arr[g] for a runtime g without dynamic indexing into the kernel parameter struct (no local-memory copy).
template <typename T>
__device__ __forceinline__ T mma_grp_pick(const T (&arr)[8], uint32_t g) {
    T v = arr[0];
#pragma unroll
    for (uint32_t i = 1u; i < 8u; ++i) {
        v = (i == g) ? arr[i] : v;
    }
    return v;
}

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

// b[0], b[1] = B fragment (half2) of n-columns 0..7; b[2], b[3] = n-columns 8..15.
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

// Words of `kts` consecutive k-tiles (kt0 ..) of this lane's column tile.
template <uint32_t K2, uint32_t KTS>
__device__ __forceinline__ void mma_load_words(const uint32_t* tcol, uint32_t kt0, uint64_t kt_step, const MmaLane& lc,
                                               uint32_t (&w)[KTS][3]) {
#pragma unroll
    for (uint32_t kk = 0u; kk < KTS; ++kk) {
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

// half2 (low = even k) -> e4m3x2 (low byte = low half), RN, saturating to +-448.
__device__ __forceinline__ uint32_t mma_e4m3x2(uint32_t h2) {
    __half2_raw r;
    r.x = static_cast<unsigned short>(h2 & 0xFFFFu);
    r.y = static_cast<unsigned short>(h2 >> 16);
    return uint32_t(__nv_cvt_halfraw2_to_fp8x2(r, __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ uint32_t mma_pack_e4m3x4(uint32_t lo_h2, uint32_t hi_h2) {
    return mma_e4m3x2(lo_h2) | (mma_e4m3x2(hi_h2) << 16);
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

// Stage A bytes [cb, cb + 128) of rows 0..BM of the tile (row stride a_stride) into SMEM; rows >= cnt zero-filled.
__device__ __forceinline__ void mma_stage_a(uint8_t* dst, const uint8_t* a0, uint64_t a_stride, uint32_t cnt,
                                            uint32_t cb, uint32_t tid) {
#pragma unroll
    for (uint32_t i = 0u; i < kASegs; ++i) {
        const uint32_t seg = tid + i * kThreads;
        const uint32_t row = seg >> 3;
        const uint32_t cs  = seg & 7u;
        const bool     ok  = row < cnt;
        const uint8_t* src = ok ? (a0 + uint64_t(row) * a_stride + cb + cs * 16u) : a0;
        mma_cp_async16(dst + row * kARowBytes + cs * 16u, src, ok);
    }
}

// A fragment {a0, a1, a2, a3} of rows [16 mi, 16 mi + 16) x bytes [kb, kb + 32) of a staged chunk. Identical register
// layout for m16n8k16 (.f16: 16 k) and m16n8k32 (.e4m3: 32 k): reg0 = (row g, bytes 4t..), reg1 = (g + 8, 4t..),
// reg2 = (g, 16 + 4t..), reg3 = (g + 8, 16 + 4t..).
__device__ __forceinline__ void mma_load_a(const uint8_t* stage, uint32_t mi, uint32_t kb, uint32_t lane,
                                           uint32_t (&a)[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    const uint8_t* p    = stage + (mi * 16u + (lane & 15u)) * kARowBytes + kb + (lane >> 4) * 16u;
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                 : "r"(addr));
#else
    const uint8_t* r0 = stage + (mi * 16u + (lane >> 2)) * kARowBytes + kb + 4u * (lane & 3u);
    const uint8_t* r8 = r0 + 8u * kARowBytes;
    a[0]              = *reinterpret_cast<const uint32_t*>(r0);
    a[1]              = *reinterpret_cast<const uint32_t*>(r8);
    a[2]              = *reinterpret_cast<const uint32_t*>(r0 + 16);
    a[3]              = *reinterpret_cast<const uint32_t*>(r8 + 16);
#endif
}

// D = A (16x16, row) * B (16x8, col) + D, FP16 inputs, FP32 accumulate.
__device__ __forceinline__ void mma_f16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, "
                 "{%8, %9}, {%0, %1, %2, %3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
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
            const uint32_t la = (row & 7u) * 4u + ((kk & 7u) >> 1);
            const uint32_t ra = (row >> 3) + 2u * (kk >> 3);
            const uint32_t x0 = __shfl_sync(kFullMask, a[0], la);
            const uint32_t x1 = __shfl_sync(kFullMask, a[1], la);
            const uint32_t x2 = __shfl_sync(kFullMask, a[2], la);
            const uint32_t x3 = __shfl_sync(kFullMask, a[3], la);
            const uint32_t ar = ra == 0u ? x0 : (ra == 1u ? x1 : (ra == 2u ? x2 : x3));
            const uint32_t lb = col * 4u + ((kk & 7u) >> 1);
            const uint32_t y0 = __shfl_sync(kFullMask, b0, lb);
            const uint32_t y1 = __shfl_sync(kFullMask, b1, lb);
            const uint32_t br = (kk >> 3) != 0u ? y1 : y0;
            const float2   af = __half22float2(mma_u2h(ar));
            const float2   bf = __half22float2(mma_u2h(br));
            sum               = fmaf((kk & 1u) != 0u ? af.y : af.x, (kk & 1u) != 0u ? bf.y : bf.x, sum);
        }
        res[i] = sum;
    }
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        d[i] = res[i];
    }
#endif
}

// D = A (16x32 e4m3, row) * B (32x8 e4m3, col) + D, FP32 accumulate (sm_89+; host never selects FP8 below that).
__device__ __forceinline__ void mma_e4m3(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, "
                 "{%8, %9}, {%0, %1, %2, %3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)d;
    (void)a;
    (void)b0;
    (void)b1;
    __trap();
#endif
}

// ---- postrot epilogue helpers (FWHT_128 over a warp, lane owns elements 4 lane .. 4 lane + 3) ---------------------
__device__ __forceinline__ void mma_fwht128(float (&v)[4], uint32_t lane) {
    const float a0 = __fadd_rn(v[0], v[1]);
    const float a1 = __fsub_rn(v[0], v[1]);
    const float a2 = __fadd_rn(v[2], v[3]);
    const float a3 = __fsub_rn(v[2], v[3]);
    v[0]           = __fadd_rn(a0, a2);
    v[1]           = __fadd_rn(a1, a3);
    v[2]           = __fsub_rn(a0, a2);
    v[3]           = __fsub_rn(a1, a3);
#pragma unroll
    for (uint32_t m = 1u; m < 32u; m <<= 1) {
        const bool upper = (lane & m) != 0u;
#pragma unroll
        for (uint32_t e = 0u; e < 4u; ++e) {
            const float o = __shfl_xor_sync(kFullMask, v[e], m);
            v[e]          = upper ? __fsub_rn(o, v[e]) : __fadd_rn(v[e], o);
        }
    }
}

__device__ __forceinline__ void mma_load4_h(const __half* p, float (&x)[4]) {
    const uint2  v   = *reinterpret_cast<const uint2*>(p);
    const float2 f01 = __half22float2(mma_u2h(v.x));
    const float2 f23 = __half22float2(mma_u2h(v.y));
    x[0]             = f01.x;
    x[1]             = f01.y;
    x[2]             = f23.x;
    x[3]             = f23.y;
}

__device__ __forceinline__ uint16_t mma_f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return uint16_t((u >> 16) | 0x0040u);
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

// c[idx .. idx + 3] = (accum ? c : 0) + v, F32 or BF16.
__device__ __forceinline__ void mma_store4(void* c, uint64_t idx, uint32_t c_f32, uint32_t accum, float (&v)[4]) {
    if (c_f32 != 0u) {
        float* o = static_cast<float*>(c) + idx;
        if (accum != 0u) {
            const float4 old = *reinterpret_cast<const float4*>(o);
            v[0]             = __fadd_rn(old.x, v[0]);
            v[1]             = __fadd_rn(old.y, v[1]);
            v[2]             = __fadd_rn(old.z, v[2]);
            v[3]             = __fadd_rn(old.w, v[3]);
        }
        *reinterpret_cast<float4*>(o) = make_float4(v[0], v[1], v[2], v[3]);
    } else {
        uint16_t* o = static_cast<uint16_t*>(c) + idx;
        if (accum != 0u) {
            const uint2 old = *reinterpret_cast<const uint2*>(o);
            v[0]            = __fadd_rn(__uint_as_float(old.x << 16), v[0]);
            v[1]            = __fadd_rn(__uint_as_float(old.x & 0xFFFF0000u), v[1]);
            v[2]            = __fadd_rn(__uint_as_float(old.y << 16), v[2]);
            v[3]            = __fadd_rn(__uint_as_float(old.y & 0xFFFF0000u), v[3]);
        }
        const uint32_t lo = uint32_t(mma_f2bf(v[0])) | (uint32_t(mma_f2bf(v[1])) << 16);
        const uint32_t hi = uint32_t(mma_f2bf(v[2])) | (uint32_t(mma_f2bf(v[3])) << 16);
        *reinterpret_cast<uint2*>(o) = make_uint2(lo, hi);
    }
}

// =================================================================================================================
// GEMM kernel. grid = (n / 128, min(max_tiles, 65535)), 256 threads.
// =================================================================================================================
template <uint32_t K2, bool kFp8>
__launch_bounds__(256, 2)
__global__ void ds41_exl3_mma_gemm_kernel(MmaGemmArgs p) {
    __shared__ __align__(16) uint8_t smem[kSmemBytes];

    constexpr uint32_t kTileWords = 4u * K2;
    constexpr uint32_t kKts       = kFp8 ? 8u : 4u;  // k-tiles per 128-byte A chunk
    const uint32_t     tid        = threadIdx.x;
    const uint32_t     lane       = tid & 31u;
    const uint32_t     warp       = tid >> 5;
    const uint32_t     g          = lane >> 2;
    const uint32_t     t          = lane & 3u;
    const uint32_t     nt_total   = p.n >> 4;
    const uint32_t     nt         = blockIdx.x * kWarps + warp;
    const uint64_t     kt_step    = uint64_t(nt_total) * kTileWords;
    const uint64_t     a_stride   = 2ull * p.k;                // bytes per A row (F16 row, or [scale | .. | e4m3])
    const uint32_t     a_off      = kFp8 ? p.k : 0u;           // operand byte offset inside the row
    const uint32_t     nchunks    = (kFp8 ? p.k : 2u * p.k) / kChunkBytes;
    const MmaLane      lc         = mma_lane<K2>(lane);
    const uint32_t     n_tiles    = p.num_groups != 0u ? p.num_groups * p.tiles_m
                                    : (p.tiles != nullptr ? uint32_t(p.tiles[0]) : (p.m_rows + kBM - 1u) / kBM);

    for (uint32_t tile = blockIdx.y; tile < n_tiles; tile += gridDim.y) {
        uint32_t        expert = 0u;
        uint32_t        start  = 0u;
        uint32_t        cnt    = 0u;
        const uint8_t*  abase  = p.a;
        const uint32_t* tbase  = p.trellis;
        const __half*   svhb   = p.svh;   // svh of expert 0 / of group g
        uint64_t        c_off  = 0u;      // column offset of this group inside every C row
        if (p.num_groups != 0u) {
            const uint32_t grp = tile / p.tiles_m;
            start              = (tile % p.tiles_m) * kBM;
            cnt                = (p.m_rows - start) < kBM ? (p.m_rows - start) : kBM;
            abase              = p.a + uint64_t(grp) * p.m_rows * a_stride;
            tbase              = mma_grp_pick(p.grp.trellis, grp);
            svhb               = mma_grp_pick(p.grp.svh, grp);
            c_off              = uint64_t(grp) * p.n;
        } else if (p.tiles != nullptr) {
            const int32_t* rec = p.tiles + 1u + 3u * uint64_t(tile);
            expert             = uint32_t(rec[0]);
            start              = uint32_t(rec[1]);
            cnt                = uint32_t(rec[2]);
        } else {
            start = tile * kBM;
            cnt   = (p.m_rows - start) < kBM ? (p.m_rows - start) : kBM;
        }

        const uint8_t*  arow = abase + uint64_t(start) * a_stride;
        const uint8_t*  a0   = arow + a_off;
        const uint32_t* tcol = tbase + uint64_t(expert) * p.expert_stride_words + uint64_t(nt) * kTileWords;

        const uint32_t mi_n = w8::mma_row_groups(cnt, p.skip_tail != 0u);  // CTA-uniform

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

        mma_stage_a(smem, a0, a_stride, cnt, 0u, tid);
        mma_cp_commit();
        uint32_t wc[kKts][3];
        mma_load_words<K2, kKts>(tcol, 0u, kt_step, lc, wc);

        for (uint32_t c = 0u; c < nchunks; ++c) {
            uint32_t wn[kKts][3];
            if (c + 1u < nchunks) {
                mma_stage_a(smem + ((c + 1u) & 1u) * kStageBytes, a0, a_stride, cnt, (c + 1u) * kChunkBytes, tid);
                mma_cp_commit();
                mma_load_words<K2, kKts>(tcol, (c + 1u) * kKts, kt_step, lc, wn);
                mma_cp_wait<1>();
            } else {
#pragma unroll
                for (uint32_t kk = 0u; kk < kKts; ++kk) {
                    wn[kk][0] = 0u;
                    wn[kk][1] = 0u;
                    wn[kk][2] = 0u;
                }
                mma_cp_wait<0>();
            }
            __syncthreads();

            const uint8_t* stage = smem + (c & 1u) * kStageBytes;
            if constexpr (kFp8) {
#pragma unroll
                for (uint32_t kp = 0u; kp < 4u; ++kp) {
                    uint32_t h0[4];
                    uint32_t h1[4];
                    mma_decode8<K2>(wc[2u * kp][0], wc[2u * kp][1], wc[2u * kp][2], lc.off, h0);
                    mma_decode8<K2>(wc[2u * kp + 1u][0], wc[2u * kp + 1u][1], wc[2u * kp + 1u][2], lc.off, h1);
                    const uint32_t b00 = mma_pack_e4m3x4(h0[0], h0[1]);  // cols 0..7,  k-tile 2 kp
                    const uint32_t b01 = mma_pack_e4m3x4(h1[0], h1[1]);  // cols 0..7,  k-tile 2 kp + 1
                    const uint32_t b10 = mma_pack_e4m3x4(h0[2], h0[3]);  // cols 8..15, k-tile 2 kp
                    const uint32_t b11 = mma_pack_e4m3x4(h1[2], h1[3]);  // cols 8..15, k-tile 2 kp + 1
#pragma unroll
                    for (uint32_t mi = 0u; mi < 4u; ++mi) {
                        if (mi < mi_n) {
                            uint32_t a[4];
                            mma_load_a(stage, mi, kp * 32u, lane, a);
                            mma_e4m3(acc[mi][0], a, b00, b01);
                            mma_e4m3(acc[mi][1], a, b10, b11);
                        }
                    }
                }
            } else {
#pragma unroll
                for (uint32_t kk = 0u; kk < 4u; ++kk) {
                    uint32_t b[4];
                    mma_decode8<K2>(wc[kk][0], wc[kk][1], wc[kk][2], lc.off, b);
#pragma unroll
                    for (uint32_t mi = 0u; mi < 4u; ++mi) {
                        if (mi < mi_n) {
                            uint32_t a[4];
                            mma_load_a(stage, mi, kk * 32u, lane, a);
                            mma_f16(acc[mi][0], a, b[0], b[1]);
                            mma_f16(acc[mi][1], a, b[2], b[3]);
                        }
                    }
                }
            }
            __syncthreads();  // all warps done with this stage before chunk c + 2 is staged into it

#pragma unroll
            for (uint32_t kk = 0u; kk < kKts; ++kk) {
                wc[kk][0] = wn[kk][0];
                wc[kk][1] = wn[kk][1];
                wc[kk][2] = wn[kk][2];
            }
        }

        // FP8: per-row activation scale (row base bytes [0, 4) of the quantised row).
        float sc[4][2];
#pragma unroll
        for (uint32_t mi = 0u; mi < 4u; ++mi) {
#pragma unroll
            for (uint32_t h = 0u; h < 2u; ++h) {
                const uint32_t rl = mi * 16u + g + 8u * h;
                sc[mi][h]         = 1.0f;
                (void)rl;  // only read by the FP8 instantiation
                if constexpr (kFp8) {
                    if (rl < cnt) {
                        sc[mi][h] = *reinterpret_cast<const float*>(arow + uint64_t(rl) * a_stride);
                    }
                }
            }
        }

        if (p.svh == nullptr) {
            float* cf = static_cast<float*>(p.c);
#pragma unroll
            for (uint32_t mi = 0u; mi < 4u; ++mi) {
#pragma unroll
                for (uint32_t j = 0u; j < 2u; ++j) {
                    const uint32_t rl  = mi * 16u + g;
                    const uint64_t col = uint64_t(nt) * 16u + j * 8u + 2u * t;
                    if (rl < cnt) {
                        *reinterpret_cast<float2*>(cf + c_off + uint64_t(start + rl) * p.ldc + col) =
                            make_float2(__fmul_rn(acc[mi][j][0], sc[mi][0]), __fmul_rn(acc[mi][j][1], sc[mi][0]));
                    }
                    if (rl + 8u < cnt) {
                        *reinterpret_cast<float2*>(cf + c_off + uint64_t(start + rl + 8u) * p.ldc + col) =
                            make_float2(__fmul_rn(acc[mi][j][2], sc[mi][1]), __fmul_rn(acc[mi][j][3], sc[mi][1]));
                    }
                }
            }
        } else {
            // Fused postrot: 2 sweeps of 32 rows through SMEM (aliases the A stages; the main loop ended with a
            // barrier), then warp w post-rotates rows 4 w .. 4 w + 3 of the sweep.
            float*         sC   = reinterpret_cast<float*>(smem);
            const uint64_t col0 = uint64_t(blockIdx.x) * kBN + 4u * lane;
            const __half*  svh  = svhb + uint64_t(expert) * p.n + col0;
            float          sv[4];
            mma_load4_h(svh, sv);
#pragma unroll
            for (uint32_t sweep = 0u; sweep < 2u; ++sweep) {
#pragma unroll
                for (uint32_t mm = 0u; mm < 2u; ++mm) {
                    const uint32_t mi = 2u * sweep + mm;
#pragma unroll
                    for (uint32_t j = 0u; j < 2u; ++j) {
                        const uint32_t lr = mm * 16u + g;
                        const uint32_t cc = warp * 16u + j * 8u + 2u * t;
                        sC[lr * kCStride + cc]              = __fmul_rn(acc[mi][j][0], sc[mi][0]);
                        sC[lr * kCStride + cc + 1u]         = __fmul_rn(acc[mi][j][1], sc[mi][0]);
                        sC[(lr + 8u) * kCStride + cc]       = __fmul_rn(acc[mi][j][2], sc[mi][1]);
                        sC[(lr + 8u) * kCStride + cc + 1u]  = __fmul_rn(acc[mi][j][3], sc[mi][1]);
                    }
                }
                __syncthreads();
#pragma unroll
                for (uint32_t rr = 0u; rr < 4u; ++rr) {
                    const uint32_t lr = warp * 4u + rr;
                    const uint32_t rl = sweep * kSweepRows + lr;
                    if (rl < cnt) {  // warp-uniform
                        const float4 q = *reinterpret_cast<const float4*>(sC + lr * kCStride + 4u * lane);
                        float        v[4] = {q.x, q.y, q.z, q.w};
                        mma_fwht128(v, lane);
#pragma unroll
                        for (uint32_t e = 0u; e < 4u; ++e) {
                            v[e] = __fmul_rn(__fmul_rn(v[e], kInvSqrt128), sv[e]);
                        }
                        mma_store4(p.c, c_off + uint64_t(start + rl) * p.ldc + col0, p.c_f32, p.c_accum, v);
                    }
                }
                __syncthreads();
            }
        }
    }
}

// =================================================================================================================
// FP8 row quantiser. Row r (stride 2k bytes) becomes [f32 scale = amax / 448 | ... | e4m3 q[k] at byte k], every
// 16-element k-tile of q in the m16n8k32 permuted order pi = [0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15].
// x_bf16 == nullptr: source = the row's own F16 values (in place: the whole row is staged in SMEM before any write,
// and a CTA only touches its own row); else source = f16(FWHT(x * suh) / sqrt(128)) (fused prerot, same math as
// exl3_prerotate). grid-stride over rows, 256 threads, k <= kFp8MaxK.
// =================================================================================================================
// Pre-rotates one BF16 row into SMEM: s_x = f16(FWHT(x * suh) / sqrt(128)) (same op sequence as exl3_prerotate).
// Warp-strided over the k / 128 Hadamard blocks; returns this lane's |s_x| max. No barrier.
__device__ __forceinline__ float mma_prerot_row_smem(const uint16_t* xrow, const __half* suh, uint32_t k, __half* s_x,
                                                     uint32_t lane, uint32_t warp) {
    float amax = 0.0f;
    for (uint32_t b = warp; b < k / 128u; b += kWarps) {
        const uint32_t col = b * 128u + 4u * lane;
        const uint2    xv  = *reinterpret_cast<const uint2*>(xrow + col);
        float          s[4];
        mma_load4_h(suh + col, s);
        float v[4] = {__uint_as_float(xv.x << 16), __uint_as_float(xv.x & 0xFFFF0000u), __uint_as_float(xv.y << 16),
                      __uint_as_float(xv.y & 0xFFFF0000u)};
#pragma unroll
        for (uint32_t e = 0u; e < 4u; ++e) {
            v[e] = __fmul_rn(v[e], s[e]);
        }
        mma_fwht128(v, lane);
        const __half2 o01 = __floats2half2_rn(__fmul_rn(v[0], kInvSqrt128), __fmul_rn(v[1], kInvSqrt128));
        const __half2 o23 = __floats2half2_rn(__fmul_rn(v[2], kInvSqrt128), __fmul_rn(v[3], kInvSqrt128));
        *reinterpret_cast<uint2*>(s_x + col) = make_uint2(mma_h2u(o01), mma_h2u(o23));
        const float2 f01 = __half22float2(o01);
        const float2 f23 = __half22float2(o23);
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f01.x), fabsf(f01.y)), fmaxf(fabsf(f23.x), fabsf(f23.y))));
    }
    return amax;
}

// Block-wide finish of one quantised row: reduce the lanes' amax, write [f32 scale | .. | e4m3 q[k] at byte k] with
// the m16n8k32 permuted k-tile order. Starts with a barrier (s_x complete, all source reads done before any write)
// and ends with one (s_x / s_red reusable). MUST be called by all 256 threads.
__device__ __forceinline__ void mma_quant_row(uint8_t* row, uint32_t k, const __half* s_x, float amax, float* s_red,
                                              uint32_t tid) {
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
#pragma unroll
    for (uint32_t m = 16u; m > 0u; m >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(kFullMask, amax, m));
    }
    if (lane == 0u) {
        s_red[warp] = amax;
    }
    __syncthreads();
    float bmax = s_red[0];
#pragma unroll
    for (uint32_t w = 1u; w < kWarps; ++w) {
        bmax = fmaxf(bmax, s_red[w]);
    }
    const bool  live  = bmax > 0.0f && bmax <= 65504.0f;  // finite, non-zero row
    const float scale = live ? __fdiv_rn(bmax, kE4m3Max) : 0.0f;
    const float inv   = live ? __fdiv_rn(kE4m3Max, bmax) : 0.0f;
    if (tid == 0u) {
        *reinterpret_cast<float*>(row) = scale;
    }
    for (uint32_t kt = tid; kt < k / 16u; kt += kThreads) {
        const __half* xs = s_x + kt * 16u;
        uint32_t      pk[8];
#pragma unroll
        for (uint32_t pi = 0u; pi < 8u; ++pi) {
            const uint32_t k0 = 2u * (pi >> 1) + 8u * (pi & 1u);  // pi(2 pi_index): 0, 8, 2, 10, 4, 12, 6, 14
            const float2   f  = __half22float2(*reinterpret_cast<const __half2*>(xs + k0));
            const float2   sv = make_float2(__fmul_rn(f.x, inv), __fmul_rn(f.y, inv));
            pk[pi]            = uint32_t(__nv_cvt_float2_to_fp8x2(sv, __NV_SATFINITE, __NV_E4M3));
        }
        *reinterpret_cast<uint4*>(row + k + kt * 16u) =
            make_uint4(pk[0] | (pk[1] << 16), pk[2] | (pk[3] << 16), pk[4] | (pk[5] << 16), pk[6] | (pk[7] << 16));
    }
    __syncthreads();
}

__launch_bounds__(256)
__global__ void ds41_exl3_fp8_rows_kernel(uint8_t* buf, uint32_t rows, uint32_t k, const uint16_t* x_bf16,
                                          const __half* suh) {
    __shared__ __align__(16) __half s_x[kFp8MaxK];  // 32 KiB
    __shared__ float                s_red[kWarps];

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    for (uint32_t r = blockIdx.x; r < rows; r += gridDim.x) {
        uint8_t* row  = buf + uint64_t(r) * 2u * k;
        float    amax = 0.0f;
        if (x_bf16 != nullptr) {
            amax = mma_prerot_row_smem(x_bf16 + uint64_t(r) * k, suh, k, s_x, lane, warp);
        } else {
            const __half* src = reinterpret_cast<const __half*>(row);
            for (uint32_t i = tid * 8u; i < k; i += kThreads * 8u) {
                const uint4 v = *reinterpret_cast<const uint4*>(src + i);
                *reinterpret_cast<uint4*>(s_x + i) = v;
                const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                for (uint32_t e = 0u; e < 4u; ++e) {
                    const float2 f = __half22float2(mma_u2h(w[e]));
                    amax           = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
                }
            }
        }
        mma_quant_row(row, k, s_x, amax, s_red, tid);
    }
}

// Wave 2A fused MoE operand prep: for every buffer q (pair p = pair_of_buf ? pair_of_buf[q] : q; row = p / top_k,
// e = ids ? ids[p] : 0), x[row] is pre-rotated with suh1[e] -> FP8 row q of xa and with suh3[e] -> FP8 row q of xb
// (identical bytes to exl3_prerotate + launch_fp8_rows, without the F16 round trip). Buffers with no pair or an
// expert id outside [0, E) are skipped (never consumed by the bucketed GEMM / combine). grid-stride, 256 threads.
struct MoePrerotFp8Args {
    const uint16_t* x;            // BF16 [rows, k]
    const int32_t*  ids;          // optional [pairs]
    const int32_t*  pair_of_buf;  // optional [nbuf]
    const __half*   suh1;         // F16 [E, k]
    const __half*   suh3;
    uint8_t*        xa;           // [nbuf] rows of 2k bytes
    uint8_t*        xb;
    uint32_t        nbuf;
    uint32_t        top_k;
    uint32_t        num_experts;
    uint32_t        k;
};

__launch_bounds__(256)
__global__ void ds41_exl3_moe_prerot_fp8_kernel(MoePrerotFp8Args a) {
    __shared__ __align__(16) __half s_x[kFp8MaxK];  // 32 KiB
    __shared__ float                s_red[kWarps];

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    for (uint32_t q = blockIdx.x; q < a.nbuf; q += gridDim.x) {
        int32_t p = int32_t(q);
        if (a.pair_of_buf != nullptr) {
            p = a.pair_of_buf[q];
        }
        if (p < 0) {
            continue;  // block-uniform
        }
        uint32_t row = uint32_t(p);
        uint32_t e   = 0u;
        if (a.ids != nullptr) {
            const int32_t ev = a.ids[p];
            if (ev < 0 || uint32_t(ev) >= a.num_experts) {
                continue;  // block-uniform
            }
            row = uint32_t(p) / a.top_k;
            e   = uint32_t(ev);
        }
        const uint16_t* xrow = a.x + uint64_t(row) * a.k;
        const uint64_t  ob   = uint64_t(q) * 2u * a.k;
        float amax = mma_prerot_row_smem(xrow, a.suh1 + uint64_t(e) * a.k, a.k, s_x, lane, warp);
        mma_quant_row(a.xa + ob, a.k, s_x, amax, s_red, tid);
        amax = mma_prerot_row_smem(xrow, a.suh3 + uint64_t(e) * a.k, a.k, s_x, lane, warp);  // x[row] L1/L2-hot
        mma_quant_row(a.xb + ob, a.k, s_x, amax, s_red, tid);
    }
}

// Wave 2C grouped operand prep: item q = g * rows + r reads row-major x[r, g, :], pre-rotates with suh_g and writes
// the FP8 row (g * rows + r) of buf (2k bytes per row). Same helpers as ds41_exl3_fp8_rows_kernel => identical bytes
// to launch_fp8_rows on the de-interleaved group slice. grid-stride over num_groups * rows, 256 threads.
__launch_bounds__(256)
__global__ void ds41_exl3_grouped_prerot_fp8_kernel(const uint16_t* x, Exl3GroupPtrs ptrs, uint32_t num_groups,
                                                    uint32_t rows, uint32_t k, uint8_t* buf) {
    __shared__ __align__(16) __half s_x[kFp8MaxK];  // 32 KiB
    __shared__ float                s_red[kWarps];

    const uint32_t tid   = threadIdx.x;
    const uint32_t lane  = tid & 31u;
    const uint32_t warp  = tid >> 5;
    const uint64_t items = uint64_t(rows) * num_groups;
    for (uint64_t q = blockIdx.x; q < items; q += gridDim.x) {
        const uint32_t g    = uint32_t(q / rows);
        const uint32_t r    = uint32_t(q % rows);
        const float    amax = mma_prerot_row_smem(x + (uint64_t(r) * num_groups + g) * k, mma_grp_pick(ptrs.suh, g), k,
                                                  s_x, lane, warp);
        mma_quant_row(buf + q * 2u * k, k, s_x, amax, s_red, tid);
    }
}

template <uint32_t K2>
cudaError_t launch_mma_k2(cudaStream_t s, bool fp8, dim3 grid, const MmaGemmArgs& p) {
    if (fp8) {
        ds41_exl3_mma_gemm_kernel<K2, true><<<grid, kThreads, 0, s>>>(p);
    } else {
        ds41_exl3_mma_gemm_kernel<K2, false><<<grid, kThreads, 0, s>>>(p);
    }
    return cudaGetLastError();
}

} // namespace mma

cudaError_t launch_mma_gemm(cudaStream_t s, uint32_t k2, uint32_t fp8, const uint32_t* trellis,
                            uint64_t expert_stride_words, uint32_t k, uint32_t n, const void* a, uint32_t m_rows,
                            const int32_t* tiles, uint32_t max_tiles, const __half* svh, void* c, uint32_t c_f32,
                            uint32_t c_accum) {
    if (k == 0u || n == 0u || (k % mma::kBN) != 0u || (n % mma::kBN) != 0u) {
        return cudaErrorInvalidValue;
    }
    if (max_tiles == 0u || (tiles == nullptr && m_rows == 0u)) {
        return cudaSuccess;
    }
    mma::MmaGemmArgs p{};
    p.trellis             = trellis;
    p.expert_stride_words = expert_stride_words;
    p.a                   = static_cast<const uint8_t*>(a);
    p.tiles               = tiles;
    p.svh                 = svh;
    p.c                   = c;
    p.k                   = k;
    p.n                   = n;
    p.m_rows              = m_rows;
    p.c_f32               = c_f32;
    p.c_accum             = c_accum;
    p.ldc                 = n;
    p.num_groups          = 0u;
    p.tiles_m             = 0u;
    p.skip_tail           = w8::env_disables("STATOR_NO_DS41_W8_MMA_TAIL") ? 0u : 1u;
    const dim3 grid(n / mma::kBN, max_tiles < mma::kMaxGridY ? max_tiles : mma::kMaxGridY);
    switch (k2) {
    case 5u:
        return mma::launch_mma_k2<5u>(s, fp8 != 0u, grid, p);
    case 6u:
        return mma::launch_mma_k2<6u>(s, fp8 != 0u, grid, p);
    case 10u:
        return mma::launch_mma_k2<10u>(s, fp8 != 0u, grid, p);
    case 12u:
        return mma::launch_mma_k2<12u>(s, fp8 != 0u, grid, p);
    default:
        return cudaErrorInvalidValue;
    }
}

cudaError_t launch_fp8_rows(cudaStream_t s, void* buf, uint32_t rows, uint32_t k, const uint16_t* x_bf16,
                            const __half* suh) {
    if (k == 0u || (k % 128u) != 0u || k > mma::kFp8MaxK) {
        return cudaErrorInvalidValue;
    }
    if (rows == 0u) {
        return cudaSuccess;
    }
    const uint32_t grid = rows < 65535u ? rows : 65535u;
    mma::ds41_exl3_fp8_rows_kernel<<<grid, mma::kThreads, 0, s>>>(static_cast<uint8_t*>(buf), rows, k, x_bf16, suh);
    return cudaGetLastError();
}

cudaError_t launch_mma_gemm_grouped(cudaStream_t s, uint32_t k2, uint32_t fp8, const Exl3GroupPtrs& ptrs,
                                    uint32_t num_groups, uint32_t k, uint32_t n, const void* a, uint32_t rows,
                                    void* y_bf16) {
    if (k == 0u || n == 0u || (k % mma::kBN) != 0u || (n % mma::kBN) != 0u || num_groups == 0u ||
        num_groups > 8u) {
        return cudaErrorInvalidValue;
    }
    if (rows == 0u) {
        return cudaSuccess;
    }
    const uint32_t   tiles_m = (rows + mma::kBM - 1u) / mma::kBM;
    mma::MmaGemmArgs p{};
    p.trellis             = ptrs.trellis[0];
    p.expert_stride_words = 0u;
    p.a                   = static_cast<const uint8_t*>(a);
    p.tiles               = nullptr;
    p.svh                 = ptrs.svh[0];  // non-null => fused postrot epilogue (per-group svh picked in-kernel)
    p.c                   = y_bf16;
    p.k                   = k;
    p.n                   = n;
    p.m_rows              = rows;
    p.c_f32               = 0u;
    p.c_accum             = 0u;
    p.ldc                 = num_groups * n;
    p.num_groups          = num_groups;
    p.tiles_m             = tiles_m;
    p.skip_tail           = w8::env_disables("STATOR_NO_DS41_W8_MMA_TAIL") ? 0u : 1u;
    p.grp                 = ptrs;
    const uint64_t ty = uint64_t(num_groups) * tiles_m;
    const dim3     grid(n / mma::kBN, uint32_t(ty < mma::kMaxGridY ? ty : mma::kMaxGridY));
    switch (k2) {
    case 5u:
        return mma::launch_mma_k2<5u>(s, fp8 != 0u, grid, p);
    case 6u:
        return mma::launch_mma_k2<6u>(s, fp8 != 0u, grid, p);
    case 10u:
        return mma::launch_mma_k2<10u>(s, fp8 != 0u, grid, p);
    case 12u:
        return mma::launch_mma_k2<12u>(s, fp8 != 0u, grid, p);
    default:
        return cudaErrorInvalidValue;
    }
}

cudaError_t launch_grouped_prerot_fp8(cudaStream_t s, const uint16_t* x_bf16, const Exl3GroupPtrs& ptrs,
                                      uint32_t num_groups, uint32_t rows, uint32_t k, void* buf) {
    if (k == 0u || (k % 128u) != 0u || k > mma::kFp8MaxK || num_groups == 0u || num_groups > 8u) {
        return cudaErrorInvalidValue;
    }
    const uint64_t items = uint64_t(rows) * num_groups;
    if (items == 0u) {
        return cudaSuccess;
    }
    const uint32_t grid = uint32_t(items < 65535u ? items : 65535u);
    mma::ds41_exl3_grouped_prerot_fp8_kernel<<<grid, mma::kThreads, 0, s>>>(x_bf16, ptrs, num_groups, rows, k,
                                                                            static_cast<uint8_t*>(buf));
    return cudaGetLastError();
}

cudaError_t launch_moe_prerot_fp8(cudaStream_t s, const uint16_t* x_bf16, const int32_t* ids,
                                  const int32_t* pair_of_buf, uint32_t nbuf, uint32_t top_k, uint32_t num_experts,
                                  uint32_t k, const __half* suh1, const __half* suh3, void* xa, void* xb) {
    if (k == 0u || (k % 128u) != 0u || k > mma::kFp8MaxK || top_k == 0u) {
        return cudaErrorInvalidValue;
    }
    if (nbuf == 0u) {
        return cudaSuccess;
    }
    mma::MoePrerotFp8Args a{};
    a.x           = x_bf16;
    a.ids         = ids;
    a.pair_of_buf = pair_of_buf;
    a.suh1        = suh1;
    a.suh3        = suh3;
    a.xa          = static_cast<uint8_t*>(xa);
    a.xb          = static_cast<uint8_t*>(xb);
    a.nbuf        = nbuf;
    a.top_k       = top_k;
    a.num_experts = num_experts;
    a.k           = k;
    const uint32_t grid = nbuf < 65535u ? nbuf : 65535u;
    mma::ds41_exl3_moe_prerot_fp8_kernel<<<grid, mma::kThreads, 0, s>>>(a);
    return cudaGetLastError();
}

bool mma_fp8_available() noexcept {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    int major = 0;
    int minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    if (major * 10 + minor < 89) {
        return false;
    }
    // The FP8 kernel must also have been compiled for an FP8-capable target (sm_89+ SASS or PTX); otherwise its
    // body is the __trap() fallback.
    cudaFuncAttributes attr{};
    if (cudaFuncGetAttributes(&attr, mma::ds41_exl3_mma_gemm_kernel<5u, true>) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return attr.binaryVersion >= 89 || attr.ptxVersion >= 89;
}

uint32_t mma_fp8_max_k() noexcept {
    return mma::kFp8MaxK;
}

uint32_t mma_tile_rows() noexcept {
    return mma::kBM;
}

} // namespace stator::deepseek_v41::kernels::detail::exl3
