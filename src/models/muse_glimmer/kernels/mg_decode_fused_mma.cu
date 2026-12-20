// src/models/muse_glimmer/kernels/mg_decode_fused_mma.cu — Muse-Glimmer-1.5 fused decode / verify W4A16 warp-MMA
// kernels (sm_121a; `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`, NO tcgen05 / TMEM). Contract:
// mg_decode_fused_mma.hpp.
//
// ONE templated kernel, mg_w4f_kernel<kEpi, kP, kD, kR1, kM32>, serves every launcher:
//   * kP  (1 | 2)  : n8 weight tiles per warp. kP = 2 pairs two weights of identical (N, K) (q + gate, k + v,
//                    mlp_gate + mlp_up): the warp loads ONE set of x fragments per chunk and feeds both tiles, each
//                    with its own accumulator chain (x read once per pair, half the A-fragment traffic).
//   * kD           : weight prefetch depth (register ring of kD chunks, ld.global.nc.L1::no_allocate[.L2::cache_hint
//                    evict_first].v4 — see the MG_W4F_* load switches). x fragments (L1 / L2 resident) are prefetched
//                    one chunk ahead. kD only reorders LOADS.
//   * kR1          : R == 1 specialisation — the rows-8..15 A fragments are compile-time zero registers (no loads, 16
//                    fewer live registers) which buys a deeper weight ring. The MMA operands are the very values the
//                    generic kernel uses at R == 1 => same bits.
//   * kM32         : R = 17..32 dual-m16 pass — a second accumulator tile (rows 16..31, A rows g + 16 / g + 24) fed
//                    by the SAME decoded B fragments, so the weights stream ONCE for 32 rows; tile 1 is reduced in the
//                    same fixed order => rows 16..31 == a separate 16-row pass on x + 16 ldx (bitwise). kM32 = false
//                    compiles exactly the single-tile kernel (no extra registers for R <= 16). kM32 = true, by
//                    default (MG_W4F_M32_2CTA=1), runs at __launch_bounds__(256, 2) (2 CTAs = 16 warps / SM, <= 128
//                    registers) with x pipelined ONE q-step ahead (w4f_xload_q / w4f_compute_q: 2 x 4 A-row fragments
//                    = 32 registers, q-outer / weight-inner — every accumulator chain still sees steps 0..7 in order);
//                    MG_W4F_M32_2CTA=0 is the pre-G6c __launch_bounds__(256, 1) kernel (cur + next x fragments of 32
//                    rows = 128 registers). STACK 0 / LOCAL 0 either way.
//   * block scales : loaded per group of 4 own chunks — coalesced uint2 (8 bytes = one chunk of one row per lane; 4
//                    lanes = 32 contiguous bytes when kWK == 1) + a quad 4 x 4 u16 transpose (2 shfl.xor), or the
//                    original per-lane u16 loads when K % 128 != 0 / s_block is not 8-byte aligned. Same bytes to the
//                    same lanes => same bits (see mg_mma.cu "Block scales").
//   * kEpi         : Store (BF16 / F32 out), SwiGLU (kP = 2: gate, up -> silu(g) * u, BF16 out), Argmax (kP = 1:
//                    per-CTA (value, id) partials; mg_w4f_argmax_final_kernel reduces them per row).
// R = 33..64 runs a SEPARATE kernel, mg_w4f_m64_kernel<kEpi, kP, kD> (quad m16, kM64): same segment / chunk / scale
// / K-split / epilogue arithmetic with FOUR accumulator tiles; every own chunk's weights are decoded ONCE into the B
// fragments of its 8 MMA steps and fed to every live tile, whose x fragments (rows 16 t + g, 16 t + g + 8) are loaded
// right before its MMAs, and the K-split partials go tile by tile through ONE tile-sized shared buffer. The R <= 32
// kernels above are untouched.
// Each CTA belongs to one "segment" (a weight pair / single weight with its own N and (kWN, kWK) = tiling of
// mg_nvfp4_w4a16_r16_mma for that N), so one launch can mix q / gate CTAs with k / v CTAs. Per n8 tile the arithmetic
// is EXACTLY mg_mma.cu's mg_nvfp4_w4a16_mma_kernel<kWN, kWK> (fragment layout, chunk -> warp map, step order, the
// fixed K-split reduction and the scalar-scale multiply), hence BITWISE equal to mg_nvfp4_w4a16_r16_mma.
//
// This is a `*_mma.cu` TU (--use_fast_math => ftz, approximate division, expf -> __expf). Every numerically relevant
// FP32 operation is therefore explicit non-ftz PTX (mul.rn / add.rn / div.rn), the SwiGLU exp calls libdevice
// __nv_expf directly (the function mg_exact.cu's expf lowers to; see the header for the FTZ argument), and the argmax
// compares integer keys (an ftz `setp` would treat subnormal logits as 0).

#include "mg_decode_fused_mma.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cstdint>
#include <string>

// ---------------------------------------------------------------------------------------------------------------------
// Load-schedule A/B switches (compile-time, each 0 | 1; -DMG_W4F_...=v). They change LOAD cache hints / ordering only,
// never an operand or the arithmetic order => every combination stays BITWISE == mg_nvfp4_w4a16_r16_mma. Legacy
// (pre-G5a) control build: MG_W4F_L2_EVICT_FIRST=0 MG_W4F_SCALE_STREAM=0 MG_W4F_VOLATILE=1 (MG_W4F_L2_256B=0).
//   MG_W4F_L2_EVICT_FIRST : weight (and streamed scale) loads carry an L2::evict_first cache policy (sm_80+), so the
//                           single-use 75 MB / layer gate_up stream stops evicting x / KV / activations from L2.
//   MG_W4F_L2_256B        : weight loads add the .L2::256B prefetch-size hint.
//   MG_W4F_VOLATILE       : 1 => weight / scale loads are `asm volatile` (legacy: pinned in program order behind the
//                           also-volatile mma.sync asm); 0 => plain asm (the compiler may hoist / schedule them).
//   MG_W4F_SCALE_STREAM   : coalesced (s8) uint2 block-scale loads use ld.global.nc.L1::no_allocate (+ the L2 policy)
//                           instead of __ldg (the u16 fallback path keeps __ldg).
//   MG_W4F_M32_P2_DEPTH   : weight ring depth of the kM32 kP = 2 kernels (gate_up_swiglu AND qkvg, R = 17..32); 1..4.
//                           With MG_W4F_M32_2CTA=1 the 128-register budget assumes the default 2 (LOCAL audit).
//   MG_W4F_M32_2CTA       : 1 => every kM32 (R = 17..32) kernel runs at __launch_bounds__(256, 2) with a one-q-step
//                           x pipeline (see mg_w4f_kernel); 0 => the exact pre-G6c 1-CTA / SM kM32 kernel (one-chunk
//                           cur + next x ring). Load schedule / occupancy only: the MMA operands and every accumulator
//                           chain's step order are unchanged => bits unchanged. Per-launcher gate: w4f_m32_2cta().
// ---------------------------------------------------------------------------------------------------------------------
#ifndef MG_W4F_L2_EVICT_FIRST
#define MG_W4F_L2_EVICT_FIRST 0
#endif
#ifndef MG_W4F_L2_256B
#define MG_W4F_L2_256B 0
#endif
#ifndef MG_W4F_VOLATILE
#define MG_W4F_VOLATILE 1
#endif
#ifndef MG_W4F_SCALE_STREAM
#define MG_W4F_SCALE_STREAM 0
#endif
#ifndef MG_W4F_M32_P2_DEPTH
#define MG_W4F_M32_P2_DEPTH 2
#endif
#if !(MG_W4F_L2_EVICT_FIRST == 0 || MG_W4F_L2_EVICT_FIRST == 1) || !(MG_W4F_L2_256B == 0 || MG_W4F_L2_256B == 1) || \
    !(MG_W4F_VOLATILE == 0 || MG_W4F_VOLATILE == 1) || !(MG_W4F_SCALE_STREAM == 0 || MG_W4F_SCALE_STREAM == 1)
#error "MG_W4F_L2_EVICT_FIRST / MG_W4F_L2_256B / MG_W4F_VOLATILE / MG_W4F_SCALE_STREAM must be 0 or 1"
#endif
#if MG_W4F_M32_P2_DEPTH < 1 || MG_W4F_M32_P2_DEPTH > 4
#error "MG_W4F_M32_P2_DEPTH must be 1..4"
#endif
#ifndef MG_W4F_M32_2CTA
#define MG_W4F_M32_2CTA 0
#endif
#if !(MG_W4F_M32_2CTA == 0 || MG_W4F_M32_2CTA == 1)
#error "MG_W4F_M32_2CTA must be 0 or 1"
#endif
#if MG_W4F_VOLATILE
#define MG_W4F_LD_ASM asm volatile
#else
#define MG_W4F_LD_ASM asm
#endif
#if MG_W4F_L2_256B
#define MG_W4F_LD_PF ".L2::256B"
#else
#define MG_W4F_LD_PF ""
#endif
#define MG_W4F_STR2(v) #v
#define MG_W4F_STR(v) MG_W4F_STR2(v)

// libdevice IEEE expf (<= 2 ulp; the same entry point strict TUs reach through `expf`). Declared here because the
// fast-math headers map `expf` to `__expf`.
extern "C" __device__ float __nv_expf(float);

namespace stator::muse_glimmer::kernels {

namespace detail {
// mg_mma.cu: the dual-m16 (R = 17..32) mg_nvfp4_w4a16_r16_mma kernels (audited here, outside mg_kernel_attrs_for_test's
// fixed kernel count).
uint32_t mg_mma_m32_kernel_fns(const void** out, uint32_t cap) noexcept;
// mg_mma.cu: the quad-m16 (R = 33..64) mg_nvfp4_w4a16_r16_mma kernels (audited here as well).
uint32_t mg_mma_m64_kernel_fns(const void** out, uint32_t cap) noexcept;
} // namespace detail

namespace {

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
// [a, a + an) and [b, b + bn) intersect (byte ranges).
bool overlaps(const void* a, uint64_t an, const void* b, uint64_t bn) noexcept {
    const uintptr_t ao = reinterpret_cast<uintptr_t>(a), bo = reinterpret_cast<uintptr_t>(b);
    return ao < bo + bn && bo < ao + an;
}

// ---------------------------------------------------------------------------------------------------------------------
// Device helpers (bit-identical copies of mg_mma.cu's W4A16 helpers; separate TU, anonymous namespace)
// ---------------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ uint16_t f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16) | 0x40u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}
__device__ __forceinline__ float bf2f(uint16_t b) { return __uint_as_float(uint32_t(b) << 16); }

__device__ __forceinline__ void mma_bf16(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d;
    (void)a0;
    (void)a1;
    (void)a2;
    (void)a3;
    (void)b0;
    (void)b1;
    __trap();
#endif
}

__device__ __forceinline__ uint32_t w4_prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
    return d;
}

// Exact BF16x2 product (e2m1 * e4m3 is exactly representable; + (-0) keeps signed zeros / NaN).
__device__ __forceinline__ uint32_t w4_bf2_mul(uint32_t a, uint32_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t d;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(0x80008000u));
    return d;
#else
    const float lo = __uint_as_float(a << 16) * __uint_as_float(b << 16);
    const float hi = __uint_as_float(a & 0xFFFF0000u) * __uint_as_float(b & 0xFFFF0000u);
    return (__float_as_uint(lo) >> 16) | (__float_as_uint(hi) & 0xFFFF0000u);
#endif
}

// float8_e4m3fn byte -> BF16 bits (exact; == bf16(mg_e4m3_value(b))).
__device__ __forceinline__ uint32_t w4_e4m3_bf16(uint32_t b) {
    const uint32_t mag = b & 0x7Fu;
    uint32_t       r   = (mag << 4) + 0x3C00u;
    if (mag < 8u) r = __float_as_uint(__fmul_rn(__uint2float_rn(mag), 0.001953125f)) >> 16;
    if (mag == 0x7Fu) r = 0x7FC0u;
    return r | ((b & 0x80u) << 8);
}

// 8 E2M1 nibbles x BF16 block scale -> 4 BF16 pairs (prmt LUT; identical to mg_mma.cu w4_decode8).
__device__ __forceinline__ void w4_decode8(uint32_t w, uint32_t s2, uint32_t* o) {
    constexpr uint32_t kLoA = 0xC0800000u;
    constexpr uint32_t kLoB = 0xC0804000u;
    constexpr uint32_t kHiA = 0x3F3F3F00u;
    constexpr uint32_t kHiB = 0x40404040u;
    const uint32_t     sel0 = w & 0x7777u;
    const uint32_t     sel1 = (w >> 16) & 0x7777u;
    const uint32_t     l0 = w4_prmt(kLoA, kLoB, sel0), h0 = w4_prmt(kHiA, kHiB, sel0);
    const uint32_t     l1 = w4_prmt(kLoA, kLoB, sel1), h1 = w4_prmt(kHiA, kHiB, sel1);
    const uint32_t     w4 = w << 4;
    const uint32_t     m0 = w4_prmt(l0, h0, 0x5140u) | (w4_prmt(w4, w, 0xC080u) & 0x80008000u);
    const uint32_t     m1 = w4_prmt(l0, h0, 0x7362u) | (w4_prmt(w4, w, 0xD090u) & 0x80008000u);
    const uint32_t     m2 = w4_prmt(l1, h1, 0x5140u) | (w4_prmt(w4, w, 0xE0A0u) & 0x80008000u);
    const uint32_t     m3 = w4_prmt(l1, h1, 0x7362u) | (w4_prmt(w4, w, 0xF0B0u) & 0x80008000u);
    o[0]                  = w4_bf2_mul(m0, s2);
    o[1]                  = w4_bf2_mul(m1, s2);
    o[2]                  = w4_bf2_mul(m2, s2);
    o[3]                  = w4_bf2_mul(m3, s2);
}

// L2 cache policy "evict first, whole access" (createpolicy: f32 immediate fraction). Plain asm with no inputs: a
// warp-uniform constant the compiler may CSE / hoist; it should fold into the LDG's uniform-register memory
// descriptor, but if ptxas keeps it in 2 GPRs instead, the register-capped kM32 kP = 2 kernels (128 registers at
// MG_W4F_M32_2CTA=1, 255 at 0) spill first (LOCAL audit).
#if MG_W4F_L2_EVICT_FIRST
__device__ __forceinline__ uint64_t w4_l2_evict_first() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
#else
    return 0u;
#endif
}
#endif

// Streaming 16-byte weight load (read once: no L1 allocation, L1 stays with the re-read activations; L2 evict_first
// so the stream does not flush x / KV from the shared L2). MG_W4F_L2_EVICT_FIRST=0 MG_W4F_L2_256B=0 MG_W4F_VOLATILE=1
// emits exactly the legacy instruction.
__device__ __forceinline__ uint4 w4_ld_stream(const uint4* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && MG_W4F_L2_EVICT_FIRST
    uint4          v;
    const uint64_t g = static_cast<uint64_t>(__cvta_generic_to_global(p));
    MG_W4F_LD_ASM("ld.global.nc.L1::no_allocate.L2::cache_hint" MG_W4F_LD_PF ".v4.u32 {%0, %1, %2, %3}, [%4], %5;\n"
                  : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                  : "l"(g), "l"(w4_l2_evict_first()));
    return v;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint4          v;
    const uint64_t g = static_cast<uint64_t>(__cvta_generic_to_global(p));
    MG_W4F_LD_ASM("ld.global.nc.L1::no_allocate" MG_W4F_LD_PF ".v4.u32 {%0, %1, %2, %3}, [%4];\n"
                  : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                  : "l"(g));
    return v;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint4          v;
    const uint64_t g = static_cast<uint64_t>(__cvta_generic_to_global(p));
    MG_W4F_LD_ASM("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                  : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                  : "l"(g));
    return v;
#else
    return __ldg(p);
#endif
}

// Streaming 8-byte block-scale load (coalesced s8 path; each scale byte is read once per CTA). MG_W4F_SCALE_STREAM=0
// => __ldg (legacy). Note kWK = 2: warps wk = 0 / 1 read interleaved 8-byte slices of the same 32-byte sectors, which
// __ldg could merge in L1 and no_allocate re-requests from L2 (A/B).
__device__ __forceinline__ uint2 w4_ld_u2_stream(const uint2* p) {
#if MG_W4F_SCALE_STREAM && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && MG_W4F_L2_EVICT_FIRST
    uint2          v;
    const uint64_t g = static_cast<uint64_t>(__cvta_generic_to_global(p));
    MG_W4F_LD_ASM("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;\n"
                  : "=r"(v.x), "=r"(v.y)
                  : "l"(g), "l"(w4_l2_evict_first()));
    return v;
#elif MG_W4F_SCALE_STREAM && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint2          v;
    const uint64_t g = static_cast<uint64_t>(__cvta_generic_to_global(p));
    MG_W4F_LD_ASM("ld.global.nc.L1::no_allocate.v2.u32 {%0, %1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "l"(g));
    return v;
#else
    return __ldg(p);
#endif
}

// IEEE RN FP32 ops WITHOUT .ftz (the fast-math TU would otherwise flush / approximate).
__device__ __forceinline__ float w4_mul_rn(float a, float b) {
    float d;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}
__device__ __forceinline__ float w4_add_rn(float a, float b) {
    float d;
    asm("add.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}
__device__ __forceinline__ float w4_div_rn(float a, float b) {
    float d;
    asm("div.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}

// SwiGLU of the BF16 gate / up projections == mg_exact.cu mg_swiglu_kernel:
//   bf16(__fmul_rn(__fmul_rn(g, __fdiv_rn(1, __fadd_rn(1, expf(-g)))), u)).
// -g is an exact sign flip (== neg.f32). libdevice expf: the ftz-reflected variant differs from the strict one only by
// flushing a SUBNORMAL result (g > ~87.3) or a subnormal input (=> exp == 1 either way); 1 + e is 1.0f in both cases.
__device__ __forceinline__ uint16_t w4f_swiglu(uint16_t gb, uint16_t ub) {
    const float g   = bf2f(gb);
    const float u   = bf2f(ub);
    const float e   = __nv_expf(__uint_as_float(__float_as_uint(g) ^ 0x80000000u));
    const float sig = w4_div_rn(1.0f, w4_add_rn(1.0f, e));
    return f2bf(w4_mul_rn(w4_mul_rn(g, sig), u));
}

// ---------------------------------------------------------------------------------------------------------------------
// Argmax order on FP32 BITS (no float compare => immune to ftz): key = sign-magnitude -> two's-complement order with
// -0 == +0; NaN never enters. (key, id) better <=> key larger, or equal key and smaller id == mg_argmax_better.
// "none" = (-inf, kNoId): loses to every real candidate including a real -inf.
// ---------------------------------------------------------------------------------------------------------------------
constexpr uint32_t kNoneBits = 0xFF800000u;  // -inf
constexpr int32_t  kNoId     = 0x7FFFFFFF;

__device__ __forceinline__ int32_t am_key(uint32_t b) {
    return (b & 0x80000000u) != 0u ? -int32_t(b & 0x7FFFFFFFu) : int32_t(b);
}
__device__ __forceinline__ bool am_is_nan(uint32_t b) { return (b & 0x7FFFFFFFu) > 0x7F800000u; }
__device__ __forceinline__ void am_take(uint32_t vb, int32_t ib, uint32_t* va, int32_t* ia) {
    const int32_t kb = am_key(vb), ka = am_key(*va);
    if (kb > ka || (kb == ka && ib < *ia)) {
        *va = vb;
        *ia = ib;
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Fused W4A16 kernel
// ---------------------------------------------------------------------------------------------------------------------
constexpr uint32_t kThreads  = 256;  // 8 warps = kWN x kWK
constexpr uint32_t kChunk    = 128;  // K elements per warp chunk (== mg_mma.cu kW4Chunk)
constexpr uint32_t kRedSlots = 7;    // max (kWK - 1) * kWN over the tilings {8x1, 4x2, 2x4, 1x8}

constexpr int kEpiStore  = 0;
constexpr int kEpiSwiglu = 1;
constexpr int kEpiArgmax = 2;

// Weight prefetch depth (chunks in the register ring). Generic: x fragments of 16 rows take 64 registers (cur + next),
// so the ring stays shallow; R == 1 frees 32 of them. M32 (32 rows): MG_W4F_M32_2CTA=1 => 2 CTAs / SM at <= 128
// registers (x: 2 q-steps x 16 registers); 0 => one CTA per SM with up to 255 registers (x: 128). Starting points —
// tune with test_mg_decode_fused's bench. kM32 kP = 2 (gate_up_swiglu + qkvg at R = 17..32) = MG_W4F_M32_P2_DEPTH
// (default 2 = STACK 0 / LOCAL 0; each extra chunk holds 8 more live registers).
constexpr uint32_t w4f_depth(uint32_t p, bool r1, bool m32) {
    return r1 ? (p == 1u ? 6u : 4u) : (m32 ? (p == 1u ? 4u : uint32_t(MG_W4F_M32_P2_DEPTH)) : (p == 1u ? 3u : 2u));
}

// kM32 schedule gate per launcher (kEpiStore kP 1 = single, kEpiStore kP 2 = qkvg, kEpiSwiglu = gate_up_swiglu,
// kEpiArgmax = lm_head): true => __launch_bounds__(256, 2) + the one-q-step x pipeline, false => the pre-G6c 1-CTA / SM
// kernel. One place to narrow the switch (e.g. SwiGLU only) after an A/B.
template <int kEpi, uint32_t kP>
constexpr bool w4f_m32_2cta() {
    return MG_W4F_M32_2CTA != 0;
}
// __launch_bounds__ min CTAs / SM of a kM32 kernel (GB10: 65536 registers / SM => 2 x 256 threads <= 128 registers).
template <int kEpi, uint32_t kP>
constexpr int w4f_m32_min_ctas() {
    return w4f_m32_2cta<kEpi, kP>() ? 2 : 1;
}

// CTA waves on GB10 (48 SMs; kM32 = 2 CTAs / SM at MG_W4F_M32_2CTA=1, 1 at 0; others 2), TP = 2 decode shapes
// (K = 6656):
//   gate_up_swiglu N = 9984 : kWN 4 -> 312 CTAs = 3.25 waves at 2 CTAs / SM (kM32 2CTA and R <= 16) / 6.5 at 1.
//   qkvg q/g 2048 + k/v 128 : kWN 2 -> 128 + kWN 1 -> 16 = 144 CTAs = 1.5 waves at 2 CTAs / SM (last wave half
//                             empty) / 3.0 at 1; the 16 k / v CTAs carry half the bytes.
// kWN is NOT a free knob: kWK = 8 / kWN fixes the per-warp chunk set and the K-split reduction, so the only even split
// (kWN 2 for N = 9984: 624 CTAs = 13 waves) would change bits vs mg_nvfp4_w4a16_r16_mma unless mg_mma.cu's
// w4_cfg_wn changed in lockstep (shifting every r16 / G0 golden) — hence no override here.

// One CTA group: kP weights of identical (N, K) and tiling, outputs with a common ldo.
struct FSeg {
    const uint8_t* w0;
    const uint8_t* w1;
    const uint8_t* s0;
    const uint8_t* s1;
    void*          o0;
    void*          o1;
    float          sc0;
    float          sc1;
    uint32_t       N;
    uint32_t       ldo;
    uint32_t       wn;    // kWN of mg_w4f_cfg_wn(N); kWK = 8 / wn
    uint32_t       cta0;  // first CTA of this segment
};

struct FArgs {
    const uint16_t* x;
    uint32_t        ldx;
    uint32_t        K;
    uint32_t        R;        // 1..64 (17..32 only with kM32, 33..64 only with mg_w4f_m64_kernel)
    uint32_t        nseg;     // 1 or 2 (CTAs >= seg1.cta0 belong to seg1)
    int             out_f32;  // kEpiStore: 1 => F32 outputs, 0 => BF16
    FSeg            seg0;
    FSeg            seg1;
    uint32_t*       pv;       // kEpiArgmax: partial value bits [R][G]
    int32_t*        pi;       //             partial local ids  [R][G]
    uint32_t        G;        //             CTAs of the launch
};

// x rows held per lane: g (R == 1); g, g + 8 (R <= 16); g, g + 8, g + 16, g + 24 (kM32).
constexpr uint32_t w4f_xrows(bool r1, bool m32) { return r1 ? 1u : (m32 ? 4u : 2u); }

template <uint32_t kP>
struct WPtr {
    const uint4*    w[kP];  // weight row n0 + g as uint4 (chunk c, lane t: index 4 c + t)
    const uint16_t* s[kP];  // its block scales as u16  (chunk c, lane t: index 4 c + t; as uint2: index c)
};
template <uint32_t kP>
struct WSt {
    uint4 w[kP];  // 32 E2M1 nibbles: elements 32 t .. 32 t + 31 of the chunk (scales live in the group registers)
};
template <bool kR1, bool kM32>
struct XFr {
    uint4 x[w4f_xrows(kR1, kM32)][4];  // x row g + 8 j, elements 32 t + 8 q .. + 7
};
template <bool kR1, bool kM32>
struct XPtr {
    const uint4* p[w4f_xrows(kR1, kM32)];   // x row g + 8 j as uint4 (chunk c, lane t, q: index 16 c + 4 t + q)
    bool         ok[w4f_xrows(kR1, kM32)];  // row g + 8 j < R
};

template <uint32_t kP>
__device__ __forceinline__ void w4f_wload(WSt<kP>& st, const WPtr<kP>& P, bool n_ok, uint32_t c, uint32_t t,
                                          uint32_t C, uint32_t K) {
    const bool ok = n_ok && c < C && c * kChunk + 32u * t < K;  // this lane's 32 elements exist (K % 32 == 0)
#pragma unroll
    for (uint32_t p = 0; p < kP; ++p) st.w[p] = ok ? w4_ld_stream(P.w[p] + 4u * c + t) : make_uint4(0u, 0u, 0u, 0u);
}

// Raw block scales of the warp's own chunks i0 .. i0 + 3 (chunk wk + i kWK) — mg_mma.cu w4_sload. Coalesced (s8):
// lane t's uint2 = the 8 scale bytes of own chunk i0 + t (made per-lane by w4_scale_xpose). Fallback: lane t's own u16
// of chunks i0 .. i0 + 3, already final {x: chunk 0 | chunk 1 << 16, y: chunk 2 | chunk 3 << 16}. Missing => 0.
template <uint32_t kP>
__device__ __forceinline__ void w4f_sload(uint2 (&sr)[kP], const WPtr<kP>& P, bool n_ok, bool s8, uint32_t wk,
                                          uint32_t kwk, uint32_t i0, uint32_t t, uint32_t C, uint32_t K) {
    if (s8) {
        const uint32_t c  = wk + (i0 + t) * kwk;
        const bool     ok = n_ok && c < C;
#pragma unroll
        for (uint32_t p = 0; p < kP; ++p)
            sr[p] = ok ? w4_ld_u2_stream(reinterpret_cast<const uint2*>(P.s[p]) + c) : make_uint2(0u, 0u);
        return;
    }
#pragma unroll
    for (uint32_t p = 0; p < kP; ++p) {
        uint32_t h[4];
#pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) {
            const uint32_t c = wk + (i0 + j) * kwk;
            h[j] = (n_ok && c < C && c * kChunk + 32u * t < K) ? uint32_t(__ldg(P.s[p] + 4u * c + t)) : 0u;
        }
        sr[p] = make_uint2(h[0] | (h[1] << 16), h[2] | (h[3] << 16));
    }
}

// 4 x 4 u16 transpose inside each quad (== mg_mma.cu w4_scale_xpose; full-warp shuffles at warp-uniform call sites).
// In : lane t holds row t = A[t][0..3] (A[j][k] = u16 k of group chunk j) as {x: A[t][0] | A[t][1] << 16, y: A[t][2..3]}.
// Out: lane t holds column t = {x: A[0][t] | A[1][t] << 16, y: A[2][t] | A[3][t] << 16}.
__device__ __forceinline__ uint2 w4_scale_xpose(uint2 v, uint32_t t) {
    const bool     hi2  = (t & 2u) != 0u;
    const uint32_t r1   = __shfl_xor_sync(0xFFFFFFFFu, hi2 ? v.x : v.y, 2);
    const uint32_t P    = hi2 ? r1 : v.x;   // A[t & 1][2 (t >> 1) .. + 1]
    const uint32_t Q    = hi2 ? v.y : r1;   // A[(t & 1) + 2][same columns]
    const bool     odd  = (t & 1u) != 0u;
    const uint32_t lo2  = w4_prmt(P, Q, 0x5410u);
    const uint32_t hi2w = w4_prmt(P, Q, 0x7632u);
    const uint32_t r2   = __shfl_xor_sync(0xFFFFFFFFu, odd ? lo2 : hi2w, 1);
    const uint32_t keep = odd ? hi2w : lo2;  // rows (t & 1), (t & 1) + 2 of column t
    const uint32_t ev   = odd ? r2 : keep;   // rows 0, 2
    const uint32_t od   = odd ? keep : r2;   // rows 1, 3
    return make_uint2(w4_prmt(ev, od, 0x5410u), w4_prmt(ev, od, 0x7632u));
}

// u16 scale pair of group chunk j.
__device__ __forceinline__ uint32_t w4_group_scale(uint2 sg, uint32_t j) {
    const uint32_t v = j < 2u ? sg.x : sg.y;
    return (j & 1u) != 0u ? (v >> 16) : (v & 0xFFFFu);
}

template <bool kR1, bool kM32>
__device__ __forceinline__ void w4f_xload(XFr<kR1, kM32>& f, const XPtr<kR1, kM32>& X, uint32_t c, uint32_t t,
                                          uint32_t C, uint32_t K) {
    constexpr uint32_t kXR = w4f_xrows(kR1, kM32);
    const uint4        z   = make_uint4(0u, 0u, 0u, 0u);
    const bool         seg = c < C && c * kChunk + 32u * t < K;
    const uint32_t     xo  = 16u * c + 4u * t;
#pragma unroll
    for (uint32_t j = 0; j < kXR; ++j) {
#pragma unroll
        for (uint32_t q = 0; q < 4u; ++q) f.x[j][q] = (seg && X.ok[j]) ? __ldg(X.p[j] + xo + q) : z;
    }
}

// One chunk of every weight p: 8 MMA steps per m16 tile in mg_mma.cu's w4_compute order; every tile consumes the SAME
// decoded B fragments. s[p] = the lane's u16 scale pair of weight p for this chunk.
template <uint32_t kP, bool kR1, bool kM32>
__device__ __forceinline__ void w4f_compute(float (&acc)[kM32 ? 2 : 1][kP][4], const WSt<kP>& st,
                                            const XFr<kR1, kM32>& f, const uint32_t (&s)[kP]) {
    constexpr uint32_t kT = kM32 ? 2u : 1u;
#pragma unroll
    for (uint32_t p = 0; p < kP; ++p) {
        const uint32_t e0 = w4_e4m3_bf16(s[p] & 0xFFu), e1 = w4_e4m3_bf16((s[p] >> 8) & 0xFFu);
        const uint32_t s0 = e0 | (e0 << 16), s1 = e1 | (e1 << 16);
        const uint32_t wv[4] = {st.w[p].x, st.w[p].y, st.w[p].z, st.w[p].w};
#pragma unroll
        for (uint32_t q = 0; q < 4u; ++q) {
            uint32_t bq[4];
            w4_decode8(wv[q], q < 2u ? s0 : s1, bq);
#pragma unroll
            for (uint32_t tt = 0; tt < kT; ++tt) {
                const uint4& a  = f.x[2u * tt][q];  // A rows 16 tt + g
                uint32_t     b0 = 0u, b1 = 0u, b2 = 0u, b3 = 0u;  // A rows 16 tt + g + 8 (zero for R == 1)
                if constexpr (!kR1) {
                    const uint4& b = f.x[2u * tt + 1u][q];
                    b0             = b.x;
                    b1             = b.y;
                    b2             = b.z;
                    b3             = b.w;
                }
                mma_bf16(acc[tt][p], a.x, b0, a.y, b1, bq[0], bq[1]);  // step 2q
                mma_bf16(acc[tt][p], a.z, b2, a.w, b3, bq[2], bq[3]);  // step 2q + 1
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// kM32 one-q-step x pipeline (MG_W4F_M32_2CTA=1; 2 CTAs / SM => <= 128 registers)
// ---------------------------------------------------------------------------------------------------------------------
// x addressing as ONE row-g pointer + 32-bit uint4 offsets (3 registers instead of kXR = 4 row pointers = 8): x row
// g + 8 j, chunk c, lane t, step q is base[j * step + 16 c + 4 t + q] — the very uint4 XPtr::p[j] + 16 c + 4 t + q
// addresses (ldx % 8 == 0). A row >= R is never dereferenced (the ok select below), so its offset is not clamped. The
// offset is < 3 ldx + K / 8 + 4 < 2^32 because check_weight caps ldx at kMaxLdx = 2^30.
template <uint32_t kXR>
struct XQPtr {
    const uint4* base;     // x row g as uint4
    uint32_t     step;     // ldx: 8 rows in uint4 units
    bool         ok[kXR];  // row g + 8 j < R
};

// x fragments of ONE q-step: f[j] = x row g + 8 j, elements c * 128 + 32 t + 8 q .. + 7 (== XFr::x[j][q] of
// w4f_xload(c), same guard: missing chunk / lane tail / row >= R => 0).
template <uint32_t kXR>
__device__ __forceinline__ void w4f_xload_q(uint4 (&f)[kXR], const XQPtr<kXR>& X, uint32_t c, uint32_t q, uint32_t t,
                                            uint32_t C, uint32_t K) {
    const uint4    z   = make_uint4(0u, 0u, 0u, 0u);
    const bool     seg = c < C && c * kChunk + 32u * t < K;
    const uint32_t xo  = 16u * c + 4u * t + q;
#pragma unroll
    for (uint32_t j = 0; j < kXR; ++j) f[j] = (seg && X.ok[j]) ? __ldg(X.base + (xo + j * X.step)) : z;
}

// Step q (MMA steps 2 q, 2 q + 1) of one chunk for every weight p and both m16 tiles: the q-th E2M1 word of weight p is
// decoded once (w4_decode8, scale sq[p][q < 2 ? 0 : 1] == w4f_compute's q < 2 ? s0 : s1) and feeds both tiles with
// the operands of w4f_compute<kP, false, true>. Calling it for q = 0, 1, 2, 3 gives every accumulator chain (tt, p)
// steps 0..7 in order — w4f_compute's p-outer / q-inner loop only interleaves independent chains differently =>
// BITWISE equal. q must be a compile-time constant after unrolling (no dynamic register indexing => LOCAL 0).
template <uint32_t kP>
__device__ __forceinline__ void w4f_compute_q(float (&acc)[2][kP][4], const WSt<kP>& st, const uint4 (&x)[4],
                                              const uint32_t (&sq)[kP][2], uint32_t q) {
#pragma unroll
    for (uint32_t p = 0; p < kP; ++p) {
        const uint32_t wq = q == 0u ? st.w[p].x : (q == 1u ? st.w[p].y : (q == 2u ? st.w[p].z : st.w[p].w));
        uint32_t       bq[4];
        w4_decode8(wq, q < 2u ? sq[p][0] : sq[p][1], bq);
#pragma unroll
        for (uint32_t tt = 0; tt < 2u; ++tt) {
            const uint4& a = x[2u * tt];       // A rows 16 tt + g
            const uint4& b = x[2u * tt + 1u];  // A rows 16 tt + g + 8
            mma_bf16(acc[tt][p], a.x, b.x, a.y, b.y, bq[0], bq[1]);  // step 2q
            mma_bf16(acc[tt][p], a.z, b.z, a.w, b.w, bq[2], bq[3]);  // step 2q + 1
        }
    }
}

// grid = sum of the segments' CTAs, 256 threads.
template <int kEpi, uint32_t kP, uint32_t kD, bool kR1, bool kM32>
__launch_bounds__(kThreads, (kM32 ? w4f_m32_min_ctas<kEpi, kP>() : 2))
__global__ void mg_w4f_kernel(const FArgs a) {
    static_assert(kP == 1u || kP == 2u, "1 or 2 tiles per warp");
    static_assert(kEpi != kEpiSwiglu || kP == 2u, "SwiGLU pairs gate + up");
    static_assert(kEpi != kEpiArgmax || kP == 1u, "argmax runs on one weight");
    static_assert(kD >= 1u, "prefetch depth");
    static_assert(!(kR1 && kM32), "R == 1 and dual m16 are exclusive");
    constexpr uint32_t kT  = kM32 ? 2u : 1u;  // m16 tiles (rows 16 tt .. 16 tt + 15)
    constexpr uint32_t kXR = w4f_xrows(kR1, kM32);
    // kM32 at 2 CTAs / SM (MG_W4F_M32_2CTA): x pipelined one q-step ahead instead of one chunk ahead.
    constexpr bool kQPipe = kM32 && w4f_m32_2cta<kEpi, kP>();
    __shared__ __align__(16) float red[kRedSlots * kT * kP * 128u];

    const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const uint32_t g = lane >> 2, t = lane & 3u;
    // Segment of this CTA (field-wise selects: no dynamic indexing of the parameter block).
    const bool     sg     = a.nseg > 1u && blockIdx.x >= a.seg1.cta0;
    const uint32_t N      = sg ? a.seg1.N : a.seg0.N;
    const uint32_t wn_cnt = sg ? a.seg1.wn : a.seg0.wn;
    const uint32_t wk_cnt = 8u / wn_cnt;
    const uint32_t cta    = blockIdx.x - (sg ? a.seg1.cta0 : a.seg0.cta0);
    const uint32_t wn = warp % wn_cnt, wk = warp / wn_cnt;
    const uint32_t n0 = cta * (8u * wn_cnt) + 8u * wn;
    const uint32_t n  = n0 + g;
    const bool     n_ok = n < N;
    const uint32_t K = a.K, C = (K + kChunk - 1u) / kChunk, R = a.R;

    WPtr<kP>       P;
    const uint64_t nr = n_ok ? n : 0u;
    P.w[0] = reinterpret_cast<const uint4*>((sg ? a.seg1.w0 : a.seg0.w0) + nr * (K / 2u));
    P.s[0] = reinterpret_cast<const uint16_t*>((sg ? a.seg1.s0 : a.seg0.s0) + nr * (K / 16u));
    if constexpr (kP == 2u) {
        P.w[1] = reinterpret_cast<const uint4*>((sg ? a.seg1.w1 : a.seg0.w1) + nr * (K / 2u));
        P.s[1] = reinterpret_cast<const uint16_t*>((sg ? a.seg1.s1 : a.seg0.s1) + nr * (K / 16u));
    }
    [[maybe_unused]] XPtr<kR1, kM32> X;  // one-chunk x ring addressing (kQPipe uses XQPtr XQ instead)
    if constexpr (!kQPipe) {
#pragma unroll
        for (uint32_t j = 0; j < kXR; ++j) {
            const uint32_t r = g + 8u * j;
            X.ok[j]          = r < R;
            X.p[j]           = reinterpret_cast<const uint4*>(a.x + uint64_t(X.ok[j] ? r : 0u) * a.ldx);
        }
    }
    // Coalesced uint2 scale loads need every scale row 8-byte aligned and no partial chunk: K % 128 == 0 (row stride
    // K / 16 is then a multiple of 8, so the test is the same for every row => warp-uniform) and 8-byte aligned bases.
    uintptr_t sa = 0u;
#pragma unroll
    for (uint32_t p = 0; p < kP; ++p) sa |= reinterpret_cast<uintptr_t>(P.s[p]);
    const bool s8 = (K % kChunk) == 0u && (sa & 7u) == 0u;

    float acc[kT][kP][4];
#pragma unroll
    for (uint32_t tt = 0; tt < kT; ++tt) {
#pragma unroll
        for (uint32_t p = 0; p < kP; ++p) acc[tt][p][0] = acc[tt][p][1] = acc[tt][p][2] = acc[tt][p][3] = 0.0f;
    }

    // Chunks of this warp: c_i = wk + i * kWK, i < nmy (== mg_mma.cu's `for (c = wk; c < C; c += kWK)`).
    const uint32_t nmy = wk < C ? (C - wk + wk_cnt - 1u) / wk_cnt : 0u;
    WSt<kP>        ring[kD];
#pragma unroll
    for (uint32_t d = 0; d < kD; ++d) w4f_wload(ring[d], P, n_ok, wk + d * wk_cnt, t, C, K);
    uint2 sraw[kP], sgrp[kP];  // scales: next group (raw), current group (per-lane, chunks i & ~3 .. + 3)
    w4f_sload<kP>(sraw, P, n_ok, s8, wk, wk_cnt, 0u, t, C, K);
#pragma unroll
    for (uint32_t p = 0; p < kP; ++p) sgrp[p] = make_uint2(0u, 0u);
    if constexpr (kQPipe) {
        // kM32, 2 CTAs / SM: x fragments ping-pong between two q-step buffers (2 x 4 uint4 = 32 registers instead of
        // the 128 of a cur + next chunk ring). Step q of chunk c reads xb[q & 1] while xb[(q + 1) & 1] receives step
        // q + 1 (after q = 3: step 0 of the next own chunk c + kWK — zeros past the end, like w4f_xload). 4 steps per
        // chunk => every chunk starts in xb[0] (no register moves across the d unroll / the i0 back-edge).
        XQPtr<kXR> XQ;
        XQ.base = reinterpret_cast<const uint4*>(a.x + uint64_t(g) * a.ldx);  // g < 8 < 17 <= R: a real row
        XQ.step = a.ldx;
#pragma unroll
        for (uint32_t j = 0; j < kXR; ++j) XQ.ok[j] = g + 8u * j < R;
        uint4 xb[2][kXR];
        w4f_xload_q<kXR>(xb[0], XQ, wk, 0u, t, C, K);
        for (uint32_t i0 = 0; i0 < nmy; i0 += kD) {
#pragma unroll
            for (uint32_t d = 0; d < kD; ++d) {
                const uint32_t i = i0 + d;
                if (i < nmy) {  // warp-uniform
                    const uint32_t c = wk + i * wk_cnt;
                    if ((i & 3u) == 0u) {  // warp-uniform: new scale group (all 32 lanes shuffle)
#pragma unroll
                        for (uint32_t p = 0; p < kP; ++p) sgrp[p] = s8 ? w4_scale_xpose(sraw[p], t) : sraw[p];
                        w4f_sload<kP>(sraw, P, n_ok, s8, wk, wk_cnt, i + 4u, t, C, K);  // 4 own chunks ahead
                    }
                    uint32_t sq[kP][2];  // BF16x2 block scales of this chunk (== w4f_compute's s0 / s1 of weight p)
#pragma unroll
                    for (uint32_t p = 0; p < kP; ++p) {
                        const uint32_t sc = w4_group_scale(sgrp[p], i & 3u);
                        const uint32_t e0 = w4_e4m3_bf16(sc & 0xFFu), e1 = w4_e4m3_bf16((sc >> 8) & 0xFFu);
                        sq[p][0]          = e0 | (e0 << 16);
                        sq[p][1]          = e1 | (e1 << 16);
                    }
#pragma unroll
                    for (uint32_t q = 0; q < 4u; ++q) {
                        if (q < 3u) w4f_xload_q<kXR>(xb[(q + 1u) & 1u], XQ, c, q + 1u, t, C, K);  // one q-step ahead
                        else w4f_xload_q<kXR>(xb[0], XQ, c + wk_cnt, 0u, t, C, K);  // step 0 of the next own chunk
                        w4f_compute_q<kP>(acc, ring[d], xb[q & 1u], sq, q);
                    }
                    w4f_wload(ring[d], P, n_ok, c + kD * wk_cnt, t, C, K);  // refill: kD chunks ahead
                }
            }
        }
    } else {
        XFr<kR1, kM32> xc;
        w4f_xload(xc, X, wk, t, C, K);
        for (uint32_t i0 = 0; i0 < nmy; i0 += kD) {
#pragma unroll
            for (uint32_t d = 0; d < kD; ++d) {
                const uint32_t i = i0 + d;
                if (i < nmy) {  // warp-uniform
                    const uint32_t c = wk + i * wk_cnt;
                    if ((i & 3u) == 0u) {  // warp-uniform: new scale group (all 32 lanes shuffle)
#pragma unroll
                        for (uint32_t p = 0; p < kP; ++p) sgrp[p] = s8 ? w4_scale_xpose(sraw[p], t) : sraw[p];
                        w4f_sload<kP>(sraw, P, n_ok, s8, wk, wk_cnt, i + 4u, t, C, K);  // 4 own chunks ahead
                    }
                    uint32_t sc[kP];
#pragma unroll
                    for (uint32_t p = 0; p < kP; ++p) sc[p] = w4_group_scale(sgrp[p], i & 3u);
                    XFr<kR1, kM32> xn;
                    w4f_xload(xn, X, c + wk_cnt, t, C, K);                     // x one chunk ahead
                    w4f_compute<kP, kR1, kM32>(acc, ring[d], xc, sc);
                    w4f_wload(ring[d], P, n_ok, c + kD * wk_cnt, t, C, K);   // refill: kD chunks ahead
                    xc = xn;
                }
            }
        }
    }

    // Fixed-order intra-CTA K reduction per tile: acc_0 + p_1 + p_2 + ... (left to right, non-ftz) — mg_mma.cu order.
    if (wk_cnt > 1u) {  // CTA-uniform
        if (wk != 0u) {
#pragma unroll
            for (uint32_t tt = 0; tt < kT; ++tt) {
#pragma unroll
                for (uint32_t p = 0; p < kP; ++p) {
                    float* q = red + ((((wk - 1u) * wn_cnt + wn) * kT + tt) * kP + p) * 128u + lane * 4u;
                    *reinterpret_cast<float4*>(q) =
                        make_float4(acc[tt][p][0], acc[tt][p][1], acc[tt][p][2], acc[tt][p][3]);
                }
            }
        }
        __syncthreads();
        if (wk == 0u) {
            for (uint32_t j = 1; j < wk_cnt; ++j) {
#pragma unroll
                for (uint32_t tt = 0; tt < kT; ++tt) {
#pragma unroll
                    for (uint32_t p = 0; p < kP; ++p) {
                        const float4 v = *reinterpret_cast<const float4*>(
                            red + ((((j - 1u) * wn_cnt + wn) * kT + tt) * kP + p) * 128u + lane * 4u);
                        acc[tt][p][0] = w4_add_rn(acc[tt][p][0], v.x);
                        acc[tt][p][1] = w4_add_rn(acc[tt][p][1], v.y);
                        acc[tt][p][2] = w4_add_rn(acc[tt][p][2], v.z);
                        acc[tt][p][3] = w4_add_rn(acc[tt][p][3], v.w);
                    }
                }
            }
        }
    }
    const bool live = wk == 0u;  // warps holding final sums (no early return: the argmax epilogue syncs again)

    // C fragment of tile tt: acc[tt][p][0, 1] = row 16 tt + g, columns n0 + 2t, + 1; acc[tt][p][2, 3] = row
    // 16 tt + g + 8, same columns.
    if constexpr (kEpi == kEpiStore || kEpi == kEpiSwiglu) {
        const uint32_t ldo = sg ? a.seg1.ldo : a.seg0.ldo;
        void* const    o0  = sg ? a.seg1.o0 : a.seg0.o0;
        const float    sc0 = sg ? a.seg1.sc0 : a.seg0.sc0;
        if (live) {
#pragma unroll
            for (uint32_t tt = 0; tt < kT; ++tt) {
#pragma unroll
                for (uint32_t i = 0; i < 4u; ++i) {
                    const uint32_t r  = 16u * tt + (i < 2u ? g : g + 8u);
                    const uint32_t cn = n0 + 2u * t + (i & 1u);
                    if (r < R && cn < N) {
                        const uint64_t o = uint64_t(r) * ldo + cn;
                        if constexpr (kEpi == kEpiSwiglu) {
                            const float    sc1 = sg ? a.seg1.sc1 : a.seg0.sc1;
                            const uint16_t gb  = f2bf(w4_mul_rn(acc[tt][0][i], sc0));
                            const uint16_t ub  = f2bf(w4_mul_rn(acc[tt][kP - 1u][i], sc1));
                            static_cast<uint16_t*>(o0)[o] = w4f_swiglu(gb, ub);
                        } else {
#pragma unroll
                            for (uint32_t p = 0; p < kP; ++p) {
                                void* const op = p == 0u ? o0 : (sg ? a.seg1.o1 : a.seg0.o1);
                                const float y =
                                    w4_mul_rn(acc[tt][p][i], p == 0u ? sc0 : (sg ? a.seg1.sc1 : a.seg0.sc1));
                                if (a.out_f32 != 0) static_cast<float*>(op)[o] = y;
                                else static_cast<uint16_t*>(op)[o] = f2bf(y);
                            }
                        }
                    }
                }
            }
        }
    }

    if constexpr (kEpi == kEpiArgmax) {
        constexpr uint32_t  kAmRows = 16u * kT;  // rows per CTA partial table
        __shared__ uint32_t am_v[8u * kAmRows];
        __shared__ int32_t  am_i[8u * kAmRows];
        const float         sc0 = a.seg0.sc0;
        uint32_t            bv[2u * kT];  // slot s = rows 16 (s >> 1) + g + 8 (s & 1)
        int32_t             bi[2u * kT];
#pragma unroll
        for (uint32_t s = 0; s < 2u * kT; ++s) {
            bv[s] = kNoneBits;
            bi[s] = kNoId;
        }
#pragma unroll
        for (uint32_t tt = 0; tt < kT; ++tt) {
#pragma unroll
            for (uint32_t i = 0; i < 4u; ++i) {
                const uint32_t s  = 2u * tt + (i < 2u ? 0u : 1u);
                const uint32_t r  = 16u * tt + (i < 2u ? g : g + 8u);
                const uint32_t cn = n0 + 2u * t + (i & 1u);
                if (live && r < R && cn < N) {
                    const uint32_t yb = __float_as_uint(w4_mul_rn(acc[tt][0][i], sc0));  // == the r16 F32 logit bits
                    if (!am_is_nan(yb)) am_take(yb, int32_t(cn), &bv[s], &bi[s]);
                }
            }
        }
        // Quad (t = 0..3) reduction per row; a total order => the tree shape cannot change the winner.
#pragma unroll
        for (int off = 1; off <= 2; off <<= 1) {
#pragma unroll
            for (uint32_t s = 0; s < 2u * kT; ++s) {
                const uint32_t ov = __shfl_xor_sync(0xFFFFFFFFu, bv[s], off);
                const int32_t  oi = __shfl_xor_sync(0xFFFFFFFFu, bi[s], off);
                am_take(ov, oi, &bv[s], &bi[s]);
            }
        }
        if (live && t == 0u) {
#pragma unroll
            for (uint32_t s = 0; s < 2u * kT; ++s) {
                const uint32_t row          = 16u * (s >> 1) + g + 8u * (s & 1u);
                am_v[wn * kAmRows + row] = bv[s];
                am_i[wn * kAmRows + row] = bi[s];
            }
        }
        __syncthreads();
        if (threadIdx.x < R) {
            const uint32_t row = threadIdx.x;
            uint32_t       v   = kNoneBits;
            int32_t        id  = kNoId;
            for (uint32_t w = 0; w < wn_cnt; ++w) am_take(am_v[w * kAmRows + row], am_i[w * kAmRows + row], &v, &id);
            a.pv[uint64_t(row) * a.G + blockIdx.x] = v;
            a.pi[uint64_t(row) * a.G + blockIdx.x] = id;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Quad-m16 (kM64, R = 33..64) fused kernel — weights streamed / decoded ONCE for up to 64 rows
// ---------------------------------------------------------------------------------------------------------------------
constexpr uint32_t kM64Tiles = 4;  // m16 tiles (rows 16 tt .. 16 tt + 15)

// Weight prefetch depth of the kM64 kernel: no x ring (x fragments are loaded tile by tile right before the MMAs), so
// the register budget goes to 4 (kP = 1: 16 floats) / 8 (kP = 2: 32 floats) accumulator tiles + decoded B fragments.
constexpr uint32_t w4f_m64_depth(uint32_t p) { return p == 1u ? 3u : 2u; }

// One chunk's weight uint4 + u16 scale pair -> B fragments of MMA steps 0..7 (b[4 q + 0, 1] = step 2 q, b[4 q + 2, 3]
// = step 2 q + 1) — exactly the per-q w4_decode8 of w4f_compute, done once for all tiles.
__device__ __forceinline__ void w4f_decode_chunk(const uint4& wq, uint32_t s, uint32_t (&b)[16]) {
    const uint32_t e0 = w4_e4m3_bf16(s & 0xFFu);
    const uint32_t e1 = w4_e4m3_bf16((s >> 8) & 0xFFu);
    const uint32_t s0 = e0 | (e0 << 16);
    const uint32_t s1 = e1 | (e1 << 16);
    w4_decode8(wq.x, s0, b + 0);
    w4_decode8(wq.y, s0, b + 4);
    w4_decode8(wq.z, s1, b + 8);
    w4_decode8(wq.w, s1, b + 12);
}

// grid = sum of the segments' CTAs, 256 threads, R = 33..64 (any R <= 64 is correct). Per tile tt the MMA operands,
// the step / chunk order and the K-split reduction are those of mg_w4f_kernel on x + 16 tt ldx => BITWISE equal.
template <int kEpi, uint32_t kP, uint32_t kD>
__launch_bounds__(kThreads, 1)
__global__ void mg_w4f_m64_kernel(const FArgs a) {
    static_assert(kP == 1u || kP == 2u, "1 or 2 tiles per warp");
    static_assert(kEpi != kEpiSwiglu || kP == 2u, "SwiGLU pairs gate + up");
    static_assert(kEpi != kEpiArgmax || kP == 1u, "argmax runs on one weight");
    static_assert(kD >= 1u, "prefetch depth");
    constexpr uint32_t kT = kM64Tiles;
    // ONE tile's K-split partials (reused tile after tile): <= 7 KB.
    __shared__ __align__(16) float red[kRedSlots * kP * 128u];

    const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const uint32_t g = lane >> 2, t = lane & 3u;
    const bool     sg     = a.nseg > 1u && blockIdx.x >= a.seg1.cta0;
    const uint32_t N      = sg ? a.seg1.N : a.seg0.N;
    const uint32_t wn_cnt = sg ? a.seg1.wn : a.seg0.wn;
    const uint32_t wk_cnt = 8u / wn_cnt;
    const uint32_t cta    = blockIdx.x - (sg ? a.seg1.cta0 : a.seg0.cta0);
    const uint32_t wn = warp % wn_cnt, wk = warp / wn_cnt;
    const uint32_t n0 = cta * (8u * wn_cnt) + 8u * wn;
    const uint32_t n  = n0 + g;
    const bool     n_ok = n < N;
    const uint32_t K = a.K, C = (K + kChunk - 1u) / kChunk, R = a.R;
    const uint32_t nt = (R + 15u) / 16u;  // live m16 tiles (CTA-uniform)

    WPtr<kP>       P;
    const uint64_t nr = n_ok ? n : 0u;
    P.w[0] = reinterpret_cast<const uint4*>((sg ? a.seg1.w0 : a.seg0.w0) + nr * (K / 2u));
    P.s[0] = reinterpret_cast<const uint16_t*>((sg ? a.seg1.s0 : a.seg0.s0) + nr * (K / 16u));
    if constexpr (kP == 2u) {
        P.w[1] = reinterpret_cast<const uint4*>((sg ? a.seg1.w1 : a.seg0.w1) + nr * (K / 2u));
        P.s[1] = reinterpret_cast<const uint16_t*>((sg ? a.seg1.s1 : a.seg0.s1) + nr * (K / 16u));
    }
    const uint4*   xv  = reinterpret_cast<const uint4*>(a.x);  // row r, chunk c, lane t, q: r ldx4 + 16 c + 4 t + q
    const uint64_t ld4 = a.ldx / 8u;
    uintptr_t      sa  = 0u;
#pragma unroll
    for (uint32_t p = 0; p < kP; ++p) sa |= reinterpret_cast<uintptr_t>(P.s[p]);
    const bool s8 = (K % kChunk) == 0u && (sa & 7u) == 0u;

    float acc[kT][kP][4];
#pragma unroll
    for (uint32_t tt = 0; tt < kT; ++tt) {
#pragma unroll
        for (uint32_t p = 0; p < kP; ++p) acc[tt][p][0] = acc[tt][p][1] = acc[tt][p][2] = acc[tt][p][3] = 0.0f;
    }

    const uint32_t nmy = wk < C ? (C - wk + wk_cnt - 1u) / wk_cnt : 0u;
    WSt<kP>        ring[kD];
#pragma unroll
    for (uint32_t d = 0; d < kD; ++d) w4f_wload(ring[d], P, n_ok, wk + d * wk_cnt, t, C, K);
    uint2 sraw[kP], sgrp[kP];
    w4f_sload<kP>(sraw, P, n_ok, s8, wk, wk_cnt, 0u, t, C, K);
#pragma unroll
    for (uint32_t p = 0; p < kP; ++p) sgrp[p] = make_uint2(0u, 0u);
    const uint4 z = make_uint4(0u, 0u, 0u, 0u);
    for (uint32_t i0 = 0; i0 < nmy; i0 += kD) {
#pragma unroll
        for (uint32_t d = 0; d < kD; ++d) {
            const uint32_t i = i0 + d;
            if (i < nmy) {  // warp-uniform
                const uint32_t c = wk + i * wk_cnt;
                if ((i & 3u) == 0u) {  // warp-uniform: new scale group (all 32 lanes shuffle)
#pragma unroll
                    for (uint32_t p = 0; p < kP; ++p) sgrp[p] = s8 ? w4_scale_xpose(sraw[p], t) : sraw[p];
                    w4f_sload<kP>(sraw, P, n_ok, s8, wk, wk_cnt, i + 4u, t, C, K);  // 4 own chunks ahead
                }
                uint32_t bq[kP][16];  // decoded ONCE, fed to every live tile
#pragma unroll
                for (uint32_t p = 0; p < kP; ++p)
                    w4f_decode_chunk(ring[d].w[p], w4_group_scale(sgrp[p], i & 3u), bq[p]);
                w4f_wload(ring[d], P, n_ok, c + kD * wk_cnt, t, C, K);  // refill: kD chunks ahead
                const bool     seg = c * kChunk + 32u * t < K;          // lane's 32 elements exist (c < C here)
                const uint64_t xo  = 16u * uint64_t(c) + 4u * t;
#pragma unroll
                for (uint32_t tt = 0; tt < kT; ++tt) {
                    if (tt < nt) {  // CTA-uniform
                        const uint32_t ra = 16u * tt + g, rb = ra + 8u;
                        const bool     oa = seg && ra < R, ob = seg && rb < R;
                        uint4          xa[4], xb[4];  // A rows 16 tt + g / 16 tt + g + 8 (L1 / L2 resident)
#pragma unroll
                        for (uint32_t q = 0; q < 4u; ++q) {
                            xa[q] = oa ? __ldg(xv + uint64_t(ra) * ld4 + xo + q) : z;
                            xb[q] = ob ? __ldg(xv + uint64_t(rb) * ld4 + xo + q) : z;
                        }
#pragma unroll
                        for (uint32_t p = 0; p < kP; ++p) {
#pragma unroll
                            for (uint32_t q = 0; q < 4u; ++q) {
                                mma_bf16(acc[tt][p], xa[q].x, xb[q].x, xa[q].y, xb[q].y, bq[p][4u * q],
                                         bq[p][4u * q + 1u]);  // step 2q
                                mma_bf16(acc[tt][p], xa[q].z, xb[q].z, xa[q].w, xb[q].w, bq[p][4u * q + 2u],
                                         bq[p][4u * q + 3u]);  // step 2q + 1
                            }
                        }
                    }
                }
            }
        }
    }

    // Fixed-order K reduction (acc_0 + p_1 + p_2 + ..., non-ftz) tile by tile through ONE tile-sized buffer.
    if (wk_cnt > 1u) {  // CTA-uniform
#pragma unroll
        for (uint32_t tt = 0; tt < kT; ++tt) {
            if (tt < nt) {  // CTA-uniform: every thread reaches both barriers
                if (wk != 0u) {
#pragma unroll
                    for (uint32_t p = 0; p < kP; ++p) {
                        float* q = red + (((wk - 1u) * wn_cnt + wn) * kP + p) * 128u + lane * 4u;
                        *reinterpret_cast<float4*>(q) =
                            make_float4(acc[tt][p][0], acc[tt][p][1], acc[tt][p][2], acc[tt][p][3]);
                    }
                }
                __syncthreads();
                if (wk == 0u) {
                    for (uint32_t j = 1; j < wk_cnt; ++j) {
#pragma unroll
                        for (uint32_t p = 0; p < kP; ++p) {
                            const float4 v = *reinterpret_cast<const float4*>(
                                red + (((j - 1u) * wn_cnt + wn) * kP + p) * 128u + lane * 4u);
                            acc[tt][p][0] = w4_add_rn(acc[tt][p][0], v.x);
                            acc[tt][p][1] = w4_add_rn(acc[tt][p][1], v.y);
                            acc[tt][p][2] = w4_add_rn(acc[tt][p][2], v.z);
                            acc[tt][p][3] = w4_add_rn(acc[tt][p][3], v.w);
                        }
                    }
                }
                __syncthreads();  // buffer free for the next tile
            }
        }
    }
    const bool live = wk == 0u;

    if constexpr (kEpi == kEpiStore || kEpi == kEpiSwiglu) {
        const uint32_t ldo = sg ? a.seg1.ldo : a.seg0.ldo;
        void* const    o0  = sg ? a.seg1.o0 : a.seg0.o0;
        const float    sc0 = sg ? a.seg1.sc0 : a.seg0.sc0;
        if (live) {
#pragma unroll
            for (uint32_t tt = 0; tt < kT; ++tt) {
#pragma unroll
                for (uint32_t i = 0; i < 4u; ++i) {
                    const uint32_t r  = 16u * tt + (i < 2u ? g : g + 8u);
                    const uint32_t cn = n0 + 2u * t + (i & 1u);
                    if (r < R && cn < N) {
                        const uint64_t o = uint64_t(r) * ldo + cn;
                        if constexpr (kEpi == kEpiSwiglu) {
                            const float    sc1 = sg ? a.seg1.sc1 : a.seg0.sc1;
                            const uint16_t gb  = f2bf(w4_mul_rn(acc[tt][0][i], sc0));
                            const uint16_t ub  = f2bf(w4_mul_rn(acc[tt][kP - 1u][i], sc1));
                            static_cast<uint16_t*>(o0)[o] = w4f_swiglu(gb, ub);
                        } else {
#pragma unroll
                            for (uint32_t p = 0; p < kP; ++p) {
                                void* const op = p == 0u ? o0 : (sg ? a.seg1.o1 : a.seg0.o1);
                                const float y =
                                    w4_mul_rn(acc[tt][p][i], p == 0u ? sc0 : (sg ? a.seg1.sc1 : a.seg0.sc1));
                                if (a.out_f32 != 0) static_cast<float*>(op)[o] = y;
                                else static_cast<uint16_t*>(op)[o] = f2bf(y);
                            }
                        }
                    }
                }
            }
        }
    }

    if constexpr (kEpi == kEpiArgmax) {
        constexpr uint32_t  kAmRows = 16u * kT;  // 64 rows per CTA partial table
        __shared__ uint32_t am_v[8u * kAmRows];
        __shared__ int32_t  am_i[8u * kAmRows];
        const float         sc0 = a.seg0.sc0;
        uint32_t            bv[2u * kT];  // slot s = rows 16 (s >> 1) + g + 8 (s & 1)
        int32_t             bi[2u * kT];
#pragma unroll
        for (uint32_t s = 0; s < 2u * kT; ++s) {
            bv[s] = kNoneBits;
            bi[s] = kNoId;
        }
#pragma unroll
        for (uint32_t tt = 0; tt < kT; ++tt) {
#pragma unroll
            for (uint32_t i = 0; i < 4u; ++i) {
                const uint32_t s  = 2u * tt + (i < 2u ? 0u : 1u);
                const uint32_t r  = 16u * tt + (i < 2u ? g : g + 8u);
                const uint32_t cn = n0 + 2u * t + (i & 1u);
                if (live && r < R && cn < N) {
                    const uint32_t yb = __float_as_uint(w4_mul_rn(acc[tt][0][i], sc0));  // == the r16 F32 logit bits
                    if (!am_is_nan(yb)) am_take(yb, int32_t(cn), &bv[s], &bi[s]);
                }
            }
        }
#pragma unroll
        for (int off = 1; off <= 2; off <<= 1) {
#pragma unroll
            for (uint32_t s = 0; s < 2u * kT; ++s) {
                const uint32_t ov = __shfl_xor_sync(0xFFFFFFFFu, bv[s], off);
                const int32_t  oi = __shfl_xor_sync(0xFFFFFFFFu, bi[s], off);
                am_take(ov, oi, &bv[s], &bi[s]);
            }
        }
        if (live && t == 0u) {
#pragma unroll
            for (uint32_t s = 0; s < 2u * kT; ++s) {
                const uint32_t row       = 16u * (s >> 1) + g + 8u * (s & 1u);
                am_v[wn * kAmRows + row] = bv[s];
                am_i[wn * kAmRows + row] = bi[s];
            }
        }
        __syncthreads();
        if (threadIdx.x < R) {
            const uint32_t row = threadIdx.x;
            uint32_t       v   = kNoneBits;
            int32_t        id  = kNoId;
            for (uint32_t w = 0; w < wn_cnt; ++w) am_take(am_v[w * kAmRows + row], am_i[w * kAmRows + row], &v, &id);
            a.pv[uint64_t(row) * a.G + blockIdx.x] = v;
            a.pi[uint64_t(row) * a.G + blockIdx.x] = id;
        }
    }
}

// Per-row reduction of the CTA partials: grid rows, 256 threads. Same "none" semantics as mg_argmax_exact.
constexpr uint32_t kFinThreads = 256;
__global__ void mg_w4f_argmax_final_kernel(const uint32_t* __restrict__ pv, const int32_t* __restrict__ pi,
                                           uint32_t G, int32_t vocab_offset, int32_t* __restrict__ out_ids,
                                           float* __restrict__ out_vals) {
    __shared__ uint32_t sv[kFinThreads / 32u];
    __shared__ int32_t  si[kFinThreads / 32u];
    const uint32_t      r  = blockIdx.x;
    uint32_t            bv = kNoneBits;
    int32_t             bi = kNoId;
    for (uint32_t j = threadIdx.x; j < G; j += kFinThreads) am_take(pv[uint64_t(r) * G + j], pi[uint64_t(r) * G + j], &bv, &bi);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint32_t ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        const int32_t  oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        am_take(ov, oi, &bv, &bi);
    }
    if ((threadIdx.x & 31u) == 0u) {
        sv[threadIdx.x >> 5] = bv;
        si[threadIdx.x >> 5] = bi;
    }
    __syncthreads();
    if (threadIdx.x != 0u) return;
    for (uint32_t w = 1; w < kFinThreads / 32u; ++w) am_take(sv[w], si[w], &bv, &bi);
    if (bi == kNoId) {
        out_ids[r] = vocab_offset;
        if (out_vals != nullptr) out_vals[r] = __uint_as_float(0x7FC00000u);
    } else {
        out_ids[r] = vocab_offset + bi;
        if (out_vals != nullptr) out_vals[r] = __uint_as_float(bv);
    }
}

// Test hook: the fused SwiGLU epilogue elementwise.
__global__ void mg_w4f_swiglu_test_kernel(const uint16_t* __restrict__ gate, const uint16_t* __restrict__ up,
                                          uint16_t* __restrict__ out, uint32_t n) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += uint64_t(gridDim.x) * blockDim.x)
        out[i] = w4f_swiglu(gate[i], up[i]);
}

// ---------------------------------------------------------------------------------------------------------------------
// Host side
// ---------------------------------------------------------------------------------------------------------------------
template <int kEpi, uint32_t kP>
void w4f_launch(cudaStream_t st, const FArgs& a, uint32_t grid) {
    if (a.R == 1u) {
        mg_w4f_kernel<kEpi, kP, w4f_depth(kP, true, false), true, false><<<grid, kThreads, 0, st>>>(a);
    } else if (a.R <= kMgMaxRows) {
        mg_w4f_kernel<kEpi, kP, w4f_depth(kP, false, false), false, false><<<grid, kThreads, 0, st>>>(a);
    } else if (a.R <= kMgW4fMaxRows) {  // 17..32 rows: dual m16, weights streamed once
        mg_w4f_kernel<kEpi, kP, w4f_depth(kP, false, true), false, true><<<grid, kThreads, 0, st>>>(a);
    } else {  // 33..64 rows: quad m16 (kM64), weights streamed once
        mg_w4f_m64_kernel<kEpi, kP, w4f_m64_depth(kP)><<<grid, kThreads, 0, st>>>(a);
    }
}

FSeg make_seg(const MgNvfp4Weight& w0, const MgNvfp4Weight* w1, void* o0, void* o1, uint32_t ldo, uint32_t cta0) {
    FSeg s{};
    s.w0   = w0.w;
    s.s0   = w0.s_block;
    s.sc0  = w0.scalar_scale;
    s.w1   = w1 != nullptr ? w1->w : nullptr;
    s.s1   = w1 != nullptr ? w1->s_block : nullptr;
    s.sc1  = w1 != nullptr ? w1->scalar_scale : 1.0f;
    s.o0   = o0;
    s.o1   = o1;
    s.N    = w0.n;
    s.ldo  = ldo;
    s.wn   = mg_w4f_cfg_wn(w0.n);
    s.cta0 = cta0;
    return s;
}

// Largest accepted ldx (BF16 elements): keeps the kM32 one-q-step pipeline's 32-bit x offsets (XQPtr) exact.
constexpr uint32_t kMaxLdx = 1u << 30;

// Shape / pointer / alignment checks of one weight against x (same codes as mg_nvfp4_w4a16_r16_mma).
Status check_weight(const char* fn, const uint16_t* x, const MgNvfp4Weight& w, uint32_t ldx) {
    if (w.w == nullptr || w.s_block == nullptr) return bad(fn, "null weight pointer");
    if (w.n == 0u || w.k == 0u || w.k % 16u != 0u) return bad(fn, "w.n == 0 or w.k % 16 != 0");
    if (ldx < w.k) return bad(fn, "ldx < w.k");
    if (ldx > kMaxLdx) return unsupported(fn, "ldx > 2^30");
    if (!mg_nvfp4_w4a16_r16_mma_eligible(x, w, ldx))
        return unsupported(fn, "needs w.k % 32 == 0, 16-byte aligned x / w.w, ldx % 8 == 0, 2-byte aligned s_block");
    return Status::Ok();
}

uint64_t x_bytes(uint32_t rows, uint32_t ldx, uint32_t k) noexcept { return (uint64_t(rows - 1u) * ldx + k) * 2u; }
uint64_t o_bytes(uint32_t rows, uint32_t ldo, uint32_t n, uint64_t es) noexcept {
    return (uint64_t(rows - 1u) * ldo + n) * es;
}

} // namespace

// =====================================================================================================================
// Launchers
// =====================================================================================================================
Status mg_nvfp4_w4a16_single_mma(cudaStream_t stream, const uint16_t* x_bf16, const MgNvfp4Weight& w, void* out,
                                 DType out_dtype, uint32_t rows, uint32_t ldo, uint32_t ldx) {
    constexpr const char* fn = "mg_nvfp4_w4a16_single_mma";
    if (rows == 0u) return Status::Ok();
    if (rows > kMgMaxPrefillRows) return bad(fn, "rows > kMgMaxPrefillRows");
    if (out_dtype != DType::BF16 && out_dtype != DType::F32) return unsupported(fn, "out_dtype must be BF16 or F32");
    if (x_bf16 == nullptr || out == nullptr) return bad(fn, "null pointer");
    if (ldx == 0u) ldx = w.k;
    if (ldo == 0u) ldo = w.n;
    if (Status s = check_weight(fn, x_bf16, w, ldx); !s.ok()) return s;
    if (ldo < w.n) return bad(fn, "ldo < w.n");
    const uint64_t es = out_dtype == DType::F32 ? 4u : 2u;
    if (!aligned(out, es)) return bad(fn, "out must be aligned to its element size");
    if (overlaps(x_bf16, x_bytes(rows, ldx, w.k), out, o_bytes(rows, ldo, w.n, es))) return bad(fn, "out aliases x");

    FArgs a{};
    a.ldx     = ldx;
    a.K       = w.k;
    a.nseg    = 1u;
    a.out_f32 = out_dtype == DType::F32 ? 1 : 0;
    const uint32_t grid = mg_w4f_ctas(w.n);
    for (uint32_t r0 = 0; r0 < rows; r0 += kMgW4fPassRows) {
        a.x    = x_bf16 + uint64_t(r0) * ldx;
        a.R    = std::min(kMgW4fPassRows, rows - r0);
        a.seg0 = make_seg(w, nullptr, static_cast<uint8_t*>(out) + uint64_t(r0) * ldo * es, nullptr, ldo, 0u);
        w4f_launch<kEpiStore, 1u>(stream, a, grid);
        if (Status s = launch_status(fn); !s.ok()) return s;
    }
    return Status::Ok();
}

Status mg_nvfp4_qkvg_w4a16_mma(cudaStream_t stream, const uint16_t* x_bf16, const MgNvfp4Weight& wq,
                               const MgNvfp4Weight& wk, const MgNvfp4Weight& wv, const MgNvfp4Weight& wg,
                               uint16_t* q_out_bf16, uint16_t* k_out_bf16, uint16_t* v_out_bf16, uint16_t* g_out_bf16,
                               uint32_t rows, uint32_t ldx) {
    constexpr const char* fn = "mg_nvfp4_qkvg_w4a16_mma";
    if (rows == 0u) return Status::Ok();
    if (rows > kMgMaxPrefillRows) return bad(fn, "rows > kMgMaxPrefillRows");
    if (x_bf16 == nullptr || q_out_bf16 == nullptr || k_out_bf16 == nullptr || v_out_bf16 == nullptr ||
        g_out_bf16 == nullptr)
        return bad(fn, "null pointer");
    if (ldx == 0u) ldx = wq.k;
    const MgNvfp4Weight* ws[4]   = {&wq, &wk, &wv, &wg};
    uint16_t* const      outs[4] = {q_out_bf16, k_out_bf16, v_out_bf16, g_out_bf16};
    for (uint32_t i = 0; i < 4u; ++i) {
        if (Status s = check_weight(fn, x_bf16, *ws[i], ldx); !s.ok()) return s;
        if (ws[i]->k != wq.k) return bad(fn, "q / k / v / gate must share K");
        if (!aligned(outs[i], 2u)) return bad(fn, "outputs must be 2-byte aligned");
        if (overlaps(x_bf16, x_bytes(rows, ldx, wq.k), outs[i], o_bytes(rows, ws[i]->n, ws[i]->n, 2u)))
            return bad(fn, "an output aliases x");
    }
    if (wq.n != wg.n) return unsupported(fn, "q and gate must have the same N (paired tiles)");
    if (wk.n != wv.n) return unsupported(fn, "k and v must have the same N (paired tiles)");

    FArgs a{};
    a.ldx     = ldx;
    a.K       = wq.k;
    a.nseg    = 2u;
    a.out_f32 = 0;
    const uint32_t c0 = mg_w4f_ctas(wq.n), c1 = mg_w4f_ctas(wk.n);
    for (uint32_t r0 = 0; r0 < rows; r0 += kMgW4fPassRows) {
        a.x    = x_bf16 + uint64_t(r0) * ldx;
        a.R    = std::min(kMgW4fPassRows, rows - r0);
        a.seg0 = make_seg(wq, &wg, q_out_bf16 + uint64_t(r0) * wq.n, g_out_bf16 + uint64_t(r0) * wg.n, wq.n, 0u);
        a.seg1 = make_seg(wk, &wv, k_out_bf16 + uint64_t(r0) * wk.n, v_out_bf16 + uint64_t(r0) * wv.n, wk.n, c0);
        w4f_launch<kEpiStore, 2u>(stream, a, c0 + c1);
        if (Status s = launch_status(fn); !s.ok()) return s;
    }
    return Status::Ok();
}

Status mg_nvfp4_gate_up_swiglu_w4a16_mma(cudaStream_t stream, const uint16_t* x_bf16, const MgNvfp4Weight& w_gate,
                                         const MgNvfp4Weight& w_up, uint16_t* out_bf16, uint32_t rows, uint32_t ldo,
                                         uint32_t ldx) {
    constexpr const char* fn = "mg_nvfp4_gate_up_swiglu_w4a16_mma";
    if (rows == 0u) return Status::Ok();
    if (rows > kMgMaxPrefillRows) return bad(fn, "rows > kMgMaxPrefillRows");
    if (x_bf16 == nullptr || out_bf16 == nullptr) return bad(fn, "null pointer");
    if (ldx == 0u) ldx = w_gate.k;
    if (ldo == 0u) ldo = w_gate.n;
    if (Status s = check_weight(fn, x_bf16, w_gate, ldx); !s.ok()) return s;
    if (Status s = check_weight(fn, x_bf16, w_up, ldx); !s.ok()) return s;
    if (w_gate.n != w_up.n || w_gate.k != w_up.k) return unsupported(fn, "gate and up must have the same [N, K]");
    if (ldo < w_gate.n) return bad(fn, "ldo < w.n");
    if (!aligned(out_bf16, 2u)) return bad(fn, "out must be 2-byte aligned");
    if (overlaps(x_bf16, x_bytes(rows, ldx, w_gate.k), out_bf16, o_bytes(rows, ldo, w_gate.n, 2u)))
        return bad(fn, "out aliases x");

    FArgs a{};
    a.ldx     = ldx;
    a.K       = w_gate.k;
    a.nseg    = 1u;
    a.out_f32 = 0;
    const uint32_t grid = mg_w4f_ctas(w_gate.n);
    for (uint32_t r0 = 0; r0 < rows; r0 += kMgW4fPassRows) {
        a.x    = x_bf16 + uint64_t(r0) * ldx;
        a.R    = std::min(kMgW4fPassRows, rows - r0);
        a.seg0 = make_seg(w_gate, &w_up, out_bf16 + uint64_t(r0) * ldo, nullptr, ldo, 0u);
        w4f_launch<kEpiSwiglu, 2u>(stream, a, grid);
        if (Status s = launch_status(fn); !s.ok()) return s;
    }
    return Status::Ok();
}

Status mg_nvfp4_lm_head_argmax_w4a16_mma(cudaStream_t stream, const uint16_t* x_bf16, const MgNvfp4Weight& w,
                                         int32_t* out_ids_i32, float* out_vals_f32, uint32_t rows,
                                         int32_t vocab_offset, void* workspace, uint64_t workspace_bytes,
                                         uint32_t ldx) {
    constexpr const char* fn = "mg_nvfp4_lm_head_argmax_w4a16_mma";
    if (rows == 0u) return Status::Ok();
    if (rows > kMgW4fPassRows) return bad(fn, "rows > kMgW4fPassRows (64)");
    if (x_bf16 == nullptr || out_ids_i32 == nullptr || workspace == nullptr) return bad(fn, "null pointer");
    if (ldx == 0u) ldx = w.k;
    if (Status s = check_weight(fn, x_bf16, w, ldx); !s.ok()) return s;
    if (w.n > uint32_t(INT32_MAX) - 1u) return bad(fn, "w.n too large for int32 ids");
    if (vocab_offset < 0) return bad(fn, "vocab_offset < 0");
    if (int64_t(vocab_offset) + int64_t(w.n) > int64_t(INT32_MAX)) return bad(fn, "vocab_offset + w.n overflows int32");
    if (!aligned(workspace, 4u) || !aligned(out_ids_i32, 4u) || (out_vals_f32 != nullptr && !aligned(out_vals_f32, 4u)))
        return bad(fn, "workspace / outputs must be 4-byte aligned");
    if (workspace_bytes < mg_nvfp4_lm_head_argmax_workspace_bytes(w.n, rows))
        return bad(fn, "workspace_bytes < mg_nvfp4_lm_head_argmax_workspace_bytes(w.n, rows)");

    const uint32_t G = mg_w4f_ctas(w.n);
    FArgs          a{};
    a.x       = x_bf16;
    a.ldx     = ldx;
    a.K       = w.k;
    a.R       = rows;
    a.nseg    = 1u;
    a.out_f32 = 1;
    a.seg0    = make_seg(w, nullptr, nullptr, nullptr, w.n, 0u);
    a.pv      = static_cast<uint32_t*>(workspace);
    a.pi      = reinterpret_cast<int32_t*>(static_cast<uint8_t*>(workspace) + 4ull * rows * G);  // [rows][G] each
    a.G       = G;
    w4f_launch<kEpiArgmax, 1u>(stream, a, G);
    if (Status s = launch_status(fn); !s.ok()) return s;
    mg_w4f_argmax_final_kernel<<<rows, kFinThreads, 0, stream>>>(a.pv, a.pi, G, vocab_offset, out_ids_i32,
                                                                 out_vals_f32);
    return launch_status(fn);
}

Status mg_decode_fused_swiglu_epilogue_for_test(cudaStream_t stream, const uint16_t* gate_bf16, const uint16_t* up_bf16,
                                                uint16_t* out_bf16, uint32_t n) {
    constexpr const char* fn = "mg_decode_fused_swiglu_epilogue_for_test";
    if (n == 0u) return Status::Ok();
    if (gate_bf16 == nullptr || up_bf16 == nullptr || out_bf16 == nullptr) return bad(fn, "null pointer");
    if (n > (1u << 31)) return bad(fn, "n > 2^31");
    const uint32_t grid = std::min<uint32_t>((n + 255u) / 256u, 4096u);
    mg_w4f_swiglu_test_kernel<<<grid, 256u, 0, stream>>>(gate_bf16, up_bf16, out_bf16, n);
    return launch_status(fn);
}

Status mg_decode_fused_kernel_attrs_for_test(uint32_t* max_local_bytes, uint32_t* max_regs, uint32_t* num_kernels) {
    constexpr const char* fn = "mg_decode_fused_kernel_attrs_for_test";
    if (max_local_bytes == nullptr || max_regs == nullptr || num_kernels == nullptr) return bad(fn, "null out");
    // 14 + 4 quad-m16 kernels of this TU + the 4 dual-m16 and 4 quad-m16 mg_nvfp4_w4a16_r16_mma kernels of mg_mma.cu
    // = 26.
    const void* fns[26] = {
        reinterpret_cast<const void*>(&mg_w4f_kernel<kEpiStore, 1u, w4f_depth(1u, false, false), false, false>),
        reinterpret_cast<const void*>(&mg_w4f_kernel<kEpiStore, 1u, w4f_depth(1u, true, false), true, false>),
        reinterpret_cast<const void*>(&mg_w4f_kernel<kEpiStore, 1u, w4f_depth(1u, false, true), false, true>),
        reinterpret_cast<const void*>(&mg_w4f_kernel<kEpiStore, 2u, w4f_depth(2u, false, false), false, false>),
        reinterpret_cast<const void*>(&mg_w4f_kernel<kEpiStore, 2u, w4f_depth(2u, true, false), true, false>),
        reinterpret_cast<const void*>(&mg_w4f_kernel<kEpiStore, 2u, w4f_depth(2u, false, true), false, true>),
        reinterpret_cast<const void*>(&mg_w4f_kernel<kEpiSwiglu, 2u, w4f_depth(2u, false, false), false, false>),
        reinterpret_cast<const void*>(&mg_w4f_kernel<kEpiSwiglu, 2u, w4f_depth(2u, true, false), true, false>),
        reinterpret_cast<const void*>(&mg_w4f_kernel<kEpiSwiglu, 2u, w4f_depth(2u, false, true), false, true>),
        reinterpret_cast<const void*>(&mg_w4f_kernel<kEpiArgmax, 1u, w4f_depth(1u, false, false), false, false>),
        reinterpret_cast<const void*>(&mg_w4f_kernel<kEpiArgmax, 1u, w4f_depth(1u, true, false), true, false>),
        reinterpret_cast<const void*>(&mg_w4f_kernel<kEpiArgmax, 1u, w4f_depth(1u, false, true), false, true>),
        reinterpret_cast<const void*>(&mg_w4f_argmax_final_kernel),
        reinterpret_cast<const void*>(&mg_w4f_swiglu_test_kernel),
        reinterpret_cast<const void*>(&mg_w4f_m64_kernel<kEpiStore, 1u, w4f_m64_depth(1u)>),
        reinterpret_cast<const void*>(&mg_w4f_m64_kernel<kEpiStore, 2u, w4f_m64_depth(2u)>),
        reinterpret_cast<const void*>(&mg_w4f_m64_kernel<kEpiSwiglu, 2u, w4f_m64_depth(2u)>),
        reinterpret_cast<const void*>(&mg_w4f_m64_kernel<kEpiArgmax, 1u, w4f_m64_depth(1u)>),
        nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, nullptr,
    };
    uint32_t nfns = 18u;
    nfns += detail::mg_mma_m32_kernel_fns(fns + nfns, 4u);
    nfns += detail::mg_mma_m64_kernel_fns(fns + nfns, 4u);
    uint32_t       mx_lb = 0u, mx_regs = 0u, count = 0u;
    for (uint32_t k = 0; k < nfns; ++k) {
        const void*        f = fns[k];
        cudaFuncAttributes fa{};
        const cudaError_t  e = cudaFuncGetAttributes(&fa, f);
        if (e != cudaSuccess) {
            (void)cudaGetLastError();
            return Status::Err(ErrorCode::BackendError, std::string(fn) + ": " + cudaGetErrorString(e));
        }
        mx_lb   = std::max(mx_lb, static_cast<uint32_t>(fa.localSizeBytes));
        mx_regs = std::max(mx_regs, static_cast<uint32_t>(fa.numRegs));
        ++count;
    }
    *max_local_bytes = mx_lb;
    *max_regs        = mx_regs;
    *num_kernels     = count;
    return Status::Ok();
}

Status mg_decode_fused_m32_attrs_for_test(MgW4fM32Attrs* out) {
    constexpr const char* fn = "mg_decode_fused_m32_attrs_for_test";
    if (out == nullptr) return bad(fn, "null out");
    // Order == MgW4fM32Attrs: single (store kP 1), qkvg (store kP 2), gate_up_swiglu, lm_head argmax.
    const void* fns[kMgW4fM32Kernels] = {
        reinterpret_cast<const void*>(&mg_w4f_kernel<kEpiStore, 1u, w4f_depth(1u, false, true), false, true>),
        reinterpret_cast<const void*>(&mg_w4f_kernel<kEpiStore, 2u, w4f_depth(2u, false, true), false, true>),
        reinterpret_cast<const void*>(&mg_w4f_kernel<kEpiSwiglu, 2u, w4f_depth(2u, false, true), false, true>),
        reinterpret_cast<const void*>(&mg_w4f_kernel<kEpiArgmax, 1u, w4f_depth(1u, false, true), false, true>),
    };
    const bool pipe[kMgW4fM32Kernels] = {w4f_m32_2cta<kEpiStore, 1u>(), w4f_m32_2cta<kEpiStore, 2u>(),
                                         w4f_m32_2cta<kEpiSwiglu, 2u>(), w4f_m32_2cta<kEpiArgmax, 1u>()};
    const int  mins[kMgW4fM32Kernels] = {w4f_m32_min_ctas<kEpiStore, 1u>(), w4f_m32_min_ctas<kEpiStore, 2u>(),
                                         w4f_m32_min_ctas<kEpiSwiglu, 2u>(), w4f_m32_min_ctas<kEpiArgmax, 1u>()};
    MgW4fM32Attrs r{};
    r.two_cta = uint32_t(MG_W4F_M32_2CTA);
    for (uint32_t k = 0; k < kMgW4fM32Kernels; ++k) {
        cudaFuncAttributes fa{};
        int                nb = 0;
        cudaError_t        e  = cudaFuncGetAttributes(&fa, fns[k]);
        if (e == cudaSuccess) e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, fns[k], int(kThreads), 0);
        if (e != cudaSuccess) {
            (void)cudaGetLastError();
            return Status::Err(ErrorCode::BackendError, std::string(fn) + ": " + cudaGetErrorString(e));
        }
        r.q_pipe[k]      = pipe[k] ? 1u : 0u;
        r.min_ctas[k]    = static_cast<uint32_t>(mins[k]);  // the __launch_bounds__ min CTAs / SM
        r.regs[k]        = static_cast<uint32_t>(fa.numRegs);
        r.local_bytes[k] = static_cast<uint32_t>(fa.localSizeBytes);
        r.ctas_per_sm[k] = static_cast<uint32_t>(std::max(nb, 0));
    }
    *out = r;
    return Status::Ok();
}

const char* mg_decode_fused_load_config_for_test() noexcept {
    return "MG_W4F_L2_EVICT_FIRST=" MG_W4F_STR(MG_W4F_L2_EVICT_FIRST)
           " MG_W4F_L2_256B=" MG_W4F_STR(MG_W4F_L2_256B)
           " MG_W4F_VOLATILE=" MG_W4F_STR(MG_W4F_VOLATILE)
           " MG_W4F_SCALE_STREAM=" MG_W4F_STR(MG_W4F_SCALE_STREAM)
           " MG_W4F_M32_P2_DEPTH=" MG_W4F_STR(MG_W4F_M32_P2_DEPTH)
           " MG_W4F_M32_2CTA=" MG_W4F_STR(MG_W4F_M32_2CTA);
}

} // namespace stator::muse_glimmer::kernels
