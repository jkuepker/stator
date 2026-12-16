// tests/property/prop_nvfp4_kernels.cu — randomized property suite for the Qwen4 v0.3.0 NVFP4_G16 routed-expert
// kernels (stator::qwen4::nvfp4): exact IEEE-strict GEMV / MoE and the SM121 expert-grouped MMA fast path.
//
// Properties (every GPU output / scratch buffer carries 256-byte 0xA5 canaries before and after the payload):
//   P0 (pure CPU, always runs) two-level quantisation invariants for random (E, N, K) and weight distributions
//      (normal, heavy-tailed outliers, all-zero experts, subnormal-scale blocks, alternating signs): no E4M3 NaN /
//      negative scale codes, 16-byte aligned F32 tensor scales after a zero pad, bind_projection / bind_stacked
//      zero-copy slicing (+ rejection of a 1-byte-short view), bf16(s_block * q) == double(s_block) * double(q)
//      losslessly, and |w - w_fp64| <= 1.125 * block_amax / 6 + s_tensor * 2^-9.
//   P1 G0 rows-exact: every row of an R-row nvfp4_moe_exact (R = 1..8) is BITWISE identical to a 1-row call on that
//      row (out, hc_x, logits, ids, weights) for random E / top_k / D / I / I_s / hf_bitwise / hc_fuse, including tied
//      and NaN router logits.
//   P2 nvfp4_gemv_exact and nvfp4_moe_exact vs the FP64 dequant oracle (w = s_tensor * s_block * q, weights ~ 1/sqrt(K)):
//      max_abs <= 2e-2.
//   P3 nvfp4_moe_mma (rows in [8, 160], tile-edge biased; skewed routing included) vs nvfp4_moe_exact_chunked: taken,
//      rel_l2 <= 4e-3 and max_abs <= 2e-2 on out / hc_x, router logits / ids / weights BITWISE, fused HcWrite BITWISE ==
//      qw4_hc_write applied to the MMA path's own out.
//   P4 random disable spellings of STATOR_NO_V03_NVFP4_MMA or rows 1..7 => false, err OK, outputs untouched; row
//      permutation invariance (BITWISE for nvfp4_moe_exact_chunked, rel_l2 <= 4e-3 for nvfp4_moe_mma).
//   P5 vectorized NVFP4 GEMV (K in {256, 512, 2048}) vs FP64 oracle + G0 R=1..8 bitwise parity.
//   P6 exhaustive 4,096-pair (e2m1, e4m3) device test proving SM121 hardware PTX dequant matches scalar
//      qw4_e4m3_to_f32 * qw4nm_e2m1_to_f32 bit-for-bit (including -0, E4M3 subnormals, and NaN 0x7F/0xFF).
//   P7 adaptive tile_m = 4 / 32 / 64 parity (nvfp4_moe_mma vs nvfp4_moe_exact_chunked across rows covering
//      grouped Warp-GEMV {8, 16, 32}, 256-thread BM=32 {33, 64, 128, 256, 1024}, BM=64 {1025, 1088}) + ws
//      monotonicity across 32/1024 + 16B/2B weight alignment fallback.
//   P8 grouped Warp-GEMV (`qw4_nvfp4_moe_grouped_gemv`) & 256-thread BM=32 deep property suite: rows in
//      {8, 12, 16, 24, 32} (including 5..9-pair expert hotspots, invalid expert ids, K > 2048 __ldg fallback),
//      STATOR_NO_V06_MOE_GROUPED_GEMV=1 -> bm16 fallback, 256-thread BM=32 across {33, 64, 128, 256, 1024}, and
//      dense workspace monotonicity across 32/1024.
//   P9 SM121 mxf4nvf4.block_scale.scale_vec::4X.m16n8k64 empirical fragment & scale {tidA, tidB, byte_id} probe
//      + 0-ULP exactness proof against scalar FP32 oracle for exact E2M1 x UE4M3 inputs.
//   P10 qw4_nvfp4_moe_mma mxf4nvf4 vs W4A16 BF16 MMA reference across rows={33, 64, 128, 512, 1024, 1088}
//      (gate_up + down) + STATOR_NO_V07_HW_FP4_MMA=1 rollback + paired A-B-B-A timing speedup benchmark.
//   P11 v0.8.0 nvfp4_dense_gemm_w4a8 (NVFP4 -> FP8 row dequant + cuBLASLt FP8 GEMM, rows >= 32): dequant scratch
//      BITWISE == host mirror (no E4M3 NaN codes, all-zero rows -> finite 1e-30 scale), y vs FP64 over the device-
//      quantized operands (tight) and vs the true FP64 NVFP4 oracle (W4A8 bound), random shapes (2-pass K > 4096) +
//      Qwen4 [8192, 2048] / [256, 8192] / [512, 2048], out_f32 / BF16, fused HcWrite, s_tensor vs tensor_scale,
//      prequantized_x sibling sharing, and the decline contract (rows < 32, k % 64, missing / undersized / misaligned
//      scratch, STATOR_NO_V08_NVFP4_DENSE_W4A8 / STATOR_NO_V06_FP8_DENSE_TC): false, err OK, nothing written.
//   P12 v0.8.0 16-row exact GEMV slices: rows 9..33 (12 / 13 @ K = 2048 around the 48 KiB default SMEM limit, 16 @
//      K = 1024 / 2048 / 4096 / 8192) BITWISE == 1-row calls (strided x / y, out_f32, strided HcWrite) + FP64 oracle;
//      shared-expert QuantKind dispatch (None / FP8_PerRow / NVFP4_G16, mixed) in nvfp4_moe_exact(_chunked) and
//      nvfp4_moe_mma (rows 1 / 16 / 48) vs per-stage and end-to-end FP64 oracles, tensor-core stage evidence from
//      scratch, unsupported QuantKind => InvalidArgument, G0 rows-exact (R = 8 vs 1-row BITWISE) with NVFP4 / FP8
//      shared experts; K % 256 != 0 (scalar dot path) and K = 1984 / 2112 (opt-in SMEM vs __ldg) 16-row slices.
//   P13 v0.9.0 vec16 exact kernels: STATOR_NO_V09_NVFP4_VEC16 live toggling (never cached); G0 R = 1..16 BITWISE
//      == 1-row calls + FP64 oracle (<= 2e-2) for Qwen4 dims (256x8192, 8192x256, 512x2048, 2048x512, 8192x2048,
//      4096x2048, 2048x4096, 640x2048) and every lanes/row geometry (2..16-lane sub-warps, 1 warp, 2 / 4 / 8 warps,
//      partial final steps, N % rows-per-block != 0, 16B / 4B x rows, x + 4 / 8 B); w + 2 / 4 / 8 B and s_block + 1 B
//      fall back BITWISE == the rollback output; x + 2 B => InvalidArgument; rollback G0; nvfp4_swiglu_gemv_exact
//      g / u / h BITWISE == gemv + gemv + swiglu (R = 1..16, sub-warp / 1-warp / multi-warp, unfused fallback,
//      rollback); nvfp4_gemv_multi_exact BITWISE == separate calls (QKV [4096, 512, 512], 2- / 3- / 4-way mixed
//      geometries at K = 256 / 512 / 2048 / 4096 / 8192, misaligned projection, rollback); nvfp4_moe_exact at
//      D = 2048 / I = 512 / I_s = 512 with NVFP4 shared experts: R-row == 1-row BITWISE and fused shared expert ==
//      unfused BITWISE; cold-cap CUDA Graph capture of every vec16 family (no attribute call, cap un-armed, BITWISE
//      == uncaptured) and warm capture.
//   P14 v0.11.0: every STATOR_NO_V11_* flag re-read live; LOCAL: 0 (cudaFuncAttributes::localSizeBytes) of every vec16
//      exact kernel and the grouped vec16 / W4A8 MMA kernels; R = 9..16 8-row slicing BITWISE ==
//      STATOR_NO_V11_B16_GEMV=1 (gemv BF16 / F32 / hc_fuse with padded strides, multi QKV, fused swiglu) and its cold /
//      warm CUDA Graph capture (gemv R=16, swiglu R=16, multi [4096, 512, 512] R=16); nvfp4_moe_mma rows 8..32 with the
//      grouped vec16 GEMV + small-row shared shortcuts vs STATOR_NO_V11_GROUPED_V16=1 (P7 tolerance vs exact_chunked,
//      routing / sh_gate BITWISE, fused shared sh_g / sh_u / sh_h BITWISE); rows == 1 union skip BITWISE ==
//      STATOR_NO_V11_R1_MOE_TUNING=1 (union scratch untouched) and 8-lane routed down at D = 2048 / I = 512 (tolerance +
//      G0); W4A8 rcp scaling vs STATOR_NO_V11_W4A8_FAST=1.
//   P15 v0.12.0: every STATOR_NO_V12_* flag re-read live + geometry; LOCAL: 0 of the single-read b16 kernels and
//      qw4_bf16_gemv_fast<1|2|4|8>; R = 9..16 single-weight-read GEMV (L = 2 / 4 / 8 / 16 / 32 / 64, partial tiles /
//      blocks, L >= 128 fallback, random shapes, BF16 / F32, padded y, 4-byte-aligned x rows) BITWISE == 1-row calls AND
//      == STATOR_NO_V12_B16_SINGLE_READ=1 (with and without STATOR_NO_V11_B16_GEMV=1) AND == STATOR_NO_V11_B16_GEMV=1
//      alone; fused HcWrite (L = 8 / 16 / 64, padded strides) likewise; multi-GEMV (all single-read, and split
//      single-read + L = 128 partitions) BITWISE == per-projection 1-row calls and the rollbacks; fused SwiGLU g / u / h
//      likewise; cold / warm CUDA Graph capture with single-read on BITWISE == uncaptured rollback; routed gate_up L = 32
//      at D = 2048 / I = 512: R = 3 / 8 BITWISE == 1-row calls, tolerance vs STATOR_NO_V12_MOE_GU_L32=1 (L = 64), and
//      BITWISE where the tuning is inactive; Qwen4Kernels::bf16_gemv fast path (P.key / P.value [8192, 1024], uneven
//      lanes, `__ldg` x, F32, HcWrite, random) R = 1..8 BITWISE == 1-row calls AND == STATOR_NO_V12_BF16_GEMV_FAST=1.
//   P18 v0.18.0 vec16 V2 exact decode / verify kernels (qw4_nvfp4_gemv_v18<R>, qw4_nvfp4_moe_{gate_up,down}_v18<R>,
//      R = 1..4): STATOR_NO_V18_NVFP4_GEMV_V2 / STATOR_NO_V18_MOE_EXACT_V2 re-read live (set && != "0" disables);
//      LOCAL: 0 + numRegs <= 128 of all 12 V2 kernels; R = 1..4 0-bit parity V2 == rollback (flags toggled live) AND
//      G0 (row t of the R-row call == the 1-row call, BITWISE) for nvfp4_gemv_exact (L = 2..32, odd N, N = rows / block
//      +- 1, partial passes, K up to 16384 [__ldg staging], strided / offset x, padded y, F32, fused HcWrite; L = 64 and
//      s_block + 2 B => rollback kernel, still BITWISE), nvfp4_gemv_multi_exact (V2 + v0.9.0 split launches) and
//      nvfp4_moe_exact (gate_up / down at Qwen4 and small / partial-block dims, skewed routing => n_act = R, rows == 1
//      direct slots, gate_up L = 64 under STATOR_NO_V12_MOE_GU_L32=1) + direct nvfp4_moe_{gate_up,down}_exact calls on
//      strided / +4 B activations BITWISE == the layer's h / y_experts.
//   P19 v0.19.0 rows 5..6 (c = 1 MTP verify at K = 4, 5): qw4_nvfp4_gemv_v18<5|6>, qw4_nvfp4_moe_{gate_up,down}_v18<5|6>
//      (N = 1, x-outer) and qw4_nvfp4_{gemv,swiglu}_v16<5|6, true>: STATOR_NO_V19_R56_V18_EXACT re-read live and
//      independent of the v0.18.0 flags; LOCAL: 0 (10 kernels) + numRegs <= 128 (6 V2 kernels); R = 1..6 G0 and
//      0-bit parity vs BOTH the v0.19.0 rollback (`<8, false>`) and the v0.18.0 rollbacks, for nvfp4_gemv_exact in every
//      staging regime (FP32 / BF16 / opt-in BF16 at k = 4096 [armed cap >= 48 KiB checked] / global at k >= 6144),
//      fused HcWrite, multi-GEMV (V2 + v0.9.0 split incl. L = 64 rest partitions), fused SwiGLU and nvfp4_moe_exact
//      (incl. n_act = R and tied routing, direct gate_up / down calls).
//   P23 v0.22.0 native mxf4nvf4 MoE: STATOR_NO_V22_MXF4_MOE / STATOR_V22_MXF4_TERMS live + byte-fit proofs (CPU);
//      STACK / LOCAL 0, <= 128 regs, <= 48 KiB static SMEM, >= 2 blocks / SM over all 11 V22 kernels; quantiser record
//      reconstruction bound (|x / s_row - sum s_t q_t| <= s_last, NaN rows); direct gate_up / down T = 1..3 accuracy vs
//      FP64 (monotone in T), DownRing == DownInPlace == DownAres BITWISE, Inf / NaN rows not poisoning others; end to
//      end rows > 1024: V22 taken (+ terms toggle), rollback / preserve_h BITWISE == W4A8 V2, declines, nvfp4_moe_mma.
//   P24 v0.24.0 TP = 2 (routed d_ff = 256 per rank) + 1K prefill: STATOR_NO_V24_{MXF4_TP2, MXF4_1K, MOE_EXACT_TP2} live;
//      STACK / LOCAL 0, <= 128 regs of down_ares_bm64_v22<1 | 2, 256> + w4a8_down_ares_bm64<256>; K = 256 DownAres ==
//      DownRing == DownInPlace BITWISE, W4A8 down_ares<256> == baseline BITWISE; d_ff = 256 V22 at rows > 1024 and the
//      1K window (rows 512 / 777 / 1024) with BITWISE rollbacks (== STATOR_NO_V22_MXF4_MOE=1); rows outside [512, 1024]
//      BITWISE unaffected; nvfp4_moe_mma layers (hc_fuse on / off, T = 1 / 2) vs exact; MOE_EXACT_V2 D = 2048 /
//      I = 256 R = 1..8 G0 + V2 == rollback with the 32-lane TP = 2 gate_up and under its rollback.
//
// Seed / trials: SplitMix64; `--seed <u64>` / `--seed=<u64>` / STATOR_PROP_SEED, `--trials <u32>` / `--trials=<u32>` /
// STATOR_PROP_TRIALS. Each property reseeds from (seed, property id), so a failure replays with the printed command.
// Exit code: 0 = pass, 1 = failure, 77 = no CUDA device (after P0), 2 = usage.

#include "models/qwen4/kernels/qw4_fp8row_dispatch.hpp"
#include "models/qwen4/kernels/qw4_nvfp4_dispatch.hpp"
#include "models/qwen4/kernels/qw4_prefill_dispatch.hpp"
#include "models/qwen4/kernels/qwen4_kernels.hpp"

#include "stator/cuda_ctx.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

using stator::BufferView;
using stator::CudaBuffer;
using stator::CudaDevice;
using stator::CudaStream;
using stator::QuantKind;
using stator::Status;
using namespace stator::qwen4;

// v0.20.0 MoE W4A8 V2 hooks defined in qw4_nvfp4_mma.cu (not exported by qw4_nvfp4_dispatch.hpp; same pattern as
// tests/qwen4/test_qwen4_prefill_mma.cu for the v0.10.0 probes).
namespace stator::qwen4::nvfp4::detail {
bool     moe_w4a8_v2_enabled() noexcept;
bool     moe_ares16_enabled() noexcept;
bool     device_supports_fp8_mma() noexcept;
Status   launch_nvfp4_moe_w4a8_v2_for_test(void* stream, const Nvfp4GroupLaunch& m, void* scratch,
                                           uint64_t scratch_bytes);
uint64_t nvfp4_moe_w4a8_v2_scratch_bytes(uint32_t rows, uint32_t d_model) noexcept;
uint64_t nvfp4_moe_w4a8_v2_launches_for_test() noexcept;
Status nvfp4_mma_v20_w4a8_v2_probe_for_test(uint32_t* max_local, uint32_t* max_regs, uint32_t* max_static_smem,
                                          uint32_t* min_blocks_per_sm, uint32_t* n_kernels);
// v0.24.0 hooks: qw4_nvfp4_mma.cu (TP = 2 d_ff = 256 A-resident down + 1K V22) and qw4_nvfp4_exact.cu (TP = 2 gate_up
// lanes).
bool     v24_mxf4_tp2_enabled() noexcept;
bool     v24_mxf4_1k_enabled() noexcept;
Status   nvfp4_mma_v24_probe_for_test(uint32_t* max_local, uint32_t* max_regs, uint32_t* max_static_smem,
                                      uint32_t* min_blocks_per_sm, uint32_t* n_kernels);
bool     v24_moe_exact_tp2_enabled() noexcept;
uint32_t v24_moe_gate_up_lanes(uint32_t d_ff, uint32_t d_model) noexcept;
} // namespace stator::qwen4::nvfp4::detail
namespace nv = stator::qwen4::nvfp4;
namespace pf = stator::qwen4::prefill;
namespace f8 = stator::qwen4::fp8row;

namespace {

using NvW = nv::Nvfp4ExpertWeights;

constexpr uint64_t kDefaultSeed   = 0x5EED0F4A7B032026ULL;
constexpr uint32_t kDefaultTrials = 6;
constexpr uint32_t kHc            = 4;

// =================================================================================================================
// Reporting
// =================================================================================================================
uint64_t g_seed     = kDefaultSeed;
uint32_t g_trials   = kDefaultTrials;
int      g_checks   = 0;
int      g_failures = 0;

__attribute__((format(printf, 2, 3))) bool check(bool ok, const char* f, ...) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
    }
    std::printf("  [%s] ", ok ? "PASS" : "FAIL");
    va_list ap;
    va_start(ap, f);
    std::vprintf(f, ap);
    va_end(ap);
    if (!ok) {
        std::printf("   (reproduce: --seed 0x%016" PRIx64 " --trials %u)", g_seed, g_trials);
    }
    std::printf("\n");
    return ok;
}

__attribute__((format(printf, 1, 2))) std::string fmt(const char* f, ...) {
    char    buf[320];
    va_list ap;
    va_start(ap, f);
    std::vsnprintf(buf, sizeof(buf), f, ap);
    va_end(ap);
    return std::string(buf);
}

void section(const char* title) {
    std::printf("\n== %s ==\n", title);
}

void print_summary() {
    std::printf("\n=== prop_nvfp4_kernels: %d checks, %d failures (seed 0x%016" PRIx64 ", trials %u) ===\n", g_checks,
                g_failures, g_seed, g_trials);
}

// =================================================================================================================
// SplitMix64
// =================================================================================================================
struct SplitMix64 {
    uint64_t s = 0;
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z          = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z          = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    uint32_t below(uint32_t n) { return n == 0u ? 0u : uint32_t(next() % n); }
    uint32_t range(uint32_t lo, uint32_t hi) { return lo + below(hi - lo + 1u); } // inclusive
    float    unif(float lo, float hi) { return lo + (hi - lo) * float(double(next() >> 11) / 9007199254740992.0); }
    double   normal() {
        const double u1 = (double(next() >> 11) + 1.0) / 9007199254740993.0;
        const double u2 = double(next() >> 11) / 9007199254740992.0;
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
    }
    template <typename T, size_t N> T pick(const T (&a)[N]) { return a[below(uint32_t(N))]; }
};
SplitMix64 g_rng;

// Each property draws from its own stream: replaying (seed, trials) reproduces it independently of the others.
void begin_property(uint32_t id) {
    g_rng.s = g_seed ^ (0xD1B54A32D192ED03ULL * (uint64_t(id) + 1u));
}

bool parse_u64(const char* s, uint64_t* out) {
    if (s == nullptr || *s == '\0') {
        return false;
    }
    char*                    end = nullptr;
    const unsigned long long v   = std::strtoull(s, &end, 0);
    if (end == nullptr || *end != '\0') {
        return false;
    }
    *out = static_cast<uint64_t>(v);
    return true;
}

// =================================================================================================================
// Scalars + NVFP4_G16 codec (CPU)
// =================================================================================================================
inline uint32_t f_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

inline float bf2f(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16;
    float          f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f2bf(float f) {
    uint32_t u = f_bits(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return uint16_t((u >> 16) | 0x0040u);
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

inline float mul_rn(float a, float b) {
    return std::fmaf(a, b, -0.0f); // never contracted by the host compiler
}

std::vector<uint16_t> rand_bf16(size_t n, float lo, float hi) {
    std::vector<uint16_t> v(n);
    for (auto& x : v) {
        x = f2bf(g_rng.unif(lo, hi));
    }
    return v;
}

constexpr float kE2m1Mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};

inline float e2m1_f(uint32_t c) {
    const float m = kE2m1Mag[c & 7u];
    return ((c & 8u) != 0u && (c & 7u) != 0u) ? -m : m;
}

inline bool e4m3_is_nan(uint32_t v) {
    return (v & 0x7Fu) == 0x7Fu;
}

inline float e4m3_f(uint32_t v) {
    const uint32_t s = (v >> 7) & 1u, e = (v >> 3) & 15u, m = v & 7u;
    if (e == 15u && m == 7u) {
        return std::nanf("");
    }
    const float mag = (e == 0u) ? float(m) * 0.001953125f : std::ldexp(float(8u + m), int(e) - 10);
    return s != 0u ? -mag : mag;
}

uint8_t e4m3_ceil(double v) { // smallest code 0..126 with value >= v
    if (!(v > 0.0)) {
        return 0u;
    }
    if (v >= 448.0) {
        return 126u;
    }
    uint32_t lo = 1u, hi = 126u;
    while (lo < hi) {
        const uint32_t mid = (lo + hi) / 2u;
        if (double(e4m3_f(mid)) >= v) {
            hi = mid;
        } else {
            lo = mid + 1u;
        }
    }
    return uint8_t(lo);
}

uint32_t e2m1_nearest(double v) { // magnitude clamped to 6, ties to the even index
    const double a    = std::min(std::fabs(v), 6.0);
    uint32_t     best = 0u;
    double       bd   = a;
    for (uint32_t i = 1u; i < 8u; ++i) {
        const double d = std::fabs(a - double(kE2m1Mag[i]));
        if (d < bd || (d == bd && (i & 1u) == 0u)) {
            best = i;
            bd   = d;
        }
    }
    return (v < 0.0 && best != 0u) ? (best | 8u) : best;
}

struct QProj {
    uint32_t             E = 0, N = 0, K = 0;
    std::vector<uint8_t> data; // U8 [E, N, K / 2]
    std::vector<uint8_t> aux;  // E4M3 [E, N, K / 16] | pad16 | F32 [E]

    const uint8_t* sb_row(uint32_t e, uint32_t n) const { return aux.data() + (uint64_t(e) * N + n) * (K / 16u); }
    float          st(uint32_t e) const {
        float f;
        std::memcpy(&f, aux.data() + NvW::tensor_scale_offset(E, N, K) + 4u * uint64_t(e), 4);
        return f;
    }
    uint32_t code(uint32_t e, uint32_t n, uint32_t k) const {
        const uint8_t b = data[size_t((uint64_t(e) * N + n) * (K / 2u) + k / 2u)];
        return (k & 1u) != 0u ? uint32_t(b >> 4) : uint32_t(b & 0xFu);
    }
    double w64(uint32_t e, uint32_t n, uint32_t k) const { // FP64 dequant oracle
        return double(st(e)) * double(e4m3_f(sb_row(e, n)[k / 16u])) * double(e2m1_f(code(e, n, k)));
    }
};

QProj alloc_qproj(uint32_t E, uint32_t N, uint32_t K) {
    QProj q;
    q.E = E;
    q.N = N;
    q.K = K;
    q.data.assign(size_t(NvW::data_bytes(E, N, K)), 0u);
    q.aux.assign(size_t(NvW::total_aux_bytes(E, N, K)), 0u);
    return q;
}

void set_st(QProj& q, uint32_t e, float v) {
    std::memcpy(q.aux.data() + NvW::tensor_scale_offset(q.E, q.N, q.K) + 4u * uint64_t(e), &v, 4);
}

// s_tensor = amax / 2688 (1 if all-zero), s_block = ceil_e4m3(block_amax / (6 s_tensor)), q = nearest E2M1.
QProj quantize(const std::vector<float>& w, uint32_t E, uint32_t N, uint32_t K) {
    QProj q = alloc_qproj(E, N, K);
    for (uint32_t e = 0; e < E; ++e) {
        const uint64_t base = uint64_t(e) * N * K;
        double         amax = 0.0;
        for (uint64_t i = 0; i < uint64_t(N) * K; ++i) {
            amax = std::max(amax, std::fabs(double(w[size_t(base + i)])));
        }
        float st = amax > 0.0 ? float(amax / 2688.0) : 1.0f;
        if (!(st > 0.0f)) {
            st = 1.0f;
        }
        set_st(q, e, st);
        for (uint32_t n = 0; n < N; ++n) {
            for (uint32_t b = 0; b < K / 16u; ++b) {
                const float* blk  = &w[size_t(base + uint64_t(n) * K + uint64_t(b) * 16u)];
                double       bmax = 0.0;
                for (uint32_t j = 0; j < 16u; ++j) {
                    bmax = std::max(bmax, std::fabs(double(blk[j])));
                }
                const uint8_t code                                 = e4m3_ceil(bmax / (double(st) * 6.0));
                q.aux[size_t((uint64_t(e) * N + n) * (K / 16u) + b)] = code;
                const double sbv                                   = double(e4m3_f(code));
                for (uint32_t j = 0; j < 16u; ++j) {
                    const uint32_t k  = b * 16u + j;
                    const uint32_t c  = sbv > 0.0 ? e2m1_nearest(double(blk[j]) / (double(st) * sbv)) : 0u;
                    uint8_t&       by = q.data[size_t((uint64_t(e) * N + n) * (K / 2u) + k / 2u)];
                    by                = uint8_t(by | ((k & 1u) != 0u ? (c << 4) : c));
                }
            }
        }
    }
    return q;
}

// Random codes (all 16 nibbles), ~1/16 zero / subnormal block scales, tensor scales ~ scale.
QProj random_qproj(uint32_t E, uint32_t N, uint32_t K, float scale) {
    QProj q = alloc_qproj(E, N, K);
    for (auto& b : q.data) {
        b = uint8_t(g_rng.next());
    }
    const uint64_t nsb = NvW::block_scale_bytes(E, N, K);
    for (uint64_t i = 0; i < nsb; ++i) {
        q.aux[size_t(i)] = g_rng.below(16u) == 0u ? uint8_t(g_rng.below(8u))
                                                  : uint8_t(((4u + g_rng.below(4u)) << 3) | g_rng.below(8u));
    }
    for (uint32_t e = 0; e < E; ++e) {
        set_st(q, e, scale * g_rng.unif(0.75f, 1.25f));
    }
    return q;
}

BufferView host_view(void* host, uint64_t dev, uint64_t size) {
    BufferView v{};
    v.host_ptr = host;
    v.dev_addr = dev;
    v.size     = size;
    return v;
}

// =================================================================================================================
// Tolerance
// =================================================================================================================
struct Err {
    double max_abs   = 0.0;
    double rel_l2    = 0.0;
    size_t n         = 0;
    size_t nonfinite = 0;
};

template <typename G, typename R> Err measure(size_t n, G got, R ref) {
    Err    e;
    double num = 0.0, den = 0.0;
    e.n = n;
    for (size_t i = 0; i < n; ++i) {
        const double g = got(i), r = ref(i);
        if (!std::isfinite(g)) {
            ++e.nonfinite;
            continue;
        }
        e.max_abs = std::max(e.max_abs, std::fabs(g - r));
        num += (g - r) * (g - r);
        den += r * r;
    }
    e.rel_l2 = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
    return e;
}

bool tol(const std::string& what, const Err& e, double max_lim, double rel_lim) { // rel_lim < 0: info only
    const bool ok = e.n > 0 && e.nonfinite == 0 && e.max_abs <= max_lim && (rel_lim < 0.0 || e.rel_l2 <= rel_lim);
    return check(ok, "%s: n=%zu max_abs=%.3e (lim %.1e) rel_l2=%.3e (lim %s) nonfinite=%zu", what.c_str(), e.n,
                 e.max_abs, max_lim, e.rel_l2, rel_lim < 0.0 ? "info" : fmt("%.1e", rel_lim).c_str(), e.nonfinite);
}

// =================================================================================================================
// P0: quantisation invariants (pure CPU)
// =================================================================================================================
void prop_quant_cpu(uint32_t trials) {
    section("P0 two-level NVFP4 quantisation invariants (CPU)");
    begin_property(0);
    static const char* kDist[] = {"normal", "heavy-tail", "zero-experts", "subnormal-scale", "alt-sign"};
    for (uint32_t t = 0; t < trials; ++t) {
        const uint32_t E = g_rng.range(1u, 6u), N = g_rng.range(1u, 40u), K = 16u * g_rng.range(1u, 16u);
        const uint32_t dist = g_rng.below(5u);
        std::vector<float> w(size_t(E) * N * K);
        std::vector<bool>  zero_e(E, false);
        for (uint32_t e = 0; e < E; ++e) {
            zero_e[e] = dist == 2u && (e == 0u || g_rng.below(2u) == 0u);
        }
        for (size_t i = 0; i < w.size(); ++i) {
            const uint32_t e = uint32_t(i / (size_t(N) * K)), k = uint32_t(i % K);
            double         v = g_rng.normal() * 0.5;
            switch (dist) {
                case 1: v *= g_rng.below(50u) == 0u ? 100.0 : 1.0; break;          // outliers
                case 2: v = zero_e[e] ? 0.0 : v; break;                              // all-zero experts
                case 3: v = (i % 211u == 0u) ? 1e3 : v * 1e-4; break;               // subnormal / zero block scales
                case 4: v = (k & 1u) != 0u ? -std::fabs(v) : std::fabs(v); break;   // alternating signs
                default: break;
            }
            w[i] = float(v);
        }
        const QProj    q   = quantize(w, E, N, K);
        const uint64_t bs  = NvW::block_scale_bytes(E, N, K), off = NvW::tensor_scale_offset(E, N, K);
        bool           lay = q.aux.size() == NvW::total_aux_bytes(E, N, K) && (off % 16u) == 0u && off >= bs &&
                   q.data.size() == NvW::data_bytes(E, N, K);
        for (uint64_t i = bs; i < off; ++i) {
            lay = lay && q.aux[size_t(i)] == 0u; // zero pad
        }
        bool codes = true, lossless = true, bound = true, zeros = true;
        for (uint32_t e = 0; e < E; ++e) {
            const double st = double(q.st(e));
            if (zero_e[e]) {
                zeros = zeros && q.st(e) == 1.0f;
            }
            for (uint32_t n = 0; n < N; ++n) {
                for (uint32_t b = 0; b < K / 16u; ++b) {
                    const uint32_t sc = q.sb_row(e, n)[b];
                    codes             = codes && !e4m3_is_nan(sc) && sc < 0x80u;
                    double bmax       = 0.0;
                    for (uint32_t j = 0; j < 16u; ++j) {
                        bmax = std::max(bmax, std::fabs(double(w[size_t((uint64_t(e) * N + n) * K + b * 16u + j)])));
                    }
                    const double lim = (1.125 * bmax / 6.0 + st / 512.0) * (1.0 + 1e-6);
                    for (uint32_t j = 0; j < 16u; ++j) {
                        const uint32_t k  = b * 16u + j;
                        const uint32_t qc = q.code(e, n, k);
                        const float    p  = mul_rn(e4m3_f(sc), e2m1_f(qc));
                        lossless = lossless && double(p) == double(e4m3_f(sc)) * double(e2m1_f(qc)) &&
                                   f_bits(bf2f(f2bf(p))) == f_bits(p);
                        bound = bound &&
                                std::fabs(q.w64(e, n, k) - double(w[size_t((uint64_t(e) * N + n) * K + k)])) <= lim;
                        if (zero_e[e]) {
                            zeros = zeros && sc == 0u && qc == 0u;
                        }
                    }
                }
            }
        }
        // bind_projection zero-copy + 1-byte-short rejection; bind_stacked (gate / up [E, I, D], down [E, D, I]).
        std::vector<uint8_t> data = q.data, aux = q.aux;
        const BufferView     dv = host_view(data.data(), 0x10000u, data.size()), av = host_view(aux.data(), 0x90000u, aux.size());
        BufferView           vw{}, vsb{}, vst{};
        const bool           bound_ok = NvW::bind_projection(dv, av, E, N, K, &vw, &vsb, &vst).ok() &&
                              vw.dev_addr == dv.dev_addr && vw.size == data.size() && vsb.dev_addr == av.dev_addr &&
                              vsb.size == bs && vst.dev_addr == av.dev_addr + off && vst.size == 4u * uint64_t(E) &&
                              vst.host_ptr == aux.data() + off;
        BufferView o1{}, o2{}, o3{};
        const bool short_rej = !NvW::bind_projection(host_view(data.data(), 0x10000u, data.size() - 1u), av, E, N, K,
                                                     &o1, &o2, &o3)
                                    .ok() &&
                               !NvW::bind_projection(dv, host_view(aux.data(), 0x90000u, aux.size() - 1u), E, N, K,
                                                     &o1, &o2, &o3)
                                    .ok();
        const uint32_t       I  = 16u * ((N + 15u) / 16u);
        std::vector<uint8_t> gd(size_t(NvW::data_bytes(E, I, K))), ga(size_t(NvW::total_aux_bytes(E, I, K)));
        std::vector<uint8_t> dd(size_t(NvW::data_bytes(E, K, I))), da(size_t(NvW::total_aux_bytes(E, K, I)));
        NvW                  ew{};
        const auto           V = [](std::vector<uint8_t>& v, uint64_t dev, uint64_t trim) {
            return host_view(v.data(), dev, v.size() - trim);
        };
        const bool stacked = NvW::bind_stacked(V(gd, 0x100000u, 0), V(ga, 0x200000u, 0), V(gd, 0x300000u, 0),
                                               V(ga, 0x400000u, 0), V(dd, 0x500000u, 0), V(da, 0x600000u, 0), E, K, I,
                                               &ew)
                                 .ok() &&
                             ew.n_experts == E && ew.d_model == K && ew.d_ff == I &&
                             ew.s_down_tensor.dev_addr == 0x600000u + NvW::tensor_scale_offset(E, K, I) &&
                             ew.s_up_tensor.dev_addr == 0x400000u + NvW::tensor_scale_offset(E, I, K);
        const bool stacked_rej = !NvW::bind_stacked(V(gd, 0x100000u, 0), V(ga, 0x200000u, 0), V(gd, 0x300000u, 0),
                                                    V(ga, 0x400000u, 0), V(dd, 0x500000u, 0), V(da, 0x600000u, 1), E, K,
                                                    I, &ew)
                                      .ok();
        check(lay && codes && lossless && bound && zeros && bound_ok && short_rej && stacked && stacked_rej,
              "P0[%u] E=%u N=%u K=%u %s: layout=%d codes=%d lossless=%d err-bound=%d zero-experts=%d bind=%d "
              "short-reject=%d stacked=%d stacked-reject=%d",
              t, E, N, K, kDist[dist], int(lay), int(codes), int(lossless), int(bound), int(zeros), int(bound_ok),
              int(short_rej), int(stacked), int(stacked_rej));
    }
}

// =================================================================================================================
// GPU harness
// =================================================================================================================
struct Gpu {
    std::unique_ptr<CudaDevice> dev;
    std::unique_ptr<CudaStream> stream;
    Qwen4Kernels                k;
};
Gpu* g_gpu = nullptr;

[[noreturn]] void fatal_cuda(const char* what, const char* msg) {
    ++g_failures;
    std::printf("  [FAIL] FATAL CUDA error: %s: %s (sticky, aborting; reproduce: --seed 0x%016" PRIx64 " --trials %u)\n",
                what, msg, g_seed, g_trials);
    print_summary();
    std::fflush(stdout);
    std::exit(1);
}

constexpr uint64_t kGuard  = 256;
constexpr uint8_t  kCanary = 0xA5u;

struct Buf {
    CudaBuffer cb;
    uint64_t   bytes = 0;
    uint8_t*   raw() const { return static_cast<uint8_t*>(cb.host_ptr); }
    template <typename T> T* as() const { return reinterpret_cast<T*>(raw() + kGuard); }
    BufferView view() const { return cb.view(kGuard, bytes); }
    BufferView at(uint64_t off, uint64_t len) const { return cb.view(kGuard + off, len); }
};

Buf make_buf(uint64_t bytes) {
    Buf            b;
    const uint64_t payload = std::max<uint64_t>(bytes, 16u);
    const uint64_t total   = ((payload + 255u) / 256u) * 256u + 2u * kGuard;
    const Status   st      = g_gpu->dev->alloc_managed(total, 256, &b.cb);
    if (!st.ok() || b.cb.host_ptr == nullptr) {
        std::printf("alloc_managed(%" PRIu64 ") failed: %s\n", total, st.message.c_str());
        std::exit(1);
    }
    b.bytes = payload;
    std::memset(b.raw(), kCanary, size_t(b.cb.size));
    std::memset(b.raw() + kGuard, 0, size_t(payload));
    return b;
}

template <typename T> Buf upload(const std::vector<T>& v) {
    Buf b = make_buf(v.size() * sizeof(T));
    if (!v.empty()) {
        std::memcpy(b.as<uint8_t>(), v.data(), v.size() * sizeof(T));
    }
    return b;
}

void fill(const Buf& b, uint8_t v) {
    std::memset(b.as<uint8_t>(), v, size_t(b.bytes));
}

bool guards_ok(const Buf& b) {
    const uint8_t* p = b.raw();
    for (uint64_t i = 0; i < kGuard; ++i) {
        if (p[i] != kCanary) {
            return false;
        }
    }
    for (uint64_t i = kGuard + b.bytes; i < b.cb.size; ++i) {
        if (p[i] != kCanary) {
            return false;
        }
    }
    return true;
}

bool all_bytes(const Buf& b, uint8_t v) {
    const uint8_t* p = b.as<uint8_t>();
    for (uint64_t i = 0; i < b.bytes; ++i) {
        if (p[i] != v) {
            return false;
        }
    }
    return true;
}

bool same(const Buf& a, const Buf& b, uint64_t n) {
    return std::memcmp(a.as<uint8_t>(), b.as<uint8_t>(), size_t(n)) == 0;
}

bool same_host(const void* a, const void* b, size_t n) {
    return std::memcmp(a, b, n) == 0;
}

template <typename F> Status run_frame(F&& enc) {
    CudaStream&       s   = *g_gpu->stream;
    const Status      est = enc(s);
    const Status      sst = s.synchronize();
    const cudaError_t ce  = cudaGetLastError();
    if (ce != cudaSuccess) {
        fatal_cuda(cudaGetErrorName(ce), cudaGetErrorString(ce));
    }
    if (!sst.ok()) {
        fatal_cuda("CudaStream::synchronize", sst.message.c_str());
    }
    return est;
}

Qwen4Kernels& K() {
    return g_gpu->k;
}

// =================================================================================================================
// MoE fixtures
// =================================================================================================================
enum class Router : uint32_t { Normal = 0, Tied = 1, NaN = 2, Zero = 3 };

const char* router_name(Router r) {
    switch (r) {
        case Router::Normal: return "normal";
        case Router::Tied: return "tied";
        case Router::NaN: return "nan";
        case Router::Zero: return "skewed";
    }
    return "?";
}

struct QMoe {
    uint32_t E = 0, topk = 0, D = 0, I = 0, Is = 0;
    QProj    g, u, d;
    Buf      gd, ga, ud, ua, dd, da, router, shg, shu, shd, shs;
    NvW      ew;
};

QMoe make_qmoe(uint32_t E, uint32_t topk, uint32_t D, uint32_t I, uint32_t Is, Router mode) {
    QMoe m;
    m.E    = E;
    m.topk = topk;
    m.D    = D;
    m.I    = I;
    m.Is   = Is;
    m.g    = random_qproj(E, I, D, 0.17f / std::sqrt(float(D)));
    m.u    = random_qproj(E, I, D, 0.17f / std::sqrt(float(D)));
    m.d    = random_qproj(E, D, I, 0.17f / std::sqrt(float(I)));
    std::vector<uint16_t> rt = rand_bf16(size_t(E) * D, -0.1f, 0.1f);
    switch (mode) {
        case Router::Normal: break;
        case Router::Tied: // pairs of identical router rows => tied logits (lowest id wins)
            for (uint32_t e = 1; e < E; e += 2u) {
                std::copy(rt.begin() + std::ptrdiff_t(size_t(e - 1u) * D), rt.begin() + std::ptrdiff_t(size_t(e) * D),
                          rt.begin() + std::ptrdiff_t(size_t(e) * D));
            }
            break;
        case Router::NaN: // up to E/2 experts with a NaN router weight => NaN logits (lose to every finite value)
            for (uint32_t i = 0, n = std::max(1u, g_rng.range(1u, E / 2u)); i < n; ++i) {
                rt[size_t(g_rng.below(E)) * D + g_rng.below(D)] = 0x7FC0u;
            }
            break;
        case Router::Zero: std::fill(rt.begin(), rt.end(), uint16_t(0)); break; // every token on experts 0..k-1
    }
    m.router = upload(rt);
    m.gd     = upload(m.g.data);
    m.ga     = upload(m.g.aux);
    m.ud     = upload(m.u.data);
    m.ua     = upload(m.u.aux);
    m.dd     = upload(m.d.data);
    m.da     = upload(m.d.aux);
    m.shg    = upload(rand_bf16(size_t(Is) * D, -0.08f, 0.08f));
    m.shu    = upload(rand_bf16(size_t(Is) * D, -0.08f, 0.08f));
    m.shd    = upload(rand_bf16(size_t(D) * Is, -0.08f, 0.08f));
    m.shs    = upload(rand_bf16(D, -0.1f, 0.1f));
    const Status st = NvW::bind_stacked(m.gd.view(), m.ga.view(), m.ud.view(), m.ua.view(), m.dd.view(), m.da.view(),
                                        E, D, I, &m.ew);
    if (!st.ok()) {
        check(false, "fixture bind_stacked(E=%u D=%u I=%u): %s", E, D, I, st.message.c_str());
    }
    return m;
}

struct Scr {
    Buf logits, ids, weights, probs, uids, ucnt, h, ye, shg, shu, shh, sho, shgate;
};

Scr make_scr(const QMoe& m, uint32_t rows) {
    Scr            s;
    const uint64_t P = uint64_t(rows) * m.topk;
    s.logits         = make_buf(uint64_t(rows) * m.E * 2u);
    s.ids            = make_buf(P * 4u);
    s.weights        = make_buf(P * 2u);
    s.probs          = make_buf(uint64_t(rows) * m.E * 4u);
    s.uids           = make_buf(P * 4u);
    s.ucnt           = make_buf(16u);
    s.h              = make_buf(P * m.I * 2u);
    s.ye             = make_buf(P * m.D * 2u);
    s.shg            = make_buf(uint64_t(rows) * m.Is * 2u);
    s.shu            = make_buf(uint64_t(rows) * m.Is * 2u);
    s.shh            = make_buf(uint64_t(rows) * m.Is * 2u);
    s.sho            = make_buf(uint64_t(rows) * m.D * 2u);
    s.shgate         = make_buf(uint64_t(rows) * 2u);
    return s;
}

bool scr_guards_ok(const Scr& s) {
    return guards_ok(s.logits) && guards_ok(s.ids) && guards_ok(s.weights) && guards_ok(s.probs) &&
           guards_ok(s.uids) && guards_ok(s.ucnt) && guards_ok(s.h) && guards_ok(s.ye) && guards_ok(s.shg) &&
           guards_ok(s.shu) && guards_ok(s.shh) && guards_ok(s.sho) && guards_ok(s.shgate);
}

nv::Nvfp4MoeLayerArgs layer_args(const QMoe& m, const Scr& s, const BufferView& x, const BufferView& out,
                                 const BufferView& hcx, const BufferView& inj, uint32_t rows, bool hc, bool hf) {
    nv::Nvfp4MoeLayerArgs a{};
    a.x                = x;
    a.w_router         = m.router.view();
    a.experts          = m.ew;
    a.w_sh_gate        = m.shg.view();
    a.w_sh_up          = m.shu.view();
    a.w_sh_down        = m.shd.view();
    a.w_sh_gate_scalar = m.shs.view();
    a.shared_ff        = m.Is;
    a.logits           = s.logits.view();
    a.ids              = s.ids.view();
    a.weights          = s.weights.view();
    a.probs            = s.probs.view();
    a.union_ids        = s.uids.view();
    a.union_count      = s.ucnt.view();
    a.h                = s.h.view();
    a.y_experts        = s.ye.view();
    a.sh_g             = s.shg.view();
    a.sh_u             = s.shu.view();
    a.sh_h             = s.shh.view();
    a.sh_out           = s.sho.view();
    a.sh_gate          = s.shgate.view();
    a.out              = out;
    if (hc) {
        a.hc_x   = hcx;
        a.hc_inj = inj;
    }
    a.rows       = rows;
    a.top_k      = m.topk;
    a.hf_bitwise = hf;
    a.hc_fuse    = hc;
    a.hc_count   = kHc;
    return a;
}

struct Act {
    std::vector<uint16_t> x, inj, hc0;
    Buf                   xb, injb;
};

Act make_act(uint32_t rows, uint32_t D) {
    Act a;
    a.x    = rand_bf16(size_t(rows) * D, -1.0f, 1.0f);
    a.inj  = rand_bf16(size_t(rows) * kHc, 0.0f, 2.0f);
    a.hc0  = rand_bf16(size_t(rows) * kHc * D, -2.0f, 2.0f);
    a.xb   = upload(a.x);
    a.injb = upload(a.inj);
    return a;
}

Status run_exact(const nv::Nvfp4MoeLayerArgs& a, bool chunked) {
    return run_frame([&](CudaStream& s) {
        return chunked ? nv::nvfp4_moe_exact_chunked(K(), s, a) : nv::nvfp4_moe_exact(K(), s, a);
    });
}

bool run_mma(const nv::Nvfp4MoeLayerArgs& a, const Buf& ws, Status* e) {
    bool took = false;
    (void)run_frame([&](CudaStream& s) {
        took = nv::nvfp4_moe_mma(K(), s, a, ws.view(), e);
        return Status::Ok();
    });
    return took;
}

// qw4_hc_write applied to `out` on a twin of the original hc_x == the fused epilogue's hc_x?
bool hc_write_matches(const std::vector<uint16_t>& hc0, const Buf& out, const Buf& inj, const Buf& fused, uint32_t rows,
                      uint32_t D) {
    Buf         twin = upload(hc0);
    HcWriteArgs hw{};
    hw.x            = twin.view();
    hw.y            = out.view();
    hw.inj          = inj.view();
    hw.rows         = rows;
    hw.d_model      = D;
    hw.hc_count     = kHc;
    const Status st = run_frame([&](CudaStream& s) { return K().hc_write(s, hw); });
    return st.ok() && same(twin, fused, uint64_t(rows) * kHc * D * 2u);
}

uint32_t rand_rows(uint32_t lo, uint32_t hi) { // tile-edge biased
    static const uint32_t kEdges[] = {8, 15, 16, 31, 32, 63, 64, 65, 127, 128, 129};
    if (g_rng.below(2u) == 0u) {
        for (int tries = 0; tries < 8; ++tries) {
            const uint32_t r = g_rng.pick(kEdges);
            if (r >= lo && r <= hi) {
                return r;
            }
        }
    }
    return g_rng.range(lo, hi);
}

const uint32_t kDI[] = {64, 128, 192, 256};
const uint32_t kIs[] = {64, 128, 256};

// =================================================================================================================
// P1: G0 rows-exact
// =================================================================================================================
void prop_rows_exact(uint32_t trials) {
    section("P1 G0 rows-exact: R-row nvfp4_moe_exact == 1-row calls (bitwise)");
    begin_property(1);
    static const uint32_t kE[] = {4, 8, 16, 32, 64, 128};
    for (uint32_t t = 0; t < trials; ++t) {
        const uint32_t E = g_rng.pick(kE), topk = g_rng.range(1u, std::min(8u, E));
        const uint32_t D = g_rng.pick(kDI), I = g_rng.pick(kDI), Is = g_rng.pick(kIs), R = g_rng.range(1u, 8u);
        const bool     hf = g_rng.below(2u) == 0u, hc = g_rng.below(2u) == 0u;
        const Router   mode = Router(g_rng.below(4u));
        const QMoe     m    = make_qmoe(E, topk, D, I, Is, mode);
        const std::string nm = fmt("P1[%u] E=%u k=%u D=%u I=%u Is=%u R=%u hf=%d hc=%d router=%s", t, E, topk, D, I, Is,
                                   R, int(hf), int(hc), router_name(mode));
        Act act = make_act(R, D);
        Scr S   = make_scr(m, R);
        Buf out = make_buf(uint64_t(R) * D * 2u), hcx = upload(act.hc0);
        const Status st =
            run_exact(layer_args(m, S, act.xb.view(), out.view(), hcx.view(), act.injb.view(), R, hc, hf), false);
        if (!check(st.ok(), "%s: R-row launch (%s)", nm.c_str(), st.message.c_str())) {
            continue;
        }
        Scr  S1   = make_scr(m, 1);
        Buf  out1 = make_buf(uint64_t(R) * D * 2u), hc1 = upload(act.hc0);
        bool ok1 = true, lg = true, ids = true, wt = true;
        for (uint32_t r = 0; r < R; ++r) {
            const auto a1 = layer_args(m, S1, act.xb.at(uint64_t(r) * D * 2u, uint64_t(D) * 2u),
                                       out1.at(uint64_t(r) * D * 2u, uint64_t(D) * 2u),
                                       hc1.at(uint64_t(r) * kHc * D * 2u, uint64_t(kHc) * D * 2u),
                                       act.injb.at(uint64_t(r) * kHc * 2u, uint64_t(kHc) * 2u), 1, hc, hf);
            ok1 = ok1 && run_exact(a1, false).ok();
            lg  = lg && same_host(S1.logits.as<uint8_t>(), S.logits.as<uint8_t>() + size_t(r) * E * 2u, size_t(E) * 2u);
            ids = ids && same_host(S1.ids.as<uint8_t>(), S.ids.as<uint8_t>() + size_t(r) * topk * 4u, size_t(topk) * 4u);
            wt  = wt && same_host(S1.weights.as<uint8_t>(), S.weights.as<uint8_t>() + size_t(r) * topk * 2u,
                                  size_t(topk) * 2u);
        }
        const bool o = same(out1, out, uint64_t(R) * D * 2u), h = same(hc1, hcx, uint64_t(R) * kHc * D * 2u);
        check(ok1 && o && h && lg && ids && wt && guards_ok(out) && guards_ok(hcx) && guards_ok(out1) &&
                  guards_ok(hc1) && scr_guards_ok(S) && scr_guards_ok(S1),
              "%s: out=%d hc_x=%d logits=%d ids=%d weights=%d bitwise, canaries intact", nm.c_str(), int(o), int(h),
              int(lg), int(ids), int(wt));
    }
}

// =================================================================================================================
// P2: FP64 dequant oracle
// =================================================================================================================
void prop_fp64_oracle(uint32_t trials) {
    section("P2 nvfp4_gemv_exact / nvfp4_moe_exact vs FP64 dequant oracle (max_abs <= 2e-2)");
    begin_property(2);
    for (uint32_t t = 0; t < trials; ++t) {
        {
            // GEMV: originals ~ U(-1/sqrt(K), 1/sqrt(K)) quantised on the host.
            // Trial 0 forces rows >= 2 with hc_fuse=true so multi-row hc_inj/hc_x epilogue pointer math is always covered.
            const uint32_t rows = (t == 0u) ? g_rng.range(2u, 12u) : g_rng.range(1u, 12u);
            const uint32_t n = g_rng.range(1u, 200u), k = 64u * g_rng.range(1u, 6u);
            const uint32_t xs      = k + 2u * g_rng.below(5u);
            const bool     f32     = (t > 0u) && (g_rng.below(4u) == 0u);
            const bool     hc_fuse = !f32 && ((t == 0u) ? true : (g_rng.below(4u) != 0u));
            const bool     strided = hc_fuse && ((t == 0u) ? false : (g_rng.below(2u) == 0u));
            const uint32_t hc_rs   = strided ? (kHc * n + 2u * g_rng.range(1u, 6u)) : 0u;
            const uint32_t inj_s   = strided ? (kHc + 2u * g_rng.range(1u, 4u)) : 0u;
            const uint32_t eff_hcs = (hc_rs == 0u) ? (kHc * n) : hc_rs;
            const uint32_t eff_ijs = (inj_s == 0u) ? kHc : inj_s;
            std::vector<float> wo(size_t(n) * k);
            const float        amp = 1.0f / std::sqrt(float(k));
            for (auto& v : wo) {
                v = g_rng.unif(-amp, amp);
            }
            const QProj                 q   = quantize(wo, 1, n, k);
            Buf                         wd  = upload(q.data), wa = upload(q.aux);
            const std::vector<uint16_t> xh  = rand_bf16(size_t(rows) * xs, -1.0f, 1.0f);
            const std::vector<uint16_t> hc0 = hc_fuse ? rand_bf16(size_t(rows) * eff_hcs, -2.0f, 2.0f) : std::vector<uint16_t>{};
            const std::vector<uint16_t> inj = hc_fuse ? rand_bf16(size_t(rows) * eff_ijs, 0.0f, 2.0f) : std::vector<uint16_t>{};
            Buf                         xb  = upload(xh), y = make_buf(uint64_t(rows) * n * (f32 ? 4u : 2u));
            Buf                         hcx = hc_fuse ? upload(hc0) : Buf{};
            Buf                         ijb = hc_fuse ? upload(inj) : Buf{};
            nv::Nvfp4GemvArgs           g{};
            const Status bs = NvW::bind_projection(wd.view(), wa.view(), 1, n, k, &g.w, &g.s_block, &g.s_tensor);
            g.x             = xb.view();
            g.y             = y.view();
            g.rows          = rows;
            g.n             = n;
            g.k             = k;
            g.x_stride      = xs;
            g.out_f32       = f32;
            if (hc_fuse) {
                g.hc_x          = hcx.view();
                g.hc_inj        = ijb.view();
                g.hc_fuse       = true;
                g.hc_count      = kHc;
                g.hc_row_stride = hc_rs;
                g.inj_stride    = inj_s;
            }
            const std::string gn = fmt("P2[%u] gemv rows=%u n=%u k=%u xs=%u %s hc=%d strided=%d", t, rows, n, k, xs,
                                       f32 ? "F32" : "BF16", int(hc_fuse), int(strided));
            const Status      gs = bs.ok() ? run_frame([&](CudaStream& s) { return nv::nvfp4_gemv_exact(s, g); }) : bs;
            if (check(gs.ok(), "%s: launch (%s)", gn.c_str(), gs.message.c_str())) {
                std::vector<double> ref(size_t(rows) * n, 0.0);
                for (uint32_t r = 0; r < rows; ++r) {
                    for (uint32_t j = 0; j < n; ++j) {
                        for (uint32_t kk = 0; kk < k; ++kk) {
                            ref[size_t(r) * n + j] += q.w64(0, j, kk) * double(bf2f(xh[size_t(r) * xs + kk]));
                        }
                    }
                }
                tol(gn, measure(ref.size(),
                                [&](size_t i) { return f32 ? double(y.as<float>()[i]) : double(bf2f(y.as<uint16_t>()[i])); },
                                [&](size_t i) { return ref[i]; }),
                    2e-2, -1.0);
                check(guards_ok(y), "%s: canaries intact", gn.c_str());
                if (hc_fuse) {
                    check(guards_ok(hcx), "%s: hc_x canaries intact", gn.c_str());
                    if (!strided) {
                        check(hc_write_matches(hc0, y, ijb, hcx, rows, n), "%s: hc_write matches", gn.c_str());
                    }
                    Buf  y1  = make_buf(uint64_t(rows) * n * 2u);
                    Buf  hc1 = upload(hc0);
                    bool ok1 = true;
                    for (uint32_t r = 0; r < rows; ++r) {
                        nv::Nvfp4GemvArgs g1 = g;
                        g1.x                = xb.at(uint64_t(r) * xs * 2u, uint64_t(k) * 2u);
                        g1.y                = y1.at(uint64_t(r) * n * 2u, uint64_t(n) * 2u);
                        g1.hc_x             = hc1.at(uint64_t(r) * eff_hcs * 2u, uint64_t(kHc) * n * 2u);
                        g1.hc_inj           = ijb.at(uint64_t(r) * eff_ijs * 2u, uint64_t(kHc) * 2u);
                        g1.rows             = 1u;
                        g1.x_stride         = 0u;
                        g1.y_stride         = 0u;
                        g1.hc_row_stride    = 0u;
                        g1.inj_stride       = 0u;
                        ok1                 = ok1 && run_frame([&](CudaStream& s) { return nv::nvfp4_gemv_exact(s, g1); }).ok();
                    }
                    check(ok1 && same(y1, y, uint64_t(rows) * n * 2u) &&
                              same(hc1, hcx, uint64_t(rows) * eff_hcs * 2u) && guards_ok(y1) && guards_ok(hc1),
                          "%s: R-row vs 1-row bitwise parity", gn.c_str());
                }
            }
        }

        // MoE (R = 1..8): routing / shared expert from the device, NVFP4 experts + combine re-derived in FP64.
        static const uint32_t kE[] = {4, 8, 16, 32};
        const uint32_t E = g_rng.pick(kE), topk = g_rng.range(1u, std::min(8u, E));
        const uint32_t D = g_rng.pick(kDI), I = g_rng.pick(kDI), Is = g_rng.pick(kIs), R = g_rng.range(1u, 8u);
        const bool     hf = g_rng.below(2u) == 0u, hc = g_rng.below(2u) == 0u;
        const QMoe     m  = make_qmoe(E, topk, D, I, Is, Router::Normal);
        const std::string mn = fmt("P2[%u] moe E=%u k=%u D=%u I=%u Is=%u R=%u hf=%d hc=%d", t, E, topk, D, I, Is, R,
                                   int(hf), int(hc));
        Act act = make_act(R, D);
        Scr S   = make_scr(m, R);
        Buf out = make_buf(uint64_t(R) * D * 2u), hcx = upload(act.hc0);
        const Status ms =
            run_exact(layer_args(m, S, act.xb.view(), out.view(), hcx.view(), act.injb.view(), R, hc, hf), false);
        if (!check(ms.ok(), "%s: launch (%s)", mn.c_str(), ms.message.c_str())) {
            continue;
        }
        const int32_t*      ids  = S.ids.as<int32_t>();
        const uint16_t*     wts  = S.weights.as<uint16_t>();
        const uint16_t*     sh   = S.sho.as<uint16_t>();
        const uint16_t*     gate = S.shgate.as<uint16_t>();
        std::vector<double> ref(size_t(R) * D, 0.0), xd(D), h(I);
        for (uint32_t r = 0; r < R; ++r) {
            for (uint32_t kk = 0; kk < D; ++kk) {
                xd[kk] = double(bf2f(act.x[size_t(r) * D + kk]));
            }
            for (uint32_t s = 0; s < topk; ++s) {
                const int32_t e = ids[r * topk + s];
                if (e < 0 || uint32_t(e) >= E) {
                    continue;
                }
                const uint32_t eu = uint32_t(e);
                for (uint32_t j = 0; j < I; ++j) {
                    double gv = 0.0, uv = 0.0;
                    for (uint32_t kk = 0; kk < D; ++kk) {
                        gv += m.g.w64(eu, j, kk) * xd[kk];
                        uv += m.u.w64(eu, j, kk) * xd[kk];
                    }
                    h[j] = gv / (1.0 + std::exp(-gv)) * uv;
                }
                const double wk = double(bf2f(wts[r * topk + s]));
                for (uint32_t j = 0; j < D; ++j) {
                    double yv = 0.0;
                    for (uint32_t ii = 0; ii < I; ++ii) {
                        yv += m.d.w64(eu, j, ii) * h[ii];
                    }
                    ref[size_t(r) * D + j] += yv * wk;
                }
            }
            const double sig = 1.0 / (1.0 + std::exp(-double(bf2f(gate[r]))));
            for (uint32_t j = 0; j < D; ++j) {
                ref[size_t(r) * D + j] += sig * double(bf2f(sh[size_t(r) * D + j]));
            }
        }
        const uint16_t* go = out.as<uint16_t>();
        tol(mn, measure(ref.size(), [&](size_t i) { return double(bf2f(go[i])); }, [&](size_t i) { return ref[i]; }),
            2e-2, -1.0);
        check(guards_ok(out) && guards_ok(hcx) && scr_guards_ok(S), "%s: canaries intact", mn.c_str());
    }
}

// =================================================================================================================
// P3: MMA vs exact
// =================================================================================================================
void prop_mma(uint32_t trials) {
    section("P3 nvfp4_moe_mma ~ nvfp4_moe_exact_chunked (bitwise routing + HcWrite)");
    begin_property(3);
    // Isolate W4A16 MMA contract from v0.10.0 default W4A8 MoE prefill and v0.15 TC router.
    const char*         prev_w4a8 = std::getenv("STATOR_NO_V10_MOE_W4A8");
    const std::string   prev_w4a8_str = prev_w4a8 != nullptr ? prev_w4a8 : "";
    const char*         prev_rtc = std::getenv("STATOR_NO_V15_ROUTER_TC");
    const std::string   prev_rtc_str = prev_rtc != nullptr ? prev_rtc : "";
    setenv("STATOR_NO_V10_MOE_W4A8", "1", 1);
    setenv("STATOR_NO_V15_ROUTER_TC", "1", 1);
    struct EnvRestoreP3 {
        bool        had;
        std::string val;
        bool        had_rtc;
        std::string val_rtc;
        ~EnvRestoreP3() {
            if (had) setenv("STATOR_NO_V10_MOE_W4A8", val.c_str(), 1);
            else unsetenv("STATOR_NO_V10_MOE_W4A8");
            if (had_rtc) setenv("STATOR_NO_V15_ROUTER_TC", val_rtc.c_str(), 1);
            else unsetenv("STATOR_NO_V15_ROUTER_TC");
        }
    } env_restore{prev_w4a8 != nullptr, prev_w4a8_str, prev_rtc != nullptr, prev_rtc_str};
    static const uint32_t kE[] = {8, 16, 32, 64, 128, 256};
    for (uint32_t t = 0; t < trials; ++t) {
        const bool     skew = g_rng.below(4u) == 0u;
        const uint32_t E = g_rng.pick(kE), topk = skew && g_rng.below(2u) == 0u ? 1u : g_rng.range(1u, std::min(8u, E));
        const uint32_t D = g_rng.pick(kDI), I = g_rng.pick(kDI), Is = g_rng.pick(kIs), R = rand_rows(8u, 160u);
        const bool     hf = g_rng.below(2u) == 0u, hc = g_rng.below(4u) != 0u;
        const Router   mode = skew ? Router::Zero : (g_rng.below(4u) == 0u ? Router::Tied : Router::Normal);
        const QMoe     m    = make_qmoe(E, topk, D, I, Is, mode);
        const std::string nm = fmt("P3[%u] E=%u k=%u D=%u I=%u Is=%u rows=%u hf=%d hc=%d router=%s", t, E, topk, D, I,
                                   Is, R, int(hf), int(hc), router_name(mode));
        Act act = make_act(R, D);
        Scr Sr = make_scr(m, R), St = make_scr(m, R);
        Buf o_ref = make_buf(uint64_t(R) * D * 2u), o_tc = make_buf(uint64_t(R) * D * 2u);
        Buf h_ref = upload(act.hc0), h_tc = upload(act.hc0);
        Buf ws    = make_buf(nv::nvfp4_group_ws_bytes(R, topk, E));
        const Status es =
            run_exact(layer_args(m, Sr, act.xb.view(), o_ref.view(), h_ref.view(), act.injb.view(), R, hc, hf), true);
        if (!check(es.ok(), "%s: exact_chunked reference (%s)", nm.c_str(), es.message.c_str())) {
            continue;
        }
        Status     e;
        const bool took =
            run_mma(layer_args(m, St, act.xb.view(), o_tc.view(), h_tc.view(), act.injb.view(), R, hc, hf), ws, &e);
        if (!check(took && e.ok(), "%s: taken (%s)", nm.c_str(), e.message.c_str())) {
            continue;
        }
        const uint16_t* a = o_tc.as<uint16_t>();
        const uint16_t* b = o_ref.as<uint16_t>();
        tol(nm + " out", measure(size_t(R) * D, [&](size_t i) { return double(bf2f(a[i])); },
                                 [&](size_t i) { return double(bf2f(b[i])); }),
            2e-2, 4e-3);
        if (hc) {
            const uint16_t* ha = h_tc.as<uint16_t>();
            const uint16_t* hb = h_ref.as<uint16_t>();
            tol(nm + " hc_x", measure(size_t(R) * kHc * D, [&](size_t i) { return double(bf2f(ha[i])); },
                                      [&](size_t i) { return double(bf2f(hb[i])); }),
                2e-2, 4e-3);
        }
        const bool lg  = same(St.logits, Sr.logits, uint64_t(R) * E * 2u);
        const bool ids = same(St.ids, Sr.ids, uint64_t(R) * topk * 4u);
        const bool wt  = same(St.weights, Sr.weights, uint64_t(R) * topk * 2u);
        const bool hcw = hc ? hc_write_matches(act.hc0, o_tc, act.injb, h_tc, R, D)
                            : same_host(h_tc.as<uint16_t>(), act.hc0.data(), act.hc0.size() * 2u);
        check(lg && ids && wt && hcw && guards_ok(o_tc) && guards_ok(h_tc) && guards_ok(ws) && scr_guards_ok(St) &&
                  guards_ok(o_ref) && scr_guards_ok(Sr),
              "%s: logits=%d ids=%d weights=%d bitwise, HcWrite %s=%d, canaries intact", nm.c_str(), int(lg), int(ids),
              int(wt), hc ? "bitwise == qw4_hc_write(out_mma)" : "untouched", int(hcw));
    }
}

// =================================================================================================================
// P4: rollback / rows < 8 not taken + row-permutation invariance
// =================================================================================================================
void prop_rollback_perm(uint32_t trials) {
    section("P4 rollback flag / rows < 8 untouched + row-permutation invariance");
    begin_property(4);
    static const char* kOff[] = {"1", "true", "TRUE", "True", "yes", "YES", "Yes", "on", "ON", "On"};
    static const char* kOn[]  = {"0", "", "false", "off", "no", "2", "enable", "onn"};
    for (uint32_t t = 0; t < trials; ++t) {
        // (a) not taken => nothing written.
        const bool     by_env = g_rng.below(2u) == 0u;
        const uint32_t R      = by_env ? g_rng.range(8u, 40u) : g_rng.range(1u, 7u);
        const char*    val    = by_env ? g_rng.pick(kOff) : g_rng.pick(kOn);
        const QMoe     m = make_qmoe(8, g_rng.range(1u, 4u), g_rng.pick(kDI), g_rng.pick(kDI), g_rng.pick(kIs),
                                     Router::Normal);
        Act            act = make_act(R, m.D);
        Scr            S   = make_scr(m, R);
        Buf            out = make_buf(uint64_t(R) * m.D * 2u), hcx = upload(act.hc0);
        Buf            ws  = make_buf(nv::nvfp4_group_ws_bytes(R, m.topk, m.E));
        fill(out, 0xFFu);
        fill(S.logits, 0xEEu);
        fill(S.ye, 0xEEu);
        fill(S.sho, 0xEEu);
        setenv(nv::kMmaDisableEnv, val, 1);
        Status     e;
        const bool took =
            run_mma(layer_args(m, S, act.xb.view(), out.view(), hcx.view(), act.injb.view(), R, true, false), ws, &e);
        unsetenv(nv::kMmaDisableEnv);
        const bool untouched = all_bytes(out, 0xFFu) && all_bytes(S.logits, 0xEEu) && all_bytes(S.ye, 0xEEu) &&
                               all_bytes(S.sho, 0xEEu) &&
                               same_host(hcx.as<uint16_t>(), act.hc0.data(), act.hc0.size() * 2u) && guards_ok(out) &&
                               guards_ok(hcx) && guards_ok(ws) && scr_guards_ok(S);
        check(!took && e.ok() && untouched, "P4a[%u] rows=%u %s='%s' (%s): false, err OK, outputs untouched", t, R,
              nv::kMmaDisableEnv, val, by_env ? "disable spelling" : "rows < 8");
        const char* on = g_rng.pick(kOn);
        setenv(nv::kMmaDisableEnv, on, 1);
        const bool enabled = nv::mma_enabled();
        unsetenv(nv::kMmaDisableEnv);
        check(enabled, "P4a[%u] %s='%s' keeps mma_enabled() == true", t, nv::kMmaDisableEnv, on);

        // (b) permutation: x'[r] = x[perm[r]] => out'[r] == out[perm[r]].
        const uint32_t        P = g_rng.range(8u, 64u);
        const QMoe            pm = make_qmoe(16, g_rng.range(1u, 8u), g_rng.pick(kDI), g_rng.pick(kDI), g_rng.pick(kIs),
                                             Router::Normal);
        const uint32_t        D  = pm.D;
        const bool            hf = g_rng.below(2u) == 0u;
        std::vector<uint32_t> perm(P);
        for (uint32_t r = 0; r < P; ++r) {
            perm[r] = r;
        }
        for (uint32_t r = P - 1u; r > 0u; --r) {
            std::swap(perm[r], perm[g_rng.below(r + 1u)]);
        }
        Act a0 = make_act(P, D);
        Act a1;
        a1.x.resize(a0.x.size());
        a1.inj.resize(a0.inj.size());
        a1.hc0.resize(a0.hc0.size());
        for (uint32_t r = 0; r < P; ++r) {
            std::copy_n(a0.x.begin() + std::ptrdiff_t(size_t(perm[r]) * D), D, a1.x.begin() + std::ptrdiff_t(size_t(r) * D));
            std::copy_n(a0.inj.begin() + std::ptrdiff_t(size_t(perm[r]) * kHc), kHc,
                        a1.inj.begin() + std::ptrdiff_t(size_t(r) * kHc));
            std::copy_n(a0.hc0.begin() + std::ptrdiff_t(size_t(perm[r]) * kHc * D), kHc * D,
                        a1.hc0.begin() + std::ptrdiff_t(size_t(r) * kHc * D));
        }
        a1.xb   = upload(a1.x);
        a1.injb = upload(a1.inj);
        const std::string nm = fmt("P4b[%u] rows=%u E=16 k=%u D=%u I=%u Is=%u hf=%d", t, P, pm.topk, D, pm.I, pm.Is,
                                   int(hf));
        bool exact_bitwise = true, mma_taken = true;
        Err  mma_err{};
        for (uint32_t pass = 0; pass < 2u; ++pass) { // 0 = exact_chunked, 1 = mma
            Scr          S0 = make_scr(pm, P), S1 = make_scr(pm, P);
            Buf          o0 = make_buf(uint64_t(P) * D * 2u), o1 = make_buf(uint64_t(P) * D * 2u);
            Buf          h0 = upload(a0.hc0), h1 = upload(a1.hc0);
            Buf          w0 = make_buf(nv::nvfp4_group_ws_bytes(P, pm.topk, pm.E));
            Buf          w1 = make_buf(nv::nvfp4_group_ws_bytes(P, pm.topk, pm.E));
            const auto   l0 = layer_args(pm, S0, a0.xb.view(), o0.view(), h0.view(), a0.injb.view(), P, true, hf);
            const auto   l1 = layer_args(pm, S1, a1.xb.view(), o1.view(), h1.view(), a1.injb.view(), P, true, hf);
            if (pass == 0u) {
                exact_bitwise = run_exact(l0, true).ok() && run_exact(l1, true).ok();
                for (uint32_t r = 0; r < P && exact_bitwise; ++r) {
                    exact_bitwise =
                        same_host(o1.as<uint16_t>() + size_t(r) * D, o0.as<uint16_t>() + size_t(perm[r]) * D, size_t(D) * 2u) &&
                        same_host(h1.as<uint16_t>() + size_t(r) * kHc * D, h0.as<uint16_t>() + size_t(perm[r]) * kHc * D,
                                  size_t(kHc) * D * 2u);
                }
                exact_bitwise = exact_bitwise && guards_ok(o0) && guards_ok(o1) && guards_ok(h0) && guards_ok(h1);
            } else {
                Status e0, e1;
                mma_taken = run_mma(l0, w0, &e0) && run_mma(l1, w1, &e1) && e0.ok() && e1.ok();
                const uint16_t* p0 = o0.as<uint16_t>();
                const uint16_t* p1 = o1.as<uint16_t>();
                mma_err            = measure(
                    size_t(P) * D, [&](size_t i) { return double(bf2f(p1[i])); },
                    [&](size_t i) { return double(bf2f(p0[size_t(perm[i / D]) * D + i % D])); });
                mma_taken = mma_taken && guards_ok(o0) && guards_ok(o1) && guards_ok(w0) && guards_ok(w1);
            }
        }
        check(exact_bitwise, "%s: exact_chunked out / hc_x permute bitwise, canaries intact", nm.c_str());
        if (check(mma_taken, "%s: mma taken on both orders, canaries intact", nm.c_str())) {
            tol(nm + " mma out[perm] vs permuted run", mma_err, 2e-2, 4e-3);
        }
    }
}

// =================================================================================================================
// P5: vectorized NVFP4 GEMV (K in {256, 512, 2048}, x 16B aligned, x_stride % 8 == 0): FP64 oracle + R=1..8 parity
// =================================================================================================================
void prop_gemv_vec_k(uint32_t trials) {
    section("P5 nvfp4_gemv_exact vectorized K in {256, 512, 2048}: FP64 oracle + R=1..8 bitwise parity");
    begin_property(5);
    static const uint32_t kKs[] = {256u, 512u, 2048u};
    static const uint32_t kNs[] = {1u, 4u, 7u, 16u, 64u, 128u, 256u};
    for (uint32_t t = 0; t < trials; ++t) {
        const uint32_t k       = (t < 3u) ? kKs[t] : g_rng.pick(kKs);
        const uint32_t n       = (t < 3u) ? kNs[(t * 2u + 1u) % 7u] : g_rng.pick(kNs);
        const uint32_t rows    = (t < 3u) ? g_rng.range(2u, 8u) : g_rng.range(1u, 8u);
        // Mix 16B-aligned (% 8 == 0) and 4B-aligned even (% 8 != 0) x_stride to test 16B vs 4B row parity.
        const uint32_t xs = (t < 3u) ? (k + 2u * g_rng.range(1u, 3u))
                                     : ((g_rng.below(2u) == 0u) ? (k + 8u * g_rng.below(3u))
                                                                : (k + 2u * g_rng.below(5u)));
        const bool     f32     = (t >= 3u) && (g_rng.below(4u) == 0u);
        const bool     hc_fuse = !f32 && ((t < 3u) || (g_rng.below(2u) == 0u));
        const bool     strided = hc_fuse && (g_rng.below(2u) == 0u);
        const uint32_t hc_rs   = strided ? (kHc * n + 8u * g_rng.range(1u, 3u)) : 0u;
        const uint32_t inj_s   = strided ? (kHc + 2u * g_rng.range(1u, 4u)) : 0u;
        const uint32_t eff_hcs = (hc_rs == 0u) ? (kHc * n) : hc_rs;
        const uint32_t eff_ijs = (inj_s == 0u) ? kHc : inj_s;
        const uint32_t yb      = f32 ? 4u : 2u;

        std::vector<float> wo(size_t(n) * k);
        const float        amp = 1.0f / std::sqrt(float(k));
        for (auto& v : wo) {
            v = g_rng.unif(-amp, amp);
        }
        const QProj                 q   = quantize(wo, 1, n, k);
        Buf                         wd  = upload(q.data);
        Buf                         wa  = upload(q.aux);
        const std::vector<uint16_t> xh  = rand_bf16(size_t(rows) * xs, -1.0f, 1.0f);
        const std::vector<uint16_t> hc0 = hc_fuse ? rand_bf16(size_t(rows) * eff_hcs, -2.0f, 2.0f) : std::vector<uint16_t>{};
        const std::vector<uint16_t> inj = hc_fuse ? rand_bf16(size_t(rows) * eff_ijs, 0.0f, 2.0f) : std::vector<uint16_t>{};
        Buf                         xb  = upload(xh);
        Buf                         y   = make_buf(uint64_t(rows) * n * yb);
        Buf                         hcx = hc_fuse ? upload(hc0) : Buf{};
        Buf                         ijb = hc_fuse ? upload(inj) : Buf{};

        nv::Nvfp4GemvArgs g{};
        const Status      bs = NvW::bind_projection(wd.view(), wa.view(), 1, n, k, &g.w, &g.s_block, &g.s_tensor);
        g.x                  = xb.view();
        g.y                  = y.view();
        g.rows               = rows;
        g.n                  = n;
        g.k                  = k;
        g.x_stride           = xs;
        g.out_f32            = f32;
        if (hc_fuse) {
            g.hc_x          = hcx.view();
            g.hc_inj        = ijb.view();
            g.hc_fuse       = true;
            g.hc_count      = kHc;
            g.hc_row_stride = hc_rs;
            g.inj_stride    = inj_s;
        }
        const std::string nm = fmt("P5[%u] rows=%u n=%u k=%u xs=%u %s hc=%d strided=%d", t, rows, n, k, xs,
                                   f32 ? "F32" : "BF16", int(hc_fuse), int(strided));
        const Status      gs = bs.ok() ? run_frame([&](CudaStream& s) { return nv::nvfp4_gemv_exact(s, g); }) : bs;
        if (!check(gs.ok(), "%s: launch (%s)", nm.c_str(), gs.message.c_str())) {
            continue;
        }
        std::vector<double> ref(size_t(rows) * n, 0.0);
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t j = 0; j < n; ++j) {
                for (uint32_t kk = 0; kk < k; ++kk) {
                    ref[size_t(r) * n + j] += q.w64(0, j, kk) * double(bf2f(xh[size_t(r) * xs + kk]));
                }
            }
        }
        tol(nm,
            measure(ref.size(),
                    [&](size_t i) { return f32 ? double(y.as<float>()[i]) : double(bf2f(y.as<uint16_t>()[i])); },
                    [&](size_t i) { return ref[i]; }),
            2e-2, -1.0);
        check(guards_ok(y) && (!hc_fuse || guards_ok(hcx)), "%s: canaries intact", nm.c_str());

        if (hc_fuse && !strided) {
            check(hc_write_matches(hc0, y, ijb, hcx, rows, n), "%s: hc_write matches", nm.c_str());
        }

        // G0 R=1..8 bitwise parity vs 1-row calls (for both hc_fuse=false and hc_fuse=true).
        Buf  y1  = make_buf(uint64_t(rows) * n * yb);
        Buf  hc1 = hc_fuse ? upload(hc0) : Buf{};
        bool ok1 = true;
        for (uint32_t r = 0; r < rows; ++r) {
            nv::Nvfp4GemvArgs g1 = g;
            g1.x                 = xb.at(uint64_t(r) * xs * 2u, uint64_t(k) * 2u);
            g1.y                 = y1.at(uint64_t(r) * n * yb, uint64_t(n) * yb);
            g1.rows              = 1u;
            g1.x_stride          = 0u;
            g1.y_stride          = 0u;
            if (hc_fuse) {
                g1.hc_x          = hc1.at(uint64_t(r) * eff_hcs * 2u, uint64_t(kHc) * n * 2u);
                g1.hc_inj        = ijb.at(uint64_t(r) * eff_ijs * 2u, uint64_t(kHc) * 2u);
                g1.hc_row_stride = 0u;
                g1.inj_stride    = 0u;
            }
            ok1 = ok1 && run_frame([&](CudaStream& s) { return nv::nvfp4_gemv_exact(s, g1); }).ok();
        }
        const bool y_eq  = same(y1, y, uint64_t(rows) * n * yb);
        const bool hc_eq = !hc_fuse || same(hc1, hcx, uint64_t(rows) * eff_hcs * 2u);
        check(ok1 && y_eq && hc_eq && guards_ok(y1) && (!hc_fuse || guards_ok(hc1)),
              "%s: R-row vs 1-row bitwise parity (y=%d hc_x=%d)", nm.c_str(), int(y_eq), int(hc_eq));
    }
}

// =================================================================================================================
// P6: exhaustive 4,096-pair (e2m1, e4m3) SM121 hardware PTX dequant vs scalar reference
// =================================================================================================================
void prop_sm121_dequant_exhaustive() {
    section("P6 exhaustive 4,096-pair (e2m1, e4m3) SM121 hardware PTX dequant vs scalar");
    begin_property(6);
    // 256 pairs x 2 passes: pass 0 sets s0 = s, s1 = s ^ 0x5A; pass 1 sets s0 = s, s1 = s.
    // Each pair has w.x = 0x76543210 (e2m1 0..7), w.y = 0xFEDCBA98 (e2m1 8..15), w.z = w.x, w.w = w.y,
    // covering all 16 E2M1 codes x all 256 E4M3 codes in both low-byte (s0) and high-byte (s1) scale lanes.
    constexpr uint32_t kPairs = 256u;
    bool               all_finite_bit_exact = true;
    bool               all_nan_valid        = true;
    uint32_t           finite_checked       = 0u;
    uint32_t           nan_checked          = 0u;
    uint32_t           mismatch_sample      = 0u;

    for (uint32_t pass = 0u; pass < 2u; ++pass) {
        std::vector<uint4>    wpacks(kPairs);
        std::vector<uint16_t> sb_pairs(kPairs);
        for (uint32_t s = 0u; s < kPairs; ++s) {
            wpacks[s]       = make_uint4(0x76543210u, 0xFEDCBA98u, 0x76543210u, 0xFEDCBA98u);
            const uint8_t s0 = uint8_t(s);
            const uint8_t s1 = uint8_t(pass == 0u ? (s ^ 0x5Au) : s);
            sb_pairs[s]      = uint16_t(s0) | (uint16_t(s1) << 8);
        }
        Buf wb  = upload(wpacks);
        Buf sbb = upload(sb_pairs);
        Buf out_hw  = make_buf(uint64_t(kPairs) * 32u * 2u);
        Buf out_ref = make_buf(uint64_t(kPairs) * 32u * 2u);
        const Status st = run_frame([&](CudaStream& strm) {
            return nv::detail::launch_nvfp4_dequant_probe(strm.raw_stream(), wb.as<void>(), sbb.as<uint16_t>(), kPairs,
                                                          out_hw.as<uint16_t>(), out_ref.as<uint16_t>());
        });
        if (!check(st.ok(), "P6 pass=%u launch (%s)", pass, st.message.c_str())) {
            continue;
        }
        check(guards_ok(out_hw) && guards_ok(out_ref), "P6 pass=%u canaries intact", pass);
        const uint16_t* hw  = out_hw.as<uint16_t>();
        const uint16_t* ref = out_ref.as<uint16_t>();
        for (uint32_t s = 0u; s < kPairs; ++s) {
            const uint32_t s0 = sb_pairs[s] & 0xFFu;
            const uint32_t s1 = sb_pairs[s] >> 8;
            for (uint32_t elem = 0u; elem < 32u; ++elem) {
                const uint32_t sc   = (elem < 16u) ? s0 : s1;
                const uint32_t nib  = elem & 15u;
                const uint16_t got  = hw[s * 32u + elem];
                const uint16_t dref = ref[s * 32u + elem];
                if (e4m3_is_nan(sc)) {
                    ++nan_checked;
                    const bool got_nan = (got & 0x7FFFu) > 0x7F80u;
                    const bool ref_nan = (dref & 0x7FFFu) > 0x7F80u;
                    if (!got_nan || !ref_nan) {
                        all_nan_valid = false;
                    }
                } else {
                    ++finite_checked;
                    const uint16_t href = f2bf(mul_rn(e2m1_f(nib), e4m3_f(sc)));
                    if (got != dref || got != href) {
                        if (mismatch_sample == 0u) {
                            mismatch_sample = (sc << 24) | (nib << 16) | got;
                        }
                        all_finite_bit_exact = false;
                    }
                }
            }
        }
    }
    check(all_finite_bit_exact && finite_checked == 2u * 254u * 32u,
          "P6 finite (e2m1, e4m3) bit-exact vs device scalar & CPU (checked=%u, sample=0x%08x)", finite_checked,
          mismatch_sample);
    check(all_nan_valid && nan_checked == 2u * 2u * 32u,
          "P6 NaN E4M3 (0x7F/0xFF) preserves NaN across all 16 E2M1 codes (checked=%u)", nan_checked);
}

// =================================================================================================================
// P7: adaptive tile_m = 4 / 32 / 64 parity + ws monotonicity + 16B/2B weight alignment fallback
// =================================================================================================================
void prop_adaptive_bm(uint32_t trials) {
    section("P7 adaptive tile_m = 4 / 32 / 64 parity vs nvfp4_moe_exact_chunked + alignment fallback");
    begin_property(7);

    // Monotonicity across tier boundaries (32 -> 33 and 1024 -> 1025).
    bool mono = true;
    for (uint32_t E : {1u, 8u, 256u, 1024u}) {
        for (uint32_t k : {1u, 4u, 8u, 16u}) {
            uint64_t prev = 0ull;
            for (uint32_t r : {1u, 8u, 31u, 32u, 33u, 34u, 63u, 64u, 65u, 512u, 1024u, 1025u, 1026u, 2048u}) {
                const uint64_t b = nv::nvfp4_group_ws_bytes(r, k, E);
                mono             = mono && (b > 0ull) && ((b % 4ull) == 0ull) && (b >= prev);
                prev             = b;
            }
        }
    }
    check(mono && nv::nvfp4_moe_tile_m(8u) == 4u && nv::nvfp4_moe_tile_m(32u) == 4u &&
              nv::nvfp4_moe_tile_m(33u) == 32u && nv::nvfp4_moe_tile_m(1024u) == 32u &&
              nv::nvfp4_moe_tile_m(1025u) == 64u,
          "P7 adaptive tile_m tier selection (4/32/64) and workspace monotonicity across 32/1024");

    // Parity across grouped Warp-GEMV (8, 16, 32), BM=32 (33, 64, 128, 256), and BM=64 (1025, 1088).
    struct BmCase {
        uint32_t rows, bm, E, topk, D, I, Is;
    };
    static const BmCase kCases[] = {
        {8u, 4u, 32u, 4u, 128u, 128u, 64u},
        {16u, 4u, 64u, 8u, 128u, 192u, 128u},
        {32u, 4u, 128u, 8u, 256u, 128u, 128u},
        {33u, 32u, 64u, 4u, 128u, 128u, 64u},
        {64u, 32u, 64u, 8u, 128u, 192u, 64u},
        {128u, 32u, 64u, 4u, 128u, 128u, 64u},
        {256u, 32u, 32u, 4u, 128u, 128u, 64u},
        {1025u, 64u, 8u, 2u, 64u, 64u, 64u},
        {1088u, 64u, 8u, 2u, 64u, 64u, 64u},
    };
    const uint32_t n_cases = sizeof(kCases) / sizeof(kCases[0]);
    for (uint32_t ci = 0u; ci < n_cases; ++ci) {
        const BmCase& c = kCases[ci];
        if (trials < 2u && ci == n_cases - 1u) {
            continue;
        }
        const bool        hf   = (g_rng.below(2u) == 0u);
        const bool        hc   = (g_rng.below(2u) == 0u);
        const Router      mode = (ci == 1u) ? Router::Zero : (ci == 3u ? Router::Tied : Router::Normal);
        const QMoe        m    = make_qmoe(c.E, c.topk, c.D, c.I, c.Is, mode);
        const std::string nm   = fmt("P7[%u] bm=%u rows=%u E=%u k=%u D=%u I=%u hf=%d hc=%d", ci, c.bm, c.rows, c.E,
                                     c.topk, c.D, c.I, int(hf), int(hc));
        Act act   = make_act(c.rows, c.D);
        Scr Sr    = make_scr(m, c.rows), St = make_scr(m, c.rows);
        Buf o_ref = make_buf(uint64_t(c.rows) * c.D * 2u), o_tc = make_buf(uint64_t(c.rows) * c.D * 2u);
        Buf h_ref = upload(act.hc0), h_tc = upload(act.hc0);
        Buf ws    = make_buf(nv::nvfp4_group_ws_bytes(c.rows, c.topk, c.E));
        const Status es =
            run_exact(layer_args(m, Sr, act.xb.view(), o_ref.view(), h_ref.view(), act.injb.view(), c.rows, hc, hf),
                      true);
        if (!check(es.ok(), "%s: exact_chunked reference (%s)", nm.c_str(), es.message.c_str())) {
            continue;
        }
        Status     e;
        if (c.bm >= 32u) {
            setenv("STATOR_NO_V10_MOE_W4A8", "1", 1);
            setenv("STATOR_NO_V15_ROUTER_TC", "1", 1);
        }
        const bool took =
            run_mma(layer_args(m, St, act.xb.view(), o_tc.view(), h_tc.view(), act.injb.view(), c.rows, hc, hf), ws,
                    &e);
        if (c.bm >= 32u) {
            unsetenv("STATOR_NO_V10_MOE_W4A8");
            unsetenv("STATOR_NO_V15_ROUTER_TC");
        }
        if (!check(took && e.ok(), "%s: taken (%s)", nm.c_str(), e.message.c_str())) {
            continue;
        }
        const uint16_t* a = o_tc.as<uint16_t>();
        const uint16_t* b = o_ref.as<uint16_t>();
        tol(nm + " out", measure(size_t(c.rows) * c.D, [&](size_t i) { return double(bf2f(a[i])); },
                                 [&](size_t i) { return double(bf2f(b[i])); }),
            2e-2, 4e-3);
        if (hc) {
            const uint16_t* ha = h_tc.as<uint16_t>();
            const uint16_t* hb = h_ref.as<uint16_t>();
            tol(nm + " hc_x", measure(size_t(c.rows) * kHc * c.D, [&](size_t i) { return double(bf2f(ha[i])); },
                                      [&](size_t i) { return double(bf2f(hb[i])); }),
                2e-2, 4e-3);
        }
        const bool lg  = same(St.logits, Sr.logits, uint64_t(c.rows) * c.E * 2u);
        const bool ids = same(St.ids, Sr.ids, uint64_t(c.rows) * c.topk * 4u);
        const bool wt  = same(St.weights, Sr.weights, uint64_t(c.rows) * c.topk * 2u);
        const bool hcw = hc ? hc_write_matches(act.hc0, o_tc, act.injb, h_tc, c.rows, c.D)
                            : same_host(h_tc.as<uint16_t>(), act.hc0.data(), act.hc0.size() * 2u);
        check(lg && ids && wt && hcw && guards_ok(o_tc) && guards_ok(h_tc) && guards_ok(ws) && scr_guards_ok(St),
              "%s: routing bitwise, HcWrite intact, canaries intact", nm.c_str());
    }

    // 4B-aligned w_gate (not 16B-aligned) and 1B-aligned s_gate_block (not 2B-aligned) cleanly fall back.
    {
        const QMoe     m = make_qmoe(8u, 2u, 64u, 64u, 64u, Router::Normal);
        const uint32_t R = 16u;
        Act            act = make_act(R, m.D);
        Scr            S   = make_scr(m, R);
        Buf            out = make_buf(uint64_t(R) * m.D * 2u), hcx = upload(act.hc0);
        Buf            ws  = make_buf(nv::nvfp4_group_ws_bytes(R, m.topk, m.E));
        Buf            wm  = make_buf(m.g.data.size() + 16u);
        std::memcpy(wm.as<uint8_t>() + 4u, m.g.data.data(), m.g.data.size());
        Buf sbm = make_buf(m.g.aux.size() + 16u);
        std::memcpy(sbm.as<uint8_t>() + 1u, m.g.aux.data(), m.g.aux.size());

        auto base = layer_args(m, S, act.xb.view(), out.view(), hcx.view(), act.injb.view(), R, true, false);
        fill(out, 0xFFu);
        auto a_w4           = base;
        a_w4.experts.w_gate = wm.at(4u, m.g.data.size());
        Status     e1;
        const bool t1 = run_mma(a_w4, ws, &e1);
        check(!t1 && e1.ok() && all_bytes(out, 0xFFu), "P7 w_gate 4B-aligned (non-16B): false + OK, untouched");

        auto a_sb1                 = base;
        a_sb1.experts.s_gate_block = sbm.at(1u, NvW::block_scale_bytes(m.E, m.I, m.D));
        Status     e2;
        const bool t2 = run_mma(a_sb1, ws, &e2);
        check(!t2 && e2.ok() && all_bytes(out, 0xFFu), "P7 s_gate_block 1B-aligned (non-2B): false + OK, untouched");
    }
}

// =================================================================================================================
// P8: grouped Warp-GEMV (rows <= 32, hotspots 5..9, invalid experts, K > 2048, rollback) + 256-thread BM=32
// =================================================================================================================
void prop_grouped_gemv_and_bm32(uint32_t trials) {
    section("P8 grouped Warp-GEMV (rows <= 32, hotspots, invalid ids, fallback) + 256-thread BM=32");
    begin_property(8);

    // P8a: Dense workspace monotonicity across 32/1024 boundaries.
    bool mono = true;
    for (uint32_t E : {1u, 8u, 256u, 1024u}) {
        for (uint32_t k : {1u, 4u, 8u, 16u}) {
            uint64_t prev = 0ull;
            for (uint32_t r = 1u; r <= 40u; ++r) {
                const uint64_t b = nv::nvfp4_group_ws_bytes(r, k, E);
                mono             = mono && (b > 0ull) && ((b % 4ull) == 0ull) && (b >= prev);
                prev             = b;
            }
            prev = nv::nvfp4_group_ws_bytes(1020u, k, E);
            for (uint32_t r = 1021u; r <= 1030u; ++r) {
                const uint64_t b = nv::nvfp4_group_ws_bytes(r, k, E);
                mono             = mono && (b > 0ull) && ((b % 4ull) == 0ull) && (b >= prev);
                prev             = b;
            }
        }
    }
    check(mono, "P8a nvfp4_group_ws_bytes dense monotonicity across 1..40 (32->33) and 1020..1030 (1024->1025)");

    // P8b: Grouped Warp-GEMV full-layer parity across rows in {8, 12, 16, 24, 32} + K > 2048 __ldg path.
    static const uint32_t kGemvRows[] = {8u, 12u, 16u, 24u, 32u};
    for (uint32_t ri = 0u; ri < 5u; ++ri) {
        const uint32_t R     = kGemvRows[ri];
        const bool     big_k = (ri == 2u); // exercises use_smem == false (__ldg fallback for k_dim > 2048)
        const uint32_t E     = big_k ? 8u : 32u;
        const uint32_t topk  = big_k ? 4u : 8u;
        const uint32_t D     = big_k ? 2112u : g_rng.pick(kDI);
        const uint32_t I     = big_k ? 64u : g_rng.pick(kDI);
        const uint32_t Is    = 64u;
        const bool     hf    = (g_rng.below(2u) == 0u);
        const bool     hc    = (g_rng.below(2u) == 0u);
        const Router   mode  = (ri % 2u == 1u) ? Router::Zero : Router::Normal;
        const QMoe     m     = make_qmoe(E, topk, D, I, Is, mode);
        const std::string nm = fmt("P8b[%u] rows=%u E=%u k=%u D=%u I=%u router=%s", ri, R, E, topk, D, I,
                                   router_name(mode));
        Act act   = make_act(R, D);
        Scr Sr    = make_scr(m, R), St = make_scr(m, R);
        Buf o_ref = make_buf(uint64_t(R) * D * 2u), o_tc = make_buf(uint64_t(R) * D * 2u);
        Buf h_ref = upload(act.hc0), h_tc = upload(act.hc0);
        Buf ws    = make_buf(nv::nvfp4_group_ws_bytes(R, topk, E));
        const Status es =
            run_exact(layer_args(m, Sr, act.xb.view(), o_ref.view(), h_ref.view(), act.injb.view(), R, hc, hf), true);
        if (!check(es.ok(), "%s: exact_chunked reference (%s)", nm.c_str(), es.message.c_str())) {
            continue;
        }
        Status     e;
        const bool took =
            run_mma(layer_args(m, St, act.xb.view(), o_tc.view(), h_tc.view(), act.injb.view(), R, hc, hf), ws, &e);
        if (!check(took && e.ok(), "%s: taken (%s)", nm.c_str(), e.message.c_str())) {
            continue;
        }
        const uint16_t* a = o_tc.as<uint16_t>();
        const uint16_t* b = o_ref.as<uint16_t>();
        tol(nm + " out", measure(size_t(R) * D, [&](size_t i) { return double(bf2f(a[i])); },
                                 [&](size_t i) { return double(bf2f(b[i])); }),
            2e-2, 4e-3);
        const bool lg  = same(St.logits, Sr.logits, uint64_t(R) * E * 2u);
        const bool ids = same(St.ids, Sr.ids, uint64_t(R) * topk * 4u);
        const bool wt  = same(St.weights, Sr.weights, uint64_t(R) * topk * 2u);
        const bool hcw = hc ? hc_write_matches(act.hc0, o_tc, act.injb, h_tc, R, D)
                            : same_host(h_tc.as<uint16_t>(), act.hc0.data(), act.hc0.size() * 2u);
        check(lg && ids && wt && hcw && guards_ok(o_tc) && guards_ok(h_tc) && guards_ok(ws) && scr_guards_ok(St),
              "%s: routing bitwise, HcWrite intact, canaries intact", nm.c_str());
    }

    // P8c: Direct launch_nvfp4_moe_experts_mma with 5..9-pair expert hotspots + invalid expert IDs (-1, E, E+5).
    for (uint32_t t = 0u; t < std::max(trials, 5u); ++t) {
        const uint32_t R       = kGemvRows[t % 5u];
        const uint32_t hotspot = 5u + (t % 5u); // 5, 6, 7, 8, 9 pairs on expert 0
        const uint32_t E       = 16u;
        const uint32_t topk    = 4u;
        const uint32_t D       = (t == 0u) ? 512u : g_rng.pick(kDI);
        const uint32_t I       = (t == 1u) ? 192u : g_rng.pick(kDI); // 192 tests non-256-multiple tail
        const QMoe     m       = make_qmoe(E, topk, D, I, 64u, Router::Normal);
        const uint32_t P       = R * topk;
        std::vector<int32_t>  h_ids(P);
        std::vector<uint16_t> h_wts(P);
        for (uint32_t pi = 0u; pi < P; ++pi) {
            if (pi < hotspot) {
                h_ids[pi] = 0; // hotspot expert 0 with 5..9 pairs (splits across 2..3 tile_m=4 tiles)
            } else if (pi % 7u == 0u) {
                h_ids[pi] = -1; // negative invalid expert id
            } else if (pi % 11u == 0u) {
                h_ids[pi] = int32_t(E + (pi % 3u)); // out-of-range invalid expert id
            } else {
                h_ids[pi] = int32_t(1u + g_rng.below(E - 1u));
            }
            h_wts[pi] = f2bf(g_rng.unif(0.1f, 0.5f));
        }
        const std::vector<uint16_t> h_x = rand_bf16(size_t(R) * D, -1.0f, 1.0f);
        Buf xb  = upload(h_x);
        Buf idb = upload(h_ids);
        Buf wtb = upload(h_wts);
        Buf hb  = make_buf(uint64_t(P) * I * 2u);
        Buf yb  = make_buf(uint64_t(P) * D * 2u);
        fill(yb, 0xCCu);
        Buf ws = make_buf(nv::nvfp4_group_ws_bytes(R, topk, E));

        nv::detail::Nvfp4GroupLaunch gl{};
        gl.x               = xb.as<uint16_t>();
        gl.ids             = idb.as<int32_t>();
        gl.weights         = wtb.as<uint16_t>();
        gl.w.w_gate        = m.ew.w_gate.dev_ptr<const uint8_t>();
        gl.w.sb_gate       = m.ew.s_gate_block.dev_ptr<const uint8_t>();
        gl.w.st_gate       = m.ew.s_gate_tensor.dev_ptr<const float>();
        gl.w.w_up          = m.ew.w_up.dev_ptr<const uint8_t>();
        gl.w.sb_up         = m.ew.s_up_block.dev_ptr<const uint8_t>();
        gl.w.st_up         = m.ew.s_up_tensor.dev_ptr<const float>();
        gl.w.w_down        = m.ew.w_down.dev_ptr<const uint8_t>();
        gl.w.sb_down       = m.ew.s_down_block.dev_ptr<const uint8_t>();
        gl.w.st_down       = m.ew.s_down_tensor.dev_ptr<const float>();
        gl.h               = hb.as<uint16_t>();
        gl.y               = yb.as<uint16_t>();
        gl.ws              = ws.as<void>();
        gl.rows            = R;
        gl.top_k           = topk;
        gl.n_experts       = E;
        gl.d_model         = D;
        gl.d_ff            = I;
        const Status st = run_frame([&](CudaStream& s) { return nv::detail::launch_nvfp4_moe_experts_mma(s.raw_stream(), gl); });
        const std::string nm = fmt("P8c[%u] rows=%u hotspot=%u D=%u I=%u", t, R, hotspot, D, I);
        if (!check(st.ok(), "%s: launch (%s)", nm.c_str(), st.message.c_str())) {
            continue;
        }

        // Contract BF16-rounded FP64 oracle for all P pairs (invalid expert ids must be exact 0x0000).
        std::vector<double> ref(size_t(P) * D, 0.0), xd(D), hv(I);
        bool                invalid_zero = true;
        const uint16_t*     yg           = yb.as<uint16_t>();
        for (uint32_t pi = 0u; pi < P; ++pi) {
            const int32_t e = h_ids[pi];
            if (e < 0 || uint32_t(e) >= E) {
                for (uint32_t d = 0u; d < D; ++d) {
                    invalid_zero = invalid_zero && (yg[size_t(pi) * D + d] == 0u);
                }
                continue;
            }
            const uint32_t r  = pi / topk;
            const uint32_t eu = uint32_t(e);
            for (uint32_t kk = 0u; kk < D; ++kk) {
                xd[kk] = double(bf2f(h_x[size_t(r) * D + kk]));
            }
            for (uint32_t j = 0u; j < I; ++j) {
                double gv = 0.0, uv = 0.0;
                for (uint32_t kk = 0u; kk < D; ++kk) {
                    gv += m.g.w64(eu, j, kk) * xd[kk];
                    uv += m.u.w64(eu, j, kk) * xd[kk];
                }
                const float g_bf   = bf2f(f2bf(float(gv)));
                const float u_bf   = bf2f(f2bf(float(uv)));
                const float silu_g = bf2f(f2bf(g_bf / (1.0f + std::exp(-g_bf))));
                hv[j]              = double(bf2f(f2bf(mul_rn(silu_g, u_bf))));
            }
            const float wk = bf2f(h_wts[pi]);
            for (uint32_t d = 0u; d < D; ++d) {
                double yv = 0.0;
                for (uint32_t ii = 0u; ii < I; ++ii) {
                    yv += m.d.w64(eu, d, ii) * hv[ii];
                }
                const float d_bf         = bf2f(f2bf(float(yv)));
                ref[size_t(pi) * D + d]  = double(bf2f(f2bf(mul_rn(d_bf, wk))));
            }
        }
        tol(nm + " y_experts", measure(ref.size(), [&](size_t i) { return double(bf2f(yg[i])); },
                                       [&](size_t i) { return ref[i]; }),
            2e-2, 4e-3);
        check(invalid_zero && guards_ok(hb) && guards_ok(yb) && guards_ok(ws),
              "%s: invalid expert ids exact 0x0000, canaries intact", nm.c_str());
    }

    // P8d: STATOR_NO_V06_MOE_GROUPED_GEMV rollback toggles + fallback to bm16 for rows <= 32.
    {
        static const char* kOff[] = {"1", "true", "TRUE", "yes", "on"};
        static const char* kOn[]  = {"0", "", "false", "off"};
        bool               env_ok = true;
        for (const char* v : kOff) {
            setenv(nv::kGroupedGemvDisableEnv, v, 1);
            env_ok = env_ok && !nv::grouped_gemv_enabled();
        }
        for (const char* v : kOn) {
            setenv(nv::kGroupedGemvDisableEnv, v, 1);
            env_ok = env_ok && nv::grouped_gemv_enabled();
        }
        unsetenv(nv::kGroupedGemvDisableEnv);
        check(env_ok, "P8d grouped_gemv_enabled() re-reads %s across disable/enable spellings",
              nv::kGroupedGemvDisableEnv);

        for (uint32_t R : {8u, 16u, 32u}) {
            const QMoe m   = make_qmoe(32u, 4u, 128u, 128u, 64u, Router::Normal);
            Act        act = make_act(R, m.D);
            Scr        Sr  = make_scr(m, R), St = make_scr(m, R);
            Buf        o_ref = make_buf(uint64_t(R) * m.D * 2u), o_fb = make_buf(uint64_t(R) * m.D * 2u);
            Buf        h_ref = upload(act.hc0), h_fb = upload(act.hc0);
            Buf        ws = make_buf(nv::nvfp4_group_ws_bytes(R, m.topk, m.E));
            const Status es =
                run_exact(layer_args(m, Sr, act.xb.view(), o_ref.view(), h_ref.view(), act.injb.view(), R, true, false),
                          true);
            setenv(nv::kGroupedGemvDisableEnv, "1", 1);
            Status     e;
            const bool took =
                run_mma(layer_args(m, St, act.xb.view(), o_fb.view(), h_fb.view(), act.injb.view(), R, true, false),
                        ws, &e);
            unsetenv(nv::kGroupedGemvDisableEnv);
            const std::string nm = fmt("P8d fallback rows=%u", R);
            if (check(es.ok() && took && e.ok(), "%s: taken via bm16 fallback (%s)", nm.c_str(), e.message.c_str())) {
                const uint16_t* a = o_fb.as<uint16_t>();
                const uint16_t* b = o_ref.as<uint16_t>();
                tol(nm + " out", measure(size_t(R) * m.D, [&](size_t i) { return double(bf2f(a[i])); },
                                         [&](size_t i) { return double(bf2f(b[i])); }),
                    2e-2, 4e-3);
                check(same(St.logits, Sr.logits, uint64_t(R) * m.E * 2u) &&
                          same(St.ids, Sr.ids, uint64_t(R) * m.topk * 4u) &&
                          same(St.weights, Sr.weights, uint64_t(R) * m.topk * 2u) &&
                          hc_write_matches(act.hc0, o_fb, act.injb, h_fb, R, m.D) && guards_ok(o_fb) &&
                          guards_ok(h_fb) && guards_ok(ws) && scr_guards_ok(St),
                      "%s: routing + HcWrite bitwise, canaries intact", nm.c_str());
            }
        }
    }

    // P8e: 256-thread BM=32 parity across rows in {33, 64, 128, 256, 1024}.
    {
        struct Bm32Case {
            uint32_t rows, E, topk, D, I, Is;
            Router   mode;
        };
        static const Bm32Case kBm32[] = {
            {33u, 64u, 4u, 128u, 192u, 64u, Router::Normal},
            {64u, 32u, 8u, 256u, 128u, 128u, Router::Zero},
            {128u, 64u, 4u, 192u, 128u, 64u, Router::Tied},
            {256u, 32u, 4u, 128u, 128u, 64u, Router::Normal},
            {1024u, 8u, 2u, 64u, 64u, 64u, Router::Normal},
        };
        for (uint32_t ci = 0u; ci < 5u; ++ci) {
            const Bm32Case& c = kBm32[ci];
            if (trials < 2u && ci == 4u) {
                continue;
            }
            const bool hf = (ci % 2u == 0u);
            const bool hc = (ci % 2u == 1u);
            const QMoe m  = make_qmoe(c.E, c.topk, c.D, c.I, c.Is, c.mode);
            const std::string nm = fmt("P8e[%u] rows=%u E=%u k=%u D=%u I=%u router=%s", ci, c.rows, c.E, c.topk,
                                       c.D, c.I, router_name(c.mode));
            Act act   = make_act(c.rows, c.D);
            Scr Sr    = make_scr(m, c.rows), St = make_scr(m, c.rows);
            Buf o_ref = make_buf(uint64_t(c.rows) * c.D * 2u), o_tc = make_buf(uint64_t(c.rows) * c.D * 2u);
            Buf h_ref = upload(act.hc0), h_tc = upload(act.hc0);
            Buf ws    = make_buf(nv::nvfp4_group_ws_bytes(c.rows, c.topk, c.E));
            const Status es =
                run_exact(layer_args(m, Sr, act.xb.view(), o_ref.view(), h_ref.view(), act.injb.view(), c.rows, hc, hf),
                          true);
            Status     e;
            setenv("STATOR_NO_V10_MOE_W4A8", "1", 1);
            setenv("STATOR_NO_V15_ROUTER_TC", "1", 1);
            const bool took =
                run_mma(layer_args(m, St, act.xb.view(), o_tc.view(), h_tc.view(), act.injb.view(), c.rows, hc, hf),
                        ws, &e);
            unsetenv("STATOR_NO_V10_MOE_W4A8");
            unsetenv("STATOR_NO_V15_ROUTER_TC");
            if (!check(es.ok() && took && e.ok(), "%s: taken (%s)", nm.c_str(), e.message.c_str())) {
                continue;
            }
            const uint16_t* a = o_tc.as<uint16_t>();
            const uint16_t* b = o_ref.as<uint16_t>();
            tol(nm + " out", measure(size_t(c.rows) * c.D, [&](size_t i) { return double(bf2f(a[i])); },
                                     [&](size_t i) { return double(bf2f(b[i])); }),
                2e-2, 4e-3);
            const bool hcw = hc ? hc_write_matches(act.hc0, o_tc, act.injb, h_tc, c.rows, c.D)
                                : same_host(h_tc.as<uint16_t>(), act.hc0.data(), act.hc0.size() * 2u);
            check(same(St.logits, Sr.logits, uint64_t(c.rows) * c.E * 2u) &&
                      same(St.ids, Sr.ids, uint64_t(c.rows) * c.topk * 4u) &&
                      same(St.weights, Sr.weights, uint64_t(c.rows) * c.topk * 2u) && hcw && guards_ok(o_tc) &&
                      guards_ok(h_tc) && guards_ok(ws) && scr_guards_ok(St),
                  "%s: routing + HcWrite bitwise, canaries intact", nm.c_str());
        }
    }
}

// =================================================================================================================
// P9: SM121 mxf4nvf4.block_scale.scale_vec::4X.m16n8k64 fragment & scale operand empirical probe + 0-ULP oracle
// =================================================================================================================
void prop_mxf4nvf4_mma_probe(uint32_t trials) {
    section("P9 SM121 mxf4nvf4.block_scale.scale_vec::4X.m16n8k64 empirical layout probe + 0-ULP oracle");
    begin_property(9);

    int dev = 0, maj = 0, min = 0;
    if (cudaGetDevice(&dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess && maj < 12) {
        std::printf("  [SKIP] P9 requires sm_120+ (found sm_%d%d)\n", maj, min);
        return;
    }

    auto run_probe = [&](uint32_t n_cases, const std::vector<uint32_t>& a, const std::vector<uint32_t>& b,
                         const std::vector<uint32_t>& sa, const std::vector<uint32_t>& sb,
                         const std::vector<float>* c, std::vector<float>* d_out) -> bool {
        Buf ba  = upload(a);
        Buf bb  = upload(b);
        Buf bsa = upload(sa);
        Buf bsb = upload(sb);
        Buf bc  = c ? upload(*c) : Buf{};
        Buf bd  = make_buf(uint64_t(n_cases) * 128u * sizeof(float));
        const Status st = run_frame([&](CudaStream& s) {
            return nv::detail::launch_nvfp4_mxf4_mma_probe(
                s.raw_stream(), n_cases, ba.as<uint32_t>(), bb.as<uint32_t>(), bsa.as<uint32_t>(), bsb.as<uint32_t>(),
                c ? bc.as<float>() : nullptr, bd.as<float>());
        });
        if (!st.ok()) {
            check(false, "P9 probe launch failed: %s", st.message.c_str());
            return false;
        }
        d_out->assign(bd.as<float>(), bd.as<float>() + size_t(n_cases) * 128u);
        return guards_ok(bd);
    };

    // P9a: Assert exact sa(lane, byte) -> (row, k_blk) and sb(lane, byte) -> (col, k_blk) for {0, 0}:
    //   sa: tig==0 -> row gid, k_blk=byte; tig==1 -> row gid+8, k_blk=byte; tig>=2 -> unused.
    //   sb: tig==0 -> col gid, k_blk=byte; tig>=1 -> unused.
    {
        const uint32_t        n_cases = 256u;
        std::vector<uint32_t> a(size_t(n_cases) * 128u, 0x22222222u);
        std::vector<uint32_t> b(size_t(n_cases) * 64u, 0x22222222u);
        std::vector<uint32_t> sa(size_t(n_cases) * 32u, 0u);
        std::vector<uint32_t> sb(size_t(n_cases) * 32u, 0u);
        for (uint32_t i = 0u; i < 128u; ++i) {
            const uint32_t lane = i >> 2, byt = i & 3u;
            for (uint32_t l = 0u; l < 32u; ++l) {
                sb[size_t(i) * 32u + l] = 0x38383838u;
            }
            sa[size_t(i) * 32u + lane] = 0x38u << (8u * byt);

            const uint32_t j = 128u + i;
            for (uint32_t l = 0u; l < 32u; ++l) {
                sa[size_t(j) * 32u + l] = 0x38383838u;
            }
            sb[size_t(j) * 32u + lane] = 0x38u << (8u * byt);
        }
        std::vector<float> d;
        if (!run_probe(n_cases, a, b, sa, sb, nullptr, &d)) {
            return;
        }
        bool sa_ok = true, sb_ok = true;
        for (uint32_t i = 0u; i < 128u; ++i) {
            const uint32_t lane = i >> 2, byt = i & 3u, gid = lane >> 2, tig = lane & 3u;
            const int32_t  exp_row = (tig < 2u) ? int32_t(gid + tig * 8u) : -1;
            const int32_t  exp_col = (tig == 0u) ? int32_t(gid) : -1;
            (void)byt;
            for (uint32_t dl = 0u; dl < 32u; ++dl) {
                for (uint32_t dr = 0u; dr < 4u; ++dr) {
                    const uint32_t dm  = (dl >> 2) + ((dr >= 2u) ? 8u : 0u);
                    const uint32_t dn  = (dl & 3u) * 2u + (dr & 1u);
                    const float    va  = d[size_t(i) * 128u + dl * 4u + dr];
                    const float    expa = (int32_t(dm) == exp_row) ? 16.0f : 0.0f;
                    sa_ok              = sa_ok && (va == expa);
                    const float vb     = d[size_t(128u + i) * 128u + dl * 4u + dr];
                    const float expb   = (int32_t(dn) == exp_col) ? 16.0f : 0.0f;
                    sb_ok              = sb_ok && (vb == expb);
                }
            }
        }
        check(sa_ok && sb_ok, "P9a sa/sb {0,0} lane/byte -> row/col mapping exact (sa=%d sb=%d)", int(sa_ok),
              int(sb_ok));
    }

    // P9b: Pair every active sa(row, k_blk) with every active sb(col, k_blk) to prove exact K-block matching.
    {
        const uint32_t        n_cases = 256u;
        std::vector<uint32_t> a(size_t(n_cases) * 128u, 0x22222222u);
        std::vector<uint32_t> b(size_t(n_cases) * 64u, 0x22222222u);
        std::vector<uint32_t> sa(size_t(n_cases) * 32u, 0u);
        std::vector<uint32_t> sb(size_t(n_cases) * 32u, 0u);
        for (uint32_t ia = 0u; ia < 16u; ++ia) {
            const uint32_t gid_a = (ia & 7u), tig_a = (ia >> 3) & 1u;
            for (uint32_t ib = 0u; ib < 16u; ++ib) {
                const uint32_t cid  = ia * 16u + ib;
                // ia encodes (row_0_or_8, kba) on gid=0; ib encodes (col_0, kbb) on gid=0
                const uint32_t kba = ia & 3u, rhalf = (ia >> 2) & 1u;
                const uint32_t kbb = ib & 3u;
                (void)gid_a;
                (void)tig_a;
                sa[size_t(cid) * 32u + rhalf] = 0x38u << (8u * kba);
                sb[size_t(cid) * 32u + 0u]    = 0x38u << (8u * kbb);
            }
        }
        std::vector<float> d;
        if (!run_probe(n_cases, a, b, sa, sb, nullptr, &d)) {
            return;
        }
        bool kb_ok = true;
        for (uint32_t ia = 0u; ia < 16u; ++ia) {
            const uint32_t kba = ia & 3u, rhalf = (ia >> 2) & 1u;
            for (uint32_t ib = 0u; ib < 16u; ++ib) {
                const uint32_t cid = ia * 16u + ib;
                const uint32_t kbb = ib & 3u;
                const float    d0  = d[size_t(cid) * 128u + 0u];
                const float    d2  = d[size_t(cid) * 128u + 2u];
                const float    e0  = (kba == kbb && rhalf == 0u) ? 16.0f : 0.0f;
                const float    e2  = (kba == kbb && rhalf == 1u) ? 16.0f : 0.0f;
                kb_ok              = kb_ok && (d0 == e0) && (d2 == e2);
            }
        }
        check(kb_ok, "P9b sa/sb byte index -> k_block 0..3 correspondence exact across all 16x16 pairs");
    }

    auto pack_a = [&](const uint8_t matA[16][64], std::vector<uint32_t>& out_a, size_t off) {
        for (uint32_t lane = 0u; lane < 32u; ++lane) {
            const uint32_t gid = lane >> 2, tig = lane & 3u;
            uint32_t       r0 = 0u, r1 = 0u, r2 = 0u, r3 = 0u;
            for (uint32_t j = 0u; j < 8u; ++j) {
                r0 |= uint32_t(matA[gid][tig * 8u + j] & 0xFu) << (4u * j);
                r1 |= uint32_t(matA[gid + 8u][tig * 8u + j] & 0xFu) << (4u * j);
                r2 |= uint32_t(matA[gid][32u + tig * 8u + j] & 0xFu) << (4u * j);
                r3 |= uint32_t(matA[gid + 8u][32u + tig * 8u + j] & 0xFu) << (4u * j);
            }
            out_a[off + lane * 4u + 0u] = r0;
            out_a[off + lane * 4u + 1u] = r1;
            out_a[off + lane * 4u + 2u] = r2;
            out_a[off + lane * 4u + 3u] = r3;
        }
    };
    auto pack_b = [&](const uint8_t matB[8][64], std::vector<uint32_t>& out_b, size_t off) {
        for (uint32_t lane = 0u; lane < 32u; ++lane) {
            const uint32_t gid = lane >> 2, tig = lane & 3u;
            uint32_t       r0 = 0u, r1 = 0u;
            for (uint32_t j = 0u; j < 8u; ++j) {
                r0 |= uint32_t(matB[gid][tig * 8u + j] & 0xFu) << (4u * j);
                r1 |= uint32_t(matB[gid][32u + tig * 8u + j] & 0xFu) << (4u * j);
            }
            out_b[off + lane * 2u + 0u] = r0;
            out_b[off + lane * 2u + 1u] = r1;
        }
    };
    auto pack_sa = [&](const uint8_t scA[16][4], std::vector<uint32_t>& out_sa, size_t off) {
        for (uint32_t lane = 0u; lane < 32u; ++lane) {
            const uint32_t gid = lane >> 2, tig = lane & 3u;
            if (tig < 2u) {
                const uint32_t r = gid + tig * 8u;
                out_sa[off + lane] = uint32_t(scA[r][0]) | (uint32_t(scA[r][1]) << 8) |
                                     (uint32_t(scA[r][2]) << 16) | (uint32_t(scA[r][3]) << 24);
            } else {
                out_sa[off + lane] = 0u;
            }
        }
    };
    auto pack_sb = [&](const uint8_t scB[8][4], std::vector<uint32_t>& out_sb, size_t off) {
        for (uint32_t lane = 0u; lane < 32u; ++lane) {
            const uint32_t gid = lane >> 2, tig = lane & 3u;
            if (tig == 0u) {
                out_sb[off + lane] = uint32_t(scB[gid][0]) | (uint32_t(scB[gid][1]) << 8) |
                                     (uint32_t(scB[gid][2]) << 16) | (uint32_t(scB[gid][3]) << 24);
            } else {
                out_sb[off + lane] = 0u;
            }
        }
    };

    // P9c: Probe exact mapping of A(lane, reg, nib) and B(lane, reg, nib) across all 64 k-positions.
    {
        const uint32_t        n_cases = 128u;
        std::vector<uint32_t> a(size_t(n_cases) * 128u, 0u);
        std::vector<uint32_t> b(size_t(n_cases) * 64u, 0u);
        std::vector<uint32_t> sa(size_t(n_cases) * 32u, 0x38383838u);
        std::vector<uint32_t> sb(size_t(n_cases) * 32u, 0x38383838u);
        for (uint32_t k = 0u; k < 64u; ++k) {
            uint8_t        matA[16][64]{}, matB[8][64]{};
            const uint32_t m = k % 16u, n = k % 8u;
            matA[m][k] = 0x2u; // 1.0
            matB[n][k] = 0x2u; // 1.0
            pack_a(matA, a, size_t(k) * 128u);
            pack_b(matB, b, size_t(k) * 64u);

            std::memset(matB, 0, sizeof(matB));
            matB[n][k ^ 1u] = 0x2u;
            pack_a(matA, a, size_t(64u + k) * 128u);
            pack_b(matB, b, size_t(64u + k) * 64u);
        }
        std::vector<float> d;
        if (run_probe(n_cases, a, b, sa, sb, nullptr, &d)) {
            bool frag_ok = true;
            for (uint32_t k = 0u; k < 64u; ++k) {
                const uint32_t m = k % 16u, n = k % 8u;
                for (uint32_t dl = 0u; dl < 32u; ++dl) {
                    for (uint32_t dr = 0u; dr < 4u; ++dr) {
                        const uint32_t dm  = (dl >> 2) + ((dr >= 2u) ? 8u : 0u);
                        const uint32_t dn  = (dl & 3u) * 2u + (dr & 1u);
                        const float    got = d[size_t(k) * 128u + dl * 4u + dr];
                        const float    exp = (dm == m && dn == n) ? 1.0f : 0.0f;
                        frag_ok            = frag_ok && (got == exp) && (d[size_t(64u + k) * 128u + dl * 4u + dr] == 0.0f);
                    }
                }
            }
            check(frag_ok, "P9c m16n8k64 A/B/D fragment nibble layout exact across all 64 k-positions & 16x8 coords");
        }
    }

    // P9d: Randomized 16x64x8 tiles with exact E2M1 (all 16 codes including 0x8 '-0') x UE4M3 scales -> 0-ULP vs FP32!
    // Use UE4M3 scale exponents in [5..9] (values 0.25..15.0) so every partial sum <= 64*36*225 = 518,400 is exact in FP32
    // (0 ULP independent of summation tree order), plus edge case checks for -0 (0x8) and UE4M3 0x00..0x7E.
    {
        const uint32_t        n_cases = std::max(trials * 8u, 16u);
        std::vector<uint32_t> a(size_t(n_cases) * 128u, 0u);
        std::vector<uint32_t> b(size_t(n_cases) * 64u, 0u);
        std::vector<uint32_t> sa(size_t(n_cases) * 32u, 0u);
        std::vector<uint32_t> sb(size_t(n_cases) * 32u, 0u);
        std::vector<float>    c(size_t(n_cases) * 128u, 0.0f);
        std::vector<float>    oracle(size_t(n_cases) * 16u * 8u, 0.0f);

        for (uint32_t cid = 0u; cid < n_cases; ++cid) {
            uint8_t matA[16][64], matB[8][64], scA[16][4], scB[8][4];
            for (uint32_t m = 0u; m < 16u; ++m) {
                for (uint32_t k = 0u; k < 64u; ++k) {
                    matA[m][k] = uint8_t(g_rng.below(16u)); // includes 0x8 (-0)
                }
                for (uint32_t kb = 0u; kb < 4u; ++kb) {
                    // exp 5..9 (2^-2 .. 2^2), mantissa 0..7 => exact integer/quarter multiples
                    scA[m][kb] = (cid == 0u && kb == 0u) ? 0x00u : uint8_t(((5u + g_rng.below(5u)) << 3) | g_rng.below(8u));
                }
            }
            for (uint32_t n = 0u; n < 8u; ++n) {
                for (uint32_t k = 0u; k < 64u; ++k) {
                    matB[n][k] = uint8_t(g_rng.below(16u));
                }
                for (uint32_t kb = 0u; kb < 4u; ++kb) {
                    scB[n][kb] = uint8_t(((5u + g_rng.below(5u)) << 3) | g_rng.below(8u));
                }
            }
            // Force case 1 to test E2M1 -0 (0x8) x max finite UE4M3 (0x7E = 448.0) == +0.0f!
            if (cid == 1u) {
                for (uint32_t k = 0u; k < 64u; ++k) {
                    matA[0][k] = 0x8u;
                    matB[0][k] = 0x7u; // 6.0
                }
                for (uint32_t kb = 0u; kb < 4u; ++kb) {
                    scA[0][kb] = 0x7Eu; // 448.0
                    scB[0][kb] = 0x7Eu; // 448.0
                }
            }
            pack_a(matA, a, size_t(cid) * 128u);
            pack_b(matB, b, size_t(cid) * 64u);
            pack_sa(scA, sa, size_t(cid) * 32u);
            pack_sb(scB, sb, size_t(cid) * 32u);

            // C = small exact integers
            for (uint32_t l = 0u; l < 128u; ++l) {
                c[size_t(cid) * 128u + l] = float(int32_t(g_rng.range(0u, 10u)) - 5);
            }
            for (uint32_t m = 0u; m < 16u; ++m) {
                for (uint32_t n = 0u; n < 8u; ++n) {
                    const uint32_t dl = (m & 7u) * 4u + (n >> 1);
                    const uint32_t dr = ((m >= 8u) ? 2u : 0u) + (n & 1u);
                    double         acc = double(c[size_t(cid) * 128u + dl * 4u + dr]);
                    for (uint32_t kb = 0u; kb < 4u; ++kb) {
                        double dot = 0.0;
                        for (uint32_t j = 0u; j < 16u; ++j) {
                            dot += double(e2m1_f(matA[m][kb * 16u + j])) * double(e2m1_f(matB[n][kb * 16u + j]));
                        }
                        acc += dot * double(e4m3_f(scA[m][kb])) * double(e4m3_f(scB[n][kb]));
                    }
                    oracle[size_t(cid) * 128u + m * 8u + n] = float(acc);
                }
            }
        }
        std::vector<float> d;
        if (run_probe(n_cases, a, b, sa, sb, &c, &d)) {
            uint32_t max_ulp = 0u;
            size_t   mismatches = 0u;
            for (uint32_t cid = 0u; cid < n_cases; ++cid) {
                for (uint32_t dl = 0u; dl < 32u; ++dl) {
                    for (uint32_t dr = 0u; dr < 4u; ++dr) {
                        const uint32_t dm  = (dl >> 2) + ((dr >= 2u) ? 8u : 0u);
                        const uint32_t dn  = (dl & 3u) * 2u + (dr & 1u);
                        const float    got = d[size_t(cid) * 128u + dl * 4u + dr];
                        const float    ref = oracle[size_t(cid) * 128u + dm * 8u + dn];
                        if (got != ref) {
                            ++mismatches;
                            const uint32_t ug = f_bits(got), ur = f_bits(ref);
                            const uint32_t ulp = (ug > ur) ? (ug - ur) : (ur - ug);
                            max_ulp            = std::max(max_ulp, ulp);
                        }
                    }
                }
            }
            check(mismatches == 0u,
                  "P9d mxf4nvf4 m16n8k64 0-ULP exact vs scalar FP32 oracle across %u tiles (mismatches=%zu max_ulp=%u)",
                  n_cases, mismatches, max_ulp);
        }
    }
}

// =================================================================================================================
// P10: qw4_nvfp4_moe_mma (mxf4nvf4) vs W4A16 BF16 reference (rows=33,64,128,512,1024) + speedup vs STATOR_NO_V07_HW_FP4_MMA=1
// =================================================================================================================
void prop_hw_fp4_mma_parity_and_bench(uint32_t trials) {
    section("P10 mxf4nvf4 MoE MMA vs W4A16 BF16 reference (rows=33,64,128,512,1024) + speedup");
    begin_property(10);

    int dev = 0, maj = 0, min = 0;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
        (void)cudaGetLastError();
        maj = 0;
        min = 0;
    }
    const bool sm120_plus = (maj >= 12);

    // P10a: STATOR_V07_HW_FP4_MMA opt-in + STATOR_NO_V07_HW_FP4_MMA disable override + runtime sm >= 12.0 gate.
    {
        static const char* kTrue[]  = {"1", "true", "TRUE", "yes", "on"};
        static const char* kFalse[] = {"0", "", "false", "off"};
        bool               env_ok   = true;
        unsetenv(nv::kHwFp4MmaEnableEnv);
        unsetenv(nv::kHwFp4MmaDisableEnv);
        env_ok = env_ok && !nv::hw_fp4_mma_enabled(); // default off
        for (const char* v : kTrue) {
            setenv(nv::kHwFp4MmaEnableEnv, v, 1);
            env_ok = env_ok && (nv::hw_fp4_mma_enabled() == sm120_plus);
        }
        for (const char* v : kFalse) {
            setenv(nv::kHwFp4MmaEnableEnv, v, 1);
            env_ok = env_ok && !nv::hw_fp4_mma_enabled();
        }
        setenv(nv::kHwFp4MmaEnableEnv, "1", 1);
        for (const char* v : kTrue) {
            setenv(nv::kHwFp4MmaDisableEnv, v, 1);
            env_ok = env_ok && !nv::hw_fp4_mma_enabled();
        }
        for (const char* v : kFalse) {
            setenv(nv::kHwFp4MmaDisableEnv, v, 1);
            env_ok = env_ok && (nv::hw_fp4_mma_enabled() == sm120_plus);
        }
        unsetenv(nv::kHwFp4MmaDisableEnv);
        unsetenv(nv::kHwFp4MmaEnableEnv);
        check(env_ok && !nv::hw_fp4_mma_enabled(),
              "P10a hw_fp4_mma_enabled() defaults off, honors %s opt-in & %s disable override on sm_%d%d (>=120=%d)",
              nv::kHwFp4MmaEnableEnv, nv::kHwFp4MmaDisableEnv, maj, min, int(sm120_plus));
    }
    if (!sm120_plus) {
        std::printf("  [SKIP] P10b/P10c require sm_120+ (found sm_%d%d)\n", maj, min);
        return;
    }

    // P10b: gate_up + down parity against W4A16 BF16 MMA reference (STATOR_NO_V07_HW_FP4_MMA=1).
    static const uint32_t kRows[] = {33u, 64u, 128u, 512u, 1024u, 1088u};
    for (uint32_t ri = 0u; ri < 6u; ++ri) {
        const uint32_t R = kRows[ri];
        if (trials < 2u && ri == 5u) {
            continue;
        }
        const uint32_t E    = (R >= 512u) ? 16u : 64u;
        const uint32_t topk = (R >= 512u) ? 4u : 8u;
        const uint32_t D    = (R >= 512u) ? 128u : 256u;
        const uint32_t I    = (R >= 512u) ? 128u : 192u;
        const QMoe     m    = make_qmoe(E, topk, D, I, 64u, (ri % 2u == 1u) ? Router::Zero : Router::Normal);
        const uint32_t P    = R * topk;
        const std::vector<uint16_t> h_x = rand_bf16(size_t(R) * D, -1.0f, 1.0f);
        std::vector<int32_t>        h_ids(P);
        std::vector<uint16_t>       h_wts(P);
        for (uint32_t pi = 0u; pi < P; ++pi) {
            h_ids[pi] = (ri == 1u && pi % 13u == 0u) ? -1 : int32_t(g_rng.below(E));
            h_wts[pi] = f2bf(g_rng.unif(0.05f, 0.5f));
        }
        Buf xb  = upload(h_x);
        Buf idb = upload(h_ids);
        Buf wtb = upload(h_wts);
        Buf h_fp4 = make_buf(uint64_t(P) * I * 2u), y_fp4 = make_buf(uint64_t(P) * D * 2u);
        Buf h_fast = make_buf(uint64_t(P) * I * 2u), y_fast = make_buf(uint64_t(P) * D * 2u);
        Buf h_bf16 = make_buf(uint64_t(P) * I * 2u), y_bf16 = make_buf(uint64_t(P) * D * 2u);
        Buf ws = make_buf(nv::nvfp4_group_ws_bytes(R, topk, E));

        auto make_gl = [&](Buf& hb, Buf& yb) {
            nv::detail::Nvfp4GroupLaunch gl{};
            gl.x         = xb.as<uint16_t>();
            gl.ids       = idb.as<int32_t>();
            gl.weights   = wtb.as<uint16_t>();
            gl.w.w_gate  = m.ew.w_gate.dev_ptr<const uint8_t>();
            gl.w.sb_gate = m.ew.s_gate_block.dev_ptr<const uint8_t>();
            gl.w.st_gate = m.ew.s_gate_tensor.dev_ptr<const float>();
            gl.w.w_up    = m.ew.w_up.dev_ptr<const uint8_t>();
            gl.w.sb_up   = m.ew.s_up_block.dev_ptr<const uint8_t>();
            gl.w.st_up   = m.ew.s_up_tensor.dev_ptr<const float>();
            gl.w.w_down  = m.ew.w_down.dev_ptr<const uint8_t>();
            gl.w.sb_down = m.ew.s_down_block.dev_ptr<const uint8_t>();
            gl.w.st_down = m.ew.s_down_tensor.dev_ptr<const float>();
            gl.h         = hb.as<uint16_t>();
            gl.y         = yb.as<uint16_t>();
            gl.ws        = ws.as<void>();
            gl.rows      = R;
            gl.top_k     = topk;
            gl.n_experts = E;
            gl.d_model   = D;
            gl.d_ff      = I;
            return gl;
        };

        setenv(nv::kHwFp4MmaEnableEnv, "1", 1);
        unsetenv(nv::kHwFp4MmaDisableEnv);
        const Status s_fp4 =
            run_frame([&](CudaStream& s) { return nv::detail::launch_nvfp4_moe_experts_mma(s.raw_stream(), make_gl(h_fp4, y_fp4)); });
        auto         gl_fast = make_gl(h_fast, y_fast);
        gl_fast.preserve_h   = false;
        const Status s_fast  = run_frame([&](CudaStream& s) {
            return nv::detail::launch_nvfp4_moe_experts_mma(s.raw_stream(), gl_fast);
        });
        unsetenv(nv::kHwFp4MmaEnableEnv);
        setenv("STATOR_NO_V10_MOE_W4A8", "1", 1);
        const Status s_bf16 =
            run_frame([&](CudaStream& s) { return nv::detail::launch_nvfp4_moe_experts_mma(s.raw_stream(), make_gl(h_bf16, y_bf16)); });
        unsetenv("STATOR_NO_V10_MOE_W4A8");

        const std::string nm = fmt("P10b[%u] rows=%u E=%u k=%u D=%u I=%u", ri, R, E, topk, D, I);
        if (!check(s_fp4.ok() && s_fast.ok() && s_bf16.ok(), "%s: launch (fp4=%s fast=%s bf16=%s)", nm.c_str(),
                   s_fp4.message.c_str(), s_fast.message.c_str(), s_bf16.message.c_str())) {
            continue;
        }
        const uint16_t* hf = h_fp4.as<uint16_t>();
        const uint16_t* hb = h_bf16.as<uint16_t>();
        const uint16_t* yf = y_fp4.as<uint16_t>();
        const uint16_t* yq = y_fast.as<uint16_t>();
        const uint16_t* yb = y_bf16.as<uint16_t>();
        tol(nm + " gate_up h", measure(size_t(P) * I, [&](size_t i) { return double(bf2f(hf[i])); },
                                        [&](size_t i) { return double(bf2f(hb[i])); }),
            2e-2, 4e-3);
        tol(nm + " down y", measure(size_t(P) * D, [&](size_t i) { return double(bf2f(yf[i])); },
                                    [&](size_t i) { return double(bf2f(yb[i])); }),
            2e-2, 4e-3);
        tol(nm + " down y(inplace-h)", measure(size_t(P) * D, [&](size_t i) { return double(bf2f(yq[i])); },
                                               [&](size_t i) { return double(bf2f(yb[i])); }),
            2e-2, 4e-3);
        check(guards_ok(h_fp4) && guards_ok(h_fast) && guards_ok(y_fp4) && guards_ok(y_fast) && guards_ok(h_bf16) &&
                  guards_ok(y_bf16) && guards_ok(ws),
              "%s: canaries intact", nm.c_str());
    }

    // P10b (Qwen4 exact D=2048, I=512, E=256, top_k=8; skewed 1e2/1e-2 outlier rows; top_k=1 online gate_up; Inf/NaN rows)
    // evaluated against an FP64 dequant oracle as well as W4A16 BF16 MMA.
    {
        auto compute_fp64_moe_oracle = [&](const QMoe& m, const std::vector<uint16_t>& h_x,
                                           const std::vector<int32_t>& h_ids, const std::vector<uint16_t>& h_wts,
                                           uint32_t R, std::vector<double>* h_ref, std::vector<double>* y_ref) {
            const uint32_t P = R * m.topk;
            h_ref->assign(size_t(P) * m.I, 0.0);
            y_ref->assign(size_t(P) * m.D, 0.0);
            std::vector<std::vector<uint32_t>> by_e(m.E);
            for (uint32_t p = 0u; p < P; ++p) {
                const int32_t e = h_ids[p];
                if (e >= 0 && uint32_t(e) < m.E) {
                    by_e[uint32_t(e)].push_back(p);
                }
            }
            std::vector<double> wg(size_t(m.I) * m.D), wu(size_t(m.I) * m.D), wd(size_t(m.D) * m.I);
            std::vector<double> xd(m.D), hv(m.I);
            for (uint32_t e = 0u; e < m.E; ++e) {
                if (by_e[e].empty()) {
                    continue;
                }
                for (uint32_t j = 0u; j < m.I; ++j) {
                    for (uint32_t k = 0u; k < m.D; ++k) {
                        wg[size_t(j) * m.D + k] = m.g.w64(e, j, k);
                        wu[size_t(j) * m.D + k] = m.u.w64(e, j, k);
                    }
                }
                for (uint32_t j = 0u; j < m.D; ++j) {
                    for (uint32_t i = 0u; i < m.I; ++i) {
                        wd[size_t(j) * m.I + i] = m.d.w64(e, j, i);
                    }
                }
                for (const uint32_t p : by_e[e]) {
                    const uint32_t r = p / m.topk;
                    for (uint32_t k = 0u; k < m.D; ++k) {
                        xd[k] = double(bf2f(h_x[size_t(r) * m.D + k]));
                    }
                    for (uint32_t j = 0u; j < m.I; ++j) {
                        double       gv = 0.0, uv = 0.0;
                        const double* gr = wg.data() + size_t(j) * m.D;
                        const double* ur = wu.data() + size_t(j) * m.D;
                        for (uint32_t k = 0u; k < m.D; ++k) {
                            gv += gr[k] * xd[k];
                            uv += ur[k] * xd[k];
                        }
                        const double s = (gv / (1.0 + std::exp(-gv))) * uv;
                        hv[j]          = s;
                        (*h_ref)[size_t(p) * m.I + j] = s;
                    }
                    const double wk = double(bf2f(h_wts[p]));
                    for (uint32_t j = 0u; j < m.D; ++j) {
                        double        yv = 0.0;
                        const double* dr = wd.data() + size_t(j) * m.I;
                        for (uint32_t i = 0u; i < m.I; ++i) {
                            yv += dr[i] * hv[i];
                        }
                        (*y_ref)[size_t(p) * m.D + j] = yv * wk;
                    }
                }
            }
        };

        auto run_fp64_case = [&](const std::string& nm, const QMoe& m, uint32_t R, const std::vector<uint16_t>& h_x,
                                 const std::vector<int32_t>& h_ids, const std::vector<uint16_t>& h_wts, bool preserve_h,
                                 double max_lim_h, double rel_lim_h, double max_lim_y, double rel_lim_y) {
            const uint32_t P = R * m.topk;
            std::vector<double> h_ref, y_ref;
            compute_fp64_moe_oracle(m, h_x, h_ids, h_wts, R, &h_ref, &y_ref);

            Buf xb = upload(h_x), idb = upload(h_ids), wtb = upload(h_wts);
            Buf h_fp4 = make_buf(uint64_t(P) * m.I * 2u), y_fp4 = make_buf(uint64_t(P) * m.D * 2u);
            Buf h_bf16 = make_buf(uint64_t(P) * m.I * 2u), y_bf16 = make_buf(uint64_t(P) * m.D * 2u);
            Buf ws = make_buf(nv::nvfp4_group_ws_bytes(R, m.topk, m.E));

            auto make_gl = [&](Buf& hb, Buf& yb, bool ph) {
                nv::detail::Nvfp4GroupLaunch gl{};
                gl.x          = xb.as<uint16_t>();
                gl.ids        = idb.as<int32_t>();
                gl.weights    = wtb.as<uint16_t>();
                gl.w.w_gate   = m.ew.w_gate.dev_ptr<const uint8_t>();
                gl.w.sb_gate  = m.ew.s_gate_block.dev_ptr<const uint8_t>();
                gl.w.st_gate  = m.ew.s_gate_tensor.dev_ptr<const float>();
                gl.w.w_up     = m.ew.w_up.dev_ptr<const uint8_t>();
                gl.w.sb_up    = m.ew.s_up_block.dev_ptr<const uint8_t>();
                gl.w.st_up    = m.ew.s_up_tensor.dev_ptr<const float>();
                gl.w.w_down   = m.ew.w_down.dev_ptr<const uint8_t>();
                gl.w.sb_down  = m.ew.s_down_block.dev_ptr<const uint8_t>();
                gl.w.st_down  = m.ew.s_down_tensor.dev_ptr<const float>();
                gl.h          = hb.as<uint16_t>();
                gl.y          = yb.as<uint16_t>();
                gl.ws         = ws.as<void>();
                gl.rows       = R;
                gl.top_k      = m.topk;
                gl.n_experts  = m.E;
                gl.d_model    = m.D;
                gl.d_ff       = m.I;
                gl.preserve_h = ph;
                return gl;
            };

            setenv(nv::kHwFp4MmaEnableEnv, "1", 1);
            unsetenv(nv::kHwFp4MmaDisableEnv);
            const Status s_fp4 = run_frame(
                [&](CudaStream& s) { return nv::detail::launch_nvfp4_moe_experts_mma(s.raw_stream(), make_gl(h_fp4, y_fp4, preserve_h)); });
            unsetenv(nv::kHwFp4MmaEnableEnv);
            setenv("STATOR_NO_V10_MOE_W4A8", "1", 1);
            const Status s_bf16 = run_frame(
                [&](CudaStream& s) { return nv::detail::launch_nvfp4_moe_experts_mma(s.raw_stream(), make_gl(h_bf16, y_bf16, true)); });
            unsetenv("STATOR_NO_V10_MOE_W4A8");

            if (!check(s_fp4.ok() && s_bf16.ok(), "%s: launch (fp4=%s bf16=%s)", nm.c_str(), s_fp4.message.c_str(),
                       s_bf16.message.c_str())) {
                return;
            }
            const uint16_t* hf = h_fp4.as<uint16_t>();
            const uint16_t* yf = y_fp4.as<uint16_t>();
            const uint16_t* hb = h_bf16.as<uint16_t>();
            const uint16_t* yb = y_bf16.as<uint16_t>();
            if (preserve_h) {
                tol(nm + " gate_up h vs fp64",
                    measure(size_t(P) * m.I, [&](size_t i) { return double(bf2f(hf[i])); },
                            [&](size_t i) { return h_ref[i]; }),
                    max_lim_h, rel_lim_h);
                tol(nm + " gate_up h(bf16) vs fp64",
                    measure(size_t(P) * m.I, [&](size_t i) { return double(bf2f(hb[i])); },
                            [&](size_t i) { return h_ref[i]; }),
                    max_lim_h, rel_lim_h);
            }
            tol(nm + " down y vs fp64",
                measure(size_t(P) * m.D, [&](size_t i) { return double(bf2f(yf[i])); },
                        [&](size_t i) { return y_ref[i]; }),
                max_lim_y, rel_lim_y);
            tol(nm + " down y(bf16) vs fp64",
                measure(size_t(P) * m.D, [&](size_t i) { return double(bf2f(yb[i])); },
                        [&](size_t i) { return y_ref[i]; }),
                max_lim_y, rel_lim_y);
            tol(nm + " down y(fp4 vs bf16)",
                measure(size_t(P) * m.D, [&](size_t i) { return double(bf2f(yf[i])); },
                        [&](size_t i) { return double(bf2f(yb[i])); }),
                max_lim_y, rel_lim_y);
            check(guards_ok(h_fp4) && guards_ok(y_fp4) && guards_ok(h_bf16) && guards_ok(y_bf16) && guards_ok(ws),
                  "%s: canaries intact", nm.c_str());
        };

        // Qwen4 exact shape: D=2048, I=512, E=256, top_k=8 (BM=32 at rows=64, BM=64 at rows=136).
        // Note: 4+ BF16 roundings (g, u, silu(g), h, d, y) produce ~4.1e-3 rel_l2 on unrounded FP64 down_y even for bf16_w4a16,
        // so down_y vs unrounded FP64 allows 5e-3 while fp4 vs bf16 checks <= 4e-3.
        const QMoe qm = make_qmoe(256u, 8u, 2048u, 512u, 64u, Router::Normal);
        for (const uint32_t R : {64u, 136u}) {
            const uint32_t              P = R * 8u;
            const std::vector<uint16_t> h_x = rand_bf16(size_t(R) * 2048u, -1.0f, 1.0f);
            std::vector<int32_t>        h_ids(P);
            std::vector<uint16_t>       h_wts(P);
            for (uint32_t pi = 0u; pi < P; ++pi) {
                h_ids[pi] = int32_t(g_rng.below(256u));
                h_wts[pi] = f2bf(g_rng.unif(0.05f, 0.5f));
            }
            run_fp64_case(fmt("P10b_qwen4_unif rows=%u E=256 k=8 D=2048 I=512", R), qm, R, h_x, h_ids, h_wts, true,
                          2e-2, 4e-3, 2e-2, 5e-3);

            // Skewed outlier rows: mostly [-1e-2, 1e-2] with 1e2 spikes per row + all-tiny/all-large rows.
            // Output scale reaches ~500 on spike rows (1 BF16 ULP = 2.0), so max_lim=4.0 & scale-free rel_l2 <= 5e-3.
            std::vector<uint16_t> h_skew(size_t(R) * 2048u);
            for (uint32_t r = 0u; r < R; ++r) {
                if (r % 11u == 0u) {
                    for (uint32_t k = 0u; k < 2048u; ++k) {
                        h_skew[size_t(r) * 2048u + k] = f2bf(g_rng.unif(-1e-2f, 1e-2f));
                    }
                } else {
                    for (uint32_t k = 0u; k < 2048u; ++k) {
                        const bool spike              = (r % 11u == 1u) || (k % 137u == (r % 137u));
                        const float amp               = spike ? 100.0f : 0.01f;
                        h_skew[size_t(r) * 2048u + k] = f2bf(g_rng.unif(-amp, amp));
                    }
                }
            }
            run_fp64_case(fmt("P10b_qwen4_skew rows=%u E=256 k=8 D=2048 I=512", R), qm, R, h_skew, h_ids, h_wts, true,
                          64.0, 5e-3, 4.0, 5e-3);
        }

        // top_k == 1 online-quantized gate_up + down path (BM=32 at rows=33, BM=64 at rows=136).
        const QMoe qm1 = make_qmoe(64u, 1u, 2048u, 512u, 64u, Router::Normal);
        for (const uint32_t R : {33u, 136u}) {
            const std::vector<uint16_t> h_x = rand_bf16(size_t(R) * 2048u, -1.0f, 1.0f);
            std::vector<int32_t>        h_ids(R);
            std::vector<uint16_t>       h_wts(R);
            for (uint32_t r = 0u; r < R; ++r) {
                h_ids[r] = int32_t(g_rng.below(64u));
                h_wts[r] = f2bf(g_rng.unif(0.1f, 0.9f));
            }
            run_fp64_case(fmt("P10b_topk1_online rows=%u E=64 k=1 D=2048 I=512", R), qm1, R, h_x, h_ids, h_wts, true,
                          2e-2, 4e-3, 2e-2, 5e-3);
        }

        // Inf / NaN propagation row parity: non-finite input rows MUST produce non-finite outputs (never finite masked),
        // while all remaining finite rows remain 100% finite and accurate vs FP64 oracle.
        {
            const uint32_t R = 33u, E = 16u, topk = 8u, D = 2048u, I = 512u, P = R * topk;
            const QMoe     mq = make_qmoe(E, topk, D, I, 64u, Router::Normal);
            std::vector<uint16_t> h_x = rand_bf16(size_t(R) * D, -1.0f, 1.0f);
            h_x[size_t(0) * D + 17u]  = 0x7F80u; // row 0: +Inf
            h_x[size_t(1) * D + 513u] = 0xFF80u; // row 1: -Inf
            h_x[size_t(2) * D + 1900u] = 0x7FC0u; // row 2: qNaN
            std::vector<int32_t>  h_ids(P);
            std::vector<uint16_t> h_wts(P);
            for (uint32_t pi = 0u; pi < P; ++pi) {
                h_ids[pi] = int32_t(g_rng.below(E));
                h_wts[pi] = f2bf(g_rng.unif(0.1f, 0.5f));
            }
            std::vector<double> h_ref, y_ref;
            compute_fp64_moe_oracle(mq, h_x, h_ids, h_wts, R, &h_ref, &y_ref);

            Buf xb = upload(h_x), idb = upload(h_ids), wtb = upload(h_wts);
            Buf h_fp4 = make_buf(uint64_t(P) * I * 2u), y_fp4 = make_buf(uint64_t(P) * D * 2u);
            Buf ws = make_buf(nv::nvfp4_group_ws_bytes(R, topk, E));
            nv::detail::Nvfp4GroupLaunch gl{};
            gl.x         = xb.as<uint16_t>();
            gl.ids       = idb.as<int32_t>();
            gl.weights   = wtb.as<uint16_t>();
            gl.w.w_gate  = mq.ew.w_gate.dev_ptr<const uint8_t>();
            gl.w.sb_gate = mq.ew.s_gate_block.dev_ptr<const uint8_t>();
            gl.w.st_gate = mq.ew.s_gate_tensor.dev_ptr<const float>();
            gl.w.w_up    = mq.ew.w_up.dev_ptr<const uint8_t>();
            gl.w.sb_up   = mq.ew.s_up_block.dev_ptr<const uint8_t>();
            gl.w.st_up   = mq.ew.s_up_tensor.dev_ptr<const float>();
            gl.w.w_down  = mq.ew.w_down.dev_ptr<const uint8_t>();
            gl.w.sb_down = mq.ew.s_down_block.dev_ptr<const uint8_t>();
            gl.w.st_down = mq.ew.s_down_tensor.dev_ptr<const float>();
            gl.h         = h_fp4.as<uint16_t>();
            gl.y         = y_fp4.as<uint16_t>();
            gl.ws        = ws.as<void>();
            gl.rows      = R;
            gl.top_k     = topk;
            gl.n_experts = E;
            gl.d_model   = D;
            gl.d_ff      = I;
            setenv(nv::kHwFp4MmaEnableEnv, "1", 1);
            unsetenv(nv::kHwFp4MmaDisableEnv);
            const Status st = run_frame([&](CudaStream& s) { return nv::detail::launch_nvfp4_moe_experts_mma(s.raw_stream(), gl); });
            unsetenv(nv::kHwFp4MmaEnableEnv);
            if (check(st.ok(), "P10b_inf_nan launch (%s)", st.message.c_str())) {
                const uint16_t* hf = h_fp4.as<uint16_t>();
                const uint16_t* yf = y_fp4.as<uint16_t>();
                bool nonfin_ok = true;
                for (uint32_t r = 0u; r < 3u; ++r) {
                    size_t nf_h = 0u, nf_y = 0u;
                    for (uint32_t p = r * topk; p < (r + 1u) * topk; ++p) {
                        for (uint32_t i = 0u; i < I; ++i) {
                            nf_h += size_t(!std::isfinite(bf2f(hf[size_t(p) * I + i])));
                        }
                        for (uint32_t d = 0u; d < D; ++d) {
                            nf_y += size_t(!std::isfinite(bf2f(yf[size_t(p) * D + d])));
                        }
                    }
                    nonfin_ok = nonfin_ok && (nf_h == size_t(topk) * I) && (nf_y == size_t(topk) * D);
                }
                check(nonfin_ok, "P10b_inf_nan non-finite rows (+Inf/-Inf/qNaN) propagate NaN without finite masking");
                const size_t off_p = size_t(3u * topk);
                tol("P10b_inf_nan finite_rows gate_up h vs fp64",
                    measure(size_t(P - off_p) * I, [&](size_t i) { return double(bf2f(hf[off_p * I + i])); },
                            [&](size_t i) { return h_ref[off_p * I + i]; }),
                    2e-2, 4e-3);
                tol("P10b_inf_nan finite_rows down y vs fp64",
                    measure(size_t(P - off_p) * D, [&](size_t i) { return double(bf2f(yf[off_p * D + i])); },
                            [&](size_t i) { return y_ref[off_p * D + i]; }),
                    2e-2, 5e-3);
                check(guards_ok(h_fp4) && guards_ok(y_fp4) && guards_ok(ws), "P10b_inf_nan canaries intact");
            }
        }
    }

    // P10c: Paired A-B-B-A timing benchmark across compute-bound (E=16) and Qwen4-35B sparse (E=256) MoE shapes.
    {
        struct BenchCfg {
            uint32_t E, topk, D, I, rows;
        };
        static const BenchCfg kBench[] = {
            {16u, 8u, 2048u, 512u, 512u},
            {16u, 8u, 2048u, 512u, 1024u},
            {16u, 8u, 2048u, 1024u, 1024u},
            {16u, 8u, 2048u, 512u, 2048u},
            {256u, 8u, 2048u, 512u, 1024u},
        };
        for (const BenchCfg& bc : kBench) {
            const QMoe     m = make_qmoe(bc.E, bc.topk, bc.D, bc.I, 256u, Router::Normal);
            const uint32_t R = bc.rows, P = R * bc.topk;
            const std::vector<uint16_t> h_x = rand_bf16(size_t(R) * bc.D, -1.0f, 1.0f);
            std::vector<int32_t>        h_ids(P);
            std::vector<uint16_t>       h_wts(P);
            for (uint32_t pi = 0u; pi < P; ++pi) {
                h_ids[pi] = int32_t((pi * 17u + (pi / bc.topk) * 7u) % bc.E);
                h_wts[pi] = f2bf(0.125f);
            }
            Buf xb  = upload(h_x);
            Buf idb = upload(h_ids);
            Buf wtb = upload(h_wts);
            Buf hb  = make_buf(uint64_t(P) * bc.I * 2u);
            Buf yb  = make_buf(uint64_t(P) * bc.D * 2u);
            Buf ws  = make_buf(nv::nvfp4_group_ws_bytes(R, bc.topk, bc.E));

            nv::detail::Nvfp4GroupLaunch gl{};
            gl.x          = xb.as<uint16_t>();
            gl.ids        = idb.as<int32_t>();
            gl.weights    = wtb.as<uint16_t>();
            gl.w.w_gate   = m.ew.w_gate.dev_ptr<const uint8_t>();
            gl.w.sb_gate  = m.ew.s_gate_block.dev_ptr<const uint8_t>();
            gl.w.st_gate  = m.ew.s_gate_tensor.dev_ptr<const float>();
            gl.w.w_up     = m.ew.w_up.dev_ptr<const uint8_t>();
            gl.w.sb_up    = m.ew.s_up_block.dev_ptr<const uint8_t>();
            gl.w.st_up    = m.ew.s_up_tensor.dev_ptr<const float>();
            gl.w.w_down   = m.ew.w_down.dev_ptr<const uint8_t>();
            gl.w.sb_down  = m.ew.s_down_block.dev_ptr<const uint8_t>();
            gl.w.st_down  = m.ew.s_down_tensor.dev_ptr<const float>();
            gl.h          = hb.as<uint16_t>();
            gl.y          = yb.as<uint16_t>();
            gl.ws         = ws.as<void>();
            gl.rows       = R;
            gl.top_k      = bc.topk;
            gl.n_experts  = bc.E;
            gl.d_model    = bc.D;
            gl.d_ff       = bc.I;
            gl.preserve_h = false;

            Status launch_st = Status::Ok();
            auto   time_mode = [&](bool hw_fp4) -> double {
                if (hw_fp4) {
                    setenv(nv::kHwFp4MmaEnableEnv, "1", 1);
                    unsetenv(nv::kHwFp4MmaDisableEnv);
                } else {
                    unsetenv(nv::kHwFp4MmaEnableEnv);
                }
                cudaStream_t st = static_cast<cudaStream_t>(g_gpu->stream->raw_stream());
                for (int w = 0; w < 3; ++w) {
                    const Status ls = nv::detail::launch_nvfp4_moe_experts_mma(st, gl);
                    if (!ls.ok() && launch_st.ok()) {
                        launch_st = ls;
                    }
                }
                const Status ws_sync = g_gpu->stream->synchronize();
                if (!ws_sync.ok() && launch_st.ok()) {
                    launch_st = ws_sync;
                }
                cudaEvent_t ev0, ev1;
                cudaEventCreate(&ev0);
                cudaEventCreate(&ev1);
                cudaEventRecord(ev0, st);
                constexpr int kIters = 10;
                for (int it = 0; it < kIters; ++it) {
                    const Status ls = nv::detail::launch_nvfp4_moe_experts_mma(st, gl);
                    if (!ls.ok() && launch_st.ok()) {
                        launch_st = ls;
                    }
                }
                cudaEventRecord(ev1, st);
                cudaEventSynchronize(ev1);
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, ev0, ev1);
                cudaEventDestroy(ev0);
                cudaEventDestroy(ev1);
                return double(ms) / double(kIters);
            };

            const double a1 = time_mode(true);
            const double b1 = time_mode(false);
            const double b2 = time_mode(false);
            const double a2 = time_mode(true);
            unsetenv(nv::kHwFp4MmaEnableEnv);
            unsetenv(nv::kHwFp4MmaDisableEnv);
            const double fp4_ms  = 0.5 * (a1 + a2);
            const double bf16_ms = 0.5 * (b1 + b2);
            const double speedup = bf16_ms / fp4_ms;
            check(launch_st.ok() && fp4_ms > 0.0 && bf16_ms > 0.0,
                  "P10c bench rows=%u (E=%u k=%u D=%u I=%u): mxf4nvf4=%.3f ms vs bf16_w4a16=%.3f ms (speedup=%.2fx)%s",
                  R, bc.E, bc.topk, bc.D, bc.I, fp4_ms, bf16_ms, speedup,
                  launch_st.ok() ? "" : launch_st.message.c_str());
        }
    }
}

// =================================================================================================================
// v0.8.0 helpers (P11 / P12)
// =================================================================================================================
// Host mirror of `cvt.rn.satfinite.e4m3x2.f32`: round-to-nearest-even, |v| >= 448 -> +-448 (0x7E / 0xFE), NaN -> 0x7F.
uint8_t e4m3_rne_sat(float v) {
    if (std::isnan(v)) {
        return 0x7Fu;
    }
    const uint32_t sign = std::signbit(v) ? 0x80u : 0x00u;
    const double   a    = std::fabs(double(v));
    if (a >= 448.0) {
        return uint8_t(sign | 0x7Eu);
    }
    uint32_t lo = 0u, hi = 126u; // largest code with value <= a
    while (lo < hi) {
        const uint32_t mid = (lo + hi + 1u) / 2u;
        if (double(e4m3_f(mid)) <= a) {
            lo = mid;
        } else {
            hi = mid - 1u;
        }
    }
    uint32_t c = lo;
    if (lo < 126u) {
        const double d0 = a - double(e4m3_f(lo)), d1 = double(e4m3_f(lo + 1u)) - a;
        if (d1 < d0 || (d1 == d0 && ((lo + 1u) & 1u) == 0u)) {
            c = lo + 1u;
        }
    }
    return uint8_t(sign | c);
}

inline bool e4m3_same(uint8_t a, uint8_t b) { // +0 / -0 compare equal
    return a == b || ((a & 0x7Fu) == 0u && (b & 0x7Fu) == 0u);
}

double max_abs_vec(const std::vector<double>& v) {
    double m = 0.0;
    for (const double x : v) {
        if (std::isfinite(x)) {
            m = std::max(m, std::fabs(x));
        }
    }
    return m;
}

// Host mirror of qw4_nvfp4_dequant_to_fp8_row for one (E = 1) projection with the applied tensor scale `ts`:
//   p = e4m3(sb) * e2m1(q) (exact), sc = max(amax / 448, 1e-30), w8 = e4m3_rne_sat(p * (1 / sc)), rs = sc * ts.
void sim_w4a8_dequant(const QProj& q, float ts, std::vector<uint8_t>* w8, std::vector<float>* rs) {
    const uint32_t N = q.N, Kd = q.K;
    w8->assign(size_t(N) * Kd, 0u);
    rs->assign(N, 0.0f);
    std::vector<float> p(Kd);
    for (uint32_t n = 0; n < N; ++n) {
        const uint8_t* sb   = q.sb_row(0, n);
        float          amax = 0.0f;
        for (uint32_t k = 0; k < Kd; ++k) {
            p[k] = mul_rn(e4m3_f(sb[k / 16u]), e2m1_f(q.code(0, n, k)));
            amax = std::max(amax, std::fabs(p[k]));
        }
        const float sc  = std::max(amax / 448.0f, 1.0e-30f);
        const float inv = 1.0f / sc;
        for (uint32_t k = 0; k < Kd; ++k) {
            (*w8)[size_t(n) * Kd + k] = e4m3_rne_sat(mul_rn(p[k], inv));
        }
        (*rs)[n] = mul_rn(sc, ts);
    }
}

struct W4A8Scratch {
    Buf xq, xs, raw, w8, rs;
};

// Slack bytes after x_fp8 / x_scale / raw_f32 allow deliberately misaligned (still large enough) views.
W4A8Scratch make_w4a8_scratch(uint32_t rows, uint32_t n, uint32_t k) {
    W4A8Scratch s;
    s.xq  = make_buf(uint64_t(rows) * k + 64u);
    s.xs  = make_buf(uint64_t(rows) * 4u + 64u);
    s.raw = make_buf(uint64_t(rows) * n * 4u + 64u);
    s.w8  = make_buf(uint64_t(n) * k);
    s.rs  = make_buf(uint64_t(n) * 4u);
    return s;
}

bool w4a8_scratch_guards(const W4A8Scratch& s) {
    return guards_ok(s.xq) && guards_ok(s.xs) && guards_ok(s.raw) && guards_ok(s.w8) && guards_ok(s.rs);
}

void w4a8_bind_scratch(nv::Nvfp4DenseMmaArgs& a, const W4A8Scratch& s, uint32_t rows, uint32_t n, uint32_t k) {
    a.x_fp8               = s.xq.at(0u, uint64_t(rows) * k);
    a.x_scale             = s.xs.at(0u, uint64_t(rows) * 4u);
    a.raw_f32             = s.raw.at(0u, uint64_t(rows) * n * 4u);
    a.w_fp8_scratch       = s.w8.at(0u, uint64_t(n) * k);
    a.w_row_scale_scratch = s.rs.at(0u, uint64_t(n) * 4u);
}

bool run_w4a8(const nv::Nvfp4DenseMmaArgs& a, Status* e) {
    bool took = false;
    (void)run_frame([&](CudaStream& s) {
        took = nv::nvfp4_dense_gemm_w4a8(s, a, e);
        return Status::Ok();
    });
    return took;
}

// One taken W4A8 GEMM, checked four ways: (1) dequant scratch BITWISE == host mirror (no E4M3 NaN codes, all-zero
// rows -> finite sc = 1e-30), (2) y vs FP64 over the DEVICE-quantized operands (only FP32 accumulation + output
// rounding remain), (3) y vs the true FP64 NVFP4 oracle (W4A8 quantization bound), (4) fused HcWrite BITWISE ==
// qw4_hc_write(y), y stride padding untouched, canaries intact. Large N is column-sampled for the FP64 GEMMs.
void w4a8_case(const std::string& nm, uint32_t rows, uint32_t n, uint32_t k, uint32_t xs, uint32_t ys, bool f32,
               bool hc, bool tptr, bool zeros) {
    QProj                 q = random_qproj(1, n, k, 1.0f);
    std::vector<uint32_t> zero_rows;
    if (zeros) {
        zero_rows.push_back(0u);
        if (n > 1u) {
            zero_rows.push_back(n / 2u);
        }
        for (const uint32_t zr : zero_rows) {
            std::fill_n(q.data.begin() + std::ptrdiff_t(size_t(zr) * (k / 2u)), k / 2u, uint8_t(0));
        }
    }
    const float ts_host = g_rng.unif(0.5f, 2.0f);
    const float ts      = tptr ? q.st(0) : ts_host; // s_tensor (device) wins over tensor_scale (host)
    Buf         wd = upload(q.data), wa = upload(q.aux);

    nv::Nvfp4DenseMmaArgs a{};
    BufferView            stv{};
    const Status          bs = NvW::bind_projection(wd.view(), wa.view(), 1, n, k, &a.w, &a.s_block, &stv);
    if (!check(bs.ok(), "%s: bind_projection (%s)", nm.c_str(), bs.message.c_str())) {
        return;
    }
    a.s_tensor     = tptr ? stv : BufferView{};
    a.tensor_scale = ts_host;

    std::vector<uint16_t> xh = rand_bf16(size_t(rows) * xs, -1.0f, 1.0f);
    const uint32_t        zx = rows > 1u ? 1u : 0u; // all-zero activation row (x_scale = 1e-30 -> y row = 0)
    if (zeros) {
        std::fill_n(xh.begin() + std::ptrdiff_t(size_t(zx) * xs), k, uint16_t(0));
    }
    Buf            xb     = upload(xh);
    const uint32_t yb     = f32 ? 4u : 2u;
    Buf            y      = make_buf((uint64_t(rows - 1u) * ys + n) * yb);
    fill(y, 0xFFu);
    std::vector<uint16_t> hc0, inj;
    Buf                   hcx, ijb;
    if (hc) {
        hc0 = rand_bf16(size_t(rows) * kHc * n, -2.0f, 2.0f);
        inj = rand_bf16(size_t(rows) * kHc, 0.0f, 2.0f);
        hcx = upload(hc0);
        ijb = upload(inj);
    }
    W4A8Scratch S = make_w4a8_scratch(rows, n, k);
    a.x           = xb.view();
    a.y           = y.view();
    a.rows        = rows;
    a.n           = n;
    a.k           = k;
    a.x_stride    = xs;
    a.y_stride    = ys;
    a.out_f32     = f32;
    if (hc) {
        a.hc_x     = hcx.view();
        a.hc_inj   = ijb.view();
        a.hc_fuse  = true;
        a.hc_count = kHc;
    }
    w4a8_bind_scratch(a, S, rows, n, k);
    Status     e;
    const bool took = run_w4a8(a, &e);
    if (!check(took && e.ok(), "%s: taken (%s)", nm.c_str(), e.message.c_str())) {
        return;
    }

    // (1) dequant scratch vs the host mirror.
    std::vector<uint8_t> w8h;
    std::vector<float>   rsh;
    sim_w4a8_dequant(q, ts, &w8h, &rsh);
    const uint8_t* w8d       = S.w8.as<uint8_t>();
    const float*   rsd       = S.rs.as<float>();
    size_t         code_diff = 0, nan_codes = 0;
    for (size_t i = 0; i < w8h.size(); ++i) {
        nan_codes += (w8d[i] & 0x7Fu) == 0x7Fu ? 1u : 0u;
        code_diff += e4m3_same(w8d[i], w8h[i]) ? 0u : 1u;
    }
    const bool rs_eq   = same_host(rsd, rsh.data(), size_t(n) * 4u);
    bool       zero_ok = true;
    for (const uint32_t zr : zero_rows) {
        zero_ok = zero_ok && std::isfinite(rsd[zr]) && f_bits(rsd[zr]) == f_bits(mul_rn(1.0e-30f, ts));
        for (uint32_t kk = 0; kk < k; ++kk) {
            zero_ok = zero_ok && (w8d[size_t(zr) * k + kk] & 0x7Fu) == 0u;
        }
    }
    check(code_diff == 0 && nan_codes == 0 && rs_eq && zero_ok,
          "%s: dequant w_fp8 / row_scale BITWISE == host mirror (code diffs=%zu, NaN codes=%zu, row_scale=%d, "
          "all-zero rows finite=%d)",
          nm.c_str(), code_diff, nan_codes, int(rs_eq), int(zero_ok));

    // (2) + (3) FP64 oracles (columns sampled when n > 512).
    std::vector<double> lut(256);
    for (uint32_t c = 0; c < 256u; ++c) {
        lut[c] = double(e4m3_f(c));
    }
    const uint8_t*      xq    = S.xq.as<uint8_t>();
    const float*        xsc   = S.xs.as<float>();
    const uint32_t      nstep = n > 512u ? n / 256u : 1u;
    std::vector<double> got, sim, tru, wrow(k);
    bool                zero_y = true;
    for (uint32_t j = 0; j < n; j += nstep) {
        const uint8_t* sb = q.sb_row(0, j);
        for (uint32_t kk = 0; kk < k; ++kk) {
            wrow[kk] = double(ts) * double(e4m3_f(sb[kk / 16u])) * double(e2m1_f(q.code(0, j, kk)));
        }
        const bool zrow = std::find(zero_rows.begin(), zero_rows.end(), j) != zero_rows.end();
        for (uint32_t r = 0; r < rows; ++r) {
            const uint8_t*  wq = w8d + size_t(j) * k;
            const uint8_t*  aq = xq + size_t(r) * k;
            const uint16_t* xr = xh.data() + size_t(r) * xs;
            double          s8 = 0.0, st = 0.0;
            for (uint32_t kk = 0; kk < k; ++kk) {
                s8 += lut[wq[kk]] * lut[aq[kk]];
                st += wrow[kk] * double(bf2f(xr[kk]));
            }
            sim.push_back(s8 * double(rsd[j]) * double(xsc[r]));
            tru.push_back(st);
            const uint64_t yi = uint64_t(r) * ys + j;
            got.push_back(f32 ? double(y.as<float>()[yi]) : double(bf2f(y.as<uint16_t>()[yi])));
            if ((zeros && r == zx) || zrow) {
                zero_y = zero_y && got.back() == 0.0;
            }
        }
    }
    const double smax = max_abs_vec(sim), tmax = max_abs_vec(tru);
    tol(nm + " vs FP64(device-quantized operands)",
        measure(got.size(), [&](size_t i) { return got[i]; }, [&](size_t i) { return sim[i]; }),
        (f32 ? 5e-3 : 8e-3) * smax + 1e-6, f32 ? 2e-3 : 6e-3);
    tol(nm + " vs FP64 NVFP4 oracle (W4A8 bound)",
        measure(got.size(), [&](size_t i) { return got[i]; }, [&](size_t i) { return tru[i]; }), 0.5 * tmax + 1e-6,
        8e-2);

    // (4) HcWrite / stride padding / canaries.
    bool pad_ok = true;
    if (ys > n) {
        for (uint32_t r = 0; r + 1u < rows; ++r) {
            const uint8_t* pb = y.as<uint8_t>() + (uint64_t(r) * ys + n) * yb;
            for (uint64_t b = 0; b < uint64_t(ys - n) * yb; ++b) {
                pad_ok = pad_ok && pb[b] == 0xFFu;
            }
        }
    }
    const bool hcw = !hc || hc_write_matches(hc0, y, ijb, hcx, rows, n);
    check(pad_ok && hcw && zero_y && guards_ok(y) && guards_ok(xb) && w4a8_scratch_guards(S) && (!hc || guards_ok(hcx)),
          "%s: HcWrite %s=%d, y stride padding untouched=%d, zero weight / activation rows -> y == 0 (%d), canaries "
          "intact",
          nm.c_str(), hc ? "BITWISE == qw4_hc_write(y)" : "off", int(hcw), int(pad_ok), int(zero_y));
}

// =================================================================================================================
// P11: dense W4A8 (nvfp4_dense_gemm_w4a8)
// =================================================================================================================
void prop_dense_w4a8(uint32_t trials) {
    section("P11 nvfp4_dense_gemm_w4a8 (NVFP4 -> FP8 row dequant + cuBLASLt FP8 GEMM) vs FP64 oracles + decline");
    begin_property(11);
    static const char* kOff[] = {"1", "true", "TRUE", "True", "yes", "YES", "Yes", "on", "ON", "On"};

    // (a) Randomized shapes (k / 64 = 65 -> K = 4160 exercises the 2-pass K > 4096 dequant with partial lanes).
    static const uint32_t kK64[] = {1u, 2u, 3u, 4u, 8u, 16u, 65u};
    for (uint32_t t = 0; t < trials; ++t) {
        const uint32_t rows = g_rng.range(32u, 80u), n = 16u * g_rng.range(1u, 24u), k = 64u * g_rng.pick(kK64);
        const bool     f32 = g_rng.below(3u) == 0u, hc = !f32 && g_rng.below(2u) == 0u;
        const bool     tptr = g_rng.below(2u) == 0u, zeros = (t == 0u) || g_rng.below(3u) == 0u;
        const uint32_t xs   = k + (g_rng.below(2u) == 0u ? 0u : 2u * g_rng.range(1u, 8u));
        const uint32_t ys   = hc ? n : n + (g_rng.below(2u) == 0u ? 0u : g_rng.range(1u, 9u));
        w4a8_case(fmt("P11a[%u] rows=%u n=%u k=%u xs=%u ys=%u %s hc=%d %s zeros=%d", t, rows, n, k, xs, ys,
                      f32 ? "F32" : "BF16", int(hc), tptr ? "s_tensor" : "tensor_scale", int(zeros)),
                  rows, n, k, xs, ys, f32, hc, tptr, zeros);
    }

    // (b) Qwen4 shapes.
    w4a8_case("P11b qwen4 [N=8192, K=2048] rows=32 BF16 s_tensor", 32, 8192, 2048, 2048, 8192, false, false, true,
              false);
    w4a8_case("P11b qwen4 [N=256, K=8192] rows=48 BF16 hc (2-pass dequant)", 48, 256, 8192, 8192, 256, false, true,
              true, true);
    w4a8_case("P11b qwen4 [N=512, K=2048] rows=64 F32 tensor_scale", 64, 512, 2048, 2048, 512, true, false, false,
              true);
    w4a8_case("P11b qwen4 [N=512, K=2048] rows=40 BF16 hc tensor_scale", 40, 512, 2048, 2048, 512, false, true, false,
              false);

    // (c) prequantized_x: a sibling projection reuses the x_fp8 / x_scale written by a successful call on the same x
    //     (x left unbound) == the same projection re-quantizing x itself; the prequantized call never writes them.
    {
        const uint32_t        rows = 48, n = 128, k = 512;
        const QProj           q1 = random_qproj(1, n, k, 1.0f), q2 = random_qproj(1, n, k, 1.0f);
        Buf                   w1d = upload(q1.data), w1a = upload(q1.aux), w2d = upload(q2.data), w2a = upload(q2.aux);
        std::vector<uint16_t> xh = rand_bf16(size_t(rows) * k, -1.0f, 1.0f);
        Buf                   xb = upload(xh);
        Buf yA = make_buf(uint64_t(rows) * n * 2u), yB = make_buf(uint64_t(rows) * n * 2u),
            yC = make_buf(uint64_t(rows) * n * 2u);
        W4A8Scratch           S = make_w4a8_scratch(rows, n, k);
        nv::Nvfp4DenseMmaArgs a{};
        BufferView            st1{}, st2{};
        const bool bound = NvW::bind_projection(w1d.view(), w1a.view(), 1, n, k, &a.w, &a.s_block, &st1).ok();
        a.s_tensor       = st1;
        a.x              = xb.view();
        a.y              = yA.view();
        a.rows           = rows;
        a.n              = n;
        a.k              = k;
        w4a8_bind_scratch(a, S, rows, n, k);
        Status     eA, eB, eC;
        const bool tA = bound && run_w4a8(a, &eA);
        const std::vector<uint8_t> xq0(S.xq.as<uint8_t>(), S.xq.as<uint8_t>() + size_t(rows) * k);
        const std::vector<uint8_t> xs0(S.xs.as<uint8_t>(), S.xs.as<uint8_t>() + size_t(rows) * 4u);
        nv::Nvfp4DenseMmaArgs      b = a;
        const bool bound2 = NvW::bind_projection(w2d.view(), w2a.view(), 1, n, k, &b.w, &b.s_block, &st2).ok();
        b.s_tensor        = st2;
        b.x               = BufferView{}; // never read when prequantized
        b.y               = yB.view();
        b.prequantized_x  = true;
        const bool tB     = bound2 && run_w4a8(b, &eB);
        const bool kept   = same_host(S.xq.as<uint8_t>(), xq0.data(), xq0.size()) &&
                          same_host(S.xs.as<uint8_t>(), xs0.data(), xs0.size());
        nv::Nvfp4DenseMmaArgs c = b;
        c.x                     = xb.view();
        c.y                     = yC.view();
        c.prequantized_x        = false;
        const bool tC           = run_w4a8(c, &eC);
        check(tA && tB && tC && eA.ok() && eB.ok() && eC.ok() && kept && w4a8_scratch_guards(S) && guards_ok(yB) &&
                  guards_ok(yC),
              "P11c prequantized_x sibling: taken (A=%d B=%d C=%d), x_fp8 / x_scale untouched by the prequantized "
              "call=%d, canaries intact",
              int(tA), int(tB), int(tC), int(kept));
        const uint16_t* pb = yB.as<uint16_t>();
        const uint16_t* pc = yC.as<uint16_t>();
        double          cmax = 0.0;
        for (size_t i = 0; i < size_t(rows) * n; ++i) {
            cmax = std::max(cmax, std::fabs(double(bf2f(pc[i]))));
        }
        tol("P11c sibling (prequantized_x, x unbound) vs re-quantized x",
            measure(size_t(rows) * n, [&](size_t i) { return double(bf2f(pb[i])); },
                    [&](size_t i) { return double(bf2f(pc[i])); }),
            8e-3 * cmax + 1e-6, 1e-3);
    }

    // (d) Decline contract: false, err reset to OK, y / hc_x / every scratch byte untouched (no launch at all).
    {
        const uint32_t              rows = 48, n = 64, k = 256;
        const QProj                 q  = random_qproj(1, n, k, 1.0f);
        Buf                         wd = upload(q.data), wa = upload(q.aux);
        const std::vector<uint16_t> xh  = rand_bf16(size_t(rows) * k, -1.0f, 1.0f);
        const std::vector<uint16_t> hc0 = rand_bf16(size_t(rows) * kHc * n, -2.0f, 2.0f);
        const std::vector<uint16_t> inj = rand_bf16(size_t(rows) * kHc, 0.0f, 2.0f);
        Buf                         xb = upload(xh), hcx = upload(hc0), ijb = upload(inj);
        Buf                         y  = make_buf(uint64_t(rows) * n * 2u);
        W4A8Scratch                 S  = make_w4a8_scratch(rows, n, k);
        nv::Nvfp4DenseMmaArgs       base{};
        BufferView                  stv{};
        const bool bound = NvW::bind_projection(wd.view(), wa.view(), 1, n, k, &base.w, &base.s_block, &stv).ok();
        base.s_tensor    = stv;
        base.x           = xb.view();
        base.y           = y.view();
        base.hc_x        = hcx.view();
        base.hc_inj      = ijb.view();
        base.hc_fuse     = true;
        base.hc_count    = kHc;
        base.rows        = rows;
        base.n           = n;
        base.k           = k;
        w4a8_bind_scratch(base, S, rows, n, k);
        Status     e0;
        const bool t0 = bound && run_w4a8(base, &e0);
        check(t0 && e0.ok(), "P11d baseline (rows=%u n=%u k=%u hc) taken (%s)", rows, n, k, e0.message.c_str());

        const auto expect_decline = [&](const std::string& what, const nv::Nvfp4DenseMmaArgs& d, const char* env,
                                         const char* val) {
            fill(y, 0xFFu);
            std::memcpy(hcx.as<uint8_t>(), hc0.data(), hc0.size() * 2u);
            fill(S.xq, 0xEEu);
            fill(S.xs, 0xEEu);
            fill(S.raw, 0xEEu);
            fill(S.w8, 0xEEu);
            fill(S.rs, 0xEEu);
            if (env != nullptr) {
                setenv(env, val, 1);
            }
            Status     e    = Status::Err(stator::ErrorCode::InvalidArgument, "sentinel (must be reset)");
            const bool took = run_w4a8(d, &e);
            if (env != nullptr) {
                unsetenv(env);
            }
            const bool untouched = all_bytes(y, 0xFFu) && same_host(hcx.as<uint16_t>(), hc0.data(), hc0.size() * 2u) &&
                                   all_bytes(S.xq, 0xEEu) && all_bytes(S.xs, 0xEEu) && all_bytes(S.raw, 0xEEu) &&
                                   all_bytes(S.w8, 0xEEu) && all_bytes(S.rs, 0xEEu);
            check(!took && e.ok() && untouched && guards_ok(y) && guards_ok(hcx) && w4a8_scratch_guards(S),
                  "P11d decline [%s]: false, err OK (%s), y / hc_x / all scratch untouched=%d", what.c_str(),
                  e.message.c_str(), int(untouched));
        };
        nv::Nvfp4DenseMmaArgs d = base;
        d.rows                  = 31;
        expect_decline("rows=31 < kDenseW4A8MinRows", d, nullptr, nullptr);
        d      = base;
        d.rows = 16;
        expect_decline("rows=16", d, nullptr, nullptr);
        d      = base;
        d.rows = 1;
        expect_decline("rows=1", d, nullptr, nullptr);
        d   = base;
        d.k = 80;
        expect_decline("k=80 (k % 64 != 0)", d, nullptr, nullptr);
        d   = base;
        d.n = 56;
        expect_decline("n=56 (n % 16 != 0)", d, nullptr, nullptr);
        d       = base;
        d.x_fp8 = BufferView{};
        expect_decline("missing x_fp8", d, nullptr, nullptr);
        d       = base;
        d.x_fp8 = S.xq.at(8u, uint64_t(rows) * k);
        expect_decline("x_fp8 not 16-byte aligned", d, nullptr, nullptr);
        d         = base;
        d.x_scale = S.xs.at(0u, uint64_t(rows) * 4u - 4u);
        expect_decline("undersized x_scale", d, nullptr, nullptr);
        d         = base;
        d.raw_f32 = BufferView{};
        expect_decline("missing raw_f32", d, nullptr, nullptr);
        d         = base;
        d.raw_f32 = S.raw.at(4u, uint64_t(rows) * n * 4u);
        expect_decline("raw_f32 not 16-byte aligned", d, nullptr, nullptr);
        d               = base;
        d.w_fp8_scratch = S.w8.at(0u, uint64_t(n) * k - 1u);
        expect_decline("undersized w_fp8_scratch", d, nullptr, nullptr);
        d                     = base;
        d.w_row_scale_scratch = BufferView{};
        expect_decline("missing w_row_scale_scratch", d, nullptr, nullptr);
        d   = base;
        d.w = wd.at(0u, uint64_t(n) * k / 2u - 1u);
        expect_decline("undersized w", d, nullptr, nullptr);
        d         = base;
        d.s_block = BufferView{};
        expect_decline("missing s_block", d, nullptr, nullptr);
        d   = base;
        d.y = y.at(0u, uint64_t(rows) * n * 2u - 2u);
        expect_decline("undersized y", d, nullptr, nullptr);
        d         = base;
        d.out_f32 = true;
        expect_decline("hc_fuse with out_f32", d, nullptr, nullptr);
        const char* off = g_rng.pick(kOff);
        expect_decline(fmt("%s=%s", nv::kDenseW4A8DisableEnv, off), base, nv::kDenseW4A8DisableEnv, off);
        expect_decline(fmt("%s=1", f8::kTcDisableEnv), base, f8::kTcDisableEnv, "1");

        setenv(nv::kDenseW4A8DisableEnv, off, 1);
        const bool dis = !nv::dense_w4a8_enabled();
        setenv(nv::kDenseW4A8DisableEnv, "0", 1);
        const bool en0 = nv::dense_w4a8_enabled();
        unsetenv(nv::kDenseW4A8DisableEnv);
        const bool en1 = nv::dense_w4a8_enabled();
        Status     e1;
        const bool again = run_w4a8(base, &e1) && e1.ok();
        check(dis && en0 && en1 && again,
              "P11d dense_w4a8_enabled() re-reads %s ('%s' -> off=%d, '0' -> on=%d, unset -> on=%d), baseline taken "
              "again after the runtime rollback=%d",
              nv::kDenseW4A8DisableEnv, off, int(dis), int(en0), int(en1), int(again));
    }
}

// =================================================================================================================
// P12: 16-row exact GEMV slices + shared-expert QuantKind dispatch
// =================================================================================================================
// R-row nvfp4_gemv_exact (16-row slices when rows > 8) vs per-row 1-row calls: BITWISE y (and hc_x) per row, + FP64.
void gemv16_case(const std::string& nm, uint32_t rows, uint32_t n, uint32_t k, uint32_t xs, uint32_t ys, bool f32,
                 bool hc, bool strided) {
    std::vector<float> wo(size_t(n) * k);
    const float        amp = 1.0f / std::sqrt(float(k));
    for (auto& v : wo) {
        v = g_rng.unif(-amp, amp);
    }
    const QProj    q       = quantize(wo, 1, n, k);
    Buf            wd      = upload(q.data), wa = upload(q.aux);
    const uint32_t yb      = f32 ? 4u : 2u;
    const uint32_t hc_rs   = strided ? (kHc * n + 8u * g_rng.range(1u, 3u)) : 0u;
    const uint32_t inj_s   = strided ? (kHc + 2u * g_rng.range(1u, 4u)) : 0u;
    const uint32_t eff_hcs = hc_rs == 0u ? kHc * n : hc_rs;
    const uint32_t eff_ijs = inj_s == 0u ? kHc : inj_s;
    const std::vector<uint16_t> xh  = rand_bf16(size_t(rows) * xs, -1.0f, 1.0f);
    const std::vector<uint16_t> hc0 = hc ? rand_bf16(size_t(rows) * eff_hcs, -2.0f, 2.0f) : std::vector<uint16_t>{};
    const std::vector<uint16_t> inj = hc ? rand_bf16(size_t(rows) * eff_ijs, 0.0f, 2.0f) : std::vector<uint16_t>{};
    const uint64_t              ybytes = (uint64_t(rows - 1u) * ys + n) * yb;
    Buf xb = upload(xh), y = make_buf(ybytes), y1 = make_buf(ybytes);
    Buf hcx = hc ? upload(hc0) : Buf{}, hc1 = hc ? upload(hc0) : Buf{}, ijb = hc ? upload(inj) : Buf{};

    nv::Nvfp4GemvArgs g{};
    const Status      bs = NvW::bind_projection(wd.view(), wa.view(), 1, n, k, &g.w, &g.s_block, &g.s_tensor);
    g.x                  = xb.view();
    g.y                  = y.view();
    g.rows               = rows;
    g.n                  = n;
    g.k                  = k;
    g.x_stride           = xs;
    g.y_stride           = ys;
    g.out_f32            = f32;
    if (hc) {
        g.hc_x          = hcx.view();
        g.hc_inj        = ijb.view();
        g.hc_fuse       = true;
        g.hc_count      = kHc;
        g.hc_row_stride = hc_rs;
        g.inj_stride    = inj_s;
    }
    const Status gs = bs.ok() ? run_frame([&](CudaStream& s) { return nv::nvfp4_gemv_exact(s, g); }) : bs;
    if (!check(gs.ok(), "%s: launch (%s)", nm.c_str(), gs.message.c_str())) {
        return;
    }
    bool ok1 = true;
    for (uint32_t r = 0; r < rows; ++r) {
        nv::Nvfp4GemvArgs g1 = g;
        g1.x                 = xb.at(uint64_t(r) * xs * 2u, uint64_t(k) * 2u);
        g1.y                 = y1.at(uint64_t(r) * ys * yb, uint64_t(n) * yb);
        g1.rows              = 1u;
        g1.x_stride          = 0u;
        g1.y_stride          = 0u;
        if (hc) {
            g1.hc_x          = hc1.at(uint64_t(r) * eff_hcs * 2u, uint64_t(kHc) * n * 2u);
            g1.hc_inj        = ijb.at(uint64_t(r) * eff_ijs * 2u, uint64_t(kHc) * 2u);
            g1.hc_row_stride = 0u;
            g1.inj_stride    = 0u;
        }
        ok1 = ok1 && run_frame([&](CudaStream& s) { return nv::nvfp4_gemv_exact(s, g1); }).ok();
    }
    bool y_eq = true, hc_eq = true;
    for (uint32_t r = 0; r < rows; ++r) {
        y_eq = y_eq && same_host(y1.as<uint8_t>() + uint64_t(r) * ys * yb, y.as<uint8_t>() + uint64_t(r) * ys * yb,
                                 size_t(n) * yb);
        if (hc) {
            hc_eq = hc_eq && same_host(hc1.as<uint16_t>() + size_t(r) * eff_hcs, hcx.as<uint16_t>() + size_t(r) * eff_hcs,
                                       size_t(kHc) * n * 2u);
        }
    }
    check(ok1 && y_eq && hc_eq && guards_ok(y) && guards_ok(y1) && (!hc || (guards_ok(hcx) && guards_ok(hc1))),
          "%s: R-row (16-row slices) vs 1-row BITWISE (y=%d hc_x=%d), canaries intact", nm.c_str(), int(y_eq),
          int(hc_eq));
    std::vector<double> ref(size_t(rows) * n, 0.0), wrow(k);
    for (uint32_t j = 0; j < n; ++j) {
        for (uint32_t kk = 0; kk < k; ++kk) {
            wrow[kk] = q.w64(0, j, kk);
        }
        for (uint32_t r = 0; r < rows; ++r) {
            double acc = 0.0;
            for (uint32_t kk = 0; kk < k; ++kk) {
                acc += wrow[kk] * double(bf2f(xh[size_t(r) * xs + kk]));
            }
            ref[size_t(r) * n + j] = acc;
        }
    }
    tol(nm + " vs FP64 dequant oracle",
        measure(ref.size(),
                [&](size_t i) {
                    const uint64_t yi = uint64_t(i / n) * ys + i % n;
                    return f32 ? double(y.as<float>()[yi]) : double(bf2f(y.as<uint16_t>()[yi]));
                },
                [&](size_t i) { return ref[i]; }),
        2e-2, -1.0);
}

const char* qk_name(QuantKind q) {
    switch (q) {
        case QuantKind::None: return "BF16";
        case QuantKind::FP8_PerRow: return "FP8_PerRow";
        case QuantKind::NVFP4_G16: return "NVFP4_G16";
        default: return "?";
    }
}

// One shared-expert projection [n, k] in the requested QuantKind (+ its FP64 dequantized weights for the oracle).
struct ShQ {
    QuantKind           q = QuantKind::None;
    std::vector<double> w64; // [n, k]
    Buf                 wb, a1b;
    BufferView          w, aux1, aux2;
};

ShQ make_shq(QuantKind q, uint32_t n, uint32_t k, float amp) {
    ShQ s;
    s.q = q;
    s.w64.assign(size_t(n) * k, 0.0);
    std::vector<float> wf(size_t(n) * k);
    for (auto& v : wf) {
        v = g_rng.unif(-amp, amp);
    }
    if (q == QuantKind::FP8_PerRow) {
        std::vector<uint8_t> c(wf.size());
        std::vector<float>   rs(n);
        for (uint32_t j = 0; j < n; ++j) {
            float amax = 0.0f;
            for (uint32_t kk = 0; kk < k; ++kk) {
                amax = std::max(amax, std::fabs(wf[size_t(j) * k + kk]));
            }
            rs[j] = amax > 0.0f ? amax / 448.0f : 1.0f;
            for (uint32_t kk = 0; kk < k; ++kk) {
                const size_t i = size_t(j) * k + kk;
                c[i]           = e4m3_rne_sat(wf[i] / rs[j]);
                s.w64[i]       = double(rs[j]) * double(e4m3_f(c[i]));
            }
        }
        s.wb   = upload(c);
        s.a1b  = upload(rs);
        s.w    = s.wb.view();
        s.aux1 = s.a1b.view();
    } else if (q == QuantKind::NVFP4_G16) {
        const QProj qp = quantize(wf, 1, n, k);
        s.wb           = upload(qp.data);
        s.a1b          = upload(qp.aux);
        const Status st = NvW::bind_projection(s.wb.view(), s.a1b.view(), 1, n, k, &s.w, &s.aux1, &s.aux2);
        if (!st.ok()) {
            check(false, "make_shq NVFP4 bind_projection(n=%u k=%u): %s", n, k, st.message.c_str());
        }
        for (uint32_t j = 0; j < n; ++j) {
            for (uint32_t kk = 0; kk < k; ++kk) {
                s.w64[size_t(j) * k + kk] = qp.w64(0, j, kk);
            }
        }
    } else {
        std::vector<uint16_t> b(wf.size());
        for (size_t i = 0; i < wf.size(); ++i) {
            b[i]     = f2bf(wf[i]);
            s.w64[i] = double(bf2f(b[i]));
        }
        s.wb = upload(b);
        s.w  = s.wb.view();
    }
    return s;
}

// y[r, j] = sum_k w64[j, k] * x[r, k] (FP64).
std::vector<double> gemm64(const std::vector<double>& w64, const std::vector<double>& x, uint32_t rows, uint32_t n,
                           uint32_t k) {
    std::vector<double> y(size_t(rows) * n, 0.0);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t j = 0; j < n; ++j) {
            double acc = 0.0;
            for (uint32_t kk = 0; kk < k; ++kk) {
                acc += w64[size_t(j) * k + kk] * x[size_t(r) * k + kk];
            }
            y[size_t(r) * n + j] = acc;
        }
    }
    return y;
}

std::vector<double> bf16_to_f64(const uint16_t* p, size_t n) {
    std::vector<double> v(n);
    for (size_t i = 0; i < n; ++i) {
        v[i] = double(bf2f(p[i]));
    }
    return v;
}

// A stage that the MMA path serves with FP8 tensor cores (activation and/or weight requantization).
bool stage_tc(QuantKind q, uint32_t rows) {
    return (q == QuantKind::FP8_PerRow && rows >= f8::kMmaMinRows) ||
           (q == QuantKind::NVFP4_G16 && rows >= nv::kDenseW4A8MinRows);
}

void moe_shared_case(const std::string& nm, uint32_t R, QuantKind qg, QuantKind qu, QuantKind qd, bool hc) {
    const uint32_t E = 16, topk = g_rng.range(1u, 4u);
    const uint32_t D = g_rng.pick(kDI), I = g_rng.pick(kDI), Is = g_rng.pick(kIs);
    const QMoe     m  = make_qmoe(E, topk, D, I, Is, Router::Normal);
    const ShQ      sg = make_shq(qg, Is, D, 2.0f / std::sqrt(float(D)));
    const ShQ      su = make_shq(qu, Is, D, 2.0f / std::sqrt(float(D)));
    const ShQ      sd = make_shq(qd, D, Is, 2.0f / std::sqrt(float(Is)));
    Act            act = make_act(R, D);
    const std::string base = fmt("%s rows=%u E=%u k=%u D=%u I=%u Is=%u gate=%s up=%s down=%s hc=%d", nm.c_str(), R, E,
                                 topk, D, I, Is, qk_name(qg), qk_name(qu), qk_name(qd), int(hc));

    // Pure FP64 shared expert (independent of the device).
    const std::vector<double> xd   = bf16_to_f64(act.x.data(), act.x.size());
    const std::vector<double> gref = gemm64(sg.w64, xd, R, Is, D), uref = gemm64(su.w64, xd, R, Is, D);
    std::vector<double>       h64(size_t(R) * Is);
    for (size_t i = 0; i < h64.size(); ++i) {
        h64[i] = gref[i] / (1.0 + std::exp(-gref[i])) * uref[i];
    }
    const std::vector<double> shref = gemm64(sd.w64, h64, R, D, Is);
    const uint32_t            mx    = std::max(D, Is);

    const uint32_t n_paths = R > QW4_MAX_ROWS ? 2u : 1u; // 0: exact (chunked when R > 8), 1: nvfp4_moe_mma
    for (uint32_t path = 0; path < n_paths; ++path) {
        const bool        mma = path == 1u;
        const std::string pn  = base + (mma ? " [mma]" : (R > QW4_MAX_ROWS ? " [exact_chunked]" : " [exact]"));
        Scr               S   = make_scr(m, R);
        Buf               out = make_buf(uint64_t(R) * D * 2u), hcx = upload(act.hc0);
        Buf xq = make_buf(uint64_t(R) * mx + 64u), xsc = make_buf(uint64_t(R) * 4u + 64u);
        Buf raw = make_buf(uint64_t(R) * mx * 4u), w8 = make_buf(uint64_t(Is) * D), wrs = make_buf(uint64_t(mx) * 4u);
        fill(xsc, 0xEEu);
        fill(w8, 0xEEu);
        fill(wrs, 0xEEu);
        nv::Nvfp4MoeLayerArgs a = layer_args(m, S, act.xb.view(), out.view(), hcx.view(), act.injb.view(), R, hc, false);
        a.w_sh_gate      = sg.w;
        a.w_sh_up        = su.w;
        a.w_sh_down      = sd.w;
        a.sh_gate_quant  = qg;
        a.sh_up_quant    = qu;
        a.sh_down_quant  = qd;
        a.sh_gate_aux1   = sg.aux1;
        a.sh_gate_aux2   = sg.aux2;
        a.sh_up_aux1     = su.aux1;
        a.sh_up_aux2     = su.aux2;
        a.sh_down_aux1   = sd.aux1;
        a.sh_down_aux2   = sd.aux2;
        a.sh_x_fp8       = xq.view();
        a.sh_x_scale     = xsc.view();
        a.sh_raw_f32     = raw.view();
        a.sh_w_fp8       = w8.view();
        a.sh_w_row_scale = wrs.view();
        if (mma) {
            Buf        ws = make_buf(nv::nvfp4_group_ws_bytes(R, topk, E));
            Status     e;
            const bool took = run_mma(a, ws, &e);
            if (!check(took && e.ok() && guards_ok(ws), "%s: taken (%s)", pn.c_str(), e.message.c_str())) {
                continue;
            }
        } else {
            const Status st = run_exact(a, R > QW4_MAX_ROWS);
            if (!check(st.ok(), "%s: launch (%s)", pn.c_str(), st.message.c_str())) {
                continue;
            }
        }
        const bool tg = mma && stage_tc(qg, R), tu = mma && stage_tc(qu, R), td = mma && stage_tc(qd, R);
        const auto stage_tol = [&](const std::string& what, const uint16_t* dev, const std::vector<double>& ref,
                                   QuantKind q, bool tc) {
            const double lim_rel = !tc ? 5e-3 : (q == QuantKind::NVFP4_G16 ? 7e-2 : 5e-2);
            const double lim_abs = !tc ? 2e-2 : 0.35 * max_abs_vec(ref) + 1e-6;
            tol(pn + " " + what + (tc ? " (FP8 tensor cores)" : " (exact / BF16)"),
                measure(ref.size(), [&](size_t i) { return double(bf2f(dev[i])); }, [&](size_t i) { return ref[i]; }),
                lim_abs, lim_rel);
        };
        // Per-stage oracles: gate / up from x, down from the device's own sh_h.
        stage_tol("shared gate stage", S.shg.as<uint16_t>(), gref, qg, tg);
        stage_tol("shared up stage", S.shu.as<uint16_t>(), uref, qu, tu);
        const std::vector<double> hdev  = bf16_to_f64(S.shh.as<uint16_t>(), size_t(R) * Is);
        const std::vector<double> dref  = gemm64(sd.w64, hdev, R, D, Is);
        stage_tol("shared down stage", S.sho.as<uint16_t>(), dref, qd, td);

        // Routed experts in FP64 from the device routing (ids / weights / scalar gate).
        const int32_t*      ids  = S.ids.as<int32_t>();
        const uint16_t*     wts  = S.weights.as<uint16_t>();
        const uint16_t*     gate = S.shgate.as<uint16_t>();
        const uint16_t*     sho  = S.sho.as<uint16_t>();
        std::vector<double> routed(size_t(R) * D, 0.0), hh(I);
        for (uint32_t r = 0; r < R; ++r) {
            for (uint32_t s = 0; s < topk; ++s) {
                const int32_t e = ids[r * topk + s];
                if (e < 0 || uint32_t(e) >= E) {
                    continue;
                }
                const uint32_t eu = uint32_t(e);
                for (uint32_t j = 0; j < I; ++j) {
                    double gv = 0.0, uv = 0.0;
                    for (uint32_t kk = 0; kk < D; ++kk) {
                        gv += m.g.w64(eu, j, kk) * xd[size_t(r) * D + kk];
                        uv += m.u.w64(eu, j, kk) * xd[size_t(r) * D + kk];
                    }
                    hh[j] = gv / (1.0 + std::exp(-gv)) * uv;
                }
                const double wk = double(bf2f(wts[r * topk + s]));
                for (uint32_t j = 0; j < D; ++j) {
                    double yv = 0.0;
                    for (uint32_t ii = 0; ii < I; ++ii) {
                        yv += m.d.w64(eu, j, ii) * hh[ii];
                    }
                    routed[size_t(r) * D + j] += yv * wk;
                }
            }
        }
        std::vector<double> comb(size_t(R) * D), full(size_t(R) * D);
        for (uint32_t r = 0; r < R; ++r) {
            const double sig = 1.0 / (1.0 + std::exp(-double(bf2f(gate[r]))));
            for (uint32_t j = 0; j < D; ++j) {
                const size_t i = size_t(r) * D + j;
                comb[i]        = routed[i] + sig * double(bf2f(sho[i]));
                full[i]        = routed[i] + sig * shref[i];
            }
        }
        const uint16_t* go = out.as<uint16_t>();
        tol(pn + " out vs FP64 routed + device shared (combine)",
            measure(comb.size(), [&](size_t i) { return double(bf2f(go[i])); }, [&](size_t i) { return comb[i]; }),
            2e-2, -1.0);
        const bool any_tc = tg || tu || td;
        tol(pn + " out vs end-to-end FP64 MoE + shared expert",
            measure(full.size(), [&](size_t i) { return double(bf2f(go[i])); }, [&](size_t i) { return full[i]; }),
            any_tc ? 0.35 * max_abs_vec(full) + 1e-6 : 3e-2, any_tc ? 0.12 : 1.5e-2);

        // Tensor-core evidence: W4A8 writes sh_w_row_scale, every FP8 GEMM writes sh_x_scale; the exact path and
        // declined W4A8 calls (rows < 32) write neither.
        const bool any_w4a8 = mma && ((qg == QuantKind::NVFP4_G16 && R >= nv::kDenseW4A8MinRows) ||
                                      (qu == QuantKind::NVFP4_G16 && R >= nv::kDenseW4A8MinRows) ||
                                      (qd == QuantKind::NVFP4_G16 && R >= nv::kDenseW4A8MinRows));
        const bool wrs_w = !all_bytes(wrs, 0xEEu), w8_w = !all_bytes(w8, 0xEEu), xsc_w = !all_bytes(xsc, 0xEEu);
        const bool hcw   = hc ? hc_write_matches(act.hc0, out, act.injb, hcx, R, D)
                              : same_host(hcx.as<uint16_t>(), act.hc0.data(), act.hc0.size() * 2u);
        check(wrs_w == any_w4a8 && w8_w == any_w4a8 && xsc_w == any_tc && hcw && guards_ok(out) && guards_ok(hcx) &&
                  scr_guards_ok(S) && guards_ok(xq) && guards_ok(xsc) && guards_ok(raw) && guards_ok(w8) &&
                  guards_ok(wrs),
              "%s: W4A8 scratch written=%d (expected %d), FP8 activation scratch written=%d (expected %d), HcWrite "
              "%s=%d, canaries intact",
              pn.c_str(), int(wrs_w && w8_w), int(any_w4a8), int(xsc_w), int(any_tc),
              hc ? "BITWISE == qw4_hc_write(out)" : "untouched", int(hcw));
    }
}

// Capture `enc` into a CUDA Graph on the test stream (cudaStreamCaptureModeThreadLocal, like CudaStream::
// capture_and_launch), instantiate, launch, synchronize, destroy. True iff every step and `enc` succeeded and no CUDA
// error is pending; `est` = enc's Status, `cerr` = first CUDA error (or the pending one).
template <typename F> bool graph_run(F&& enc, Status* est, cudaError_t* cerr) {
    CudaStream&        s     = *g_gpu->stream;
    const cudaStream_t raw   = static_cast<cudaStream_t>(s.raw_stream());
    cudaGraph_t        graph = nullptr;
    cudaGraphExec_t    exec  = nullptr;
    cudaError_t        ce    = cudaStreamBeginCapture(raw, cudaStreamCaptureModeThreadLocal);
    if (ce == cudaSuccess) {
        *est = enc(s);
        ce   = cudaStreamEndCapture(raw, &graph); // always end the capture
    }
    if (ce == cudaSuccess && est->ok() && graph != nullptr) {
        ce = cudaGraphInstantiate(&exec, graph, 0ULL); // CUDA >= 12: (exec, graph, flags)
    }
    if (ce == cudaSuccess && exec != nullptr) {
        ce = cudaGraphLaunch(exec, raw);
    }
    if (ce == cudaSuccess) {
        ce = cudaStreamSynchronize(raw);
    }
    if (exec != nullptr) {
        (void)cudaGraphExecDestroy(exec);
    }
    if (graph != nullptr) {
        (void)cudaGraphDestroy(graph);
    }
    const cudaError_t le = cudaGetLastError();
    *cerr                = ce != cudaSuccess ? ce : le;
    return ce == cudaSuccess && le == cudaSuccess && est->ok() && exec != nullptr;
}

// F1 regression: a 16-row nvfp4_gemv_exact captured into a CUDA Graph while the per-device SMEM cap is COLD (never
// armed) must not issue cudaFuncSetAttribute inside the capture (cudaErrorStreamCaptureUnsupported), must take the
// bit-identical __ldg path, and must leave the cap un-armed; a later uncaptured call arms it; a WARM capture (armed
// cap, opt-in SMEM path) is also BITWISE == 1-row calls.
void prop_gemv16_graph_capture() {
    const uint32_t              rows = 16, n = 64, k = 2048;
    std::vector<float>          wo(size_t(n) * k);
    const float                 amp = 1.0f / std::sqrt(float(k));
    for (auto& v : wo) {
        v = g_rng.unif(-amp, amp);
    }
    const QProj                 q  = quantize(wo, 1, n, k);
    Buf                         wd = upload(q.data), wa = upload(q.aux);
    const std::vector<uint16_t> xh = rand_bf16(size_t(rows) * k, -1.0f, 1.0f);
    Buf                         xb = upload(xh);
    Buf yc = make_buf(uint64_t(rows) * n * 2u), yu = make_buf(uint64_t(rows) * n * 2u),
        yw = make_buf(uint64_t(rows) * n * 2u), y1 = make_buf(uint64_t(rows) * n * 2u);
    nv::Nvfp4GemvArgs g{};
    const bool        bound = NvW::bind_projection(wd.view(), wa.view(), 1, n, k, &g.w, &g.s_block, &g.s_tensor).ok();
    g.x                     = xb.view();
    g.rows                  = rows;
    g.n                     = n;
    g.k                     = k;
    const auto gemv_into    = [&](const Buf& y) {
        nv::Nvfp4GemvArgs a = g;
        a.y                 = y.view();
        return [a](CudaStream& s) { return nv::nvfp4_gemv_exact(s, a); };
    };

    // (1) Cold capture.
    nv::detail::reset_gemv16_smem_cache_for_test();
    Status      cs;
    cudaError_t cce   = cudaSuccess;
    const bool  cold  = bound && graph_run(gemv_into(yc), &cs, &cce);
    uint32_t    cap   = 0u;
    const bool  armed_after_capture = nv::detail::gemv16_smem_cap_cached(&cap);

    // (2) Uncaptured 16-row call arms the cap.
    const Status us    = run_frame(gemv_into(yu));
    const bool   armed = nv::detail::gemv16_smem_cap_cached(&cap);

    // (3) Warm capture.
    Status      ws;
    cudaError_t wce  = cudaSuccess;
    const bool  warm = graph_run(gemv_into(yw), &ws, &wce);

    // 1-row references (uncaptured).
    bool ok1 = true;
    for (uint32_t r = 0; r < rows; ++r) {
        nv::Nvfp4GemvArgs g1 = g;
        g1.x                 = xb.at(uint64_t(r) * k * 2u, uint64_t(k) * 2u);
        g1.y                 = y1.at(uint64_t(r) * n * 2u, uint64_t(n) * 2u);
        g1.rows              = 1u;
        ok1                  = ok1 && run_frame([&](CudaStream& s) { return nv::nvfp4_gemv_exact(s, g1); }).ok();
    }
    const uint64_t yb = uint64_t(rows) * n * 2u;
    const bool     ec = same(yc, y1, yb), eu = same(yu, y1, yb), ew = same(yw, y1, yb);
    check(cold && !armed_after_capture && ec && guards_ok(yc),
          "P12 F1 cold-cap CUDA Graph capture rows=16 k=2048: capture/instantiate/launch OK (%s / %s), cap NOT armed "
          "inside the capture=%d, BITWISE == 1-row=%d",
          cudaGetErrorName(cce), cs.message.c_str(), int(!armed_after_capture), int(ec));
    check(us.ok() && armed && eu && ok1 && guards_ok(yu) && guards_ok(y1),
          "P12 F1 uncaptured rows=16 k=2048 arms the 16-row SMEM cap (armed=%d, cap=%u B), BITWISE == 1-row=%d (%s)",
          int(armed), cap, int(eu), us.message.c_str());
    check(warm && ew && guards_ok(yw),
          "P12 F1 warm-cap CUDA Graph capture rows=16 k=2048 (cap=%u B): capture/instantiate/launch OK (%s / %s), "
          "BITWISE == 1-row=%d",
          cap, cudaGetErrorName(wce), ws.message.c_str(), int(ew));
}

void prop_gemv16_and_shared_moe(uint32_t trials) {
    section("P12 16-row exact GEMV slices (BITWISE vs R=1) + shared-expert QuantKind dispatch (exact / mma)");
    begin_property(12);
    // (0) F1: cold / warm CUDA Graph capture of a 16-row slice (resets the per-device cap cache first, since P1..P11
    //     already armed it through uncaptured launches).
    prop_gemv16_graph_capture();
    // (a) 16-row GEMV slices: explicit SMEM-boundary cases + randomized rows 9..33. K % 256 != 0 (64, 192, 320,
    //     1984 = 63488 B opt-in SMEM, 2112 = 67584 B -> __ldg) exercises the 64-col scalar dot path of
    //     qw4_nvfp4_gemv<16>; K % 256 == 0 the vectorized one.
    struct G16 {
        uint32_t rows, k;
    };
    static const G16      kCases[] = {{12, 2048}, {13, 2048}, {16, 1024}, {16, 2048}, {16, 4096}, {16, 8192},
                                      {9, 512},   {17, 512},  {24, 2048}, {25, 4096}, {31, 8192}, {33, 2048},
                                      {16, 64},   {13, 192},  {16, 320},  {16, 1984}, {13, 1984}, {16, 2112}};
    static const uint32_t kNs[]    = {7u, 64u, 136u};
    static const uint32_t kKs[]    = {64u, 192u, 256u, 320u, 512u, 1024u, 1984u, 2048u, 2112u, 4096u, 8192u};
    const uint32_t        n_cases  = uint32_t(sizeof(kCases) / sizeof(kCases[0]));
    for (uint32_t t = 0; t < n_cases + trials; ++t) {
        const bool     fixed = t < n_cases;
        const uint32_t rows  = fixed ? kCases[t].rows : g_rng.range(9u, 33u);
        const uint32_t k     = fixed ? kCases[t].k : g_rng.pick(kKs);
        const uint32_t n     = g_rng.pick(kNs);
        // 16B-aligned (x_stride % 8 == 0) and 4B-aligned (x_stride % 8 != 0) activation rows.
        const uint32_t xs  = (g_rng.below(2u) == 0u) ? k + 8u * g_rng.below(3u) : k + 2u * g_rng.range(1u, 3u);
        const uint32_t ys  = n + g_rng.below(5u);
        const bool     f32 = fixed ? (t % 4u) == 3u : g_rng.below(3u) == 0u;
        const bool     hc  = !f32 && (fixed ? (t % 2u) == 0u : g_rng.below(2u) == 0u);
        const bool     str = hc && (fixed ? (t % 4u) == 0u : g_rng.below(2u) == 0u);
        gemv16_case(fmt("P12a[%u] rows=%u n=%u k=%u xs=%u ys=%u %s hc=%d strided=%d", t, rows, n, k, xs, ys,
                        f32 ? "F32" : "BF16", int(hc), int(str)),
                    rows, n, k, xs, ys, f32, hc, str);
    }

    // (b) Shared-expert QuantKind dispatch: every mix x rows {1, 16, 48} (+ random rows), exact and MMA paths.
    struct Mix {
        QuantKind g, u, d;
    };
    constexpr QuantKind  BF = QuantKind::None, F8 = QuantKind::FP8_PerRow, N4 = QuantKind::NVFP4_G16;
    static const Mix     kMix[]  = {{N4, N4, N4}, {F8, F8, F8}, {N4, F8, BF}, {BF, N4, F8}, {F8, BF, N4}, {BF, F8, F8}};
    static const uint32_t kRows[] = {1u, 16u, 48u};
    const uint32_t        n_mix   = uint32_t(sizeof(kMix) / sizeof(kMix[0]));
    for (uint32_t t = 0; t < 3u * n_mix + trials; ++t) {
        const Mix      mx   = kMix[t % n_mix];
        const uint32_t rows = t < 3u * n_mix ? kRows[t / n_mix] : g_rng.range(8u, 64u);
        moe_shared_case(fmt("P12b[%u]", t), rows, mx.g, mx.u, mx.d, g_rng.below(3u) == 0u);
    }

    // (c) Unsupported shared-expert QuantKind => InvalidArgument (exact) / false + error (mma); nothing written.
    {
        const uint32_t R = 16;
        const QMoe     m = make_qmoe(8, 2, 128, 128, 64, Router::Normal);
        Act            act = make_act(R, m.D);
        Scr            S   = make_scr(m, R);
        Buf            out = make_buf(uint64_t(R) * m.D * 2u), hcx = upload(act.hc0);
        Buf            ws  = make_buf(nv::nvfp4_group_ws_bytes(R, m.topk, m.E));
        fill(out, 0xFFu);
        nv::Nvfp4MoeLayerArgs a = layer_args(m, S, act.xb.view(), out.view(), hcx.view(), act.injb.view(), R, true,
                                             false);
        a.sh_up_quant           = QuantKind::MXFP8_G32;
        const Status es         = run_exact(a, true);
        Status       em;
        const bool   took = run_mma(a, ws, &em);
        check(!es.ok() && es.code == stator::ErrorCode::InvalidArgument && !took && !em.ok() &&
                  em.code == stator::ErrorCode::InvalidArgument && all_bytes(out, 0xFFu) &&
                  same_host(hcx.as<uint16_t>(), act.hc0.data(), act.hc0.size() * 2u) && guards_ok(out),
              "P12c sh_up_quant=MXFP8_G32: exact -> InvalidArgument (%s), mma -> false + InvalidArgument (%s), out / "
              "hc_x untouched",
              es.message.c_str(), em.message.c_str());
    }

    // (d) G0 rows-exact with quantized shared experts: an 8-row nvfp4_moe_exact == eight 1-row calls (BITWISE out,
    //     hc_x, logits) for gate = NVFP4_G16, up = FP8_PerRow, down = NVFP4_G16.
    {
        const uint32_t R  = QW4_MAX_ROWS;
        const QMoe     m  = make_qmoe(16, 2, 128, 128, 64, Router::Normal);
        const ShQ      sg = make_shq(N4, m.Is, m.D, 2.0f / std::sqrt(float(m.D)));
        const ShQ      su = make_shq(F8, m.Is, m.D, 2.0f / std::sqrt(float(m.D)));
        const ShQ      sd = make_shq(N4, m.D, m.Is, 2.0f / std::sqrt(float(m.Is)));
        const auto     bind_sh = [&](nv::Nvfp4MoeLayerArgs& a) {
            a.w_sh_gate     = sg.w;
            a.w_sh_up       = su.w;
            a.w_sh_down     = sd.w;
            a.sh_gate_quant = sg.q;
            a.sh_up_quant   = su.q;
            a.sh_down_quant = sd.q;
            a.sh_gate_aux1  = sg.aux1;
            a.sh_gate_aux2  = sg.aux2;
            a.sh_up_aux1    = su.aux1;
            a.sh_up_aux2    = su.aux2;
            a.sh_down_aux1  = sd.aux1;
            a.sh_down_aux2  = sd.aux2;
        };
        Act act = make_act(R, m.D);
        Scr S = make_scr(m, R), S1 = make_scr(m, 1);
        Buf out = make_buf(uint64_t(R) * m.D * 2u), out1 = make_buf(uint64_t(R) * m.D * 2u);
        Buf hcx = upload(act.hc0), hc1 = upload(act.hc0);
        nv::Nvfp4MoeLayerArgs a = layer_args(m, S, act.xb.view(), out.view(), hcx.view(), act.injb.view(), R, true,
                                             false);
        bind_sh(a);
        const Status st  = run_exact(a, false);
        bool         ok1 = true, lg = true;
        for (uint32_t r = 0; r < R; ++r) {
            nv::Nvfp4MoeLayerArgs a1 = layer_args(m, S1, act.xb.at(uint64_t(r) * m.D * 2u, uint64_t(m.D) * 2u),
                                                  out1.at(uint64_t(r) * m.D * 2u, uint64_t(m.D) * 2u),
                                                  hc1.at(uint64_t(r) * kHc * m.D * 2u, uint64_t(kHc) * m.D * 2u),
                                                  act.injb.at(uint64_t(r) * kHc * 2u, uint64_t(kHc) * 2u), 1, true,
                                                  false);
            bind_sh(a1);
            ok1 = ok1 && run_exact(a1, false).ok();
            lg  = lg && same_host(S1.logits.as<uint8_t>(), S.logits.as<uint8_t>() + size_t(r) * m.E * 2u,
                                  size_t(m.E) * 2u);
        }
        const bool o = same(out1, out, uint64_t(R) * m.D * 2u), h = same(hc1, hcx, uint64_t(R) * kHc * m.D * 2u);
        check(st.ok() && ok1 && o && h && lg && guards_ok(out) && guards_ok(out1) && guards_ok(hcx) && guards_ok(hc1) &&
                  scr_guards_ok(S) && scr_guards_ok(S1),
              "P12d G0 rows-exact, shared gate=NVFP4_G16 up=FP8_PerRow down=NVFP4_G16: R=8 vs 1-row BITWISE (out=%d "
              "hc_x=%d logits=%d) (%s)",
              int(o), int(h), int(lg), st.message.c_str());
    }
}

// =================================================================================================================
// P13: v0.9.0 vec16 exact GEMV / MoE + fusion
// =================================================================================================================
constexpr uint32_t kP13Rows = 16; // R = 1..16 (kNvfp4GemvMaxRows)

// One NVFP4_G16 [n, k] matrix (random codes, s_tensor ~ 0.17 / sqrt(k)) with its packed weights placed `w_off` bytes
// and its aux (block scales | pad | s_tensor) `sb_off` bytes into their buffers (misalignment => legacy fallback).
// s_tensor is bound only when 4-byte aligned (else passed as the scalar tensor_scale: same value).
struct NvMat {
    QProj      q;
    Buf        wb, ab;
    BufferView w, sb, st;
    float      ts = 1.0f;
};

NvMat make_nvmat(uint32_t n, uint32_t k, uint32_t w_off, uint32_t sb_off) {
    NvMat m;
    m.q = random_qproj(1, n, k, 0.17f / std::sqrt(float(k)));
    std::vector<uint8_t> wv(size_t(w_off) + m.q.data.size(), 0u), av(size_t(sb_off) + m.q.aux.size(), 0u);
    std::memcpy(wv.data() + w_off, m.q.data.data(), m.q.data.size());
    std::memcpy(av.data() + sb_off, m.q.aux.data(), m.q.aux.size());
    m.wb               = upload(wv);
    m.ab               = upload(av);
    m.w                = m.wb.at(w_off, m.q.data.size());
    m.sb               = m.ab.at(sb_off, NvW::block_scale_bytes(1, n, k));
    const uint64_t sto = uint64_t(sb_off) + NvW::tensor_scale_offset(1, n, k);
    if ((sto % 4u) == 0u) {
        m.st = m.ab.at(sto, 4u);
    }
    m.ts = m.q.st(0);
    return m;
}

// kP13Rows activation rows (BF16 U(-1, 1)) with row stride xs, the first row `off` bytes into the buffer.
struct XAct {
    std::vector<uint16_t> h; // [kP13Rows, xs]
    Buf                   b;
    uint32_t              xs = 0, k = 0, off = 0;
    BufferView            rows(uint32_t r0, uint32_t rr) const {
        return b.at(off + uint64_t(r0) * xs * 2u, (uint64_t(rr - 1u) * xs + k) * 2u);
    }
    float at(uint32_t r, uint32_t kk) const { return bf2f(h[size_t(r) * xs + kk]); }
};

XAct make_xact(uint32_t k, uint32_t xs, uint32_t off) {
    XAct x;
    x.xs  = xs;
    x.k   = k;
    x.off = off;
    x.h   = rand_bf16(size_t(kP13Rows) * xs, -1.0f, 1.0f);
    std::vector<uint16_t> buf(size_t(off / 2u) + x.h.size(), 0u);
    std::copy(x.h.begin(), x.h.end(), buf.begin() + std::ptrdiff_t(off / 2u));
    x.b = upload(buf);
    return x;
}

nv::Nvfp4GemvArgs p13_gemv(const NvMat& m, const BufferView& x, const BufferView& y, uint32_t rows, uint32_t n,
                           uint32_t k, uint32_t xs) {
    nv::Nvfp4GemvArgs a{};
    a.x            = x;
    a.w            = m.w;
    a.s_block      = m.sb;
    a.s_tensor     = m.st;
    a.y            = y;
    a.rows         = rows;
    a.n            = n;
    a.k            = k;
    a.x_stride     = xs;
    a.tensor_scale = m.ts;
    return a;
}

Status p13_run_gemv(const nv::Nvfp4GemvArgs& a) {
    return run_frame([&](CudaStream& s) { return nv::nvfp4_gemv_exact(s, a); });
}

// FP64 oracle max_abs of BF16 rows `rows_chk` of y (row stride n) vs w64 . x.
Err p13_oracle(const NvMat& m, const XAct& x, const uint16_t* y, uint32_t n, uint32_t k,
               const std::vector<uint32_t>& rows_chk) {
    std::vector<double> ref(rows_chk.size() * n, 0.0), got(rows_chk.size() * n, 0.0);
    for (size_t i = 0; i < rows_chk.size(); ++i) {
        const uint32_t r = rows_chk[i];
        for (uint32_t j = 0; j < n; ++j) {
            double acc = 0.0;
            for (uint32_t kk = 0; kk < k; ++kk) {
                acc += m.q.w64(0, j, kk) * double(x.at(r, kk));
            }
            ref[i * n + j] = acc;
            got[i * n + j] = double(bf2f(y[size_t(r) * n + j]));
        }
    }
    return measure(ref.size(), [&](size_t i) { return got[i]; }, [&](size_t i) { return ref[i]; });
}

// R = 1..16 nvfp4_gemv_exact on the first R rows == kP13Rows 1-row calls, BITWISE. Writes the 1-row outputs to `ref`.
bool p13_gemv_g0(const std::string& nm, const NvMat& m, uint32_t n, uint32_t k, const XAct& x, bool oracle,
                 std::vector<uint16_t>* ref) {
    Buf  y1  = make_buf(uint64_t(kP13Rows) * n * 2u);
    bool ok1 = true;
    for (uint32_t r = 0; r < kP13Rows; ++r) {
        ok1 = ok1 && p13_run_gemv(p13_gemv(m, x.rows(r, 1u), y1.at(uint64_t(r) * n * 2u, uint64_t(n) * 2u), 1u, n,
                                           k, 0u))
                         .ok();
    }
    bool     g0 = true;
    uint32_t bad = 0;
    for (uint32_t R = 1; R <= kP13Rows; ++R) {
        Buf          y  = make_buf(uint64_t(R) * n * 2u);
        const Status st = p13_run_gemv(p13_gemv(m, x.rows(0u, R), y.view(), R, n, k, x.xs));
        if (!st.ok() || !same(y, y1, uint64_t(R) * n * 2u) || !guards_ok(y)) {
            g0  = false;
            bad = bad == 0u ? R : bad;
        }
    }
    const bool ok = check(ok1 && g0 && guards_ok(y1), "%s: R=1..16 BITWISE == 1-row calls (first failing R=%u)",
                          nm.c_str(), bad);
    if (oracle) {
        tol(nm + " vs FP64 dequant oracle (rows 0, 7, 15)",
            p13_oracle(m, x, y1.as<uint16_t>(), n, k, {0u, 7u, kP13Rows - 1u}), 2e-2, -1.0);
    }
    if (ref != nullptr) {
        ref->assign(y1.as<uint16_t>(), y1.as<uint16_t>() + size_t(kP13Rows) * n);
    }
    return ok;
}

// Sets / clears the vec16 rollback flag (the caller restores the original value in main()).
void p13_rollback(bool on) {
    if (on) {
        setenv(nv::kVec16DisableEnv, "1", 1);
    } else {
        unsetenv(nv::kVec16DisableEnv);
    }
}

// (a) every vec16 geometry: Qwen4 dims (sub-warp K = 256 / 512, small-N multi-warp 2 / 8 warps, one warp per row) +
// small-K sub-warps (2 / 4 / 16 lanes), partial final steps, N not a multiple of rows / block, 16-lane K = 16384.
void p13_gemv_shapes(uint32_t trials) {
    struct Shape {
        uint32_t n, k;
    };
    static const Shape kShapes[] = {{256, 8192}, {8192, 256}, {512, 2048}, {2048, 512}, {8192, 2048}, {4096, 2048},
                                    {2048, 4096}, {640, 2048}, {7, 64},    {136, 192},  {64, 960},   {300, 1984},
                                    {512, 3072}, {100, 4096}, {33, 16384}, {1, 512},    {9, 1024},   {520, 2048}};
    const uint32_t      n_shapes = uint32_t(sizeof(kShapes) / sizeof(kShapes[0]));
    for (uint32_t t = 0; t < n_shapes + trials; ++t) {
        const bool     fixed = t < n_shapes;
        const uint32_t n     = fixed ? kShapes[t].n : g_rng.range(1u, 700u);
        const uint32_t k     = fixed ? kShapes[t].k : 64u * g_rng.range(1u, 72u);
        // 16B-aligned rows, 4B-aligned rows (x_stride % 8 != 0) and +4 / +8 byte base offsets.
        const uint32_t xs  = (t % 3u) == 1u ? k + 2u * g_rng.range(1u, 3u) : k + 8u * g_rng.below(2u);
        const uint32_t off = 4u * (t % 3u);
        const NvMat    m   = make_nvmat(n, k, 0u, 0u);
        const XAct     x   = make_xact(k, xs, off);
        p13_gemv_g0(fmt("P13a[%u] n=%u k=%u lanes=%u xs=%u x+%uB", t, n, k, nv::detail::nvfp4_v16_lanes(n, k), xs, off),
                    m, n, k, x, true, nullptr);
    }
}

// (b) non-vec16 weights (w + 2 / 4 / 8 B, s_block + 1 B) fall back to the legacy kernels: G0 holds, output BITWISE ==
// the same call with STATOR_NO_V09_NVFP4_VEC16=1, FP64 oracle; x + 2 B => InvalidArgument; rollback G0 + oracle.
void p13_gemv_fallback_rollback() {
    struct Mis {
        uint32_t n, k, w_off, sb_off;
    };
    static const Mis kMis[] = {{512, 2048, 2, 0}, {2048, 512, 4, 0}, {8192, 256, 8, 0}, {256, 8192, 0, 1},
                               {640, 2048, 4, 1}, {136, 192, 8, 0}};
    for (const Mis& c : kMis) {
        const NvMat           m = make_nvmat(c.n, c.k, c.w_off, c.sb_off);
        const XAct            x = make_xact(c.k, c.k + 2u, 0u);
        const std::string     nm = fmt("P13b n=%u k=%u w+%uB s_block+%uB (legacy fallback)", c.n, c.k, c.w_off, c.sb_off);
        std::vector<uint16_t> on, off;
        p13_gemv_g0(nm, m, c.n, c.k, x, true, &on);
        p13_rollback(true);
        p13_gemv_g0(nm + " [rollback]", m, c.n, c.k, x, false, &off);
        p13_rollback(false);
        check(on == off, "%s: output BITWISE == STATOR_NO_V09_NVFP4_VEC16=1 output (fallback taken)", nm.c_str());
    }
    {
        const NvMat m = make_nvmat(64, 256, 0u, 0u);
        const XAct  x = make_xact(256, 256, 2u);
        Buf         y = make_buf(64u * 2u);
        fill(y, 0xEEu);
        const Status st = p13_run_gemv(p13_gemv(m, x.rows(0u, 1u), y.view(), 1u, 64u, 256u, 0u));
        check(!st.ok() && st.code == stator::ErrorCode::InvalidArgument && all_bytes(y, 0xEEu) && guards_ok(y),
              "P13b x + 2 B (not 4-byte aligned) => InvalidArgument, y untouched (%s)", st.message.c_str());
    }
    // Rollback G0 + oracle on vec16-eligible Qwen4 shapes (legacy kernels).
    static const uint32_t kRb[][2] = {{512, 2048}, {2048, 512}, {8192, 256}, {256, 8192}};
    p13_rollback(true);
    for (const auto& c : kRb) {
        const NvMat m = make_nvmat(c[0], c[1], 0u, 0u);
        const XAct  x = make_xact(c[1], c[1] + 8u, 4u);
        p13_gemv_g0(fmt("P13b n=%u k=%u [STATOR_NO_V09_NVFP4_VEC16=1]", c[0], c[1]), m, c[0], c[1], x, true, nullptr);
    }
    p13_rollback(false);
}

// (c) nvfp4_swiglu_gemv_exact == nvfp4_gemv_exact(gate) + nvfp4_gemv_exact(up) + Qwen4Kernels::swiglu BITWISE (g, u, h)
// for R = 1..16, and fused R-row == fused 1-row (G0). up_w_off != 0 => unfused fallback.
void p13_swiglu_case(const std::string& nm, uint32_t n, uint32_t k, uint32_t up_w_off, uint32_t xs, uint32_t off) {
    const NvMat g  = make_nvmat(n, k, 0u, 0u);
    const NvMat u  = make_nvmat(n, k, up_w_off, 0u);
    const XAct  x  = make_xact(k, xs, off);
    const auto  sw = [&](uint32_t r0, uint32_t R, const Buf& bg, const Buf& bu, const Buf& bh) {
        nv::Nvfp4SwigluGemvArgs a{};
        a.x                 = x.rows(r0, R);
        a.w_gate            = g.w;
        a.s_gate_block      = g.sb;
        a.s_gate_tensor     = g.st;
        a.gate_tensor_scale = g.ts;
        a.w_up              = u.w;
        a.s_up_block        = u.sb;
        a.s_up_tensor       = u.st;
        a.up_tensor_scale   = u.ts;
        a.g                 = bg.view();
        a.u                 = bu.view();
        a.h                 = bh.view();
        a.rows              = R;
        a.n                 = n;
        a.k                 = k;
        a.x_stride          = R > 1u ? xs : 0u;
        return run_frame([&](CudaStream& s) { return nv::nvfp4_swiglu_gemv_exact(s, a); });
    };
    // Fused 1-row references.
    std::vector<uint16_t> h1(size_t(kP13Rows) * n);
    bool                  ok1 = true;
    for (uint32_t r = 0; r < kP13Rows; ++r) {
        Buf bg = make_buf(uint64_t(n) * 2u), bu = make_buf(uint64_t(n) * 2u), bh = make_buf(uint64_t(n) * 2u);
        ok1    = ok1 && sw(r, 1u, bg, bu, bh).ok();
        std::memcpy(h1.data() + size_t(r) * n, bh.as<uint16_t>(), size_t(n) * 2u);
    }
    bool     eq = true, g0 = true;
    uint32_t bad = 0;
    for (uint32_t R = 1; R <= kP13Rows; ++R) {
        const uint64_t bytes = uint64_t(R) * n * 2u;
        Buf            fg = make_buf(bytes), fu = make_buf(bytes), fh = make_buf(bytes);
        Buf            rg = make_buf(bytes), ru = make_buf(bytes), rh = make_buf(bytes);
        const Status   fs = sw(0u, R, fg, fu, fh);
        const Status   rs = run_frame([&](CudaStream& s) {
            Status e = nv::nvfp4_gemv_exact(s, p13_gemv(g, x.rows(0u, R), rg.view(), R, n, k, x.xs));
            if (e.ok()) {
                e = nv::nvfp4_gemv_exact(s, p13_gemv(u, x.rows(0u, R), ru.view(), R, n, k, x.xs));
            }
            if (e.ok()) {
                SwigluArgs a{};
                a.g    = rg.view();
                a.u    = ru.view();
                a.h    = rh.view();
                a.rows = R;
                a.n    = n;
                e      = K().swiglu(s, a);
            }
            return e;
        });
        const bool e1 = fs.ok() && rs.ok() && same(fg, rg, bytes) && same(fu, ru, bytes) && same(fh, rh, bytes) &&
                        guards_ok(fg) && guards_ok(fu) && guards_ok(fh);
        const bool e2 = fs.ok() && same_host(fh.as<uint16_t>(), h1.data(), size_t(bytes));
        eq            = eq && e1;
        g0            = g0 && e2;
        if ((!e1 || !e2) && bad == 0u) {
            bad = R;
        }
    }
    check(ok1 && eq && g0,
          "%s: fused g / u / h BITWISE == nvfp4_gemv_exact x 2 + swiglu (%d) and fused R-row == fused 1-row (%d), "
          "R=1..16 (first failing R=%u)",
          nm.c_str(), int(eq), int(g0), bad);
}

// (d) nvfp4_gemv_multi_exact == separate nvfp4_gemv_exact calls BITWISE for R = 1..16 (homogeneous and mixed
// geometries in one launch, padded y strides, a non-vec16 projection => separate-call fallback).
void p13_multi_case(const std::string& nm, uint32_t k, const std::vector<uint32_t>& ns, uint32_t mis_last) {
    std::vector<NvMat>    mats;
    std::vector<uint32_t> ys;
    for (size_t i = 0; i < ns.size(); ++i) {
        mats.push_back(make_nvmat(ns[i], k, (i + 1u == ns.size()) ? mis_last : 0u, 0u));
        ys.push_back(ns[i] + ((i & 1u) != 0u ? 8u : 0u));
    }
    const XAct x = make_xact(k, k + 8u * g_rng.below(2u), 0u);
    std::string geo;
    for (uint32_t v : ns) {
        geo += fmt("%u(L%u) ", v, nv::detail::nvfp4_v16_lanes(v, k));
    }
    bool     eq = true;
    uint32_t bad = 0;
    for (uint32_t R = 1; R <= kP13Rows; ++R) {
        nv::Nvfp4MultiGemvArgs a{};
        a.x        = x.rows(0u, R);
        a.rows     = R;
        a.k        = k;
        a.x_stride = x.xs;
        std::vector<Buf> ym, yr;
        for (size_t i = 0; i < ns.size(); ++i) {
            ym.push_back(make_buf((uint64_t(R - 1u) * ys[i] + ns[i]) * 2u));
            yr.push_back(make_buf((uint64_t(R - 1u) * ys[i] + ns[i]) * 2u));
            a.add(mats[i].w, mats[i].sb, mats[i].st, ym[i].view(), ns[i], ys[i], mats[i].ts);
        }
        const Status ms = run_frame([&](CudaStream& s) { return nv::nvfp4_gemv_multi_exact(s, a); });
        bool         ok = ms.ok();
        for (size_t i = 0; i < ns.size() && ok; ++i) {
            nv::Nvfp4GemvArgs g = p13_gemv(mats[i], x.rows(0u, R), yr[i].view(), R, ns[i], k, x.xs);
            g.y_stride          = ys[i];
            ok = p13_run_gemv(g).ok() && same(ym[i], yr[i], ym[i].bytes) && guards_ok(ym[i]) && guards_ok(yr[i]);
        }
        eq = eq && ok;
        if (!ok && bad == 0u) {
            bad = R;
        }
    }
    check(eq, "%s k=%u [%s] w_last+%uB: multi BITWISE == separate nvfp4_gemv_exact, R=1..16 (first failing R=%u)",
          nm.c_str(), k, geo.c_str(), mis_last, bad);
}

// (e) nvfp4_moe_exact at Qwen4 expert dims with NVFP4 shared experts (fused shared SwiGLU + vec16 routed experts):
// R-row == 1-row BITWISE (out, hc_x, sh_h) and sh_g / sh_u / sh_h BITWISE == the unfused shared expert.
void p13_moe_case(const std::string& nm, uint32_t E, uint32_t topk, uint32_t D, uint32_t I, uint32_t Is, uint32_t R) {
    const QMoe m  = make_qmoe(E, topk, D, I, Is, Router::Normal);
    const ShQ  sg = make_shq(QuantKind::NVFP4_G16, Is, D, 2.0f / std::sqrt(float(D)));
    const ShQ  su = make_shq(QuantKind::NVFP4_G16, Is, D, 2.0f / std::sqrt(float(D)));
    const ShQ  sd = make_shq(QuantKind::NVFP4_G16, D, Is, 2.0f / std::sqrt(float(Is)));
    const auto bind_sh = [&](nv::Nvfp4MoeLayerArgs& a) {
        a.w_sh_gate     = sg.w;
        a.w_sh_up       = su.w;
        a.w_sh_down     = sd.w;
        a.sh_gate_quant = sg.q;
        a.sh_up_quant   = su.q;
        a.sh_down_quant = sd.q;
        a.sh_gate_aux1  = sg.aux1;
        a.sh_gate_aux2  = sg.aux2;
        a.sh_up_aux1    = su.aux1;
        a.sh_up_aux2    = su.aux2;
        a.sh_down_aux1  = sd.aux1;
        a.sh_down_aux2  = sd.aux2;
    };
    Act act = make_act(R, D);
    Scr S   = make_scr(m, R);
    Buf out = make_buf(uint64_t(R) * D * 2u), hcx = upload(act.hc0);
    nv::Nvfp4MoeLayerArgs a = layer_args(m, S, act.xb.view(), out.view(), hcx.view(), act.injb.view(), R, true, false);
    bind_sh(a);
    const Status st = run_exact(a, false);
    if (!check(st.ok(), "%s R=%u: launch (%s)", nm.c_str(), R, st.message.c_str())) {
        return;
    }
    Scr  S1  = make_scr(m, 1);
    Buf  out1 = make_buf(uint64_t(R) * D * 2u), hc1 = upload(act.hc0);
    bool ok1 = true, shh = true;
    for (uint32_t r = 0; r < R; ++r) {
        nv::Nvfp4MoeLayerArgs a1 = layer_args(m, S1, act.xb.at(uint64_t(r) * D * 2u, uint64_t(D) * 2u),
                                              out1.at(uint64_t(r) * D * 2u, uint64_t(D) * 2u),
                                              hc1.at(uint64_t(r) * kHc * D * 2u, uint64_t(kHc) * D * 2u),
                                              act.injb.at(uint64_t(r) * kHc * 2u, uint64_t(kHc) * 2u), 1, true, false);
        bind_sh(a1);
        ok1 = ok1 && run_exact(a1, false).ok();
        shh = shh && same_host(S1.shh.as<uint8_t>(), S.shh.as<uint8_t>() + size_t(r) * Is * 2u, size_t(Is) * 2u);
    }
    const bool o = same(out1, out, uint64_t(R) * D * 2u), h = same(hc1, hcx, uint64_t(R) * kHc * D * 2u);
    check(ok1 && o && h && shh && guards_ok(out) && guards_ok(out1) && guards_ok(hcx) && guards_ok(hc1) &&
              scr_guards_ok(S) && scr_guards_ok(S1),
          "%s R=%u: R-row == 1-row BITWISE (out=%d hc_x=%d sh_h=%d), canaries intact", nm.c_str(), R, int(o), int(h),
          int(shh));
    // Unfused shared expert on the same x.
    const uint64_t sb = uint64_t(R) * Is * 2u;
    Buf            G = make_buf(sb), U = make_buf(sb), H = make_buf(sb);
    const Status   us = run_frame([&](CudaStream& s) {
        nv::Nvfp4GemvArgs gg{};
        gg.x        = act.xb.view();
        gg.w        = sg.w;
        gg.s_block  = sg.aux1;
        gg.s_tensor = sg.aux2;
        gg.y        = G.view();
        gg.rows     = R;
        gg.n        = Is;
        gg.k        = D;
        Status e    = nv::nvfp4_gemv_exact(s, gg);
        if (e.ok()) {
            gg.w        = su.w;
            gg.s_block  = su.aux1;
            gg.s_tensor = su.aux2;
            gg.y        = U.view();
            e           = nv::nvfp4_gemv_exact(s, gg);
        }
        if (e.ok()) {
            SwigluArgs w{};
            w.g    = G.view();
            w.u    = U.view();
            w.h    = H.view();
            w.rows = R;
            w.n    = Is;
            e      = K().swiglu(s, w);
        }
        return e;
    });
    const bool eg = same(G, S.shg, sb), eu = same(U, S.shu, sb), eh = same(H, S.shh, sb);
    check(us.ok() && eg && eu && eh,
          "%s R=%u: nvfp4_moe_exact fused shared expert BITWISE == unfused gemv + gemv + swiglu (g=%d u=%d h=%d)",
          nm.c_str(), R, int(eg), int(eu), int(eh));
}

// (f) Cold / warm CUDA Graph capture of every vec16 kernel family: no attribute call inside a capture (cap stays
// un-armed, capture succeeds), outputs BITWISE == uncaptured runs; then warm captures (armed opt-in) also BITWISE.
void p13_capture() {
    // Fixtures (uncaptured setup: routing for the MoE kernels).
    const uint32_t k = 2048, Dm = 4096, Im = 512, Rm = QW4_MAX_ROWS;
    const NvMat    g64 = make_nvmat(64, k, 0u, 0u), sg = make_nvmat(512, k, 0u, 0u), su = make_nvmat(512, k, 0u, 0u);
    const NvMat    q4096 = make_nvmat(4096, k, 0u, 0u), k512 = make_nvmat(512, k, 0u, 0u), v512 = make_nvmat(512, k, 0u, 0u);
    const XAct     x  = make_xact(k, k, 0u);
    const QMoe     mm = make_qmoe(8, 4, Dm, Im, 64, Router::Normal);
    Act            act = make_act(Rm, Dm);
    Scr            S   = make_scr(mm, Rm);
    Buf            out = make_buf(uint64_t(Rm) * Dm * 2u), hcx = upload(act.hc0);
    const Status   ms  = run_exact(layer_args(mm, S, act.xb.view(), out.view(), hcx.view(), act.injb.view(), Rm, false,
                                              false),
                                   false);
    check(ms.ok(), "P13f MoE capture fixture (routing) (%s)", ms.message.c_str());

    struct Outs {
        Buf y16, g8, u8, h8, g16, u16, h16, q, kk, v, h, ye;
    };
    const auto make_outs = [&]() {
        Outs o;
        o.y16 = make_buf(uint64_t(16) * 64u * 2u);
        o.g8  = make_buf(8u * 512u * 2u);
        o.u8  = make_buf(8u * 512u * 2u);
        o.h8  = make_buf(8u * 512u * 2u);
        o.g16 = make_buf(16u * 512u * 2u);
        o.u16 = make_buf(16u * 512u * 2u);
        o.h16 = make_buf(16u * 512u * 2u);
        o.q   = make_buf(16u * 4096u * 2u);
        o.kk  = make_buf(16u * 512u * 2u);
        o.v   = make_buf(16u * 512u * 2u);
        o.h   = make_buf(S.h.bytes);
        o.ye  = make_buf(S.ye.bytes);
        return o;
    };
    const auto enc = [&](const Outs& o) {
        return [&, po = &o](CudaStream& s) {
            Status e = nv::nvfp4_gemv_exact(s, p13_gemv(g64, x.rows(0u, 16u), po->y16.view(), 16u, 64u, k, x.xs));
            for (uint32_t R : {8u, 16u}) {
                if (!e.ok()) {
                    break;
                }
                nv::Nvfp4SwigluGemvArgs a{};
                a.x = x.rows(0u, R);
                a.w_gate = sg.w;
                a.s_gate_block = sg.sb;
                a.s_gate_tensor = sg.st;
                a.w_up = su.w;
                a.s_up_block = su.sb;
                a.s_up_tensor = su.st;
                a.g = (R == 8u ? po->g8 : po->g16).view();
                a.u = (R == 8u ? po->u8 : po->u16).view();
                a.h = (R == 8u ? po->h8 : po->h16).view();
                a.rows = R;
                a.n = 512u;
                a.k = k;
                a.x_stride = x.xs;
                e = nv::nvfp4_swiglu_gemv_exact(s, a);
            }
            if (e.ok()) {
                nv::Nvfp4MultiGemvArgs a{};
                a.x        = x.rows(0u, 16u);
                a.rows     = 16u;
                a.k        = k;
                a.x_stride = x.xs;
                a.add(q4096.w, q4096.sb, q4096.st, po->q.view(), 4096u, 0u, q4096.ts);
                a.add(k512.w, k512.sb, k512.st, po->kk.view(), 512u, 0u, k512.ts);
                a.add(v512.w, v512.sb, v512.st, po->v.view(), 512u, 0u, v512.ts);
                e = nv::nvfp4_gemv_multi_exact(s, a);
            }
            if (e.ok()) {
                nv::Nvfp4MoeGateUpArgs gu{};
                gu.x           = act.xb.view();
                gu.ids         = S.ids.view();
                gu.union_ids   = S.uids.view();
                gu.union_count = S.ucnt.view();
                gu.h           = po->h.view();
                gu.ew          = mm.ew;
                gu.rows        = Rm;
                gu.top_k       = mm.topk;
                e              = nv::nvfp4_moe_gate_up_exact(s, gu);
            }
            if (e.ok()) {
                nv::Nvfp4MoeDownArgs dn{};
                dn.h           = S.h.view(); // the uncaptured fixture's h (== po->h once gate_up matches)
                dn.ids         = S.ids.view();
                dn.weights     = S.weights.view();
                dn.union_ids   = S.uids.view();
                dn.union_count = S.ucnt.view();
                dn.y           = po->ye.view();
                dn.ew          = mm.ew;
                dn.rows        = Rm;
                dn.top_k       = mm.topk;
                e              = nv::nvfp4_moe_down_exact(s, dn);
            }
            return e;
        };
    };
    const auto all_same = [&](const Outs& a, const Outs& b) {
        return same(a.y16, b.y16, a.y16.bytes) && same(a.g8, b.g8, a.g8.bytes) && same(a.u8, b.u8, a.u8.bytes) &&
               same(a.h8, b.h8, a.h8.bytes) && same(a.g16, b.g16, a.g16.bytes) && same(a.u16, b.u16, a.u16.bytes) &&
               same(a.h16, b.h16, a.h16.bytes) && same(a.q, b.q, a.q.bytes) && same(a.kk, b.kk, a.kk.bytes) &&
               same(a.v, b.v, a.v.bytes) && same(a.h, b.h, a.h.bytes) && same(a.ye, b.ye, a.ye.bytes);
    };
    const auto guards = [&](const Outs& a) {
        return guards_ok(a.y16) && guards_ok(a.g8) && guards_ok(a.u8) && guards_ok(a.h8) && guards_ok(a.g16) &&
               guards_ok(a.u16) && guards_ok(a.h16) && guards_ok(a.q) && guards_ok(a.kk) && guards_ok(a.v) &&
               guards_ok(a.h) && guards_ok(a.ye);
    };

    Outs cold = make_outs(), unc = make_outs(), warm = make_outs();
    nv::detail::reset_gemv16_smem_cache_for_test();
    Status      cs;
    cudaError_t cce   = cudaSuccess;
    const bool  cok   = graph_run(enc(cold), &cs, &cce);
    uint32_t    cap   = 0u;
    const bool  armed_cold = nv::detail::gemv16_smem_cap_cached(&cap);
    const Status us   = run_frame(enc(unc));
    const bool  armed = nv::detail::gemv16_smem_cap_cached(&cap);
    Status      ws;
    cudaError_t wce = cudaSuccess;
    const bool  wok = graph_run(enc(warm), &ws, &wce);
    const bool  moe_h = same(unc.h, S.h, S.h.bytes) && same(unc.ye, S.ye, S.ye.bytes);
    check(cok && !armed_cold && guards(cold),
          "P13f cold-cap CUDA Graph capture (gemv R=16, fused swiglu R=8 / 16, multi [4096, 512, 512] R=16, MoE "
          "gate_up / down R=8 D=4096): OK (%s / %s), cap NOT armed inside the capture=%d",
          cudaGetErrorName(cce), cs.message.c_str(), int(!armed_cold));
    check(us.ok() && armed && all_same(cold, unc) && moe_h && guards(unc),
          "P13f uncaptured run arms the shared cap (armed=%d, cap=%u B); cold capture BITWISE == uncaptured=%d, MoE "
          "h / y_experts BITWISE == nvfp4_moe_exact=%d (%s)",
          int(armed), cap, int(all_same(cold, unc)), int(moe_h), us.message.c_str());
    check(wok && all_same(warm, unc) && guards(warm),
          "P13f warm-cap CUDA Graph capture BITWISE == uncaptured=%d (%s / %s)", int(all_same(warm, unc)),
          cudaGetErrorName(wce), ws.message.c_str());
}

// Regression for ptxas 13.0.88 sm_121a uniform-ULEA bug: hc_fuse across R=1..16 (hitting every template instantiation
// and power-of-2 row indices a = 1, 2, 4, 8) with varied hc_count / strided y, hc_x, hc_inj vs CPU oracle & 1-row G0.
void p13_hc_fuse_all_rows() {
    struct Cfg {
        uint32_t R, n, k, hc_count;
    };
    static const Cfg kCfgs[] = {
        {1u,  72u,  128u,  4u},
        {2u,  136u, 256u,  2u},
        {3u,  256u, 2048u, 5u},
        {4u,  136u, 128u,  4u},
        {5u,  72u,  256u,  1u},
        {7u,  136u, 256u,  8u},
        {8u,  256u, 2048u, 4u},
        {9u,  72u,  128u,  2u},
        {13u, 136u, 256u,  5u},
        {16u, 256u, 2048u, 8u},
    };
    const auto hc_elem_cpu = [](uint16_t xb, float yv, float inj) -> uint16_t {
        const float t = bf2f(f2bf(mul_rn(yv, inj)));
        return f2bf(std::fmaf(bf2f(xb), 1.0f, t));
    };
    for (const Cfg& c : kCfgs) {
        const uint32_t xs  = c.k + ((c.R & 1u) != 0u ? 6u : 0u);
        const uint32_t ys  = c.n + ((c.R & 1u) != 0u ? 5u : 0u);
        const uint32_t hs  = c.hc_count * c.n + (c.R % 5u) * 2u;
        const uint32_t is  = c.hc_count + (c.R % 3u);
        const uint32_t off = 4u * (c.R % 3u);
        const NvMat    m   = make_nvmat(c.n, c.k, 0u, 0u);
        const XAct     x   = make_xact(c.k, xs, off);

        const uint64_t hc_elems  = (uint64_t(c.R - 1u) * hs + uint64_t(c.hc_count) * c.n);
        const uint64_t inj_elems = (uint64_t(c.R - 1u) * is + c.hc_count);
        const uint64_t y_elems   = (uint64_t(c.R - 1u) * ys + c.n);
        const std::vector<uint16_t> hc0  = rand_bf16(size_t(hc_elems), -2.0f, 2.0f);
        const std::vector<uint16_t> injh = rand_bf16(size_t(inj_elems), 0.0f, 2.0f);

        Buf yb   = make_buf(y_elems * 2u);
        Buf hcx  = upload(hc0);
        Buf injb = upload(injh);
        fill(yb, 0x5Au);

        nv::Nvfp4GemvArgs a{};
        a.x             = x.rows(0u, c.R);
        a.w             = m.w;
        a.s_block       = m.sb;
        a.s_tensor      = m.st;
        a.y             = yb.view();
        a.hc_x          = hcx.view();
        a.hc_inj        = injb.view();
        a.rows          = c.R;
        a.n             = c.n;
        a.k             = c.k;
        a.x_stride      = xs;
        a.y_stride      = ys;
        a.tensor_scale  = m.ts;
        a.hc_fuse       = true;
        a.hc_count      = c.hc_count;
        a.hc_row_stride = hs;
        a.inj_stride    = is;
        const Status st = p13_run_gemv(a);

        // CPU oracle against the returned BF16 y + untouched stride padding in hc_x.
        bool oracle_ok = st.ok() && guards_ok(yb) && guards_ok(hcx) && guards_ok(injb);
        const uint16_t* got_y  = yb.as<uint16_t>();
        const uint16_t* got_hc = hcx.as<uint16_t>();
        for (uint32_t r = 0u; r < c.R && oracle_ok; ++r) {
            for (uint32_t s = 0u; s < c.hc_count && oracle_ok; ++s) {
                const float inj = bf2f(injh[size_t(r) * is + s]);
                for (uint32_t j = 0u; j < c.n; ++j) {
                    const size_t   xi  = size_t(r) * hs + size_t(s) * c.n + j;
                    const uint16_t exp = hc_elem_cpu(hc0[xi], bf2f(got_y[size_t(r) * ys + j]), inj);
                    if (got_hc[xi] != exp) {
                        oracle_ok = false;
                        break;
                    }
                }
            }
            if (r + 1u < c.R) {
                for (uint32_t j = c.hc_count * c.n; j < hs && oracle_ok; ++j) {
                    const size_t xi = size_t(r) * hs + j;
                    if (got_hc[xi] != hc0[xi]) {
                        oracle_ok = false;
                    }
                }
            }
        }

        // G0 parity vs R independent 1-row hc_fuse calls.
        Buf  y1  = make_buf(uint64_t(c.R) * c.n * 2u);
        Buf  hc1 = upload(hc0);
        bool g0  = oracle_ok;
        for (uint32_t r = 0u; r < c.R && g0; ++r) {
            nv::Nvfp4GemvArgs a1 = a;
            a1.rows              = 1u;
            a1.x                 = x.rows(r, 1u);
            a1.x_stride          = 0u;
            a1.y                 = y1.at(uint64_t(r) * c.n * 2u, uint64_t(c.n) * 2u);
            a1.y_stride          = 0u;
            a1.hc_x              = hc1.at(uint64_t(r) * hs * 2u, uint64_t(c.hc_count) * c.n * 2u);
            a1.hc_row_stride     = 0u;
            a1.hc_inj            = injb.at(uint64_t(r) * is * 2u, uint64_t(c.hc_count) * 2u);
            a1.inj_stride        = 0u;
            if (!p13_run_gemv(a1).ok()) {
                g0 = false;
            }
        }
        for (uint32_t r = 0u; r < c.R && g0; ++r) {
            g0 = same_host(y1.as<uint16_t>() + size_t(r) * c.n, got_y + size_t(r) * ys, size_t(c.n) * 2u) &&
                 same_host(hc1.as<uint16_t>() + size_t(r) * hs, got_hc + size_t(r) * hs,
                           size_t(c.hc_count) * c.n * 2u);
        }
        check(oracle_ok && g0 && guards_ok(y1) && guards_ok(hc1),
              "P13 hc_fuse R=%u n=%u k=%u hc_count=%u xs=%u ys=%u hs=%u is=%u: CPU oracle + pad + G0 1-row BITWISE "
              "(%s)",
              c.R, c.n, c.k, c.hc_count, xs, ys, hs, is, st.message.c_str());
    }
}

void prop_vec16(uint32_t trials) {
    section("P13 v0.9.0 vec16 exact GEMV / MoE + fusion (G0 R=1..16 BITWISE, fused / multi BITWISE == unfused)");
    begin_property(13);
    // (0) Rollback flag: re-read on every call, live toggles.
    {
        p13_rollback(false);
        const bool e0 = nv::vec16_enabled();
        setenv(nv::kVec16DisableEnv, "1", 1);
        const bool d1 = !nv::vec16_enabled();
        setenv(nv::kVec16DisableEnv, "yes", 1);
        const bool d2 = !nv::vec16_enabled();
        setenv(nv::kVec16DisableEnv, "0", 1);
        const bool e1 = nv::vec16_enabled();
        unsetenv(nv::kVec16DisableEnv);
        const bool e2 = nv::vec16_enabled();
        check(e0 && d1 && d2 && e1 && e2,
              "P13 STATOR_NO_V09_NVFP4_VEC16: unset=enabled(%d) '1'=disabled(%d) 'yes'=disabled(%d) '0'=enabled(%d) "
              "unset again=enabled(%d) (never cached)",
              int(e0), int(d1), int(d2), int(e1), int(e2));
    }
    // (a) G0 R=1..16 + FP64 oracle across every geometry, plus hc_fuse R=1..16 regression.
    p13_gemv_shapes(trials);
    p13_hc_fuse_all_rows();
    // (b) Non-vec16 weights / x + 2 B / rollback.
    p13_gemv_fallback_rollback();
    // (c) Fused shared-expert SwiGLU.
    p13_swiglu_case("P13c n=512 k=2048 (small-N 2-warp)", 512, 2048, 0u, 2048u, 0u);
    p13_swiglu_case("P13c n=2048 k=2048 (1 warp / row)", 2048, 2048, 0u, 2048u + 2u, 4u);
    p13_swiglu_case("P13c n=64 k=256 (8-lane sub-warp)", 64, 256, 0u, 256u + 8u, 8u);
    p13_swiglu_case("P13c n=100 k=512 (16-lane sub-warp)", 100, 512, 0u, 512u, 0u);
    p13_swiglu_case("P13c n=512 k=2048 up w+4B (unfused fallback)", 512, 2048, 4u, 2048u, 0u);
    p13_rollback(true);
    p13_swiglu_case("P13c n=512 k=2048 [STATOR_NO_V09_NVFP4_VEC16=1]", 512, 2048, 0u, 2048u + 2u, 0u);
    p13_rollback(false);
    // (d) Multi-GEMV: homogeneous + mixed geometries.
    p13_multi_case("P13d QKV", 2048, {4096, 512, 512}, 0u);
    p13_multi_case("P13d 2-way", 2048, {512, 512}, 0u);
    p13_multi_case("P13d 4-way", 2048, {2048, 2048, 512, 640}, 0u);
    p13_multi_case("P13d 4-way", 2048, {8192, 512, 2048, 640}, 0u);
    p13_multi_case("P13d 4-way", 8192, {256, 512, 2048, 640}, 0u);
    p13_multi_case("P13d 3-way", 256, {8192, 512, 64}, 0u);
    p13_multi_case("P13d 2-way", 512, {2048, 512}, 0u);
    p13_multi_case("P13d 2-way", 4096, {2048, 100}, 0u);
    p13_multi_case("P13d 3-way misaligned", 2048, {4096, 512, 512}, 4u);
    p13_rollback(true);
    p13_multi_case("P13d QKV [STATOR_NO_V09_NVFP4_VEC16=1]", 2048, {4096, 512, 512}, 0u);
    p13_rollback(false);
    // (e) MoE (vec16 gate_up L=32 [v0.12.0; 64 under STATOR_NO_V12_MOE_GU_L32=1] / down L=8 at Qwen4 dims, fused
    // NVFP4 shared expert).
    for (uint32_t R : {1u, 3u, 8u}) {
        p13_moe_case("P13e E=16 k=8 D=2048 I=512 Is=512", 16, 8, 2048, 512, 512, R);
    }
    p13_moe_case("P13e E=8 k=2 D=256 I=256 Is=128", 8, 2, 256, 256, 128, 5);
    p13_rollback(true);
    p13_moe_case("P13e E=16 k=8 D=2048 I=512 Is=512 [STATOR_NO_V09_NVFP4_VEC16=1]", 16, 8, 2048, 512, 512, 8);
    p13_rollback(false);
    // (f) CUDA Graph capture safety.
    p13_capture();
}

// =================================================================================================================
// P14: v0.11.0 (B16 slicing, grouped vec16 + MMA small-row shortcuts, rows == 1 MoE tuning, W4A8 fast, LOCAL: 0)
// =================================================================================================================
// Sets ("1") / clears a v0.11.0 rollback flag (main() restores the caller's original values).
void p14_flag(const char* env, bool disable) {
    if (disable) {
        setenv(env, "1", 1);
    } else {
        unsetenv(env);
    }
}

// (0) Every v0.11.0 flag is re-read on every call (live toggles, accepted spellings), never cached.
void p14_flags_live() {
    struct F {
        const char* env;
        bool (*fn)();
    };
    const F kFlags[] = {{nv::kB16GemvDisableEnv, nv::b16_gemv_enabled},
                        {nv::kGroupedV16DisableEnv, nv::grouped_v16_enabled},
                        {nv::kR1MoeTuningDisableEnv, nv::r1_moe_tuning_enabled},
                        {nv::kW4a8FastDisableEnv, nv::w4a8_fast_enabled}};
    for (const F& f : kFlags) {
        unsetenv(f.env);
        const bool e0  = f.fn();
        bool       off = true, on = true;
        for (const char* v : {"1", "true", "TRUE", "yes", "on", "ON"}) {
            setenv(f.env, v, 1);
            off = off && !f.fn();
        }
        for (const char* v : {"0", "", "false", "off", "no"}) {
            setenv(f.env, v, 1);
            on = on && f.fn();
        }
        unsetenv(f.env);
        const bool e1 = f.fn();
        check(e0 && off && on && e1,
              "P14 %s: unset=enabled(%d) 1/true/TRUE/yes/on/ON=disabled(%d) 0/''/false/off/no=enabled(%d) unset "
              "again=enabled(%d) (re-read on every call)",
              f.env, int(e0), int(off), int(on), int(e1));
    }
    check(nv::detail::nvfp4_v16_moe_down_lanes(2048u, 512u, true) == 8u &&
              nv::detail::nvfp4_v16_moe_down_lanes(2048u, 512u, false) == 16u &&
              nv::detail::nvfp4_v16_moe_down_lanes(256u, 256u, true) == nv::detail::nvfp4_v16_lanes(256u, 256u) &&
              nv::detail::nvfp4_grouped_v16_lanes(2048u) == 32u && nv::detail::nvfp4_grouped_v16_lanes(512u) == 16u &&
              nv::detail::nvfp4_grouped_v16_smem_bytes(2048u) == 16384u &&
              nv::detail::nvfp4_grouped_v16_smem_bytes(2112u) == 0u,
          "P14 geometry: routed down lanes (2048, 512) = 8 tuned / 16 rollback, grouped vec16 lanes 32 @ K=2048 / 16 @ "
          "K=512, grouped staging 16 KiB @ K=2048 / 0 (__ldg) @ K=2112");
}

// (a) B16 slicing: R = 9..16 sliced `<8, true>` passes BITWISE == STATOR_NO_V11_B16_GEMV=1 (one `<16, false>` launch)
// for nvfp4_gemv_exact (BF16 + F32 out, strided x / y), fused HcWrite (strided y / hc_x / hc_inj), multi-GEMV and the
// fused shared-expert SwiGLU (all R-row outputs; G0 vs 1-row calls is P13a / P13c / P13d with slicing on).
void p14_b16_gemv() {
    struct Shape {
        uint32_t n, k;
    };
    static const Shape kS[] = {{64, 2048},  {512, 2048}, {4096, 2048}, {2048, 4096},
                               {8192, 256}, {2048, 512}, {256, 8192},  {136, 192}};
    for (const Shape& c : kS) {
        const NvMat    m  = make_nvmat(c.n, c.k, 0u, 0u);
        const XAct     x  = make_xact(c.k, c.k + 8u, 4u);
        const uint32_t ys = c.n + 3u;
        bool           eq = true;
        uint32_t       bad = 0;
        for (uint32_t R = QW4_MAX_ROWS + 1u; R <= kP13Rows; ++R) {
            for (const bool f32 : {false, true}) {
                const uint32_t eb    = f32 ? 4u : 2u;
                const uint64_t bytes = (uint64_t(R - 1u) * ys + c.n) * eb;
                Buf            ya = make_buf(bytes), yb = make_buf(bytes);
                fill(ya, 0x3Cu);
                fill(yb, 0x3Cu);
                nv::Nvfp4GemvArgs a = p13_gemv(m, x.rows(0u, R), ya.view(), R, c.n, c.k, x.xs);
                a.y_stride          = ys;
                a.out_f32           = f32;
                const Status s1     = p13_run_gemv(a);
                a.y                 = yb.view();
                p14_flag(nv::kB16GemvDisableEnv, true);
                const Status s2 = p13_run_gemv(a);
                p14_flag(nv::kB16GemvDisableEnv, false);
                const bool ok = s1.ok() && s2.ok() && same(ya, yb, bytes) && guards_ok(ya) && guards_ok(yb);
                eq            = eq && ok;
                if (!ok && bad == 0u) {
                    bad = R;
                }
            }
        }
        check(eq,
              "P14a n=%u k=%u lanes=%u: R=9..16 sliced (<8, true> passes) BITWISE == STATOR_NO_V11_B16_GEMV=1 (one "
              "<16, false> launch), BF16 + F32 out, y_stride=%u (first failing R=%u)",
              c.n, c.k, nv::detail::nvfp4_v16_lanes(c.n, c.k), ys, bad);
    }
    // Fused HcWrite with every stride padded (row offsets of y / hc_x / hc_inj per slice).
    for (const uint32_t R : {9u, 13u, 16u}) {
        const uint32_t n = 136u, k = 256u, hcn = 5u, xs = k + 6u, ys = n + 5u, hs = hcn * n + 4u, is = hcn + 2u;
        const NvMat    m = make_nvmat(n, k, 0u, 0u);
        const XAct     x = make_xact(k, xs, 4u);
        const uint64_t hc_elems  = uint64_t(R - 1u) * hs + uint64_t(hcn) * n;
        const uint64_t inj_elems = uint64_t(R - 1u) * is + hcn;
        const uint64_t y_elems   = uint64_t(R - 1u) * ys + n;
        const std::vector<uint16_t> hc0  = rand_bf16(size_t(hc_elems), -2.0f, 2.0f);
        const std::vector<uint16_t> injh = rand_bf16(size_t(inj_elems), 0.0f, 2.0f);
        Buf inj = upload(injh), ha = upload(hc0), hb = upload(hc0);
        Buf ya = make_buf(y_elems * 2u), yb = make_buf(y_elems * 2u);
        fill(ya, 0x5Au);
        fill(yb, 0x5Au);
        nv::Nvfp4GemvArgs a = p13_gemv(m, x.rows(0u, R), ya.view(), R, n, k, xs);
        a.y_stride          = ys;
        a.hc_x              = ha.view();
        a.hc_inj            = inj.view();
        a.hc_fuse           = true;
        a.hc_count          = hcn;
        a.hc_row_stride     = hs;
        a.inj_stride        = is;
        const Status s1     = p13_run_gemv(a);
        a.y                 = yb.view();
        a.hc_x              = hb.view();
        p14_flag(nv::kB16GemvDisableEnv, true);
        const Status s2 = p13_run_gemv(a);
        p14_flag(nv::kB16GemvDisableEnv, false);
        check(s1.ok() && s2.ok() && same(ya, yb, y_elems * 2u) && same(ha, hb, hc_elems * 2u) && guards_ok(ya) &&
                  guards_ok(yb) && guards_ok(ha) && guards_ok(hb) && guards_ok(inj),
              "P14a hc_fuse R=%u n=%u k=%u hc_count=%u ys=%u hs=%u is=%u: sliced y / hc_x BITWISE == "
              "STATOR_NO_V11_B16_GEMV=1 (%s / %s)",
              R, n, k, hcn, ys, hs, is, s1.message.c_str(), s2.message.c_str());
    }
    // Multi-GEMV (QKV mixed geometry, padded y strides).
    {
        const uint32_t              k  = 2048u;
        const std::vector<uint32_t> ns = {4096u, 512u, 512u};
        std::vector<NvMat>          mats;
        for (uint32_t v : ns) {
            mats.push_back(make_nvmat(v, k, 0u, 0u));
        }
        const XAct x  = make_xact(k, k + 8u, 0u);
        bool       eq = true;
        uint32_t   bad = 0;
        for (uint32_t R = QW4_MAX_ROWS + 1u; R <= kP13Rows; ++R) {
            std::vector<Buf> yon, yoff;
            const auto       run = [&](std::vector<Buf>& ys) {
                nv::Nvfp4MultiGemvArgs a{};
                a.x        = x.rows(0u, R);
                a.rows     = R;
                a.k        = k;
                a.x_stride = x.xs;
                for (size_t i = 0; i < ns.size(); ++i) {
                    const uint32_t s = ns[i] + ((i & 1u) != 0u ? 8u : 0u);
                    ys.push_back(make_buf((uint64_t(R - 1u) * s + ns[i]) * 2u));
                    a.add(mats[i].w, mats[i].sb, mats[i].st, ys[i].view(), ns[i], s, mats[i].ts);
                }
                return run_frame([&](CudaStream& st) { return nv::nvfp4_gemv_multi_exact(st, a); });
            };
            const Status s1 = run(yon);
            p14_flag(nv::kB16GemvDisableEnv, true);
            const Status s2 = run(yoff);
            p14_flag(nv::kB16GemvDisableEnv, false);
            bool ok = s1.ok() && s2.ok();
            for (size_t i = 0; i < ns.size() && ok; ++i) {
                ok = same(yon[i], yoff[i], yon[i].bytes) && guards_ok(yon[i]) && guards_ok(yoff[i]);
            }
            eq = eq && ok;
            if (!ok && bad == 0u) {
                bad = R;
            }
        }
        check(eq, "P14a multi QKV [4096, 512, 512] k=2048: R=9..16 sliced BITWISE == STATOR_NO_V11_B16_GEMV=1 (first "
                  "failing R=%u)",
              bad);
    }
    // Fused shared-expert SwiGLU (g / u / h).
    for (const auto& c : {std::pair<uint32_t, uint32_t>{512u, 2048u}, std::pair<uint32_t, uint32_t>{100u, 512u}}) {
        const uint32_t n = c.first, k = c.second;
        const NvMat    g = make_nvmat(n, k, 0u, 0u), u = make_nvmat(n, k, 0u, 0u);
        const XAct     x  = make_xact(k, k + 2u, 4u);
        bool           eq = true;
        uint32_t       bad = 0;
        for (uint32_t R = QW4_MAX_ROWS + 1u; R <= kP13Rows; ++R) {
            const uint64_t bytes = uint64_t(R) * n * 2u;
            Buf            g1 = make_buf(bytes), u1 = make_buf(bytes), h1 = make_buf(bytes);
            Buf            g2 = make_buf(bytes), u2 = make_buf(bytes), h2 = make_buf(bytes);
            const auto     sw = [&](const Buf& bg, const Buf& bu, const Buf& bh) {
                nv::Nvfp4SwigluGemvArgs a{};
                a.x                 = x.rows(0u, R);
                a.w_gate            = g.w;
                a.s_gate_block      = g.sb;
                a.s_gate_tensor     = g.st;
                a.gate_tensor_scale = g.ts;
                a.w_up              = u.w;
                a.s_up_block        = u.sb;
                a.s_up_tensor       = u.st;
                a.up_tensor_scale   = u.ts;
                a.g                 = bg.view();
                a.u                 = bu.view();
                a.h                 = bh.view();
                a.rows              = R;
                a.n                 = n;
                a.k                 = k;
                a.x_stride          = x.xs;
                return run_frame([&](CudaStream& s) { return nv::nvfp4_swiglu_gemv_exact(s, a); });
            };
            const Status s1 = sw(g1, u1, h1);
            p14_flag(nv::kB16GemvDisableEnv, true);
            const Status s2 = sw(g2, u2, h2);
            p14_flag(nv::kB16GemvDisableEnv, false);
            const bool ok = s1.ok() && s2.ok() && same(g1, g2, bytes) && same(u1, u2, bytes) && same(h1, h2, bytes) &&
                            guards_ok(g1) && guards_ok(u1) && guards_ok(h1);
            eq = eq && ok;
            if (!ok && bad == 0u) {
                bad = R;
            }
        }
        check(eq, "P14a fused swiglu n=%u k=%u: R=9..16 sliced g / u / h BITWISE == STATOR_NO_V11_B16_GEMV=1 (first "
                  "failing R=%u)",
              n, k, bad);
    }
}

// (b) P13f-style CUDA Graph capture of the 16-row families with slicing ON: cold cap (no attribute call inside the
// capture, cap stays un-armed) and warm cap, both BITWISE == an uncaptured STATOR_NO_V11_B16_GEMV=1 run (one 16-row
// launch); plus a warm capture of the rollback path itself.
void p14_capture() {
    const uint32_t k  = 2048u;
    const NvMat    q  = make_nvmat(4096u, k, 0u, 0u), kk = make_nvmat(512u, k, 0u, 0u), vv = make_nvmat(512u, k, 0u, 0u);
    const NvMat    sg = make_nvmat(512u, k, 0u, 0u), su = make_nvmat(512u, k, 0u, 0u);
    const XAct     x  = make_xact(k, k, 0u);
    struct Outs {
        Buf y, g, u, h, mq, mk, mv;
    };
    const auto make_outs = [&]() {
        Outs o;
        o.y  = make_buf(16u * 4096u * 2u);
        o.g  = make_buf(16u * 512u * 2u);
        o.u  = make_buf(16u * 512u * 2u);
        o.h  = make_buf(16u * 512u * 2u);
        o.mq = make_buf(16u * 4096u * 2u);
        o.mk = make_buf(16u * 512u * 2u);
        o.mv = make_buf(16u * 512u * 2u);
        return o;
    };
    const auto enc = [&](const Outs& o) {
        return [&, po = &o](CudaStream& s) {
            Status e = nv::nvfp4_gemv_exact(s, p13_gemv(q, x.rows(0u, 16u), po->y.view(), 16u, 4096u, k, x.xs));
            if (e.ok()) {
                nv::Nvfp4SwigluGemvArgs a{};
                a.x             = x.rows(0u, 16u);
                a.w_gate        = sg.w;
                a.s_gate_block  = sg.sb;
                a.s_gate_tensor = sg.st;
                a.w_up          = su.w;
                a.s_up_block    = su.sb;
                a.s_up_tensor   = su.st;
                a.g             = po->g.view();
                a.u             = po->u.view();
                a.h             = po->h.view();
                a.rows          = 16u;
                a.n             = 512u;
                a.k             = k;
                a.x_stride      = x.xs;
                e               = nv::nvfp4_swiglu_gemv_exact(s, a);
            }
            if (e.ok()) {
                nv::Nvfp4MultiGemvArgs a{};
                a.x        = x.rows(0u, 16u);
                a.rows     = 16u;
                a.k        = k;
                a.x_stride = x.xs;
                a.add(q.w, q.sb, q.st, po->mq.view(), 4096u, 0u, q.ts);
                a.add(kk.w, kk.sb, kk.st, po->mk.view(), 512u, 0u, kk.ts);
                a.add(vv.w, vv.sb, vv.st, po->mv.view(), 512u, 0u, vv.ts);
                e = nv::nvfp4_gemv_multi_exact(s, a);
            }
            return e;
        };
    };
    const auto all_same = [&](const Outs& a, const Outs& b) {
        return same(a.y, b.y, a.y.bytes) && same(a.g, b.g, a.g.bytes) && same(a.u, b.u, a.u.bytes) &&
               same(a.h, b.h, a.h.bytes) && same(a.mq, b.mq, a.mq.bytes) && same(a.mk, b.mk, a.mk.bytes) &&
               same(a.mv, b.mv, a.mv.bytes);
    };
    const auto guards = [&](const Outs& a) {
        return guards_ok(a.y) && guards_ok(a.g) && guards_ok(a.u) && guards_ok(a.h) && guards_ok(a.mq) &&
               guards_ok(a.mk) && guards_ok(a.mv);
    };
    Outs cold = make_outs(), ref = make_outs(), warm = make_outs(), warm_rb = make_outs();
    p14_flag(nv::kB16GemvDisableEnv, false);
    nv::detail::reset_gemv16_smem_cache_for_test();
    Status      cs, ws, rs;
    cudaError_t cce = cudaSuccess, wce = cudaSuccess, rce = cudaSuccess;
    const bool  cok        = graph_run(enc(cold), &cs, &cce);
    uint32_t    cap        = 0u;
    const bool  armed_cold = nv::detail::gemv16_smem_cap_cached(&cap);
    p14_flag(nv::kB16GemvDisableEnv, true);
    const Status us    = run_frame(enc(ref)); // uncaptured one-launch 16-row reference (arms the cap)
    const bool   armed = nv::detail::gemv16_smem_cap_cached(&cap);
    p14_flag(nv::kB16GemvDisableEnv, false);
    const bool wok = graph_run(enc(warm), &ws, &wce);
    p14_flag(nv::kB16GemvDisableEnv, true);
    const bool rok = graph_run(enc(warm_rb), &rs, &rce);
    p14_flag(nv::kB16GemvDisableEnv, false);
    check(cok && !armed_cold && us.ok() && armed && all_same(cold, ref) && guards(cold) && guards(ref),
          "P14b cold-cap CUDA Graph capture with 8-row slicing (gemv R=16 n=4096, fused swiglu R=16, multi [4096, 512, "
          "512] R=16): OK (%s / %s), cap NOT armed inside=%d, BITWISE == uncaptured STATOR_NO_V11_B16_GEMV=1 run=%d "
          "(armed after=%d, cap=%u B)",
          cudaGetErrorName(cce), cs.message.c_str(), int(!armed_cold), int(all_same(cold, ref)), int(armed), cap);
    check(wok && rok && all_same(warm, ref) && all_same(warm_rb, ref) && guards(warm) && guards(warm_rb),
          "P14b warm-cap captures (slicing on=%d, STATOR_NO_V11_B16_GEMV=1=%d) BITWISE == uncaptured reference (%s / "
          "%s)",
          int(all_same(warm, ref)), int(all_same(warm_rb, ref)), cudaGetErrorName(wce), cudaGetErrorName(rce));
}

// (c) nvfp4_moe_mma rows <= 32 (tile_m = 4): vec16 grouped Warp-GEMV + small-row shared-expert shortcuts vs
// STATOR_NO_V11_GROUPED_V16=1, both vs nvfp4_moe_exact_chunked (P7 tolerance, routing BITWISE, HcWrite BITWISE);
// fused NVFP4 shared expert (rows <= 16) sh_g / sh_u / sh_h BITWISE == the rollback's gemv + gemv + swiglu.
void p14_grouped_v16(uint32_t trials) {
    struct C {
        uint32_t R, E, topk, D, I, Is;
        bool     nvsh;
    };
    static const C kC[] = {
        {8u, 16u, 8u, 2048u, 512u, 512u, true},  // Qwen4 dims: pair router + fused shared (R = 8), L = 32 / 16
        {16u, 16u, 8u, 2048u, 512u, 512u, true}, // fused shared (R = 16, sliced swiglu), 2 tiles / hot expert
        {12u, 8u, 2u, 2112u, 64u, 64u, false},   // gate_up K = 2112 > 2048 (__ldg), down K = 64 (L = 2)
        {24u, 16u, 4u, 128u, 192u, 64u, true},   // gate_up L = 4, down K = 192 (L = 4, 6 chunks: uneven lanes)
        {32u, 32u, 8u, 64u, 64u, 64u, false},    // L = 2 both, 8 pairs / row group
        {9u, 8u, 4u, 512u, 256u, 128u, true},    // gate_up L = 16, down L = 8
    };
    const uint32_t n_cases = uint32_t(sizeof(kC) / sizeof(kC[0]));
    for (uint32_t ci = 0u; ci < n_cases + trials; ++ci) {
        C c{};
        if (ci < n_cases) {
            c = kC[ci];
        } else {
            c = {g_rng.range(8u, 32u), 16u, g_rng.range(1u, 8u), g_rng.pick(kDI), g_rng.pick(kDI), g_rng.pick(kIs),
                 g_rng.below(2u) == 0u};
        }
        const QMoe m   = make_qmoe(c.E, c.topk, c.D, c.I, c.Is, ci == 4u ? Router::Zero : Router::Normal);
        const ShQ  sgq = make_shq(c.nvsh ? QuantKind::NVFP4_G16 : QuantKind::None, c.Is, c.D, 2.0f / std::sqrt(float(c.D)));
        const ShQ  suq = make_shq(c.nvsh ? QuantKind::NVFP4_G16 : QuantKind::None, c.Is, c.D, 2.0f / std::sqrt(float(c.D)));
        const auto bind = [&](nv::Nvfp4MoeLayerArgs& a) {
            if (c.nvsh) {
                a.w_sh_gate     = sgq.w;
                a.w_sh_up       = suq.w;
                a.sh_gate_quant = sgq.q;
                a.sh_up_quant   = suq.q;
                a.sh_gate_aux1  = sgq.aux1;
                a.sh_gate_aux2  = sgq.aux2;
                a.sh_up_aux1    = suq.aux1;
                a.sh_up_aux2    = suq.aux2;
            }
        };
        const std::string nm = fmt("P14c[%u] rows=%u E=%u k=%u D=%u I=%u Is=%u shared=%s", ci, c.R, c.E, c.topk, c.D,
                                   c.I, c.Is, c.nvsh ? "nvfp4" : "bf16");
        Act act   = make_act(c.R, c.D);
        Scr Sr    = make_scr(m, c.R);
        Buf o_ref = make_buf(uint64_t(c.R) * c.D * 2u), h_ref = upload(act.hc0);
        nv::Nvfp4MoeLayerArgs ar =
            layer_args(m, Sr, act.xb.view(), o_ref.view(), h_ref.view(), act.injb.view(), c.R, true, false);
        bind(ar);
        const Status es = run_exact(ar, true);
        if (!check(es.ok(), "%s: exact_chunked reference (%s)", nm.c_str(), es.message.c_str())) {
            continue;
        }
        Scr S[2] = {make_scr(m, c.R), make_scr(m, c.R)};
        Buf o[2] = {make_buf(uint64_t(c.R) * c.D * 2u), make_buf(uint64_t(c.R) * c.D * 2u)};
        Buf h[2] = {upload(act.hc0), upload(act.hc0)};
        for (uint32_t v = 0u; v < 2u; ++v) { // 0: v0.11.0 default, 1: STATOR_NO_V11_GROUPED_V16=1
            const char* pn = v == 0u ? "vec16" : "rollback";
            Buf         ws = make_buf(nv::nvfp4_group_ws_bytes(c.R, c.topk, c.E));
            nv::Nvfp4MoeLayerArgs a =
                layer_args(m, S[v], act.xb.view(), o[v].view(), h[v].view(), act.injb.view(), c.R, true, false);
            bind(a);
            p14_flag(nv::kGroupedV16DisableEnv, v == 1u);
            Status     e;
            const bool took = run_mma(a, ws, &e);
            p14_flag(nv::kGroupedV16DisableEnv, false);
            if (!check(took && e.ok(), "%s [%s]: nvfp4_moe_mma taken (%s)", nm.c_str(), pn, e.message.c_str())) {
                continue;
            }
            const uint16_t* ga = o[v].as<uint16_t>();
            const uint16_t* gb = o_ref.as<uint16_t>();
            tol(nm + " [" + pn + "] out vs exact_chunked",
                measure(size_t(c.R) * c.D, [&](size_t i) { return double(bf2f(ga[i])); },
                        [&](size_t i) { return double(bf2f(gb[i])); }),
                2e-2, 4e-3);
            const bool lg  = same(S[v].logits, Sr.logits, uint64_t(c.R) * c.E * 2u);
            const bool ids = same(S[v].ids, Sr.ids, uint64_t(c.R) * c.topk * 4u);
            const bool wt  = same(S[v].weights, Sr.weights, uint64_t(c.R) * c.topk * 2u);
            const bool sg  = same(S[v].shgate, Sr.shgate, uint64_t(c.R) * 2u);
            const bool hcw = hc_write_matches(act.hc0, o[v], act.injb, h[v], c.R, c.D);
            check(lg && ids && wt && sg && hcw && guards_ok(o[v]) && guards_ok(h[v]) && guards_ok(ws) &&
                      scr_guards_ok(S[v]),
                  "%s [%s]: logits=%d ids=%d weights=%d sh_gate=%d BITWISE == exact, HcWrite=%d, canaries intact",
                  nm.c_str(), pn, int(lg), int(ids), int(wt), int(sg), int(hcw));
        }
        const uint64_t sb = uint64_t(c.R) * c.Is * 2u;
        const bool     shb = same(S[0].shg, S[1].shg, sb) && same(S[0].shu, S[1].shu, sb) && same(S[0].shh, S[1].shh, sb);
        if (c.nvsh) { // BF16 shared experts run the identical (cuBLASLt) sequence either way: nothing to prove
            check(shb, "%s: sh_g / sh_u / sh_h BITWISE between vec16 (%s) and STATOR_NO_V11_GROUPED_V16=1", nm.c_str(),
                  c.R <= nv::kNvfp4GemvMaxRows ? "fused nvfp4_swiglu_gemv_exact" : "same sequence");
        }
        const uint16_t* a0 = o[0].as<uint16_t>();
        const uint16_t* a1 = o[1].as<uint16_t>();
        tol(nm + " out vec16 vs rollback", measure(size_t(c.R) * c.D, [&](size_t i) { return double(bf2f(a0[i])); },
                                                   [&](size_t i) { return double(bf2f(a1[i])); }),
            2e-2, 4e-3);
    }
}

// (d) rows == 1 MoE tuning. D = 256 (routed-down lane tuning inactive): STATOR_NO_V11_R1_MOE_TUNING on vs off BITWISE
// (out, hc_x, h, y_experts) with the union scratch untouched when on and written when off; legacy kernels
// (STATOR_NO_V09_NVFP4_VEC16=1) keep moe_union. Qwen4 D = 2048 / I = 512 (8-lane down): on vs off within tolerance and
// G0 (R = 1..4 rows BITWISE == 1-row calls) with the tuning on.
void p14_r1_moe() {
    const auto r1_case = [&](const QMoe& m, bool vec16_off, const char* tag) {
        Act  act = make_act(1u, m.D);
        Scr  S[2] = {make_scr(m, 1u), make_scr(m, 1u)};
        Buf  o[2] = {make_buf(uint64_t(m.D) * 2u), make_buf(uint64_t(m.D) * 2u)};
        Buf  h[2] = {upload(act.hc0), upload(act.hc0)};
        bool ok[2] = {false, false};
        if (vec16_off) {
            setenv(nv::kVec16DisableEnv, "1", 1);
        }
        for (uint32_t v = 0u; v < 2u; ++v) { // 0: tuning on, 1: STATOR_NO_V11_R1_MOE_TUNING=1
            fill(S[v].uids, 0x5Cu);
            fill(S[v].ucnt, 0x5Cu);
            p14_flag(nv::kR1MoeTuningDisableEnv, v == 1u);
            ok[v] = run_exact(layer_args(m, S[v], act.xb.view(), o[v].view(), h[v].view(), act.injb.view(), 1u, true,
                                         false),
                              false)
                        .ok();
            p14_flag(nv::kR1MoeTuningDisableEnv, false);
        }
        if (vec16_off) {
            unsetenv(nv::kVec16DisableEnv);
        }
        const uint64_t P   = m.topk;
        const bool     eq  = same(o[0], o[1], uint64_t(m.D) * 2u) && same(h[0], h[1], uint64_t(kHc) * m.D * 2u) &&
                        same(S[0].h, S[1].h, P * m.I * 2u) && same(S[0].ye, S[1].ye, P * m.D * 2u);
        const bool skip_on  = all_bytes(S[0].uids, 0x5Cu) && all_bytes(S[0].ucnt, 0x5Cu);
        const bool used_off = !all_bytes(S[1].ucnt, 0x5Cu);
        const bool exp_skip = !vec16_off; // the skip needs the vec16 routed-expert kernels
        check(ok[0] && ok[1] && eq && (skip_on == exp_skip) && used_off && scr_guards_ok(S[0]) && scr_guards_ok(S[1]) &&
                  guards_ok(o[0]) && guards_ok(h[0]),
              "P14d R=1 %s E=%u k=%u D=%u I=%u: tuning on BITWISE == STATOR_NO_V11_R1_MOE_TUNING=1 (out / hc_x / h / "
              "y_experts=%d), union scratch untouched when on=%d (expected %d), written when off=%d",
              tag, m.E, m.topk, m.D, m.I, int(eq), int(skip_on), int(exp_skip), int(used_off));
    };
    for (const uint32_t topk : {1u, 2u, 4u}) {
        const QMoe m = make_qmoe(8u, topk, 256u, 256u, 128u, Router::Normal);
        r1_case(m, false, "D=256 (down L tuning inactive)");
    }
    {
        const QMoe m = make_qmoe(8u, 4u, 256u, 128u, 64u, Router::Zero);
        r1_case(m, false, "skewed router");
        r1_case(m, true, "[STATOR_NO_V09_NVFP4_VEC16=1, legacy kernels keep moe_union]");
    }
    // Qwen4 dims: down lanes 8 (tuned) vs 16 (rollback): equally accurate, different reduction tree.
    {
        const QMoe m  = make_qmoe(16u, 8u, 2048u, 512u, 512u, Router::Normal);
        const uint32_t Rm = 4u;
        Act        act = make_act(Rm, m.D);
        Scr        Sa = make_scr(m, Rm), Sb = make_scr(m, Rm);
        Buf        oa = make_buf(uint64_t(Rm) * m.D * 2u), ob = make_buf(uint64_t(Rm) * m.D * 2u);
        Buf        ha = upload(act.hc0), hb = upload(act.hc0);
        const Status sa =
            run_exact(layer_args(m, Sa, act.xb.view(), oa.view(), ha.view(), act.injb.view(), Rm, true, false), false);
        p14_flag(nv::kR1MoeTuningDisableEnv, true);
        const Status sb =
            run_exact(layer_args(m, Sb, act.xb.view(), ob.view(), hb.view(), act.injb.view(), Rm, true, false), false);
        p14_flag(nv::kR1MoeTuningDisableEnv, false);
        const uint16_t* pa = oa.as<uint16_t>();
        const uint16_t* pb = ob.as<uint16_t>();
        check(sa.ok() && sb.ok() && same(Sa.ids, Sb.ids, uint64_t(Rm) * m.topk * 4u),
              "P14d D=2048 I=512 R=%u: launches OK, routing identical (%s / %s)", Rm, sa.message.c_str(),
              sb.message.c_str());
        tol("P14d D=2048 I=512 R=4 out: 8-lane down (tuned) vs 16-lane down (STATOR_NO_V11_R1_MOE_TUNING=1)",
            measure(size_t(Rm) * m.D, [&](size_t i) { return double(bf2f(pa[i])); },
                    [&](size_t i) { return double(bf2f(pb[i])); }),
            2e-2, 4e-3);
        // G0 with the tuning on: every row of the 4-row call == its 1-row call (direct-slot path) BITWISE.
        Scr  S1  = make_scr(m, 1u);
        Buf  o1  = make_buf(uint64_t(Rm) * m.D * 2u), h1 = upload(act.hc0);
        bool ok1 = true;
        for (uint32_t r = 0; r < Rm; ++r) {
            ok1 = ok1 && run_exact(layer_args(m, S1, act.xb.at(uint64_t(r) * m.D * 2u, uint64_t(m.D) * 2u),
                                              o1.at(uint64_t(r) * m.D * 2u, uint64_t(m.D) * 2u),
                                              h1.at(uint64_t(r) * kHc * m.D * 2u, uint64_t(kHc) * m.D * 2u),
                                              act.injb.at(uint64_t(r) * kHc * 2u, uint64_t(kHc) * 2u), 1u, true, false),
                                   false)
                             .ok();
        }
        check(ok1 && same(o1, oa, uint64_t(Rm) * m.D * 2u) && same(h1, ha, uint64_t(Rm) * kHc * m.D * 2u) &&
                  guards_ok(o1) && guards_ok(h1) && scr_guards_ok(S1),
              "P14d D=2048 I=512: G0 with tuning on (rows == 1 direct slots + 8-lane down): R=4 rows BITWISE == four "
              "1-row calls (out, hc_x)");
    }
}

// (e) W4A8 MoE MMA (rows > 32, STATOR_NO_V10_MOE_W4A8 unset): rcp scaling (default) vs STATOR_NO_V11_W4A8_FAST=1
// fdiv scaling: near-identical (only rare 1-ulp E4M3 rounding flips), both W4A8-accurate vs exact_chunked (info),
// routing BITWISE.
void p14_w4a8_fast(uint32_t trials) {
    struct C {
        uint32_t R, E, topk, D, I;
    };
    static const C kC[] = {{64u, 16u, 4u, 128u, 128u}, {200u, 32u, 8u, 256u, 192u}, {1056u, 8u, 2u, 128u, 64u}};
    const char*       prev_w4a8 = std::getenv("STATOR_NO_V10_MOE_W4A8"); // W4A8 must be ON here; restored below
    const bool        had_w4a8  = prev_w4a8 != nullptr;
    const std::string sav_w4a8  = had_w4a8 ? std::string(prev_w4a8) : std::string();
    unsetenv("STATOR_NO_V10_MOE_W4A8");
    const char*       prev_rtc  = std::getenv("STATOR_NO_V15_ROUTER_TC");
    const bool        had_rtc   = prev_rtc != nullptr;
    const std::string sav_rtc   = had_rtc ? std::string(prev_rtc) : std::string();
    setenv("STATOR_NO_V15_ROUTER_TC", "1", 1);
    struct Restore {
        bool        had;
        std::string val;
        bool        had_r;
        std::string val_r;
        ~Restore() {
            if (had) {
                setenv("STATOR_NO_V10_MOE_W4A8", val.c_str(), 1);
            } else {
                unsetenv("STATOR_NO_V10_MOE_W4A8");
            }
            if (had_r) {
                setenv("STATOR_NO_V15_ROUTER_TC", val_r.c_str(), 1);
            } else {
                unsetenv("STATOR_NO_V15_ROUTER_TC");
            }
        }
    } restore{had_w4a8, sav_w4a8, had_rtc, sav_rtc};
    for (uint32_t ci = 0u; ci < 3u; ++ci) {
        const C& c = kC[ci];
        if (ci == 2u && trials < 2u) {
            continue;
        }
        const QMoe        m  = make_qmoe(c.E, c.topk, c.D, c.I, 64u, Router::Normal);
        const std::string nm = fmt("P14e W4A8 rows=%u (bm=%u) E=%u k=%u D=%u I=%u", c.R, nv::nvfp4_moe_tile_m(c.R),
                                   c.E, c.topk, c.D, c.I);
        Act act   = make_act(c.R, c.D);
        Scr Sr    = make_scr(m, c.R);
        Buf o_ref = make_buf(uint64_t(c.R) * c.D * 2u), h_ref = upload(act.hc0);
        const Status es =
            run_exact(layer_args(m, Sr, act.xb.view(), o_ref.view(), h_ref.view(), act.injb.view(), c.R, false, false),
                      true);
        Scr  S[2] = {make_scr(m, c.R), make_scr(m, c.R)};
        Buf  o[2] = {make_buf(uint64_t(c.R) * c.D * 2u), make_buf(uint64_t(c.R) * c.D * 2u)};
        Buf  h[2] = {upload(act.hc0), upload(act.hc0)};
        bool took[2] = {false, false};
        for (uint32_t v = 0u; v < 2u; ++v) { // 0: rcp (default), 1: STATOR_NO_V11_W4A8_FAST=1 (fdiv)
            Buf ws = make_buf(nv::nvfp4_group_ws_bytes(c.R, c.topk, c.E));
            p14_flag(nv::kW4a8FastDisableEnv, v == 1u);
            Status e;
            took[v] = run_mma(layer_args(m, S[v], act.xb.view(), o[v].view(), h[v].view(), act.injb.view(), c.R, false,
                                         false),
                              ws, &e) &&
                      e.ok() && guards_ok(ws);
            p14_flag(nv::kW4a8FastDisableEnv, false);
        }
        if (!check(es.ok() && took[0] && took[1] && same(S[0].ids, Sr.ids, uint64_t(c.R) * c.topk * 4u) &&
                       same(S[1].ids, Sr.ids, uint64_t(c.R) * c.topk * 4u) && guards_ok(o[0]) && guards_ok(o[1]),
                   "%s: exact reference + both W4A8 variants taken, routing BITWISE, canaries intact", nm.c_str())) {
            continue;
        }
        const uint16_t* a0 = o[0].as<uint16_t>();
        const uint16_t* a1 = o[1].as<uint16_t>();
        const uint16_t* rf = o_ref.as<uint16_t>();
        const size_t    nn = size_t(c.R) * c.D;
        tol(nm + " out: rcp scaling vs STATOR_NO_V11_W4A8_FAST=1 (fdiv)",
            measure(nn, [&](size_t i) { return double(bf2f(a0[i])); }, [&](size_t i) { return double(bf2f(a1[i])); }),
            2e-2, 1e-3);
        tol(nm + " out (rcp) vs exact_chunked [W4A8 quantisation error: sanity bound, rel_l2 info]",
            measure(nn, [&](size_t i) { return double(bf2f(a0[i])); }, [&](size_t i) { return double(bf2f(rf[i])); }),
            1.0, -1.0);
    }
}

// (f) `LOCAL: 0` runtime evidence: every vec16 exact instantiation (incl. the v0.11.0 <8, true> slices and the
// rows == 1 direct-slot MoE kernels) and the v0.11.0 grouped / W4A8 MMA kernels have localSizeBytes == 0.
void p14_local() {
    uint32_t     mx_e = 0xFFFFFFFFu, n_e = 0u, mx_m = 0xFFFFFFFFu, n_m = 0u;
    const Status se = nv::detail::nvfp4_exact_v11_local_bytes_for_test(&mx_e, &n_e);
    const Status sm = nv::detail::nvfp4_mma_v11_local_bytes_for_test(&mx_m, &n_m);
    check(se.ok() && n_e == 15u && mx_e == 0u,
          "P14f qw4_nvfp4_exact.cu vec16 kernels (%u inspected): max localSizeBytes = %u (LOCAL: 0) (%s)", n_e, mx_e,
          se.message.c_str());
    check(sm.ok() && n_m == 8u && mx_m == 0u,
          "P14f qw4_nvfp4_mma.cu grouped vec16 / W4A8 / grouped v0.10 kernels (%u inspected): max localSizeBytes = %u "
          "(LOCAL: 0) (%s)",
          n_m, mx_m, sm.message.c_str());
}

void prop_v11(uint32_t trials) {
    section("P14 v0.11.0 B16 slicing / grouped vec16 / rows == 1 MoE tuning / W4A8 fast / LOCAL: 0");
    begin_property(14);
    p14_flags_live();
    p14_local();
    // v0.12.0: pin STATOR_NO_V12_B16_SINGLE_READ=1 so P14a / P14b keep testing (and graph-capturing) the v0.11.0
    // slicing path, which is now the single-read rollback (P15 covers the single-read kernels).
    p14_flag(nv::kB16SingleReadDisableEnv, true);
    p14_b16_gemv();
    p14_capture();
    p14_flag(nv::kB16SingleReadDisableEnv, false);
    p14_grouped_v16(trials);
    p14_r1_moe();
    p14_w4a8_fast(trials);
}

// =================================================================================================================
// P15: v0.12.0 (single-weight-read 9..16-row vec16 GEMV / SwiGLU, routed gate_up L = 32, BF16 GEMV fast path)
// =================================================================================================================
// The four 9..16-row variants that must agree BITWISE: 0 = v0.12.0 default (single read), 1 =
// STATOR_NO_V12_B16_SINGLE_READ=1 (v0.11.0 8-row slices), 2 = + STATOR_NO_V11_B16_GEMV=1 (one <16, false> launch),
// 3 = STATOR_NO_V11_B16_GEMV=1 alone (single read takes precedence).
constexpr uint32_t kP15Variants = 4u;

void p15_variant(uint32_t v) {
    p14_flag(nv::kB16SingleReadDisableEnv, v == 1u || v == 2u);
    p14_flag(nv::kB16GemvDisableEnv, v == 2u || v == 3u);
}

// (0) Every v0.12.0 flag is re-read on every call (live toggles, accepted spellings), never cached; geometry helpers.
void p15_flags_live() {
    struct F {
        const char* env;
        bool (*fn)();
    };
    const F kFlags[] = {{nv::kB16SingleReadDisableEnv, nv::b16_single_read_enabled},
                        {nv::kMoeGuL32DisableEnv, nv::moe_gu_l32_enabled},
                        {nv::kBf16GemvFastDisableEnv, nv::bf16_gemv_fast_enabled}};
    for (const F& f : kFlags) {
        unsetenv(f.env);
        const bool e0  = f.fn();
        bool       off = true, on = true;
        for (const char* v : {"1", "true", "TRUE", "yes", "on", "ON"}) {
            setenv(f.env, v, 1);
            off = off && !f.fn();
        }
        for (const char* v : {"0", "", "false", "off", "no"}) {
            setenv(f.env, v, 1);
            on = on && f.fn();
        }
        unsetenv(f.env);
        const bool e1 = f.fn();
        check(e0 && off && on && e1,
              "P15 %s: unset=enabled(%d) 1/true/TRUE/yes/on/ON=disabled(%d) 0/''/false/off/no=enabled(%d) unset "
              "again=enabled(%d) (re-read on every call)",
              f.env, int(e0), int(off), int(on), int(e1));
    }
    namespace d = nv::detail;
    check(d::nvfp4_v16_moe_gate_up_lanes(512u, 2048u, true) == 32u &&
              d::nvfp4_v16_moe_gate_up_lanes(512u, 2048u, false) == 64u &&
              d::nvfp4_v16_moe_gate_up_lanes(256u, 256u, true) == d::nvfp4_v16_lanes(256u, 256u) &&
              d::nvfp4_v16_moe_gate_up_lanes(1024u, 2048u, true) == d::nvfp4_v16_lanes(1024u, 2048u) &&
              d::nvfp4_b16_single_read_lanes_ok(2u) && d::nvfp4_b16_single_read_lanes_ok(32u) &&
              d::nvfp4_b16_single_read_lanes_ok(64u) && !d::nvfp4_b16_single_read_lanes_ok(128u) &&
              !d::nvfp4_b16_single_read_lanes_ok(256u) && d::kNvfp4B16SmemBytes == 32768u,
          "P15 geometry: routed gate_up lanes (512, 2048) = 32 tuned / 64 rollback, unchanged elsewhere; single read for "
          "L <= 64 only; b16 staging = 32 KiB (no opt-in)");
}

// (a) `LOCAL: 0` runtime evidence for every v0.12.0 kernel instantiation.
void p15_local() {
    uint32_t     mx_e = 0xFFFFFFFFu, n_e = 0u, mx_b = 0xFFFFFFFFu, n_b = 0u;
    const Status se = nv::detail::nvfp4_exact_v12_local_bytes_for_test(&mx_e, &n_e);
    const Status sb = nv::detail::bf16_gemv_v12_local_bytes_for_test(&mx_b, &n_b);
    check(se.ok() && n_e == 4u && mx_e == 0u,
          "P15a qw4_nvfp4_{gemv,swiglu}_v16_b16<16, true|false> (%u inspected): max localSizeBytes = %u (LOCAL: 0) (%s)",
          n_e, mx_e, se.message.c_str());
    check(sb.ok() && n_b == 4u && mx_b == 0u,
          "P15a qw4_bf16_gemv_fast<1|2|4|8> (%u inspected): max localSizeBytes = %u (LOCAL: 0) (%s)", n_b, mx_b,
          sb.message.c_str());
}

// (b) nvfp4_gemv_exact R = 9..16: single read BITWISE == 1-row calls (G0) and == every rollback variant (BF16 / F32,
// padded y stride, 16-byte / 4-byte aligned x rows, +0 / +4 / +8 byte x base).
void p15_b16_gemv(uint32_t trials) {
    struct Shape {
        uint32_t n, k;
    };
    static const Shape kS[] = {
        {64u, 64u},    // L = 2
        {136u, 192u},  // L = 4 (6 chunks: uneven lanes)
        {8192u, 256u}, // L = 8
        {2048u, 512u}, // L = 16
        {4096u, 2048u}, // L = 32, 2 full tiles
        {300u, 1984u}, // L = 32, partial second tile (62 chunks)
        {9u, 1024u},   // L = 32, 1 tile
        {520u, 2048u}, // L = 32 (n > 512)
        {512u, 2048u}, // L = 64, one 64-chunk block
        {512u, 3072u}, // L = 64, partial second block (96 chunks)
        {33u, 2048u},  // L = 64, tail row groups
        {100u, 4096u}, // L = 128: v0.11.0 fallback
        {256u, 8192u}, // L = 256: v0.11.0 fallback
    };
    const uint32_t n_shapes = uint32_t(sizeof(kS) / sizeof(kS[0]));
    for (uint32_t t = 0u; t < n_shapes + trials; ++t) {
        const bool     fixed = t < n_shapes;
        const uint32_t n     = fixed ? kS[t].n : g_rng.range(1u, 700u);
        const uint32_t k     = fixed ? kS[t].k : 64u * g_rng.range(1u, 72u);
        const uint32_t xs    = (t % 3u) == 1u ? k + 2u * g_rng.range(1u, 3u) : k + 8u * g_rng.below(2u);
        const uint32_t off   = 4u * (t % 3u);
        const bool     f32   = (t & 1u) == 1u;
        const uint32_t ys    = n + ((t % 4u) < 2u ? 3u : 0u);
        const uint32_t eb    = f32 ? 4u : 2u;
        const NvMat    m     = make_nvmat(n, k, 0u, 0u);
        const XAct     x     = make_xact(k, xs, off);
        Buf            y1    = make_buf((uint64_t(kP13Rows - 1u) * ys + n) * eb);
        bool           ok1   = true;
        for (uint32_t r = 0u; r < kP13Rows; ++r) {
            nv::Nvfp4GemvArgs a = p13_gemv(m, x.rows(r, 1u), y1.at(uint64_t(r) * ys * eb, uint64_t(n) * eb), 1u, n, k, 0u);
            a.out_f32           = f32;
            ok1                 = ok1 && p13_run_gemv(a).ok();
        }
        bool     g0 = ok1, rb = ok1;
        uint32_t bad_g0 = 0u, bad_rb = 0u;
        for (uint32_t R = QW4_MAX_ROWS + 1u; R <= kP13Rows; ++R) {
            const uint64_t bytes = (uint64_t(R - 1u) * ys + n) * eb;
            Buf            yv[kP15Variants];
            bool           ok = true;
            for (uint32_t v = 0u; v < kP15Variants; ++v) {
                yv[v] = make_buf(bytes);
                fill(yv[v], 0x3Cu);
                nv::Nvfp4GemvArgs a = p13_gemv(m, x.rows(0u, R), yv[v].view(), R, n, k, x.xs);
                a.y_stride          = ys;
                a.out_f32           = f32;
                p15_variant(v);
                ok = p13_run_gemv(a).ok() && ok;
                p15_variant(0u);
                ok = ok && guards_ok(yv[v]) && (v == 0u || same(yv[0], yv[v], bytes));
            }
            bool rows_eq = true;
            for (uint32_t r = 0u; r < R; ++r) {
                rows_eq = rows_eq && same_host(yv[0].as<uint8_t>() + uint64_t(r) * ys * eb,
                                               y1.as<uint8_t>() + uint64_t(r) * ys * eb, size_t(n) * eb);
            }
            if (!ok && bad_rb == 0u) {
                bad_rb = R;
            }
            if (!rows_eq && bad_g0 == 0u) {
                bad_g0 = R;
            }
            rb = rb && ok;
            g0 = g0 && rows_eq;
        }
        check(g0 && rb && guards_ok(y1),
              "P15b[%u] n=%u k=%u L=%u (%s) %s xs=%u x+%uB ys=%u: R=9..16 BITWISE == 1-row calls (first failing R=%u) "
              "AND == every rollback variant (first failing R=%u)",
              t, n, k, nv::detail::nvfp4_v16_lanes(n, k),
              nv::detail::nvfp4_b16_single_read_lanes_ok(nv::detail::nvfp4_v16_lanes(n, k)) ? "single read"
                                                                                           : "v0.11.0 fallback",
              f32 ? "F32" : "BF16", xs, off, ys, bad_g0, bad_rb);
    }
}

// (c) Fused HcWrite (padded y / hc_x / hc_inj strides): single read BITWISE == 1-row calls and every rollback variant.
void p15_b16_hc_fuse() {
    struct Shape {
        uint32_t n, k;
    };
    static const Shape kS[] = {{136u, 256u}, {2048u, 512u}, {512u, 2048u}}; // L = 8 / 16 / 64
    for (const Shape& c : kS) {
        const uint32_t n = c.n, k = c.k, hcn = 5u, xs = k + 6u, ys = n + 5u, hs = hcn * n + 4u, is = hcn + 2u;
        const NvMat    m = make_nvmat(n, k, 0u, 0u);
        const XAct     x = make_xact(k, xs, 4u);
        const uint64_t hc_elems  = uint64_t(kP13Rows - 1u) * hs + uint64_t(hcn) * n;
        const uint64_t inj_elems = uint64_t(kP13Rows - 1u) * is + hcn;
        const uint64_t y_elems   = uint64_t(kP13Rows - 1u) * ys + n;
        const std::vector<uint16_t> hc0  = rand_bf16(size_t(hc_elems), -2.0f, 2.0f);
        const std::vector<uint16_t> injh = rand_bf16(size_t(inj_elems), 0.0f, 2.0f);
        Buf                         inj  = upload(injh);
        const auto                  run  = [&](const Buf& yb, const Buf& hb, uint32_t r0, uint32_t rows) {
            nv::Nvfp4GemvArgs a = p13_gemv(m, x.rows(r0, rows), yb.at(uint64_t(r0) * ys * 2u, (uint64_t(rows - 1u) * ys + n) * 2u),
                                           rows, n, k, xs);
            a.y_stride      = ys;
            a.hc_x          = hb.at(uint64_t(r0) * hs * 2u, (uint64_t(rows - 1u) * hs + uint64_t(hcn) * n) * 2u);
            a.hc_inj        = inj.at(uint64_t(r0) * is * 2u, (uint64_t(rows - 1u) * is + hcn) * 2u);
            a.hc_fuse       = true;
            a.hc_count      = hcn;
            a.hc_row_stride = hs;
            a.inj_stride    = is;
            return p13_run_gemv(a);
        };
        Buf  y1 = make_buf(y_elems * 2u), h1 = upload(hc0);
        bool ok = true;
        for (uint32_t r = 0u; r < kP13Rows; ++r) {
            ok = run(y1, h1, r, 1u).ok() && ok;
        }
        for (const uint32_t R : {9u, 13u, 16u}) {
            const uint64_t ybytes = (uint64_t(R - 1u) * ys + n) * 2u;
            Buf            yv[kP15Variants], hv[kP15Variants];
            for (uint32_t v = 0u; v < kP15Variants; ++v) {
                yv[v] = make_buf(y_elems * 2u);
                hv[v] = upload(hc0);
                p15_variant(v);
                ok = run(yv[v], hv[v], 0u, R).ok() && ok;
                p15_variant(0u);
                ok = ok && guards_ok(yv[v]) && guards_ok(hv[v]) &&
                     (v == 0u || (same(yv[0], yv[v], ybytes) && same(hv[0], hv[v], hc_elems * 2u)));
            }
            for (uint32_t r = 0u; r < R; ++r) {
                ok = ok &&
                     same_host(yv[0].as<uint8_t>() + uint64_t(r) * ys * 2u, y1.as<uint8_t>() + uint64_t(r) * ys * 2u,
                               size_t(n) * 2u) &&
                     same_host(hv[0].as<uint8_t>() + uint64_t(r) * hs * 2u, h1.as<uint8_t>() + uint64_t(r) * hs * 2u,
                               size_t(hcn) * n * 2u);
            }
        }
        check(ok && guards_ok(y1) && guards_ok(h1) && guards_ok(inj),
              "P15c hc_fuse n=%u k=%u L=%u hc_count=%u ys=%u hs=%u is=%u: R=9/13/16 y / hc_x BITWISE == 1-row calls AND "
              "== every rollback variant",
              n, k, nv::detail::nvfp4_v16_lanes(n, k), hcn, ys, hs, is);
    }
}

// (d) Multi-GEMV: all-single-read (QKV 32 / 64 / 64, 4-way at K = 3072) and split single-read + L = 128 partitions:
// R = 9..16 BITWISE == per-projection 1-row nvfp4_gemv_exact calls and == every rollback variant.
void p15_b16_multi() {
    struct Case {
        uint32_t              k;
        std::vector<uint32_t> ns;
    };
    const Case kC[] = {{2048u, {4096u, 512u, 512u}}, {3072u, {1024u, 512u, 100u, 2048u}}, {4096u, {2048u, 256u, 640u}}};
    for (const Case& c : kC) {
        std::vector<NvMat> mats;
        for (uint32_t v : c.ns) {
            mats.push_back(make_nvmat(v, c.k, 0u, 0u));
        }
        const XAct       x = make_xact(c.k, c.k + 2u, 0u);
        std::vector<Buf> y1;
        bool             ok = true;
        for (size_t i = 0; i < c.ns.size(); ++i) {
            y1.push_back(make_buf(uint64_t(kP13Rows) * c.ns[i] * 2u));
            for (uint32_t r = 0u; r < kP13Rows; ++r) {
                ok = p13_run_gemv(p13_gemv(mats[i], x.rows(r, 1u), y1[i].at(uint64_t(r) * c.ns[i] * 2u, uint64_t(c.ns[i]) * 2u),
                                           1u, c.ns[i], c.k, 0u))
                         .ok() &&
                     ok;
            }
        }
        uint32_t bad = 0u;
        for (uint32_t R = QW4_MAX_ROWS + 1u; R <= kP13Rows; ++R) {
            std::vector<Buf> yv[kP15Variants];
            bool             okR = true;
            for (uint32_t v = 0u; v < kP15Variants; ++v) {
                nv::Nvfp4MultiGemvArgs a{};
                a.x        = x.rows(0u, R);
                a.rows     = R;
                a.k        = c.k;
                a.x_stride = x.xs;
                for (size_t i = 0; i < c.ns.size(); ++i) {
                    yv[v].push_back(make_buf(uint64_t(R) * c.ns[i] * 2u));
                    a.add(mats[i].w, mats[i].sb, mats[i].st, yv[v][i].view(), c.ns[i], 0u, mats[i].ts);
                }
                p15_variant(v);
                okR = run_frame([&](CudaStream& s) { return nv::nvfp4_gemv_multi_exact(s, a); }).ok() && okR;
                p15_variant(0u);
                for (size_t i = 0; i < c.ns.size() && okR; ++i) {
                    okR = guards_ok(yv[v][i]) && same(yv[v][i], y1[i], uint64_t(R) * c.ns[i] * 2u);
                }
            }
            if (!okR && bad == 0u) {
                bad = R;
            }
            ok = ok && okR;
        }
        std::string geo;
        for (uint32_t v : c.ns) {
            geo += fmt("%u(L%u) ", v, nv::detail::nvfp4_v16_lanes(v, c.k));
        }
        check(ok, "P15d multi k=%u [%s]: R=9..16 BITWISE == per-projection 1-row calls under every variant (first "
                  "failing R=%u)",
              c.k, geo.c_str(), bad);
    }
}

// (e) Fused shared-expert SwiGLU: R = 9..16 g / u / h BITWISE == fused 1-row calls and == every rollback variant.
void p15_b16_swiglu() {
    struct Shape {
        uint32_t n, k;
    };
    static const Shape kS[] = {{512u, 2048u}, {64u, 3072u}, {2048u, 2048u}, {100u, 512u}, {1000u, 64u}, {256u, 8192u}};
    for (const Shape& c : kS) {
        const uint32_t n = c.n, k = c.k;
        const NvMat    g = make_nvmat(n, k, 0u, 0u), u = make_nvmat(n, k, 0u, 0u);
        const XAct     x  = make_xact(k, k + 2u, 4u);
        const auto     sw = [&](uint32_t r0, uint32_t rows, const Buf& bg, const Buf& bu, const Buf& bh) {
            const uint64_t          o = uint64_t(r0) * n * 2u, len = uint64_t(rows) * n * 2u;
            nv::Nvfp4SwigluGemvArgs a{};
            a.x                 = x.rows(r0, rows);
            a.w_gate            = g.w;
            a.s_gate_block      = g.sb;
            a.s_gate_tensor     = g.st;
            a.gate_tensor_scale = g.ts;
            a.w_up              = u.w;
            a.s_up_block        = u.sb;
            a.s_up_tensor       = u.st;
            a.up_tensor_scale   = u.ts;
            a.g                 = bg.at(o, len);
            a.u                 = bu.at(o, len);
            a.h                 = bh.at(o, len);
            a.rows              = rows;
            a.n                 = n;
            a.k                 = k;
            a.x_stride          = x.xs;
            return run_frame([&](CudaStream& s) { return nv::nvfp4_swiglu_gemv_exact(s, a); });
        };
        const uint64_t all = uint64_t(kP13Rows) * n * 2u;
        Buf            g1 = make_buf(all), u1 = make_buf(all), h1 = make_buf(all);
        bool           ok = true;
        for (uint32_t r = 0u; r < kP13Rows; ++r) {
            ok = sw(r, 1u, g1, u1, h1).ok() && ok;
        }
        uint32_t bad = 0u;
        for (uint32_t R = QW4_MAX_ROWS + 1u; R <= kP13Rows; ++R) {
            const uint64_t bytes = uint64_t(R) * n * 2u;
            bool           okR   = true;
            for (uint32_t v = 0u; v < kP15Variants; ++v) {
                Buf bg = make_buf(bytes), bu = make_buf(bytes), bh = make_buf(bytes);
                p15_variant(v);
                okR = sw(0u, R, bg, bu, bh).ok() && okR;
                p15_variant(0u);
                okR = okR && same(bg, g1, bytes) && same(bu, u1, bytes) && same(bh, h1, bytes) && guards_ok(bg) &&
                      guards_ok(bu) && guards_ok(bh);
            }
            if (!okR && bad == 0u) {
                bad = R;
            }
            ok = ok && okR;
        }
        check(ok && guards_ok(g1) && guards_ok(u1) && guards_ok(h1),
              "P15e fused swiglu n=%u k=%u L=%u (%s): R=9..16 g / u / h BITWISE == fused 1-row calls under every variant "
              "(first failing R=%u)",
              n, k, nv::detail::nvfp4_v16_lanes(n, k),
              nv::detail::nvfp4_b16_single_read_lanes_ok(nv::detail::nvfp4_v16_lanes(n, k)) ? "single read"
                                                                                           : "v0.11.0 fallback",
              bad);
    }
}

// (f) CUDA Graph capture with single read ON: cold cap (no attribute call inside, cap stays un-armed) and warm cap,
// both BITWISE == an uncaptured STATOR_NO_V12_B16_SINGLE_READ=1 + STATOR_NO_V11_B16_GEMV=1 run.
void p15_capture() {
    const uint32_t k  = 2048u;
    const NvMat    q  = make_nvmat(4096u, k, 0u, 0u), kk = make_nvmat(512u, k, 0u, 0u);
    const NvMat    sg = make_nvmat(512u, k, 0u, 0u), su = make_nvmat(512u, k, 0u, 0u);
    const XAct     x  = make_xact(k, k + 2u, 4u);
    struct Outs {
        Buf y, g, u, h, mq, mk;
    };
    const auto make_outs = [&]() {
        Outs o;
        o.y  = make_buf(16u * 4096u * 2u);
        o.g  = make_buf(16u * 512u * 2u);
        o.u  = make_buf(16u * 512u * 2u);
        o.h  = make_buf(16u * 512u * 2u);
        o.mq = make_buf(13u * 4096u * 2u);
        o.mk = make_buf(13u * 512u * 2u);
        return o;
    };
    const auto enc = [&](const Outs& o) {
        return [&, po = &o](CudaStream& s) {
            Status e = nv::nvfp4_gemv_exact(s, p13_gemv(q, x.rows(0u, 16u), po->y.view(), 16u, 4096u, k, x.xs));
            if (e.ok()) {
                nv::Nvfp4SwigluGemvArgs a{};
                a.x             = x.rows(0u, 16u);
                a.w_gate        = sg.w;
                a.s_gate_block  = sg.sb;
                a.s_gate_tensor = sg.st;
                a.w_up          = su.w;
                a.s_up_block    = su.sb;
                a.s_up_tensor   = su.st;
                a.g             = po->g.view();
                a.u             = po->u.view();
                a.h             = po->h.view();
                a.rows          = 16u;
                a.n             = 512u;
                a.k             = k;
                a.x_stride      = x.xs;
                e               = nv::nvfp4_swiglu_gemv_exact(s, a);
            }
            if (e.ok()) {
                nv::Nvfp4MultiGemvArgs a{};
                a.x        = x.rows(0u, 13u);
                a.rows     = 13u;
                a.k        = k;
                a.x_stride = x.xs;
                a.add(q.w, q.sb, q.st, po->mq.view(), 4096u, 0u, q.ts);
                a.add(kk.w, kk.sb, kk.st, po->mk.view(), 512u, 0u, kk.ts);
                e = nv::nvfp4_gemv_multi_exact(s, a);
            }
            return e;
        };
    };
    const auto all_same = [&](const Outs& a, const Outs& b) {
        return same(a.y, b.y, a.y.bytes) && same(a.g, b.g, a.g.bytes) && same(a.u, b.u, a.u.bytes) &&
               same(a.h, b.h, a.h.bytes) && same(a.mq, b.mq, a.mq.bytes) && same(a.mk, b.mk, a.mk.bytes);
    };
    const auto guards = [&](const Outs& a) {
        return guards_ok(a.y) && guards_ok(a.g) && guards_ok(a.u) && guards_ok(a.h) && guards_ok(a.mq) &&
               guards_ok(a.mk);
    };
    Outs cold = make_outs(), ref = make_outs(), warm = make_outs();
    p15_variant(0u);
    nv::detail::reset_gemv16_smem_cache_for_test();
    Status      cs, ws;
    cudaError_t cce = cudaSuccess, wce = cudaSuccess;
    const bool  cok        = graph_run(enc(cold), &cs, &cce);
    uint32_t    cap        = 0u;
    const bool  armed_cold = nv::detail::gemv16_smem_cap_cached(&cap);
    p15_variant(2u);
    const Status us = run_frame(enc(ref)); // uncaptured v0.10.0-style one-launch reference (arms the cap)
    p15_variant(0u);
    const bool wok = graph_run(enc(warm), &ws, &wce);
    check(cok && !armed_cold && us.ok() && all_same(cold, ref) && guards(cold) && guards(ref),
          "P15f cold-cap CUDA Graph capture with single read (gemv R=16 n=4096 L=32, fused swiglu R=16 n=512 L=64, "
          "multi [4096, 512] R=13): OK (%s / %s), cap NOT armed inside=%d, BITWISE == uncaptured rollback=%d",
          cudaGetErrorName(cce), cs.message.c_str(), int(!armed_cold), int(all_same(cold, ref)));
    check(wok && all_same(warm, ref) && guards(warm),
          "P15f warm-cap capture with single read BITWISE == uncaptured rollback (%s / %s)", cudaGetErrorName(wce),
          ws.message.c_str());
}

// (g) Routed gate_up L = 32 (D = 2048 / I = 512): G0 (R = 3 / 8 rows BITWISE == 1-row calls) with the tuning on,
// tolerance vs STATOR_NO_V12_MOE_GU_L32=1 (L = 64: different, equally accurate tree), and BITWISE where inactive.
void p15_moe_gu_l32() {
    {
        const QMoe     m  = make_qmoe(16u, 8u, 2048u, 512u, 512u, Router::Normal);
        const uint32_t Rm = QW4_MAX_ROWS;
        Act            act = make_act(Rm, m.D);
        const auto     run = [&](Scr& S, const Buf& o, const Buf& h, uint32_t r0, uint32_t rows) {
            return run_exact(layer_args(m, S, act.xb.at(uint64_t(r0) * m.D * 2u, uint64_t(rows) * m.D * 2u),
                                        o.at(uint64_t(r0) * m.D * 2u, uint64_t(rows) * m.D * 2u),
                                        h.at(uint64_t(r0) * kHc * m.D * 2u, uint64_t(rows) * kHc * m.D * 2u),
                                        act.injb.at(uint64_t(r0) * kHc * 2u, uint64_t(rows) * kHc * 2u), rows, true,
                                        false),
                             false);
        };
        Scr          Sa = make_scr(m, Rm), Sb = make_scr(m, Rm);
        Buf          oa = make_buf(uint64_t(Rm) * m.D * 2u), ob = make_buf(uint64_t(Rm) * m.D * 2u);
        Buf          ha = upload(act.hc0), hb = upload(act.hc0);
        const Status sa = run(Sa, oa, ha, 0u, Rm);
        p14_flag(nv::kMoeGuL32DisableEnv, true);
        const Status sb = run(Sb, ob, hb, 0u, Rm);
        p14_flag(nv::kMoeGuL32DisableEnv, false);
        const uint64_t P = uint64_t(Rm) * m.topk;
        check(sa.ok() && sb.ok() && same(Sa.ids, Sb.ids, P * 4u) && scr_guards_ok(Sa) && scr_guards_ok(Sb) &&
                  guards_ok(oa) && guards_ok(ob),
              "P15g D=2048 I=512 R=%u: launches OK, routing identical, canaries intact (%s / %s)", Rm,
              sa.message.c_str(), sb.message.c_str());
        const uint16_t* pa = oa.as<uint16_t>();
        const uint16_t* pb = ob.as<uint16_t>();
        tol("P15g D=2048 I=512 R=8 out: gate_up L=32 (tuned) vs L=64 (STATOR_NO_V12_MOE_GU_L32=1)",
            measure(size_t(Rm) * m.D, [&](size_t i) { return double(bf2f(pa[i])); },
                    [&](size_t i) { return double(bf2f(pb[i])); }),
            2e-2, 4e-3);
        const uint16_t* qa = Sa.h.as<uint16_t>();
        const uint16_t* qb = Sb.h.as<uint16_t>();
        tol("P15g D=2048 I=512 R=8 h (routed SwiGLU activations): L=32 vs L=64",
            measure(size_t(P) * m.I, [&](size_t i) { return double(bf2f(qa[i])); },
                    [&](size_t i) { return double(bf2f(qb[i])); }),
            2e-2, 4e-3);
        // G0 with L = 32: every R = 2..8 row call == 1-row calls (rows == 1 direct-slot path) BITWISE.
        Scr  S1 = make_scr(m, 1u);
        Buf  o1 = make_buf(uint64_t(Rm) * m.D * 2u), h1 = upload(act.hc0);
        bool ok1 = true;
        for (uint32_t r = 0u; r < Rm; ++r) {
            ok1 = run(S1, o1, h1, r, 1u).ok() && ok1;
        }
        bool     g0  = ok1 && same(o1, oa, uint64_t(Rm) * m.D * 2u) && same(h1, ha, uint64_t(Rm) * kHc * m.D * 2u) &&
                  guards_ok(o1) && guards_ok(h1) && scr_guards_ok(S1);
        uint32_t bad = g0 ? 0u : Rm;
        for (uint32_t R = 2u; R < Rm; ++R) {
            Scr          SR = make_scr(m, R);
            Buf          oR = make_buf(uint64_t(Rm) * m.D * 2u), hR = upload(act.hc0);
            const Status sR = run(SR, oR, hR, 0u, R);
            const bool   ok = sR.ok() && same(oR, o1, uint64_t(R) * m.D * 2u) &&
                            same(hR, h1, uint64_t(R) * kHc * m.D * 2u) && guards_ok(oR) && guards_ok(hR) &&
                            scr_guards_ok(SR);
            if (!ok && bad == 0u) {
                bad = R;
            }
            g0 = g0 && ok;
        }
        check(g0,
              "P15g D=2048 I=512 gate_up L=32: R=2..8 rows (out, hc_x) BITWISE == 1-row calls (G0 / T=0 MTP parity; "
              "first failing R=%u)",
              bad);
    }
    {
        const QMoe     m   = make_qmoe(8u, 4u, 256u, 256u, 128u, Router::Normal);
        const uint32_t Rm  = 5u;
        Act            act = make_act(Rm, m.D);
        Scr            S[2] = {make_scr(m, Rm), make_scr(m, Rm)};
        Buf            o[2] = {make_buf(uint64_t(Rm) * m.D * 2u), make_buf(uint64_t(Rm) * m.D * 2u)};
        Buf            h[2] = {upload(act.hc0), upload(act.hc0)};
        bool           ok   = true;
        for (uint32_t v = 0u; v < 2u; ++v) {
            p14_flag(nv::kMoeGuL32DisableEnv, v == 1u);
            ok = run_exact(layer_args(m, S[v], act.xb.view(), o[v].view(), h[v].view(), act.injb.view(), Rm, true, false),
                           false)
                     .ok() &&
                 ok;
            p14_flag(nv::kMoeGuL32DisableEnv, false);
        }
        const uint64_t P = uint64_t(Rm) * m.topk;
        check(ok && same(o[0], o[1], uint64_t(Rm) * m.D * 2u) && same(h[0], h[1], uint64_t(Rm) * kHc * m.D * 2u) &&
                  same(S[0].h, S[1].h, P * m.I * 2u) && scr_guards_ok(S[0]) && scr_guards_ok(S[1]),
              "P15g D=256 I=256 R=%u (tuning inactive): out / hc_x / h BITWISE == STATOR_NO_V12_MOE_GU_L32=1", Rm);
    }
}

// (h) Qwen4Kernels::bf16_gemv non-small-N branch: qw4_bf16_gemv_fast R = 1..8 BITWISE == 1-row calls (G0) and ==
// STATOR_NO_V12_BF16_GEMV_FAST=1 (qw4_bf16_gemv_r1 / qw4_bf16_gemv<R>), y and fused hc_x.
void p15_bf16_fast(uint32_t trials) {
    struct C {
        uint32_t n, k;
        bool     f32, hc;
    };
    static const C kC[] = {
        {8192u, 1024u, false, false}, // P.key / P.value
        {1000u, 2048u, true, false},  // F32 out, 2 weight groups per lane
        {640u, 64u, false, false},    // kv = 8 < 32: lanes 8..31 own nothing
        {520u, 1032u, false, true},   // kv = 129: uneven lanes, fused HcWrite
        {700u, 17408u, false, false}, // R * K * 2 > 32 KiB for every R: `__ldg` activations
        {2048u, 4096u, false, true},  // R >= 5: `__ldg` activations, fused HcWrite
    };
    const uint32_t n_cases = uint32_t(sizeof(kC) / sizeof(kC[0]));
    for (uint32_t t = 0u; t < n_cases + trials; ++t) {
        C c{};
        if (t < n_cases) {
            c = kC[t];
        } else {
            c = {g_rng.range(513u, 1500u), 8u * g_rng.range(1u, 600u), g_rng.below(2u) == 0u, g_rng.below(2u) == 0u};
            c.f32 = c.f32 && !c.hc;
        }
        const uint32_t xs = c.k + 8u * (t & 1u), ys = c.n + ((t % 3u) == 2u ? 5u : 0u);
        const uint32_t hs = kHc * c.n + 4u, is = kHc + 2u, eb = c.f32 ? 4u : 2u;
        const Buf      xb  = upload(rand_bf16(size_t(QW4_MAX_ROWS) * xs, -1.0f, 1.0f));
        const Buf      wb  = upload(rand_bf16(size_t(c.n) * c.k, -0.06f, 0.06f));
        const Buf      inj = upload(rand_bf16(size_t(QW4_MAX_ROWS) * is, 0.0f, 2.0f));
        const std::vector<uint16_t> hc0 = rand_bf16(size_t(QW4_MAX_ROWS) * hs, -2.0f, 2.0f);
        const auto run = [&](const Buf& yb, const Buf& hb, uint32_t r0, uint32_t rows) {
            Bf16GemvArgs a{};
            a.x        = xb.at(uint64_t(r0) * xs * 2u, (uint64_t(rows - 1u) * xs + c.k) * 2u);
            a.w        = wb.view();
            a.y        = yb.at(uint64_t(r0) * ys * eb, (uint64_t(rows - 1u) * ys + c.n) * eb);
            a.rows     = rows;
            a.n        = c.n;
            a.k        = c.k;
            a.x_stride = xs;
            a.y_stride = ys;
            a.out_f32  = c.f32;
            if (c.hc) {
                a.hc_fuse       = true;
                a.hc_count      = kHc;
                a.hc_row_stride = hs;
                a.inj_stride    = is;
                a.hc_x          = hb.at(uint64_t(r0) * hs * 2u, (uint64_t(rows - 1u) * hs + uint64_t(kHc) * c.n) * 2u);
                a.hc_inj        = inj.at(uint64_t(r0) * is * 2u, (uint64_t(rows - 1u) * is + kHc) * 2u);
            }
            return run_frame([&](CudaStream& s) { return K().bf16_gemv(s, a); });
        };
        const uint64_t yall = (uint64_t(QW4_MAX_ROWS - 1u) * ys + c.n) * eb;
        Buf            y1 = make_buf(yall), h1 = upload(hc0);
        bool           ok = true;
        for (uint32_t r = 0u; r < QW4_MAX_ROWS; ++r) {
            ok = run(y1, h1, r, 1u).ok() && ok;
        }
        uint32_t bad_g0 = 0u, bad_rb = 0u;
        for (uint32_t R = 1u; R <= QW4_MAX_ROWS; ++R) {
            const uint64_t ybytes = (uint64_t(R - 1u) * ys + c.n) * eb;
            Buf            ya = make_buf(yall), yb = make_buf(yall), ha = upload(hc0), hb = upload(hc0);
            const Status   sa = run(ya, ha, 0u, R);
            p14_flag(nv::kBf16GemvFastDisableEnv, true);
            const Status sb = run(yb, hb, 0u, R);
            p14_flag(nv::kBf16GemvFastDisableEnv, false);
            const bool rb = sa.ok() && sb.ok() && same(ya, yb, ybytes) && (!c.hc || same(ha, hb, uint64_t(R) * hs * 2u)) &&
                            guards_ok(ya) && guards_ok(yb) && guards_ok(ha) && guards_ok(hb);
            bool g0 = true;
            for (uint32_t r = 0u; r < R; ++r) {
                g0 = g0 &&
                     same_host(ya.as<uint8_t>() + uint64_t(r) * ys * eb, y1.as<uint8_t>() + uint64_t(r) * ys * eb,
                               size_t(c.n) * eb) &&
                     (!c.hc || same_host(ha.as<uint8_t>() + uint64_t(r) * hs * 2u, h1.as<uint8_t>() + uint64_t(r) * hs * 2u,
                                         size_t(kHc) * c.n * 2u));
            }
            if (!rb && bad_rb == 0u) {
                bad_rb = R;
            }
            if (!g0 && bad_g0 == 0u) {
                bad_g0 = R;
            }
            ok = ok && rb && g0;
        }
        check(ok && guards_ok(y1) && guards_ok(h1) && guards_ok(inj),
              "P15h[%u] bf16_gemv n=%u k=%u (kv=%u) %s%s xs=%u ys=%u: fast path R=1..8 BITWISE == 1-row calls (first "
              "failing R=%u) AND == STATOR_NO_V12_BF16_GEMV_FAST=1 (first failing R=%u)",
              t, c.n, c.k, c.k / 8u, c.f32 ? "F32" : "BF16", c.hc ? " +HcWrite" : "", xs, ys, bad_g0, bad_rb);
    }
}

void prop_v12(uint32_t trials) {
    section("P15 v0.12.0 single-read 9..16-row vec16 / routed gate_up L = 32 / BF16 GEMV fast / LOCAL: 0");
    begin_property(15);
    p15_flags_live();
    p15_local();
    p15_b16_gemv(trials);
    p15_b16_hc_fuse();
    p15_b16_multi();
    p15_b16_swiglu();
    p15_capture();
    p15_moe_gu_l32();
    p15_bf16_fast(trials);
}

// =================================================================================================================
// P17 v0.17.0 MoE W4A8 BM = 64 prefill: the A-resident down kernel (STATOR_NO_V17_MOE_DOWN_ARES) and the raw
// cp.async B ring (STATOR_NO_V17_MOE_RAW_RING) are BITWISE identical to the v0.10.0 qw4_nvfp4_moe_mma_w4a8_bm64.
// =================================================================================================================

// Saves an environment variable and restores it (or unsets it) on scope exit.
class P17Env {
public:
    explicit P17Env(const char* name) : name_(name) {
        const char* v = std::getenv(name);
        had_          = v != nullptr;
        if (had_) {
            val_ = v;
        }
    }
    ~P17Env() {
        if (had_) {
            setenv(name_, val_.c_str(), 1);
        } else {
            unsetenv(name_);
        }
    }
    P17Env(const P17Env&)            = delete;
    P17Env& operator=(const P17Env&) = delete;

private:
    const char* name_;
    bool        had_ = false;
    std::string val_;
};

void p17_flag(const char* name, bool disable) {
    if (disable) {
        setenv(name, "1", 1);
    } else {
        unsetenv(name);
    }
}

constexpr uint32_t kP17Bulk = 0xFFFFFFFFu; // p17_counts entry: this expert absorbs the remaining pairs (7 of 8)

// One stacked NVFP4 projection [E, N, K] on the device; ~1/8 of the rows get one all-zero block-scale k-tile
// (smax == 0 conversion path).
struct P17Proj {
    QProj q;
    Buf   data, aux;
};

P17Proj p17_proj(uint32_t E, uint32_t N, uint32_t K) {
    P17Proj r;
    r.q = random_qproj(E, N, K, 0.17f / std::sqrt(float(K)));
    for (uint32_t e = 0u; e < E; ++e) {
        for (uint32_t n = 0u; n < N; ++n) {
            if (g_rng.below(8u) == 0u) {
                const uint32_t t = g_rng.below(K / 64u);
                for (uint32_t j = 0u; j < 4u; ++j) {
                    r.q.aux[size_t((uint64_t(e) * N + n) * (K / 16u) + t * 4u + j)] = 0u;
                }
            }
        }
    }
    r.data = upload(r.q.data);
    r.aux  = upload(r.q.aux);
    return r;
}

const uint8_t* p17_w(const P17Proj& p) {
    return p.data.view().dev_ptr<const uint8_t>();
}
const uint8_t* p17_sb(const P17Proj& p) {
    return p.aux.view().dev_ptr<const uint8_t>();
}
const float* p17_st(const P17Proj& p) {
    return reinterpret_cast<const float*>(p.aux.view().dev_ptr<const uint8_t>() +
                                          NvW::tensor_scale_offset(p.q.E, p.q.N, p.q.K));
}

// Per-expert pair counts. pattern 0: {0, 1, 63, 64, 65, 127, 128, 129} cycled over the experts; 1: highly uneven (one
// hot expert, a few tiny ones, the rest empty); 2: uniform random 0..150. bulk: one expert = kP17Bulk.
std::vector<uint32_t> p17_counts(uint32_t pattern, uint32_t E, bool bulk) {
    static const uint32_t kEdge[8] = {0u, 1u, 63u, 64u, 65u, 127u, 128u, 129u};
    std::vector<uint32_t> c(E, 0u);
    if (pattern == 0u) {
        for (uint32_t e = 0u; e < E; ++e) {
            c[e] = kEdge[e % 8u];
        }
        if (bulk) {
            c[E - 1u] = kP17Bulk;
        }
    } else if (pattern == 1u) {
        const uint32_t hot = g_rng.below(E);
        c[hot]             = bulk ? kP17Bulk : 600u + g_rng.below(200u);
        for (uint32_t i = 0u; i < 3u; ++i) {
            const uint32_t e = g_rng.below(E);
            if (e != hot) {
                c[e] = (i == 0u) ? 1u : (i == 1u ? 2u : 66u);
            }
        }
    } else {
        for (uint32_t e = 0u; e < E; ++e) {
            c[e] = g_rng.below(151u);
        }
        if (bulk) {
            c[g_rng.below(E)] = kP17Bulk;
        }
    }
    return c;
}

uint32_t p17_sum(const std::vector<uint32_t>& c) {
    uint32_t s = 0u;
    for (const uint32_t v : c) {
        s += (v == kP17Bulk) ? 0u : v;
    }
    return s;
}

// counts[e] pairs on expert e; the remaining pairs of P go to the bulk expert (7 of 8) or get an invalid id
// (-1, E, E + 7); shuffled.
std::vector<int32_t> p17_ids(const std::vector<uint32_t>& counts, uint32_t E, uint32_t P) {
    std::vector<int32_t> ids;
    ids.reserve(P);
    uint32_t bulk_e = kP17Bulk;
    for (uint32_t e = 0u; e < uint32_t(counts.size()); ++e) {
        if (counts[e] == kP17Bulk) {
            bulk_e = e;
            continue;
        }
        for (uint32_t i = 0u; i < counts[e]; ++i) {
            ids.push_back(int32_t(e));
        }
    }
    for (uint32_t i = 0u; ids.size() < P; ++i) {
        if (bulk_e != kP17Bulk && (i % 8u) != 0u) {
            ids.push_back(int32_t(bulk_e));
        } else {
            const uint32_t s = i % 3u;
            ids.push_back(s == 0u ? -1 : int32_t(E + (s == 1u ? 0u : 7u)));
        }
    }
    for (size_t k = ids.size(); k > 1u; --k) {
        std::swap(ids[k - 1u], ids[g_rng.below(uint32_t(k))]);
    }
    return ids;
}

// BF16 activations [n_rows, K] in [-2, 2]; ~1/4 of the rows are special: all-zero, one +Inf, one NaN, one -Inf, or
// one near-FLT_MAX value.
std::vector<uint16_t> p17_act(uint32_t n_rows, uint32_t K) {
    std::vector<uint16_t> a = rand_bf16(size_t(n_rows) * K, -2.0f, 2.0f);
    for (uint32_t r = 0u; r < n_rows; ++r) {
        uint16_t* const row = a.data() + size_t(r) * K;
        const uint32_t  k   = g_rng.below(K);
        switch (g_rng.below(20u)) {
            case 0: std::fill(row, row + K, uint16_t(0)); break;
            case 1: row[k] = 0x7F80u; break; // +Inf
            case 2: row[k] = 0x7FC0u; break; // NaN
            case 3: row[k] = 0xFF80u; break; // -Inf
            case 4: row[k] = 0x7F7Fu; break; // 3.39e38 (finite)
            default: break;
        }
    }
    return a;
}

bool p17_invalid_rows_zero(const std::vector<int32_t>& ids, uint32_t E, const Buf& y, uint32_t D) {
    const uint16_t* yg = y.as<uint16_t>();
    for (size_t pi = 0; pi < ids.size(); ++pi) {
        if (ids[pi] >= 0 && uint32_t(ids[pi]) < E) {
            continue;
        }
        for (uint32_t d = 0u; d < D; ++d) {
            if (yg[pi * D + d] != 0u) {
                return false;
            }
        }
    }
    return true;
}

// Every row of a valid pair fully written (no 0xCCCC canary left).
bool p17_valid_rows_written(const std::vector<int32_t>& ids, uint32_t E, const Buf& out, uint32_t n) {
    const uint16_t* og = out.as<uint16_t>();
    for (size_t pi = 0; pi < ids.size(); ++pi) {
        if (ids[pi] < 0 || uint32_t(ids[pi]) >= E) {
            continue;
        }
        for (uint32_t j = 0u; j < n; ++j) {
            if (og[pi * n + j] == 0xCCCCu) {
                return false;
            }
        }
    }
    return true;
}

void p17_flags_live() {
    P17Env g0(nv::kMoeDownAresDisableEnv), g1(nv::kMoeRawRingDisableEnv);
    static const char* kOn[]  = {"1", "true", "TRUE", "yes", "on", "On"};
    static const char* kOff[] = {"0", "false", "no", ""};
    bool               ok     = true;
    unsetenv(nv::kMoeDownAresDisableEnv);
    unsetenv(nv::kMoeRawRingDisableEnv);
    ok = ok && nv::moe_down_ares_enabled() && nv::moe_raw_ring_enabled();
    for (const char* v : kOn) {
        setenv(nv::kMoeDownAresDisableEnv, v, 1);
        ok = ok && !nv::moe_down_ares_enabled() && nv::moe_raw_ring_enabled();
        unsetenv(nv::kMoeDownAresDisableEnv);
        setenv(nv::kMoeRawRingDisableEnv, v, 1);
        ok = ok && nv::moe_down_ares_enabled() && !nv::moe_raw_ring_enabled();
        unsetenv(nv::kMoeRawRingDisableEnv);
    }
    for (const char* v : kOff) {
        setenv(nv::kMoeDownAresDisableEnv, v, 1);
        setenv(nv::kMoeRawRingDisableEnv, v, 1);
        ok = ok && nv::moe_down_ares_enabled() && nv::moe_raw_ring_enabled();
    }
    unsetenv(nv::kMoeDownAresDisableEnv);
    unsetenv(nv::kMoeRawRingDisableEnv);
    ok = ok && nv::moe_down_ares_enabled() && nv::moe_raw_ring_enabled();
    check(ok, "P17a STATOR_NO_V17_MOE_DOWN_ARES / STATOR_NO_V17_MOE_RAW_RING re-read live on every call");
}

void p17_local() {
    uint32_t     mx = 0xFFFFFFFFu, n = 0u, mn = 0u;
    const Status st = nv::detail::nvfp4_mma_v17_local_bytes_for_test(&mx, &n, &mn);
    check(st.ok() && n == 3u && mx == 0u,
          "P17b ring_bm64<gate_up|down> + down_ares_bm64 (%u inspected): max localSizeBytes = %u (LOCAL: 0) (%s)", n,
          mx, st.message.c_str());
    check(st.ok() && mn >= 2u, "P17b same kernels: min resident 256-thread blocks / SM = %u (>= 2) (%s)", mn,
          st.message.c_str());
}

struct P17Case {
    bool     gate_up;
    uint32_t K, N, E, topk, pattern;
};

struct P17Out {
    Status       st;
    Buf          h, y;
};

// Direct variant parity through launch_nvfp4_moe_w4a8_bm64_for_test (BM = 64 for any rows). Returns false when FP8
// MMA is unsupported (skip).
bool p17_direct_case(const P17Case& c, const std::string& nm) {
    const std::vector<uint32_t> counts = p17_counts(c.pattern, c.E, false);
    const uint32_t              rows   = (p17_sum(counts) + 9u + c.topk - 1u) / c.topk; // >= 9 invalid pairs
    const uint32_t              P      = rows * c.topk;
    const std::vector<int32_t>  ids    = p17_ids(counts, c.E, P);
    const uint32_t              D      = c.gate_up ? c.K : c.N; // d_model
    const uint32_t              I      = c.gate_up ? c.N : c.K; // d_ff
    const uint32_t              a_rows = c.gate_up ? rows : P;
    const P17Proj               w0     = p17_proj(c.E, c.N, c.K);
    const P17Proj               w1     = c.gate_up ? p17_proj(c.E, c.N, c.K) : P17Proj{};
    const std::vector<uint16_t> act    = p17_act(a_rows, c.K);
    std::vector<uint16_t>       wts(P);
    for (auto& v : wts) {
        v = f2bf(g_rng.unif(0.1f, 0.5f));
    }
    const Buf xb  = c.gate_up ? upload(act) : make_buf(16u);
    const Buf idb = upload(ids);
    const Buf wtb = upload(wts);
    const Buf ws  = make_buf(nv::nvfp4_group_ws_bytes(rows, c.topk, c.E));

    auto run = [&](uint32_t variant, uint32_t n_group) {
        P17Out o;
        o.h = make_buf(uint64_t(P) * I * 2u);
        o.y = make_buf(uint64_t(P) * D * 2u);
        if (c.gate_up) {
            fill(o.h, 0xCCu);
        } else {
            std::memcpy(o.h.as<uint8_t>(), act.data(), act.size() * sizeof(uint16_t)); // A of the down GEMM
        }
        fill(o.y, 0xCCu);
        nv::detail::Nvfp4GroupLaunch gl{};
        gl.x         = xb.view().dev_ptr<const uint16_t>();
        gl.ids       = idb.view().dev_ptr<const int32_t>();
        gl.weights   = wtb.view().dev_ptr<const uint16_t>();
        gl.w.w_gate  = p17_w(w0);
        gl.w.sb_gate = p17_sb(w0);
        gl.w.st_gate = p17_st(w0);
        if (c.gate_up) {
            gl.w.w_up  = p17_w(w1);
            gl.w.sb_up = p17_sb(w1);
            gl.w.st_up = p17_st(w1);
        }
        gl.w.w_down    = p17_w(w0);
        gl.w.sb_down   = p17_sb(w0);
        gl.w.st_down   = p17_st(w0);
        gl.h           = o.h.view().dev_ptr<uint16_t>();
        gl.y           = o.y.view().dev_ptr<uint16_t>();
        gl.ws          = ws.view().dev_ptr<void>();
        gl.rows        = rows;
        gl.top_k       = c.topk;
        gl.n_experts   = c.E;
        gl.d_model     = D;
        gl.d_ff        = I;
        o.st           = run_frame([&](CudaStream& s) {
            return nv::detail::launch_nvfp4_moe_w4a8_bm64_for_test(s.raw_stream(), gl, c.gate_up, variant, n_group);
        });
        return o;
    };

    const P17Out base = run(nv::detail::kNvfp4W4a8Baseline, 0u);
    if (base.st.code == stator::ErrorCode::Unsupported) {
        std::printf("  [SKIP] %s: %s\n", nm.c_str(), base.st.message.c_str());
        return false;
    }
    const uint64_t out_bytes = c.gate_up ? uint64_t(P) * I * 2u : uint64_t(P) * D * 2u;
    const Buf&     base_out  = c.gate_up ? base.h : base.y;
    check(base.st.ok() && guards_ok(base.h) && guards_ok(base.y) && guards_ok(ws) &&
              p17_invalid_rows_zero(ids, c.E, base.y, D) &&
              p17_valid_rows_written(ids, c.E, base_out, c.gate_up ? I : D),
          "%s baseline: launched (%s), invalid-id y rows exact 0x0000, valid rows fully written, canaries intact",
          nm.c_str(), base.st.message.c_str());
    if (!base.st.ok()) {
        return true;
    }

    struct V {
        uint32_t    variant, n_group;
        const char* name;
    };
    std::vector<V> vs = {{nv::detail::kNvfp4W4a8RawRing, 0u, "raw-ring"}};
    const bool     ares_k = (c.K == 512u || c.K == 256u); // v0.24.0: w4a8_down_ares_bm64<256> (TP = 2) too
    if (!c.gate_up && ares_k) {
        vs.push_back({nv::detail::kNvfp4W4a8DownAres, 0u, "down-ares g=4 (default)"});
        vs.push_back({nv::detail::kNvfp4W4a8DownAres, 1u, "down-ares g=1"});
        vs.push_back({nv::detail::kNvfp4W4a8DownAres, 3u, "down-ares g=3"});
        vs.push_back({nv::detail::kNvfp4W4a8DownAres, 7u, "down-ares g=7"});
    }
    for (const V& v : vs) {
        const P17Out o = run(v.variant, v.n_group);
        const Buf&   ov = c.gate_up ? o.h : o.y;
        check(o.st.ok() && same(ov, base_out, out_bytes) && same(o.y, base.y, uint64_t(P) * D * 2u) &&
                  guards_ok(o.h) && guards_ok(o.y),
              "%s %s: %s + y_experts BITWISE == baseline, canaries intact (%s)", nm.c_str(), v.name,
              c.gate_up ? "h" : "y", o.st.message.c_str());
    }
    if (c.gate_up || !ares_k) {
        const P17Out o = run(nv::detail::kNvfp4W4a8DownAres, 0u);
        check(o.st.code == stator::ErrorCode::InvalidArgument && all_bytes(o.y, 0xCCu),
              "%s down-ares declined (gate_up or K not in {256, 512}): InvalidArgument before any launch", nm.c_str());
    }
    return true;
}

void p17_direct(uint32_t trials) {
    P17Env g_fast(nv::kW4a8FastDisableEnv);
    // down K = 512 (A-resident): N-block tails (n % 128 != 0, n % 8 == 0), N < 512, ceil(N / 128) not a multiple of
    // the N-group; down K = 2048 (ring only); gate_up (BN = 64) K in {512, 2048} with N tails.
    static const P17Case kCases[] = {
        {false, 512u, 2048u, 8u, 2u, 0u},  {false, 512u, 1160u, 8u, 3u, 1u}, {false, 512u, 136u, 8u, 1u, 0u},
        {false, 512u, 8u, 8u, 2u, 2u},     {false, 512u, 520u, 12u, 4u, 1u}, {false, 512u, 392u, 8u, 2u, 0u},
        {false, 2048u, 1160u, 8u, 2u, 0u}, {false, 2048u, 200u, 8u, 2u, 1u}, {true, 512u, 512u, 8u, 2u, 0u},
        {true, 512u, 200u, 8u, 3u, 1u},    {true, 2048u, 72u, 8u, 2u, 0u},   {true, 2048u, 1000u, 8u, 2u, 2u},
    };
    std::vector<P17Case> cases(std::begin(kCases), std::end(kCases));
    for (uint32_t t = 0u; t < std::min(trials, 4u); ++t) {
        const bool gu = g_rng.below(2u) == 0u;
        cases.push_back({gu, g_rng.below(2u) == 0u ? 512u : 2048u, 8u * g_rng.range(1u, 160u), g_rng.range(4u, 16u),
                         g_rng.range(1u, 4u), g_rng.below(3u)});
    }
    for (size_t i = 0; i < cases.size(); ++i) {
        const P17Case& c    = cases[i];
        const bool     slow = (i % 2u) == 1u; // odd cases: STATOR_NO_V11_W4A8_FAST=1 (fdiv B scaling branch)
        p17_flag(nv::kW4a8FastDisableEnv, slow);
        const std::string nm = fmt("P17c[%zu] %s K=%u N=%u E=%u top_k=%u routing=%u %s", i,
                                   c.gate_up ? "gate_up" : "down", c.K, c.N, c.E, c.topk, c.pattern,
                                   slow ? "fdiv" : "rcp");
        if (!p17_direct_case(c, nm)) {
            return;
        }
    }
}

// End-to-end launch_nvfp4_moe_experts_mma (rows > 1024 => BM = 64) under every STATOR_NO_V17_* combination:
// h and y_experts BITWISE == both flags set (v0.10.0 kernels).
void p17_e2e() {
    P17Env g_ar(nv::kMoeDownAresDisableEnv), g_rr(nv::kMoeRawRingDisableEnv), g_fast(nv::kW4a8FastDisableEnv);
    P17Env g_w8("STATOR_NO_V10_MOE_W4A8");
    unsetenv("STATOR_NO_V10_MOE_W4A8");
    // v0.20.0: pin the v0.17.0 kernels (W4A8 V2 is default-on for rows > 1024 and would otherwise replace ring_bm64
    // gate_up in every combination below); P21 covers V2 vs this path end to end.
    P17Env g_v2("STATOR_NO_V20_MOE_W4A8_V2");
    setenv("STATOR_NO_V20_MOE_W4A8_V2", "1", 1);
    // v0.22.0: pin W4A8 (V22 is default-on for rows > 1024 / I = 512 and is not bitwise W4A8); P23 covers V22.
    P17Env g_v22(nv::kV22Mxf4MoeDisableEnv);
    setenv(nv::kV22Mxf4MoeDisableEnv, "1", 1);
    struct E2E {
        uint32_t E, topk, rows, D, I, pattern;
        bool     misalign_down; // down block scales only 2-byte aligned => ring declined (v0.10 kernel)
        bool     slow;          // STATOR_NO_V11_W4A8_FAST=1
    };
    static const E2E kE2E[] = {
        {8u, 2u, 1040u, 1216u, 512u, 0u, false, false}, // down: A-resident, 10 N-blocks (10 % 4 != 0)
        {8u, 2u, 1040u, 1216u, 512u, 1u, false, true},  // same, fdiv B scaling
        {8u, 2u, 1030u, 576u, 2048u, 1u, false, false}, // down K = 2048: ring
        {6u, 3u, 1100u, 576u, 2048u, 2u, true, false},  // down ring declined (2-byte aligned scales)
    };
    for (size_t ci = 0; ci < std::size(kE2E); ++ci) {
        const E2E&                  c      = kE2E[ci];
        const QMoe                  m      = make_qmoe(c.E, c.topk, c.D, c.I, 64u, Router::Normal);
        const uint32_t              P      = c.rows * c.topk;
        const std::vector<uint32_t> counts = p17_counts(c.pattern, c.E, true);
        if (p17_sum(counts) + 9u > P) {
            check(false, "P17d[%zu] fixture: counts exceed P", ci);
            continue;
        }
        const std::vector<int32_t> ids = p17_ids(counts, c.E, P);
        std::vector<uint16_t>      wts(P);
        for (auto& v : wts) {
            v = f2bf(g_rng.unif(0.1f, 0.5f));
        }
        const Buf xb  = upload(p17_act(c.rows, c.D));
        const Buf idb = upload(ids);
        const Buf wtb = upload(wts);
        const Buf ws  = make_buf(nv::nvfp4_group_ws_bytes(c.rows, c.topk, c.E));
        const Buf sbd = make_buf(m.d.aux.size() + 4u); // down block scales at a 2-byte (not 4-byte) aligned address
        std::memcpy(sbd.as<uint8_t>() + 2u, m.d.aux.data(), m.d.aux.size());
        p17_flag(nv::kW4a8FastDisableEnv, c.slow);

        auto run = [&](bool no_ares, bool no_ring, Buf& h, Buf& y) {
            p17_flag(nv::kMoeDownAresDisableEnv, no_ares);
            p17_flag(nv::kMoeRawRingDisableEnv, no_ring);
            h = make_buf(uint64_t(P) * c.I * 2u);
            y = make_buf(uint64_t(P) * c.D * 2u);
            fill(h, 0xCCu);
            fill(y, 0xCCu);
            nv::detail::Nvfp4GroupLaunch gl{};
            gl.x         = xb.view().dev_ptr<const uint16_t>();
            gl.ids       = idb.view().dev_ptr<const int32_t>();
            gl.weights   = wtb.view().dev_ptr<const uint16_t>();
            gl.w.w_gate  = m.ew.w_gate.dev_ptr<const uint8_t>();
            gl.w.sb_gate = m.ew.s_gate_block.dev_ptr<const uint8_t>();
            gl.w.st_gate = m.ew.s_gate_tensor.dev_ptr<const float>();
            gl.w.w_up    = m.ew.w_up.dev_ptr<const uint8_t>();
            gl.w.sb_up   = m.ew.s_up_block.dev_ptr<const uint8_t>();
            gl.w.st_up   = m.ew.s_up_tensor.dev_ptr<const float>();
            gl.w.w_down  = m.ew.w_down.dev_ptr<const uint8_t>();
            gl.w.sb_down = c.misalign_down ? sbd.view().dev_ptr<const uint8_t>() + 2u
                                           : m.ew.s_down_block.dev_ptr<const uint8_t>();
            gl.w.st_down = m.ew.s_down_tensor.dev_ptr<const float>();
            gl.h         = h.view().dev_ptr<uint16_t>();
            gl.y         = y.view().dev_ptr<uint16_t>();
            gl.ws        = ws.view().dev_ptr<void>();
            gl.rows      = c.rows;
            gl.top_k     = c.topk;
            gl.n_experts = c.E;
            gl.d_model   = c.D;
            gl.d_ff      = c.I;
            const Status st = run_frame(
                [&](CudaStream& s) { return nv::detail::launch_nvfp4_moe_experts_mma(s.raw_stream(), gl); });
            p17_flag(nv::kMoeDownAresDisableEnv, false);
            p17_flag(nv::kMoeRawRingDisableEnv, false);
            return st;
        };
        const std::string nm = fmt("P17d[%zu] rows=%u top_k=%u E=%u D=%u I=%u routing=%u%s%s", ci, c.rows, c.topk, c.E,
                                   c.D, c.I, c.pattern, c.misalign_down ? " sb_down%4=2" : "",
                                   c.slow ? " fdiv" : " rcp");
        Buf          hb, yb;
        const Status sb = run(true, true, hb, yb);
        check(sb.ok() && guards_ok(hb) && guards_ok(yb) && guards_ok(ws) && p17_invalid_rows_zero(ids, c.E, yb, c.D) &&
                  p17_valid_rows_written(ids, c.E, yb, c.D),
              "%s both flags set (v0.10.0): launched (%s), invalid-id y rows 0x0000, valid rows written", nm.c_str(),
              sb.message.c_str());
        if (!sb.ok()) {
            continue;
        }
        static const bool kCombo[3][2] = {{false, false}, {true, false}, {false, true}};
        for (const auto& cb : kCombo) {
            Buf          h, y;
            const Status s = run(cb[0], cb[1], h, y);
            check(s.ok() && same(h, hb, uint64_t(P) * c.I * 2u) && same(y, yb, uint64_t(P) * c.D * 2u) &&
                      guards_ok(h) && guards_ok(y),
                  "%s DOWN_ARES %s / RAW_RING %s: h + y_experts BITWISE == v0.10.0 (%s)", nm.c_str(),
                  cb[0] ? "off" : "on", cb[1] ? "off" : "on", s.message.c_str());
        }
    }
}

void P17_moe_w4a8(uint32_t trials) {
    section("P17 v0.17.0 MoE W4A8 BM=64: A-resident down / raw cp.async B ring BITWISE == v0.10.0 + LOCAL: 0");
    begin_property(17);
    p17_flags_live();
    p17_local();
    p17_direct(trials);
    p17_e2e();
}

// =================================================================================================================
// P18 v0.18.0 vec16 V2 exact decode / verify kernels (rows 1..4): BITWISE == the v0.9.0 rollback kernels, rows-exact.
// =================================================================================================================
constexpr uint32_t kP18Rows = nv::detail::kNvfp4V18MaxRows; // R = 1..4

// (a) Both flags re-read on every call; v0.18.0 spelling: unset / "0" keep V2, any other value (incl. "") disables.
void p18_flags_live() {
    P17Env             g0(nv::kNvfp4GemvV2DisableEnv), g1(nv::kMoeExactV2DisableEnv);
    static const char* kDisable[] = {"1", "yes", "false", "", "true", "2"};
    bool               ok         = true;
    unsetenv(nv::kNvfp4GemvV2DisableEnv);
    unsetenv(nv::kMoeExactV2DisableEnv);
    ok = ok && nv::nvfp4_gemv_v2_enabled() && nv::moe_exact_v2_enabled();
    for (const char* v : kDisable) {
        setenv(nv::kNvfp4GemvV2DisableEnv, v, 1);
        ok = ok && !nv::nvfp4_gemv_v2_enabled() && nv::moe_exact_v2_enabled();
        unsetenv(nv::kNvfp4GemvV2DisableEnv);
        setenv(nv::kMoeExactV2DisableEnv, v, 1);
        ok = ok && nv::nvfp4_gemv_v2_enabled() && !nv::moe_exact_v2_enabled();
        unsetenv(nv::kMoeExactV2DisableEnv);
    }
    setenv(nv::kNvfp4GemvV2DisableEnv, "0", 1);
    setenv(nv::kMoeExactV2DisableEnv, "0", 1);
    ok = ok && nv::nvfp4_gemv_v2_enabled() && nv::moe_exact_v2_enabled();
    unsetenv(nv::kNvfp4GemvV2DisableEnv);
    unsetenv(nv::kMoeExactV2DisableEnv);
    ok = ok && nv::nvfp4_gemv_v2_enabled() && nv::moe_exact_v2_enabled();
    check(ok, "P18a STATOR_NO_V18_NVFP4_GEMV_V2 / STATOR_NO_V18_MOE_EXACT_V2 re-read live, independent, unset / '0' => "
              "V2, '1' / 'yes' / 'false' / '' / 'true' / '2' => rollback");
}

// (b) cudaFuncGetAttributes of qw4_nvfp4_gemv_v18<1..4> + qw4_nvfp4_moe_{gate_up,down}_v18<1..4>.
void p18_local() {
    uint32_t     mx = 0xFFFFFFFFu, mr = 0u, n = 0u;
    const Status st = nv::detail::nvfp4_exact_v18_local_bytes_for_test(&mx, &mr, &n);
    check(st.ok() && n == 12u && mx == 0u,
          "P18b V2 gemv_v18 / moe_gate_up_v18 / moe_down_v18 <1..4> (%u inspected): max localSizeBytes = %u (LOCAL: 0) "
          "(%s)",
          n, mx, st.message.c_str());
    check(st.ok() && n == 12u && mr > 0u && mr <= 128u,
          "P18b same kernels: max numRegs = %u (<= 128, __launch_bounds__(256, 2)) (%s)", mr, st.message.c_str());
}

// (c) nvfp4_gemv_exact: one shape / layout case.
struct P18Gemv {
    uint32_t n, k, xs, off, sb_off, ys;
    bool     f32;
};

Status p18_gemv_run(const NvMat& m, const XAct& x, const P18Gemv& c, uint32_t r0, uint32_t R, const Buf& y) {
    nv::Nvfp4GemvArgs a = p13_gemv(m, x.rows(r0, R), y.view(), R, c.n, c.k, x.xs);
    a.y_stride          = c.ys;
    a.out_f32           = c.f32;
    return p13_run_gemv(a);
}

// R = 1..max_rows: V2 R-row == `rb_env`=1 R-row (whole y incl. padding) and row t == the V2 1-row call on row t,
// BITWISE ("V2" = every V2 / v0.19 flag unset). Returns whether the shape is V2-eligible (L in 2..32 and 4-byte aligned
// s_block). P18: (4, STATOR_NO_V18_NVFP4_GEMV_V2); P19: (6, STATOR_NO_V19_R56_V18_EXACT | STATOR_NO_V18_NVFP4_GEMV_V2).
bool p18_gemv_case(const std::string& tag, const P18Gemv& c, uint32_t max_rows = kP18Rows,
                   const char* rb_env = nv::kNvfp4GemvV2DisableEnv) {
    const uint32_t L     = nv::detail::nvfp4_v16_lanes(c.n, c.k);
    const bool     elig  = nv::detail::nvfp4_v18_lanes_ok(L) && (c.sb_off % 4u) == 0u;
    const NvMat    m     = make_nvmat(c.n, c.k, 0u, c.sb_off);
    const XAct     x     = make_xact(c.k, c.xs, c.off);
    const uint64_t esz   = c.f32 ? 4u : 2u;
    const uint64_t rowb  = uint64_t(c.n) * esz;
    p17_flag(nv::kNvfp4GemvV2DisableEnv, false);
    p17_flag(nv::kR56V18ExactDisableEnv, false);
    std::vector<Buf> y1;
    bool             ok1 = true;
    for (uint32_t t = 0u; t < max_rows; ++t) {
        y1.push_back(make_buf(rowb));
        ok1 = p18_gemv_run(m, x, c, t, 1u, y1.back()).ok() && ok1;
    }
    for (const Buf& b : y1) {
        ok1 = ok1 && guards_ok(b);
    }
    uint32_t bad_g0 = 0u, bad_rb = 0u;
    for (uint32_t R = 1u; R <= max_rows; ++R) {
        const uint64_t bytes = (uint64_t(R - 1u) * c.ys + c.n) * esz;
        Buf            yv = make_buf(bytes), yr = make_buf(bytes);
        p17_flag(rb_env, false);
        const Status sv = p18_gemv_run(m, x, c, 0u, R, yv);
        p17_flag(rb_env, true);
        const Status sr = p18_gemv_run(m, x, c, 0u, R, yr);
        p17_flag(rb_env, false);
        bool g0 = ok1 && sv.ok();
        for (uint32_t t = 0u; t < R && g0; ++t) {
            g0 = same_host(yv.as<uint8_t>() + uint64_t(t) * c.ys * esz, y1[t].as<uint8_t>(), size_t(rowb));
        }
        const bool rb = sv.ok() && sr.ok() && same(yv, yr, bytes) && guards_ok(yv) && guards_ok(yr);
        if (!g0 && bad_g0 == 0u) {
            bad_g0 = R;
        }
        if (!rb && bad_rb == 0u) {
            bad_rb = R;
        }
    }
    check(bad_g0 == 0u && bad_rb == 0u,
          "%s n=%u k=%u L=%u V2-eligible=%d xs=%u x+%uB ys=%u s_block+%uB %s: R=1..%u row t == 1-row (G0; first bad "
          "R=%u), V2 == %s=1 BITWISE (first bad R=%u)",
          tag.c_str(), c.n, c.k, L, int(elig), c.xs, c.off, c.ys, c.sb_off, c.f32 ? "F32" : "BF16", max_rows, bad_g0,
          rb_env, bad_rb);
    return elig;
}

void p18_gemv(uint32_t trials) {
    // L = 32 (16 rows / block), 16, 8, 4, 2 (256 rows / block); odd N, N = rows / block +- 1, n = 1, partial passes
    // (K = 960 / 1088 / 1600), K = 16384 (global activations), F32, L = 64 and s_block + 2 B (rollback kernel).
    static const P18Gemv kFixed[] = {
        {4096u, 2048u, 2048u, 0u, 0u, 4096u, false}, {2048u, 512u, 514u, 4u, 0u, 2051u, false},
        {8192u, 256u, 264u, 8u, 0u, 8192u, false},   {640u, 2048u, 2050u, 0u, 0u, 643u, true},
        {17u, 64u, 66u, 4u, 0u, 17u, false},         {255u, 128u, 128u, 0u, 0u, 258u, false},
        {257u, 64u, 72u, 8u, 0u, 257u, true},        {33u, 1024u, 1030u, 4u, 0u, 33u, false},
        {15u, 1984u, 1984u, 0u, 0u, 16u, false},     {1u, 512u, 514u, 4u, 0u, 1u, false},
        {520u, 16384u, 16386u, 4u, 0u, 520u, false}, {65u, 256u, 256u, 0u, 0u, 68u, true},
        {136u, 192u, 194u, 0u, 0u, 136u, false},     {100u, 1088u, 1096u, 8u, 0u, 101u, false},
        {77u, 1600u, 1602u, 4u, 0u, 77u, true},      {48u, 960u, 960u, 0u, 0u, 48u, false},
        {600u, 4096u, 4104u, 0u, 0u, 600u, false},   {512u, 2048u, 2048u, 0u, 0u, 512u, false},
        {1000u, 2048u, 2050u, 4u, 2u, 1003u, false},   {4096u, 2048u, 2048u, 0u, 2u, 4099u, true},
    };
    uint32_t n_elig = 0u, n_cases = 0u;
    for (const P18Gemv& c : kFixed) {
        n_elig += p18_gemv_case(fmt("P18c[%u]", n_cases), c) ? 1u : 0u;
        ++n_cases;
    }
    for (uint32_t t = 0u; t < trials; ++t) {
        P18Gemv c{};
        c.n      = g_rng.range(1u, 700u);
        c.k      = 64u * g_rng.range(1u, 40u);
        c.xs     = (t % 3u) == 0u ? c.k : ((t % 3u) == 1u ? c.k + 2u * g_rng.range(1u, 3u) : c.k + 8u);
        c.off    = 4u * g_rng.below(3u);
        c.sb_off = 0u;
        c.ys     = c.n + g_rng.below(4u);
        c.f32    = g_rng.below(2u) == 0u;
        n_elig += p18_gemv_case(fmt("P18c random[%u]", t), c) ? 1u : 0u;
        ++n_cases;
    }
    check(n_elig >= 16u, "P18c %u of %u GEMV cases V2-eligible (>= 16: the parity checks are not vacuous)", n_elig,
          n_cases);
}

// (c') fused HcWrite (rolled row loop of qw4_nvfp4_gemv_v18): y + hc_x V2 == rollback BITWISE for R = 1..4.
void p18_gemv_hc(uint32_t n, uint32_t k, uint32_t hc_count, uint32_t max_rows = kP18Rows,
                 const char* rb_env = nv::kNvfp4GemvV2DisableEnv) {
    const NvMat    m   = make_nvmat(n, k, 0u, 0u);
    const uint32_t xs  = k + 6u, ys = n + 3u, hs = hc_count * n + 2u, is = hc_count + 1u;
    const XAct     x   = make_xact(k, xs, 4u);
    uint32_t       bad = 0u;
    p17_flag(nv::kNvfp4GemvV2DisableEnv, false);
    p17_flag(nv::kR56V18ExactDisableEnv, false);
    for (uint32_t R = 1u; R <= max_rows; ++R) {
        const uint64_t              hc_elems = uint64_t(R - 1u) * hs + uint64_t(hc_count) * n;
        const uint64_t              y_elems  = uint64_t(R - 1u) * ys + n;
        const std::vector<uint16_t> hc0      = rand_bf16(size_t(hc_elems), -2.0f, 2.0f);
        const Buf injb = upload(rand_bf16(size_t(uint64_t(R - 1u) * is + hc_count), 0.0f, 2.0f));
        Buf       y[2] = {make_buf(y_elems * 2u), make_buf(y_elems * 2u)};
        Buf       h[2] = {upload(hc0), upload(hc0)};
        bool      ok   = true;
        for (uint32_t v = 0u; v < 2u; ++v) {
            nv::Nvfp4GemvArgs a = p13_gemv(m, x.rows(0u, R), y[v].view(), R, n, k, xs);
            a.y_stride          = ys;
            a.hc_x              = h[v].view();
            a.hc_inj            = injb.view();
            a.hc_fuse           = true;
            a.hc_count          = hc_count;
            a.hc_row_stride     = hs;
            a.inj_stride        = is;
            p17_flag(rb_env, v == 1u);
            ok = p13_run_gemv(a).ok() && ok;
            p17_flag(rb_env, false);
        }
        ok = ok && same(y[0], y[1], y_elems * 2u) && same(h[0], h[1], hc_elems * 2u) && guards_ok(y[0]) &&
             guards_ok(y[1]) && guards_ok(h[0]) && guards_ok(h[1]) && guards_ok(injb);
        if (!ok && bad == 0u) {
            bad = R;
        }
    }
    check(bad == 0u,
          "P18c/P19 hc_fuse n=%u k=%u L=%u hc_count=%u xs=%u ys=%u hs=%u is=%u: y / hc_x V2 == %s=1 BITWISE, R=1..%u "
          "(first bad R=%u)",
          n, k, nv::detail::nvfp4_v16_lanes(n, k), hc_count, xs, ys, hs, is, rb_env, max_rows, bad);
}

// (d) nvfp4_gemv_multi_exact: V2-eligible + rollback partitions (L = 64, s_block + 2 B) split into two launches.
// Multi (V2) == multi (rollback) == separate nvfp4_gemv_exact calls, BITWISE, R = 1..4.
void p18_multi_case(const std::string& nm, uint32_t k, const std::vector<uint32_t>& ns, uint32_t sb_off_last,
                    uint32_t max_rows = kP18Rows, const char* rb_env = nv::kNvfp4GemvV2DisableEnv) {
    p17_flag(nv::kNvfp4GemvV2DisableEnv, false);
    p17_flag(nv::kR56V18ExactDisableEnv, false);
    std::vector<NvMat>    mats;
    std::vector<uint32_t> ys;
    std::string           geo;
    for (size_t i = 0; i < ns.size(); ++i) {
        mats.push_back(make_nvmat(ns[i], k, 0u, (i + 1u == ns.size()) ? sb_off_last : 0u));
        ys.push_back(ns[i] + ((i & 1u) != 0u ? 5u : 0u));
        geo += fmt("%u(L%u) ", ns[i], nv::detail::nvfp4_v16_lanes(ns[i], k));
    }
    const XAct x   = make_xact(k, k + 2u, 4u);
    uint32_t   bad = 0u;
    for (uint32_t R = 1u; R <= max_rows; ++R) {
        std::vector<Buf> yv, yr, ysep;
        for (size_t i = 0; i < ns.size(); ++i) {
            const uint64_t b = (uint64_t(R - 1u) * ys[i] + ns[i]) * 2u;
            yv.push_back(make_buf(b));
            yr.push_back(make_buf(b));
            ysep.push_back(make_buf(b));
        }
        bool ok = true;
        for (uint32_t v = 0u; v < 2u; ++v) {
            nv::Nvfp4MultiGemvArgs a{};
            a.x        = x.rows(0u, R);
            a.rows     = R;
            a.k        = k;
            a.x_stride = x.xs;
            for (size_t i = 0; i < ns.size(); ++i) {
                a.add(mats[i].w, mats[i].sb, mats[i].st, (v == 0u ? yv[i] : yr[i]).view(), ns[i], ys[i], mats[i].ts);
            }
            p17_flag(rb_env, v == 1u);
            ok = run_frame([&](CudaStream& s) { return nv::nvfp4_gemv_multi_exact(s, a); }).ok() && ok;
            p17_flag(rb_env, false);
        }
        for (size_t i = 0; i < ns.size(); ++i) {
            nv::Nvfp4GemvArgs g = p13_gemv(mats[i], x.rows(0u, R), ysep[i].view(), R, ns[i], k, x.xs);
            g.y_stride          = ys[i];
            ok = p13_run_gemv(g).ok() && ok && same(yv[i], yr[i], yv[i].bytes) && same(yv[i], ysep[i], yv[i].bytes) &&
                 guards_ok(yv[i]) && guards_ok(yr[i]) && guards_ok(ysep[i]);
        }
        if (!ok && bad == 0u) {
            bad = R;
        }
    }
    check(bad == 0u,
          "%s k=%u [%s] s_block_last+%uB: multi V2 == %s=1 == separate calls BITWISE, R=1..%u (first bad R=%u)",
          nm.c_str(), k, geo.c_str(), sb_off_last, rb_env, max_rows, bad);
}

// (e) nvfp4_moe_exact R = 1..4: V2 == STATOR_NO_V18_MOE_EXACT_V2=1 (out, hc_x, routing, h, y_experts) and G0 (R-row ==
// 1-row calls; rows == 1 => direct-slot V2 launches with union_count == nullptr). Then direct nvfp4_moe_gate_up_exact
// on a strided (D + 2), +4 B copy of x and nvfp4_moe_down_exact on a +4 B copy of h (non-16B activation rows) with a
// host-built union, V2 and rollback: BITWISE == the layer's h / y_experts. Returns whether gate_up or down is V2-eligible.
bool p18_moe_case(const std::string& nm, uint32_t E, uint32_t topk, uint32_t D, uint32_t I, Router mode, bool gu_l64,
                  uint32_t max_rows = kP18Rows, const char* rb_env = nv::kMoeExactV2DisableEnv) {
    const QMoe     m  = make_qmoe(E, topk, D, I, 64u, mode);
    // The launcher's live lanes (v0.12.0 GU_L32 flag set below + the v0.24.0 TP = 2 override, as currently set).
    p17_flag(nv::kMoeGuL32DisableEnv, gu_l64);
    const uint32_t Lg = nv::detail::v24_moe_gate_up_lanes(I, D);
    const uint32_t Ld = nv::detail::nvfp4_v16_moe_down_lanes(D, I, true);
    const bool     eg = nv::detail::nvfp4_v18_lanes_ok(Lg), ed = nv::detail::nvfp4_v18_lanes_ok(Ld);
    const std::string tag = fmt("%s E=%u k=%u D=%u I=%u %s gate_up L=%u (V2=%d) down L=%u (V2=%d)%s [rb %s]", nm.c_str(),
                                E, topk, D, I, router_name(mode), Lg, int(eg), Ld, int(ed),
                                gu_l64 ? " [STATOR_NO_V12_MOE_GU_L32=1]" : "", rb_env);
    p17_flag(nv::kMoeExactV2DisableEnv, false);
    p17_flag(nv::kR56V18ExactDisableEnv, false);
    Act        act = make_act(max_rows, D);
    const auto run = [&](Scr& S, const Buf& o, const Buf& h, uint32_t r0, uint32_t rows) {
        return run_exact(layer_args(m, S, act.xb.at(uint64_t(r0) * D * 2u, uint64_t(rows) * D * 2u),
                                    o.at(uint64_t(r0) * D * 2u, uint64_t(rows) * D * 2u),
                                    h.at(uint64_t(r0) * kHc * D * 2u, uint64_t(rows) * kHc * D * 2u),
                                    act.injb.at(uint64_t(r0) * kHc * 2u, uint64_t(rows) * kHc * 2u), rows, true, false),
                         false);
    };
    p17_flag(nv::kMoeGuL32DisableEnv, gu_l64);
    // 1-row references (V2): out / hc_x rows + per-row h / y_experts slots.
    const uint64_t       hrow = uint64_t(topk) * I * 2u, yrow = uint64_t(topk) * D * 2u;
    std::vector<uint8_t> h1(size_t(hrow * max_rows)), ye1(size_t(yrow * max_rows));
    Scr                  S1  = make_scr(m, 1u);
    Buf                  o1  = make_buf(uint64_t(max_rows) * D * 2u), hc1 = upload(act.hc0);
    bool                 ok1 = true;
    for (uint32_t t = 0u; t < max_rows; ++t) {
        ok1 = run(S1, o1, hc1, t, 1u).ok() && ok1;
        std::memcpy(h1.data() + t * hrow, S1.h.as<uint8_t>(), size_t(hrow));
        std::memcpy(ye1.data() + t * yrow, S1.ye.as<uint8_t>(), size_t(yrow));
    }
    ok1 = ok1 && guards_ok(o1) && guards_ok(hc1) && scr_guards_ok(S1);
    uint32_t bad_rb = 0u, bad_g0 = 0u, bad_dir = 0u;
    for (uint32_t R = 1u; R <= max_rows; ++R) {
        const uint64_t P  = uint64_t(R) * topk;
        Scr            Sv = make_scr(m, R), Sr = make_scr(m, R);
        Buf            ov = make_buf(uint64_t(R) * D * 2u), orb = make_buf(uint64_t(R) * D * 2u);
        Buf            hv = upload(act.hc0), hr = upload(act.hc0);
        const Status   sv = run(Sv, ov, hv, 0u, R);
        p17_flag(rb_env, true);
        const Status sr = run(Sr, orb, hr, 0u, R);
        p17_flag(rb_env, false);
        const bool rb = sv.ok() && sr.ok() && same(ov, orb, uint64_t(R) * D * 2u) &&
                        same(hv, hr, uint64_t(R) * kHc * D * 2u) && same(Sv.ids, Sr.ids, P * 4u) &&
                        same(Sv.weights, Sr.weights, P * 2u) && same(Sv.h, Sr.h, P * I * 2u) &&
                        same(Sv.ye, Sr.ye, P * D * 2u) && guards_ok(ov) && guards_ok(orb) && guards_ok(hv) &&
                        guards_ok(hr) && scr_guards_ok(Sv) && scr_guards_ok(Sr);
        const bool g0 = ok1 && sv.ok() && same(ov, o1, uint64_t(R) * D * 2u) &&
                        same(hv, hc1, uint64_t(R) * kHc * D * 2u) &&
                        same_host(Sv.h.as<uint8_t>(), h1.data(), size_t(P * I * 2u)) &&
                        same_host(Sv.ye.as<uint8_t>(), ye1.data(), size_t(P * D * 2u));
        // Host union of the valid routed experts (first-appearance order), independent of moe_union / rows == 1 skip.
        std::vector<int32_t> uni;
        const int32_t*       idp = Sv.ids.as<int32_t>();
        for (uint64_t i = 0; i < P; ++i) {
            const int32_t e = idp[i];
            if (e >= 0 && uint32_t(e) < E && std::find(uni.begin(), uni.end(), e) == uni.end()) {
                uni.push_back(e);
            }
        }
        const std::vector<uint32_t> ucnt = {uint32_t(uni.size())};
        uni.resize(size_t(P), -1);
        const Buf ub = upload(uni), cb = upload(ucnt);
        // Strided (D + 2), +4 B x copy; +4 B h copy.
        const uint32_t        xs = D + 2u;
        std::vector<uint16_t> xh(2u + size_t(R) * xs, 0u), hh(2u + size_t(P) * I, 0u);
        for (uint32_t t = 0u; t < R; ++t) {
            std::copy(act.x.begin() + std::ptrdiff_t(size_t(t) * D), act.x.begin() + std::ptrdiff_t(size_t(t + 1u) * D),
                      xh.begin() + std::ptrdiff_t(2u + size_t(t) * xs));
        }
        std::memcpy(hh.data() + 2u, Sv.h.as<uint8_t>(), size_t(P * I * 2u));
        const Buf xb = upload(xh), hb = upload(hh);
        bool      dir = sv.ok();
        for (uint32_t v = 0u; v < 2u; ++v) {
            Buf hd = make_buf(P * I * 2u), yd = make_buf(P * D * 2u);
            p17_flag(rb_env, v == 1u);
            const Status sd = run_frame([&](CudaStream& s) {
                nv::Nvfp4MoeGateUpArgs gu{};
                gu.x           = xb.at(4u, (uint64_t(R - 1u) * xs + D) * 2u);
                gu.ids         = Sv.ids.view();
                gu.union_ids   = ub.view();
                gu.union_count = cb.view();
                gu.h           = hd.view();
                gu.ew          = m.ew;
                gu.rows        = R;
                gu.top_k       = topk;
                gu.x_stride    = xs;
                Status e       = nv::nvfp4_moe_gate_up_exact(s, gu);
                if (e.ok()) {
                    nv::Nvfp4MoeDownArgs dn{};
                    dn.h           = hb.at(4u, P * I * 2u);
                    dn.ids         = Sv.ids.view();
                    dn.weights     = Sv.weights.view();
                    dn.union_ids   = ub.view();
                    dn.union_count = cb.view();
                    dn.y           = yd.view();
                    dn.ew          = m.ew;
                    dn.rows        = R;
                    dn.top_k       = topk;
                    e              = nv::nvfp4_moe_down_exact(s, dn);
                }
                return e;
            });
            p17_flag(rb_env, false);
            dir = dir && sd.ok() && same(hd, Sv.h, P * I * 2u) && same(yd, Sv.ye, P * D * 2u) && guards_ok(hd) &&
                  guards_ok(yd) && guards_ok(xb) && guards_ok(hb);
        }
        if (!rb && bad_rb == 0u) {
            bad_rb = R;
        }
        if (!g0 && bad_g0 == 0u) {
            bad_g0 = R;
        }
        if (!dir && bad_dir == 0u) {
            bad_dir = R;
        }
    }
    p17_flag(nv::kMoeGuL32DisableEnv, false);
    check(bad_rb == 0u, "%s: R=1..%u out / hc_x / ids / weights / h / y_experts V2 == %s=1 BITWISE (first bad R=%u)",
          tag.c_str(), max_rows, rb_env, bad_rb);
    check(bad_g0 == 0u, "%s: R=1..%u rows (out, hc_x, h, y_experts) == 1-row calls BITWISE (G0; first bad R=%u)",
          tag.c_str(), max_rows, bad_g0);
    check(bad_dir == 0u,
          "%s: direct gate_up (x_stride=%u, x+4B) / down (h+4B), V2 and rollback, == layer h / y_experts BITWISE "
          "(first bad R=%u)",
          tag.c_str(), D + 2u, bad_dir);
    return eg || ed;
}

void p18_moe() {
    uint32_t n_elig = 0u;
    n_elig += p18_moe_case("P18e Qwen4", 16u, 8u, 2048u, 512u, Router::Normal, false) ? 1u : 0u;
    n_elig += p18_moe_case("P18e Qwen4 (n_act = R)", 16u, 8u, 2048u, 512u, Router::Zero, false) ? 1u : 0u;
    n_elig += p18_moe_case("P18e Qwen4 (tied)", 16u, 8u, 2048u, 512u, Router::Tied, false) ? 1u : 0u;
    n_elig += p18_moe_case("P18e small", 8u, 4u, 256u, 256u, Router::Normal, false) ? 1u : 0u;
    n_elig += p18_moe_case("P18e partial block", 4u, 4u, 128u, 192u, Router::Normal, false) ? 1u : 0u;
    n_elig += p18_moe_case("P18e L=2 partial block", 6u, 3u, 64u, 320u, Router::Zero, false) ? 1u : 0u;
    n_elig += p18_moe_case("P18e Qwen4 gate_up L=64", 16u, 8u, 2048u, 512u, Router::Normal, true) ? 1u : 0u;
    check(n_elig >= 6u, "P18e %u of 7 MoE cases have a V2-eligible projection (parity checks not vacuous)", n_elig);
}

void prop_v18(uint32_t trials) {
    section("P18 v0.18.0 vec16 V2 exact GEMV / routed experts R=1..4 (0-bit == rollback, G0 rows-exact, LOCAL: 0)");
    begin_property(18);
    p18_flags_live();
    p18_local();
    p18_gemv(trials);
    p18_gemv_hc(72u, 128u, 4u);
    p18_gemv_hc(256u, 2048u, 5u);
    p18_gemv_hc(136u, 256u, 2u);
    p18_gemv_hc(4096u, 2048u, 3u);
    p18_multi_case("P18d QKV", 2048u, {4096u, 512u, 512u}, 0u);
    p18_multi_case("P18d mixed", 2048u, {4096u, 640u, 512u, 2048u}, 2u);
    p18_multi_case("P18d sub-warp", 512u, {2048u, 100u, 7u}, 0u);
    p18_multi_case("P18d sub-warp", 256u, {8192u, 64u}, 2u);
    p18_moe();
}

// =================================================================================================================
// P19 v0.19.0 rows 5..6 on the V2 kernels (qw4_nvfp4_gemv_v18<5 | 6>, qw4_nvfp4_moe_{gate_up,down}_v18<5 | 6>) and the
// zero-predicate vec16 kernels (qw4_nvfp4_{gemv,swiglu}_v16<5 | 6, true>): BITWISE == the v0.9.0 `<8, false>` rollback
// (STATOR_NO_V19_R56_V18_EXACT=1) == STATOR_NO_V18_* rollbacks, G0 rows-exact R = 1..6, every staging regime (FP32 /
// BF16 / opt-in BF16 / global __ldg), LOCAL: 0 and <= 128 registers.
// =================================================================================================================
constexpr uint32_t kP19Rows = nv::detail::kNvfp4V19MaxRows; // R = 1..6
static_assert(kP19Rows == 6u && kP19Rows > kP18Rows, "P19 covers rows 5..6 beyond the v0.18.0 range");

// (a) STATOR_NO_V19_R56_V18_EXACT re-read on every call, v0.18.0 spelling, independent of the v0.18.0 flags.
void p19_flags_live() {
    P17Env             g0(nv::kR56V18ExactDisableEnv), g1(nv::kNvfp4GemvV2DisableEnv), g2(nv::kMoeExactV2DisableEnv);
    static const char* kDisable[] = {"1", "yes", "false", "", "true", "2"};
    bool               ok         = true;
    unsetenv(nv::kR56V18ExactDisableEnv);
    unsetenv(nv::kNvfp4GemvV2DisableEnv);
    unsetenv(nv::kMoeExactV2DisableEnv);
    ok = ok && nv::r56_v18_exact_enabled();
    for (const char* v : kDisable) {
        setenv(nv::kR56V18ExactDisableEnv, v, 1);
        ok = ok && !nv::r56_v18_exact_enabled() && nv::nvfp4_gemv_v2_enabled() && nv::moe_exact_v2_enabled();
        unsetenv(nv::kR56V18ExactDisableEnv);
        ok = ok && nv::r56_v18_exact_enabled();
        setenv(nv::kNvfp4GemvV2DisableEnv, v, 1);
        setenv(nv::kMoeExactV2DisableEnv, v, 1);
        ok = ok && nv::r56_v18_exact_enabled(); // independent of the v0.18.0 flags
        unsetenv(nv::kNvfp4GemvV2DisableEnv);
        unsetenv(nv::kMoeExactV2DisableEnv);
    }
    setenv(nv::kR56V18ExactDisableEnv, "0", 1);
    ok = ok && nv::r56_v18_exact_enabled();
    unsetenv(nv::kR56V18ExactDisableEnv);
    ok = ok && nv::r56_v18_exact_enabled();
    check(ok, "P19a STATOR_NO_V19_R56_V18_EXACT re-read live, independent of the v0.18.0 flags, unset / '0' => rows 5..6 "
              "on V2, '1' / 'yes' / 'false' / '' / 'true' / '2' => rollback");
    // Host geometry == kernel constants (the static_asserts in the header pin the same; this is the runtime echo).
    const bool geo = nv::detail::nvfp4_v18_max_rows(true) == 6u && nv::detail::nvfp4_v18_max_rows(false) == 4u &&
                     nv::detail::nvfp4_v18_gemv_n(5u) == 1u && nv::detail::nvfp4_v18_gemv_n(6u) == 1u &&
                     nv::detail::nvfp4_v18_gemv_n(4u) == nv::detail::kNvfp4V18GemvN &&
                     nv::detail::nvfp4_v18_gate_up_n(6u) == 1u && nv::detail::nvfp4_v18_down_n(6u) == 1u;
    check(geo, "P19a V2 rows 5..6 geometry: max rows 6 (4 on rollback), GEMV / gate_up / down N = 1");
}

// (b) LOCAL: 0 on all 10 rows-5..6 kernels, <= 128 registers on the 6 V2 (__launch_bounds__(256, 2)) kernels.
void p19_local() {
    uint32_t     mx = 0xFFFFFFFFu, mr = 0u, n = 0u;
    const Status st = nv::detail::nvfp4_exact_v19_local_bytes_for_test(&mx, &mr, &n);
    check(st.ok() && n == 10u && mx == 0u,
          "P19b gemv_v18 / moe_gate_up_v18 / moe_down_v18 <5|6> + gemv_v16 / swiglu_v16 <5|6, true> (%u inspected): max "
          "localSizeBytes = %u (LOCAL: 0, no dynamically indexed local arrays) (%s)",
          n, mx, st.message.c_str());
    check(st.ok() && n == 10u && mr > 0u && mr <= 128u,
          "P19b V2 <5|6> kernels: max numRegs = %u (<= 128, __launch_bounds__(256, 2)) (%s)", mr, st.message.c_str());
}

// (c) GEMV R = 1..6 against BOTH rollbacks (the v0.19.0 flag => `<8, false>` / `<R, true>` at R = 5, 6; the v0.18.0 flag
// => the whole v0.9.0 path incl. `<5|6, true>`), covering FP32 (R * k * 4 <= 32 KiB), BF16, opt-in BF16 (> 32 KiB,
// <= cap: R = 5, 6 at k = 4096 is 40 / 48 KiB) and global (R * k * 2 > 64 KiB: k = 6144, 8192) staging.
void p19_gemv(uint32_t trials) {
    static const P18Gemv kFixed[] = {
        {4096u, 2048u, 2048u, 0u, 0u, 4096u, false}, // Qwen4 q/o-like, L = 32, BF16 staging (20 / 24 KiB)
        {512u, 2048u, 2050u, 4u, 0u, 515u, false},   // L = 32, x + 4 B, strided
        {640u, 4096u, 4096u, 0u, 0u, 643u, true},    // opt-in staging 40 / 48 KiB, F32 out
        {2048u, 4096u, 4104u, 8u, 0u, 2048u, false}, // opt-in staging, x + 8 B
        {300u, 6144u, 6146u, 4u, 0u, 300u, false},   // R = 5, 6: 60 / 72 KiB > 64 KiB opt-in => global __ldg (R = 5 BF16)
        {96u, 8192u, 8192u, 0u, 0u, 97u, true},      // global
        {1024u, 1024u, 1024u, 0u, 0u, 1024u, false}, // FP32 staging (R * k * 4 = 20 / 24 KiB)
        {17u, 64u, 66u, 4u, 0u, 17u, false},         // L = 2, tiny
        {255u, 128u, 128u, 0u, 0u, 258u, false},     // L = 4, partial block
        {33u, 1088u, 1096u, 8u, 0u, 33u, true},      // partial passes
        {1000u, 2048u, 2050u, 4u, 2u, 1003u, false}, // s_block + 2 B => non-V2: zero-predicate <5|6, true> vs <8, false>
        {48u, 4096u, 4096u, 0u, 0u, 48u, false},     // L = 64 => non-V2 partition
    };
    uint32_t n_elig = 0u, n_cases = 0u;
    for (const P18Gemv& c : kFixed) {
        n_elig += p18_gemv_case(fmt("P19c[%u]", n_cases), c, kP19Rows, nv::kR56V18ExactDisableEnv) ? 1u : 0u;
        (void)p18_gemv_case(fmt("P19c[%u]/v18", n_cases), c, kP19Rows, nv::kNvfp4GemvV2DisableEnv);
        ++n_cases;
    }
    for (uint32_t t = 0u; t < trials; ++t) {
        P18Gemv c{};
        c.n      = g_rng.range(1u, 700u);
        c.k      = 64u * g_rng.range(1u, 112u); // up to 7168: every staging regime at R = 5, 6
        c.xs     = (t % 3u) == 0u ? c.k : ((t % 3u) == 1u ? c.k + 2u * g_rng.range(1u, 3u) : c.k + 8u);
        c.off    = 4u * g_rng.below(3u);
        c.sb_off = (t % 5u) == 4u ? 2u : 0u;
        c.ys     = c.n + g_rng.below(4u);
        c.f32    = g_rng.below(2u) == 0u;
        n_elig += p18_gemv_case(fmt("P19c random[%u]", t), c, kP19Rows, nv::kR56V18ExactDisableEnv) ? 1u : 0u;
        ++n_cases;
    }
    check(n_elig >= 8u, "P19c %u of %u GEMV cases V2-eligible (>= 8: the R = 5, 6 parity checks are not vacuous)",
          n_elig, n_cases);
    // The opt-in BF16 regime is only exercised if the armed cap admits R = 6 x k = 4096 (48 KiB) staging.
    uint32_t cap = 0u;
    check(nv::detail::gemv16_smem_cap_cached(&cap) && cap >= 6u * 4096u * 2u,
          "P19c armed opt-in cap = %u B >= 48 KiB (R = 6, k = 4096 stages BF16 in SMEM on the V2 <6> kernel)", cap);
}

// (d) Fused SwiGLU GEMV R = 1..6: g / u / h with the v0.19.0 flag on (`<5|6, true>`) == off (`<8, false>`), BITWISE,
// and R-row h == 1-row h (G0).
void p19_swiglu_case(const std::string& nm, uint32_t n, uint32_t k, uint32_t xs, uint32_t off) {
    const NvMat g  = make_nvmat(n, k, 0u, 0u);
    const NvMat u  = make_nvmat(n, k, 0u, 0u);
    const XAct  x  = make_xact(k, xs, off);
    const auto  sw = [&](uint32_t r0, uint32_t R, const Buf& bg, const Buf& bu, const Buf& bh) {
        nv::Nvfp4SwigluGemvArgs a{};
        a.x                 = x.rows(r0, R);
        a.w_gate            = g.w;
        a.s_gate_block      = g.sb;
        a.s_gate_tensor     = g.st;
        a.gate_tensor_scale = g.ts;
        a.w_up              = u.w;
        a.s_up_block        = u.sb;
        a.s_up_tensor       = u.st;
        a.up_tensor_scale   = u.ts;
        a.g                 = bg.view();
        a.u                 = bu.view();
        a.h                 = bh.view();
        a.rows              = R;
        a.n                 = n;
        a.k                 = k;
        a.x_stride          = R > 1u ? xs : 0u;
        return run_frame([&](CudaStream& s) { return nv::nvfp4_swiglu_gemv_exact(s, a); });
    };
    p17_flag(nv::kR56V18ExactDisableEnv, false);
    std::vector<uint16_t> h1(size_t(kP19Rows) * n);
    bool                  ok1 = true;
    for (uint32_t r = 0; r < kP19Rows; ++r) {
        Buf bg = make_buf(uint64_t(n) * 2u), bu = make_buf(uint64_t(n) * 2u), bh = make_buf(uint64_t(n) * 2u);
        ok1    = ok1 && sw(r, 1u, bg, bu, bh).ok() && guards_ok(bh);
        std::memcpy(h1.data() + size_t(r) * n, bh.as<uint16_t>(), size_t(n) * 2u);
    }
    uint32_t bad = 0u;
    for (uint32_t R = 1u; R <= kP19Rows; ++R) {
        const uint64_t bytes = uint64_t(R) * n * 2u;
        Buf            vg = make_buf(bytes), vu = make_buf(bytes), vh = make_buf(bytes);
        Buf            rg = make_buf(bytes), ru = make_buf(bytes), rh = make_buf(bytes);
        const Status   sv = sw(0u, R, vg, vu, vh);
        p17_flag(nv::kR56V18ExactDisableEnv, true);
        const Status sr = sw(0u, R, rg, ru, rh);
        p17_flag(nv::kR56V18ExactDisableEnv, false);
        const bool ok = ok1 && sv.ok() && sr.ok() && same(vg, rg, bytes) && same(vu, ru, bytes) && same(vh, rh, bytes) &&
                        same_host(vh.as<uint16_t>(), h1.data(), size_t(bytes)) && guards_ok(vg) && guards_ok(vu) &&
                        guards_ok(vh) && guards_ok(rg) && guards_ok(ru) && guards_ok(rh);
        if (!ok && bad == 0u) {
            bad = R;
        }
    }
    check(bad == 0u,
          "%s n=%u k=%u L=%u xs=%u x+%uB: fused SwiGLU g / u / h <R, true> == STATOR_NO_V19_R56_V18_EXACT=1 <8, false> "
          "BITWISE and R-row == 1-row (G0), R=1..6 (first bad R=%u)",
          nm.c_str(), n, k, nv::detail::nvfp4_v16_lanes(n, k), xs, off, bad);
}

void p19_moe() {
    uint32_t n_elig = 0u;
    // Rows 5..6 vs the v0.19.0 rollback (v16<8>) AND vs the v0.18.0 rollback (v16<8> for every R).
    for (const char* rb : {nv::kR56V18ExactDisableEnv, nv::kMoeExactV2DisableEnv}) {
        n_elig += p18_moe_case("P19e Qwen4", 16u, 8u, 2048u, 512u, Router::Normal, false, kP19Rows, rb) ? 1u : 0u;
        n_elig += p18_moe_case("P19e Qwen4 (n_act = R)", 16u, 8u, 2048u, 512u, Router::Zero, false, kP19Rows, rb)
                      ? 1u
                      : 0u;
        n_elig += p18_moe_case("P19e Qwen4 (tied)", 16u, 8u, 2048u, 512u, Router::Tied, false, kP19Rows, rb) ? 1u : 0u;
    }
    n_elig += p18_moe_case("P19e small", 8u, 4u, 256u, 256u, Router::Normal, false, kP19Rows,
                           nv::kR56V18ExactDisableEnv)
                  ? 1u
                  : 0u;
    n_elig += p18_moe_case("P19e partial block", 4u, 4u, 128u, 192u, Router::Zero, false, kP19Rows,
                           nv::kR56V18ExactDisableEnv)
                  ? 1u
                  : 0u;
    n_elig += p18_moe_case("P19e L=2 partial block", 6u, 3u, 64u, 320u, Router::Zero, false, kP19Rows,
                           nv::kR56V18ExactDisableEnv)
                  ? 1u
                  : 0u;
    n_elig += p18_moe_case("P19e I=1024", 8u, 4u, 2048u, 1024u, Router::Normal, false, kP19Rows,
                           nv::kR56V18ExactDisableEnv)
                  ? 1u
                  : 0u;
    n_elig += p18_moe_case("P19e Qwen4 gate_up L=64", 16u, 8u, 2048u, 512u, Router::Normal, true, kP19Rows,
                           nv::kR56V18ExactDisableEnv)
                  ? 1u
                  : 0u;
    check(n_elig >= 9u, "P19e %u of 11 MoE cases have a V2-eligible projection (parity checks not vacuous)", n_elig);
}

void prop_v19(uint32_t trials) {
    section("P19 v0.19.0 V2 / zero-predicate exact kernels R=5..6 (0-bit == <8, false> rollback, G0 R=1..6, LOCAL: 0)");
    begin_property(19);
    p19_flags_live();
    p19_local();
    p19_gemv(trials);
    p18_gemv_hc(72u, 128u, 4u, kP19Rows, nv::kR56V18ExactDisableEnv);
    p18_gemv_hc(256u, 2048u, 5u, kP19Rows, nv::kR56V18ExactDisableEnv);
    p18_gemv_hc(4096u, 2048u, 3u, kP19Rows, nv::kR56V18ExactDisableEnv);
    p18_gemv_hc(512u, 4096u, 4u, kP19Rows, nv::kR56V18ExactDisableEnv); // opt-in staging + fused HcWrite
    p18_multi_case("P19d QKV", 2048u, {4096u, 512u, 512u}, 0u, kP19Rows, nv::kR56V18ExactDisableEnv);
    p18_multi_case("P19d mixed", 2048u, {4096u, 640u, 512u, 2048u}, 2u, kP19Rows, nv::kR56V18ExactDisableEnv);
    p18_multi_case("P19d mixed/v18", 2048u, {4096u, 640u, 512u, 2048u}, 2u, kP19Rows, nv::kNvfp4GemvV2DisableEnv);
    p18_multi_case("P19d sub-warp", 512u, {2048u, 100u, 7u}, 0u, kP19Rows, nv::kR56V18ExactDisableEnv);
    p18_multi_case("P19d L=64 rest", 4096u, {2048u, 48u}, 0u, kP19Rows, nv::kR56V18ExactDisableEnv);
    p19_swiglu_case("P19f Qwen4 shared", 512u, 2048u, 2048u, 0u);
    p19_swiglu_case("P19f strided", 384u, 1024u, 1030u, 4u);
    p19_swiglu_case("P19f opt-in", 256u, 4096u, 4096u, 0u);
    p19_swiglu_case("P19f global", 64u, 8192u, 8200u, 8u);
    p19_swiglu_case("P19f L=2", 40u, 64u, 66u, 4u);
    p19_moe();
    p17_flag(nv::kR56V18ExactDisableEnv, false);
}

// =================================================================================================================
// P20: v0.19.0 FP8 epilogue V2 & MoE combine V2 (bitwise == STATOR_NO_V19_FP8_EPILOGUE_V2=1 rollback)
// =================================================================================================================
inline constexpr const char* kFp8EpilogueV2DisableEnv = "STATOR_NO_V19_FP8_EPILOGUE_V2";

bool p20_finite_bf16(const uint16_t* p, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if ((p[i] & 0x7F80u) == 0x7F80u) {
            return false;
        }
    }
    return true;
}

size_t p20_bit_diffs(const uint16_t* a, const uint16_t* b, size_t n) {
    size_t d = 0;
    for (size_t i = 0; i < n; ++i) {
        d += (a[i] != b[i]) ? 1u : 0u;
    }
    return d;
}

// ---- (d) FP8 epilogue V2 ------------------------------------------------------------------------------------------
struct P20Epi {
    uint32_t rows, n, k, y_pad, hc_count, hc_pad, inj_pad;
    bool     hc_fuse;
};

std::vector<uint8_t> p20_fp8_weights(size_t n) {
    std::vector<uint8_t> w(n);
    for (auto& b : w) { // finite E4M3 only (exponent field <= 11: |w| <= 30, never the 0x7F / 0xFF NaN codes)
        b = uint8_t((g_rng.below(2u) << 7) | (g_rng.below(12u) << 3) | g_rng.below(8u));
    }
    return w;
}

uint32_t p20_epi_case(const std::string& nm, const P20Epi& c) {
    const uint32_t ys = c.n + c.y_pad, hs = c.hc_count * c.n + c.hc_pad, is = c.hc_count + c.inj_pad;
    const std::vector<uint8_t>  hw  = p20_fp8_weights(size_t(c.n) * c.k);
    std::vector<float>          hrs(c.n);
    for (auto& v : hrs) {
        v = g_rng.unif(0.005f, 0.05f);
    }
    const std::vector<uint16_t> hx  = rand_bf16(size_t(c.rows) * c.k, -1.0f, 1.0f);
    const std::vector<uint16_t> hhc = rand_bf16(size_t(c.rows) * hs, -2.0f, 2.0f);
    const std::vector<uint16_t> hij = rand_bf16(size_t(c.rows) * is, 0.0f, 2.0f);
    const Buf wb = upload(hw), rsb = upload(hrs), xb = upload(hx), ijb = upload(hij);
    Buf       y[2], hcx[2], xf[2], xsc[2], raw[2];
    bool      took[2] = {false, false};
    Status    err[2];
    for (uint32_t v = 0u; v < 2u; ++v) {
        p17_flag(kFp8EpilogueV2DisableEnv, v == 1u);
        y[v]   = make_buf(uint64_t(c.rows) * ys * 2u);
        hcx[v] = c.hc_fuse ? upload(hhc) : make_buf(16u);
        xf[v]  = make_buf(uint64_t(c.rows) * c.k);
        xsc[v] = make_buf(uint64_t(c.rows) * 4u);
        raw[v] = make_buf(uint64_t(c.rows) * c.n * 4u);
        f8::Fp8RowGemvArgs a{};
        a.x             = xb.view();
        a.w             = wb.view();
        a.row_scale     = rsb.view();
        a.y             = y[v].view();
        a.hc_x          = hcx[v].view();
        a.hc_inj        = ijb.view();
        a.x_fp8         = xf[v].view();
        a.x_scale       = xsc[v].view();
        a.raw_f32       = raw[v].view();
        a.rows          = c.rows;
        a.n             = c.n;
        a.k             = c.k;
        a.y_stride      = ys;
        a.hc_fuse       = c.hc_fuse;
        a.hc_count      = c.hc_count;
        a.hc_row_stride = hs;
        a.inj_stride    = is;
        (void)run_frame([&](CudaStream& s) {
            took[v] = f8::fp8row_gemm_mma(s, a, &err[v]);
            return Status::Ok();
        });
    }
    p17_flag(kFp8EpilogueV2DisableEnv, false);
    if (!check(took[0] && took[1] && err[0].ok() && err[1].ok(), "%s: fp8row_gemm_mma taken (%s / %s)", nm.c_str(),
               err[0].message.c_str(), err[1].message.c_str())) {
        return 0u;
    }
    size_t dy = 0;
    bool   fin = true;
    for (uint32_t r = 0u; r < c.rows; ++r) {
        const uint16_t* a = y[0].as<uint16_t>() + size_t(r) * ys;
        const uint16_t* b = y[1].as<uint16_t>() + size_t(r) * ys;
        dy += p20_bit_diffs(a, b, c.n);
        fin = fin && p20_finite_bf16(b, c.n);
    }
    const size_t dh = c.hc_fuse ? p20_bit_diffs(hcx[0].as<uint16_t>(), hcx[1].as<uint16_t>(), size_t(c.rows) * hs) : 0u;
    check(dy == 0u && dh == 0u && fin,
          "%s: FP8 epilogue V2 == STATOR_NO_V19_FP8_EPILOGUE_V2=1 (0-bit y diffs=%zu hc_x diffs=%zu, rollback finite=%d)",
          nm.c_str(), dy, dh, int(fin));
    check(guards_ok(y[0]) && guards_ok(y[1]) && guards_ok(hcx[0]) && guards_ok(hcx[1]) && guards_ok(xf[0]) &&
              guards_ok(xf[1]) && guards_ok(raw[0]) && guards_ok(raw[1]),
          "%s: canaries intact", nm.c_str());
    return 1u;
}

uint32_t p20_mix_case(const std::string& nm, uint32_t rows, uint32_t d_model, uint32_t hc_count, uint32_t k,
                      bool from_rs) {
    const uint32_t n = hc_count * d_model;
    const std::vector<uint8_t>  hw = p20_fp8_weights(size_t(n) * k);
    std::vector<float>          hrs(n);
    for (auto& v : hrs) {
        v = g_rng.unif(0.005f, 0.05f);
    }
    std::vector<float> hrsf(size_t(rows) * hc_count);
    for (auto& v : hrsf) {
        v = g_rng.unif(0.1f, 2.0f);
    }
    const Buf wb = upload(hw), rsb = upload(hrs), xb = upload(rand_bf16(size_t(rows) * k, -1.0f, 1.0f));
    const Buf nb = upload(rand_bf16(size_t(rows) * n, -2.0f, 2.0f)), wnb = upload(rand_bf16(n, -0.5f, 0.5f));
    const Buf rfb = upload(hrsf);
    Buf       out[2], xf[2], xsc[2], raw[2];
    bool      took[2] = {false, false};
    Status    err[2];
    for (uint32_t v = 0u; v < 2u; ++v) {
        p17_flag(kFp8EpilogueV2DisableEnv, v == 1u);
        out[v] = make_buf(uint64_t(rows) * d_model * 2u);
        xf[v]  = make_buf(uint64_t(rows) * k);
        xsc[v] = make_buf(uint64_t(rows) * 4u);
        raw[v] = make_buf(uint64_t(rows) * n * 4u);
        f8::Fp8RowGemvArgs a{};
        a.x              = xb.view();
        a.w              = wb.view();
        a.row_scale      = rsb.view();
        a.x_fp8          = xf[v].view();
        a.x_scale        = xsc[v].view();
        a.raw_f32        = raw[v].view();
        a.rows           = rows;
        a.n              = n;
        a.k              = k;
        a.hc_mix_fuse    = true;
        a.hc_mix_out     = out[v].view();
        a.hc_mix_d_model = d_model;
        a.hc_mix_count   = hc_count;
        a.hc_mix_from_rs = from_rs;
        a.hc_mix_normed  = nb.view(); // ignored when from_rs
        a.hc_mix_x       = nb.view();
        a.hc_mix_rs      = rfb.view();
        a.hc_mix_w_norm  = wnb.view();
        (void)run_frame([&](CudaStream& s) {
            took[v] = f8::fp8row_gemm_mma(s, a, &err[v]);
            return Status::Ok();
        });
    }
    p17_flag(kFp8EpilogueV2DisableEnv, false);
    if (!check(took[0] && took[1] && err[0].ok() && err[1].ok(), "%s: fp8row_gemm_mma hc_mix taken (%s / %s)",
               nm.c_str(), err[0].message.c_str(), err[1].message.c_str())) {
        return 0u;
    }
    const size_t no = size_t(rows) * d_model;
    const size_t d  = p20_bit_diffs(out[0].as<uint16_t>(), out[1].as<uint16_t>(), no);
    check(d == 0u && p20_finite_bf16(out[1].as<uint16_t>(), no),
          "%s: hc_mix V2 == STATOR_NO_V19_FP8_EPILOGUE_V2=1 (0-bit, diffs=%zu)", nm.c_str(), d);
    check(guards_ok(out[0]) && guards_ok(out[1]) && guards_ok(raw[0]) && guards_ok(raw[1]),
          "%s: canaries intact", nm.c_str());
    return 1u;
}

void p20_fp8_epilogue(uint32_t trials) {
    // Standard epilogue only runs on the raw-BF16 route: OUTER_VEC off (it writes y directly), autotune off (two
    // calls must pick the same cuBLASLt algorithm), rows >= 32 (kRawBf16MinRows), raw_f32 scratch provided.
    setenv(f8::kOuterVecDisableEnv, "1", 1);
    setenv(f8::kFp8AutotuneDisableEnv, "1", 1);
    unsetenv(f8::kHcFuseDisableEnv);
    unsetenv("STATOR_NO_V14_FP8_RAW_BF16");
    unsetenv(f8::kTcDisableEnv);
    uint32_t n_took = 0u;
    static const P20Epi kEpi[] = {
        {64u, 2048u, 256u, 0u, 4u, 0u, 0u, false},    // dense, exactly one 2048-column CTA span
        {33u, 2064u, 128u, 8u, 4u, 0u, 0u, false},    // n not a multiple of 2048 + padded y
        {48u, 512u, 256u, 16u, 4u, 8u, 4u, true},     // hc_count == 4 (V2 kHc = 4) with padded y / hc_x / hc_inj
        {40u, 1024u, 128u, 0u, 3u, 0u, 0u, true},     // hc_count != 4 => v0.14 kernel under both settings
        {32u, 4112u, 256u, 8u, 4u, 16u, 0u, true},    // multi-CTA n, hc_count == 4
        {130u, 2048u, 128u, 0u, 4u, 0u, 0u, true},    // rows >= 128 (autotune would be on without the env)
        {72u, 272u, 64u, 0u, 4u, 8u, 4u, true},       // sub-CTA n (one partial vector span, n % 16 == 0)
    };
    for (uint32_t i = 0u; i < sizeof(kEpi) / sizeof(kEpi[0]); ++i) {
        const P20Epi& c = kEpi[i];
        n_took += p20_epi_case(fmt("P20d[%u] rows=%u n=%u k=%u hc=%d/%u ypad=%u", i, c.rows, c.n, c.k, int(c.hc_fuse),
                                   c.hc_count, c.y_pad),
                               c);
    }
    for (uint32_t t = 0u; t < trials; ++t) {
        P20Epi c;
        c.rows     = g_rng.range(32u, 140u);
        c.n        = 8u * 2u * g_rng.range(4u, 330u);
        c.k        = 16u * g_rng.range(2u, 24u);
        c.y_pad    = 8u * g_rng.below(3u);
        c.hc_fuse  = g_rng.below(3u) != 0u;
        c.hc_count = (g_rng.below(4u) == 0u) ? g_rng.range(1u, 8u) : 4u;
        c.hc_pad   = 8u * g_rng.below(3u);
        c.inj_pad  = g_rng.below(4u);
        n_took += p20_epi_case(fmt("P20d[r%u] rows=%u n=%u k=%u hc=%d/%u", t, c.rows, c.n, c.k, int(c.hc_fuse),
                                   c.hc_count),
                               c);
    }
    uint32_t n_mix = 0u;
    n_mix += p20_mix_case("P20d mix hc=4 normed", 64u, 512u, 4u, 128u, false);
    n_mix += p20_mix_case("P20d mix hc=4 from_rs", 64u, 512u, 4u, 128u, true);
    n_mix += p20_mix_case("P20d mix hc=4 normed rows=33 d=2056", 33u, 2056u, 4u, 64u, false);
    n_mix += p20_mix_case("P20d mix hc=4 from_rs rows=130 d=2048", 130u, 2048u, 4u, 64u, true);
    n_mix += p20_mix_case("P20d mix hc=3 normed (v0.16 kernel under both)", 40u, 256u, 3u, 128u, false);
    n_mix += p20_mix_case("P20d mix hc=3 from_rs (v0.16 kernel under both)", 40u, 256u, 3u, 128u, true);
    for (uint32_t t = 0u; t < trials; ++t) {
        const uint32_t rows = g_rng.range(32u, 100u);
        const uint32_t d    = 16u * g_rng.range(2u, 80u);
        const uint32_t k    = 16u * g_rng.range(2u, 16u);
        const bool     frs  = g_rng.below(2u) == 0u;
        n_mix += p20_mix_case(fmt("P20d mix[r%u]", t), rows, d, 4u, k, frs);
    }
    check(n_took >= 7u && n_mix >= 6u, "P20d fp8row_gemm_mma took the epilogue route in %u / %u (std / hc_mix) cases "
                                       "(parity checks not vacuous)",
          n_took, n_mix);
}

// ---- (e) MoE combine V2 -------------------------------------------------------------------------------------------
bool p20_combine_case(const std::string& nm, uint32_t rows, uint32_t top_k, uint32_t d, uint32_t out_pad,
                      uint32_t sh_pad, uint32_t gate_stride, bool has_shared, bool hf, bool hc_fuse, uint32_t hc_count,
                      uint32_t hc_pad, uint32_t inj_pad, uint32_t id_range) {
    const uint32_t os = d + out_pad, ss = d + sh_pad, hs = hc_count * d + hc_pad, is = hc_count + inj_pad;
    std::vector<int32_t> ids(size_t(rows) * top_k);
    for (auto& v : ids) {
        v = int32_t(g_rng.below(id_range)); // id_range < top_k => deliberate ties (stable-order check)
    }
    const std::vector<uint16_t> hy  = rand_bf16(size_t(rows) * top_k * d, -2.0f, 2.0f);
    const std::vector<uint16_t> hsh = rand_bf16(size_t(rows) * ss, -2.0f, 2.0f);
    const std::vector<uint16_t> hgt = rand_bf16(size_t(rows) * gate_stride, -3.0f, 3.0f);
    const std::vector<uint16_t> hhc = rand_bf16(size_t(rows) * hs, -2.0f, 2.0f);
    const std::vector<uint16_t> hij = rand_bf16(size_t(rows) * is, 0.0f, 2.0f);
    const Buf yb = upload(hy), idb = upload(ids), shb = upload(hsh), gtb = upload(hgt), ijb = upload(hij);
    Buf       out[2], hcx[2];
    Status    st[2];
    for (uint32_t v = 0u; v < 2u; ++v) {
        p17_flag(kFp8EpilogueV2DisableEnv, v == 1u);
        out[v] = make_buf(uint64_t(rows) * os * 2u);
        hcx[v] = hc_fuse ? upload(hhc) : make_buf(16u);
        MoeCombineArgs a{};
        a.y_experts = yb.view();
        a.ids       = idb.view();
        if (has_shared) {
            a.shared      = shb.view();
            a.shared_gate = gtb.view();
        }
        a.out           = out[v].view();
        a.rows          = rows;
        a.top_k         = top_k;
        a.d_model       = d;
        a.shared_stride = ss;
        a.gate_stride   = gate_stride;
        a.out_stride    = os;
        a.has_shared    = has_shared;
        a.hf_bitwise    = hf;
        a.hc_fuse       = hc_fuse;
        if (hc_fuse) {
            a.hc_x          = hcx[v].view();
            a.hc_inj        = ijb.view();
            a.hc_count      = hc_count;
            a.hc_row_stride = hs;
            a.inj_stride    = is;
        }
        st[v] = run_frame([&](CudaStream& s) { return K().moe_combine(s, a); });
    }
    p17_flag(kFp8EpilogueV2DisableEnv, false);
    if (!check(st[0].ok() && st[1].ok(), "%s: moe_combine (%s / %s)", nm.c_str(), st[0].message.c_str(),
               st[1].message.c_str())) {
        return false;
    }
    size_t dout = 0;
    bool   fin  = true;
    for (uint32_t r = 0u; r < rows; ++r) {
        dout += p20_bit_diffs(out[0].as<uint16_t>() + size_t(r) * os, out[1].as<uint16_t>() + size_t(r) * os, d);
        fin = fin && p20_finite_bf16(out[1].as<uint16_t>() + size_t(r) * os, d);
    }
    const size_t dhc = hc_fuse ? p20_bit_diffs(hcx[0].as<uint16_t>(), hcx[1].as<uint16_t>(), size_t(rows) * hs) : 0u;
    check(dout == 0u && dhc == 0u && fin,
          "%s: combine V2 == STATOR_NO_V19_FP8_EPILOGUE_V2=1 (IEEE _rn 0-bit: out diffs=%zu hc_x diffs=%zu, finite=%d)",
          nm.c_str(), dout, dhc, int(fin));
    check(guards_ok(out[0]) && guards_ok(out[1]) && guards_ok(hcx[0]) && guards_ok(hcx[1]), "%s: canaries intact",
          nm.c_str());
    return true;
}

void p20_combine(uint32_t trials) {
    unsetenv("STATOR_NO_V12_MOE_COMBINE_VEC"); // V2 sits inside the v0.12 vec8 route (rows >= 8, d % 8, 16 B aligned)
    uint32_t n_ok = 0u;
    // Every hf_bitwise x hc_fuse x has_shared combination, cycling tie-heavy shapes.
    static const uint32_t kRows[] = {8u, 33u, 64u, 17u, 128u, 9u, 40u, 64u};
    static const uint32_t kTopK[] = {8u, 16u, 9u, 1u, 8u, 3u, 16u, 2u};
    static const uint32_t kD[]    = {2048u, 520u, 256u, 2048u, 64u, 1032u, 512u, 8u};
    for (uint32_t i = 0u; i < 8u; ++i) {
        const bool     hf = (i & 1u) != 0u, hc = (i & 2u) != 0u, sh = (i & 4u) != 0u;
        const uint32_t k  = kTopK[i];
        n_ok += p20_combine_case(fmt("P20e[%u] rows=%u k=%u d=%u hf=%d hc=%d sh=%d", i, kRows[i], k, kD[i], int(hf),
                                     int(hc), int(sh)),
                                 kRows[i], k, kD[i], (i % 3u) * 8u, (i % 2u) * 8u, 1u + (i % 3u), sh, hf, hc, 4u,
                                 hc ? 8u * (i % 2u) : 0u, i % 3u, std::max(1u, k / 2u))
                    ? 1u
                    : 0u;
    }
    // hc_count 1..8: <= 4 hoists the hc_x loads above the out store (spans disjoint), 5..8 reads them after.
    for (uint32_t hcc = 1u; hcc <= 8u; ++hcc) {
        n_ok += p20_combine_case(fmt("P20e hc_count=%u", hcc), 32u, 8u, 512u, 0u, 0u, 1u, true, (hcc & 1u) != 0u, true,
                                 hcc, 8u * (hcc % 3u), hcc % 2u, 3u)
                    ? 1u
                    : 0u;
    }
    for (uint32_t t = 0u; t < trials; ++t) {
        // Draw in statement order (function-argument evaluation order is unspecified).
        const uint32_t k        = g_rng.range(1u, 16u);
        const uint32_t rows     = g_rng.range(8u, 90u);
        const uint32_t d        = 8u * g_rng.range(1u, 300u);
        const uint32_t out_pad  = 8u * g_rng.below(3u);
        const uint32_t sh_pad   = 8u * g_rng.below(3u);
        const uint32_t gate_str = g_rng.range(1u, 4u);
        const bool     has_sh   = g_rng.below(4u) != 0u;
        const bool     hf       = g_rng.below(2u) == 0u;
        const bool     hc       = g_rng.below(3u) != 0u;
        const uint32_t hcc      = g_rng.range(1u, 8u);
        const uint32_t hc_pad   = 8u * g_rng.below(3u);
        const uint32_t inj_pad  = g_rng.below(4u);
        const uint32_t id_range = (g_rng.below(2u) == 0u) ? std::max(1u, k / 2u) : 64u;
        n_ok += p20_combine_case(fmt("P20e[r%u]", t), rows, k, d, out_pad, sh_pad, gate_str, has_sh, hf, hc, hcc,
                                 hc_pad, inj_pad, id_range)
                    ? 1u
                    : 0u;
    }
    check(n_ok >= 16u, "P20e %u combine launches (V2 route requires rows >= 8, d %% 8 == 0, 16 B aligned)", n_ok);
}

void prop_v19_prefill(uint32_t trials) {
    section("P20 v0.19.0 FP8 epilogue V2 & MoE combine V2");
    begin_property(20);
    const P17Env g_epi(kFp8EpilogueV2DisableEnv), g_ov(f8::kOuterVecDisableEnv), g_at(f8::kFp8AutotuneDisableEnv),
        g_hf(f8::kHcFuseDisableEnv), g_tc(f8::kTcDisableEnv), g_raw("STATOR_NO_V14_FP8_RAW_BF16"),
        g_cv("STATOR_NO_V12_MOE_COMBINE_VEC");

    int dev = 0, maj = 0, min = 0;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
        (void)cudaGetLastError();
        maj = 0;
        min = 0;
    }
    if (maj < 12) {
        std::printf("  [SKIP] P20 requires sm_120+ (found sm_%d%d)\n", maj, min);
        return;
    }
    p20_fp8_epilogue(trials);
    p20_combine(trials);
}

// =================================================================================================================
// P21 v0.20.0 MoE W4A8 V2 (qw4_nvfp4_w4a8_quant_rows + qw4_nvfp4_moe_mma_w4a8_ring_bm64_v2 gate_up, down_ares
// n_group 8; rollback STATOR_NO_V20_MOE_W4A8_V2=1): BITWISE == the v0.17.0 W4A8 kernels, FP64-accurate within the
// W4A8 contract, tile list exact, staging confined to y, LOCAL: 0 / <= 128 registers / <= 48 KiB SMEM / 2 blocks / SM.
// =================================================================================================================
constexpr const char* kP21Env = "STATOR_NO_V20_MOE_W4A8_V2";

// Per-expert pair counts. pattern 0: {0, 1, 63, 64, 65, 127, 128, 129, 192, 255, 256, 300} cycled (random phase);
// 1: heavily skewed (one hot expert with 301..800 pairs, a few tiny ones 1 / 65 / 129, the rest empty).
std::vector<uint32_t> p21_counts(uint32_t pattern, uint32_t E) {
    static const uint32_t kEdge[12] = {0u, 1u, 63u, 64u, 65u, 127u, 128u, 129u, 192u, 255u, 256u, 300u};
    static const uint32_t kTiny[3]  = {1u, 65u, 129u};
    std::vector<uint32_t> c(E, 0u);
    if (pattern == 0u) {
        const uint32_t sh = g_rng.below(12u);
        for (uint32_t e = 0u; e < E; ++e) {
            c[e] = kEdge[(e + sh) % 12u];
        }
    } else {
        const uint32_t hot = g_rng.below(E);
        c[hot]             = 301u + g_rng.below(500u);
        for (uint32_t i = 0u; i < 3u; ++i) {
            const uint32_t e = g_rng.below(E);
            if (e != hot) {
                c[e] = kTiny[i];
            }
        }
    }
    return c;
}

// Routing ids. patterns 0 / 1: p21_counts, the remaining pairs go to a bulk expert (7 of 8, when `bulk`) or get an
// invalid id; *rows = max(*rows, rows needed). 2: uniform random experts; 3: one hot expert (2 / 3: *rows rows,
// ~1 / 16 invalid ids).
std::vector<int32_t> p21_ids(uint32_t pattern, uint32_t E, uint32_t topk, bool bulk, uint32_t* rows) {
    if (pattern <= 1u) {
        std::vector<uint32_t> c = p21_counts(pattern, E);
        if (bulk) {
            c[g_rng.below(E)] = kP17Bulk;
        }
        *rows = std::max(*rows, (p17_sum(c) + 9u + topk - 1u) / topk);
        return p17_ids(c, E, *rows * topk);
    }
    const int32_t        hot = int32_t(g_rng.below(E));
    std::vector<int32_t> ids(size_t(*rows) * topk);
    for (auto& v : ids) {
        if (g_rng.below(16u) == 0u) {
            v = (g_rng.below(2u) == 0u) ? -1 : int32_t(E);
        } else {
            v = (pattern == 2u) ? int32_t(g_rng.below(E)) : hot;
        }
    }
    return ids;
}

std::vector<uint32_t> p21_valid_counts(const std::vector<int32_t>& ids, uint32_t E) {
    std::vector<uint32_t> c(E, 0u);
    for (const int32_t v : ids) {
        if (v >= 0 && uint32_t(v) < E) {
            ++c[uint32_t(v)];
        }
    }
    return c;
}

// The scanned tile list in `ws` (filled with 0xCD before the launch) is exactly {(e, m0): m0 = 0, tm, ... < c_e} in
// ascending order, n_tiles <= max_tiles, and every descriptor slot past n_tiles still holds the fill.
bool p21_tiles_ok(const Buf& ws, uint32_t rows, uint32_t topk, uint32_t E, const std::vector<uint32_t>& c,
                  uint32_t tm) {
    const nv::detail::Nvfp4WsLayout L = nv::detail::nvfp4_ws_layout(rows, topk, E);
    const uint32_t*                 w = ws.as<uint32_t>();
    const uint32_t                  n = w[L.n_tiles];
    if (n > L.max_tiles) {
        return false;
    }
    uint32_t t = 0u;
    for (uint32_t e = 0u; e < E; ++e) {
        for (uint32_t m0 = 0u; m0 < c[e]; m0 += tm, ++t) {
            if (t >= n || w[L.tile_e + t] != e || w[L.tile_m0 + t] != m0) {
                return false;
            }
        }
    }
    if (t != n) {
        return false;
    }
    for (uint32_t i = n; i < L.max_tiles; ++i) {
        if (w[L.tile_e + i] != 0xCDCDCDCDu || w[L.tile_m0 + i] != 0xCDCDCDCDu) {
            return false;
        }
    }
    return true;
}

void p21_flags_live() {
    P17Env             g(kP21Env);
    static const char* kOff[] = {"1", "yes", "true", "on", "", "false", "no", "2"}; // v0.18.0 spelling: != "0"
    bool               ok     = true;
    unsetenv(kP21Env);
    ok = ok && nv::detail::moe_w4a8_v2_enabled();
    setenv(kP21Env, "0", 1);
    ok = ok && nv::detail::moe_w4a8_v2_enabled();
    for (const char* v : kOff) {
        setenv(kP21Env, v, 1);
        ok = ok && !nv::detail::moe_w4a8_v2_enabled();
    }
    unsetenv(kP21Env);
    ok = ok && nv::detail::moe_w4a8_v2_enabled();
    check(ok, "P21a STATOR_NO_V20_MOE_W4A8_V2 re-read live on every call (unset / '0' -> V2, any other value -> V1)");
}

void p21_probe() {
    uint32_t     ml = 0xFFFFFFFFu, mr = 0xFFFFFFFFu, ms = 0xFFFFFFFFu, mb = 0u, n = 0u;
    const Status st = nv::detail::nvfp4_mma_v20_w4a8_v2_probe_for_test(&ml, &mr, &ms, &mb, &n);
    check(st.ok() && n == 3u && ml == 0u,
          "P21b ring_bm64_v2 + quant_rows + down_ares_bm64 (%u inspected): max localSizeBytes = %u (STACK: 0, LOCAL: 0) "
          "(%s)",
          n, ml, st.message.c_str());
    check(st.ok() && mr > 0u && mr <= 128u, "P21b same kernels: max numRegs = %u (<= 128, __launch_bounds__(256, 2)) (%s)",
          mr, st.message.c_str());
    check(st.ok() && ms <= 49152u, "P21b same kernels: max static SMEM = %u B (<= 49152, no opt-in) (%s)", ms,
          st.message.c_str());
    check(st.ok() && mb >= 2u, "P21b same kernels: min resident 256-thread blocks / SM = %u (>= 2) (%s)", mb,
          st.message.c_str());
}

struct P21Case {
    uint32_t K, N, E, topk, rows, pattern; // gate_up K = d_model, N = d_ff; rows: 0 => derived (patterns 0 / 1)
    bool     ref;                          // FP64 reference check (finite activations)
};

struct P21Run {
    Status st;
    Buf    h, y, ws, scr;
};

// Direct V2 vs V1 gate_up (launch_nvfp4_moe_w4a8_v2_for_test vs launch_nvfp4_moe_w4a8_bm64_for_test(RawRing ==
// ring_bm64), any rows; the V2 hook stages the E4M3 x in its own guarded scratch). false => FP8 MMA unsupported.
bool p21_direct_case(const P21Case& c, const std::string& nm) {
    uint32_t                    rows   = c.rows;
    const std::vector<int32_t>  ids    = p21_ids(c.pattern, c.E, c.topk, false, &rows);
    const uint32_t              P      = rows * c.topk;
    const std::vector<uint32_t> counts = p21_valid_counts(ids, c.E);
    const uint32_t              D      = c.K; // d_model
    const uint32_t              I      = c.N; // d_ff
    const P17Proj               w0     = p17_proj(c.E, c.N, c.K);
    const P17Proj               w1     = p17_proj(c.E, c.N, c.K);
    const std::vector<uint16_t> act    = c.ref ? rand_bf16(size_t(rows) * c.K, -2.0f, 2.0f) : p17_act(rows, c.K);
    std::vector<uint16_t>       wts(P);
    for (auto& v : wts) {
        v = f2bf(g_rng.unif(0.1f, 0.5f));
    }
    const Buf      xb        = upload(act);
    const Buf      idb       = upload(ids);
    const Buf      wtb       = upload(wts);
    const uint64_t ws_bytes  = nv::nvfp4_group_ws_bytes(rows, c.topk, c.E);
    const uint64_t scr_bytes = nv::detail::nvfp4_moe_w4a8_v2_scratch_bytes(rows, D);

    auto run = [&](bool v2) {
        P21Run o;
        o.ws  = make_buf(ws_bytes);
        o.h   = make_buf(uint64_t(P) * I * 2u);
        o.y   = make_buf(uint64_t(P) * D * 2u);
        o.scr = make_buf(scr_bytes);
        fill(o.ws, 0xCDu);
        fill(o.h, 0xCCu);
        fill(o.y, 0xCCu);
        nv::detail::Nvfp4GroupLaunch gl{};
        gl.x         = xb.view().dev_ptr<const uint16_t>();
        gl.ids       = idb.view().dev_ptr<const int32_t>();
        gl.weights   = wtb.view().dev_ptr<const uint16_t>();
        gl.w.w_gate  = p17_w(w0);
        gl.w.sb_gate = p17_sb(w0);
        gl.w.st_gate = p17_st(w0);
        gl.w.w_up    = p17_w(w1);
        gl.w.sb_up   = p17_sb(w1);
        gl.w.st_up   = p17_st(w1);
        gl.h         = o.h.view().dev_ptr<uint16_t>();
        gl.y         = o.y.view().dev_ptr<uint16_t>();
        gl.ws        = o.ws.view().dev_ptr<void>();
        gl.rows      = rows;
        gl.top_k     = c.topk;
        gl.n_experts = c.E;
        gl.d_model   = D;
        gl.d_ff      = I;
        o.st         = run_frame([&](CudaStream& s) {
            return v2 ? nv::detail::launch_nvfp4_moe_w4a8_v2_for_test(s.raw_stream(), gl, o.scr.view().dev_ptr<void>(),
                                                                      scr_bytes)
                      : nv::detail::launch_nvfp4_moe_w4a8_bm64_for_test(s.raw_stream(), gl, true,
                                                                        nv::detail::kNvfp4W4a8RawRing, 0u);
        });
        return o;
    };

    const P21Run base = run(false);
    if (base.st.code == stator::ErrorCode::Unsupported) {
        std::printf("  [SKIP] %s: %s\n", nm.c_str(), base.st.message.c_str());
        return false;
    }
    check(base.st.ok() && guards_ok(base.h) && guards_ok(base.y) && guards_ok(base.ws) &&
              p21_tiles_ok(base.ws, rows, c.topk, c.E, counts, 64u),
          "%s V1 ring_bm64: launched (%s), 64-row tile list exact, canaries intact", nm.c_str(),
          base.st.message.c_str());
    if (!base.st.ok()) {
        return true;
    }
    const P21Run   o         = run(true);
    const Buf&     base_out  = base.h;
    const Buf&     ov        = o.h;
    const uint64_t out_bytes = uint64_t(P) * c.N * 2u;
    check(o.st.ok() && guards_ok(o.h) && guards_ok(o.y) && guards_ok(o.ws) && guards_ok(o.scr) &&
              p17_invalid_rows_zero(ids, c.E, o.y, D) && p17_valid_rows_written(ids, c.E, ov, c.N),
          "%s V2: launched (%s), invalid-id y rows 0x0000, valid h rows fully written, h / y / ws / x-staging "
          "canaries intact, 64-row tile list exact (max_tiles %u)",
          nm.c_str(), o.st.message.c_str(), nv::detail::nvfp4_ws_layout(rows, c.topk, c.E).max_tiles);
    check(o.st.ok() && p21_tiles_ok(o.ws, rows, c.topk, c.E, counts, 64u), "%s V2 tile list == tile_m 64, no "
          "descriptor past n_tiles", nm.c_str());
    check(o.st.ok() && same(ov, base_out, out_bytes) && same(o.y, base.y, uint64_t(P) * D * 2u),
          "%s V2 h + y_experts BITWISE == V1 ring_bm64", nm.c_str());

    if (c.ref && o.st.ok()) {
        const size_t        nw = size_t(c.E) * c.N * c.K;
        std::vector<double> g64(nw), u64(nw);
        for (uint32_t e = 0u; e < c.E; ++e) {
            for (uint32_t n = 0u; n < c.N; ++n) {
                for (uint32_t k = 0u; k < c.K; ++k) {
                    const size_t i = (size_t(e) * c.N + n) * c.K + k;
                    g64[i]         = w0.q.w64(e, n, k);
                    u64[i]         = w1.q.w64(e, n, k);
                }
            }
        }
        const uint16_t*     og = ov.as<uint16_t>();
        std::vector<double> got, ref;
        double              mx = 0.0;
        for (uint32_t pi = 0u; pi < P; ++pi) {
            const int32_t e = ids[pi];
            if (e < 0 || uint32_t(e) >= c.E) {
                continue;
            }
            const uint16_t* a = act.data() + size_t(pi / c.topk) * c.K;
            for (uint32_t n = 0u; n < c.N; ++n) {
                const size_t wb = (size_t(e) * c.N + n) * c.K;
                double       s0 = 0.0, s1 = 0.0;
                for (uint32_t k = 0u; k < c.K; ++k) {
                    const double av = double(bf2f(a[k]));
                    s0 += av * g64[wb + k];
                    s1 += av * u64[wb + k];
                }
                const double r = s0 / (1.0 + std::exp(-s0)) * s1; // silu(gate) * up
                got.push_back(double(bf2f(og[size_t(pi) * c.N + n])));
                ref.push_back(r);
                mx = std::max(mx, std::fabs(r));
            }
        }
        tol(nm + " V2 vs FP64 reference (W4A8 quantisation error)",
            measure(got.size(), [&](size_t i) { return got[i]; }, [&](size_t i) { return ref[i]; }), 0.25 * mx + 1e-6,
            0.12);
    }
    return true;
}

void p21_direct(uint32_t trials) {
    // gate_up (K = d_model, N = d_ff): per-expert counts 0..300+ (edge + skewed), M = 1, 17, 64, 128, 256, 512
    // (uniform), one hot expert, E = 1, N tails vs the 32-column band (N = 8, 24, 40, 72, 136, 200, 1160), K = 64 (one
    // k-tile: prologue-only pipeline), 128 (two k-tiles) .. 2048.
    static const P21Case kCases[] = {
        {512u, 256u, 12u, 2u, 0u, 0u, true},    {512u, 40u, 12u, 2u, 0u, 0u, true},
        {2048u, 136u, 8u, 4u, 0u, 1u, false},   {2048u, 200u, 8u, 2u, 0u, 1u, false},
        {512u, 1160u, 8u, 3u, 0u, 1u, false},   {512u, 72u, 16u, 8u, 1u, 2u, true},
        {512u, 24u, 16u, 8u, 17u, 2u, false},   {512u, 256u, 16u, 8u, 64u, 2u, false},
        {512u, 192u, 8u, 8u, 128u, 2u, true},   {128u, 256u, 8u, 4u, 256u, 2u, true},
        {1024u, 128u, 4u, 2u, 512u, 2u, false}, {512u, 64u, 4u, 2u, 512u, 3u, false},
        {512u, 64u, 1u, 1u, 300u, 3u, false},   {64u, 8u, 4u, 2u, 200u, 3u, true},
    };
    std::vector<P21Case> cases(std::begin(kCases), std::end(kCases));
    for (uint32_t t = 0u; t < std::min(trials, 4u); ++t) {
        const uint32_t pat = g_rng.below(4u);
        cases.push_back({64u * g_rng.range(1u, 32u), 8u * g_rng.range(1u, 100u), g_rng.range(1u, 16u),
                         g_rng.range(1u, 8u), pat >= 2u ? g_rng.range(1u, 600u) : 0u, pat, false});
    }
    for (size_t i = 0; i < cases.size(); ++i) {
        const P21Case& c    = cases[i];
        const bool     slow = (i % 2u) == 1u; // odd cases: STATOR_NO_V11_W4A8_FAST=1 (fdiv B scaling branch)
        p17_flag(nv::kW4a8FastDisableEnv, slow);
        const std::string nm = fmt("P21c[%zu] gate_up K=%u N=%u E=%u top_k=%u rows=%u routing=%u %s", i, c.K, c.N,
                                   c.E, c.topk, c.rows, c.pattern, slow ? "fdiv" : "rcp");
        if (!p21_direct_case(c, nm)) {
            return;
        }
    }
    p17_flag(nv::kW4a8FastDisableEnv, false);
}

// V2 down: down_ares_bm64 with n_group 8 (kQw4AresNGroupV2) y BITWISE == n_group 4 (V1 default) == the v0.10.0
// baseline, for N-block counts 16 (2 full groups), 10 (8 + 2 tail), 2 and 1 (< 8: one partial group).
void p21_down_g8() {
    struct C {
        uint32_t N, E, topk, pattern;
    };
    static const C kC[] = {{2048u, 8u, 2u, 0u}, {1216u, 12u, 2u, 1u}, {136u, 8u, 3u, 0u}, {8u, 8u, 2u, 1u}};
    for (size_t ci = 0; ci < std::size(kC); ++ci) {
        const C&                    c    = kC[ci];
        constexpr uint32_t          K    = 512u; // d_ff (A-resident K)
        uint32_t                    rows = 0u;
        const std::vector<int32_t>  ids  = p21_ids(c.pattern, c.E, c.topk, false, &rows);
        const uint32_t              P    = rows * c.topk;
        const P17Proj               w0   = p17_proj(c.E, c.N, K);
        const std::vector<uint16_t> act  = p17_act(P, K);
        std::vector<uint16_t>       wts(P);
        for (auto& v : wts) {
            v = f2bf(g_rng.unif(0.1f, 0.5f));
        }
        const Buf idb = upload(ids);
        const Buf wtb = upload(wts);
        const Buf xb  = make_buf(16u);
        auto      run = [&](uint32_t variant, uint32_t g, Buf& y) {
            Buf h  = upload(act); // A of the down GEMM
            Buf ws = make_buf(nv::nvfp4_group_ws_bytes(rows, c.topk, c.E));
            y      = make_buf(uint64_t(P) * c.N * 2u);
            fill(y, 0xCCu);
            nv::detail::Nvfp4GroupLaunch gl{};
            gl.x         = xb.view().dev_ptr<const uint16_t>();
            gl.ids       = idb.view().dev_ptr<const int32_t>();
            gl.weights   = wtb.view().dev_ptr<const uint16_t>();
            gl.w.w_down  = p17_w(w0);
            gl.w.sb_down = p17_sb(w0);
            gl.w.st_down = p17_st(w0);
            gl.h         = h.view().dev_ptr<uint16_t>();
            gl.y         = y.view().dev_ptr<uint16_t>();
            gl.ws        = ws.view().dev_ptr<void>();
            gl.rows      = rows;
            gl.top_k     = c.topk;
            gl.n_experts = c.E;
            gl.d_model   = c.N;
            gl.d_ff      = K;
            const Status st = run_frame([&](CudaStream& s) {
                return nv::detail::launch_nvfp4_moe_w4a8_bm64_for_test(s.raw_stream(), gl, false, variant, g);
            });
            return st.ok() && guards_ok(h) && guards_ok(ws) && guards_ok(y);
        };
        Buf        yb, y4, y8;
        const bool ok_b = run(nv::detail::kNvfp4W4a8Baseline, 0u, yb);
        const bool ok_4 = run(nv::detail::kNvfp4W4a8DownAres, 4u, y4);
        const bool ok_8 = run(nv::detail::kNvfp4W4a8DownAres, 8u, y8);
        const uint64_t yn = uint64_t(P) * c.N * 2u;
        check(ok_b && ok_4 && ok_8 && same(y8, yb, yn) && same(y4, yb, yn) &&
                  p17_invalid_rows_zero(ids, c.E, y8, c.N) && p17_valid_rows_written(ids, c.E, y8, c.N),
              "P21c down_ares n_group 8 [%zu] N=%u (%u N-blocks) E=%u top_k=%u rows=%u routing=%u: y BITWISE == "
              "n_group 4 == baseline, canaries intact",
              ci, c.N, (c.N + 127u) / 128u, c.E, c.topk, rows, c.pattern);
    }
}

// End-to-end launch_nvfp4_moe_experts_mma (rows > 1024 => BM = 64 tiles): STATOR_NO_V20_MOE_W4A8_V2 unset / "0" (x
// staged as E4M3 in y + ring_bm64_v2 gate_up, down_ares n_group 8) h + y_experts BITWISE == "1" / "yes" (v0.17.0
// ring_bm64 + down_ares n_group 4): proves the staging never leaks into y (invalid-pair rows re-zeroed over the
// clobbered prefix, valid rows rewritten by down) and the single scan's tile list is exact. The V2 gate_up is taken
// (host launch counter) exactly when expected: declined for 2-byte aligned gate block scales and under
// STATOR_NO_V10_MOE_W4A8=1.
void p21_e2e() {
    if (!nv::detail::device_supports_fp8_mma()) {
        std::printf("  [SKIP] P21d: FP8 MMA (sm_89+) unsupported\n");
        return;
    }
    P17Env g_b(kP21Env), g_w8("STATOR_NO_V10_MOE_W4A8"), g_ar(nv::kMoeDownAresDisableEnv),
        g_rr(nv::kMoeRawRingDisableEnv), g_fast(nv::kW4a8FastDisableEnv), g_hf(nv::kHwFp4MmaEnableEnv);
    P17Env g_v22(nv::kV22Mxf4MoeDisableEnv); // v0.22.0: pin W4A8 V1 / V2 (P23 covers V22)
    setenv(nv::kV22Mxf4MoeDisableEnv, "1", 1);
    unsetenv("STATOR_NO_V10_MOE_W4A8");
    unsetenv(nv::kMoeDownAresDisableEnv);
    unsetenv(nv::kMoeRawRingDisableEnv);
    unsetenv(nv::kHwFp4MmaEnableEnv);
    struct E2E {
        uint32_t E, topk, rows, D, I, pattern;
        bool     misalign_gate; // gate block scales only 2-byte aligned => V2 gate_up declined
        bool     slow;          // STATOR_NO_V11_W4A8_FAST=1
    };
    static const E2E kE2E[] = {
        {8u, 2u, 1040u, 1216u, 512u, 0u, false, false}, // edge counts + bulk, down K = 512 (A-resident)
        {8u, 2u, 1040u, 1216u, 512u, 1u, false, true},  // skewed, fdiv B scaling
        {8u, 2u, 1030u, 576u, 2048u, 2u, false, false}, // uniform, down K = 2048, I = 2048 (64 bands)
        {6u, 3u, 1100u, 576u, 512u, 3u, false, false},  // one hot expert (~3100 pairs); band tails: P21c
        {6u, 1u, 1100u, 576u, 512u, 2u, false, false},  // top_k = 1 (smallest y staging margin)
        {6u, 3u, 1100u, 576u, 512u, 2u, true, false},   // V2 gate_up declined (scale alignment); down still g = 8
    };
    for (size_t ci = 0; ci < std::size(kE2E); ++ci) {
        const E2E&                  c      = kE2E[ci];
        const QMoe                  m      = make_qmoe(c.E, c.topk, c.D, c.I, 64u, Router::Normal);
        uint32_t                    rows   = c.rows;
        const std::vector<int32_t>  ids    = p21_ids(c.pattern, c.E, c.topk, true, &rows);
        const uint32_t              P      = rows * c.topk;
        const std::vector<uint32_t> counts = p21_valid_counts(ids, c.E);
        std::vector<uint16_t>       wts(P);
        for (auto& v : wts) {
            v = f2bf(g_rng.unif(0.1f, 0.5f));
        }
        const Buf xb  = upload(p17_act(rows, c.D));
        const Buf idb = upload(ids);
        const Buf wtb = upload(wts);
        const Buf sbg = make_buf(m.g.aux.size() + 4u); // gate block scales at a 2-byte (not 4-byte) aligned address
        std::memcpy(sbg.as<uint8_t>() + 2u, m.g.aux.data(), m.g.aux.size());
        p17_flag(nv::kW4a8FastDisableEnv, c.slow);

        // env: STATOR_NO_V20_MOE_W4A8_V2 value (nullptr = unset); no_w8: STATOR_NO_V10_MOE_W4A8=1. `taken`: V2
        // gate_up launches of the call (host counter delta).
        uint64_t taken = 0u;
        auto     run   = [&](const char* env, bool no_w8, Buf& h, Buf& y, Buf& ws) {
            const uint64_t c0 = nv::detail::nvfp4_moe_w4a8_v2_launches_for_test();
            if (env != nullptr) {
                setenv(kP21Env, env, 1);
            } else {
                unsetenv(kP21Env);
            }
            p17_flag("STATOR_NO_V10_MOE_W4A8", no_w8);
            h  = make_buf(uint64_t(P) * c.I * 2u);
            y  = make_buf(uint64_t(P) * c.D * 2u);
            ws = make_buf(nv::nvfp4_group_ws_bytes(rows, c.topk, c.E));
            fill(h, 0xCCu);
            fill(y, 0xCCu);
            fill(ws, 0xCDu);
            nv::detail::Nvfp4GroupLaunch gl{};
            gl.x         = xb.view().dev_ptr<const uint16_t>();
            gl.ids       = idb.view().dev_ptr<const int32_t>();
            gl.weights   = wtb.view().dev_ptr<const uint16_t>();
            gl.w.w_gate  = m.ew.w_gate.dev_ptr<const uint8_t>();
            gl.w.sb_gate = c.misalign_gate ? sbg.view().dev_ptr<const uint8_t>() + 2u
                                           : m.ew.s_gate_block.dev_ptr<const uint8_t>();
            gl.w.st_gate = m.ew.s_gate_tensor.dev_ptr<const float>();
            gl.w.w_up    = m.ew.w_up.dev_ptr<const uint8_t>();
            gl.w.sb_up   = m.ew.s_up_block.dev_ptr<const uint8_t>();
            gl.w.st_up   = m.ew.s_up_tensor.dev_ptr<const float>();
            gl.w.w_down  = m.ew.w_down.dev_ptr<const uint8_t>();
            gl.w.sb_down = m.ew.s_down_block.dev_ptr<const uint8_t>();
            gl.w.st_down = m.ew.s_down_tensor.dev_ptr<const float>();
            gl.h         = h.view().dev_ptr<uint16_t>();
            gl.y         = y.view().dev_ptr<uint16_t>();
            gl.ws        = ws.view().dev_ptr<void>();
            gl.rows      = rows;
            gl.top_k     = c.topk;
            gl.n_experts = c.E;
            gl.d_model   = c.D;
            gl.d_ff      = c.I;
            const Status st = run_frame(
                [&](CudaStream& s) { return nv::detail::launch_nvfp4_moe_experts_mma(s.raw_stream(), gl); });
            unsetenv(kP21Env);
            p17_flag("STATOR_NO_V10_MOE_W4A8", false);
            taken = nv::detail::nvfp4_moe_w4a8_v2_launches_for_test() - c0;
            return st;
        };
        const std::string nm = fmt("P21d[%zu] rows=%u top_k=%u E=%u D=%u I=%u routing=%u%s%s", ci, rows, c.topk, c.E,
                                   c.D, c.I, c.pattern, c.misalign_gate ? " sb_gate%4=2" : "",
                                   c.slow ? " fdiv" : " rcp");
        Buf          hb, yb, wsb;
        const Status sb = run("1", false, hb, yb, wsb);
        check(sb.ok() && taken == 0u && guards_ok(hb) && guards_ok(yb) && guards_ok(wsb) &&
                  p17_invalid_rows_zero(ids, c.E, yb, c.D) && p17_valid_rows_written(ids, c.E, yb, c.D) &&
                  p21_tiles_ok(wsb, rows, c.topk, c.E, counts, 64u),
              "%s STATOR_NO_V20_MOE_W4A8_V2=1 (V1): launched (%s), V2 not taken, tile_m 64, invalid-id y rows "
              "0x0000, valid rows written",
              nm.c_str(), sb.message.c_str());
        if (!sb.ok()) {
            continue;
        }
        const uint64_t on = c.misalign_gate ? 0u : 1u;
        struct V {
            const char* env;
            uint64_t    taken;
        };
        const V vs[] = {{nullptr, on}, {"0", on}, {"yes", 0u}};
        for (const V& v : vs) {
            Buf          h, y, ws;
            const Status s = run(v.env, false, h, y, ws);
            check(s.ok() && taken == v.taken && same(h, hb, uint64_t(P) * c.I * 2u) &&
                      same(y, yb, uint64_t(P) * c.D * 2u) && guards_ok(h) && guards_ok(y) && guards_ok(ws) &&
                      p21_tiles_ok(ws, rows, c.topk, c.E, counts, 64u),
                  "%s STATOR_NO_V20_MOE_W4A8_V2=%s: V2 gate_up taken %u (expect %u), h + y_experts BITWISE == "
                  "V1, tile list == tile_m 64, canaries intact (%s)",
                  nm.c_str(), v.env != nullptr ? v.env : "<unset>", unsigned(taken), unsigned(v.taken),
                  s.message.c_str());
        }
        Buf          h, y, ws;
        const Status s = run(nullptr, true, h, y, ws);
        check(s.ok() && taken == 0u && guards_ok(h) && guards_ok(y) && guards_ok(ws) &&
                  p17_valid_rows_written(ids, c.E, y, c.D) && p21_tiles_ok(ws, rows, c.topk, c.E, counts, 64u),
              "%s STATOR_NO_V10_MOE_W4A8=1: V2 gate_up declined (W4A16 path), launched (%s)", nm.c_str(),
              s.message.c_str());
    }
}

// x placed INSIDE y (all ids valid, so the count kernel zeroes nothing): the E4M3 x staging area at align16(y) would
// overlap x, so the V2 gate_up must be declined (launch counter unchanged; down still runs n_group 8) with h +
// y_experts BITWISE == the STATOR_NO_V20_MOE_W4A8_V2=1 run.
void p21_alias_decline() {
    if (!nv::detail::device_supports_fp8_mma()) {
        return;
    }
    P17Env g_b(kP21Env), g_w8("STATOR_NO_V10_MOE_W4A8"), g_hf(nv::kHwFp4MmaEnableEnv);
    P17Env g_v22(nv::kV22Mxf4MoeDisableEnv); // v0.22.0: pin W4A8 V1 / V2 (P23 covers V22)
    setenv(nv::kV22Mxf4MoeDisableEnv, "1", 1);
    unsetenv("STATOR_NO_V10_MOE_W4A8");
    unsetenv(nv::kHwFp4MmaEnableEnv);
    constexpr uint32_t    E = 8u, topk = 2u, rows = 1040u, D = 576u, I = 512u, P = rows * topk;
    constexpr uint32_t    kXOff = 512u; // x starts 1 KiB into y (16-byte aligned), inside the staging range
    const QMoe            m     = make_qmoe(E, topk, D, I, 64u, Router::Normal);
    std::vector<int32_t>  ids(P);
    std::vector<uint16_t> wts(P);
    for (uint32_t i = 0u; i < P; ++i) {
        ids[i] = int32_t(g_rng.below(E));
        wts[i] = f2bf(g_rng.unif(0.1f, 0.5f));
    }
    const std::vector<uint16_t> act = rand_bf16(size_t(rows) * D, -2.0f, 2.0f);
    const Buf                   idb = upload(ids);
    const Buf                   wtb = upload(wts);
    uint64_t                    taken = 0u;
    auto run = [&](const char* env, Buf& h, Buf& y, Buf& ws) {
        const uint64_t c0 = nv::detail::nvfp4_moe_w4a8_v2_launches_for_test();
        if (env != nullptr) {
            setenv(kP21Env, env, 1);
        } else {
            unsetenv(kP21Env);
        }
        h  = make_buf(uint64_t(P) * I * 2u);
        y  = make_buf(uint64_t(P) * D * 2u);
        ws = make_buf(nv::nvfp4_group_ws_bytes(rows, topk, E));
        fill(h, 0xCCu);
        fill(y, 0xCCu);
        std::memcpy(y.as<uint16_t>() + kXOff, act.data(), act.size() * sizeof(uint16_t));
        nv::detail::Nvfp4GroupLaunch gl{};
        gl.x         = y.view().dev_ptr<const uint16_t>() + kXOff;
        gl.ids       = idb.view().dev_ptr<const int32_t>();
        gl.weights   = wtb.view().dev_ptr<const uint16_t>();
        gl.w.w_gate  = m.ew.w_gate.dev_ptr<const uint8_t>();
        gl.w.sb_gate = m.ew.s_gate_block.dev_ptr<const uint8_t>();
        gl.w.st_gate = m.ew.s_gate_tensor.dev_ptr<const float>();
        gl.w.w_up    = m.ew.w_up.dev_ptr<const uint8_t>();
        gl.w.sb_up   = m.ew.s_up_block.dev_ptr<const uint8_t>();
        gl.w.st_up   = m.ew.s_up_tensor.dev_ptr<const float>();
        gl.w.w_down  = m.ew.w_down.dev_ptr<const uint8_t>();
        gl.w.sb_down = m.ew.s_down_block.dev_ptr<const uint8_t>();
        gl.w.st_down = m.ew.s_down_tensor.dev_ptr<const float>();
        gl.h         = h.view().dev_ptr<uint16_t>();
        gl.y         = y.view().dev_ptr<uint16_t>();
        gl.ws        = ws.view().dev_ptr<void>();
        gl.rows      = rows;
        gl.top_k     = topk;
        gl.n_experts = E;
        gl.d_model   = D;
        gl.d_ff      = I;
        const Status st = run_frame(
            [&](CudaStream& s) { return nv::detail::launch_nvfp4_moe_experts_mma(s.raw_stream(), gl); });
        unsetenv(kP21Env);
        taken = nv::detail::nvfp4_moe_w4a8_v2_launches_for_test() - c0;
        return st;
    };
    Buf          hb, yb, wsb, h, y, ws;
    const Status sb = run("1", hb, yb, wsb);
    const Status s  = run(nullptr, h, y, ws);
    check(sb.ok() && s.ok() && taken == 0u && same(h, hb, uint64_t(P) * I * 2u) &&
              same(y, yb, uint64_t(P) * D * 2u) && guards_ok(h) && guards_ok(y) && guards_ok(ws),
          "P21e x inside y (staging would alias x): V2 gate_up declined (taken %u), h + y_experts BITWISE == V1 (%s / "
          "%s)",
          unsigned(taken), sb.message.c_str(), s.message.c_str());
}

void prop_v20_w4a8_v2(uint32_t trials) {
    section("P21 v0.20.0 MoE W4A8 V2 (staged E4M3 x + ring_bm64_v2, down_ares n_group 8): BITWISE == V1, LOCAL: 0");
    begin_property(21);
    P17Env g_fast(nv::kW4a8FastDisableEnv);
    p21_flags_live();
    p21_probe();
    p21_direct(trials);
    p21_down_g8();
    p21_e2e();
    p21_alias_decline();
}

// =================================================================================================================
// P22 v0.21.0 zero-atomic fast MoE combine (`qw4_moe_combine_vec8_v21`, y_discard, STATOR_NO_V21_MOE_COMB_FAST=1):
// 0-bit parity, STACK:0 LOCAL:0, REG <= 128.
// =================================================================================================================

void p22_flags_live() {
    P17Env             g_comb(kMoeCombineFastDisableEnv);
    static const char* kOff[] = {"1", "yes", "true", "on", "", "false", "no", "2"};
    bool               ok_c   = true;
    unsetenv(kMoeCombineFastDisableEnv);
    ok_c = ok_c && moe_combine_fast_enabled();
    setenv(kMoeCombineFastDisableEnv, "0", 1);
    ok_c = ok_c && moe_combine_fast_enabled();
    for (const char* v : kOff) {
        setenv(kMoeCombineFastDisableEnv, v, 1);
        ok_c = ok_c && !moe_combine_fast_enabled();
    }
    unsetenv(kMoeCombineFastDisableEnv);
    ok_c = ok_c && moe_combine_fast_enabled();
    check(ok_c, "P22a %s re-read live on every call (unset / '0' -> v21, any other value -> v2)",
          kMoeCombineFastDisableEnv);
}

void p22_probe() {
    uint32_t     lb = 0xFFFFFFFFu, rg = 0xFFFFFFFFu, sm = 0xFFFFFFFFu, blk = 0u;
    const Status st = moe_combine_v21_probe_for_test(&lb, &rg, &sm, &blk);
    check(st.ok() && lb == 0u,
          "P22b qw4_moe_combine_vec8_v21: localSizeBytes = %u (STACK: 0, LOCAL: 0) (%s)", lb, st.message.c_str());
    check(st.ok() && rg > 0u && rg <= 128u, "P22b qw4_moe_combine_vec8_v21: numRegs = %u (<= 128) (%s)", rg,
          st.message.c_str());
    check(st.ok() && sm <= 49152u, "P22b qw4_moe_combine_vec8_v21: static SMEM = %u B (<= 49152) (%s)", sm,
          st.message.c_str());
    check(st.ok() && blk >= 2u, "P22b qw4_moe_combine_vec8_v21: active 256-thread blocks / SM = %u (>= 2) (%s)", blk,
          st.message.c_str());
}

void p22_combine_case(const std::string& nm, uint32_t rows, uint32_t top_k, uint32_t d, uint32_t out_pad,
                      uint32_t sh_pad, uint32_t gate_stride, bool has_shared, bool hf, bool hc_fuse,
                      uint32_t hc_count, uint32_t hc_pad, uint32_t inj_pad, uint32_t id_range, bool neg_ids,
                      bool zero_y, bool overlap_hc) {
    const uint32_t os = d + out_pad, ss = d + sh_pad, hs = hc_count * d + hc_pad, is = hc_count + inj_pad;
    std::vector<int32_t> ids(size_t(rows) * top_k);
    for (auto& v : ids) {
        const int32_t base = int32_t(g_rng.below(id_range));
        v                  = neg_ids ? (base - int32_t(id_range / 2u)) : base;
    }
    std::vector<uint16_t> hy = rand_bf16(size_t(rows) * top_k * d, -2.0f, 2.0f);
    if (zero_y) {
        // Zero alternating expert rows and leave some rows all-zero to test zero-weight / -0.0 handling.
        for (uint32_t r = 0u; r < rows; ++r) {
            if ((r & 1u) != 0u) {
                std::fill_n(hy.begin() + std::ptrdiff_t(size_t(r) * top_k * d), size_t(top_k) * d, uint16_t(0u));
            } else {
                std::fill_n(hy.begin() + std::ptrdiff_t(size_t(r) * top_k * d), d, uint16_t(0x8000u)); // -0.0
            }
        }
    }
    const std::vector<uint16_t> hsh = rand_bf16(size_t(rows) * ss, -2.0f, 2.0f);
    const std::vector<uint16_t> hgt = rand_bf16(size_t(rows) * gate_stride, -3.0f, 3.0f);
    const std::vector<uint16_t> hhc = rand_bf16(size_t(rows) * hs, -2.0f, 2.0f);
    const std::vector<uint16_t> hij = rand_bf16(size_t(rows) * is, 0.0f, 2.0f);
    const Buf yb = upload(hy), idb = upload(ids), shb = upload(hsh), gtb = upload(hgt), ijb = upload(hij);

    // Mode 0: v21 (default), Mode 1: v2 (STATOR_NO_V21_MOE_COMB_FAST=1), Mode 2: scalar (STATOR_NO_V12_MOE_COMBINE_VEC=1)
    // Mode 3: v21 with y_discard = true, Mode 4: v2 with y_discard = true (when hc_fuse).
    const uint32_t n_modes = (hc_fuse && !overlap_hc) ? 5u : 3u;
    Buf            out[5], hcx[5];
    Status         st[5];
    for (uint32_t m = 0u; m < n_modes; ++m) {
        p17_flag(kMoeCombineFastDisableEnv, m == 1u || m == 4u);
        p17_flag("STATOR_NO_V12_MOE_COMBINE_VEC", m == 2u);
        if (overlap_hc) {
            // Deliberately place `out` inside the first stream of `hc_x` to exercise `hc_pre == 0` fallback.
            hcx[m] = upload(hhc);
            out[m] = make_buf(16u);
        } else {
            out[m] = make_buf(uint64_t(rows) * os * 2u);
            fill(out[m], 0xA5u);
            hcx[m] = hc_fuse ? upload(hhc) : make_buf(16u);
        }
        MoeCombineArgs a{};
        a.y_experts = yb.view();
        a.ids       = idb.view();
        if (has_shared) {
            a.shared      = shb.view();
            a.shared_gate = gtb.view();
        }
        a.out           = overlap_hc ? hcx[m].view() : out[m].view();
        a.rows          = rows;
        a.top_k         = top_k;
        a.d_model       = d;
        a.shared_stride = ss;
        a.gate_stride   = gate_stride;
        a.out_stride    = overlap_hc ? hs : os;
        a.has_shared    = has_shared;
        a.hf_bitwise    = hf;
        a.hc_fuse       = hc_fuse;
        a.y_discard     = (m == 3u || m == 4u) || (!hc_fuse && (rows & 1u) != 0u);
        if (hc_fuse) {
            a.hc_x          = hcx[m].view();
            a.hc_inj        = ijb.view();
            a.hc_count      = hc_count;
            a.hc_row_stride = hs;
            a.inj_stride    = is;
        }
        st[m] = run_frame([&](CudaStream& s) { return K().moe_combine(s, a); });
    }
    p17_flag(kMoeCombineFastDisableEnv, false);
    p17_flag("STATOR_NO_V12_MOE_COMBINE_VEC", false);

    bool all_ok = true;
    for (uint32_t m = 0u; m < n_modes; ++m) {
        all_ok = all_ok && st[m].ok() && guards_ok(out[m]) && guards_ok(hcx[m]);
    }
    if (!check(all_ok, "%s: all modes launched cleanly with canaries intact", nm.c_str())) {
        return;
    }

    size_t d_v2 = 0u, d_sc = 0u;
    bool   fin = true;
    for (uint32_t r = 0u; r < rows; ++r) {
        if (!overlap_hc) {
            d_v2 += p20_bit_diffs(out[0].as<uint16_t>() + size_t(r) * os, out[1].as<uint16_t>() + size_t(r) * os, d);
            d_sc += p20_bit_diffs(out[0].as<uint16_t>() + size_t(r) * os, out[2].as<uint16_t>() + size_t(r) * os, d);
            fin  = fin && p20_finite_bf16(out[0].as<uint16_t>() + size_t(r) * os, d);
        }
    }
    const size_t dh_v2 = hc_fuse ? p20_bit_diffs(hcx[0].as<uint16_t>(), hcx[1].as<uint16_t>(), size_t(rows) * hs) : 0u;
    const size_t dh_sc = hc_fuse ? p20_bit_diffs(hcx[0].as<uint16_t>(), hcx[2].as<uint16_t>(), size_t(rows) * hs) : 0u;
    check(d_v2 == 0u && d_sc == 0u && dh_v2 == 0u && dh_sc == 0u && fin,
          "%s: v21 == v2 == scalar 0-bit (out diffs v2=%zu sc=%zu, hc diffs v2=%zu sc=%zu, fin=%d)", nm.c_str(), d_v2,
          d_sc, dh_v2, dh_sc, int(fin));

    if (n_modes == 5u) {
        const bool   out_untouched = all_bytes(out[3], 0xA5u);
        const size_t dh_disc_v21 =
            p20_bit_diffs(hcx[0].as<uint16_t>(), hcx[3].as<uint16_t>(), size_t(rows) * hs);
        const size_t dh_disc_v2 =
            p20_bit_diffs(hcx[0].as<uint16_t>(), hcx[4].as<uint16_t>(), size_t(rows) * hs);
        size_t d_disc_v2_out = 0u;
        for (uint32_t r = 0u; r < rows; ++r) {
            d_disc_v2_out +=
                p20_bit_diffs(out[0].as<uint16_t>() + size_t(r) * os, out[4].as<uint16_t>() + size_t(r) * os, d);
        }
        check(out_untouched && dh_disc_v21 == 0u && dh_disc_v2 == 0u && d_disc_v2_out == 0u,
              "%s: y_discard=true (v21 out untouched=%d, hc_x diffs=%zu; rollback v2 out diffs=%zu hc_x diffs=%zu)",
              nm.c_str(), int(out_untouched), dh_disc_v21, d_disc_v2_out, dh_disc_v2);
    }
}

void p22_combine(uint32_t trials) {
    P17Env g_epi(kFp8EpilogueV2DisableEnv), g_comb(kMoeCombineFastDisableEnv),
        g_vec("STATOR_NO_V12_MOE_COMBINE_VEC");
    unsetenv(kFp8EpilogueV2DisableEnv);
    unsetenv(kMoeCombineFastDisableEnv);
    unsetenv("STATOR_NO_V12_MOE_COMBINE_VEC");

    // Deterministic edge matrix: Qwen4 D=2048 K=8 HC=4, negative/tied ids, zero expert rows, non-4 HC, overlap out/hc_x.
    p22_combine_case("P22c Qwen4-prefill D=2048 K=8 HC=4", 64u, 8u, 2048u, 0u, 0u, 1u, true, false, true, 4u, 0u, 0u,
                     4u, false, false, false);
    p22_combine_case("P22c zero-y + -0.0 + neg ids", 33u, 8u, 2048u, 8u, 8u, 2u, false, false, true, 4u, 8u, 1u, 3u,
                     true, true, false);
    p22_combine_case("P22c overlap out/hc_x (hc_pre=0)", 17u, 8u, 512u, 0u, 0u, 1u, true, true, true, 4u, 0u, 0u, 4u,
                     false, false, true);
    p22_combine_case("P22c K=16 HC=8 D=520", 25u, 16u, 520u, 8u, 8u, 3u, true, true, true, 8u, 8u, 2u, 6u, true, false,
                     false);
    p22_combine_case("P22c K=1 no_hc y_discard ignored", 19u, 1u, 128u, 0u, 0u, 1u, false, false, false, 4u, 0u, 0u,
                     2u, false, true, false);

    for (uint32_t t = 0u; t < trials; ++t) {
        const uint32_t rows     = g_rng.range(8u, 128u);
        const uint32_t k        = (g_rng.below(2u) == 0u) ? 8u : g_rng.range(1u, 16u);
        const uint32_t d        = 8u * g_rng.range(1u, 260u);
        const uint32_t out_pad  = 8u * g_rng.below(3u);
        const uint32_t sh_pad   = 8u * g_rng.below(3u);
        const uint32_t gate_str = g_rng.range(1u, 4u);
        const bool     has_sh   = g_rng.below(4u) != 0u;
        const bool     hf       = g_rng.below(2u) == 0u;
        const bool     hc       = g_rng.below(4u) != 0u;
        const uint32_t hcc      = (g_rng.below(2u) == 0u) ? 4u : g_rng.range(1u, 8u);
        const uint32_t hc_pad   = 8u * g_rng.below(3u);
        const uint32_t inj_pad  = g_rng.below(4u);
        const uint32_t id_range = (g_rng.below(2u) == 0u) ? std::max(1u, k / 2u) : 64u;
        const bool     neg_ids  = g_rng.below(3u) == 0u;
        const bool     zero_y   = g_rng.below(4u) == 0u;
        p22_combine_case(fmt("P22c[r%u] R=%u K=%u D=%u HC=%u", t, rows, k, d, hcc), rows, k, d, out_pad, sh_pad,
                         gate_str, has_sh, hf, hc, hcc, hc_pad, inj_pad, id_range, neg_ids, zero_y, false);
    }
}

void prop_v21_moe_comb(uint32_t trials) {
    section("P22 v0.21.0 fast zero-atomic MoE combine (vec8_v21 + y_discard)");
    begin_property(22);
    p22_flags_live();
    p22_probe();
    p22_combine(trials);
}

// =================================================================================================================
// P23 v0.22.0 native mxf4nvf4 MoE (1x A pre-quantisation into T residual E2M1 + UE4M3 terms, raw NVFP4_G16 weights,
// ring_bm64_v22 / down_ares_bm64_v22). Not bitwise W4A8: accuracy vs FP64 / W4A16, 0-bit parity between the V22
// variants (planar vs in-place records, ring vs A-resident down), STATOR_NO_V22_MXF4_MOE=1 0-bit == W4A8 V2.
// =================================================================================================================

bool p23_bf_nan(uint16_t v) {
    return (v & 0x7F80u) == 0x7F80u && (v & 0x007Fu) != 0u;
}
bool p23_bf_finite(uint16_t v) {
    return (v & 0x7F80u) != 0x7F80u;
}

// P23a (CPU): live env flags (never cached) + byte-fit proofs of the planar x record in y and the in-place h record.
void prop_v22_cpu() {
    section("P23a v0.22.0 STATOR_NO_V22_MXF4_MOE / STATOR_V22_MXF4_TERMS live + V22 scratch byte fit (CPU)");
    begin_property(23);
    P17Env             g0(nv::kV22Mxf4MoeDisableEnv), g1(nv::kV22Mxf4TermsEnv);
    static const char* kOff[] = {"1", "yes", "true", "on", "", "false", "2"};
    bool               ok     = true;
    unsetenv(nv::kV22Mxf4MoeDisableEnv);
    ok = ok && nv::v22_mxf4_moe_enabled();
    setenv(nv::kV22Mxf4MoeDisableEnv, "0", 1);
    ok = ok && nv::v22_mxf4_moe_enabled();
    for (const char* v : kOff) {
        setenv(nv::kV22Mxf4MoeDisableEnv, v, 1);
        ok = ok && !nv::v22_mxf4_moe_enabled();
    }
    unsetenv(nv::kV22Mxf4MoeDisableEnv);
    ok = ok && nv::v22_mxf4_moe_enabled();
    check(ok, "P23a STATOR_NO_V22_MXF4_MOE re-read live (unset / '0' -> V22; '1' 'yes' 'true' 'on' '' 'false' '2' -> "
              "rollback)");

    struct TV {
        const char* v;
        uint32_t    t;
    };
    static const TV kTv[] = {{nullptr, 2u}, {"", 2u},   {"0", 2u},  {"1", 1u},  {"2", 2u}, {"3", 3u},
                             {"4", 2u},     {"12", 2u}, {" 1", 2u}, {"1 ", 2u}, {"x", 2u}, {"3", 3u}};
    bool okt = true;
    for (const TV& tv : kTv) {
        if (tv.v != nullptr) {
            setenv(nv::kV22Mxf4TermsEnv, tv.v, 1);
        } else {
            unsetenv(nv::kV22Mxf4TermsEnv);
        }
        okt = okt && nv::v22_mxf4_terms() == tv.t;
    }
    unsetenv(nv::kV22Mxf4TermsEnv);
    okt = okt && nv::v22_mxf4_terms() == nv::kV22Mxf4DefaultTerms && nv::kV22Mxf4DefaultTerms == 2u;
    check(okt, "P23a STATOR_V22_MXF4_TERMS re-read live ('1' / '2' / '3' -> 1 / 2 / 3; unset '' '0' '4' '12' ' 1' "
               "'1 ' 'x' -> 2)");

    bool fit = nv::detail::nvfp4_v22_mxf4_row_bytes(512u, 1u) == 292u &&
               nv::detail::nvfp4_v22_mxf4_row_bytes(512u, 2u) == 580u &&
               nv::detail::nvfp4_v22_mxf4_row_bytes(512u, 3u) == 868u;
    for (uint32_t T = 1u; T <= 3u; ++T) {
        fit = fit && nv::detail::nvfp4_v22_mxf4_row_bytes(512u, T) <= 512u * 2u; // in-place h, I = 512
        for (const uint32_t topk : {1u, 2u, 8u}) {
            for (const uint32_t D : {64u, 576u, 1216u, 2048u}) {
                for (const uint32_t R : {1025u, 4096u, 33915u}) {
                    fit = fit && nv::detail::nvfp4_moe_v22_mxf4_scratch_bytes(R, D, T) + 15u <=
                                     uint64_t(R) * topk * D * 2u; // planar x in y_experts [P, D] (+ align16 slack)
                }
            }
        }
    }
    check(fit, "P23a byte fit: in-place h record 292 / 580 / 868 B <= 1024 B per I = 512 row (T = 1 / 2 / 3); planar "
               "x record + 15 B <= y_experts for top_k in {1, 2, 8}, D in {64 .. 2048}, rows up to 33915");
}

void p23_probe() {
    uint32_t     ml = 0xFFFFFFFFu, mr = 0xFFFFFFFFu, ms = 0xFFFFFFFFu, mb = 0u, n = 0u;
    const Status st = nv::detail::nvfp4_mma_v22_mxf4_probe_for_test(&ml, &mr, &ms, &mb, &n);
    check(st.ok() && n == 11u && ml == 0u,
          "P23b quant_rows_v22<1..3> + ring_bm64_v22<gate_up|down, 1..3> + down_ares_bm64_v22<1, 2> (%u inspected): "
          "max localSizeBytes = %u (STACK: 0, LOCAL: 0) (%s)",
          n, ml, st.message.c_str());
    check(st.ok() && mr > 0u && mr <= 128u, "P23b same kernels: max numRegs = %u (<= 128) (%s)", mr,
          st.message.c_str());
    check(st.ok() && ms <= 49152u, "P23b same kernels: max static SMEM = %u B (<= 49152, no opt-in) (%s)", ms,
          st.message.c_str());
    check(st.ok() && mb >= 2u, "P23b same kernels: min resident 256-thread blocks / SM = %u (>= 2) (%s)", mb,
          st.message.c_str());
}

// P23c quantiser record: per element |x / s_row - sum_t s_t q_t| <= s_{T-1} (half the widest E2M1 step) for every
// finite row, s_row a power of 2 with rmax / s_row in (512, 1024], UE4M3 scales normal or 0, non-finite rows: s_row
// NaN and all-zero codes.
void p23_quant_case(uint32_t rows, uint32_t K) {
    std::vector<uint16_t> act = rand_bf16(size_t(rows) * K, -2.0f, 2.0f);
    std::vector<uint8_t>  bad(rows, 0u);
    for (uint32_t r = 0u; r < rows; ++r) {
        uint16_t* const row = act.data() + size_t(r) * K;
        switch (r % 8u) {
            case 1: std::fill(row, row + K, uint16_t(0)); break;
            case 2: std::fill(row, row + K, uint16_t(0x8000u)); break; // -0.0
            case 3: row[g_rng.below(K)] = f2bf(300.0f); break;         // outlier
            case 4:
                for (uint32_t k = 0u; k < K; ++k) {
                    row[k] = f2bf(bf2f(row[k]) * (k < 16u ? 1.0f : 1e-6f)); // tiny blocks (UE4M3 floor 2^-6)
                }
                break;
            case 5: {
                static const uint16_t kNf[3] = {0x7F80u, 0xFF80u, 0x7FC0u}; // +Inf, -Inf, qNaN
                row[g_rng.below(K)]          = g_rng.pick(kNf);
                bad[r]                       = 1u;
                break;
            }
            default: break;
        }
    }
    const Buf xb = upload(act);
    for (uint32_t T = 1u; T <= 3u; ++T) {
        const Buf    out = make_buf(nv::detail::nvfp4_moe_v22_mxf4_scratch_bytes(rows, K, T));
        const Status st  = run_frame([&](CudaStream& s) {
            return nv::detail::launch_nvfp4_mxf4_quant_v22_for_test(s.raw_stream(), xb.as<uint16_t>(), rows, K, T,
                                                                    out.as<void>());
        });
        if (st.code == stator::ErrorCode::Unsupported) {
            std::printf("  [SKIP] P23c quant: %s\n", st.message.c_str());
            return;
        }
        const uint32_t nk  = K / 64u;
        const uint8_t* q   = out.as<uint8_t>();
        const uint8_t* sc  = q + size_t(rows) * nk * T * 32u;
        const float*   srw = reinterpret_cast<const float*>(sc + size_t(rows) * nk * T * 4u);
        bool           ok  = st.ok() && guards_ok(out);
        double         worst = 0.0; // max |err| / bound over finite rows
        for (uint32_t r = 0u; r < rows && ok; ++r) {
            const float s_row = srw[r];
            double      rmax  = 0.0;
            for (uint32_t k = 0u; k < K; ++k) {
                rmax = std::max(rmax, std::fabs(double(bf2f(act[size_t(r) * K + k]))));
            }
            if (bad[r] != 0u) {
                ok = ok && std::isnan(s_row);
                for (uint32_t i = 0u; i < nk * T * 32u; ++i) {
                    ok = ok && (q[size_t(r) * nk * T * 32u + i] & 0x77u) == 0u;
                }
                continue;
            }
            if (rmax == 0.0) {
                ok = ok && s_row == 0.0f;
                continue;
            }
            int          ex    = 0;
            const bool   pow2  = std::frexp(double(s_row), &ex) == 0.5; // mantissa exactly 0.5 <=> power of 2
            const double ratio = rmax / double(s_row);
            ok                 = ok && pow2 && ratio > 512.0 && ratio <= 1024.0;
            for (uint32_t kt = 0u; kt < nk; ++kt) {
                for (uint32_t b = 0u; b < 4u; ++b) {
                    double rec[16] = {};
                    double s_last  = 0.0;
                    for (uint32_t t = 0u; t < T; ++t) {
                        const uint8_t  code = sc[(size_t(r) * nk + kt) * T * 4u + t * 4u + b];
                        const double   sv   = double(e4m3_f(code));
                        const uint8_t* qb   = q + (size_t(r) * nk + kt) * T * 32u + t * 32u + b * 8u;
                        ok                  = ok && (code == 0u || (code >= 8u && code <= 126u));
                        for (uint32_t j = 0u; j < 16u; ++j) {
                            const uint32_t nib = (j & 1u) != 0u ? uint32_t(qb[j / 2u] >> 4) : uint32_t(qb[j / 2u] & 0xFu);
                            rec[j] += sv * double(e2m1_f(nib));
                        }
                        s_last = sv;
                    }
                    for (uint32_t j = 0u; j < 16u; ++j) {
                        const double xv  = double(bf2f(act[size_t(r) * K + kt * 64u + b * 16u + j])) / double(s_row);
                        const double err = std::fabs(xv - rec[j]);
                        // + FP32 residual / scale rounding slack (one ulp-scale term per element)
                        const double bnd = s_last * 1.0001 + 1e-6 * std::fabs(xv) + 1e-30;
                        worst            = std::max(worst, err / bnd);
                    }
                }
            }
        }
        check(ok && worst <= 1.0,
              "P23c quant_rows_v22<%u> rows=%u K=%u: s_row power of 2 (rmax / s_row in (512, 1024]), UE4M3 codes "
              "normal / 0, non-finite rows -> NaN s_row + zero codes, |x / s_row - sum s_t q_t| <= s_last (worst "
              "%.3f), canaries intact (%s)",
              T, rows, K, worst, st.message.c_str());
    }
}

// Direct gate_up (any rows, BM = 64 tile list): accuracy vs FP64 for T = 1 / 2 / 3 (monotone), non-finite rows
// propagate NaN to their own h rows only (finite rows BITWISE == a run with those rows zeroed), invalid-id y rows
// 0x0000, valid h rows written, canaries intact. false => sm_120+ unsupported (skip).
bool p23_gate_up_case(const std::string& nm, uint32_t K, uint32_t N, uint32_t topk, const std::vector<uint32_t>& counts,
                      bool special) {
    const uint32_t             E    = uint32_t(counts.size());
    const uint32_t             rows = (p17_sum(counts) + 9u + topk - 1u) / topk;
    const uint32_t             P    = rows * topk;
    const std::vector<int32_t> ids  = p17_ids(counts, E, P);
    const P17Proj              w0   = p17_proj(E, N, K);
    const P17Proj              w1   = p17_proj(E, N, K);
    std::vector<uint16_t>      act  = rand_bf16(size_t(rows) * K, -2.0f, 2.0f);
    std::vector<uint8_t>       bad(rows, 0u);
    if (special && rows >= 7u) {
        uint16_t* const a = act.data();
        std::fill(a, a + K, uint16_t(0));                       // row 0: +0
        std::fill(a + K, a + 2u * K, uint16_t(0x8000u));        // row 1: -0
        a[2u * K + g_rng.below(K)] = f2bf(200.0f);              // row 2: ~100x outlier
        for (uint32_t k = 0u; k < K; ++k) {
            a[3u * K + k] = f2bf(bf2f(a[3u * K + k]) * 1e-4f); // row 3: tiny
        }
        a[4u * K + g_rng.below(K)] = 0x7F80u; // +Inf
        a[5u * K + g_rng.below(K)] = 0xFF80u; // -Inf
        a[6u * K + g_rng.below(K)] = 0x7FC0u; // qNaN
        bad[4] = bad[5] = bad[6] = 1u;
    }
    const std::vector<uint16_t> wts(P, f2bf(0.25f));
    const Buf                   xb  = upload(act);
    const Buf                   idb = upload(ids);
    const Buf                   wtb = upload(wts);

    auto run = [&](uint32_t T, const Buf& x) {
        P21Run o;
        o.h   = make_buf(uint64_t(P) * N * 2u);
        o.y   = make_buf(uint64_t(P) * K * 2u);
        o.ws  = make_buf(nv::nvfp4_group_ws_bytes(rows, topk, E));
        o.scr = make_buf(nv::detail::nvfp4_moe_v22_mxf4_scratch_bytes(rows, K, T));
        fill(o.h, 0xCCu);
        fill(o.y, 0xCCu);
        nv::detail::Nvfp4GroupLaunch gl{};
        gl.x         = x.view().dev_ptr<const uint16_t>();
        gl.ids       = idb.view().dev_ptr<const int32_t>();
        gl.weights   = wtb.view().dev_ptr<const uint16_t>();
        gl.w.w_gate  = p17_w(w0);
        gl.w.sb_gate = p17_sb(w0);
        gl.w.st_gate = p17_st(w0);
        gl.w.w_up    = p17_w(w1);
        gl.w.sb_up   = p17_sb(w1);
        gl.w.st_up   = p17_st(w1);
        gl.h         = o.h.view().dev_ptr<uint16_t>();
        gl.y         = o.y.view().dev_ptr<uint16_t>();
        gl.ws        = o.ws.view().dev_ptr<void>();
        gl.rows      = rows;
        gl.top_k     = topk;
        gl.n_experts = E;
        gl.d_model   = K;
        gl.d_ff      = N;
        o.st         = run_frame([&](CudaStream& s) {
            return nv::detail::launch_nvfp4_moe_v22_mxf4_for_test(s.raw_stream(), gl, true, T, 0u,
                                                                  o.scr.view().dev_ptr<void>(), o.scr.bytes);
        });
        return o;
    };

    // FP64 reference (finite rows only): h = silu(x . Wg) * (x . Wu).
    std::vector<float> g32(size_t(E) * N * K), u32(size_t(E) * N * K), a32(act.size());
    for (uint32_t e = 0u; e < E; ++e) {
        for (uint32_t n = 0u; n < N; ++n) {
            for (uint32_t k = 0u; k < K; ++k) {
                const size_t i = (size_t(e) * N + n) * K + k;
                g32[i]         = float(w0.q.w64(e, n, k));
                u32[i]         = float(w1.q.w64(e, n, k));
            }
        }
    }
    for (size_t i = 0; i < act.size(); ++i) {
        a32[i] = bf2f(act[i]);
    }
    std::vector<double> ref(size_t(P) * N, 0.0);
    double              mx = 0.0;
    for (uint32_t pi = 0u; pi < P; ++pi) {
        const int32_t e = ids[pi];
        if (e < 0 || uint32_t(e) >= E || bad[pi / topk] != 0u) {
            continue;
        }
        const float* a = a32.data() + size_t(pi / topk) * K;
        for (uint32_t n = 0u; n < N; ++n) {
            const float* g = g32.data() + (size_t(e) * N + n) * K;
            const float* u = u32.data() + (size_t(e) * N + n) * K;
            double       s0 = 0.0, s1 = 0.0;
            for (uint32_t k = 0u; k < K; ++k) {
                s0 += double(a[k]) * double(g[k]);
                s1 += double(a[k]) * double(u[k]);
            }
            const double r              = s0 / (1.0 + std::exp(-s0)) * s1;
            ref[size_t(pi) * N + n] = r;
            mx                          = std::max(mx, std::fabs(r));
        }
    }

    static const double kRel[3] = {0.25, 3e-2, 8e-3};
    static const double kMax[3] = {0.6, 0.2, 0.06};
    double              rel[3]  = {0.0, 0.0, 0.0};
    Buf                 h2;
    for (uint32_t T = 1u; T <= 3u; ++T) {
        const P21Run o = run(T, xb);
        if (o.st.code == stator::ErrorCode::Unsupported) {
            std::printf("  [SKIP] %s: %s\n", nm.c_str(), o.st.message.c_str());
            return false;
        }
        bool prop = true;
        std::vector<double> got, want;
        const uint16_t*     hg = o.h.as<uint16_t>();
        for (uint32_t pi = 0u; pi < P && o.st.ok(); ++pi) {
            const int32_t e = ids[pi];
            if (e < 0 || uint32_t(e) >= E) {
                continue;
            }
            const bool nf = bad[pi / topk] != 0u;
            for (uint32_t n = 0u; n < N; ++n) {
                const uint16_t v = hg[size_t(pi) * N + n];
                prop             = prop && (nf ? p23_bf_nan(v) : p23_bf_finite(v));
                if (!nf) {
                    got.push_back(double(bf2f(v)));
                    want.push_back(ref[size_t(pi) * N + n]);
                }
            }
        }
        check(o.st.ok() && prop && guards_ok(o.h) && guards_ok(o.y) && guards_ok(o.ws) && guards_ok(o.scr) &&
                  p17_invalid_rows_zero(ids, E, o.y, K) && p17_valid_rows_written(ids, E, o.h, N),
              "%s T=%u: launched (%s), non-finite x rows -> NaN h rows only, finite rows finite, invalid-id y rows "
              "0x0000, valid h rows written, canaries intact",
              nm.c_str(), T, o.st.message.c_str());
        const Err er = measure(got.size(), [&](size_t i) { return got[i]; }, [&](size_t i) { return want[i]; });
        rel[T - 1u]  = er.rel_l2;
        tol(fmt("%s T=%u h vs FP64 W4A16", nm.c_str(), T), er, kMax[T - 1u] * mx + 1e-6, kRel[T - 1u]);
        if (T == 2u) {
            h2 = o.h;
        }
    }
    check(rel[2] <= rel[1] && rel[1] <= rel[0], "%s accuracy monotone in T: rel_l2 T3 %.3e <= T2 %.3e <= T1 %.3e",
          nm.c_str(), rel[2], rel[1], rel[0]);
    if (special) {
        std::vector<uint16_t> clean = act;
        for (uint32_t r = 0u; r < rows; ++r) {
            if (bad[r] != 0u) {
                std::fill(clean.begin() + std::ptrdiff_t(size_t(r) * K), clean.begin() + std::ptrdiff_t(size_t(r + 1u) * K),
                          uint16_t(0));
            }
        }
        const Buf    xc = upload(clean);
        const P21Run oc = run(2u, xc);
        bool         eq = oc.st.ok();
        for (uint32_t pi = 0u; pi < P && eq; ++pi) {
            const int32_t e = ids[pi];
            if (e >= 0 && uint32_t(e) < E && bad[pi / topk] == 0u) {
                eq = same_host(h2.as<uint16_t>() + size_t(pi) * N, oc.h.as<uint16_t>() + size_t(pi) * N, size_t(N) * 2u);
            }
        }
        check(eq, "%s T=2: Inf / NaN rows do not poison other rows (finite rows BITWISE == run with them zeroed)",
              nm.c_str());
    }
    return true;
}

// Direct down (K = 512): DownRing (planar) == DownInPlace (in-place h) == DownAres (T <= 2) BITWISE; planar variants
// leave h intact; DownAres at T = 3 declined (InvalidArgument, y untouched); accuracy vs FP64 (monotone in T).
// v0.24.0: K = 256 (TP = 2 d_ff shard) exercises down_ares_bm64_v22<T, 256> the same way.
bool p23_down_case(const std::string& nm, uint32_t N, uint32_t topk, const std::vector<uint32_t>& counts,
                   uint32_t K = 512u) {
    const uint32_t              E    = uint32_t(counts.size());
    const uint32_t              rows = (p17_sum(counts) + 9u + topk - 1u) / topk;
    const uint32_t              P    = rows * topk;
    const std::vector<int32_t>  ids  = p17_ids(counts, E, P);
    const P17Proj               w0   = p17_proj(E, N, K);
    const std::vector<uint16_t> act  = rand_bf16(size_t(P) * K, -2.0f, 2.0f);
    std::vector<uint16_t>       wts(P);
    for (auto& v : wts) {
        v = f2bf(g_rng.unif(0.1f, 0.5f));
    }
    const Buf idb = upload(ids);
    const Buf wtb = upload(wts);

    auto run = [&](uint32_t T, uint32_t variant) {
        P21Run o;
        o.h   = upload(act); // A of the down GEMM
        o.y   = make_buf(uint64_t(P) * N * 2u);
        o.ws  = make_buf(nv::nvfp4_group_ws_bytes(rows, topk, E));
        o.scr = make_buf(nv::detail::nvfp4_moe_v22_mxf4_scratch_bytes(P, K, T));
        fill(o.y, 0xCCu);
        nv::detail::Nvfp4GroupLaunch gl{};
        gl.ids       = idb.view().dev_ptr<const int32_t>();
        gl.weights   = wtb.view().dev_ptr<const uint16_t>();
        gl.w.w_down  = p17_w(w0);
        gl.w.sb_down = p17_sb(w0);
        gl.w.st_down = p17_st(w0);
        gl.h         = o.h.view().dev_ptr<uint16_t>();
        gl.y         = o.y.view().dev_ptr<uint16_t>();
        gl.ws        = o.ws.view().dev_ptr<void>();
        gl.rows      = rows;
        gl.top_k     = topk;
        gl.n_experts = E;
        gl.d_model   = N;
        gl.d_ff      = K;
        o.st         = run_frame([&](CudaStream& s) {
            return nv::detail::launch_nvfp4_moe_v22_mxf4_for_test(s.raw_stream(), gl, false, T, variant,
                                                                  o.scr.view().dev_ptr<void>(), o.scr.bytes);
        });
        return o;
    };

    std::vector<double> ref(size_t(P) * N, 0.0);
    double              mx = 0.0;
    {
        std::vector<float> w32(size_t(E) * N * K);
        for (uint32_t e = 0u; e < E; ++e) {
            for (uint32_t n = 0u; n < N; ++n) {
                for (uint32_t k = 0u; k < K; ++k) {
                    w32[(size_t(e) * N + n) * K + k] = float(w0.q.w64(e, n, k));
                }
            }
        }
        for (uint32_t pi = 0u; pi < P; ++pi) {
            const int32_t e = ids[pi];
            if (e < 0 || uint32_t(e) >= E) {
                continue;
            }
            const double wk = double(bf2f(wts[pi]));
            for (uint32_t n = 0u; n < N; ++n) {
                const float* w = w32.data() + (size_t(e) * N + n) * K;
                double       s = 0.0;
                for (uint32_t k = 0u; k < K; ++k) {
                    s += double(bf2f(act[size_t(pi) * K + k])) * double(w[k]);
                }
                ref[size_t(pi) * N + n] = s * wk;
                mx                      = std::max(mx, std::fabs(s * wk));
            }
        }
    }

    static const double kRel[3] = {0.25, 3e-2, 8e-3};
    static const double kMax[3] = {0.6, 0.2, 0.06};
    double              rel[3]  = {0.0, 0.0, 0.0};
    const uint64_t      yn      = uint64_t(P) * N * 2u;
    for (uint32_t T = 1u; T <= 3u; ++T) {
        const P21Run ring = run(T, nv::detail::kNvfp4V22DownRing);
        if (ring.st.code == stator::ErrorCode::Unsupported) {
            std::printf("  [SKIP] %s: %s\n", nm.c_str(), ring.st.message.c_str());
            return false;
        }
        const P21Run inpl = run(T, nv::detail::kNvfp4V22DownInPlace);
        check(ring.st.ok() && inpl.st.ok() && guards_ok(ring.y) && guards_ok(ring.h) && guards_ok(ring.scr) &&
                  guards_ok(ring.ws) && guards_ok(inpl.y) && guards_ok(inpl.h) &&
                  same_host(ring.h.as<uint16_t>(), act.data(), act.size() * 2u) &&
                  p17_invalid_rows_zero(ids, E, ring.y, N) && p17_valid_rows_written(ids, E, ring.y, N) &&
                  same(inpl.y, ring.y, yn),
              "%s T=%u: DownInPlace y BITWISE == DownRing (planar, h intact), invalid-id y rows 0x0000, valid rows "
              "written, canaries intact (%s / %s)",
              nm.c_str(), T, ring.st.message.c_str(), inpl.st.message.c_str());
        const P21Run ares = run(T, nv::detail::kNvfp4V22DownAres);
        if (T <= 2u) {
            check(ares.st.ok() && same(ares.y, ring.y, yn) && guards_ok(ares.y) && guards_ok(ares.scr),
                  "%s T=%u: DownAres (n_group 8, resident A) y BITWISE == DownRing (%s)", nm.c_str(), T,
                  ares.st.message.c_str());
        } else {
            check(ares.st.code == stator::ErrorCode::InvalidArgument && all_bytes(ares.y, 0xCCu),
                  "%s T=3: DownAres declined (InvalidArgument before any launch, y untouched)", nm.c_str());
        }
        std::vector<double> got, want;
        const uint16_t*     yg = ring.y.as<uint16_t>();
        for (uint32_t pi = 0u; pi < P; ++pi) {
            const int32_t e = ids[pi];
            if (e < 0 || uint32_t(e) >= E) {
                continue;
            }
            for (uint32_t n = 0u; n < N; ++n) {
                got.push_back(double(bf2f(yg[size_t(pi) * N + n])));
                want.push_back(ref[size_t(pi) * N + n]);
            }
        }
        const Err er = measure(got.size(), [&](size_t i) { return got[i]; }, [&](size_t i) { return want[i]; });
        rel[T - 1u]  = er.rel_l2;
        tol(fmt("%s T=%u y vs FP64 W4A16", nm.c_str(), T), er, kMax[T - 1u] * mx + 1e-6, kRel[T - 1u]);
    }
    check(rel[2] <= rel[1] && rel[1] <= rel[0], "%s accuracy monotone in T: rel_l2 T3 %.3e <= T2 %.3e <= T1 %.3e",
          nm.c_str(), rel[2], rel[1], rel[0]);
    return true;
}

void p23_direct() {
    if (!nv::detail::device_supports_hw_fp4_mma()) {
        std::printf("  [SKIP] P23c: mxf4nvf4 (sm_120+) unsupported\n");
        return;
    }
    p23_quant_case(37u, 2048u);
    p23_quant_case(64u, 512u);
    p23_quant_case(9u, 64u);
    // gate_up: Qwen4 D = 2048 / I = 512 with edge expert counts {0, 1, 63, 64, 65, 129, 300} (+ special rows),
    // partial N tiles (72, 136), K = 64 / 512, one hot expert.
    const std::vector<uint32_t> kEdge = {0u, 1u, 63u, 64u, 65u, 129u, 300u, 0u};
    if (!p23_gate_up_case("P23c gate_up D=2048 I=512 edge counts", 2048u, 512u, 8u, kEdge, true)) {
        return;
    }
    p23_gate_up_case("P23c gate_up K=512 N=72 edge counts", 512u, 72u, 2u, kEdge, true);
    p23_gate_up_case("P23c gate_up K=64 N=136 hot expert", 64u, 136u, 4u, {0u, 400u, 3u, 0u}, false);
    // down (K = 512): N = 2048 (16 N-blocks = 2 full groups), 1216 (10: 8 + 2 tail), 136 (2), 72 (1, partial).
    p23_down_case("P23c down N=2048 edge counts", 2048u, 2u, {0u, 1u, 63u, 64u, 65u, 129u, 300u, 2u});
    p23_down_case("P23c down N=1216 hot expert", 1216u, 3u, {500u, 1u, 0u, 66u});
    p23_down_case("P23c down N=136", 136u, 2u, {64u, 65u, 1u, 127u});
    p23_down_case("P23c down N=72", 72u, 1u, {129u, 0u, 3u});
}

// P23d end to end (rows > 1024, I = 512): launch_nvfp4_moe_experts_mma + nvfp4_moe_mma.
void p23_e2e() {
    if (!nv::detail::device_supports_hw_fp4_mma()) {
        std::printf("  [SKIP] P23d: mxf4nvf4 (sm_120+) unsupported\n");
        return;
    }
    P17Env g_v22(nv::kV22Mxf4MoeDisableEnv), g_t(nv::kV22Mxf4TermsEnv), g_v2(kP21Env), g_w8("STATOR_NO_V10_MOE_W4A8"),
        g_hf(nv::kHwFp4MmaEnableEnv), g_ar(nv::kMoeDownAresDisableEnv), g_rr(nv::kMoeRawRingDisableEnv);
    unsetenv(nv::kV22Mxf4MoeDisableEnv);
    unsetenv(nv::kV22Mxf4TermsEnv);
    unsetenv(kP21Env);
    unsetenv("STATOR_NO_V10_MOE_W4A8");
    unsetenv(nv::kHwFp4MmaEnableEnv);
    unsetenv(nv::kMoeDownAresDisableEnv);
    unsetenv(nv::kMoeRawRingDisableEnv);

    constexpr uint32_t   E = 8u, topk = 2u, D = 1216u, I = 512u;
    uint32_t             rows = 1040u;
    const QMoe           m    = make_qmoe(E, topk, D, I, 64u, Router::Normal);
    // I not in {256 (v0.24.0 TP = 2, P24), 512}: declined.
    const QMoe           m2   = make_qmoe(E, topk, D, 192u, 64u, Router::Normal);
    std::vector<int32_t> ids  = p21_ids(2u, E, topk, false, &rows);
    const uint32_t       P    = rows * topk;
    std::vector<uint16_t> wts(P);
    for (auto& v : wts) {
        v = f2bf(g_rng.unif(0.1f, 0.5f));
    }
    const std::vector<uint16_t> act = rand_bf16(size_t(rows) * D, -2.0f, 2.0f);
    const Buf                   xb  = upload(act);
    const Buf                   idb = upload(ids);
    const Buf                   wtb = upload(wts);
    const Buf                   sbd = make_buf(m.d.aux.size() + 4u); // down block scales 2-byte (not 4) aligned
    std::memcpy(sbd.as<uint8_t>() + 2u, m.d.aux.data(), m.d.aux.size());

    struct Out {
        Status   st;
        Buf      h, y, ws;
        uint64_t v22 = 0u, v2 = 0u;
    };
    // terms: STATOR_V22_MXF4_TERMS (nullptr = unset); off: STATOR_NO_V22_MXF4_MOE value (nullptr = unset).
    auto run = [&](const QMoe& mm, const char* terms, const char* off, bool preserve_h, bool no_w8,
                   const uint8_t* sb_down, bool x_in_y) {
        Out o;
        if (terms != nullptr) {
            setenv(nv::kV22Mxf4TermsEnv, terms, 1);
        } else {
            unsetenv(nv::kV22Mxf4TermsEnv);
        }
        if (off != nullptr) {
            setenv(nv::kV22Mxf4MoeDisableEnv, off, 1);
        } else {
            unsetenv(nv::kV22Mxf4MoeDisableEnv);
        }
        p17_flag("STATOR_NO_V10_MOE_W4A8", no_w8);
        o.h  = make_buf(uint64_t(P) * mm.I * 2u);
        o.y  = make_buf(uint64_t(P) * D * 2u);
        o.ws = make_buf(nv::nvfp4_group_ws_bytes(rows, topk, E));
        fill(o.h, 0xCCu);
        fill(o.y, 0xCCu);
        if (x_in_y) {
            std::memcpy(o.y.as<uint16_t>() + 512u, act.data(), act.size() * 2u);
        }
        nv::detail::Nvfp4GroupLaunch gl{};
        gl.x          = x_in_y ? o.y.view().dev_ptr<const uint16_t>() + 512u : xb.view().dev_ptr<const uint16_t>();
        gl.ids        = idb.view().dev_ptr<const int32_t>();
        gl.weights    = wtb.view().dev_ptr<const uint16_t>();
        gl.w.w_gate   = mm.ew.w_gate.dev_ptr<const uint8_t>();
        gl.w.sb_gate  = mm.ew.s_gate_block.dev_ptr<const uint8_t>();
        gl.w.st_gate  = mm.ew.s_gate_tensor.dev_ptr<const float>();
        gl.w.w_up     = mm.ew.w_up.dev_ptr<const uint8_t>();
        gl.w.sb_up    = mm.ew.s_up_block.dev_ptr<const uint8_t>();
        gl.w.st_up    = mm.ew.s_up_tensor.dev_ptr<const float>();
        gl.w.w_down   = mm.ew.w_down.dev_ptr<const uint8_t>();
        gl.w.sb_down  = sb_down != nullptr ? sb_down : mm.ew.s_down_block.dev_ptr<const uint8_t>();
        gl.w.st_down  = mm.ew.s_down_tensor.dev_ptr<const float>();
        gl.h          = o.h.view().dev_ptr<uint16_t>();
        gl.y          = o.y.view().dev_ptr<uint16_t>();
        gl.ws         = o.ws.view().dev_ptr<void>();
        gl.rows       = rows;
        gl.top_k      = topk;
        gl.n_experts  = E;
        gl.d_model    = D;
        gl.d_ff       = mm.I;
        gl.preserve_h = preserve_h;
        const uint64_t c22 = nv::detail::nvfp4_moe_v22_mxf4_launches_for_test();
        const uint64_t c2  = nv::detail::nvfp4_moe_w4a8_v2_launches_for_test();
        o.st = run_frame([&](CudaStream& s) { return nv::detail::launch_nvfp4_moe_experts_mma(s.raw_stream(), gl); });
        o.v22 = nv::detail::nvfp4_moe_v22_mxf4_launches_for_test() - c22;
        o.v2  = nv::detail::nvfp4_moe_w4a8_v2_launches_for_test() - c2;
        unsetenv(nv::kV22Mxf4TermsEnv);
        unsetenv(nv::kV22Mxf4MoeDisableEnv);
        p17_flag("STATOR_NO_V10_MOE_W4A8", false);
        return o;
    };
    auto y_err = [&](const Buf& got, const Buf& want) {
        std::vector<double> g, w;
        for (uint32_t pi = 0u; pi < P; ++pi) {
            if (ids[pi] < 0 || uint32_t(ids[pi]) >= E) {
                continue;
            }
            for (uint32_t d = 0u; d < D; ++d) {
                g.push_back(double(bf2f(got.as<uint16_t>()[size_t(pi) * D + d])));
                w.push_back(double(bf2f(want.as<uint16_t>()[size_t(pi) * D + d])));
            }
        }
        return measure(g.size(), [&](size_t i) { return g[i]; }, [&](size_t i) { return w[i]; });
    };
    const uint64_t yn = uint64_t(P) * D * 2u;
    const uint64_t hn = uint64_t(P) * I * 2u;
    const std::string nm = fmt("P23d rows=%u top_k=%u E=%u D=%u I=%u", rows, topk, E, D, I);

    // W4A16 reference (STATOR_NO_V10_MOE_W4A8=1: neither W4A8 nor V22) and the W4A8 V2 rollback.
    const Out ref = run(m, nullptr, nullptr, false, true, nullptr, false);
    const Out off = run(m, nullptr, "1", false, false, nullptr, false);
    check(ref.st.ok() && ref.v22 == 0u && ref.v2 == 0u && off.st.ok() && off.v22 == 0u && off.v2 == 1u &&
              guards_ok(off.h) && guards_ok(off.y) && p17_invalid_rows_zero(ids, E, off.y, D),
          "%s W4A16 ref (v22 +%u, v2 +%u) / STATOR_NO_V22_MXF4_MOE=1 -> W4A8 V2 (v22 +%u, v2 +%u) (%s / %s)",
          nm.c_str(), unsigned(ref.v22), unsigned(ref.v2), unsigned(off.v22), unsigned(off.v2),
          ref.st.message.c_str(), off.st.message.c_str());
    {
        const Out yes = run(m, nullptr, "yes", false, false, nullptr, false);
        const Out ph  = run(m, nullptr, nullptr, true, false, nullptr, false); // preserve_h: V22 declined
        check(yes.st.ok() && yes.v22 == 0u && yes.v2 == 1u && same(yes.h, off.h, hn) && same(yes.y, off.y, yn) &&
                  ph.st.ok() && ph.v22 == 0u && ph.v2 == 1u && same(ph.h, off.h, hn) && same(ph.y, off.y, yn),
              "%s STATOR_NO_V22_MXF4_MOE=yes and preserve_h=true (V22 declined): h + y_experts BITWISE == W4A8 V2 "
              "(%s / %s)",
              nm.c_str(), yes.st.message.c_str(), ph.st.message.c_str());
    }
    const Err e_w8 = y_err(off.y, ref.y);

    static const char* kTerms[3] = {"1", "2", "3"};
    static const double kRel[3]  = {0.25, 3e-2, 1e-2};
    double              rel[3]   = {0.0, 0.0, 0.0};
    Buf                 yt[3];
    for (uint32_t t = 0u; t < 3u; ++t) {
        const Out o = run(m, kTerms[t], nullptr, false, false, nullptr, false);
        check(o.st.ok() && o.v22 == 1u && o.v2 == 0u && guards_ok(o.h) && guards_ok(o.y) && guards_ok(o.ws) &&
                  p17_invalid_rows_zero(ids, E, o.y, D) && p17_valid_rows_written(ids, E, o.y, D),
              "%s STATOR_V22_MXF4_TERMS=%s: V22 taken (v22 +%u, v2 +%u), invalid-id y rows 0x0000 (staging cleaned), "
              "valid rows written, canaries intact (%s)",
              nm.c_str(), kTerms[t], unsigned(o.v22), unsigned(o.v2), o.st.message.c_str());
        const Err er = y_err(o.y, ref.y);
        rel[t]       = er.rel_l2;
        tol(fmt("%s T=%s y_experts vs W4A16 MMA", nm.c_str(), kTerms[t]), er, 1e30, kRel[t]);
        yt[t] = o.y;
    }
    {
        const Out d0 = run(m, nullptr, "0", false, false, nullptr, false); // "0" == unset == default T = 2
        check(d0.st.ok() && d0.v22 == 1u && same(d0.y, yt[1], yn) && !same(yt[0], yt[1], yn) &&
                  !same(yt[1], yt[2], yn),
              "%s STATOR_NO_V22_MXF4_MOE=0 / terms unset == T=2 BITWISE (deterministic); T=1 / 2 / 3 outputs differ",
              nm.c_str());
    }
    check(rel[2] <= rel[1] && rel[1] <= rel[0] && rel[1] <= e_w8.rel_l2,
          "%s y vs W4A16: T3 %.3e <= T2 %.3e <= T1 %.3e, and T2 <= W4A8 V2 %.3e", nm.c_str(), rel[2], rel[1], rel[0],
          e_w8.rel_l2);

    // Declines (V22 +0, launch still OK).
    {
        const Out a = run(m, nullptr, nullptr, false, false, sbd.view().dev_ptr<const uint8_t>() + 2u, false);
        const Out b = run(m2, nullptr, nullptr, false, false, nullptr, false);
        const Out c = run(m, nullptr, nullptr, false, false, nullptr, true);
        check(a.st.ok() && a.v22 == 0u && b.st.ok() && b.v22 == 0u && c.st.ok() && c.v22 == 0u && guards_ok(c.y),
              "%s V22 declined for sb_down %% 4 == 2 (+%u), I = 192 (+%u), x inside y (+%u) (%s / %s / %s)",
              nm.c_str(), unsigned(a.v22), unsigned(b.v22), unsigned(c.v22), a.st.message.c_str(),
              b.st.message.c_str(), c.st.message.c_str());
    }

    // Full layer: nvfp4_moe_mma (preserve_h = false) at rows > 1024 takes V22 and stays close to the exact path.
    {
        constexpr uint32_t D3 = 576u, R3 = 1040u;
        const QMoe         m3 = make_qmoe(E, topk, D3, I, 64u, Router::Normal);
        Act                a3 = make_act(R3, D3);
        Scr                S1 = make_scr(m3, R3), S2 = make_scr(m3, R3);
        Buf                o1 = make_buf(uint64_t(R3) * D3 * 2u), o2 = make_buf(uint64_t(R3) * D3 * 2u);
        Buf                ws = make_buf(nv::nvfp4_group_ws_bytes(R3, topk, E));
        Status             e1;
        const uint64_t     c22  = nv::detail::nvfp4_moe_v22_mxf4_launches_for_test();
        const bool         took = run_mma(layer_args(m3, S1, a3.xb.view(), o1.view(), o1.view(), a3.injb.view(), R3,
                                                     false, false),
                                          ws, &e1);
        const uint64_t     taken = nv::detail::nvfp4_moe_v22_mxf4_launches_for_test() - c22;
        const Status       e2 = run_exact(layer_args(m3, S2, a3.xb.view(), o2.view(), o2.view(), a3.injb.view(), R3,
                                                     false, false),
                                          true);
        check(took && e1.ok() && e2.ok() && taken == 1u && guards_ok(o1) && guards_ok(ws) && scr_guards_ok(S1),
              "P23d nvfp4_moe_mma rows=%u D=%u I=%u: taken, V22 launches +%u, canaries intact (%s / %s)", R3, D3, I,
              unsigned(taken), e1.message.c_str(), e2.message.c_str());
        if (took && e1.ok() && e2.ok()) {
            const uint16_t* g = o1.as<uint16_t>();
            const uint16_t* r = o2.as<uint16_t>();
            double          mx = 0.0;
            for (size_t i = 0; i < size_t(R3) * D3; ++i) {
                mx = std::max(mx, std::fabs(double(bf2f(r[i]))));
            }
            tol("P23d nvfp4_moe_mma (V22, T=2) out vs nvfp4_moe_exact_chunked",
                measure(size_t(R3) * D3, [&](size_t i) { return double(bf2f(g[i])); },
                        [&](size_t i) { return double(bf2f(r[i])); }),
                0.25 * mx + 1e-3, 3e-2);
        }
    }
}

void prop_v22_mxf4_moe(uint32_t trials) {
    section("P23 v0.22.0 native mxf4nvf4 MoE (1x pre-quant + ring_bm64_v22 / down_ares_bm64_v22)");
    begin_property(23);
    (void)trials;
    p23_probe();
    p23_direct();
    p23_e2e();
}

// =================================================================================================================
// P24 v0.24.0 TP = 2 (routed d_ff = 256 per rank) + 1K prefill:
//   (a, CPU) STATOR_NO_V24_MXF4_TP2 / STATOR_NO_V24_MXF4_1K / STATOR_NO_V24_MOE_EXACT_TP2 re-read live (never cached),
//       the TP = 2 gate_up lanes (32 at d_ff = 256 / d_model = 2048, independent of STATOR_NO_V12_MOE_GU_L32; 64 under
//       the rollback; every other shape unchanged), in-place h record byte fit at I = 256.
//   (b) STACK / LOCAL 0, <= 128 regs, <= 32 KiB static SMEM, >= 2 blocks / SM over the K = 256 A-resident kernels.
//   (c) direct: down_ares_bm64_v22<T, 256> == DownRing == DownInPlace BITWISE (T = 1, 2; T = 3 declined), accuracy vs
//       FP64; gate_up ring_bm64_v22 at N = 256; W4A8 w4a8_down_ares_bm64<256> (n_group 1 / 3 / 4 / 7) == baseline
//       BITWISE.
//   (d) end to end (launch_nvfp4_moe_experts_mma): d_ff = 256 at rows > 1024 takes V22 (T = 1 / 2 / 3), the TP2
//       rollback is BITWISE == STATOR_NO_V22_MXF4_MOE=1 (W4A8 down_ares<256> == raw ring); rows in [512, 1024]
//       (512, 777, 1024; I = 256 and 512) take V22 on BM = 64 tiles, the 1K rollback is BITWISE ==
//       STATOR_NO_V22_MXF4_MOE=1 (v0.23 BM = 32 W4A8), rows 511 / 33 and rows > 1024 are BITWISE unaffected by the 1K
//       flag; full nvfp4_moe_mma layers (I = 256, rows 512 / 777 / 1024 / 1536, terms 1 / 2, hc_fuse on / off) vs
//       nvfp4_moe_exact_chunked with the fused HcWrite BITWISE == qw4_hc_write of the layer's own out.
//   (e) MOE_EXACT_V2 at D = 2048 / I = 256: R = 1..8 G0 (row t of R == the 1-row call, BITWISE) and V2 == v0.9.0
//       rollback BITWISE with the TP2 lanes on AND under STATOR_NO_V24_MOE_EXACT_TP2=1; on vs off within BF16
//       tolerance and not bit-identical (the flag is live).
// =================================================================================================================
constexpr const char* kV24Tp2Env      = "STATOR_NO_V24_MXF4_TP2";
constexpr const char* kV241KEnv       = "STATOR_NO_V24_MXF4_1K";
constexpr const char* kV24ExactTp2Env = "STATOR_NO_V24_MOE_EXACT_TP2";

// P24a (CPU): live flags + TP = 2 gate_up lanes + byte fit.
void prop_v24_cpu() {
    section("P24a v0.24.0 STATOR_NO_V24_{MXF4_TP2, MXF4_1K, MOE_EXACT_TP2} live + TP = 2 gate_up lanes (CPU)");
    begin_property(24);
    P17Env g0(kV24Tp2Env), g1(kV241KEnv), g2(kV24ExactTp2Env), g3(nv::kMoeGuL32DisableEnv);
    struct F {
        const char* env;
        bool (*on)() noexcept;
    };
    static const F     kF[]   = {{kV24Tp2Env, nv::detail::v24_mxf4_tp2_enabled},
                                 {kV241KEnv, nv::detail::v24_mxf4_1k_enabled},
                                 {kV24ExactTp2Env, nv::detail::v24_moe_exact_tp2_enabled}};
    static const char* kOff[] = {"1", "yes", "true", "on", "", "false", "2"};
    for (const F& f : kF) {
        bool ok = true;
        unsetenv(kV24Tp2Env);
        unsetenv(kV241KEnv);
        unsetenv(kV24ExactTp2Env);
        ok = ok && f.on();
        setenv(f.env, "0", 1);
        ok = ok && f.on();
        for (const char* v : kOff) {
            setenv(f.env, v, 1);
            ok = ok && !f.on();
            // the flags are independent of each other
            for (const F& o : kF) {
                ok = ok && (o.env == f.env || o.on());
            }
        }
        unsetenv(f.env);
        ok = ok && f.on();
        check(ok, "P24a %s re-read live (unset / '0' -> v0.24; '1' 'yes' 'true' 'on' '' 'false' '2' -> rollback), "
                  "independent of the other v0.24 flags",
              f.env);
    }

    namespace d = nv::detail;
    unsetenv(kV24ExactTp2Env);
    unsetenv(nv::kMoeGuL32DisableEnv);
    bool lanes = d::v24_moe_gate_up_lanes(256u, 2048u) == 32u &&
                 d::v24_moe_gate_up_lanes(512u, 2048u) == 32u &&
                 d::v24_moe_gate_up_lanes(256u, 256u) == d::nvfp4_v16_lanes(256u, 256u) &&
                 d::v24_moe_gate_up_lanes(256u, 4096u) == d::nvfp4_v16_lanes(256u, 4096u) &&
                 d::v24_moe_gate_up_lanes(128u, 2048u) == d::nvfp4_v16_lanes(128u, 2048u) &&
                 d::v24_moe_gate_up_lanes(1024u, 2048u) == d::nvfp4_v16_lanes(1024u, 2048u) &&
                 d::nvfp4_v18_lanes_ok(d::v24_moe_gate_up_lanes(256u, 2048u));
    setenv(nv::kMoeGuL32DisableEnv, "1", 1); // v0.12.0 rollback: I = 512 -> 64; the TP = 2 override is independent
    lanes = lanes && d::v24_moe_gate_up_lanes(256u, 2048u) == 32u &&
            d::v24_moe_gate_up_lanes(512u, 2048u) == 64u;
    unsetenv(nv::kMoeGuL32DisableEnv);
    setenv(kV24ExactTp2Env, "1", 1); // v0.24.0 rollback: the v0.23 64 lanes (not V2-eligible)
    lanes = lanes && d::v24_moe_gate_up_lanes(256u, 2048u) == 64u &&
            !d::nvfp4_v18_lanes_ok(d::v24_moe_gate_up_lanes(256u, 2048u)) &&
            d::v24_moe_gate_up_lanes(512u, 2048u) == 32u;
    unsetenv(kV24ExactTp2Env);
    check(lanes, "P24a routed gate_up lanes: D=2048 I=256 -> 32 (V2-eligible; 64 under %s=1, unaffected by %s=1), "
                 "I=512 -> 32 / 64 (GU_L32), every other shape == nvfp4_v16_lanes",
          kV24ExactTp2Env, nv::kMoeGuL32DisableEnv);

    bool fit = d::nvfp4_v22_mxf4_row_bytes(256u, 1u) == 148u && d::nvfp4_v22_mxf4_row_bytes(256u, 2u) == 292u &&
               d::nvfp4_v22_mxf4_row_bytes(256u, 3u) == 436u;
    for (uint32_t T = 1u; T <= 3u; ++T) {
        fit = fit && d::nvfp4_v22_mxf4_row_bytes(256u, T) <= 256u * 2u; // in-place h, I = 256
        for (const uint32_t R : {512u, 777u, 1024u}) { // 1K window: planar x in y_experts [P, D], top_k >= 1
            for (const uint32_t D : {576u, 1216u, 2048u}) {
                fit = fit && d::nvfp4_moe_v22_mxf4_scratch_bytes(R, D, T) + 15u <= uint64_t(R) * D * 2u;
            }
        }
        // 1K workspace: the BM = 32 tile bound sized by nvfp4_ws_layout covers the BM = 64 re-tiling.
        for (const uint32_t R : {512u, 777u, 1024u}) {
            for (const uint32_t E : {8u, 64u, 256u}) {
                fit = fit && d::nvfp4_ws_layout(R, 8u, E).max_tiles >=
                                 d::nvfp4_tile_bound(uint64_t(R) * 8u, E, nv::kNvfp4MoeTileM);
            }
        }
    }
    check(fit, "P24a byte fit: in-place h record 148 / 292 / 436 B <= 512 B per I = 256 row (T = 1 / 2 / 3); 1K planar "
               "x record + 15 B <= y_experts; 1K workspace tiles (BM = 32 bound) >= the BM = 64 tile bound");
}

void p24_probe() {
    uint32_t     ml = 0xFFFFFFFFu, mr = 0xFFFFFFFFu, ms = 0xFFFFFFFFu, mb = 0u, n = 0u;
    const Status st = nv::detail::nvfp4_mma_v24_probe_for_test(&ml, &mr, &ms, &mb, &n);
    check(st.ok() && n == 3u && ml == 0u,
          "P24b down_ares_bm64_v22<1 | 2, 256> + w4a8_down_ares_bm64<256> (%u inspected): max localSizeBytes = %u "
          "(STACK: 0, LOCAL: 0) (%s)",
          n, ml, st.message.c_str());
    check(st.ok() && mr > 0u && mr <= 128u, "P24b same kernels: max numRegs = %u (<= 128) (%s)", mr,
          st.message.c_str());
    check(st.ok() && ms <= 32768u, "P24b same kernels: max static SMEM = %u B (<= 32768) (%s)", ms,
          st.message.c_str());
    check(st.ok() && mb >= 2u, "P24b same kernels: min resident 256-thread blocks / SM = %u (>= 2) (%s)", mb,
          st.message.c_str());
}

void p24_direct() {
    if (!nv::detail::device_supports_hw_fp4_mma()) {
        std::printf("  [SKIP] P24c V22: mxf4nvf4 (sm_120+) unsupported\n");
    } else {
        p23_quant_case(41u, 256u);
        // gate_up at the TP = 2 shard: N = 256 (4 BN = 64 blocks, every B row in range), D = 2048 / 576.
        const std::vector<uint32_t> kEdge = {0u, 1u, 63u, 64u, 65u, 129u, 300u, 0u};
        p23_gate_up_case("P24c gate_up D=2048 I=256 edge counts", 2048u, 256u, 8u, kEdge, true);
        p23_gate_up_case("P24c gate_up D=576 I=256 hot expert", 576u, 256u, 2u, {0u, 700u, 3u, 0u, 66u}, false);
        // down K = 256: N = 2048 (16 N-blocks = 2 full groups), 1216 (8 + 2 tail), 136 (2), 72 (1, partial).
        p23_down_case("P24c down K=256 N=2048 edge counts", 2048u, 8u, {0u, 1u, 63u, 64u, 65u, 129u, 300u, 2u}, 256u);
        p23_down_case("P24c down K=256 N=1216 hot expert", 1216u, 3u, {500u, 1u, 0u, 66u}, 256u);
        p23_down_case("P24c down K=256 N=136", 136u, 2u, {64u, 65u, 1u, 127u}, 256u);
        p23_down_case("P24c down K=256 N=72", 72u, 1u, {129u, 0u, 3u}, 256u);
    }
    // W4A8 A-resident down at K = 256 (the STATOR_NO_V22_MXF4_MOE=1 TP = 2 path): every n_group BITWISE == baseline.
    P17Env g_fast(nv::kW4a8FastDisableEnv);
    static const P17Case kCases[] = {
        {false, 256u, 2048u, 8u, 2u, 0u}, {false, 256u, 1160u, 8u, 3u, 1u}, {false, 256u, 136u, 8u, 1u, 0u},
        {false, 256u, 8u, 8u, 2u, 2u},    {false, 256u, 520u, 12u, 4u, 1u}, {false, 192u, 392u, 8u, 2u, 0u},
    };
    for (size_t i = 0; i < std::size(kCases); ++i) {
        const P17Case& c    = kCases[i];
        const bool     slow = (i % 2u) == 1u;
        p17_flag(nv::kW4a8FastDisableEnv, slow);
        if (!p17_direct_case(c, fmt("P24c[%zu] W4A8 down K=%u N=%u E=%u top_k=%u routing=%u %s", i, c.K, c.N, c.E,
                                    c.topk, c.pattern, slow ? "fdiv" : "rcp"))) {
            break;
        }
    }
}

// One launch_nvfp4_moe_experts_mma call with explicit v0.22 / v0.24 flag states (all restored to unset after).
struct P24Flags {
    bool        v22_off = false; // STATOR_NO_V22_MXF4_MOE=1
    bool        tp2_off = false; // STATOR_NO_V24_MXF4_TP2=1
    bool        k1_off  = false; // STATOR_NO_V24_MXF4_1K=1
    bool        no_w8   = false; // STATOR_NO_V10_MOE_W4A8=1 (W4A16 reference: neither W4A8 nor V22)
    const char* terms   = nullptr;
};

struct P24Out {
    Status   st;
    Buf      h, y, ws;
    uint64_t v22 = 0u, v2 = 0u;
};

P24Out p24_experts(const QMoe& mm, uint32_t rows, const Buf& xb, const Buf& idb, const Buf& wtb, const P24Flags& f) {
    p17_flag(nv::kV22Mxf4MoeDisableEnv, f.v22_off);
    p17_flag(kV24Tp2Env, f.tp2_off);
    p17_flag(kV241KEnv, f.k1_off);
    p17_flag("STATOR_NO_V10_MOE_W4A8", f.no_w8);
    if (f.terms != nullptr) {
        setenv(nv::kV22Mxf4TermsEnv, f.terms, 1);
    } else {
        unsetenv(nv::kV22Mxf4TermsEnv);
    }
    const uint64_t P = uint64_t(rows) * mm.topk;
    P24Out         o;
    o.h  = make_buf(P * mm.I * 2u);
    o.y  = make_buf(P * mm.D * 2u);
    o.ws = make_buf(nv::nvfp4_group_ws_bytes(rows, mm.topk, mm.E));
    fill(o.h, 0xCCu);
    fill(o.y, 0xCCu);
    nv::detail::Nvfp4GroupLaunch gl{};
    gl.x          = xb.view().dev_ptr<const uint16_t>();
    gl.ids        = idb.view().dev_ptr<const int32_t>();
    gl.weights    = wtb.view().dev_ptr<const uint16_t>();
    gl.w.w_gate   = mm.ew.w_gate.dev_ptr<const uint8_t>();
    gl.w.sb_gate  = mm.ew.s_gate_block.dev_ptr<const uint8_t>();
    gl.w.st_gate  = mm.ew.s_gate_tensor.dev_ptr<const float>();
    gl.w.w_up     = mm.ew.w_up.dev_ptr<const uint8_t>();
    gl.w.sb_up    = mm.ew.s_up_block.dev_ptr<const uint8_t>();
    gl.w.st_up    = mm.ew.s_up_tensor.dev_ptr<const float>();
    gl.w.w_down   = mm.ew.w_down.dev_ptr<const uint8_t>();
    gl.w.sb_down  = mm.ew.s_down_block.dev_ptr<const uint8_t>();
    gl.w.st_down  = mm.ew.s_down_tensor.dev_ptr<const float>();
    gl.h          = o.h.view().dev_ptr<uint16_t>();
    gl.y          = o.y.view().dev_ptr<uint16_t>();
    gl.ws         = o.ws.view().dev_ptr<void>();
    gl.rows       = rows;
    gl.top_k      = mm.topk;
    gl.n_experts  = mm.E;
    gl.d_model    = mm.D;
    gl.d_ff       = mm.I;
    gl.preserve_h = false;
    const uint64_t c22 = nv::detail::nvfp4_moe_v22_mxf4_launches_for_test();
    const uint64_t c2  = nv::detail::nvfp4_moe_w4a8_v2_launches_for_test();
    o.st  = run_frame([&](CudaStream& s) { return nv::detail::launch_nvfp4_moe_experts_mma(s.raw_stream(), gl); });
    o.v22 = nv::detail::nvfp4_moe_v22_mxf4_launches_for_test() - c22;
    o.v2  = nv::detail::nvfp4_moe_w4a8_v2_launches_for_test() - c2;
    p17_flag(nv::kV22Mxf4MoeDisableEnv, false);
    p17_flag(kV24Tp2Env, false);
    p17_flag(kV241KEnv, false);
    p17_flag("STATOR_NO_V10_MOE_W4A8", false);
    unsetenv(nv::kV22Mxf4TermsEnv);
    return o;
}

// Uniform routing over E experts with ~1/16 invalid ids (-1 / E + 3), optionally half the pairs on expert 0.
std::vector<int32_t> p24_ids(uint32_t rows, uint32_t topk, uint32_t E, bool skew) {
    std::vector<int32_t> ids(size_t(rows) * topk);
    for (auto& v : ids) {
        const uint32_t u = g_rng.below(32u);
        if (u == 0u) {
            v = -1;
        } else if (u == 1u) {
            v = int32_t(E + 3u);
        } else {
            v = (skew && g_rng.below(2u) == 0u) ? 0 : int32_t(g_rng.below(E));
        }
    }
    return ids;
}

// y_experts of the valid pairs vs a reference run.
Err p24_y_err(const std::vector<int32_t>& ids, uint32_t E, uint32_t D, const Buf& got, const Buf& want) {
    std::vector<double> g, w;
    for (size_t pi = 0; pi < ids.size(); ++pi) {
        if (ids[pi] < 0 || uint32_t(ids[pi]) >= E) {
            continue;
        }
        for (uint32_t d = 0u; d < D; ++d) {
            g.push_back(double(bf2f(got.as<uint16_t>()[pi * D + d])));
            w.push_back(double(bf2f(want.as<uint16_t>()[pi * D + d])));
        }
    }
    return measure(g.size(), [&](size_t i) { return g[i]; }, [&](size_t i) { return w[i]; });
}

// (d1) d_ff = 256 at rows > 1024: V22 taken for T = 1 / 2 / 3; TP2 rollback == W4A8 (V22 off) BITWISE.
void p24_e2e_tp2() {
    constexpr uint32_t E = 8u, topk = 2u, D = 1216u, I = 256u, rows = 1040u;
    const QMoe         m    = make_qmoe(E, topk, D, I, 64u, Router::Normal);
    const auto         ids  = p24_ids(rows, topk, E, false);
    const uint32_t     P    = rows * topk;
    std::vector<uint16_t> wts(P);
    for (auto& v : wts) {
        v = f2bf(g_rng.unif(0.1f, 0.5f));
    }
    const Buf         xb  = upload(rand_bf16(size_t(rows) * D, -2.0f, 2.0f));
    const Buf         idb = upload(ids);
    const Buf         wtb = upload(wts);
    const uint64_t    yn = uint64_t(P) * D * 2u, hn = uint64_t(P) * I * 2u;
    const std::string nm = fmt("P24d TP=2 rows=%u top_k=%u E=%u D=%u I=%u", rows, topk, E, D, I);

    P24Flags fr;
    fr.no_w8         = true;
    const P24Out ref = p24_experts(m, rows, xb, idb, wtb, fr); // W4A16
    P24Flags     fo;
    fo.v22_off       = true;
    const P24Out off = p24_experts(m, rows, xb, idb, wtb, fo); // W4A8 V2 gate_up + w4a8_down_ares<256>
    P24Flags     ft;
    ft.tp2_off       = true;
    const P24Out tp0 = p24_experts(m, rows, xb, idb, wtb, ft); // v0.23: V22 declined -> W4A8 V2 + raw ring down
    P24Flags     fb;
    fb.v22_off       = true;
    fb.tp2_off       = true;
    const P24Out both = p24_experts(m, rows, xb, idb, wtb, fb);
    check(ref.st.ok() && ref.v22 == 0u && off.st.ok() && off.v22 == 0u && off.v2 == 1u && tp0.st.ok() &&
              tp0.v22 == 0u && tp0.v2 == 1u && both.st.ok() && both.v22 == 0u && guards_ok(off.y) && guards_ok(tp0.y) &&
              p17_invalid_rows_zero(ids, E, off.y, D) && same(tp0.h, off.h, hn) && same(tp0.y, off.y, yn) &&
              same(both.h, off.h, hn) && same(both.y, off.y, yn),
          "%s: %s=1 -> V22 declined (v22 +%u, v2 +%u), h + y_experts BITWISE == %s=1 (w4a8_down_ares<256>) == both "
          "(raw ring) (%s / %s / %s)",
          nm.c_str(), kV24Tp2Env, unsigned(tp0.v22), unsigned(tp0.v2), nv::kV22Mxf4MoeDisableEnv,
          ref.st.message.c_str(), off.st.message.c_str(), tp0.st.message.c_str());
    const Err e_w8 = p24_y_err(ids, E, D, off.y, ref.y);

    static const char*  kTerms[3] = {"1", "2", "3"};
    static const double kRel[3]   = {0.25, 3e-2, 1e-2};
    double              rel[3]    = {0.0, 0.0, 0.0};
    for (uint32_t t = 0u; t < 3u; ++t) {
        P24Flags f;
        f.terms        = kTerms[t];
        const P24Out o = p24_experts(m, rows, xb, idb, wtb, f);
        check(o.st.ok() && o.v22 == 1u && o.v2 == 0u && guards_ok(o.h) && guards_ok(o.y) && guards_ok(o.ws) &&
                  p17_invalid_rows_zero(ids, E, o.y, D) && p17_valid_rows_written(ids, E, o.y, D),
              "%s T=%s: V22 taken (v22 +%u, v2 +%u; down %s), invalid-id y rows 0x0000, valid rows written, canaries "
              "intact (%s)",
              nm.c_str(), kTerms[t], unsigned(o.v22), unsigned(o.v2),
              t < 2u ? "down_ares_bm64_v22<T, 256>" : "ring_bm64_v22<down, 3>", o.st.message.c_str());
        const Err er = p24_y_err(ids, E, D, o.y, ref.y);
        rel[t]       = er.rel_l2;
        tol(fmt("%s T=%s y_experts vs W4A16 MMA", nm.c_str(), kTerms[t]), er, 1e30, kRel[t]);
    }
    check(rel[2] <= rel[1] && rel[1] <= rel[0] && rel[1] <= e_w8.rel_l2,
          "%s y vs W4A16: T3 %.3e <= T2 %.3e <= T1 %.3e, and T2 <= W4A8 %.3e", nm.c_str(), rel[2], rel[1], rel[0],
          e_w8.rel_l2);
    {
        const QMoe   m3 = make_qmoe(E, topk, D, 192u, 64u, Router::Normal); // d_ff not in {256, 512}: declined
        const P24Out o  = p24_experts(m3, rows, xb, idb, wtb, P24Flags{});
        check(o.st.ok() && o.v22 == 0u && o.v2 == 1u, "%s: I = 192 V22 declined (v22 +%u, v2 +%u) (%s)", nm.c_str(),
              unsigned(o.v22), unsigned(o.v2), o.st.message.c_str());
    }
}

// (d2) 1K window: rows in [512, 1024] take V22 on BM = 64 tiles; the 1K rollback / outside rows are BITWISE v0.23.
void p24_e2e_1k() {
    struct C {
        uint32_t rows, E, topk, D, I;
        bool     skew;
    };
    static const C kC[] = {
        {512u, 32u, 8u, 576u, 256u, false}, {777u, 16u, 4u, 576u, 256u, true}, {1024u, 64u, 8u, 576u, 256u, false},
        {512u, 16u, 8u, 576u, 512u, false}, {1024u, 8u, 2u, 1216u, 512u, true},
    };
    for (const C& c : kC) {
        const QMoe     m   = make_qmoe(c.E, c.topk, c.D, c.I, 64u, Router::Normal);
        const auto     ids = p24_ids(c.rows, c.topk, c.E, c.skew);
        const uint32_t P   = c.rows * c.topk;
        std::vector<uint16_t> wts(P);
        for (auto& v : wts) {
            v = f2bf(g_rng.unif(0.1f, 0.5f));
        }
        const Buf         xb  = upload(rand_bf16(size_t(c.rows) * c.D, -2.0f, 2.0f));
        const Buf         idb = upload(ids);
        const Buf         wtb = upload(wts);
        const uint64_t    yn = uint64_t(P) * c.D * 2u, hn = uint64_t(P) * c.I * 2u;
        const std::string nm = fmt("P24d 1K rows=%u E=%u top_k=%u D=%u I=%u%s", c.rows, c.E, c.topk, c.D, c.I,
                                   c.skew ? " skewed" : "");
        P24Flags          fr;
        fr.no_w8          = true;
        const P24Out ref  = p24_experts(m, c.rows, xb, idb, wtb, fr);
        const P24Out v24  = p24_experts(m, c.rows, xb, idb, wtb, P24Flags{});
        P24Flags     fo;
        fo.v22_off        = true;
        const P24Out off  = p24_experts(m, c.rows, xb, idb, wtb, fo); // v0.23 BM = 32 W4A8
        P24Flags     fk;
        fk.k1_off         = true;
        const P24Out k1   = p24_experts(m, c.rows, xb, idb, wtb, fk);
        check(v24.st.ok() && v24.v22 == 1u && v24.v2 == 0u && guards_ok(v24.h) && guards_ok(v24.y) &&
                  guards_ok(v24.ws) && p17_invalid_rows_zero(ids, c.E, v24.y, c.D) &&
                  p17_valid_rows_written(ids, c.E, v24.y, c.D),
              "%s: V22 taken on BM = 64 tiles (v22 +%u, v2 +%u), invalid-id y rows 0x0000 (staging cleaned), valid "
              "rows written, canaries intact (%s)",
              nm.c_str(), unsigned(v24.v22), unsigned(v24.v2), v24.st.message.c_str());
        check(ref.st.ok() && off.st.ok() && k1.st.ok() && off.v22 == 0u && k1.v22 == 0u && off.v2 == 0u &&
                  k1.v2 == 0u && same(k1.h, off.h, hn) && same(k1.y, off.y, yn) && guards_ok(k1.y) &&
                  p17_invalid_rows_zero(ids, c.E, k1.y, c.D),
              "%s: %s=1 -> V22 declined (v22 +%u), h + y_experts BITWISE == %s=1 (v0.23 BM = 32 W4A8) (%s / %s)",
              nm.c_str(), kV241KEnv, unsigned(k1.v22), nv::kV22Mxf4MoeDisableEnv, k1.st.message.c_str(),
              off.st.message.c_str());
        const Err e22 = p24_y_err(ids, c.E, c.D, v24.y, ref.y);
        const Err e8  = p24_y_err(ids, c.E, c.D, off.y, ref.y);
        tol(nm + " V22 (T=2) y_experts vs W4A16 MMA", e22, 1e30, 3e-2);
        tol(nm + " W4A8 BM=32 y_experts vs W4A16 MMA (info)", e8, 1e30, -1.0);
        if (c.I == 256u) {
            P24Flags ft;
            ft.tp2_off       = true;
            const P24Out tp0 = p24_experts(m, c.rows, xb, idb, wtb, ft);
            check(tp0.st.ok() && tp0.v22 == 0u && same(tp0.h, off.h, hn) && same(tp0.y, off.y, yn),
                  "%s: %s=1 -> V22 declined (v22 +%u), BITWISE == v0.23 BM = 32 W4A8 (%s)", nm.c_str(), kV24Tp2Env,
                  unsigned(tp0.v22), tp0.st.message.c_str());
        }
    }
    // Outside the window: rows 511 / 33 (BM = 32) and 1536 (BM = 64) are BITWISE unaffected by the 1K flag.
    struct O {
        uint32_t rows;
        bool     v22_expected;
    };
    static const O kO[] = {{511u, false}, {33u, false}, {1536u, true}};
    for (const O& c : kO) {
        constexpr uint32_t E = 16u, topk = 4u, D = 576u, I = 256u;
        const QMoe         m   = make_qmoe(E, topk, D, I, 64u, Router::Normal);
        const auto         ids = p24_ids(c.rows, topk, E, false);
        const uint32_t     P   = c.rows * topk;
        std::vector<uint16_t> wts(P);
        for (auto& v : wts) {
            v = f2bf(g_rng.unif(0.1f, 0.5f));
        }
        const Buf    xb  = upload(rand_bf16(size_t(c.rows) * D, -2.0f, 2.0f));
        const Buf    idb = upload(ids);
        const Buf    wtb = upload(wts);
        const P24Out a   = p24_experts(m, c.rows, xb, idb, wtb, P24Flags{});
        P24Flags     fk;
        fk.k1_off        = true;
        const P24Out b   = p24_experts(m, c.rows, xb, idb, wtb, fk);
        check(a.st.ok() && b.st.ok() && a.v22 == (c.v22_expected ? 1u : 0u) && b.v22 == a.v22 &&
                  same(a.h, b.h, uint64_t(P) * I * 2u) && same(a.y, b.y, uint64_t(P) * D * 2u),
              "P24d rows=%u (outside [512, 1024]) I=%u: V22 %s (v22 +%u / +%u), h + y_experts BITWISE == %s=1 (%s / %s)",
              c.rows, I, c.v22_expected ? "taken" : "not taken", unsigned(a.v22), unsigned(b.v22), kV241KEnv,
              a.st.message.c_str(), b.st.message.c_str());
    }
}

// (d3) Full nvfp4_moe_mma layers at the TP = 2 shard (preserve_h = false, y_discard = false): V22 taken, out vs the
// exact path, fused HcWrite BITWISE == qw4_hc_write of the layer's own out (hc_fuse on), hc_x untouched (off).
void p24_layer() {
    struct C {
        uint32_t    rows;
        const char* terms;
        bool        hc;
    };
    static const C kC[] = {{512u, "2", false}, {777u, "1", true}, {1024u, "2", true}, {1536u, "1", false},
                           {1536u, "2", true}};
    constexpr uint32_t E = 16u, topk = 8u, D = 576u, I = 256u;
    const QMoe         m = make_qmoe(E, topk, D, I, 64u, Router::Normal);
    for (const C& c : kC) {
        Act            a  = make_act(c.rows, D);
        Scr            S1 = make_scr(m, c.rows), S2 = make_scr(m, c.rows);
        Buf            o1 = make_buf(uint64_t(c.rows) * D * 2u), o2 = make_buf(uint64_t(c.rows) * D * 2u);
        Buf            h1 = upload(a.hc0), h2 = upload(a.hc0);
        Buf            ws = make_buf(nv::nvfp4_group_ws_bytes(c.rows, topk, E));
        Status         e1;
        setenv(nv::kV22Mxf4TermsEnv, c.terms, 1);
        setenv("STATOR_NO_V15_ROUTER_TC", "1", 1); // exact router GEMV => routing BITWISE == the exact path (P7)
        const uint64_t c22  = nv::detail::nvfp4_moe_v22_mxf4_launches_for_test();
        const bool     took = run_mma(layer_args(m, S1, a.xb.view(), o1.view(), h1.view(), a.injb.view(), c.rows, c.hc,
                                                 false),
                                      ws, &e1);
        const uint64_t taken = nv::detail::nvfp4_moe_v22_mxf4_launches_for_test() - c22;
        unsetenv(nv::kV22Mxf4TermsEnv);
        unsetenv("STATOR_NO_V15_ROUTER_TC");
        const Status e2 =
            run_exact(layer_args(m, S2, a.xb.view(), o2.view(), h2.view(), a.injb.view(), c.rows, c.hc, false), true);
        const bool hcw = c.hc ? hc_write_matches(a.hc0, o1, a.injb, h1, c.rows, D)
                              : same_host(h1.as<uint16_t>(), a.hc0.data(), a.hc0.size() * 2u);
        check(took && e1.ok() && e2.ok() && taken == 1u && hcw && guards_ok(o1) && guards_ok(h1) && guards_ok(ws) &&
                  scr_guards_ok(S1) && same(S1.ids, S2.ids, uint64_t(c.rows) * topk * 4u),
              "P24d nvfp4_moe_mma rows=%u D=%u I=%u T=%s hc_fuse=%d: taken, V22 +%u, routing BITWISE == exact, %s, "
              "canaries intact (%s / %s)",
              c.rows, D, I, c.terms, int(c.hc), unsigned(taken),
              c.hc ? "fused HcWrite BITWISE == qw4_hc_write(out)" : "hc_x untouched", e1.message.c_str(),
              e2.message.c_str());
        if (took && e1.ok() && e2.ok()) {
            const uint16_t* g  = o1.as<uint16_t>();
            const uint16_t* r  = o2.as<uint16_t>();
            const bool      t1 = std::strcmp(c.terms, "1") == 0; // T = 1: the coarse (P23 T1-bound) tolerance
            double          mx = 0.0;
            for (size_t i = 0; i < size_t(c.rows) * D; ++i) {
                mx = std::max(mx, std::fabs(double(bf2f(r[i]))));
            }
            tol(fmt("P24d nvfp4_moe_mma rows=%u I=%u T=%s out vs nvfp4_moe_exact_chunked", c.rows, I, c.terms),
                measure(size_t(c.rows) * D, [&](size_t i) { return double(bf2f(g[i])); },
                        [&](size_t i) { return double(bf2f(r[i])); }),
                (t1 ? 0.6 : 0.25) * mx + 1e-3, t1 ? 0.25 : 3e-2);
        }
    }
}

// (e) MOE_EXACT_V2 at the TP = 2 shard (D = 2048, I = 256), R = 1..8.
void p24_exact() {
    const uint32_t kRows = QW4_MAX_ROWS;
    uint32_t       n_elig = 0u;
    unsetenv(kV24ExactTp2Env);
    n_elig += p18_moe_case("P24e TP=2", 16u, 8u, 2048u, 256u, Router::Normal, false, kRows) ? 1u : 0u;
    n_elig += p18_moe_case("P24e TP=2 (n_act = R)", 16u, 8u, 2048u, 256u, Router::Zero, false, kRows) ? 1u : 0u;
    n_elig += p18_moe_case("P24e TP=2 (tied)", 16u, 8u, 2048u, 256u, Router::Tied, false, kRows) ? 1u : 0u;
    n_elig += p18_moe_case("P24e TP=2 [GU_L32 off]", 16u, 8u, 2048u, 256u, Router::Normal, true, kRows) ? 1u : 0u;
    setenv(kV24ExactTp2Env, "1", 1);
    n_elig += p18_moe_case("P24e TP=2 [STATOR_NO_V24_MOE_EXACT_TP2=1]", 16u, 8u, 2048u, 256u, Router::Normal, false,
                           kRows)
                  ? 1u
                  : 0u;
    unsetenv(kV24ExactTp2Env);
    check(n_elig == 5u, "P24e %u of 5 D=2048 I=256 cases have a V2-eligible projection", n_elig);

    // TP2 lanes on vs off: same routing, h / y_experts / out within BF16 tolerance, and not bit-identical.
    const QMoe m   = make_qmoe(16u, 8u, 2048u, 256u, 64u, Router::Normal);
    Act        act = make_act(kRows, 2048u);
    for (uint32_t R : {1u, 3u, 8u}) {
        Scr            S[2] = {make_scr(m, R), make_scr(m, R)};
        Buf            o[2] = {make_buf(uint64_t(R) * 2048u * 2u), make_buf(uint64_t(R) * 2048u * 2u)};
        Buf            h[2] = {upload(act.hc0), upload(act.hc0)};
        Status         st[2];
        const uint64_t P = uint64_t(R) * 8u;
        for (uint32_t v = 0u; v < 2u; ++v) {
            p17_flag(kV24ExactTp2Env, v == 1u);
            st[v] = run_exact(layer_args(m, S[v], act.xb.at(0u, uint64_t(R) * 2048u * 2u), o[v].view(), h[v].view(),
                                         act.injb.view(), R, true, false),
                              false);
        }
        unsetenv(kV24ExactTp2Env);
        const bool ok = st[0].ok() && st[1].ok() && same(S[0].ids, S[1].ids, P * 4u) &&
                        same(S[0].weights, S[1].weights, P * 2u) && guards_ok(o[0]) && guards_ok(o[1]);
        check(ok, "P24e R=%u TP2 lanes on / off: both OK, routing BITWISE (%s / %s)", R, st[0].message.c_str(),
              st[1].message.c_str());
        if (!ok) {
            continue;
        }
        const uint16_t* h0 = S[0].h.as<uint16_t>();
        const uint16_t* h1 = S[1].h.as<uint16_t>();
        const uint16_t* a0 = o[0].as<uint16_t>();
        const uint16_t* a1 = o[1].as<uint16_t>();
        tol(fmt("P24e R=%u h (L=32 vs L=64)", R),
            measure(size_t(P) * 256u, [&](size_t i) { return double(bf2f(h0[i])); },
                    [&](size_t i) { return double(bf2f(h1[i])); }),
            1e30, 1e-2);
        tol(fmt("P24e R=%u out (L=32 vs L=64)", R),
            measure(size_t(R) * 2048u, [&](size_t i) { return double(bf2f(a0[i])); },
                    [&](size_t i) { return double(bf2f(a1[i])); }),
            1e30, 1e-2);
        if (R == 8u) {
            check(!same(S[0].h, S[1].h, P * 256u * 2u),
                  "P24e R=8: h differs between the 32- and 64-lane trees (the flag is live, not a no-op)");
        }
    }
}

void prop_v24_tp2_1k(uint32_t trials) {
    section("P24 v0.24.0 TP=2 d_ff=256 MXF4 / W4A8 A-resident down, 1K V22 window, MOE_EXACT_V2 d_ff=256");
    begin_property(24);
    (void)trials;
    P17Env g0(kV24Tp2Env), g1(kV241KEnv), g2(kV24ExactTp2Env), g3(nv::kV22Mxf4MoeDisableEnv),
        g4(nv::kV22Mxf4TermsEnv), g5(kP21Env), g6("STATOR_NO_V10_MOE_W4A8"), g7(nv::kHwFp4MmaEnableEnv),
        g8(nv::kMoeDownAresDisableEnv), g9(nv::kMoeRawRingDisableEnv), g10(nv::kMoeGuL32DisableEnv),
        g11(nv::kMoeExactV2DisableEnv), g12(nv::kR56V18ExactDisableEnv), g13(nv::kR78V18ExactDisableEnv),
        g14("STATOR_NO_V15_ROUTER_TC");
    for (const char* e : {kV24Tp2Env, kV241KEnv, kV24ExactTp2Env, nv::kV22Mxf4MoeDisableEnv, nv::kV22Mxf4TermsEnv,
                          kP21Env, "STATOR_NO_V10_MOE_W4A8", nv::kHwFp4MmaEnableEnv, nv::kMoeDownAresDisableEnv,
                          nv::kMoeRawRingDisableEnv, nv::kMoeGuL32DisableEnv, nv::kMoeExactV2DisableEnv,
                          nv::kR56V18ExactDisableEnv, nv::kR78V18ExactDisableEnv, "STATOR_NO_V15_ROUTER_TC"}) {
        unsetenv(e);
    }
    p24_exact(); // decode / verify (sm_80+ vec16): runs on every GPU
    if (!nv::detail::device_supports_fp8_mma()) {
        std::printf("  [SKIP] P24b-d: FP8 MMA (sm_89+) unsupported\n");
        return;
    }
    p24_probe();
    p24_direct();
    if (!nv::detail::device_supports_hw_fp4_mma()) {
        std::printf("  [SKIP] P24d: mxf4nvf4 (sm_120+) unsupported\n");
        return;
    }
    p24_e2e_tp2();
    p24_e2e_1k();
    p24_layer();
}

} // namespace

int main(int argc, char** argv) {
    uint64_t seed   = kDefaultSeed;
    uint64_t trials = kDefaultTrials;
    if (const char* env = std::getenv("STATOR_PROP_SEED"); env != nullptr && *env != '\0' && !parse_u64(env, &seed)) {
        std::fprintf(stderr, "STATOR_PROP_SEED: not an unsigned integer: '%s'\n", env);
        return 2;
    }
    if (const char* env = std::getenv("STATOR_PROP_TRIALS"); env != nullptr && *env != '\0' && !parse_u64(env, &trials)) {
        std::fprintf(stderr, "STATOR_PROP_TRIALS: not an unsigned integer: '%s'\n", env);
        return 2;
    }
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        bool              ok = true;
        if (a == "--seed" && i + 1 < argc) {
            ok = parse_u64(argv[++i], &seed);
        } else if (a.rfind("--seed=", 0) == 0) {
            ok = parse_u64(a.c_str() + 7, &seed);
        } else if (a == "--trials" && i + 1 < argc) {
            ok = parse_u64(argv[++i], &trials);
        } else if (a.rfind("--trials=", 0) == 0) {
            ok = parse_u64(a.c_str() + 9, &trials);
        } else if (a != "--gpu") {
            ok = false;
        }
        if (!ok) {
            std::fprintf(stderr,
                         "usage: %s [--seed <u64>] [--trials <u32>]   (or STATOR_PROP_SEED / STATOR_PROP_TRIALS)\n",
                         argv[0]);
            return 2;
        }
    }
    g_seed   = seed;
    g_trials = uint32_t(std::min<uint64_t>(std::max<uint64_t>(trials, 1u), 100000u));
    std::printf("=== stator Qwen4 NVFP4_G16 kernel property suite (tests/property/prop_nvfp4_kernels) ===\n");
    std::printf("seed = 0x%016" PRIx64 ", trials = %u  (reproduce: --seed 0x%016" PRIx64 " --trials %u)\n", g_seed,
                g_trials, g_seed, g_trials);

    // CI may export the rollback flags: clear them for the run and restore them at exit.
    const char*       prev    = std::getenv(nv::kMmaDisableEnv);
    const bool        had_env = prev != nullptr;
    const std::string saved   = had_env ? std::string(prev) : std::string();
    unsetenv(nv::kMmaDisableEnv);
    const char*       prev_gg    = std::getenv(nv::kGroupedGemvDisableEnv);
    const bool        had_env_gg = prev_gg != nullptr;
    const std::string saved_gg   = had_env_gg ? std::string(prev_gg) : std::string();
    unsetenv(nv::kGroupedGemvDisableEnv);
    const char*       prev_hf_en    = std::getenv(nv::kHwFp4MmaEnableEnv);
    const bool        had_env_hf_en = prev_hf_en != nullptr;
    const std::string saved_hf_en   = had_env_hf_en ? std::string(prev_hf_en) : std::string();
    unsetenv(nv::kHwFp4MmaEnableEnv);
    const char*       prev_hf    = std::getenv(nv::kHwFp4MmaDisableEnv);
    const bool        had_env_hf = prev_hf != nullptr;
    const std::string saved_hf   = had_env_hf ? std::string(prev_hf) : std::string();
    unsetenv(nv::kHwFp4MmaDisableEnv);
    // v0.8.0 rollback flags read by P11 / P12 (dense W4A8 + the fp8row GEMM it feeds) and the v0.9.0 vec16 rollback
    // flag (P13 toggles it itself): cleared for the run, restored.
    // v0.11.0 flags (P14 toggles them itself) and v0.12.0 flags (P15) likewise.
    const char* const                         kV08Envs[] = {nv::kDenseW4A8DisableEnv,   f8::kTcDisableEnv,
                                                            f8::kOuterVecDisableEnv,    nv::kVec16DisableEnv,
                                                            nv::kB16GemvDisableEnv,     nv::kGroupedV16DisableEnv,
                                                            nv::kR1MoeTuningDisableEnv, nv::kW4a8FastDisableEnv,
                                                            nv::kB16SingleReadDisableEnv, nv::kMoeGuL32DisableEnv,
                                                            nv::kBf16GemvFastDisableEnv,
                                                            nv::kNvfp4GemvV2DisableEnv, nv::kMoeExactV2DisableEnv,
                                                            kFp8EpilogueV2DisableEnv,   kMoeCombineFastDisableEnv,
                                                            nv::kV22Mxf4MoeDisableEnv,  nv::kV22Mxf4TermsEnv,
                                                            kV24Tp2Env,                 kV241KEnv,
                                                            kV24ExactTp2Env};
    std::vector<std::pair<bool, std::string>> v08_saved;
    for (const char* name : kV08Envs) {
        const char* pv = std::getenv(name);
        v08_saved.emplace_back(pv != nullptr, pv != nullptr ? std::string(pv) : std::string());
        unsetenv(name);
    }

    prop_quant_cpu(8u * g_trials);
    prop_v22_cpu(); // P23a: env flags + byte-fit proofs (no GPU needed)
    prop_v24_cpu(); // P24a: v0.24.0 env flags + TP = 2 gate_up lanes + byte-fit proofs (no GPU needed)

    int               n_dev = 0;
    const cudaError_t pe    = cudaGetDeviceCount(&n_dev);
    int               code  = 0;
    if (pe != cudaSuccess || n_dev == 0) {
        std::printf("\nSKIP: no CUDA device (%s) -- GPU properties not run\n", cudaGetErrorString(pe));
        (void)cudaGetLastError();
        code = g_failures != 0 ? 1 : 77;
    } else {
        Gpu gpu;
        g_gpu     = &gpu;
        Status st = CudaDevice::create(&gpu.dev, 0);
        if (!st.ok() || gpu.dev == nullptr) {
            std::printf("\nSKIP: CudaDevice::create failed (%s)\n", st.message.c_str());
            (void)cudaGetLastError();
            code = g_failures != 0 ? 1 : 77;
        } else {
            st = CudaStream::create(*gpu.dev, &gpu.stream);
            if (st.ok()) {
                st = gpu.k.init(*gpu.dev);
            }
            if (!st.ok()) {
                check(false, "GPU setup: %s", st.message.c_str());
                code = 1;
            } else {
                prop_rows_exact(2u * g_trials);
                prop_fp64_oracle(g_trials);
                prop_gemv_vec_k(std::max<uint32_t>(g_trials, 6u));
                prop_sm121_dequant_exhaustive();
                prop_mma(2u * g_trials);
                prop_adaptive_bm(g_trials);
                prop_grouped_gemv_and_bm32(g_trials);
                prop_mxf4nvf4_mma_probe(g_trials);
                prop_hw_fp4_mma_parity_and_bench(g_trials);
                prop_dense_w4a8(g_trials);
                prop_gemv16_and_shared_moe(g_trials);
                prop_vec16(g_trials);
                prop_v11(g_trials);
                prop_v12(g_trials);
                // P16 v0.15 MoE TC router (STATOR_NO_V15_ROUTER_TC unset vs =1) for R > 32
                {
                    section("P16 v0.15 MoE TC router vs exact SIMT router (R > 32, <= 1e-2 BF16 tol)");
                    const uint32_t kTcR[] = {33u, 64u, 128u, 256u};
                    const uint32_t kTcE[] = {64u, 128u, 256u};
                    for (uint32_t ci = 0u; ci < 3u; ++ci) {
                        const uint32_t R = kTcR[ci % 4u], E = kTcE[ci % 3u], topk = 8u, D = 128u, I = 128u;
                        const QMoe     m = make_qmoe(E, topk, D, I, 64u, Router::Normal);
                        Act            act = make_act(R, D);
                        Scr            S_tc = make_scr(m, R), S_ref = make_scr(m, R);
                        Buf            o_tc = make_buf(uint64_t(R) * D * 2u), o_ref = make_buf(uint64_t(R) * D * 2u);
                        Buf            h_tc = upload(act.hc0), h_ref = upload(act.hc0);
                        Buf            ws = make_buf(nv::nvfp4_group_ws_bytes(R, topk, E));
                        Status         e1, e2;
                        unsetenv("STATOR_NO_V15_ROUTER_TC");
                        const bool tk1 = run_mma(layer_args(m, S_tc, act.xb.view(), o_tc.view(), h_tc.view(),
                                                            act.injb.view(), R, false, false),
                                                 ws, &e1);
                        setenv("STATOR_NO_V15_ROUTER_TC", "1", 1);
                        const bool tk2 = run_mma(layer_args(m, S_ref, act.xb.view(), o_ref.view(), h_ref.view(),
                                                            act.injb.view(), R, false, false),
                                                 ws, &e2);
                        unsetenv("STATOR_NO_V15_ROUTER_TC");
                        check(tk1 && tk2 && e1.ok() && e2.ok() && guards_ok(o_tc) && guards_ok(ws),
                              "P16 router TC rows=%u E=%u: both taken (%s / %s)", R, E, e1.message.c_str(),
                              e2.message.c_str());
                        if (tk1 && tk2 && e1.ok() && e2.ok()) {
                            const uint16_t* lt = S_tc.logits.as<uint16_t>();
                            const uint16_t* lr = S_ref.logits.as<uint16_t>();
                            tol(fmt("P16 logits rows=%u E=%u", R, E),
                                measure(size_t(R) * E, [&](size_t i) { return double(bf2f(lt[i])); },
                                        [&](size_t i) { return double(bf2f(lr[i])); }),
                                1e-2, 4e-3);
                        }
                    }
                }
                // Mixed QuantKind shared-expert gate/up regression (a.sh_gate_quant != a.sh_up_quant)
                {
                    section("P16b mixed sh_gate!=sh_up QuantKind regression check");
                    moe_shared_case("P16b mixed sh_gate!=sh_up (FP8,NVFP4)", 64u, QuantKind::FP8_PerRow,
                                    QuantKind::NVFP4_G16, QuantKind::None, false);
                    moe_shared_case("P16b mixed sh_gate!=sh_up (NVFP4,FP8)", 64u, QuantKind::NVFP4_G16,
                                    QuantKind::FP8_PerRow, QuantKind::None, false);
                }
                {
                    section("P16c v0.16 startup dense FP8 cache (0-bit == W4A8) + gdn_ba BF16 TC (rel<=1e-3)");
                    for (uint32_t ci = 0u; ci < std::max(1u, g_trials / 2u); ++ci) {
                        const uint32_t R = 64u, E = 16u, topk = 4u, D = 128u, I = 128u, Is = 64u;
                        const QMoe     m   = make_qmoe(E, topk, D, I, Is, Router::Normal);
                        const ShQ      sgq = make_shq(QuantKind::NVFP4_G16, Is, D, 2.0f / std::sqrt(float(D)));
                        const ShQ      suq = make_shq(QuantKind::NVFP4_G16, Is, D, 2.0f / std::sqrt(float(D)));
                        const ShQ      sdq = make_shq(QuantKind::NVFP4_G16, D, Is, 2.0f / std::sqrt(float(Is)));
                        Act            act = make_act(R, D);
                        Scr            S_c = make_scr(m, R), S_r = make_scr(m, R);
                        Buf            o_c = make_buf(uint64_t(R) * D * 2u), o_r = make_buf(uint64_t(R) * D * 2u);
                        Buf            h_c = upload(act.hc0), h_r = upload(act.hc0);
                        Buf            ws = make_buf(nv::nvfp4_group_ws_bytes(R, topk, E));
                        const uint32_t mx = std::max(D, Is);
                        Buf            xq = make_buf(uint64_t(R) * mx + 64u), xsc = make_buf(uint64_t(R) * 4u + 64u);
                        Buf            raw = make_buf(uint64_t(R) * mx * 4u), w8 = make_buf(uint64_t(Is) * D);
                        Buf            wrs = make_buf(uint64_t(mx) * 4u);
                        Buf            wg  = make_buf(uint64_t(Is) * D), wu = make_buf(uint64_t(Is) * D);
                        Buf            wd  = make_buf(uint64_t(D) * Is);
                        Buf            sg  = make_buf(uint64_t(Is) * 4u), su = make_buf(uint64_t(Is) * 4u);
                        Buf            sd  = make_buf(uint64_t(D) * 4u);
                        const Status   ds  = run_frame([&](CudaStream& s) {
                            Status st = nv::detail::launch_nvfp4_dequant_to_fp8_row(
                                s.raw_stream(), sgq.w.dev_ptr<const uint8_t>(),
                                sgq.aux1.dev_ptr<const uint8_t>(), sgq.aux2.dev_ptr<const float>(), 1.0f, Is, D,
                                wg.cb.view(kGuard, uint64_t(Is) * D).dev_ptr<uint8_t>(),
                                sg.cb.view(kGuard, uint64_t(Is) * 4u).dev_ptr<float>());
                            if (!st.ok()) return st;
                            st = nv::detail::launch_nvfp4_dequant_to_fp8_row(
                                s.raw_stream(), suq.w.dev_ptr<const uint8_t>(),
                                suq.aux1.dev_ptr<const uint8_t>(), suq.aux2.dev_ptr<const float>(), 1.0f, Is, D,
                                wu.cb.view(kGuard, uint64_t(Is) * D).dev_ptr<uint8_t>(),
                                su.cb.view(kGuard, uint64_t(Is) * 4u).dev_ptr<float>());
                            if (!st.ok()) return st;
                            return nv::detail::launch_nvfp4_dequant_to_fp8_row(
                                s.raw_stream(), sdq.w.dev_ptr<const uint8_t>(),
                                sdq.aux1.dev_ptr<const uint8_t>(), sdq.aux2.dev_ptr<const float>(), 1.0f, D, Is,
                                wd.cb.view(kGuard, uint64_t(D) * Is).dev_ptr<uint8_t>(),
                                sd.cb.view(kGuard, uint64_t(D) * 4u).dev_ptr<float>());
                        });
                        auto bind_sh = [&](nv::Nvfp4MoeLayerArgs& a) {
                            a.w_sh_gate         = sgq.w;
                            a.w_sh_up           = suq.w;
                            a.w_sh_down         = sdq.w;
                            a.sh_gate_quant     = QuantKind::NVFP4_G16;
                            a.sh_up_quant       = QuantKind::NVFP4_G16;
                            a.sh_down_quant     = QuantKind::NVFP4_G16;
                            a.sh_gate_aux1      = sgq.aux1;
                            a.sh_gate_aux2      = sgq.aux2;
                            a.sh_up_aux1        = suq.aux1;
                            a.sh_up_aux2        = suq.aux2;
                            a.sh_down_aux1      = sdq.aux1;
                            a.sh_down_aux2      = sdq.aux2;
                            a.sh_x_fp8          = xq.view();
                            a.sh_x_scale        = xsc.view();
                            a.sh_raw_f32        = raw.view();
                            a.sh_w_fp8          = w8.view();
                            a.sh_w_row_scale    = wrs.view();
                        };
                        auto arg_c = layer_args(m, S_c, act.xb.view(), o_c.view(), h_c.view(), act.injb.view(), R,
                                                false, false);
                        bind_sh(arg_c);
                        arg_c.sh_gate_fp8_w     = wg.view();
                        arg_c.sh_gate_fp8_scale = sg.view();
                        arg_c.sh_up_fp8_w       = wu.view();
                        arg_c.sh_up_fp8_scale   = su.view();
                        arg_c.sh_down_fp8_w     = wd.view();
                        arg_c.sh_down_fp8_scale = sd.view();
                        auto arg_r = layer_args(m, S_r, act.xb.view(), o_r.view(), h_r.view(), act.injb.view(), R,
                                                false, false);
                        bind_sh(arg_r);
                        Status e1, e2;
                        unsetenv(nv::kDenseFp8CacheDisableEnv);
                        const bool tk1 = run_mma(arg_c, ws, &e1);
                        setenv(nv::kDenseFp8CacheDisableEnv, "1", 1);
                        const bool tk2 = run_mma(arg_r, ws, &e2);
                        unsetenv(nv::kDenseFp8CacheDisableEnv);
                        check(ds.ok() && tk1 && tk2 && e1.ok() && e2.ok() && guards_ok(o_c) && guards_ok(wg) &&
                                  guards_ok(wd),
                              "P16c cached FP8 sh (%s / %s)", e1.message.c_str(), e2.message.c_str());
                        if (ds.ok() && tk1 && tk2 && e1.ok() && e2.ok()) {
                            size_t diff = 0;
                            const uint16_t* a16 = o_c.as<uint16_t>();
                            const uint16_t* b16 = o_r.as<uint16_t>();
                            for (size_t i = 0; i < size_t(R) * D; ++i) {
                                diff += (a16[i] != b16[i]);
                            }
                            check(diff == 0u,
                                  "P16c cached FP8 == STATOR_NO_V16_DENSE_FP8_CACHE=1 (0-bit, diff=%zu)", diff);
                        }
                    }
                    // gdn_ba N=32 BF16 TC parity vs exact GEMV
                    for (uint32_t R : {32u, 64u, 256u}) {
                        const uint32_t N = 32u, K_dim = 2048u;
                        std::vector<uint16_t> hx = rand_bf16(size_t(R) * K_dim, -1.0f, 1.0f);
                        std::vector<uint16_t> hw = rand_bf16(size_t(N) * K_dim, -0.25f, 0.25f);
                        Buf                   bx = upload(hx), bw = upload(hw);
                        Buf                   y_tc = make_buf(uint64_t(R) * N * 2u);
                        Buf                   y_rf = make_buf(uint64_t(R) * N * 2u);
                        bool                  handled = false;
                        Status                et;
                        const Status          st = run_frame([&](CudaStream& s) {
                            Bf16GemvArgs a{};
                            a.x = bx.view(); a.w = bw.view(); a.y = y_tc.view(); a.rows = R; a.n = N; a.k = K_dim;
                            handled = pf::prefill_bf16_gemm(s, a, &et);
                            a.y     = y_rf.view();
                            return K().bf16_gemv(s, a);
                        });
                        check(st.ok() && et.ok() && handled && guards_ok(y_tc),
                              "P16c gdn_ba N=32 BF16 TC rows=%u (%s)", R, et.message.c_str());
                        if (st.ok() && handled) {
                            const uint16_t* t16 = y_tc.as<uint16_t>();
                            const uint16_t* r16 = y_rf.as<uint16_t>();
                            tol(fmt("P16c gdn_ba N=32 rows=%u", R),
                                measure(size_t(R) * N, [&](size_t i) { return double(bf2f(t16[i])); },
                                        [&](size_t i) { return double(bf2f(r16[i])); }),
                                2e-2, 1e-3);
                        }
                    }
                }
                P17_moe_w4a8(g_trials);
                prop_v18(g_trials);
                prop_v19(g_trials);
                prop_v19_prefill(g_trials);
                prop_v20_w4a8_v2(g_trials);
                prop_v21_moe_comb(g_trials);
                prop_v22_mxf4_moe(g_trials);
                prop_v24_tp2_1k(g_trials);
                prop_rollback_perm(g_trials);
                pf::release_resources();
                f8::release_resources();
                code = g_failures != 0 ? 1 : 0;
            }
            gpu.stream.reset();
        }
        gpu.dev.reset();
        g_gpu = nullptr;
    }
    if (had_env) {
        setenv(nv::kMmaDisableEnv, saved.c_str(), 1);
    } else {
        unsetenv(nv::kMmaDisableEnv);
    }
    if (had_env_gg) {
        setenv(nv::kGroupedGemvDisableEnv, saved_gg.c_str(), 1);
    } else {
        unsetenv(nv::kGroupedGemvDisableEnv);
    }
    if (had_env_hf_en) {
        setenv(nv::kHwFp4MmaEnableEnv, saved_hf_en.c_str(), 1);
    } else {
        unsetenv(nv::kHwFp4MmaEnableEnv);
    }
    if (had_env_hf) {
        setenv(nv::kHwFp4MmaDisableEnv, saved_hf.c_str(), 1);
    } else {
        unsetenv(nv::kHwFp4MmaDisableEnv);
    }
    for (size_t i = 0; i < v08_saved.size(); ++i) {
        if (v08_saved[i].first) {
            setenv(kV08Envs[i], v08_saved[i].second.c_str(), 1);
        } else {
            unsetenv(kV08Envs[i]);
        }
    }
    print_summary();
    if (code == 1) {
        std::printf("reproduce: STATOR_PROP_SEED=0x%016" PRIx64 " STATOR_PROP_TRIALS=%u %s\n", g_seed, g_trials, argv[0]);
    }
    std::printf("%s\n", code == 0 ? "ALL PASS" : (code == 77 ? "SKIP (no CUDA device)" : "FAILED"));
    return code;
}
