#pragma once

// src/models/qwen4/kernels/qw4_nvfp4_dispatch.hpp — Qwen4 v0.3.0 NVFP4_G16 routed-expert entrypoints
// (namespace stator::qwen4::nvfp4). Pure C++20 header (no <cuda_runtime.h>): safe to include from host-only
// translation units (qw4_nvfp4_dispatch.cpp builds with -DSTATOR_HAS_CUDA=0 -fsyntax-only).
//
// Weight format (tools/packers/qwen4/requant_nvfp4.py, `.stator` weight_tier = 1): one pre-stacked tensor per
// (layer, proj) named `{root}layers.{i}.mlp.experts.{gate_proj|up_proj|down_proj}.nvfp4`:
//   data : U8 [E, N, K / 2]   packed E2M1, low nibble = even k, high nibble = odd k, bit 3 = sign
//   aux  : U8 E4M3FN [E, N, K / 16] block scales | zero pad to 16 B | F32 [E] per-expert tensor scales
//   W[e, n, k] = s_tensor[e] * (e4m3(s_block[e, n, k / 16]) * e2m1(q[e, n, k]))
// `e4m3 * e2m1` has <= 6 significant bits and magnitude in [2^-10, 2688]: it is EXACT in FP32 and in BF16, so the
// exact kernels (FP32 fmaf chains) and the MMA kernels (BF16 tensor-core operands) see bit-identical weights; both
// apply s_tensor[e] once, to the FP32 dot product, before the contract's BF16 rounding.
//
// Kernels:
//   * qw4_nvfp4_exact.cu (IEEE-strict, rows-exact R = 1..8): qw4_nvfp4_gemv, qw4_nvfp4_moe_gate_up,
//     qw4_nvfp4_moe_down. One warp per output feature; lane l covers columns 64 kb + 2 l, 64 kb + 2 l + 1 of every
//     64-wide K step (one packed byte, block-16 scale byte kb * 4 + l / 8), fixed fmaf chain + fixed xor tree, so every
//     row is bit-identical whatever R / mask (contract rounding points identical to qw4_fp8b128_moe_exact.cu).
//   * qw4_nvfp4_mma.cu (fast-math TU, prefill / batched R >= 8): expert-grouped W4A16 GEMMs:
//     - rows <= 32: grouped Warp-GEMV (`qw4_nvfp4_moe_grouped_gemv`, tile_m = 4, 256 threads / 8 warps/block,
//       zero B SMEM staging, SMEM activation cache for K <= 2048). Rollback: STATOR_NO_V06_MOE_GROUPED_GEMV=1 -> bm16.
//     - rows > 32: on sm_120+ when `STATOR_V07_HW_FP4_MMA=1` (`hw_fp4_mma_enabled()`, opt-in), native hardware
//       block-scaled FP4 Tensor Core MMA
//       `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3`
//       with 3-term residual E2M1 + UE4M3 activation quantization, direct B E2M1 + UE4M3 SMEM staging, and
//       `mul.rn.f32` epilogue scaling. Default (`unset`) uses W4A16 BF16 `mma.sync.aligned.m16n8k16` (adaptive
//       BM = 32 / 64, BK = 64) for best KL21/GSM8K fidelity on Qwen4 I=512.
//     Weight `s_block` bytes are assumed unsigned/non-negative E4M3FN (`[0x00..0x7E]`, identical to `ue4m3`).
//     No sm_100a-only tensor-memory ops (`tcgen05` / TMEM): sm_121a has none.
//
//   * v0.8.0 exact GEMV (qw4_nvfp4_exact.cu): `rows > 8` launches 16-row slices (`qw4_nvfp4_gemv<16>`), rows-exact
//     (row r of a 16-row slice is BITWISE identical to a 1-row call). Activation SMEM cache: 64 KiB opt-in dynamic SMEM
//     (cached per device; `%dynamic_smem_size` guards the device side), else the identical-order `__ldg` path.
//   * v0.8.0 dense W4A8 prefill (qw4_nvfp4_mma.cu `qw4_nvfp4_dequant_to_fp8_row` + fp8row::fp8row_gemm_mma):
//     NVFP4_G16 [N, K] -> FP8 E4M3 [N, K] + F32 row_scale [N] scratch, then the cuBLASLt FP8 TN GEMM (rows >= 32).
//   * v0.9.0 `vec16` exact GEMV / MoE (qw4_nvfp4_exact.cu `qw4_nvfp4_gemv_v16`, `qw4_nvfp4_swiglu_v16`,
//     `qw4_nvfp4_moe_{gate_up,down}_v16`), taken when vec16_enabled() and the weights are 16-byte aligned with 2-byte
//     aligned block scales (else the v0.3.0 / v0.8.0 kernels above, unchanged). Every lane step streams one 32-element
//     chunk: `uint4` packed E2M1 (`__ldcs`) + `uint16_t` pair of E4M3 block scales (one `cvt.rn.f16x2.e4m3x2`).
//     Per lane: acc0 = fmaf chain over chunk elements 0..15, acc1 over 16..31 (chunks c = li, li + L, ... ascending),
//     v = acc0 + acc1 (`__fadd_rn`), then a fixed L-lane xor tree (L <= 32) or warp xor tree + ascending per-warp
//     SMEM sum (L > 32), y = rA(s_t * v). L (lanes / output row) = nvfp4_v16_lanes(n, k) depends ONLY on (n, k): K < 1024
//     -> 2..16-lane sub-warps (K = 256: 8 lanes, K = 512: 16 lanes); n <= 512 && K % 1024 == 0 && K >= 2048 -> 2 / 4 / 8
//     warps per row; else 1 warp per row. Activations are staged once per block as FP32 (swizzled, conflict-free
//     `float4` reads) when rows * K * 4 <= 32 KiB, else BF16 when rows * K * 2 fits (opt-in cap), else read with
//     `__ldg`; x alignment only selects the load width. All choices feed the same values to the same per-row
//     sequence, so row t of any R-row (R = 1..16) call is BITWISE identical to a 1-row call on row t (G0), and
//     nvfp4_gemv_multi_exact / nvfp4_swiglu_gemv_exact are BITWISE identical to their unfused nvfp4_gemv_exact calls.
//     vec16 and the legacy kernels round differently (different, equally accurate summation orders).
//   * v0.10.0 vec16 roofline (c = 1..4 decode bandwidth; STATOR_NO_V10_NVFP4_ROOFLINE rollback), same kernels:
//     - RO output rows per L-lane group (detail::nvfp4_v16_pick_ro): the group owns rows n0 .. n0 + RO - 1
//       (n0 = group * RO; tail rows clamp their weight row to n - 1 and are never stored) and streams the RO * NM
//       weight rows against ONE register copy of each activation quarter. Every (row, input row) accumulator still
//       sees exactly the v0.9.0 sequence above (same L, chunks, quarter / fmaf order, acc0 / acc1 split, xor tree /
//       ascending warp sum), so outputs are BITWISE identical to RO = 1 and to the rollback.
//     - R = 1 no-SMEM (STATOR_NO_V10_R1_NOSMEM sub-rollback): single-row launches (gemv / swiglu rows == 1, MoE
//       rows == 1) skip the activation staging entirely (0 dynamic SMEM, no x-offset table, no staging barriers) and
//       read x through `__ldg` (<= 16 KiB per row: L1 / L2 resident); the MoE routing-meta barrier and the L > 32
//       cross-warp reduction barrier are kept. Same values, same sequence => BITWISE identical.
//     - nvfp4_v16_lanes audit (v0.10.0): UNCHANGED. L fixes the chunk striding and the reduction tree, so any change
//       would break 0-bit parity against STATOR_NO_V10_NVFP4_ROOFLINE=1, and the static_asserts below already pin
//       every Qwen4 shape (K = 2048: n <= 512 -> 64 lanes, else 32; K = 512 -> 16; K = 256 -> 8; K = 8192 -> 256 /
//       32). The bandwidth gain comes from RO + R = 1 no-SMEM instead.
//
// Rollback flags:
//   * STATOR_NO_V03_NVFP4_MMA = 1 | true | TRUE | True | yes | YES | Yes | on | ON | On disables the MMA fast path
//     (re-read on every call). It is independent of STATOR_NO_V02_TC_PREFILL.
//   * STATOR_NO_V08_NVFP4_DENSE_W4A8 = ... disables nvfp4_dense_gemm_w4a8 (re-read on every call).
//   * STATOR_NO_V06_MOE_GROUPED_GEMV = ... disables grouped Warp-GEMV (`rows <= 32` -> BM=16).
//   * STATOR_V07_HW_FP4_MMA = 1 | ... opts into SM121 `mxf4nvf4` MMA (`rows > 32`; default off -> W4A16 BF16).
//   * STATOR_NO_V07_HW_FP4_MMA = ... explicitly disables `mxf4nvf4` MMA (takes precedence over opt-in).
//   * STATOR_NO_V09_NVFP4_VEC16 = ... disables the v0.9.0 vec16 exact kernels (legacy GEMV / MoE kernels, unfused
//     gemv + gemv + swiglu, separate multi-GEMV launches); re-read on every call (never cached).
//   * STATOR_NO_V10_NVFP4_ROOFLINE = ... master rollback of every v0.10.0 vec16 optimization (RO = 1, activation
//     staging for R = 1: exactly the v0.9.0 vec16 launches). Implied by STATOR_NO_V09_NVFP4_VEC16. Re-read per call.
//   * STATOR_NO_V10_R1_NOSMEM = ... disables ONLY the R = 1 no-SMEM activation path (RO stays on), for A/B
//     profiling. Implied by STATOR_NO_V10_NVFP4_ROOFLINE / STATOR_NO_V09_NVFP4_VEC16. Re-read per call.
//
// nvfp4_moe_mma calling convention (identical to prefill::prefill_moe_layer):
//
//     Status e;
//     if (!nvfp4::nvfp4_moe_mma(k, *stream, a, group_ws, &e)) {   // false => NOT handled
//         if (!e.ok()) return e;                                  // invalid arguments / CUDA failure
//         Q4_TRY(nvfp4::nvfp4_moe_exact_chunked(k, *stream, a));  // exact fallback (8-row slices)
//     }
//
//   * `false` + OK: disabled by env, rows < 8, unsupported shape (D / I not multiples of 64, I_s not a multiple of 8)
//     or alignment, grid limits. NOTHING caller-visible (out, hc_x) was written.
//   * `false` + error: a view is too small (validated for all rows BEFORE the first launch) or a launch failed.
//   * Router logits, shared scalar gate, ids, weights and probs are BITWISE identical to nvfp4_moe_exact (bitwise
//     replica of the exact BF16 GEMV + the exact router); combine (+ fused HcWrite) is the exact qw4_moe_combine and
//     is always the LAST launch.

#include "qwen4_kernels.hpp"

#include "stator/cuda_ctx.hpp"
#include "stator/format.hpp"
#include "stator/types.hpp"

#include <cstdint>

namespace stator::qwen4::nvfp4 {

inline constexpr uint32_t    kNvfp4GemvMaxRows      = 16;                                // exact GEMV slice (rows > 8)
inline constexpr uint32_t    kDenseW4A8MinRows      = 32;
inline constexpr const char* kDenseW4A8DisableEnv   = "STATOR_NO_V08_NVFP4_DENSE_W4A8";  // W4A8 dense rollback flag

inline constexpr uint32_t    kNvfp4GroupSize        = 16;                                // E2M1 elements per E4M3 block scale
inline constexpr uint32_t    kNvfp4KAlign           = 64;                                // K (and N for the MMA) multiple
inline constexpr uint32_t    kMmaMinRows            = 8;                                 // MMA fast path only for rows >= 8
inline constexpr const char* kMmaDisableEnv         = "STATOR_NO_V03_NVFP4_MMA";         // rollback flag
inline constexpr const char* kGroupedGemvDisableEnv = "STATOR_NO_V06_MOE_GROUPED_GEMV";    // grouped Warp-GEMV rollback
inline constexpr const char* kHwFp4MmaEnableEnv     = "STATOR_V07_HW_FP4_MMA";           // SM121 mxf4nvf4 MMA opt-in
inline constexpr const char* kHwFp4MmaDisableEnv    = "STATOR_NO_V07_HW_FP4_MMA";        // SM121 mxf4nvf4 MMA disable override
inline constexpr const char* kVec16DisableEnv       = "STATOR_NO_V09_NVFP4_VEC16";       // v0.9.0 vec16 exact rollback
inline constexpr const char* kV10RooflineDisableEnv = "STATOR_NO_V10_NVFP4_ROOFLINE";    // v0.10.0 master rollback
inline constexpr const char* kV10R1NoSmemDisableEnv = "STATOR_NO_V10_R1_NOSMEM";         // v0.10.0 R = 1 no-SMEM only
inline constexpr uint32_t    kNvfp4MultiMaxProj     = 4;                                 // nvfp4_gemv_multi_exact max projections

// MoE grouped-GEMM / Warp-GEMV tile geometry:
//   rows <= 32:          tile_m = 4  (grouped Warp-GEMV; falls back to BM=16 when STATOR_NO_V06_MOE_GROUPED_GEMV=1)
//   32 < rows <= 1024:   tile_m = 32 (256-thread MMA)
//   rows > 1024:         tile_m = 64 (256-thread MMA)
inline constexpr uint32_t kNvfp4MoeTileM       = 64;
inline constexpr uint32_t kNvfp4MoeTileM4      = 4;
inline constexpr uint32_t kNvfp4MoeTileM16     = 16;
inline constexpr uint32_t kNvfp4MoeTileM32     = 32;
inline constexpr uint32_t kNvfp4MoeTileN       = 64;
inline constexpr uint32_t kNvfp4MoeTileK       = 64;
inline constexpr uint32_t kNvfp4MoeBm4MaxRows  = 32;
inline constexpr uint32_t kNvfp4MoeBm32MaxRows = 1024;

inline constexpr uint32_t nvfp4_moe_tile_m(uint32_t rows) noexcept {
    if (rows <= kNvfp4MoeBm4MaxRows) {
        return kNvfp4MoeTileM4;
    }
    if (rows <= kNvfp4MoeBm32MaxRows) {
        return kNvfp4MoeTileM32;
    }
    return kNvfp4MoeTileM;
}

// True iff `v` is one of the accepted "disable" spellings (pure function, exposed for tests).
bool env_value_disables(const char* v) noexcept;

// MMA fast path enabled? Re-reads STATOR_NO_V03_NVFP4_MMA on every call (never cached).
bool mma_enabled() noexcept;

// Grouped Warp-GEMV (rows <= 32) enabled? Re-reads STATOR_NO_V06_MOE_GROUPED_GEMV on every call (never cached).
bool grouped_gemv_enabled() noexcept;

// Hardware SM121 mxf4nvf4 block-scale FP4 MMA (rows > 32) enabled? Re-reads STATOR_NO_V07_HW_FP4_MMA on every call.
bool hw_fp4_mma_enabled() noexcept;

// Dense W4A8 (nvfp4_dense_gemm_w4a8) enabled? Re-reads STATOR_NO_V08_NVFP4_DENSE_W4A8 on every call (never cached).
bool dense_w4a8_enabled() noexcept;

// v0.9.0 vec16 exact GEMV / MoE / fusion enabled? Re-reads STATOR_NO_V09_NVFP4_VEC16 on every call (never cached).
bool vec16_enabled() noexcept;

// v0.10.0 vec16 roofline (RO rows per lane group + R = 1 no-SMEM) enabled? == vec16_enabled() &&
// !STATOR_NO_V10_NVFP4_ROOFLINE. Re-read on every call (never cached). false => exact v0.9.0 vec16 launches.
bool nvfp4_roofline_enabled() noexcept;

// v0.10.0 R = 1 no-SMEM activation path enabled? == nvfp4_roofline_enabled() && !STATOR_NO_V10_R1_NOSMEM.
// Re-read on every call (never cached).
bool r1_nosmem_enabled() noexcept;

// ---------------------------------------------------------------------------------------------------------------
// Weights
// ---------------------------------------------------------------------------------------------------------------

// Pre-stacked NVFP4_G16 routed-expert weights for one MoE layer (`quant_kind = NVFP4_G16`, `group_size = 16`).
// Reconstruction: W[e, n, k] = s_tensor_e * fp8_e4m3(s_block[e, n, k / 16]) * fp4_e2m1(nibble(w[e, n, k / 2], k & 1))
//   where nibble(byte, 0) = byte & 0xF (even k), nibble(byte, 1) = (byte >> 4) & 0xF (odd k),
//   E2M1 magnitude LUT = {0, 0.5, 1, 1.5, 2, 3, 4, 6}, bit 3 = sign (code 8, "-0", decodes to +0).
struct Nvfp4ExpertWeights {
    BufferView w_gate;          // U8 [E, d_ff, d_model / 2]      packed E2M1 nibbles
    BufferView s_gate_block;    // U8 [E, d_ff, d_model / 16]     FP8 E4M3FN block-16 scales
    BufferView s_gate_tensor;   // F32 [E]                        per-expert FP32 tensor scale
    BufferView w_up;            // U8 [E, d_ff, d_model / 2]
    BufferView s_up_block;      // U8 [E, d_ff, d_model / 16]
    BufferView s_up_tensor;     // F32 [E]
    BufferView w_down;          // U8 [E, d_model, d_ff / 2]
    BufferView s_down_block;    // U8 [E, d_model, d_ff / 16]
    BufferView s_down_tensor;   // F32 [E]
    uint32_t   n_experts = 256;
    uint32_t   d_model   = 2048;
    uint32_t   d_ff      = 512;

    // Byte math of a `.stator` NVFP4 stacked tensor's aux companion (`E4M3 [E*N*(K/16)]` + 16B-aligned `F32 [E]`);
    // identical to requant_nvfp4.py `nvfp4_{block_scale_bytes, tensor_scale_offset, aux_bytes}`.
    static constexpr uint64_t data_bytes(uint32_t e, uint32_t n, uint32_t k) noexcept {
        return uint64_t(e) * n * (k / 2u);
    }
    static constexpr uint64_t block_scale_bytes(uint32_t e, uint32_t n, uint32_t k) noexcept {
        return uint64_t(e) * n * (k / kNvfp4GroupSize);
    }
    static constexpr uint64_t tensor_scale_offset(uint32_t e, uint32_t n, uint32_t k) noexcept {
        const uint64_t b = block_scale_bytes(e, n, k);
        return ((b + 15ull) / 16ull) * 16ull;
    }
    static constexpr uint64_t total_aux_bytes(uint32_t e, uint32_t n, uint32_t k) noexcept {
        return tensor_scale_offset(e, n, k) + uint64_t(e) * 4ull;
    }

    // Zero-copy slicing of one stacked projection: data -> w [E, n, k/2]; aux -> (s_block [E, n, k/16], s_tensor [E]).
    // InvalidArgument when a view is too small, k % 16 != 0, or an output pointer is null.
    static Status bind_projection(const BufferView& data, const BufferView& aux, uint32_t e, uint32_t n, uint32_t k,
                                  BufferView* out_w, BufferView* out_s_block, BufferView* out_s_tensor);

    // Binds all three projections (gate / up: [E, I, D], down: [E, D, I]) and sets n_experts / d_model / d_ff.
    static Status bind_stacked(const BufferView& gate_data, const BufferView& gate_aux, const BufferView& up_data,
                               const BufferView& up_aux, const BufferView& down_data, const BufferView& down_aux,
                               uint32_t n_experts, uint32_t d_model, uint32_t d_ff, Nvfp4ExpertWeights* out);
};

static_assert(Nvfp4ExpertWeights::total_aux_bytes(3, 5, 16) == 16 + 12, "aux layout: 15 B scales -> 1 B pad");
static_assert(Nvfp4ExpertWeights::total_aux_bytes(256, 512, 2048) == 256ull * 512 * 128 + 1024, "35B aux bytes");

// ---------------------------------------------------------------------------------------------------------------
// Argument structs (POD views; strides in ELEMENTS, 0 => dense)
// ---------------------------------------------------------------------------------------------------------------

// Standalone NVFP4_G16 GEMV: y[r, n] = rA(s_tensor * sum_k (e4m3(s_block[n, k/16]) * e2m1(w[n, k])) * x[r, k])
// (or the FP32 value when out_f32). Any rows >= 1 (rows <= 8: one launch; rows > 8: 16-row launches; rows-exact).
// k % 64 == 0.
struct Nvfp4GemvArgs {
    BufferView x;              // BF16 [rows, x_stride]           (4-byte aligned, x_stride even)
    BufferView w;              // U8 [n, k / 2]                    packed E2M1
    BufferView s_block;        // U8 [n, k / 16]                   E4M3 block scales
    BufferView s_tensor;       // F32 [1] (optional; invalid => tensor_scale)
    BufferView y;              // BF16 | F32 [rows, y_stride]
    BufferView hc_x;           // BF16 [rows, hc_row_stride] (hc_fuse only)
    BufferView hc_inj;         // BF16 [rows, inj_stride]    (hc_fuse only)
    uint32_t   rows          = 1;
    uint32_t   n             = 0;
    uint32_t   k             = 0;
    uint32_t   x_stride      = 0;
    uint32_t   y_stride      = 0;
    float      tensor_scale  = 1.0f;
    bool       out_f32       = false;
    bool       hc_fuse       = false;
    uint32_t   hc_count      = 4;
    uint32_t   hc_row_stride = 0; // 0 => hc_count * n
    uint32_t   inj_stride    = 0; // 0 => hc_count
};

// v0.9.0 one projection of a multi-GEMV: NVFP4_G16 weights [n, k] (k shared, from Nvfp4MultiGemvArgs) and its
// BF16 output y[r, j] = rA(s_tensor * W[j, :] . x[r, :]), j < n. Same views / conventions as Nvfp4GemvArgs.
struct Nvfp4ProjView {
    BufferView w;                    // U8 [n, k / 2]   packed E2M1
    BufferView s_block;              // U8 [n, k / 16]  E4M3 block scales
    BufferView s_tensor;             // F32 [1] (optional; invalid => tensor_scale)
    BufferView y;                    // BF16 [rows, y_stride] (2-byte aligned; must not alias x)
    uint32_t   n            = 0;
    uint32_t   y_stride     = 0;     // 0 => n
    float      tensor_scale = 1.0f;
};

// v0.9.0 multi-GEMV: 1..4 NVFP4_G16 projections sharing x (same k / rows / x), e.g. attention q / k / v or the
// GDN in-projections, in ONE launch. BF16 outputs only (no out_f32 / hc_fuse). Every output is BITWISE identical to
// a separate nvfp4_gemv_exact call on that projection (each partition keeps its own nvfp4_v16_lanes(n_i, k) geometry
// and reduction order); falls back to exactly those separate calls when !vec16_enabled() or any projection's
// weights are not vec16-aligned.
struct Nvfp4MultiGemvArgs {
    BufferView    x;                 // BF16 [rows, x_stride] (4-byte aligned, x_stride even)
    uint32_t      rows     = 1;
    uint32_t      k        = 0;      // % 64 == 0
    uint32_t      x_stride = 0;      // 0 => k
    uint32_t      n_proj   = 0;      // 1..kNvfp4MultiMaxProj
    Nvfp4ProjView proj[kNvfp4MultiMaxProj];

    // Appends one projection (false when already full). Convenience for call sites.
    bool add(const BufferView& w, const BufferView& s_block, const BufferView& s_tensor, const BufferView& y, uint32_t n,
             uint32_t y_stride = 0, float tensor_scale = 1.0f) noexcept {
        if (n_proj >= kNvfp4MultiMaxProj) {
            return false;
        }
        Nvfp4ProjView& p = proj[n_proj++];
        p.w              = w;
        p.s_block        = s_block;
        p.s_tensor       = s_tensor;
        p.y              = y;
        p.n              = n;
        p.y_stride       = y_stride;
        p.tensor_scale   = tensor_scale;
        return true;
    }
};

// v0.9.0 fused shared-expert gate + up + SwiGLU (NVFP4_G16 gate / up weights, both [n, k]):
//   g = rA(st_g * Wg . x), u = rA(st_u * Wu . x), h = rA(rA(silu(g)) * u)
// g / u / h are ALL written and are BITWISE identical to nvfp4_gemv_exact(gate -> g) + nvfp4_gemv_exact(up -> u) +
// qw4_swiglu(g, u -> h) for every rows >= 1 (16-row launches). Fused single launch when vec16_enabled() and all four
// weight / scale views are vec16-aligned; otherwise exactly that unfused sequence (rollback / misaligned weights).
struct Nvfp4SwigluGemvArgs {
    BufferView x;                    // BF16 [rows, x_stride] (4-byte aligned, x_stride even)
    BufferView w_gate;               // U8 [n, k / 2]
    BufferView s_gate_block;         // U8 [n, k / 16]
    BufferView s_gate_tensor;        // F32 [1] (optional; invalid => gate_tensor_scale)
    BufferView w_up;                 // U8 [n, k / 2]
    BufferView s_up_block;           // U8 [n, k / 16]
    BufferView s_up_tensor;          // F32 [1] (optional; invalid => up_tensor_scale)
    BufferView g;                    // BF16 [rows, g_stride] (required; must not alias x / u / h)
    BufferView u;                    // BF16 [rows, u_stride] (required)
    BufferView h;                    // BF16 [rows, h_stride] (required)
    uint32_t   rows              = 1;
    uint32_t   n                 = 0;
    uint32_t   k                 = 0; // % 64 == 0
    uint32_t   x_stride          = 0; // 0 => k
    uint32_t   g_stride          = 0; // 0 => n
    uint32_t   u_stride          = 0; // 0 => n
    uint32_t   h_stride          = 0; // 0 => n
    float      gate_tensor_scale = 1.0f;
    float      up_tensor_scale   = 1.0f;
};

// Dense NVFP4_G16 W4A8 prefill projection (same math / views as Nvfp4GemvArgs + fp8row scratch):
//   W[n, k]     = ts * e4m3(s_block[n, k / 16]) * e2m1(w[n, k]),  ts = s_tensor[0] if s_tensor is valid else tensor_scale
//   w_fp8[n, k] = e4m3_satfinite(p[n, k] * (1 / sc[n])),  p = e4m3(s_block) * e2m1(w) (exact FP32),
//                 sc[n] = max(amax_k |p[n, k]| / 448, 1e-30)   (never E4M3 NaN 0x7F / 0xFF for finite weights)
//   row_scale[n] = sc[n] * ts                                  (F32, written to w_row_scale_scratch)
//   y = fp8row::fp8row_gemm_mma(x, w_fp8, row_scale)            (per-row dynamic FP8 activations, FP32 accumulate)
// Scratch: x_fp8 U8 [rows, k] (16B aligned), x_scale F32 [rows], raw_f32 F32 [rows, n] (16B aligned),
//          w_fp8_scratch U8 [n, k] (16B aligned), w_row_scale_scratch F32 [n] (4B aligned).
// prequantized_x = true: x_fp8 / x_scale already hold fp8row::quantize_bf16_to_fp8_row(x) (e.g. written by a sibling
// projection's successful call on the same x); `x` is then not read.
struct Nvfp4DenseMmaArgs {
    BufferView x, w, s_block, s_tensor, y, hc_x, hc_inj;
    BufferView x_fp8, x_scale, raw_f32;
    BufferView w_fp8_scratch, w_row_scale_scratch;
    uint32_t   rows = 1, n = 0, k = 0, x_stride = 0, y_stride = 0;
    float      tensor_scale = 1.0f;
    bool       out_f32 = false, hc_fuse = false;
    uint32_t   hc_count = 4, hc_row_stride = 0, inj_stride = 0;
    bool       prequantized_x = false;
};

// Mirror of MoeGateUpArgs: h[r, s, n] = rA(rA(silu(g)) * u), g = rA(st_g * Wg_e . x_r), u = rA(st_u * Wu_e . x_r).
struct Nvfp4MoeGateUpArgs {
    BufferView         x;           // BF16 [rows, x_stride]
    BufferView         ids;         // I32 [rows, top_k]
    BufferView         union_ids;   // I32 [rows * top_k]
    BufferView         union_count; // U32 [1]
    BufferView         h;           // BF16 [rows, top_k, d_ff]
    Nvfp4ExpertWeights ew;
    uint32_t           rows     = 1;
    uint32_t           top_k    = 8;
    uint32_t           x_stride = 0;
};

// Mirror of MoeDownArgs: y[r, s, n] = rA(rA(st_d * Wd_e . h[r, s]) * w[r, s]).
struct Nvfp4MoeDownArgs {
    BufferView         h;           // BF16 [rows, top_k, d_ff]
    BufferView         ids;
    BufferView         weights;     // BF16 [rows, top_k]
    BufferView         union_ids;
    BufferView         union_count;
    BufferView         y;           // BF16 [rows, top_k, d_model]
    Nvfp4ExpertWeights ew;
    uint32_t           rows  = 1;
    uint32_t           top_k = 8;
};

// Exact mirror of MoeLayerArgs with NVFP4 routed experts (router / shared scalar gate stay BF16). The shared expert
// gate / up / down projections are dispatched by `sh_*_quant` (trailing fields, default QuantKind::None = BF16):
//   None       : w_sh_*  BF16 [N, K]
//   FP8_PerRow : w_sh_*  U8 E4M3 [N, K],   aux1 = row_scale F32 [N]
//   NVFP4_G16  : w_sh_*  U8 [N, K / 2],    aux1 = s_block E4M3 [N, K / 16], aux2 = s_tensor F32 [1] (optional)
// (gate / up: N = I_s, K = D; down: N = D, K = I_s). Any other QuantKind => InvalidArgument.
// nvfp4_moe_mma additionally uses the optional sh_x_fp8 (U8 [rows, max(D, I_s)]), sh_x_scale (F32 [rows]),
// sh_raw_f32 (F32 [rows, max(D, I_s)]), sh_w_fp8 (U8 [max N * K]) and sh_w_row_scale (F32 [max(D, I_s)]) scratch for the
// FP8_PerRow (rows >= 16) / NVFP4_G16 W4A8 (rows >= 32) tensor-core GEMMs; missing / undersized scratch => exact GEMV.
struct Nvfp4MoeLayerArgs {
    BufferView         x;               // BF16 [rows, d_model]
    BufferView         w_router;        // BF16 [E, D]
    Nvfp4ExpertWeights experts;
    BufferView         w_sh_gate;       // [I_s, D]  (sh_gate_quant)
    BufferView         w_sh_up;         // [I_s, D]  (sh_up_quant)
    BufferView         w_sh_down;       // [D, I_s]  (sh_down_quant)
    BufferView         w_sh_gate_scalar;// BF16 [1, D] (shared_expert_gate)
    uint32_t           shared_ff = 512;
    // scratch (sized for `rows`; union_ids / union_count for min(rows, 8) rows, exact path only)
    BufferView logits;      // BF16 [rows, E]
    BufferView ids;         // I32 [rows, k]
    BufferView weights;     // BF16 [rows, k]
    BufferView probs;       // F32 [rows, E]
    BufferView union_ids;   // I32 [rows * k]
    BufferView union_count; // U32 [1]
    BufferView h;           // BF16 [rows, k, I]
    BufferView y_experts;   // BF16 [rows, k, D]
    BufferView sh_g;        // BF16 [rows, I_s]
    BufferView sh_u;        // BF16 [rows, I_s]
    BufferView sh_h;        // BF16 [rows, I_s]
    BufferView sh_out;      // BF16 [rows, D]
    BufferView sh_gate;     // BF16 [rows]
    // output
    BufferView out;         // BF16 [rows, D]
    BufferView hc_x;        // BF16 [rows, hc * D] (hc_fuse)
    BufferView hc_inj;      // BF16 [rows, hc]     (hc_fuse)
    uint32_t   rows       = 1;
    uint32_t   top_k      = 8;
    bool       hf_bitwise = false;
    bool       hc_fuse    = false;
    uint32_t   hc_count   = 4;
    // v0.8.0 shared-expert quantization (trailing, optional).
    QuantKind  sh_gate_quant = QuantKind::None;
    QuantKind  sh_up_quant   = QuantKind::None;
    QuantKind  sh_down_quant = QuantKind::None;
    BufferView sh_gate_aux1, sh_gate_aux2;
    BufferView sh_up_aux1,   sh_up_aux2;
    BufferView sh_down_aux1, sh_down_aux2;
    BufferView sh_x_fp8, sh_x_scale, sh_raw_f32, sh_w_fp8, sh_w_row_scale;
};

// ---------------------------------------------------------------------------------------------------------------
// Exact (IEEE-strict, rows-exact) entrypoints. Validation errors => InvalidArgument; launch errors => CudaError.
// CUDA-Graph capturable: no host synchronisation, no allocation.
// ---------------------------------------------------------------------------------------------------------------

// Any rows >= 1: rows <= 8 => one launch; rows > 8 => consecutive 16-row launches (remainder 1..15 rows). Every row
// is BITWISE identical to a 1-row call (same per-lane fmaf chain + xor tree whatever the slice size).
Status nvfp4_gemv_exact(CudaStream& s, const Nvfp4GemvArgs& a);

// v0.9.0 (see Nvfp4MultiGemvArgs / Nvfp4SwigluGemvArgs). Any rows >= 1; every view validated before the first launch.
Status nvfp4_gemv_multi_exact(CudaStream& s, const Nvfp4MultiGemvArgs& a);
Status nvfp4_swiglu_gemv_exact(CudaStream& s, const Nvfp4SwigluGemvArgs& a);

// rows 1..8, top_k 1..16, d_model / d_ff multiples of 64, x 4-byte aligned (x_stride even).
Status nvfp4_moe_gate_up_exact(CudaStream& s, const Nvfp4MoeGateUpArgs& a);
Status nvfp4_moe_down_exact(CudaStream& s, const Nvfp4MoeDownArgs& a);

// Full MoE block, rows 1..8 (decode / verify contract; mirror of Qwen4Kernels::moe_layer):
//   router bf16_gemv -> shared gate / up / scalar-gate bf16_gemv -> moe_route -> swiglu -> moe_union ->
//   (v0.9.0: NVFP4_G16 shared gate AND up => one nvfp4_swiglu_gemv_exact writing sh_g / sh_u / sh_h, BITWISE ==)
//   shared down bf16_gemv -> nvfp4 gate_up -> nvfp4 down -> moe_combine (+ fused HcWrite).
// Every view is validated before the first launch; `out` / `hc_x` are written by the last launch only.
Status nvfp4_moe_exact(const Qwen4Kernels& k, CudaStream& s, const Nvfp4MoeLayerArgs& a);

// Any rows >= 1: nvfp4_moe_exact over consecutive 8-row slices (rollback path for R >= 8 when the MMA path is
// disabled / not taken). Per-row views must hold `rows` rows; union_ids / union_count min(rows, 8) rows.
Status nvfp4_moe_exact_chunked(const Qwen4Kernels& k, CudaStream& s, const Nvfp4MoeLayerArgs& a);

// ---------------------------------------------------------------------------------------------------------------
// MMA fast path (rows >= 8)
// ---------------------------------------------------------------------------------------------------------------

// Device workspace (bytes, 4-byte aligned) for the expert-grouping metadata of nvfp4_moe_mma.
uint64_t nvfp4_group_ws_bytes(uint32_t rows, uint32_t top_k, uint32_t n_experts) noexcept;

// Full MoE block for ANY rows >= 8 (see the calling convention at the top of this header).
// Fast-path requirements (else false + OK): D, I multiples of 64, I_s multiple of 8, top_k <= 16, n_experts <= 1024,
// x / h / sh_h / BF16 weights / packed expert weights 16-byte aligned, expert block scales 2-byte aligned,
// tensor scales / y_experts / ids 4-byte aligned.
bool nvfp4_moe_mma(const Qwen4Kernels& k, CudaStream& s, const Nvfp4MoeLayerArgs& a, const BufferView& group_ws,
                   Status* err = nullptr);

// ---------------------------------------------------------------------------------------------------------------
// Dense NVFP4_G16 W4A8 prefill GEMM (rows >= kDenseW4A8MinRows): qw4_nvfp4_dequant_to_fp8_row -> fp8row_gemm_mma.
// Returns true when handled. Returns false with `err` OK BEFORE any launch / any write (caller-visible or scratch)
// when: disabled (STATOR_NO_V08_NVFP4_DENSE_W4A8 or fp8row's STATOR_NO_V06_FP8_DENSE_TC), rows < 32 or > 65535,
// n == 0 / n % 16 != 0, k == 0 / k % 64 != 0, bad strides, hc_fuse with out_f32, any missing / undersized / misaligned
// view or scratch (x_fp8, x_scale, raw_f32, w_fp8_scratch, w_row_scale_scratch are all required), or no usable
// cuBLASLt FP8 plan (fp8row::prewarm_fp8row_gemm probe). Should cuBLASLt still decline after the dequant launch (not
// expected once the probe succeeded), false + OK is returned with only scratch written (never y / hc_x).
// Returns false with a non-OK `err` on a CUDA / cuBLASLt failure. CUDA-Graph capturable after a prewarm.
bool nvfp4_dense_gemm_w4a8(CudaStream& s, const Nvfp4DenseMmaArgs& a, Status* err = nullptr);

// ===============================================================================================================
// Internal launchers (defined in qw4_nvfp4_exact.cu / qw4_nvfp4_mma.cu; arguments already validated by
// qw4_nvfp4_dispatch.cpp). `stream` is a cudaStream_t. Each returns Status::Ok() on a successful enqueue.
// ===============================================================================================================
namespace detail {

// Raw device pointers of one layer's stacked NVFP4 experts (passed BY VALUE as a kernel argument).
struct Nvfp4ExpertPtrs {
    const uint8_t* w_gate   = nullptr; // U8 [E, I, D/2]
    const uint8_t* sb_gate  = nullptr; // U8 [E, I, D/16]
    const float*   st_gate  = nullptr; // F32 [E]
    const uint8_t* w_up     = nullptr;
    const uint8_t* sb_up    = nullptr;
    const float*   st_up    = nullptr;
    const uint8_t* w_down   = nullptr; // U8 [E, D, I/2]
    const uint8_t* sb_down  = nullptr; // U8 [E, D, I/16]
    const float*   st_down  = nullptr; // F32 [E]
};

// qw4_nvfp4_gemv (layout pinned: passed by value).
struct Qw4Nvfp4GemvParams {
    uint32_t n;
    uint32_t k;              // % 64 == 0
    uint32_t rows;           // 1..16 per launch (kNvfp4GemvMaxRows)
    uint32_t x_stride;
    uint32_t y_stride;
    uint32_t out_f32;
    uint32_t hc_fuse;
    uint32_t hc_count;
    uint32_t hc_row_stride;
    uint32_t inj_stride;
    uint32_t has_tensor_ptr; // 1: s_tensor[0], 0: tensor_scale
    float    tensor_scale;
};

// v0.10.0 vec16 launch-selection bits (`v10_flags` of the vec16 parameter structs; read on the host only, set by
// qw4_nvfp4_dispatch.cpp from nvfp4_v10_flags() once per entrypoint call).
inline constexpr uint32_t kNvfp4V10Roofline = 1u; // RO > 1 rows per lane group allowed
inline constexpr uint32_t kNvfp4V10R1NoSmem = 2u; // R = 1 no-SMEM activations allowed (only with kNvfp4V10Roofline)

// kNvfp4V10* bits from nvfp4_roofline_enabled() / r1_nosmem_enabled() (re-read on every call).
uint32_t nvfp4_v10_flags() noexcept;

// qw4_nvfp4_moe_gate_up / qw4_nvfp4_moe_down (legacy + vec16).
struct Qw4Nvfp4ExpertParams {
    uint32_t rows;
    uint32_t top_k;
    uint32_t d_model;        // % 64 == 0
    uint32_t d_ff;           // % 64 == 0
    uint32_t x_stride;       // elements between rows of x (gate_up input)
    uint32_t n_experts;
    uint32_t v10_flags;      // kNvfp4V10* (vec16 launchers only; the legacy kernels ignore it)
    uint32_t _pad1;
};

Status launch_nvfp4_gemv(void* stream, const Qw4Nvfp4GemvParams& p, const uint16_t* x, const uint8_t* w,
                         const uint8_t* s_block, const float* s_tensor, void* y, uint16_t* hc_x,
                         const uint16_t* hc_inj);

// 16-row GEMV opt-in SMEM cap (qw4_nvfp4_exact.cu). prewarm_gemv16_smem arms the per-device cap (64 KiB opt-in via
// cudaFuncSetAttribute) when `stream` is NOT capturing; on a capturing stream it is a no-op (cold) / atomic load (warm),
// so it never invalidates a CUDA Graph capture. Called by every launch_nvfp4_gemv, nvfp4_moe_mma and
// nvfp4_dense_gemm_w4a8 (uncaptured prefill arms it before decode graphs are captured). v0.9.0: the same armed cap
// also covers every vec16 kernel (qw4_nvfp4_gemv_v16 / qw4_nvfp4_swiglu_v16 / qw4_nvfp4_moe_*_v16 opt into the same
// 64 KiB in the same uncaptured call; the cap is the minimum accepted value), and every vec16 launcher reads it.
void prewarm_gemv16_smem(void* stream) noexcept;
// Test-only: forget the armed caps (the function attribute itself stays set) / read the current device's armed cap.
void reset_gemv16_smem_cache_for_test() noexcept;
bool gemv16_smem_cap_cached(uint32_t* cap) noexcept;

// qw4_nvfp4_dequant_to_fp8_row (qw4_nvfp4_mma.cu): w [n, k/2] + s_block [n, k/16] (+ s_tensor[0] or tensor_scale)
// -> w_fp8 [n, k] E4M3 (16B aligned) + row_scale [n] F32. One warp per row; k % 64 == 0, w 8B aligned.
Status launch_nvfp4_dequant_to_fp8_row(void* stream, const uint8_t* w, const uint8_t* s_block, const float* s_tensor,
                                       float tensor_scale, uint32_t n, uint32_t k, uint8_t* w_fp8, float* row_scale);

Status launch_nvfp4_moe_gate_up(void* stream, const Qw4Nvfp4ExpertParams& p, uint32_t grid_y, const uint16_t* x,
                                const int32_t* ids, const int32_t* union_ids, const uint32_t* union_count,
                                const Nvfp4ExpertPtrs& w, uint16_t* h);

Status launch_nvfp4_moe_down(void* stream, const Qw4Nvfp4ExpertParams& p, uint32_t grid_y, const uint16_t* h,
                             const int32_t* ids, const uint16_t* weights, const int32_t* union_ids,
                             const uint32_t* union_count, const Nvfp4ExpertPtrs& w, uint16_t* y);

// ---- v0.9.0 vec16 exact kernels (qw4_nvfp4_exact.cu) ------------------------------------------------------------
inline constexpr uint32_t kNvfp4V16Threads = 256; // threads per block of every vec16 kernel
inline constexpr uint32_t kNvfp4V16Chunk   = 32;  // E2M1 elements per lane step (16 B weights + 2 scale bytes)

// Lanes cooperating on one output row. Depends ONLY on (n, k) (never on rows / alignment of x) => rows-exact.
//   k < 1024                                   : largest power of two <= k / 32 (2..16; k = 256 -> 8, k = 512 -> 16)
//   n <= 512 && k % 1024 == 0 && k >= 2048     : 32 * W, W = 2 (k < 4096), 4 (k < 8192), 8 (k >= 8192) warps / row
//                                                (every lane owns >= one full 32-element chunk)
//   otherwise                                  : 32 (one warp per row)
inline constexpr uint32_t nvfp4_v16_lanes(uint32_t n, uint32_t k) noexcept {
    const uint32_t chunks = k / kNvfp4V16Chunk;
    if (k < 1024u) {
        uint32_t l = 1u;
        while (l < 16u && l * 2u <= chunks) {
            l *= 2u;
        }
        return l;
    }
    if (n <= 512u && (k % 1024u) == 0u && k >= 2048u) {
        const uint32_t w = k >= 8192u ? 8u : (k >= 4096u ? 4u : 2u);
        return 32u * w;
    }
    return 32u;
}

inline constexpr uint32_t nvfp4_v16_rows_per_block(uint32_t n, uint32_t k) noexcept {
    return kNvfp4V16Threads / nvfp4_v16_lanes(n, k);
}

static_assert(nvfp4_v16_lanes(8192, 256) == 8 && nvfp4_v16_lanes(2048, 512) == 16, "sub-warp K = 256 / 512");
static_assert(nvfp4_v16_lanes(256, 8192) == 256 && nvfp4_v16_lanes(512, 2048) == 64, "small-N multi-warp");
static_assert(nvfp4_v16_lanes(4096, 2048) == 32 && nvfp4_v16_lanes(512, 1984) == 32, "one warp per row");
static_assert(nvfp4_v16_lanes(64, 64) == 2 && nvfp4_v16_lanes(64, 192) == 4, "small K");

// ---- v0.10.0 RO (output rows per lane group) selection ------------------------------------------------------------
// RO never changes a bit (each row keeps its v0.9.0 sequence); it only trades CTAs for weight streams per thread.
// Register-budget cap (nr = exact input-row count, or MAX_R for the MoE kernels; nm = weight matrices per output row):
//   nm = 1: nr = 1 -> 4 (8 acc + 8 x floats), nr = 2..4 -> 2 (<= 16 acc + 32 x floats), else 1
//   nm = 2: nr = 1..2 -> 2 (4 weight streams, <= 16 acc + 16 x floats), else 1
inline constexpr uint32_t kNvfp4V16RoMax       = 4;
inline constexpr uint32_t kNvfp4V16RoMinBlocks = 48; // GB10 SM count: never trade away a fully populated grid

inline constexpr uint32_t nvfp4_v16_ro_max(uint32_t nr, uint32_t nm) noexcept {
    if (nm == 1u) {
        return nr == 1u ? 4u : (nr <= 4u ? 2u : 1u);
    }
    return (nm == 2u && nr <= 2u) ? 2u : 1u;
}

// Blocks of one partition of n output rows at RO rows per lane group.
inline constexpr uint64_t nvfp4_v16_blocks(uint32_t n, uint32_t k, uint32_t ro) noexcept {
    const uint64_t rows = uint64_t(nvfp4_v16_rows_per_block(n, k)) * ro;
    return (uint64_t(n) + rows - 1u) / rows;
}

// Largest power-of-two RO <= ro_max whose grid (grid_y x sum of the partitions' blocks) keeps >= kNvfp4V16RoMinBlocks
// blocks, else 1 (small grids keep every SM busy). Pure host function of the launch shape.
inline constexpr uint32_t nvfp4_v16_pick_ro(const uint32_t* ns, uint32_t n_proj, uint32_t k, uint32_t grid_y,
                                            uint32_t ro_max) noexcept {
    for (uint32_t ro = ro_max; ro > 1u; ro >>= 1) {
        uint64_t blocks = 0u;
        for (uint32_t i = 0u; i < n_proj; ++i) {
            blocks += nvfp4_v16_blocks(ns[i], k, ro);
        }
        if (blocks * grid_y >= kNvfp4V16RoMinBlocks) {
            return ro;
        }
    }
    return 1u;
}

inline constexpr uint32_t nvfp4_v16_pick_ro(uint32_t n, uint32_t k, uint32_t grid_y, uint32_t ro_max) noexcept {
    const uint32_t ns[1] = {n};
    return nvfp4_v16_pick_ro(ns, 1u, k, grid_y, ro_max);
}

// Qwen4 decode table (R = 1 unless noted; MoE grid_y = R * top_k = 8):
inline constexpr uint32_t kNvfp4V16QkvNs[3] = {4096u, 512u, 512u};
static_assert(nvfp4_v16_ro_max(1, 1) == 4 && nvfp4_v16_ro_max(4, 1) == 2 && nvfp4_v16_ro_max(5, 1) == 1 &&
                  nvfp4_v16_ro_max(2, 2) == 2 && nvfp4_v16_ro_max(3, 2) == 1,
              "RO register-budget caps");
static_assert(nvfp4_v16_pick_ro(8192, 2048, 1, 4) == 4 && nvfp4_v16_pick_ro(4096, 2048, 1, 4) == 4 &&
                  nvfp4_v16_pick_ro(2048, 4096, 1, 4) == 4 && nvfp4_v16_pick_ro(256, 8192, 1, 4) == 4 &&
                  nvfp4_v16_pick_ro(8192, 256, 1, 4) == 4,
              "large single GEMVs: RO = 4 (>= 64 blocks)");
static_assert(nvfp4_v16_pick_ro(512, 2048, 1, 4) == 2 && nvfp4_v16_pick_ro(2048, 512, 1, 4) == 2 &&
                  nvfp4_v16_pick_ro(640, 2048, 1, 4) == 1,
              "small-N GEMVs: 64 blocks at RO = 2, 640 x 2048 stays RO = 1 (40 blocks at RO = 2)");
static_assert(nvfp4_v16_pick_ro(512, 2048, 1, nvfp4_v16_ro_max(1, 2)) == 2, "fused shared-expert SwiGLU: RO = 2");
static_assert(nvfp4_v16_pick_ro(kNvfp4V16QkvNs, 3, 2048, 1, 4) == 4, "QKV multi-GEMV: RO = 4 (192 blocks)");
static_assert(nvfp4_v16_pick_ro(512, 2048, 8, nvfp4_v16_ro_max(1, 2)) == 2 &&
                  nvfp4_v16_pick_ro(2048, 512, 8, nvfp4_v16_ro_max(1, 1)) == 4,
              "MoE R = 1: gate_up RO = 2, down RO = 4");
static_assert(nvfp4_v16_pick_ro(8192, 2048, 1, nvfp4_v16_ro_max(4, 1)) == 2, "R = 4 GEMV: RO = 2");

// One partition of qw4_nvfp4_gemv_v16 (passed by value inside Qw4Nvfp4V16GemvParams).
struct Qw4Nvfp4V16Proj {
    const uint8_t* w            = nullptr; // U8 [n, k / 2] (16-byte aligned)
    const uint8_t* s_block      = nullptr; // U8 [n, k / 16] (2-byte aligned)
    const float*   s_tensor     = nullptr; // F32 [1] or nullptr => tensor_scale
    void*          y            = nullptr; // BF16 | F32 [rows, y_stride]
    uint32_t       n            = 0;
    uint32_t       lanes        = 32;      // nvfp4_v16_lanes(n, k) (set by the launcher)
    uint32_t       blk_end      = 0;       // exclusive end of this partition's blocks (set by the launcher)
    uint32_t       y_stride     = 0;
    float          tensor_scale = 1.0f;
    uint32_t       _pad0        = 0;
};

// qw4_nvfp4_gemv_v16 (layout pinned: passed by value). rows 1..16 per launch. out_f32 / hc_fuse only with n_proj == 1.
struct Qw4Nvfp4V16GemvParams {
    Qw4Nvfp4V16Proj proj[kNvfp4MultiMaxProj];
    uint32_t        n_proj        = 1;
    uint32_t        k             = 0;
    uint32_t        rows          = 1;
    uint32_t        x_stride      = 0;
    uint32_t        out_f32       = 0;
    uint32_t        hc_fuse       = 0;
    uint32_t        hc_count      = 4;
    uint32_t        hc_row_stride = 0;
    uint32_t        inj_stride    = 0;
    uint32_t        v10_flags     = 0;     // kNvfp4V10* (host-side launch selection only)
};

// qw4_nvfp4_swiglu_v16 (layout pinned: passed by value). rows 1..16 per launch.
struct Qw4Nvfp4V16SwigluParams {
    const uint8_t* w_gate   = nullptr;
    const uint8_t* sb_gate  = nullptr;
    const float*   st_gate  = nullptr; // nullptr => ts_gate
    const uint8_t* w_up     = nullptr;
    const uint8_t* sb_up    = nullptr;
    const float*   st_up    = nullptr; // nullptr => ts_up
    uint16_t*      g        = nullptr;
    uint16_t*      u        = nullptr;
    uint16_t*      h        = nullptr;
    uint32_t       n        = 0;
    uint32_t       k        = 0;
    uint32_t       rows     = 1;
    uint32_t       lanes    = 32;      // set by the launcher
    uint32_t       x_stride = 0;
    uint32_t       g_stride = 0;
    uint32_t       u_stride = 0;
    uint32_t       h_stride = 0;
    float          ts_gate  = 1.0f;
    float          ts_up    = 1.0f;
    uint32_t       v10_flags = 0;      // kNvfp4V10* (host-side launch selection only)
    uint32_t       _pad0     = 0;
};

// Preconditions (validated by qw4_nvfp4_dispatch.cpp): vec16-aligned weights, rows 1..16, k % 64 == 0, x 4B aligned.
// v0.10.0 (`v10_flags`): RO = nvfp4_v16_pick_ro(.., nvfp4_v16_ro_max(rows, NM)) when kNvfp4V10Roofline (rows <= 4;
// MoE: MAX_R <= 4), else 1; rows == 1 (MoE: MAX_R == 1) with kNvfp4V10R1NoSmem launches with 0 dynamic SMEM.
Status launch_nvfp4_gemv_v16(void* stream, const Qw4Nvfp4V16GemvParams& p, const uint16_t* x, uint16_t* hc_x,
                             const uint16_t* hc_inj);
Status launch_nvfp4_swiglu_v16(void* stream, const Qw4Nvfp4V16SwigluParams& p, const uint16_t* x);
// Elementwise h = rA(rA(silu(g)) * u) (bit-identical to Qwen4Kernels::swiglu / qw4_swiglu), strides in elements.
Status launch_nvfp4_swiglu_ew(void* stream, const uint16_t* g, const uint16_t* u, uint16_t* h, uint32_t rows,
                              uint32_t n, uint32_t g_stride, uint32_t u_stride, uint32_t h_stride);
// vec16 routed experts (rows 1..8, same arguments as the legacy launchers; vec16-aligned expert weights).
Status launch_nvfp4_moe_gate_up_v16(void* stream, const Qw4Nvfp4ExpertParams& p, uint32_t grid_y, const uint16_t* x,
                                    const int32_t* ids, const int32_t* union_ids, const uint32_t* union_count,
                                    const Nvfp4ExpertPtrs& w, uint16_t* h);
Status launch_nvfp4_moe_down_v16(void* stream, const Qw4Nvfp4ExpertParams& p, uint32_t grid_y, const uint16_t* h,
                                 const int32_t* ids, const uint16_t* weights, const int32_t* union_ids,
                                 const uint32_t* union_count, const Nvfp4ExpertPtrs& w, uint16_t* y);

// Test-only (P14): force RO (1 / 2 / 4; 0 = automatic nvfp4_v16_pick_ro) for every later vec16 launch. Still clamped
// to nvfp4_v16_ro_max of the launch and ignored without kNvfp4V10Roofline (rollback always wins). Process-wide.
void set_v16_ro_override_for_test(uint32_t ro) noexcept;
// Test-only: geometry of the most recent vec16 launch (any family) in this process.
struct V16LaunchInfo {
    uint32_t ro       = 0; // output rows per lane group
    uint32_t nosmem   = 0; // 1: R = 1 no-SMEM path
    uint64_t dyn_smem = 0; // dynamic SMEM bytes requested
};
V16LaunchInfo v16_last_launch_for_test() noexcept;

bool device_supports_hw_fp4_mma() noexcept;

// Expert-grouping workspace layout (offsets in uint32 elements). P = rows * top_k token-expert pairs; the tile list
// has at most ceil(P / BM) + min(E, P) entries (each non-empty expert adds at most one partial tile).
struct Nvfp4WsLayout {
    uint64_t counts    = 0; // u32 [E]      pairs per expert
    uint64_t cursor    = 0; // u32 [E]      scatter cursors (contiguous with counts: one memset)
    uint64_t offsets   = 0; // u32 [E + 1]  exclusive prefix of counts
    uint64_t n_tiles   = 0; // u32 [1]
    uint64_t tile_e    = 0; // u32 [max_tiles] expert of tile t
    uint64_t tile_m0   = 0; // u32 [max_tiles] first group row of tile t
    uint64_t perm      = 0; // u32 [P]      pair indices grouped by expert
    uint64_t words     = 0; // total u32 words
    uint32_t max_tiles = 0;
};

inline constexpr uint64_t nvfp4_tile_bound(uint64_t P, uint32_t n_experts, uint32_t bm) noexcept {
    if (P == 0ull) {
        return 0ull;
    }
    const uint64_t a = uint64_t(n_experts) < P ? uint64_t(n_experts) : P;
    return a + (P - a) / bm;
}

inline Nvfp4WsLayout nvfp4_ws_layout(uint32_t rows, uint32_t top_k, uint32_t n_experts) noexcept {
    Nvfp4WsLayout  l{};
    const uint64_t P  = uint64_t(rows) * top_k;
    const uint32_t bm = nvfp4_moe_tile_m(rows);
    uint64_t       mt = nvfp4_tile_bound(P, n_experts, bm);
    if (rows > kNvfp4MoeBm4MaxRows) {
        const uint64_t mt4 = nvfp4_tile_bound(uint64_t(kNvfp4MoeBm4MaxRows) * top_k, n_experts, kNvfp4MoeTileM4);
        if (mt4 > mt) {
            mt = mt4;
        }
    }
    if (rows > kNvfp4MoeBm32MaxRows) {
        const uint64_t mt32 = nvfp4_tile_bound(uint64_t(kNvfp4MoeBm32MaxRows) * top_k, n_experts, kNvfp4MoeTileM32);
        if (mt32 > mt) {
            mt = mt32;
        }
    }
    l.max_tiles = static_cast<uint32_t>(mt > 0xFFFFFFFFull ? 0xFFFFFFFFull : mt);
    l.counts    = 0;
    l.cursor    = l.counts + n_experts;
    l.offsets   = l.cursor + n_experts;
    l.n_tiles   = l.offsets + n_experts + 1u;
    l.tile_e    = l.n_tiles + 1u;
    l.tile_m0   = l.tile_e + mt;
    l.perm      = l.tile_m0 + mt;
    l.words     = l.perm + P;
    return l;
}

// Routed experts, expert-grouped: count / scan / scatter + gate_up MMA + down MMA. Writes h [P, I] and
// y_experts [P, D] (pair p = r * top_k + slot); pairs with an invalid expert id get y = 0 (h untouched).
struct Nvfp4GroupLaunch {
    const uint16_t* x         = nullptr; // BF16 [rows, d_model] (dense)
    const int32_t*  ids       = nullptr; // I32 [rows, top_k]
    const uint16_t* weights   = nullptr; // BF16 [rows, top_k]
    Nvfp4ExpertPtrs w{};
    uint16_t*       h         = nullptr; // BF16 [P, I]
    // BF16 [P, D]. MUST NOT alias `x`: when rows > 32, top_k >= 2, and `hw_fp4_mma_enabled()`, `launch_nvfp4_moe_experts_mma`
    // temporarily stages pre-quantized `x` activations inside `[y, y + rows * D * 2 + rows * 4 + 15]` before `down` writes `y`.
    uint16_t*       y         = nullptr;
    void*           ws        = nullptr; // nvfp4_group_ws_bytes()
    uint32_t        rows      = 0;
    uint32_t        top_k     = 0;
    uint32_t        n_experts = 0;
    uint32_t        d_model    = 0;
    uint32_t        d_ff       = 0;
    bool            preserve_h = true; // when false, `h` may be quantized in-place for down projection
};
Status launch_nvfp4_moe_experts_mma(void* stream, const Nvfp4GroupLaunch& m);

// Diagnostic / property-test probe for SM121 hardware FP4/FP8 dequant vs scalar reference:
// `wpacks` is 16B-aligned uint4[n_pairs] (32 packed E2M1 nibbles each), `sb_pairs` is uint16_t[n_pairs] (2 E4M3FN
// bytes each). Writes `n_pairs * 32` BF16 values to `out_bf16`, and optionally scalar reference to `out_scalar_bf16`.
Status launch_nvfp4_dequant_probe(void* stream, const void* wpacks, const uint16_t* sb_pairs, uint32_t n_pairs,
                                  uint16_t* out_bf16, uint16_t* out_scalar_bf16);

// Diagnostic / property-test probe for SM121 hardware mxf4nvf4.block_scale.scale_vec::4X.m16n8k64 MMA:
// Runs `n_cases` single-warp executions of the instruction with raw per-lane fragments (`a_frags[n_cases*32*4]`,
// `b_frags[n_cases*32*2]`, `sa_regs[n_cases*32]`, `sb_regs[n_cases*32]`, optional `c_frags[n_cases*32*4]`) and writes
// `d_frags[n_cases*32*4]`. Returns Unsupported on < sm_120.
Status launch_nvfp4_mxf4_mma_probe(void* stream, uint32_t n_cases, const uint32_t* a_frags, const uint32_t* b_frags,
                                   const uint32_t* sa_regs, const uint32_t* sb_regs, const float* c_frags,
                                   float* d_frags);

} // namespace detail

} // namespace stator::qwen4::nvfp4
