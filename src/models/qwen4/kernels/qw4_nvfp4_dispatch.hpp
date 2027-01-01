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
//       v0.11.0 default: `qw4_nvfp4_moe_grouped_gemv_v16` (16-byte `__ldcs` E2M1 + 2-byte E4M3 pair per 32-element
//       chunk, cvt.rn.f16x2.{e2m1x2,e4m3x2} + mul.rn.f16x2 dequant, nvfp4_grouped_v16_lanes(K) lanes per output row,
//       swizzled dynamic BF16 activation SMEM <= 16 KiB). Rollback: STATOR_NO_V11_GROUPED_V16=1 -> the kernel above.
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
//   v0.11.0 (all re-read on every call, never cached; each restores the exact v0.10.0 behaviour when set):
//   * STATOR_NO_V11_B16_GEMV = ... disables the 9..16-row vec16 slicing: launch_nvfp4_gemv_v16 /
//     launch_nvfp4_swiglu_v16 run 9..16 rows as ONE `<16, false>` launch instead of <= 8-row `<8, true>` passes
//     (32 KiB staging at K = 2048 instead of 64 KiB). Output BITWISE identical either way (rows-exact sequence).
//   * STATOR_NO_V11_GROUPED_V16 = ... disables (a) the vec16 grouped Warp-GEMV `qw4_nvfp4_moe_grouped_gemv_v16`
//     (rows <= 32 tile_m = 4 path of nvfp4_moe_mma; else the v0.6 / v0.10 `qw4_nvfp4_moe_grouped_gemv`), and (b) the
//     nvfp4_moe_mma small-row shared-expert shortcuts: rows <= 16 with NVFP4_G16 shared gate AND up => ONE
//     nvfp4_swiglu_gemv_exact (BITWISE == the gemv + gemv + swiglu it replaces), rows <= 8 => router + shared scalar
//     gate via bf16_gemv_pair under exactly the nvfp4_moe_exact predicate (logits BITWISE == the exact path).
//   * STATOR_NO_V11_R1_MOE_TUNING = ... disables (a) the rows == 1 union skip of nvfp4_moe_exact (vec16 routed experts
//     index the top_k selected slots directly; BITWISE identical) and (b) L = 8 (instead of 16) lanes per output row
//     for the vec16 routed-expert DOWN projection when d_ff / 32 == 16 and d_model >= 1024 (applied for EVERY row
//     count, so G0 holds; a different, equally accurate reduction tree than L = 16).
//   * STATOR_NO_V11_W4A8_FAST = ... W4A8 MoE MMA B quantisation uses rel_q = mul.rn(fdiv.rn(s_q, smax), 64)
//     (v0.10.0) instead of rel_q = mul.rn(s_q, mul.rn(rcp.rn(smax), 64)) (no per-half division).
//   v0.12.0 (all re-read on every call via std::getenv, never cached):
//   * STATOR_NO_V12_B16_SINGLE_READ = ... disables the single-weight-read 9..16-row vec16 kernels
//     (`qw4_nvfp4_gemv_v16_b16` / `qw4_nvfp4_swiglu_v16_b16`): launch_nvfp4_gemv_v16 / launch_nvfp4_swiglu_v16 then run
//     the v0.11.0 launcher verbatim (8-row `<8, true>` passes, or ONE `<16, false>` launch with STATOR_NO_V11_B16_GEMV).
//     With the flag unset, every projection with L = nvfp4_v16_lanes(n, k) <= 64 takes the single-read kernel
//     regardless of STATOR_NO_V11_B16_GEMV (L >= 128 projections keep the v0.11.0 path). Chunk-tiled activation
//     staging (<= 32 KiB: L <= 32 -> R rows x 32 chunks, L = 64 -> two 8-row halves x 64 chunks with the lane's
//     weight chunk held in registers), no opt-in. Same per-row sequence => BITWISE identical in every combination.
//   * STATOR_NO_V12_MOE_GU_L32 = ... the vec16 routed gate_up uses nvfp4_v16_lanes(d_ff, d_model) (64 at the Qwen4
//     I = 512 / D = 2048) instead of nvfp4_v16_moe_gate_up_lanes (32: two chunks per lane, warp-shuffle reduction only).
//     Chosen per launch from (d_ff, d_model, flag) only => R = 1 == R = 2..8 BITWISE either way; a different, equally
//     accurate reduction tree than L = 64.
//   * STATOR_NO_V12_BF16_GEMV_FAST = ... Qwen4Kernels::bf16_gemv (non-small-N branch) runs the v0.3 `qw4_bf16_gemv_r1` /
//     `qw4_bf16_gemv<R>` kernels instead of `qw4_bf16_gemv_fast<R>` (4-deep `__ldcs` 16-byte weight prefetch issued
//     before the activation staging). Identical lane -> chunk mapping and fmaf order => BITWISE identical.
//   v0.17.0 MoE W4A8 BM = 64 prefill (rows > 1024; all re-read on every launch via std::getenv, never cached; output
//   BITWISE identical in every combination: same per-(row, 64-k) quantisation and k accumulation order):
//   * STATOR_NO_V17_MOE_DOWN_ARES = ... the down projection with d_ff == 512 runs one BN = 128 N-block per CTA
//     (`qw4_nvfp4_moe_mma_w4a8_bm64<down>` / the raw ring below) instead of `qw4_nvfp4_moe_mma_w4a8_down_ares_bm64`
//     (E4M3 A tile resident in 32 KiB XOR-swizzled SMEM, 4 N-blocks per CTA, B prefetch across N-blocks).
//   * STATOR_NO_V17_MOE_RAW_RING = ... gate_up (and down when DOWN_ARES is off or d_ff != 512) keep the v0.10.0
//     1-tile register prefetch of the raw B operand instead of `qw4_nvfp4_moe_mma_w4a8_ring_bm64` (3-stage cp.async
//     ring of raw NVFP4 nibbles + block scales, 13.5 KiB). The ring also needs 4-byte aligned block scales.
//   v0.18.0 vec16 V2 exact decode / verify kernels (R = 1..4, L = lanes per output row <= 32; both flags re-read via
//   std::getenv on EVERY launch, never cached; output BITWISE identical with the flag set or unset, for every R).
//   Spelling differs from the flags above: set && != "0" disables (unset / "0" => V2; "1", "yes", "false", "" ... =>
//   rollback):
//   * STATOR_NO_V18_NVFP4_GEMV_V2 = ... launch_nvfp4_gemv_v16 (nvfp4_gemv_exact / nvfp4_gemv_multi_exact) keeps the
//     v0.9.0 `qw4_nvfp4_gemv_v16<R, true>` for rows 1..4 instead of `qw4_nvfp4_gemv_v18<R>`.
//   * STATOR_NO_V18_MOE_EXACT_V2 = ... launch_nvfp4_moe_{gate_up,down}_v16 keep `qw4_nvfp4_moe_{gate_up,down}_v16<R>`
//     for rows 1..4 instead of `qw4_nvfp4_moe_{gate_up,down}_v18<R>`.
//   V2 changes only WHEN / HOW the identical values are loaded and how many output rows a lane group owns, never the
//   per-row arithmetic: lane slot li of an L-lane group still owns chunks li, li + L, ... (ascending), acc0 / acc1
//   fmaf chains over chunk elements 0..15 / 16..31, v = __fadd_rn(acc0, acc1), L-lane tree with partner offsets
//   L/2..1 (`__shfl_down_sync`: at li == 0, the only storing lane, every step adds exactly the operands of the v0.9.0
//   xor butterfly), then the unchanged epilogue roundings (rA(s_t * v); MoE: rA / silu / rA * u; rA(rA(s_d v) * w)).
//   No bf16 intermediate is introduced: activations are BF16 -> FP32 exact widenings, weights are exact FP16 -> FP32
//   products, and the only BF16 roundings are the contract's epilogue ones (identical code). Hence row t of an R-row
//   call == the 1-row call (G0) and V2 == rollback, bit for bit. What V2 changes (sm_121a, IEEE-strict, no .ftz):
//     - N = nvfp4_v18_*_n output rows per lane group (GEMV: 2; down: 2 for R <= 2, 1 for R = 3, 4; gate_up: 2 for
//       R = 1, 1 for R = 2..4, so every kernel stays <= 128 registers with LOCAL: 0): each activation quarter is read
//       ONCE per lane and applied to every (matrix, row); with N = 2 half the v0.9.0 activation reads / blocks.
//     - the first weight chunk + block-scale word of every (matrix, row) is issued BEFORE the routing-meta / staging
//       barriers (register prefetch stays in flight across bar.sync), so the DRAM latency overlaps the block prologue.
//     - GEMV: no `s_xoff` SMEM table + __syncthreads (row offsets a * x_stride live in registers), no `s_red` array.
//     - block scales: one 4-byte `__ldcs` per lane per two passes (E4M3 pairs of two chunks) + a width-L
//       `__shfl_sync` instead of one 2-byte load per pass (needs 4-byte aligned s_block; else the rollback kernel).
//   Eligibility (host, per launch): rows <= 4, nvfp4_v18_lanes_ok(L) (2 <= L <= 32) and 4-byte aligned block scales;
//   multi-GEMV partitions that are not eligible (e.g. L = 64 k / v projections) run in a second, v0.9.0 launch.
//   v0.19.0 rows 5..6 (c = 1 MTP verify at K = 4, 5; same spelling as the v0.18.0 flags, re-read on EVERY launch):
//   * STATOR_NO_V19_R56_V18_EXACT = ... rows 5..6 keep the v0.9.0 `<8, false>` kernels (`qw4_nvfp4_gemv_v16<8, false>`,
//     `qw4_nvfp4_swiglu_v16<8, false>`, `qw4_nvfp4_moe_{gate_up,down}_v16<8>`) instead of the V2 kernels
//     `qw4_nvfp4_gemv_v18<5 | 6>` (N = 1, x-outer), `qw4_nvfp4_moe_{gate_up,down}_v18<5 | 6>` (N = 1, x-outer) and the
//     zero-predicate `qw4_nvfp4_{gemv,swiglu}_v16<5 | 6, true>` (non-V2 partitions / dense SwiGLU). The V2 rows 5..6
//     kernels additionally require the matching v0.18.0 flag to be on. Per-row sequences are unchanged (x-outer feeds
//     every (matrix, row, activation row) chain the identical fmaf sequence; `<R, true>` == `<8, false>` restricted to
//     R active rows), so the flag is BITWISE neutral for every R, and G0 / T = 0 spec parity hold either way.
//   v0.20 rows 7..8 (c = 1 MTP verify at K = 6, 7; same spelling as the v0.18.0 flags, re-read on EVERY launch):
//   * STATOR_NO_V20_R78_V18_EXACT = ... rows 7..8 keep the v0.9.0 `<8, false>` kernels instead of the V2 kernels
//     `qw4_nvfp4_gemv_v18<7 | 8>` (N = 1, x-outer), `qw4_nvfp4_moe_{gate_up,down}_v18<7 | 8>` (N = 1, the v0.19.0
//     half-quarter body with __shared__ expert bases) and the zero-predicate `qw4_nvfp4_{gemv,swiglu}_v16<7 | 8, true>`
//     (non-V2 partitions / dense SwiGLU). Independent of STATOR_NO_V19_R56_V18_EXACT (each flag owns its rows); the V2
//     rows 7..8 kernels additionally require the matching v0.18.0 flag to be on. Same per-row sequences => BITWISE
//     neutral for every R; G0 / T = 0 spec parity hold either way. The V2 rows 7..8 kernels stage at most
//     kNvfp4V20DynSmemMax (46 KiB) of activations (static + dynamic SMEM <= 48 KiB, no opt-in); larger R * k * 2 read
//     activations from global memory (kQw4V16XGlb: the same values, so the same bits).
//   v0.22.0 native sm_121a mxf4nvf4 MoE (rows > 1024; both flags re-read via std::getenv on EVERY launch, never
//   cached in a static; NOT bitwise neutral: a different, more accurate activation quantisation than W4A8):
//   * STATOR_NO_V22_MXF4_MOE (v0.18.0 spelling: set && != "0" disables, i.e. unset / "0" => V22; "1", "yes", "true",
//     "on", "", "false", "2" ... => rollback) = ... launch_nvfp4_moe_experts_mma keeps the v0.20.0 W4A8 V2 path
//     (ring_bm64_v2 + down_ares_bm64, or whatever the v0.10 / v0.17 / v0.20 flags select) instead of the V22 path:
//       (A1) `qw4_nvfp4_mxf4_quant_rows_v22<T>` quantises x [rows, D] ONCE per token row into T residual terms of
//            packed E2M1 + UE4M3 block-16 scales + one FP32 power-of-2 row scale (staged at align16(y), like V2);
//       (B1) `qw4_nvfp4_moe_mma_fp4_ring_bm64_v22<gate_up, T>`: BM = 64, 2 (M) x 4 (N) warps, 3-stage cp.async ring of
//            the pre-quantised A + the RAW NVFP4_G16 weights (zero weight conversion), one barrier per k-tile, native
//            `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64` (block scales applied in hardware),
//            SwiGLU epilogue -> h [P, I];
//       (A2) the same quantiser on h [P, I] IN PLACE (row p's record stays inside row p's own 2 * I bytes);
//       (B2) T <= 2: `qw4_nvfp4_moe_mma_fp4_down_ares_bm64_v22<T>` (64 x 512 quantised A tile resident in SMEM across
//            n_group = 8 BN = 128 N-blocks, cp.async B ring crossing N-block boundaries, one barrier per k-tile);
//            T == 3: `qw4_nvfp4_moe_mma_fp4_ring_bm64_v22<down, 3>`. Weighted epilogue -> y [P, D].
//     Eligibility (else the W4A8 path runs exactly as in v0.21.0): flag unset, !hw_fp4_mma_enabled(), W4A8 MoE
//     enabled (STATOR_NO_V10_MOE_W4A8 unset), sm_120+, BM = 64 tiles (rows > 1024), d_ff == 512, d_model % 64 == 0,
//     preserve_h == false (nvfp4_moe_mma always passes false), 16-byte aligned weights / h, 4-byte aligned gate / up /
//     down block scales, and the x staging area fits in y disjoint from x and h.
//   * STATOR_V22_MXF4_TERMS = "1" | "2" | "3" selects T (activation residual terms; MMAs per k-tile = T). Exactly the
//     single characters '1', '2', '3' select 1 / 2 / 3; unset, empty or ANY other value ("0", "4", "12", " 1", "x")
//     selects the default 2.
//
// nvfp4_moe_mma calling convention (identical to prefill::prefill_moe_layer):
//
//     Status e;
//     if (!nvfp4::nvfp4_moe_mma(k, *stream, a, group_ws, &e)) {   // false => NOT handled
//         if (!e.ok()) return e;                                  // invalid arguments / CUDA failure
//         Q4_TRY(nvfp4::nvfp4_moe_exact_chunked(k, *stream, a));  // exact fallback (8-row slices)
//     }
//
//   * `false` + OK: disabled by env, rows < a.mma_min_rows (default 8), unsupported shape (D / I not multiples of
//     64, I_s not a multiple of 8) or alignment, grid limits. NOTHING caller-visible (out, hc_x) was written.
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
inline constexpr uint32_t    kMmaMinRowsB4          = 4;                                 // Wave 12 opt-in batched-decode minimum
inline constexpr const char* kMoeMmaB4EnableEnv     = "STATOR_Q4_W12_MOE_MMA_B4";        // Wave 12 opt-in (default off)
inline constexpr const char* kMmaDisableEnv         = "STATOR_NO_V03_NVFP4_MMA";         // rollback flag
inline constexpr const char* kGroupedGemvDisableEnv = "STATOR_NO_V06_MOE_GROUPED_GEMV";    // grouped Warp-GEMV rollback
inline constexpr const char* kHwFp4MmaEnableEnv     = "STATOR_V07_HW_FP4_MMA";           // SM121 mxf4nvf4 MMA opt-in
inline constexpr const char* kHwFp4MmaDisableEnv    = "STATOR_NO_V07_HW_FP4_MMA";        // SM121 mxf4nvf4 MMA disable override
inline constexpr const char* kVec16DisableEnv       = "STATOR_NO_V09_NVFP4_VEC16";       // v0.9.0 vec16 exact rollback
inline constexpr uint32_t    kNvfp4MultiMaxProj     = 4;                                 // nvfp4_gemv_multi_exact max projections
inline constexpr const char* kB16GemvDisableEnv     = "STATOR_NO_V11_B16_GEMV";          // v0.11.0 9..16-row slicing
inline constexpr const char* kGroupedV16DisableEnv  = "STATOR_NO_V11_GROUPED_V16";       // v0.11.0 grouped vec16 + MMA sh
inline constexpr const char* kR1MoeTuningDisableEnv = "STATOR_NO_V11_R1_MOE_TUNING";     // v0.11.0 union skip + down L=8
inline constexpr const char* kW4a8FastDisableEnv    = "STATOR_NO_V11_W4A8_FAST";         // v0.11.0 W4A8 rcp scaling
inline constexpr uint32_t    kNvfp4V16SliceRows     = 8;                                 // v0.11.0 rows per vec16 pass
inline constexpr const char* kB16SingleReadDisableEnv = "STATOR_NO_V12_B16_SINGLE_READ";  // v0.12.0 1-read 9..16 rows
inline constexpr const char* kMoeGuL32DisableEnv      = "STATOR_NO_V12_MOE_GU_L32";       // v0.12.0 routed gate_up L=32
inline constexpr const char* kBf16GemvFastDisableEnv  = "STATOR_NO_V12_BF16_GEMV_FAST";   // v0.12.0 BF16 GEMV prefetch
inline constexpr const char* kDenseFp8CacheDisableEnv = "STATOR_NO_V16_DENSE_FP8_CACHE";  // v0.16.0 startup FP8 dense cache
inline constexpr const char* kMoeDownAresDisableEnv   = "STATOR_NO_V17_MOE_DOWN_ARES";    // v0.17.0 W4A8 down A-resident
inline constexpr const char* kMoeRawRingDisableEnv    = "STATOR_NO_V17_MOE_RAW_RING";     // v0.17.0 W4A8 raw B cp.async ring
inline constexpr const char* kNvfp4GemvV2DisableEnv   = "STATOR_NO_V18_NVFP4_GEMV_V2";    // v0.18.0 V2 exact GEMV R<=4
inline constexpr const char* kMoeExactV2DisableEnv    = "STATOR_NO_V18_MOE_EXACT_V2";     // v0.18.0 V2 routed experts R<=4
inline constexpr const char* kR56V18ExactDisableEnv   = "STATOR_NO_V19_R56_V18_EXACT";    // v0.19.0 V2 / exact-R rows 5..6
inline constexpr const char* kR78V18ExactDisableEnv   = "STATOR_NO_V20_R78_V18_EXACT";    // v0.20 V2 / exact-R rows 7..8
inline constexpr const char* kV22Mxf4MoeDisableEnv    = "STATOR_NO_V22_MXF4_MOE";         // v0.22 mxf4nvf4 MoE rollback
inline constexpr const char* kV22Mxf4TermsEnv         = "STATOR_V22_MXF4_TERMS";          // v0.22 activation terms 1..3
inline constexpr uint32_t    kV22Mxf4DefaultTerms     = 2;
inline constexpr uint32_t    kV22Mxf4MaxTerms         = 3;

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

// v0.11.0 rollback flags (see the header comment). Each re-reads its environment variable on every call.
bool b16_gemv_enabled() noexcept;     // !STATOR_NO_V11_B16_GEMV
bool grouped_v16_enabled() noexcept;  // !STATOR_NO_V11_GROUPED_V16
bool r1_moe_tuning_enabled() noexcept; // !STATOR_NO_V11_R1_MOE_TUNING
bool w4a8_fast_enabled() noexcept;    // !STATOR_NO_V11_W4A8_FAST

// v0.12.0 rollback flags (see the header comment). Each re-reads its environment variable on every call.
bool b16_single_read_enabled() noexcept; // !STATOR_NO_V12_B16_SINGLE_READ
bool moe_gu_l32_enabled() noexcept;      // !STATOR_NO_V12_MOE_GU_L32
bool bf16_gemv_fast_enabled() noexcept;  // !STATOR_NO_V12_BF16_GEMV_FAST
bool dense_fp8_cache_enabled() noexcept; // !STATOR_NO_V16_DENSE_FP8_CACHE

// v0.17.0 rollback flags (see the header comment). Each re-reads its environment variable on every call.
bool moe_down_ares_enabled() noexcept; // !STATOR_NO_V17_MOE_DOWN_ARES
bool moe_raw_ring_enabled() noexcept;  // !STATOR_NO_V17_MOE_RAW_RING

// v0.18.0 rollback flags (see the header comment). Each re-reads its environment variable on every call; set && != "0"
// disables.
bool nvfp4_gemv_v2_enabled() noexcept; // !STATOR_NO_V18_NVFP4_GEMV_V2
bool moe_exact_v2_enabled() noexcept;  // !STATOR_NO_V18_MOE_EXACT_V2
// v0.19.0 rollback flag (same spelling as the v0.18.0 flags: set && != "0" disables; re-read on every call).
bool r56_v18_exact_enabled() noexcept; // !STATOR_NO_V19_R56_V18_EXACT
// v0.20 rollback flag (same spelling as the v0.18.0 flags: set && != "0" disables; re-read on every call).
bool r78_v18_exact_enabled() noexcept; // !STATOR_NO_V20_R78_V18_EXACT
// v0.22.0 native mxf4nvf4 MoE (see the header comment). Both re-read their environment variable on EVERY call (never
// cached in a static). v22_mxf4_moe_enabled: STATOR_NO_V22_MXF4_MOE unset or "0" => true; any other value (including
// "" / "false" / "no") => false. v22_mxf4_terms: STATOR_V22_MXF4_TERMS exactly "1" / "2" / "3" => 1 / 2 / 3, anything
// else (unset, "", "0", "4", "12", ...) => kV22Mxf4DefaultTerms (2).
bool     v22_mxf4_moe_enabled() noexcept;
uint32_t v22_mxf4_terms() noexcept;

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
    // v0.16 P3b: optional fused hw.up + hc_mix epilogue forwarded to fp8row_gemm_mma.
    bool       hc_mix_fuse    = false;
    BufferView hc_mix_normed;
    BufferView hc_mix_out;
    uint32_t   hc_mix_d_model = 0;
    uint32_t   hc_mix_count   = 0;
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
    // v0.16.0 startup dense FP8 cache (trailing, optional).
    BufferView sh_gate_fp8_w, sh_gate_fp8_scale;
    BufferView sh_up_fp8_w,   sh_up_fp8_scale;
    BufferView sh_down_fp8_w, sh_down_fp8_scale;
    // v0.21.0: hc_fuse only — skip dead `out` store in combine when Prompt / BatchDecode caller never reads `out`.
    bool       y_discard = false;
    // SoloSpec block-shared MoE: caller pre-populated ids / weights / union_ids / union_count.
    bool       skip_route = false;
    // Wave 12: fewest rows nvfp4_moe_mma accepts, clamped to [kMmaMinRowsB4, kMmaMinRows]. Only batched decode lowers it
    // (STATOR_Q4_W12_MOE_MMA_B4=1 and !strict_rows_exact); the grouped kernels are not rows-exact.
    uint32_t   mma_min_rows = kMmaMinRows;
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

// qw4_nvfp4_moe_gate_up / qw4_nvfp4_moe_down.
struct Qw4Nvfp4ExpertParams {
    uint32_t rows;
    uint32_t top_k;
    uint32_t d_model;        // % 64 == 0
    uint32_t d_ff;           // % 64 == 0
    uint32_t x_stride;       // elements between rows of x (gate_up input)
    uint32_t n_experts;
    uint32_t _pad0;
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

// v0.11.0 lanes per output row of the vec16 routed-expert DOWN projection (n = d_model, k = d_ff). `tuned`
// (= r1_moe_tuning_enabled(), host-read per launch, never per row count => rows-exact): 16 chunks (k = 512) and
// n >= 1024 => 8 lanes (two chunks per lane: the second `__ldcs` overlaps the first chunk's FMAs), else
// nvfp4_v16_lanes(n, k). Only the routed-expert down launcher uses it (the shared-expert GEMV keeps nvfp4_v16_lanes).
inline constexpr uint32_t nvfp4_v16_moe_down_lanes(uint32_t n, uint32_t k, bool tuned) noexcept {
    const uint32_t l = nvfp4_v16_lanes(n, k);
    return (tuned && (k / kNvfp4V16Chunk) == 16u && n >= 1024u && l == 16u) ? 8u : l;
}

static_assert(nvfp4_v16_moe_down_lanes(2048, 512, true) == 8 && nvfp4_v16_moe_down_lanes(2048, 512, false) == 16,
              "Qwen4 routed down (D = 2048, I = 512): 8 lanes tuned, 16 lanes rollback");
static_assert(nvfp4_v16_moe_down_lanes(512, 512, true) == 16 && nvfp4_v16_moe_down_lanes(256, 256, true) == 8 &&
                  nvfp4_v16_moe_down_lanes(4096, 2048, true) == 32,
              "down tuning only for 16-chunk rows with n >= 1024");

// v0.12.0 lanes per output row of the vec16 routed-expert GATE_UP projection (n = d_ff, k = d_model). `tuned`
// (= moe_gu_l32_enabled(), host-read per launch, never per row count => rows-exact): the Qwen4 I = 512 / D = 2048
// shape (nvfp4_v16_lanes = 64: 2 warps per row, one chunk per lane, cross-warp SMEM reduction) => 32 lanes (two
// chunks per lane: the second `__ldcs` overlaps the first chunk's FMAs; warp-shuffle-only reduction), else
// nvfp4_v16_lanes(n, k).
inline constexpr uint32_t nvfp4_v16_moe_gate_up_lanes(uint32_t d_ff, uint32_t d_model, bool tuned) noexcept {
    const uint32_t l = nvfp4_v16_lanes(d_ff, d_model);
    return (tuned && d_ff == 512u && d_model == 2048u && l == 64u) ? 32u : l;
}

static_assert(nvfp4_v16_moe_gate_up_lanes(512, 2048, true) == 32 && nvfp4_v16_moe_gate_up_lanes(512, 2048, false) == 64,
              "Qwen4 routed gate_up (I = 512, D = 2048): 32 lanes tuned, 64 lanes rollback");
static_assert(nvfp4_v16_moe_gate_up_lanes(256, 256, true) == 8 && nvfp4_v16_moe_gate_up_lanes(512, 4096, true) == 128 &&
                  nvfp4_v16_moe_gate_up_lanes(1024, 2048, true) == 32,
              "gate_up tuning only for the I = 512 / D = 2048 shape");

// v0.18.0 vec16 V2 exact kernels (qw4_nvfp4_gemv_v18<R>, qw4_nvfp4_moe_{gate_up,down}_v18<R>, R = 1..4). N = output
// rows per L-lane group (constants: the device code reads these variables, never a host function), so one 256-thread
// block covers nvfp4_v18_rows_per_block(L, N) = (256 / L) * N output rows. N is a per-kernel constant and never changes
// the per-row sequence (G0 / V2 == rollback hold for every N).
inline constexpr uint32_t kNvfp4V18MaxRows      = 4; // V2 serves rows 1..4 (rows 5..16 keep the v0.9 - v0.12 kernels)
inline constexpr uint32_t kNvfp4V18MaxLanes     = 32;
inline constexpr uint32_t kNvfp4V18GemvN        = 2; // qw4_nvfp4_gemv_v18
// N = 1 wherever N = 2 spilled to the local stack under the 128-register budget of __launch_bounds__(256, 2)
// (ptxas 13.0.88 sm_121a: gate_up_v18<2> STACK:16, down_v18<3> STACK:8, down_v18<4> STACK:24).
inline constexpr uint32_t kNvfp4V18DownNSmall   = 2; // qw4_nvfp4_moe_down_v18<1 | 2>
inline constexpr uint32_t kNvfp4V18DownNLarge   = 1; // qw4_nvfp4_moe_down_v18<3 | 4>
inline constexpr uint32_t kNvfp4V18GateUpNSmall = 2; // qw4_nvfp4_moe_gate_up_v18<1>
inline constexpr uint32_t kNvfp4V18GateUpNLarge = 1; // qw4_nvfp4_moe_gate_up_v18<2 | 3 | 4>

// V2 needs L even (two chunks per block-scale word) and L <= 32 (warp-shuffle-only reduction).
inline constexpr bool nvfp4_v18_lanes_ok(uint32_t lanes) noexcept {
    return lanes >= 2u && lanes <= kNvfp4V18MaxLanes && (lanes & (lanes - 1u)) == 0u;
}

// Host grid sizing; the kernels select the same constants with the same predicates (MAX_R <= 1 / <= 2), and the
// static_asserts in qw4_nvfp4_exact.cu pin the two together.
inline constexpr uint32_t nvfp4_v18_gate_up_n(uint32_t rows) noexcept {
    return rows <= 1u ? kNvfp4V18GateUpNSmall : kNvfp4V18GateUpNLarge;
}

inline constexpr uint32_t nvfp4_v18_down_n(uint32_t rows) noexcept {
    return rows <= 2u ? kNvfp4V18DownNSmall : kNvfp4V18DownNLarge;
}

inline constexpr uint32_t nvfp4_v18_rows_per_block(uint32_t lanes, uint32_t n_per_group) noexcept {
    return (kNvfp4V16Threads / lanes) * n_per_group;
}

static_assert(nvfp4_v18_lanes_ok(2) && nvfp4_v18_lanes_ok(8) && nvfp4_v18_lanes_ok(32) && !nvfp4_v18_lanes_ok(1) &&
                  !nvfp4_v18_lanes_ok(64) && !nvfp4_v18_lanes_ok(256),
              "V2: 2..32 lanes per output row");
static_assert(nvfp4_v18_rows_per_block(32, kNvfp4V18GemvN) == 16 &&
                  nvfp4_v18_rows_per_block(8, nvfp4_v18_down_n(2)) == 64 &&
                  nvfp4_v18_rows_per_block(8, nvfp4_v18_down_n(3)) == 32 && nvfp4_v18_gate_up_n(1) == 2 &&
                  nvfp4_v18_gate_up_n(2) == 1 && nvfp4_v18_down_n(4) == 1,
              "V2 block geometry (Qwen4: GEMV L = 32 -> 16 rows / block, routed down L = 8 -> 64 | 32 rows / block)");

// v0.19.0 (STATOR_NO_V19_R56_V18_EXACT rollback): the V2 kernels also serve rows 5..6 (c = 1 MTP verify at K = 4, 5),
// so R = 5, 6 never take the v0.9.0 `<8, false>` kernels. Register budget (__launch_bounds__(256, 2) => <= 128):
// every rows-5..6 instantiation runs N = 1 output row per lane group and the activation-outer (x-outer) loop order,
// so the live set is NM * 8 dequantized weights + 8 activations + 2 * NM * R accumulators (gate_up<6>: 16 + 8 + 24)
// instead of R * 8 activations (all accumulator / pipe arrays are indexed by unrolled compile-time constants only).
// Rows 1..4 keep the v0.18.0 constants / loop orders (identical codegen). Rows 7..8 keep the v0.9.0 kernels.
inline constexpr uint32_t kNvfp4V19MaxRows     = 6; // V2 serves rows 1..6 when STATOR_NO_V19_R56_V18_EXACT is unset
inline constexpr uint32_t kNvfp4V19GemvNLarge  = 1; // qw4_nvfp4_gemv_v18<5 | 6>
static_assert(kNvfp4V19MaxRows > kNvfp4V18MaxRows && kNvfp4V19MaxRows <= 8u, "v0.19.0 V2 rows 5..6 within QW4_MAX_ROWS");

// Rows served by the V2 kernels for a given state of the v0.19.0 flag.
inline constexpr uint32_t nvfp4_v18_max_rows(bool r56) noexcept {
    return r56 ? kNvfp4V19MaxRows : kNvfp4V18MaxRows;
}

// GEMV output rows per lane group (the kernel selects the same constant with the same predicate NR <= 4).
inline constexpr uint32_t nvfp4_v18_gemv_n(uint32_t rows) noexcept {
    return rows <= kNvfp4V18MaxRows ? kNvfp4V18GemvN : kNvfp4V19GemvNLarge;
}

static_assert(nvfp4_v18_gemv_n(4) == kNvfp4V18GemvN && nvfp4_v18_gemv_n(5) == 1 && nvfp4_v18_gemv_n(6) == 1 &&
                  nvfp4_v18_gate_up_n(5) == 1 && nvfp4_v18_gate_up_n(6) == 1 && nvfp4_v18_down_n(5) == 1 &&
                  nvfp4_v18_down_n(6) == 1 && nvfp4_v18_max_rows(false) == 4 && nvfp4_v18_max_rows(true) == 6,
              "v0.19.0 V2 rows 5..6 geometry: N = 1 everywhere (GEMV L = 32 -> 8 rows / block)");
static_assert(nvfp4_v18_rows_per_block(32, nvfp4_v18_gemv_n(6)) == 8 &&
                  nvfp4_v18_rows_per_block(8, nvfp4_v18_down_n(6)) == 32 &&
                  nvfp4_v18_rows_per_block(32, nvfp4_v18_gate_up_n(5)) == 8,
              "v0.19.0 V2 rows 5..6 rows per block");

// v0.20 (STATOR_NO_V20_R78_V18_EXACT rollback): the V2 kernels also serve rows 7..8 (c = 1 MTP verify at K = 6, 7),
// so R = 7, 8 never take the v0.9.0 `<8, false>` kernels. Same register discipline as rows 5..6 (N = 1, x-outer GEMV:
// 8 dequantized weights + 8 activations + 2 R accumulators; routed experts: the v0.19.0 half-quarter body, 4 + 4 floats
// + 2 NM R accumulators, gate_up<8>: 32), every register array indexed by unrolled compile-time constants only.
inline constexpr uint32_t kNvfp4V20MaxRows = 8; // V2 serves rows 1..8 when both rollback flags are unset
static_assert(kNvfp4V20MaxRows > kNvfp4V19MaxRows && kNvfp4V20MaxRows == 8u, "v0.20 V2 rows 7..8 == QW4_MAX_ROWS");
// v0.20 SMEM budget of the V2 rows 7..8 kernels: dynamic activation staging is capped at 46 KiB (static SMEM of
// qw4_nvfp4_{gemv,moe_gate_up,moe_down}_v18 is a few hundred bytes), so static + dynamic <= 48 KiB = 49,152 B and no
// opt-in is ever needed. Larger R * k * 2 fall back to global activation reads (kQw4V16XGlb): BITWISE the same values.
inline constexpr uint32_t kNvfp4V20DynSmemMax = 47104;
static_assert(kNvfp4V20DynSmemMax + 2048u <= 49152u && kNvfp4V20DynSmemMax >= 32768u,
              "v0.20 rows 7..8: dynamic staging + static SMEM within 48 KiB, never below the no-opt-in 32 KiB");
// Opt-in cap handed to the V2 launchers for `rows` (rows 7..8 clamp to kNvfp4V20DynSmemMax; rows 1..6 unchanged).
inline constexpr uint32_t nvfp4_v2_smem_cap(uint32_t rows, uint32_t cap) noexcept {
    return (rows > kNvfp4V19MaxRows && cap > kNvfp4V20DynSmemMax) ? kNvfp4V20DynSmemMax : cap;
}
static_assert(nvfp4_v2_smem_cap(8, 65536) == kNvfp4V20DynSmemMax && nvfp4_v2_smem_cap(6, 65536) == 65536 &&
                  nvfp4_v2_smem_cap(7, 0) == 0,
              "v0.20 rows 7..8 SMEM clamp only");

// Per-R V2 eligibility for a given state of the v0.19.0 (rows 5..6) and v0.20 (rows 7..8) flags: each flag owns its
// rows only (rows 1..4 are always V2-eligible here; the v0.18.0 flags are checked by the launchers).
inline constexpr bool nvfp4_v2_rows_ok(uint32_t rows, bool r56, bool r78) noexcept {
    return rows >= 1u && (rows <= kNvfp4V18MaxRows || (rows <= kNvfp4V19MaxRows && r56) ||
                          (rows > kNvfp4V19MaxRows && rows <= kNvfp4V20MaxRows && r78));
}

static_assert(nvfp4_v18_gemv_n(7) == 1 && nvfp4_v18_gemv_n(8) == 1 && nvfp4_v18_gate_up_n(7) == 1 &&
                  nvfp4_v18_gate_up_n(8) == 1 && nvfp4_v18_down_n(7) == 1 && nvfp4_v18_down_n(8) == 1,
              "v0.20 V2 rows 7..8 geometry: N = 1 everywhere");
static_assert(nvfp4_v2_rows_ok(4, false, false) && !nvfp4_v2_rows_ok(5, false, true) && nvfp4_v2_rows_ok(6, true, false) &&
                  !nvfp4_v2_rows_ok(7, true, false) && nvfp4_v2_rows_ok(7, false, true) &&
                  nvfp4_v2_rows_ok(8, false, true) && !nvfp4_v2_rows_ok(9, true, true) &&
                  !nvfp4_v2_rows_ok(0, true, true),
              "v0.20 per-R V2 eligibility: each rollback flag owns exactly its rows");

// v0.12.0 single-weight-read 9..16-row vec16 kernels: lanes L <= 32 stage R rows x 32 chunks (R * 2 KiB), L = 64
// stages 8-row halves x 64 chunks (32 KiB). L >= 128 is not handled (v0.11.0 path). Always <= 32 KiB: no opt-in.
inline constexpr uint32_t kNvfp4B16SmemBytes = 32768;
inline constexpr bool     nvfp4_b16_single_read_lanes_ok(uint32_t lanes) noexcept {
    return lanes >= 1u && lanes <= 64u;
}

// v0.11.0 lanes per output row of qw4_nvfp4_moe_grouped_gemv_v16 (k = reduction dim): the largest power of two
// <= min(32, k / 32) (k % 64 == 0 => >= 2). 256 / L output rows per block.
inline constexpr uint32_t nvfp4_grouped_v16_lanes(uint32_t k) noexcept {
    const uint32_t chunks = k / kNvfp4V16Chunk;
    uint32_t       l      = 1u;
    while (l < 32u && l * 2u <= chunks) {
        l *= 2u;
    }
    return l;
}

static_assert(nvfp4_grouped_v16_lanes(2048) == 32 && nvfp4_grouped_v16_lanes(512) == 16 &&
                  nvfp4_grouped_v16_lanes(192) == 4 && nvfp4_grouped_v16_lanes(64) == 2,
              "grouped vec16 lanes");

// v0.11.0 grouped vec16 activation staging: 4 gathered rows x k BF16 (swizzled) when k <= 2048 (<= 16 KiB), else 0
// (`__ldg`); the device side compares the need against `%dynamic_smem_size`.
inline constexpr uint32_t kNvfp4GroupedV16MaxK = 2048;
inline constexpr uint32_t nvfp4_grouped_v16_smem_bytes(uint32_t k) noexcept {
    return (k > 0u && k <= kNvfp4GroupedV16MaxK) ? 4u * k * 2u : 0u;
}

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
    uint32_t        _pad0         = 0;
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
};

// Preconditions (validated by qw4_nvfp4_dispatch.cpp): vec16-aligned weights, rows 1..16, k % 64 == 0, x 4B aligned.
// v0.11.0: rows 9..16 run as <= 8-row `<8, true>` passes (x / y / hc_x / hc_inj advanced by r0 * their row strides)
// unless STATOR_NO_V11_B16_GEMV (one `<16, false>` launch). Same bits either way.
Status launch_nvfp4_gemv_v16(void* stream, const Qw4Nvfp4V16GemvParams& p, const uint16_t* x, uint16_t* hc_x,
                             const uint16_t* hc_inj);
Status launch_nvfp4_swiglu_v16(void* stream, const Qw4Nvfp4V16SwigluParams& p, const uint16_t* x);
// Elementwise h = rA(rA(silu(g)) * u) (bit-identical to Qwen4Kernels::swiglu / qw4_swiglu), strides in elements.
Status launch_nvfp4_swiglu_ew(void* stream, const uint16_t* g, const uint16_t* u, uint16_t* h, uint32_t rows,
                              uint32_t n, uint32_t g_stride, uint32_t u_stride, uint32_t h_stride);
// vec16 routed experts (rows 1..8, same arguments as the legacy launchers; vec16-aligned expert weights).
// v0.11.0: when p.rows == 1, `union_count` may be nullptr: block y then serves slot y of row 0 directly
// (expert ids[y], no moe_union); grid_y must be top_k. BITWISE identical to the union path.
Status launch_nvfp4_moe_gate_up_v16(void* stream, const Qw4Nvfp4ExpertParams& p, uint32_t grid_y, const uint16_t* x,
                                    const int32_t* ids, const int32_t* union_ids, const uint32_t* union_count,
                                    const Nvfp4ExpertPtrs& w, uint16_t* h);
Status launch_nvfp4_moe_down_v16(void* stream, const Qw4Nvfp4ExpertParams& p, uint32_t grid_y, const uint16_t* h,
                                 const int32_t* ids, const uint16_t* weights, const int32_t* union_ids,
                                 const uint32_t* union_count, const Nvfp4ExpertPtrs& w, uint16_t* y);

// Test-only (v0.11.0 `LOCAL: 0` runtime evidence): the largest cudaFuncAttributes::localSizeBytes over the v0.11.0
// kernel instantiations of qw4_nvfp4_exact.cu (`qw4_nvfp4_gemv_v16<8, true>`, `qw4_nvfp4_swiglu_v16<8, true>`,
// `qw4_nvfp4_moe_{gate_up,down}_v16<1>`) / qw4_nvfp4_mma.cu (`qw4_nvfp4_moe_grouped_gemv_v16<true|false>`,
// `qw4_nvfp4_moe_mma_w4a8_bm{32,64}<true|false>`), and how many were inspected. CudaError on an attribute failure.
Status nvfp4_exact_v11_local_bytes_for_test(uint32_t* max_local, uint32_t* n_kernels);
Status nvfp4_mma_v11_local_bytes_for_test(uint32_t* max_local, uint32_t* n_kernels);
// Test-only (v0.12.0 `LOCAL: 0` runtime evidence): qw4_nvfp4_gemv_v16_b16<16, true|false> +
// qw4_nvfp4_swiglu_v16_b16<16, true|false> (qw4_nvfp4_exact.cu, 4 kernels) / qw4_bf16_gemv_fast<1|2|4|8>
// (qw4_bf16_gemv_exact.cu, 4 kernels): max localSizeBytes and how many were inspected.
Status nvfp4_exact_v12_local_bytes_for_test(uint32_t* max_local, uint32_t* n_kernels);
Status bf16_gemv_v12_local_bytes_for_test(uint32_t* max_local, uint32_t* n_kernels);
// Test-only (v0.18.0 `LOCAL: 0` + `REG <= 128` runtime evidence): qw4_nvfp4_gemv_v18<1..4> +
// qw4_nvfp4_moe_gate_up_v18<1..4> + qw4_nvfp4_moe_down_v18<1..4> (12 kernels): max localSizeBytes, max numRegs and how
// many were inspected. CudaError on an attribute failure.
Status nvfp4_exact_v18_local_bytes_for_test(uint32_t* max_local, uint32_t* max_regs, uint32_t* n_kernels);
// Test-only (v0.19.0 `LOCAL: 0` + `REG <= 128` runtime evidence for rows 5..6): max localSizeBytes over
// qw4_nvfp4_gemv_v18<5 | 6> + qw4_nvfp4_moe_{gate_up,down}_v18<5 | 6> + qw4_nvfp4_{gemv,swiglu}_v16<5 | 6, true>
// (10 kernels), max numRegs over the 6 V2 (__launch_bounds__(256, 2)) kernels only, and how many were inspected.
Status nvfp4_exact_v19_local_bytes_for_test(uint32_t* max_local, uint32_t* max_regs_v2, uint32_t* n_kernels);
// Test-only (v0.20 `LOCAL: 0` + `REG <= 128` runtime evidence for rows 7..8): max localSizeBytes over
// qw4_nvfp4_gemv_v18<7 | 8> + qw4_nvfp4_moe_{gate_up,down}_v18<7 | 8> + qw4_nvfp4_{gemv,swiglu}_v16<7, true>
// (8 kernels), max numRegs over the 6 V2 (__launch_bounds__(256, 2)) kernels only, and how many were inspected.
Status nvfp4_exact_v20_local_bytes_for_test(uint32_t* max_local, uint32_t* max_regs_v2, uint32_t* n_kernels);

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
    // (v0.20 W4A8 V2 / v0.22 V22 stage x inside y too, only when the staging area is checked disjoint from x and h.)
    uint16_t*       y         = nullptr;
    void*           ws        = nullptr; // nvfp4_group_ws_bytes()
    uint32_t        rows      = 0;
    uint32_t        top_k     = 0;
    uint32_t        n_experts = 0;
    uint32_t        d_model    = 0;
    uint32_t        d_ff       = 0;
    bool            preserve_h = true; // when false, `h` may be quantized in-place for down projection (V22 needs false)
};
Status launch_nvfp4_moe_experts_mma(void* stream, const Nvfp4GroupLaunch& m);

// v0.17.0 W4A8 BM = 64 projection variants (selected per launch by the STATOR_NO_V17_MOE_* flags).
inline constexpr uint32_t kNvfp4W4a8Baseline = 0; // v0.10.0 `qw4_nvfp4_moe_mma_w4a8_bm64` (register prefetch)
inline constexpr uint32_t kNvfp4W4a8RawRing  = 1; // `qw4_nvfp4_moe_mma_w4a8_ring_bm64` (raw cp.async B ring)
inline constexpr uint32_t kNvfp4W4a8DownAres = 2; // `qw4_nvfp4_moe_mma_w4a8_down_ares_bm64` (down, k == 512 only)

// Test-only: ONE expert-grouped W4A8 BM = 64 projection with an explicit variant (env flags ignored, except
// STATOR_NO_V11_W4A8_FAST which is read exactly as launch_nvfp4_moe_experts_mma does): memset + count (zeroes the
// m.y rows [P, d_model] of invalid expert ids) + scan (BM = 64 for ANY rows) + scatter + the projection.
//   gate_up: A = m.x [rows, d_model] -> m.h [P, d_ff] (w_gate / w_up);  down: A = m.h [P, d_ff] -> m.y [P, d_model].
// n_group = N-blocks per CTA of kNvfp4W4a8DownAres (0 => default 4). Unsupported without FP8 MMA (sm_89+);
// InvalidArgument for k % 64 != 0, n % 8 != 0, empty shapes, DownAres with gate_up or k != 512, RawRing with block
// scales not 4-byte aligned. m.ws: nvfp4_group_ws_bytes(rows, top_k, n_experts).
Status launch_nvfp4_moe_w4a8_bm64_for_test(void* stream, const Nvfp4GroupLaunch& m, bool gate_up, uint32_t variant,
                                           uint32_t n_group);

// Test-only (v0.17.0 `LOCAL: 0` + occupancy evidence): max cudaFuncAttributes::localSizeBytes over
// `qw4_nvfp4_moe_mma_w4a8_ring_bm64<true|false>` + `qw4_nvfp4_moe_mma_w4a8_down_ares_bm64` (3 kernels), and the
// minimum cudaOccupancyMaxActiveBlocksPerMultiprocessor at 256 threads / 0 dynamic SMEM over the same kernels.
Status nvfp4_mma_v17_local_bytes_for_test(uint32_t* max_local, uint32_t* n_kernels, uint32_t* min_blocks_per_sm);

// v0.22.0 mxf4nvf4 MoE pre-quantised activation record (T = terms in 1..3, K % 64 == 0, nk = K / 64). Per row:
//   aq: nk * T * 32 bytes   [kt][t][32 B] packed E2M1 (element k of the k-tile in nibble k & 1 of byte k / 2, the
//                           NVFP4_G16 weight nibble order), 16-byte aligned per (kt, t)
//   as: nk * T * 4 bytes    [kt][t] UE4M3 block-16 scales of the 4 blocks of the k-tile (block j in byte j)
//   sr: 4 bytes             FP32 power-of-2 row scale (qNaN for a non-finite row, 0 for an all-zero row)
// Planar staging (x in y, test scratch): aq [rows][nk*T*32] | as [rows][nk*T*4] | sr [rows]. In place (h, row p's
// record inside row p's own 2 * K bytes): aq at p * 2K, as at p * 2K + nk*T*32, sr at p * 2K + nk*T*36.
inline constexpr uint64_t nvfp4_v22_mxf4_row_bytes(uint32_t k_dim, uint32_t terms) noexcept {
    return (uint64_t(k_dim) / kNvfp4MoeTileK) * terms * 36u + 4u;
}
inline constexpr uint64_t nvfp4_moe_v22_mxf4_scratch_bytes(uint32_t rows, uint32_t k_dim, uint32_t terms) noexcept {
    return uint64_t(rows) * nvfp4_v22_mxf4_row_bytes(k_dim, terms);
}
// Byte-fit proofs: in place at the Qwen4 I = 512 for every T (868 <= 1024 B / row at T = 3), and the planar x staging
// inside y [P, D] BF16 for every T and top_k >= 1 at Qwen4 D = 2048 (3460 + 15 <= 4096 B / row) and the smallest D.
static_assert(nvfp4_v22_mxf4_row_bytes(512u, 3u) == 868u && nvfp4_v22_mxf4_row_bytes(512u, 3u) <= 512u * 2u,
              "v0.22 in-place h record fits row p's own 2 * I bytes at I = 512 for T <= 3");
static_assert(nvfp4_v22_mxf4_row_bytes(2048u, 3u) == 3460u && nvfp4_v22_mxf4_row_bytes(2048u, 3u) + 15u <= 2048u * 2u,
              "v0.22 planar x staging fits y even at top_k = 1, T = 3, D = 2048");
static_assert(nvfp4_v22_mxf4_row_bytes(64u, 3u) <= 64u * 2u, "v0.22 record <= 2 K bytes for every K % 64 == 0");

// v0.22.0 down variants of launch_nvfp4_moe_v22_mxf4_for_test.
inline constexpr uint32_t kNvfp4V22DownRing    = 0; // h -> planar scratch, ring_bm64_v22<down, T> (any K % 64 == 0)
inline constexpr uint32_t kNvfp4V22DownAres    = 1; // h -> planar scratch, down_ares_bm64_v22<T> (K == 512, T <= 2)
inline constexpr uint32_t kNvfp4V22DownInPlace = 2; // h quantised IN PLACE (m.h clobbered), then the production kernel
                                                    // (down_ares for K == 512 && T <= 2, else ring); no scratch used

// Test-only (v0.22.0): ONE expert-grouped V22 projection for ANY rows with an explicit `terms` (1..3; env flags
// ignored): memset + count (zeroes the m.y rows of invalid expert ids) + scan (tile_m = 64) + scatter + the projection.
//   gate_up: x [rows, d_model] -> planar record in `scratch` -> ring_bm64_v22<gate_up> -> m.h [P, d_ff].
//   down:    m.h [P, d_ff] -> `down_variant` (kNvfp4V22Down*) -> m.y [P, d_model].
// scratch: 16-byte aligned, >= nvfp4_moe_v22_mxf4_scratch_bytes(gate_up ? rows : P, K, terms) (ignored by
// kNvfp4V22DownInPlace). Unsupported below sm_120; InvalidArgument for K % 64 != 0, N % 8 != 0, empty shapes, terms
// outside 1..3, misaligned weights / scales / h, a bad scratch, or a down_variant the shape does not allow.
Status launch_nvfp4_moe_v22_mxf4_for_test(void* stream, const Nvfp4GroupLaunch& m, bool gate_up, uint32_t terms,
                                          uint32_t down_variant, void* scratch, uint64_t scratch_bytes);
// Test-only: quantise `rows` BF16 rows [rows, k_dim] into a planar record at `out` (16-byte aligned, >=
// nvfp4_moe_v22_mxf4_scratch_bytes(rows, k_dim, terms)) with qw4_nvfp4_mxf4_quant_rows_v22<terms>.
Status launch_nvfp4_mxf4_quant_v22_for_test(void* stream, const uint16_t* x, uint32_t rows, uint32_t k_dim,
                                            uint32_t terms, void* out);
// Host counter of launch_nvfp4_moe_experts_mma calls that took the V22 path (test evidence; never reset).
uint64_t nvfp4_moe_v22_mxf4_launches_for_test() noexcept;
// Test-only (v0.22.0 `STACK: 0 / LOCAL: 0`, <= 128 registers, <= 48 KiB static SMEM, >= 2 blocks / SM evidence) over
// every V22 kernel instantiation (quant_rows_v22<1..3>, ring_bm64_v22<gate_up | down, 1..3>, down_ares_bm64_v22<1, 2>):
// max localSizeBytes, max numRegs, max static SMEM, min cudaOccupancyMaxActiveBlocksPerMultiprocessor at 256 threads.
Status nvfp4_mma_v22_mxf4_probe_for_test(uint32_t* max_local, uint32_t* max_regs, uint32_t* max_static_smem,
                                         uint32_t* min_blocks_per_sm, uint32_t* n_kernels);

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
