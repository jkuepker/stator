#pragma once

// src/models/muse_glimmer/kernels/mg_decode_fused_mma.hpp — Muse-Glimmer-1.5 fused decode / verify W4A16 warp-MMA
// kernels (sm_121a, NO tcgen05 / TMEM; implemented in mg_decode_fused_mma.cu, a `*_mma.cu` fast-math TU whose every
// numerically relevant FP32 op is explicit non-ftz PTX).
//
// PURE C++20 header (ZERO CUDA headers / types) so host-only C++ tests can include it; cudaStream_t comes from
// mg_kernels.hpp (identical forward declaration).
//
// -------------------------------------------------------------------------------------------------------------------
// Bit contract (G0 rows-exact + bit-compatibility with mg_nvfp4_w4a16_r16_mma)
// -------------------------------------------------------------------------------------------------------------------
//   Every kernel below computes each n8 output tile with EXACTLY the arithmetic of mg_nvfp4_w4a16_r16_mma for that
//   weight: the same (kWN, kWK) tiling chosen from N alone (mg_w4f_cfg_wn == mg_mma.cu's w4_cfg_wn), the same
//   chunk -> warp map (chunk c of 128 K elements -> K-split warp c % kWK), the same 8-MMA step order per chunk, the same
//   fixed left-to-right K-split reduction ((p0 + p1) + p2) + ... (non-ftz add.rn) and the same non-ftz mul.rn by
//   scalar_scale. Only the LOAD schedule differs (deeper weight prefetch, R = 1 specialisation, several weights
//   sharing one set of x fragments), which never changes a bit. Hence:
//     * mg_nvfp4_w4a16_single_mma(w)                      == mg_nvfp4_w4a16_r16_mma(w)                (BITWISE)
//     * mg_nvfp4_qkvg_w4a16_mma(q, k, v, g)               == 4 x mg_nvfp4_w4a16_r16_mma(., BF16)       (BITWISE)
//     * mg_nvfp4_gate_up_swiglu_w4a16_mma(gate, up)       == r16(gate, BF16) -> r16(up, BF16) -> mg_swiglu_exact
//                                                            (BITWISE; see the exp note below)
//     * mg_nvfp4_lm_head_argmax_w4a16_mma(w)              == mg_argmax_exact(r16(w, F32)) ids AND value bits
//   and every row r of an R-row call (R = 1..64) is BITWISE identical to a 1-row call on that row (the MMA computes
//   D row m from A row m only; nothing in the schedule depends on R). The engine therefore keeps G0 / G1 whether the
//   fused paths are on or off, and the rollback flags are bit-transparent.
//
//   Rows are processed in passes of up to kMgW4fPassRows = 64: R = 17..32 is ONE dual-m16 pass (two accumulator
//   tiles fed by the same decoded weight registers => the NVFP4 weights stream once for 32 rows; rows 16..31 == a
//   separate 16-row pass on x + 16 ldx, bitwise); R = 33..64 is ONE quad-m16 pass (kM64: four accumulator tiles, the
//   weights decoded once per chunk and fed to every live tile, x fragments loaded tile by tile; rows 16 t .. 16 t + 15
//   == a separate 16-row pass on x + 16 t ldx, bitwise). mg_nvfp4_w4a16_r16_mma (mg_mma.cu) uses the same 64-row
//   passes. The dual-m16 pass runs 2 CTAs / SM with x pipelined one MMA q-step ahead by default (MG_W4F_M32_2CTA=1 in
//   the CUDA TU; 0 = the 1-CTA / SM one-chunk x ring) — a schedule change only, never a bit.
//   Block scales are loaded per group of 4 chunks as one uint2 per lane + a quad transpose when w.k % 128 == 0 and
//   w.s_block is 8-byte aligned (else the per-lane u16 loads) — a load-schedule change only, never a bit.
//
//   SwiGLU exp: mg_swiglu_exact (IEEE-strict TU) uses libdevice expf. This fast-math TU calls the SAME libdevice entry
//   (__nv_expf) directly — `expf` here would be rewritten to __expf. The only fast-math difference is FTZ of a
//   subnormal exp RESULT (g > ~87.3), where 1 + e == 1 either way, so sigmoid / silu / the BF16 output are unchanged.
//   tests/muse_glimmer/test_mg_decode_fused.cu checks the epilogue against mg_swiglu_exact exhaustively over all 65536
//   BF16 gate values (memcmp).
//
// -------------------------------------------------------------------------------------------------------------------
// Common requirements (else Unsupported — use the r16 / exact paths)
// -------------------------------------------------------------------------------------------------------------------
//   w.k % 32 == 0, x 16-byte aligned with ldx % 8 == 0 and ldx >= w.k (ldx == 0 => w.k), w.w 16-byte aligned,
//   w.s_block 2-byte aligned (== mg_nvfp4_w4a16_r16_mma_eligible), ldx <= 2^30 (32-bit x offsets of the dual-m16
//   pass). Outputs must not alias x (checked) or each other
//   (caller contract). Validation happens before any launch; rows == 0 is a no-op. CUDA-graph capture safe: zero
//   cudaMalloc, zero host sync, zero getenv in launchers (env flags are read ONCE at init by the caller).
//   STACK:0 LOCAL:0 for every kernel (mg_decode_fused_kernel_attrs_for_test).

#include "mg_kernels.hpp"

#include <cstdint>
#include <cstdlib>

namespace stator::muse_glimmer::kernels {

// Tree-verify row budget (== mg_graph.cpp kTreeRows; the default lm_head workspace size): one dual-m16 pass.
inline constexpr uint32_t kMgW4fMaxRows = 2u * kMgMaxRows;
// Rows of one W4A16 MMA pass: 1..16 = one m16 tile, 17..32 = dual m16, 33..64 = quad m16 (kM64; weights streamed
// once per pass). Every launcher below (and mg_nvfp4_w4a16_r16_mma) accepts R = 33..64 as ONE pass.
inline constexpr uint32_t kMgW4fPassRows = 4u * kMgMaxRows;
static_assert(kMgW4fPassRows == 64u && kMgW4fMaxRows <= kMgW4fPassRows, "kM64 pass = 4 m16 tiles");

// ---------------------------------------------------------------------------------------------------------------------
// Rollback flags (any value but "" / "0" disables; read ONCE at engine init, never in the hot path)
// ---------------------------------------------------------------------------------------------------------------------
inline constexpr const char* kMgNoDecodeFusedEnv = "STATOR_NO_MG_DECODE_FUSED";   // qkvg + gate_up_swiglu + single
inline constexpr const char* kMgNoFusedLmHeadEnv = "STATOR_NO_MG_FUSED_LMHEAD";   // lm_head + argmax

// Host helper: true when env var `name` is set to anything but "" / "0".
inline bool mg_env_flag_set(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && !(v[0] == '0' && v[1] == '\0');
}

// ---------------------------------------------------------------------------------------------------------------------
// Tiling (pure function of N — MUST equal w4_cfg_wn in mg_mma.cu; the bitwise tests against r16 enforce it)
// ---------------------------------------------------------------------------------------------------------------------
// Warps per CTA = 8 = kWN (n8 tiles along N) x kWK (K split).
constexpr uint32_t mg_w4f_cfg_wn(uint32_t n) noexcept {
    return n >= 12288u ? 8u : (n >= 3072u ? 4u : (n >= 768u ? 2u : 1u));
}
constexpr uint32_t mg_w4f_cfg_wk(uint32_t n) noexcept { return 8u / mg_w4f_cfg_wn(n); }
// CTAs covering N output columns.
constexpr uint32_t mg_w4f_ctas(uint32_t n) noexcept {
    const uint32_t bn = 8u * mg_w4f_cfg_wn(n);
    return (n + bn - 1u) / bn;
}

// ---------------------------------------------------------------------------------------------------------------------
// 4. Throughput W4A16 linear (o_proj, mlp_down, fallback) — drop-in for mg_nvfp4_w4a16_r16_mma
// ---------------------------------------------------------------------------------------------------------------------
// out[r * ldo + n] = bf16(y) / y, y = mul.rn(acc[r, n], w.scalar_scale) — BITWISE == mg_nvfp4_w4a16_r16_mma for every
// argument set it accepts. Schedule: weights prefetched kD chunks deep (ld.global.nc.L1::no_allocate.v4, register
// ring), x fragments one chunk ahead; R == 1 launches a specialisation that drops the rows-8..15 fragments and
// doubles the weight prefetch depth (same MMA operands => same bits). rows 1..kMgMaxPrefillRows (64-row passes).
// out_dtype BF16 or F32; ldo == 0 => w.n (>= w.n otherwise; columns [w.n, ldo) untouched).
Status mg_nvfp4_w4a16_single_mma(cudaStream_t stream, const uint16_t* x_bf16, const MgNvfp4Weight& w, void* out,
                                 DType out_dtype, uint32_t rows, uint32_t ldo = 0, uint32_t ldx = 0);

// ---------------------------------------------------------------------------------------------------------------------
// 1. Fused attention projections (q, k, v, gate) — ONE launch
// ---------------------------------------------------------------------------------------------------------------------
// q_out = x @ wq^T, k_out = x @ wk^T, v_out = x @ wv^T, g_out = x @ wg^T, all BF16, dense rows (ld = N of each).
// Paired n8 tiles: every warp computes the SAME n8 rows of (wq, wg) — or of (wk, wv) — from ONE set of x fragments
// (x read once per pair), each with its own r16 accumulation chain. Requires wq.n == wg.n, wk.n == wv.n and all four
// .k equal (Muse-Glimmer: q / gate = q_heads * 128, k / v = kv_heads * 128); scalar scales may differ.
// BITWISE == 4 x mg_nvfp4_w4a16_r16_mma(., BF16). rows 1..kMgMaxPrefillRows (64-row passes).
Status mg_nvfp4_qkvg_w4a16_mma(cudaStream_t stream, const uint16_t* x_bf16, const MgNvfp4Weight& wq,
                               const MgNvfp4Weight& wk, const MgNvfp4Weight& wv, const MgNvfp4Weight& wg,
                               uint16_t* q_out_bf16, uint16_t* k_out_bf16, uint16_t* v_out_bf16, uint16_t* g_out_bf16,
                               uint32_t rows, uint32_t ldx = 0);

// ---------------------------------------------------------------------------------------------------------------------
// 2. Fused MLP gate + up + SwiGLU — writes ONLY the SwiGLU product
// ---------------------------------------------------------------------------------------------------------------------
// Per element (gate / up n8 tiles of the same columns live in the same lanes):
//   gb = bf16(mul.rn(acc_gate, w_gate.scalar_scale)), ub = bf16(mul.rn(acc_up, w_up.scalar_scale))   (the r16 BF16 outs)
//   g  = float(gb), u = float(ub)
//   out[r * ldo + n] = bf16(mul.rn(mul.rn(g, div.rn(1, add.rn(1, expf(-g)))), u))                  (== mg_swiglu_exact)
// all non-ftz, libdevice expf. No mgp / mup round trip. Requires w_gate.n == w_up.n, w_gate.k == w_up.k.
// ldo == 0 => w_gate.n. rows 1..kMgMaxPrefillRows (64-row passes).
Status mg_nvfp4_gate_up_swiglu_w4a16_mma(cudaStream_t stream, const uint16_t* x_bf16, const MgNvfp4Weight& w_gate,
                                         const MgNvfp4Weight& w_up, uint16_t* out_bf16, uint32_t rows,
                                         uint32_t ldo = 0, uint32_t ldx = 0);

// ---------------------------------------------------------------------------------------------------------------------
// 3. Fused greedy LM head (lm_head W4A16 + argmax) — writes ONLY [rows] (value, id) records
// ---------------------------------------------------------------------------------------------------------------------
// logits y[r, v] = mul.rn(acc[r, v], w.scalar_scale) (the exact F32 bits mg_nvfp4_w4a16_r16_mma would write) are
// reduced in registers / shared memory per CTA into (value, local id) partials in `workspace`, then ONE tiny kernel
// (one block per row) reduces the partials:
//   out_ids_i32[r]  = vocab_offset + argmax_v y[r, v] under mg_argmax_better (larger value; exact tie -> lowest id;
//                     -0.0 == +0.0; NaN ignored), out_vals_f32[r] = that y (bits; optional, nullptr => not written).
//   all-NaN row => id vocab_offset, value quiet NaN 0x7FC00000 (== mg_argmax_exact).
// Comparisons are integer-keyed (no ftz compare in this fast-math TU => subnormal logits order exactly).
// rows 1..kMgW4fPassRows (64; 17..32 = one dual-m16 pass, 33..64 = one quad-m16 pass); workspace >=
// mg_nvfp4_lm_head_argmax_workspace_bytes(w.n, rows) bytes (the default `rows` = kMgW4fMaxRows = 32 covers calls with
// rows <= 32; pass rows = kMgW4fPassRows for up to 64), 4-byte aligned, exclusively owned by this call until it
// completes on `stream` (reuse across calls on the same stream is fine).
// T = 0 greedy only: the softcap 20 * tanh(x * m / 20) is strictly monotonic, so argmax on raw logits == argmax on
// softcapped logits (contract §3.3). TP = 2: each rank passes its vocab shard + vocab_offset; the records merge with
// the same order across ranks.
constexpr uint64_t mg_nvfp4_lm_head_argmax_workspace_bytes(uint32_t n, uint32_t rows = kMgW4fMaxRows) noexcept {
    return 8ull * rows * mg_w4f_ctas(n);  // [rows][ctas] F32 value bits + [rows][ctas] I32 ids
}
Status mg_nvfp4_lm_head_argmax_w4a16_mma(cudaStream_t stream, const uint16_t* x_bf16, const MgNvfp4Weight& w,
                                         int32_t* out_ids_i32, float* out_vals_f32, uint32_t rows,
                                         int32_t vocab_offset, void* workspace, uint64_t workspace_bytes,
                                         uint32_t ldx = 0);

// ---------------------------------------------------------------------------------------------------------------------
// Test hooks
// ---------------------------------------------------------------------------------------------------------------------
// Applies the fused kernel's SwiGLU epilogue (the very same __device__ function) elementwise:
//   out[i] = bf16(silu(float(gate[i])) * float(up[i])) — must be BITWISE == mg_swiglu_exact(gate, up). n <= 2^31.
Status mg_decode_fused_swiglu_epilogue_for_test(cudaStream_t stream, const uint16_t* gate_bf16, const uint16_t* up_bf16,
                                                uint16_t* out_bf16, uint32_t n);

// Resource audit over every kernel instantiated in mg_decode_fused_mma.cu (14 + 4 quad-m16 kM64) plus mg_mma.cu's 4
// dual-m16 and 4 quad-m16 mg_nvfp4_w4a16_r16_mma kernels (kept out of mg_kernel_attrs_for_test's fixed count)
// (cudaFuncGetAttributes): max localSizeBytes (must be 0), max numRegs, number of kernels inspected (26).
Status mg_decode_fused_kernel_attrs_for_test(uint32_t* max_local_bytes, uint32_t* max_regs, uint32_t* num_kernels);

// Per-kernel audit of the dual-m16 (kM32, R = 17..32) fused kernels, index order: 0 = single (store kP 1), 1 = qkvg
// (store kP 2), 2 = gate_up_swiglu, 3 = lm_head argmax. The schedule is a compile-time switch of the CUDA TU
// (MG_W4F_M32_2CTA, default 1), so it is reported here at run time rather than mirrored by a header constant (host-only
// TUs including this header never see that -D):
//   q_pipe = 1 => __launch_bounds__(256, 2) (<= 128 registers) + x pipelined one q-step ahead; 0 => the pre-G6c
//   __launch_bounds__(256, 1) kernel with a one-chunk x ring. min_ctas = that launch-bounds minimum (2 | 1);
//   ctas_per_sm = cudaOccupancyMaxActiveBlocksPerMultiprocessor(256 threads, 0 dynamic smem) (want >= min_ctas);
//   local_bytes must be 0.
inline constexpr uint32_t kMgW4fM32Kernels = 4u;
struct MgW4fM32Attrs {
    uint32_t two_cta = 0;  // MG_W4F_M32_2CTA the TU was built with
    uint32_t q_pipe[kMgW4fM32Kernels]      = {};
    uint32_t min_ctas[kMgW4fM32Kernels]    = {};
    uint32_t regs[kMgW4fM32Kernels]        = {};
    uint32_t local_bytes[kMgW4fM32Kernels] = {};
    uint32_t ctas_per_sm[kMgW4fM32Kernels] = {};
};
Status mg_decode_fused_m32_attrs_for_test(MgW4fM32Attrs* out);

// The compile-time load-schedule switches this TU was built with ("MG_W4F_L2_EVICT_FIRST=1 MG_W4F_L2_256B=0 ...";
// static string), so bench / attrs logs record which A/B variant ran. Never changes a bit of any output.
const char* mg_decode_fused_load_config_for_test() noexcept;

} // namespace stator::muse_glimmer::kernels
