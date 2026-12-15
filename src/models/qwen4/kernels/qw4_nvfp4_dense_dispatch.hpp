#pragma once

// src/models/qwen4/kernels/qw4_nvfp4_dense_dispatch.hpp — Qwen4 v0.23.0 W4A4_DENSE: native Blackwell (`sm_121a`)
// NVFP4_G16 x NVFP4 dense prefill GEMM with fused HC epilogues (namespace stator::qwen4::nvfp4dense).
// Pure C++20 header (no <cuda_runtime.h>): safe to include from host-only translation units.
//
// Kernels (fast-math TU qw4_nvfp4_dense_mma.cu; every contract multiply is non-ftz inline PTX mul.rn / add.rn):
//   (A) qw4_nvfp4_dense_quant_v23<T, threads, blocks/thread>: ONE CTA per (padded) row, ONE DRAM read of the BF16 row
//       (held in registers: K <= threads * 16 * blocks/thread <= 16384), block-reduced row max, then T (= 1 | 2)
//       residual E2M1 + UE4M3 block-16 terms computed in registers (same convention as qw4_nvfp4_mxf4_quant_rows_v22):
//         s_row  = 2^ceil(log2(rmax / 1024))       (power of 2, 0 for an all-zero row, qNaN for a non-finite row)
//         r_0    = x / s_row                        (exact: power-of-2 scaling)
//         s_t    = ue4m3_ceil(max_16 |r_t| / 6)     (UE4M3 code 8..126, or 0 for an all-zero residual block)
//         q_t    = cvt.rn.satfinite.e2m1(r_t / s_t),  r_{t+1} = r_t - q_t * s_t (exact FMA)
//       so x ~= s_row * sum_t q_t * s_t, with |x - x_hat| <= s_row * s_{T-1} per element. Padded rows rows ..
//       rows_padded - 1 are written as exact zeros (q = 0, scale code 0, s_row = 0): GEMM tiles never read stale bytes.
//   (B) qw4_nvfp4_dense_mma_v23<mode, tile cfg, T>: warp-level
//         mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3
//       (the PTX ISA's `mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X...`; the repo / CUTLASS
//       modifier order is used verbatim), cp.async.cg 16 B (+ cp.async.ca 4 B weight block scales) into a 4-stage
//       (BM 64) / 3-stage (BM 32) SMEM ring, ldmatrix.x4 fragment loads (32 B operand rows, 16 B halves XOR-swizzled by
//       bit 2 of the row: conflict-free cp.async writes and ldmatrix reads, zero padding). The raw NVFP4_G16 weight rows
//       (32 B E2M1 + 4 UE4M3 bytes per 64-wide k-tile) ARE the B operand: no weight conversion, block scales applied
//       by the tensor core. Per k-tile the B fragments / scales are loaded ONCE and reused by both activation terms:
//         acc[r, c] = sum_kt sum_t mxf4nvf4(q_t, s_t ; w, s_block)      (T = 2: term 1 accumulates into the same acc)
//       and the epilogue runs ONCE on the FP32 accumulator with sc_r = mul.rn(s_row[r], s_tensor):
//         Plain     : y = f2bf(mul.rn(acc, sc_r))
//         HcKeepY   : y as Plain + HcWrite X_s <- rA(X_s + rA(y * inj_s)), s = 0..3 ascending   (hc_count == 4)
//         HcDropY   : HcWrite only (y never written)                                              (hc_count == 4)
//         MixNormed : out[r, c] = f2bf((sum_s rA(rA(sigmoid(u_s)) * normed_s)) / 4),  u_s = rA(mul.rn(acc_s, sc_r))
//         MixFromRs : MixNormed with normed_s = f2bf(mul.rn(mul.rn(x_s, rs_s), add.rn(1, w_norm_s))) (HC_DROP_NORMED)
//       i.e. exactly the qw4_fp8row_mma_fused_v22 element sequences with acc * (x_scale * row_scale) replaced by
//       acc * (s_row * s_tensor), except that the sigmoid reciprocal and the final / 4 use non-ftz div.rn.f32 PTX
//       (v22's __fdiv_rn is div.rn.ftz under --use_fast_math and flushes subnormal quotients; results are bitwise
//       identical whenever no quotient is FP32-subnormal, i.e. all but |u| ~ 87..89 tails). Tile configs (BN = 128):
//         0 = BM 128: 2 x 4 warps of 64 x 32 (64 FP32 acc), 256 threads, (256, 2), 4 (T 1) / 3 (T 2) stages
//         1 = BM  64: 2 x 4 warps of 32 x 32 (32 FP32 acc), 256 threads, (256, 2), 3 stages
//         2 = BM  32: 1 x 4 warps of 32 x 32,               128 threads, (128, 4), 3 stages (small grids)
//       All cap registers at <= 128 / thread with zero local memory and <= 48 KiB static SMEM. The config is picked by
//       a register / SMEM occupancy-aware makespan model (cudaOccupancyMaxActiveBlocksPerMultiprocessor, cached) or
//       forced by STATOR_V23_W4A4_TILE. Every config produces BITWISE identical outputs (same per-element MMA chain).
//       Mix modes: CTA = 32 d_model columns x all 4 streams (B row s * 32 + j <- W row s * D + c0 + j).
//   No tcgen05 / TMEM (sm_100a only): mma.sync + cp.async + ldmatrix only. Device code is compiled for
//   __CUDA_ARCH__ >= 1200 (sm_120a / sm_121a); other archs trap and the host gate (CC >= 12.0) never launches them.
//
// Rollback / config flags (re-read on EVERY call; never cached):
//   STATOR_NO_V23_W4A4_DENSE : set && v[0] != '\0' && v[0] != '0' disables (nvfp4_dense_v23_enabled() == false; every
//                              entry point then returns false with err OK and touches nothing).
//   STATOR_V23_W4A4_TERMS    : exactly "1" | "2" selects 1 | 2 activation terms; unset / anything else => 2. Only used
//                              when Nvfp4DenseV23Args::terms (or the quantizer's `terms`) is 0.
//   STATOR_V23_W4A4_TILE     : exactly "0" | "1" | "2" forces tile config BM 128 | 64 | 32 (tuning / bench; outputs are
//                              bitwise identical); unset / anything else => automatic selection.
//
// Workspace (one device buffer, 16 B aligned, sized by nvfp4_dense_v23_workspace_bytes(rows, k) for kV23MaxTerms; the
// layout depends on the effective T, see nvfp4_dense_v23_layout(rows, k, T) / _q_offset / _s_offset):
//   q  : U8  [rows_padded][q_row_bytes]           packed E2M1 (low nibble = even k), TERM-INTERLEAVED per k-tile:
//                                                 (row, kt, t) at row * q_row_bytes + (kt * T + t) * 32, so one
//                                                 k-tile of both terms is 64 contiguous bytes of one 128 B line;
//                                                 q_row_bytes = T * k / 2 skewed to an odd multiple of 128 B when
//                                                 >= 512 B (no power-of-2 row stride => no L2-set / channel aliasing)
//   s  : U32 [k / 64][T][rows_padded]             UE4M3 block scales, k-tile-major: byte j of the word of (kt, t, r) is
//                                                 the scale of block 4 kt + j of row r; row r lives at word index
//                                                 nvfp4_dense_v23_scale_slot(r) (64-row blocks, row 16 mt + 8 h + g at
//                                                 slot (2 g + h) * 4 + mt: the 4 m16 tiles of one MMA lane are
//                                                 contiguous, so the GEMM reads them with ONE conflict-free
//                                                 ld.shared.v4 and stages them with 16 B copies)
//   rs : F32 [rows_padded]                        s_row
// rows_padded = round_up(rows, kV23RowAlign = 128) (largest BM).

#include "stator/cuda_ctx.hpp"
#include "stator/types.hpp"

#include <cstdint>

namespace stator::qwen4 {
struct DenseWeight; // src/models/qwen4/qwen4_weights.hpp
} // namespace stator::qwen4

namespace stator::qwen4::nvfp4dense {

inline constexpr const char* kV23W4A4DenseDisableEnv = "STATOR_NO_V23_W4A4_DENSE"; // v0.23 rollback flag
inline constexpr const char* kV23W4A4TermsEnv        = "STATOR_V23_W4A4_TERMS";    // v0.23 activation terms 1 | 2
inline constexpr const char* kV23W4A4TileEnv         = "STATOR_V23_W4A4_TILE";     // v0.23 forced tile cfg 0 | 1 | 2
inline constexpr uint32_t    kV23DefaultTerms        = 2;
inline constexpr uint32_t    kV23MaxTerms            = 2;
inline constexpr uint32_t    kV23NumTileCfgs         = 3;         // BM 128 | 64 | 32
inline constexpr uint32_t    kV23RowAlign            = 128;       // rows_padded multiple (largest BM)
inline constexpr uint32_t    kV23KAlign              = 64;        // k % 64 == 0 (one m16n8k64 k-tile)
inline constexpr uint32_t    kV23NAlign              = 8;         // n % 8 == 0 (Mix: d_model % 8 == 0)
inline constexpr uint32_t    kV23MaxQuantK           = 16384;     // single-pass register-resident quantizer limit
inline constexpr uint32_t    kV23MaxRows             = 1u << 20;  // grid.y = ceil(rows / 32) <= 65535
inline constexpr uint32_t    kV23HcCount             = 4;         // HC streams (HcWrite / hc_mix)

// The five fused epilogues of qw4_fp8row_mma_fused_v22 (same numbering as its kV22* constants).
enum class HcMode : uint32_t {
    Plain     = 0, // y only
    HcKeepY   = 1, // y + HcWrite
    HcDropY   = 2, // HcWrite only (y_discard)
    MixNormed = 3, // hw.up + hc_mix, BF16 normed input
    MixFromRs = 4, // hw.up + hc_mix, normed recomputed from x / rs / w_norm
};
inline constexpr uint32_t kV23NumModes = 5;

inline const char* hc_mode_name(HcMode m) noexcept {
    switch (m) {
    case HcMode::Plain: return "plain";
    case HcMode::HcKeepY: return "hc_keep_y";
    case HcMode::HcDropY: return "hc_drop_y";
    case HcMode::MixNormed: return "mix_normed";
    case HcMode::MixFromRs: return "mix_from_rs";
    }
    return "?";
}

// v0.23 W4A4 dense enabled? STATOR_NO_V23_W4A4_DENSE set && v[0] != '\0' && v[0] != '0' disables. Re-read live.
bool nvfp4_dense_v23_enabled() noexcept;

// STATOR_V23_W4A4_TERMS: exactly "1" => 1, exactly "2" => 2, anything else (unset, "", "0", "3", "12", ...) => 2.
// Re-read live on every call.
uint32_t nvfp4_dense_v23_terms() noexcept;

// STATOR_V23_W4A4_TILE: exactly "0" / "1" / "2" => that tile config, anything else => -1 (auto). Re-read live.
int nvfp4_dense_v23_tile_override() noexcept;

// Current device has native mxf4nvf4 mma.sync (compute capability >= 12.0)? Hardware property cached per device id.
bool nvfp4_dense_v23_device_ok() noexcept;

// Word index of row r inside one (term, k-tile) scale plane: 64-row blocks; within a block, row j = 16 mt + 8 h + g
// (g < 8, h < 2, mt < 4) -> (2 g + h) * 4 + mt. So the 4 m16 rows one MMA lane covers (j, j + 16, j + 32, j + 48) are
// 4 consecutive words (one ld.shared.v4 / .v2), and the 8 / 16 lanes of one shared-memory phase (g, h) hit distinct
// 16 B bank groups (no 2-way conflict between rows g and g + 8, which would sit 128 B apart without the interleave).
constexpr uint32_t nvfp4_dense_v23_scale_slot(uint32_t r) noexcept {
    return (r & ~63u) | ((((r & 7u) << 1) | ((r >> 3) & 1u)) << 2) | ((r >> 4) & 3u);
}

// ---------------------------------------------------------------------------------------------------------------
// Workspace layout (pure arithmetic; also used by tests to inspect the quantized activations)
// ---------------------------------------------------------------------------------------------------------------
struct Nvfp4DenseV23Layout {
    uint32_t rows         = 0;
    uint32_t rows_padded  = 0;
    uint32_t k            = 0;
    uint32_t nkt          = 0; // k / 64
    uint32_t terms        = 0; // 1 | 2 (the layout depends on T)
    uint32_t q_row_bytes  = 0; // E2M1 row stride (terms * k / 2, skewed: see nvfp4_dense_v23_q_row_bytes)
    uint64_t q_off        = 0; // E2M1 [rows_padded][q_row_bytes]: (row, kt, t) at row * q_row_bytes + (kt * T + t) * 32
    uint64_t s_off        = 0; // U32 [nkt][T][rows_padded] (slot-permuted rows)
    uint64_t s_kt_bytes   = 0; // T * rows_padded * 4
    uint64_t s_term_bytes = 0; // rows_padded * 4
    uint64_t r_off        = 0; // F32 [rows_padded]
    uint64_t total        = 0;
};

constexpr uint64_t v23_align256(uint64_t v) noexcept {
    return (v + 255u) & ~uint64_t(255u);
}

// E2M1 row stride for T terms: raw = T * k / 2 (the T terms of each 64-wide k-tile are interleaved: 32 B term 0 then
// 32 B term 1). Rows >= 512 B are rounded up to an ODD multiple of 128 B, so consecutive rows walk through every L2
// set / DRAM channel congruence class (a power-of-2 stride such as k = 8192: 4 KiB / 8 KiB would put all rows of a
// k-tile into 1/32..1/64 of them) while every row stays 128 B aligned. Short rows (< 512 B) stay dense.
constexpr uint32_t nvfp4_dense_v23_q_row_bytes(uint32_t k, uint32_t terms) noexcept {
    const uint32_t raw = (terms == 1u ? 1u : 2u) * (k / 2u);
    if (raw < 512u) {
        return raw;
    }
    const uint32_t r = (raw + 127u) & ~127u;
    return ((r >> 7) & 1u) != 0u ? r : r + 128u;
}

constexpr Nvfp4DenseV23Layout nvfp4_dense_v23_layout(uint32_t rows, uint32_t k, uint32_t terms) noexcept {
    Nvfp4DenseV23Layout l{};
    l.rows         = rows;
    l.k            = k;
    l.terms        = terms == 1u ? 1u : 2u;
    l.rows_padded  = uint32_t(((uint64_t(rows) + kV23RowAlign - 1u) / kV23RowAlign) * kV23RowAlign);
    l.nkt          = k / kV23KAlign;
    l.q_row_bytes  = nvfp4_dense_v23_q_row_bytes(k, l.terms);
    l.q_off        = 0u;
    l.s_off        = v23_align256(l.q_off + uint64_t(l.rows_padded) * l.q_row_bytes);
    l.s_term_bytes = uint64_t(l.rows_padded) * 4u;
    l.s_kt_bytes   = uint64_t(l.terms) * l.s_term_bytes;
    l.r_off        = v23_align256(l.s_off + uint64_t(l.nkt) * l.s_kt_bytes);
    l.total        = v23_align256(l.r_off + uint64_t(l.rows_padded) * 4u);
    return l;
}

// Byte offset (from the workspace base) of the 32 E2M1 bytes of (row, k-tile kt, term t); block b = 4 kt + j of the
// row is the 8 bytes at + j * 8 (low nibble = even k).
constexpr uint64_t nvfp4_dense_v23_q_offset(const Nvfp4DenseV23Layout& l, uint32_t row, uint32_t kt,
                                            uint32_t t) noexcept {
    return l.q_off + uint64_t(row) * l.q_row_bytes + (uint64_t(kt) * l.terms + t) * 32u;
}

// Byte offset of the UE4M3 scale word of (row, k-tile kt, term t): byte j = scale of block 4 kt + j.
constexpr uint64_t nvfp4_dense_v23_s_offset(const Nvfp4DenseV23Layout& l, uint32_t row, uint32_t kt,
                                            uint32_t t) noexcept {
    return l.s_off + uint64_t(kt) * l.s_kt_bytes + uint64_t(t) * l.s_term_bytes +
           uint64_t(nvfp4_dense_v23_scale_slot(row)) * 4u;
}

// Workspace bytes for `rows` activation rows of width `k`: sized for kV23MaxTerms, so it fits either T (the T = 1
// layout is never larger).
constexpr uint64_t nvfp4_dense_v23_workspace_bytes(uint32_t rows, uint32_t k) noexcept {
    return nvfp4_dense_v23_layout(rows, k, kV23MaxTerms).total;
}

// Typed views into a workspace (false when `ws` is invalid / too small / not 16 B aligned / shape unsupported).
struct Nvfp4DenseV23Scratch {
    BufferView          q;         // U8  [rows_padded * q_row_bytes]
    BufferView          s;         // U32 [k / 64 * T * rows_padded]
    BufferView          row_scale; // F32 [rows_padded]
    Nvfp4DenseV23Layout layout;
};

inline bool nvfp4_dense_v23_scratch(const BufferView& ws, uint32_t rows, uint32_t k, uint32_t terms,
                                    Nvfp4DenseV23Scratch* out) noexcept {
    if (out == nullptr || rows == 0u || k == 0u || (k % kV23KAlign) != 0u) {
        return false;
    }
    const Nvfp4DenseV23Layout l = nvfp4_dense_v23_layout(rows, k, terms);
    if (!ws.valid() || ws.size < l.total || (ws.dev_addr % 16u) != 0u) {
        return false;
    }
    out->q         = ws.slice(l.q_off, uint64_t(l.rows_padded) * l.q_row_bytes);
    out->s         = ws.slice(l.s_off, uint64_t(l.nkt) * l.s_kt_bytes);
    out->row_scale = ws.slice(l.r_off, uint64_t(l.rows_padded) * 4u);
    out->layout    = l;
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
// Dense NVFP4_G16 W4A4 projection arguments (mirrors fp8row::Fp8RowGemvArgs; BF16 output only).
//   W[n, k] = ts * e4m3(s_block[n, k / 16]) * e2m1(w[n, k]),  ts = s_tensor[0] if s_tensor is valid else tensor_scale
// Mode selection (nvfp4_dense_v23_mode): hc_mix_fuse => MixFromRs | MixNormed; else hc_fuse => HcDropY (y_discard) |
// HcKeepY; else Plain.
// ---------------------------------------------------------------------------------------------------------------
struct Nvfp4DenseV23Args {
    BufferView x;              // BF16 [rows, x_stride] (16 B aligned, x_stride % 8 == 0); unread when prequantized_x
    BufferView w;              // U8 packed E2M1 [n, k / 2]       (16 B aligned)
    BufferView s_block;        // U8 E4M3 (== UE4M3) [n, k / 16]  (4 B aligned, sign bits 0)
    BufferView s_tensor;       // F32 [1] device (optional; invalid => tensor_scale)
    float      tensor_scale = 1.0f;
    BufferView workspace;      // nvfp4_dense_v23_workspace_bytes(rows, k) bytes, 16 B aligned
    BufferView y;              // BF16 [rows, y_stride]           (Plain / HcKeepY; 2 B aligned)
    BufferView hc_x;           // BF16 [rows, hc_row_stride]      (HcKeepY / HcDropY; stream s at column s * n)
    BufferView hc_inj;         // BF16 [rows, inj_stride]         (HcKeepY / HcDropY)
    uint32_t   rows          = 1;
    uint32_t   n             = 0;  // % 8 == 0 (Mix: n == 4 * hc_mix_d_model)
    uint32_t   k             = 0;  // % 64 == 0 (and <= kV23MaxQuantK unless prequantized_x)
    uint32_t   x_stride      = 0;  // 0 => k
    uint32_t   y_stride      = 0;  // 0 => n
    bool       hc_fuse       = false;
    uint32_t   hc_count      = 4;  // must be 4 when hc_fuse
    uint32_t   hc_row_stride = 0;  // 0 => hc_count * n
    uint32_t   inj_stride    = 0;  // 0 => hc_count
    bool       y_discard     = false; // hc_fuse only: HcDropY (y neither required nor written)
    bool       hc_mix_fuse   = false;
    BufferView hc_mix_normed;      // BF16 [rows, n]  (MixNormed; 4 B aligned)
    BufferView hc_mix_out;         // BF16 [rows, hc_mix_d_model] (4 B aligned)
    uint32_t   hc_mix_d_model = 0;
    uint32_t   hc_mix_count   = 0; // must be 4 when hc_mix_fuse
    bool       hc_mix_from_rs = false;
    BufferView hc_mix_x;           // BF16 [rows, n]  (MixFromRs; 4 B aligned)
    BufferView hc_mix_rs;          // F32  [rows, 4]  (MixFromRs; 4 B aligned)
    BufferView hc_mix_w_norm;      // BF16 [n]        (MixFromRs; 4 B aligned)
    // 0 => STATOR_V23_W4A4_TERMS (re-read live); 1 | 2 explicit; anything else declines.
    uint32_t   terms          = 0;
    // true => `workspace` already holds nvfp4_dense_quant_v23(x) for these rows / k with the SAME effective terms
    // (e.g. written by a sibling projection on the same x); x is not read and the quantizer is not launched.
    bool       prequantized_x = false;
};

inline HcMode nvfp4_dense_v23_mode(const Nvfp4DenseV23Args& a) noexcept {
    if (a.hc_mix_fuse) {
        return a.hc_mix_from_rs ? HcMode::MixFromRs : HcMode::MixNormed;
    }
    if (a.hc_fuse) {
        return a.y_discard ? HcMode::HcDropY : HcMode::HcKeepY;
    }
    return HcMode::Plain;
}

// Binds an NVFP4_G16 DenseWeight (w, s_block, s_tensor, n = n_rows, k = k_cols) into `a`. False (a untouched) when
// `dw` is not NVFP4_G16 or its views are missing.
bool nvfp4_dense_v23_bind_weight(const DenseWeight& dw, Nvfp4DenseV23Args* a) noexcept;

// 1-pass activation quantizer only: x BF16 [rows, x_stride] -> workspace (see layout above), T = terms (0 => env).
// Returns false with err OK (nothing written) when disabled, device < sm_120, rows == 0 / > kV23MaxRows,
// k % 64 != 0 / k > kV23MaxQuantK, misaligned / undersized views, or x overlapping the workspace. One kernel launch on
// `s` (grid = rows_padded CTAs); CUDA-Graph capturable.
bool nvfp4_dense_quant_v23(CudaStream& s, const BufferView& x, uint32_t rows, uint32_t k, uint32_t x_stride,
                           uint32_t terms, const BufferView& workspace, Status* err = nullptr);

// Quantize (unless prequantized_x) + fused W4A4 GEMM + epilogue: at most 2 kernel launches on `s`, no host sync, no
// allocation (CUDA-Graph capturable). Returns false with err OK BEFORE any launch / write when disabled
// (STATOR_NO_V23_W4A4_DENSE), device < sm_120, terms not in {1, 2}, rows == 0 / > kV23MaxRows, n % 8 / k % 64 != 0,
// hc_count / hc_mix_count != 4, a view missing / too small / misaligned, or any output overlapping an input (weights,
// scales, workspace, hc_inj, mix inputs) or another output. False with a non-OK err on a launch failure.
bool nvfp4_dense_gemm_v23(CudaStream& s, const Nvfp4DenseV23Args& a, Status* err = nullptr);

// DenseWeight convenience overload: binds `dw` into a copy of `a`, then nvfp4_dense_gemm_v23.
bool nvfp4_dense_gemm_v23(CudaStream& s, const DenseWeight& dw, const Nvfp4DenseV23Args& a, Status* err = nullptr);

// ---------------------------------------------------------------------------------------------------------------
// Test-only probes
// ---------------------------------------------------------------------------------------------------------------
struct Nvfp4DenseV23FuncAttr {
    const char* name        = nullptr;
    uint32_t    num_regs    = 0;
    uint32_t    local_bytes = 0;
    uint32_t    static_smem = 0;
    uint32_t    max_threads = 0;
};

// cudaFuncGetAttributes over EVERY instantiated kernel, in this order: qw4_nvfp4_dense_quant_v23 <T 1, 2> x <(128, 1),
// (128, 2), (128, 4), (256, 4)> (8), then qw4_nvfp4_dense_mma_v23 <mode 0..4> x <cfg 0, 1, 2> x <T 1, 2> (30) = 38.
// Writes up to `cap` entries into `out` (may be null) and the kernel count into *n.
Status nvfp4_dense_v23_func_attrs_for_test(Nvfp4DenseV23FuncAttr* out, uint32_t cap, uint32_t* n);
inline constexpr uint32_t kV23NumKernels = 8 + kV23NumModes * kV23NumTileCfgs * 2;
static_assert(kV23NumKernels == 38, "8 quantizers + 30 GEMMs");

// Host launch counters (successful enqueues): quantizer, and GEMM per HcMode (gemm_by_mode[kV23NumModes]). Either
// pointer may be null.
void nvfp4_dense_v23_launch_counts_for_test(uint64_t* quant, uint64_t* gemm_by_mode);

// Tile config (0 = BM 128, 1 = BM 64, 2 = BM 32) and terms of the most recent successful GEMM enqueue (diagnostics).
void nvfp4_dense_v23_last_plan_for_test(uint32_t* tile_cfg, uint32_t* terms);

} // namespace stator::qwen4::nvfp4dense
